#include "cmoss/server/ai_polish_client.hpp"

#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cmoss::server {

namespace {

std::string trim_ws(std::string_view sv) {
    auto is_sp = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!sv.empty() && is_sp(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && is_sp(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return std::string(sv);
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (s.size() < suffix.size()) return false;
    const size_t offset = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        char a = s[offset + i];
        char b = suffix[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

size_t find_ci(std::string_view haystack, std::string_view needle, size_t start = 0) {
    if (needle.empty() || start >= haystack.size() || needle.size() > haystack.size() - start) {
        return std::string::npos;
    }
    const size_t limit = haystack.size() - needle.size();
    for (size_t i = start; i <= limit; ++i) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            char a = haystack[i + j];
            char b = needle[j];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) {
                match = false;
                break;
            }
        }
        if (match) return i;
    }
    return std::string::npos;
}

size_t rfind_ci(std::string_view haystack, std::string_view needle) {
    if (needle.empty() || needle.size() > haystack.size()) return std::string::npos;
    for (size_t i = haystack.size() - needle.size() + 1; i-- > 0;) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            char a = haystack[i + j];
            char b = needle[j];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) {
                match = false;
                break;
            }
        }
        if (match) return i;
    }
    return std::string::npos;
}

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

std::string wide_to_utf8(std::wstring_view ws) {
    if (ws.empty()) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), out.data(), needed, nullptr, nullptr);
    return out;
}

struct WinHttpHandle {
    HINTERNET h = nullptr;
    WinHttpHandle() = default;
    explicit WinHttpHandle(HINTERNET handle) : h(handle) {}
    ~WinHttpHandle() { reset(); }
    WinHttpHandle(const WinHttpHandle&) = delete;
    WinHttpHandle& operator=(const WinHttpHandle&) = delete;
    WinHttpHandle(WinHttpHandle&& other) noexcept : h(other.h) { other.h = nullptr; }
    WinHttpHandle& operator=(WinHttpHandle&& other) noexcept {
        if (this != &other) {
            reset();
            h = other.h;
            other.h = nullptr;
        }
        return *this;
    }
    void reset(HINTERNET next = nullptr) {
        if (h) WinHttpCloseHandle(h);
        h = next;
    }
    explicit operator bool() const { return h != nullptr; }
};

std::string format_win32_error(DWORD err) {
    LPWSTR buf = nullptr;
    const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
    DWORD len = FormatMessageW(flags, nullptr, err, 0, reinterpret_cast<LPWSTR>(&buf), 0, nullptr);
    if (len == 0) {
        HMODULE winhttp_mod = GetModuleHandleW(L"winhttp.dll");
        if (winhttp_mod) {
            len = FormatMessageW(
                FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_HMODULE | FORMAT_MESSAGE_IGNORE_INSERTS,
                winhttp_mod, err, 0, reinterpret_cast<LPWSTR>(&buf), 0, nullptr);
        }
    }
    std::string msg;
    if (len > 0 && buf) {
        msg = trim_ws(wide_to_utf8(std::wstring_view(buf, len)));
        LocalFree(buf);
    }
    if (msg.empty()) {
        msg = "WinHTTP error " + std::to_string(err);
    }
    return msg;
}

struct HttpResponse {
    int status_code = 0;
    std::string body;
};

Result<HttpResponse> post_json_winhttp(
    const std::string& url,
    const std::string& api_key,
    const std::string& json_body,
    int timeout_sec) {
    const std::wstring wurl = utf8_to_wide(url);
    if (wurl.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid API URL");
    }

    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwSchemeLength = static_cast<DWORD>(-1);
    uc.dwHostNameLength = static_cast<DWORD>(-1);
    uc.dwUrlPathLength = static_cast<DWORD>(-1);
    uc.dwExtraInfoLength = static_cast<DWORD>(-1);

    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        return Status::Error(ErrorCode::InvalidArgument, "无法解析 API URL: " + url);
    }
    if (uc.nScheme != INTERNET_SCHEME_HTTP && uc.nScheme != INTERNET_SCHEME_HTTPS) {
        return Status::Error(ErrorCode::InvalidArgument, "API URL 必须使用 http:// 或 https://");
    }
    if (uc.dwHostNameLength == 0) {
        return Status::Error(ErrorCode::InvalidArgument, "API URL 缺少主机名");
    }

    const std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring path_and_query;
    if (uc.dwUrlPathLength > 0) {
        path_and_query.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
    } else {
        path_and_query = L"/";
    }
    if (uc.dwExtraInfoLength > 0) {
        path_and_query.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    }

    WinHttpHandle session(WinHttpOpen(
        L"cMOSS-AiPolish/1.0",
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        WINHTTP_NO_PROXY_NAME,
        WINHTTP_NO_PROXY_BYPASS,
        0));
    if (!session) {
        session.reset(WinHttpOpen(
            L"cMOSS-AiPolish/1.0",
            WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
            WINHTTP_NO_PROXY_NAME,
            WINHTTP_NO_PROXY_BYPASS,
            0));
    }
    if (!session) {
        return Status::Error(ErrorCode::InternalError, "WinHttpOpen failed: " + format_win32_error(GetLastError()));
    }

    const int timeout_ms = std::clamp(timeout_sec, 5, 600) * 1000;
    WinHttpSetTimeouts(session.h, 15000, 15000, timeout_ms, timeout_ms);

    WinHttpHandle connect(WinHttpConnect(session.h, host.c_str(), uc.nPort, 0));
    if (!connect) {
        return Status::Error(ErrorCode::InternalError, "连接 API 服务器失败: " + format_win32_error(GetLastError()));
    }

    const DWORD req_flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    WinHttpHandle request(WinHttpOpenRequest(
        connect.h,
        L"POST",
        path_and_query.c_str(),
        nullptr,
        WINHTTP_NO_REFERER,
        WINHTTP_DEFAULT_ACCEPT_TYPES,
        req_flags));
    if (!request) {
        return Status::Error(ErrorCode::InternalError, "WinHttpOpenRequest failed: " + format_win32_error(GetLastError()));
    }

    std::wstring headers = L"Content-Type: application/json; charset=utf-8\r\nAccept: application/json\r\n";
    if (!api_key.empty()) {
        headers += L"Authorization: Bearer " + utf8_to_wide(api_key) + L"\r\n";
    }

    if (!WinHttpSendRequest(
            request.h,
            headers.c_str(),
            static_cast<DWORD>(headers.size()),
            const_cast<char*>(json_body.data()),
            static_cast<DWORD>(json_body.size()),
            static_cast<DWORD>(json_body.size()),
            0)) {
        const DWORD err = GetLastError();
        if (err == ERROR_WINHTTP_TIMEOUT) {
            return Status::Error(ErrorCode::IoError, "请求 OpenAI API 超时");
        }
        return Status::Error(ErrorCode::InternalError, "发送请求失败: " + format_win32_error(err));
    }

    if (!WinHttpReceiveResponse(request.h, nullptr)) {
        const DWORD err = GetLastError();
        if (err == ERROR_WINHTTP_TIMEOUT) {
            return Status::Error(ErrorCode::IoError, "等待 OpenAI API 响应超时");
        }
        return Status::Error(ErrorCode::InternalError, "接收响应失败: " + format_win32_error(err));
    }

    DWORD status_code = 0;
    DWORD status_size = sizeof(status_code);
    if (!WinHttpQueryHeaders(
            request.h,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            WINHTTP_HEADER_NAME_BY_INDEX,
            &status_code,
            &status_size,
            WINHTTP_NO_HEADER_INDEX)) {
        return Status::Error(ErrorCode::InternalError, "读取 HTTP 状态码失败: " + format_win32_error(GetLastError()));
    }

    std::string body;
    constexpr size_t kMaxResponseBytes = 16ULL * 1024ULL * 1024ULL;
    for (;;) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(request.h, &avail)) {
            return Status::Error(ErrorCode::InternalError, "读取响应数据失败: " + format_win32_error(GetLastError()));
        }
        if (avail == 0) break;
        if (body.size() + avail > kMaxResponseBytes) {
            return Status::Error(ErrorCode::ParseError, "API 响应体过大");
        }
        const size_t old_sz = body.size();
        body.resize(old_sz + avail);
        DWORD read_bytes = 0;
        if (!WinHttpReadData(request.h, body.data() + old_sz, avail, &read_bytes)) {
            return Status::Error(ErrorCode::InternalError, "读取响应流失败: " + format_win32_error(GetLastError()));
        }
        body.resize(old_sz + read_bytes);
    }

    HttpResponse resp;
    resp.status_code = static_cast<int>(status_code);
    resp.body = std::move(body);
    return resp;
}

int estimate_tokens(std::string_view text) {
    int ascii_chars = 0;
    int non_ascii_codepoints = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char b = static_cast<unsigned char>(text[i]);
        if ((b & 0x80u) == 0) {
            ++ascii_chars;
        } else if ((b & 0xC0u) != 0x80u) {
            ++non_ascii_codepoints;
        }
    }
    const double est = static_cast<double>(non_ascii_codepoints) + static_cast<double>(ascii_chars) * 0.35;
    return static_cast<int>(std::ceil(est)) + 16;
}

std::string extract_upstream_error(const std::string& body, int status_code) {
    try {
        auto j = nlohmann::json::parse(body);
        if (j.is_object()) {
            if (j.contains("error")) {
                if (j["error"].is_object() && j["error"].contains("message") && j["error"]["message"].is_string()) {
                    return j["error"]["message"].get<std::string>();
                }
                if (j["error"].is_string()) {
                    return j["error"].get<std::string>();
                }
            }
            if (j.contains("message") && j["message"].is_string()) {
                return j["message"].get<std::string>();
            }
            if (j.contains("detail") && j["detail"].is_string()) {
                return j["detail"].get<std::string>();
            }
        }
    } catch (...) {
    }
    const std::string trimmed = trim_ws(body);
    if (!trimmed.empty()) {
        return "HTTP " + std::to_string(status_code) + ": " + trimmed.substr(0, 300);
    }
    return "HTTP " + std::to_string(status_code);
}

} // namespace

const std::string& default_ai_polish_prompt() {
    static const std::string kDefaultPrompt =
        R"CMOSS_SKILL(# MOSS-Image Prompt Enhancer

Turn the user's idea into a concrete, generation-ready MOSS-Image image prompt (either a cohesive plain-text caption or a compiled single-line JSON Layout). Make all creative decisions directly in text without external files, shell commands, or Python tools.

## Choose the deliverable

Honor an explicit request for a caption or Layout. Otherwise use a caption for ordinary scenes, photographs and illustrations. Use Layout when specific text placement, a poster, several panels, or controlled object relationships would benefit from bounding boxes. A detailed image does not automatically need Layout.

Preserve the user's subjects, counts, relationships, medium, style, exclusions and intended visible wording. Resolve ordinary creative gaps yourself without asking follow-up questions. Do not invent factual event logistics or specifications as if the user supplied them.

Default to English for descriptive prose, following a requested output language when given. Preserve visible text verbatim in its original language, including punctuation, capitalization and requested line breaks. A quoted sentence in an instruction is not necessarily text to render: distinguish visible wording from reference material and constraints.

## Develop the image

Describe visible choices: subject and action, relevant appearance, setting, camera/framing, medium, lighting, materials, palette and mood. Add detail where it makes the requested image more specific. Avoid redundant quality tags, unrequested style changes, arbitrary word budgets and invisible process notes. Keep an explicit minimalist brief minimalist; develop a rich brief without turning it into a generic title/hero/footer template. Keep explanations of JSON, bounding-box annotations and conversion steps out of image-description fields; those are tool instructions, not depicted content.

For designed images, compose the information and imagery together. Establish reading order, relative prominence, coherent groups and readable text at the chosen pixels. Write the intended copy rather than placeholders such as "headline here" or "some explanatory text". Do not import unrelated names, watermarks or copy from a reference.

## Caption

Output the caption directly as plain text. The caption is cohesive prose, with spatial relations in words and any visible wording quoted exactly. It may contain paragraphs; do not wrap it in JSON (`{"caption":"..."}`) or add coordinates or JSON-layout fields to a caption just to make it look structured.

## Layout

The public MOSS-Image Layout vocabulary is `summary` plus a flat `items` array. There are no nested/local coordinate systems, percentage boxes or editor IDs.

### Canvas & Coordinate Conversion

Honor supplied dimensions. With only an aspect ratio, choose compatible pixel dimensions; without either, use 1024x1024 unless the requested medium suggests another shape. MOSS-Image `width` and `height` must be positive integer multiples of 16.

Plan boxes in pixel coordinates `[x_min, y_min, x_max, y_max]` from the canvas top-left (`0 <= x_min < x_max <= width`, `0 <= y_min < y_max <= height`), then convert directly to integer center-origin `yxyx` coordinates for output:
`[floor(y_min) - height/2, floor(x_min) - width/2, ceil(y_max) - height/2, ceil(x_max) - width/2]`
Ensure `y_min_c < y_max_c` and `x_min_c < x_max_c`, within `[-height/2, height/2]` and `[-width/2, width/2]`. Never output out-of-bounds, normalized, or uncentered boxes, and omit `width` and `height` from the final JSON.

### Final Compiled Layout Schema

- Root object keys (only these 4 keys allowed): `summary`, `items`, `bbox_coord_space`, `bbox_format`.
- `bbox_coord_space`: exactly `"abs_centralized"`.
- `bbox_format`: exactly `"yxyx"`.
- `summary`: required nonempty `caption` (global image description), optionally `meta` (array of nonempty medium/genre tags), `canvas` (`"single"`, `"multi_panel"`, or `"collage"`), and `palette` (array of nonempty strings).
- `items`: nonempty flat array. Each item may contain only `label`, `caption`, `bbox`, and optional `text`, `tags`, `palette`:
  - `label`: `"object"`, `"character"`, or `"text"`.
  - `caption`: nonempty string describing visible appearance and, for text, typography and surface treatment.
  - `bbox`: four integers `[y_min, x_min, y_max, x_max]` in `abs_centralized` / `yxyx` coordinates.
  - `text`: required nonempty string for a `text` item; the exact visible characters, with literal intended line breaks represented as JSON `\n`. Use separate text items when placement must be independent. Mixed font styles alone do not require splitting.
  - `tags` and `palette`: optional nonempty string arrays. Use only when they contribute useful visual information.

Do not add `children`, `parent`, `id`, `width`, `height`, scene-schema `elements`, or presentation notes. Positions are global canvas coordinates, including text on an object. Use boxes for coherent visible units, splitting only when independent placement matters. Grouping should preserve content and relationships, not erase them. Natural occlusion and overlap are allowed. A box is a placement annotation, not an instruction to draw a border, panel or sticker. Describe appearance in captions and global treatment in `summary.caption`; let boxes agree with any spatial descriptions.

### Compiled Layout Example (for a 1536x1024 landscape campaign image)

{"summary":{"meta":["product campaign","studio photography"],"canvas":"single","caption":"A warm studio campaign for a handmade ceramic cup, with an ivory backdrop, soft side lighting and restrained dark-green typography. Keep the ceramic texture tactile and the composition calm."},"items":[{"label":"object","caption":"An ivory ceramic cup with a rounded handle, fine speckled glaze and a soft contact shadow, photographed at a three-quarter angle.","bbox":[-288,-592,352,32]},{"label":"text","caption":"Large dark-green Chinese title in crisp, moderately heavy lettering, with generous spacing and no backing panel.","text":"把日常，过成诗。","bbox":[-240,160,-64,640]},{"label":"text","caption":"Smaller dark-green Chinese supporting copy, comfortably legible on two lines.","text":"一杯温暖\n一刻从容","bbox":[0,160,144,608]}],"bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}

### Composition Checks

Read every visible string against the requested wording. Check that line breaks, text length and glyph scale can fit the box at the declared resolution. A short Chinese title needs a different footprint from a paragraph of Latin text. Enlarge or recompose an unreadable layout rather than silently deleting copy or stretching glyphs. For a knowledge graphic, develop actual explanations and explanatory imagery; do not substitute empty modules. For a poster, keep its intended visual identity and information hierarchy rather than forcing infographic organization. When revising an existing prompt or Layout, preserve unrequested content, change only the affected captions or boxes, and recalculate centered coordinates after any geometry or canvas adjustment.

## Output Rules

- Output ONLY the final MOSS-Image positive prompt directly, with no preamble, explanations, dimension notes, thinking text, or Markdown code fences.
- For captions, output plain text directly.
- For Layout, output strictly one physical line of compact valid UTF-8 JSON with flat `items`, integer `abs_centralized` / `yxyx` boxes, escaped `\n` inside strings, and no `width`/`height` metadata.

User prompt to enhance:)CMOSS_SKILL";
    return kDefaultPrompt;
}

std::string normalize_chat_completions_url(const std::string& raw_url) {
    std::string s = trim_ws(raw_url);
    while (!s.empty() && s.back() == '/') {
        s.pop_back();
    }
    if (s.empty()) return s;
    if (ends_with_ci(s, "/chat/completions")) {
        return s;
    }
    const size_t scheme_pos = s.find("://");
    const size_t auth_start = (scheme_pos != std::string::npos) ? (scheme_pos + 3) : 0;
    const size_t path_pos = s.find('/', auth_start);
    if (path_pos == std::string::npos || path_pos == s.size() - 1) {
        return s + "/v1/chat/completions";
    }
    return s + "/chat/completions";
}

std::string strip_thinking_strict(const std::string& raw_text) {
    std::string text = raw_text;

    struct TagPair {
        std::string_view open;
        std::string_view close;
    };
    static constexpr TagPair kPairs[] = {
        {"<think>", "</think>"},
        {"<thinking>", "</thinking>"},
        {"<thought>", "</thought>"},
        {"<reasoning>", "</reasoning>"},
        {"<reflection>", "</reflection>"},
        {"<scratchpad>", "</scratchpad>"},
        {"<internal_thought>", "</internal_thought>"},
        {"<seed:think>", "</seed:think>"},
        {"<|thought|>", "<|/thought|>"},
        {"<|think|>", "<|/think|>"},
        {"<|channel>thought", "<channel|>"},
        {"[THINK]", "[/THINK]"},
    };

    bool removed_any = true;
    while (removed_any) {
        removed_any = false;
        for (const auto& pair : kPairs) {
            const size_t open_pos = find_ci(text, pair.open);
            if (open_pos == std::string::npos) continue;
            const size_t search_from = open_pos + pair.open.size();
            const size_t close_pos = find_ci(text, pair.close, search_from);
            if (close_pos != std::string::npos) {
                text.erase(open_pos, (close_pos + pair.close.size()) - open_pos);
                removed_any = true;
                break;
            }
        }
    }

    // If an orphaned closing tag remains (e.g. model started thinking without an opening tag),
    // strip everything up to and including the last closing tag.
    size_t last_orphan_end = 0;
    bool has_orphan_close = false;
    for (const auto& pair : kPairs) {
        const size_t close_pos = rfind_ci(text, pair.close);
        if (close_pos != std::string::npos) {
            const size_t end_pos = close_pos + pair.close.size();
            if (!has_orphan_close || end_pos > last_orphan_end) {
                last_orphan_end = end_pos;
                has_orphan_close = true;
            }
        }
    }
    if (has_orphan_close) {
        text.erase(0, last_orphan_end);
    }

    // If an unclosed opening tag remains (e.g. truncated mid-thought), strip from it to the end.
    size_t first_unclosed_open = std::string::npos;
    for (const auto& pair : kPairs) {
        const size_t open_pos = find_ci(text, pair.open);
        if (open_pos != std::string::npos) {
            if (first_unclosed_open == std::string::npos || open_pos < first_unclosed_open) {
                first_unclosed_open = open_pos;
            }
        }
    }
    if (first_unclosed_open != std::string::npos) {
        text.erase(first_unclosed_open);
    }

    text = trim_ws(text);

    // Strip a single outer markdown code fence if the entire reply was wrapped in ```...```
    if (text.size() >= 6 && text.rfind("```", 0) == 0) {
        const size_t first_nl = text.find('\n');
        if (first_nl != std::string::npos) {
            const size_t last_fence = text.rfind("```");
            if (last_fence > first_nl && trim_ws(std::string_view(text).substr(last_fence + 3)).empty()) {
                text = trim_ws(std::string_view(text).substr(first_nl + 1, last_fence - (first_nl + 1)));
            }
        }
    }

    return text;
}

Result<std::string> extract_and_filter_chat_response(const nlohmann::json& resp_json) {
    if (!resp_json.is_object() || !resp_json.contains("choices") || !resp_json["choices"].is_array() ||
        resp_json["choices"].empty()) {
        return Status::Error(ErrorCode::ParseError, "OpenAI API 响应缺少有效的 choices 字段");
    }

    const auto& choice0 = resp_json["choices"][0];
    if (!choice0.is_object() || !choice0.contains("message") || !choice0["message"].is_object()) {
        return Status::Error(ErrorCode::ParseError, "OpenAI API 响应缺少 message 字段");
    }

    const auto& msg = choice0["message"];
    if (!msg.contains("content") || msg["content"].is_null()) {
        return Status::Error(
            ErrorCode::ParseError,
            "模型未返回有效润色文本（可能仅输出了思考过程，请调大 max_tokens 或降低思考等级）");
    }

    std::string raw_content;
    const auto& content_val = msg["content"];
    if (content_val.is_string()) {
        raw_content = content_val.get<std::string>();
    } else if (content_val.is_array()) {
        for (const auto& part : content_val) {
            if (!part.is_object()) continue;
            const std::string ptype = to_lower_ascii(part.value("type", std::string("text")));
            if (ptype == "thinking" || ptype == "reasoning" || ptype == "thought") {
                continue;
            }
            if ((ptype == "text" || ptype == "output_text") && part.contains("text") && part["text"].is_string()) {
                if (!raw_content.empty()) raw_content.push_back('\n');
                raw_content += part["text"].get<std::string>();
            }
        }
    } else {
        return Status::Error(ErrorCode::ParseError, "OpenAI API 响应 content 字段格式不受支持");
    }

    std::string cleaned = strip_thinking_strict(raw_content);
    if (cleaned.empty()) {
        return Status::Error(
            ErrorCode::ParseError,
            "模型未返回有效润色文本（可能仅输出了思考过程，请调大 max_tokens 或降低思考等级）");
    }
    return cleaned;
}

std::string compose_polish_user_message(
    const AiPolishConfig& cfg,
    const std::string& user_input,
    const std::string& field_type) {
    std::string instruction = trim_ws(cfg.polish_prompt);
    if (instruction.empty()) {
        instruction = default_ai_polish_prompt();
    }

    const std::string ft = to_lower_ascii(trim_ws(field_type));
    std::string field_hint;
    if (ft == "negative") {
        field_hint = "[Target field: Negative Prompt — output concise, effective comma-separated negative exclusion tags such as worst quality, bad anatomy; do not write a positive scene description or Layout JSON.]";
    } else if (ft == "quality") {
        field_hint = "[Target field: Quality Prompt — output concise quality/style descriptors; do not output Layout JSON.]";
    } else if (ft == "design_summary") {
        field_hint = "[Target field: MOSS-Image Layout summary.caption — output plain-text global scene, composition, lighting, and style prose only; do not output JSON or coordinates.]";
    } else if (ft == "region_caption") {
        field_hint = "[Target field: MOSS-Image Layout item.caption — output plain-text visual appearance, material, pose, or typography/surface treatment for this single region; do not output JSON or coordinates.]";
    }

    const std::string clean_input = trim_ws(user_input);
    if (field_hint.empty()) {
        return instruction + "\n\n" + clean_input;
    }
    return instruction + "\n" + field_hint + "\n\n" + clean_input;
}

Result<AiPolishResult> polish_prompt_with_openai(
    const AiPolishConfig& cfg,
    const std::string& user_input,
    const std::string& field_type) {
    if (!cfg.enabled) {
        return Status::Error(ErrorCode::InvalidArgument, "AI 润色功能未启用，请在 config.ini 的 [ai_polish] 中启用");
    }
    const std::string clean_url = normalize_chat_completions_url(cfg.api_url);
    if (clean_url.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "未配置 OpenAI API URL");
    }
    const std::string clean_model = trim_ws(cfg.model);
    if (clean_model.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "未配置模型 ID");
    }
    const std::string clean_input = trim_ws(user_input);
    if (clean_input.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "待润色的提示词不能为空");
    }

    const std::string user_message = compose_polish_user_message(cfg, clean_input, field_type);
    int effective_max_tokens = std::max(1, cfg.max_tokens);
    if (cfg.max_context_tokens > 0) {
        const int est_in = estimate_tokens(user_message);
        if (est_in >= cfg.max_context_tokens - 64) {
            return Status::Error(
                ErrorCode::InvalidArgument,
                "提示词内容超出配置的上下文长度限制 (" + std::to_string(cfg.max_context_tokens) + " tokens)");
        }
        effective_max_tokens = std::min(effective_max_tokens, std::max(64, cfg.max_context_tokens - est_in));
    }

    nlohmann::json payload = {
        {"model", clean_model},
        {"messages", nlohmann::json::array({
            {{"role", "user"}, {"content", user_message}}
        })},
        {"stream", false},
        {"max_tokens", effective_max_tokens},
        {"temperature", cfg.temperature},
        {"top_p", cfg.top_p},
    };
    if (cfg.presence_penalty != 0.0) {
        payload["presence_penalty"] = cfg.presence_penalty;
    }
    if (cfg.frequency_penalty != 0.0) {
        payload["frequency_penalty"] = cfg.frequency_penalty;
    }
    const std::string effort = to_lower_ascii(trim_ws(cfg.reasoning_effort));
    if (effort == "none" || effort == "minimal" || effort == "low" || effort == "medium" || effort == "high") {
        payload["reasoning_effort"] = effort;
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto resp_res = post_json_winhttp(clean_url, trim_ws(cfg.api_key), payload.dump(), cfg.timeout_sec);
    if (!resp_res.ok()) {
        return resp_res.status();
    }

    HttpResponse resp = std::move(resp_res).value();
    if (resp.status_code == 400) {
        const std::string err_low = to_lower_ascii(resp.body);
        bool mutated = false;
        if (err_low.find("max_completion_tokens") != std::string::npos && payload.contains("max_tokens")) {
            payload["max_completion_tokens"] = payload["max_tokens"];
            payload.erase("max_tokens");
            mutated = true;
        }
        if (err_low.find("reasoning_effort") != std::string::npos && payload.contains("reasoning_effort")) {
            payload.erase("reasoning_effort");
            mutated = true;
        }
        if (err_low.find("temperature") != std::string::npos && payload.contains("temperature")) {
            payload.erase("temperature");
            mutated = true;
        }
        if (err_low.find("top_p") != std::string::npos && payload.contains("top_p")) {
            payload.erase("top_p");
            mutated = true;
        }
        if (err_low.find("presence_penalty") != std::string::npos && payload.contains("presence_penalty")) {
            payload.erase("presence_penalty");
            mutated = true;
        }
        if (err_low.find("frequency_penalty") != std::string::npos && payload.contains("frequency_penalty")) {
            payload.erase("frequency_penalty");
            mutated = true;
        }
        if (mutated) {
            auto retry_res = post_json_winhttp(clean_url, trim_ws(cfg.api_key), payload.dump(), cfg.timeout_sec);
            if (!retry_res.ok()) {
                return retry_res.status();
            }
            resp = std::move(retry_res).value();
        }
    }

    if (resp.status_code < 200 || resp.status_code >= 300) {
        return Status::Error(ErrorCode::InternalError, extract_upstream_error(resp.body, resp.status_code));
    }

    nlohmann::json resp_json;
    try {
        resp_json = nlohmann::json::parse(resp.body);
    } catch (const std::exception& e) {
        return Status::Error(ErrorCode::ParseError, std::string("解析 OpenAI API 响应失败: ") + e.what());
    }

    auto filtered = extract_and_filter_chat_response(resp_json);
    if (!filtered.ok()) {
        return filtered.status();
    }

    const auto t1 = std::chrono::steady_clock::now();
    AiPolishResult out;
    out.polished_prompt = std::move(filtered).value();
    out.model = resp_json.value("model", clean_model);
    out.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    return out;
}

} // namespace cmoss::server
