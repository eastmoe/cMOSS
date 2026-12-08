#include "cmoss/server/mhtml_parser.hpp"
#include "cmoss/format/mmap_file.hpp"
#include "cmoss/server/model_registry.hpp"

#include <windows.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>

namespace cmoss::server {

namespace fs = std::filesystem;

namespace {

fs::path utf8_to_path(const std::string& s) {
    return fs::path(std::u8string(s.begin(), s.end()));
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string trim_ascii(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return std::string(s);
}

std::string strip_quotes(std::string_view s) {
    std::string t = trim_ascii(s);
    if (t.size() >= 2 && ((t.front() == '"' && t.back() == '"') || (t.front() == '\'' && t.back() == '\''))) {
        return t.substr(1, t.size() - 2);
    }
    return t;
}

std::string strip_angle_brackets(std::string_view s) {
    std::string t = trim_ascii(s);
    if (t.size() >= 2 && t.front() == '<' && t.back() == '>') {
        return t.substr(1, t.size() - 2);
    }
    return t;
}

// Find "\r\n\r\n" or "\n\n" separating headers from body.
// Returns {header_end_pos, body_start_pos}, or {npos, npos} if not found.
std::pair<size_t, size_t> find_header_body_split(std::string_view sv, size_t start = 0) {
    for (size_t i = start; i < sv.size(); ++i) {
        if (sv[i] == '\n') {
            if (i + 1 < sv.size() && sv[i + 1] == '\n') {
                return {i, i + 2};
            }
            if (i + 2 < sv.size() && sv[i + 1] == '\r' && sv[i + 2] == '\n') {
                return {i, i + 3};
            }
        }
    }
    return {std::string_view::npos, std::string_view::npos};
}

// Unfolds RFC 822 header block into (lowercase_name, value) pairs.
std::vector<std::pair<std::string, std::string>> parse_mime_headers(std::string_view header_block) {
    std::vector<std::pair<std::string, std::string>> result;
    std::vector<std::string> unfolded_lines;

    size_t pos = 0;
    while (pos < header_block.size()) {
        size_t eol = header_block.find('\n', pos);
        if (eol == std::string_view::npos) eol = header_block.size();
        std::string_view line = header_block.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        pos = (eol < header_block.size()) ? (eol + 1) : eol;

        if (!line.empty() && (line.front() == ' ' || line.front() == '\t') && !unfolded_lines.empty()) {
            // Continuation line
            std::string trimmed = trim_ascii(line);
            if (!trimmed.empty()) {
                unfolded_lines.back().push_back(' ');
                unfolded_lines.back().append(trimmed);
            }
        } else if (!line.empty()) {
            unfolded_lines.emplace_back(line);
        }
    }

    for (const auto& line : unfolded_lines) {
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string name = to_lower_ascii(trim_ascii(std::string_view(line).substr(0, colon)));
        std::string val = trim_ascii(std::string_view(line).substr(colon + 1));
        result.emplace_back(std::move(name), std::move(val));
    }
    return result;
}

std::string extract_header_param(std::string_view header_val, std::string_view param_name_lower) {
    const std::string lower = to_lower_ascii(header_val);
    size_t pos = 0;
    while (pos < lower.size()) {
        size_t semi = lower.find(';', pos);
        if (semi == std::string::npos) break;
        pos = semi + 1;
        while (pos < lower.size() && (lower[pos] == ' ' || lower[pos] == '\t')) ++pos;

        if (lower.compare(pos, param_name_lower.size(), param_name_lower) == 0) {
            size_t eq = pos + param_name_lower.size();
            while (eq < lower.size() && (lower[eq] == ' ' || lower[eq] == '\t')) ++eq;
            if (eq < lower.size() && lower[eq] == '=') {
                size_t val_start = eq + 1;
                while (val_start < header_val.size() && (header_val[val_start] == ' ' || header_val[val_start] == '\t')) {
                    ++val_start;
                }
                if (val_start < header_val.size() && header_val[val_start] == '"') {
                    size_t val_end = header_val.find('"', val_start + 1);
                    if (val_end != std::string_view::npos) {
                        return std::string(header_val.substr(val_start + 1, val_end - val_start - 1));
                    }
                }
                size_t val_end = header_val.find(';', val_start);
                if (val_end == std::string_view::npos) val_end = header_val.size();
                return trim_ascii(header_val.substr(val_start, val_end - val_start));
            }
        }
    }
    return {};
}

std::string extract_media_type(std::string_view content_type) {
    size_t semi = content_type.find(';');
    std::string_view mt = (semi == std::string_view::npos) ? content_type : content_type.substr(0, semi);
    return to_lower_ascii(trim_ascii(mt));
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    return -1;
}

std::string decode_quoted_printable(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '=') {
            if (i + 1 < input.size() && input[i + 1] == '\n') {
                i += 1;
                continue;
            }
            if (i + 2 < input.size() && input[i + 1] == '\r' && input[i + 2] == '\n') {
                i += 2;
                continue;
            }
            if (i + 2 < input.size()) {
                const int hi = hex_val(input[i + 1]);
                const int lo = hex_val(input[i + 2]);
                if (hi >= 0 && lo >= 0) {
                    out.push_back(static_cast<char>((hi << 4) | lo));
                    i += 2;
                    continue;
                }
            }
        }
        out.push_back(input[i]);
    }
    return out;
}

std::string decode_base64(std::string_view input) {
    static const int kDecTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };

    std::string out;
    out.reserve((input.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : input) {
        if (c == '=') break;
        const int d = kDecTable[c];
        if (d == -1) continue;
        val = (val << 6) + static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

std::string read_and_decode_part(const MhtmlArchiveIndex& idx, size_t part_index) {
    const auto& part = idx.parts[part_index];
    std::ifstream ifs(utf8_to_path(idx.path), std::ios::binary);
    if (!ifs) return {};

    ifs.seekg(static_cast<std::streamoff>(part.body_offset), std::ios::beg);
    std::string raw(static_cast<size_t>(part.body_length), '\0');
    if (part.body_length > 0) {
        ifs.read(raw.data(), static_cast<std::streamsize>(part.body_length));
        raw.resize(static_cast<size_t>(ifs.gcount()));
    }

    if (part.transfer_encoding == "quoted-printable") {
        return decode_quoted_printable(raw);
    }
    if (part.transfer_encoding == "base64") {
        return decode_base64(raw);
    }
    return raw;
}

std::string unescape_html_basic(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '&') {
            if (s.substr(i, 5) == "&amp;") {
                out.push_back('&');
                i += 4;
                continue;
            }
            if (s.substr(i, 4) == "&lt;") {
                out.push_back('<');
                i += 3;
                continue;
            }
            if (s.substr(i, 4) == "&gt;") {
                out.push_back('>');
                i += 3;
                continue;
            }
            if (s.substr(i, 6) == "&quot;") {
                out.push_back('"');
                i += 5;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

std::string resolve_uri_against_base(const std::string& raw_uri, const std::string& base_url) {
    const std::string uri = trim_ascii(raw_uri);
    if (uri.empty()) return {};
    const std::string lower = to_lower_ascii(uri);
    if (lower.starts_with("cid:") || lower.starts_with("data:") || lower.starts_with("blob:") ||
        lower.starts_with("http://") || lower.starts_with("https://") || lower.starts_with("javascript:") ||
        uri.front() == '#') {
        return uri;
    }
    if (base_url.empty()) return uri;

    const size_t scheme_pos = base_url.find("://");
    if (scheme_pos == std::string::npos) return uri;
    const std::string scheme = base_url.substr(0, scheme_pos);
    const size_t auth_start = scheme_pos + 3;
    const size_t path_start = base_url.find('/', auth_start);
    const std::string origin = (path_start == std::string::npos) ? base_url : base_url.substr(0, path_start);

    if (uri.starts_with("//")) {
        return scheme + ":" + uri;
    }
    if (uri.front() == '/') {
        return origin + uri;
    }

    // Relative path
    std::string base_path = (path_start == std::string::npos) ? "/" : base_url.substr(path_start);
    const size_t q = base_path.find('?');
    if (q != std::string::npos) base_path.resize(q);
    const size_t slash = base_path.rfind('/');
    std::string dir = (slash == std::string::npos) ? "/" : base_path.substr(0, slash + 1);

    std::string combined = dir + uri;
    // Normalize ./ and ../ segments
    std::vector<std::string> segs;
    size_t i = 0;
    const size_t q2 = combined.find('?');
    std::string query;
    if (q2 != std::string::npos) {
        query = combined.substr(q2);
        combined.resize(q2);
    }
    while (i < combined.size()) {
        while (i < combined.size() && combined[i] == '/') ++i;
        if (i >= combined.size()) break;
        size_t j = combined.find('/', i);
        if (j == std::string::npos) j = combined.size();
        std::string seg = combined.substr(i, j - i);
        if (seg == "..") {
            if (!segs.empty()) segs.pop_back();
        } else if (seg != ".") {
            segs.push_back(std::move(seg));
        }
        i = j;
    }
    std::string norm_path = "/";
    for (size_t k = 0; k < segs.size(); ++k) {
        if (k > 0) norm_path.push_back('/');
        norm_path.append(segs[k]);
    }
    return origin + norm_path + query;
}

const MhtmlPartMeta* lookup_part(
    const MhtmlArchiveIndex& idx,
    const std::string& raw_uri,
    const std::string& base_url) {
    const std::string clean = unescape_html_basic(trim_ascii(raw_uri));
    if (clean.empty()) return nullptr;
    auto it = idx.uri_to_part.find(clean);
    if (it != idx.uri_to_part.end()) {
        return &idx.parts[it->second];
    }
    const std::string resolved = resolve_uri_against_base(clean, base_url);
    if (!resolved.empty() && resolved != clean) {
        it = idx.uri_to_part.find(resolved);
        if (it != idx.uri_to_part.end()) {
            return &idx.parts[it->second];
        }
    }
    return nullptr;
}

std::string make_part_url(const std::string& encoded_lora_id, size_t part_idx, bool html_escape) {
    std::string out = "/api/lora-info-part?id=" + encoded_lora_id;
    out.append(html_escape ? "&amp;part=" : "&part=");
    out.append(std::to_string(part_idx));
    return out;
}

std::string rewrite_css_urls(
    std::string_view css,
    const MhtmlArchiveIndex& idx,
    const std::string& encoded_lora_id,
    const std::string& base_url,
    bool html_escape) {
    std::string out;
    out.reserve(css.size() + 128);
    const std::string lower = to_lower_ascii(css);
    size_t pos = 0;

    while (pos < css.size()) {
        const size_t url_pos = lower.find("url(", pos);
        const size_t imp_pos = lower.find("@import", pos);

        size_t next = std::string::npos;
        bool is_import = false;
        if (url_pos != std::string::npos && (imp_pos == std::string::npos || url_pos < imp_pos)) {
            next = url_pos;
        } else if (imp_pos != std::string::npos) {
            next = imp_pos;
            is_import = true;
        }

        if (next == std::string::npos) {
            out.append(css.substr(pos));
            break;
        }

        if (!is_import) {
            out.append(css.substr(pos, next - pos + 4)); // includes "url("
            size_t cur = next + 4;
            while (cur < css.size() && (css[cur] == ' ' || css[cur] == '\t' || css[cur] == '\r' || css[cur] == '\n')) {
                ++cur;
            }
            char quote = 0;
            if (cur < css.size() && (css[cur] == '"' || css[cur] == '\'')) {
                quote = css[cur];
                ++cur;
            }
            const size_t val_start = cur;
            size_t val_end = val_start;
            if (quote != 0) {
                while (val_end < css.size() && css[val_end] != quote) ++val_end;
            } else {
                while (val_end < css.size() && css[val_end] != ')' && css[val_end] != ' ' && css[val_end] != '\t') {
                    ++val_end;
                }
            }
            const std::string uri(css.substr(val_start, val_end - val_start));
            const MhtmlPartMeta* part = lookup_part(idx, uri, base_url);
            if (part) {
                if (quote) out.push_back(quote);
                out.append(make_part_url(encoded_lora_id, part->index, html_escape));
                if (quote) out.push_back(quote);
                pos = (quote && val_end < css.size()) ? (val_end + 1) : val_end;
            } else {
                out.append(css.substr(next + 4, val_end - (next + 4)));
                pos = val_end;
            }
        } else {
            // @import "..." or @import '...'
            out.append(css.substr(pos, next - pos + 7)); // includes "@import"
            size_t cur = next + 7;
            while (cur < css.size() && (css[cur] == ' ' || css[cur] == '\t')) {
                out.push_back(css[cur]);
                ++cur;
            }
            if (cur < css.size() && (css[cur] == '"' || css[cur] == '\'')) {
                const char quote = css[cur];
                const size_t val_start = cur + 1;
                const size_t val_end = css.find(quote, val_start);
                if (val_end != std::string::npos) {
                    const std::string uri(css.substr(val_start, val_end - val_start));
                    const MhtmlPartMeta* part = lookup_part(idx, uri, base_url);
                    out.push_back(quote);
                    if (part) {
                        out.append(make_part_url(encoded_lora_id, part->index, html_escape));
                    } else {
                        out.append(uri);
                    }
                    out.push_back(quote);
                    pos = val_end + 1;
                    continue;
                }
            }
            pos = cur;
        }
    }
    return out;
}

std::string rewrite_srcset(
    std::string_view srcset,
    const MhtmlArchiveIndex& idx,
    const std::string& encoded_lora_id,
    const std::string& base_url) {
    std::string out;
    out.reserve(srcset.size() + 64);

    size_t i = 0;
    bool first = true;
    while (i < srcset.size()) {
        while (i < srcset.size() && (srcset[i] == ' ' || srcset[i] == '\t' || srcset[i] == '\r' || srcset[i] == '\n' || srcset[i] == ',')) {
            ++i;
        }
        if (i >= srcset.size()) break;

        // URL token up to whitespace
        size_t url_start = i;
        while (i < srcset.size() && srcset[i] != ' ' && srcset[i] != '\t' && srcset[i] != '\r' && srcset[i] != '\n') {
            ++i;
        }
        std::string url_tok(srcset.substr(url_start, i - url_start));
        bool had_trailing_comma = false;
        if (!url_tok.empty() && url_tok.back() == ',') {
            url_tok.pop_back();
            had_trailing_comma = true;
        }

        std::string desc;
        if (!had_trailing_comma) {
            while (i < srcset.size() && (srcset[i] == ' ' || srcset[i] == '\t')) ++i;
            if (i < srcset.size() && srcset[i] != ',') {
                // Check if this is a descriptor (e.g. 2x, 480w) rather than another URL
                size_t d_start = i;
                while (i < srcset.size() && srcset[i] != ',') ++i;
                desc = trim_ascii(srcset.substr(d_start, i - d_start));
            }
        }

        if (!first) out.append(", ");
        first = false;

        const MhtmlPartMeta* part = lookup_part(idx, url_tok, base_url);
        if (part) {
            out.append(make_part_url(encoded_lora_id, part->index, true));
        } else {
            out.append(url_tok);
        }
        if (!desc.empty()) {
            out.push_back(' ');
            out.append(desc);
        }
    }
    return out;
}

bool is_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
}

std::string strip_base_tags_and_inject_target(const std::string& html) {
    // Remove any existing <base ...> tags so they cannot hijack /api/lora-info-part URLs.
    std::string stripped;
    stripped.reserve(html.size() + 32);
    const std::string lower = to_lower_ascii(html);
    size_t pos = 0;
    while (pos < html.size()) {
        size_t lt = lower.find("<base", pos);
        if (lt == std::string::npos) {
            stripped.append(html.substr(pos));
            break;
        }
        const size_t after = lt + 5;
        const bool word_ok = (after >= lower.size()) ||
            lower[after] == ' ' || lower[after] == '\t' || lower[after] == '\r' ||
            lower[after] == '\n' || lower[after] == '>' || lower[after] == '/';
        if (!word_ok) {
            stripped.append(html.substr(pos, after - pos));
            pos = after;
            continue;
        }
        stripped.append(html.substr(pos, lt - pos));
        size_t gt = html.find('>', after);
        if (gt == std::string::npos) {
            pos = html.size();
            break;
        }
        pos = gt + 1;
    }

    const std::string lower2 = to_lower_ascii(stripped);
    const size_t head_pos = lower2.find("<head");
    if (head_pos != std::string::npos) {
        const size_t head_end = stripped.find('>', head_pos);
        if (head_end != std::string::npos) {
            std::string out;
            out.reserve(stripped.size() + 32);
            out.append(stripped.substr(0, head_end + 1));
            out.append("<base target=\"_blank\">");
            out.append(stripped.substr(head_end + 1));
            return out;
        }
    }
    return "<base target=\"_blank\">" + stripped;
}

std::string rewrite_html_for_mhtml(
    const std::string& raw_html,
    const MhtmlArchiveIndex& idx,
    const std::string& lora_id,
    const std::string& base_url) {
    const std::string html = strip_base_tags_and_inject_target(raw_html);
    const std::string encoded_id = url_encode(lora_id);
    const std::string lower = to_lower_ascii(html);

    std::string out;
    out.reserve(html.size() + 4096);

    size_t pos = 0;
    while (pos < html.size()) {
        const size_t lt = html.find('<', pos);
        if (lt == std::string::npos) {
            out.append(html.substr(pos));
            break;
        }
        out.append(html.substr(pos, lt - pos));

        // Handle HTML comments
        if (html.compare(lt, 4, "<!--") == 0) {
            size_t end_c = html.find("-->", lt + 4);
            if (end_c == std::string::npos) end_c = html.size();
            else end_c += 3;
            out.append(html.substr(lt, end_c - lt));
            pos = end_c;
            continue;
        }

        // Find end of tag (respecting quotes)
        size_t tag_end = lt + 1;
        char in_quote = 0;
        while (tag_end < html.size()) {
            const char ch = html[tag_end];
            if (in_quote) {
                if (ch == in_quote) in_quote = 0;
            } else {
                if (ch == '"' || ch == '\'') in_quote = ch;
                else if (ch == '>') {
                    ++tag_end;
                    break;
                }
            }
            ++tag_end;
        }

        const std::string_view tag_sv(html.data() + lt, tag_end - lt);
        const std::string tag_lower = to_lower_ascii(tag_sv);

        // Rewrite attributes inside tag_sv
        std::string rebuilt_tag;
        rebuilt_tag.reserve(tag_sv.size() + 64);
        size_t tpos = 0;
        while (tpos < tag_sv.size()) {
            const size_t eq = tag_sv.find('=', tpos);
            if (eq == std::string_view::npos) {
                rebuilt_tag.append(tag_sv.substr(tpos));
                break;
            }

            // Walk backwards from '=' (skipping spaces) to find attribute name
            size_t name_end = eq;
            while (name_end > tpos && (tag_sv[name_end - 1] == ' ' || tag_sv[name_end - 1] == '\t')) {
                --name_end;
            }
            size_t name_start = name_end;
            while (name_start > tpos && is_ident_char(tag_sv[name_start - 1])) {
                --name_start;
            }
            const std::string attr_name = to_lower_ascii(tag_sv.substr(name_start, name_end - name_start));

            size_t val_q = eq + 1;
            while (val_q < tag_sv.size() && (tag_sv[val_q] == ' ' || tag_sv[val_q] == '\t')) {
                ++val_q;
            }
            if (val_q >= tag_sv.size() || (tag_sv[val_q] != '"' && tag_sv[val_q] != '\'')) {
                rebuilt_tag.append(tag_sv.substr(tpos, eq + 1 - tpos));
                tpos = eq + 1;
                continue;
            }

            const char quote = tag_sv[val_q];
            const size_t val_start = val_q + 1;
            const size_t val_end = tag_sv.find(quote, val_start);
            if (val_end == std::string_view::npos) {
                rebuilt_tag.append(tag_sv.substr(tpos));
                tpos = tag_sv.size();
                break;
            }

            rebuilt_tag.append(tag_sv.substr(tpos, val_start - tpos));
            const std::string attr_val(tag_sv.substr(val_start, val_end - val_start));

            if (attr_name == "src" || attr_name == "href" || attr_name == "poster" || attr_name == "data") {
                const MhtmlPartMeta* part = lookup_part(idx, attr_val, base_url);
                if (part) {
                    rebuilt_tag.append(make_part_url(encoded_id, part->index, true));
                } else {
                    rebuilt_tag.append(attr_val);
                }
            } else if (attr_name == "srcset") {
                rebuilt_tag.append(rewrite_srcset(attr_val, idx, encoded_id, base_url));
            } else if (attr_name == "style") {
                rebuilt_tag.append(rewrite_css_urls(attr_val, idx, encoded_id, base_url, true));
            } else {
                rebuilt_tag.append(attr_val);
            }
            rebuilt_tag.push_back(quote);
            tpos = val_end + 1;
        }
        out.append(rebuilt_tag);
        pos = tag_end;

        // If this was a <style ...> tag, rewrite CSS up to </style>
        if (tag_lower.starts_with("<style") &&
            (tag_lower.size() == 7 || tag_lower[6] == ' ' || tag_lower[6] == '>')) {
            const size_t close_style = lower.find("</style", pos);
            if (close_style != std::string::npos) {
                const std::string_view css_block(html.data() + pos, close_style - pos);
                out.append(rewrite_css_urls(css_block, idx, encoded_id, base_url, false));
                pos = close_style;
            }
        }
    }

    return out;
}

Result<std::shared_ptr<const MhtmlArchiveIndex>> index_mhtml_file(
    const std::string& utf8_path,
    uint64_t file_size,
    int64_t mtime_ticks) {
    auto mmap_res = cmoss::MmapFile::open(utf8_path);
    if (!mmap_res.ok()) {
        return mmap_res.status();
    }
    const MmapFile& mm = mmap_res.value();
    const std::string_view data(reinterpret_cast<const char*>(mm.data()), static_cast<size_t>(mm.size()));

    auto [hdr_end, body_start] = find_header_body_split(data, 0);
    if (hdr_end == std::string_view::npos) {
        return Status::Error(ErrorCode::ParseError, "Invalid MHTML: missing MIME header separator");
    }

    const auto top_headers = parse_mime_headers(data.substr(0, hdr_end));
    std::string boundary;
    std::string start_cid;
    for (const auto& [k, v] : top_headers) {
        if (k == "content-type") {
            boundary = extract_header_param(v, "boundary");
            start_cid = strip_angle_brackets(extract_header_param(v, "start"));
        }
    }
    if (boundary.empty()) {
        return Status::Error(ErrorCode::ParseError, "Invalid MHTML: missing multipart boundary");
    }

    const std::string marker = "--" + boundary;
    std::vector<std::pair<size_t, size_t>> part_ranges; // [part_hdr_start, part_raw_end]

    size_t search_pos = body_start;
    size_t current_part_start = std::string_view::npos;
    while (search_pos < data.size()) {
        const size_t found = data.find(marker, search_pos);
        if (found == std::string_view::npos) break;

        // Marker must be at start of line
        const bool at_line_start = (found == 0 || data[found - 1] == '\n');
        if (!at_line_start) {
            search_pos = found + marker.size();
            continue;
        }

        const size_t after = found + marker.size();
        const bool is_end = (after + 1 < data.size() && data[after] == '-' && data[after + 1] == '-');
        size_t next_line = std::string_view::npos;
        if (after < data.size() && data[after] == '\n') {
            next_line = after + 1;
        } else if (after + 1 < data.size() && data[after] == '\r' && data[after + 1] == '\n') {
            next_line = after + 2;
        } else if (!is_end && after < data.size()) {
            search_pos = after;
            continue;
        }

        if (current_part_start != std::string_view::npos) {
            size_t part_end = found;
            if (part_end > current_part_start && data[part_end - 1] == '\n') --part_end;
            if (part_end > current_part_start && data[part_end - 1] == '\r') --part_end;
            part_ranges.emplace_back(current_part_start, part_end);
        }

        if (is_end || next_line == std::string_view::npos) {
            break;
        }
        current_part_start = next_line;
        search_pos = next_line;
    }

    if (part_ranges.empty()) {
        return Status::Error(ErrorCode::ParseError, "Invalid MHTML: no MIME parts found");
    }

    auto index = std::make_shared<MhtmlArchiveIndex>();
    index->path = utf8_path;
    index->file_size = file_size;
    index->mtime_ticks = mtime_ticks;

    bool found_root = false;
    for (size_t i = 0; i < part_ranges.size(); ++i) {
        const auto [p_start, p_end] = part_ranges[i];
        if (p_start >= p_end) continue;

        auto [ph_end, pb_start] = find_header_body_split(data.substr(0, p_end), p_start);
        if (ph_end == std::string_view::npos || pb_start > p_end) continue;

        MhtmlPartMeta meta;
        meta.index = index->parts.size();
        meta.body_offset = pb_start;
        meta.body_length = p_end - pb_start;

        const auto p_headers = parse_mime_headers(data.substr(p_start, ph_end - p_start));
        for (const auto& [k, v] : p_headers) {
            if (k == "content-type") {
                meta.content_type = v;
                meta.media_type = extract_media_type(v);
            } else if (k == "content-transfer-encoding") {
                meta.transfer_encoding = to_lower_ascii(trim_ascii(v));
            } else if (k == "content-id") {
                meta.content_id = strip_angle_brackets(v);
            } else if (k == "content-location") {
                meta.content_location = trim_ascii(v);
            }
        }
        if (meta.content_type.empty()) {
            meta.content_type = "application/octet-stream";
            meta.media_type = "application/octet-stream";
        }

        if (!meta.content_location.empty()) {
            index->uri_to_part.try_emplace(meta.content_location, meta.index);
        }
        if (!meta.content_id.empty()) {
            index->uri_to_part.try_emplace("cid:" + meta.content_id, meta.index);
            if (to_lower_ascii(meta.content_id).starts_with("cid:")) {
                index->uri_to_part.try_emplace(meta.content_id, meta.index);
            }
        }

        if (!start_cid.empty() && meta.content_id == start_cid) {
            index->root_part_index = meta.index;
            found_root = true;
        } else if (!found_root &&
                   (meta.media_type == "text/html" || meta.media_type == "application/xhtml+xml")) {
            index->root_part_index = meta.index;
            found_root = true;
        }

        index->parts.push_back(std::move(meta));
    }

    if (index->parts.empty()) {
        return Status::Error(ErrorCode::ParseError, "Invalid MHTML: no readable parts");
    }
    return std::shared_ptr<const MhtmlArchiveIndex>(std::move(index));
}

bool is_valid_utf8(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 0;
        if (c <= 0x7F) {
            len = 1;
        } else if ((c & 0xE0) == 0xC0) {
            if (c < 0xC2) return false;
            len = 2;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
        } else if ((c & 0xF8) == 0xF0) {
            if (c > 0xF4) return false;
            len = 4;
        } else {
            return false;
        }
        if (i + len > s.size()) return false;
        for (size_t k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
        }
        i += len;
    }
    return true;
}

std::string wide_to_utf8_str(const wchar_t* wbuf, int wlen) {
    if (wlen <= 0) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wbuf, wlen, nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wbuf, wlen, out.data(), needed, nullptr, nullptr);
    return out;
}

} // namespace

std::string inject_base_target_blank(const std::string& html) {
    const std::string lower = to_lower_ascii(html);
    if (lower.find("<base") != std::string::npos) {
        return html;
    }
    const size_t head_pos = lower.find("<head");
    if (head_pos != std::string::npos) {
        const size_t head_end = html.find('>', head_pos);
        if (head_end != std::string::npos) {
            std::string out;
            out.reserve(html.size() + 32);
            out.append(html.substr(0, head_end + 1));
            out.append("<base target=\"_blank\">");
            out.append(html.substr(head_end + 1));
            return out;
        }
    }
    return "<base target=\"_blank\">" + html;
}

std::string normalize_text_to_utf8(const std::string& raw_bytes) {
    if (raw_bytes.empty()) return {};

    // UTF-8 BOM
    if (raw_bytes.size() >= 3 &&
        static_cast<unsigned char>(raw_bytes[0]) == 0xEF &&
        static_cast<unsigned char>(raw_bytes[1]) == 0xBB &&
        static_cast<unsigned char>(raw_bytes[2]) == 0xBF) {
        std::string stripped = raw_bytes.substr(3);
        if (is_valid_utf8(stripped)) return stripped;
    }

    // UTF-16 LE BOM
    if (raw_bytes.size() >= 2 &&
        static_cast<unsigned char>(raw_bytes[0]) == 0xFF &&
        static_cast<unsigned char>(raw_bytes[1]) == 0xFE) {
        const size_t wcount = (raw_bytes.size() - 2) / 2;
        std::wstring ws(wcount, L'\0');
        std::memcpy(ws.data(), raw_bytes.data() + 2, wcount * 2);
        return wide_to_utf8_str(ws.data(), static_cast<int>(ws.size()));
    }

    // UTF-16 BE BOM
    if (raw_bytes.size() >= 2 &&
        static_cast<unsigned char>(raw_bytes[0]) == 0xFE &&
        static_cast<unsigned char>(raw_bytes[1]) == 0xFF) {
        const size_t wcount = (raw_bytes.size() - 2) / 2;
        std::wstring ws(wcount, L'\0');
        for (size_t i = 0; i < wcount; ++i) {
            const uint16_t hi = static_cast<unsigned char>(raw_bytes[2 + i * 2]);
            const uint16_t lo = static_cast<unsigned char>(raw_bytes[2 + i * 2 + 1]);
            ws[i] = static_cast<wchar_t>((hi << 8) | lo);
        }
        return wide_to_utf8_str(ws.data(), static_cast<int>(ws.size()));
    }

    if (is_valid_utf8(raw_bytes)) {
        return raw_bytes;
    }

    // Fallback: convert Windows ANSI/GBK (CP_ACP) to UTF-8
    const int wlen = MultiByteToWideChar(CP_ACP, 0, raw_bytes.data(), static_cast<int>(raw_bytes.size()), nullptr, 0);
    if (wlen <= 0) return raw_bytes;
    std::wstring ws(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_ACP, 0, raw_bytes.data(), static_cast<int>(raw_bytes.size()), ws.data(), wlen);
    std::string utf8 = wide_to_utf8_str(ws.data(), wlen);
    return utf8.empty() ? raw_bytes : utf8;
}

MhtmlArchiveCache::MhtmlArchiveCache(size_t max_entries)
    : max_entries_(std::max<size_t>(1, max_entries)) {}

Result<std::shared_ptr<const MhtmlArchiveIndex>> MhtmlArchiveCache::get_or_index(const std::string& mhtml_path) {
    std::error_code ec;
    const fs::path p = utf8_to_path(mhtml_path);
    const uint64_t fsize = fs::file_size(p, ec);
    if (ec) {
        return Status::Error(ErrorCode::IoError, "Unable to stat MHTML file");
    }
    const auto mtime = fs::last_write_time(p, ec);
    const int64_t mtime_ticks = ec ? 0 : static_cast<int64_t>(mtime.time_since_epoch().count());

    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            if (it->first == mhtml_path) {
                if (it->second->file_size == fsize && it->second->mtime_ticks == mtime_ticks) {
                    lru_.splice(lru_.begin(), lru_, it);
                    return it->second;
                }
                lru_.erase(it);
                break;
            }
        }
    }

    auto indexed = index_mhtml_file(mhtml_path, fsize, mtime_ticks);
    if (!indexed.ok()) {
        return indexed.status();
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            if (it->first == mhtml_path) {
                lru_.erase(it);
                break;
            }
        }
        lru_.emplace_front(mhtml_path, indexed.value());
        while (lru_.size() > max_entries_) {
            lru_.pop_back();
        }
    }
    return indexed;
}

Result<std::string> MhtmlArchiveCache::render_root_html(const std::string& mhtml_path, const std::string& lora_id) {
    auto idx_res = get_or_index(mhtml_path);
    if (!idx_res.ok()) {
        return idx_res.status();
    }
    const auto& idx = *idx_res.value();
    if (idx.root_part_index >= idx.parts.size()) {
        return Status::Error(ErrorCode::ParseError, "Invalid MHTML root part index");
    }
    const std::string raw_html = read_and_decode_part(idx, idx.root_part_index);
    const std::string& base_url = idx.parts[idx.root_part_index].content_location;
    return rewrite_html_for_mhtml(raw_html, idx, lora_id, base_url);
}

Result<MhtmlRenderedContent> MhtmlArchiveCache::read_part(
    const std::string& mhtml_path,
    const std::string& lora_id,
    size_t part_index) {
    auto idx_res = get_or_index(mhtml_path);
    if (!idx_res.ok()) {
        return idx_res.status();
    }
    const auto& idx = *idx_res.value();
    if (part_index >= idx.parts.size()) {
        return Status::Error(ErrorCode::InvalidArgument, "MHTML part index out of range");
    }
    const auto& part = idx.parts[part_index];
    std::string decoded = read_and_decode_part(idx, part_index);
    if (part.media_type == "text/css") {
        decoded = rewrite_css_urls(decoded, idx, url_encode(lora_id), part.content_location, false);
    }
    return MhtmlRenderedContent{std::move(decoded), part.content_type};
}

} // namespace cmoss::server
