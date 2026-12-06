#include "cmoss/server/browser_launcher.hpp"

#include <windows.h>
#include <objbase.h>
#include <shellapi.h>

#include <algorithm>
#include <cctype>

namespace cmoss::server {

namespace {

std::string trim_ascii_ws(std::string s) {
    auto is_sp = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.front()))) {
        s.erase(s.begin());
    }
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.back()))) {
        s.pop_back();
    }
    return s;
}

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (needed <= 1) return {};
    std::wstring out(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), needed);
    return out;
}

std::wstring quote_windows_arg(const std::wstring& arg) {
    if (arg.empty()) {
        return L"\"\"";
    }
    const bool needs_quotes = arg.find_first_of(L" \t\n\v\"") != std::wstring::npos;
    if (!needs_quotes) {
        return arg;
    }

    std::wstring out;
    out.push_back(L'"');
    for (auto it = arg.begin();; ++it) {
        size_t num_backslashes = 0;
        while (it != arg.end() && *it == L'\\') {
            ++it;
            ++num_backslashes;
        }
        if (it == arg.end()) {
            out.append(num_backslashes * 2, L'\\');
            break;
        } else if (*it == L'"') {
            out.append(num_backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(num_backslashes, L'\\');
            out.push_back(*it);
        }
    }
    out.push_back(L'"');
    return out;
}

bool starts_with_http_scheme(const std::string& url) {
    auto eq_ci = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
    };
    auto has_prefix = [&](const std::string& prefix) {
        return url.size() >= prefix.size() &&
               std::equal(prefix.begin(), prefix.end(), url.begin(), eq_ci);
    };
    return has_prefix("http://") || has_prefix("https://");
}

struct ComApartmentGuard {
    HRESULT hr = E_FAIL;
    ComApartmentGuard() {
        hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    }
    ~ComApartmentGuard() {
        if (SUCCEEDED(hr)) {
            CoUninitialize();
        }
    }
    ComApartmentGuard(const ComApartmentGuard&) = delete;
    ComApartmentGuard& operator=(const ComApartmentGuard&) = delete;
};

} // namespace

std::string format_http_url(const std::string& host, int port) {
    std::string h = trim_ascii_ws(host);
    if (h.empty()) {
        h = "127.0.0.1";
    }
    if (h.find(':') != std::string::npos && !(h.front() == '[' && h.back() == ']')) {
        h = "[" + h + "]";
    }
    return "http://" + h + ":" + std::to_string(port);
}

std::string build_browser_url(const std::string& host, int port) {
    std::string h = trim_ascii_ws(host);
    if (h.empty() || h == "0.0.0.0" || h == "*") {
        h = "127.0.0.1";
    } else if (h == "::" || h == "[::]" || h == "0:0:0:0:0:0:0:0" || h == "[0:0:0:0:0:0:0:0]") {
        h = "::1";
    }
    return format_http_url(h, port);
}

std::wstring build_restart_command_line(
    const std::vector<std::string>& args,
    const std::wstring& fallback_exe_path) {
    std::vector<std::wstring> cmd_parts;
    if (!args.empty() && !args[0].empty()) {
        cmd_parts.push_back(utf8_to_wide(args[0]));
    } else if (!fallback_exe_path.empty()) {
        cmd_parts.push_back(fallback_exe_path);
    }

    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--open" || args[i] == "--no-open") {
            continue;
        }
        cmd_parts.push_back(utf8_to_wide(args[i]));
    }
    cmd_parts.emplace_back(L"--no-open");

    std::wstring cmdline;
    for (size_t i = 0; i < cmd_parts.size(); ++i) {
        if (i > 0) {
            cmdline.push_back(L' ');
        }
        cmdline += quote_windows_arg(cmd_parts[i]);
    }
    return cmdline;
}

bool open_in_default_browser(const std::string& url, std::string* out_error) {
    if (!starts_with_http_scheme(url)) {
        if (out_error) {
            *out_error = "Refusing to open non-HTTP(S) URL: " + url;
        }
        return false;
    }

    const std::wstring wurl = utf8_to_wide(url);
    if (wurl.empty()) {
        if (out_error) {
            *out_error = "Failed to convert URL to UTF-16";
        }
        return false;
    }

    ComApartmentGuard com_guard;

    SHELLEXECUTEINFOW sei{};
    sei.cbSize = sizeof(sei);
    sei.fMask = SEE_MASK_NOASYNC | SEE_MASK_FLAG_NO_UI;
    sei.lpVerb = L"open";
    sei.lpFile = wurl.c_str();
    sei.nShow = SW_SHOWNORMAL;

    if (!ShellExecuteExW(&sei)) {
        const DWORD err = GetLastError();
        if (out_error) {
            *out_error = "ShellExecuteExW failed with Win32 error " + std::to_string(err);
        }
        return false;
    }
    return true;
}

} // namespace cmoss::server
