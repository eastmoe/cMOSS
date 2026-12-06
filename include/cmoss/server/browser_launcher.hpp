#pragma once

#include <string>
#include <vector>

namespace cmoss::server {

// Formats an HTTP URL for `host` and `port`, wrapping bare IPv6 literals in brackets.
std::string format_http_url(const std::string& host, int port);

// Builds a browser-navigable HTTP URL, mapping wildcard bind addresses
// (e.g. "0.0.0.0", "*", "::") to loopback ("127.0.0.1" or "::1").
std::string build_browser_url(const std::string& host, int port);

// Reconstructs a Windows command line for process restart, stripping any prior
// "--open" / "--no-open" flags and appending "--no-open" to prevent duplicate tabs.
std::wstring build_restart_command_line(
    const std::vector<std::string>& args,
    const std::wstring& fallback_exe_path = {});

// Opens an HTTP/HTTPS URL in the system default browser via ShellExecuteExW.
bool open_in_default_browser(const std::string& url, std::string* out_error = nullptr);

} // namespace cmoss::server
