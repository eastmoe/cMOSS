#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace cmoss::server {

struct EmbeddedAssetView {
    const char* data = nullptr;
    size_t size = 0;
    std::string content_type;
    std::string owned_buffer;
    bool found = false;
};

class EmbeddedAssets {
public:
    explicit EmbeddedAssets(std::string disk_override_dir = "");

    // Resolves URL path (e.g. "/", "/css/liquid_glass.css", "/js/app.js") from disk override
    // if configured, or directly from Win32 RT_RCDATA embedded resources.
    EmbeddedAssetView get(std::string_view url_path) const;

    bool has_disk_override() const { return !disk_override_dir_.empty(); }
    const std::string& disk_override_dir() const { return disk_override_dir_; }

private:
    std::string disk_override_dir_;
};

} // namespace cmoss::server
