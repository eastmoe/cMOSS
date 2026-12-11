#include "cmoss/server/embedded_assets.hpp"
#include "cmoss/server/resource_ids.hpp"

#include <windows.h>

#include <filesystem>
#include <fstream>
#include <sstream>

namespace cmoss::server {

namespace {

struct AssetEntry {
    const char* url_path;
    const char* rel_disk_path;
    int resource_id;
    const char* content_type;
};

constexpr AssetEntry kAssets[] = {
    {"/",                      "index.html",              IDR_WEB_INDEX_HTML,         "text/html; charset=utf-8"},
    {"/index.html",            "index.html",              IDR_WEB_INDEX_HTML,         "text/html; charset=utf-8"},
    {"/css/liquid_glass.css",  "css/liquid_glass.css",    IDR_WEB_LIQUID_GLASS_CSS,   "text/css; charset=utf-8"},
    {"/js/app.js",             "js/app.js",               IDR_WEB_APP_JS,             "application/javascript; charset=utf-8"},
    {"/js/state.js",           "js/state.js",             IDR_WEB_STATE_JS,           "application/javascript; charset=utf-8"},
    {"/js/api.js",             "js/api.js",               IDR_WEB_API_JS,             "application/javascript; charset=utf-8"},
    {"/js/gallery.js",         "js/gallery.js",           IDR_WEB_GALLERY_JS,         "application/javascript; charset=utf-8"},
    {"/js/lora_picker.js",     "js/lora_picker.js",       IDR_WEB_LORA_PICKER_JS,     "application/javascript; charset=utf-8"},
    {"/js/metadata_parser.js", "js/metadata_parser.js",   IDR_WEB_METADATA_PARSER_JS, "application/javascript; charset=utf-8"},
    {"/js/glass_physics.js",   "js/glass_physics.js",     IDR_WEB_GLASS_PHYSICS_JS,   "application/javascript; charset=utf-8"},
    {"/js/layout_compiler.js", "js/layout_compiler.js",   IDR_WEB_LAYOUT_COMPILER_JS, "application/javascript; charset=utf-8"},
    {"/js/design_studio.js",   "js/design_studio.js",     IDR_WEB_DESIGN_STUDIO_JS,   "application/javascript; charset=utf-8"},
    {"/js/edit_studio.js",     "js/edit_studio.js",       IDR_WEB_EDIT_STUDIO_JS,     "application/javascript; charset=utf-8"},
    {"/favicon.png",           "favicon.png",             IDR_WEB_FAVICON_PNG,        "image/png"},
    {"/favicon.ico",           "favicon.ico",             IDR_WEB_FAVICON_ICO,        "image/x-icon"},
};

} // namespace

EmbeddedAssets::EmbeddedAssets(std::string disk_override_dir)
    : disk_override_dir_(std::move(disk_override_dir)) {}

EmbeddedAssetView EmbeddedAssets::get(std::string_view url_path) const {
    const AssetEntry* matched = nullptr;
    for (const auto& entry : kAssets) {
        if (url_path == entry.url_path) {
            matched = &entry;
            break;
        }
    }
    if (!matched) {
        return {};
    }

    if (!disk_override_dir_.empty()) {
        std::filesystem::path root(std::u8string(disk_override_dir_.begin(), disk_override_dir_.end()));
        std::filesystem::path rel(std::u8string(matched->rel_disk_path, matched->rel_disk_path + std::strlen(matched->rel_disk_path)));
        std::ifstream ifs(root / rel, std::ios::binary);
        if (ifs) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            EmbeddedAssetView view;
            view.owned_buffer = oss.str();
            view.data = view.owned_buffer.data();
            view.size = view.owned_buffer.size();
            view.content_type = matched->content_type;
            view.found = true;
            return view;
        }
    }

    HMODULE mod = GetModuleHandleW(nullptr);
    HRSRC res = FindResourceW(mod, MAKEINTRESOURCEW(matched->resource_id), MAKEINTRESOURCEW(10));
    if (!res) {
        return {};
    }
    HGLOBAL loaded = LoadResource(mod, res);
    if (!loaded) {
        return {};
    }
    const void* ptr = LockResource(loaded);
    const DWORD sz = SizeofResource(mod, res);
    if (!ptr || sz == 0) {
        return {};
    }

    EmbeddedAssetView view;
    view.data = static_cast<const char*>(ptr);
    view.size = static_cast<size_t>(sz);
    view.content_type = matched->content_type;
    view.found = true;
    return view;
}

} // namespace cmoss::server
