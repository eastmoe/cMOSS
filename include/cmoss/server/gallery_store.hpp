#pragma once

#include "cmoss/core/status.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace cmoss::server {

struct GalleryItem {
    std::string id;         // Relative path with '/' separators inside output_dir
    std::string filename;
    std::string url;        // "/outputs/" + id (URL-encoded per segment)
    uint64_t size_bytes = 0;
    int64_t mtime_ms = 0;
    int width = 0;
    int height = 0;
    bool has_meta = false;
    nlohmann::json meta = nlohmann::json::object();
};

class GalleryStore {
public:
    explicit GalleryStore(std::string output_dir = "outputs");

    const std::string& output_dir() const { return output_dir_; }

    // Lists paginated PNG items sorted newest-first, optionally filtered by substring
    // in filename, prompt, model, or seed.
    nlohmann::json list_page(int page, int page_size, const std::string& search_query = "") const;

    // Safely resolves a relative path inside output_dir (rejects traversal/absolute paths).
    Result<std::string> resolve_output_file(const std::string& rel_path) const;

    // Safely deletes an output PNG inside output_dir and removes it from cache.
    Status delete_output_file(const std::string& rel_path);

    // Converts an absolute or output_dir-prefixed file path into a relative gallery id.
    std::string to_relative_id(const std::string& full_or_rel_path) const;

private:
    struct CachedMeta {
        uint64_t size_bytes = 0;
        int64_t mtime_ticks = 0;
        int width = 0;
        int height = 0;
        bool has_meta = false;
        nlohmann::json meta = nlohmann::json::object();
    };

    std::string output_dir_;
    mutable std::mutex cache_mutex_;
    mutable std::unordered_map<std::string, CachedMeta> meta_cache_;
};

} // namespace cmoss::server
