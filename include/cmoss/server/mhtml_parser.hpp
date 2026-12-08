#pragma once

#include "cmoss/core/status.hpp"

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace cmoss::server {

struct MhtmlPartMeta {
    size_t index = 0;
    std::string content_type;
    std::string media_type;
    std::string transfer_encoding;
    std::string content_id;
    std::string content_location;
    uint64_t body_offset = 0;
    uint64_t body_length = 0;
};

struct MhtmlArchiveIndex {
    std::string path;
    uint64_t file_size = 0;
    int64_t mtime_ticks = 0;
    size_t root_part_index = 0;
    std::vector<MhtmlPartMeta> parts;
    std::unordered_map<std::string, size_t> uri_to_part;
};

struct MhtmlRenderedContent {
    std::string bytes;
    std::string content_type;
};

// Injects <base target="_blank"> if no <base> tag exists in standalone HTML.
std::string inject_base_target_blank(const std::string& html);

// Strips UTF-8 BOM, converts UTF-16 LE/BE or Windows ANSI/GBK to UTF-8.
std::string normalize_text_to_utf8(const std::string& raw_bytes);

class MhtmlArchiveCache {
public:
    explicit MhtmlArchiveCache(size_t max_entries = 8);

    Result<std::string> render_root_html(const std::string& mhtml_path, const std::string& lora_id);
    Result<MhtmlRenderedContent> read_part(const std::string& mhtml_path, const std::string& lora_id, size_t part_index);

private:
    Result<std::shared_ptr<const MhtmlArchiveIndex>> get_or_index(const std::string& mhtml_path);

    size_t max_entries_ = 8;
    std::mutex mutex_;
    std::list<std::pair<std::string, std::shared_ptr<const MhtmlArchiveIndex>>> lru_;
};

} // namespace cmoss::server
