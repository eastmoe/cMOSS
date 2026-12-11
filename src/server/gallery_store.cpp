#include "cmoss/server/gallery_store.hpp"
#include "cmoss/format/png_io.hpp"
#include "cmoss/server/model_registry.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <sstream>

namespace cmoss::server {

namespace fs = std::filesystem;

namespace {

std::string path_to_utf8(const fs::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

fs::path utf8_to_path(const std::string& s) {
    return fs::path(std::u8string(s.begin(), s.end()));
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool is_safe_rel_path(const std::string& rel) {
    if (rel.empty()) return false;
    if (rel.front() == '/' || rel.front() == '\\') return false;
    if (rel.find(':') != std::string::npos) return false;
    if (rel.find("..") != std::string::npos) return false;
    return true;
}

bool is_inside_root(const fs::path& root, const fs::path& cand) {
    std::error_code ec;
    const fs::path c_root = fs::weakly_canonical(root, ec);
    if (ec) return false;
    const fs::path c_cand = fs::weakly_canonical(cand, ec);
    if (ec) return false;
    auto it_r = c_root.begin();
    auto it_c = c_cand.begin();
    for (; it_r != c_root.end(); ++it_r, ++it_c) {
        if (it_c == c_cand.end()) return false;
        if (to_lower_ascii(path_to_utf8(*it_r)) != to_lower_ascii(path_to_utf8(*it_c))) {
            return false;
        }
    }
    return true;
}

std::string encode_url_segments(const std::string& rel_id) {
    std::ostringstream oss;
    size_t start = 0;
    while (start <= rel_id.size()) {
        size_t slash = rel_id.find('/', start);
        if (slash == std::string::npos) slash = rel_id.size();
        if (start > 0) oss << '/';
        oss << url_encode(rel_id.substr(start, slash - start));
        if (slash == rel_id.size()) break;
        start = slash + 1;
    }
    return oss.str();
}

int64_t file_time_to_unix_ms(fs::file_time_type ft) {
    const auto sys_tp = std::chrono::time_point_cast<std::chrono::milliseconds>(
        ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
    return sys_tp.time_since_epoch().count();
}

} // namespace

GalleryStore::GalleryStore(std::string output_dir)
    : output_dir_(std::move(output_dir)) {
    std::error_code ec;
    fs::create_directories(utf8_to_path(output_dir_), ec);
}

nlohmann::json GalleryStore::list_page(int page, int page_size, const std::string& search_query) const {
    const int safe_page = std::max(1, page);
    const int safe_size = std::clamp(page_size, 1, 100);
    const std::string q_lower = to_lower_ascii(search_query);

    std::vector<GalleryItem> all_items;
    std::error_code ec;
    const fs::path root = utf8_to_path(output_dir_);
    if (fs::exists(root, ec) && fs::is_directory(root, ec)) {
        struct RawFile {
            std::string rel_id;
            std::string filename;
            std::string full_path;
            uint64_t size_bytes = 0;
            int64_t mtime_ticks = 0;
            int64_t mtime_ms = 0;
        };
        std::vector<RawFile> files;

        for (const auto& entry : fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec)) {
            if (ec || !entry.is_regular_file(ec)) continue;
            if (to_lower_ascii(path_to_utf8(entry.path().extension())) != ".png") continue;

            fs::path rel = fs::relative(entry.path(), root, ec);
            if (ec) continue;
            std::string rel_id = path_to_utf8(rel);
            std::replace(rel_id.begin(), rel_id.end(), '\\', '/');

            const uint64_t fsize = entry.file_size(ec);
            const auto ftime = entry.last_write_time(ec);
            if (ec) continue;

            RawFile rf;
            rf.rel_id = std::move(rel_id);
            rf.filename = path_to_utf8(entry.path().filename());
            rf.full_path = path_to_utf8(entry.path());
            rf.size_bytes = fsize;
            rf.mtime_ticks = ftime.time_since_epoch().count();
            rf.mtime_ms = file_time_to_unix_ms(ftime);
            files.push_back(std::move(rf));
        }

        std::sort(files.begin(), files.end(), [](const RawFile& a, const RawFile& b) {
            if (a.mtime_ticks != b.mtime_ticks) return a.mtime_ticks > b.mtime_ticks;
            return a.rel_id > b.rel_id;
        });

        for (const auto& rf : files) {
            CachedMeta cached;
            bool found_cached = false;
            {
                std::lock_guard<std::mutex> lock(cache_mutex_);
                auto it = meta_cache_.find(rf.rel_id);
                if (it != meta_cache_.end() &&
                    it->second.size_bytes == rf.size_bytes &&
                    it->second.mtime_ticks == rf.mtime_ticks) {
                    cached = it->second;
                    found_cached = true;
                }
            }

            if (!found_cached) {
                cached.size_bytes = rf.size_bytes;
                cached.mtime_ticks = rf.mtime_ticks;
                auto dims = read_png_dimensions(rf.full_path);
                if (dims.ok()) {
                    cached.width = dims.value().first;
                    cached.height = dims.value().second;
                }
                auto meta_res = read_png_cmoss_meta(rf.full_path);
                if (meta_res.ok()) {
                    try {
                        cached.meta = nlohmann::json::parse(meta_res.value());
                        cached.has_meta = true;
                    } catch (...) {
                        cached.has_meta = false;
                        cached.meta = nlohmann::json::object();
                    }
                }
                std::lock_guard<std::mutex> lock(cache_mutex_);
                meta_cache_[rf.rel_id] = cached;
            }

            if (!q_lower.empty()) {
                bool match = (to_lower_ascii(rf.rel_id).find(q_lower) != std::string::npos);
                if (!match && cached.has_meta) {
                    const std::string dumped = to_lower_ascii(cached.meta.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
                    match = (dumped.find(q_lower) != std::string::npos);
                }
                if (!match) continue;
            }

            GalleryItem item;
            item.id = rf.rel_id;
            item.filename = rf.filename;
            item.url = "/outputs/" + encode_url_segments(rf.rel_id);
            item.size_bytes = rf.size_bytes;
            item.mtime_ms = rf.mtime_ms;
            item.width = cached.width;
            item.height = cached.height;
            item.has_meta = cached.has_meta;
            item.meta = cached.meta;
            all_items.push_back(std::move(item));
        }
    }

    const int total = static_cast<int>(all_items.size());
    const int total_pages = std::max(1, (total + safe_size - 1) / safe_size);
    const int offset = (safe_page - 1) * safe_size;

    nlohmann::json items_json = nlohmann::json::array();
    if (offset < total) {
        const int end = std::min(total, offset + safe_size);
        for (int i = offset; i < end; ++i) {
            const auto& it = all_items[static_cast<size_t>(i)];
            items_json.push_back({
                {"id", it.id},
                {"filename", it.filename},
                {"url", it.url},
                {"size_bytes", it.size_bytes},
                {"mtime_ms", it.mtime_ms},
                {"width", it.width},
                {"height", it.height},
                {"has_meta", it.has_meta},
                {"meta", it.meta}
            });
        }
    }

    return {
        {"items", items_json},
        {"page", safe_page},
        {"page_size", safe_size},
        {"total", total},
        {"total_pages", total_pages}
    };
}

Result<std::string> GalleryStore::resolve_output_file(const std::string& rel_path) const {
    if (!is_safe_rel_path(rel_path)) {
        return Status::Error(ErrorCode::InvalidArgument, "Unsafe output path");
    }
    const fs::path root = utf8_to_path(output_dir_);
    const fs::path cand = root / utf8_to_path(rel_path);
    if (!is_inside_root(root, cand)) {
        return Status::Error(ErrorCode::InvalidArgument, "Output path escapes output root");
    }
    std::error_code ec;
    if (!fs::exists(cand, ec) || !fs::is_regular_file(cand, ec)) {
        return Status::Error(ErrorCode::IoError, "Output file not found");
    }
    return path_to_utf8(cand);
}

Status GalleryStore::delete_output_file(const std::string& rel_path) {
    auto resolved = resolve_output_file(rel_path);
    if (!resolved.ok()) {
        return resolved.status();
    }
    std::error_code ec;
    if (!fs::remove(utf8_to_path(resolved.value()), ec)) {
        return Status::Error(ErrorCode::IoError, "Failed to delete file: " + ec.message());
    }
    std::string norm_id = rel_path;
    std::replace(norm_id.begin(), norm_id.end(), '\\', '/');
    std::lock_guard<std::mutex> lock(cache_mutex_);
    meta_cache_.erase(norm_id);
    return Status::Ok();
}

std::string GalleryStore::to_relative_id(const std::string& full_or_rel_path) const {
    std::error_code ec;
    const fs::path root = fs::weakly_canonical(utf8_to_path(output_dir_), ec);
    const fs::path target = fs::weakly_canonical(utf8_to_path(full_or_rel_path), ec);
    if (!ec) {
        fs::path rel = fs::relative(target, root, ec);
        if (!ec) {
            std::string s = path_to_utf8(rel);
            std::replace(s.begin(), s.end(), '\\', '/');
            if (is_safe_rel_path(s)) return s;
        }
    }
    std::string fallback = full_or_rel_path;
    std::replace(fallback.begin(), fallback.end(), '\\', '/');
    return fallback;
}

} // namespace cmoss::server
