#include "cmoss/memory/host_model_cache.hpp"
#include "cmoss/core/profiler.hpp"

#include <windows.h>

#include <algorithm>

namespace cmoss {

template <typename Reader>
Result<HostModelCache::Model<Reader>> HostModelCache::open(const std::string& path, HostModelPolicy policy) {
    if (policy == HostModelPolicy::OnDemandMmap && !entries_.empty()) {
        entries_.clear();
        resident_bytes_ = 0;
    }
    const std::filesystem::path file(std::u8string(path.begin(), path.end()));
    std::error_code error;
    const auto canonical = std::filesystem::canonical(file, error);
    if (error) return Status::Error(ErrorCode::IoError, "Cannot resolve model: " + path);
    const auto modified = std::filesystem::last_write_time(canonical, error);
    if (error) return Status::Error(ErrorCode::IoError, "Cannot read model modification time: " + path);
    const auto bytes = std::filesystem::file_size(canonical, error);
    if (error) return Status::Error(ErrorCode::IoError, "Cannot read model size: " + path);

    auto found = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& entry) { return entry.path == canonical; });
    if (found != entries_.end()) {
        const auto* cached = std::get_if<Model<Reader>>(&found->model);
        if (!cached || found->modified != modified || found->bytes != bytes) {
            resident_bytes_ -= found->bytes;
            entries_.erase(found);
        } else {
            entries_.splice(entries_.begin(), entries_, found);
            return *cached;
        }
    }

    auto opened = Reader::open(path);
    if (!opened.ok()) return opened.status();
    if (opened.value().file_size() != bytes || std::filesystem::last_write_time(canonical, error) != modified || error) {
        return Status::Error(ErrorCode::IoError, "Model changed while opening: " + path);
    }
    auto reader = std::make_shared<Reader>(std::move(opened).value());
    auto utf8 = canonical.u8string();
    Model<Reader> model{reader, std::string(utf8.begin(), utf8.end()) + ":" + std::to_string(bytes) +
                                ":" + std::to_string(modified.time_since_epoch().count())};
    if (policy == HostModelPolicy::OnDemandMmap || bytes > budget_) return model;

    while (!entries_.empty() && bytes > budget_ - resident_bytes_) {
        resident_bytes_ -= entries_.back().bytes;
        entries_.pop_back();
    }
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    constexpr size_t reserve = 8ULL << 30;
    if (GlobalMemoryStatusEx(&memory) && memory.ullAvailPhys > reserve &&
        bytes <= memory.ullAvailPhys - reserve && bytes <= memory.ullAvailPageFile) {
        ScopedNvtxRange range("Model copy to pageable host RAM");
        if (reader->cache_in_pageable_ram()) {
            entries_.push_front({canonical, modified, bytes, model});
            resident_bytes_ += bytes;
        }
    }
    return model;
}

template Result<HostModelCache::Model<SafetensorsReader>> HostModelCache::open(
    const std::string&, HostModelPolicy);
template Result<HostModelCache::Model<GgufReader>> HostModelCache::open(
    const std::string&, HostModelPolicy);

} // namespace cmoss
