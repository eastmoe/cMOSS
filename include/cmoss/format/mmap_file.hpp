#pragma once

#include "cmoss/core/status.hpp"

#include <cstdint>
#include <string>

namespace cmoss {

class MmapFile {
public:
    MmapFile() = default;
    ~MmapFile();

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;
    MmapFile(MmapFile&& other) noexcept;
    MmapFile& operator=(MmapFile&& other) noexcept;

    static Result<MmapFile> open(const std::string& utf8_path);

    void close();

    bool is_open() const { return file_handle_ != nullptr; }
    const uint8_t* data() const { return view_; }
    uint64_t size() const { return size_; }
    const std::string& path() const { return path_; }

private:
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
    const uint8_t* view_ = nullptr;
    uint64_t size_ = 0;
    std::string path_;
};

} // namespace cmoss
