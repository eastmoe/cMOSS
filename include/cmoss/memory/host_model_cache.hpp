#pragma once

#include "cmoss/format/gguf.hpp"
#include "cmoss/format/safetensors.hpp"

#include <filesystem>
#include <list>
#include <memory>
#include <variant>

namespace cmoss {

enum class HostModelPolicy { FullRam, OnDemandMmap };

class HostModelCache {
public:
    template <typename Reader>
    struct Model {
        std::shared_ptr<const Reader> reader;
        std::string revision;
    };

    explicit HostModelCache(size_t budget = 32ULL << 30) : budget_(budget) {}
    template <typename Reader = SafetensorsReader>
    Result<Model<Reader>> open(const std::string& path, HostModelPolicy policy);
    size_t resident_bytes() const { return resident_bytes_; }

private:
    struct Entry {
        std::filesystem::path path;
        std::filesystem::file_time_type modified;
        uint64_t bytes;
        std::variant<Model<SafetensorsReader>, Model<GgufReader>> model;
    };
    size_t budget_;
    size_t resident_bytes_ = 0;
    std::list<Entry> entries_;
};

} // namespace cmoss
