#pragma once

#include "cmoss/format/safetensors.hpp"

#include <filesystem>
#include <list>
#include <memory>

namespace cmoss {

enum class HostModelPolicy { FullRam, OnDemandMmap };

class HostModelCache {
public:
    struct Model {
        std::shared_ptr<const SafetensorsReader> reader;
        std::string revision;
    };

    explicit HostModelCache(size_t budget = 32ULL << 30) : budget_(budget) {}
    Result<Model> open(const std::string& path, HostModelPolicy policy);
    size_t resident_bytes() const { return resident_bytes_; }

private:
    struct Entry {
        std::filesystem::path path;
        std::filesystem::file_time_type modified;
        Model model;
    };
    size_t budget_;
    size_t resident_bytes_ = 0;
    std::list<Entry> entries_;
};

} // namespace cmoss
