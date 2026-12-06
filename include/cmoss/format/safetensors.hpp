#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/core/types.hpp"
#include "cmoss/format/comfy_quant.hpp"
#include "cmoss/format/mmap_file.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cmoss {

class SafetensorsReader {
public:
    SafetensorsReader() = default;

    static Result<SafetensorsReader> open(const std::string& utf8_path);

    const std::string& path() const { return path_; }
    uint64_t file_size() const { return file_size_; }
    uint64_t header_size() const { return header_size_; }
    uint64_t data_base_offset() const { return data_base_offset_; }
    uint64_t total_tensor_bytes() const;

    const std::vector<TensorDesc>& tensors() const { return tensors_; }
    const TensorDesc* find(std::string_view name) const;
    const uint8_t* tensor_data(const TensorDesc& desc) const;
    Result<std::string_view> tensor_as_string(std::string_view name) const;

    const std::unordered_map<std::string, std::string>& metadata() const { return metadata_; }
    const std::string* get_metadata(std::string_view key) const;

    std::unordered_map<DType, size_t> dtype_counts() const;
    Result<std::unordered_map<std::string, ComfyQuantMeta>> extract_comfy_quant_map() const;
    Result<KohakuFp16FixMeta> detect_kohaku_fp16_fix() const;
    bool cache_in_pageable_ram();

private:
    MmapFile mmap_;
    std::unique_ptr<uint8_t[]> cached_bytes_;
    std::string path_;
    uint64_t file_size_ = 0;
    uint64_t header_size_ = 0;
    uint64_t data_base_offset_ = 0;
    std::vector<TensorDesc> tensors_;
    std::unordered_map<std::string, size_t> name_to_index_;
    std::unordered_map<std::string, std::string> metadata_;
};

} // namespace cmoss
