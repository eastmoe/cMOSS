#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/format/mmap_file.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace cmoss {

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39
};

enum class GgufValueType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12
};

const char* ggml_type_name(GgmlType type);
uint64_t ggml_block_size(GgmlType type);
uint64_t ggml_type_size(GgmlType type);
Result<uint64_t> ggml_tensor_nbytes(GgmlType type, const std::vector<uint64_t>& dims);

struct GgufValue;
struct GgufArray {
    GgufValueType elem_type = GgufValueType::UINT8;
    std::vector<GgufValue> elements;
};

struct GgufValue {
    std::variant<
        uint8_t,
        int8_t,
        uint16_t,
        int16_t,
        uint32_t,
        int32_t,
        float,
        bool,
        std::string,
        uint64_t,
        int64_t,
        double,
        GgufArray> data;

    const std::string* as_string() const { return std::get_if<std::string>(&data); }
    const uint32_t* as_u32() const { return std::get_if<uint32_t>(&data); }
    const int32_t* as_i32() const { return std::get_if<int32_t>(&data); }
    const uint64_t* as_u64() const { return std::get_if<uint64_t>(&data); }
    const float* as_f32() const { return std::get_if<float>(&data); }
    const bool* as_bool() const { return std::get_if<bool>(&data); }
    const GgufArray* as_array() const { return std::get_if<GgufArray>(&data); }
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    GgmlType type = GgmlType::F32;
    uint64_t offset = 0; // relative to data_offset
    uint64_t byte_size = 0;

    std::string shape_str() const;
};

class GgufReader {
public:
    GgufReader() = default;

    static Result<GgufReader> open(const std::string& utf8_path);

    const std::string& path() const { return mmap_.path(); }
    uint64_t file_size() const { return mmap_.size(); }
    uint32_t version() const { return version_; }
    uint32_t alignment() const { return alignment_; }
    uint64_t data_offset() const { return data_offset_; }
    size_t kv_count() const { return metadata_.size(); }
    uint64_t total_tensor_bytes() const;

    const std::unordered_map<std::string, GgufValue>& metadata() const { return metadata_; }
    const GgufValue* find_metadata(std::string_view key) const;
    Result<std::string> get_string(std::string_view key) const;
    Result<uint32_t> get_u32(std::string_view key) const;
    Result<int32_t> get_i32(std::string_view key) const;
    Result<uint64_t> get_u64(std::string_view key) const;
    Result<float> get_f32(std::string_view key) const;
    Result<bool> get_bool(std::string_view key) const;

    const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
    const GgufTensorInfo* find_tensor(std::string_view name) const;
    const uint8_t* tensor_data(const GgufTensorInfo& info) const;
    std::unordered_map<GgmlType, size_t> type_counts() const;
    bool cache_in_pageable_ram() { return mmap_.cache_in_pageable_ram(); }

private:
    MmapFile mmap_;
    uint32_t version_ = 0;
    uint32_t alignment_ = 32;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, GgufValue> metadata_;
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> name_to_index_;
};

} // namespace cmoss
