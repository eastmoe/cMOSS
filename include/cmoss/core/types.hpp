#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cmoss {

enum class DType {
    Unknown = 0,
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    F4_E2M1,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    BOOL
};

enum class Device {
    CPU = 0,
    CUDA
};

const char* dtype_name(DType dtype);
DType dtype_from_safetensors(std::string_view tag);
size_t dtype_bits(DType dtype);
uint64_t dtype_nbytes(DType dtype, int64_t numel);

inline size_t align_up(size_t value, size_t alignment) {
    if (alignment == 0) return value;
    const size_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

inline uint64_t align_up_u64(uint64_t value, uint64_t alignment) {
    if (alignment == 0) return value;
    const uint64_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

struct TensorDesc {
    std::string name;
    DType dtype = DType::Unknown;
    std::string raw_dtype;
    std::vector<int64_t> shape;
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;

    int64_t numel() const;
    std::string shape_str() const;
};

} // namespace cmoss
