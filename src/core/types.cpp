#include "cmoss/core/types.hpp"

#include <sstream>

namespace cmoss {

const char* dtype_name(DType dtype) {
    switch (dtype) {
        case DType::Unknown: return "Unknown";
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E5M2: return "F8_E5M2";
        case DType::F4_E2M1: return "F4_E2M1";
        case DType::I8: return "I8";
        case DType::U8: return "U8";
        case DType::I16: return "I16";
        case DType::U16: return "U16";
        case DType::I32: return "I32";
        case DType::U32: return "U32";
        case DType::I64: return "I64";
        case DType::U64: return "U64";
        case DType::BOOL: return "BOOL";
    }
    return "Unknown";
}

DType dtype_from_safetensors(std::string_view tag) {
    if (tag == "F32") return DType::F32;
    if (tag == "F16") return DType::F16;
    if (tag == "BF16") return DType::BF16;
    if (tag == "F8_E4M3" || tag == "F8_E4M3FN") return DType::F8_E4M3;
    if (tag == "F8_E5M2") return DType::F8_E5M2;
    if (tag == "F4_E2M1" || tag == "FP4") return DType::F4_E2M1;
    if (tag == "I8") return DType::I8;
    if (tag == "U8") return DType::U8;
    if (tag == "I16") return DType::I16;
    if (tag == "U16") return DType::U16;
    if (tag == "I32") return DType::I32;
    if (tag == "U32") return DType::U32;
    if (tag == "I64") return DType::I64;
    if (tag == "U64") return DType::U64;
    if (tag == "BOOL") return DType::BOOL;
    return DType::Unknown;
}

size_t dtype_bits(DType dtype) {
    switch (dtype) {
        case DType::Unknown: return 0;
        case DType::F4_E2M1: return 4;
        case DType::F8_E4M3:
        case DType::F8_E5M2:
        case DType::I8:
        case DType::U8:
        case DType::BOOL: return 8;
        case DType::F16:
        case DType::BF16:
        case DType::I16:
        case DType::U16: return 16;
        case DType::F32:
        case DType::I32:
        case DType::U32: return 32;
        case DType::I64:
        case DType::U64: return 64;
    }
    return 0;
}

uint64_t dtype_nbytes(DType dtype, int64_t numel) {
    if (numel <= 0) return 0;
    const size_t bits = dtype_bits(dtype);
    if (bits == 0) return 0;
    return (static_cast<uint64_t>(numel) * static_cast<uint64_t>(bits) + 7ULL) / 8ULL;
}

int64_t TensorDesc::numel() const {
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) return 0;
        n *= d;
    }
    return n;
}

std::string TensorDesc::shape_str() const {
    std::ostringstream oss;
    oss << '[';
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << ']';
    return oss.str();
}

} // namespace cmoss
