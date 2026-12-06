#pragma once

#include "cmoss/core/types.hpp"

#include "cmoss/core/gpu_fp16.hpp"
#include <cmath>

namespace cmoss::cuda_ops {

__device__ __forceinline__ float weight_as_f32(const void* data, DType type, int index) {
    if (type == DType::F32) return static_cast<const float*>(data)[index];
    if (type == DType::BF16) {
        return __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t*>(data)[index]) << 16);
    }
    return __half2float(static_cast<const __half*>(data)[index]);
}

__device__ __forceinline__ float situ(float hidden, float gate) {
    const float gate_part = 4.0f * tanhf(gate * 0.25f) / (1.0f + expf(-gate));
    return gate_part * (25.0f * tanhf(hidden * 0.04f));
}

} // namespace cmoss::cuda_ops
