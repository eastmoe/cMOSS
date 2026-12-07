#include "cmoss/ops/gemm.hpp"
#include "cmoss/core/gpu_fp16.hpp"
#include "cmoss/format/gguf.hpp"
#include "cmoss/ops/dit_ops.hpp"

namespace cmoss {

namespace {

__global__ void f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __half2float(src[i]);
    }
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__global__ void bf16_to_f16_scaled_kernel(const uint16_t* src, uint16_t* dst, float scale, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __half_as_ushort(__float2half(bf16_bits_to_f32(src[i]) * scale));
    }
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = bf16_bits_to_f32(src[i]);
    }
}

__device__ __forceinline__ float gguf_f16(const uint8_t* bytes) {
    const uint16_t bits = bytes[0] | (static_cast<uint16_t>(bytes[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float unpack_q4_k(const uint8_t* block, int index) {
    const int group = index / 32;
    const uint8_t* scales = block + 4;
    // The 6-bit scale and minimum for groups 4 through 7 share the high
    // two bits of the bytes for groups 0 through 3.
    const int scale = group < 4 ? scales[group] & 63
        : (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
    const int minimum = group < 4 ? scales[group + 4] & 63
        : (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
    const uint8_t packed = block[16 + (group / 2) * 32 + index % 32];
    const int q = (packed >> (4 * (group % 2))) & 15;
    return gguf_f16(block) * scale * q - gguf_f16(block + 2) * minimum;
}

__device__ __forceinline__ float unpack_q6_k(const uint8_t* block, int index) {
    const int half = index / 128;
    const int group = (index % 128) / 32;
    const int lane = index % 32;
    const uint8_t low = block[half * 64 + (group % 2) * 32 + lane];
    const uint8_t high = block[128 + half * 32 + lane];
    const int q = (((low >> (4 * (group / 2))) & 15) | (((high >> (2 * group)) & 3) << 4)) - 32;
    const int scale = static_cast<int8_t>(block[192 + index / 16]);
    return gguf_f16(block + 208) * scale * q;
}

template <GgmlType Type, int BlockSize, int BlockBytes>
__global__ void dequant_gguf_kernel(const uint8_t* packed, __half* out, size_t numel) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;

    const auto* block = packed + (i / BlockSize) * BlockBytes;
    const int index = static_cast<int>(i % BlockSize);
    float weight;
    if constexpr (Type == GgmlType::Q4_K) {
        weight = unpack_q4_k(block, index);
    } else if constexpr (Type == GgmlType::Q6_K) {
        weight = unpack_q6_k(block, index);
    } else if constexpr (Type == GgmlType::Q4_0) {
        const uint8_t q = block[2 + index % 16];
        weight = gguf_f16(block) * (((q >> (4 * (index / 16))) & 15) - 8);
    } else {
        weight = gguf_f16(block) * static_cast<int8_t>(block[2 + index]);
    }
    out[i] = __float2half_rn(weight);
}

template <GgmlType Type, int BlockSize, int BlockBytes>
Status launch_gguf_dequant(const uint8_t* packed, void* out_f16, size_t numel, cudaStream_t stream) {
    if (numel % BlockSize != 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Incomplete GGUF quantization block");
    }
    constexpr unsigned threads = 256;
    dequant_gguf_kernel<Type, BlockSize, BlockBytes>
        <<<static_cast<unsigned>((numel + threads - 1) / threads), threads, 0, stream>>>(
            packed, static_cast<__half*>(out_f16), numel);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

} // namespace

namespace cuda_ops {

Status dequant_gguf_to_f16(
    const uint8_t* packed, void* out_f16, size_t numel, GgmlType type, cudaStream_t stream) {
    if (numel == 0) return Status::Ok();
    switch (type) {
        case GgmlType::Q4_0: return launch_gguf_dequant<GgmlType::Q4_0, 32, 18>(packed, out_f16, numel, stream);
        case GgmlType::Q8_0: return launch_gguf_dequant<GgmlType::Q8_0, 32, 34>(packed, out_f16, numel, stream);
        case GgmlType::Q4_K: return launch_gguf_dequant<GgmlType::Q4_K, 256, 144>(packed, out_f16, numel, stream);
        case GgmlType::Q6_K: return launch_gguf_dequant<GgmlType::Q6_K, 256, 210>(packed, out_f16, numel, stream);
        default: return Status::Error(ErrorCode::InvalidArgument, "Unsupported GGUF DiT weight type");
    }
}

Status f32_to_f16(const float* src_f32, void* dst_f16, size_t n, cudaStream_t stream) {
    if (n == 0) return Status::Ok();
    f32_to_f16_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        src_f32, static_cast<__half*>(dst_f16), n);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status f16_to_f32(const void* src_f16, float* dst_f32, size_t n, cudaStream_t stream) {
    if (n == 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    f16_to_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(src_f16), dst_f32, n);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status bf16_to_f16_scaled(const void* src_bf16, void* dst_f16, float scale, size_t n, cudaStream_t stream) {
    if (n == 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    bf16_to_f16_scaled_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const uint16_t*>(src_bf16), static_cast<uint16_t*>(dst_f16), scale, n);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status bf16_to_f32(const void* src_bf16, float* dst_f32, size_t n, cudaStream_t stream) {
    if (n == 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    bf16_to_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const uint16_t*>(src_bf16), dst_f32, n);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

} // namespace cuda_ops

} // namespace cmoss
