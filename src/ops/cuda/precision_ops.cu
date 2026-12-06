#include "cmoss/ops/gemm.hpp"
#include "cmoss/core/gpu_fp16.hpp"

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

__global__ void bf16_to_f16_scaled_kernel(const uint16_t* __restrict__ src, __half* __restrict__ dst, float scale, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half(bf16_bits_to_f32(src[i]) * scale);
    }
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = bf16_bits_to_f32(src[i]);
    }
}

} // namespace

namespace cuda_ops {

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
        static_cast<const uint16_t*>(src_bf16), static_cast<__half*>(dst_f16), scale, n);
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
