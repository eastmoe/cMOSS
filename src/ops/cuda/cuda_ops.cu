#include "cmoss/ops/dispatcher.hpp"

#include "cmoss/core/gpu_fp16.hpp"
#include "cmoss/core/gpu_runtime.hpp"

namespace cmoss {
namespace cuda_ops {

namespace {

__global__ void saxpy_f32_kernel(float a, const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = fmaf(a, x[idx], y[idx]);
    }
}

__global__ void fp16_fma_smoke_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    const __half* __restrict__ c,
    float* __restrict__ out,
    size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float fa = __half2float(a[idx]);
        const float fb = __half2float(b[idx]);
        const float fc = __half2float(c[idx]);
        out[idx] = fmaf(fa, fb, fc);
    }
}

Status fill_zero(void* ptr, size_t bytes, cudaStream_t stream) {
    CMOSS_CHECK_CUDA(cudaMemsetAsync(ptr, 0, bytes, stream));
    return Status::Ok();
}

Status saxpy_f32(float a, const float* x, const float* y, float* out, size_t n, cudaStream_t stream) {
    if (n == 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    saxpy_f32_kernel<<<blocks, kThreads, 0, stream>>>(a, x, y, out, n);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status fp16_fma_smoke(const void* a_fp16, const void* b_fp16, const void* c_fp16, float* out_f32, size_t n, cudaStream_t stream) {
    if (n == 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    fp16_fma_smoke_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __half*>(a_fp16),
        static_cast<const __half*>(b_fp16),
        static_cast<const __half*>(c_fp16),
        out_f32,
        n);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

} // namespace

const OpTable& get_op_table() {
    static const OpTable tbl = [] {
        OpTable t;
        t.fill_zero = &fill_zero;
        t.saxpy_f32 = &saxpy_f32;
        t.fp16_fma_smoke = &fp16_fma_smoke;
        return t;
    }();
    return tbl;
}

} // namespace cuda_ops
} // namespace cmoss
