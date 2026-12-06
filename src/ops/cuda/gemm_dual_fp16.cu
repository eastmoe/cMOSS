#include "cmoss/ops/gemm.hpp"
#include "cmoss/memory/vram_arena.hpp"

#include "cmoss/core/gpu_fp16.hpp"
#include "warp_shuffle.cuh"

namespace cmoss {
namespace {

constexpr int kThreads = 256;
constexpr float kLowScale = 1024.0f;

__global__ void split_rows(
    const float* src, __half* hi, __half* lo, int* exponents, int cols) {
    __shared__ float partial[8];
    __shared__ int exponent;
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t base = static_cast<size_t>(row) * cols;
    float max_abs = 0.0f;
    for (int c = threadIdx.x; c < cols; c += kThreads) {
        max_abs = fmaxf(max_abs, fabsf(src[base + c]));
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        max_abs = fmaxf(max_abs, warp_shuffle_down(max_abs, offset));
    }
    if (lane == 0) partial[warp] = max_abs;
    __syncthreads();
    if (threadIdx.x == 0) {
        max_abs = 0.0f;
        for (float v : partial) max_abs = fmaxf(max_abs, v);
        int exp = 0;
        frexpf(max_abs, &exp);
        exponent = exp;
        exponents[row] = exp;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < cols; c += kThreads) {
        const size_t i = base + c;
        // Extra mantissa headroom preserves small terms through the half split.
        const float x = scalbnf(src[i], 10 - exponent);
        const __half high = __float2half_rn(x);
        hi[i] = high;
        lo[i] = __float2half_rn((x - __half2float(high)) * kLowScale);
    }
}

__global__ void restore_product(float* y, const int* x_exp, const int* w_exp, size_t count, int cols) {
    const size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < count) y[i] = scalbnf(y[i], x_exp[i / cols] + w_exp[i % cols] - 20);
}

} // namespace

Status CublasGemmContext::linear_dual_f16(
    const float* x, const float* w, float* y, int64_t M, int64_t N, int64_t K,
    VramArena& arena, void* workspace, size_t workspace_bytes, cudaStream_t stream) const {
    if (M <= 0 || N <= 0 || K <= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Dual FP16 GEMM dimensions must be positive");
    }
    VramArena::ScopedScratch scratch(arena);
    auto split = [&](const float* src, int64_t rows, __half*& hi, __half*& lo, int*& exp) -> Status {
        const size_t elements = static_cast<size_t>(rows * K);
        // Keep both operands individually aligned for Tensor Core GEMM.
        auto h = arena.allocate_scratch(elements * sizeof(__half), 256);
        auto l = arena.allocate_scratch(elements * sizeof(__half), 256);
        auto e = arena.allocate_scratch(static_cast<size_t>(rows) * sizeof(int), 256);
        if (!h.ok()) return h.status();
        if (!l.ok()) return l.status();
        if (!e.ok()) return e.status();
        hi = static_cast<__half*>(h.value());
        lo = static_cast<__half*>(l.value());
        exp = static_cast<int*>(e.value());
        split_rows<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(src, hi, lo, exp, static_cast<int>(K));
        CMOSS_CHECK_CUDA(cudaGetLastError());
        return Status::Ok();
    };
    __half *xh, *xl, *wh, *wl;
    int *xe, *we;
    CMOSS_RETURN_IF_ERROR(split(x, M, xh, xl, xe));
    CMOSS_RETURN_IF_ERROR(split(w, N, wh, wl, we));
    CMOSS_RETURN_IF_ERROR(linear_f16_to_f32(xh, wh, y, M, N, K, workspace, workspace_bytes, stream));
    CMOSS_RETURN_IF_ERROR(matmul_f16_to_f32(xh, false, wl, true, y, M, N, K,
        workspace, workspace_bytes, stream, 1.0f / kLowScale, 1.0f));
    CMOSS_RETURN_IF_ERROR(matmul_f16_to_f32(xl, false, wh, true, y, M, N, K,
        workspace, workspace_bytes, stream, 1.0f / kLowScale, 1.0f));
    const size_t count = static_cast<size_t>(M * N);
    restore_product<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        y, xe, we, count, static_cast<int>(N));
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

} // namespace cmoss
