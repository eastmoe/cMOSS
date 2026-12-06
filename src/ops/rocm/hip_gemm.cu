#include "cmoss/ops/gemm.hpp"
#include "cmoss/core/gpu_fp16.hpp"

#include "../cuda/warp_shuffle.cuh"
#include "tiled_gemm.cuh"

namespace cmoss {
namespace {

// Each logical warp computes one output of a single-row projection.
template<class T>
__global__ void gemv_transposed(const T* a, const T* b, float* c,
                                int64_t N, int64_t K, float alpha, float beta) {
    const int lane = threadIdx.x % 32;
    const int64_t column = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (column >= N) return;

    const T* weights = b + column * K;
    float sum = 0;
    for (int64_t k = lane; k < K; k += 32) {
        sum += static_cast<float>(a[k]) * static_cast<float>(weights[k]);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += warp_shuffle_down(sum, offset);
    }
    if (lane == 0) {
        c[column] = beta == 0 ? alpha * sum : alpha * sum + beta * c[column];
    }
}

template<class T, bool TransA, bool TransB>
Status run_gemm(const T* a, const T* b, float* c, int64_t M, int64_t N, int64_t K,
                float alpha, float beta, cudaStream_t stream) {
    if constexpr (!TransA && TransB) {
        if (M == 1) {
            constexpr int threads = 128;
            constexpr int columns_per_block = threads / 32;
            gemv_transposed<<<unsigned((N + columns_per_block - 1) / columns_per_block), threads, 0, stream>>>(
                a, b, c, N, K, alpha, beta);
            CMOSS_CHECK_CUDA(cudaGetLastError());
            return Status::Ok();
        }
    }

    using namespace hip_gemm;
    const dim3 blocks(unsigned((N + kTile - 1) / kTile), unsigned((M + kTile - 1) / kTile));
    const dim3 threads(kTile / 2, kTile / 2);
    tiled_gemm<T, TransA, TransB><<<blocks, threads, 0, stream>>>(a, b, c, M, N, K, alpha, beta);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

} // namespace

Status GemmContext::matmul_f16_to_f32(
    const void* a, bool trans_a, const void* b, bool trans_b, float* c,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream, float alpha, float beta) const {
    CMOSS_RETURN_IF_ERROR(validate_dimensions(M, N, K));
    const auto* lhs = static_cast<const __half*>(a);
    const auto* rhs = static_cast<const __half*>(b);
    if (trans_a) {
        if (trans_b) return run_gemm<__half, true, true>(lhs, rhs, c, M, N, K, alpha, beta, stream);
        return run_gemm<__half, true, false>(lhs, rhs, c, M, N, K, alpha, beta, stream);
    }
    if (trans_b) return run_gemm<__half, false, true>(lhs, rhs, c, M, N, K, alpha, beta, stream);
    return run_gemm<__half, false, false>(lhs, rhs, c, M, N, K, alpha, beta, stream);
}

Status GemmContext::matmul_f32(
    const float* a, const float* b, bool trans_b, float* c,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) const {
    CMOSS_RETURN_IF_ERROR(validate_dimensions(M, N, K));
    if (trans_b) return run_gemm<float, false, true>(a, b, c, M, N, K, 1.0f, 0.0f, stream);
    return run_gemm<float, false, false>(a, b, c, M, N, K, 1.0f, 0.0f, stream);
}

} // namespace cmoss
