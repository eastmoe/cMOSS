#pragma once

// Based on rocblas_gemm_batched_general_kernel from rocBLAS (MIT).
// See third_party/rocblas/LICENSE.txt for the upstream attribution and license.
// Adapted for a single row-major matrix product with FP32 accumulation and output.

namespace cmoss::hip_gemm {

constexpr int kTile = 32;
constexpr int kDepth = 16;

template<class T, bool TransA, bool TransB>
__global__ void tiled_gemm(const T* a, const T* b, float* c,
                          int64_t M, int64_t N, int64_t K, float alpha, float beta) {
    __shared__ float a_tile[kTile][kDepth + 1];
    __shared__ float b_tile[kDepth][kTile + 1];
    constexpr int thread_side = kTile / 2;
    constexpr int thread_count = thread_side * thread_side;
    const int thread = threadIdx.y * thread_side + threadIdx.x;
    const int64_t row_base = int64_t(blockIdx.y) * kTile;
    const int64_t col_base = int64_t(blockIdx.x) * kTile;
    float sums[2][2]{};

    for (int64_t depth_base = 0; depth_base < K; depth_base += kDepth) {
        for (int i = thread; i < kTile * kDepth; i += thread_count) {
            // For either layout, adjacent lanes read adjacent input elements.
            const int a_row = TransA ? i % kTile : i / kDepth;
            const int a_depth = TransA ? i / kTile : i % kDepth;
            const int64_t row = row_base + a_row;
            const int64_t a_k = depth_base + a_depth;
            a_tile[a_row][a_depth] = row < M && a_k < K
                ? static_cast<float>(a[TransA ? a_k * M + row : row * K + a_k]) : 0.0f;

            const int b_col = TransB ? i / kDepth : i % kTile;
            const int b_depth = TransB ? i % kDepth : i / kTile;
            const int64_t col = col_base + b_col;
            const int64_t b_k = depth_base + b_depth;
            b_tile[b_depth][b_col] = col < N && b_k < K
                ? static_cast<float>(b[TransB ? col * K + b_k : b_k * N + col]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int depth = 0; depth < kDepth; ++depth) {
            const float a0 = a_tile[threadIdx.y][depth];
            const float a1 = a_tile[threadIdx.y + thread_side][depth];
            const float b0 = b_tile[depth][threadIdx.x];
            const float b1 = b_tile[depth][threadIdx.x + thread_side];
            sums[0][0] += a0 * b0;
            sums[0][1] += a0 * b1;
            sums[1][0] += a1 * b0;
            sums[1][1] += a1 * b1;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int64_t row = row_base + threadIdx.y + i * thread_side;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int64_t col = col_base + threadIdx.x + j * thread_side;
            if (row < M && col < N) {
                const int64_t index = row * N + col;
                const float product = alpha * sums[i][j];
                c[index] = beta == 0 ? product : product + beta * c[index];
            }
        }
    }
}

} // namespace cmoss::hip_gemm
