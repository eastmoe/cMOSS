#pragma once

#include "cmoss/core/status.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cmoss {

class VramArena;

class CublasGemmContext {
public:
    CublasGemmContext();
    ~CublasGemmContext();

    CublasGemmContext(const CublasGemmContext&) = delete;
    CublasGemmContext& operator=(const CublasGemmContext&) = delete;
    CublasGemmContext(CublasGemmContext&& other) noexcept;
    CublasGemmContext& operator=(CublasGemmContext&& other) noexcept;

    static Result<CublasGemmContext> create();

    void release();

    // Computes row-major Y[M, N] = X[M, K] @ W[N, K]^T using FP16 Tensor Cores + FP32 accumulation.
    Status linear_f16_to_f32(
        const void* x_f16,
        const void* w_f16,
        float* y_f32,
        int64_t M,
        int64_t N,
        int64_t K,
        void* workspace,
        size_t workspace_bytes,
        cudaStream_t stream) const;

    // Computes row-major Y[M, N] = X[M, K] @ W[N, K]^T in full FP32 (for small/non-multiple-of-8 channels).
    Status linear_f32(
        const float* x_f32,
        const float* w_f32,
        float* y_f32,
        int64_t M,
        int64_t N,
        int64_t K,
        cudaStream_t stream) const;

    // General row-major GEMM: C[M, N] = op(A) @ op(B) with FP16 inputs and FP32 output.
    Status matmul_f16_to_f32(
        const void* a_f16,
        bool trans_a,
        const void* b_f16,
        bool trans_b,
        float* c_f32,
        int64_t M,
        int64_t N,
        int64_t K,
        void* workspace,
        size_t workspace_bytes,
        cudaStream_t stream,
        float alpha = 1.0f,
        float beta = 0.0f) const;

    Status matmul_f32(
        const float* a, const float* b, bool transpose_b, float* c,
        int64_t M, int64_t N, int64_t K, cudaStream_t stream) const;

    // FP32 inputs, per-row power-of-two scaling, three FP16 TC products.
    Status linear_dual_f16(
        const float* x, const float* w, float* y, int64_t M, int64_t N, int64_t K,
        VramArena& arena, void* workspace, size_t workspace_bytes, cudaStream_t stream) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace sm70 {

Status f16_to_f32(const void* src_f16, float* dst_f32, size_t n, cudaStream_t stream);
Status f32_to_f16(const float* src_f32, void* dst_f16, size_t n, cudaStream_t stream);
Status bf16_to_f16_scaled(const void* src_bf16, void* dst_f16, float scale, size_t n, cudaStream_t stream);
Status bf16_to_f32(const void* src_bf16, float* dst_f32, size_t n, cudaStream_t stream);

} // namespace sm70

} // namespace cmoss
