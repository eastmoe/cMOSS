#include "cmoss/ops/gemm.hpp"
#include "cmoss/ops/dispatcher.hpp"

#include <rocblas/rocblas.h>

namespace cmoss {
namespace {

Status check_blas(rocblas_status status, const char* operation) {
    if (status == rocblas_status_success) return Status::Ok();
    const auto code = status == rocblas_status_memory_error ? ErrorCode::OutOfMemory : ErrorCode::CudaError;
    return Status::Error(code, std::string(operation) + " failed: " + rocblas_status_to_string(status));
}

} // namespace

struct CublasGemmContext::Impl {
    rocblas_handle handle = nullptr;

    ~Impl() {
        if (handle) rocblas_destroy_handle(handle);
    }
};

CublasGemmContext::CublasGemmContext() = default;
CublasGemmContext::~CublasGemmContext() = default;
CublasGemmContext::CublasGemmContext(CublasGemmContext&& other) noexcept = default;
CublasGemmContext& CublasGemmContext::operator=(CublasGemmContext&& other) noexcept = default;

void CublasGemmContext::release() {
    impl_.reset();
}

Result<CublasGemmContext> CublasGemmContext::create() {
    auto dispatcher = SMDispatcher::current();
    if (!dispatcher.ok()) return dispatcher.status();
    CublasGemmContext ctx;
    ctx.impl_ = std::make_unique<Impl>();
    CMOSS_RETURN_IF_ERROR(check_blas(rocblas_create_handle(&ctx.impl_->handle), "rocblas_create_handle"));
    return ctx;
}

Status CublasGemmContext::linear_f16_to_f32(
    const void* x, const void* w, float* y, int64_t M, int64_t N, int64_t K,
    void* workspace, size_t workspace_bytes, cudaStream_t stream) const {
    return matmul_f16_to_f32(x, false, w, true, y, M, N, K, workspace, workspace_bytes, stream);
}

Status CublasGemmContext::matmul_f16_to_f32(
    const void* a, bool trans_a, const void* b, bool trans_b, float* c,
    int64_t M, int64_t N, int64_t K, void*, size_t, cudaStream_t stream,
    float alpha, float beta) const {
    if (!impl_) return Status::Error(ErrorCode::InternalError, "rocBLAS context is not initialized");
    if (M <= 0 || N <= 0 || K <= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "GEMM dimensions must be positive");
    }
    const auto m = static_cast<rocblas_int>(M);
    const auto n = static_cast<rocblas_int>(N);
    const auto k = static_cast<rocblas_int>(K);
    const auto op_b = trans_b ? rocblas_operation_transpose : rocblas_operation_none;
    const auto op_a = trans_a ? rocblas_operation_transpose : rocblas_operation_none;

    // Row-major C = op(A) @ op(B) is column-major C^T with the operands swapped.
    CMOSS_RETURN_IF_ERROR(check_blas(rocblas_set_stream(impl_->handle, stream), "rocblas_set_stream"));
    return check_blas(rocblas_gemm_ex(
        impl_->handle, op_b, op_a, n, m, k, &alpha,
        b, rocblas_datatype_f16_r, trans_b ? k : n,
        a, rocblas_datatype_f16_r, trans_a ? m : k,
        &beta, c, rocblas_datatype_f32_r, n, c, rocblas_datatype_f32_r, n,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0), "rocblas_gemm_ex");
}

Status CublasGemmContext::linear_f32(
    const float* x, const float* w, float* y, int64_t M, int64_t N, int64_t K,
    cudaStream_t stream) const {
    return matmul_f32(x, w, true, y, M, N, K, stream);
}

Status CublasGemmContext::matmul_f32(
    const float* x, const float* w, bool trans_b, float* y,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) const {
    if (!impl_) return Status::Error(ErrorCode::InternalError, "rocBLAS context is not initialized");
    if (M <= 0 || N <= 0 || K <= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "GEMM dimensions must be positive");
    }
    const auto m = static_cast<rocblas_int>(M);
    const auto n = static_cast<rocblas_int>(N);
    const auto k = static_cast<rocblas_int>(K);
    const auto op_b = trans_b ? rocblas_operation_transpose : rocblas_operation_none;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    CMOSS_RETURN_IF_ERROR(check_blas(rocblas_set_stream(impl_->handle, stream), "rocblas_set_stream"));
    return check_blas(rocblas_sgemm(
        impl_->handle, op_b, rocblas_operation_none, n, m, k, &alpha,
        w, trans_b ? k : n, x, k, &beta, y, n), "rocblas_sgemm");
}

} // namespace cmoss
