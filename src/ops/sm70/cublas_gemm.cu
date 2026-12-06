#include "cmoss/ops/gemm.hpp"

#include <cuda_fp16.h>

#include <mutex>
#include <sstream>
#include <unordered_map>

namespace cmoss {

namespace {

struct ShapeKey {
    int64_t m;
    int64_t n;
    int64_t k;
    size_t workspace_bytes;

    bool operator==(const ShapeKey& o) const {
        return m == o.m && n == o.n && k == o.k && workspace_bytes == o.workspace_bytes;
    }
};

struct ShapeKeyHash {
    size_t operator()(const ShapeKey& s) const {
        size_t h = std::hash<int64_t>{}(s.m);
        h ^= std::hash<int64_t>{}(s.n) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(s.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<size_t>{}(s.workspace_bytes) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedAlgo {
    bool found = false;
    cublasLtMatmulAlgo_t algo{};
};

std::string cublas_status_str(cublasStatus_t st) {
    return "cublasStatus=" + std::to_string(static_cast<int>(st));
}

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

struct CublasGemmContext::Impl {
    cublasLtHandle_t lt = nullptr;
    cublasHandle_t blas = nullptr;
    mutable std::mutex cache_mutex;
    mutable std::unordered_map<ShapeKey, CachedAlgo, ShapeKeyHash> algo_cache;
};

CublasGemmContext::CublasGemmContext() = default;

CublasGemmContext::~CublasGemmContext() {
    release();
}

CublasGemmContext::CublasGemmContext(CublasGemmContext&& other) noexcept = default;
CublasGemmContext& CublasGemmContext::operator=(CublasGemmContext&& other) noexcept = default;

void CublasGemmContext::release() {
    if (impl_) {
        if (impl_->lt) {
            cublasLtDestroy(impl_->lt);
            impl_->lt = nullptr;
        }
        if (impl_->blas) {
            cublasDestroy(impl_->blas);
            impl_->blas = nullptr;
        }
        impl_.reset();
    }
}

Result<CublasGemmContext> CublasGemmContext::create() {
    CublasGemmContext ctx;
    ctx.impl_ = std::make_unique<Impl>();
    const cublasStatus_t st_lt = cublasLtCreate(&ctx.impl_->lt);
    if (st_lt != CUBLAS_STATUS_SUCCESS) {
        return Status::Error(st_lt == CUBLAS_STATUS_ALLOC_FAILED ? ErrorCode::OutOfMemory : ErrorCode::CudaError,
                             "cublasLtCreate failed: " + cublas_status_str(st_lt));
    }
    const cublasStatus_t st_blas = cublasCreate(&ctx.impl_->blas);
    if (st_blas != CUBLAS_STATUS_SUCCESS) {
        ctx.release();
        return Status::Error(st_blas == CUBLAS_STATUS_ALLOC_FAILED ? ErrorCode::OutOfMemory : ErrorCode::CudaError,
                             "cublasCreate failed: " + cublas_status_str(st_blas));
    }
    return ctx;
}

Status CublasGemmContext::linear_f16_to_f32(
    const void* x_f16,
    const void* w_f16,
    float* y_f32,
    int64_t M,
    int64_t N,
    int64_t K,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) const {
    if (!impl_ || !impl_->lt || !impl_->blas) {
        return Status::Error(ErrorCode::InternalError, "CublasGemmContext is not initialized");
    }
    if (M <= 0 || N <= 0 || K <= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "GEMM dimensions must be positive");
    }

    // Row-major Y[M, N] = X[M, K] @ W[N, K]^T
    // Equivalent column-major: D[N, M] = W^T[N, K] @ X[K, M]
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    auto cleanup = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    };

    cublasStatus_t st = cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st == CUBLAS_STATUS_SUCCESS) {
        const cublasOperation_t trans_a = CUBLAS_OP_T;
        const cublasOperation_t trans_b = CUBLAS_OP_N;
        st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
        }
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16F, static_cast<uint64_t>(K), static_cast<uint64_t>(N), K);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16F, static_cast<uint64_t>(K), static_cast<uint64_t>(M), K);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32F, static_cast<uint64_t>(N), static_cast<uint64_t>(M), N);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return Status::Error(ErrorCode::CudaError, "cuBLASLt descriptor setup failed: " + cublas_status_str(st));
    }

    CachedAlgo cached;
    const ShapeKey key{M, N, K, workspace_bytes};
    {
        std::lock_guard<std::mutex> lock(impl_->cache_mutex);
        const auto it = impl_->algo_cache.find(key);
        if (it != impl_->algo_cache.end()) {
            cached = it->second;
        }
    }

    if (!cached.found) {
        st = cublasLtMatmulPreferenceCreate(&pref);
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));
        }
        cublasLtMatmulHeuristicResult_t heuristic{};
        int returned_results = 0;
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = cublasLtMatmulAlgoGetHeuristic(
                impl_->lt, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heuristic, &returned_results);
        }
        if (st == CUBLAS_STATUS_SUCCESS && returned_results > 0) {
            cached.found = true;
            cached.algo = heuristic.algo;
            std::lock_guard<std::mutex> lock(impl_->cache_mutex);
            impl_->algo_cache.emplace(key, cached);
        }
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    if (cached.found) {
        st = cublasLtMatmul(
            impl_->lt,
            op_desc,
            &alpha,
            w_f16, a_desc,
            x_f16, b_desc,
            &beta,
            y_f32, c_desc,
            y_f32, c_desc,
            &cached.algo,
            workspace,
            workspace_bytes,
            stream);
        cleanup();
        if (st != CUBLAS_STATUS_SUCCESS) {
            return Status::Error(ErrorCode::CudaError, "cublasLtMatmul failed: " + cublas_status_str(st));
        }
        return Status::Ok();
    }

    cleanup();

    // Fallback to cublasGemmEx with Tensor Ops
    st = cublasSetStream(impl_->blas, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return Status::Error(ErrorCode::CudaError, "cublasSetStream failed: " + cublas_status_str(st));
    }
    st = cublasGemmEx(
        impl_->blas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        static_cast<int>(N),
        static_cast<int>(M),
        static_cast<int>(K),
        &alpha,
        w_f16, CUDA_R_16F, static_cast<int>(K),
        x_f16, CUDA_R_16F, static_cast<int>(K),
        &beta,
        y_f32, CUDA_R_32F, static_cast<int>(N),
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return Status::Error(ErrorCode::CudaError, "cublasGemmEx failed: " + cublas_status_str(st));
    }
    return Status::Ok();
}

Status CublasGemmContext::linear_f32(
    const float* x_f32,
    const float* w_f32,
    float* y_f32,
    int64_t M,
    int64_t N,
    int64_t K,
    cudaStream_t stream) const {
    return matmul_f32(x_f32, w_f32, true, y_f32, M, N, K, stream);
}

Status CublasGemmContext::matmul_f32(
    const float* x_f32, const float* w_f32, bool transpose_b, float* y_f32,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) const {
    if (!impl_ || !impl_->blas) {
        return Status::Error(ErrorCode::InternalError, "CublasGemmContext is not initialized");
    }
    if (M <= 0 || N <= 0 || K <= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "GEMM dimensions must be positive");
    }

    cublasStatus_t st = cublasSetStream(impl_->blas, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return Status::Error(ErrorCode::CudaError, "cublasSetStream failed: " + cublas_status_str(st));
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    st = cublasSgemm(
        impl_->blas,
        transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N,
        CUBLAS_OP_N,
        static_cast<int>(N),
        static_cast<int>(M),
        static_cast<int>(K),
        &alpha,
        w_f32, static_cast<int>(transpose_b ? K : N),
        x_f32, static_cast<int>(K),
        &beta,
        y_f32, static_cast<int>(N));
    if (st != CUBLAS_STATUS_SUCCESS) {
        return Status::Error(ErrorCode::CudaError, "cublasSgemm failed: " + cublas_status_str(st));
    }
    return Status::Ok();
}

Status CublasGemmContext::matmul_f16_to_f32(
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
    float alpha,
    float beta) const {
    if (!impl_ || !impl_->blas) {
        return Status::Error(ErrorCode::InternalError, "CublasGemmContext is not initialized");
    }
    if (M <= 0 || N <= 0 || K <= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "GEMM dimensions must be positive");
    }
    if (!trans_a && trans_b && alpha == 1.0f && beta == 0.0f) {
        // C[M, N] = A[M, K] @ B[N, K]^T
        return linear_f16_to_f32(a_f16, b_f16, c_f32, M, N, K, workspace, workspace_bytes, stream);
    }

    // Row-major C[M, N] = op(A) @ op(B) <=> Col-major C^T[N, M] = op(B)^T @ op(A)^T
    const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int ldb = trans_b ? static_cast<int>(K) : static_cast<int>(N);
    const int lda = trans_a ? static_cast<int>(M) : static_cast<int>(K);
    const int ldc = static_cast<int>(N);

    cublasStatus_t st = cublasSetStream(impl_->blas, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return Status::Error(ErrorCode::CudaError, "cublasSetStream failed: " + cublas_status_str(st));
    }
    st = cublasGemmEx(
        impl_->blas,
        op_b,
        op_a,
        static_cast<int>(N),
        static_cast<int>(M),
        static_cast<int>(K),
        &alpha,
        b_f16, CUDA_R_16F, ldb,
        a_f16, CUDA_R_16F, lda,
        &beta,
        c_f32, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return Status::Error(ErrorCode::CudaError, "cublasGemmEx matmul failed: " + cublas_status_str(st));
    }
    return Status::Ok();
}

namespace sm70 {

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

} // namespace sm70

} // namespace cmoss
