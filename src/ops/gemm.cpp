#include "cmoss/ops/gemm.hpp"
#include "cmoss/ops/dispatcher.hpp"

#include <limits>

namespace cmoss {

Result<GemmContext> GemmContext::create() {
    auto dispatcher = SMDispatcher::current();
    if (!dispatcher.ok()) return dispatcher.status();

    const auto& device = dispatcher.value().device_info();
    GemmContext context;
    context.compute_capability_ = 10 * device.sm_major + device.sm_minor;
    return context;
}

Status GemmContext::validate_dimensions(int64_t M, int64_t N, int64_t K) const {
    if (compute_capability_ == 0) {
        return Status::Error(ErrorCode::InternalError, "GEMM context is not initialized");
    }
    constexpr int64_t max_dim = std::numeric_limits<int>::max();
    if (M <= 0 || N <= 0 || K <= 0 || M > max_dim || N > max_dim || K > max_dim) {
        return Status::Error(ErrorCode::InvalidArgument, "GEMM dimensions must be positive 32-bit integers");
    }
    return Status::Ok();
}

Status GemmContext::linear_f16_to_f32(
    const void* x, const void* w, float* y, int64_t M, int64_t N, int64_t K, cudaStream_t stream) const {
    return matmul_f16_to_f32(x, false, w, true, y, M, N, K, stream);
}

Status GemmContext::linear_f32(
    const float* x, const float* w, float* y, int64_t M, int64_t N, int64_t K, cudaStream_t stream) const {
    return matmul_f32(x, w, true, y, M, N, K, stream);
}

} // namespace cmoss
