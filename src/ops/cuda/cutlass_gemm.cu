#include "cmoss/ops/gemm.hpp"

#include <cutlass/gemm/device/gemm.h>

namespace cmoss {
namespace {

using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using cutlass::gemm::GemmShape;

template<class T, class LayoutA, class LayoutB>
using SimtGemm = cutlass::gemm::device::Gemm<
    T, LayoutA, T, LayoutB, float, Row, float,
    cutlass::arch::OpClassSimt, cutlass::arch::Sm50>;

template<class LayoutB, class Arch, class Instruction>
using TensorGemm = cutlass::gemm::device::Gemm<
    Half, Row, Half, LayoutB, float, Row, float, cutlass::arch::OpClassTensorOp, Arch,
    GemmShape<64, 128, 32>, GemmShape<32, 64, 32>, Instruction>;

template<class Gemm>
auto arguments(const typename Gemm::ElementA* a, const typename Gemm::ElementB* b,
               float* c, cutlass::gemm::GemmCoord shape, float alpha, float beta) {
    using LayoutA = typename Gemm::LayoutA;
    using LayoutB = typename Gemm::LayoutB;
    return typename Gemm::Arguments{
        shape, {a, LayoutA::packed({shape.m(), shape.k()})}, {b, LayoutB::packed({shape.k(), shape.n()})},
        {c, shape.n()}, {c, shape.n()}, {alpha, beta}};
}

Status check_cutlass(cutlass::Status status) {
    if (status == cutlass::Status::kSuccess) return Status::Ok();
    return Status::Error(ErrorCode::CudaError, std::string("CUTLASS GEMM: ") + cutlassGetStatusString(status));
}

template<class Gemm>
Status run_simt(const typename Gemm::ElementA* a, const typename Gemm::ElementB* b,
                float* c, cutlass::gemm::GemmCoord shape, float alpha, float beta, cudaStream_t stream) {
    const auto args = arguments<Gemm>(a, b, c, shape, alpha, beta);
    CMOSS_RETURN_IF_ERROR(check_cutlass(Gemm::can_implement(args)));
    return check_cutlass(Gemm{}(args, nullptr, stream));
}

template<class Tensor, class Simt>
Status run_tensor_or_simt(const Half* a, const Half* b, float* c,
                          cutlass::gemm::GemmCoord shape, float alpha, float beta, cudaStream_t stream) {
    const auto args = arguments<Tensor>(a, b, c, shape, alpha, beta);
    if (Tensor::can_implement(args) == cutlass::Status::kSuccess) {
        return check_cutlass(Tensor{}(args, nullptr, stream));
    }
    return run_simt<Simt>(a, b, c, shape, alpha, beta, stream);
}

template<class LayoutB>
Status run_half(const Half* a, bool trans_a, const Half* b, float* c,
                cutlass::gemm::GemmCoord shape, float alpha, float beta,
                cudaStream_t stream, int compute_capability) {
    using Simt = SimtGemm<Half, Row, LayoutB>;
    if (trans_a) {
        return run_simt<SimtGemm<Half, Column, LayoutB>>(a, b, c, shape, alpha, beta, stream);
    }
    if (compute_capability >= 75) {
        using Tensor = TensorGemm<LayoutB, cutlass::arch::Sm75, GemmShape<16, 8, 8>>;
        return run_tensor_or_simt<Tensor, Simt>(a, b, c, shape, alpha, beta, stream);
    }
    if (compute_capability >= 70) {
        using Tensor = TensorGemm<LayoutB, cutlass::arch::Sm70, GemmShape<8, 8, 4>>;
        return run_tensor_or_simt<Tensor, Simt>(a, b, c, shape, alpha, beta, stream);
    }
    return run_simt<Simt>(a, b, c, shape, alpha, beta, stream);
}

} // namespace

Status GemmContext::matmul_f16_to_f32(
    const void* a, bool trans_a, const void* b, bool trans_b, float* c,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream, float alpha, float beta) const {
    CMOSS_RETURN_IF_ERROR(validate_dimensions(M, N, K));
    const cutlass::gemm::GemmCoord shape(static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    const auto* lhs = static_cast<const Half*>(a);
    const auto* rhs = static_cast<const Half*>(b);
    if (trans_b) {
        return run_half<Column>(lhs, trans_a, rhs, c, shape, alpha, beta, stream, compute_capability_);
    }
    return run_half<Row>(lhs, trans_a, rhs, c, shape, alpha, beta, stream, compute_capability_);
}

Status GemmContext::matmul_f32(
    const float* a, const float* b, bool trans_b, float* c,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) const {
    CMOSS_RETURN_IF_ERROR(validate_dimensions(M, N, K));
    const cutlass::gemm::GemmCoord shape(static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    if (trans_b) {
        return run_simt<SimtGemm<float, Row, Column>>(a, b, c, shape, 1.0f, 0.0f, stream);
    }
    return run_simt<SimtGemm<float, Row, Row>>(a, b, c, shape, 1.0f, 0.0f, stream);
}

} // namespace cmoss
