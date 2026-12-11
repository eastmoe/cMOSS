#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/core/types.hpp"

#include "cmoss/core/gpu_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace cmoss {
enum class GgmlType : uint32_t;

namespace cuda_ops {

// Regular Hadamard-256 transform (ConvRot) + per-row dynamic FP16 scaling.
Status convrot_fwht256_f32_to_f16_scaled(
    const float* x_f32,
    void* out_f16,
    float* row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

// Raw INT8 -> F16 cast (no scale; exact for [-127, 127]).
Status dequant_i8_to_f16_raw(
    const int8_t* w_i8,
    void* w_f16,
    size_t n,
    cudaStream_t stream);

Status dequant_gguf_to_f16(
    const uint8_t* packed,
    void* out_f16,
    size_t numel,
    GgmlType type,
    cudaStream_t stream);

// Post-GEMM scaling: y[m, n] *= row_scales[m] * col_scales[n].
Status scale_rows_cols_f32(
    float* y_f32,
    const float* row_scales,
    const float* col_scales,
    int64_t M,
    int64_t N,
    cudaStream_t stream);

Status dit_linear_epilogue_f32(
    float* y, const float* row_scale, const float* col_scale, const void* bias,
    int rows, int cols, cudaStream_t stream, DType bias_dtype = DType::F16);

Status add_bias_f32(
    float* y_f32,
    const void* bias_f16,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

Status silu_inplace_f32(
    float* x_f32,
    size_t n,
    cudaStream_t stream);

Status modulated_rmsnorm_f32(
    const float* x_f32,
    const void* w_f16,
    const float* shift_f32,
    const float* scale_f32,
    float* y_f32,
    int64_t rows,
    int64_t cols,
    float eps,
    cudaStream_t stream,
    DType weight_dtype = DType::F16);

inline constexpr int kTeaCacheL1Blocks = 128;

// Emits interleaved partial L1 sums (difference, previous magnitude) and saves current.
Status dit_tea_cache_l1_f32(
    const float* current, float* previous, float* partials, size_t n, cudaStream_t stream);

// Replaces the transformer input with the residual (output - input).
Status dit_tea_cache_residual_f32(
    float* input, const float* output, size_t n, cudaStream_t stream);

Status gated_residual_add_f32(
    float* x_f32,
    const float* y_f32,
    const float* gate_f32,
    const float* row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

Status dit_situ_f32(
    const float* hidden_f32,
    const float* gate_f32,
    float* out_f32,
    int64_t rows,
    int64_t ffn_dim,
    bool interleaved_up_gate,
    cudaStream_t stream);

// Supports either fused qkv_f32 [seq_len, 3*dim] (when q_sep_f32 == nullptr)
// or separate q_sep_f32/k_sep_f32/v_sep_f32 [seq_len, dim].
Status dit_qk_norm_rope_4d_f32(
    const float* qkv_f32,
    const float* q_sep_f32,
    const float* k_sep_f32,
    const float* v_sep_f32,
    float* q_out_f32,
    float* k_out_f32,
    float* v_out_f32,
    const void* q_norm_w_f16,
    const void* k_norm_w_f16,
    const float* pos_ids_4d,
    int64_t seq_len,
    int num_heads,
    int head_dim,
    float rope_theta,
    float eps,
    cudaStream_t stream,
    const float* rope_f32 = nullptr,
    DType q_norm_dtype = DType::F16,
    DType k_norm_dtype = DType::F16);

// Output [seq_len, 64, 2] angle coefficients, reused by all DiT blocks.
Status dit_build_rope_4d_f32(
    const float* pos_ids_4d, float* rope_f32, int64_t seq_len, float theta, cudaStream_t stream);

// Convert interleaved [hidden, gate] directly to the FFN down-projection layout.
Status dit_situ_to_f16(
    const float* hidden_gate, void* out, int64_t rows, int64_t cols, bool convrot, cudaStream_t stream);

Status dit_bidirectional_flash_attn_f32(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    float* out_f32,
    int64_t seq_q,
    int64_t seq_kv,
    int num_heads,
    int head_dim,
    cudaStream_t stream);

inline Status dit_bidirectional_flash_attn_f32(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    float* out_f32,
    int64_t seq_len,
    int num_heads,
    int head_dim,
    cudaStream_t stream) {
    return dit_bidirectional_flash_attn_f32(
        q_f32, k_f32, v_f32, out_f32, seq_len, seq_len, num_heads, head_dim, stream);
}

Status nchw_to_nhwc_f32(
    const float* src,
    float* dst,
    int64_t C,
    int64_t H,
    int64_t W,
    cudaStream_t stream);

Status nhwc_to_nchw_f32(
    const float* src,
    float* dst,
    int64_t C,
    int64_t H,
    int64_t W,
    cudaStream_t stream);

Status add_scaled_f32(
    float* dst,
    const float* src,
    float alpha,
    size_t n,
    cudaStream_t stream);

Status add_scaled_strided_cols_f32(
    float* dst,
    int64_t dst_stride,
    int64_t dst_col_offset,
    const float* src,
    int64_t rows,
    int64_t cols,
    float alpha,
    cudaStream_t stream);

Status merge_lora_to_f16_weight(
    void* base_w_f16,
    int64_t base_row_offset,
    const float* delta_f32,
    float scale,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

} // namespace cuda_ops

namespace sm70 {

// head_dim=128. Workspace: 3 * seq * heads * 128 FP16 values and 3 * heads FP32 maxima.
Status dit_flash_attn_mma884(
    const float* q, const float* k, const float* v, float* out,
    void* packed, float* maxima, int query_len, int kv_len, int heads, cudaStream_t stream);

} // namespace sm70
} // namespace cmoss
