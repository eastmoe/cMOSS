#pragma once

#include "cmoss/core/status.hpp"

#include "cmoss/core/gpu_runtime.hpp"

#include <cstdint>

namespace cmoss {
namespace cuda_ops {

// INT8 operands are stored in FP16 scratch for the existing FP16/FP32 GEMM.
Status qwen35_quantize_convrot_activation(
    const void* x_f16, void* q_f16, float* row_scales,
    int64_t rows, int64_t cols, cudaStream_t stream);

Status qwen35_unpack_w4a8(
    const uint8_t* packed, const uint8_t* group_scales, const float* codebook,
    void* q_f16, size_t numel, cudaStream_t stream);

Status qwen35_dequantize_convrot_embeddings(
    const int8_t* rows_i8, const float* scales, float* out_f32,
    int64_t rows, int64_t cols, cudaStream_t stream);

Status rmsnorm_f32_to_f16_scaled(
    const float* x_f32,
    const void* w_f16,
    void* y_f16,
    float* row_scales,
    int64_t rows,
    int64_t cols,
    float eps,
    bool add_one,
    cudaStream_t stream);

Status rmsnorm_f32_to_f32(
    const float* x_f32,
    const void* w_f16,
    float* y_f32,
    int64_t rows,
    int64_t cols,
    float eps,
    bool add_one,
    cudaStream_t stream);

Status f32_to_f16_row_scaled(
    const float* src_f32,
    void* dst_f16,
    float* row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

Status bf16_to_f16_row_scaled(
    const void* src, void* dst, float* row_scales, int64_t rows, int64_t cols, cudaStream_t stream);

Status swiglu_f32_to_f16_scaled(
    const float* gate_f32,
    const float* up_f32,
    const float* in_row_scales,
    void* out_f16,
    float* out_row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

Status residual_add_scaled_f32(
    float* x_f32,
    const float* delta_f32,
    const float* row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

Status rescale_rows_f32(
    float* x_f32,
    const float* row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

Status qwen35_qk_norm_partial_rope_f32(
    const float* qg_f32,
    const float* k_in_f32,
    float* q_out_f32,
    float* gate_out_f32,
    float* k_out_f32,
    const void* q_norm_w_f16,
    const void* k_norm_w_f16,
    int64_t seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float eps,
    cudaStream_t stream);

Status qwen35_causal_gqa_gated_attn_f32(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    const float* gate_f32,
    float* out_f32,
    int64_t seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream);

// GatedDeltaNet kernels
Status deltanet_causal_conv1d_silu_f32(
    const float* proj_f32,
    const void* conv_w_f16,
    float* out_f32,
    int64_t seq_len,
    int conv_dim,
    int kernel_size,
    cudaStream_t stream);

Status deltanet_prep_gates_f32(
    const float* a_f32,
    const float* b_f32,
    const float* a_log_f32,
    const void* dt_bias_f16,
    float* g_out_f32,
    float* beta_out_f32,
    int64_t seq_len,
    int num_v_heads,
    cudaStream_t stream);

Status deltanet_recurrent_f32(
    const float* mixed_qkv_f32,
    const float* g_f32,
    const float* beta_f32,
    float* out_f32,
    int64_t seq_len,
    int num_k_heads,
    int num_v_heads,
    int head_dim,
    cudaStream_t stream);

Status deltanet_rmsnorm_gated_f32(
    const float* core_out_f32,
    const float* z_f32,
    const float* norm_w_f32,
    float* out_f32,
    int64_t seq_len,
    int num_v_heads,
    int head_dim,
    float eps,
    cudaStream_t stream);

} // namespace cuda_ops
} // namespace cmoss
