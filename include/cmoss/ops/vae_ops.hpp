#pragma once

#include "cmoss/core/status.hpp"

#include "cmoss/core/gpu_runtime.hpp"

#include <cstdint>

namespace cmoss {
namespace cuda_ops {

// BN denormalization + 2x2 spatial unpatchify from NCHW [128, H_lat, W_lat] to NHWC [2*H_lat, 2*W_lat, 32].
Status vae_bn_unpatchify_to_nhwc_f32(
    const float* latent_nchw,
    const float* bn_mean,
    const float* bn_var,
    float bn_eps,
    float* out_nhwc,
    int64_t H_lat,
    int64_t W_lat,
    cudaStream_t stream);

// NHWC GroupNorm with FP64 variance accumulation + optional SiLU.
// stats_buf must have at least 2 * num_groups doubles.
Status vae_group_norm_nhwc_f32(
    const float* x_nhwc,
    const float* gamma,
    const float* beta,
    float* y_nhwc,
    double* stats_buf,
    int64_t H,
    int64_t W,
    int64_t C,
    int num_groups,
    float eps,
    bool apply_silu,
    cudaStream_t stream);

// Strip-chunked 3x3 im2col in NHWC with optional fused 2x nearest-neighbor upsample and per-row FP16 scaling.
Status vae_im2col_3x3_nhwc_to_f16_scaled(
    const float* x_nhwc,
    void* col_f16,
    float* row_scales,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t strip_h,
    bool upsample_2x,
    cudaStream_t stream);

// Strip-chunked 3x3 im2col in NHWC outputting pure FP32 (used for conv_out).
Status vae_im2col_3x3_nhwc_f32(
    const float* x_nhwc,
    float* col_f32,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t strip_h,
    bool upsample_2x,
    cudaStream_t stream);

// y[r, c] = y[r, c] * (row_scales ? row_scales[r] : 1) + (bias ? bias[c] : 0) + (res ? res[r, c] : 0)
Status vae_rescale_bias_residual_f32(
    float* y_f32,
    const float* row_scales,
    const float* bias_f32,
    const float* residual_f32,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream);

// Maps decoder [-1, 1] NHWC float output to [0, 255] uint8 RGB.
Status vae_postprocess_to_rgb8(
    const float* dec_nhwc,
    uint8_t* out_rgb8,
    int64_t num_pixels,
    cudaStream_t stream);

// Maps [0, 255] uint8 RGB to [-1, 1] NHWC float32.
Status vae_preprocess_rgb8_to_nhwc_f32(
    const uint8_t* rgb8,
    float* out_nhwc,
    int64_t total_elems,
    cudaStream_t stream);

// Strip-chunked 3x3 stride-2 downsample im2col in NHWC with asymmetric right/bottom zero-padding
// matching PyTorch F.pad(x, (0, 1, 0, 1)) + Conv2d(k=3, stride=2, padding=0).
Status vae_im2col_3x3_downsample_nhwc_to_f16_scaled(
    const float* x_nhwc,
    void* col_f16,
    float* row_scales,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t strip_h,
    cudaStream_t stream);

Status vae_im2col_3x3_downsample_nhwc_f32(
    const float* x_nhwc,
    float* col_f32,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t strip_h,
    cudaStream_t stream);

// Takes posterior moments NHWC [2*H_lat, 2*W_lat, moments_channels], extracts the first 32 mean
// channels, 2x2 patchifies to 128 channels, and normalizes with bn.running_mean / bn.running_var.
Status vae_patchify_bn_norm_to_nchw_f32(
    const float* moments_nhwc,
    int64_t moments_channels,
    const float* bn_mean,
    const float* bn_var,
    float bn_eps,
    float* out_latent_nchw,
    int64_t H_lat,
    int64_t W_lat,
    cudaStream_t stream);

// Shared chunked GEMM attention helpers (used by Flux2VaeDecoder mid.attn_1 and MossDiT for S >= 1024).
Status extract_head_absmax_f32(
    const float* src,
    float* out_max_abs,
    int64_t seq_len,
    int64_t stride,
    int64_t head_offset,
    int64_t head_dim,
    cudaStream_t stream);

Status extract_head_f32_to_f16_scaled(
    const float* src,
    void* dst_f16,
    const float* d_max_abs,
    int64_t seq_len,
    int64_t stride,
    int64_t head_offset,
    int64_t head_dim,
    cudaStream_t stream);

Status attn_softmax_scale_to_f16(
    const float* scores_f32,
    void* probs_f16,
    int64_t rows,
    int64_t cols,
    float base_scale,
    const float* d_q_max_abs,
    const float* d_k_max_abs,
    cudaStream_t stream);

Status attn_softmax_f32_inplace(float* scores, int64_t rows, int64_t cols, float scale, cudaStream_t stream);

Status scatter_head_f32_scaled(
    const float* src_head,
    float* dst,
    const float* d_v_max_abs,
    int64_t seq_len,
    int64_t stride,
    int64_t head_offset,
    int64_t head_dim,
    cudaStream_t stream);

} // namespace cuda_ops
} // namespace cmoss
