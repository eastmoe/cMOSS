#include "cmoss/ops/vae_ops.hpp"

#include "cmoss/core/gpu_fp16.hpp"
#include "warp_shuffle.cuh"
#include <algorithm>
#include <cmath>

namespace cmoss {
namespace cuda_ops {

namespace {

__device__ void atomic_add_f64(double* address, double value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
    // Maxwell lacks native FP64 atomics. Compare integer bits so NaN cannot stall the loop.
    auto* bits = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = atomicCAS(bits, 0ULL, 0ULL);
    unsigned long long assumed;
    do {
        assumed = old;
        old = atomicCAS(bits, assumed, __double_as_longlong(value + __longlong_as_double(assumed)));
    } while (old != assumed);
#else
    atomicAdd(address, value);
#endif
}

constexpr float kFp16SafeMax = 16384.0f;

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, warp_shuffle_down(val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += warp_shuffle_down(val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += warp_shuffle_down(val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    const int num_warps = blockDim.x >> 5;
    val = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_max(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_sum_f32(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum_f32(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    const int num_warps = blockDim.x >> 5;
    val = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_sum_f32(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float scale_from_max_abs(const float* d_max_abs) {
    if (!d_max_abs) return 1.0f;
    const float m = *d_max_abs;
    return (m > kFp16SafeMax) ? (m / kFp16SafeMax) : 1.0f;
}

__global__ void vae_bn_unpatchify_to_nhwc_kernel(
    const float* __restrict__ latent_nchw,
    const float* __restrict__ bn_mean,
    const float* __restrict__ bn_var,
    float bn_eps,
    float* __restrict__ out_nhwc,
    int64_t H_lat,
    int64_t W_lat) {
    const int64_t total = 128 * H_lat * W_lat;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t HW_lat = H_lat * W_lat;
    const int64_t ch = idx / HW_lat;
    const int64_t rem = idx % HW_lat;
    const int64_t i = rem / W_lat;
    const int64_t j = rem % W_lat;

    // ch = (c * 2 + pi) * 2 + pj
    const int64_t c = ch >> 2;
    const int64_t pi = (ch >> 1) & 1;
    const int64_t pj = ch & 1;

    const float s = sqrtf(bn_var[ch] + bn_eps);
    const float v = latent_nchw[idx] * s + bn_mean[ch];

    const int64_t oy = i * 2 + pi;
    const int64_t ox = j * 2 + pj;
    const int64_t W_out = W_lat * 2;
    out_nhwc[(oy * W_out + ox) * 32 + c] = v;
}

__global__ void vae_group_norm_stats_kernel(
    const float* __restrict__ x_nhwc,
    double* __restrict__ stats_buf,
    int64_t HW,
    int64_t C,
    int c_per_group,
    int num_splits) {
    __shared__ double smem_sum[32];
    __shared__ double smem_sq[32];

    const int split_idx = blockIdx.x;
    const int g = blockIdx.y;
    const int c_start = g * c_per_group;

    double local_sum = 0.0;
    double local_sq = 0.0;

    const int64_t total_g = HW * c_per_group;
    const int64_t tid = static_cast<int64_t>(split_idx) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(num_splits) * blockDim.x;

    for (int64_t elem = tid; elem < total_g; elem += stride) {
        const int64_t p = elem / c_per_group;
        const int64_t lc = elem % c_per_group;
        const double v = static_cast<double>(x_nhwc[p * C + c_start + lc]);
        local_sum += v;
        local_sq += v * v;
    }

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    local_sum = warp_reduce_sum_f64(local_sum);
    local_sq = warp_reduce_sum_f64(local_sq);
    if (lane == 0) {
        smem_sum[wid] = local_sum;
        smem_sq[wid] = local_sq;
    }
    __syncthreads();

    if (wid == 0) {
        const int num_warps = blockDim.x >> 5;
        double bs = (threadIdx.x < num_warps) ? smem_sum[threadIdx.x] : 0.0;
        double bq = (threadIdx.x < num_warps) ? smem_sq[threadIdx.x] : 0.0;
        bs = warp_reduce_sum_f64(bs);
        bq = warp_reduce_sum_f64(bq);
        if (threadIdx.x == 0) {
            atomic_add_f64(&stats_buf[2 * g], bs);
            atomic_add_f64(&stats_buf[2 * g + 1], bq);
        }
    }
}

__global__ void vae_group_norm_apply_kernel(
    const float* __restrict__ x_nhwc,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y_nhwc,
    const double* __restrict__ stats_buf,
    int64_t HW,
    int64_t C,
    int c_per_group,
    float eps,
    bool apply_silu) {
    const int64_t total = HW * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t c = idx % C;
    const int g = static_cast<int>(c / c_per_group);
    const double n_g = static_cast<double>(HW * c_per_group);
    const double mean = stats_buf[2 * g] / n_g;
    const double var = fmax(0.0, stats_buf[2 * g + 1] / n_g - mean * mean);
    const double inv_std = rsqrt(var + static_cast<double>(eps));

    float val = static_cast<float>((static_cast<double>(x_nhwc[idx]) - mean) * inv_std) * gamma[c] + beta[c];
    if (apply_silu) {
        val = val / (1.0f + expf(-val));
    }
    y_nhwc[idx] = val;
}

__global__ void vae_im2col_3x3_nhwc_to_f16_scaled_kernel(
    const float* __restrict__ x_nhwc,
    __half* __restrict__ col_f16,
    float* __restrict__ row_scales,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t H_out,
    int64_t W_out,
    bool upsample_2x) {
    __shared__ float smem[32];
    const int64_t p = blockIdx.x;
    const int64_t oy = row_start + (p / W_out);
    const int64_t ox = p % W_out;
    const int64_t K = 9 * C_in;

    float local_max = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        const int64_t kk = k / C_in;
        const int64_t ci = k % C_in;
        const int64_t kh = kk / 3;
        const int64_t kw = kk % 3;
        const int64_t ry = oy + kh - 1;
        const int64_t rx = ox + kw - 1;
        if (ry >= 0 && ry < H_out && rx >= 0 && rx < W_out) {
            const int64_t sy = upsample_2x ? (ry >> 1) : ry;
            const int64_t sx = upsample_2x ? (rx >> 1) : rx;
            const float v = x_nhwc[(sy * W_in + sx) * C_in + ci];
            local_max = fmaxf(local_max, fabsf(v));
        }
    }

    const float row_max = block_reduce_max(local_max, smem);
    const float row_scale = (row_max > kFp16SafeMax) ? (row_max / kFp16SafeMax) : 1.0f;
    const float inv_scale = 1.0f / row_scale;
    if (threadIdx.x == 0 && row_scales) {
        row_scales[p] = row_scale;
    }

    __half* dst = col_f16 + p * K;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        const int64_t kk = k / C_in;
        const int64_t ci = k % C_in;
        const int64_t kh = kk / 3;
        const int64_t kw = kk % 3;
        const int64_t ry = oy + kh - 1;
        const int64_t rx = ox + kw - 1;
        float v = 0.0f;
        if (ry >= 0 && ry < H_out && rx >= 0 && rx < W_out) {
            const int64_t sy = upsample_2x ? (ry >> 1) : ry;
            const int64_t sx = upsample_2x ? (rx >> 1) : rx;
            v = x_nhwc[(sy * W_in + sx) * C_in + ci];
        }
        dst[k] = __float2half(v * inv_scale);
    }
}

__global__ void vae_im2col_3x3_nhwc_f32_kernel(
    const float* __restrict__ x_nhwc,
    float* __restrict__ col_f32,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t strip_h,
    int64_t H_out,
    int64_t W_out,
    bool upsample_2x) {
    const int64_t K = 9 * C_in;
    const int64_t total = strip_h * W_out * K;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t p = idx / K;
    const int64_t k = idx % K;
    const int64_t oy = row_start + (p / W_out);
    const int64_t ox = p % W_out;
    const int64_t kk = k / C_in;
    const int64_t ci = k % C_in;
    const int64_t kh = kk / 3;
    const int64_t kw = kk % 3;
    const int64_t ry = oy + kh - 1;
    const int64_t rx = ox + kw - 1;

    float v = 0.0f;
    if (ry >= 0 && ry < H_out && rx >= 0 && rx < W_out) {
        const int64_t sy = upsample_2x ? (ry >> 1) : ry;
        const int64_t sx = upsample_2x ? (rx >> 1) : rx;
        v = x_nhwc[(sy * W_in + sx) * C_in + ci];
    }
    col_f32[idx] = v;
}

__global__ void vae_rescale_bias_residual_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ row_scales,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    int64_t rows,
    int64_t cols) {
    const int64_t total = rows * cols;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t r = idx / cols;
    const int64_t c = idx % cols;
    float v = y[idx];
    if (row_scales) v *= row_scales[r];
    if (bias) v += bias[c];
    if (residual) v += residual[idx];
    y[idx] = v;
}

__global__ void vae_postprocess_to_rgb8_kernel(
    const float* __restrict__ dec_nhwc,
    uint8_t* __restrict__ out_rgb8,
    int64_t total) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float v = fminf(fmaxf((dec_nhwc[idx] + 1.0f) * 0.5f, 0.0f), 1.0f);
    out_rgb8[idx] = static_cast<uint8_t>(lrintf(v * 255.0f));
}

__global__ void vae_preprocess_rgb8_to_nhwc_f32_kernel(
    const uint8_t* __restrict__ rgb8,
    float* __restrict__ out_nhwc,
    int64_t total) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    out_nhwc[idx] = static_cast<float>(rgb8[idx]) * (1.0f / 127.5f) - 1.0f;
}

__global__ void vae_im2col_3x3_downsample_nhwc_to_f16_scaled_kernel(
    const float* __restrict__ x_nhwc,
    __half* __restrict__ col_f16,
    float* __restrict__ row_scales,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t H_out,
    int64_t W_out) {
    __shared__ float smem[32];
    const int64_t p = blockIdx.x;
    const int64_t oy = row_start + (p / W_out);
    const int64_t ox = p % W_out;
    const int64_t K = 9 * C_in;

    float local_max = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        const int64_t kk = k / C_in;
        const int64_t ci = k % C_in;
        const int64_t kh = kk / 3;
        const int64_t kw = kk % 3;
        const int64_t sy = oy * 2 + kh;
        const int64_t sx = ox * 2 + kw;
        float v = 0.0f;
        if (sy < H_in && sx < W_in) {
            v = x_nhwc[(sy * W_in + sx) * C_in + ci];
        }
        local_max = fmaxf(local_max, fabsf(v));
    }

    const float row_max = block_reduce_max(local_max, smem);
    const float row_scale = (row_max > kFp16SafeMax) ? (row_max / kFp16SafeMax) : 1.0f;
    const float inv_scale = 1.0f / row_scale;
    if (threadIdx.x == 0 && row_scales) {
        row_scales[p] = row_scale;
    }

    __half* dst = col_f16 + p * K;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        const int64_t kk = k / C_in;
        const int64_t ci = k % C_in;
        const int64_t kh = kk / 3;
        const int64_t kw = kk % 3;
        const int64_t sy = oy * 2 + kh;
        const int64_t sx = ox * 2 + kw;
        float v = 0.0f;
        if (sy < H_in && sx < W_in) {
            v = x_nhwc[(sy * W_in + sx) * C_in + ci];
        }
        dst[k] = __float2half(v * inv_scale);
    }
}

__global__ void vae_im2col_3x3_downsample_nhwc_f32_kernel(
    const float* __restrict__ x_nhwc,
    float* __restrict__ col_f32,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t strip_h,
    int64_t W_out) {
    const int64_t K = 9 * C_in;
    const int64_t total = strip_h * W_out * K;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t p = idx / K;
    const int64_t k = idx % K;
    const int64_t oy = row_start + (p / W_out);
    const int64_t ox = p % W_out;
    const int64_t kk = k / C_in;
    const int64_t ci = k % C_in;
    const int64_t kh = kk / 3;
    const int64_t kw = kk % 3;
    const int64_t sy = oy * 2 + kh;
    const int64_t sx = ox * 2 + kw;

    float v = 0.0f;
    if (sy < H_in && sx < W_in) {
        v = x_nhwc[(sy * W_in + sx) * C_in + ci];
    }
    col_f32[idx] = v;
}

__global__ void vae_patchify_bn_norm_to_nchw_kernel(
    const float* __restrict__ moments_nhwc,
    int64_t moments_channels,
    const float* __restrict__ bn_mean,
    const float* __restrict__ bn_var,
    float bn_eps,
    float* __restrict__ out_latent_nchw,
    int64_t H_lat,
    int64_t W_lat) {
    const int64_t total = 128 * H_lat * W_lat;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t HW_lat = H_lat * W_lat;
    const int64_t ch = idx / HW_lat;
    const int64_t rem = idx % HW_lat;
    const int64_t i = rem / W_lat;
    const int64_t j = rem % W_lat;

    // ch = (c * 2 + pi) * 2 + pj
    const int64_t c = ch >> 2;
    const int64_t pi = (ch >> 1) & 1;
    const int64_t pj = ch & 1;

    const int64_t sy = i * 2 + pi;
    const int64_t sx = j * 2 + pj;
    const int64_t W_mom = W_lat * 2;
    const float v = moments_nhwc[(sy * W_mom + sx) * moments_channels + c];
    const float inv_std = rsqrtf(bn_var[ch] + bn_eps);
    out_latent_nchw[idx] = (v - bn_mean[ch]) * inv_std;
}

__global__ void extract_head_absmax_kernel(
    const float* __restrict__ src,
    float* __restrict__ out_max_abs,
    int64_t seq_len,
    int64_t stride,
    int64_t head_offset,
    int64_t head_dim) {
    __shared__ float smem[32];
    const int64_t total = seq_len * head_dim;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;

    float local_max = 0.0f;
    for (int64_t idx = start; idx < total; idx += step) {
        const int64_t r = idx / head_dim;
        const int64_t d = idx % head_dim;
        local_max = fmaxf(local_max, fabsf(src[r * stride + head_offset + d]));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) {
        atomicMax(reinterpret_cast<unsigned int*>(out_max_abs), __float_as_uint(bmax));
    }
}

__global__ void extract_head_f32_to_f16_scaled_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst_f16,
    const float* __restrict__ d_max_abs,
    int64_t seq_len,
    int64_t stride,
    int64_t head_offset,
    int64_t head_dim) {
    const int64_t total = seq_len * head_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float inv_scale = 1.0f / scale_from_max_abs(d_max_abs);
    const int64_t r = idx / head_dim;
    const int64_t d = idx % head_dim;
    dst_f16[idx] = __float2half(src[r * stride + head_offset + d] * inv_scale);
}

template<typename Output>
__global__ void attn_softmax_scale_kernel(
    const float* scores_f32,
    Output* probs,
    int64_t cols,
    float base_scale,
    const float* __restrict__ d_q_max_abs,
    const float* __restrict__ d_k_max_abs) {
    __shared__ float max_smem[32];
    __shared__ float sum_smem[32];
    const int64_t row = blockIdx.x;
    const float eff_scale = base_scale * scale_from_max_abs(d_q_max_abs) * scale_from_max_abs(d_k_max_abs);
    const float* srow = scores_f32 + row * cols;
    Output* prow = probs + row * cols;

    float local_max = -1e38f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, srow[c] * eff_scale);
    }
    const float row_max = block_reduce_max(local_max, max_smem);

    float local_sum = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        local_sum += expf(srow[c] * eff_scale - row_max);
    }
    const float row_sum = block_reduce_sum_f32(local_sum, sum_smem);
    const float inv_sum = 1.0f / fmaxf(row_sum, 1e-20f);

    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float p = expf(srow[c] * eff_scale - row_max) * inv_sum;
        prow[c] = static_cast<Output>(p);
    }
}

__global__ void scatter_head_f32_scaled_kernel(
    const float* __restrict__ src_head,
    float* __restrict__ dst,
    const float* __restrict__ d_v_max_abs,
    int64_t seq_len,
    int64_t stride,
    int64_t head_offset,
    int64_t head_dim) {
    const int64_t total = seq_len * head_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float scale = scale_from_max_abs(d_v_max_abs);
    const int64_t r = idx / head_dim;
    const int64_t d = idx % head_dim;
    dst[r * stride + head_offset + d] = src_head[idx] * scale;
}

} // namespace

Status vae_bn_unpatchify_to_nhwc_f32(
    const float* latent_nchw,
    const float* bn_mean,
    const float* bn_var,
    float bn_eps,
    float* out_nhwc,
    int64_t H_lat,
    int64_t W_lat,
    cudaStream_t stream) {
    const int64_t total = 128 * H_lat * W_lat;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    vae_bn_unpatchify_to_nhwc_kernel<<<blocks, kThreads, 0, stream>>>(
        latent_nchw, bn_mean, bn_var, bn_eps, out_nhwc, H_lat, W_lat);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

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
    cudaStream_t stream) {
    const int64_t HW = H * W;
    if (HW <= 0 || C <= 0 || num_groups <= 0 || C % num_groups != 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid GroupNorm dimensions");
    }
    const int c_per_group = static_cast<int>(C / num_groups);
    CMOSS_CHECK_CUDA(cudaMemsetAsync(stats_buf, 0, static_cast<size_t>(2 * num_groups) * sizeof(double), stream));

    const int num_splits = static_cast<int>(std::min<int64_t>(32, std::max<int64_t>(1, (HW * c_per_group + 255) / 256)));
    dim3 grid_stats(static_cast<unsigned int>(num_splits), static_cast<unsigned int>(num_groups));
    vae_group_norm_stats_kernel<<<grid_stats, 256, 0, stream>>>(
        x_nhwc, stats_buf, HW, C, c_per_group, num_splits);
    CMOSS_CHECK_CUDA(cudaGetLastError());

    const int64_t total = HW * C;
    const int blocks = static_cast<int>((total + 255) / 256);
    vae_group_norm_apply_kernel<<<blocks, 256, 0, stream>>>(
        x_nhwc, gamma, beta, y_nhwc, stats_buf, HW, C, c_per_group, eps, apply_silu);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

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
    cudaStream_t stream) {
    if (strip_h <= 0 || H_in <= 0 || W_in <= 0) return Status::Ok();
    const int64_t H_out = upsample_2x ? 2 * H_in : H_in;
    const int64_t W_out = upsample_2x ? 2 * W_in : W_in;
    const int64_t num_pixels = strip_h * W_out;
    vae_im2col_3x3_nhwc_to_f16_scaled_kernel<<<static_cast<unsigned int>(num_pixels), 256, 0, stream>>>(
        x_nhwc, static_cast<__half*>(col_f16), row_scales,
        H_in, W_in, C_in, row_start, H_out, W_out, upsample_2x);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status vae_im2col_3x3_nhwc_f32(
    const float* x_nhwc,
    float* col_f32,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t strip_h,
    bool upsample_2x,
    cudaStream_t stream) {
    if (strip_h <= 0 || H_in <= 0 || W_in <= 0) return Status::Ok();
    const int64_t H_out = upsample_2x ? 2 * H_in : H_in;
    const int64_t W_out = upsample_2x ? 2 * W_in : W_in;
    const int64_t total = strip_h * W_out * (9 * C_in);
    const int blocks = static_cast<int>((total + 255) / 256);
    vae_im2col_3x3_nhwc_f32_kernel<<<blocks, 256, 0, stream>>>(
        x_nhwc, col_f32, H_in, W_in, C_in, row_start, strip_h, H_out, W_out, upsample_2x);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status vae_rescale_bias_residual_f32(
    float* y_f32,
    const float* row_scales,
    const float* bias_f32,
    const float* residual_f32,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    const int64_t total = rows * cols;
    if (total <= 0) return Status::Ok();
    const int blocks = static_cast<int>((total + 255) / 256);
    vae_rescale_bias_residual_f32_kernel<<<blocks, 256, 0, stream>>>(
        y_f32, row_scales, bias_f32, residual_f32, rows, cols);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status vae_postprocess_to_rgb8(
    const float* dec_nhwc,
    uint8_t* out_rgb8,
    int64_t num_pixels,
    cudaStream_t stream) {
    const int64_t total = num_pixels * 3;
    if (total <= 0) return Status::Ok();
    const int blocks = static_cast<int>((total + 255) / 256);
    vae_postprocess_to_rgb8_kernel<<<blocks, 256, 0, stream>>>(dec_nhwc, out_rgb8, total);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status vae_preprocess_rgb8_to_nhwc_f32(
    const uint8_t* rgb8,
    float* out_nhwc,
    int64_t total_elems,
    cudaStream_t stream) {
    if (total_elems <= 0) return Status::Ok();
    const int blocks = static_cast<int>((total_elems + 255) / 256);
    vae_preprocess_rgb8_to_nhwc_f32_kernel<<<blocks, 256, 0, stream>>>(rgb8, out_nhwc, total_elems);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status vae_im2col_3x3_downsample_nhwc_to_f16_scaled(
    const float* x_nhwc,
    void* col_f16,
    float* row_scales,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t strip_h,
    cudaStream_t stream) {
    const int64_t H_out = H_in / 2;
    const int64_t W_out = W_in / 2;
    const int64_t pixels = strip_h * W_out;
    if (pixels <= 0) return Status::Ok();
    vae_im2col_3x3_downsample_nhwc_to_f16_scaled_kernel<<<static_cast<unsigned int>(pixels), 256, 0, stream>>>(
        x_nhwc, static_cast<__half*>(col_f16), row_scales, H_in, W_in, C_in, row_start, H_out, W_out);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status vae_im2col_3x3_downsample_nhwc_f32(
    const float* x_nhwc,
    float* col_f32,
    int64_t H_in,
    int64_t W_in,
    int64_t C_in,
    int64_t row_start,
    int64_t strip_h,
    cudaStream_t stream) {
    const int64_t W_out = W_in / 2;
    const int64_t K = 9 * C_in;
    const int64_t total = strip_h * W_out * K;
    if (total <= 0) return Status::Ok();
    const int blocks = static_cast<int>((total + 255) / 256);
    vae_im2col_3x3_downsample_nhwc_f32_kernel<<<blocks, 256, 0, stream>>>(
        x_nhwc, col_f32, H_in, W_in, C_in, row_start, strip_h, W_out);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status vae_patchify_bn_norm_to_nchw_f32(
    const float* moments_nhwc,
    int64_t moments_channels,
    const float* bn_mean,
    const float* bn_var,
    float bn_eps,
    float* out_latent_nchw,
    int64_t H_lat,
    int64_t W_lat,
    cudaStream_t stream) {
    const int64_t total = 128 * H_lat * W_lat;
    if (total <= 0) return Status::Ok();
    const int blocks = static_cast<int>((total + 255) / 256);
    vae_patchify_bn_norm_to_nchw_kernel<<<blocks, 256, 0, stream>>>(
        moments_nhwc, moments_channels, bn_mean, bn_var, bn_eps, out_latent_nchw, H_lat, W_lat);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status extract_head_absmax_f32(
    const float* src,
    float* out_max_abs,
    int64_t seq_len,
    int64_t stride,
    int64_t head_offset,
    int64_t head_dim,
    cudaStream_t stream) {
    CMOSS_CHECK_CUDA(cudaMemsetAsync(out_max_abs, 0, sizeof(float), stream));
    const int64_t total = seq_len * head_dim;
    if (total <= 0) return Status::Ok();
    const int blocks = static_cast<int>(std::min<int64_t>(256, (total + 255) / 256));
    extract_head_absmax_kernel<<<blocks, 256, 0, stream>>>(
        src, out_max_abs, seq_len, stride, head_offset, head_dim);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status extract_head_f32_to_f16_scaled(
    const float* src,
    void* dst_f16,
    const float* d_max_abs,
    int64_t seq_len,
    int64_t stride,
    int64_t head_offset,
    int64_t head_dim,
    cudaStream_t stream) {
    const int64_t total = seq_len * head_dim;
    if (total <= 0) return Status::Ok();
    const int blocks = static_cast<int>((total + 255) / 256);
    extract_head_f32_to_f16_scaled_kernel<<<blocks, 256, 0, stream>>>(
        src, static_cast<__half*>(dst_f16), d_max_abs, seq_len, stride, head_offset, head_dim);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status attn_softmax_scale_to_f16(
    const float* scores_f32,
    void* probs_f16,
    int64_t rows,
    int64_t cols,
    float base_scale,
    const float* d_q_max_abs,
    const float* d_k_max_abs,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    attn_softmax_scale_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        scores_f32, static_cast<__half*>(probs_f16), cols, base_scale, d_q_max_abs, d_k_max_abs);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status attn_softmax_f32_inplace(float* scores, int64_t rows, int64_t cols, float scale, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    attn_softmax_scale_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        scores, scores, cols, scale, nullptr, nullptr);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status scatter_head_f32_scaled(
    const float* src_head,
    float* dst,
    const float* d_v_max_abs,
    int64_t seq_len,
    int64_t stride,
    int64_t head_offset,
    int64_t head_dim,
    cudaStream_t stream) {
    const int64_t total = seq_len * head_dim;
    if (total <= 0) return Status::Ok();
    const int blocks = static_cast<int>((total + 255) / 256);
    scatter_head_f32_scaled_kernel<<<blocks, 256, 0, stream>>>(
        src_head, dst, d_v_max_abs, seq_len, stride, head_offset, head_dim);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

} // namespace cuda_ops
} // namespace cmoss
