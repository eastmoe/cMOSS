#include "cmoss/ops/qwen35_ops.hpp"

#include "cmoss/core/gpu_fp16.hpp"
#include "warp_shuffle.cuh"
#include <cmath>

namespace cmoss {
namespace cuda_ops {

namespace {

// A separate broadcast slot stays valid while other warps start the next reduction.
constexpr int kReductionResult = 32;

constexpr float kFp16SafeMax = 16384.0f;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += warp_shuffle_down(val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, warp_shuffle_down(val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    const int num_warps = blockDim.x >> 5;
    val = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem[kReductionResult] = val;
    __syncthreads();
    return smem[kReductionResult];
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
    if (threadIdx.x == 0) smem[kReductionResult] = val;
    __syncthreads();
    return smem[kReductionResult];
}

__global__ void rmsnorm_f32_to_f16_scaled_kernel(
    const float* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    float* __restrict__ row_scales,
    int64_t cols,
    float eps,
    bool add_one) {
    __shared__ float smem[kReductionResult + 1];
    const int64_t row = blockIdx.x;
    const float* xr = x + row * cols;
    __half* yr = y + row * cols;

    float sum_sq = 0.0f;
    for (int64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        const float v = xr[j];
        sum_sq += v * v;
    }
    const float total_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);

    float max_abs = 0.0f;
    for (int64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        const float wv = __half2float(w[j]);
        const float scale_w = add_one ? (1.0f + wv) : wv;
        const float out_v = xr[j] * inv_rms * scale_w;
        max_abs = fmaxf(max_abs, fabsf(out_v));
    }
    const float row_max = block_reduce_max(max_abs, smem);
    const float row_scale = (row_max > kFp16SafeMax) ? (row_max / kFp16SafeMax) : 1.0f;
    const float inv_scale = 1.0f / row_scale;
    if (threadIdx.x == 0 && row_scales) {
        row_scales[row] = row_scale;
    }

    for (int64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        const float wv = __half2float(w[j]);
        const float scale_w = add_one ? (1.0f + wv) : wv;
        const float out_v = xr[j] * inv_rms * scale_w * inv_scale;
        yr[j] = __float2half(out_v);
    }
}

__global__ void rmsnorm_f32_to_f32_kernel(
    const float* __restrict__ x,
    const __half* __restrict__ w,
    float* __restrict__ y,
    int64_t cols,
    float eps,
    bool add_one) {
    __shared__ float smem[kReductionResult + 1];
    const int64_t row = blockIdx.x;
    const float* xr = x + row * cols;
    float* yr = y + row * cols;

    float sum_sq = 0.0f;
    for (int64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        const float v = xr[j];
        sum_sq += v * v;
    }
    const float total_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);

    for (int64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        const float wv = __half2float(w[j]);
        const float scale_w = add_one ? (1.0f + wv) : wv;
        yr[j] = xr[j] * inv_rms * scale_w;
    }
}

__device__ __forceinline__ float source_float(float v) { return v; }
__device__ __forceinline__ float source_float(uint16_t v) { return __uint_as_float(static_cast<uint32_t>(v) << 16); }

template<typename Source>
__global__ void to_f16_row_scaled_kernel(
    const Source* __restrict__ src,
    __half* __restrict__ dst,
    float* __restrict__ row_scales,
    int64_t cols) {
    __shared__ float smem[kReductionResult + 1];
    const int64_t row = blockIdx.x;
    const Source* sr = src + row * cols;
    __half* dr = dst + row * cols;

    float max_abs = 0.0f;
    for (int64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        max_abs = fmaxf(max_abs, fabsf(source_float(sr[j])));
    }
    const float row_max = block_reduce_max(max_abs, smem);
    const float row_scale = (row_max > kFp16SafeMax) ? (row_max / kFp16SafeMax) : 1.0f;
    const float inv_scale = 1.0f / row_scale;
    if (threadIdx.x == 0 && row_scales) {
        row_scales[row] = row_scale;
    }
    for (int64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        dr[j] = __float2half(source_float(sr[j]) * inv_scale);
    }
}

__global__ void swiglu_f32_to_f16_scaled_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ in_row_scales,
    __half* __restrict__ out,
    float* __restrict__ out_row_scales,
    int64_t cols) {
    __shared__ float smem[kReductionResult + 1];
    const int64_t row = blockIdx.x;
    const float in_scale = in_row_scales ? in_row_scales[row] : 1.0f;
    const float* gr = gate + row * cols;
    const float* ur = up + row * cols;
    __half* orow = out + row * cols;

    float max_abs = 0.0f;
    for (int64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        const float g = gr[j] * in_scale;
        const float u = ur[j] * in_scale;
        const float silu_g = g / (1.0f + expf(-g));
        const float val = silu_g * u;
        max_abs = fmaxf(max_abs, fabsf(val));
    }
    const float row_max = block_reduce_max(max_abs, smem);
    const float out_scale = (row_max > kFp16SafeMax) ? (row_max / kFp16SafeMax) : 1.0f;
    const float inv_scale = 1.0f / out_scale;
    if (threadIdx.x == 0 && out_row_scales) {
        out_row_scales[row] = out_scale;
    }

    for (int64_t j = threadIdx.x; j < cols; j += blockDim.x) {
        const float g = gr[j] * in_scale;
        const float u = ur[j] * in_scale;
        const float silu_g = g / (1.0f + expf(-g));
        orow[j] = __float2half((silu_g * u) * inv_scale);
    }
}

__global__ void residual_add_scaled_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ row_scales,
    int64_t rows,
    int64_t cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * cols;
    if (idx < total) {
        const int64_t row = idx / cols;
        const float s = row_scales ? row_scales[row] : 1.0f;
        x[idx] += delta[idx] * s;
    }
}

__global__ void rescale_rows_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ row_scales,
    int64_t rows,
    int64_t cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * cols;
    if (idx < total) {
        const int64_t row = idx / cols;
        const float s = row_scales[row];
        if (s != 1.0f) {
            x[idx] *= s;
        }
    }
}

// Grid: (num_q_heads + num_kv_heads, seq_len), Block: 256 (head_dim == 256)
__global__ void qwen35_qk_norm_partial_rope_kernel(
    const float* __restrict__ qg,
    const float* __restrict__ k_in,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ k_out,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    double rope_theta,
    float eps) {
    __shared__ float smem[kReductionResult + 1];
    __shared__ float vec[256];

    const int head_idx = blockIdx.x;
    const int64_t pos = blockIdx.y;
    const int d = threadIdx.x;

    const bool is_q = (head_idx < num_q_heads);
    const int h = is_q ? head_idx : (head_idx - num_q_heads);

    float val = 0.0f;
    const __half* norm_w = is_q ? q_norm_w : k_norm_w;

    if (is_q) {
        const int64_t qg_base = (pos * num_q_heads + h) * (head_dim * 2);
        val = qg[qg_base + d];
        const float g_val = qg[qg_base + head_dim + d];
        gate_out[(pos * num_q_heads + h) * head_dim + d] = g_val;
    } else {
        const int64_t k_base = (pos * num_kv_heads + h) * head_dim;
        val = k_in[k_base + d];
    }

    const float total_sq = block_reduce_sum(val * val, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    const float normed = val * inv_rms * (1.0f + __half2float(norm_w[d]));
    vec[d] = normed;
    __syncthreads();

    float rotated = normed;
    const int half_rot = rotary_dim >> 1;
    if (d < rotary_dim) {
        const int j = (d < half_rot) ? d : (d - half_rot);
        const double inv_freq = 1.0 / pow(rope_theta, static_cast<double>(2 * j) / static_cast<double>(rotary_dim));
        const double angle = static_cast<double>(pos) * inv_freq;
        const float c = static_cast<float>(cos(angle));
        const float s = static_cast<float>(sin(angle));
        if (d < half_rot) {
            rotated = vec[j] * c - vec[j + half_rot] * s;
        } else {
            rotated = vec[j + half_rot] * c + vec[j] * s;
        }
    }

    if (is_q) {
        q_out[(pos * num_q_heads + h) * head_dim + d] = rotated;
    } else {
        k_out[(pos * num_kv_heads + h) * head_dim + d] = rotated;
    }
}

// Grid: (num_q_heads, seq_len), Block: 256 (head_dim == 256)
__global__ void qwen35_causal_gqa_gated_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int64_t seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
    __shared__ float smem[kReductionResult + 1];
    const int q_head = blockIdx.x;
    const int64_t q_pos = blockIdx.y;
    const int d = threadIdx.x;

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / group_size;

    const float q_val = q[(q_pos * num_q_heads + q_head) * head_dim + d];
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    float m_prev = -1e38f;
    float l_prev = 0.0f;
    float acc = 0.0f;

    for (int64_t k_pos = 0; k_pos <= q_pos; ++k_pos) {
        const float k_val = k[(k_pos * num_kv_heads + kv_head) * head_dim + d];
        const float dot = block_reduce_sum(q_val * k_val, smem) * inv_sqrt_d;

        const float m_new = fmaxf(m_prev, dot);
        const float exp_prev = (k_pos == 0) ? 0.0f : expf(m_prev - m_new);
        const float exp_cur = expf(dot - m_new);
        const float l_new = l_prev * exp_prev + exp_cur;

        const float v_val = v[(k_pos * num_kv_heads + kv_head) * head_dim + d];
        acc = acc * exp_prev + exp_cur * v_val;

        m_prev = m_new;
        l_prev = l_new;
    }

    const float attn_out = acc / l_prev;
    const float g_val = gate[(q_pos * num_q_heads + q_head) * head_dim + d];
    const float sig_g = 1.0f / (1.0f + expf(-g_val));
    out[(q_pos * num_q_heads + q_head) * head_dim + d] = attn_out * sig_g;
}

} // namespace

Status rmsnorm_f32_to_f16_scaled(
    const float* x_f32,
    const void* w_f16,
    void* y_f16,
    float* row_scales,
    int64_t rows,
    int64_t cols,
    float eps,
    bool add_one,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    rmsnorm_f32_to_f16_scaled_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        x_f32, static_cast<const __half*>(w_f16), static_cast<__half*>(y_f16),
        row_scales, cols, eps, add_one);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status rmsnorm_f32_to_f32(
    const float* x_f32,
    const void* w_f16,
    float* y_f32,
    int64_t rows,
    int64_t cols,
    float eps,
    bool add_one,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    rmsnorm_f32_to_f32_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        x_f32, static_cast<const __half*>(w_f16), y_f32, cols, eps, add_one);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status f32_to_f16_row_scaled(
    const float* src_f32,
    void* dst_f16,
    float* row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    to_f16_row_scaled_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        src_f32, static_cast<__half*>(dst_f16), row_scales, cols);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status bf16_to_f16_row_scaled(
    const void* src, void* dst, float* row_scales, int64_t rows, int64_t cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    to_f16_row_scaled_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        static_cast<const uint16_t*>(src), static_cast<__half*>(dst), row_scales, cols);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status swiglu_f32_to_f16_scaled(
    const float* gate_f32,
    const float* up_f32,
    const float* in_row_scales,
    void* out_f16,
    float* out_row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    swiglu_f32_to_f16_scaled_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        gate_f32, up_f32, in_row_scales, static_cast<__half*>(out_f16), out_row_scales, cols);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status residual_add_scaled_f32(
    float* x_f32,
    const float* delta_f32,
    const float* row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    const int64_t total = rows * cols;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    residual_add_scaled_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        x_f32, delta_f32, row_scales, rows, cols);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status rescale_rows_f32(
    float* x_f32,
    const float* row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    if (!row_scales) return Status::Ok();
    const int64_t total = rows * cols;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    rescale_rows_f32_kernel<<<blocks, kThreads, 0, stream>>>(x_f32, row_scales, rows, cols);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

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
    cudaStream_t stream) {
    if (seq_len <= 0) return Status::Ok();
    if (head_dim != 256) {
        return Status::Error(ErrorCode::InvalidArgument, "qwen35_qk_norm_partial_rope_f32 requires head_dim == 256");
    }
    dim3 grid(static_cast<unsigned int>(num_q_heads + num_kv_heads), static_cast<unsigned int>(seq_len));
    qwen35_qk_norm_partial_rope_kernel<<<grid, 256, 0, stream>>>(
        qg_f32, k_in_f32, q_out_f32, gate_out_f32, k_out_f32,
        static_cast<const __half*>(q_norm_w_f16),
        static_cast<const __half*>(k_norm_w_f16),
        num_q_heads, num_kv_heads, head_dim, rotary_dim, static_cast<double>(rope_theta), eps);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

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
    cudaStream_t stream) {
    if (seq_len <= 0) return Status::Ok();
    if (head_dim != 256) {
        return Status::Error(ErrorCode::InvalidArgument, "qwen35_causal_gqa_gated_attn_f32 requires head_dim == 256");
    }
    dim3 grid(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(seq_len));
    qwen35_causal_gqa_gated_attn_kernel<<<grid, 256, 0, stream>>>(
        q_f32, k_f32, v_f32, gate_f32, out_f32,
        seq_len, num_q_heads, num_kv_heads, head_dim);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

} // namespace cuda_ops
} // namespace cmoss
