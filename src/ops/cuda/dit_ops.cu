#include "cmoss/ops/dit_ops.hpp"
#include "dit_math.cuh"

#include "cmoss/core/gpu_fp16.hpp"
#include "warp_shuffle.cuh"
#include <cmath>

namespace cmoss {
namespace cuda_ops {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += warp_shuffle_down(val, offset);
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
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

__global__ void add_bias_f32_kernel(
    float* __restrict__ y,
    const __half* __restrict__ bias,
    int64_t rows,
    int64_t cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * cols;
    if (idx < total) {
        y[idx] += __half2float(bias[idx % cols]);
    }
}

__global__ void silu_inplace_f32_kernel(float* __restrict__ x, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float v = x[idx];
        x[idx] = v / (1.0f + expf(-v));
    }
}

__global__ void modulated_rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const void* __restrict__ w,
    const float* __restrict__ shift,
    const float* __restrict__ scale,
    float* __restrict__ y,
    int64_t cols,
    float eps,
    DType dtype) {
    __shared__ float smem[32];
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
        const float normed = xr[j] * inv_rms * weight_as_f32(w, dtype, static_cast<int>(j));
        const float sc = scale ? (1.0f + scale[j]) : 1.0f;
        const float sh = shift ? shift[j] : 0.0f;
        yr[j] = normed * sc + sh;
    }
}

__global__ void gated_residual_add_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ gate,
    const float* __restrict__ row_scales,
    int64_t rows,
    int64_t cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * cols;
    if (idx < total) {
        const int64_t row = idx / cols;
        const int64_t col = idx % cols;
        const float rs = row_scales ? row_scales[row] : 1.0f;
        x[idx] += (y[idx] * rs) * gate[col];
    }
}

__global__ void tea_cache_l1_f32_kernel(
    const float* __restrict__ current,
    float* __restrict__ previous,
    float* __restrict__ partials,
    size_t n) {
    __shared__ float diff_smem[32];
    __shared__ float mag_smem[32];
    float diff = 0.0f;
    float mag = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float old = previous[i];
        const float value = current[i];
        diff += fabsf(value - old);
        mag += fabsf(old);
        previous[i] = value;
    }
    const float total_diff = block_reduce_sum(diff, diff_smem);
    const float total_mag = block_reduce_sum(mag, mag_smem);
    if (threadIdx.x == 0) {
        partials[2 * blockIdx.x] = total_diff;
        partials[2 * blockIdx.x + 1] = total_mag;
    }
}

__global__ void tea_cache_residual_f32_kernel(
    float* __restrict__ input, const float* __restrict__ output, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) input[i] = output[i] - input[i];
}

__global__ void dit_situ_f32_kernel(
    const float* __restrict__ hidden,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int64_t rows,
    int64_t ffn_dim,
    bool interleaved_up_gate) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * ffn_dim;
    if (idx < total) {
        float h_val = 0.0f;
        float g_val = 0.0f;
        if (interleaved_up_gate) {
            const int64_t row = idx / ffn_dim;
            const int64_t col = idx % ffn_dim;
            h_val = hidden[row * (2 * ffn_dim) + col];
            g_val = hidden[row * (2 * ffn_dim) + ffn_dim + col];
        } else {
            h_val = hidden[idx];
            g_val = gate[idx];
        }
        out[idx] = situ(h_val, g_val);
    }
}

// Grid: (seq_len, num_heads * 2), Block: 128 (head_dim == 128)
// First num_heads blocks on Y process Q; next num_heads blocks process K (and copy V if fused).
__device__ __forceinline__ float2 rope_coefficients(const float* positions, int pair, double theta) {
    const int axis = pair >> 4;
    const int j = pair & 15;
    const double omega = 1.0 / pow(theta, static_cast<double>(j) / 16.0);
    const double angle = static_cast<double>(positions[axis]) * omega;
    return make_float2(static_cast<float>(cos(angle)), static_cast<float>(sin(angle)));
}

__global__ void dit_build_rope_4d_kernel(const float* positions, float2* rope, double theta) {
    const int64_t row = blockIdx.x;
    rope[row * 64 + threadIdx.x] = rope_coefficients(positions + row * 4, threadIdx.x, theta);
}

template<bool Cached>
__global__ void dit_qk_norm_rope_4d_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ q_sep,
    const float* __restrict__ k_sep,
    const float* __restrict__ v_sep,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const void* __restrict__ q_norm_w,
    const void* __restrict__ k_norm_w,
    const float* __restrict__ pos_ids_4d,
    const float2* __restrict__ rope,
    int num_heads,
    int head_dim,
    double rope_theta,
    float eps,
    DType q_norm_dtype,
    DType k_norm_dtype) {
    __shared__ float smem[32];
    __shared__ float vec[128];

    const int64_t pos = blockIdx.x;
    const int blk_h = blockIdx.y;
    const int d = threadIdx.x;
    const int dim = num_heads * head_dim;

    const bool is_q = (blk_h < num_heads);
    const int h = is_q ? blk_h : (blk_h - num_heads);

    float val = 0.0f;
    if (q_sep == nullptr) {
        const int64_t base = pos * (3 * dim) + h * head_dim + d;
        val = qkv[base + (is_q ? 0 : dim)];
        if (is_q) {
            v_out[pos * dim + h * head_dim + d] = qkv[base + 2 * dim];
        }
    } else {
        const int64_t idx = pos * dim + h * head_dim + d;
        val = is_q ? q_sep[idx] : k_sep[idx];
        if (is_q) {
            v_out[idx] = v_sep[idx];
        }
    }

    const float total_sq = block_reduce_sum(val * val, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    const void* nw = is_q ? q_norm_w : k_norm_w;
    vec[d] = val * inv_rms * weight_as_f32(nw, is_q ? q_norm_dtype : k_norm_dtype, d);
    __syncthreads();

    // Global 4D Split-Half RoPE: k in [0..63] pairs with k + 64
    const int half = head_dim >> 1; // 64
    const int k = (d < half) ? d : (d - half);
    const float2 cs = Cached ? rope[pos * 64 + k] : rope_coefficients(pos_ids_4d + pos * 4, k, rope_theta);
    const float c = cs.x;
    const float s = cs.y;

    const float x0 = vec[k];
    const float x1 = vec[k + half];
    const float rotated = (d < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);

    const int64_t out_idx = pos * dim + h * head_dim + d;
    if (is_q) {
        q_out[out_idx] = rotated;
    } else {
        k_out[out_idx] = rotated;
    }
}

// Warp-tiled bidirectional FlashAttention for head_dim == 128.
// 4 warps per block (128 threads total). Each warp processes 1 query row.
// Shared memory holds K/V tile of Bc=32 rows in __half: 2 * 32 * 128 * 2 = 16 KiB.
__global__ void dit_bidirectional_flash_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int64_t seq_q,
    int64_t seq_kv,
    int num_heads,
    int head_dim) {
    constexpr int kWarpsPerBlock = 4;
    constexpr int kTileBc = 32;

    __shared__ __half k_smem[kTileBc][128];
    __shared__ __half v_smem[kTileBc][128];

    const int head = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t q_row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;

    const int dim = num_heads * head_dim;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const bool valid_q = (q_row < seq_q);

    // Each lane holds 4 dimensions of q_row: lane, lane+32, lane+64, lane+96
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_q) {
        const int64_t q_base = q_row * dim + head * head_dim;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            q_reg[u] = q[q_base + lane + u * 32] * inv_sqrt_d;
        }
    }

    float m_i = -1e38f;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int64_t k_start = 0; k_start < seq_kv; k_start += kTileBc) {
        // Cooperatively load K and V tile [kTileBc, 128] with 128 threads
        for (int r = 0; r < kTileBc; ++r) {
            const int64_t k_row = k_start + r;
            if (k_row < seq_kv) {
                const int64_t kv_base = k_row * dim + head * head_dim;
                k_smem[r][threadIdx.x] = __float2half(k[kv_base + threadIdx.x]);
                v_smem[r][threadIdx.x] = __float2half(v[kv_base + threadIdx.x]);
            }
        }
        __syncthreads();

        if (valid_q) {
            const int valid_bc = static_cast<int>(min(static_cast<int64_t>(kTileBc), seq_kv - k_start));
            for (int r = 0; r < valid_bc; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    dot += q_reg[u] * __half2float(k_smem[r][lane + u * 32]);
                }
                dot = warp_reduce_sum(dot);
                dot = warp_shuffle(dot, 0);

                const float m_new = fmaxf(m_i, dot);
                const float exp_prev = (k_start == 0 && r == 0) ? 0.0f : expf(m_i - m_new);
                const float exp_cur = expf(dot - m_new);
                l_i = l_i * exp_prev + exp_cur;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    acc[u] = acc[u] * exp_prev + exp_cur * __half2float(v_smem[r][lane + u * 32]);
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = 1.0f / l_i;
        const int64_t out_base = q_row * dim + head * head_dim;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            out[out_base + lane + u * 32] = acc[u] * inv_l;
        }
    }
}

__global__ void nchw_to_nhwc_f32_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t C, int64_t HW) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = C * HW;
    if (idx < total) {
        const int64_t c = idx / HW;
        const int64_t p = idx % HW;
        dst[p * C + c] = src[idx];
    }
}

__global__ void nhwc_to_nchw_f32_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t C, int64_t HW) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = C * HW;
    if (idx < total) {
        const int64_t p = idx / C;
        const int64_t c = idx % C;
        dst[c * HW + p] = src[idx];
    }
}

__global__ void add_scaled_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, float alpha, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] += alpha * src[idx];
    }
}

__global__ void add_scaled_strided_cols_f32_kernel(
    float* __restrict__ dst,
    int64_t dst_stride,
    int64_t dst_col_offset,
    const float* __restrict__ src,
    int64_t rows,
    int64_t cols,
    float alpha) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * cols;
    if (idx < total) {
        const int64_t r = idx / cols;
        const int64_t c = idx % cols;
        dst[r * dst_stride + dst_col_offset + c] += alpha * src[idx];
    }
}

__global__ void merge_lora_to_f16_weight_kernel(
    __half* __restrict__ base_w,
    int64_t base_row_offset,
    const float* __restrict__ delta,
    float scale,
    int64_t rows,
    int64_t cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * cols;
    if (idx < total) {
        const int64_t r = idx / cols;
        const int64_t c = idx % cols;
        const int64_t dst_idx = (base_row_offset + r) * cols + c;
        const float w = __half2float(base_w[dst_idx]) + scale * delta[idx];
        base_w[dst_idx] = __float2half(w);
    }
}

} // namespace

Status add_bias_f32(float* y_f32, const void* bias_f16, int64_t rows, int64_t cols, cudaStream_t stream) {
    const int64_t total = rows * cols;
    if (total <= 0 || !bias_f16) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    add_bias_f32_kernel<<<blocks, kThreads, 0, stream>>>(y_f32, static_cast<const __half*>(bias_f16), rows, cols);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status silu_inplace_f32(float* x_f32, size_t n, cudaStream_t stream) {
    if (n == 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    silu_inplace_f32_kernel<<<blocks, kThreads, 0, stream>>>(x_f32, n);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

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
    DType weight_dtype) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    modulated_rmsnorm_f32_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        x_f32, w_f16, shift_f32, scale_f32, y_f32, cols, eps, weight_dtype);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status dit_tea_cache_l1_f32(
    const float* current, float* previous, float* partials, size_t n, cudaStream_t stream) {
    tea_cache_l1_f32_kernel<<<kTeaCacheL1Blocks, 256, 0, stream>>>(current, previous, partials, n);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status dit_tea_cache_residual_f32(
    float* input, const float* output, size_t n, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const auto blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
    tea_cache_residual_f32_kernel<<<blocks, kThreads, 0, stream>>>(input, output, n);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status gated_residual_add_f32(
    float* x_f32,
    const float* y_f32,
    const float* gate_f32,
    const float* row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    const int64_t total = rows * cols;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    gated_residual_add_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        x_f32, y_f32, gate_f32, row_scales, rows, cols);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status dit_situ_f32(
    const float* hidden_f32,
    const float* gate_f32,
    float* out_f32,
    int64_t rows,
    int64_t ffn_dim,
    bool interleaved_up_gate,
    cudaStream_t stream) {
    const int64_t total = rows * ffn_dim;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    dit_situ_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        hidden_f32, gate_f32, out_f32, rows, ffn_dim, interleaved_up_gate);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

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
    const float* rope_f32,
    DType q_norm_dtype,
    DType k_norm_dtype) {
    if (seq_len <= 0) return Status::Ok();
    if (head_dim != 128) {
        return Status::Error(ErrorCode::InvalidArgument, "dit_qk_norm_rope_4d_f32 requires head_dim == 128");
    }
    dim3 grid(static_cast<unsigned int>(seq_len), static_cast<unsigned int>(num_heads * 2));
    if (rope_f32) {
        dit_qk_norm_rope_4d_kernel<true><<<grid, 128, 0, stream>>>(
            qkv_f32, q_sep_f32, k_sep_f32, v_sep_f32, q_out_f32, k_out_f32, v_out_f32, q_norm_w_f16, k_norm_w_f16,
            pos_ids_4d, reinterpret_cast<const float2*>(rope_f32), num_heads, head_dim, rope_theta, eps,
            q_norm_dtype, k_norm_dtype);
    } else {
        dit_qk_norm_rope_4d_kernel<false><<<grid, 128, 0, stream>>>(
            qkv_f32, q_sep_f32, k_sep_f32, v_sep_f32, q_out_f32, k_out_f32, v_out_f32, q_norm_w_f16, k_norm_w_f16,
            pos_ids_4d, nullptr, num_heads, head_dim, rope_theta, eps, q_norm_dtype, k_norm_dtype);
    }
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status dit_build_rope_4d_f32(const float* pos_ids, float* rope, int64_t seq_len, float theta, cudaStream_t stream) {
    if (seq_len <= 0) return Status::Ok();
    dit_build_rope_4d_kernel<<<static_cast<unsigned>(seq_len), 64, 0, stream>>>(
        pos_ids, reinterpret_cast<float2*>(rope), theta);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status dit_bidirectional_flash_attn_f32(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    float* out_f32,
    int64_t seq_q,
    int64_t seq_kv,
    int num_heads,
    int head_dim,
    cudaStream_t stream) {
    if (seq_q <= 0 || seq_kv <= 0) return Status::Ok();
    if (head_dim != 128) {
        return Status::Error(ErrorCode::InvalidArgument, "dit_bidirectional_flash_attn_f32 requires head_dim == 128");
    }
    constexpr int kWarpsPerBlock = 4;
    dim3 grid(static_cast<unsigned int>((seq_q + kWarpsPerBlock - 1) / kWarpsPerBlock), static_cast<unsigned int>(num_heads));
    dit_bidirectional_flash_attn_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        q_f32, k_f32, v_f32, out_f32, seq_q, seq_kv, num_heads, head_dim);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status nchw_to_nhwc_f32(const float* src, float* dst, int64_t C, int64_t H, int64_t W, cudaStream_t stream) {
    const int64_t HW = H * W;
    const int64_t total = C * HW;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    nchw_to_nhwc_f32_kernel<<<blocks, kThreads, 0, stream>>>(src, dst, C, HW);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status nhwc_to_nchw_f32(const float* src, float* dst, int64_t C, int64_t H, int64_t W, cudaStream_t stream) {
    const int64_t HW = H * W;
    const int64_t total = C * HW;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    nhwc_to_nchw_f32_kernel<<<blocks, kThreads, 0, stream>>>(src, dst, C, HW);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status add_scaled_f32(float* dst, const float* src, float alpha, size_t n, cudaStream_t stream) {
    if (n == 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    add_scaled_f32_kernel<<<blocks, kThreads, 0, stream>>>(dst, src, alpha, n);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status add_scaled_strided_cols_f32(
    float* dst,
    int64_t dst_stride,
    int64_t dst_col_offset,
    const float* src,
    int64_t rows,
    int64_t cols,
    float alpha,
    cudaStream_t stream) {
    const int64_t total = rows * cols;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    add_scaled_strided_cols_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        dst, dst_stride, dst_col_offset, src, rows, cols, alpha);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status merge_lora_to_f16_weight(
    void* base_w_f16,
    int64_t base_row_offset,
    const float* delta_f32,
    float scale,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    const int64_t total = rows * cols;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    merge_lora_to_f16_weight_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__half*>(base_w_f16), base_row_offset, delta_f32, scale, rows, cols);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

} // namespace cuda_ops
} // namespace cmoss
