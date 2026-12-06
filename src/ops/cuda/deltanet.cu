#include "cmoss/ops/qwen35_ops.hpp"

#include "cmoss/core/gpu_fp16.hpp"
#include "warp_shuffle.cuh"

namespace cmoss {
namespace cuda_ops {

namespace {

__global__ void deltanet_causal_conv1d_silu_kernel(
    const float* __restrict__ proj,
    const __half* __restrict__ conv_w,
    float* __restrict__ out,
    int64_t seq_len,
    int conv_dim,
    int kernel_size) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = seq_len * conv_dim;
    if (idx >= total) return;

    const int64_t t = idx / conv_dim;
    const int c = static_cast<int>(idx % conv_dim);
    const __half* wc = conv_w + static_cast<int64_t>(c) * kernel_size;

    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        const int64_t src_t = t - (kernel_size - 1) + k;
        if (src_t >= 0) {
            acc += proj[src_t * conv_dim + c] * __half2float(wc[k]);
        }
    }
    out[idx] = acc / (1.0f + expf(-acc));
}

__global__ void deltanet_prep_gates_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const __half* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int64_t seq_len,
    int num_v_heads) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = seq_len * num_v_heads;
    if (idx >= total) return;

    const int h = static_cast<int>(idx % num_v_heads);
    const float av = a[idx];
    const float bv = b[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-bv));

    const float u = av + __half2float(dt_bias[h]);
    const float sp = (u > 20.0f) ? u : log1pf(expf(u));
    g_out[idx] = -expf(a_log[h]) * sp;
}

// Grid: (4, num_v_heads), Block: (32, 4) -> 128 threads
// Each block owns one value head and a 32-col tile of value_dim (head_dim == 128).
// Each thread holds 32 rows of S_reg[d_k, v_col] in FP32 registers.
__global__ void deltanet_recurrent_kernel(
    const float* __restrict__ mixed_qkv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int64_t seq_len,
    int num_k_heads,
    int num_v_heads,
    int head_dim) {
    __shared__ float q_smem[128];
    __shared__ float k_smem[128];
    __shared__ float v_smem[32];
    __shared__ float red[4][32];
    __shared__ float norm_red[4];
    __shared__ float q_inv_norm;

    const int v_tile = blockIdx.x;
    const int v_head = blockIdx.y;
    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..3
    const int tid = ty * 32 + tx; // 0..127

    const int rep = num_v_heads / num_k_heads;
    const int k_head = v_head / rep;
    const int key_dim = num_k_heads * head_dim;
    const int conv_dim = key_dim * 2 + num_v_heads * head_dim;
    const int v0 = v_tile * 32;
    const float q_scale = rsqrtf(static_cast<float>(head_dim));

    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = 0.0f;
    }

    for (int64_t t = 0; t < seq_len; ++t) {
        const float* row_qkv = mixed_qkv + t * conv_dim;
        const float q_raw = row_qkv[k_head * head_dim + tid];
        const float k_raw = row_qkv[key_dim + k_head * head_dim + tid];

        // L2-normalize Q across 128 dims
        float q_sq = q_raw * q_raw;
        for (int off = 16; off > 0; off >>= 1) q_sq += warp_shuffle_down(q_sq, off);
        if (tx == 0) norm_red[ty] = q_sq;
        __syncthreads();
        if (tid == 0) {
            const float tot = norm_red[0] + norm_red[1] + norm_red[2] + norm_red[3];
            q_inv_norm = rsqrtf(fmaxf(tot, 1e-12f)) * q_scale;
        }
        __syncthreads();
        q_smem[tid] = q_raw * q_inv_norm;

        // L2-normalize K across 128 dims
        float k_sq = k_raw * k_raw;
        for (int off = 16; off > 0; off >>= 1) k_sq += warp_shuffle_down(k_sq, off);
        if (tx == 0) norm_red[ty] = k_sq;
        __syncthreads();
        if (tid == 0) {
            const float tot = norm_red[0] + norm_red[1] + norm_red[2] + norm_red[3];
            norm_red[0] = rsqrtf(fmaxf(tot, 1e-12f));
        }
        __syncthreads();
        k_smem[tid] = k_raw * norm_red[0];

        if (ty == 0) {
            v_smem[tx] = row_qkv[key_dim * 2 + v_head * head_dim + v0 + tx];
        }
        __syncthreads();

        const float decay = expf(g[t * num_v_heads + v_head]);
        const float b_val = beta[t * num_v_heads + v_head];

        // S *= decay, and compute partial kv_mem = sum_{d} k[d] * S[d, v]
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int d = ty + r * 4;
            const float s_decayed = s_reg[r] * decay;
            s_reg[r] = s_decayed;
            kv_part += k_smem[d] * s_decayed;
        }
        red[ty][tx] = kv_part;
        __syncthreads();

        if (ty == 0) {
            const float kv_mem = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
            v_smem[tx] = (v_smem[tx] - kv_mem) * b_val;
        }
        __syncthreads();

        const float delta = v_smem[tx];
        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const int d = ty + r * 4;
            const float s_new = s_reg[r] + k_smem[d] * delta;
            s_reg[r] = s_new;
            out_part += q_smem[d] * s_new;
        }
        red[ty][tx] = out_part;
        __syncthreads();

        if (ty == 0) {
            const float ot = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
            out[(t * num_v_heads + v_head) * head_dim + v0 + tx] = ot;
        }
        __syncthreads();
    }
}

// Grid: (num_v_heads, seq_len), Block: 128 (head_dim == 128)
__global__ void deltanet_rmsnorm_gated_kernel(
    const float* __restrict__ core_out,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int num_v_heads,
    int head_dim,
    float eps) {
    __shared__ float smem[4];
    const int h = blockIdx.x;
    const int64_t t = blockIdx.y;
    const int d = threadIdx.x;

    const int64_t idx = (t * num_v_heads + h) * head_dim + d;
    const float x_val = core_out[idx];

    float sq = x_val * x_val;
    for (int off = 16; off > 0; off >>= 1) sq += warp_shuffle_down(sq, off);
    const int lane = d & 31;
    const int wid = d >> 5;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (d == 0) {
        smem[0] = smem[0] + smem[1] + smem[2] + smem[3];
    }
    __syncthreads();

    const float inv_rms = rsqrtf(smem[0] / static_cast<float>(head_dim) + eps);
    const float normed = x_val * inv_rms * norm_w[d];
    const float zv = z[idx];
    const float silu_z = zv / (1.0f + expf(-zv));
    out[idx] = normed * silu_z;
}

} // namespace

Status deltanet_causal_conv1d_silu_f32(
    const float* proj_f32,
    const void* conv_w_f16,
    float* out_f32,
    int64_t seq_len,
    int conv_dim,
    int kernel_size,
    cudaStream_t stream) {
    const int64_t total = seq_len * conv_dim;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    deltanet_causal_conv1d_silu_kernel<<<blocks, kThreads, 0, stream>>>(
        proj_f32, static_cast<const __half*>(conv_w_f16), out_f32, seq_len, conv_dim, kernel_size);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status deltanet_prep_gates_f32(
    const float* a_f32,
    const float* b_f32,
    const float* a_log_f32,
    const void* dt_bias_f16,
    float* g_out_f32,
    float* beta_out_f32,
    int64_t seq_len,
    int num_v_heads,
    cudaStream_t stream) {
    const int64_t total = seq_len * num_v_heads;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    deltanet_prep_gates_kernel<<<blocks, kThreads, 0, stream>>>(
        a_f32, b_f32, a_log_f32, static_cast<const __half*>(dt_bias_f16),
        g_out_f32, beta_out_f32, seq_len, num_v_heads);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status deltanet_recurrent_f32(
    const float* mixed_qkv_f32,
    const float* g_f32,
    const float* beta_f32,
    float* out_f32,
    int64_t seq_len,
    int num_k_heads,
    int num_v_heads,
    int head_dim,
    cudaStream_t stream) {
    if (seq_len <= 0) return Status::Ok();
    if (head_dim != 128) {
        return Status::Error(ErrorCode::InvalidArgument, "deltanet_recurrent_f32 requires head_dim == 128");
    }
    dim3 grid(4, static_cast<unsigned int>(num_v_heads));
    dim3 block(32, 4);
    deltanet_recurrent_kernel<<<grid, block, 0, stream>>>(
        mixed_qkv_f32, g_f32, beta_f32, out_f32,
        seq_len, num_k_heads, num_v_heads, head_dim);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status deltanet_rmsnorm_gated_f32(
    const float* core_out_f32,
    const float* z_f32,
    const float* norm_w_f32,
    float* out_f32,
    int64_t seq_len,
    int num_v_heads,
    int head_dim,
    float eps,
    cudaStream_t stream) {
    if (seq_len <= 0) return Status::Ok();
    if (head_dim != 128) {
        return Status::Error(ErrorCode::InvalidArgument, "deltanet_rmsnorm_gated_f32 requires head_dim == 128");
    }
    dim3 grid(static_cast<unsigned int>(num_v_heads), static_cast<unsigned int>(seq_len));
    deltanet_rmsnorm_gated_kernel<<<grid, 128, 0, stream>>>(
        core_out_f32, z_f32, norm_w_f32, out_f32, num_v_heads, head_dim, eps);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

} // namespace cuda_ops
} // namespace cmoss
