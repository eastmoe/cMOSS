#include "cmoss/ops/dit_ops.hpp"
#include "cmoss/ops/qwen35_ops.hpp"
#include "dit_math.cuh"

#include "cmoss/core/gpu_fp16.hpp"
#include "warp_shuffle.cuh"
#include <cmath>

namespace cmoss {
namespace cuda_ops {

namespace {

constexpr float kFp16SafeMax = 16384.0f;

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, warp_shuffle_down(val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* smem_red) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem_red[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 8) ? smem_red[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_max(val);
    if (threadIdx.x == 0) smem_red[0] = val;
    __syncthreads();
    return smem_red[0];
}

template<int Stride>
__device__ __forceinline__ float radix4_shuffle(float v) {
    const float a = warp_shuffle_xor(v, Stride);
    const float b = warp_shuffle_xor(v, 2 * Stride);
    const float c = warp_shuffle_xor(v, 3 * Stride);
    return 0.5f * ((v + a) + (b + c)) - c;
}

__device__ __forceinline__ void convrot256(float (&v)[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = radix4_shuffle<4>(radix4_shuffle<1>(v[i]));
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = warp_shuffle_xor(v[i], 16);
        const float b = warp_shuffle_xor(v[i + 1], 16);
        const float sum = 0.5f * ((v[i] + a) + (v[i + 1] + b));
        v[i] = sum - b;
        v[i + 1] = sum - a;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float sum = 0.5f * ((v[i] + v[i + 2]) + (v[i + 4] + v[i + 6]));
        const float a = sum - v[i + 6];
        const float b = sum - v[i + 4];
        const float c = sum - v[i + 2];
        v[i + 6] = sum - v[i];
        v[i + 4] = c;
        v[i + 2] = b;
        v[i] = a;
    }
}

__global__ void quantize_convrot_activation_kernel(
    const __half* x, __half* q, float* row_scales, int cols) {
    __shared__ float reduction[8];
    const size_t row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int groups = cols / 256;
    x += row * cols;
    q += row * cols;

    // A warp handles up to six 256-element groups (Qwen's largest input is 12288).
    float rotated[6][8];
    float max_abs = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 6; ++slot) {
        const int group = warp + slot * 8;
        if (group >= groups) break;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            rotated[slot][i] = __half2float(x[group * 256 + i * 32 + lane]);
        }
        convrot256(rotated[slot]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            max_abs = fmaxf(max_abs, fabsf(rotated[slot][i]));
        }
    }

    const float scale = fmaxf(block_reduce_max_256(max_abs, reduction) / 127.0f, 1e-30f);
    if (threadIdx.x == 0) row_scales[row] = scale;

    #pragma unroll
    for (int slot = 0; slot < 6; ++slot) {
        const int group = warp + slot * 8;
        if (group >= groups) break;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = nearbyintf(rotated[slot][i] / scale);
            q[group * 256 + i * 32 + lane] = __float2half(fminf(127.0f, fmaxf(-127.0f, v)));
        }
    }
}

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t bits) {
    const int exponent = (bits >> 3) & 15;
    const int mantissa = bits & 7;
    if (exponent == 15 && mantissa == 7) return __uint_as_float(0x7fc00000u);
    const float v = exponent == 0 ? mantissa * (1.0f / 512.0f)
        : __uint_as_float(static_cast<unsigned>((exponent + 120) << 23 | mantissa << 20));
    return (bits & 0x80) ? -v : v;
}

__global__ void unpack_w4a8_kernel(
    const uint8_t* packed, const uint8_t* group_scales, const float* codebook,
    __half* q, size_t packed_bytes) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= packed_bytes) return;
    const uint8_t codes = packed[i];
    const float scale = e4m3fn_to_f32(group_scales[i / 8]); // 16 weights per scale
    const float lo = nearbyintf(codebook[codes & 15] * scale);
    const float hi = nearbyintf(codebook[codes >> 4] * scale);
    q[2 * i] = __float2half(fminf(127.0f, fmaxf(-127.0f, lo)));
    q[2 * i + 1] = __float2half(fminf(127.0f, fmaxf(-127.0f, hi)));
}

__global__ void dequantize_convrot_embeddings_kernel(
    const int8_t* rows_i8, const float* scales, float* out, int64_t groups, int groups_per_row) {
    const int64_t group = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (group >= groups) return;
    const int64_t base = group * 256 + (threadIdx.x & 31);
    const float scale = scales[group / groups_per_row];
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = static_cast<float>(rows_i8[base + i * 32]);
    convrot256(v); // The regular normalized Hadamard transform is its own inverse.
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[base + i * 32] = v[i] * scale;
}

template<bool FuseSiTU>
__global__ void convrot_fwht256_to_f16_kernel(
    const float* __restrict__ x,
    __half* __restrict__ out,
    float* __restrict__ row_scales,
    int64_t cols) {
    extern __shared__ float smem[];
    __shared__ float smem_red[8];

    const int64_t row = blockIdx.x;
    const float* xr = x + row * cols * (FuseSiTU ? 2 : 1);
    __half* orow = out + row * cols;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_groups = static_cast<int>(cols >> 8);

    float local_max = 0.0f;
    for (int g = warp; g < n_groups; g += 8) {
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = g * 256 + 32 * i + lane;
            v[i] = FuseSiTU ? situ(xr[idx], xr[idx + cols]) : xr[idx];
        }
        convrot256(v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = g * 256 + 32 * i + lane;
            if constexpr (FuseSiTU) {
                // |SiTU| <= 100, even a fully aligned H256 sum is <= 1600.
                orow[idx] = __float2half_rn(v[i]);
            } else {
                smem[idx] = v[i];
                local_max = fmaxf(local_max, fabsf(v[i]));
            }
        }
    }

    if constexpr (!FuseSiTU) {
        const float row_max = block_reduce_max_256(local_max, smem_red);
        const float row_scale = fmaxf(row_max / kFp16SafeMax, 1.0f);
        const float inv_scale = 1.0f / row_scale;
        if (tid == 0 && row_scales) row_scales[row] = row_scale;

        for (int g = 0; g < n_groups; ++g) {
            orow[g * 256 + tid] = __float2half(smem[g * 256 + tid] * inv_scale);
        }
    }
}

__global__ void dit_situ_to_f16_kernel(const float* x, __half* out, int cols) {
    const int row = blockIdx.x;
    const float* src = x + static_cast<size_t>(row) * 2 * cols;
    __half* dst = out + static_cast<size_t>(row) * cols;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        dst[col] = __float2half_rn(situ(src[col], src[col + cols]));
    }
}

__global__ void dequant_i8_to_f16_raw_vec4_kernel(
    const char4* __restrict__ src,
    __half* __restrict__ dst,
    size_t n_vec4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_vec4) {
        const char4 v = src[i];
        const size_t base = i * 4;
        dst[base + 0] = __float2half(static_cast<float>(v.x));
        dst[base + 1] = __float2half(static_cast<float>(v.y));
        dst[base + 2] = __float2half(static_cast<float>(v.z));
        dst[base + 3] = __float2half(static_cast<float>(v.w));
    }
}

__global__ void dequant_i8_to_f16_raw_tail_kernel(
    const int8_t* __restrict__ src,
    __half* __restrict__ dst,
    size_t start,
    size_t n) {
    const size_t idx = start + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(static_cast<float>(src[idx]));
    }
}

__global__ void scale_rows_cols_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ row_scales,
    const float* __restrict__ col_scales,
    int64_t M,
    int64_t N) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = M * N;
    if (idx < total) {
        const int64_t m = idx / N;
        const int64_t n = idx % N;
        const float rs = row_scales ? row_scales[m] : 1.0f;
        const float cs = col_scales ? col_scales[n] : 1.0f;
        y[idx] *= (rs * cs);
    }
}

__global__ void dit_linear_epilogue(
    float* y, const float* row_scale, const float* col_scale, const void* bias, int n, int cols, DType dtype) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = i / cols;
    const int col = i % cols;
    const float scale = (row_scale ? row_scale[row] : 1.0f) * (col_scale ? col_scale[col] : 1.0f);
    y[i] = fmaf(y[i], scale, bias ? weight_as_f32(bias, dtype, col) : 0.0f);
}

} // namespace

Status qwen35_quantize_convrot_activation(
    const void* x_f16, void* q_f16, float* row_scales,
    int64_t rows, int64_t cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    if (cols % 256 != 0 || cols > 12288) {
        return Status::Error(ErrorCode::InvalidArgument, "Unsupported Qwen3.5 ConvRot activation width");
    }
    quantize_convrot_activation_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        static_cast<const __half*>(x_f16), static_cast<__half*>(q_f16), row_scales, static_cast<int>(cols));
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status qwen35_unpack_w4a8(
    const uint8_t* packed, const uint8_t* group_scales, const float* codebook,
    void* q_f16, size_t numel, cudaStream_t stream) {
    if (numel == 0) return Status::Ok();
    const size_t packed_bytes = numel / 2;
    unpack_w4a8_kernel<<<static_cast<unsigned>((packed_bytes + 255) / 256), 256, 0, stream>>>(
        packed, group_scales, codebook, static_cast<__half*>(q_f16), packed_bytes);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status qwen35_dequantize_convrot_embeddings(
    const int8_t* rows_i8, const float* scales, float* out_f32,
    int64_t rows, int64_t cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    if (cols % 256 != 0) return Status::Error(ErrorCode::InvalidArgument, "Unsupported embedding width for ConvRot");
    const int64_t groups = rows * (cols / 256);
    dequantize_convrot_embeddings_kernel<<<static_cast<unsigned>((groups + 7) / 8), 256, 0, stream>>>(
        rows_i8, scales, out_f32, groups, static_cast<int>(cols / 256));
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status dit_linear_epilogue_f32(
    float* y, const float* row_scale, const float* col_scale, const void* bias,
    int rows, int cols, cudaStream_t stream, DType bias_dtype) {
    const int n = rows * cols;
    if (n <= 0) return Status::Ok();
    dit_linear_epilogue<<<(n + 255) / 256, 256, 0, stream>>>(
        y, row_scale, col_scale, bias, n, cols, bias_dtype);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status convrot_fwht256_f32_to_f16_scaled(
    const float* x_f32,
    void* out_f16,
    float* row_scales,
    int64_t rows,
    int64_t cols,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    if (cols % 256 != 0 || cols > 8192) {
        return Status::Error(ErrorCode::InvalidArgument, "convrot_fwht256 requires cols % 256 == 0 and cols <= 8192");
    }
    const size_t smem_bytes = static_cast<size_t>(cols) * sizeof(float);
    convrot_fwht256_to_f16_kernel<false><<<static_cast<unsigned int>(rows), 256, smem_bytes, stream>>>(
        x_f32, static_cast<__half*>(out_f16), row_scales, cols);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status dit_situ_to_f16(
    const float* hidden_gate, void* out, int64_t rows, int64_t cols, bool convrot, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return Status::Ok();
    if (convrot) {
        if (cols % 256 != 0 || cols > 8192) {
            return Status::Error(ErrorCode::InvalidArgument, "ConvRot SiTU requires cols % 256 == 0 and cols <= 8192");
        }
        convrot_fwht256_to_f16_kernel<true><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            hidden_gate, static_cast<__half*>(out), nullptr, cols);
    } else {
        dit_situ_to_f16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            hidden_gate, static_cast<__half*>(out), static_cast<int>(cols));
    }
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

Status dequant_i8_to_f16_raw(
    const int8_t* w_i8,
    void* w_f16,
    size_t n,
    cudaStream_t stream) {
    if (n == 0) return Status::Ok();
    const size_t n_vec4 = n / 4;
    if (n_vec4 > 0) {
        constexpr int kThreads = 256;
        const int blocks = static_cast<int>((n_vec4 + kThreads - 1) / kThreads);
        dequant_i8_to_f16_raw_vec4_kernel<<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const char4*>(w_i8),
            static_cast<__half*>(w_f16),
            n_vec4);
        CMOSS_CHECK_CUDA(cudaGetLastError());
    }
    const size_t tail_start = n_vec4 * 4;
    if (tail_start < n) {
        dequant_i8_to_f16_raw_tail_kernel<<<1, 32, 0, stream>>>(
            w_i8, static_cast<__half*>(w_f16), tail_start, n);
        CMOSS_CHECK_CUDA(cudaGetLastError());
    }
    return Status::Ok();
}

Status scale_rows_cols_f32(
    float* y_f32,
    const float* row_scales,
    const float* col_scales,
    int64_t M,
    int64_t N,
    cudaStream_t stream) {
    const int64_t total = M * N;
    if (total <= 0) return Status::Ok();
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    scale_rows_cols_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        y_f32, row_scales, col_scales, M, N);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    return Status::Ok();
}

} // namespace cuda_ops
} // namespace cmoss
