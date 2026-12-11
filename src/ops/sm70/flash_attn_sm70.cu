#include "cmoss/ops/dit_ops.hpp"

#include <cuda_fp16.h>
#include <math_constants.h>

namespace cmoss::sm70 {
namespace {

constexpr int kHeadDim = 128;
constexpr int kWarpRows = 16;
constexpr int kWarps = 4;
constexpr int kKeys = 32;
constexpr int kStride = kHeadDim / 2 + 2;
constexpr unsigned kWarpMask = 0xffffffffu;

__device__ float safe_scale(const float* max_abs) {
    return fmaxf(*max_abs * (1.0f / 16384.0f), 1.0f);
}

__global__ void qkv_absmax(
    const float* q, const float* k, const float* v, float* maxima, int query_len, int kv_len, int heads) {
    const int which = blockIdx.z;
    const float* src = which == 0 ? q : (which == 1 ? k : v);
    const int seq = which == 0 ? query_len : kv_len;
    const int head = blockIdx.y;
    const int d = threadIdx.x;
    const int first = blockIdx.x * 32;
    if (first >= seq) return;
    float max_abs = 0.0f;
    for (int row = first; row < min(first + 32, seq); ++row) {
        max_abs = fmaxf(max_abs, fabsf(src[(row * heads + head) * kHeadDim + d]));
    }
    for (int shift = 16; shift > 0; shift /= 2) {
        max_abs = fmaxf(max_abs, __shfl_down_sync(kWarpMask, max_abs, shift));
    }
    if ((d & 31) == 0) {
        atomicMax(reinterpret_cast<unsigned*>(&maxima[blockIdx.z * heads + head]), __float_as_uint(max_abs));
    }
}

__global__ void pack_qkv_heads(
    const float* q, const float* k, const float* v,
    __half* packed, const float* maxima, int query_len, int kv_len, int heads) {
    const int head = blockIdx.y;
    const int which = blockIdx.z;
    const int seq = which == 0 ? query_len : kv_len;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= seq * kHeadDim) return;
    const float* src = which == 0 ? q : (which == 1 ? k : v);
    const int dst_head = which * heads + head;
    const int packed_row = which == 0 ? head * query_len
                                      : heads * query_len + ((which - 1) * heads + head) * kv_len;
    const float x = src[(i / kHeadDim * heads + head) * kHeadDim + i % kHeadDim];
    packed[packed_row * kHeadDim + i] = __float2half_rn(x / safe_scale(maxima + dst_head));
}

__device__ __forceinline__ void mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Four Quad Pairs form a 16 x 16 tile per warp. Q/K rows and FP32
// accumulator coordinates follow the SM70 m8n8k4 row.col fragment layout.
__global__ void flash_attn_mma884(
    const uint32_t* __restrict__ packed, const float* __restrict__ maxima,
    float* __restrict__ out, int query_len, int kv_len, int heads, int first_query_block) {
    __shared__ uint32_t q_tile[kWarps * kWarpRows][kStride];
    __shared__ uint32_t k_tile[kKeys][kStride];
    __shared__ __align__(4) __half v_tile[kHeadDim][kKeys + 4];
    __shared__ __align__(4) __half p_tile[kWarps][kWarpRows][kKeys + 4];

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int qp_row = ((lane >> 2) & 1) * 8;
    const int qp_col = ((lane >> 3) & 1) * 8;
    const int qp_lane = (lane & 3) + ((lane & 16) >> 2);
    const int acc_row = qp_row + (lane & 1) + ((lane & 16) >> 2);
    const int acc_col = qp_col + (lane & 2);
    const int query_base = (first_query_block + blockIdx.x) * (kWarps * kWarpRows);
    const int head = blockIdx.y;
    const int query_stride = query_len * (kHeadDim / 2);
    const int kv_stride = kv_len * (kHeadDim / 2);
    const uint32_t* q = packed + head * query_stride;
    const uint32_t* k = packed + heads * query_stride + head * kv_stride;
    const __half* v = reinterpret_cast<const __half*>(k + heads * kv_stride);
    const float score_scale = rsqrtf(float(kHeadDim)) * safe_scale(maxima + head) * safe_scale(maxima + heads + head);
    const float value_scale = safe_scale(maxima + 2 * heads + head);

    for (int i = tid; i < kWarps * kWarpRows * (kHeadDim / 2); i += kWarps * 32) {
        const int row = i / (kHeadDim / 2);
        q_tile[row][i % (kHeadDim / 2)] = query_base + row < query_len ? q[query_base * (kHeadDim / 2) + i] : 0;
    }
    __syncthreads();

    float accum[kHeadDim / 16][8]{};
    float row_max[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float row_sum[2]{};
    const uint32_t* q_row = q_tile[warp * kWarpRows + qp_row + qp_lane];
    for (int key_base = 0; key_base < kv_len; key_base += kKeys) {
        for (int i = tid; i < kKeys * (kHeadDim / 2); i += kWarps * 32) {
            const int row = i / (kHeadDim / 2);
            k_tile[row][i % (kHeadDim / 2)] = key_base + row < kv_len ? k[key_base * (kHeadDim / 2) + i] : 0;
        }
        for (int i = tid; i < kKeys * kHeadDim; i += kWarps * 32) {
            const int row = i / kHeadDim;
            v_tile[i % kHeadDim][row] = key_base + row < kv_len ? v[key_base * kHeadDim + i] : __float2half(0.0f);
        }
        __syncthreads();

        float score[kKeys / 16][8]{};
        #pragma unroll 4
        for (int d = 0; d < kHeadDim / 2; d += 2) {
            const uint32_t a0 = q_row[d];
            const uint32_t a1 = q_row[d + 1];
            #pragma unroll
            for (int block = 0; block < kKeys / 16; ++block) {
                const uint32_t* k_row = k_tile[block * 16 + qp_col + qp_lane];
                mma884(score[block], a0, a1, k_row[d], k_row[d + 1]);
            }
        }
        float max_this[2] = {-CUDART_INF_F, -CUDART_INF_F};
        #pragma unroll
        for (int block = 0; block < kKeys / 16; ++block) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int col = block * 16 + acc_col + (i & 4) + (i & 1);
                float& s = score[block][i];
                s = key_base + col < kv_len ? s * score_scale : -CUDART_INF_F;
                max_this[(i & 2) >> 1] = fmaxf(max_this[(i & 2) >> 1], s);
            }
        }
        float correction[2];
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            float m = max_this[row];
            m = fmaxf(m, __shfl_xor_sync(kWarpMask, m, 2));
            m = fmaxf(m, __shfl_xor_sync(kWarpMask, m, 8));
            m = fmaxf(m, row_max[row]);
            correction[row] = __expf(row_max[row] - m);
            row_max[row] = m;
        }
        float sum_this[2]{};
        #pragma unroll
        for (int block = 0; block < kKeys / 16; ++block) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = (i & 2) >> 1;
                const float p = __expf(score[block][i] - row_max[row]);
                sum_this[row] += p;
                p_tile[warp][acc_row + (i & 2)][block * 16 + acc_col + (i & 4) + (i & 1)] = __float2half_rn(p);
            }
        }
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            float s = sum_this[row];
            s += __shfl_xor_sync(kWarpMask, s, 2);
            s += __shfl_xor_sync(kWarpMask, s, 8);
            row_sum[row] = fmaf(row_sum[row], correction[row], s);
        }
        __syncwarp();
        const uint32_t* p = reinterpret_cast<const uint32_t*>(p_tile[warp][qp_row + qp_lane]);
        #pragma unroll
        for (int block = 0; block < kHeadDim / 16; ++block) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                accum[block][i] *= correction[(i & 2) >> 1];
            }
            const uint32_t* value = reinterpret_cast<const uint32_t*>(v_tile[block * 16 + qp_col + qp_lane]);
            #pragma unroll
            for (int d = 0; d < kKeys / 2; d += 2) {
                mma884(accum[block], p[d], p[d + 1], value[d], value[d + 1]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int block = 0; block < kHeadDim / 16; ++block) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = query_base + warp * kWarpRows + acc_row + (i & 2);
            const int col = block * 16 + acc_col + (i & 4) + (i & 1);
            if (row < query_len) {
                out[(row * heads + head) * kHeadDim + col] = accum[block][i] * (value_scale / row_sum[(i & 2) >> 1]);
            }
        }
    }
}

} // namespace

Status dit_flash_attn_mma884(
    const float* q, const float* k, const float* v, float* out,
    void* packed, float* maxima, int query_len, int kv_len, int heads, cudaStream_t stream) {
    if (query_len <= 0 || kv_len <= 0 || heads <= 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Flash attention expects positive query/key lengths and head count");
    }
    const int max_len = query_len > kv_len ? query_len : kv_len;
    CMOSS_CHECK_CUDA(cudaMemsetAsync(maxima, 0, 3ULL * heads * sizeof(float), stream));
    qkv_absmax<<<dim3((max_len + 31) / 32, heads, 3), kHeadDim, 0, stream>>>(
        q, k, v, maxima, query_len, kv_len, heads);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    pack_qkv_heads<<<dim3((max_len * kHeadDim + 255) / 256, heads, 3), 256, 0, stream>>>(
        q, k, v, static_cast<__half*>(packed), maxima, query_len, kv_len, heads);
    CMOSS_CHECK_CUDA(cudaGetLastError());
    constexpr int query_rows = kWarps * kWarpRows;
    constexpr uint64_t max_pairs_per_launch = 1ULL << 32;
    const int query_blocks = (query_len + query_rows - 1) / query_rows;
    // Bound a single WDDM kernel's work at 4K. Every dispatch still sees every key.
    const auto pairs_per_block = static_cast<uint64_t>(kv_len) * heads * query_rows;
    const int blocks_per_launch = static_cast<int>(max_pairs_per_launch / pairs_per_block);
    const int chunk = blocks_per_launch > 0 ? blocks_per_launch : 1;
    for (int first = 0; first < query_blocks; first += chunk) {
        const int count = query_blocks - first < chunk ? query_blocks - first : chunk;
        flash_attn_mma884<<<dim3(count, heads), 32 * kWarps, 0, stream>>>(
            static_cast<const uint32_t*>(packed), maxima, out, query_len, kv_len, heads, first);
        CMOSS_CHECK_CUDA(cudaGetLastError());
    }
    return Status::Ok();
}

} // namespace cmoss::sm70
