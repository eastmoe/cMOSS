#pragma once

// Shared kernels divide blocks into logical 32-lane warps, including on wave64 GPUs.
template <typename T>
__device__ __forceinline__ T warp_shuffle_down(T value, int offset) {
#ifdef CMOSS_USE_ROCM
    return __shfl_down(value, offset, 32);
#else
    return __shfl_down_sync(0xFFFFFFFFu, value, offset, 32);
#endif
}

template <typename T>
__device__ __forceinline__ T warp_shuffle_xor(T value, int mask) {
#ifdef CMOSS_USE_ROCM
    return __shfl_xor(value, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, value, mask, 32);
#endif
}

template <typename T>
__device__ __forceinline__ T warp_shuffle(T value, int lane) {
#ifdef CMOSS_USE_ROCM
    return __shfl(value, lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, value, lane, 32);
#endif
}
