#include "cmoss/memory/pinned_pool.hpp"
#include "cmoss/core/types.hpp"

#include "cmoss/core/gpu_runtime.hpp"

#include <sstream>

namespace cmoss {

PinnedStagingPool::~PinnedStagingPool() {
    release();
}

PinnedStagingPool::PinnedStagingPool(PinnedStagingPool&& other) noexcept
    : base_(other.base_), capacity_(other.capacity_), offset_(other.offset_) {
    other.base_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
}

PinnedStagingPool& PinnedStagingPool::operator=(PinnedStagingPool&& other) noexcept {
    if (this != &other) {
        release();
        base_ = other.base_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
    }
    return *this;
}

Result<PinnedStagingPool> PinnedStagingPool::create(size_t capacity_bytes) {
    if (capacity_bytes == 0) {
        return Status::Error(ErrorCode::InvalidArgument, "PinnedStagingPool capacity_bytes must be > 0");
    }
    void* ptr = nullptr;
    const cudaError_t err = cudaHostAlloc(&ptr, capacity_bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "cudaHostAlloc(" << capacity_bytes << ") failed: " << cudaGetErrorString(err);
        return Status::Error(ErrorCode::CudaError, oss.str());
    }
    return PinnedStagingPool(static_cast<uint8_t*>(ptr), capacity_bytes);
}

void PinnedStagingPool::release() {
    if (base_) {
        (void)cudaFreeHost(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    offset_ = 0;
}

Result<void*> PinnedStagingPool::acquire(size_t bytes, size_t alignment) {
    if (!base_) {
        return Status::Error(ErrorCode::InternalError, "PinnedStagingPool is not initialized");
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Alignment must be a power of 2");
    }
    const size_t aligned = align_up(offset_, alignment);
    if (aligned > capacity_ || bytes > capacity_ - aligned) {
        return Status::Error(ErrorCode::OutOfMemory, "PinnedStagingPool capacity exceeded");
    }
    offset_ = aligned + bytes;
    return static_cast<void*>(base_ + aligned);
}

void PinnedStagingPool::reset() {
    offset_ = 0;
}

} // namespace cmoss
