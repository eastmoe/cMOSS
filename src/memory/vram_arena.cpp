#include "cmoss/memory/vram_arena.hpp"
#include "cmoss/core/types.hpp"

#include "cmoss/core/gpu_runtime.hpp"

#include <sstream>
#include <utility>

namespace cmoss {

VramArena::~VramArena() {
    release();
}

VramArena::VramArena(VramArena&& other) noexcept
    : base_(other.base_),
      capacity_(other.capacity_),
      persistent_top_(other.persistent_top_),
      scratch_bottom_(other.scratch_bottom_),
      peak_used_(other.peak_used_) {
    other.base_ = nullptr;
    other.capacity_ = 0;
    other.persistent_top_ = 0;
    other.scratch_bottom_ = 0;
    other.peak_used_ = 0;
}

VramArena& VramArena::operator=(VramArena&& other) noexcept {
    if (this != &other) {
        release();
        base_ = other.base_;
        capacity_ = other.capacity_;
        persistent_top_ = other.persistent_top_;
        scratch_bottom_ = other.scratch_bottom_;
        peak_used_ = other.peak_used_;
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.persistent_top_ = 0;
        other.scratch_bottom_ = 0;
        other.peak_used_ = 0;
    }
    return *this;
}

Status VramArena::query_vram_info(size_t& free_bytes, size_t& total_bytes) {
    CMOSS_CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    return Status::Ok();
}

Result<VramArena> VramArena::create(size_t capacity_bytes) {
    if (capacity_bytes == 0) {
        return Status::Error(ErrorCode::InvalidArgument, "VramArena capacity_bytes must be > 0");
    }
    void* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, capacity_bytes);
    if (err != cudaSuccess) {
        if (err == cudaErrorMemoryAllocation) (void)cudaGetLastError();
        std::ostringstream oss;
        oss << "cudaMalloc(" << capacity_bytes << ") failed: " << cudaGetErrorString(err);
        return Status::Error(
            err == cudaErrorMemoryAllocation ? ErrorCode::OutOfMemory : ErrorCode::CudaError,
            oss.str());
    }
    return VramArena(static_cast<uint8_t*>(ptr), capacity_bytes);
}

void VramArena::release() {
    if (base_) {
        (void)cudaFree(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    persistent_top_ = 0;
    scratch_bottom_ = 0;
    peak_used_ = 0;
}

Result<void*> VramArena::allocate_persistent(size_t bytes, size_t alignment) {
    if (!base_) {
        return Status::Error(ErrorCode::InternalError, "VramArena is not initialized");
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Alignment must be a power of 2");
    }
    const size_t aligned_offset = align_up(persistent_top_, alignment);
    if (aligned_offset > scratch_bottom_ || bytes > scratch_bottom_ - aligned_offset) {
        std::ostringstream oss;
        oss << "VramArena persistent OOM: requested " << bytes << " bytes (aligned_offset="
            << aligned_offset << ", scratch_bottom=" << scratch_bottom_ << ")";
        return Status::Error(ErrorCode::OutOfMemory, oss.str());
    }
    persistent_top_ = aligned_offset + bytes;
    update_peak();
    return static_cast<void*>(base_ + aligned_offset);
}

void VramArena::reset_persistent(size_t mark) {
    if (mark <= persistent_top_) {
        persistent_top_ = mark;
    }
}

Result<void*> VramArena::allocate_scratch(size_t bytes, size_t alignment) {
    if (!base_) {
        return Status::Error(ErrorCode::InternalError, "VramArena is not initialized");
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Alignment must be a power of 2");
    }
    if (bytes > scratch_bottom_) {
        std::ostringstream oss;
        oss << "VramArena scratch OOM: requested " << bytes << " bytes > scratch_bottom " << scratch_bottom_;
        return Status::Error(ErrorCode::OutOfMemory, oss.str());
    }
    const size_t raw_offset = scratch_bottom_ - bytes;
    const size_t aligned_offset = raw_offset & ~(alignment - 1);
    if (aligned_offset < persistent_top_) {
        std::ostringstream oss;
        oss << "VramArena scratch OOM: requested " << bytes << " bytes collides with persistent_top="
            << persistent_top_ << " (aligned_offset=" << aligned_offset << ", capacity=" << capacity_
            << ", scratch_used=" << scratch_used_bytes() << ", free=" << free_bytes() << ")";
        return Status::Error(ErrorCode::OutOfMemory, oss.str());
    }
    scratch_bottom_ = aligned_offset;
    update_peak();
    return static_cast<void*>(base_ + aligned_offset);
}

void VramArena::reset_scratch(size_t mark) {
    if (mark >= scratch_bottom_ && mark <= capacity_) {
        scratch_bottom_ = mark;
    }
}

void VramArena::reset_all() {
    persistent_top_ = 0;
    scratch_bottom_ = capacity_;
}

} // namespace cmoss
