#pragma once

#include "cmoss/core/status.hpp"

#include <cstddef>
#include <cstdint>

namespace cmoss {

class PinnedStagingPool {
public:
    PinnedStagingPool() = default;
    ~PinnedStagingPool();

    PinnedStagingPool(const PinnedStagingPool&) = delete;
    PinnedStagingPool& operator=(const PinnedStagingPool&) = delete;
    PinnedStagingPool(PinnedStagingPool&& other) noexcept;
    PinnedStagingPool& operator=(PinnedStagingPool&& other) noexcept;

    static Result<PinnedStagingPool> create(size_t capacity_bytes = 64ULL * 1024 * 1024);

    void release();
    Result<void*> acquire(size_t bytes, size_t alignment = 256);
    void reset();

    size_t capacity_bytes() const { return capacity_; }
    size_t used_bytes() const { return offset_; }

private:
    PinnedStagingPool(uint8_t* base, size_t capacity)
        : base_(base), capacity_(capacity), offset_(0) {}

    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
};

} // namespace cmoss
