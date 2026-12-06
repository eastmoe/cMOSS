#pragma once

#include "cmoss/core/status.hpp"

#include <cstddef>
#include <cstdint>

namespace cmoss {

class VramArena {
public:
    VramArena() = default;
    ~VramArena();

    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;
    VramArena(VramArena&& other) noexcept;
    VramArena& operator=(VramArena&& other) noexcept;

    static Result<VramArena> create(size_t capacity_bytes);
    static Status query_vram_info(size_t& free_bytes, size_t& total_bytes);

    void release();

    // Persistent region grows upward from offset 0 (e.g., stage model weights).
    Result<void*> allocate_persistent(size_t bytes, size_t alignment = 256);
    size_t persistent_mark() const { return persistent_top_; }
    void reset_persistent(size_t mark);

    // Scratch region grows downward from capacity_ (e.g., step workspace / activations).
    Result<void*> allocate_scratch(size_t bytes, size_t alignment = 256);
    size_t scratch_mark() const { return scratch_bottom_; }
    void reset_scratch(size_t mark);

    void reset_all();

    struct ScopedScratch {
        explicit ScopedScratch(VramArena& arena)
            : arena_(arena), mark_(arena.scratch_mark()) {}
        ~ScopedScratch() { arena_.reset_scratch(mark_); }
        ScopedScratch(const ScopedScratch&) = delete;
        ScopedScratch& operator=(const ScopedScratch&) = delete;

    private:
        VramArena& arena_;
        size_t mark_;
    };

    bool is_valid() const { return base_ != nullptr; }
    size_t capacity_bytes() const { return capacity_; }
    size_t persistent_used_bytes() const { return persistent_top_; }
    size_t scratch_used_bytes() const { return capacity_ - scratch_bottom_; }
    size_t used_bytes() const { return persistent_top_ + (capacity_ - scratch_bottom_); }
    size_t free_bytes() const { return scratch_bottom_ - persistent_top_; }
    size_t peak_used_bytes() const { return peak_used_; }
    void reset_peak() { peak_used_ = used_bytes(); }

private:
    VramArena(uint8_t* base, size_t capacity)
        : base_(base), capacity_(capacity), persistent_top_(0), scratch_bottom_(capacity), peak_used_(0) {}

    void update_peak() {
        const size_t cur = used_bytes();
        if (cur > peak_used_) peak_used_ = cur;
    }

    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t persistent_top_ = 0;
    size_t scratch_bottom_ = 0;
    size_t peak_used_ = 0;
};

} // namespace cmoss
