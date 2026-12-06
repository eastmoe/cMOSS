#pragma once

#include <chrono>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define CMOSS_HAS_NVTX 1
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace cmoss {

class ScopedTimer {
public:
    ScopedTimer() : start_(std::chrono::steady_clock::now()) {}

    double elapsed_ms() const {
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }

    void reset() {
        start_ = std::chrono::steady_clock::now();
    }

private:
    std::chrono::steady_clock::time_point start_;
};

class ScopedNvtxRange {
public:
    explicit ScopedNvtxRange(const char* name) {
#ifdef CMOSS_HAS_NVTX
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }

    ~ScopedNvtxRange() {
#ifdef CMOSS_HAS_NVTX
        nvtxRangePop();
#endif
    }

    ScopedNvtxRange(const ScopedNvtxRange&) = delete;
    ScopedNvtxRange& operator=(const ScopedNvtxRange&) = delete;
};

} // namespace cmoss
