#pragma once

#include "cmoss/core/status.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <string>

namespace cmoss {

enum class ArchBackend {
    SM70_VOLTA = 0,
    GENERIC_CUDA
};

inline const char* arch_backend_name(ArchBackend backend) {
    switch (backend) {
        case ArchBackend::SM70_VOLTA: return "SM70_VOLTA";
        case ArchBackend::GENERIC_CUDA: return "GENERIC_CUDA";
    }
    return "UNKNOWN";
}

struct DeviceInfo {
    int device_id = 0;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    size_t total_vram_bytes = 0;
    size_t shared_mem_per_sm = 0;
    size_t shared_mem_per_block_optin = 0;
    int warp_size = 0;
    int tcc_driver = 0;
    int cuda_driver_version = 0;
    int cuda_runtime_version = 0;
    ArchBackend backend = ArchBackend::GENERIC_CUDA;
};

struct OpTable {
    // M0 smoke & utility kernels
    Status (*fill_zero)(void* ptr, size_t bytes, cudaStream_t stream) = nullptr;
    Status (*saxpy_f32)(float a, const float* x, const float* y, float* out, size_t n, cudaStream_t stream) = nullptr;
    Status (*fp16_fma_smoke)(const void* a_fp16, const void* b_fp16, const void* c_fp16, float* out_f32, size_t n, cudaStream_t stream) = nullptr;

    // M1-M4 kernel slots (populated in subsequent milestones)
    void* gemm_fp16 = nullptr;
    void* gemm_dual_fp16 = nullptr;
    void* flash_attn = nullptr;
    void* modulated_rmsnorm = nullptr;
    void* rms_rope_split_half = nullptr;
    void* situ_act = nullptr;
    void* dequant_int8_convrot = nullptr;
    void* unpack_scale_non_native = nullptr;
    void* deltanet_chunked = nullptr;
};

namespace sm70 {
const OpTable& get_op_table();
} // namespace sm70

class SMDispatcher {
public:
    static Result<SMDispatcher> create(int device_id = 0);

    const DeviceInfo& device_info() const { return info_; }
    const OpTable& ops() const { return *ops_; }

private:
    SMDispatcher(DeviceInfo info, const OpTable* ops)
        : info_(std::move(info)), ops_(ops) {}

    DeviceInfo info_;
    const OpTable* ops_ = nullptr;
};

} // namespace cmoss
