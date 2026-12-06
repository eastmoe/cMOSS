#include "cmoss/ops/dispatcher.hpp"
#include "cmoss/core/logger.hpp"
#include "cmoss/ops/dit_ops.hpp"

#include <mutex>
#include <unordered_set>

namespace cmoss {

#ifndef CMOSS_USE_ROCM
namespace {

const OpTable& get_sm70_op_table() {
    static const OpTable tbl = [] {
        OpTable t = cuda_ops::get_op_table();
        t.flash_attn = &sm70::dit_flash_attn_mma884;
        return t;
    }();
    return tbl;
}

} // namespace
#endif

Result<SMDispatcher> SMDispatcher::current() {
    int device_id = 0;
    CMOSS_CHECK_CUDA(cudaGetDevice(&device_id));
    return create(device_id);
}

Result<SMDispatcher> SMDispatcher::create(int device_id) {
    int count = 0;
    CMOSS_CHECK_CUDA(cudaGetDeviceCount(&count));
    if (count <= 0) {
        return Status::Error(ErrorCode::CudaError, "No compatible GPU detected");
    }
    if (device_id < 0 || device_id >= count) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid GPU device_id: " + std::to_string(device_id));
    }

    CMOSS_CHECK_CUDA(cudaSetDevice(device_id));

    cudaDeviceProp prop{};
    CMOSS_CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id));

    int drv_ver = 0;
    int rt_ver = 0;
    (void)cudaDriverGetVersion(&drv_ver);
    (void)cudaRuntimeGetVersion(&rt_ver);

    DeviceInfo info;
    info.device_id = device_id;
    info.name = prop.name;
    info.sm_major = prop.major;
    info.sm_minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.total_vram_bytes = prop.totalGlobalMem;
    info.shared_mem_per_sm = prop.sharedMemPerMultiprocessor;
    info.shared_mem_per_block_optin = prop.sharedMemPerBlockOptin;
    info.warp_size = prop.warpSize;
    info.tcc_driver = prop.tccDriver;
    info.cuda_driver_version = drv_ver;
    info.cuda_runtime_version = rt_ver;

    static std::mutex log_mu;
    static std::unordered_set<int> logged_devices;

#ifdef CMOSS_USE_ROCM
    info.backend = ArchBackend::ROCM;
    info.gpu_arch = prop.gcnArchName;
    const OpTable& table = cuda_ops::get_op_table();
#else
    const bool use_sm70 = prop.major == 7 && prop.minor == 0;
    info.backend = use_sm70 ? ArchBackend::SM70_VOLTA : ArchBackend::GENERIC_CUDA;
    const OpTable& table = use_sm70 ? get_sm70_op_table() : cuda_ops::get_op_table();
    info.gpu_arch = "SM " + std::to_string(info.sm_major) + "." + std::to_string(info.sm_minor);
#endif
    {
        std::lock_guard<std::mutex> lock(log_mu);
        if (logged_devices.insert(device_id).second) {
            CMOSS_LOG_INFO("Bound ", arch_backend_name(info.backend), " backend for ",
                           info.name, " (", info.gpu_arch, ")");
        }
    }

    return SMDispatcher(std::move(info), &table);
}

} // namespace cmoss
