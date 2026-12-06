#include "cmoss/ops/dispatcher.hpp"
#include "cmoss/core/logger.hpp"

#include <mutex>
#include <unordered_set>

namespace cmoss {

namespace {

Status generic_fill_zero(void* ptr, size_t bytes, cudaStream_t stream) {
    CMOSS_CHECK_CUDA(cudaMemsetAsync(ptr, 0, bytes, stream));
    return Status::Ok();
}

const OpTable& get_generic_op_table() {
    static const OpTable tbl = [] {
        OpTable t;
        t.fill_zero = &generic_fill_zero;
        return t;
    }();
    return tbl;
}

} // namespace

Result<SMDispatcher> SMDispatcher::create(int device_id) {
    int count = 0;
    CMOSS_CHECK_CUDA(cudaGetDeviceCount(&count));
    if (count <= 0) {
        return Status::Error(ErrorCode::CudaError, "No CUDA-capable GPU detected");
    }
    if (device_id < 0 || device_id >= count) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid CUDA device_id: " + std::to_string(device_id));
    }

    CMOSS_CHECK_CUDA(cudaSetDevice(device_id));

    cudaDeviceProp prop{};
    CMOSS_CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id));

    int optin_smem = 0;
    cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id);

    int drv_ver = 0;
    int rt_ver = 0;
    cudaDriverGetVersion(&drv_ver);
    cudaRuntimeGetVersion(&rt_ver);

    DeviceInfo info;
    info.device_id = device_id;
    info.name = prop.name;
    info.sm_major = prop.major;
    info.sm_minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.total_vram_bytes = prop.totalGlobalMem;
    info.shared_mem_per_sm = prop.sharedMemPerMultiprocessor;
    info.shared_mem_per_block_optin = static_cast<size_t>(optin_smem);
    info.warp_size = prop.warpSize;
    info.tcc_driver = prop.tccDriver;
    info.cuda_driver_version = drv_ver;
    info.cuda_runtime_version = rt_ver;

    static std::mutex log_mu;
    static std::unordered_set<int> logged_devices;

    const OpTable* table = nullptr;
    if (prop.major == 7 && prop.minor == 0) {
        info.backend = ArchBackend::SM70_VOLTA;
        table = &sm70::get_op_table();
        std::lock_guard<std::mutex> lock(log_mu);
        if (logged_devices.insert(device_id).second) {
            CMOSS_LOG_INFO("Bound SM70_VOLTA backend for ", info.name, " (SM ", info.sm_major, ".", info.sm_minor, ")");
        }
    } else {
        info.backend = ArchBackend::GENERIC_CUDA;
        table = &get_generic_op_table();
        std::lock_guard<std::mutex> lock(log_mu);
        if (logged_devices.insert(device_id).second) {
            CMOSS_LOG_WARN("Device ", info.name, " is SM ", info.sm_major, ".", info.sm_minor,
                           " (expected sm_70); bound minimal GENERIC_CUDA fallback.");
        }
    }

    return SMDispatcher(std::move(info), table);
}

} // namespace cmoss
