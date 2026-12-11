#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/models/moss_dit.hpp"
#include "cmoss/sampling/scheduler.hpp"

#include "cmoss/core/gpu_runtime.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

namespace cmoss {

enum class SamplerType {
    Euler = 0,
    ErSde,
    Lcm
};

enum class DualCfgStyle {
    Regular = 0,
    Nested
};

struct SamplingConfig {
    SamplerType sampler = SamplerType::Euler;
    SchedulerType scheduler = SchedulerType::Simple;
    int steps = 50;
    uint64_t seed = 0;

    float cfg_desc = 3.0f;
    float cfg_qual = 1.0f;
    bool use_dual_cfg = false;
    DualCfgStyle dual_cfg_style = DualCfgStyle::Regular;

    std::vector<int> skip_layers{22};
    float slg_start_percent = 0.0f;
    float slg_end_percent = 1.0f;

    float s_churn = 0.0f;
    float s_noise = 1.0f;
    int er_sde_max_stage = 3;
};

struct ConditioningSet {
    const float* pos = nullptr;
    int64_t pos_len = 0;
    const float* qual = nullptr;
    int64_t qual_len = 0;
    const float* neg = nullptr;
    int64_t neg_len = 0;
    const std::vector<ReferenceLatent>* ref_latents = nullptr;
    EditFormat edit_format = EditFormat::MossImageEdit;
};

using StepCallback = std::function<bool(int step, int total_steps, float sigma, const std::vector<float>& latent_nchw)>;

Status sample_flow_matching(
    const MossDiT& dit,
    const ConditioningSet& conds,
    const SamplingConfig& cfg,
    int64_t H_lat,
    int64_t W_lat,
    VramArena& arena,
    std::vector<float>& out_latent_nchw,
    StepCallback callback = nullptr,
    cudaStream_t stream = nullptr,
    const std::atomic<bool>* cancel_flag = nullptr,
    const std::function<Status()>& on_sampling_start = {},
    bool tea_cache = true);

} // namespace cmoss
