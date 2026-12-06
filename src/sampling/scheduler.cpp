#include "cmoss/sampling/scheduler.hpp"

#include <algorithm>
#include <cmath>

namespace cmoss {

FlowMatchSchedule::FlowMatchSchedule(float shift, float multiplier, int timesteps)
    : shift_(shift), multiplier_(multiplier), timesteps_(timesteps) {
    sigmas_table_.resize(static_cast<size_t>(timesteps_));
    for (int i = 1; i <= timesteps_; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(timesteps_);
        sigmas_table_[static_cast<size_t>(i - 1)] = sigma_from_t(t);
    }
}

float FlowMatchSchedule::sigma_from_t(float t) const {
    if (t <= 0.0f) return 0.0f;
    if (t >= 1.0f) return 1.0f;
    return (shift_ * t) / (1.0f + (shift_ - 1.0f) * t);
}

float FlowMatchSchedule::sigma_from_timestep(float ts) const {
    return sigma_from_t(ts / multiplier_);
}

float FlowMatchSchedule::timestep_from_sigma(float sigma) const {
    return sigma * multiplier_;
}

float FlowMatchSchedule::percent_to_sigma(float percent) const {
    if (percent <= 0.0f) return 1.0f;
    if (percent >= 1.0f) return 0.0f;
    return sigma_from_t(1.0f - percent);
}

std::vector<float> FlowMatchSchedule::generate_sigmas(SchedulerType type, int steps) const {
    if (steps <= 0) return {0.0f};
    std::vector<float> sigs;
    sigs.reserve(static_cast<size_t>(steps) + 1);

    if (type == SchedulerType::Simple) {
        const double ss = static_cast<double>(sigmas_table_.size()) / static_cast<double>(steps);
        for (int x = 0; x < steps; ++x) {
            const int idx_from_end = 1 + static_cast<int>(static_cast<double>(x) * ss);
            const int idx = std::max(0, static_cast<int>(sigmas_table_.size()) - idx_from_end);
            sigs.push_back(sigmas_table_[static_cast<size_t>(idx)]);
        }
        sigs.push_back(0.0f);
        return sigs;
    }

    // SgmUniform (ComfyUI normal_scheduler(..., sgm=True))
    const float start = timestep_from_sigma(sigma_max());
    const float end = timestep_from_sigma(sigma_min());
    for (int i = 0; i < steps; ++i) {
        const float frac = static_cast<float>(i) / static_cast<float>(steps);
        const float ts = start + (end - start) * frac;
        sigs.push_back(sigma_from_timestep(ts));
    }
    sigs.push_back(0.0f);
    return sigs;
}

} // namespace cmoss
