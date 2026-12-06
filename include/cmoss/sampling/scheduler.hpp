#pragma once

#include <vector>

namespace cmoss {

enum class SchedulerType {
    Simple = 0,
    SgmUniform
};

class FlowMatchSchedule {
public:
    explicit FlowMatchSchedule(float shift = 5.0f, float multiplier = 1.0f, int timesteps = 1000);

    float sigma_from_t(float t) const;
    float sigma_from_timestep(float ts) const;
    float timestep_from_sigma(float sigma) const;
    float percent_to_sigma(float percent) const;

    float sigma_min() const { return sigmas_table_.front(); }
    float sigma_max() const { return sigmas_table_.back(); }
    float shift() const { return shift_; }
    float multiplier() const { return multiplier_; }

    std::vector<float> generate_sigmas(SchedulerType type, int steps) const;

private:
    float shift_ = 5.0f;
    float multiplier_ = 1.0f;
    int timesteps_ = 1000;
    std::vector<float> sigmas_table_;
};

} // namespace cmoss
