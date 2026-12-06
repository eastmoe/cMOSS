#pragma once

#include "cmoss/core/status.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cmoss {

struct LoraModule {
    enum class Target {
        Q = 0,
        K,
        V,
        QKV,
        O,
        FfnUpGate,
        FfnDown
    };

    int layer_idx = -1;
    Target target = Target::Q;
    int64_t rank = 0;
    int64_t in_dim = 0;
    int64_t out_dim = 0;
    float alpha = 1.0f;
    float strength = 1.0f;

    // F16 and BF16 decode losslessly to FP32. Keep F32 checkpoints at source precision.
    std::vector<float> down_f32; // [rank, in_dim]
    std::vector<float> up_f32;   // [out_dim, rank]

    float effective_scale() const {
        return (rank > 0) ? (strength * (alpha / static_cast<float>(rank))) : 0.0f;
    }
};

class LoraWeights {
public:
    static Result<LoraWeights> load_from_safetensors(const std::string& utf8_path, float strength = 1.0f);

    const std::string& path() const { return path_; }
    float strength() const { return strength_; }
    const std::vector<LoraModule>& modules() const { return modules_; }

private:
    std::string path_;
    float strength_ = 1.0f;
    std::vector<LoraModule> modules_;
};

} // namespace cmoss
