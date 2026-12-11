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

struct LoraHeaderMeta {
    std::string adapter_format;
    std::string edit_contract;
    bool has_control_channels = false;
};

Result<LoraHeaderMeta> inspect_lora_header_meta(const std::string& utf8_path);

class LoraWeights {
public:
    static Result<LoraWeights> load_from_safetensors(const std::string& utf8_path, float strength = 1.0f);

    const std::string& path() const { return path_; }
    float strength() const { return strength_; }
    const std::vector<LoraModule>& modules() const { return modules_; }
    const std::string& adapter_format() const { return adapter_format_; }
    const std::string& edit_contract() const { return edit_contract_; }
    bool is_moss_edit_lora() const { return adapter_format_ == "moss-edit-lora"; }

private:
    std::string path_;
    float strength_ = 1.0f;
    std::string adapter_format_;
    std::string edit_contract_;
    std::vector<LoraModule> modules_;
};

} // namespace cmoss
