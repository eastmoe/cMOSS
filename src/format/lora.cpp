#include "cmoss/format/lora.hpp"
#include "cmoss/core/logger.hpp"
#include "cmoss/format/safetensors.hpp"

#include "cmoss/core/gpu_fp16.hpp"

#include <nlohmann/json.hpp>

#include <cstring>
#include <bit>
#include <cmath>
#include <map>
#include <string_view>
#include <unordered_map>

namespace cmoss {

namespace {

Status convert_tensor_to_f32_vec(const SafetensorsReader& st, const TensorDesc& desc, std::vector<float>& out) {
    const size_t n = static_cast<size_t>(desc.numel());
    out.resize(n);
    const uint8_t* src = st.tensor_data(desc);
    if (desc.dtype == DType::F16) {
        for (size_t i = 0; i < n; ++i) {
            __half h;
            std::memcpy(&h, src + i * sizeof(h), sizeof(h));
            out[i] = __half2float(h);
        }
    } else if (desc.dtype == DType::BF16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t bf;
            std::memcpy(&bf, src + i * sizeof(bf), sizeof(bf));
            out[i] = std::bit_cast<float>(static_cast<uint32_t>(bf) << 16);
        }
    } else if (desc.dtype == DType::F32) {
        std::memcpy(out.data(), src, n * sizeof(float));
    } else {
        return Status::Error(ErrorCode::ParseError, "Unsupported LoRA tensor dtype: " + std::string(dtype_name(desc.dtype)));
    }
    return Status::Ok();
}

Result<float> read_scalar_f32(const SafetensorsReader& st, const TensorDesc& desc) {
    const uint8_t* src = st.tensor_data(desc);
    if (desc.dtype == DType::F32 && desc.numel() == 1) {
        float v = 0.0f;
        std::memcpy(&v, src, sizeof(float));
        return v;
    }
    if (desc.dtype == DType::F16 && desc.numel() == 1) {
        __half h{};
        std::memcpy(&h, src, sizeof(h));
        return __half2float(h);
    }
    if (desc.dtype == DType::BF16 && desc.numel() == 1) {
        uint16_t bf = 0;
        std::memcpy(&bf, src, sizeof(bf));
        uint32_t u = static_cast<uint32_t>(bf) << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, sizeof(v));
        return v;
    }
    return Status::Error(ErrorCode::ParseError, "Unsupported LoRA alpha tensor format: " + desc.name);
}

bool parse_target_name(std::string_view tgt, LoraModule::Target& target) {
    if (tgt == "q") target = LoraModule::Target::Q;
    else if (tgt == "k") target = LoraModule::Target::K;
    else if (tgt == "v") target = LoraModule::Target::V;
    else if (tgt == "qkv") target = LoraModule::Target::QKV;
    else if (tgt == "o") target = LoraModule::Target::O;
    else if (tgt == "ffn_up_gate") target = LoraModule::Target::FfnUpGate;
    else if (tgt == "ffn_down") target = LoraModule::Target::FfnDown;
    else return false;
    return true;
}

const char* target_to_proj_name(LoraModule::Target target) {
    switch (target) {
        case LoraModule::Target::Q: return "q";
        case LoraModule::Target::K: return "k";
        case LoraModule::Target::V: return "v";
        case LoraModule::Target::QKV: return "qkv";
        case LoraModule::Target::O: return "o";
        case LoraModule::Target::FfnUpGate: return "ffn_up_gate";
        case LoraModule::Target::FfnDown: return "ffn_down";
    }
    return "";
}

bool parse_lora_unet_key(
    std::string_view key,
    int& layer_idx,
    LoraModule::Target& target,
    std::string_view& suffix) {
    constexpr std::string_view kPrefix = "lora_unet_layers_";
    if (key.size() > kPrefix.size() && key.compare(0, kPrefix.size(), kPrefix) == 0) {
        std::string_view rest = key.substr(kPrefix.size());
        const size_t us = rest.find('_');
        if (us == std::string_view::npos || us == 0) return false;

        int idx = 0;
        for (char c : rest.substr(0, us)) {
            if (c < '0' || c > '9') return false;
            idx = idx * 10 + (c - '0');
        }
        rest = rest.substr(us + 1);
        constexpr std::string_view kProj = "proj_";
        if (rest.size() <= kProj.size() || rest.compare(0, kProj.size(), kProj) != 0) {
            return false;
        }
        rest = rest.substr(kProj.size());
        const size_t dot = rest.find('.');
        if (dot == std::string_view::npos) return false;

        const std::string_view tgt = rest.substr(0, dot);
        suffix = rest.substr(dot + 1);
        layer_idx = idx;
        return parse_target_name(tgt, target);
    }

    // PEFT / Diffusers / moss-edit-lora / ai-toolkit dot-separated format:
    // [optional prefix]layers.{i}.proj.{target}.{lora_A|lora_B|lora_down|lora_up|alpha}[.weight]
    constexpr std::string_view kOptionalPrefixes[] = {
        "base_model.model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
    };
    std::string_view rest = key;
    for (std::string_view p : kOptionalPrefixes) {
        if (rest.size() > p.size() && rest.compare(0, p.size(), p) == 0) {
            rest = rest.substr(p.size());
            break;
        }
    }
    constexpr std::string_view kLayers = "layers.";
    if (rest.size() <= kLayers.size() || rest.compare(0, kLayers.size(), kLayers) != 0) {
        return false;
    }
    rest = rest.substr(kLayers.size());
    const size_t dot1 = rest.find('.');
    if (dot1 == std::string_view::npos || dot1 == 0) return false;

    int idx = 0;
    for (char c : rest.substr(0, dot1)) {
        if (c < '0' || c > '9') return false;
        idx = idx * 10 + (c - '0');
    }
    rest = rest.substr(dot1 + 1);

    constexpr std::string_view kProjDot = "proj.";
    if (rest.size() <= kProjDot.size() || rest.compare(0, kProjDot.size(), kProjDot) != 0) {
        return false;
    }
    rest = rest.substr(kProjDot.size());
    const size_t dot2 = rest.find('.');
    if (dot2 == std::string_view::npos || dot2 == 0) return false;

    const std::string_view tgt = rest.substr(0, dot2);
    suffix = rest.substr(dot2 + 1);
    layer_idx = idx;
    return parse_target_name(tgt, target);
}

void parse_adapter_config_json(
    const SafetensorsReader& st,
    std::string& out_format,
    std::string& out_edit_contract,
    std::unordered_map<std::string, float>* out_module_alphas) {
    out_format.clear();
    out_edit_contract.clear();
    const std::string* raw = st.get_metadata("adapter_config");
    if (!raw || raw->empty()) return;
    try {
        const auto j = nlohmann::json::parse(*raw);
        if (!j.is_object()) return;
        if (j.contains("format") && j["format"].is_string()) {
            out_format = j["format"].get<std::string>();
        }
        if (j.contains("metadata") && j["metadata"].is_object()) {
            const auto& m = j["metadata"];
            if (m.contains("edit_contract") && m["edit_contract"].is_string()) {
                out_edit_contract = m["edit_contract"].get<std::string>();
            }
        }
        if (out_module_alphas && j.contains("modules") && j["modules"].is_object()) {
            for (auto it = j["modules"].begin(); it != j["modules"].end(); ++it) {
                if (it.value().is_object() && it.value().contains("alpha") && it.value()["alpha"].is_number()) {
                    (*out_module_alphas)[it.key()] = it.value()["alpha"].get<float>();
                }
            }
        }
    } catch (...) {
        // Ignore malformed adapter_config metadata; fall back to tensor-level inspection.
    }
}

} // namespace

Result<LoraHeaderMeta> inspect_lora_header_meta(const std::string& utf8_path) {
    auto st_res = SafetensorsReader::open(utf8_path);
    if (!st_res.ok()) return st_res.status();
    const auto& st = st_res.value();

    LoraHeaderMeta meta;
    parse_adapter_config_json(st, meta.adapter_format, meta.edit_contract, nullptr);
    const std::string* ctrl = st.get_metadata("control_channels");
    meta.has_control_channels = (ctrl != nullptr && !ctrl->empty());
    return meta;
}

Result<LoraWeights> LoraWeights::load_from_safetensors(const std::string& utf8_path, float strength) {
    auto st_res = SafetensorsReader::open(utf8_path);
    if (!st_res.ok()) return st_res.status();
    const auto& st = st_res.value();

    std::string adapter_format;
    std::string edit_contract;
    std::unordered_map<std::string, float> module_alphas;
    parse_adapter_config_json(st, adapter_format, edit_contract, &module_alphas);

    struct Group {
        int layer_idx = -1;
        LoraModule::Target target = LoraModule::Target::Q;
        const TensorDesc* down = nullptr;
        const TensorDesc* up = nullptr;
        const TensorDesc* alpha = nullptr;
    };
    std::map<std::pair<int, int>, Group> groups;

    for (const auto& t : st.tensors()) {
        int layer_idx = -1;
        LoraModule::Target target{};
        std::string_view suffix;
        if (!parse_lora_unet_key(t.name, layer_idx, target, suffix)) {
            continue;
        }
        auto key = std::make_pair(layer_idx, static_cast<int>(target));
        auto& g = groups[key];
        g.layer_idx = layer_idx;
        g.target = target;
        if (suffix == "lora_down.weight" || suffix == "lora_down" ||
            suffix == "lora_A.weight" || suffix == "lora_A") {
            g.down = &t;
        } else if (suffix == "lora_up.weight" || suffix == "lora_up" ||
                   suffix == "lora_B.weight" || suffix == "lora_B") {
            g.up = &t;
        } else if (suffix == "alpha") {
            g.alpha = &t;
        }
    }

    LoraWeights lw;
    lw.path_ = utf8_path;
    lw.strength_ = strength;
    lw.adapter_format_ = std::move(adapter_format);
    lw.edit_contract_ = std::move(edit_contract);
    lw.modules_.reserve(groups.size());

    for (const auto& [_, g] : groups) {
        if (!g.down || !g.up) continue;
        if (g.down->shape.size() != 2 || g.up->shape.size() != 2) {
            return Status::Error(ErrorCode::ParseError, "Expected 2D LoRA weights for layer " + std::to_string(g.layer_idx));
        }
        if (g.down->shape[0] != g.up->shape[1]) {
            return Status::Error(ErrorCode::ParseError, "LoRA rank mismatch in layer " + std::to_string(g.layer_idx));
        }

        LoraModule mod;
        mod.layer_idx = g.layer_idx;
        mod.target = g.target;
        mod.rank = g.down->shape[0];
        mod.in_dim = g.down->shape[1];
        mod.out_dim = g.up->shape[0];
        mod.strength = strength;

        if (g.alpha) {
            auto a_res = read_scalar_f32(st, *g.alpha);
            if (!a_res.ok()) return a_res.status();
            mod.alpha = a_res.value();
        } else {
            const std::string mod_key = "layers." + std::to_string(g.layer_idx) + ".proj." + target_to_proj_name(g.target);
            auto ait = module_alphas.find(mod_key);
            mod.alpha = (ait != module_alphas.end()) ? ait->second : static_cast<float>(mod.rank);
        }

        if (mod.rank <= 0 || mod.in_dim <= 0 || mod.out_dim <= 0 || !std::isfinite(mod.effective_scale())) {
            return Status::Error(ErrorCode::ParseError, "Invalid LoRA dimensions or scale");
        }
        CMOSS_RETURN_IF_ERROR(convert_tensor_to_f32_vec(st, *g.down, mod.down_f32));
        CMOSS_RETURN_IF_ERROR(convert_tensor_to_f32_vec(st, *g.up, mod.up_f32));
        lw.modules_.push_back(std::move(mod));
    }

    CMOSS_LOG_INFO("Loaded LoRA '", utf8_path, "': ", lw.modules_.size(), " modules, strength=", strength,
                   (lw.adapter_format_.empty() ? "" : (", format=" + lw.adapter_format_)));
    return lw;
}

} // namespace cmoss
