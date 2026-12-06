#include "cmoss/format/comfy_quant.hpp"

#include <nlohmann/json.hpp>

namespace cmoss {

Result<ComfyQuantMeta> parse_comfy_quant_json(std::string_view json_bytes) {
    try {
        auto j = nlohmann::json::parse(json_bytes.begin(), json_bytes.end());
        if (!j.is_object()) {
            return Status::Error(ErrorCode::ParseError, "comfy_quant payload is not a JSON object");
        }
        ComfyQuantMeta meta;
        meta.raw_json.assign(json_bytes.data(), json_bytes.size());
        if (j.contains("format") && j["format"].is_string()) {
            meta.format = j["format"].get<std::string>();
        }
        if (j.contains("convrot") && j["convrot"].is_boolean()) {
            meta.convrot = j["convrot"].get<bool>();
        }
        if (j.contains("convrot_groupsize") && j["convrot_groupsize"].is_number_integer()) {
            meta.convrot_groupsize = j["convrot_groupsize"].get<int>();
        }
        if (j.contains("group_size") && j["group_size"].is_number_integer()) {
            meta.group_size = j["group_size"].get<int>();
        }
        return meta;
    } catch (const std::exception& e) {
        return Status::Error(ErrorCode::ParseError, std::string("Invalid comfy_quant JSON: ") + e.what());
    }
}

Result<KohakuFp16FixMeta> parse_kohaku_fp16_fix_json(std::string_view json_str) {
    if (json_str.empty()) {
        return KohakuFp16FixMeta{};
    }
    try {
        auto j = nlohmann::json::parse(json_str.begin(), json_str.end());
        if (!j.is_object()) {
            return Status::Error(ErrorCode::ParseError, "kohakumoss_fp16_fix metadata is not a JSON object");
        }
        KohakuFp16FixMeta meta;
        meta.present = true;
        if (j.contains("c") && j["c"].is_number()) meta.c = j["c"].get<double>();
        if (j.contains("via") && j["via"].is_string()) meta.via = j["via"].get<std::string>();
        if (j.contains("s_attn") && j["s_attn"].is_number()) meta.s_attn = j["s_attn"].get<double>();
        if (j.contains("s_ffn") && j["s_ffn"].is_number()) meta.s_ffn = j["s_ffn"].get<double>();
        if (j.contains("eps") && j["eps"].is_string()) meta.eps = j["eps"].get<std::string>();
        return meta;
    } catch (const std::exception& e) {
        return Status::Error(ErrorCode::ParseError, std::string("Invalid kohakumoss_fp16_fix JSON: ") + e.what());
    }
}

} // namespace cmoss
