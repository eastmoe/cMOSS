#pragma once

#include "cmoss/core/status.hpp"

#include <string>
#include <string_view>

namespace cmoss {

struct ComfyQuantMeta {
    std::string format;
    bool convrot = false;
    int convrot_groupsize = 0;
    int group_size = 0;
    std::string raw_json;
};

struct KohakuFp16FixMeta {
    bool present = false;
    double c = 1.0;
    std::string via;
    double s_attn = 1.0;
    double s_ffn = 1.0;
    std::string eps;
};

Result<ComfyQuantMeta> parse_comfy_quant_json(std::string_view json_bytes);
Result<KohakuFp16FixMeta> parse_kohaku_fp16_fix_json(std::string_view json_str);

} // namespace cmoss
