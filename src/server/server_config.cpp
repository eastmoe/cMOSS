#include "cmoss/server/server_config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace cmoss::server {

namespace fs = std::filesystem;

namespace {

fs::path utf8_to_path(const std::string& s) {
    return fs::path(std::u8string(s.begin(), s.end()));
}

std::string path_to_utf8(const fs::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ws(std::string s) {
    auto is_sp = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

bool contains_ascii_ws(const std::string& s) {
    for (unsigned char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') return true;
    }
    return false;
}

bool unquote_strict(const std::string& raw, std::string& out_val, std::string& out_err) {
    const std::string s = trim_ws(raw);
    if (s.empty()) {
        out_val.clear();
        return true;
    }
    if (s.front() == '"' || s.front() == '\'') {
        if (s.size() < 2 || s.back() != s.front()) {
            out_err = "引号未闭合";
            return false;
        }
        out_val = s.substr(1, s.size() - 2);
        return true;
    }
    if (s.back() == '"' || s.back() == '\'') {
        out_err = "存在多余的闭合引号";
        return false;
    }
    out_val = s;
    return true;
}

bool parse_bool_strict(const std::string& val, bool& out_val) {
    const std::string l = to_lower_ascii(trim_ws(val));
    if (l == "1" || l == "true" || l == "yes" || l == "on") {
        out_val = true;
        return true;
    }
    if (l == "0" || l == "false" || l == "no" || l == "off") {
        out_val = false;
        return true;
    }
    return false;
}

std::string resolve_relative_if_needed(const std::string& value, const std::string& base_dir) {
    if (value.empty() || base_dir.empty()) return value;
    const fs::path p = utf8_to_path(value);
    if (p.is_absolute()) return value;
    return path_to_utf8(fs::weakly_canonical(utf8_to_path(base_dir) / p));
}

Status ini_parse_error(size_t line_no, const std::string& detail) {
    return Status::Error(
        ErrorCode::ParseError,
        "INI 格式错误 (第 " + std::to_string(line_no) + " 行): " + detail);
}

std::string escape_ini_multiline(const std::string& s) {
    std::string out = "\"";
    out.reserve(s.size() + 16);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (c == '\r') continue;
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

bool unescape_ini_multiline(const std::string& raw, std::string& out_val, std::string& out_err) {
    const std::string s = trim_ws(raw);
    if (s.empty()) {
        out_val.clear();
        return true;
    }

    std::string inner;
    if (s.front() == '"' || s.front() == '\'') {
        const char q = s.front();
        if (s.size() < 2 || s.back() != q) {
            out_err = "引号未闭合";
            return false;
        }
        inner = s.substr(1, s.size() - 2);
    } else if (s.back() == '"' || s.back() == '\'') {
        out_err = "存在多余的闭合引号";
        return false;
    } else {
        inner = s;
    }

    out_val.clear();
    out_val.reserve(inner.size());
    for (size_t i = 0; i < inner.size(); ++i) {
        if (inner[i] == '\\' && i + 1 < inner.size()) {
            const char nxt = inner[i + 1];
            if (nxt == 'n') { out_val.push_back('\n'); ++i; continue; }
            if (nxt == 'r') { ++i; continue; }
            if (nxt == 't') { out_val.push_back('\t'); ++i; continue; }
            if (nxt == '\\') { out_val.push_back('\\'); ++i; continue; }
            if (nxt == '"') { out_val.push_back('"'); ++i; continue; }
            if (nxt == '\'') { out_val.push_back('\''); ++i; continue; }
        }
        out_val.push_back(inner[i]);
    }
    return true;
}

Status write_commented_ini(const fs::path& ini_file, const ServerConfig& cfg) {
    std::error_code ec;
    if (ini_file.has_parent_path()) {
        fs::create_directories(ini_file.parent_path(), ec);
    }
    std::ofstream ofs(ini_file, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::Error(ErrorCode::IoError, "Cannot write INI config: " + path_to_utf8(ini_file));
    }

    ofs << "# cMOSS 配置文件 (UTF-8)\n"
        << "# 请根据本机实际路径修改下方配置，保存后重新运行 cmoss.exe。\n"
        << "# 注意区分路径类型：*_dir 结尾均填写【目录路径（文件夹）】，*_path 结尾均填写【具体文件地址】。\n"
        << "# 启动时会校验 DiT、文本编码器 (TE) 和 VAE 模型是否存在（至少各需找到 1 个有效模型）；LoRA 为可选项，不校验。\n"
        << "# 若同时传入命令行参数（如 --port、--no-open），命令行参数将覆盖本文件中的对应项。\n\n"
        << "[server]\n"
        << "# HTTP 服务监听地址（仅本机使用 127.0.0.1，局域网访问可改为 0.0.0.0）\n"
        << "host = " << cfg.host << "\n"
        << "# HTTP 服务端口（1-65535）\n"
        << "port = " << cfg.port << "\n"
        << "# 启动时是否自动打开浏览器（true / false）\n"
        << "auto_open = " << (cfg.auto_open ? "true" : "false") << "\n\n"
        << "[models]\n"
        << "# 【填目录路径】扩散模型 (DiT) 所在文件夹（扫描其中的 .safetensors / .gguf），示例: C:\\models\\diffusion_models\n"
        << "dit_dir = " << cfg.paths.dit_dir << "\n"
        << "# 【填文件地址，可选】默认 DiT 模型文件的完整路径，或相对于 dit_dir 的文件名；留空则从 dit_dir 自动选择\n"
        << "# 示例: C:\\models\\diffusion_models\\moss_image_sft_int8_convrot.safetensors\n"
        << "default_dit_path = " << cfg.paths.default_dit_path << "\n"
        << "# 【填目录路径】文本编码器 (Qwen3.5-9B) 所在文件夹（扫描其中的 .safetensors），示例: C:\\models\\text_encoders\n"
        << "te_dir = " << cfg.paths.te_dir << "\n"
        << "# 【填文件地址，可选】默认文本编码器 (TE) 模型文件的完整路径，或相对于 te_dir 的文件名；留空则从 te_dir 自动选择\n"
        << "# 示例: C:\\models\\text_encoders\\qwen3.5-9b.safetensors\n"
        << "default_te_path = " << cfg.paths.default_te_path << "\n"
        << "# 【填目录路径】VAE 解码器 (FLUX.2) 所在文件夹（扫描其中的 .safetensors），示例: C:\\models\\vae\n"
        << "vae_dir = " << cfg.paths.vae_dir << "\n"
        << "# 【填文件地址，可选】默认 VAE 模型文件的完整路径，或相对于 vae_dir 的文件名；留空则从 vae_dir 自动选择\n"
        << "# 示例: C:\\models\\vae\\flux2-vae_small.safetensors\n"
        << "default_vae_path = " << cfg.paths.default_vae_path << "\n"
        << "# 【填目录路径，可选】LoRA 所在根目录（支持递归扫描子目录及同名 .png/.jpg/.webp 预览图；无需 LoRA 可留空）\n"
        << "# 示例: C:\\models\\loras\n"
        << "lora_dir = " << cfg.paths.lora_dir << "\n"
        << "# 【填目录路径，可选】图像编辑 / 参考 LoRA 专用目录（与风格 LoRA 隔离；无需编辑功能可留空）\n"
        << "# 示例: C:\\models\\edit_loras\n"
        << "edit_lora_dir = " << cfg.paths.edit_lora_dir << "\n"
        << "# 【填文件地址，可选】默认图像编辑 LoRA 文件路径（或相对于 edit_lora_dir 的文件名）；留空则从 edit_lora_dir 自动选择\n"
        << "default_edit_lora_path = " << cfg.paths.default_edit_lora_path << "\n\n"
        << "[memory]\n"
        << "# 空闲时保留上次未应用 LoRA 的 DiT 权重，可在显存不足时自动释放（true / false）\n"
        << "keep_dit_on_gpu = " << (cfg.keep_dit_on_gpu ? "true" : "false") << "\n"
        << "# 单份权重驻留（true / false），按需映射模型文件，关闭整份权重的 RAM 缓存\n"
        << "ram_unique = " << (cfg.ram_unique ? "true" : "false") << "\n"
        << "# 使用 TeaCache 复用相邻采样步的 DiT 残差，减少重复计算（true / false）\n"
        << "tea_cache = " << (cfg.tea_cache ? "true" : "false") << "\n"
        << "# 本进程推理显存预算（GiB），0 = 自动（最多 24 GiB）\n"
        << "vram_budget_gb = " << cfg.vram_budget_gb << "\n\n"
        << "[storage]\n"
        << "# 【填目录路径】生成图像输出文件夹（可填绝对路径或相对于本配置文件的相对路径），示例: outputs 或 D:\\cMOSS\\outputs\n"
        << "output_dir = " << cfg.paths.output_dir << "\n"
        << "# 【填目录路径，可选】前端静态资源覆盖文件夹（开发调试用，留空则使用内嵌资源）\n"
        << "web_dir_override = " << cfg.paths.web_dir_override << "\n\n"
        << "[ai_polish]\n"
        << "# 是否启用 AI 润色提示词功能（true / false，默认 false）\n"
        << "enabled = " << (cfg.ai_polish.enabled ? "true" : "false") << "\n"
        << "# OpenAI 兼容接口地址（可填基地址如 https://api.openai.com/v1 或完整 /chat/completions 地址）\n"
        << "api_url = " << cfg.ai_polish.api_url << "\n"
        << "# API Key（本地模型如 Ollama/vLLM/LM Studio 可留空）\n"
        << "api_key = " << cfg.ai_polish.api_key << "\n"
        << "# 模型 ID（如 gpt-4o-mini、deepseek-chat、qwen3.5-27b 等）\n"
        << "model = " << cfg.ai_polish.model << "\n"
        << "# 思考等级（auto / none / minimal / low / medium / high，auto 表示不传该字段）\n"
        << "reasoning_effort = " << cfg.ai_polish.reasoning_effort << "\n"
        << "# 上下文长度上限（tokens，0 = 不限制）\n"
        << "max_context_tokens = " << cfg.ai_polish.max_context_tokens << "\n"
        << "# 最大输出 Token 数\n"
        << "max_tokens = " << cfg.ai_polish.max_tokens << "\n"
        << "# 采样温度（0.0 - 2.0）\n"
        << "temperature = " << cfg.ai_polish.temperature << "\n"
        << "# 核采样 Top-P（0.0 - 1.0）\n"
        << "top_p = " << cfg.ai_polish.top_p << "\n"
        << "# 存在惩罚（-2.0 - 2.0）\n"
        << "presence_penalty = " << cfg.ai_polish.presence_penalty << "\n"
        << "# 频率惩罚（-2.0 - 2.0）\n"
        << "frequency_penalty = " << cfg.ai_polish.frequency_penalty << "\n"
        << "# 请求超时时间（秒，5 - 600）\n"
        << "timeout_sec = " << cfg.ai_polish.timeout_sec << "\n"
        << "# 润色提示词模板（置于用户输入之前，非系统提示词；使用 \\n 表示换行）\n"
        << "polish_prompt = " << escape_ini_multiline(
               cfg.ai_polish.polish_prompt.empty() ? default_ai_polish_prompt() : cfg.ai_polish.polish_prompt)
        << "\n";

    if (!ofs) {
        return Status::Error(ErrorCode::IoError, "Failed while writing INI config: " + path_to_utf8(ini_file));
    }
    return Status::Ok();
}

} // namespace

Result<ServerConfig> load_or_create_server_ini(
    const std::string& ini_path,
    bool& out_created,
    const std::string& base_dir_for_relative) {
    out_created = false;
    const fs::path target = utf8_to_path(ini_path);
    std::error_code ec;

    ServerConfig cfg;
    cfg.config_path = path_to_utf8(fs::weakly_canonical(target, ec));
    if (ec || cfg.config_path.empty()) cfg.config_path = ini_path;
    cfg.ai_polish.polish_prompt = default_ai_polish_prompt();

    cfg.paths.dit_dir.clear();
    cfg.paths.default_dit_path.clear();
    cfg.paths.te_dir.clear();
    cfg.paths.default_te_path.clear();
    cfg.paths.vae_dir.clear();
    cfg.paths.default_vae_path.clear();
    cfg.paths.lora_dir.clear();
    cfg.paths.edit_lora_dir.clear();
    cfg.paths.default_edit_lora_path.clear();
    cfg.paths.output_dir = "outputs";
    cfg.paths.web_dir_override.clear();

    if (!fs::exists(target, ec)) {
        CMOSS_RETURN_IF_ERROR(write_commented_ini(target, cfg));
        out_created = true;
        return cfg;
    }

    std::ifstream ifs(target, std::ios::binary);
    if (!ifs) {
        return Status::Error(ErrorCode::IoError, "Cannot open INI config: " + ini_path);
    }

    std::string section;
    std::string line;
    size_t line_no = 0;
    while (std::getline(ifs, line)) {
        ++line_no;
        if (line_no == 1 && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }

        line = trim_ws(std::move(line));
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;

        if (line.front() == '[') {
            if (line.back() != ']') {
                return ini_parse_error(line_no, "节头缺少闭合 ']'");
            }
            const std::string sec_name = to_lower_ascii(trim_ws(line.substr(1, line.size() - 2)));
            if (sec_name.empty() || sec_name.find('[') != std::string::npos || sec_name.find(']') != std::string::npos) {
                return ini_parse_error(line_no, "无效的节头语法: " + line);
            }
            if (sec_name != "server" && sec_name != "models" && sec_name != "memory" && sec_name != "storage" && sec_name != "ai_polish") {
                return ini_parse_error(line_no, "未知的配置节 [" + sec_name + "]，仅支持 [server]、[models]、[memory]、[storage]、[ai_polish]");
            }
            section = sec_name;
            continue;
        }

        if (section.empty()) {
            return ini_parse_error(line_no, "配置项必须位于配置节（如 [server]）内");
        }

        const size_t eq = line.find('=');
        if (eq == std::string::npos) {
            return ini_parse_error(line_no, "缺少 '=' 分隔符");
        }

        const std::string key = to_lower_ascii(trim_ws(line.substr(0, eq)));
        if (key.empty()) {
            return ini_parse_error(line_no, "配置项名称不能为空");
        }

        std::string val;
        std::string quote_err;
        if (section == "ai_polish" && key == "polish_prompt") {
            if (!unescape_ini_multiline(line.substr(eq + 1), val, quote_err)) {
                return ini_parse_error(line_no, "配置项 " + key + " 的值" + quote_err);
            }
        } else {
            if (!unquote_strict(line.substr(eq + 1), val, quote_err)) {
                return ini_parse_error(line_no, "配置项 " + key + " 的值" + quote_err);
            }
        }

        if (section == "server") {
            if (key == "host") {
                if (val.empty() || contains_ascii_ws(val)) {
                    return ini_parse_error(line_no, "server.host 不能为空且不能包含空白字符");
                }
                cfg.host = val;
            } else if (key == "port") {
                if (val.empty()) {
                    return ini_parse_error(line_no, "server.port 不能为空");
                }
                try {
                    size_t parsed = 0;
                    const int p = std::stoi(val, &parsed);
                    if (parsed != val.size() || p < 1 || p > 65535) {
                        return ini_parse_error(line_no, "server.port 必须为 1-65535 的整数: " + val);
                    }
                    cfg.port = p;
                } catch (...) {
                    return ini_parse_error(line_no, "server.port 不是有效整数: " + val);
                }
            } else if (key == "auto_open") {
                if (!parse_bool_strict(val, cfg.auto_open)) {
                    return ini_parse_error(line_no, "server.auto_open 必须为 true 或 false: " + val);
                }
            } else {
                return ini_parse_error(line_no, "[server] 中存在未知配置项: " + key);
            }
        } else if (section == "models") {
            if (key == "dit_dir") cfg.paths.dit_dir = val;
            else if (key == "default_dit_path") cfg.paths.default_dit_path = val;
            else if (key == "te_dir") cfg.paths.te_dir = val;
            else if (key == "default_te_path") cfg.paths.default_te_path = val;
            else if (key == "vae_dir") cfg.paths.vae_dir = val;
            else if (key == "default_vae_path") cfg.paths.default_vae_path = val;
            else if (key == "lora_dir") cfg.paths.lora_dir = val;
            else if (key == "edit_lora_dir") cfg.paths.edit_lora_dir = val;
            else if (key == "default_edit_lora_path") cfg.paths.default_edit_lora_path = val;
            else return ini_parse_error(line_no, "[models] 中存在未知配置项: " + key);
        } else if (section == "memory") {
            if (key == "keep_dit_on_gpu") {
                if (!parse_bool_strict(val, cfg.keep_dit_on_gpu)) {
                    return ini_parse_error(line_no, "memory.keep_dit_on_gpu 必须为 true 或 false: " + val);
                }
            } else if (key == "ram_unique") {
                if (!parse_bool_strict(val, cfg.ram_unique)) {
                    return ini_parse_error(line_no, "memory.ram_unique 必须为 true 或 false: " + val);
                }
            } else if (key == "tea_cache") {
                if (!parse_bool_strict(val, cfg.tea_cache)) {
                    return ini_parse_error(line_no, "memory.tea_cache 必须为 true 或 false: " + val);
                }
            } else if (key == "vram_budget_gb") {
                if (val.empty()) {
                    return ini_parse_error(line_no, "memory.vram_budget_gb 不能为空");
                }
                try {
                    size_t parsed = 0;
                    const double budget = std::stod(val, &parsed);
                    if (parsed != val.size() || !std::isfinite(budget) || budget < 0.0) {
                        return ini_parse_error(line_no, "memory.vram_budget_gb 必须为非负数字: " + val);
                    }
                    cfg.vram_budget_gb = budget;
                } catch (...) {
                    return ini_parse_error(line_no, "memory.vram_budget_gb 不是有效数字: " + val);
                }
            } else {
                return ini_parse_error(line_no, "[memory] 中存在未知配置项: " + key);
            }
        } else if (section == "storage") {
            if (key == "output_dir") {
                if (val.empty()) {
                    return ini_parse_error(line_no, "storage.output_dir 不能为空");
                }
                cfg.paths.output_dir = val;
            } else if (key == "web_dir_override") {
                cfg.paths.web_dir_override = val;
            } else {
                return ini_parse_error(line_no, "[storage] 中存在未知配置项: " + key);
            }
        } else if (section == "ai_polish") {
            if (key == "enabled") {
                if (!parse_bool_strict(val, cfg.ai_polish.enabled)) {
                    return ini_parse_error(line_no, "ai_polish.enabled 必须为 true 或 false: " + val);
                }
            } else if (key == "api_url") {
                if (contains_ascii_ws(val)) {
                    return ini_parse_error(line_no, "ai_polish.api_url 不能包含空白字符");
                }
                cfg.ai_polish.api_url = val;
            } else if (key == "api_key") {
                cfg.ai_polish.api_key = val;
            } else if (key == "model") {
                cfg.ai_polish.model = val;
            } else if (key == "reasoning_effort") {
                const std::string low = to_lower_ascii(trim_ws(val));
                if (low.empty() || low == "auto") {
                    cfg.ai_polish.reasoning_effort = "auto";
                } else if (low == "off" || low == "none") {
                    cfg.ai_polish.reasoning_effort = "none";
                } else if (low == "minimal" || low == "low" || low == "medium" || low == "high") {
                    cfg.ai_polish.reasoning_effort = low;
                } else {
                    return ini_parse_error(line_no, "ai_polish.reasoning_effort 必须为 auto/none/minimal/low/medium/high: " + val);
                }
            } else if (key == "max_context_tokens") {
                try {
                    size_t parsed = 0;
                    const int v = std::stoi(val, &parsed);
                    if (parsed != val.size() || v < 0) {
                        return ini_parse_error(line_no, "ai_polish.max_context_tokens 必须为非负整数: " + val);
                    }
                    cfg.ai_polish.max_context_tokens = v;
                } catch (...) {
                    return ini_parse_error(line_no, "ai_polish.max_context_tokens 不是有效整数: " + val);
                }
            } else if (key == "max_tokens") {
                try {
                    size_t parsed = 0;
                    const int v = std::stoi(val, &parsed);
                    if (parsed != val.size() || v < 1) {
                        return ini_parse_error(line_no, "ai_polish.max_tokens 必须为正整数: " + val);
                    }
                    cfg.ai_polish.max_tokens = v;
                } catch (...) {
                    return ini_parse_error(line_no, "ai_polish.max_tokens 不是有效整数: " + val);
                }
            } else if (key == "temperature") {
                try {
                    size_t parsed = 0;
                    const double v = std::stod(val, &parsed);
                    if (parsed != val.size() || !std::isfinite(v) || v < 0.0 || v > 2.0) {
                        return ini_parse_error(line_no, "ai_polish.temperature 必须为 0.0-2.0 之间的数字: " + val);
                    }
                    cfg.ai_polish.temperature = v;
                } catch (...) {
                    return ini_parse_error(line_no, "ai_polish.temperature 不是有效数字: " + val);
                }
            } else if (key == "top_p") {
                try {
                    size_t parsed = 0;
                    const double v = std::stod(val, &parsed);
                    if (parsed != val.size() || !std::isfinite(v) || v <= 0.0 || v > 1.0) {
                        return ini_parse_error(line_no, "ai_polish.top_p 必须为 (0.0, 1.0] 之间的数字: " + val);
                    }
                    cfg.ai_polish.top_p = v;
                } catch (...) {
                    return ini_parse_error(line_no, "ai_polish.top_p 不是有效数字: " + val);
                }
            } else if (key == "presence_penalty") {
                try {
                    size_t parsed = 0;
                    const double v = std::stod(val, &parsed);
                    if (parsed != val.size() || !std::isfinite(v) || v < -2.0 || v > 2.0) {
                        return ini_parse_error(line_no, "ai_polish.presence_penalty 必须为 -2.0 到 2.0 之间的数字: " + val);
                    }
                    cfg.ai_polish.presence_penalty = v;
                } catch (...) {
                    return ini_parse_error(line_no, "ai_polish.presence_penalty 不是有效数字: " + val);
                }
            } else if (key == "frequency_penalty") {
                try {
                    size_t parsed = 0;
                    const double v = std::stod(val, &parsed);
                    if (parsed != val.size() || !std::isfinite(v) || v < -2.0 || v > 2.0) {
                        return ini_parse_error(line_no, "ai_polish.frequency_penalty 必须为 -2.0 到 2.0 之间的数字: " + val);
                    }
                    cfg.ai_polish.frequency_penalty = v;
                } catch (...) {
                    return ini_parse_error(line_no, "ai_polish.frequency_penalty 不是有效数字: " + val);
                }
            } else if (key == "timeout_sec") {
                try {
                    size_t parsed = 0;
                    const int v = std::stoi(val, &parsed);
                    if (parsed != val.size() || v < 5 || v > 600) {
                        return ini_parse_error(line_no, "ai_polish.timeout_sec 必须为 5-600 的整数: " + val);
                    }
                    cfg.ai_polish.timeout_sec = v;
                } catch (...) {
                    return ini_parse_error(line_no, "ai_polish.timeout_sec 不是有效整数: " + val);
                }
            } else if (key == "polish_prompt") {
                cfg.ai_polish.polish_prompt = val;
            } else {
                return ini_parse_error(line_no, "[ai_polish] 中存在未知配置项: " + key);
            }
        }
    }

    cfg.paths.dit_dir = resolve_relative_if_needed(cfg.paths.dit_dir, base_dir_for_relative);
    cfg.paths.te_dir = resolve_relative_if_needed(cfg.paths.te_dir, base_dir_for_relative);
    cfg.paths.vae_dir = resolve_relative_if_needed(cfg.paths.vae_dir, base_dir_for_relative);
    cfg.paths.lora_dir = resolve_relative_if_needed(cfg.paths.lora_dir, base_dir_for_relative);
    cfg.paths.edit_lora_dir = resolve_relative_if_needed(cfg.paths.edit_lora_dir, base_dir_for_relative);
    cfg.paths.output_dir = resolve_relative_if_needed(cfg.paths.output_dir, base_dir_for_relative);
    cfg.paths.web_dir_override = resolve_relative_if_needed(cfg.paths.web_dir_override, base_dir_for_relative);

    if (cfg.paths.dit_dir.empty() && !cfg.paths.default_dit_path.empty()) {
        cfg.paths.default_dit_path = resolve_relative_if_needed(cfg.paths.default_dit_path, base_dir_for_relative);
    }
    if (cfg.paths.te_dir.empty() && !cfg.paths.default_te_path.empty()) {
        cfg.paths.default_te_path = resolve_relative_if_needed(cfg.paths.default_te_path, base_dir_for_relative);
    }
    if (cfg.paths.vae_dir.empty() && !cfg.paths.default_vae_path.empty()) {
        cfg.paths.default_vae_path = resolve_relative_if_needed(cfg.paths.default_vae_path, base_dir_for_relative);
    }
    if (cfg.paths.edit_lora_dir.empty() && !cfg.paths.default_edit_lora_path.empty()) {
        cfg.paths.default_edit_lora_path = resolve_relative_if_needed(cfg.paths.default_edit_lora_path, base_dir_for_relative);
    }
    return cfg;
}

Status validate_required_models(
    const ServerPathsConfig& paths,
    size_t dit_count,
    size_t te_count,
    size_t vae_count) {
    struct RequiredGroup {
        const char* name;
        const char* dir_key;
        const char* path_key;
        const std::string& dir_val;
        const std::string& default_path_val;
        std::vector<std::string> allowed_exts;
        const char* exts_label;
        size_t count;
    };

    const std::vector<RequiredGroup> groups = {
        {"扩散模型 (DiT)", "dit_dir", "default_dit_path", paths.dit_dir, paths.default_dit_path, {".safetensors", ".gguf"}, ".safetensors / .gguf", dit_count},
        {"文本编码器 (TE)", "te_dir", "default_te_path", paths.te_dir, paths.default_te_path, {".safetensors"}, ".safetensors", te_count},
        {"VAE 解码器", "vae_dir", "default_vae_path", paths.vae_dir, paths.default_vae_path, {".safetensors"}, ".safetensors", vae_count},
    };

    std::vector<std::string> errors;
    for (const auto& g : groups) {
        std::error_code ec;
        bool group_error = false;

        if (!g.dir_val.empty()) {
            const fs::path dir_p = utf8_to_path(g.dir_val);
            if (fs::is_regular_file(dir_p, ec)) {
                errors.push_back(std::string(g.name) + ": " + g.dir_key + " 应填写目录路径，但当前指向的是文件: " + g.dir_val);
                group_error = true;
            }
        }

        if (!g.default_path_val.empty()) {
            fs::path def_p = utf8_to_path(g.default_path_val);
            if (def_p.is_relative() && !g.dir_val.empty()) {
                def_p = utf8_to_path(g.dir_val) / def_p;
            }
            def_p = def_p.lexically_normal();
            const std::string def_utf8 = path_to_utf8(def_p);

            if (fs::is_directory(def_p, ec)) {
                errors.push_back(std::string(g.name) + ": " + g.path_key + " 应填写文件地址，但当前指向的是目录: " + def_utf8);
                group_error = true;
            } else if (!fs::exists(def_p, ec) || !fs::is_regular_file(def_p, ec)) {
                errors.push_back(std::string(g.name) + ": " + g.path_key + " 指定的模型文件不存在: " + def_utf8);
                group_error = true;
            } else {
                const uint64_t fsize = fs::file_size(def_p, ec);
                if (ec || fsize == 0) {
                    errors.push_back(std::string(g.name) + ": " + g.path_key + " 指定的模型文件为空: " + def_utf8);
                    group_error = true;
                } else {
                    const std::string ext = to_lower_ascii(path_to_utf8(def_p.extension()));
                    if (std::find(g.allowed_exts.begin(), g.allowed_exts.end(), ext) == g.allowed_exts.end()) {
                        errors.push_back(std::string(g.name) + ": " + g.path_key + " 文件格式不受支持（仅支持 " + g.exts_label + "）: " + def_utf8);
                        group_error = true;
                    }
                }
            }
        }

        if (g.count == 0 && !group_error) {
            if (g.dir_val.empty() && g.default_path_val.empty()) {
                errors.push_back(std::string(g.name) + ": 未配置模型路径，请在 config.ini 中设置 " + g.dir_key + "（目录路径）或 " + g.path_key + "（文件地址）");
            } else if (!g.dir_val.empty() && !fs::exists(utf8_to_path(g.dir_val), ec)) {
                errors.push_back(std::string(g.name) + ": 目录不存在 (" + g.dir_key + " = " + g.dir_val + ")，未找到可用模型");
            } else {
                errors.push_back(std::string(g.name) + ": 目录中未找到有效的模型文件（支持 " + g.exts_label + "）: " + g.dir_val);
            }
        }
    }

    if (!errors.empty()) {
        std::ostringstream oss;
        oss << "启动校验失败，缺少必需模型或路径配置有误:";
        for (const auto& err : errors) {
            oss << "\n  - " << err;
        }
        return Status::Error(ErrorCode::InvalidArgument, oss.str());
    }
    return Status::Ok();
}

} // namespace cmoss::server
