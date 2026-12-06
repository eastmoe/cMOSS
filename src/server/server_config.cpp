#include "cmoss/server/server_config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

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

std::string unquote(std::string s) {
    s = trim_ws(std::move(s));
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

bool parse_bool(const std::string& val, bool fallback) {
    const std::string l = to_lower_ascii(trim_ws(val));
    if (l == "1" || l == "true" || l == "yes" || l == "on") return true;
    if (l == "0" || l == "false" || l == "no" || l == "off") return false;
    return fallback;
}

std::string resolve_relative_if_needed(const std::string& value, const std::string& base_dir) {
    if (value.empty() || base_dir.empty()) return value;
    const fs::path p = utf8_to_path(value);
    if (p.is_absolute()) return value;
    return path_to_utf8(fs::weakly_canonical(utf8_to_path(base_dir) / p));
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
        << "# 若同时传入命令行参数（如 --port），命令行参数将覆盖本文件中的对应项。\n\n"
        << "[server]\n"
        << "# HTTP 服务监听地址（仅本机使用 127.0.0.1，局域网访问可改为 0.0.0.0）\n"
        << "host = " << cfg.host << "\n"
        << "# HTTP 服务端口\n"
        << "port = " << cfg.port << "\n"
        << "# 启动时是否自动打开浏览器（true / false）\n"
        << "auto_open = " << (cfg.auto_open ? "true" : "false") << "\n\n"
        << "[models]\n"
        << "# 扩散模型 (DiT) 所在目录（支持 .safetensors / .gguf），示例: C:\\models\\diffusion_models\n"
        << "dit_dir = " << cfg.paths.dit_dir << "\n"
        << "# 默认 DiT 权重文件（绝对路径，或相对于 dit_dir 的路径；留空则自动选择）\n"
        << "default_dit_path = " << cfg.paths.default_dit_path << "\n"
        << "# 文本编码器 (Qwen3.5-9B) 所在目录与默认权重文件，示例: C:\\models\\text_encoders\n"
        << "te_dir = " << cfg.paths.te_dir << "\n"
        << "default_te_path = " << cfg.paths.default_te_path << "\n"
        << "# VAE 解码器 (FLUX.2) 所在目录与默认权重文件，示例: C:\\models\\vae\n"
        << "vae_dir = " << cfg.paths.vae_dir << "\n"
        << "default_vae_path = " << cfg.paths.default_vae_path << "\n"
        << "# LoRA 根目录（支持递归扫描与同名 .png/.jpg/.webp 预览图），示例: C:\\models\\loras\n"
        << "lora_dir = " << cfg.paths.lora_dir << "\n\n"
        << "[memory]\n"
        << "# 空闲时保留上次未应用 LoRA 的 DiT 权重，可在显存不足时自动释放\n"
        << "keep_dit_on_gpu = " << (cfg.keep_dit_on_gpu ? "true" : "false") << "\n"
        << "# 本进程推理显存预算（GiB），0 = 自动（最多 24 GiB）\n"
        << "vram_budget_gb = " << cfg.vram_budget_gb << "\n\n"
        << "[storage]\n"
        << "# 生成图像输出目录（可填绝对路径或相对路径）\n"
        << "output_dir = " << cfg.paths.output_dir << "\n"
        << "# 可选：前端静态资源覆盖目录（留空则使用内嵌 RT_RCDATA 资源）\n"
        << "web_dir_override = " << cfg.paths.web_dir_override << "\n";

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

    cfg.paths.dit_dir.clear();
    cfg.paths.default_dit_path.clear();
    cfg.paths.te_dir.clear();
    cfg.paths.default_te_path.clear();
    cfg.paths.vae_dir.clear();
    cfg.paths.default_vae_path.clear();
    cfg.paths.lora_dir.clear();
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
    bool first = true;
    while (std::getline(ifs, line)) {
        if (first && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }
        first = false;

        line = trim_ws(std::move(line));
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;

        if (line.front() == '[' && line.back() == ']') {
            section = to_lower_ascii(trim_ws(line.substr(1, line.size() - 2)));
            continue;
        }

        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;

        const std::string key = to_lower_ascii(trim_ws(line.substr(0, eq)));
        const std::string val = unquote(line.substr(eq + 1));

        if (section == "server") {
            if (key == "host" && !val.empty()) cfg.host = val;
            else if (key == "port" && !val.empty()) {
                try { cfg.port = std::clamp(std::stoi(val), 1, 65535); } catch (...) {}
            } else if (key == "auto_open") {
                cfg.auto_open = parse_bool(val, cfg.auto_open);
            }
        } else if (section == "models") {
            if (key == "dit_dir") cfg.paths.dit_dir = val;
            else if (key == "default_dit_path") cfg.paths.default_dit_path = val;
            else if (key == "te_dir") cfg.paths.te_dir = val;
            else if (key == "default_te_path" && !val.empty()) cfg.paths.default_te_path = val;
            else if (key == "vae_dir") cfg.paths.vae_dir = val;
            else if (key == "default_vae_path" && !val.empty()) cfg.paths.default_vae_path = val;
            else if (key == "lora_dir") cfg.paths.lora_dir = val;
        } else if (section == "memory") {
            if (key == "keep_dit_on_gpu") cfg.keep_dit_on_gpu = parse_bool(val, cfg.keep_dit_on_gpu);
            else if (key == "vram_budget_gb" && !val.empty()) {
                try {
                    size_t parsed = 0;
                    const double budget = std::stod(val, &parsed);
                    if (parsed == val.size() && std::isfinite(budget) && budget >= 0.0) cfg.vram_budget_gb = budget;
                } catch (...) {}
            }
        } else if (section == "storage") {
            if (key == "output_dir" && !val.empty()) cfg.paths.output_dir = val;
            else if (key == "web_dir_override") cfg.paths.web_dir_override = val;
        }
    }

    cfg.paths.dit_dir = resolve_relative_if_needed(cfg.paths.dit_dir, base_dir_for_relative);
    cfg.paths.te_dir = resolve_relative_if_needed(cfg.paths.te_dir, base_dir_for_relative);
    cfg.paths.vae_dir = resolve_relative_if_needed(cfg.paths.vae_dir, base_dir_for_relative);
    cfg.paths.lora_dir = resolve_relative_if_needed(cfg.paths.lora_dir, base_dir_for_relative);
    cfg.paths.output_dir = resolve_relative_if_needed(cfg.paths.output_dir, base_dir_for_relative);
    cfg.paths.web_dir_override = resolve_relative_if_needed(cfg.paths.web_dir_override, base_dir_for_relative);
    return cfg;
}

} // namespace cmoss::server
