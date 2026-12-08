#include "cmoss/server/model_registry.hpp"
#include "cmoss/memory/vram_arena.hpp"
#include "cmoss/ops/dispatcher.hpp"

#include <windows.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace cmoss::server {

namespace fs = std::filesystem;

namespace {

std::string path_to_utf8(const fs::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

fs::path utf8_to_path(const std::string& s) {
    return fs::path(std::u8string(s.begin(), s.end()));
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ws_and_quotes(std::string s) {
    auto is_space = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && is_space(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_space(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        s = s.substr(1, s.size() - 2);
    }
    return s;
}

bool is_safe_relative_id(const std::string& id) {
    if (id.empty()) return false;
    if (id.front() == '/' || id.front() == '\\') return false;
    if (id.find(':') != std::string::npos) return false;
    if (id.find("..") != std::string::npos) return false;
    return true;
}

bool is_path_inside_root(const fs::path& root, const fs::path& candidate) {
    std::error_code ec;
    const fs::path c_root = fs::weakly_canonical(root, ec);
    if (ec) return false;
    const fs::path c_cand = fs::weakly_canonical(candidate, ec);
    if (ec) return false;

    auto it_r = c_root.begin();
    auto it_c = c_cand.begin();
    for (; it_r != c_root.end(); ++it_r, ++it_c) {
        if (it_c == c_cand.end()) return false;
        if (to_lower_ascii(path_to_utf8(*it_r)) != to_lower_ascii(path_to_utf8(*it_c))) {
            return false;
        }
    }
    return true;
}

std::string infer_precision_tag(const std::string& filename_lower) {
    if (filename_lower.find("int8_convrot") != std::string::npos) return "int8_convrot";
    if (filename_lower.find("w4a8") != std::string::npos) return "w4a8";
    if (filename_lower.find("bf16") != std::string::npos) return "bf16";
    if (filename_lower.find("fp16_fixed") != std::string::npos) return "fp16_fixed";
    if (filename_lower.find("fp8") != std::string::npos) return "fp8";
    if (filename_lower.find("fp4") != std::string::npos) return "fp4";
    if (filename_lower.ends_with(".gguf")) return "gguf";
    return "safetensors";
}

std::string infer_image_mime(const std::string& ext_lower) {
    if (ext_lower == ".png") return "image/png";
    if (ext_lower == ".jpg" || ext_lower == ".jpeg") return "image/jpeg";
    if (ext_lower == ".webp") return "image/webp";
    return "application/octet-stream";
}

std::vector<ModelItem> scan_model_dir(
    const std::string& dir,
    const std::vector<std::string>& exts,
    const std::string& preferred_default_path,
    const std::string& preferred_default_substr) {
    std::vector<ModelItem> items;
    const fs::path root = utf8_to_path(dir);
    auto append_model = [&](const fs::path& path, bool preferred) {
        std::error_code ec;
        if (!fs::is_regular_file(path, ec)) return;
        const uint64_t fsize = fs::file_size(path, ec);
        if (ec || fsize == 0) return;
        const std::string ext = to_lower_ascii(path_to_utf8(path.extension()));
        if (std::find(exts.begin(), exts.end(), ext) == exts.end()) return;

        ModelItem item;
        item.id = path_to_utf8(path.filename());
        item.name = path_to_utf8(path.stem());
        item.path = path_to_utf8(path);
        item.format = (ext == ".gguf") ? "gguf" : "safetensors";
        item.precision_tag = infer_precision_tag(to_lower_ascii(item.id));
        item.size_bytes = fsize;
        item.is_default = preferred;
        items.push_back(std::move(item));
    };

    if (!preferred_default_path.empty()) {
        fs::path preferred = utf8_to_path(preferred_default_path);
        if (preferred.is_relative()) preferred = root / preferred;
        append_model(preferred.lexically_normal(), true);
    }
    const bool any_default = !items.empty();
    const std::string preferred_id = any_default ? to_lower_ascii(items.front().id) : "";

    std::error_code ec;
    if (fs::is_directory(root, ec)) {
        const fs::directory_iterator end;
        for (fs::directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
             !ec && it != end; it.increment(ec)) {
            if (to_lower_ascii(path_to_utf8(it->path().filename())) != preferred_id) {
                append_model(it->path(), false);
            }
        }
    }

    std::sort(items.begin(), items.end(), [](const ModelItem& a, const ModelItem& b) {
        return to_lower_ascii(a.id) < to_lower_ascii(b.id);
    });

    if (!any_default && !items.empty()) {
        const auto preferred = std::find_if(items.begin(), items.end(), [&](const ModelItem& item) {
            return to_lower_ascii(item.id).find(preferred_default_substr) != std::string::npos;
        });
        (preferred != items.end() ? *preferred : items.front()).is_default = true;
    }

    return items;
}

} // namespace

std::string url_encode(const std::string& value) {
    std::ostringstream oss;
    oss << std::hex << std::uppercase;
    for (unsigned char c : value) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') {
            oss << static_cast<char>(c);
        } else {
            oss << '%' << std::setw(2) << std::setfill('0') << static_cast<int>(c);
        }
    }
    return oss.str();
}

std::string url_decode(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '%' && i + 2 < value.size()) {
            const char hex[3] = {value[i + 1], value[i + 2], '\0'};
            char* end = nullptr;
            const unsigned long v = std::strtoul(hex, &end, 16);
            if (end == hex + 2) {
                out.push_back(static_cast<char>(v));
                i += 2;
                continue;
            }
        } else if (value[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(value[i]);
    }
    return out;
}

ModelRegistry::ModelRegistry(ServerPathsConfig cfg)
    : cfg_(std::move(cfg)) {
    scan();
}

void ModelRegistry::scan() {
    auto dits = scan_model_dir(cfg_.dit_dir, {".safetensors", ".gguf"}, cfg_.default_dit_path, "moss_image_sft_int8_convrot");
    auto tes = scan_model_dir(cfg_.te_dir, {".safetensors"}, cfg_.default_te_path, "qwen3.5-9b");
    auto vaes = scan_model_dir(cfg_.vae_dir, {".safetensors"}, cfg_.default_vae_path, "flux2-vae.safetensors");

    std::vector<LoraItem> loras;
    if (!cfg_.lora_dir.empty()) {
        std::error_code ec;
        const fs::path root = utf8_to_path(cfg_.lora_dir);
        if (fs::exists(root, ec) && fs::is_directory(root, ec)) {
            static constexpr const char* kPreviewExts[] = {".png", ".jpg", ".jpeg", ".webp"};
            for (const auto& entry : fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec)) {
                if (ec || !entry.is_regular_file(ec)) continue;
                const uint64_t fsize = entry.file_size(ec);
                if (ec || fsize == 0) continue;

                const std::string ext = to_lower_ascii(path_to_utf8(entry.path().extension()));
                if (ext != ".safetensors") continue;

                fs::path rel = fs::relative(entry.path(), root, ec);
                if (ec) continue;
                std::string rel_id = path_to_utf8(rel);
                std::replace(rel_id.begin(), rel_id.end(), '\\', '/');

                LoraItem item;
                item.id = rel_id;
                item.name = path_to_utf8(entry.path().stem());
                const fs::path rel_parent = rel.parent_path();
                item.folder = rel_parent.empty() ? "" : path_to_utf8(rel_parent);
                std::replace(item.folder.begin(), item.folder.end(), '\\', '/');
                item.path = path_to_utf8(entry.path());
                item.size_bytes = fsize;

                fs::path base_no_ext = entry.path();
                base_no_ext.replace_extension();
                const std::string base_str = path_to_utf8(base_no_ext);
                for (const char* pext : kPreviewExts) {
                    fs::path cand = utf8_to_path(base_str + pext);
                    if (fs::exists(cand, ec) && fs::is_regular_file(cand, ec)) {
                        item.has_preview = true;
                        item.preview_path = path_to_utf8(cand);
                        item.preview_url = "/api/lora-preview?id=" + url_encode(item.id);
                        break;
                    }
                }

                struct InfoCandSpec {
                    const char* ext;
                    const char* type;
                };
                static constexpr InfoCandSpec kInfoCands[] = {
                    {".html",  "html"},
                    {".htm",   "html"},
                    {".mhtml", "mhtml"},
                    {".mht",   "mhtml"},
                    {".txt",   "txt"},
                };
                for (const auto& spec : kInfoCands) {
                    const bool already_has_type = std::any_of(
                        item.info_files.begin(), item.info_files.end(),
                        [&](const LoraInfoFile& f) { return f.type == spec.type; });
                    if (already_has_type) continue;

                    std::error_code info_ec;
                    fs::path cand = utf8_to_path(base_str + spec.ext);
                    if (fs::exists(cand, info_ec) && fs::is_regular_file(cand, info_ec)) {
                        const uint64_t info_sz = fs::file_size(cand, info_ec);
                        if (info_ec) continue;
                        item.info_files.push_back(LoraInfoFile{
                            spec.type,
                            spec.ext,
                            path_to_utf8(cand),
                            info_sz
                        });
                    }
                }
                if (!item.info_files.empty()) {
                    item.has_info = true;
                    item.info_type = item.info_files.front().type;
                    item.info_url = "/api/lora-info?id=" + url_encode(item.id) + "&type=" + item.info_type;
                }
                loras.push_back(std::move(item));
            }
            std::sort(loras.begin(), loras.end(), [](const LoraItem& a, const LoraItem& b) {
                return to_lower_ascii(a.id) < to_lower_ascii(b.id);
            });
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    dits_ = std::move(dits);
    tes_ = std::move(tes);
    vaes_ = std::move(vaes);
    loras_ = std::move(loras);
}

nlohmann::json ModelRegistry::to_json() const {
    std::lock_guard<std::mutex> lock(mutex_);

    auto serialize_models = [](const std::vector<ModelItem>& list) {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& m : list) {
            arr.push_back({
                {"id", m.id},
                {"name", m.name},
                {"path", m.path},
                {"format", m.format},
                {"precision_tag", m.precision_tag},
                {"size_bytes", m.size_bytes},
                {"is_default", m.is_default}
            });
        }
        return arr;
    };

    nlohmann::json lora_arr = nlohmann::json::array();
    for (const auto& l : loras_) {
        nlohmann::json info_arr = nlohmann::json::array();
        for (const auto& f : l.info_files) {
            info_arr.push_back({
                {"type", f.type},
                {"ext", f.ext},
                {"size_bytes", f.size_bytes},
                {"url", "/api/lora-info?id=" + url_encode(l.id) + "&type=" + f.type}
            });
        }
        lora_arr.push_back({
            {"id", l.id},
            {"name", l.name},
            {"folder", l.folder},
            {"path", l.path},
            {"size_bytes", l.size_bytes},
            {"has_preview", l.has_preview},
            {"preview_url", l.preview_url},
            {"has_info", l.has_info},
            {"info_type", l.info_type},
            {"info_url", l.info_url},
            {"info_files", std::move(info_arr)}
        });
    }

    auto find_default = [](const std::vector<ModelItem>& list) -> std::string {
        for (const auto& m : list) {
            if (m.is_default) return m.id;
        }
        return list.empty() ? std::string{} : list.front().id;
    };

    return {
        {"dits", serialize_models(dits_)},
        {"text_encoders", serialize_models(tes_)},
        {"vaes", serialize_models(vaes_)},
        {"loras", lora_arr},
        {"defaults", {
            {"dit_id", find_default(dits_)},
            {"te_id", find_default(tes_)},
            {"vae_id", find_default(vaes_)}
        }},
        {"paths", {
            {"dit_dir", cfg_.dit_dir},
            {"te_dir", cfg_.te_dir},
            {"vae_dir", cfg_.vae_dir},
            {"lora_dir", cfg_.lora_dir},
            {"output_dir", cfg_.output_dir}
        }}
    };
}

namespace {

std::string resolve_from_list(const std::vector<ModelItem>& list, const std::string& id_or_path) {
    if (id_or_path.empty()) {
        for (const auto& m : list) {
            if (m.is_default) return m.path;
        }
        return list.empty() ? std::string{} : list.front().path;
    }
    const std::string target_l = to_lower_ascii(id_or_path);
    for (const auto& m : list) {
        if (to_lower_ascii(m.id) == target_l || to_lower_ascii(m.path) == target_l) {
            return m.path;
        }
    }
    // Also match by filename if a full path from another machine/history was passed
    const fs::path p = utf8_to_path(id_or_path);
    const std::string fname_l = to_lower_ascii(path_to_utf8(p.filename()));
    for (const auto& m : list) {
        if (to_lower_ascii(m.id) == fname_l) {
            return m.path;
        }
    }
    std::error_code ec;
    if (fs::exists(p, ec) && fs::is_regular_file(p, ec)) {
        return id_or_path;
    }
    return {};
}

} // namespace

std::string ModelRegistry::resolve_dit_path(const std::string& id_or_path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return resolve_from_list(dits_, id_or_path);
}

std::string ModelRegistry::resolve_te_path(const std::string& id_or_path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return resolve_from_list(tes_, id_or_path);
}

std::string ModelRegistry::resolve_vae_path(const std::string& id_or_path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return resolve_from_list(vaes_, id_or_path);
}

std::string ModelRegistry::resolve_lora_path(const std::string& id_or_path) const {
    if (id_or_path.empty()) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string target_l = to_lower_ascii(id_or_path);
    for (const auto& l : loras_) {
        if (to_lower_ascii(l.id) == target_l || to_lower_ascii(l.path) == target_l) {
            return l.path;
        }
    }
    const fs::path p = utf8_to_path(id_or_path);
    const std::string fname_l = to_lower_ascii(path_to_utf8(p.filename()));
    for (const auto& l : loras_) {
        if (to_lower_ascii(path_to_utf8(utf8_to_path(l.id).filename())) == fname_l) {
            return l.path;
        }
    }
    return {};
}

Result<ResolvedFile> ModelRegistry::resolve_lora_preview(const std::string& id) const {
    if (!is_safe_relative_id(id)) {
        return Status::Error(ErrorCode::InvalidArgument, "Unsafe LoRA preview id");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string target_l = to_lower_ascii(id);
    for (const auto& l : loras_) {
        if (to_lower_ascii(l.id) == target_l) {
            if (!l.has_preview || l.preview_path.empty()) {
                return Status::Error(ErrorCode::IoError, "LoRA has no preview image");
            }
            const fs::path root = utf8_to_path(cfg_.lora_dir);
            const fs::path cand = utf8_to_path(l.preview_path);
            if (!is_path_inside_root(root, cand)) {
                return Status::Error(ErrorCode::InvalidArgument, "LoRA preview path escapes root");
            }
            const std::string ext = to_lower_ascii(path_to_utf8(cand.extension()));
            return ResolvedFile{l.preview_path, infer_image_mime(ext)};
        }
    }
    return Status::Error(ErrorCode::IoError, "LoRA id not found: " + id);
}

Result<LoraInfoFile> ModelRegistry::resolve_lora_info(const std::string& id, const std::string& preferred_type) const {
    if (!is_safe_relative_id(id)) {
        return Status::Error(ErrorCode::InvalidArgument, "Unsafe LoRA info id");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string target_l = to_lower_ascii(id);
    const std::string pref_l = to_lower_ascii(preferred_type);
    for (const auto& l : loras_) {
        if (to_lower_ascii(l.id) == target_l) {
            if (!l.has_info || l.info_files.empty()) {
                return Status::Error(ErrorCode::IoError, "LoRA has no info file");
            }
            const LoraInfoFile* chosen = nullptr;
            if (pref_l.empty()) {
                chosen = &l.info_files.front();
            } else {
                for (const auto& f : l.info_files) {
                    if (to_lower_ascii(f.type) == pref_l) {
                        chosen = &f;
                        break;
                    }
                }
                if (!chosen) {
                    return Status::Error(ErrorCode::IoError, "Requested LoRA info type not found: " + preferred_type);
                }
            }
            const fs::path root = utf8_to_path(cfg_.lora_dir);
            const fs::path cand = utf8_to_path(chosen->path);
            if (!is_path_inside_root(root, cand)) {
                return Status::Error(ErrorCode::InvalidArgument, "LoRA info path escapes root");
            }
            return *chosen;
        }
    }
    return Status::Error(ErrorCode::IoError, "LoRA id not found: " + id);
}

size_t ModelRegistry::dit_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dits_.size();
}

size_t ModelRegistry::te_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tes_.size();
}

size_t ModelRegistry::vae_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return vaes_.size();
}

size_t ModelRegistry::lora_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loras_.size();
}

nlohmann::json query_hardware_status(size_t prompt_cache_entries, size_t cached_host_model_bytes) {
    struct StaticGpuInfo {
        std::string gpu_name = "Unknown GPU";
        std::string backend = "unknown";
        std::string gpu_arch;
        int sm_major = 0;
        int sm_minor = 0;
        int sm_count = 0;
        std::string driver_mode = "WDDM";
    };
    static std::once_flag gpu_once;
    static StaticGpuInfo static_gpu;
    std::call_once(gpu_once, []() {
        auto disp = SMDispatcher::create(0);
        if (disp.ok()) {
            const auto& info = disp.value().device_info();
            static_gpu.gpu_name = info.name;
            static_gpu.backend = arch_backend_name(info.backend);
            static_gpu.gpu_arch = info.gpu_arch;
            static_gpu.sm_major = info.sm_major;
            static_gpu.sm_minor = info.sm_minor;
            static_gpu.sm_count = info.sm_count;
            static_gpu.driver_mode = info.tcc_driver ? "TCC" : "WDDM";
        }
    });

    nlohmann::json hw = {
        {"gpu_name", static_gpu.gpu_name},
        {"backend", static_gpu.backend},
        {"gpu_arch", static_gpu.gpu_arch},
        {"sm_major", static_gpu.sm_major},
        {"sm_minor", static_gpu.sm_minor},
        {"sm_count", static_gpu.sm_count},
        {"driver_mode", static_gpu.driver_mode},
        {"vram_free_bytes", 0},
        {"vram_total_bytes", 0},
        {"ram_avail_bytes", 0},
        {"ram_total_bytes", 0},
        {"prompt_cache_entries", prompt_cache_entries},
        {"host_model_cache_bytes", cached_host_model_bytes}
    };

    size_t vram_free = 0, vram_total = 0;
    if (VramArena::query_vram_info(vram_free, vram_total).ok()) {
        hw["vram_free_bytes"] = vram_free;
        hw["vram_total_bytes"] = vram_total;
    }

    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        hw["ram_avail_bytes"] = static_cast<uint64_t>(ms.ullAvailPhys);
        hw["ram_total_bytes"] = static_cast<uint64_t>(ms.ullTotalPhys);
    }

    return hw;
}

} // namespace cmoss::server
