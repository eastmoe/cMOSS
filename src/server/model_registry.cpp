#include "cmoss/server/model_registry.hpp"
#include "cmoss/format/lora.hpp"
#include "cmoss/memory/vram_arena.hpp"
#include "cmoss/ops/dispatcher.hpp"

#include <windows.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <sstream>
#include <string_view>
#include <unordered_set>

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
    std::initializer_list<std::string_view> preferred_default_substrings) {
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
        auto preferred = items.end();
        for (const auto name : preferred_default_substrings) {
            preferred = std::find_if(items.begin(), items.end(), [&](const ModelItem& item) {
                return to_lower_ascii(item.id).find(name) != std::string::npos;
            });
            if (preferred != items.end()) break;
        }
        (preferred == items.end() ? items.front() : *preferred).is_default = true;
    }

    return items;
}

std::string canonical_lower_path(const fs::path& p) {
    std::error_code ec;
    const fs::path c = fs::weakly_canonical(p, ec);
    return to_lower_ascii(path_to_utf8(ec ? p.lexically_normal() : c));
}

template <typename ItemT>
void populate_lora_sidecar_assets(const fs::path& safetensors_path, ItemT& item) {
    static constexpr const char* kPreviewExts[] = {".png", ".jpg", ".jpeg", ".webp"};
    std::error_code ec;
    fs::path base_no_ext = safetensors_path;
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
}

void classify_edit_lora(const fs::path& safetensors_path, EditLoraItem& item) {
    const std::string name_l = to_lower_ascii(item.name);
    const std::string folder_l = to_lower_ascii(item.folder);

    item.display_name = item.name;
    item.category = "custom";
    item.edit_format = "moss_image_edit";
    item.default_strength = 1.0f;

    // Layer 3 defaults & heuristics
    if (name_l.find("moss_image_edit_lora_rank_64") != std::string::npos) {
        item.display_name = "官方通用图像编辑 (Rank-64)";
        item.category = "edit";
        item.edit_format = "moss_image_edit";
        item.prompt_hint = "Describe only what to change in English (e.g., Change the jacket color to dark blue while keeping the face and background unchanged).";
    } else if (name_l.find("moss_image_color_depth_control") != std::string::npos) {
        item.display_name = "色彩与深度控制 LoRA";
        item.category = "control";
    } else if (name_l.find("ref") != std::string::npos || name_l.find("char") != std::string::npos ||
               name_l.find("subject") != std::string::npos || name_l.find("identity") != std::string::npos ||
               name_l.find("consis") != std::string::npos) {
        item.category = "reference";
    } else if (name_l.find("edit") != std::string::npos || name_l.find("inpaint") != std::string::npos ||
               name_l.find("relight") != std::string::npos || name_l.find("remove") != std::string::npos) {
        item.category = "edit";
    } else if (name_l.find("control") != std::string::npos || name_l.find("depth") != std::string::npos ||
               name_l.find("canny") != std::string::npos) {
        item.category = "control";
    }

    if (name_l.find("ostris") != std::string::npos || name_l.find("ai-toolkit") != std::string::npos ||
        name_l.find("ai_toolkit") != std::string::npos || name_l.find("hq") != std::string::npos) {
        item.edit_format = "ai_toolkit";
    }

    // Layer 2: folder convention
    if (!folder_l.empty()) {
        if (folder_l == "edit" || folder_l.rfind("edit/", 0) == 0) {
            item.category = "edit";
        } else if (folder_l == "reference" || folder_l.rfind("reference/", 0) == 0 ||
                   folder_l == "ref" || folder_l.rfind("ref/", 0) == 0 ||
                   folder_l == "char" || folder_l.rfind("char/", 0) == 0) {
            item.category = "reference";
        } else if (folder_l == "control" || folder_l.rfind("control/", 0) == 0) {
            item.category = "control";
        }
    }

    // Layer 1a: safetensors header metadata
    auto hdr = inspect_lora_header_meta(item.path);
    if (hdr.ok()) {
        if (hdr.value().adapter_format == "moss-edit-lora") {
            item.edit_format = "moss_image_edit";
            if (item.category == "custom") item.category = "edit";
        }
        if (hdr.value().has_control_channels && item.category == "custom") {
            item.category = "control";
        }
    }

    // Layer 1b: optional <stem>.cmoss.json sidecar override
    fs::path sidecar = safetensors_path;
    sidecar.replace_extension(".cmoss.json");
    std::error_code ec;
    if (fs::exists(sidecar, ec) && fs::is_regular_file(sidecar, ec)) {
        std::ifstream ifs(sidecar, std::ios::binary);
        if (ifs) {
            try {
                nlohmann::json j = nlohmann::json::parse(ifs);
                if (j.is_object()) {
                    if (j.contains("display_name") && j["display_name"].is_string()) {
                        const std::string dn = j["display_name"].get<std::string>();
                        if (!dn.empty()) item.display_name = dn;
                    }
                    if (j.contains("category") && j["category"].is_string()) {
                        const std::string cat = to_lower_ascii(j["category"].get<std::string>());
                        if (cat == "edit" || cat == "reference" || cat == "control" || cat == "custom") {
                            item.category = cat;
                        }
                    }
                    if (j.contains("edit_format") && j["edit_format"].is_string()) {
                        const std::string ef = to_lower_ascii(j["edit_format"].get<std::string>());
                        if (ef == "moss_image_edit" || ef == "ai_toolkit" || ef == "ai_toolkit_no_kv") {
                            item.edit_format = ef;
                        }
                    }
                    if (j.contains("default_strength") && j["default_strength"].is_number()) {
                        item.default_strength = std::clamp(j["default_strength"].get<float>(), -2.0f, 2.0f);
                    }
                    if (j.contains("prompt_hint") && j["prompt_hint"].is_string()) {
                        item.prompt_hint = j["prompt_hint"].get<std::string>();
                    }
                }
            } catch (...) {
                // Ignore malformed sidecar JSON
            }
        }
    }
}

bool is_builtin_edit_lora_candidate(const std::string& path_utf8, const std::string& filename_lower) {
    if (filename_lower.rfind("moss_image_edit", 0) == 0) {
        return true;
    }
    auto hdr = inspect_lora_header_meta(path_utf8);
    return hdr.ok() && hdr.value().adapter_format == "moss-edit-lora";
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
    auto dits = scan_model_dir(cfg_.dit_dir, {".safetensors", ".gguf"}, cfg_.default_dit_path, {"moss_image_sft_int8_convrot"});
    auto tes = scan_model_dir(cfg_.te_dir, {".safetensors"}, cfg_.default_te_path, {"qwen3.5-9b"});
    auto vaes = scan_model_dir(cfg_.vae_dir, {".safetensors"}, cfg_.default_vae_path,
                               {"flux2-vae_small.safetensors", "flux2-vae.safetensors"});

    std::vector<LoraItem> loras;
    std::vector<EditLoraItem> edit_loras;
    std::unordered_set<std::string> seen_edit_paths;

    // 1. Default edit LoRA file (if configured)
    if (!cfg_.default_edit_lora_path.empty()) {
        std::error_code ec;
        fs::path def_p = utf8_to_path(cfg_.default_edit_lora_path);
        if (def_p.is_relative() && !cfg_.edit_lora_dir.empty()) {
            def_p = utf8_to_path(cfg_.edit_lora_dir) / def_p;
        }
        def_p = def_p.lexically_normal();
        if (fs::exists(def_p, ec) && fs::is_regular_file(def_p, ec)) {
            const uint64_t fsize = fs::file_size(def_p, ec);
            const std::string ext = to_lower_ascii(path_to_utf8(def_p.extension()));
            if (!ec && fsize > 0 && ext == ".safetensors") {
                EditLoraItem item;
                item.id = path_to_utf8(def_p.filename());
                item.name = path_to_utf8(def_p.stem());
                item.folder = "";
                item.path = path_to_utf8(def_p);
                item.source = "default_file";
                item.size_bytes = fsize;
                item.is_default = true;
                populate_lora_sidecar_assets(def_p, item);
                classify_edit_lora(def_p, item);
                seen_edit_paths.insert(canonical_lower_path(def_p));
                edit_loras.push_back(std::move(item));
            }
        }
    }

    // 2. Dedicated edit_lora_dir
    if (!cfg_.edit_lora_dir.empty()) {
        std::error_code ec;
        const fs::path root = utf8_to_path(cfg_.edit_lora_dir);
        if (fs::exists(root, ec) && fs::is_directory(root, ec)) {
            for (const auto& entry : fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec)) {
                if (ec || !entry.is_regular_file(ec)) continue;
                const uint64_t fsize = entry.file_size(ec);
                if (ec || fsize == 0) continue;

                const std::string ext = to_lower_ascii(path_to_utf8(entry.path().extension()));
                if (ext != ".safetensors") continue;

                const std::string canon = canonical_lower_path(entry.path());
                if (seen_edit_paths.count(canon)) continue;

                fs::path rel = fs::relative(entry.path(), root, ec);
                if (ec) continue;
                std::string rel_id = path_to_utf8(rel);
                std::replace(rel_id.begin(), rel_id.end(), '\\', '/');

                EditLoraItem item;
                item.id = rel_id;
                item.name = path_to_utf8(entry.path().stem());
                const fs::path rel_parent = rel.parent_path();
                item.folder = rel_parent.empty() ? "" : path_to_utf8(rel_parent);
                std::replace(item.folder.begin(), item.folder.end(), '\\', '/');
                item.path = path_to_utf8(entry.path());
                item.source = "edit_dir";
                item.size_bytes = fsize;
                populate_lora_sidecar_assets(entry.path(), item);
                classify_edit_lora(entry.path(), item);
                seen_edit_paths.insert(canon);
                edit_loras.push_back(std::move(item));
            }
        }
    }

    // 3. Regular lora_dir (routing high-confidence builtin edit LoRAs to edit_loras_)
    if (!cfg_.lora_dir.empty()) {
        std::error_code ec;
        const fs::path root = utf8_to_path(cfg_.lora_dir);
        if (fs::exists(root, ec) && fs::is_directory(root, ec)) {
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
                const std::string full_path = path_to_utf8(entry.path());
                const std::string fname_l = to_lower_ascii(path_to_utf8(entry.path().filename()));
                const fs::path rel_parent = rel.parent_path();
                std::string folder = rel_parent.empty() ? "" : path_to_utf8(rel_parent);
                std::replace(folder.begin(), folder.end(), '\\', '/');

                if (is_builtin_edit_lora_candidate(full_path, fname_l)) {
                    const std::string canon = canonical_lower_path(entry.path());
                    if (!seen_edit_paths.count(canon)) {
                        EditLoraItem item;
                        item.id = rel_id;
                        item.name = path_to_utf8(entry.path().stem());
                        item.folder = std::move(folder);
                        item.path = full_path;
                        item.source = "lora_dir_builtin";
                        item.size_bytes = fsize;
                        populate_lora_sidecar_assets(entry.path(), item);
                        classify_edit_lora(entry.path(), item);
                        seen_edit_paths.insert(canon);
                        edit_loras.push_back(std::move(item));
                    }
                    continue;
                }

                LoraItem item;
                item.id = rel_id;
                item.name = path_to_utf8(entry.path().stem());
                item.folder = std::move(folder);
                item.path = full_path;
                item.size_bytes = fsize;
                populate_lora_sidecar_assets(entry.path(), item);
                loras.push_back(std::move(item));
            }
        }
    }

    std::sort(loras.begin(), loras.end(), [](const LoraItem& a, const LoraItem& b) {
        return to_lower_ascii(a.id) < to_lower_ascii(b.id);
    });
    std::sort(edit_loras.begin(), edit_loras.end(), [](const EditLoraItem& a, const EditLoraItem& b) {
        return to_lower_ascii(a.id) < to_lower_ascii(b.id);
    });

    if (!edit_loras.empty()) {
        const bool has_def = std::any_of(edit_loras.begin(), edit_loras.end(), [](const EditLoraItem& e) {
            return e.is_default;
        });
        if (!has_def) {
            auto it = std::find_if(edit_loras.begin(), edit_loras.end(), [](const EditLoraItem& e) {
                return to_lower_ascii(e.id).find("moss_image_edit_lora_rank_64") != std::string::npos;
            });
            if (it == edit_loras.end()) {
                it = std::find_if(edit_loras.begin(), edit_loras.end(), [](const EditLoraItem& e) {
                    return e.category == "edit";
                });
            }
            (it != edit_loras.end() ? *it : edit_loras.front()).is_default = true;
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    dits_ = std::move(dits);
    tes_ = std::move(tes);
    vaes_ = std::move(vaes);
    loras_ = std::move(loras);
    edit_loras_ = std::move(edit_loras);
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

    auto serialize_info_files = [](const std::string& id, const std::vector<LoraInfoFile>& files) {
        nlohmann::json info_arr = nlohmann::json::array();
        for (const auto& f : files) {
            info_arr.push_back({
                {"type", f.type},
                {"ext", f.ext},
                {"size_bytes", f.size_bytes},
                {"url", "/api/lora-info?id=" + url_encode(id) + "&type=" + f.type}
            });
        }
        return info_arr;
    };

    nlohmann::json lora_arr = nlohmann::json::array();
    for (const auto& l : loras_) {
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
            {"info_files", serialize_info_files(l.id, l.info_files)}
        });
    }

    nlohmann::json edit_lora_arr = nlohmann::json::array();
    std::string default_edit_lora_id;
    for (const auto& e : edit_loras_) {
        if (e.is_default && default_edit_lora_id.empty()) {
            default_edit_lora_id = e.id;
        }
        edit_lora_arr.push_back({
            {"id", e.id},
            {"name", e.name},
            {"display_name", e.display_name},
            {"folder", e.folder},
            {"path", e.path},
            {"source", e.source},
            {"category", e.category},
            {"edit_format", e.edit_format},
            {"default_strength", e.default_strength},
            {"prompt_hint", e.prompt_hint},
            {"size_bytes", e.size_bytes},
            {"is_default", e.is_default},
            {"has_preview", e.has_preview},
            {"preview_url", e.preview_url},
            {"has_info", e.has_info},
            {"info_type", e.info_type},
            {"info_url", e.info_url},
            {"info_files", serialize_info_files(e.id, e.info_files)}
        });
    }
    if (default_edit_lora_id.empty() && !edit_loras_.empty()) {
        default_edit_lora_id = edit_loras_.front().id;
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
        {"edit_loras", edit_lora_arr},
        {"defaults", {
            {"dit_id", find_default(dits_)},
            {"te_id", find_default(tes_)},
            {"vae_id", find_default(vaes_)},
            {"edit_lora_id", default_edit_lora_id}
        }},
        {"paths", {
            {"dit_dir", cfg_.dit_dir},
            {"te_dir", cfg_.te_dir},
            {"vae_dir", cfg_.vae_dir},
            {"lora_dir", cfg_.lora_dir},
            {"edit_lora_dir", cfg_.edit_lora_dir},
            {"default_edit_lora_path", cfg_.default_edit_lora_path},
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

std::string ModelRegistry::resolve_edit_lora_path(const std::string& id_or_path, bool allow_regular_lora_fallback) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (id_or_path.empty()) {
        for (const auto& e : edit_loras_) {
            if (e.is_default) return e.path;
        }
        return edit_loras_.empty() ? std::string{} : edit_loras_.front().path;
    }

    const std::string target_l = to_lower_ascii(id_or_path);
    for (const auto& e : edit_loras_) {
        if (to_lower_ascii(e.id) == target_l || to_lower_ascii(e.path) == target_l) {
            return e.path;
        }
    }
    const fs::path p = utf8_to_path(id_or_path);
    const std::string fname_l = to_lower_ascii(path_to_utf8(p.filename()));
    for (const auto& e : edit_loras_) {
        if (to_lower_ascii(path_to_utf8(utf8_to_path(e.id).filename())) == fname_l) {
            return e.path;
        }
    }

    if (allow_regular_lora_fallback) {
        for (const auto& l : loras_) {
            if (to_lower_ascii(l.id) == target_l || to_lower_ascii(l.path) == target_l) {
                return l.path;
            }
        }
        for (const auto& l : loras_) {
            if (to_lower_ascii(path_to_utf8(utf8_to_path(l.id).filename())) == fname_l) {
                return l.path;
            }
        }
    }
    return {};
}

namespace {

bool is_allowed_lora_asset_path(const ServerPathsConfig& cfg, const fs::path& cand) {
    if (!cfg.lora_dir.empty() && is_path_inside_root(utf8_to_path(cfg.lora_dir), cand)) {
        return true;
    }
    if (!cfg.edit_lora_dir.empty() && is_path_inside_root(utf8_to_path(cfg.edit_lora_dir), cand)) {
        return true;
    }
    if (!cfg.default_edit_lora_path.empty()) {
        fs::path def_p = utf8_to_path(cfg.default_edit_lora_path);
        if (def_p.is_relative() && !cfg.edit_lora_dir.empty()) {
            def_p = utf8_to_path(cfg.edit_lora_dir) / def_p;
        }
        if (def_p.has_parent_path() && is_path_inside_root(def_p.parent_path(), cand)) {
            return true;
        }
    }
    return false;
}

} // namespace

Result<ResolvedFile> ModelRegistry::resolve_lora_preview(const std::string& id) const {
    if (!is_safe_relative_id(id)) {
        return Status::Error(ErrorCode::InvalidArgument, "Unsafe LoRA preview id");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string target_l = to_lower_ascii(id);
    auto check_preview = [&](bool has_preview, const std::string& preview_path) -> Result<ResolvedFile> {
        if (!has_preview || preview_path.empty()) {
            return Status::Error(ErrorCode::IoError, "LoRA has no preview image");
        }
        const fs::path cand = utf8_to_path(preview_path);
        if (!is_allowed_lora_asset_path(cfg_, cand)) {
            return Status::Error(ErrorCode::InvalidArgument, "LoRA preview path escapes root");
        }
        const std::string ext = to_lower_ascii(path_to_utf8(cand.extension()));
        return ResolvedFile{preview_path, infer_image_mime(ext)};
    };
    for (const auto& l : loras_) {
        if (to_lower_ascii(l.id) == target_l) {
            return check_preview(l.has_preview, l.preview_path);
        }
    }
    for (const auto& e : edit_loras_) {
        if (to_lower_ascii(e.id) == target_l) {
            return check_preview(e.has_preview, e.preview_path);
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
    auto check_info = [&](bool has_info, const std::vector<LoraInfoFile>& info_files) -> Result<LoraInfoFile> {
        if (!has_info || info_files.empty()) {
            return Status::Error(ErrorCode::IoError, "LoRA has no info file");
        }
        const LoraInfoFile* chosen = nullptr;
        if (pref_l.empty()) {
            chosen = &info_files.front();
        } else {
            for (const auto& f : info_files) {
                if (to_lower_ascii(f.type) == pref_l) {
                    chosen = &f;
                    break;
                }
            }
            if (!chosen) {
                return Status::Error(ErrorCode::IoError, "Requested LoRA info type not found: " + preferred_type);
            }
        }
        const fs::path cand = utf8_to_path(chosen->path);
        if (!is_allowed_lora_asset_path(cfg_, cand)) {
            return Status::Error(ErrorCode::InvalidArgument, "LoRA info path escapes root");
        }
        return *chosen;
    };
    for (const auto& l : loras_) {
        if (to_lower_ascii(l.id) == target_l) {
            return check_info(l.has_info, l.info_files);
        }
    }
    for (const auto& e : edit_loras_) {
        if (to_lower_ascii(e.id) == target_l) {
            return check_info(e.has_info, e.info_files);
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

size_t ModelRegistry::edit_lora_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return edit_loras_.size();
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
