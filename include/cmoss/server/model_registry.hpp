#pragma once

#include "cmoss/core/status.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace cmoss::server {

struct ServerPathsConfig {
    std::string dit_dir;
    std::string default_dit_path = "moss_image_sft_int8_convrot.safetensors";
    std::string te_dir;
    std::string default_te_path;
    std::string vae_dir;
    std::string default_vae_path;
    std::string lora_dir;
    std::string edit_lora_dir;
    std::string default_edit_lora_path;
    std::string output_dir = "outputs";
    std::string web_dir_override;
};

struct ModelItem {
    std::string id;
    std::string name;
    std::string path;
    std::string format;
    std::string precision_tag;
    uint64_t size_bytes = 0;
    bool is_default = false;
};

struct LoraInfoFile {
    std::string type;       // "html" | "mhtml" | "txt"
    std::string ext;        // ".html", ".htm", ".mhtml", ".mht", ".txt"
    std::string path;       // full UTF-8 path on disk
    uint64_t size_bytes = 0;
};

struct LoraItem {
    std::string id;
    std::string name;
    std::string folder;
    std::string path;
    uint64_t size_bytes = 0;
    bool has_preview = false;
    std::string preview_path;
    std::string preview_url;
    bool has_info = false;
    std::string info_type;  // primary type: "html" | "mhtml" | "txt"
    std::string info_url;   // "/api/lora-info?id=..."
    std::vector<LoraInfoFile> info_files;
};

struct EditLoraItem {
    std::string id;
    std::string name;
    std::string display_name;
    std::string folder;
    std::string path;
    std::string source;        // "default_file" | "edit_dir" | "lora_dir_builtin"
    std::string category;      // "edit" | "reference" | "control" | "custom"
    std::string edit_format;   // "moss_image_edit" | "ai_toolkit" | "ai_toolkit_no_kv"
    float default_strength = 1.0f;
    std::string prompt_hint;
    uint64_t size_bytes = 0;
    bool is_default = false;
    bool has_preview = false;
    std::string preview_path;
    std::string preview_url;
    bool has_info = false;
    std::string info_type;
    std::string info_url;
    std::vector<LoraInfoFile> info_files;
};

struct ResolvedFile {
    std::string path;
    std::string mime_type;
};

// URL percent-encoding/decoding helpers for query params.
std::string url_encode(const std::string& value);
std::string url_decode(const std::string& value);

class ModelRegistry {
public:
    explicit ModelRegistry(ServerPathsConfig cfg);

    void scan();
    const ServerPathsConfig& config() const { return cfg_; }

    nlohmann::json to_json() const;

    // Resolves a relative model id/filename or exact path within allowed directories,
    // returning the full path if valid, or empty string if not found/unsafe.
    std::string resolve_dit_path(const std::string& id_or_path) const;
    std::string resolve_te_path(const std::string& id_or_path) const;
    std::string resolve_vae_path(const std::string& id_or_path) const;
    std::string resolve_lora_path(const std::string& id_or_path) const;
    std::string resolve_edit_lora_path(const std::string& id_or_path, bool allow_regular_lora_fallback = false) const;

    Result<ResolvedFile> resolve_lora_preview(const std::string& id) const;
    Result<LoraInfoFile> resolve_lora_info(const std::string& id, const std::string& preferred_type = {}) const;

    size_t dit_count() const;
    size_t te_count() const;
    size_t vae_count() const;
    size_t lora_count() const;
    size_t edit_lora_count() const;

private:
    ServerPathsConfig cfg_;
    mutable std::mutex mutex_;
    std::vector<ModelItem> dits_;
    std::vector<ModelItem> tes_;
    std::vector<ModelItem> vaes_;
    std::vector<LoraItem> loras_;
    std::vector<EditLoraItem> edit_loras_;
};

nlohmann::json query_hardware_status(size_t prompt_cache_entries, size_t cached_host_model_bytes);

} // namespace cmoss::server
