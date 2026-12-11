#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/server/ai_polish_client.hpp"
#include "cmoss/server/model_registry.hpp"

#include <string>

namespace cmoss::server {

struct ServerConfig {
    std::string config_path;
    std::string host = "127.0.0.1";
    int port = 8189;
    bool auto_open = true;
    bool keep_dit_on_gpu = true;
    bool ram_unique = false;
    bool tea_cache = true;
    double vram_budget_gb = 0.0;
    ServerPathsConfig paths;
    AiPolishConfig ai_polish;
};

// Loads configuration from `ini_path` if it exists; otherwise generates a
// clean commented `config.ini` template and returns it with `out_created = true`.
Result<ServerConfig> load_or_create_server_ini(
    const std::string& ini_path,
    bool& out_created,
    const std::string& base_dir_for_relative = "");

// Validates that required models (DiT, Text Encoder, VAE) exist and that directory
// vs file path settings are not misconfigured. LoRA is optional and not required.
Status validate_required_models(
    const ServerPathsConfig& paths,
    size_t dit_count,
    size_t te_count,
    size_t vae_count);

inline Status validate_required_models(const ServerPathsConfig& paths, const ModelRegistry& registry) {
    return validate_required_models(paths, registry.dit_count(), registry.te_count(), registry.vae_count());
}

} // namespace cmoss::server
