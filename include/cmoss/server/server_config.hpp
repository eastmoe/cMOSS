#pragma once

#include "cmoss/core/status.hpp"
#include "cmoss/server/model_registry.hpp"

#include <string>

namespace cmoss::server {

struct ServerConfig {
    std::string config_path;
    std::string host = "127.0.0.1";
    int port = 8189;
    bool auto_open = false;
    bool keep_dit_on_gpu = true;
    double vram_budget_gb = 0.0;
    ServerPathsConfig paths;
};

// Loads configuration from `ini_path` if it exists; otherwise generates a
// clean commented `config.ini` template and returns it with `out_created = true`.
Result<ServerConfig> load_or_create_server_ini(
    const std::string& ini_path,
    bool& out_created,
    const std::string& base_dir_for_relative = "");

} // namespace cmoss::server
