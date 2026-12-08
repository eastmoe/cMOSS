#pragma once

#include "cmoss/server/ai_polish_client.hpp"
#include "cmoss/server/embedded_assets.hpp"
#include "cmoss/server/gallery_store.hpp"
#include "cmoss/server/job_manager.hpp"
#include "cmoss/server/model_registry.hpp"

#include <functional>
#include <memory>
#include <string>

namespace cmoss::server {

struct SystemControlCallbacks {
    std::function<void()> on_restart;
    std::function<void()> on_shutdown;
    std::string host = "127.0.0.1";
    int port = 0;
    std::string config_path;
    bool auto_open = false;
    AiPolishConfig ai_polish;
};

class HttpServer {
public:
    HttpServer(
        ModelRegistry& registry,
        GalleryStore& gallery,
        JobManager& jobs,
        EmbeddedAssets& assets,
        SystemControlCallbacks sys_ctrl = {});
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Binds to an ephemeral port (port == 0) or specified port and starts listening.
    int bind_and_listen_async(const std::string& host, int port);
    bool listen_blocking(const std::string& host, int port, std::function<void()> on_ready = {});
    void stop();

    int bound_port() const { return bound_port_; }
    bool is_running() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int bound_port_ = 0;
};

} // namespace cmoss::server
