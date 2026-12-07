#pragma once

#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace cmoss::server {

struct TrayAppConfig {
    std::string version;
    std::string browser_url;
    std::string listen_url;
    std::function<void()> on_open_webui;
    std::function<void()> on_exit;
};

class TrayApp {
public:
    explicit TrayApp(TrayAppConfig cfg);
    ~TrayApp();

    TrayApp(const TrayApp&) = delete;
    TrayApp& operator=(const TrayApp&) = delete;
    TrayApp(TrayApp&&) = delete;
    TrayApp& operator=(TrayApp&&) = delete;

    bool start();
    int run();
    void shutdown();

    void request_exit();
    void show_logs();
    void append_log(std::string_view utf8_line);
    void set_progress(std::string_view utf8_line);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cmoss::server
