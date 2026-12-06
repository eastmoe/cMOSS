#include <httplib/httplib.h>

#include "cmoss/core/logger.hpp"
#include "cmoss/core/version.hpp"
#include "cmoss/ops/dispatcher.hpp"
#include "cmoss/server/browser_launcher.hpp"
#include "cmoss/server/embedded_assets.hpp"
#include "cmoss/server/gallery_store.hpp"
#include "cmoss/server/http_server.hpp"
#include "cmoss/server/job_manager.hpp"
#include "cmoss/server/model_registry.hpp"
#include "cmoss/server/server_config.hpp"

#include <windows.h>
#include <shellapi.h>
#include <conio.h>

#include <atomic>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

cmoss::server::HttpServer* g_server = nullptr;
cmoss::server::JobManager* g_jobs = nullptr;
std::atomic<bool> g_stop_requested{false};
std::atomic<bool> g_restart_requested{false};

std::string wide_to_utf8(const wchar_t* wstr) {
    if (!wstr || !*wstr) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

std::vector<std::string> get_utf8_args() {
    int argc = 0;
    LPWSTR* argv_w = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> args;
    if (argv_w) {
        args.reserve(static_cast<size_t>(argc));
        for (int i = 0; i < argc; ++i) {
            args.push_back(wide_to_utf8(argv_w[i]));
        }
        LocalFree(argv_w);
    }
    return args;
}

BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_stop_requested.store(true);
        if (g_jobs) g_jobs->shutdown();
        if (g_server) g_server->stop();
        return TRUE;
    }
    return FALSE;
}

void print_usage() {
    std::cout << "cMOSS Liquid Glass Server v" << cmoss::kVersion << "\n"
              << "Usage: cmoss [options]\n"
              << "  --config <path>      INI config path (default: ./config.ini)\n"
              << "  --host <addr>        Override bind address\n"
              << "  --port <port>        Override listen port\n"
              << "  --dit-dir <dir>      Override diffusion models directory\n"
              << "  --te-path <path>     Override default text encoder path/directory\n"
              << "  --vae-path <path>    Override default VAE path/directory\n"
              << "  --lora-dir <dir>     Override LoRA directory\n"
              << "  --output-dir <dir>   Override output PNG directory\n"
              << "  --web-dir <dir>      Optional disk web/ override for development\n"
              << "  --open               Open WebUI in default browser on startup (overrides config)\n"
              << "  --no-open            Do not open WebUI in default browser on startup\n"
              << "  --help               Show this help\n";
}

std::string get_cwd_utf8() {
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::current_path(ec);
    if (ec) return {};
    const std::u8string u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

void wait_for_any_key() {
    DWORD mode = 0;
    HANDLE h_in = GetStdHandle(STD_INPUT_HANDLE);
    if (h_in != INVALID_HANDLE_VALUE && h_in != nullptr && GetConsoleMode(h_in, &mode)) {
        const int ch = _getch();
        if (ch == 0 || ch == 0xE0) {
            (void)_getch();
        }
        std::cout << "\n" << std::flush;
    } else {
        (void)std::cin.get();
    }
}

} // namespace

int main() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    const std::vector<std::string> args = get_utf8_args();

    const std::string cwd = get_cwd_utf8();
    std::string config_path = cwd.empty() ? "config.ini" : (cwd + "\\config.ini");

    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--help" || args[i] == "-h") {
            print_usage();
            return 0;
        } else if (args[i] == "--config" && i + 1 < args.size()) {
            config_path = args[++i];
        }
    }

    std::string base_dir_for_relative = cwd;
    {
        const std::filesystem::path cfg_p(std::u8string(config_path.begin(), config_path.end()));
        if (cfg_p.has_parent_path()) {
            const std::u8string u8 = cfg_p.parent_path().u8string();
            base_dir_for_relative.assign(u8.begin(), u8.end());
        }
    }

    bool ini_created = false;
    auto cfg_res = cmoss::server::load_or_create_server_ini(config_path, ini_created, base_dir_for_relative);
    if (!cfg_res.ok()) {
        std::cerr << "Failed to load/create INI config (" << config_path << "): "
                  << cfg_res.status().to_string() << "\n";
        return 1;
    }

    if (ini_created) {
        std::cout << "已创建配置文件模板: " << cfg_res.value().config_path << "\n"
                  << "请根据实际情况修改配置文件后，重新运行 cmoss.exe。\n"
                  << "按任意键退出..." << std::flush;
        wait_for_any_key();
        return 0;
    }

    cmoss::server::ServerConfig srv_cfg = std::move(cfg_res).value();
    std::string host = srv_cfg.host;
    int port = srv_cfg.port;
    bool auto_open = srv_cfg.auto_open;
    cmoss::server::ServerPathsConfig paths = srv_cfg.paths;

    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--config" && i + 1 < args.size()) {
            ++i;
        } else if (args[i] == "--host" && i + 1 < args.size()) {
            host = args[++i];
        } else if (args[i] == "--port" && i + 1 < args.size()) {
            const std::string port_str = args[++i];
            try {
                size_t parsed = 0;
                const int p = std::stoi(port_str, &parsed);
                if (parsed != port_str.size() || p < 1 || p > 65535) {
                    std::cerr << "Invalid --port value (must be 1-65535): " << port_str << "\n";
                    return 1;
                }
                port = p;
            } catch (...) {
                std::cerr << "Invalid --port value: " << port_str << "\n";
                return 1;
            }
        } else if (args[i] == "--dit-dir" && i + 1 < args.size()) {
            paths.dit_dir = args[++i];
        } else if (args[i] == "--te-path" && i + 1 < args.size()) {
            const std::string p = args[++i];
            std::error_code ec;
            std::filesystem::path fsp(std::u8string(p.begin(), p.end()));
            if (std::filesystem::is_directory(fsp, ec)) {
                paths.te_dir = p;
            } else {
                paths.default_te_path = p;
                const std::u8string parent_u8 = fsp.parent_path().u8string();
                paths.te_dir.assign(parent_u8.begin(), parent_u8.end());
            }
        } else if (args[i] == "--vae-path" && i + 1 < args.size()) {
            const std::string p = args[++i];
            std::error_code ec;
            std::filesystem::path fsp(std::u8string(p.begin(), p.end()));
            if (std::filesystem::is_directory(fsp, ec)) {
                paths.vae_dir = p;
            } else {
                paths.default_vae_path = p;
                const std::u8string parent_u8 = fsp.parent_path().u8string();
                paths.vae_dir.assign(parent_u8.begin(), parent_u8.end());
            }
        } else if (args[i] == "--lora-dir" && i + 1 < args.size()) {
            paths.lora_dir = args[++i];
        } else if (args[i] == "--output-dir" && i + 1 < args.size()) {
            paths.output_dir = args[++i];
        } else if (args[i] == "--web-dir" && i + 1 < args.size()) {
            paths.web_dir_override = args[++i];
        } else if (args[i] == "--open") {
            auto_open = true;
        } else if (args[i] == "--no-open") {
            auto_open = false;
        }
    }

    cmoss::server::ModelRegistry registry(paths);
    const cmoss::Status model_check = cmoss::server::validate_required_models(paths, registry);
    if (!model_check.ok()) {
        std::cerr << model_check.message() << "\n"
                  << "请检查配置文件: " << srv_cfg.config_path << "\n";
        return 1;
    }

    auto disp_res = cmoss::SMDispatcher::create(0);
    if (!disp_res.ok()) {
        std::cerr << "Warning: GPU dispatcher init failed: " << disp_res.status().to_string() << "\n";
    }

    cmoss::server::GalleryStore gallery(paths.output_dir);
    cmoss::server::JobManager jobs(gallery, srv_cfg.keep_dit_on_gpu, srv_cfg.vram_budget_gb);
    cmoss::server::EmbeddedAssets assets(paths.web_dir_override);

    cmoss::server::SystemControlCallbacks sys_ctrl;
    sys_ctrl.host = host;
    sys_ctrl.port = port;
    sys_ctrl.config_path = srv_cfg.config_path;
    sys_ctrl.auto_open = auto_open;
    sys_ctrl.on_restart = [&]() {
        g_restart_requested.store(true);
        g_stop_requested.store(true);
        jobs.shutdown();
        if (g_server) g_server->stop();
    };
    sys_ctrl.on_shutdown = [&]() {
        g_stop_requested.store(true);
        jobs.shutdown();
        if (g_server) g_server->stop();
    };

    cmoss::server::HttpServer server(registry, gallery, jobs, assets, sys_ctrl);

    g_server = &server;
    g_jobs = &jobs;
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);

    const std::string listen_url = cmoss::server::format_http_url(host, port);
    const std::string browser_url = cmoss::server::build_browser_url(host, port);
    std::cout << "====================================================\n"
              << "  cMOSS Liquid Glass Server v" << cmoss::kVersion << "\n"
              << "  URL:         " << listen_url << "\n";
    if (browser_url != listen_url) {
        std::cout << "  Browser URL: " << browser_url << "\n";
    }
    std::cout << "  Config INI:  " << srv_cfg.config_path << "\n"
              << "  Web Assets:  " << (assets.has_disk_override() ? ("Disk: " + assets.disk_override_dir()) : "Embedded RT_RCDATA") << "\n"
              << "  DiT Models:  " << registry.dit_count() << " (" << paths.dit_dir << ")\n"
              << "  TE Models:   " << registry.te_count() << " (" << paths.te_dir << ")\n"
              << "  VAE Models:  " << registry.vae_count() << " (" << paths.vae_dir << ")\n"
              << "  LoRA Models: " << registry.lora_count() << " (" << paths.lora_dir << ")\n"
              << "  Outputs Dir: " << paths.output_dir << "\n"
              << "====================================================\n"
              << "Press Ctrl+C to stop.\n" << std::flush;

    std::function<void()> on_ready;
    if (auto_open) {
        on_ready = [browser_url]() {
            std::cout << "Opening WebUI in default browser: " << browser_url << "\n" << std::flush;
            std::string err;
            if (!cmoss::server::open_in_default_browser(browser_url, &err)) {
                std::cerr << "Warning: failed to open browser (" << browser_url << "): " << err << "\n" << std::flush;
            }
        };
    }

    if (!server.listen_blocking(host, port, std::move(on_ready)) && !g_stop_requested.load()) {
        std::cerr << "Failed to bind HTTP server on " << listen_url << "\n";
        jobs.shutdown();
        return 1;
    }

    jobs.shutdown();

    if (g_restart_requested.load()) {
        wchar_t exe_path[MAX_PATH]{};
        const DWORD exe_len = GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
        if (exe_len > 0 && exe_len < MAX_PATH) {
            const std::wstring cmdline = cmoss::server::build_restart_command_line(args, exe_path);
            STARTUPINFOW si{};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi{};
            std::vector<wchar_t> cmd_buf(cmdline.begin(), cmdline.end());
            cmd_buf.push_back(L'\0');
            if (CreateProcessW(exe_path, cmd_buf.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
            }
        }
    }

    return 0;
}
