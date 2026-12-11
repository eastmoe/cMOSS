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
#include "cmoss/server/tray_app.hpp"

#include <windows.h>
#include <shellapi.h>
#include <conio.h>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

cmoss::server::TrayApp* g_tray = nullptr;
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

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (needed <= 1) return {};
    std::wstring out(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), needed);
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

void show_message_box(const std::string& title, const std::string& msg, UINT icon_flags) {
    const std::wstring wtitle = utf8_to_wide(title);
    const std::wstring wmsg = utf8_to_wide(msg);
    MessageBoxW(nullptr, wmsg.c_str(), wtitle.c_str(), MB_OK | icon_flags);
}

bool has_valid_std_handle(DWORD std_id) {
    HANDLE h = GetStdHandle(std_id);
    return h != nullptr && h != INVALID_HANDLE_VALUE && GetFileType(h) != FILE_TYPE_UNKNOWN;
}

void attach_or_alloc_console(bool alloc_if_missing) {
    if (GetConsoleWindow() == nullptr) {
        if (!AttachConsole(ATTACH_PARENT_PROCESS)) {
            if (!alloc_if_missing || !AllocConsole()) {
                return;
            }
        }
    }
    FILE* dummy = nullptr;
    if (!has_valid_std_handle(STD_OUTPUT_HANDLE)) {
        freopen_s(&dummy, "CONOUT$", "w", stdout);
    }
    if (!has_valid_std_handle(STD_ERROR_HANDLE)) {
        freopen_s(&dummy, "CONOUT$", "w", stderr);
    }
    if (!has_valid_std_handle(STD_INPUT_HANDLE)) {
        freopen_s(&dummy, "CONIN$", "r", stdin);
    }
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
}

BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_stop_requested.store(true);
        if (g_tray) g_tray->request_exit();
        return TRUE;
    }
    return FALSE;
}

std::string build_usage_text() {
    std::ostringstream oss;
    oss << "cMOSS Liquid Glass Server v" << cmoss::kVersion << "\n"
        << "Usage: cmoss [options]\n"
        << "  --config <path>      INI config path (default: ./config.ini)\n"
        << "  --host <addr>        Override bind address\n"
        << "  --port <port>        Override listen port\n"
        << "  --dit-dir <dir>      Override diffusion models directory\n"
        << "  --te-path <path>     Override default text encoder path/directory\n"
        << "  --vae-path <path>    Override default VAE path/directory\n"
        << "  --lora-dir <dir>        Override LoRA directory\n"
        << "  --edit-lora-dir <dir>   Override Edit LoRA directory\n"
        << "  --edit-lora-path <path> Override default Edit LoRA path/directory\n"
        << "  --output-dir <dir>   Override output PNG directory\n"
        << "  --web-dir <dir>      Optional disk web/ override for development\n"
        << "  --open               Open WebUI in default browser on startup (overrides config)\n"
        << "  --no-open            Do not open WebUI in default browser on startup\n"
        << "  --console            Attach/allocate a console window alongside the tray icon\n"
        << "  --help               Show this help\n";
    return oss.str();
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

struct MutexGuard {
    HANDLE handle = nullptr;
    ~MutexGuard() { close(); }
    void close() {
        if (handle) {
            CloseHandle(handle);
            handle = nullptr;
        }
    }
};

} // namespace

int main() {
    const std::vector<std::string> args = get_utf8_args();

    bool use_console = false;
    bool show_help = false;
    bool explicit_no_open = false;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--console") {
            use_console = true;
        } else if (args[i] == "--help" || args[i] == "-h") {
            show_help = true;
        } else if (args[i] == "--no-open") {
            explicit_no_open = true;
        }
    }

    if (use_console) {
        attach_or_alloc_console(true);
    }

    if (show_help) {
        const std::string usage = build_usage_text();
        if (use_console || has_valid_std_handle(STD_OUTPUT_HANDLE) || AttachConsole(ATTACH_PARENT_PROCESS)) {
            if (!has_valid_std_handle(STD_OUTPUT_HANDLE)) {
                FILE* dummy = nullptr;
                freopen_s(&dummy, "CONOUT$", "w", stdout);
            }
            SetConsoleOutputCP(CP_UTF8);
            std::cout << usage << std::flush;
        } else {
            show_message_box("cMOSS 帮助", usage, MB_ICONINFORMATION);
        }
        return 0;
    }

    const std::string cwd = get_cwd_utf8();
    std::string config_path = cwd.empty() ? "config.ini" : (cwd + "\\config.ini");

    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--config" && i + 1 < args.size()) {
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
        const std::string err = "加载或创建配置文件失败 (" + config_path + "):\n" + cfg_res.status().to_string();
        std::cerr << err << "\n";
        if (!use_console) {
            show_message_box("cMOSS 启动失败", err, MB_ICONERROR);
        }
        return 1;
    }

    if (ini_created) {
        const std::string msg =
            "已创建配置文件模板:\n" + cfg_res.value().config_path + "\n\n"
            "请根据实际情况修改配置文件后，重新运行 cmoss.exe。";
        if (use_console) {
            std::cout << msg << "\n按任意键退出..." << std::flush;
            wait_for_any_key();
        } else {
            show_message_box("cMOSS 首次运行提示", msg, MB_ICONINFORMATION);
        }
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
                    const std::string err = "无效的 --port 参数（必须为 1-65535）: " + port_str;
                    std::cerr << err << "\n";
                    if (!use_console) show_message_box("cMOSS 参数错误", err, MB_ICONERROR);
                    return 1;
                }
                port = p;
            } catch (...) {
                const std::string err = "无效的 --port 参数: " + port_str;
                std::cerr << err << "\n";
                if (!use_console) show_message_box("cMOSS 参数错误", err, MB_ICONERROR);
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
        } else if (args[i] == "--edit-lora-dir" && i + 1 < args.size()) {
            paths.edit_lora_dir = args[++i];
        } else if (args[i] == "--edit-lora-path" && i + 1 < args.size()) {
            const std::string p = args[++i];
            std::error_code ec;
            std::filesystem::path fsp(std::u8string(p.begin(), p.end()));
            if (std::filesystem::is_directory(fsp, ec)) {
                paths.edit_lora_dir = p;
            } else {
                paths.default_edit_lora_path = p;
            }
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

    const std::string listen_url = cmoss::server::format_http_url(host, port);
    const std::string browser_url = cmoss::server::build_browser_url(host, port);

    MutexGuard instance_mutex;
    {
        const std::wstring mutex_name = L"Local\\cMOSS_Server_Port_" + std::to_wstring(port);
        instance_mutex.handle = CreateMutexW(nullptr, FALSE, mutex_name.c_str());
        if (instance_mutex.handle && GetLastError() == ERROR_ALREADY_EXISTS) {
            if (!explicit_no_open) {
                std::string err;
                cmoss::server::open_in_default_browser(browser_url, &err);
            }
            return 0;
        }
    }

    cmoss::server::ModelRegistry registry(paths);
    const cmoss::Status model_check = cmoss::server::validate_required_models(paths, registry);
    if (!model_check.ok()) {
        const std::string err = model_check.message() + "\n\n请检查配置文件: " + srv_cfg.config_path;
        std::cerr << err << "\n";
        if (!use_console) {
            show_message_box("cMOSS 启动失败", err, MB_ICONERROR);
        }
        return 1;
    }

    cmoss::server::TrayAppConfig tray_cfg;
    tray_cfg.version = cmoss::kVersion;
    tray_cfg.browser_url = browser_url;
    tray_cfg.listen_url = listen_url;
    tray_cfg.on_open_webui = [browser_url]() {
        std::string err;
        if (!cmoss::server::open_in_default_browser(browser_url, &err)) {
            CMOSS_LOG_WARN("Failed to open WebUI in browser (", browser_url, "): ", err);
        }
    };
    tray_cfg.on_exit = []() {
        g_stop_requested.store(true);
    };

    cmoss::server::TrayApp tray(std::move(tray_cfg));
    g_tray = &tray;

    cmoss::Logger::instance().set_sink([&tray](std::string_view line) {
        tray.append_log(line);
    });
    cmoss::Logger::instance().set_progress_sink([&tray](std::string_view line) {
        tray.set_progress(line);
    });

    auto clear_logger_sinks = []() {
        cmoss::Logger::instance().set_sink(nullptr);
        cmoss::Logger::instance().set_progress_sink(nullptr);
    };

    auto disp_res = cmoss::SMDispatcher::create(0);
    if (!disp_res.ok()) {
        CMOSS_LOG_WARN("GPU dispatcher init failed: ", disp_res.status().to_string());
    }

    cmoss::server::GalleryStore gallery(paths.output_dir);
    cmoss::server::JobManager jobs(gallery, srv_cfg.keep_dit_on_gpu, srv_cfg.vram_budget_gb,
                                  srv_cfg.ram_unique, srv_cfg.tea_cache);
    cmoss::server::EmbeddedAssets assets(paths.web_dir_override);

    cmoss::server::SystemControlCallbacks sys_ctrl;
    sys_ctrl.host = host;
    sys_ctrl.port = port;
    sys_ctrl.config_path = srv_cfg.config_path;
    sys_ctrl.auto_open = auto_open;
    sys_ctrl.ai_polish = srv_cfg.ai_polish;
    sys_ctrl.on_restart = [&]() {
        g_restart_requested.store(true);
        g_stop_requested.store(true);
        if (g_tray) g_tray->request_exit();
    };
    sys_ctrl.on_shutdown = [&]() {
        g_stop_requested.store(true);
        if (g_tray) g_tray->request_exit();
    };

    cmoss::server::HttpServer server(registry, gallery, jobs, assets, sys_ctrl);
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);

    {
        std::ostringstream banner;
        banner << "====================================================\n"
               << "  cMOSS Liquid Glass Server v" << cmoss::kVersion << "\n"
               << "  URL:         " << listen_url << "\n";
        if (browser_url != listen_url) {
            banner << "  Browser URL: " << browser_url << "\n";
        }
        banner << "  Config INI:  " << srv_cfg.config_path << "\n"
               << "  Web Assets:  " << (assets.has_disk_override() ? ("Disk: " + assets.disk_override_dir()) : "Embedded RT_RCDATA") << "\n"
               << "  DiT Models:  " << registry.dit_count() << " (" << paths.dit_dir << ")\n"
               << "  TE Models:   " << registry.te_count() << " (" << paths.te_dir << ")\n"
               << "  VAE Models:  " << registry.vae_count() << " (" << paths.vae_dir << ")\n"
               << "  LoRA Models: " << registry.lora_count() << " (" << paths.lora_dir << ")\n"
               << "  Outputs Dir: " << paths.output_dir << "\n"
               << "  AI Polish:   " << (srv_cfg.ai_polish.enabled ? ("Enabled (" + srv_cfg.ai_polish.model + ")") : "Disabled") << "\n"
               << "====================================================";
        cmoss::Logger::instance().log_raw(banner.str());
    }

    if (server.bind_and_listen_async(host, port) <= 0) {
        const std::string err = "无法绑定 HTTP 服务端口: " + listen_url + "\n请检查端口是否被占用。";
        CMOSS_LOG_ERROR(err);
        clear_logger_sinks();
        g_tray = nullptr;
        jobs.shutdown();
        if (!use_console) {
            show_message_box("cMOSS 启动失败", err, MB_ICONERROR);
        }
        return 1;
    }

    if (!tray.start()) {
        const std::string err = "初始化系统托盘图标失败。";
        CMOSS_LOG_ERROR(err);
        clear_logger_sinks();
        g_tray = nullptr;
        server.stop();
        jobs.shutdown();
        if (!use_console) {
            show_message_box("cMOSS 启动失败", err, MB_ICONERROR);
        }
        return 1;
    }

    if (auto_open) {
        CMOSS_LOG_INFO("Opening WebUI in default browser: ", browser_url);
        std::string err;
        if (!cmoss::server::open_in_default_browser(browser_url, &err)) {
            CMOSS_LOG_WARN("Failed to open browser (", browser_url, "): ", err);
        }
    }

    (void)tray.run();

    tray.shutdown();
    g_tray = nullptr;
    server.stop();
    jobs.shutdown();
    clear_logger_sinks();
    instance_mutex.close();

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
