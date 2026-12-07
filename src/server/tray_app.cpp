#include "cmoss/server/tray_app.hpp"
#include "cmoss/server/resource_ids.hpp"

#include <windows.h>
#include <shellapi.h>

#include <algorithm>
#include <atomic>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace cmoss::server {

namespace {

constexpr UINT WM_APP_TRAY = WM_APP + 1;
constexpr UINT WM_APP_QUIT = WM_APP + 2;
constexpr UINT WM_APP_LOG_UPDATE = WM_APP + 3;
constexpr UINT WM_APP_PROGRESS_UPDATE = WM_APP + 4;

constexpr UINT ID_TRAY_OPEN_WEBUI = 1001;
constexpr UINT ID_TRAY_SHOW_LOGS = 1002;
constexpr UINT ID_TRAY_EXIT = 1003;

constexpr int IDC_URL_LABEL = 2001;
constexpr int IDC_BTN_OPEN_WEBUI = 2002;
constexpr int IDC_BTN_COPY_LOGS = 2003;
constexpr int IDC_BTN_CLEAR_LOGS = 2004;
constexpr int IDC_LOG_EDIT = 2005;
constexpr int IDC_STATUS_LABEL = 2006;

constexpr wchar_t kTrayHostClass[] = L"cMOSS_TrayHostWindow";
constexpr wchar_t kLogViewerClass[] = L"cMOSS_LogViewerWindow";
constexpr wchar_t kIdleStatusText[] = L"就绪 · 关闭此窗口仅隐藏日志，程序将继续在系统托盘后台运行";

constexpr size_t kMaxLogLines = 3000;
constexpr size_t kMaxLogChars = 512 * 1024;

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

UINT get_window_dpi(HWND hwnd) {
    using GetDpiForWindowFn = UINT(WINAPI*)(HWND);
    static const auto fn = reinterpret_cast<GetDpiForWindowFn>(
        GetProcAddress(GetModuleHandleW(L"user32.dll"), "GetDpiForWindow"));
    if (fn && hwnd) {
        const UINT dpi = fn(hwnd);
        if (dpi > 0) return dpi;
    }
    HDC hdc = GetDC(hwnd);
    UINT dpi = 96;
    if (hdc) {
        dpi = static_cast<UINT>(GetDeviceCaps(hdc, LOGPIXELSX));
        ReleaseDC(hwnd, hdc);
    }
    return dpi > 0 ? dpi : 96;
}

int scale_dpi(int value, UINT dpi) {
    return MulDiv(value, static_cast<int>(dpi), 96);
}

void copy_wstring_trunc(wchar_t* dst, size_t dst_cap, const std::wstring& src) {
    if (!dst || dst_cap == 0) return;
    const size_t n = std::min(src.size(), dst_cap - 1);
    if (n > 0) {
        wmemcpy(dst, src.data(), n);
    }
    dst[n] = L'\0';
}

bool is_edit_near_bottom(HWND edit_hwnd) {
    SCROLLINFO si{};
    si.cbSize = sizeof(si);
    si.fMask = SIF_RANGE | SIF_PAGE | SIF_POS;
    if (!GetScrollInfo(edit_hwnd, SB_VERT, &si)) {
        return true;
    }
    if (si.nMax <= 0 || static_cast<int>(si.nPage) >= si.nMax) {
        return true;
    }
    return (si.nPos + static_cast<int>(si.nPage)) >= (si.nMax - 2);
}

void scroll_edit_to_bottom(HWND edit_hwnd) {
    const int len = GetWindowTextLengthW(edit_hwnd);
    SendMessageW(edit_hwnd, EM_SETSEL, static_cast<WPARAM>(len), static_cast<LPARAM>(len));
    SendMessageW(edit_hwnd, EM_SCROLLCARET, 0, 0);
}

} // namespace

struct TrayApp::Impl {
    TrayAppConfig cfg;
    HINSTANCE hinst = nullptr;
    UINT taskbar_created_msg = 0;

    std::atomic<HWND> tray_hwnd{nullptr};
    HWND log_hwnd = nullptr;
    HWND url_label = nullptr;
    HWND btn_open = nullptr;
    HWND btn_copy = nullptr;
    HWND btn_clear = nullptr;
    HWND log_edit = nullptr;
    HWND status_label = nullptr;

    HICON icon_small = nullptr;
    HICON icon_big = nullptr;
    HFONT ui_font = nullptr;
    HFONT mono_font = nullptr;
    HBRUSH edit_bg_brush = nullptr;

    UINT current_dpi = 96;
    bool tray_added = false;
    std::atomic<bool> log_visible{false};
    std::atomic<bool> shutting_down{false};
    std::atomic<bool> exit_triggered{false};

    std::mutex log_mutex;
    std::deque<std::wstring> lines;
    size_t total_chars = 0;
    std::vector<std::wstring> pending_append;
    bool need_full_resync = false;
    std::wstring progress_text;
    std::atomic<bool> log_update_posted{false};
    std::atomic<bool> progress_update_posted{false};

    explicit Impl(TrayAppConfig c) : cfg(std::move(c)) {
        hinst = GetModuleHandleW(nullptr);
    }

    ~Impl() {
        cleanup_all();
    }

    void trigger_exit_callback_once() {
        if (!exit_triggered.exchange(true, std::memory_order_acq_rel)) {
            if (cfg.on_exit) {
                cfg.on_exit();
            }
        }
    }

    void add_or_update_tray_icon() {
        HWND hwnd = tray_hwnd.load(std::memory_order_acquire);
        if (!hwnd) return;

        NOTIFYICONDATAW nid{};
        nid.cbSize = sizeof(nid);
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = WM_APP_TRAY;
        nid.hIcon = icon_small ? icon_small : LoadIconW(nullptr, reinterpret_cast<LPCWSTR>(IDI_APPLICATION));

        const std::wstring tip = L"cMOSS v" + utf8_to_wide(cfg.version) + L" - " + utf8_to_wide(cfg.browser_url);
        copy_wstring_trunc(nid.szTip, ARRAYSIZE(nid.szTip), tip);

        if (Shell_NotifyIconW(NIM_ADD, &nid)) {
            tray_added = true;
            nid.uVersion = NOTIFYICON_VERSION_4;
            Shell_NotifyIconW(NIM_SETVERSION, &nid);
        }
    }

    void remove_tray_icon() {
        if (!tray_added) return;
        HWND hwnd = tray_hwnd.load(std::memory_order_acquire);
        if (hwnd) {
            NOTIFYICONDATAW nid{};
            nid.cbSize = sizeof(nid);
            nid.hWnd = hwnd;
            nid.uID = 1;
            Shell_NotifyIconW(NIM_DELETE, &nid);
        }
        tray_added = false;
    }

    void recreate_fonts(UINT dpi) {
        current_dpi = dpi;
        if (ui_font) {
            DeleteObject(ui_font);
            ui_font = nullptr;
        }
        if (mono_font) {
            DeleteObject(mono_font);
            mono_font = nullptr;
        }

        ui_font = CreateFontW(
            -scale_dpi(13, dpi), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
            DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        mono_font = CreateFontW(
            -scale_dpi(13, dpi), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
            FIXED_PITCH | FF_MODERN, L"Consolas");

        if (url_label && ui_font) SendMessageW(url_label, WM_SETFONT, reinterpret_cast<WPARAM>(ui_font), TRUE);
        if (btn_open && ui_font) SendMessageW(btn_open, WM_SETFONT, reinterpret_cast<WPARAM>(ui_font), TRUE);
        if (btn_copy && ui_font) SendMessageW(btn_copy, WM_SETFONT, reinterpret_cast<WPARAM>(ui_font), TRUE);
        if (btn_clear && ui_font) SendMessageW(btn_clear, WM_SETFONT, reinterpret_cast<WPARAM>(ui_font), TRUE);
        if (log_edit && mono_font) SendMessageW(log_edit, WM_SETFONT, reinterpret_cast<WPARAM>(mono_font), TRUE);
        if (status_label && mono_font) SendMessageW(status_label, WM_SETFONT, reinterpret_cast<WPARAM>(mono_font), TRUE);
    }

    void layout_log_window() {
        if (!log_hwnd) return;
        RECT rc{};
        if (!GetClientRect(log_hwnd, &rc)) return;

        const int w = rc.right - rc.left;
        const int h = rc.bottom - rc.top;
        const int pad = scale_dpi(12, current_dpi);
        const int gap = scale_dpi(8, current_dpi);
        const int btn_h = scale_dpi(28, current_dpi);
        const int btn_w_open = scale_dpi(96, current_dpi);
        const int btn_w_copy = scale_dpi(88, current_dpi);
        const int btn_w_clear = scale_dpi(68, current_dpi);
        const int status_h = scale_dpi(20, current_dpi);

        const int btns_total_w = btn_w_open + gap + btn_w_copy + gap + btn_w_clear;
        const int url_w = std::max(scale_dpi(120, current_dpi), w - pad * 2 - btns_total_w - gap);
        const int label_y = pad + scale_dpi(4, current_dpi);

        if (url_label) {
            MoveWindow(url_label, pad, label_y, url_w, btn_h - scale_dpi(4, current_dpi), TRUE);
        }

        int bx = std::max(pad, w - pad - btns_total_w);
        if (btn_open) {
            MoveWindow(btn_open, bx, pad, btn_w_open, btn_h, TRUE);
            bx += btn_w_open + gap;
        }
        if (btn_copy) {
            MoveWindow(btn_copy, bx, pad, btn_w_copy, btn_h, TRUE);
            bx += btn_w_copy + gap;
        }
        if (btn_clear) {
            MoveWindow(btn_clear, bx, pad, btn_w_clear, btn_h, TRUE);
        }

        const int edit_y = pad + btn_h + gap;
        const int status_y = std::max(edit_y + scale_dpi(40, current_dpi), h - pad - status_h);
        const int edit_h = std::max(scale_dpi(40, current_dpi), status_y - gap - edit_y);
        const int content_w = std::max(scale_dpi(100, current_dpi), w - pad * 2);

        if (log_edit) {
            MoveWindow(log_edit, pad, edit_y, content_w, edit_h, TRUE);
        }
        if (status_label) {
            MoveWindow(status_label, pad, status_y, content_w, status_h, TRUE);
        }
    }

    std::wstring build_full_log_text_locked() const {
        std::wstring text;
        text.reserve(total_chars + lines.size() * 2);
        for (size_t i = 0; i < lines.size(); ++i) {
            if (i > 0) text.append(L"\r\n");
            text.append(lines[i]);
        }
        return text;
    }

    void sync_log_edit_full() {
        if (!log_edit) return;
        std::wstring full_text;
        {
            std::lock_guard<std::mutex> lock(log_mutex);
            full_text = build_full_log_text_locked();
            pending_append.clear();
            need_full_resync = false;
        }
        SetWindowTextW(log_edit, full_text.c_str());
        scroll_edit_to_bottom(log_edit);
    }

    void flush_log_updates() {
        if (!log_edit || !log_visible.load(std::memory_order_acquire)) {
            log_update_posted.store(false, std::memory_order_release);
            return;
        }

        bool full_resync = false;
        std::vector<std::wstring> batch;
        std::wstring full_text;
        {
            std::lock_guard<std::mutex> lock(log_mutex);
            log_update_posted.store(false, std::memory_order_release);
            if (need_full_resync) {
                full_resync = true;
                full_text = build_full_log_text_locked();
                pending_append.clear();
                need_full_resync = false;
            } else {
                batch.swap(pending_append);
            }
        }

        if (full_resync) {
            const bool stick = is_edit_near_bottom(log_edit);
            SetWindowTextW(log_edit, full_text.c_str());
            if (stick) scroll_edit_to_bottom(log_edit);
            return;
        }

        if (batch.empty()) return;

        const bool stick = is_edit_near_bottom(log_edit);
        const int existing_len = GetWindowTextLengthW(log_edit);
        std::wstring chunk;
        for (size_t i = 0; i < batch.size(); ++i) {
            if (existing_len > 0 || i > 0) {
                chunk.append(L"\r\n");
            }
            chunk.append(batch[i]);
        }

        SendMessageW(log_edit, EM_SETSEL, static_cast<WPARAM>(existing_len), static_cast<LPARAM>(existing_len));
        SendMessageW(log_edit, EM_REPLACESEL, FALSE, reinterpret_cast<LPARAM>(chunk.c_str()));
        if (stick) {
            scroll_edit_to_bottom(log_edit);
        }
    }

    void flush_progress_update() {
        if (!status_label) {
            progress_update_posted.store(false, std::memory_order_release);
            return;
        }
        std::wstring text;
        {
            std::lock_guard<std::mutex> lock(log_mutex);
            progress_update_posted.store(false, std::memory_order_release);
            text = progress_text;
        }
        SetWindowTextW(status_label, text.empty() ? kIdleStatusText : text.c_str());
    }

    void copy_logs_to_clipboard() {
        std::wstring text;
        {
            std::lock_guard<std::mutex> lock(log_mutex);
            text = build_full_log_text_locked();
        }
        if (text.empty()) return;

        if (!OpenClipboard(log_hwnd)) return;
        EmptyClipboard();
        const size_t bytes = (text.size() + 1) * sizeof(wchar_t);
        HGLOBAL hmem = GlobalAlloc(GMEM_MOVEABLE, bytes);
        if (hmem) {
            void* ptr = GlobalLock(hmem);
            if (ptr) {
                memcpy(ptr, text.c_str(), bytes);
                GlobalUnlock(hmem);
                if (!SetClipboardData(CF_UNICODETEXT, hmem)) {
                    GlobalFree(hmem);
                }
            } else {
                GlobalFree(hmem);
            }
        }
        CloseClipboard();
    }

    void clear_logs() {
        {
            std::lock_guard<std::mutex> lock(log_mutex);
            lines.clear();
            total_chars = 0;
            pending_append.clear();
            need_full_resync = false;
        }
        if (log_edit) {
            SetWindowTextW(log_edit, L"");
        }
    }

    void show_log_window() {
        if (!log_hwnd) return;
        log_visible.store(true, std::memory_order_release);
        sync_log_edit_full();
        flush_progress_update();
        if (IsIconic(log_hwnd)) {
            ShowWindow(log_hwnd, SW_RESTORE);
        } else {
            ShowWindow(log_hwnd, SW_SHOW);
        }
        SetForegroundWindow(log_hwnd);
    }

    void hide_log_window() {
        if (!log_hwnd) return;
        log_visible.store(false, std::memory_order_release);
        ShowWindow(log_hwnd, SW_HIDE);
    }

    void show_tray_menu() {
        HWND hwnd = tray_hwnd.load(std::memory_order_acquire);
        if (!hwnd) return;

        HMENU menu = CreatePopupMenu();
        if (!menu) return;

        AppendMenuW(menu, MF_STRING, ID_TRAY_OPEN_WEBUI, L"打开 WebUI");
        AppendMenuW(menu, MF_STRING, ID_TRAY_SHOW_LOGS, L"显示日志");
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING, ID_TRAY_EXIT, L"退出");
        SetMenuDefaultItem(menu, ID_TRAY_OPEN_WEBUI, FALSE);

        POINT pt{};
        GetCursorPos(&pt);
        SetForegroundWindow(hwnd);
        const UINT cmd = static_cast<UINT>(TrackPopupMenuEx(
            menu,
            TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY | TPM_BOTTOMALIGN | TPM_LEFTALIGN,
            pt.x, pt.y, hwnd, nullptr));
        PostMessageW(hwnd, WM_NULL, 0, 0);
        DestroyMenu(menu);

        if (cmd == ID_TRAY_OPEN_WEBUI) {
            if (cfg.on_open_webui) cfg.on_open_webui();
        } else if (cmd == ID_TRAY_SHOW_LOGS) {
            show_log_window();
        } else if (cmd == ID_TRAY_EXIT) {
            trigger_exit_callback_once();
            PostQuitMessage(0);
        }
    }

    void cleanup_all() {
        shutting_down.store(true, std::memory_order_release);
        log_visible.store(false, std::memory_order_release);
        remove_tray_icon();

        if (log_hwnd) {
            DestroyWindow(log_hwnd);
            log_hwnd = nullptr;
        }
        HWND th = tray_hwnd.exchange(nullptr, std::memory_order_acq_rel);
        if (th) {
            DestroyWindow(th);
        }

        if (ui_font) {
            DeleteObject(ui_font);
            ui_font = nullptr;
        }
        if (mono_font) {
            DeleteObject(mono_font);
            mono_font = nullptr;
        }
        if (edit_bg_brush) {
            DeleteObject(edit_bg_brush);
            edit_bg_brush = nullptr;
        }
        if (icon_small) {
            DestroyIcon(icon_small);
            icon_small = nullptr;
        }
        if (icon_big) {
            DestroyIcon(icon_big);
            icon_big = nullptr;
        }
    }

    static LRESULT CALLBACK tray_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
        Impl* self = nullptr;
        if (msg == WM_NCCREATE) {
            const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
            self = static_cast<Impl*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        } else {
            self = reinterpret_cast<Impl*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        if (!self) return DefWindowProcW(hwnd, msg, wparam, lparam);

        if (self->taskbar_created_msg != 0 && msg == self->taskbar_created_msg) {
            self->add_or_update_tray_icon();
            return 0;
        }

        switch (msg) {
            case WM_APP_TRAY: {
                const UINT ev = LOWORD(lparam);
                if (ev == WM_LBUTTONDBLCLK) {
                    if (self->cfg.on_open_webui) self->cfg.on_open_webui();
                } else if (ev == WM_RBUTTONUP || ev == WM_CONTEXTMENU) {
                    self->show_tray_menu();
                }
                return 0;
            }
            case WM_APP_LOG_UPDATE:
                self->flush_log_updates();
                return 0;
            case WM_APP_PROGRESS_UPDATE:
                self->flush_progress_update();
                return 0;
            case WM_APP_QUIT:
            case WM_CLOSE:
                self->trigger_exit_callback_once();
                PostQuitMessage(0);
                return 0;
            case WM_QUERYENDSESSION:
                return TRUE;
            case WM_ENDSESSION:
                if (wparam != 0) {
                    self->trigger_exit_callback_once();
                    PostQuitMessage(0);
                }
                return 0;
            default:
                return DefWindowProcW(hwnd, msg, wparam, lparam);
        }
    }

    static LRESULT CALLBACK log_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
        Impl* self = nullptr;
        if (msg == WM_NCCREATE) {
            const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
            self = static_cast<Impl*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        } else {
            self = reinterpret_cast<Impl*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        if (!self) return DefWindowProcW(hwnd, msg, wparam, lparam);

        switch (msg) {
            case WM_GETMINMAXINFO: {
                auto* mmi = reinterpret_cast<MINMAXINFO*>(lparam);
                mmi->ptMinTrackSize.x = scale_dpi(520, self->current_dpi);
                mmi->ptMinTrackSize.y = scale_dpi(320, self->current_dpi);
                return 0;
            }
            case WM_SIZE:
                self->layout_log_window();
                return 0;
            case WM_DPICHANGED: {
                const UINT new_dpi = HIWORD(wparam);
                const auto* suggested = reinterpret_cast<const RECT*>(lparam);
                self->recreate_fonts(new_dpi);
                if (suggested) {
                    SetWindowPos(
                        hwnd,
                        nullptr,
                        suggested->left,
                        suggested->top,
                        suggested->right - suggested->left,
                        suggested->bottom - suggested->top,
                        SWP_NOZORDER | SWP_NOACTIVATE);
                }
                self->layout_log_window();
                return 0;
            }
            case WM_CTLCOLORSTATIC: {
                const HWND ctrl = reinterpret_cast<HWND>(lparam);
                if (ctrl == self->log_edit && self->edit_bg_brush) {
                    HDC hdc = reinterpret_cast<HDC>(wparam);
                    SetTextColor(hdc, RGB(230, 237, 243));
                    SetBkColor(hdc, RGB(20, 24, 32));
                    return reinterpret_cast<LRESULT>(self->edit_bg_brush);
                }
                break;
            }
            case WM_COMMAND: {
                const int id = LOWORD(wparam);
                if (id == IDC_BTN_OPEN_WEBUI) {
                    if (self->cfg.on_open_webui) self->cfg.on_open_webui();
                    return 0;
                }
                if (id == IDC_BTN_COPY_LOGS) {
                    self->copy_logs_to_clipboard();
                    return 0;
                }
                if (id == IDC_BTN_CLEAR_LOGS) {
                    self->clear_logs();
                    return 0;
                }
                break;
            }
            case WM_CLOSE:
                if (!self->shutting_down.load(std::memory_order_acquire)) {
                    self->hide_log_window();
                    return 0;
                }
                break;
            default:
                break;
        }
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    }
};

TrayApp::TrayApp(TrayAppConfig cfg)
    : impl_(std::make_unique<Impl>(std::move(cfg))) {}

TrayApp::~TrayApp() = default;

bool TrayApp::start() {
    impl_->taskbar_created_msg = RegisterWindowMessageW(L"TaskbarCreated");

    impl_->icon_small = static_cast<HICON>(LoadImageW(
        impl_->hinst, MAKEINTRESOURCEW(IDI_APP_ICON), IMAGE_ICON,
        GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR));
    impl_->icon_big = static_cast<HICON>(LoadImageW(
        impl_->hinst, MAKEINTRESOURCEW(IDI_APP_ICON), IMAGE_ICON,
        GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR));
    impl_->edit_bg_brush = CreateSolidBrush(RGB(20, 24, 32));

    WNDCLASSEXW tray_wc{};
    tray_wc.cbSize = sizeof(tray_wc);
    tray_wc.lpfnWndProc = &Impl::tray_wnd_proc;
    tray_wc.hInstance = impl_->hinst;
    tray_wc.lpszClassName = kTrayHostClass;
    RegisterClassExW(&tray_wc);

    WNDCLASSEXW log_wc{};
    log_wc.cbSize = sizeof(log_wc);
    log_wc.lpfnWndProc = &Impl::log_wnd_proc;
    log_wc.hInstance = impl_->hinst;
    log_wc.hIcon = impl_->icon_big;
    log_wc.hIconSm = impl_->icon_small;
    log_wc.hCursor = LoadCursorW(nullptr, reinterpret_cast<LPCWSTR>(IDC_ARROW));
    log_wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    log_wc.lpszClassName = kLogViewerClass;
    RegisterClassExW(&log_wc);

    HWND th = CreateWindowExW(
        0,
        kTrayHostClass,
        L"cMOSS Tray Host",
        WS_OVERLAPPED,
        0, 0, 0, 0,
        nullptr,
        nullptr,
        impl_->hinst,
        impl_.get());
    if (!th) {
        return false;
    }
    impl_->tray_hwnd.store(th, std::memory_order_release);

    const UINT dpi = get_window_dpi(th);
    const int init_w = scale_dpi(900, dpi);
    const int init_h = scale_dpi(560, dpi);
    RECT work_rc{};
    int init_x = CW_USEDEFAULT;
    int init_y = CW_USEDEFAULT;
    if (SystemParametersInfoW(SPI_GETWORKAREA, 0, &work_rc, 0)) {
        init_x = work_rc.left + std::max(0, static_cast<int>((work_rc.right - work_rc.left - init_w) / 2));
        init_y = work_rc.top + std::max(0, static_cast<int>((work_rc.bottom - work_rc.top - init_h) / 2));
    }

    impl_->log_hwnd = CreateWindowExW(
        0,
        kLogViewerClass,
        L"cMOSS 运行日志",
        WS_OVERLAPPEDWINDOW,
        init_x, init_y, init_w, init_h,
        nullptr,
        nullptr,
        impl_->hinst,
        impl_.get());
    if (!impl_->log_hwnd) {
        impl_->cleanup_all();
        return false;
    }

    const UINT log_dpi = get_window_dpi(impl_->log_hwnd);
    const std::wstring url_text = L"服务地址: " + utf8_to_wide(impl_->cfg.browser_url);
    impl_->url_label = CreateWindowExW(
        0, L"STATIC", url_text.c_str(),
        WS_CHILD | WS_VISIBLE | SS_LEFTNOWORDWRAP | SS_ENDELLIPSIS,
        0, 0, 0, 0, impl_->log_hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_URL_LABEL)), impl_->hinst, nullptr);

    impl_->btn_open = CreateWindowExW(
        0, L"BUTTON", L"打开 WebUI",
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
        0, 0, 0, 0, impl_->log_hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_BTN_OPEN_WEBUI)), impl_->hinst, nullptr);

    impl_->btn_copy = CreateWindowExW(
        0, L"BUTTON", L"复制日志",
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
        0, 0, 0, 0, impl_->log_hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_BTN_COPY_LOGS)), impl_->hinst, nullptr);

    impl_->btn_clear = CreateWindowExW(
        0, L"BUTTON", L"清空",
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
        0, 0, 0, 0, impl_->log_hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_BTN_CLEAR_LOGS)), impl_->hinst, nullptr);

    impl_->log_edit = CreateWindowExW(
        WS_EX_CLIENTEDGE, L"EDIT", L"",
        WS_CHILD | WS_VISIBLE | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | ES_AUTOHSCROLL | ES_NOHIDESEL,
        0, 0, 0, 0, impl_->log_hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_LOG_EDIT)), impl_->hinst, nullptr);
    SendMessageW(impl_->log_edit, EM_SETLIMITTEXT, 0, 0);

    impl_->status_label = CreateWindowExW(
        0, L"STATIC", kIdleStatusText,
        WS_CHILD | WS_VISIBLE | SS_LEFTNOWORDWRAP | SS_ENDELLIPSIS,
        0, 0, 0, 0, impl_->log_hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_STATUS_LABEL)), impl_->hinst, nullptr);

    impl_->recreate_fonts(log_dpi);
    impl_->layout_log_window();
    impl_->add_or_update_tray_icon();
    return true;
}

int TrayApp::run() {
    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (msg.message == WM_KEYDOWN) {
            if (msg.wParam == 'A' && (GetKeyState(VK_CONTROL) & 0x8000) && msg.hwnd == impl_->log_edit) {
                SendMessageW(impl_->log_edit, EM_SETSEL, 0, -1);
                continue;
            }
            if (msg.wParam == VK_ESCAPE && impl_->log_hwnd &&
                (msg.hwnd == impl_->log_hwnd || IsChild(impl_->log_hwnd, msg.hwnd))) {
                impl_->hide_log_window();
                continue;
            }
        }
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return static_cast<int>(msg.wParam);
}

void TrayApp::shutdown() {
    impl_->cleanup_all();
}

void TrayApp::request_exit() {
    HWND hwnd = impl_->tray_hwnd.load(std::memory_order_acquire);
    if (hwnd) {
        PostMessageW(hwnd, WM_APP_QUIT, 0, 0);
    }
}

void TrayApp::show_logs() {
    impl_->show_log_window();
}

void TrayApp::append_log(std::string_view utf8_line) {
    std::wstring wline = utf8_to_wide(utf8_line);
    bool should_post = false;
    {
        std::lock_guard<std::mutex> lock(impl_->log_mutex);
        impl_->total_chars += wline.size();
        impl_->lines.push_back(wline);

        bool evicted = false;
        while (impl_->lines.size() > kMaxLogLines ||
               (impl_->total_chars > kMaxLogChars && impl_->lines.size() > 1)) {
            impl_->total_chars -= impl_->lines.front().size();
            impl_->lines.pop_front();
            evicted = true;
        }

        if (impl_->log_visible.load(std::memory_order_acquire)) {
            if (evicted) {
                impl_->need_full_resync = true;
                impl_->pending_append.clear();
            } else if (!impl_->need_full_resync) {
                impl_->pending_append.push_back(std::move(wline));
            }
            should_post = !impl_->log_update_posted.exchange(true, std::memory_order_acq_rel);
        }
    }

    if (should_post) {
        HWND hwnd = impl_->tray_hwnd.load(std::memory_order_acquire);
        if (hwnd) {
            PostMessageW(hwnd, WM_APP_LOG_UPDATE, 0, 0);
        }
    }
}

void TrayApp::set_progress(std::string_view utf8_line) {
    std::wstring wline = utf8_to_wide(utf8_line);
    bool should_post = false;
    {
        std::lock_guard<std::mutex> lock(impl_->log_mutex);
        impl_->progress_text = std::move(wline);
        if (impl_->log_visible.load(std::memory_order_acquire)) {
            should_post = !impl_->progress_update_posted.exchange(true, std::memory_order_acq_rel);
        }
    }

    if (should_post) {
        HWND hwnd = impl_->tray_hwnd.load(std::memory_order_acquire);
        if (hwnd) {
            PostMessageW(hwnd, WM_APP_PROGRESS_UPDATE, 0, 0);
        }
    }
}

} // namespace cmoss::server
