# cMOSS Windows 11 现代安装程序与卸载程序

本目录包含符合 Windows 11 Fluent Design (Mica + 圆角 + 浅色/深色自适应) 的 cMOSS 安装向导 (`cMOSS-Setup-<version>.exe`) 与独立卸载程序 (`Uninstall.exe`) 的完整源码、资源与构建脚本。

## 目录结构

```text
installer/
├── README.md
├── build_installer.ps1          # 一键编译 Uninstall.exe 与 cMOSS-Setup-<version>.exe
├── assets/
│   ├── app.manifest             # PerMonitorV2 DPI 感知与 asInvoker 权限清单
│   ├── cmoss_icon.png           # 源品牌图标 PNG (413x413)
│   ├── cmoss.ico                # 多分辨率 ICO (16/32/48/64/128/256)
│   ├── sidebar_bg.png           # 安装向导侧边栏去背立绘资源
│   ├── generate_icon.ps1        # 使用 WPF 渲染生成 cmoss.ico 与 web/favicon.png
│   └── prepare_sidebar_bg.ps1   # 侧边栏立绘裁剪、去背与柔化处理脚本
└── src/
    ├── Common/                  # Win32/DXGI/NVML/Junction/FluentTheme/Config/ModelScope 公共模块
    ├── Setup/                   # 10 步安装向导及各页面
    └── Uninstaller/             # 现代 UI 卸载程序及自删除调度
```

## 安装向导流程（11 步）

1. **欢迎**：展示版本信息、核心特性及已有安装检测提示。
2. **许可协议**：展示 Apache 2.0 主协议及 CUTLASS / rocBLAS / Qwen3.5 第三方许可。
3. **环境检测**：通过 DXGI + NVML + 注册表检测物理 GPU 型号、64 位显存、NVIDIA/AMD 驱动版本并推荐后端。
4. **安装目录**：默认 `%LOCALAPPDATA%\Programs\cMOSS\`（无需管理员权限），支持磁盘空间校验与目录结构预览。
5. **组件选择**：选择 `CUDA 12.9` 或 `ROCm 10.2` 计算后端，支持内置离线包、同目录本地包或 GitHub Releases 在线下载。
6. **安装程序**：解压程序与运行时 DLL、部署 `Uninstall.exe`、在“图片”文件夹创建 `cMOSS Outputs` 软链接（NTFS Junction / 快捷方式）、生成 `config.ini` 与 `install-manifest.json`、写入 `HKCU` 卸载注册表。
7. **模型方式**：独立的选择页面，可在「自动从 ModelScope 下载」、「手动选择已有本地模型路径」或「暂不配置模型」之间清晰切换。
8. **模型配置**：
   - **自动下载**：实时拉取 ModelScope `comfy-org/moss-image` 清单并按显存推荐模型，支持断点续传、暂停/继续，下载至 `<安装目录>\models\`。
   - **手动选择**：分别为 DiT / TE / VAE 提供「选文件」与「选目录」按钮及状态标签，支持一键导入 ComfyUI `models` 目录；若未选择 LoRA 路径或使用自动下载，均默认配置 `<安装目录>\models\loras`。
9. **网络服务**：配置端口（默认 `8189`，支持可用性检测）、监听地址（`127.0.0.1` / `0.0.0.0`）、启动自动打开浏览器 (`auto_open`) 与开机自启服务，并折叠收纳高级显存设置。
10. **快捷方式**：创建桌面 `cMOSS.lnk`、开始菜单快捷方式，并确认图片文件夹软链接状态。
11. **完成**：展示安装摘要，支持立即启动 cMOSS 或打开安装目录。

## 卸载程序特性

- 独立部署于 `<安装目录>\Uninstall.exe`（运行时自动复制到 `%TEMP%` 执行，彻底避免文件占用锁）。
- 支持分别勾选删除：
  - **程序本体与系统配置**（同时安全移除“图片\\cMOSS Outputs”软链接、桌面/开始菜单快捷方式及 `HKCU` 注册表项）
  - **下载的模型文件**（仅删除 `<安装目录>\models`，不触碰外部 ComfyUI 模型）
  - **生成的图片输出**（仅删除 `<输出目录>`）
- 若未勾选“生成的图片”，卸载时仅移除图片库中的 Junction 重解析点，绝不误删 `outputs` 中的原始图片。

## 构建命令

```powershell
# 自动模式（若 build/dist 下存在对应 zip 则内嵌离线包，否则在线模式）
powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1

# 仅在线下载模式（生成轻量 Setup.exe）
powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1 -BundleMode OnlineOnly
```

## 自动化验证参数

- `cMOSS-Setup-<version>.exe --verify-ui`：遍历验证全部 10 个向导页面及浅/深色主题。
- `cMOSS-Setup-<version>.exe --self-test <temp_dir>`：在隔离临时目录执行 GPU 检测、ModelScope 清单获取、离线解压、`config.ini` 校验及 Junction 安全删除测试。
- `Uninstall.exe --verify-ui` / `Uninstall.exe --self-test <temp_dir>`：验证卸载 UI 与选择性删除逻辑。
