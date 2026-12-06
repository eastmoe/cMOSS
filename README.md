# cMOSS

cMOSS 是一个专为 MOSS-Image 打造的本地文生图推理程序，内置开箱即用的 WebUI。

## 优势

- **安装简单**：无需配置 Python 环境，也不依赖 ComfyUI，下载后即可直接运行。
- **推理高效**：使用 C++ 和原生 GPU 内核，支持 NVIDIA CUDA 与 AMD ROCm。
- **操作直观**：内置 WebUI，日常生成与调参比 ComfyUI 的节点连线更直观顺手。

## 运行需要的文件

运行 cMOSS 需要准备以下四类文件：

1. **主程序（`cmoss.exe`）**：直接前往本仓库的 [Releases](https://github.com/eastmoe/cMOSS/releases) 页面下载对应平台的压缩包（如 `cmoss-0.0.2-win-cu129.zip` 或 `cmoss-0.0.2-win-rocm102.zip`），解压后即可运行（已内置对应的 CUDA / ROCm 运行时 DLL 与算子库，仅需安装兼容的显卡驱动，无需额外配置 CUDA Toolkit 或 ROCm SDK）。
2. **文本编码器、扩散模型、VAE**：这三类模型文件可直接前往 ModelScope 下载：<https://modelscope.cn/comfy-org/moss-image>

## 当前局限

目前支持 Windows 平台和 INT8 量化模型。

- **NVIDIA** 使用 CUDA 12.9 构建，面向计算能力 5.0 及以上的显卡，需要兼容的 NVIDIA 驱动。`sm_70`（如 Tesla V100）自动使用 `SM70_VOLTA` 优化路径，其余显卡使用 `GENERIC_CUDA`。驱动首次加载通用内核时可能需要即时编译 PTX。
- **AMD** 使用 ROCm 10.2 的 HIP 与 rocBLAS，需要兼容的 AMD 驱动和 SDK 中与显卡匹配的设备包。默认使用 `gfx9-generic`、`gfx10-1-generic`、`gfx10-3-generic`、`gfx11-generic` 和 `gfx12-generic`  架构族内核。

## 界面预览

### 创作界面（浅色 / 深色）

![创作界面（浅色）](docs/screenshots/webui-studio-light.png)

![创作界面（深色）](docs/screenshots/webui-studio-dark.png)

### 图库与参数详情

![服务端图库](docs/screenshots/webui-gallery.png)

![图像详情与参数](docs/screenshots/webui-detail.png)
