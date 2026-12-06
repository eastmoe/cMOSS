# cMOSS

cMOSS 是一个专为 MOSS-Image 打造的本地文生图推理程序，内置开箱即用的 WebUI。

## 优势

- **安装简单**：无需配置 Python 环境，也不依赖 ComfyUI，下载后即可直接运行。
- **推理高效**：基于纯 C++ / CUDA 原生实现，去掉了通用框架的额外开销。
- **操作直观**：内置 WebUI，日常生成与调参比 ComfyUI 的节点连线更直观顺手。

## 运行需要的文件

运行 cMOSS 需要准备以下四类文件：

1. **主程序（`cmoss.exe`）**：直接前往本仓库的 [Releases](https://github.com/eastmoe/cMOSS/releases) 页面下载。
2. **文本编码器、扩散模型、VAE**：这三类模型文件可直接前往 ModelScope 下载：<https://modelscope.cn/comfy-org/moss-image>

## 当前局限

目前仅支持 Windows 平台 + CUDA 环境下的 `sm_70` 架构显卡，且仅支持 INT8 量化模型。

## 界面预览

### 创作界面（浅色 / 深色）

![创作界面（浅色）](docs/screenshots/webui-studio-light.png)

![创作界面（深色）](docs/screenshots/webui-studio-dark.png)

### 图库与参数详情

![服务端图库](docs/screenshots/webui-gallery.png)

![图像详情与参数](docs/screenshots/webui-detail.png)
