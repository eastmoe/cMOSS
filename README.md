# cMOSS

cMOSS 是一个专为 MOSS-Image 打造的本地文生图推理程序，内置开箱即用的 WebUI。

## 优势

- **安装简单**：无需配置 Python 环境，也不依赖 ComfyUI，下载后即可直接运行。
- **推理高效**：使用 C++ 和原生 GPU 内核，支持 NVIDIA CUDA 与 AMD ROCm。
- **操作直观**：内置 WebUI，日常生成与调参比 ComfyUI 的节点连线更直观顺手。

## 快速安装

**下载安装包（`cMOSS-Setup-0.0.13.exe`）**：接前往本仓库的 [Releases](https://github.com/eastmoe/cMOSS/releases) 页面下载对应平台的安装包，运行即可安装使用。

## 手动安装

1. **下载主程序（`cmoss.exe`）**：直接前往本仓库的 [Releases](https://github.com/eastmoe/cMOSS/releases) 页面下载对应平台的压缩包（如 `cmoss-0.0.13-win-cu129.zip` 或 `cmoss-0.0.13-win-rocm102.zip`）。GPU 算子编入主程序，压缩包随附对应的运行时 DLL。安装兼容的显卡驱动后，解压即可使用。
2. **下载模型文件**：文本编码器、扩散模型、VAE 这三类模型文件可直接前往 ModelScope 下载：<https://modelscope.cn/comfy-org/moss-image> ，也可以直接复用已经存在的comfyui的模型文件。
3. **首次运行生成配置**：运行 `cmoss.exe`，程序首次运行时会自动生成 `config.ini`。
4. **修改路径并开启服务**：打开 `config.ini`，修改里面的模型路径，再次运行 `cmoss.exe` 即可自动开启服务。

## 当前局限

目前仅支持 Windows 平台。

| 模型 | 支持的权重 |
| --- | --- |
| MOSS-Image DiT | Safetensors（BF16、INT8 ConvRot、FP16）、GGUF（Q4_K_M、Q4_0、Q6_K、Q8_0） |
| SAM MOSS 3.3 DiT | Safetensors（`sam_moss33_int8_convrot.safetensors`） |
| Qwen3.5-9B 文本编码器 | BF16、INT8 ConvRot、W4A8 GPTQ、FP16 |

- **SAM MOSS 3.3** 沿用 MOSS-Image 的 Qwen3.5-9B 文本编码器和 FLUX.2 VAE。可在 `[models]` 中将 `dit_dir` 指向 `C:\comfyui\models\diffusion_models`，然后在 WebUI 的扩散模型列表中选择 `sam_moss33_int8_convrot`。如需默认使用它，可将 `default_dit_path` 设为 `sam_moss33_int8_convrot.safetensors`。
- **NVIDIA** 使用 CUDA 12.9 和 CUTLASS 构建，面向计算能力 5.0 及以上的显卡，需要兼容的 NVIDIA 驱动。`sm_70`（如 Tesla V100）自动使用 `SM70_VOLTA` 优化路径，其余显卡使用 `GENERIC_CUDA`。驱动首次加载通用内核时可能需要即时编译 PTX。
- **AMD** 使用 ROCm 10.2 的 HIP 构建，GEMM 由随程序编译的 HIP 内核执行。需要兼容的 AMD 驱动，默认构建 `gfx9-generic`、`gfx10-1-generic`、`gfx10-3-generic`、`gfx11-generic` 和 `gfx12-generic` 架构族内核。

## 界面预览

### 创作界面（浅色 / 深色）

![创作界面（浅色）](docs/screenshots/webui-studio-light.png)

![创作界面（深色）](docs/screenshots/webui-studio-dark.png)

### 图库与参数详情

![服务端图库](docs/screenshots/webui-gallery.png)

![图像详情与参数](docs/screenshots/webui-detail.png)

## 常见报错

- **缺少显卡运行时 / 驱动不兼容**：NVIDIA 显卡请将驱动更新至 **580 及以上版本**；AMD 显卡请确保已安装兼容的最新版驱动。同时请确认压缩包内随附的运行时 DLL 文件已完整解压并与 `cmoss.exe` 位于同一目录。
- **找不到模型**：请打开 `config.ini`，检查里面的模型路径（文本编码器、扩散模型、VAE）是否填写正确、对应文件是否真实存在。
- **模型加载错误**：请核对权重是否属于上表支持的格式，以及模型文件是否与 `config.ini` 中的配置项对应、下载是否完整。
- **8 GiB 显卡显存不足**：在 `config.ini` 的 `[memory]` 中使用 `vram_budget_gb = 0` 让程序自动分配。文本编码完成后会释放 TE 显存。有需要时可用 W4A8 GPTQ 文本编码器、Q4_K_M GGUF 扩散模型和分块 VAE 进一步降低峰值显存。
- **全中文长提示词被当成文字画出来**：MOSS-Image 对英文场景描述表现最佳，全中文长提示词容易被模型直接当作画面文字绘制；建议使用英文描述场景，仅将需要画出的中文文字用双引号包裹（或开启 AI 提示词润色自动转写为英文描述）。

### 低内存模式

在现有 `config.ini` 的 `[memory]` 下添加 `ram_unique = true` 后重启。默认值为 `false`。开启后，服务端统一按需映射模型文件，关闭整份权重的进程 RAM 缓存，即使请求选择了完整 RAM 缓存。DiT 和 VAE 上传后关闭文件映射，文本编码期间按需读取词嵌入行。

`keep_dit_on_gpu = true` 时仍可复用上一轮未应用 LoRA 的 DiT 显存权重。显存权重被释放后，下次需要时从模型文件重新加载，省去显存回拷和 RAM 中的整模分配。重载的速度取决于 Windows 文件缓存、SSD 和 PCIe。加载时仍会使用固定大小的传输缓冲，Windows 也可能保留可回收的文件缓存页。

### TeaCache 采样加速

安装器的「高级显存设置」默认勾选「启用 TeaCache 加速采样」。手动安装时可在 `config.ini` 的 `[memory]` 中设置 `tea_cache = false`，重启后生效。旧配置缺少这一项时默认开启。

TeaCache 根据时间步调制后的输入变化复用 DiT 残差，采样器仍执行设定的全部步数。相同种子的图像细节可能随缓存设置而变化。显存工作区不足时，该次生成自动回退到完整计算。[TeaCache 论文](https://arxiv.org/html/2411.19108v2)
