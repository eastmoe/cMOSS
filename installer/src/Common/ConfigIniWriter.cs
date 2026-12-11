using System;
using System.IO;
using System.Text;

namespace cMOSS.Installer.Common
{
    internal sealed class CmossConfig
    {
        public string Host = "127.0.0.1";
        public int Port = 8189;
        public bool AutoOpen = true;

        public string DitDir = "";
        public string DefaultDitPath = "";
        public string TeDir = "";
        public string DefaultTePath = "";
        public string VaeDir = "";
        public string DefaultVaePath = "";
        public string LoraDir = "";
        public string EditLoraDir = "";
        public string DefaultEditLoraPath = "";

        public bool KeepDitOnGpu = true;
        public bool RamUnique = false;
        public bool TeaCache = true;
        public double VramBudgetGb = 0.0;

        public string OutputDir = "outputs";
        public string WebDirOverride = "";

        public bool AiPolishEnabled = false;
        public string AiPolishApiUrl = "";
        public string AiPolishApiKey = "";
        public string AiPolishModel = "";
        public string AiPolishReasoningEffort = "auto";
        public int AiPolishMaxContextTokens = 8192;
        public int AiPolishMaxTokens = 2048;
        public double AiPolishTemperature = 0.7;
        public double AiPolishTopP = 0.95;
        public double AiPolishPresencePenalty = 0.0;
        public double AiPolishFrequencyPenalty = 0.0;
        public int AiPolishTimeoutSec = 120;
        public string AiPolishPrompt = AiPolishDefaults.DefaultPrompt;
    }

    internal static class ConfigIniWriter
    {
        public static void Write(string iniPath, CmossConfig cfg)
        {
            string dir = Path.GetDirectoryName(iniPath);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
            {
                Directory.CreateDirectory(dir);
            }

            StringBuilder sb = new StringBuilder();
            sb.Append("# cMOSS 配置文件 (UTF-8)\n");
            sb.Append("# 请根据本机实际路径修改下方配置，保存后重新运行 cmoss.exe。\n");
            sb.Append("# 注意区分路径类型：*_dir 结尾均填写【目录路径（文件夹）】，*_path 结尾均填写【具体文件地址】。\n");
            sb.Append("# 启动时会校验 DiT、文本编码器 (TE) 和 VAE 模型是否存在（至少各需找到 1 个有效模型）；LoRA 为可选项，不校验。\n");
            sb.Append("# 若同时传入命令行参数（如 --port、--no-open），命令行参数将覆盖本文件中的对应项。\n\n");

            sb.Append("[server]\n");
            sb.Append("# HTTP 服务监听地址（仅本机使用 127.0.0.1，局域网访问可改为 0.0.0.0）\n");
            sb.AppendFormat("host = {0}\n", cfg.Host ?? "127.0.0.1");
            sb.Append("# HTTP 服务端口（1-65535）\n");
            sb.AppendFormat("port = {0}\n", cfg.Port);
            sb.Append("# 启动时是否自动打开浏览器（true / false）\n");
            sb.AppendFormat("auto_open = {0}\n\n", cfg.AutoOpen ? "true" : "false");

            sb.Append("[models]\n");
            sb.Append("# 【填目录路径】扩散模型 (DiT) 所在文件夹（扫描其中的 .safetensors / .gguf），示例: C:\\models\\diffusion_models\n");
            sb.AppendFormat("dit_dir = {0}\n", cfg.DitDir ?? "");
            sb.Append("# 【填文件地址，可选】默认 DiT 模型文件的完整路径，或相对于 dit_dir 的文件名；留空则从 dit_dir 自动选择\n");
            sb.Append("# 示例: C:\\models\\diffusion_models\\moss_image_sft_int8_convrot.safetensors\n");
            sb.AppendFormat("default_dit_path = {0}\n", cfg.DefaultDitPath ?? "");
            sb.Append("# 【填目录路径】文本编码器 (Qwen3.5-9B) 所在文件夹（扫描其中的 .safetensors），示例: C:\\models\\text_encoders\n");
            sb.AppendFormat("te_dir = {0}\n", cfg.TeDir ?? "");
            sb.Append("# 【填文件地址，可选】默认文本编码器 (TE) 模型文件的完整路径，或相对于 te_dir 的文件名；留空则从 te_dir 自动选择\n");
            sb.Append("# 示例: C:\\models\\text_encoders\\qwen3.5-9b.safetensors\n");
            sb.AppendFormat("default_te_path = {0}\n", cfg.DefaultTePath ?? "");
            sb.Append("# 【填目录路径】VAE 解码器 (FLUX.2) 所在文件夹（扫描其中的 .safetensors），示例: C:\\models\\vae\n");
            sb.AppendFormat("vae_dir = {0}\n", cfg.VaeDir ?? "");
            sb.Append("# 【填文件地址，可选】默认 VAE 模型文件的完整路径，或相对于 vae_dir 的文件名；留空则从 vae_dir 自动选择\n");
            sb.Append("# 示例: C:\\models\\vae\\flux2-vae_small.safetensors\n");
            sb.AppendFormat("default_vae_path = {0}\n", cfg.DefaultVaePath ?? "");
            sb.Append("# 【填目录路径，可选】LoRA 所在根目录（支持递归扫描子目录及同名 .png/.jpg/.webp 预览图；无需 LoRA 可留空）\n");
            sb.Append("# 示例: C:\\models\\loras\n");
            sb.AppendFormat("lora_dir = {0}\n", cfg.LoraDir ?? "");
            sb.Append("# 【填目录路径，可选】图像编辑 / 参考 LoRA 专用目录（与风格 LoRA 隔离；无需编辑功能可留空）\n");
            sb.Append("# 示例: C:\\models\\edit_loras\n");
            sb.AppendFormat("edit_lora_dir = {0}\n", cfg.EditLoraDir ?? "");
            sb.Append("# 【填文件地址，可选】默认图像编辑 LoRA 文件路径（或相对于 edit_lora_dir 的文件名）；留空则从 edit_lora_dir 自动选择\n");
            sb.AppendFormat("default_edit_lora_path = {0}\n\n", cfg.DefaultEditLoraPath ?? "");

            sb.Append("[memory]\n");
            sb.Append("# 空闲时保留上次未应用 LoRA 的 DiT 权重，可在显存不足时自动释放（true / false）\n");
            sb.AppendFormat("keep_dit_on_gpu = {0}\n", cfg.KeepDitOnGpu ? "true" : "false");
            sb.Append("# 单份权重驻留（true / false），按需映射模型文件，关闭整份权重的 RAM 缓存\n");
            sb.AppendFormat("ram_unique = {0}\n", cfg.RamUnique ? "true" : "false");
            sb.Append("# 使用 TeaCache 复用相邻采样步的 DiT 残差，减少重复计算（true / false）\n");
            sb.AppendFormat("tea_cache = {0}\n", cfg.TeaCache ? "true" : "false");
            sb.Append("# 本进程推理显存预算（GiB），0 = 自动（最多 24 GiB）\n");
            sb.AppendFormat("vram_budget_gb = {0}\n\n", cfg.VramBudgetGb.ToString(System.Globalization.CultureInfo.InvariantCulture));

            sb.Append("[storage]\n");
            sb.Append("# 【填目录路径】生成图像输出文件夹（可填绝对路径或相对于本配置文件的相对路径），示例: outputs 或 D:\\cMOSS\\outputs\n");
            sb.AppendFormat("output_dir = {0}\n", string.IsNullOrEmpty(cfg.OutputDir) ? "outputs" : cfg.OutputDir);
            sb.Append("# 【填目录路径，可选】前端静态资源覆盖文件夹（开发调试用，留空则使用内嵌资源）\n");
            sb.AppendFormat("web_dir_override = {0}\n\n", cfg.WebDirOverride ?? "");

            sb.Append("[ai_polish]\n");
            sb.Append("# 是否启用 AI 润色提示词功能（true / false，默认 false）\n");
            sb.AppendFormat("enabled = {0}\n", cfg.AiPolishEnabled ? "true" : "false");
            sb.Append("# OpenAI 兼容接口地址（可填基地址如 https://api.openai.com/v1 或完整 /chat/completions 地址）\n");
            sb.AppendFormat("api_url = {0}\n", cfg.AiPolishApiUrl ?? "");
            sb.Append("# API Key（本地模型如 Ollama/vLLM/LM Studio 可留空）\n");
            sb.AppendFormat("api_key = {0}\n", cfg.AiPolishApiKey ?? "");
            sb.Append("# 模型 ID（如 gpt-4o-mini、deepseek-chat、qwen3.5-27b 等）\n");
            sb.AppendFormat("model = {0}\n", cfg.AiPolishModel ?? "");
            sb.Append("# 思考等级（auto / none / minimal / low / medium / high，auto 表示不传该字段）\n");
            sb.AppendFormat("reasoning_effort = {0}\n", string.IsNullOrWhiteSpace(cfg.AiPolishReasoningEffort) ? "auto" : cfg.AiPolishReasoningEffort.Trim().ToLowerInvariant());
            sb.Append("# 上下文长度上限（tokens，0 = 不限制）\n");
            sb.AppendFormat("max_context_tokens = {0}\n", Math.Max(0, cfg.AiPolishMaxContextTokens));
            sb.Append("# 最大输出 Token 数\n");
            sb.AppendFormat("max_tokens = {0}\n", Math.Max(1, cfg.AiPolishMaxTokens));
            sb.Append("# 采样温度（0.0 - 2.0）\n");
            sb.AppendFormat("temperature = {0}\n", cfg.AiPolishTemperature.ToString(System.Globalization.CultureInfo.InvariantCulture));
            sb.Append("# 核采样 Top-P（0.0 - 1.0）\n");
            sb.AppendFormat("top_p = {0}\n", cfg.AiPolishTopP.ToString(System.Globalization.CultureInfo.InvariantCulture));
            sb.Append("# 存在惩罚（-2.0 - 2.0）\n");
            sb.AppendFormat("presence_penalty = {0}\n", cfg.AiPolishPresencePenalty.ToString(System.Globalization.CultureInfo.InvariantCulture));
            sb.Append("# 频率惩罚（-2.0 - 2.0）\n");
            sb.AppendFormat("frequency_penalty = {0}\n", cfg.AiPolishFrequencyPenalty.ToString(System.Globalization.CultureInfo.InvariantCulture));
            sb.Append("# 请求超时时间（秒，5 - 600）\n");
            sb.AppendFormat("timeout_sec = {0}\n", Math.Max(5, Math.Min(600, cfg.AiPolishTimeoutSec)));
            sb.Append("# 润色提示词模板（置于用户输入之前，非系统提示词；使用 \\n 表示换行）\n");
            string polishPrompt = string.IsNullOrWhiteSpace(cfg.AiPolishPrompt) ? AiPolishDefaults.DefaultPrompt : cfg.AiPolishPrompt;
            sb.AppendFormat("polish_prompt = {0}\n", EscapeIniMultiline(polishPrompt));

            File.WriteAllText(iniPath, sb.ToString(), new UTF8Encoding(false));
        }

        public static CmossConfig ReadIfExists(string iniPath)
        {
            CmossConfig cfg = new CmossConfig();
            if (!File.Exists(iniPath)) return cfg;

            string section = "";
            foreach (string rawLine in File.ReadAllLines(iniPath, Encoding.UTF8))
            {
                string line = rawLine.Trim();
                if (line.Length == 0 || line[0] == '#' || line[0] == ';') continue;
                if (line[0] == '[' && line[line.Length - 1] == ']')
                {
                    section = line.Substring(1, line.Length - 2).Trim().ToLowerInvariant();
                    continue;
                }
                int eq = line.IndexOf('=');
                if (eq <= 0) continue;
                string key = line.Substring(0, eq).Trim().ToLowerInvariant();
                string rawVal = line.Substring(eq + 1).Trim();
                string val = (section == "ai_polish" && key == "polish_prompt")
                    ? UnescapeIniMultiline(rawVal)
                    : rawVal.Trim('"');

                if (section == "server")
                {
                    if (key == "host" && !string.IsNullOrEmpty(val)) cfg.Host = val;
                    else if (key == "port")
                    {
                        int p;
                        if (int.TryParse(val, out p) && p >= 1 && p <= 65535) cfg.Port = p;
                    }
                    else if (key == "auto_open")
                    {
                        cfg.AutoOpen = val == "true" || val == "1" || val == "yes" || val == "on";
                    }
                }
                else if (section == "models")
                {
                    if (key == "dit_dir") cfg.DitDir = val;
                    else if (key == "default_dit_path") cfg.DefaultDitPath = val;
                    else if (key == "te_dir") cfg.TeDir = val;
                    else if (key == "default_te_path") cfg.DefaultTePath = val;
                    else if (key == "vae_dir") cfg.VaeDir = val;
                    else if (key == "default_vae_path") cfg.DefaultVaePath = val;
                    else if (key == "lora_dir") cfg.LoraDir = val;
                    else if (key == "edit_lora_dir") cfg.EditLoraDir = val;
                    else if (key == "default_edit_lora_path") cfg.DefaultEditLoraPath = val;
                }
                else if (section == "memory")
                {
                    if (key == "keep_dit_on_gpu")
                        cfg.KeepDitOnGpu = val == "true" || val == "1" || val == "yes" || val == "on";
                    else if (key == "ram_unique")
                    {
                        string enabled = val.ToLowerInvariant();
                        cfg.RamUnique = enabled == "true" || enabled == "1" || enabled == "yes" || enabled == "on";
                    }
                    else if (key == "tea_cache")
                    {
                        string enabled = val.ToLowerInvariant();
                        cfg.TeaCache = enabled == "true" || enabled == "1" || enabled == "yes" || enabled == "on";
                    }
                    else if (key == "vram_budget_gb")
                    {
                        double b;
                        if (double.TryParse(val, System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out b) && b >= 0)
                            cfg.VramBudgetGb = b;
                    }
                }
                else if (section == "storage")
                {
                    if (key == "output_dir" && !string.IsNullOrEmpty(val)) cfg.OutputDir = val;
                    else if (key == "web_dir_override") cfg.WebDirOverride = val;
                }
                else if (section == "ai_polish")
                {
                    if (key == "enabled")
                        cfg.AiPolishEnabled = val == "true" || val == "1" || val == "yes" || val == "on";
                    else if (key == "api_url")
                        cfg.AiPolishApiUrl = val;
                    else if (key == "api_key")
                        cfg.AiPolishApiKey = val;
                    else if (key == "model")
                        cfg.AiPolishModel = val;
                    else if (key == "reasoning_effort")
                    {
                        string low = val.ToLowerInvariant();
                        if (low == "off") low = "none";
                        if (low == "auto" || low == "none" || low == "minimal" || low == "low" || low == "medium" || low == "high")
                            cfg.AiPolishReasoningEffort = low;
                    }
                    else if (key == "max_context_tokens")
                    {
                        int v;
                        if (int.TryParse(val, out v) && v >= 0) cfg.AiPolishMaxContextTokens = v;
                    }
                    else if (key == "max_tokens")
                    {
                        int v;
                        if (int.TryParse(val, out v) && v >= 1) cfg.AiPolishMaxTokens = v;
                    }
                    else if (key == "temperature")
                    {
                        double v;
                        if (double.TryParse(val, System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out v) && v >= 0.0 && v <= 2.0)
                            cfg.AiPolishTemperature = v;
                    }
                    else if (key == "top_p")
                    {
                        double v;
                        if (double.TryParse(val, System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out v) && v > 0.0 && v <= 1.0)
                            cfg.AiPolishTopP = v;
                    }
                    else if (key == "presence_penalty")
                    {
                        double v;
                        if (double.TryParse(val, System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out v) && v >= -2.0 && v <= 2.0)
                            cfg.AiPolishPresencePenalty = v;
                    }
                    else if (key == "frequency_penalty")
                    {
                        double v;
                        if (double.TryParse(val, System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out v) && v >= -2.0 && v <= 2.0)
                            cfg.AiPolishFrequencyPenalty = v;
                    }
                    else if (key == "timeout_sec")
                    {
                        int v;
                        if (int.TryParse(val, out v) && v >= 5 && v <= 600) cfg.AiPolishTimeoutSec = v;
                    }
                    else if (key == "polish_prompt" && !string.IsNullOrWhiteSpace(val))
                    {
                        cfg.AiPolishPrompt = val;
                    }
                }
            }
            return cfg;
        }

        private static string EscapeIniMultiline(string s)
        {
            if (string.IsNullOrEmpty(s)) return "\"\"";
            StringBuilder sb = new StringBuilder(s.Length + 16);
            sb.Append('"');
            foreach (char c in s)
            {
                if (c == '\\') sb.Append("\\\\");
                else if (c == '"') sb.Append("\\\"");
                else if (c == '\n') sb.Append("\\n");
                else if (c == '\t') sb.Append("\\t");
                else if (c == '\r') continue;
                else sb.Append(c);
            }
            sb.Append('"');
            return sb.ToString();
        }

        private static string UnescapeIniMultiline(string raw)
        {
            string s = (raw ?? "").Trim();
            if (string.IsNullOrEmpty(s)) return "";
            if ((s.StartsWith("\"", StringComparison.Ordinal) && s.EndsWith("\"", StringComparison.Ordinal) && s.Length >= 2) ||
                (s.StartsWith("'", StringComparison.Ordinal) && s.EndsWith("'", StringComparison.Ordinal) && s.Length >= 2))
            {
                s = s.Substring(1, s.Length - 2);
            }
            StringBuilder sb = new StringBuilder(s.Length);
            for (int i = 0; i < s.Length; i++)
            {
                if (s[i] == '\\' && i + 1 < s.Length)
                {
                    char nxt = s[i + 1];
                    if (nxt == 'n') { sb.Append('\n'); i++; continue; }
                    if (nxt == 'r') { i++; continue; }
                    if (nxt == 't') { sb.Append('\t'); i++; continue; }
                    if (nxt == '\\') { sb.Append('\\'); i++; continue; }
                    if (nxt == '"') { sb.Append('"'); i++; continue; }
                    if (nxt == '\'') { sb.Append('\''); i++; continue; }
                }
                sb.Append(s[i]);
            }
            return sb.ToString();
        }

        public static int ScanModelCount(string dir, params string[] extensions)
        {
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return 0;
            int count = 0;
            try
            {
                foreach (string f in Directory.GetFiles(dir))
                {
                    string ext = Path.GetExtension(f).ToLowerInvariant();
                    foreach (string allowed in extensions)
                    {
                        if (ext == allowed)
                        {
                            FileInfo fi = new FileInfo(f);
                            if (fi.Length > 0) count++;
                            break;
                        }
                    }
                }
            }
            catch { }
            return count;
        }
    }
}
