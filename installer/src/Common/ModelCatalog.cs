using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Text;
using System.Web.Script.Serialization;

namespace cMOSS.Installer.Common
{
    internal enum ModelCategory
    {
        DiT,
        TextEncoder,
        VAE,
        EditLoRA,
        LoRA
    }

    internal sealed class ModelCatalogItem
    {
        public string RepoPath { get; set; }
        public string FileName { get; set; }
        public ModelCategory Category { get; set; }
        public long SizeBytes { get; set; }
        public string Description { get; set; }
        public bool IsRecommended { get; set; }

        public string LocalSubDir
        {
            get
            {
                switch (Category)
                {
                    case ModelCategory.DiT: return "diffusion_models";
                    case ModelCategory.TextEncoder: return "text_encoders";
                    case ModelCategory.VAE: return "vae";
                    case ModelCategory.EditLoRA: return "edit_loras";
                    case ModelCategory.LoRA: return "loras";
                    default: return "";
                }
            }
        }

        public string DisplayLabel
        {
            get
            {
                string sz = SizeBytes > 0 ? FluentTheme.FormatBytes((ulong)SizeBytes) : "未知大小";
                return string.Format("{0} ({1})", FileName, sz);
            }
        }
    }

    internal sealed class ModelCatalogResult
    {
        public bool FromLiveApi { get; set; }
        public string StatusMessage { get; set; }
        public List<ModelCatalogItem> Items { get; set; }

        public ModelCatalogResult()
        {
            Items = new List<ModelCatalogItem>();
        }
    }

    internal static class ModelCatalog
    {
        private const string RepoApiUrl = "https://modelscope.cn/api/v1/models/comfy-org/moss-image/repo/files?Recursive=True";

        public static string GetPrimaryDownloadUrl(string repoPath)
        {
            string norm = repoPath.TrimStart('/');
            return "https://modelscope.cn/models/comfy-org/moss-image/resolve/master/" + norm;
        }

        public static string GetFallbackDownloadUrl(string repoPath)
        {
            string norm = repoPath.TrimStart('/');
            return "https://modelscope.cn/api/v1/models/comfy-org/moss-image/repo?Revision=master&FilePath=" + Uri.EscapeDataString(norm);
        }

        public static ModelCatalogResult FetchCatalog(ulong vramBytes)
        {
            ModelCatalogResult res = new ModelCatalogResult();
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(RepoApiUrl);
                req.Method = "GET";
                req.Timeout = 10000;
                req.ReadWriteTimeout = 10000;
                req.UserAgent = "cMOSS-Installer/1.0";

                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                using (Stream s = resp.GetResponseStream())
                using (StreamReader sr = new StreamReader(s, Encoding.UTF8))
                {
                    string json = sr.ReadToEnd();
                    JavaScriptSerializer ser = new JavaScriptSerializer();
                    ser.MaxJsonLength = 8 * 1024 * 1024;
                    var root = ser.DeserializeObject(json) as Dictionary<string, object>;
                    if (root != null && root.ContainsKey("Data"))
                    {
                        var data = root["Data"] as Dictionary<string, object>;
                        if (data != null && data.ContainsKey("Files"))
                        {
                            object[] files = data["Files"] as object[];
                            if (files != null)
                            {
                                foreach (object obj in files)
                                {
                                    var f = obj as Dictionary<string, object>;
                                    if (f == null) continue;
                                    string path = f.ContainsKey("Path") ? Convert.ToString(f["Path"]) : "";
                                    string name = f.ContainsKey("Name") ? Convert.ToString(f["Name"]) : Path.GetFileName(path);
                                    string type = f.ContainsKey("Type") ? Convert.ToString(f["Type"]) : "";
                                    long size = 0;
                                    if (f.ContainsKey("Size") && f["Size"] != null)
                                    {
                                        long.TryParse(Convert.ToString(f["Size"]), out size);
                                    }

                                    if (type == "tree" || string.IsNullOrEmpty(path)) continue;
                                    string lower = path.ToLowerInvariant();
                                    if (!lower.EndsWith(".safetensors") && !lower.EndsWith(".gguf")) continue;

                                    ModelCategory cat;
                                    if (lower.StartsWith("diffusion_models/")) cat = ModelCategory.DiT;
                                    else if (lower.StartsWith("text_encoders/")) cat = ModelCategory.TextEncoder;
                                    else if (lower.StartsWith("vae/")) cat = ModelCategory.VAE;
                                    else if (lower.StartsWith("loras/"))
                                    {
                                        string fnameLower = (name ?? "").ToLowerInvariant();
                                        cat = fnameLower.StartsWith("moss_image_edit")
                                            ? ModelCategory.EditLoRA
                                            : ModelCategory.LoRA;
                                    }
                                    else continue;

                                    res.Items.Add(new ModelCatalogItem
                                    {
                                        RepoPath = path,
                                        FileName = name,
                                        Category = cat,
                                        SizeBytes = size,
                                        Description = DescribeModel(name)
                                    });
                                }
                            }
                        }
                    }
                }

                if (res.Items.Count > 0)
                {
                    res.FromLiveApi = true;
                    res.StatusMessage = string.Format("已从 ModelScope 实时获取 {0} 个模型文件清单", res.Items.Count);
                    ApplyRecommendations(res.Items, vramBytes);
                    return res;
                }
            }
            catch (Exception ex)
            {
                res.StatusMessage = "连接 ModelScope 列表失败，已使用内置模型清单 (" + ex.Message + ")";
            }

            res.FromLiveApi = false;
            if (string.IsNullOrEmpty(res.StatusMessage))
            {
                res.StatusMessage = "已加载内置 ModelScope 模型清单";
            }
            res.Items = GetFallbackItems();
            ApplyRecommendations(res.Items, vramBytes);
            return res;
        }

        public static List<ModelCatalogItem> GetFallbackItems()
        {
            return new List<ModelCatalogItem>
            {
                new ModelCatalogItem { RepoPath = "diffusion_models/moss_image_sft_int8_convrot.safetensors", FileName = "moss_image_sft_int8_convrot.safetensors", Category = ModelCategory.DiT, SizeBytes = 5413698958L, Description = DescribeModel("moss_image_sft_int8_convrot.safetensors") },
                new ModelCatalogItem { RepoPath = "diffusion_models/moss_image_sft_bf16.safetensors", FileName = "moss_image_sft_bf16.safetensors", Category = ModelCategory.DiT, SizeBytes = 10164655808L, Description = DescribeModel("moss_image_sft_bf16.safetensors") },
                new ModelCatalogItem { RepoPath = "diffusion_models/moss_image_base_int8_convrot.safetensors", FileName = "moss_image_base_int8_convrot.safetensors", Category = ModelCategory.DiT, SizeBytes = 5413698958L, Description = DescribeModel("moss_image_base_int8_convrot.safetensors") },
                new ModelCatalogItem { RepoPath = "diffusion_models/moss_image_base_bf16.safetensors", FileName = "moss_image_base_bf16.safetensors", Category = ModelCategory.DiT, SizeBytes = 10164655808L, Description = DescribeModel("moss_image_base_bf16.safetensors") },

                new ModelCatalogItem { RepoPath = "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors", FileName = "qwen3.5_9b_w4a8_gptq.safetensors", Category = ModelCategory.TextEncoder, SizeBytes = 7343591088L, Description = DescribeModel("qwen3.5_9b_w4a8_gptq.safetensors") },
                new ModelCatalogItem { RepoPath = "text_encoders/qwen3.5_9b_int8_convrot.safetensors", FileName = "qwen3.5_9b_int8_convrot.safetensors", Category = ModelCategory.TextEncoder, SizeBytes = 9748121532L, Description = DescribeModel("qwen3.5_9b_int8_convrot.safetensors") },
                new ModelCatalogItem { RepoPath = "text_encoders/qwen3.5_9b_bf16.safetensors", FileName = "qwen3.5_9b_bf16.safetensors", Category = ModelCategory.TextEncoder, SizeBytes = 19306312328L, Description = DescribeModel("qwen3.5_9b_bf16.safetensors") },

                new ModelCatalogItem { RepoPath = "vae/flux2-vae_small.safetensors", FileName = "flux2-vae_small.safetensors", Category = ModelCategory.VAE, SizeBytes = 249521340L, Description = DescribeModel("flux2-vae_small.safetensors") },
                new ModelCatalogItem { RepoPath = "vae/flux2-vae.safetensors", FileName = "flux2-vae.safetensors", Category = ModelCategory.VAE, SizeBytes = 336211292L, Description = DescribeModel("flux2-vae.safetensors") },

                new ModelCatalogItem { RepoPath = "loras/moss_image_color_depth_control.safetensors", FileName = "moss_image_color_depth_control.safetensors", Category = ModelCategory.LoRA, SizeBytes = 313063368L, Description = DescribeModel("moss_image_color_depth_control.safetensors") },
                new ModelCatalogItem { RepoPath = "loras/moss_image_edit_lora_rank_64_bf16.safetensors", FileName = "moss_image_edit_lora_rank_64_bf16.safetensors", Category = ModelCategory.EditLoRA, SizeBytes = 297382216L, Description = DescribeModel("moss_image_edit_lora_rank_64_bf16.safetensors") }
            };
        }

        private static string DescribeModel(string fileName)
        {
            string l = (fileName ?? "").ToLowerInvariant();
            if (l == "moss_image_sft_int8_convrot.safetensors") return "SFT 量化版（推荐，显存占用低、速度更快）";
            if (l == "moss_image_sft_bf16.safetensors") return "SFT 全精度 BF16（画质最佳，需较大显存）";
            if (l == "moss_image_base_int8_convrot.safetensors") return "Base 量化版（适合搭配 LoRA 微调）";
            if (l == "moss_image_base_bf16.safetensors") return "Base 全精度 BF16";
            if (l == "qwen3.5_9b_w4a8_gptq.safetensors") return "W4A8 GPTQ 量化（推荐 8-12GB 显存）";
            if (l == "qwen3.5_9b_int8_convrot.safetensors") return "INT8 ConvRot 量化（均衡画质与显存）";
            if (l == "qwen3.5_9b_bf16.safetensors") return "全精度 BF16（需 20GB+ 显存/内存）";
            if (l == "flux2-vae.safetensors") return "标准 FLUX.2 VAE";
            if (l == "flux2-vae_small.safetensors") return "轻量 FLUX.2 VAE Small";
            if (l == "moss_image_color_depth_control.safetensors") return "色彩与深度控制 LoRA（可选）";
            if (l == "moss_image_edit_lora_rank_64_bf16.safetensors") return "官方图像编辑 LoRA Rank-64（推荐，启用图片编辑功能）";
            return "";
        }

        public static ModelCatalogItem GetDefaultEditLoraItem(ModelCatalogResult catalog)
        {
            if (catalog != null && catalog.Items != null)
            {
                foreach (ModelCatalogItem item in catalog.Items)
                {
                    if (item.Category == ModelCategory.EditLoRA) return item;
                }
            }
            foreach (ModelCatalogItem item in GetFallbackItems())
            {
                if (item.Category == ModelCategory.EditLoRA) return item;
            }
            return null;
        }

        private static void ApplyRecommendations(List<ModelCatalogItem> items, ulong vramBytes)
        {
            double vramGb = vramBytes / (1024.0 * 1024.0 * 1024.0);
            string recDit = "moss_image_sft_int8_convrot.safetensors";
            string recTe = (vramGb > 0 && vramGb <= 12.5)
                ? "qwen3.5_9b_w4a8_gptq.safetensors"
                : "qwen3.5_9b_int8_convrot.safetensors";
            string recVae = "flux2-vae_small.safetensors";
            string recEditLora = "moss_image_edit_lora_rank_64_bf16.safetensors";

            foreach (ModelCatalogItem item in items)
            {
                string l = item.FileName.ToLowerInvariant();
                item.IsRecommended = (l == recDit || l == recTe || l == recVae || l == recEditLora);
            }
        }
    }
}
