using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup
{
    internal enum InstallWorkflowMode
    {
        FreshInstall,
        UpgradePreserveConfig,
        Reconfigure
    }

    internal enum ModelConfigMode
    {
        AutoDownload,
        ManualPaths,
        Skip
    }

    internal sealed class SetupState
    {
        public string Version { get; set; }
        public bool IsDarkTheme { get; set; }
        public bool LicenseAccepted { get; set; }

        public bool HasValidExistingInstall { get; set; }
        public InstallWorkflowMode WorkflowMode { get; set; }

        public EnvironmentReport EnvReport { get; set; }
        public ExistingInstallInfo ExistingInstall { get; set; }

        public string InstallDir { get; set; }
        public string SelectedBackend { get; set; } // "CUDA" or "ROCm"

        public bool CoreInstallCompleted { get; set; }
        public bool CoreInstallSucceeded { get; set; }

        // Model config
        public ModelConfigMode ModelMode { get; set; }
        public ModelCatalogResult CatalogResult { get; set; }
        public List<string> SelectedDownloadRepoPaths { get; set; }
        public List<string> DownloadedModelFiles { get; set; }
        public bool ModelsDownloadedNow { get; set; }

        public string ManualDitPath { get; set; }
        public string ManualTePath { get; set; }
        public string ManualVaePath { get; set; }
        public string ManualLoraDir { get; set; }
        public string ManualEditLoraPath { get; set; }

        // Network & memory config
        public string Host { get; set; }
        public int Port { get; set; }
        public bool AutoOpenBrowser { get; set; }
        public bool AutoStartOnBoot { get; set; }
        public bool KeepDitOnGpu { get; set; }
        public bool RamUnique { get; set; }
        public bool TeaCache { get; set; }
        public double VramBudgetGb { get; set; }

        // Shortcuts
        public bool CreateDesktopShortcut { get; set; }
        public bool CreateStartMenuShortcut { get; set; }
        public bool CreatePicturesLink { get; set; }

        // AI Polish config
        public bool AiPolishEnabled { get; set; }
        public string AiPolishApiUrl { get; set; }
        public string AiPolishApiKey { get; set; }
        public string AiPolishModel { get; set; }
        public string AiPolishReasoningEffort { get; set; }
        public int AiPolishMaxContextTokens { get; set; }
        public int AiPolishMaxTokens { get; set; }
        public double AiPolishTemperature { get; set; }
        public double AiPolishTopP { get; set; }
        public double AiPolishPresencePenalty { get; set; }
        public double AiPolishFrequencyPenalty { get; set; }
        public int AiPolishTimeoutSec { get; set; }
        public string AiPolishPrompt { get; set; }

        public InstallManifest Manifest { get; set; }

        public SetupState()
        {
            Version = ReadEmbeddedText("version.txt", "0.0.12").Trim();
            IsDarkTheme = FluentTheme.IsSystemDarkTheme();
            ExistingInstall = RegistryHelper.ReadExistingInstall();

            string defaultDir = GetDefaultInstallDir();
            InstallDir = defaultDir;
            SelectedBackend = "CUDA";
            ModelMode = ModelConfigMode.AutoDownload;
            SelectedDownloadRepoPaths = new List<string>();
            DownloadedModelFiles = new List<string>();

            Host = "127.0.0.1";
            Port = 8189;
            AutoOpenBrowser = true;
            AutoStartOnBoot = false;
            KeepDitOnGpu = true;
            RamUnique = false;
            TeaCache = true;
            VramBudgetGb = 0.0;

            CreateDesktopShortcut = true;
            CreateStartMenuShortcut = true;
            CreatePicturesLink = true;

            AiPolishEnabled = false;
            AiPolishApiUrl = "";
            AiPolishApiKey = "";
            AiPolishModel = "";
            AiPolishReasoningEffort = "auto";
            AiPolishMaxContextTokens = 8192;
            AiPolishMaxTokens = 2048;
            AiPolishTemperature = 0.7;
            AiPolishTopP = 0.95;
            AiPolishPresencePenalty = 0.0;
            AiPolishFrequencyPenalty = 0.0;
            AiPolishTimeoutSec = 120;
            AiPolishPrompt = AiPolishDefaults.DefaultPrompt;

            // Validate existing install (Registry or default directory fallback)
            string candidateDir = (ExistingInstall != null && !string.IsNullOrEmpty(ExistingInstall.InstallDir))
                ? ExistingInstall.InstallDir
                : defaultDir;

            if (!string.IsNullOrEmpty(candidateDir) &&
                Directory.Exists(candidateDir) &&
                File.Exists(Path.Combine(candidateDir, "cmoss.exe")))
            {
                HasValidExistingInstall = true;
                WorkflowMode = InstallWorkflowMode.UpgradePreserveConfig;
                InstallDir = candidateDir;

                InstallManifest oldManifest = InstallManifest.Load(candidateDir);
                if (ExistingInstall == null)
                {
                    ExistingInstall = new ExistingInstallInfo
                    {
                        InstallDir = candidateDir,
                        Version = oldManifest != null ? oldManifest.Version : "",
                        Backend = oldManifest != null ? oldManifest.Backend : "",
                        OutputDir = oldManifest != null ? oldManifest.OutputDir : Path.Combine(candidateDir, "outputs"),
                        ModelsDir = oldManifest != null ? oldManifest.ModelsDir : Path.Combine(candidateDir, "models")
                    };
                }

                // Determine backend
                if (!string.IsNullOrEmpty(ExistingInstall.Backend))
                    SelectedBackend = ExistingInstall.Backend;
                else if (oldManifest != null && !string.IsNullOrEmpty(oldManifest.Backend))
                    SelectedBackend = oldManifest.Backend;
                else if (File.Exists(Path.Combine(candidateDir, "amdhip64_7.dll")))
                    SelectedBackend = "ROCm";

                // Pre-populate existing config.ini settings for Reconfigure mode
                string iniPath = Path.Combine(candidateDir, "config.ini");
                if (File.Exists(iniPath))
                {
                    CmossConfig oldCfg = ConfigIniWriter.ReadIfExists(iniPath);
                    Host = oldCfg.Host;
                    Port = oldCfg.Port;
                    AutoOpenBrowser = oldCfg.AutoOpen;
                    KeepDitOnGpu = oldCfg.KeepDitOnGpu;
                    RamUnique = oldCfg.RamUnique;
                    TeaCache = oldCfg.TeaCache;
                    VramBudgetGb = oldCfg.VramBudgetGb;
                    ManualDitPath = !string.IsNullOrEmpty(oldCfg.DefaultDitPath) ? oldCfg.DefaultDitPath : oldCfg.DitDir;
                    ManualTePath = !string.IsNullOrEmpty(oldCfg.DefaultTePath) ? oldCfg.DefaultTePath : oldCfg.TeDir;
                    ManualVaePath = !string.IsNullOrEmpty(oldCfg.DefaultVaePath) ? oldCfg.DefaultVaePath : oldCfg.VaeDir;
                    ManualLoraDir = oldCfg.LoraDir;
                    ManualEditLoraPath = !string.IsNullOrEmpty(oldCfg.DefaultEditLoraPath) ? oldCfg.DefaultEditLoraPath : oldCfg.EditLoraDir;

                    AiPolishEnabled = oldCfg.AiPolishEnabled;
                    AiPolishApiUrl = oldCfg.AiPolishApiUrl ?? "";
                    AiPolishApiKey = oldCfg.AiPolishApiKey ?? "";
                    AiPolishModel = oldCfg.AiPolishModel ?? "";
                    AiPolishReasoningEffort = string.IsNullOrWhiteSpace(oldCfg.AiPolishReasoningEffort) ? "auto" : oldCfg.AiPolishReasoningEffort;
                    AiPolishMaxContextTokens = oldCfg.AiPolishMaxContextTokens;
                    AiPolishMaxTokens = oldCfg.AiPolishMaxTokens;
                    AiPolishTemperature = oldCfg.AiPolishTemperature;
                    AiPolishTopP = oldCfg.AiPolishTopP;
                    AiPolishPresencePenalty = oldCfg.AiPolishPresencePenalty;
                    AiPolishFrequencyPenalty = oldCfg.AiPolishFrequencyPenalty;
                    AiPolishTimeoutSec = oldCfg.AiPolishTimeoutSec;
                    AiPolishPrompt = string.IsNullOrWhiteSpace(oldCfg.AiPolishPrompt) ? AiPolishDefaults.DefaultPrompt : oldCfg.AiPolishPrompt;
                }

                if (oldManifest != null)
                {
                    AutoStartOnBoot = oldManifest.AutoStartRegistered;
                }
            }
            else
            {
                HasValidExistingInstall = false;
                WorkflowMode = InstallWorkflowMode.FreshInstall;
            }
        }

        public static string GetDefaultInstallDir()
        {
            return Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Programs",
                "cMOSS");
        }

        public static string ReadEmbeddedText(string resourceName, string fallback)
        {
            try
            {
                Assembly asm = Assembly.GetExecutingAssembly();
                using (Stream s = asm.GetManifestResourceStream(resourceName))
                {
                    if (s == null) return fallback;
                    using (StreamReader sr = new StreamReader(s, System.Text.Encoding.UTF8))
                    {
                        return sr.ReadToEnd();
                    }
                }
            }
            catch
            {
                return fallback;
            }
        }

        public static bool HasEmbeddedResource(string resourceName)
        {
            try
            {
                return Assembly.GetExecutingAssembly().GetManifestResourceInfo(resourceName) != null;
            }
            catch
            {
                return false;
            }
        }

        public CmossConfig BuildCmossConfig()
        {
            string modelsRoot = Path.Combine(InstallDir, "models");
            string defaultDitDir = Path.Combine(modelsRoot, "diffusion_models");
            string defaultTeDir = Path.Combine(modelsRoot, "text_encoders");
            string defaultVaeDir = Path.Combine(modelsRoot, "vae");
            string defaultLoraDir = Path.Combine(modelsRoot, "loras");
            string defaultEditLoraDir = Path.Combine(modelsRoot, "edit_loras");

            CmossConfig cfg = new CmossConfig
            {
                Host = string.IsNullOrWhiteSpace(Host) ? "127.0.0.1" : Host.Trim(),
                Port = (Port >= 1 && Port <= 65535) ? Port : 8189,
                AutoOpen = AutoOpenBrowser,
                KeepDitOnGpu = KeepDitOnGpu,
                RamUnique = RamUnique,
                TeaCache = TeaCache,
                VramBudgetGb = VramBudgetGb,
                OutputDir = Path.Combine(InstallDir, "outputs"),
                DitDir = defaultDitDir,
                TeDir = defaultTeDir,
                VaeDir = defaultVaeDir,
                LoraDir = defaultLoraDir,
                EditLoraDir = defaultEditLoraDir,
                DefaultEditLoraPath = "",
                AiPolishEnabled = AiPolishEnabled,
                AiPolishApiUrl = (AiPolishApiUrl ?? "").Trim(),
                AiPolishApiKey = (AiPolishApiKey ?? "").Trim(),
                AiPolishModel = (AiPolishModel ?? "").Trim(),
                AiPolishReasoningEffort = string.IsNullOrWhiteSpace(AiPolishReasoningEffort) ? "auto" : AiPolishReasoningEffort.Trim().ToLowerInvariant(),
                AiPolishMaxContextTokens = Math.Max(0, AiPolishMaxContextTokens),
                AiPolishMaxTokens = Math.Max(1, AiPolishMaxTokens),
                AiPolishTemperature = AiPolishTemperature,
                AiPolishTopP = AiPolishTopP,
                AiPolishPresencePenalty = AiPolishPresencePenalty,
                AiPolishFrequencyPenalty = AiPolishFrequencyPenalty,
                AiPolishTimeoutSec = Math.Max(5, Math.Min(600, AiPolishTimeoutSec)),
                AiPolishPrompt = string.IsNullOrWhiteSpace(AiPolishPrompt) ? AiPolishDefaults.DefaultPrompt : AiPolishPrompt
            };

            if (ModelMode == ModelConfigMode.ManualPaths)
            {
                if (!string.IsNullOrWhiteSpace(ManualDitPath))
                {
                    string p = ManualDitPath.Trim();
                    if (Directory.Exists(p))
                    {
                        cfg.DitDir = p;
                        cfg.DefaultDitPath = "";
                    }
                    else if (File.Exists(p))
                    {
                        cfg.DitDir = Path.GetDirectoryName(p);
                        cfg.DefaultDitPath = p;
                    }
                }

                if (!string.IsNullOrWhiteSpace(ManualTePath))
                {
                    string p = ManualTePath.Trim();
                    if (Directory.Exists(p))
                    {
                        cfg.TeDir = p;
                        cfg.DefaultTePath = "";
                    }
                    else if (File.Exists(p))
                    {
                        cfg.TeDir = Path.GetDirectoryName(p);
                        cfg.DefaultTePath = p;
                    }
                }

                if (!string.IsNullOrWhiteSpace(ManualVaePath))
                {
                    string p = ManualVaePath.Trim();
                    if (Directory.Exists(p))
                    {
                        cfg.VaeDir = p;
                        cfg.DefaultVaePath = "";
                    }
                    else if (File.Exists(p))
                    {
                        cfg.VaeDir = Path.GetDirectoryName(p);
                        cfg.DefaultVaePath = p;
                    }
                }

                // Requirement 4: If user did not select LoRA path, store/use models\loras under install dir
                if (!string.IsNullOrWhiteSpace(ManualLoraDir))
                {
                    cfg.LoraDir = ManualLoraDir.Trim();
                }
                else
                {
                    cfg.LoraDir = defaultLoraDir;
                }

                if (!string.IsNullOrWhiteSpace(ManualEditLoraPath))
                {
                    string ep = ManualEditLoraPath.Trim();
                    if (Directory.Exists(ep))
                    {
                        cfg.EditLoraDir = ep;
                        cfg.DefaultEditLoraPath = "";
                    }
                    else if (File.Exists(ep))
                    {
                        cfg.EditLoraDir = defaultEditLoraDir;
                        cfg.DefaultEditLoraPath = ep;
                    }
                }
            }
            else if (ModelMode == ModelConfigMode.AutoDownload)
            {
                // Auto-download mode: models go into <InstallDir>\models\*
                foreach (string f in DownloadedModelFiles)
                {
                    string low = f.ToLowerInvariant();
                    if (low.Contains("diffusion_models") && string.IsNullOrEmpty(cfg.DefaultDitPath))
                        cfg.DefaultDitPath = f;
                    else if (low.Contains("text_encoders") && string.IsNullOrEmpty(cfg.DefaultTePath))
                        cfg.DefaultTePath = f;
                    else if (low.Contains("\\vae\\") && string.IsNullOrEmpty(cfg.DefaultVaePath))
                        cfg.DefaultVaePath = f;
                    else if (low.Contains("\\edit_loras\\") && string.IsNullOrEmpty(cfg.DefaultEditLoraPath))
                        cfg.DefaultEditLoraPath = f;
                }
            }
            // Skip mode uses default <InstallDir>\models\* directories already initialized above.

            return cfg;
        }
    }
}
