using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Threading;
using System.Windows;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup
{
    internal static class Program
    {
        [STAThread]
        public static int Main(string[] args)
        {
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12 | (SecurityProtocolType)3072;

            if (args != null && args.Length > 0)
            {
                if (string.Equals(args[0], "--verify-ui", StringComparison.OrdinalIgnoreCase))
                {
                    return RunVerifyUi();
                }
                if (string.Equals(args[0], "--self-test", StringComparison.OrdinalIgnoreCase))
                {
                    string dir = args.Length > 1 ? args[1] : Path.Combine(Path.GetTempPath(), "cmoss-selftest-" + Guid.NewGuid().ToString("N"));
                    return RunSelfTest(dir);
                }
            }

            Application app = new Application();
            SetupState state = new SetupState();
            SetupWindow win = new SetupWindow(state);
            app.Run(win);
            return 0;
        }

        private static int RunVerifyUi()
        {
            try
            {
                Application app = new Application();
                SetupState state = new SetupState();
                state.EnvReport = GpuDetector.Detect();
                SetupWindow win = new SetupWindow(state);
                win.VerifyAllPagesForTest();
                win.Close();
                Console.WriteLine("SETUP_VERIFY_UI_OK");
                return 0;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("SETUP_VERIFY_UI_FAILED: " + ex);
                return 1;
            }
        }

        private static int RunSelfTest(string rootTemp)
        {
            try
            {
                Directory.CreateDirectory(rootTemp);
                string installDir = Path.Combine(rootTemp, "Program");
                string fakePicLink = Path.Combine(rootTemp, "Pictures_cMOSS_Outputs");

                // 1. GPU detection
                EnvironmentReport env = GpuDetector.Detect();
                Console.WriteLine("OS=" + env.OsName);
                Console.WriteLine("GPUs=" + env.Gpus.Count + " RecommendedBackend=" + env.RecommendedBackend);
                foreach (GpuInfo g in env.Gpus)
                {
                    Console.WriteLine(string.Format("  GPU: {0} | VRAM={1} | Driver={2} | Backend={3}",
                        g.Name, FluentTheme.FormatBytes(g.VramBytes), g.DriverVersion, g.RecommendedBackend));
                }

                // 1b. GPU adapter deduplication unit checks
                RunGpuDeduplicationSelfTests();

                // 2. ModelScope catalog
                ModelCatalogResult cat = ModelCatalog.FetchCatalog(env.MaxCompatibleVramBytes);
                Console.WriteLine("ModelCatalog: FromLiveApi=" + cat.FromLiveApi + " Count=" + cat.Items.Count);
                if (cat.Items.Count < 5) throw new InvalidOperationException("ModelCatalog returned too few items");

                // 3. Payload install (isolated: writeSystemArtifacts=false so real HKCU & real Pictures are untouched)
                SetupState state = new SetupState();
                state.InstallDir = installDir;
                state.SelectedBackend = env.RecommendedBackend;
                state.ModelMode = ModelConfigMode.ManualPaths;
                state.ManualLoraDir = ""; // Verify Requirement 4 default fallback
                state.RamUnique = false;
                state.AiPolishEnabled = false;
                if (new CmossConfig().AiPolishEnabled)
                {
                    throw new InvalidOperationException("CmossConfig default AiPolishEnabled must be false");
                }

                InstallManifest manifest = PayloadInstaller.InstallCore(
                    state,
                    false,
                    CancellationToken.None,
                    null,
                    (line) => Console.WriteLine("  [install] " + line));

                string cmossExe = Path.Combine(installDir, "cmoss.exe");
                string uninstExe = Path.Combine(installDir, "Uninstall.exe");
                string iniPath = Path.Combine(installDir, "config.ini");
                if (!File.Exists(cmossExe)) throw new FileNotFoundException("cmoss.exe missing", cmossExe);
                if (!File.Exists(uninstExe)) throw new FileNotFoundException("Uninstall.exe missing", uninstExe);
                if (!File.Exists(iniPath)) throw new FileNotFoundException("config.ini missing", iniPath);

                // 4. Verify config.ini contents & Requirement 4 lora_dir fallback & AI Polish defaults
                CmossConfig parsedCfg = ConfigIniWriter.ReadIfExists(iniPath);
                if (parsedCfg.RamUnique)
                {
                    throw new InvalidOperationException("Expected default ram_unique=false in generated config.ini");
                }
                if (!File.ReadAllText(iniPath).Contains("tea_cache = true") || !parsedCfg.TeaCache)
                {
                    throw new InvalidOperationException("Expected default tea_cache=true in generated config.ini");
                }
                if (parsedCfg.AiPolishEnabled)
                {
                    throw new InvalidOperationException("Expected default ai_polish.enabled=false in generated config.ini");
                }
                string expectedLora = Path.Combine(installDir, "models", "loras");
                if (!string.Equals(parsedCfg.LoraDir, expectedLora, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidOperationException("lora_dir mismatch: " + parsedCfg.LoraDir + " != " + expectedLora);
                }
                string expectedEditLora = Path.Combine(installDir, "models", "edit_loras");
                if (!string.Equals(parsedCfg.EditLoraDir, expectedEditLora, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidOperationException("edit_lora_dir mismatch: " + parsedCfg.EditLoraDir + " != " + expectedEditLora);
                }
                if (!Directory.Exists(expectedEditLora))
                {
                    throw new DirectoryNotFoundException("edit_loras directory missing: " + expectedEditLora);
                }

                // 4b. Verify OpenAiPolishTester strict CoT filtering & URL normalization & INI round-trip
                if (OpenAiPolishTester.NormalizeChatCompletionsUrl("https://api.openai.com/v1/") != "https://api.openai.com/v1/chat/completions")
                    throw new InvalidOperationException("URL normalization failed for /v1/");
                if (OpenAiPolishTester.NormalizeChatCompletionsUrl("http://127.0.0.1:11434") != "http://127.0.0.1:11434/v1/chat/completions")
                    throw new InvalidOperationException("URL normalization failed for root URL");
                if (OpenAiPolishTester.StripThinkingStrict("<think>internal</think>Final \"prompt\"\nline 2") != "Final \"prompt\"\nline 2")
                    throw new InvalidOperationException("StripThinkingStrict failed on paired <think>");
                if (OpenAiPolishTester.StripThinkingStrict("<|channel>thought\nreasoning\n<channel|>OK") != "OK")
                    throw new InvalidOperationException("StripThinkingStrict failed on Gemma 4 channel");
                if (OpenAiPolishTester.StripThinkingStrict("orphan reasoning</think>\nClean") != "Clean")
                    throw new InvalidOperationException("StripThinkingStrict failed on orphaned </think>");
                if (OpenAiPolishTester.StripThinkingStrict("Clean<thought>unclosed") != "Clean")
                    throw new InvalidOperationException("StripThinkingStrict failed on unclosed <thought>");

                parsedCfg.AiPolishEnabled = true;
                parsedCfg.AiPolishApiUrl = "http://127.0.0.1:11434/v1";
                parsedCfg.AiPolishApiKey = "";
                parsedCfg.AiPolishModel = "qwen3.5:27b";
                parsedCfg.AiPolishReasoningEffort = "low";
                parsedCfg.AiPolishPrompt = "Line 1 \"quoted\"\nLine 2 \\ slash";
                ConfigIniWriter.Write(iniPath, parsedCfg);
                CmossConfig roundTripAi = ConfigIniWriter.ReadIfExists(iniPath);
                if (!roundTripAi.AiPolishEnabled ||
                    roundTripAi.AiPolishApiUrl != "http://127.0.0.1:11434/v1" ||
                    roundTripAi.AiPolishApiKey != "" ||
                    roundTripAi.AiPolishModel != "qwen3.5:27b" ||
                    roundTripAi.AiPolishReasoningEffort != "low" ||
                    roundTripAi.AiPolishPrompt != "Line 1 \"quoted\"\nLine 2 \\ slash")
                {
                    throw new InvalidOperationException("AI Polish config.ini round-trip mismatch");
                }

                // 4c. Verify full merged MOSS-Image Skill default prompt survives INI round-trip byte-for-byte
                roundTripAi.AiPolishPrompt = AiPolishDefaults.DefaultPrompt;
                ConfigIniWriter.Write(iniPath, roundTripAi);
                CmossConfig defaultSkillRoundTrip = ConfigIniWriter.ReadIfExists(iniPath);
                if (defaultSkillRoundTrip.AiPolishPrompt != AiPolishDefaults.DefaultPrompt)
                {
                    throw new InvalidOperationException("Default merged MOSS-Image skill prompt round-trip mismatch");
                }

                // 5. Verify Junction safety (Create + sample.png + RemoveDirectoryLink must preserve outputs/sample.png)
                string outputsDir = Path.Combine(installDir, "outputs");
                string samplePng = Path.Combine(outputsDir, "sample.png");
                File.WriteAllText(samplePng, "PNG_TEST_DATA");

                // Test CreatePicturesOutputsLink-equivalent junction directly in temp
                string lnkFile = Path.Combine(rootTemp, "cMOSS.lnk");
                ShortcutHelper.CreateShellShortcut(lnkFile, cmossExe, "--config \"" + iniPath + "\"", installDir, "cMOSS", Path.Combine(installDir, "cmoss.ico"));
                if (!File.Exists(lnkFile)) throw new FileNotFoundException("Shortcut .lnk was not created", lnkFile);

                // Test junction via ShortcutHelper.RemoveDirectoryLink on an NTFS junction created by cmd mklink /J
                System.Diagnostics.ProcessStartInfo psi = new System.Diagnostics.ProcessStartInfo
                {
                    FileName = "cmd.exe",
                    Arguments = string.Format("/c mklink /J \"{0}\" \"{1}\"", fakePicLink, outputsDir),
                    CreateNoWindow = true,
                    UseShellExecute = false
                };
                using (var p = System.Diagnostics.Process.Start(psi))
                {
                    p.WaitForExit(5000);
                }
                if (!File.Exists(Path.Combine(fakePicLink, "sample.png")))
                {
                    throw new InvalidOperationException("Junction did not resolve sample.png");
                }
                ShortcutHelper.RemoveDirectoryLink(fakePicLink, "junction");
                if (Directory.Exists(fakePicLink))
                {
                    throw new InvalidOperationException("RemoveDirectoryLink failed to remove junction");
                }
                if (!File.Exists(samplePng))
                {
                    throw new InvalidOperationException("CRITICAL: RemoveDirectoryLink deleted target file in outputs!");
                }

                // 6. Verify UpgradePreserveConfig preserves custom config.ini & outputs
                CmossConfig customCfg = ConfigIniWriter.ReadIfExists(iniPath);
                customCfg.Port = 9999;
                customCfg.LoraDir = @"C:\custom\loras";
                customCfg.RamUnique = true;
                customCfg.TeaCache = false;
                ConfigIniWriter.Write(iniPath, customCfg);

                SetupState upgradeState = new SetupState();
                upgradeState.InstallDir = installDir;
                upgradeState.SelectedBackend = env.RecommendedBackend;
                upgradeState.WorkflowMode = InstallWorkflowMode.UpgradePreserveConfig;
                PayloadInstaller.InstallCore(upgradeState, false, CancellationToken.None, null, null);

                CmossConfig afterUpgrade = ConfigIniWriter.ReadIfExists(iniPath);
                if (afterUpgrade.Port != 9999 || afterUpgrade.LoraDir != @"C:\custom\loras" ||
                    !afterUpgrade.RamUnique || afterUpgrade.TeaCache)
                {
                    throw new InvalidOperationException("UpgradePreserveConfig overwrote custom config.ini!");
                }
                if (!File.Exists(samplePng))
                {
                    throw new InvalidOperationException("UpgradePreserveConfig deleted sample.png!");
                }

                Console.WriteLine("SETUP_SELF_TEST_OK");
                return 0;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("SETUP_SELF_TEST_FAILED: " + ex);
                return 1;
            }
        }

        private static void RunGpuDeduplicationSelfTests()
        {
            const ulong gb8 = 8UL * 1024UL * 1024UL * 1024UL;
            const ulong gb24 = 24UL * 1024UL * 1024UL * 1024UL;

            // 1. Single GPU duplicated with same LUID -> count == 1
            var case1 = new List<GpuDetector.DxgiAdapterInfo>
            {
                new GpuDetector.DxgiAdapterInfo { Description = "NVIDIA GeForce RTX 3070 Laptop GPU", VendorId = 0x10DE, DeviceId = 0x249D, DedicatedVram = gb8, AdapterLuid = 0x1234 },
                new GpuDetector.DxgiAdapterInfo { Description = "NVIDIA GeForce RTX 3070 Laptop GPU", VendorId = 0x10DE, DeviceId = 0x249D, DedicatedVram = gb8, AdapterLuid = 0x1234 }
            };
            var res1 = GpuDetector.DeduplicateAdapters(case1, new Dictionary<string, int>(), -1);
            if (res1.Count != 1) throw new InvalidOperationException("Dedup test 1 failed: expected 1, got " + res1.Count);

            // 2. Single GPU duplicated with different LUIDs (0 VRAM + 8 GB VRAM), pciDeviceCounts = 1, nvmlDeviceCount = 1 -> count == 1, kept 8 GB
            var case2 = new List<GpuDetector.DxgiAdapterInfo>
            {
                new GpuDetector.DxgiAdapterInfo { Description = "NVIDIA GeForce RTX 3070 Laptop GPU", VendorId = 0x10DE, DeviceId = 0x249D, DedicatedVram = 0, AdapterLuid = 0x1111 },
                new GpuDetector.DxgiAdapterInfo { Description = "NVIDIA GeForce RTX 3070 Laptop GPU", VendorId = 0x10DE, DeviceId = 0x249D, DedicatedVram = gb8, AdapterLuid = 0x2222 }
            };
            var pci2 = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            pci2["VEN_10DE&DEV_249D"] = 1;
            var res2 = GpuDetector.DeduplicateAdapters(case2, pci2, 1);
            if (res2.Count != 1 || res2[0].DedicatedVram != gb8)
                throw new InvalidOperationException("Dedup test 2 failed: count=" + res2.Count);

            // 3. Single NVIDIA GPU duplicated with different LUIDs, empty pciDeviceCounts, nvmlDeviceCount = 1 -> count == 1
            var case3 = new List<GpuDetector.DxgiAdapterInfo>
            {
                new GpuDetector.DxgiAdapterInfo { Description = "NVIDIA GeForce RTX 3070 Laptop GPU", VendorId = 0x10DE, DeviceId = 0x249D, DedicatedVram = gb8, AdapterLuid = 0x1111 },
                new GpuDetector.DxgiAdapterInfo { Description = "NVIDIA GeForce RTX 3070 Laptop GPU", VendorId = 0x10DE, DeviceId = 0x249D, DedicatedVram = gb8, AdapterLuid = 0x2222 }
            };
            var res3 = GpuDetector.DeduplicateAdapters(case3, new Dictionary<string, int>(), 1);
            if (res3.Count != 1) throw new InvalidOperationException("Dedup test 3 failed: expected 1, got " + res3.Count);

            // 4. Genuine dual identical RTX 4090s with different LUIDs, pciDeviceCounts = 2, nvmlDeviceCount = 2 -> count == 2
            var case4 = new List<GpuDetector.DxgiAdapterInfo>
            {
                new GpuDetector.DxgiAdapterInfo { Description = "NVIDIA GeForce RTX 4090", VendorId = 0x10DE, DeviceId = 0x2684, DedicatedVram = gb24, AdapterLuid = 0x3333 },
                new GpuDetector.DxgiAdapterInfo { Description = "NVIDIA GeForce RTX 4090", VendorId = 0x10DE, DeviceId = 0x2684, DedicatedVram = gb24, AdapterLuid = 0x4444 }
            };
            var pci4 = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            pci4["VEN_10DE&DEV_2684"] = 2;
            var res4 = GpuDetector.DeduplicateAdapters(case4, pci4, 2);
            if (res4.Count != 2) throw new InvalidOperationException("Dedup test 4 failed: expected 2, got " + res4.Count);

            // 5. Single AMD GPU duplicated with different LUIDs, pciDeviceCounts = 1, nvmlDeviceCount = -1 -> count == 1
            var case5 = new List<GpuDetector.DxgiAdapterInfo>
            {
                new GpuDetector.DxgiAdapterInfo { Description = "AMD Radeon RX 7900 XTX", VendorId = 0x1002, DeviceId = 0x744C, DedicatedVram = gb24, AdapterLuid = 0x5555 },
                new GpuDetector.DxgiAdapterInfo { Description = "AMD Radeon RX 7900 XTX", VendorId = 0x1002, DeviceId = 0x744C, DedicatedVram = gb24, AdapterLuid = 0x6666 }
            };
            var pci5 = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            pci5["VEN_1002&DEV_744C"] = 1;
            var res5 = GpuDetector.DeduplicateAdapters(case5, pci5, -1);
            if (res5.Count != 1) throw new InvalidOperationException("Dedup test 5 failed: expected 1, got " + res5.Count);

            Console.WriteLine("GPU_DEDUP_SELF_TESTS_OK");
        }
    }
}
