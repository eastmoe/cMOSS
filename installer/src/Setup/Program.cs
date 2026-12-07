using System;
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

                // 4. Verify config.ini contents & Requirement 4 lora_dir fallback
                CmossConfig parsedCfg = ConfigIniWriter.ReadIfExists(iniPath);
                string expectedLora = Path.Combine(installDir, "models", "loras");
                if (!string.Equals(parsedCfg.LoraDir, expectedLora, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidOperationException("lora_dir mismatch: " + parsedCfg.LoraDir + " != " + expectedLora);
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
                ConfigIniWriter.Write(iniPath, customCfg);

                SetupState upgradeState = new SetupState();
                upgradeState.InstallDir = installDir;
                upgradeState.SelectedBackend = env.RecommendedBackend;
                upgradeState.WorkflowMode = InstallWorkflowMode.UpgradePreserveConfig;
                PayloadInstaller.InstallCore(upgradeState, false, CancellationToken.None, null, null);

                CmossConfig afterUpgrade = ConfigIniWriter.ReadIfExists(iniPath);
                if (afterUpgrade.Port != 9999 || afterUpgrade.LoraDir != @"C:\custom\loras")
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
    }
}
