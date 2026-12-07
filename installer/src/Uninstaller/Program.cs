using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Uninstaller
{
    internal static class Program
    {
        [STAThread]
        public static int Main(string[] args)
        {
            bool isWorker = false;
            bool isQuiet = false;
            bool isVerifyUi = false;
            bool isSelfTest = false;
            string installDirArg = null;
            string selfTestDir = null;

            if (args != null)
            {
                for (int i = 0; i < args.Length; i++)
                {
                    string a = args[i];
                    if (string.Equals(a, "--worker", StringComparison.OrdinalIgnoreCase)) isWorker = true;
                    else if (string.Equals(a, "--quiet", StringComparison.OrdinalIgnoreCase)) isQuiet = true;
                    else if (string.Equals(a, "--verify-ui", StringComparison.OrdinalIgnoreCase)) isVerifyUi = true;
                    else if (string.Equals(a, "--self-test", StringComparison.OrdinalIgnoreCase))
                    {
                        isSelfTest = true;
                        if (i + 1 < args.Length) selfTestDir = args[++i];
                    }
                    else if (string.Equals(a, "--install-dir", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    {
                        installDirArg = args[++i];
                    }
                }
            }

            if (isVerifyUi)
            {
                try
                {
                    Application app = new Application();
                    UninstallScanResult scan = UninstallEngine.Scan(installDirArg);
                    UninstallWindow win = new UninstallWindow(scan);
                    win.VerifyViewsForTest();
                    win.Close();
                    Console.WriteLine("UNINSTALL_VERIFY_UI_OK");
                    return 0;
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine("UNINSTALL_VERIFY_UI_FAILED: " + ex);
                    return 1;
                }
            }

            if (isSelfTest)
            {
                return RunSelfTest(selfTestDir);
            }

            string currentExe = Assembly.GetExecutingAssembly().Location;
            string exeDir = Path.GetDirectoryName(currentExe) ?? "";

            // Self-copy to %TEMP% so Uninstall.exe inside InstallDir can be deleted cleanly
            if (!isWorker && !isQuiet && !string.IsNullOrEmpty(exeDir))
            {
                string targetDir = installDirArg;
                if (string.IsNullOrEmpty(targetDir))
                {
                    ExistingInstallInfo reg = RegistryHelper.ReadExistingInstall();
                    targetDir = (reg != null && !string.IsNullOrEmpty(reg.InstallDir)) ? reg.InstallDir : exeDir;
                }

                string normExeDir = Path.GetFullPath(exeDir).TrimEnd('\\');
                string normTargetDir = Path.GetFullPath(targetDir).TrimEnd('\\');
                if (string.Equals(normExeDir, normTargetDir, StringComparison.OrdinalIgnoreCase))
                {
                    string tempCopy = Path.Combine(Path.GetTempPath(), "cMOSS-Uninstall-" + Guid.NewGuid().ToString("N") + ".exe");
                    File.Copy(currentExe, tempCopy, true);
                    ProcessStartInfo psi = new ProcessStartInfo
                    {
                        FileName = tempCopy,
                        Arguments = string.Format("--worker --install-dir \"{0}\"", normTargetDir),
                        UseShellExecute = true
                    };
                    Process.Start(psi);
                    return 0;
                }
            }

            if (isQuiet)
            {
                UninstallScanResult scan = UninstallEngine.Scan(installDirArg);
                UninstallOptions opt = new UninstallOptions { RemoveProgram = true, RemoveModels = false, RemoveImages = false };
                UninstallExecutionReport rep = UninstallEngine.Execute(scan, opt, null, null);
                return rep.Success ? 0 : 1;
            }

            {
                Application app = new Application();
                UninstallScanResult scan = UninstallEngine.Scan(installDirArg);
                UninstallWindow win = new UninstallWindow(scan);
                app.Run(win);

                if (isWorker)
                {
                    ScheduleTempSelfDelete(currentExe);
                }
            }
            return 0;
        }

        private static void ScheduleTempSelfDelete(string tempExePath)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = "cmd.exe",
                    Arguments = string.Format("/c ping 127.0.0.1 -n 3 > nul & del /f /q \"{0}\"", tempExePath),
                    WindowStyle = ProcessWindowStyle.Hidden,
                    CreateNoWindow = true,
                    UseShellExecute = false
                };
                Process.Start(psi);
            }
            catch { }
        }

        private static int RunSelfTest(string testDir)
        {
            try
            {
                if (string.IsNullOrEmpty(testDir))
                {
                    testDir = Path.Combine(Path.GetTempPath(), "cmoss-uninst-test-" + Guid.NewGuid().ToString("N"));
                }

                // Case 1: Program only (preserve models & outputs)
                string case1 = Path.Combine(testDir, "case1");
                Directory.CreateDirectory(Path.Combine(case1, "models", "diffusion_models"));
                Directory.CreateDirectory(Path.Combine(case1, "outputs"));
                File.WriteAllText(Path.Combine(case1, "cmoss.exe"), "BIN");
                File.WriteAllText(Path.Combine(case1, "config.ini"), "[storage]\noutput_dir = outputs\n");
                File.WriteAllText(Path.Combine(case1, "models", "diffusion_models", "m.safetensors"), "MODEL");
                File.WriteAllText(Path.Combine(case1, "outputs", "img.png"), "IMG");

                UninstallScanResult s1 = UninstallEngine.Scan(case1);
                UninstallExecutionReport r1 = UninstallEngine.Execute(s1, new UninstallOptions
                {
                    RemoveProgram = true,
                    RemoveModels = false,
                    RemoveImages = false,
                    SkipSystemRegistryAndShortcuts = true
                }, null, null);

                if (!r1.Success) throw new InvalidOperationException("Case 1 failed: " + r1.ErrorMessage);
                if (File.Exists(Path.Combine(case1, "cmoss.exe"))) throw new InvalidOperationException("Case 1: cmoss.exe still exists");
                if (!File.Exists(Path.Combine(case1, "models", "diffusion_models", "m.safetensors"))) throw new InvalidOperationException("Case 1: model was deleted unexpectedly");
                if (!File.Exists(Path.Combine(case1, "outputs", "img.png"))) throw new InvalidOperationException("Case 1: output image was deleted unexpectedly");

                // Case 2: Remove Program + Models + Images
                UninstallScanResult s2 = UninstallEngine.Scan(case1);
                UninstallExecutionReport r2 = UninstallEngine.Execute(s2, new UninstallOptions
                {
                    RemoveProgram = true,
                    RemoveModels = true,
                    RemoveImages = true,
                    SkipSystemRegistryAndShortcuts = true
                }, null, null);

                if (!r2.Success) throw new InvalidOperationException("Case 2 failed: " + r2.ErrorMessage);
                if (Directory.Exists(case1)) throw new InvalidOperationException("Case 2: install dir still exists");

                Console.WriteLine("UNINSTALL_SELF_TEST_OK");
                return 0;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("UNINSTALL_SELF_TEST_FAILED: " + ex);
                return 1;
            }
        }
    }
}
