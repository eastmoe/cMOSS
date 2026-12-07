using System;
using System.Collections.Generic;
using System.IO;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Uninstaller
{
    internal sealed class UninstallScanResult
    {
        public string InstallDir { get; set; }
        public string ModelsDir { get; set; }
        public string OutputDir { get; set; }
        public string PicturesLinkPath { get; set; }
        public string PicturesLinkType { get; set; }
        public string DesktopShortcutPath { get; set; }
        public string StartMenuDir { get; set; }
        public string Version { get; set; }
        public string Backend { get; set; }

        public ulong ProgramSizeBytes { get; set; }
        public ulong ModelsSizeBytes { get; set; }
        public int ModelsFileCount { get; set; }
        public ulong ImagesSizeBytes { get; set; }
        public int ImagesFileCount { get; set; }

        public InstallManifest Manifest { get; set; }
    }

    internal sealed class UninstallOptions
    {
        public bool RemoveProgram { get; set; }
        public bool RemoveModels { get; set; }
        public bool RemoveImages { get; set; }
        public bool SkipSystemRegistryAndShortcuts { get; set; }
    }

    internal sealed class UninstallExecutionReport
    {
        public bool Success { get; set; }
        public bool InstallDirRemoved { get; set; }
        public List<string> PreservedPaths { get; set; }
        public string ErrorMessage { get; set; }

        public UninstallExecutionReport()
        {
            PreservedPaths = new List<string>();
        }
    }

    internal static class UninstallEngine
    {
        public static UninstallScanResult Scan(string overrideInstallDir)
        {
            ExistingInstallInfo regInfo = RegistryHelper.ReadExistingInstall();
            string installDir = overrideInstallDir;
            if (string.IsNullOrEmpty(installDir))
            {
                if (regInfo != null && !string.IsNullOrEmpty(regInfo.InstallDir))
                {
                    installDir = regInfo.InstallDir;
                }
                else
                {
                    installDir = Path.GetDirectoryName(System.Reflection.Assembly.GetExecutingAssembly().Location) ?? "";
                }
            }

            if (!string.IsNullOrEmpty(installDir))
            {
                installDir = Path.GetFullPath(installDir);
            }

            InstallManifest manifest = !string.IsNullOrEmpty(installDir) ? InstallManifest.Load(installDir) : null;
            CmossConfig cfg = !string.IsNullOrEmpty(installDir)
                ? ConfigIniWriter.ReadIfExists(Path.Combine(installDir, "config.ini"))
                : new CmossConfig();

            string modelsDir = (manifest != null && !string.IsNullOrEmpty(manifest.ModelsDir))
                ? manifest.ModelsDir
                : Path.Combine(installDir, "models");

            string outputDir = (manifest != null && !string.IsNullOrEmpty(manifest.OutputDir))
                ? manifest.OutputDir
                : (!string.IsNullOrEmpty(cfg.OutputDir)
                    ? (Path.IsPathRooted(cfg.OutputDir) ? cfg.OutputDir : Path.Combine(installDir, cfg.OutputDir))
                    : Path.Combine(installDir, "outputs"));

            UninstallScanResult scan = new UninstallScanResult
            {
                InstallDir = installDir,
                ModelsDir = modelsDir,
                OutputDir = outputDir,
                PicturesLinkPath = manifest != null ? manifest.PicturesLinkPath : (regInfo != null ? regInfo.PicturesLinkPath : ""),
                PicturesLinkType = manifest != null ? manifest.PicturesLinkType : (regInfo != null ? regInfo.PicturesLinkType : ""),
                DesktopShortcutPath = manifest != null ? manifest.DesktopShortcutPath : "",
                StartMenuDir = manifest != null ? manifest.StartMenuDir : "",
                Version = manifest != null ? manifest.Version : (regInfo != null ? regInfo.Version : ""),
                Backend = manifest != null ? manifest.Backend : (regInfo != null ? regInfo.Backend : ""),
                Manifest = manifest
            };

            if (Directory.Exists(installDir))
            {
                scan.ProgramSizeBytes = CalcProgramSize(installDir, modelsDir, outputDir);
            }
            if (Directory.Exists(modelsDir))
            {
                int cnt;
                scan.ModelsSizeBytes = CalcDirectorySize(modelsDir, out cnt);
                scan.ModelsFileCount = cnt;
            }
            if (Directory.Exists(outputDir))
            {
                int cnt;
                scan.ImagesSizeBytes = CalcDirectorySize(outputDir, out cnt);
                scan.ImagesFileCount = cnt;
            }

            return scan;
        }

        private static ulong CalcProgramSize(string installDir, string modelsDir, string outputDir)
        {
            ulong total = 0;
            try
            {
                string mNorm = Path.GetFullPath(modelsDir).TrimEnd('\\') + "\\";
                string oNorm = Path.GetFullPath(outputDir).TrimEnd('\\') + "\\";
                foreach (string file in Directory.GetFiles(installDir, "*", SearchOption.AllDirectories))
                {
                    string full = Path.GetFullPath(file);
                    if (full.StartsWith(mNorm, StringComparison.OrdinalIgnoreCase) ||
                        full.StartsWith(oNorm, StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }
                    try { total += (ulong)new FileInfo(full).Length; } catch { }
                }
            }
            catch { }
            return total;
        }

        private static ulong CalcDirectorySize(string dir, out int fileCount)
        {
            ulong total = 0;
            int cnt = 0;
            try
            {
                foreach (string file in Directory.GetFiles(dir, "*", SearchOption.AllDirectories))
                {
                    cnt++;
                    try { total += (ulong)new FileInfo(file).Length; } catch { }
                }
            }
            catch { }
            fileCount = cnt;
            return total;
        }

        public static UninstallExecutionReport Execute(
            UninstallScanResult scan,
            UninstallOptions opt,
            Action<int, string> onProgress,
            Action<string> onLog)
        {
            UninstallExecutionReport report = new UninstallExecutionReport();
            try
            {
                if (onProgress != null) onProgress(5, "检查运行中的 cMOSS 进程...");
                if (!string.IsNullOrEmpty(scan.InstallDir) && ProcessHelper.IsCmossRunningInDir(scan.InstallDir))
                {
                    int stopped = ProcessHelper.StopCmossInDir(scan.InstallDir);
                    if (onLog != null) onLog(string.Format("已停止 {0} 个正在运行的 cMOSS 进程", stopped));
                }

                // 1. Always remove Pictures link safely BEFORE touching outputs!
                if (!opt.SkipSystemRegistryAndShortcuts && opt.RemoveProgram)
                {
                    if (onProgress != null) onProgress(15, "移除快捷方式与图片文件夹软链接...");
                    if (!string.IsNullOrEmpty(scan.PicturesLinkPath))
                    {
                        ShortcutHelper.RemoveDirectoryLink(scan.PicturesLinkPath, scan.PicturesLinkType);
                        if (onLog != null) onLog("已移除图片文件夹快捷入口: " + scan.PicturesLinkPath);
                    }
                    else
                    {
                        string pics = Environment.GetFolderPath(Environment.SpecialFolder.MyPictures);
                        ShortcutHelper.RemoveDirectoryLink(Path.Combine(pics, "cMOSS Outputs"), "junction");
                        ShortcutHelper.RemoveDirectoryLink(Path.Combine(pics, "cMOSS Outputs.lnk"), "shortcut");
                    }

                    string deskLnk = !string.IsNullOrEmpty(scan.DesktopShortcutPath)
                        ? scan.DesktopShortcutPath
                        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "cMOSS.lnk");
                    if (File.Exists(deskLnk))
                    {
                        try { File.Delete(deskLnk); if (onLog != null) onLog("已删除桌面快捷方式: " + deskLnk); } catch { }
                    }

                    string startDir = !string.IsNullOrEmpty(scan.StartMenuDir)
                        ? scan.StartMenuDir
                        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "cMOSS");
                    if (Directory.Exists(startDir))
                    {
                        try { Directory.Delete(startDir, true); if (onLog != null) onLog("已删除开始菜单目录: " + startDir); } catch { }
                    }
                }

                // 2. Remove downloaded models if requested
                if (opt.RemoveModels)
                {
                    if (onProgress != null) onProgress(40, "删除已下载的模型文件...");
                    if (scan.Manifest != null && scan.Manifest.DownloadedModelFiles != null)
                    {
                        foreach (string mf in scan.Manifest.DownloadedModelFiles)
                        {
                            if (!string.IsNullOrEmpty(mf) && File.Exists(mf))
                            {
                                try { File.Delete(mf); if (onLog != null) onLog("删除模型文件: " + mf); } catch { }
                            }
                        }
                    }
                    if (!string.IsNullOrEmpty(scan.ModelsDir) && Directory.Exists(scan.ModelsDir))
                    {
                        try
                        {
                            Directory.Delete(scan.ModelsDir, true);
                            if (onLog != null) onLog("已删除模型目录: " + scan.ModelsDir);
                        }
                        catch (Exception ex)
                        {
                            if (onLog != null) onLog("删除模型目录部分失败: " + ex.Message);
                        }
                    }
                }
                else if (Directory.Exists(scan.ModelsDir))
                {
                    report.PreservedPaths.Add("模型目录: " + scan.ModelsDir);
                }

                // 3. Remove generated images if requested
                if (opt.RemoveImages)
                {
                    if (onProgress != null) onProgress(65, "删除生成的图片输出...");
                    if (!string.IsNullOrEmpty(scan.OutputDir) && Directory.Exists(scan.OutputDir))
                    {
                        try
                        {
                            Directory.Delete(scan.OutputDir, true);
                            if (onLog != null) onLog("已删除输出目录: " + scan.OutputDir);
                        }
                        catch (Exception ex)
                        {
                            if (onLog != null) onLog("删除输出目录部分失败: " + ex.Message);
                        }
                    }
                }
                else if (Directory.Exists(scan.OutputDir))
                {
                    report.PreservedPaths.Add("生成图片目录: " + scan.OutputDir);
                }

                // 4. Remove program files if requested
                if (opt.RemoveProgram)
                {
                    if (onProgress != null) onProgress(82, "删除程序本体与配置文件...");
                    if (!string.IsNullOrEmpty(scan.InstallDir) && Directory.Exists(scan.InstallDir))
                    {
                        string[] knownProgramFiles = new string[]
                        {
                            "cmoss.exe", "cudart64_12.dll", "amdhip64_7.dll", "amd_comgr.dll", "rocm_kpack.dll",
                            "config.ini", "install-manifest.json", "cmoss.ico", "LICENSE", "Uninstall.exe"
                        };

                        if (scan.Manifest != null && scan.Manifest.InstalledProgramFiles != null)
                        {
                            foreach (string rel in scan.Manifest.InstalledProgramFiles)
                            {
                                string full = Path.Combine(scan.InstallDir, rel);
                                if (File.Exists(full))
                                {
                                    try { File.Delete(full); if (onLog != null) onLog("删除: " + rel); } catch { }
                                }
                            }
                        }

                        foreach (string kf in knownProgramFiles)
                        {
                            string full = Path.Combine(scan.InstallDir, kf);
                            if (File.Exists(full))
                            {
                                try { File.Delete(full); if (onLog != null) onLog("删除: " + kf); } catch { }
                            }
                        }

                        string licSub = Path.Combine(scan.InstallDir, "licenses");
                        if (Directory.Exists(licSub))
                        {
                            try { Directory.Delete(licSub, true); } catch { }
                        }

                        // Remove empty models/outputs if user didn't put anything there
                        DeleteIfEmpty(scan.ModelsDir);
                        DeleteIfEmpty(scan.OutputDir);

                        if (Directory.GetFileSystemEntries(scan.InstallDir).Length == 0)
                        {
                            Directory.Delete(scan.InstallDir, false);
                            report.InstallDirRemoved = true;
                            if (onLog != null) onLog("已清理安装目录: " + scan.InstallDir);
                        }
                    }

                    if (!opt.SkipSystemRegistryAndShortcuts)
                    {
                        if (onProgress != null) onProgress(95, "清理 Windows 注册表项...");
                        RegistryHelper.CleanupAllRegistry();
                        if (onLog != null) onLog("已清理 HKCU 卸载、配置与自启动注册表项");
                    }
                }
                else
                {
                    if (Directory.Exists(scan.InstallDir))
                    {
                        report.PreservedPaths.Add("程序目录: " + scan.InstallDir);
                    }
                }

                if (onProgress != null) onProgress(100, "卸载操作已完成");
                report.Success = true;
            }
            catch (Exception ex)
            {
                report.Success = false;
                report.ErrorMessage = ex.Message;
                if (onLog != null) onLog("错误: " + ex.Message);
            }
            return report;
        }

        private static void DeleteIfEmpty(string dir)
        {
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return;
            try
            {
                foreach (string sub in Directory.GetDirectories(dir))
                {
                    DeleteIfEmpty(sub);
                }
                if (Directory.GetFileSystemEntries(dir).Length == 0)
                {
                    Directory.Delete(dir, false);
                }
            }
            catch { }
        }
    }
}
