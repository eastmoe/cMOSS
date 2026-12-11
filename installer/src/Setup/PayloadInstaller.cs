using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Threading;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup
{
    internal sealed class PayloadSourceInfo
    {
        public string SourceKind; // "AdjacentZip", "Embedded", "BuildDist", "GitHubOnline"
        public string Description;
        public string LocalZipPath;
        public string EmbeddedResourceName;
        public string DownloadUrl;
        public long EstimatedBytes;
    }

    internal static class PayloadInstaller
    {
        public static PayloadSourceInfo ResolvePayloadSource(string version, string backend)
        {
            string tag = (backend == "ROCm") ? "rocm102" : "cu129";
            string zipName = string.Format("cmoss-{0}-win-{1}.zip", version, tag);
            string resName = (backend == "ROCm") ? "payload_rocm.zip" : "payload_cuda.zip";

            string exeDir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location) ?? Environment.CurrentDirectory;

            // 1. Adjacent zip file next to Setup.exe
            string adjacent = Path.Combine(exeDir, zipName);
            if (File.Exists(adjacent))
            {
                return new PayloadSourceInfo
                {
                    SourceKind = "AdjacentZip",
                    Description = "本地安装包 (" + zipName + ")",
                    LocalZipPath = adjacent,
                    EstimatedBytes = new FileInfo(adjacent).Length
                };
            }

            // 2. Embedded resource
            if (SetupState.HasEmbeddedResource(resName))
            {
                long sz = 0;
                try
                {
                    using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream(resName))
                    {
                        if (s != null) sz = s.Length;
                    }
                }
                catch { }
                return new PayloadSourceInfo
                {
                    SourceKind = "Embedded",
                    Description = "内置离线包 (" + zipName + ")",
                    EmbeddedResourceName = resName,
                    EstimatedBytes = sz
                };
            }

            // 3. Relative build\dist\ (developer environment)
            string[] relCandidates = new string[]
            {
                Path.Combine(exeDir, "build", "dist", zipName),
                Path.Combine(exeDir, "..", "dist", zipName),
                Path.Combine(exeDir, "..", "..", "build", "dist", zipName)
            };
            foreach (string cand in relCandidates)
            {
                string full = Path.GetFullPath(cand);
                if (File.Exists(full))
                {
                    return new PayloadSourceInfo
                    {
                        SourceKind = "BuildDist",
                        Description = "本地构建包 (" + full + ")",
                        LocalZipPath = full,
                        EstimatedBytes = new FileInfo(full).Length
                    };
                }
            }

            // 4. Online GitHub Releases fallback
            return new PayloadSourceInfo
            {
                SourceKind = "GitHubOnline",
                Description = "在线下载 (GitHub Releases " + version + ")",
                DownloadUrl = string.Format("https://github.com/eastmoe/cMOSS/releases/download/{0}/{1}", version, zipName),
                EstimatedBytes = (backend == "ROCm") ? 55100000L : 7200000L
            };
        }

        public static InstallManifest InstallCore(
            SetupState state,
            bool writeSystemArtifacts,
            CancellationToken ct,
            Action<int, string> onProgress,
            Action<string> onLog)
        {
            string installDir = Path.GetFullPath(state.InstallDir.Trim());
            string modelsDir = Path.Combine(installDir, "models");
            string outputsDir = Path.Combine(installDir, "outputs");

            if (onProgress != null) onProgress(5, "准备安装目录...");
            if (onLog != null) onLog("安装目标目录: " + installDir);

            // Stop running cmoss.exe in target directory if any
            if (ProcessHelper.IsCmossRunningInDir(installDir))
            {
                if (onLog != null) onLog("检测到正在运行的 cMOSS 实例，正在停止...");
                ProcessHelper.StopCmossInDir(installDir);
            }

            InstallManifest oldManifest = InstallManifest.Load(installDir);

            // Clean up stale runtime DLLs when switching backends
            string[] staleDlls = (state.SelectedBackend == "ROCm")
                ? new string[] { "cudart64_12.dll" }
                : new string[] { "amdhip64_7.dll", "amd_comgr.dll", "rocm_kpack.dll" };
            foreach (string dll in staleDlls)
            {
                string dllPath = Path.Combine(installDir, dll);
                if (File.Exists(dllPath))
                {
                    try { File.Delete(dllPath); } catch { }
                }
            }

            Directory.CreateDirectory(installDir);
            Directory.CreateDirectory(modelsDir);
            Directory.CreateDirectory(Path.Combine(modelsDir, "diffusion_models"));
            Directory.CreateDirectory(Path.Combine(modelsDir, "text_encoders"));
            Directory.CreateDirectory(Path.Combine(modelsDir, "vae"));
            Directory.CreateDirectory(Path.Combine(modelsDir, "loras"));
            Directory.CreateDirectory(Path.Combine(modelsDir, "edit_loras"));
            Directory.CreateDirectory(outputsDir);

            ct.ThrowIfCancellationRequested();

            // Resolve payload
            PayloadSourceInfo src = ResolvePayloadSource(state.Version, state.SelectedBackend);
            if (onLog != null) onLog("组件来源: " + src.Description);

            List<string> installedFiles = new List<string>();
            string tempZip = null;
            Stream zipStream = null;

            try
            {
                if (src.SourceKind == "Embedded")
                {
                    if (onProgress != null) onProgress(15, "读取内置组件包...");
                    zipStream = Assembly.GetExecutingAssembly().GetManifestResourceStream(src.EmbeddedResourceName);
                    if (zipStream == null) throw new InvalidOperationException("无法读取内置资源: " + src.EmbeddedResourceName);
                }
                else if (src.SourceKind == "AdjacentZip" || src.SourceKind == "BuildDist")
                {
                    if (onProgress != null) onProgress(15, "打开本地组件包...");
                    zipStream = File.OpenRead(src.LocalZipPath);
                }
                else
                {
                    if (onProgress != null) onProgress(12, "正在从 GitHub 下载组件包...");
                    tempZip = Path.Combine(Path.GetTempPath(), "cmoss-payload-" + Guid.NewGuid().ToString("N") + ".zip");
                    DownloadFileSimple(src.DownloadUrl, tempZip, ct, (pct) =>
                    {
                        if (onProgress != null) onProgress(12 + (int)(pct * 0.35), string.Format("正在下载组件包 ({0}%)...", pct));
                    });
                    zipStream = File.OpenRead(tempZip);
                }

                if (onProgress != null) onProgress(48, "正在解压程序文件...");
                using (ZipArchive archive = new ZipArchive(zipStream, ZipArchiveMode.Read))
                {
                    int total = Math.Max(1, archive.Entries.Count);
                    int idx = 0;
                    foreach (ZipArchiveEntry entry in archive.Entries)
                    {
                        ct.ThrowIfCancellationRequested();
                        idx++;
                        if (string.IsNullOrEmpty(entry.Name)) continue;

                        string relPath = entry.FullName.Replace('/', '\\').TrimStart('\\');
                        string destPath = Path.GetFullPath(Path.Combine(installDir, relPath));
                        if (!destPath.StartsWith(installDir.TrimEnd('\\') + "\\", StringComparison.OrdinalIgnoreCase))
                        {
                            throw new InvalidOperationException("检测到非法路径: " + relPath);
                        }

                        string parent = Path.GetDirectoryName(destPath);
                        if (!string.IsNullOrEmpty(parent) && !Directory.Exists(parent))
                        {
                            Directory.CreateDirectory(parent);
                        }

                        entry.ExtractToFile(destPath, true);
                        installedFiles.Add(relPath);
                        if (onLog != null) onLog("解压: " + relPath);
                        if (onProgress != null)
                        {
                            int pct = 48 + (idx * 25 / total);
                            onProgress(pct, "正在解压: " + entry.Name);
                        }
                    }
                }
            }
            finally
            {
                if (zipStream != null) zipStream.Dispose();
                if (!string.IsNullOrEmpty(tempZip) && File.Exists(tempZip))
                {
                    try { File.Delete(tempZip); } catch { }
                }
            }

            ct.ThrowIfCancellationRequested();

            // Extract Uninstall.exe & cmoss.ico
            if (onProgress != null) onProgress(76, "部署卸载程序与图标资源...");
            if (ExtractEmbeddedFile("Uninstall.exe", Path.Combine(installDir, "Uninstall.exe")))
            {
                installedFiles.Add("Uninstall.exe");
                if (onLog != null) onLog("写入: Uninstall.exe");
            }
            if (ExtractEmbeddedFile("cmoss.ico", Path.Combine(installDir, "cmoss.ico")))
            {
                installedFiles.Add("cmoss.ico");
                if (onLog != null) onLog("写入: cmoss.ico");
            }

            // Write or preserve config.ini
            string iniPath = Path.Combine(installDir, "config.ini");
            if (state.WorkflowMode == InstallWorkflowMode.UpgradePreserveConfig && File.Exists(iniPath))
            {
                if (onProgress != null) onProgress(84, "保留现有 config.ini 配置文件...");
                if (onLog != null) onLog("保留现有配置文件: " + iniPath);
            }
            else
            {
                if (onProgress != null) onProgress(84, "生成 config.ini 配置文件...");
                CmossConfig cfg = state.BuildCmossConfig();
                ConfigIniWriter.Write(iniPath, cfg);
                if (onLog != null) onLog("生成配置文件: " + iniPath);
            }
            installedFiles.Add("config.ini");

            InstallManifest manifest = new InstallManifest
            {
                Version = state.Version,
                Backend = state.SelectedBackend,
                InstallDir = installDir,
                ModelsDir = modelsDir,
                OutputDir = outputsDir,
                InstalledProgramFiles = installedFiles,
                InstalledAtUtc = DateTime.UtcNow.ToString("o")
            };

            if (oldManifest != null)
            {
                if (oldManifest.DownloadedModelFiles != null)
                    manifest.DownloadedModelFiles.AddRange(oldManifest.DownloadedModelFiles);
                manifest.DesktopShortcutPath = oldManifest.DesktopShortcutPath;
                manifest.StartMenuDir = oldManifest.StartMenuDir;
                manifest.AutoStartRegistered = oldManifest.AutoStartRegistered;
                manifest.PicturesLinkPath = oldManifest.PicturesLinkPath;
                manifest.PicturesLinkType = oldManifest.PicturesLinkType;
            }

            // Create Pictures -> cMOSS Outputs link (if not already present or on fresh/reconfigure)
            bool needPicturesLink = writeSystemArtifacts && state.CreatePicturesLink &&
                (state.WorkflowMode != InstallWorkflowMode.UpgradePreserveConfig ||
                 string.IsNullOrEmpty(manifest.PicturesLinkPath) ||
                 (!Directory.Exists(manifest.PicturesLinkPath) && !File.Exists(manifest.PicturesLinkPath)));

            if (needPicturesLink)
            {
                if (onProgress != null) onProgress(90, "创建“图片\\cMOSS Outputs”快捷入口...");
                string linkPath, linkType, detail;
                if (ShortcutHelper.CreatePicturesOutputsLink(outputsDir, out linkPath, out linkType, out detail))
                {
                    manifest.PicturesLinkPath = linkPath;
                    manifest.PicturesLinkType = linkType;
                }
                if (onLog != null) onLog(detail);
            }

            // Save manifest & register in HKCU
            if (onProgress != null) onProgress(95, "保存安装清单并写入注册表...");
            installedFiles.Add("install-manifest.json");
            manifest.Save(installDir);

            if (writeSystemArtifacts)
            {
                long estBytes = Math.Max(src.EstimatedBytes, 1024L * 1024L);
                RegistryHelper.WriteInstallRegistration(manifest, estBytes);
                if (onLog != null) onLog("已写入 Windows 卸载注册表信息 (HKCU)");
            }

            state.Manifest = manifest;
            state.CoreInstallCompleted = true;
            state.CoreInstallSucceeded = true;

            if (onProgress != null) onProgress(100, "核心程序安装完成");
            if (onLog != null) onLog("核心安装步骤完成。");
            return manifest;
        }

        private static bool ExtractEmbeddedFile(string resourceName, string destPath)
        {
            try
            {
                using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream(resourceName))
                {
                    if (s == null) return false;
                    using (FileStream fs = new FileStream(destPath, FileMode.Create, FileAccess.Write, FileShare.None))
                    {
                        s.CopyTo(fs);
                    }
                    return true;
                }
            }
            catch
            {
                return false;
            }
        }

        private static void DownloadFileSimple(string url, string destPath, CancellationToken ct, Action<int> onPercent)
        {
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
            req.Method = "GET";
            req.Timeout = 20000;
            req.AllowAutoRedirect = true;
            req.UserAgent = "cMOSS-Installer/1.0";

            using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
            using (Stream net = resp.GetResponseStream())
            using (FileStream fs = new FileStream(destPath, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                long total = resp.ContentLength;
                long done = 0;
                byte[] buf = new byte[131072];
                int lastPct = -1;
                while (true)
                {
                    ct.ThrowIfCancellationRequested();
                    int n = net.Read(buf, 0, buf.Length);
                    if (n <= 0) break;
                    fs.Write(buf, 0, n);
                    done += n;
                    if (total > 0 && onPercent != null)
                    {
                        int pct = (int)(done * 100 / total);
                        if (pct != lastPct)
                        {
                            lastPct = pct;
                            onPercent(pct);
                        }
                    }
                }
            }
        }
    }
}
