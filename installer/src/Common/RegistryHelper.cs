using System;
using System.IO;
using Microsoft.Win32;

namespace cMOSS.Installer.Common
{
    internal sealed class ExistingInstallInfo
    {
        public string InstallDir;
        public string Version;
        public string Backend;
        public string OutputDir;
        public string ModelsDir;
        public string PicturesLinkPath;
        public string PicturesLinkType;
    }

    internal static class RegistryHelper
    {
        public const string UninstallSubKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\cMOSS";
        public const string AppSubKey = @"Software\cMOSS";
        public const string RunSubKey = @"Software\Microsoft\Windows\CurrentVersion\Run";
        public const string RunValueName = "cMOSS";

        public static ExistingInstallInfo ReadExistingInstall()
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(AppSubKey))
                {
                    if (key != null)
                    {
                        string dir = key.GetValue("InstallDir") as string;
                        if (!string.IsNullOrEmpty(dir))
                        {
                            return new ExistingInstallInfo
                            {
                                InstallDir = dir,
                                Version = key.GetValue("Version") as string ?? "",
                                Backend = key.GetValue("Backend") as string ?? "",
                                OutputDir = key.GetValue("OutputDir") as string ?? Path.Combine(dir, "outputs"),
                                ModelsDir = key.GetValue("ModelsDir") as string ?? Path.Combine(dir, "models"),
                                PicturesLinkPath = key.GetValue("PicturesLinkPath") as string ?? "",
                                PicturesLinkType = key.GetValue("PicturesLinkType") as string ?? ""
                            };
                        }
                    }
                }
                using (RegistryKey ukey = Registry.CurrentUser.OpenSubKey(UninstallSubKey))
                {
                    if (ukey != null)
                    {
                        string dir = ukey.GetValue("InstallLocation") as string;
                        if (!string.IsNullOrEmpty(dir))
                        {
                            return new ExistingInstallInfo
                            {
                                InstallDir = dir,
                                Version = ukey.GetValue("DisplayVersion") as string ?? "",
                                OutputDir = Path.Combine(dir, "outputs"),
                                ModelsDir = Path.Combine(dir, "models")
                            };
                        }
                    }
                }
            }
            catch { }
            return null;
        }

        public static void WriteInstallRegistration(InstallManifest manifest, long estimatedBytes)
        {
            string exePath = Path.Combine(manifest.InstallDir, "cmoss.exe");
            string uninstPath = Path.Combine(manifest.InstallDir, "Uninstall.exe");
            string iconPath = Path.Combine(manifest.InstallDir, "cmoss.ico");
            if (!File.Exists(iconPath)) iconPath = exePath;

            using (RegistryKey ukey = Registry.CurrentUser.CreateSubKey(UninstallSubKey))
            {
                if (ukey != null)
                {
                    ukey.SetValue("DisplayName", "cMOSS (MOSS-Image 本地推理)", RegistryValueKind.String);
                    ukey.SetValue("DisplayVersion", manifest.Version ?? "0.0.10", RegistryValueKind.String);
                    ukey.SetValue("Publisher", "eastmoe / cMOSS", RegistryValueKind.String);
                    ukey.SetValue("DisplayIcon", iconPath, RegistryValueKind.String);
                    ukey.SetValue("InstallLocation", manifest.InstallDir, RegistryValueKind.String);
                    ukey.SetValue("UninstallString", "\"" + uninstPath + "\"", RegistryValueKind.String);
                    ukey.SetValue("QuietUninstallString", "\"" + uninstPath + "\" --quiet", RegistryValueKind.String);
                    ukey.SetValue("URLInfoAbout", "https://github.com/eastmoe/cMOSS", RegistryValueKind.String);
                    ukey.SetValue("EstimatedSize", (int)Math.Max(1024, estimatedBytes / 1024), RegistryValueKind.DWord);
                    ukey.SetValue("NoModify", 1, RegistryValueKind.DWord);
                    ukey.SetValue("NoRepair", 1, RegistryValueKind.DWord);
                }
            }

            using (RegistryKey akey = Registry.CurrentUser.CreateSubKey(AppSubKey))
            {
                if (akey != null)
                {
                    akey.SetValue("InstallDir", manifest.InstallDir, RegistryValueKind.String);
                    akey.SetValue("Version", manifest.Version ?? "0.0.10", RegistryValueKind.String);
                    akey.SetValue("Backend", manifest.Backend ?? "CUDA", RegistryValueKind.String);
                    akey.SetValue("ModelsDir", manifest.ModelsDir ?? Path.Combine(manifest.InstallDir, "models"), RegistryValueKind.String);
                    akey.SetValue("OutputDir", manifest.OutputDir ?? Path.Combine(manifest.InstallDir, "outputs"), RegistryValueKind.String);
                    akey.SetValue("PicturesLinkPath", manifest.PicturesLinkPath ?? "", RegistryValueKind.String);
                    akey.SetValue("PicturesLinkType", manifest.PicturesLinkType ?? "", RegistryValueKind.String);
                }
            }
        }

        public static void SetAutoStart(bool enabled, string installDir, bool noOpenBrowser)
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.CreateSubKey(RunSubKey))
                {
                    if (key == null) return;
                    if (enabled)
                    {
                        string exe = Path.Combine(installDir, "cmoss.exe");
                        string ini = Path.Combine(installDir, "config.ini");
                        string cmd = string.Format("\"{0}\" --config \"{1}\"{2}", exe, ini, noOpenBrowser ? " --no-open" : "");
                        key.SetValue(RunValueName, cmd, RegistryValueKind.String);
                    }
                    else
                    {
                        key.DeleteValue(RunValueName, false);
                    }
                }
            }
            catch { }
        }

        public static void CleanupAllRegistry()
        {
            try
            {
                using (RegistryKey runKey = Registry.CurrentUser.OpenSubKey(RunSubKey, true))
                {
                    if (runKey != null) runKey.DeleteValue(RunValueName, false);
                }
            }
            catch { }

            try
            {
                Registry.CurrentUser.DeleteSubKeyTree(UninstallSubKey, false);
            }
            catch { }

            try
            {
                Registry.CurrentUser.DeleteSubKeyTree(AppSubKey, false);
            }
            catch { }
        }
    }
}
