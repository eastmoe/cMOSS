using System;
using System.Diagnostics;
using System.IO;

namespace cMOSS.Installer.Common
{
    internal static class ProcessHelper
    {
        public static bool IsCmossRunningInDir(string installDir)
        {
            if (string.IsNullOrEmpty(installDir)) return false;
            string normDir = Path.GetFullPath(installDir).TrimEnd('\\') + "\\";
            foreach (Process p in Process.GetProcessesByName("cmoss"))
            {
                try
                {
                    string exe = p.MainModule != null ? p.MainModule.FileName : null;
                    if (!string.IsNullOrEmpty(exe) && exe.StartsWith(normDir, StringComparison.OrdinalIgnoreCase))
                    {
                        return true;
                    }
                }
                catch { }
                finally { p.Dispose(); }
            }
            return false;
        }

        public static int StopCmossInDir(string installDir)
        {
            if (string.IsNullOrEmpty(installDir)) return 0;
            string normDir = Path.GetFullPath(installDir).TrimEnd('\\') + "\\";
            int stopped = 0;
            foreach (Process p in Process.GetProcessesByName("cmoss"))
            {
                try
                {
                    string exe = p.MainModule != null ? p.MainModule.FileName : null;
                    if (!string.IsNullOrEmpty(exe) && exe.StartsWith(normDir, StringComparison.OrdinalIgnoreCase))
                    {
                        try
                        {
                            p.CloseMainWindow();
                            if (!p.WaitForExit(1500))
                            {
                                p.Kill();
                                p.WaitForExit(3000);
                            }
                            stopped++;
                        }
                        catch { }
                    }
                }
                catch { }
                finally { p.Dispose(); }
            }
            return stopped;
        }
    }
}
