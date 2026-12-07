using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

namespace cMOSS.Installer.Common
{
    internal static class ShortcutHelper
    {
        public static void CreateShellShortcut(
            string lnkPath,
            string targetPath,
            string arguments,
            string workingDir,
            string description,
            string iconPath)
        {
            string dir = Path.GetDirectoryName(lnkPath);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
            {
                Directory.CreateDirectory(dir);
            }

            NativeMethods.IShellLinkW link = (NativeMethods.IShellLinkW)new NativeMethods.ShellLink();
            try
            {
                link.SetPath(targetPath);
                if (!string.IsNullOrEmpty(arguments)) link.SetArguments(arguments);
                if (!string.IsNullOrEmpty(workingDir)) link.SetWorkingDirectory(workingDir);
                if (!string.IsNullOrEmpty(description)) link.SetDescription(description);
                if (!string.IsNullOrEmpty(iconPath) && File.Exists(iconPath)) link.SetIconLocation(iconPath, 0);

                NativeMethods.IPersistFile persist = (NativeMethods.IPersistFile)link;
                persist.Save(lnkPath, true);
            }
            finally
            {
                Marshal.ReleaseComObject(link);
            }
        }

        public static bool CreatePicturesOutputsLink(string outputDir, out string createdPath, out string linkType, out string detail)
        {
            createdPath = "";
            linkType = "";
            detail = "";

            string picturesDir = Environment.GetFolderPath(Environment.SpecialFolder.MyPictures);
            if (string.IsNullOrEmpty(picturesDir))
            {
                picturesDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Pictures");
            }
            if (!Directory.Exists(picturesDir))
            {
                Directory.CreateDirectory(picturesDir);
            }
            if (!Directory.Exists(outputDir))
            {
                Directory.CreateDirectory(outputDir);
            }

            string junctionPath = Path.Combine(picturesDir, "cMOSS Outputs");
            string shortcutPath = Path.Combine(picturesDir, "cMOSS Outputs.lnk");

            // Safely remove any previous junction or shortcut
            RemoveDirectoryLink(junctionPath, "junction");
            RemoveDirectoryLink(shortcutPath, "shortcut");

            if (TryCreateJunction(junctionPath, outputDir))
            {
                createdPath = junctionPath;
                linkType = "junction";
                detail = "已在“图片”文件夹创建目录软链接 (Junction): " + junctionPath;
                return true;
            }

            // Fallback to .lnk folder shortcut
            try
            {
                CreateShellShortcut(shortcutPath, outputDir, null, outputDir, "cMOSS 生成图像输出目录", null);
                createdPath = shortcutPath;
                linkType = "shortcut";
                detail = "已在“图片”文件夹创建快捷方式: " + shortcutPath;
                return true;
            }
            catch (Exception ex)
            {
                detail = "创建图片文件夹快捷入口失败: " + ex.Message;
                return false;
            }
        }

        public static void RemoveDirectoryLink(string linkPath, string linkType)
        {
            if (string.IsNullOrEmpty(linkPath)) return;
            try
            {
                if (linkType == "shortcut" || linkPath.EndsWith(".lnk", StringComparison.OrdinalIgnoreCase))
                {
                    if (File.Exists(linkPath)) File.Delete(linkPath);
                    return;
                }

                uint attrs = NativeMethods.GetFileAttributesW(linkPath);
                if (attrs != NativeMethods.INVALID_FILE_ATTRIBUTES &&
                    (attrs & NativeMethods.FILE_ATTRIBUTE_REPARSE_POINT) != 0)
                {
                    // RemoveDirectoryW removes ONLY the junction reparse point and NEVER deletes target files.
                    NativeMethods.RemoveDirectoryW(linkPath);
                }
            }
            catch { }
        }

        private static bool TryCreateJunction(string junctionPath, string targetDir)
        {
            string fullTarget = Path.GetFullPath(targetDir).TrimEnd('\\');
            try
            {
                if (Directory.Exists(junctionPath))
                {
                    uint attrs = NativeMethods.GetFileAttributesW(junctionPath);
                    if (attrs != NativeMethods.INVALID_FILE_ATTRIBUTES &&
                        (attrs & NativeMethods.FILE_ATTRIBUTE_REPARSE_POINT) != 0)
                    {
                        NativeMethods.RemoveDirectoryW(junctionPath);
                    }
                    else
                    {
                        // Real non-empty directory exists; don't overwrite it.
                        if (Directory.GetFileSystemEntries(junctionPath).Length > 0) return false;
                        Directory.Delete(junctionPath, false);
                    }
                }

                Directory.CreateDirectory(junctionPath);

                using (var handle = NativeMethods.CreateFileW(
                    junctionPath,
                    NativeMethods.GENERIC_WRITE,
                    NativeMethods.FILE_SHARE_READ | NativeMethods.FILE_SHARE_WRITE | NativeMethods.FILE_SHARE_DELETE,
                    IntPtr.Zero,
                    NativeMethods.OPEN_EXISTING,
                    NativeMethods.FILE_FLAG_BACKUP_SEMANTICS | NativeMethods.FILE_FLAG_OPEN_REPARSE_POINT,
                    IntPtr.Zero))
                {
                    if (handle.IsInvalid)
                    {
                        try { Directory.Delete(junctionPath, false); } catch { }
                        return false;
                    }

                    string substName = @"\??\" + fullTarget;
                    string printName = fullTarget;
                    byte[] substBytes = Encoding.Unicode.GetBytes(substName);
                    byte[] printBytes = Encoding.Unicode.GetBytes(printName);

                    int pathBufLen = substBytes.Length + 2 + printBytes.Length + 2;
                    int totalLen = 8 + 8 + pathBufLen; // REPARSE_DATA_BUFFER header (8) + MountPoint header (8) + PathBuffer
                    byte[] buffer = new byte[totalLen];

                    // ReparseTag = IO_REPARSE_TAG_MOUNT_POINT
                    BitConverter.GetBytes(NativeMethods.IO_REPARSE_TAG_MOUNT_POINT).CopyTo(buffer, 0);
                    // ReparseDataLength = 8 + pathBufLen
                    BitConverter.GetBytes((ushort)(8 + pathBufLen)).CopyTo(buffer, 4);
                    // Reserved = 0 (offset 6)
                    // SubstituteNameOffset = 0 (offset 8)
                    BitConverter.GetBytes((ushort)0).CopyTo(buffer, 8);
                    // SubstituteNameLength (offset 10)
                    BitConverter.GetBytes((ushort)substBytes.Length).CopyTo(buffer, 10);
                    // PrintNameOffset (offset 12)
                    BitConverter.GetBytes((ushort)(substBytes.Length + 2)).CopyTo(buffer, 12);
                    // PrintNameLength (offset 14)
                    BitConverter.GetBytes((ushort)printBytes.Length).CopyTo(buffer, 14);

                    Array.Copy(substBytes, 0, buffer, 16, substBytes.Length);
                    Array.Copy(printBytes, 0, buffer, 16 + substBytes.Length + 2, printBytes.Length);

                    int bytesReturned;
                    bool ok = NativeMethods.DeviceIoControl(
                        handle,
                        NativeMethods.FSCTL_SET_REPARSE_POINT,
                        buffer,
                        buffer.Length,
                        IntPtr.Zero,
                        0,
                        out bytesReturned,
                        IntPtr.Zero);

                    if (!ok)
                    {
                        try { Directory.Delete(junctionPath, false); } catch { }
                    }
                    return ok;
                }
            }
            catch
            {
                try { NativeMethods.RemoveDirectoryW(junctionPath); } catch { }
                return false;
            }
        }
    }
}
