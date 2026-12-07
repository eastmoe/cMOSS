using System;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.Win32;

namespace cMOSS.Installer.Common
{
    internal sealed class GpuInfo
    {
        public string Name { get; set; }
        public string Vendor { get; set; } // NVIDIA, AMD, Intel, Other
        public uint VendorId { get; set; }
        public uint DeviceId { get; set; }
        public ulong VramBytes { get; set; }
        public string DriverVersion { get; set; }
        public string RawDriverVersion { get; set; }
        public string CudaDriverVersion { get; set; }
        public string RadeonVersion { get; set; }
        public bool IsCompatible { get; set; }
        public string RecommendedBackend { get; set; } // CUDA, ROCm, None
        public string CompatibilityNote { get; set; }
        public string StatusSeverity { get; set; } // success, warning, error
    }

    internal sealed class EnvironmentReport
    {
        public string OsName { get; set; }
        public int OsBuild { get; set; }
        public bool Is64BitOs { get; set; }
        public ulong TotalRamBytes { get; set; }
        public ulong AvailRamBytes { get; set; }
        public List<GpuInfo> Gpus { get; set; }
        public string RecommendedBackend { get; set; } // CUDA or ROCm
        public string RecommendationReason { get; set; }
        public ulong MaxCompatibleVramBytes { get; set; }
        public bool HasAnyCompatibleGpu { get; set; }
    }

    internal static class GpuDetector
    {
        private const string VideoClassRegPath = @"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";

        public static EnvironmentReport Detect()
        {
            EnvironmentReport report = new EnvironmentReport
            {
                Gpus = new List<GpuInfo>(),
                Is64BitOs = Environment.Is64BitOperatingSystem,
                OsBuild = Environment.OSVersion.Version.Build
            };

            report.OsName = ReadOsDisplayName(report.OsBuild);

            NativeMethods.MEMORYSTATUSEX ms = new NativeMethods.MEMORYSTATUSEX();
            ms.dwLength = (uint)Marshal.SizeOf(typeof(NativeMethods.MEMORYSTATUSEX));
            if (NativeMethods.GlobalMemoryStatusEx(ref ms))
            {
                report.TotalRamBytes = ms.ullTotalPhys;
                report.AvailRamBytes = ms.ullAvailPhys;
            }

            string nvmlDriver = null;
            string nvmlCuda = null;
            ProbeNvml(out nvmlDriver, out nvmlCuda);
            if (string.IsNullOrEmpty(nvmlCuda))
            {
                nvmlCuda = ProbeNvCudaDriverVersion();
            }

            List<RegGpuEntry> regEntries = ReadVideoClassRegistry();
            List<DxgiAdapterInfo> adapters = EnumerateDxgiAdapters();

            foreach (DxgiAdapterInfo ad in adapters)
            {
                GpuInfo gpu = new GpuInfo
                {
                    Name = ad.Description,
                    VendorId = ad.VendorId,
                    DeviceId = ad.DeviceId,
                    VramBytes = ad.DedicatedVram
                };

                RegGpuEntry regMatch = FindMatchingRegEntry(regEntries, ad.VendorId, ad.DeviceId, ad.Description);

                if (ad.VendorId == 0x10DE)
                {
                    gpu.Vendor = "NVIDIA";
                    gpu.RecommendedBackend = "CUDA";
                    gpu.CudaDriverVersion = nvmlCuda;

                    string drv = nvmlDriver;
                    if (regMatch != null && !string.IsNullOrEmpty(regMatch.DriverVersion))
                    {
                        gpu.RawDriverVersion = regMatch.DriverVersion;
                        if (string.IsNullOrEmpty(drv))
                        {
                            drv = ParseNvidiaDisplayDriverFromWddm(regMatch.DriverVersion);
                        }
                    }

                    gpu.DriverVersion = drv ?? gpu.RawDriverVersion ?? "未知";

                    double verNum;
                    if (!string.IsNullOrEmpty(drv) && double.TryParse(drv, NumberStyles.Any, CultureInfo.InvariantCulture, out verNum))
                    {
                        if (verNum >= 580.0)
                        {
                            gpu.IsCompatible = true;
                            gpu.StatusSeverity = "success";
                            gpu.CompatibilityNote = string.Format("驱动 {0} 满足要求 (>= 580)，支持 CUDA 12.9", drv);
                        }
                        else
                        {
                            gpu.IsCompatible = true;
                            gpu.StatusSeverity = "warning";
                            gpu.CompatibilityNote = string.Format("当前驱动 {0} 低于推荐版本 580，建议更新 NVIDIA 驱动后运行", drv);
                        }
                    }
                    else
                    {
                        gpu.IsCompatible = true;
                        gpu.StatusSeverity = "warning";
                        gpu.CompatibilityNote = "未能读取精确驱动版本号，建议使用 580 及以上版本的 NVIDIA 驱动";
                    }
                }
                else if (ad.VendorId == 0x1002)
                {
                    gpu.Vendor = "AMD";
                    gpu.RecommendedBackend = "ROCm";
                    if (regMatch != null)
                    {
                        gpu.RawDriverVersion = regMatch.DriverVersion;
                        gpu.RadeonVersion = regMatch.RadeonSoftwareVersion;
                    }
                    gpu.DriverVersion = !string.IsNullOrEmpty(gpu.RadeonVersion)
                        ? string.Format("Adrenalin {0} ({1})", gpu.RadeonVersion, gpu.RawDriverVersion ?? "")
                        : (gpu.RawDriverVersion ?? "未知");

                    gpu.IsCompatible = true;
                    gpu.StatusSeverity = "success";
                    gpu.CompatibilityNote = "支持 AMD ROCm 10.2 (gfx9 / gfx10.1 / gfx10.3 / gfx11 / gfx12 架构族)";
                }
                else if (ad.VendorId == 0x8086)
                {
                    gpu.Vendor = "Intel";
                    gpu.RecommendedBackend = "None";
                    gpu.RawDriverVersion = regMatch != null ? regMatch.DriverVersion : null;
                    gpu.DriverVersion = gpu.RawDriverVersion ?? "未知";
                    gpu.IsCompatible = false;
                    gpu.StatusSeverity = "warning";
                    gpu.CompatibilityNote = "Intel 核显/显卡暂不支持 cMOSS CUDA/ROCm 推理";
                }
                else
                {
                    gpu.Vendor = "Other";
                    gpu.RecommendedBackend = "None";
                    gpu.DriverVersion = regMatch != null ? (regMatch.DriverVersion ?? "未知") : "未知";
                    gpu.IsCompatible = false;
                    gpu.StatusSeverity = "warning";
                    gpu.CompatibilityNote = "未识别的 GPU 厂商";
                }

                report.Gpus.Add(gpu);
            }

            // Choose recommended backend: highest-VRAM compatible GPU
            GpuInfo bestGpu = null;
            foreach (GpuInfo g in report.Gpus)
            {
                if (!g.IsCompatible) continue;
                if (bestGpu == null || g.VramBytes > bestGpu.VramBytes)
                {
                    bestGpu = g;
                }
            }

            if (bestGpu != null)
            {
                report.HasAnyCompatibleGpu = true;
                report.MaxCompatibleVramBytes = bestGpu.VramBytes;
                report.RecommendedBackend = bestGpu.RecommendedBackend;
                report.RecommendationReason = string.Format(
                    "检测到 {0} ({1} 显存)，推荐安装 {2} 版本。",
                    bestGpu.Name,
                    FluentTheme.FormatBytes(bestGpu.VramBytes),
                    bestGpu.RecommendedBackend == "CUDA" ? "NVIDIA CUDA 12.9" : "AMD ROCm 10.2");
            }
            else
            {
                report.HasAnyCompatibleGpu = false;
                report.RecommendedBackend = "CUDA";
                report.RecommendationReason = "未检测到兼容的 NVIDIA 或 AMD GPU，默认选中 CUDA 版本（您仍可在下一步手动切换）。";
            }

            return report;
        }

        private static string ReadOsDisplayName(int build)
        {
            try
            {
                using (RegistryKey key = Registry.LocalMachine.OpenSubKey(@"SOFTWARE\Microsoft\Windows NT\CurrentVersion"))
                {
                    if (key != null)
                    {
                        string prod = key.GetValue("ProductName") as string ?? "Windows";
                        string disp = key.GetValue("DisplayVersion") as string ?? "";
                        if (build >= 22000 && prod.Contains("Windows 10"))
                        {
                            prod = prod.Replace("Windows 10", "Windows 11");
                        }
                        return string.IsNullOrEmpty(disp)
                            ? string.Format("{0} (Build {1})", prod, build)
                            : string.Format("{0} {1} (Build {2})", prod, disp, build);
                    }
                }
            }
            catch { }
            return string.Format("Windows (Build {0})", build);
        }

        private sealed class DxgiAdapterInfo
        {
            public string Description;
            public uint VendorId;
            public uint DeviceId;
            public ulong DedicatedVram;
        }

        private static List<DxgiAdapterInfo> EnumerateDxgiAdapters()
        {
            List<DxgiAdapterInfo> result = new List<DxgiAdapterInfo>();
            NativeMethods.IDXGIFactory1 factory = null;
            try
            {
                Guid iid = typeof(NativeMethods.IDXGIFactory1).GUID;
                if (NativeMethods.CreateDXGIFactory1(ref iid, out factory) != 0 || factory == null)
                {
                    return result;
                }

                uint idx = 0;
                while (true)
                {
                    NativeMethods.IDXGIAdapter1 adapter;
                    int hr = factory.EnumAdapters1(idx, out adapter);
                    idx++;
                    if (hr != 0 || adapter == null) break;

                    try
                    {
                        NativeMethods.DXGI_ADAPTER_DESC1 desc;
                        if (adapter.GetDesc1(out desc) == 0)
                        {
                            bool isSw = (desc.Flags & NativeMethods.DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                            if (!isSw && desc.VendorId != 0x1414)
                            {
                                result.Add(new DxgiAdapterInfo
                                {
                                    Description = (desc.Description ?? "").Trim('\0', ' '),
                                    VendorId = desc.VendorId,
                                    DeviceId = desc.DeviceId,
                                    DedicatedVram = desc.DedicatedVideoMemory.ToUInt64()
                                });
                            }
                        }
                    }
                    finally
                    {
                        Marshal.ReleaseComObject(adapter);
                    }
                }
            }
            catch { }
            finally
            {
                if (factory != null) Marshal.ReleaseComObject(factory);
            }
            return result;
        }

        private sealed class RegGpuEntry
        {
            public string DriverDesc;
            public string DriverVersion;
            public string RadeonSoftwareVersion;
            public string MatchingDeviceId;
        }

        private static List<RegGpuEntry> ReadVideoClassRegistry()
        {
            List<RegGpuEntry> list = new List<RegGpuEntry>();
            try
            {
                using (RegistryKey cls = Registry.LocalMachine.OpenSubKey(VideoClassRegPath))
                {
                    if (cls == null) return list;
                    foreach (string sub in cls.GetSubKeyNames())
                    {
                        if (sub.Length != 4) continue;
                        try
                        {
                            using (RegistryKey sk = cls.OpenSubKey(sub))
                            {
                                if (sk == null) continue;
                                string desc = sk.GetValue("DriverDesc") as string;
                                if (string.IsNullOrEmpty(desc)) continue;
                                list.Add(new RegGpuEntry
                                {
                                    DriverDesc = desc,
                                    DriverVersion = sk.GetValue("DriverVersion") as string,
                                    RadeonSoftwareVersion = sk.GetValue("RadeonSoftwareVersion") as string,
                                    MatchingDeviceId = (sk.GetValue("MatchingDeviceId") as string ?? "").ToUpperInvariant()
                                });
                            }
                        }
                        catch { }
                    }
                }
            }
            catch { }
            return list;
        }

        private static RegGpuEntry FindMatchingRegEntry(List<RegGpuEntry> entries, uint vendorId, uint deviceId, string description)
        {
            string venDev = string.Format("VEN_{0:X4}&DEV_{1:X4}", vendorId, deviceId);
            foreach (RegGpuEntry e in entries)
            {
                if (!string.IsNullOrEmpty(e.MatchingDeviceId) && e.MatchingDeviceId.Contains(venDev))
                {
                    return e;
                }
            }
            foreach (RegGpuEntry e in entries)
            {
                if (!string.IsNullOrEmpty(e.DriverDesc) && string.Equals(e.DriverDesc, description, StringComparison.OrdinalIgnoreCase))
                {
                    return e;
                }
            }
            return null;
        }

        private static string ParseNvidiaDisplayDriverFromWddm(string wddmVersion)
        {
            if (string.IsNullOrEmpty(wddmVersion)) return null;
            string digits = Regex.Replace(wddmVersion, "[^0-9]", "");
            if (digits.Length >= 5)
            {
                string last5 = digits.Substring(digits.Length - 5);
                return last5.Substring(0, 3) + "." + last5.Substring(3, 2);
            }
            return null;
        }

        private static void ProbeNvml(out string driverVersion, out string cudaVersion)
        {
            driverVersion = null;
            cudaVersion = null;
            IntPtr hMod = NativeMethods.LoadLibraryW("nvml.dll");
            if (hMod == IntPtr.Zero)
            {
                string sysNvml = System.IO.Path.Combine(Environment.SystemDirectory, "nvml.dll");
                if (System.IO.File.Exists(sysNvml))
                {
                    hMod = NativeMethods.LoadLibraryW(sysNvml);
                }
            }
            if (hMod == IntPtr.Zero) return;

            try
            {
                IntPtr pInit = NativeMethods.GetProcAddress(hMod, "nvmlInit_v2");
                IntPtr pShut = NativeMethods.GetProcAddress(hMod, "nvmlShutdown");
                IntPtr pDrv = NativeMethods.GetProcAddress(hMod, "nvmlSystemGetDriverVersion");
                IntPtr pCuda = NativeMethods.GetProcAddress(hMod, "nvmlSystemGetCudaDriverVersion_v2");

                if (pInit == IntPtr.Zero || pDrv == IntPtr.Zero) return;

                var fnInit = (NativeMethods.NvmlInitDelegate)Marshal.GetDelegateForFunctionPointer(pInit, typeof(NativeMethods.NvmlInitDelegate));
                if (fnInit() != 0) return;

                try
                {
                    var fnDrv = (NativeMethods.NvmlSystemGetDriverVersionDelegate)Marshal.GetDelegateForFunctionPointer(pDrv, typeof(NativeMethods.NvmlSystemGetDriverVersionDelegate));
                    StringBuilder sb = new StringBuilder(128);
                    if (fnDrv(sb, 128) == 0)
                    {
                        driverVersion = sb.ToString().Trim();
                    }

                    if (pCuda != IntPtr.Zero)
                    {
                        var fnCuda = (NativeMethods.NvmlSystemGetCudaDriverVersionDelegate)Marshal.GetDelegateForFunctionPointer(pCuda, typeof(NativeMethods.NvmlSystemGetCudaDriverVersionDelegate));
                        int cv;
                        if (fnCuda(out cv) == 0 && cv > 0)
                        {
                            cudaVersion = string.Format("{0}.{1}", cv / 1000, (cv % 1000) / 10);
                        }
                    }
                }
                finally
                {
                    if (pShut != IntPtr.Zero)
                    {
                        var fnShut = (NativeMethods.NvmlShutdownDelegate)Marshal.GetDelegateForFunctionPointer(pShut, typeof(NativeMethods.NvmlShutdownDelegate));
                        fnShut();
                    }
                }
            }
            catch { }
            finally
            {
                NativeMethods.FreeLibrary(hMod);
            }
        }

        private static string ProbeNvCudaDriverVersion()
        {
            IntPtr hMod = NativeMethods.LoadLibraryW("nvcuda.dll");
            if (hMod == IntPtr.Zero) return null;
            try
            {
                IntPtr pVer = NativeMethods.GetProcAddress(hMod, "cuDriverGetVersion");
                if (pVer == IntPtr.Zero) return null;
                var fnVer = (NativeMethods.CuDriverGetVersionDelegate)Marshal.GetDelegateForFunctionPointer(pVer, typeof(NativeMethods.CuDriverGetVersionDelegate));
                int ver;
                if (fnVer(out ver) == 0 && ver > 0)
                {
                    return string.Format("{0}.{1}", ver / 1000, (ver % 1000) / 10);
                }
            }
            catch { }
            finally
            {
                NativeMethods.FreeLibrary(hMod);
            }
            return null;
        }
    }
}
