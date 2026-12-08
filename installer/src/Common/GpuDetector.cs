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
            int nvmlDeviceCount = -1;
            ProbeNvml(out nvmlDriver, out nvmlCuda, out nvmlDeviceCount);
            if (string.IsNullOrEmpty(nvmlCuda))
            {
                nvmlCuda = ProbeNvCudaDriverVersion();
            }

            List<RegGpuEntry> regEntries = ReadVideoClassRegistry();
            Dictionary<string, int> pciDeviceCounts = CountPresentPciDisplayDevices();
            List<DxgiAdapterInfo> adapters = DeduplicateAdapters(EnumerateDxgiAdapters(), pciDeviceCounts, nvmlDeviceCount);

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

        internal sealed class DxgiAdapterInfo
        {
            public string Description;
            public uint VendorId;
            public uint DeviceId;
            public uint SubSysId;
            public uint Revision;
            public ulong DedicatedVram;
            public long AdapterLuid;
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
                            bool isSwOrRemote = (desc.Flags & (NativeMethods.DXGI_ADAPTER_FLAG_SOFTWARE | NativeMethods.DXGI_ADAPTER_FLAG_REMOTE)) != 0;
                            if (!isSwOrRemote && desc.VendorId != 0x1414)
                            {
                                result.Add(new DxgiAdapterInfo
                                {
                                    Description = (desc.Description ?? "").Trim('\0', ' '),
                                    VendorId = desc.VendorId,
                                    DeviceId = desc.DeviceId,
                                    SubSysId = desc.SubSysId,
                                    Revision = desc.Revision,
                                    DedicatedVram = desc.DedicatedVideoMemory.ToUInt64(),
                                    AdapterLuid = desc.AdapterLuid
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

        internal static List<DxgiAdapterInfo> DeduplicateAdapters(
            List<DxgiAdapterInfo> rawAdapters,
            Dictionary<string, int> pciDeviceCounts,
            int nvmlDeviceCount)
        {
            List<DxgiAdapterInfo> step1 = new List<DxgiAdapterInfo>();
            if (rawAdapters == null || rawAdapters.Count == 0)
            {
                return step1;
            }

            // Pass 1: Deduplicate by AdapterLuid (or full signature when LUID == 0)
            Dictionary<long, int> luidToIndex = new Dictionary<long, int>();
            HashSet<string> zeroLuidSigs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (DxgiAdapterInfo ad in rawAdapters)
            {
                if (ad == null) continue;
                if (ad.AdapterLuid != 0)
                {
                    int existingIdx;
                    if (luidToIndex.TryGetValue(ad.AdapterLuid, out existingIdx))
                    {
                        if (ad.DedicatedVram > step1[existingIdx].DedicatedVram)
                        {
                            step1[existingIdx] = ad;
                        }
                    }
                    else
                    {
                        luidToIndex[ad.AdapterLuid] = step1.Count;
                        step1.Add(ad);
                    }
                }
                else
                {
                    string sig = string.Format(
                        "{0:X4}:{1:X4}:{2:X8}:{3:X2}:{4}:{5}",
                        ad.VendorId,
                        ad.DeviceId,
                        ad.SubSysId,
                        ad.Revision,
                        ad.DedicatedVram,
                        (ad.Description ?? "").Trim());
                    if (zeroLuidSigs.Add(sig))
                    {
                        step1.Add(ad);
                    }
                }
            }

            // Pass 2: Cap per-PCI-model count using currently present physical PCI display devices
            List<DxgiAdapterInfo> step2;
            if (pciDeviceCounts != null && pciDeviceCounts.Count > 0)
            {
                Dictionary<string, List<int>> modelIndices = new Dictionary<string, List<int>>(StringComparer.OrdinalIgnoreCase);
                for (int i = 0; i < step1.Count; i++)
                {
                    string venDev = string.Format("VEN_{0:X4}&DEV_{1:X4}", step1[i].VendorId, step1[i].DeviceId);
                    List<int> list;
                    if (!modelIndices.TryGetValue(venDev, out list))
                    {
                        list = new List<int>();
                        modelIndices[venDev] = list;
                    }
                    list.Add(i);
                }

                bool[] dropped = new bool[step1.Count];
                foreach (KeyValuePair<string, List<int>> kv in modelIndices)
                {
                    int maxPhys;
                    if (pciDeviceCounts.TryGetValue(kv.Key, out maxPhys) && maxPhys > 0 && kv.Value.Count > maxPhys)
                    {
                        List<int> sorted = new List<int>(kv.Value);
                        sorted.Sort((a, b) =>
                        {
                            int cmp = step1[b].DedicatedVram.CompareTo(step1[a].DedicatedVram);
                            return cmp != 0 ? cmp : a.CompareTo(b);
                        });
                        for (int k = maxPhys; k < sorted.Count; k++)
                        {
                            dropped[sorted[k]] = true;
                        }
                    }
                }

                step2 = new List<DxgiAdapterInfo>(step1.Count);
                for (int i = 0; i < step1.Count; i++)
                {
                    if (!dropped[i]) step2.Add(step1[i]);
                }
            }
            else
            {
                step2 = step1;
            }

            // Pass 3: Cap NVIDIA adapter count using NVML physical device count
            List<DxgiAdapterInfo> result = new List<DxgiAdapterInfo>(step2);
            if (nvmlDeviceCount > 0)
            {
                int nvidiaCount = 0;
                foreach (DxgiAdapterInfo ad in result)
                {
                    if (ad.VendorId == 0x10DE) nvidiaCount++;
                }

                while (nvidiaCount > nvmlDeviceCount)
                {
                    int removeIdx = -1;

                    // Prefer removing an exact duplicate NVIDIA entry (same DeviceId, VRAM, Description)
                    for (int i = 0; i < result.Count && removeIdx < 0; i++)
                    {
                        if (result[i].VendorId != 0x10DE) continue;
                        for (int j = i + 1; j < result.Count; j++)
                        {
                            if (result[j].VendorId != 0x10DE) continue;
                            if (result[j].DeviceId == result[i].DeviceId &&
                                result[j].DedicatedVram == result[i].DedicatedVram &&
                                string.Equals((result[j].Description ?? "").Trim(), (result[i].Description ?? "").Trim(), StringComparison.OrdinalIgnoreCase))
                            {
                                removeIdx = j;
                                break;
                            }
                        }
                    }

                    // Fallback: remove lower-VRAM duplicate sharing (VendorId, DeviceId)
                    if (removeIdx < 0)
                    {
                        for (int i = 0; i < result.Count && removeIdx < 0; i++)
                        {
                            if (result[i].VendorId != 0x10DE) continue;
                            for (int j = i + 1; j < result.Count; j++)
                            {
                                if (result[j].VendorId != 0x10DE) continue;
                                if (result[j].DeviceId == result[i].DeviceId)
                                {
                                    removeIdx = (result[j].DedicatedVram <= result[i].DedicatedVram) ? j : i;
                                    break;
                                }
                            }
                        }
                    }

                    if (removeIdx < 0) break;
                    result.RemoveAt(removeIdx);
                    nvidiaCount--;
                }
            }

            return result;
        }

        private static Dictionary<string, int> CountPresentPciDisplayDevices()
        {
            Dictionary<string, int> counts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            IntPtr devInfo = IntPtr.Zero;
            try
            {
                Guid displayClass = new Guid("4d36e968-e325-11ce-bfc1-08002be10318");
                devInfo = NativeMethods.SetupDiGetClassDevsW(ref displayClass, "PCI", IntPtr.Zero, NativeMethods.DIGCF_PRESENT);
                if (devInfo == IntPtr.Zero || devInfo == new IntPtr(-1))
                {
                    devInfo = IntPtr.Zero;
                    return counts;
                }

                uint idx = 0;
                byte[] buf = new byte[4096];
                while (true)
                {
                    NativeMethods.SP_DEVINFO_DATA devData = new NativeMethods.SP_DEVINFO_DATA();
                    devData.cbSize = (uint)Marshal.SizeOf(typeof(NativeMethods.SP_DEVINFO_DATA));
                    if (!NativeMethods.SetupDiEnumDeviceInfo(devInfo, idx, ref devData)) break;
                    idx++;

                    uint regType;
                    uint reqSize;
                    bool ok = NativeMethods.SetupDiGetDeviceRegistryPropertyW(
                        devInfo,
                        ref devData,
                        NativeMethods.SPDRP_HARDWAREID,
                        out regType,
                        buf,
                        (uint)buf.Length,
                        out reqSize);
                    if (!ok && reqSize > (uint)buf.Length && reqSize <= 65536)
                    {
                        buf = new byte[reqSize];
                        ok = NativeMethods.SetupDiGetDeviceRegistryPropertyW(
                            devInfo,
                            ref devData,
                            NativeMethods.SPDRP_HARDWAREID,
                            out regType,
                            buf,
                            (uint)buf.Length,
                            out reqSize);
                    }

                    if (!ok || reqSize == 0) continue;
                    int byteLen = (int)Math.Min(reqSize, (uint)buf.Length);
                    string hwidsUpper = Encoding.Unicode.GetString(buf, 0, byteLen).ToUpperInvariant();
                    Match m = Regex.Match(hwidsUpper, @"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})");
                    if (m.Success)
                    {
                        string venDev = "VEN_" + m.Groups[1].Value + "&DEV_" + m.Groups[2].Value;
                        int prev;
                        counts.TryGetValue(venDev, out prev);
                        counts[venDev] = prev + 1;
                    }
                }
            }
            catch { }
            finally
            {
                if (devInfo != IntPtr.Zero)
                {
                    NativeMethods.SetupDiDestroyDeviceInfoList(devInfo);
                }
            }
            return counts;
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

        private static void ProbeNvml(out string driverVersion, out string cudaVersion, out int deviceCount)
        {
            driverVersion = null;
            cudaVersion = null;
            deviceCount = -1;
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
                IntPtr pCnt = NativeMethods.GetProcAddress(hMod, "nvmlDeviceGetCount_v2");
                if (pCnt == IntPtr.Zero)
                {
                    pCnt = NativeMethods.GetProcAddress(hMod, "nvmlDeviceGetCount");
                }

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

                    if (pCnt != IntPtr.Zero)
                    {
                        var fnCnt = (NativeMethods.NvmlDeviceGetCountDelegate)Marshal.GetDelegateForFunctionPointer(pCnt, typeof(NativeMethods.NvmlDeviceGetCountDelegate));
                        uint cnt;
                        if (fnCnt(out cnt) == 0)
                        {
                            deviceCount = (int)cnt;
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
