using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.Serialization;
using System.Runtime.Serialization.Json;
using System.Text;

namespace cMOSS.Installer.Common
{
    [DataContract]
    internal sealed class InstallManifest
    {
        [DataMember] public string Version { get; set; }
        [DataMember] public string Backend { get; set; }
        [DataMember] public string InstallDir { get; set; }
        [DataMember] public string ModelsDir { get; set; }
        [DataMember] public string OutputDir { get; set; }
        [DataMember] public List<string> InstalledProgramFiles { get; set; }
        [DataMember] public List<string> DownloadedModelFiles { get; set; }
        [DataMember] public string PicturesLinkPath { get; set; }
        [DataMember] public string PicturesLinkType { get; set; } // "junction" or "shortcut"
        [DataMember] public string DesktopShortcutPath { get; set; }
        [DataMember] public string StartMenuDir { get; set; }
        [DataMember] public bool AutoStartRegistered { get; set; }
        [DataMember] public string InstalledAtUtc { get; set; }

        public InstallManifest()
        {
            InstalledProgramFiles = new List<string>();
            DownloadedModelFiles = new List<string>();
        }

        public static string GetManifestPath(string installDir)
        {
            return Path.Combine(installDir, "install-manifest.json");
        }

        public void Save(string installDir)
        {
            string path = GetManifestPath(installDir);
            DataContractJsonSerializer ser = new DataContractJsonSerializer(typeof(InstallManifest));
            using (MemoryStream ms = new MemoryStream())
            {
                ser.WriteObject(ms, this);
                File.WriteAllText(path, Encoding.UTF8.GetString(ms.ToArray()), new UTF8Encoding(false));
            }
        }

        public static InstallManifest Load(string installDir)
        {
            string path = GetManifestPath(installDir);
            if (!File.Exists(path)) return null;
            try
            {
                byte[] bytes = File.ReadAllBytes(path);
                DataContractJsonSerializer ser = new DataContractJsonSerializer(typeof(InstallManifest));
                using (MemoryStream ms = new MemoryStream(bytes))
                {
                    return (InstallManifest)ser.ReadObject(ms);
                }
            }
            catch
            {
                return null;
            }
        }
    }
}
