using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Threading;

namespace cMOSS.Installer.Common
{
    internal sealed class DownloadProgressInfo
    {
        public int CurrentIndex;
        public int TotalFiles;
        public string CurrentFileName;
        public long CurrentFileBytes;
        public long CurrentFileTotal;
        public long OverallBytes;
        public long OverallTotal;
        public double SpeedBytesPerSec;
        public TimeSpan Eta;
        public string StatusText;
    }

    internal sealed class DownloadTaskItem
    {
        public ModelCatalogItem CatalogItem { get; set; }
        public string DestinationPath { get; set; }
    }

    internal sealed class ModelDownloader
    {
        private readonly ManualResetEventSlim _pauseGate = new ManualResetEventSlim(true);
        private volatile bool _isPaused;

        public bool IsPaused { get { return _isPaused; } }

        public void Pause()
        {
            _isPaused = true;
            _pauseGate.Reset();
        }

        public void Resume()
        {
            _isPaused = false;
            _pauseGate.Set();
        }

        public List<string> DownloadAll(
            List<DownloadTaskItem> tasks,
            CancellationToken ct,
            Action<DownloadProgressInfo> onProgress,
            Action<string> onLog)
        {
            List<string> completedFiles = new List<string>();
            if (tasks == null || tasks.Count == 0) return completedFiles;

            long overallTotal = 0;
            foreach (DownloadTaskItem t in tasks)
            {
                overallTotal += Math.Max(0, t.CatalogItem.SizeBytes);
            }

            long completedBefore = 0;
            Stopwatch speedSw = Stopwatch.StartNew();
            long bytesSinceTick = 0;
            double smoothedSpeed = 0;

            for (int i = 0; i < tasks.Count; i++)
            {
                ct.ThrowIfCancellationRequested();
                DownloadTaskItem task = tasks[i];
                string destDir = Path.GetDirectoryName(task.DestinationPath);
                if (!string.IsNullOrEmpty(destDir) && !Directory.Exists(destDir))
                {
                    Directory.CreateDirectory(destDir);
                }

                long expectedSize = task.CatalogItem.SizeBytes;
                if (File.Exists(task.DestinationPath))
                {
                    FileInfo fi = new FileInfo(task.DestinationPath);
                    if (fi.Length > 0 && (expectedSize <= 0 || fi.Length == expectedSize))
                    {
                        if (onLog != null) onLog("跳过已存在的模型文件: " + task.CatalogItem.FileName);
                        completedBefore += fi.Length;
                        completedFiles.Add(task.DestinationPath);
                        continue;
                    }
                }

                string partPath = task.DestinationPath + ".part";
                if (onLog != null) onLog("开始下载: " + task.CatalogItem.RepoPath);

                string primaryUrl = ModelCatalog.GetPrimaryDownloadUrl(task.CatalogItem.RepoPath);
                string fallbackUrl = ModelCatalog.GetFallbackDownloadUrl(task.CatalogItem.RepoPath);

                Exception lastEx = null;
                string[] urls = new string[] { primaryUrl, fallbackUrl };
                bool downloaded = false;

                for (int u = 0; u < urls.Length && !downloaded; u++)
                {
                    for (int attempt = 0; attempt < 2 && !downloaded; attempt++)
                    {
                        ct.ThrowIfCancellationRequested();
                        try
                        {
                            long existingPart = File.Exists(partPath) ? new FileInfo(partPath).Length : 0;
                            if (expectedSize > 0 && existingPart > expectedSize)
                            {
                                File.Delete(partPath);
                                existingPart = 0;
                            }

                            if (expectedSize > 0 && existingPart == expectedSize)
                            {
                                downloaded = true;
                                break;
                            }

                            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(urls[u]);
                            req.Method = "GET";
                            req.Timeout = 20000;
                            req.ReadWriteTimeout = 30000;
                            req.AllowAutoRedirect = true;
                            req.UserAgent = "cMOSS-Installer/1.0";
                            if (existingPart > 0)
                            {
                                req.AddRange(existingPart);
                            }

                            using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                            {
                                bool isPartial = resp.StatusCode == HttpStatusCode.PartialContent;
                                if (existingPart > 0 && !isPartial)
                                {
                                    existingPart = 0;
                                }

                                long totalFileLen = expectedSize;
                                if (isPartial)
                                {
                                    totalFileLen = existingPart + Math.Max(0, resp.ContentLength);
                                }
                                else if (resp.ContentLength > 0)
                                {
                                    totalFileLen = resp.ContentLength;
                                }

                                FileMode mode = (existingPart > 0 && isPartial) ? FileMode.Append : FileMode.Create;
                                using (Stream netStream = resp.GetResponseStream())
                                using (FileStream fs = new FileStream(partPath, mode, FileAccess.Write, FileShare.None, 262144))
                                {
                                    byte[] buf = new byte[262144];
                                    long fileBytes = existingPart;
                                    while (true)
                                    {
                                        ct.ThrowIfCancellationRequested();
                                        if (_isPaused)
                                        {
                                            if (onProgress != null)
                                            {
                                                onProgress(new DownloadProgressInfo
                                                {
                                                    CurrentIndex = i + 1,
                                                    TotalFiles = tasks.Count,
                                                    CurrentFileName = task.CatalogItem.FileName,
                                                    CurrentFileBytes = fileBytes,
                                                    CurrentFileTotal = totalFileLen,
                                                    OverallBytes = completedBefore + fileBytes,
                                                    OverallTotal = Math.Max(overallTotal, completedBefore + totalFileLen),
                                                    SpeedBytesPerSec = 0,
                                                    Eta = TimeSpan.Zero,
                                                    StatusText = "已暂停"
                                                });
                                            }
                                            _pauseGate.Wait(ct);
                                            speedSw.Restart();
                                            bytesSinceTick = 0;
                                        }

                                        int read = netStream.Read(buf, 0, buf.Length);
                                        if (read <= 0) break;

                                        fs.Write(buf, 0, read);
                                        fileBytes += read;
                                        bytesSinceTick += read;

                                        double elapsed = speedSw.Elapsed.TotalSeconds;
                                        if (elapsed >= 0.35 || fileBytes == totalFileLen)
                                        {
                                            double instSpeed = elapsed > 0.01 ? (bytesSinceTick / elapsed) : 0;
                                            smoothedSpeed = smoothedSpeed <= 0 ? instSpeed : (smoothedSpeed * 0.65 + instSpeed * 0.35);
                                            speedSw.Restart();
                                            bytesSinceTick = 0;

                                            long effOverallTotal = Math.Max(overallTotal, completedBefore + totalFileLen);
                                            long effOverallBytes = completedBefore + fileBytes;
                                            TimeSpan eta = (smoothedSpeed > 1024 && effOverallTotal > effOverallBytes)
                                                ? TimeSpan.FromSeconds((effOverallTotal - effOverallBytes) / smoothedSpeed)
                                                : TimeSpan.Zero;

                                            if (onProgress != null)
                                            {
                                                onProgress(new DownloadProgressInfo
                                                {
                                                    CurrentIndex = i + 1,
                                                    TotalFiles = tasks.Count,
                                                    CurrentFileName = task.CatalogItem.FileName,
                                                    CurrentFileBytes = fileBytes,
                                                    CurrentFileTotal = totalFileLen,
                                                    OverallBytes = effOverallBytes,
                                                    OverallTotal = effOverallTotal,
                                                    SpeedBytesPerSec = smoothedSpeed,
                                                    Eta = eta,
                                                    StatusText = "正在下载"
                                                });
                                            }
                                        }
                                    }
                                }
                            }

                            downloaded = true;
                        }
                        catch (OperationCanceledException)
                        {
                            throw;
                        }
                        catch (Exception ex)
                        {
                            lastEx = ex;
                            if (onLog != null) onLog(string.Format("下载重试 ({0}): {1}", task.CatalogItem.FileName, ex.Message));
                            Thread.Sleep(800);
                        }
                    }
                }

                if (!downloaded)
                {
                    throw new IOException("下载模型失败 (" + task.CatalogItem.FileName + "): " + (lastEx != null ? lastEx.Message : "未知网络错误"), lastEx);
                }

                if (File.Exists(task.DestinationPath)) File.Delete(task.DestinationPath);
                File.Move(partPath, task.DestinationPath);

                long finalLen = new FileInfo(task.DestinationPath).Length;
                completedBefore += finalLen;
                completedFiles.Add(task.DestinationPath);
                if (onLog != null) onLog("下载完成: " + task.DestinationPath);
            }

            return completedFiles;
        }
    }
}
