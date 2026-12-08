param(
    [string]$SourcePath = 'C:\Users\xkw19\Pictures\ComfyUI_00506.png',
    [string]$OutputPath = (Join-Path $PSScriptRoot 'sidebar_bg.png'),
    [int]$TargetWidth = 540
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) {
    throw "Source sidebar artwork not found: $SourcePath"
}

Add-Type -AssemblyName System.Drawing

$csharp = @'
using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

public static class SidebarArtProcessor
{
    public static void Process(string sourcePath, string outputPath, int targetWidth)
    {
        using (Bitmap srcOrig = new Bitmap(sourcePath))
        using (Bitmap src = new Bitmap(srcOrig.Width, srcOrig.Height, PixelFormat.Format32bppArgb))
        {
            using (Graphics g0 = Graphics.FromImage(src))
            {
                g0.DrawImage(srcOrig, 0, 0, srcOrig.Width, srcOrig.Height);
            }

            int w = src.Width;
            int h = src.Height;
            Rectangle fullRect = new Rectangle(0, 0, w, h);
            BitmapData bd = src.LockBits(fullRect, ImageLockMode.ReadWrite, PixelFormat.Format32bppArgb);
            byte[] buf = new byte[Math.Abs(bd.Stride) * h];
            Marshal.Copy(bd.Scan0, buf, 0, buf.Length);
            int stride = bd.Stride;

            // 1. Compute tight character bounding box (pixels where min(R,G,B) < 245)
            int minX = w, maxX = -1, minY = h, maxY = -1;
            for (int y = 0; y < h; y++)
            {
                int row = y * stride;
                for (int x = 0; x < w; x++)
                {
                    int idx = row + x * 4;
                    byte b = buf[idx];
                    byte g = buf[idx + 1];
                    byte r = buf[idx + 2];
                    byte minC = Math.Min(r, Math.Min(g, b));
                    if (minC < 245)
                    {
                        if (x < minX) minX = x;
                        if (x > maxX) maxX = x;
                        if (y < minY) minY = y;
                        if (y > maxY) maxY = y;
                    }
                }
            }

            if (maxX < minX || maxY < minY)
            {
                minX = 0; maxX = w - 1; minY = 0; maxY = h - 1;
            }

            const int margin = 28;
            int cropX = Math.Max(0, minX - margin);
            int cropY = Math.Max(0, minY - margin);
            int cropR = Math.Min(w, maxX + 1 + margin);
            int cropB = Math.Min(h, maxY + 1 + margin);
            int cw = cropR - cropX;
            int ch = cropB - cropY;

            // 2. BFS flood-fill from all 4 edges of the cropped region for exterior near-white background
            int total = cw * ch;
            bool[] isBg = new bool[total];
            int[] queue = new int[total];
            int qHead = 0, qTail = 0;

            Func<int, int, bool> isExteriorWhite = (cx, cy) =>
            {
                int idx = (cropY + cy) * stride + (cropX + cx) * 4;
                byte b = buf[idx];
                byte g = buf[idx + 1];
                byte r = buf[idx + 2];
                byte minC = Math.Min(r, Math.Min(g, b));
                byte maxC = Math.Max(r, Math.Max(g, b));
                return minC >= 246 && (maxC - minC) <= 7;
            };

            Action<int, int> tryEnqueue = (cx, cy) =>
            {
                int p = cy * cw + cx;
                if (!isBg[p] && isExteriorWhite(cx, cy))
                {
                    isBg[p] = true;
                    queue[qTail++] = p;
                }
            };

            for (int cx = 0; cx < cw; cx++)
            {
                tryEnqueue(cx, 0);
                tryEnqueue(cx, ch - 1);
            }
            for (int cy = 0; cy < ch; cy++)
            {
                tryEnqueue(0, cy);
                tryEnqueue(cw - 1, cy);
            }

            while (qHead < qTail)
            {
                int p = queue[qHead++];
                int cx = p % cw;
                int cy = p / cw;
                if (cx > 0) tryEnqueue(cx - 1, cy);
                if (cx + 1 < cw) tryEnqueue(cx + 1, cy);
                if (cy > 0) tryEnqueue(cx, cy - 1);
                if (cy + 1 < ch) tryEnqueue(cx, cy + 1);
            }

            // 3. Detect enclosed neutral pure-white background gaps (e.g. between legs / inside wand)
            bool[] visited = new bool[total];
            int[] comp = new int[total];
            for (int start = 0; start < total; start++)
            {
                if (isBg[start] || visited[start]) continue;
                int sx = start % cw;
                int sy = start / cw;
                if (sy >= (int)(ch * 0.65)) continue;
                int sIdx = (cropY + sy) * stride + (cropX + sx) * 4;
                byte sb = buf[sIdx], sg = buf[sIdx + 1], sr = buf[sIdx + 2];
                byte sMin = Math.Min(sr, Math.Min(sg, sb));
                byte sMax = Math.Max(sr, Math.Max(sg, sb));
                if (sMin < 249 || (sMax - sMin) > 3) continue;

                int cHead = 0, cTail = 0;
                visited[start] = true;
                comp[cTail++] = start;
                while (cHead < cTail)
                {
                    int p = comp[cHead++];
                    int cx = p % cw;
                    int cy = p / cw;
                    int[] nbs = {
                        cx > 0 ? p - 1 : -1,
                        cx + 1 < cw ? p + 1 : -1,
                        cy > 0 ? p - cw : -1,
                        cy + 1 < ch ? p + cw : -1
                    };
                    for (int k = 0; k < 4; k++)
                    {
                        int np = nbs[k];
                        if (np < 0 || isBg[np] || visited[np]) continue;
                        int nx = np % cw;
                        int ny = np / cw;
                        int nIdx = (cropY + ny) * stride + (cropX + nx) * 4;
                        byte nb = buf[nIdx], ng = buf[nIdx + 1], nr = buf[nIdx + 2];
                        byte nMin = Math.Min(nr, Math.Min(ng, nb));
                        byte nMax = Math.Max(nr, Math.Max(ng, nb));
                        if (nMin >= 249 && (nMax - nMin) <= 3)
                        {
                            visited[np] = true;
                            comp[cTail++] = np;
                        }
                    }
                }

                if (cTail >= 120)
                {
                    for (int i = 0; i < cTail; i++)
                    {
                        isBg[comp[i]] = true;
                    }
                }
            }

            // 4. Compute 1-2px distance from background for gentle anti-aliased edge feathering
            byte[] dist = new byte[total];
            for (int i = 0; i < total; i++) dist[i] = isBg[i] ? (byte)0 : (byte)255;

            for (int pass = 1; pass <= 2; pass++)
            {
                for (int cy = 0; cy < ch; cy++)
                {
                    for (int cx = 0; cx < cw; cx++)
                    {
                        int p = cy * cw + cx;
                        if (dist[p] <= pass) continue;
                        bool adj =
                            (cx > 0 && dist[p - 1] == pass - 1) ||
                            (cx + 1 < cw && dist[p + 1] == pass - 1) ||
                            (cy > 0 && dist[p - cw] == pass - 1) ||
                            (cy + 1 < ch && dist[p + cw] == pass - 1);
                        if (adj) dist[p] = (byte)pass;
                    }
                }
            }

            // 5. Apply alpha into cropped bitmap
            using (Bitmap cropped = new Bitmap(cw, ch, PixelFormat.Format32bppArgb))
            {
                BitmapData cbd = cropped.LockBits(new Rectangle(0, 0, cw, ch), ImageLockMode.WriteOnly, PixelFormat.Format32bppArgb);
                byte[] outBuf = new byte[Math.Abs(cbd.Stride) * ch];
                int cStride = cbd.Stride;

                for (int cy = 0; cy < ch; cy++)
                {
                    int srcRow = (cropY + cy) * stride;
                    int dstRow = cy * cStride;
                    for (int cx = 0; cx < cw; cx++)
                    {
                        int p = cy * cw + cx;
                        int sIdx = srcRow + (cropX + cx) * 4;
                        int dIdx = dstRow + cx * 4;

                        byte b = buf[sIdx];
                        byte g = buf[sIdx + 1];
                        byte r = buf[sIdx + 2];
                        byte a = buf[sIdx + 3];

                        if (isBg[p])
                        {
                            a = 0;
                        }
                        else if (dist[p] == 1 || dist[p] == 2)
                        {
                            byte minC = Math.Min(r, Math.Min(g, b));
                            if (minC >= 225)
                            {
                                double distFromWhite = Math.Sqrt(
                                    (255 - r) * (255 - r) +
                                    (255 - g) * (255 - g) +
                                    (255 - b) * (255 - b));
                                double factor = Math.Min(1.0, Math.Max(0.0, (distFromWhite - 4.0) / 36.0));
                                if (dist[p] == 2) factor = Math.Min(1.0, factor * 1.45 + 0.25);
                                a = (byte)Math.Round(a * factor);
                            }
                        }

                        outBuf[dIdx] = b;
                        outBuf[dIdx + 1] = g;
                        outBuf[dIdx + 2] = r;
                        outBuf[dIdx + 3] = a;
                    }
                }

                Marshal.Copy(outBuf, 0, cbd.Scan0, outBuf.Length);
                cropped.UnlockBits(cbd);
                src.UnlockBits(bd);

                int targetHeight = (int)Math.Round(ch * ((double)targetWidth / cw));
                using (Bitmap resized = new Bitmap(targetWidth, targetHeight, PixelFormat.Format32bppArgb))
                {
                    using (Graphics g = Graphics.FromImage(resized))
                    {
                        g.CompositingMode = CompositingMode.SourceCopy;
                        g.CompositingQuality = CompositingQuality.HighQuality;
                        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                        g.SmoothingMode = SmoothingMode.HighQuality;
                        g.PixelOffsetMode = PixelOffsetMode.HighQuality;
                        g.DrawImage(cropped, new Rectangle(0, 0, targetWidth, targetHeight), new Rectangle(0, 0, cw, ch), GraphicsUnit.Pixel);
                    }
                    string dir = System.IO.Path.GetDirectoryName(outputPath);
                    if (!string.IsNullOrEmpty(dir)) System.IO.Directory.CreateDirectory(dir);
                    resized.Save(outputPath, ImageFormat.Png);
                }
            }
        }
    }
}
'@

Add-Type -TypeDefinition $csharp -ReferencedAssemblies System.Drawing
[SidebarArtProcessor]::Process($SourcePath, $OutputPath, $TargetWidth)
$fi = Get-Item -LiteralPath $OutputPath
Write-Host ("Generated sidebar artwork: {0} ({1} bytes)" -f $fi.FullName, $fi.Length)
