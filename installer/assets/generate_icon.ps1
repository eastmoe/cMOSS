param(
    [string]$SourcePath = (Join-Path $PSScriptRoot 'cmoss_icon.png'),
    [string]$OutputPath = (Join-Path $PSScriptRoot 'cmoss.ico'),
    [string]$WebFaviconPath = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'web\favicon.png')
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) {
    throw "Source icon image not found: $SourcePath"
}

Add-Type -AssemblyName PresentationCore, PresentationFramework, WindowsBase

$srcBmp = New-Object System.Windows.Media.Imaging.BitmapImage
$srcBmp.BeginInit()
$srcBmp.UriSource = New-Object System.Uri($SourcePath, [System.UriKind]::Absolute)
$srcBmp.CacheOption = [System.Windows.Media.Imaging.BitmapCacheOption]::OnLoad
$srcBmp.EndInit()
$srcBmp.Freeze()

function Render-IconPng {
    param([int]$Size)

    $visual = New-Object System.Windows.Media.DrawingVisual
    [System.Windows.Media.RenderOptions]::SetBitmapScalingMode($visual, [System.Windows.Media.BitmapScalingMode]::Fant)
    $dc = $visual.RenderOpen()

    try {
        $rect = New-Object System.Windows.Rect(0, 0, $Size, $Size)
        $radius = [Math]::Round($Size * 0.18, 2)
        $clipGeo = New-Object System.Windows.Media.RectangleGeometry($rect, $radius, $radius)
        $clipGeo.Freeze()

        $dc.PushClip($clipGeo)
        $dc.DrawImage($srcBmp, $rect)
        $dc.Pop()

        if ($Size -ge 32) {
            $rimBrush = New-Object System.Windows.Media.SolidColorBrush([System.Windows.Media.Color]::FromArgb(0x40, 0xFF, 0xFF, 0xFF))
            $rimBrush.Freeze()
            $rimPen = New-Object System.Windows.Media.Pen($rimBrush, 1.0)
            $rimPen.Freeze()
            $rimRect = New-Object System.Windows.Rect(0.5, 0.5, ($Size - 1.0), ($Size - 1.0))
            $rimRadius = [Math]::Max(1.0, $radius - 0.5)
            $dc.DrawRoundedRectangle($null, $rimPen, $rimRect, $rimRadius, $rimRadius)
        }
    } finally {
        $dc.Close()
    }

    $bmp = New-Object System.Windows.Media.Imaging.RenderTargetBitmap($Size, $Size, 96, 96, [System.Windows.Media.PixelFormats]::Pbgra32)
    $bmp.Render($visual)
    $encoder = New-Object System.Windows.Media.Imaging.PngBitmapEncoder
    $encoder.Frames.Add([System.Windows.Media.Imaging.BitmapFrame]::Create($bmp))
    $ms = New-Object System.IO.MemoryStream
    $encoder.Save($ms)
    return $ms.ToArray()
}

$sizes = @(16, 32, 48, 64, 128, 256)
$frames = @()
$png256 = $null
foreach ($s in $sizes) {
    $pngBytes = Render-IconPng -Size $s
    if ($s -eq 256) {
        $png256 = $pngBytes
    }
    $frames += ,@($s, $pngBytes)
}

$outDir = Split-Path -Parent $OutputPath
if ($outDir -and -not (Test-Path -LiteralPath $outDir)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}

$fs = [System.IO.File]::Create($OutputPath)
$bw = New-Object System.IO.BinaryWriter($fs)
try {
    # ICONDIR
    $bw.Write([uint16]0)
    $bw.Write([uint16]1)
    $bw.Write([uint16]$frames.Count)

    $offset = 6 + (16 * $frames.Count)
    foreach ($f in $frames) {
        $sz = [int]$f[0]
        $bytes = [byte[]]$f[1]
        $dim = if ($sz -ge 256) { [byte]0 } else { [byte]$sz }
        $bw.Write($dim)               # bWidth
        $bw.Write($dim)               # bHeight
        $bw.Write([byte]0)            # bColorCount
        $bw.Write([byte]0)            # bReserved
        $bw.Write([uint16]1)          # wPlanes
        $bw.Write([uint16]32)         # wBitCount
        $bw.Write([uint32]$bytes.Length)
        $bw.Write([uint32]$offset)
        $offset += $bytes.Length
    }

    foreach ($f in $frames) {
        $bw.Write([byte[]]$f[1])
    }
} finally {
    $bw.Dispose()
    $fs.Dispose()
}

if ($WebFaviconPath -and $png256) {
    $webDir = Split-Path -Parent $WebFaviconPath
    if ($webDir -and -not (Test-Path -LiteralPath $webDir)) {
        New-Item -ItemType Directory -Path $webDir -Force | Out-Null
    }
    [System.IO.File]::WriteAllBytes($WebFaviconPath, $png256)
    Write-Host "Generated WebUI favicon: $WebFaviconPath ($($png256.Length) bytes)"
}

Write-Host "Generated multi-res icon: $OutputPath ($([IO.FileInfo]$OutputPath | ForEach-Object { $_.Length }) bytes)"
