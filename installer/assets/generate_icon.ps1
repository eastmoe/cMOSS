param(
    [string]$OutputPath = (Join-Path $PSScriptRoot 'cmoss.ico')
)

$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName PresentationCore, PresentationFramework, WindowsBase

function Render-IconPng {
    param([int]$Size)

    $scale = $Size / 64.0
    $visual = New-Object System.Windows.Media.DrawingVisual
    $dc = $visual.RenderOpen()

    try {
        $dc.PushTransform((New-Object System.Windows.Media.ScaleTransform($scale, $scale)))

        # Liquid Glass blue-to-indigo gradient
        $bgGrad = New-Object System.Windows.Media.LinearGradientBrush
        $bgGrad.MappingMode = [System.Windows.Media.BrushMappingMode]::Absolute
        $bgGrad.StartPoint = New-Object System.Windows.Point(8, 6)
        $bgGrad.EndPoint = New-Object System.Windows.Point(56, 58)
        $bgGrad.GradientStops.Add((New-Object System.Windows.Media.GradientStop([System.Windows.Media.Color]::FromRgb(0x5A, 0xC8, 0xFA), 0.0)))
        $bgGrad.GradientStops.Add((New-Object System.Windows.Media.GradientStop([System.Windows.Media.Color]::FromRgb(0x00, 0x7A, 0xFF), 0.5)))
        $bgGrad.GradientStops.Add((New-Object System.Windows.Media.GradientStop([System.Windows.Media.Color]::FromRgb(0x58, 0x56, 0xD6), 1.0)))
        $bgGrad.Freeze()

        $dc.DrawRoundedRectangle($bgGrad, $null, (New-Object System.Windows.Rect(6, 6, 52, 52)), 16, 16)

        # Rim highlight
        $rimGrad = New-Object System.Windows.Media.LinearGradientBrush
        $rimGrad.MappingMode = [System.Windows.Media.BrushMappingMode]::Absolute
        $rimGrad.StartPoint = New-Object System.Windows.Point(12, 8)
        $rimGrad.EndPoint = New-Object System.Windows.Point(52, 56)
        $rimGrad.GradientStops.Add((New-Object System.Windows.Media.GradientStop([System.Windows.Media.Color]::FromArgb(0xE6, 0xFF, 0xFF, 0xFF), 0.0)))
        $rimGrad.GradientStops.Add((New-Object System.Windows.Media.GradientStop([System.Windows.Media.Color]::FromArgb(0x33, 0xFF, 0xFF, 0xFF), 0.5)))
        $rimGrad.GradientStops.Add((New-Object System.Windows.Media.GradientStop([System.Windows.Media.Color]::FromArgb(0xA6, 0xFF, 0xFF, 0xFF), 1.0)))
        $rimGrad.Freeze()

        $rimPen = New-Object System.Windows.Media.Pen($rimGrad, 2.0)
        $rimPen.Freeze()
        $dc.DrawRoundedRectangle($null, $rimPen, (New-Object System.Windows.Rect(7, 7, 50, 50)), 15, 15)

        # Lens ring
        $ringBrush = New-Object System.Windows.Media.SolidColorBrush([System.Windows.Media.Color]::FromArgb(0xEB, 0xFF, 0xFF, 0xFF))
        $ringBrush.Freeze()
        $ringPen = New-Object System.Windows.Media.Pen($ringBrush, 2.5)
        $ringPen.Freeze()
        $dc.DrawEllipse($null, $ringPen, (New-Object System.Windows.Point(32, 32)), 13, 13)

        # Specular dot
        $dotBrush = New-Object System.Windows.Media.SolidColorBrush([System.Windows.Media.Color]::FromArgb(0xD9, 0xFF, 0xFF, 0xFF))
        $dotBrush.Freeze()
        $dc.DrawEllipse($dotBrush, $null, (New-Object System.Windows.Point(27, 27)), 4, 4)

        $dc.Pop()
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
foreach ($s in $sizes) {
    $frames += ,@($s, (Render-IconPng -Size $s))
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

Write-Host "Generated multi-res icon: $OutputPath ($([IO.FileInfo]$OutputPath | ForEach-Object { $_.Length }) bytes)"
