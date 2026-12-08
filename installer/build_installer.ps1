[CmdletBinding()]
param(
    [string]$Version,
    [string]$DistDir = 'build/dist',
    [string]$OutputDir = 'build/dist',
    [ValidateSet('Auto', 'Embedded', 'OnlineOnly')][string]$BundleMode = 'Auto'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

Push-Location $root
try {
    if (-not $Version) {
        $verFile = Join-Path $root 'VERSION'
        if (-not (Test-Path -LiteralPath $verFile -PathType Leaf)) {
            throw "VERSION file not found at $verFile"
        }
        $Version = (Get-Content -LiteralPath $verFile -Raw).Trim()
    }
    if (-not $Version) { throw 'Version cannot be empty.' }

    # 1. Generate multi-resolution cmoss.ico if needed
    $icoPath = Join-Path $PSScriptRoot 'assets\cmoss.ico'
    $genIcoScript = Join-Path $PSScriptRoot 'assets\generate_icon.ps1'
    $iconSrcPath = Join-Path $PSScriptRoot 'assets\cmoss_icon.png'
    $sidebarBgPath = Join-Path $PSScriptRoot 'assets\sidebar_bg.png'
    $needIcon = -not (Test-Path -LiteralPath $icoPath -PathType Leaf)
    if (-not $needIcon) {
        $icoTime = (Get-Item -LiteralPath $icoPath).LastWriteTimeUtc
        if ((Get-Item -LiteralPath $genIcoScript).LastWriteTimeUtc -gt $icoTime -or
            ((Test-Path -LiteralPath $iconSrcPath) -and (Get-Item -LiteralPath $iconSrcPath).LastWriteTimeUtc -gt $icoTime)) {
            $needIcon = $true
        }
    }
    if ($needIcon) {
        & $genIcoScript -OutputPath $icoPath
        if ($LASTEXITCODE -ne 0) { throw 'Icon generation failed.' }
    }
    if (-not (Test-Path -LiteralPath $sidebarBgPath -PathType Leaf)) {
        throw "Sidebar background asset not found: $sidebarBgPath. Run installer\assets\prepare_sidebar_bg.ps1 first."
    }

    # 2. Locate Roslyn csc.exe via vswhere (fallback to Framework64 csc.exe)
    $csc = $null
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $vsRoot = & $vswhere -latest -products * -property installationPath
        if ($vsRoot) {
            $cand = Join-Path $vsRoot 'MSBuild\Current\Bin\Roslyn\csc.exe'
            if (Test-Path -LiteralPath $cand) { $csc = $cand }
        }
    }
    if (-not $csc) {
        $fxCsc = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe'
        if (Test-Path -LiteralPath $fxCsc) { $csc = $fxCsc }
    }
    if (-not $csc) {
        throw 'Could not locate C# compiler (csc.exe).'
    }
    Write-Host "Using C# compiler: $csc"

    # 3. Prepare directories & references
    $buildInstDir = Join-Path $root 'build\installer'
    $outFull = Join-Path $root $OutputDir
    New-Item -ItemType Directory -Path $buildInstDir, $outFull -Force | Out-Null

    $versionTxt = Join-Path $buildInstDir 'version.txt'
    [IO.File]::WriteAllText($versionTxt, $Version, [Text.UTF8Encoding]::new($false))

    $fx = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319'
    $wpf = Join-Path $fx 'WPF'
    $refs = @(
        "$fx\System.dll",
        "$fx\System.Core.dll",
        "$fx\System.Xaml.dll",
        "$fx\System.Net.Http.dll",
        "$fx\System.IO.Compression.dll",
        "$fx\System.IO.Compression.FileSystem.dll",
        "$fx\System.Runtime.Serialization.dll",
        "$fx\System.Web.Extensions.dll",
        "$wpf\WindowsBase.dll",
        "$wpf\PresentationCore.dll",
        "$wpf\PresentationFramework.dll"
    )
    $refArgs = $refs | ForEach-Object { "/reference:`"$_`"" }

    $manifestPath = Join-Path $PSScriptRoot 'assets\app.manifest'
    $commonSources = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'src\Common') -Filter '*.cs' | ForEach-Object { $_.FullName })

    # 4. Compile Uninstall.exe
    $uninstExe = Join-Path $buildInstDir 'Uninstall.exe'
    $uninstSources = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'src\Uninstaller') -Filter '*.cs' | ForEach-Object { $_.FullName })
    $uninstRsp = Join-Path $buildInstDir 'uninstall.rsp'
    $uninstArgs = @(
        '/nologo',
        '/target:winexe',
        '/platform:x64',
        '/optimize+',
        '/utf8output',
        "/out:`"$uninstExe`"",
        "/win32icon:`"$icoPath`"",
        "/win32manifest:`"$manifestPath`"",
        "/resource:`"$icoPath`",cmoss.ico"
    ) + $refArgs + $commonSources + $uninstSources
    [IO.File]::WriteAllLines($uninstRsp, $uninstArgs, [Text.UTF8Encoding]::new($false))

    Write-Host 'Compiling Uninstall.exe...'
    & $csc "@$uninstRsp"
    if ($LASTEXITCODE -ne 0) { throw "Uninstall.exe compilation failed with exit code $LASTEXITCODE" }

    # 5. Compile cMOSS-Setup-<Version>.exe
    $setupExe = Join-Path $outFull "cMOSS-Setup-$Version.exe"
    $setupSources = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'src\Setup') -Recurse -Filter '*.cs' | ForEach-Object { $_.FullName })

    $resArgs = @(
        "/resource:`"$versionTxt`",version.txt",
        "/resource:`"$(Join-Path $root 'LICENSE')`",LICENSE",
        "/resource:`"$(Join-Path $root 'third_party\cutlass\LICENSE.txt')`",license_cutlass.txt",
        "/resource:`"$(Join-Path $root 'third_party\rocblas\LICENSE.txt')`",license_rocblas.txt",
        "/resource:`"$(Join-Path $root 'third_party\qwen35\LICENSE.txt')`",license_qwen35.txt",
        "/resource:`"$icoPath`",cmoss.ico",
        "/resource:`"$sidebarBgPath`",sidebar_bg.png",
        "/resource:`"$uninstExe`",Uninstall.exe"
    )

    $cudaZip = Join-Path (Join-Path $root $DistDir) "cmoss-$Version-win-cu129.zip"
    $rocmZip = Join-Path (Join-Path $root $DistDir) "cmoss-$Version-win-rocm102.zip"

    if ($BundleMode -eq 'Embedded' -or $BundleMode -eq 'Auto') {
        if (Test-Path -LiteralPath $cudaZip -PathType Leaf) {
            $resArgs += "/resource:`"$cudaZip`",payload_cuda.zip"
            Write-Host "Embedding CUDA payload: $cudaZip"
        } elseif ($BundleMode -eq 'Embedded') {
            throw "Embedded mode requested but CUDA zip not found: $cudaZip"
        }

        if (Test-Path -LiteralPath $rocmZip -PathType Leaf) {
            $resArgs += "/resource:`"$rocmZip`",payload_rocm.zip"
            Write-Host "Embedding ROCm payload: $rocmZip"
        } elseif ($BundleMode -eq 'Embedded') {
            throw "Embedded mode requested but ROCm zip not found: $rocmZip"
        }
    }

    $setupRsp = Join-Path $buildInstDir 'setup.rsp'
    $setupArgs = @(
        '/nologo',
        '/target:winexe',
        '/platform:x64',
        '/optimize+',
        '/utf8output',
        "/out:`"$setupExe`"",
        "/win32icon:`"$icoPath`"",
        "/win32manifest:`"$manifestPath`""
    ) + $refArgs + $resArgs + $commonSources + $setupSources
    [IO.File]::WriteAllLines($setupRsp, $setupArgs, [Text.UTF8Encoding]::new($false))

    Write-Host "Compiling cMOSS-Setup-$Version.exe..."
    & $csc "@$setupRsp"
    if ($LASTEXITCODE -ne 0) { throw "cMOSS-Setup compilation failed with exit code $LASTEXITCODE" }

    foreach ($outFile in @($uninstExe, $setupExe)) {
        $fi = Get-Item -LiteralPath $outFile
        $hash = (Get-FileHash -LiteralPath $outFile -Algorithm SHA256).Hash
        Write-Host ("Built: {0} ({1:N2} MB) SHA256={2}" -f $fi.FullName, ($fi.Length / 1MB), $hash)
    }
} finally {
    Pop-Location
}
