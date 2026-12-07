[CmdletBinding()]
param(
    [ValidatePattern('^\d+\.\d+(\.\d+)?$')][string]$MsvcVersion = '14.44',
    [ValidateSet('Release', 'Debug')][string]$Configuration = 'Release',
    [switch]$Clean,
    [ValidateSet('CUDA', 'ROCm')][string]$Backend = 'CUDA',
    [string]$RocmPath,
    [ValidateNotNullOrEmpty()]
    [ValidateSet('gfx9-generic', 'gfx10-1-generic', 'gfx10-3-generic', 'gfx11-generic', 'gfx12-generic')]
    [string[]]$RocmArch = @('gfx9-generic', 'gfx10-1-generic', 'gfx10-3-generic', 'gfx11-generic', 'gfx12-generic'),
    [string]$Version,
    [string]$DistDir = 'build/dist',
    [switch]$SkipPackage,
    [switch]$SkipInstaller,
    [ValidateSet('Auto', 'Embedded', 'OnlineOnly')][string]$InstallerBundleMode = 'Auto'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

function Copy-FileIfChanged {
    param(
        [Parameter(Mandatory)][string]$SourcePath,
        [Parameter(Mandatory)][string]$DestinationDir
    )
    if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) {
        throw "Required runtime file not found: $SourcePath"
    }
    $srcItem = Get-Item -LiteralPath $SourcePath
    $dstPath = Join-Path $DestinationDir $srcItem.Name
    if (Test-Path -LiteralPath $dstPath -PathType Leaf) {
        $dstItem = Get-Item -LiteralPath $dstPath
        if ($dstItem.Length -eq $srcItem.Length -and $dstItem.LastWriteTimeUtc -eq $srcItem.LastWriteTimeUtc) {
            return
        }
    }
    Copy-Item -LiteralPath $SourcePath -Destination $dstPath -Force
}

if (-not $Version) {
    $versionFile = Join-Path $root 'VERSION'
    if (-not (Test-Path -LiteralPath $versionFile -PathType Leaf)) {
        throw "VERSION file not found at $versionFile and -Version was not specified."
    }
    $Version = (Get-Content -LiteralPath $versionFile -Raw).Trim()
}
if (-not $Version) {
    throw 'Version string cannot be empty.'
}
$versionHeader = Join-Path $root 'include/cmoss/core/version.hpp'
if (Test-Path -LiteralPath $versionHeader -PathType Leaf) {
    $headerText = Get-Content -LiteralPath $versionHeader -Raw
    if ($headerText -match 'kVersion\s*=\s*"([^"]+)"') {
        $headerVersion = $Matches[1]
        if ($headerVersion -ne $Version) {
            throw "Version mismatch: VERSION/parameter is '$Version' but version.hpp has '$headerVersion'."
        }
    }
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe not found at $vswhere"
}
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) {
    throw 'Visual Studio C++ Build Tools are required.'
}

$vc = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vc)) { throw "vcvars64.bat not found at $vc" }

Push-Location $root
try {
    $buildDir = if ($Backend -eq 'ROCm') { 'build/rocm' } else { 'build' }
    $objDir = "$buildDir/obj"
    $binDir = "$buildDir/bin"
    if ($Clean -and (Test-Path -LiteralPath $objDir)) {
        $resolvedObjDir = (Resolve-Path -LiteralPath $objDir).Path
        $expectedObjDir = [IO.Path]::GetFullPath((Join-Path $root $objDir))
        if ($resolvedObjDir -ne $expectedObjDir) {
            throw "Refusing to clean unexpected path $resolvedObjDir"
        }
        foreach ($dir in @('build', $buildDir, $objDir) | Select-Object -Unique) {
            if ((Get-Item -LiteralPath $dir).Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "Refusing to clean through a directory link: $dir"
            }
        }
        Remove-Item -LiteralPath $resolvedObjDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $objDir, $binDir -Force | Out-Null

    $clOpt = if ($Configuration -eq 'Debug') { '/Od /Zi' } else { '/O2 /DNDEBUG' }
    $clBase = "/nologo /c /std:c++20 /EHsc /MD /utf-8 /W3 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_WIN32_WINNT=0x0A00 $clOpt /Iinclude /Ithird_party"
    $commands = @("call `"$vc`" -vcvars_ver=$MsvcVersion")
    if ($Backend -eq 'ROCm') {
        if (-not $RocmPath) {
            $rocmSdk = Join-Path $root '.venv\Scripts\rocm-sdk.exe'
            if (-not (Test-Path -LiteralPath $rocmSdk)) {
                throw 'ROCm SDK was not found in .venv. Install the SDK there or pass -RocmPath.'
            }
            $RocmPath = & $rocmSdk path --root
            if ($LASTEXITCODE -ne 0 -or -not $RocmPath) {
                throw 'Could not locate the ROCm development SDK. Install rocm[devel] in .venv.'
            }
        }
        $RocmPath = (Resolve-Path -LiteralPath $RocmPath).Path
        $rocmBin = Join-Path $RocmPath 'bin'
        $llvmBin = Join-Path $RocmPath 'lib\llvm\bin'
        if (-not (Test-Path -LiteralPath "$llvmBin\amdclang++.exe")) { $llvmBin = $rocmBin }
        $hip = Join-Path $llvmBin 'amdclang++.exe'
        $hostCompiler = Join-Path $llvmBin 'amdclang-cl.exe'
        $bitcodeDir = Join-Path $RocmPath 'lib\llvm\amdgcn\bitcode'
        if (-not (Test-Path -LiteralPath $bitcodeDir)) {
            $bitcodeDir = Join-Path $RocmPath 'amdgcn\bitcode'
        }
        foreach ($file in @($hip, $hostCompiler, "$bitcodeDir\ockl.bc", "$RocmPath\lib\amdhip64.lib")) {
            if (-not (Test-Path -LiteralPath $file)) { throw "Missing ROCm SDK file: $file" }
        }
        $hipDlls = @(Get-ChildItem -LiteralPath $rocmBin -Filter 'amdhip64*.dll' -File)
        if (-not $hipDlls) { throw "HIP runtime DLL was not found in $rocmBin" }
        $commands += "set `"PATH=$rocmBin;%PATH%`""
        $clBase += " /DCMOSS_USE_ROCM /D__HIP_PLATFORM_AMD__ /I`"$RocmPath\include`""
        $hipOpt = if ($Configuration -eq 'Debug') { '-O0 -g' } else { '-O3 -DNDEBUG' }
        $hipArch = ($RocmArch | Select-Object -Unique | ForEach-Object { "--offload-arch=$_" }) -join ' '
        $gpuCompile = "`"$hip`" -x hip -std=c++20 $hipOpt -fms-runtime-lib=dll -fexceptions -fcxx-exceptions -DCMOSS_USE_ROCM -DNOMINMAX -DWIN32_LEAN_AND_MEAN -Iinclude -Ithird_party --rocm-path=`"$RocmPath`" --rocm-device-lib-path=`"$bitcodeDir`" -mcode-object-version=6 $hipArch -c"
        $libs = "`"$RocmPath\lib\amdhip64.lib`""
        $rocmSdkExe = Join-Path $root '.venv\Scripts\rocm-sdk.exe'
        $rocmVerRaw = $null
        if (Test-Path -LiteralPath $rocmSdkExe -PathType Leaf) {
            $rocmVerRaw = (& $rocmSdkExe version 2>$null | Out-String).Trim()
        }
        if (-not $rocmVerRaw -and (Test-Path -LiteralPath "$RocmPath\.info\version" -PathType Leaf)) {
            $rocmVerRaw = (Get-Content -LiteralPath "$RocmPath\.info\version" -Raw).Trim()
        }
        if ($rocmVerRaw -match '(\d+)\.(\d+)') {
            $backendTag = "rocm$($Matches[1])$($Matches[2])"
        } elseif ($RocmPath -match '(\d+)\.(\d+)') {
            $backendTag = "rocm$($Matches[1])$($Matches[2])"
        } else {
            $backendTag = 'rocm'
        }
        $platformTag = "win-$backendTag"
        $toolchain = "ROCm $RocmPath ($platformTag), $($RocmArch -join ', ')"
    } else {
        $cudaPath = $env:CUDA_PATH
        if (-not $cudaPath -or -not (Test-Path -LiteralPath $cudaPath)) {
            $cudaPath = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9'
        }
        $nvcc = Join-Path $cudaPath 'bin\nvcc.exe'
        if (-not (Test-Path -LiteralPath $nvcc)) { throw "nvcc.exe not found at $nvcc" }
        $nvccVerOut = (& $nvcc --version 2>&1 | Out-String)
        if ($nvccVerOut -match 'release\s+(\d+)\.(\d+)') {
            $cudaMajor = $Matches[1]
            $cudaMinor = $Matches[2]
        } elseif ($cudaPath -match 'v(\d+)\.(\d+)') {
            $cudaMajor = $Matches[1]
            $cudaMinor = $Matches[2]
        } else {
            throw "Could not determine CUDA version from nvcc or CUDA_PATH ($cudaPath)"
        }
        $backendTag = "cu$cudaMajor$cudaMinor"
        $platformTag = "win-$backendTag"
        $hostCompiler = 'cl.exe'
        $clBase += " /I`"$cudaPath\include`""
        $nvccOpt = if ($Configuration -eq 'Debug') { '-G -O0 -lineinfo' } else { '-O3 -lineinfo' }
        $gpuCompile = "`"$nvcc`" -std=c++20 $nvccOpt --cudart=shared -Xptxas=-v -Xcompiler=/MD,/utf-8,/EHsc,/DNOMINMAX,/DWIN32_LEAN_AND_MEAN -Iinclude -Ithird_party -c"
        $sm70Arch = '-gencode arch=compute_70,code=sm_70'
        # Keep native SM70 code for the shared kernels and PTX for driver JIT on other GPUs.
        $sharedCudaArch = "$sm70Arch -gencode arch=compute_50,code=compute_50 -gencode arch=compute_60,code=compute_60"
        $cutlassArch = "$sharedCudaArch -gencode arch=compute_75,code=compute_75"
        $libs = "`"$cudaPath\lib\x64\cuda.lib`" `"$cudaPath\lib\x64\cudart.lib`""
        $toolchain = "CUDA $cudaPath ($platformTag)"
    }

    $coreCpp = @(
        'src/core/types.cpp',
        'src/core/logger.cpp',
        'src/memory/vram_arena.cpp',
        'src/memory/pinned_pool.cpp',
        'src/memory/prompt_cache.cpp',
        'src/memory/host_model_cache.cpp',
        'src/format/mmap_file.cpp',
        'src/format/comfy_quant.cpp',
        'src/format/safetensors.cpp',
        'src/format/gguf.cpp',
        'src/format/lora.cpp',
        'src/format/png_io.cpp',
        'src/models/qwen35_tokenizer.cpp',
        'src/models/qwen35_encoder.cpp',
        'src/models/moss_dit.cpp',
        'src/models/flux2_vae.cpp',
        'src/pipeline/moss_pipeline.cpp',
        'src/sampling/scheduler.cpp',
        'src/sampling/sampler.cpp',
        'src/ops/dispatcher.cpp',
        'src/ops/gemm.cpp'
    )
    $gpuSources = @(
        'src/ops/cuda/cuda_ops.cu',
        'src/ops/cuda/precision_ops.cu',
        'src/ops/cuda/gemm_dual_fp16.cu',
        'src/ops/cuda/qwen35_ops.cu',
        'src/ops/cuda/deltanet.cu',
        'src/ops/cuda/dequant_convrot.cu',
        'src/ops/cuda/dit_ops.cu',
        'src/ops/cuda/vae_ops.cu'
    )
    $sm70Source = 'src/ops/sm70/flash_attn_sm70.cu'
    $cutlassSource = 'src/ops/cuda/cutlass_gemm.cu'
    if ($Backend -eq 'ROCm') {
        $gpuSources += 'src/ops/rocm/hip_gemm.cu'
    } else {
        $gpuSources += @($cutlassSource, $sm70Source)
    }
    $coreObjs = @()

    foreach ($src in $coreCpp) {
        $objName = ([IO.Path]::GetFileNameWithoutExtension($src)) + '.obj'
        $objPath = "$objDir/$objName"
        $coreObjs += $objPath
        $commands += "`"$hostCompiler`" $clBase /Fo`"$objPath`" `"$src`""
    }
    foreach ($src in $gpuSources) {
        $objName = ([IO.Path]::GetFileNameWithoutExtension($src)) + '.cu.obj'
        $objPath = "$objDir/$objName"
        $coreObjs += $objPath
        $arch = if ($Backend -eq 'CUDA') {
            if ($src -eq $sm70Source) {
                $sm70Arch
            } elseif ($src -eq $cutlassSource) {
                "$cutlassArch --expt-relaxed-constexpr -Xcompiler=/Zc:__cplusplus,/bigobj -Ithird_party/cutlass/include"
            } else {
                $sharedCudaArch
            }
        }
        $commands += "$gpuCompile $arch `"$src`" -o `"$objPath`""
    }

    $serverLibs = "$libs icu.lib cabinet.lib shell32.lib ole32.lib ws2_32.lib user32.lib gdi32.lib"
    $coreObjArgs = ($coreObjs | ForEach-Object { "`"$_`"" }) -join ' '

    $serverCpp = @(
        'src/server/browser_launcher.cpp',
        'src/server/embedded_assets.cpp',
        'src/server/model_registry.cpp',
        'src/server/server_config.cpp',
        'src/server/gallery_store.cpp',
        'src/server/job_manager.cpp',
        'src/server/http_server.cpp',
        'src/server/tray_app.cpp'
    )
    $serverObjs = @()
    $webResObj = "$objDir/webui_resources.res"

    foreach ($src in $serverCpp) {
        $objName = ([IO.Path]::GetFileNameWithoutExtension($src)) + '.obj'
        $objPath = "$objDir/$objName"
        $serverObjs += $objPath
        $commands += "`"$hostCompiler`" $clBase /Fo`"$objPath`" `"$src`""
    }
    $commands += "rc.exe /nologo /Iinclude /I. /fo `"$webResObj`" `"src/server/webui_resources.rc`""
    $serverObjArgs = (($serverObjs | ForEach-Object { "`"$_`"" }) -join ' ') + " `"$webResObj`""

    $entryObj = "$objDir/cmoss.obj"
    $commands += "`"$hostCompiler`" $clBase /Fo`"$entryObj`" `"server/cmoss.cpp`""
    $commands += "link.exe /nologo /SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup /MANIFEST:NO /OUT:`"$binDir/cmoss.exe`" $coreObjArgs $serverObjArgs `"$entryObj`" $serverLibs"

    $batchLines = @('@echo off') + @($commands | ForEach-Object { "$_ || exit /b 1" })
    $batchFile = Join-Path $root "$buildDir/run_build.cmd"
    [IO.File]::WriteAllLines($batchFile, $batchLines, [Text.Encoding]::ASCII)

    Write-Host "Building cMOSS ($Configuration, MSVC $MsvcVersion, $toolchain) -> $binDir/cmoss.exe..."
    cmd.exe /d /c "`"$batchFile`""
    if ($LASTEXITCODE -ne 0) {
        throw "Build failed with exit code $LASTEXITCODE"
    }
    $binFull = (Resolve-Path -LiteralPath $binDir).Path
    $stagedItems = @('cmoss.exe')
    if ($Backend -eq 'ROCm') {
        # Stage the HIP runtime and its companion DLLs for SDK-free distribution.
        $rocmDlls = @($hipDlls.FullName) + @(
            "$rocmBin\amd_comgr.dll",
            "$rocmBin\rocm_kpack.dll"
        )
        foreach ($dll in $rocmDlls) {
            Copy-FileIfChanged -SourcePath $dll -DestinationDir $binFull
            $stagedItems += [IO.Path]::GetFileName($dll)
        }

        $legacyCmd = Join-Path $binFull 'cmoss-rocm.cmd'
        if (Test-Path -LiteralPath $legacyCmd) {
            Remove-Item -LiteralPath $legacyCmd -Force
        }
    } else {
        $cudaBin = Join-Path $cudaPath 'bin'
        $cudaRuntime = "cudart64_$cudaMajor.dll"
        Copy-FileIfChanged -SourcePath (Join-Path $cudaBin $cudaRuntime) -DestinationDir $binFull
        $stagedItems += $cudaRuntime
    }
    Write-Host "Build succeeded (staged runtime in $binDir)."

    if (-not $SkipPackage) {
        Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
        $distFull = Join-Path $root $DistDir
        New-Item -ItemType Directory -Path $distFull -Force | Out-Null
        $zipName = "cmoss-$Version-$platformTag.zip"
        $zipPath = Join-Path $distFull $zipName
        $zipTmp = "$zipPath.tmp"
        if (Test-Path -LiteralPath $zipTmp) { Remove-Item -LiteralPath $zipTmp -Force }

        Write-Host "Packaging $zipName..."
        $archive = [IO.Compression.ZipFile]::Open($zipTmp, [IO.Compression.ZipArchiveMode]::Create)
        try {
            $licensePath = Join-Path $root 'LICENSE'
            if (Test-Path -LiteralPath $licensePath -PathType Leaf) {
                [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $licensePath, 'LICENSE', [IO.Compression.CompressionLevel]::Optimal) | Out-Null
            }
            $vendor = if ($Backend -eq 'CUDA') { 'cutlass' } else { 'rocblas' }
            $vendorLicense = Join-Path $root "third_party/$vendor/LICENSE.txt"
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $vendorLicense, "licenses/$vendor.txt", [IO.Compression.CompressionLevel]::Optimal) | Out-Null
            $tokenizerLicense = Join-Path $root 'third_party/qwen35/LICENSE.txt'
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $tokenizerLicense, 'licenses/qwen35.txt', [IO.Compression.CompressionLevel]::Optimal) | Out-Null
            foreach ($relItem in ($stagedItems | Select-Object -Unique)) {
                $itemPath = Join-Path $binFull $relItem
                [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $itemPath, $relItem, [IO.Compression.CompressionLevel]::Optimal) | Out-Null
            }
        } finally {
            $archive.Dispose()
        }
        if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath -Force }
        Move-Item -LiteralPath $zipTmp -Destination $zipPath -Force
        $zipSizeMb = [math]::Round((Get-Item -LiteralPath $zipPath).Length / 1MB, 2)
        Write-Host "Packaged: $zipPath ($zipSizeMb MB)"

        $exeDistName = "cmoss-$Version-$backendTag.exe"
        $exeDistPath = Join-Path $distFull $exeDistName
        Copy-Item -LiteralPath (Join-Path $binFull 'cmoss.exe') -Destination $exeDistPath -Force
        $exeSizeMb = [math]::Round((Get-Item -LiteralPath $exeDistPath).Length / 1MB, 2)
        Write-Host "Staged standalone exe: $exeDistPath ($exeSizeMb MB)"

        if (-not $SkipInstaller) {
            $installerScript = Join-Path $root 'installer\build_installer.ps1'
            if (-not (Test-Path -LiteralPath $installerScript -PathType Leaf)) {
                throw "Installer build script not found: $installerScript"
            }
            Write-Host "Building installer (BundleMode=$InstallerBundleMode)..."
            & $installerScript -Version $Version -DistDir $DistDir -OutputDir $DistDir -BundleMode $InstallerBundleMode
            if ($LASTEXITCODE -ne 0) {
                throw "Installer build failed with exit code $LASTEXITCODE"
            }
        }
    }
} finally {
    Pop-Location
}
