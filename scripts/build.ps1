[CmdletBinding()]
param(
    [ValidatePattern('^\d+\.\d+(\.\d+)?$')][string]$MsvcVersion = '14.44',
    [ValidateSet('Release', 'Debug')][string]$Configuration = 'Release',
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe not found at $vswhere"
}
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) {
    throw 'Visual Studio C++ Build Tools are required.'
}

$cudaPath = $env:CUDA_PATH
if (-not $cudaPath -or -not (Test-Path $cudaPath)) {
    $fallbackCuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9'
    if (Test-Path $fallbackCuda) {
        $cudaPath = $fallbackCuda
    } else {
        throw 'CUDA_PATH is not set and default CUDA 12.9 directory was not found.'
    }
}

$vc = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$nvcc = Join-Path $cudaPath 'bin\nvcc.exe'
if (-not (Test-Path $vc)) { throw "vcvars64.bat not found at $vc" }
if (-not (Test-Path $nvcc)) { throw "nvcc.exe not found at $nvcc" }

Push-Location $root
try {
    if ($Clean -and (Test-Path 'build')) {
        Remove-Item -Recurse -Force 'build'
    }
    New-Item -ItemType Directory -Path 'build/obj' -Force | Out-Null
    New-Item -ItemType Directory -Path 'build/bin' -Force | Out-Null

    $clOpt = if ($Configuration -eq 'Debug') { '/Od /Zi' } else { '/O2 /DNDEBUG' }
    $nvccOpt = if ($Configuration -eq 'Debug') { '-G -O0 -lineinfo' } else { '-O3 -lineinfo' }
    $clBase = "/nologo /c /std:c++20 /EHsc /MD /utf-8 /W3 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_WIN32_WINNT=0x0A00 $clOpt /Iinclude /Ithird_party /I`"$cudaPath\include`""
    $nvccBase = "-std=c++20 $nvccOpt -gencode arch=compute_70,code=sm_70 --cudart=shared -Xptxas=-v -Xcompiler=/MD,/utf-8,/EHsc,/DNOMINMAX,/DWIN32_LEAN_AND_MEAN -Iinclude -Ithird_party -c"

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
        'src/ops/dispatcher.cpp'
    )
    $coreCu = @(
        'src/ops/sm70/sm70_ops.cu',
        'src/ops/sm70/cublas_gemm.cu',
        'src/ops/sm70/gemm_dual_fp16.cu',
        'src/ops/sm70/qwen35_ops_sm70.cu',
        'src/ops/sm70/deltanet_sm70.cu',
        'src/ops/sm70/dequant_convrot.cu',
        'src/ops/sm70/dit_ops_sm70.cu',
        'src/ops/sm70/flash_attn_sm70.cu',
        'src/ops/sm70/vae_ops_sm70.cu'
    )

    $commands = @("call `"$vc`" -vcvars_ver=$MsvcVersion")
    $coreObjs = @()

    foreach ($src in $coreCpp) {
        $objName = ([IO.Path]::GetFileNameWithoutExtension($src)) + '.obj'
        $objPath = "build/obj/$objName"
        $coreObjs += $objPath
        $commands += "cl.exe $clBase /Fo`"$objPath`" `"$src`""
    }
    foreach ($src in $coreCu) {
        $objName = ([IO.Path]::GetFileNameWithoutExtension($src)) + '.cu.obj'
        $objPath = "build/obj/$objName"
        $coreObjs += $objPath
        $commands += "`"$nvcc`" $nvccBase `"$src`" -o `"$objPath`""
    }

    $libs = "`"$cudaPath\lib\x64\cuda.lib`" `"$cudaPath\lib\x64\cudart.lib`" `"$cudaPath\lib\x64\cublas.lib`" `"$cudaPath\lib\x64\cublasLt.lib`" icu.lib shell32.lib"
    $serverLibs = "$libs ws2_32.lib"
    $coreObjArgs = ($coreObjs | ForEach-Object { "`"$_`"" }) -join ' '

    $serverCpp = @(
        'src/server/embedded_assets.cpp',
        'src/server/model_registry.cpp',
        'src/server/server_config.cpp',
        'src/server/gallery_store.cpp',
        'src/server/job_manager.cpp',
        'src/server/http_server.cpp'
    )
    $serverObjs = @()
    $webResObj = 'build/obj/webui_resources.res'

    foreach ($src in $serverCpp) {
        $objName = ([IO.Path]::GetFileNameWithoutExtension($src)) + '.obj'
        $objPath = "build/obj/$objName"
        $serverObjs += $objPath
        $commands += "cl.exe $clBase /Fo`"$objPath`" `"$src`""
    }
    $commands += "rc.exe /nologo /Iinclude /I. /fo `"$webResObj`" `"src/server/webui_resources.rc`""
    $serverObjArgs = (($serverObjs | ForEach-Object { "`"$_`"" }) -join ' ') + " `"$webResObj`""

    $entryObj = 'build/obj/cmoss.obj'
    $commands += "cl.exe $clBase /Fo`"$entryObj`" `"server/cmoss.cpp`""
    $commands += "link.exe /nologo /OUT:`"build/bin/cmoss.exe`" $coreObjArgs $serverObjArgs `"$entryObj`" $serverLibs"

    $batchLines = $commands | ForEach-Object { "$_ || exit /b 1" }
    $batchFile = Join-Path $root 'build/run_build.cmd'
    [IO.File]::WriteAllText($batchFile, ($batchLines -join "`r`n") + "`r`n", [Text.Encoding]::ASCII)

    Write-Host "Building cMOSS ($Configuration, MSVC $MsvcVersion, CUDA $cudaPath) -> build/bin/cmoss.exe..."
    cmd.exe /d /c "`"$batchFile`""
    if ($LASTEXITCODE -ne 0) {
        throw "Build failed with exit code $LASTEXITCODE"
    }
    Write-Host "Build succeeded."
} finally {
    Pop-Location
}
