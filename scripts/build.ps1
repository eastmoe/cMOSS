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
    [ValidateSet('Auto', 'Embedded', 'OnlineOnly')][string]$InstallerBundleMode = 'Auto',
    [ValidateRange(1, 256)][int]$Jobs = 14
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

function Get-BuildEnvironment {
    param(
        [Parameter(Mandatory)][string]$VcVarsPath,
        [Parameter(Mandatory)][string]$MsvcVersion,
        [string]$PrependPath
    )
    $envLines = & cmd.exe /d /c "call `"$VcVarsPath`" -vcvars_ver=$MsvcVersion >nul && set"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to initialize Visual Studio build environment ($VcVarsPath)."
    }
    $envMap = New-Object 'System.Collections.Generic.Dictionary[string,string]' ([StringComparer]::OrdinalIgnoreCase)
    foreach ($line in $envLines) {
        $eq = $line.IndexOf('=')
        if ($eq -le 0) { continue }
        $key = $line.Substring(0, $eq)
        $val = $line.Substring($eq + 1)
        $envMap[$key] = $val
    }
    if ($PrependPath) {
        $existingPath = if ($envMap.ContainsKey('PATH')) { $envMap['PATH'] } else { '' }
        $envMap['PATH'] = if ($existingPath) { "$PrependPath;$existingPath" } else { $PrependPath }
    }
    return $envMap
}

function Resolve-ToolPath {
    param(
        [Parameter(Mandatory)][string]$ToolName,
        [Parameter(Mandatory)]$EnvMap
    )
    if ([IO.Path]::IsPathRooted($ToolName)) {
        if (Test-Path -LiteralPath $ToolName -PathType Leaf) { return $ToolName }
        throw "Required tool not found: $ToolName"
    }
    $pathValue = if ($EnvMap.ContainsKey('PATH')) { $EnvMap['PATH'] } else { '' }
    foreach ($dir in ($pathValue -split ';')) {
        $trimmed = $dir.Trim()
        if (-not $trimmed) { continue }
        $candidate = Join-Path $trimmed $ToolName
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return $candidate
        }
    }
    throw "Could not resolve '$ToolName' from build PATH."
}

function Invoke-BuildJobs {
    param(
        [Parameter(Mandatory)][object[]]$JobsList,
        [Parameter(Mandatory)]$EnvMap,
        [Parameter(Mandatory)][string]$WorkingDirectory,
        [Parameter(Mandatory)][int]$MaxSlots
    )
    $pending = [System.Collections.Generic.List[object]]::new()
    foreach ($j in $JobsList) { $pending.Add($j) }
    $running = [System.Collections.Generic.List[object]]::new()
    $usedSlots = 0

    try {
        while ($pending.Count -gt 0 -or $running.Count -gt 0) {
            $launched = $true
            while ($launched -and $pending.Count -gt 0) {
                $launched = $false
                for ($i = 0; $i -lt $pending.Count; $i++) {
                    $job = $pending[$i]
                    $rawWeight = if ($null -ne $job.Weight) { [int]$job.Weight } else { 1 }
                    $effectiveWeight = [Math]::Max(1, [Math]::Min($rawWeight, $MaxSlots))
                    if ($running.Count -eq 0 -or ($usedSlots + $effectiveWeight -le $MaxSlots)) {
                        $pending.RemoveAt($i)
                        $psi = [System.Diagnostics.ProcessStartInfo]::new()
                        $psi.FileName = $job.FilePath
                        $psi.Arguments = $job.Arguments
                        $psi.WorkingDirectory = $WorkingDirectory
                        $psi.UseShellExecute = $false
                        $psi.RedirectStandardOutput = $true
                        $psi.RedirectStandardError = $true
                        $psi.CreateNoWindow = $true
                        $psi.EnvironmentVariables.Clear()
                        foreach ($kv in $EnvMap.GetEnumerator()) {
                            $psi.EnvironmentVariables[$kv.Key] = $kv.Value
                        }
                        $proc = [System.Diagnostics.Process]::new()
                        $proc.StartInfo = $psi
                        if (-not $proc.Start()) {
                            throw "Failed to start build job '$($job.Label)'"
                        }
                        $outTask = $proc.StandardOutput.ReadToEndAsync()
                        $errTask = $proc.StandardError.ReadToEndAsync()
                        $running.Add([PSCustomObject]@{
                            Job     = $job
                            Process = $proc
                            OutTask = $outTask
                            ErrTask = $errTask
                            Weight  = $effectiveWeight
                        })
                        $usedSlots += $effectiveWeight
                        $launched = $true
                        break
                    }
                }
            }

            if ($running.Count -eq 0) { break }

            $completedIdx = -1
            while ($completedIdx -lt 0) {
                for ($i = 0; $i -lt $running.Count; $i++) {
                    if ($running[$i].Process.HasExited) {
                        $completedIdx = $i
                        break
                    }
                }
                if ($completedIdx -lt 0) {
                    Start-Sleep -Milliseconds 50
                }
            }

            $entry = $running[$completedIdx]
            $running.RemoveAt($completedIdx)
            $usedSlots -= $entry.Weight

            $proc = $entry.Process
            $proc.WaitForExit()
            $stdout = $entry.OutTask.GetAwaiter().GetResult()
            $stderr = $entry.ErrTask.GetAwaiter().GetResult()
            $exitCode = $proc.ExitCode
            $proc.Dispose()

            if ($exitCode -ne 0) {
                Write-Host "Build job failed [$($entry.Job.Label)] (exit code $exitCode):" -ForegroundColor Red
                Write-Host "  Command: `"$($entry.Job.FilePath)`" $($entry.Job.Arguments)"
                if ($stdout -and $stdout.Trim()) { Write-Host $stdout.TrimEnd() }
                if ($stderr -and $stderr.Trim()) { Write-Host $stderr.TrimEnd() }
                throw "Build failed at '$($entry.Job.Label)' with exit code $exitCode"
            }

            if ($stdout -and $stdout.Trim()) { Write-Host $stdout.TrimEnd() }
            if ($stderr -and $stderr.Trim()) { Write-Host $stderr.TrimEnd() }
        }
    } finally {
        foreach ($entry in $running) {
            try {
                if (-not $entry.Process.HasExited) {
                    $entry.Process.Kill()
                    $entry.Process.WaitForExit(3000) | Out-Null
                }
            } catch {
            } finally {
                $entry.Process.Dispose()
            }
        }
    }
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

    $clOpt = if ($Configuration -eq 'Debug') {
        if ($Backend -eq 'CUDA') { "/Od /Zi /FS /Fd`"$objDir/cmoss_host.pdb`"" } else { '/Od /Zi' }
    } else {
        '/O2 /DNDEBUG'
    }
    $clBase = "/nologo /c /std:c++20 /EHsc /MD /utf-8 /W3 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_WIN32_WINNT=0x0A00 $clOpt /Iinclude /Ithird_party"
    $rocmBin = $null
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
        $clBase += " /DCMOSS_USE_ROCM /D__HIP_PLATFORM_AMD__ /I`"$RocmPath\include`""
        $hipOpt = if ($Configuration -eq 'Debug') { '-O0 -g' } else { '-O3 -DNDEBUG' }
        $uniqueRocmArch = @($RocmArch | Select-Object -Unique)
        $rocmArchCount = $uniqueRocmArch.Count
        $hipArch = ($uniqueRocmArch | ForEach-Object { "--offload-arch=$_" }) -join ' '
        $gpuCompileArgs = "-x hip -std=c++20 $hipOpt -fms-runtime-lib=dll -fexceptions -fcxx-exceptions -DCMOSS_USE_ROCM -DNOMINMAX -DWIN32_LEAN_AND_MEAN -Iinclude -Ithird_party --rocm-path=`"$RocmPath`" --rocm-device-lib-path=`"$bitcodeDir`" -mcode-object-version=6 $hipArch -c"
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
        $nvccOpt = if ($Configuration -eq 'Debug') { '-G -O0' } else { '-O3' }
        $gpuCompileArgs = "-std=c++20 $nvccOpt --cudart=shared --compress-mode=size -Xptxas=-v -Xcompiler=/MD,/utf-8,/EHsc,/DNOMINMAX,/DWIN32_LEAN_AND_MEAN -Iinclude -Ithird_party -c"
        $sm70Arch = '-gencode arch=compute_70,code=sm_70'
        $ptxFallbackArch = '-gencode arch=compute_50,code=compute_50 -gencode arch=compute_60,code=compute_60'
        # Compile native SASS for SM70/75/86/89/120 and keep PTX fallback for older/future GPUs.
        $sharedCudaArch = "$sm70Arch -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 $ptxFallbackArch"
        $cutlassArch = "$sm70Arch -gencode arch=compute_75,code=[sm_75,compute_75] -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 $ptxFallbackArch"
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
        $coreObjs += "$objDir/$objName"
    }
    foreach ($src in $gpuSources) {
        $objName = ([IO.Path]::GetFileNameWithoutExtension($src)) + '.cu.obj'
        $coreObjs += "$objDir/$objName"
    }

    $serverLibs = "$libs icu.lib cabinet.lib shell32.lib ole32.lib windowscodecs.lib ws2_32.lib user32.lib gdi32.lib winhttp.lib"
    $coreObjArgs = ($coreObjs | ForEach-Object { "`"$_`"" }) -join ' '

    $serverCpp = @(
        'src/server/browser_launcher.cpp',
        'src/server/embedded_assets.cpp',
        'src/server/model_registry.cpp',
        'src/server/mhtml_parser.cpp',
        'src/server/server_config.cpp',
        'src/server/ai_polish_client.cpp',
        'src/server/gallery_store.cpp',
        'src/server/job_manager.cpp',
        'src/server/http_server.cpp',
        'src/server/tray_app.cpp'
    )
    $serverObjs = @()
    $webResObj = "$objDir/webui_resources.res"

    foreach ($src in $serverCpp) {
        $objName = ([IO.Path]::GetFileNameWithoutExtension($src)) + '.obj'
        $serverObjs += "$objDir/$objName"
    }
    $serverObjArgs = (($serverObjs | ForEach-Object { "`"$_`"" }) -join ' ') + " `"$webResObj`""

    $entryObj = "$objDir/cmoss.obj"
    $allCpp = @($coreCpp) + @($serverCpp) + @('server/cmoss.cpp')

    $buildEnv = Get-BuildEnvironment -VcVarsPath $vc -MsvcVersion $MsvcVersion -PrependPath $rocmBin
    $hostTool = Resolve-ToolPath -ToolName $hostCompiler -EnvMap $buildEnv
    $rcTool = Resolve-ToolPath -ToolName 'rc.exe' -EnvMap $buildEnv
    $linkTool = Resolve-ToolPath -ToolName 'link.exe' -EnvMap $buildEnv

    $compileJobs = @()
    if ($Backend -eq 'CUDA') {
        $cutlassThreads = [Math]::Min($Jobs, 7)
        $msvcThreads = [Math]::Max(1, $Jobs - $cutlassThreads)
        $sharedThreads = [Math]::Min($Jobs, 2)

        $compileJobs += [PSCustomObject]@{
            Label     = $cutlassSource
            FilePath  = $nvcc
            Arguments = "$gpuCompileArgs --threads $cutlassThreads $cutlassArch --expt-relaxed-constexpr -Xcompiler=/Zc:__cplusplus,/bigobj -Ithird_party/cutlass/include `"$cutlassSource`" -o `"$objDir/$(([IO.Path]::GetFileNameWithoutExtension($cutlassSource))).cu.obj`""
            Weight    = $cutlassThreads
        }
        $cppArgs = ($allCpp | ForEach-Object { "`"$_`"" }) -join ' '
        $compileJobs += [PSCustomObject]@{
            Label     = "msvc ($($allCpp.Count) cpp, /MP$msvcThreads)"
            FilePath  = $hostTool
            Arguments = "$clBase /MP$msvcThreads /Fo`"$objDir/`" $cppArgs"
            Weight    = $msvcThreads
        }
        foreach ($src in $gpuSources) {
            if ($src -eq $cutlassSource) { continue }
            $objPath = "$objDir/$(([IO.Path]::GetFileNameWithoutExtension($src))).cu.obj"
            if ($src -eq $sm70Source) {
                $compileJobs += [PSCustomObject]@{
                    Label     = $src
                    FilePath  = $nvcc
                    Arguments = "$gpuCompileArgs --threads 1 $sm70Arch `"$src`" -o `"$objPath`""
                    Weight    = 1
                }
            } else {
                $compileJobs += [PSCustomObject]@{
                    Label     = $src
                    FilePath  = $nvcc
                    Arguments = "$gpuCompileArgs --threads $sharedThreads $sharedCudaArch `"$src`" -o `"$objPath`""
                    Weight    = $sharedThreads
                }
            }
        }
    } else {
        $hipHeavySource = 'src/ops/rocm/hip_gemm.cu'
        $hipHeavyThreads = [Math]::Min($Jobs, $rocmArchCount)
        $hipOtherThreads = [Math]::Min($Jobs, [Math]::Min($rocmArchCount, 2))
        $compileJobs += [PSCustomObject]@{
            Label     = $hipHeavySource
            FilePath  = $hip
            Arguments = "$gpuCompileArgs --offload-jobs=$hipHeavyThreads `"$hipHeavySource`" -o `"$objDir/$(([IO.Path]::GetFileNameWithoutExtension($hipHeavySource))).cu.obj`""
            Weight    = $hipHeavyThreads
        }
        foreach ($src in $gpuSources) {
            if ($src -eq $hipHeavySource) { continue }
            $objPath = "$objDir/$(([IO.Path]::GetFileNameWithoutExtension($src))).cu.obj"
            $compileJobs += [PSCustomObject]@{
                Label     = $src
                FilePath  = $hip
                Arguments = "$gpuCompileArgs --offload-jobs=$hipOtherThreads `"$src`" -o `"$objPath`""
                Weight    = $hipOtherThreads
            }
        }
        foreach ($src in $allCpp) {
            $objPath = "$objDir/$(([IO.Path]::GetFileNameWithoutExtension($src))).obj"
            $compileJobs += [PSCustomObject]@{
                Label     = $src
                FilePath  = $hostTool
                Arguments = "$clBase /Fo`"$objPath`" `"$src`""
                Weight    = 1
            }
        }
    }

    $compileJobs += [PSCustomObject]@{
        Label     = 'webui_resources.rc'
        FilePath  = $rcTool
        Arguments = "/nologo /Iinclude /I. /fo `"$webResObj`" `"src/server/webui_resources.rc`""
        Weight    = 1
    }

    Write-Host "Building cMOSS ($Configuration, MSVC $MsvcVersion, Jobs=$Jobs, $toolchain) -> $binDir/cmoss.exe..."
    Invoke-BuildJobs -JobsList $compileJobs -EnvMap $buildEnv -WorkingDirectory $root -MaxSlots $Jobs
    $linkJob = [PSCustomObject]@{
        Label     = 'link cmoss.exe'
        FilePath  = $linkTool
        Arguments = "/nologo /SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup /MANIFEST:NO /OUT:`"$binDir/cmoss.exe`" $coreObjArgs $serverObjArgs `"$entryObj`" $serverLibs"
        Weight    = 1
    }
    Invoke-BuildJobs -JobsList @($linkJob) -EnvMap $buildEnv -WorkingDirectory $root -MaxSlots 1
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
