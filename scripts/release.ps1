[CmdletBinding()]
param(
    [string]$Version,
    [ValidateSet('CUDA', 'ROCm')][string[]]$Backends = @('CUDA', 'ROCm'),
    [string]$DistDir = 'build/dist',
    [string]$Notes,
    [string]$NotesFile,
    [switch]$Clean,
    [switch]$SkipBuild,
    [switch]$SkipGitTag,
    [switch]$Draft,
    [switch]$SkipInstaller,
    [ValidateSet('Auto', 'Embedded', 'OnlineOnly')][string]$InstallerBundleMode = 'Auto',
    [ValidateSet('All', 'Zip', 'Exe', 'Installer')][string]$AssetTypes = 'All'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Resolve-GitHubToken {
    if ($env:GITHUB_TOKEN) { return $env:GITHUB_TOKEN.Trim() }
    if ($env:GH_TOKEN) { return $env:GH_TOKEN.Trim() }
    $credPath = Join-Path $env:USERPROFILE '.git-credentials'
    if (Test-Path -LiteralPath $credPath -PathType Leaf) {
        foreach ($line in Get-Content -LiteralPath $credPath -Encoding UTF8) {
            $trimmed = $line.Trim()
            if (-not $trimmed -or $trimmed -notmatch 'github\.com') { continue }
            try {
                $uri = [Uri]$trimmed
                if ($uri.UserInfo -and $uri.UserInfo.Contains(':')) {
                    $pass = $uri.UserInfo.Split(':', 2)[1]
                    if ($pass) { return [Uri]::UnescapeDataString($pass) }
                }
            } catch {
                continue
            }
        }
    }
    throw 'GitHub token not found. Set GITHUB_TOKEN / GH_TOKEN or configure ~/.git-credentials.'
}

function Invoke-GitHubJson {
    param(
        [Parameter(Mandatory)][string]$Method,
        [Parameter(Mandatory)][string]$Uri,
        [Parameter(Mandatory)][hashtable]$Headers,
        [object]$BodyObj
    )
    $params = @{
        Method  = $Method
        Uri     = $Uri
        Headers = $Headers
    }
    if ($null -ne $BodyObj) {
        $json = $BodyObj | ConvertTo-Json -Depth 10
        $params.Body = [Text.Encoding]::UTF8.GetBytes($json)
        $params.ContentType = 'application/json; charset=utf-8'
    }
    return Invoke-RestMethod @params
}

Push-Location $root
try {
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

    if ($NotesFile) {
        if (-not (Test-Path -LiteralPath $NotesFile -PathType Leaf)) {
            throw "NotesFile not found: $NotesFile"
        }
        $Notes = Get-Content -LiteralPath $NotesFile -Raw -Encoding UTF8
    }

    $uniqueBackends = @($Backends | Select-Object -Unique)

    if (-not $SkipBuild) {
        $buildScript = Join-Path $PSScriptRoot 'build.ps1'
        foreach ($backend in $uniqueBackends) {
            $buildArgs = @{
                Backend       = $backend
                Configuration = 'Release'
                Version       = $Version
                DistDir       = $DistDir
                SkipInstaller = $true
            }
            if ($Clean) { $buildArgs.Clean = $true }
            & $buildScript @buildArgs
            if ($LASTEXITCODE -ne 0) {
                throw "Build failed for backend $backend"
            }
        }
        if (-not $SkipInstaller) {
            $installerScript = Join-Path $root 'installer\build_installer.ps1'
            if (-not (Test-Path -LiteralPath $installerScript -PathType Leaf)) {
                throw "Installer build script not found: $installerScript"
            }
            $effectiveBundleMode = if ($InstallerBundleMode -eq 'Auto' -and ($uniqueBackends -contains 'CUDA') -and ($uniqueBackends -contains 'ROCm')) {
                'Embedded'
            } else {
                $InstallerBundleMode
            }
            & $installerScript -Version $Version -DistDir $DistDir -OutputDir $DistDir -BundleMode $effectiveBundleMode
            if ($LASTEXITCODE -ne 0) {
                throw "Installer build failed with exit code $LASTEXITCODE"
            }
        }
    }

    $distFull = Join-Path $root $DistDir
    if (-not (Test-Path -LiteralPath $distFull -PathType Container)) {
        throw "DistDir not found: $distFull"
    }
    $minAssetsPerType = $uniqueBackends.Count
    $assets = @()
    if ($AssetTypes -in @('All', 'Zip')) {
        $zips = @(Get-ChildItem -LiteralPath $distFull -Filter "cmoss-$Version-*.zip" -File | Where-Object { $_.Length -gt 0 } | Sort-Object Name)
        if ($zips.Count -lt $minAssetsPerType) {
            throw "Expected at least $minAssetsPerType release zip(s) matching cmoss-$Version-*.zip in $distFull, found $($zips.Count)."
        }
        $assets += $zips
    }
    if ($AssetTypes -in @('All', 'Exe')) {
        $exes = @(Get-ChildItem -LiteralPath $distFull -Filter "cmoss-$Version-*.exe" -File | Where-Object { $_.Length -gt 0 } | Sort-Object Name)
        if ($exes.Count -lt $minAssetsPerType) {
            throw "Expected at least $minAssetsPerType standalone exe(s) matching cmoss-$Version-*.exe in $distFull, found $($exes.Count)."
        }
        $assets += $exes
    }
    if (-not $SkipInstaller -and $AssetTypes -in @('All', 'Installer')) {
        $installerName = "cMOSS-Setup-$Version.exe"
        $installerPath = Join-Path $distFull $installerName
        if (-not (Test-Path -LiteralPath $installerPath -PathType Leaf) -or (Get-Item -LiteralPath $installerPath).Length -le 0) {
            throw "Expected installer executable $installerName in $distFull, but it was not found or is empty."
        }
        $assets += Get-Item -LiteralPath $installerPath
    }

    $remoteUrl = (& git remote get-url origin 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $remoteUrl) {
        throw 'Failed to get git remote origin URL.'
    }
    if ($remoteUrl -match 'github\.com[:/]([^/]+)/([^/.]+?)(?:\.git)?$') {
        $owner = $Matches[1]
        $repo = $Matches[2]
    } else {
        throw "Unsupported origin remote URL (expected GitHub): $remoteUrl"
    }

    if (-not $SkipGitTag) {
        & git rev-parse -q --verify "refs/tags/$Version" *> $null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Creating git tag $Version..."
            & git tag $Version
            if ($LASTEXITCODE -ne 0) { throw "Failed to create git tag $Version" }
        } else {
            Write-Host "Git tag $Version already exists locally."
        }
        Write-Host "Pushing git tag $Version to origin..."
        & git push origin $Version
        if ($LASTEXITCODE -ne 0) { throw "Failed to push git tag $Version" }
    }

    $token = Resolve-GitHubToken
    $apiHeaders = @{
        Authorization          = "Bearer $token"
        Accept                 = 'application/vnd.github+json'
        'X-GitHub-Api-Version' = '2022-11-28'
        'User-Agent'           = 'cMOSS-release'
    }

    $apiBase = "https://api.github.com/repos/$owner/$repo"
    $release = $null
    try {
        $release = Invoke-GitHubJson -Method 'GET' -Uri "$apiBase/releases/tags/$Version" -Headers $apiHeaders
    } catch {
        $resp = $_.Exception.Response
        if (-not $resp -or [int]$resp.StatusCode -ne 404) {
            throw
        }
    }

    if ($null -eq $release) {
        Write-Host "Creating GitHub Release $Version on $owner/$repo..."
        $payload = @{
            tag_name   = $Version
            name       = $Version
            body       = if ($Notes) { $Notes } else { "cMOSS $Version" }
            draft      = [bool]$Draft
            prerelease = $false
        }
        $release = Invoke-GitHubJson -Method 'POST' -Uri "$apiBase/releases" -Headers $apiHeaders -BodyObj $payload
    } else {
        Write-Host "Found existing GitHub Release $Version (id=$($release.id))."
        if ($Notes) {
            $patchPayload = @{ body = $Notes; draft = [bool]$Draft }
            $release = Invoke-GitHubJson -Method 'PATCH' -Uri "$apiBase/releases/$($release.id)" -Headers $apiHeaders -BodyObj $patchPayload
        }
    }

    $uploadBase = $release.upload_url -replace '\{\?name,label\}$', ''
    $curlExe = (Get-Command curl.exe -ErrorAction Stop).Source

    $tempCfg = [IO.Path]::GetTempFileName()
    try {
        [IO.File]::WriteAllText($tempCfg, "header = `"Authorization: Bearer $token`"`n", [Text.Encoding]::ASCII)
        foreach ($asset in $assets) {
            $existing = @($release.assets | Where-Object { $_.name -eq $asset.Name })
            foreach ($old in $existing) {
                Write-Host "Deleting existing asset $($old.name) (id=$($old.id))..."
                Invoke-GitHubJson -Method 'DELETE' -Uri "$apiBase/releases/assets/$($old.id)" -Headers $apiHeaders | Out-Null
            }

            $sizeMb = [math]::Round($asset.Length / 1MB, 2)
            $uploadUrl = "$uploadBase`?name=$([Uri]::EscapeDataString($asset.Name))"
            $contentType = if ($asset.Extension -ieq '.zip') { 'application/zip' } else { 'application/octet-stream' }
            Write-Host "Uploading $($asset.Name) ($sizeMb MB)..."
            $respJson = & $curlExe --silent --show-error --fail-with-body -K $tempCfg -X POST `
                -H "Accept: application/vnd.github+json" `
                -H "X-GitHub-Api-Version: 2022-11-28" `
                -H "User-Agent: cMOSS-release" `
                -H "Content-Type: $contentType" `
                --data-binary "@$($asset.FullName)" `
                $uploadUrl
            if ($LASTEXITCODE -ne 0) {
                throw "curl.exe upload failed for $($asset.Name) with exit code $LASTEXITCODE`: $respJson"
            }
            $uploaded = $respJson | ConvertFrom-Json
            Write-Host "Uploaded: $($uploaded.name) ($([math]::Round($uploaded.size / 1MB, 2)) MB)"
        }
    } finally {
        if (Test-Path -LiteralPath $tempCfg) {
            Remove-Item -LiteralPath $tempCfg -Force -ErrorAction SilentlyContinue
        }
    }

    Write-Host "Release published: $($release.html_url)"
} finally {
    Pop-Location
}
