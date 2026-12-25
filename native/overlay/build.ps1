[CmdletBinding()]
param(
    [string]$Version = ''
)

$ErrorActionPreference = 'Stop'

$ScriptDir     = Split-Path -Parent $MyInvocation.MyCommand.Path
$SrcFile       = Join-Path $ScriptDir 'src\main.cpp'
$ThirdPartyDir = Join-Path $ScriptDir 'third_party'
$ManifestFile  = Join-Path $ScriptDir 'release.json'
$BuildDir      = Join-Path $ScriptDir 'build'
$ObjDir        = Join-Path $BuildDir 'obj\'
$OutExe        = Join-Path $BuildDir 'backporch-overlay.exe'

$ResolvedVersion = $Version.Trim()
if (-not $ResolvedVersion -and (Test-Path -LiteralPath $ManifestFile)) {
    try {
        $manifest = Get-Content -LiteralPath $ManifestFile -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($manifest -and $manifest.tag) {
            $ResolvedVersion = ([string]$manifest.tag).Trim()
        }
    } catch {
        Write-Warning "Failed reading $ManifestFile`: $_"
    }
}
if (-not $ResolvedVersion) {
    $ResolvedVersion = 'dev'
}

function Find-VcVars64 {
    $vswhereCandidates = @(
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe",
        "${env:ProgramFiles}\Microsoft Visual Studio\Installer\vswhere.exe"
    )

    foreach ($vswhere in $vswhereCandidates) {
        if ($vswhere -and (Test-Path -LiteralPath $vswhere)) {
            $installPaths = @(& $vswhere -latest -prerelease -products * `
                -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
                -property installationPath 2>$null)
            foreach ($installPath in $installPaths) {
                $trimmed = ([string]$installPath).Trim()
                if (-not $trimmed) { continue }
                $candidate = Join-Path $trimmed 'VC\Auxiliary\Build\vcvars64.bat'
                if (Test-Path -LiteralPath $candidate) {
                    return $candidate
                }
            }
        }
    }

    # Dynamic fallback scan under Visual Studio install roots (supports VS 2026 / 18, 2022, 2019, BuildTools, Enterprise, etc.)
    $roots = @("${env:ProgramFiles(x86)}", "${env:ProgramFiles}") | Where-Object { $_ }
    foreach ($root in $roots) {
        $vsBase = Join-Path $root 'Microsoft Visual Studio'
        if (-not (Test-Path -LiteralPath $vsBase)) { continue }
        $verDirs = Get-ChildItem -LiteralPath $vsBase -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending
        foreach ($verDir in $verDirs) {
            $edDirs = Get-ChildItem -LiteralPath $verDir.FullName -Directory -ErrorAction SilentlyContinue
            foreach ($edDir in $edDirs) {
                $candidate = Join-Path $edDir.FullName 'VC\Auxiliary\Build\vcvars64.bat'
                if (Test-Path -LiteralPath $candidate) {
                    return $candidate
                }
            }
        }
    }

    return $null
}

function Import-VcVars64 {
    param([Parameter(Mandatory = $true)][string]$VcVarsPath)

    Write-Host "Importing MSVC x64 environment from: $VcVarsPath"
    $envLines = & cmd.exe /d /s /c "`"$VcVarsPath`" >nul && set"
    if ($LASTEXITCODE -ne 0) {
        throw "vcvars64.bat failed with exit code $LASTEXITCODE"
    }

    foreach ($line in $envLines) {
        $eqIdx = $line.IndexOf('=')
        if ($eqIdx -gt 0) {
            $name = $line.Substring(0, $eqIdx)
            $val  = $line.Substring($eqIdx + 1)
            Set-Item -Path "Env:$name" -Value $val
        }
    }
}

if (-not (Test-Path -LiteralPath $SrcFile)) {
    throw "Source file not found: $SrcFile"
}
if (-not (Test-Path -LiteralPath (Join-Path $ThirdPartyDir 'json.hpp'))) {
    throw "Vendored nlohmann/json header not found: $(Join-Path $ThirdPartyDir 'json.hpp')"
}

$clCmd = Get-Command cl.exe -ErrorAction SilentlyContinue
if (-not $clCmd) {
    $vcvars = Find-VcVars64
    if (-not $vcvars) {
        throw "Could not locate MSVC Build Tools (vcvars64.bat). Install Visual Studio C++ Build Tools (Desktop development with C++)."
    }
    Import-VcVars64 -VcVarsPath $vcvars
    $clCmd = Get-Command cl.exe -ErrorAction Stop
}

if (-not (Test-Path -LiteralPath $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir | Out-Null
}
if (-not (Test-Path -LiteralPath $ObjDir)) {
    New-Item -ItemType Directory -Path $ObjDir | Out-Null
}

# Clean up any previously swapped-aside binaries that are no longer running
Get-ChildItem -Path $BuildDir -Filter 'backporch-overlay.exe.old*' -ErrorAction SilentlyContinue | ForEach-Object {
    try { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction Stop } catch {}
}

# If backporch-overlay.exe is currently running, Windows locks overwrite-in-place but allows rename-aside
if (Test-Path -LiteralPath $OutExe) {
    $isLocked = $false
    try {
        $fs = [System.IO.File]::Open($OutExe, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        $fs.Close()
    } catch {
        $isLocked = $true
    }
    if ($isLocked) {
        $swappedPath = "$OutExe.old.$([DateTime]::UtcNow.ToString('yyyyMMddHHmmss'))"
        Move-Item -LiteralPath $OutExe -Destination $swappedPath -Force
        Write-Host "Notice: running overlay binary moved aside to $(Split-Path -Leaf $swappedPath); toggle/restart overlay to load the new build."
    }
}

Write-Host "Compiler: $($clCmd.Source)"
Write-Host "Version:  $ResolvedVersion"
Write-Host "Building: $OutExe"

$compileArgs = @(
    '/nologo'
    '/std:c++20'
    '/O2'
    '/W4'
    '/EHsc'
    '/MT'
    '/utf-8'
    '/DUNICODE'
    '/D_UNICODE'
    '/DWIN32_LEAN_AND_MEAN'
    '/DNOMINMAX'
    "/DOVERLAY_VERSION=$ResolvedVersion"
    '/external:I'
    $ThirdPartyDir
    '/external:W0'
    "/Fo$ObjDir"
    "/Fe$OutExe"
    $SrcFile
    '/link'
    '/SUBSYSTEM:CONSOLE'
    'user32.lib'
    'd3d11.lib'
    'dxgi.lib'
    'd2d1.lib'
    'dwrite.lib'
    'dcomp.lib'
    'dwmapi.lib'
)

& cl.exe @compileArgs
if ($LASTEXITCODE -ne 0) {
    throw "cl.exe failed with exit code $LASTEXITCODE"
}

$exeInfo = Get-Item -LiteralPath $OutExe
$sizeKb = [Math]::Round($exeInfo.Length / 1024.0, 1)
Write-Host ("Build succeeded: {0} ({1} KB / {2:N0} bytes)" -f $exeInfo.FullName, $sizeKb, $exeInfo.Length)
