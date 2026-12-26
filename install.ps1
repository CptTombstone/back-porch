<#
.SYNOPSIS
    Sets up a local Python virtual environment, installs dependencies,
    optionally fetches the latest public release dataset from GitHub,
    and initializes (or migrates) the Back Porch v3.0 SQLite database.
#>
[CmdletBinding()]
param(
    [switch]$RecreateVenv,
    [switch]$FetchLatestDb,
    [switch]$Force,
    [switch]$NoPause,
    [switch]$BuildOverlay,
    [switch]$SkipOverlay,
    [switch]$SkipBridge,
    [switch]$SkipShortcut
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Write-Step([string]$Msg) {
    Write-Host ""
    Write-Host "==> $Msg" -ForegroundColor Cyan
}

function Find-Python311Plus {
    $candidates = @(
        @{ Exe = "py";      Prefix = @("-3") },
        @{ Exe = "python";  Prefix = @() },
        @{ Exe = "python3"; Prefix = @() }
    )
    foreach ($c in $candidates) {
        $cmd = Get-Command $c.Exe -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        try {
            $candidateArgs = $c.Prefix + @("-")
            $verCode = "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
            $verStr = ($verCode | & $c.Exe @candidateArgs 2>$null | Select-Object -First 1).Trim()
            if ($verStr -match '^(\d+)\.(\d+)\.(\d+)$') {
                $maj = [int]$Matches[1]
                $min = [int]$Matches[2]
                if ($maj -gt 3 -or ($maj -eq 3 -and $min -ge 11)) {
                    return @{ Exe = $c.Exe; Prefix = $c.Prefix; Version = $verStr }
                }
            }
        } catch {
            continue
        }
    }
    return $null
}

Write-Host "========================================" -ForegroundColor Green
Write-Host "       Back Porch v3.0 Installer        " -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

# 1. Verify Python 3.11+ (required by watchdog 7.1.1+ and modern scientific wheels)
Write-Step "Checking Python installation (3.11+ required)"
$py = Find-Python311Plus
if (-not $py) {
    Write-Host "ERROR: Python 3.11 or newer was not found on PATH." -ForegroundColor Red
    Write-Host "Install Python 3.11+ from https://www.python.org/downloads/ (check 'Add python.exe to PATH')" -ForegroundColor Yellow
    Write-Host "or run:  winget install Python.Python.3.13" -ForegroundColor Yellow
    exit 1
}
Write-Host "Found Python $($py.Version) via '$($py.Exe)'" -ForegroundColor Green

# 2. Create or reuse .venv
$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPy  = Join-Path $venvDir "Scripts\python.exe"

if ($RecreateVenv -and (Test-Path $venvDir)) {
    Write-Step "Removing existing .venv (-RecreateVenv)"
    Remove-Item -LiteralPath $venvDir -Recurse -Force
}

if (-not (Test-Path $venvPy)) {
    Write-Step "Creating virtual environment in .venv"
    $venvArgs = $py.Prefix + @("-m", "venv", $venvDir)
    & $py.Exe @venvArgs
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPy)) {
        throw "Failed to create virtual environment in $venvDir"
    }
} else {
    Write-Step "Using existing virtual environment in .venv"
}

# 3. Upgrade pip and install requirements.txt
$reqFile = Join-Path $PSScriptRoot "requirements.txt"
if (-not (Test-Path $reqFile)) {
    throw "requirements.txt not found in $PSScriptRoot"
}

Write-Step "Upgrading pip and installing dependencies from requirements.txt"
& $venvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

& $venvPy -m pip install -r $reqFile
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }

# 4. Verify core + optional packages
Write-Step "Verifying installed packages"
$verifyScript = @'
import importlib, importlib.metadata as md
pkgs = [
    ("nicegui", "nicegui"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("serial", "pyserial"),
    ("watchdog", "watchdog"),
]
for mod, dist in pkgs:
    importlib.import_module(mod)
    print(f"  [OK] {dist:<12} {md.version(dist)}")
try:
    importlib.import_module("webview")
    print(f"  [OK] {'pywebview':<12} {md.version('pywebview')}")
except Exception as exc:
    print(f"  [WARN] pywebview unavailable ({exc}); browser mode will be used as fallback.")
'@
$verifyScript | & $venvPy -
if ($LASTEXITCODE -ne 0) { throw "Package verification failed." }

function Invoke-FetchLatestReleaseDb {
    param(
        [Parameter(Mandatory = $true)][string]$TargetDbPath,
        [Parameter(Mandatory = $true)][string]$VenvPython,
        [switch]$ForceOverwrite,
        [switch]$NonInteractive
    )

    $apiUrl = "https://api.github.com/repos/CptTombstone/back-porch/releases/latest"
    Write-Step "Fetching latest Back Porch release dataset from GitHub"
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    } catch {}

    $headers = @{
        "User-Agent" = "BackPorch-Installer"
        "Accept"     = "application/vnd.github+json"
    }
    $release = Invoke-RestMethod -Uri $apiUrl -Headers $headers -Method Get
    $releaseTag = if ($release.tag_name) { [string]$release.tag_name } else { "latest" }
    $assets = @($release.assets)
    if ($assets.Count -eq 0) {
        throw "GitHub release '$releaseTag' contains no downloadable assets."
    }

    $asset = $assets | Where-Object { $_.name -like "*dataset*.zip" } | Select-Object -First 1
    if (-not $asset) {
        $asset = $assets | Where-Object { $_.name -like "*.zip" } | Select-Object -First 1
    }
    if (-not $asset) {
        $asset = $assets | Where-Object { $_.name -like "*.db" } | Select-Object -First 1
    }
    if (-not $asset -or -not $asset.browser_download_url) {
        throw "No *dataset*.zip, *.zip, or *.db asset found in GitHub release '$releaseTag'."
    }

    $dbFileName = Split-Path -Leaf $TargetDbPath
    if (Test-Path -LiteralPath $TargetDbPath) {
        if (-not $ForceOverwrite) {
            if ($NonInteractive) {
                Write-Host "Skipping release DB download: '$TargetDbPath' already exists (pass -Force to overwrite)." -ForegroundColor Yellow
                return $false
            }
            $confirm = Read-Host "Local $dbFileName already exists. Overwrite with release '$releaseTag'? (Existing DB will be backed up to $dbFileName.bak) [y/N]"
            if ($confirm -notmatch '^[Yy]') {
                Write-Host "Keeping existing $dbFileName." -ForegroundColor Yellow
                return $false
            }
        }
    }

    $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("back_porch_release_dl_" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
    try {
        $tmpAsset = Join-Path $tmpDir $asset.name
        Write-Host "Downloading $($asset.name) ($releaseTag)..." -ForegroundColor Cyan
        $curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
        if ($curlCmd) {
            & curl.exe -fsSL $asset.browser_download_url -o $tmpAsset
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $tmpAsset)) {
                throw "curl.exe failed to download $($asset.browser_download_url) (exit code $LASTEXITCODE)."
            }
        } else {
            Invoke-WebRequest -Uri $asset.browser_download_url -Headers $headers -OutFile $tmpAsset -UseBasicParsing
        }

        $extractedDb = $null
        if ($asset.name -like "*.zip") {
            $extractDir = Join-Path $tmpDir "extracted"
            Expand-Archive -LiteralPath $tmpAsset -DestinationPath $extractDir -Force
            $dbCandidates = @(Get-ChildItem -LiteralPath $extractDir -Recurse -File -Filter "*.db")
            $extractedDb = $dbCandidates | Where-Object { $_.Name -ieq "back_porch.db" } | Select-Object -First 1
            if (-not $extractedDb) {
                $extractedDb = $dbCandidates | Where-Object { $_.Name -ieq "latency_lab.db" } | Select-Object -First 1
            }
            if (-not $extractedDb) {
                $extractedDb = $dbCandidates | Select-Object -First 1
            }
            if (-not $extractedDb) {
                throw "Archive '$($asset.name)' did not contain any .db file."
            }
        } else {
            $extractedDb = Get-Item -LiteralPath $tmpAsset
        }

        if (Test-Path -LiteralPath $TargetDbPath) {
            $bakPath = "$TargetDbPath.bak"
            Copy-Item -LiteralPath $TargetDbPath -Destination $bakPath -Force
            Write-Host "Backed up existing database to $bakPath" -ForegroundColor Yellow
        }
        foreach ($sidecar in @("$TargetDbPath-wal", "$TargetDbPath-shm")) {
            if (Test-Path -LiteralPath $sidecar) {
                Remove-Item -LiteralPath $sidecar -Force
            }
        }

        $stageTarget = "$TargetDbPath.incoming"
        Copy-Item -LiteralPath $extractedDb.FullName -Destination $stageTarget -Force
        Move-Item -LiteralPath $stageTarget -Destination $TargetDbPath -Force
        Write-Host "Installed $($extractedDb.Name) from release '$releaseTag' -> $TargetDbPath" -ForegroundColor Green

        $migCode = @'
import db
res = db.init_db()
if res.get('migrated'):
    print(f"[OK] Release DB migrated: {res['presets_created']} preset(s) created, {res['apps_deduplicated']} duplicate app(s) merged, {res['cases_updated']} case(s) updated.")
else:
    print("[OK] Release DB schema verified and up to date.")
'@
        $migCode | & $VenvPython -
        if ($LASTEXITCODE -ne 0) {
            throw "Automatic schema migration failed for downloaded release database."
        }
        return $true
    } finally {
        if (Test-Path -LiteralPath $tmpDir) {
            Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

# 5. Optional: Fetch latest GitHub release dataset, then initialize or migrate SQLite database
$dbPath = ("import db; print(db.resolve_db_path())" | & $venvPy - | Select-Object -First 1).Trim()
if (-not $dbPath) {
    $dbPath = Join-Path $PSScriptRoot "back_porch.db"
}
$dbName = Split-Path -Leaf $dbPath
$schemaPath = Join-Path $PSScriptRoot "schema.sql"
$migrateScript = Join-Path $PSScriptRoot "migrate_v1_to_v2.py"

$fetchedReleaseDb = $false
$shouldFetchDb = [bool]$FetchLatestDb
if (-not $shouldFetchDb -and -not $NoPause -and -not (Test-Path -LiteralPath $dbPath)) {
    Write-Step "Optional public dataset download"
    $dlAns = Read-Host "Download the latest Back Porch release dataset from GitHub? [y/N]"
    if ($dlAns -match '^[Yy]') {
        $shouldFetchDb = $true
    }
}

if ($shouldFetchDb) {
    $fetchedReleaseDb = Invoke-FetchLatestReleaseDb -TargetDbPath $dbPath -VenvPython $venvPy -ForceOverwrite:$Force -NonInteractive:$NoPause
}

if (-not $fetchedReleaseDb) {
    Write-Step "Checking SQLite database state ($dbName)"
    $dbStateScript = @'
import sqlite3, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.exists():
    print('MISSING')
else:
    c = sqlite3.connect(p)
    tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    c.close()
    if 'hub_capture' in tables:
        print('V2')
    elif 'latency_measurement' in tables:
        print('V1')
    else:
        print('EMPTY')
'@
    $dbState = ($dbStateScript | & $venvPy - $dbPath | Select-Object -First 1).Trim()

    switch ($dbState) {
        "V1" {
            Write-Host "Detected a legacy Latency Lab v1 database at $dbName." -ForegroundColor Yellow
            if (Test-Path $migrateScript) {
                $ans = Read-Host "Upgrade to the current schema now? (A timestamped v1 backup is saved automatically) [Y/n]"
                if ($ans -eq "" -or $ans -match '^[Yy]') {
                    & $venvPy $migrateScript --schema $schemaPath --swap
                    if ($LASTEXITCODE -ne 0) { throw "v1 -> current schema migration failed." }
                } else {
                    Write-Host "Skipped migration. Run '.\.venv\Scripts\python.exe migrate_v1_to_v2.py --schema schema.sql --swap' before launching." -ForegroundColor Yellow
                }
            } else {
                Write-Host "WARNING: migrate_v1_to_v2.py not found; please upgrade $dbName before launching." -ForegroundColor Yellow
            }
        }
        "V2" {
            Write-Host "Verifying & migrating existing database ($dbName)..." -ForegroundColor Cyan
            $verifyDbScript = @'
import db
p = db.resolve_db_path()
res = db.init_db(p)
if res.get('migrated'):
    print(f"[OK] Migrated database ({res['presets_created']} presets, {res['apps_deduplicated']} merged apps).")
else:
    print(f"[OK] Existing database verified ({p.name}).")
'@
            $verifyDbScript | & $venvPy -
            if ($LASTEXITCODE -ne 0) { throw "Database verification/migration failed." }
        }
        default {
            Write-Host "Initializing fresh Back Porch database ($dbName) via db.py..." -ForegroundColor Cyan
            & $venvPy (Join-Path $PSScriptRoot "db.py")
            if ($LASTEXITCODE -ne 0) { throw "Database initialization failed." }
        }
    }
}

# 5b. Sync version-controlled reference catalog (catalog/) into SQLite
Write-Step "Syncing reference catalog (catalog/)"
try {
    & $venvPy -m catalog_sync sync
    if ($LASTEXITCODE -ne 0) {
        Write-Host "WARNING: Reference catalog sync exited with code $LASTEXITCODE; continuing setup." -ForegroundColor Yellow
    }
} catch {
    Write-Host "WARNING: Reference catalog sync failed: $_" -ForegroundColor Yellow
}

function Test-MsvcBuildToolsAvailable {
    if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
        return $true
    }
    foreach ($vswhere in @(
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe",
        "${env:ProgramFiles}\Microsoft Visual Studio\Installer\vswhere.exe"
    )) {
        if ($vswhere -and (Test-Path -LiteralPath $vswhere)) {
            $found = @(& $vswhere -latest -prerelease -products * `
                -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
                -property installationPath 2>$null)
            foreach ($p in $found) {
                $t = ([string]$p).Trim()
                if ($t -and (Test-Path -LiteralPath (Join-Path $t 'VC\Auxiliary\Build\vcvars64.bat'))) {
                    return $true
                }
            }
        }
    }
    foreach ($root in @("${env:ProgramFiles(x86)}", "${env:ProgramFiles}") | Where-Object { $_ }) {
        $vsBase = Join-Path $root 'Microsoft Visual Studio'
        if (-not (Test-Path -LiteralPath $vsBase)) { continue }
        foreach ($verDir in (Get-ChildItem -LiteralPath $vsBase -Directory -ErrorAction SilentlyContinue)) {
            foreach ($edDir in (Get-ChildItem -LiteralPath $verDir.FullName -Directory -ErrorAction SilentlyContinue)) {
                if (Test-Path -LiteralPath (Join-Path $edDir.FullName 'VC\Auxiliary\Build\vcvars64.bat')) {
                    return $true
                }
            }
        }
    }
    return $false
}

function Invoke-InstallNativeOverlay {
    param(
        [switch]$ForceLocalBuild,
        [switch]$Skip
    )

    if ($Skip) {
        Write-Step "Skipping Native DirectComposition Overlay (-SkipOverlay)"
        return
    }

    $manifestPath = Join-Path $PSScriptRoot "native\overlay\release.json"
    $buildScript  = Join-Path $PSScriptRoot "native\overlay\build.ps1"
    $buildDir     = Join-Path $PSScriptRoot "native\overlay\build"
    $targetExe    = Join-Path $buildDir "backporch-overlay.exe"

    if (-not (Test-Path -LiteralPath $manifestPath)) {
        Write-Host "WARNING: Native overlay manifest not found ($manifestPath); Back Porch will run normally without it." -ForegroundColor Yellow
        return
    }

    try {
        $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    } catch {
        Write-Host "WARNING: Failed reading native overlay manifest: $_ - Back Porch will run normally without it." -ForegroundColor Yellow
        return
    }

    $repo          = ([string]$manifest.repo).Trim()
    $tag           = ([string]$manifest.tag).Trim()
    $assetName     = ([string]$manifest.asset).Trim()
    $checksumAsset = ([string]$manifest.checksum_asset).Trim()
    if (-not $repo -or -not $tag -or -not $assetName -or -not $checksumAsset) {
        Write-Host "WARNING: Incomplete native overlay manifest; Back Porch will run normally without it." -ForegroundColor Yellow
        return
    }

    if ($ForceLocalBuild) {
        Write-Step "Building Native DirectComposition Overlay locally (-BuildOverlay, $tag)"
        try {
            & $buildScript -Version $tag
        } catch {
            Write-Host "WARNING: Local overlay build failed: $_" -ForegroundColor Yellow
            Write-Host "Native overlay unavailable; Back Porch will run normally without it." -ForegroundColor Yellow
        }
        return
    }

    Write-Step "Checking Native DirectComposition Overlay ($tag)"
    if (Test-Path -LiteralPath $targetExe) {
        try {
            $psi = New-Object System.Diagnostics.ProcessStartInfo
            $psi.FileName = $targetExe
            $psi.Arguments = "--version"
            $psi.UseShellExecute = $false
            $psi.RedirectStandardOutput = $true
            $psi.RedirectStandardError = $true
            $psi.CreateNoWindow = $true
            $proc = [System.Diagnostics.Process]::Start($psi)
            $outTask = $proc.StandardOutput.ReadToEndAsync()
            $errTask = $proc.StandardError.ReadToEndAsync()
            if ($proc.WaitForExit(10000)) {
                $installedVer = $outTask.GetAwaiter().GetResult().Trim()
                $null = $errTask.GetAwaiter().GetResult()
                if ($proc.ExitCode -eq 0 -and $installedVer -eq $tag) {
                    Write-Host "Native overlay already up to date ($tag)" -ForegroundColor Green
                    return
                }
            } else {
                try { $proc.Kill() } catch {}
            }
        } catch {}
    }

    $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("back_porch_overlay_dl_" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
    $downloaded = $false

    try {
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        } catch {}

        $tmpExe = Join-Path $tmpDir $assetName
        $tmpSha = Join-Path $tmpDir $checksumAsset
        $baseUrl = "https://github.com/$repo/releases/download/$tag"
        $headers = @{ "User-Agent" = "BackPorch-Installer" }
        $token = if ($env:GITHUB_TOKEN) { $env:GITHUB_TOKEN } elseif ($env:GH_TOKEN) { $env:GH_TOKEN } else { "" }
        if ($token) {
            $headers["Authorization"] = "Bearer $token"
        }

        try {
            Write-Host "Downloading $assetName ($tag) from GitHub Releases..." -ForegroundColor Cyan
            Invoke-WebRequest -Uri "$baseUrl/$assetName" -Headers $headers -OutFile $tmpExe -UseBasicParsing
            Invoke-WebRequest -Uri "$baseUrl/$checksumAsset" -Headers $headers -OutFile $tmpSha -UseBasicParsing
            $downloaded = (Test-Path -LiteralPath $tmpExe) -and (Test-Path -LiteralPath $tmpSha)
        } catch {
            $ghCmd = Get-Command gh -ErrorAction SilentlyContinue
            if ($ghCmd) {
                Write-Host "Direct download unavailable ($($_.Exception.Message)); trying GitHub CLI (gh)..." -ForegroundColor Yellow
                & $ghCmd.Source release download $tag --repo $repo --pattern $assetName --pattern $checksumAsset --dir $tmpDir --clobber 2>$null
                if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $tmpExe) -and (Test-Path -LiteralPath $tmpSha)) {
                    $downloaded = $true
                }
            }
        }

        if ($downloaded) {
            $shaRaw = (Get-Content -LiteralPath $tmpSha -Raw -Encoding UTF8).Trim()
            if ($shaRaw -notmatch '^([0-9a-fA-F]{64})\b') {
                throw "Checksum file '$checksumAsset' does not contain a valid SHA-256 hash."
            }
            $expectedHash = $Matches[1].ToLowerInvariant()
            $actualHash = (Get-FileHash -LiteralPath $tmpExe -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualHash -ne $expectedHash) {
                throw "SHA-256 mismatch for $assetName (expected $expectedHash, got $actualHash). Aborting placement."
            }

            if (-not (Test-Path -LiteralPath $buildDir)) {
                New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
            }
            if (Test-Path -LiteralPath $targetExe) {
                try {
                    $fs = [System.IO.File]::Open($targetExe, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
                    $fs.Close()
                } catch {
                    $swapped = "$targetExe.old.$([DateTime]::UtcNow.ToString('yyyyMMddHHmmss'))"
                    Move-Item -LiteralPath $targetExe -Destination $swapped -Force
                }
            }
            Move-Item -LiteralPath $tmpExe -Destination $targetExe -Force
            Write-Host "Installed native overlay $tag (SHA-256 verified) -> $targetExe" -ForegroundColor Green
            return
        }
    } catch {
        Write-Host "WARNING: Native overlay download/verification failed: $_" -ForegroundColor Yellow
    } finally {
        if (Test-Path -LiteralPath $tmpDir) {
            Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    # Fail-soft fallback: build locally only if MSVC Build Tools are present
    if ((Test-Path -LiteralPath $buildScript) -and (Test-MsvcBuildToolsAvailable)) {
        Write-Host "Release download unavailable; MSVC detected - building native overlay locally..." -ForegroundColor Cyan
        try {
            & $buildScript -Version $tag
            return
        } catch {
            Write-Host "WARNING: Local fallback overlay build failed: $_" -ForegroundColor Yellow
        }
    }

    Write-Host "WARNING: Native overlay unavailable; Back Porch will run normally without it." -ForegroundColor Yellow
}

function Test-BridgeVersionMatch {
    param(
        [string]$RawOutput,
        [string]$ExpectedTag
    )

    if (-not $RawOutput -or -not $ExpectedTag) {
        return $false
    }
    $firstLine = ($RawOutput -split "`r?`n" | Where-Object { $_.Trim() -ne "" } | Select-Object -First 1)
    if (-not $firstLine) {
        return $false
    }
    $ver = $firstLine.Trim()
    if ($ver -eq $ExpectedTag) {
        return $true
    }
    $normExpected = $ExpectedTag.TrimStart('v', 'V')
    if ($ver -match '(?:^|\s)v?([0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?)$') {
        return ($Matches[1] -eq $normExpected)
    }
    return $false
}

function Invoke-InstallPresentMonBridge {
    param(
        [switch]$Skip
    )

    if ($Skip) {
        Write-Step "Skipping PresentMon Bridge (-SkipBridge)"
        return
    }

    $targetDir    = Join-Path $PSScriptRoot "native\presentmon-bridge"
    $manifestPath = Join-Path $targetDir "release.json"

    if (-not (Test-Path -LiteralPath $manifestPath)) {
        Write-Host "WARNING: PresentMon Bridge manifest not found ($manifestPath); Back Porch will run normally without it." -ForegroundColor Yellow
        return
    }

    try {
        $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    } catch {
        Write-Host "WARNING: Failed reading PresentMon Bridge manifest: $_ - Back Porch will run normally without it." -ForegroundColor Yellow
        return
    }

    $repo          = ([string]$manifest.repo).Trim()
    $tag           = ([string]$manifest.tag).Trim()
    $assetName     = ([string]$manifest.asset).Trim()
    $checksumAsset = ([string]$manifest.checksum_asset).Trim()
    $exeName       = if ($manifest.exe_name) { ([string]$manifest.exe_name).Trim() } else { "presentmon-bridge.exe" }
    $requiredFiles = @()
    if ($manifest.required_files) {
        foreach ($rf in @($manifest.required_files)) {
            $t = ([string]$rf).Trim()
            if ($t) { $requiredFiles += $t }
        }
    }
    if ($requiredFiles.Count -eq 0) {
        $requiredFiles = @($exeName, "PresentMonAPI2Loader.dll")
    }
    if (-not $repo -or -not $tag -or -not $assetName -or -not $checksumAsset) {
        Write-Host "WARNING: Incomplete PresentMon Bridge manifest; Back Porch will run normally without it." -ForegroundColor Yellow
        return
    }

    $targetExe = Join-Path $targetDir $exeName

    Write-Step "Checking PresentMon Bridge ($tag)"
    $allRequiredPresent = $true
    foreach ($rf in $requiredFiles) {
        if (-not (Test-Path -LiteralPath (Join-Path $targetDir $rf))) {
            $allRequiredPresent = $false
            break
        }
    }

    if ($allRequiredPresent -and (Test-Path -LiteralPath $targetExe)) {
        try {
            $psi = New-Object System.Diagnostics.ProcessStartInfo
            $psi.FileName = $targetExe
            $psi.Arguments = "--version"
            $psi.UseShellExecute = $false
            $psi.RedirectStandardOutput = $true
            $psi.RedirectStandardError = $true
            $psi.CreateNoWindow = $true
            $proc = [System.Diagnostics.Process]::Start($psi)
            $outTask = $proc.StandardOutput.ReadToEndAsync()
            $errTask = $proc.StandardError.ReadToEndAsync()
            if ($proc.WaitForExit(10000)) {
                $installedOut = $outTask.GetAwaiter().GetResult()
                $null = $errTask.GetAwaiter().GetResult()
                if ($proc.ExitCode -eq 0 -and (Test-BridgeVersionMatch -RawOutput $installedOut -ExpectedTag $tag)) {
                    Write-Host "[OK] PresentMon Bridge already up to date ($tag)" -ForegroundColor Green
                    return
                }
            } else {
                try { $proc.Kill() } catch {}
            }
        } catch {}
    }

    $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("back_porch_bridge_dl_" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
    $downloaded = $false

    try {
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        } catch {}

        $tmpZip  = Join-Path $tmpDir $assetName
        $tmpSha  = Join-Path $tmpDir $checksumAsset
        $baseUrl = "https://github.com/$repo/releases/download/$tag"
        $headers = @{ "User-Agent" = "BackPorch-Installer" }
        $token = if ($env:GITHUB_TOKEN) { $env:GITHUB_TOKEN } elseif ($env:GH_TOKEN) { $env:GH_TOKEN } else { "" }
        if ($token) {
            $headers["Authorization"] = "Bearer $token"
        }

        try {
            Write-Host "Downloading $assetName ($tag) from GitHub Releases..." -ForegroundColor Cyan
            Invoke-WebRequest -Uri "$baseUrl/$assetName" -Headers $headers -OutFile $tmpZip -UseBasicParsing
            Invoke-WebRequest -Uri "$baseUrl/$checksumAsset" -Headers $headers -OutFile $tmpSha -UseBasicParsing
            $downloaded = (Test-Path -LiteralPath $tmpZip) -and (Test-Path -LiteralPath $tmpSha)
        } catch {
            $ghCmd = Get-Command gh -ErrorAction SilentlyContinue
            if ($ghCmd) {
                Write-Host "Direct download unavailable ($($_.Exception.Message)); trying GitHub CLI (gh)..." -ForegroundColor Yellow
                & $ghCmd.Source release download $tag --repo $repo --pattern $assetName --pattern $checksumAsset --dir $tmpDir --clobber 2>$null
                if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $tmpZip) -and (Test-Path -LiteralPath $tmpSha)) {
                    $downloaded = $true
                }
            }
        }

        if ($downloaded) {
            $shaRaw = (Get-Content -LiteralPath $tmpSha -Raw -Encoding UTF8).Trim()
            if ($shaRaw -notmatch '^([0-9a-fA-F]{64})\b') {
                throw "Checksum file '$checksumAsset' does not contain a valid SHA-256 hash."
            }
            $expectedHash = $Matches[1].ToLowerInvariant()
            $actualHash = (Get-FileHash -LiteralPath $tmpZip -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualHash -ne $expectedHash) {
                throw "SHA-256 mismatch for $assetName (expected $expectedHash, got $actualHash). Aborting placement."
            }

            $extractDir = Join-Path $tmpDir "extracted"
            Expand-Archive -LiteralPath $tmpZip -DestinationPath $extractDir -Force

            $extractedFiles = @(Get-ChildItem -LiteralPath $extractDir -Recurse -File)
            $stagedFiles = @()
            foreach ($rf in $requiredFiles) {
                $match = $extractedFiles | Where-Object { $_.Name -ieq $rf } | Select-Object -First 1
                if (-not $match) {
                    throw "Archive '$assetName' is missing required file '$rf'. Aborting placement."
                }
                $stagedFiles += @{ Name = $rf; Source = $match.FullName }
            }
            foreach ($optName in @("THIRD_PARTY_NOTICES.txt")) {
                $optMatch = $extractedFiles | Where-Object { $_.Name -ieq $optName } | Select-Object -First 1
                if ($optMatch) {
                    $stagedFiles += @{ Name = $optName; Source = $optMatch.FullName }
                }
            }

            if (-not (Test-Path -LiteralPath $targetDir)) {
                New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
            }

            foreach ($item in $stagedFiles) {
                $destPath = Join-Path $targetDir $item.Name
                if (Test-Path -LiteralPath $destPath) {
                    try {
                        $fs = [System.IO.File]::Open($destPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
                        $fs.Close()
                    } catch {
                        $swapped = "$destPath.old.$([DateTime]::UtcNow.ToString('yyyyMMddHHmmss'))"
                        Move-Item -LiteralPath $destPath -Destination $swapped -Force
                    }
                }
                Move-Item -LiteralPath $item.Source -Destination $destPath -Force
            }

            Write-Host "[OK] Installed PresentMon Bridge $tag (SHA-256 verified) -> $targetDir" -ForegroundColor Green
            return
        }
    } catch {
        Write-Host "WARNING: PresentMon Bridge download/verification failed: $_" -ForegroundColor Yellow
    } finally {
        if (Test-Path -LiteralPath $tmpDir) {
            Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    Write-Host "WARNING: PresentMon Bridge unavailable; Back Porch will run normally without it." -ForegroundColor Yellow
}

function Invoke-CreateDesktopShortcut {
    param(
        [Parameter(Mandatory = $true)][string]$VenvDir,
        [switch]$Skip
    )

    if ($Skip) {
        Write-Step "Skipping Back Porch.lnk shortcut creation (-SkipShortcut)"
        return
    }

    Write-Step "Creating Back Porch.lnk launcher shortcut"
    $pythonwExe = Join-Path $VenvDir "Scripts\pythonw.exe"
    if (-not (Test-Path -LiteralPath $pythonwExe)) {
        Write-Host "WARNING: pythonw.exe not found at '$pythonwExe'; skipping Back Porch.lnk creation." -ForegroundColor Yellow
        return
    }

    $shortcutPath = Join-Path $PSScriptRoot "Back Porch.lnk"
    $mainScript   = Join-Path $PSScriptRoot "main.py"
    $icoPath      = Join-Path $PSScriptRoot "static\favicon.ico"

    try {
        $shell = New-Object -ComObject WScript.Shell
        $shortcut = $shell.CreateShortcut($shortcutPath)
        $shortcut.TargetPath = $pythonwExe
        $shortcut.Arguments = "`"$mainScript`""
        $shortcut.WorkingDirectory = $PSScriptRoot
        $shortcut.Description = "Back Porch v3.0"
        if (Test-Path -LiteralPath $icoPath) {
            $shortcut.IconLocation = "$icoPath,0"
        }
        $shortcut.Save()
        Write-Host "[OK] Created shortcut -> $shortcutPath" -ForegroundColor Green
    } catch {
        Write-Host "WARNING: Could not create Back Porch.lnk shortcut: $_" -ForegroundColor Yellow
    }
}

# 6. Install or verify pre-built Native DirectComposition Overlay
Invoke-InstallNativeOverlay -ForceLocalBuild:$BuildOverlay -Skip:$SkipOverlay

# 7. Install or verify pre-built PresentMon Bridge
Invoke-InstallPresentMonBridge -Skip:$SkipBridge

# 8. Create windowless desktop launcher shortcut (Back Porch.lnk)
Invoke-CreateDesktopShortcut -VenvDir $venvDir -Skip:$SkipShortcut

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  Setup complete!                       " -ForegroundColor Green
Write-Host "  Launch via Back Porch.lnk or run.bat  " -ForegroundColor Green
Write-Host "  Console logs: run.bat --console       " -ForegroundColor Green
Write-Host "  Browser mode: run.bat --browser       " -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
