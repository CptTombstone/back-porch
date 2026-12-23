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
    [switch]$NoPause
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

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  Setup complete! Run run.bat to start. " -ForegroundColor Green
Write-Host "  App URL: http://localhost:8080        " -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
