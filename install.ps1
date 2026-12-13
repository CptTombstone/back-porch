<#
.SYNOPSIS
    Sets up a local Python virtual environment, installs dependencies,
    and initializes (or migrates) the Latency Lab v2 SQLite database.
#>
[CmdletBinding()]
param(
    [switch]$RecreateVenv,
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
            $candidateArgs = $c.Prefix + @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")
            $verStr = (& $c.Exe @candidateArgs 2>$null | Select-Object -First 1).Trim()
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
Write-Host "        Latency Lab v2 Installer        " -ForegroundColor Green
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
$verifyScript = @"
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
"@
& $venvPy -c $verifyScript
if ($LASTEXITCODE -ne 0) { throw "Package verification failed." }

# 5. Initialize or migrate SQLite database
$dbPath = Join-Path $PSScriptRoot "latency_lab.db"
$schemaPath = Join-Path $PSScriptRoot "schema.sql"
$migrateScript = Join-Path $PSScriptRoot "migrate_v1_to_v2.py"

Write-Step "Checking SQLite database state"
$dbState = (& $venvPy -c @"
import sqlite3, pathlib
p = pathlib.Path(r'$dbPath')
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
"@).Trim()

switch ($dbState) {
    "V1" {
        Write-Host "Detected a Latency Lab v1 database at latency_lab.db." -ForegroundColor Yellow
        if (Test-Path $migrateScript) {
            $ans = Read-Host "Upgrade to v2 now? (A timestamped v1 backup is saved automatically) [Y/n]"
            if ($ans -eq "" -or $ans -match '^[Yy]') {
                & $venvPy $migrateScript --schema $schemaPath --swap
                if ($LASTEXITCODE -ne 0) { throw "v1 -> v2 migration failed." }
            } else {
                Write-Host "Skipped migration. Run '.\.venv\Scripts\python.exe migrate_v1_to_v2.py --schema schema.sql --swap' before launching." -ForegroundColor Yellow
            }
        } else {
            Write-Host "WARNING: migrate_v1_to_v2.py not found; please upgrade latency_lab.db to v2 before launching." -ForegroundColor Yellow
        }
    }
    "V2" {
        Write-Host "Existing v2 database verified (latency_lab.db)." -ForegroundColor Green
    }
    default {
        Write-Host "Initializing fresh v2 database via db.py..." -ForegroundColor Cyan
        & $venvPy (Join-Path $PSScriptRoot "db.py")
        if ($LASTEXITCODE -ne 0) { throw "Database initialization failed." }
    }
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  Setup complete! Run run.bat to start. " -ForegroundColor Green
Write-Host "  App URL: http://localhost:8080        " -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
