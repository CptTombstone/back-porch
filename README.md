# Back Porch (v3.0)

*Formerly **Latency Lab*** — a local desktop-style PC game benchmarking workbench for organizing, capturing, analyzing, and comparing **Framerate**, **Frametime**, **Efficiency**, and **HW/SW Latency** across **PresentMon Bridge**, **OSLTT 2.0**, **PresentMon**, and **CapFrameX**.

Repository: <https://github.com/CptTombstone/back-porch>

## Features

### 5-Tab Desktop Shell & Theme System

* **CapFrameX-Inspired Dark & Light Modes**: Flat, high-density desktop layout (`Comfortable` and `Compact` densities) with five dedicated tabs (`1. Projects`, `2. Workbench`, `3. Compare`, `4. Chart Studio`, `5. Library & DB`), active project switcher, instant Dark/Light toggle, persistent bottom status bar (`PM Bridge` / `Watchers`, optional `OSLTT`, `Armed` target, `SQLite WAL` sample count), and a global slide-out **Live Capture** right drawer accessible from any tab.
* **Projects Portfolio, 3-Step Wizard & Release Publishing (`1. Projects`)**: Launch new studies through a guided **3-Step Project Wizard** (Study Metadata & Domain -> Scope & App Compatibility -> **Plan Experiment Matrix**), track run completion with progress bars and Data Health / CI convergence badges, mark projects for publication (`is_published`), and export sanitized public release archives (**Publish Release ZIP** via `publish_release.py`).
* **Interactive Cross-Case & Cross-Run Compare (`3. Compare`)**: Pin test cases or individual runs from any project into a persistent compare tray to inspect side-by-side **Bars**, **Scaling / L-Shape Curves**, **Variances**, **Distributions**, and **OSLTT Waveforms**, with high-DPI PNG export.
* **Hardware, Apps & Tech Library (`5. Library & DB`)**: Dedicated inline manager for normalized **Applications**, **Application Versions**, **Scenes / Test Routes**, **Tracked Settings**, **Settings Presets**, and **App Tech Compatibility**, alongside Displays, System Profiles, Operating Systems, Peripherals, and composable **Pipeline Tech Configs**.

### Multi-Domain Benchmarking & Statistical Precision

* **Unified Metric Registry (`analysis/metrics.py`)**: First-class support for **Framerate** (`Avg FPS`, `1% Low FPS`, `0.1% Low FPS`), **Frametime** (`Avg`, `P99`, `P99.9`, `|Animation Error|`), **Efficiency** (`GPU Power W`, `mJ/frame`), and **Latency** (strictly separating **OSLTT Hardware E2E** from **PresentMon / CapFrameX Software PC Latency**).
* **Mathematically Sound Estimators**: Computes Average FPS via harmonic mean (`1000 / mean(frametime_ms)`), derives `1%` / `0.1%` Low FPS from `P99` / `P99.9` frametimes, and computes Energy per Frame (`avg_gpu_power_w * avg_frametime_ms` in `mJ/frame`).
* **Relative & Tiered CI Precision Targets**: Tracks run-to-run 95% CI Margin of Error in the active metric's native unit (supporting relative `%` targets such as `±2.5%` and tiered/absolute thresholds) alongside Kruskal-Wallis omnibus tests, Holm-Bonferroni pairwise Mann-Whitney U tests, two-tier IQR + `3σ` MAD outlier detection, and deterministic waveform pattern classification (`analysis/patterns.py`).

### Experimental Design & Data Vault Architecture

* **Normalized Application Model**: Separates stable **Application** identity (`title`, `executable_name`) from **Versions** (`application_version`), reusable **Scenes / Routes** (`application_scene`), optional per-game **Tracked Settings** (`application_setting_def`), named baseline **Presets** (`application_presets`), and **App Tech Compatibility** — while dynamic test variables (`resolution`, `refresh_rate`, `vsync`, `fps_cap`, `gpu_driver_version`, pipeline stages, and sparse `setting_overrides_json`) live strictly on `test_case`.
* **Modular Composable Pipeline Stages**: Stack ordered pipeline technologies across **Reconstruction / Upscaling** (`DLSS-SR`, `DLSS-RR`, `FSR`, `XeSS`, `TSR`, `Native`), **Frame Generation** (`DLSS-FG`, `DLSS-MFG`, `FSR-FG`, `AFMF`, `XeFG`, `Smooth Motion`, `LSFG`), and **Latency Reduction / Reprojection** (`Reflex`, `Reflex 2 Frame Warp`, `Anti-Lag 2`) with model versions, preset letters (`A`–`M`), and architecture/quantization variants (`CNN`, `TRN`, `TRNv2`, `INT8`, etc.).
* **Data Vault SQLite (`back_porch.db`)**: Built on a normalized Hub-and-Satellite SQLite WAL schema (`hub_capture` + `lnk_run_capture` + grain-adjusted satellites) enabling zero-copy capture sharing across projects and automatic orphan cleanup. High-frequency per-frame PresentMon & CapFrameX time-series are packed into 1-row-per-capture columnar `zlib` BLOBs (`sat_pm_frame_series`, `sat_cfx_frame_series`, `sat_frametime_series`) via `series_codec.py` + `series_store.py`, alongside compressed `sat_osltt_waveform` and `sat_sc_telemetry_series` BLOBs, with an automatic verify-then-drop migration + one-time `VACUUM` for legacy databases and a **Database Storage & Maintenance** card in `5. Library & DB`. Defaults to **`back_porch.db`** on fresh installs with **non-destructive, automatic fallback** to any existing **`latency_lab.db`**.

### Modular Live Capture Sources & Host Environment Snapshotting

* **PresentMon Bridge (First-Class Managed SDK)**: Launches and coordinates a local PresentMon SDK bridge with global Win32 hotkey support (`RegisterHotKey` + Raw Input fallback), timed or manual toggle capture, audio cues, live FPS/frametime telemetry, and optional **Auto-Converge** multi-run sampling.
* **OSLTT 2.0 Hardware Serial (Optional)**: Connects directly to OSLTT 2.0 hardware (Seeed XIAO M0 / Adafruit Feather M0) over USB serial (`pyserial`), syncs shot count, interval, trigger mode, and `Mouse Action` from the armed test case, streams shots + raw optical waveforms with an exact NumPy port of OSLTT's edge-detection processor, and pairs companion PresentMon captures automatically.
* **Watch Folders (Passive Auto-Ingest)**: Watches **PresentMon**, **CapFrameX**, and **OSLTT** export folders (`watchdog` OS events with a built-in polling fallback) using Windows exclusive file-lock checks and configurable auto-pairing windows.
* **Automatic Host Environment Snapshotting (`sat_run_environment`)**: Captures observed runtime metadata (`gpu_driver_version`, `os_build`, `display_refresh_hz`, `display_resolution`) on live runs without blocking arming, enabling automatic cross-run confound detection separate from planned `system_profile` hardware identity.
* **HWiNFO64 REST API Telemetry (`hwinfo_client.py` + `sat_hwinfo_series`)**: Optional, strictly **read-only** integration with HWiNFO64's built-in REST API (v8.70+, default `http://127.0.0.1:8085` to avoid colliding with Back Porch on port `8080`). Calls only `GET /api/ping`, `GET /api/sensors/sdb`, and `GET /api/sensors/read` (never mutating HWiNFO's Sensor Status window), syncs clocks via minimum-RTT ping, records a client-side watchlist (with 1-click **Auto-Select Recommended**) into compressed `sat_hwinfo_series` BLOBs + instant `summary_json` cards, and exposes opt-in zoom-linked dual-grid hardware strips (up to 2 simultaneous units) under Workbench `Overlays ▾` (all OFF by default).
* **Native DirectComposition HUD Overlay (`native/overlay/` + `capture/overlay_client.py`)**: Optional standalone C++20 Win32 + D3D11 + DirectComposition + Direct2D/DirectWrite overlay with zero DLL injection, zero runtime dependencies, and verified `Hardware Composed: Independent Flip` (MPO) preservation. Driven strictly by event-based JSON over `stdin` (`config` / `state` / `quit`) with shared Workbench case pills, live OSLTT shot progress & PresentMon capture indicators, post-run `SAVED` stats, configurable monitor/corner/scale, optional global Show/Hide hotkey, and **Auto-Cloak During Capture** via `DWMWA_CLOAK`.

### Master-Detail Workbench (`2. Workbench`) & Chart Studio (`4. Chart Studio`)

* **Hierarchical Outliner & Atomic Facets**: Recessed left tree (`Group -> Test Case -> Run`) with `Group by` selector, live search, collapsible atomic facets, deterministic version-keyed color shifts, and one-click `Arm` / `Send to Compare` / `Send to Chart Studio`.
* **Context-Sensitive Apache ECharts Analytics**: Level 1 (Condition Group comparison bars + omnibus test), Level 2 (Run-to-Run Boxplot/Scatter, Smoothed `1000 ms` Harmonic FPS Over Time, Unfiltered Frametime Over Time, Waveforms, Run Consistency, Pooled Pipeline Breakdown & Backpressure-Aware Bottleneck Summary), and Level 3 (Single-run Latency, Smoothed Framerate, Raw Frametime, click-to-exclude outliers, waveform inspector, and telemetry).
* **Source-Agnostic Pipeline Overlays (`pipeline_analysis.py` + `pipeline_overlays.py`)**: Compact `Overlays ▾` popover menu on L2 and L3 charts exposing PresentMon per-frame pipeline timings (`GPU Busy`, `CPU Busy`, `CPU Wait`, `GPU Wait`) for all games and auto-discovering engine/hook telemetry channels (e.g., Star Citizen `Main Thread`, `Render Thread`, `SC GPU`) with Y-axis clamping on Framerate ceiling curves and backpressure-aware Bottleneck Classification (`GPU-Bound`, `Render-Thread-Bound`, `Main-Thread-Bound`, `CPU-Bound`, `Cap / Sync-Limited`).
* **Publication-Ready Chart Studio (300 DPI PNG & SVG)**: Supports **Horizontal Bars**, **Vertical Bars** (with dual-axis telemetry overlays), **Range Plots**, **Scaling / Scaling Bands**, **Pareto Frontier**, and **Pipeline Waterfall** (with Frame Warp Savings visualization), using shared invariant-collapsing compound subtitle pills in both Dark and Light export themes.

## Requirements

* Python 3.11+ (required by `watchdog` 7.1.1+)
* SQLite (included with Python)
* Dependencies (`requirements.txt`): `nicegui`, `numpy`, `scipy`, `matplotlib`, `pyserial`, `watchdog`, `pywebview` (uses the OS **WebView2 Runtime** on Windows, Cocoa/WebKit on macOS, and self-contained `pywebview[pyside6]` QtWebEngine wheels inside `.venv` on Linux)

## Setup & Usage

### Quick Install (Windows)

```bash
git clone https://github.com/CptTombstone/back-porch.git
cd back-porch
```

1. Double-click **`install.bat`** (or run `.\install.ps1` in PowerShell). This verifies Python 3.11+, creates `.venv`, installs `requirements.txt`, verifies package imports, initializes `back_porch.db` (or automatically migrates an existing `latency_lab.db`), and automatically downloads + SHA-256 verifies both **`presentmon-bridge`** (`native/presentmon-bridge/`) and **`backporch-overlay`** (`native/overlay/build/`) from GitHub Releases (pass `-SkipBridge` or `-SkipOverlay` to skip either binary).
   * **Intel PresentMon Service prerequisite:** `install.ps1` handles `presentmon-bridge` and `backporch-overlay` automatically, but you still need the **Intel PresentMon Service** installed once on Windows for PresentMon Bridge live captures. Any custom `presentmon-bridge.exe` path set in `lab_settings.json` (Live Capture -> Settings) always takes priority over the bundled default.
   * **Fetch latest public dataset:** Run `.\install.ps1 -FetchLatestDb` (or answer `y` when prompted on a fresh install) to download the latest release dataset ZIP from GitHub Releases, extract the database, and run automatic schema migration. Add `-Force` to overwrite an existing local DB (the previous DB is always backed up to `.bak` first).
   * *(To perform a clean rebuild of `.venv` later, run `.\install.ps1 -RecreateVenv`.)*
2. Double-click **`Back Porch.lnk`** (created automatically by `install.ps1` with zero terminal window) or **`run.bat`** to start Back Porch as a native desktop app window (`run.bat` launches detached via `pythonw.exe` and runs `install.bat` automatically if `.venv` does not exist yet).
   * **Console logs:** Run `run.bat --console` to launch attached to a terminal window with live stdout/stderr (windowless launches append logs to `back_porch.log`).
   * **Browser mode:** Run `run.bat --browser` (or set `BACK_PORCH_BROWSER=1`) to open Back Porch in your default web browser instead — handy if you want to close the UI tab completely during live capture for zero browser overhead.
   * **WebView2 software rendering / DevTools / custom port:** Windows native mode defaults to WebView2 software rendering (`--disable-gpu`) to avoid windowed VRR flicker or GPU contention during benchmarking (opt out with `--webview-gpu` or `BACK_PORCH_WEBVIEW_GPU=1`). `run.bat --devtools` enables webview DevTools in native mode; `run.bat --port 8090` selects a custom port (native mode also falls back automatically to an open port if `8080` is busy).

### Manual Setup (Windows / macOS / Linux)

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   * On **Windows**, `pywebview` uses the built-in Microsoft Edge WebView2 Runtime (no Qt download).
   * On **Linux**, `requirements.txt` automatically installs `pywebview[pyside6]` (self-contained QtWebEngine wheels inside `.venv`) so no distro-specific WebKitGTK packages are required.
   * On **macOS**, `pywebview` uses native Cocoa/WebKit.
   * If `pywebview` or its platform backend is unavailable, Back Porch automatically logs the reason and falls back to browser mode.

3. Start the application:

   ```bash
   # Native desktop window (default when pywebview is available)
   python main.py          # or ./run.sh on Linux/macOS

   # Force browser mode (opens http://localhost:8080 in your default browser)
   python main.py --browser

   # Native mode with webview DevTools enabled
   python main.py --devtools

   # Browser mode with NiceGUI auto-reload for UI development
   python main.py --browser --reload
   ```

4. A fresh `back_porch.db` SQLite database is initialized automatically on first launch (or an existing `latency_lab.db` in the project directory is opened seamlessly via automatic legacy fallback).

### HWiNFO64 REST API Setup (Optional)

1. In **HWiNFO64 v8.70+**, open **Sensors**, enable the built-in **REST API Server**, and bind it to port **`8085`** (avoid port `8080`, which Back Porch uses for its web UI). Both `http://` and self-signed `https://` are supported (leave **Verify TLS cert** unchecked for self-signed certs).
2. In Back Porch (**Live Capture -> Settings** or **5. Library & DB -> HWiNFO64 REST API**), enable **HWiNFO64 Hardware Telemetry**, verify `http://127.0.0.1:8085` with **Test Connection**, and open **Configure Sensors** -> **Auto-Select Recommended** (or customize your watchlist).
3. Back Porch is strictly **read-only** against HWiNFO (`GET /api/ping`, `/api/sensors/sdb`, `/api/sensors/read` only) — your watchlist is stored client-side in `lab_settings.json` and never alters HWiNFO's desktop Sensor Status window. Note that HWiNFO's free-tier REST server stops automatically after 12 hours; if offline, Back Porch logs a non-fatal warning and completes captures normally.

### Native DirectComposition Overlay Setup (Optional, Windows)

1. Build the standalone overlay binary (requires Visual Studio C++ Build Tools):

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\native\overlay\build.ps1
   ```

2. Open **Live Capture -> Settings** in Back Porch and configure **Native Overlay (DirectComposition)**:
   - Toggle **Enable Native DirectComposition HUD Overlay**.
   - Choose **Monitor**, **Corner** (`TL`/`TR`/`BL`/`BR`), **UI Scale** (`0.85x`–`1.5x`), **Visibility Mode** (`Always On` or `Auto-Cloak During Capture`), and an optional global **Show/Hide Hotkey**.
3. See [native/overlay/README.md](native/overlay/README.md) for the newline-delimited JSON IPC protocol and MPO verification steps.

### Sharing & Multi-Author Collaboration

Back Porch separates **shared reference definitions** from **personal hardware & observational benchmarks** via two complementary workflows:

1. **Reference Catalog (`catalog/` via Git):**
   - Share new games, patch versions, benchmark scenes, tracked settings, presets, technologies, and pipeline configs as deterministic, Git-diffable JSON files (`catalog/technologies.json`, `catalog/pipeline_configs.json`, `catalog/apps/<slug>.json`).
   - Use **`5. Library & DB -> Technologies & DB -> Export All to Catalog / Sync Catalog`** (or `python -m catalog_sync export` / `python -m catalog_sync sync`). Syncing is strictly additive and never overwrites local projects, captures, or personal hardware.
2. **Project Bundles & Database Merge (`5. Library & DB -> Identity & Merge` or `python -m db_merge`):**
   - Each database has a persistent `instance_id` (`db_meta`) and local persona (`author_id` + customizable `author_name` mirrored across `lab_settings.json` and `hub_author`), while hardware profiles, projects, test cases, runs, and captures carry globally unique RFC 9562 `UUIDv7` UIDs.
   - **Export Slim Project Bundle:** Select one or more projects in **`5. Library & DB -> Identity & Merge`** (or click the quick **Export Bundle** button on any project row in **`1. Projects`**, or run `python -m db_merge export --output bundle.db --project-uid <uid>`) to download a compact, `VACUUM`-ed `.db` containing only those projects and their transitive dependencies.
   - **Dry-Run Import & Merge:** Upload a `.db` bundle or provide a local file path in **`Identity & Merge`** (or run `python -m db_merge merge --source incoming.db --dry-run`) to inspect incoming projects read-only, preview exact additions/matches/skips, optionally create a timestamped `.pre_merge_<ts>.bak` backup, and merge atomically without integer PK collisions or duplicating captures. When multiple authors exist in a database, Back Porch progressively surfaces author badges, **All Authors / Mine Only / Author** filters, and owner tags on imported hardware profiles.

### Environment Variables

All `BACK_PORCH_*` variables automatically fall back to their legacy `LATENCY_LAB_*` counterparts if unset:

| Variable | Legacy Alias | Purpose |
| :--- | :--- | :--- |
| `BACK_PORCH_DB` | `LATENCY_LAB_DB` | Explicit path to the SQLite database file (overrides auto-detection). |
| `BACK_PORCH_BROWSER` | `LATENCY_LAB_BROWSER` | Set to `1` to default to browser mode instead of the native desktop window. |
| `BACK_PORCH_DEVTOOLS` | `LATENCY_LAB_DEVTOOLS` | Set to `1` to enable webview DevTools in native desktop mode (equivalent to `--devtools`). |
| `BACK_PORCH_WEBVIEW_GPU` | `LATENCY_LAB_WEBVIEW_GPU` | Set to `1` on Windows to opt out of default WebView2 `--disable-gpu` software rendering (equivalent to `--webview-gpu`). |
| `BACK_PORCH_RELOAD` | `LATENCY_LAB_RELOAD` | Set to `1` to opt into NiceGUI auto-reload during UI development (browser mode only; always off in native mode to protect active COM/Bridge sessions). |
| `BACK_PORCH_PROFILE` | `LATENCY_LAB_PROFILE` | Set to `1` to log slow SQL, stats, and UI refresh warnings. |

### Running Tests

```bash
pytest -v
```

## Project Structure

```text
back-porch/
├── install.bat              # Windows one-click setup wrapper
├── install.ps1              # PowerShell venv, dependency, and DB initializer
├── run.bat                  # Windows one-click launcher (forwards CLI args, defaults to desktop window)
├── run.sh                   # Linux/macOS launcher (forwards CLI args, defaults to desktop window)
├── requirements.txt         # Pinned Python dependencies
├── main.py                  # NiceGUI entry point, 5-tab shell, status bar & event loop
├── db.py                    # SQLite WAL schema init, migrations, VACUUM, resolve_db_path() & env helpers
├── identity.py              # RFC 9562 monotonic UUIDv7 generator & local author persona persistence
├── db_merge.py              # Atomic SQLite DB merge engine, read-only inspector & slim project-bundle exporter
├── catalog_sync.py          # Git-diffable JSON reference catalog export & idempotent sync (`catalog/`)
├── series_codec.py          # Self-describing columnar binary + zlib codec for cold frame series
├── series_store.py          # Centralized repository for sat_pm_frame_series, sat_cfx_frame_series & sat_hwinfo_series
├── hwinfo_client.py         # Read-only HWiNFO64 REST API client, clock sync & background poller
├── hwinfo_watchlist.py      # HWiNFO recommended sensor matcher, grouping & summary pooling
├── pipeline_analysis.py     # Centered time-window harmonic FPS filter, multi-rate alignment & bottleneck classifier
├── pipeline_overlays.py     # Source-agnostic pipeline overlay registry (PresentMon, Star Citizen & HWiNFO)
├── schema.sql               # Data Vault Hub-and-Satellite schema, curated views & seed tech
├── services.py              # Data access, multi-source ingestion, caching & pipeline math
├── stats.py                 # Summary stats, MAD/IQR outliers, KW/MWU tests & diagnostics
├── publish_release.py       # Public release ZIP exporter (sanitized SQLite + CSVs + raw captures)
├── analysis/                # Shared domain math: metrics, invariants, settings, pareto, patterns, compare, waveform, environment
├── capture/                 # PresentMon Bridge, Folder Watcher, Auto-Converge, Global Hotkey & Host Env Snapshot
├── drivers/                 # OSLTT 2.0 serial controller + edge-detection processor & Star Citizen telemetry
├── native/
│   ├── overlay/             # Standalone C++20 DirectComposition MPO-safe HUD overlay, manifest & build script
│   └── presentmon-bridge/   # Pinned release manifest & auto-fetched PresentMon Bridge binaries
├── parsers/                 # PresentMon, CapFrameX, and OSLTT file parsers
├── scripts/                 # ER diagram generator (render_er_diagram.py) & proto helper
├── tests/                   # Pytest regression & compatibility test suite
└── ui/                      # Projects Wizard, Workbench, Compare, Chart Studio, Library & Live Capture Drawer
```
