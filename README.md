# Latency Lab

A local laboratory desktop-style web application for organizing, capturing, analyzing, and comparing end-to-end system input latency measurements from **OSLTT** alongside pipeline latency, frame-pacing, and hardware telemetry from **PresentMon 2.6** and **CapFrameX**.

## Features

### 4-Tab Desktop Shell & Theme System

* **CapFrameX-Inspired Dark & Light Modes**: Flat, high-density desktop layout with tabbed workspaces (`1. Projects`, `2. Workbench`, `3. Chart Studio`, `4. Library & DB`), active project switcher, instant Dark/Light toggle, a persistent bottom status bar (`OSLTT`, `Watchers`, `Armed` target, `SQLite WAL` sample count), and a global slide-out **Live Capture** right drawer accessible from any tab.
* **Projects Portfolio & Release Publishing (`1. Projects`)**: Create and edit projects, track run completion with progress bars and Data Health outlier badges, mark projects for publication (`is_published`), and export sanitized public release archives (**Publish Release ZIP** via `publish_release.py`).
* **Hardware, Apps & Tech Library (`4. Library & DB`)**: Dedicated inline manager for normalized **Applications** (`title`, `executable`, `version`) and their linked **Settings Presets** (`name`, canonicalized `settings_json`), plus Displays, System Profiles, Operating Systems, Peripherals, and composable **Pipeline Tech Configs**.

### Experimental Design & Data Model (v2)

* **Composable Pipeline Tech Stack**: Stack multiple ordered pipeline technologies per test case (e.g., `Reflex` + `DLSS-FG` + `Reflex 2 Frame Warp (Mod)`, `DLSS-MFG`, `Smooth Motion`, `FSR-FG`, `AFMF`, `XeFG`, `LSFG`) with per-stage parameters (`QT`, `WGC`/`DXGI`, Flow Scale, Quality Preset, App/Model versions).
* **Input Stimulus Tracking**: Track exact input stimuli (`Click`, `Hold Click`, `Mouse Move`, `Key Press`, `Gamepad`, `Audio`) and OSLTT `Mouse Action` labels so software latency metrics (`MsClickToPhotonLatency` vs. `MsAllInputToPhotonLatency` / `MsPCLatency`) and hardware triggers stay aligned.
* **Zero-Copy Capture Sharing**: Built on a normalized Hub-and-Satellite SQLite WAL schema (`hub_capture` + `lnk_run_capture`). Matching runs from other projects can be linked with zero data duplication, and orphan captures are cleaned up automatically on delete.

### Master-Detail Workbench (`2. Workbench`)

* **Hierarchical Outliner & Atomic Facets**: Recessed left tree (`Group -> Test Case -> Run`) with `Group by` selector, live search, collapsible atomic **Facets** (`Technology / Feature`, `Version`, `Capture / Mode`, `Queue Target`, `Pattern`, `Status`), flat color-coded pipeline tech tags, and quick `Arm` actions.
* **Context-Sensitive Apache ECharts Analytics**:
  * **Level 1 — Condition Group**: Horizontal latency comparison bars with `±1 SD` error bars, auto-scaled bounds, subset Kruskal-Wallis omnibus test, sortable comparison table, and one-click **Send to Chart Studio**.
  * **Level 2 — Test Case**: Switch between **Run-to-Run Boxplot + Jittered Scatter** and **Shots Over Time** (all included runs with dotted run boundaries and pooled Median / `±1 SD` band), Run-to-Run Consistency & pairwise Holm-Bonferroni Mann-Whitney U table, and Pooled Pipeline / Telemetry breakdown.
  * **Level 3 — Individual Run**: Shot-by-shot scatter with Median, `±1 SD` band, and IQR outlier fence lines—click any dot or checkbox to toggle `is_excluded` in SQLite—plus per-sample outlier reason tooltips, `Exclude All Outliers`, `Discard & Re-arm`, and Derived Overhead / Hardware Telemetry.

### Live Capture Drawer (Tier 1 & Tier 2)

* **Tier 1 — Smart Folder Watcher & Auto-Pairing**: Arm any test case and let Latency Lab watch your **OSLTT**, **PresentMon**, and **CapFrameX** folders (`watchdog` OS events with a built-in polling fallback). Uses Windows exclusive file-lock checks so files are only ingested after the writer closes them, and automatically pairs captures arriving within a configurable time window onto the same `test_run`.
* **Tier 2 — Direct OSLTT Serial Controller**: Connect directly to OSLTT 2.0 hardware (Seeed XIAO M0 / Adafruit Feather M0) over USB serial (`pyserial`), sync shot count, interval, trigger mode, and `Mouse Action` straight from the armed test case, stream shots live with an exact NumPy port of OSLTT's edge-detection processor, and optionally export test-case-named `*-PROCESSED-OSLTT.csv` backups.
* **Single-Button Companion Hotkey**: Automatically sends a configurable global Windows hotkey (default: `Shift+PageDown` via Win32 `SendInput`) on OSLTT Shot #1 to start **PresentMon 2.6** or **CapFrameX**—supporting both **Start Only (Timed)** and **Toggle (Start on Shot #1, Stop on Finish)** modes.

### Multi-Source Telemetry, Statistics & Waveform Diagnostics

* **OSLTT, PresentMon 2.6 & CapFrameX**:
  * **OSLTT**: Hardware end-to-end latency (`Click`, `Processing`, `Display`, `Total`) via CSV import or Direct Serial.
  * **PresentMon 2.6**: Frame pacing (`PresentMode`, `Generated Frame %`, `|Animation Error|`, `PSO Compile Count`), GPU/CPU telemetry (including `VRAM Used`), and per-frame latency (`MsPCLatency`, `MsClickToPhotonLatency`, `MsAllInputToPhotonLatency`, `InstrumentedLatency`, `MsRenderPresentLatency`, `MsUntilDisplayed`).
  * **CapFrameX**: LibreHardwareMonitor hardware sensors, frame pacing, and per-frame `PcLatency`.
* **Statistical Analysis & Guardrails**:
  * Per-run and combined Geomean, Mean, Median, StdDev, and P95 metrics.
  * Project-level, group-level, and run-to-run Kruskal-Wallis omnibus tests and Holm-Bonferroni adjusted pairwise Mann-Whitney U tests.
  * Shared IQR + `3σ` MAD outlier detection (with explainable per-sample tooltips), DWM composition checks, shader PSO compile flags, FPS cap/GPU-bound checks, run-variance diagnostics, and derived Peripheral + Display Overhead / Frame Warp Savings.
* **Deterministic Waveform Pattern Classifier (`analysis/patterns.py`)**:
  * Classifies each run's ordered latency sequence individually (preventing false wrap triggers across run boundaries) into **Phase Drift** (`sawtooth_drift` with wrap amplitude & beat period), **Bimodal / Phase-Locked** (`bimodal` via Sarle's Bimodality Coefficient), **Spikes / Stutter** (`spikes`), **Regime Shift** (`regime_shift`), or **Stable** (`stable`).
  * Aggregated per test case and surfaced via Workbench header badges, metric tooltips, and the `Pattern` facet filter.

### Chart Studio (`3. Chart Studio` — 300 DPI PNG Export)

* **Publication-Ready Matplotlib Renderers** (in Dark & Light export themes):
  * **Horizontal Bars**, **Vertical Bars** (with dual-axis telemetry overlays including GPU Power, GPU Load/Busy, VRAM, and FPS), and **Range Plots**.
  * **Pipeline Waterfall**: Decomposes paired OSLTT + PresentMon runs into `HID Input → OS / Input → Game CPU → Render Queue + GPU → Composite / Flip Wait → Display → End-to-End Total` in either **Stepped Waterfall (1 Case)** or **Stacked Breakdown (Compare Cases)** layouts.
  * **Reprojection / Frame Warp Awareness**: Automatically visualizes latency reductions below unwarped PresentMon PC Latency as hatched **Frame Warp Savings** pullback bars when a `REPROJECTION_WARP` technology is active.
  * **Stage & Facet Filtering**: Filter by Latency Stage (`Auto`, `Hardware E2E`, `Software PC Latency`), Application, Input Stimulus, and Pipeline Tech facets, with per-case custom labels and colors.

## Requirements

* Python 3.11+ (required by `watchdog` 7.1.1+)
* SQLite (included with Python)
* Dependencies (pinned in `requirements.txt`): `nicegui`, `numpy`, `scipy`, `matplotlib`, `pyserial`, `watchdog`

## Setup & Usage

### Quick Install (Windows)

1. Double-click **`install.bat`** (or run `.\install.ps1` in PowerShell). This verifies Python 3.11+, creates `.venv`, installs `requirements.txt`, verifies all package imports, and initializes or migrates `latency_lab.db`.
   * **Fetch latest public dataset:** Run `.\install.ps1 -FetchLatestDb` (or answer `y` when prompted on a fresh install) to automatically download the latest release dataset ZIP from GitHub Releases, extract `latency_lab.db`, and run automatic schema migration (e.g., upgrading `dataset-v0.1.0` snapshots to the normalized `application_presets` schema). Add `-Force` to overwrite an existing local `latency_lab.db` (the previous DB is always backed up to `latency_lab.db.bak` first).
   * *(To perform a clean rebuild of `.venv` later, run `.\install.ps1 -RecreateVenv`.)*
2. Double-click **`run.bat`** to start Latency Lab (it will run `install.bat` automatically if `.venv` does not exist yet).
3. Open `http://localhost:8080` in your browser.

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

3. Start the application:

   ```bash
   python main.py
   ```

4. Open `http://localhost:8080` in your browser. A fresh v2 SQLite database is initialized automatically on first launch.

### Running Tests

```bash
python -m unittest discover -s tests -v
```

## Single-Button Live Capture Workflow (OSLTT + PresentMon 2.6)

1. Close the official OSLTT desktop app so the COM port is free.
2. Click **Live Capture** in the top-right header to open the slide-out drawer, then click **Configure** under *Watch Folders & Hotkey* to set your watch folders (PresentMon / CapFrameX / OSLTT), optional Direct CSV backup folder, and companion hotkey (`Shift+PageDown`).
   * Match your **Trigger Mode** to PresentMon: use **Toggle** with PresentMon's capture duration *disabled*, or **Start Only** with a fixed capture duration *enabled*.
3. In **2. Workbench**, click **Arm** on any test case (this opens the Live Capture drawer and arms the case), click **Auto-Connect** under *OSLTT 2.0 Hardware Serial*, and click **Sync & Arm OSLTT**.
4. Switch into your game and press the physical button on the OSLTT board. Shot #1 triggers `Shift+PageDown`, OSLTT Direct saves the hardware run on `AUTO FINISHED`, and the Folder Watcher automatically pairs the PresentMon CSV onto that same run.

## Project Structure

```text
latency-lab/
├── install.bat              # Windows one-click setup wrapper
├── install.ps1              # PowerShell venv, dependency, and DB initializer
├── run.bat                  # Windows one-click launcher
├── requirements.txt         # Pinned Python dependencies
├── main.py                  # NiceGUI entry point, 4-tab shell, Projects tab, status bar & event loop
├── db.py                    # SQLite v2 WAL schema initialization and connection management
├── schema.sql               # v2 Hub-and-Satellite schema, curated views, and seed technologies
├── services.py              # Data access, multi-source ingestion, and pipeline breakdown math
├── stats.py                 # Summary stats, shared MAD/IQR outlier detection, KW/MWU tests & diagnostics
├── publish_release.py       # Public release ZIP exporter (sanitized SQLite + CSV/JSON datasets)
├── analysis/
│   └── patterns.py          # Deterministic time-series waveform pattern classifier (per-run & case-level)
├── capture/
│   ├── hotkey.py            # Win32 SendInput global hotkey sender (Shift+PageDown, etc.)
│   └── watcher.py           # Tier 1 Folder Watcher, file-lock checks, and auto-pairing manager
├── drivers/
│   ├── osltt_processor.py   # NumPy port of OSLTT 2.0 ProcessData.cs edge detection & CSV export
│   └── osltt_serial.py      # Tier 2 pyserial OSLTT hardware controller
├── parsers/
│   ├── capframex.py         # CapFrameX JSON telemetry, frame-time, and PcLatency parser
│   ├── osltt.py             # OSLTT processed CSV parser
│   └── presentmon.py        # PresentMon 2.6 CSV parser (HW telemetry, frame times, sparse latency)
├── tests/
│   ├── test_patterns.py     # Unit tests for synthetic waveform pattern classification & aggregation
│   └── test_refactor_invariants.py  # Regression tests for stats, facets, ECharts helpers & Matplotlib export
└── ui/
    ├── capture_deck.py      # Slide-out Live Capture right drawer (Armed target, Watchers, OSLTT serial)
    ├── case_dialog.py       # Create/edit test case modal with composable Pipeline Tech Stack
    ├── chart_renderers.py   # Matplotlib 300-DPI renderers (Bars, Range, Pipeline Waterfall + Frame Warp)
    ├── chart_studio.py      # Inline Chart Studio workspace (Tab 3) & PNG export
    ├── echart_helpers.py    # Shared ECharts palette, tooltip, axis, y-bounds & ±1 SD overlay builders
    ├── helpers.py           # Shared formatting, pipeline tech tags, facet tokens, uploaders & OSLTT labels
    ├── refs_dialog.py       # Inline Library & DB workspace (Tab 4: Apps, Hardware, Pipeline Tech)
    ├── theme.py             # Dark & Light CSS tokens, CapFrameX-style flat desktop styling & chart palettes
    └── workbench.py         # Master-Detail Workbench (Tab 2: Outliner, Facets, Level 1-3 ECharts views)
```
