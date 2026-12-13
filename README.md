# Latency Lab

A local laboratory web application for organizing, capturing, analyzing, and comparing end-to-end system input latency measurements from **OSLTT** alongside pipeline latency, frame-pacing, and hardware telemetry from **PresentMon 2.6** and **CapFrameX**.

## Features

### Experimental Design & Data Model (v2)

* **Projects, Applications & Hardware Profiles**: Organize test cases by project with reusable **Application** profiles (executable, version, preset, and canonicalized `settings_json`), Displays, System Profiles, Operating Systems, and Peripherals.

* **Composable Pipeline Tech Stack**: Stack multiple ordered pipeline technologies per test case (e.g., `Reflex` + `DLSS-FG` + `Reflex 2 Frame Warp (Mod)`, `DLSS-MFG`, `Smooth Motion`, `FSR-FG`, `AFMF`, `XeFG`, `LSFG`) with per-technology parameters.

* **Input Stimulus Tracking**: Track exact input stimuli (`Click`, `Hold Click`, `Mouse Move`, `Key Press`, `Gamepad`, `Audio`) and OSLTT `Mouse Action` labels so software latency metrics (`MsClickToPhotonLatency` vs. `MsAllInputToPhotonLatency` / `MsPCLatency`) and hardware triggers stay aligned.

* **Zero-Copy Capture Sharing**: Built on a normalized Hub-and-Satellite SQLite schema (`hub_capture` + `lnk_run_capture`). Matching runs from other projects can be linked with zero data duplication, and orphan captures are cleaned up automatically on delete.

### Live Capture Deck (Tier 1 & Tier 2)

* **Tier 1 — Smart Folder Watcher & Auto-Pairing**: Arm any test case and let Latency Lab watch your **OSLTT**, **PresentMon**, and **CapFrameX** folders (`watchdog` OS events with a built-in polling fallback). Uses Windows exclusive file-lock checks so files are only ingested after the writer closes them, and automatically pairs captures arriving within a configurable time window onto the same `test_run`.

* **Tier 2 — Direct OSLTT Serial Controller**: Connect directly to OSLTT 2.0 hardware (Seeed XIAO M0 / Adafruit Feather M0) over USB serial (`pyserial`), sync shot count, interval, trigger mode, and `Mouse Action` straight from the armed test case, stream shots live with an exact NumPy port of OSLTT's edge-detection processor, and optionally export test-case-named `*-PROCESSED-OSLTT.csv` backups.

* **Single-Button Companion Hotkey**: Automatically sends a configurable global Windows hotkey (default: `Shift+PageDown` via Win32 `SendInput`) on OSLTT Shot #1 to start **PresentMon 2.6** or **CapFrameX**—supporting both **Start Only (Timed)** and **Toggle (Start on Shot #1, Stop on Finish)** modes.

### Multi-Source Telemetry & Diagnostics

* **OSLTT, PresentMon 2.6 & CapFrameX**:

  * **OSLTT**: Hardware end-to-end latency (`Click`, `Processing`, `Display`, `Total`) via CSV import or Direct Serial.

  * **PresentMon 2.6**: Frame pacing (`PresentMode`, `Generated Frame %`, `|Animation Error|`, `PSO Compile Count`), GPU/CPU telemetry (including `VRAM Used`), and per-frame latency (`MsPCLatency`, `MsClickToPhotonLatency`, `MsAllInputToPhotonLatency`, `InstrumentedLatency`, `MsRenderPresentLatency`, `MsUntilDisplayed`).

  * **CapFrameX**: LibreHardwareMonitor hardware sensors, frame pacing, and per-frame `PcLatency`.

* **Statistical Analysis & Guardrails**:

  * Per-run and combined Geomean, Mean, Median, StdDev, and P95 metrics.

  * Project-level and run-to-run Kruskal-Wallis omnibus tests and Holm-Bonferroni adjusted pairwise Mann-Whitney U tests.

  * Automated diagnostics for outlier samples, DWM composition, shader PSO compiles, FPS cap/GPU-bound checks, run-variance patterns (single outlier, chronological drift, bimodal splits), and derived Peripheral + Display Overhead / Frame Warp Savings.

### Visualization & Chart Studio

* **Interactive Workspace**: Horizontal project comparison chart with hoisted shared properties, click-to-scroll navigation, and per-run Plotly box/strip plots.

* **Chart Studio (300 DPI PNG Export)**:

  * **Horizontal Bars**, **Vertical Bars** (with dual-axis telemetry overlays including GPU Power, GPU Load/Busy, VRAM, and FPS), and **Range Plots**.

  * **Pipeline Waterfall**: Decomposes paired OSLTT + PresentMon runs into `HID Input → OS / Input → Game CPU → Render Queue + GPU → Composite / Flip Wait → Display → End-to-End Total` in either **Stepped Waterfall (1 Case)** or **Stacked Breakdown (Compare Cases)** layouts.

  * **Reprojection / Frame Warp Awareness**: Automatically visualizes latency reductions below unwarped PresentMon PC Latency as hatched **Frame Warp Savings** pullback bars when a `REPROJECTION_WARP` technology is active.

  * **Stage & Facet Filtering**: Filter by Latency Stage (`Auto`, `Hardware E2E`, `Software PC Latency`), Application, Input Stimulus, and Pipeline Tech facets.

## Requirements

* Python 3.11+ (required by `watchdog` 7.1.1+)
* SQLite (included with Python)
* Dependencies (pinned in `requirements.txt`): `nicegui`, `numpy`, `scipy`, `matplotlib`, `pyserial`, `watchdog`

## Setup & Usage

### Quick Install (Windows)

1. Double-click **`install.bat`** (or run `.\install.ps1` in PowerShell). This verifies Python 3.11+, creates `.venv`, installs `requirements.txt`, verifies all package imports, and initializes `latency_lab.db`.
   *(To perform a clean rebuild of `.venv` later, run `.\install.ps1 -RecreateVenv`.)*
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

## Single-Button Live Capture Workflow (OSLTT + PresentMon 2.6)

1. Close the official OSLTT desktop app so the COM port is free.

2. Click the gear icon in the **Live Capture** bar to set your watch folders (PresentMon / CapFrameX / OSLTT), optional Direct CSV backup folder, and companion hotkey (`Shift+PageDown`).

   * Match your **Trigger Mode** to PresentMon: use **Toggle** with PresentMon's capture duration *disabled*, or **Start Only** with a fixed capture duration *enabled*.

3. Click **Arm** on any test case row, open **OSLTT Hardware**, click **Auto-Connect**, and click **Sync & Arm OSLTT**.

4. Switch into your game and press the physical button on the OSLTT board. Shot #1 triggers `Shift+PageDown`, OSLTT Direct saves the hardware run on `AUTO FINISHED`, and the Folder Watcher automatically pairs the PresentMon CSV onto that same run.

## Project Structure

```text
latency-lab/
├── install.bat              # Windows one-click setup wrapper
├── install.ps1              # PowerShell venv, dependency, and DB initializer
├── run.bat                  # Windows one-click launcher
├── requirements.txt         # Pinned Python dependencies
├── main.py                  # NiceGUI entry point, layout, event loop, and workspace routing
├── db.py                    # SQLite v2 schema initialization and connection management
├── schema.sql               # v2 Hub-and-Satellite schema, curated views, and seed technologies
├── services.py              # Data access, multi-source ingestion, and pipeline breakdown math
├── stats.py                 # Summary statistics, hypothesis tests, and capture diagnostics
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
└── ui/
    ├── capture_deck.py      # Live Capture Deck (Armed target, Folder Watcher, OSLTT panel)
    ├── case_dialog.py       # Create/edit test case modal with composable Pipeline Tech Stack
    ├── chart_renderers.py   # Matplotlib renderers (Bars, Range, Pipeline Waterfall + Frame Warp)
    ├── chart_studio.py      # Interactive Chart Studio & 300 DPI PNG export modal
    ├── charts.py            # Workspace comparison chart and per-run Plotly box plots
    ├── helpers.py           # Formatting, pills, and standardized OSLTT label generation
    ├── refs_dialog.py       # Hardware, Applications, and Pipeline Tech Configs manager
    └── runs_drawer.py       # Expandable run list, sample inspector, and consistency panel
```