# Latency Lab

A local web application for organizing, analyzing, and comparing end-to-end system input latency measurements from **OSLTT** alongside frame-pacing and hardware telemetry from **CapFrameX**.

## Features

- **Project and Test Case Management**: Group test cases by project with reusable hardware, display, V-Sync/VRR, framerate cap, and frame-generation configurations (e.g., LSFG version, multiplier, capture mode, queue target).
- **OSLTT CSV Ingestion**: Import OSLTT processed CSVs directly into test cases, inspect or exclude individual shots, and automatically promote `PLANNED` cases to `IN-PROGRESS` on first import.
- **CapFrameX Telemetry**: Attach CapFrameX JSON captures to individual runs to correlate latency with `MsBetweenPresents`, `MsBetweenDisplayChange`, GPU/CPU load, and temperatures.
- **Statistical Analysis**:
  - Per-run and combined Geomean, Median, StdDev, and P95 metrics.
  - Project-level and run-to-run Kruskal-Wallis omnibus tests.
  - Pairwise Mann-Whitney U tests with Holm-Bonferroni adjustment.
  - Automated run-variance diagnostics (single outlier, chronological drift, bimodal/multi-state splits) and low-sample guardrails.
- **Visualization and Export**: Interactive project comparison chart with click-to-scroll navigation, per-run box/strip plots, and Chart Studio.
- **Standardized Labeling**: One-click copyable OSLTT filenames generated from each test case's configuration.

## Requirements

- Python 3.10+
- SQLite (included with Python)
- Dependencies: `nicegui`, `numpy`, `scipy` (and `plotly` if used by your charts)

## Setup and Usage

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
   *(If you do not have a `requirements.txt`, install `nicegui`, `numpy`, and `scipy` directly.)*

3. Start the application:
   ```bash
   python main.py
   ```

4. Open `http://localhost:8080` in your browser. The SQLite database is initialized automatically on first launch.

## Project Structure

```text
latency-lab/
├── main.py          # NiceGUI entry point, layout, and workspace routing
├── db.py            # SQLite schema and connection management
├── services.py      # Data access, OSLTT CSV and CapFrameX JSON ingestion
├── stats.py         # Summary statistics, hypothesis tests, and variance diagnostics
└── ui/
    ├── case_dialog.py    # Create/edit test case modal
    ├── chart_studio.py   # Custom chart builder and export view
    ├── charts.py         # Project comparison and run distribution plots
    ├── helpers.py        # Formatting, pills, and OSLTT label generation
    ├── refs_dialog.py    # Hardware and configuration reference manager
    └── runs_drawer.py    # Expandable run list, shot inspector, and consistency panel
```