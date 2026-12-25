# Back Porch Native DirectComposition Overlay

Self-contained C++20 Win32 + D3D11 + DirectComposition + Direct2D + DirectWrite HUD overlay designed for **zero DLL injection**, **zero third-party runtime dependencies**, and **MPO (`Hardware Composed: Independent Flip`) preservation**.

## Install & Build

### End Users (Pre-built Release Binary)

Running Back Porch's root installer (`install.ps1` / `install.bat`) automatically downloads the pinned `backporch-overlay.exe` from GitHub Releases (using [release.json](release.json)), verifies its SHA-256 checksum (`backporch-overlay.exe.sha256`), and skips downloading if already up to date. Pass `-BuildOverlay` to compile locally instead, or `-SkipOverlay` to skip overlay setup.

### Local Build (Developers)

Requires Visual Studio / MSVC Build Tools (Desktop development with C++ and Windows 10/11 SDK). Uses vendored `nlohmann/json` v3.12.0 ([third_party/json.hpp](third_party/json.hpp), MIT license).

```powershell
powershell -ExecutionPolicy Bypass -File .\native\overlay\build.ps1
```

Outputs a single static-CRT (`/MT`) executable at `native/overlay/build/backporch-overlay.exe` tagged with the version from [release.json](release.json) (or pass `-Version <tag>` to override).

### Publishing a New Overlay Release (GitHub Actions)

1. Bump `"tag"` in [release.json](release.json) (e.g., `"overlay-v1.1.0"`) and commit.
2. Push the matching tag to trigger [.github/workflows/release-overlay.yml](../../.github/workflows/release-overlay.yml) (publishes with `--latest=false` so it never hijacks the main dataset "Latest" release):
   ```bash
   git tag overlay-v1.1.0 && git push origin overlay-v1.1.0
   ```

## CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--list-monitors` | — | Print connected monitors as a JSON array (`index`, `name`, `width`, `height`, `dpi`, `primary`) and exit `0`. |
| `--monitor <int>` | `0` | Monitor index (`0` = primary display, secondary monitors ordered left-to-right, top-to-bottom). |
| `--corner <tl\|tr\|bl\|br>` | `tl` | Anchor corner with `16` logical DIP margin from the monitor edge. |
| `--scale <float>` | `1.0` | UI scale factor (`0.75`–`1.75`). |
| `--demo` | off | Run standalone Workbench demo card (default `1.0 Hz` ticks; omit for strictly event-driven JSON IPC mode). |
| `--demo-warning` | off | Preview standalone demo card with the amber MPO fallback warning banner and `Composed: Flip` stat. |
| `--tick-hz <float>` | `0` | Demo update frequency in Hz (implies `--demo`; `0` = render once and stay completely idle). |
| `--cloak-toggle <float>` | off | Auto-toggle `DWMWA_CLOAK` every `N` seconds to test hide/show behavior over a live game. |
| `--no-layered` | off | Omit `WS_EX_LAYERED` (retains `WS_EX_NOREDIRECTIONBITMAP` + `WM_NCHITTEST -> HTTRANSPARENT`) for MPO A/B diagnostics. |
| `--version` | — | Print compiled overlay release version (from `release.json` or `dev`) and exit `0`. |
| `--help`, `-h` | — | Print usage and exit cleanly (`0`). |

## Event-Driven JSON IPC Protocol (`stdin`)

In default mode (without `--demo`), `backporch-overlay.exe` runs **zero background timers**. It only redraws and calls `SwapChain->Present(0, 0)` + `DCompDevice->Commit()` when a newline-delimited JSON message arrives on `stdin`, and automatically exits on `stdin` EOF so it can never become an orphaned process.

### `config` Message

Updates monitor, corner, UI scale, and visibility (`DWMWA_CLOAK`), resizing the swapchain only when pixel dimensions change:

```json
{"type":"config","monitor":0,"corner":"tl","scale":1.15,"visible":true}
```

### `state` Message

Renders the full dynamic-height Workbench HUD card (header + wrapped case pills + source readiness + progress bar + 2–4 column mono stats footer):

```json
{
  "type": "state",
  "visible": true,
  "header": {
    "title": "#145 Star Citizen — Smooth Motion",
    "status": "CAPTURING",
    "status_bg": "#EF535029",
    "status_fg": "#FF8A80"
  },
  "pills": [
    {"text": "Orison Rooftop", "bg": "#29B6F621", "border": "#29B6F666", "fg": "#7DD3FC"},
    {"text": "DLSS-SR · Quality", "bg": "#76B9002B", "border": "#76B9007A", "fg": "#A3E635"},
    {"text": "Run 2/4", "bg": "#2D2D30", "border": "#45454A", "fg": "#D4D4D8"}
  ],
  "sources": [
    {"label": "PM Bridge", "state": "Ready", "color": "#69F0AE"},
    {"label": "OSLTT", "state": "Capturing", "color": "#2196F3"}
  ],
  "progress": {
    "mode": "osltt",
    "current": 18,
    "total": 50,
    "fraction": 0.36,
    "label": "18 / 50 shots",
    "sublabel": "Last E2E: 24.1 ms · 0 rejected"
  },
  "warning": {
    "text": "MPO FALLBACK · Composed: Flip — check bpc / background apps",
    "bg": "#362812EB",
    "border": "#F5A62380",
    "fg": "#FCD34D"
  },
  "stats": [
    {"label": "GEOMEAN", "value": "13.69 ms", "value_color": "#E8E8EA"},
    {"label": "P99", "value": "21.40 ms", "value_color": "#E8E8EA"},
    {"label": "E2E", "value": "24.1 ms", "value_color": "#34D399"},
    {"label": "PRESENT", "value": "HW Indep. Flip", "value_color": "#5EEAD4"}
  ]
}
```

### `quit` Message

```json
{"type":"quit"}
```

*(Plain-text `show`, `hide`, and `quit` lines remain accepted for manual terminal testing.)*

## Back Porch 3-Step MPO Verification Protocol

Use Back Porch Workbench with **PresentMon Bridge** (and optionally **OSLTT**) against a borderless/DX12/Vulkan game in a controlled static scene:

1. **Baseline (Overlay OFF):**
   - Capture 3–4 runs in Back Porch with `backporch-overlay.exe` **not running**.
   - Confirm PresentMon reports `Present Mode = Hardware Composed: Independent Flip` (or `Hardware: Independent Flip`) and record baseline Geomean frametime, P99, and PC/E2E latency.

2. **Static Overlay (`--demo --tick-hz 0`):**
   - Launch on the game's monitor:
     ```powershell
     .\native\overlay\build\backporch-overlay.exe --monitor 0 --corner tl --demo --tick-hz 0
     ```
   - Capture 3–4 runs in Back Porch and verify `Present Mode` remains `Hardware Composed: Independent Flip` with zero pacing or latency regression.

3. **Updating Overlay (`--demo --tick-hz 2`):**
   - Launch with active progress bar & telemetry redraws at 2 Hz:
     ```powershell
     .\native\overlay\build\backporch-overlay.exe --monitor 0 --corner tl --demo --tick-hz 2
     ```
   - Capture 3–4 runs in Back Porch and confirm `Present Mode` remains `Hardware Composed: Independent Flip`.
   - *(Optional A/B diagnostic)* Re-test with `--no-layered` and/or `--cloak-toggle 3` if needed.
