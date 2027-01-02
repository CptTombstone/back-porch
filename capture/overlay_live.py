"""Pure state machine, focused 3D-app classifier, min/max frametime ring buffer, and passive PM stream.

Design invariants:
- Zero UI imports, zero SQLite writes, zero test-case coupling.
- Strictly deterministic state resolution and settings migration for easy unit testing.
- Preserves single-frame frametime spikes (e.g. 22.1 ms hitch inside a 400 FPS burst) via
  time-bucketed min/max spans rather than smoothing/averaging away narrow hitches.
- Computes Average FPS strictly via harmonic mean (`1000.0 / mean(frametime_ms)`).
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import Any

from analysis.invariants import classify_present_mode
from analysis.metrics import compute_metric_from_frametimes
from analysis.pso import classify_live_pso_window, format_live_pso_banner_text

# ---------------------------------------------------------------------------
# Orthogonal Overlay Control Constants & Settings Migration
# ---------------------------------------------------------------------------

OVERLAY_VISIBILITY_OPTIONS: dict[str, str] = {
    "auto": "Auto (3D Apps & Armed)",
    "always_on": "Always On",
}

OVERLAY_CAPTURE_BEHAVIOR_OPTIONS: dict[str, str] = {
    "auto_cloak": "Auto-Cloak HUD",
    "freeze_graph": "Freeze Graph",
    "keep_live": "Keep Live",
}

DEFAULT_VISIBILITY_MODE = "auto"
DEFAULT_CAPTURE_BEHAVIOR = "auto_cloak"
SAVED_GRACE_WINDOW_S = 5.5
MIN_GRAPH_REFRESH_HZ = 20
MAX_GRAPH_REFRESH_HZ = 60
DEFAULT_GRAPH_REFRESH_HZ = 30


def clamp_overlay_graph_hz(value: Any, *, default: int = DEFAULT_GRAPH_REFRESH_HZ) -> int:
    """Clamp live frametime graph update rate to `[20, 60]` Hz."""
    try:
        hz = int(round(float(value)))
    except (TypeError, ValueError):
        hz = int(default)
    return max(MIN_GRAPH_REFRESH_HZ, min(MAX_GRAPH_REFRESH_HZ, hz))

_VALID_VISIBILITY_MODES = frozenset(OVERLAY_VISIBILITY_OPTIONS.keys())
_VALID_CAPTURE_BEHAVIORS = frozenset(OVERLAY_CAPTURE_BEHAVIOR_OPTIONS.keys())


def normalize_overlay_visibility_mode(value: Any, *, default: str = DEFAULT_VISIBILITY_MODE) -> str:
    """Normalize `overlay_visibility_mode` to `'auto'` or `'always_on'`."""
    raw = str(value or "").strip().lower()
    if raw in _VALID_VISIBILITY_MODES:
        return raw
    if raw in ("always", "auto_cloak", "auto_cloak_capture"):
        return "always_on"
    return default if default in _VALID_VISIBILITY_MODES else DEFAULT_VISIBILITY_MODE


def normalize_overlay_capture_behavior(value: Any, *, default: str = DEFAULT_CAPTURE_BEHAVIOR) -> str:
    """Normalize `overlay_capture_behavior` to `'auto_cloak'`, `'freeze_graph'`, or `'keep_live'`."""
    raw = str(value or "").strip().lower()
    if raw in _VALID_CAPTURE_BEHAVIORS:
        return raw
    if raw in ("auto_cloak_capture", "cloak", "hide"):
        return "auto_cloak"
    if raw in ("freeze", "pause", "pause_graph"):
        return "freeze_graph"
    if raw in ("live", "always", "always_on"):
        return "keep_live"
    return default if default in _VALID_CAPTURE_BEHAVIORS else DEFAULT_CAPTURE_BEHAVIOR


def migrate_overlay_settings(raw: Mapping[str, Any] | None) -> tuple[str, str]:
    """Migrate legacy single-dropdown overlay settings into `(visibility_mode, capture_behavior)`.

    Rules:
    - Explicit valid pair (`overlay_visibility_mode` in `{"auto", "always_on"}` and
      `overlay_capture_behavior` in `{"auto_cloak", "freeze_graph", "keep_live"}`) is preserved verbatim.
    - Legacy `"always"` / `"always_on"` (with no `overlay_capture_behavior`) ->
      `("always_on", "keep_live")`.
    - Legacy `"auto_cloak"` / `"auto_cloak_capture"` (with no `overlay_capture_behavior`) ->
      `("always_on", "auto_cloak")` (preserves prior non-auto-hide desktop expectation).
    - Missing keys (fresh install) -> `("auto", "auto_cloak")`.
    """
    if not isinstance(raw, Mapping):
        return DEFAULT_VISIBILITY_MODE, DEFAULT_CAPTURE_BEHAVIOR

    raw_vis_val = raw.get("overlay_visibility_mode")
    if raw_vis_val in (None, "") and "visibility_mode" in raw:
        raw_vis_val = raw.get("visibility_mode")
    raw_cap_val = raw.get("overlay_capture_behavior")
    if raw_cap_val in (None, "") and "capture_behavior" in raw:
        raw_cap_val = raw.get("capture_behavior")

    vis_s = str(raw_vis_val or "").strip().lower()
    cap_s = str(raw_cap_val or "").strip().lower()

    if cap_s in _VALID_CAPTURE_BEHAVIORS:
        eff_vis = normalize_overlay_visibility_mode(vis_s, default=DEFAULT_VISIBILITY_MODE)
        return eff_vis, cap_s

    # Legacy single-field migration when capture_behavior is absent/blank
    if vis_s in ("always", "always_on"):
        return "always_on", "keep_live"
    if vis_s in ("auto_cloak", "auto_cloak_capture"):
        return "always_on", "auto_cloak"
    if vis_s == "auto":
        return "auto", DEFAULT_CAPTURE_BEHAVIOR

    return DEFAULT_VISIBILITY_MODE, DEFAULT_CAPTURE_BEHAVIOR


# ---------------------------------------------------------------------------
# Pure Orthogonal Overlay Runtime State Resolver
# ---------------------------------------------------------------------------


def resolve_overlay_runtime_state(
    *,
    module_enabled: bool,
    visibility_mode: str,
    capture_behavior: str,
    is_3d_app_focused: bool,
    session_state: str,
    saved_grace_active: bool = False,
) -> dict[str, Any]:
    """Resolve effective overlay process, passive stream, cloak, graph, and HUD mode.

    Parameters
    ----------
    module_enabled:
        Master switch for the entire overlay module (native process + passive PM live feed).
    visibility_mode:
        `"auto"` (hide on desktop via DWMWA_CLOAK, reveal on focused 3D app or armed case)
        or `"always_on"` (visible on desktop in standby).
    capture_behavior:
        `"auto_cloak"` | `"freeze_graph"` | `"keep_live"` applied while `session_state == "capturing"`.
    is_3d_app_focused:
        Whether a non-denylisted 3D application is currently focused and actively presenting.
    session_state:
        One of `"idle"`, `"armed"`, `"capturing"`, `"saved"` (plus `"cooldown"` treated like `"armed"`).
    saved_grace_active:
        True during the brief post-capture summary grace window (e.g., 5-6 s) after a run saves.
    """
    if not module_enabled:
        return {
            "process_running": False,
            "passive_stream_active": False,
            "cloaked": True,
            "draw_graph": False,
            "hud_mode": "off",
        }

    vis_mode = normalize_overlay_visibility_mode(visibility_mode)
    cap_mode = normalize_overlay_capture_behavior(capture_behavior)
    sess = str(session_state or "idle").strip().lower()
    focused_3d = bool(is_3d_app_focused)

    if sess == "capturing":
        if cap_mode == "auto_cloak":
            return {
                "process_running": True,
                "passive_stream_active": True,
                "cloaked": True,
                "draw_graph": False,
                "hud_mode": "capturing",
            }
        if cap_mode == "freeze_graph":
            return {
                "process_running": True,
                "passive_stream_active": True,
                "cloaked": False,
                "draw_graph": False,
                "hud_mode": "capturing_frozen",
            }
        return {
            "process_running": True,
            "passive_stream_active": True,
            "cloaked": False,
            "draw_graph": True,
            "hud_mode": "capturing_live",
        }

    if sess == "saved" and saved_grace_active:
        return {
            "process_running": True,
            "passive_stream_active": True,
            "cloaked": False,
            "draw_graph": focused_3d,
            "hud_mode": "saved",
        }

    if sess in ("armed", "quick_armed", "cooldown"):
        return {
            "process_running": True,
            "passive_stream_active": True,
            "cloaked": False,
            "draw_graph": focused_3d,
            "hud_mode": "armed",
        }

    # idle (or saved after grace window elapsed)
    if vis_mode == "always_on":
        return {
            "process_running": True,
            "passive_stream_active": True,
            "cloaked": False,
            "draw_graph": focused_3d,
            "hud_mode": "live" if focused_3d else "standby",
        }

    # visibility_mode == "auto"
    return {
        "process_running": True,
        "passive_stream_active": True,
        "cloaked": not focused_3d,
        "draw_graph": focused_3d,
        "hud_mode": "live" if focused_3d else "hidden",
    }


# ---------------------------------------------------------------------------
# Focused 3D Application Classifier
# ---------------------------------------------------------------------------

DEFAULT_3D_DENYLIST: frozenset[str] = frozenset(
    {
        "applicationframehost.exe",
        "backporch-overlay.exe",
        "brave.exe",
        "chrome.exe",
        "cmd.exe",
        "code.exe",
        "conhost.exe",
        "csrss.exe",
        "discord.exe",
        "dwm.exe",
        "explorer.exe",
        "firefox.exe",
        "lockapp.exe",
        "msedge.exe",
        "msedgewebview2.exe",
        "notepad.exe",
        "nvcontainer.exe",
        "nvidia overlay.exe",
        "nvidia share.exe",
        "openconsole.exe",
        "powershell.exe",
        "presentmon-bridge.exe",
        "presentmonservice.exe",
        "pwsh.exe",
        "python.exe",
        "pythonw.exe",
        "searchhost.exe",
        "shellexperiencehost.exe",
        "startmenuexperiencehost.exe",
        "steamwebhelper.exe",
        "systemsettings.exe",
        "taskmgr.exe",
        "textinputhost.exe",
        "windowsterminal.exe",
    }
)


@dataclass(frozen=True)
class Foreground3DState:
    is_3d_app_focused: bool
    active_pid: int | None
    active_exe: str
    foreground_pid: int | None
    foreground_exe: str
    presents_in_window: int
    debouncing_hide: bool = False
    active_exe_path: str = ""
    foreground_exe_path: str = ""


class Foreground3DTracker:
    """Classifies whether the active foreground window is a presenting 3D application.

    Rules:
    - Ignores denylisted desktop/shell/browser/IDE/Back Porch processes.
    - Classifies a non-denylisted foreground PID as active 3D when PresentMon reports
      at least `min_presents_in_window` (default 10) presents within `present_window_s` (default 0.5 s).
    - Applies a `hide_debounce_s` (default 1.0 s) hold window when focus leaves or presentation
      briefly stalls so alt-tab hiccups, loading hitches, or modal popups never cause HUD flicker.
    """

    def __init__(
        self,
        *,
        denylist: Iterable[str] | None = None,
        extra_denylist: Iterable[str] | None = None,
        excluded_pids: Iterable[int] | None = None,
        min_presents_in_window: int = 10,
        present_window_s: float = 0.5,
        hide_debounce_s: float = 1.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        base = set(DEFAULT_3D_DENYLIST if denylist is None else (Path(str(x)).name.lower() for x in denylist if str(x).strip()))
        if extra_denylist:
            for item in extra_denylist:
                clean = Path(str(item)).name.strip().lower()
                if clean:
                    base.add(clean)
        self._denylist: set[str] = base
        self._excluded_pids: set[int] = {int(p) for p in (excluded_pids or ()) if int(p) > 0}
        self._excluded_pids.add(os.getpid())
        self._min_presents = max(1, int(min_presents_in_window))
        self._present_window_s = max(0.05, float(present_window_s))
        self._hide_debounce_s = max(0.0, float(hide_debounce_s))
        self._clock = clock or time.monotonic

        self._fg_pid: int | None = None
        self._fg_exe: str = ""
        self._fg_exe_path: str = ""
        self._presents_by_pid: dict[int, deque[float]] = {}
        self._exe_by_pid: dict[int, str] = {}
        self._exe_path_by_pid: dict[int, str] = {}

        self._active_3d: bool = False
        self._active_pid: int | None = None
        self._active_exe: str = ""
        self._active_exe_path: str = ""
        self._lost_since: float | None = None

    def set_excluded_pids(self, pids: Iterable[int]) -> None:
        self._excluded_pids = {int(p) for p in pids if int(p) > 0}
        self._excluded_pids.add(os.getpid())

    def add_excluded_pid(self, pid: int | None) -> None:
        if pid is not None and int(pid) > 0:
            self._excluded_pids.add(int(pid))

    def is_denylisted(self, pid: int | None, exe_name: str | None) -> bool:
        if pid is None or int(pid) <= 0:
            return True
        if int(pid) in self._excluded_pids:
            return True
        exe_low = Path(str(exe_name or "").strip()).name.lower()
        if not exe_low:
            return True
        return exe_low in self._denylist

    def _prune_pid_presents(self, pid: int, now: float) -> int:
        dq = self._presents_by_pid.get(pid)
        if not dq:
            return 0
        cutoff = now - self._present_window_s
        while dq and dq[0] < cutoff:
            dq.popleft()
        if not dq:
            self._presents_by_pid.pop(pid, None)
            return 0
        return len(dq)

    def update_foreground(
        self,
        pid: int | None,
        exe_name: str | None,
        *,
        exe_path: str | None = None,
        now: float | None = None,
    ) -> Foreground3DState:
        t = self._clock() if now is None else float(now)
        self._fg_pid = int(pid) if (pid is not None and int(pid) > 0) else None
        raw_path = str(exe_path or "").strip()
        self._fg_exe = Path(str(exe_name or raw_path).strip()).name
        self._fg_exe_path = raw_path
        if self._fg_pid is not None:
            if self._fg_exe:
                self._exe_by_pid[self._fg_pid] = self._fg_exe
            if self._fg_exe_path:
                self._exe_path_by_pid[self._fg_pid] = self._fg_exe_path
        return self.evaluate(now=t)

    def record_presents(
        self,
        pid: int,
        count: int = 1,
        *,
        now: float | None = None,
        exe_name: str | None = None,
        exe_path: str | None = None,
    ) -> Foreground3DState:
        t = self._clock() if now is None else float(now)
        pid_i = int(pid)
        if pid_i > 0 and count > 0:
            if exe_name:
                self._exe_by_pid[pid_i] = Path(str(exe_name).strip()).name
            if exe_path and str(exe_path).strip():
                self._exe_path_by_pid[pid_i] = str(exe_path).strip()
            dq = self._presents_by_pid.get(pid_i)
            if dq is None:
                dq = deque()
                self._presents_by_pid[pid_i] = dq
            # Cap stored entries per PID to keep memory O(1) even at 1000+ FPS
            cap = max(self._min_presents * 4, 64)
            add_n = min(int(count), cap)
            for _ in range(add_n):
                dq.append(t)
            while len(dq) > cap:
                dq.popleft()
            self._prune_pid_presents(pid_i, t)
        return self.evaluate(now=t)

    def evaluate(self, *, now: float | None = None) -> Foreground3DState:
        t = self._clock() if now is None else float(now)
        fg_pid = self._fg_pid
        fg_exe = self._fg_exe or (self._exe_by_pid.get(fg_pid, "") if fg_pid is not None else "")
        fg_exe_path = self._fg_exe_path or (self._exe_path_by_pid.get(fg_pid, "") if fg_pid is not None else "")

        fg_presents = self._prune_pid_presents(fg_pid, t) if fg_pid is not None else 0
        fg_allowed = fg_pid is not None and not self.is_denylisted(fg_pid, fg_exe)
        fg_qualifies = fg_allowed and fg_presents >= self._min_presents

        if fg_qualifies:
            self._active_3d = True
            self._active_pid = fg_pid
            self._active_exe = fg_exe
            self._active_exe_path = fg_exe_path
            self._lost_since = None
            return Foreground3DState(
                is_3d_app_focused=True,
                active_pid=self._active_pid,
                active_exe=self._active_exe,
                foreground_pid=fg_pid,
                foreground_exe=fg_exe,
                presents_in_window=fg_presents,
                debouncing_hide=False,
                active_exe_path=self._active_exe_path,
                foreground_exe_path=fg_exe_path,
            )

        if self._active_3d:
            if self._lost_since is None:
                self._lost_since = t
            elapsed_lost = t - self._lost_since
            if elapsed_lost < self._hide_debounce_s:
                return Foreground3DState(
                    is_3d_app_focused=True,
                    active_pid=self._active_pid,
                    active_exe=self._active_exe,
                    foreground_pid=fg_pid,
                    foreground_exe=fg_exe,
                    presents_in_window=fg_presents,
                    debouncing_hide=True,
                    active_exe_path=self._active_exe_path,
                    foreground_exe_path=fg_exe_path,
                )
            # Debounce expired -> hide
            self._active_3d = False
            self._active_pid = None
            self._active_exe = ""
            self._active_exe_path = ""
            self._lost_since = None

        return Foreground3DState(
            is_3d_app_focused=False,
            active_pid=None,
            active_exe="",
            foreground_pid=fg_pid,
            foreground_exe=fg_exe,
            presents_in_window=fg_presents,
            debouncing_hide=False,
            active_exe_path="",
            foreground_exe_path=fg_exe_path,
        )

    def reset(self) -> None:
        self._fg_pid = None
        self._fg_exe = ""
        self._fg_exe_path = ""
        self._presents_by_pid.clear()
        self._exe_by_pid.clear()
        self._exe_path_by_pid.clear()
        self._active_3d = False
        self._active_pid = None
        self._active_exe = ""
        self._active_exe_path = ""
        self._lost_since = None


# ---------------------------------------------------------------------------
# Median-Centered Y-Axis Auto-Scaling & Clipped-Peak Detection
# ---------------------------------------------------------------------------

DEFAULT_Y_MAX_FALLBACK_MS = 16.67


def compute_target_y_max(
    display_med_ms: float | None,
    present_med_ms: float | None,
    *,
    display_p95_ms: float | None = None,
    present_p95_ms: float | None = None,
    min_y_max_ms: float = 4.0,
    fg_split_ratio: float = 1.15,
    fg_present_headroom: float = 1.35,
) -> float:
    """Resolve the steady-state linear Y-axis ceiling from rolling medians + P95 envelope.

    - Steady native locked gameplay (`P95 ≈ median`): `2.0 * display_med_ms` keeps the trace
      at exact 50% vertical height.
    - Frame Gen / MFG sawtooth pacing: `max(2.0 * display_med, 1.35 * display_p95, 1.35 * present_p95)`
      gives multimodal FG X3–X6 base frames clean headroom so the top edge never turns into a
      solid clip bar while true outliers still clip visibly.
    - Outlier hitches (raw bucket maxes) are NEVER used as inputs here.
    """
    d_med = (
        float(display_med_ms)
        if (display_med_ms is not None and math.isfinite(float(display_med_ms)) and float(display_med_ms) > 0.0)
        else None
    )
    p_med = (
        float(present_med_ms)
        if (present_med_ms is not None and math.isfinite(float(present_med_ms)) and float(present_med_ms) > 0.0)
        else None
    )
    d_p95 = (
        float(display_p95_ms)
        if (display_p95_ms is not None and math.isfinite(float(display_p95_ms)) and float(display_p95_ms) > 0.0)
        else None
    )
    p_p95 = (
        float(present_p95_ms)
        if (present_p95_ms is not None and math.isfinite(float(present_p95_ms)) and float(present_p95_ms) > 0.0)
        else None
    )

    if d_med is not None:
        base = 2.0 * d_med
        if p_med is not None and p_med > d_med * float(fg_split_ratio):
            target = max(base, float(fg_present_headroom) * p_med)
        else:
            target = base
    elif p_med is not None:
        target = 2.0 * p_med
    else:
        target = DEFAULT_Y_MAX_FALLBACK_MS

    headroom = float(fg_present_headroom)
    if d_p95 is not None:
        target = max(target, headroom * d_p95)
    if p_p95 is not None:
        target = max(target, headroom * p_p95)

    return max(float(target), float(min_y_max_ms))


class SmoothYScaleTracker:
    """Time-constant EMA smoother for `y_max_ms` with instant startup/reset and label deadband."""

    def __init__(
        self,
        *,
        tau_s: float = 1.2,
        deadband_ratio: float = 0.015,
        min_y_max_ms: float = 4.0,
    ) -> None:
        self.tau_s = max(0.05, float(tau_s))
        self.deadband_ratio = max(0.0, float(deadband_ratio))
        self.min_y_max_ms = max(0.5, float(min_y_max_ms))
        self._y_max_ms: float | None = None
        self._last_ts_s: float | None = None

    @property
    def value(self) -> float | None:
        return self._y_max_ms

    def reset(self) -> None:
        self._y_max_ms = None
        self._last_ts_s = None

    def update(
        self,
        target_y_max_ms: float,
        *,
        now_s: float | None = None,
        dt_s: float | None = None,
    ) -> float:
        raw_t = float(target_y_max_ms)
        target = max(raw_t if (math.isfinite(raw_t) and raw_t > 0.0) else DEFAULT_Y_MAX_FALLBACK_MS, self.min_y_max_ms)

        if self._y_max_ms is None:
            self._y_max_ms = target
            if now_s is not None:
                self._last_ts_s = float(now_s)
            return self._y_max_ms

        if dt_s is not None:
            dt = max(0.0, float(dt_s))
        elif now_s is not None and self._last_ts_s is not None:
            dt = max(0.0, float(now_s) - self._last_ts_s)
        else:
            dt = 0.125

        if now_s is not None:
            self._last_ts_s = float(now_s)

        # Micro-jitter deadband keeps right-hand axis labels rock steady during locked-FPS play
        if abs(target - self._y_max_ms) / max(self._y_max_ms, 1e-6) < self.deadband_ratio:
            return self._y_max_ms

        if dt <= 0.0:
            return self._y_max_ms

        alpha = 1.0 - math.exp(-dt / self.tau_s)
        self._y_max_ms = self._y_max_ms + alpha * (target - self._y_max_ms)
        return self._y_max_ms


def compute_visible_clipped_peak(
    d_max: Iterable[float],
    p_max: Iterable[float],
    y_max_ms: float,
) -> tuple[float | None, str | None]:
    """Scan active visible buckets for spikes strictly exceeding `y_max_ms`.

    Returns `(clipped_peak_ms, clipped_peak_source)` where `clipped_peak_source` is:
    - `"display"` if any visible `display_max > y_max_ms` (prioritizing on-screen hitches),
    - `"present"` if only `present_max > y_max_ms`,
    - `None` if zero visible buckets exceed `y_max_ms`.
    """
    ceil_ms = float(y_max_ms)
    disp_peak: float | None = None
    for v in d_max:
        fv = float(v)
        if math.isfinite(fv) and fv > ceil_ms:
            if disp_peak is None or fv > disp_peak:
                disp_peak = fv

    pres_peak: float | None = None
    for v in p_max:
        fv = float(v)
        if math.isfinite(fv) and fv > ceil_ms:
            if pres_peak is None or fv > pres_peak:
                pres_peak = fv

    if disp_peak is None and pres_peak is None:
        return None, None

    overall = max(v for v in (disp_peak, pres_peak) if v is not None)
    source = "display" if disp_peak is not None else "present"
    return round(overall, 2), source


# ---------------------------------------------------------------------------
# Min/Max Time-Bucketed Frametime Ring Buffer
# ---------------------------------------------------------------------------


@dataclass
class _TimeBucket:
    bucket_idx: int = -1
    present_min: float = 0.0
    present_max: float = 0.0
    display_min: float = 0.0
    display_max: float = 0.0
    pso_count: int = 0
    pso_ms: float = 0.0

    def clear(self, idx: int = -1) -> None:
        self.bucket_idx = idx
        self.present_min = 0.0
        self.present_max = 0.0
        self.display_min = 0.0
        self.display_max = 0.0
        self.pso_count = 0
        self.pso_ms = 0.0

    def update(
        self,
        present_ms: float | None,
        display_ms: float | None,
        pso_count: int = 0,
        pso_ms: float = 0.0,
    ) -> None:
        if present_ms is not None and math.isfinite(present_ms) and present_ms > 0.0:
            if self.present_min <= 0.0 or present_ms < self.present_min:
                self.present_min = present_ms
            if present_ms > self.present_max:
                self.present_max = present_ms
        if display_ms is not None and math.isfinite(display_ms) and display_ms > 0.0:
            if self.display_min <= 0.0 or display_ms < self.display_min:
                self.display_min = display_ms
            if display_ms > self.display_max:
                self.display_max = display_ms
        if pso_count > 0:
            self.pso_count += int(pso_count)
        if math.isfinite(pso_ms) and pso_ms > 0.0:
            self.pso_ms += float(pso_ms)


class LiveFrametimeRingBuffer:
    """Fixed rolling min/max time-bucketed frametime ring buffer + 1-second summary metrics.

    Default window: 6.0 s divided into 240 buckets (25 ms per bucket = 40 buckets/sec).
    Every bucket preserves exact `min` and `max` for both Present and Display frametimes
    so narrow single-frame hitches are never smoothed out even at 400-500+ FPS.
    """

    def __init__(
        self,
        *,
        window_s: float = 6.0,
        bucket_count: int = 240,
        summary_window_s: float = 1.0,
        emit_interval_s: float = 0.125,  # 8 Hz cap
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.window_s = max(0.5, float(window_s))
        self.bucket_count = max(16, int(bucket_count))
        self.bucket_s = self.window_s / float(self.bucket_count)
        self.summary_window_s = max(0.25, float(summary_window_s))
        self.p95_window_s = max(self.summary_window_s, min(self.window_s, 3.0))
        self.emit_interval_s = max(0.05, float(emit_interval_s))
        self._clock = clock or time.monotonic

        self._buckets: list[_TimeBucket] = [_TimeBucket() for _ in range(self.bucket_count)]
        self._head_bucket_idx: int | None = None
        self._rollback_streak: int = 0
        self._tracked_pid: int | None = None
        self._tracked_exe: str = ""
        self._last_emit_ts: float = -1e9
        self._y_scale = SmoothYScaleTracker()

        # Rolling 1-second raw sample tuples: (ts_s, present_ms, display_ms, pc_lat_ms, present_mode)
        self._recent: deque[tuple[float, float | None, float | None, float | None, str | None]] = deque()
        # Rolling steady-state P95 sample tuples (~3 s window): (ts_s, present_ms, display_ms)
        self._p95_recent: deque[tuple[float, float | None, float | None]] = deque()

    @property
    def tracked_pid(self) -> int | None:
        return self._tracked_pid

    @property
    def tracked_exe(self) -> str:
        return self._tracked_exe

    def reset(self, *, pid: int | None = None, exe_name: str = "") -> None:
        for b in self._buckets:
            b.clear(-1)
        self._head_bucket_idx = None
        self._rollback_streak = 0
        self._recent.clear()
        self._p95_recent.clear()
        self._y_scale.reset()
        self._tracked_pid = int(pid) if (pid is not None and int(pid) > 0) else None
        self._tracked_exe = Path(str(exe_name or "").strip()).name
        self._last_emit_ts = -1e9

    def _advance_head_to(self, target_idx: int) -> None:
        if self._head_bucket_idx is None:
            self._head_bucket_idx = target_idx
            self._buckets[target_idx % self.bucket_count].clear(target_idx)
            return
        if target_idx <= self._head_bucket_idx:
            return
        delta = target_idx - self._head_bucket_idx
        if delta >= self.bucket_count:
            for b in self._buckets:
                b.clear(-1)
        else:
            for idx in range(self._head_bucket_idx + 1, target_idx + 1):
                self._buckets[idx % self.bucket_count].clear(idx)
        self._head_bucket_idx = target_idx

    def _prune_recent(self, now_s: float) -> None:
        cutoff = now_s - self.summary_window_s
        while self._recent and self._recent[0][0] < cutoff:
            self._recent.popleft()
        p95_cutoff = now_s - self.p95_window_s
        while self._p95_recent and self._p95_recent[0][0] < p95_cutoff:
            self._p95_recent.popleft()

    def push_frame(
        self,
        *,
        pid: int | None = None,
        exe_name: str = "",
        ts_s: float | None = None,
        present_ms: float | None = None,
        display_ms: float | None = None,
        pc_latency_ms: float | None = None,
        present_mode: str | None = None,
        pso_compile_count: int = 0,
        pso_compile_ms: float = 0.0,
    ) -> None:
        """Ingest one PresentMon frame sample strictly in memory."""
        if pid is not None and int(pid) > 0:
            pid_i = int(pid)
            if self._tracked_pid is not None and pid_i != self._tracked_pid:
                self.reset(pid=pid_i, exe_name=exe_name)
            elif self._tracked_pid is None:
                self._tracked_pid = pid_i
                if exe_name:
                    self._tracked_exe = Path(str(exe_name).strip()).name
            elif exe_name and not self._tracked_exe:
                self._tracked_exe = Path(str(exe_name).strip()).name

        t = self._clock() if ts_s is None else float(ts_s)
        p_val = float(present_ms) if (present_ms is not None and math.isfinite(float(present_ms)) and float(present_ms) > 0.0) else None
        d_val = float(display_ms) if (display_ms is not None and math.isfinite(float(display_ms)) and float(display_ms) > 0.0) else None
        pc_val = float(pc_latency_ms) if (pc_latency_ms is not None and math.isfinite(float(pc_latency_ms)) and float(pc_latency_ms) > 0.0) else None
        pm_val = str(present_mode).strip() if present_mode else None
        pso_cnt = max(0, int(pso_compile_count or 0))
        pso_t = float(pso_compile_ms) if (pso_compile_ms is not None and math.isfinite(float(pso_compile_ms)) and float(pso_compile_ms) > 0.0) else 0.0

        if p_val is None and d_val is None and pso_cnt == 0:
            return

        b_idx = int(math.floor(t / self.bucket_s))
        if self._head_bucket_idx is not None and b_idx < (self._head_bucket_idx - self.bucket_count + 1):
            # A single frame older than the rolling window may be an out-of-order ETW packet;
            # 2+ consecutive frames behind the entire window indicate a PresentMon QPC epoch reset
            # (e.g. after swapchain teardown / re-tracking the same PID). Reset timeline cleanly.
            self._rollback_streak += 1
            if self._rollback_streak < 2:
                return
            keep_pid = self._tracked_pid
            keep_exe = self._tracked_exe
            self.reset(pid=keep_pid, exe_name=keep_exe)
        else:
            self._rollback_streak = 0

        self._advance_head_to(b_idx)
        slot = self._buckets[b_idx % self.bucket_count]
        if slot.bucket_idx != b_idx:
            slot.clear(b_idx)
        slot.update(p_val, d_val, pso_count=pso_cnt, pso_ms=pso_t)

        self._recent.append((t, p_val, d_val, pc_val, pm_val))
        # Guard against unbounded memory at extreme FPS (>2000 FPS)
        while len(self._recent) > 4000:
            self._recent.popleft()
        if p_val is not None or d_val is not None:
            self._p95_recent.append((t, p_val, d_val))
            while len(self._p95_recent) > 4000:
                self._p95_recent.popleft()
        self._prune_recent(t)

    def should_emit(self, *, now: float | None = None) -> bool:
        t = self._clock() if now is None else float(now)
        return (t - self._last_emit_ts) >= self.emit_interval_s

    def mark_emitted(self, *, now: float | None = None) -> None:
        self._last_emit_ts = self._clock() if now is None else float(now)

    def summary(self, *, now_s: float | None = None) -> dict[str, Any]:
        """Compute rolling 1-second summary metrics using harmonic FPS and exact percentiles."""
        if now_s is not None:
            self._prune_recent(float(now_s))

        pres_vals: list[float] = []
        disp_vals: list[float] = []
        pc_vals: list[float] = []
        pm_counts: Counter[str] = Counter()

        for _ts, pv, dv, pcv, pmv in self._recent:
            if pv is not None:
                pres_vals.append(pv)
            if dv is not None:
                disp_vals.append(dv)
            if pcv is not None:
                pc_vals.append(pcv)
            if pmv:
                pm_counts[pmv] += 1

        disp_fps_raw = compute_metric_from_frametimes(disp_vals, "pm_fps_display") if disp_vals else math.nan
        pres_fps_raw = compute_metric_from_frametimes(pres_vals, "pm_fps_present") if pres_vals else math.nan
        disp_fps = float(disp_fps_raw) if math.isfinite(disp_fps_raw) else None
        pres_fps = float(pres_fps_raw) if math.isfinite(pres_fps_raw) else None
        disp_ft_avg = (sum(disp_vals) / float(len(disp_vals))) if disp_vals else None
        disp_ft_med = float(statistics.median(disp_vals)) if disp_vals else None
        pres_ft_avg = (sum(pres_vals) / float(len(pres_vals))) if pres_vals else None
        pres_ft_med = float(statistics.median(pres_vals)) if pres_vals else None

        # Steady-state P95 across the ~3 s rolling window (require >= 20 frames so a single startup spike never becomes P95)
        def _pct95(seq: list[float]) -> float | None:
            if len(seq) < 20:
                return None
            ordered_s = sorted(seq)
            p_idx = min(len(ordered_s) - 1, max(0, int(math.ceil(0.95 * len(ordered_s))) - 1))
            return float(ordered_s[p_idx])

        p95_disp_vals = [dv for _t, _pv, dv in self._p95_recent if dv is not None] or disp_vals
        p95_pres_vals = [pv for _t, pv, _dv in self._p95_recent if pv is not None] or pres_vals
        disp_ft_p95 = _pct95(p95_disp_vals)
        pres_ft_p95 = _pct95(p95_pres_vals)

        p99_source = disp_vals if disp_vals else pres_vals
        p99_ft: float | None = None
        if p99_source:
            ordered = sorted(p99_source)
            idx = min(len(ordered) - 1, max(0, int(math.ceil(0.99 * len(ordered))) - 1))
            p99_ft = float(ordered[idx])

        pc_lat_ms = float(statistics.median(pc_vals)) if pc_vals else None
        dom_pm = pm_counts.most_common(1)[0][0] if pm_counts else None
        pm_cls = classify_present_mode(dom_pm)

        # Highlight Present vs Display split clearly when Frame Gen / external FG multiplies displayed rate
        fg_split = False
        if disp_fps is not None and pres_fps is not None and pres_fps > 0.0:
            rel_diff = abs(disp_fps - pres_fps) / max(pres_fps, disp_fps, 1.0)
            fg_split = rel_diff >= 0.15

        # Rolling visible-window (6.0 s) 3-tier shader PSO classification (auto-clears when scrolled off)
        ordered_buckets: list[dict[str, Any]] = []
        if self._head_bucket_idx is not None:
            min_idx = self._head_bucket_idx - self.bucket_count + 1
            for idx in range(min_idx, self._head_bucket_idx + 1):
                b = self._buckets[idx % self.bucket_count]
                if b.bucket_idx == idx:
                    ordered_buckets.append(
                        {
                            "display_max": b.display_max,
                            "present_max": b.present_max,
                            "pso_count": b.pso_count,
                            "pso_ms": b.pso_ms,
                        }
                    )
                else:
                    ordered_buckets.append(
                        {"display_max": 0.0, "present_max": 0.0, "pso_count": 0, "pso_ms": 0.0}
                    )

        pso_cls = classify_live_pso_window(
            ordered_buckets,
            display_med_ms=disp_ft_med,
            present_med_ms=pres_ft_med,
            display_p95_ms=disp_ft_p95,
            present_p95_ms=pres_ft_p95,
            window_duration_s=self.window_s,
        )
        pso_banner_txt = format_live_pso_banner_text(pso_cls)

        return {
            "pid": self._tracked_pid,
            "exe": self._tracked_exe,
            "sample_count": len(self._recent),
            "display_fps": disp_fps,
            "present_fps": pres_fps,
            "display_ft_avg": disp_ft_avg,
            "display_ft_med": disp_ft_med,
            "display_ft_p95": disp_ft_p95,
            "present_ft_avg": pres_ft_avg,
            "present_ft_med": pres_ft_med,
            "present_ft_p95": pres_ft_p95,
            "p99_ft": p99_ft,
            "pc_latency_ms": pc_lat_ms,
            "present_mode": dom_pm,
            "present_mode_short": pm_cls["short_label"],
            "present_mode_status": pm_cls["status"],
            "frame_gen_split": fg_split,
            "pso_compile_count": pso_cls["raw_pso_count"],
            "pso_compile_ms": pso_cls["raw_pso_ms"],
            "pso_severity": pso_cls["severity"],
            "pso_banner_text": pso_banner_txt,
            "pso_stall_count": pso_cls["stall_count"],
            "pso_stall_buckets": pso_cls["stall_bucket_indices"],
            "pso_warmup_count": pso_cls["warmup_count"],
            "pso_warmup_ms": pso_cls["warmup_ms"],
            "pso_worst_ft_ms": pso_cls["worst_stall_ft_ms"],
        }

    def snapshot_graph_payload(
        self,
        *,
        now_s: float | None = None,
        frozen: bool = False,
    ) -> dict[str, Any]:
        """Serialize ordered oldest-to-newest min/max bucket arrays for compact overlay IPC."""
        if now_s is not None and self._head_bucket_idx is not None:
            now_idx = int(math.floor(float(now_s) / self.bucket_s))
            if now_idx > self._head_bucket_idx:
                self._advance_head_to(now_idx)

        n = self.bucket_count
        p_min = [0.0] * n
        p_max = [0.0] * n
        d_min = [0.0] * n
        d_max = [0.0] * n

        if self._head_bucket_idx is not None:
            start_idx = self._head_bucket_idx - n + 1
            for out_i in range(n):
                want_idx = start_idx + out_i
                b = self._buckets[want_idx % n]
                if b.bucket_idx == want_idx:
                    if b.present_max > 0.0:
                        p_min[out_i] = round(b.present_min, 2)
                        p_max[out_i] = round(b.present_max, 2)
                    if b.display_max > 0.0:
                        d_min[out_i] = round(b.display_min, 2)
                        d_max[out_i] = round(b.display_max, 2)

        summ = self.summary(now_s=now_s)
        ref_ms = summ.get("display_ft_med") or summ.get("display_ft_avg") or summ.get("present_ft_med") or summ.get("present_ft_avg") or 0.0
        ref_lbl = f"med {float(ref_ms):.1f} ms" if ref_ms and float(ref_ms) > 0.0 else ""

        if frozen and self._y_scale.value is not None:
            y_max_ms = float(self._y_scale.value)
        else:
            target_y_max = compute_target_y_max(
                summ.get("display_ft_med"),
                summ.get("present_ft_med"),
                display_p95_ms=summ.get("display_ft_p95"),
                present_p95_ms=summ.get("present_ft_p95"),
            )
            scale_ts = float(now_s) if now_s is not None else float(self._clock())
            y_max_ms = self._y_scale.update(target_y_max, now_s=scale_ts)

        y_max_rounded = round(y_max_ms, 2)
        y_mid_rounded = round(y_max_ms * 0.5, 2)
        clipped_peak_ms, clipped_peak_source = compute_visible_clipped_peak(d_max, p_max, y_max_ms)
        stall_buckets = [int(i) for i in (summ.get("pso_stall_buckets") or ()) if 0 <= int(i) < n]
        clipped_peak_is_pso = False
        if stall_buckets and clipped_peak_ms is not None:
            for b_i in stall_buckets:
                if d_max[b_i] > y_max_ms or p_max[b_i] > y_max_ms:
                    clipped_peak_is_pso = True
                    break

        return {
            "enabled": True,
            "frozen": bool(frozen),
            "window_s": round(self.window_s, 2),
            "buckets": n,
            "ref_ms": round(float(ref_ms), 2) if ref_ms else 0.0,
            "ref_label": ref_lbl,
            "y_max_ms": y_max_rounded,
            "y_mid_ms": y_mid_rounded,
            "clipped_peak_ms": clipped_peak_ms,
            "clipped_peak_source": clipped_peak_source,
            "clipped_peak_is_pso": clipped_peak_is_pso,
            "pso_stall_buckets": stall_buckets,
            "p_min": p_min,
            "p_max": p_max,
            "d_min": d_min,
            "d_max": d_max,
        }


# ---------------------------------------------------------------------------
# Win32 Foreground Window Helper (Lightweight ~4-5 Hz Poll)
# ---------------------------------------------------------------------------


def query_exe_path_for_pid(pid: int | None) -> str:
    """Resolve full executable image path for a Windows PID (fail-soft, returns `""` on failure)."""
    if sys.platform != "win32" or pid is None or int(pid) <= 0:
        return ""
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=False)
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ""
        try:
            buf_len = wintypes.DWORD(1024)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            ok = kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len))
            return str(buf.value or "") if ok else ""
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return ""


def query_foreground_pid_exe_and_path() -> tuple[int | None, str, str]:
    """Query the active foreground window's `(pid, exe_basename, full_exe_path)` via Win32 ctypes."""
    if sys.platform != "win32":
        return None, "", ""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=False)
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None, "", ""
        pid_val = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
        pid = int(pid_val.value)
        if pid <= 0:
            return None, "", ""

        full_path = query_exe_path_for_pid(pid)
        if full_path:
            return pid, Path(full_path).name, full_path
        return pid, "", ""
    except Exception:
        return None, "", ""


def query_foreground_pid_and_exe() -> tuple[int | None, str]:
    """Query the active foreground window's `(pid, exe_basename)` via Win32 ctypes (fail-soft)."""
    pid, exe, _path = query_foreground_pid_exe_and_path()
    return pid, exe


# ---------------------------------------------------------------------------
# Passive In-Memory PresentMon Service SDK Consumer (PresentMonAPI2Loader.dll)
# ---------------------------------------------------------------------------

# Verified against PresentMonAPI2Loader.dll (Intel PresentMon API v3.4.0)
_PM_STATUS_SUCCESS = 0
_PM_METRIC_SWAP_CHAIN_ADDRESS = 1
_PM_METRIC_DROPPED_FRAMES = 16
_PM_METRIC_PRESENT_MODE = 20
_PM_METRIC_CLICK_TO_PHOTON_LATENCY = 25
_PM_METRIC_PRESENT_START_TIME = 76
_PM_METRIC_BETWEEN_PRESENTS = 78
_PM_METRIC_BETWEEN_DISPLAY_CHANGE = 80
_PM_METRIC_PC_LATENCY = 84
_PM_METRIC_PSO_COMPILE_COUNT = 89
_PM_METRIC_PSO_COMPILE_TIME = 90
_PM_STAT_NONE = 0

_PM_PRESENT_MODE_NAMES: dict[int, str] = {
    0: "Unknown",
    1: "Hardware: Legacy Flip",
    2: "Hardware: Legacy Copy to Front Buffer",
    3: "Hardware: Independent Flip",
    4: "Composed: Flip",
    5: "Composed: Copy with GPU GDI",
    6: "Composed: Copy with CPU GDI",
    8: "Hardware Composed: Independent Flip",
}


class _PresentMonSDKClient:
    """Thin ctypes wrapper around Intel PresentMonAPI2Loader.dll for passive in-memory frame streaming."""

    def __init__(self, dll_path: Path, *, etw_flush_ms: int = 33) -> None:
        import ctypes

        self._ctypes = ctypes
        self._dll_path = Path(dll_path)
        self._etw_flush_ms = max(10, min(100, int(etw_flush_ms)))
        self._dll: Any = None
        self._session: Any = None
        self._frame_query: Any = None
        self._blob_size: int = 0
        self._offsets: dict[int, int] = {}
        self._tracked_pid: int | None = None
        self._blob_buf: Any = None
        self._max_batch = 256
        self._last_consume_status: int = _PM_STATUS_SUCCESS

    @property
    def last_consume_status(self) -> int:
        return self._last_consume_status

    def retrack_current_pid(self) -> bool:
        """Explicitly cycle pmStopTrackingProcess -> pmStartTrackingProcess for the active PID."""
        if not self.is_open or self._tracked_pid is None:
            return False
        pid_i = int(self._tracked_pid)
        try:
            self._dll.pmStopTrackingProcess(self._session, pid_i)
        except Exception:
            pass
        self._tracked_pid = None
        try:
            st = int(self._dll.pmStartTrackingProcess(self._session, pid_i))
            if st == _PM_STATUS_SUCCESS:
                self._tracked_pid = pid_i
                self._last_consume_status = _PM_STATUS_SUCCESS
                return True
        except Exception:
            return False
        return False

    def set_etw_flush_period_ms(self, flush_ms: int) -> None:
        clamped = max(10, min(100, int(flush_ms)))
        self._etw_flush_ms = clamped
        if self._dll is not None and self._session is not None and hasattr(self._dll, "pmSetEtwFlushPeriod"):
            try:
                self._dll.pmSetEtwFlushPeriod(self._session, clamped)
            except Exception:
                pass

    @property
    def is_open(self) -> bool:
        return self._session is not None and self._frame_query is not None

    @property
    def tracked_pid(self) -> int | None:
        return self._tracked_pid

    def open(self) -> bool:
        if self.is_open:
            return True
        if sys.platform != "win32" or not self._dll_path.is_file():
            return False

        ctypes = self._ctypes

        class _PM_QUERY_ELEMENT(ctypes.Structure):
            _fields_ = [
                ("metric", ctypes.c_int),
                ("stat", ctypes.c_int),
                ("deviceId", ctypes.c_uint32),
                ("arrayIndex", ctypes.c_uint32),
                ("dataOffset", ctypes.c_uint64),
                ("dataSize", ctypes.c_uint64),
            ]

        try:
            dll = ctypes.CDLL(str(self._dll_path))
            dll.pmOpenSession.argtypes = (ctypes.POINTER(ctypes.c_void_p),)
            dll.pmOpenSession.restype = ctypes.c_int
            dll.pmCloseSession.argtypes = (ctypes.c_void_p,)
            dll.pmCloseSession.restype = ctypes.c_int
            dll.pmStartTrackingProcess.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
            dll.pmStartTrackingProcess.restype = ctypes.c_int
            dll.pmStopTrackingProcess.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
            dll.pmStopTrackingProcess.restype = ctypes.c_int
            dll.pmRegisterFrameQuery.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(_PM_QUERY_ELEMENT),
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint32),
            )
            dll.pmRegisterFrameQuery.restype = ctypes.c_int
            dll.pmFreeFrameQuery.argtypes = (ctypes.c_void_p,)
            dll.pmFreeFrameQuery.restype = ctypes.c_int
            dll.pmConsumeFrames.argtypes = (
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            )
            dll.pmConsumeFrames.restype = ctypes.c_int
            if hasattr(dll, "pmSetEtwFlushPeriod"):
                dll.pmSetEtwFlushPeriod.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
                dll.pmSetEtwFlushPeriod.restype = ctypes.c_int

            sess = ctypes.c_void_p()
            if int(dll.pmOpenSession(ctypes.byref(sess))) != _PM_STATUS_SUCCESS or not sess.value:
                return False

            # Request low-latency ETW buffer flushes matching the configured graph update rate
            if hasattr(dll, "pmSetEtwFlushPeriod"):
                try:
                    dll.pmSetEtwFlushPeriod(sess, int(self._etw_flush_ms))
                except Exception:
                    pass

            # Request minimal lightweight frame metrics strictly in memory
            metrics = (
                _PM_METRIC_SWAP_CHAIN_ADDRESS,
                _PM_METRIC_PRESENT_START_TIME,
                _PM_METRIC_BETWEEN_PRESENTS,
                _PM_METRIC_BETWEEN_DISPLAY_CHANGE,
                _PM_METRIC_PRESENT_MODE,
                _PM_METRIC_PC_LATENCY,
                _PM_METRIC_CLICK_TO_PHOTON_LATENCY,
                _PM_METRIC_DROPPED_FRAMES,
                _PM_METRIC_PSO_COMPILE_COUNT,
                _PM_METRIC_PSO_COMPILE_TIME,
            )
            elems = (_PM_QUERY_ELEMENT * len(metrics))(
                *(_PM_QUERY_ELEMENT(m, _PM_STAT_NONE, 0, 0, 0, 0) for m in metrics)
            )
            fq = ctypes.c_void_p()
            blob_sz = ctypes.c_uint32(0)
            st = int(dll.pmRegisterFrameQuery(sess, ctypes.byref(fq), elems, len(metrics), ctypes.byref(blob_sz)))
            if st != _PM_STATUS_SUCCESS or not fq.value or blob_sz.value <= 0:
                # Fallback without PC_LATENCY / CLICK_TO_PHOTON if older service version doesn't expose them
                core_metrics = (
                    _PM_METRIC_SWAP_CHAIN_ADDRESS,
                    _PM_METRIC_PRESENT_START_TIME,
                    _PM_METRIC_BETWEEN_PRESENTS,
                    _PM_METRIC_BETWEEN_DISPLAY_CHANGE,
                    _PM_METRIC_PRESENT_MODE,
                    _PM_METRIC_DROPPED_FRAMES,
                )
                elems = (_PM_QUERY_ELEMENT * len(core_metrics))(
                    *(_PM_QUERY_ELEMENT(m, _PM_STAT_NONE, 0, 0, 0, 0) for m in core_metrics)
                )
                st = int(
                    dll.pmRegisterFrameQuery(sess, ctypes.byref(fq), elems, len(core_metrics), ctypes.byref(blob_sz))
                )
                if st != _PM_STATUS_SUCCESS or not fq.value or blob_sz.value <= 0:
                    dll.pmCloseSession(sess)
                    return False

            self._dll = dll
            self._session = sess
            self._frame_query = fq
            self._blob_size = int(blob_sz.value)
            self._offsets = {int(e.metric): int(e.dataOffset) for e in elems}
            self._blob_buf = ctypes.create_string_buffer(self._blob_size * self._max_batch)
            self._tracked_pid = None
            return True
        except Exception:
            self.close()
            return False

    def set_tracked_pid(self, pid: int | None) -> bool:
        if not self.is_open:
            return False
        norm = int(pid) if (pid is not None and int(pid) > 0) else None
        if norm == self._tracked_pid:
            return True
        if self._tracked_pid is not None:
            try:
                self._dll.pmStopTrackingProcess(self._session, int(self._tracked_pid))
            except Exception:
                pass
            self._tracked_pid = None
        if norm is not None:
            try:
                st = int(self._dll.pmStartTrackingProcess(self._session, norm))
                if st == _PM_STATUS_SUCCESS:
                    self._tracked_pid = norm
                    return True
            except Exception:
                return False
            return False
        return True

    def consume_frames(self) -> list[tuple[Any, ...]]:
        """Consume buffered frames for the tracked PID.

        Returns list of `(ts_s, present_ms, display_ms, pc_latency_ms, present_mode_str, swapchain_addr, pso_count, pso_ms)` tuples.
        """
        if not self.is_open or self._tracked_pid is None or self._blob_buf is None:
            return []
        import struct

        ctypes = self._ctypes
        out: list[tuple[Any, ...]] = []
        off_sc = self._offsets.get(_PM_METRIC_SWAP_CHAIN_ADDRESS)
        off_ts = self._offsets.get(_PM_METRIC_PRESENT_START_TIME)
        off_pres = self._offsets.get(_PM_METRIC_BETWEEN_PRESENTS)
        off_disp = self._offsets.get(_PM_METRIC_BETWEEN_DISPLAY_CHANGE)
        off_mode = self._offsets.get(_PM_METRIC_PRESENT_MODE)
        off_pc = self._offsets.get(_PM_METRIC_PC_LATENCY)
        off_c2p = self._offsets.get(_PM_METRIC_CLICK_TO_PHOTON_LATENCY)
        off_drop = self._offsets.get(_PM_METRIC_DROPPED_FRAMES)
        off_pso_cnt = self._offsets.get(_PM_METRIC_PSO_COMPILE_COUNT)
        off_pso_ms = self._offsets.get(_PM_METRIC_PSO_COMPILE_TIME)
        stride = self._blob_size

        # Drain up to 4 batches (1024 frames) per tick to stay bounded at 500+ FPS
        self._last_consume_status = _PM_STATUS_SUCCESS
        for _ in range(4):
            num_frames = ctypes.c_uint32(self._max_batch)
            st = int(
                self._dll.pmConsumeFrames(
                    self._frame_query,
                    int(self._tracked_pid),
                    self._blob_buf,
                    ctypes.byref(num_frames),
                )
            )
            self._last_consume_status = st
            if st != _PM_STATUS_SUCCESS:
                break
            count = int(num_frames.value)
            if count <= 0:
                break
            raw_mv = memoryview(self._blob_buf).cast("B")
            for i in range(count):
                base = i * stride
                sc_addr = int(struct.unpack_from("<Q", raw_mv, base + off_sc)[0]) if off_sc is not None else None
                ts_raw = struct.unpack_from("<d", raw_mv, base + off_ts)[0] if off_ts is not None else 0.0
                pres_ms = struct.unpack_from("<d", raw_mv, base + off_pres)[0] if off_pres is not None else 0.0
                disp_ms = struct.unpack_from("<d", raw_mv, base + off_disp)[0] if off_disp is not None else 0.0
                dropped = bool(struct.unpack_from("<?", raw_mv, base + off_drop)[0]) if off_drop is not None else False
                pm_code = struct.unpack_from("<i", raw_mv, base + off_mode)[0] if off_mode is not None else 0
                pc_val = struct.unpack_from("<d", raw_mv, base + off_pc)[0] if off_pc is not None else 0.0
                if (not math.isfinite(pc_val) or pc_val <= 0.0) and off_c2p is not None:
                    c2p_val = struct.unpack_from("<d", raw_mv, base + off_c2p)[0]
                    if math.isfinite(c2p_val) and c2p_val > 0.0:
                        pc_val = c2p_val
                pso_cnt = int(struct.unpack_from("<Q", raw_mv, base + off_pso_cnt)[0]) if off_pso_cnt is not None else 0
                pso_ms_raw = struct.unpack_from("<d", raw_mv, base + off_pso_ms)[0] if off_pso_ms is not None else 0.0

                # PM_METRIC_PRESENT_START_TIME is reported by PresentMon API2 in PM_UNIT_MILLISECONDS -> convert to seconds
                ts_clean = (ts_raw / 1000.0) if (math.isfinite(ts_raw) and ts_raw > 0.0) else None
                p_clean = pres_ms if (math.isfinite(pres_ms) and pres_ms > 0.0) else None
                d_clean = disp_ms if ((not dropped) and math.isfinite(disp_ms) and disp_ms > 0.0) else None
                pc_clean = pc_val if (math.isfinite(pc_val) and pc_val > 0.0) else None
                pm_str = _PM_PRESENT_MODE_NAMES.get(pm_code)
                pso_ms_clean = pso_ms_raw if (math.isfinite(pso_ms_raw) and pso_ms_raw > 0.0) else 0.0
                out.append((ts_clean, p_clean, d_clean, pc_clean, pm_str, sc_addr if sc_addr else None, pso_cnt, pso_ms_clean))

            if count < self._max_batch:
                break
        return out

    def close(self) -> None:
        if self._dll is not None:
            if self._session is not None and self._tracked_pid is not None:
                try:
                    self._dll.pmStopTrackingProcess(self._session, int(self._tracked_pid))
                except Exception:
                    pass
            if self._frame_query is not None:
                try:
                    self._dll.pmFreeFrameQuery(self._frame_query)
                except Exception:
                    pass
            if self._session is not None:
                try:
                    self._dll.pmCloseSession(self._session)
                except Exception:
                    pass
        self._tracked_pid = None
        self._frame_query = None
        self._session = None
        self._blob_buf = None
        self._offsets = {}


class _SwapchainSelector:
    """Recency-windowed primary swapchain selector with hysteresis for runtime swapchain recreation.

    Handles both:
    - Multi-swapchain apps (ignoring low-Hz secondary/UI swapchains while the 3D swapchain is active)
    - Runtime swapchain teardown/recreation (e.g., toggling DLSS/FSR Frame Generation on/off)
      where the old proxy swapchain stops emitting and a brand-new swapchain takes over on the same PID.
    """

    def __init__(
        self,
        *,
        window_s: float = 1.0,
        stale_timeout_s: float = 0.5,
        evict_timeout_s: float = 2.0,
        dominance_ratio: float = 1.5,
        min_challenger_frames: int = 12,
        challenger_hold_s: float = 0.5,
    ) -> None:
        self._window_s = max(0.25, float(window_s))
        self._stale_timeout_s = max(0.1, float(stale_timeout_s))
        self._evict_timeout_s = max(self._window_s, float(evict_timeout_s))
        self._dominance_ratio = max(1.05, float(dominance_ratio))
        self._min_challenger_frames = max(1, int(min_challenger_frames))
        self._challenger_hold_s = max(0.0, float(challenger_hold_s))

        self._pid: int | None = None
        self._active_sc: int | None = None
        self._timestamps: dict[int, deque[float]] = {}
        self._last_seen: dict[int, float] = {}
        self._challenger_sc: int | None = None
        self._challenger_since: float | None = None

    @property
    def active_swapchain(self) -> int | None:
        return self._active_sc

    def clear(self, pid: int | None = None) -> None:
        self._pid = pid
        self._active_sc = None
        self._timestamps.clear()
        self._last_seen.clear()
        self._challenger_sc = None
        self._challenger_since = None

    def observe(self, pid: int, swapchains: Iterable[int | None], *, now: float) -> int | None:
        """Record observed swapchain addresses at `now` and return the primary swapchain (or None if single/none)."""
        if self._pid != pid:
            self.clear(pid=pid)

        for raw_sc in swapchains:
            if not raw_sc:
                continue
            sc = int(raw_sc)
            dq = self._timestamps.get(sc)
            if dq is None:
                dq = deque()
                self._timestamps[sc] = dq
            dq.append(now)
            if len(dq) > 512:
                dq.popleft()
            self._last_seen[sc] = now

        # Prune expired timestamps & evict dead swapchains
        win_cutoff = now - self._window_s
        evict_cutoff = now - self._evict_timeout_s
        for sc in list(self._timestamps.keys()):
            dq = self._timestamps[sc]
            while dq and dq[0] < win_cutoff:
                dq.popleft()
            if not dq and self._last_seen.get(sc, -1e9) < evict_cutoff:
                self._timestamps.pop(sc, None)
                self._last_seen.pop(sc, None)
                if self._active_sc == sc:
                    self._active_sc = None
                if self._challenger_sc == sc:
                    self._challenger_sc = None
                    self._challenger_since = None

        live_counts = {sc: len(dq) for sc, dq in self._timestamps.items() if len(dq) > 0}
        if not live_counts:
            return self._active_sc

        best_sc, best_cnt = max(live_counts.items(), key=lambda kv: (kv[1], self._last_seen.get(kv[0], -1e9)))

        if self._active_sc is None or self._active_sc not in self._last_seen:
            self._active_sc = best_sc
            self._challenger_sc = None
            self._challenger_since = None
        elif best_sc != self._active_sc:
            active_cnt = live_counts.get(self._active_sc, 0)
            active_age = now - self._last_seen.get(self._active_sc, -1e9)
            best_age = now - self._last_seen.get(best_sc, -1e9)
            if active_age >= self._stale_timeout_s and best_age < self._stale_timeout_s:
                # Previous primary swapchain went silent for >= stale_timeout_s (e.g., destroyed on DLSS-G toggle)
                self._active_sc = best_sc
                self._challenger_sc = None
                self._challenger_since = None
            elif (
                best_cnt >= self._min_challenger_frames
                and best_cnt >= active_cnt * self._dominance_ratio
            ):
                if self._challenger_sc != best_sc:
                    self._challenger_sc = best_sc
                    self._challenger_since = now
                elif self._challenger_since is not None and (now - self._challenger_since) >= self._challenger_hold_s:
                    self._active_sc = best_sc
                    self._challenger_sc = None
                    self._challenger_since = None
            else:
                self._challenger_sc = None
                self._challenger_since = None
        else:
            self._challenger_sc = None
            self._challenger_since = None

        return self._active_sc if len(live_counts) > 1 or self._active_sc in live_counts else None


_WATCHDOG_BACKOFF_S: tuple[float, ...] = (2.5, 6.0, 15.0)


class PassivePresentMonLiveStream:
    """Ephemeral in-memory PresentMon consumer feeding `Foreground3DTracker` + `LiveFrametimeRingBuffer`.

    - Runs ONLY while the overlay module is enabled.
    - Detaches and closes its PresentMon session immediately on `stop()` for true zero overhead.
    - Strictly in-memory: never writes SQLite rows, never touches capture CSVs, never mutates test cases.
    """

    def __init__(
        self,
        *,
        dll_path_resolver: Callable[[], Path | None],
        on_update: Callable[[Foreground3DState, bool], None] | None = None,
        foreground_query: Callable[[], tuple[int | None, str]] | None = None,
        sdk_factory: Callable[[Path], Any] | None = None,
        clock: Callable[[], float] | None = None,
        update_hz: int = DEFAULT_GRAPH_REFRESH_HZ,
        poll_interval_s: float | None = None,
        fg_poll_interval_s: float = 0.22,
        emit_interval_s: float | None = None,
    ) -> None:
        self._dll_path_resolver = dll_path_resolver
        self._on_update = on_update
        self._fg_query = foreground_query or query_foreground_pid_exe_and_path
        self._sdk_factory = sdk_factory or _PresentMonSDKClient
        self._clock = clock or time.monotonic
        eff_hz = clamp_overlay_graph_hz(update_hz)
        eff_emit = (1.0 / float(eff_hz)) if emit_interval_s is None else max(0.01, float(emit_interval_s))
        eff_poll = (
            max(0.008, min(0.03, eff_emit * 0.75))
            if poll_interval_s is None
            else max(0.008, float(poll_interval_s))
        )
        self._update_hz: int = eff_hz
        self._etw_flush_ms: int = max(10, min(50, int(round(1000.0 / float(eff_hz)))))
        self._flush_dirty: bool = False
        self._poll_interval_s = eff_poll
        self._fg_poll_interval_s = max(0.05, float(fg_poll_interval_s))

        self._lock = threading.Lock()
        self.tracker = Foreground3DTracker(clock=self._clock)
        self.ring = LiveFrametimeRingBuffer(emit_interval_s=eff_emit, clock=self._clock)
        self._last_fg_state = Foreground3DState(
            is_3d_app_focused=False,
            active_pid=None,
            active_exe="",
            foreground_pid=None,
            foreground_exe="",
            presents_in_window=0,
            debouncing_hide=False,
        )

        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._paused_push = False

    def update_hz(self) -> int:
        with self._lock:
            return self._update_hz

    def set_update_hz(self, hz: int) -> int:
        """Live-update the frametime graph refresh rate (`20..60 Hz`) without restarting the stream."""
        clamped = clamp_overlay_graph_hz(hz)
        interval_s = 1.0 / float(clamped)
        flush_ms = max(10, min(50, int(round(1000.0 / float(clamped)))))
        with self._lock:
            self._update_hz = clamped
            self._etw_flush_ms = flush_ms
            self._flush_dirty = True
            self._poll_interval_s = max(0.008, min(0.03, interval_s * 0.75))
            self.ring.emit_interval_s = interval_s
        return clamped

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def set_excluded_pids(self, pids: Iterable[int]) -> None:
        with self._lock:
            self.tracker.set_excluded_pids(pids)

    def set_push_paused(self, paused: bool) -> None:
        """Pause/resume live callback pushes (e.g. during `freeze_graph` or `auto_cloak` captures)."""
        with self._lock:
            self._paused_push = bool(paused)

    def current_state(self) -> Foreground3DState:
        with self._lock:
            return self._last_fg_state

    def snapshot_live_metrics_and_graph(self, *, frozen: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            # Render right up to the ring buffer's latest PresentMon QPC timestamp (zero clock-domain drift or trailing gaps)
            return self.ring.summary(now_s=None), self.ring.snapshot_graph_payload(now_s=None, frozen=frozen)

    def start(self) -> bool:
        with self._lock:
            if self._running and self._thread is not None and self._thread.is_alive():
                return True
            self._stop_ev.clear()
            self._running = True
            t = threading.Thread(target=self._run_loop, name="overlay-pm-live-stream", daemon=True)
            self._thread = t
            t.start()
            return True

    def stop(self, *, timeout_s: float = 1.5) -> None:
        with self._lock:
            self._stop_ev.set()
            t = self._thread
            self._thread = None
            self._running = False
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=max(0.1, float(timeout_s)))
        with self._lock:
            self.tracker.reset()
            self.ring.reset()
            self._last_fg_state = Foreground3DState(
                is_3d_app_focused=False,
                active_pid=None,
                active_exe="",
                foreground_pid=None,
                foreground_exe="",
                presents_in_window=0,
                debouncing_hide=False,
            )

    def _run_loop(self) -> None:
        sdk: Any = None
        last_open_attempt = -1e9
        last_fg_poll = -1e9
        cur_fg_pid: int | None = None
        cur_fg_exe: str = ""
        cur_fg_path: str = ""
        prev_focused_3d = False
        prev_active_pid: int | None = None
        sc_selector = _SwapchainSelector()
        wd_pid: int | None = None
        wd_had_frames = False
        wd_last_rx = 0.0
        wd_attempts = 0
        wd_next_at = 0.0

        try:
            while not self._stop_ev.is_set():
                now = self._clock()

                # 1. Poll foreground window PID (~4-5 Hz)
                if (now - last_fg_poll) >= self._fg_poll_interval_s:
                    last_fg_poll = now
                    try:
                        raw_fg = self._fg_query()
                        if isinstance(raw_fg, tuple) and len(raw_fg) >= 3:
                            cur_fg_pid, cur_fg_exe, cur_fg_path = raw_fg[0], str(raw_fg[1] or ""), str(raw_fg[2] or "")
                        elif isinstance(raw_fg, tuple) and len(raw_fg) >= 2:
                            cur_fg_pid, cur_fg_exe, cur_fg_path = raw_fg[0], str(raw_fg[1] or ""), ""
                        else:
                            cur_fg_pid, cur_fg_exe, cur_fg_path = None, "", ""
                    except Exception:
                        cur_fg_pid, cur_fg_exe, cur_fg_path = None, "", ""
                    with self._lock:
                        fg_state = self.tracker.update_foreground(
                            cur_fg_pid,
                            cur_fg_exe,
                            exe_path=cur_fg_path,
                            now=now,
                        )
                        self._last_fg_state = fg_state
                else:
                    with self._lock:
                        fg_state = self.tracker.evaluate(now=now)
                        self._last_fg_state = fg_state

                # Determine which PID (if any) warrants PresentMon tracking
                with self._lock:
                    fg_allowed = cur_fg_pid is not None and not self.tracker.is_denylisted(cur_fg_pid, cur_fg_exe)
                    paused_push_now = self._paused_push
                target_track_pid = cur_fg_pid if fg_allowed else (fg_state.active_pid if fg_state.is_3d_app_focused else None)

                if target_track_pid != wd_pid:
                    wd_pid = target_track_pid
                    wd_had_frames = False
                    wd_last_rx = now
                    wd_attempts = 0
                    wd_next_at = now + _WATCHDOG_BACKOFF_S[0]

                # 2. Lazily open PresentMon SDK session only when needed (retry every 5 s if service offline)
                if target_track_pid is not None:
                    try:
                        if sdk is None or not sdk.is_open:
                            if (now - last_open_attempt) >= 5.0:
                                last_open_attempt = now
                                dll_path = self._dll_path_resolver()
                                if dll_path is not None and Path(dll_path).is_file():
                                    cand = self._sdk_factory(Path(dll_path))
                                    with self._lock:
                                        desired_flush = self._etw_flush_ms
                                        self._flush_dirty = False
                                    if hasattr(cand, "set_etw_flush_period_ms"):
                                        cand.set_etw_flush_period_ms(desired_flush)
                                    if cand.open():
                                        sdk = cand

                        if sdk is not None and sdk.is_open:
                            with self._lock:
                                need_flush_upd = self._flush_dirty
                                desired_flush = self._etw_flush_ms
                                self._flush_dirty = False
                            if need_flush_upd and hasattr(sdk, "set_etw_flush_period_ms"):
                                sdk.set_etw_flush_period_ms(desired_flush)
                            if sdk.tracked_pid != target_track_pid:
                                sdk.set_tracked_pid(target_track_pid)
                            frames = sdk.consume_frames()
                            consume_st = getattr(sdk, "last_consume_status", _PM_STATUS_SUCCESS)
                            if consume_st != _PM_STATUS_SUCCESS:
                                # Non-success SDK status -> close & reopen session on next retry window
                                try:
                                    sdk.close()
                                except Exception:
                                    pass
                                sdk = None
                                sc_selector.clear(pid=target_track_pid)
                                last_open_attempt = now - 4.0  # retry quickly (~1 s)
                            elif frames:
                                wd_had_frames = True
                                wd_last_rx = now
                                wd_attempts = 0
                                wd_next_at = now + _WATCHDOG_BACKOFF_S[0]

                                exe_lbl = cur_fg_exe if target_track_pid == cur_fg_pid else fg_state.active_exe
                                # Recency-based dominant swapchain selection with hysteresis (handles DLSS-G teardown cleanly)
                                primary_sc = sc_selector.observe(
                                    target_track_pid,
                                    (fr[5] if len(fr) >= 6 else None for fr in frames),
                                    now=now,
                                )

                                # Compute fallback cumulative timestamps only if PresentMon QPC ts_s is unavailable
                                t_end = self._clock()
                                total_dur_s = sum(((fr[1] or fr[2] or 0.0) / 1000.0) for fr in frames)
                                fallback_cursor = t_end - total_dur_s
                                pushed_count = 0
                                with self._lock:
                                    for fr in frames:
                                        ts_s, p_ms, d_ms, pc_ms, pm_str, sc_addr = fr[:6]
                                        pso_cnt = int(fr[6]) if len(fr) >= 7 and fr[6] else 0
                                        pso_ms = float(fr[7]) if len(fr) >= 8 and fr[7] else 0.0
                                        if primary_sc is not None and sc_addr is not None and sc_addr != primary_sc:
                                            continue
                                        if ts_s is not None:
                                            eff_ts = ts_s
                                        else:
                                            fallback_cursor += (p_ms or d_ms or 0.0) / 1000.0
                                            eff_ts = fallback_cursor
                                        self.ring.push_frame(
                                            pid=target_track_pid,
                                            exe_name=exe_lbl,
                                            ts_s=eff_ts,
                                            present_ms=p_ms,
                                            display_ms=d_ms,
                                            pc_latency_ms=pc_ms,
                                            present_mode=pm_str,
                                            pso_compile_count=pso_cnt,
                                            pso_compile_ms=pso_ms,
                                        )
                                        pushed_count += 1
                                    fg_state = self.tracker.record_presents(
                                        target_track_pid,
                                        count=max(pushed_count, len(frames)),
                                        now=t_end,
                                        exe_name=exe_lbl,
                                    )
                                    self._last_fg_state = fg_state
                            elif (
                                wd_had_frames
                                and (not paused_push_now)
                                and target_track_pid == cur_fg_pid
                                and wd_attempts < len(_WATCHDOG_BACKOFF_S)
                                and now >= wd_next_at
                            ):
                                # Bounded exponential-backoff recovery when an active 3D PID stops delivering frames
                                # (e.g. Intel PresentMon swapchain-teardown desync after toggling DLSS/FSR Frame Gen)
                                sc_selector.clear(pid=target_track_pid)
                                if wd_attempts == 0 and hasattr(sdk, "retrack_current_pid"):
                                    sdk.retrack_current_pid()
                                else:
                                    try:
                                        sdk.close()
                                    except Exception:
                                        pass
                                    sdk = None
                                    last_open_attempt = -1e9
                                wd_attempts += 1
                                if wd_attempts < len(_WATCHDOG_BACKOFF_S):
                                    wd_next_at = now + _WATCHDOG_BACKOFF_S[wd_attempts]
                    except Exception:
                        # Strictly fail-soft: never let a transient SDK error kill the live stream thread
                        if sdk is not None:
                            try:
                                sdk.close()
                            except Exception:
                                pass
                            sdk = None
                else:
                    # On desktop/denylisted app with hide debounce finished -> stop tracking any PID
                    if sdk is not None and sdk.is_open and sdk.tracked_pid is not None:
                        try:
                            sdk.set_tracked_pid(None)
                        except Exception:
                            pass

                # 3. Notify CaptureManager on focus/PID transitions immediately, or at capped ~8 Hz while live
                transition = (
                    fg_state.is_3d_app_focused != prev_focused_3d
                    or fg_state.active_pid != prev_active_pid
                )
                prev_focused_3d = fg_state.is_3d_app_focused
                prev_active_pid = fg_state.active_pid

                with self._lock:
                    paused_push = self._paused_push
                    can_emit = transition or (
                        fg_state.is_3d_app_focused
                        and (not paused_push)
                        and self.ring.should_emit(now=now)
                    )
                    if can_emit and not transition:
                        self.ring.mark_emitted(now=now)

                if can_emit and self._on_update is not None:
                    try:
                        self._on_update(fg_state, transition)
                    except Exception:
                        pass

                with self._lock:
                    wait_s = self._poll_interval_s
                self._stop_ev.wait(wait_s)
        finally:
            if sdk is not None:
                try:
                    sdk.close()
                except Exception:
                    pass
            with self._lock:
                self._running = False
