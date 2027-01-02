"""Event-driven IPC client for the Native DirectComposition HUD Overlay (`backporch-overlay.exe`).

Design invariants:
- Strictly fail-soft: missing binary or subprocess errors never block or disrupt capture.
- Deduplicates identical canonical JSON payloads before writing to `stdin`.
- Immediate delivery for state transitions, OSLTT shots, and run saves; 1 Hz throttle for
  continuous PresentMon elapsed-time ticks.
- Shares Workbench pill extraction and centralized palette tokens from `ui/colors.py` and
  `analysis/invariants.py` (single source of truth).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable

from analysis.invariants import (
    evaluate_run_present_mode,
)
from analysis.pso import (
    classify_legacy_pso_summary,
    format_live_pso_banner_text,
    format_saved_pso_badge,
)
from capture._native_binary import (
    CREATE_NO_WINDOW as _CREATE_NO_WINDOW,
    compare_binary_version,
    load_release_manifest,
    query_binary_version,
)
from capture.overlay_live import (
    DEFAULT_CAPTURE_BEHAVIOR,
    DEFAULT_GRAPH_REFRESH_HZ,
    DEFAULT_VISIBILITY_MODE,
    MAX_GRAPH_REFRESH_HZ,
    MIN_GRAPH_REFRESH_HZ,
    OVERLAY_CAPTURE_BEHAVIOR_OPTIONS,
    OVERLAY_VISIBILITY_OPTIONS,
    clamp_overlay_graph_hz,
    migrate_overlay_settings,
    normalize_overlay_capture_behavior,
    normalize_overlay_visibility_mode,
    resolve_overlay_runtime_state,
)
from db import BASE_DIR
from ui.colors import (
    OVERLAY_GRAPH_COLORS,
    OVERLAY_INFO_BANNER_STYLE,
    OVERLAY_SOURCE_COLORS,
    OVERLAY_STALL_BANNER_STYLE,
    OVERLAY_STAT_COLORS,
    OVERLAY_STATUS_STYLES,
    OVERLAY_TAG_TONES_DARK,
    OVERLAY_WARNING_BANNER_STYLE,
    css_color_to_hex,
)
from ui.workbench_helpers import build_case_identity_display

OVERLAY_CORNER_OPTIONS: dict[str, str] = {
    "tl": "Top-Left",
    "tr": "Top-Right",
    "bl": "Bottom-Left",
    "br": "Bottom-Right",
}

OVERLAY_SCALE_OPTIONS: dict[float, str] = {
    0.85: "0.85x",
    1.0: "1.0x",
    1.15: "1.15x",
    1.25: "1.25x",
    1.5: "1.5x",
}

_VALID_CORNERS = frozenset(OVERLAY_CORNER_OPTIONS.keys())
_MIN_SCALE = 0.75
_MAX_SCALE = 1.75
_MAX_AUTO_RESTARTS = 3
_HEALTHY_UPTIME_RESET_S = 15.0


def load_overlay_release_manifest(repo_root: Path = BASE_DIR) -> dict[str, str] | None:
    """Read pinned native overlay release metadata from `native/overlay/release.json`."""
    raw = load_release_manifest(Path(repo_root).resolve() / "native" / "overlay" / "release.json")
    if raw is None:
        return None
    return {
        "repo": str(raw.get("repo") or "").strip(),
        "tag": str(raw.get("tag") or "").strip(),
        "asset": str(raw.get("asset") or "").strip(),
        "checksum_asset": str(raw.get("checksum_asset") or "").strip(),
    }


def expected_overlay_version(repo_root: Path = BASE_DIR) -> str | None:
    """Return expected release tag pinned in `native/overlay/release.json`, or None."""
    manifest = load_overlay_release_manifest(repo_root)
    if not manifest:
        return None
    tag = str(manifest.get("tag") or "").strip()
    return tag or None


def query_overlay_version(exe_path: Path, *, timeout_s: float = 1.5) -> str | None:
    """Query `backporch-overlay.exe --version`, cached by `(path, mtime_ns, size)`."""
    return query_binary_version(exe_path, timeout_s=timeout_s, cache_namespace="overlay")


def compare_overlay_version(
    installed: str | None,
    expected: str | None,
    *,
    exists: bool,
) -> dict[str, Any]:
    """Compare installed overlay binary version against expected manifest tag."""
    return compare_binary_version(installed, expected, exists=exists)


def clamp_overlay_scale(value: Any, *, default: float = 1.15) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(_MIN_SCALE, min(_MAX_SCALE, round(v, 2)))


def normalize_overlay_corner(value: Any, *, default: str = "tl") -> str:
    raw = str(value or "").strip().lower()
    return raw if raw in _VALID_CORNERS else default


def resolve_overlay_exe_path(repo_root: Path = BASE_DIR) -> Path | None:
    """Resolve `backporch-overlay.exe` from repo build output or bundled release locations."""
    root = Path(repo_root).resolve()
    candidates = (
        root / "native" / "overlay" / "build" / "backporch-overlay.exe",
        root / "tools" / "backporch-overlay.exe",
        root / "backporch-overlay.exe",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def check_overlay_availability(
    repo_root: Path = BASE_DIR,
    *,
    query_version: bool = True,
) -> dict[str, Any]:
    """Return availability, version status, and path for `backporch-overlay.exe`."""
    expected = expected_overlay_version(repo_root)
    exe = resolve_overlay_exe_path(repo_root)
    if exe is None:
        cmp_res = compare_overlay_version(None, expected, exists=False)
        return {
            "available": False,
            "exe_path": "",
            "reason": cmp_res["summary"],
            "installed_version": None,
            "expected_version": expected,
            "version_status": cmp_res["status"],
        }
    installed = query_overlay_version(exe) if query_version else None
    cmp_res = compare_overlay_version(installed, expected, exists=True)
    return {
        "available": True,
        "exe_path": str(exe),
        "reason": cmp_res["summary"],
        "installed_version": cmp_res["installed_version"],
        "expected_version": cmp_res["expected_version"],
        "version_status": cmp_res["status"],
    }


def list_overlay_monitors(
    repo_root: Path = BASE_DIR,
    *,
    timeout_s: float = 2.0,
) -> list[dict[str, Any]]:
    """Query connected displays via `backporch-overlay.exe --list-monitors` with safe fallback."""
    fallback = [
        {"index": 0, "name": "Primary Monitor", "width": 0, "height": 0, "dpi": 96, "primary": True}
    ]
    exe = resolve_overlay_exe_path(repo_root)
    if exe is None:
        return fallback
    try:
        proc = subprocess.run(
            [str(exe), "--list-monitors"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            creationflags=_CREATE_NO_WINDOW,
        )
        if proc.returncode != 0:
            return fallback
        parsed = json.loads((proc.stdout or "").strip() or "[]")
        if not isinstance(parsed, list) or not parsed:
            return fallback
        monitors: list[dict[str, Any]] = []
        for idx, item in enumerate(parsed):
            if not isinstance(item, dict):
                continue
            monitors.append(
                {
                    "index": int(item.get("index", idx)),
                    "name": str(item.get("name") or f"Display {idx + 1}"),
                    "width": int(item.get("width") or 0),
                    "height": int(item.get("height") or 0),
                    "dpi": int(item.get("dpi") or 96),
                    "primary": bool(item.get("primary", idx == 0)),
                }
            )
        return monitors or fallback
    except Exception:
        return fallback


def format_monitor_option_label(mon: dict[str, Any]) -> str:
    idx = int(mon.get("index") or 0)
    name = str(mon.get("name") or f"Display {idx + 1}")
    w = int(mon.get("width") or 0)
    h = int(mon.get("height") or 0)
    dpi = int(mon.get("dpi") or 96)
    res_part = f" ({w}×{h}" + (f" @ {int(round(dpi / 96.0 * 100))}%" if dpi > 0 else "") + ")" if (w > 0 and h > 0) else ""
    prim = " · Primary" if mon.get("primary") else ""
    return f"#{idx}: {name}{res_part}{prim}"


@dataclass(frozen=True)
class OverlayConfig:
    enabled: bool = False
    monitor_index: int = 0
    corner: str = "tl"
    scale: float = 1.15
    visibility_mode: str = DEFAULT_VISIBILITY_MODE
    capture_behavior: str = ""
    graph_hz: int = DEFAULT_GRAPH_REFRESH_HZ
    toggle_hotkey: str = ""

    def normalized(self) -> OverlayConfig:
        vis, cap = migrate_overlay_settings(
            {
                "overlay_visibility_mode": self.visibility_mode,
                "overlay_capture_behavior": self.capture_behavior,
            }
        )
        return OverlayConfig(
            enabled=bool(self.enabled),
            monitor_index=max(0, int(self.monitor_index)),
            corner=normalize_overlay_corner(self.corner),
            scale=clamp_overlay_scale(self.scale),
            visibility_mode=vis,
            capture_behavior=cap,
            graph_hz=clamp_overlay_graph_hz(self.graph_hz),
            toggle_hotkey=str(self.toggle_hotkey or "").strip(),
        )


@dataclass(frozen=True)
class OverlayStatus:
    enabled: bool = False
    available: bool = False
    running: bool = False
    visible: bool = False
    cloaked: bool = False
    manual_hidden: bool = False
    hud_mode: str = "off"
    active_app: str = ""
    passive_stream_active: bool = False
    draw_graph: bool = False
    exe_path: str = ""
    reason: str = ""
    installed_version: str | None = None
    expected_version: str | None = None
    version_status: str = "missing"
    restart_count: int = 0
    last_error: str | None = None


def resolve_overlay_visibility(
    *,
    enabled: bool,
    visibility_mode: str,
    is_capturing: bool,
    manual_hidden: bool = False,
    capture_behavior: str | None = None,
    is_3d_app_focused: bool = False,
    session_state: str | None = None,
    saved_grace_active: bool = False,
) -> bool:
    """Compute effective overlay visibility via the canonical orthogonal runtime state machine."""
    if not enabled or manual_hidden:
        return False
    vis, cap = migrate_overlay_settings(
        {
            "overlay_visibility_mode": visibility_mode,
            "overlay_capture_behavior": capture_behavior,
        }
    )
    eff_sess = session_state if session_state is not None else ("capturing" if is_capturing else "idle")
    rt = resolve_overlay_runtime_state(
        module_enabled=True,
        visibility_mode=vis,
        capture_behavior=cap,
        is_3d_app_focused=is_3d_app_focused,
        session_state=eff_sess,
        saved_grace_active=saved_grace_active,
    )
    return not bool(rt["cloaked"])


def build_overlay_case_title(
    tc: Mapping[str, Any] | None,
    *,
    sibling_cases: Sequence[Mapping[str, Any]] | None = None,
    identity: Mapping[str, Any] | None = None,
) -> str:
    """Build crisp Workbench-parity header title for the armed case (or Back Porch standby)."""
    if not tc:
        return "Back Porch — Standby"
    ident = (
        identity
        if isinstance(identity, Mapping) and str(identity.get("full_title") or "").strip()
        else build_case_identity_display(tc, sibling_cases, include_preset_in_title=True, dark_mode=True)
    )
    title = str(ident.get("full_title") or "").strip()
    if title:
        return title
    cid = tc.get("id")
    return f"#{int(cid)} Armed Case" if cid is not None else "Armed Case"


def build_overlay_case_pills(
    tc: Mapping[str, Any] | None,
    *,
    sibling_cases: Sequence[Mapping[str, Any]] | None = None,
    run_count: int | None = None,
    target_runs: int | None = None,
    identity: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build ordered overlay pill payloads directly from the unified ``build_case_identity_display`` model."""
    if not tc:
        return []
    ident = (
        identity
        if isinstance(identity, Mapping) and isinstance(identity.get("pills"), list)
        else build_case_identity_display(tc, sibling_cases, include_preset_in_title=True, dark_mode=True)
    )
    out: list[dict[str, Any]] = []
    for sp in ident.get("pills") or ():
        if not isinstance(sp, Mapping):
            continue
        txt = str(sp.get("text") or "").strip()
        if not txt:
            continue
        tone = str(sp.get("tone") or "ll-tag-neutral")
        fallback_tone = OVERLAY_TAG_TONES_DARK.get(tone, OVERLAY_TAG_TONES_DARK["ll-tag-neutral"])
        out.append(
            {
                "text": txt,
                "bg": str(sp.get("bg") or css_color_to_hex(fallback_tone["bg"])),
                "border": str(sp.get("border") or css_color_to_hex(fallback_tone["border"])),
                "fg": str(sp.get("fg") or css_color_to_hex(fallback_tone["fg"])),
                "category": str(sp.get("category") or "pipeline"),
                "tone": tone,
                "is_varying": bool(sp.get("is_varying")),
            }
        )

    rc = run_count if run_count is not None else tc.get("run_count")
    tr = target_runs if target_runs is not None else tc.get("target_runs_per_case")
    if rc is not None:
        rc_i = max(0, int(rc))
        tr_i = max(0, int(tr)) if tr not in (None, "") else 0
        if tr_i > 0:
            tone_k = "ll-badge-ok" if rc_i >= tr_i else "ll-tag-neutral"
            run_txt = f"Run {rc_i}/{tr_i}"
        else:
            tone_k = "ll-tag-neutral"
            run_txt = f"{rc_i} runs"
        t_pal = OVERLAY_TAG_TONES_DARK[tone_k]
        out.append(
            {
                "text": run_txt,
                "bg": css_color_to_hex(t_pal["bg"]),
                "border": css_color_to_hex(t_pal["border"]),
                "fg": css_color_to_hex(t_pal["fg"]),
                "category": "run_counter",
                "tone": tone_k,
                "is_varying": False,
            }
        )
    return out


def build_overlay_sources(
    *,
    capture_source: str,
    bridge_available: bool,
    bridge_state: str,
    osltt_connected: bool,
    osltt_state: str,
    hwinfo_enabled: bool = False,
    hwinfo_recording: bool = False,
    hwinfo_offline: bool = False,
    hwinfo_sensor_count: int = 0,
    bridge_health_state: str | None = None,
    osltt_health_state: str | None = None,
    hwinfo_health_state: str | None = None,
) -> list[dict[str, str]]:
    """Build compact inline capture source readiness indicators."""
    sources: list[dict[str, str]] = []

    b_st = str(bridge_state or "IDLE").upper()
    b_h = str(bridge_health_state or "").strip().lower()
    if b_st == "RECORDING" or b_h == "recording":
        pm_lbl, pm_clr = "Recording", OVERLAY_SOURCE_COLORS["active"]
    elif b_st == "LOCKED" or b_h == "locked":
        pm_lbl, pm_clr = "Locked", OVERLAY_SOURCE_COLORS["ok"]
    elif b_st in ("STARTING", "WAITING_PROCESS", "WAITING_FRAMES", "STOPPING"):
        pm_lbl, pm_clr = b_st.replace("_", " ").title(), OVERLAY_SOURCE_COLORS["warn"]
    elif b_st == "ERROR" or b_h == "error":
        pm_lbl, pm_clr = "Error", OVERLAY_SOURCE_COLORS["error"]
    elif b_h == "checking":
        pm_lbl, pm_clr = "Checking", OVERLAY_SOURCE_COLORS["warn"]
    elif b_h == "offline":
        pm_lbl, pm_clr = "Offline", OVERLAY_SOURCE_COLORS["error"]
    elif b_h == "ready" or (not b_h and bridge_available) or (b_h == "disabled" and bridge_available):
        pm_lbl, pm_clr = "Ready", OVERLAY_SOURCE_COLORS["ok"]
    else:
        pm_lbl, pm_clr = "Unavailable", OVERLAY_SOURCE_COLORS["muted"]
    sources.append({"label": "PM Bridge", "state": pm_lbl, "color": pm_clr})

    o_st = str(osltt_state or "DISCONNECTED").upper()
    o_h = str(osltt_health_state or "").strip().lower()
    if osltt_connected:
        if o_st == "RUNNING" or o_h == "recording":
            o_lbl, o_clr = "Capturing", OVERLAY_SOURCE_COLORS["active"]
        elif o_st == "ARMED" or o_h == "armed":
            o_lbl, o_clr = "Armed", OVERLAY_SOURCE_COLORS["warn"]
        elif o_st == "FINALIZING" or o_h == "finalizing":
            o_lbl, o_clr = "Finalizing", OVERLAY_SOURCE_COLORS["warn"]
        else:
            o_lbl, o_clr = "Ready", OVERLAY_SOURCE_COLORS["ok"]
        sources.append({"label": "OSLTT", "state": o_lbl, "color": o_clr})
    elif o_h == "error":
        sources.append({"label": "OSLTT", "state": "Error", "color": OVERLAY_SOURCE_COLORS["error"]})
    elif str(capture_source or "").upper() == "OSLTT_COMPANION":
        sources.append({"label": "OSLTT", "state": "Standby", "color": OVERLAY_SOURCE_COLORS["muted"]})

    if hwinfo_enabled:
        h_h = str(hwinfo_health_state or "").strip().lower()
        if hwinfo_recording or h_h == "recording":
            h_lbl, h_clr = "Polling", OVERLAY_SOURCE_COLORS["active"]
        elif h_h == "checking":
            h_lbl, h_clr = "Checking", OVERLAY_SOURCE_COLORS["warn"]
        elif hwinfo_offline or h_h in ("offline", "error"):
            h_lbl, h_clr = "Offline", OVERLAY_SOURCE_COLORS["error"]
        elif h_h == "ready" or not h_h:
            if hwinfo_sensor_count > 0:
                h_lbl, h_clr = "Ready", OVERLAY_SOURCE_COLORS["ok"]
            else:
                h_lbl, h_clr = "0 sensors", OVERLAY_SOURCE_COLORS["warn"]
        else:
            h_lbl, h_clr = "Offline", OVERLAY_SOURCE_COLORS["error"]
        sources.append({"label": "HWiNFO", "state": h_lbl, "color": h_clr})

    return sources


def build_setup_change_warning_banner(transition_label: str | None) -> dict[str, str] | None:
    """Return a styled amber warning banner dict for a split-plot setup change (uses existing overlay-v1 warning slot)."""
    txt = str(transition_label or "").strip()
    if not txt:
        return None
    pretty = txt.replace(" -> ", " \u2192 ")
    return {
        "text": f"SETUP CHANGE \u00b7 {pretty}",
        "bg": OVERLAY_WARNING_BANNER_STYLE["bg"],
        "border": OVERLAY_WARNING_BANNER_STYLE["border"],
        "fg": OVERLAY_WARNING_BANNER_STYLE["fg"],
    }


def build_hw_tuning_mismatch_banner(verification: dict[str, Any] | None) -> dict[str, str] | None:
    """Return a styled amber warning banner dict when live hardware diverges from the armed case's tuning profile."""
    if not isinstance(verification, dict) or verification.get("status") != "mismatch":
        return None
    summary = str(verification.get("summary") or "").strip()
    if not summary:
        return None
    if len(summary) > 110:
        summary = summary[:107].rstrip() + "..."
    return {
        "text": f"HW TUNING MISMATCH \u00b7 {summary}",
        "bg": OVERLAY_WARNING_BANNER_STYLE["bg"],
        "border": OVERLAY_WARNING_BANNER_STYLE["border"],
        "fg": OVERLAY_WARNING_BANNER_STYLE["fg"],
    }


def build_mpo_warning_banner(
    dominant_mode: str | None,
    present_mode_counts: dict[str, int] | None = None,
    *,
    mixed_warn_threshold: float = 0.05,
) -> dict[str, str] | None:
    """Return a styled amber warning banner dict if PresentMode fell back out of hardware flip, else None."""
    ev = evaluate_run_present_mode(
        dominant_mode,
        present_mode_counts,
        mixed_warn_threshold=mixed_warn_threshold,
    )
    if ev["status"] != "warn" or not ev.get("warning_text"):
        return None
    return {
        "text": str(ev["warning_text"]),
        "bg": OVERLAY_WARNING_BANNER_STYLE["bg"],
        "border": OVERLAY_WARNING_BANNER_STYLE["border"],
        "fg": OVERLAY_WARNING_BANNER_STYLE["fg"],
    }


def build_pso_warning_banner(
    pso_count: int | None = None,
    pso_ms: float | None = None,
    *,
    live: bool = False,
    pso_result: Mapping[str, Any] | None = None,
) -> dict[str, str] | None:
    """Return a 3-tier styled overlay banner dict (`none` -> None, `warmup` -> blue info, `stall` -> amber/red)."""
    if isinstance(pso_result, Mapping):
        sev = str(
            pso_result.get("pso_severity")
            or pso_result.get("severity")
            or "none"
        ).strip().lower()
        if sev not in ("warmup", "stall"):
            return None
        if live:
            txt = str(pso_result.get("pso_banner_text") or "").strip()
            if not txt:
                norm_res = {
                    "severity": sev,
                    "stall_count": pso_result.get("pso_stall_count", pso_result.get("stall_count")),
                    "worst_stall_ft_ms": pso_result.get("pso_worst_ft_ms", pso_result.get("worst_stall_ft_ms")),
                    "warmup_count": pso_result.get("pso_warmup_count", pso_result.get("warmup_count")),
                    "warmup_ms": pso_result.get("pso_warmup_ms", pso_result.get("warmup_ms")),
                }
                txt = format_live_pso_banner_text(norm_res)
        else:
            badge = format_saved_pso_badge(pso_result)
            txt = str(badge["label"]) if badge else ""
        if not txt:
            return None
        style = OVERLAY_STALL_BANNER_STYLE if sev == "stall" else OVERLAY_INFO_BANNER_STYLE
        return {
            "text": txt,
            "severity": sev,
            "icon": "!" if sev == "stall" else "i",
            "bg": style["bg"],
            "border": style["border"],
            "fg": style["fg"],
        }

    # Legacy scalar fallback when no classified dict was supplied
    legacy_cls = classify_legacy_pso_summary(pso_count, pso_ms)
    if legacy_cls["severity"] == "none":
        return None
    if live:
        txt = format_live_pso_banner_text(legacy_cls)
    else:
        badge = format_saved_pso_badge(legacy_cls)
        txt = str(badge["label"]) if badge else ""
    if not txt:
        return None
    return {
        "text": txt,
        "severity": "warmup",
        "icon": "i",
        "bg": OVERLAY_INFO_BANNER_STYLE["bg"],
        "border": OVERLAY_INFO_BANNER_STYLE["border"],
        "fg": OVERLAY_INFO_BANNER_STYLE["fg"],
    }


def build_overlay_stats_and_warning_from_run(
    run_summary: dict[str, Any] | None = None,
    *,
    osltt_summary: dict[str, Any] | None = None,
    present_mode_counts: dict[str, int] | None = None,
) -> tuple[list[dict[str, str]], dict[str, str] | None]:
    """Build 2-4 compact mono stat columns (with `value_color`) plus optional MPO fallback `warning`."""
    stats: list[dict[str, str]] = []
    rs = run_summary or {}
    os_sum = osltt_summary or {}

    ft = rs.get("frame_time") if isinstance(rs.get("frame_time"), dict) else {}
    fps_st = rs.get("framerate_stats") if isinstance(rs.get("framerate_stats"), dict) else {}
    lat_st = rs.get("stats") if isinstance(rs.get("stats"), dict) else {}
    pc_st = rs.get("pc_latency_stats") if isinstance(rs.get("pc_latency_stats"), dict) else {}

    # 1. Frametime Geomean / Avg FT (PresentMon)
    ft_gm = (
        rs.get("ft_geomean_ms")
        or fps_st.get("geomean_ft_ms")
        or fps_st.get("avg_ft_ms")
        or ft.get("avg_ms_between_display_change")
        or ft.get("avg_ms_between_presents")
    )
    ft_p99 = (
        rs.get("ft_p99_ms")
        or fps_st.get("p99_ft_ms")
        or ft.get("p99_ms_between_display_change")
        or ft.get("p99_ms_between_presents")
    )
    pc_lat = (
        rs.get("pc_latency_ms")
        or pc_st.get("geomean")
        or pc_st.get("median")
        or ft.get("avg_ms_until_displayed")
    )
    raw_pm_mode = rs.get("present_mode") or ft.get("present_mode")
    eff_counts = (
        present_mode_counts
        if present_mode_counts is not None
        else (rs.get("present_mode_counts") if isinstance(rs.get("present_mode_counts"), dict) else None)
    )
    pm_eval = evaluate_run_present_mode(raw_pm_mode, eff_counts)
    present_mode = str(pm_eval["short_label"] or "")
    pm_status = str(pm_eval["status"])
    pm_clr = (
        OVERLAY_STAT_COLORS["positive"]
        if pm_status == "ok"
        else (OVERLAY_STAT_COLORS["warn"] if pm_status == "warn" else OVERLAY_STAT_COLORS["muted"])
    )
    warning_banner = build_mpo_warning_banner(raw_pm_mode, eff_counts)
    pm_ft = rs.get("pm_frametime") if isinstance(rs.get("pm_frametime"), dict) else {}
    pso_cls = rs.get("pso_analysis") if isinstance(rs.get("pso_analysis"), Mapping) else (
        rs.get("pso_summary") if isinstance(rs.get("pso_summary"), Mapping) else None
    )
    if pso_cls is None:
        raw_pso_cnt = ft.get("pso_compile_count")
        if raw_pso_cnt is None:
            raw_pso_cnt = pm_ft.get("pso_compile_count")
        if raw_pso_cnt is None:
            raw_pso_cnt = rs.get("pso_compile_count")
        raw_pso_ms = ft.get("total_pso_compile_ms")
        if raw_pso_ms is None:
            raw_pso_ms = pm_ft.get("total_pso_compile_ms")
        if raw_pso_ms is None:
            raw_pso_ms = rs.get("total_pso_compile_ms")
        pso_cls = classify_legacy_pso_summary(
            raw_pso_cnt,
            raw_pso_ms,
            ft.get("duration_s") or pm_ft.get("duration_s"),
        )
    pso_banner = build_pso_warning_banner(pso_result=pso_cls, live=False)
    if pso_banner is not None:
        if warning_banner is None:
            warning_banner = pso_banner
        else:
            warning_banner = {
                **warning_banner,
                "text": f"{warning_banner['text']} \u00b7 {pso_banner['text']}",
            }

    # OSLTT summary fields
    e2e_avg = os_sum.get("e2e_geomean_ms") or os_sum.get("e2e_avg_ms")
    if e2e_avg is None and str(rs.get("metric_source") or "").upper() == "OSLTT_TOTAL":
        e2e_avg = lat_st.get("geomean") or lat_st.get("median")
    e2e_min = os_sum.get("e2e_min_ms")
    e2e_max = os_sum.get("e2e_max_ms")
    if e2e_min is None and str(rs.get("metric_source") or "").upper() == "OSLTT_TOTAL":
        e2e_min = lat_st.get("min")
        e2e_max = lat_st.get("max")
    osltt_valid = os_sum.get("valid_shots")
    osltt_total = os_sum.get("total_shots")

    has_pm = ft_gm is not None or ft_p99 is not None or bool(present_mode)
    has_osltt = e2e_avg is not None

    if has_pm and has_osltt:
        if ft_gm is not None:
            stats.append({"label": "GEOMEAN", "value": f"{float(ft_gm):.2f} ms", "value_color": OVERLAY_STAT_COLORS["primary"]})
        if ft_p99 is not None:
            stats.append({"label": "P99", "value": f"{float(ft_p99):.2f} ms", "value_color": OVERLAY_STAT_COLORS["primary"]})
        stats.append({"label": "E2E", "value": f"{float(e2e_avg):.1f} ms", "value_color": OVERLAY_STAT_COLORS["e2e"]})
        if present_mode:
            stats.append({"label": "PRESENT", "value": present_mode, "value_color": pm_clr})
        return stats[:4], warning_banner

    if has_pm:
        if ft_gm is not None:
            stats.append({"label": "GEOMEAN", "value": f"{float(ft_gm):.2f} ms", "value_color": OVERLAY_STAT_COLORS["primary"]})
        if ft_p99 is not None:
            stats.append({"label": "P99", "value": f"{float(ft_p99):.2f} ms", "value_color": OVERLAY_STAT_COLORS["primary"]})
        if pc_lat is not None:
            lbl = "PC LAT" if (rs.get("pc_latency_ms") or pc_st.get("geomean") or pc_st.get("median")) else "UNTIL DISP"
            stats.append({"label": lbl, "value": f"{float(pc_lat):.1f} ms", "value_color": OVERLAY_STAT_COLORS["pc"]})
        if present_mode:
            stats.append({"label": "PRESENT", "value": present_mode, "value_color": pm_clr})
        return stats[:4], warning_banner

    if has_osltt:
        stats.append({"label": "E2E AVG", "value": f"{float(e2e_avg):.1f} ms", "value_color": OVERLAY_STAT_COLORS["e2e"]})
        if e2e_min is not None and e2e_max is not None:
            stats.append(
                {
                    "label": "MIN / MAX",
                    "value": f"{float(e2e_min):.1f} / {float(e2e_max):.1f}",
                    "value_color": OVERLAY_STAT_COLORS["primary"],
                }
            )
        if osltt_valid is not None:
            tot = int(osltt_total) if osltt_total is not None else int(osltt_valid)
            stats.append({"label": "VALID", "value": f"{int(osltt_valid)} / {tot}", "value_color": OVERLAY_STAT_COLORS["positive"]})
        return stats[:4], None

    return stats, warning_banner


def build_overlay_stats_from_run(
    run_summary: dict[str, Any] | None = None,
    *,
    osltt_summary: dict[str, Any] | None = None,
    present_mode_counts: dict[str, int] | None = None,
) -> list[dict[str, str]]:
    """Build 2-4 compact mono stat columns from PresentMon and/or OSLTT run results."""
    stats, _warn = build_overlay_stats_and_warning_from_run(
        run_summary,
        osltt_summary=osltt_summary,
        present_mode_counts=present_mode_counts,
    )
    return stats


def build_overlay_live_stats(
    live_summary: Mapping[str, Any] | None,
    *,
    hwinfo_gpu: Mapping[str, float] | None = None,
) -> list[dict[str, str]]:
    """Build compact live performance monitor stat columns (Display FPS/ms, Present FPS/ms, PC Lat, Mode)."""
    if not isinstance(live_summary, Mapping):
        return []
    stats: list[dict[str, str]] = []

    disp_fps = live_summary.get("display_fps")
    disp_ft = live_summary.get("display_ft_avg")
    pres_fps = live_summary.get("present_fps")
    pres_ft = live_summary.get("present_ft_avg")
    pc_lat = live_summary.get("pc_latency_ms")
    p99_ft = live_summary.get("p99_ft")
    pm_short = str(live_summary.get("present_mode_short") or "").strip()
    pm_status = str(live_summary.get("present_mode_status") or "neutral")
    fg_split = bool(live_summary.get("frame_gen_split"))

    if disp_fps is not None and disp_ft is not None:
        lbl = "DISPLAY (FG)" if fg_split else "DISPLAY"
        stats.append(
            {
                "label": lbl,
                "value": f"{float(disp_fps):.0f} · {float(disp_ft):.1f}ms",
                "value_color": OVERLAY_GRAPH_COLORS["display"],
            }
        )
    if pres_fps is not None and pres_ft is not None:
        stats.append(
            {
                "label": "PRESENT",
                "value": f"{float(pres_fps):.0f} · {float(pres_ft):.1f}ms",
                "value_color": OVERLAY_STAT_COLORS["pc"] if fg_split else "#7CC4FA",
            }
        )
    if pc_lat is not None and float(pc_lat) > 0.0:
        stats.append(
            {
                "label": "PC LAT",
                "value": f"{float(pc_lat):.1f} ms",
                "value_color": OVERLAY_STAT_COLORS["pc"],
            }
        )
    elif hwinfo_gpu and (hwinfo_gpu.get("power_w") is not None or hwinfo_gpu.get("temp_c") is not None):
        bits: list[str] = []
        if hwinfo_gpu.get("power_w") is not None:
            bits.append(f"{float(hwinfo_gpu['power_w']):.0f}W")
        if hwinfo_gpu.get("temp_c") is not None:
            bits.append(f"{float(hwinfo_gpu['temp_c']):.0f}°C")
        stats.append(
            {
                "label": "GPU",
                "value": " · ".join(bits),
                "value_color": OVERLAY_STAT_COLORS["primary"],
            }
        )
    elif p99_ft is not None and float(p99_ft) > 0.0:
        stats.append(
            {
                "label": "P99 FT",
                "value": f"{float(p99_ft):.1f} ms",
                "value_color": OVERLAY_STAT_COLORS["primary"],
            }
        )

    if pm_short:
        pm_clr = (
            OVERLAY_STAT_COLORS["positive"]
            if pm_status == "ok"
            else (OVERLAY_STAT_COLORS["warn"] if pm_status == "warn" else OVERLAY_STAT_COLORS["muted"])
        )
        stats.append(
            {
                "label": "MODE",
                "value": pm_short,
                "value_color": pm_clr,
            }
        )

    return stats[:4]


def build_overlay_state_payload(
    *,
    status: str,
    visible: bool,
    armed_tc: Mapping[str, Any] | None = None,
    sibling_cases: Sequence[Mapping[str, Any]] | None = None,
    identity: Mapping[str, Any] | None = None,
    title_override: str | None = None,
    pills_override: Sequence[Mapping[str, Any]] | None = None,
    run_count: int | None = None,
    target_runs: int | None = None,
    sources: list[dict[str, str]] | None = None,
    progress: dict[str, Any] | None = None,
    stats: list[dict[str, str]] | None = None,
    warning: dict[str, str] | None = None,
    graph: dict[str, Any] | None = None,
    pso_live: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the canonical newline-delimited JSON `state` message for `backporch-overlay.exe`."""
    st_key = str(status or "IDLE").strip().upper()
    st_style = OVERLAY_STATUS_STYLES.get(st_key, OVERLAY_STATUS_STYLES["IDLE"])

    prog_obj = dict(progress) if isinstance(progress, dict) else {"mode": "none"}
    if "mode" not in prog_obj:
        prog_obj["mode"] = "none"

    warn_obj = dict(warning) if (isinstance(warning, dict) and str(warning.get("text") or "").strip()) else None
    graph_obj = dict(graph) if isinstance(graph, dict) else None

    eff_identity: Mapping[str, Any] | None = None
    if armed_tc is not None:
        eff_identity = (
            identity
            if isinstance(identity, Mapping) and str(identity.get("full_title") or "").strip()
            else build_case_identity_display(
                armed_tc,
                sibling_cases,
                include_preset_in_title=True,
                dark_mode=True,
            )
        )

    header_title = (
        str(title_override).strip()
        if str(title_override or "").strip()
        else build_overlay_case_title(armed_tc, sibling_cases=sibling_cases, identity=eff_identity)
    )

    if pills_override is not None:
        resolved_pills = [dict(p) for p in pills_override if isinstance(p, Mapping) and str(p.get("text") or "").strip()]
    else:
        resolved_pills = build_overlay_case_pills(
            armed_tc,
            sibling_cases=sibling_cases,
            run_count=run_count,
            target_runs=target_runs,
            identity=eff_identity,
        )

    out: dict[str, Any] = {
        "type": "state",
        "visible": bool(visible),
        "header": {
            "title": header_title,
            "status": st_key,
            "status_bg": st_style["bg"],
            "status_border": st_style["border"],
            "status_fg": st_style["fg"],
            "status_dot": st_style["dot"],
        },
        "pills": resolved_pills,
        "sources": list(sources or []),
        "progress": prog_obj,
        "warning": warn_obj,
        "stats": list(stats or [])[:4],
    }
    if graph_obj is not None:
        out["graph"] = graph_obj
    if isinstance(pso_live, Mapping):
        sev = str(pso_live.get("pso_severity") or pso_live.get("severity") or "none").strip().lower()
        if sev not in ("none", "warmup", "stall"):
            sev = "none"
        out["pso_severity"] = sev
        banner_txt = str(pso_live.get("pso_banner_text") or "").strip() if sev != "none" else ""
        if banner_txt:
            out["pso_banner_text"] = banner_txt
        out["pso_stall_count"] = int(pso_live.get("pso_stall_count") or 0)
        out["pso_warmup_count"] = int(pso_live.get("pso_warmup_count") or 0)
        out["pso_warmup_ms"] = float(pso_live.get("pso_warmup_ms") or 0.0)
        if pso_live.get("pso_worst_ft_ms") is not None:
            out["pso_worst_ft_ms"] = float(pso_live["pso_worst_ft_ms"])
    return out


def _canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class NativeOverlayClient:
    """Thread-safe subprocess client managing `backporch-overlay.exe` over UTF-8 `stdin` JSON lines."""

    def __init__(
        self,
        *,
        repo_root: Path = BASE_DIR,
        popen_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] | None = None,
        on_log: Callable[[str, str], None] | None = None,
    ) -> None:
        self._repo_root = Path(repo_root)
        self._popen_factory = popen_factory or subprocess.Popen
        self._clock = clock or time.monotonic
        self._on_log = on_log

        self._lock = threading.Lock()
        self._config = OverlayConfig()
        self._proc: Any = None
        self._started_at: float = 0.0
        self._restart_count: int = 0
        self._last_error: str | None = None

        self._manual_hidden: bool = False
        self._last_visible: bool = False
        self._last_is_capturing: bool = False
        self._last_hud_mode: str = "off"
        self._last_active_app: str = ""
        self._last_draw_graph: bool = False
        self._last_passive_stream_active: bool = False
        self._last_config_line: str | None = None
        self._last_state_line: str | None = None
        self._last_state_payload: dict[str, Any] | None = None
        self._last_throttle_sent: dict[str, float] = {}

    @property
    def child_pid(self) -> int | None:
        with self._lock:
            if self._is_proc_alive_locked() and self._proc is not None:
                raw_pid = getattr(self._proc, "pid", None)
                return int(raw_pid) if raw_pid else None
            return None

    def _log(self, level: str, msg: str) -> None:
        if self._on_log is not None:
            try:
                self._on_log(level, msg)
            except Exception:
                pass

    def availability(self) -> dict[str, Any]:
        return check_overlay_availability(self._repo_root)

    def _is_proc_alive_locked(self) -> bool:
        if self._proc is None:
            return False
        try:
            return self._proc.poll() is None
        except Exception:
            return False

    def _spawn_locked(self) -> bool:
        avail = check_overlay_availability(self._repo_root, query_version=False)
        if not avail["available"]:
            self._last_error = str(avail["reason"])
            return False

        exe_path = avail["exe_path"]
        cmd = [
            exe_path,
            "--monitor",
            str(self._config.monitor_index),
            "--corner",
            self._config.corner,
            "--scale",
            f"{self._config.scale:.2f}",
        ]
        try:
            self._proc = self._popen_factory(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
                creationflags=_CREATE_NO_WINDOW,
            )
            self._started_at = self._clock()
            self._last_error = None
            self._last_config_line = None
            self._last_state_line = None
            return True
        except Exception as exc:
            self._proc = None
            self._last_error = str(exc)
            self._log("WARNING", f"Native overlay failed to launch: {exc}")
            return False

    def _ensure_running_locked(self) -> bool:
        if not self._config.enabled:
            return False
        if self._is_proc_alive_locked():
            if self._restart_count > 0 and (self._clock() - self._started_at) >= _HEALTHY_UPTIME_RESET_S:
                self._restart_count = 0
            return True

        # Process exited unexpectedly -> clean up pipes & bounded auto-restart
        if self._proc is not None:
            self._stop_proc_locked(graceful=False)
            if self._restart_count >= _MAX_AUTO_RESTARTS:
                self._last_error = "Overlay exited repeatedly; disabled until re-enabled"
                return False
            self._restart_count += 1
            self._log("WARNING", f"Native overlay exited unexpectedly; restarting ({self._restart_count}/{_MAX_AUTO_RESTARTS})...")

        return self._spawn_locked()

    def _write_line_locked(self, line: str) -> bool:
        if not self._ensure_running_locked():
            return False
        proc = self._proc
        if proc is None or proc.stdin is None or getattr(proc.stdin, "closed", False):
            return False
        try:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
            return True
        except Exception as exc:
            self._last_error = str(exc)
            self._stop_proc_locked(graceful=False)
            if self._restart_count < _MAX_AUTO_RESTARTS:
                self._restart_count += 1
                if self._spawn_locked() and self._proc is not None and self._proc.stdin is not None:
                    try:
                        self._proc.stdin.write(line + "\n")
                        self._proc.stdin.flush()
                        return True
                    except Exception:
                        self._stop_proc_locked(graceful=False)
            return False

    def _stop_proc_locked(self, *, graceful: bool = True) -> None:
        proc = self._proc
        self._proc = None
        self._last_config_line = None
        self._last_state_line = None
        if proc is None:
            return
        if graceful:
            try:
                if proc.stdin is not None and not getattr(proc.stdin, "closed", False):
                    proc.stdin.write('{"type":"quit"}\n')
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
                return
            except Exception:
                pass
        else:
            try:
                if proc.stdin is not None and not getattr(proc.stdin, "closed", False):
                    proc.stdin.close()
            except Exception:
                pass
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=0.5)
            except Exception:
                pass

    def _build_config_msg_locked(self, visible: bool) -> dict[str, Any]:
        return {
            "type": "config",
            "monitor": self._config.monitor_index,
            "corner": self._config.corner,
            "scale": self._config.scale,
            "visible": bool(visible),
        }

    def configure(self, config: OverlayConfig) -> OverlayStatus:
        """Apply overlay configuration, starting or stopping the subprocess as needed."""
        norm = config.normalized()
        with self._lock:
            was_enabled = self._config.enabled
            self._config = norm
            if not norm.enabled:
                self._manual_hidden = False
                self._last_visible = False
                self._last_hud_mode = "off"
                self._last_active_app = ""
                self._last_draw_graph = False
                self._last_passive_stream_active = False
                self._restart_count = 0
                self._stop_proc_locked(graceful=True)
            else:
                if not was_enabled:
                    self._restart_count = 0
                    self._last_error = None

                vis = resolve_overlay_visibility(
                    enabled=norm.enabled,
                    visibility_mode=norm.visibility_mode,
                    capture_behavior=norm.capture_behavior,
                    is_capturing=self._last_is_capturing,
                    manual_hidden=self._manual_hidden,
                )
                self._last_visible = vis
                self._last_hud_mode = "standby" if vis else "hidden"
                if self._ensure_running_locked():
                    cfg_line = _canonical_json(self._build_config_msg_locked(vis))
                    if cfg_line != self._last_config_line:
                        if self._write_line_locked(cfg_line):
                            self._last_config_line = cfg_line
                    if self._last_state_payload is not None:
                        replay = dict(self._last_state_payload)
                        replay["visible"] = vis
                        st_line = _canonical_json(replay)
                        if st_line != self._last_state_line:
                            if self._write_line_locked(st_line):
                                self._last_state_line = st_line
            snap_fields = self._status_fields_locked()
        return self._build_status(snap_fields, query_version=True)

    def _set_manual_hidden_locked(self, hidden: bool) -> bool:
        self._manual_hidden = bool(hidden)
        vis = resolve_overlay_visibility(
            enabled=self._config.enabled,
            visibility_mode=self._config.visibility_mode,
            capture_behavior=self._config.capture_behavior,
            is_capturing=self._last_is_capturing,
            manual_hidden=self._manual_hidden,
        )
        self._last_visible = vis
        if self._config.enabled:
            cfg_line = _canonical_json(self._build_config_msg_locked(vis))
            if cfg_line != self._last_config_line:
                if self._write_line_locked(cfg_line):
                    self._last_config_line = cfg_line
        return vis

    def is_manual_hidden(self) -> bool:
        """Return whether the user manually hid/cloaked the overlay."""
        with self._lock:
            return bool(self._manual_hidden)

    def set_manual_hidden(self, hidden: bool) -> bool:
        """Manually hide or show the overlay (legacy compatibility). Returns new `visible` state."""
        with self._lock:
            return self._set_manual_hidden_locked(hidden)

    def toggle_manual_hidden(self) -> bool:
        """Atomically toggle manual visibility override (legacy compatibility). Returns new `visible` state."""
        with self._lock:
            return self._set_manual_hidden_locked(not self._manual_hidden)

    def send_state(
        self,
        payload: dict[str, Any],
        *,
        is_capturing: bool = False,
        visible_override: bool | None = None,
        hud_mode: str | None = None,
        active_app: str = "",
        draw_graph: bool = False,
        passive_stream_active: bool = False,
        throttle_key: str | None = None,
        min_interval_s: float = 0.0,
    ) -> bool:
        """Send a state update (with deduplication, orthogonal state machine, and optional throttling).

        Returns ``True`` if a line was written to the overlay process, ``False`` if skipped/disabled.
        """
        with self._lock:
            self._last_is_capturing = bool(is_capturing)
            if visible_override is not None:
                vis = bool(self._config.enabled and visible_override and not self._manual_hidden)
            else:
                vis = resolve_overlay_visibility(
                    enabled=self._config.enabled,
                    visibility_mode=self._config.visibility_mode,
                    capture_behavior=self._config.capture_behavior,
                    is_capturing=self._last_is_capturing,
                    manual_hidden=self._manual_hidden,
                )
            vis_changed = vis != self._last_visible
            self._last_visible = vis
            if hud_mode is not None:
                self._last_hud_mode = str(hud_mode)
            else:
                self._last_hud_mode = "off" if not self._config.enabled else ("standby" if vis else "hidden")
            self._last_active_app = str(active_app or "")
            self._last_draw_graph = bool(draw_graph)
            self._last_passive_stream_active = bool(passive_stream_active)

            out_payload = dict(payload)
            out_payload["type"] = "state"
            out_payload["visible"] = vis
            self._last_state_payload = out_payload

            if not self._config.enabled:
                return False

            line = _canonical_json(out_payload)
            if line == self._last_state_line:
                return False

            now = self._clock()
            if throttle_key and min_interval_s > 0.0 and not vis_changed:
                last_t = self._last_throttle_sent.get(throttle_key)
                if last_t is not None and (now - last_t) < min_interval_s:
                    return False

            if self._write_line_locked(line):
                self._last_state_line = line
                if throttle_key:
                    self._last_throttle_sent[throttle_key] = now
                return True
            return False

    def _status_fields_locked(self) -> tuple[bool, bool, bool, bool, str, str, bool, bool, int, str | None]:
        running = self._is_proc_alive_locked()
        return (
            bool(self._config.enabled),
            running,
            bool(self._last_visible),
            bool(self._manual_hidden),
            str(self._last_hud_mode if self._config.enabled else "off"),
            str(self._last_active_app if self._config.enabled else ""),
            bool(self._last_passive_stream_active if self._config.enabled else False),
            bool(self._last_draw_graph if self._config.enabled else False),
            int(self._restart_count),
            self._last_error,
        )

    def _build_status(
        self,
        fields: tuple[bool, bool, bool, bool, str, str, bool, bool, int, str | None],
        *,
        query_version: bool = True,
    ) -> OverlayStatus:
        (
            enabled,
            running,
            last_visible,
            manual_hidden,
            hud_mode,
            active_app,
            passive_stream_active,
            draw_graph,
            restart_count,
            last_error,
        ) = fields
        avail = check_overlay_availability(self._repo_root, query_version=query_version)
        visible = bool(enabled and running and last_visible)
        cloaked = bool(enabled and running and not last_visible)
        return OverlayStatus(
            enabled=enabled,
            available=bool(avail["available"]),
            running=running,
            visible=visible,
            cloaked=cloaked,
            manual_hidden=manual_hidden,
            hud_mode=hud_mode,
            active_app=active_app,
            passive_stream_active=passive_stream_active,
            draw_graph=draw_graph,
            exe_path=str(avail["exe_path"]),
            reason=str(avail["reason"]),
            installed_version=avail.get("installed_version"),
            expected_version=avail.get("expected_version"),
            version_status=str(avail.get("version_status") or "missing"),
            restart_count=restart_count,
            last_error=last_error,
        )

    def status(self, *, query_version: bool = True) -> OverlayStatus:
        with self._lock:
            fields = self._status_fields_locked()
        return self._build_status(fields, query_version=query_version)

    def shutdown(self) -> None:
        """Stop `backporch-overlay.exe` cleanly on app exit."""
        with self._lock:
            self._config = replace(self._config, enabled=False)
            self._last_visible = False
            self._last_hud_mode = "off"
            self._last_active_app = ""
            self._last_draw_graph = False
            self._last_passive_stream_active = False
            self._stop_proc_locked(graceful=True)
