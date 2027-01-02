"""Pure, read-only heuristic classifier for Framerate Cap & V-Sync regime observations.

Data-Hygiene Invariant:
- Strictly read-only analytical observations for Workbench telemetry & Stage 2 triage suggestions.
- NEVER mutates or overwrites structured `test_case.tested_v_sync_condition` or
  `test_case.tested_framerate_cap` fields.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import statistics
from typing import Any

import numpy as np


def _finite(val: Any, *, positive: bool = False, nonneg: bool = False) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    if positive and fv <= 0.0:
        return None
    if nonneg and fv < 0.0:
        return None
    return fv


def _clean_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def _robust_ft_dispersion(
    ft_series: Sequence[float] | np.ndarray | None,
    *,
    p25: float | None = None,
    p50: float | None = None,
    p75: float | None = None,
    p95: float | None = None,
    p99: float | None = None,
) -> dict[str, float | int | None]:
    """Compute steady-state robust frametime percentiles and 1s-window harmonic FPS stability.

    Trims a small leading edge (`min(int(n * 0.03), 120)` when `n >= 500`) so a brief
    capture-start transient cannot mask a locked framerate cap or V-Sync pacing.
    """
    out: dict[str, float | int | None] = {
        "p25": _finite(p25, positive=True),
        "p50": _finite(p50, positive=True),
        "p75": _finite(p75, positive=True),
        "p95": _finite(p95, positive=True),
        "p99": _finite(p99, positive=True),
        "iqr_ratio": None,
        "upper_spread": None,
        "window_fps_cv": None,
        "steady_n": 0,
        "trimmed_n": 0,
    }

    if ft_series is not None:
        arr = np.asarray(ft_series, dtype=np.float64)
        valid = arr[np.isfinite(arr) & (arr > 0.0)]
        n = int(valid.size)
        if n >= 4:
            trim_n = min(int(n * 0.03), 120) if n >= 500 else 0
            steady = valid[trim_n:] if trim_n > 0 else valid
            out["steady_n"] = int(steady.size)
            out["trimmed_n"] = int(trim_n)
            q25, q50, q75, q95, q99 = np.percentile(steady, [25.0, 50.0, 75.0, 95.0, 99.0])
            if out["p25"] is None:
                out["p25"] = float(q25)
            if out["p50"] is None:
                out["p50"] = float(q50)
            if out["p75"] is None:
                out["p75"] = float(q75)
            if out["p95"] is None:
                out["p95"] = float(q95)
            if out["p99"] is None:
                out["p99"] = float(q99)

            # 1-second non-overlapping harmonic FPS stability (catches sleep-quantized engine caps)
            if steady.size >= 120:
                cum_ms = np.cumsum(steady, dtype=np.float64)
                total_ms = float(cum_ms[-1])
                n_sec = int(total_ms // 1000.0)
                if n_sec >= 3:
                    sec_ids = np.floor((cum_ms - steady[0]) / 1000.0).astype(np.int64)
                    sec_fps: list[float] = []
                    for s_idx in range(n_sec):
                        chunk = steady[sec_ids == s_idx]
                        if chunk.size >= 10:
                            mean_ft = float(np.mean(chunk))
                            if mean_ft > 0.0:
                                sec_fps.append(1000.0 / mean_ft)
                    if len(sec_fps) >= 3:
                        m_fps = float(np.mean(sec_fps))
                        if m_fps > 0.0:
                            out["window_fps_cv"] = float(np.std(sec_fps, ddof=1) / m_fps)

    q25_v = out["p25"]
    q50_v = out["p50"]
    q75_v = out["p75"]
    q95_v = out["p95"]
    if (
        isinstance(q25_v, float)
        and isinstance(q50_v, float)
        and isinstance(q75_v, float)
        and q50_v > 0.0
    ):
        out["iqr_ratio"] = max(0.0, (q75_v - q25_v) / q50_v)
    if isinstance(q95_v, float) and isinstance(q50_v, float) and q50_v > 0.0:
        out["upper_spread"] = max(0.0, (q95_v - q50_v) / q50_v)
    return out


def classify_sync_and_cap(
    *,
    display_fps_med: float | None = None,
    display_fps_sd: float | None = None,
    display_ft_ms: Sequence[float] | np.ndarray | None = None,
    present_ft_ms: Sequence[float] | np.ndarray | None = None,
    display_ft_med_ms: float | None = None,
    present_fps_med: float | None = None,
    refresh_hz: float | None = None,
    gpu_busy_pct: float | None = None,
    until_displayed_ms: float | None = None,
    sync_interval_mode: int | None = None,
    allows_tearing_pct: float | None = None,
    dropped_pct: float | None = None,
    is_frame_gen: bool = False,
    p25_ft_ms: float | None = None,
    p50_ft_ms: float | None = None,
    p75_ft_ms: float | None = None,
    p95_ft_ms: float | None = None,
    p99_ft_ms: float | None = None,
) -> dict[str, Any]:
    """Classify observed frame-pacing signals into a read-only sync/cap regime observation.

    Returns:
    ``{
        "regime": "vsync_fifo" | "vsync_mailbox" | "fps_cap" | "uncapped_or_vrr",
        "label": str | None,
        "confidence": "high" | "medium" | "low",
        "evidence": list[str],
        "suggested_vsync": str | None,
        "suggested_cap_fps": int | None,
    }``
    """
    d_fps = _finite(display_fps_med, positive=True)
    d_sd = _finite(display_fps_sd, nonneg=True)
    d_ft_med = _finite(display_ft_med_ms, positive=True)

    # Compute steady-state robust dispersion from per-frame series or explicit percentiles
    primary_series = display_ft_ms if display_ft_ms is not None else present_ft_ms
    rob = _robust_ft_dispersion(
        primary_series,
        p25=p25_ft_ms,
        p50=p50_ft_ms,
        p75=p75_ft_ms,
        p95=p95_ft_ms,
        p99=p99_ft_ms,
    )
    rob_p50 = rob["p50"] if isinstance(rob["p50"], float) else None
    iqr_ratio = rob["iqr_ratio"] if isinstance(rob["iqr_ratio"], float) else None
    upper_spread = rob["upper_spread"] if isinstance(rob["upper_spread"], float) else None
    win_fps_cv = rob["window_fps_cv"] if isinstance(rob["window_fps_cv"], float) else None

    if primary_series is not None:
        arr_p = np.asarray(primary_series, dtype=np.float64)
        valid_p = arr_p[np.isfinite(arr_p) & (arr_p > 0.0)]
        if valid_p.size >= 4:
            if d_ft_med is None and rob_p50 is not None:
                d_ft_med = rob_p50
            if d_fps is None and rob_p50 is not None and rob_p50 > 0.0:
                d_fps = 1000.0 / rob_p50
            if d_sd is None:
                inst_fps = 1000.0 / valid_p
                if inst_fps.size >= 2:
                    d_sd = float(np.std(inst_fps, ddof=1))

    if d_ft_med is None and rob_p50 is not None:
        d_ft_med = rob_p50
    if d_fps is None and d_ft_med is not None:
        d_fps = 1000.0 / d_ft_med
    if d_ft_med is None and d_fps is not None:
        d_ft_med = 1000.0 / d_fps

    p_fps = _finite(present_fps_med, positive=True)
    if p_fps is None and present_ft_ms is not None:
        arr_pr = np.asarray(present_ft_ms, dtype=np.float64)
        valid_pr = arr_pr[np.isfinite(arr_pr) & (arr_pr > 0.0)]
        if valid_pr.size >= 4:
            pr_med = float(np.median(valid_pr))
            if pr_med > 0.0:
                p_fps = 1000.0 / pr_med

    hz = _finite(refresh_hz, positive=True)
    gpu_pct = _finite(gpu_busy_pct, nonneg=True)
    until_disp = _finite(until_displayed_ms, positive=True)
    si_mode = _clean_int(sync_interval_mode)
    tear_pct = _finite(allows_tearing_pct, nonneg=True)
    drop_pct = _finite(dropped_pct, nonneg=True)

    def _uncapped(evidence_notes: list[str] | None = None) -> dict[str, Any]:
        return {
            "regime": "uncapped_or_vrr",
            "label": None,
            "confidence": "low",
            "evidence": list(evidence_notes or ()),
            "suggested_vsync": None,
            "suggested_cap_fps": None,
        }

    if d_fps is None or d_ft_med is None:
        return _uncapped()

    cv = (d_sd / d_fps) if (d_sd is not None and d_fps > 0.0) else None
    queue_frames = (until_disp / d_ft_med) if (until_disp is not None and d_ft_med > 0.0) else None
    hz_round = int(round(hz)) if hz is not None else None
    fps_round = int(round(d_fps))

    has_robust_spread = iqr_ratio is not None and upper_spread is not None
    robust_tight = has_robust_spread and (iqr_ratio <= 0.025 and upper_spread <= 0.05)
    # Sleep-quantized in-game FPS caps (e.g. Source Engine fps_max) can have ~3-7% per-frame OS timer jitter
    # while holding sub-1% steady-state 1-second harmonic FPS stability.
    quantized_cap_tight = (
        has_robust_spread
        and win_fps_cv is not None
        and win_fps_cv <= 0.012
        and iqr_ratio <= 0.085
        and upper_spread <= 0.14
    )

    # Build reusable factual evidence helpers
    def _base_evidence() -> list[str]:
        ev: list[str] = []
        if has_robust_spread and iqr_ratio is not None and upper_spread is not None:
            win_part = f", 1s CV {win_fps_cv * 100.0:.2f}%" if win_fps_cv is not None else ""
            ev.append(
                f"{d_fps:.1f} FPS (IQR {iqr_ratio * 100.0:.1f}%, P95 +{upper_spread * 100.0:.1f}%{win_part})"
            )
        elif d_sd is not None and cv is not None:
            ev.append(f"{d_fps:.1f} FPS ±{d_sd:.1f} (CV {cv * 100.0:.1f}%)")
        else:
            ev.append(f"{d_fps:.1f} FPS")
        if p_fps is not None and abs(p_fps - d_fps) / max(d_fps, 1.0) >= 0.10:
            ev.append(f"Present {p_fps:.1f} FPS")
        if gpu_pct is not None:
            ev.append(f"GPU {gpu_pct:.1f}%")
        if queue_frames is not None and until_disp is not None:
            ev.append(f"Queue {queue_frames:.2f} frames ({until_disp:.2f} ms)")
        if si_mode is not None:
            ev.append(f"SyncInterval={si_mode}")
        if tear_pct is not None:
            ev.append(f"Tearing {tear_pct:.0f}%")
        if drop_pct is not None and drop_pct >= 1.0:
            ev.append(f"Dropped {drop_pct:.1f}%")
        return ev

    # 1. V-Sync Mailbox / Fast Sync (display locked to refresh, present significantly higher, low queue / dropped)
    if (
        not is_frame_gen
        and hz is not None
        and abs(d_fps - hz) / hz <= 0.03
        and p_fps is not None
        and p_fps >= d_fps * 1.15
    ):
        low_queue = queue_frames is None or queue_frames < 1.5
        has_drops = drop_pct is not None and drop_pct >= 5.0
        if low_queue or has_drops:
            conf = "high" if (has_drops or (queue_frames is not None and queue_frames < 1.3 and p_fps >= d_fps * 1.35)) else "medium"
            return {
                "regime": "vsync_mailbox",
                "label": f"Likely V-Sync Mailbox @ {hz_round} Hz",
                "confidence": conf,
                "evidence": _base_evidence(),
                "suggested_vsync": "MAILBOX",
                "suggested_cap_fps": None,
            }

    # 2. Guard against GPU saturation (unless PresentMon explicitly reports SyncInterval >= 1)
    gpu_saturated = gpu_pct is not None and gpu_pct >= 88.0
    if gpu_saturated and not (si_mode is not None and si_mode >= 1):
        return _uncapped(_base_evidence() + ["GPU saturated — skipping cap/V-Sync inference"])

    # 3. V-Sync ON — FIFO / Triple Buffer (at refresh or exact half-refresh)
    if hz is not None:
        near_full_hz = abs(d_fps - hz) / hz <= 0.025
        near_half_hz = abs(d_fps - (hz * 0.5)) / (hz * 0.5) <= 0.025
        if near_full_hz or near_half_hz:
            if has_robust_spread:
                pacing_tight = bool(robust_tight or quantized_cap_tight)
            else:
                pacing_tight = cv is None or cv <= 0.025
            present_matches = (
                p_fps is None
                or is_frame_gen
                or abs(p_fps - d_fps) / max(d_fps, 1.0) <= 0.05
            )
            has_queue_buildup = queue_frames is not None and queue_frames >= 1.5
            has_sync_flag = si_mode is not None and si_mode >= 1
            has_no_tearing = tear_pct is not None and tear_pct <= 5.0 and (gpu_pct is None or gpu_pct < 85.0)

            if pacing_tight and present_matches and (has_queue_buildup or has_sync_flag or has_no_tearing):
                strong_signals = sum(1 for flag in (has_queue_buildup, has_sync_flag, has_no_tearing) if flag)
                very_tight = robust_tight or (cv is None or cv <= 0.015)
                if has_sync_flag or (has_queue_buildup and very_tight) or strong_signals >= 2:
                    conf = "high"
                else:
                    conf = "medium"
                lbl = (
                    f"Likely V-Sync ON @ {hz_round} Hz"
                    if near_full_hz
                    else f"Likely Half-Refresh V-Sync @ {fps_round} FPS"
                )
                sug_vs = "TRIPLE_BUFFER" if (queue_frames is not None and queue_frames >= 2.2) else "DOUBLE_BUFFER"
                return {
                    "regime": "vsync_fifo",
                    "label": lbl,
                    "confidence": conf,
                    "evidence": _base_evidence(),
                    "suggested_vsync": sug_vs,
                    "suggested_cap_fps": None,
                }

    # 4. Framerate Cap (including NVIDIA Reflex VRR auto-cap; compatible with active V-Sync / SyncInterval >= 1)
    if has_robust_spread:
        cap_pacing_tight = bool(robust_tight or quantized_cap_tight)
    else:
        cap_pacing_tight = cv is not None and cv <= 0.02

    if (
        hz is not None
        and (gpu_pct is None or gpu_pct < 85.0)
        and cap_pacing_tight
        and d_fps < hz * 0.985
        and (queue_frames is None or queue_frames < 1.5)
    ):
        reflex_cap = hz - (hz * hz) / 3600.0
        reflex_tol = max(1.5, 0.015 * hz)
        is_reflex = abs(d_fps - reflex_cap) <= reflex_tol
        vsync_active = si_mode is not None and si_mode >= 1
        high_tight = (
            (robust_tight and (iqr_ratio is not None and iqr_ratio <= 0.015))
            or (quantized_cap_tight and win_fps_cv is not None and win_fps_cv <= 0.005)
            or (not has_robust_spread and cv is not None and cv <= 0.010)
        )
        conf = "high" if (high_tight and (gpu_pct is None or gpu_pct < 75.0)) else "medium"
        ev = _base_evidence()
        if is_reflex:
            ev.append(f"Matches Reflex VRR auto-cap formula (~{reflex_cap:.1f} FPS @ {hz_round} Hz)")
            if vsync_active:
                lbl = f"Likely Reflex/VRR Cap (~{fps_round} FPS, V-Sync Active)"
            else:
                lbl = f"Likely Reflex/VRR Cap (~{fps_round} FPS)"
        else:
            if vsync_active:
                lbl = f"Likely ~{fps_round} FPS Cap (V-Sync Active)"
            else:
                lbl = f"Likely ~{fps_round} FPS Cap"
        return {
            "regime": "fps_cap",
            "label": lbl,
            "confidence": conf,
            "evidence": ev,
            "suggested_vsync": "ON" if vsync_active else None,
            "suggested_cap_fps": fps_round,
        }

    # 5. Fallback: do not guess V-Sync ON/OFF below refresh inside a VRR window
    return _uncapped(_base_evidence())


def classify_run_sync_and_cap(
    run_or_case: Mapping[str, Any] | None,
    *,
    refresh_hz: float | None = None,
    display_ft_ms: Sequence[float] | np.ndarray | None = None,
    present_ft_ms: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Convenience adapter extracting PresentMon/telemetry summary fields & per-frame series from a run or pooled L2 dict."""
    if not isinstance(run_or_case, Mapping):
        return classify_sync_and_cap()

    eff_disp_arr = (
        display_ft_ms
        if display_ft_ms is not None
        else (
            run_or_case.get("display_frametime_array")
            if run_or_case.get("display_frametime_array") is not None
            else run_or_case.get("frametime_array")
        )
    )
    eff_pres_arr = (
        present_ft_ms
        if present_ft_ms is not None
        else run_or_case.get("present_frametime_array")
    )

    ft = run_or_case.get("frame_time") if isinstance(run_or_case.get("frame_time"), Mapping) else {}
    pm_ft = run_or_case.get("pm_frametime") if isinstance(run_or_case.get("pm_frametime"), Mapping) else {}
    fps_d = (
        run_or_case.get("display_framerate_stats")
        if isinstance(run_or_case.get("display_framerate_stats"), Mapping)
        else (
            run_or_case.get("aggregate_display_framerate_stats")
            if isinstance(run_or_case.get("aggregate_display_framerate_stats"), Mapping)
            else (
                run_or_case.get("framerate_stats")
                if isinstance(run_or_case.get("framerate_stats"), Mapping)
                else {}
            )
        )
    )
    fps_p = (
        run_or_case.get("present_framerate_stats")
        if isinstance(run_or_case.get("present_framerate_stats"), Mapping)
        else (
            run_or_case.get("aggregate_present_framerate_stats")
            if isinstance(run_or_case.get("aggregate_present_framerate_stats"), Mapping)
            else {}
        )
    )
    hw = run_or_case.get("hw_telemetry") if isinstance(run_or_case.get("hw_telemetry"), Mapping) else (
        run_or_case.get("pooled_hw_telemetry") if isinstance(run_or_case.get("pooled_hw_telemetry"), Mapping) else {}
    )
    gw = run_or_case.get("gpu_work_metrics") if isinstance(run_or_case.get("gpu_work_metrics"), Mapping) else (
        run_or_case.get("pooled_gpu_work") if isinstance(run_or_case.get("pooled_gpu_work"), Mapping) else {}
    )
    run_env = run_or_case.get("run_environment") if isinstance(run_or_case.get("run_environment"), Mapping) else {}

    disp_ft_med = (
        _finite(fps_d.get("median_ft_ms"), positive=True)
        or _finite(fps_d.get("avg_ft_ms"), positive=True)
        or _finite(ft.get("avg_ms_between_display_change"), positive=True)
        or _finite(pm_ft.get("avg_ms_between_display_change"), positive=True)
    )
    disp_fps_med = (
        _finite(fps_d.get("median"), positive=True)
        or _finite(fps_d.get("avg_fps"), positive=True)
        or ((1000.0 / disp_ft_med) if disp_ft_med is not None else None)
    )
    disp_fps_sd = _finite(fps_d.get("stddev"), nonneg=True)

    pres_ft_med = (
        _finite(fps_p.get("median_ft_ms"), positive=True)
        or _finite(fps_p.get("avg_ft_ms"), positive=True)
        or _finite(ft.get("avg_ms_between_presents"), positive=True)
        or _finite(pm_ft.get("avg_ms_between_presents"), positive=True)
    )
    pres_fps_med = (
        _finite(fps_p.get("median"), positive=True)
        or _finite(fps_p.get("avg_fps"), positive=True)
        or ((1000.0 / pres_ft_med) if pres_ft_med is not None else None)
    )

    eff_hz = (
        _finite(refresh_hz, positive=True)
        or _finite(run_env.get("display_refresh_hz"), positive=True)
        or _finite(run_or_case.get("effective_refresh_hz"), positive=True)
    )
    gpu_pct = (
        _finite(gw.get("gpu_work_index_pct"), nonneg=True)
        or _finite(ft.get("avg_gpu_busy_pct"), nonneg=True)
        or _finite(hw.get("avg_gpu_load_pct"), nonneg=True)
    )
    until_disp = (
        _finite(ft.get("avg_ms_until_displayed"), positive=True)
        or _finite(pm_ft.get("avg_ms_until_displayed"), positive=True)
    )

    si_mode = _clean_int(pm_ft.get("sync_interval") if "sync_interval" in pm_ft else ft.get("sync_interval"))
    tear_pct = _finite(pm_ft.get("allows_tearing_pct") if "allows_tearing_pct" in pm_ft else ft.get("allows_tearing_pct"), nonneg=True)
    if tear_pct is None:
        raw_at = _clean_int(pm_ft.get("allows_tearing") if "allows_tearing" in pm_ft else ft.get("allows_tearing"))
        if raw_at in (0, 1):
            tear_pct = 100.0 if raw_at == 1 else 0.0
    drop_pct = _finite(pm_ft.get("dropped_pct") if "dropped_pct" in pm_ft else ft.get("dropped_pct"), nonneg=True)

    gen_pct = _finite(pm_ft.get("generated_frame_pct") if "generated_frame_pct" in pm_ft else ft.get("generated_frame_pct"), nonneg=True)
    is_fg = bool(gen_pct is not None and gen_pct >= 10.0)

    return classify_sync_and_cap(
        display_fps_med=disp_fps_med,
        display_fps_sd=disp_fps_sd,
        display_ft_ms=eff_disp_arr,
        present_ft_ms=eff_pres_arr,
        display_ft_med_ms=disp_ft_med,
        present_fps_med=pres_fps_med,
        refresh_hz=eff_hz,
        gpu_busy_pct=gpu_pct,
        until_displayed_ms=until_disp,
        sync_interval_mode=si_mode,
        allows_tearing_pct=tear_pct,
        dropped_pct=drop_pct,
        is_frame_gen=is_fg,
    )
