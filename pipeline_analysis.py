"""Pure Python/NumPy signal processing, multi-rate alignment, and bottleneck classification.

No UI imports. Shared by Workbench Level 2/3 charts, pipeline overlays, and telemetry panels.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


# --- 1. Time-Based Centered Sliding-Window Filter ---


def _prepare_timestamps_ms(
    timestamps_ms: Sequence[float] | np.ndarray | None,
    values_ms: np.ndarray,
) -> np.ndarray:
    """Return a clean monotonic float64 timestamp array in milliseconds."""
    n = int(values_ms.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if timestamps_ms is None:
        step = np.where(np.isfinite(values_ms) & (values_ms > 0.0), values_ms, 0.0)
        return np.cumsum(step, dtype=np.float64)
    ts = np.asarray(timestamps_ms, dtype=np.float64)
    if ts.shape[0] != n:
        raise ValueError(f"timestamps_ms length ({ts.shape[0]}) does not match values_ms length ({n}).")
    if not np.all(np.isfinite(ts)):
        # Fill non-finite timestamps by linear forward-fill / fallback cumulative frametime
        fallback = np.cumsum(np.where(np.isfinite(values_ms) & (values_ms > 0.0), values_ms, 1.0), dtype=np.float64)
        ts = np.where(np.isfinite(ts), ts, fallback)
    return np.maximum.accumulate(ts)


def smooth_frametime_series(
    timestamps_ms: Sequence[float] | np.ndarray | None,
    values_ms: Sequence[float] | np.ndarray,
    window_ms: float = 1000.0,
) -> np.ndarray:
    """Compute a centered time-window moving average over `[t_i - W/2, t_i + W/2]`.

    - Strictly windowed by elapsed milliseconds (never fixed frame count).
    - Edge frames use the truncated window inside `[t_0, t_end]`.
    - Ignores `NaN` / non-finite entries cleanly via prefix sums (zero drift).
    - Returns a float64 array of the same length as `values_ms`.
    """
    vals = np.asarray(values_ms, dtype=np.float64)
    n = int(vals.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)
    w = float(window_ms or 0.0)
    if w <= 0.0:
        return np.array(vals, dtype=np.float64, copy=True)

    ts = _prepare_timestamps_ms(timestamps_ms, vals)
    half_w = w * 0.5

    finite = np.isfinite(vals)
    clean = np.where(finite, vals, 0.0)

    # Prefix sums over finite values & counts avoid floating-point subtraction drift
    prefix_sum = np.empty(n + 1, dtype=np.float64)
    prefix_sum[0] = 0.0
    np.cumsum(clean, dtype=np.float64, out=prefix_sum[1:])

    prefix_cnt = np.empty(n + 1, dtype=np.int64)
    prefix_cnt[0] = 0
    np.cumsum(finite.astype(np.int64), out=prefix_cnt[1:])

    # Vectorized exact centered bounds [t_i - W/2, t_i + W/2]
    left = np.searchsorted(ts, ts - half_w, side="left")
    right = np.searchsorted(ts, ts + half_w, side="right")

    win_sum = prefix_sum[right] - prefix_sum[left]
    win_cnt = prefix_cnt[right] - prefix_cnt[left]

    out = np.full(n, np.nan, dtype=np.float64)
    valid = win_cnt > 0
    out[valid] = win_sum[valid] / win_cnt[valid]
    return out


def compute_smoothed_fps(
    timestamps_ms: Sequence[float] | np.ndarray | None,
    frametimes_ms: Sequence[float] | np.ndarray,
    window_ms: float = 1000.0,
) -> np.ndarray:
    """Compute CapFrameX-style centered time-window harmonic mean FPS.

    Always computes `1000.0 / mean(frametime_ms_in_window)` (harmonic mean FPS),
    NEVER the arithmetic mean of per-frame `1000 / frametime_ms`.
    """
    ft = np.asarray(frametimes_ms, dtype=np.float64)
    n = int(ft.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)

    valid_ft = np.where(np.isfinite(ft) & (ft > 0.0), ft, np.nan)
    if float(window_ms or 0.0) <= 0.0:
        out = np.full(n, np.nan, dtype=np.float64)
        mask = np.isfinite(valid_ft)
        out[mask] = 1000.0 / valid_ft[mask]
        return out

    ts = _prepare_timestamps_ms(timestamps_ms, valid_ft)
    smooth_ft = smooth_frametime_series(ts, valid_ft, window_ms=float(window_ms))
    out = np.full(n, np.nan, dtype=np.float64)
    mask = np.isfinite(smooth_ft) & (smooth_ft > 0.0)
    out[mask] = 1000.0 / smooth_ft[mask]
    return out


# --- 2. Cross-Correlation Lag Estimation & Multi-Rate Series Alignment ---


def estimate_series_lag(
    ref_t_s: Sequence[float] | np.ndarray,
    ref_values: Sequence[float] | np.ndarray,
    target_t_s: Sequence[float] | np.ndarray,
    target_values: Sequence[float] | np.ndarray,
    *,
    min_lag_s: float = -4.0,
    max_lag_s: float = 4.0,
    step_s: float = 0.1,
    min_corr: float = 0.45,
    min_samples: int = 10,
    min_rel_std: float = 0.005,
) -> tuple[float | None, float | None]:
    """Estimate the time shift ``offset_s`` such that ``target_t_s + offset_s`` best aligns with ``ref``.

    Operates in the millisecond domain (e.g. PresentMon smoothed ``ms_gpu_busy`` or frametime vs.
    engine telemetry ``gpu_ms`` / ``main_thread_ms``) so the same alignment holds identically across
    Frametime and Framerate views.

    Returns ``(recommended_offset_s, best_corr)``:
      - A telemetry stream lagging behind PresentMon by ``+1.5 s`` returns ``(-1.5, r)``.
      - Flat / low-variance runs, insufficient overlap (``< min_samples``), or weak correlation
        (``best_corr < min_corr``) return ``(None, best_corr)`` so callers safely fall back to the
        provider's default offset instead of chasing noise.
    """
    rt = np.asarray(ref_t_s, dtype=np.float64)
    rv = np.asarray(ref_values, dtype=np.float64)
    tt = np.asarray(target_t_s, dtype=np.float64)
    tv = np.asarray(target_values, dtype=np.float64)

    if rt.size < 2 or rv.size != rt.size or tt.size == 0 or tv.size != tt.size:
        return None, None

    ref_ok = np.isfinite(rt) & np.isfinite(rv)
    tgt_ok = np.isfinite(tt) & np.isfinite(tv)
    if int(np.count_nonzero(ref_ok)) < 2 or int(np.count_nonzero(tgt_ok)) < max(2, int(min_samples)):
        return None, None

    rt = rt[ref_ok]
    rv = rv[ref_ok]
    r_order = np.argsort(rt, kind="mergesort")
    rt = rt[r_order]
    rv = rv[r_order]

    tt = tt[tgt_ok]
    tv = tv[tgt_ok]
    t_order = np.argsort(tt, kind="mergesort")
    tt = tt[t_order]
    tv = tv[t_order]

    # Fast flat-signal safeguard on the full signals before scanning shifts
    ref_std_all = float(np.std(rv))
    tgt_std_all = float(np.std(tv))
    ref_scale = max(abs(float(np.mean(rv))), 1.0)
    tgt_scale = max(abs(float(np.mean(tv))), 1.0)
    if (
        ref_std_all <= 1e-6
        or tgt_std_all <= 1e-6
        or (ref_std_all / ref_scale) < float(min_rel_std)
        or (tgt_std_all / tgt_scale) < float(min_rel_std)
    ):
        return None, None

    step = max(1e-3, float(step_s))
    lo = float(min_lag_s)
    hi = float(max_lag_s)
    if hi < lo:
        lo, hi = hi, lo
    n_steps = int(round((hi - lo) / step))
    shifts = lo + np.arange(n_steps + 1, dtype=np.float64) * step
    shifts = shifts[shifts <= hi + 1e-9]

    ref_t_min = float(rt[0])
    ref_t_max = float(rt[-1])
    min_n = max(2, int(min_samples))

    best_corr = -2.0
    best_shift: float | None = None

    for shift_raw in shifts.tolist():
        t_sh = tt + shift_raw
        in_range = (t_sh >= ref_t_min) & (t_sh <= ref_t_max)
        n_overlap = int(np.count_nonzero(in_range))
        if n_overlap < min_n:
            continue
        x = np.interp(t_sh[in_range], rt, rv)
        y = tv[in_range]

        sx = float(np.std(x))
        sy = float(np.std(y))
        if sx <= 1e-6 or sy <= 1e-6:
            continue
        if (sx / max(abs(float(np.mean(x))), 1.0)) < float(min_rel_std):
            continue
        if (sy / max(abs(float(np.mean(y))), 1.0)) < float(min_rel_std):
            continue

        xc = x - float(np.mean(x))
        yc = y - float(np.mean(y))
        corr = float(np.dot(xc, yc) / (n_overlap * sx * sy))
        if not math.isfinite(corr):
            continue
        if corr > best_corr + 1e-12:
            best_corr = corr
            best_shift = shift_raw

    if best_shift is None:
        return None, None

    corr_out = round(float(best_corr), 4)
    if best_corr < float(min_corr):
        return None, corr_out

    shift_out = round(float(best_shift), 3)
    if shift_out == 0.0:
        shift_out = 0.0  # Normalize -0.0
    return shift_out, corr_out


def _shift_and_trim_ticks(
    tick_elapsed_s: Sequence[float] | np.ndarray,
    tick_values: Sequence[float] | np.ndarray,
    *,
    time_offset_s: float = 0.0,
    min_t_s: float = 0.0,
    max_t_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter finite ticks, sort chronologically, apply ``time_offset_s``, and drop out-of-range points."""
    ts = np.asarray(tick_elapsed_s, dtype=np.float64)
    vs = np.asarray(tick_values, dtype=np.float64)
    if ts.size == 0 or vs.size == 0 or ts.size != vs.size:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    keep = np.isfinite(ts) & np.isfinite(vs)
    if not np.any(keep):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    t_k = ts[keep] + float(time_offset_s or 0.0)
    v_k = vs[keep]
    order = np.argsort(t_k, kind="mergesort")
    t_k = t_k[order]
    v_k = v_k[order]

    in_bounds = t_k >= (float(min_t_s) - 1e-9)
    if max_t_s is not None:
        in_bounds &= t_k <= (float(max_t_s) + 1e-9)
    if not np.any(in_bounds):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    t_out = np.maximum(t_k[in_bounds], float(min_t_s))
    if max_t_s is not None:
        t_out = np.minimum(t_out, float(max_t_s))
    return t_out, v_k[in_bounds]


def align_telemetry_to_time(
    tick_elapsed_s: Sequence[float] | np.ndarray,
    tick_values: Sequence[float] | np.ndarray,
    *,
    time_offset_s: float = 0.0,
    run_duration_s: float | None = None,
) -> list[list[float]]:
    """Return sorted `[elapsed_s, value]` pairs for Level 3 single-run time X-axis charts.

    Applies ``time_offset_s`` and cleanly drops ticks shifted outside ``[0, run_duration_s]``
    rather than piling negative timestamps onto ``t = 0``.
    """
    t_out, v_out = _shift_and_trim_ticks(
        tick_elapsed_s,
        tick_values,
        time_offset_s=time_offset_s,
        min_t_s=0.0,
        max_t_s=run_duration_s,
    )
    if t_out.size == 0:
        return []
    return [[round(float(t), 3), round(float(v), 3)] for t, v in zip(t_out.tolist(), v_out.tolist())]


def align_telemetry_to_frames(
    run_segments: Sequence[Mapping[str, Any]],
    *,
    time_offset_s: float | Mapping[int, float] = 0.0,
) -> list[list[float] | None]:
    """Map multi-run telemetry ticks onto Level 2 concatenated sequential frame X-coordinates.

    Each item in `run_segments` must provide:
      - `offset`: int starting global X index for this run
      - `run_elapsed_s`: monotonic 1-D sequence of elapsed seconds for each plotted X slot of this run
      - `tick_elapsed_s`: 1-D sequence of telemetry tick elapsed seconds for this run
      - `tick_values`: 1-D sequence of telemetry values corresponding to `tick_elapsed_s`
      - Optional `capture_id` (int) or `time_offset_s` (float) for per-run time-sync alignment

    Applies per-run ``time_offset_s``, drops points shifted outside ``[0, run_duration_s]`` (never
    stacking pre-zero ticks onto frame 0), and inserts `None` (`null` in JSON) between consecutive
    runs so ECharts cleanly breaks the overlay line at run boundaries.
    """
    out: list[list[float] | None] = []
    emitted_any_run = False

    for seg in run_segments:
        run_ts = np.asarray(seg.get("run_elapsed_s") if seg.get("run_elapsed_s") is not None else (), dtype=np.float64)
        n_slots = int(run_ts.shape[0])
        if n_slots == 0:
            continue
        offset = int(seg.get("offset") or 0)
        tick_ts = seg.get("tick_elapsed_s") if seg.get("tick_elapsed_s") is not None else ()
        tick_vs = seg.get("tick_values") if seg.get("tick_values") is not None else ()

        # Resolve per-segment offset: explicit seg key -> per-capture dict -> scalar fallback
        if seg.get("time_offset_s") is not None:
            seg_offset = float(seg["time_offset_s"])
        elif isinstance(time_offset_s, Mapping):
            cid_raw = seg.get("capture_id")
            seg_offset = float(time_offset_s.get(int(cid_raw), 0.0)) if cid_raw is not None else 0.0
        else:
            seg_offset = float(time_offset_s or 0.0)

        run_ts_mono = np.maximum.accumulate(np.where(np.isfinite(run_ts), run_ts, 0.0))
        run_duration_s = float(run_ts_mono[-1])

        t_k, v_k = _shift_and_trim_ticks(
            tick_ts,
            tick_vs,
            time_offset_s=seg_offset,
            min_t_s=0.0,
            max_t_s=run_duration_s,
        )
        if t_k.size == 0:
            continue

        local_idxs = np.searchsorted(run_ts_mono, t_k, side="left")
        local_idxs = np.clip(local_idxs, 0, n_slots - 1)

        if emitted_any_run:
            out.append(None)

        for idx_pos, val in zip(local_idxs.tolist(), v_k.tolist()):
            out.append([int(offset + idx_pos), round(float(val), 3)])
        emitted_any_run = True

    return out


# --- 3. Backpressure-Aware Bottleneck Precedence Classifier ---


@dataclass(frozen=True)
class BottleneckResult:
    label: str
    severity: str  # "positive" | "info" | "warning" | "danger" | "neutral"
    severity_color: str  # CSS token (never hardcoded hex inside logic)
    primary_ratio_pct: float | None
    detail_text: str
    stage_breakdown: dict[str, float] = field(default_factory=dict)

    @property
    def badge_text(self) -> str:
        if self.primary_ratio_pct is not None and self.label not in ("Indeterminate",):
            return f"{self.label} · {self.primary_ratio_pct:.0f}%"
        return self.label


def _pos(val: float | int | None) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if (math.isfinite(f) and f > 0.0) else None
    except (TypeError, ValueError):
        return None


def _nonneg(val: float | int | None) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if (math.isfinite(f) and f >= 0.0) else None
    except (TypeError, ValueError):
        return None


def classify_bottleneck(
    frametime_ms: float | None,
    *,
    gpu_busy_ms: float | None = None,
    cpu_busy_ms: float | None = None,
    cpu_wait_ms: float | None = None,
    gpu_wait_ms: float | None = None,
    engine_gpu_ms: float | None = None,
    render_thread_ms: float | None = None,
    main_thread_ms: float | None = None,
    fps_cap: float | int | None = None,
) -> BottleneckResult:
    """Classify the primary frame-pacing bottleneck using backpressure-aware precedence.

    Never uses naive `max(main, render, gpu)` because GPU-bound workloads stall Main Thread
    on swapchain backpressure, making Main Thread report time equal to total frametime.
    """
    ft = _pos(frametime_ms)
    gb = _pos(gpu_busy_ms)
    cb = _pos(cpu_busy_ms)
    cw = _nonneg(cpu_wait_ms)
    gw = _nonneg(gpu_wait_ms)
    eg = _pos(engine_gpu_ms)
    rt = _pos(render_thread_ms)
    mt = _pos(main_thread_ms)
    cap = _pos(fps_cap)

    breakdown: dict[str, float] = {}
    if ft is not None:
        breakdown["Display FT"] = round(ft, 2)
    if gb is not None:
        breakdown["GPU Busy"] = round(gb, 2)
    if cb is not None:
        breakdown["CPU Busy"] = round(cb, 2)
    if cw is not None:
        breakdown["CPU Wait"] = round(cw, 2)
    if gw is not None:
        breakdown["GPU Wait"] = round(gw, 2)
    if mt is not None:
        breakdown["Main Thread"] = round(mt, 2)
    if rt is not None:
        breakdown["Render Thread"] = round(rt, 2)
    if eg is not None:
        breakdown["Engine GPU"] = round(eg, 2)

    if ft is None:
        return BottleneckResult(
            label="Indeterminate",
            severity="neutral",
            severity_color="var(--ll-text-subtle)",
            primary_ratio_pct=None,
            detail_text="Insufficient frametime data to classify bottleneck.",
            stage_breakdown=breakdown,
        )

    eff_gpu = gb if gb is not None else eg
    if eff_gpu is None and rt is None and mt is None and cb is None and cw is None:
        return BottleneckResult(
            label="Indeterminate",
            severity="neutral",
            severity_color="var(--ll-text-subtle)",
            primary_ratio_pct=None,
            detail_text="Only total frametime is recorded; attach GPU/CPU or engine thread metrics to classify.",
            stage_breakdown=breakdown,
        )

    gpu_ratio = (eff_gpu / ft) if eff_gpu is not None else None
    render_ratio = (rt / ft) if rt is not None else None
    main_ratio = (mt / ft) if mt is not None else None
    cpu_busy_ratio = (cb / ft) if cb is not None else None
    cpu_wait_ratio = (cw / ft) if cw is not None else None

    actual_fps = 1000.0 / ft
    matches_cap = cap is not None and abs(actual_fps - cap) / cap <= 0.03

    def _stage_summary_str() -> str:
        return " · ".join(f"{k} {v:.2f} ms" for k, v in breakdown.items())

    # 1. GPU-Bound (highest precedence — overrides swapchain-blocked Main Thread backpressure)
    if gpu_ratio is not None and gpu_ratio >= 0.88:
        pct = round(min(100.0, gpu_ratio * 100.0), 1)
        bp_note = (
            " (Main Thread is elevated due to GPU swapchain backpressure.)"
            if (main_ratio is not None and main_ratio >= 0.85)
            else ""
        )
        return BottleneckResult(
            label="GPU-Bound",
            severity="positive",
            severity_color="var(--ll-positive)",
            primary_ratio_pct=pct,
            detail_text=f"GPU active time accounts for {pct:.1f}% of frametime.{bp_note} {_stage_summary_str()}",
            stage_breakdown=breakdown,
        )

    # 2. Render-Thread-Bound (engine render thread saturated while GPU has headroom)
    if render_ratio is not None and render_ratio >= 0.85:
        pct = round(min(100.0, render_ratio * 100.0), 1)
        return BottleneckResult(
            label="Render-Thread-Bound",
            severity="warning",
            severity_color="var(--ll-warning)",
            primary_ratio_pct=pct,
            detail_text=f"Engine Render Thread accounts for {pct:.1f}% of frametime while GPU has headroom. {_stage_summary_str()}",
            stage_breakdown=breakdown,
        )

    # 3. Main-Thread-Bound (simulation/game thread saturated while GPU & Render Thread have headroom)
    if main_ratio is not None and main_ratio >= 0.85:
        pct = round(min(100.0, main_ratio * 100.0), 1)
        return BottleneckResult(
            label="Main-Thread-Bound",
            severity="warning",
            severity_color="var(--ll-warning)",
            primary_ratio_pct=pct,
            detail_text=f"Engine Main Thread accounts for {pct:.1f}% of frametime while GPU and Render Thread have headroom. {_stage_summary_str()}",
            stage_breakdown=breakdown,
        )

    # 4. Generic CPU-Bound (PresentMon CPU Busy fallback when engine thread counters aren't present/saturated)
    if cpu_busy_ratio is not None and cpu_busy_ratio >= 0.82:
        pct = round(min(100.0, cpu_busy_ratio * 100.0), 1)
        return BottleneckResult(
            label="CPU-Bound",
            severity="warning",
            severity_color="var(--ll-warning)",
            primary_ratio_pct=pct,
            detail_text=f"PresentMon CPU Busy accounts for {pct:.1f}% of frametime while GPU has headroom. {_stage_summary_str()}",
            stage_breakdown=breakdown,
        )

    # 5. Cap / Sync-Limited (headroom on GPU and CPU/threads, or high CPU Wait / matching FPS cap)
    gpu_low = gpu_ratio is None or gpu_ratio < 0.85
    stage_ratios = [r for r in (render_ratio, main_ratio, cpu_busy_ratio) if r is not None]
    threads_low = all(r < 0.80 for r in stage_ratios)
    has_any_active = (gpu_ratio is not None) or bool(stage_ratios)
    if gpu_low and (
        matches_cap
        or (cpu_wait_ratio is not None and cpu_wait_ratio >= 0.20)
        or (has_any_active and threads_low)
    ):
        if matches_cap and cap is not None:
            reason = f"Framerate ({actual_fps:.1f} FPS) matches configured {cap:g} FPS cap with GPU/CPU headroom."
            pct = round(min(100.0, gpu_ratio * 100.0), 1) if gpu_ratio is not None else None
        elif cpu_wait_ratio is not None and cpu_wait_ratio >= 0.20:
            pct = round(min(100.0, cpu_wait_ratio * 100.0), 1)
            reason = f"CPU Wait is {pct:.1f}% of frametime with GPU headroom (FPS cap or V-Sync pacing)."
        else:
            pct = round(min(100.0, gpu_ratio * 100.0), 1) if gpu_ratio is not None else None
            reason = "Both GPU and CPU/engine threads have substantial headroom (likely FPS cap, V-Sync, or external pacing)."
        return BottleneckResult(
            label="Cap / Sync-Limited",
            severity="info",
            severity_color="var(--ll-info)",
            primary_ratio_pct=pct,
            detail_text=f"{reason} {_stage_summary_str()}",
            stage_breakdown=breakdown,
        )

    # 6. Mixed / Balanced fallback (only when active GPU/CPU stage timings exist)
    if not has_any_active:
        return BottleneckResult(
            label="Indeterminate",
            severity="neutral",
            severity_color="var(--ll-text-subtle)",
            primary_ratio_pct=None,
            detail_text=f"Insufficient active GPU/CPU stage timings to classify bottleneck. {_stage_summary_str()}",
            stage_breakdown=breakdown,
        )
    pct = round(min(100.0, gpu_ratio * 100.0), 1) if gpu_ratio is not None else None
    return BottleneckResult(
        label="Mixed / Balanced",
        severity="neutral",
        severity_color="var(--ll-text-muted)",
        primary_ratio_pct=pct,
        detail_text=f"Workload sits near a balanced GPU/CPU boundary. {_stage_summary_str()}",
        stage_breakdown=breakdown,
    )
