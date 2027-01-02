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
    severity: str  # "positive" | "info" | "warning" | "danger" | "neutral" | "slate"
    severity_color: str  # CSS token (never hardcoded hex inside logic)
    primary_ratio_pct: float | None
    detail_text: str
    stage_breakdown: dict[str, float] = field(default_factory=dict)
    category: str = "indeterminate"
    badge_override: str | None = None

    @property
    def badge_text(self) -> str:
        if self.badge_override:
            return self.badge_override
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
    explicit_fps_cap: float | int | None = None,
    explicit_vsync_mode: str | None = None,
    display_fps_med: float | None = None,
    refresh_hz: float | None = None,
    gpu_busy_pct: float | None = None,
    cpu_busy_pct: float | None = None,
    cpu_wait_pct: float | None = None,
    sync_cap_result: Mapping[str, Any] | None = None,
) -> BottleneckResult:
    """Classify the primary frame-pacing bottleneck using limiter- and backpressure-aware precedence.

    Deterministic priority:
      1. GPU-Bound (GPU saturated >= 88%, always wins even if cap/V-Sync configured)
      2. V-Sync Limited (high/medium sync_cap vsync_fifo/vsync_mailbox OR explicit V-Sync @ refresh or refresh/2)
      3. Cap Limited (high/medium sync_cap fps_cap OR explicit fps_cap > 0 match)
      4. Render-Thread-Bound / Main-Thread-Bound (when engine thread counters are saturated)
      5. Wait / Limiter-Bound (CPU Wait >= 50% while CPU Busy < 60% with GPU headroom)
      6. CPU-Bound (active CPU saturation with GPU headroom)
      7. Mixed / Balanced or Indeterminate
    """
    ft = _pos(frametime_ms)
    gb = _pos(gpu_busy_ms)
    cb = _pos(cpu_busy_ms)
    cw = _nonneg(cpu_wait_ms)
    gw = _nonneg(gpu_wait_ms)
    eg = _pos(engine_gpu_ms)
    rt = _pos(render_thread_ms)
    mt = _pos(main_thread_ms)
    raw_cap = explicit_fps_cap if explicit_fps_cap is not None else fps_cap
    cap = _pos(raw_cap)
    hz = _pos(refresh_hz)

    eff_fps = _pos(display_fps_med)
    if eff_fps is None and ft is not None:
        eff_fps = 1000.0 / ft
    if ft is None and eff_fps is not None:
        ft = 1000.0 / eff_fps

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

    eff_gpu = gb if gb is not None else eg
    gpu_pct_in = _nonneg(gpu_busy_pct)
    cpu_busy_pct_in = _nonneg(cpu_busy_pct)
    cpu_wait_pct_in = _nonneg(cpu_wait_pct)

    gpu_ratio = (eff_gpu / ft) if (eff_gpu is not None and ft is not None) else (
        (gpu_pct_in / 100.0) if gpu_pct_in is not None else None
    )
    eff_gpu_pct = (
        round(min(100.0, gpu_ratio * 100.0), 1)
        if gpu_ratio is not None
        else (round(min(100.0, gpu_pct_in), 1) if gpu_pct_in is not None else None)
    )
    if gpu_pct_in is not None and eff_gpu_pct is not None:
        # Respect explicit gpu_busy_pct saturation if GPU Work Index / load is passed directly
        eff_gpu_pct = max(eff_gpu_pct, round(min(100.0, gpu_pct_in), 1)) if gpu_pct_in >= 88.0 else eff_gpu_pct

    render_ratio = (rt / ft) if (rt is not None and ft is not None) else None
    main_ratio = (mt / ft) if (mt is not None and ft is not None) else None
    cpu_busy_ratio = (cb / ft) if (cb is not None and ft is not None) else (
        (cpu_busy_pct_in / 100.0) if cpu_busy_pct_in is not None else None
    )
    cpu_wait_ratio = (cw / ft) if (cw is not None and ft is not None) else (
        (cpu_wait_pct_in / 100.0) if cpu_wait_pct_in is not None else None
    )
    eff_cpu_busy_pct = round(min(100.0, cpu_busy_ratio * 100.0), 1) if cpu_busy_ratio is not None else None
    eff_cpu_wait_pct = round(min(100.0, cpu_wait_ratio * 100.0), 1) if cpu_wait_ratio is not None else None

    sc_regime = str(sync_cap_result.get("regime") or "").strip().lower() if isinstance(sync_cap_result, Mapping) else ""
    sc_conf = str(sync_cap_result.get("confidence") or "").strip().lower() if isinstance(sync_cap_result, Mapping) else ""
    sc_evidence = [
        str(x).strip()
        for x in (sync_cap_result.get("evidence") or ())
        if str(x).strip()
    ] if isinstance(sync_cap_result, Mapping) else []

    if ft is None and eff_gpu_pct is None and eff_cpu_busy_pct is None and eff_cpu_wait_pct is None and not sc_regime:
        return BottleneckResult(
            label="Indeterminate",
            severity="neutral",
            severity_color="var(--ll-text-subtle)",
            primary_ratio_pct=None,
            detail_text="Insufficient frametime data to classify bottleneck.",
            stage_breakdown=breakdown,
            category="indeterminate",
        )

    has_any_signal = any(
        x is not None
        for x in (eff_gpu, rt, mt, cb, cw, gpu_pct_in, cpu_busy_pct_in, cpu_wait_pct_in)
    ) or sc_regime in ("vsync_fifo", "vsync_mailbox", "fps_cap")
    if not has_any_signal:
        return BottleneckResult(
            label="Indeterminate",
            severity="neutral",
            severity_color="var(--ll-text-subtle)",
            primary_ratio_pct=None,
            detail_text="Only total frametime is recorded; attach GPU/CPU or engine thread metrics to classify.",
            stage_breakdown=breakdown,
            category="indeterminate",
        )

    def _telemetry_summary_str() -> str:
        bits: list[str] = []
        if eff_gpu_pct is not None:
            bits.append(f"GPU Busy {eff_gpu_pct:.1f}%")
        if eff_cpu_busy_pct is not None:
            bits.append(f"CPU Busy {eff_cpu_busy_pct:.1f}%")
        if eff_cpu_wait_pct is not None:
            bits.append(f"CPU Wait {eff_cpu_wait_pct:.1f}%")
        stage_s = " · ".join(f"{k} {v:.2f} ms" for k, v in breakdown.items())
        if stage_s:
            bits.append(stage_s)
        if sc_evidence:
            bits.append("Limiter: " + " · ".join(sc_evidence))
        return " | ".join(bits)

    # 1. GPU-Bound (highest precedence — overrides swapchain-blocked Main Thread backpressure and any configured cap/V-Sync)
    gpu_saturated = (
        (gpu_ratio is not None and gpu_ratio >= 0.88)
        or (gpu_pct_in is not None and gpu_pct_in >= 88.0)
    )
    if gpu_saturated:
        pct = eff_gpu_pct if eff_gpu_pct is not None else 100.0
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
            detail_text=f"GPU active time accounts for {pct:.1f}% of frametime.{bp_note} {_telemetry_summary_str()}",
            stage_breakdown=breakdown,
            category="gpu_bound",
        )

    # 2. V-Sync Limited (not GPU-saturated; heuristic or explicit V-Sync matched to refresh or half-refresh)
    vs_norm = str(explicit_vsync_mode or "").strip().upper()
    explicit_vsync_on = vs_norm in ("ON", "DOUBLE_BUFFER", "TRIPLE_BUFFER", "MAILBOX", "FIFO")
    near_vsync_hz = (
        explicit_vsync_on
        and hz is not None
        and eff_fps is not None
        and (
            abs(eff_fps - hz) / hz <= 0.03
            or abs(eff_fps - (hz * 0.5)) / (hz * 0.5) <= 0.03
        )
    )
    heur_vsync = sc_regime in ("vsync_fifo", "vsync_mailbox") and sc_conf in ("high", "medium")
    if heur_vsync or near_vsync_hz:
        hz_lbl = f"{int(round(hz))} Hz" if hz is not None else (f"~{int(round(eff_fps))} FPS" if eff_fps is not None else "")
        badge = f"V-Sync Limited · {hz_lbl}" if hz_lbl else "V-Sync Limited"
        return BottleneckResult(
            label="V-Sync Limited",
            severity="info",
            severity_color="var(--ll-info)",
            primary_ratio_pct=eff_gpu_pct,
            detail_text=f"Framerate is paced by display V-Sync with GPU headroom. {_telemetry_summary_str()}",
            stage_breakdown=breakdown,
            category="vsync_limited",
            badge_override=badge,
        )

    # 3. Cap Limited (not GPU-saturated; heuristic fps_cap or explicit fps_cap > 0 matched)
    matches_explicit_cap = (
        cap is not None
        and eff_fps is not None
        and abs(eff_fps - cap) / cap <= 0.03
    )
    heur_cap = sc_regime == "fps_cap" and sc_conf in ("high", "medium")
    if heur_cap or matches_explicit_cap:
        cap_disp = int(round(eff_fps)) if eff_fps is not None else (int(round(cap)) if cap is not None else None)
        badge = f"Cap Limited · ~{cap_disp} FPS" if cap_disp is not None else "Cap Limited"
        return BottleneckResult(
            label="Cap Limited",
            severity="info",
            severity_color="var(--ll-info)",
            primary_ratio_pct=eff_gpu_pct,
            detail_text=f"Framerate is limited by an active framerate cap with GPU headroom. {_telemetry_summary_str()}",
            stage_breakdown=breakdown,
            category="cap_limited",
            badge_override=badge,
        )

    # 4. Render-Thread-Bound (engine render thread saturated while GPU has headroom)
    if render_ratio is not None and render_ratio >= 0.85:
        pct = round(min(100.0, render_ratio * 100.0), 1)
        return BottleneckResult(
            label="Render-Thread-Bound",
            severity="warning",
            severity_color="var(--ll-warning)",
            primary_ratio_pct=pct,
            detail_text=f"Engine Render Thread accounts for {pct:.1f}% of frametime while GPU has headroom. {_telemetry_summary_str()}",
            stage_breakdown=breakdown,
            category="render_thread_bound",
        )

    # 5. Main-Thread-Bound (simulation/game thread saturated while GPU & Render Thread have headroom)
    if main_ratio is not None and main_ratio >= 0.85:
        pct = round(min(100.0, main_ratio * 100.0), 1)
        return BottleneckResult(
            label="Main-Thread-Bound",
            severity="warning",
            severity_color="var(--ll-warning)",
            primary_ratio_pct=pct,
            detail_text=f"Engine Main Thread accounts for {pct:.1f}% of frametime while GPU and Render Thread have headroom. {_telemetry_summary_str()}",
            stage_breakdown=breakdown,
            category="main_thread_bound",
        )

    # 6. Wait / Limiter-Bound (CPU primarily sleeping/waiting rather than compute/memory-saturated)
    if (
        eff_cpu_wait_pct is not None
        and eff_cpu_wait_pct >= 50.0
        and (eff_cpu_busy_pct is None or eff_cpu_busy_pct < 60.0)
    ):
        pct = round(min(100.0, eff_cpu_wait_pct), 1)
        return BottleneckResult(
            label="Wait / Limiter-Bound",
            severity="slate",
            severity_color="var(--ll-text-muted)",
            primary_ratio_pct=pct,
            detail_text=(
                f"CPU spent {pct:.1f}% of frame time waiting/sleeping rather than compute- or memory-saturated "
                f"(likely an unrecognized frame limiter, engine throttle, or external sync). {_telemetry_summary_str()}"
            ),
            stage_breakdown=breakdown,
            category="wait_limited",
            badge_override=f"Wait / Limiter-Bound · {int(round(pct))}%",
        )

    # 7. CPU-Bound (active CPU work driving the frame while GPU has headroom)
    if eff_cpu_busy_pct is not None and eff_cpu_busy_pct >= 82.0:
        pct = round(min(100.0, eff_cpu_busy_pct), 1)
        return BottleneckResult(
            label="CPU-Bound",
            severity="warning",
            severity_color="var(--ll-warning)",
            primary_ratio_pct=pct,
            detail_text=f"PresentMon CPU Busy accounts for {pct:.1f}% of frametime while GPU has headroom. {_telemetry_summary_str()}",
            stage_breakdown=breakdown,
            category="cpu_bound",
        )

    # 8. Mixed / Balanced fallback (only when active GPU/CPU stage timings exist)
    stage_ratios = [r for r in (render_ratio, main_ratio, cpu_busy_ratio) if r is not None]
    has_any_active = (gpu_ratio is not None) or bool(stage_ratios)
    if not has_any_active:
        return BottleneckResult(
            label="Indeterminate",
            severity="neutral",
            severity_color="var(--ll-text-subtle)",
            primary_ratio_pct=None,
            detail_text=f"Insufficient active GPU/CPU stage timings to classify bottleneck. {_telemetry_summary_str()}",
            stage_breakdown=breakdown,
            category="indeterminate",
        )
    pct = eff_gpu_pct
    return BottleneckResult(
        label="Mixed / Balanced",
        severity="neutral",
        severity_color="var(--ll-text-muted)",
        primary_ratio_pct=pct,
        detail_text=f"Workload sits near a balanced GPU/CPU boundary. {_telemetry_summary_str()}",
        stage_breakdown=breakdown,
        category="mixed",
    )
