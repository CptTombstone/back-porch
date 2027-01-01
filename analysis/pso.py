"""Hardware-agnostic, impact-based 3-tier PresentMon PSO compilation & frametime spike classifier.

Shared single source of truth across:
  - Live Native DirectComposition Overlay (`capture/overlay_live.py`, `capture/overlay_client.py`)
  - Saved PresentMon Capture Analysis & Workbench UI (`services.py`, `stats.py`, `ui/workbench.py`)

Zero UI / NiceGUI / SQLite imports.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Shared Self-Scaling & P95-Anchored Thresholds
# ---------------------------------------------------------------------------

MICRO_CHURN_AVG_MS: float = 0.75
MIN_EVENT_MS: float = 1.0
HITCH_MULTIPLIER: float = 2.0
HITCH_P95_MULTIPLIER: float = 1.5
HITCH_P95_FLOOR_DELTA_MS: float = 10.0
HITCH_FLOOR_DELTA_MS: float = 6.0
STALL_PSO_BUDGET_FRACTION: float = 0.25
STALL_MIN_AVG_MS: float = 1.0
STALL_BURST_MIN_AVG_MS: float = 0.50
STALL_BURST_FLOOR_MS: float = 8.0
STALL_BURST_EXCESS_FRACTION: float = 0.25
WARMUP_MIN_MS: float = 150.0
WARMUP_DUTY_RATIO: float = 0.025


def compute_hitch_threshold_ms(
    med_ms: float | None,
    p95_ms: float | None = None,
    *,
    med_mult: float = HITCH_MULTIPLIER,
    p95_mult: float = HITCH_P95_MULTIPLIER,
    p95_floor_delta_ms: float = HITCH_P95_FLOOR_DELTA_MS,
    fallback_delta_ms: float = HITCH_FLOOR_DELTA_MS,
) -> float | None:
    """Return the Frame-Gen-proof P95-anchored frametime hitch threshold.

    - When steady-state `p95_ms` is available:
      `max(2.0 * med_ms, 1.5 * p95_ms, p95_ms + 10.0)`
    - Fallback when `p95_ms` is unavailable:
      `max(2.0 * med_ms, med_ms + 6.0)`
    """
    m = _finite_pos(med_ms)
    if m is None:
        return None
    p95 = _finite_pos(p95_ms)
    if p95 is not None:
        return max(float(med_mult) * m, float(p95_mult) * p95, p95 + float(p95_floor_delta_ms))
    return max(float(med_mult) * m, m + float(fallback_delta_ms))


def hitch_threshold(med_ms: float, p95_ms: float | None = None) -> float:
    """Convenience wrapper returning a float hitch threshold for positive `med_ms`."""
    res = compute_hitch_threshold_ms(med_ms, p95_ms)
    if res is not None:
        return res
    m = float(med_ms)
    return max(HITCH_MULTIPLIER * m, m + HITCH_FLOOR_DELTA_MS)


def _finite_pos(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f > 0.0) else None


def _finite_nonneg(val: Any) -> float:
    if val is None:
        return 0.0
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    return f if (math.isfinite(f) and f > 0.0) else 0.0


def _nonneg_int(val: Any) -> int:
    if val is None:
        return 0
    try:
        i = int(val)
    except (TypeError, ValueError):
        return 0
    return i if i > 0 else 0


def _is_nontrivial_warmup_work(pso_count: int, pso_ms: float) -> bool:
    """True when PSO work is real compilation rather than sub-millisecond cache-hit micro-churn."""
    if pso_count <= 0 or pso_ms < MIN_EVENT_MS:
        return False
    return (pso_ms / float(pso_count)) >= MICRO_CHURN_AVG_MS


def is_non_churn_pso_stall_work(
    pso_count: int,
    pso_ms: float,
    base_med_ms: float,
    excess_ms: float = 0.0,
) -> bool:
    """Strict non-churn gate for attributing a frame hitch to shader PSO compilation.

    - Rejects immediately if `pso_count <= 0` or `pso_ms < max(1.0, 0.25 * base_med_ms)`.
    - Qualifies ONLY when:
      * `avg_ms_per_pso >= 1.0 ms` (genuine per-shader compile duration), OR
      * `avg_ms_per_pso >= 0.50 ms` AND `pso_ms >= max(8.0, 0.25 * excess_ms)`
        (heavy synchronous burst of moderate shaders — strictly excluding
        `0.20–0.45 ms/event` cache-hit churn).
    """
    if pso_count <= 0 or not math.isfinite(base_med_ms) or base_med_ms <= 0.0:
        return False
    if not math.isfinite(pso_ms) or pso_ms < max(MIN_EVENT_MS, STALL_PSO_BUDGET_FRACTION * base_med_ms):
        return False
    avg_ms = pso_ms / float(pso_count)
    if avg_ms >= STALL_MIN_AVG_MS:
        return True
    eff_excess = max(0.0, float(excess_ms)) if math.isfinite(float(excess_ms)) else 0.0
    if avg_ms >= STALL_BURST_MIN_AVG_MS and pso_ms >= max(STALL_BURST_FLOOR_MS, STALL_BURST_EXCESS_FRACTION * eff_excess):
        return True
    return False


def _median_and_p95_positive(values: Sequence[float] | np.ndarray | None) -> tuple[float | None, float | None]:
    if values is None:
        return None, None
    if isinstance(values, np.ndarray):
        arr = values.astype(np.float64, copy=False)
        mask = np.isfinite(arr) & (arr > 0.0)
        if not np.any(mask):
            return None, None
        valid = arr[mask]
        return float(np.percentile(valid, 50)), float(np.percentile(valid, 95))
    if len(values) == 0:
        return None, None
    valid_list = [v for v in (_finite_pos(x) for x in values) if v is not None]
    if not valid_list:
        return None, None
    valid = np.asarray(valid_list, dtype=np.float64)
    return float(np.percentile(valid, 50)), float(np.percentile(valid, 95))


# ---------------------------------------------------------------------------
# Shared P95-Anchored Display Frametime Spike Detector
# ---------------------------------------------------------------------------


def detect_frametime_spikes(display_ft_ms: Sequence[float] | np.ndarray | None) -> dict[str, Any]:
    """Detect transient Display frametime spikes above the P95-anchored operating envelope."""
    if display_ft_ms is None:
        return {
            "spike_count": 0,
            "spike_indices": [],
            "threshold_ms": None,
            "med_ms": None,
            "p95_ms": None,
            "max_spike_ms": None,
        }

    if isinstance(display_ft_ms, np.ndarray):
        arr = display_ft_ms.astype(np.float64, copy=False)
    else:
        if len(display_ft_ms) == 0:
            return {
                "spike_count": 0,
                "spike_indices": [],
                "threshold_ms": None,
                "med_ms": None,
                "p95_ms": None,
                "max_spike_ms": None,
            }
        arr = np.asarray(
            [np.nan if _finite_pos(x) is None else float(x) for x in display_ft_ms],
            dtype=np.float64,
        )

    valid_mask = np.isfinite(arr) & (arr > 0.0)
    if int(np.count_nonzero(valid_mask)) == 0:
        return {
            "spike_count": 0,
            "spike_indices": [],
            "threshold_ms": None,
            "med_ms": None,
            "p95_ms": None,
            "max_spike_ms": None,
        }

    valid = arr[valid_mask]
    med_ms = float(np.percentile(valid, 50))
    p95_ms = float(np.percentile(valid, 95))
    threshold_ms = compute_hitch_threshold_ms(med_ms, p95_ms)
    if threshold_ms is None:
        return {
            "spike_count": 0,
            "spike_indices": [],
            "threshold_ms": None,
            "med_ms": round(med_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "max_spike_ms": None,
        }

    hit_mask = valid_mask & (arr >= threshold_ms)
    hit_indices = [int(i) for i in np.flatnonzero(hit_mask).tolist()]
    max_spike = float(np.max(arr[hit_mask])) if hit_indices else None

    return {
        "spike_count": len(hit_indices),
        "spike_indices": hit_indices,
        "threshold_ms": round(threshold_ms, 2),
        "med_ms": round(med_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "max_spike_ms": round(max_spike, 2) if max_spike is not None else None,
    }


# ---------------------------------------------------------------------------
# Tiered Classifier: Live Rolling Ring-Buffer Window
# ---------------------------------------------------------------------------


def classify_live_pso_window(
    buckets: Sequence[Mapping[str, Any]],
    *,
    display_med_ms: float | None,
    present_med_ms: float | None,
    display_p95_ms: float | None = None,
    present_p95_ms: float | None = None,
    window_duration_s: float = 6.0,
) -> dict[str, Any]:
    """Classify rolling live frametime ring-buffer buckets into 'none' | 'warmup' | 'stall'."""
    d_med = _finite_pos(display_med_ms)
    p_med = _finite_pos(present_med_ms)
    d_p95 = _finite_pos(display_p95_ms)
    p_p95 = _finite_pos(present_p95_ms)

    norm: list[tuple[float | None, float | None, int, float]] = []
    for b in buckets or ():
        d_max = _finite_pos(b.get("display_max"))
        p_max = _finite_pos(b.get("present_max"))
        cnt = _nonneg_int(b.get("pso_count"))
        ms = _finite_nonneg(b.get("pso_ms"))
        norm.append((d_max, p_max, cnt, ms))

    # Derive steady-state P95 from visible buckets only if caller did not supply per-frame P95
    if d_p95 is None and d_med is not None:
        d_vals = [x[0] for x in norm if x[0] is not None]
        if len(d_vals) >= 10:
            d_p95 = float(np.percentile(np.asarray(d_vals, dtype=np.float64), 95))
    if p_p95 is None and p_med is not None:
        p_vals = [x[1] for x in norm if x[1] is not None]
        if len(p_vals) >= 10:
            p_p95 = float(np.percentile(np.asarray(p_vals, dtype=np.float64), 95))

    d_thresh = compute_hitch_threshold_ms(d_med, d_p95)
    p_thresh = compute_hitch_threshold_ms(p_med, p_p95)

    n = len(norm)
    raw_pso_count = 0
    raw_pso_ms = 0.0
    warmup_count = 0
    warmup_ms = 0.0
    stall_count = 0
    stall_pso_ms = 0.0
    worst_stall_ft_ms: float | None = None
    stall_bucket_set: set[int] = set()

    for i, (d_max, p_max, cnt, ms) in enumerate(norm):
        if cnt <= 0:
            continue
        raw_pso_count += cnt
        raw_pso_ms += ms

        if _is_nontrivial_warmup_work(cnt, ms):
            warmup_count += cnt
            warmup_ms += ms

        # Check bucket i and i + 1 (1-bucket adjacency for end-of-bucket compile -> next swap hitch)
        d0 = d_max
        p0 = p_max
        d1 = norm[i + 1][0] if (i + 1 < n) else None
        p1 = norm[i + 1][1] if (i + 1 < n) else None

        disp_cands = [(i, d0)] if d0 is not None else []
        if d1 is not None:
            disp_cands.append((i + 1, d1))
        pres_cands = [(i, p0)] if p0 is not None else []
        if p1 is not None:
            pres_cands.append((i + 1, p1))

        disp_best_idx, disp_peak = max(disp_cands, key=lambda kv: kv[1]) if disp_cands else (None, None)
        pres_best_idx, pres_peak = max(pres_cands, key=lambda kv: kv[1]) if pres_cands else (None, None)

        d_base_p95 = d_p95 if d_p95 is not None else (d_med or 0.0)
        p_base_p95 = p_p95 if p_p95 is not None else (p_med or 0.0)

        disp_hitched = (
            d_med is not None
            and d_thresh is not None
            and disp_peak is not None
            and disp_peak >= d_thresh
            and is_non_churn_pso_stall_work(cnt, ms, d_med, max(0.0, disp_peak - d_base_p95))
        )
        pres_hitched = (
            p_med is not None
            and p_thresh is not None
            and pres_peak is not None
            and pres_peak >= p_thresh
            and is_non_churn_pso_stall_work(cnt, ms, p_med, max(0.0, pres_peak - p_base_p95))
        )

        if disp_hitched or pres_hitched:
            stall_count += 1
            stall_pso_ms += ms
            peaks = []
            if disp_hitched and disp_peak is not None:
                peaks.append(disp_peak)
                if disp_best_idx is not None:
                    stall_bucket_set.add(int(disp_best_idx))
            if pres_hitched and pres_peak is not None:
                peaks.append(pres_peak)
                if pres_best_idx is not None:
                    stall_bucket_set.add(int(pres_best_idx))
            stall_bucket_set.add(i)
            if peaks:
                peak_ft = max(peaks)
                if worst_stall_ft_ms is None or peak_ft > worst_stall_ft_ms:
                    worst_stall_ft_ms = peak_ft

    win_ms = max(0.0, float(window_duration_s or 0.0) * 1000.0)
    if stall_count > 0:
        severity = "stall"
    elif warmup_count > 0 and (
        warmup_ms >= WARMUP_MIN_MS
        or (win_ms > 0.0 and (warmup_ms / win_ms) >= WARMUP_DUTY_RATIO)
    ):
        severity = "warmup"
    else:
        severity = "none"

    return {
        "severity": severity,
        "stall_count": stall_count,
        "worst_stall_ft_ms": round(worst_stall_ft_ms, 2) if worst_stall_ft_ms is not None else None,
        "stall_pso_ms": round(stall_pso_ms, 2),
        "stall_bucket_indices": sorted(stall_bucket_set),
        "warmup_count": warmup_count,
        "warmup_ms": round(warmup_ms, 2),
        "raw_pso_count": raw_pso_count,
        "raw_pso_ms": round(raw_pso_ms, 2),
    }


# ---------------------------------------------------------------------------
# Tiered Classifier: Saved Capture Per-Frame Series
# ---------------------------------------------------------------------------


def classify_capture_pso_series(
    display_ft_ms: Sequence[float] | np.ndarray | None,
    present_ft_ms: Sequence[float] | np.ndarray | None,
    pso_events: Sequence[Mapping[str, Any]],
    *,
    capture_duration_s: float | None = None,
    raw_total_count: int | None = None,
    raw_total_ms: float | None = None,
    frame_indices: Sequence[int] | np.ndarray | None = None,
    time_origin_s: float | None = None,
) -> dict[str, Any]:
    """Correlate sparse per-frame PSO events against Display & Present frametimes using P95-anchored thresholds."""
    d_med, d_p95 = _median_and_p95_positive(display_ft_ms)
    p_med, p_p95 = _median_and_p95_positive(present_ft_ms)
    d_thresh = compute_hitch_threshold_ms(d_med, d_p95)
    p_thresh = compute_hitch_threshold_ms(p_med, p_p95)

    d_len = len(display_ft_ms) if display_ft_ms is not None else 0
    p_len = len(present_ft_ms) if present_ft_ms is not None else 0

    fidx_to_pos: dict[int, int] | None = None
    if frame_indices is not None and len(frame_indices) > 0:
        fidx_to_pos = {}
        for pos, fidx in enumerate(frame_indices):
            try:
                fidx_to_pos[int(fidx)] = pos
            except (TypeError, ValueError):
                continue

    def _lookup(arr: Sequence[float] | np.ndarray | None, length: int, fidx: int) -> float | None:
        if arr is None or length <= 0:
            return None
        if fidx_to_pos is not None:
            pos = fidx_to_pos.get(fidx)
            if pos is None or pos < 0 or pos >= length:
                return None
            return _finite_pos(arr[pos])
        if fidx < 0 or fidx >= length:
            return None
        return _finite_pos(arr[fidx])

    raw_sum_count = 0
    raw_sum_ms = 0.0
    warmup_count = 0
    warmup_ms = 0.0
    stall_pso_ms = 0.0
    worst_stall_ft_ms: float | None = None
    stall_frame_indices: list[int] = []
    stall_times_s: list[float] = []
    stall_details: list[dict[str, Any]] = []

    d_base_p95 = d_p95 if d_p95 is not None else (d_med or 0.0)
    p_base_p95 = p_p95 if p_p95 is not None else (p_med or 0.0)

    for ev in pso_events or ():
        cnt = _nonneg_int(ev.get("pso_count", ev.get("pso_compile_count")))
        if cnt <= 0:
            continue
        ms = _finite_nonneg(ev.get("pso_ms", ev.get("pso_compile_ms")))
        try:
            fidx = int(ev.get("frame_idx", -1))
        except (TypeError, ValueError):
            fidx = -1
        t_raw = ev.get("time_s", ev.get("time_in_seconds"))
        try:
            t_val = float(t_raw) if t_raw is not None and math.isfinite(float(t_raw)) else 0.0
        except (TypeError, ValueError):
            t_val = 0.0

        raw_sum_count += cnt
        raw_sum_ms += ms

        if _is_nontrivial_warmup_work(cnt, ms):
            warmup_count += cnt
            warmup_ms += ms

        if fidx < 0:
            continue

        # Check frame_idx and frame_idx + 1 on Display (1-frame presentation pipeline offset)
        d0 = _lookup(display_ft_ms, d_len, fidx)
        d1 = _lookup(display_ft_ms, d_len, fidx + 1)
        disp_cands = [v for v in (d0, d1) if v is not None]
        disp_peak = max(disp_cands) if disp_cands else None

        p0 = _lookup(present_ft_ms, p_len, fidx)
        pres_peak = p0

        disp_hitched = (
            d_med is not None
            and d_thresh is not None
            and disp_peak is not None
            and disp_peak >= d_thresh
            and is_non_churn_pso_stall_work(cnt, ms, d_med, max(0.0, disp_peak - d_base_p95))
        )
        pres_hitched = (
            p_med is not None
            and p_thresh is not None
            and pres_peak is not None
            and pres_peak >= p_thresh
            and is_non_churn_pso_stall_work(cnt, ms, p_med, max(0.0, pres_peak - p_base_p95))
        )

        if disp_hitched or pres_hitched:
            stall_pso_ms += ms
            peaks: list[float] = []
            if disp_hitched and disp_peak is not None:
                peaks.append(disp_peak)
            if pres_hitched and pres_peak is not None:
                peaks.append(pres_peak)
            peak_ft = max(peaks) if peaks else 0.0
            if peak_ft > 0.0 and (worst_stall_ft_ms is None or peak_ft > worst_stall_ft_ms):
                worst_stall_ft_ms = peak_ft

            elapsed_s = (
                max(0.0, t_val - float(time_origin_s))
                if (time_origin_s is not None and math.isfinite(float(time_origin_s)))
                else t_val
            )
            channel = "both" if (disp_hitched and pres_hitched) else ("display" if disp_hitched else "present")
            stall_frame_indices.append(fidx)
            stall_times_s.append(round(elapsed_s, 4))
            stall_details.append(
                {
                    "frame_idx": fidx,
                    "time_s": round(t_val, 4),
                    "elapsed_s": round(elapsed_s, 4),
                    "pso_count": cnt,
                    "pso_ms": round(ms, 2),
                    "display_ft_ms": round(disp_peak, 2) if disp_peak is not None else None,
                    "present_ft_ms": round(pres_peak, 2) if pres_peak is not None else None,
                    "worst_ft_ms": round(peak_ft, 2),
                    "channel": channel,
                }
            )

    eff_raw_count = _nonneg_int(raw_total_count) if raw_total_count is not None else raw_sum_count
    eff_raw_ms = _finite_nonneg(raw_total_ms) if raw_total_ms is not None else raw_sum_ms

    # Estimate capture duration if not explicitly passed
    dur_s = _finite_pos(capture_duration_s)
    if dur_s is None:
        if display_ft_ms is not None and d_len > 0:
            arr_d = np.asarray(display_ft_ms, dtype=np.float64)
            valid_d = arr_d[np.isfinite(arr_d) & (arr_d > 0.0)]
            if valid_d.size > 0:
                dur_s = float(np.sum(valid_d)) / 1000.0
        elif present_ft_ms is not None and p_len > 0:
            arr_p = np.asarray(present_ft_ms, dtype=np.float64)
            valid_p = arr_p[np.isfinite(arr_p) & (arr_p > 0.0)]
            if valid_p.size > 0:
                dur_s = float(np.sum(valid_p)) / 1000.0

    dur_ms = (dur_s * 1000.0) if (dur_s is not None and dur_s > 0.0) else 0.0
    stall_count = len(stall_frame_indices)

    if stall_count > 0:
        severity = "stall"
    elif warmup_count > 0 and (
        warmup_ms >= WARMUP_MIN_MS
        or (dur_ms > 0.0 and (warmup_ms / dur_ms) >= WARMUP_DUTY_RATIO)
    ):
        severity = "warmup"
    else:
        severity = "none"

    return {
        "severity": severity,
        "stall_count": stall_count,
        "worst_stall_ft_ms": round(worst_stall_ft_ms, 2) if worst_stall_ft_ms is not None else None,
        "stall_pso_ms": round(stall_pso_ms, 2),
        "warmup_count": warmup_count,
        "warmup_ms": round(warmup_ms, 2),
        "raw_pso_count": eff_raw_count,
        "raw_pso_ms": round(eff_raw_ms, 2),
        "stall_frame_indices": stall_frame_indices,
        "stall_times_s": stall_times_s,
        "stall_details": stall_details,
        "is_legacy_summary": False,
    }


def classify_legacy_pso_summary(
    raw_count: int | None,
    raw_ms: float | None,
    capture_duration_s: float | None = None,
) -> dict[str, Any]:
    """Conservative fallback for historical captures that lack a per-frame `sat_pm_pso_series` blob."""
    cnt = _nonneg_int(raw_count)
    ms = _finite_nonneg(raw_ms)
    if cnt <= 0:
        return {
            "severity": "none",
            "stall_count": 0,
            "worst_stall_ft_ms": None,
            "stall_pso_ms": 0.0,
            "warmup_count": 0,
            "warmup_ms": 0.0,
            "raw_pso_count": 0,
            "raw_pso_ms": 0.0,
            "stall_frame_indices": [],
            "stall_times_s": [],
            "stall_details": [],
            "is_legacy_summary": True,
        }

    # Suppress micro-churn when total compile ms is known and average cost < 0.75 ms/event
    if raw_ms is not None and ms > 0.0 and (ms / float(cnt)) < MICRO_CHURN_AVG_MS:
        return {
            "severity": "none",
            "stall_count": 0,
            "worst_stall_ft_ms": None,
            "stall_pso_ms": 0.0,
            "warmup_count": 0,
            "warmup_ms": 0.0,
            "raw_pso_count": cnt,
            "raw_pso_ms": round(ms, 2),
            "stall_frame_indices": [],
            "stall_times_s": [],
            "stall_details": [],
            "is_legacy_summary": True,
        }

    return {
        "severity": "warmup",
        "stall_count": 0,
        "worst_stall_ft_ms": None,
        "stall_pso_ms": 0.0,
        "warmup_count": cnt,
        "warmup_ms": round(ms, 2),
        "raw_pso_count": cnt,
        "raw_pso_ms": round(ms, 2),
        "stall_frame_indices": [],
        "stall_times_s": [],
        "stall_details": [],
        "is_legacy_summary": True,
    }


def compact_pso_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    """Return lightweight scalar summary (no per-frame lists) suitable for SQLite metadata JSON."""
    return {
        "severity": str(result.get("severity") or "none"),
        "stall_count": int(result.get("stall_count") or 0),
        "worst_stall_ft_ms": result.get("worst_stall_ft_ms"),
        "stall_pso_ms": float(result.get("stall_pso_ms") or 0.0),
        "warmup_count": int(result.get("warmup_count") or 0),
        "warmup_ms": float(result.get("warmup_ms") or 0.0),
        "raw_pso_count": int(result.get("raw_pso_count") or 0),
        "raw_pso_ms": float(result.get("raw_pso_ms") or 0.0),
        "is_legacy_summary": bool(result.get("is_legacy_summary", False)),
    }


# ---------------------------------------------------------------------------
# Shared Text Formatters (Live Overlay + Saved Captures)
# ---------------------------------------------------------------------------


def format_live_pso_banner_text(result: Mapping[str, Any] | None) -> str:
    """Format concise HUD text for a live `classify_live_pso_window` result."""
    if not isinstance(result, Mapping):
        return ""
    sev = str(result.get("severity") or "none").strip().lower()
    if sev == "stall":
        sc = _nonneg_int(result.get("stall_count"))
        noun = "hitch" if sc == 1 else "hitches"
        peak = _finite_pos(result.get("worst_stall_ft_ms"))
        if peak is not None:
            peak_part = f" ({peak:.1f} ms)" if sc == 1 else f" (peak {peak:.1f} ms)"
        else:
            peak_part = ""
        return f"PSO STALL \u00b7 {sc:,} {noun}{peak_part}"
    if sev == "warmup":
        wc = _nonneg_int(result.get("warmup_count"))
        wms = _finite_nonneg(result.get("warmup_ms"))
        noun = "shader" if wc == 1 else "shaders"
        ms_part = f" ({wms:.0f} ms)" if wms >= 10.0 else (f" ({wms:.1f} ms)" if wms > 0.0 else "")
        return f"PSO WARMUP \u00b7 {wc:,} {noun}{ms_part}"
    return ""


def format_saved_pso_badge(result: Mapping[str, Any] | None) -> dict[str, str] | None:
    """Format saved-capture badge label and rich tooltip from a classified PSO dict (None when 'none')."""
    if not isinstance(result, Mapping):
        return None
    sev = str(result.get("severity") or "none").strip().lower()
    if sev not in ("warmup", "stall"):
        return None

    raw_cnt = _nonneg_int(result.get("raw_pso_count"))
    raw_ms = _finite_nonneg(result.get("raw_pso_ms"))
    w_cnt = _nonneg_int(result.get("warmup_count"))
    w_ms = _finite_nonneg(result.get("warmup_ms"))
    is_legacy = bool(result.get("is_legacy_summary", False))

    if sev == "stall":
        sc = _nonneg_int(result.get("stall_count"))
        peak = _finite_pos(result.get("worst_stall_ft_ms"))
        noun = "PSO stall" if sc == 1 else "PSO stalls"
        label = f"{sc:,} {noun} \u00b7 peak {peak:.1f} ms" if peak is not None else f"{sc:,} {noun}"
        tip_lines = [
            f"Frame-correlated shader PSO stalls: {sc:,}",
        ]
        if peak is not None:
            tip_lines.append(f"Worst hitched frametime: {peak:.1f} ms")
        stall_ms = _finite_nonneg(result.get("stall_pso_ms"))
        if stall_ms > 0.0:
            tip_lines.append(f"PSO compile time inside stalled frames: {stall_ms:.1f} ms")
        if w_cnt > 0:
            tip_lines.append(f"Real non-churn compiles: {w_cnt:,} shaders ({w_ms:.1f} ms)")
        if raw_cnt > 0:
            tip_lines.append(f"Raw PresentMon PSO total: {raw_cnt:,} events ({raw_ms:.1f} ms)")
        return {"severity": "stall", "label": label, "tooltip": "\n".join(tip_lines)}

    # Tier 1: warmup (blue info pill)
    noun = "shader" if w_cnt == 1 else "shaders"
    ms_part = f" ({w_ms:.0f} ms)" if w_ms >= 10.0 else (f" ({w_ms:.1f} ms)" if w_ms > 0.0 else "")
    label = f"PSO Warmup \u00b7 {w_cnt:,} {noun}{ms_part}"
    tip_lines = []
    if is_legacy:
        tip_lines.append("Legacy summary \u2014 no per-frame PSO series")
    else:
        tip_lines.append("No frame-correlated stalls detected")
    if w_cnt > 0:
        tip_lines.append(f"Non-churn compiles: {w_cnt:,} shaders ({w_ms:.1f} ms)")
    if raw_cnt > 0 and (raw_cnt != w_cnt or abs(raw_ms - w_ms) >= 0.1):
        tip_lines.append(f"Raw PresentMon PSO total: {raw_cnt:,} events ({raw_ms:.1f} ms)")
    return {"severity": "warmup", "label": label, "tooltip": "\n".join(tip_lines)}
