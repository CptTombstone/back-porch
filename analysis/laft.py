"""Pure, time-domain LAFT (Latency-Adjusted Frametime) analytical engine.

Single source of truth for computing LAFT and its display-frametime / latency
components across Workbench, Compare, and Chart Studio (zero UI dependencies):

    FT_eff = (1 - w_ft) * FT_median + w_ft * FT_p99       (default 70% / 30%)
    L_eff  = (1 - w_l)  * L_median  + w_l  * L_p95        (default 70% / 30%)
    LAFT   = FT_eff + w * L_eff                           (ms, lower is better)

Exchange-rate presets for ``w``:
  - ``latency_first`` (1:1): ``w = 1.0``
  - ``balanced``      (2:1): ``w = 0.5`` (default)
  - ``smoothness_first`` (3:1): ``w = 1/3``
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np


DEFAULT_FT_TAIL_WEIGHT: float = 0.30
DEFAULT_LATENCY_TAIL_WEIGHT: float = 0.30
DEFAULT_LAFT_PRESET: str = "balanced"

LAFT_METRIC_META: dict[str, Any] = {
    "unit": "ms",
    "decimals": 2,
    "fmt": "{:.2f}",
    "direction": "lower",
    "higher_is_better": False,
    "direction_hint": "lower is better",
}

LAFT_PRESET_ORDER: tuple[str, ...] = (
    "latency_first",
    "balanced",
    "smoothness_first",
)

LAFT_PRESETS: dict[str, dict[str, Any]] = {
    "latency_first": {
        "key": "latency_first",
        "label": "1:1 Latency-First",
        "short": "1:1",
        "w": 1.0,
        "desc": "1 ms frametime = 1 ms latency",
    },
    "balanced": {
        "key": "balanced",
        "label": "2:1 Balanced",
        "short": "2:1",
        "w": 0.5,
        "desc": "1 ms frametime = 2 ms latency",
    },
    "smoothness_first": {
        "key": "smoothness_first",
        "label": "3:1 Smoothness-First",
        "short": "3:1",
        "w": 1.0 / 3.0,
        "desc": "1 ms frametime = 3 ms latency",
    },
}

_SMOOTHNESS_CONTOUR_METRICS: frozenset[str] = frozenset(
    {"effective_fps", "effective_display_ft_ms"}
)
_LATENCY_CONTOUR_METRICS: frozenset[str] = frozenset(
    {
        "latency_geomean_ms",
        "latency_median_ms",
        "latency_p95_ms",
        "effective_latency_ms",
    }
)


def normalize_laft_preset(raw: Any) -> str:
    """Normalize any LAFT preset key safely to one of ``LAFT_PRESETS``."""
    val = str(raw or "").strip().lower()
    if val in LAFT_PRESETS:
        return val
    return DEFAULT_LAFT_PRESET


def _pos_finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if (math.isfinite(fv) and fv > 0.0) else None


def _normalize_latency_source(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    if val in ("sw_pc", "sw", "pc", "pc_latency", "software", "software_estimate", "presentmon"):
        return "sw_pc"
    return "hw_e2e"


def latency_source_short_label(source: str | None) -> str:
    return "SW PC" if _normalize_latency_source(source) == "sw_pc" else "HW E2E"


def compute_effective_display_frametime(
    display_ft_ms: Sequence[float] | np.ndarray | None,
    *,
    ft_median_ms: float | None = None,
    ft_p99_ms: float | None = None,
    ft_avg_fallback_ms: float | None = None,
    is_avg_fallback: bool = False,
    refresh_hz: float | None = None,
    clamp_to_refresh: bool = True,
    tail_weight: float = DEFAULT_FT_TAIL_WEIGHT,
) -> dict[str, Any] | None:
    """Compute effective display frametime ``FT_eff = (1 - tw) * FT_med + tw * FT_p99``.

    Precedence:
      1. Raw ``display_ft_ms`` samples -> ``is_avg_fallback = False``.
      2. Pre-aggregated ``ft_median_ms`` AND ``ft_p99_ms`` -> ``is_avg_fallback = bool(is_avg_fallback)``.
      3. Legacy ``ft_avg_fallback_ms`` (when raw samples and tail P99 are unavailable) ->
         ``ft_eff_ms`` computed from the (optionally refresh-clamped) average with
         ``is_avg_fallback = True``, ``ft_median_ms = None``, and ``ft_p99_ms = None``.

    When ``clamp_to_refresh=True`` and ``refresh_hz > 0``, sub-refresh display intervals
    are floored at ``1000.0 / refresh_hz`` so uncapped tearing runs cannot double-count
    sub-refresh smoothness beyond what the monitor physically scans out.
    """
    tw = max(0.0, min(1.0, float(tail_weight)))
    hz = _pos_finite(refresh_hz)
    floor_ms = (1000.0 / hz) if (clamp_to_refresh and hz is not None) else None

    arr: np.ndarray | None = None
    if display_ft_ms is not None:
        raw_arr = np.asarray(display_ft_ms, dtype=np.float64).ravel()
        if raw_arr.size > 0:
            valid = raw_arr[np.isfinite(raw_arr) & (raw_arr > 0.0)]
            if valid.size > 0:
                arr = valid
            else:
                return None
        elif ft_median_ms is None and ft_p99_ms is None and ft_avg_fallback_ms is None:
            return None

    clamped_count = 0
    refresh_clamped = False
    used_avg_fallback = False
    med_out: float | None
    p99_out: float | None
    avg_out: float | None

    if arr is not None:
        if floor_ms is not None:
            below_mask = arr < floor_ms
            clamped_count = int(np.sum(below_mask))
            if clamped_count > 0:
                arr = np.maximum(arr, floor_ms)
                refresh_clamped = True
        med_v = float(np.percentile(arr, 50.0))
        p99_v = float(np.percentile(arr, 99.0))
        avg_out = float(np.mean(arr))
        med_out = med_v
        p99_out = p99_v
        ft_eff_ms = (1.0 - tw) * med_v + tw * p99_v
        used_avg_fallback = False
    else:
        med_f = _pos_finite(ft_median_ms)
        p99_f = _pos_finite(ft_p99_ms)
        if med_f is not None and p99_f is not None:
            med_v, p99_v = med_f, p99_f
            if floor_ms is not None:
                if med_v < floor_ms:
                    med_v = floor_ms
                    refresh_clamped = True
                    clamped_count += 1
                if p99_v < floor_ms:
                    p99_v = floor_ms
                    refresh_clamped = True
                    clamped_count += 1
            med_out = med_v
            p99_out = p99_v
            avg_out = _pos_finite(ft_avg_fallback_ms)
            ft_eff_ms = (1.0 - tw) * med_v + tw * p99_v
            used_avg_fallback = bool(is_avg_fallback)
        else:
            avg_f = _pos_finite(ft_avg_fallback_ms)
            if avg_f is None:
                return None
            avg_v = avg_f
            if floor_ms is not None and avg_v < floor_ms:
                avg_v = floor_ms
                refresh_clamped = True
                clamped_count = 1
            med_out = None
            p99_out = None
            avg_out = avg_v
            ft_eff_ms = avg_v
            used_avg_fallback = True

    if not math.isfinite(ft_eff_ms) or ft_eff_ms <= 0.0:
        return None

    return {
        "ft_eff_ms": ft_eff_ms,
        "ft_eff_fps": 1000.0 / ft_eff_ms,
        "ft_median_ms": med_out,
        "ft_p99_ms": p99_out,
        "ft_avg_ms": avg_out,
        "is_avg_fallback": used_avg_fallback,
        "tail_weight": tw,
        "refresh_floor_ms": floor_ms,
        "refresh_clamped": refresh_clamped,
        "clamped_count": clamped_count,
    }


def compute_effective_latency(
    latency_ms: Sequence[float] | np.ndarray | None,
    *,
    l_median_ms: float | None = None,
    l_p95_ms: float | None = None,
    l_avg_fallback_ms: float | None = None,
    is_avg_fallback: bool = False,
    latency_source: str = "hw_e2e",
    tail_weight: float = DEFAULT_LATENCY_TAIL_WEIGHT,
) -> dict[str, Any] | None:
    """Compute effective latency ``L_eff = (1 - tw) * L_med + tw * L_p95`` with explicit source tag.

    Precedence:
      1. Raw ``latency_ms`` samples -> ``is_avg_fallback = False``.
      2. Pre-aggregated ``l_median_ms`` AND ``l_p95_ms`` -> ``is_avg_fallback = bool(is_avg_fallback)``.
      3. Legacy ``l_avg_fallback_ms`` (when raw samples and P95 are unavailable) ->
         ``l_eff_ms = l_avg_fallback_ms`` with ``is_avg_fallback = True``,
         ``l_median_ms = None``, and ``l_p95_ms = None``.
    """
    tw = max(0.0, min(1.0, float(tail_weight)))
    norm_src = _normalize_latency_source(latency_source)

    arr: np.ndarray | None = None
    if latency_ms is not None:
        raw_arr = np.asarray(latency_ms, dtype=np.float64).ravel()
        if raw_arr.size > 0:
            valid = raw_arr[np.isfinite(raw_arr) & (raw_arr > 0.0)]
            if valid.size > 0:
                arr = valid
            else:
                return None
        elif l_median_ms is None and l_p95_ms is None and l_avg_fallback_ms is None:
            return None

    used_avg_fallback = False
    med_out: float | None
    p95_out: float | None
    avg_out: float | None

    if arr is not None:
        med_v = float(np.percentile(arr, 50.0))
        p95_v = float(np.percentile(arr, 95.0))
        avg_out = float(np.mean(arr))
        med_out = med_v
        p95_out = p95_v
        l_eff_ms = (1.0 - tw) * med_v + tw * p95_v
        used_avg_fallback = False
    else:
        med_f = _pos_finite(l_median_ms)
        p95_f = _pos_finite(l_p95_ms)
        if med_f is not None and p95_f is not None:
            med_out = med_f
            p95_out = p95_f
            avg_out = _pos_finite(l_avg_fallback_ms)
            l_eff_ms = (1.0 - tw) * med_f + tw * p95_f
            used_avg_fallback = bool(is_avg_fallback)
        else:
            avg_f = _pos_finite(l_avg_fallback_ms)
            if avg_f is None:
                return None
            med_out = None
            p95_out = None
            avg_out = avg_f
            l_eff_ms = avg_f
            used_avg_fallback = True

    if not math.isfinite(l_eff_ms) or l_eff_ms <= 0.0:
        return None

    return {
        "l_eff_ms": l_eff_ms,
        "l_median_ms": med_out,
        "l_p95_ms": p95_out,
        "l_avg_ms": avg_out,
        "is_avg_fallback": used_avg_fallback,
        "latency_source": norm_src,
        "tail_weight": tw,
    }


def compute_laft(
    ft_stats: Mapping[str, Any] | None,
    latency_stats: Mapping[str, Any] | None,
    *,
    preset: str = DEFAULT_LAFT_PRESET,
    w: float | None = None,
) -> dict[str, Any] | None:
    """Combine ``FT_eff`` and ``L_eff`` into ``LAFT = FT_eff + w * L_eff`` (ms, lower is better)."""
    if not isinstance(ft_stats, Mapping) or not isinstance(latency_stats, Mapping):
        return None

    ft_eff = _pos_finite(ft_stats.get("ft_eff_ms"))
    l_eff = _pos_finite(latency_stats.get("l_eff_ms"))
    if ft_eff is None or l_eff is None:
        return None

    norm_preset = normalize_laft_preset(preset)
    p_meta = LAFT_PRESETS[norm_preset]
    if w is not None:
        weight = float(w)
        if not math.isfinite(weight) or weight < 0.0:
            return None
        preset_short = p_meta["short"]
        for pm in LAFT_PRESETS.values():
            if abs(float(pm["w"]) - weight) <= 1e-6:
                norm_preset = str(pm["key"])
                preset_short = str(pm["short"])
                break
    else:
        weight = float(p_meta["w"])
        preset_short = str(p_meta["short"])

    ft_component_ms = ft_eff
    latency_component_ms = weight * l_eff
    laft_ms = ft_component_ms + latency_component_ms

    ft_is_fb = bool(ft_stats.get("is_avg_fallback", False))
    lat_is_fb = bool(latency_stats.get("is_avg_fallback", False))
    ft_med_val = _pos_finite(ft_stats.get("ft_median_ms"))
    ft_p99_val = _pos_finite(ft_stats.get("ft_p99_ms"))
    l_med_val = _pos_finite(latency_stats.get("l_median_ms"))
    l_p95_val = _pos_finite(latency_stats.get("l_p95_ms"))

    return {
        "laft_ms": laft_ms,
        "preset": norm_preset,
        "preset_short": preset_short,
        "w": weight,
        "ft_eff_ms": ft_eff,
        "ft_eff_fps": _pos_finite(ft_stats.get("ft_eff_fps")) or (1000.0 / ft_eff),
        "ft_median_ms": ft_med_val if ft_is_fb else (ft_med_val or ft_eff),
        "ft_p99_ms": ft_p99_val if ft_is_fb else (ft_p99_val or ft_eff),
        "ft_avg_ms": _pos_finite(ft_stats.get("ft_avg_ms")) or (ft_eff if ft_is_fb else None),
        "ft_is_avg_fallback": ft_is_fb,
        "l_eff_ms": l_eff,
        "l_median_ms": l_med_val if lat_is_fb else (l_med_val or l_eff),
        "l_p95_ms": l_p95_val if lat_is_fb else (l_p95_val or l_eff),
        "l_avg_ms": _pos_finite(latency_stats.get("l_avg_ms")) or (l_eff if lat_is_fb else None),
        "latency_is_avg_fallback": lat_is_fb,
        "ft_component_ms": ft_component_ms,
        "latency_component_ms": latency_component_ms,
        "latency_source": _normalize_latency_source(latency_stats.get("latency_source")),
        "refresh_clamped": bool(ft_stats.get("refresh_clamped")),
        "refresh_floor_ms": _pos_finite(ft_stats.get("refresh_floor_ms")),
    }


def compare_laft_to_baseline(
    case_laft: Mapping[str, Any] | None,
    baseline_laft: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Compare a candidate case's LAFT against a baseline LAFT without ever mixing HW/SW sources.

    Returns ``{"compatible": True, "delta_ms", "ratio", "pct_change"}`` where
    ``delta_ms < 0`` and ``ratio = base / case > 1.0`` indicate a faster/better case,
    or ``{"compatible": False, "reason": "mixed_latency_sources"}`` if sources disagree.
    """
    if not isinstance(case_laft, Mapping) or not isinstance(baseline_laft, Mapping):
        return None
    case_v = _pos_finite(case_laft.get("laft_ms"))
    base_v = _pos_finite(baseline_laft.get("laft_ms"))
    if case_v is None or base_v is None:
        return None

    src_c = _normalize_latency_source(case_laft.get("latency_source"))
    src_b = _normalize_latency_source(baseline_laft.get("latency_source"))
    if src_c != src_b:
        return {
            "compatible": False,
            "reason": "mixed_latency_sources",
            "case_source": src_c,
            "baseline_source": src_b,
        }

    delta_ms = case_v - base_v
    ratio = base_v / case_v
    pct_change = (delta_ms / base_v) * 100.0
    return {
        "compatible": True,
        "delta_ms": delta_ms,
        "ratio": ratio,
        "pct_change": pct_change,
    }


def _resolve_case_refresh_hz(tc: Mapping[str, Any]) -> float | None:
    for k in ("effective_refresh_hz", "display_refresh_hz", "tested_refresh_rate_hz"):
        v = _pos_finite(tc.get(k))
        if v is not None:
            return v
    return None


def extract_case_ft_stats(
    tc: Mapping[str, Any] | None,
    *,
    clamp_to_refresh: bool = True,
) -> dict[str, Any] | None:
    """Extract effective display frametime stats from a hot-path test_case dict."""
    if not isinstance(tc, Mapping):
        return None
    hz = _resolve_case_refresh_hz(tc)

    # Prefer display frametime (MsBetweenDisplayChange), falling back cleanly to present frametime
    ft_med = (
        _pos_finite(tc.get("median_disp_ms"))
        or _pos_finite(tc.get("avg_disp_ms"))
        or _pos_finite(tc.get("median_ft_ms"))
        or _pos_finite(tc.get("avg_ft_ms"))
        or _pos_finite(tc.get("avg_present_ms"))
    )
    ft_p99 = (
        _pos_finite(tc.get("p99_disp_ms"))
        or _pos_finite(tc.get("p99_ft_ms"))
        or _pos_finite(tc.get("p99_present_ms"))
    )
    if ft_med is not None and ft_p99 is not None:
        return compute_effective_display_frametime(
            None,
            ft_median_ms=ft_med,
            ft_p99_ms=ft_p99,
            refresh_hz=hz,
            clamp_to_refresh=clamp_to_refresh,
        )
    return compute_effective_display_frametime(
        None,
        ft_avg_fallback_ms=ft_med,
        refresh_hz=hz,
        clamp_to_refresh=clamp_to_refresh,
    )


def extract_case_latency_stats(
    tc: Mapping[str, Any] | None,
    *,
    latency_stage: str = "AUTO",
) -> dict[str, Any] | None:
    """Extract effective latency stats (70/30 Med/P95) from a test_case dict honoring ``latency_stage``."""
    if not isinstance(tc, Mapping):
        return None

    stage = str(latency_stage or "AUTO").strip().upper()
    if stage == "AUTO":
        st = tc.get("stats") if isinstance(tc.get("stats"), Mapping) else None
        lat_meta = tc.get("latency_source") if isinstance(tc.get("latency_source"), Mapping) else {}
        m_cls = str(lat_meta.get("measurement_class") or "").upper()
        lat_src = "sw_pc" if m_cls == "SOFTWARE_ESTIMATE" else "hw_e2e"
    else:
        stage_stats = tc.get("stage_stats") if isinstance(tc.get("stage_stats"), Mapping) else {}
        st = stage_stats.get(stage) if isinstance(stage_stats.get(stage), Mapping) else None
        lat_src = "sw_pc" if stage == "PC_LATENCY" else "hw_e2e"

    if not st or not int(st.get("count") or 0):
        return None

    l_med = _pos_finite(st.get("median")) or _pos_finite(st.get("geomean"))
    l_p95 = _pos_finite(st.get("p95"))
    if l_med is not None and l_p95 is not None:
        return compute_effective_latency(
            None,
            l_median_ms=l_med,
            l_p95_ms=l_p95,
            latency_source=lat_src,
        )
    return compute_effective_latency(
        None,
        l_avg_fallback_ms=l_med,
        latency_source=lat_src,
    )


def extract_case_laft(
    tc: Mapping[str, Any] | None,
    *,
    preset: str = DEFAULT_LAFT_PRESET,
    w: float | None = None,
    latency_stage: str = "AUTO",
    clamp_to_refresh: bool = True,
) -> dict[str, Any] | None:
    """Compute LAFT for a hot-path test_case dict (Group View / Chart Studio / Compare)."""
    ft_st = extract_case_ft_stats(tc, clamp_to_refresh=clamp_to_refresh)
    lat_st = extract_case_latency_stats(tc, latency_stage=latency_stage)
    return compute_laft(ft_st, lat_st, preset=preset, w=w)


def is_laft_contour_pair(x_metric: str | None, y_metric: str | None) -> bool:
    """Return True if ``(x_metric, y_metric)`` pairs one smoothness metric with one latency metric."""
    xk = str(x_metric or "").strip()
    yk = str(y_metric or "").strip()
    return (
        (xk in _SMOOTHNESS_CONTOUR_METRICS and yk in _LATENCY_CONTOUR_METRICS)
        or (yk in _SMOOTHNESS_CONTOUR_METRICS and xk in _LATENCY_CONTOUR_METRICS)
    )


def generate_laft_iso_contours(
    x_metric: str,
    y_metric: str,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    *,
    w: float,
    anchor_laft_ms: float | None = None,
    num_levels: int = 5,
    num_samples: int = 64,
) -> list[dict[str, Any]]:
    """Generate constant-LAFT iso-contour polylines for Pareto Frontier overlays.

    Supports both ``(smoothness, latency)`` and ``(latency, smoothness)`` axis pairs:
      - ``effective_display_ft_ms`` vs latency: straight lines ``L = (LAFT - FT) / w``
      - ``effective_fps`` vs latency: smooth curves ``L = (LAFT - 1000 / FPS) / w``

    All returned points are finite and clipped strictly to ``[x_lo, x_hi] × [y_lo, y_hi]``.
    """
    if not is_laft_contour_pair(x_metric, y_metric):
        return []
    weight = _pos_finite(w)
    if weight is None:
        return []

    x_lo, x_hi = float(x_range[0]), float(x_range[1])
    y_lo, y_hi = float(y_range[0]), float(y_range[1])
    if not (math.isfinite(x_lo) and math.isfinite(x_hi) and math.isfinite(y_lo) and math.isfinite(y_hi)):
        return []
    if x_hi <= x_lo or y_hi <= y_lo:
        return []

    smooth_on_x = x_metric in _SMOOTHNESS_CONTOUR_METRICS
    smooth_metric = x_metric if smooth_on_x else y_metric
    lat_metric = y_metric if smooth_on_x else x_metric
    is_fps = smooth_metric == "effective_fps"
    exact_axes = (smooth_metric == "effective_display_ft_ms" and lat_metric == "effective_latency_ms")

    s_lo, s_hi = (x_lo, x_hi) if smooth_on_x else (y_lo, y_hi)
    l_lo, l_hi = (y_lo, y_hi) if smooth_on_x else (x_lo, x_hi)
    if is_fps:
        s_lo_eff = max(s_lo, 1.0)
        if s_hi <= s_lo_eff:
            return []
        ft_lo = 1000.0 / s_hi
        ft_hi = 1000.0 / s_lo_eff
    else:
        s_lo_eff = max(s_lo, 0.01)
        if s_hi <= s_lo_eff:
            return []
        ft_lo, ft_hi = s_lo_eff, s_hi

    laft_min = ft_lo + weight * max(0.0, l_lo)
    laft_max = ft_hi + weight * max(0.0, l_hi)
    if not (math.isfinite(laft_min) and math.isfinite(laft_max)) or laft_max <= laft_min:
        return []

    n_lv = max(1, int(num_levels))
    span = laft_max - laft_min
    step_raw = span / float(n_lv + 1)
    # Pick clean human-friendly spacing (1, 2, 2.5, 5, 10, 20, ...)
    mag = 10.0 ** math.floor(math.log10(max(step_raw, 1e-6)))
    nice_mult = min((1.0, 2.0, 2.5, 5.0, 10.0), key=lambda m: abs(m * mag - step_raw))
    nice_step = nice_mult * mag

    first_lv = math.ceil((laft_min + 0.15 * nice_step) / nice_step) * nice_step
    levels: list[tuple[float, bool]] = []
    cur = first_lv
    while cur < laft_max - 0.1 * nice_step and len(levels) < n_lv + 3:
        levels.append((cur, False))
        cur += nice_step

    if not levels:
        levels = [
            (laft_min + span * (i + 1) / float(n_lv + 1), False)
            for i in range(n_lv)
        ]

    anchor = _pos_finite(anchor_laft_ms)
    if anchor is not None and (laft_min <= anchor <= laft_max):
        # Drop any auto contour that would sit right on top of the baseline contour
        levels = [(lv, is_b) for lv, is_b in levels if abs(lv - anchor) > nice_step * 0.35]
        levels.append((anchor, True))
        levels.sort(key=lambda pair: pair[0])

    n_pts = max(8, int(num_samples))
    contours: list[dict[str, Any]] = []

    for lv_ms, is_base in levels:
        if is_fps:
            # Solve boundary FPS where L hits l_lo and l_hi: 1000/FPS = lv_ms - w * L
            ft_at_l_lo = lv_ms - weight * l_lo
            ft_at_l_hi = lv_ms - weight * l_hi
            # Higher L -> smaller FT -> higher FPS; lower L -> larger FT -> lower FPS
            fps_start = (1000.0 / ft_at_l_lo) if ft_at_l_lo > 1e-6 else s_lo_eff
            fps_end = (1000.0 / ft_at_l_hi) if ft_at_l_hi > 1e-6 else s_hi
            seg_lo = max(s_lo_eff, min(fps_start, fps_end))
            seg_hi = min(s_hi, max(fps_start, fps_end))
            if ft_at_l_lo <= 1e-6:
                continue
            if ft_at_l_hi <= 1e-6:
                seg_lo = max(s_lo_eff, fps_start)
                seg_hi = s_hi
            if seg_hi <= seg_lo:
                continue
            # Dense log+linear grid for smooth hyperbola sampling across wide FPS spans
            s_grid = np.geomspace(seg_lo, seg_hi, n_pts)
            l_grid = (lv_ms - (1000.0 / s_grid)) / weight
        else:
            # Linear: FT = lv_ms - w * L
            ft_at_l_hi = lv_ms - weight * l_hi
            ft_at_l_lo = lv_ms - weight * l_lo
            seg_lo = max(s_lo_eff, min(ft_at_l_hi, ft_at_l_lo))
            seg_hi = min(s_hi, max(ft_at_l_hi, ft_at_l_lo))
            if seg_hi <= seg_lo:
                continue
            s_grid = np.linspace(seg_lo, seg_hi, 2 if smooth_on_x else 2)
            l_grid = (lv_ms - s_grid) / weight

        pts: list[tuple[float, float]] = []
        eps = 1e-6
        for sv, lv in zip(s_grid.tolist(), l_grid.tolist()):
            if not (math.isfinite(sv) and math.isfinite(lv)):
                continue
            if lv < l_lo - eps or lv > l_hi + eps:
                continue
            lv_c = max(l_lo, min(l_hi, lv))
            sv_c = max(s_lo, min(s_hi, sv))
            pts.append((sv_c, lv_c) if smooth_on_x else (lv_c, sv_c))

        if len(pts) >= 2:
            lbl = f"LAFT {lv_ms:.1f} ms (Base)" if is_base else f"LAFT {lv_ms:.1f} ms"
            contours.append(
                {
                    "laft_ms": round(float(lv_ms), 3),
                    "label": lbl,
                    "is_baseline": bool(is_base),
                    "points": pts,
                    "exact_axes": exact_axes,
                }
            )

    return contours


__all__ = [
    "DEFAULT_FT_TAIL_WEIGHT",
    "DEFAULT_LAFT_PRESET",
    "DEFAULT_LATENCY_TAIL_WEIGHT",
    "LAFT_PRESETS",
    "LAFT_PRESET_ORDER",
    "compare_laft_to_baseline",
    "compute_effective_display_frametime",
    "compute_effective_latency",
    "compute_laft",
    "extract_case_ft_stats",
    "extract_case_laft",
    "extract_case_latency_stats",
    "generate_laft_iso_contours",
    "is_laft_contour_pair",
    "latency_source_short_label",
    "normalize_laft_preset",
]
