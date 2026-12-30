from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any, NamedTuple

from analysis.laft import (
    DEFAULT_LAFT_PRESET,
    LAFT_METRIC_META,
    LAFT_PRESETS,
    compute_laft,
    extract_case_ft_stats,
    extract_case_latency_stats,
    latency_source_short_label,
    normalize_laft_preset,
)
from analysis.metrics import compute_energy_per_frame_mj, get_metric_spec


class ParetoResult(NamedTuple):
    """Result of 2D Pareto frontier analysis."""

    frontier_ids: list[int]
    dominated_by: dict[int, int]


def _pareto_from_spec(
    key: str,
    metric_id: str,
    *,
    label: str | None = None,
    short_label: str | None = None,
    unit: str | None = None,
    fmt: str | None = None,
) -> dict[str, Any]:
    spec = get_metric_spec(metric_id)
    return {
        "key": key,
        "metric_id": spec.id,
        "label": label or spec.label,
        "short_label": short_label or spec.short_label,
        "unit": unit if unit is not None else spec.unit,
        "direction": spec.direction,
        "higher_is_better": spec.higher_is_better,
        "direction_hint": spec.direction_hint,
        "fmt": fmt or spec.fmt_str,
        "is_latency": spec.is_latency,
    }


PARETO_AXIS_METRICS: dict[str, dict[str, Any]] = {
    "effective_fps": _pareto_from_spec(
        "effective_fps",
        "pm_fps_display",
        label="Effective FPS",
        short_label="FPS",
        fmt="{:.0f}",
    ),
    "latency_geomean_ms": _pareto_from_spec(
        "latency_geomean_ms",
        "osltt_stock_ms",
        label="E2E Latency (Geomean)",
        short_label="Latency",
    ),
    "latency_median_ms": _pareto_from_spec(
        "latency_median_ms",
        "osltt_stock_ms",
        label="E2E Latency (Median)",
        short_label="Med Latency",
    ),
    "latency_p95_ms": _pareto_from_spec(
        "latency_p95_ms",
        "osltt_stock_ms",
        label="E2E Latency (P95)",
        short_label="P95 Latency",
    ),
    "gpu_power_w": _pareto_from_spec(
        "gpu_power_w",
        "pm_gpu_power_w",
        label="GPU Power (W)",
        short_label="Power",
    ),
    "gpu_work_index_pct": {
        "key": "gpu_work_index_pct",
        "metric_id": None,
        "label": "GPU Work Index (%)",
        "short_label": "GPU Work",
        "unit": "%",
        "direction": "lower",
        "higher_is_better": False,
        "direction_hint": "lower is better",
        "fmt": "{:.1f}",
        "is_latency": False,
    },
    "mj_per_frame": _pareto_from_spec(
        "mj_per_frame",
        "pm_energy_per_frame_mj",
        label="Energy / Frame (mJ)",
        short_label="mJ/frame",
        unit="mJ",
    ),
    "fps_per_watt": {
        "key": "fps_per_watt",
        "metric_id": None,
        "label": "Efficiency (FPS / Watt)",
        "short_label": "FPS/W",
        "unit": "FPS/W",
        "direction": "higher",
        "higher_is_better": True,
        "direction_hint": "higher is better",
        "fmt": "{:.2f}",
        "is_latency": False,
    },
    "weighted_score": {
        "key": "weighted_score",
        "metric_id": None,
        "label": "Weighted Score (0–100)",
        "short_label": "Score",
        "unit": "pts",
        "direction": "higher",
        "higher_is_better": True,
        "direction_hint": "higher is better",
        "fmt": "{:.1f}",
        "is_latency": False,
    },
    "laft_ms": {
        "key": "laft_ms",
        "metric_id": None,
        "label": "LAFT (ms)",
        "short_label": "LAFT",
        "unit": LAFT_METRIC_META["unit"],
        "direction": LAFT_METRIC_META["direction"],
        "higher_is_better": LAFT_METRIC_META["higher_is_better"],
        "direction_hint": LAFT_METRIC_META["direction_hint"],
        "fmt": LAFT_METRIC_META["fmt"],
        "is_latency": True,
    },
    "effective_display_ft_ms": _pareto_from_spec(
        "effective_display_ft_ms",
        "pm_effective_display_ft_ms",
        label="Effective Display FT (ms)",
        short_label="FT_eff",
    ),
    "effective_latency_ms": _pareto_from_spec(
        "effective_latency_ms",
        "osltt_stock_ms",
        label="Effective Latency (ms)",
        short_label="L_eff",
    ),
}


def format_pareto_metric(val: float | None, metric_key: str, *, with_unit: bool = True) -> str:
    if val is None or not math.isfinite(float(val)):
        return "n/a"
    spec = PARETO_AXIS_METRICS.get(metric_key)
    if not spec:
        return f"{float(val):.2f}"
    num_txt = spec["fmt"].format(float(val))
    if not with_unit:
        return num_txt
    unit = spec["unit"]
    if unit in ("W", "%"):
        return f"{num_txt}{unit}"
    return f"{num_txt} {unit}"


def _active_stats_for_stage(tc: dict[str, Any], latency_stage: str = "AUTO") -> dict[str, Any] | None:
    if latency_stage == "AUTO":
        st = tc.get("stats")
        return st if isinstance(st, dict) and st.get("count") else None
    stage_stats = (tc.get("stage_stats") or {}).get(latency_stage)
    return stage_stats if isinstance(stage_stats, dict) and stage_stats.get("count") else None


def extract_effective_fps(tc: dict[str, Any]) -> float | None:
    """Extract effective displayed FPS (falling back to presented FPS) for a test case."""
    for field in ("avg_disp_ms", "avg_present_ms"):
        ms = tc.get(field)
        if ms is not None:
            try:
                fms = float(ms)
                if math.isfinite(fms) and fms > 0.0:
                    return 1000.0 / fms
            except (TypeError, ValueError):
                continue
    direct = tc.get("effective_fps")
    if direct is not None:
        try:
            fd = float(direct)
            if math.isfinite(fd) and fd > 0.0:
                return fd
        except (TypeError, ValueError):
            pass
    return None


def resolve_pareto_laft_latency_stage(
    cases: Sequence[dict[str, Any]],
    requested_stage: str = "AUTO",
) -> tuple[str, str, int]:
    """Resolve a single consistent latency stage for LAFT / Effective Latency Pareto plots.

    Never silently mixes HW E2E and SW PC cases on the same axis:
      - Explicit stage (``END_TO_END*`` or ``PC_LATENCY``) is honored verbatim.
      - In ``AUTO`` mode, if any case has HW E2E data, resolves to ``"END_TO_END"``
        (counting any SW-only cases that would be excluded); if all cases are SW-only,
        resolves to ``"PC_LATENCY"``.

    Returns ``(effective_stage, source_label, excluded_mixed_count)``.
    """
    req = str(requested_stage or "AUTO").strip().upper()
    if req != "AUTO":
        lbl = "SW PC" if req == "PC_LATENCY" else "HW E2E"
        return req, lbl, 0

    hw_count = 0
    sw_only_count = 0
    for tc in cases:
        ss = tc.get("stage_stats") if isinstance(tc.get("stage_stats"), dict) else {}
        has_hw_stage = isinstance(ss.get("END_TO_END"), dict) and bool(ss["END_TO_END"].get("count"))
        has_sw_stage = isinstance(ss.get("PC_LATENCY"), dict) and bool(ss["PC_LATENCY"].get("count"))
        lat_meta = tc.get("latency_source") if isinstance(tc.get("latency_source"), dict) else {}
        m_cls = str(lat_meta.get("measurement_class") or "").upper()
        has_stats = isinstance(tc.get("stats"), dict) and bool(tc["stats"].get("count"))

        is_hw = has_hw_stage or (has_stats and m_cls != "SOFTWARE_ESTIMATE")
        is_sw = has_sw_stage or (has_stats and m_cls == "SOFTWARE_ESTIMATE")
        if is_hw:
            hw_count += 1
        elif is_sw:
            sw_only_count += 1

    if hw_count > 0 and sw_only_count > 0:
        return "END_TO_END", "HW E2E", sw_only_count
    if hw_count == 0 and sw_only_count > 0:
        return "PC_LATENCY", "SW PC", 0
    return "AUTO", "HW E2E", 0


def extract_case_pareto_metrics(
    tc: dict[str, Any],
    *,
    latency_stage: str = "AUTO",
    laft_preset: str = DEFAULT_LAFT_PRESET,
    clamp_to_refresh: bool = True,
) -> dict[str, float | None]:
    """Extract base Pareto metrics (latency stats, effective FPS, GPU power, FPS/W, LAFT) for a single case."""
    st = _active_stats_for_stage(tc, latency_stage) or {}

    def _pos_float(raw: Any) -> float | None:
        if raw is None:
            return None
        try:
            v = float(raw)
            return v if math.isfinite(v) and v > 0.0 else None
        except (TypeError, ValueError):
            return None

    def _nonneg_float(raw: Any) -> float | None:
        if raw is None:
            return None
        try:
            v = float(raw)
            return v if math.isfinite(v) and v >= 0.0 else None
        except (TypeError, ValueError):
            return None

    lat_gm = _pos_float(st.get("geomean"))
    lat_med = _pos_float(st.get("median")) or lat_gm
    lat_p95 = _pos_float(st.get("p95"))
    lat_sd = _nonneg_float(st.get("stddev"))
    lat_ci_moe = _nonneg_float(st.get("ci_95_moe_ms"))
    gm_ci_lo_val = _pos_float(st.get("geomean_ci_low"))
    gm_ci_hi_val = _pos_float(st.get("geomean_ci_high"))
    if lat_gm is not None and gm_ci_lo_val is not None and gm_ci_hi_val is not None:
        lat_ci_low = max(0.0, lat_gm - gm_ci_lo_val)
        lat_ci_high = max(0.0, gm_ci_hi_val - lat_gm)
        lat_ci_half = 0.5 * (lat_ci_low + lat_ci_high)
    else:
        lat_ci_low = lat_ci_moe
        lat_ci_high = lat_ci_moe
        lat_ci_half = lat_ci_moe
    fps = extract_effective_fps(tc)
    pwr = _pos_float(tc.get("avg_gpu_power_w"))
    if pwr is None:
        pwr = _pos_float(tc.get("gpu_power_w"))
    fps_per_w = (fps / pwr) if (fps is not None and pwr is not None and pwr > 0.0) else None
    wm = tc.get("gpu_work_metrics") if isinstance(tc.get("gpu_work_metrics"), dict) else {}
    gpu_work_idx = _nonneg_float(
        tc.get("gpu_work_index_pct") if tc.get("gpu_work_index_pct") is not None else wm.get("gpu_work_index_pct")
    )
    mj_frame = _nonneg_float(
        tc.get("mj_per_frame") if tc.get("mj_per_frame") is not None else wm.get("mj_per_frame")
    )
    if mj_frame is None and pwr is not None and fps is not None and fps > 0.0:
        mj_frame = compute_energy_per_frame_mj(pwr, 1000.0 / fps)

    ft_st = extract_case_ft_stats(tc, clamp_to_refresh=clamp_to_refresh)
    lat_st = extract_case_latency_stats(tc, latency_stage=latency_stage)
    laft_res = compute_laft(ft_st, lat_st, preset=laft_preset)

    return {
        "latency_geomean_ms": lat_gm,
        "latency_median_ms": lat_med,
        "latency_p95_ms": lat_p95,
        "latency_stddev_ms": lat_sd,
        "latency_ci95_low_ms": lat_ci_low,
        "latency_ci95_high_ms": lat_ci_high,
        "latency_ci95_moe_ms": lat_ci_half,
        "effective_fps": fps,
        "gpu_power_w": pwr,
        "gpu_work_index_pct": gpu_work_idx,
        "mj_per_frame": mj_frame,
        "fps_per_watt": fps_per_w,
        "effective_display_ft_ms": ft_st["ft_eff_ms"] if ft_st else None,
        "effective_display_ft_fps": ft_st["ft_eff_fps"] if ft_st else None,
        "effective_latency_ms": lat_st["l_eff_ms"] if lat_st else None,
        "laft_ms": laft_res["laft_ms"] if laft_res else None,
    }


def build_pareto_point_tooltip(
    tc: dict[str, Any],
    metrics: dict[str, float | None] | None = None,
    *,
    laft_preset: str = DEFAULT_LAFT_PRESET,
    latency_stage: str = "AUTO",
) -> str:
    """Build a rich multi-line Pareto point tooltip including LAFT, FT_eff, and L_eff when available."""
    norm_p = normalize_laft_preset(laft_preset)
    p_short = str(LAFT_PRESETS[norm_p]["short"])
    m = metrics if metrics is not None else extract_case_pareto_metrics(
        tc, latency_stage=latency_stage, laft_preset=norm_p
    )
    ft_st = extract_case_ft_stats(tc, clamp_to_refresh=True)
    lat_st = extract_case_latency_stats(tc, latency_stage=latency_stage)
    laft_res = compute_laft(ft_st, lat_st, preset=norm_p)

    lines: list[str] = []
    if laft_res is not None:
        src_lbl = latency_source_short_label(laft_res["latency_source"])
        lines.append(f"LAFT ({p_short}, {src_lbl}): {laft_res['laft_ms']:.2f} ms")
        lines.append(
            f"FT_eff: {laft_res['ft_eff_ms']:.2f} ms ({laft_res['ft_eff_fps']:.1f} FPS)"
        )
        lines.append(f"L_eff: {laft_res['l_eff_ms']:.2f} ms")
    else:
        if m.get("effective_display_ft_ms") is not None:
            ft_v = float(m["effective_display_ft_ms"])
            ft_fps = float(m.get("effective_display_ft_fps") or (1000.0 / ft_v))
            lines.append(f"FT_eff: {ft_v:.2f} ms ({ft_fps:.1f} FPS)")
        if m.get("effective_latency_ms") is not None:
            lines.append(f"L_eff: {float(m['effective_latency_ms']):.2f} ms")

    if m.get("effective_fps") is not None:
        lines.append(f"Effective FPS: {float(m['effective_fps']):.1f} FPS")
    if m.get("latency_geomean_ms") is not None:
        lines.append(f"Latency Geomean: {float(m['latency_geomean_ms']):.2f} ms")
    if m.get("gpu_power_w") is not None:
        lines.append(f"GPU Power: {float(m['gpu_power_w']):.0f} W")
    return "\n".join(lines)


def compute_weighted_scores(
    cases: Sequence[dict[str, Any]],
    *,
    w_latency: float = 50.0,
    w_fps: float = 35.0,
    w_power: float = 15.0,
    latency_key: str = "latency_geomean_ms",
    latency_stage: str = "AUTO",
) -> dict[int, float | None]:
    """
    Compute 0–100 composite utility scores across ``cases`` using min-max normalized
    ``latency`` (inverted), ``effective_fps``, and ``gpu_power_w`` (inverted).

    - Weights are normalized to sum to 1.0 (falling back to 50/35/15 if all <= 0).
    - Zero-spread metrics (all finite values equal) contribute a neutral 1.0 so no case is penalized.
    - Missing metrics on a case re-normalize across that case's available weighted dimensions
      (returns ``None`` only if none of the weighted dimensions are available on that case).
    """
    wl = max(0.0, float(w_latency))
    wf = max(0.0, float(w_fps))
    wp = max(0.0, float(w_power))
    w_sum = wl + wf + wp
    if w_sum <= 0.0:
        wl, wf, wp = 0.50, 0.35, 0.15
    else:
        wl, wf, wp = wl / w_sum, wf / w_sum, wp / w_sum

    lat_metric_key = latency_key if latency_key in ("latency_geomean_ms", "latency_median_ms", "latency_p95_ms") else "latency_geomean_ms"
    metrics_by_id: dict[int, dict[str, float | None]] = {
        int(tc["id"]): extract_case_pareto_metrics(tc, latency_stage=latency_stage)
        for tc in cases
    }

    def _bounds(key: str) -> tuple[float, float] | None:
        vals = [m[key] for m in metrics_by_id.values() if m[key] is not None]
        if not vals:
            return None
        return min(vals), max(vals)

    lat_bounds = _bounds(lat_metric_key)
    fps_bounds = _bounds("effective_fps")
    pwr_bounds = _bounds("gpu_power_w")

    def _norm(val: float | None, bounds: tuple[float, float] | None, *, invert: bool) -> float | None:
        if val is None or bounds is None:
            return None
        lo, hi = bounds
        span = hi - lo
        if span <= 1e-12:
            return 1.0
        frac = (val - lo) / span
        return (1.0 - frac) if invert else frac

    scores: dict[int, float | None] = {}
    for cid, m in metrics_by_id.items():
        parts: list[tuple[float, float]] = []
        n_lat = _norm(m[lat_metric_key], lat_bounds, invert=True)
        n_fps = _norm(m["effective_fps"], fps_bounds, invert=False)
        n_pwr = _norm(m["gpu_power_w"], pwr_bounds, invert=True)

        if wl > 0.0 and n_lat is not None:
            parts.append((wl, n_lat))
        if wf > 0.0 and n_fps is not None:
            parts.append((wf, n_fps))
        if wp > 0.0 and n_pwr is not None:
            parts.append((wp, n_pwr))

        if not parts:
            scores[cid] = None
            continue
        active_w = sum(w for w, _ in parts)
        raw_score = sum(w * v for w, v in parts) / active_w
        scores[cid] = max(0.0, min(100.0, raw_score * 100.0))

    return scores


def compute_pareto_frontier_2d(
    points: Sequence[tuple[int, float, float]],
    x_dir: str = "higher",
    y_dir: str = "lower",
) -> ParetoResult:
    """
    Compute the general 2D Pareto frontier for ``(case_id, x_val, y_val)`` points
    supporting all four optimization direction combinations:
      - ``x_dir``: ``"higher"`` or ``"lower"``
      - ``y_dir``: ``"higher"`` or ``"lower"``

    Returns ``ParetoResult(frontier_ids, dominated_by)`` where:
      - ``frontier_ids`` are non-dominated case IDs sorted ascending along X (tie-broken by Y, then ID).
      - ``dominated_by`` maps each dominated case ID to the closest dominating frontier point in
        normalized ``(x, y)`` space.
    """
    if x_dir not in ("lower", "higher"):
        raise ValueError(f"Invalid x_dir: {x_dir!r} (expected 'lower' or 'higher')")
    if y_dir not in ("lower", "higher"):
        raise ValueError(f"Invalid y_dir: {y_dir!r} (expected 'lower' or 'higher')")

    valid: list[tuple[int, float, float]] = [
        (int(cid), float(x), float(y))
        for cid, x, y in points
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    if not valid:
        return ParetoResult(frontier_ids=[], dominated_by={})

    max_x = x_dir == "higher"
    max_y = y_dir == "higher"

    def _dominates(q: tuple[int, float, float], p: tuple[int, float, float]) -> bool:
        _, qx, qy = q
        _, px, py = p
        x_ge = (qx >= px) if max_x else (qx <= px)
        y_ge = (qy >= py) if max_y else (qy <= py)
        if not (x_ge and y_ge):
            return False
        x_gt = (qx > px) if max_x else (qx < px)
        y_gt = (qy > py) if max_y else (qy < py)
        return x_gt or y_gt

    frontier_pts: list[tuple[int, float, float]] = []
    dominated_pts: list[tuple[int, float, float]] = []

    for p in valid:
        if any(_dominates(q, p) for q in valid if q[0] != p[0]):
            dominated_pts.append(p)
        else:
            frontier_pts.append(p)

    # Sort frontier ascending along X (tie-break: better Y first, then case_id)
    frontier_pts.sort(key=lambda pt: (pt[1], -pt[2] if max_y else pt[2], pt[0]))
    frontier_ids = [pt[0] for pt in frontier_pts]

    if not dominated_pts:
        return ParetoResult(frontier_ids=frontier_ids, dominated_by={})

    xs = [pt[1] for pt in valid]
    ys = [pt[2] for pt in valid]
    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)
    x_scale = x_span if x_span > 0.0 else 1.0
    y_scale = y_span if y_span > 0.0 else 1.0

    dominated_by: dict[int, int] = {}
    for p in dominated_pts:
        pid, px, py = p
        dominators = [q for q in frontier_pts if _dominates(q, p)]
        if not dominators:
            dominators = [q for q in valid if q[0] != pid and _dominates(q, p)]

        closest = min(
            dominators,
            key=lambda q: (
                ((q[1] - px) / x_scale) ** 2 + ((q[2] - py) / y_scale) ** 2,
                q[0],
            ),
        )
        dominated_by[pid] = closest[0]

    return ParetoResult(frontier_ids=frontier_ids, dominated_by=dominated_by)


def compute_pareto_frontier(
    points: Sequence[tuple[int, float, float]],
    maximize_x: bool = True,
) -> ParetoResult:
    """Backwards-compatible 2D Pareto frontier wrapper (minimize Y latency; maximize or minimize X)."""
    return compute_pareto_frontier_2d(
        points,
        x_dir="higher" if maximize_x else "lower",
        y_dir="lower",
    )


def compute_pareto_frontier_3d(
    cases: Sequence[dict[str, Any]],
    *,
    latency_key: str = "latency_geomean_ms",
    latency_stage: str = "AUTO",
) -> set[int]:
    """
    Compute 3D Pareto-optimal case IDs simultaneously optimizing:
      - ``effective_fps`` (higher is better)
      - ``latency`` (lower is better)
      - ``gpu_power_w`` (lower is better)

    Only cases with finite values for all three dimensions participate.
    Returns the set of non-dominated 3D-optimal ``case_id``s.
    """
    lat_k = latency_key if latency_key in ("latency_geomean_ms", "latency_median_ms", "latency_p95_ms") else "latency_geomean_ms"
    valid: list[tuple[int, float, float, float]] = []
    for tc in cases:
        m = extract_case_pareto_metrics(tc, latency_stage=latency_stage)
        fps, lat, pwr = m["effective_fps"], m[lat_k], m["gpu_power_w"]
        if fps is not None and lat is not None and pwr is not None:
            valid.append((int(tc["id"]), float(fps), float(lat), float(pwr)))

    if not valid:
        return set()

    def _dom3(q: tuple[int, float, float, float], p: tuple[int, float, float, float]) -> bool:
        _, qf, ql, qp = q
        _, pf, pl, pp = p
        if not (qf >= pf and ql <= pl and qp <= pp):
            return False
        return (qf > pf) or (ql < pl) or (qp < pp)

    return {
        p[0]
        for p in valid
        if not any(_dom3(q, p) for q in valid if q[0] != p[0])
    }
