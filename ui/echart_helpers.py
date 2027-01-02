from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
import math
from typing import Any

import numpy as np

from analysis.laft import DEFAULT_LAFT_PRESET, LAFT_PRESETS, extract_case_laft
from analysis.metrics import classify_delta, compute_energy_per_frame_mj, get_metric_spec
from analysis.pareto import compute_pareto_frontier
from analysis.waveform import apply_oled_dedip_filter, build_geomean_composite_waveform
from pipeline_analysis import compute_smoothed_fps
from stats import HARD_MIN_LATENCY_MS, classify_run_pooled_anomalies, compute_series_ci95, detect_total_latency_outliers
from ui.colors import (
    HWINFO_STRIP_COLORS,
    INK_ON_DARK,
    PIPELINE_OVERLAY_COLORS,
    VARIANCE_BUCKET_COLORS,
    contrast_vendor_color,
    live_osltt_plot_palette,
    waveform_trace_palette,
)
from ui.helpers import short_run_label
from ui.theme import DEFAULT_UI_DENSITY, FONT_SANS, chart_font_sizes, get_chart_palette


MONO_FONT = "JetBrains Mono, Consolas, monospace"
SANS_FONT = FONT_SANS


def echart_palette(dark: bool = True, density: str = DEFAULT_UI_DENSITY) -> dict[str, Any]:
    """Return the standardized theme palette (including density-scaled font sizes) for ECharts views."""
    return get_chart_palette(dark=dark, density=density)


def _fonts(pal: dict[str, Any]) -> dict[str, int]:
    f = pal.get("fonts")
    if isinstance(f, dict):
        return f
    return chart_font_sizes(str(pal.get("density") or DEFAULT_UI_DENSITY))


def echart_renderer_for_points(point_count: int, *, svg_threshold: int = 800) -> str:
    """Use crisp SVG rendering for standard charts; fall back to Canvas only for huge traces."""
    return "svg" if int(point_count) <= int(svg_threshold) else "canvas"


def _echart_slider_datazoom(
    pal: dict[str, Any],
    *,
    x_axis_index: int | list[int] = 0,
    height: int = 18,
    bottom: int = 6,
    start: float | None = None,
    end: float | None = None,
    show_detail: bool = True,
) -> dict[str, Any]:
    """Build a consistent themed ECharts slider dataZoom control."""
    cfg: dict[str, Any] = {
        "type": "slider",
        "xAxisIndex": x_axis_index,
        "height": height,
        "bottom": bottom,
        "borderColor": pal["grid"],
        "backgroundColor": pal["bg"],
        "fillerColor": pal.get("datazoom_fill", "rgba(33, 150, 243, 0.16)"),
        "filterMode": "none",
    }
    if start is not None:
        cfg["start"] = start
    if end is not None:
        cfg["end"] = end
    if show_detail:
        cfg["textStyle"] = {"color": pal["text_muted"], "fontFamily": MONO_FONT, "fontSize": 10}
    else:
        cfg["showDetail"] = False
    return cfg


def echart_tooltip(
    pal: dict[str, Any],
    *,
    trigger: str = "item",
    formatter_js: str | None = None,
    position_js: str | None = None,
    axis_pointer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fs = _fonts(pal)
    tip: dict[str, Any] = {
        "trigger": trigger,
        "transitionDuration": 0,
        "displayTransition": False,
        "confine": True,
        "extraCssText": "box-shadow: none; pointer-events: none;",
        "backgroundColor": pal["bg"],
        "borderColor": pal["grid"],
        "borderWidth": 1,
        "textStyle": {"color": pal["text"], "fontFamily": SANS_FONT, "fontSize": fs["tooltip"]},
    }
    if axis_pointer:
        tip["axisPointer"] = axis_pointer
    if formatter_js:
        tip[":formatter"] = formatter_js
    if position_js:
        tip[":position"] = position_js
    return tip


def _crosshair_axis_pointer(pal: dict[str, Any]) -> dict[str, Any]:
    """Subtle crosshair axis pointer so vertical cursor motion updates nearest-point tooltips."""
    fs = _fonts(pal)
    return {
        "type": "cross",
        "animation": False,
        "lineStyle": {"color": pal["text_subtle"], "width": 1, "type": "dashed"},
        "crossStyle": {"color": pal["text_subtle"], "width": 1, "type": "dashed"},
        "label": {
            "backgroundColor": pal["bg"],
            "borderColor": pal["grid"],
            "borderWidth": 1,
            "color": pal["text_muted"],
            "fontFamily": MONO_FONT,
            "fontSize": max(9, fs["mark_label"] - 1),
        },
    }


def _fast_hover_axis_pointer() -> dict[str, Any]:
    """Place the hover crosshair on its own dedicated Canvas layer (``zlevel: 2``) and suppress
    ``triggerEmphasis`` so mouse movement never repaints the dense ``zlevel: 0`` chart bitmap on CPU."""
    return {"zlevel": 2, "triggerEmphasis": False, "animation": False}


def _nearest_point_tooltip(pal: dict[str, Any], render_one_js: str) -> dict[str, Any]:
    """Build an axis-triggered tooltip whose content updates live on EVERY pixel (including vertical motion)."""
    formatter_js = (
        "function(params) {"
        f"  const renderOne = {render_one_js};"
        "  const pick = (typeof window !== 'undefined' && window.__llPickNearestParam)"
        "    ? window.__llPickNearestParam(params)"
        "    : (Array.isArray(params) ? params[0] : params);"
        "  return pick ? renderOne(pick) : '';"
        "}"
    )
    position_js = (
        "function(point, params, dom, rect, size) {"
        f"  const renderOne = {render_one_js};"
        "  if (typeof window !== 'undefined' && window.__llNearestTooltipPosition) {"
        "    return window.__llNearestTooltipPosition(point, params, dom, rect, size, renderOne);"
        "  }"
        "  return [point[0] + 14, point[1] + 14];"
        "}"
    )
    return echart_tooltip(
        pal,
        trigger="axis",
        formatter_js=formatter_js,
        position_js=position_js,
        axis_pointer=_crosshair_axis_pointer(pal),
    )


def _nearest_xy_render_one_js(
    pal: dict[str, Any],
    *,
    x_prefix: str = "",
    x_suffix: str = " ms",
    x_decimals: int = 2,
    y_suffix: str = " ms",
    y_decimals: int = 2,
) -> str:
    """Return a single-item JS renderer `function(pick) -> html` for XY nearest-point tooltips."""
    fs = _fonts(pal)
    return (
        "function(pick) {"
        "  if (!pick) return '';"
        "  const v = pick.value;"
        "  const xv = Array.isArray(v) ? Number(v[0]) : Number(pick.axisValue);"
        "  const yv = Array.isArray(v) ? Number(v[1]) : Number((pick.data && pick.data.value !== undefined) ? pick.data.value : v);"
        "  if (!Number.isFinite(yv)) return '';"
        f"  const xTxt = Number.isFinite(xv) ? ('{x_prefix}' + xv.toFixed({x_decimals}) + '{x_suffix}') : String(pick.axisValue || '');"
        f"  const yTxt = yv.toFixed({y_decimals}) + '{y_suffix}';"
        f"  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px;line-height:1.45\">'"
        "    + pick.marker + ' <b>' + (pick.seriesName || '') + '</b><br/>'"
        f"    + '<span style=\"color:{pal['text_muted']}\">' + xTxt + '</span> · <b>' + yTxt + '</b></div>';"
        "}"
    )


def _nearest_xy_tooltip(
    pal: dict[str, Any],
    *,
    x_prefix: str = "",
    x_suffix: str = " ms",
    x_decimals: int = 2,
    y_suffix: str = " ms",
    y_decimals: int = 2,
) -> dict[str, Any]:
    return _nearest_point_tooltip(
        pal,
        _nearest_xy_render_one_js(
            pal,
            x_prefix=x_prefix,
            x_suffix=x_suffix,
            x_decimals=x_decimals,
            y_suffix=y_suffix,
            y_decimals=y_decimals,
        ),
    )


def echart_value_axis(
    pal: dict[str, Any],
    *,
    name: str = "",
    min_val: float | None = None,
    max_val: float | None = None,
    scale: bool = False,
    show_grid: bool = True,
    show_axis_line: bool = False,
    name_location: str | None = None,
    name_gap: int | None = None,
    name_font_size: float | None = None,
) -> dict[str, Any]:
    fs = _fonts(pal)
    axis: dict[str, Any] = {
        "type": "value",
        "axisLabel": {
            "color": pal["text_muted"],
            "fontFamily": MONO_FONT,
            "fontSize": fs["axis_label"],
        },
        "splitLine": {"lineStyle": {"color": pal["grid"]}} if show_grid else {"show": False},
    }
    if scale:
        axis["scale"] = True
    if min_val is not None:
        axis["min"] = min_val
    if max_val is not None:
        axis["max"] = max_val
    if name:
        axis["name"] = name
        axis["nameTextStyle"] = {
            "color": pal["text_muted"],
            "fontFamily": SANS_FONT,
            "fontSize": name_font_size if name_font_size is not None else fs["axis_name"],
        }
    if name_location:
        axis["nameLocation"] = name_location
    if name_gap is not None:
        axis["nameGap"] = name_gap
    if show_axis_line:
        axis["axisLine"] = {"lineStyle": {"color": pal["spine"]}}
    return axis


def echart_category_axis(
    pal: dict[str, Any],
    data: list[str],
    *,
    mono: bool = False,
    text_muted: bool = False,
    show_tick: bool = True,
    show_split: bool = False,
) -> dict[str, Any]:
    fs = _fonts(pal)
    label_cfg: dict[str, Any] = {
        "color": pal["text_muted"] if text_muted else pal["text"],
        "fontFamily": MONO_FONT if mono else SANS_FONT,
        "fontSize": fs["axis_label"],
    }
    axis: dict[str, Any] = {
        "type": "category",
        "data": data,
        "axisLabel": label_cfg,
        "axisLine": {"lineStyle": {"color": pal["spine"]}},
        "splitLine": {"show": show_split},
    }
    if not show_tick:
        axis["axisTick"] = {"show": False}
    return axis


def compute_y_bounds(
    values: Iterable[float],
    *,
    extra_vals: Iterable[float] = (),
    pad_lo: float = 0.12,
    pad_hi: float = 0.14,
) -> tuple[float, float]:
    """Compute non-clipping yAxis bounds that enclose data values and reference lines."""
    all_vals: list[float] = []
    for src in (values, extra_vals):
        for v in src:
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                all_vals.append(fv)
    y_lo = min(all_vals) if all_vals else 0.0
    y_hi = max(all_vals) if all_vals else 10.0
    span = max(2.0, y_hi - y_lo)
    return round(max(0.0, y_lo - span * pad_lo), 1), round(y_hi + span * pad_hi, 1)


Y_SCALE_MODES: tuple[str, ...] = ("auto", "fit_all", "full_raw", "preset", "custom")

FRAMETIME_Y_PRESETS: tuple[tuple[float, float], ...] = (
    (0.0, 10.0),
    (0.0, 20.0),
    (0.0, 33.0),
    (0.0, 50.0),
    (0.0, 100.0),
)

FRAMERATE_Y_PRESETS: tuple[tuple[float, float], ...] = (
    (0.0, 60.0),
    (0.0, 120.0),
    (0.0, 165.0),
    (0.0, 240.0),
    (0.0, 360.0),
    (0.0, 500.0),
)


def default_y_scale_pref() -> dict[str, Any]:
    """Return a fresh default Y-axis scale preference dict (`Auto (Core)`)."""
    return {"mode": "auto", "min": None, "max": None, "preset": None}


def y_scale_presets_for_kind(kind: str) -> tuple[tuple[float, float], ...]:
    """Return mode-aware fixed Y-axis presets for ``frametime`` (ms) or ``framerate`` (FPS)."""
    return FRAMETIME_Y_PRESETS if str(kind).lower() == "frametime" else FRAMERATE_Y_PRESETS


def _opt_finite_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def normalize_y_scale_pref(pref: dict[str, Any] | None, *, kind: str = "framerate") -> dict[str, Any]:
    """Normalize and validate a Y-axis scale preference dictionary."""
    if not isinstance(pref, dict):
        return default_y_scale_pref()
    mode = str(pref.get("mode") or "auto").strip().lower()
    if mode not in Y_SCALE_MODES:
        mode = "auto"

    c_min = _opt_finite_float(pref.get("min"))
    c_max = _opt_finite_float(pref.get("max"))
    raw_preset = pref.get("preset")
    preset_hi: float | None = None
    if isinstance(raw_preset, (list, tuple)) and len(raw_preset) >= 2:
        preset_hi = _opt_finite_float(raw_preset[1])
    else:
        preset_hi = _opt_finite_float(raw_preset)

    if mode == "preset":
        if preset_hi is None or preset_hi <= 0.0:
            return default_y_scale_pref()
        return {"mode": "preset", "min": 0.0, "max": float(preset_hi), "preset": float(preset_hi)}

    if mode == "custom":
        if c_min is not None and c_min < 0.0:
            c_min = 0.0
        if c_min is None and c_max is None:
            return default_y_scale_pref()
        if c_max is not None and c_max <= 0.0:
            return default_y_scale_pref()
        if c_min is not None and c_max is not None and c_min >= c_max:
            return default_y_scale_pref()
        return {"mode": "custom", "min": c_min, "max": c_max, "preset": None}

    return {"mode": mode, "min": None, "max": None, "preset": None}


def is_default_y_scale(pref: dict[str, Any] | None, *, kind: str = "framerate") -> bool:
    """Return True when the normalized Y-axis scale is the default `auto` mode."""
    return normalize_y_scale_pref(pref, kind=kind)["mode"] == "auto"


def _fmt_bound_num(val: float) -> str:
    fv = float(val)
    if abs(fv - round(fv)) < 1e-6:
        return str(int(round(fv)))
    return f"{fv:.1f}".rstrip("0").rstrip(".")


def format_y_scale_button_label(pref: dict[str, Any] | None, *, kind: str = "framerate") -> str:
    """Return a compact toolbar pill label for the active Y-axis scale setting."""
    norm = normalize_y_scale_pref(pref, kind=kind)
    mode = norm["mode"]
    unit_suffix = " ms" if str(kind).lower() == "frametime" else ""
    if mode == "auto":
        return "Y: Auto"
    if mode == "fit_all":
        return "Y: Fit All"
    if mode == "full_raw":
        return "Y: Full Fit"
    if mode == "preset" and norm.get("preset") is not None:
        return f"Y: 0–{_fmt_bound_num(float(norm['preset']))}{unit_suffix}"
    if mode == "custom":
        lo_s = _fmt_bound_num(float(norm["min"])) if norm.get("min") is not None else "Auto"
        hi_s = _fmt_bound_num(float(norm["max"])) if norm.get("max") is not None else "Auto"
        return f"Y: {lo_s}–{hi_s}{unit_suffix}"
    return "Y: Auto"


def _nice_step(span: float) -> float:
    s = max(abs(float(span)), 1e-6) / 12.0
    exp = math.floor(math.log10(s))
    base = 10.0 ** exp
    frac = s / base
    if frac <= 1.0:
        nice = 1.0
    elif frac <= 2.0:
        nice = 2.0
    elif frac <= 5.0:
        nice = 5.0
    else:
        nice = 10.0
    return nice * base


def _nice_ceil(val: float, step: float) -> float:
    st = max(float(step), 1e-6)
    return round(math.ceil((float(val) - 1e-9) / st) * st, 3)


def _nice_floor(val: float, step: float) -> float:
    st = max(float(step), 1e-6)
    return round(math.floor((float(val) + 1e-9) / st) * st, 3)


def _extract_finite_positive(values: Iterable[Any] | None) -> list[float]:
    if values is None:
        return []
    if isinstance(values, np.ndarray):
        arr = values.astype(np.float64, copy=False)
        mask = np.isfinite(arr) & (arr > 0.0)
        if not np.any(mask):
            return []
        return [float(x) for x in arr[mask].tolist()]
    out: list[float] = []
    for v in values:
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv) and fv > 0.0:
            out.append(fv)
    return out


def _extract_primary_overlay_values(overlay_traces: list[dict[str, Any]] | None) -> list[float]:
    out: list[float] = []
    for ov in overlay_traces or ():
        if str(ov.get("render_target") or "primary").lower() == "strip":
            continue
        for pt in ov.get("points") or ():
            if pt is None or len(pt) < 2 or pt[1] is None:
                continue
            try:
                fv = float(pt[1])
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv) and fv > 0.0:
                out.append(fv)
    return out


def _compute_core_frametime_auto_bounds(
    primary_vals: list[float],
    ref_vals: list[float],
    *,
    has_overlays: bool,
) -> tuple[float, float]:
    """Compute core/IQR-anchored Auto bounds for Frametime so isolated extreme stutter spikes don't crush baseline."""
    if not primary_vals:
        return (0.0, 33.3)
    if len(primary_vals) >= 20:
        arr = np.asarray(primary_vals, dtype=np.float64)
        q1, q3, p99 = np.percentile(arr, [25.0, 75.0, 99.0])
        iqr = max(0.5, float(q3 - q1))
        core_cap = max(float(p99) * 1.35, float(q3) + 3.0 * iqr)
        core_vals = arr[arr <= core_cap]
        if core_vals.size >= max(5, int(arr.size * 0.8)):
            filtered_refs = [rv for rv in ref_vals if rv <= core_cap]
            y_lo, y_hi = compute_y_bounds(core_vals.tolist(), extra_vals=filtered_refs, pad_lo=0.12, pad_hi=0.14)
            return (0.0 if has_overlays else max(0.0, y_lo)), y_hi
    y_lo, y_hi = compute_y_bounds(primary_vals, extra_vals=ref_vals, pad_lo=0.12, pad_hi=0.14)
    return (0.0 if has_overlays else max(0.0, y_lo)), y_hi


def _compute_padded_enclosing_bounds(
    vals: list[float],
    *,
    kind: str,
    pad_frac: float = 0.09,
    force_zero_floor: bool = False,
) -> tuple[float, float]:
    """Compute nice-tick enclosing bounds over all finite positive values."""
    if not vals:
        return (0.0, 33.3) if str(kind).lower() == "frametime" else (0.0, 120.0)
    lo_raw = min(vals)
    hi_raw = max(vals)
    span = max(2.0 if str(kind).lower() == "frametime" else 10.0, hi_raw - lo_raw)
    pad = max(0.5 if str(kind).lower() == "frametime" else 2.0, span * pad_frac)
    step = _nice_step(hi_raw - (0.0 if force_zero_floor else lo_raw) + 2.0 * pad)
    y_hi = _nice_ceil(hi_raw + pad, step)
    if force_zero_floor or str(kind).lower() == "frametime":
        y_lo = 0.0
    else:
        y_lo = max(0.0, _nice_floor(lo_raw - pad, step))
        if y_lo < hi_raw * 0.12:
            y_lo = 0.0
    if y_hi <= y_lo:
        y_hi = round(y_lo + max(1.0, step), 3)
    return float(y_lo), float(y_hi)


def resolve_primary_y_axis_bounds(
    primary_vals: Iterable[float],
    *,
    kind: str,
    y_scale: dict[str, Any] | None = None,
    raw_primary_vals: Iterable[float] | None = None,
    overlay_traces: list[dict[str, Any]] | None = None,
    ref_vals: Iterable[float] = (),
) -> tuple[float, float]:
    """Resolve ``(y_min, y_max)`` strictly for ``yAxis[0]`` across all L2/L3 Frametime & Framerate timelines.

    Supported modes in ``y_scale``:
      - ``auto``: core baseline auto-scaling anchored to PresentMon's main distribution.
      - ``fit_all``: enclose displayed primary trace + all active primary-pane overlays.
      - ``full_raw``: enclose unfiltered raw primary samples + all active primary-pane overlays.
      - ``preset``: fixed ``[0, N]`` range from mode-aware presets.
      - ``custom``: user-supplied ``min`` and/or ``max`` (blank side resolved via ``fit_all``).
    """
    is_ft = str(kind).lower() == "frametime"
    norm = normalize_y_scale_pref(y_scale, kind=kind)
    mode = norm["mode"]

    clean_primary = _extract_finite_positive(primary_vals)
    clean_ref = _extract_finite_positive(ref_vals)
    clean_ov = _extract_primary_overlay_values(overlay_traces)
    has_primary_ov = bool(clean_ov)

    def _auto_bounds() -> tuple[float, float]:
        if is_ft:
            return _compute_core_frametime_auto_bounds(
                clean_primary, clean_ref, has_overlays=has_primary_ov
            )
        y_lo, y_hi = compute_y_bounds(clean_primary, extra_vals=clean_ref, pad_lo=0.12, pad_hi=0.16)
        y_lo = max(0.0, y_lo)
        if has_primary_ov and clean_primary:
            y_hi = max(y_hi, float(math.ceil(max(clean_primary) * 1.25)))
        return y_lo, y_hi

    def _fit_all_bounds() -> tuple[float, float]:
        combined = [*clean_primary, *clean_ov, *clean_ref]
        return _compute_padded_enclosing_bounds(
            combined,
            kind=kind,
            pad_frac=0.09,
            force_zero_floor=is_ft,
        )

    if mode == "auto":
        return _auto_bounds()

    if mode == "fit_all":
        return _fit_all_bounds()

    if mode == "full_raw":
        clean_raw = _extract_finite_positive(raw_primary_vals) if raw_primary_vals is not None else clean_primary
        combined_raw = [*clean_raw, *clean_primary, *clean_ov]
        return _compute_padded_enclosing_bounds(
            combined_raw,
            kind=kind,
            pad_frac=0.08,
            force_zero_floor=is_ft,
        )

    if mode == "preset":
        hi = float(norm["preset"])
        return 0.0, hi

    if mode == "custom":
        c_min = norm.get("min")
        c_max = norm.get("max")
        if c_min is not None and c_max is not None:
            if float(c_min) < float(c_max):
                return float(c_min), float(c_max)
            return _auto_bounds()
        fa_lo, fa_hi = _fit_all_bounds()
        if c_min is not None and c_max is None:
            lo = max(0.0, float(c_min))
            hi = fa_hi if fa_hi > lo else _nice_ceil(lo + max(5.0, lo * 0.25), _nice_step(max(10.0, lo)))
            return lo, hi
        if c_max is not None and c_min is None:
            hi = float(c_max)
            if hi <= 0.0:
                return _auto_bounds()
            lo = fa_lo if fa_lo < hi else 0.0
            return max(0.0, lo), hi

    return _auto_bounds()


def _filter_y_marklines(
    mark_lines: list[dict[str, Any]],
    y_min: float,
    y_max: float,
) -> list[dict[str, Any]]:
    """Drop horizontal yAxis markLines that fall outside [y_min, y_max] so ECharts never clips or stretches."""
    kept: list[dict[str, Any]] = []
    for item in mark_lines:
        if isinstance(item, dict) and "yAxis" in item and item["yAxis"] is not None:
            try:
                yv = float(item["yAxis"])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(yv) or yv < y_min or yv > y_max:
                continue
        kept.append(item)
    return kept


def _clamp_y_markareas(
    mark_areas: list[list[dict[str, Any]]],
    y_min: float,
    y_max: float,
) -> list[list[dict[str, Any]]]:
    """Clamp horizontal yAxis markAreas into [y_min, y_max] and drop areas fully outside the visible band."""
    kept: list[list[dict[str, Any]]] = []
    for pair in mark_areas:
        if len(pair) != 2 or "yAxis" not in pair[0] or "yAxis" not in pair[1]:
            kept.append(pair)
            continue
        try:
            lo = float(pair[0]["yAxis"])
            hi = float(pair[1]["yAxis"])
        except (TypeError, ValueError):
            continue
        c_lo = max(y_min, min(lo, hi))
        c_hi = min(y_max, max(lo, hi))
        if c_hi <= c_lo:
            continue
        p0 = dict(pair[0])
        p1 = dict(pair[1])
        p0["yAxis"] = round(c_lo, 3)
        p1["yAxis"] = round(c_hi, 3)
        kept.append([p0, p1])
    return kept


def build_sd_reference_overlays(
    pal: dict[str, Any],
    *,
    median: float | None = None,
    mean: float | None = None,
    stddev: float | None = None,
    upper_fence: float | None = None,
    lower_fence: float | None = None,
    include_fences_in_bounds: bool = False,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], list[float]]:
    """Build ECharts markLine and markArea overlays for Median, ±1 SD band, and optional IQR fences.

    Returns (mark_lines, mark_areas, ref_y_vals) where ref_y_vals contains the reference y-levels
    that should be enclosed by the y-axis bounds.
    """
    fs = _fonts(pal)
    mark_lines: list[dict[str, Any]] = []
    mark_areas: list[list[dict[str, Any]]] = []
    ref_y_vals: list[float] = []

    if median is not None:
        med_f = float(median)
        ref_y_vals.append(med_f)
        mark_lines.append(
            {
                "yAxis": round(med_f, 2),
                "lineStyle": {"type": "dashed", "color": pal["accent"], "width": 1.3},
                "label": {
                    "position": "insideEndTop",
                    "formatter": f"Median {med_f:.2f} ms",
                    "color": pal["accent"],
                    "fontFamily": MONO_FONT,
                    "fontSize": fs["mark_label"],
                },
            }
        )

    if mean is not None and stddev is not None and float(stddev) > 0:
        sd_plus = float(mean) + float(stddev)
        sd_minus = max(0.0, float(mean) - float(stddev))
        ref_y_vals.extend([sd_plus, sd_minus])
        sd_bg = pal.get("iqr_band_bg", "rgba(33, 150, 243, 0.08)")
        mark_areas.append(
            [
                {"yAxis": round(sd_minus, 2), "itemStyle": {"color": sd_bg}},
                {"yAxis": round(sd_plus, 2)},
            ]
        )
        mark_lines.append(
            {
                "yAxis": round(sd_plus, 2),
                "lineStyle": {"type": "dotted", "color": pal["info"], "width": 1.2, "opacity": 0.85},
                "label": {
                    "position": "insideEndTop",
                    "formatter": f"+1 SD ({sd_plus:.2f} ms)",
                    "color": pal["info"],
                    "fontFamily": MONO_FONT,
                    "fontSize": fs["mark_label"],
                },
            }
        )
        mark_lines.append(
            {
                "yAxis": round(sd_minus, 2),
                "lineStyle": {"type": "dotted", "color": pal["info"], "width": 1.2, "opacity": 0.85},
                "label": {
                    "position": "insideEndBottom",
                    "formatter": f"-1 SD ({sd_minus:.2f} ms)",
                    "color": pal["info"],
                    "fontFamily": MONO_FONT,
                    "fontSize": fs["mark_label"],
                },
            }
        )

    if upper_fence is not None:
        fence_hi = float(upper_fence)
        if include_fences_in_bounds:
            ref_y_vals.append(fence_hi)
        mark_lines.append(
            {
                "yAxis": round(fence_hi, 2),
                "lineStyle": {"type": "dashed", "color": pal["warning"], "width": 1.3, "opacity": 0.9},
                "label": {
                    "position": "insideEndTop",
                    "formatter": f"IQR High ({fence_hi:.2f} ms)",
                    "color": pal["warning"],
                    "fontFamily": MONO_FONT,
                    "fontSize": fs["mark_label"],
                },
            }
        )

    if lower_fence is not None and float(lower_fence) > 0.0:
        fence_lo = float(lower_fence)
        if include_fences_in_bounds:
            ref_y_vals.append(fence_lo)
        mark_lines.append(
            {
                "yAxis": round(fence_lo, 2),
                "lineStyle": {"type": "dashed", "color": pal["warning"], "width": 1.3, "opacity": 0.9},
                "label": {
                    "position": "insideEndBottom",
                    "formatter": f"IQR Low ({fence_lo:.2f} ms)",
                    "color": pal["warning"],
                    "fontFamily": MONO_FONT,
                    "fontSize": fs["mark_label"],
                },
            }
        )

    return mark_lines, mark_areas, ref_y_vals


def _contrast_series_color(color: str, pal: dict[str, Any]) -> str:
    return contrast_vendor_color(color, dark_mode=bool(pal.get("is_dark", True)))


def _round_group_x_max(max_upper: float) -> float:
    if max_upper >= 10.0:
        return float(math.ceil((max_upper * 1.06) / 5.0) * 5.0)
    return round(max(max_upper * 1.15, 1.0), 1)


def _latency_axis_title(cases: list[dict[str, Any]], *, suffix: str = " — lower is better") -> str:
    classes = {
        (c.get("latency_source") or {}).get("measurement_class")
        for c in cases
        if c.get("latency_source")
    }
    if classes == {"SOFTWARE_ESTIMATE"}:
        return f"PC Latency (ms){suffix}"
    if len(classes) > 1:
        return f"Latency (ms){suffix}"
    return f"End-to-End Latency (ms){suffix}"


def _downsample_preserving_outliers(
    items: list[dict[str, Any]],
    step: int,
    important_ids: set[int],
) -> list[dict[str, Any]]:
    if step <= 1 or not items:
        return items
    out: list[dict[str, Any]] = []
    for idx, m in enumerate(items):
        s_rid = int(m["sample_row_id"] if m.get("sample_row_id") is not None else m["id"])
        if (idx % step == 0) or (s_rid in important_ids):
            out.append(m)
    return out


def build_group_bars_option(
    cases_rev: list[dict[str, Any]],
    labels: list[str],
    pal: dict[str, Any],
    colors: list[str],
    *,
    metric_spec: dict[str, Any] | None = None,
    values_by_case: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an ECharts horizontal bars + custom ±1 SD error bars option for Level 1 (Group)."""
    spec = metric_spec or {}
    domain = str(spec.get("domain") or "latency")
    unit = str(spec.get("unit") or "ms")
    decimals = int(spec.get("decimals") if spec.get("decimals") is not None else 2)
    sd_decimals = 1 if decimals <= 1 else (2 if domain == "efficiency" else 1)
    series_name = f"{spec.get('primary_col') or 'Geomean'} ({unit})"
    axis_title = (
        _latency_axis_title(cases_rev)
        if domain == "latency"
        else str(spec.get("axis_label") or f"{spec.get('label') or 'Metric'} ({unit})")
    )

    bar_data: list[dict[str, Any]] = []
    err_data: list[list[float | int]] = []
    valid_labels: list[str] = []
    for idx, c in enumerate(cases_rev):
        cid = int(c["id"])
        if values_by_case is not None and cid in values_by_case:
            vm = values_by_case[cid]
            raw_v = vm.get("value")
            if raw_v is None:
                continue
            val = float(raw_v)
            sd = float(vm.get("sd") or 0.0)
        else:
            st = c.get("stats") or {}
            if st.get("geomean") is None:
                continue
            val = float(st["geomean"])
            sd = float(st.get("stddev") or 0.0)

        row_idx = len(bar_data)
        valid_labels.append(labels[idx] if idx < len(labels) else f"#{cid}")
        bar_data.append(
            {
                "value": round(val, decimals),
                "caseId": cid,
                "itemStyle": {"color": _contrast_series_color(colors[idx], pal)},
            }
        )
        err_data.append(
            [
                row_idx,
                round(max(0.0, val - sd), decimals),
                round(val + sd, decimals),
                round(val, decimals),
                round(sd, sd_decimals),
            ]
        )
    max_upper = max((float(row[2]) for row in err_data), default=10.0)
    x_max = _round_group_x_max(max_upper) if max_upper >= 2.0 else round(max_upper * 1.25 + 0.1, 2)

    fs = _fonts(pal)
    unit_js = unit.replace("'", "\\'")
    render_err_js = (
        "function(params, api) {"
        "  const yIdx = api.value(0);"
        "  const low = api.coord([api.value(1), yIdx]);"
        "  const high = api.coord([api.value(2), yIdx]);"
        f"  const valTxt = Number(api.value(3)).toFixed({decimals});"
        "  const sd = Number(api.value(4));"
        f"  const lbl = sd > 0 ? (valTxt + ' {unit_js} (±' + sd.toFixed({sd_decimals}) + ')') : (valTxt + ' {unit_js}');"
        "  const children = ["
        f"    {{ type: 'line', shape: {{ x1: low[0], y1: low[1], x2: high[0], y2: high[1] }}, style: {{ stroke: '{pal['danger']}', lineWidth: 1.6 }} }},"
        f"    {{ type: 'line', shape: {{ x1: low[0], y1: low[1] - 4, x2: low[0], y2: low[1] + 4 }}, style: {{ stroke: '{pal['danger']}', lineWidth: 1.6 }} }},"
        f"    {{ type: 'line', shape: {{ x1: high[0], y1: high[1] - 4, x2: high[0], y2: high[1] + 4 }}, style: {{ stroke: '{pal['danger']}', lineWidth: 1.6 }} }},"
        "    { type: 'text', style: {"
        "        text: lbl, x: high[0] + 8, y: high[1],"
        f"        fill: '{pal['text']}',"
        f"        font: '600 {fs['data_label']}px JetBrains Mono, Consolas, monospace',"
        "        textVerticalAlign: 'middle', textAlign: 'left'"
        "    } }"
        "  ];"
        "  return { type: 'group', children: children };"
        "}"
    )

    is_comfy = pal.get("density") == "comfortable"
    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 180,
        "grid": {"left": 245 if is_comfy else 225, "right": 155 if is_comfy else 140, "top": 14, "bottom": 36},
        "tooltip": echart_tooltip(
            pal,
            trigger="axis",
            axis_pointer={"type": "shadow"},
        ),
        "xAxis": echart_value_axis(
            pal,
            name=axis_title,
            min_val=0,
            max_val=x_max,
            show_grid=True,
            show_axis_line=True,
            name_location="middle",
            name_gap=22,
        ),
        "yAxis": echart_category_axis(
            pal,
            valid_labels,
            show_tick=False,
        ),
        "series": [
            {
                "name": series_name,
                "type": "bar",
                "barWidth": 18,
                "data": bar_data,
                "label": {"show": False},
            },
            {
                "name": "±1 SD",
                "type": "custom",
                "data": err_data,
                "z": 6,
                "silent": True,
                "tooltip": {"show": False},
                ":renderItem": render_err_js,
            },
        ],
    }


def build_group_range_option(
    cases_rev: list[dict[str, Any]],
    labels: list[str],
    pal: dict[str, Any],
    colors: list[str],
    *,
    metric_spec: dict[str, Any] | None = None,
    values_by_case: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an ECharts horizontal distribution range plot option for Level 1 (Group).

    Draws Min–Max whiskers, P5–P95 range bars, a vertical Median tick, and a primary
    diamond marker for each measured case in ``cases_rev``.
    """
    spec = metric_spec or {}
    domain = str(spec.get("domain") or "latency")
    unit = str(spec.get("unit") or "ms")
    decimals = int(spec.get("decimals") if spec.get("decimals") is not None else 2)
    prim_label = str(spec.get("primary_col") or "Geomean")
    axis_title = (
        _latency_axis_title(cases_rev)
        if domain == "latency"
        else str(spec.get("axis_label") or f"{spec.get('label') or 'Metric'} ({unit})")
    )

    range_data: list[dict[str, Any]] = []
    gm_data: list[dict[str, Any]] = []
    valid_labels: list[str] = []
    max_upper = 0.0

    for idx, c in enumerate(cases_rev):
        cid = int(c["id"])
        if values_by_case is not None and cid in values_by_case:
            vm = values_by_case[cid]
            if vm.get("value") is None:
                continue
            gm = float(vm["value"])
            med = float(vm.get("median") if vm.get("median") is not None else gm)
            v_min = float(vm.get("min") if vm.get("min") is not None else gm)
            v_max = float(vm.get("max") if vm.get("max") is not None else gm)
            p5 = float(vm.get("p5") if vm.get("p5") is not None else v_min)
            p95 = float(vm.get("p95") if vm.get("p95") is not None else v_max)
            sd = float(vm.get("sd") or 0.0)
        else:
            st = c.get("stats") or {}
            if st.get("geomean") is None:
                continue
            gm = float(st["geomean"])
            med = float(st["median"]) if st.get("median") is not None else gm
            v_min = float(st["min"]) if st.get("min") is not None else gm
            v_max = float(st["max"]) if st.get("max") is not None else gm
            p5 = float(st["p5"]) if st.get("p5") is not None else v_min
            p95 = float(st["p95"]) if st.get("p95") is not None else v_max
            sd = float(st.get("stddev") or 0.0)
        max_upper = max(max_upper, v_max, gm)

        row_idx = len(range_data)
        vis_clr = _contrast_series_color(colors[idx], pal)
        lbl = labels[idx] if idx < len(labels) else f"#{cid}"
        valid_labels.append(lbl)

        range_data.append(
            {
                "value": [
                    row_idx,
                    round(v_min, decimals),
                    round(p5, decimals),
                    round(med, decimals),
                    round(p95, decimals),
                    round(v_max, decimals),
                    round(gm, decimals),
                    round(sd, decimals),
                ],
                "caseId": cid,
                "label": lbl,
                "itemStyle": {"color": vis_clr},
            }
        )
        gm_data.append(
            {
                "value": [round(gm, decimals), row_idx],
                "caseId": cid,
                "label": lbl,
                "geomean": round(gm, decimals),
                "median": round(med, decimals),
                "p5": round(p5, decimals),
                "p95": round(p95, decimals),
                "min": round(v_min, decimals),
                "max": round(v_max, decimals),
                "sd": round(sd, decimals),
                "itemStyle": {
                    "color": vis_clr,
                    "borderColor": pal["surface"],
                    "borderWidth": 1.5,
                },
            }
        )

    if max_upper <= 0.0:
        max_upper = 10.0
    x_max = _round_group_x_max(max_upper) if max_upper >= 2.0 else round(max_upper * 1.25 + 0.1, 2)

    fill_opacity = 0.30 if pal.get("is_dark", True) else 0.24
    fs = _fonts(pal)
    is_comfy = pal.get("density") == "comfortable"
    unit_js = unit.replace("'", "\\'")
    prim_js = prim_label.replace("'", "\\'")
    render_range_js = (
        "function(params, api) {"
        "  const yIdx = api.value(0);"
        "  const pMin = api.coord([api.value(1), yIdx]);"
        "  const p5   = api.coord([api.value(2), yIdx]);"
        "  const pMed = api.coord([api.value(3), yIdx]);"
        "  const p95  = api.coord([api.value(4), yIdx]);"
        "  const pMax = api.coord([api.value(5), yIdx]);"
        f"  const gm   = Number(api.value(6)).toFixed({decimals});"
        "  const clr  = api.visual('color');"
        "  const barH = 12;"
        "  const barW = Math.max(2, p95[0] - p5[0]);"
        "  return { type: 'group', children: ["
        f"    {{ type: 'line', shape: {{ x1: pMin[0], y1: pMin[1], x2: pMax[0], y2: pMax[1] }}, style: {{ stroke: '{pal['text_muted']}', lineWidth: 1.4, opacity: 0.85 }} }},"
        f"    {{ type: 'line', shape: {{ x1: pMin[0], y1: pMin[1] - 4, x2: pMin[0], y2: pMin[1] + 4 }}, style: {{ stroke: '{pal['text_muted']}', lineWidth: 1.4 }} }},"
        f"    {{ type: 'line', shape: {{ x1: pMax[0], y1: pMax[1] - 4, x2: pMax[0], y2: pMax[1] + 4 }}, style: {{ stroke: '{pal['text_muted']}', lineWidth: 1.4 }} }},"
        f"    {{ type: 'rect', shape: {{ x: p5[0], y: p5[1] - barH / 2, width: barW, height: barH, r: 2 }}, style: {{ fill: clr, opacity: {fill_opacity}, stroke: clr, lineWidth: 1.6 }} }},"
        f"    {{ type: 'line', shape: {{ x1: pMed[0], y1: pMed[1] - 7, x2: pMed[0], y2: pMed[1] + 7 }}, style: {{ stroke: '{pal['text']}', lineWidth: 2 }} }},"
        "    { type: 'text', style: {"
        f"        text: gm + ' {unit_js}', x: pMax[0] + 8, y: pMax[1],"
        f"        fill: '{pal['text']}',"
        f"        font: '600 {fs['data_label']}px JetBrains Mono, Consolas, monospace',"
        "        textVerticalAlign: 'middle', textAlign: 'left'"
        "    } }"
        "  ] };"
        "}"
    )

    tooltip_js = (
        "function(params) {"
        "  const arr = Array.isArray(params) ? params : [params];"
        f"  const gmItem = arr.find(function(x) {{ return x && x.seriesName === '{prim_js}'; }}) || arr[0];"
        "  const d = (gmItem && gmItem.data) || {};"
        "  if (d.geomean === undefined) return '';"
        f"  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px;line-height:1.45\">'"
        "    + '<b>' + (d.label || '') + '</b><br/>'"
        f"    + '{prim_js}: <b>' + Number(d.geomean).toFixed({decimals}) + ' {unit_js}</b> (±' + Number(d.sd || 0).toFixed({decimals}) + ')<br/>'"
        f"    + 'Median:&nbsp; ' + Number(d.median).toFixed({decimals}) + ' {unit_js}<br/>'"
        f"    + 'P5–P95:&nbsp; ' + Number(d.p5).toFixed({decimals}) + ' – ' + Number(d.p95).toFixed({decimals}) + ' {unit_js}<br/>'"
        f"    + 'Min–Max: ' + Number(d.min).toFixed({decimals}) + ' – ' + Number(d.max).toFixed({decimals}) + ' {unit_js}<br/>'"
        f"    + '<span style=\"color:{pal['text_muted']}\">Click row to inspect case</span></div>';"
        "}"
    )

    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 180,
        "grid": {"left": 245 if is_comfy else 225, "right": 118 if is_comfy else 104, "top": 26, "bottom": 36},
        "tooltip": echart_tooltip(
            pal,
            trigger="axis",
            formatter_js=tooltip_js,
            axis_pointer={"type": "shadow"},
        ),
        "graphic": [
            {
                "type": "text",
                "right": 14,
                "top": 5,
                "silent": True,
                "style": {
                    "text": f"│—│ Min–Max   ▬ P5–P95   ┃ Median   ◆ {prim_label}",
                    "fill": pal["text_muted"],
                    "font": f"500 {fs['legend']}px {SANS_FONT}",
                },
            }
        ],
        "xAxis": echart_value_axis(
            pal,
            name=axis_title,
            min_val=0,
            max_val=x_max,
            show_grid=True,
            show_axis_line=True,
            name_location="middle",
            name_gap=22,
        ),
        "yAxis": echart_category_axis(
            pal,
            valid_labels,
            show_tick=False,
        ),
        "series": [
            {
                "name": "Distribution",
                "type": "custom",
                "data": range_data,
                "z": 4,
                ":renderItem": render_range_js,
            },
            {
                "name": prim_label,
                "type": "scatter",
                "symbol": "diamond",
                "symbolSize": 11,
                "data": gm_data,
                "z": 8,
            },
        ],
    }


def build_group_tradeoff_option(
    cases: list[dict[str, Any]],
    labels_by_id: dict[int, str],
    pal: dict[str, Any],
    colors_by_id: dict[int, str],
    *,
    x_metric: str = "fps",
) -> dict[str, Any]:
    """Build an ECharts 2D Trade-off scatter + Pareto frontier + ±SD whisker option.

    ``x_metric`` may be ``'fps'`` (Effective FPS, higher is better) or
    ``'gpu_power_w'`` (GPU Power W, lower is better). Cases missing valid X telemetry
    are omitted rather than plotted at 0.
    """
    maximize_x = x_metric != "gpu_power_w"
    plotted: list[dict[str, Any]] = []
    omitted_count = 0

    for c in cases:
        st = c["stats"]
        if st.get("geomean") is None:
            continue
        ms = c.get("avg_disp_ms") or c.get("avg_present_ms")
        fps_val = round(1000.0 / float(ms), 1) if (ms and float(ms) > 0) else None
        pw_raw = c.get("avg_gpu_power_w")
        pwr_val = round(float(pw_raw), 1) if (pw_raw is not None and float(pw_raw) > 0) else None

        x_val = fps_val if maximize_x else pwr_val
        if x_val is None:
            omitted_count += 1
            continue

        cid = int(c["id"])
        gm = float(st["geomean"])
        sd = float(st.get("stddev") or 0.0)
        p95 = float(st["p95"]) if st.get("p95") is not None else gm
        vis_clr = _contrast_series_color(colors_by_id[cid], pal)

        laft_d = extract_case_laft(c, preset=DEFAULT_LAFT_PRESET)
        plotted.append(
            {
                "case_id": cid,
                "label": labels_by_id[cid],
                "x": x_val,
                "y": round(gm, 2),
                "sd": round(sd, 2),
                "p95": round(p95, 2),
                "fps": fps_val,
                "gpu_power_w": pwr_val,
                "laft_ms": round(float(laft_d["laft_ms"]), 2) if laft_d else None,
                "laft_preset_short": laft_d["preset_short"] if laft_d else LAFT_PRESETS[DEFAULT_LAFT_PRESET]["short"],
                "ft_eff_ms": round(float(laft_d["ft_eff_ms"]), 2) if laft_d else None,
                "ft_eff_fps": round(float(laft_d["ft_eff_fps"]), 1) if laft_d else None,
                "l_eff_ms": round(float(laft_d["l_eff_ms"]), 2) if laft_d else None,
                "color": vis_clr,
            }
        )

    if not plotted:
        return {
            "option": None,
            "plotted_count": 0,
            "omitted_count": omitted_count,
            "frontier_ids": [],
            "dominated_by": {},
        }

    pareto = compute_pareto_frontier(
        [(p["case_id"], p["x"], p["y"]) for p in plotted],
        maximize_x=maximize_x,
    )
    frontier_set = set(pareto.frontier_ids)
    by_id = {p["case_id"]: p for p in plotted}

    # Axis bounds enclosing ±SD whiskers with room for labels
    y_bounds_vals: list[float] = []
    x_vals: list[float] = []
    for p in plotted:
        x_vals.append(p["x"])
        y_bounds_vals.append(max(0.0, p["y"] - p["sd"]))
        y_bounds_vals.append(p["y"] + p["sd"])

    y_min, y_max = compute_y_bounds(y_bounds_vals, pad_lo=0.14, pad_hi=0.18)
    x_lo_raw, x_hi_raw = min(x_vals), max(x_vals)
    min_x_span = 12.0 if maximize_x else 15.0
    x_span = max(min_x_span, x_hi_raw - x_lo_raw)
    x_min = round(max(0.0, x_lo_raw - x_span * 0.12), 1)
    x_max = round(x_hi_raw + x_span * 0.18, 1)

    frontier_line = [[by_id[cid]["x"], by_id[cid]["y"]] for cid in pareto.frontier_ids] if len(pareto.frontier_ids) >= 2 else []

    whisker_data: list[dict[str, Any]] = []
    pareto_pts: list[dict[str, Any]] = []
    dominated_pts: list[dict[str, Any]] = []

    for p in plotted:
        cid = p["case_id"]
        is_opt = cid in frontier_set
        dom_id = pareto.dominated_by.get(cid)
        dom_lbl = by_id[dom_id]["label"] if dom_id in by_id else (f"#{dom_id}" if dom_id is not None else "")

        if p["sd"] > 0:
            whisker_data.append(
                {
                    "value": [
                        p["x"],
                        round(max(0.0, p["y"] - p["sd"]), 2),
                        round(p["y"] + p["sd"], 2),
                        1 if is_opt else 0,
                    ],
                    "itemStyle": {"color": p["color"]},
                }
            )

        pt_payload: dict[str, Any] = {
            "value": [p["x"], p["y"]],
            "caseId": cid,
            "shortLabel": p["label"],
            "geomean": p["y"],
            "sd": p["sd"],
            "p95": p["p95"],
            "fps": p["fps"],
            "gpuPowerW": p["gpu_power_w"],
            "laftMs": p.get("laft_ms"),
            "laftShort": p.get("laft_preset_short"),
            "ftEffMs": p.get("ft_eff_ms"),
            "ftEffFps": p.get("ft_eff_fps"),
            "lEffMs": p.get("l_eff_ms"),
            "isPareto": is_opt,
            "dominatedById": dom_id,
            "dominatedByLabel": dom_lbl,
            "itemStyle": {
                "color": p["color"],
                "opacity": 1.0 if is_opt else 0.45,
                "borderColor": pal["text"] if is_opt else pal["surface"],
                "borderWidth": 1.5 if is_opt else 1.0,
            },
        }
        if is_opt:
            pareto_pts.append(pt_payload)
        else:
            dominated_pts.append(pt_payload)

    render_whisker_js = (
        "function(params, api) {"
        "  const xVal = api.value(0);"
        "  const low  = api.coord([xVal, api.value(1)]);"
        "  const high = api.coord([xVal, api.value(2)]);"
        "  const isOpt = api.value(3) === 1;"
        "  const clr = api.visual('color');"
        "  const lw = isOpt ? 1.7 : 1.2;"
        "  const op = isOpt ? 0.85 : 0.35;"
        "  return { type: 'group', children: ["
        "    { type: 'line', shape: { x1: low[0], y1: low[1], x2: high[0], y2: high[1] }, style: { stroke: clr, lineWidth: lw, opacity: op } },"
        "    { type: 'line', shape: { x1: low[0] - 4, y1: low[1], x2: low[0] + 4, y2: low[1] }, style: { stroke: clr, lineWidth: lw, opacity: op } },"
        "    { type: 'line', shape: { x1: high[0] - 4, y1: high[1], x2: high[0] + 4, y2: high[1] }, style: { stroke: clr, lineWidth: lw, opacity: op } }"
        "  ] };"
        "}"
    )

    fs = _fonts(pal)
    tooltip_js = (
        "function(p) {"
        "  const d = p.data || {};"
        "  if (!d.caseId) return '';"
        "  const fpsTxt = (d.fps !== null && d.fps !== undefined) ? (Number(d.fps).toFixed(1) + ' FPS') : '—';"
        "  const pwrTxt = (d.gpuPowerW !== null && d.gpuPowerW !== undefined) ? (Number(d.gpuPowerW).toFixed(0) + ' W') : '—';"
        "  const laftLine = (d.laftMs !== null && d.laftMs !== undefined)"
        "    ? ('LAFT (' + (d.laftShort || '2:1') + '): <b>' + Number(d.laftMs).toFixed(2) + ' ms</b> · FT_eff ' + Number(d.ftEffMs).toFixed(1) + ' ms (' + Number(d.ftEffFps).toFixed(0) + ' FPS) · L_eff ' + Number(d.lEffMs).toFixed(1) + ' ms<br/>')"
        "    : '';"
        f"  const statusHtml = d.isPareto"
        f"    ? '<span style=\"color:{pal['positive']};font-weight:600\">★ Pareto Optimal</span>'"
        f"    : '<span style=\"color:{pal['warning']}\">Dominated by #' + d.dominatedById + '</span>';"
        f"  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px;line-height:1.45\">'"
        "    + '<b>' + (d.shortLabel || '') + '</b><br/>'"
        "    + 'Geomean: <b>' + Number(d.geomean).toFixed(2) + ' ms</b> (±' + Number(d.sd || 0).toFixed(2) + ')<br/>'"
        "    + 'P95:&nbsp;&nbsp;&nbsp;&nbsp; ' + Number(d.p95).toFixed(2) + ' ms<br/>'"
        "    + 'FPS:&nbsp;&nbsp;&nbsp;&nbsp; ' + fpsTxt + ' · GPU: ' + pwrTxt + '<br/>'"
        "    + laftLine"
        "    + statusHtml + '<br/>'"
        f"    + '<span style=\"color:{pal['text_muted']}\">Click point to inspect case</span></div>';"
        "}"
    )

    ideal_text = "↘ Best: High FPS, Low Latency" if maximize_x else "↙ Best: Low Power, Low Latency"
    ideal_graphic: dict[str, Any] = {
        "type": "text",
        "bottom": 46,
        "silent": True,
        "style": {
            "text": ideal_text,
            "fill": pal["positive"],
            "opacity": 0.85,
            "font": f"600 {fs['annotation']}px {SANS_FONT}",
        },
    }
    if maximize_x:
        ideal_graphic["right"] = 28
    else:
        ideal_graphic["left"] = 74

    series: list[dict[str, Any]] = []
    if frontier_line:
        series.append(
            {
                "name": "Pareto Frontier",
                "type": "line",
                "data": frontier_line,
                "showSymbol": False,
                "silent": True,
                "z": 3,
                "lineStyle": {
                    "type": "dashed",
                    "color": pal["positive"],
                    "width": 1.8,
                    "opacity": 0.85,
                },
            }
        )
    if whisker_data:
        series.append(
            {
                "name": "±1 SD",
                "type": "custom",
                "data": whisker_data,
                "silent": True,
                "z": 4,
                ":renderItem": render_whisker_js,
            }
        )
    series.append(
        {
            "name": "Dominated",
            "type": "scatter",
            "symbolSize": 10,
            "data": dominated_pts,
            "z": 6,
            "emphasis": {"scale": 1.3, "itemStyle": {"opacity": 0.95}},
        }
    )
    series.append(
        {
            "name": "Pareto Optimal",
            "type": "scatter",
            "symbolSize": 13,
            "data": pareto_pts,
            "z": 8,
            "label": {
                "show": True,
                "position": "top",
                "distance": 7,
                ":formatter": "function(p) { return (p.data && p.data.shortLabel) || ''; }",
                "color": pal["text"],
                "fontSize": fs["data_label"],
                "fontWeight": 600,
                "textBorderColor": pal["surface"],
                "textBorderWidth": 3,
            },
            "labelLayout": {"hideOverlap": True},
        }
    )

    x_name = "Effective FPS — higher is better" if maximize_x else "GPU Power (W) — lower is better"
    option: dict[str, Any] = {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 180,
        "grid": {"left": 68, "right": 28, "top": 28, "bottom": 38},
        "tooltip": echart_tooltip(pal, trigger="item", formatter_js=tooltip_js),
        "graphic": [ideal_graphic],
        "xAxis": echart_value_axis(
            pal,
            name=x_name,
            min_val=x_min,
            max_val=x_max,
            show_grid=True,
            show_axis_line=True,
            name_location="middle",
            name_gap=24,
        ),
        "yAxis": echart_value_axis(
            pal,
            name="E2E Latency (ms) — lower is better",
            min_val=y_min,
            max_val=y_max,
            show_grid=True,
            show_axis_line=True,
            name_location="middle",
            name_gap=46,
        ),
        "series": series,
    }
    return {
        "option": option,
        "plotted_count": len(plotted),
        "omitted_count": omitted_count,
        "frontier_ids": pareto.frontier_ids,
        "dominated_by": pareto.dominated_by,
    }


LIVE_OSLTT_VALID_SERIES_ID = "live_osltt_valid"
LIVE_OSLTT_INVALID_SERIES_ID = "live_osltt_invalid"
LIVE_OSLTT_MEDIAN_SERIES_ID = "live_osltt_median"
_LIVE_INVALID_X_SYMBOL = "path://M-4,-2L-2,-4L0,-2L2,-4L4,-2L2,0L4,2L2,4L0,2L-2,4L-4,2L-2,0Z"


def summarize_live_osltt_shots(
    shots: Iterable[dict[str, Any]],
    target_shots: int | None = None,
) -> dict[str, Any]:
    """Summarize buffered live OSLTT shots (valid/invalid counts and running median in ms)."""
    valid_vals: list[float] = []
    invalid_count = 0
    for sh in shots or ():
        if not isinstance(sh, dict):
            continue
        if sh.get("valid"):
            raw_v = sh.get("e2e_ms") if "e2e_ms" in sh else sh.get("latency_ms")
            try:
                val = float(raw_v)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if math.isfinite(val):
                valid_vals.append(val)
        else:
            invalid_count += 1

    valid_count = len(valid_vals)
    med_ms = float(np.median(valid_vals)) if valid_vals else None
    return {
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "total_count": valid_count + invalid_count,
        "target_shots": int(target_shots) if target_shots is not None else None,
        "median_ms": med_ms,
    }


def build_live_osltt_series_patch(
    shots: Iterable[dict[str, Any]],
    target_shots: int | None = None,
    *,
    pal: dict[str, Any] | None = None,
    dark_mode: bool = True,
    x_offset: int = 0,
    existing_y_bounds: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Build a minimal, animation-free ECharts `setOption` patch updating only the 3 live OSLTT series IDs."""
    eff_pal = pal if pal is not None else echart_palette(dark=dark_mode)
    is_dark = str(eff_pal.get("bg", "#1E1E1E")).upper() == "#1E1E1E"
    live_pal = live_osltt_plot_palette(dark_mode=is_dark)
    fs = _fonts(eff_pal)

    shot_list = [sh for sh in (shots or ()) if isinstance(sh, dict)]
    summary = summarize_live_osltt_shots(shot_list, target_shots=target_shots)
    med_ms = summary["median_ms"]

    valid_pts: list[dict[str, Any]] = []
    valid_vals: list[float] = []
    invalid_entries: list[int] = []
    max_shot_idx = 0

    for seq_i, sh in enumerate(shot_list, start=1):
        raw_idx = sh.get("shot_idx")
        try:
            shot_idx = int(raw_idx) if raw_idx is not None else seq_i
        except (TypeError, ValueError):
            shot_idx = seq_i
        if sh.get("valid"):
            raw_v = sh.get("e2e_ms") if "e2e_ms" in sh else sh.get("latency_ms")
            try:
                val = float(raw_v)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                continue
            max_shot_idx = max(max_shot_idx, shot_idx)
            valid_vals.append(val)
            valid_pts.append(
                {
                    "value": [x_offset + shot_idx, round(val, 3)],
                    "shotIdx": shot_idx,
                    "isLive": True,
                    "valid": True,
                }
            )
        else:
            max_shot_idx = max(max_shot_idx, shot_idx)
            invalid_entries.append(shot_idx)

    if med_ms is not None:
        inv_baseline_y = round(med_ms, 3)
    elif existing_y_bounds is not None:
        inv_baseline_y = round(0.5 * (float(existing_y_bounds[0]) + float(existing_y_bounds[1])), 3)
    else:
        inv_baseline_y = 0.0

    invalid_pts: list[dict[str, Any]] = [
        {
            "value": [x_offset + idx, inv_baseline_y],
            "shotIdx": idx,
            "isLive": True,
            "valid": False,
            "invalidReason": "Invalid shot",
        }
        for idx in invalid_entries
    ]

    median_marks: list[dict[str, Any]] = []
    if med_ms is not None:
        median_marks.append(
            {
                "yAxis": round(med_ms, 3),
                "lineStyle": {"type": "dashed", "color": live_pal["median"], "width": 1.6},
                "label": {
                    "position": "insideEndTop",
                    "formatter": f"Live Med: {med_ms:.1f} ms",
                    "color": live_pal["median"],
                    "fontFamily": MONO_FONT,
                    "fontSize": fs["mark_label"],
                    "fontWeight": 600,
                },
            }
        )

    patch: dict[str, Any] = {
        "series": [
            {
                "id": LIVE_OSLTT_VALID_SERIES_ID,
                "name": "Live OSLTT",
                "type": "line",
                "data": valid_pts,
                "connectNulls": True,
                "showSymbol": True,
                "symbol": "circle",
                "symbolSize": 7,
                "lineStyle": {"color": live_pal["valid"], "width": 2.0, "opacity": 0.9},
                "itemStyle": {"color": live_pal["valid"]},
                "animation": False,
                "animationDurationUpdate": 0,
                "legendHoverLink": False,
                "z": 10,
            },
            {
                "id": LIVE_OSLTT_INVALID_SERIES_ID,
                "name": "Live Invalid",
                "type": "scatter",
                "data": invalid_pts,
                "symbol": _LIVE_INVALID_X_SYMBOL,
                "symbolSize": 10,
                "itemStyle": {"color": live_pal["invalid"]},
                "animation": False,
                "animationDurationUpdate": 0,
                "legendHoverLink": False,
                "z": 11,
            },
            {
                "id": LIVE_OSLTT_MEDIAN_SERIES_ID,
                "name": "Live Median",
                "type": "line",
                "data": [],
                "showSymbol": False,
                "silent": True,
                "animation": False,
                "animationDurationUpdate": 0,
                "legendHoverLink": False,
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "animation": False,
                    "data": median_marks,
                },
                "z": 9,
            },
        ]
    }

    if valid_pts or invalid_pts:
        tgt_n = max(1, int(target_shots)) if target_shots is not None else 1
        x_max = float(x_offset + max(tgt_n, max_shot_idx)) + 0.5
        x_patch: dict[str, Any] = {"max": x_max}
        if x_offset == 0:
            x_patch["min"] = 0.5
        patch["xAxis"] = x_patch

        if valid_vals:
            if existing_y_bounds is not None:
                ex_lo, ex_hi = float(existing_y_bounds[0]), float(existing_y_bounds[1])
                if min(valid_vals) < ex_lo or max(valid_vals) > ex_hi:
                    y_lo, y_hi = compute_y_bounds(valid_vals, extra_vals=[ex_lo, ex_hi], pad_lo=0.12, pad_hi=0.16)
                    patch["yAxis"] = {"min": y_lo, "max": y_hi}
            else:
                y_lo, y_hi = compute_y_bounds(valid_vals, pad_lo=0.14, pad_hi=0.18)
                patch["yAxis"] = {"min": y_lo, "max": y_hi}

    return patch


def _build_run_boundary_marks(
    run_ends: Sequence[tuple[str, float]],
    pal: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build vertical run-divider markLines with each run's label on the left of its right-hand boundary.

    With ECharts ``insideEndTop`` on a vertical ``xAxis`` markLine, the rotated label renders
    immediately to the left of the line — so placing ``Run k`` at the end of Run k aligns
    ``Run 1`` to the left of the 1st divider, ``Run 2`` to the left of the 2nd divider, ...,
    and ``Run N`` inside the right edge of the chart (never colliding with the Y-axis).
    """
    if not run_ends:
        return []
    fs = _fonts(pal)
    last_idx = len(run_ends) - 1
    marks: list[dict[str, Any]] = []
    for idx, (run_lbl, x_end) in enumerate(run_ends):
        is_divider = idx < last_idx
        marks.append(
            {
                "xAxis": x_end,
                "lineStyle": (
                    {"type": "dotted", "color": pal["spine"], "width": 1.5}
                    if is_divider
                    else {"color": "transparent", "width": 0}
                ),
                "label": {
                    "position": "insideEndTop",
                    "formatter": str(run_lbl),
                    "color": pal["text_muted"],
                    "fontFamily": SANS_FONT,
                    "fontSize": fs["mark_label"],
                },
            }
        )
    return marks


def build_case_timeline_option(
    runs_with_vals: list[tuple[int, dict[str, Any], list[float], set[int]]],
    agg: dict[str, Any],
    pal: dict[str, Any],
    *,
    pooled_fences: dict[str, Any] | None = None,
    default_is_hw: bool = True,
    initial_x_max: int | None = None,
) -> dict[str, Any]:
    """Build an ECharts multi-run Shots Over Time option with pooled two-tier Tukey fences and live OSLTT slots."""
    total_active = sum(len(vals) for _, _, vals, _ in runs_with_vals)
    step = max(1, total_active // 1800)

    line_pts: list[list[float] | None] = []
    scatter_pts_all: list[dict[str, Any]] = []
    boundary_marks: list[dict[str, Any]] = []
    all_y_vals: list[float] = []
    cursor = 0
    first_is_hw = (
        (runs_with_vals[0][1].get("latency_source") or {}).get("measurement_class") == "HARDWARE_MEASUREMENT"
        if runs_with_vals
        else bool(default_is_hw)
    )
    base_clr = pal["positive"] if first_is_hw else pal["accent"]

    pooled_vals = [v for _, _, vals, _ in runs_with_vals for v in vals]
    iqr_info = (
        pooled_fences
        if pooled_fences is not None
        else detect_total_latency_outliers(
            pooled_vals,
            min_valid_ms=HARD_MIN_LATENCY_MS if first_is_hw else None,
        )
    )

    fs = _fonts(pal)
    run_ends: list[tuple[str, float]] = []
    for run_pos, (orig_idx, r, _vals, _legacy_outs) in enumerate(runs_with_vals):
        rid = int(r["id"])
        run_lbl = f"Run {orig_idx + 1}"
        run_is_hw = (r.get("latency_source") or {}).get("measurement_class") == "HARDWARE_MEASUREMENT"
        pa = r.get("pooled_anomalies") or classify_run_pooled_anomalies(
            r["measurements"],
            iqr_info,
            is_hardware=run_is_hw,
        )
        hard_ids = {int(x) for x in (pa.get("hard_outlier_shot_ids") or [])}
        soft_ids = {int(x) for x in (pa.get("soft_tail_shot_ids") or [])}
        reasons_map = {int(k): str(v) for k, v in (pa.get("outlier_reasons") or {}).items()}
        if run_pos > 0:
            line_pts.append(None)

        run_start_cursor = cursor
        active_all = [m for m in r["measurements"] if not m.get("is_excluded")]
        active_ms = _downsample_preserving_outliers(active_all, step, hard_ids | soft_ids)
        for m in active_ms:
            val = round(float(m["latency_ms"]), 3)
            s_rid = int(m["sample_row_id"] if m.get("sample_row_id") is not None else m["id"])
            is_hard = s_rid in hard_ids
            is_soft = (not is_hard) and (s_rid in soft_ids)
            tier = "hard_outlier" if is_hard else ("soft_tail" if is_soft else "ok")
            pt_clr = pal["danger"] if is_hard else (pal["warning"] if is_soft else base_clr)
            line_pts.append([cursor, val])
            all_y_vals.append(val)
            pt: dict[str, Any] = {
                "value": [cursor, val],
                "runId": rid,
                "runLabel": run_lbl,
                "sampleIndex": int(m["sample_index"]),
                "tier": tier,
                "itemStyle": {"color": pt_clr},
            }
            if is_hard or is_soft:
                pt["symbolSize"] = 9 if is_hard else 7.5
                reason_txt = reasons_map.get(s_rid, "")
                if reason_txt:
                    pt["reason"] = reason_txt
            scatter_pts_all.append(pt)
            cursor += 1
        if cursor > run_start_cursor:
            run_ends.append((run_lbl, float(cursor) - 0.5))

    boundary_marks = _build_run_boundary_marks(run_ends, pal)

    if all_y_vals:
        horiz_marks, mark_areas_all, ref_y_vals = build_sd_reference_overlays(
            pal,
            median=agg.get("median"),
            mean=agg.get("mean"),
            stddev=agg.get("stddev"),
            upper_fence=iqr_info.get("upper_fence"),
            lower_fence=iqr_info.get("lower_fence"),
            include_fences_in_bounds=True,
        )
        y_min, y_max = compute_y_bounds(all_y_vals, extra_vals=ref_y_vals, pad_lo=0.12, pad_hi=0.16)
    else:
        horiz_marks, mark_areas_all = [], []
        y_min, y_max = None, None

    is_dark = str(pal.get("bg", "#1E1E1E")).upper() == "#1E1E1E"
    live_pal = live_osltt_plot_palette(dark_mode=is_dark)
    tl_tooltip_js = (
        "function(p) {"
        "  const d = p.data || {};"
        "  const val = Array.isArray(d.value) ? d.value[1] : p.value;"
        f"  if (d.isLive) {{"
        f"    const sIdx = d.shotIdx != null ? d.shotIdx : '';"
        f"    if (d.valid === false) {{"
        f"      return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px\">'"
        f"        + '<b style=\"color:{live_pal['invalid']}\">LIVE · Shot #' + sIdx + '</b><br/>'"
        f"        + '<span style=\"color:{live_pal['invalid']}\">' + (d.invalidReason || 'Invalid shot') + '</span></div>';"
        f"    }}"
        f"    return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px\">'"
        f"      + '<b style=\"color:{live_pal['valid']}\">LIVE · Shot #' + sIdx + '</b>: ' + Number(val).toFixed(3) + ' ms</div>';"
        f"  }}"
        "  const clr = d.tier === 'hard_outlier' ? '" + pal["danger"] + "' : '" + pal["warning"] + "';"
        "  const tag = d.tier === 'hard_outlier' ? 'HARD ANOMALY · ' : (d.tier === 'soft_tail' ? 'SOFT TAIL · ' : '');"
        "  const reason = d.reason ? ('<br/><span style=\"color:' + clr + '\">' + tag + d.reason + '</span>') : '';"
        f"  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px\">'"
        "    + '<b>' + (d.runLabel || '') + ' · #' + (d.sampleIndex || '') + '</b>: ' + Number(val).toFixed(3) + ' ms'"
        "    + reason"
        "    + '<br/><span style=\"color:" + pal["text_muted"] + "\">Click dot to inspect run</span></div>';"
        "}"
    )

    tl_line_series: dict[str, Any] = {
        "name": "Series",
        "type": "line",
        "data": line_pts,
        "connectNulls": False,
        "showSymbol": False,
        "lineStyle": {"color": base_clr, "width": 1.3, "opacity": 0.55},
        "markLine": {"silent": True, "symbol": "none", "data": [*horiz_marks, *boundary_marks]},
    }
    if mark_areas_all:
        tl_line_series["markArea"] = {"silent": True, "data": mark_areas_all}

    x_min = -0.5 if cursor > 0 else 0.5
    x_max = max(1.0, cursor - 0.5) if cursor > 0 else float(max(1, int(initial_x_max or 30))) + 0.5
    live_init_series = build_live_osltt_series_patch([], pal=pal)["series"]

    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 160,
        "grid": {"left": 58, "right": 24, "top": 24, "bottom": 30},
        "tooltip": echart_tooltip(pal, formatter_js=tl_tooltip_js),
        "xAxis": echart_value_axis(
            pal,
            name="Sequential Sample # (all runs)" if cursor > 0 else "Live Shot #",
            min_val=x_min,
            max_val=x_max,
            show_grid=False,
            show_axis_line=True,
            name_location="middle",
            name_gap=20,
            name_font_size=fs["axis_name"],
        ),
        "yAxis": echart_value_axis(
            pal,
            name="Total E2E (ms)" if first_is_hw else "PC Latency (ms)",
            min_val=y_min,
            max_val=y_max,
            show_grid=True,
        ),
        "series": [
            tl_line_series,
            {
                "name": "Samples",
                "type": "scatter",
                "symbolSize": 5 if total_active <= 300 else 3.5,
                "itemStyle": {"color": base_clr},
                "data": scatter_pts_all,
                "z": 6,
            },
            *live_init_series,
        ],
    }


def build_case_boxplot_option(
    runs_with_vals: list[tuple[int, dict[str, Any], list[float], set[int]]],
    pal: dict[str, Any],
    *,
    pooled_fences: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[int]]:
    """Build an ECharts run-to-run Boxplot + jittered scatter option using pooled two-tier fences for Level 2."""
    categories: list[str] = []
    box_data: list[list[float]] = []
    scatter_data: list[dict[str, Any]] = []
    run_ids_by_idx: list[int] = []

    first_is_hw = (
        bool(runs_with_vals)
        and (runs_with_vals[0][1].get("latency_source") or {}).get("measurement_class") == "HARDWARE_MEASUREMENT"
    )
    pooled_vals = [v for _, _, vals, _ in runs_with_vals for v in vals]
    iqr_info = (
        pooled_fences
        if pooled_fences is not None
        else detect_total_latency_outliers(
            pooled_vals,
            min_valid_ms=HARD_MIN_LATENCY_MS if first_is_hw else None,
        )
    )

    for pos, (orig_idx, r, vals, _legacy_outs) in enumerate(runs_with_vals):
        if not vals:
            continue
        rid = int(r["id"])
        run_ids_by_idx.append(rid)
        categories.append(short_run_label(r, orig_idx))
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            box_data.append([0.0, 0.0, 0.0, 0.0, 0.0])
        else:
            q_vals = np.percentile(arr, [0, 25, 50, 75, 100])
            box_data.append([round(float(v), 2) for v in q_vals])

        is_hw = (r.get("latency_source") or {}).get("measurement_class") == "HARDWARE_MEASUREMENT"
        base_color = pal["positive"] if is_hw else pal["accent"]
        pa = r.get("pooled_anomalies") or classify_run_pooled_anomalies(
            r["measurements"],
            iqr_info,
            is_hardware=is_hw,
        )
        hard_ids = {int(x) for x in (pa.get("hard_outlier_shot_ids") or [])}
        soft_ids = {int(x) for x in (pa.get("soft_tail_shot_ids") or [])}
        only_outliers = len(vals) > 200
        for s_i, m in enumerate(r["measurements"]):
            if m.get("is_excluded"):
                continue
            s_rid = int(m["sample_row_id"] if m.get("sample_row_id") is not None else m["id"])
            is_hard = s_rid in hard_ids
            is_soft = (not is_hard) and (s_rid in soft_ids)
            if only_outliers and not (is_hard or is_soft):
                continue
            jitter = (((pos + 1) * 37 + (s_i + 1) * 53) % 100) / 100.0 - 0.5
            pt_color = pal["danger"] if is_hard else (pal["warning"] if is_soft else base_color)
            scatter_data.append(
                {
                    "value": [round(pos + jitter * 0.22 - 0.25, 3), round(float(m["latency_ms"]), 3)],
                    "runId": rid,
                    "tier": "hard_outlier" if is_hard else ("soft_tail" if is_soft else "ok"),
                    "itemStyle": {"color": pt_color},
                }
            )

    option: dict[str, Any] = {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 180,
        "grid": {"left": 56, "right": 20, "top": 18, "bottom": 28},
        "tooltip": echart_tooltip(pal),
        "xAxis": [
            echart_category_axis(pal, categories),
            {
                "type": "value",
                "min": -0.5,
                "max": max(0.5, len(categories) - 0.5),
                "show": False,
            },
        ],
        "yAxis": echart_value_axis(pal, name="Latency (ms)", scale=True, show_grid=True),
        "series": [
            {
                "name": "Run Distribution",
                "type": "boxplot",
                "boxWidth": [20, 44],
                "data": box_data,
                "itemStyle": {
                    "color": pal.get("box_hw_bg", "rgba(32, 201, 151, 0.22)") if first_is_hw else pal.get("box_sw_bg", "rgba(33, 150, 243, 0.22)"),
                    "borderColor": pal["positive"] if first_is_hw else pal["accent"],
                    "borderWidth": 1.5,
                },
            },
            {
                "name": "Samples",
                "type": "scatter",
                "xAxisIndex": 1,
                "symbolSize": 5,
                "data": scatter_data,
            },
        ],
    }
    return option, run_ids_by_idx


def _run_full_frametime_arrays(
    r: dict[str, Any],
    samples: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(elapsed_s_arr, frametime_ms_arr)` preferring exact full-frame arrays over decimated samples."""
    raw_ft = r.get("frametime_array")
    raw_ts = r.get("frametime_elapsed_s")
    if isinstance(raw_ft, np.ndarray) and raw_ft.size > 0:
        ft = np.asarray(raw_ft, dtype=np.float64)
        if isinstance(raw_ts, np.ndarray) and raw_ts.shape == ft.shape:
            ts = np.asarray(raw_ts, dtype=np.float64)
        else:
            ts = np.cumsum(np.where(np.isfinite(ft) & (ft > 0.0), ft, 0.0), dtype=np.float64) / 1000.0
        keep = np.isfinite(ft) & (ft > 0.0) & np.isfinite(ts)
        if np.any(keep):
            return ts[keep], ft[keep]

    if not samples:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    ft_list: list[float] = []
    ts_list: list[float] = []
    for pt in samples:
        ft_v = pt.get("frametime_ms")
        if ft_v is None:
            fps_v = pt.get("fps")
            ft_v = (1000.0 / float(fps_v)) if (fps_v is not None and float(fps_v) > 0.0) else None
        if ft_v is None or not math.isfinite(float(ft_v)) or float(ft_v) <= 0.0:
            continue
        ft_list.append(float(ft_v))
        ts_v = pt.get("timestamp_s")
        ts_list.append(float(ts_v) if (ts_v is not None and math.isfinite(float(ts_v))) else float("nan"))

    ft_arr = np.asarray(ft_list, dtype=np.float64)
    ts_arr = np.asarray(ts_list, dtype=np.float64)
    if ft_arr.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(ts_arr)):
        ts_arr = np.cumsum(ft_arr, dtype=np.float64) / 1000.0
    return ts_arr, ft_arr


def compute_l2_runs_layout(
    runs_with_fps: list[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    *,
    max_total_points: int = 1800,
) -> tuple[list[dict[str, Any]], int]:
    """Compute deterministic per-run X-axis offsets, decimation indices, and elapsed_s slots for L2 charts.

    Shared between Framerate Over Time, Frametime Over Time, and `build_l2_overlay_series`
    so multi-rate overlays align frame-for-frame with the plotted runs.
    """
    raw_runs: list[tuple[int, dict[str, Any], np.ndarray, np.ndarray]] = []
    total_raw = 0
    for orig_idx, r, samples in runs_with_fps:
        ts_s, ft_ms = _run_full_frametime_arrays(r, samples)
        if ft_ms.size == 0:
            continue
        raw_runs.append((orig_idx, r, ts_s, ft_ms))
        total_raw += int(ft_ms.size)

    step = max(1, total_raw // max(200, int(max_total_points)))
    layout: list[dict[str, Any]] = []
    cursor = 0
    for orig_idx, r, ts_s, ft_ms in raw_runs:
        n = int(ft_ms.size)
        if step > 1 and n > 2:
            idxs = np.arange(0, n, step, dtype=np.int64)
            if idxs[-1] != n - 1:
                idxs = np.append(idxs, n - 1)
        else:
            idxs = np.arange(n, dtype=np.int64)
        cap_ids = [int(c["id"]) for c in (r.get("captures") or ()) if c.get("id") is not None]
        layout.append(
            {
                "orig_idx": orig_idx,
                "run": r,
                "run_id": int(r["id"]),
                "run_label": f"Run {orig_idx + 1}",
                "offset": cursor,
                "indices": idxs,
                "full_elapsed_s": ts_s,
                "full_ft_ms": ft_ms,
                "run_elapsed_s": ts_s[idxs],
                "capture_ids": cap_ids,
            }
        )
        cursor += int(idxs.size)
    return layout, cursor


def _build_overlay_echart_series(
    overlay_traces: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Build ECharts line series definitions for source-agnostic pipeline overlays."""
    if not overlay_traces:
        return []
    out: list[dict[str, Any]] = []
    for ov in overlay_traces:
        pts = ov.get("points") or []
        if not pts:
            continue
        is_hf = bool(ov.get("is_high_frequency", True))
        lstyle = str(ov.get("line_style") or "solid")
        clr = str(ov.get("color") or PIPELINE_OVERLAY_COLORS["pm.gpu_busy"])
        out.append(
            {
                "name": str(ov.get("label") or ov.get("id") or "Overlay"),
                "type": "line",
                "data": pts,
                "connectNulls": False,
                "showSymbol": (not is_hf) and len(pts) <= 90,
                "symbolSize": 4,
                "smooth": 0.15 if not is_hf else False,
                "clip": True,
                "lineStyle": {
                    "color": clr,
                    "width": 1.75 if lstyle == "solid" else 1.45,
                    "type": lstyle,
                    "opacity": 0.92,
                },
                "itemStyle": {"color": clr},
                "z": 8,
            }
        )
    return out


def _overlay_legend(pal: dict[str, Any], series_names: list[str]) -> dict[str, Any]:
    fs = _fonts(pal)
    return {
        "show": True,
        "type": "scroll",
        "top": 4,
        "left": 58,
        "right": 24,
        "itemWidth": 14,
        "itemHeight": 8,
        "itemGap": 12,
        "textStyle": {
            "color": pal["text_muted"],
            "fontFamily": SANS_FONT,
            "fontSize": fs["legend"],
        },
        "data": series_names,
    }


def _axis_tooltip_js(
    fs: dict[str, int],
    pal: dict[str, Any],
    *,
    primary_unit: str,
    x_kind: str = "frame",
    series_meta: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Build a crisp axis-triggered ECharts tooltip showing primary series + all active overlays & strip sensors.

    Deduplicates tied value-axis snap points (preventing duplicate rows like repeated `GPU Busy Ceiling`)
    and samples sparse/multi-rate series (such as 1 Hz Star Citizen or HWiNFO overlays) directly at `xVal`.
    """
    hdr_expr = (
        "Number(xVal || 0).toFixed(2) + 's'"
        if x_kind == "seconds"
        else "'Point #' + Math.round(Number(xVal || 0))"
    )
    end_snap = 0.06 if x_kind == "seconds" else 2.0
    muted = pal["text_muted"]
    meta_json = json.dumps(series_meta or {}, ensure_ascii=False)
    return (
        "function(params) {"
        "  const rawArr = Array.isArray(params) ? params : [params];"
        "  if (!rawArr.length) return '';"
        f"  const sMeta = {meta_json};"
        "  let d0 = null;"
        "  for (const cand of rawArr) {"
        "    if (cand && cand.data && typeof cand.data === 'object' && !Array.isArray(cand.data) && cand.data.runLabel) {"
        "      d0 = cand.data; break;"
        "    }"
        "  }"
        "  const p0 = rawArr[0];"
        "  const xVal = Array.isArray(p0.value) ? p0.value[0] : p0.axisValue;"
        f"  const arr = (typeof window !== 'undefined' && window.__llBuildAxisTooltipItems) ? window.__llBuildAxisTooltipItems(rawArr, Number(xVal), {end_snap}) : rawArr;"
        "  let hdr = (d0 && d0.runLabel) ? (d0.runLabel + ' · ' + Number(d0.timestampS || 0).toFixed(2) + 's (F' + (d0.sampleIndex || '') + ')') : (" + hdr_expr + ");"
        f"  let html = '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px\"><b>' + hdr + '</b>';"
        "  const seen = Object.create(null);"
        "  for (const it of arr) {"
        "    if (!it || it.value == null) continue;"
        "    const sName = String(it.seriesName || '');"
        "    if (!sName || seen[sName]) continue;"
        "    const y = Array.isArray(it.value) ? it.value[1] : it.value;"
        "    if (y == null || !isFinite(Number(y))) continue;"
        "    seen[sName] = true;"
        "    if (it.data && typeof it.data === 'object' && it.data.psoDetail) {"
        "      html += '<br/>' + (it.marker || '') + ' <b>' + it.data.psoDetail + '</b>';"
        "      continue;"
        "    }"
        "    const meta = sMeta[sName];"
        "    if (meta && meta.isFlag) {"
        "      const flagTxt = Number(y) >= 0.5 ? 'Yes' : 'No';"
        "      html += '<br/>' + (it.marker || '') + ' ' + sName + ': <b>' + flagTxt + '</b>';"
        "      continue;"
        "    }"
        "    const unit = meta ? String(meta.unit || '') : ((sName.indexOf('FPS') >= 0 || sName.indexOf('Ceiling') >= 0 || sName === 'Framerate' || sName === 'Raw FPS') ? 'FPS' : '" + primary_unit + "');"
        "    const dec = (unit === 'FPS' || unit === 'MHz' || unit === 'RPM' || unit === 'MB') ? 1 : (unit === '°C' || unit === 'W' || unit === '%' ? 1 : 2);"
        "    const uSuffix = unit ? (' ' + unit) : '';"
        "    html += '<br/>' + (it.marker || '') + ' ' + sName + ': <b>' + Number(y).toFixed(dec) + uSuffix + '</b>';"
        "  }"
        "  if (d0 && d0.runId) { html += '<br/><span style=\"color:" + muted + "\">Click point to inspect run</span>'; }"
        "  return html + '</div>';"
        "}"
    )


def _strip_trace_unit_bucket(tr: dict[str, Any]) -> str:
    raw_u = str(tr.get("unit") or "").strip()
    if bool(tr.get("is_flag")) or raw_u.lower() in ("yes/no", "flag"):
        return "Flag"
    return raw_u or "Value"


def _apply_telemetry_strip_dual_grid(
    opt: dict[str, Any],
    strip_traces: list[dict[str, Any]] | None,
    pal: dict[str, Any],
    *,
    primary_unit: str,
    x_kind: str = "frame",
    boundary_x_positions: list[float] | None = None,
) -> dict[str, Any]:
    """Upgrade a single-grid Workbench timeline option into a linked dual-grid option when strip traces are active.

    When ``strip_traces`` is empty, returns ``opt`` completely untouched (zero v3.2.0 visual change).
    """
    valid_traces = [tr for tr in (strip_traces or ()) if tr.get("points")]
    if not valid_traces:
        return opt

    # Enforce 2-unit cap defensively while assigning left (yAxisIndex=1) and optional right (yAxisIndex=2) axes
    unit_order: list[str] = []
    accepted: list[tuple[dict[str, Any], int, str]] = []
    for tr in valid_traces:
        u_tok = _strip_trace_unit_bucket(tr)
        if u_tok in unit_order:
            u_idx = unit_order.index(u_tok)
        elif len(unit_order) < 2:
            u_idx = len(unit_order)
            unit_order.append(u_tok)
        else:
            continue
        accepted.append((tr, u_idx, u_tok))

    if not accepted:
        return opt

    fs = _fonts(pal)
    has_right = len(unit_order) >= 2
    left_pad = 58
    right_pad = 58 if has_right else 24

    # 1. Dual stacked grid (~62% top main chart, ~26% bottom hardware telemetry strip)
    opt["grid"] = [
        {"left": left_pad, "right": right_pad, "top": 46, "bottom": "37%"},
        {"left": left_pad, "right": right_pad, "top": "67%", "bottom": 42},
    ]

    # 2. Linked dual X-axes sharing exact domain (hide tick labels on top grid to avoid duplication)
    orig_x = dict(opt["xAxis"]) if isinstance(opt.get("xAxis"), dict) else {}
    top_x = dict(orig_x)
    top_x["gridIndex"] = 0
    top_x["name"] = ""
    top_x["axisLabel"] = {"show": False}
    top_x["axisTick"] = {"show": False}

    bottom_x = dict(orig_x)
    bottom_x["gridIndex"] = 1
    bottom_x["nameGap"] = 18
    opt["xAxis"] = [top_x, bottom_x]

    # 3. Main Y-axis on grid 0 + 1 or 2 dynamic strip Y-axes on grid 1
    orig_y = dict(opt["yAxis"]) if isinstance(opt.get("yAxis"), dict) else {}
    orig_y["gridIndex"] = 0
    y_axes: list[dict[str, Any]] = [orig_y]

    for u_idx, u_tok in enumerate(unit_order):
        pos = "left" if u_idx == 0 else "right"
        if u_tok == "Flag":
            flag_axis: dict[str, Any] = {
                **echart_value_axis(
                    pal,
                    name="Flag",
                    min_val=0,
                    max_val=1,
                    show_grid=(u_idx == 0),
                    show_axis_line=True,
                ),
                "gridIndex": 1,
                "position": pos,
                "interval": 1,
                "axisLabel": {
                    "color": pal["text_muted"],
                    "fontFamily": MONO_FONT,
                    "fontSize": max(9, fs["axis_label"] - 1),
                    ":formatter": "function(v) { return Number(v) >= 0.5 ? 'Yes' : 'No'; }",
                },
            }
            y_axes.append(flag_axis)
        else:
            u_vals: list[float] = []
            for tr, tr_u_idx, _ in accepted:
                if tr_u_idx != u_idx:
                    continue
                for pt in tr.get("points") or ():
                    if pt is not None and len(pt) >= 2 and pt[1] is not None:
                        try:
                            fv = float(pt[1])
                            if math.isfinite(fv):
                                u_vals.append(fv)
                        except (TypeError, ValueError):
                            pass
            y_lo, y_hi = compute_y_bounds(u_vals, pad_lo=0.10, pad_hi=0.14) if u_vals else (0.0, 100.0)
            strip_y: dict[str, Any] = {
                **echart_value_axis(
                    pal,
                    name=u_tok,
                    min_val=y_lo,
                    max_val=y_hi,
                    scale=True,
                    show_grid=(u_idx == 0),
                    show_axis_line=True,
                    name_font_size=max(9, fs["axis_name"] - 1),
                ),
                "gridIndex": 1,
                "position": pos,
                "splitNumber": 3,
            }
            y_axes.append(strip_y)

    opt["yAxis"] = y_axes

    # 4. Bind existing primary series explicitly to grid 0
    existing_series = list(opt.get("series") or [])
    legend_names: list[str] = []
    used_names: set[str] = set()
    for s_item in existing_series:
        s_item["xAxisIndex"] = 0
        s_item["yAxisIndex"] = 0
        s_name = str(s_item.get("name") or "")
        if s_name and s_name not in used_names:
            used_names.add(s_name)
            legend_names.append(s_name)

    # 5. Append strip series on grid 1 + collect per-series tooltip metadata
    series_meta: dict[str, dict[str, Any]] = {}
    strip_boundary_marks: list[dict[str, Any]] = []
    for bx in (boundary_x_positions or ()):
        strip_boundary_marks.append(
            {
                "xAxis": bx,
                "lineStyle": {"type": "dotted", "color": pal["spine"], "width": 1.2},
                "label": {"show": False},
            }
        )

    for s_idx, (tr, u_idx, u_tok) in enumerate(accepted):
        base_lbl = str(tr.get("label") or tr.get("id") or "Sensor").strip()
        s_name = base_lbl
        if s_name in used_names:
            grp = str(tr.get("sensor_group") or "").strip()
            s_name = f"{base_lbl} ({grp[:18]})" if grp else f"{base_lbl} #{s_idx + 1}"
        used_names.add(s_name)
        legend_names.append(s_name)

        is_flag = (u_tok == "Flag") or bool(tr.get("is_flag"))
        clr = str(tr.get("color") or HWINFO_STRIP_COLORS[0])
        series_meta[s_name] = {
            "unit": "" if is_flag else str(tr.get("unit") or ""),
            "isFlag": is_flag,
        }
        s_dict: dict[str, Any] = {
            "name": s_name,
            "type": "line",
            "xAxisIndex": 1,
            "yAxisIndex": 1 + u_idx,
            "data": tr["points"],
            "connectNulls": False,
            "showSymbol": False,
            "symbolSize": 4,
            "clip": True,
            "itemStyle": {"color": clr},
            "z": 7,
        }
        if is_flag:
            s_dict["step"] = "end"
            s_dict["lineStyle"] = {"color": clr, "width": 1.5, "opacity": 0.92}
            s_dict["areaStyle"] = {"color": clr, "opacity": 0.22}
        else:
            s_dict["smooth"] = 0.1
            s_dict["lineStyle"] = {"color": clr, "width": 1.75, "opacity": 0.94}
        if s_idx == 0 and strip_boundary_marks:
            s_dict["markLine"] = {"silent": True, "symbol": "none", "data": strip_boundary_marks}
        existing_series.append(s_dict)

    opt["series"] = existing_series
    opt["legend"] = _overlay_legend(pal, legend_names)

    # 6. Shared vertical crosshair across both grids + lockstep zoom/pan
    opt["axisPointer"] = {"link": [{"xAxisIndex": "all"}], "animation": False}
    opt["dataZoom"] = [
        {
            "type": "inside",
            "xAxisIndex": [0, 1],
            "filterMode": "none",
        },
        _echart_slider_datazoom(pal, x_axis_index=[0, 1], height=14, bottom=4, show_detail=False),
    ]

    # 7. Unified axis tooltip displaying native units + Yes/No flags
    opt["tooltip"] = echart_tooltip(
        pal,
        trigger="axis",
        formatter_js=_axis_tooltip_js(
            fs,
            pal,
            primary_unit=primary_unit,
            x_kind=x_kind,
            series_meta=series_meta,
        ),
        axis_pointer={"type": "line", "animation": False, "lineStyle": {"color": pal["spine"], "type": "dashed", "width": 1}},
    )
    return opt


def _minmax_sample_indices(arr: np.ndarray, max_points: int = 2200) -> np.ndarray:
    """Return spike-preserving chronological min/max envelope indices (prevents aliasing on 2x/4x FG)."""
    n = int(arr.size)
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    if n <= max_points:
        return np.arange(n, dtype=np.int64)
    n_buckets = max(1, int(max_points) // 2)
    edges = np.linspace(0, n, n_buckets + 1, dtype=np.int64)
    out: list[int] = []
    for b in range(n_buckets):
        a = int(edges[b])
        c = int(edges[b + 1])
        if c <= a:
            continue
        chunk = arr[a:c]
        i_min = a + int(np.argmin(chunk))
        i_max = a + int(np.argmax(chunk))
        if i_min == i_max:
            out.append(i_min)
        elif i_min < i_max:
            out.append(i_min)
            out.append(i_max)
        else:
            out.append(i_max)
            out.append(i_min)
    return np.asarray(out, dtype=np.int64)


def _extract_present_arrays(
    r: dict[str, Any] | None,
    present_ft: np.ndarray | None = None,
    present_ts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return valid ``(elapsed_s, frametime_ms)`` for the companion Present series if present."""
    raw_ft = present_ft if present_ft is not None else (r.get("present_frametime_array") if isinstance(r, dict) else None)
    raw_ts = present_ts if present_ts is not None else (r.get("present_frametime_elapsed_s") if isinstance(r, dict) else None)
    if not isinstance(raw_ft, np.ndarray) or raw_ft.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    ft = np.asarray(raw_ft, dtype=np.float64)
    if isinstance(raw_ts, np.ndarray) and raw_ts.shape == ft.shape:
        ts = np.asarray(raw_ts, dtype=np.float64)
    else:
        ts = np.cumsum(np.where(np.isfinite(ft) & (ft > 0.0), ft, 0.0), dtype=np.float64) / 1000.0
    keep = np.isfinite(ft) & (ft > 0.0) & np.isfinite(ts)
    if not np.any(keep):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return ts[keep], ft[keep]


def _metric_mark_label(
    pal: dict[str, Any],
    text: str,
    color: str,
    *,
    position: str = "insideEndTop",
) -> dict[str, Any]:
    """High-contrast bordered pill label for reference markLines so metrics remain
    distinct and readable over dense frametime/framerate traces."""
    fs = _fonts(pal)
    return {
        "formatter": text,
        "position": position,
        "color": color,
        "fontFamily": MONO_FONT,
        "fontSize": fs["mark_label"],
        "fontWeight": 600,
        "backgroundColor": pal.get("mark_label_bg", "rgba(18, 18, 22, 0.92)"),
        "borderColor": color,
        "borderWidth": 1,
        "borderRadius": 4,
        "padding": [2, 6],
        "distance": 6,
    }


def _metric_mark_line_style(
    pal: dict[str, Any],
    color: str,
    *,
    line_type: str = "dashed",
    width: float = 1.8,
) -> dict[str, Any]:
    """Crisp reference markLine stroke (no Canvas shadowBlur so CPU software rendering stays fast)."""
    _ = pal
    return {
        "type": line_type,
        "color": color,
        "width": width,
    }


def _has_distinct_present_for_run(
    r: dict[str, Any] | None,
    disp_ft: np.ndarray,
    pres_ft: np.ndarray,
) -> bool:
    """Return True when both Display and Present arrays exist on a run (avoiding duplicate fallback traces)."""
    if pres_ft.size == 0 or disp_ft.size == 0:
        return False
    if isinstance(r, dict):
        # If the run explicitly came from a present-only capture, display_frametime_array is None
        if r.get("display_frametime_array") is None and r.get("present_frametime_array") is not None:
            return False
    return True


def build_case_framerate_timeline_option(
    runs_with_fps: list[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    agg_fps: dict[str, Any],
    pal: dict[str, Any],
    *,
    source_label: str = "Display",
    present_agg_fps: dict[str, Any] | None = None,
    fps_window_ms: float = 1000.0,
    show_raw_trace: bool = False,
    overlay_traces: list[dict[str, Any]] | None = None,
    strip_traces: list[dict[str, Any]] | None = None,
    y_scale: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an ECharts multi-run Framerate Over Time option for Workbench Level 2.

    Integrates both Present (blue) and Display (green) smoothed FPS traces on a single chart
    whenever both series are recorded, defaulting to centered harmonic smoothing (1000 ms).
    """
    layout, cursor = compute_l2_runs_layout(runs_with_fps, max_total_points=1800)
    win_ms = float(fps_window_ms or 0.0)
    use_smooth = win_ms > 0.0

    has_dual = any(
        _has_distinct_present_for_run(seg["run"], seg["full_ft_ms"], _extract_present_arrays(seg["run"])[1])
        for seg in layout
    )

    smooth_pts: list[dict[str, Any] | None] = []
    raw_pts: list[list[float] | None] = []
    pres_smooth_pts: list[dict[str, Any] | None] = []
    pres_raw_pts: list[list[float] | None] = []
    boundary_marks = _build_run_boundary_marks(
        [(str(seg["run_label"]), float(int(seg["offset"]) + int(seg["indices"].size)) - 0.5) for seg in layout],
        pal,
    )
    primary_y_vals: list[float] = []
    raw_fps_segments: list[np.ndarray] = []
    disp_clr = pal.get("display_trace", "#FFFFFF") if has_dual else pal["positive"]
    pres_clr = pal["accent"]
    pres_lbl_clr = pal.get("info_text", pres_clr)
    fs = _fonts(pal)

    for run_pos, seg in enumerate(layout):
        rid = int(seg["run_id"])
        run_lbl = str(seg["run_label"])
        offset = int(seg["offset"])
        idxs = seg["indices"]
        seg_len = int(idxs.size)
        ts_s = seg["full_elapsed_s"]
        ft_ms = seg["full_ft_ms"]

        if run_pos > 0:
            smooth_pts.append(None)
            raw_pts.append(None)
            if has_dual:
                pres_smooth_pts.append(None)
                pres_raw_pts.append(None)

        raw_fps_full = np.clip(1000.0 / np.maximum(ft_ms, 0.05), 0.1, 2000.0)
        raw_fps_segments.append(raw_fps_full)
        sm_fps_full = compute_smoothed_fps(ts_s * 1000.0, ft_ms, window_ms=win_ms) if use_smooth else raw_fps_full

        for local_pos, raw_i in enumerate(idxs.tolist()):
            gx = offset + local_pos
            y_sm = float(sm_fps_full[raw_i]) if math.isfinite(float(sm_fps_full[raw_i])) else float(raw_fps_full[raw_i])
            y_raw = float(raw_fps_full[raw_i])
            y_sm_r = round(y_sm, 2)
            primary_y_vals.append(y_sm_r)
            smooth_pts.append(
                {
                    "value": [gx, y_sm_r],
                    "runId": rid,
                    "runLabel": run_lbl,
                    "sampleIndex": int(raw_i + 1),
                    "timestampS": round(float(ts_s[raw_i]), 2),
                    "ftMs": round(float(ft_ms[raw_i]), 2),
                }
            )
            if show_raw_trace and use_smooth:
                raw_pts.append([gx, round(y_raw, 2)])

        if has_dual:
            p_ts, p_ft = _extract_present_arrays(seg["run"])
            if _has_distinct_present_for_run(seg["run"], ft_ms, p_ft):
                p_raw_fps = np.clip(1000.0 / np.maximum(p_ft, 0.05), 0.1, 2000.0)
                raw_fps_segments.append(p_raw_fps)
                p_sm_fps = compute_smoothed_fps(p_ts * 1000.0, p_ft, window_ms=win_ms) if use_smooth else p_raw_fps
                p_dur = float(p_ts[-1]) if p_ts.size > 0 else 0.0
                p_n = int(p_ft.size)
                p_step = max(1, p_n // max(20, seg_len))
                p_idxs = np.arange(0, p_n, p_step, dtype=np.int64)
                if p_n > 1 and p_idxs[-1] != p_n - 1:
                    p_idxs = np.append(p_idxs, p_n - 1)
                span_x = float(max(0, seg_len - 1))
                for pi in p_idxs.tolist():
                    frac = (float(p_ts[pi]) / p_dur) if p_dur > 1e-6 else (float(pi) / float(max(1, p_n - 1)))
                    gx_p = round(offset + frac * span_x, 3)
                    yp = float(p_sm_fps[pi]) if math.isfinite(float(p_sm_fps[pi])) else float(p_raw_fps[pi])
                    yp_r = round(yp, 2)
                    primary_y_vals.append(yp_r)
                    pres_smooth_pts.append(
                        {
                            "value": [gx_p, yp_r],
                            "runId": rid,
                            "runLabel": run_lbl,
                            "sampleIndex": int(pi + 1),
                            "timestampS": round(float(p_ts[pi]), 2),
                            "ftMs": round(float(p_ft[pi]), 2),
                        }
                    )
                    if show_raw_trace and use_smooth:
                        pres_raw_pts.append([gx_p, round(float(p_raw_fps[pi]), 2)])

    horiz_marks: list[dict[str, Any]] = []
    mark_areas: list[list[dict[str, Any]]] = []
    ref_y_vals: list[float] = []
    avg_fps_ref = agg_fps.get("avg_fps") or agg_fps.get("median")
    mean = agg_fps.get("mean")
    sd = agg_fps.get("stddev")
    if avg_fps_ref is not None:
        ref_y_vals.append(float(avg_fps_ref))
        avg_lbl = f"Display Avg {float(avg_fps_ref):.1f} FPS" if has_dual else f"Avg {float(avg_fps_ref):.1f} FPS"
        horiz_marks.append(
            {
                "yAxis": round(float(avg_fps_ref), 2),
                "lineStyle": _metric_mark_line_style(pal, disp_clr, line_type="dashed", width=1.8),
                "label": _metric_mark_label(pal, avg_lbl, disp_clr, position="insideEndTop"),
            }
        )
    if has_dual and isinstance(present_agg_fps, dict):
        p_avg_ref = present_agg_fps.get("avg_fps") or present_agg_fps.get("median")
        if p_avg_ref is not None and (avg_fps_ref is None or abs(float(p_avg_ref) - float(avg_fps_ref)) >= 1.5):
            ref_y_vals.append(float(p_avg_ref))
            horiz_marks.append(
                {
                    "yAxis": round(float(p_avg_ref), 2),
                    "lineStyle": _metric_mark_line_style(pal, pres_lbl_clr, line_type="dashed", width=1.6),
                    "label": _metric_mark_label(
                        pal, f"Present Avg {float(p_avg_ref):.1f} FPS", pres_lbl_clr, position="insideStartTop"
                    ),
                }
            )
    if mean is not None and sd is not None and float(sd) > 0.0 and not use_smooth and not has_dual:
        lo_sd = max(0.0, float(mean) - float(sd))
        hi_sd = float(mean) + float(sd)
        ref_y_vals.extend([lo_sd, hi_sd])
        mark_areas.append(
            [
                {"yAxis": round(lo_sd, 2), "itemStyle": {"color": pal.get("box_hw_bg", "rgba(32, 201, 151, 0.12)")}},
                {"yAxis": round(hi_sd, 2)},
            ]
        )

    ov_series = _build_overlay_echart_series(overlay_traces)
    raw_fps_all = np.concatenate(raw_fps_segments) if raw_fps_segments else None
    y_min, y_max = resolve_primary_y_axis_bounds(
        primary_y_vals,
        kind="framerate",
        y_scale=y_scale,
        raw_primary_vals=raw_fps_all,
        overlay_traces=overlay_traces,
        ref_vals=ref_y_vals,
    )
    visible_horiz_marks = _filter_y_marklines(horiz_marks, y_min, y_max)
    visible_mark_areas = _clamp_y_markareas(mark_areas, y_min, y_max)

    if has_dual:
        primary_name = f"Display FPS ({int(win_ms)} ms)" if use_smooth else "Display FPS"
        present_name = f"Present FPS ({int(win_ms)} ms)" if use_smooth else "Present FPS"
        raw_disp_name = "Raw Display FPS"
        raw_pres_name = "Raw Present FPS"
    else:
        primary_name = f"Smoothed FPS ({int(win_ms)} ms)" if use_smooth else "Raw FPS"
        present_name = ""
        raw_disp_name = "Raw FPS"
        raw_pres_name = ""

    primary_series: dict[str, Any] = {
        "name": primary_name,
        "type": "line",
        "data": smooth_pts,
        "connectNulls": False,
        "showSymbol": False,
        "clip": True,
        "symbolSize": 5,
        "emphasis": {"disabled": True},
        "lineStyle": {"color": disp_clr, "width": 2.0 if use_smooth else 1.4, "opacity": 0.96 if use_smooth else 0.78},
        "itemStyle": {"color": disp_clr},
        "markLine": {"silent": True, "symbol": "none", "z": 20, "data": [*visible_horiz_marks, *boundary_marks]},
        "z": 6,
    }
    if visible_mark_areas:
        primary_series["markArea"] = {"silent": True, "data": visible_mark_areas}

    series_list: list[dict[str, Any]] = []
    legend_names: list[str] = []
    if has_dual and pres_smooth_pts:
        if show_raw_trace and use_smooth and pres_raw_pts:
            series_list.append(
                {
                    "name": raw_pres_name,
                    "type": "line",
                    "data": pres_raw_pts,
                    "connectNulls": False,
                    "showSymbol": False,
                    "symbol": "none",
                    "clip": True,
                    "silent": True,
                    "emphasis": {"disabled": True},
                    "lineStyle": {"color": pres_clr, "width": 1.0, "opacity": 0.20},
                    "itemStyle": {"color": pres_clr},
                    "z": 2,
                }
            )
        series_list.append(
            {
                "name": present_name,
                "type": "line",
                "data": pres_smooth_pts,
                "connectNulls": False,
                "showSymbol": False,
                "symbol": "none",
                "clip": True,
                "silent": True,
                "emphasis": {"disabled": True},
                "lineStyle": {"color": pres_clr, "width": 1.7 if use_smooth else 1.25, "opacity": 0.86 if use_smooth else 0.72},
                "itemStyle": {"color": pres_clr},
                "z": 5,
            }
        )
        legend_names.append(present_name)
    if show_raw_trace and use_smooth and raw_pts:
        series_list.append(
            {
                "name": raw_disp_name,
                "type": "line",
                "data": raw_pts,
                "connectNulls": False,
                "showSymbol": False,
                "symbol": "none",
                "clip": True,
                "silent": True,
                "emphasis": {"disabled": True},
                "lineStyle": {"color": disp_clr, "width": 1.0, "opacity": 0.22},
                "itemStyle": {"color": disp_clr},
                "z": 2,
            }
        )
        legend_names.append(raw_disp_name)
    if has_dual and show_raw_trace and use_smooth and pres_raw_pts:
        legend_names.append(raw_pres_name)

    series_list.append(primary_series)
    legend_names.insert(0, primary_name)
    for ov_s in ov_series:
        series_list.append(ov_s)
        legend_names.append(str(ov_s["name"]))

    has_legend = len(legend_names) > 1
    y_title = "Framerate (FPS)" if has_dual else f"{source_label} Framerate (FPS)"
    opt: dict[str, Any] = {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 160,
        "animationDurationUpdate": 0,
        "grid": {"left": 58, "right": 24, "top": 56 if has_legend else 32, "bottom": 30},
        "tooltip": echart_tooltip(
            pal,
            trigger="axis",
            formatter_js=_axis_tooltip_js(fs, pal, primary_unit="FPS", x_kind="frame"),
            axis_pointer={"type": "line", "animation": False, "lineStyle": {"color": pal["spine"], "type": "dashed", "width": 1}},
        ),
        "xAxis": {
            **echart_value_axis(
                pal,
                name="Sequential Frame # (all runs)",
                min_val=-0.5,
                max_val=max(1.0, cursor - 0.5),
                show_grid=False,
                show_axis_line=True,
                name_location="middle",
                name_gap=20,
                name_font_size=fs["axis_name"],
            ),
            "axisPointer": _fast_hover_axis_pointer(),
        },
        "yAxis": echart_value_axis(
            pal,
            name=y_title,
            min_val=y_min,
            max_val=y_max,
            show_grid=True,
        ),
        "series": series_list,
    }
    if has_legend:
        opt["legend"] = _overlay_legend(pal, legend_names)
    if strip_traces:
        bx_list = [float(seg["offset"]) - 0.5 for seg_i, seg in enumerate(layout) if seg_i > 0]
        return _apply_telemetry_strip_dual_grid(
            opt,
            strip_traces,
            pal,
            primary_unit="FPS",
            x_kind="frame",
            boundary_x_positions=bx_list,
        )
    return opt


def build_case_framerate_boxplot_option(
    runs_with_fps: list[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    pal: dict[str, Any],
    *,
    source_label: str = "Display",
) -> tuple[dict[str, Any], list[int]]:
    """Build an ECharts run-to-run Framerate Boxplot option for Workbench Level 2 (grouped Present + Display when both exist)."""
    categories: list[str] = []
    disp_box_data: list[list[float]] = []
    pres_box_data: list[list[float]] = []
    scatter_data: list[dict[str, Any]] = []
    run_ids_by_idx: list[int] = []
    disp_color = pal.get("display_trace", "#FFFFFF")
    pres_color = pal["accent"]

    has_dual = any(
        isinstance(r.get("display_frametime_array"), np.ndarray)
        and r["display_frametime_array"].size > 0
        and isinstance(r.get("present_frametime_array"), np.ndarray)
        and r["present_frametime_array"].size > 0
        for _, r, _ in runs_with_fps
    )
    if not has_dual:
        disp_color = pal["positive"]

    for pos, (orig_idx, r, samples) in enumerate(runs_with_fps):
        vals = [float(p["fps"]) for p in samples if p.get("fps") is not None]
        if not vals:
            avg_fb = (r.get("framerate_stats") or {}).get("avg_fps")
            if avg_fb is not None:
                vals = [float(avg_fb)]
        if not vals:
            continue
        rid = int(r["id"])
        run_ids_by_idx.append(rid)
        categories.append(short_run_label(r, orig_idx))
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        q_vals = np.percentile(arr, [0, 25, 50, 75, 100])
        disp_box_data.append([round(float(v), 2) for v in q_vals])

        if has_dual:
            p_arr = r.get("present_frametime_array")
            if isinstance(p_arr, np.ndarray) and p_arr.size > 0:
                p_fps = np.clip(1000.0 / np.maximum(p_arr, 0.05), 0.1, 2000.0)
                pq = np.percentile(p_fps, [0, 25, 50, 75, 100])
                pres_box_data.append([round(float(v), 2) for v in pq])
            else:
                pres_box_data.append([round(float(v), 2) for v in q_vals])
        else:
            step = max(1, len(vals) // 160)
            for s_i, v in enumerate(vals):
                if step > 1 and (s_i % step != 0):
                    continue
                jitter = (((pos + 1) * 37 + (s_i + 1) * 53) % 100) / 100.0 - 0.5
                scatter_data.append(
                    {
                        "value": [round(pos + jitter * 0.22 - 0.25, 3), round(float(v), 2)],
                        "runId": rid,
                        "itemStyle": {"color": disp_color},
                    }
                )

    if has_dual:
        series_list: list[dict[str, Any]] = [
            {
                "name": "Present FPS",
                "type": "boxplot",
                "boxWidth": [14, 30],
                "data": pres_box_data,
                "itemStyle": {
                    "color": pal.get("box_sw_bg", "rgba(33, 150, 243, 0.22)"),
                    "borderColor": pres_color,
                    "borderWidth": 1.5,
                },
            },
            {
                "name": "Display FPS",
                "type": "boxplot",
                "boxWidth": [14, 30],
                "data": disp_box_data,
                "itemStyle": {
                    "color": pal.get("display_box_bg", "rgba(255, 255, 255, 0.20)"),
                    "borderColor": disp_color,
                    "borderWidth": 1.5,
                },
            },
        ]
        option: dict[str, Any] = {
            "backgroundColor": pal["surface"],
            "textStyle": {"fontFamily": SANS_FONT},
            "animationDuration": 180,
            "grid": {"left": 56, "right": 20, "top": 42, "bottom": 28},
            "legend": _overlay_legend(pal, ["Present FPS", "Display FPS"]),
            "tooltip": echart_tooltip(pal),
            "xAxis": echart_category_axis(pal, categories),
            "yAxis": echart_value_axis(pal, name="Framerate (FPS)", scale=True, show_grid=True),
            "series": series_list,
        }
        return option, run_ids_by_idx

    option = {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 180,
        "grid": {"left": 56, "right": 20, "top": 18, "bottom": 28},
        "tooltip": echart_tooltip(pal),
        "xAxis": [
            echart_category_axis(pal, categories),
            {
                "type": "value",
                "min": -0.5,
                "max": max(0.5, len(categories) - 0.5),
                "show": False,
            },
        ],
        "yAxis": echart_value_axis(pal, name=f"{source_label} Framerate (FPS)", scale=True, show_grid=True),
        "series": [
            {
                "name": "Run Framerate Distribution",
                "type": "boxplot",
                "boxWidth": [20, 44],
                "data": disp_box_data,
                "itemStyle": {
                    "color": pal.get("box_hw_bg", "rgba(32, 201, 151, 0.22)"),
                    "borderColor": disp_color,
                    "borderWidth": 1.5,
                },
            },
            {
                "name": "Samples",
                "type": "scatter",
                "xAxisIndex": 1,
                "symbolSize": 5,
                "data": scatter_data,
            },
        ],
    }
    return option, run_ids_by_idx


def build_case_frametime_timeline_option(
    runs_with_fps: list[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    agg_fps: dict[str, Any],
    pal: dict[str, Any],
    *,
    source_label: str = "Display",
    present_agg_fps: dict[str, Any] | None = None,
    overlay_traces: list[dict[str, Any]] | None = None,
    strip_traces: list[dict[str, Any]] | None = None,
    y_scale: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an ECharts multi-run raw Frametime (ms) Over Time option for Workbench Level 2.

    Integrates Present Frametime (blue, spike-preserving envelope) and Display Frametime (green, on top)
    in a single CapFrameX-style chart whenever both series are present.
    """
    layout, cursor = compute_l2_runs_layout(runs_with_fps, max_total_points=1800)
    has_dual = any(
        _has_distinct_present_for_run(seg["run"], seg["full_ft_ms"], _extract_present_arrays(seg["run"])[1])
        for seg in layout
    )

    disp_pts: list[dict[str, Any] | None] = []
    pres_pts: list[dict[str, Any] | None] = []
    boundary_marks = _build_run_boundary_marks(
        [(str(seg["run_label"]), float(int(seg["offset"]) + int(seg["indices"].size)) - 0.5) for seg in layout],
        pal,
    )
    all_y_vals: list[float] = []
    raw_ft_segments: list[np.ndarray] = []
    pres_clr = pal["accent"]
    pres_lbl_clr = pal.get("info_text", pres_clr)
    disp_clr = pal.get("display_trace", "#FFFFFF") if has_dual else pal["accent"]
    fs = _fonts(pal)
    n_runs = max(1, len(layout))
    pres_budget_per_run = max(120, 2400 // n_runs)

    for run_pos, seg in enumerate(layout):
        rid = int(seg["run_id"])
        run_lbl = str(seg["run_label"])
        offset = int(seg["offset"])
        idxs = seg["indices"]
        seg_len = int(idxs.size)
        ts_s = seg["full_elapsed_s"]
        ft_ms = seg["full_ft_ms"]
        raw_ft_segments.append(ft_ms)

        if run_pos > 0:
            disp_pts.append(None)
            if has_dual:
                pres_pts.append(None)

        for local_pos, raw_i in enumerate(idxs.tolist()):
            gx = offset + local_pos
            ft_v = round(float(ft_ms[raw_i]), 3)
            all_y_vals.append(ft_v)
            disp_pts.append(
                {
                    "value": [gx, ft_v],
                    "runId": rid,
                    "runLabel": run_lbl,
                    "sampleIndex": int(raw_i + 1),
                    "timestampS": round(float(ts_s[raw_i]), 2),
                }
            )

        if has_dual:
            p_ts, p_ft = _extract_present_arrays(seg["run"])
            if _has_distinct_present_for_run(seg["run"], ft_ms, p_ft):
                raw_ft_segments.append(p_ft)
                p_idxs = _minmax_sample_indices(p_ft, max_points=pres_budget_per_run)
                p_dur = float(p_ts[-1]) if p_ts.size > 0 else 0.0
                p_n = int(p_ft.size)
                span_x = float(max(0, seg_len - 1))
                for pi in p_idxs.tolist():
                    frac = (float(p_ts[pi]) / p_dur) if p_dur > 1e-6 else (float(pi) / float(max(1, p_n - 1)))
                    gx_p = round(offset + frac * span_x, 3)
                    pft_v = round(float(p_ft[pi]), 3)
                    all_y_vals.append(pft_v)
                    pres_pts.append(
                        {
                            "value": [gx_p, pft_v],
                            "runId": rid,
                            "runLabel": run_lbl,
                            "sampleIndex": int(pi + 1),
                            "timestampS": round(float(p_ts[pi]), 2),
                        }
                    )

    horiz_marks: list[dict[str, Any]] = []
    ref_y_vals: list[float] = []
    avg_ft = agg_fps.get("avg_ft_ms")
    p99_ft = agg_fps.get("p99_ft_ms")
    if avg_ft is not None:
        ref_y_vals.append(float(avg_ft))
        mean_lbl = f"Display Mean {float(avg_ft):.2f} ms" if has_dual else f"Mean {float(avg_ft):.2f} ms"
        horiz_marks.append(
            {
                "yAxis": round(float(avg_ft), 3),
                "lineStyle": _metric_mark_line_style(pal, disp_clr, line_type="dashed", width=1.8),
                "label": _metric_mark_label(pal, mean_lbl, disp_clr, position="insideEndBottom"),
            }
        )
    if has_dual and isinstance(present_agg_fps, dict):
        p_avg_ft = present_agg_fps.get("avg_ft_ms")
        if p_avg_ft is not None and (avg_ft is None or abs(float(p_avg_ft) - float(avg_ft)) >= 0.15):
            ref_y_vals.append(float(p_avg_ft))
            horiz_marks.append(
                {
                    "yAxis": round(float(p_avg_ft), 3),
                    "lineStyle": _metric_mark_line_style(pal, pres_lbl_clr, line_type="dashed", width=1.6),
                    "label": _metric_mark_label(
                        pal, f"Present Mean {float(p_avg_ft):.2f} ms", pres_lbl_clr, position="insideStartTop"
                    ),
                }
            )
    if p99_ft is not None:
        ref_y_vals.append(float(p99_ft))
        horiz_marks.append(
            {
                "yAxis": round(float(p99_ft), 3),
                "lineStyle": _metric_mark_line_style(pal, pal["warning"], line_type="dotted", width=1.8),
                "label": _metric_mark_label(pal, f"P99 {float(p99_ft):.2f} ms", pal["warning"], position="insideEndTop"),
            }
        )

    ov_series = _build_overlay_echart_series(overlay_traces)
    raw_ft_all = np.concatenate(raw_ft_segments) if raw_ft_segments else None
    y_min, y_max = resolve_primary_y_axis_bounds(
        all_y_vals,
        kind="frametime",
        y_scale=y_scale,
        raw_primary_vals=raw_ft_all,
        overlay_traces=overlay_traces,
        ref_vals=ref_y_vals,
    )
    visible_horiz_marks = _filter_y_marklines(horiz_marks, y_min, y_max)

    series_list: list[dict[str, Any]] = []
    legend_names: list[str] = []
    if has_dual and pres_pts:
        series_list.append(
            {
                "name": "Present Frametime",
                "type": "line",
                "data": pres_pts,
                "connectNulls": False,
                "showSymbol": False,
                "symbol": "none",
                "clip": True,
                "silent": True,
                "emphasis": {"disabled": True},
                "lineStyle": {"color": pres_clr, "width": 1.1, "opacity": 0.68},
                "itemStyle": {"color": pres_clr},
                "z": 4,
            }
        )
        legend_names.append("Present Frametime")

    disp_name = "Display Frametime" if has_dual else "Frametime"
    series_list.append(
        {
            "name": disp_name,
            "type": "line",
            "data": disp_pts,
            "connectNulls": False,
            "showSymbol": False,
            "clip": True,
            "symbolSize": 5,
            "emphasis": {"disabled": True},
            "lineStyle": {"color": disp_clr, "width": 1.75 if has_dual else 1.35, "opacity": 0.98 if has_dual else (0.78 if ov_series else 0.85)},
            "itemStyle": {"color": disp_clr},
            "markLine": {"silent": True, "symbol": "none", "z": 20, "data": [*visible_horiz_marks, *boundary_marks]},
            "z": 6,
        }
    )
    legend_names.append(disp_name)
    for ov_s in ov_series:
        series_list.append(ov_s)
        legend_names.append(str(ov_s["name"]))

    has_legend = len(legend_names) > 1
    y_title = "Frametime (ms)" if has_dual else f"{source_label} Frametime (ms)"
    opt: dict[str, Any] = {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 160,
        "animationDurationUpdate": 0,
        "grid": {"left": 58, "right": 24, "top": 56 if has_legend else 32, "bottom": 30},
        "tooltip": echart_tooltip(
            pal,
            trigger="axis",
            formatter_js=_axis_tooltip_js(fs, pal, primary_unit="ms", x_kind="frame"),
            axis_pointer={"type": "line", "animation": False, "lineStyle": {"color": pal["spine"], "type": "dashed", "width": 1}},
        ),
        "xAxis": {
            **echart_value_axis(
                pal,
                name="Sequential Frame # (all runs)",
                min_val=-0.5,
                max_val=max(1.0, cursor - 0.5),
                show_grid=False,
                show_axis_line=True,
                name_location="middle",
                name_gap=20,
                name_font_size=fs["axis_name"],
            ),
            "axisPointer": _fast_hover_axis_pointer(),
        },
        "yAxis": echart_value_axis(
            pal,
            name=y_title,
            min_val=y_min,
            max_val=y_max,
            show_grid=True,
        ),
        "series": series_list,
    }
    if has_legend:
        opt["legend"] = _overlay_legend(pal, legend_names)
    if strip_traces:
        bx_list = [float(seg["offset"]) - 0.5 for seg_i, seg in enumerate(layout) if seg_i > 0]
        return _apply_telemetry_strip_dual_grid(
            opt,
            strip_traces,
            pal,
            primary_unit="ms",
            x_kind="frame",
            boundary_x_positions=bx_list,
        )
    return opt


def build_case_frametime_boxplot_option(
    runs_with_fps: list[tuple[int, dict[str, Any], list[dict[str, Any]]]],
    pal: dict[str, Any],
    *,
    source_label: str = "Display",
) -> tuple[dict[str, Any], list[int]]:
    """Build an ECharts run-to-run Frametime (ms) Boxplot option for Workbench Level 2 (grouped Present + Display when both exist)."""
    categories: list[str] = []
    disp_box_data: list[list[float]] = []
    pres_box_data: list[list[float]] = []
    scatter_data: list[dict[str, Any]] = []
    run_ids_by_idx: list[int] = []
    pres_color = pal["accent"]
    disp_color = pal.get("display_trace", "#FFFFFF")

    has_dual = any(
        isinstance(r.get("display_frametime_array"), np.ndarray)
        and r["display_frametime_array"].size > 0
        and isinstance(r.get("present_frametime_array"), np.ndarray)
        and r["present_frametime_array"].size > 0
        for _, r, _ in runs_with_fps
    )

    for pos, (orig_idx, r, samples) in enumerate(runs_with_fps):
        vals = [
            float(p.get("frametime_ms") or (1000.0 / max(float(p["fps"]), 0.1)))
            for p in samples
            if p.get("frametime_ms") is not None or p.get("fps") is not None
        ]
        if not vals:
            avg_ft_fb = (r.get("framerate_stats") or {}).get("avg_ft_ms")
            if avg_ft_fb is not None:
                vals = [float(avg_ft_fb)]
        if not vals:
            continue
        rid = int(r["id"])
        run_ids_by_idx.append(rid)
        categories.append(short_run_label(r, orig_idx))
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr) & (arr > 0.0)]
        q_vals = np.percentile(arr, [0, 25, 50, 75, 100])
        disp_box_data.append([round(float(v), 3) for v in q_vals])

        if has_dual:
            p_arr = r.get("present_frametime_array")
            if isinstance(p_arr, np.ndarray) and p_arr.size > 0:
                pq = np.percentile(p_arr, [0, 25, 50, 75, 100])
                pres_box_data.append([round(float(v), 3) for v in pq])
            else:
                pres_box_data.append([round(float(v), 3) for v in q_vals])
        else:
            step = max(1, len(vals) // 160)
            for s_i, v in enumerate(vals):
                if step > 1 and (s_i % step != 0):
                    continue
                jitter = (((pos + 1) * 37 + (s_i + 1) * 53) % 100) / 100.0 - 0.5
                scatter_data.append(
                    {
                        "value": [round(pos + jitter * 0.22 - 0.25, 3), round(float(v), 3)],
                        "runId": rid,
                        "itemStyle": {"color": pres_color},
                    }
                )

    if has_dual:
        option: dict[str, Any] = {
            "backgroundColor": pal["surface"],
            "textStyle": {"fontFamily": SANS_FONT},
            "animationDuration": 180,
            "grid": {"left": 56, "right": 20, "top": 42, "bottom": 28},
            "legend": _overlay_legend(pal, ["Present Frametime", "Display Frametime"]),
            "tooltip": echart_tooltip(pal),
            "xAxis": echart_category_axis(pal, categories),
            "yAxis": echart_value_axis(pal, name="Frametime (ms)", scale=True, show_grid=True),
            "series": [
                {
                    "name": "Present Frametime",
                    "type": "boxplot",
                    "boxWidth": [14, 30],
                    "data": pres_box_data,
                    "itemStyle": {
                        "color": pal.get("box_sw_bg", "rgba(33, 150, 243, 0.22)"),
                        "borderColor": pres_color,
                        "borderWidth": 1.5,
                    },
                },
                {
                    "name": "Display Frametime",
                    "type": "boxplot",
                    "boxWidth": [14, 30],
                    "data": disp_box_data,
                    "itemStyle": {
                        "color": pal.get("display_box_bg", "rgba(255, 255, 255, 0.20)"),
                        "borderColor": disp_color,
                        "borderWidth": 1.5,
                    },
                },
            ],
        }
        return option, run_ids_by_idx

    option = {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 180,
        "grid": {"left": 56, "right": 20, "top": 18, "bottom": 28},
        "tooltip": echart_tooltip(pal),
        "xAxis": [
            echart_category_axis(pal, categories),
            {
                "type": "value",
                "min": -0.5,
                "max": max(0.5, len(categories) - 0.5),
                "show": False,
            },
        ],
        "yAxis": echart_value_axis(pal, name=f"{source_label} Frametime (ms)", scale=True, show_grid=True),
        "series": [
            {
                "name": "Run Frametime Distribution",
                "type": "boxplot",
                "boxWidth": [20, 44],
                "data": disp_box_data,
                "itemStyle": {
                    "color": pal.get("box_sw_bg", "rgba(33, 150, 243, 0.22)"),
                    "borderColor": pres_color,
                    "borderWidth": 1.5,
                },
            },
            {
                "name": "Frames",
                "type": "scatter",
                "xAxisIndex": 1,
                "symbolSize": 5,
                "data": scatter_data,
            },
        ],
    }
    return option, run_ids_by_idx


def build_efficiency_runs_chart(
    runs: list[dict[str, Any]],
    pal: dict[str, Any] | None = None,
    *,
    dark_mode: bool = True,
    density: str = DEFAULT_UI_DENSITY,
    focus_metric: str = "pm_energy_per_frame_mj",
    sufficiency: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build a dedicated run-level dual-axis Efficiency chart (Energy/Frame bars + GPU Power line).

    Returns ``None`` when no run contains valid GPU power or Energy-per-Frame telemetry so callers
    render a clean empty-state card rather than falling back to latency.
    """
    palette = pal if isinstance(pal, dict) else get_chart_palette(dark=dark_mode, density=density)
    fs = _fonts(palette)

    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(runs or ()):
        hw = r.get("hw_telemetry") if isinstance(r.get("hw_telemetry"), dict) else {}
        wm = r.get("gpu_work_metrics") if isinstance(r.get("gpu_work_metrics"), dict) else {}
        fst = r.get("framerate_stats") if isinstance(r.get("framerate_stats"), dict) else {}
        ft = r.get("frame_time") if isinstance(r.get("frame_time"), dict) else {}

        raw_pwr = hw.get("avg_gpu_power_w")
        pwr_w = float(raw_pwr) if (raw_pwr is not None and math.isfinite(float(raw_pwr)) and float(raw_pwr) > 0.0) else None

        raw_fps = fst.get("avg_fps")
        avg_fps = float(raw_fps) if (raw_fps is not None and math.isfinite(float(raw_fps)) and float(raw_fps) > 0.0) else None
        if avg_fps is None:
            ms_fb = ft.get("avg_ms_between_display_change") or ft.get("avg_ms_between_presents")
            if ms_fb is not None and float(ms_fb) > 0.0:
                avg_fps = 1000.0 / float(ms_fb)

        raw_mj = wm.get("mj_per_frame")
        mj_f = float(raw_mj) if (raw_mj is not None and math.isfinite(float(raw_mj)) and float(raw_mj) > 0.0) else None
        if mj_f is None and pwr_w is not None and avg_fps is not None and avg_fps > 0.0:
            mj_f = compute_energy_per_frame_mj(pwr_w, 1000.0 / avg_fps)

        if mj_f is None and pwr_w is None:
            continue

        raw_clk = r.get("gpu_clock_mhz") if r.get("gpu_clock_mhz") is not None else hw.get("avg_gpu_clock_mhz")
        clk_mhz = float(raw_clk) if (raw_clk is not None and math.isfinite(float(raw_clk)) and float(raw_clk) > 0.0) else None
        raw_temp = hw.get("avg_gpu_temp_c")
        temp_c = float(raw_temp) if (raw_temp is not None and math.isfinite(float(raw_temp)) and float(raw_temp) > 0.0) else None

        rows.append(
            {
                "run_id": int(r.get("id") or (idx + 1)),
                "label": f"Run {idx + 1}",
                "mj": mj_f,
                "pwr": pwr_w,
                "fps": avg_fps,
                "clock_mhz": clk_mhz,
                "temp_c": temp_c,
            }
        )

    if not rows:
        return None

    categories = [row["label"] for row in rows]
    valid_mj = [float(row["mj"]) for row in rows if row["mj"] is not None]
    valid_pwr = [float(row["pwr"]) for row in rows if row["pwr"] is not None]
    has_mj = bool(valid_mj)
    has_pwr = bool(valid_pwr)

    first_mj = next((float(row["mj"]) for row in rows if row["mj"] is not None), None)
    first_pwr = next((float(row["pwr"]) for row in rows if row["pwr"] is not None), None)

    energy_spec = get_metric_spec("pm_energy_per_frame_mj")
    power_spec = get_metric_spec("pm_gpu_power_w")

    energy_clr = palette["accent"]
    power_clr = palette.get("overlay", palette["warning"])
    pos_clr = palette["positive"]
    neg_clr = palette["danger"]
    mut_clr = palette["text_muted"]
    ci_fill = palette.get("box_sw_bg", "rgba(33, 150, 243, 0.14)")

    mj_mean = float(np.mean(valid_mj)) if has_mj else None
    pwr_mean = float(np.mean(valid_pwr)) if has_pwr else None

    mj_ci_hw: float | None = None
    if has_mj:
        if (
            isinstance(sufficiency, dict)
            and sufficiency.get("metric_id") == "pm_energy_per_frame_mj"
            and sufficiency.get("ci_half_width") is not None
        ):
            mj_ci_hw = float(sufficiency["ci_half_width"])
        else:
            mj_ci_hw = compute_series_ci95(valid_mj)

    pwr_ci_hw: float | None = None
    if has_pwr:
        if (
            isinstance(sufficiency, dict)
            and sufficiency.get("metric_id") == "pm_gpu_power_w"
            and sufficiency.get("ci_half_width") is not None
        ):
            pwr_ci_hw = float(sufficiency["ci_half_width"])
        else:
            pwr_ci_hw = compute_series_ci95(valid_pwr)

    energy_bars: list[dict[str, Any]] = []
    power_pts: list[dict[str, Any]] = []
    for pos, row in enumerate(rows):
        mj_v = row["mj"]
        pwr_v = row["pwr"]

        d_mj = (float(mj_v) - first_mj) if (pos > 0 and mj_v is not None and first_mj is not None) else None
        pol_mj = classify_delta("pm_energy_per_frame_mj", d_mj, tolerance=5.0) if d_mj is not None else "neutral"
        d_pwr = (float(pwr_v) - first_pwr) if (pos > 0 and pwr_v is not None and first_pwr is not None) else None
        pol_pwr = classify_delta("pm_gpu_power_w", d_pwr, tolerance=2.0) if d_pwr is not None else "neutral"

        meta_common = {
            "runId": row["run_id"],
            "runLabel": row["label"],
            "mj": round(float(mj_v), 1) if mj_v is not None else None,
            "pwr": round(float(pwr_v), 1) if pwr_v is not None else None,
            "fps": round(float(row["fps"]), 1) if row["fps"] is not None else None,
            "clockMhz": round(float(row["clock_mhz"])) if row["clock_mhz"] is not None else None,
            "tempC": round(float(row["temp_c"]), 1) if row["temp_c"] is not None else None,
            "deltaMj": round(float(d_mj), 1) if d_mj is not None else None,
            "polMj": pol_mj,
            "deltaPwr": round(float(d_pwr), 1) if d_pwr is not None else None,
            "polPwr": pol_pwr,
        }
        energy_bars.append(
            {
                **meta_common,
                "value": round(float(mj_v), 1) if mj_v is not None else None,
                "itemStyle": {
                    "color": energy_clr,
                    "opacity": 0.88 if focus_metric != "pm_gpu_power_w" else 0.45,
                    "borderRadius": [2, 2, 0, 0],
                },
            }
        )
        power_pts.append(
            {
                **meta_common,
                "value": round(float(pwr_v), 1) if pwr_v is not None else None,
            }
        )

    # Compute tidy axis bounds including pooled mean ± 95% CI overlays
    mj_extra: list[float] = []
    if mj_mean is not None:
        mj_extra.append(mj_mean)
        if mj_ci_hw is not None and mj_ci_hw > 0.0:
            mj_extra.extend([max(0.0, mj_mean - mj_ci_hw), mj_mean + mj_ci_hw])
    mj_lo, mj_hi = compute_y_bounds(valid_mj or [100.0], extra_vals=mj_extra, pad_lo=0.14, pad_hi=0.18)
    mj_lo = float(max(0, int(math.floor(mj_lo))))
    mj_hi = float(int(math.ceil(mj_hi)))

    pwr_extra: list[float] = []
    if pwr_mean is not None:
        pwr_extra.append(pwr_mean)
        if pwr_ci_hw is not None and pwr_ci_hw > 0.0:
            pwr_extra.extend([max(0.0, pwr_mean - pwr_ci_hw), pwr_mean + pwr_ci_hw])
    pwr_lo, pwr_hi = compute_y_bounds(valid_pwr or [100.0], extra_vals=pwr_extra, pad_lo=0.14, pad_hi=0.18)
    pwr_lo = float(max(0, int(math.floor(pwr_lo))))
    pwr_hi = float(int(math.ceil(pwr_hi)))

    mj_mark_lines: list[dict[str, Any]] = []
    mj_mark_areas: list[list[dict[str, Any]]] = []
    if has_mj and mj_mean is not None:
        mj_mark_lines.append(
            {
                "yAxis": round(mj_mean, 1),
                "lineStyle": {"type": "dashed", "color": energy_clr, "width": 1.5},
                "label": {
                    "formatter": f"Mean {mj_mean:.0f} mJ/f",
                    "position": "insideEndTop",
                    "color": energy_clr,
                    "fontFamily": MONO_FONT,
                    "fontSize": fs["mark_label"],
                },
            }
        )
        if mj_ci_hw is not None and mj_ci_hw > 0.0:
            lo_c = round(max(0.0, mj_mean - mj_ci_hw), 1)
            hi_c = round(mj_mean + mj_ci_hw, 1)
            mj_mark_areas.append(
                [
                    {"yAxis": lo_c, "itemStyle": {"color": ci_fill}},
                    {"yAxis": hi_c},
                ]
            )

    pwr_mark_lines: list[dict[str, Any]] = []
    pwr_mark_areas: list[list[dict[str, Any]]] = []
    if has_pwr and pwr_mean is not None and (focus_metric == "pm_gpu_power_w" or not has_mj):
        pwr_mark_lines.append(
            {
                "yAxis": round(pwr_mean, 1),
                "lineStyle": {"type": "dashed", "color": power_clr, "width": 1.5},
                "label": {
                    "formatter": f"Mean {pwr_mean:.0f} W",
                    "position": "insideStartTop",
                    "color": power_clr,
                    "fontFamily": MONO_FONT,
                    "fontSize": fs["mark_label"],
                },
            }
        )
        if pwr_ci_hw is not None and pwr_ci_hw > 0.0:
            lo_p = round(max(0.0, pwr_mean - pwr_ci_hw), 1)
            hi_p = round(pwr_mean + pwr_ci_hw, 1)
            pwr_mark_areas.append(
                [
                    {"yAxis": lo_p, "itemStyle": {"color": pal.get("warn_band_bg", "rgba(245, 166, 35, 0.14)")}},
                    {"yAxis": hi_p},
                ]
            )

    tooltip_js = (
        "function(params) {"
        "  const arr = Array.isArray(params) ? params : [params];"
        "  if (!arr.length) return '';"
        "  const d = (arr[0] && arr[0].data) || {};"
        f"  const posC = '{pos_clr}'; const negC = '{neg_clr}'; const mutC = '{mut_clr}';"
        "  const pClr = (pol) => pol === 'improved' ? posC : (pol === 'regressed' ? negC : mutC);"
        f"  let h = '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px;line-height:1.5\">';"
        "  h += '<b>' + (d.runLabel || arr[0].axisValue || '') + '</b><br/>';"
        "  if (d.mj !== null && d.mj !== undefined) {"
        "    let dmTxt = '';"
        "    if (d.deltaMj !== null && d.deltaMj !== undefined) {"
        "      const s = d.deltaMj >= 0 ? '+' : '';"
        "      dmTxt = ' <span style=\"color:' + pClr(d.polMj) + '\">(' + s + Number(d.deltaMj).toFixed(0) + ' vs R1)</span>';"
        "    }"
        "    h += 'Energy/Frame: <b>' + Number(d.mj).toFixed(0) + ' mJ/frame</b>' + dmTxt + '<br/>';"
        "  }"
        "  if (d.pwr !== null && d.pwr !== undefined) {"
        "    let dpTxt = '';"
        "    if (d.deltaPwr !== null && d.deltaPwr !== undefined) {"
        "      const s = d.deltaPwr >= 0 ? '+' : '';"
        "      dpTxt = ' <span style=\"color:' + pClr(d.polPwr) + '\">(' + s + Number(d.deltaPwr).toFixed(0) + ' W vs R1)</span>';"
        "    }"
        "    h += 'GPU Power: <b>' + Number(d.pwr).toFixed(0) + ' W</b>' + dpTxt + '<br/>';"
        "  }"
        "  if (d.fps !== null && d.fps !== undefined) {"
        "    h += 'Avg FPS: <b>' + Number(d.fps).toFixed(1) + ' FPS</b><br/>';"
        "  }"
        "  const hwBits = [];"
        "  if (d.clockMhz !== null && d.clockMhz !== undefined) hwBits.push(d.clockMhz + ' MHz');"
        "  if (d.tempC !== null && d.tempC !== undefined) hwBits.push(Number(d.tempC).toFixed(0) + '°C');"
        "  if (hwBits.length) {"
        f"    h += '<span style=\"color:{mut_clr}\">GPU: ' + hwBits.join(' · ') + '</span><br/>';"
        "  }"
        f"  h += '<span style=\"color:{mut_clr}\">Click run to inspect samples</span></div>';"
        "  return h;"
        "}"
    )

    series: list[dict[str, Any]] = []
    if has_mj:
        energy_series: dict[str, Any] = {
            "name": f"{energy_spec.label} ({energy_spec.unit})",
            "type": "bar",
            "yAxisIndex": 0,
            "barMaxWidth": 42,
            "data": energy_bars,
            "label": {
                "show": len(rows) <= 12,
                "position": "top",
                ":formatter": "function(p) { return (p.value !== null && p.value !== undefined) ? (Math.round(Number(p.value)) + ' mJ') : ''; }",
                "color": palette["text_muted"],
                "fontFamily": MONO_FONT,
                "fontSize": max(10, fs["data_label"] - 1),
            },
            "z": 3,
        }
        if mj_mark_lines:
            energy_series["markLine"] = {"silent": True, "symbol": "none", "data": mj_mark_lines}
        if mj_mark_areas:
            energy_series["markArea"] = {"silent": True, "data": mj_mark_areas}
        series.append(energy_series)

    if has_pwr:
        power_series: dict[str, Any] = {
            "name": f"{power_spec.label} ({power_spec.unit})",
            "type": "line",
            "yAxisIndex": 1 if has_mj else 0,
            "data": power_pts,
            "smooth": False,
            "symbol": "circle",
            "symbolSize": 8,
            "lineStyle": {"color": power_clr, "width": 2.4},
            "itemStyle": {"color": power_clr, "borderColor": palette["surface"], "borderWidth": 1.5},
            "z": 6,
        }
        if pwr_mark_lines:
            power_series["markLine"] = {"silent": True, "symbol": "none", "data": pwr_mark_lines}
        if pwr_mark_areas:
            power_series["markArea"] = {"silent": True, "data": pwr_mark_areas}
        series.append(power_series)

    y_axes: list[dict[str, Any]] = []
    if has_mj:
        mj_axis = echart_value_axis(
            palette,
            name=f"{energy_spec.label} ({energy_spec.unit})",
            min_val=mj_lo,
            max_val=mj_hi,
            show_grid=True,
            show_axis_line=True,
            name_gap=10,
        )
        mj_axis["nameTextStyle"]["align"] = "left"
        y_axes.append(mj_axis)
    if has_pwr:
        pwr_axis = echart_value_axis(
            palette,
            name=f"{power_spec.label} ({power_spec.unit})",
            min_val=pwr_lo,
            max_val=pwr_hi,
            show_grid=not has_mj,
            show_axis_line=True,
            name_gap=10,
        )
        if has_mj:
            pwr_axis["position"] = "right"
            pwr_axis["axisLabel"]["color"] = power_clr
            pwr_axis["nameTextStyle"]["color"] = power_clr
            pwr_axis["nameTextStyle"]["align"] = "right"
        else:
            pwr_axis["nameTextStyle"]["align"] = "left"
        y_axes.append(pwr_axis)

    return {
        "backgroundColor": palette["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 180,
        "grid": {"left": 68, "right": 66 if (has_mj and has_pwr) else 24, "top": 52, "bottom": 30},
        "legend": {
            "top": 4,
            "left": "center",
            "textStyle": {"color": palette["text_muted"], "fontFamily": SANS_FONT, "fontSize": fs["legend"]},
        },
        "tooltip": echart_tooltip(
            palette,
            trigger="axis",
            formatter_js=tooltip_js,
            axis_pointer={"type": "shadow"},
        ),
        "xAxis": echart_category_axis(palette, categories, mono=True),
        "yAxis": y_axes if len(y_axes) > 1 else y_axes[0],
        "series": series,
    }


def build_run_framerate_scatter_option(
    fps_samples: list[dict[str, Any]],
    fps_stats: dict[str, Any],
    pal: dict[str, Any],
    *,
    source_label: str = "Display",
    frametime_array: np.ndarray | None = None,
    frametime_elapsed_s: np.ndarray | None = None,
    present_frametime_array: np.ndarray | None = None,
    present_frametime_elapsed_s: np.ndarray | None = None,
    present_fps_stats: dict[str, Any] | None = None,
    fps_window_ms: float = 1000.0,
    show_raw_trace: bool = False,
    overlay_traces: list[dict[str, Any]] | None = None,
    strip_traces: list[dict[str, Any]] | None = None,
    y_scale: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an ECharts single-run Framerate Over Time chart for Workbench Level 3.

    Integrates both Present (blue) and Display (green) centered harmonic smoothed FPS traces
    on a single elapsed-seconds chart whenever both series are present.
    """
    pres_clr = pal["accent"]
    pres_lbl_clr = pal.get("info_text", pres_clr)
    fs = _fonts(pal)
    win_ms = float(fps_window_ms or 0.0)
    use_smooth = win_ms > 0.0

    ts_s, ft_ms = _run_full_frametime_arrays(
        {"frametime_array": frametime_array, "frametime_elapsed_s": frametime_elapsed_s},
        fps_samples,
    )
    p_ts_s, p_ft_ms = _extract_present_arrays(None, present_frametime_array, present_frametime_elapsed_s)
    has_dual = ft_ms.size > 0 and p_ft_ms.size > 0
    disp_clr = pal.get("display_trace", "#FFFFFF") if has_dual else pal["positive"]

    n = int(ft_ms.size)
    if n == 0:
        return {
            "backgroundColor": pal["surface"],
            "textStyle": {"fontFamily": SANS_FONT},
            "xAxis": echart_value_axis(pal, name="Elapsed Time (s)", min_val=0.0, max_val=1.0),
            "yAxis": echart_value_axis(pal, name="Framerate (FPS)", min_val=0.0, max_val=100.0),
            "series": [],
        }

    raw_fps_full = np.clip(1000.0 / np.maximum(ft_ms, 0.05), 0.1, 2000.0)
    sm_fps_full = compute_smoothed_fps(ts_s * 1000.0, ft_ms, window_ms=win_ms) if use_smooth else raw_fps_full

    step = max(1, n // 1500)
    if step > 1 and n > 2:
        idxs = np.arange(0, n, step, dtype=np.int64)
        if idxs[-1] != n - 1:
            idxs = np.append(idxs, n - 1)
    else:
        idxs = np.arange(n, dtype=np.int64)

    smooth_pts: list[list[float]] = []
    raw_pts: list[list[float]] = []
    primary_y_vals: list[float] = []
    raw_fps_chunks: list[np.ndarray] = [raw_fps_full]
    for raw_i in idxs.tolist():
        tx = round(float(ts_s[raw_i]), 3)
        y_sm = float(sm_fps_full[raw_i]) if math.isfinite(float(sm_fps_full[raw_i])) else float(raw_fps_full[raw_i])
        y_sm_r = round(y_sm, 2)
        smooth_pts.append([tx, y_sm_r])
        primary_y_vals.append(y_sm_r)
        if show_raw_trace and use_smooth:
            raw_pts.append([tx, round(float(raw_fps_full[raw_i]), 2)])

    pres_smooth_pts: list[list[float]] = []
    pres_raw_pts: list[list[float]] = []
    if has_dual:
        p_raw_fps = np.clip(1000.0 / np.maximum(p_ft_ms, 0.05), 0.1, 2000.0)
        raw_fps_chunks.append(p_raw_fps)
        p_sm_fps = compute_smoothed_fps(p_ts_s * 1000.0, p_ft_ms, window_ms=win_ms) if use_smooth else p_raw_fps
        p_n = int(p_ft_ms.size)
        p_step = max(1, p_n // 1500)
        if p_step > 1 and p_n > 2:
            p_idxs = np.arange(0, p_n, p_step, dtype=np.int64)
            if p_idxs[-1] != p_n - 1:
                p_idxs = np.append(p_idxs, p_n - 1)
        else:
            p_idxs = np.arange(p_n, dtype=np.int64)
        for pi in p_idxs.tolist():
            ptx = round(float(p_ts_s[pi]), 3)
            yp = float(p_sm_fps[pi]) if math.isfinite(float(p_sm_fps[pi])) else float(p_raw_fps[pi])
            yp_r = round(yp, 2)
            pres_smooth_pts.append([ptx, yp_r])
            primary_y_vals.append(yp_r)
            if show_raw_trace and use_smooth:
                pres_raw_pts.append([ptx, round(float(p_raw_fps[pi]), 2)])

    horiz_marks: list[dict[str, Any]] = []
    ref_y: list[float] = []
    avg_ref = fps_stats.get("avg_fps") or fps_stats.get("median")
    if avg_ref is not None:
        ref_y.append(float(avg_ref))
        avg_lbl = f"Display Avg {float(avg_ref):.1f} FPS" if has_dual else f"Avg {float(avg_ref):.1f} FPS"
        horiz_marks.append(
            {
                "yAxis": round(float(avg_ref), 2),
                "lineStyle": _metric_mark_line_style(pal, disp_clr, line_type="dashed", width=1.8),
                "label": _metric_mark_label(pal, avg_lbl, disp_clr, position="insideEndTop"),
            }
        )
    if has_dual and isinstance(present_fps_stats, dict):
        p_avg_ref = present_fps_stats.get("avg_fps") or present_fps_stats.get("median")
        if p_avg_ref is not None and (avg_ref is None or abs(float(p_avg_ref) - float(avg_ref)) >= 1.5):
            ref_y.append(float(p_avg_ref))
            horiz_marks.append(
                {
                    "yAxis": round(float(p_avg_ref), 2),
                    "lineStyle": _metric_mark_line_style(pal, pres_lbl_clr, line_type="dashed", width=1.6),
                    "label": _metric_mark_label(
                        pal, f"Present Avg {float(p_avg_ref):.1f} FPS", pres_lbl_clr, position="insideStartTop"
                    ),
                }
            )

    ov_series = _build_overlay_echart_series(overlay_traces)
    raw_fps_all = np.concatenate(raw_fps_chunks) if raw_fps_chunks else raw_fps_full
    y_min, y_max = resolve_primary_y_axis_bounds(
        primary_y_vals,
        kind="framerate",
        y_scale=y_scale,
        raw_primary_vals=raw_fps_all,
        overlay_traces=overlay_traces,
        ref_vals=ref_y,
    )
    visible_horiz_marks = _filter_y_marklines(horiz_marks, y_min, y_max)

    max_x_vals = [float(ts_s[-1])] if ts_s.size > 0 else [1.0]
    if has_dual and p_ts_s.size > 0:
        max_x_vals.append(float(p_ts_s[-1]))
    max_x = max(0.5, max(max_x_vals))

    if has_dual:
        primary_name = f"Display FPS ({int(win_ms)} ms)" if use_smooth else "Display FPS"
        present_name = f"Present FPS ({int(win_ms)} ms)" if use_smooth else "Present FPS"
        raw_disp_name = "Raw Display FPS"
        raw_pres_name = "Raw Present FPS"
    else:
        primary_name = f"Smoothed FPS ({int(win_ms)} ms)" if use_smooth else "Raw FPS"
        present_name = ""
        raw_disp_name = "Raw FPS"
        raw_pres_name = ""

    series_list: list[dict[str, Any]] = []
    legend_names: list[str] = [primary_name]
    if has_dual and pres_smooth_pts:
        if show_raw_trace and use_smooth and pres_raw_pts:
            series_list.append(
                {
                    "name": raw_pres_name,
                    "type": "line",
                    "data": pres_raw_pts,
                    "showSymbol": False,
                    "symbol": "none",
                    "clip": True,
                    "silent": True,
                    "emphasis": {"disabled": True},
                    "lineStyle": {"color": pres_clr, "width": 1.0, "opacity": 0.20},
                    "itemStyle": {"color": pres_clr},
                    "z": 2,
                }
            )
        series_list.append(
            {
                "name": present_name,
                "type": "line",
                "data": pres_smooth_pts,
                "showSymbol": False,
                "symbol": "none",
                "clip": True,
                "silent": True,
                "emphasis": {"disabled": True},
                "lineStyle": {"color": pres_clr, "width": 1.7 if use_smooth else 1.25, "opacity": 0.86 if use_smooth else 0.72},
                "itemStyle": {"color": pres_clr},
                "z": 5,
            }
        )
        legend_names.append(present_name)
    if show_raw_trace and use_smooth and raw_pts:
        series_list.append(
            {
                "name": raw_disp_name,
                "type": "line",
                "data": raw_pts,
                "showSymbol": False,
                "symbol": "none",
                "clip": True,
                "silent": True,
                "emphasis": {"disabled": True},
                "lineStyle": {"color": disp_clr, "width": 1.0, "opacity": 0.22},
                "itemStyle": {"color": disp_clr},
                "z": 2,
            }
        )
        legend_names.append(raw_disp_name)
    if has_dual and show_raw_trace and use_smooth and pres_raw_pts:
        legend_names.append(raw_pres_name)

    series_list.append(
        {
            "name": primary_name,
            "type": "line",
            "data": smooth_pts,
            "showSymbol": False,
            "symbol": "none",
            "clip": True,
            "silent": True,
            "emphasis": {"disabled": True},
            "lineStyle": {"color": disp_clr, "width": 2.0 if use_smooth else 1.4, "opacity": 0.96 if use_smooth else 0.78},
            "itemStyle": {"color": disp_clr},
            "markLine": {"silent": True, "symbol": "none", "z": 20, "data": visible_horiz_marks},
            "z": 6,
        }
    )
    for ov_s in ov_series:
        series_list.append(ov_s)
        legend_names.append(str(ov_s["name"]))

    has_legend = len(legend_names) > 1
    y_title = "Framerate (FPS)" if has_dual else f"{source_label} Framerate (FPS)"
    opt: dict[str, Any] = {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 160,
        "animationDurationUpdate": 0,
        "grid": {"left": 56, "right": 22, "top": 56 if has_legend else 32, "bottom": 30},
        "tooltip": echart_tooltip(
            pal,
            trigger="axis",
            formatter_js=_axis_tooltip_js(fs, pal, primary_unit="FPS", x_kind="seconds"),
            axis_pointer={"type": "line", "animation": False, "lineStyle": {"color": pal["spine"], "type": "dashed", "width": 1}},
        ),
        "xAxis": {
            **echart_value_axis(
                pal,
                name="Elapsed Time (s)",
                min_val=0.0,
                max_val=round(max_x, 3),
                show_grid=False,
                show_axis_line=True,
                name_location="middle",
                name_gap=20,
                name_font_size=fs["axis_name"],
            ),
            "axisPointer": _fast_hover_axis_pointer(),
            "axisLabel": {
                "color": pal["text_muted"],
                "fontFamily": MONO_FONT,
                "fontSize": fs["axis_label"],
                ":formatter": "function(v) { return Number(v).toFixed(1) + 's'; }",
            },
        },
        "yAxis": echart_value_axis(
            pal,
            name=y_title,
            min_val=y_min,
            max_val=y_max,
            show_grid=True,
        ),
        "series": series_list,
    }
    if has_legend:
        opt["legend"] = _overlay_legend(pal, legend_names)
    if strip_traces:
        return _apply_telemetry_strip_dual_grid(
            opt,
            strip_traces,
            pal,
            primary_unit="FPS",
            x_kind="seconds",
        )
    return opt


def build_run_frametime_option(
    fps_samples: list[dict[str, Any]],
    fps_stats: dict[str, Any],
    pal: dict[str, Any],
    *,
    source_label: str = "Display",
    frametime_array: np.ndarray | None = None,
    frametime_elapsed_s: np.ndarray | None = None,
    present_frametime_array: np.ndarray | None = None,
    present_frametime_elapsed_s: np.ndarray | None = None,
    present_fps_stats: dict[str, Any] | None = None,
    overlay_traces: list[dict[str, Any]] | None = None,
    strip_traces: list[dict[str, Any]] | None = None,
    y_scale: dict[str, Any] | None = None,
    pso_stall_markers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an ECharts single-run unfiltered Frametime (ms) chart for Workbench Level 3.

    Integrates Present Frametime (blue, spike-preserving envelope) and Display Frametime (green, on top)
    in a single CapFrameX-style chart whenever both series are present.
    """
    fs = _fonts(pal)
    ts_s, ft_ms = _run_full_frametime_arrays(
        {"frametime_array": frametime_array, "frametime_elapsed_s": frametime_elapsed_s},
        fps_samples,
    )
    p_ts_s, p_ft_ms = _extract_present_arrays(None, present_frametime_array, present_frametime_elapsed_s)
    has_dual = ft_ms.size > 0 and p_ft_ms.size > 0
    pres_clr = pal["accent"]
    pres_lbl_clr = pal.get("info_text", pres_clr)
    disp_clr = pal.get("display_trace", "#FFFFFF") if has_dual else pal["accent"]

    n = int(ft_ms.size)
    if n == 0:
        return {
            "backgroundColor": pal["surface"],
            "textStyle": {"fontFamily": SANS_FONT},
            "xAxis": echart_value_axis(pal, name="Elapsed Time (s)", min_val=0.0, max_val=1.0),
            "yAxis": echart_value_axis(pal, name="Frametime (ms)", min_val=0.0, max_val=33.3),
            "series": [],
        }

    idxs = _minmax_sample_indices(ft_ms, max_points=2000)
    disp_pts = [[round(float(ts_s[i]), 3), round(float(ft_ms[i]), 3)] for i in idxs.tolist()]
    y_vals = [pt[1] for pt in disp_pts]
    raw_ft_chunks: list[np.ndarray] = [ft_ms]

    pres_pts: list[list[float]] = []
    if has_dual:
        raw_ft_chunks.append(p_ft_ms)
        p_idxs = _minmax_sample_indices(p_ft_ms, max_points=2400)
        pres_pts = [[round(float(p_ts_s[i]), 3), round(float(p_ft_ms[i]), 3)] for i in p_idxs.tolist()]
        y_vals.extend(pt[1] for pt in pres_pts)

    horiz_marks: list[dict[str, Any]] = []
    ref_y: list[float] = []
    avg_ft = fps_stats.get("avg_ft_ms")
    p99_ft = fps_stats.get("p99_ft_ms")
    if avg_ft is not None:
        ref_y.append(float(avg_ft))
        mean_lbl = f"Display Mean {float(avg_ft):.2f} ms" if has_dual else f"Mean {float(avg_ft):.2f} ms"
        horiz_marks.append(
            {
                "yAxis": round(float(avg_ft), 3),
                "lineStyle": _metric_mark_line_style(pal, disp_clr, line_type="dashed", width=1.8),
                "label": _metric_mark_label(pal, mean_lbl, disp_clr, position="insideEndBottom"),
            }
        )
    if has_dual and isinstance(present_fps_stats, dict):
        p_avg_ft = present_fps_stats.get("avg_ft_ms")
        if p_avg_ft is not None and (avg_ft is None or abs(float(p_avg_ft) - float(avg_ft)) >= 0.15):
            ref_y.append(float(p_avg_ft))
            horiz_marks.append(
                {
                    "yAxis": round(float(p_avg_ft), 3),
                    "lineStyle": _metric_mark_line_style(pal, pres_lbl_clr, line_type="dashed", width=1.6),
                    "label": _metric_mark_label(
                        pal, f"Present Mean {float(p_avg_ft):.2f} ms", pres_lbl_clr, position="insideStartTop"
                    ),
                }
            )
    if p99_ft is not None:
        ref_y.append(float(p99_ft))
        horiz_marks.append(
            {
                "yAxis": round(float(p99_ft), 3),
                "lineStyle": _metric_mark_line_style(pal, pal["warning"], line_type="dotted", width=1.8),
                "label": _metric_mark_label(pal, f"P99 {float(p99_ft):.2f} ms", pal["warning"], position="insideEndTop"),
            }
        )

    ov_series = _build_overlay_echart_series(overlay_traces)
    raw_ft_all = np.concatenate(raw_ft_chunks) if raw_ft_chunks else ft_ms
    y_min, y_max = resolve_primary_y_axis_bounds(
        y_vals,
        kind="frametime",
        y_scale=y_scale,
        raw_primary_vals=raw_ft_all,
        overlay_traces=overlay_traces,
        ref_vals=ref_y,
    )
    visible_horiz_marks = _filter_y_marklines(horiz_marks, y_min, y_max)
    max_x_vals = [float(ts_s[-1])] if ts_s.size > 0 else [1.0]
    if has_dual and p_ts_s.size > 0:
        max_x_vals.append(float(p_ts_s[-1]))
    max_x = max(0.5, max(max_x_vals))

    series_list: list[dict[str, Any]] = []
    legend_names: list[str] = []
    if has_dual and pres_pts:
        series_list.append(
            {
                "name": "Present Frametime",
                "type": "line",
                "data": pres_pts,
                "showSymbol": False,
                "symbol": "none",
                "clip": True,
                "silent": True,
                "emphasis": {"disabled": True},
                "lineStyle": {"color": pres_clr, "width": 1.1, "opacity": 0.68},
                "itemStyle": {"color": pres_clr},
                "z": 4,
            }
        )
        legend_names.append("Present Frametime")

    disp_name = "Display Frametime" if has_dual else "Frametime"
    series_list.append(
        {
            "name": disp_name,
            "type": "line",
            "data": disp_pts,
            "showSymbol": False,
            "symbol": "none",
            "clip": True,
            "silent": True,
            "emphasis": {"disabled": True},
            "lineStyle": {"color": disp_clr, "width": 1.75 if has_dual else 1.35, "opacity": 0.98 if has_dual else (0.78 if ov_series else 0.85)},
            "itemStyle": {"color": disp_clr},
            "markLine": {"silent": True, "symbol": "none", "z": 20, "data": visible_horiz_marks},
            "z": 6,
        }
    )
    legend_names.append(disp_name)
    for ov_s in ov_series:
        series_list.append(ov_s)
        legend_names.append(str(ov_s["name"]))

    if pso_stall_markers:
        pso_clr = PIPELINE_OVERLAY_COLORS.get("pso.stall", pal["warning"])
        pso_pts: list[dict[str, Any]] = []
        pso_vlines: list[dict[str, Any]] = []
        for mk in pso_stall_markers:
            x_el = mk.get("elapsed_s")
            if x_el is None:
                x_el = mk.get("time_s", 0.0)
            y_ft = mk.get("worst_ft_ms") or mk.get("display_ft_ms") or mk.get("present_ft_ms")
            if x_el is None or y_ft is None:
                continue
            x_f = round(float(x_el), 3)
            y_f = round(float(y_ft), 2)
            fidx = int(mk.get("frame_idx") or 0)
            pcnt = int(mk.get("pso_count") or 0)
            pms = float(mk.get("pso_ms") or 0.0)
            noun = "shader" if pcnt == 1 else "shaders"
            disp_v = mk.get("display_ft_ms")
            ft_part = f"Display FT {float(disp_v):.1f} ms" if disp_v is not None else f"FT {y_f:.1f} ms"
            detail_str = f"Frame #{fidx} · {ft_part} · PSO: {pcnt:,} {noun} ({pms:.1f} ms)"
            pso_pts.append(
                {
                    "value": [x_f, min(y_f, float(y_max))],
                    "psoDetail": detail_str,
                }
            )
            pso_vlines.append(
                {
                    "xAxis": x_f,
                    "lineStyle": {"color": pso_clr, "type": "dashed", "width": 1.2, "opacity": 0.72},
                }
            )
        if pso_pts:
            series_list.append(
                {
                    "name": "PSO Stalls",
                    "type": "scatter",
                    "data": pso_pts,
                    "symbol": "diamond",
                    "symbolSize": 10,
                    "clip": True,
                    "z": 24,
                    "itemStyle": {
                        "color": pso_clr,
                        "borderColor": pal["danger"],
                        "borderWidth": 1.4,
                    },
                    "markLine": {
                        "silent": True,
                        "symbol": "none",
                        "label": {"show": False},
                        "z": 18,
                        "data": pso_vlines,
                    },
                }
            )
            legend_names.append("PSO Stalls")

    has_legend = len(legend_names) > 1
    y_title = "Frametime (ms)" if has_dual else f"{source_label} Frametime (ms)"
    opt: dict[str, Any] = {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 160,
        "animationDurationUpdate": 0,
        "grid": {"left": 56, "right": 22, "top": 56 if has_legend else 32, "bottom": 30},
        "tooltip": echart_tooltip(
            pal,
            trigger="axis",
            formatter_js=_axis_tooltip_js(fs, pal, primary_unit="ms", x_kind="seconds"),
            axis_pointer={"type": "line", "animation": False, "lineStyle": {"color": pal["spine"], "type": "dashed", "width": 1}},
        ),
        "xAxis": {
            **echart_value_axis(
                pal,
                name="Elapsed Time (s)",
                min_val=0.0,
                max_val=round(max_x, 3),
                show_grid=False,
                show_axis_line=True,
                name_location="middle",
                name_gap=20,
                name_font_size=fs["axis_name"],
            ),
            "axisPointer": _fast_hover_axis_pointer(),
            "axisLabel": {
                "color": pal["text_muted"],
                "fontFamily": MONO_FONT,
                "fontSize": fs["axis_label"],
                ":formatter": "function(v) { return Number(v).toFixed(1) + 's'; }",
            },
        },
        "yAxis": echart_value_axis(
            pal,
            name=y_title,
            min_val=y_min,
            max_val=y_max,
            show_grid=True,
        ),
        "series": series_list,
    }
    if has_legend:
        opt["legend"] = _overlay_legend(pal, legend_names)
    if strip_traces:
        return _apply_telemetry_strip_dual_grid(
            opt,
            strip_traces,
            pal,
            primary_unit="ms",
            x_kind="seconds",
        )
    return opt


def build_run_scatter_option(
    measurements: list[dict[str, Any]],
    stats: dict[str, Any],
    diag: dict[str, Any],
    pal: dict[str, Any],
    *,
    is_hw_lat: bool,
    all_out_ids: set[int] | None = None,
    hard_out_ids: set[int] | None = None,
    soft_tail_ids: set[int] | None = None,
    within_pooled_ids: set[int] | None = None,
    out_cnt: int | None = None,
    outlier_reasons: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Build an ECharts shot-by-shot scatter + line + ±1 SD / two-tier outlier markLines option for Level 3."""
    _ = out_cnt  # Retained for signature compatibility
    reasons_map = outlier_reasons if outlier_reasons is not None else {
        int(k): str(v) for k, v in (diag.get("outlier_reasons") or {}).items()
    }
    if hard_out_ids is None and soft_tail_ids is None:
        if "hard_outlier_shot_ids" in diag or "soft_tail_shot_ids" in diag:
            hard_set = {int(x) for x in (diag.get("hard_outlier_shot_ids") or [])}
            soft_set = {int(x) for x in (diag.get("soft_tail_shot_ids") or [])}
        else:
            hard_set = set()
            soft_set = {int(x) for x in (all_out_ids or diag.get("outlier_shot_ids") or [])}
    else:
        hard_set = {int(x) for x in (hard_out_ids or ())}
        soft_set = {int(x) for x in (soft_tail_ids or ())}
    within_set = (
        {int(x) for x in within_pooled_ids}
        if within_pooled_ids is not None
        else {int(x) for x in (diag.get("within_pooled_iqr_shot_ids") or [])}
    )

    step = max(1, len(measurements) // 1500)
    plot_m = _downsample_preserving_outliers(measurements, step, hard_set | soft_set)
    x_labels = [f"#{m['sample_index']}" if is_hw_lat else f"F{m['sample_index']}" for m in plot_m]
    line_data = [None if m.get("is_excluded") else round(float(m["latency_ms"]), 3) for m in plot_m]

    base_clr = pal["positive"] if is_hw_lat else pal["accent"]
    scatter_pts: list[dict[str, Any]] = []
    for pos, m in enumerate(plot_m):
        s_rid = int(m["sample_row_id"] if m.get("sample_row_id") is not None else m["id"])
        is_excl = bool(m.get("is_excluded"))
        is_hard = (not is_excl) and (s_rid in hard_set)
        is_soft = (not is_excl) and (not is_hard) and (s_rid in soft_set)
        is_within = (not is_excl) and (not is_hard) and (not is_soft) and (s_rid in within_set)
        val = round(float(m["latency_ms"]), 3)

        if is_excl:
            tier = "excluded"
            pt_clr = pal["text_muted"]
            border_clr = pt_clr
            sym_size = 6 if len(plot_m) <= 250 else 4
            border_w = 1.5
        elif is_hard:
            tier = "hard_outlier"
            pt_clr = pal["danger"]
            border_clr = pal["danger"]
            sym_size = 9.5
            border_w = 1.5
        elif is_soft:
            tier = "soft_tail"
            pt_clr = pal["warning"]
            border_clr = pal["warning"]
            sym_size = 8.0
            border_w = 1.2
        elif is_within:
            tier = "within_pooled_iqr"
            pt_clr = base_clr
            border_clr = pal["info"]
            sym_size = 6.5 if len(plot_m) <= 250 else 4.5
            border_w = 1.5
        else:
            tier = "ok"
            pt_clr = base_clr
            border_clr = base_clr
            sym_size = 6 if len(plot_m) <= 250 else 4
            border_w = 1.0

        scatter_pts.append(
            {
                "value": [pos, val],
                "sampleRowId": s_rid,
                "sampleIndex": int(m["sample_index"]),
                "isExcluded": is_excl,
                "tier": tier,
                "isOutlier": is_hard or is_soft,
                "reason": reasons_map.get(s_rid, ""),
                "symbol": "emptyCircle" if is_excl else "circle",
                "symbolSize": sym_size,
                "itemStyle": {
                    "color": pt_clr,
                    "borderColor": border_clr,
                    "borderWidth": border_w,
                    "opacity": 0.45 if is_excl else 1.0,
                },
            }
        )

    mark_lines, mark_areas, ref_y_vals = build_sd_reference_overlays(
        pal,
        median=diag.get("median_ms"),
        mean=stats.get("mean"),
        stddev=stats.get("stddev"),
        upper_fence=diag.get("upper_fence_ms"),
        lower_fence=diag.get("lower_fence_ms"),
        include_fences_in_bounds=True,
    )
    y_min, y_max = compute_y_bounds(
        (float(m["latency_ms"]) for m in plot_m),
        extra_vals=ref_y_vals,
        pad_lo=0.12,
        pad_hi=0.14,
    )

    fs = _fonts(pal)
    dot_tooltip_js = (
        "function(p) {"
        "  const d = p.data || {};"
        "  const val = Array.isArray(d.value) ? d.value[1] : p.value;"
        "  const t = d.tier || 'ok';"
        "  const status = t === 'excluded' ? 'EXCLUDED'"
        "    : (t === 'hard_outlier' ? 'HARD ANOMALY'"
        "    : (t === 'soft_tail' ? 'SOFT TAIL (1.5× IQR)'"
        "    : (t === 'within_pooled_iqr' ? 'OK (Within pooled case IQR)' : 'OK')));"
        "  const rClr = t === 'hard_outlier' ? '" + pal["danger"] + "'"
        "    : (t === 'soft_tail' ? '" + pal["warning"] + "' : '" + pal["info"] + "');"
        "  const reason = d.reason ? ('<br/><span style=\"color:' + rClr + '\">' + d.reason + '</span>') : '';"
        f"  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px\">'"
        "    + '<b>' + p.name + '</b>: ' + Number(val).toFixed(3) + ' ms'"
        "    + '<br/>Status: <b>' + status + '</b>' + reason"
        "    + '<br/><span style=\"color:" + pal["text_muted"] + "\">Click dot to toggle exclude</span></div>';"
        "}"
    )

    line_series: dict[str, Any] = {
        "name": "Series",
        "type": "line",
        "data": line_data,
        "connectNulls": True,
        "showSymbol": False,
        "lineStyle": {"color": base_clr, "width": 1.4, "opacity": 0.5},
        "markLine": {"silent": True, "symbol": "none", "data": mark_lines},
    }
    if mark_areas:
        line_series["markArea"] = {"silent": True, "data": mark_areas}

    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 140,
        "grid": {"left": 58, "right": 26, "top": 24, "bottom": 28},
        "tooltip": echart_tooltip(pal, formatter_js=dot_tooltip_js),
        "xAxis": echart_category_axis(pal, x_labels, mono=True, text_muted=True),
        "yAxis": echart_value_axis(
            pal,
            name="Total E2E (ms)" if is_hw_lat else "PC Latency (ms)",
            min_val=y_min,
            max_val=y_max,
            show_grid=True,
        ),
        "series": [
            line_series,
            {
                "name": "Samples",
                "type": "scatter",
                "data": scatter_pts,
                "z": 6,
            },
        ],
    }


def build_waveform_overlay_option(
    shots: list[dict[str, Any]],
    summary: dict[str, Any],
    pal: dict[str, Any],
    *,
    y_mode: str = "normalized",
    selected_shot_id: int | None = None,
    x_max_ms: float | None = None,
    full_x_max_ms: float | None = None,
    show_excluded: bool = True,
    flagged_only: bool = False,
    show_t50_t90: bool = False,
    oled_dedip: bool = False,
    oled_dedip_window_ms: float = 1.0,
    show_geomean_composite: bool = True,
) -> dict[str, Any]:
    """Build an ECharts multi-trace photodiode waveform overlay option (Canvas-optimized).

    Clean monotonic staircases render in normal blue/teal; amber/coral is reserved strictly
    for genuine measurement faults (`low_contrast`, `no_transition`, `spike_rebound`).
    Primary reference lines show Mean Stock (dashed) and Mean Centroid (solid), with optional
    Mean t50/t90 guides. When `show_geomean_composite=True`, overlays an onset-aligned
    Geomean Composite trace (bright solid foreground by default, subtle dashed reference when
    a specific shot is selected). When `oled_dedip=True`, applies display-only 1D morphological
    closing strictly to rendered trace points without mutating stored shot data or altering raw metrics.
    """
    is_dark = bool(pal.get("is_dark", True))
    wf_colors = waveform_trace_palette(dark_mode=is_dark)
    fs = _fonts(pal)
    is_norm = y_mode != "raw"
    pts_key = "norm_points" if is_norm else "raw_points"
    run_pal = wf_colors["run_palette"]

    def _display_pts(raw_pts: list[list[float]]) -> list[list[float]]:
        if not oled_dedip or len(raw_pts) < 3:
            return raw_pts
        ts = [float(p[0]) for p in raw_pts]
        ys = [float(p[1]) for p in raw_pts]
        filt = apply_oled_dedip_filter(ts, ys, window_ms=oled_dedip_window_ms)
        return [[ts[i], round(filt[i], 2) if math.isfinite(filt[i]) else filt[i]] for i in range(len(ts))]

    # Compute display-only Geomean Composite over valid, included, non-faulted shots
    geomean_comp: dict[str, Any] | None = None
    if show_geomean_composite and not flagged_only:
        comp_inputs = [
            {
                "onset_ms": sh.get("stock_ms"),
                "points": sh.get(pts_key) or [],
                "is_excluded": bool(sh.get("is_excluded")),
                "flags": sh.get("flags") or [],
            }
            for sh in shots
            if sh.get(pts_key)
        ]
        geomean_comp = build_geomean_composite_waveform(
            comp_inputs,
            dedip=oled_dedip,
            dedip_window_ms=oled_dedip_window_ms,
        )

    # Scale trace opacity down smoothly on dense multi-run overlays so individual shelves stay crisp
    vis_normal_cnt = 0
    vis_flagged_cnt = 0
    has_selected_visible = False
    for sh in shots:
        if not (sh.get(pts_key) or []):
            continue
        s_id = int(sh.get("sample_row_id", sh.get("shot_number", 0)))
        if selected_shot_id is not None and s_id == int(selected_shot_id):
            has_selected_visible = True
        is_e = bool(sh.get("is_excluded"))
        if is_e and not show_excluded:
            continue
        has_f = bool(sh.get("flags"))
        if flagged_only and not has_f:
            continue
        if not is_e:
            if has_f:
                vis_flagged_cnt += 1
            else:
                vis_normal_cnt += 1

    normal_opacity = 0.18 if vis_normal_cnt >= 60 else (0.24 if vis_normal_cnt >= 35 else 0.30)
    if vis_flagged_cnt >= 50:
        flagged_opacity, flagged_width = 0.22, 1.15
    elif vis_flagged_cnt >= 20:
        flagged_opacity, flagged_width = 0.32, 1.25
    else:
        flagged_opacity, flagged_width = 0.62, 1.45

    excl_opacity = 0.34
    if has_selected_visible:
        # Subtly declutter unselected background traces so the highlighted white trace stands out
        normal_opacity = min(normal_opacity, 0.17)
        flagged_opacity = min(flagged_opacity, 0.24)
        excl_opacity = 0.16
    elif geomean_comp is not None:
        # Gently dim background blue traces so the foreground Geomean Composite stands out on load
        normal_opacity = min(normal_opacity, 0.22)
        flagged_opacity = min(flagged_opacity, 0.45)
        excl_opacity = 0.24

    series: list[dict[str, Any]] = []
    selected_shot_obj: dict[str, Any] | None = None
    selected_plot_pts: list[list[float]] = []
    data_y_min: float | None = None
    data_y_max: float | None = None
    data_x_max = 0.0

    for sh in shots:
        raw_pts = sh.get(pts_key) or []
        if not raw_pts:
            continue
        is_excl = bool(sh.get("is_excluded"))
        flags = sh.get("flags") or []
        is_flagged = bool(flags)
        s_id = int(sh.get("sample_row_id", sh.get("shot_number", 0)))
        is_sel = selected_shot_id is not None and s_id == int(selected_shot_id)

        if is_excl and not show_excluded and not is_sel:
            continue
        if flagged_only and not is_flagged and not is_sel:
            continue

        pts = _display_pts(raw_pts)
        for pt in pts:
            tx, ty = float(pt[0]), float(pt[1])
            if tx > data_x_max:
                data_x_max = tx
            if math.isfinite(ty):
                if data_y_min is None or ty < data_y_min:
                    data_y_min = ty
                if data_y_max is None or ty > data_y_max:
                    data_y_max = ty

        run_idx = sh.get("run_index")
        run_tag = f"R{run_idx} " if run_idx is not None else ""
        shot_name = f"{run_tag}Shot #{sh['shot_number']}"

        if is_sel:
            selected_shot_obj = sh
            selected_plot_pts = pts
            # Render selected trace last on top so it never gets buried
            continue

        if is_excl:
            line_style: dict[str, Any] = {
                "color": wf_colors["excluded"],
                "width": 1.1,
                "opacity": excl_opacity,
                "type": "dashed",
            }
            z_lvl = 2
        elif is_flagged:
            line_style = {
                "color": wf_colors["flagged"],
                "width": flagged_width,
                "opacity": flagged_opacity,
            }
            z_lvl = 5
        else:
            if run_idx is not None:
                base_c = run_pal[(int(run_idx) - 1) % len(run_pal)]
            else:
                base_c = wf_colors["normal"]
            line_style = {
                "color": base_c,
                "width": 1.15,
                "opacity": normal_opacity,
            }
            z_lvl = 3

        series.append(
            {
                "name": shot_name,
                "type": "line",
                "data": pts,
                "symbol": "none",
                "showSymbol": False,
                "smooth": False,
                "silent": True,
                "animation": False,
                "lineStyle": line_style,
                "z": z_lvl,
            }
        )

    if geomean_comp is not None:
        comp_pts = [
            [round(float(tx), 3), round(float(ty), 2)]
            for tx, ty in zip(geomean_comp["times_ms"], geomean_comp["values"])
        ]
        comp_count = int(geomean_comp["trace_count"])
        comp_lbl = f"Geomean Composite ({comp_count} trace{'s' if comp_count != 1 else ''})"
        if has_selected_visible:
            comp_line_style: dict[str, Any] = {
                "color": wf_colors["composite_ref"],
                "width": 1.8,
                "opacity": 0.45,
                "type": "dashed",
            }
            comp_z = 14
        else:
            comp_line_style = {
                "color": wf_colors["composite"],
                "width": 2.4,
                "opacity": 1.0,
            }
            comp_z = 16
        series.append(
            {
                "id": "geomean_composite",
                "name": comp_lbl,
                "type": "line",
                "data": comp_pts,
                "symbol": "none",
                "showSymbol": False,
                "smooth": False,
                "silent": False,
                "animation": False,
                "lineStyle": comp_line_style,
                "itemStyle": {"color": comp_line_style["color"]},
                "z": comp_z,
            }
        )

    if selected_shot_obj is not None:
        sel_pts = selected_plot_pts
        run_idx = selected_shot_obj.get("run_index")
        run_tag = f"R{run_idx} " if run_idx is not None else ""
        series.append(
            {
                "name": f"{run_tag}Shot #{selected_shot_obj['shot_number']} (Selected)",
                "type": "line",
                "data": sel_pts,
                "symbol": "none",
                "showSymbol": False,
                "smooth": False,
                "silent": False,
                "animation": False,
                "lineStyle": {
                    "color": wf_colors["selected"],
                    "width": 2.4,
                    "opacity": 1.0,
                },
                "z": 18,
            }
        )

    # Vertical reference lines: Mean t50, Mean Stock, and (when selected) selected shot t10/t50/t90/Stock
    mark_lines: list[dict[str, Any]] = []
    if is_norm:
        for pct in (10, 50, 90):
            mark_lines.append(
                {
                    "yAxis": pct,
                    "lineStyle": {
                        "type": "dotted",
                        "color": wf_colors["threshold_guide"],
                        "width": 1.0,
                    },
                    "label": {
                        "show": True,
                        "position": "insideEndTop",
                        "formatter": f"{pct}%",
                        "color": pal["text_subtle"],
                        "fontFamily": MONO_FONT,
                        "fontSize": max(9, fs["mark_label"] - 1),
                    },
                }
            )

    mean_cent = summary.get("mean_centroid_ms")
    mean_t50 = summary.get("mean_t50_ms")
    mean_t90 = summary.get("mean_t90_ms")
    mean_stock = summary.get("mean_stock_ms")
    primary_derived = mean_cent if mean_cent is not None else mean_t50
    primary_lbl = "Mean Centroid" if mean_cent is not None else "Mean t50"
    derived_is_right = (
        primary_derived is not None
        and mean_stock is not None
        and float(primary_derived) >= float(mean_stock)
    )
    if primary_derived is not None:
        m_der = float(primary_derived)
        mark_lines.append(
            {
                "xAxis": round(m_der, 3),
                "lineStyle": {"type": "solid", "color": wf_colors["t50_line"], "width": 2.1},
                "label": {
                    "show": True,
                    "position": "end",
                    "distance": 4,
                    "align": "left" if derived_is_right else "right",
                    "formatter": f"{primary_lbl} {m_der:.2f} ms",
                    "color": wf_colors["t50_line"],
                    "backgroundColor": pal["surface"],
                    "padding": [2, 5],
                    "borderRadius": 2,
                    "fontFamily": MONO_FONT,
                    "fontWeight": 700,
                    "fontSize": fs["mark_label"],
                },
            }
        )
    if mean_stock is not None:
        mst = float(mean_stock)
        mark_lines.append(
            {
                "xAxis": round(mst, 3),
                "lineStyle": {"type": "dashed", "color": wf_colors["stock_line"], "width": 1.8},
                "label": {
                    "show": True,
                    "position": "end",
                    "distance": 4,
                    "align": "right" if derived_is_right else "left",
                    "formatter": f"Mean Stock {mst:.2f} ms",
                    "color": wf_colors["stock_line"],
                    "backgroundColor": pal["surface"],
                    "padding": [2, 5],
                    "borderRadius": 2,
                    "fontFamily": MONO_FONT,
                    "fontWeight": 600,
                    "fontSize": fs["mark_label"],
                },
            }
        )
    if show_t50_t90:
        if mean_t50 is not None:
            v50m = float(mean_t50)
            mark_lines.append(
                {
                    "xAxis": round(v50m, 3),
                    "lineStyle": {"type": "dotted", "color": wf_colors["t10_line"], "width": 1.4},
                    "label": {
                        "show": True,
                        "position": "insideStartBottom",
                        "formatter": f"t50 {v50m:.2f}",
                        "color": wf_colors["t10_line"],
                        "backgroundColor": pal["surface"],
                        "padding": [1, 4],
                        "fontFamily": MONO_FONT,
                        "fontSize": max(9, fs["mark_label"] - 1),
                    },
                }
            )
        if mean_t90 is not None:
            v90m = float(mean_t90)
            mark_lines.append(
                {
                    "xAxis": round(v90m, 3),
                    "lineStyle": {"type": "dotted", "color": wf_colors["t90_line"], "width": 1.4},
                    "label": {
                        "show": True,
                        "position": "insideEndBottom",
                        "formatter": f"t90 {v90m:.2f}",
                        "color": wf_colors["t90_line"],
                        "backgroundColor": pal["surface"],
                        "padding": [1, 4],
                        "fontFamily": MONO_FONT,
                        "fontSize": max(9, fs["mark_label"] - 1),
                    },
                }
            )

    if selected_shot_obj is not None:
        sel_c = selected_shot_obj.get("t_centroid_ms")
        sel_primary = sel_c if sel_c is not None else selected_shot_obj.get("t50_ms")
        sel_primary_lbl = "Sel Cent" if sel_c is not None else "Sel t50"
        if selected_shot_obj.get("t10_ms") is not None:
            v10 = float(selected_shot_obj["t10_ms"])
            mark_lines.append(
                {
                    "xAxis": round(v10, 3),
                    "lineStyle": {"type": "dotted", "color": wf_colors["t10_line"], "width": 1.4},
                    "label": {
                        "show": True,
                        "position": "insideStartBottom",
                        "formatter": f"t10 {v10:.2f}",
                        "color": wf_colors["t10_line"],
                        "fontFamily": MONO_FONT,
                        "fontSize": max(9, fs["mark_label"] - 1),
                    },
                }
            )
        if sel_primary is not None:
            vp = float(sel_primary)
            mark_lines.append(
                {
                    "xAxis": round(vp, 3),
                    "lineStyle": {"type": "solid", "color": wf_colors["selected"], "width": 1.6, "opacity": 0.9},
                    "label": {
                        "show": True,
                        "position": "insideMiddleTop",
                        "formatter": f"{sel_primary_lbl} {vp:.2f}",
                        "color": wf_colors["selected"],
                        "backgroundColor": pal["surface"],
                        "padding": [1, 4],
                        "fontFamily": MONO_FONT,
                        "fontWeight": 600,
                        "fontSize": max(9, fs["mark_label"] - 1),
                    },
                }
            )
        if selected_shot_obj.get("t90_ms") is not None:
            v90 = float(selected_shot_obj["t90_ms"])
            mark_lines.append(
                {
                    "xAxis": round(v90, 3),
                    "lineStyle": {"type": "dotted", "color": wf_colors["t90_line"], "width": 1.4},
                    "label": {
                        "show": True,
                        "position": "insideEndBottom",
                        "formatter": f"t90 {v90:.2f}",
                        "color": wf_colors["t90_line"],
                        "fontFamily": MONO_FONT,
                        "fontSize": max(9, fs["mark_label"] - 1),
                    },
                }
            )

    # Dedicated silent guide series carries all markLines cleanly
    series.append(
        {
            "name": "_guides",
            "type": "line",
            "data": [],
            "silent": True,
            "animation": False,
            "markLine": {"silent": True, "symbol": "none", "animation": False, "data": mark_lines},
            "z": 25,
        }
    )

    eff_full_x = max(
        10.0,
        float(full_x_max_ms) if full_x_max_ms else 0.0,
        data_x_max,
        float(mean_t50 or 0.0) + 10.0,
        float(mean_stock or 0.0) + 10.0,
    )
    end_pct = 100.0
    if x_max_ms is not None and eff_full_x > 0.0:
        end_pct = max(5.0, min(100.0, (float(x_max_ms) / eff_full_x) * 100.0))

    if is_norm:
        y_lo = -10.0 if (data_y_min is None or data_y_min >= -10.0) else round(max(-40.0, data_y_min - 5.0), 1)
        y_hi = 115.0 if (data_y_max is None or data_y_max <= 112.0) else round(min(220.0, data_y_max + 10.0), 1)
    else:
        lo_raw = data_y_min if data_y_min is not None else 0.0
        hi_raw = data_y_max if data_y_max is not None else 4095.0
        span = max(50.0, hi_raw - lo_raw)
        y_lo = round(max(0.0, lo_raw - span * 0.06), 0)
        y_hi = round(hi_raw + span * 0.08, 0)

    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animation": False,
        "grid": {"left": 58, "right": 24, "top": 38, "bottom": 56},
        "tooltip": _nearest_xy_tooltip(
            pal,
            x_suffix=" ms",
            x_decimals=2,
            y_suffix="%" if is_norm else " ADC",
            y_decimals=1 if is_norm else 0,
        ),
        "dataZoom": [
            {"type": "inside", "xAxisIndex": 0, "start": 0, "end": round(end_pct, 2), "filterMode": "none"},
            _echart_slider_datazoom(pal, x_axis_index=0, start=0, end=round(end_pct, 2), height=18, bottom=8),
        ],
        "xAxis": echart_value_axis(
            pal,
            name="Time Since Trigger (ms)",
            min_val=0,
            max_val=round(eff_full_x, 1),
            show_grid=True,
            show_axis_line=True,
            name_location="middle",
            name_gap=22,
        ),
        "yAxis": echart_value_axis(
            pal,
            name="Normalized Response (%)" if is_norm else "Raw Photodiode ADC",
            min_val=y_lo,
            max_val=y_hi,
            show_grid=True,
            show_axis_line=True,
        ),
        "series": series,
    }


# =============================================================================
# COMPARE TAB ECHARTS BUILDERS (Bars, Lines, L-Shapes, Variances, Dist, WF)
# =============================================================================


def build_compare_bars_option(
    bar_data: dict[str, Any],
    pal: dict[str, Any],
    *,
    show_labels: bool = True,
) -> dict[str, Any]:
    """Build horizontal bar chart + optional ±95% CI error whiskers for the Compare tab."""
    fs = _fonts(pal)
    bars = [b for b in (bar_data.get("bars") or []) if b.get("value") is not None]
    # Reverse so item #1 in the Comparisons Tray sits cleanly at the top
    rev = list(reversed(bars))
    unit = str(bar_data.get("unit") or "ms")
    higher = bool(bar_data.get("higher_is_better"))
    dir_hint = str(bar_data.get("direction_hint") or ("higher is better" if higher else "lower is better"))
    axis_title = f"{bar_data.get('metric_label') or 'Metric'} — {dir_hint}"
    fmt_dec = int(bar_data["decimals"]) if bar_data.get("decimals") is not None else (1 if unit == "FPS" else 2)

    y_labels: list[str] = []
    series_bars: list[dict[str, Any]] = []
    err_rows: list[list[float | int]] = []
    max_val = 10.0

    for idx, b in enumerate(rev):
        val = float(b["value"])
        clr = _contrast_series_color(str(b.get("color") or pal["accent"]), pal)
        y_labels.append(str(b["label"]))
        ci_hi = float(b["ci_high"]) if b.get("ci_high") is not None else val
        ci_lo = float(b["ci_low"]) if b.get("ci_low") is not None else val
        max_val = max(max_val, ci_hi, val)
        series_bars.append(
            {
                "value": round(val, fmt_dec if fmt_dec > 0 else 1),
                "labelText": str(b["label"]),
                "nSamples": int(b.get("n_samples") or 0),
                "nRuns": int(b.get("n_runs") or 0),
                "ciHalf": b.get("ci_half"),
                "delta": b.get("delta"),
                "deltaPct": b.get("delta_pct"),
                "polarity": str(b.get("polarity") or "neutral"),
                "itemStyle": {"color": clr, "borderRadius": [0, 2, 2, 0]},
            }
        )
        if b.get("ci_low") is not None and b.get("ci_high") is not None and float(b["ci_high"]) > float(b["ci_low"]):
            err_rows.append([idx, round(ci_lo, 2), round(ci_hi, 2)])

    x_max = _round_group_x_max(max_val * 1.12)
    pos_clr = pal["positive"]
    neg_clr = pal["danger"]
    mut_clr = pal["text_muted"]
    ci_dec = 1 if fmt_dec == 0 else fmt_dec
    tooltip_js = (
        "function(params) {"
        "  const p = Array.isArray(params) ? params[0] : params;"
        "  const d = (p && p.data) || {};"
        "  if (d.value === undefined) return '';"
        f"  const u = '{unit}';"
        f"  const ci = (d.ciHalf !== null && d.ciHalf !== undefined) ? (' (±' + Number(d.ciHalf).toFixed({ci_dec}) + ' ' + u + ' 95% CI)') : '';"
        "  let deltaLine = '';"
        "  if (d.delta !== null && d.delta !== undefined && Math.abs(Number(d.delta)) > 1e-6) {"
        "    const dm = Number(d.delta);"
        "    const dp = Number(d.deltaPct || 0);"
        f"    const dClr = d.polarity === 'improved' ? '{pos_clr}' : (d.polarity === 'regressed' ? '{neg_clr}' : '{mut_clr}');"
        f"    deltaLine = '<br/>Δ Ref: <b style=\"color:' + dClr + '\">' + (dm >= 0 ? '+' : '') + dm.toFixed({fmt_dec}) + ' ' + u + ' (' + (dp >= 0 ? '+' : '') + dp.toFixed(1) + '%)</b>';"
        "  }"
        f"  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px;line-height:1.45\">'"
        f"    + '<b>' + (d.labelText || p.name) + '</b><br/>'"
        f"    + 'Value: <b>' + Number(d.value).toFixed({fmt_dec}) + ' ' + u + '</b>' + ci + deltaLine + '<br/>'"
        "    + 'Samples: ' + Number(d.nSamples || 0).toLocaleString() + ' · Runs: ' + (d.nRuns || 0) + '</div>';"
        "}"
    )

    label_fmt_js = f"function(p) {{ return Number(p.value).toFixed({fmt_dec}) + ' {unit}'; }}"
    series: list[dict[str, Any]] = [
        {
            "name": str(bar_data.get("metric_label") or "Value"),
            "type": "bar",
            "barMaxWidth": 26,
            "data": series_bars,
            "label": {
                "show": bool(show_labels),
                "position": "right",
                "distance": 8,
                ":formatter": label_fmt_js,
                "color": pal["text"],
                "fontFamily": MONO_FONT,
                "fontWeight": 600,
                "fontSize": fs["data_label"],
            },
        }
    ]
    if err_rows:
        render_ci_js = (
            "function(params, api) {"
            "  const yIdx = api.value(0);"
            "  const lo = api.coord([api.value(1), yIdx]);"
            "  const hi = api.coord([api.value(2), yIdx]);"
            "  return { type: 'group', children: ["
            f"    {{ type: 'line', shape: {{ x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] }}, style: {{ stroke: '{pal['text']}', lineWidth: 1.5, opacity: 0.85 }} }},"
            f"    {{ type: 'line', shape: {{ x1: lo[0], y1: lo[1] - 4, x2: lo[0], y2: lo[1] + 4 }}, style: {{ stroke: '{pal['text']}', lineWidth: 1.5, opacity: 0.85 }} }},"
            f"    {{ type: 'line', shape: {{ x1: hi[0], y1: hi[1] - 4, x2: hi[0], y2: hi[1] + 4 }}, style: {{ stroke: '{pal['text']}', lineWidth: 1.5, opacity: 0.85 }} }}"
            "  ] };"
            "}"
        )
        series.append(
            {
                "name": "95% CI",
                "type": "custom",
                "data": err_rows,
                "z": 8,
                "silent": True,
                "tooltip": {"show": False},
                ":renderItem": render_ci_js,
            }
        )

    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 180,
        "grid": {"left": 210, "right": 100, "top": 20, "bottom": 40},
        "tooltip": echart_tooltip(pal, trigger="axis", formatter_js=tooltip_js, axis_pointer={"type": "shadow"}),
        "xAxis": echart_value_axis(
            pal,
            name=axis_title,
            min_val=0,
            max_val=x_max,
            show_grid=True,
            show_axis_line=True,
            name_location="middle",
            name_gap=24,
        ),
        "yAxis": echart_category_axis(pal, y_labels, show_tick=False),
        "series": series,
    }


def build_compare_lines_option(
    line_data: dict[str, Any],
    pal: dict[str, Any],
    *,
    show_slider: bool = True,
) -> dict[str, Any]:
    """Build multi-series spike-preserving time-series ECharts option for Compare Line Charts."""
    fs = _fonts(pal)
    series: list[dict[str, Any]] = []
    all_y: list[float] = []
    max_x = 1.0
    boundaries: list[float] = []

    for s in line_data.get("series") or []:
        if not s.get("has_data"):
            continue
        pts = s.get("points") or []
        if not pts:
            continue
        clr = _contrast_series_color(str(s.get("color") or pal["accent"]), pal)
        for px, py in pts:
            if px > max_x:
                max_x = float(px)
            all_y.append(float(py))
        if not boundaries and s.get("run_boundaries"):
            boundaries = [float(b) for b in s["run_boundaries"][:16]]
        series.append(
            {
                "name": str(s["label"]),
                "type": "line",
                "data": pts,
                "symbol": "none",
                "showSymbol": False,
                "smooth": False,
                "animation": False,
                "lineStyle": {"color": clr, "width": 1.35, "opacity": 0.9},
                "itemStyle": {"color": clr},
            }
        )

    if boundaries and series:
        series[0]["markLine"] = {
            "silent": True,
            "symbol": "none",
            "lineStyle": {"type": "dashed", "color": pal["grid"], "width": 1.0},
            "label": {"show": False},
            "data": [{"xAxis": round(b, 3)} for b in boundaries],
        }

    y_lo, y_hi = compute_y_bounds(all_y, pad_lo=0.08, pad_hi=0.10)
    data_zoom: list[dict[str, Any]] = [{"type": "inside", "xAxisIndex": 0, "filterMode": "none"}]
    if show_slider:
        data_zoom.append(_echart_slider_datazoom(pal, x_axis_index=0, height=18, bottom=6))

    is_shot_x = "shot" in str(line_data.get("x_label") or "").lower()
    y_unit = str(line_data.get("unit") or "ms").strip()
    y_suffix = f" {y_unit}" if y_unit else ""
    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animation": False,
        "grid": {"left": 58, "right": 22, "top": 30, "bottom": 54 if show_slider else 34},
        "legend": {
            "top": 4,
            "right": 16,
            "type": "scroll",
            "textStyle": {"color": pal["text_muted"], "fontFamily": SANS_FONT, "fontSize": fs["legend"]},
        },
        "tooltip": _nearest_xy_tooltip(
            pal,
            x_prefix="Shot #" if is_shot_x else "",
            x_suffix="" if is_shot_x else " s",
            x_decimals=0 if is_shot_x else 2,
            y_suffix=y_suffix,
            y_decimals=2,
        ),
        "dataZoom": data_zoom,
        "xAxis": {
            **echart_value_axis(
                pal,
                name=str(line_data.get("x_label") or "Time (s)"),
                min_val=0,
                max_val=round(max_x, 2),
                show_grid=True,
                show_axis_line=True,
                name_location="middle",
                name_gap=20,
            ),
            "axisPointer": _fast_hover_axis_pointer(),
        },
        "yAxis": {
            **echart_value_axis(
                pal,
                name=str(line_data.get("y_label") or "ms"),
                min_val=y_lo,
                max_val=y_hi,
                show_grid=True,
                show_axis_line=True,
            ),
            "axisPointer": _fast_hover_axis_pointer(),
        },
        "series": series,
    }


def build_compare_lshape_option(
    line_data: dict[str, Any],
    pal: dict[str, Any],
) -> dict[str, Any]:
    """Build percentile L-shape tail curve (90%–99.9% or full CDF) with delta tooltips."""
    fs = _fonts(pal)
    pct_labels = list(line_data.get("percentiles") or [])
    series: list[dict[str, Any]] = []
    all_y: list[float] = []

    for s in line_data.get("series") or []:
        if not s.get("has_data") or not s.get("lshape"):
            continue
        clr = _contrast_series_color(str(s.get("color") or pal["accent"]), pal)
        pts = []
        for row in s["lshape"]:
            v = float(row["value"])
            all_y.append(v)
            pts.append(
                {
                    "value": round(v, 2),
                    "deltaMs": row["delta_ms"],
                    "deltaPct": row["delta_pct"],
                }
            )
        series.append(
            {
                "name": str(s["label"]),
                "type": "line",
                "data": pts,
                "symbol": "circle",
                "symbolSize": 5,
                "smooth": False,
                "lineStyle": {"color": clr, "width": 2.0},
                "itemStyle": {"color": clr},
            }
        )

    y_lo, y_hi = compute_y_bounds(all_y, pad_lo=0.08, pad_hi=0.12)
    pos_clr = pal["positive"]
    neg_clr = pal["danger"]
    mut_clr = pal["text_muted"]
    y_unit = str(line_data.get("unit") or "ms").strip()
    unit_suffix = f" {y_unit}" if y_unit else ""
    render_one_js = (
        "function(p) {"
        "  if (!p) return '';"
        "  const d = p.data || {};"
        "  const val = Number(d.value !== undefined ? d.value : p.value).toFixed(2);"
        "  const dp = Number(d.deltaPct || 0);"
        "  const dm = Number(d.deltaMs || 0);"
        f"  const dClr = dm < -0.005 ? '{pos_clr}' : (dm > 0.005 ? '{neg_clr}' : '{mut_clr}');"
        f"  const deltaTxt = Math.abs(dm) > 0.005 ? (' <span style=\"color:' + dClr + '\">(' + (dm >= 0 ? '+' : '') + dm.toFixed(2) + '{unit_suffix} / ' + (dp >= 0 ? '+' : '') + dp.toFixed(1) + '%)</span>') : ' <span style=\"opacity:0.7\">(ref)</span>';"
        f"  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px;line-height:1.45\">'"
        "    + p.marker + ' <b>' + p.seriesName + '</b><br/>'"
        f"    + '<span style=\"color:{pal['text_muted']}\">' + p.axisValue + '</span>: <b>' + val + '{unit_suffix}</b>' + deltaTxt + '</div>';"
        "}"
    )

    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 160,
        "grid": {"left": 58, "right": 22, "top": 24, "bottom": 34},
        "tooltip": _nearest_point_tooltip(pal, render_one_js),
        "xAxis": echart_category_axis(pal, pct_labels, mono=True, text_muted=True, show_split=True),
        "yAxis": echart_value_axis(
            pal,
            name=f"L-Shape · {line_data.get('y_label') or 'ms'}",
            min_val=y_lo,
            max_val=y_hi,
            show_grid=True,
            show_axis_line=True,
        ),
        "series": series,
    }


def build_compare_variances_option(
    var_data: dict[str, Any],
    pal: dict[str, Any],
    *,
    full_scale: bool = False,
    show_labels: bool = True,
) -> dict[str, Any]:
    """Build CapFrameX-style 100%-stacked horizontal variance bars with auto-zoomed tail."""
    fs = _fonts(pal)
    rows = [r for r in (var_data.get("rows") or []) if r.get("has_data")]
    rev = list(reversed(rows))
    bucket_labels = list(var_data.get("bucket_labels") or [])
    x_min = 0.0 if full_scale else float(var_data.get("auto_x_min_pct") or 0.0)

    # Rich Y-axis labels with colored swatch indicator matching each item's tray color
    y_labels: list[str] = []
    rich_styles: dict[str, Any] = {}
    for idx, r in enumerate(rev):
        clr = _contrast_series_color(str(r.get("color") or pal["accent"]), pal)
        key = f"sw{idx}"
        rich_styles[key] = {"color": clr, "fontSize": fs["axis_label"] + 2, "fontWeight": 700}
        y_labels.append(f"{{{key}|■}} {r['label']}")

    series: list[dict[str, Any]] = []
    for b_idx, b_lbl in enumerate(bucket_labels):
        b_clr = VARIANCE_BUCKET_COLORS[b_idx % len(VARIANCE_BUCKET_COLORS)]
        data_pts = []
        for r in rev:
            pct = float(r["buckets_pct"][b_idx])
            cnt = int(r["buckets_count"][b_idx])
            tot = int(r["total_deltas"])
            data_pts.append(
                {
                    "value": round(pct, 4),
                    "count": cnt,
                    "total": tot,
                    "itemLabel": r["label"],
                }
            )
        series.append(
            {
                "name": b_lbl,
                "type": "bar",
                "stack": "var",
                "barMaxWidth": 28,
                "itemStyle": {"color": b_clr},
                "data": data_pts,
                "label": {
                    "show": bool(show_labels and b_idx == 0),
                    "position": "insideRight",
                    "distance": 6,
                    ":formatter": "function(p) { return Number(p.value).toFixed(2) + '%'; }",
                    "color": INK_ON_DARK,
                    "fontFamily": MONO_FONT,
                    "fontWeight": 600,
                    "fontSize": fs["data_label"] - 1,
                },
            }
        )

    tooltip_js = (
        "function(params) {"
        "  const arr = Array.isArray(params) ? params : [params];"
        "  if (!arr.length) return '';"
        "  const lbl = (arr[0].data && arr[0].data.itemLabel) || arr[0].name;"
        f"  let html = '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:{fs['tooltip']}px;line-height:1.45\"><b>' + lbl + '</b><br/>';"
        "  arr.forEach(function(p) {"
        "    const d = p.data || {};"
        "    html += p.marker + ' ' + p.seriesName + ': <b>' + Number(p.value).toFixed(2) + '%</b> (' + Number(d.count || 0).toLocaleString() + ')<br/>';"
        "  });"
        "  return html + '</div>';"
        "}"
    )

    y_axis = echart_category_axis(pal, y_labels, show_tick=False)
    y_axis["axisLabel"]["rich"] = rich_styles

    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 160,
        "grid": {"left": 220, "right": 26, "top": 34, "bottom": 38},
        "legend": {
            "top": 4,
            "right": 16,
            "textStyle": {"color": pal["text_muted"], "fontFamily": MONO_FONT, "fontSize": fs["legend"]},
        },
        "tooltip": echart_tooltip(pal, trigger="axis", formatter_js=tooltip_js, axis_pointer={"type": "shadow"}),
        "xAxis": echart_value_axis(
            pal,
            name="Consecutive Frame / Shot Delta Share (%)",
            min_val=x_min,
            max_val=100,
            show_grid=True,
            show_axis_line=True,
            name_location="middle",
            name_gap=22,
        ),
        "yAxis": y_axis,
        "series": series,
    }


def build_compare_distribution_option(
    dist_data: dict[str, Any],
    pal: dict[str, Any],
    *,
    show_slider: bool = False,
) -> dict[str, Any]:
    """Build overlaid frequency density curves (%) on a shared X grid with dynamic reference guides."""
    fs = _fonts(pal)
    series: list[dict[str, Any]] = []
    max_y = 5.0

    for s in dist_data.get("series") or []:
        if not s.get("has_data"):
            continue
        pts = s.get("points") or []
        if not pts:
            continue
        clr = _contrast_series_color(str(s.get("color") or pal["accent"]), pal)
        for _, py in pts:
            if py > max_y:
                max_y = float(py)
        series.append(
            {
                "name": str(s["label"]),
                "type": "line",
                "data": pts,
                "symbol": "none",
                "showSymbol": False,
                "smooth": 0.25,
                "lineStyle": {"color": clr, "width": 2.0},
                "itemStyle": {"color": clr},
                "areaStyle": {"color": clr, "opacity": 0.08},
            }
        )

    guides = dist_data.get("guides") or []
    if guides:
        mark_lines = []
        for g in guides:
            g_clr = _contrast_series_color(g["color"], pal) if g.get("color") else pal["text_subtle"]
            mark_lines.append(
                {
                    "xAxis": float(g["x"]),
                    "lineStyle": {"type": "dotted", "color": g_clr, "width": 1.2, "opacity": 0.75},
                    "label": {
                        "show": True,
                        "position": "insideEndTop",
                        "formatter": str(g["label"]),
                        "color": g_clr,
                        "fontFamily": MONO_FONT,
                        "fontSize": max(9, fs["mark_label"] - 1),
                    },
                }
            )
        series.append(
            {
                "name": "_guides",
                "type": "line",
                "data": [],
                "silent": True,
                "tooltip": {"show": False},
                "markLine": {"silent": True, "symbol": "none", "data": mark_lines},
            }
        )

    legend_names = [
        str(s["name"])
        for s in series
        if str(s.get("name") or "") and not str(s.get("name") or "").startswith("_")
    ]
    data_zoom: list[dict[str, Any]] = [{"type": "inside", "xAxisIndex": 0, "filterMode": "none"}]
    if show_slider:
        data_zoom.append(_echart_slider_datazoom(pal, x_axis_index=0, height=18, bottom=6))

    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animationDuration": 160,
        "grid": {"left": 58, "right": 24, "top": 34, "bottom": 56 if show_slider else 38},
        "legend": {
            "top": 4,
            "right": 16,
            "type": "scroll",
            "data": legend_names,
            "textStyle": {"color": pal["text_muted"], "fontFamily": SANS_FONT, "fontSize": fs["legend"]},
        },
        "tooltip": _nearest_xy_tooltip(
            pal,
            x_suffix=" ms",
            x_decimals=2,
            y_suffix="%",
            y_decimals=2,
        ),
        "dataZoom": data_zoom,
        "xAxis": echart_value_axis(
            pal,
            name=str(dist_data.get("x_label") or "ms"),
            min_val=float(dist_data.get("x_min") or 0.0),
            max_val=float(dist_data.get("x_max") or 10.0),
            show_grid=True,
            show_axis_line=True,
            name_location="middle",
            name_gap=22,
        ),
        "yAxis": echart_value_axis(
            pal,
            name="Frequency (%)",
            min_val=0,
            max_val=round(max_y * 1.15, 1),
            show_grid=True,
            show_axis_line=True,
        ),
        "series": series,
    }


def build_compare_waveforms_overlaid_option(
    wf_data: dict[str, Any],
    pal: dict[str, Any],
    *,
    zoom_mode: str = "transition",
    show_raw: bool = True,
    show_iqr: bool = True,
) -> dict[str, Any]:
    """Build overlaid multi-item photodiode response chart (mean curves + optional raw/IQR + centroid markers)."""
    fs = _fonts(pal)
    is_norm = bool(wf_data.get("normalized", True))
    wf_colors = waveform_trace_palette(dark_mode=bool(pal.get("is_dark", True)))
    series: list[dict[str, Any]] = []
    mark_lines: list[dict[str, Any]] = []
    y_min_obs: float | None = None
    y_max_obs: float | None = None

    if is_norm:
        for pct in (10, 50, 90):
            mark_lines.append(
                {
                    "yAxis": pct,
                    "lineStyle": {"type": "dotted", "color": wf_colors["threshold_guide"], "width": 1.0},
                    "label": {"show": False},
                }
            )

    for item in wf_data.get("items") or []:
        if not item.get("has_waveforms"):
            continue
        clr = _contrast_series_color(str(item.get("color") or pal["accent"]), pal)
        lbl = str(item["label"])

        if show_raw:
            raw_list = item.get("raw_traces") or []
            raw_op = 0.08 if len(raw_list) >= 35 else 0.14
            for t_idx, rt in enumerate(raw_list[:40]):
                pts = rt.get("points") or []
                if not pts:
                    continue
                series.append(
                    {
                        "name": f"_raw_{lbl}_{t_idx}",
                        "type": "line",
                        "data": pts,
                        "showSymbol": False,
                        "silent": True,
                        "animation": False,
                        "legendHoverLink": False,
                        "tooltip": {"show": False},
                        "lineStyle": {"color": clr, "width": 0.9, "opacity": raw_op},
                        "z": 2,
                    }
                )

        if show_iqr and item.get("iqr_band"):
            band = item["iqr_band"]
            p25_pts = [[row[0], row[1]] for row in band]
            p75_pts = [[row[0], row[2]] for row in band]
            series.append(
                {
                    "name": f"_iqr_lo_{lbl}",
                    "type": "line",
                    "data": p25_pts,
                    "showSymbol": False,
                    "silent": True,
                    "animation": False,
                    "tooltip": {"show": False},
                    "lineStyle": {"color": clr, "width": 0.8, "type": "dashed", "opacity": 0.35},
                    "z": 4,
                }
            )
            series.append(
                {
                    "name": f"_iqr_hi_{lbl}",
                    "type": "line",
                    "data": p75_pts,
                    "showSymbol": False,
                    "silent": True,
                    "animation": False,
                    "tooltip": {"show": False},
                    "lineStyle": {"color": clr, "width": 0.8, "type": "dashed", "opacity": 0.35},
                    "z": 4,
                }
            )

        mean_pts = item.get("mean_curve") or []
        for _, py in mean_pts:
            y_min_obs = py if y_min_obs is None else min(y_min_obs, float(py))
            y_max_obs = py if y_max_obs is None else max(y_max_obs, float(py))
        series.append(
            {
                "name": lbl,
                "type": "line",
                "data": mean_pts,
                "symbol": "none",
                "showSymbol": False,
                "smooth": False,
                "animation": False,
                "lineStyle": {"color": clr, "width": 2.4, "opacity": 1.0},
                "itemStyle": {"color": clr},
                "z": 12,
            }
        )

        cent_ms = item.get("mean_centroid_ms")
        if cent_ms is not None:
            cv = float(cent_ms)
            mark_lines.append(
                {
                    "xAxis": round(cv, 3),
                    "lineStyle": {"type": "dashed", "color": clr, "width": 1.6},
                    "label": {
                        "show": True,
                        "position": "end",
                        "distance": 4,
                        "formatter": f"{cv:.1f} ms",
                        "color": clr,
                        "backgroundColor": pal["surface"],
                        "padding": [1, 4],
                        "fontFamily": MONO_FONT,
                        "fontWeight": 700,
                        "fontSize": fs["mark_label"],
                    },
                }
            )

    series.append(
        {
            "name": "_guides",
            "type": "line",
            "data": [],
            "silent": True,
            "animation": False,
            "tooltip": {"show": False},
            "markLine": {"silent": True, "symbol": "none", "animation": False, "data": mark_lines},
            "z": 20,
        }
    )

    full_x = max(20.0, float(wf_data.get("max_capture_ms") or 100.0))
    sugg_x = float(wf_data.get("suggested_x_max_ms") or full_x)
    end_pct = 100.0 if zoom_mode == "full" else max(5.0, min(100.0, (sugg_x / full_x) * 100.0))

    if is_norm:
        y_lo = -10.0 if (y_min_obs is None or y_min_obs >= -10.0) else round(max(-40.0, y_min_obs - 5.0), 1)
        y_hi = 115.0 if (y_max_obs is None or y_max_obs <= 112.0) else round(min(220.0, y_max_obs + 10.0), 1)
    else:
        lo_r = y_min_obs if y_min_obs is not None else 0.0
        hi_r = y_max_obs if y_max_obs is not None else 4095.0
        sp = max(50.0, hi_r - lo_r)
        y_lo = round(max(0.0, lo_r - sp * 0.08), 0)
        y_hi = round(hi_r + sp * 0.10, 0)

    legend_names = [str(it["label"]) for it in (wf_data.get("items") or []) if it.get("has_waveforms")]
    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animation": False,
        "grid": {"left": 58, "right": 24, "top": 42, "bottom": 58},
        "legend": {
            "top": 4,
            "right": 16,
            "type": "scroll",
            "data": legend_names,
            "textStyle": {"color": pal["text_muted"], "fontFamily": SANS_FONT, "fontSize": fs["legend"]},
        },
        "tooltip": _nearest_xy_tooltip(
            pal,
            x_suffix=" ms",
            x_decimals=2,
            y_suffix="%" if is_norm else " ADC",
            y_decimals=1 if is_norm else 0,
        ),
        "dataZoom": [
            {"type": "inside", "xAxisIndex": 0, "start": 0, "end": round(end_pct, 2), "filterMode": "none"},
            _echart_slider_datazoom(pal, x_axis_index=0, start=0, end=round(end_pct, 2), height=18, bottom=6),
        ],
        "xAxis": echart_value_axis(
            pal,
            name="Time Since Trigger (ms)",
            min_val=0,
            max_val=round(full_x, 1),
            show_grid=True,
            show_axis_line=True,
            name_location="middle",
            name_gap=22,
        ),
        "yAxis": echart_value_axis(
            pal,
            name="Normalized Response (%)" if is_norm else "Raw Photodiode ADC",
            min_val=y_lo,
            max_val=y_hi,
            show_grid=True,
            show_axis_line=True,
        ),
        "series": series,
    }


def build_compare_waveform_strip_option(
    wf_item: dict[str, Any],
    pal: dict[str, Any],
    *,
    x_max_ms: float,
    normalized: bool = True,
    is_bottom: bool = False,
) -> dict[str, Any]:
    """Build one publication-style stacked waveform strip sharing a common X axis across tray items."""
    fs = _fonts(pal)
    wf_colors = waveform_trace_palette(dark_mode=bool(pal.get("is_dark", True)))
    clr = _contrast_series_color(str(wf_item.get("color") or pal["accent"]), pal)
    series: list[dict[str, Any]] = []

    raw_list = wf_item.get("raw_traces") or []
    raw_op = 0.16 if len(raw_list) >= 35 else 0.25
    for idx, rt in enumerate(raw_list):
        pts = rt.get("points") or []
        if not pts:
            continue
        series.append(
            {
                "name": f"_r{idx}",
                "type": "line",
                "data": pts,
                "showSymbol": False,
                "silent": True,
                "animation": False,
                "lineStyle": {
                    "color": wf_colors["flagged"] if rt.get("is_fault") else clr,
                    "width": 1.0,
                    "opacity": 0.55 if rt.get("is_fault") else raw_op,
                },
                "z": 3,
            }
        )

    series.append(
        {
            "name": str(wf_item["label"]),
            "type": "line",
            "data": wf_item.get("mean_curve") or [],
            "showSymbol": False,
            "silent": True,
            "animation": False,
            "lineStyle": {"color": wf_colors["selected"], "width": 2.0, "opacity": 0.92},
            "z": 10,
        }
    )

    mark_lines: list[dict[str, Any]] = []
    if normalized:
        mark_lines.append(
            {"yAxis": 50, "lineStyle": {"type": "dotted", "color": wf_colors["threshold_guide"], "width": 1.0}, "label": {"show": False}}
        )
    stock_ms = wf_item.get("mean_stock_ms")
    cent_ms = wf_item.get("mean_centroid_ms")
    cent_right = stock_ms is not None and cent_ms is not None and float(cent_ms) >= float(stock_ms)
    if stock_ms is not None:
        mark_lines.append(
            {
                "xAxis": round(float(stock_ms), 3),
                "lineStyle": {"type": "dashed", "color": wf_colors["stock_line"], "width": 1.6},
                "label": {
                    "show": True,
                    "position": "end",
                    "distance": 3,
                    "align": "right" if cent_right else "left",
                    "formatter": f"Stock {float(stock_ms):.1f}",
                    "color": wf_colors["stock_line"],
                    "fontFamily": MONO_FONT,
                    "fontSize": max(9, fs["mark_label"] - 1),
                },
            }
        )
    if cent_ms is not None:
        mark_lines.append(
            {
                "xAxis": round(float(cent_ms), 3),
                "lineStyle": {"type": "solid", "color": wf_colors["t50_line"], "width": 2.0},
                "label": {
                    "show": True,
                    "position": "end",
                    "distance": 3,
                    "align": "left" if cent_right else "right",
                    "formatter": f"Centroid {float(cent_ms):.1f} ms",
                    "color": wf_colors["t50_line"],
                    "fontFamily": MONO_FONT,
                    "fontWeight": 700,
                    "fontSize": fs["mark_label"],
                },
            }
        )

    series.append(
        {
            "name": "_g",
            "type": "line",
            "data": [],
            "silent": True,
            "animation": False,
            "markLine": {"silent": True, "symbol": "none", "animation": False, "data": mark_lines},
            "z": 15,
        }
    )

    x_axis = echart_value_axis(
        pal,
        name="Time Since Trigger (ms)" if is_bottom else "",
        min_val=0,
        max_val=round(max(20.0, float(x_max_ms)), 1),
        show_grid=True,
        show_axis_line=True,
        name_location="middle",
        name_gap=20,
    )
    if not is_bottom:
        x_axis["axisLabel"]["show"] = False

    y_axis = echart_value_axis(
        pal,
        min_val=-8 if normalized else None,
        max_val=112 if normalized else None,
        scale=not normalized,
        show_grid=True,
        show_axis_line=True,
    )
    if normalized:
        y_axis["interval"] = 50

    return {
        "backgroundColor": pal["surface"],
        "textStyle": {"fontFamily": SANS_FONT},
        "animation": False,
        "grid": {"left": 48, "right": 18, "top": 24, "bottom": 34 if is_bottom else 10},
        "xAxis": x_axis,
        "yAxis": y_axis,
        "series": series,
    }
