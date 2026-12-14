from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ui.theme import get_chart_palette


MONO_FONT = "JetBrains Mono, Consolas, monospace"


def echart_palette(dark: bool = True) -> dict[str, Any]:
    """Return the standardized theme palette for ECharts views."""
    return get_chart_palette(dark=dark)


def echart_tooltip(
    pal: dict[str, Any],
    *,
    trigger: str = "item",
    formatter_js: str | None = None,
    axis_pointer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tip: dict[str, Any] = {
        "trigger": trigger,
        "backgroundColor": pal["bg"],
        "borderColor": pal["grid"],
        "borderWidth": 1,
        "textStyle": {"color": pal["text"], "fontSize": 12},
    }
    if axis_pointer:
        tip["axisPointer"] = axis_pointer
    if formatter_js:
        tip[":formatter"] = formatter_js
    return tip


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
    name_font_size: float = 12,
) -> dict[str, Any]:
    axis: dict[str, Any] = {
        "type": "value",
        "axisLabel": {
            "color": pal["text_muted"],
            "fontFamily": MONO_FONT,
            "fontSize": 12,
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
        axis["nameTextStyle"] = {"color": pal["text_muted"], "fontSize": name_font_size}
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
    label_cfg: dict[str, Any] = {
        "color": pal["text_muted"] if text_muted else pal["text"],
        "fontSize": 12,
    }
    if mono:
        label_cfg["fontFamily"] = MONO_FONT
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
    all_vals = [float(v) for v in values] + [float(v) for v in extra_vals]
    y_lo = min(all_vals) if all_vals else 0.0
    y_hi = max(all_vals) if all_vals else 10.0
    span = max(2.0, y_hi - y_lo)
    return round(max(0.0, y_lo - span * pad_lo), 1), round(y_hi + span * pad_hi, 1)


def build_sd_reference_overlays(
    pal: dict[str, Any],
    *,
    median: float | None = None,
    mean: float | None = None,
    stddev: float | None = None,
    upper_fence: float | None = None,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], list[float]]:
    """Build ECharts markLine and markArea overlays for Median, ±1 SD band, and optional outlier fence.

    Returns (mark_lines, mark_areas, ref_y_vals) where ref_y_vals contains the reference y-levels
    that should be enclosed by the y-axis bounds (excluding the optional upper outlier fence).
    """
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
                    "fontSize": 11.5,
                },
            }
        )

    if mean is not None and stddev is not None and float(stddev) > 0:
        sd_plus = float(mean) + float(stddev)
        sd_minus = max(0.0, float(mean) - float(stddev))
        ref_y_vals.extend([sd_plus, sd_minus])
        sd_bg = "rgba(33, 150, 243, 0.07)" if pal["is_dark"] else "rgba(25, 118, 210, 0.06)"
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
                    "fontSize": 11,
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
                    "fontSize": 11,
                },
            }
        )

    if upper_fence is not None:
        fence_f = float(upper_fence)
        mark_lines.append(
            {
                "yAxis": round(fence_f, 2),
                "lineStyle": {"type": "dotted", "color": pal["warning"], "width": 1.2},
                "label": {
                    "position": "insideEndTop",
                    "formatter": f"Outlier > {fence_f:.1f} ms",
                    "color": pal["warning"],
                    "fontFamily": MONO_FONT,
                    "fontSize": 11,
                },
            }
        )

    return mark_lines, mark_areas, ref_y_vals
