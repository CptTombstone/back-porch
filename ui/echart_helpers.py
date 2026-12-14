from __future__ import annotations

from collections.abc import Iterable
import math
from typing import Any

from analysis.pareto import compute_pareto_frontier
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


def _contrast_series_color(color: str, pal: dict[str, Any]) -> str:
    """Keep vivid LSFG yellow legible on light backgrounds without altering dark mode."""
    if not pal.get("is_dark", True) and str(color).strip().upper() == "#FFFF00":
        return "#B5A400"
    return color


def build_group_range_option(
    cases_rev: list[dict[str, Any]],
    labels: list[str],
    pal: dict[str, Any],
    colors: list[str],
) -> dict[str, Any]:
    """Build an ECharts horizontal distribution range plot option for Level 1 (Group).

    Draws Min–Max whiskers, P5–P95 range bars, a vertical Median tick, and a Geomean
    diamond marker for each measured case in ``cases_rev``.
    """
    range_data: list[dict[str, Any]] = []
    gm_data: list[dict[str, Any]] = []
    max_upper = 10.0

    for idx, c in enumerate(cases_rev):
        st = c["stats"]
        gm = float(st["geomean"])
        med = float(st["median"]) if st.get("median") is not None else gm
        v_min = float(st["min"]) if st.get("min") is not None else gm
        v_max = float(st["max"]) if st.get("max") is not None else gm
        p5 = float(st["p5"]) if st.get("p5") is not None else v_min
        p95 = float(st["p95"]) if st.get("p95") is not None else v_max
        sd = float(st.get("stddev") or 0.0)
        max_upper = max(max_upper, v_max)

        vis_clr = _contrast_series_color(colors[idx], pal)
        cid = int(c["id"])
        lbl = labels[idx]

        range_data.append(
            {
                "value": [
                    idx,
                    round(v_min, 2),
                    round(p5, 2),
                    round(med, 2),
                    round(p95, 2),
                    round(v_max, 2),
                    round(gm, 2),
                    round(sd, 2),
                ],
                "caseId": cid,
                "label": lbl,
                "itemStyle": {"color": vis_clr},
            }
        )
        gm_data.append(
            {
                "value": [round(gm, 2), idx],
                "caseId": cid,
                "label": lbl,
                "geomean": round(gm, 2),
                "median": round(med, 2),
                "p5": round(p5, 2),
                "p95": round(p95, 2),
                "min": round(v_min, 2),
                "max": round(v_max, 2),
                "sd": round(sd, 2),
                "itemStyle": {
                    "color": vis_clr,
                    "borderColor": pal["surface"],
                    "borderWidth": 1.5,
                },
            }
        )

    if max_upper >= 10.0:
        x_max = float(math.ceil((max_upper * 1.06) / 5.0) * 5.0)
    else:
        x_max = round(max(max_upper * 1.15, 1.0), 1)

    fill_opacity = 0.30 if pal.get("is_dark", True) else 0.24
    render_range_js = (
        "function(params, api) {"
        "  const yIdx = api.value(0);"
        "  const pMin = api.coord([api.value(1), yIdx]);"
        "  const p5   = api.coord([api.value(2), yIdx]);"
        "  const pMed = api.coord([api.value(3), yIdx]);"
        "  const p95  = api.coord([api.value(4), yIdx]);"
        "  const pMax = api.coord([api.value(5), yIdx]);"
        "  const gm   = Number(api.value(6)).toFixed(2);"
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
        "        text: gm + ' ms', x: pMax[0] + 8, y: pMax[1],"
        f"        fill: '{pal['text']}',"
        "        font: '600 12px JetBrains Mono, Consolas, monospace',"
        "        textVerticalAlign: 'middle', textAlign: 'left'"
        "    } }"
        "  ] };"
        "}"
    )

    tooltip_js = (
        "function(params) {"
        "  const arr = Array.isArray(params) ? params : [params];"
        "  const gmItem = arr.find(function(x) { return x && x.seriesName === 'Geomean'; }) || arr[0];"
        "  const d = (gmItem && gmItem.data) || {};"
        "  if (d.geomean === undefined) return '';"
        "  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:12px;line-height:1.45\">'"
        "    + '<b>' + (d.label || '') + '</b><br/>'"
        "    + 'Geomean: <b>' + Number(d.geomean).toFixed(2) + ' ms</b> (±' + Number(d.sd || 0).toFixed(2) + ')<br/>'"
        "    + 'Median:&nbsp; ' + Number(d.median).toFixed(2) + ' ms<br/>'"
        "    + 'P5–P95:&nbsp; ' + Number(d.p5).toFixed(2) + ' – ' + Number(d.p95).toFixed(2) + ' ms<br/>'"
        "    + 'Min–Max: ' + Number(d.min).toFixed(2) + ' – ' + Number(d.max).toFixed(2) + ' ms<br/>'"
        f"    + '<span style=\"color:{pal['text_muted']}\">Click row to inspect case</span></div>';"
        "}"
    )

    return {
        "backgroundColor": pal["surface"],
        "animationDuration": 180,
        "grid": {"left": 225, "right": 98, "top": 24, "bottom": 34},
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
                    "text": "│—│ Min–Max   ▬ P5–P95   ┃ Median   ◆ Geomean",
                    "fill": pal["text_muted"],
                    "font": "500 11px Segoe UI, Inter, sans-serif",
                },
            }
        ],
        "xAxis": echart_value_axis(
            pal,
            name="End-to-End Latency (ms) — lower is better",
            min_val=0,
            max_val=x_max,
            show_grid=True,
            show_axis_line=True,
            name_location="middle",
            name_gap=22,
        ),
        "yAxis": echart_category_axis(
            pal,
            labels,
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
                "name": "Geomean",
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

    tooltip_js = (
        "function(p) {"
        "  const d = p.data || {};"
        "  if (!d.caseId) return '';"
        "  const fpsTxt = (d.fps !== null && d.fps !== undefined) ? (Number(d.fps).toFixed(1) + ' FPS') : '—';"
        "  const pwrTxt = (d.gpuPowerW !== null && d.gpuPowerW !== undefined) ? (Number(d.gpuPowerW).toFixed(0) + ' W') : '—';"
        f"  const statusHtml = d.isPareto"
        f"    ? '<span style=\"color:{pal['positive']};font-weight:600\">★ Pareto Optimal</span>'"
        f"    : '<span style=\"color:{pal['warning']}\">Dominated by #' + d.dominatedById + '</span>';"
        "  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:12px;line-height:1.45\">'"
        "    + '<b>' + (d.shortLabel || '') + '</b><br/>'"
        "    + 'Geomean: <b>' + Number(d.geomean).toFixed(2) + ' ms</b> (±' + Number(d.sd || 0).toFixed(2) + ')<br/>'"
        "    + 'P95:&nbsp;&nbsp;&nbsp;&nbsp; ' + Number(d.p95).toFixed(2) + ' ms<br/>'"
        "    + 'FPS:&nbsp;&nbsp;&nbsp;&nbsp; ' + fpsTxt + ' · GPU: ' + pwrTxt + '<br/>'"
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
            "font": "600 11.5px Segoe UI, Inter, sans-serif",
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
                "fontSize": 11.5,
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
