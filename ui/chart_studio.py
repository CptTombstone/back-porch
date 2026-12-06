from __future__ import annotations

import io
import re
import textwrap
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from nicegui import ui

from stats import compute_project_omnibus
from ui.charts import _get_common_project_props
from ui.helpers import (
    bar_color_for_case,
    fg_title,
    fmt_p,
    format_fg_version_tag,
    parse_extra,
)


METRIC_SPECS: dict[str, dict[str, Any]] = {
    "geomean": {
        "label": "Latency · Geomean (ms)",
        "short": "Geomean",
        "axis": "milliseconds · lower is better",
        "v_axis": "Milliseconds — lower is better",
        "fmt": "{:.2f}",
        "suffix": " ms",
        "is_latency": True,
        "lower_better": True,
    },
    "mean": {
        "label": "Latency · Mean (ms)",
        "short": "Mean",
        "axis": "milliseconds · lower is better",
        "v_axis": "Milliseconds — lower is better",
        "fmt": "{:.2f}",
        "suffix": " ms",
        "is_latency": True,
        "lower_better": True,
    },
    "median": {
        "label": "Latency · Median (ms)",
        "short": "Median",
        "axis": "milliseconds · lower is better",
        "v_axis": "Milliseconds — lower is better",
        "fmt": "{:.2f}",
        "suffix": " ms",
        "is_latency": True,
        "lower_better": True,
    },
    "gpu_power_w": {
        "label": "GPU Power (W)",
        "short": "GPU Power",
        "axis": "GPU Power (W) · lower is better",
        "v_axis": "GPU Power (W) — lower is better",
        "fmt": "{:.0f}",
        "suffix": " W",
        "is_latency": False,
        "lower_better": True,
    },
    "gpu_load_pct": {
        "label": "GPU Load (%)",
        "short": "GPU Load",
        "axis": "GPU Load (%) · lower is better",
        "v_axis": "GPU Load (%) — lower is better",
        "fmt": "{:.1f}",
        "suffix": "%",
        "is_latency": False,
        "lower_better": True,
    },
    "gpu_busy_pct": {
        "label": "GPU Busy (%)",
        "short": "GPU Busy",
        "axis": "GPU Busy (%) · lower is better",
        "v_axis": "GPU Busy (%) — lower is better",
        "fmt": "{:.1f}",
        "suffix": "%",
        "is_latency": False,
        "lower_better": True,
    },
    "presented_fps": {
        "label": "Presented FPS",
        "short": "Presented FPS",
        "axis": "Presented FPS · higher is better",
        "v_axis": "Presented FPS — higher is better",
        "fmt": "{:.1f}",
        "suffix": " FPS",
        "is_latency": False,
        "lower_better": False,
    },
    "displayed_fps": {
        "label": "Displayed FPS",
        "short": "Displayed FPS",
        "axis": "Displayed FPS · higher is better",
        "v_axis": "Displayed FPS — higher is better",
        "fmt": "{:.1f}",
        "suffix": " FPS",
        "is_latency": False,
        "lower_better": False,
    },
}

TELEMETRY_KEYS = (
    "gpu_power_w",
    "gpu_load_pct",
    "gpu_busy_pct",
    "presented_fps",
    "displayed_fps",
)


def _extract_metric(tc: dict[str, Any], metric: str) -> float | None:
    if metric in ("geomean", "mean", "median"):
        val = tc["stats"].get(metric)
        if val is None:
            val = tc["stats"].get("geomean") or tc["stats"].get("median")
        return float(val) if val is not None else None
    if metric == "gpu_power_w":
        v = tc.get("avg_gpu_power_w")
        return float(v) if v is not None and float(v) > 0 else None
    if metric == "gpu_load_pct":
        v = tc.get("avg_gpu_load_pct")
        return float(v) if v is not None else None
    if metric == "gpu_busy_pct":
        v = tc.get("avg_gpu_busy_pct")
        if v is not None:
            return float(v)
        active = tc.get("avg_gpu_active_ms")
        pres = tc.get("avg_present_ms")
        if active and pres and float(pres) > 0:
            return (float(active) / float(pres)) * 100.0
        return None
    if metric == "presented_fps":
        ms = tc.get("avg_present_ms")
        return (1000.0 / float(ms)) if ms and float(ms) > 0 else None
    if metric == "displayed_fps":
        ms = tc.get("avg_disp_ms")
        return (1000.0 / float(ms)) if ms and float(ms) > 0 else None
    return None


def _format_metric(val: float | None, metric: str, with_suffix: bool = True) -> str:
    if val is None:
        return "no CFX"
    spec = METRIC_SPECS[metric]
    txt = spec["fmt"].format(val)
    return f"{txt}{spec['suffix']}" if with_suffix else txt


def _fg_factor_token(tc: dict[str, Any]) -> str | None:
    if not tc.get("fg_technology"):
        return None
    mode = tc.get("fg_mode")
    if mode == "FIXED" and tc.get("fg_multiplier"):
        return f"X{float(tc['fg_multiplier']):g}"
    if mode == "ADAPTIVE" and tc.get("fg_target_fps"):
        return f"Adaptive {tc['fg_target_fps']}"
    return mode or None


def _case_facets(tc: dict[str, Any]) -> dict[str, str]:
    """Extract filterable condition facets from a test case."""
    ex = parse_extra(tc.get("fg_extra_params"))
    facets: dict[str, str] = {
        "app": str(tc.get("tested_app") or "Unknown"),
    }
    if tc.get("fg_technology"):
        tech = str(tc["fg_technology"])
        is_lsfg = tech.strip().upper() == "LSFG"
        facets["fg_tech"] = tech
        if tc.get("fg_app_version"):
            v = str(tc["fg_app_version"]).strip()
            facets["app_version"] = f"LS {v}" if is_lsfg else v
        if tc.get("fg_model_version"):
            v = str(tc["fg_model_version"]).strip()
            facets["model_version"] = f"LSFG {v}" if is_lsfg else v
        factor = _fg_factor_token(tc)
        if factor:
            facets["factor"] = factor
        if ex.get("capture_api"):
            facets["capture_api"] = str(ex["capture_api"]).upper()
        if ex.get("queue_target") not in (None, ""):
            facets["queue_target"] = f"QT={ex['queue_target']}"
    return facets


def _get_common_fg_props(
    cases: list[dict[str, Any]],
) -> tuple[set[str], list[str]]:
    """Identify FG properties shared across all non-baseline cases to hoist into the subtitle."""
    fg_cases = [c for c in cases if c.get("fg_technology")]
    if not fg_cases:
        return set(), []

    def _app_ver(tc: dict[str, Any]) -> str | None:
        v = tc.get("fg_app_version")
        if not v:
            return None
        v_str = str(v).strip()
        is_lsfg = str(tc.get("fg_technology") or "").strip().upper() == "LSFG"
        return f"LS {v_str}" if is_lsfg else v_str

    def _model_ver(tc: dict[str, Any]) -> str | None:
        v = tc.get("fg_model_version")
        if not v:
            return None
        v_str = str(v).strip()
        is_lsfg = str(tc.get("fg_technology") or "").strip().upper() == "LSFG"
        return f"LSFG {v_str}" if is_lsfg else v_str

    def _capture_api(tc: dict[str, Any]) -> str | None:
        ex = parse_extra(tc.get("fg_extra_params"))
        return str(ex["capture_api"]).upper() if ex.get("capture_api") else None

    def _queue_target(tc: dict[str, Any]) -> str | None:
        ex = parse_extra(tc.get("fg_extra_params"))
        return f"QT={ex['queue_target']}" if ex.get("queue_target") not in (None, "") else None

    def _flow_scale(tc: dict[str, Any]) -> str | None:
        ex = parse_extra(tc.get("fg_extra_params"))
        return f"FS={ex['flow_scale']}%" if ex.get("flow_scale") not in (None, "") else None

    specs = [
        ("fg_app_version", "App Ver", _app_ver),
        ("fg_model_version", "Model", _model_ver),
        ("fg_quality_preset", "Preset", lambda tc: str(tc["fg_quality_preset"]) if tc.get("fg_quality_preset") else None),
        ("fg_capture_api", "Capture", _capture_api),
        ("fg_queue_target", None, _queue_target),
        ("fg_flow_scale", None, _flow_scale),
    ]

    common_set: set[str] = set()
    pills: list[str] = []

    for key, label, getter in specs:
        vals = [getter(tc) for tc in fg_cases]
        non_null = [v for v in vals if v is not None]
        if len(non_null) == len(fg_cases) and len(set(non_null)) == 1:
            val = non_null[0]
            common_set.add(key)
            pills.append(f"{label}: {val}" if label else val)

    return common_set, pills


def _get_combined_common_props(
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
) -> tuple[set[str], list[str]]:
    """Combine project-wide common properties with FG-only common properties."""
    proj_set, proj_pills = _get_common_project_props(cases, ref_data)
    fg_set, fg_pills = _get_common_fg_props(cases)
    return proj_set | fg_set, proj_pills + fg_pills


def _case_label_lines(tc: dict[str, Any], common_set: set[str]) -> list[str]:
    """Build concise multi-line label for a test case using only varying properties."""
    lines = [fg_title(tc)]

    app_ver = None if "fg_app_version" in common_set else tc.get("fg_app_version")
    model_ver = None if "fg_model_version" in common_set else tc.get("fg_model_version")
    ver = format_fg_version_tag(tc.get("fg_technology"), app_ver, model_ver)
    if ver:
        lines.append(ver)
    if "fg_quality_preset" not in common_set and tc.get("fg_quality_preset"):
        lines.append(str(tc["fg_quality_preset"]))

    ex = parse_extra(tc.get("fg_extra_params"))
    ex_bits = []
    if "fg_capture_api" not in common_set and ex.get("capture_api"):
        ex_bits.append(str(ex["capture_api"]).upper())
    if "fg_queue_target" not in common_set and ex.get("queue_target") not in (None, ""):
        ex_bits.append(f"QT={ex['queue_target']}")
    if "fg_flow_scale" not in common_set and ex.get("flow_scale") not in (None, ""):
        ex_bits.append(f"FS={ex['flow_scale']}%")
    if ex_bits:
        lines.append(" · ".join(ex_bits))

    ms = tc.get("avg_disp_ms") or tc.get("avg_present_ms")
    if ms and ms > 0:
        lines.append(f"{round(1000.0 / ms)} FPS")

    if "lat_tech" not in common_set and tc.get("tested_latency_reduction_tech"):
        lines.append(str(tc["tested_latency_reduction_tech"]))
    if "cap" not in common_set and tc.get("tested_framerate_cap") and tc["tested_framerate_cap"] > 0:
        prov = tc.get("tested_framerate_cap_provider")
        lines.append(f"Cap {tc['tested_framerate_cap']}" + (f" ({prov})" if prov else ""))
    if "tested_app" not in common_set:
        lines.append(str(tc["tested_app"]))

    return lines


def _resolve_label(
    tc: dict[str, Any],
    common_set: set[str],
    custom_labels: dict[int, str],
) -> str:
    override = custom_labels.get(tc["id"])
    if override is not None and override.strip():
        return override.strip()
    return "\n".join(_case_label_lines(tc, common_set))


def _is_dark_hex(hex_color: str) -> bool:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return False
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return luminance < 140


def _wrap_subtitle(subtitle: str, width: int = 92) -> str:
    if not subtitle:
        return ""
    return "\n".join(textwrap.fill(line, width=width) for line in subtitle.splitlines())


def _bar_colors(
    cases: list[dict[str, Any]],
    bar_style: str,
    custom_colors: dict[int, str],
) -> tuple[list[str], list[str], list[float]]:
    if bar_style == "gray_fg_border":
        face_colors = ["#8c8c8c" for _ in cases]
        edge_colors = [
            "#facc15" if tc.get("fg_technology") else "#d4d4d8" for tc in cases
        ]
        line_widths = [2.2 if tc.get("fg_technology") else 1.0 for tc in cases]
    elif bar_style == "custom":
        face_colors = [
            custom_colors.get(tc["id"], bar_color_for_case(tc)) for tc in cases
        ]
        edge_colors = ["#ffffff" for _ in cases]
        line_widths = [0.8 for _ in cases]
    else:
        face_colors = [bar_color_for_case(tc) for tc in cases]
        edge_colors = ["#ffffff" for _ in cases]
        line_widths = [0.8 for _ in cases]
    return face_colors, edge_colors, line_widths


def _draw_subtitle_pills(
    fig: Figure,
    pills: list[str | tuple[str, dict[str, str]]],
) -> float:
    """Draw left-aligned, exact-width pill badges below suptitle and return top rect."""
    if not pills:
        return 0.92

    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    renderer = fig.canvas.get_renderer()

    fig_w, fig_h = fig.get_size_inches()
    left_in = 0.35
    right_limit_in = fig_w - 0.35
    fontsize = 8.0
    pad_frac = 0.26
    bbox_pad_in = 2.0 * (pad_frac * fontsize / 72.0)
    gap_in = 0.10

    default_style = {"fc": "#1e293b", "ec": "#475569", "color": "#cbd5e1"}

    row_step = 0.27 / fig_h
    start_y = 0.905
    x_in = left_in
    row_idx = 0

    for item in pills:
        if isinstance(item, tuple):
            text, style = item
        else:
            text, style = item, default_style

        y_frac = start_y - row_idx * row_step
        t = fig.text(
            x_in / fig_w,
            y_frac,
            text,
            ha="left",
            va="center",
            color=style["color"],
            fontsize=fontsize,
            family="monospace",
            bbox=dict(
                boxstyle=f"round,pad={pad_frac},rounding_size=0.20",
                fc=style["fc"],
                ec=style["ec"],
                lw=0.9,
            ),
        )

        text_w_in = t.get_window_extent(renderer=renderer).width / fig.dpi
        pill_w_in = text_w_in + bbox_pad_in

        if x_in > left_in and (x_in + pill_w_in) > right_limit_in:
            row_idx += 1
            x_in = left_in
            t.set_position((x_in / fig_w, start_y - row_idx * row_step))

        x_in += pill_w_in + gap_in

    total_rows = row_idx + 1
    return max(0.72, start_y - total_rows * row_step + 0.01)


def _draw_empty_message(fig: Figure, title: str, message: str) -> None:
    fig.clear()
    fig.patch.set_facecolor("#2b2b2b")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#333333")
    ax.text(0.5, 0.5, message, ha="center", va="center", color="#cbd5e1", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.95)


def _draw_horizontal_bars(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    metric: str,
    bar_style: str,
    custom_labels: dict[int, str],
    custom_colors: dict[int, str],
    title: str,
    subtitle: str,
    subtitle_mode: str,
    auto_pills: list[str | tuple[str, dict[str, str]]],
) -> None:
    spec = METRIC_SPECS[metric]
    is_lat = spec["is_latency"]

    plottable = [(tc, _extract_metric(tc, metric)) for tc in cases]
    plottable = [(tc, v) for tc, v in plottable if v is not None]
    if not plottable:
        _draw_empty_message(fig, title, f"No selected cases have {spec['label']} data.")
        return

    plot_cases = [tc for tc, _ in plottable]
    vals = [float(v) for _, v in plottable]
    sds = [float(tc["stats"].get("stddev") or 0.0) if is_lat else 0.0 for tc in plot_cases]

    fig.clear()
    fig.patch.set_facecolor("#2b2b2b")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#333333")

    y_pos = np.arange(len(plot_cases))
    labels = [_resolve_label(tc, common_set, custom_labels) for tc in plot_cases]
    face_colors, edge_colors, line_widths = _bar_colors(plot_cases, bar_style, custom_colors)

    bars = ax.barh(
        y_pos,
        vals,
        height=0.58,
        color=face_colors,
        edgecolor=edge_colors,
        linewidth=line_widths,
        zorder=3,
    )

    if is_lat:
        ax.errorbar(
            vals,
            y_pos,
            xerr=sds,
            fmt="none",
            ecolor="#dc2626",
            elinewidth=1.8,
            capsize=4,
            capthick=1.6,
            zorder=4,
        )

    max_x = max((v + s for v, s in zip(vals, sds)), default=10.0) * 1.15
    if metric in ("gpu_load_pct", "gpu_busy_pct"):
        max_x = max(105.0, max_x)
    ax.set_xlim(0, max_x)

    for bar, val, sd, fc in zip(bars, vals, sds, face_colors):
        inside_x = val - sd - max_x * 0.015
        if inside_x >= max_x * 0.12:
            text_x = inside_x
            ha = "right"
            text_color = "#ffffff" if _is_dark_hex(fc) else "#111827"
        else:
            text_x = val + sd + max_x * 0.015
            ha = "left"
            text_color = "#f8fafc"
        val_text = _format_metric(val, metric, with_suffix=not is_lat)
        ax.text(
            text_x,
            bar.get_y() + bar.get_height() / 2.0,
            val_text,
            va="center",
            ha=ha,
            color=text_color,
            fontsize=10,
            fontweight="bold",
            zorder=5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color="#e5e7eb", fontsize=9)
    ax.invert_yaxis()

    ax.xaxis.grid(True, color="#525252", linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors="#d4d4d8", labelsize=9)
    ax.tick_params(axis="y", length=0, pad=8)

    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#a3a3a3")

    ax.set_xlabel(spec["axis"].replace(" · ", "\n"), color="#d4d4d8", fontsize=9.5, labelpad=8)

    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)
    if subtitle_mode == "auto":
        top_rect = _draw_subtitle_pills(fig, auto_pills)
    else:
        if subtitle:
            ax.set_title(_wrap_subtitle(subtitle), color="#cbd5e1", fontsize=9.2, pad=12)
        top_rect = 0.92

    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect))


def _draw_vertical_bars(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    metric: str,
    overlay_metric: str,
    connect_overlay: bool,
    bar_style: str,
    custom_labels: dict[int, str],
    custom_colors: dict[int, str],
    title: str,
    subtitle: str,
    subtitle_mode: str,
    auto_pills: list[str | tuple[str, dict[str, str]]],
) -> None:
    spec = METRIC_SPECS[metric]
    is_lat = spec["is_latency"]

    plottable = [(tc, _extract_metric(tc, metric)) for tc in cases]
    plottable = [(tc, v) for tc, v in plottable if v is not None]
    if not plottable:
        _draw_empty_message(fig, title, f"No selected cases have {spec['label']} data.")
        return

    plot_cases = [tc for tc, _ in plottable]
    vals = [float(v) for _, v in plottable]
    sds = [float(tc["stats"].get("stddev") or 0.0) if is_lat else 0.0 for tc in plot_cases]

    fig.clear()
    fig.patch.set_facecolor("#2b2b2b")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#333333")

    x_pos = np.arange(len(plot_cases))
    labels = [_resolve_label(tc, common_set, custom_labels) for tc in plot_cases]
    face_colors, edge_colors, line_widths = _bar_colors(plot_cases, bar_style, custom_colors)

    bars = ax.bar(
        x_pos,
        vals,
        width=0.52,
        color=face_colors,
        edgecolor=edge_colors,
        linewidth=line_widths,
        zorder=3,
    )

    if is_lat:
        ax.errorbar(
            x_pos,
            vals,
            yerr=sds,
            fmt="none",
            ecolor="#dc2626",
            elinewidth=1.8,
            capsize=4,
            capthick=1.6,
            zorder=4,
        )

    max_y = max((v + s for v, s in zip(vals, sds)), default=10.0) * 1.18
    if metric in ("gpu_load_pct", "gpu_busy_pct"):
        max_y = max(110.0, max_y)
    ax.set_ylim(0, max_y)
    ax.set_xlim(-0.6, max(len(plot_cases) - 0.4, 0.6))

    # Place bar value labels near the base inside each bar (or above if bar is very short)
    for bar, val, sd, fc in zip(bars, vals, sds, face_colors):
        cx = bar.get_x() + bar.get_width() / 2.0
        val_text = _format_metric(val, metric, with_suffix=True)
        if val >= max_y * 0.14:
            text_y = max_y * 0.035
            va = "bottom"
            text_color = "#ffffff" if _is_dark_hex(fc) else "#111827"
        else:
            text_y = val + sd + max_y * 0.025
            va = "bottom"
            text_color = "#f8fafc"
        ax.text(
            cx,
            text_y,
            val_text,
            ha="center",
            va=va,
            color=text_color,
            fontsize=9.5,
            fontweight="bold",
            zorder=5,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, color="#e5e7eb", fontsize=8.5)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", colors="#d4d4d8", labelsize=9)

    ax.yaxis.grid(True, color="#525252", linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#d4d4d8")
    ax.set_ylabel(spec["v_axis"], color="#d4d4d8", fontsize=9.5, labelpad=8)

    # Optional Secondary Overlay Axis
    if overlay_metric and overlay_metric != "none" and overlay_metric in METRIC_SPECS:
        ov_spec = METRIC_SPECS[overlay_metric]
        ov_points = [
            (i, _extract_metric(tc, overlay_metric))
            for i, tc in enumerate(plot_cases)
        ]
        ov_valid = [(i, float(v)) for i, v in ov_points if v is not None]

        if ov_valid:
            ax2 = ax.twinx()
            ax2.set_facecolor("none")
            ov_xs = [i for i, _ in ov_valid]
            ov_ys = [v for _, v in ov_valid]

            ov_max = max(ov_ys, default=10.0) * 1.22
            if overlay_metric in ("gpu_load_pct", "gpu_busy_pct"):
                ov_max = max(112.0, ov_max)
            ax2.set_ylim(0, ov_max)

            line_style = "-" if connect_overlay else "none"
            ax2.plot(
                ov_xs,
                ov_ys,
                color="#f97316",
                linestyle=line_style,
                linewidth=2.4,
                marker="^",
                markersize=8.5,
                markerfacecolor="#f97316",
                markeredgecolor="#fff7ed",
                markeredgewidth=0.9,
                label=ov_spec["label"],
                zorder=6,
            )

            for xi, yi in ov_valid:
                ax2.annotate(
                    _format_metric(yi, overlay_metric, with_suffix=True),
                    (xi, yi),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color="#fff7ed",
                    fontsize=9,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.20", fc="#2b2b2b", ec="#f97316", lw=0.9, alpha=0.88),
                    zorder=7,
                )

            ax2.tick_params(axis="y", colors="#fed7aa", labelsize=9)
            ax2.spines["top"].set_visible(False)
            ax2.spines["left"].set_visible(False)
            ax2.spines["bottom"].set_visible(False)
            ax2.spines["right"].set_color("#f97316")
            ax2.spines["right"].set_alpha(0.6)
            ax2.set_ylabel(ov_spec["v_axis"], color="#fed7aa", fontsize=9.5, labelpad=10)
            ax2.legend(
                loc="upper left",
                frameon=True,
                facecolor="#2b2b2b",
                edgecolor="#525252",
                labelcolor="#f8fafc",
                fontsize=8.5,
            )

    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)
    if subtitle_mode == "auto":
        top_rect = _draw_subtitle_pills(fig, auto_pills)
    else:
        if subtitle:
            ax.set_title(_wrap_subtitle(subtitle), color="#cbd5e1", fontsize=9.2, pad=12)
        top_rect = 0.92

    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect))


def _draw_battlenonsense_range(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    metric: str,
    custom_labels: dict[int, str],
    title: str,
    subtitle: str,
    subtitle_mode: str,
    auto_pills: list[str | tuple[str, dict[str, str]]],
) -> None:
    lat_metric = metric if metric in ("geomean", "mean", "median") else "geomean"

    fig.clear()
    fig.patch.set_facecolor("#2f3337")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#3a3f44")

    x_pos = np.arange(len(cases))
    avgs = [float(_extract_metric(tc, lat_metric) or 0.0) for tc in cases]
    sds = [float(tc["stats"].get("stddev") or 0.0) for tc in cases]
    mins = [
        float(tc["stats"]["min"]) if tc["stats"].get("min") is not None else max(0.0, a - s)
        for tc, a, s in zip(cases, avgs, sds)
    ]
    maxs = [
        float(tc["stats"]["max"]) if tc["stats"].get("max") is not None else a + s
        for tc, a, s in zip(cases, avgs, sds)
    ]

    ax.vlines(x_pos, mins, maxs, colors="#9ca3af", linestyles="--", linewidth=1.2, zorder=2)
    ax.scatter(x_pos, mins, color="#22c55e", s=34, zorder=4)
    ax.scatter(x_pos, maxs, color="#ef4444", s=34, zorder=4)
    ax.scatter(x_pos, avgs, color="#22d3ee", marker="D", s=46, zorder=5)

    plus_sd = [a + s for a, s in zip(avgs, sds)]
    minus_sd = [max(0.0, a - s) for a, s in zip(avgs, sds)]
    ax.scatter(x_pos, plus_sd, color="#facc15", marker="_", s=90, linewidths=2.0, zorder=4)
    ax.scatter(x_pos, minus_sd, color="#facc15", marker="_", s=90, linewidths=2.0, zorder=4)

    y_max = max(maxs + plus_sd, default=10.0) * 1.15
    ax.set_ylim(0, y_max)
    ax.set_xlim(-0.7, max(len(cases) - 0.3, 0.7))

    for x, mn, mx, avg, psd, msd in zip(x_pos, mins, maxs, avgs, plus_sd, minus_sd):
        ax.annotate(
            f"{mx:.2f}",
            (x, mx),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.25", fc="#3a3f44", ec="#ef4444", lw=1.2),
        )
        ax.annotate(
            f"{mn:.2f}",
            (x, mn),
            xytext=(0, -10),
            textcoords="offset points",
            ha="center",
            va="top",
            color="#f8fafc",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.25", fc="#3a3f44", ec="#22c55e", lw=1.2),
        )
        ax.annotate(
            f"{avg:.2f}",
            (x, avg),
            xytext=(10, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color="#0f172a",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.25", fc="#22d3ee", ec="#06b6d4", lw=1.0),
        )
        if psd - avg > 0.01:
            ax.annotate(
                f"{psd:.2f}",
                (x, psd),
                xytext=(-9, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                color="#e5e7eb",
                fontsize=8,
            )
            ax.annotate(
                f"{msd:.2f}",
                (x, msd),
                xytext=(-9, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                color="#e5e7eb",
                fontsize=8,
            )

    x_labels = [_resolve_label(tc, common_set, custom_labels) for tc in cases]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, color="#e5e7eb", fontsize=8.5)
    ax.tick_params(axis="x", length=4, colors="#9ca3af", pad=6)
    ax.tick_params(axis="y", colors="#d4d4d8", labelsize=9)

    ax.yaxis.grid(True, color="#525860", linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["bottom"].set_color("#9ca3af")

    total_n = sum(tc["stats"].get("count") or 0 for tc in cases)
    ax.set_ylabel(
        f"System Latency End-to-End (ms) · Total n = {total_n}",
        color="#d4d4d8",
        fontsize=9.5,
    )

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#ef4444", markersize=6, label="Longest"),
        plt.Line2D([0], [0], marker="_", color="#facc15", markersize=8, lw=2, linestyle="none", label="±Std Dev"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="#22d3ee", markersize=6, label=lat_metric.capitalize()),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#22c55e", markersize=6, label="Shortest"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="#2f3337",
        edgecolor="#525860",
        labelcolor="#e5e7eb",
        fontsize=8.5,
    )

    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)
    if subtitle_mode == "auto":
        top_rect = _draw_subtitle_pills(fig, auto_pills)
    else:
        if subtitle:
            ax.set_title(_wrap_subtitle(subtitle), color="#cbd5e1", fontsize=9.2, pad=12)
        top_rect = 0.92

    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect))


def open_chart_studio(
    proj: dict[str, Any],
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
    omnibus: dict[str, Any] | None = None,
) -> None:
    """Open the Matplotlib Chart Studio & PNG Export modal."""
    measured = [c for c in cases if c["stats"].get("geomean") is not None]
    if not measured:
        ui.notify("Import at least one OSLTT run before opening Chart Studio.", type="warning")
        return

    has_baselines = any(not c.get("fg_technology") for c in measured)
    facets_by_id = {c["id"]: _case_facets(c) for c in measured}
    fg_facet_keys = (
        "fg_tech",
        "app_version",
        "model_version",
        "factor",
        "capture_api",
        "queue_target",
    )
    facet_specs = [
        ("app", "Application"),
        ("fg_tech", "FG Technology"),
        ("app_version", "App Version"),
        ("model_version", "Model Version"),
        ("factor", "Factor / Mode"),
        ("capture_api", "Capture API"),
        ("queue_target", "Queue Target"),
    ]
    available_facets: dict[str, list[str]] = {}
    for key, _ in facet_specs:
        vals = sorted({facets_by_id[c["id"]][key] for c in measured if key in facets_by_id[c["id"]]})
        if vals:
            available_facets[key] = vals

    _, header_labels = _get_combined_common_props(measured, ref_data)

    primary_opts = {k: v["label"] for k, v in METRIC_SPECS.items()}
    overlay_opts = {"none": "None"} | {k: METRIC_SPECS[k]["label"] for k in TELEMETRY_KEYS}

    state: dict[str, Any] = {
        "chart_type": "bars",
        "metric": "geomean",
        "overlay_metric": "none",
        "connect_overlay": True,
        "sort_order": "asc",
        "bar_style": "vendor",
        "title": f"{proj['name']} — End-to-End Latency",
        "subtitle_mode": "auto",
        "subtitle": " · ".join(header_labels),
        "filters": {key: set() for key, _ in facet_specs},
        "include_baseline": True,
        "excluded_ids": set(),
        "custom_labels": {},
        "custom_colors": {c["id"]: bar_color_for_case(c) for c in measured},
    }

    def get_filtered_cases() -> list[dict[str, Any]]:
        app_filter = state["filters"]["app"]
        result = []
        for c in measured:
            cf = facets_by_id[c["id"]]
            if app_filter and cf.get("app") not in app_filter:
                continue
            if not c.get("fg_technology"):
                if state["include_baseline"]:
                    result.append(c)
                continue
            if all(
                not state["filters"][k] or cf.get(k) in state["filters"][k]
                for k in fg_facet_keys
            ):
                result.append(c)
        return result

    def _sort_cases(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if state["sort_order"] == "id":
            return sorted(items, key=lambda c: c["id"])
        metric = state["metric"]
        reverse = state["sort_order"] == "desc"
        with_val = [(c, _extract_metric(c, metric)) for c in items]
        valid = sorted(
            [(c, v) for c, v in with_val if v is not None],
            key=lambda pair: pair[1],
            reverse=reverse,
        )
        missing = [c for c, v in with_val if v is None]
        return [c for c, _ in valid] + missing

    def get_ordered_cases() -> list[dict[str, Any]]:
        chosen = [c for c in get_filtered_cases() if c["id"] not in state["excluded_ids"]]
        return _sort_cases(chosen)

    def _compute_subset_omnibus(chosen: list[dict[str, Any]]) -> dict[str, Any] | None:
        if len(chosen) < 2:
            return None
        groups = [c["_omnibus_group"] for c in chosen if c.get("_omnibus_group")]
        if len(groups) >= 2:
            return compute_project_omnibus(
                groups, target_runs_per_case=int(proj.get("target_runs_per_case") or 3)
            )
        if omnibus and len(chosen) == len(measured):
            return omnibus
        return None

    def draw_into(fig: Figure, chosen: list[dict[str, Any]]) -> None:
        c_set, common_pills = _get_combined_common_props(chosen, ref_data)
        auto_pills: list[str | tuple[str, dict[str, str]]] = list(common_pills)

        if METRIC_SPECS[state["metric"]]["is_latency"]:
            subset_omnibus = _compute_subset_omnibus(chosen)
            if subset_omnibus and subset_omnibus.get("cases_with_data", 0) >= 2:
                def _p_style(p: float | None) -> dict[str, str]:
                    if p is None:
                        return {"fc": "#1e293b", "ec": "#475569", "color": "#94a3b8"}
                    if p < 0.05:
                        return {"fc": "#022c22", "ec": "#047857", "color": "#6ee7b7"}
                    return {"fc": "#451a03", "ec": "#b45309", "color": "#fcd34d"}

                kw_prefix = "Subset KW" if len(chosen) < len(measured) else "Project KW"
                shot_p = subset_omnibus["shot_level"]["p_value"]
                auto_pills.append((f"{kw_prefix} (shots): p = {fmt_p(shot_p)}", _p_style(shot_p)))

                run_p = subset_omnibus["run_level"]["p_value"]
                if run_p is not None:
                    auto_pills.append((f"Run-Median KW: p = {fmt_p(run_p)}", _p_style(run_p)))

        if state["chart_type"] == "range":
            _draw_battlenonsense_range(
                fig,
                chosen,
                c_set,
                state["metric"],
                state["custom_labels"],
                state["title"],
                state["subtitle"],
                state["subtitle_mode"],
                auto_pills,
            )
        elif state["chart_type"] == "vbars":
            _draw_vertical_bars(
                fig,
                chosen,
                c_set,
                state["metric"],
                state["overlay_metric"],
                state["connect_overlay"],
                state["bar_style"],
                state["custom_labels"],
                state["custom_colors"],
                state["title"],
                state["subtitle"],
                state["subtitle_mode"],
                auto_pills,
            )
        else:
            _draw_horizontal_bars(
                fig,
                chosen,
                c_set,
                state["metric"],
                state["bar_style"],
                state["custom_labels"],
                state["custom_colors"],
                state["title"],
                state["subtitle"],
                state["subtitle_mode"],
                auto_pills,
            )

    def figure_size(n_cases: int) -> tuple[float, float]:
        if state["chart_type"] in ("range", "vbars"):
            return (max(10.5, n_cases * 1.75), 6.8)
        return (11.5, max(5.2, n_cases * 0.78 + 2.0))

    with ui.dialog() as dialog, ui.card().classes(
        "bg-slate-900 border border-slate-700 p-5 flex flex-col flex-nowrap gap-3"
    ).style("width: 96vw; max-width: 96vw; height: 93vh;"):
        # Header
        with ui.row().classes("w-full items-center justify-between border-b border-slate-800 pb-2 shrink-0"):
            with ui.row().classes("items-center gap-3"):
                ui.label("Chart Studio").classes("text-lg font-bold text-emerald-400")
                ui.label("Matplotlib · 300 DPI PNG Export").classes(
                    "text-xs text-slate-400 border border-slate-700 rounded px-2 py-0.5"
                )
            ui.button(icon="close", on_click=dialog.close).props("flat round dense").classes("text-slate-400")

        # 3-Column Body: Left Controls | Center Live Preview | Right Matching Cases
        with ui.row().classes("w-full flex-1 min-h-0 flex-nowrap gap-4"):
            # 1. Left Sidebar: Chart Settings & Condition Filters
            with ui.element("div").classes(
                "w-[340px] shrink-0 h-full overflow-y-auto pr-3 space-y-3 border-r border-slate-800"
            ):
                with ui.grid(columns=2).classes("w-full gap-2"):
                    chart_type_sel = ui.select(
                        {
                            "bars": "Horizontal Bars",
                            "vbars": "Vertical Bars",
                            "range": "Range Plot",
                        },
                        value=state["chart_type"],
                        label="Chart Template",
                        on_change=lambda e: _update("chart_type", e.value),
                    ).props("dense outlined")

                    ui.select(
                        {"asc": "Lowest First", "desc": "Highest First", "id": "Test Case ID"},
                        value=state["sort_order"],
                        label="Sort Order",
                        on_change=lambda e: _update("sort_order", e.value),
                    ).props("dense outlined")

                    primary_sel = ui.select(
                        primary_opts,
                        value=state["metric"],
                        label="Primary Metric (Bars)",
                        on_change=lambda e: _update("metric", e.value),
                    ).props("dense outlined").classes("col-span-2")

                    overlay_sel = ui.select(
                        overlay_opts,
                        value=state["overlay_metric"],
                        label="Secondary Overlay (Axis 2)",
                        on_change=lambda e: _update("overlay_metric", e.value),
                    ).props("dense outlined").classes("col-span-2")

                    bar_style_sel = ui.select(
                        {
                            "vendor": "Vendor Colors",
                            "gray_fg_border": "Gray + Yellow FG",
                            "custom": "Custom Colors",
                        },
                        value=state["bar_style"],
                        label="Bar Style",
                        on_change=lambda e: _update("bar_style", e.value),
                    ).props("dense outlined").classes("col-span-2")

                connect_chk = ui.checkbox(
                    "Connect overlay points with line",
                    value=state["connect_overlay"],
                    on_change=lambda e: _update("connect_overlay", bool(e.value)),
                ).props("dense").classes("text-xs text-slate-300")
                connect_chk.set_visibility(False)

                ui.input(
                    "Chart Title",
                    value=state["title"],
                    on_change=lambda e: _update("title", e.value),
                ).props("dense outlined").classes("w-full")

                ui.select(
                    {"auto": "Auto (Pill Badges)", "custom": "Custom Text"},
                    value=state["subtitle_mode"],
                    label="Subtitle Mode",
                    on_change=lambda e: _update("subtitle_mode", e.value),
                ).props("dense outlined").classes("w-full")

                subtitle_in = ui.textarea(
                    "Custom Subtitle",
                    value=state["subtitle"],
                    on_change=lambda e: _update("subtitle", e.value),
                ).props("dense outlined rows=2").classes("w-full")
                subtitle_in.set_visibility(state["subtitle_mode"] == "custom")

                def download_png() -> None:
                    chosen = get_ordered_cases()
                    if not chosen:
                        ui.notify("Select at least one test case.", type="warning")
                        return
                    fig = Figure(figsize=figure_size(len(chosen)), dpi=300)
                    draw_into(fig, chosen)
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=300, facecolor=fig.get_facecolor())
                    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", proj["name"]).strip("_") or "latency_chart"
                    ui.download(buf.getvalue(), filename=f"{safe_name}_{state['chart_type']}.png")

                ui.button("Download PNG (300 DPI)", icon="download", on_click=download_png).props("no-caps").classes(
                    "w-full bg-emerald-600 text-white text-xs"
                )

                # Condition Filters
                @ui.refreshable
                def filters_section() -> None:
                    has_active = any(state["filters"].values()) or (
                        has_baselines and not state["include_baseline"]
                    )
                    with ui.row().classes("w-full items-center justify-between pt-2 border-t border-slate-800"):
                        ui.label("CONDITION FILTERS").classes(
                            "text-xs font-semibold tracking-wider text-slate-400"
                        )
                        if has_active:
                            def clear_filters() -> None:
                                for s in state["filters"].values():
                                    s.clear()
                                state["include_baseline"] = True
                                _sync_after_filter_change()

                            ui.button("Clear Filters", on_click=clear_filters).props("flat dense no-caps").classes(
                                "text-[11px] text-amber-300"
                            )

                    for key, label in facet_specs:
                        vals = available_facets.get(key)
                        if vals:
                            with ui.column().classes("w-full gap-1"):
                                ui.label(label).classes("text-[11px] text-slate-500")
                                with ui.row().classes("w-full gap-1 flex-wrap"):
                                    for v in vals:
                                        active = v in state["filters"][key]
                                        cls = (
                                            "text-[11px] px-2 py-0.5 rounded border bg-emerald-950/80 text-emerald-300 border-emerald-600"
                                            if active
                                            else "text-[11px] px-2 py-0.5 rounded border bg-slate-950 text-slate-400 border-slate-800 hover:border-slate-600"
                                        )

                                        def toggle_facet(k: str = key, val: str = v) -> None:
                                            if val in state["filters"][k]:
                                                state["filters"][k].remove(val)
                                            else:
                                                state["filters"][k].add(val)
                                            _sync_after_filter_change()

                                        ui.button(v, on_click=toggle_facet).props("flat dense no-caps").classes(cls)

                        if key == "app" and has_baselines:
                            with ui.column().classes("w-full gap-1"):
                                ui.label("Baseline Reference").classes("text-[11px] text-slate-500")
                                active = state["include_baseline"]
                                cls = (
                                    "text-[11px] px-2 py-0.5 rounded border bg-emerald-950/80 text-emerald-300 border-emerald-600 w-fit"
                                    if active
                                    else "text-[11px] px-2 py-0.5 rounded border bg-slate-950 text-slate-400 border-slate-800 hover:border-slate-600 w-fit"
                                )

                                def toggle_baseline() -> None:
                                    state["include_baseline"] = not state["include_baseline"]
                                    _sync_after_filter_change()

                                ui.button("Include Baseline", on_click=toggle_baseline).props(
                                    "flat dense no-caps"
                                ).classes(cls)

                filters_section()

            # 2. Center: Live Chart Preview
            with ui.element("div").classes(
                "flex-1 min-w-0 h-full overflow-auto bg-slate-950/60 border border-slate-800 rounded-lg p-4 flex items-center justify-center"
            ):
                @ui.refreshable
                def preview() -> None:
                    chosen = get_ordered_cases()
                    if not chosen:
                        ui.label("Select at least one test case.").classes("text-slate-400 py-16 text-sm")
                        return
                    with ui.matplotlib(figsize=figure_size(len(chosen))).figure as fig:
                        draw_into(fig, chosen)

                preview()

            # 3. Right Sidebar: Matching Cases, Labels & Custom Colors
            with ui.element("div").classes(
                "w-[440px] shrink-0 h-full overflow-y-auto pl-3 space-y-2 border-l border-slate-800"
            ):
                @ui.refreshable
                def cases_editor() -> None:
                    filtered = _sort_cases(get_filtered_cases())
                    active_cases = [c for c in filtered if c["id"] not in state["excluded_ids"]]
                    c_set, _ = _get_combined_common_props(active_cases or filtered, ref_data)
                    show_colors = state["chart_type"] in ("bars", "vbars") and state["bar_style"] == "custom"

                    with ui.row().classes("w-full items-center justify-between pb-1 border-b border-slate-800"):
                        ui.label(f"MATCHING CASES ({len(active_cases)}/{len(filtered)})").classes(
                            "text-xs font-semibold tracking-wider text-slate-400"
                        )

                        def reset_labels() -> None:
                            state["custom_labels"].clear()
                            cases_editor.refresh()
                            preview.refresh()

                        ui.button("Reset Labels", on_click=reset_labels).props("flat dense no-caps").classes(
                            "text-[11px] text-slate-400 hover:text-slate-200"
                        )

                    if not filtered:
                        ui.label("No test cases match the active filters.").classes("text-xs text-amber-300/80 py-2")
                        return

                    with ui.column().classes("w-full gap-2 pt-1"):
                        for tc in filtered:
                            cid = tc["id"]
                            included = cid not in state["excluded_ids"]
                            default_lbl = "\n".join(_case_label_lines(tc, c_set))
                            current_lbl = state["custom_labels"].get(cid, default_lbl)
                            m_val = _extract_metric(tc, state["metric"])
                            m_str = _format_metric(m_val, state["metric"], with_suffix=True)

                            with ui.card().classes(
                                "w-full bg-slate-950/70 border border-slate-800 p-2.5 gap-2"
                            ):
                                with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                                    def on_toggle(e: Any, case_id: int = cid) -> None:
                                        if e.value:
                                            state["excluded_ids"].discard(case_id)
                                        else:
                                            state["excluded_ids"].add(case_id)
                                        _sync_after_selection_change()

                                    ui.checkbox(
                                        f"#{cid} {fg_title(tc)} ({m_str})",
                                        value=included,
                                        on_change=on_toggle,
                                    ).props("dense").classes("text-xs text-slate-200 min-w-0 truncate")

                                    if show_colors:
                                        def on_color(e: Any, case_id: int = cid) -> None:
                                            state["custom_colors"][case_id] = e.value
                                            preview.refresh()

                                        ui.color_input(
                                            value=state["custom_colors"].get(cid, bar_color_for_case(tc)),
                                            on_change=on_color,
                                        ).props("dense outlined").classes("w-36 shrink-0 font-mono text-xs")

                                if included:
                                    def on_label_change(e: Any, case_id: int = cid) -> None:
                                        state["custom_labels"][case_id] = e.value
                                        preview.refresh()

                                    ui.textarea(
                                        value=current_lbl,
                                        on_change=on_label_change,
                                    ).props("dense outlined autogrow").classes("w-full text-[11px] font-mono")

                cases_editor()

        def _sync_after_selection_change() -> None:
            chosen = get_ordered_cases()
            if chosen and state["subtitle_mode"] == "auto":
                _, new_headers = _get_combined_common_props(chosen, ref_data)
                state["subtitle"] = " · ".join(new_headers)
                subtitle_in.value = state["subtitle"]
            cases_editor.refresh()
            preview.refresh()

        def _sync_after_filter_change() -> None:
            chosen = get_ordered_cases()
            if chosen and state["subtitle_mode"] == "auto":
                _, new_headers = _get_combined_common_props(chosen, ref_data)
                state["subtitle"] = " · ".join(new_headers)
                subtitle_in.value = state["subtitle"]
            filters_section.refresh()
            cases_editor.refresh()
            preview.refresh()

        def _update(key: str, value: Any) -> None:
            state[key] = value
            # Auto-switch to Vertical Bars if user selects a Secondary Overlay while on Horizontal Bars
            if key == "overlay_metric" and value != "none" and state["chart_type"] == "bars":
                state["chart_type"] = "vbars"
                chart_type_sel.value = "vbars"
            # Range Plot is latency-only; reset primary metric to geomean if a telemetry metric was active
            if key == "chart_type" and value == "range" and not METRIC_SPECS[state["metric"]]["is_latency"]:
                state["metric"] = "geomean"
                primary_sel.value = "geomean"

            is_bar_mode = state["chart_type"] in ("bars", "vbars")
            bar_style_sel.set_visibility(is_bar_mode)
            overlay_sel.set_visibility(is_bar_mode)
            connect_chk.set_visibility(
                state["chart_type"] == "vbars" and state["overlay_metric"] != "none"
            )
            subtitle_in.set_visibility(state["subtitle_mode"] == "custom")

            if key in {"chart_type", "bar_style", "sort_order", "metric"}:
                cases_editor.refresh()
            preview.refresh()

    dialog.open()
