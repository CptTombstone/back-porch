from __future__ import annotations

from dataclasses import dataclass, field
import textwrap
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from stats import compute_project_omnibus
from ui.charts import get_common_project_props
from ui.helpers import (
    bar_color_for_case,
    collect_common_props,
    fg_factor_label,
    fg_title,
    fg_version_parts,
    fmt_p,
    format_cap,
    format_fg_version_tag,
    parse_extra,
    has_reprojection_warp,
    stimulus_label,
)


METRIC_SPECS: dict[str, dict[str, Any]] = {
    "geomean": {
        "label": "Latency · Geomean (ms)",
        "axis": "milliseconds\nlower is better",
        "v_axis": "Milliseconds — lower is better",
        "fmt": "{:.2f}",
        "suffix": " ms",
        "is_latency": True,
    },
    "mean": {
        "label": "Latency · Mean (ms)",
        "axis": "milliseconds\nlower is better",
        "v_axis": "Milliseconds — lower is better",
        "fmt": "{:.2f}",
        "suffix": " ms",
        "is_latency": True,
    },
    "median": {
        "label": "Latency · Median (ms)",
        "axis": "milliseconds\nlower is better",
        "v_axis": "Milliseconds — lower is better",
        "fmt": "{:.2f}",
        "suffix": " ms",
        "is_latency": True,
    },
    "gpu_power_w": {
        "label": "GPU Power (W)",
        "axis": "GPU Power (W)\nlower is better",
        "v_axis": "GPU Power (W) — lower is better",
        "fmt": "{:.0f}",
        "suffix": " W",
        "is_latency": False,
    },
    "gpu_load_pct": {
        "label": "GPU Load (%)",
        "axis": "GPU Load (%)\nlower is better",
        "v_axis": "GPU Load (%) — lower is better",
        "fmt": "{:.1f}",
        "suffix": "%",
        "is_latency": False,
        "pct_scale": True,
    },
    "gpu_busy_pct": {
        "label": "GPU Busy (%)",
        "axis": "GPU Busy (%)\nlower is better",
        "v_axis": "GPU Busy (%) — lower is better",
        "fmt": "{:.1f}",
        "suffix": "%",
        "is_latency": False,
        "pct_scale": True,
    },
    "vram_used_mb": {
        "label": "VRAM Used (MB)",
        "axis": "VRAM Used (MB)\nlower is better",
        "v_axis": "VRAM Used (MB) — lower is better",
        "fmt": "{:.0f}",
        "suffix": " MB",
        "is_latency": False,
    },
    "presented_fps": {
        "label": "Presented FPS",
        "axis": "Presented FPS\nhigher is better",
        "v_axis": "Presented FPS — higher is better",
        "fmt": "{:.1f}",
        "suffix": " FPS",
        "is_latency": False,
    },
    "displayed_fps": {
        "label": "Displayed FPS",
        "axis": "Displayed FPS\nhigher is better",
        "v_axis": "Displayed FPS — higher is better",
        "fmt": "{:.1f}",
        "suffix": " FPS",
        "is_latency": False,
    },
}

TELEMETRY_KEYS = (
    "gpu_power_w",
    "gpu_load_pct",
    "gpu_busy_pct",
    "vram_used_mb",
    "presented_fps",
    "displayed_fps",
)

PillItem = str | tuple[str, dict[str, str]]


@dataclass
class ChartConfig:
    chart_type: str = "bars"
    metric: str = "geomean"
    latency_stage: str = "AUTO"  # 'AUTO' | 'END_TO_END' | 'PC_LATENCY'
    overlay_metric: str = "none"
    connect_overlay: bool = True
    bar_style: str = "vendor"
    title: str = ""
    subtitle: str = ""
    subtitle_mode: str = "auto"
    waterfall_layout: str = "stepped"  # 'stepped' | 'stacked'
    waterfall_case_id: int | None = None
    custom_labels: dict[int, str] = field(default_factory=dict)
    custom_colors: dict[int, str] = field(default_factory=dict)


# --- Metric, Facet & Label Helpers ---


def active_latency_stats(tc: dict[str, Any], latency_stage: str = "AUTO") -> dict[str, Any] | None:
    if latency_stage == "AUTO":
        st = tc.get("stats")
        return st if st and st.get("count") else None
    stage_stats = (tc.get("stage_stats") or {}).get(latency_stage)
    return stage_stats if stage_stats and stage_stats.get("count") else None


def extract_metric(tc: dict[str, Any], metric: str, latency_stage: str = "AUTO") -> float | None:
    if metric in ("geomean", "mean", "median"):
        st = active_latency_stats(tc, latency_stage)
        if not st:
            return None
        val = st.get(metric)
        if val is None:
            val = st.get("geomean") or st.get("median")
        return float(val) if val is not None else None
    if metric == "gpu_power_w":
        v = tc.get("avg_gpu_power_w")
        return float(v) if v is not None and float(v) > 0 else None
    if metric == "gpu_load_pct":
        v = tc.get("avg_gpu_load_pct")
        return float(v) if v is not None else None
    if metric == "gpu_busy_pct":
        if tc.get("avg_gpu_busy_pct") is not None:
            return float(tc["avg_gpu_busy_pct"])
        active, pres = tc.get("avg_gpu_active_ms"), tc.get("avg_present_ms")
        return (float(active) / float(pres)) * 100.0 if active and pres and float(pres) > 0 else None
    if metric == "vram_used_mb":
        v = tc.get("avg_vram_used_mb")
        return float(v) if v is not None and float(v) > 0 else None
    if metric == "presented_fps":
        ms = tc.get("avg_present_ms")
        return (1000.0 / float(ms)) if ms and float(ms) > 0 else None
    if metric == "displayed_fps":
        ms = tc.get("avg_disp_ms")
        return (1000.0 / float(ms)) if ms and float(ms) > 0 else None
    return None


def format_metric(val: float | None, metric: str, with_suffix: bool = True) -> str:
    if val is None:
        return "n/a"
    spec = METRIC_SPECS[metric]
    txt = spec["fmt"].format(val)
    return f"{txt}{spec['suffix']}" if with_suffix else txt


def case_facets(tc: dict[str, Any]) -> dict[str, str]:
    """Extract filterable condition facets from a v2 test case."""
    facets: dict[str, str] = {
        "app": str(tc.get("tested_app") or "Unknown"),
        "stimulus": stimulus_label(tc.get("input_stimulus"), tc.get("input_action")),
    }
    if not tc.get("fg_technology"):
        return facets

    facets["fg_tech"] = str(tc["fg_technology"])
    app_lbl, model_lbl = fg_version_parts(
        tc.get("fg_technology"), tc.get("fg_app_version"), tc.get("fg_model_version"), sep=" "
    )
    if app_lbl:
        facets["app_version"] = app_lbl
    if model_lbl:
        facets["model_version"] = model_lbl

    factor = fg_factor_label(tc.get("fg_mode"), tc.get("fg_multiplier"), tc.get("fg_target_fps"))
    if factor:
        facets["factor"] = factor

    ex = parse_extra(tc.get("fg_extra_params"))
    if ex.get("capture_api"):
        facets["capture_api"] = str(ex["capture_api"]).upper()
    if ex.get("queue_target") not in (None, ""):
        facets["queue_target"] = f"QT={ex['queue_target']}"
    return facets


def get_common_fg_props(cases: list[dict[str, Any]]) -> tuple[set[str], list[str]]:
    fg_cases = [c for c in cases if c.get("fg_technology")]
    if not fg_cases:
        return set(), []

    def _ex(tc: dict[str, Any], key: str) -> Any:
        return parse_extra(tc.get("fg_extra_params")).get(key)

    specs = [
        ("fg_app_version", "App Ver", lambda tc: fg_version_parts(tc.get("fg_technology"), tc.get("fg_app_version"), None)[0]),
        ("fg_model_version", "Model", lambda tc: fg_version_parts(tc.get("fg_technology"), None, tc.get("fg_model_version"))[1]),
        ("fg_quality_preset", "Preset", lambda tc: str(tc["fg_quality_preset"]) if tc.get("fg_quality_preset") else None),
        ("fg_capture_api", "Capture", lambda tc: str(_ex(tc, "capture_api")).upper() if _ex(tc, "capture_api") else None),
        ("fg_queue_target", None, lambda tc: f"QT={_ex(tc, 'queue_target')}" if _ex(tc, "queue_target") not in (None, "") else None),
        ("fg_flow_scale", None, lambda tc: f"FS={_ex(tc, 'flow_scale')}%" if _ex(tc, "flow_scale") not in (None, "") else None),
    ]
    return collect_common_props(fg_cases, specs)


def get_combined_common_props(
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
) -> tuple[set[str], list[str]]:
    proj_set, proj_pills = get_common_project_props(cases, ref_data)
    fg_set, fg_pills = get_common_fg_props(cases)
    return proj_set | fg_set, proj_pills + fg_pills


def case_label_lines(tc: dict[str, Any], common_set: set[str]) -> list[str]:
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
    for k, v in ex.items():
        if k not in {"capture_api", "queue_target", "flow_scale"} and v not in (None, ""):
            ex_bits.append(f"{k}={v}")
    if ex_bits:
        lines.append(" · ".join(ex_bits))

    ms = tc.get("avg_disp_ms") or tc.get("avg_present_ms")
    if ms and ms > 0:
        lines.append(f"{round(1000.0 / ms)} FPS")

    if "lat_tech" not in common_set and tc.get("tested_latency_reduction_tech"):
        lines.append(str(tc["tested_latency_reduction_tech"]))
    if "input_stimulus" not in common_set:
        lines.append(stimulus_label(tc.get("input_stimulus"), tc.get("input_action")))
    if "cap" not in common_set and tc.get("tested_framerate_cap") and tc["tested_framerate_cap"] > 0:
        lines.append(format_cap(tc["tested_framerate_cap"], tc.get("tested_framerate_cap_provider")))
    if "tested_app" not in common_set:
        lines.append(str(tc["tested_app"]))
    return lines


def build_omnibus_pills(
    chosen: list[dict[str, Any]],
    total_measured: int,
    target_runs_per_case: int,
    latency_stage: str = "AUTO",
    fallback_omnibus: dict[str, Any] | None = None,
) -> list[PillItem]:
    pills: list[PillItem] = []

    if latency_stage == "END_TO_END":
        pills.append(("Stage: Hardware E2E (OSLTT)", {"fc": "#022c22", "ec": "#047857", "color": "#6ee7b7"}))
    elif latency_stage == "PC_LATENCY":
        pills.append(("Stage: PC Latency (Software)", {"fc": "#082f49", "ec": "#0369a1", "color": "#7dd3fc"}))
    else:
        classes = {
            (c.get("latency_source") or {}).get("measurement_class")
            for c in chosen
            if c.get("latency_source")
        }
        if len(classes) > 1:
            pills.append(("⚠ Mixed HW E2E + SW PC Latency", {"fc": "#451a03", "ec": "#d97706", "color": "#fde68a"}))
        elif classes == {"SOFTWARE_ESTIMATE"}:
            pills.append(("Source: Software PC Latency", {"fc": "#082f49", "ec": "#0369a1", "color": "#7dd3fc"}))

    if len(chosen) < 2 or latency_stage != "AUTO":
        return pills

    groups = [c["_omnibus_group"] for c in chosen if c.get("_omnibus_group")]
    if len(groups) >= 2:
        om = compute_project_omnibus(groups, target_runs_per_case=target_runs_per_case)
    elif fallback_omnibus and len(chosen) == total_measured:
        om = fallback_omnibus
    else:
        return pills

    if om.get("cases_with_data", 0) < 2:
        return pills

    def _p_style(p: float | None) -> dict[str, str]:
        if p is None:
            return {"fc": "#1e293b", "ec": "#475569", "color": "#94a3b8"}
        if p < 0.05:
            return {"fc": "#022c22", "ec": "#047857", "color": "#6ee7b7"}
        return {"fc": "#451a03", "ec": "#b45309", "color": "#fcd34d"}

    prefix = "Subset KW" if len(chosen) < total_measured else "Project KW"
    shot_p = om["shot_level"]["p_value"]
    pills.append((f"{prefix} (samples): p = {fmt_p(shot_p)}", _p_style(shot_p)))
    run_p = om["run_level"]["p_value"]
    if run_p is not None:
        pills.append((f"Run-Median KW: p = {fmt_p(run_p)}", _p_style(run_p)))
    return pills


def figure_size(chart_type: str, n_cases: int, waterfall_layout: str = "stepped") -> tuple[float, float]:
    if chart_type == "waterfall":
        if waterfall_layout == "stepped":
            return (11.5, 6.4)
        return (11.8, max(5.4, n_cases * 0.85 + 2.4))
    if chart_type in ("range", "vbars"):
        return (max(10.5, n_cases * 1.75), 6.8)
    return (11.5, max(5.2, n_cases * 0.78 + 2.0))


# --- Shared Matplotlib Chrome & Drawing Primitives ---


def _resolve_label(tc: dict[str, Any], common_set: set[str], custom_labels: dict[int, str]) -> str:
    override = custom_labels.get(tc["id"])
    if override is not None and override.strip():
        return override.strip()
    return "\n".join(case_label_lines(tc, common_set))


def _is_dark_hex(hex_color: str) -> bool:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return False
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (0.299 * r + 0.587 * g + 0.114 * b) < 140


def _bar_colors(
    cases: list[dict[str, Any]],
    bar_style: str,
    custom_colors: dict[int, str],
) -> tuple[list[str], list[str], list[float]]:
    if bar_style == "gray_fg_border":
        return (
            ["#8c8c8c" for _ in cases],
            ["#facc15" if tc.get("fg_technology") else "#d4d4d8" for tc in cases],
            [2.2 if tc.get("fg_technology") else 1.0 for tc in cases],
        )
    face_colors = [
        custom_colors.get(tc["id"], bar_color_for_case(tc)) if bar_style == "custom" else bar_color_for_case(tc)
        for tc in cases
    ]
    return face_colors, ["#ffffff" for _ in cases], [0.8 for _ in cases]


def _setup_canvas(fig: Figure, bg: str = "#2b2b2b", ax_bg: str = "#333333") -> Axes:
    fig.clear()
    fig.patch.set_facecolor(bg)
    ax = fig.add_subplot(111)
    ax.set_facecolor(ax_bg)
    return ax


def _style_axes(ax: Axes, *, horizontal: bool, xlabel: str = "", ylabel: str = "", labelpad: float = 8.0, x_fontsize: float = 9.5) -> None:
    if horizontal:
        ax.invert_yaxis()
        ax.xaxis.grid(True, color="#525252", linestyle="-", linewidth=0.7, zorder=0)
        ax.tick_params(axis="x", colors="#d4d4d8", labelsize=9)
        ax.tick_params(axis="y", length=0, pad=8)
        for spine in ("top", "right", "bottom"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#a3a3a3")
        if xlabel:
            ax.set_xlabel(xlabel, color="#d4d4d8", fontsize=x_fontsize, labelpad=labelpad)
    else:
        ax.yaxis.grid(True, color="#525252", linestyle="-", linewidth=0.7, zorder=0)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.tick_params(axis="y", colors="#d4d4d8", labelsize=9)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#d4d4d8")
        if ylabel:
            ax.set_ylabel(ylabel, color="#d4d4d8", fontsize=x_fontsize, labelpad=labelpad)
    ax.set_axisbelow(True)


def _draw_empty_message(fig: Figure, title: str, message: str) -> None:
    ax = _setup_canvas(fig)
    ax.text(0.5, 0.5, message, ha="center", va="center", color="#cbd5e1", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.95)


def _draw_subtitle_pills(fig: Figure, pills: list[PillItem]) -> float:
    if not pills:
        return 0.92
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    renderer = fig.canvas.get_renderer()

    fig_w, fig_h = fig.get_size_inches()
    left_in, right_limit_in = 0.35, fig_w - 0.35
    fontsize, pad_frac, gap_in = 8.0, 0.26, 0.10
    bbox_pad_in = 2.0 * (pad_frac * fontsize / 72.0)
    default_style = {"fc": "#1e293b", "ec": "#475569", "color": "#cbd5e1"}

    row_step, start_y = 0.27 / fig_h, 0.905
    x_in, row_idx = left_in, 0

    for item in pills:
        text, style = item if isinstance(item, tuple) else (item, default_style)
        t = fig.text(
            x_in / fig_w,
            start_y - row_idx * row_step,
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
        pill_w_in = (t.get_window_extent(renderer=renderer).width / fig.dpi) + bbox_pad_in
        if x_in > left_in and (x_in + pill_w_in) > right_limit_in:
            row_idx += 1
            x_in = left_in
            t.set_position((x_in / fig_w, start_y - row_idx * row_step))
        x_in += pill_w_in + gap_in

    return max(0.72, start_y - (row_idx + 1) * row_step + 0.01)


def _finalize_figure(
    fig: Figure,
    ax: Axes,
    cfg: ChartConfig,
    auto_pills: list[PillItem],
    footer_note: str | None = None,
    footer_style: dict[str, str] | None = None,
) -> None:
    fig.suptitle(cfg.title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)
    if cfg.subtitle_mode == "auto":
        top_rect = _draw_subtitle_pills(fig, auto_pills)
    else:
        if cfg.subtitle:
            wrapped = "\n".join(textwrap.fill(line, width=92) for line in cfg.subtitle.splitlines())
            ax.set_title(wrapped, color="#cbd5e1", fontsize=9.2, pad=12)
        top_rect = 0.92
    bottom_rect = 0.0
    if footer_note:
        st = footer_style or {"fc": "#451a03", "ec": "#b45309", "color": "#fde68a"}
        fig.text(
            0.5,
            0.018,
            footer_note,
            ha="center",
            va="bottom",
            color=st["color"],
            fontsize=8.2,
            bbox=dict(
                boxstyle="round,pad=0.28,rounding_size=0.20",
                fc=st["fc"],
                ec=st["ec"],
                lw=0.8,
            ),
        )
        bottom_rect = 0.068
    fig.tight_layout(rect=(0.0, bottom_rect, 1.0, top_rect))


def _prepare_bar_series(
    cases: list[dict[str, Any]], metric: str, latency_stage: str
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    is_lat = METRIC_SPECS[metric]["is_latency"]
    pairs = [(tc, v) for tc in cases if (v := extract_metric(tc, metric, latency_stage)) is not None]
    plot_cases = [tc for tc, _ in pairs]
    vals = [float(v) for _, v in pairs]
    sds = []
    for tc in plot_cases:
        if is_lat:
            st = active_latency_stats(tc, latency_stage) or {}
            sds.append(float(st.get("stddev") or 0.0))
        else:
            sds.append(0.0)
    return plot_cases, vals, sds


def _draw_overlay_axis(
    ax: Axes,
    plot_cases: list[dict[str, Any]],
    overlay_metric: str,
    connect_overlay: bool,
) -> None:
    if not overlay_metric or overlay_metric == "none" or overlay_metric not in METRIC_SPECS:
        return
    ov_valid = [
        (i, float(v))
        for i, tc in enumerate(plot_cases)
        if (v := extract_metric(tc, overlay_metric)) is not None
    ]
    if not ov_valid:
        return

    ov_spec = METRIC_SPECS[overlay_metric]
    ax2 = ax.twinx()
    ax2.set_facecolor("none")
    ov_xs = [i for i, _ in ov_valid]
    ov_ys = [v for _, v in ov_valid]

    ov_max = max(ov_ys, default=10.0) * 1.22
    if ov_spec.get("pct_scale"):
        ov_max = max(112.0, ov_max)
    ax2.set_ylim(0, ov_max)

    ax2.plot(
        ov_xs,
        ov_ys,
        color="#f97316",
        linestyle="-" if connect_overlay else "none",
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
            format_metric(yi, overlay_metric, with_suffix=True),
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
    for spine in ("top", "left", "bottom"):
        ax2.spines[spine].set_visible(False)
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


# --- Chart Template Renderers ---


def _draw_horizontal_bars(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    spec = METRIC_SPECS[cfg.metric]
    plot_cases, vals, sds = _prepare_bar_series(cases, cfg.metric, cfg.latency_stage)
    if not plot_cases:
        _draw_empty_message(fig, cfg.title, f"No selected cases have {spec['label']} data for this stage.")
        return

    ax = _setup_canvas(fig)
    y_pos = np.arange(len(plot_cases))
    labels = [_resolve_label(tc, common_set, cfg.custom_labels) for tc in plot_cases]
    face_colors, edge_colors, line_widths = _bar_colors(plot_cases, cfg.bar_style, cfg.custom_colors)

    bars = ax.barh(
        y_pos, vals, height=0.58, color=face_colors, edgecolor=edge_colors, linewidth=line_widths, zorder=3
    )
    if spec["is_latency"]:
        ax.errorbar(
            vals, y_pos, xerr=sds, fmt="none", ecolor="#dc2626", elinewidth=1.8, capsize=4, capthick=1.6, zorder=4
        )

    max_x = max((v + s for v, s in zip(vals, sds)), default=10.0) * 1.15
    if spec.get("pct_scale"):
        max_x = max(105.0, max_x)
    ax.set_xlim(0, max_x)

    for bar, val, sd, fc in zip(bars, vals, sds, face_colors):
        inside_x = val - sd - max_x * 0.015
        if inside_x >= max_x * 0.12:
            text_x, ha, text_color = inside_x, "right", ("#ffffff" if _is_dark_hex(fc) else "#111827")
        else:
            text_x, ha, text_color = val + sd + max_x * 0.015, "left", "#f8fafc"
        ax.text(
            text_x,
            bar.get_y() + bar.get_height() / 2.0,
            format_metric(val, cfg.metric, with_suffix=not spec["is_latency"]),
            va="center",
            ha=ha,
            color=text_color,
            fontsize=10,
            fontweight="bold",
            zorder=5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color="#e5e7eb", fontsize=9)
    _style_axes(ax, horizontal=True, xlabel=spec["axis"])

    _finalize_figure(fig, ax, cfg, auto_pills)


def _draw_vertical_bars(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    spec = METRIC_SPECS[cfg.metric]
    plot_cases, vals, sds = _prepare_bar_series(cases, cfg.metric, cfg.latency_stage)
    if not plot_cases:
        _draw_empty_message(fig, cfg.title, f"No selected cases have {spec['label']} data for this stage.")
        return

    ax = _setup_canvas(fig)
    x_pos = np.arange(len(plot_cases))
    labels = [_resolve_label(tc, common_set, cfg.custom_labels) for tc in plot_cases]
    face_colors, edge_colors, line_widths = _bar_colors(plot_cases, cfg.bar_style, cfg.custom_colors)

    bars = ax.bar(
        x_pos, vals, width=0.52, color=face_colors, edgecolor=edge_colors, linewidth=line_widths, zorder=3
    )
    if spec["is_latency"]:
        ax.errorbar(
            x_pos, vals, yerr=sds, fmt="none", ecolor="#dc2626", elinewidth=1.8, capsize=4, capthick=1.6, zorder=4
        )

    max_y = max((v + s for v, s in zip(vals, sds)), default=10.0) * 1.18
    if spec.get("pct_scale"):
        max_y = max(110.0, max_y)
    ax.set_ylim(0, max_y)
    ax.set_xlim(-0.6, max(len(plot_cases) - 0.4, 0.6))

    for bar, val, sd, fc in zip(bars, vals, sds, face_colors):
        cx = bar.get_x() + bar.get_width() / 2.0
        if val >= max_y * 0.14:
            text_y, text_color = max_y * 0.035, ("#ffffff" if _is_dark_hex(fc) else "#111827")
        else:
            text_y, text_color = val + sd + max_y * 0.025, "#f8fafc"
        ax.text(
            cx,
            text_y,
            format_metric(val, cfg.metric, with_suffix=True),
            ha="center",
            va="bottom",
            color=text_color,
            fontsize=9.5,
            fontweight="bold",
            zorder=5,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, color="#e5e7eb", fontsize=8.5)
    _style_axes(ax, horizontal=False, ylabel=spec["v_axis"])

    _draw_overlay_axis(ax, plot_cases, cfg.overlay_metric, cfg.connect_overlay)
    _finalize_figure(fig, ax, cfg, auto_pills)


def _draw_range_plot(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    lat_metric = cfg.metric if cfg.metric in ("geomean", "mean", "median") else "geomean"
    plot_pairs = [(tc, st) for tc in cases if (st := active_latency_stats(tc, cfg.latency_stage))]
    if not plot_pairs:
        _draw_empty_message(fig, cfg.title, "No selected cases have latency data for this stage.")
        return

    plot_cases = [tc for tc, _ in plot_pairs]
    stats_list = [st for _, st in plot_pairs]
    ax = _setup_canvas(fig, bg="#2f3337", ax_bg="#3a3f44")

    x_pos = np.arange(len(plot_cases))
    avgs = [float(st.get(lat_metric) or st.get("geomean") or 0.0) for st in stats_list]
    sds = [float(st.get("stddev") or 0.0) for st in stats_list]
    mins = [
        float(st["min"]) if st.get("min") is not None else max(0.0, a - s)
        for st, a, s in zip(stats_list, avgs, sds)
    ]
    maxs = [
        float(st["max"]) if st.get("max") is not None else a + s
        for st, a, s in zip(stats_list, avgs, sds)
    ]
    plus_sd = [a + s for a, s in zip(avgs, sds)]
    minus_sd = [max(0.0, a - s) for a, s in zip(avgs, sds)]

    ax.vlines(x_pos, mins, maxs, colors="#9ca3af", linestyles="--", linewidth=1.2, zorder=2)
    ax.scatter(x_pos, mins, color="#22c55e", s=34, zorder=4)
    ax.scatter(x_pos, maxs, color="#ef4444", s=34, zorder=4)
    ax.scatter(x_pos, avgs, color="#22d3ee", marker="D", s=46, zorder=5)
    ax.scatter(x_pos, plus_sd, color="#facc15", marker="_", s=90, linewidths=2.0, zorder=4)
    ax.scatter(x_pos, minus_sd, color="#facc15", marker="_", s=90, linewidths=2.0, zorder=4)

    ax.set_ylim(0, max(maxs + plus_sd, default=10.0) * 1.15)
    ax.set_xlim(-0.7, max(len(plot_cases) - 0.3, 0.7))

    for x, mn, mx, avg, psd, msd in zip(x_pos, mins, maxs, avgs, plus_sd, minus_sd):
        ax.annotate(
            f"{mx:.2f}", (x, mx), xytext=(0, 8), textcoords="offset points",
            ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.25", fc="#3a3f44", ec="#ef4444", lw=1.2),
        )
        ax.annotate(
            f"{mn:.2f}", (x, mn), xytext=(0, -10), textcoords="offset points",
            ha="center", va="top", color="#f8fafc", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.25", fc="#3a3f44", ec="#22c55e", lw=1.2),
        )
        ax.annotate(
            f"{avg:.2f}", (x, avg), xytext=(10, 0), textcoords="offset points",
            ha="left", va="center", color="#0f172a", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.25", fc="#22d3ee", ec="#06b6d4", lw=1.0),
        )
        if psd - avg > 0.01:
            for y_sd in (psd, msd):
                ax.annotate(
                    f"{y_sd:.2f}", (x, y_sd), xytext=(-9, 0), textcoords="offset points",
                    ha="right", va="center", color="#e5e7eb", fontsize=8,
                )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([_resolve_label(tc, common_set, cfg.custom_labels) for tc in plot_cases], color="#e5e7eb", fontsize=8.5)
    ax.tick_params(axis="x", length=4, colors="#9ca3af", pad=6)
    ax.tick_params(axis="y", colors="#d4d4d8", labelsize=9)
    ax.yaxis.grid(True, color="#525860", linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["bottom"].set_color("#9ca3af")

    total_n = sum(st.get("count") or 0 for st in stats_list)
    stage_lbl = "PC Latency (ms)" if cfg.latency_stage == "PC_LATENCY" else "System Latency (ms)"
    ax.set_ylabel(f"{stage_lbl} · Total n = {total_n}", color="#d4d4d8", fontsize=9.5)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#ef4444", markersize=6, label="Longest"),
        plt.Line2D([0], [0], marker="_", color="#facc15", markersize=8, lw=2, linestyle="none", label="±Std Dev"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="#22d3ee", markersize=6, label=lat_metric.capitalize()),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#22c55e", markersize=6, label="Shortest"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper right", frameon=True,
        facecolor="#2f3337", edgecolor="#525860", labelcolor="#e5e7eb", fontsize=8.5,
    )
    _finalize_figure(fig, ax, cfg, auto_pills)



_PIPELINE_COLORS: dict[str, str] = {
    "hid": "#94a3b8",
    "os_sampling": "#0ea5e9",
    "game_cpu": "#38bdf8",
    "render": "#a3e635",
    "flip_wait": "#facc15",
    "display": "#fb923c",
    "warp_savings": "#22d3ee",
    "osltt_unsplit": "#64748b",
    "e2e_total": "#34d399",
    "pc_total": "#38bdf8",
}

_FOOTER_STYLES: dict[str, dict[str, str]] = {
    "warp": {"fc": "#082f49", "ec": "#0284c7", "color": "#7dd3fc"},
    "info": {"fc": "#1e293b", "ec": "#475569", "color": "#cbd5e1"},
    "warn": {"fc": "#451a03", "ec": "#b45309", "color": "#fde68a"},
}

_STACKED_LEGEND_SPECS: tuple[tuple[str, str, str], ...] = (
    ("hid", "HID Input (OSLTT)", _PIPELINE_COLORS["hid"]),
    ("os_sampling", "OS / Input (PM)", _PIPELINE_COLORS["os_sampling"]),
    ("game_cpu", "OS + Game CPU (PM)", _PIPELINE_COLORS["game_cpu"]),
    ("render", "Render + GPU (PM)", _PIPELINE_COLORS["render"]),
    ("flip_wait", "Composite / Flip Wait (PM)", _PIPELINE_COLORS["flip_wait"]),
    ("display", "Display (Derived)", _PIPELINE_COLORS["display"]),
    ("warp_savings", "Frame Warp Savings (vs Unwarped PM)", _PIPELINE_COLORS["warp_savings"]),
    ("osltt_unsplit", "PC + Display (OSLTT-only)", _PIPELINE_COLORS["osltt_unsplit"]),
)


def pick_waterfall_case(
    cases: list[dict[str, Any]],
    preferred_id: int | None = None,
) -> dict[str, Any] | None:
    """Resolve the single focus case for stepped waterfall view."""
    if preferred_id is not None:
        match = next((c for c in cases if c["id"] == preferred_id and c.get("pipeline_breakdown")), None)
        if match:
            return match
    for mode in ("PAIRED", "PM_ONLY", "OSLTT_ONLY"):
        match = next((c for c in cases if (c.get("pipeline_breakdown") or {}).get("mode") == mode), None)
        if match:
            return match
    return None


def _pm_stage_items(bd: dict[str, Any]) -> list[tuple[str, str, float, str]]:
    """Return PresentMon stage tuples: (seg_key, stepped_label, width_ms, color)."""
    items: list[tuple[str, str, float, str]] = []
    if bd.get("os_sampling_ms") is not None and bd.get("game_cpu_ms") is not None:
        items.append(("os_sampling", "OS / Input\n(PresentMon)", max(0.0, float(bd["os_sampling_ms"])), _PIPELINE_COLORS["os_sampling"]))
        items.append(("game_cpu", "Game CPU\n(PresentMon)", max(0.0, float(bd["game_cpu_ms"])), _PIPELINE_COLORS["game_cpu"]))
    else:
        items.append(("game_cpu", "OS + Game CPU\n(PresentMon)", max(0.0, float(bd["os_game_cpu_ms"] or 0.0)), _PIPELINE_COLORS["game_cpu"]))
    items.append(("render", "Render Queue + GPU\n(PresentMon)", max(0.0, float(bd["render_ms"] or 0.0)), _PIPELINE_COLORS["render"]))
    items.append(("flip_wait", "Composite / Flip Wait\n(PresentMon)", max(0.0, float(bd["flip_wait_ms"] or 0.0)), _PIPELINE_COLORS["flip_wait"]))
    return items


def _build_pipeline_model(tc: dict[str, Any]) -> dict[str, Any]:
    """Build a single canonical stage decomposition shared by stepped and stacked waterfall renderers."""
    bd = tc["pipeline_breakdown"]
    mode = bd["mode"]
    has_warp = has_reprojection_warp(tc)

    # Forward additive stages: (seg_key, stepped_label, width_ms, color)
    forward: list[tuple[str, str, float, str]] = []
    pullback: tuple[float, float] | None = None  # (left=e2e, width=saved) when Frame Warp pulls back from PM
    pm_ref_x: float | None = None
    pm_ref_label: str | None = None
    footer_note: str | None = None
    footer_style: dict[str, str] | None = None

    if mode == "PAIRED":
        hid = max(0.0, float(bd["hid_ms"] or 0.0))
        e2e = max(0.0, float(bd["e2e_ms"] or 0.0))
        pm_pc = max(0.0, float(bd["pm_pc_ms"] or 0.0))
        disp_raw = float(bd["display_raw_ms"] or 0.0)

        forward.append(("hid", "HID Input\n(OSLTT)", hid, _PIPELINE_COLORS["hid"]))
        forward.extend(_pm_stage_items(bd))
        pm_ref_x = hid + pm_pc
        pm_ref_label = (
            f"Unwarped PresentMon PC Latency: {pm_pc:.2f} ms"
            if has_warp
            else f"PresentMon PC Latency: {pm_pc:.2f} ms"
        )

        if disp_raw >= 0.0:
            forward.append(("display", "Display\n(Derived: Scanout + Pixel)", disp_raw, _PIPELINE_COLORS["display"]))
            stacked_tot_txt = f"{e2e:.2f} ms"
        elif has_warp:
            saved = abs(disp_raw)
            pullback = (e2e, saved)
            footer_note = (
                f"Frame Warp reduced measured E2E by {saved:.2f} ms below unwarped PresentMon PC Latency "
                f"(true reprojection gain also offsets display scanout + pixel response)"
            )
            footer_style = _FOOTER_STYLES["warp"]
            stacked_tot_txt = f"{e2e:.2f} ms (-{saved:.1f} ms Warp)"
        else:
            saved = abs(disp_raw)
            if saved <= 2.0:
                footer_note = (
                    f"HID + PresentMon PC Latency exceeds OSLTT E2E by {saved:.2f} ms "
                    f"(within statistical aggregation / PCL estimate variance)"
                )
                footer_style = _FOOTER_STYLES["info"]
            else:
                footer_note = (
                    f"Note: HID + PresentMon PC Latency exceeds OSLTT E2E by {saved:.2f} ms "
                    f"(check for untagged reprojection/warp or capture sync drift)"
                )
                footer_style = _FOOTER_STYLES["warn"]
            stacked_tot_txt = f"{e2e:.2f} ms"

        total_label = "End-to-End Total\n(OSLTT)"
        total_val = e2e
        total_color = _PIPELINE_COLORS["e2e_total"]
        x_label = (
            f"Cumulative Mean Latency (ms) · {bd['paired_runs']} paired run(s) · "
            f"OSLTT n={bd['osltt_shots']} · {bd['pm_source_label']} n={bd['pm_samples']}"
        )

    elif mode == "PM_ONLY":
        pm_pc = max(0.0, float(bd["pm_pc_ms"] or 0.0))
        forward.extend(_pm_stage_items(bd))
        total_label = "PC Latency Total\n(PresentMon)"
        total_val = pm_pc
        total_color = _PIPELINE_COLORS["pc_total"]
        stacked_tot_txt = f"{pm_pc:.2f} ms (SW)"
        x_label = (
            f"Cumulative Mean Latency (ms) · PresentMon-only ({bd['total_pm_runs']} run(s), "
            f"{bd['pm_source_label']} n={bd['pm_samples']}) · Attach OSLTT for HID & Display"
        )

    else:  # OSLTT_ONLY
        hid = max(0.0, float(bd["hid_ms"] or 0.0))
        e2e = max(0.0, float(bd["e2e_ms"] or 0.0))
        forward.append(("hid", "HID Input\n(OSLTT)", hid, _PIPELINE_COLORS["hid"]))
        if bd.get("osltt_proc_ms") is not None:
            forward.append(("game_cpu", "Processing\n(OSLTT)", max(0.0, float(bd["osltt_proc_ms"])), _PIPELINE_COLORS["game_cpu"]))
            forward.append(("display", "Display + Residual\n(OSLTT)", max(0.0, float(bd["osltt_rest_ms"] or 0.0)), _PIPELINE_COLORS["display"]))
        else:
            forward.append(("osltt_unsplit", "PC + Display\n(OSLTT)", max(0.0, float(bd["osltt_rest_ms"] or 0.0)), _PIPELINE_COLORS["osltt_unsplit"]))
        total_label = "End-to-End Total\n(OSLTT)"
        total_val = e2e
        total_color = _PIPELINE_COLORS["e2e_total"]
        stacked_tot_txt = f"{e2e:.2f} ms"
        x_label = (
            f"Cumulative Mean Latency (ms) · OSLTT-only ({bd['total_osltt_runs']} run(s), n={bd['osltt_shots']}) · "
            f"Attach PresentMon CSV to decompose PC Latency"
        )

    return {
        "forward": forward,
        "pullback": pullback,
        "pm_ref_x": pm_ref_x,
        "pm_ref_label": pm_ref_label,
        "total_label": total_label,
        "total_val": total_val,
        "total_color": total_color,
        "stacked_tot_txt": stacked_tot_txt,
        "x_label": x_label,
        "footer_note": footer_note,
        "footer_style": footer_style,
    }


def _draw_waterfall_stepped(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    tc = pick_waterfall_case(cases, cfg.waterfall_case_id)
    if not tc or not tc.get("pipeline_breakdown"):
        _draw_empty_message(fig, cfg.title, "No selected cases have OSLTT or PresentMon pipeline breakdown data.")
        return

    model = _build_pipeline_model(tc)
    stages: list[tuple[str, float, float, str, str]] = []
    cursor = 0.0
    for _, lbl, width, color in model["forward"]:
        stages.append((lbl, cursor, width, color, "stage"))
        cursor += width
    if model["pullback"] is not None:
        pb_left, pb_width = model["pullback"]
        stages.append(("Frame Warp Savings\n(Reprojection)", pb_left, pb_width, _PIPELINE_COLORS["warp_savings"], "pullback"))
    stages.append((model["total_label"], 0.0, model["total_val"], model["total_color"], "total"))

    ax = _setup_canvas(fig)
    bar_h = 0.56
    max_x = max((left + width for _, left, width, _, _ in stages), default=10.0) * 1.16

    for idx, (_, left, width, color, kind) in enumerate(stages):
        is_total, is_pullback = kind == "total", kind == "pullback"
        ax.barh(
            idx, width, left=left, height=bar_h, color=color,
            edgecolor="#a7f3d0" if is_total else ("#cffafe" if is_pullback else "#ffffff"),
            linewidth=1.2 if (is_total or is_pullback) else 0.8,
            hatch="///" if is_pullback else None,
            alpha=0.88 if is_pullback else 1.0,
            zorder=3,
        )
        if not is_total and idx < len(stages) - 1:
            next_kind = stages[idx + 1][4]
            if is_pullback or next_kind != "total":
                conn_x = left if is_pullback else (left + width)
                ax.plot(
                    [conn_x, conn_x], [idx + bar_h / 2.0, idx + 1 - bar_h / 2.0],
                    color="#22d3ee" if is_pullback else "#737373",
                    linestyle="--", linewidth=1.1 if is_pullback else 0.9, zorder=2,
                )

        val_txt = f"← -{width:.2f} ms" if is_pullback else f"{width:.2f} ms"
        if width >= max_x * (0.16 if is_pullback else 0.11):
            txt_color = "#ffffff" if _is_dark_hex(color) else "#0f172a"
            ax.text(
                left + width / 2.0, idx, val_txt, ha="center", va="center",
                color=txt_color, fontsize=9.5, fontweight="bold", zorder=5,
                bbox=dict(boxstyle="round,pad=0.14", fc=color, ec="none", alpha=0.88) if is_pullback else None,
            )
        else:
            ax.text(
                left + width + max_x * 0.012, idx, val_txt, ha="left", va="center",
                color="#67e8f9" if is_pullback else "#f8fafc", fontsize=9.2, fontweight="bold", zorder=5,
            )

    ax.axhline(len(stages) - 1.5, color="#525252", linestyle="-", linewidth=1.0, zorder=1)
    pm_ref_x, pm_ref_label = model["pm_ref_x"], model["pm_ref_label"]
    if pm_ref_x is not None and pm_ref_label:
        ax.axvline(pm_ref_x, color="#38bdf8", linestyle=":", linewidth=1.1, alpha=0.8, zorder=2)
        ha_ref = "right" if pm_ref_x > max_x * 0.35 else "left"
        dx_ref = -max_x * 0.01 if ha_ref == "right" else max_x * 0.01
        ax.text(pm_ref_x + dx_ref, -0.58, pm_ref_label, ha=ha_ref, va="bottom", color="#7dd3fc", fontsize=8.5, fontweight="bold")

    ax.set_yticks(np.arange(len(stages)))
    ax.set_yticklabels([s[0] for s in stages], color="#e5e7eb", fontsize=9)
    ax.set_xlim(0, max_x)
    ax.set_ylim(len(stages) - 0.35, -0.88 if pm_ref_x is not None else -0.55)
    _style_axes(ax, horizontal=True, xlabel=model["x_label"], x_fontsize=9.0)

    focus_summary = " · ".join(case_label_lines(tc, common_set))
    wf_pills: list[PillItem] = [
        (f"Case #{tc['id']}: {focus_summary}", {"fc": "#022c22", "ec": "#047857", "color": "#6ee7b7"}),
        *auto_pills,
    ]
    _finalize_figure(fig, ax, cfg, wf_pills, footer_note=model["footer_note"], footer_style=model["footer_style"])


def _draw_waterfall_stacked(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    plot_cases = [c for c in cases if c.get("pipeline_breakdown")]
    if not plot_cases:
        _draw_empty_message(fig, cfg.title, "No selected cases have pipeline breakdown data.")
        return

    ax = _setup_canvas(fig)
    models = [_build_pipeline_model(tc) for tc in plot_cases]
    used_keys: set[str] = set()
    for m in models:
        for k, _, w, _ in m["forward"]:
            if w > 0.001:
                used_keys.add(k)
        if m["pullback"] is not None:
            used_keys.add("warp_savings")

    has_any_warp = "warp_savings" in used_keys
    any_split_os = "os_sampling" in used_keys
    max_x = max(
        (max(m["total_val"], sum(w for _, _, w, _ in m["forward"])) for m in models),
        default=10.0,
    ) * (1.30 if has_any_warp else 1.18)

    bar_h = 0.56
    for idx, m in enumerate(models):
        left = 0.0
        pb = m["pullback"]
        for key, _, width, color in m["forward"]:
            if width <= 0.001:
                continue
            ax.barh(
                idx, width, left=left, height=bar_h, color=color, edgecolor="#2b2b2b",
                linewidth=0.8, hatch="//" if key == "osltt_unsplit" else None, zorder=3,
            )
            seg_mid = left + width / 2.0
            covered_by_warp = pb is not None and seg_mid >= (pb[0] - max_x * 0.025)
            if width >= max_x * 0.08 and not covered_by_warp:
                ax.text(
                    seg_mid, idx, f"{width:.1f}", ha="center", va="center",
                    color="#ffffff" if _is_dark_hex(color) else "#0f172a", fontsize=8.5, fontweight="bold", zorder=5,
                )
            left += width

        if pb is not None:
            e2e_x, saved_w = pb[0], max(0.0, left - pb[0])
            if saved_w > 0.05:
                ax.barh(
                    idx, saved_w, left=e2e_x, height=bar_h, color="#082f49", edgecolor="#22d3ee",
                    linewidth=1.3, hatch="///", alpha=0.68, zorder=6,
                )
                ax.plot([e2e_x, e2e_x], [idx - bar_h / 2.0 - 0.07, idx + bar_h / 2.0 + 0.07], color="#34d399", linewidth=2.4, zorder=7)
                if saved_w >= max_x * 0.12:
                    ax.text(
                        e2e_x + saved_w / 2.0, idx, f"← -{saved_w:.1f}", ha="center", va="center",
                        color="#cffafe", fontsize=8.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.14", fc="#082f49", ec="none", alpha=0.88), zorder=8,
                    )

        end_x = max(left, m["total_val"])
        ax.text(
            end_x + max_x * 0.012, idx, m["stacked_tot_txt"], ha="left", va="center",
            color="#67e8f9" if pb is not None else "#f8fafc", fontsize=9.2, fontweight="bold", zorder=7,
        )

    ax.set_yticks(np.arange(len(plot_cases)))
    ax.set_yticklabels([_resolve_label(tc, common_set, cfg.custom_labels) for tc in plot_cases], color="#e5e7eb", fontsize=9)
    ax.set_xlim(0, max_x)
    _style_axes(ax, horizontal=True, xlabel="Pipeline Stage Breakdown (Mean ms · lower is better)")

    legend_handles = []
    for key, leg_lbl, color in _STACKED_LEGEND_SPECS:
        if key not in used_keys:
            continue
        display_lbl = "Game CPU (PM)" if (key == "game_cpu" and any_split_os) else leg_lbl
        if key == "warp_savings":
            legend_handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#082f49", edgecolor="#22d3ee", hatch="///", label=display_lbl))
        else:
            legend_handles.append(
                plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="#2b2b2b", hatch="//" if key == "osltt_unsplit" else None, label=display_lbl)
            )
    if legend_handles:
        ax.legend(
            handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 1.02),
            ncol=min(len(legend_handles), 4), frameon=True, facecolor="#2b2b2b",
            edgecolor="#525252", labelcolor="#e5e7eb", fontsize=8.2,
        )

    _finalize_figure(fig, ax, cfg, auto_pills)


def _draw_pipeline_waterfall(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    if cfg.waterfall_layout == "stacked":
        _draw_waterfall_stacked(fig, cases, common_set, auto_pills, cfg)
    else:
        _draw_waterfall_stepped(fig, cases, common_set, auto_pills, cfg)


def draw_chart(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    renderers = {
        "bars": _draw_horizontal_bars,
        "vbars": _draw_vertical_bars,
        "range": _draw_range_plot,
        "waterfall": _draw_pipeline_waterfall,
    }
    renderer = renderers.get(cfg.chart_type, _draw_horizontal_bars)
    renderer(fig, cases, common_set, auto_pills, cfg)
