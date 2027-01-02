from __future__ import annotations

import colorsys
from dataclasses import dataclass, field
import math
from pathlib import Path
import textwrap
from typing import Any

from matplotlib import font_manager as fm, patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.legend_handler import HandlerBase, HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from scipy.interpolate import PchipInterpolator

from analysis.invariants import (
    analyze_case_invariants,
    denoiser_stages_for_case,
    fg_stages_or_fallback,
    format_upscaling_stage_label,
    format_vsync_label,
    short_tech_pill_name,
    upscaling_stages_for_case,
)
from analysis.settings import format_setting_token, parse_json_dict
from analysis.metrics import get_metric_spec
from analysis.laft import (
    DEFAULT_LAFT_PRESET,
    LAFT_PRESETS,
    generate_laft_iso_contours,
    is_laft_contour_pair,
    normalize_laft_preset,
)
from analysis.pareto import (
    PARETO_AXIS_METRICS,
    compute_pareto_frontier_2d,
    compute_pareto_frontier_3d,
    compute_weighted_scores,
    extract_case_pareto_metrics,
    extract_effective_fps,
    format_pareto_metric,
    resolve_pareto_laft_latency_stage,
)
from analysis.sc_telemetry import build_sc_chart_studio_pill
from stats import (
    compute_cluster_ci95,
    compute_metric_omnibus,
    compute_pooled_ci95,
    compute_project_omnibus,
    compute_series_ci95,
    summarize_ci_moe,
    summarize_run_counts,
)
from ui.colors import (
    APP_BAND_TINTS,
    PIPELINE_STAGE_COLORS,
    bar_color_for_case,
    contrast_vendor_color,
    contrasting_ink,
    resolve_scaling_series_colors,
    resolve_vendor_colors as _resolve_vendor_colors_core,
    vendor_family_for_tech,
    vendor_pill_style,
)
from ui.helpers import (
    extract_stage_facet_tokens,
    fg_factor_label,
    fg_stages_for_case,
    fg_title,
    fg_version_parts,
    fmt_p,
    format_cap,
    format_fg_version_tag,
    format_quality_preset,
    has_reprojection_warp,
    parse_extra,
    stimulus_label,
)
from ui.theme import (
    BUNDLED_FONTS_DIR,
    CHART_THEME_DARK,
    CHART_THEME_LABELS,
    CHART_THEME_LIGHT,
    CHART_THEME_VIDEO_OVERLAY,
    FONT_FAMILY_NAME,
    get_chart_palette,
    normalize_chart_theme,
)


def _register_bundled_fonts(fonts_dir: Path | None = None) -> list[Path]:
    """Idempotently register bundled TTF fonts in Matplotlib and configure the sans-serif stack."""
    target_dir = (fonts_dir if fonts_dir is not None else BUNDLED_FONTS_DIR).resolve()
    registered: list[Path] = []
    if target_dir.is_dir():
        existing_fnames = {
            str(Path(entry.fname).resolve())
            for entry in fm.fontManager.ttflist
            if getattr(entry, "fname", None)
        }
        for ttf_path in sorted(target_dir.glob("*.ttf")):
            resolved = ttf_path.resolve()
            if str(resolved) not in existing_fnames:
                fm.fontManager.addfont(str(resolved))
                existing_fnames.add(str(resolved))
            registered.append(resolved)

    fallback_stack = [FONT_FAMILY_NAME, "DejaVu Sans", "sans-serif"]
    plt.rcParams["font.family"] = fallback_stack
    plt.rcParams["font.sans-serif"] = fallback_stack
    return registered


_register_bundled_fonts()


def _studio_metric_entry(
    *,
    label: str,
    suffix: str,
    fmt: str,
    unit_family: str,
    short_label: str | None = None,
    metric_id: str | None = None,
    higher_is_better: bool | None = None,
    include_direction: bool = True,
    is_latency: bool | None = None,
    pct_scale: bool = False,
) -> dict[str, Any]:
    spec = get_metric_spec(metric_id) if metric_id else None
    hib = spec.higher_is_better if spec is not None else bool(higher_is_better)
    dir_hint = spec.direction_hint if spec is not None else ("higher is better" if hib else "lower is better")
    lat_flag = spec.is_latency if (spec is not None and is_latency is None) else bool(is_latency)
    axis = f"{label}\n{dir_hint}" if include_direction else label
    v_axis = f"{label} — {dir_hint}" if include_direction else label
    entry: dict[str, Any] = {
        "metric_id": spec.id if spec is not None else None,
        "label": label,
        "short_label": short_label or label,
        "unit_family": unit_family,
        "axis": axis,
        "v_axis": v_axis,
        "fmt": fmt,
        "suffix": suffix,
        "unit": spec.unit if spec is not None else suffix.strip(),
        "is_latency": lat_flag,
        "higher_is_better": hib,
        "direction_hint": dir_hint if include_direction else "",
    }
    if pct_scale:
        entry["pct_scale"] = True
    return entry


METRIC_SPECS: dict[str, dict[str, Any]] = {
    "geomean": _studio_metric_entry(
        label="Latency · Geomean (ms)",
        short_label="Latency Geomean",
        suffix=" ms",
        fmt="{:.2f}",
        unit_family="time_ms",
        metric_id="osltt_stock_ms",
    ),
    "mean": _studio_metric_entry(
        label="Latency · Mean (ms)",
        short_label="Latency Mean",
        suffix=" ms",
        fmt="{:.2f}",
        unit_family="time_ms",
        metric_id="osltt_stock_ms",
    ),
    "median": _studio_metric_entry(
        label="Latency · Median (ms)",
        short_label="Latency Median",
        suffix=" ms",
        fmt="{:.2f}",
        unit_family="time_ms",
        metric_id="osltt_stock_ms",
    ),
    "latency_p95_ms": _studio_metric_entry(
        label="Latency · P95 (ms)",
        short_label="Latency P95",
        suffix=" ms",
        fmt="{:.2f}",
        unit_family="time_ms",
        metric_id="osltt_stock_ms",
        is_latency=True,
    ),
    "avg_frametime_ms": _studio_metric_entry(
        label="Frametime · Avg (ms)",
        short_label="Avg FT",
        suffix=" ms",
        fmt="{:.2f}",
        unit_family="time_ms",
        metric_id="pm_frametime_display_ms",
        is_latency=False,
    ),
    "p99_frametime_ms": _studio_metric_entry(
        label="Frametime · P99 (ms)",
        short_label="P99 FT",
        suffix=" ms",
        fmt="{:.2f}",
        unit_family="time_ms",
        higher_is_better=False,
        is_latency=False,
    ),
    "laft_ms": _studio_metric_entry(
        label="LAFT (ms)",
        short_label="LAFT",
        suffix=" ms",
        fmt="{:.2f}",
        unit_family="time_ms",
        higher_is_better=False,
        is_latency=False,
    ),
    "displayed_fps": _studio_metric_entry(
        label="Displayed FPS",
        short_label="Avg FPS",
        suffix=" FPS",
        fmt="{:.1f}",
        unit_family="fps",
        metric_id="pm_fps_display",
    ),
    "p1_low_fps": _studio_metric_entry(
        label="1% Low FPS",
        short_label="1% Low FPS",
        suffix=" FPS",
        fmt="{:.1f}",
        unit_family="fps",
        metric_id="pm_fps_1pct_low_display",
    ),
    "p01_low_fps": _studio_metric_entry(
        label="0.1% Low FPS",
        short_label="0.1% Low FPS",
        suffix=" FPS",
        fmt="{:.1f}",
        unit_family="fps",
        metric_id="pm_fps_01pct_low_display",
    ),
    "presented_fps": _studio_metric_entry(
        label="Presented FPS",
        short_label="Presented FPS",
        suffix=" FPS",
        fmt="{:.1f}",
        unit_family="fps",
        metric_id="pm_fps_present",
    ),
    "gpu_power_w": _studio_metric_entry(
        label="GPU Power (W)",
        short_label="GPU Power",
        suffix=" W",
        fmt="{:.0f}",
        unit_family="power_w",
        metric_id="pm_gpu_power_w",
    ),
    "fps_per_watt": _studio_metric_entry(
        label="Efficiency (FPS/W)",
        short_label="FPS/W",
        suffix=" FPS/W",
        fmt="{:.2f}",
        unit_family="efficiency_fps_w",
        higher_is_better=True,
        is_latency=False,
    ),
    "mj_per_frame": _studio_metric_entry(
        label="Energy / Frame (mJ)",
        short_label="Energy/Frame",
        suffix=" mJ",
        fmt="{:.0f}",
        unit_family="energy_mj",
        metric_id="pm_energy_per_frame_mj",
    ),
    "gpu_load_pct": _studio_metric_entry(
        label="GPU Load (%)",
        short_label="GPU Load",
        suffix="%",
        fmt="{:.1f}",
        unit_family="pct",
        higher_is_better=False,
        is_latency=False,
        pct_scale=True,
    ),
    "gpu_busy_pct": _studio_metric_entry(
        label="GPU Busy (%)",
        short_label="GPU Busy",
        suffix="%",
        fmt="{:.1f}",
        unit_family="pct",
        higher_is_better=False,
        is_latency=False,
        pct_scale=True,
    ),
    "gpu_work_index_pct": _studio_metric_entry(
        label="GPU Work Index (%)",
        short_label="GPU Work Index",
        suffix="%",
        fmt="{:.1f}",
        unit_family="pct",
        higher_is_better=False,
        is_latency=False,
        pct_scale=True,
    ),
    "clock_norm_load_pct": _studio_metric_entry(
        label="Clock-Normalized Load (%)",
        short_label="Clock-Norm Load",
        suffix="%",
        fmt="{:.1f}",
        unit_family="pct",
        higher_is_better=False,
        is_latency=False,
        pct_scale=True,
    ),
    "gpu_clock_mhz": _studio_metric_entry(
        label="GPU Clock (MHz)",
        short_label="GPU Clock",
        suffix=" MHz",
        fmt="{:.0f}",
        unit_family="clock_mhz",
        higher_is_better=True,
        include_direction=False,
        is_latency=False,
    ),
    "vram_used_mb": _studio_metric_entry(
        label="VRAM Used (MB)",
        short_label="VRAM Used",
        suffix=" MB",
        fmt="{:.0f}",
        unit_family="memory_mb",
        higher_is_better=False,
        is_latency=False,
    ),
}

TELEMETRY_KEYS = (
    "displayed_fps",
    "p1_low_fps",
    "p01_low_fps",
    "presented_fps",
    "avg_frametime_ms",
    "p99_frametime_ms",
    "laft_ms",
    "gpu_power_w",
    "fps_per_watt",
    "mj_per_frame",
    "gpu_load_pct",
    "gpu_busy_pct",
    "gpu_clock_mhz",
    "gpu_work_index_pct",
    "clock_norm_load_pct",
    "vram_used_mb",
)

SETTINGS_DISPLAY_OPTIONS: dict[str, str] = {
    "preset_overrides": "Preset + Overrides",
    "preset_only": "Preset Only",
    "all_settings": "All Settings",
}

SUBBAR_TEXTURE_MODE_OPTIONS: dict[str, str] = {
    "solid": "Solid (No Texture)",
    "subtle": "Subtle Hatch",
    "bold": "Bold Hatch",
    "custom": "Custom",
}

CUSTOM_HATCH_PATTERN_OPTIONS: dict[str, str] = {
    "none": "None",
    "diag": "Diagonal (//)",
    "rdiag": "Reverse (\\\\)",
    "cross": "Crosshatch (xx)",
    "dots": "Dots (..)",
    "vert": "Vertical (||)",
}

_CUSTOM_HATCH_TOKEN_TO_MPL: dict[str, str] = {
    "none": "",
    "": "",
    "diag": "//",
    "//": "//",
    "///": "///",
    "rdiag": "\\\\",
    "\\\\": "\\\\",
    "cross": "xx",
    "xx": "xx",
    "xxx": "xxx",
    "dots": "..",
    "..": "..",
    "...": "...",
    "vert": "||",
    "||": "||",
}

DEFAULT_TEXTURE_OPACITY_BY_MODE: dict[str, float] = {
    "solid": 0.0,
    "subtle": 0.35,
    "bold": 0.75,
    "custom": 0.45,
}

VALUE_LABEL_PLACEMENT_OPTIONS: dict[str, str] = {
    "auto": "Auto (Inside)",
    "outside": "Outside Right",
    "inside": "Inside Bar",
}

_SUBTLE_HATCH_CYCLE: tuple[str, ...] = ("", "//", "xx", "..")
_BOLD_HATCH_CYCLE: tuple[str, ...] = ("", "///", "xxx", "...")
_DEFAULT_CUSTOM_TOKENS: tuple[str, ...] = ("none", "diag", "cross", "dots")

MAX_ADDITIONAL_BAR_METRICS = 3


def resolve_subbar_textures(
    series_count: int,
    texture_mode: str = "subtle",
    texture_opacity: float | None = None,
    custom_patterns: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Resolve per-series hatch pattern, stroke opacity, and hairline width for grouped bars."""
    n = max(0, int(series_count))
    if n == 0:
        return []
    mode = str(texture_mode or "subtle").strip().lower()
    if mode not in SUBBAR_TEXTURE_MODE_OPTIONS:
        mode = "subtle"

    if mode == "solid":
        return [{"pattern": "", "opacity": 0.0, "linewidth": 0.0} for _ in range(n)]

    raw_op = DEFAULT_TEXTURE_OPACITY_BY_MODE[mode] if texture_opacity is None else float(texture_opacity)
    opacity = max(0.10, min(1.0, raw_op))

    out: list[dict[str, Any]] = []
    if mode == "subtle":
        for idx in range(n):
            pat = _SUBTLE_HATCH_CYCLE[idx] if idx < len(_SUBTLE_HATCH_CYCLE) else _SUBTLE_HATCH_CYCLE[1 + (idx - 1) % 3]
            out.append({"pattern": pat, "opacity": opacity if pat else 0.0, "linewidth": 0.65 if pat else 0.0})
        return out

    if mode == "bold":
        for idx in range(n):
            pat = _BOLD_HATCH_CYCLE[idx] if idx < len(_BOLD_HATCH_CYCLE) else _BOLD_HATCH_CYCLE[1 + (idx - 1) % 3]
            out.append({"pattern": pat, "opacity": opacity if pat else 0.0, "linewidth": 0.95 if pat else 0.0})
        return out

    # Custom per-series patterns (bounds-safe if series are added/removed)
    raw_list = list(custom_patterns or ())
    for idx in range(n):
        if idx < len(raw_list):
            tok = str(raw_list[idx] or "none").strip().lower()
        else:
            tok = _DEFAULT_CUSTOM_TOKENS[idx % len(_DEFAULT_CUSTOM_TOKENS)]
        pat = _CUSTOM_HATCH_TOKEN_TO_MPL.get(tok, "")
        out.append({"pattern": pat, "opacity": opacity if pat else 0.0, "linewidth": 0.75 if pat else 0.0})
    return out


def _hatch_stroke_rgba(bar_hex: str, opacity: float) -> tuple[float, float, float, float]:
    """Choose a subtle adaptive hatch stroke RGBA that complements bright or dark bar fills."""
    op = max(0.0, min(1.0, float(opacity)))
    try:
        r, g, b, _ = to_rgba(bar_hex)
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    except Exception:
        lum = 0.5
    if lum >= 0.30:
        return (12.0 / 255.0, 18.0 / 255.0, 28.0 / 255.0, op)
    return (240.0 / 255.0, 245.0 / 255.0, 252.0 / 255.0, min(1.0, op * 0.92))


def get_compatible_grouped_metrics(primary_metric_key: str) -> list[dict[str, Any]]:
    """Return valid additional bar metrics sharing the same unit family as `primary_metric_key`."""
    prim = METRIC_SPECS.get(primary_metric_key)
    if not prim:
        return []
    fam = str(prim.get("unit_family") or "")
    if not fam:
        return []
    out: list[dict[str, Any]] = []
    for k, spec in METRIC_SPECS.items():
        if k == primary_metric_key:
            continue
        if str(spec.get("unit_family") or "") == fam:
            out.append(
                {
                    "key": k,
                    "label": str(spec["label"]),
                    "short_label": str(spec.get("short_label") or spec["label"]),
                    "unit_family": fam,
                }
            )
    return out


def get_quick_grouped_combos(primary_metric_key: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return contextual 1-click grouped-bar combo chips for `primary_metric_key`."""
    prim = METRIC_SPECS.get(primary_metric_key)
    if not prim:
        return []
    fam = str(prim.get("unit_family") or "")
    compat_keys = {m["key"] for m in get_compatible_grouped_metrics(primary_metric_key)}

    candidates: list[tuple[str, tuple[str, ...]]] = []
    if fam == "fps":
        candidates = [
            ("+ 1% Low", ("p1_low_fps",)),
            ("+ 1% & 0.1% Low", ("p1_low_fps", "p01_low_fps")),
        ]
    elif fam == "time_ms":
        if primary_metric_key in ("avg_frametime_ms", "p99_frametime_ms", "laft_ms"):
            candidates = [
                ("+ P99 & LAFT", ("p99_frametime_ms", "laft_ms")),
                ("+ P99", ("p99_frametime_ms",)),
            ]
        else:
            candidates = [
                ("+ P95", ("latency_p95_ms",)),
                ("+ Median & P95", ("median", "latency_p95_ms")),
            ]
    return [
        (lbl, tuple(k for k in keys if k in compat_keys))
        for lbl, keys in candidates
        if all(k in compat_keys for k in keys) and keys
    ]


def resolve_additional_bar_metrics(primary_metric_key: str, raw_extras: list[str] | tuple[str, ...] | None) -> list[str]:
    """Filter, deduplicate, and cap additional grouped bar metrics to the primary metric's unit family."""
    compat = {m["key"] for m in get_compatible_grouped_metrics(primary_metric_key)}
    out: list[str] = []
    for k in (raw_extras or ()):
        ks = str(k or "").strip()
        if ks in compat and ks not in out:
            out.append(ks)
        if len(out) >= MAX_ADDITIONAL_BAR_METRICS:
            break
    return out

PillItem = str | tuple[str, dict[str, str]]

PILL_GROUPS: tuple[tuple[str, str], ...] = (
    ("workload", "Workload"),
    ("display_sync", "Display & Sync"),
    ("app_settings", "App Settings"),
    ("system_os", "System & OS"),
    ("tech_versions", "Tech Versions"),
    ("stats", "Stats"),
)
OPTIONAL_PILL_GROUPS: tuple[tuple[str, str], ...] = (
    ("sc_telemetry", "Star Citizen"),
)
DEFAULT_PILL_GROUPS: tuple[str, ...] = tuple(k for k, _ in (*PILL_GROUPS, *OPTIONAL_PILL_GROUPS))


@dataclass
class ChartConfig:
    chart_type: str = "bars"
    metric: str = "geomean"
    latency_stage: str = "AUTO"  # 'AUTO' | 'END_TO_END' | 'END_TO_END_CENTROID' | 'END_TO_END_T50' | 'END_TO_END_T90' | 'PC_LATENCY'
    overlay_metric: str = "none"
    connect_overlay: bool = True
    bar_style: str = "vendor"
    bar_error_bars: str = "ci95"  # 'ci95' | 'sd' | 'both' | 'off'
    show_bar_ci_text: bool = False
    range_show_ci: bool = True
    vendor_color_shift: bool = False
    vendor_shift_mode: str = "hue"  # 'hue' | 'saturation' | 'luminosity'
    vendor_shift_direction: int = 1  # -1 (negative) | 0 (centered ±) | 1 (positive)
    vendor_shift_magnitude: float = 0.45
    title: str = ""
    subtitle: str = ""
    subtitle_mode: str = "auto"
    settings_display: str = "preset_overrides"  # 'preset_overrides' | 'preset_only' | 'all_settings'
    pill_groups: set[str] = field(default_factory=lambda: set(DEFAULT_PILL_GROUPS))
    additional_bar_metrics: list[str] = field(default_factory=list)
    subbar_texture_mode: str = "subtle"  # 'solid' | 'subtle' | 'bold' | 'custom'
    subbar_texture_opacity: float = 0.35  # 0.10..1.00
    subbar_custom_patterns: list[str] = field(default_factory=lambda: list(_DEFAULT_CUSTOM_TOKENS))
    bar_label_placement: str = "auto"  # 'auto' | 'outside' | 'inside'
    waterfall_layout: str = "stepped"  # 'stepped' | 'stacked'
    waterfall_case_id: int | None = None
    scaling_group_by: str = "auto"  # 'auto' | 'model_version' | 'app_version' | 'quality_preset' | 'capture_api' | 'queue_target'
    scaling_curve_style: str = "smooth"  # 'smooth' | 'linear'
    scaling_baseline_mode: str = "reference"  # 'reference' | 'anchor' | 'off'
    scaling_color_style: str = "vendor"  # 'vendor' | 'palette' | 'custom'
    scaling_show_values: bool = True
    scaling_bands_show_center: bool = True
    scaling_bands_show_ci_text: bool = False
    scaling_bands_opacity: float = 0.05
    pareto_x_metric: str = "effective_fps"
    pareto_y_metric: str = "latency_geomean_ms"
    pareto_third_dim: str = "none"  # 'none' | 'gpu_power_w' | 'weighted_score' | 'pareto_3d'
    pareto_w_latency: int = 50
    pareto_w_fps: int = 35
    pareto_w_power: int = 15
    pareto_error_bars: str = "off"  # 'off' | 'frontier' | 'all'
    pareto_error_bar_type: str = "ci95"  # 'ci95' | 'sd' | 'both'
    pareto_show_trajectories: bool = True
    pareto_show_baseline: bool = True
    pareto_show_labels: bool = True
    pareto_laft_preset: str = DEFAULT_LAFT_PRESET  # 'latency_first' | 'balanced' | 'smoothness_first'
    pareto_show_laft_contours: bool = False
    ui_density: str = "comfortable"
    y_min: float | None = None
    y_max: float | None = None
    dark_mode: bool = True
    chart_theme: str = ""  # '' (infer from dark_mode) | 'dark' | 'light' | 'video_overlay'
    custom_labels: dict[int, str] = field(default_factory=dict)
    custom_colors: dict[int, str] = field(default_factory=dict)
    custom_series_colors: dict[str, str] = field(default_factory=dict)


def resolve_chart_theme(cfg: ChartConfig) -> str:
    """Resolve effective chart theme id ('dark' | 'light' | 'video_overlay') from ChartConfig."""
    return normalize_chart_theme(cfg.chart_theme or None, dark_mode=bool(cfg.dark_mode))


def is_transparent_chart_theme(cfg: ChartConfig) -> bool:
    return resolve_chart_theme(cfg) == CHART_THEME_VIDEO_OVERLAY


def _palette_for_cfg(cfg: ChartConfig) -> dict[str, Any]:
    return get_chart_palette(
        dark=bool(cfg.dark_mode),
        density=cfg.ui_density,
        theme=resolve_chart_theme(cfg),
    )


# --- Metric, Facet & Label Helpers ---


def active_latency_stats(tc: dict[str, Any], latency_stage: str = "AUTO") -> dict[str, Any] | None:
    if latency_stage == "AUTO":
        st = tc.get("stats")
        return st if st and st.get("count") else None
    stage_stats = (tc.get("stage_stats") or {}).get(latency_stage)
    return stage_stats if stage_stats and stage_stats.get("count") else None


_DERIVED_E2E_STAGES = ("END_TO_END_CENTROID", "END_TO_END_T50", "END_TO_END_T90")


def _active_omnibus_group(tc: dict[str, Any], latency_stage: str = "AUTO") -> dict[str, Any] | None:
    if latency_stage in ("END_TO_END", *_DERIVED_E2E_STAGES, "PC_LATENCY"):
        stage_groups = tc.get("_stage_omnibus_groups")
        if isinstance(stage_groups, dict):
            g = stage_groups.get(latency_stage)
            if isinstance(g, dict):
                return g
            if latency_stage in stage_groups:
                return None
        if latency_stage in _DERIVED_E2E_STAGES:
            return None
        want_cls = "HARDWARE_MEASUREMENT" if latency_stage == "END_TO_END" else "SOFTWARE_ESTIMATE"
        og = tc.get("_omnibus_group")
        if isinstance(og, dict) and og.get("measurement_class") == want_cls:
            return og
        return None
    og = tc.get("_omnibus_group")
    return og if isinstance(og, dict) else None


def active_latency_run_count(tc: dict[str, Any], latency_stage: str = "AUTO") -> int:
    """Return the number of independent runs contributing valid latency samples for `latency_stage`."""
    g = _active_omnibus_group(tc, latency_stage)
    if g is not None:
        if g.get("run_count") is not None:
            return max(0, int(g["run_count"]))
        return len(g.get("run_medians") or ())
    st = active_latency_stats(tc, latency_stage)
    if st and int(st.get("count") or 0) > 0:
        rc = tc.get("run_count")
        if rc is not None:
            return max(0, int(rc))
    return 0


def _format_runs_clause(run_summary: dict[str, int]) -> str:
    total_runs = int(run_summary.get("total_runs") or 0)
    if total_runs <= 0:
        return ""
    noun = "run" if total_runs == 1 else "runs"
    cases_with_runs = int(run_summary.get("cases_with_runs") or 0)
    min_r = int(run_summary.get("min_runs_per_case") or 0)
    max_r = int(run_summary.get("max_runs_per_case") or 0)
    if cases_with_runs >= 2 and min_r > 0 and max_r > 0:
        per_case = f"{min_r}/case" if min_r == max_r else f"{min_r}–{max_r}/case"
        return f"{total_runs:,} {noun} ({per_case})"
    return f"{total_runs:,} {noun}"


def active_latency_ci95(
    tc: dict[str, Any],
    metric: str = "geomean",
    latency_stage: str = "AUTO",
) -> tuple[float, float, float] | None:
    """Return cluster-aware 95% CI `(err_low, err_high, half_width_ms)` for a latency case."""
    st = active_latency_stats(tc, latency_stage)
    if not st:
        return None

    if metric == "geomean":
        gm = st.get("geomean")
        gm_lo = st.get("geomean_ci_low")
        gm_hi = st.get("geomean_ci_high")
        if gm is not None and gm_lo is not None and gm_hi is not None:
            val = float(gm)
            lo = max(0.0, val - float(gm_lo))
            hi = max(0.0, float(gm_hi) - val)
            if math.isfinite(lo) and math.isfinite(hi):
                return (lo, hi, 0.5 * (lo + hi))

    moe = st.get("ci_95_moe_ms")
    if moe is not None and math.isfinite(float(moe)) and float(moe) >= 0.0:
        m = float(moe)
        return (m, m, m)

    # Fallback for synthetic/legacy test case dicts lacking precomputed cluster CI fields
    og = _active_omnibus_group(tc, latency_stage)
    if og is not None:
        rmeds = og.get("run_medians") or ()
        if len(rmeds) >= 2:
            ci = compute_cluster_ci95([[float(m)] for m in rmeds])
            if metric == "geomean" and ci["geomean_ms"] is not None and ci["geomean_ci_low"] is not None and ci["geomean_ci_high"] is not None:
                lo = max(0.0, float(ci["geomean_ms"]) - float(ci["geomean_ci_low"]))
                hi = max(0.0, float(ci["geomean_ci_high"]) - float(ci["geomean_ms"]))
                if math.isfinite(lo) and math.isfinite(hi):
                    return (lo, hi, 0.5 * (lo + hi))
            if ci["moe_95_ms"] is not None and math.isfinite(float(ci["moe_95_ms"])):
                m = max(0.0, float(ci["moe_95_ms"]))
                return (m, m, m)

    pooled = compute_pooled_ci95(st.get("stddev"), st.get("count"))
    if pooled is not None:
        return (pooled, pooled, pooled)
    return None


def active_metric_ci95(
    tc: dict[str, Any],
    metric: str = "geomean",
    latency_stage: str = "AUTO",
) -> tuple[float, float, float] | None:
    """Return `(err_low, err_high, half_width)` 95% CI for any latency or telemetry metric."""
    spec = METRIC_SPECS.get(metric)
    if not spec or spec.get("is_latency"):
        return active_latency_ci95(tc, metric, latency_stage)
    run_vals = (tc.get("telemetry_run_values") or {}).get(metric)
    t_stats = (tc.get("telemetry_stats") or {}).get(metric) or {}
    moe = compute_series_ci95(
        run_vals,
        stddev=t_stats.get("stddev"),
        count=t_stats.get("count"),
    )
    if moe is not None and math.isfinite(moe) and moe >= 0.0:
        return (moe, moe, moe)
    return None


def _format_ci_moe_value(val: float, metric: str = "geomean") -> str:
    spec = METRIC_SPECS.get(metric)
    if not spec or spec.get("is_latency"):
        return f"{float(val):.2f}"
    fmt = str(spec.get("fmt") or "{:.2f}")
    if fmt == "{:.0f}":
        return f"{float(val):.1f}"
    return fmt.format(float(val))


def _format_ci_moe_pill(moe_summary: dict[str, Any], metric: str = "geomean") -> str:
    cnt = int(moe_summary.get("count") or 0)
    lo = moe_summary.get("min_moe")
    hi = moe_summary.get("max_moe")
    if cnt <= 0 or lo is None or hi is None:
        return ""
    spec = METRIC_SPECS.get(metric)
    suffix = str(spec.get("suffix") or " ms") if spec else " ms"
    lo_s = _format_ci_moe_value(float(lo), metric)
    hi_s = _format_ci_moe_value(float(hi), metric)
    if cnt == 1 or lo_s == hi_s:
        return f"95% CI MoE: ±{hi_s}{suffix}"
    return f"95% CI MoE: ±{lo_s}–{hi_s}{suffix}"


def active_metric_stats(
    tc: dict[str, Any], metric: str, latency_stage: str = "AUTO"
) -> dict[str, Any] | None:
    """Return distribution stats (count, mean/geomean/median, min, max, stddev) for any primary metric."""
    spec = METRIC_SPECS.get(metric)
    if not spec or spec.get("is_latency"):
        return active_latency_stats(tc, latency_stage)
    t_stats = (tc.get("telemetry_stats") or {}).get(metric)
    if isinstance(t_stats, dict) and t_stats.get("count"):
        return t_stats
    val = extract_metric(tc, metric, latency_stage)
    if val is None:
        return None
    fv = float(val)
    return {
        "count": 1,
        "geomean": fv,
        "mean": fv,
        "median": fv,
        "min": fv,
        "max": fv,
        "stddev": 0.0,
        "p5": fv,
        "p95": fv,
    }


def extract_metric(tc: dict[str, Any], metric: str, latency_stage: str = "AUTO") -> float | None:
    if metric in ("geomean", "mean", "median"):
        st = active_latency_stats(tc, latency_stage)
        if not st:
            return None
        val = st.get(metric)
        if val is None:
            val = st.get("geomean") or st.get("median")
        return float(val) if val is not None else None
    if metric == "latency_p95_ms":
        st = active_latency_stats(tc, latency_stage)
        if not st:
            return None
        val = st.get("p95")
        return float(val) if val is not None and float(val) > 0 else None
    if metric == "avg_frametime_ms":
        for k in ("avg_disp_ms", "avg_ft_ms", "avg_present_ms"):
            v = tc.get(k)
            if v is not None and float(v) > 0:
                return float(v)
        return None
    if metric == "p99_frametime_ms":
        for k in ("p99_disp_ms", "p99_ft_ms", "p99_present_ms"):
            v = tc.get(k)
            if v is not None and float(v) > 0:
                return float(v)
        p1 = tc.get("p1_low_fps")
        return (1000.0 / float(p1)) if (p1 is not None and float(p1) > 0) else None
    if metric == "laft_ms":
        pm = extract_case_pareto_metrics(tc, latency_stage=latency_stage)
        v = pm.get("laft_ms")
        return float(v) if v is not None and float(v) > 0 else None
    if metric == "p1_low_fps":
        v = tc.get("p1_low_fps")
        if v is not None and float(v) > 0:
            return float(v)
        p99 = tc.get("p99_disp_ms") or tc.get("p99_ft_ms") or tc.get("p99_present_ms")
        return (1000.0 / float(p99)) if (p99 is not None and float(p99) > 0) else None
    if metric == "p01_low_fps":
        v = tc.get("p01_low_fps")
        if v is not None and float(v) > 0:
            return float(v)
        p999 = tc.get("p999_disp_ms") or tc.get("p999_ft_ms") or tc.get("p999_present_ms")
        return (1000.0 / float(p999)) if (p999 is not None and float(p999) > 0) else None
    if metric == "fps_per_watt":
        v = tc.get("fps_per_watt")
        if v is not None and float(v) > 0:
            return float(v)
        fps = extract_effective_fps(tc)
        pwr = tc.get("avg_gpu_power_w")
        return (fps / float(pwr)) if (fps is not None and pwr is not None and float(pwr) > 0) else None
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
    if metric == "gpu_clock_mhz":
        v = tc.get("avg_gpu_clock_mhz")
        return float(v) if v is not None and float(v) > 0 else None
    if metric == "gpu_work_index_pct":
        v = tc.get("gpu_work_index_pct")
        if v is None and isinstance(tc.get("gpu_work_metrics"), dict):
            v = tc["gpu_work_metrics"].get("gpu_work_index_pct")
        return float(v) if v is not None else None
    if metric == "clock_norm_load_pct":
        v = tc.get("clock_norm_load_pct")
        if v is None and isinstance(tc.get("gpu_work_metrics"), dict):
            v = tc["gpu_work_metrics"].get("clock_norm_load_pct")
        return float(v) if v is not None else None
    if metric == "mj_per_frame":
        v = tc.get("mj_per_frame")
        if v is None and isinstance(tc.get("gpu_work_metrics"), dict):
            v = tc["gpu_work_metrics"].get("mj_per_frame")
        if v is not None:
            return float(v)
        pwr = tc.get("avg_gpu_power_w")
        fps = extract_effective_fps(tc)
        if pwr is not None and float(pwr) > 0 and fps is not None and fps > 0:
            return (float(pwr) / fps) * 1000.0
        return None
    if metric == "vram_used_mb":
        v = tc.get("avg_vram_used_mb")
        return float(v) if v is not None and float(v) > 0 else None
    if metric == "presented_fps":
        ms = tc.get("avg_present_ms")
        return (1000.0 / float(ms)) if ms and float(ms) > 0 else None
    if metric == "displayed_fps":
        ms = tc.get("avg_disp_ms")
        if ms and float(ms) > 0:
            return 1000.0 / float(ms)
        v = tc.get("avg_fps")
        return float(v) if v is not None and float(v) > 0 else None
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
    sc_name = str(tc.get("scene_name") or "").strip()
    if sc_name:
        facets["scene"] = sc_name
    if not tc.get("fg_technology"):
        return facets

    facets["fg_tech"] = str(tc["fg_technology"])
    stage_tokens = extract_stage_facet_tokens(
        {
            "technology_name": tc.get("fg_technology"),
            "app_version": tc.get("fg_app_version"),
            "model_version": tc.get("fg_model_version"),
            "extra_params": tc.get("fg_extra_params"),
        }
    )
    for key in ("app_version", "model_version", "capture_api", "queue_target"):
        if key in stage_tokens:
            facets[key] = stage_tokens[key]

    factor = fg_factor_label(tc.get("fg_mode"), tc.get("fg_multiplier"), tc.get("fg_target_fps"))
    if factor:
        facets["factor"] = factor
    return facets


_short_tech_pill_name = short_tech_pill_name
_case_fg_stages_or_fallback = fg_stages_or_fallback


def get_common_fg_props(cases: list[dict[str, Any]]) -> tuple[set[str], list[str]]:
    inv = analyze_case_invariants(cases)
    return inv["fg_common_set"], inv["fg_pills"]


def get_combined_common_props(
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
) -> tuple[set[str], list[str]]:
    inv = analyze_case_invariants(cases, ref_data)
    return inv["common_set"], [*inv["project_labels"], *inv["fg_pills"]]


def case_label_lines(
    tc: dict[str, Any],
    common_set: set[str],
    *,
    invariants: dict[str, Any] | None = None,
) -> list[str]:
    """Build concise multi-line label for a test case using only varying properties."""
    ups_stages = upscaling_stages_for_case(tc)
    den_stages = denoiser_stages_for_case(tc)
    ups_txt = (
        " + ".join(format_upscaling_stage_label(s, invariants=invariants, common_set=common_set) for s in ups_stages)
        if ups_stages and "upscaling" not in common_set
        else ""
    )
    den_txt = (
        " + ".join(format_upscaling_stage_label(s, invariants=invariants, common_set=common_set) for s in den_stages)
        if den_stages and "denoiser" not in common_set
        else ""
    )

    setting_tokens: list[str] = []
    if invariants is not None:
        cid = int(tc["id"]) if tc.get("id") not in (None, "") else -1
        for entry in (invariants.get("case_setting_diffs") or {}).get(cid) or []:
            tok = str(entry.get("token") or "").strip()
            if tok:
                setting_tokens.append(tok)
    else:
        for sk, sv in sorted(parse_json_dict(tc.get("setting_overrides_json")).items()):
            if f"app_setting:{sk}" not in common_set:
                setting_tokens.append(format_setting_token(sk, sv))

    base_fg = fg_title(tc)
    cap_varies_txt = (
        format_cap(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"))
        if ("cap" not in common_set and tc.get("tested_framerate_cap") is not None)
        else ""
    )
    vsync_varies_txt = (
        format_vsync_label(tc.get("tested_v_sync_condition"), tc.get("tested_v_sync_provider"))
        if ("vsync" not in common_set and tc.get("tested_v_sync_condition"))
        else ""
    )
    has_other_distinguishing = bool(
        ups_txt or den_txt or setting_tokens or cap_varies_txt or vsync_varies_txt
    )
    lines: list[str] = []
    if base_fg != "Baseline" or bool(tc.get("is_baseline")) or not has_other_distinguishing:
        lines.append(base_fg)
    if ups_txt:
        lines.append(ups_txt)
    if den_txt:
        lines.append(den_txt)
    if setting_tokens:
        lines.append(" · ".join(setting_tokens))

    app_ver = str(tc.get("app_version_label") or tc.get("app_version") or "").strip()
    if app_ver and "app_version" not in common_set:
        lines.append(f"v{app_ver}")

    sc_name = str(tc.get("scene_name") or "").strip()
    if sc_name and "scene_name" not in common_set:
        lines.append(sc_name)

    stages = _case_fg_stages_or_fallback(tc)
    multi_stage = len(stages) > 1
    ver_bits: list[str] = []
    preset_bits: list[str] = []
    for st in stages:
        t_name = str(st.get("technology_name") or "").strip()
        app_ver = (
            None
            if (f"tech_app_ver:{t_name}" in common_set or "fg_app_version" in common_set)
            else st.get("app_version")
        )
        model_ver = (
            None
            if (f"tech_model_ver:{t_name}" in common_set or "fg_model_version" in common_set)
            else st.get("model_version")
        )
        ver = format_fg_version_tag(t_name, app_ver, model_ver)
        if ver:
            if multi_stage and t_name.upper() != "LSFG":
                ver_bits.append(f"{_short_tech_pill_name(t_name)}: {ver}")
            else:
                ver_bits.append(ver)

        if f"tech_preset:{t_name}" not in common_set and "fg_quality_preset" not in common_set:
            p_lbl = format_quality_preset(st.get("quality_preset"))
            if p_lbl:
                preset_bits.append(f"{_short_tech_pill_name(t_name)} {p_lbl}" if multi_stage else p_lbl)
    if ver_bits:
        lines.append(" · ".join(ver_bits))
    if preset_bits:
        lines.append(" · ".join(preset_bits))

    ex = parse_extra(tc.get("fg_extra_params"))
    ex_bits = []
    if "fg_capture_api" not in common_set and ex.get("capture_api"):
        ex_bits.append(str(ex["capture_api"]).upper())
    if "fg_queue_target" not in common_set and ex.get("queue_target") not in (None, ""):
        ex_bits.append(f"QT={ex['queue_target']}")
    if "fg_flow_scale" not in common_set and ex.get("flow_scale") not in (None, ""):
        ex_bits.append(f"FS={ex['flow_scale']}%")
    for k, v in ex.items():
        if k not in {"capture_api", "queue_target", "flow_scale"} and v not in (None, "") and not isinstance(v, (dict, list)):
            v_str = str(v).strip()
            if v_str and v_str[0] not in ("{", "["):
                if len(v_str) > 28:
                    v_str = v_str[:25] + "..."
                ex_bits.append(f"{k}={v_str}")
    if ex_bits:
        lines.append(" · ".join(ex_bits))

    ms = tc.get("avg_disp_ms") or tc.get("avg_present_ms")
    if ms and ms > 0:
        lines.append(f"{round(1000.0 / ms)} FPS")

    if "lat_tech" not in common_set and tc.get("tested_latency_reduction_tech"):
        lines.append(str(tc["tested_latency_reduction_tech"]))
    if "input_stimulus" not in common_set:
        lines.append(stimulus_label(tc.get("input_stimulus"), tc.get("input_action")))
    if cap_varies_txt:
        lines.append(cap_varies_txt)
    if vsync_varies_txt:
        lines.append(vsync_varies_txt)
    if "tested_app" not in common_set:
        lines.append(str(tc["tested_app"]))
    author_nm = str(tc.get("author_name") or "").strip()
    if author_nm and "author" not in common_set:
        lines.append(f"[{author_nm}]")
    return lines


def _vendor_pill_style(family: str, *, dark_mode: bool) -> dict[str, str]:
    return vendor_pill_style(family, dark_mode=dark_mode)


def _fmt_p_clause(p: float | None) -> str:
    s = fmt_p(p)
    return f"p {s}" if s.startswith("<") else f"p = {s}"


def build_settings_pill_text(
    cases: list[dict[str, Any]],
    inv: dict[str, Any],
    settings_display: str = "preset_overrides",
    *,
    ref_data: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[str | None, bool]:
    """Build preset-aware `App Settings` header pill text and whether to strip `(Preset)` from `App:`.

    Modes:
      - ``preset_overrides`` (default):
          * Single shared assigned preset -> ``Preset: <Name>`` (+ shared explicit delta overrides only).
          * Multiple presets across cases -> omit inherited baseline settings dump; show only shared explicit overrides.
          * No assigned preset -> fall back to listing shared settings.
      - ``preset_only``:
          * Single shared assigned preset -> ``Preset: <Name>``; otherwise omit completely.
      - ``all_settings``:
          * List all shared resolved settings cleanly separated with `` · `` for bounded wrapping.
    """
    mode = str(settings_display or "preset_overrides").strip().lower()
    if mode not in SETTINGS_DISPLAY_OPTIONS:
        mode = "preset_overrides"

    preset_names = [
        str(tc.get("app_preset_name") or tc.get("preset_name") or "").strip()
        for tc in cases
    ]
    non_empty_presets = [p for p in preset_names if p]
    all_have_same_preset = bool(cases) and len(non_empty_presets) == len(cases) and len(set(non_empty_presets)) == 1
    common_preset = non_empty_presets[0] if all_have_same_preset else None
    any_has_preset = bool(non_empty_presets)

    defs_by_key: dict[str, dict[str, Any]] = {}
    if isinstance(ref_data, dict):
        for sd in (ref_data.get("application_setting_defs") or ()):
            sk = str(sd.get("setting_key") or "").strip()
            if sk and sk not in defs_by_key:
                defs_by_key[sk] = sd

    def _shared_explicit_override_tokens() -> list[str]:
        if not cases:
            return []
        ov_dicts = [
            parse_json_dict(tc.get("setting_overrides_json") if tc.get("setting_overrides_json") is not None else tc.get("setting_overrides"))
            for tc in cases
        ]
        if not all(ov_dicts):
            return []
        shared_keys = set(ov_dicts[0].keys())
        for d in ov_dicts[1:]:
            shared_keys &= set(d.keys())
        tokens: list[str] = []
        for k in sorted(shared_keys):
            v0 = ov_dicts[0][k]
            if all(str(d[k]).strip().lower() == str(v0).strip().lower() for d in ov_dicts[1:]):
                tok = format_setting_token(k, v0, setting_def=defs_by_key.get(k))
                if tok:
                    tokens.append(f"+{tok}")
        return tokens

    setting_tokens = [str(t).strip() for t in ((inv.get("group_header") or {}).get("app_settings") or ()) if str(t).strip()]

    if mode == "preset_only":
        if common_preset:
            return f"Preset: {common_preset}", True
        return None, False

    if mode == "all_settings":
        if setting_tokens:
            return "Settings: " + " · ".join(setting_tokens), False
        if common_preset:
            return f"Preset: {common_preset}", True
        return None, False

    # Default: preset_overrides
    if common_preset:
        shared_ov = _shared_explicit_override_tokens()
        if shared_ov:
            return " · ".join([f"Preset: {common_preset}", *shared_ov]), True
        return f"Preset: {common_preset}", True

    if any_has_preset:
        shared_ov = _shared_explicit_override_tokens()
        if shared_ov:
            return "Overrides: " + " · ".join(shared_ov), False
        return None, False

    if setting_tokens:
        return "Settings: " + " · ".join(setting_tokens), False
    return None, False


def build_grouped_subtitle_pills(
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
    cfg: ChartConfig,
    *,
    total_measured: int | None = None,
    target_runs_per_case: int = 3,
    fallback_omnibus: dict[str, Any] | None = None,
    omnibus_cases: list[dict[str, Any]] | None = None,
) -> tuple[set[str], list[PillItem]]:
    """Build up to 6 provenance-grouped compound subtitle pills filtered by cfg.pill_groups.

    Always returns the full `common_set` (regardless of pill visibility toggles) so row/bar labels
    remain concise and consistent.
    """
    if not cases:
        return set(), []

    inv = analyze_case_invariants(cases, ref_data)
    proj_set = inv["project_common_set"]
    fg_pills = inv["fg_pills"]
    common_set = inv["common_set"]
    enabled = cfg.pill_groups
    eff_theme = resolve_chart_theme(cfg)
    pal_cur = _palette_for_cfg(cfg)

    first = cases[0]
    sys_by_id = {s["id"]: s for s in ref_data.get("system_profiles", [])}
    os_by_id = {o["id"]: o for o in ref_data.get("operating_systems", [])}
    pills: list[PillItem] = []

    settings_pill_txt: str | None = None
    suppress_app_preset = False
    if "app_settings" in enabled:
        settings_pill_txt, suppress_app_preset = build_settings_pill_text(
            cases,
            inv,
            settings_display=cfg.settings_display,
            ref_data=ref_data,
        )

    # 1. workload: App title + version + Scene + Input stimulus (avoiding duplicate `(Preset)` when Preset pill is shown)
    if "workload" in enabled:
        parts: list[str] = []
        if "tested_app" in proj_set and first.get("tested_app"):
            app_disp = str(first["tested_app"])
            if suppress_app_preset:
                preset_nm = str(first.get("app_preset_name") or first.get("preset_name") or "").strip()
                if preset_nm and app_disp.endswith(f" ({preset_nm})"):
                    app_disp = app_disp[: -(len(preset_nm) + 3)].strip() or app_disp
                elif first.get("app_title"):
                    app_disp = str(first["app_title"]).strip()
            app_part = f"App: {app_disp}"
            if "app_version" in proj_set and inv.get("common_app_version"):
                app_part += f" (v{inv['common_app_version']})"
            parts.append(app_part)
        elif "app_version" in proj_set and inv.get("common_app_version"):
            parts.append(f"Version: v{inv['common_app_version']}")
        if "scene_name" in proj_set and inv.get("common_scene"):
            parts.append(f"Scene: {inv['common_scene']}")
        if "input_stimulus" in proj_set:
            parts.append(f"Input: {stimulus_label(first.get('input_stimulus'), first.get('input_action'))}")
        if parts:
            pills.append(" ".join(parts))

    # 2. display_sync: Display name/res/Hz + VRR + V-Sync + FPS Cap
    if "display_sync" in enabled:
        parts = []
        if "display_hz" in proj_set:
            res = (
                f"{first['tested_resolution_w']}x{first['tested_resolution_h']} "
                if first.get("tested_resolution_w") and first.get("tested_resolution_h")
                else ""
            )
            hz_raw = first.get("tested_refresh_rate_hz")
            hz_s = f"{float(hz_raw):g}Hz" if hz_raw not in (None, "") else ""
            disp_m = str(first.get("display_model") or "").strip()
            disp_bits = " ".join(p for p in (disp_m, res.strip(), hz_s) if p)
            if disp_bits:
                parts.append(f"Display: {disp_bits}")
        if "vrr" in proj_set and first.get("tested_vrr_condition") is not None:
            parts.append(f"VRR {'ON' if first.get('tested_vrr_condition') else 'OFF'}")
        if "vsync" in proj_set and first.get("tested_v_sync_condition"):
            cond = first["tested_v_sync_condition"]
            prov = first.get("tested_v_sync_provider")
            vs_txt = f"{cond} ({prov})" if (prov and cond != "OFF") else cond
            parts.append(f"V-Sync: {vs_txt}")
        if "cap" in proj_set and first.get("tested_framerate_cap") is not None:
            cap_txt = format_cap(
                first.get("tested_framerate_cap"),
                first.get("tested_framerate_cap_provider"),
                prefix="",
                suffix=" FPS",
            )
            if cap_txt:
                parts.append(f"Cap: {cap_txt}")
        if parts:
            pills.append(" ".join(parts))

    # 3. app_settings: Preset-aware Settings / Overrides pill
    if "app_settings" in enabled and settings_pill_txt:
        pills.append(settings_pill_txt)

    # 4. system_os: System Profile + OS
    if "system_os" in enabled:
        parts = []
        if "sys_profile" in proj_set:
            s = sys_by_id.get(first.get("system_profile_id"))
            if s:
                parts.append(f"System: {s['gpu']} / {s['cpu']}")
        if "os" in proj_set:
            o = os_by_id.get(first.get("operating_system_id"))
            if o:
                os_str = " ".join(p for p in (o.get("type"), o.get("distro"), o.get("version")) if p)
                if os_str:
                    parts.append(os_str if parts else f"OS: {os_str}")
        if parts:
            pills.append(" ".join(parts))

    # 5. tech_versions: Single unified Tech pill (single vendor color, or smooth multi-vendor gradient)
    if "tech_versions" in enabled:
        vendor_by_short: dict[str, str] = {}
        primary_fg_stage: dict[str, Any] | None = None
        for tc in cases:
            for st in _case_fg_stages_or_fallback(tc):
                t_name = str(st.get("technology_name") or "").strip()
                if t_name and st.get("vendor"):
                    vendor_by_short[_short_tech_pill_name(t_name).upper()] = str(st["vendor"])
                if primary_fg_stage is None:
                    primary_fg_stage = st

        default_family = (
            vendor_family_for_tech(primary_fg_stage.get("technology_name"), primary_fg_stage.get("vendor"))
            if primary_fg_stage
            else "OTHER"
        )

        ordered_tokens: list[tuple[str, str]] = []
        rec_inv = inv.get("reconstruction_invariants") or {}
        if "upscaling" in proj_set and inv.get("common_upscaling"):
            u_str = str(inv["common_upscaling"])
            u_stages = upscaling_stages_for_case(first)
            u_fam = (
                vendor_family_for_tech(u_stages[0].get("technology_name"), u_stages[0].get("vendor"))
                if u_stages
                else vendor_family_for_tech(u_str)
            )
            ordered_tokens.append((u_fam, u_str))
        elif rec_inv.get("header_summary"):
            u_str = str(rec_inv["header_summary"])
            u_stages = upscaling_stages_for_case(first)
            u_fam = (
                vendor_family_for_tech(u_stages[0].get("technology_name"), u_stages[0].get("vendor"))
                if (rec_inv.get("const_tech") and u_stages)
                else "OTHER"
            )
            ordered_tokens.append((u_fam, u_str))
        if "denoiser" in proj_set and inv.get("common_denoiser"):
            d_str = str(inv["common_denoiser"])
            d_stages = denoiser_stages_for_case(first)
            d_fam = (
                vendor_family_for_tech(d_stages[0].get("technology_name"), d_stages[0].get("vendor"))
                if d_stages
                else vendor_family_for_tech(d_str)
            )
            ordered_tokens.append((d_fam, d_str))
        if "lat_tech" in proj_set and first.get("tested_latency_reduction_tech"):
            lt = str(first["tested_latency_reduction_tech"])
            ordered_tokens.append((vendor_family_for_tech(lt), lt))

        for p in fg_pills:
            if ": " in p and not p.startswith(("Capture:", "Preset:")):
                k_part, v_part = p.split(": ", 1)
                fam = vendor_family_for_tech(k_part, vendor_by_short.get(k_part.upper()))
                ordered_tokens.append((fam, f"{k_part} {v_part}"))
            else:
                ordered_tokens.append((default_family, p))

        if ordered_tokens:
            families = list(dict.fromkeys(fam for fam, _ in ordered_tokens))
            pill_text = "Tech: " + " ".join(tok for _, tok in ordered_tokens)
            if len(families) == 1:
                style = _vendor_pill_style(families[0], dark_mode=bool(pal_cur["is_dark"]))
                if pal_cur.get("is_transparent"):
                    style = {
                        **style,
                        "fc": pal_cur["chip_bg"],
                        "color": pal_cur["text"],
                    }
            else:
                v_styles = [_vendor_pill_style(fam, dark_mode=bool(pal_cur["is_dark"])) for fam in families]
                style = {
                    "fc": pal_cur["chip_bg"] if pal_cur.get("is_transparent") else v_styles[0]["fc"],
                    "ec": v_styles[0]["ec"],
                    "color": pal_cur["text"],
                    "grad_fc": [s["fc"] for s in v_styles],
                    "grad_ec": [s["ec"] for s in v_styles],
                }
            pills.append((pill_text, style))

    # 5b. sc_telemetry: Compact Star Citizen context pill when all included cases share consistent SC metadata
    if "sc_telemetry" in enabled:
        sc_pill = build_sc_chart_studio_pill(cases)
        if sc_pill:
            pills.append(sc_pill)

    # 6. stats: Combined Kruskal-Wallis stats pill (latency sample+run KW, or run-level KW for telemetry metrics)
    _pareto_uses_laft_axis = cfg.chart_type == "pareto" and (
        cfg.pareto_x_metric in ("laft_ms", "effective_latency_ms")
        or cfg.pareto_y_metric in ("laft_ms", "effective_latency_ms")
        or (cfg.pareto_show_laft_contours and is_laft_contour_pair(cfg.pareto_x_metric, cfg.pareto_y_metric))
    )
    if _pareto_uses_laft_axis:
        _eff_st, _src_lbl, _ = resolve_pareto_laft_latency_stage(cases, cfg.latency_stage)
        _p_key = normalize_laft_preset(cfg.pareto_laft_preset)
        _p_short = str(LAFT_PRESETS[_p_key]["short"])
        if "laft_ms" in (cfg.pareto_x_metric, cfg.pareto_y_metric) or cfg.pareto_show_laft_contours:
            _laft_pill_txt = f"LAFT {_p_short} · {_src_lbl}"
        else:
            _laft_pill_txt = f"Effective Latency · {_src_lbl}"
        pills.append(
            (
                _laft_pill_txt,
                {
                    "fc": pal_cur["chip_bg"],
                    "ec": pal_cur["chip_ec"],
                    "color": pal_cur["chip_text"],
                },
            )
        )

    _pareto_has_latency = cfg.chart_type == "pareto" and (
        PARETO_AXIS_METRICS.get(cfg.pareto_x_metric, {}).get("is_latency", False)
        or PARETO_AXIS_METRICS.get(cfg.pareto_y_metric, {}).get("is_latency", False)
        or cfg.pareto_x_metric == "weighted_score"
        or cfg.pareto_y_metric == "weighted_score"
        or cfg.pareto_third_dim in ("weighted_score", "pareto_3d")
        or (cfg.pareto_show_laft_contours and is_laft_contour_pair(cfg.pareto_x_metric, cfg.pareto_y_metric))
    )
    if "stats" in enabled and cfg.chart_type != "waterfall":
        om_cases = omnibus_cases if omnibus_cases is not None else cases
        tot_m = total_measured if total_measured is not None else len(om_cases)
        if cfg.chart_type == "pareto":
            if _pareto_has_latency:
                p_lat_metric = (
                    "median"
                    if "latency_median_ms" in (cfg.pareto_x_metric, cfg.pareto_y_metric)
                    and "latency_geomean_ms" not in (cfg.pareto_x_metric, cfg.pareto_y_metric)
                    else "geomean"
                )
                pills.extend(
                    build_omnibus_pills(
                        om_cases,
                        total_measured=tot_m,
                        target_runs_per_case=target_runs_per_case,
                        latency_stage=cfg.latency_stage,
                        fallback_omnibus=fallback_omnibus,
                        metric=p_lat_metric,
                        dark_mode=cfg.dark_mode,
                        theme=eff_theme,
                    )
                )
            else:
                pills.extend(
                    build_telemetry_omnibus_pills(
                        om_cases,
                        cfg.pareto_y_metric,
                        total_measured=tot_m,
                        dark_mode=cfg.dark_mode,
                        theme=eff_theme,
                    )
                )
        elif METRIC_SPECS[cfg.metric]["is_latency"]:
            pills.extend(
                build_omnibus_pills(
                    om_cases,
                    total_measured=tot_m,
                    target_runs_per_case=target_runs_per_case,
                    latency_stage=cfg.latency_stage,
                    fallback_omnibus=fallback_omnibus,
                    metric=cfg.metric,
                    dark_mode=cfg.dark_mode,
                    theme=eff_theme,
                )
            )
        else:
            pills.extend(
                build_telemetry_omnibus_pills(
                    om_cases,
                    cfg.metric,
                    total_measured=tot_m,
                    dark_mode=cfg.dark_mode,
                    theme=eff_theme,
                )
            )

    return common_set, pills


def build_telemetry_omnibus_pills(
    chosen: list[dict[str, Any]],
    metric_key: str,
    total_measured: int,
    *,
    dark_mode: bool = True,
    theme: str | None = None,
) -> list[PillItem]:
    """Build telemetry source provenance + run-level Kruskal-Wallis significance pills for non-latency metrics."""
    pal = get_chart_palette(dark_mode, theme=theme)
    ok_style = {"fc": pal["ok_bg"], "ec": pal["ok_ec"], "color": pal["ok_text"]}
    info_style = {"fc": pal["info_bg"], "ec": pal["info_ec"], "color": pal["info_text"]}
    warn_style = {"fc": pal["warn_bg"], "ec": pal["warn_ec"], "color": pal["warn_text"]}
    neutral_style = {"fc": pal["chip_bg"], "ec": pal["chip_ec"], "color": pal["chip_text"]}

    series_list = [
        vals
        for c in chosen
        if (vals := (c.get("telemetry_run_values") or {}).get(metric_key))
    ]
    om = compute_metric_omnibus(series_list)
    total_runs = int(om["total_runs"])
    if total_runs <= 0:
        return []

    n_clause = f"n = {total_runs:,} runs"
    pills: list[PillItem] = []

    raw_sources: set[str] = set()
    for c in chosen:
        for s in (c.get("telemetry_sources") or {}).get(metric_key) or ():
            raw_sources.add(str(s).upper())

    src_labels: list[str] = []
    if "PRESENTMON" in raw_sources:
        src_labels.append("PresentMon")
    if "CAPFRAMEX" in raw_sources:
        src_labels.append("CapFrameX")
    for other in sorted(raw_sources - {"PRESENTMON", "CAPFRAMEX"}):
        src_labels.append(other.title())

    n_in_source = False
    if src_labels:
        src_txt = " + ".join(src_labels)
        src_style = warn_style if len(src_labels) > 1 else info_style
        pills.append((f"Source: {src_txt} {n_clause}", src_style))
        n_in_source = True

    ci_moe_summary = summarize_ci_moe(
        [ci[2] if (ci := active_metric_ci95(c, metric_key)) else None for c in chosen]
    )
    ci_pill_txt = _format_ci_moe_pill(ci_moe_summary, metric_key)

    def _append_tel_ci_pill() -> None:
        if ci_pill_txt:
            pills.append((ci_pill_txt, info_style))

    prefix = "Subset KW (Runs)" if len(chosen) < total_measured else "KW (Runs)"

    if om["cases_with_data"] < 2:
        if not n_in_source:
            pills.append((f"Telemetry: {n_clause}", neutral_style))
        _append_tel_ci_pill()
        return pills

    if om["cases_with_multi_runs"] < 2:
        kw_lbl = f"{prefix}: n/a (need ≥2 runs/case)" if n_in_source else f"{prefix}: n/a (need ≥2 runs/case) {n_clause}"
        pills.append((kw_lbl, neutral_style))
        _append_tel_ci_pill()
        return pills

    p_val = om["p_value"]
    if p_val is None:
        style = neutral_style
    elif p_val < 0.05:
        style = ok_style
    else:
        style = warn_style

    kw_lbl = f"{prefix}: {_fmt_p_clause(p_val)}" if n_in_source else f"{prefix}: {_fmt_p_clause(p_val)} {n_clause}"
    pills.append((kw_lbl, style))
    _append_tel_ci_pill()
    return pills


def build_omnibus_pills(
    chosen: list[dict[str, Any]],
    total_measured: int,
    target_runs_per_case: int,
    latency_stage: str = "AUTO",
    fallback_omnibus: dict[str, Any] | None = None,
    *,
    metric: str = "geomean",
    dark_mode: bool = True,
    theme: str | None = None,
) -> list[PillItem]:
    pal = get_chart_palette(dark_mode, theme=theme)
    ok_style = {"fc": pal["ok_bg"], "ec": pal["ok_ec"], "color": pal["ok_text"]}
    info_style = {"fc": pal["info_bg"], "ec": pal["info_ec"], "color": pal["info_text"]}
    warn_style = {"fc": pal["warn_bg"], "ec": pal["warn_ec"], "color": pal["warn_text"]}
    neutral_style = {"fc": pal["chip_bg"], "ec": pal["chip_ec"], "color": pal["chip_text"]}

    pills: list[PillItem] = []
    total_n = sum(
        int(st.get("count") or 0)
        for c in chosen
        if (st := active_latency_stats(c, latency_stage))
    )
    n_clause = f"n = {total_n:,}" if total_n > 0 else ""

    run_summary = summarize_run_counts([active_latency_run_count(c, latency_stage) for c in chosen])
    if (
        run_summary["total_runs"] == 0
        and latency_stage == "AUTO"
        and fallback_omnibus
        and len(chosen) == total_measured
        and not fallback_omnibus.get("mixed_measurement_classes")
        and int(fallback_omnibus.get("total_runs") or 0) > 0
    ):
        run_summary = {
            "total_runs": int(fallback_omnibus.get("total_runs") or 0),
            "cases_with_runs": int(fallback_omnibus.get("cases_with_runs") or fallback_omnibus.get("cases_with_data") or 0),
            "min_runs_per_case": int(fallback_omnibus.get("min_runs_per_case") or 0),
            "max_runs_per_case": int(fallback_omnibus.get("max_runs_per_case") or 0),
        }
    runs_clause = _format_runs_clause(run_summary)
    size_clause = " ".join(part for part in (n_clause, runs_clause) if part)

    ci_moe_summary = summarize_ci_moe(
        [ci[2] if (ci := active_latency_ci95(c, metric, latency_stage)) else None for c in chosen]
    )
    ci_pill_txt = _format_ci_moe_pill(ci_moe_summary)

    def _append_ci_pill() -> None:
        if ci_pill_txt:
            pills.append((ci_pill_txt, info_style))

    mixed_hw_sw = False
    n_in_source = False
    if latency_stage == "END_TO_END":
        lbl = f"Source: Hardware E2E (OSLTT) {size_clause}" if size_clause else "Source: Hardware E2E (OSLTT)"
        pills.append((lbl, ok_style))
        n_in_source = bool(size_clause)
    elif latency_stage == "END_TO_END_CENTROID":
        lbl = (
            f"Source: Effective / Centroid (OSLTT) {size_clause}"
            if size_clause
            else "Source: Effective / Centroid (OSLTT)"
        )
        pills.append((lbl, ok_style))
        n_in_source = bool(size_clause)
    elif latency_stage == "END_TO_END_T50":
        lbl = (
            f"Source: Hardware E2E 50% Rise (t50) {size_clause}"
            if size_clause
            else "Source: Hardware E2E 50% Rise (t50)"
        )
        pills.append((lbl, ok_style))
        n_in_source = bool(size_clause)
    elif latency_stage == "END_TO_END_T90":
        lbl = (
            f"Source: Hardware E2E 90% Complete (t90) {size_clause}"
            if size_clause
            else "Source: Hardware E2E 90% Complete (t90)"
        )
        pills.append((lbl, ok_style))
        n_in_source = bool(size_clause)
    elif latency_stage == "PC_LATENCY":
        lbl = f"Source: PC Latency (Software) {size_clause}" if size_clause else "Source: PC Latency (Software)"
        pills.append((lbl, info_style))
        n_in_source = bool(size_clause)
    else:
        classes = {
            (c.get("latency_source") or {}).get("measurement_class")
            for c in chosen
            if c.get("latency_source")
        }
        if len(classes) > 1:
            mixed_hw_sw = True
            pills.append(("Source: Mixed HW E2E + SW PC Latency", warn_style))
            kw_na = f"KW: N/A (mixed HW/SW) {size_clause}" if size_clause else "KW: N/A (mixed HW/SW)"
            pills.append((kw_na, warn_style))
            return pills
        if classes == {"HARDWARE_MEASUREMENT"}:
            lbl = f"Source: Hardware E2E (OSLTT) {size_clause}" if size_clause else "Source: Hardware E2E (OSLTT)"
            pills.append((lbl, ok_style))
            n_in_source = bool(size_clause)
        elif classes == {"SOFTWARE_ESTIMATE"}:
            lbl = f"Source: PC Latency (Software) {size_clause}" if size_clause else "Source: PC Latency (Software)"
            pills.append((lbl, info_style))
            n_in_source = bool(size_clause)

    if len(chosen) < 2 or mixed_hw_sw:
        if not n_in_source and size_clause:
            pills.append((f"Samples: {size_clause}", ok_style))
        _append_ci_pill()
        return pills

    if latency_stage in ("END_TO_END", *_DERIVED_E2E_STAGES, "PC_LATENCY"):
        groups = [g for c in chosen if (g := _active_omnibus_group(c, latency_stage))]
        if len(groups) < 2:
            _append_ci_pill()
            return pills
        om = compute_project_omnibus(groups, target_runs_per_case=target_runs_per_case)
    else:
        groups = [g for c in chosen if (g := _active_omnibus_group(c, latency_stage))]
        if len(groups) >= 2:
            om = compute_project_omnibus(groups, target_runs_per_case=target_runs_per_case)
        elif fallback_omnibus and len(chosen) == total_measured and not fallback_omnibus.get("mixed_measurement_classes"):
            om = fallback_omnibus
        else:
            if not n_in_source and size_clause:
                pills.append((f"Samples: {size_clause}", ok_style))
            _append_ci_pill()
            return pills

    if om.get("cases_with_data", 0) < 2:
        if not n_in_source and size_clause:
            pills.append((f"Samples: {size_clause}", ok_style))
        _append_ci_pill()
        return pills

    shot_p = om["shot_level"]["p_value"]
    run_p = om["run_level"]["p_value"]
    prefix = "Subset KW" if len(chosen) < total_measured else "KW"
    clauses = [f"Samples {_fmt_p_clause(shot_p)}"]
    if run_p is not None:
        clauses.append(f"Run Medians {_fmt_p_clause(run_p)}")
    if size_clause and not n_in_source:
        clauses.append(size_clause)

    if shot_p is None:
        kw_style = neutral_style
    elif shot_p < 0.05:
        kw_style = ok_style
    else:
        kw_style = warn_style

    pills.append((f"{prefix}: " + " ".join(clauses), kw_style))
    _append_ci_pill()
    return pills


def figure_size(
    chart_type: str,
    n_cases: int,
    waterfall_layout: str = "stepped",
    *,
    n_bars_per_case: int = 1,
) -> tuple[float, float]:
    if chart_type == "pareto":
        return (12.2, 7.2)
    if chart_type in ("scaling", "scaling_bands"):
        return (11.5, 6.4)
    if chart_type == "waterfall":
        if waterfall_layout == "stepped":
            return (11.5, 6.4)
        return (11.8, max(5.4, n_cases * 0.85 + 2.4))
    if chart_type in ("range", "vbars"):
        return (max(10.5, n_cases * 1.75), 6.8)
    k = max(1, int(n_bars_per_case or 1))
    if k > 1:
        return (11.5, max(5.4, n_cases * (k * 0.30 + 0.34) + 2.2))
    return (11.5, max(5.2, n_cases * 0.78 + 2.0))


# --- Shared Matplotlib Chrome & Drawing Primitives ---


def _resolve_label(tc: dict[str, Any], common_set: set[str], custom_labels: dict[int, str]) -> str:
    override = custom_labels.get(tc["id"])
    if override is not None and override.strip():
        return override.strip()
    return "\n".join(case_label_lines(tc, common_set))


def resolve_vendor_colors(cases: list[dict[str, Any]], cfg: ChartConfig) -> list[str]:
    """Return per-case vendor colors, optionally applying procedural HSL shifts via ui.colors."""
    return _resolve_vendor_colors_core(
        cases,
        enabled=cfg.vendor_color_shift,
        mode=cfg.vendor_shift_mode,
        magnitude=cfg.vendor_shift_magnitude,
        direction=cfg.vendor_shift_direction,
    )


def _bar_colors(
    cases: list[dict[str, Any]],
    cfg: ChartConfig,
    pal: dict[str, Any],
) -> tuple[list[str], list[str], list[float]]:
    edge_lw = float(pal.get("bar_edge_lw") or 0.7)
    if cfg.bar_style == "gray_fg_border":
        return (
            [pal["baseline_bar"] for _ in cases],
            [pal["warning"] if tc.get("fg_technology") else pal["spine"] for tc in cases],
            [2.0 if tc.get("fg_technology") else max(0.9, edge_lw) for tc in cases],
        )
    if cfg.bar_style == "custom":
        face_colors = [cfg.custom_colors.get(tc["id"], bar_color_for_case(tc)) for tc in cases]
    else:
        face_colors = resolve_vendor_colors(cases, cfg)
    return face_colors, [pal["bar_edge"] for _ in cases], [edge_lw for _ in cases]


def _video_text_effects(pal: dict[str, Any], *, is_title: bool = False, subtle: bool = False) -> list[Any]:
    if not pal.get("is_transparent"):
        return []
    lw = (
        float(pal.get("title_stroke_lw") or 3.2)
        if is_title
        else (1.5 if subtle else float(pal.get("text_stroke_lw") or 2.6))
    )
    fg = str(pal.get("text_stroke_color") or "#000000")
    alpha = float(pal.get("text_stroke_alpha") or 0.88)
    return [pe.withStroke(linewidth=lw, foreground=fg, alpha=alpha), pe.Normal()]


def _apply_video_text_halo(artist: Any, pal: dict[str, Any], *, is_title: bool = False, subtle: bool = False) -> None:
    fx = _video_text_effects(pal, is_title=is_title, subtle=subtle)
    if fx and artist is not None and hasattr(artist, "set_path_effects"):
        artist.set_path_effects(fx)


def _setup_canvas(fig: Figure, pal: dict[str, Any]) -> Axes:
    fig.clear()
    is_trans = bool(pal.get("is_transparent"))
    if is_trans:
        fig.patch.set_facecolor("none")
        fig.patch.set_alpha(0.0)
        fig.patch.set_visible(False)
    else:
        fig.patch.set_visible(True)
        fig.patch.set_alpha(1.0)
        fig.patch.set_facecolor(pal["bg"])
    ax = fig.add_subplot(111)
    if is_trans:
        ax.patch.set_facecolor("none")
        ax.patch.set_alpha(0.0)
        ax.patch.set_visible(False)
    else:
        ax.patch.set_visible(True)
        ax.patch.set_alpha(1.0)
        ax.patch.set_facecolor(pal["ax_bg"])
    return ax


def _style_axes(
    ax: Axes,
    pal: dict[str, Any],
    *,
    horizontal: bool,
    xlabel: str = "",
    ylabel: str = "",
    labelpad: float = 8.0,
    x_fontsize: float = 9.5,
) -> None:
    grid_ls = str(pal.get("grid_linestyle") or "-")
    grid_alpha = float(pal.get("grid_alpha") or 1.0)
    if horizontal:
        ax.invert_yaxis()
        ax.xaxis.grid(True, color=pal["grid"], linestyle=grid_ls, linewidth=0.75, alpha=grid_alpha, zorder=0)
        ax.tick_params(axis="x", colors=pal["text_muted"], labelsize=9)
        ax.tick_params(axis="y", length=0, pad=8)
        for spine in ("top", "right", "bottom"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color(pal["spine"])
        if xlabel:
            xl = ax.set_xlabel(xlabel, color=pal["text_muted"], fontsize=x_fontsize, labelpad=labelpad)
            _apply_video_text_halo(xl, pal)
    else:
        ax.yaxis.grid(True, color=pal["grid"], linestyle=grid_ls, linewidth=0.75, alpha=grid_alpha, zorder=0)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.tick_params(axis="y", colors=pal["text_muted"], labelsize=9)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(pal["spine"])
        if ylabel:
            yl = ax.set_ylabel(ylabel, color=pal["text_muted"], fontsize=x_fontsize, labelpad=labelpad)
            _apply_video_text_halo(yl, pal)
    ax.set_axisbelow(True)
    if pal.get("is_transparent"):
        for lbl in (*ax.get_xticklabels(), *ax.get_yticklabels()):
            _apply_video_text_halo(lbl, pal)


def _draw_empty_message(fig: Figure, title: str, message: str, pal: dict[str, str]) -> None:
    ax = _setup_canvas(fig, pal)
    ax.text(0.5, 0.5, message, ha="center", va="center", color=pal["text_muted"], fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle(title, color=pal["text"], fontsize=13.5, fontweight="bold", y=0.95)


def _wrap_pill_text(text: str, max_chars: int) -> str:
    """Wrap a long compound pill onto clean multi-line breaks without mid-word splits."""
    if len(text) <= max_chars:
        return text
    sep = " · " if " · " in text else " "
    tokens = text.split(sep)
    if len(tokens) <= 1:
        return text
    lines: list[str] = []
    cur = tokens[0]
    for tok in tokens[1:]:
        candidate = f"{cur}{sep}{tok}"
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            lines.append(cur)
            cur = tok
    lines.append(cur)
    return "\n".join(lines)


def _add_gradient_pill_artists(
    fig: Figure,
    x_in: float,
    top_in: float,
    w_in: float,
    h_in: float,
    grad_fc: list[str],
    grad_ec: list[str],
    *,
    rounding_in: float = 0.025,
) -> None:
    """Draw a smooth horizontal gradient fill + gradient rounded border in figure-inch coordinates."""
    y_bot = top_in - h_in
    clip_patch = FancyBboxPatch(
        (x_in, y_bot),
        w_in,
        h_in,
        boxstyle=f"round,pad=0.0,rounding_size={rounding_in}",
        facecolor="none",
        edgecolor="none",
        transform=fig.dpi_scale_trans,
        zorder=2,
    )
    fig.add_artist(clip_patch)

    # Seamless horizontal gradient fill clipped cleanly to the rounded pill path
    n_slices = 64
    dx = w_in / n_slices
    cmap_fc = LinearSegmentedColormap.from_list("pill_grad_fc", grad_fc)
    rects = [Rectangle((x_in + i * dx, y_bot), dx * 1.04, h_in) for i in range(n_slices)]
    fill_clrs = [cmap_fc(i / max(1, n_slices - 1)) for i in range(n_slices)]
    pc = PatchCollection(
        rects,
        facecolors=fill_clrs,
        edgecolors="none",
        antialiased=False,
        transform=fig.dpi_scale_trans,
        zorder=3,
    )
    pc.set_clip_path(clip_patch)
    fig.add_artist(pc)

    # Smooth horizontal gradient along the rounded border perimeter
    raw_path = clip_patch.get_path()
    pts = clip_patch.get_patch_transform().transform(raw_path.interpolated(24).vertices)
    if len(pts) >= 2:
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        mid_xs = 0.5 * (segs[:, 0, 0] + segs[:, 1, 0])
        t_vals = np.clip((mid_xs - x_in) / max(w_in, 1e-6), 0.0, 1.0)
        cmap_ec = LinearSegmentedColormap.from_list("pill_grad_ec", grad_ec)
        lc = LineCollection(
            segs,
            colors=[cmap_ec(float(tv)) for tv in t_vals],
            linewidths=0.95,
            antialiased=True,
            transform=fig.dpi_scale_trans,
            zorder=4,
        )
        fig.add_artist(lc)


def _draw_subtitle_pills(fig: Figure, pills: list[PillItem], pal: dict[str, Any]) -> float:
    """Render subtitle pills with guaranteed bounded width wrapping and dynamic header clearance."""
    if not pills:
        return 0.92
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    renderer = fig.canvas.get_renderer()

    fig_w, fig_h = fig.get_size_inches()
    left_in, right_limit_in = 0.32, fig_w - 0.32
    avail_w_in = max(2.0, right_limit_in - left_in)
    fontsize, pad_frac, gap_in = 7.7, 0.22, 0.065
    pad_in = (pad_frac * fontsize) / 72.0
    bbox_pad_in = 2.0 * pad_in
    default_style: dict[str, Any] = {"fc": pal["chip_bg"], "ec": pal["chip_ec"], "color": pal["chip_text"]}

    def _measure(text: str, style: dict[str, Any]) -> tuple[Any, float, float]:
        t = fig.text(
            0.0,
            0.0,
            text,
            ha="left",
            va="top",
            color=style["color"],
            fontsize=fontsize,
            family=plt.rcParams["font.sans-serif"],
            linespacing=1.28,
            zorder=5,
            bbox=dict(
                boxstyle=f"round,pad={pad_frac},rounding_size=0.12",
                fc=style["fc"],
                ec=style["ec"],
                lw=0.8,
            ),
        )
        bb = t.get_window_extent(renderer=renderer)
        return t, (bb.width / fig.dpi) + bbox_pad_in, (bb.height / fig.dpi) + bbox_pad_in

    # Measure each pill; iteratively wrap ANY oversized pill (whether ' · ' or space-separated)
    # until its rendered width fits cleanly inside `avail_w_in` (zero right-edge clipping).
    measured_pills: list[tuple[Any, float, float, dict[str, Any]]] = []
    for item in pills:
        raw_text, style = item if isinstance(item, tuple) else (item, default_style)
        t, w_in, h_in = _measure(raw_text, style)
        if w_in > avail_w_in:
            target_chars = max(28, int(len(raw_text) * (avail_w_in / max(w_in, 1e-6)) * 0.90))
            for _attempt in range(5):
                wrapped = _wrap_pill_text(raw_text, target_chars)
                if wrapped == raw_text and " " in raw_text:
                    wrapped = textwrap.fill(raw_text, width=target_chars, break_long_words=False)
                if wrapped != t.get_text():
                    t.remove()
                    t, w_in, h_in = _measure(wrapped, style)
                if w_in <= avail_w_in or target_chars <= 24:
                    break
                target_chars = max(24, int(target_chars * (avail_w_in / max(w_in, 1e-6)) * 0.92))
        measured_pills.append((t, w_in, h_in, style))

    # Greedy First-Fit bin-packing across rows
    rows: list[list[tuple[Any, float, float, dict[str, Any]]]] = []
    row_used_w: list[float] = []
    for entry in measured_pills:
        _, w_in, _, _ = entry
        placed = False
        for r_idx in range(len(rows)):
            needed = w_in + (gap_in if rows[r_idx] else 0.0)
            if row_used_w[r_idx] + needed <= avail_w_in:
                rows[r_idx].append(entry)
                row_used_w[r_idx] += needed
                placed = True
                break
        if not placed:
            rows.append([entry])
            row_used_w.append(w_in)

    row_gap_in = 0.055
    total_pills_h_in = sum(max(h for _, _, h, _ in row) for row in rows) + row_gap_in * max(0, len(rows) - 1)

    # Expand figure height cleanly if wrapped header rows exceed standard ~0.68 in header budget
    header_budget_in = max(0.55, fig_h * 0.14)
    if total_pills_h_in > header_budget_in:
        extra_h_in = total_pills_h_in - header_budget_in + 0.10
        fig_h = fig_h + extra_h_in
        fig.set_size_inches(fig_w, fig_h, forward=False)

    # Position packed rows tightly beneath the title (leaving ~0.44 in top title band)
    title_band_in = max(0.38, min(0.48, fig_h * 0.074))
    row_top_in = fig_h - title_band_in
    for row in rows:
        x_in = left_in
        row_h = max(h for _, _, h, _ in row)
        for t, w_in, h_in, style in row:
            t.set_position((x_in / fig_w, row_top_in / fig_h))
            if style.get("grad_fc") and style.get("grad_ec"):
                t.set_bbox(None)
                _add_gradient_pill_artists(
                    fig,
                    x_in - pad_in,
                    row_top_in + pad_in,
                    w_in,
                    h_in,
                    list(style["grad_fc"]),
                    list(style["grad_ec"]),
                )
            x_in += w_in + gap_in
        row_top_in -= row_h + row_gap_in

    bottom_in = row_top_in + row_gap_in - 0.04
    return max(0.55, min(0.92, bottom_in / fig_h))


def _finalize_figure(
    fig: Figure,
    ax: Axes,
    cfg: ChartConfig,
    auto_pills: list[PillItem],
    pal: dict[str, Any],
    footer_note: str | None = None,
    footer_style: dict[str, Any] | None = None,
) -> None:
    if cfg.subtitle_mode == "auto":
        top_rect = _draw_subtitle_pills(fig, auto_pills, pal)
    else:
        if cfg.subtitle:
            wrapped = "\n".join(textwrap.fill(line, width=92) for line in cfg.subtitle.splitlines())
            t_sub = ax.set_title(wrapped, color=pal["text_muted"], fontsize=9.2, pad=12)
            _apply_video_text_halo(t_sub, pal)
        top_rect = 0.92

    _fig_w, fig_h = fig.get_size_inches()
    title_y = min(0.985, max(0.955, 1.0 - (0.18 / max(fig_h, 3.0))))
    sup = fig.suptitle(cfg.title, color=pal["text"], fontsize=13.5, fontweight="bold", y=title_y)
    _apply_video_text_halo(sup, pal, is_title=True)

    if pal.get("is_transparent"):
        for leg_ax in fig.axes:
            leg = leg_ax.get_legend()
            if leg is not None:
                for lt in leg.get_texts():
                    _apply_video_text_halo(lt, pal)
            for lbl in (*leg_ax.get_xticklabels(), *leg_ax.get_yticklabels()):
                _apply_video_text_halo(lbl, pal)
            _apply_video_text_halo(leg_ax.xaxis.label, pal)
            _apply_video_text_halo(leg_ax.yaxis.label, pal)

    bottom_rect = 0.0
    if footer_note:
        st = footer_style or {"fc": pal["warn_bg"], "ec": pal["warn_ec"], "color": pal["warn_text"]}
        fig.text(
            0.5,
            0.018,
            footer_note,
            ha="center",
            va="bottom",
            color=st["color"],
            fontsize=8.2,
            bbox=dict(
                boxstyle="round,pad=0.26,rounding_size=0.12",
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
            st = (tc.get("telemetry_stats") or {}).get(metric) or {}
            sds.append(float(st.get("stddev") or 0.0) if int(st.get("count") or 0) >= 2 else 0.0)
    return plot_cases, vals, sds


def _draw_overlay_axis(
    ax: Axes,
    plot_cases: list[dict[str, Any]],
    overlay_metric: str,
    connect_overlay: bool,
    pal: dict[str, str],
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

    ov_max = max(1.0, max(ov_ys, default=10.0) * 1.22)
    if ov_spec.get("pct_scale"):
        ov_max = max(112.0, ov_max)
    ax2.set_ylim(0, ov_max)

    ax2.plot(
        ov_xs,
        ov_ys,
        color=pal["overlay"],
        linestyle="-" if connect_overlay else "none",
        linewidth=2.2,
        marker="^",
        markersize=8.0,
        markerfacecolor=pal["overlay"],
        markeredgecolor=pal["bg"],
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
            color=pal["overlay_text"],
            fontsize=8.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc=pal["bg"], ec=pal["overlay"], lw=0.9, alpha=0.92),
            zorder=7,
        )

    ax2.tick_params(axis="y", colors=pal["warning"], labelsize=9)
    for spine in ("top", "left", "bottom"):
        ax2.spines[spine].set_visible(False)
    ax2.spines["right"].set_color(pal["overlay"])
    ax2.spines["right"].set_alpha(0.6)
    ax2.set_ylabel(ov_spec["v_axis"], color=pal["warning"], fontsize=9.5, labelpad=10)
    ax2.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.015),
        frameon=True,
        facecolor=pal["surface"],
        edgecolor=pal["grid"],
        labelcolor=pal["text"],
        fontsize=8.5,
    )


def _group_cases_by_app(
    cases: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[str, int, int]]]:
    """When 2+ distinct apps are plotted, group cases into contiguous app bands preserving intra-app order."""
    app_names = [str(tc.get("tested_app") or "").strip() for tc in cases]
    unique_apps = list(dict.fromkeys(a for a in app_names if a))
    if len(unique_apps) < 2:
        return cases, []

    buckets: dict[str, list[dict[str, Any]]] = {}
    for tc, app in zip(cases, app_names):
        buckets.setdefault(app, []).append(tc)

    ordered: list[dict[str, Any]] = []
    zones: list[tuple[str, int, int]] = []
    for app, grp in buckets.items():
        start = len(ordered)
        ordered.extend(grp)
        end = len(ordered) - 1
        zones.append((app, start, end))
    return ordered, zones


def _draw_app_background_bands(
    ax: Axes,
    zones: list[tuple[str, int, int]],
    col_lows: list[float],
    col_highs: list[float],
    y_lo: float,
    y_hi: float,
    pal: dict[str, Any],
) -> None:
    """Render alternating background bands, vertical dashed dividers, and non-overlapping app watermarks."""
    if len(zones) < 2:
        return

    xlim_lo, xlim_hi = ax.get_xlim()
    y_span = max(1e-6, y_hi - y_lo)
    band_tint = APP_BAND_TINTS[bool(pal["is_dark"])]
    band_alpha = 0.52 if pal["is_dark"] else 0.72

    for z_idx, (app_name, x0, x1) in enumerate(zones):
        b_left = xlim_lo if z_idx == 0 else (x0 - 0.5)
        b_right = xlim_hi if z_idx == len(zones) - 1 else (x1 + 0.5)

        if z_idx % 2 == 1:
            ax.axvspan(b_left, b_right, facecolor=band_tint, edgecolor="none", alpha=band_alpha, zorder=0)
        if z_idx > 0:
            ax.axvline(x0 - 0.5, color=pal["spine"], linestyle="--", linewidth=1.2, alpha=0.8, zorder=1)

        if not app_name:
            continue

        z_min = min(col_lows[x0 : x1 + 1])
        z_max = max(col_highs[x0 : x1 + 1])
        # Reserve vertical clearance for max/min value badges above/below the data points
        top_clear = z_max + 0.095 * y_span
        bot_clear = z_min - 0.095 * y_span
        top_room = y_hi - top_clear
        bot_room = bot_clear - y_lo

        width_cols = x1 - x0 + 1
        cx = 0.5 * (x0 + x1)
        wrap_w = max(14, int(width_cols * 8.5))
        wm_text = textwrap.fill(app_name, width=wrap_w)
        n_lines = wm_text.count("\n") + 1
        fs = 14.5 if width_cols >= 4 else (12.0 if width_cols >= 2 else 9.5)
        min_room = (0.12 + 0.04 * (n_lines - 1)) * y_span

        if top_room >= bot_room and top_room >= min_room:
            wy = top_clear + top_room * 0.52
            wm_alpha = 0.44 if pal["is_dark"] else 0.38
        elif bot_room >= min_room:
            wy = y_lo + bot_room * 0.48
            wm_alpha = 0.44 if pal["is_dark"] else 0.38
        else:
            # Fallback if zone fills most of the Y range: place softly near top
            wy = y_hi - 0.08 * y_span
            wm_alpha = 0.28 if pal["is_dark"] else 0.25

        ax.text(
            cx,
            wy,
            wm_text,
            ha="center",
            va="center",
            color=pal["text_muted"],
            alpha=wm_alpha,
            fontsize=fs,
            fontweight="bold",
            linespacing=1.15,
            zorder=1,
        )


# --- Chart Template Renderers ---


def _bar_whisker_extents(
    sd: float,
    ci: tuple[float, float, float] | None,
    mode: str,
) -> tuple[float, float]:
    """Return `(neg_extent, pos_extent)` for active bar error bars."""
    if mode == "off":
        return (0.0, 0.0)
    if mode == "sd":
        return (sd, sd)
    if mode == "ci95":
        return (ci[0], ci[1]) if ci is not None else (0.0, 0.0)
    if mode == "both":
        if ci is not None:
            return (max(sd, ci[0]), max(sd, ci[1]))
        return (sd, sd)
    return (sd, sd)


def _draw_bar_error_bars(
    ax: Axes,
    positions: np.ndarray,
    vals: list[float],
    sds: list[float],
    cis: list[tuple[float, float, float] | None],
    mode: str,
    *,
    horizontal: bool,
    pal: dict[str, Any],
) -> None:
    """Draw latency error bars (`ci95`, `sd`, `both`, or `off`) with a crisp frameless legend."""
    if mode == "off":
        return

    legend_handles: list[Line2D] = []
    if mode in ("sd", "both") and any(s > 0.0 for s in sds):
        is_both = mode == "both"
        sd_lw = 1.4 if is_both else 1.8
        sd_cap = 3.5 if is_both else 4.0
        sd_capthick = 1.3 if is_both else 1.6
        sd_alpha = 0.82 if is_both else 1.0
        ax.errorbar(
            vals if horizontal else positions,
            positions if horizontal else vals,
            xerr=sds if horizontal else None,
            yerr=None if horizontal else sds,
            fmt="none",
            ecolor=pal["err_bar"],
            elinewidth=sd_lw,
            capsize=sd_cap,
            capthick=sd_capthick,
            alpha=sd_alpha,
            zorder=4.0,
        )
        legend_handles.append(
            Line2D([0], [0], color=pal["err_bar"], lw=sd_lw, alpha=sd_alpha, label="±1 SD")
        )

    if mode in ("ci95", "both"):
        ci_indices = [i for i, ci in enumerate(cis) if ci is not None and (ci[0] > 0.0 or ci[1] > 0.0)]
        if ci_indices:
            ci_pos = [positions[i] for i in ci_indices]
            ci_vals = [vals[i] for i in ci_indices]
            ci_err = np.array(
                [[cis[i][0] for i in ci_indices], [cis[i][1] for i in ci_indices]],
                dtype=float,
            )
            is_both = mode == "both"
            ci_lw = 2.0 if is_both else 1.8
            ci_cap = 4.6 if is_both else 4.0
            ci_capthick = 1.8 if is_both else 1.6
            ax.errorbar(
                ci_vals if horizontal else ci_pos,
                ci_pos if horizontal else ci_vals,
                xerr=ci_err if horizontal else None,
                yerr=None if horizontal else ci_err,
                fmt="none",
                ecolor=pal["ci_bar"],
                elinewidth=ci_lw,
                capsize=ci_cap,
                capthick=ci_capthick,
                zorder=4.6,
            )
            legend_handles.insert(
                0,
                Line2D([0], [0], color=pal["ci_bar"], lw=ci_lw, label="95% CI"),
            )

    if legend_handles:
        leg = ax.legend(
            handles=legend_handles,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.012),
            ncol=len(legend_handles),
            frameon=False,
            fontsize=8.2,
            handlelength=1.5,
            columnspacing=1.1,
            borderaxespad=0.0,
        )
        for txt_item in leg.get_texts():
            txt_item.set_color(pal["text_muted"])


def _derive_subbar_color(hex_color: str, series_idx: int, *, is_dark: bool = True) -> str:
    """Derive a cohesive, visually distinct tone for grouped sub-bar series `series_idx >= 1`."""
    if series_idx <= 0:
        return hex_color
    try:
        r, g, b, _ = to_rgba(hex_color)
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        if series_idx == 1:
            # Secondary metric (e.g. 1% Low or P99 FT): deeper, richer tone + subtle hue step
            h_new = (h + 0.06) % 1.0
            l_new = max(0.24, l * 0.68) if is_dark else max(0.22, l * 0.72)
            s_new = min(0.92, max(0.35, s * 0.92))
        elif series_idx == 2:
            # Tertiary metric (e.g. 0.1% Low or LAFT): warm contrasting companion shift
            h_new = (h - 0.14) % 1.0
            l_new = min(0.72, max(0.36, l * 0.88))
            s_new = min(0.90, max(0.45, s * 0.95))
        else:
            h_new = (h + 0.18) % 1.0
            l_new = min(0.68, max(0.30, l * 0.56))
            s_new = min(0.85, max(0.35, s * 0.85))
        nr, ng, nb = colorsys.hls_to_rgb(h_new, l_new, s_new)
        return f"#{int(round(nr * 255)):02x}{int(round(ng * 255)):02x}{int(round(nb * 255)):02x}"
    except Exception:
        fallback = ("#0EA5E9", "#F59E0B", "#A855F7")
        return fallback[(series_idx - 1) % len(fallback)]


def _grouped_bars_axis_label(metric_keys: list[str]) -> str:
    """Build a clean shared X-axis label when multiple same-unit metrics are grouped."""
    if len(metric_keys) <= 1:
        return METRIC_SPECS[metric_keys[0]]["axis"]
    prim = METRIC_SPECS[metric_keys[0]]
    fam = str(prim.get("unit_family") or "")
    dir_hint = str(prim.get("direction_hint") or "")
    if fam == "fps":
        base = "Framerate (FPS)"
    elif fam == "time_ms":
        has_laft = "laft_ms" in metric_keys
        has_ft = any(k in ("avg_frametime_ms", "p99_frametime_ms") for k in metric_keys)
        has_lat = any(METRIC_SPECS[k].get("is_latency") for k in metric_keys)
        if has_ft and has_laft:
            base = "Frametime / LAFT (ms)"
        elif has_ft and not has_lat:
            base = "Frametime (ms)"
        elif has_lat and not has_ft:
            base = "Latency (ms)"
        else:
            base = "Time (ms)"
    else:
        base = " / ".join(str(METRIC_SPECS[k].get("short_label") or k) for k in metric_keys)
    return f"{base} — {dir_hint}" if dir_hint else base


def _add_hatch_fade_veil(
    ax: Axes,
    *,
    bar_art: Rectangle,
    val: float,
    inside_x: float,
    max_x: float,
    val_txt: str,
    bar_fc: str,
    bar_ec: Any,
    bar_lw: float,
    bar_alpha: float,
) -> AxesImage | None:
    """Smoothly dissolve sub-bar hatching into solid bar color behind inside-bar value labels."""
    if val <= 0.0:
        return None
    y0 = float(bar_art.get_y())
    h = float(bar_art.get_height())
    if h <= 0.0:
        return None

    # Solid clear zone behind the digits all the way to the bar tip + gentle cosine feather to the left
    text_w = max(max_x * 0.045, len(val_txt) * max_x * 0.0108)
    solid_x0 = max(val * 0.35, inside_x - text_w - max_x * 0.008)
    solid_x0 = min(solid_x0, max(0.0, inside_x - text_w * 0.65))
    fade_w = max(max_x * 0.085, text_w * 1.65)
    fade_x0 = max(val * 0.18, solid_x0 - fade_w)
    if fade_x0 >= val:
        return None

    r, g, b, _ = to_rgba(bar_fc)
    n_steps = 96
    xs = np.linspace(fade_x0, val, n_steps)
    denom = max(1e-6, solid_x0 - fade_x0)
    t = np.clip((xs - fade_x0) / denom, 0.0, 1.0)
    # Cosine ease-in-out gives a seamless zero-slope transition from texture to solid
    alpha_ramp = (0.5 - 0.5 * np.cos(np.pi * t)) * max(0.0, min(1.0, float(bar_alpha)))

    grad = np.empty((1, n_steps, 4), dtype=float)
    grad[0, :, 0] = r
    grad[0, :, 1] = g
    grad[0, :, 2] = b
    grad[0, :, 3] = alpha_ramp

    veil = AxesImage(ax, interpolation="bilinear", origin="lower", zorder=3.6)
    veil.set_data(grad)
    veil.set_extent((fade_x0, val, y0, y0 + h))
    veil.set_clip_on(True)
    veil.set_clip_path(bar_art)
    veil.set_gid("subbar_hatch_fade_veil")
    ax.add_image(veil)

    # Re-stroke crisp outer border above the hatch and fade veil so edges stay razor-sharp
    if bar_lw and float(bar_lw) > 0.0:
        border = Rectangle(
            (0.0, y0),
            float(val),
            h,
            facecolor="none",
            edgecolor=bar_ec,
            linewidth=float(bar_lw),
            zorder=3.8,
        )
        border.set_gid("subbar_border_overlay")
        ax.add_patch(border)
    return veil


def _place_horizontal_bar_label(
    ax: Axes,
    *,
    bar_y_center: float,
    val: float,
    ext: tuple[float, float],
    max_x: float,
    val_txt: str,
    bar_fc: str,
    has_hatch: bool,
    placement: str,
    inside_min_frac: float,
    fontsize: float,
    pal: dict[str, Any],
    bar_art: Rectangle | None = None,
    bar_ec: Any = None,
    bar_lw: float = 0.0,
    bar_alpha: float = 1.0,
) -> Any:
    """Render a horizontal bar's value label with placement control and smooth hatch-fade legibility."""
    mode = str(placement or "auto").strip().lower()
    inside_x = val - ext[0] - max_x * 0.013
    if mode == "outside":
        is_inside = False
    elif mode == "inside":
        # Honor inside unless bar is physically narrower than minimum readable text span
        is_inside = inside_x >= max_x * 0.08
    else:
        is_inside = inside_x >= max_x * inside_min_frac

    if is_inside:
        tx = inside_x
        ha = "right"
        tclr = contrasting_ink(bar_fc)
    else:
        tx = val + ext[1] + max_x * 0.014
        ha = "left"
        tclr = pal["text"]

    if is_inside and has_hatch and bar_art is not None:
        _add_hatch_fade_veil(
            ax,
            bar_art=bar_art,
            val=val,
            inside_x=inside_x,
            max_x=max_x,
            val_txt=val_txt,
            bar_fc=bar_fc,
            bar_ec=bar_ec,
            bar_lw=bar_lw,
            bar_alpha=bar_alpha,
        )

    t_lbl = ax.text(
        tx,
        bar_y_center,
        val_txt,
        va="center",
        ha=ha,
        color=tclr,
        fontsize=fontsize,
        fontweight="bold",
        zorder=6.0,
    )
    if not is_inside:
        _apply_video_text_halo(t_lbl, pal)
    elif tclr.lower() in ("#ffffff", "#f8fafc", "white"):
        _apply_video_text_halo(t_lbl, pal, subtle=True)
    return t_lbl


def _add_hatch_overlay(
    ax: Axes,
    *,
    y_bottom: float,
    width: float,
    height: float,
    bar_fc: str,
    tex: dict[str, Any],
) -> Rectangle | None:
    """Add a lightweight zero-fill translucent hatch overlay patch on top of a solid bar."""
    pat = str(tex.get("pattern") or "")
    if not pat or width <= 0.0:
        return None
    hatch_rgba = _hatch_stroke_rgba(bar_fc, float(tex.get("opacity") or 0.35))
    overlay = Rectangle(
        (0.0, float(y_bottom)),
        float(width),
        float(height),
        facecolor="none",
        edgecolor=hatch_rgba,
        linewidth=0.0,
        hatch=pat,
        zorder=3.3,
    )
    lw = float(tex.get("linewidth") or 0.65)
    if hasattr(overlay, "set_hatch_linewidth"):
        overlay.set_hatch_linewidth(lw)
    overlay.set_gid("subbar_hatch_overlay")
    ax.add_patch(overlay)
    return overlay


def _draw_horizontal_bars(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    pal = _palette_for_cfg(cfg)
    spec = METRIC_SPECS[cfg.metric]
    extra_metrics = resolve_additional_bar_metrics(cfg.metric, cfg.additional_bar_metrics)
    active_metrics = [cfg.metric, *extra_metrics]
    k_bars = len(active_metrics)
    bar_alpha = float(pal.get("bar_alpha") or 1.0)
    placement = str(cfg.bar_label_placement or "auto").strip().lower()

    plot_cases, primary_vals, primary_sds = _prepare_bar_series(cases, cfg.metric, cfg.latency_stage)
    if not plot_cases:
        _draw_empty_message(fig, cfg.title, f"No selected cases have {spec['label']} data for this stage.", pal)
        return

    # Single-metric fast path (preserves exact existing layout + value placement & video overlay polish)
    if k_bars == 1:
        is_lat = bool(spec["is_latency"])
        cis = [active_latency_ci95(tc, cfg.metric, cfg.latency_stage) if is_lat else None for tc in plot_cases]
        extents = [
            _bar_whisker_extents(sd, ci, cfg.bar_error_bars) if is_lat else (0.0, 0.0)
            for sd, ci in zip(primary_sds, cis)
        ]

        ax = _setup_canvas(fig, pal)
        y_pos = np.arange(len(plot_cases))
        labels = [_resolve_label(tc, common_set, cfg.custom_labels) for tc in plot_cases]
        face_colors, edge_colors, line_widths = _bar_colors(plot_cases, cfg, pal)

        bars = ax.barh(
            y_pos,
            primary_vals,
            height=0.58,
            color=face_colors,
            edgecolor=edge_colors,
            linewidth=line_widths,
            alpha=bar_alpha,
            zorder=3.0,
        )
        if is_lat:
            _draw_bar_error_bars(ax, y_pos, primary_vals, primary_sds, cis, cfg.bar_error_bars, horizontal=True, pal=pal)

        if placement == "outside":
            right_pad = 1.28 if (is_lat and cfg.show_bar_ci_text) else 1.18
        else:
            right_pad = 1.22 if (is_lat and cfg.show_bar_ci_text) else 1.15
        max_x = max(1.0, max((v + ext[1] for v, ext in zip(primary_vals, extents)), default=10.0) * right_pad)
        if spec.get("pct_scale"):
            max_x = max(105.0, max_x)
        ax.set_xlim(0, max_x)

        inside_min_frac = 0.22 if (is_lat and cfg.show_bar_ci_text) else 0.12
        for bar, val, ext, ci, fc in zip(bars, primary_vals, extents, cis, face_colors):
            val_txt = format_metric(val, cfg.metric, with_suffix=not is_lat)
            if is_lat and cfg.show_bar_ci_text and ci is not None:
                val_txt = f"{val_txt} ± {ci[2]:.2f}"
            _place_horizontal_bar_label(
                ax,
                bar_y_center=bar.get_y() + bar.get_height() / 2.0,
                val=val,
                ext=ext,
                max_x=max_x,
                val_txt=val_txt,
                bar_fc=fc,
                has_hatch=False,
                placement=placement,
                inside_min_frac=inside_min_frac,
                fontsize=9.5 if (is_lat and cfg.show_bar_ci_text) else 10.0,
                pal=pal,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, color=pal["text"], fontsize=9)
        _style_axes(ax, pal, horizontal=True, xlabel=spec["axis"])
        _finalize_figure(fig, ax, cfg, auto_pills, pal)
        return

    # Grouped Multi-Metric Horizontal Bars (`k_bars >= 2`)
    ax = _setup_canvas(fig, pal)
    n_cases = len(plot_cases)
    y_centers = np.arange(n_cases, dtype=float)
    labels = [_resolve_label(tc, common_set, cfg.custom_labels) for tc in plot_cases]
    base_face_colors, edge_colors, line_widths = _bar_colors(plot_cases, cfg, pal)

    group_band = 0.78
    sub_gap = 0.035
    bar_h = max(0.14, (group_band - sub_gap * (k_bars - 1)) / k_bars)
    textures = resolve_subbar_textures(
        k_bars,
        texture_mode=cfg.subbar_texture_mode,
        texture_opacity=cfg.subbar_texture_opacity,
        custom_patterns=cfg.subbar_custom_patterns,
    )

    # Collect values, SDs, and CIs safely per series (never crashing if a sub-metric lacks CI/data)
    series_vals: list[list[float | None]] = []
    series_sds: list[list[float]] = []
    series_cis: list[list[tuple[float, float, float] | None]] = []
    series_exts: list[list[tuple[float, float]]] = []
    all_max_right: list[float] = []

    for m_key in active_metrics:
        m_spec = METRIC_SPECS[m_key]
        m_is_lat = bool(m_spec["is_latency"])
        vals_j: list[float | None] = []
        sds_j: list[float] = []
        cis_j: list[tuple[float, float, float] | None] = []
        exts_j: list[tuple[float, float]] = []
        for tc in plot_cases:
            v = extract_metric(tc, m_key, cfg.latency_stage)
            vals_j.append(float(v) if v is not None else None)
            if v is None:
                sds_j.append(0.0)
                cis_j.append(None)
                exts_j.append((0.0, 0.0))
                continue
            ci_v: tuple[float, float, float] | None = None
            sd_v = 0.0
            if m_is_lat and m_key in ("geomean", "mean", "median"):
                st = active_latency_stats(tc, cfg.latency_stage) or {}
                sd_v = float(st.get("stddev") or 0.0)
                ci_v = active_latency_ci95(tc, m_key, cfg.latency_stage)
            elif not m_is_lat:
                t_st = (tc.get("telemetry_stats") or {}).get(m_key) or {}
                if int(t_st.get("count") or 0) >= 2:
                    sd_v = float(t_st.get("stddev") or 0.0)
                    ci_v = active_metric_ci95(tc, m_key, cfg.latency_stage)
            ext_v = _bar_whisker_extents(sd_v, ci_v, cfg.bar_error_bars) if (ci_v is not None or sd_v > 0.0) else (0.0, 0.0)
            sds_j.append(sd_v)
            cis_j.append(ci_v)
            exts_j.append(ext_v)
            all_max_right.append(float(v) + ext_v[1])
        series_vals.append(vals_j)
        series_sds.append(sds_j)
        series_cis.append(cis_j)
        series_exts.append(exts_j)

    if placement == "outside":
        right_mult = 1.26 if cfg.show_bar_ci_text else 1.20
    else:
        right_mult = 1.22 if cfg.show_bar_ci_text else 1.18
    max_x = max(1.0, max(all_max_right, default=10.0) * right_mult)
    if spec.get("pct_scale"):
        max_x = max(105.0, max_x)
    ax.set_xlim(0, max_x)

    # Subtle inter-group dividers so each case cluster reads unambiguously
    div_alpha = 0.22 if pal.get("is_transparent") else 0.35
    for idx_sep in range(n_cases - 1):
        ax.axhline(idx_sep + 0.5, color=pal["spine"], linestyle="-", linewidth=0.65, alpha=div_alpha, zorder=1)

    legend_handles: list[Any] = []
    legend_labels: list[str] = []
    any_ci_drawn = False
    any_sd_drawn = False
    val_fontsize = 8.4 if k_bars >= 3 else 9.0
    inside_min_frac = 0.16
    texture_only_legend = cfg.bar_style == "custom"
    any_texture_active = any(bool(t.get("pattern")) for t in textures)
    _neutral_solid_swatches = (
        ("#CBD5E1", "#94A3B8", "#64748B", "#475569")
        if pal["is_dark"]
        else ("#94A3B8", "#64748B", "#475569", "#334155")
    )

    for j, m_key in enumerate(active_metrics):
        m_spec = METRIC_SPECS[m_key]
        m_short = str(m_spec.get("short_label") or m_spec["label"])
        y_offsets = y_centers + (j - (k_bars - 1) / 2.0) * (bar_h + sub_gap)
        sub_colors = [
            _derive_subbar_color(bc, j, is_dark=bool(pal["is_dark"]))
            for bc in base_face_colors
        ]
        tex = textures[j] if j < len(textures) else {"pattern": "", "opacity": 0.0, "linewidth": 0.0}
        has_hatch = bool(tex["pattern"])

        # Legend swatch: when Custom Colors are used, show texture-only neutral swatches (never Case #1's colors)
        if texture_only_legend:
            if any_texture_active:
                swatch_fc: Any = (11.0 / 255.0, 16.0 / 255.0, 26.0 / 255.0, 0.55) if pal.get("is_transparent") else "none"
                swatch_ec: Any = "#E2E8F0" if pal["is_dark"] else "#334155"
                swatch_alpha = 1.0
                swatch_lw = 0.95
            else:
                swatch_fc = _neutral_solid_swatches[j % len(_neutral_solid_swatches)]
                swatch_ec = "#090D16" if pal.get("is_transparent") else pal["bar_edge"]
                swatch_alpha = bar_alpha
                swatch_lw = 0.8
        else:
            swatch_fc = sub_colors[0] if sub_colors else pal["accent"]
            swatch_ec = edge_colors[0] if edge_colors else pal["bar_edge"]
            swatch_alpha = bar_alpha
            swatch_lw = 0.8

        base_swatch = Rectangle(
            (0, 0),
            1,
            1,
            facecolor=swatch_fc,
            edgecolor=swatch_ec,
            linewidth=swatch_lw,
            alpha=swatch_alpha,
        )
        if has_hatch:
            raw_pat = str(tex["pattern"])
            # Increase hatch density & subtle contrast inside the compact legend swatch so texture reads clearly
            unit_ch = raw_pat[0] if raw_pat else ""
            leg_pat = (unit_ch * min(6, max(4, len(raw_pat) * 2))) if (unit_ch and set(raw_pat) == {unit_ch}) else raw_pat
            if texture_only_legend:
                leg_op = min(0.95, float(tex["opacity"]) * 1.15 + 0.30)
                leg_stroke_rgba = (
                    (248.0 / 255.0, 250.0 / 255.0, 252.0 / 255.0, leg_op)
                    if pal["is_dark"]
                    else (30.0 / 255.0, 41.0 / 255.0, 59.0 / 255.0, leg_op)
                )
            else:
                leg_op = min(0.95, float(tex["opacity"]) * 1.35 + 0.14)
                leg_stroke_rgba = _hatch_stroke_rgba(str(swatch_fc), leg_op)
            hatch_swatch = Rectangle(
                (0, 0),
                1,
                1,
                facecolor="none",
                edgecolor=leg_stroke_rgba,
                linewidth=0.0,
                hatch=leg_pat,
            )
            if hasattr(hatch_swatch, "set_hatch_linewidth"):
                hatch_swatch.set_hatch_linewidth(max(0.85, float(tex["linewidth"]) * 1.15))
            legend_handles.append((base_swatch, hatch_swatch))
        else:
            legend_handles.append(base_swatch)
        legend_labels.append(m_short)

        for i in range(n_cases):
            val = series_vals[j][i]
            if val is None:
                continue
            yi = float(y_offsets[i])
            fc = sub_colors[i]
            ec = edge_colors[i]
            lw = line_widths[i]
            bar_art = ax.barh(
                [yi],
                [val],
                height=bar_h,
                color=[fc],
                edgecolor=[ec],
                linewidth=[lw],
                alpha=bar_alpha,
                zorder=3.0,
            )[0]
            if has_hatch:
                _add_hatch_overlay(
                    ax,
                    y_bottom=bar_art.get_y(),
                    width=val,
                    height=bar_art.get_height(),
                    bar_fc=fc,
                    tex=tex,
                )

            ext = series_exts[j][i]
            ci_v = series_cis[j][i]
            sd_v = series_sds[j][i]
            if cfg.bar_error_bars in ("sd", "both") and sd_v > 0.0:
                ax.errorbar(
                    [val],
                    [yi],
                    xerr=[sd_v],
                    fmt="none",
                    ecolor=pal["err_bar"],
                    elinewidth=1.3,
                    capsize=2.8,
                    capthick=1.2,
                    alpha=0.85,
                    zorder=4.0,
                )
                any_sd_drawn = True
            if cfg.bar_error_bars in ("ci95", "both") and ci_v is not None and (ci_v[0] > 0.0 or ci_v[1] > 0.0):
                ax.errorbar(
                    [val],
                    [yi],
                    xerr=np.array([[ci_v[0]], [ci_v[1]]], dtype=float),
                    fmt="none",
                    ecolor=pal["ci_bar"],
                    elinewidth=1.6,
                    capsize=3.2,
                    capthick=1.4,
                    zorder=4.6,
                )
                any_ci_drawn = True

            val_txt = format_metric(val, m_key, with_suffix=False)
            if cfg.show_bar_ci_text and ci_v is not None:
                val_txt = f"{val_txt} ± {ci_v[2]:.2f}"
            _place_horizontal_bar_label(
                ax,
                bar_y_center=bar_art.get_y() + bar_art.get_height() / 2.0,
                val=val,
                ext=ext,
                max_x=max_x,
                val_txt=val_txt,
                bar_fc=fc,
                has_hatch=has_hatch,
                placement=placement,
                inside_min_frac=inside_min_frac,
                fontsize=val_fontsize,
                pal=pal,
                bar_art=bar_art,
                bar_ec=ec,
                bar_lw=lw,
                bar_alpha=bar_alpha,
            )

    if any_ci_drawn:
        legend_handles.append(Line2D([0], [0], color=pal["ci_bar"], lw=1.6))
        legend_labels.append("95% CI")
    if any_sd_drawn:
        legend_handles.append(Line2D([0], [0], color=pal["err_bar"], lw=1.3))
        legend_labels.append("±1 SD")

    if legend_handles:
        leg = ax.legend(
            handles=legend_handles,
            labels=legend_labels,
            handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)},
            loc="lower right",
            bbox_to_anchor=(1.0, 1.015),
            ncol=min(5, len(legend_handles)),
            frameon=False,
            fontsize=8.5,
            handlelength=2.3,
            handleheight=1.15,
            handletextpad=0.6,
            columnspacing=1.25,
            borderaxespad=0.0,
        )
        for lt in leg.get_texts():
            lt.set_color(pal["text"] if pal.get("is_transparent") else pal["text_muted"])
            _apply_video_text_halo(lt, pal)

    ax.set_yticks(y_centers)
    ax.set_yticklabels(labels, color=pal["text"], fontsize=9)
    # Lock explicit Y limits so AxesImage fade veils never trigger sticky-edge autoscaling
    ax.set_ylim(-0.56, n_cases - 0.44)
    _style_axes(ax, pal, horizontal=True, xlabel=_grouped_bars_axis_label(active_metrics))
    _finalize_figure(fig, ax, cfg, auto_pills, pal)


def _draw_vertical_bars(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    pal = _palette_for_cfg(cfg)
    spec = METRIC_SPECS[cfg.metric]
    raw_cases, raw_vals, raw_sds = _prepare_bar_series(cases, cfg.metric, cfg.latency_stage)
    if not raw_cases:
        _draw_empty_message(fig, cfg.title, f"No selected cases have {spec['label']} data for this stage.", pal)
        return
    val_sd_by_id = {tc["id"]: (v, s) for tc, v, s in zip(raw_cases, raw_vals, raw_sds)}
    plot_cases, app_zones = _group_cases_by_app(raw_cases)
    vals = [val_sd_by_id[tc["id"]][0] for tc in plot_cases]
    sds = [val_sd_by_id[tc["id"]][1] for tc in plot_cases]
    is_lat = bool(spec["is_latency"])
    cis = [active_latency_ci95(tc, cfg.metric, cfg.latency_stage) if is_lat else None for tc in plot_cases]
    extents = [
        _bar_whisker_extents(sd, ci, cfg.bar_error_bars) if is_lat else (0.0, 0.0)
        for sd, ci in zip(sds, cis)
    ]
    label_common_set = (common_set | {"tested_app"}) if app_zones else common_set

    ax = _setup_canvas(fig, pal)
    x_pos = np.arange(len(plot_cases))
    labels = [
        "\n".join(textwrap.fill(line, width=22) for line in _resolve_label(tc, label_common_set, cfg.custom_labels).splitlines())
        for tc in plot_cases
    ]
    face_colors, edge_colors, line_widths = _bar_colors(plot_cases, cfg, pal)

    bars = ax.bar(
        x_pos, vals, width=0.52, color=face_colors, edgecolor=edge_colors, linewidth=line_widths, zorder=3
    )
    if is_lat:
        _draw_bar_error_bars(ax, x_pos, vals, sds, cis, cfg.bar_error_bars, horizontal=False, pal=pal)

    auto_y_hi = max(1.0, max((v + ext[1] for v, ext in zip(vals, extents)), default=10.0) * 1.18)
    if spec.get("pct_scale"):
        auto_y_hi = max(110.0, auto_y_hi)
    y_lo, y_hi = _resolve_y_limits(0.0, auto_y_hi, cfg)
    y_span = max(1e-6, y_hi - y_lo)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(-0.6, max(len(plot_cases) - 0.4, 0.6))
    _draw_app_background_bands(
        ax,
        app_zones,
        [y_lo] * len(plot_cases),
        [v + ext[1] for v, ext in zip(vals, extents)],
        y_lo,
        y_hi,
        pal,
    )

    inside_min_frac = 0.18 if (is_lat and cfg.show_bar_ci_text) else 0.14
    for bar, val, ext, ci, fc in zip(bars, vals, extents, cis, face_colors):
        cx = bar.get_x() + bar.get_width() / 2.0
        val_txt = format_metric(val, cfg.metric, with_suffix=True)
        if is_lat and cfg.show_bar_ci_text and ci is not None:
            val_txt = f"{val_txt}\n±{ci[2]:.2f}"
        if val >= y_lo + y_span * inside_min_frac:
            text_y, text_color = y_lo + y_span * 0.035, contrasting_ink(fc)
        else:
            text_y, text_color = max(y_lo + y_span * 0.025, val + ext[1] + y_span * 0.025), pal["text"]
        ax.text(
            cx,
            text_y,
            val_txt,
            ha="center",
            va="bottom",
            color=text_color,
            fontsize=8.4 if (is_lat and cfg.show_bar_ci_text) else 9.5,
            fontweight="bold",
            linespacing=1.08,
            zorder=5,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, color=pal["text"], fontsize=8.5)
    _style_axes(ax, pal, horizontal=False, ylabel=spec["v_axis"])

    _draw_overlay_axis(ax, plot_cases, cfg.overlay_metric, cfg.connect_overlay, pal)
    _finalize_figure(fig, ax, cfg, auto_pills, pal)


def _draw_range_plot(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    pal = _palette_for_cfg(cfg)
    spec = METRIC_SPECS[cfg.metric]
    is_lat = bool(spec.get("is_latency"))
    lat_metric = cfg.metric if cfg.metric in ("geomean", "mean", "median") else "geomean"

    plot_pairs = [(tc, st) for tc in cases if (st := active_metric_stats(tc, cfg.metric, cfg.latency_stage))]
    if not plot_pairs:
        empty_msg = (
            "No selected cases have latency data for this stage."
            if is_lat
            else f"No selected cases have {spec['label']} telemetry data."
        )
        _draw_empty_message(fig, cfg.title, empty_msg, pal)
        return

    raw_cases = [tc for tc, _ in plot_pairs]
    stats_by_id = {tc["id"]: st for tc, st in plot_pairs}
    plot_cases, app_zones = _group_cases_by_app(raw_cases)
    stats_list = [stats_by_id[tc["id"]] for tc in plot_cases]
    label_common_set = (common_set | {"tested_app"}) if app_zones else common_set
    ax = _setup_canvas(fig, pal)

    x_pos = np.arange(len(plot_cases))
    if is_lat:
        avgs = [float(st.get(lat_metric) or st.get("geomean") or 0.0) for st in stats_list]
    else:
        avgs = [float(st.get("mean") if st.get("mean") is not None else 0.0) for st in stats_list]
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
    cis = [
        active_latency_ci95(tc, lat_metric, cfg.latency_stage) if (is_lat and cfg.range_show_ci) else None
        for tc in plot_cases
    ]

    higher_better = bool(spec.get("higher_is_better"))
    max_clr = pal["positive"] if higher_better else pal["danger"]
    min_clr = pal["danger"] if higher_better else pal["positive"]

    vendor_colors = resolve_vendor_colors(plot_cases, cfg)
    vendor_edges = [contrast_vendor_color(vc, dark_mode=cfg.dark_mode) for vc in vendor_colors]

    drew_range_ci = False
    ci_stroke_fx = [
        pe.Stroke(linewidth=5.2, foreground=pal["ci_bar_edge"], alpha=0.58),
        pe.Normal(),
    ]
    ci_cap_stroke_fx = [
        pe.Stroke(linewidth=3.6, foreground=pal["ci_bar_edge"], alpha=0.68),
        pe.Normal(),
    ]

    ax.vlines(x_pos, mins, maxs, colors=pal["spine"], linestyles="--", linewidth=1.2, alpha=0.85, zorder=2)
    for x, mn, mx, avg, psd, msd, ci, vc, ve in zip(
        x_pos, mins, maxs, avgs, plus_sd, minus_sd, cis, vendor_colors, vendor_edges
    ):
        # Solid vendor-colored ±1 SD interval band + end caps
        if psd - msd > 0.01:
            ax.plot([x, x], [msd, psd], color=ve, linewidth=3.4, alpha=0.85, solid_capstyle="butt", zorder=3)
            ax.scatter([x, x], [msd, psd], color=ve, marker="_", s=105, linewidths=2.2, zorder=4)

        has_ci = ci is not None and (ci[0] > 0.0 or ci[1] > 0.0)
        if has_ci:
            ci_lo = max(0.0, avg - ci[0])
            ci_hi = avg + ci[1]
            ci_line = ax.plot(
                [x, x],
                [ci_lo, ci_hi],
                color=pal["ci_bar"],
                linewidth=3.8,
                solid_capstyle="butt",
                zorder=4.5,
            )[0]
            ci_line.set_path_effects(ci_stroke_fx)
            ci_caps = ax.scatter(
                [x, x],
                [ci_lo, ci_hi],
                color=pal["ci_bar"],
                marker="_",
                s=145,
                linewidths=2.0,
                zorder=5.2,
            )
            ci_caps.set_path_effects(ci_cap_stroke_fx)
            drew_range_ci = True

        if mx - mn > 1e-6:
            ax.scatter([x], [mn], color=min_clr, edgecolors=pal["ax_bg"], linewidths=0.8, s=42, zorder=5)
            ax.scatter([x], [mx], color=max_clr, edgecolors=pal["ax_bg"], linewidths=0.8, s=42, zorder=5)
        ax.scatter(
            [x],
            [avg],
            color=vc,
            edgecolors=pal["ax_bg"],
            linewidths=1.0,
            marker="D",
            s=48 if has_ci else 62,
            zorder=6,
        )

    ci_his = [a + ci[1] for a, ci in zip(avgs, cis) if ci is not None]
    auto_y_hi = max(1.0, max(maxs + plus_sd + ci_his, default=10.0) * 1.15)
    y_lo, y_hi = _resolve_y_limits(0.0, auto_y_hi, cfg)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(-0.7, max(len(plot_cases) - 0.3, 0.7))
    _draw_app_background_bands(ax, app_zones, mins, maxs, y_lo, y_hi, pal)

    for x, mn, mx, avg, psd, msd, ci, vc, ve in zip(
        x_pos, mins, maxs, avgs, plus_sd, minus_sd, cis, vendor_colors, vendor_edges
    ):
        avg_txt_clr = contrasting_ink(vc)
        has_span = (mx - mn) > 1e-6
        if has_span:
            ax.annotate(
                format_metric(mx, cfg.metric, with_suffix=False),
                (x, mx), xytext=(0, 8), textcoords="offset points",
                ha="center", va="bottom", color=pal["text"], fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.14", fc=pal["surface"], ec=max_clr, lw=1.0),
            )
            ax.annotate(
                format_metric(mn, cfg.metric, with_suffix=False),
                (x, mn), xytext=(0, -10), textcoords="offset points",
                ha="center", va="top", color=pal["text"], fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.14", fc=pal["surface"], ec=min_clr, lw=1.0),
            )
        avg_lbl = format_metric(avg, cfg.metric, with_suffix=False)
        if is_lat and cfg.show_bar_ci_text and ci is not None:
            avg_lbl = f"{avg_lbl} ± {ci[2]:.2f}"
        ax.annotate(
            avg_lbl,
            (x, avg), xytext=(11, 0), textcoords="offset points",
            ha="left", va="center", color=avg_txt_clr, fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.14", fc=vc, ec=ve, lw=1.0),
        )
        if psd - avg > 0.01:
            for y_sd in (psd, msd):
                ax.annotate(
                    format_metric(y_sd, cfg.metric, with_suffix=False),
                    (x, y_sd), xytext=(-10, 0), textcoords="offset points",
                    ha="right", va="center", color=pal["text_muted"], fontsize=8,
                )

    ax.set_xticks(x_pos)
    wrapped_xlabels = [
        "\n".join(textwrap.fill(line, width=22) for line in _resolve_label(tc, label_common_set, cfg.custom_labels).splitlines())
        for tc in plot_cases
    ]
    ax.set_xticklabels(wrapped_xlabels, fontsize=8.5)
    ax.tick_params(axis="x", length=4, color=pal["spine"], labelcolor=pal["text"], pad=6)
    ax.tick_params(axis="y", colors=pal["text_muted"], labelsize=9)
    ax.yaxis.grid(True, color=pal["grid"], linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(pal["spine"])
    ax.spines["bottom"].set_color(pal["spine"])

    total_n = sum(int(st.get("count") or 0) for st in stats_list)
    if is_lat:
        stage_prefix = "PC Latency" if cfg.latency_stage == "PC_LATENCY" else "System Latency"
        y_label = f"{stage_prefix} · {lat_metric.capitalize()} (ms) · Total n = {total_n}"
    else:
        y_label = f"{spec['v_axis']} · n = {total_n} runs" if total_n > 0 else spec["v_axis"]
    ax.set_ylabel(y_label, color=pal["text_muted"], fontsize=9.5)

    fg_vendor_edges = [ve for tc, ve in zip(plot_cases, vendor_edges) if tc.get("fg_technology")]
    uniq_fg_clrs = list(dict.fromkeys(fg_vendor_edges))
    legend_v_clr = uniq_fg_clrs[0] if len(uniq_fg_clrs) == 1 else pal["accent"]
    max_lbl = "Longest" if is_lat else "Max (Run)"
    min_lbl = "Shortest" if is_lat else "Min (Run)"
    center_lbl = lat_metric.capitalize() if is_lat else "Mean"
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=max_clr, markersize=6, label=max_lbl),
        plt.Line2D([0], [0], color=legend_v_clr, lw=3.0, label="±1 SD"),
    ]
    if drew_range_ci:
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                color=pal["ci_bar"],
                lw=2.6,
                marker="_",
                markersize=8.5,
                markeredgewidth=2.0,
                label="95% CI",
            )
        )
    legend_handles.extend(
        [
            plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=legend_v_clr, markeredgecolor=pal["ax_bg"], markersize=6.0, label=center_lbl),
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=min_clr, markersize=6, label=min_lbl),
        ]
    )
    has_overlay = cfg.overlay_metric != "none" and any(
        extract_metric(tc, cfg.overlay_metric, cfg.latency_stage) is not None for tc in plot_cases
    )
    if has_overlay:
        _draw_overlay_axis(ax, plot_cases, cfg.overlay_metric, cfg.connect_overlay, pal)
    ax.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(1.135 if has_overlay else 1.015, 0.5),
        ncol=1,
        frameon=True,
        facecolor=pal["surface"],
        edgecolor=pal["grid"],
        labelcolor=pal["text"],
        fontsize=8.5,
    )
    _finalize_figure(fig, ax, cfg, auto_pills, pal)



_PIPELINE_COLORS: dict[str, str] = PIPELINE_STAGE_COLORS

def _footer_style_for(kind: str | None, pal: dict[str, str]) -> dict[str, str] | None:
    if kind == "warp":
        return {"fc": pal["info_bg"], "ec": pal["info_ec"], "color": pal["info_text"]}
    if kind == "info":
        return {"fc": pal["chip_bg"], "ec": pal["chip_ec"], "color": pal["chip_text"]}
    if kind == "warn":
        return {"fc": pal["warn_bg"], "ec": pal["warn_ec"], "color": pal["warn_text"]}
    return None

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


def _sw_source_names(bd: dict[str, Any]) -> tuple[str, str]:
    """Return (display_name, short_tag) for the software telemetry source backing a pipeline breakdown."""
    sys_name = str(bd.get("pm_source_system") or "").upper()
    metric = str(bd.get("pm_source_metric") or "").upper()
    if sys_name == "CAPFRAMEX" or metric.startswith("CFX_"):
        return "CapFrameX", "CFX"
    return "PresentMon", "PM"


def _pm_stage_items(bd: dict[str, Any]) -> list[tuple[str, str, float, str]]:
    """Return software-telemetry stage tuples: (seg_key, stepped_label, width_ms, color)."""
    src_name, _ = _sw_source_names(bd)
    items: list[tuple[str, str, float, str]] = []
    if bd.get("os_sampling_ms") is not None and bd.get("game_cpu_ms") is not None:
        items.append(("os_sampling", f"OS / Input\n({src_name})", max(0.0, float(bd["os_sampling_ms"])), _PIPELINE_COLORS["os_sampling"]))
        items.append(("game_cpu", f"Game CPU\n({src_name})", max(0.0, float(bd["game_cpu_ms"])), _PIPELINE_COLORS["game_cpu"]))
    elif bd.get("render_ms") is None and bd.get("flip_wait_ms") is None:
        items.append(("game_cpu", f"PC Latency\n({src_name})", max(0.0, float(bd["pm_pc_ms"] or 0.0)), _PIPELINE_COLORS["game_cpu"]))
        return items
    else:
        items.append(("game_cpu", f"OS + Game CPU\n({src_name})", max(0.0, float(bd["os_game_cpu_ms"] or 0.0)), _PIPELINE_COLORS["game_cpu"]))

    if bd.get("render_ms") is not None:
        items.append(("render", f"Render Queue + GPU\n({src_name})", max(0.0, float(bd["render_ms"])), _PIPELINE_COLORS["render"]))
        items.append(("flip_wait", f"Composite / Flip Wait\n({src_name})", max(0.0, float(bd["flip_wait_ms"] or 0.0)), _PIPELINE_COLORS["flip_wait"]))
    elif bd.get("flip_wait_ms") is not None:
        items.append(("flip_wait", f"Present -> Display\n({src_name})", max(0.0, float(bd["flip_wait_ms"])), _PIPELINE_COLORS["flip_wait"]))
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
        src_name, src_short = _sw_source_names(bd)
        hid = max(0.0, float(bd["hid_ms"] or 0.0))
        e2e = max(0.0, float(bd["e2e_ms"] or 0.0))
        pm_pc = max(0.0, float(bd["pm_pc_ms"] or 0.0))
        disp_raw = float(bd["display_raw_ms"] or 0.0)

        forward.append(("hid", "HID Input\n(OSLTT)", hid, _PIPELINE_COLORS["hid"]))
        forward.extend(_pm_stage_items(bd))
        pm_ref_x = hid + pm_pc
        pm_ref_label = (
            f"Unwarped Render Pipeline ({src_short}): {pm_ref_x:.2f} ms"
            if has_warp
            else f"{src_name} PC Latency: {pm_pc:.2f} ms"
        )

        if disp_raw >= 0.0:
            forward.append(("display", "Display\n(Derived: Scanout + Pixel)", disp_raw, _PIPELINE_COLORS["display"]))
            stacked_tot_txt = f"{e2e:.2f} ms"
        elif has_warp:
            saved = abs(disp_raw)
            pullback = (e2e, saved)
            footer_note = (
                f"Frame Warp reduced measured E2E by {saved:.2f} ms below unwarped {src_name} PC Latency "
                f"(true reprojection gain also offsets display scanout + pixel response)"
            )
            footer_style = "warp"
            stacked_tot_txt = f"{e2e:.2f} ms (-{saved:.1f} ms Warp)"
        else:
            stacked_tot_txt = f"{e2e:.2f} ms"

        total_label = "Measured E2E\n(OSLTT)"
        total_val = e2e
        total_color = _PIPELINE_COLORS["e2e_total"]
        x_label = (
            f"Cumulative Mean Latency (ms) · {bd['paired_runs']} paired run(s) · "
            f"OSLTT n={bd['osltt_shots']} · {bd['pm_source_label']} n={bd['pm_samples']}"
        )

    elif mode == "PM_ONLY":
        src_name, _ = _sw_source_names(bd)
        pm_pc = max(0.0, float(bd["pm_pc_ms"] or 0.0))
        forward.extend(_pm_stage_items(bd))
        total_label = f"PC Latency Total\n({src_name})"
        total_val = pm_pc
        total_color = _PIPELINE_COLORS["pc_total"]
        stacked_tot_txt = f"{pm_pc:.2f} ms (SW)"
        x_label = (
            f"Cumulative Mean Latency (ms) · {src_name}-only ({bd['total_pm_runs']} run(s), "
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
        total_label = "Measured E2E\n(OSLTT)"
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
    pal = _palette_for_cfg(cfg)
    tc = pick_waterfall_case(cases, cfg.waterfall_case_id)
    if not tc or not tc.get("pipeline_breakdown"):
        _draw_empty_message(fig, cfg.title, "No selected cases have OSLTT or PresentMon pipeline breakdown data.", pal)
        return

    model = _build_pipeline_model(tc)
    stages: list[tuple[str, float, float, str, str]] = []
    cursor = 0.0
    for _, lbl, width, color in model["forward"]:
        stages.append((lbl, cursor, width, color, "stage"))
        cursor += width
    # Do NOT draw Frame Warp as a subtractive bar row — visualize it as a net E2E reduction gap on the Measured E2E row
    stages.append((model["total_label"], 0.0, model["total_val"], model["total_color"], "total"))

    ax = _setup_canvas(fig, pal)
    bar_h = 0.56
    pm_ref_x, pm_ref_label = model["pm_ref_x"], model["pm_ref_label"]
    pullback = model["pullback"]
    base_max = max(
        [left + width for _, left, width, _, _ in stages]
        + ([float(pm_ref_x)] if pm_ref_x is not None else []),
        default=10.0,
    )
    # Leave generous horizontal room on the right for the late-stage reprojection callout when active
    max_x = max(1.0, base_max * (1.58 if pullback is not None else 1.18))

    total_idx = len(stages) - 1
    for idx, (_, left, width, color, kind) in enumerate(stages):
        is_total = kind == "total"
        ax.barh(
            idx, width, left=left, height=bar_h, color=color,
            edgecolor=pal["positive"] if is_total else pal["bar_edge"],
            linewidth=1.2 if is_total else 0.7,
            zorder=3,
        )
        if not is_total and idx < total_idx - 1:
            conn_x = left + width
            ax.plot(
                [conn_x, conn_x], [idx + bar_h / 2.0, idx + 1 - bar_h / 2.0],
                color=pal["spine"],
                linestyle="--", linewidth=0.9, zorder=2,
            )

        val_txt = f"{width:.2f} ms"
        if width >= max_x * 0.10:
            txt_color = contrasting_ink(color)
            ax.text(
                left + width / 2.0, idx, val_txt, ha="center", va="center",
                color=txt_color, fontsize=9.5, fontweight="bold", zorder=5,
            )
        else:
            ax.text(
                left + width + max_x * 0.012, idx, val_txt, ha="left", va="center",
                color=pal["text"], fontsize=9.2, fontweight="bold", zorder=5,
            )

    # Subtle horizontal dashed divider separating Unwarped Render Pipeline (top) from Measured E2E Output (bottom)
    divider_y = total_idx - 0.5
    ax.axhline(
        divider_y,
        color=pal["spine"] if pullback is not None else pal["grid"],
        linestyle="--" if pullback is not None else "-",
        linewidth=1.1 if pullback is not None else 1.0,
        alpha=0.85,
        zorder=1,
    )

    if pm_ref_x is not None and pm_ref_label:
        ax.axvline(
            pm_ref_x,
            color=pal["accent"] if pullback is None else pal["info"],
            linestyle="--" if pullback is not None else ":",
            linewidth=1.3 if pullback is not None else 1.1,
            alpha=0.88,
            zorder=2,
        )
        ha_ref = "right" if pm_ref_x > max_x * 0.38 else "left"
        dx_ref = -max_x * 0.012 if ha_ref == "right" else max_x * 0.012
        ax.text(
            pm_ref_x + dx_ref,
            -0.58,
            pm_ref_label,
            ha=ha_ref,
            va="bottom",
            color=pal["info_text"],
            fontsize=8.6,
            fontweight="bold",
        )

    # Frame Warp dimension arrow in the gap between Measured E2E bar end and Unwarped Render Pipeline dashed line
    if pullback is not None:
        pb_left, pb_width = pullback
        pb_right = pb_left + pb_width
        ax.annotate(
            "",
            xy=(pb_left, total_idx),
            xytext=(pb_right, total_idx),
            arrowprops=dict(
                arrowstyle="<->",
                color=pal["info"],
                lw=1.8,
                shrinkA=2,
                shrinkB=2,
            ),
            zorder=6,
        )
        ax.text(
            pb_right + max_x * 0.016,
            total_idx,
            f"{pb_width:.2f} ms net E2E reduction\n(late-stage reprojection)",
            ha="left",
            va="center",
            color=pal["info_text"],
            fontsize=8.6,
            fontweight="bold",
            zorder=6,
        )

    ax.set_yticks(np.arange(len(stages)))
    ax.set_yticklabels([s[0] for s in stages], color=pal["text"], fontsize=9)
    ax.set_xlim(0, max_x)
    # Set un-inverted limits BEFORE _style_axes(horizontal=True) which calls ax.invert_yaxis() once -> HID at top, E2E at bottom
    ax.set_ylim(-0.92 if pm_ref_x is not None else -0.55, len(stages) - 0.35)
    _style_axes(ax, pal, horizontal=True, xlabel=model["x_label"], x_fontsize=9.0)

    focus_summary = " · ".join(case_label_lines(tc, common_set))
    wf_pills: list[PillItem] = [
        (f"Case #{tc['id']}: {focus_summary}", {"fc": pal["ok_bg"], "ec": pal["ok_ec"], "color": pal["ok_text"]}),
        *auto_pills,
    ]
    _finalize_figure(
        fig,
        ax,
        cfg,
        wf_pills,
        pal,
        footer_note=model["footer_note"],
        footer_style=_footer_style_for(model["footer_style"], pal),
    )


def _draw_waterfall_stacked(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    pal = _palette_for_cfg(cfg)
    plot_cases = [c for c in cases if c.get("pipeline_breakdown")]
    if not plot_cases:
        _draw_empty_message(fig, cfg.title, "No selected cases have pipeline breakdown data.", pal)
        return

    ax = _setup_canvas(fig, pal)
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
        1.0,
        max(
            (max(m["total_val"], sum(w for _, _, w, _ in m["forward"])) for m in models),
            default=10.0,
        )
        * (1.30 if has_any_warp else 1.18),
    )

    bar_h = 0.56
    for idx, m in enumerate(models):
        left = 0.0
        pb = m["pullback"]
        for key, _, width, color in m["forward"]:
            if width <= 0.001:
                continue
            ax.barh(
                idx, width, left=left, height=bar_h, color=color, edgecolor=pal["bar_edge"],
                linewidth=0.7, hatch="//" if key == "osltt_unsplit" else None, zorder=3,
            )
            seg_end = left + width
            seg_mid = left + width / 2.0
            txt_color = contrasting_ink(color)
            if width >= max_x * 0.08:
                if pb is not None and seg_end > pb[0]:
                    # Segment is partially/fully overlapped by the Frame Warp pullback overlay:
                    # center the label inside the unobscured left portion when wide enough, otherwise
                    # draw it with a clean pill backdrop above the hatch so Render + GPU is always readable.
                    vis_w = max(0.0, pb[0] - left)
                    if vis_w >= max_x * 0.055:
                        ax.text(
                            left + vis_w / 2.0, idx, f"{width:.1f}", ha="center", va="center",
                            color=txt_color, fontsize=8.5, fontweight="bold", zorder=5,
                        )
                    else:
                        ax.text(
                            seg_mid, idx, f"{width:.1f}", ha="center", va="center",
                            color=txt_color, fontsize=8.3, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.12", fc=color, ec="none", alpha=0.92),
                            zorder=8,
                        )
                else:
                    ax.text(
                        seg_mid, idx, f"{width:.1f}", ha="center", va="center",
                        color=txt_color, fontsize=8.5, fontweight="bold", zorder=5,
                    )
            left += width

        if pb is not None:
            e2e_x, saved_w = pb[0], max(0.0, left - pb[0])
            if saved_w > 0.05:
                ax.barh(
                    idx, saved_w, left=e2e_x, height=bar_h, color=pal["info_bg"], edgecolor=pal["info_ec"],
                    linewidth=1.3, hatch="///", alpha=0.72, zorder=6,
                )
                ax.plot([e2e_x, e2e_x], [idx - bar_h / 2.0 - 0.07, idx + bar_h / 2.0 + 0.07], color=pal["positive"], linewidth=2.4, zorder=7)
                if saved_w >= max_x * 0.12:
                    ax.text(
                        e2e_x + saved_w / 2.0, idx, f"← -{saved_w:.1f}", ha="center", va="center",
                        color=pal["info_text"], fontsize=8.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.14", fc=pal["info_bg"], ec="none", alpha=0.92), zorder=8,
                    )

        end_x = max(left, m["total_val"])
        ax.text(
            end_x + max_x * 0.012, idx, m["stacked_tot_txt"], ha="left", va="center",
            color=pal["info_text"] if pb is not None else pal["text"], fontsize=9.2, fontweight="bold", zorder=7,
        )

    ax.set_yticks(np.arange(len(plot_cases)))
    ax.set_yticklabels([_resolve_label(tc, common_set, cfg.custom_labels) for tc in plot_cases], color=pal["text"], fontsize=9)
    ax.set_xlim(0, max_x)
    lat_hint = get_metric_spec("osltt_stock_ms").direction_hint
    _style_axes(ax, pal, horizontal=True, xlabel=f"Pipeline Stage Breakdown (Mean ms · {lat_hint})")

    sw_tags = {
        _sw_source_names(tc["pipeline_breakdown"])[1]
        for tc in plot_cases
        if tc.get("pipeline_breakdown") and tc["pipeline_breakdown"].get("mode") in ("PAIRED", "PM_ONLY")
    }
    sw_tag = "CFX" if sw_tags == {"CFX"} else ("PM/CFX" if len(sw_tags) > 1 else "PM")
    legend_handles = []
    for key, leg_lbl, color in _STACKED_LEGEND_SPECS:
        if key not in used_keys:
            continue
        display_lbl = f"Game CPU ({sw_tag})" if (key == "game_cpu" and any_split_os) else leg_lbl.replace("(PM)", f"({sw_tag})").replace("Unwarped PM", f"Unwarped {sw_tag}")
        if key == "flip_wait" and "render" not in used_keys:
            display_lbl = f"Present -> Display ({sw_tag})"
        if key == "warp_savings":
            legend_handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=pal["info_bg"], edgecolor=pal["info_ec"], hatch="///", label=display_lbl))
        else:
            legend_handles.append(
                plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor=pal["bar_edge"], hatch="//" if key == "osltt_unsplit" else None, label=display_lbl)
            )
    if legend_handles:
        ax.legend(
            handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 1.02),
            ncol=min(len(legend_handles), 4), frameon=True, facecolor=pal["bg"],
            edgecolor=pal["grid"], labelcolor=pal["text"], fontsize=8.2,
        )

    _finalize_figure(fig, ax, cfg, auto_pills, pal)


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


def _extract_fg_multiplier(tc: dict[str, Any]) -> float | None:
    """Return effective numeric FG multiplier (1.0 for Baseline, product across stacked FIXED/WARP_EXTRA_FRAMES stages)."""
    fg_stages = fg_stages_for_case(tc)
    if not fg_stages and not tc.get("fg_technology"):
        return 1.0
    if fg_stages:
        product = 1.0
        found = False
        for st in fg_stages:
            mode = str(st.get("mode") or "").upper()
            mult = st.get("multiplier")
            if mode in ("FIXED", "WARP_EXTRA_FRAMES") and mult:
                try:
                    m_val = float(mult)
                    if m_val > 0:
                        product *= m_val
                        found = True
                except (TypeError, ValueError):
                    pass
        if found:
            return product
    eff = tc.get("effective_fg_multiplier")
    if eff is not None:
        try:
            ef = float(eff)
            if ef > 1.0:
                return ef
        except (TypeError, ValueError):
            pass
    mode = str(tc.get("fg_mode") or "").upper()
    mult = tc.get("fg_multiplier")
    if mode in ("FIXED", "WARP_EXTRA_FRAMES") and mult:
        try:
            m_val = float(mult)
            if m_val > 0:
                return m_val
        except (TypeError, ValueError):
            pass
    return None


def _build_scaling_series_specs(
    fg_cases: list[dict[str, Any]],
    common_set: set[str],
    group_by: str,
) -> list[tuple[str, str, list[dict[str, Any]]]]:
    """Group FG cases into ordered (series_key, display_label, cases) tuples for scaling curves."""
    # Detect whether model_version uniquely identifies app_version per tech (avoids redundant labels like 'LSFG 3.1 · LS 3.2.2')
    model_to_apps: dict[tuple[str, str], set[str]] = {}
    for tc in fg_cases:
        tech = str(tc.get("fg_technology") or "")
        m_ver = str(tc.get("fg_model_version") or "").strip()
        a_ver = str(tc.get("fg_app_version") or "").strip()
        if m_ver:
            model_to_apps.setdefault((tech, m_ver), set()).add(a_ver)

    def _series_key_label(tc: dict[str, Any]) -> tuple[str, str]:
        tech = str(tc.get("fg_technology") or "FG")
        app_lbl, model_lbl = fg_version_parts(tech, tc.get("fg_app_version"), tc.get("fg_model_version"), sep=" ")
        ex = parse_extra(tc.get("fg_extra_params"))

        if group_by == "model_version":
            lbl = model_lbl or app_lbl or tech
            return lbl, lbl
        if group_by == "app_version":
            lbl = app_lbl or model_lbl or tech
            return lbl, lbl
        if group_by == "quality_preset":
            preset = str(tc.get("fg_quality_preset") or "Default")
            lbl = f"{tech} ({preset})"
            return lbl, lbl
        if group_by == "capture_api":
            api = str(ex.get("capture_api") or "Default").upper()
            lbl = f"{tech} ({api})"
            return lbl, lbl
        if group_by == "queue_target":
            qt = ex.get("queue_target")
            qt_str = f"QT={qt}" if qt not in (None, "") else "Default"
            lbl = f"{tech} ({qt_str})"
            return lbl, lbl

        # Auto grouping: prefer crisp Model Version (e.g. 'LSFG 3.1' vs 'LSFG 4.0'), adding other varying props
        parts: list[str] = []
        m_raw = str(tc.get("fg_model_version") or "").strip()
        if model_lbl and "fg_model_version" not in common_set:
            parts.append(model_lbl)
            if app_lbl and len(model_to_apps.get((tech, m_raw), set())) > 1:
                parts.append(app_lbl)
        elif app_lbl and "fg_app_version" not in common_set:
            parts.append(app_lbl)
        else:
            parts.append(tech)

        if "fg_quality_preset" not in common_set and tc.get("fg_quality_preset"):
            parts.append(str(tc["fg_quality_preset"]))
        if "fg_capture_api" not in common_set and ex.get("capture_api"):
            parts.append(str(ex["capture_api"]).upper())
        if "fg_queue_target" not in common_set and ex.get("queue_target") not in (None, ""):
            parts.append(f"QT={ex['queue_target']}")
        if "fg_flow_scale" not in common_set and ex.get("flow_scale") not in (None, ""):
            parts.append(f"FS={ex['flow_scale']}%")
        if "lat_tech" not in common_set and tc.get("tested_latency_reduction_tech"):
            parts.append(str(tc["tested_latency_reduction_tech"]))
        if "cap" not in common_set and tc.get("tested_framerate_cap") and int(tc["tested_framerate_cap"]) > 0:
            parts.append(format_cap(tc["tested_framerate_cap"], tc.get("tested_framerate_cap_provider"), parens=False))
        if "tested_app" not in common_set and tc.get("tested_app"):
            parts.append(str(tc["tested_app"]))

        lbl = " · ".join(parts)
        return lbl, lbl

    grouped: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    for tc in fg_cases:
        key, lbl = _series_key_label(tc)
        if key not in grouped:
            grouped[key] = (lbl, [])
        grouped[key][1].append(tc)

    return [(k, v[0], v[1]) for k, v in sorted(grouped.items(), key=lambda kv: kv[0])]


def _assign_scaling_colors(
    series_list: list[tuple[str, str, list[dict[str, Any]]]],
    cfg_or_dark: ChartConfig | bool,
) -> list[str]:
    if isinstance(cfg_or_dark, bool):
        return resolve_scaling_series_colors(
            series_list,
            color_style="palette",
            dark_mode=cfg_or_dark,
        )
    return resolve_scaling_series_colors(
        series_list,
        color_style=cfg_or_dark.scaling_color_style,
        dark_mode=cfg_or_dark.dark_mode,
        shift_enabled=cfg_or_dark.vendor_color_shift,
        shift_mode=cfg_or_dark.vendor_shift_mode,
        shift_magnitude=cfg_or_dark.vendor_shift_magnitude,
        shift_direction=cfg_or_dark.vendor_shift_direction,
        custom_series_colors=cfg_or_dark.custom_series_colors,
    )


def list_scaling_series(
    cases: list[dict[str, Any]],
    common_set: set[str],
    cfg: ChartConfig,
) -> list[tuple[str, str, str]]:
    """Return ordered `(series_key, display_label, resolved_hex)` tuples for Scaling / Scaling CI Bands."""
    fg_cases = [
        tc
        for tc in cases
        if tc.get("fg_technology")
        and extract_metric(tc, cfg.metric, cfg.latency_stage) is not None
        and _extract_fg_multiplier(tc) is not None
    ]
    if not fg_cases:
        return []
    series_specs = _build_scaling_series_specs(fg_cases, common_set, cfg.scaling_group_by)
    series_colors = _assign_scaling_colors(series_specs, cfg)
    return [(key, lbl, clr) for (key, lbl, _grp), clr in zip(series_specs, series_colors)]


def _resolve_y_limits(auto_lo: float, auto_hi: float, cfg: ChartConfig) -> tuple[float, float]:
    y_lo = float(cfg.y_min) if cfg.y_min is not None else float(auto_lo)
    y_hi = float(cfg.y_max) if cfg.y_max is not None else float(auto_hi)
    if y_hi <= y_lo:
        y_hi = y_lo + 1.0
    return y_lo, y_hi


def _pareto_latency_ci95(
    tc: dict[str, Any],
    metrics: dict[str, float | None],
    metric_key: str,
    latency_stage: str,
) -> tuple[float, float, float] | None:
    """Resolve `(err_low, err_high, half_width_ms)` for a Pareto latency axis."""
    if metric_key == "latency_p95_ms":
        return None
    if metric_key == "latency_geomean_ms":
        lo = metrics.get("latency_ci95_low_ms")
        hi = metrics.get("latency_ci95_high_ms")
        if lo is not None and hi is not None:
            return (max(0.0, float(lo)), max(0.0, float(hi)), 0.5 * (max(0.0, float(lo)) + max(0.0, float(hi))))
        return active_latency_ci95(tc, "geomean", latency_stage)
    return active_latency_ci95(tc, "median", latency_stage)


def pareto_uses_latency(cfg: ChartConfig) -> bool:
    """Return True if the active Pareto configuration uses any latency dimension, LAFT, or weighted score."""
    return (
        PARETO_AXIS_METRICS.get(cfg.pareto_x_metric, {}).get("is_latency", False)
        or PARETO_AXIS_METRICS.get(cfg.pareto_y_metric, {}).get("is_latency", False)
        or "weighted_score" in (cfg.pareto_x_metric, cfg.pareto_y_metric)
        or cfg.pareto_third_dim in ("weighted_score", "pareto_3d")
        or (bool(cfg.pareto_show_laft_contours) and is_laft_contour_pair(cfg.pareto_x_metric, cfg.pareto_y_metric))
    )


def compute_auto_y_limits(
    cases: list[dict[str, Any]],
    common_set: set[str],
    cfg: ChartConfig,
) -> tuple[float, float] | None:
    """Compute the default Matplotlib (y_min, y_max) bounds for Y-axis value charts."""
    if not cases or cfg.chart_type not in ("vbars", "range", "scaling", "scaling_bands", "pareto"):
        return None

    if cfg.chart_type == "pareto":
        y_key = cfg.pareto_y_metric if cfg.pareto_y_metric in PARETO_AXIS_METRICS else "latency_geomean_ms"
        x_key = cfg.pareto_x_metric if cfg.pareto_x_metric in PARETO_AXIS_METRICS else "effective_fps"
        laft_preset = normalize_laft_preset(cfg.pareto_laft_preset)
        uses_strict_laft = (
            x_key in ("laft_ms", "effective_latency_ms")
            or y_key in ("laft_ms", "effective_latency_ms")
        )
        eff_stage, _src_lbl, _excl_cnt = (
            resolve_pareto_laft_latency_stage(cases, cfg.latency_stage)
            if uses_strict_laft
            else (cfg.latency_stage, "", 0)
        )
        need_ws = "weighted_score" in (x_key, y_key)
        ws_map = (
            compute_weighted_scores(
                cases,
                latency_stage=eff_stage,
                w_latency=float(cfg.pareto_w_latency),
                w_fps=float(cfg.pareto_w_fps),
                w_power=float(cfg.pareto_w_power),
            )
            if need_ws
            else {}
        )
        ys: list[float] = []
        y_exts: list[tuple[float, float]] = []
        p_err_type = cfg.pareto_error_bar_type if cfg.pareto_error_bar_type in ("ci95", "sd", "both") else "ci95"
        for tc in cases:
            m = extract_case_pareto_metrics(
                tc, latency_stage=eff_stage, laft_preset=laft_preset
            )
            xv = ws_map.get(tc["id"]) if x_key == "weighted_score" else m.get(x_key)
            yv = ws_map.get(tc["id"]) if y_key == "weighted_score" else m.get(y_key)
            if xv is None or yv is None:
                continue
            ys.append(float(yv))
            if cfg.pareto_error_bars != "off" and y_key in ("latency_geomean_ms", "latency_median_ms", "latency_p95_ms"):
                sd = float(m.get("latency_stddev_ms") or 0.0)
                ci = _pareto_latency_ci95(tc, m, y_key, eff_stage)
                y_exts.append(_bar_whisker_extents(sd, ci, p_err_type))
            else:
                y_exts.append((0.0, 0.0))
        if not ys:
            return None
        if y_key == "weighted_score":
            return 0.0, 106.0
        y_min_raw = min(y - ext[0] for y, ext in zip(ys, y_exts))
        y_max_raw = max(y + ext[1] for y, ext in zip(ys, y_exts))
        span = max(1.0, y_max_raw - y_min_raw)
        lo = max(0.0, y_min_raw - span * 0.18)
        hi = y_max_raw + span * 0.22
        return round(lo, 1), round(hi, 1)

    spec = METRIC_SPECS[cfg.metric]
    if cfg.chart_type == "vbars":
        plot_cases, vals, sds = _prepare_bar_series(cases, cfg.metric, cfg.latency_stage)
        if not plot_cases:
            return None
        is_lat = bool(spec["is_latency"])
        hi_vals = []
        for tc, v, s in zip(plot_cases, vals, sds):
            if is_lat:
                ci = active_latency_ci95(tc, cfg.metric, cfg.latency_stage)
                _, pos_ext = _bar_whisker_extents(s, ci, cfg.bar_error_bars)
            else:
                pos_ext = 0.0
            hi_vals.append(v + pos_ext)
        hi = max(hi_vals, default=10.0) * 1.18
        if spec.get("pct_scale"):
            hi = max(110.0, hi)
        return 0.0, round(hi, 1)

    if cfg.chart_type == "range":
        is_lat = bool(spec.get("is_latency"))
        lat_metric = cfg.metric if cfg.metric in ("geomean", "mean", "median") else "geomean"
        plot_pairs = [(tc, st) for tc in cases if (st := active_metric_stats(tc, cfg.metric, cfg.latency_stage))]
        if not plot_pairs:
            return None
        stats_list = [st for _, st in plot_pairs]
        if is_lat:
            avgs = [float(st.get(lat_metric) or st.get("geomean") or 0.0) for st in stats_list]
        else:
            avgs = [float(st.get("mean") if st.get("mean") is not None else 0.0) for st in stats_list]
        sds = [float(st.get("stddev") or 0.0) for st in stats_list]
        maxs = [float(st["max"]) if st.get("max") is not None else a + s for st, a, s in zip(stats_list, avgs, sds)]
        plus_sd = [a + s for a, s in zip(avgs, sds)]
        ci_his = []
        if is_lat and cfg.range_show_ci:
            for (tc, _), a in zip(plot_pairs, avgs):
                ci = active_latency_ci95(tc, lat_metric, cfg.latency_stage)
                if ci is not None:
                    ci_his.append(a + ci[1])
        hi = max(maxs + plus_sd + ci_his, default=10.0) * 1.15
        return 0.0, round(hi, 1)

    # scaling & scaling_bands
    include_ci = cfg.chart_type == "scaling_bands"
    prep = _prepare_scaling_data(cases, common_set, cfg, include_ci=include_ci)
    if prep is None:
        return None
    all_y = prep["all_y"]
    if not all_y:
        return None
    y_min_raw, y_max_raw = min(all_y), max(all_y)
    y_span = max(1.0, y_max_raw - y_min_raw)
    pad_lo = 0.26 if include_ci else 0.24
    pad_hi = 0.24 if include_ci else 0.22
    lo = max(0.0, y_min_raw - y_span * pad_lo)
    hi = y_max_raw + y_span * pad_hi
    if spec.get("pct_scale") and hi > 100.0 and y_max_raw <= 100.0:
        hi = min(105.0, max(100.0, y_max_raw + y_span * 0.12))
    return round(lo, 1), round(hi, 1)


def _aggregate_scaling_point(
    items: list[tuple[float, tuple[float, float, float] | None]],
    *,
    include_ci: bool,
) -> tuple[float, float, float, bool]:
    """Combine one or more `(y_val, ci95)` observations at a single `(series, multiplier)` knot."""
    y_vals = [yv for yv, _ in items]
    y_mid = float(np.mean(y_vals))
    if not include_ci:
        return y_mid, 0.0, 0.0, False

    cis = [ci for _, ci in items if ci is not None]
    if cis:
        err_lo = float(np.mean([c[0] for c in cis]))
        err_hi = float(np.mean([c[1] for c in cis]))
        has_ci = True
    elif len(y_vals) >= 2:
        m = compute_series_ci95(y_vals)
        if m is not None and math.isfinite(m) and m >= 0.0:
            err_lo = err_hi = float(m)
            has_ci = True
        else:
            err_lo = err_hi = 0.0
            has_ci = False
    else:
        err_lo = err_hi = 0.0
        has_ci = False

    err_lo = min(max(0.0, err_lo), max(0.0, y_mid))
    err_hi = max(0.0, err_hi)
    return y_mid, err_lo, err_hi, has_ci


def _prepare_scaling_data(
    cases: list[dict[str, Any]],
    common_set: set[str],
    cfg: ChartConfig,
    *,
    include_ci: bool = False,
) -> dict[str, Any] | None:
    """Build grouped multiplier series, baseline references, and smooth/linear curves for scaling charts."""
    valid_pairs: list[tuple[dict[str, Any], float, float]] = []
    for tc in cases:
        y_val = extract_metric(tc, cfg.metric, cfg.latency_stage)
        x_mult = _extract_fg_multiplier(tc)
        if y_val is not None and x_mult is not None:
            valid_pairs.append((tc, x_mult, float(y_val)))

    fg_pairs = [(tc, xm, yv) for tc, xm, yv in valid_pairs if tc.get("fg_technology")]
    base_pairs = [(tc, xm, yv) for tc, xm, yv in valid_pairs if not tc.get("fg_technology")]
    if not fg_pairs:
        return None

    fg_cases = [tc for tc, _, _ in fg_pairs]
    val_by_id = {tc["id"]: (xm, yv) for tc, xm, yv in valid_pairs}
    ci_by_id = (
        {tc["id"]: active_metric_ci95(tc, cfg.metric, cfg.latency_stage) for tc, _, _ in valid_pairs}
        if include_ci
        else {}
    )
    series_specs = _build_scaling_series_specs(fg_cases, common_set, cfg.scaling_group_by)
    series_colors = _assign_scaling_colors(series_specs, cfg)

    def _find_matching_baseline(sample_tc: dict[str, Any]) -> list[tuple[float, tuple[float, float, float] | None]]:
        if not base_pairs:
            return []
        matches = [
            (yv, ci_by_id.get(btc["id"]))
            for btc, _, yv in base_pairs
            if btc.get("tested_app") == sample_tc.get("tested_app")
            and btc.get("tested_framerate_cap") == sample_tc.get("tested_framerate_cap")
            and btc.get("display_model") == sample_tc.get("display_model")
        ]
        if matches:
            return matches
        if len(base_pairs) == 1:
            btc, _, yv = base_pairs[0]
            return [(yv, ci_by_id.get(btc["id"]))]
        return [
            (yv, ci_by_id.get(btc["id"]))
            for btc, _, yv in base_pairs
            if btc.get("tested_app") == sample_tc.get("tested_app")
        ]

    plotted_series: list[dict[str, Any]] = []
    all_x: set[float] = set()
    all_y: list[float] = []
    missing_ci_count = 0

    for (_key, lbl, grp_cases), clr in zip(series_specs, series_colors):
        by_x: dict[float, list[tuple[float, tuple[float, float, float] | None]]] = {}
        for tc in grp_cases:
            xm, yv = val_by_id[tc["id"]]
            by_x.setdefault(xm, []).append((yv, ci_by_id.get(tc["id"])))
        if cfg.scaling_baseline_mode == "anchor" and grp_cases:
            b_items = _find_matching_baseline(grp_cases[0])
            if b_items and 1.0 not in by_x:
                by_x[1.0] = list(b_items)

        xs_list = sorted(by_x.keys())
        if not xs_list:
            continue
        xs = np.array(xs_list, dtype=float)
        ys_list: list[float] = []
        err_lo_list: list[float] = []
        err_hi_list: list[float] = []
        has_ci_list: list[bool] = []
        for x in xs_list:
            ym, elo, ehi, hci = _aggregate_scaling_point(by_x[x], include_ci=include_ci)
            ys_list.append(ym)
            err_lo_list.append(elo)
            err_hi_list.append(ehi)
            has_ci_list.append(hci)
            if include_ci and not hci:
                missing_ci_count += 1

        ys = np.array(ys_list, dtype=float)
        err_los = np.array(err_lo_list, dtype=float)
        err_his = np.array(err_hi_list, dtype=float)
        y_los = np.maximum(0.0, ys - err_los)
        y_his = ys + err_his

        all_x.update(xs.tolist())
        if include_ci:
            all_y.extend(y_los.tolist())
            all_y.extend(y_his.tolist())
        else:
            all_y.extend(ys.tolist())

        plotted_series.append(
            {
                "label": lbl,
                "color": clr,
                "xs": xs,
                "ys": ys,
                "err_los": err_los,
                "err_his": err_his,
                "y_los": y_los,
                "y_his": y_his,
                "has_ci": has_ci_list,
            }
        )

    if not plotted_series:
        return None

    ref_baselines: list[tuple[str, float, float, float, bool]] = []
    if cfg.scaling_baseline_mode == "reference" and base_pairs:
        if "tested_app" in common_set or len(base_pairs) == 1:
            items = [(yv, ci_by_id.get(btc["id"])) for btc, _, yv in base_pairs]
            bm, belo, behi, bhci = _aggregate_scaling_point(items, include_ci=include_ci)
            ref_baselines.append(("Baseline (1×)", bm, belo, behi, bhci))
        else:
            by_app: dict[str, list[tuple[float, tuple[float, float, float] | None]]] = {}
            for btc, _, yv in base_pairs:
                by_app.setdefault(str(btc.get("tested_app") or "Baseline"), []).append((yv, ci_by_id.get(btc["id"])))
            for app_name, items in sorted(by_app.items()):
                bm, belo, behi, bhci = _aggregate_scaling_point(items, include_ci=include_ci)
                ref_baselines.append((f"Baseline · {app_name}", bm, belo, behi, bhci))
        for _, b_val, belo, behi, _ in ref_baselines:
            if include_ci:
                all_y.extend([max(0.0, b_val - belo), b_val + behi])
            else:
                all_y.append(b_val)

    curve_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for s in plotted_series:
        xs, ys = s["xs"], s["ys"]
        err_los, err_his = s["err_los"], s["err_his"]
        if cfg.scaling_curve_style == "smooth" and xs.size >= 3:
            x_dense = np.linspace(float(xs[0]), float(xs[-1]), 220)
            y_mid_dense = PchipInterpolator(xs, ys)(x_dense)
            if include_ci:
                elo_dense = np.maximum(0.0, PchipInterpolator(xs, err_los)(x_dense))
                ehi_dense = np.maximum(0.0, PchipInterpolator(xs, err_his)(x_dense))
                y_lo_dense = np.maximum(0.0, y_mid_dense - elo_dense)
                y_hi_dense = y_mid_dense + ehi_dense
                all_y.extend([float(np.min(y_lo_dense)), float(np.max(y_hi_dense))])
            else:
                y_lo_dense = y_mid_dense
                y_hi_dense = y_mid_dense
                all_y.extend([float(np.min(y_mid_dense)), float(np.max(y_mid_dense))])
            curve_arrays.append((x_dense, y_mid_dense, y_lo_dense, y_hi_dense))
        else:
            curve_arrays.append((xs, ys, s["y_los"], s["y_his"]))

    return {
        "plotted_series": plotted_series,
        "curve_arrays": curve_arrays,
        "ref_baselines": ref_baselines,
        "sorted_x": sorted(all_x),
        "all_y": all_y,
        "missing_ci_count": missing_ci_count,
    }


def _style_and_finalize_scaling_axes(
    fig: Figure,
    ax: Axes,
    cfg: ChartConfig,
    auto_pills: list[PillItem],
    pal: dict[str, str],
    spec: dict[str, Any],
    sorted_x: list[float],
    plotted_series: list[dict[str, Any]],
    y_lo: float,
    y_hi: float,
    left_pad: float,
    *,
    end_label_dx_frac: float = 0.032,
    footer_note: str | None = None,
    footer_style: dict[str, str] | None = None,
) -> tuple[float, float]:
    """Place end-of-line series labels, style multiplier axes, finalize layout, and return final xlim."""
    final_y_span = max(1e-6, y_hi - y_lo)
    x_min_val, x_max_val = sorted_x[0], sorted_x[-1]
    x_span = max(1.0, x_max_val - x_min_val)

    end_labels = sorted(
        [
            {
                "x": float(s["xs"][-1]),
                "y": float(s["ys"][-1]),
                "label": s["label"],
                "color": s["color"],
            }
            for s in plotted_series
        ],
        key=lambda item: item["y"],
    )
    min_gap = final_y_span * 0.065
    placed_ys = [item["y"] for item in end_labels]
    for i in range(1, len(placed_ys)):
        if placed_ys[i] - placed_ys[i - 1] < min_gap:
            placed_ys[i] = placed_ys[i - 1] + min_gap
    if placed_ys and placed_ys[-1] > y_hi - final_y_span * 0.04:
        overflow = placed_ys[-1] - (y_hi - final_y_span * 0.04)
        placed_ys = [py - overflow for py in placed_ys]

    lbl_dx = x_span * end_label_dx_frac
    end_label_artists: list[tuple[Any, float]] = []
    for item, py in zip(end_labels, placed_ys):
        t_art = ax.text(
            item["x"] + lbl_dx,
            py,
            item["label"],
            color=item["color"],
            fontsize=9.5,
            fontweight="bold",
            va="center",
            ha="left",
            zorder=7,
        )
        end_label_artists.append((t_art, float(item["x"]) + lbl_dx))

    tick_labels = [
        "1× (Base)" if abs(x - 1.0) < 1e-6 else f"{x:g}×"
        for x in sorted_x
    ]
    ax.set_xticks(sorted_x)
    ax.set_xticklabels(tick_labels, fontsize=9.5, fontweight="bold")
    ax.tick_params(axis="x", length=4, color=pal["spine"], labelcolor=pal["text"], pad=6)
    ax.tick_params(axis="y", colors=pal["text_muted"], labelsize=9)
    ax.yaxis.grid(True, color=pal["grid"], linestyle="-", linewidth=0.7, zorder=0)
    ax.xaxis.grid(True, color=pal["grid"], linestyle=":", linewidth=0.6, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(pal["spine"])
    ax.spines["bottom"].set_color(pal["spine"])
    ax.set_xlabel("Frame Gen Multiplier", color=pal["text_muted"], fontsize=9.8, labelpad=8)
    ax.set_ylabel(spec["v_axis"], color=pal["text_muted"], fontsize=9.8, labelpad=8)

    if end_label_artists:
        if not hasattr(fig.canvas, "get_renderer"):
            FigureCanvasAgg(fig)
        renderer = fig.canvas.get_renderer()
        max_lbl_w_in = max(
            (art.get_window_extent(renderer=renderer).width / fig.dpi for art, _ in end_label_artists),
            default=0.0,
        )
        fig_w, fig_h = fig.get_size_inches()
        target_w = min(16.5, max(fig_w, 1.35 + 8.6 + max_lbl_w_in + 0.35))
        if target_w > fig_w + 0.05:
            fig.set_size_inches(target_w, fig_h, forward=False)

    _finalize_figure(fig, ax, cfg, auto_pills, pal, footer_note=footer_note, footer_style=footer_style)

    x_lo_cur = x_min_val - left_pad
    needed_x_hi = x_max_val + x_span * 0.14
    if end_label_artists:
        renderer = fig.canvas.get_renderer()
        ax_bb = ax.get_window_extent(renderer=renderer)
        ax_w_px = max(1.0, float(ax_bb.width))
        pad_px = 18.0
        for art, start_x in end_label_artists:
            lbl_w_px = float(art.get_window_extent(renderer=renderer).width) + pad_px
            frac_lbl = min(0.62, lbl_w_px / ax_w_px)
            req_hi = x_lo_cur + (start_x - x_lo_cur) / max(0.38, 1.0 - frac_lbl)
            if req_hi > needed_x_hi:
                needed_x_hi = req_hi
        ax.set_xlim(x_lo_cur, needed_x_hi)
    return x_lo_cur, needed_x_hi


def _draw_scaling_curves(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    """Plot a selectable Y-axis metric across Frame Gen multipliers as smooth/linear comparison curves."""
    pal = _palette_for_cfg(cfg)
    spec = METRIC_SPECS[cfg.metric]
    prep = _prepare_scaling_data(cases, common_set, cfg, include_ci=False)
    if prep is None:
        _draw_empty_message(
            fig,
            cfg.title,
            f"No selected Frame Gen cases have both a fixed multiplier and {spec['label']} data.",
            pal,
        )
        return

    plotted_series = prep["plotted_series"]
    curve_arrays = prep["curve_arrays"]
    ref_baselines = prep["ref_baselines"]
    sorted_x = prep["sorted_x"]
    all_y = prep["all_y"]

    ax = _setup_canvas(fig, pal)

    y_min_raw, y_max_raw = min(all_y), max(all_y)
    y_span = max(1.0, y_max_raw - y_min_raw)
    auto_y_lo = max(0.0, y_min_raw - y_span * 0.24)
    auto_y_hi = y_max_raw + y_span * 0.22
    if spec.get("pct_scale") and auto_y_hi > 100.0 and y_max_raw <= 100.0:
        auto_y_hi = min(105.0, max(100.0, y_max_raw + y_span * 0.12))
    y_lo, y_hi = _resolve_y_limits(auto_y_lo, auto_y_hi, cfg)
    ax.set_ylim(y_lo, y_hi)
    final_y_span = max(1e-6, y_hi - y_lo)

    x_min_val, x_max_val = sorted_x[0], sorted_x[-1]
    x_span = max(1.0, x_max_val - x_min_val)
    max_lbl_len = max((len(s["label"]) for s in plotted_series), default=8)
    left_pad = x_span * 0.08
    right_pad = x_span * min(0.60, max(0.18, 0.017 * max_lbl_len + 0.08))
    ax.set_xlim(x_min_val - left_pad, x_max_val + right_pad)

    for b_lbl, b_val, _belo, _behi, _bhci in ref_baselines:
        ax.axhline(
            b_val,
            color=pal["text_muted"],
            linestyle="--",
            linewidth=1.2,
            alpha=0.75,
            zorder=2,
        )
        ax.text(
            x_min_val - left_pad * 0.55,
            b_val + final_y_span * 0.015,
            f"{b_lbl}: {format_metric(b_val, cfg.metric)}",
            color=pal["text_muted"],
            fontsize=8.2,
            fontweight="bold",
            va="bottom",
            ha="left",
            zorder=3,
        )

    for s, (xc, yc, _ylo, _yhi) in zip(plotted_series, curve_arrays):
        ax.plot(
            xc,
            yc,
            color=s["color"],
            linewidth=2.6,
            solid_capstyle="round",
            zorder=4,
        )
        ax.scatter(
            s["xs"],
            s["ys"],
            color=s["color"],
            edgecolors=pal["ax_bg"],
            linewidths=1.4,
            s=46,
            zorder=5,
        )

    if cfg.scaling_show_values:
        points_by_x: dict[float, list[tuple[float, str]]] = {}
        for s in plotted_series:
            for xv, yv in zip(s["xs"], s["ys"]):
                points_by_x.setdefault(float(xv), []).append((float(yv), s["color"]))
        for xv, pts in points_by_x.items():
            pts_sorted = sorted(pts, key=lambda p: p[0])
            n_pts = len(pts_sorted)
            for idx, (yv, clr) in enumerate(pts_sorted):
                if n_pts == 1 or idx == n_pts - 1:
                    dy_pt, va = 8, "bottom"
                elif idx == 0:
                    dy_pt, va = -10, "top"
                else:
                    dy_pt, va = (8, "bottom") if (idx % 2 == 1) else (-10, "top")
                ax.annotate(
                    format_metric(yv, cfg.metric),
                    (xv, yv),
                    xytext=(0, dy_pt),
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    color=clr,
                    fontsize=8.2,
                    fontweight="bold",
                    zorder=6,
                )

    _style_and_finalize_scaling_axes(
        fig,
        ax,
        cfg,
        auto_pills,
        pal,
        spec,
        sorted_x,
        plotted_series,
        y_lo,
        y_hi,
        left_pad,
    )


_SCALING_BAND_MARKERS: tuple[str, ...] = ("o", "D", "s", "^", "v", "P", "X", "h")
_SCALING_BAND_MARKER_SIZES: dict[str, float] = {
    "o": 52.0,
    "D": 40.0,
    "s": 44.0,
    "^": 50.0,
    "v": 50.0,
    "P": 54.0,
    "X": 50.0,
    "h": 54.0,
}


class _ScalingBandLegendProxy:
    """Proxy artist for the composite Scaling CI Bands legend key swatch."""

    def __init__(
        self,
        *,
        color: str,
        bg_color: str,
        bridged: bool = False,
        fill_alpha: float = 0.05,
    ) -> None:
        self.color = color
        self.bg_color = bg_color
        self.bridged = bridged
        self.fill_alpha = max(0.0, min(1.0, float(fill_alpha)))


class _ScalingBandLegendHandler(HandlerBase):
    """Draw a miniature [translucent band + whisker + center line + marker] or bridged-gap legend swatch."""

    def create_artists(
        self,
        legend: Any,
        orig_handle: Any,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
        trans: Any,
    ) -> list[Any]:
        x0 = -float(xdescent)
        w = float(width)
        h = float(height)
        xc = x0 + 0.5 * w
        yc = 0.5 * (h - float(ydescent))
        clr = orig_handle.color
        bg = orig_handle.bg_color

        if orig_handle.bridged:
            band_h = 0.64 * h
            band_y = yc - 0.5 * band_h
            b_fill = orig_handle.fill_alpha * 0.68
            b_edge = (min(0.40, 0.10 + orig_handle.fill_alpha * 0.95) if orig_handle.fill_alpha > 0.0 else 0.0)
            rect = Rectangle(
                (x0, band_y),
                w,
                band_h,
                facecolor=to_rgba(clr, b_fill),
                edgecolor="none",
                transform=trans,
            )
            top_ln = Line2D([x0, x0 + w], [band_y + band_h, band_y + band_h], color=clr, lw=0.75, ls="--", alpha=b_edge, transform=trans)
            bot_ln = Line2D([x0, x0 + w], [band_y, band_y], color=clr, lw=0.75, ls="--", alpha=b_edge, transform=trans)
            mid_ln = Line2D([x0, x0 + w], [yc, yc], color=clr, lw=1.9, ls=(0, (4.2, 2.8)), alpha=0.88, transform=trans)
            return [rect, top_ln, bot_ln, mid_ln]

        band_h = 0.78 * h
        band_y = yc - 0.5 * band_h
        cap_half = min(3.2, 0.11 * w)
        m_edge = (min(0.45, 0.12 + orig_handle.fill_alpha * 1.1) if orig_handle.fill_alpha > 0.0 else 0.0)
        rect = Rectangle(
            (x0, band_y),
            w,
            band_h,
            facecolor=to_rgba(clr, orig_handle.fill_alpha),
            edgecolor="none",
            transform=trans,
        )
        top_ln = Line2D([x0, x0 + w], [band_y + band_h, band_y + band_h], color=clr, lw=0.8, alpha=m_edge, transform=trans)
        bot_ln = Line2D([x0, x0 + w], [band_y, band_y], color=clr, lw=0.8, alpha=m_edge, transform=trans)
        stem = Line2D([xc, xc], [band_y, band_y + band_h], color=clr, lw=1.15, alpha=0.78, transform=trans)
        cap_t = Line2D([xc - cap_half, xc + cap_half], [band_y + band_h, band_y + band_h], color=clr, lw=1.15, alpha=0.78, transform=trans)
        cap_b = Line2D([xc - cap_half, xc + cap_half], [band_y, band_y], color=clr, lw=1.15, alpha=0.78, transform=trans)
        mid_ln = Line2D([x0, x0 + w], [yc, yc], color=clr, lw=2.2, alpha=0.95, solid_capstyle="round", transform=trans)
        dot = Line2D(
            [xc],
            [yc],
            marker="o",
            markersize=4.8,
            markerfacecolor=clr,
            markeredgecolor=bg,
            markeredgewidth=1.3,
            linestyle="none",
            transform=trans,
        )
        return [rect, top_ln, bot_ln, stem, cap_t, cap_b, mid_ln, dot]


def _split_scaling_curve_spans(
    xs: np.ndarray,
    ys: np.ndarray,
    y_los: np.ndarray,
    y_his: np.ndarray,
    xc: np.ndarray,
    y_mid_c: np.ndarray,
    y_lo_c: np.ndarray,
    y_hi_c: np.ndarray,
    sorted_x: list[float],
) -> list[tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Split a series curve into merged `(is_bridged, sx, smid, slo, shi)` spans across unmeasured X ticks."""
    n = int(xs.size)
    if n < 2:
        return []
    is_linear = int(xc.size) == n
    raw_spans: list[tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(n - 1):
        xa, xb = float(xs[i]), float(xs[i + 1])
        bridged = any((xa + 1e-9) < xm < (xb - 1e-9) for xm in sorted_x)
        if is_linear:
            sx = np.array([xa, xb], dtype=float)
            sm = np.array([float(ys[i]), float(ys[i + 1])], dtype=float)
            sl = np.array([float(y_los[i]), float(y_los[i + 1])], dtype=float)
            sh = np.array([float(y_his[i]), float(y_his[i + 1])], dtype=float)
        else:
            mask = (xc > xa + 1e-9) & (xc < xb - 1e-9)
            sx = np.concatenate(([xa], xc[mask], [xb]))
            sm = np.concatenate(([float(ys[i])], y_mid_c[mask], [float(ys[i + 1])]))
            sl = np.concatenate(([float(y_los[i])], y_lo_c[mask], [float(y_los[i + 1])]))
            sh = np.concatenate(([float(y_his[i])], y_hi_c[mask], [float(y_his[i + 1])]))
        raw_spans.append((bridged, sx, sm, sl, sh))

    merged: list[tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for span in raw_spans:
        if merged and merged[-1][0] == span[0]:
            prev_b, px, pm, pl, ph = merged[-1]
            merged[-1] = (
                prev_b,
                np.concatenate((px, span[1][1:])),
                np.concatenate((pm, span[2][1:])),
                np.concatenate((pl, span[3][1:])),
                np.concatenate((ph, span[4][1:])),
            )
        else:
            merged.append(span)
    return merged


def _draw_scaling_bands(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    """Plot a selectable Y-axis metric across Frame Gen multipliers with primary center curves,
    soft 95% CI ribbons, fixed haloed markers, and crisp vertical CI whiskers."""
    pal = _palette_for_cfg(cfg)
    spec = METRIC_SPECS[cfg.metric]
    prep = _prepare_scaling_data(cases, common_set, cfg, include_ci=True)
    if prep is None:
        _draw_empty_message(
            fig,
            cfg.title,
            f"No selected Frame Gen cases have both a fixed multiplier and {spec['label']} data.",
            pal,
        )
        return

    plotted_series = prep["plotted_series"]
    curve_arrays = prep["curve_arrays"]
    ref_baselines = prep["ref_baselines"]
    sorted_x = prep["sorted_x"]
    all_y = prep["all_y"]
    missing_ci_count = int(prep["missing_ci_count"])

    ax = _setup_canvas(fig, pal)

    y_min_raw, y_max_raw = min(all_y), max(all_y)
    y_span = max(1.0, y_max_raw - y_min_raw)
    auto_y_lo = max(0.0, y_min_raw - y_span * 0.26)
    auto_y_hi = y_max_raw + y_span * 0.24
    if spec.get("pct_scale") and auto_y_hi > 100.0 and y_max_raw <= 100.0:
        auto_y_hi = min(105.0, max(100.0, y_max_raw + y_span * 0.12))
    y_lo, y_hi = _resolve_y_limits(auto_y_lo, auto_y_hi, cfg)
    final_y_span = max(1e-6, y_hi - y_lo)

    x_min_val, x_max_val = sorted_x[0], sorted_x[-1]
    x_span = max(1.0, x_max_val - x_min_val)
    max_lbl_len = max((len(s["label"]) for s in plotted_series), default=8)
    left_pad = x_span * 0.08
    right_pad = x_span * min(0.60, max(0.18, 0.017 * max_lbl_len + 0.08))

    # Choose clean legend corner (prefer upper right when clear, upper left if rising curves occupy upper right)
    x_mid_lo = x_min_val - left_pad
    x_mid_hi = x_max_val + right_pad
    x_tot = max(1e-6, x_mid_hi - x_mid_lo)

    def _corner_is_clear(x_start: float, x_end: float, y_thresh: float) -> bool:
        for s, (xc, _ym, _yl, yh) in zip(plotted_series, curve_arrays):
            if xc.size == 0:
                continue
            mask = (xc >= x_start) & (xc <= x_end)
            if np.any(mask) and float(np.max(yh[mask])) >= y_thresh:
                return False
            pt_mask = (s["xs"] >= x_start) & (s["xs"] <= x_end)
            if np.any(pt_mask) and float(np.max(s["y_his"][pt_mask])) >= y_thresh:
                return False
        return True

    y_legend_thresh = y_hi - final_y_span * 0.27
    ur_clear = _corner_is_clear(x_mid_lo + 0.52 * x_tot, x_mid_hi, y_legend_thresh)
    ul_clear = _corner_is_clear(x_mid_lo, x_mid_lo + 0.44 * x_tot, y_legend_thresh)
    if ur_clear:
        legend_loc = "upper right"
    elif ul_clear:
        legend_loc = "upper left"
    else:
        legend_loc = "upper right"
        if cfg.y_max is None:
            y_hi = round(y_hi + final_y_span * 0.14, 1)
            final_y_span = max(1e-6, y_hi - y_lo)

    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(x_mid_lo, x_mid_hi)

    base_band_alpha = max(0.0, min(1.0, float(cfg.scaling_bands_opacity)))

    # Draw baseline reference line(s) + subtle horizontal 95% CI band
    for _b_lbl, b_val, belo, behi, bhci in ref_baselines:
        b_lo = max(0.0, b_val - belo) if bhci else b_val
        b_hi = (b_val + behi) if bhci else b_val
        if bhci and (belo > 0.0 or behi > 0.0) and base_band_alpha > 0.0:
            ax.axhspan(
                b_lo,
                b_hi,
                color=pal["text_muted"],
                alpha=min(0.25, 0.03 + base_band_alpha * 0.45),
                zorder=1.5,
            )
        ax.axhline(
            b_val,
            color=pal["text_muted"],
            linestyle="--",
            linewidth=1.15,
            alpha=0.72,
            zorder=2,
        )

    # Draw softened CI ribbons (split cleanly on bridged unmeasured ticks), primary center lines, whiskers & fixed markers
    measured_fill_alpha = base_band_alpha
    bridged_fill_alpha = base_band_alpha * 0.68
    measured_border_alpha = min(0.45, 0.12 + base_band_alpha * 1.1)
    bridged_border_alpha = min(0.40, 0.10 + base_band_alpha * 0.95)
    any_bridged_gap = False

    for s_idx, (s, (xc, y_mid_c, y_lo_c, y_hi_c)) in enumerate(zip(plotted_series, curve_arrays)):
        clr = s["color"]
        spans = _split_scaling_curve_spans(
            s["xs"],
            s["ys"],
            s["y_los"],
            s["y_his"],
            xc,
            y_mid_c,
            y_lo_c,
            y_hi_c,
            sorted_x,
        )
        for is_bridged, sx, sm, sl, sh in spans:
            if is_bridged:
                any_bridged_gap = True
            if base_band_alpha > 0.0:
                ax.fill_between(
                    sx,
                    sl,
                    sh,
                    facecolor=clr,
                    edgecolor="none",
                    alpha=bridged_fill_alpha if is_bridged else measured_fill_alpha,
                    zorder=2.8,
                )
                border_ls = "--" if is_bridged else "-"
                border_lw = 0.85 if is_bridged else 0.95
                border_alpha = bridged_border_alpha if is_bridged else measured_border_alpha
                ax.plot(sx, sh, color=clr, linewidth=border_lw, linestyle=border_ls, alpha=border_alpha, zorder=3.2)
                ax.plot(sx, sl, color=clr, linewidth=border_lw, linestyle=border_ls, alpha=border_alpha, zorder=3.2)

            if cfg.scaling_bands_show_center:
                if is_bridged:
                    ax.plot(
                        sx,
                        sm,
                        color=clr,
                        linewidth=2.45,
                        linestyle=(0, (5.5, 4.0)),
                        alpha=0.92,
                        solid_capstyle="round",
                        zorder=4.5,
                    )
                else:
                    ax.plot(
                        sx,
                        sm,
                        color=clr,
                        linewidth=2.65,
                        linestyle="-",
                        alpha=1.0,
                        solid_capstyle="round",
                        zorder=4.6,
                    )

        # Crisp vertical 95% CI whiskers with subtle horizontal end-caps at each measured tick
        ci_xs: list[float] = []
        ci_ys: list[float] = []
        ci_elo: list[float] = []
        ci_ehi: list[float] = []
        for xv, yv, elo, ehi, hci in zip(s["xs"], s["ys"], s["err_los"], s["err_his"], s["has_ci"]):
            if hci and (float(elo) > 0.0 or float(ehi) > 0.0):
                ci_xs.append(float(xv))
                ci_ys.append(float(yv))
                ci_elo.append(float(elo))
                ci_ehi.append(float(ehi))
        if ci_xs:
            ax.errorbar(
                ci_xs,
                ci_ys,
                yerr=[ci_elo, ci_ehi],
                fmt="none",
                ecolor=clr,
                elinewidth=1.35,
                capsize=3.6,
                capthick=1.35,
                alpha=0.72,
                zorder=5.0,
            )

        # Fixed-size central markers with distinct per-series shapes and dark/canvas halo stroke
        marker_shape = _SCALING_BAND_MARKERS[s_idx % len(_SCALING_BAND_MARKERS)]
        marker_size = _SCALING_BAND_MARKER_SIZES.get(marker_shape, 48.0)
        ax.scatter(
            s["xs"],
            s["ys"],
            marker=marker_shape,
            color=clr,
            edgecolors=pal["ax_bg"],
            linewidths=1.5,
            s=marker_size,
            zorder=6.0,
        )

    # Compact legend key in clear top corner (composite band + whisker + line + marker swatch)
    legend_clr = pal["text"] if cfg.dark_mode else pal["text_muted"]
    legend_handles: list[Any] = [
        _ScalingBandLegendProxy(
            color=legend_clr,
            bg_color=pal["ax_bg"],
            bridged=False,
            fill_alpha=base_band_alpha,
        )
    ]
    legend_labels: list[str] = ["Estimate ± 95% CI"]
    if any_bridged_gap and cfg.scaling_bands_show_center:
        legend_handles.append(
            _ScalingBandLegendProxy(
                color=pal["text_muted"],
                bg_color=pal["ax_bg"],
                bridged=True,
                fill_alpha=base_band_alpha,
            )
        )
        legend_labels.append("Bridged gap (unmeasured tick)")

    leg = ax.legend(
        legend_handles,
        legend_labels,
        handler_map={_ScalingBandLegendProxy: _ScalingBandLegendHandler()},
        loc=legend_loc,
        frameon=True,
        facecolor=pal["surface"],
        edgecolor=pal["grid"],
        framealpha=0.92,
        fontsize=8.2,
        labelcolor=pal["text_muted"],
        handlelength=2.8,
        handleheight=1.35,
        borderpad=0.55,
        labelspacing=0.45,
    )
    leg.set_zorder(7.5)

    footer_note = None
    footer_style = None
    if missing_ci_count > 0:
        footer_note = (
            f"Note: 95% CI unavailable for {missing_ci_count} point(s) with <2 runs "
            "(band collapses to point estimate)"
        )
        footer_style = {"fc": pal["chip_bg"], "ec": pal["chip_ec"], "color": pal["chip_text"]}

    _style_and_finalize_scaling_axes(
        fig,
        ax,
        cfg,
        auto_pills,
        pal,
        spec,
        sorted_x,
        plotted_series,
        y_lo,
        y_hi,
        left_pad,
        end_label_dx_frac=0.038,
        footer_note=footer_note,
        footer_style=footer_style,
    )

    # Place collision-free point value labels & baseline text in finalized pixel coordinates
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    renderer = fig.canvas.get_renderer()
    ax_bb = ax.get_window_extent(renderer=renderer)
    ax_h_px = max(1.0, float(ax_bb.height))
    px_per_y = ax_h_px / final_y_span
    pt_to_px = float(fig.dpi) / 72.0
    lbl_h_px = 10.5 * pt_to_px
    base_clear_px = max(10.0, 8.0 * pt_to_px)
    baseline_ys = [float(b_val) for _, b_val, _, _, _ in ref_baselines]

    # Track lowest label pixel at leftmost X tick so Baseline (1×) text stays cleanly clear of it
    leftmost_lbl_intervals: list[tuple[float, float]] = []

    if cfg.scaling_show_values:
        points_by_x: dict[float, list[tuple[float, float, float, float, bool, str]]] = {}
        for s in plotted_series:
            for xv, yv, ylo, yhi, elo, ehi, hci in zip(
                s["xs"], s["ys"], s["y_los"], s["y_his"], s["err_los"], s["err_his"], s["has_ci"]
            ):
                half_w = 0.5 * (float(elo) + float(ehi))
                points_by_x.setdefault(float(xv), []).append(
                    (float(yv), float(ylo), float(yhi), half_w, bool(hci), s["color"])
                )

        for xv, pts in points_by_x.items():
            pts_sorted = sorted(pts, key=lambda p: p[0])
            n_pts = len(pts_sorted)
            for idx, (yv, ylo, yhi, half_w, hci, clr) in enumerate(pts_sorted):
                if n_pts == 1 or idx == n_pts - 1:
                    anchor_y, dy_pt, va = yhi, 6.5, "bottom"
                elif idx == 0:
                    anchor_y, dy_pt, va = ylo, -7.5, "top"
                else:
                    gap_above = pts_sorted[idx + 1][1] - yhi
                    gap_below = ylo - pts_sorted[idx - 1][2]
                    if gap_above >= gap_below:
                        anchor_y, dy_pt, va = yhi, 6.5, "bottom"
                    else:
                        anchor_y, dy_pt, va = ylo, -7.5, "top"

                # Enforce ±10px vertical clearance from every horizontal Baseline (1×) dashed line
                for b_val in baseline_ys:
                    b_px = (b_val - y_lo) * px_per_y
                    anchor_px = (anchor_y - y_lo) * px_per_y
                    if va == "bottom":
                        lbl_bot_px = anchor_px + dy_pt * pt_to_px
                        lbl_top_px = lbl_bot_px + lbl_h_px
                        if lbl_bot_px < (b_px + base_clear_px) and lbl_top_px > (b_px - base_clear_px):
                            dy_pt = max(dy_pt, (b_px + base_clear_px - anchor_px) / pt_to_px)
                    else:
                        lbl_top_px = anchor_px + dy_pt * pt_to_px
                        lbl_bot_px = lbl_top_px - lbl_h_px
                        if lbl_bot_px < (b_px + base_clear_px) and lbl_top_px > (b_px - base_clear_px):
                            cand_top_px = b_px - base_clear_px
                            if cand_top_px - lbl_h_px >= 4.0:
                                dy_pt = min(dy_pt, (cand_top_px - anchor_px) / pt_to_px)
                            else:
                                anchor_y = yhi
                                va = "bottom"
                                anchor_px = (anchor_y - y_lo) * px_per_y
                                dy_pt = max(6.5, (b_px + base_clear_px - anchor_px) / pt_to_px)

                final_anchor_px = (anchor_y - y_lo) * px_per_y
                if va == "bottom":
                    f_bot_px = final_anchor_px + dy_pt * pt_to_px
                    f_top_px = f_bot_px + lbl_h_px
                else:
                    f_top_px = final_anchor_px + dy_pt * pt_to_px
                    f_bot_px = f_top_px - lbl_h_px
                if abs(xv - x_min_val) <= x_span * 0.14:
                    leftmost_lbl_intervals.append((f_bot_px, f_top_px))

                if cfg.scaling_bands_show_ci_text and hci:
                    val_no_sfx = format_metric(yv, cfg.metric, with_suffix=False)
                    ci_str = _format_ci_moe_value(half_w, cfg.metric)
                    ta_val = TextArea(
                        val_no_sfx,
                        textprops=dict(color=clr, fontsize=8.2, fontweight="bold"),
                    )
                    ta_ci = TextArea(
                        f" ± {ci_str}{spec['suffix']}",
                        textprops=dict(color=clr, fontsize=8.2 * 0.85, fontweight="normal", alpha=0.75),
                    )
                    box = HPacker(children=[ta_val, ta_ci], align="baseline", pad=0.0, sep=0.0)
                    ab = AnnotationBbox(
                        box,
                        (xv, anchor_y),
                        xybox=(0.0, dy_pt),
                        xycoords="data",
                        boxcoords="offset points",
                        box_alignment=(0.5, 0.0 if va == "bottom" else 1.0),
                        frameon=False,
                        pad=0.0,
                        zorder=6.5,
                    )
                    ax.add_artist(ab)
                else:
                    ax.annotate(
                        format_metric(yv, cfg.metric),
                        (xv, anchor_y),
                        xytext=(0, dy_pt),
                        textcoords="offset points",
                        ha="center",
                        va=va,
                        color=clr,
                        fontsize=8.2,
                        fontweight="bold",
                        zorder=6.5,
                    )

    # Place Baseline (1×) label with its CI margin, avoiding leftmost bands and shifted value labels
    x_min_bands_px = [
        ((float(s["y_los"][0]) - y_lo) * px_per_y, (float(s["y_his"][0]) - y_lo) * px_per_y)
        for s in plotted_series
        if s["xs"].size > 0 and abs(float(s["xs"][0]) - x_min_val) <= x_span * 0.14
    ]
    blocked_left_px = x_min_bands_px + leftmost_lbl_intervals
    for b_lbl, b_val, belo, behi, bhci in ref_baselines:
        b_lo = max(0.0, b_val - belo) if bhci else b_val
        b_hi = (b_val + behi) if bhci else b_val
        if bhci and (belo > 0.0 or behi > 0.0):
            b_half = 0.5 * (float(belo) + float(behi))
            b_val_no_sfx = format_metric(b_val, cfg.metric, with_suffix=False)
            b_ci_str = _format_ci_moe_value(b_half, cfg.metric)
            b_text = f"{b_lbl}: {b_val_no_sfx} ± {b_ci_str}{spec['suffix']}"
        else:
            b_text = f"{b_lbl}: {format_metric(b_val, cfg.metric)}"

        b_lo_px = (b_lo - y_lo) * px_per_y
        b_hi_px = (b_hi - y_lo) * px_per_y
        gap_px = 4.5 * pt_to_px
        above_bot = b_hi_px + gap_px
        above_top = above_bot + lbl_h_px
        above_blocked = any(
            (ilo - 3.0) <= above_top and (ihi + 3.0) >= above_bot for ilo, ihi in blocked_left_px
        )
        if above_blocked and (b_lo_px - gap_px - lbl_h_px) >= 4.0:
            lbl_top_px = b_lo_px - gap_px
            # Also clear any shifted leftmost value label directly below the baseline line
            for ilo, ihi in leftmost_lbl_intervals:
                if ilo <= lbl_top_px and ihi >= (lbl_top_px - lbl_h_px):
                    cand = ilo - 4.0 * pt_to_px
                    if cand - lbl_h_px >= 4.0:
                        lbl_top_px = cand
            lbl_y = y_lo + lbl_top_px / px_per_y
            lbl_va = "top"
        else:
            lbl_y = y_lo + above_bot / px_per_y
            lbl_va = "bottom"

        ax.text(
            x_min_val - left_pad * 0.55,
            lbl_y,
            b_text,
            color=pal["text_muted"],
            fontsize=8.2,
            fontweight="bold",
            va=lbl_va,
            ha="left",
            bbox=dict(boxstyle="round,pad=0.14", fc=pal["ax_bg"], ec="none", alpha=0.72),
            zorder=3.6,
        )


_PARETO_MARKERS: tuple[str, ...] = ("o", "D", "^", "s", "P", "v", "X", "h")


def _pareto_short_title(
    tc: dict[str, Any],
    common_set: set[str],
    custom_labels: dict[int, str],
) -> str:
    """Concise single-line label for a Pareto callout (e.g., 'LSFG X8 (3.3.0)' or 'Baseline')."""
    override = custom_labels.get(tc["id"])
    if override is not None and override.strip():
        return " ".join(override.strip().splitlines())
    lines = case_label_lines(tc, common_set)
    if not lines:
        return f"#{tc['id']}"
    if len(lines) == 1:
        return lines[0]
    return f"{lines[0]} ({lines[1]})"


def _pareto_callout_subtitle(
    metrics: dict[str, float | None],
    x_key: str,
    y_key: str,
    third_dim: str,
    weighted_score: float | None,
) -> str:
    """Compact second line for a Pareto callout (e.g., '480 FPS · 18.9 ms · 138W')."""
    ordered_keys: list[str] = []
    for k in (x_key, y_key):
        if k not in ordered_keys:
            ordered_keys.append(k)
    # Include GPU Power W (or FPS/Latency) as compact 3rd context token if not already on an axis
    if third_dim == "weighted_score" and "weighted_score" not in ordered_keys:
        ordered_keys.append("weighted_score")
    elif "gpu_power_w" not in ordered_keys and metrics.get("gpu_power_w") is not None:
        ordered_keys.append("gpu_power_w")
    elif "effective_fps" not in ordered_keys and metrics.get("effective_fps") is not None:
        ordered_keys.append("effective_fps")

    tokens: list[str] = []
    for k in ordered_keys:
        val = weighted_score if k == "weighted_score" else metrics.get(k)
        if val is None:
            continue
        if k == "gpu_power_w":
            tokens.append(f"{val:.0f}W")
        elif k == "weighted_score":
            tokens.append(f"Score {val:.0f}")
        elif k == "effective_display_ft_ms":
            fps_eq = metrics.get("effective_display_ft_fps") or (1000.0 / float(val) if float(val) > 0 else None)
            tokens.append(
                f"{val:.2f} ms ({fps_eq:.0f} FPS)" if fps_eq is not None else format_pareto_metric(val, k)
            )
        elif k == "laft_ms":
            tokens.append(f"LAFT {val:.2f} ms")
        else:
            tokens.append(format_pareto_metric(val, k))
    return " · ".join(tokens)


def _place_pareto_callouts(
    items: list[dict[str, Any]],
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    frontier_coords: list[tuple[float, float]],
    *,
    font_scale: float = 1.0,
) -> list[tuple[float, float]]:
    """Compute collision-avoided normalized axes (nx, ny) anchor centers for two-line callout boxes."""
    x_span = max(1e-6, x_hi - x_lo)
    y_span = max(1e-6, y_hi - y_lo)

    norm_pts = [((it["x"] - x_lo) / x_span, (it["y"] - y_lo) / y_span) for it in items]
    norm_frontier = [((fx - x_lo) / x_span, (fy - y_lo) / y_span) for fx, fy in frontier_coords]

    # Estimate box width & height in normalized axes coordinates
    boxes_wh: list[tuple[float, float]] = []
    for it in items:
        max_chars = max(len(it["title"]), len(it["sub"]))
        w = min(0.30, max(0.11, max_chars * 0.0086 * font_scale + 0.025))
        h = (0.068 if it["sub"] else 0.042) * font_scale
        boxes_wh.append((w, h))

    # Candidate offsets (dx, dy) in normalized axes space
    candidates: list[tuple[float, float]] = [
        (0.045, 0.068),
        (-0.045, 0.068),
        (0.055, -0.072),
        (-0.055, -0.072),
        (0.085, 0.022),
        (-0.085, 0.022),
        (0.0, 0.095),
        (0.0, -0.095),
        (0.115, 0.082),
        (-0.115, 0.082),
        (0.115, -0.088),
        (-0.115, -0.088),
        (0.0, 0.135),
        (0.0, -0.135),
    ]

    # Place frontier items first, then remaining items sorted by X
    order = sorted(
        range(len(items)),
        key=lambda i: (0 if items[i]["is_frontier_2d"] else 1, norm_pts[i][0], norm_pts[i][1]),
    )
    placed: dict[int, tuple[float, float]] = {}

    def _box_overlap(c1: tuple[float, float], wh1: tuple[float, float], c2: tuple[float, float], wh2: tuple[float, float]) -> float:
        ox = max(0.0, (wh1[0] + wh2[0]) * 0.5 + 0.012 - abs(c1[0] - c2[0]))
        oy = max(0.0, (wh1[1] + wh2[1]) * 0.5 + 0.010 - abs(c1[1] - c2[1]))
        return ox * oy

    for idx in order:
        px, py = norm_pts[idx]
        w, h = boxes_wh[idx]
        best_pos = (min(0.98 - w * 0.5, max(0.02 + w * 0.5, px + 0.045)), min(0.96 - h * 0.5, max(0.04 + h * 0.5, py + 0.068)))
        best_cost = float("inf")

        for dx, dy in candidates:
            cx = px + dx + (w * 0.35 if dx > 0 else (-w * 0.35 if dx < 0 else 0.0))
            cy = py + dy
            # Out-of-bounds penalty
            oob = 0.0
            if cx - w * 0.5 < 0.015:
                oob += (0.015 - (cx - w * 0.5)) * 12.0
            if cx + w * 0.5 > 0.985:
                oob += ((cx + w * 0.5) - 0.985) * 12.0
            if cy - h * 0.5 < 0.03:
                oob += (0.03 - (cy - h * 0.5)) * 12.0
            if cy + h * 0.5 > 0.96:
                oob += ((cy + h * 0.5) - 0.96) * 12.0

            cx_c = min(0.985 - w * 0.5, max(0.015 + w * 0.5, cx))
            cy_c = min(0.96 - h * 0.5, max(0.03 + h * 0.5, cy))

            # Overlap with already placed boxes
            ov_cost = 0.0
            for j, pos_j in placed.items():
                ov = _box_overlap((cx_c, cy_c), (w, h), pos_j, boxes_wh[j])
                if ov > 0.0:
                    ov_cost += 60.0 + ov * 900.0

            # Overlap with any data point marker
            pt_cost = 0.0
            for j, (qx, qy) in enumerate(norm_pts):
                if abs(cx_c - qx) < w * 0.5 + 0.024 and abs(cy_c - qy) < h * 0.5 + 0.024:
                    pt_cost += 18.0 if j != idx else 10.0

            # Penalty for sitting directly on top of frontier polyline midpoints
            fr_cost = 0.0
            for k in range(len(norm_frontier) - 1):
                mx = 0.5 * (norm_frontier[k][0] + norm_frontier[k + 1][0])
                my = 0.5 * (norm_frontier[k][1] + norm_frontier[k + 1][1])
                if abs(cx_c - mx) < w * 0.45 and abs(cy_c - my) < h * 0.45:
                    fr_cost += 4.5

            dist_cost = float(np.hypot(cx_c - px, cy_c - py)) * 3.0
            total = oob + ov_cost + pt_cost + fr_cost + dist_cost
            if total < best_cost:
                best_cost = total
                best_pos = (cx_c, cy_c)

        placed[idx] = best_pos

    # Brief pairwise box-repulsion pass to clear residual slight overlaps
    coords = [list(placed[i]) for i in range(len(items))]
    for _ in range(14):
        moved = False
        for i in range(len(items)):
            wi, hi = boxes_wh[i]
            for j in range(i + 1, len(items)):
                wj, hj = boxes_wh[j]
                dx = coords[i][0] - coords[j][0]
                dy = coords[i][1] - coords[j][1]
                req_x = (wi + wj) * 0.5 + 0.012
                req_y = (hi + hj) * 0.5 + 0.010
                if abs(dx) < req_x and abs(dy) < req_y:
                    ov_x = req_x - abs(dx)
                    ov_y = req_y - abs(dy)
                    if ov_y <= ov_x:
                        push = ov_y * 0.55
                        sign = 1.0 if dy >= 0 else -1.0
                        coords[i][1] += sign * push
                        coords[j][1] -= sign * push
                    else:
                        push = ov_x * 0.55
                        sign = 1.0 if dx >= 0 else -1.0
                        coords[i][0] += sign * push
                        coords[j][0] -= sign * push
                    moved = True
        for i in range(len(items)):
            wi, hi = boxes_wh[i]
            coords[i][0] = min(0.985 - wi * 0.5, max(0.015 + wi * 0.5, coords[i][0]))
            coords[i][1] = min(0.96 - hi * 0.5, max(0.03 + hi * 0.5, coords[i][1]))
        if not moved:
            break

    return [(c[0], c[1]) for c in coords]


def _draw_pareto_frontier(
    fig: Figure,
    cases: list[dict[str, Any]],
    common_set: set[str],
    auto_pills: list[PillItem],
    cfg: ChartConfig,
) -> None:
    """Publication-grade 2D Pareto Frontier trade-off plot with optional 3rd-dim encoding & callouts."""
    pal = _palette_for_cfg(cfg)
    x_key = cfg.pareto_x_metric if cfg.pareto_x_metric in PARETO_AXIS_METRICS else "effective_fps"
    y_key = cfg.pareto_y_metric if cfg.pareto_y_metric in PARETO_AXIS_METRICS else "latency_geomean_ms"
    x_spec = PARETO_AXIS_METRICS[x_key]
    y_spec = PARETO_AXIS_METRICS[y_key]
    font_scale = 0.90 if cfg.ui_density == "compact" else 1.0
    laft_preset = normalize_laft_preset(cfg.pareto_laft_preset)
    laft_meta = LAFT_PRESETS[laft_preset]
    uses_strict_laft = (
        x_key in ("laft_ms", "effective_latency_ms")
        or y_key in ("laft_ms", "effective_latency_ms")
        or (bool(cfg.pareto_show_laft_contours) and is_laft_contour_pair(x_key, y_key))
    )
    eff_stage, resolved_src_lbl, excluded_mixed_cnt = (
        resolve_pareto_laft_latency_stage(cases, cfg.latency_stage)
        if uses_strict_laft
        else (cfg.latency_stage, "", 0)
    )

    need_ws = "weighted_score" in (x_key, y_key) or cfg.pareto_third_dim == "weighted_score"
    ws_map = (
        compute_weighted_scores(
            cases,
            latency_stage=eff_stage,
            w_latency=float(cfg.pareto_w_latency),
            w_fps=float(cfg.pareto_w_fps),
            w_power=float(cfg.pareto_w_power),
        )
        if need_ws
        else {}
    )

    # Extract plottable cases
    plotted_raw: list[dict[str, Any]] = []
    for tc in cases:
        m = extract_case_pareto_metrics(
            tc, latency_stage=eff_stage, laft_preset=laft_preset
        )
        xv = ws_map.get(tc["id"]) if x_key == "weighted_score" else m.get(x_key)
        yv = ws_map.get(tc["id"]) if y_key == "weighted_score" else m.get(y_key)
        if xv is None or yv is None:
            continue
        plotted_raw.append(
            {
                "tc": tc,
                "metrics": m,
                "x": float(xv),
                "y": float(yv),
                "weighted_score": ws_map.get(tc["id"]),
                "is_baseline": bool(tc.get("is_baseline")) or (not bool(tc.get("fg_technology"))),
                "fg_mult": _extract_fg_multiplier(tc),
            }
        )

    omitted = len(cases) - len(plotted_raw)
    if not plotted_raw:
        _draw_empty_message(
            fig,
            cfg.title,
            f"No selected cases have both {x_spec['short_label']} and {y_spec['short_label']} data.",
            pal,
        )
        return

    # Group non-baseline cases into crisp tech/version families (reusing scaling family logic)
    fg_cases = [p["tc"] for p in plotted_raw if not p["is_baseline"]]
    series_specs = _build_scaling_series_specs(fg_cases, common_set, "auto") if fg_cases else []
    series_colors = _assign_scaling_colors(series_specs, cfg.dark_mode) if series_specs else []

    family_by_cid: dict[int, tuple[str, str, str]] = {}
    family_order: list[tuple[str, str, str]] = []  # (label, marker, color)
    has_baseline = any(p["is_baseline"] for p in plotted_raw)
    marker_idx = 0
    if has_baseline:
        base_clr = pal["baseline_bar"]
        base_marker = "s"
        family_order.append(("Baseline", base_marker, base_clr))
        for p in plotted_raw:
            if p["is_baseline"]:
                family_by_cid[p["tc"]["id"]] = ("Baseline", base_marker, base_clr)
        marker_idx = 1

    for (_k, fam_lbl, grp_cases), fam_clr in zip(series_specs, series_colors):
        mkr = _PARETO_MARKERS[marker_idx % len(_PARETO_MARKERS)]
        marker_idx += 1
        adj_clr = contrast_vendor_color(fam_clr, dark_mode=cfg.dark_mode)
        family_order.append((fam_lbl, mkr, adj_clr))
        for tc in grp_cases:
            family_by_cid[tc["id"]] = (fam_lbl, mkr, adj_clr)

    # Compute 2D Pareto frontier & optional 3D Pareto frontier
    pareto_2d = compute_pareto_frontier_2d(
        [(p["tc"]["id"], p["x"], p["y"]) for p in plotted_raw],
        x_dir=x_spec["direction"],
        y_dir=y_spec["direction"],
    )
    frontier_2d_ids = set(pareto_2d.frontier_ids)

    frontier_3d_ids: set[int] = set()
    if cfg.pareto_third_dim == "pareto_3d":
        lat_key_3d = y_key if y_spec.get("is_latency") else (x_key if x_spec.get("is_latency") else "latency_geomean_ms")
        frontier_3d_ids = compute_pareto_frontier_3d(
            [p["tc"] for p in plotted_raw],
            latency_key=lat_key_3d,
            latency_stage=cfg.latency_stage,
        )

    # Enrich each plotted point
    by_cid: dict[int, dict[str, Any]] = {}
    for p in plotted_raw:
        cid = p["tc"]["id"]
        fam_lbl, mkr, fam_clr = family_by_cid.get(cid, ("Other", "o", pal["accent"]))
        if cfg.bar_style == "custom" and cid in cfg.custom_colors and cfg.custom_colors[cid]:
            fam_clr = contrast_vendor_color(cfg.custom_colors[cid], dark_mode=cfg.dark_mode)
        p["family_label"] = fam_lbl
        p["marker"] = mkr
        p["family_color"] = fam_clr
        p["is_frontier_2d"] = cid in frontier_2d_ids
        p["is_frontier_3d_only"] = cid in frontier_3d_ids and cid not in frontier_2d_ids
        p["title"] = _pareto_short_title(p["tc"], common_set, cfg.custom_labels)
        p["sub"] = _pareto_callout_subtitle(
            p["metrics"], x_key, y_key, cfg.pareto_third_dim, p["weighted_score"]
        )
        by_cid[cid] = p

    ax = _setup_canvas(fig, pal)

    # Compute axis bounds with breathing room for callouts & error bars
    xs_all = [p["x"] for p in plotted_raw]
    ys_all = [p["y"] for p in plotted_raw]
    p_err_type = cfg.pareto_error_bar_type if cfg.pareto_error_bar_type in ("ci95", "sd", "both") else "ci95"
    x_exts: list[tuple[float, float]] = []
    y_exts: list[tuple[float, float]] = []
    _raw_lat_err_keys = {"latency_geomean_ms", "latency_median_ms", "latency_p95_ms"}
    for p in plotted_raw:
        sd = float(p["metrics"].get("latency_stddev_ms") or 0.0)
        p["x_ci95"] = _pareto_latency_ci95(p["tc"], p["metrics"], x_key, eff_stage) if x_key in _raw_lat_err_keys else None
        p["y_ci95"] = _pareto_latency_ci95(p["tc"], p["metrics"], y_key, eff_stage) if y_key in _raw_lat_err_keys else None
        if cfg.pareto_error_bars != "off" and x_key in _raw_lat_err_keys:
            x_exts.append(_bar_whisker_extents(sd, p["x_ci95"], p_err_type))
        else:
            x_exts.append((0.0, 0.0))
        if cfg.pareto_error_bars != "off" and y_key in _raw_lat_err_keys:
            y_exts.append(_bar_whisker_extents(sd, p["y_ci95"], p_err_type))
        else:
            y_exts.append((0.0, 0.0))

    if x_key == "weighted_score":
        x_lo, x_hi = -4.0, 106.0
    else:
        x_min_r = min(x - ext[0] for x, ext in zip(xs_all, x_exts))
        x_max_r = max(x + ext[1] for x, ext in zip(xs_all, x_exts))
        x_span_r = max(1.0, x_max_r - x_min_r)
        x_lo = max(0.0, x_min_r - x_span_r * 0.14) if x_min_r >= 0 else x_min_r - x_span_r * 0.14
        x_hi = x_max_r + x_span_r * 0.18

    if y_key == "weighted_score":
        auto_y_lo, auto_y_hi = 0.0, 106.0
    else:
        y_min_r = min(y - ext[0] for y, ext in zip(ys_all, y_exts))
        y_max_r = max(y + ext[1] for y, ext in zip(ys_all, y_exts))
        y_span_r = max(1.0, y_max_r - y_min_r)
        auto_y_lo = max(0.0, y_min_r - y_span_r * 0.18) if y_min_r >= 0 else y_min_r - y_span_r * 0.18
        auto_y_hi = y_max_r + y_span_r * 0.22

    y_lo, y_hi = _resolve_y_limits(auto_y_lo, auto_y_hi, cfg)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)

    # 1. Baseline reference crosshairs + inline axis value pills
    baseline_pts = [p for p in plotted_raw if p["is_baseline"]]
    drew_laft_contours = False
    laft_contours_exact = False
    if bool(cfg.pareto_show_laft_contours) and is_laft_contour_pair(x_key, y_key):
        anchor_laft: float | None = None
        if baseline_pts:
            b_lafts = [
                float(bp["metrics"]["laft_ms"])
                for bp in baseline_pts
                if bp["metrics"].get("laft_ms") is not None
            ]
            if b_lafts:
                anchor_laft = float(np.mean(b_lafts))
        contours = generate_laft_iso_contours(
            x_key,
            y_key,
            (x_lo, x_hi),
            (y_lo, y_hi),
            w=float(laft_meta["w"]),
            anchor_laft_ms=anchor_laft,
            num_levels=5,
        )
        for c_item in contours:
            pts = c_item["points"]
            cxs = [pt[0] for pt in pts]
            cys = [pt[1] for pt in pts]
            is_b = bool(c_item.get("is_baseline"))
            ax.plot(
                cxs,
                cys,
                color=pal["text_muted"] if is_b else pal["text_subtle"],
                linestyle="--" if is_b else ":",
                linewidth=1.35 if is_b else 1.0,
                alpha=0.72 if is_b else 0.42,
                zorder=2.4 if is_b else 2.1,
            )
            # Place subtle inline contour value label near the upper-right segment end
            lx, ly = cxs[-1], cys[-1]
            ax.text(
                lx,
                ly,
                c_item["label"] if is_b else f"{c_item['laft_ms']:.1f} ms",
                color=pal["text_muted"] if is_b else pal["text_subtle"],
                fontsize=(7.2 if is_b else 6.6) * font_scale,
                fontweight="bold" if is_b else "normal",
                ha="right",
                va="bottom",
                alpha=0.88 if is_b else 0.68,
                zorder=2.6,
            )
            drew_laft_contours = True
            laft_contours_exact = bool(c_item.get("exact_axes"))

    if cfg.pareto_show_baseline and baseline_pts:
        bx = float(np.mean([p["x"] for p in baseline_pts]))
        by = float(np.mean([p["y"] for p in baseline_pts]))
        ax.axhline(by, color=pal["text_muted"], linestyle="--", linewidth=1.1, alpha=0.62, zorder=2)
        ax.axvline(bx, color=pal["text_muted"], linestyle="--", linewidth=1.1, alpha=0.62, zorder=2)
        ax.text(
            x_lo + (x_hi - x_lo) * 0.012,
            by,
            f"Baseline: {format_pareto_metric(by, y_key)}",
            color=pal["chip_text"],
            fontsize=7.8 * font_scale,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=3.2,
            bbox=dict(
                boxstyle="round,pad=0.22,rounding_size=0.12",
                fc=pal["chip_bg"],
                ec=pal["chip_ec"],
                lw=0.75,
                alpha=0.92,
            ),
        )
        ax.text(
            bx,
            y_lo + (y_hi - y_lo) * 0.025,
            f"Baseline: {format_pareto_metric(bx, x_key)}",
            color=pal["chip_text"],
            fontsize=7.8 * font_scale,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=3.2,
            bbox=dict(
                boxstyle="round,pad=0.22,rounding_size=0.12",
                fc=pal["chip_bg"],
                ec=pal["chip_ec"],
                lw=0.75,
                alpha=0.92,
            ),
        )

    # 2. Family trajectory dashed lines (connect scaling steps within each tech/version family)
    if cfg.pareto_show_trajectories:
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for p in plotted_raw:
            if not p["is_baseline"]:
                by_fam.setdefault(p["family_label"], []).append(p)
        for fam_lbl, fam_pts in by_fam.items():
            if len(fam_pts) < 2:
                continue
            ordered_fam = sorted(
                fam_pts,
                key=lambda item: (item["fg_mult"] if item["fg_mult"] is not None else 0.0, item["x"]),
            )
            ax.plot(
                [item["x"] for item in ordered_fam],
                [item["y"] for item in ordered_fam],
                color=ordered_fam[0]["family_color"],
                linestyle="--",
                linewidth=1.35,
                alpha=0.52,
                zorder=3,
            )

    # 3. Bold solid 2D Pareto frontier curve + soft accent glow
    frontier_coords: list[tuple[float, float]] = [
        (by_cid[cid]["x"], by_cid[cid]["y"])
        for cid in pareto_2d.frontier_ids
        if cid in by_cid
    ]
    if len(frontier_coords) >= 2:
        fx = [pt[0] for pt in frontier_coords]
        fy = [pt[1] for pt in frontier_coords]
        ax.plot(
            fx,
            fy,
            color=pal["accent"],
            linewidth=5.6,
            alpha=0.16,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3.8,
        )
        ax.plot(
            fx,
            fy,
            color=pal["accent"],
            linewidth=2.5,
            alpha=0.95,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4.2,
        )

    # 4. Prepare continuous 3rd-dimension color scale (GPU Power W or Weighted Score) if selected
    use_cmap = cfg.pareto_third_dim in ("gpu_power_w", "weighted_score")
    cmap_obj = None
    norm_obj = None
    if use_cmap:
        if cfg.pareto_third_dim == "gpu_power_w":
            c_vals = [float(p["metrics"]["gpu_power_w"]) for p in plotted_raw if p["metrics"].get("gpu_power_w") is not None]
            cmap_obj = plt.get_cmap("plasma_r")
            vmin = min(c_vals) if c_vals else 0.0
            vmax = max(c_vals) if c_vals else 100.0
            if vmax <= vmin:
                vmax = vmin + 1.0
            norm_obj = plt.Normalize(vmin=vmin, vmax=vmax)
        else:
            cmap_obj = plt.get_cmap("viridis")
            norm_obj = plt.Normalize(vmin=0.0, vmax=100.0)

    def _point_face_color(p: dict[str, Any]) -> Any:
        if not use_cmap or cmap_obj is None or norm_obj is None:
            return p["family_color"]
        v = p["metrics"].get("gpu_power_w") if cfg.pareto_third_dim == "gpu_power_w" else p["weighted_score"]
        if v is None:
            return pal["text_subtle"]
        return cmap_obj(norm_obj(float(v)))

    # 5. Optional latency error bars (95% CI, ±1 SD, or both)
    drew_pareto_sd = False
    drew_pareto_ci = False
    if cfg.pareto_error_bars in ("frontier", "all") and (x_key in _raw_lat_err_keys or y_key in _raw_lat_err_keys):
        for p in plotted_raw:
            if cfg.pareto_error_bars == "frontier" and not p["is_frontier_2d"]:
                continue
            if p_err_type in ("sd", "both"):
                sd = p["metrics"].get("latency_stddev_ms")
                if sd is not None and sd > 0:
                    sd_clr = pal["err_bar"] if p_err_type == "both" else (pal["accent"] if p["is_frontier_2d"] else pal["text_muted"])
                    sd_alpha = (0.55 if p["is_frontier_2d"] else 0.35) if p_err_type == "both" else (0.72 if p["is_frontier_2d"] else 0.45)
                    ax.errorbar(
                        p["x"],
                        p["y"],
                        xerr=sd if x_key in _raw_lat_err_keys else None,
                        yerr=sd if y_key in _raw_lat_err_keys else None,
                        fmt="none",
                        ecolor=sd_clr,
                        elinewidth=1.05 if p_err_type == "both" else 1.2,
                        capsize=2.6 if p_err_type == "both" else 3.2,
                        alpha=sd_alpha,
                        zorder=4.3,
                    )
                    drew_pareto_sd = True
            if p_err_type in ("ci95", "both"):
                x_ci = p.get("x_ci95")
                y_ci = p.get("y_ci95")
                xerr_ci = np.array([[x_ci[0]], [x_ci[1]]], dtype=float) if (x_ci is not None and (x_ci[0] > 0 or x_ci[1] > 0)) else None
                yerr_ci = np.array([[y_ci[0]], [y_ci[1]]], dtype=float) if (y_ci is not None and (y_ci[0] > 0 or y_ci[1] > 0)) else None
                if xerr_ci is not None or yerr_ci is not None:
                    ax.errorbar(
                        p["x"],
                        p["y"],
                        xerr=xerr_ci,
                        yerr=yerr_ci,
                        fmt="none",
                        ecolor=pal["ci_bar"],
                        elinewidth=2.0 if p_err_type == "both" else 1.6,
                        capsize=4.0 if p_err_type == "both" else 3.6,
                        alpha=0.92 if p["is_frontier_2d"] else 0.58,
                        zorder=4.5,
                    )
                    drew_pareto_ci = True

    # 6. Scatter markers (dominated softened, 2D frontier ringed, optional 3D optimal gold halo)
    for p in plotted_raw:
        fc = _point_face_color(p)
        if p["is_frontier_2d"]:
            ax.scatter(
                [p["x"]],
                [p["y"]],
                s=175,
                marker=p["marker"],
                facecolors="none",
                edgecolors=pal["accent"],
                linewidths=1.4,
                alpha=0.9,
                zorder=5.6,
            )
            ax.scatter(
                [p["x"]],
                [p["y"]],
                s=88,
                marker=p["marker"],
                facecolors=[fc],
                edgecolors=pal["text"],
                linewidths=1.4,
                alpha=1.0,
                zorder=6.0,
            )
        else:
            if p["is_frontier_3d_only"]:
                ax.scatter(
                    [p["x"]],
                    [p["y"]],
                    s=175,
                    marker=p["marker"],
                    facecolors="none",
                    edgecolors=pal["warning"],
                    linewidths=1.8,
                    alpha=0.95,
                    zorder=5.7,
                )
            ax.scatter(
                [p["x"]],
                [p["y"]],
                s=58,
                marker=p["marker"],
                facecolors=[fc],
                edgecolors=pal["ax_bg"],
                linewidths=1.0,
                alpha=0.78 if p["is_frontier_3d_only"] else 0.65,
                zorder=5.2,
            )

    # Colorbar for continuous 3rd dimension
    if use_cmap and cmap_obj is not None and norm_obj is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm_obj)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.022, fraction=0.032, aspect=26)
        pwr_spec = PARETO_AXIS_METRICS["gpu_power_w"]
        ws_spec = PARETO_AXIS_METRICS["weighted_score"]
        cbar_lbl = (
            f"{pwr_spec['label']} — {pwr_spec['direction_hint']}"
            if cfg.pareto_third_dim == "gpu_power_w"
            else f"{ws_spec['label']} — {ws_spec['direction_hint']}"
        )
        cbar.set_label(cbar_lbl, color=pal["text_muted"], fontsize=8.8 * font_scale, labelpad=8)
        cbar.ax.tick_params(colors=pal["text_muted"], labelsize=8.2 * font_scale)
        cbar.outline.set_edgecolor(pal["spine"])

    # 7. Two-line collision-avoided callout labels with leader lines
    if cfg.pareto_show_labels:
        placed_norm = _place_pareto_callouts(
            plotted_raw,
            x_lo,
            x_hi,
            y_lo,
            y_hi,
            frontier_coords,
            font_scale=font_scale,
        )
        for p, (nx, ny) in zip(plotted_raw, placed_norm):
            tx = x_lo + nx * (x_hi - x_lo)
            ty = y_lo + ny * (y_hi - y_lo)
            txt = f"{p['title']}\n{p['sub']}" if p["sub"] else p["title"]
            is_f2 = p["is_frontier_2d"]
            is_f3 = p["is_frontier_3d_only"]
            box_ec = pal["accent"] if is_f2 else (pal["warning"] if is_f3 else pal["chip_ec"])
            box_fc = pal["surface"] if is_f2 else pal["chip_bg"]
            txt_clr = pal["text"] if (is_f2 or is_f3) else pal["text_muted"]
            ax.annotate(
                txt,
                xy=(p["x"], p["y"]),
                xytext=(tx, ty),
                ha="center",
                va="center",
                color=txt_clr,
                fontsize=(8.0 if is_f2 else 7.4) * font_scale,
                fontweight="bold" if is_f2 else "normal",
                linespacing=1.22,
                zorder=7.2 if is_f2 else 6.6,
                bbox=dict(
                    boxstyle="round,pad=0.26,rounding_size=0.14",
                    fc=box_fc,
                    ec=box_ec,
                    lw=1.1 if is_f2 else 0.75,
                    alpha=0.94 if is_f2 else 0.86,
                ),
                arrowprops=dict(
                    arrowstyle="-",
                    color=box_ec,
                    lw=0.95 if is_f2 else 0.75,
                    alpha=0.78 if is_f2 else 0.55,
                    shrinkA=2,
                    shrinkB=6,
                ),
            )

    # 8. Optimal-direction corner pill badge
    x_dir, y_dir = x_spec["direction"], y_spec["direction"]
    corner_cfg = {
        ("higher", "lower"): (0.985, 0.03, "right", "bottom", "↘"),
        ("lower", "lower"): (0.015, 0.03, "left", "bottom", "↙"),
        ("higher", "higher"): (0.985, 0.965, "right", "top", "↗"),
        ("lower", "higher"): (0.015, 0.965, "left", "top", "↖"),
    }
    cx, cy, cha, cva, arrow = corner_cfg[(x_dir, y_dir)]
    x_word = "Higher" if x_dir == "higher" else "Lower"
    y_word = "Higher" if y_dir == "higher" else "Lower"
    ax.text(
        cx,
        cy,
        f"{arrow} Better ({x_word} {x_spec['short_label']}, {y_word} {y_spec['short_label']})",
        transform=ax.transAxes,
        ha=cha,
        va=cva,
        color=pal["ok_text"],
        fontsize=8.2 * font_scale,
        fontweight="bold",
        zorder=8.0,
        bbox=dict(
            boxstyle="round,pad=0.28,rounding_size=0.14",
            fc=pal["ok_bg"],
            ec=pal["ok_ec"],
            lw=0.9,
            alpha=0.94,
        ),
    )

    # 9. Clean top legend (family shapes + Pareto Frontier + optional 3D optimal)
    legend_handles: list[Line2D] = []
    for fam_lbl, mkr, fam_clr in family_order:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker=mkr,
                color=fam_clr if not use_cmap else pal["text_muted"],
                linestyle="--" if (cfg.pareto_show_trajectories and fam_lbl != "Baseline") else "None",
                linewidth=1.2,
                markersize=6.5,
                markerfacecolor=fam_clr if not use_cmap else pal["chip_bg"],
                markeredgecolor=pal["text"] if use_cmap else pal["ax_bg"],
                label=fam_lbl,
            )
        )
    if len(frontier_coords) >= 2:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=pal["accent"],
                linewidth=2.4,
                label="2D Pareto Frontier",
            )
        )
    if cfg.pareto_third_dim == "pareto_3d":
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="none",
                markeredgecolor=pal["warning"],
                markeredgewidth=1.8,
                markersize=7.5,
                label="3D Pareto Optimal (FPS + Lat + W)",
            )
        )

    if drew_pareto_ci:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=pal["ci_bar"],
                linewidth=2.0 if p_err_type == "both" else 1.6,
                label="95% CI",
            )
        )
    if drew_pareto_sd:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=pal["err_bar"] if p_err_type == "both" else pal["accent"],
                linewidth=1.2,
                alpha=0.72,
                label="±1 SD",
            )
        )
    if drew_laft_contours:
        c_note = (
            f"LAFT {laft_meta['short']} Iso-Contours (exact)"
            if laft_contours_exact
            else f"LAFT {laft_meta['short']} Iso-Contours (approx. vs Med/Geomean)"
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=pal["text_muted"],
                linestyle="--",
                linewidth=1.25,
                alpha=0.75,
                label=c_note,
            )
        )

    if legend_handles:
        leg = ax.legend(
            handles=legend_handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.015),
            ncol=min(len(legend_handles), 6),
            frameon=False,
            fontsize=8.3 * font_scale,
            handlelength=1.8,
            columnspacing=1.2,
            borderaxespad=0.0,
        )
        for txt_item in leg.get_texts():
            txt_item.set_color(pal["text_muted"])

    # 10. Axes styling
    ax.yaxis.grid(True, color=pal["grid"], linestyle="-", linewidth=0.7, zorder=0)
    ax.xaxis.grid(True, color=pal["grid"], linestyle="-", linewidth=0.7, alpha=0.75, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(pal["spine"])
    ax.spines["bottom"].set_color(pal["spine"])
    ax.tick_params(axis="both", colors=pal["text_muted"], labelsize=9.0 * font_scale)

    def _pareto_axis_label(m_key: str, spec_d: dict[str, Any]) -> str:
        lbl = str(spec_d["label"])
        if m_key == "laft_ms":
            src_txt = resolved_src_lbl or ("SW PC" if eff_stage == "PC_LATENCY" else "HW E2E")
            return f"LAFT ({laft_meta['short']}, {src_txt}) (ms)"
        if m_key == "effective_latency_ms":
            src_txt = resolved_src_lbl or ("SW PC" if eff_stage == "PC_LATENCY" else "HW E2E")
            return f"Effective Latency ({src_txt}) (ms)"
        if spec_d.get("is_latency"):
            if eff_stage == "PC_LATENCY":
                return lbl.replace("E2E Latency", "PC Latency")
            if eff_stage == "AUTO":
                classes = {
                    (pt["tc"].get("latency_source") or {}).get("measurement_class")
                    for pt in plotted_raw
                    if pt["tc"].get("latency_source")
                }
                if classes == {"SOFTWARE_ESTIMATE"}:
                    return lbl.replace("E2E Latency", "PC Latency")
                if len(classes) > 1:
                    return lbl.replace("E2E Latency", "Latency")
        return lbl

    x_dir_txt = str(x_spec.get("direction_hint") or ("higher is better" if x_dir == "higher" else "lower is better"))
    y_dir_txt = str(y_spec.get("direction_hint") or ("higher is better" if y_dir == "higher" else "lower is better"))
    ax.set_xlabel(f"{_pareto_axis_label(x_key, x_spec)} — {x_dir_txt}", color=pal["text_muted"], fontsize=9.8 * font_scale, labelpad=8)
    ax.set_ylabel(f"{_pareto_axis_label(y_key, y_spec)} — {y_dir_txt}", color=pal["text_muted"], fontsize=9.8 * font_scale, labelpad=8)

    footer_bits: list[str] = []
    if excluded_mixed_cnt > 0:
        footer_bits.append(
            f"{excluded_mixed_cnt} SW-only case(s) excluded to prevent HW E2E / SW PC mixing"
        )
    other_omitted = max(0, omitted - excluded_mixed_cnt)
    if other_omitted > 0:
        footer_bits.append(
            f"{other_omitted} case(s) omitted: missing {x_spec['short_label']} or {y_spec['short_label']} telemetry"
        )
    footer_note = " · ".join(footer_bits) if footer_bits else None
    _finalize_figure(fig, ax, cfg, auto_pills, pal, footer_note=footer_note)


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
        "scaling": _draw_scaling_curves,
        "scaling_bands": _draw_scaling_bands,
        "waterfall": _draw_pipeline_waterfall,
        "pareto": _draw_pareto_frontier,
    }
    renderer = renderers.get(cfg.chart_type, _draw_horizontal_bars)
    renderer(fig, cases, common_set, auto_pills, cfg)
