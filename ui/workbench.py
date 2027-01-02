from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import html as _html
import json
import math
import secrets
import time
from typing import Any, Callable

from nicegui import run, ui

from analysis.case_matrix import CASE_STATUS_LABELS, COMPLETED_STATUSES
from analysis.environment import format_run_environment_tooltip
from analysis.invariants import (
    analyze_case_invariants,
    denoiser_stages_for_case,
    format_upscaling_stage_label,
    format_vsync_label,
    upscaling_stages_for_case,
)
from analysis.settings import (
    diff_case_settings,
    format_setting_token,
    parse_json_dict,
    sort_cases_by_setting_order,
)
from analysis.laft import (
    DEFAULT_LAFT_PRESET,
    LAFT_PRESETS,
    LAFT_PRESET_ORDER,
    compare_laft_to_baseline,
    normalize_laft_preset,
)
from analysis.metrics import (
    DEFAULT_CI_TARGET_PCT,
    DEFAULT_PROJECT_DOMAIN,
    PRECISION_TIERS,
    classify_delta,
    format_metric_delta,
    format_metric_value,
    get_metric_spec,
    normalize_ci_target_mode,
    normalize_project_domain,
    resolve_workbench_metric_id,
)
from analysis.duplicate_cases import DUP_CLUSTER_DISMISS_PREFIX, find_duplicate_case_clusters
from analysis.pareto import extract_effective_fps
from analysis.sync_heuristics import classify_run_sync_and_cap
from capture.hw_snapshot import COMPONENT_DOMAIN_LABELS
from capture.process_identity import list_candidate_game_processes
from capture.quick_capture import resolve_default_arm_target
from analysis.sc_telemetry import leaf_location as _sc_leaf_location, short_shard_id as _sc_short_shard
from capture.watcher import CaptureManager
from hwinfo_watchlist import (
    extract_12vhpwr_pin_summary,
    extract_hwinfo_device_names,
    extract_promoted_hwinfo_kpis,
    group_and_sort_hwinfo_summaries,
    is_thermal_limit_flag,
    summarize_hwinfo_limits,
)
from pipeline_analysis import BottleneckResult
from analysis.pso import format_saved_pso_badge
from pipeline_overlays import (
    HWINFO_OVERLAY_GROUP,
    MAX_STRIP_UNITS,
    OverlayChannel,
    build_l2_overlay_series,
    build_l3_overlay_series,
    discover_available_overlays,
    enforce_strip_unit_cap,
    load_overlay_traces,
    partition_overlay_specs,
    strip_channel_unit,
)
import services
from stats import compute_project_omnibus
from ui.case_dialog import open_case_dialog
from ui.case_matrix_dialogs import open_bulk_edit_group_dialog
from ui.components import AdaptiveSplit
from ui.duplicate_triage_wizard import open_duplicate_triage_wizard
from ui.matrix_planner import open_matrix_planner_dialog
from ui.colors import (
    INK_ON_DARK,
    INK_ON_WARN,
    PIPELINE_OVERLAY_COLORS,
    bar_color_for_case,
    pill_style_css,
    pin_current_palette,
    resolve_tech_pill_colors,
)
from ui.echart_helpers import (
    build_case_boxplot_option,
    build_case_framerate_boxplot_option,
    build_case_framerate_timeline_option,
    build_case_frametime_boxplot_option,
    build_case_frametime_timeline_option,
    build_case_timeline_option,
    build_efficiency_runs_chart,
    build_group_bars_option,
    build_group_range_option,
    build_live_osltt_series_patch,
    build_run_framerate_scatter_option,
    build_run_frametime_option,
    build_run_scatter_option,
    compute_l2_runs_layout,
    default_y_scale_pref,
    echart_palette,
    echart_renderer_for_points,
    format_y_scale_button_label,
    is_default_y_scale,
    normalize_y_scale_pref,
    summarize_live_osltt_shots,
    y_scale_presets_for_kind,
)
from ui.helpers import (
    build_author_filter_options,
    build_osltt_label,
    confirm_dialog,
    copy_to_clipboard,
    create_hidden_uploader,
    current_client,
    extract_stage_facet_tokens,
    fg_stages_for_case,
    fg_title,
    fmt,
    fmt_p,
    format_cap,
    has_reprojection_warp,
    is_case_measured,
    latency_source_pill,
    matches_author_filter,
    render_matching_sources_banner,
    render_pill_list,
    render_pipeline_tech_tags,
    safe_notify,
    segmented_toggle,
    short_run_label,
)
from ui.refresh_coalescer import guard_refreshable
from ui.sc_telemetry_views import (
    open_sc_series_dialog,
    render_sc_case_confounds_banner,
    render_sc_run_badges,
)
from ui.waveform_inspector import (
    render_case_waveform_pane,
    render_run_waveform_pane,
    render_waveform_flag_pills,
)
from ui.workbench_helpers import (
    DEFAULT_AUTO_LEVELS,
    OUTLINER_DIMENSION_LABELS,
    OUTLINER_GROUP_DIMENSIONS,
    WARNING_REGISTRY,
    WARNING_TIERS,
    build_case_identity_display,
    build_case_kpi_cards,
    build_consistency_layout_state,
    build_outliner_tree,
    build_pairwise_matrix,
    compute_outliner_min_width,
    compute_sibling_pill_plan,
    compute_varying_hw_profile_pills,
    count_project_active_warnings,
    extract_case_group_metric,
    filter_warnings_for_view,
    format_case_short_label,
    format_outliner_case_kpi,
    format_outliner_run_kpi,
    format_run_note_preview,
    is_empty_pipeline_case,
    map_confound_kind_to_warning_code,
    normalize_outliner_grouping,
    partition_run_metadata,
    render_pairwise_matrix_html,
    resolve_group_baseline,
    resolve_group_view_metric_spec,
)


@dataclass
class WorkbenchHandles:
    """Scoped refresh handles for an already-mounted Workbench tab."""

    project_id: int
    refresh_case_data: Callable[[set[int] | frozenset[int] | None, bool], None]
    refresh_arm_state: Callable[[int | None, int | None], None]
    focus_case: Callable[[int], None]
    refresh_detail: Callable[[], None]
    refresh_tree: Callable[[], None]
    on_osltt_live_event: Callable[[list[dict[str, Any]]], None] = lambda _evs: None


_MAX_INLINE_SAMPLES = 250


def _render_kpi_tooltip_body(
    container: Any,
    rows: Sequence[Mapping[str, Any]],
    footer: str | None = None,
) -> None:
    container.clear()
    with container:
        row_list = [r for r in (rows or ()) if isinstance(r, Mapping)]
        if row_list:
            with ui.element("div").classes("ll-kpi-tip-grid"):
                for row in row_list:
                    ui.label(str(row.get("label") or "")).classes("ll-kpi-tip-label")
                    with ui.element("div").classes("ll-kpi-tip-val-col"):
                        ui.label(str(row.get("value") or "")).classes("ll-kpi-tip-val")
                        det_txt = str(row.get("detail") or "").strip()
                        if det_txt:
                            ui.label(det_txt).classes("ll-kpi-tip-detail")
        foot_txt = str(footer or "").strip()
        if foot_txt:
            foot_cls = "ll-kpi-tip-footer" if row_list else "ll-kpi-tip-footer-only"
            ui.label(foot_txt).classes(foot_cls)


def _attach_kpi_tooltip(
    rows: Sequence[Mapping[str, Any]],
    *,
    footer: str | None = None,
) -> tuple[Any, Callable[[Sequence[Mapping[str, Any]], str | None], None]]:
    """Attach a unified, right-anchored, theme-aware 2-column tooltip to a KPI card."""
    tip_el = (
        ui.tooltip("")
        .props(
            'anchor="center right" self="center left" :offset="[10, 0]" '
            'transition-show="fade" transition-hide="fade"'
        )
        .classes("ll-kpi-tooltip")
    )
    with tip_el:
        body_box = ui.element("div").classes("w-full")
    _render_kpi_tooltip_body(body_box, rows, footer)

    def _update(new_rows: Sequence[Mapping[str, Any]], new_footer: str | None = None) -> None:
        if not getattr(body_box, "is_deleted", False):
            _render_kpi_tooltip_body(body_box, new_rows, new_footer)

    return tip_el, _update


def ensure_wb_state(
    ui_state: dict[str, Any],
    project_id: int | None,
    *,
    primary_domain: str | None = None,
) -> dict[str, Any]:
    default_metric = normalize_project_domain(primary_domain or DEFAULT_PROJECT_DOMAIN)
    wb = ui_state.setdefault(
        "wb",
        {
            "project_id": project_id,
            "group_by": "app-cap-tech",
            "group_mode": "auto",
            "custom_levels": list(DEFAULT_AUTO_LEVELS),
            "smart_collapse": True,
            "search": "",
            "author_filter": "all",
            "facets_open": False,
            "active_facets": {},
            "collapsed_groups": set(),
            "collapsed_cases": set(),
            "seen_case_ids": set(),
            "project_primary_domain": default_metric,
            "group_display_metric": default_metric,
            "group_chart_mode": "range",
            "case_chart_mode": "timeline",
            "case_display_metric": default_metric,  # "latency" | "framerate" | "frametime" | "efficiency"
            "case_fps_source": "display",           # "display" | "present"
            "case_eff_metric": "energy",            # "energy" | "power"
            "run_chart_mode": "scatter",
            "live_osltt_plot": True,
            "protocol_drawer_open": False,
            "kpi_rail_collapsed": False,
            "consistency_tab": "runs",
            "pairwise_view": "matrix",
            "pairwise_matrix_mode": "triangle",
            "pairwise_sig_only": False,
            "consistency_details_open": False,
            "sel": {"level": 1, "group_key": None, "case_id": None, "run_id": None},
        },
    )
    if wb.get("project_id") != project_id:
        wb["project_id"] = project_id
        wb["search"] = ""
        wb["author_filter"] = "all"
        wb["active_facets"] = {}
        wb["collapsed_groups"] = set()
        wb["collapsed_cases"] = set()
        wb["seen_case_ids"] = set()
        wb["project_primary_domain"] = default_metric
        wb["group_display_metric"] = default_metric
        wb["case_display_metric"] = default_metric
        wb["protocol_drawer_open"] = False
        wb["sel"] = {"level": 1, "group_key": None, "case_id": None, "run_id": None}
    elif primary_domain is not None and wb.get("project_primary_domain") != default_metric:
        wb["project_primary_domain"] = default_metric
        wb["group_display_metric"] = default_metric
        wb["case_display_metric"] = default_metric
    wb.setdefault("seen_case_ids", set())
    wb.setdefault("group_mode", "auto")
    wb.setdefault("custom_levels", list(DEFAULT_AUTO_LEVELS))
    wb.setdefault("smart_collapse", True)
    wb.setdefault("author_filter", "all")
    wb.setdefault("project_primary_domain", default_metric)
    wb.setdefault("group_display_metric", default_metric)
    wb.setdefault("case_display_metric", default_metric)
    wb.setdefault("case_fps_source", "display")
    wb.setdefault("case_eff_metric", "energy")
    wb.setdefault("run_chart_mode", "scatter")
    wb.setdefault("live_osltt_plot", True)
    wb.setdefault("protocol_drawer_open", False)
    wb.setdefault("kpi_rail_collapsed", False)
    wb.setdefault("consistency_tab", "runs")
    wb.setdefault("pairwise_view", "matrix")
    wb.setdefault("pairwise_matrix_mode", "triangle")
    wb.setdefault("pairwise_sig_only", False)
    wb.setdefault("consistency_details_open", False)
    return wb


def _ensure_overlay_prefs(ui_state: dict[str, Any]) -> dict[str, Any]:
    """Session-persistent overlay, framerate filter & per-mode Y-axis scale preferences across cases/runs."""
    prefs = ui_state.setdefault(
        "pipeline_overlay_prefs",
        {
            "selected_ids": [],
            "show_pso_stalls": True,
            "fps_window_ms": 1000,
            "show_raw_fps": False,
            "overlay_smooth_ms": 500,
            "sync_mode": "auto",
            "manual_offset_s": 0.0,
            "y_scale_frametime": default_y_scale_pref(),
            "y_scale_framerate": default_y_scale_pref(),
        },
    )
    prefs.setdefault("selected_ids", [])
    prefs.setdefault("show_pso_stalls", True)
    prefs.setdefault("fps_window_ms", 1000)
    prefs.setdefault("show_raw_fps", False)
    prefs.setdefault("overlay_smooth_ms", 500)
    prefs.setdefault("sync_mode", "auto")
    prefs.setdefault("manual_offset_s", 0.0)
    if not isinstance(prefs.get("y_scale_frametime"), dict):
        prefs["y_scale_frametime"] = default_y_scale_pref()
    if not isinstance(prefs.get("y_scale_framerate"), dict):
        prefs["y_scale_framerate"] = default_y_scale_pref()
    return prefs


def _y_scale_key_for_kind(kind: str) -> str:
    return "y_scale_frametime" if str(kind).lower() == "frametime" else "y_scale_framerate"


def _get_y_scale_pref(prefs: dict[str, Any], *, kind: str) -> dict[str, Any]:
    key = _y_scale_key_for_kind(kind)
    return normalize_y_scale_pref(prefs.get(key), kind=kind)


def _set_y_scale_pref(prefs: dict[str, Any], new_val: dict[str, Any], *, kind: str) -> dict[str, Any]:
    key = _y_scale_key_for_kind(kind)
    norm = normalize_y_scale_pref(new_val, kind=kind)
    prefs[key] = norm
    return norm


_BOTTLENECK_BADGE_CLS: dict[str, str] = {
    "positive": "ll-badge-ok",
    "warning": "ll-badge-warn",
    "info": "ll-badge-info",
    "danger": "ll-badge-danger",
    "slate": "ll-badge-slate",
    "neutral": "ll-badge-neutral",
}


def _format_sync_heuristic_tooltip(
    sync_heur: Mapping[str, Any] | None,
    *,
    case_vsync_condition: str | None = None,
) -> tuple[str, bool]:
    """Build hover tooltip text for read-only Detected Sync / Cap pill, plus mismatch flag."""
    if not isinstance(sync_heur, Mapping):
        return "", False
    ev_lines = [str(x) for x in (sync_heur.get("evidence") or ()) if str(x).strip()]
    conf = str(sync_heur.get("confidence") or "").strip().lower()
    regime = str(sync_heur.get("regime") or "").strip().lower()
    header = "Read-only heuristic observation" + (f" ({conf} confidence)" if conf else "")
    lines = [header]
    if ev_lines:
        lines.append(" · ".join(ev_lines))

    vs_case = str(case_vsync_condition or "").strip().upper()
    mismatch = False
    if conf == "high" and vs_case == "OFF" and regime in ("vsync_fifo", "vsync_mailbox"):
        lines.append("Note: case metadata says V-Sync OFF")
        mismatch = True
    return "\n".join(lines), mismatch


def _render_observed_telemetry_strip(
    *,
    graphics_api: str | None = None,
    sync_heuristic: Mapping[str, Any] | None = None,
    case_meta: Mapping[str, Any] | None = None,
    observed_display_label: str | None = None,
) -> None:
    """Render compact read-only Graphics API, Detected Sync / Cap, and unmatched-display hints."""
    g_api = str(graphics_api or "").strip()
    heur = sync_heuristic if isinstance(sync_heuristic, Mapping) else {}
    heur_regime = str(heur.get("regime") or "")
    heur_label = str(heur.get("label") or "").strip() if heur_regime in ("vsync_fifo", "vsync_mailbox", "fps_cap") else ""
    unmatched_disp = (
        isinstance(case_meta, Mapping)
        and case_meta.get("display_id") is None
        and str(case_meta.get("created_via") or "").strip().lower() == "quick_capture"
        and bool(str(observed_display_label or "").strip())
    )
    if not g_api and not heur_label and not unmatched_disp:
        return

    with ui.column().classes("w-full px-3 py-2 ll-border-b gap-1 shrink-0"):
        if g_api:
            with ui.row().classes("w-full items-center justify-between gap-2 text-[0.6875rem] flex-nowrap"):
                ui.label("Graphics API").classes("ll-text-muted shrink-0")
                ui.label(g_api).classes("ll-tag ll-tag-mono ll-tag-neutral text-[0.66rem] truncate").tooltip(
                    f"Detected Graphics API (read-only): {g_api}"
                )
        if heur_label:
            tip_txt, is_mismatch = _format_sync_heuristic_tooltip(
                heur,
                case_vsync_condition=(case_meta.get("tested_v_sync_condition") if isinstance(case_meta, Mapping) else None),
            )
            badge_cls = "ll-badge-warn" if is_mismatch else "ll-badge-info"
            with ui.row().classes("w-full items-center justify-between gap-2 text-[0.6875rem] flex-nowrap"):
                ui.label("Detected Sync / Cap").classes("ll-text-muted shrink-0")
                ui.label(heur_label).classes(
                    f"ll-badge {badge_cls} ll-num text-[0.66rem] truncate"
                ).tooltip(tip_txt)
        if unmatched_disp:
            ui.label(
                f"Unmatched display ({observed_display_label}) — assign in Edit Case or add in Library"
            ).classes("text-[0.66rem] ll-text-subtle leading-snug")


def _render_bottleneck_banner(
    bottleneck: BottleneckResult | None,
    *,
    engine_telemetry: dict[str, Any] | None = None,
) -> None:
    """Render compact Bottleneck Summary badge + optional pooled Engine Threads summary."""
    show_bn = bottleneck is not None and bottleneck.label != "Indeterminate"
    show_eng = isinstance(engine_telemetry, dict) and any(
        engine_telemetry.get(k) is not None for k in ("main_thread_ms", "render_thread_ms", "gpu_ms")
    )
    if not show_bn and not show_eng:
        return

    with ui.column().classes("w-full px-3 py-2 ll-border-b gap-1.5 shrink-0"):
        if show_bn and bottleneck is not None:
            b_cls = _BOTTLENECK_BADGE_CLS.get(bottleneck.severity, "ll-badge-neutral")
            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                ui.label("Bottleneck").classes("ll-facet-label")
                ui.label(bottleneck.badge_text).classes(
                    f"ll-badge {b_cls} ll-num font-semibold text-[0.6875rem]"
                ).tooltip(bottleneck.detail_text)
        if show_eng and engine_telemetry is not None:
            m_txt = f"{float(engine_telemetry['main_thread_ms']):.1f}" if engine_telemetry.get("main_thread_ms") is not None else "—"
            r_txt = f"{float(engine_telemetry['render_thread_ms']):.1f}" if engine_telemetry.get("render_thread_ms") is not None else "—"
            g_txt = f"{float(engine_telemetry['gpu_ms']):.1f}" if engine_telemetry.get("gpu_ms") is not None else "—"
            src_name = str(engine_telemetry.get("source") or "Engine")
            r_cnt = int(engine_telemetry.get("run_count") or 0)
            with ui.row().classes("w-full items-center justify-between gap-2 text-[0.6875rem] flex-nowrap"):
                ui.label("Engine Threads (Main / Rnd / GPU)").classes("ll-text-muted shrink-0")
                ui.label(f"{m_txt} / {r_txt} / {g_txt} ms").classes("ll-num font-semibold ll-text text-right").tooltip(
                    f"Pooled {src_name} telemetry across {r_cnt} run{'s' if r_cnt != 1 else ''}: "
                    f"Main {m_txt} ms · Render {r_txt} ms · GPU {g_txt} ms"
                )


def _fmt_hwinfo_val(val: float | None, unit: str) -> str:
    if val is None:
        return "—"
    u = str(unit or "").strip()
    if u in ("MHz", "RPM", "MB"):
        return f"{float(val):.0f}"
    if u in ("°C", "W", "%"):
        return f"{float(val):.1f}"
    return f"{float(val):.2f}"


def _fmt_clock_ghz(mhz: float | None) -> str:
    if mhz is None:
        return "—"
    v = float(mhz)
    if v >= 1000.0:
        return f"{v / 1000.0:.2f} GHz"
    return f"{round(v)} MHz"


def _render_12vhpwr_pin_widget(
    pin_summary: dict[str, Any],
    *,
    gpu_power_avg_w: float | None = None,
    gpu_power_peak_w: float | None = None,
    dark_mode: bool = True,
    compact: bool = False,
) -> None:
    """Render a tall half-width WireView Pro II-inspired 6-bar 12V-2x6 pin current + GPU power widget."""
    pins = pin_summary.get("pins") or []
    if len(pins) != 6:
        return

    p_pal = pin_current_palette(dark_mode=dark_mode)
    y_max = max(1.0, float(pin_summary.get("y_max_a") or 10.0))
    limit_a = float(pin_summary.get("limit_a") or 9.2)
    limit_pct = min(98.0, max(2.0, (limit_a / y_max) * 100.0))
    peak_a = float(pin_summary.get("peak_pin_a") or 0.0)
    peak_idx = int(pin_summary.get("peak_pin_index") or 1)
    peak_lvl = str(pin_summary.get("peak_level") or "cool")
    spread_a = float(pin_summary.get("imbalance_delta_a") or 0.0)
    spread_warn = bool(pin_summary.get("imbalance_warn"))
    conn_w = pin_summary.get("total_power_w")
    conn_max_w = pin_summary.get("total_power_max_w")
    eff_pwr_avg = gpu_power_avg_w if gpu_power_avg_w is not None else conn_w
    eff_pwr_peak = gpu_power_peak_w if gpu_power_peak_w is not None else conn_max_w
    pwr_is_gpu = gpu_power_avg_w is not None or gpu_power_peak_w is not None
    src_dev = str(pin_summary.get("source_device") or "12V-2x6")

    bar_h_px = 94 if compact else 112
    peak_clr = p_pal.get(peak_lvl, p_pal["cool"])

    with ui.column().classes("w-full h-full p-2.5 rounded ll-border gap-1.5 justify-between").style(
        "background: rgba(148, 163, 184, 0.04);"
    ):
        # Compact header row
        with ui.row().classes("w-full items-center justify-between gap-1 flex-nowrap"):
            ui.label("12V-2x6 Pin Balance").classes(
                "text-[0.64rem] font-semibold uppercase tracking-wide ll-text-muted truncate"
            )
            if peak_lvl == "danger":
                ui.label(f"≥{limit_a:.1f}A").classes(
                    "ll-badge ll-badge-danger ll-num text-[0.58rem] font-semibold shrink-0"
                )
            elif peak_lvl == "warn":
                ui.label("HIGH").classes(
                    "ll-badge ll-badge-warn ll-num text-[0.58rem] font-semibold shrink-0"
                )
            else:
                ui.label(src_dev).classes("ll-tag ll-tag-neutral ll-num text-[0.58rem] shrink-0")

        # Main split inside left half: 6 tall vertical bars + compact vertical GPU Power / Pin readout
        with ui.row().classes("w-full items-stretch gap-2.5 flex-nowrap"):
            with ui.column().classes("flex-1 min-w-0 gap-1"):
                with ui.row().classes("w-full items-stretch gap-1 flex-nowrap"):
                    with ui.column().classes(
                        "justify-between items-end shrink-0 ll-num text-[0.56rem] ll-text-subtle leading-none select-none"
                    ).style(f"height: {bar_h_px}px; width: 1.5rem;"):
                        ui.label(f"{y_max:g}A")
                        ui.label("0A")

                    with ui.element("div").classes("flex-1 min-w-0 relative").style(f"height: {bar_h_px}px;"):
                        with ui.element("div").style(
                            f"position: absolute; left: 0; right: 0; bottom: {limit_pct:.2f}%; "
                            f"border-top: 1px dashed {p_pal['limit']}; pointer-events: none; z-index: 4;"
                        ):
                            ui.label(f"{limit_a:.1f}A").classes("ll-num select-none").style(
                                f"position: absolute; right: 0; top: -10px; font-size: 0.52rem; "
                                f"line-height: 1; color: {p_pal['limit']}; font-weight: 600;"
                            )

                        with ui.row().classes("w-full h-full items-end gap-1.5 flex-nowrap relative").style("z-index: 2;"):
                            for p in pins:
                                avg_a = float(p["avg_a"])
                                max_a = float(p["max_a"])
                                bar_clr = p_pal.get(str(p.get("level") or "cool"), p_pal["cool"])
                                avg_pct = min(100.0, max(0.0, (avg_a / y_max) * 100.0))
                                max_pct = min(100.0, max(avg_pct, (max_a / y_max) * 100.0))
                                tip_parts = [f"Pin {p['pin']}: Avg {avg_a:.2f} A / Max {max_a:.2f} A"]
                                if p.get("voltage_v") is not None:
                                    tip_parts.append(f"{float(p['voltage_v']):.2f} V")
                                if p.get("power_w") is not None:
                                    tip_parts.append(f"{float(p['power_w']):.1f} W")
                                tip_txt = " · ".join(tip_parts)

                                with ui.element("div").classes("flex-1 h-full relative rounded-sm cursor-default").style(
                                    f"background: {p_pal['track']};"
                                ).tooltip(tip_txt):
                                    if max_pct - avg_pct > 0.8:
                                        ui.element("div").style(
                                            f"position: absolute; left: 1px; right: 1px; "
                                            f"bottom: {avg_pct:.2f}%; height: {max_pct - avg_pct:.2f}%; "
                                            f"background: {bar_clr}; opacity: 0.24; border-radius: 1px 1px 0 0;"
                                        )
                                    if avg_pct > 0.0:
                                        ui.element("div").style(
                                            f"position: absolute; left: 1px; right: 1px; bottom: 0; "
                                            f"height: {max(2.0, avg_pct):.2f}%; background: {bar_clr}; "
                                            f"border-radius: 2px 2px 0 0; opacity: 0.92;"
                                        )
                                    tick_clr = bar_clr if p.get("level") in ("warn", "danger") else p_pal["peak_tick"]
                                    ui.element("div").style(
                                        f"position: absolute; left: 0; right: 0; "
                                        f"bottom: min(calc(100% - 2px), {max_pct:.2f}%); height: 2px; "
                                        f"background: {tick_clr}; border-radius: 1px; z-index: 3;"
                                    )

                with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                    ui.element("div").classes("shrink-0").style("width: 1.5rem;")
                    with ui.row().classes("flex-1 min-w-0 items-center gap-1.5 flex-nowrap"):
                        for p in pins:
                            with ui.column().classes("flex-1 items-center gap-0 leading-tight"):
                                ui.label(p["short_label"]).classes("ll-num text-[0.58rem] font-semibold ll-text")
                                ui.label(f"{float(p['avg_a']):.1f}").classes("ll-num text-[0.54rem] ll-text-subtle")

            # Compact vertical readout right next to the 6 bars: GPU Power Avg/Peak + Peak Pin + Spread
            with ui.column().classes("shrink-0 justify-between gap-1.5 pl-2.5 ll-border-l ll-num").style("min-width: 5.2rem;"):
                if eff_pwr_avg is not None or eff_pwr_peak is not None:
                    pwr_lbl = "GPU PWR" if pwr_is_gpu else "CONN PWR"
                    tip_bits = []
                    if eff_pwr_avg is not None:
                        tip_bits.append(f"Avg {float(eff_pwr_avg):.1f} W")
                    if eff_pwr_peak is not None:
                        tip_bits.append(f"Peak {float(eff_pwr_peak):.1f} W")
                    if pwr_is_gpu and conn_w is not None:
                        tip_bits.append(f"12VHPWR Conn {float(conn_w):.1f} W")
                    pwr_tip = f"{'GPU Power' if pwr_is_gpu else 'Connector Power'}: " + " · ".join(tip_bits)
                    with ui.column().classes("gap-0.5 leading-tight").tooltip(pwr_tip):
                        ui.label(f"{pwr_lbl} AVG").classes("text-[0.52rem] ll-text-subtle")
                        ui.label(
                            f"{float(eff_pwr_avg):.1f} W" if eff_pwr_avg is not None else "—"
                        ).classes("text-xs font-semibold ll-text")
                    if eff_pwr_peak is not None:
                        with ui.column().classes("gap-0.5 leading-tight").tooltip(pwr_tip):
                            ui.label(f"{pwr_lbl} PEAK").classes("text-[0.52rem] ll-text-subtle")
                            ui.label(f"{float(eff_pwr_peak):.1f} W").classes("text-xs font-semibold ll-text-muted")

                with ui.column().classes("gap-0.5 leading-tight").tooltip(
                    f"Highest peak load on Pin {peak_idx}: {peak_a:.2f} A (limit {limit_a:.1f} A)"
                ):
                    ui.label(f"PEAK P{peak_idx}").classes("text-[0.52rem] ll-text-subtle")
                    ui.label(f"{peak_a:.1f} A").classes("text-xs font-semibold").style(f"color: {peak_clr};")

                spread_cls = "text-xs font-semibold ll-text-warning" if spread_warn else "text-xs font-semibold ll-text"
                with ui.column().classes("gap-0.5 leading-tight").tooltip(
                    f"Pin-to-pin avg current spread (max − min): Δ {spread_a:.2f} A"
                    + (" · Elevated imbalance (≥ 1.5 A)" if spread_warn else "")
                ):
                    ui.label("SPREAD").classes("text-[0.52rem] ll-text-subtle")
                    ui.label(f"Δ {spread_a:.1f} A").classes(spread_cls)


def _render_telemetry_lower_5050_row(
    *,
    hwinfo_summary: dict[str, Any] | None,
    hw_telemetry: dict[str, Any] | None = None,
    engine_telemetry: dict[str, Any] | None = None,
    sc_run_meta: dict[str, Any] | None = None,
    sc_run_id: int | None = None,
    has_sys_info: bool = False,
    on_open_sys_drawer: Callable[[], None],
    dark_mode: bool = True,
    ui_density: str = "comfortable",
    compact: bool = False,
) -> None:
    """Bottom 50/50 split row inside L2 & L3 telemetry cards: Left 12V-2x6 pins + GPU power, Right Health & Engine card."""
    pin_summary = extract_12vhpwr_pin_summary(hwinfo_summary)
    hk = extract_promoted_hwinfo_kpis(hwinfo_summary)
    limits = summarize_hwinfo_limits(hwinfo_summary)

    has_pins = pin_summary is not None
    has_eng_l2 = isinstance(engine_telemetry, dict) and any(
        engine_telemetry.get(k) is not None
        for k in ("main_thread_ms", "render_thread_ms", "gpu_ms", "server_fps_avg", "ping_ms_avg")
    )
    has_sc_l3 = isinstance(sc_run_meta, dict)
    has_engine = has_eng_l2 or has_sc_l3
    has_health = bool(limits["has_flags"])

    # Skip lower row entirely when there are no 12V-2x6 pins, limit flags, or engine telemetry
    if not has_pins and not has_health and not has_engine:
        return

    gpu_pwr_avg = hk["gpu_power_w"]
    if gpu_pwr_avg is None and isinstance(hw_telemetry, dict) and hw_telemetry.get("avg_gpu_power_w") is not None:
        gpu_pwr_avg = float(hw_telemetry["avg_gpu_power_w"])
    gpu_pwr_peak = hk["gpu_power_max_w"]

    # Normalize L2 pooled vs L3 single-run engine telemetry into one structured readout
    eng_mt: float | None = None
    eng_rt: float | None = None
    eng_gt: float | None = None
    eng_sfps_avg: float | None = None
    eng_sfps_min: float | None = None
    eng_ping_avg: float | None = None
    eng_ping_max: float | None = None
    eng_loc: str | None = None
    eng_shard: str | None = None
    eng_badge: str | None = None

    if isinstance(sc_run_meta, dict):
        eng_mt = sc_run_meta.get("sc_main_thread_ms_avg")
        eng_rt = sc_run_meta.get("sc_render_thread_ms_avg")
        eng_gt = sc_run_meta.get("sc_gpu_ms_avg")
        eng_sfps_avg = sc_run_meta.get("server_fps_avg")
        eng_sfps_min = sc_run_meta.get("server_fps_min")
        eng_ping_avg = sc_run_meta.get("ping_ms_avg")
        eng_ping_max = sc_run_meta.get("ping_ms_max")
        eng_loc = _sc_leaf_location(sc_run_meta.get("location_hierarchy"))
        eng_shard = _sc_short_shard(sc_run_meta.get("shard_id"), sc_run_meta.get("shard_name"), max_len=14)
        eng_badge = "STAR CITIZEN"
    elif has_eng_l2 and isinstance(engine_telemetry, dict):
        eng_mt = engine_telemetry.get("main_thread_ms")
        eng_rt = engine_telemetry.get("render_thread_ms")
        eng_gt = engine_telemetry.get("gpu_ms")
        eng_sfps_avg = engine_telemetry.get("server_fps_avg")
        eng_sfps_min = engine_telemetry.get("server_fps_min")
        eng_ping_avg = engine_telemetry.get("ping_ms_avg")
        eng_ping_max = engine_telemetry.get("ping_ms_max")
        raw_loc = engine_telemetry.get("location_hierarchy")
        if raw_loc:
            eng_loc = _sc_leaf_location(raw_loc) or str(raw_loc)
        eng_shard = _sc_short_shard(engine_telemetry.get("shard_id"), engine_telemetry.get("shard_name"), max_len=14)
        src_name = str(engine_telemetry.get("source") or "Engine").upper()
        r_cnt = int(engine_telemetry.get("run_count") or 0)
        eng_badge = f"{src_name} {r_cnt}R" if r_cnt > 0 else src_name

    with ui.row().classes("w-full items-stretch gap-2.5 px-2.5 py-2 ll-border-t flex-nowrap shrink-0"):
        # Left Half (~54%): Tall Compact 12V-2x6 Pin Balance + GPU Power Widget (only when 6 pin currents exist)
        if has_pins and pin_summary is not None:
            with ui.element("div").style("flex: 1 1 54%; min-width: 0;"):
                _render_12vhpwr_pin_widget(
                    pin_summary,
                    gpu_power_avg_w=gpu_pwr_avg,
                    gpu_power_peak_w=gpu_pwr_peak,
                    dark_mode=dark_mode,
                    compact=compact,
                )

        # Right Half (~46%, or full width when no 6-pin data exists): Health & Engine Telemetry boxed card
        if has_health or has_engine:
            card_title = "Health & Engine Telemetry" if has_engine else "Health & Limits"
            with ui.element("div").style(
                "flex: 1 1 46%; min-width: 0;" if has_pins else "flex: 1 1 100%; min-width: 0;"
            ):
                with ui.column().classes("w-full h-full p-2.5 rounded ll-border gap-2 justify-between").style(
                    "background: rgba(148, 163, 184, 0.04);"
                ):
                    with ui.column().classes("w-full gap-2 min-w-0"):
                        # Header row matching 12V-2X6 PIN BALANCE card
                        with ui.row().classes("w-full items-center justify-between gap-1.5 flex-nowrap"):
                            ui.label(card_title).classes(
                                "text-[0.64rem] font-semibold uppercase tracking-wide ll-text-muted truncate"
                            )
                            if eng_badge:
                                ui.label(eng_badge).classes(
                                    "ll-tag ll-tag-neutral ll-num text-[0.58rem] shrink-0"
                                )

                        # 1. Limits status box: amber ONLY for thermal limits, crisp neutral white for routine limits
                        if limits["has_flags"]:
                            tripped_short = limits["tripped_short"]
                            tripped_raw = limits["tripped_raw"]
                            if tripped_short:
                                tip_txt = "Active HWiNFO limit flags: " + ", ".join(tripped_raw)
                                if limits["has_thermal"]:
                                    with ui.row().classes(
                                        "w-full items-center gap-1.5 px-2 py-1.5 rounded ll-callout-warn flex-nowrap"
                                    ).tooltip(tip_txt):
                                        ui.icon("warning_amber", size="14px").classes("ll-text-warning shrink-0")
                                        ui.label(limits["text"]).classes(
                                            "text-xs font-semibold ll-text-warning truncate"
                                        )
                                else:
                                    with ui.row().classes(
                                        "w-full items-baseline gap-1.5 px-2 py-1.5 rounded ll-border text-xs flex-wrap"
                                    ).style("background: rgba(148, 163, 184, 0.06);").tooltip(tip_txt):
                                        ui.label("Limits :").classes("ll-text-muted font-medium shrink-0")
                                        ui.label(", ".join(tripped_short)).classes("ll-text font-semibold")
                            else:
                                with ui.row().classes(
                                    "w-full items-baseline gap-1.5 px-2 py-1.5 rounded ll-border text-xs flex-nowrap"
                                ).style("background: rgba(148, 163, 184, 0.04);").tooltip(
                                    f"Verified {limits['flag_count']} HWiNFO limit/throttle flags — none tripped"
                                ):
                                    ui.label("Limits :").classes("ll-text-muted font-medium shrink-0")
                                    ui.label("None").classes("ll-text-subtle font-medium")

                        # 2. Structured key-value Engine Telemetry rows
                        if has_engine:
                            with ui.column().classes("w-full gap-1.5 pt-0.5"):
                                if any(v is not None for v in (eng_mt, eng_rt, eng_gt)):
                                    m_s = f"{float(eng_mt):.1f}" if eng_mt is not None else "—"
                                    r_s = f"{float(eng_rt):.1f}" if eng_rt is not None else "—"
                                    g_s = f"{float(eng_gt):.1f}" if eng_gt is not None else "—"
                                    with ui.row().classes("w-full items-baseline justify-between gap-2 flex-nowrap").tooltip(
                                        "Engine Main Thread / Render Thread / GPU frame times"
                                    ):
                                        ui.label("SC MAIN / RND / GPU").classes(
                                            "text-[0.62rem] uppercase tracking-wide ll-text-muted shrink-0"
                                        )
                                        ui.label(f"{m_s} / {r_s} / {g_s} ms").classes(
                                            "ll-num text-xs font-semibold ll-text truncate"
                                        )

                                if eng_sfps_avg is not None:
                                    sfps_txt = f"{float(eng_sfps_avg):.1f}"
                                    if eng_sfps_min is not None:
                                        sfps_txt += f" (min {float(eng_sfps_min):.1f})"
                                    with ui.row().classes("w-full items-baseline justify-between gap-2 flex-nowrap"):
                                        ui.label("SERVER FPS").classes(
                                            "text-[0.62rem] uppercase tracking-wide ll-text-muted shrink-0"
                                        )
                                        ui.label(sfps_txt).classes("ll-num text-xs font-semibold ll-text truncate")

                                if eng_ping_avg is not None:
                                    ping_tip = (
                                        f"Avg {float(eng_ping_avg):.0f} ms · Max {float(eng_ping_max):.0f} ms"
                                        if eng_ping_max is not None
                                        else f"Avg {float(eng_ping_avg):.0f} ms"
                                    )
                                    with ui.row().classes("w-full items-baseline justify-between gap-2 flex-nowrap").tooltip(
                                        ping_tip
                                    ):
                                        ui.label("PING").classes(
                                            "text-[0.62rem] uppercase tracking-wide ll-text-muted shrink-0"
                                        )
                                        ui.label(f"{float(eng_ping_avg):.0f} ms").classes(
                                            "ll-num text-xs font-semibold ll-text truncate"
                                        )

                                if eng_loc or eng_shard:
                                    loc_val = eng_loc or eng_shard or ""
                                    loc_lbl = "LOCATION" if eng_loc else "SHARD"
                                    loc_tip = f"{eng_loc} · {eng_shard}" if (eng_loc and eng_shard) else loc_val
                                    with ui.row().classes("w-full items-baseline justify-between gap-2 flex-nowrap").tooltip(
                                        loc_tip
                                    ):
                                        ui.label(loc_lbl).classes(
                                            "text-[0.62rem] uppercase tracking-wide ll-text-muted shrink-0"
                                        )
                                        ui.label(loc_val).classes("ll-num text-xs font-medium ll-text-muted truncate")

                    # 3. Optional SC Timeline shortcut on Level 3
                    if isinstance(sc_run_meta, dict) and sc_run_id is not None:
                        with ui.row().classes("w-full items-center justify-end pt-0.5"):
                            ui.button(
                                "SC Timeline",
                                icon="timeline",
                                color=None,
                                on_click=lambda rid=int(sc_run_id): open_sc_series_dialog(
                                    rid, dark_mode=dark_mode, ui_density=ui_density
                                ),
                            ).props("dense flat no-caps").classes("ll-btn-ghost text-[0.6875rem] px-1.5")


def _render_overlays_menu_button(
    prefs: dict[str, Any],
    available_channels: list[OverlayChannel],
    *,
    is_fps_view: bool,
    on_changed: Callable[[], None],
    sync_status_ref: dict[str, Any] | None = None,
    pso_stall_count: int = 0,
) -> None:
    """Compact `Overlays ▾` toolbar popover shared by Workbench L2 and L3."""
    avail_ids = {ch.id for ch in available_channels}
    raw_sel_ids: list[str] = [str(x) for x in (prefs.get("selected_ids") or ()) if x]
    sel_ids, active_strip_units = enforce_strip_unit_cap(
        available_channels, raw_sel_ids, max_units=MAX_STRIP_UNITS
    )
    sel_set = set(sel_ids)
    pso_markers_active = (not is_fps_view) and int(pso_stall_count or 0) > 0 and bool(prefs.get("show_pso_stalls", True))
    active_cnt = sum(1 for cid in sel_ids if cid in avail_ids) + (1 if pso_markers_active else 0)

    pm_channels = [ch for ch in available_channels if ch.group == "PresentMon Pipeline"]
    strip_channels = [ch for ch in available_channels if ch.render_target == "strip"]
    extra_groups: dict[str, list[OverlayChannel]] = {}
    for ch in available_channels:
        if ch.group != "PresentMon Pipeline" and ch.render_target != "strip":
            extra_groups.setdefault(ch.group, []).append(ch)
    has_hf = any(ch.is_high_frequency for ch in available_channels)
    has_time_sync = any(ch.supports_time_sync for ch in available_channels)
    active_strip_cnt = sum(1 for ch in strip_channels if ch.id in sel_set)

    btn_lbl = f"Overlays ({active_cnt})" if active_cnt > 0 else "Overlays"
    btn_cls = "ll-btn-primary text-xs px-2.5" if active_cnt > 0 else "ll-btn-secondary text-xs px-2.5"

    with ui.button(btn_lbl, icon="layers", color=None).props(
        "dense no-caps icon-right=arrow_drop_down"
    ).classes(btn_cls).tooltip("Configure Framerate smoothing filter, pipeline overlays, and HWiNFO hardware strip"):
        with ui.menu().classes("p-3 gap-2.5").style("min-width: 18.5rem; max-width: 24rem;"):
            if is_fps_view:
                ui.label("Framerate Filter").classes("ll-section-label")
                cur_win = int(prefs.get("fps_window_ms", 1000))
                win_opts = {250: "250 ms", 500: "500 ms", 1000: "1000 ms", 0: "Raw"}

                def _set_fps_win(e: Any) -> None:
                    val = int(e.value if e.value is not None else 1000)
                    if prefs.get("fps_window_ms") != val:
                        prefs["fps_window_ms"] = val
                        on_changed()

                ui.select(
                    win_opts,
                    value=cur_win if cur_win in win_opts else 1000,
                    label="Harmonic Window",
                    on_change=_set_fps_win,
                ).props("dense outlined options-dense").classes("w-full text-xs")

                def _set_raw_fps(e: Any) -> None:
                    val = bool(e.value)
                    if bool(prefs.get("show_raw_fps")) != val:
                        prefs["show_raw_fps"] = val
                        on_changed()

                raw_sw = ui.switch(
                    "Show raw trace underneath",
                    value=bool(prefs.get("show_raw_fps", False)),
                    on_change=_set_raw_fps,
                ).props("dense").classes("text-xs ll-text")
                if cur_win == 0:
                    raw_sw.disable()
                ui.separator().classes("my-1")

            ui.label("PresentMon Pipeline").classes("ll-section-label")
            if pm_channels:
                for ch in pm_channels:
                    def _toggle_ch(e: Any, ch_id: str = ch.id) -> None:
                        cur = [str(x) for x in (prefs.get("selected_ids") or ()) if x]
                        if bool(e.value):
                            if ch_id not in cur:
                                cur.append(ch_id)
                        else:
                            cur = [x for x in cur if x != ch_id]
                        prefs["selected_ids"] = cur
                        on_changed()

                    with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                        ui.element("span").classes("ll-dot shrink-0").style(f"background-color: {ch.color};")
                        ui.checkbox(ch.label, value=(ch.id in sel_set), on_change=_toggle_ch).props("dense").classes(
                            "text-xs ll-text"
                        )
            else:
                ui.label("No per-frame PM pipeline columns in this capture.").classes(
                    "text-[0.6875rem] ll-text-subtle"
                )

            if (not is_fps_view) and int(pso_stall_count or 0) > 0:
                ui.separator().classes("my-1")
                ui.label("Frame Stall Markers").classes("ll-section-label")

                def _toggle_pso_stalls(e: Any) -> None:
                    val = bool(e.value)
                    if bool(prefs.get("show_pso_stalls", True)) != val:
                        prefs["show_pso_stalls"] = val
                        on_changed()

                with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                    ui.element("span").classes("ll-dot shrink-0").style(
                        f"background-color: {PIPELINE_OVERLAY_COLORS.get('pso.stall', '#F59E0B')};"
                    )
                    ui.checkbox(
                        f"PSO Stalls ({int(pso_stall_count)})",
                        value=bool(prefs.get("show_pso_stalls", True)),
                        on_change=_toggle_pso_stalls,
                    ).props("dense").classes("text-xs ll-text")

            for grp_name, grp_channels in extra_groups.items():
                ui.separator().classes("my-1")
                ui.label(grp_name).classes("ll-section-label")
                for ch in grp_channels:
                    def _toggle_eng(e: Any, ch_id: str = ch.id) -> None:
                        cur = [str(x) for x in (prefs.get("selected_ids") or ()) if x]
                        if bool(e.value):
                            if ch_id not in cur:
                                cur.append(ch_id)
                        else:
                            cur = [x for x in cur if x != ch_id]
                        prefs["selected_ids"] = cur
                        on_changed()

                    with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                        ui.element("span").classes("ll-dot shrink-0").style(f"background-color: {ch.color};")
                        ui.checkbox(ch.label, value=(ch.id in sel_set), on_change=_toggle_eng).props("dense").classes(
                            "text-xs ll-text"
                        )

            if strip_channels:
                ui.separator().classes("my-1")
                with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                    ui.label(HWINFO_OVERLAY_GROUP).classes("ll-section-label")
                    if active_strip_cnt > 0:
                        strip_id_set = {ch.id for ch in strip_channels}

                        def _clear_strip() -> None:
                            cur = [str(x) for x in (prefs.get("selected_ids") or ()) if x]
                            prefs["selected_ids"] = [x for x in cur if x not in strip_id_set]
                            on_changed()

                        ui.button("Clear Strip", color=None, on_click=_clear_strip).props(
                            "flat dense no-caps"
                        ).classes("ll-btn-ghost text-[0.6875rem] px-1.5 py-0")

                if active_strip_units:
                    ui.label(
                        f"Strip axes ({len(active_strip_units)}/{MAX_STRIP_UNITS}): "
                        + " · ".join(active_strip_units)
                    ).classes("text-[0.65rem] ll-num ll-text-subtle")

                with ui.column().classes("w-full gap-1 max-h-52 overflow-y-auto pr-1"):
                    for ch in strip_channels:
                        u_tok = strip_channel_unit(ch)
                        is_checked = ch.id in sel_set
                        blocked_by_cap = (
                            (not is_checked)
                            and (len(active_strip_units) >= MAX_STRIP_UNITS)
                            and (u_tok not in active_strip_units)
                        )

                        def _toggle_strip(e: Any, ch_id: str = ch.id) -> None:
                            cur = [str(x) for x in (prefs.get("selected_ids") or ()) if x]
                            if bool(e.value):
                                if ch_id not in cur:
                                    cur.append(ch_id)
                                capped, _u = enforce_strip_unit_cap(
                                    available_channels, cur, max_units=MAX_STRIP_UNITS
                                )
                                if ch_id not in capped:
                                    ui.notify(
                                        "Max 2 units on telemetry strip — uncheck a unit to switch",
                                        type="warning",
                                    )
                                    return
                                cur = capped
                            else:
                                cur = [x for x in cur if x != ch_id]
                            prefs["selected_ids"] = cur
                            on_changed()

                        row_w = ui.row().classes("w-full items-center justify-between gap-1.5 flex-nowrap")
                        if blocked_by_cap:
                            row_w.tooltip("Max 2 units on telemetry strip — uncheck a unit to switch")
                        elif ch.sensor_group:
                            row_w.tooltip(f"{ch.sensor_group} · {ch.label}")
                        with row_w:
                            with ui.row().classes("items-center gap-1.5 min-w-0 flex-1 flex-nowrap"):
                                ui.element("span").classes("ll-dot shrink-0").style(f"background-color: {ch.color};")
                                chk = ui.checkbox(
                                    ch.label,
                                    value=is_checked,
                                    on_change=_toggle_strip,
                                ).props("dense").classes("text-xs ll-text")
                                if blocked_by_cap:
                                    chk.disable()
                            unit_badge = "Flag" if ch.is_flag else (ch.unit or "")
                            if unit_badge:
                                ui.label(unit_badge).classes("ll-tag ll-tag-neutral ll-num text-[0.625rem] shrink-0")

            if has_hf:
                ui.separator().classes("my-1")
                ui.label("Overlay Smoothing (PM)").classes("ll-section-label")
                cur_ov_win = int(prefs.get("overlay_smooth_ms", 500))
                ov_opts = {0: "Raw", 500: "500 ms", 1000: "1000 ms"}

                def _set_ov_win(e: Any) -> None:
                    val = int(e.value if e.value is not None else 500)
                    if prefs.get("overlay_smooth_ms") != val:
                        prefs["overlay_smooth_ms"] = val
                        on_changed()

                ui.select(
                    ov_opts,
                    value=cur_ov_win if cur_ov_win in ov_opts else 500,
                    on_change=_set_ov_win,
                ).props("dense outlined options-dense").classes("w-full text-xs")
                ui.label("1 Hz engine telemetry stays unsmoothed.").classes("text-[0.65rem] ll-text-subtle")

            if has_time_sync:
                ui.separator().classes("my-1")
                ui.label("Telemetry Time Sync").classes("ll-section-label")
                cur_sync_mode = str(prefs.get("sync_mode") or "auto")
                sync_opts = {"auto": "Auto", "manual": "Manual", "raw": "Raw (0.0s)"}
                if cur_sync_mode not in sync_opts:
                    cur_sync_mode = "auto"

                def _set_sync_mode(e: Any) -> None:
                    val = str(e.value or "auto")
                    if val not in sync_opts:
                        val = "auto"
                    if prefs.get("sync_mode") != val:
                        prefs["sync_mode"] = val
                        on_changed()

                ui.select(
                    sync_opts,
                    value=cur_sync_mode,
                    on_change=_set_sync_mode,
                ).props("dense outlined options-dense").classes("w-full text-xs")

                if cur_sync_mode == "manual":
                    cur_manual = round(max(-4.0, min(4.0, float(prefs.get("manual_offset_s") or 0.0))), 1)

                    def _apply_manual_offset(new_val: float) -> None:
                        clamped = round(max(-4.0, min(4.0, float(new_val))), 1)
                        if clamped == 0.0:
                            clamped = 0.0
                        if abs(float(prefs.get("manual_offset_s") or 0.0) - clamped) >= 1e-6:
                            prefs["manual_offset_s"] = clamped
                            on_changed()

                    with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                        ui.button(
                            "−0.1",
                            color=None,
                            on_click=lambda: _apply_manual_offset(float(prefs.get("manual_offset_s") or 0.0) - 0.1),
                        ).props("dense flat no-caps").classes("ll-btn-secondary text-[0.6875rem] px-1.5 ll-num")
                        ui.number(
                            value=cur_manual,
                            min=-4.0,
                            max=4.0,
                            step=0.1,
                            format="%.1f",
                            suffix="s",
                            on_change=lambda e: _apply_manual_offset(float(e.value)) if e.value is not None else None,
                        ).props("dense outlined").classes("flex-1 text-xs ll-num")
                        ui.button(
                            "+0.1",
                            color=None,
                            on_click=lambda: _apply_manual_offset(float(prefs.get("manual_offset_s") or 0.0) + 0.1),
                        ).props("dense flat no-caps").classes("ll-btn-secondary text-[0.6875rem] px-1.5 ll-num")

                    s_el = ui.slider(min=-4.0, max=4.0, step=0.1, value=cur_manual).props("dense").classes("w-full px-1")
                    s_el.on("change", lambda e: _apply_manual_offset(float(e.args)) if e.args is not None else None)

                default_sync_txt = (
                    "Raw timestamps (0.0 s)"
                    if cur_sync_mode == "raw"
                    else (
                        f"Manual offset: {float(prefs.get('manual_offset_s') or 0.0):+.1f} s"
                        if cur_sync_mode == "manual"
                        else "Auto-align ready (enable an engine overlay)"
                    )
                )
                sync_lbl = ui.label(default_sync_txt).classes("text-[0.65rem] ll-num ll-text-subtle leading-tight")
                if sync_status_ref is not None:
                    sync_status_ref["label"] = sync_lbl


_Y_SCALE_DYNAMIC_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("auto", "Auto (Core)", "Anchor to main PresentMon distribution"),
    ("fit_all", "Fit All (Incl. Overlays)", "Expand to fit active overlays"),
    ("full_raw", "Full Fit (Raw)", "Include every raw spike"),
)


def _render_y_axis_menu_button(
    prefs: dict[str, Any],
    *,
    kind: str,
    on_changed: Callable[[], None],
) -> None:
    """Compact `Y: Auto ▾` toolbar popover for primary-pane Y-axis scaling on L2 & L3 timelines."""
    is_ft = str(kind).lower() == "frametime"
    unit_lbl = "ms" if is_ft else "FPS"
    presets = y_scale_presets_for_kind(kind)

    safe_y_pill: dict[str, Callable[[], None]] = {}

    @ui.refreshable
    def _y_axis_pill() -> None:
        cur_pref = _get_y_scale_pref(prefs, kind=kind)
        cur_mode = cur_pref["mode"]
        is_def = is_default_y_scale(cur_pref, kind=kind)
        btn_lbl = format_y_scale_button_label(cur_pref, kind=kind)
        btn_cls = "ll-btn-secondary text-xs px-2.5 ll-num" if is_def else "ll-btn-primary text-xs px-2.5 ll-num"

        def _commit(new_pref: dict[str, Any]) -> None:
            _set_y_scale_pref(prefs, new_pref, kind=kind)
            on_changed()
            if "fn" in safe_y_pill:
                safe_y_pill["fn"]()

        with ui.button(btn_lbl, icon="unfold_more", color=None).props(
            "dense no-caps icon-right=arrow_drop_down"
        ).classes(btn_cls).tooltip(
            f"Primary {unit_lbl} Y-axis scaling (independent per Frametime / Framerate view; leaves HWiNFO strip auto-scaled)"
        ):
            with ui.menu().classes("p-3 gap-2").style("min-width: 18rem; max-width: 21.5rem;"):
                ui.label(f"Y-Axis Scale ({unit_lbl})").classes("ll-section-label")

                # 1. Dynamic Modes (instant apply on click)
                with ui.column().classes("w-full gap-1"):
                    for mode_key, mode_title, mode_desc in _Y_SCALE_DYNAMIC_OPTIONS:
                        is_sel = cur_mode == mode_key
                        row_cls = (
                            "w-full items-start gap-2 px-2 py-1.5 rounded cursor-pointer flex-nowrap ll-border"
                            if is_sel
                            else "w-full items-start gap-2 px-2 py-1.5 rounded cursor-pointer flex-nowrap"
                        )
                        row_style = "background: rgba(59, 130, 246, 0.12);" if is_sel else ""
                        with ui.row().classes(row_cls).style(row_style).on(
                            "click",
                            lambda _e, mk=mode_key: _commit(
                                {"mode": mk, "min": None, "max": None, "preset": None}
                            ),
                        ):
                            ui.icon(
                                "radio_button_checked" if is_sel else "radio_button_unchecked",
                                size="15px",
                            ).classes("ll-text-info mt-0.5 shrink-0" if is_sel else "ll-text-subtle mt-0.5 shrink-0")
                            with ui.column().classes("gap-0 min-w-0 leading-tight"):
                                ui.label(mode_title).classes(
                                    "text-xs font-semibold ll-text" if is_sel else "text-xs font-medium ll-text"
                                )
                                ui.label(mode_desc).classes("text-[0.65rem] ll-text-subtle")

                ui.separator().classes("my-0.5")

                # 2. Mode-Aware Fixed Presets (instant apply on click)
                ui.label(f"Presets ({unit_lbl})").classes("ll-section-label")
                with ui.element("div").classes("w-full grid grid-cols-3 gap-1.5"):
                    for _lo, hi in presets:
                        is_preset_sel = (
                            cur_mode == "preset"
                            and cur_pref.get("preset") is not None
                            and abs(float(cur_pref["preset"]) - float(hi)) < 1e-6
                        )
                        chip_lbl = f"0–{int(hi)}"
                        chip_cls = (
                            "ll-btn-primary text-[0.6875rem] ll-num px-1.5"
                            if is_preset_sel
                            else "ll-btn-secondary text-[0.6875rem] ll-num px-1.5"
                        )
                        ui.button(
                            chip_lbl,
                            color=None,
                            on_click=lambda h=float(hi): _commit(
                                {"mode": "preset", "min": 0.0, "max": h, "preset": h}
                            ),
                        ).props("dense no-caps").classes(chip_cls)

                ui.separator().classes("my-0.5")

                # 3. Custom Range (Min / Max + Apply / Reset)
                ui.label(f"Custom Range ({unit_lbl})").classes("ll-section-label")
                init_min = cur_pref.get("min") if cur_mode == "custom" else None
                init_max = cur_pref.get("max") if cur_mode == "custom" else None
                err_lbl_ref: dict[str, Any] = {"el": None}

                with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                    min_inp = ui.number(
                        label="Min",
                        placeholder="Auto",
                        value=init_min,
                        min=0,
                    ).props("dense outlined clearable").classes("flex-1 text-xs ll-num")
                    max_inp = ui.number(
                        label="Max",
                        placeholder="Auto",
                        value=init_max,
                        min=0,
                    ).props("dense outlined clearable").classes("flex-1 text-xs ll-num")

                err_lbl = ui.label("").classes("text-[0.65rem] ll-text-warning leading-tight")
                err_lbl.set_visibility(False)
                err_lbl_ref["el"] = err_lbl

                def _apply_custom() -> None:
                    raw_lo = min_inp.value
                    raw_hi = max_inp.value
                    c_lo: float | None = None
                    c_hi: float | None = None
                    if raw_lo is not None and str(raw_lo).strip() != "":
                        try:
                            c_lo = float(raw_lo)
                        except (TypeError, ValueError):
                            c_lo = None
                    if raw_hi is not None and str(raw_hi).strip() != "":
                        try:
                            c_hi = float(raw_hi)
                        except (TypeError, ValueError):
                            c_hi = None

                    if c_lo is None and c_hi is None:
                        _commit(default_y_scale_pref())
                        return
                    if c_lo is not None and (not math.isfinite(c_lo) or c_lo < 0.0):
                        msg = "Min must be ≥ 0."
                        err_lbl_ref["el"].set_text(msg)
                        err_lbl_ref["el"].set_visibility(True)
                        ui.notify(msg, type="warning")
                        return
                    if c_hi is not None and (not math.isfinite(c_hi) or c_hi <= 0.0):
                        msg = "Max must be > 0."
                        err_lbl_ref["el"].set_text(msg)
                        err_lbl_ref["el"].set_visibility(True)
                        ui.notify(msg, type="warning")
                        return
                    if c_lo is not None and c_hi is not None and c_lo >= c_hi:
                        msg = "Min must be less than Max."
                        err_lbl_ref["el"].set_text(msg)
                        err_lbl_ref["el"].set_visibility(True)
                        ui.notify(msg, type="warning")
                        return

                    err_lbl_ref["el"].set_visibility(False)
                    _commit({"mode": "custom", "min": c_lo, "max": c_hi, "preset": None})

                min_inp.on("keydown.enter", lambda _e: _apply_custom())
                max_inp.on("keydown.enter", lambda _e: _apply_custom())

                with ui.row().classes("w-full items-center justify-end gap-1.5 pt-0.5"):
                    ui.button(
                        "Reset",
                        color=None,
                        on_click=lambda: _commit(default_y_scale_pref()),
                    ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2")
                    ui.button(
                        "Apply",
                        color=None,
                        on_click=_apply_custom,
                    ).props("dense no-caps").classes("ll-btn-primary text-xs px-2.5")

    _y_axis_pill()
    safe_y_pill["fn"] = guard_refreshable(_y_axis_pill)


def sync_default_case_collapse(wb: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    """Collapse COMPLETED / COMPLETED-PRIVATE cases the first time they are seen in this project session."""
    seen: set[int] = wb.setdefault("seen_case_ids", set())
    collapsed: set[int] = wb.setdefault("collapsed_cases", set())
    for tc in cases:
        cid = int(tc["id"])
        if cid in seen:
            continue
        seen.add(cid)
        if str(tc.get("status") or "").upper() in COMPLETED_STATUSES:
            collapsed.add(cid)


_PATTERN_BADGE_SPEC = {
    "sawtooth_drift": ("ll-badge-warn", "timeline", "Phase Drift"),
    "bimodal": ("ll-badge-info", "compare_arrows", "Bimodal"),
    "spikes": ("ll-badge-warn", "bolt", "Spikes"),
    "regime_shift": ("ll-badge-warn", "trending_up", "Regime Shift"),
    "stable": ("ll-badge-ok", "check_circle", "Stable"),
    "insufficient_data": ("ll-badge-neutral", "hourglass_empty", "Insufficient Data"),
}

_PATTERN_FACET_LABEL = {
    code: spec[2] for code, spec in _PATTERN_BADGE_SPEC.items() if code != "insufficient_data"
}


def _render_env_case_confounds_banner(env_confounds: dict[str, Any] | None) -> None:
    """Render automatic Case-level observed host environment confound warnings (Mixed GPU Drivers, OS Drift, Refresh Mismatch)."""
    if not isinstance(env_confounds, dict) or not env_confounds.get("has_warnings"):
        return
    warnings = list(env_confounds.get("warnings") or ())
    if not warnings:
        return
    with ui.column().classes("w-full px-3 py-2 ll-border-b ll-callout-warn gap-1"):
        with ui.row().classes("w-full items-center gap-1.5 flex-wrap"):
            ui.icon("warning_amber", size="14px").classes("ll-text-warning shrink-0")
            ui.label("Environment Confound").classes(
                "text-[0.6875rem] font-semibold uppercase tracking-wide ll-text-warning shrink-0"
            )
            for w in warnings:
                ui.label(str(w.get("badge") or "Confound")).classes(
                    "ll-badge ll-badge-warn ll-num text-[0.66rem]"
                ).tooltip(str(w.get("detail") or ""))
        for w in warnings:
            if w.get("detail"):
                ui.label(str(w["detail"])).classes("text-[0.6875rem] ll-text-muted leading-snug")


def _render_pattern_badge(
    pat: dict[str, Any] | None,
    *,
    suppressed_warnings: set[str] | frozenset[str] | None = None,
) -> None:
    if not pat:
        return
    code = str(pat.get("code") or "")
    if code not in _PATTERN_BADGE_SPEC or code == "insufficient_data":
        return
    if suppressed_warnings and code in ("bimodal", "sawtooth_drift", "spikes", "regime_shift") and "bimodal" in suppressed_warnings:
        return
    cls, icon_name, short_lbl = _PATTERN_BADGE_SPEC[code]
    metric = str(pat.get("short_metric") or "").strip()
    text = f"{short_lbl} ({metric})" if metric else short_lbl
    with ui.row().classes(f"ll-badge {cls} ll-num items-center gap-1").tooltip(pat.get("tooltip") or text):
        ui.icon(icon_name, size="13px")
        ui.label(text)


def _case_facet_values(
    tc: dict[str, Any],
    setting_defs_by_app: dict[int, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, set[str]]:
    """Extract atomic facet tokens for a test case (OR within group, AND across groups)."""
    techs: set[str] = set()
    upscaling: set[str] = set()
    app_versions: set[str] = set()
    scenes: set[str] = set()
    settings: set[str] = set()
    versions: set[str] = set()
    modes: set[str] = set()
    qts: set[str] = set()
    patterns: set[str] = set()
    statuses: set[str] = {str(tc.get("status") or "PLANNED")}

    app_ver = str(tc.get("app_version_label") or tc.get("app_version") or "").strip()
    if app_ver:
        app_versions.add(f"v{app_ver}")

    scene_name = str(tc.get("scene_name") or "").strip()
    if scene_name:
        scenes.add(scene_name)

    ups_stages = upscaling_stages_for_case(tc)
    for st in ups_stages:
        u_lbl = format_upscaling_stage_label(st)
        upscaling.add(u_lbl)
        techs.add(u_lbl)
        sm_v = str(st.get("scaling_mode") or "").strip()
        mv_v = str(st.get("model_variant") or "").strip()
        ins_v = str(st.get("instruction") or "").strip()
        if sm_v:
            modes.add(sm_v)
        if mv_v:
            modes.add(mv_v)
        if ins_v:
            modes.add(ins_v)
        toks = extract_stage_facet_tokens(st)
        if "app_version" in toks:
            versions.add(toks["app_version"])
        if "model_version" in toks:
            versions.add(toks["model_version"])
        if "quality_preset" in toks:
            modes.add(toks["quality_preset"])

    for st in denoiser_stages_for_case(tc):
        d_lbl = format_upscaling_stage_label(st)
        techs.add(d_lbl)

    fg_stages = fg_stages_for_case(tc)
    if not fg_stages:
        if not ups_stages and is_empty_pipeline_case(tc):
            techs.add("No Pipeline Tech")
    else:
        techs.add(fg_title(tc))
        for st in fg_stages:
            toks = extract_stage_facet_tokens(st)
            if "app_version" in toks:
                versions.add(toks["app_version"])
            if "model_version" in toks:
                versions.add(toks["model_version"])
            if "quality_preset" in toks:
                modes.add(toks["quality_preset"])
            if "capture_api" in toks:
                modes.add(toks["capture_api"])
            if "queue_target" in toks:
                qts.add(toks["queue_target"])

    lat_tech = tc.get("tested_latency_reduction_tech")
    if lat_tech:
        for part in str(lat_tech).split(" + "):
            if part.strip():
                techs.add(part.strip())
    elif not fg_stages and not ups_stages:
        techs.add("No Lat-Tech")

    ov = parse_json_dict(tc.get("setting_overrides_json"))
    aid = tc.get("application_id")
    app_def_map = (setting_defs_by_app or {}).get(int(aid), {}) if aid not in (None, "") else {}
    for sk, sv in ov.items():
        tok = format_setting_token(sk, sv, setting_def=app_def_map.get(sk))
        if tok:
            settings.add(tok)

    if int(tc.get("total_outliers") or 0) > 0:
        statuses.add("Has Outliers")

    pat = tc.get("pattern")
    if isinstance(pat, dict):
        p_lbl = _PATTERN_FACET_LABEL.get(str(pat.get("code") or ""))
        if p_lbl:
            patterns.add(p_lbl)

    return {
        "app_version": app_versions,
        "scene": scenes,
        "upscaling": upscaling,
        "tech": techs,
        "settings": settings,
        "version": versions,
        "mode": modes,
        "qt": qts,
        "pattern": patterns,
        "status": statuses,
    }


def _index_setting_def_map(ref_data: dict[str, Any] | None) -> dict[int, dict[str, dict[str, Any]]]:
    out: dict[int, dict[str, dict[str, Any]]] = {}
    for sd in ((ref_data or {}).get("application_setting_defs") or []):
        aid = sd.get("application_id")
        sk = str(sd.get("setting_key") or "").strip()
        if aid not in (None, "") and sk:
            out.setdefault(int(aid), {})[sk] = sd
    return out


def _build_facet_catalog(
    cases: list[dict[str, Any]],
    ref_data: dict[str, Any] | None = None,
) -> list[tuple[str, str, list[str]]]:
    sd_map = _index_setting_def_map(ref_data)
    buckets: dict[str, set[str]] = {
        "app_version": set(),
        "scene": set(),
        "upscaling": set(),
        "tech": set(),
        "settings": set(),
        "version": set(),
        "mode": set(),
        "qt": set(),
        "pattern": set(),
        "status": set(),
    }
    for tc in cases:
        fv = _case_facet_values(tc, sd_map)
        for k, vals in fv.items():
            buckets[k].update(vals)

    # Order tracked setting override facet tokens by application_setting_def sort_order + allowed_values_json
    ordered_setting_tokens: list[str] = []
    if buckets["settings"]:
        sdiff = diff_case_settings(cases, (ref_data or {}).get("application_setting_defs"))
        seen_st: set[str] = set()
        for sk in sdiff["varying_keys"]:
            sd = sdiff["defs_by_key"].get(sk)
            for v in sdiff["ordered_values_by_key"].get(sk, []):
                tok = format_setting_token(sk, v, setting_def=sd)
                if tok in buckets["settings"] and tok not in seen_st:
                    seen_st.add(tok)
                    ordered_setting_tokens.append(tok)
        for tok in sorted(buckets["settings"]):
            if tok not in seen_st:
                ordered_setting_tokens.append(tok)

    specs = [
        ("app_version", "App Version"),
        ("scene", "Scene"),
        ("upscaling", "Reconstruction"),
        ("tech", "Technology / Feature"),
        ("settings", "Setting Overrides"),
        ("version", "Tech Version"),
        ("mode", "Scaling / Variant / Mode"),
        ("qt", "Queue Target"),
        ("pattern", "Pattern"),
        ("status", "Status"),
    ]
    out: list[tuple[str, str, list[str]]] = []
    for fid, label in specs:
        if fid == "settings":
            vals = ordered_setting_tokens
        else:
            vals = sorted(buckets[fid])
        if vals:
            out.append((fid, label, vals))
    return out


def _case_matches_filters(
    tc: dict[str, Any],
    active_facets: dict[str, set[str]],
    search_q: str,
    setting_defs_by_app: dict[int, dict[str, dict[str, Any]]] | None = None,
    *,
    author_filter: str = "all",
    local_author_id: str = "",
) -> bool:
    af = str(author_filter or "all").strip()
    if af != "all":
        run_aids = [rs.get("author_id") for rs in (tc.get("run_summaries") or []) if rs.get("author_id")]
        if not (af == "mine" and not str(local_author_id or "").strip()):
            if not matches_author_filter(tc.get("author_id"), af, local_author_id, child_author_ids=run_aids):
                return False

    fv = _case_facet_values(tc, setting_defs_by_app)
    for fid, sel_set in active_facets.items():
        if sel_set and not (fv.get(fid, set()) & sel_set):
            return False

    q = search_q.strip().lower()
    if not q:
        return True
    vsync_lbl = format_vsync_label(tc.get("tested_v_sync_condition"), tc.get("tested_v_sync_provider"))
    vrr_raw = tc.get("tested_vrr_condition")
    vrr_lbl = "" if vrr_raw is None else ("VRR ON" if bool(vrr_raw) else "VRR OFF")
    eff_settings = tc.get("effective_settings") if isinstance(tc.get("effective_settings"), Mapping) else {}
    aid_s = tc.get("application_id")
    app_def_map = (setting_defs_by_app or {}).get(int(aid_s), {}) if aid_s not in (None, "") else {}
    eff_setting_tokens = [
        format_setting_token(sk, sv, setting_def=app_def_map.get(sk))
        for sk, sv in eff_settings.items()
    ]
    parts = [
        f"#{tc['id']}",
        str(tc.get("tested_app") or ""),
        str(tc.get("app_title") or ""),
        str(tc.get("app_preset_name") or tc.get("preset_name") or ""),
        str(tc.get("app_version_label") or tc.get("app_version") or ""),
        str(tc.get("scene_name") or ""),
        str(tc.get("scene_load_profile") or ""),
        vsync_lbl,
        vrr_lbl,
        str(tc.get("tested_v_sync_condition") or ""),
        str(tc.get("tested_v_sync_provider") or ""),
        str(tc.get("gpu_driver_version") or ""),
        str(tc.get("system_cpu") or ""),
        str(tc.get("system_gpu") or ""),
        str(tc.get("os_type") or ""),
        str(tc.get("os_version") or ""),
        str(tc.get("component_profiles_summary") or ""),
        " ".join(str(v or "") for v in (tc.get("component_profile_badges") or {}).values()),
        str(tc.get("author_name") or ""),
        format_case_short_label(tc),
        str(tc.get("tested_latency_reduction_tech") or ""),
        format_cap(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider")),
        str(tc.get("display_model") or ""),
        str(tc.get("status") or ""),
        " ".join(tok for tok in eff_setting_tokens if tok),
        " ".join(sorted(fv["app_version"] | fv["upscaling"] | fv["settings"] | fv["version"] | fv["mode"] | fv["qt"])),
        " ".join(rs.get("title", "") for rs in (tc.get("run_summaries") or [])),
        " ".join(str(rs.get("note") or "") for rs in (tc.get("run_summaries") or [])),
    ]
    return q in " ".join(parts).lower()


def _group_cases(
    cases: list[dict[str, Any]],
    group_by: str,
    setting_defs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    groups: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for tc in cases:
        if group_by == "app-scene-tech":
            sc_name = str(tc.get("scene_name") or "").strip()
            cap_str = format_cap(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"))
            hz_raw = tc.get("tested_refresh_rate_hz")
            hz = f"{float(hz_raw):g}Hz" if hz_raw not in (None, "") else ""
            key = f"app-scene:{tc['tested_app']}|{sc_name}|{cap_str}|{hz}"
            label = f"{tc['tested_app']} · {sc_name}" if sc_name else f"{tc['tested_app']}"
        elif group_by == "tech-version":
            t_lbl = format_case_short_label(tc) or "No Pipeline Tech"
            key = f"tech:{t_lbl}"
            label = t_lbl
        elif group_by == "status":
            st = str(tc.get("status") or "PLANNED")
            key = f"status:{st}"
            label = CASE_STATUS_LABELS.get(st, st)
        else:
            cap_str = format_cap(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"))
            vrr_raw = tc.get("tested_vrr_condition")
            vrr_str = "" if vrr_raw is None else ("VRR ON" if vrr_raw else "VRR OFF")
            hz_raw = tc.get("tested_refresh_rate_hz")
            hz = f"{float(hz_raw):g}Hz" if hz_raw not in (None, "") else ""
            key = f"{tc['tested_app']}|{cap_str}|{hz}|{vrr_str}"
            tail = " ".join(p for p in (hz, vrr_str) if p)
            label = " · ".join(p for p in (str(tc["tested_app"]), cap_str, tail) if p)

        if key not in groups:
            groups[key] = {"key": key, "label": label, "cases": []}
        groups[key]["cases"].append(tc)

    # Sort cases within groups swept along ordered tracked settings in defined allowed_values order
    if setting_defs:
        for grp in groups.values():
            if len(grp["cases"]) > 1:
                grp["cases"] = sort_cases_by_setting_order(grp["cases"], setting_defs)
    return list(groups.values())


def _fps_for_case(tc: dict[str, Any]) -> int | None:
    fps = extract_effective_fps(tc)
    return int(round(fps)) if fps is not None else None


def _compare_case_label(tc: dict[str, Any]) -> str:
    cid = int(tc["id"])
    app_short = str(tc.get("tested_app") or "").split("(")[0].strip()
    sc_name = str(tc.get("scene_name") or "").strip()
    cp_sum = str(tc.get("component_profiles_summary") or "").strip()
    pipe_lbl = "" if is_empty_pipeline_case(tc) else format_case_short_label(tc)
    bits = [p for p in (app_short, sc_name, cp_sum, pipe_lbl) if p]
    return f"#{cid} {' · '.join(bits)}" if bits else f"#{cid}"


def _compare_run_label(tc: dict[str, Any], run_tag: str) -> str:
    cid = int(tc["id"])
    sc_name = str(tc.get("scene_name") or "").strip()
    cp_sum = str(tc.get("component_profiles_summary") or "").strip()
    pipe_lbl = "" if is_empty_pipeline_case(tc) else format_case_short_label(tc)
    bits = [p for p in (sc_name, cp_sum, pipe_lbl) if p]
    return f"#{cid} {run_tag} · {' · '.join(bits)}" if bits else f"#{cid} {run_tag}"


def _render_telemetry_cells(
    cells: list[tuple[str, str, str]],
    tooltips: dict[str, str] | None = None,
    *,
    compact: bool = True,
) -> None:
    tips = tooltips or {}
    cell_cls = "ll-tele-cell ll-tele-cell--compact" if compact else "ll-tele-cell"
    with ui.element("div").classes("ll-tele-grid"):
        for lbl, val, extra_cls in cells:
            with ui.element("div").classes(cell_cls):
                ui.label(lbl).classes("ll-tele-label truncate")
                ui.label(val).classes(f"ll-tele-val truncate {extra_cls}").tooltip(tips.get(lbl) or val)


def _gpu_clock_tooltip(hw: dict[str, Any] | None) -> str | None:
    if not hw:
        return None
    raw_clk = hw.get("avg_gpu_clock_mhz")
    if raw_clk is None or float(raw_clk) <= 0.0:
        return "No GPU frequency telemetry recorded for this run"
    clk_n = int(hw.get("gpu_clock_run_count") or 0)
    clk_min = hw.get("gpu_clock_min_mhz")
    clk_max = hw.get("gpu_clock_max_mhz")
    if clk_n >= 2 and clk_min is not None and clk_max is not None:
        spread = float(clk_max) - float(clk_min)
        return (
            f"Pooled across {clk_n} runs · "
            f"Range: {round(float(clk_min))}–{round(float(clk_max))} MHz (Δ {round(spread)} MHz)"
        )
    return f"{round(float(raw_clk))} MHz"


def _gpu_work_tooltip(wm: dict[str, Any] | None) -> str | None:
    if not isinstance(wm, dict) or wm.get("gpu_work_index_pct") is None:
        return "Requires GPU Load, GPU Clock, GPU Power, and a Clock/TDP reference (set in Library → System Profiles or inferred from group max)"
    parts: list[str] = []
    if wm.get("clock_norm_load_pct") is not None:
        parts.append(f"Clock-Norm Load: {float(wm['clock_norm_load_pct']):.1f}%")
    if wm.get("net_power_pct") is not None:
        parts.append(f"Net Power: {float(wm['net_power_pct']):.1f}%")
    ref_bits: list[str] = []
    if wm.get("clock_ref_mhz") is not None:
        c_tag = " (group max)" if wm.get("used_clock_fallback") else ""
        ref_bits.append(f"{float(wm['clock_ref_mhz']):g} MHz{c_tag}")
    if wm.get("tdp_w") is not None:
        idle_v = float(wm.get("idle_power_w") or 0.0)
        p_tag = " (group max)" if wm.get("used_power_fallback") else ""
        ref_bits.append(f"{idle_v:g}–{float(wm['tdp_w']):g}W{p_tag}")
    if ref_bits:
        parts.append("Ref: " + " / ".join(ref_bits))
    return " · ".join(parts)


def _telemetry_tooltips_from_run(
    r: dict[str, Any],
    hwinfo_summary: dict[str, Any] | None = None,
) -> dict[str, str]:
    tips: dict[str, str] = {}
    hw = r.get("hw_telemetry") or {}
    ft = r.get("frame_time") or {}
    pm_ft = r.get("pm_frametime") or {}
    wm = r.get("gpu_work_metrics") if isinstance(r.get("gpu_work_metrics"), dict) else None
    hk = extract_promoted_hwinfo_kpis(hwinfo_summary)

    # CPU Load / Temp tooltip
    cpu_t_bits: list[str] = []
    if hw.get("avg_cpu_total_load_pct") is not None:
        cpu_t_bits.append(f"PM CPU Load: {float(hw['avg_cpu_total_load_pct']):.1f}%")
    elif hk["cpu_load_pct"] is not None:
        cpu_t_bits.append(f"HWiNFO CPU Usage: {hk['cpu_load_pct']:.1f}%")
    if hk["cpu_temp_c"] is not None:
        max_sfx = f" (Max {hk['cpu_temp_max_c']:.1f}°C)" if hk["cpu_temp_max_c"] is not None else ""
        cpu_t_bits.append(f"CPU Temp: {hk['cpu_temp_c']:.1f}°C{max_sfx}")
    if cpu_t_bits:
        tips["CPU Load / Temp"] = " · ".join(cpu_t_bits)

    # CPU W / Eff. Clk tooltip
    cpu_p_bits: list[str] = []
    if hk["cpu_power_w"] is not None:
        max_p = f" (Max {hk['cpu_power_max_w']:.1f} W)" if hk["cpu_power_max_w"] is not None else ""
        cpu_p_bits.append(f"CPU Package Power: {hk['cpu_power_w']:.1f} W{max_p}")
    if hk["cpu_eff_clock_mhz"] is not None:
        max_c = f" (Max {_fmt_clock_ghz(hk['cpu_eff_clock_max_mhz'])})" if hk["cpu_eff_clock_max_mhz"] is not None else ""
        cpu_p_bits.append(f"Effective Clock: {_fmt_clock_ghz(hk['cpu_eff_clock_mhz'])}{max_c}")
    if cpu_p_bits:
        tips["CPU W / Eff. Clk"] = " · ".join(cpu_p_bits)

    # GPU W / Temp (+ Hot Spot) tooltip
    gpu_t_bits: list[str] = []
    gw = hw.get("avg_gpu_power_w") if hw.get("avg_gpu_power_w") is not None else hk["gpu_power_w"]
    gt = hw.get("avg_gpu_temp_c") if hw.get("avg_gpu_temp_c") is not None else hk["gpu_temp_c"]
    if gw is not None:
        gpu_t_bits.append(f"GPU Power: {float(gw):.1f} W")
    if gt is not None:
        gpu_t_bits.append(f"Core: {float(gt):.1f}°C")
    if hk["gpu_hotspot_c"] is not None:
        hs_max = f" (Max {hk['gpu_hotspot_max_c']:.1f}°C)" if hk["gpu_hotspot_max_c"] is not None else ""
        gpu_t_bits.append(f"Hot Spot: {hk['gpu_hotspot_c']:.1f}°C{hs_max}")
    clk_tip = _gpu_clock_tooltip(hw)
    if clk_tip and "No GPU frequency" not in clk_tip:
        gpu_t_bits.append(f"Clock: {clk_tip}")
    if gpu_t_bits:
        tips["GPU W / Temp"] = " · ".join(gpu_t_bits)

    work_tip = _gpu_work_tooltip(wm)
    if work_tip:
        tips["GPU Work Index"] = work_tip
        tips["GPU Load / Busy"] = work_tip

    # VRAM / RAM tooltip
    mem_bits: list[str] = []
    if hw.get("avg_vram_used_mb") is not None:
        mem_bits.append(f"VRAM Used: {float(hw['avg_vram_used_mb']) / 1024.0:.2f} GB")
    if hk["ram_used_gb"] is not None:
        max_r = f" (Max {hk['ram_used_max_gb']:.1f} GB)" if hk["ram_used_max_gb"] is not None else ""
        load_r = f" · {hk['ram_load_pct']:.1f}% load" if hk["ram_load_pct"] is not None else ""
        mem_bits.append(f"Physical RAM: {hk['ram_used_gb']:.1f} GB{max_r}{load_r}")
    if mem_bits:
        tips["VRAM / RAM Used"] = " · ".join(mem_bits)

    # Water T / Flow tooltip
    cool_bits: list[str] = []
    if hk["water_temp_c"] is not None:
        wt_max = f" (Max {hk['water_temp_max_c']:.1f}°C)" if hk["water_temp_max_c"] is not None else ""
        cool_bits.append(f"Coolant Temp: {hk['water_temp_c']:.1f}°C{wt_max}")
    if hk["flow_rate_lpm"] is not None:
        cool_bits.append(f"Flow Rate: {hk['flow_rate_lpm']:.2f} L/m")
    if cool_bits:
        tips["Water T / Flow"] = " · ".join(cool_bits)

    if clk_tip:
        tips["GPU Clock"] = clk_tip
        tips["GPU Clk / Energy"] = clk_tip
    if isinstance(wm, dict) and wm.get("mj_per_frame") is not None:
        e_txt = f"{float(wm['mj_per_frame']):.1f} mJ/frame (1000 × GPU Power W ÷ Effective FPS)"
        tips["Energy / Frame"] = e_txt
        if "GPU Clk / Energy" in tips:
            tips["GPU Clk / Energy"] += f" · {e_txt}"
        else:
            tips["GPU Clk / Energy"] = e_txt

    def _ft_v(k: str) -> Any:
        return ft.get(k) if ft.get(k) is not None else pm_ft.get(k)

    pipe_bits: list[str] = []
    if _ft_v("avg_ms_until_displayed") is not None:
        pipe_bits.append(f"Until Displayed: {fmt(_ft_v('avg_ms_until_displayed'))} ms")
    if _ft_v("avg_abs_animation_error_ms") is not None:
        pipe_bits.append(f"Anim Error: {fmt(_ft_v('avg_abs_animation_error_ms'), 3)} ms")
    if _ft_v("present_mode"):
        pipe_bits.append(f"Present Mode: {_ft_v('present_mode')}")
    if pipe_bits:
        tips["Disp / Mode"] = " · ".join(pipe_bits)

    return tips


def _telemetry_cells_from_run(
    r: dict[str, Any],
    hwinfo_summary: dict[str, Any] | None = None,
) -> list[tuple[str, str, str]]:
    """Build compact unified 3×3 KPI grid pairing PresentMon + promoted HWiNFO metrics."""
    hw = r.get("hw_telemetry") or {}
    ft = r.get("frame_time") or {}
    pm_ft = r.get("pm_frametime") or {}
    wm = r.get("gpu_work_metrics") if isinstance(r.get("gpu_work_metrics"), dict) else None
    hk = extract_promoted_hwinfo_kpis(hwinfo_summary)

    has_any_hwinfo = any(v is not None for v in hk.values())
    if not hw and not ft and not pm_ft and not has_any_hwinfo:
        return []

    cells: list[tuple[str, str, str]] = []

    # 1. CPU LOAD / TEMP
    cpu_load = hw.get("avg_cpu_total_load_pct") if hw.get("avg_cpu_total_load_pct") is not None else hk["cpu_load_pct"]
    cpu_temp = hk["cpu_temp_c"] if hk["cpu_temp_c"] is not None else hw.get("avg_cpu_temp_c")
    cpu_l_s = f"{float(cpu_load):.1f}%" if cpu_load is not None else "—"
    cpu_t_s = f"{float(cpu_temp):.1f}°C" if cpu_temp is not None else "—"
    cells.append(("CPU Load / Temp", f"{cpu_l_s} / {cpu_t_s}", "" if (cpu_load is not None or cpu_temp is not None) else "ll-text-subtle"))

    # 2. CPU W / EFF. CLK
    cpu_w = hk["cpu_power_w"] if hk["cpu_power_w"] is not None else hw.get("avg_cpu_power_w")
    cpu_clk = hk["cpu_eff_clock_mhz"] if hk["cpu_eff_clock_mhz"] is not None else hw.get("avg_cpu_clock_mhz")
    cpu_w_s = f"{float(cpu_w):.0f} W" if cpu_w is not None else "—"
    cpu_c_s = _fmt_clock_ghz(cpu_clk)
    cells.append(("CPU W / Eff. Clk", f"{cpu_w_s} / {cpu_c_s}", "" if (cpu_w is not None or cpu_clk is not None) else "ll-text-subtle"))

    # 3. GPU W / TEMP (+ subtle HS suffix if HWiNFO hotspot exists)
    gpu_w = hw.get("avg_gpu_power_w") if hw.get("avg_gpu_power_w") is not None else hk["gpu_power_w"]
    gpu_t = hw.get("avg_gpu_temp_c") if hw.get("avg_gpu_temp_c") is not None else hk["gpu_temp_c"]
    gpu_w_s = f"{float(gpu_w):.0f}W" if gpu_w is not None else "—"
    gpu_t_s = f"{float(gpu_t):.1f}°C" if gpu_t is not None else "—"
    hs_s = f" / {hk['gpu_hotspot_c']:.1f}°C HS" if hk["gpu_hotspot_c"] is not None else ""
    cells.append(("GPU W / Temp", f"{gpu_w_s} / {gpu_t_s}{hs_s}", "" if (gpu_w is not None or gpu_t is not None) else "ll-text-subtle"))

    # 4. GPU WORK INDEX (or GPU LOAD / BUSY)
    work_val = wm.get("gpu_work_index_pct") if wm else None
    gpu_busy = fmt(ft.get("avg_gpu_busy_ms")) if ft and ft.get("avg_gpu_busy_ms") is not None else None
    if work_val is not None:
        val_txt = f"{float(work_val):.1f}%" + (f" · {gpu_busy} ms" if gpu_busy else "")
        cells.append(("GPU Work Index", val_txt, ""))
    else:
        g_load = hw.get("avg_gpu_load_pct")
        gl_s = f"{float(g_load):.1f}%" if g_load is not None else "—"
        gb_s = f"{gpu_busy} ms" if gpu_busy else "—"
        cells.append(("GPU Load / Busy", f"{gl_s} / {gb_s}", "" if (g_load is not None or gpu_busy) else "ll-text-subtle"))

    # 5. VRAM / RAM USED (falls back to 'VRAM Used' with 2-decimal precision when no HWiNFO RAM)
    vram_gb = (float(hw["avg_vram_used_mb"]) / 1024.0) if hw.get("avg_vram_used_mb") else None
    ram_gb = hk["ram_used_gb"]
    if vram_gb is not None and ram_gb is not None:
        cells.append(("VRAM / RAM Used", f"{vram_gb:.1f} / {ram_gb:.1f} GB", ""))
    elif vram_gb is not None:
        cells.append(("VRAM Used", f"{vram_gb:.2f} GB", ""))
    elif ram_gb is not None:
        cells.append(("VRAM / RAM Used", f"— / {ram_gb:.1f} GB", ""))
    else:
        cells.append(("VRAM Used", "—", "ll-text-subtle"))

    # 6. WATER T / FLOW (when liquid cooling sensors exist; else ENERGY / FRAME or GPU CLOCK)
    if hk["water_temp_c"] is not None or hk["flow_rate_lpm"] is not None:
        wt_s = f"{hk['water_temp_c']:.1f}°C" if hk["water_temp_c"] is not None else "—"
        fl_s = f"{hk['flow_rate_lpm']:.1f} L/m" if hk["flow_rate_lpm"] is not None else "—"
        cells.append(("Water T / Flow", f"{wt_s} / {fl_s}", ""))
    else:
        raw_clk = hw.get("avg_gpu_clock_mhz") if hw.get("avg_gpu_clock_mhz") is not None else hk["gpu_clock_mhz"]
        mj_val = wm.get("mj_per_frame") if wm else None
        clk_cls = ""
        if hw:
            clk_n = int(hw.get("gpu_clock_run_count") or 0)
            clk_min = hw.get("gpu_clock_min_mhz")
            clk_max = hw.get("gpu_clock_max_mhz")
            if clk_n >= 2 and clk_min is not None and clk_max is not None and (float(clk_max) - float(clk_min)) >= 100.0:
                clk_cls = "ll-text-warning"
        if mj_val is not None:
            cells.append(("Energy / Frame", f"{round(float(mj_val))} mJ/frame", ""))
        elif raw_clk is not None and float(raw_clk) > 0.0:
            cells.append(("GPU Clock", f"{round(float(raw_clk))} MHz", clk_cls))
        else:
            cells.append(("GPU Clock", "—", "ll-text-subtle"))

    # 7+. Compact Pipeline Row (Presents, Disp Chg, Until Displayed, Anim Error, Present Mode)
    def _ft_val(key: str) -> Any:
        if ft and ft.get(key) is not None:
            return ft.get(key)
        if pm_ft and pm_ft.get(key) is not None:
            return pm_ft.get(key)
        return None

    if ft or pm_ft:
        p_avg = _ft_val("avg_ms_between_presents")
        p_p99 = _ft_val("p99_ms_between_presents")
        d_avg = _ft_val("avg_ms_between_display_change")
        d_p99 = _ft_val("p99_ms_between_display_change")
        if p_avg is not None:
            cells.append(("Presents Avg/P99", f"{fmt(p_avg)} / {fmt(p_p99)} ms", ""))
        if d_avg is not None:
            cells.append(("Disp Chg Avg/P99", f"{fmt(d_avg)} / {fmt(d_p99)} ms", ""))

        until_disp = _ft_val("avg_ms_until_displayed")
        anim_err = _ft_val("avg_abs_animation_error_ms")
        pres_mode = _ft_val("present_mode")
        if until_disp is not None:
            cells.append(("Until Displayed", f"{fmt(until_disp)} ms", ""))
        if anim_err is not None:
            cells.append(("Anim Error", f"{fmt(anim_err, 3)} ms", ""))
        if pres_mode:
            cells.append(("Present Mode", str(pres_mode), "ll-text-accent"))
        raw_pso_cnt = _ft_val("pso_compile_count")
        raw_pso_ms = _ft_val("total_pso_compile_ms")
        if raw_pso_cnt is not None and int(raw_pso_cnt) > 0:
            ms_s = f" ({float(raw_pso_ms):.1f} ms)" if (raw_pso_ms is not None and float(raw_pso_ms) > 0.0) else ""
            cells.append(("PSO Compiles", f"{int(raw_pso_cnt):,}{ms_s}", "ll-text-subtle"))

    return cells


def _open_import_csv_dialog(
    tc: dict[str, Any],
    on_imported: Callable[[int], None],
) -> None:
    """Compact modal for manual OSLTT / PresentMon CSV import into a test case."""
    with ui.dialog() as dlg, ui.card().classes("ll-dialog w-full max-w-md p-5 gap-3"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label(f"Import Capture into Case #{tc['id']}").classes("text-base font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        osltt_label = build_osltt_label(tc)
        with ui.row().classes("w-full items-center justify-between gap-2"):
            ui.label(osltt_label).classes("ll-code-inline truncate flex-1").tooltip(osltt_label)
            ui.button(icon="content_copy", on_click=lambda: copy_to_clipboard(osltt_label)).props(
                "flat round dense size=xs"
            ).classes("ll-btn-ghost").tooltip("Copy OSLTT Label")

        title_in = ui.input("Run Title (optional)", placeholder="Defaults to filename").props("dense outlined").classes("w-full")
        note_in = ui.input("Note (optional)", placeholder="e.g. Run 1").props("dense outlined").classes("w-full")

        def _do_import(importer: Callable[..., int], label: str, raw_bytes: bytes, filename: str) -> None:
            rid = importer(tc["id"], raw_bytes, filename=filename, title=title_in.value or "", note=note_in.value or "")
            ui.notify(f"Imported {label} {filename}", type="positive")
            dlg.close()
            on_imported(rid)

        pick_osltt = create_hidden_uploader(
            accept=".csv",
            on_bytes=lambda b, fn: _do_import(services.import_osltt_bytes, "OSLTT", b, fn),
            error_prefix="OSLTT import failed",
        )
        pick_pm = create_hidden_uploader(
            accept=".csv",
            on_bytes=lambda b, fn: _do_import(services.import_presentmon_bytes, "PresentMon", b, fn),
            error_prefix="PresentMon import failed",
        )

        with ui.row().classes("w-full gap-2 pt-2 ll-divider-t"):
            ui.button("Import OSLTT CSV", icon="upload_file", color=None, on_click=pick_osltt).props("dense no-caps").classes(
                "ll-btn-primary text-xs flex-1"
            ).tooltip("Supports both *-PROCESSED-OSLTT.csv and *-RAW-OSLTT.csv (stores compressed waveforms)")
            ui.button("Import PresentMon CSV", icon="upload_file", color=None, on_click=pick_pm).props("dense no-caps").classes(
                "ll-btn-secondary text-xs flex-1"
            )

    dlg.open()


def _create_run_attach_pickers(
    case_id: int,
    run_id: int | Callable[[], int | None],
    run_dict: dict[str, Any] | None,
    on_data_changed: Callable[[], None],
) -> tuple[Callable[[], None] | None, Callable[[], None], Callable[[], None]]:
    """Create hidden file upload pickers for attaching OSLTT / PresentMon / CapFrameX to an existing run."""
    resolve_rid = run_id if callable(run_id) else (lambda _rid=int(run_id): _rid)

    def _att_osltt(b: bytes, fn: str) -> None:
        rid_t = resolve_rid()
        if rid_t is None:
            return
        services.import_osltt_bytes(case_id, b, fn, run_id=rid_t)
        ui.notify(f"Attached OSLTT {fn}", type="positive")
        on_data_changed()

    def _att_pm(b: bytes, fn: str) -> None:
        rid_t = resolve_rid()
        if rid_t is None:
            return
        services.import_presentmon_bytes(case_id, b, fn, run_id=rid_t)
        ui.notify(f"Attached PresentMon {fn}", type="positive")
        on_data_changed()

    def _att_cfx(b: bytes, fn: str) -> None:
        rid_t = resolve_rid()
        if rid_t is None:
            return
        services.import_capframex_bytes(rid_t, b, fn)
        ui.notify(f"Attached CapFrameX {fn}", type="positive")
        on_data_changed()

    pick_osltt = (
        create_hidden_uploader(accept=".csv", on_bytes=_att_osltt, error_prefix="OSLTT import failed")
        if (run_dict is None or not run_dict.get("has_osltt"))
        else None
    )
    pick_pm = create_hidden_uploader(accept=".csv", on_bytes=_att_pm, error_prefix="PresentMon import failed")
    pick_cfx = create_hidden_uploader(accept=".json", on_bytes=_att_cfx, error_prefix="CapFrameX import failed")
    return pick_osltt, pick_pm, pick_cfx


def _render_run_attach_menu_items(
    pickers: tuple[Callable[[], None] | None, Callable[[], None], Callable[[], None]],
    run_dict: dict[str, Any],
    *,
    short_labels: bool = False,
) -> None:
    pick_osltt, pick_pm, pick_cfx = pickers
    pm_name = "PM CSV" if short_labels else "PresentMon CSV"
    cfx_name = "CFX JSON" if short_labels else "CapFrameX JSON"
    if pick_osltt is not None:
        with ui.menu_item(on_click=pick_osltt):
            ui.label("Attach OSLTT CSV").classes("text-xs")
    with ui.menu_item(on_click=pick_pm):
        ui.label(f"{'Replace' if run_dict.get('has_presentmon') else 'Attach'} {pm_name}").classes("text-xs")
    with ui.menu_item(on_click=pick_cfx):
        ui.label(f"{'Replace' if run_dict.get('has_capframex') else 'Attach'} {cfx_name}").classes("text-xs")


def _open_run_attach_dialog(
    pickers: tuple[Callable[[], None] | None, Callable[[], None], Callable[[], None]],
    run_dict: dict[str, Any],
) -> None:
    """Lazy Attach Files picker dialog for Runs table rows (avoids N hidden ui.menu trees)."""
    pick_osltt, pick_pm, pick_cfx = pickers
    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-3 gap-1.5").style("width: 17rem; max-width: 90vw;"):
        with ui.row().classes("w-full items-center justify-between pb-1 ll-divider-b"):
            ui.label(f"Attach Files · {run_dict.get('title') or 'Run'}").classes("ll-section-label truncate")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=xs").classes("ll-btn-ghost")
        if pick_osltt is not None:
            ui.button(
                "Attach OSLTT CSV",
                icon="upload_file",
                color=None,
                on_click=lambda: (dlg.close(), pick_osltt()),
            ).props("flat dense no-caps align=left").classes("ll-btn-ghost text-xs w-full")
        ui.button(
            f"{'Replace' if run_dict.get('has_presentmon') else 'Attach'} PresentMon CSV",
            icon="upload_file",
            color=None,
            on_click=lambda: (dlg.close(), pick_pm()),
        ).props("flat dense no-caps align=left").classes("ll-btn-ghost text-xs w-full")
        ui.button(
            f"{'Replace' if run_dict.get('has_capframex') else 'Attach'} CapFrameX JSON",
            icon="upload_file",
            color=None,
            on_click=lambda: (dlg.close(), pick_cfx()),
        ).props("flat dense no-caps align=left").classes("ll-btn-ghost text-xs w-full")
    dlg.open()


def render_workbench(
    proj: dict[str, Any],
    ui_state: dict[str, Any],
    capture_mgr: CaptureManager,
    *,
    on_data_changed: Callable[[], None],
    on_smart_arm: Callable[[int | None], None],
    on_smart_arm_project_root: Callable[[int | None, str], None] | None = None,
    on_send_to_studio: Callable[[list[int]], None],
    on_case_mutated: Callable[[set[int], bool], None] | None = None,
    on_add_to_compare: Callable[..., None] | None = None,
) -> WorkbenchHandles:
    """Render Tab 2: Master-Detail Workbench (355px Hierarchical Outliner + 3-Level ECharts Detail Pane)."""
    pid_int = int(proj["id"])
    wb = ensure_wb_state(ui_state, pid_int, primary_domain=proj.get("primary_domain"))
    init_ref_data = services.get_reference_data()
    init_local_author_id = str(init_ref_data.get("local_author_id") or "")
    init_suppressed_warnings = services.get_suppressed_warnings(pid_int, init_local_author_id)
    init_cases, init_omnibus = services.list_test_cases_with_stats(pid_int)
    init_queue = services.get_or_init_project_queue(pid_int)
    sync_default_case_collapse(wb, init_cases)
    if not ui_state.get("last_template") and init_cases:
        ui_state["last_template"] = dict(init_cases[-1])

    # Auto-arm Project Root ONLY for empty projects (0 cases) unless user explicitly disarmed it
    disarmed_quick_projects: set[int] = ui_state.setdefault("quick_arm_disarmed_projects", set())
    default_arm = resolve_default_arm_target(
        pid_int,
        str(proj.get("name") or f"Project #{pid_int}"),
        len(init_cases),
        user_explicitly_disarmed=(pid_int in disarmed_quick_projects),
    )
    if (
        default_arm is not None
        and not capture_mgr.is_project_root_armed(pid_int)
        and not capture_mgr.bridge.is_active()
        and capture_mgr.osltt.snapshot().state not in ("ARMED", "RUNNING")
    ):
        capture_mgr.arm_project_root(int(default_arm["project_id"]), str(default_arm["project_name"]))

    def _compute_dup_clusters_state(
        cases_list: Sequence[Mapping[str, Any]],
        suppressed_codes: set[str],
    ) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
        dismissed_keys = {
            code[len(DUP_CLUSTER_DISMISS_PREFIX):]
            for code in (suppressed_codes or ())
            if code.startswith(DUP_CLUSTER_DISMISS_PREFIX)
        }
        clusters = find_duplicate_case_clusters(
            cases_list,
            dismissed_keys=dismissed_keys,
            require_quick_capture=True,
        )
        by_cid: dict[int, dict[str, Any]] = {}
        for cl in clusters:
            for cid_i in cl["case_ids"]:
                by_cid[int(cid_i)] = cl
        return clusters, by_cid

    init_dup_clusters, init_dup_by_cid = _compute_dup_clusters_state(init_cases, set(init_suppressed_warnings))

    wb_data: dict[str, Any] = {
        "proj": dict(proj),
        "ref_data": init_ref_data,
        "cases": init_cases,
        "omnibus": init_omnibus,
        "queue": init_queue,
        "cases_by_id": {int(c["id"]): c for c in init_cases},
        "facet_catalog": _build_facet_catalog(init_cases, init_ref_data),
        "suppressed_warnings": set(init_suppressed_warnings),
        "dup_clusters": init_dup_clusters,
        "dup_cluster_by_case_id": init_dup_by_cid,
        "group_invariants": {},
        "node_hoisted": {},
        "node_effective_hoisted": {},
        "node_varying_hw_pills": {},
        "node_card_pills": {},
        "node_shared_constants": {},
        "node_baseline": {},
        "node_case_ids": {},
        "last_max_depth": 1,
        "last_synced_depth": None,
        "tree_layout_sig": None,
    }
    dark_mode = bool(ui_state.get("dark_mode", True))
    pal = echart_palette(
        dark_mode,
        density=str(ui_state.get("ui_density") or getattr(capture_mgr.settings, "ui_density", "comfortable")),
    )

    # CapFrameX-style collapsible right overlay sidebar state (`System & Sensors`) — closed by default
    sys_drawer_state: dict[str, Any] = {
        "open": False,
        "filter": "",
        "ctx": None,
        "ctx_key": None,
        "edge_sig": None,
    }
    safe_sys_drawer_ref: dict[str, Callable[[], None]] = {"fn": lambda: None}

    def _set_sys_drawer_context(ctx_key: Any, ctx_data: dict[str, Any] | None) -> None:
        prev_key = sys_drawer_state["ctx_key"]
        prev_edge = sys_drawer_state["edge_sig"]
        hw_s = ctx_data.get("hwinfo_summary") if isinstance(ctx_data, dict) else None
        s_cnt = len(hw_s.get("sensors") or ()) if isinstance(hw_s, dict) else 0
        new_edge = (ctx_data is not None, s_cnt)
        sys_drawer_state["ctx"] = ctx_data
        sys_drawer_state["ctx_key"] = ctx_key
        sys_drawer_state["edge_sig"] = new_edge
        if ctx_data is None and sys_drawer_state["open"]:
            sys_drawer_state["open"] = False
            safe_sys_drawer_ref["fn"]()
        elif sys_drawer_state["open"]:
            if prev_key != ctx_key:
                safe_sys_drawer_ref["fn"]()
        elif prev_edge != new_edge:
            safe_sys_drawer_ref["fn"]()

    def _notify_charts_resize() -> None:
        ui.run_javascript("setTimeout(function() { window.dispatchEvent(new Event('resize')); }, 30);")

    def _open_sys_drawer() -> None:
        if not sys_drawer_state["open"]:
            sys_drawer_state["open"] = True
            safe_sys_drawer_ref["fn"]()
            _notify_charts_resize()

    def _close_sys_drawer() -> None:
        if sys_drawer_state["open"]:
            sys_drawer_state["open"] = False
            safe_sys_drawer_ref["fn"]()
            _notify_charts_resize()

    def _toggle_sys_drawer() -> None:
        sys_drawer_state["open"] = not bool(sys_drawer_state["open"])
        safe_sys_drawer_ref["fn"]()
        _notify_charts_resize()

    def _notify_case_mutated(case_ids: set[int], *, structural: bool = False) -> None:
        if on_case_mutated is not None:
            on_case_mutated(case_ids, structural)
        else:
            on_data_changed()

    def _reload_wb_data(*, reload_refs: bool = False) -> None:
        prev_dom = normalize_project_domain(wb_data["proj"].get("primary_domain"))
        fresh_proj = next((p for p in (ui_state.get("projects") or []) if int(p["id"]) == pid_int), None)
        if fresh_proj is not None:
            wb_data["proj"] = dict(fresh_proj)
        new_dom = normalize_project_domain(wb_data["proj"].get("primary_domain"))
        if new_dom != prev_dom or wb.get("project_primary_domain") != new_dom:
            wb["project_primary_domain"] = new_dom
            wb["group_display_metric"] = new_dom
            wb["case_display_metric"] = new_dom
        if reload_refs:
            wb_data["ref_data"] = services.get_reference_data()
        local_aid_now = str(wb_data["ref_data"].get("local_author_id") or "")
        wb_data["suppressed_warnings"] = services.get_suppressed_warnings(pid_int, local_aid_now)
        fresh_cases, fresh_omnibus = services.list_test_cases_with_stats(pid_int)
        sync_default_case_collapse(wb, fresh_cases)
        wb_data["cases"] = fresh_cases
        wb_data["omnibus"] = fresh_omnibus
        wb_data["queue"] = services.get_or_init_project_queue(pid_int)
        wb_data["cases_by_id"] = {int(c["id"]): c for c in fresh_cases}
        wb_data["facet_catalog"] = _build_facet_catalog(fresh_cases, wb_data["ref_data"])
        d_cls, d_by_cid = _compute_dup_clusters_state(fresh_cases, wb_data["suppressed_warnings"])
        wb_data["dup_clusters"] = d_cls
        wb_data["dup_cluster_by_case_id"] = d_by_cid
        if not ui_state.get("last_template") and fresh_cases:
            ui_state["last_template"] = dict(fresh_cases[-1])

    # Hydrate Outliner grouping preferences from persisted CaptureSettings once per session
    if not wb.get("_grouping_hydrated"):
        g_norm_init = normalize_outliner_grouping(
            getattr(capture_mgr.settings, "outliner_group_mode", "auto"),
            getattr(capture_mgr.settings, "outliner_custom_levels", list(DEFAULT_AUTO_LEVELS)),
            getattr(capture_mgr.settings, "outliner_smart_collapse", True),
        )
        wb["group_mode"] = g_norm_init["mode"]
        wb["custom_levels"] = list(g_norm_init["custom_levels"])
        wb["smart_collapse"] = bool(g_norm_init["smart_collapse"])
        wb["_grouping_hydrated"] = True

    def _active_laft_preset() -> str:
        raw = ui_state.get("laft_preset") or wb.get("laft_preset") or getattr(capture_mgr.settings, "laft_preset", DEFAULT_LAFT_PRESET)
        norm = normalize_laft_preset(raw)
        wb["laft_preset"] = norm
        ui_state["laft_preset"] = norm
        return norm

    def _set_laft_preset(new_preset: str) -> str:
        norm = normalize_laft_preset(new_preset)
        wb["laft_preset"] = norm
        ui_state["laft_preset"] = norm
        capture_mgr.settings.laft_preset = norm
        try:
            capture_mgr.save_settings()
        except Exception:
            pass
        return norm

    def _persist_outliner_grouping() -> None:
        g_norm = normalize_outliner_grouping(
            wb.get("group_mode", "auto"),
            wb.get("custom_levels"),
            wb.get("smart_collapse", True),
        )
        wb["group_mode"] = g_norm["mode"]
        wb["custom_levels"] = list(g_norm["custom_levels"])
        wb["smart_collapse"] = bool(g_norm["smart_collapse"])
        capture_mgr.settings.outliner_group_mode = g_norm["mode"]
        capture_mgr.settings.outliner_custom_levels = list(g_norm["custom_levels"])
        capture_mgr.settings.outliner_smart_collapse = bool(g_norm["smart_collapse"])
        try:
            capture_mgr.save_settings()
        except Exception:
            pass

    def get_visible_tree() -> dict[str, Any]:
        sd_map = _index_setting_def_map(wb_data["ref_data"])
        local_aid = str(wb_data["ref_data"].get("local_author_id") or "")
        filtered = [
            c
            for c in wb_data["cases"]
            if _case_matches_filters(
                c,
                wb["active_facets"],
                wb["search"],
                sd_map,
                author_filter=str(wb.get("author_filter") or "all"),
                local_author_id=local_aid,
            )
        ]
        setting_defs = wb_data["ref_data"].get("application_setting_defs")
        tree = build_outliner_tree(
            filtered,
            mode=str(wb.get("group_mode") or "auto"),
            custom_levels=wb.get("custom_levels"),
            smart_collapse=bool(wb.get("smart_collapse", True)),
            ref_data=wb_data["ref_data"],
            dark_mode=dark_mode,
        )
        if setting_defs:
            for node in tree["nodes_by_id"].values():
                if len(node["cases"]) > 1:
                    node["cases"] = sort_cases_by_setting_order(node["cases"], setting_defs)
                if len(node["all_cases"]) > 1:
                    node["all_cases"] = sort_cases_by_setting_order(node["all_cases"], setting_defs)
        return tree

    def _layout_sig(tree: dict[str, Any]) -> tuple[Any, ...]:
        def _node_sig(n: dict[str, Any]) -> tuple[Any, ...]:
            nid = str(n["node_id"])
            return (
                nid,
                nid in wb["collapsed_groups"],
                tuple(int(c["id"]) for c in n["cases"]),
                tuple(_node_sig(ch) for ch in n["children"]),
            )

        return (
            int(tree.get("max_group_depth") or 0),
            tuple(_node_sig(r) for r in tree.get("roots") or ()),
        )

    def active_facet_count() -> int:
        return sum(len(s) for s in wb["active_facets"].values())

    # Validate current selection against active project data
    def normalize_selection() -> None:
        sel = wb["sel"]
        lvl = sel.get("level", 1)
        cases_by_id = wb_data["cases_by_id"]
        if not wb_data["cases"]:
            sel["level"] = 0
            sel["group_key"] = None
            sel["case_id"] = None
            sel["run_id"] = None
            return
        if lvl == 0:
            sel["group_key"] = None
            sel["case_id"] = None
            sel["run_id"] = None
            return
        if lvl == 3:
            tc = cases_by_id.get(sel.get("case_id"))
            if not tc:
                lvl = 1
            elif not any(rs["id"] == sel.get("run_id") for rs in tc.get("run_summaries") or []):
                sel["level"] = 2
                sel["run_id"] = None
                return
        if lvl == 2:
            if sel.get("case_id") not in cases_by_id:
                lvl = 1
        if lvl == 1:
            tree = get_visible_tree()
            nodes_by_id = tree["nodes_by_id"]
            roots = tree["roots"]
            if roots:
                if sel.get("group_key") not in nodes_by_id:
                    sel["group_key"] = roots[0]["node_id"]
            else:
                sel["group_key"] = None
            sel["level"] = 1

    normalize_selection()

    project_root_refresher: dict[str, Callable[[], None]] = {}
    group_header_refreshers: dict[str, Callable[[], None]] = {}
    case_row_refreshers: dict[int, Callable[[], None]] = {}
    safe_tree_ref: dict[str, Callable[[], None]] = {}
    safe_detail_ref: dict[str, Callable[[], None]] = {}
    safe_protocol_ref: dict[str, Callable[[], None]] = {}
    safe_facets_refs: dict[str, Callable[[], None]] = {}
    safe_warn_btn_ref: dict[str, Callable[[], None]] = {}
    active_l2_ref: dict[str, Any] = {"cid": None, "update": None}
    active_l2_live_ref: dict[str, Any] = {
        "cid": None,
        "push": None,
        "clear": None,
        "hide_badge": None,
        "has_chart": False,
        "metric": None,
        "mode": None,
    }
    wb_client = current_client()

    def _restore_tree_scroll() -> None:
        if wb_client is not None and not getattr(wb_client, "is_deleted", False):
            wb_client.run_javascript(f"window.__llRestoreOlScroll && window.__llRestoreOlScroll({pid_int});")

    def _refresh_outliner_full() -> None:
        fn = safe_tree_ref.get("fn")
        if fn is not None:
            fn()

    def _refresh_detail_safe() -> None:
        fn = safe_detail_ref.get("fn")
        if fn is not None:
            fn()

    def _refresh_protocol_safe() -> None:
        fn = safe_protocol_ref.get("fn")
        if fn is not None:
            fn()

    def _refresh_selection_visuals(prev_sel: dict[str, Any], new_sel: dict[str, Any]) -> None:
        """Update ONLY the previously-selected and newly-selected outliner rows instead of rebuilding all cases."""
        touched_root = prev_sel.get("level") == 0 or new_sel.get("level") == 0
        touched_groups: set[str] = set()
        touched_cases: set[int] = set()
        for s in (prev_sel, new_sel):
            if s.get("level") == 1 and s.get("group_key"):
                touched_groups.add(str(s["group_key"]))
            if s.get("case_id") is not None:
                touched_cases.add(int(s["case_id"]))

        missing = (
            (touched_root and "fn" not in project_root_refresher)
            or any(gk not in group_header_refreshers for gk in touched_groups)
            or any(cid not in case_row_refreshers for cid in touched_cases)
        )
        if missing:
            _refresh_outliner_full()
            return
        if touched_root and "fn" in project_root_refresher:
            project_root_refresher["fn"]()
        for gk in touched_groups:
            group_header_refreshers[gk]()
        for cid in touched_cases:
            case_row_refreshers[cid]()

    def on_case_saved(payload: dict[str, Any]) -> None:
        ui_state["last_template"] = dict(payload)
        if capture_mgr.armed_case_id is not None:
            capture_mgr.sync_overlay_state(refresh_case=True)
        on_data_changed()

    def select_level0() -> None:
        prev_sel = dict(wb["sel"])
        wb["sel"] = {"level": 0, "group_key": None, "case_id": None, "run_id": None}
        _refresh_selection_visuals(prev_sel, wb["sel"])
        _refresh_protocol_safe()
        _refresh_detail_safe()

    def _toggle_quick_arm_project_root() -> None:
        cur_proj = wb_data["proj"]
        p_name = str(cur_proj.get("name") or f"Project #{pid_int}")
        disarmed_set: set[int] = ui_state.setdefault("quick_arm_disarmed_projects", set())
        if capture_mgr.is_project_root_armed(pid_int):
            disarmed_set.add(pid_int)
            if on_smart_arm_project_root is not None:
                on_smart_arm_project_root(None, "")
            else:
                capture_mgr.disarm()
                _refresh_arm_state(None, None)
        else:
            disarmed_set.discard(pid_int)
            if on_smart_arm_project_root is not None:
                on_smart_arm_project_root(pid_int, p_name)
            else:
                capture_mgr.arm_project_root(pid_int, p_name)
                _refresh_arm_state(None, None)

    def select_level1(group_key: str) -> None:
        prev_sel = dict(wb["sel"])
        wb["sel"] = {"level": 1, "group_key": group_key, "case_id": None, "run_id": None}
        _refresh_selection_visuals(prev_sel, wb["sel"])
        _refresh_protocol_safe()
        _refresh_detail_safe()

    def select_level2(case_id: int) -> None:
        prev_sel = dict(wb["sel"])
        wb["sel"] = {"level": 2, "group_key": wb["sel"].get("group_key"), "case_id": int(case_id), "run_id": None}
        _refresh_selection_visuals(prev_sel, wb["sel"])
        _refresh_protocol_safe()
        _refresh_detail_safe()

    def select_level3(case_id: int, run_id: int) -> None:
        prev_sel = dict(wb["sel"])
        wb["collapsed_cases"].discard(int(case_id))
        wb["sel"] = {"level": 3, "group_key": wb["sel"].get("group_key"), "case_id": int(case_id), "run_id": int(run_id)}
        _refresh_selection_visuals(prev_sel, wb["sel"])
        _refresh_protocol_safe()
        _refresh_detail_safe()

    pending_mutations: set[str] = set()

    async def guarded_arm_case(case_id: int | None, *, focus_after: bool = False) -> None:
        """Pre-arm restart guard: check live game process against active runs before arming."""
        if case_id is None:
            on_smart_arm(None)
            return
        cid_target = int(case_id)
        m_key = f"guard_arm:{cid_target}"
        if m_key in pending_mutations:
            return
        pending_mutations.add(m_key)
        client = current_client()
        try:
            conflict = await run.io_bound(services.check_live_session_conflict, pid_int, cid_target)
        except Exception:
            conflict = None
        finally:
            pending_mutations.discard(m_key)

        if client is not None and getattr(client, "is_deleted", False):
            return
        if conflict is None:
            if client is not None:
                with client:
                    on_smart_arm(cid_target)
            else:
                on_smart_arm(cid_target)
            if focus_after:
                select_level2(cid_target)
            return

        proc = conflict.process
        proc_line = f"{proc.exe} · PID {proc.pid} · started {proc.start_time_str}"
        title_txt = (
            "Same Game Launch Already Captured"
            if conflict.kind == "same_case"
            else "Game Not Restarted Between Cases"
        )
        target_ctx = client if client is not None else wb_client
        if target_ctx is None or getattr(target_ctx, "is_deleted", False):
            return
        with target_ctx:
            with ui.dialog() as dlg, ui.card().classes("ll-dialog w-full max-w-md p-5 gap-3"):
                with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("warning_amber", size="20px").classes("ll-text-warning")
                        ui.label(title_txt).classes("text-base font-semibold ll-text")
                    ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

                with ui.column().classes("w-full ll-callout ll-callout-warn gap-1"):
                    ui.label(proc_line).classes("ll-num text-xs font-semibold ll-text")
                    ui.label(conflict.summary).classes("text-xs ll-text-warning font-medium")

                ui.label(conflict.detail).classes("text-xs ll-text-muted leading-snug")

                def _arm_anyway() -> None:
                    dlg.close()
                    on_smart_arm(cid_target)
                    if focus_after:
                        select_level2(cid_target)

                with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
                    ui.button("Arm Anyway", color=None, on_click=_arm_anyway).props("dense no-caps").classes(
                        "ll-btn-warn text-xs px-3"
                    )
                    ui.button("Cancel (Restart Game First)", on_click=dlg.close).props("dense no-caps").classes(
                        "ll-btn-primary text-xs px-3"
                    )

            dlg.open()

    async def discard_run(case_id: int, run_id: int, *, rearm: bool, btn: Any = None) -> None:
        m_key = f"discard_run:{int(run_id)}"
        if m_key in pending_mutations:
            return
        pending_mutations.add(m_key)
        client = current_client()
        if btn is not None:
            btn.props("loading")
            btn.disable()
        try:
            await run.io_bound(services.delete_test_run, int(run_id))
        except Exception as exc:
            if btn is not None and not getattr(btn, "is_deleted", False):
                btn.props(remove="loading")
                btn.enable()
            safe_notify(f"Failed to discard run: {exc}", client=client, type="negative")
            return
        finally:
            pending_mutations.discard(m_key)

        capture_mgr.forget_run(int(run_id))
        wb["sel"] = {"level": 2, "group_key": wb["sel"].get("group_key"), "case_id": int(case_id), "run_id": None}
        if rearm:
            if client is not None and not getattr(client, "is_deleted", False):
                with client:
                    on_smart_arm(case_id)
            else:
                on_smart_arm(case_id)
            safe_notify(f"Discarded run & kept Case #{case_id} armed", client=client, type="info")
        else:
            safe_notify(f"Discarded run from Case #{case_id}", client=client, type="info")
        _notify_case_mutated({int(case_id)}, structural=False)

    undo_receipts: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _show_undo_move_toast(receipt: dict[str, Any], *, client: Any = None) -> None:
        token = secrets.token_hex(6)
        undo_receipts[token] = receipt
        while len(undo_receipts) > 20:
            undo_receipts.popitem(last=False)

        run_lbl = str(receipt.get("run_label") or f"Run #{receipt.get('run_id')}")
        src_cid = int(receipt["source_case_id"])
        tgt_cid = int(receipt["target_case_id"])
        comp_n = int(receipt.get("companion_count") or 0)
        comp_txt = " (+ companion)" if comp_n == 1 else (f" (+ {comp_n} companions)" if comp_n > 1 else "")
        msg = f"Moved {run_lbl} from #{src_cid} → #{tgt_cid}{comp_txt}"

        target_ctx = client if (client is not None and not getattr(client, "is_deleted", False)) else wb_client
        if target_ctx is None or getattr(target_ctx, "is_deleted", False):
            return
        with target_ctx:
            ui.notification(
                msg,
                type="positive",
                timeout=9.0,
                close_button=True,
                actions=[
                    {
                        "label": "Undo",
                        "color": "white",
                        ":handler": (
                            "() => { const t = document.getElementById('ll-ol-tree-scroll'); "
                            f"if (t) t.dispatchEvent(new CustomEvent('ll_undo_move', {{ detail: {{ token: '{token}' }} }})); }}"
                        ),
                    }
                ],
            )

    async def move_run_to_case(run_id: int, target_case_id: int) -> None:
        rid = int(run_id)
        tgt_cid = int(target_case_id)
        m_key = f"move_run:{rid}"
        if m_key in pending_mutations:
            return
        pending_mutations.add(m_key)
        client = current_client()
        try:
            receipt = await run.io_bound(services.reassign_run_to_case, rid, tgt_cid)
        except Exception as exc:
            safe_notify(f"Failed to move run: {exc}", client=client, type="negative")
            return
        finally:
            pending_mutations.discard(m_key)

        if receipt.get("noop"):
            return

        src_cid = int(receipt["source_case_id"])
        wb["collapsed_cases"].discard(tgt_cid)
        if wb["sel"].get("level") == 3 and wb["sel"].get("run_id") == rid:
            wb["sel"]["case_id"] = tgt_cid

        _notify_case_mutated({src_cid, tgt_cid}, structural=False)
        _show_undo_move_toast(receipt, client=client)

    async def undo_run_move(token: str) -> None:
        receipt = undo_receipts.pop(str(token or ""), None)
        if not receipt:
            return
        m_key = f"undo_move:{token}"
        if m_key in pending_mutations:
            return
        pending_mutations.add(m_key)
        client = current_client()
        try:
            res = await run.io_bound(services.undo_run_reassignment, receipt)
        except Exception as exc:
            safe_notify(f"Failed to undo move: {exc}", client=client, type="negative")
            return
        finally:
            pending_mutations.discard(m_key)

        if not res.get("undone"):
            safe_notify("Could not undo move (record may have been removed).", client=client, type="warning")
            return

        src_cid = int(receipt["source_case_id"])
        tgt_cid = int(receipt["target_case_id"])
        rid = int(receipt.get("run_id") or 0)
        wb["collapsed_cases"].discard(src_cid)
        if wb["sel"].get("level") == 3 and wb["sel"].get("run_id") == rid:
            wb["sel"]["case_id"] = src_cid

        _notify_case_mutated({src_cid, tgt_cid}, structural=False)
        safe_notify("Move undone", client=client, type="info")

    def open_run_note_dialog(
        case_id: int,
        run_id: int,
        *,
        run_label: str = "",
        current_note: str | None = None,
    ) -> None:
        cid_n = int(case_id)
        rid_n = int(run_id)
        # Resolve latest note from in-memory wb_data if caller passed None explicitly or stale text
        resolved_note = current_note
        if resolved_note is None:
            tc_n = wb_data["cases_by_id"].get(cid_n)
            if isinstance(tc_n, dict):
                rs_n = next((x for x in (tc_n.get("run_summaries") or ()) if int(x["id"]) == rid_n), None)
                if isinstance(rs_n, dict):
                    resolved_note = rs_n.get("note")
        prev_info = format_run_note_preview(resolved_note)
        title_run = run_label or f"Run #{rid_n}"
        saving_flag: dict[str, bool] = {"busy": False}

        with ui.dialog() as dlg, ui.card().classes("ll-dialog w-full max-w-md p-4 gap-3"):
            with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
                with ui.row().classes("items-center gap-1.5 min-w-0"):
                    ui.icon("edit_note", size="18px").classes("ll-text-accent shrink-0")
                    ui.label(f"{title_run} Note · #{cid_n}").classes("text-sm font-semibold ll-text truncate")
                ui.button(icon="close", color=None, on_click=dlg.close).props("flat round dense size=xs").classes(
                    "ll-btn-ghost"
                )

            note_in = ui.textarea(
                value=prev_info["tooltip"],
                placeholder="Add context for this run (e.g., thermal soak, background app, scene detail)...",
            ).props("outlined autofocus rows=4 autogrow").classes("w-full text-xs")

            async def _commit_note(new_val: str | None) -> None:
                if saving_flag["busy"]:
                    return
                saving_flag["busy"] = True
                client = current_client()
                try:
                    res = await run.io_bound(services.update_run_note, rid_n, new_val)
                except Exception as exc:
                    saving_flag["busy"] = False
                    safe_notify(f"Could not save run note: {exc}", client=client, type="negative")
                    return
                dlg.close()
                _notify_case_mutated({cid_n}, structural=False)
                safe_notify(
                    "Run note saved" if res.get("has_note") else "Run note cleared",
                    client=client,
                    type="positive" if res.get("has_note") else "info",
                )

            note_in.on("keydown.ctrl.enter.prevent", lambda: _commit_note(note_in.value))
            note_in.on("keydown.meta.enter.prevent", lambda: _commit_note(note_in.value))

            with ui.row().classes("w-full items-center justify-between pt-1"):
                if prev_info["has_note"]:
                    ui.button(
                        "Clear Note",
                        color=None,
                        on_click=lambda: _commit_note(None),
                    ).props("flat dense no-caps").classes("ll-btn-ghost ll-text-danger text-xs px-2")
                else:
                    ui.label("Ctrl+Enter to save").classes("text-[0.6875rem] ll-text-subtle")
                with ui.row().classes("items-center gap-1.5"):
                    ui.button("Cancel", color=None, on_click=dlg.close).props("flat dense no-caps").classes(
                        "ll-btn-ghost text-xs px-2.5"
                    )
                    ui.button(
                        "Save",
                        color=None,
                        on_click=lambda: _commit_note(note_in.value),
                    ).props("dense no-caps").classes("ll-btn-primary text-xs px-3")

        dlg.open()

    def open_move_run_dialog(
        source_case_id: int,
        run_id: int,
        *,
        run_label: str = "",
        misplaced: dict[str, Any] | None = None,
    ) -> None:
        src_cid = int(source_case_id)
        rid = int(run_id)
        src_tc = wb_data["cases_by_id"].get(src_cid)
        src_app_id = int(src_tc.get("application_id") or 0) if src_tc else 0

        all_other_cases = [c for c in wb_data["cases"] if int(c["id"]) != src_cid]
        if not all_other_cases:
            ui.notify("No other test cases in this project to move this run into.", type="info")
            return

        cand_info: dict[int, dict[str, Any]] = {}
        suggested_cid: int | None = None
        if isinstance(misplaced, dict) and misplaced.get("severity") == "misplaced_likely":
            raw_sug = misplaced.get("suggested_case_id")
            if raw_sug is not None:
                suggested_cid = int(raw_sug)
            for c_item in misplaced.get("candidates") or ():
                if isinstance(c_item, dict) and c_item.get("case_id") is not None:
                    cand_info[int(c_item["case_id"])] = c_item

        has_multiple_apps = len({int(c.get("application_id") or 0) for c in wb_data["cases"]}) > 1
        sug_tc = wb_data["cases_by_id"].get(suggested_cid) if suggested_cid is not None else None
        sug_diff_app = bool(sug_tc and src_app_id and int(sug_tc.get("application_id") or 0) != src_app_id)
        picker_state: dict[str, Any] = {
            "query": "",
            "show_all_apps": sug_diff_app or not src_app_id,
        }
        target_cnt = int(wb_data["proj"].get("target_runs_per_case") or 3)
        title_run = run_label or f"Run #{rid}"

        with ui.dialog() as dlg, ui.card().classes("ll-dialog w-full max-w-lg p-4 gap-3"):
            with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
                with ui.row().classes("items-center gap-2 min-w-0"):
                    ui.icon("drive_file_move", size="18px").classes("ll-text-accent shrink-0")
                    ui.label(f"Move {title_run} from Case #{src_cid}").classes(
                        "text-sm font-semibold ll-text truncate"
                    )
                ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

            if isinstance(misplaced, dict) and misplaced.get("severity") == "misplaced_likely" and misplaced.get("reasons"):
                with ui.column().classes("w-full ll-callout ll-callout-warn gap-0.5 py-1.5 px-2.5"):
                    for rsn in misplaced["reasons"][:3]:
                        ui.label(str(rsn)).classes("text-[0.72rem] ll-text-warning leading-snug")

            with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                search_in = ui.input(placeholder="Search cases by #ID, scene, tech, profile…").props(
                    "dense outlined clearable autofocus"
                ).classes("flex-1 text-xs")
                if has_multiple_apps:
                    all_apps_cb = ui.checkbox("Show all apps", value=picker_state["show_all_apps"]).props(
                        "dense"
                    ).classes("text-xs shrink-0")
                else:
                    all_apps_cb = None

            @ui.refreshable
            def _case_picker_list() -> None:
                q_low = str(picker_state["query"] or "").strip().lower()
                show_all = bool(picker_state["show_all_apps"])
                visible: list[dict[str, Any]] = []
                for c in all_other_cases:
                    if not show_all and src_app_id and int(c.get("application_id") or 0) != src_app_id:
                        continue
                    if q_low:
                        hay = " ".join(
                            str(x or "")
                            for x in (
                                f"#{c['id']}",
                                c.get("app_title"),
                                c.get("scene_name"),
                                c.get("app_preset_name"),
                                c.get("tech_stack_label"),
                                c.get("component_profiles_badge"),
                                c.get("gpu_driver_version"),
                            )
                        ).lower()
                        if q_low not in hay:
                            continue
                    visible.append(c)

                # Pin suggested case and top Tier 1 candidates first
                cand_rank = {
                    int(ci["case_id"]): idx
                    for idx, ci in enumerate((misplaced or {}).get("candidates") or ())
                    if isinstance(ci, dict) and ci.get("case_id") is not None
                }
                visible.sort(
                    key=lambda c: (
                        0 if (suggested_cid is not None and int(c["id"]) == suggested_cid) else 1,
                        cand_rank.get(int(c["id"]), 999),
                        int(c["id"]),
                    )
                )

                if not visible:
                    ui.label("No matching cases found.").classes("text-xs ll-text-subtle py-6 text-center w-full")
                    return

                with ui.column().classes("w-full gap-1 max-h-80 overflow-y-auto pr-0.5"):
                    for c in visible:
                        tcid = int(c["id"])
                        c_meta = cand_info.get(tcid)
                        is_sug = suggested_cid is not None and tcid == suggested_cid
                        is_diff_app = bool(src_app_id and int(c.get("application_id") or 0) != src_app_id)
                        run_cnt = int(c.get("run_count") or 0)

                        async def _pick_target(_e: Any = None, xtid: int = tcid) -> None:
                            dlg.close()
                            await move_run_to_case(rid, xtid)

                        row_cls = (
                            "w-full ll-flat-row px-2.5 py-2 cursor-pointer flex flex-col gap-1 rounded-[2px] "
                            + ("ll-callout-warn" if is_sug else "")
                        )
                        with ui.element("div").classes(row_cls).on("click", _pick_target):
                            with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                                with ui.row().classes("items-center gap-1.5 min-w-0 flex-1 flex-nowrap"):
                                    ui.label(f"#{tcid}").classes("ll-num text-xs font-semibold ll-text shrink-0")
                                    with ui.element("div").classes("min-w-0 flex-1 overflow-hidden"):
                                        render_pipeline_tech_tags(c, invariants=None, dark_mode=dark_mode)
                                with ui.row().classes("items-center gap-1 shrink-0 flex-nowrap"):
                                    if is_sug:
                                        ui.label("Suggested").classes("ll-badge ll-badge-misplaced text-[0.625rem]")
                                    elif c_meta is not None:
                                        ui.label("Candidate").classes("ll-badge ll-badge-info text-[0.625rem]")
                                    if is_diff_app:
                                        ui.label(str(c.get("app_title") or "Other app")).classes(
                                            "ll-badge ll-badge-neutral text-[0.6rem] max-w-[110px] truncate"
                                        )
                                    ui.label(f"{run_cnt}/{target_cnt}").classes(
                                        "ll-num text-[0.6875rem] "
                                        + ("ll-text-positive font-semibold" if run_cnt >= target_cnt else "ll-text-muted")
                                    )
                            sub_bits = [
                                str(x).strip()
                                for x in (
                                    c.get("scene_name"),
                                    c.get("component_profiles_badge"),
                                    c.get("app_preset_name"),
                                    c.get("gpu_driver_version"),
                                )
                                if str(x or "").strip()
                            ]
                            if sub_bits:
                                ui.label(" · ".join(sub_bits)).classes("text-[0.6875rem] ll-text-muted truncate w-full")
                            if c_meta and c_meta.get("matched_signals"):
                                match_line = "Matches: " + " · ".join(str(s) for s in c_meta["matched_signals"][:3])
                                if c_meta.get("tier2_corroborated"):
                                    match_line += " · Perf aligns"
                                ui.label(match_line).classes("text-[0.66rem] ll-text-warning truncate w-full")

            _case_picker_list()
            safe_picker_refresh = guard_refreshable(_case_picker_list)

            def _on_q_change(e: Any) -> None:
                picker_state["query"] = str(e.value or "")
                safe_picker_refresh()

            search_in.on_value_change(_on_q_change)
            if all_apps_cb is not None:
                def _on_all_apps(e: Any) -> None:
                    picker_state["show_all_apps"] = bool(e.value)
                    safe_picker_refresh()

                all_apps_cb.on_value_change(_on_all_apps)

        dlg.open()

    def delete_case(tc: dict[str, Any]) -> None:
        async def _do_delete() -> None:
            client = current_client()
            cid_del = int(tc["id"])
            if capture_mgr.armed_case_id == cid_del:
                capture_mgr.arm_case(None)
            await run.io_bound(services.delete_test_case, cid_del)
            if wb["sel"].get("case_id") == cid_del:
                wb["sel"] = {"level": 1, "group_key": None, "case_id": None, "run_id": None}
            safe_notify(f"Deleted test case #{cid_del}", client=client, type="info")
            on_data_changed()

        del_detail = format_case_short_label(tc)
        del_sub = f"{tc['tested_app']} · {del_detail}" if del_detail else str(tc["tested_app"])
        confirm_dialog(
            f'Delete test case #{tc["id"]} ({del_sub}) and all its runs?',
            _do_delete,
        )

    def _render_baseline_badge(is_explicit: bool, is_auto: bool) -> None:
        if is_explicit:
            ui.html(
                '<span class="ll-base-badge ll-base-badge--explicit" title="Explicit baseline">'
                '<span class="material-icons" style="font-size:10px;line-height:1;">anchor</span>BASE</span>',
                sanitize=False,
            )
        elif is_auto:
            ui.html(
                '<span class="ll-base-badge ll-base-badge--auto" '
                'title="Auto-detected baseline (sole empty-pipeline case in group)">'
                '<span class="material-icons" style="font-size:10px;line-height:1;">anchor</span>BASE</span>',
                sanitize=False,
            )

    async def set_baseline_for_case(case_id: int, sibling_case_ids: tuple[int, ...] | list[int] | None = None) -> None:
        cid_b = int(case_id)
        m_key = f"baseline:{cid_b}"
        if m_key in pending_mutations:
            return
        pending_mutations.add(m_key)
        client = current_client()
        sib_list = [int(s) for s in (sibling_case_ids or ())]
        try:
            res = await run.io_bound(services.set_case_baseline, cid_b, sib_list)
        except Exception as exc:
            safe_notify(f"Failed to set baseline: {exc}", client=client, type="negative")
            return
        finally:
            pending_mutations.discard(m_key)
        affected = {cid_b, *sib_list, *(int(x) for x in (res.get("cleared_case_ids") or ()))}
        _notify_case_mutated(affected, structural=False)
        safe_notify(f"Set #{cid_b} as baseline", client=client, type="positive")

    async def clear_baseline_for_case(case_id: int, sibling_case_ids: tuple[int, ...] | list[int] | None = None) -> None:
        cid_b = int(case_id)
        m_key = f"baseline:{cid_b}"
        if m_key in pending_mutations:
            return
        pending_mutations.add(m_key)
        client = current_client()
        sib_list = [int(s) for s in (sibling_case_ids or ())]
        try:
            await run.io_bound(services.clear_case_baseline, cid_b)
        except Exception as exc:
            safe_notify(f"Failed to clear baseline: {exc}", client=client, type="negative")
            return
        finally:
            pending_mutations.discard(m_key)
        affected = {cid_b, *sib_list}
        _notify_case_mutated(affected, structural=False)
        safe_notify(f"Cleared explicit baseline on #{cid_b}", client=client, type="info")

    # =========================================================================
    # MASTER-DETAIL SPLIT PANE
    # =========================================================================
    with ui.element("div").classes("ll-wb-split"):
        # ---------------------------------------------------------------------
        # LEFT PANE: HIERARCHICAL OUTLINER (resizable, default ~360px)
        # ---------------------------------------------------------------------
        with ui.element("aside").classes("ll-ol-pane ll-ol-pane--resizable").props('id="ll-wb-outliner"'):
            # Outliner Controls
            with ui.element("div").classes("ll-ol-controls"):
                with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                    ui.label("Group:").classes("text-[0.6875rem] ll-text-muted shrink-0")

                    safe_group_ctrl_ref: dict[str, Callable[[], None]] = {}

                    def _apply_grouping_update() -> None:
                        _persist_outliner_grouping()
                        wb["collapsed_groups"].clear()
                        if wb["sel"]["level"] == 1:
                            wb["sel"]["group_key"] = None
                            normalize_selection()
                        fn_gc = safe_group_ctrl_ref.get("fn")
                        if fn_gc is not None:
                            fn_gc()
                        _refresh_outliner_full()
                        if wb["sel"]["level"] == 1:
                            _refresh_detail_safe()

                    @ui.refreshable
                    def group_mode_control() -> None:
                        g_cfg = normalize_outliner_grouping(
                            wb.get("group_mode", "auto"),
                            wb.get("custom_levels"),
                            wb.get("smart_collapse", True),
                        )
                        is_auto = g_cfg["mode"] == "auto"
                        custom_chain = " › ".join(OUTLINER_DIMENSION_LABELS[lv] for lv in g_cfg["custom_levels"])
                        auto_tip = "Auto hierarchy: HW Config › App · Cap › App Preset › Scene › HW Profile (auto-collapses single-value tiers)"
                        custom_tip = (
                            f"Custom hierarchy: {custom_chain}"
                            + (" (smart collapse ON)" if g_cfg["smart_collapse"] else " (smart collapse OFF)")
                        )

                        def _pick_auto() -> None:
                            if wb.get("group_mode") != "auto":
                                wb["group_mode"] = "auto"
                                _apply_grouping_update()

                        with ui.row().classes("ll-seg-group items-center gap-0 flex-nowrap flex-1 min-w-0"):
                            ui.button(
                                "Auto",
                                color=None,
                                on_click=_pick_auto,
                            ).props("dense no-caps").classes(
                                ("ll-btn-primary" if is_auto else "ll-btn-secondary") + " text-[0.6875rem] px-2 shrink-0"
                            ).tooltip(auto_tip)

                            cust_lbl = "Custom" if is_auto else custom_chain
                            with ui.button(
                                cust_lbl,
                                icon="tune",
                                color=None,
                            ).props("dense no-caps").classes(
                                ("ll-btn-secondary" if is_auto else "ll-btn-primary")
                                + " text-[0.6875rem] px-2 flex-1 min-w-0 truncate"
                            ).tooltip(custom_tip):
                                with ui.menu().classes("ll-dialog p-3").style("width: 21rem; max-width: 92vw;") as cust_menu:
                                    @ui.refreshable
                                    def _custom_builder_body() -> None:
                                        cur_cfg = normalize_outliner_grouping(
                                            wb.get("group_mode", "auto"),
                                            wb.get("custom_levels"),
                                            wb.get("smart_collapse", True),
                                        )
                                        enabled_lvs = list(cur_cfg["custom_levels"])
                                        disabled_lvs = [d for d in OUTLINER_GROUP_DIMENSIONS if d not in enabled_lvs]

                                        def _set_custom(new_lvs: list[str], new_collapse: bool | None = None) -> None:
                                            wb["group_mode"] = "custom"
                                            wb["custom_levels"] = list(new_lvs) or ["app_cap"]
                                            if new_collapse is not None:
                                                wb["smart_collapse"] = bool(new_collapse)
                                            _persist_outliner_grouping()
                                            wb["collapsed_groups"].clear()
                                            if wb["sel"]["level"] == 1:
                                                wb["sel"]["group_key"] = None
                                                normalize_selection()
                                            _custom_builder_body.refresh()
                                            fn_gc = safe_group_ctrl_ref.get("fn")
                                            if fn_gc is not None:
                                                fn_gc()
                                            _refresh_outliner_full()
                                            if wb["sel"]["level"] == 1:
                                                _refresh_detail_safe()

                                        def _reset_auto() -> None:
                                            wb["group_mode"] = "auto"
                                            wb["custom_levels"] = list(DEFAULT_AUTO_LEVELS)
                                            wb["smart_collapse"] = True
                                            cust_menu.close()
                                            _apply_grouping_update()

                                        with ui.column().classes("w-full gap-2"):
                                            with ui.row().classes("w-full items-center justify-between pb-1.5 ll-divider-b"):
                                                ui.label("CUSTOM HIERARCHY").classes(
                                                    "text-[0.6875rem] font-semibold uppercase tracking-wider ll-text"
                                                )
                                                ui.button(
                                                    "Reset to Auto",
                                                    color=None,
                                                    on_click=_reset_auto,
                                                ).props("flat dense no-caps").classes("text-[0.6875rem] ll-text-accent px-1")

                                            with ui.column().classes("w-full gap-1"):
                                                for idx_l, dim_k in enumerate(enabled_lvs):
                                                    with ui.row().classes("w-full items-center justify-between gap-1 py-0.5"):
                                                        def _toggle_off(e: Any, dk: str = dim_k) -> None:
                                                            if not bool(e.value) and len(enabled_lvs) > 1:
                                                                _set_custom([x for x in enabled_lvs if x != dk])

                                                        cb = ui.checkbox(
                                                            OUTLINER_DIMENSION_LABELS[dim_k],
                                                            value=True,
                                                            on_change=_toggle_off,
                                                        ).props("dense size=xs").classes("text-xs ll-text")
                                                        if len(enabled_lvs) <= 1:
                                                            cb.disable()

                                                        with ui.row().classes("items-center gap-0.5 shrink-0"):
                                                            def _move_lv(i_from: int = idx_l, delta: int = -1) -> None:
                                                                i_to = i_from + delta
                                                                if 0 <= i_to < len(enabled_lvs):
                                                                    nxt = list(enabled_lvs)
                                                                    nxt[i_from], nxt[i_to] = nxt[i_to], nxt[i_from]
                                                                    _set_custom(nxt)

                                                            up_b = ui.button(
                                                                icon="arrow_upward",
                                                                color=None,
                                                                on_click=lambda i=idx_l: _move_lv(i, -1),
                                                            ).props("flat round dense size=xs").classes("ll-btn-ghost")
                                                            if idx_l == 0:
                                                                up_b.disable()
                                                            dn_b = ui.button(
                                                                icon="arrow_downward",
                                                                color=None,
                                                                on_click=lambda i=idx_l: _move_lv(i, 1),
                                                            ).props("flat round dense size=xs").classes("ll-btn-ghost")
                                                            if idx_l == len(enabled_lvs) - 1:
                                                                dn_b.disable()

                                                for dim_k in disabled_lvs:
                                                    with ui.row().classes("w-full items-center justify-between gap-1 py-0.5 opacity-75"):
                                                        def _toggle_on(e: Any, dk: str = dim_k) -> None:
                                                            if bool(e.value):
                                                                _set_custom([*enabled_lvs, dk])

                                                        ui.checkbox(
                                                            OUTLINER_DIMENSION_LABELS[dim_k],
                                                            value=False,
                                                            on_change=_toggle_on,
                                                        ).props("dense size=xs").classes("text-xs ll-text-muted")

                                            ui.separator()
                                            with ui.column().classes("w-full gap-0.5"):
                                                ui.switch(
                                                    "Smart collapse single-value levels",
                                                    value=bool(wb.get("smart_collapse", True)),
                                                    on_change=lambda e: _set_custom(enabled_lvs, bool(e.value)),
                                                ).props("dense size=xs").classes("text-xs ll-text")
                                                ui.label(
                                                    "Skips a tier automatically when all child cases share the same value"
                                                ).classes("text-[0.65rem] ll-text-subtle leading-snug pl-1")

                                    _custom_builder_body()
                                    cust_menu.on("before-show", lambda: _custom_builder_body.refresh())

                    group_mode_control()
                    safe_group_ctrl_ref["fn"] = guard_refreshable(group_mode_control)

                    ui.button(
                        "+ Case",
                        on_click=lambda: open_case_dialog(
                            pid_int,
                            wb_data["ref_data"],
                            on_saved=on_case_saved,
                            template_case=ui_state.get("last_template"),
                            primary_domain=wb_data["proj"].get("primary_domain"),
                        ),
                    ).props("dense no-caps").classes("ll-btn-primary text-[0.6875rem] px-2 shrink-0")
                    ui.button(
                        "+ Plan Matrix",
                        color=None,
                        on_click=lambda: open_matrix_planner_dialog(
                            pid_int,
                            on_created=on_data_changed,
                            primary_domain=wb_data["proj"].get("primary_domain"),
                        ),
                    ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2 shrink-0").tooltip(
                        "Plan an experiment matrix of test case permutations"
                    )

                with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                    def on_search_change(e: Any) -> None:
                        wb["search"] = e.value or ""
                        safe_facets_refs["bar"]()
                        _refresh_outliner_full()
                        if wb["sel"]["level"] == 1:
                            _refresh_detail_safe()

                    search_in = ui.input(
                        value=wb["search"],
                        placeholder="Filter cases, preset, sync, tech...",
                        on_change=on_search_change,
                    ).props("dense outlined clearable").classes("flex-1 min-w-0 text-xs")

                    @ui.refreshable
                    def facets_toggle_btn() -> None:
                        cnt = active_facet_count()
                        lbl = f"Facets ({cnt})" if cnt > 0 else "Facets"
                        cls = "ll-btn-primary" if (wb["facets_open"] or cnt > 0) else "ll-btn-secondary"

                        def toggle_facets() -> None:
                            wb["facets_open"] = not wb["facets_open"]
                            safe_facets_refs["toggle"]()
                            safe_facets_refs["panel"]()

                        ui.button(lbl, on_click=toggle_facets, color=None).props("dense no-caps").classes(
                            f"{cls} text-[0.6875rem] px-2 shrink-0"
                        ).tooltip("Toggle Atomic Facet Filters")

                    facets_toggle_btn()

                    def _current_author_info() -> tuple[str, str]:
                        aid = str(wb_data["ref_data"].get("local_author_id") or "")
                        aname = str(wb_data["ref_data"].get("local_author_name") or "Local User").strip() or "Local User"
                        return aid, aname

                    def _refresh_after_warning_pref_change() -> None:
                        fn_w = safe_warn_btn_ref.get("fn")
                        if fn_w is not None:
                            fn_w()
                        _refresh_outliner_full()
                        _refresh_detail_safe()
                        _refresh_protocol_safe()

                    async def _set_warn_pref(code: str, suppressed_flag: bool) -> None:
                        aid, _ = _current_author_info()
                        client = current_client()
                        try:
                            new_set = await run.io_bound(
                                services.set_warning_suppressed,
                                pid_int,
                                aid,
                                code,
                                bool(suppressed_flag),
                            )
                        except Exception as exc:
                            safe_notify(f"Failed saving warning preference: {exc}", client=client, type="negative")
                            return
                        wb_data["suppressed_warnings"] = set(new_set)
                        _refresh_after_warning_pref_change()

                    async def _reset_all_warn_prefs() -> None:
                        aid, _ = _current_author_info()
                        client = current_client()
                        try:
                            new_set = await run.io_bound(services.reset_suppressed_warnings, pid_int, aid)
                        except Exception as exc:
                            safe_notify(f"Failed resetting warning preferences: {exc}", client=client, type="negative")
                            return
                        wb_data["suppressed_warnings"] = set(new_set)
                        _refresh_after_warning_pref_change()
                        safe_notify("All warnings restored for this project", client=client, type="info")

                    def _render_warning_prefs_body(*, on_close: Callable[[], None] | None = None) -> None:
                        aid, aname = _current_author_info()
                        sup_now = set(wb_data.get("suppressed_warnings") or ())
                        active_cnts = count_project_active_warnings(
                            wb_data["cases"],
                            armed_tuning_verification=capture_mgr.armed_tuning_verification(),
                        )
                        proj_nm = str(wb_data["proj"].get("name") or f"Project #{pid_int}")
                        with ui.column().classes("w-full gap-2"):
                            with ui.row().classes("w-full items-center justify-between gap-2 pb-1.5 ll-divider-b"):
                                ui.label("WARNING VISIBILITY").classes(
                                    "text-[0.6875rem] font-semibold uppercase tracking-wider ll-text"
                                )
                                with ui.row().classes("items-center gap-1"):
                                    if sup_now:
                                        ui.button(
                                            "Reset all",
                                            color=None,
                                            on_click=lambda: _reset_all_warn_prefs(),
                                        ).props("flat dense no-caps").classes("text-[0.6875rem] ll-text-accent px-1")
                                    if on_close is not None:
                                        ui.button(icon="close", on_click=on_close).props(
                                            "flat round dense size=xs"
                                        ).classes("ll-btn-ghost")
                            ui.label(
                                f"For {aname} on {proj_nm} · Still calculated for other viewers"
                            ).classes("text-[0.66rem] ll-text-subtle leading-snug")

                            for tier in WARNING_TIERS:
                                t_key = tier["key"]
                                t_items = [w for w in WARNING_REGISTRY if w["tier"] == t_key]
                                with ui.column().classes("w-full gap-1 pt-1"):
                                    with ui.row().classes("w-full items-center justify-between gap-2"):
                                        ui.label(tier["label"]).classes("ll-facet-label")
                                        if tier.get("hint"):
                                            h_cls = "ll-text-warning" if t_key == "data_integrity" else "ll-text-subtle"
                                            ui.label(tier["hint"]).classes(f"text-[0.625rem] {h_cls}")
                                    for item in t_items:
                                        w_code = item["code"]
                                        is_muted = w_code in sup_now
                                        n_act = int(active_cnts.get(w_code) or 0)
                                        with ui.row().classes(
                                            "w-full items-center justify-between gap-2 py-0.5 flex-nowrap"
                                        ).tooltip(item["description"]):
                                            with ui.row().classes("items-center gap-1.5 min-w-0 flex-1 flex-nowrap"):
                                                ui.icon(item["icon"], size="13px").classes(
                                                    "ll-text-subtle shrink-0" if is_muted else "ll-text-warning shrink-0"
                                                )
                                                ui.label(item["label"]).classes(
                                                    "text-xs truncate " + ("ll-text-subtle line-through" if is_muted else "ll-text")
                                                )
                                                if n_act > 0:
                                                    ui.label(f"{n_act} active").classes(
                                                        "ll-badge ll-badge-neutral ll-num text-[0.6rem] shrink-0"
                                                    )
                                            ui.switch(
                                                value=not is_muted,
                                                on_change=lambda e, xc=w_code: _set_warn_pref(xc, not bool(e.value)),
                                            ).props("dense size=xs color=primary").tooltip(
                                                "Visible — click to mute" if not is_muted else "Muted — click to show"
                                            )

                    def open_warning_visibility_dialog() -> None:
                        with ui.dialog() as w_dlg, ui.card().classes("ll-dialog p-3.5").style("width: 24rem; max-width: 94vw;"):
                            _render_warning_prefs_body(on_close=w_dlg.close)
                        w_dlg.open()

                    @ui.refreshable
                    def warning_visibility_btn() -> None:
                        sup_cnt = len(wb_data.get("suppressed_warnings") or ())
                        _, aname = _current_author_info()
                        if sup_cnt > 0:
                            btn_lbl = f"{sup_cnt} muted"
                            btn_cls = "ll-btn-warn text-[0.6875rem] px-1.5 shrink-0"
                            btn_tip = f"{sup_cnt} warning type{'s' if sup_cnt != 1 else ''} muted for {aname} on this project"
                            btn_ico = "visibility_off"
                        else:
                            btn_lbl = ""
                            btn_cls = "ll-btn-secondary px-1 shrink-0"
                            btn_tip = "Warning visibility (all shown)"
                            btn_ico = "notifications_none"

                        with ui.button(btn_lbl, icon=btn_ico, color=None).props("dense no-caps size=xs").classes(
                            btn_cls
                        ).tooltip(btn_tip):
                            with ui.menu().classes("ll-dialog p-3").style("width: 23rem; max-width: 92vw;") as w_menu:
                                @ui.refreshable
                                def _menu_body() -> None:
                                    _render_warning_prefs_body()

                                _menu_body()
                                w_menu.on("before-show", lambda: _menu_body.refresh())

                    warning_visibility_btn()
                    safe_warn_btn_ref["fn"] = guard_refreshable(warning_visibility_btn)

                    def expand_all() -> None:
                        wb["collapsed_groups"].clear()
                        wb["collapsed_cases"].clear()
                        _refresh_outliner_full()

                    def collapse_all() -> None:
                        tree_now = get_visible_tree()
                        for nid in tree_now["nodes_by_id"].keys():
                            wb["collapsed_groups"].add(str(nid))
                        for tc in wb_data["cases"]:
                            wb["collapsed_cases"].add(int(tc["id"]))
                        _refresh_outliner_full()

                    ui.button(icon="unfold_more", on_click=expand_all, color=None).props("flat dense size=xs").classes(
                        "ll-btn-secondary px-1 shrink-0"
                    ).tooltip("Expand All")
                    ui.button(icon="unfold_less", on_click=collapse_all, color=None).props("flat dense size=xs").classes(
                        "ll-btn-secondary px-1 shrink-0"
                    ).tooltip("Collapse All")

                def reset_filters() -> None:
                    wb["active_facets"] = {}
                    wb["search"] = ""
                    wb["author_filter"] = "all"
                    if search_in.value:
                        search_in.value = ""
                    if author_sel_ref.get("sel") is not None:
                        author_sel_ref["sel"].value = "all"
                    safe_facets_refs["toggle"]()
                    safe_facets_refs["bar"]()
                    safe_facets_refs["panel"]()
                    normalize_selection()
                    _refresh_outliner_full()
                    if wb["sel"]["level"] == 1:
                        _refresh_detail_safe()

                # Progressive-disclosure Author filter (shown only when >1 author exists)
                author_sel_ref: dict[str, Any] = {"sel": None}
                wb_ref_authors: list[dict[str, Any]] = list(wb_data["ref_data"].get("authors") or [])
                wb_case_authors = {
                    str(c.get("author_id") or "") for c in wb_data["cases"] if c.get("author_id")
                }
                wb_is_multi_author = bool(wb_data["ref_data"].get("is_multi_author")) or len(wb_case_authors) > 1
                if wb_is_multi_author:
                    wb_auth_opts = build_author_filter_options(wb_ref_authors)
                    cur_af = str(wb.get("author_filter") or "all")
                    if cur_af not in wb_auth_opts:
                        cur_af = "all"
                        wb["author_filter"] = "all"

                    def _on_wb_author_change(e: Any) -> None:
                        wb["author_filter"] = str(e.value or "all")
                        safe_facets_refs["bar"]()
                        normalize_selection()
                        _refresh_outliner_full()
                        if wb["sel"]["level"] == 1:
                            _refresh_detail_safe()

                    author_sel_ref["sel"] = ui.select(
                        wb_auth_opts,
                        value=cur_af,
                        label="Author",
                        on_change=_on_wb_author_change,
                    ).props("dense outlined options-dense").classes("w-full text-xs")

                @ui.refreshable
                def facets_bar() -> None:
                    cnt = active_facet_count()
                    if cnt == 0 and not wb["search"].strip() and str(wb.get("author_filter") or "all") == "all":
                        return
                    vis_count = sum(len(r["case_ids"]) for r in get_visible_tree()["roots"])
                    with ui.row().classes("w-full items-center justify-between text-[0.6875rem]"):
                        ui.label(f"Filtered: {vis_count} / {len(wb_data['cases'])} cases").classes("ll-num ll-text-accent")
                        ui.button("Clear", on_click=reset_filters).props("flat dense no-caps").classes(
                            "text-[0.6875rem] ll-text-accent px-1"
                        )

                facets_bar()

            # Collapsible Atomic Facets Panel
            @ui.refreshable
            def facets_panel() -> None:
                cur_catalog = wb_data["facet_catalog"]
                if not wb["facets_open"] or not cur_catalog:
                    return
                with ui.element("div").classes("ll-facets-panel"):
                    for fid, label, vals in cur_catalog:
                        sel_set: set[str] = wb["active_facets"].get(fid, set())
                        with ui.column().classes("w-full gap-0.5"):
                            ui.label(label).classes("ll-facet-label")
                            with ui.row().classes("w-full gap-1 flex-wrap"):
                                for v in vals:
                                    is_on = v in sel_set

                                    def toggle_chip(k: str = fid, val: str = v) -> None:
                                        s = wb["active_facets"].setdefault(k, set())
                                        if val in s:
                                            s.remove(val)
                                        else:
                                            s.add(val)
                                        safe_facets_refs["toggle"]()
                                        safe_facets_refs["bar"]()
                                        safe_facets_refs["panel"]()
                                        normalize_selection()
                                        _refresh_outliner_full()
                                        if wb["sel"]["level"] == 1:
                                            _refresh_detail_safe()

                                    ui.button(v, color=None, on_click=toggle_chip).props("flat dense no-caps").classes(
                                        "ll-chip-on" if is_on else "ll-chip-off"
                                    )

            facets_panel()
            safe_facets_refs["toggle"] = guard_refreshable(facets_toggle_btn)
            safe_facets_refs["bar"] = guard_refreshable(facets_bar)
            safe_facets_refs["panel"] = guard_refreshable(facets_panel)

            # Recessed Outliner Tree Well (persistent scroll container outside @ui.refreshable)
            async def _on_outliner_run_drop(e: Any) -> None:
                detail = (e.args or {}).get("detail") if isinstance(e.args, dict) else None
                if not isinstance(detail, dict):
                    return
                raw_rid = detail.get("capture_id")
                raw_tgt = detail.get("target_case_id")
                if raw_rid is None or raw_tgt is None:
                    return
                try:
                    rid_drop = int(raw_rid)
                    tgt_drop = int(raw_tgt)
                except (TypeError, ValueError):
                    return
                await move_run_to_case(rid_drop, tgt_drop)

            async def _on_undo_move_event(e: Any) -> None:
                detail = (e.args or {}).get("detail") if isinstance(e.args, dict) else None
                if not isinstance(detail, dict):
                    return
                tok = str(detail.get("token") or "").strip()
                if tok:
                    await undo_run_move(tok)

            # Single shared anchored overflow menu for Outliner run rows (zero per-row NiceGUI overhead)
            run_menu_ctx: dict[str, Any] = {"case_id": None, "run_id": None, "run_index": None}
            run_menu_anchor = ui.element("div").props('id="ll-ol-run-menu-anchor"').style(
                "position: fixed; left: 0; top: 0; width: 1px; height: 1px; pointer-events: none; z-index: 9999;"
            )
            with run_menu_anchor:
                run_overflow_menu = ui.menu().props('no-parent-event anchor="bottom right" self="top right"')
                with run_overflow_menu:
                    @ui.refreshable
                    def _render_run_overflow_menu_items() -> None:
                        mcid = run_menu_ctx.get("case_id")
                        mrid = run_menu_ctx.get("run_id")
                        mridx = run_menu_ctx.get("run_index")
                        if mcid is None or mrid is None:
                            return
                        tc_m = wb_data["cases_by_id"].get(int(mcid))
                        rs_m = (
                            next((x for x in (tc_m.get("run_summaries") or ()) if int(x["id"]) == int(mrid)), None)
                            if isinstance(tc_m, dict)
                            else None
                        )
                        note_prev_m = format_run_note_preview(rs_m.get("note") if isinstance(rs_m, dict) else None)
                        mis_m = (tc_m.get("misplaced_runs") or {}).get(int(mrid)) if isinstance(tc_m, dict) else None
                        rlbl_m = f"Run {mridx}" if mridx else f"Run #{mrid}"

                        with ui.menu_item(
                            on_click=lambda xcid=int(mcid), xrid=int(mrid), xlbl=rlbl_m, xnote=(rs_m.get("note") if isinstance(rs_m, dict) else None): open_run_note_dialog(
                                xcid, xrid, run_label=xlbl, current_note=xnote
                            )
                        ):
                            with ui.row().classes("items-center gap-2 text-xs"):
                                ui.icon("edit_note", size="15px").classes("ll-text-muted")
                                ui.label(note_prev_m["menu_label"])

                        with ui.menu_item(
                            on_click=lambda xcid=int(mcid), xrid=int(mrid), xlbl=rlbl_m, xmis=mis_m: open_move_run_dialog(
                                xcid, xrid, run_label=xlbl, misplaced=xmis
                            )
                        ):
                            with ui.row().classes("items-center gap-2 text-xs"):
                                ui.icon("drive_file_move", size="15px").classes("ll-text-muted")
                                ui.label("Move to Case…")

                        ui.separator()

                        with ui.menu_item(
                            on_click=lambda xcid=int(mcid), xrid=int(mrid): discard_run(xcid, xrid, rearm=False)
                        ).classes("ll-text-danger"):
                            with ui.row().classes("items-center gap-2 text-xs"):
                                ui.icon("delete_outline", size="15px")
                                ui.label("Delete Run")

                    _render_run_overflow_menu_items()

            def _on_outliner_run_menu_open(e: Any) -> None:
                detail = (e.args or {}).get("detail") if isinstance(e.args, dict) else None
                if not isinstance(detail, dict):
                    return
                try:
                    cid_m = int(detail["case_id"])
                    rid_m = int(detail["run_id"])
                except (KeyError, TypeError, ValueError):
                    return
                ridx_m = detail.get("run_index")
                run_menu_ctx["case_id"] = cid_m
                run_menu_ctx["run_id"] = rid_m
                run_menu_ctx["run_index"] = int(ridx_m) if ridx_m else None
                _render_run_overflow_menu_items.refresh()
                run_overflow_menu.open()
                run_overflow_menu.run_method("updatePosition")

            # Single shared anchored overflow menu for Outliner case rows (zero per-row NiceGUI menu overhead)
            case_menu_ctx: dict[str, Any] = {"case_id": None, "group_key": None}
            case_menu_anchor = ui.element("div").props('id="ll-ol-case-menu-anchor"').style(
                "position: fixed; left: 0; top: 0; width: 1px; height: 1px; pointer-events: none; z-index: 9999;"
            )
            with case_menu_anchor:
                case_ol_menu = ui.menu().props('no-parent-event anchor="bottom right" self="top right"')
                with case_ol_menu:
                    @ui.refreshable
                    def _render_case_ol_menu_items() -> None:
                        mcid = case_menu_ctx.get("case_id")
                        mgk = str(case_menu_ctx.get("group_key") or "")
                        if mcid is None:
                            return
                        tc_m = wb_data["cases_by_id"].get(int(mcid))
                        if not isinstance(tc_m, dict):
                            return
                        cid_m = int(mcid)
                        cur_proj_m = wb_data["proj"]
                        sib_ids_m = wb_data["node_case_ids"].get(mgk) or (cid_m,)
                        osltt_lbl_m = build_osltt_label(tc_m)
                        is_exp_m = bool(tc_m.get("is_baseline"))

                        if is_exp_m:
                            async def _ol_clear_base(xid: int = cid_m, sibs: tuple[int, ...] = sib_ids_m) -> None:
                                case_ol_menu.close()
                                await clear_baseline_for_case(xid, sibs)

                            with ui.menu_item(on_click=_ol_clear_base):
                                with ui.row().classes("items-center gap-2 text-xs"):
                                    ui.icon("anchor", size="14px").classes("ll-text-accent")
                                    ui.label("Clear Baseline")
                        else:
                            async def _ol_set_base(xid: int = cid_m, sibs: tuple[int, ...] = sib_ids_m) -> None:
                                case_ol_menu.close()
                                await set_baseline_for_case(xid, sibs)

                            with ui.menu_item(on_click=_ol_set_base):
                                with ui.row().classes("items-center gap-2 text-xs"):
                                    ui.icon("anchor", size="14px").classes("ll-text-muted")
                                    ui.label("Set as Baseline")
                        ui.separator()
                        with ui.menu_item(on_click=lambda lbl=osltt_lbl_m: (case_ol_menu.close(), copy_to_clipboard(lbl))):
                            with ui.row().classes("items-center gap-2 text-xs"):
                                ui.icon("content_copy", size="14px").classes("ll-text-muted")
                                ui.label("Copy OSLTT Label")
                        if on_add_to_compare is not None:
                            with ui.menu_item(
                                on_click=lambda cur=tc_m, xid=cid_m: (
                                    case_ol_menu.close(),
                                    on_add_to_compare(
                                        kind="case",
                                        item_id=xid,
                                        label=_compare_case_label(cur),
                                        case_meta=cur,
                                        sublabel=f"{int(cur.get('run_count') or 0)} runs",
                                        project_name=str(cur_proj_m.get("name") or ""),
                                        jump=True,
                                    ),
                                )
                            ):
                                with ui.row().classes("items-center gap-2 text-xs"):
                                    ui.icon("compare_arrows", size="14px").classes("ll-text-accent")
                                    ui.label("Add to Compare & Open")
                        with ui.menu_item(
                            on_click=lambda cur=tc_m: (
                                case_ol_menu.close(),
                                open_case_dialog(
                                    pid_int,
                                    wb_data["ref_data"],
                                    on_saved=on_case_saved,
                                    editing_case=cur,
                                    primary_domain=wb_data["proj"].get("primary_domain"),
                                ),
                            )
                        ):
                            with ui.row().classes("items-center gap-2 text-xs"):
                                ui.icon("edit", size="14px").classes("ll-text-muted")
                                ui.label("Edit Test Case")
                        ui.separator()
                        with ui.menu_item(
                            on_click=lambda cur=tc_m: (case_ol_menu.close(), delete_case(cur))
                        ).classes("ll-text-danger"):
                            with ui.row().classes("items-center gap-2 text-xs"):
                                ui.icon("delete_outline", size="14px")
                                ui.label("Delete Test Case")

                    _render_case_ol_menu_items()

            def _on_outliner_case_menu_open(e: Any) -> None:
                detail = (e.args or {}).get("detail") if isinstance(e.args, dict) else None
                if not isinstance(detail, dict):
                    return
                try:
                    cid_m = int(detail["case_id"])
                except (KeyError, TypeError, ValueError):
                    return
                case_menu_ctx["case_id"] = cid_m
                case_menu_ctx["group_key"] = str(detail.get("group_key") or "")
                _render_case_ol_menu_items.refresh()
                case_ol_menu.open()
                case_ol_menu.run_method("updatePosition")

            def _on_outliner_run_select(e: Any) -> None:
                detail = (e.args or {}).get("detail") if isinstance(e.args, dict) else None
                if not isinstance(detail, dict):
                    return
                try:
                    cid_s = int(detail["case_id"])
                    rid_s = int(detail["run_id"])
                except (KeyError, TypeError, ValueError):
                    return
                select_level3(cid_s, rid_s)

            def _on_outliner_group_auto_expand(e: Any) -> None:
                detail = (e.args or {}).get("detail") if isinstance(e.args, dict) else None
                if not isinstance(detail, dict):
                    return
                nid_ex = str(detail.get("node_id") or "").strip()
                if nid_ex and nid_ex in wb["collapsed_groups"]:
                    wb["collapsed_groups"].discard(nid_ex)
                    _refresh_outliner_full()

            tree_scroll = ui.element("div").classes("ll-ol-tree").props('id="ll-ol-tree-scroll"')
            tree_scroll.on("ll_run_drop", _on_outliner_run_drop, ["detail"])
            tree_scroll.on("ll_undo_move", _on_undo_move_event, ["detail"])
            tree_scroll.on("ll_run_select", _on_outliner_run_select, ["detail"])
            tree_scroll.on("ll_run_menu_open", _on_outliner_run_menu_open, ["detail"])
            tree_scroll.on("ll_case_menu_open", _on_outliner_case_menu_open, ["detail"])
            tree_scroll.on("ll_group_auto_expand", _on_outliner_group_auto_expand, ["detail"])
            with tree_scroll:
                @ui.refreshable
                def outliner_tree() -> None:
                    group_header_refreshers.clear()
                    case_row_refreshers.clear()
                    tree = get_visible_tree()
                    roots = tree["roots"]
                    max_depth_now = int(tree["max_group_depth"])
                    wb_data["tree_layout_sig"] = _layout_sig(tree)
                    wb_data["last_max_depth"] = max_depth_now
                    wb_data["group_invariants"] = {}
                    wb_data["node_hoisted"] = {}
                    wb_data["node_effective_hoisted"] = {}
                    wb_data["node_card_pills"] = {}
                    wb_data["node_shared_constants"] = {}
                    if (
                        wb_data.get("last_synced_depth") is not None
                        and wb_data["last_synced_depth"] != max_depth_now
                        and wb_client is not None
                        and not getattr(wb_client, "is_deleted", False)
                    ):
                        wb_data["last_synced_depth"] = max_depth_now
                        wb_client.run_javascript(
                            f"window.__llSyncOutlinerDepth && window.__llSyncOutlinerDepth({max_depth_now});"
                        )
                    else:
                        wb_data["last_synced_depth"] = max_depth_now

                    with ui.element("div").classes("flex flex-col gap-1.5 w-full"):
                        # Pinned Level 0 Project Root Node (always rendered for both empty and non-empty projects)
                        @ui.refreshable
                        def _project_root_row() -> None:
                            cur_proj = wb_data["proj"]
                            p_name = str(cur_proj.get("name") or f"Project #{pid_int}")
                            all_c = wb_data["cases"]
                            total_cases = len(all_c)
                            total_runs = sum(int(c.get("run_count") or 0) for c in all_c)
                            root_selected = wb["sel"].get("level") == 0
                            root_quick_armed = capture_mgr.is_project_root_armed(pid_int)
                            r_cls = "ll-ol-project-root"
                            if root_quick_armed:
                                r_cls += " ll-ol-project-root--quick-armed"
                            if root_selected:
                                r_cls += " ll-ol-project-root--selected"
                            count_txt = (
                                "0 cases"
                                if total_cases == 0
                                else f"{total_cases} {'case' if total_cases == 1 else 'cases'} · {total_runs} {'run' if total_runs == 1 else 'runs'}"
                            )

                            with ui.element("div").classes(r_cls).on("click", lambda _e: select_level0()):
                                with ui.row().classes("w-full items-center justify-between gap-1.5 flex-nowrap"):
                                    with ui.row().classes("items-center gap-1.5 min-w-0 flex-1 flex-nowrap"):
                                        ui.icon(
                                            "folder_special" if root_quick_armed else "folder_open",
                                            size="15px",
                                        ).classes("shrink-0" + (" ll-text-muted" if not root_quick_armed else "")).style(
                                            "color: #22D3EE;" if root_quick_armed else ""
                                        )
                                        ui.label(p_name).classes("text-[0.75rem] font-semibold ll-text truncate")
                                    with ui.row().classes("items-center gap-1 shrink-0 flex-nowrap").on(
                                        "click.stop", lambda: None
                                    ):
                                        arm_btn_cls = (
                                            "ll-btn-quick-arm text-[0.65rem] px-1.5 py-0 min-h-0"
                                            if root_quick_armed
                                            else "ll-btn-secondary text-[0.65rem] px-1.5 py-0 min-h-0"
                                        )
                                        ui.button(
                                            "Quick Armed" if root_quick_armed else "Arm",
                                            icon="bolt" if root_quick_armed else None,
                                            color=None,
                                            on_click=_toggle_quick_arm_project_root,
                                        ).props("dense no-caps").classes(arm_btn_cls).tooltip(
                                            "Quick Armed: press capture hotkey in any 3D app to create a new case (click to disarm)"
                                            if root_quick_armed
                                            else "Arm Project Root for Quick-Capture (each hotkey capture creates a fresh test case)"
                                        )
                                with ui.row().classes("w-full items-center justify-between gap-1 pl-5 flex-nowrap"):
                                    ui.label(count_txt).classes("ll-num text-[0.66rem] ll-text-muted truncate")
                                    if root_quick_armed:
                                        ui.label("New case per capture").classes("text-[0.62rem] truncate").style(
                                            "color: #22D3EE; opacity: 0.88;"
                                        )

                        _project_root_row()
                        project_root_refresher["fn"] = guard_refreshable(_project_root_row)

                        # Stage 2: Non-blocking Outliner Duplicate-Cluster Banner(s) (never auto-pops during capture)
                        dup_clusters_now = wb_data.get("dup_clusters") or []
                        if dup_clusters_now:
                            def _open_cluster_wizard(cl_obj: Mapping[str, Any]) -> None:
                                def _handle_resolved(receipt: dict[str, Any]) -> None:
                                    del_ids = {int(x) for x in (receipt.get("deleted_case_ids") or ())}
                                    upd_ids = {int(x) for x in (receipt.get("updated_case_ids") or ())}
                                    tgt_cid = receipt.get("target_case_id")

                                    # Safely redirect selection if a merged/deleted source case was selected
                                    if del_ids and wb["sel"].get("case_id") in del_ids:
                                        if tgt_cid is not None:
                                            wb["sel"]["level"] = 2
                                            wb["sel"]["case_id"] = int(tgt_cid)
                                            wb["sel"]["run_id"] = None
                                        else:
                                            wb["sel"]["level"] = 0
                                            wb["sel"]["case_id"] = None
                                            wb["sel"]["run_id"] = None

                                    # Safely redirect case-arming if a deleted source case was armed (leave Project Root quick-arm intact!)
                                    if del_ids and capture_mgr.armed_case_id in del_ids:
                                        if tgt_cid is not None:
                                            on_smart_arm(int(tgt_cid))
                                        else:
                                            on_smart_arm(None)
                                    else:
                                        capture_mgr.sync_overlay_state(refresh_case=True)

                                    _reload_wb_data(reload_refs=True)
                                    normalize_selection()
                                    _refresh_outliner_full()
                                    if "fn" in safe_detail_ref:
                                        safe_detail_ref["fn"]()
                                    _notify_case_mutated(del_ids | upd_ids, structural=True)

                                def _handle_dismissed(_ckey: str) -> None:
                                    _reload_wb_data(reload_refs=False)
                                    _refresh_outliner_full()

                                open_duplicate_triage_wizard(
                                    project_id=pid_int,
                                    cluster=cl_obj,
                                    project_cases=wb_data["cases"],
                                    ref_data=wb_data["ref_data"],
                                    dark_mode=dark_mode,
                                    on_resolved=_handle_resolved,
                                    on_dismissed=_handle_dismissed,
                                )

                            def _dismiss_cluster_inline(ckey: str) -> None:
                                local_aid_d = str(wb_data["ref_data"].get("local_author_id") or "")
                                services.dismiss_duplicate_cluster(pid_int, ckey, author_id=local_aid_d)
                                _reload_wb_data(reload_refs=False)
                                _refresh_outliner_full()
                                ui.notify("Duplicate cluster dismissed.", type="info")

                            show_multi_app = len({cl.get("app_id") for cl in dup_clusters_now}) > 1
                            with ui.column().classes("w-full gap-1"):
                                for cl_item in dup_clusters_now[:2]:
                                    cl_cnt = len(cl_item["case_ids"])
                                    cl_ids_txt = ", ".join(f"#{x}" for x in cl_item["case_ids"])
                                    cl_lbl = (
                                        f"≡ {cl_cnt} identical quick-captured ({cl_item['app_name']})"
                                        if show_multi_app
                                        else f"≡ {cl_cnt} identical quick-captured cases"
                                    )
                                    with ui.row().classes(
                                        "w-full items-center justify-between gap-1 px-2 py-1 ll-badge ll-badge-warn flex-nowrap"
                                    ).style("border-radius: 3px;"):
                                        ui.label(cl_lbl).classes("text-[0.67rem] font-medium truncate").tooltip(
                                            f"Identical structured metadata: {cl_ids_txt}"
                                        )
                                        with ui.row().classes("items-center gap-0.5 shrink-0 flex-nowrap"):
                                            ui.button(
                                                "Resolve",
                                                color=None,
                                                on_click=lambda c_obj=cl_item: _open_cluster_wizard(c_obj),
                                            ).props("dense no-caps").classes(
                                                "ll-btn-secondary text-[0.64rem] px-1.5 py-0 min-h-0"
                                            )
                                            ui.button(
                                                icon="close",
                                                color=None,
                                                on_click=lambda ck=str(cl_item["cluster_key"]): _dismiss_cluster_inline(ck),
                                            ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip(
                                                "Keep separate / dismiss banner"
                                            )
                                if len(dup_clusters_now) > 2:
                                    extra_cls = dup_clusters_now[2:]
                                    with ui.expansion(
                                        f"+{len(extra_cls)} more duplicate cluster{'s' if len(extra_cls) != 1 else ''}",
                                        dense=True,
                                    ).classes("w-full text-[0.66rem] ll-text-muted"):
                                        for cl_item in extra_cls:
                                            cl_cnt = len(cl_item["case_ids"])
                                            with ui.row().classes(
                                                "w-full items-center justify-between gap-1 px-1.5 py-0.5 flex-nowrap"
                                            ):
                                                ui.label(
                                                    f"≡ {cl_cnt} · {cl_item['app_name']}"
                                                ).classes("text-[0.65rem] truncate")
                                                with ui.row().classes("items-center gap-0.5 shrink-0"):
                                                    ui.button(
                                                        "Resolve",
                                                        color=None,
                                                        on_click=lambda c_obj=cl_item: _open_cluster_wizard(c_obj),
                                                    ).props("dense no-caps").classes(
                                                        "ll-btn-secondary text-[0.62rem] px-1.5 py-0 min-h-0"
                                                    )
                                                    ui.button(
                                                        icon="close",
                                                        color=None,
                                                        on_click=lambda ck=str(cl_item["cluster_key"]): _dismiss_cluster_inline(ck),
                                                    ).props("flat round dense size=xs").classes("ll-btn-ghost")

                        if not wb_data["cases"]:
                            ui.label(
                                "Press capture hotkey in any 3D app to auto-create cases, or use + Case / + Plan Matrix."
                            ).classes("text-[0.7rem] ll-text-subtle leading-snug px-1.5 pt-1")
                            return

                        if not roots:
                            with ui.column().classes("w-full items-center py-6 gap-2"):
                                ui.label("No matching cases or runs.").classes("text-xs ll-text-muted")
                                if active_facet_count() > 0 or wb["search"].strip():
                                    ui.button("Clear Filters", color=None, on_click=reset_filters).props(
                                        "dense no-caps"
                                    ).classes("ll-btn-secondary text-xs px-2.5")
                            return

                        def _mount_case_row(cid: int, gk: str) -> None:
                            @ui.refreshable
                            def _case_row() -> None:
                                tc = wb_data["cases_by_id"].get(cid)
                                if not tc:
                                    return
                                sel_now = wb["sel"]
                                cur_inv = wb_data["group_invariants"].get(gk)
                                cur_hoisted = wb_data["node_hoisted"].get(gk) or frozenset()
                                cur_varying_hw = (wb_data["node_varying_hw_pills"].get(gk) or {}).get(cid)
                                cur_card_pills_map = wb_data["node_card_pills"].get(gk)
                                cur_card_pills = cur_card_pills_map.get(cid) if isinstance(cur_card_pills_map, Mapping) else None
                                cur_base_res = wb_data["node_baseline"].get(gk) or {}
                                cur_sib_ids = wb_data["node_case_ids"].get(gk) or (cid,)
                                is_explicit_base = bool(tc.get("is_baseline"))
                                is_auto_base = (
                                    (not is_explicit_base)
                                    and cur_base_res.get("source") == "auto"
                                    and cur_base_res.get("baseline_case_id") == cid
                                )
                                cur_proj = wb_data["proj"]
                                c_collapsed = cid in wb["collapsed_cases"]
                                c_selected = sel_now["level"] == 2 and sel_now.get("case_id") == cid
                                is_armed = capture_mgr.armed_case_id == cid
                                runs_list = tc.get("run_summaries") or []
                                osltt_lbl = build_osltt_label(tc)

                                c_cls = "ll-ol-case"
                                if is_armed:
                                    c_cls += " ll-ol-case--armed"
                                if c_selected:
                                    c_cls += " ll-ol-case--selected"

                                with ui.element("div").classes("ll-ol-case-block"):
                                    tc_app_id = int(tc.get("application_id") or 0)
                                    with ui.element("div").classes(c_cls).props(
                                        f'data-drop-case-id="{cid}" data-drop-app-id="{tc_app_id}"'
                                    ).on(
                                        "click", lambda _e, xid=cid: select_level2(xid)
                                    ):
                                        # Line 1: Chevron + #ID + flat color-coded tech tags (with hoisted dims stripped)
                                        with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                                            def _toggle_case(xid: int = cid) -> None:
                                                (wb["collapsed_cases"].discard if xid in wb["collapsed_cases"] else wb["collapsed_cases"].add)(xid)
                                                ref_fn = case_row_refreshers.get(xid)
                                                if ref_fn is not None:
                                                    ref_fn()
                                                else:
                                                    _refresh_outliner_full()

                                            with ui.element("span").classes("ll-chevron-btn").on(
                                                "click.stop", lambda _e, fn=_toggle_case: fn()
                                            ):
                                                if runs_list:
                                                    ui.icon("chevron_right" if c_collapsed else "expand_more", size="16px")
                                                else:
                                                    ui.icon("fiber_manual_record", size="6px").classes("opacity-40")

                                            ui.label(f"#{cid}").classes("ll-num text-[0.6875rem] ll-text-muted shrink-0")
                                            _render_baseline_badge(is_explicit_base, is_auto_base)
                                            dup_cl_for_card = (wb_data.get("dup_cluster_by_case_id") or {}).get(cid)
                                            if dup_cl_for_card is not None:
                                                sib_ids_str = ", ".join(f"#{x}" for x in dup_cl_for_card["case_ids"])
                                                ui.label("≡ Dup").classes(
                                                    "ll-badge ll-badge-warn text-[0.58rem] px-1 py-0 shrink-0"
                                                ).tooltip(
                                                    f"Identical structured metadata to {sib_ids_str} — click Resolve in Outliner banner"
                                                )
                                            with ui.element("div").classes("flex-1 min-w-0 overflow-hidden"):
                                                if cur_card_pills is not None:
                                                    render_pill_list(cur_card_pills)
                                                else:
                                                    render_pipeline_tech_tags(
                                                        tc,
                                                        invariants=cur_inv,
                                                        dark_mode=dark_mode,
                                                        hoisted_dimensions=cur_hoisted,
                                                        varying_hw_profile_pills=cur_varying_hw,
                                                    )
                                            wb_local_aid = str(wb_data["ref_data"].get("local_author_id") or "")
                                            tc_aid = str(tc.get("author_id") or "")
                                            tc_aname = str(tc.get("author_name") or "").strip()
                                            if wb_is_multi_author and wb_local_aid and tc_aid and tc_aid != wb_local_aid and tc_aname:
                                                ui.label(tc_aname).classes(
                                                    "ll-tag ll-tag-neutral text-[0.6rem] shrink-0"
                                                ).tooltip(f"Author: {tc_aname}")
                                            c_status = str(tc.get("status") or "").upper()
                                            if c_status == "COMPLETED":
                                                ui.icon("check_circle", size="14px").classes(
                                                    "ll-text-positive shrink-0"
                                                ).tooltip("Completed")
                                            elif c_status == "COMPLETED-PRIVATE":
                                                with ui.row().classes("items-center gap-0.5 shrink-0 flex-nowrap").tooltip(
                                                    "Completed (excluded from publishing)"
                                                ):
                                                    ui.icon("check_circle", size="14px").classes("ll-text-muted")
                                                    ui.icon("visibility_off", size="13px").classes("ll-text-warning")

                                        # Line 2: runs/target · Domain-aware KPI + Arm + overflow
                                        sup_w = wb_data.get("suppressed_warnings") or set()
                                        case_kpi = format_outliner_case_kpi(tc, cur_proj.get("primary_domain"))
                                        with ui.row().classes(
                                            "w-full items-center justify-between gap-1 pl-5 flex-nowrap"
                                        ):
                                            run_cnt = int(tc["run_count"])
                                            target_cnt = int(cur_proj["target_runs_per_case"])
                                            kpi_row = ui.row().classes("items-baseline gap-1 ll-num text-[0.6875rem] min-w-0 truncate flex-nowrap")
                                            if case_kpi["tooltip"]:
                                                kpi_row.props(f'title={json.dumps(case_kpi["tooltip"])}')
                                            with kpi_row:
                                                ui.label(f"{run_cnt}/{target_cnt}").classes(
                                                    "ll-text-positive font-semibold" if run_cnt >= target_cnt else "ll-text-muted"
                                                )
                                                if case_kpi["primary"]:
                                                    ui.label("·").classes("ll-text-subtle")
                                                    prim_cls = "ll-text-muted font-semibold" if case_kpi["is_fallback"] else "ll-text font-semibold"
                                                    ui.label(case_kpi["primary"]).classes(prim_cls)
                                                    if case_kpi["secondary"]:
                                                        ui.label(f"· {case_kpi['secondary']}").classes("ll-text-subtle")
                                                elif is_case_measured(tc):
                                                    ui.label("·").classes("ll-text-subtle")
                                                    ui.label("MEASURED").classes("ll-text-muted font-semibold")
                                                else:
                                                    ui.label("· PLANNED").classes("ll-text-subtle")

                                            c_sw = tc.get("session_warning")
                                            if (
                                                c_sw
                                                and int(c_sw.get("same_case_duplicate_run_count") or 0) > 0
                                                and "same_session" not in sup_w
                                            ):
                                                with ui.row().classes(
                                                    "ll-badge ll-badge-warn items-center gap-0.5 shrink-0 text-[0.625rem]"
                                                ).tooltip(c_sw.get("tooltip") or c_sw.get("summary_label") or "Duplicate game session"):
                                                    ui.icon("warning_amber", size="11px")
                                                    ui.label(str(c_sw.get("summary_label") or "Same launch"))

                                            c_sc = tc.get("sc_telemetry_summary")
                                            if isinstance(c_sc, dict) and c_sc.get("warnings"):
                                                sc_tagged = [
                                                    {
                                                        **w,
                                                        "code": map_confound_kind_to_warning_code(
                                                            w.get("kind"), "star citizen"
                                                        ),
                                                    }
                                                    for w in c_sc["warnings"]
                                                    if isinstance(w, dict)
                                                ]
                                                sc_vis = filter_warnings_for_view(sc_tagged, sup_w)["visible"]
                                                if sc_vis:
                                                    sc_tip = "\n".join(str(w.get("detail") or "") for w in sc_vis)
                                                    sc_b_cls = (
                                                        "ll-badge-danger"
                                                        if any(w.get("severity") == "danger" for w in sc_vis)
                                                        else "ll-badge-warn"
                                                    )
                                                    with ui.row().classes(
                                                        f"ll-badge {sc_b_cls} items-center gap-0.5 shrink-0 text-[0.625rem]"
                                                    ).tooltip(sc_tip):
                                                        ui.icon("public", size="11px")
                                                        ui.label(str(sc_vis[0].get("badge") or "SC Confound"))

                                            with ui.row().classes("items-center gap-0.5 shrink-0 flex-nowrap").on(
                                                "click.stop", lambda: None
                                            ):
                                                arm_cls = (
                                                    "ll-btn-positive text-[0.66rem] px-1.5 py-0 min-h-0"
                                                    if is_armed
                                                    else "ll-btn-secondary ll-ol-case-arm text-[0.66rem] px-1.5 py-0 min-h-0"
                                                )
                                                ui.button(
                                                    "Armed" if is_armed else "Arm",
                                                    icon="bolt" if is_armed else None,
                                                    color=None,
                                                    on_click=lambda xid=cid, armed=is_armed: guarded_arm_case(None if armed else xid),
                                                ).props("dense no-caps").classes(arm_cls)

                                                ui.html(
                                                    f'<button type="button" class="ll-ol-icon-btn ll-ol-case-arm material-icons" '
                                                    f'data-case-menu-btn="1" data-case-id="{cid}" '
                                                    f'data-group-key="{_html.escape(gk, quote=True)}" '
                                                    f'title="Case actions">more_vert</button>',
                                                    sanitize=False,
                                                )

                                    # Level 3: Individual Runs
                                    if not c_collapsed and runs_list:
                                        with ui.element("div").classes("ll-ol-runs"):
                                            for rs in runs_list:
                                                rid = int(rs["id"])
                                                r_selected = sel_now["level"] == 3 and sel_now.get("run_id") == rid
                                                hard_cnt = int(rs.get("hard_outlier_count") or 0)
                                                soft_cnt = int(rs.get("soft_tail_count") or 0)
                                                out_cnt = int(rs["outlier_count"])
                                                r_mis = rs.get("misplaced")
                                                r_mis_sev = str(r_mis.get("severity") or "") if isinstance(r_mis, dict) else ""
                                                show_anom = out_cnt > 0 and "sensor_anomalies" not in sup_w
                                                show_hard = hard_cnt > 0 and "sensor_anomalies" not in sup_w
                                                show_mis = r_mis_sev == "misplaced_likely" and "misplaced_run" not in sup_w
                                                show_mout = r_mis_sev == "metric_outlier" and "metric_outlier" not in sup_w
                                                r_cls = "ll-ol-run"
                                                if show_hard:
                                                    r_cls += " ll-ol-run--hard-outlier"
                                                elif show_mis:
                                                    r_cls += " ll-ol-run--misplaced"
                                                elif show_anom:
                                                    r_cls += " ll-ol-run--outlier"
                                                if r_selected:
                                                    r_cls += " ll-ol-run--selected"

                                                run_kpi = format_outliner_run_kpi(rs, cur_proj.get("primary_domain"))
                                                run_kpi_cls = "ll-text-muted font-semibold" if run_kpi["is_fallback"] else "ll-text font-semibold"
                                                run_kpi_tip = _html.escape(run_kpi["tooltip"], quote=True) if run_kpi["tooltip"] else ""
                                                run_kpi_title = f' title="{run_kpi_tip}"' if run_kpi_tip else ""

                                                rs_aid = str(rs.get("author_id") or "")
                                                rs_aname = str(rs.get("author_name") or "").strip()
                                                auth_html = ""
                                                if (
                                                    wb_is_multi_author
                                                    and rs_aid
                                                    and rs_aname
                                                    and rs_aid != tc_aid
                                                ):
                                                    esc_an = _html.escape(rs_aname, quote=True)
                                                    auth_html = (
                                                        f'<span class="ll-tag ll-tag-neutral text-[0.58rem] shrink-0" '
                                                        f'title="Run author: {esc_an}">{esc_an}</span>'
                                                    )
                                                right_bits: list[str] = []
                                                if show_mis:
                                                    sug_id = r_mis.get("suggested_case_id")
                                                    mis_tip = _html.escape(
                                                        "\n".join(str(x) for x in (r_mis.get("reasons") or ()))
                                                        or "Context matches another case",
                                                        quote=True,
                                                    )
                                                    sug_lbl_html = f"<span>#{int(sug_id)}</span>" if sug_id is not None else ""
                                                    right_bits.append(
                                                        f'<span class="ll-badge ll-badge-misplaced ll-num text-[0.58rem] items-center gap-0.5 shrink-0 px-1" title="{mis_tip}">'
                                                        f'<span class="material-icons" style="font-size:11px;line-height:1;">swap_horiz</span>{sug_lbl_html}</span>'
                                                    )
                                                elif show_mout:
                                                    out_m_tip = _html.escape(
                                                        "\n".join(str(x) for x in (r_mis.get("reasons") or ()))
                                                        or "Performance outlier (context matches case)",
                                                        quote=True,
                                                    )
                                                    right_bits.append(
                                                        f'<span class="material-icons ll-text-subtle shrink-0" style="font-size:12px;line-height:1;" title="{out_m_tip}">query_stats</span>'
                                                    )
                                                r_sw = rs.get("session_warning")
                                                if (
                                                    "same_session" not in sup_w
                                                    and r_sw
                                                    and (r_sw.get("same_case_duplicate") or r_sw.get("cross_case_duplicate"))
                                                ):
                                                    sw_tip_bits = []
                                                    if r_sw.get("same_case_duplicate"):
                                                        sw_tip_bits.append(str(r_sw["same_case_duplicate"]["tooltip"]))
                                                    if r_sw.get("cross_case_duplicate"):
                                                        sw_tip_bits.append(str(r_sw["cross_case_duplicate"]["tooltip"]))
                                                    sw_tip_esc = _html.escape("\n".join(sw_tip_bits), quote=True)
                                                    right_bits.append(
                                                        f'<span class="material-icons ll-text-warning shrink-0" style="font-size:13px;line-height:1;" title="{sw_tip_esc}">warning_amber</span>'
                                                    )
                                                r_pso_s = rs.get("pso_summary")
                                                r_pso_is_stall = (
                                                    isinstance(r_pso_s, dict)
                                                    and str(r_pso_s.get("severity") or "") == "stall"
                                                )
                                                if r_pso_is_stall and "pso_stalls" not in sup_w:
                                                    pso_b = format_saved_pso_badge(r_pso_s)
                                                    pso_sc = int(r_pso_s.get("stall_count") or 0)
                                                    pso_tip = _html.escape(
                                                        str((pso_b or {}).get("tooltip") or f"{pso_sc} PSO stall(s)"),
                                                        quote=True,
                                                    )
                                                    right_bits.append(
                                                        f'<span class="inline-flex items-center gap-0.5 ll-num font-semibold ll-text-warning" title="{pso_tip}">'
                                                        f'<span class="material-icons" style="font-size:12px;line-height:1;">bolt</span>{pso_sc}</span>'
                                                    )
                                                if show_anom:
                                                    o_cls = "ll-text-danger" if hard_cnt > 0 else "ll-text-warning"
                                                    o_lbl = f"{hard_cnt}/{soft_cnt}" if (hard_cnt > 0 and soft_cnt > 0) else str(out_cnt)
                                                    o_tip = _html.escape(
                                                        f"Pooled case fences: {hard_cnt} hard anomal"
                                                        f"{'y' if hard_cnt == 1 else 'ies'}, {soft_cnt} soft tail(s)",
                                                        quote=True,
                                                    )
                                                    right_bits.append(
                                                        f'<span class="inline-flex items-center gap-0.5 ll-num font-semibold {o_cls}" title="{o_tip}">'
                                                        f'<span class="material-icons" style="font-size:12px;line-height:1;">flag</span>{o_lbl}</span>'
                                                    )
                                                right_bits.append(
                                                    '<button type="button" class="ll-ol-icon-btn ll-ol-run-menu-btn material-icons" '
                                                    'data-run-menu-btn="1" title="Run actions">more_vert</button>'
                                                )
                                                note_prev = format_run_note_preview(rs.get("note"))
                                                note_html = ""
                                                if note_prev["has_note"]:
                                                    esc_note_inline = _html.escape(note_prev["inline_text"], quote=False)
                                                    esc_note_tip = _html.escape(note_prev["tooltip"], quote=True)
                                                    note_html = (
                                                        f'<div class="ll-ol-run-note" title="{esc_note_tip}">'
                                                        '<span class="material-icons shrink-0 ll-text-subtle" style="font-size:12px;line-height:1.35;">notes</span>'
                                                        f'<span class="ll-ol-run-note-text">{esc_note_inline}</span>'
                                                        '</div>'
                                                    )
                                                ui.html(
                                                    '<div class="ll-ol-run-top">'
                                                    '<span class="flex items-center gap-1 ll-num min-w-0 truncate flex-nowrap">'
                                                    '<span class="ll-ol-run-grip material-icons" data-run-drag-grip="1" '
                                                    'title="Drag to another case to reassign">drag_indicator</span>'
                                                    f'<span class="ll-text-muted">Run {int(rs["index"])} · {_html.escape(str(rs["time_str"]))} ·</span>'
                                                    f'<span class="{run_kpi_cls}"{run_kpi_title}>{_html.escape(run_kpi["primary"])}</span>'
                                                    f"{auth_html}"
                                                    "</span>"
                                                    f'<span class="inline-flex items-center gap-1 shrink-0 flex-nowrap">{"".join(right_bits)}</span>'
                                                    "</div>"
                                                    f"{note_html}",
                                                    sanitize=False,
                                                    tag="div",
                                                ).classes(r_cls).props(
                                                    f'data-capture-id="{rid}" data-source-case-id="{cid}" data-app-id="{tc_app_id}" data-run-index="{rs["index"]}"'
                                                )

                            _case_row()
                            case_row_refreshers[cid] = guard_refreshable(_case_row)

                        def _render_tree_node(node: dict[str, Any]) -> None:
                            g_key = str(node["node_id"])
                            g_label = str(node["label"])
                            g_depth = int(node["depth"])
                            g_ltype = str(node["level_type"])
                            g_cases_count = len(node["case_ids"])
                            g_collapsed = g_key in wb["collapsed_groups"]
                            g_all_cases = node["all_cases"]
                            grp_inv = analyze_case_invariants(
                                g_all_cases, wb_data["ref_data"], group_by="app-cap-tech"
                            )
                            eff_hoisted = node.get("effective_hoisted_dimensions") or node["hoisted_dimensions"]
                            node_pill_plan = compute_sibling_pill_plan(
                                g_all_cases,
                                hoisted_dimensions=eff_hoisted,
                                invariants=grp_inv,
                                setting_defs=wb_data["ref_data"].get("application_setting_defs"),
                                ref_data=wb_data["ref_data"],
                                dark_mode=dark_mode,
                            )
                            wb_data["group_invariants"][g_key] = grp_inv
                            wb_data["node_hoisted"][g_key] = node["hoisted_dimensions"]
                            wb_data["node_effective_hoisted"][g_key] = eff_hoisted
                            wb_data["node_varying_hw_pills"][g_key] = node.get("varying_hw_profile_pills") or {}
                            wb_data["node_card_pills"][g_key] = node_pill_plan["case_pills"]
                            wb_data["node_shared_constants"][g_key] = node_pill_plan["shared_constants"]
                            wb_data["node_baseline"][g_key] = node.get("baseline_resolution") or {}
                            wb_data["node_case_ids"][g_key] = tuple(int(c["id"]) for c in g_all_cases)

                            pipe_const_pills = [
                                sc for sc in node_pill_plan["shared_constants"]
                                if sc.get("category") == "pipeline"
                            ]
                            is_leaf_group = not bool(node["children"])

                            grp_tip_parts = [str(node.get("tooltip") or g_label)]
                            if pipe_const_pills:
                                grp_tip_parts.append(
                                    "Shared pipeline: " + " · ".join(str(sc["text"]) for sc in pipe_const_pills)
                                )
                            if grp_inv["summary_items"]:
                                grp_tip_parts.append(" · ".join(it["label"] for it in grp_inv["summary_items"]))
                            if grp_inv["common_stimulus"] and grp_inv["common_stimulus_code"] != "CLICK":
                                grp_tip_parts.append(f"Input: {grp_inv['common_stimulus']}")
                            grp_tip = "\n".join(grp_tip_parts)

                            with ui.element("div").classes("ll-ol-group-block"):
                                def _mount_group_header(
                                    gk: str = g_key,
                                    gl: str = g_label,
                                    gtip: str = grp_tip,
                                    gcnt: int = g_cases_count,
                                    gcol: bool = g_collapsed,
                                    gd: int = g_depth,
                                    glt: str = g_ltype,
                                    gpills: tuple[dict[str, Any], ...] = tuple(node.get("pills") or ()),
                                    gpipe_consts: tuple[dict[str, Any], ...] = tuple(pipe_const_pills) if is_leaf_group else (),
                                    gc_ids: tuple[int, ...] = tuple(int(c["id"]) for c in g_all_cases),
                                ) -> None:
                                    @ui.refreshable
                                    def _grp_hdr() -> None:
                                        sel_now = wb["sel"]
                                        g_selected = sel_now["level"] == 1 and sel_now.get("group_key") == gk
                                        def _toggle_grp(xgk: str = gk) -> None:
                                            (wb["collapsed_groups"].discard if xgk in wb["collapsed_groups"] else wb["collapsed_groups"].add)(xgk)
                                            _refresh_outliner_full()

                                        def _fresh_grp_cases(ids: tuple[int, ...] = gc_ids) -> list[dict[str, Any]]:
                                            return [wb_data["cases_by_id"][i] for i in ids if i in wb_data["cases_by_id"]]

                                        def _render_hoisted_pipe_chips() -> None:
                                            if not gpipe_consts:
                                                return
                                            with ui.row().classes("items-center gap-1 pl-5 flex-wrap min-w-0").tooltip(
                                                "Constant across all sibling cases: "
                                                + " · ".join(str(sc["text"]) for sc in gpipe_consts)
                                            ):
                                                for sc in gpipe_consts[:3]:
                                                    ui.label(str(sc["text"])).classes("ll-ol-const-chip truncate")
                                                if len(gpipe_consts) > 3:
                                                    ui.label(f"+{len(gpipe_consts) - 3}").classes("ll-ol-const-chip")

                                        if gd == 0:
                                            g_cls = "ll-ol-group ll-ol-group--selected" if g_selected else "ll-ol-group"
                                            hdr_el = ui.element("div").classes(g_cls).on(
                                                "click", lambda _e, xgk=gk: select_level1(xgk)
                                            )
                                            if gcol:
                                                hdr_el.props(f'data-collapsed-node-id={json.dumps(gk)}')
                                            with hdr_el:
                                                with ui.column().classes("gap-0.5 min-w-0 flex-1 overflow-hidden"):
                                                    with ui.row().classes("items-center gap-1 min-w-0 w-full flex-nowrap"):
                                                        with ui.element("span").classes("ll-chevron-btn").on(
                                                            "click.stop", lambda _e, fn=_toggle_grp: fn()
                                                        ):
                                                            ui.icon("chevron_right" if gcol else "expand_more", size="16px")
                                                        if glt == "hw_config":
                                                            ui.icon("computer", size="14px").classes("ll-text-muted shrink-0")
                                                        elif glt == "preset":
                                                            ui.icon("tune", size="14px").classes("ll-text-accent shrink-0")
                                                        elif glt == "sync":
                                                            ui.icon("sync", size="14px").classes("ll-text-accent shrink-0")
                                                        elif glt == "scene":
                                                            ui.icon("place", size="14px").classes("ll-text-accent shrink-0")
                                                        elif glt == "hw_profile":
                                                            ui.icon("memory", size="14px").classes("ll-text-muted shrink-0")
                                                        ui.label(gl).classes("truncate text-[0.72rem] font-semibold").tooltip(gtip)
                                                    _render_hoisted_pipe_chips()
                                                with ui.row().classes("items-center gap-0.5 shrink-0 flex-nowrap").on(
                                                    "click.stop", lambda: None
                                                ):
                                                    ui.label(str(gcnt)).classes("ll-badge ll-badge-neutral ll-num shrink-0")
                                                    with ui.button(icon="more_vert").props(
                                                        "flat round dense size=xs"
                                                    ).classes("ll-btn-ghost").tooltip("Group actions"):
                                                        with ui.menu():
                                                            with ui.menu_item(
                                                                on_click=lambda xgl=gl, get_c=_fresh_grp_cases: open_bulk_edit_group_dialog(
                                                                    xgl, get_c(), on_applied=on_data_changed
                                                                )
                                                            ):
                                                                with ui.row().classes("items-center gap-2 text-xs"):
                                                                    ui.icon("edit_note", size="15px").classes("ll-text-muted")
                                                                    ui.label("Bulk Edit Group…")
                                                            with ui.menu_item(
                                                                on_click=lambda xgl=gl, get_c=_fresh_grp_cases: open_matrix_planner_dialog(
                                                                    pid_int,
                                                                    on_created=on_data_changed,
                                                                    seed_cases=get_c(),
                                                                    seed_title=xgl,
                                                                    primary_domain=wb_data["proj"].get("primary_domain"),
                                                                )
                                                            ):
                                                                with ui.row().classes("items-center gap-2 text-xs"):
                                                                    ui.icon("grid_on", size="14px").classes("ll-text-accent")
                                                                    ui.label("Clone into Matrix…")
                                        else:
                                            # Depth >= 1: Structured sub-group card matching Outliner card hierarchy
                                            sg_cls = f"ll-ol-subgroup ll-ol-subgroup--{glt}"
                                            if g_selected:
                                                sg_cls += " ll-ol-subgroup--selected"
                                            hdr_el = ui.element("div").classes(sg_cls).on(
                                                "click", lambda _e, xgk=gk: select_level1(xgk)
                                            )
                                            if gcol:
                                                hdr_el.props(f'data-collapsed-node-id={json.dumps(gk)}')
                                            with hdr_el:
                                                with ui.column().classes("gap-0.5 min-w-0 flex-1 overflow-hidden"):
                                                    with ui.row().classes("items-center gap-1 min-w-0 w-full flex-nowrap overflow-hidden"):
                                                        with ui.element("span").classes("ll-chevron-btn").on(
                                                            "click.stop", lambda _e, fn=_toggle_grp: fn()
                                                        ):
                                                            ui.icon("chevron_right" if gcol else "expand_more", size="15px")
                                                        if glt == "preset":
                                                            ui.icon("tune", size="13px").classes("ll-text-accent shrink-0")
                                                            ui.label(gl).classes("truncate text-[0.72rem] font-semibold").tooltip(gtip)
                                                        elif glt == "sync":
                                                            ui.icon("sync", size="13px").classes("ll-text-accent shrink-0")
                                                            ui.label(gl).classes("truncate text-[0.72rem] font-semibold").tooltip(gtip)
                                                        elif glt == "scene":
                                                            ui.icon("place", size="13px").classes("ll-text-accent shrink-0")
                                                            ui.label(gl).classes("truncate text-[0.72rem] font-semibold").tooltip(gtip)
                                                        elif glt == "hw_profile":
                                                            with ui.row().classes("items-center gap-1 min-w-0 flex-nowrap overflow-hidden").tooltip(gtip):
                                                                ui.icon("memory", size="13px").classes("ll-text-muted shrink-0")
                                                                if gpills:
                                                                    for p_it in gpills:
                                                                        ui.label(str(p_it.get("text") or "")).classes(
                                                                            "ll-tag ll-tag-neutral text-[0.66rem] truncate"
                                                                        )
                                                                else:
                                                                    ui.label(gl).classes("truncate text-[0.72rem] font-semibold")
                                                        elif glt == "hw_config":
                                                            with ui.row().classes("items-center gap-1 min-w-0 flex-nowrap overflow-hidden").tooltip(gtip):
                                                                ui.icon("computer", size="13px").classes("ll-text-muted shrink-0")
                                                                ui.label(gl).classes("truncate text-[0.72rem] font-semibold")
                                                        else:
                                                            ui.label(gl).classes("truncate text-[0.72rem] font-semibold").tooltip(gtip)
                                                    _render_hoisted_pipe_chips()
                                                ui.label(str(gcnt)).classes("ll-badge ll-badge-neutral ll-num shrink-0")

                                    _grp_hdr()
                                    group_header_refreshers[gk] = guard_refreshable(_grp_hdr)

                                _mount_group_header()

                                if not g_collapsed:
                                    child_cls = "ll-ol-children" if g_depth == 0 else "ll-ol-subchildren"
                                    with ui.element("div").classes(child_cls):
                                        for ch_node in node["children"]:
                                            _render_tree_node(ch_node)
                                        for tc_init in node["cases"]:
                                            _mount_case_row(int(tc_init["id"]), g_key)

                        for root_node in roots:
                            _render_tree_node(root_node)

                outliner_tree()
                safe_tree_ref["fn"] = guard_refreshable(outliner_tree, on_complete=_restore_tree_scroll)

        # DRAGGABLE VERTICAL SPLIT RESIZER (persisted in localStorage, double-click auto-fits)
        ui.element("div").classes("ll-split-resizer").props(
            'id="ll-wb-resizer" title="Drag to resize · Double-click to auto-fit"'
        )
        # Single mount-time JS binding for Outliner scroll persistence + split resizer (zero per-refresh JS)
        ui.run_javascript(
            f"""
            (() => {{
                const pid = {pid_int};
                window.__llOlScrollByProj = window.__llOlScrollByProj || {{}};
                window.__llRestoreOlScroll = (targetPid) => {{
                    const saved = window.__llOlScrollByProj[targetPid];
                    if (typeof saved !== 'number' || saved <= 0) return;
                    const apply = () => {{
                        const cur = document.getElementById('ll-ol-tree-scroll');
                        if (cur && cur.scrollHeight > cur.clientHeight) cur.scrollTop = saved;
                    }};
                    requestAnimationFrame(() => {{ apply(); requestAnimationFrame(apply); }});
                }};
                const el = document.getElementById('ll-ol-tree-scroll');
                if (el) {{
                    el.dataset.llScrollPid = String(pid);
                    if (!el.dataset.llScrollBound) {{
                        el.dataset.llScrollBound = '1';
                        el.addEventListener('scroll', () => {{
                            const curPid = Number(el.dataset.llScrollPid);
                            if (!Number.isNaN(curPid) && el.scrollHeight > el.clientHeight + 2) {{
                                window.__llOlScrollByProj[curPid] = el.scrollTop;
                            }}
                        }}, {{ passive: true }});
                    }}
                    window.__llRestoreOlScroll(pid);

                    // Client-side Outliner Run Drag-and-Drop (zero dragover WebSocket traffic)
                    if (!el.dataset.llDndBound) {{
                        el.dataset.llDndBound = '1';
                        let dragState = null;
                        let activeDropCard = null;
                        let armedRow = null;
                        let hoverExpandEl = null;
                        let hoverExpandTimer = 0;

                        const clearHoverExpand = () => {{
                            if (hoverExpandTimer) {{
                                clearTimeout(hoverExpandTimer);
                                hoverExpandTimer = 0;
                            }}
                            if (hoverExpandEl) {{
                                hoverExpandEl.classList.remove('ll-ol-subgroup--drag-hover');
                                hoverExpandEl = null;
                            }}
                        }};

                        const clearDropCard = () => {{
                            if (!activeDropCard) return;
                            activeDropCard.classList.remove('ll-ol-case--drop-valid', 'll-ol-case--drop-invalid');
                            delete activeDropCard.dataset.dropBadge;
                            activeDropCard = null;
                        }};

                        const cleanupDrag = () => {{
                            clearDropCard();
                            clearHoverExpand();
                            if (dragState && dragState.rowEl) {{
                                dragState.rowEl.classList.remove('ll-ol-run--dragging');
                                dragState.rowEl.removeAttribute('draggable');
                            }}
                            if (armedRow) {{
                                armedRow.removeAttribute('draggable');
                                armedRow = null;
                            }}
                            dragState = null;
                        }};

                        el.addEventListener('mousedown', (e) => {{
                            if (e.target && e.target.closest && e.target.closest('[data-run-menu-btn], [data-case-menu-btn]')) {{
                                e.stopPropagation();
                                return;
                            }}
                            const grip = e.target && e.target.closest ? e.target.closest('[data-run-drag-grip]') : null;
                            if (!grip) return;
                            const row = grip.closest('.ll-ol-run[data-capture-id]');
                            if (!row) return;
                            if (armedRow && armedRow !== row) armedRow.removeAttribute('draggable');
                            armedRow = row;
                            row.setAttribute('draggable', 'true');
                        }});

                        el.addEventListener('mouseup', () => {{
                            if (!dragState && armedRow) {{
                                armedRow.removeAttribute('draggable');
                                armedRow = null;
                            }}
                        }});

                        el.addEventListener('dragstart', (e) => {{
                            const row = e.target && e.target.closest ? e.target.closest('.ll-ol-run[data-capture-id]') : null;
                            if (!row || row.getAttribute('draggable') !== 'true') {{
                                e.preventDefault();
                                return;
                            }}
                            const captureId = Number(row.dataset.captureId);
                            const sourceCaseId = Number(row.dataset.sourceCaseId);
                            const appId = Number(row.dataset.appId || 0);
                            if (!Number.isFinite(captureId) || !Number.isFinite(sourceCaseId)) {{
                                e.preventDefault();
                                return;
                            }}
                            dragState = {{ captureId, sourceCaseId, appId, rowEl: row }};
                            row.classList.add('ll-ol-run--dragging');
                            if (e.dataTransfer) {{
                                e.dataTransfer.effectAllowed = 'move';
                                try {{ e.dataTransfer.setData('text/plain', String(captureId)); }} catch (_) {{}}
                            }}
                        }});

                        el.addEventListener('dragover', (e) => {{
                            if (!dragState) return;
                            const collapsedHdr = e.target && e.target.closest ? e.target.closest('[data-collapsed-node-id]') : null;
                            if (collapsedHdr) {{
                                clearDropCard();
                                e.preventDefault();
                                if (hoverExpandEl !== collapsedHdr) {{
                                    clearHoverExpand();
                                    hoverExpandEl = collapsedHdr;
                                    collapsedHdr.classList.add('ll-ol-subgroup--drag-hover');
                                    const targetNodeId = collapsedHdr.dataset.collapsedNodeId;
                                    hoverExpandTimer = window.setTimeout(() => {{
                                        hoverExpandTimer = 0;
                                        if (dragState && targetNodeId) {{
                                            clearHoverExpand();
                                            el.dispatchEvent(new CustomEvent('ll_group_auto_expand', {{
                                                detail: {{ node_id: targetNodeId }}
                                            }}));
                                        }}
                                    }}, 400);
                                }}
                                return;
                            }}
                            clearHoverExpand();
                            const card = e.target && e.target.closest ? e.target.closest('[data-drop-case-id]') : null;
                            if (!card) {{
                                clearDropCard();
                                return;
                            }}
                            const tgtCaseId = Number(card.dataset.dropCaseId);
                            const tgtAppId = Number(card.dataset.dropAppId || 0);
                            if (!Number.isFinite(tgtCaseId) || tgtCaseId === dragState.sourceCaseId) {{
                                clearDropCard();
                                return;
                            }}
                            const sameApp = !dragState.appId || !tgtAppId || dragState.appId === tgtAppId;
                            if (sameApp) {{
                                e.preventDefault();
                                if (e.dataTransfer) e.dataTransfer.dropEffect = 'move';
                            }}
                            if (activeDropCard !== card) {{
                                clearDropCard();
                                activeDropCard = card;
                                if (sameApp) {{
                                    card.dataset.dropBadge = 'Drop to move → #' + tgtCaseId;
                                    card.classList.add('ll-ol-case--drop-valid');
                                }} else {{
                                    card.dataset.dropBadge = 'Different app';
                                    card.classList.add('ll-ol-case--drop-invalid');
                                }}
                            }}
                        }});

                        el.addEventListener('dragleave', (e) => {{
                            if (!dragState) return;
                            if (!e.relatedTarget || !el.contains(e.relatedTarget)) {{
                                clearDropCard();
                                clearHoverExpand();
                            }}
                        }});

                        el.addEventListener('drop', (e) => {{
                            if (!dragState) return;
                            const card = e.target && e.target.closest ? e.target.closest('[data-drop-case-id]') : null;
                            const st = dragState;
                            cleanupDrag();
                            if (!card) return;
                            const tgtCaseId = Number(card.dataset.dropCaseId);
                            const tgtAppId = Number(card.dataset.dropAppId || 0);
                            const sameApp = !st.appId || !tgtAppId || st.appId === tgtAppId;
                            if (!Number.isFinite(tgtCaseId) || tgtCaseId === st.sourceCaseId || !sameApp) return;
                            e.preventDefault();
                            el.dispatchEvent(new CustomEvent('ll_run_drop', {{
                                detail: {{ capture_id: st.captureId, target_case_id: tgtCaseId }}
                            }}));
                        }});

                        el.addEventListener('click', (e) => {{
                            const tgt = e.target;
                            if (!tgt || !tgt.closest) return;
                            if (tgt.closest('[data-run-drag-grip]')) {{
                                e.stopPropagation();
                                return;
                            }}
                            const caseMenuBtn = tgt.closest('[data-case-menu-btn]');
                            if (caseMenuBtn) {{
                                e.stopPropagation();
                                e.preventDefault();
                                const anchor = document.getElementById('ll-ol-case-menu-anchor');
                                if (anchor) {{
                                    const rect = caseMenuBtn.getBoundingClientRect();
                                    anchor.style.left = Math.round(rect.right) + 'px';
                                    anchor.style.top = Math.round(rect.bottom) + 'px';
                                }}
                                el.dispatchEvent(new CustomEvent('ll_case_menu_open', {{
                                    detail: {{
                                        case_id: Number(caseMenuBtn.dataset.caseId),
                                        group_key: String(caseMenuBtn.dataset.groupKey || '')
                                    }}
                                }}));
                                return;
                            }}
                            const menuBtn = tgt.closest('[data-run-menu-btn]');
                            if (menuBtn) {{
                                e.stopPropagation();
                                e.preventDefault();
                                const row = menuBtn.closest('.ll-ol-run[data-capture-id]');
                                if (!row) return;
                                const anchor = document.getElementById('ll-ol-run-menu-anchor');
                                if (anchor) {{
                                    const rect = menuBtn.getBoundingClientRect();
                                    anchor.style.left = Math.round(rect.right) + 'px';
                                    anchor.style.top = Math.round(rect.bottom) + 'px';
                                }}
                                el.dispatchEvent(new CustomEvent('ll_run_menu_open', {{
                                    detail: {{
                                        case_id: Number(row.dataset.sourceCaseId),
                                        run_id: Number(row.dataset.captureId),
                                        run_index: Number(row.dataset.runIndex || 0)
                                    }}
                                }}));
                                return;
                            }}
                            const runRow = tgt.closest('.ll-ol-run[data-capture-id]');
                            if (runRow) {{
                                e.stopPropagation();
                                el.dispatchEvent(new CustomEvent('ll_run_select', {{
                                    detail: {{
                                        case_id: Number(runRow.dataset.sourceCaseId),
                                        run_id: Number(runRow.dataset.captureId)
                                    }}
                                }}));
                            }}
                        }}, true);

                        el.addEventListener('dragend', cleanupDrag);
                    }}
                }}

                const STORAGE_KEY = 'll.wb.outlinerWidthPx';
                const MIN_DETAIL = 360;
                const pane = document.getElementById('ll-wb-outliner');
                const handle = document.getElementById('ll-wb-resizer');
                if (!pane || !handle) return;

                let currentDepth = {int(wb_data.get("last_max_depth") or 1)};
                const computeDepthMetrics = (depth) => {{
                    const split = pane.parentElement;
                    const total = split ? split.getBoundingClientRect().width : window.innerWidth;
                    const vpCap = Math.floor(total * 0.38);
                    const extra = Math.max(0, (Number(depth) || 0) - 1);
                    const rawFloor = 310 + extra * 16;
                    const minW = Math.max(260, Math.min(rawFloor, vpCap > 0 ? vpCap : rawFloor));
                    const autoFit = Math.max(minW, Math.min(minW + 48, Math.max(minW, vpCap > 0 ? vpCap : minW + 48)));
                    return {{ minW, autoFit, total }};
                }};

                const clamp = (w) => {{
                    const {{ minW, total }} = computeDepthMetrics(currentDepth);
                    const maxW = Math.max(minW, Math.min(Math.floor(total * 0.55), Math.floor(total - MIN_DETAIL)));
                    return Math.round(Math.max(minW, Math.min(maxW, w)));
                }};

                window.__llSyncOutlinerDepth = (depth) => {{
                    currentDepth = Math.max(1, Number(depth) || 1);
                    const {{ minW }} = computeDepthMetrics(currentDepth);
                    pane.style.minWidth = minW + 'px';
                    const curW = Math.round(pane.getBoundingClientRect().width);
                    if (curW > 0 && curW < minW) {{
                        pane.style.width = clamp(minW) + 'px';
                        window.dispatchEvent(new Event('resize'));
                    }}
                }};

                try {{
                    const {{ minW }} = computeDepthMetrics(currentDepth);
                    pane.style.minWidth = minW + 'px';
                    const saved = Number(localStorage.getItem(STORAGE_KEY));
                    if (Number.isFinite(saved) && saved >= 260) {{
                        pane.style.width = clamp(Math.max(saved, minW)) + 'px';
                    }} else {{
                        const curW = Math.round(pane.getBoundingClientRect().width);
                        if (curW > 0 && curW < minW) {{
                            pane.style.width = clamp(minW) + 'px';
                        }}
                    }}
                }} catch (_) {{}}

                if (handle.dataset.llResizeBound) return;
                handle.dataset.llResizeBound = '1';

                let dragging = false;
                let startX = 0;
                let startW = 0;
                let pendingW = null;
                let rafId = 0;

                const applyWidth = () => {{
                    rafId = 0;
                    if (pendingW !== null) {{
                        pane.style.width = pendingW + 'px';
                    }}
                }};

                handle.addEventListener('pointerdown', (e) => {{
                    if (e.button !== 0) return;
                    dragging = true;
                    startX = e.clientX;
                    startW = pane.getBoundingClientRect().width;
                    pendingW = Math.round(startW);
                    handle.classList.add('ll-split-resizer--dragging');
                    document.body.classList.add('ll-resizing-col');
                    try {{ handle.setPointerCapture(e.pointerId); }} catch (_) {{}}
                    e.preventDefault();
                }});

                handle.addEventListener('pointermove', (e) => {{
                    if (!dragging) return;
                    pendingW = clamp(startW + (e.clientX - startX));
                    if (!rafId) rafId = requestAnimationFrame(applyWidth);
                }});

                const finish = (e) => {{
                    if (!dragging) return;
                    dragging = false;
                    if (rafId) {{ cancelAnimationFrame(rafId); rafId = 0; }}
                    if (pendingW !== null) {{
                        pane.style.width = pendingW + 'px';
                        try {{ localStorage.setItem(STORAGE_KEY, String(pendingW)); }} catch (_) {{}}
                    }}
                    handle.classList.remove('ll-split-resizer--dragging');
                    document.body.classList.remove('ll-resizing-col');
                    try {{ handle.releasePointerCapture(e.pointerId); }} catch (_) {{}}
                    window.dispatchEvent(new Event('resize'));
                }};

                handle.addEventListener('pointerup', finish);
                handle.addEventListener('pointercancel', finish);

                handle.addEventListener('dblclick', () => {{
                    const {{ autoFit }} = computeDepthMetrics(currentDepth);
                    const snapped = clamp(autoFit);
                    pane.style.width = snapped + 'px';
                    try {{ localStorage.setItem(STORAGE_KEY, String(snapped)); }} catch (_) {{}}
                    window.dispatchEvent(new Event('resize'));
                }});
            }})();
            """
        )

        # ---------------------------------------------------------------------
        # RIGHT PANE: RUN PROTOCOL BAR + CONTEXT-SENSITIVE ANALYTICS DETAIL
        # ---------------------------------------------------------------------
        detail_shell = ui.element("div").classes("ll-detail-shell")
        with detail_shell:
            @ui.refreshable
            def protocol_strip() -> None:
                q = wb_data.get("queue") or {}
                total_n = int(q.get("total_count") or 0)
                if total_n <= 0:
                    return
                block_idx = int(q.get("block_index") or 1)
                done_n = int(q.get("done_count") or 0)
                step_num = min(done_n + 1, total_n)
                next_it = q.get("next_item")
                is_level1 = wb["sel"].get("level", 1) == 1
                drawer_open = bool(wb.get("protocol_drawer_open", False))
                saved_factors: list[str] = list(q.get("group_by_factors") or [])
                effective_factors: list[str] = list(q.get("effective_group_by_factors") or [])
                group_scope = str(q.get("group_scope") or "within_block")
                restart_warn_mode = str(
                    q.get("restart_warn_mode")
                    or ("every_case" if q.get("require_restart_between_cases", True) else "off")
                )
                factor_labels_map: dict[str, str] = dict(q.get("factor_labels") or {})
                setting_labels_map: dict[str, str] = dict(q.get("setting_labels") or {})

                # Compute setup-change callout relative to currently armed case (if different) or last completed step
                next_transition_dict = dict(q.get("next_transition") or {})
                armed_now = capture_mgr.armed_case_id
                if (
                    next_it is not None
                    and effective_factors
                    and armed_now is not None
                    and int(armed_now) != int(next_it["test_case_id"])
                    and int(armed_now) in wb_data["cases_by_id"]
                    and int(next_it["test_case_id"]) in wb_data["cases_by_id"]
                ):
                    armed_tr = services.compute_step_transition(
                        wb_data["cases_by_id"][int(armed_now)],
                        wb_data["cases_by_id"][int(next_it["test_case_id"])],
                        effective_factors,
                        setting_labels=setting_labels_map,
                    )
                    next_transition_dict = armed_tr.to_dict()
                is_next_boundary = bool(next_transition_dict.get("is_group_boundary"))
                next_boundary_label = str(next_transition_dict.get("label") or "").replace(" -> ", " \u2192 ")

                async def _do_skip() -> None:
                    if not next_it:
                        return
                    client = current_client()
                    try:
                        wb_data["queue"] = await run.io_bound(services.skip_queue_step, int(next_it["id"]))
                        safe_notify(f"Skipped {next_it['short_label']} in Block {block_idx}", client=client, type="info")
                        _refresh_protocol_safe()
                    except Exception as exc:
                        safe_notify(f"Skip failed: {exc}", client=client, type="negative")

                async def _do_reshuffle() -> None:
                    client = current_client()
                    try:
                        wb_data["queue"] = await run.io_bound(services.reshuffle_pending_block, pid_int)
                        safe_notify(f"Reshuffled remaining steps in Block {block_idx}", client=client, type="info")
                        _refresh_protocol_safe()
                    except Exception as exc:
                        safe_notify(f"Reshuffle failed: {exc}", client=client, type="negative")

                def _toggle_drawer() -> None:
                    wb["protocol_drawer_open"] = not bool(wb.get("protocol_drawer_open", False))
                    _refresh_protocol_safe()

                scope_prefix = (
                    f"Across-Blocks · Step {step_num}/{total_n}"
                    if (group_scope == "across_blocks" and effective_factors)
                    else f"Block {block_idx} · Step {step_num}/{total_n}"
                )

                with ui.element("div").classes("ll-protocol-strip"):
                    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                        with ui.row().classes("items-center gap-2 min-w-0 flex-1 flex-nowrap overflow-hidden"):
                            ui.icon("playlist_play", size="16px").classes("ll-text-accent shrink-0")
                            ui.label(scope_prefix).classes(
                                "ll-num text-xs font-semibold ll-text shrink-0"
                            )
                            if next_it:
                                ui.label("— Next:").classes("text-xs ll-text-muted shrink-0")
                                ui.button(
                                    str(next_it["case_label"]),
                                    color=None,
                                    on_click=lambda cid_j=int(next_it["test_case_id"]): select_level2(cid_j),
                                ).props("flat dense no-caps").classes(
                                    "ll-btn-ghost text-xs font-semibold ll-text-accent px-1.5 min-w-0 truncate"
                                ).tooltip("Jump to next scheduled test case")

                        with ui.row().classes("items-center gap-1.5 shrink-0 flex-nowrap"):
                            if next_it and is_next_boundary and next_boundary_label:
                                with ui.row().classes(
                                    "ll-badge ll-badge-warn items-center gap-1 px-2 py-0.5 shrink-0"
                                ).tooltip(
                                    f"Next step crosses a grouped setup boundary: {next_boundary_label}"
                                ):
                                    ui.icon("swap_horiz", size="13px")
                                    ui.label(f"SETUP CHANGE · {next_boundary_label}").classes(
                                        "text-[0.6875rem] font-semibold whitespace-nowrap"
                                    )
                            if next_it:
                                ui.button(
                                    "Arm Next",
                                    icon="bolt",
                                    color=None,
                                    on_click=lambda cid_a=int(next_it["test_case_id"]): guarded_arm_case(
                                        cid_a, focus_after=True
                                    ),
                                ).props("dense no-caps").classes("ll-btn-primary text-[0.72rem] px-2.5")
                            if is_level1 and next_it:
                                ui.button(
                                    "Skip",
                                    icon="skip_next",
                                    color=None,
                                    on_click=_do_skip,
                                ).props("dense no-caps").classes("ll-btn-secondary text-[0.72rem] px-2").tooltip(
                                    "Skip this step in the current block"
                                )
                                ui.button(
                                    "Reshuffle",
                                    icon="shuffle",
                                    color=None,
                                    on_click=_do_reshuffle,
                                ).props("dense no-caps").classes("ll-btn-secondary text-[0.72rem] px-2").tooltip(
                                    "Randomly reorder remaining pending steps (completed history preserved)"
                                )
                            ui.button(
                                "Queue & Protocol",
                                icon="expand_less" if drawer_open else "expand_more",
                                color=None,
                                on_click=_toggle_drawer,
                            ).props("dense no-caps").classes("ll-btn-secondary text-[0.72rem] px-2")

                if drawer_open:
                    avail_factors: list[dict[str, Any]] = list(q.get("available_factors") or [])
                    with ui.element("div").classes("ll-protocol-drawer"):
                        with ui.column().classes("w-full gap-2.5"):
                            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                                if effective_factors:
                                    grp_names = " \u203a ".join(
                                        factor_labels_map.get(fk, fk) for fk in effective_factors
                                    )
                                    scope_lbl = "Across Blocks" if group_scope == "across_blocks" else "Within Block"
                                    grp_mode_tag = f" · Split-Plot: {grp_names} ({scope_lbl})"
                                else:
                                    grp_mode_tag = ""
                                order_hdr_prefix = (
                                    f"Across-Blocks Randomized Order ({done_n}/{total_n} done){grp_mode_tag}"
                                    if (group_scope == "across_blocks" and effective_factors)
                                    else f"Block {block_idx} Randomized Order ({done_n}/{total_n} done){grp_mode_tag}"
                                )
                                ui.label(order_hdr_prefix).classes("ll-section-label")
                                if not is_level1 and next_it:
                                    with ui.row().classes("items-center gap-1"):
                                        ui.button("Skip Next", icon="skip_next", color=None, on_click=_do_skip).props(
                                            "dense no-caps"
                                        ).classes("ll-btn-secondary text-[0.6875rem] px-2")
                                        ui.button("Reshuffle", icon="shuffle", color=None, on_click=_do_reshuffle).props(
                                            "dense no-caps"
                                        ).classes("ll-btn-secondary text-[0.6875rem] px-2")

                            next_id = int(next_it["id"]) if next_it else None
                            q_items = list(q.get("items") or [])

                            def _render_queue_step_chip(it: dict[str, Any]) -> None:
                                st = str(it["status"])
                                is_next = next_id is not None and int(it["id"]) == next_id
                                if st == "completed":
                                    chip_cls, icon_n, st_lbl = "ll-badge-ok", "check_circle", "Done"
                                elif st == "skipped":
                                    chip_cls, icon_n, st_lbl = "ll-badge-warn", "redo", "Skipped"
                                elif is_next:
                                    chip_cls, icon_n, st_lbl = "ll-badge-info", "arrow_forward", "Next"
                                else:
                                    chip_cls, icon_n, st_lbl = "ll-badge-neutral", "radio_button_unchecked", "Pending"

                                tr_info = it.get("transition_from_prev") or {}
                                tr_tip = ""
                                if tr_info.get("is_group_boundary") and tr_info.get("label"):
                                    tr_tip = f" · Setup change: {str(tr_info['label']).replace(' -> ', ' → ')}"

                                with ui.row().classes(
                                    f"ll-badge {chip_cls} items-center gap-1 cursor-pointer px-2 py-0.5"
                                ).on("click", lambda _e, cid_j=int(it["test_case_id"]): select_level2(cid_j)).tooltip(
                                    f"{it['case_label']} · {st_lbl} ({it['run_count']} runs){tr_tip} — click to inspect"
                                ):
                                    ui.icon(icon_n, size="12px")
                                    ui.label(str(it["short_label"])).classes("text-[0.72rem]")
                                    if st == "pending":
                                        ui.button(
                                            icon="bolt",
                                            color=None,
                                            on_click=lambda _e, cid_a=int(it["test_case_id"]): guarded_arm_case(
                                                cid_a, focus_after=True
                                            ),
                                        ).props("flat round dense size=xs").classes("ll-btn-ghost").on(
                                            "click.stop", lambda: None
                                        ).tooltip("Arm this test case")

                            if effective_factors and q_items:
                                # Partition consecutive items by their grouped factor tuple
                                runs_of_groups: list[tuple[str, list[dict[str, Any]]]] = []
                                for it in q_items:
                                    g_badge = str(it.get("group_badge") or "")
                                    if runs_of_groups and runs_of_groups[-1][0] == g_badge:
                                        runs_of_groups[-1][1].append(it)
                                    else:
                                        runs_of_groups.append((g_badge, [it]))

                                with ui.row().classes("w-full gap-2 flex-wrap items-stretch"):
                                    for grp_badge, grp_items in runs_of_groups:
                                        with ui.column().classes("ll-protocol-group gap-1"):
                                            with ui.row().classes("items-center gap-1"):
                                                ui.icon("layers", size="12px").classes("ll-text-subtle")
                                                ui.label(grp_badge or "Group").classes("ll-protocol-group-hdr")
                                            with ui.row().classes("gap-1.5 flex-wrap items-center"):
                                                for it in grp_items:
                                                    _render_queue_step_chip(it)
                            else:
                                with ui.row().classes("w-full gap-1.5 flex-wrap"):
                                    for it in q_items:
                                        _render_queue_step_chip(it)

                            # Protocol & Split-Plot Controls
                            with ui.row().classes("w-full items-start justify-between gap-3 pt-2 ll-divider-t flex-wrap"):
                                with ui.row().classes("items-center gap-2.5 flex-wrap"):
                                    # 1. Group by (keep together) multi-select
                                    factor_opts: dict[str, str] = {}
                                    for f_opt in avail_factors:
                                        fkey = str(f_opt["key"])
                                        flbl = str(f_opt["label"])
                                        dvals = list(f_opt.get("distinct_values") or [])
                                        if len(dvals) <= 3:
                                            factor_opts[fkey] = f"{flbl} ({', '.join(dvals)})"
                                        else:
                                            factor_opts[fkey] = f"{flbl} ({len(dvals)} values)"
                                    for fk in saved_factors:
                                        if fk not in factor_opts:
                                            flbl = factor_labels_map.get(fk, fk)
                                            factor_opts[fk] = f"{flbl} (constant)"

                                    async def _on_group_by_change(e: Any) -> None:
                                        client = current_client()
                                        raw_vals = e.value if isinstance(e.value, (list, tuple)) else []
                                        new_factors = services.normalize_group_by_factors(list(raw_vals))
                                        if new_factors == saved_factors:
                                            return
                                        try:
                                            await run.io_bound(
                                                services.update_project_protocol_settings,
                                                pid_int,
                                                group_by_factors=new_factors,
                                            )
                                            wb_data["queue"] = await run.io_bound(
                                                services.rebuild_pending_queue,
                                                pid_int,
                                                group_by_factors=new_factors,
                                            )
                                            if new_factors:
                                                lbls = " › ".join(
                                                    factor_labels_map.get(k, k) for k in new_factors
                                                )
                                                safe_notify(
                                                    f"Queue grouped by {lbls} (pending steps updated)",
                                                    client=client,
                                                    type="info",
                                                )
                                            else:
                                                safe_notify(
                                                    "Queue grouping cleared (full randomization on pending steps)",
                                                    client=client,
                                                    type="info",
                                                )
                                            _refresh_protocol_safe()
                                            _notify_case_mutated(set(wb_data["cases_by_id"].keys()), structural=False)
                                        except Exception as exc:
                                            safe_notify(f"Failed updating grouping: {exc}", client=client, type="negative")

                                    ui.select(
                                        options=factor_opts,
                                        multiple=True,
                                        value=list(saved_factors),
                                        label="Group by (keep together)",
                                        on_change=_on_group_by_change,
                                    ).props("use-chips dense outlined options-dense").classes(
                                        "min-w-[16rem] max-w-[26rem] text-xs"
                                    ).tooltip(
                                        "Keep selected hard-to-change factors contiguous while randomizing remaining factors inside each group. Selection order defines outer → inner nesting."
                                    )

                                    # 2. Scope (Within Block vs Across Blocks)
                                    async def _on_scope_change(e: Any) -> None:
                                        client = current_client()
                                        new_scope = services.normalize_group_scope(e.value)
                                        if new_scope == group_scope:
                                            return
                                        try:
                                            await run.io_bound(
                                                services.update_project_protocol_settings,
                                                pid_int,
                                                group_scope=new_scope,
                                            )
                                            wb_data["queue"] = await run.io_bound(
                                                services.rebuild_pending_queue,
                                                pid_int,
                                                group_scope=new_scope,
                                            )
                                            safe_notify(
                                                "Grouping scope set to Across Blocks (pending queue rebuilt)"
                                                if new_scope == "across_blocks"
                                                else "Grouping scope set to Within Block (pending queue rebuilt)",
                                                client=client,
                                                type="info",
                                            )
                                            _refresh_protocol_safe()
                                        except Exception as exc:
                                            safe_notify(f"Failed updating scope: {exc}", client=client, type="negative")

                                    ui.select(
                                        options={
                                            "within_block": "Within Block",
                                            "across_blocks": "Across Blocks",
                                        },
                                        value=group_scope,
                                        label="Scope",
                                        on_change=_on_scope_change,
                                    ).props("dense outlined options-dense").classes("w-36 text-xs").tooltip(
                                        "Within Block: true split-plot per block (guards against time/thermal drift). Across Blocks: finishes all replicates of each group before switching."
                                    )

                                    # 3. 3-option Game Restart Warning
                                    async def _on_restart_mode_change(e: Any) -> None:
                                        client = current_client()
                                        new_mode = services.normalize_restart_warn_mode(e.value)
                                        if new_mode == restart_warn_mode:
                                            return
                                        try:
                                            res = await run.io_bound(
                                                services.update_project_protocol_settings,
                                                pid_int,
                                                restart_warn_mode=new_mode,
                                            )
                                            wb_data["queue"]["restart_warn_mode"] = res["restart_warn_mode"]
                                            wb_data["queue"]["require_restart_between_cases"] = res[
                                                "require_restart_between_cases"
                                            ]
                                            safe_notify(
                                                f"Restart guard set to: {new_mode.replace('_', ' ')}",
                                                client=client,
                                                type="positive",
                                            )
                                            _notify_case_mutated(set(wb_data["cases_by_id"].keys()), structural=False)
                                        except Exception as exc:
                                            safe_notify(f"Failed saving restart guard: {exc}", client=client, type="negative")

                                    ui.select(
                                        options={
                                            "off": "Off",
                                            "group_change": "On group change",
                                            "every_case": "Every case",
                                        },
                                        value=restart_warn_mode,
                                        label="Restart Warning",
                                        on_change=_on_restart_mode_change,
                                    ).props("dense outlined options-dense").classes("w-40 text-xs").tooltip(
                                        "Warn if the game was not restarted: Off, On group change (only when crossing a grouped setup boundary), or Every case."
                                    )
                                    if (
                                        restart_warn_mode == "off"
                                        and "same_session" not in (wb_data.get("suppressed_warnings") or set())
                                    ):
                                        ui.button(
                                            "Hide Same Session warnings for this project",
                                            icon="visibility_off",
                                            color=None,
                                            on_click=lambda: _set_warn_pref("same_session", True),
                                        ).props("flat dense no-caps").classes(
                                            "text-[0.6875rem] ll-text-accent px-1.5 shrink-0"
                                        ).tooltip(
                                            "Mute Same Session / Shared PID warnings in Workbench for your author view on this project"
                                        )

                                with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                                    exe_in = ui.input(
                                        label="Target Game Executable",
                                        value=str(q.get("target_game_exe") or ""),
                                        placeholder="e.g. Cyberpunk2077.exe",
                                    ).props("dense outlined clearable").classes("w-56 ll-num text-xs")

                                    async def _save_target_exe(override: str | None = None) -> None:
                                        client = current_client()
                                        val = (override if override is not None else (exe_in.value or "")).strip()
                                        try:
                                            res = await run.io_bound(
                                                services.update_project_protocol_settings,
                                                pid_int,
                                                target_game_exe=val or None,
                                            )
                                            wb_data["queue"]["target_game_exe"] = res["target_game_exe"]
                                            if override is not None and not getattr(exe_in, "is_deleted", False):
                                                exe_in.set_value(res["target_game_exe"] or "")
                                            safe_notify(
                                                f"Target game executable set to {res['target_game_exe']}"
                                                if res["target_game_exe"]
                                                else "Cleared target game executable override",
                                                client=client,
                                                type="positive",
                                            )
                                        except Exception as exc:
                                            safe_notify(f"Failed saving executable: {exc}", client=client, type="negative")

                                    exe_in.on("keydown.enter", lambda: _save_target_exe())

                                    async def _open_autodetect_picker() -> None:
                                        client = current_client()
                                        try:
                                            procs = await run.io_bound(list_candidate_game_processes)
                                        except Exception as exc:
                                            safe_notify(f"Process scan failed: {exc}", client=client, type="negative")
                                            return
                                        target_ctx = client if client is not None else wb_client
                                        if target_ctx is None or getattr(target_ctx, "is_deleted", False):
                                            return
                                        with target_ctx:
                                            with ui.dialog() as pdlg, ui.card().classes("ll-dialog w-full max-w-md p-4 gap-2.5"):
                                                with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
                                                    ui.label("Select Running Game Process").classes("text-sm font-semibold ll-text")
                                                    ui.button(icon="close", on_click=pdlg.close).props(
                                                        "flat round dense size=xs"
                                                    ).classes("ll-btn-ghost")
                                                if not procs:
                                                    ui.label("No candidate game windows detected right now.").classes(
                                                        "text-xs ll-text-muted py-2"
                                                    )
                                                else:
                                                    with ui.column().classes("w-full max-h-64 overflow-y-auto gap-1"):
                                                        for pr in procs:
                                                            async def _pick(exe_name: str = pr.exe) -> None:
                                                                pdlg.close()
                                                                await _save_target_exe(exe_name)

                                                            with ui.row().classes(
                                                                "w-full ll-flat-row items-center justify-between px-2.5 py-1.5 cursor-pointer text-xs"
                                                            ).on("click", _pick):
                                                                ui.label(pr.exe).classes("ll-num font-semibold ll-text")
                                                                ui.label(f"PID {pr.pid} · {pr.start_time_str}").classes(
                                                                    "ll-num text-[0.6875rem] ll-text-muted"
                                                                )
                                            pdlg.open()

                                    ui.button("Save", color=None, on_click=lambda: _save_target_exe()).props(
                                        "dense no-caps"
                                    ).classes("ll-btn-secondary text-xs px-2")
                                    ui.button(
                                        "Auto-detect",
                                        icon="radar",
                                        color=None,
                                        on_click=_open_autodetect_picker,
                                    ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2").tooltip(
                                        "Scan currently running windowed processes to pick the game .exe"
                                    )

                            if group_scope == "across_blocks":
                                with ui.row().classes("w-full items-center gap-1.5"):
                                    ui.icon("info", size="13px").classes("ll-text-warning shrink-0")
                                    ui.label(
                                        "Across Blocks minimizes setup changes, but grouped factors may be confounded with thermal or session drift."
                                    ).classes("text-[0.6875rem] ll-text-warning")

            protocol_strip()
            safe_protocol_ref["fn"] = guard_refreshable(protocol_strip)

        @ui.refreshable
        def detail_pane() -> None:
            active_l2_ref["cid"] = None
            active_l2_ref["update"] = None
            active_l2_live_ref["cid"] = None
            active_l2_live_ref["push"] = None
            active_l2_live_ref["clear"] = None
            active_l2_live_ref["hide_badge"] = None
            active_l2_live_ref["has_chart"] = False
            active_l2_live_ref["metric"] = None
            active_l2_live_ref["mode"] = None
            cases_now = wb_data["cases"]
            cases_by_id = wb_data["cases_by_id"]
            with ui.element("div").classes("ll-detail-pane"):
                sel = wb["sel"]
                if not cases_now or sel.get("level") == 0:
                    _set_sys_drawer_context(None, None)
                    _render_level0_project_root()
                    return

                if sel["level"] == 1:
                    _set_sys_drawer_context(None, None)
                    _render_level1_group()
                elif sel["level"] == 2:
                    tc = cases_by_id.get(sel.get("case_id"))
                    if tc:
                        _render_level2_case(tc)
                    else:
                        _set_sys_drawer_context(None, None)
                        _render_level1_group()
                else:
                    tc = cases_by_id.get(sel.get("case_id"))
                    rid = sel.get("run_id")
                    if tc and rid:
                        _render_level3_run(tc, int(rid))
                    elif tc:
                        _render_level2_case(tc)
                    else:
                        _render_level1_group()

        # =====================================================================
        # LEVEL 0: PROJECT ROOT QUICK-CAPTURE OVERVIEW
        # =====================================================================
        def _render_level0_project_root() -> None:
            cur_proj = wb_data["proj"]
            p_name = str(cur_proj.get("name") or f"Project #{pid_int}")
            p_desc = str(cur_proj.get("description") or "").strip()
            cases_now = wb_data["cases"]
            total_cases = len(cases_now)
            total_runs = sum(int(c.get("run_count") or 0) for c in cases_now)
            is_quick_armed = capture_mgr.is_project_root_armed(pid_int)
            hk_combo = capture_mgr.settings.effective_bridge_hotkey_combo()
            hk_st = capture_mgr.bridge_hotkey_status()
            focused_3d = capture_mgr.resolve_focused_3d_target()
            quick_cases = [
                c for c in cases_now if str(c.get("created_via") or "").strip().lower() == "quick_capture"
            ]

            with ui.column().classes("w-full max-w-4xl gap-4 p-4"):
                # Header card
                with ui.column().classes("w-full ll-panel p-4 gap-3"):
                    with ui.row().classes("w-full items-start justify-between gap-3 flex-wrap"):
                        with ui.column().classes("gap-1 min-w-0 flex-1"):
                            with ui.row().classes("items-center gap-2 flex-wrap"):
                                ui.icon("folder_special" if is_quick_armed else "folder_open", size="20px").style(
                                    "color: #22D3EE;" if is_quick_armed else ""
                                ).classes("" if is_quick_armed else "ll-text-muted")
                                ui.label(p_name).classes("text-base font-semibold ll-text")
                                if is_quick_armed:
                                    ui.label("QUICK ARMED").classes(
                                        "ll-badge ll-badge-quick-arm text-[0.65rem] font-semibold tracking-wide"
                                    )
                                else:
                                    ui.label("STANDBY").classes(
                                        "ll-badge ll-badge-neutral text-[0.65rem] font-semibold tracking-wide"
                                    )
                            if p_desc:
                                ui.label(p_desc).classes("text-xs ll-text-muted")
                            ui.label(
                                f"{total_cases} {'case' if total_cases == 1 else 'cases'} · "
                                f"{total_runs} {'run' if total_runs == 1 else 'runs'} · "
                                f"Primary domain: {normalize_project_domain(cur_proj.get('primary_domain')).title()}"
                            ).classes("text-xs ll-num ll-text-subtle")

                        with ui.row().classes("items-center gap-2 flex-wrap shrink-0"):
                            ui.button(
                                "Quick Armed" if is_quick_armed else "Arm Project Root",
                                icon="bolt",
                                color=None,
                                on_click=_toggle_quick_arm_project_root,
                            ).props("dense no-caps").classes(
                                ("ll-btn-quick-arm" if is_quick_armed else "ll-btn-secondary") + " text-xs px-3"
                            )
                            ui.button(
                                "+ Case",
                                icon="add",
                                color=None,
                                on_click=lambda: open_case_dialog(
                                    pid_int,
                                    wb_data["ref_data"],
                                    on_saved=on_case_saved,
                                    template_case=ui_state.get("last_template"),
                                    primary_domain=cur_proj.get("primary_domain"),
                                ),
                            ).props("dense no-caps").classes("ll-btn-primary text-xs px-3")
                            ui.button(
                                "+ Plan Matrix",
                                icon="grid_on",
                                color=None,
                                on_click=lambda: open_matrix_planner_dialog(
                                    pid_int,
                                    on_created=on_data_changed,
                                    primary_domain=cur_proj.get("primary_domain"),
                                ),
                            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-3")

                    # Readiness telemetry strip
                    with ui.grid(columns=3).classes("w-full gap-2.5 pt-2 ll-divider-t"):
                        with ui.column().classes("ll-surface-inset ll-border p-2.5 gap-0.5").style("border-radius: 3px;"):
                            ui.label("CAPTURE HOTKEY").classes("text-[0.625rem] font-semibold tracking-wider ll-text-subtle")
                            ui.label(hk_combo).classes("text-xs font-semibold ll-num ll-text")
                            hk_detail = (
                                "Global listener active"
                                if hk_st.active
                                else (
                                    "Switch source to PresentMon Bridge for hotkey"
                                    if capture_mgr.settings.capture_source != "PRESENTMON_BRIDGE"
                                    else "Listener paused / inactive"
                                )
                            )
                            ui.label(hk_detail).classes("text-[0.68rem] ll-text-muted")

                        with ui.column().classes("ll-surface-inset ll-border p-2.5 gap-0.5").style("border-radius: 3px;"):
                            ui.label("DETECTED 3D TARGET").classes("text-[0.625rem] font-semibold tracking-wider ll-text-subtle")
                            if focused_3d is not None:
                                ui.label(str(focused_3d.get("exe_name") or "")).classes(
                                    "text-xs font-semibold ll-num ll-text-positive truncate w-full"
                                )
                                ui.label(f"PID {focused_3d.get('pid')} · ready to capture").classes(
                                    "text-[0.68rem] ll-text-muted"
                                )
                            else:
                                ui.label("None focused").classes("text-xs font-semibold ll-text-muted")
                                ui.label("Focus any 3D application to quick-capture").classes(
                                    "text-[0.68rem] ll-text-subtle"
                                )

                        with ui.column().classes("ll-surface-inset ll-border p-2.5 gap-0.5").style("border-radius: 3px;"):
                            ui.label("QUICK-CAPTURE MODE").classes("text-[0.625rem] font-semibold tracking-wider ll-text-subtle")
                            ui.label("New case per capture").classes("text-xs font-semibold ll-text")
                            ui.label(
                                "Stays armed across captures · zero orphan cases on abort"
                            ).classes("text-[0.68rem] ll-text-muted")

                # Recent Quick-Captured Cases / Runs
                with ui.column().classes("w-full ll-panel p-4 gap-2.5"):
                    with ui.row().classes("w-full items-center justify-between gap-2"):
                        ui.label("RECENT QUICK-CAPTURED CASES").classes("ll-section-label")
                        ui.label(f"{len(quick_cases)} quick-captured").classes("text-[0.6875rem] ll-num ll-text-subtle")

                    if not quick_cases:
                        ui.label(
                            "No quick-captured cases yet. Focus a 3D app and press "
                            f"{hk_combo} while Quick Armed — Back Porch will auto-register the app, "
                            "record observable telemetry, and create a fresh test case on completion."
                        ).classes("text-xs ll-text-muted leading-relaxed")
                    else:
                        with ui.column().classes("w-full gap-1.5"):
                            for qc in reversed(quick_cases[-12:]):
                                qid = int(qc["id"])
                                q_app = str(qc.get("app_title") or qc.get("tested_app") or f"Case #{qid}")
                                q_scene = str(qc.get("scene_name") or "").strip()
                                q_kpi = format_outliner_case_kpi(qc, cur_proj.get("primary_domain"))
                                q_runs = qc.get("run_summaries") or []
                                q_note = ""
                                q_time = ""
                                if q_runs:
                                    q_time = str(q_runs[0].get("time_str") or "")
                                    for r_item in q_runs:
                                        nt = " ".join(str(r_item.get("note") or "").split())
                                        if nt:
                                            q_note = nt
                                            break
                                with ui.row().classes(
                                    "w-full items-center justify-between gap-2 px-3 py-2 ll-surface-inset ll-border cursor-pointer flex-nowrap"
                                ).style("border-radius: 3px;").on("click", lambda _e, xid=qid: select_level2(xid)):
                                    with ui.row().classes("items-center gap-2 min-w-0 flex-1 flex-nowrap"):
                                        ui.label(f"#{qid}").classes("ll-num text-xs font-semibold ll-text-muted shrink-0")
                                        ui.label(q_app).classes("text-xs font-semibold ll-text truncate")
                                        if q_scene:
                                            ui.label(q_scene).classes("ll-badge ll-badge-info text-[0.625rem] shrink-0")
                                        if q_note:
                                            ui.label(q_note).classes("text-[0.6875rem] ll-text-muted italic truncate")
                                        elif q_time:
                                            ui.label(f"Quick · {q_time}").classes("text-[0.66rem] ll-num ll-text-subtle shrink-0")
                                    with ui.row().classes("items-center gap-2 shrink-0 flex-nowrap ll-num text-xs"):
                                        if q_kpi["primary"]:
                                            ui.label(q_kpi["primary"]).classes("font-semibold ll-text")
                                        ui.icon("chevron_right", size="16px").classes("ll-text-subtle")

        # =====================================================================
        # LEVEL 1: CONDITION GROUP COMPARISON (ECharts Horizontal Bars + Table)
        # =====================================================================
        def _render_level1_group() -> None:
            cur_proj = wb_data["proj"]
            cases_now = wb_data["cases"]
            omnibus_now = wb_data["omnibus"]
            sup_w_l1 = wb_data.get("suppressed_warnings") or set()
            tree_l1 = get_visible_tree()
            sel_gkey = wb["sel"].get("group_key")
            grp_node = (
                tree_l1["nodes_by_id"].get(str(sel_gkey))
                if sel_gkey is not None
                else None
            ) or (tree_l1["roots"][0] if tree_l1["roots"] else None)
            visible_cases = grp_node["all_cases"] if grp_node else []
            hoisted_dims = grp_node["hoisted_dimensions"] if grp_node else frozenset()

            proj_domain = normalize_project_domain(cur_proj.get("primary_domain"))
            cur_laft_preset = _active_laft_preset()
            cur_laft_short = str(LAFT_PRESETS[cur_laft_preset]["short"])
            raw_req_dom = str(wb.get("group_display_metric") or proj_domain).strip().lower()
            req_group_domain = "laft" if raw_req_dom == "laft" else normalize_project_domain(raw_req_dom)
            measured_all = [c for c in visible_cases if is_case_measured(c)]

            # Check which domains actually have data in this group; fall back cleanly if requested has none
            domain_vals_cache: dict[str, dict[int, dict[str, Any]]] = {}
            for dom_k in ("framerate", "frametime", "latency", "efficiency", "laft"):
                domain_vals_cache[dom_k] = {
                    int(c["id"]): extract_case_group_metric(c, dom_k, laft_preset=cur_laft_preset)
                    for c in measured_all
                }

            def _domain_has_data(dom_k: str) -> bool:
                return any(v.get("value") is not None for v in domain_vals_cache[dom_k].values())

            active_group_domain = req_group_domain
            if measured_all and not _domain_has_data(active_group_domain):
                for fb_dom in ("framerate", "frametime", "latency", "efficiency", "laft"):
                    if _domain_has_data(fb_dom):
                        active_group_domain = fb_dom
                        break

            grp_spec = resolve_group_view_metric_spec(active_group_domain, laft_preset=cur_laft_preset)
            grp_vals_by_case = domain_vals_cache[active_group_domain]
            higher_better = bool(grp_spec["higher_is_better"])
            measured = sorted(
                measured_all,
                key=lambda c: (
                    grp_vals_by_case[int(c["id"])].get("value") is None,
                    (
                        -float(grp_vals_by_case[int(c["id"])]["value"])
                        if higher_better
                        else float(grp_vals_by_case[int(c["id"])]["value"])
                    )
                    if grp_vals_by_case[int(c["id"])].get("value") is not None
                    else float("inf"),
                    int(c["id"]),
                ),
            )
            planned = [c for c in visible_cases if not is_case_measured(c)]
            chart_measured = [c for c in measured if grp_vals_by_case[int(c["id"])].get("value") is not None]
            is_filtered = active_facet_count() > 0 or bool(wb["search"].strip())

            # Detect mixed HW E2E + SW PC before computing group omnibus KW
            mixed_cls = len(
                {(c.get("latency_source") or {}).get("measurement_class") for c in measured if c.get("latency_source")}
            ) > 1
            grp_omnibus_items = [c["_omnibus_group"] for c in measured if c.get("_omnibus_group")]
            if mixed_cls:
                grp_om = compute_project_omnibus([], target_runs_per_case=int(cur_proj["target_runs_per_case"]))
                shot_p = None
            elif len(grp_omnibus_items) >= 2:
                grp_om = compute_project_omnibus(
                    grp_omnibus_items,
                    target_runs_per_case=int(cur_proj["target_runs_per_case"]),
                )
                shot_p = (grp_om.get("shot_level") or {}).get("p_value")
            else:
                grp_om = compute_project_omnibus([], target_runs_per_case=int(cur_proj["target_runs_per_case"]))
                shot_p = None

            grp_cases_for_meta = measured or visible_cases
            grp_invariants = analyze_case_invariants(
                grp_cases_for_meta,
                wb_data["ref_data"],
                group_by="app-cap-tech",
            )
            eff_hoisted_dims = (
                grp_node.get("effective_hoisted_dimensions", hoisted_dims)
                if grp_node
                else hoisted_dims
            )
            grp_pill_plan = compute_sibling_pill_plan(
                visible_cases,
                hoisted_dimensions=eff_hoisted_dims,
                invariants=grp_invariants,
                setting_defs=wb_data["ref_data"].get("application_setting_defs"),
                ref_data=wb_data["ref_data"],
                dark_mode=dark_mode,
            )
            grp_card_pills_by_id: dict[int, list[dict[str, Any]]] = grp_pill_plan["case_pills"]
            grp_shared_const_pills: list[dict[str, Any]] = grp_pill_plan["shared_constants"]
            grp_shared_pipe_pills = [
                sc for sc in grp_shared_const_pills if sc.get("category") == "pipeline"
            ]
            common_set = grp_invariants["project_common_set"]
            shared_meta = grp_invariants["group_header"]
            total_samples = sum(int(c["stats"]["count"] or 0) for c in measured)

            # Header (with clickable multi-level breadcrumb when scoped to a sub-group)
            with ui.element("div").classes("ll-detail-header"):
                with ui.row().classes("w-full items-start justify-between gap-2 flex-wrap"):
                    with ui.column().classes("gap-1 min-w-0 flex-1 max-w-full"):
                        with ui.row().classes("w-full items-center gap-1.5 flex-wrap min-w-0"):
                            if grp_node and len(grp_node["breadcrumb"]) > 1:
                                crumbs = grp_node["breadcrumb"]
                                crumb_ids = grp_node["breadcrumb_ids"]
                                for c_idx, c_lbl in enumerate(crumbs):
                                    if c_idx > 0:
                                        ui.label("›").classes("text-[0.8rem] ll-text-subtle shrink-0")
                                    if c_idx < len(crumbs) - 1:
                                        anc_id = str(crumb_ids[c_idx])
                                        ui.label(str(c_lbl)).classes(
                                            "text-[0.8rem] font-medium ll-breadcrumb-btn break-words min-w-0"
                                        ).on("click", lambda _e, xid=anc_id: select_level1(xid)).tooltip(
                                            f"Step up to {c_lbl}"
                                        )
                                    else:
                                        ui.label(str(c_lbl)).classes(
                                            "text-[0.845rem] font-semibold ll-text break-words min-w-0"
                                        )
                            else:
                                ui.label(grp_node["label"] if grp_node else cur_proj["name"]).classes(
                                    "text-[0.845rem] font-semibold ll-text break-words min-w-0"
                                )
                            if is_filtered:
                                ui.label(f"Filtered ({len(visible_cases)} / {len(cases_now)} cases)").classes(
                                    "ll-badge ll-badge-info ll-num"
                                )
                            if mixed_cls:
                                ui.label("Mixed HW E2E + SW PC").classes("ll-badge ll-badge-warn")
                                ui.label("KW: N/A (mixed HW/SW)").classes("ll-badge ll-badge-warn ll-num")
                            elif shot_p is not None:
                                kw_cls = "ll-badge-ok" if shot_p < 0.05 else "ll-badge-warn"
                                ui.label(f"Subset KW (samples): p = {fmt_p(shot_p)}").classes(
                                    f"ll-badge {kw_cls} ll-num"
                                )

                        sub_bits = [f"{len(measured)} measured", f"{len(planned)} planned", f"{total_samples:,} valid samples"]
                        if shared_meta["header_bits"]:
                            sub_bits.extend(shared_meta["header_bits"])

                        sys_val = shared_meta["system"]
                        os_val = shared_meta["os"]
                        app_settings = shared_meta["app_settings"]
                        has_sys_or_os = bool(sys_val or os_val)

                        with ui.row().classes("w-full items-center gap-x-2 gap-y-1 flex-wrap min-w-0"):
                            ui.label(" · ".join(sub_bits)).classes(
                                "text-[0.72rem] ll-text-muted break-words min-w-0"
                            )
                            if "preset" in hoisted_dims and grp_cases_for_meta:
                                h_preset = str(
                                    grp_cases_for_meta[0].get("app_preset_name")
                                    or grp_cases_for_meta[0].get("preset_name")
                                    or ""
                                ).strip()
                                if h_preset:
                                    ui.label(h_preset).classes("ll-tag ll-tag-preset shrink-0").tooltip(
                                        f"Shared App Preset: {h_preset}"
                                    )
                            if "scene" in hoisted_dims and grp_cases_for_meta:
                                h_scene = str(grp_cases_for_meta[0].get("scene_name") or "").strip()
                                if h_scene:
                                    ui.label(h_scene).classes("ll-tag ll-tag-qt0 shrink-0").tooltip(
                                        f"Shared Scene: {h_scene}"
                                    )
                            if "hw_profile" in hoisted_dims and grp_cases_for_meta:
                                h_prof = str(grp_cases_for_meta[0].get("component_profiles_summary") or "").strip()
                                if h_prof:
                                    ui.label(h_prof).classes("ll-tag ll-tag-neutral ll-tag-mono shrink-0").tooltip(
                                        f"Shared Hardware Profile: {h_prof}"
                                    )
                            for sc_pipe in grp_shared_pipe_pills:
                                p_cls = str(sc_pipe.get("css_class") or "ll-tag ll-tag-neutral") + " shrink-0"
                                p_lbl = ui.label(str(sc_pipe["text"])).classes(p_cls)
                                if sc_pipe.get("css_style"):
                                    p_lbl.style(str(sc_pipe["css_style"]))
                                p_lbl.tooltip(
                                    str(sc_pipe.get("tooltip") or f"Shared Pipeline: {sc_pipe['text']}")
                                )
                            for s_item in grp_invariants["summary_items"]:
                                s_clrs = resolve_tech_pill_colors(
                                    s_item["tech_name"],
                                    s_item["role"],
                                    vendor=s_item.get("vendor") or None,
                                    dark_mode=dark_mode,
                                )
                                ui.label(s_item["label"]).classes("ll-tag ll-tag-mono shrink-0").style(
                                    pill_style_css(s_clrs)
                                )
                            if has_sys_or_os or app_settings:
                                if has_sys_or_os and app_settings:
                                    chip_lbl = f"System & Settings ({len(app_settings)})"
                                elif app_settings:
                                    chip_lbl = f"App Settings ({len(app_settings)})"
                                else:
                                    chip_lbl = "System & OS"

                                tip_lines: list[str] = []
                                if sys_val:
                                    tip_lines.append(f"System: {sys_val}")
                                if os_val:
                                    tip_lines.append(f"OS: {os_val}")
                                if app_settings:
                                    tip_lines.append("Settings: " + " · ".join(app_settings))
                                tip_lines.append("Click to pin details")

                                with ui.button(
                                    chip_lbl,
                                    icon="tune",
                                    color=None,
                                ).props("flat dense no-caps").classes(
                                    "ll-chip-off text-[0.6875rem] px-2 shrink-0"
                                ).tooltip("\n".join(tip_lines)):
                                    with ui.menu().classes("ll-dialog p-3").style("max-width: 440px;"):
                                        with ui.column().classes("w-full gap-2.5"):
                                            if has_sys_or_os:
                                                with ui.column().classes("w-full gap-1"):
                                                    ui.label("System & OS").classes("ll-section-label")
                                                    if sys_val:
                                                        with ui.row().classes("w-full items-baseline gap-1.5 text-xs flex-nowrap"):
                                                            ui.label("System:").classes("ll-text-subtle shrink-0")
                                                            ui.label(sys_val).classes("ll-text ll-num break-words")
                                                    if os_val:
                                                        with ui.row().classes("w-full items-baseline gap-1.5 text-xs flex-nowrap"):
                                                            ui.label("OS:").classes("ll-text-subtle shrink-0")
                                                            ui.label(os_val).classes("ll-text ll-num break-words")
                                            if app_settings:
                                                sep_cls = "pt-2 ll-divider-t" if has_sys_or_os else ""
                                                with ui.column().classes(f"w-full gap-1.5 {sep_cls}"):
                                                    ui.label(f"Application Settings ({len(app_settings)})").classes("ll-section-label")
                                                    with ui.row().classes("w-full gap-1 flex-wrap"):
                                                        for tok in app_settings:
                                                            ui.label(tok).classes("ll-tag ll-tag-neutral")

                    with ui.row().classes("items-center gap-1.5 shrink-0 flex-wrap"):
                        if measured:
                            def set_group_display_metric(dom_val: str) -> None:
                                norm_d = "laft" if str(dom_val).strip().lower() == "laft" else normalize_project_domain(dom_val)
                                if wb.get("group_display_metric") != norm_d:
                                    wb["group_display_metric"] = norm_d
                                    _refresh_detail_safe()

                            metric_opts = [
                                (dk, dl, di)
                                for dk, dl, di in (
                                    ("framerate", "FPS", "speed"),
                                    ("frametime", "Frametime", "timeline"),
                                    ("latency", "Latency", "timer"),
                                    ("efficiency", "Efficiency", "bolt"),
                                    ("laft", f"LAFT {cur_laft_short}", "balance"),
                                )
                                if _domain_has_data(dk) or dk == active_group_domain
                            ]
                            if len(metric_opts) >= 2:
                                segmented_toggle(metric_opts, active_group_domain, set_group_display_metric)

                            if active_group_domain == "laft":
                                def _on_grp_laft_preset(new_p: str) -> None:
                                    if _active_laft_preset() != normalize_laft_preset(new_p):
                                        _set_laft_preset(new_p)
                                        _refresh_detail_safe()

                                segmented_toggle(
                                    [(pk, str(LAFT_PRESETS[pk]["short"]), None) for pk in LAFT_PRESET_ORDER],
                                    cur_laft_preset,
                                    _on_grp_laft_preset,
                                )

                        group_mode = wb.get("group_chart_mode", "range")
                        if group_mode not in ("bars", "range"):
                            group_mode = "range"
                            wb["group_chart_mode"] = "range"

                        def set_group_chart_mode(mode: str) -> None:
                            if wb.get("group_chart_mode") != mode:
                                wb["group_chart_mode"] = mode
                                _refresh_detail_safe()

                        if measured:
                            segmented_toggle(
                                [
                                    ("bars", "Bars", "bar_chart"),
                                    ("range", "Range", "linear_scale"),
                                ],
                                group_mode,
                                set_group_chart_mode,
                            )

                        meas_ids = [int(c["id"]) for c in measured]
                        ui.button(
                            "Send to Chart Studio",
                            icon="arrow_forward",
                            on_click=lambda ids=meas_ids: on_send_to_studio(ids),
                        ).props("dense no-caps").classes("ll-btn-primary text-xs px-2.5")

            if not measured:
                with ui.column().classes("w-full flex-1 items-center justify-center gap-2 p-6"):
                    ui.label("No measured test cases in this group yet.").classes("text-sm ll-text-muted")
                    if planned:
                        p0 = planned[0]
                        ui.button(
                            f"Arm Next Planned Case (#{p0['id']})",
                            icon="bolt",
                            color=None,
                            on_click=lambda xid=int(p0["id"]): guarded_arm_case(xid, focus_after=True),
                        ).props("dense no-caps").classes("ll-btn-positive text-xs px-3")
                return

            # Upper ECharts Pane (~47%): Bars | Range
            grp_varying_hw = (
                compute_varying_hw_profile_pills(visible_cases)
                if "hw_profile" not in hoisted_dims
                else {}
            )
            rev = list(reversed(measured))
            labels = []
            colors_by_id: dict[int, str] = {}
            for c in rev:
                cid_r = int(c["id"])
                c_pills = grp_card_pills_by_id.get(cid_r)
                short_lbl = format_case_short_label(
                    c,
                    varying_hw_pills=grp_varying_hw.get(cid_r),
                    card_pills=c_pills,
                    include_app=("tested_app" not in common_set and "app_cap" not in hoisted_dims),
                )
                extra_tag = ""
                if not c_pills and not is_empty_pipeline_case(c):
                    if c.get("fg_app_version") and str(c["fg_app_version"]) not in short_lbl:
                        extra_tag = f" ({c['fg_app_version']})"
                    elif (
                        c.get("tested_latency_reduction_tech")
                        and str(c["tested_latency_reduction_tech"]) not in short_lbl
                    ):
                        extra_tag = f" ({c['tested_latency_reduction_tech']})"
                lbl = f"#{cid_r} {short_lbl}{extra_tag}".strip()
                labels.append(lbl)
                colors_by_id[cid_r] = bar_color_for_case(c)

            group_mode = wb.get("group_chart_mode", "range")
            if group_mode not in ("bars", "range"):
                group_mode = "range"

            with ui.element("div").classes("ll-upper-chart relative"):
                if not chart_measured:
                    with ui.column().classes("w-full h-full items-center justify-center gap-1.5 p-6 text-center"):
                        ui.icon("speed", size="28px").classes("ll-text-subtle")
                        ui.label(f"No {grp_spec['label']} Data in Group").classes("text-sm font-semibold ll-text")
                        ui.label(
                            "Select a case below to inspect available telemetry, or switch the group metric above."
                        ).classes("text-xs ll-text-muted max-w-lg")
                elif group_mode == "range":
                    range_opt = build_group_range_option(
                        rev,
                        labels,
                        pal,
                        [colors_by_id[int(c["id"])] for c in rev],
                        metric_spec=grp_spec,
                        values_by_case=grp_vals_by_case,
                    )

                    def on_range_click(e: Any) -> None:
                        if isinstance(e.data, dict) and e.data.get("caseId"):
                            select_level2(int(e.data["caseId"]))
                        elif isinstance(e.data_index, int) and 0 <= e.data_index < len(rev):
                            select_level2(int(rev[e.data_index]["id"]))

                    ui.echart(range_opt, on_point_click=on_range_click, renderer="svg").classes("ll-echart-box")

                else:
                    bars_opt = build_group_bars_option(
                        rev,
                        labels,
                        pal,
                        [colors_by_id[int(c["id"])] for c in rev],
                        metric_spec=grp_spec,
                        values_by_case=grp_vals_by_case,
                    )

                    def on_bar_click(e: Any) -> None:
                        if isinstance(e.data, dict) and e.data.get("caseId"):
                            select_level2(int(e.data["caseId"]))

                    ui.echart(bars_opt, on_point_click=on_bar_click, renderer="svg").classes("ll-echart-box")

            # Lower 2-Column Split (~53%): Left Comparison Table (65%) + Right Group Diagnostics (35%)
            grp_baseline_res = resolve_group_baseline(visible_cases)
            base_cid: int | None = grp_baseline_res["baseline_case_id"]
            base_source: str = str(grp_baseline_res["source"])
            all_explicit_ids: list[int] = list(grp_baseline_res["all_explicit_ids"])
            group_case_ids = tuple(int(c["id"]) for c in visible_cases)
            base_val_raw = grp_vals_by_case.get(base_cid, {}).get("value") if base_cid is not None else None
            base_val: float | None = float(base_val_raw) if base_val_raw is not None else None
            g_dec = int(grp_spec["decimals"])
            g_unit = str(grp_spec["unit"])
            g_tol = float(grp_spec["delta_tol"])
            g_pos_good = bool(grp_spec["positive_delta_is_good"])
            is_lat_group = active_group_domain == "latency"
            is_laft_group = active_group_domain == "laft"
            base_laft_dict = grp_vals_by_case.get(base_cid, {}).get("laft") if (is_laft_group and base_cid is not None) else None
            mixed_laft_sources = is_laft_group and len(
                {
                    str(v.get("latency_source"))
                    for v in grp_vals_by_case.values()
                    if v.get("latency_source")
                }
            ) > 1

            # Secondary reference columns complement the active domain without duplicating it
            if active_group_domain == "framerate":
                ref_col_a, ref_col_b = "Lat ms", "GPU W"
            elif active_group_domain == "frametime":
                ref_col_a, ref_col_b = "FPS", "GPU W"
            elif active_group_domain in ("efficiency", "laft"):
                ref_col_a, ref_col_b = "FPS", "Lat ms"
            else:
                ref_col_a, ref_col_b = "FPS", "GPU W"

            with ui.element("div").classes("ll-lower-split"):
                # Left 65%: Group Comparison Table
                with ui.element("div").classes("ll-lower-col ll-lower-col-left").style("flex: 0 0 65%;"):
                    with ui.row().classes("w-full items-center justify-between gap-2 ll-col-head flex-wrap"):
                        ui.label("Group Comparison Table (click row to inspect case)").classes("ll-section-label")
                        if base_cid is not None:
                            src_tag = "Explicit" if base_source == "explicit" else "Auto"
                            extra_exp = (
                                f" · +{len(all_explicit_ids) - 1} in sub-groups"
                                if len(all_explicit_ids) > 1
                                else ""
                            )
                            base_lbl = (
                                f"Baseline: #{base_cid} ({base_val:.{g_dec}f} {g_unit}) ({src_tag}){extra_exp}"
                                if base_val is not None
                                else f"Baseline: #{base_cid} ({src_tag}){extra_exp}"
                            )
                            ui.label(base_lbl).classes("ll-num text-[0.6875rem] ll-text-subtle")
                        else:
                            with ui.row().classes("items-center gap-1.5 text-[0.6875rem] ll-text-subtle flex-nowrap"):
                                ui.label("Baseline: Not set").classes("font-medium")
                                ui.label("·").classes("opacity-60")
                                ui.label("Click ⚓ on any row to set baseline").classes("opacity-85")

                    all_table_pill_cats = {
                        str(p.get("category") or "")
                        for c in measured
                        for p in (grp_card_pills_by_id.get(int(c["id"])) or ())
                    }
                    factor_col_title = (
                        "Tech Stack"
                        if (not all_table_pill_cats or all_table_pill_cats <= {"pipeline"})
                        else "Varying Factors"
                    )
                    with ui.element("div").classes("ll-col-scroll"):
                        with ui.row().classes("w-full ll-table-head px-2.5 py-1.5 items-center flex-nowrap gap-2 sticky top-0 z-10"):
                            ui.label("Case").classes("w-16 shrink-0")
                            ui.label(factor_col_title).classes("flex-1 min-w-0")
                            ui.label("Runs").classes("w-11 text-right shrink-0")
                            ui.label(str(grp_spec["primary_col"])).classes("w-20 text-right shrink-0")
                            ui.label("Δ Base").classes(("w-28" if is_laft_group else "w-20") + " text-right shrink-0")
                            ui.label(str(grp_spec["secondary_col"])).classes("w-16 text-right shrink-0")
                            ui.label(ref_col_a).classes("w-14 text-right shrink-0")
                            ui.label(ref_col_b).classes("w-14 text-right shrink-0")

                        for c in measured:
                            cid = int(c["id"])
                            row_is_explicit = bool(c.get("is_baseline"))
                            row_is_auto = (
                                (not row_is_explicit)
                                and (base_source == "auto")
                                and (base_cid == cid)
                            )
                            c_gm = grp_vals_by_case.get(cid, {})
                            raw_v = c_gm.get("value")
                            val_f = float(raw_v) if raw_v is not None else None
                            d_tip: str | None = None
                            if is_laft_group:
                                if base_cid is None or cid == base_cid or base_laft_dict is None or c_gm.get("laft") is None:
                                    d_txt, d_cls = "—", "ll-text-muted"
                                else:
                                    cmp_res = compare_laft_to_baseline(c_gm.get("laft"), base_laft_dict)
                                    if cmp_res is None:
                                        d_txt, d_cls = "—", "ll-text-muted"
                                    elif not cmp_res.get("compatible"):
                                        d_txt, d_cls = "—", "ll-text-muted"
                                        d_tip = "N/A (mixed HW E2E & SW PC latency sources)"
                                    else:
                                        delta = float(cmp_res["delta_ms"])
                                        ratio = float(cmp_res["ratio"])
                                        d_txt = f"{delta:+.2f} ms ({ratio:.2f}×)"
                                        if abs(delta) <= g_tol:
                                            d_cls = "ll-text-muted"
                                        elif delta < 0.0:
                                            d_cls = "ll-text-positive"
                                        else:
                                            d_cls = "ll-text-danger"
                                        d_tip = f"Δ = {delta:+.2f} ms ({cmp_res['pct_change']:+.1f}%) · Baseline / Case = {ratio:.2f}×"
                            elif (
                                base_cid is None
                                or val_f is None
                                or base_val is None
                                or cid == base_cid
                                or (is_lat_group and mixed_cls)
                            ):
                                d_txt, d_cls = "—", "ll-text-muted"
                                if is_lat_group and mixed_cls and base_cid is not None and cid != base_cid:
                                    d_tip = "N/A (mixed HW/SW)"
                            else:
                                delta = val_f - base_val
                                d_txt = f"{delta:+.{g_dec}f} {g_unit}"
                                if abs(delta) <= g_tol:
                                    d_cls = "ll-text-muted"
                                elif (delta > 0) == g_pos_good:
                                    d_cls = "ll-text-positive"
                                else:
                                    d_cls = "ll-text-danger"

                            fps_i = _fps_for_case(c)
                            lat_v = c["stats"].get("geomean")
                            lat_txt = f"{fmt(lat_v, 1)}" if lat_v is not None else "—"
                            gpu_w = f"{fmt(c.get('avg_gpu_power_w'), 0)}W" if c.get("avg_gpu_power_w") else "—"
                            if active_group_domain == "framerate":
                                ref_a_txt, ref_b_txt = lat_txt, gpu_w
                            elif active_group_domain == "frametime":
                                ref_a_txt, ref_b_txt = (str(fps_i) if fps_i else "—"), gpu_w
                            elif active_group_domain in ("efficiency", "laft"):
                                ref_a_txt, ref_b_txt = (str(fps_i) if fps_i else "—"), lat_txt
                            else:
                                ref_a_txt, ref_b_txt = (str(fps_i) if fps_i else "—"), gpu_w

                            with ui.row().classes(
                                "w-full ll-flat-row items-center px-2.5 py-1.5 flex-nowrap gap-2 text-xs cursor-pointer"
                            ).on("click", lambda _e, xid=cid: select_level2(xid)):
                                with ui.row().classes("w-16 shrink-0 items-center gap-0.5 flex-nowrap"):
                                    anchor_cls = "ll-base-anchor-btn"
                                    if row_is_explicit:
                                        anchor_cls += " ll-base-anchor-btn--explicit"
                                        anchor_tip = "Explicit baseline — click to clear"
                                    elif row_is_auto:
                                        anchor_cls += " ll-base-anchor-btn--auto"
                                        anchor_tip = "Auto-detected baseline — click to pin explicitly"
                                    else:
                                        anchor_tip = "Set as group baseline"

                                    async def _toggle_row_baseline(
                                        _e: Any = None,
                                        xid: int = cid,
                                        was_exp: bool = row_is_explicit,
                                        sibs: tuple[int, ...] = group_case_ids,
                                    ) -> None:
                                        if was_exp:
                                            await clear_baseline_for_case(xid, sibs)
                                        else:
                                            await set_baseline_for_case(xid, sibs)

                                    ui.button(
                                        icon="anchor",
                                        color=None,
                                    ).props(
                                        f'flat round dense size=xs title={json.dumps(anchor_tip)}'
                                    ).classes(f"{anchor_cls} shrink-0").on("click.stop", _toggle_row_baseline)
                                    ui.label(f"#{cid}").classes("ll-num ll-text-muted")

                                with ui.row().classes("flex-1 min-w-0 items-center gap-1.5 flex-wrap"):
                                    row_pills = grp_card_pills_by_id.get(cid)
                                    rendered_pills = (
                                        render_pill_list(row_pills)
                                        if row_pills is not None
                                        else render_pipeline_tech_tags(
                                            c,
                                            invariants=grp_invariants,
                                            dark_mode=dark_mode,
                                            hoisted_dimensions=hoisted_dims,
                                            varying_hw_profile_pills=grp_varying_hw.get(cid),
                                        )
                                    )
                                    if not rendered_pills:
                                        ui.label("—").classes("ll-text-subtle")
                                    c_sw = c.get("session_warning")
                                    if (
                                        "same_session" not in sup_w_l1
                                        and c_sw
                                        and int(c_sw.get("same_case_duplicate_run_count") or 0) > 0
                                    ):
                                        with ui.row().classes(
                                            "ll-badge ll-badge-warn items-center gap-0.5 shrink-0 text-[0.65rem]"
                                        ).tooltip(c_sw.get("tooltip") or c_sw.get("summary_label") or "Same launch"):
                                            ui.icon("warning_amber", size="12px")
                                            ui.label(str(c_sw.get("summary_label") or "Same launch"))
                                    c_sc1 = c.get("sc_telemetry_summary")
                                    if isinstance(c_sc1, dict) and c_sc1.get("warnings"):
                                        sc1_vis = filter_warnings_for_view(
                                            [
                                                {**w, "code": map_confound_kind_to_warning_code(w.get("kind"), "star citizen")}
                                                for w in c_sc1["warnings"]
                                                if isinstance(w, dict)
                                            ],
                                            sup_w_l1,
                                        )["visible"]
                                        if sc1_vis:
                                            with ui.row().classes(
                                                "ll-badge ll-badge-warn items-center gap-0.5 shrink-0 text-[0.65rem]"
                                            ).tooltip("\n".join(str(w.get("detail") or "") for w in sc1_vis)):
                                                ui.icon("public", size="12px")
                                                ui.label(str(sc1_vis[0].get("badge") or "SC Confound"))
                                ui.label(str(c["run_count"])).classes("w-11 text-right shrink-0 ll-num")
                                ui.label(f"{val_f:.{g_dec}f} {g_unit}" if val_f is not None else "—").classes("w-20 text-right shrink-0 ll-num font-semibold ll-text")
                                d_lbl = ui.label(d_txt).classes(
                                    ("w-28" if is_laft_group else "w-20") + f" text-right shrink-0 ll-num {d_cls}"
                                )
                                if d_tip:
                                    d_lbl.tooltip(d_tip)
                                ui.label(str(c_gm.get("secondary_text") or "—")).classes("w-16 text-right shrink-0 ll-num ll-text-muted")
                                ui.label(ref_a_txt).classes("w-14 text-right shrink-0 ll-num")
                                ui.label(ref_b_txt).classes("w-14 text-right shrink-0 ll-num ll-text-muted")

                # Right 35%: Group Diagnostics & Shared Constants
                with ui.element("div").classes("ll-lower-col").style("flex: 1;"):
                    with ui.row().classes("w-full items-center justify-between ll-col-head"):
                        ui.label("Group Diagnostics").classes("ll-section-label")
                    with ui.column().classes("ll-col-scroll p-3 gap-3"):
                        if mixed_cls or mixed_laft_sources:
                            with ui.row().classes("w-full items-start gap-2 ll-callout ll-callout-warn text-xs"):
                                ui.icon("warning_amber", size="15px").classes("ll-text-warning shrink-0 mt-0.5")
                                ui.label(
                                    "Mixed HW E2E (OSLTT) and SW PC Latency (PresentMon/CFX) in this group. "
                                    + (
                                        "Cross-source LAFT Δ Base deltas are disabled; use Chart Studio Latency Source filter for apples-to-apples comparisons."
                                        if mixed_laft_sources
                                        else "Use Chart Studio stage filter for apples-to-apples comparisons."
                                    )
                                ).classes("ll-text")

                        if grp_om.get("advisory"):
                            with ui.row().classes("w-full items-start gap-2 ll-callout ll-callout-info text-xs"):
                                ui.icon("info", size="15px").classes("ll-text-info shrink-0 mt-0.5")
                                ui.label(grp_om["advisory"]).classes("ll-text")

                        with ui.column().classes("w-full gap-1.5"):
                            ui.label("Shared Constants").classes("ll-facet-label")
                            ui.label(
                                " · ".join(shared_meta["core_constants"])
                                if shared_meta["core_constants"]
                                else "Varying hardware/display configurations."
                            ).classes("text-xs ll-text-muted leading-snug break-words")
                            if grp_shared_pipe_pills:
                                with ui.row().classes("w-full gap-1 flex-wrap pt-0.5"):
                                    for sc_p in grp_shared_pipe_pills:
                                        sc_cls = str(sc_p.get("css_class") or "ll-tag ll-tag-neutral")
                                        sc_lbl = ui.label(str(sc_p["text"])).classes(sc_cls)
                                        if sc_p.get("css_style"):
                                            sc_lbl.style(str(sc_p["css_style"]))
                                        if sc_p.get("tooltip"):
                                            sc_lbl.tooltip(str(sc_p["tooltip"]))
                            if shared_meta["app_settings"]:
                                with ui.column().classes("w-full gap-1 pt-1"):
                                    ui.label("Application Settings").classes("ll-facet-label")
                                    with ui.row().classes("w-full gap-1 flex-wrap"):
                                        for tok in shared_meta["app_settings"]:
                                            ui.label(tok).classes("ll-tag ll-tag-neutral")

                        run_p = None if mixed_cls else (grp_om.get("run_level") or {}).get("p_value")
                        if not mixed_cls and (shot_p is not None or run_p is not None):
                            with ui.column().classes("gap-0.5 ll-num text-[0.6875rem] pt-2 ll-divider-t"):
                                if shot_p is not None:
                                    ui.label(f"Sample-Level KW p = {fmt_p(shot_p)}").classes(
                                        "ll-text-positive" if shot_p < 0.05 else "ll-text-warning"
                                    )
                                if run_p is not None:
                                    ui.label(f"Run-Median KW p = {fmt_p(run_p)}").classes(
                                        "ll-text-positive" if run_p < 0.05 else "ll-text-warning"
                                    )

                        with ui.element("div").classes("mt-auto w-full pt-2"):
                            if planned:
                                p0 = planned[0]
                                ui.button(
                                    f"Arm Next Planned Case (#{p0['id']})",
                                    icon="bolt",
                                    color=None,
                                    on_click=lambda xid=int(p0["id"]): guarded_arm_case(xid, focus_after=True),
                                ).props("dense no-caps").classes("ll-btn-positive text-xs w-full")
                            else:
                                with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-ok text-xs"):
                                    ui.icon("check_circle", size="15px").classes("ll-text-positive shrink-0")
                                    ui.label("All cases in this group have recorded runs.").classes("ll-text")

        # =====================================================================
        # LEVEL 2: TEST CASE VIEW (ECharts Boxplot + Consistency + Pooled Tele)
        # =====================================================================
        def _render_level2_case(tc: dict[str, Any]) -> None:
            cid = int(tc["id"])

            def _polarity_cls(polarity: str, *, bold: bool = True) -> str:
                w = " font-semibold" if bold else ""
                if polarity == "improved":
                    return f"ll-text-positive{w}"
                if polarity == "regressed":
                    return f"ll-text-danger{w}"
                return "ll-text-muted"

            def _project_precision_cfg() -> tuple[str, float, float]:
                proj_cur = wb_data["proj"]
                p_mode = normalize_ci_target_mode(proj_cur.get("ci_target_mode"))
                p_pct = max(0.1, float(proj_cur.get("ci_target_pct") or DEFAULT_CI_TARGET_PCT))
                p_abs = max(0.1, float(proj_cur.get("target_ci_moe_ms") or 2.0))
                return (p_mode, p_pct, p_abs)

            def _fetch_l2_data(
                metric_mode: str,
                eff_focus: str = "energy",
            ) -> tuple[dict[str, Any], str]:
                p_mode, p_pct, p_abs = _project_precision_cfg()
                if metric_mode in ("framerate", "frametime", "efficiency"):
                    want_energy = eff_focus != "power"
                    req_mid = resolve_workbench_metric_id(
                        metric_mode,
                        fps_source="display",
                        has_energy_per_frame=want_energy,
                    )
                    d_out = services.list_test_runs(
                        cid,
                        framerate_source="display",
                        active_metric_id=req_mid,
                        ci_target_mode=p_mode,
                        ci_target_pct=p_pct,
                        ci_target_abs=p_abs,
                    )
                    if metric_mode == "efficiency" and d_out.get("has_efficiency_data") and want_energy:
                        has_mj = any((r.get("gpu_work_metrics") or {}).get("mj_per_frame") is not None for r in d_out["runs"])
                        if not has_mj:
                            d_out = services.list_test_runs(
                                cid,
                                framerate_source="display",
                                active_metric_id="pm_gpu_power_w",
                                ci_target_mode=p_mode,
                                ci_target_pct=p_pct,
                                ci_target_abs=p_abs,
                            )
                    if (
                        (metric_mode in ("framerate", "frametime") and not d_out.get("has_framerate_data"))
                        or (metric_mode == "efficiency" and not d_out.get("has_efficiency_data"))
                    ):
                        d_out = services.list_test_runs(
                            cid,
                            framerate_source="display",
                            ci_target_mode=p_mode,
                            ci_target_pct=p_pct,
                            ci_target_abs=p_abs,
                        )
                        return d_out, "latency"
                    return d_out, metric_mode
                d_out = services.list_test_runs(
                    cid,
                    framerate_source="display",
                    ci_target_mode=p_mode,
                    ci_target_pct=p_pct,
                    ci_target_abs=p_abs,
                )
                return d_out, "latency"

            def _extract_runs_with_vals(runs_in: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any], list[float], set[int]]]:
                out: list[tuple[int, dict[str, Any], list[float], set[int]]] = []
                for idx, r in enumerate(runs_in):
                    if not r.get("included_in_aggregate", True):
                        continue
                    vals = [
                        float(m["latency_ms"])
                        for m in r["measurements"]
                        if not m.get("is_excluded")
                    ]
                    if vals:
                        pa = r.get("pooled_anomalies") or {}
                        pooled_outs = {int(x) for x in (pa.get("outlier_shot_ids") or [])}
                        out.append((idx, r, vals, pooled_outs))
                return out

            def _extract_runs_with_fps(runs_in: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any], list[dict[str, Any]]]]:
                out: list[tuple[int, dict[str, Any], list[dict[str, Any]]]] = []
                for idx, r in enumerate(runs_in):
                    fps_samps = list(r.get("framerate_samples") or [])
                    if fps_samps or (r.get("framerate_stats") or {}).get("avg_fps") is not None:
                        out.append((idx, r, fps_samps))
                return out

            eff_focus = "power" if wb.get("case_eff_metric") == "power" else "energy"
            req_display_metric = str(wb.get("case_display_metric") or "latency")
            data, display_metric = _fetch_l2_data(req_display_metric, eff_focus)
            has_fps_data = bool(data.get("has_framerate_data"))
            has_eff_data = bool(data.get("has_efficiency_data"))
            active_metric_id = str(data.get("active_metric_id") or "osltt_stock_ms")
            active_spec = get_metric_spec(active_metric_id)
            l2_ctx: dict[str, Any] = {
                "tc": tc,
                "data": data,
                "display_metric": display_metric,
                "eff_focus": eff_focus,
                "active_metric_id": active_metric_id,
                "active_spec": active_spec,
            }
            is_armed = capture_mgr.armed_case_id == cid
            tree_l2 = get_visible_tree()
            back_group_key = wb["sel"].get("group_key") or (tree_l2["roots"][0]["node_id"] if tree_l2["roots"] else "")

            # Single shared set of hidden uploaders for all run rows (avoids 3*N hidden upload elements!)
            attach_target: dict[str, int | None] = {"run_id": None}
            shared_pick_osltt, shared_pick_pm, shared_pick_cfx = _create_run_attach_pickers(
                cid,
                lambda: attach_target.get("run_id"),
                None,
                lambda: _notify_case_mutated({cid}, structural=False),
            )

            has_any_osltt = any(r.get("has_osltt") for r in data["runs"])
            chart_mode = wb.get("case_chart_mode", "timeline")
            if chart_mode == "waveforms" and (not has_any_osltt or display_metric != "latency"):
                chart_mode = "timeline"
                if not has_any_osltt:
                    wb["case_chart_mode"] = "timeline"

            def set_case_display_metric(metric_val: str) -> None:
                if metric_val in ("framerate", "frametime") and not has_fps_data:
                    return
                if metric_val == "efficiency" and not has_eff_data:
                    return
                if wb.get("case_display_metric") != metric_val:
                    wb["case_display_metric"] = metric_val
                    if metric_val != "latency" and wb.get("case_chart_mode") == "waveforms":
                        wb["case_chart_mode"] = "timeline"
                    _refresh_detail_safe()

            overlay_prefs = _ensure_overlay_prefs(ui_state)
            l2_sync_status_ref: dict[str, Any] = {"label": None}
            l2_y_scale_hook: dict[str, Callable[[], None] | None] = {"apply": None}
            live_badge_row: Any = None
            live_badge_lbl: Any = None
            live_toggle_cb_ref: dict[str, Callable[[bool], None] | None] = {"fn": None}
            live_init_state = capture_mgr.get_live_osltt_state(cid)
            show_live_osltt_controls = display_metric == "latency" and (
                chart_mode == "timeline" or bool(live_init_state.get("active"))
            )
            show_l2_chart_footer = (
                display_metric in ("framerate", "frametime")
                and chart_mode == "timeline"
                and has_fps_data
            )

            status_sync = {"flag": False}

            async def on_status_change(e: Any) -> None:
                if status_sync["flag"] or e.value == l2_ctx["tc"]["status"]:
                    return
                m_key = f"status:{cid}"
                if m_key in pending_mutations:
                    return
                pending_mutations.add(m_key)
                client = current_client()
                new_status = str(e.value or "").upper()
                try:
                    await run.io_bound(services.update_test_case_status, cid, e.value)
                except Exception as exc:
                    safe_notify(f"Failed to update status: {exc}", client=client, type="negative")
                    return
                finally:
                    pending_mutations.discard(m_key)
                l2_ctx["tc"]["status"] = e.value
                if new_status in COMPLETED_STATUSES:
                    wb["collapsed_cases"].add(cid)
                elif new_status == "IN-PROGRESS":
                    wb["collapsed_cases"].discard(cid)
                _notify_case_mutated({cid}, structural=False)

            # Band 1: Full-Width Case Identity Header (zero right-side competition)
            l2_identity = build_case_identity_display(
                tc,
                wb_data["cases"],
                include_preset_in_title=True,
                setting_defs=wb_data["ref_data"].get("application_setting_defs"),
                ref_data=wb_data["ref_data"],
                dark_mode=dark_mode,
            )
            with ui.element("div").classes("ll-case-identity-band"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                    with ui.row().classes("items-center gap-2 min-w-0 flex-1 flex-wrap"):
                        ui.button(
                            icon="arrow_back",
                            color=None,
                            on_click=lambda gk=back_group_key: select_level1(gk),
                        ).props("flat dense round size=sm").classes("ll-btn-ghost shrink-0").tooltip(
                            "Back to Group"
                        )
                        ui.label(l2_identity["full_title"]).classes(
                            "text-[0.9rem] font-semibold ll-text min-w-0"
                        )
                        _render_baseline_badge(bool(tc.get("is_baseline")), False)

                        @ui.refreshable
                        def l2_header_pattern() -> None:
                            _render_pattern_badge(
                                l2_ctx["data"].get("case_pattern"),
                                suppressed_warnings=wb_data.get("suppressed_warnings"),
                            )

                        l2_header_pattern()

                    with ui.row().classes("items-center gap-1 shrink-0"):
                        with ui.button(
                            icon="more_horiz",
                            color=None,
                        ).props("flat dense round size=sm").classes("ll-btn-ghost").tooltip(
                            "Case status & actions"
                        ):
                            with ui.menu().classes("p-1 min-w-[14.5rem]") as case_overflow_menu:
                                with ui.element("div").classes("px-2.5 pt-1.5 pb-2"):
                                    ui.label("CASE STATUS").classes(
                                        "text-[0.625rem] font-semibold uppercase tracking-wider ll-text-subtle mb-1"
                                    )
                                    status_sel = ui.select(
                                        CASE_STATUS_LABELS,
                                        value=tc["status"],
                                        on_change=on_status_change,
                                    ).props("dense outlined options-dense").classes("w-full text-xs")
                                ui.separator()
                                with ui.menu_item(
                                    on_click=lambda: (
                                        case_overflow_menu.close(),
                                        _open_import_csv_dialog(
                                            l2_ctx["tc"],
                                            on_imported=lambda _new_rid: (
                                                wb["sel"].update({"level": 2, "case_id": cid, "run_id": None}),
                                                _notify_case_mutated({cid}, structural=False),
                                            ),
                                        ),
                                    )
                                ):
                                    with ui.row().classes("items-center gap-2 text-xs"):
                                        ui.icon("upload_file", size="14px").classes("ll-text-muted")
                                        ui.label("Import CSV")
                                if on_add_to_compare is not None:
                                    with ui.menu_item(
                                        on_click=lambda: (
                                            case_overflow_menu.close(),
                                            on_add_to_compare(
                                                kind="case",
                                                item_id=cid,
                                                label=_compare_case_label(l2_ctx["tc"]),
                                                case_meta=l2_ctx["tc"],
                                                sublabel=f"{len(l2_ctx['data']['runs'])} runs",
                                                project_name=str(wb_data["proj"].get("name") or ""),
                                                jump=False,
                                            ),
                                        )
                                    ):
                                        with ui.row().classes("items-center gap-2 text-xs"):
                                            ui.icon("compare_arrows", size="14px").classes("ll-text-accent")
                                            ui.label("Add Case to Compare")
                                with ui.menu_item(
                                    on_click=lambda: (
                                        case_overflow_menu.close(),
                                        open_case_dialog(
                                            pid_int,
                                            wb_data["ref_data"],
                                            on_saved=on_case_saved,
                                            editing_case=l2_ctx["tc"],
                                            primary_domain=wb_data["proj"].get("primary_domain"),
                                        ),
                                    )
                                ):
                                    with ui.row().classes("items-center gap-2 text-xs"):
                                        ui.icon("edit", size="14px").classes("ll-text-muted")
                                        ui.label("Edit Test Case")

                # Full-width Self-Contained Factor Pill Row (Varying First, Constants Retained)
                with ui.element("div").classes("w-full mt-1.5"):
                    render_pill_list(
                        l2_identity["pills"],
                        emphasize_varying=True,
                    )

            if is_armed:
                tv_l2 = capture_mgr.armed_tuning_verification()
                if isinstance(tv_l2, dict) and tv_l2.get("case_id") == cid:
                    tv_st = str(tv_l2.get("status") or "")
                    tv_sum = str(tv_l2.get("summary") or "")
                    l2_chips = " · ".join(str(c) for c in (tv_l2.get("domain_chips") or []) if str(c).strip())
                    if tv_st == "mismatch" and "hw_mismatch" not in (wb_data.get("suppressed_warnings") or set()):
                        with ui.row().classes(
                            "w-full items-center justify-between gap-2 px-3 py-1.5 ll-callout ll-callout-warn ll-border-b shrink-0 flex-wrap"
                        ):
                            with ui.row().classes("items-center gap-1.5 min-w-0 flex-1 flex-wrap"):
                                ui.icon("warning_amber", size="15px").classes("ll-text-warning shrink-0")
                                ui.label(l2_chips or "PROFILE MISMATCH").classes(
                                    "text-xs font-semibold ll-text-warning tracking-wide shrink-0 ll-num"
                                )
                                ui.label(f"· {tv_sum}").classes("text-xs ll-num ll-text")
                            ui.button(
                                "Re-check",
                                icon="refresh",
                                color=None,
                                on_click=lambda: (
                                    capture_mgr.verify_armed_tuning(cid),
                                    _refresh_detail_safe(),
                                ),
                            ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2 shrink-0")
                    elif tv_st == "match":
                        with ui.row().classes(
                            "w-full items-center gap-1.5 px-3 py-1 ll-border-b shrink-0 text-[0.6875rem]"
                        ).style("background-color: var(--ll-surface);").tooltip(tv_sum):
                            ui.icon("verified", size="13px").classes("ll-text-positive shrink-0")
                            ui.label(l2_chips or "Profiles verified").classes("font-medium ll-text-positive ll-num")
                            if tv_l2.get("profile_name"):
                                ui.label(f"· {tv_l2['profile_name']}").classes("ll-num ll-text-muted truncate")
                    elif tv_st in ("partial", "unverifiable"):
                        lbl_p = l2_chips or ("Partial check (HWiNFO offline)" if tv_st == "partial" else "Profiles unverifiable")
                        with ui.row().classes(
                            "w-full items-center gap-1.5 px-3 py-1 ll-border-b shrink-0 text-[0.6875rem]"
                        ).style("background-color: var(--ll-surface);").tooltip(tv_sum):
                            ui.icon("info_outline", size="13px").classes("ll-text-subtle shrink-0")
                            ui.label(lbl_p).classes("ll-text-subtle ll-num")
                            if tv_l2.get("profile_name"):
                                ui.label(f"· {tv_l2['profile_name']}").classes("ll-num ll-text-subtle truncate")

            # Band 2: Dedicated Chart Toolbar (Primary Metrics | Plot Modes | Live Plot)
            with ui.element("div").classes("ll-case-toolbar-band"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        metric_toggle_opts: list[tuple[str, str, str]] = [("latency", "Latency", "timer")]
                        if has_fps_data:
                            metric_toggle_opts.append(("framerate", "Framerate", "speed"))
                            metric_toggle_opts.append(("frametime", "Frametime", "av_timer"))
                        if has_eff_data:
                            metric_toggle_opts.append(("efficiency", "Efficiency", "bolt"))

                        segmented_toggle(
                            metric_toggle_opts,
                            display_metric,
                            set_case_display_metric,
                        )

                        ui.element("span").classes("ll-toolbar-sep")

                        if display_metric == "efficiency":
                            def set_case_eff_focus(focus_val: str) -> None:
                                if wb.get("case_eff_metric") != focus_val:
                                    wb["case_eff_metric"] = focus_val
                                    _refresh_detail_safe()

                            segmented_toggle(
                                [
                                    ("energy", "Energy (mJ/f)", "bolt"),
                                    ("power", "Power (W)", "power"),
                                ],
                                eff_focus,
                                set_case_eff_focus,
                            )
                        else:
                            def set_case_chart_mode(mode: str) -> None:
                                if wb.get("case_chart_mode") != mode:
                                    wb["case_chart_mode"] = mode
                                    _refresh_detail_safe()

                            l2_chart_opts: list[tuple[str, str, str]] = []
                            if has_any_osltt and display_metric == "latency":
                                l2_chart_opts.append(("waveforms", "Waveforms", "waves"))
                            tl_lbl = (
                                "FPS Over Time"
                                if display_metric == "framerate"
                                else ("FT Over Time" if display_metric == "frametime" else "Shots Over Time")
                            )
                            l2_chart_opts.extend(
                                [
                                    ("boxplot", "Boxplot", "candlestick_chart"),
                                    ("timeline", tl_lbl, "show_chart"),
                                ]
                            )
                            segmented_toggle(l2_chart_opts, chart_mode, set_case_chart_mode)

                    if show_live_osltt_controls:
                        with ui.row().classes("items-center gap-2 shrink-0"):
                            def _on_live_plot_toggle(e: Any) -> None:
                                enabled_now = bool(e.value)
                                wb["live_osltt_plot"] = enabled_now
                                cb = live_toggle_cb_ref.get("fn")
                                if callable(cb):
                                    cb(enabled_now)

                            ui.switch(
                                "Live Plot",
                                value=bool(wb.get("live_osltt_plot", True)),
                                on_change=_on_live_plot_toggle,
                            ).props("dense size=xs").classes("text-xs ll-text-muted").tooltip(
                                "Stream incoming OSLTT shots directly onto Shots Over Time in real time"
                            )
                            live_badge_row = ui.row().classes(
                                "ll-badge ll-badge-info ll-num items-center gap-1 px-2 py-0.5 shrink-0"
                            )
                            with live_badge_row:
                                ui.element("span").classes("ll-dot").style("background-color: var(--ll-info);")
                                live_badge_lbl = ui.label("").classes(
                                    "text-[0.6875rem] font-semibold whitespace-nowrap"
                                )
                            live_badge_row.set_visibility(False)

            # Upper Workspace Split: Collapsible Left SUMMARY KPIs Rail + ECharts Canvas + Slim Chart Footer
            def _format_live_badge_text(shots: list[dict[str, Any]], target_shots: int | None) -> str:
                summ = summarize_live_osltt_shots(shots, target_shots=target_shots)
                v_cnt = int(summ["valid_count"])
                i_cnt = int(summ["invalid_count"])
                tgt_n = int(summ["target_shots"] or 30)
                med = summ["median_ms"]
                if v_cnt == 0 and i_cnt == 0:
                    return f"LIVE · Armed (0/{tgt_n})"
                bits = [f"LIVE · {v_cnt}/{tgt_n}"]
                if med is not None:
                    bits.append(f"Med {float(med):.1f} ms")
                if i_cnt > 0:
                    bits.append(f"{i_cnt} invalid")
                return " · ".join(bits)

            l2_chart_state: dict[str, Any] = {
                "chart": None,
                "wf_handle": None,
                "mode": chart_mode,
                "metric": display_metric,
                "eff_focus": eff_focus,
                "renderer": None,
                "run_ids_by_idx": [],
                "strip_active": False,
                "live_x_offset": 0,
                "live_y_bounds": None,
                "is_live_zero_run": False,
            }

            def _trigger_l2_chart_resize() -> None:
                ch_el = l2_chart_state.get("chart")
                if ch_el is not None and not getattr(ch_el, "is_deleted", False):
                    ch_el.run_chart_method("resize")
                ui.run_javascript(
                    "setTimeout(() => {"
                    "  window.dispatchEvent(new Event('resize'));"
                    "  if (window.echarts) {"
                    "    document.querySelectorAll('[_echarts_instance_]').forEach(el => {"
                    "      const inst = window.echarts.getInstanceByDom(el);"
                    "      if (inst) inst.resize();"
                    "    });"
                    "  }"
                    "}, 50)"
                )

            l2_kpi_refs: dict[str, dict[str, Any]] = {}

            @ui.refreshable
            def l2_kpi_rail() -> None:
                l2_kpi_refs.clear()
                is_collapsed = bool(wb.get("kpi_rail_collapsed", False))

                def _toggle_kpi_rail() -> None:
                    wb["kpi_rail_collapsed"] = not bool(wb.get("kpi_rail_collapsed", False))
                    safe_l2_kpi_rail()
                    _trigger_l2_chart_resize()

                if is_collapsed:
                    with ui.element("div").classes("ll-kpi-rail-collapsed").on("click", _toggle_kpi_rail).tooltip(
                        "Expand KPI summary"
                    ):
                        ui.icon("keyboard_double_arrow_right", size="16px").classes("ll-text-muted")
                        ui.label("KPIs").classes("ll-kpi-rail-vert-label")
                    return

                cur_laft_preset_l2 = _active_laft_preset()
                cards = build_case_kpi_cards(l2_ctx["data"], laft_preset=cur_laft_preset_l2)
                cur_metric = str(l2_ctx.get("display_metric") or "latency")
                with ui.element("div").classes("ll-kpi-rail"):
                    with ui.row().classes("w-full items-center justify-between gap-1 flex-nowrap pb-0.5"):
                        ui.label("SUMMARY KPIs").classes(
                            "text-[0.65rem] font-semibold uppercase tracking-wider ll-text-subtle"
                        )
                        ui.button(
                            icon="keyboard_double_arrow_left",
                            color=None,
                            on_click=_toggle_kpi_rail,
                        ).props("flat dense round size=xs").classes("ll-btn-ghost").tooltip("Collapse KPI summary")

                    for card in cards:
                        ckey = str(card["key"])
                        is_laft_card = ckey == "laft"
                        is_active = (not is_laft_card) and (ckey == cur_metric)
                        is_avail = bool(card.get("available"))
                        can_switch = is_avail and (not is_laft_card) and (
                            ckey == "latency"
                            or (ckey in ("framerate", "frametime") and has_fps_data)
                            or (ckey == "efficiency" and has_eff_data)
                        )
                        card_cls = "ll-kpi-card"
                        if is_active:
                            card_cls += " ll-kpi-card-active"
                        if can_switch:
                            card_cls += " ll-kpi-card-clickable"
                        elif not is_avail:
                            card_cls += " ll-kpi-card-empty"

                        card_el = ui.element("div").classes(card_cls)
                        if can_switch and not is_active:
                            card_el.on("click", lambda _e=None, mk=ckey: set_case_display_metric(mk))
                        with card_el:
                            tip_model = card.get("tooltip_model") or {
                                "rows": [],
                                "footer": str(card.get("tooltip") or ""),
                            }
                            tip_el, tip_update = _attach_kpi_tooltip(
                                tip_model.get("rows") or (),
                                footer=tip_model.get("footer"),
                            )
                            title_cls = (
                                "text-[0.6875rem] font-semibold ll-text-accent"
                                if is_active
                                else "text-[0.6875rem] font-medium ll-text-muted"
                            )
                            src_tag_txt = str(card.get("source_tag") or "").strip()
                            src_prefix_lbl: Any = None
                            src_tag_lbl: Any = None
                            if is_laft_card:
                                with ui.row().classes("w-full items-center justify-between gap-1 flex-nowrap"):
                                    with ui.row().classes("items-center gap-1 flex-nowrap min-w-0"):
                                        ui.label(str(card["title"])).classes(title_cls)
                                        with ui.button(
                                            f"{card.get('preset_short') or '2:1'} ▾",
                                            color=None,
                                        ).props("flat dense no-caps").classes("ll-laft-preset-btn shrink-0").on(
                                            "click.stop", lambda: None
                                        ):
                                            with ui.menu().classes("p-1 min-w-[16rem]") as preset_menu:
                                                preset_menu.on(
                                                    "before-show",
                                                    lambda _e=None, t=tip_el: (
                                                        t.run_method("hide"),
                                                        t.props("disable"),
                                                    ),
                                                )
                                                preset_menu.on(
                                                    "hide",
                                                    lambda _e=None, t=tip_el: t.props(remove="disable"),
                                                )
                                                for pk in LAFT_PRESET_ORDER:
                                                    pm = LAFT_PRESETS[pk]
                                                    is_cur_p = pk == cur_laft_preset_l2
                                                    p_short = str(pm["short"])
                                                    p_name = str(pm["label"]).removeprefix(p_short).strip()
                                                    p_title = f"{p_short} · {p_name}" if p_name else p_short
                                                    p_caption = f"{pm['desc']} (w = {float(pm['w']):.2f})"
                                                    with ui.menu_item(
                                                        on_click=lambda xp=pk: (
                                                            _set_laft_preset(xp),
                                                            safe_l2_kpi_rail(),
                                                        )
                                                    ):
                                                        with ui.column().classes("gap-0 py-0.5"):
                                                            ui.label(p_title).classes(
                                                                "text-xs leading-tight "
                                                                + (
                                                                    "font-semibold ll-text-accent"
                                                                    if is_cur_p
                                                                    else "font-medium ll-text"
                                                                )
                                                            )
                                                            ui.label(p_caption).classes(
                                                                "text-[0.6875rem] leading-tight ll-text-subtle"
                                                            )
                                    if is_avail and src_tag_txt:
                                        src_cls = (
                                            "ll-badge ll-badge-warn text-[0.58rem] px-1 py-0 shrink-0"
                                            if card.get("latency_source") == "sw_pc"
                                            else "ll-badge ll-badge-ok text-[0.58rem] px-1 py-0 shrink-0"
                                        )
                                        src_tag_lbl = ui.label(src_tag_txt).classes(src_cls)
                            else:
                                ui.label(str(card["title"])).classes(title_cls)

                            val_cls = (
                                "ll-num text-[0.95rem] font-semibold leading-tight "
                                + ("ll-text" if is_avail else "ll-text-subtle")
                            )
                            val_lbl = ui.label(str(card["primary_value"])).classes(val_cls)
                            sec_lines = list(card.get("secondary_lines") or ())
                            sec_lbls: list[Any] = []
                            n_sec_slots = 3 if ckey in ("latency", "framerate", "frametime") else 2
                            for idx_s in range(n_sec_slots):
                                if idx_s == 0 and src_tag_txt and not is_laft_card:
                                    with ui.row().classes("items-baseline gap-1 flex-nowrap min-w-0"):
                                        src_prefix_lbl = ui.label(str(card.get("source_prefix") or "Geomean")).classes(
                                            "ll-num text-[0.65rem] leading-snug ll-text-subtle"
                                        )
                                        src_tag_lbl = ui.label(src_tag_txt).classes(
                                            "ll-num text-[0.65rem] leading-snug font-bold ll-text"
                                        )
                                    sec_lbls.append(None)
                                else:
                                    txt_s = str(sec_lines[idx_s]) if idx_s < len(sec_lines) else ""
                                    sl = ui.label(txt_s).classes(
                                        "ll-num text-[0.65rem] leading-snug ll-text-subtle truncate"
                                    )
                                    sl.set_visibility(bool(txt_s))
                                    sec_lbls.append(sl)
                        l2_kpi_refs[ckey] = {
                            "available": is_avail,
                            "has_source_tag": bool(src_tag_txt),
                            "latency_source": card.get("latency_source"),
                            "preset": card.get("preset"),
                            "src_prefix": src_prefix_lbl,
                            "src_tag": src_tag_lbl,
                            "val": val_lbl,
                            "sec": sec_lbls,
                            "tip": tip_el,
                            "tip_update": tip_update,
                        }

            safe_l2_kpi_rail = guard_refreshable(l2_kpi_rail)

            def _sync_l2_kpi_rail_in_place(fresh_data_in: dict[str, Any]) -> None:
                if bool(wb.get("kpi_rail_collapsed", False)):
                    return
                fresh_cards = build_case_kpi_cards(fresh_data_in, laft_preset=_active_laft_preset())
                if len(l2_kpi_refs) != len(fresh_cards):
                    safe_l2_kpi_rail()
                    return
                for card in fresh_cards:
                    ref = l2_kpi_refs.get(str(card["key"]))
                    if (
                        ref is None
                        or bool(ref["available"]) != bool(card.get("available"))
                        or bool(ref.get("has_source_tag")) != bool(str(card.get("source_tag") or "").strip())
                        or ref.get("latency_source") != card.get("latency_source")
                        or ref.get("preset") != card.get("preset")
                        or getattr(ref["val"], "is_deleted", False)
                    ):
                        safe_l2_kpi_rail()
                        return
                for card in fresh_cards:
                    ref = l2_kpi_refs[str(card["key"])]
                    ref["val"].set_text(str(card["primary_value"]))
                    sec_lines = list(card.get("secondary_lines") or ())
                    if ref.get("src_prefix") is not None and ref.get("src_tag") is not None:
                        ref["src_prefix"].set_text(str(card.get("source_prefix") or "Geomean"))
                        ref["src_tag"].set_text(str(card.get("source_tag") or ""))
                    for idx_s, sl in enumerate(ref["sec"]):
                        if sl is None:
                            continue
                        txt_s = str(sec_lines[idx_s]) if idx_s < len(sec_lines) else ""
                        sl.set_text(txt_s)
                        sl.set_visibility(bool(txt_s))
                    tip_update = ref.get("tip_update")
                    if callable(tip_update):
                        tm = card.get("tooltip_model") or {
                            "rows": [],
                            "footer": str(card.get("tooltip") or ""),
                        }
                        tip_update(tm.get("rows") or (), tm.get("footer"))

            l2_upper_box = ui.element("div").classes("ll-upper-chart ll-case-chart-workspace")
            with l2_upper_box:
                l2_kpi_rail()
                with ui.element("div").classes("flex-1 min-w-0 h-full flex flex-col overflow-hidden") as l2_chart_col:
                    l2_chart_canvas_box = ui.element("div").classes(
                        "flex-1 min-w-0 w-full relative overflow-hidden"
                    )

            with l2_chart_canvas_box:
                runs_with_vals = _extract_runs_with_vals(data["runs"])
                runs_with_fps = _extract_runs_with_fps(data["runs"])
                pooled_fences = data.get("pooled_fences")
                if l2_chart_state["metric"] == "efficiency":
                    eff_opt = build_efficiency_runs_chart(
                        data["runs"],
                        pal,
                        focus_metric=active_metric_id,
                        sufficiency=(data.get("run_consistency") or {}).get("sufficiency"),
                    )
                    if eff_opt is None:
                        with ui.column().classes("w-full h-full items-center justify-center gap-1.5 p-6 text-center"):
                            ui.icon("bolt", size="28px").classes("ll-text-subtle opacity-60")
                            ui.label("No GPU power telemetry recorded for this case").classes("text-xs font-medium ll-text-muted")
                            ui.label(
                                "Attach PresentMon or CapFrameX captures with GPU power telemetry to analyze Energy per Frame and Power."
                            ).classes("text-[0.6875rem] ll-text-subtle max-w-md")
                    else:
                        def on_eff_click(e: Any) -> None:
                            if isinstance(e.data, dict) and e.data.get("runId"):
                                select_level3(cid, int(e.data["runId"]))

                        l2_chart_state["renderer"] = "svg"
                        l2_chart_state["chart"] = ui.echart(
                            eff_opt,
                            on_point_click=on_eff_click,
                            renderer="svg",
                        ).classes("ll-echart-box")
                elif l2_chart_state["metric"] in ("framerate", "frametime"):
                    fps_has_timeline = any(bool(samps) for _, _, samps in runs_with_fps)
                    is_ft_mode = l2_chart_state["metric"] == "frametime"
                    if not runs_with_fps:
                        with ui.column().classes("w-full h-full items-center justify-center gap-2"):
                            ui.label(
                                f"No {'frametime' if is_ft_mode else 'framerate'} telemetry recorded for Case #{cid} yet."
                            ).classes("text-xs ll-text-muted")
                    elif l2_chart_state["mode"] == "timeline" and fps_has_timeline:
                        ov_prefs = _ensure_overlay_prefs(ui_state)
                        l2_sel_ids = list(ov_prefs.get("selected_ids") or ())
                        l2_ov_specs: list[dict[str, Any]] = []
                        if l2_sel_ids:
                            l2_layout, _ = compute_l2_runs_layout(runs_with_fps, max_total_points=1800)
                            l2_all_caps = [
                                int(c_id) for seg in l2_layout for c_id in (seg.get("capture_ids") or ())
                            ]
                            ov_chs, ov_traces, ov_sync_report = load_overlay_traces(
                                l2_all_caps,
                                l2_sel_ids,
                                overlay_smooth_window_ms=float(ov_prefs.get("overlay_smooth_ms", 500)),
                                sync_mode=str(ov_prefs.get("sync_mode") or "auto"),
                                manual_offset_s=float(ov_prefs.get("manual_offset_s") or 0.0),
                            )
                            sync_txt = ov_sync_report.format_status(multi_run=(len(runs_with_fps) > 1))
                            l2_sync_status_ref["initial_text"] = sync_txt
                            if l2_sync_status_ref.get("label") is not None:
                                l2_sync_status_ref["label"].set_text(sync_txt)
                            if ov_chs:
                                l2_ov_specs = build_l2_overlay_series(
                                    l2_layout,
                                    ov_chs,
                                    ov_traces,
                                    mode="frametime" if is_ft_mode else "framerate",
                                    sync_report=ov_sync_report,
                                )

                        l2_primary_specs, l2_strip_specs = partition_overlay_specs(l2_ov_specs)
                        if l2_strip_specs:
                            l2_chart_state["strip_active"] = True
                            l2_upper_box.style("flex: 0 0 56%; min-height: 310px;")

                        l2_y_kind = "frametime" if is_ft_mode else "framerate"
                        l2_single_src_lbl = (
                            "Present"
                            if (
                                data.get("aggregate_display_framerate_stats") is None
                                and data.get("aggregate_present_framerate_stats") is not None
                            )
                            else "Display"
                        )
                        l2_chart_state["y_scale_ctx"] = {
                            "runs_with_fps": runs_with_fps,
                            "agg_stats": data.get("aggregate_framerate_stats") or {},
                            "present_agg_stats": data.get("aggregate_present_framerate_stats"),
                            "source_label": l2_single_src_lbl,
                            "is_ft_mode": is_ft_mode,
                            "primary_specs": l2_primary_specs,
                            "strip_specs": l2_strip_specs,
                        }

                        def _build_l2_tl_opt(ctx: dict[str, Any]) -> dict[str, Any]:
                            cur_ov = _ensure_overlay_prefs(ui_state)
                            ft_flag = bool(ctx["is_ft_mode"])
                            ys = _get_y_scale_pref(cur_ov, kind="frametime" if ft_flag else "framerate")
                            return (
                                build_case_frametime_timeline_option(
                                    ctx["runs_with_fps"],
                                    ctx["agg_stats"],
                                    pal,
                                    source_label=ctx["source_label"],
                                    present_agg_fps=ctx.get("present_agg_stats"),
                                    overlay_traces=ctx["primary_specs"],
                                    strip_traces=ctx["strip_specs"],
                                    y_scale=ys,
                                )
                                if ft_flag
                                else build_case_framerate_timeline_option(
                                    ctx["runs_with_fps"],
                                    ctx["agg_stats"],
                                    pal,
                                    source_label=ctx["source_label"],
                                    present_agg_fps=ctx.get("present_agg_stats"),
                                    fps_window_ms=float(cur_ov.get("fps_window_ms", 1000)),
                                    show_raw_trace=bool(cur_ov.get("show_raw_fps", False)),
                                    overlay_traces=ctx["primary_specs"],
                                    strip_traces=ctx["strip_specs"],
                                    y_scale=ys,
                                )
                            )

                        tl_opt = _build_l2_tl_opt(l2_chart_state["y_scale_ctx"])

                        def on_fps_timeline_click(e: Any) -> None:
                            if isinstance(e.data, dict) and e.data.get("runId"):
                                select_level3(cid, int(e.data["runId"]))

                        fps_pts = sum(
                            len(s) + (len(r["present_frametime_array"]) if r.get("present_frametime_array") is not None else 0)
                            for _, r, s in runs_with_fps
                        )
                        l2_chart_state["renderer"] = "canvas" if is_ft_mode else echart_renderer_for_points(fps_pts)
                        l2_chart_state["chart"] = ui.echart(
                            tl_opt,
                            on_point_click=on_fps_timeline_click,
                            renderer=l2_chart_state["renderer"],
                        ).classes("ll-echart-box")

                        def _apply_l2_y_scale_in_place() -> None:
                            ch_el = l2_chart_state.get("chart")
                            ctx = l2_chart_state.get("y_scale_ctx")
                            if ch_el is None or not isinstance(ctx, dict):
                                _refresh_detail_safe()
                                return
                            new_tl_opt = _build_l2_tl_opt(ctx)
                            ch_el.options.clear()
                            ch_el.options.update(new_tl_opt)
                            ch_el.update()

                        l2_y_scale_hook["apply"] = _apply_l2_y_scale_in_place
                    else:
                        l2_box_src_lbl = (
                            "Present"
                            if (
                                data.get("aggregate_display_framerate_stats") is None
                                and data.get("aggregate_present_framerate_stats") is not None
                            )
                            else "Display"
                        )
                        box_opt, run_ids_by_idx = (
                            build_case_frametime_boxplot_option(
                                runs_with_fps, pal, source_label=l2_box_src_lbl
                            )
                            if is_ft_mode
                            else build_case_framerate_boxplot_option(
                                runs_with_fps, pal, source_label=l2_box_src_lbl
                            )
                        )
                        l2_chart_state["run_ids_by_idx"] = list(run_ids_by_idx)

                        def on_fps_box_click(e: Any) -> None:
                            rids_now = l2_chart_state["run_ids_by_idx"]
                            if isinstance(e.data, dict) and e.data.get("runId"):
                                select_level3(cid, int(e.data["runId"]))
                            elif isinstance(e.data_index, int) and 0 <= e.data_index < len(rids_now):
                                select_level3(cid, rids_now[e.data_index])

                        l2_chart_state["renderer"] = "svg"
                        l2_chart_state["chart"] = ui.echart(
                            box_opt, on_point_click=on_fps_box_click, renderer="svg"
                        ).classes("ll-echart-box")
                elif l2_chart_state["mode"] == "waveforms":
                    l2_chart_state["wf_handle"] = render_case_waveform_pane(
                        cid,
                        dark_mode=dark_mode,
                        ui_density=str(pal.get("density") or "comfortable"),
                        on_mutated=lambda: _notify_case_mutated({cid}, structural=False),
                    )
                elif not runs_with_vals and not (
                    live_init_state.get("active") or (is_armed and l2_chart_state["mode"] == "timeline")
                ):
                    with ui.column().classes("w-full h-full items-center justify-center gap-2"):
                        ui.label(f"No runs recorded for Case #{cid} yet.").classes("text-xs ll-text-muted")
                elif l2_chart_state["mode"] == "timeline" or not runs_with_vals:
                    is_zero_run_live = not bool(runs_with_vals)
                    l2_chart_state["is_live_zero_run"] = is_zero_run_live
                    tl_opt = build_case_timeline_option(
                        runs_with_vals,
                        data["aggregate_stats"] if runs_with_vals else {},
                        pal,
                        pooled_fences=pooled_fences if runs_with_vals else None,
                        default_is_hw=True,
                        initial_x_max=live_init_state.get("target_shots") or 30,
                    )
                    if runs_with_vals:
                        x_ax_max = tl_opt.get("xAxis", {}).get("max")
                        l2_chart_state["live_x_offset"] = (
                            max(0, int(round(float(x_ax_max) + 0.5))) if x_ax_max is not None else 0
                        )
                        y_ax = tl_opt.get("yAxis") or {}
                        if y_ax.get("min") is not None and y_ax.get("max") is not None:
                            l2_chart_state["live_y_bounds"] = (float(y_ax["min"]), float(y_ax["max"]))
                    else:
                        l2_chart_state["live_x_offset"] = 0
                        l2_chart_state["live_y_bounds"] = None

                    # Mid-run hydration: pre-populate live shots directly into initial option before mounting
                    if live_init_state.get("active") and bool(wb.get("live_osltt_plot", True)):
                        init_shots = live_init_state.get("shots") or []
                        init_tgt = live_init_state.get("target_shots")
                        if init_shots:
                            init_patch = build_live_osltt_series_patch(
                                init_shots,
                                init_tgt,
                                pal=pal,
                                x_offset=l2_chart_state["live_x_offset"],
                                existing_y_bounds=l2_chart_state["live_y_bounds"],
                            )
                            patch_by_id = {s["id"]: s for s in init_patch.get("series") or [] if "id" in s}
                            tl_opt["series"] = [
                                patch_by_id.get(s.get("id"), s) for s in (tl_opt.get("series") or [])
                            ]
                            if "xAxis" in init_patch and isinstance(tl_opt.get("xAxis"), dict):
                                tl_opt["xAxis"].update(init_patch["xAxis"])
                            if "yAxis" in init_patch and isinstance(tl_opt.get("yAxis"), dict):
                                tl_opt["yAxis"].update(init_patch["yAxis"])
                        if live_badge_lbl is not None:
                            live_badge_lbl.set_text(_format_live_badge_text(init_shots, init_tgt))
                        if live_badge_row is not None:
                            live_badge_row.set_visibility(True)

                    def on_timeline_click(e: Any) -> None:
                        if isinstance(e.data, dict) and e.data.get("runId"):
                            select_level3(cid, int(e.data["runId"]))

                    tl_pts = sum(len(v) for _, _, v, _ in runs_with_vals)
                    l2_chart_state["renderer"] = echart_renderer_for_points(tl_pts)
                    l2_chart_state["chart"] = ui.echart(
                        tl_opt,
                        on_point_click=on_timeline_click,
                        renderer=l2_chart_state["renderer"],
                    ).classes("ll-echart-box")
                else:
                    box_opt, run_ids_by_idx = build_case_boxplot_option(
                        runs_with_vals, pal, pooled_fences=pooled_fences
                    )
                    l2_chart_state["run_ids_by_idx"] = list(run_ids_by_idx)

                    def on_box_click(e: Any) -> None:
                        rids_now = l2_chart_state["run_ids_by_idx"]
                        if isinstance(e.data, dict) and e.data.get("runId"):
                            select_level3(cid, int(e.data["runId"]))
                        elif isinstance(e.data_index, int) and 0 <= e.data_index < len(rids_now):
                            select_level3(cid, rids_now[e.data_index])

                    l2_chart_state["renderer"] = "svg"
                    l2_chart_state["chart"] = ui.echart(
                        box_opt, on_point_click=on_box_click, renderer="svg"
                    ).classes("ll-echart-box")

            # Slim Chart Footer Bar directly below the ECharts canvas (omitted when no viewport controls apply)
            if show_l2_chart_footer:
                l2_cap_ids = [
                    int(c["id"])
                    for r_item in data["runs"]
                    for c in (r_item.get("captures") or ())
                    if c.get("id") is not None
                ]
                l2_avail_overlays = discover_available_overlays(l2_cap_ids)
                with l2_chart_col:
                    with ui.element("div").classes("ll-chart-footer"):
                        _render_overlays_menu_button(
                            overlay_prefs,
                            l2_avail_overlays,
                            is_fps_view=(display_metric == "framerate"),
                            on_changed=_refresh_detail_safe,
                            sync_status_ref=l2_sync_status_ref,
                        )
                        if l2_sync_status_ref.get("initial_text") and l2_sync_status_ref.get("label") is not None:
                            l2_sync_status_ref["label"].set_text(l2_sync_status_ref["initial_text"])
                        _render_y_axis_menu_button(
                            overlay_prefs,
                            kind=display_metric,
                            on_changed=lambda: (
                                l2_y_scale_hook["apply"]()
                                if callable(l2_y_scale_hook.get("apply"))
                                else _refresh_detail_safe()
                            ),
                        )

            # Lower 2-Column Split (~53%): scoped refreshable so post-ingest updates never rebuild header or EChart
            @ui.refreshable
            def l2_lower_split() -> None:
                cur_tc = l2_ctx["tc"]
                cur_data = l2_ctx["data"]
                cur_spec = l2_ctx["active_spec"]
                runs = cur_data["runs"]
                agg = cur_data["aggregate_stats"]
                consistency = cur_data["run_consistency"]
                matching_sources = [s for s in (cur_data.get("matching_sources") or []) if s.get("new_runs", 0) > 0]

                async def _apply_project_precision(
                    new_mode: str,
                    *,
                    new_pct: float | None = None,
                    new_abs: float | None = None,
                    menu_ref: Any = None,
                ) -> None:
                    if menu_ref is not None:
                        try:
                            menu_ref.close()
                        except Exception:
                            pass
                    client = current_client()
                    try:
                        updated_p = await run.io_bound(
                            services.update_project_precision_target,
                            pid_int,
                            ci_target_mode=new_mode,
                            ci_target_pct=new_pct,
                            target_ci_moe_ms=new_abs,
                        )
                    except Exception as exc:
                        safe_notify(f"Failed updating precision target: {exc}", client=client, type="negative")
                        return
                    wb_data["proj"]["ci_target_mode"] = updated_p["ci_target_mode"]
                    wb_data["proj"]["ci_target_pct"] = updated_p["ci_target_pct"]
                    wb_data["proj"]["target_ci_moe_ms"] = updated_p["target_ci_moe_ms"]
                    if client is not None and getattr(client, "is_deleted", False):
                        return
                    if not _update_l2_in_place():
                        _refresh_detail_safe()
                    safe_notify("Updated project precision target", client=client, type="positive")

                def _open_precision_quick_switch() -> None:
                    cur_suff = (l2_ctx["data"].get("run_consistency") or {}).get("sufficiency") or {}
                    cur_u = str(cur_suff.get("unit") or l2_ctx["active_spec"].unit or "ms")
                    cur_t_val = float(cur_suff.get("ci_target") or l2_ctx["active_spec"].default_ci_target)
                    cur_m, cur_p, cur_a = _project_precision_cfg()

                    with ui.dialog() as p_dlg, ui.card().classes("ll-dialog p-3.5 gap-2").style("width: 21rem; max-width: 92vw;"):
                        with ui.row().classes("w-full items-center justify-between pb-1.5 ll-divider-b"):
                            ui.label("Project Precision Target").classes("ll-section-label")
                            ui.button(icon="close", on_click=p_dlg.close).props("flat round dense size=xs").classes("ll-btn-ghost")

                        for t_key in ("screening", "standard", "strict"):
                            t_info = PRECISION_TIERS[t_key]
                            t_pct = float(t_info["pct"])
                            is_cur_t = cur_m == "relative" and abs(cur_p - t_pct) <= 1e-6
                            btn_cls = (
                                "ll-btn-primary text-xs w-full justify-between"
                                if is_cur_t
                                else "ll-btn-ghost text-xs w-full justify-between"
                            )
                            ui.button(
                                f"{t_info['label']} · ≥ {t_info['resolvable_delta_pct']:.1f}% deltas",
                                color=None,
                                on_click=lambda _e, xp=t_pct, xd=p_dlg: _apply_project_precision(
                                    "relative", new_pct=xp, menu_ref=xd
                                ),
                            ).props("flat dense no-caps align=left").classes(btn_cls)

                        ui.separator()
                        with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                            q_pct_in = ui.number(
                                "Custom (%)",
                                value=cur_p,
                                min=0.1,
                                max=50.0,
                                step=0.25,
                            ).props("dense outlined").classes("flex-1 ll-num text-xs")
                            ui.button(
                                "Apply %",
                                color=None,
                                on_click=lambda _e, qi=q_pct_in, xd=p_dlg: _apply_project_precision(
                                    "relative",
                                    new_pct=max(0.1, min(50.0, float(qi.value or DEFAULT_CI_TARGET_PCT))),
                                    menu_ref=xd,
                                ),
                            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")

                        with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                            q_abs_in = ui.number(
                                f"Fixed (± {cur_u})",
                                value=cur_a if cur_m == "absolute" else round(cur_t_val, 2),
                                min=0.05,
                                max=5000.0,
                                step=0.1,
                            ).props("dense outlined").classes("flex-1 ll-num text-xs")
                            ui.button(
                                "Apply Fixed",
                                color=None,
                                on_click=lambda _e, qi=q_abs_in, xd=p_dlg: _apply_project_precision(
                                    "absolute",
                                    new_abs=max(0.05, float(qi.value or cur_a)),
                                    menu_ref=xd,
                                ),
                            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")
                    p_dlg.open()

                with ui.element("div").classes("ll-lower-split-l2"):
                    # Left Pane: AdaptiveSplit Run-to-Run Consistency (Intrinsic-Width Flow-Out / Flow-Back)
                    with ui.element("div").classes("ll-lower-col ll-lower-col-left min-w-0"):
                        pw_matrix = build_pairwise_matrix(
                            runs,
                            consistency.get("pairwise") or (),
                            alpha=0.05,
                            metric_id=cur_spec.id,
                        )
                        meta_part = partition_run_metadata(runs)
                        pw_available = len(runs) >= 2 and int(pw_matrix["total_pairs"]) > 0
                        pw_sig_cnt = int(pw_matrix["significant_count"])
                        layout_state = build_consistency_layout_state(
                            len(runs),
                            str(wb.get("consistency_tab") or "runs"),
                            pw_sig_cnt,
                            has_pairwise_results=pw_available,
                        )

                        # Collect active confound badges/details for the compact summary strip & inline drawer
                        sup_w_l2 = wb_data.get("suppressed_warnings") or set()
                        raw_confound_items: list[dict[str, str]] = []
                        sc_cf = cur_data.get("sc_confounds")
                        if isinstance(sc_cf, dict):
                            for w in (sc_cf.get("warnings") or ()):
                                raw_confound_items.append({
                                    "code": map_confound_kind_to_warning_code(w.get("kind"), "star citizen"),
                                    "badge": str(w.get("badge") or "SC Confound"),
                                    "detail": str(w.get("detail") or ""),
                                    "severity": str(w.get("severity") or "warn"),
                                    "group": "Star Citizen",
                                })
                        env_cf = cur_data.get("env_confounds")
                        if isinstance(env_cf, dict) and env_cf.get("has_warnings"):
                            for w in (env_cf.get("warnings") or ()):
                                raw_confound_items.append({
                                    "code": map_confound_kind_to_warning_code(w.get("kind"), "environment"),
                                    "badge": str(w.get("badge") or "Env Confound"),
                                    "detail": str(w.get("detail") or ""),
                                    "severity": "warn",
                                    "group": "Environment",
                                })
                        same_sess_pids = sorted({
                            b["label"]
                            for blist in meta_part["per_run_varying"]
                            for b in blist
                            if b.get("key") == "same_session"
                        })
                        if same_sess_pids:
                            raw_confound_items.append({
                                "code": "same_session",
                                "badge": "Same Session",
                                "detail": "Runs share the same game launch (" + ", ".join(same_sess_pids) + ").",
                                "severity": "warn",
                                "group": "Session",
                            })
                        cf_filtered = filter_warnings_for_view(raw_confound_items, sup_w_l2)
                        confound_items: list[dict[str, str]] = cf_filtered["visible"]
                        hidden_confounds: list[dict[str, str]] = cf_filtered["hidden"]

                        init_slot_tab = "secondary" if layout_state["active_tab"] == "pairwise" else "primary"
                        split_el = AdaptiveSplit(
                            split_enabled=layout_state["has_pairwise"],
                            active_tab=init_slot_tab,
                        )
                        tab_btn_refs: dict[str, Any] = {"runs": None, "pairwise": None}

                        def _set_active_tab(tab_key: str) -> None:
                            if tab_key == "pairwise" and not layout_state["has_pairwise"]:
                                return
                            wb["consistency_tab"] = tab_key
                            slot_tab = "secondary" if tab_key == "pairwise" else "primary"
                            if not getattr(split_el, "is_deleted", False):
                                split_el.set_active_tab(slot_tab)
                            r_btn = tab_btn_refs.get("runs")
                            p_btn = tab_btn_refs.get("pairwise")
                            if r_btn is not None and not getattr(r_btn, "is_deleted", False):
                                if tab_key == "runs":
                                    r_btn.classes(add="ll-btn-primary", remove="ll-btn-secondary")
                                else:
                                    r_btn.classes(add="ll-btn-secondary", remove="ll-btn-primary")
                            if p_btn is not None and not getattr(p_btn, "is_deleted", False):
                                if tab_key == "pairwise":
                                    p_btn.classes(add="ll-btn-primary", remove="ll-btn-secondary")
                                else:
                                    p_btn.classes(add="ll-btn-secondary", remove="ll-btn-primary")

                        def _on_kw_badge_click() -> None:
                            if not layout_state["has_pairwise"]:
                                return
                            _set_active_tab("pairwise")
                            if not getattr(split_el, "is_deleted", False):
                                split_el.pulse_secondary()

                        # 1. Header Slots (header_left, header_tabs [auto-hidden when split], header_right)
                        with split_el.add_slot("header_left"):
                            ui.label("Run-to-Run Consistency").classes("ll-section-label")

                        with split_el.add_slot("header_tabs"):
                            with ui.row().classes("ll-seg-group items-center gap-0 flex-nowrap"):
                                runs_btn = ui.button(
                                    layout_state["runs_tab_label"],
                                    color=None,
                                    on_click=lambda: _set_active_tab("runs"),
                                ).props("dense no-caps").classes(
                                    (
                                        "ll-btn-primary"
                                        if layout_state["active_tab"] == "runs"
                                        else "ll-btn-secondary"
                                    )
                                    + " text-[0.6875rem] px-2"
                                )
                                pw_btn = ui.button(
                                    layout_state["pairwise_tab_label"],
                                    color=None,
                                    on_click=lambda: _set_active_tab("pairwise"),
                                ).props("dense no-caps").classes(
                                    (
                                        "ll-btn-primary"
                                        if layout_state["active_tab"] == "pairwise"
                                        else "ll-btn-secondary"
                                    )
                                    + " text-[0.6875rem] px-2"
                                )
                                if not layout_state["has_pairwise"]:
                                    pw_btn.disable()
                                    pw_btn.tooltip("Requires at least 2 runs with multiple samples")
                                tab_btn_refs["runs"] = runs_btn
                                tab_btn_refs["pairwise"] = pw_btn

                        with split_el.add_slot("header_right"):
                            src_chip_lbl = "OSLTT · HW" if cur_spec.source == "osltt" else "PresentMon · SW"
                            src_chip_cls = "ll-badge-ok" if cur_spec.source == "osltt" else "ll-badge-info"
                            ui.label(src_chip_lbl).classes(f"ll-badge {src_chip_cls} ll-num")
                            if consistency["run_count"] >= 2 and consistency.get("omnibus_p") is not None:
                                kw_cls = "ll-badge-ok" if consistency["is_consistent"] else "ll-badge-warn"
                                kw_icon = "check_circle" if consistency["is_consistent"] else "warning_amber"
                                kw_lbl = (
                                    f"Consistent · KW p = {fmt_p(consistency['omnibus_p'])}"
                                    if consistency["is_consistent"]
                                    else f"Variance · KW p = {fmt_p(consistency['omnibus_p'])}"
                                )
                                kw_row = ui.row().classes(
                                    f"ll-badge {kw_cls} ll-num items-center gap-1"
                                    + (" cursor-pointer" if layout_state["has_pairwise"] else "")
                                )
                                if layout_state["has_pairwise"]:
                                    kw_row.on("click", _on_kw_badge_click)
                                    kw_row.props('title="Click to inspect Pairwise Mann-Whitney U matrix"')
                                with kw_row:
                                    ui.icon(kw_icon, size="12px")
                                    ui.label(kw_lbl)
                            elif consistency["run_count"] >= 2:
                                ui.label(f"{consistency['run_count']} runs · {cur_spec.short_label}").classes(
                                    "ll-badge ll-badge-neutral ll-num"
                                )
                            else:
                                ui.label("Need ≥ 2 runs").classes("ll-badge ll-badge-neutral")
                            ui.label("Click a run to inspect").classes(
                                "hidden 2xl:inline text-[0.6875rem] ll-text-subtle"
                            )

                        # 2. Full-Width Collapsible Summary Strip Slot (above both panes)
                        suff = consistency.get("sufficiency")
                        has_suff = bool(suff and int(suff.get("run_count") or 0) > 0)
                        has_expandable = has_suff or bool(confound_items) or bool(hidden_confounds)
                        details_open = bool(wb.get("consistency_details_open", False)) and has_expandable
                        details_drawer_ref: dict[str, Any] = {"btn": None}

                        suff_meta: dict[str, Any] = {}
                        if has_suff and isinstance(suff, dict):
                            sev = str(suff.get("severity") or "info")
                            badge_map = {
                                "ok": ("ll-badge-ok", "verified", "ll-text-positive"),
                                "warn": ("ll-badge-warn", "add_chart", "ll-text-warning"),
                                "danger": ("ll-badge-danger", "trending_up", "ll-text-danger"),
                                "info": ("ll-badge-info", "hourglass_empty", "ll-text-info"),
                            }
                            b_cls, icon_name, accent_cls = badge_map.get(sev, badge_map["info"])
                            suff_unit = str(suff.get("unit") or cur_spec.unit or "ms")
                            ci_val = suff.get("ci_half_width")
                            if ci_val is None:
                                ci_val = suff.get("moe_95_ms")
                            tgt_val = float(suff.get("ci_target") or suff.get("target_moe_ms") or cur_spec.default_ci_target)
                            tgt_mode = str(suff.get("ci_target_mode") or _project_precision_cfg()[0])
                            tgt_pct = suff.get("ci_target_pct")
                            floor_applied = bool(suff.get("ci_floor_applied"))
                            cur_res_pct = suff.get("current_resolvable_delta_pct")
                            cur_res_abs = suff.get("current_resolvable_delta")
                            ci_dec = 1 if cur_spec.decimals == 0 else 2
                            tgt_dec = (
                                2
                                if (cur_spec.domain in ("frametime", "pacing") and tgt_val < 1.0)
                                else (0 if (suff_unit in ("W", "mJ/frame") and tgt_val >= 10.0) else 1)
                            )
                            if tgt_mode == "relative" and tgt_pct is not None:
                                floor_bit = " floor" if floor_applied else ""
                                target_pill_txt = (
                                    f"Target ±{float(tgt_pct):g}% = ±{tgt_val:.{tgt_dec}f} {suff_unit}{floor_bit}"
                                )
                            else:
                                target_pill_txt = f"Target ±{tgt_val:.{tgt_dec}f} {suff_unit}"
                            if cur_res_pct is not None:
                                target_pill_txt += f" · Resolves ≥ {float(cur_res_pct):.1f}% deltas"
                            elif cur_res_abs is not None:
                                target_pill_txt += f" · Resolves ≥ {float(cur_res_abs):.{ci_dec}f} {suff_unit}"
                            suff_meta = {
                                "b_cls": b_cls,
                                "icon_name": icon_name,
                                "accent_cls": accent_cls,
                                "suff_unit": suff_unit,
                                "ci_val": ci_val,
                                "ci_dec": ci_dec,
                                "target_pill_txt": target_pill_txt,
                                "icc_val": suff.get("icc"),
                                "share_val": suff.get("between_error_share"),
                                "n_eff_val": suff.get("n_eff"),
                                "tot_n_val": int(suff.get("total_samples") or 0),
                                "gm_lo": suff.get("geomean_ci_low_ms"),
                                "gm_hi": suff.get("geomean_ci_high_ms"),
                                "gm_pct": suff.get("geomean_moe_pct"),
                                "verdict_label": str(suff.get("verdict_label") or "Precision"),
                                "guidance": str(suff.get("guidance") or ""),
                                "run_count": int(suff.get("run_count") or 0),
                            }

                        @ui.refreshable
                        def l2_summary_drawer() -> None:
                            if not (bool(wb.get("consistency_details_open", False)) and has_expandable):
                                return
                            with ui.element("div").classes("ll-summary-drawer"):
                                with ui.column().classes("w-full gap-1.5 text-xs"):
                                    if has_suff:
                                        with ui.row().classes("w-full items-center gap-2 flex-wrap ll-num text-[0.72rem]"):
                                            if suff_meta["ci_val"] is not None:
                                                ui.label(
                                                    f"95% CI: ±{float(suff_meta['ci_val']):.{suff_meta['ci_dec']}f} {suff_meta['suff_unit']}"
                                                ).classes(f"font-semibold {suff_meta['accent_cls']}")
                                            ui.label(f"({suff_meta['target_pill_txt']})").classes(
                                                "ll-badge ll-badge-neutral ll-num px-1.5 py-0 text-[0.6875rem] cursor-pointer"
                                            ).on("click", _open_precision_quick_switch).tooltip(
                                                "Click to change this project's CI Precision Target tier"
                                            )
                                            if suff_meta["icc_val"] is not None and suff_meta["run_count"] >= 2:
                                                ui.label(f"ICC {float(suff_meta['icc_val']):.2f}").classes("ll-text-muted").tooltip(
                                                    "Intraclass Correlation: fraction of total variance that is between runs"
                                                )
                                            if suff_meta["share_val"] is not None and suff_meta["run_count"] >= 2:
                                                ui.label(
                                                    f"Between-Run {float(suff_meta['share_val']) * 100.0:.0f}%"
                                                ).classes("ll-text-muted").tooltip(
                                                    "Share of case-mean uncertainty coming from between-run variance vs. within-run samples"
                                                )
                                            if suff_meta["n_eff_val"] is not None:
                                                ui.label(
                                                    f"N_eff {float(suff_meta['n_eff_val']):.0f}/{suff_meta['tot_n_val']}"
                                                ).classes("ll-text-muted").tooltip(
                                                    "Effective independent sample size after adjusting for within-run clustering"
                                                )
                                            if (
                                                suff_meta["gm_lo"] is not None
                                                and suff_meta["gm_hi"] is not None
                                                and suff_meta["gm_pct"] is not None
                                            ):
                                                ui.label(
                                                    f"Geomean 95% CI: {suff_meta['gm_lo']:.2f}–{suff_meta['gm_hi']:.2f} {suff_meta['suff_unit']} (±{suff_meta['gm_pct']:.1f}%)"
                                                ).classes("ll-text-muted")
                                        if suff_meta["guidance"]:
                                            ui.label(suff_meta["guidance"]).classes("text-[0.72rem] ll-text")

                                    if confound_items:
                                        with ui.column().classes("w-full gap-0.5 pt-0.5"):
                                            for cf in confound_items:
                                                with ui.row().classes("items-baseline gap-1.5 text-[0.6875rem] flex-wrap"):
                                                    ui.label(f"[{cf['group']}] {cf['badge']}:").classes(
                                                        "font-semibold ll-text-warning shrink-0"
                                                    )
                                                    ui.label(cf["detail"] or cf["badge"]).classes("ll-text-muted")
                                    if hidden_confounds:
                                        n_hid = len(hidden_confounds)
                                        with ui.row().classes("items-center gap-1.5 pt-1 ll-divider-t text-[0.6875rem] ll-text-subtle"):
                                            ui.icon("visibility_off", size="12px")
                                            ui.label(f"{n_hid} muted warning{'s' if n_hid != 1 else ''} hidden")
                                            ui.button(
                                                "Manage",
                                                color=None,
                                                on_click=open_warning_visibility_dialog,
                                            ).props("flat dense no-caps").classes("text-[0.6875rem] ll-text-accent px-1")

                        safe_l2_summary_drawer = guard_refreshable(l2_summary_drawer)

                        def _toggle_details_drawer() -> None:
                            new_open = not bool(wb.get("consistency_details_open", False))
                            wb["consistency_details_open"] = new_open
                            safe_l2_summary_drawer()
                            chev = details_drawer_ref.get("btn")
                            if chev is not None and not getattr(chev, "is_deleted", False):
                                chev.props(f"icon={'expand_less' if new_open else 'expand_more'}")

                        with split_el.add_slot("summary"):
                            if has_suff or confound_items or meta_part["shared_summary"] or runs:
                                with ui.element("div").classes("ll-summary-strip"):
                                    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                                        with ui.row().classes("items-center gap-1.5 flex-wrap min-w-0 flex-1"):
                                            if has_suff:
                                                verdict_txt = suff_meta["verdict_label"]
                                                if suff_meta["ci_val"] is not None:
                                                    verdict_txt += (
                                                        f" ±{float(suff_meta['ci_val']):.{suff_meta['ci_dec']}f} {suff_meta['suff_unit']}"
                                                    )
                                                ci_tip = (
                                                    f"Cluster-aware 95% CI for {cur_spec.label} across {suff_meta['run_count']} runs\n"
                                                    f"{suff_meta['target_pill_txt']}"
                                                )
                                                if suff_meta["guidance"]:
                                                    ci_tip += f"\n{suff_meta['guidance']}"
                                                with ui.row().classes(
                                                    f"ll-badge {suff_meta['b_cls']} ll-num items-center gap-1 shrink-0"
                                                ).props(f"title={json.dumps(ci_tip)}"):
                                                    ui.icon(suff_meta["icon_name"], size="12px")
                                                    ui.label(verdict_txt)

                                            for cf in confound_items:
                                                cf_cls = "ll-badge-danger" if cf["severity"] == "danger" else "ll-badge-warn"
                                                with ui.row().classes(
                                                    f"ll-badge {cf_cls} ll-num items-center gap-0.5 shrink-0"
                                                ):
                                                    if cf["detail"]:
                                                        ui.tooltip(cf["detail"]).classes("whitespace-pre-line")
                                                    ui.icon("warning_amber", size="11px")
                                                    ui.label(cf["badge"])

                                            shared_bits: list[str] = []
                                            if meta_part["shared_summary"]:
                                                shared_bits.append(meta_part["shared_summary"])
                                            if runs:
                                                shared_bits.append(f"{len(runs)} run{'s' if len(runs) != 1 else ''}")
                                            if shared_bits:
                                                ui.label(" · ".join(shared_bits)).classes(
                                                    "ll-num text-[0.6875rem] ll-text-subtle truncate"
                                                )

                                        if has_expandable:
                                            chev_btn = ui.button(
                                                icon="expand_less" if details_open else "expand_more",
                                                color=None,
                                                on_click=_toggle_details_drawer,
                                            ).props('flat dense round size=xs title="Show/hide statistical & confound details"').classes("ll-btn-ghost shrink-0")
                                            details_drawer_ref["btn"] = chev_btn

                            if has_expandable:
                                l2_summary_drawer()

                        # 3. Primary Slot: Runs Table (marked with data-measure-intrinsic for exact width probing)
                        with split_el.add_slot("primary"):
                            if matching_sources:
                                with ui.element("div").classes("p-2 ll-border-b"):
                                    render_matching_sources_banner(
                                        cur_tc, matching_sources, lambda xid=cid: _notify_case_mutated({xid}, structural=False)
                                    )

                            if runs:
                                cur_mode = str(l2_ctx.get("display_metric") or "latency")
                                is_fps_view = cur_mode == "framerate"
                                is_ft_view = cur_mode == "frametime"
                                is_eff_view = cur_mode == "efficiency"
                                primary_col_lbl = (
                                    cur_spec.short_label
                                    if (is_fps_view or is_ft_view or is_eff_view)
                                    else "Geomean"
                                )
                                col6_lbl = (
                                    "1% Low"
                                    if is_fps_view
                                    else ("P99 FT" if is_ft_view else ("GPU W" if is_eff_view else "Outliers"))
                                )
                                col6_tip = (
                                    "1% Low FPS (1000 / P99 frametime ms)"
                                    if is_fps_view
                                    else (
                                        "99th-percentile frametime (ms)"
                                        if is_ft_view
                                        else (
                                            "Average GPU board power (W)"
                                            if is_eff_view
                                            else "Pooled case fences: Hard anomalies (<3 ms or >3× IQR) / Soft tails (1.5×–3× IQR)"
                                        )
                                    )
                                )

                                def _run_primary_val(r_obj: dict[str, Any]) -> float | None:
                                    if is_fps_view:
                                        v = (r_obj.get("framerate_stats") or {}).get("avg_fps")
                                        return float(v) if v is not None else None
                                    if is_ft_view:
                                        v = (r_obj.get("framerate_stats") or {}).get("avg_ft_ms")
                                        return float(v) if v is not None else None
                                    if is_eff_view:
                                        if cur_spec.id == "pm_energy_per_frame_mj":
                                            v = (r_obj.get("gpu_work_metrics") or {}).get("mj_per_frame")
                                        else:
                                            v = (r_obj.get("hw_telemetry") or {}).get("avg_gpu_power_w")
                                        return float(v) if v is not None else None
                                    if not r_obj.get("included_in_aggregate", True):
                                        return None
                                    v = r_obj["stats"].get("geomean")
                                    return float(v) if v is not None else None

                                first_ref_run = next((x for x in runs if _run_primary_val(x) is not None), None)
                                first_ref_val = _run_primary_val(first_ref_run) if first_ref_run else None
                                first_ref_id = int(first_ref_run["id"]) if first_ref_run else None
                                delta_tol = (
                                    0.05
                                    if is_ft_view
                                    else (5.0 if is_eff_view else 0.2)
                                )
                                run_clocks = [
                                    float(x["gpu_clock_mhz"])
                                    for x in runs
                                    if x.get("gpu_clock_mhz") is not None and float(x["gpu_clock_mhz"]) > 0.0
                                ]
                                peak_gpu_clk = max(run_clocks) if run_clocks else None

                                with ui.element("div").classes("w-full min-w-0 overflow-x-auto"):
                                    with ui.element("div").classes("min-w-[660px] w-full").props('data-measure-intrinsic="1"'):
                                        with ui.row().classes(
                                            "w-full ll-table-head px-2 py-1.5 items-center flex-nowrap gap-1.5 sticky top-0 z-10"
                                        ):
                                            ui.label("Run").classes("w-11 shrink-0 whitespace-nowrap")
                                            ui.label("Capture").classes("flex-1 min-w-[190px] max-w-[260px]")
                                            ui.label("Valid").classes("w-11 text-right shrink-0 whitespace-nowrap")
                                            ui.label(primary_col_lbl).classes("w-[4.5rem] text-right shrink-0 whitespace-nowrap")
                                            ui.label("SD" if not is_eff_view else "FPS").classes("w-12 text-right shrink-0 whitespace-nowrap")
                                            ui.label(col6_lbl).classes("w-12 text-right shrink-0 whitespace-nowrap").props(f'title="{col6_tip}"')
                                            ui.label("Δ Run 1").classes("w-[4.5rem] text-right shrink-0 whitespace-nowrap")
                                            ui.label("GPU MHz").classes("w-14 text-right shrink-0 whitespace-nowrap").props(
                                                'title="Per-run average GPU frequency (MHz); amber flags drops ≥100 MHz below peak run"'
                                            )
                                            ui.label("Actions").classes("w-24 text-right shrink-0 whitespace-nowrap")

                                        for idx, r in enumerate(runs):
                                            rid = int(r["id"])
                                            in_agg = bool(r.get("included_in_aggregate", True))
                                            pa = r.get("pooled_anomalies") or {}
                                            hard_cnt = int(pa.get("hard_count") or 0)
                                            soft_cnt = int(pa.get("soft_count") or 0)
                                            gm = r["stats"]["geomean"]
                                            r_prim = _run_primary_val(r)
                                            d_txt = "—"
                                            d_cls = "ll-text-muted"
                                            d_tip = ""
                                            if rid != first_ref_id and r_prim is not None and first_ref_val is not None:
                                                dv = float(r_prim) - float(first_ref_val)
                                                pol = classify_delta(cur_spec.id, dv, tolerance=delta_tol)
                                                d_txt = format_metric_delta(cur_spec.id, dv)
                                                d_cls = _polarity_cls(pol, bold=(pol != "neutral"))
                                                d_tip = format_metric_delta(
                                                    cur_spec.id, dv, baseline=first_ref_val, include_pct=True
                                                )

                                            run_pickers = (
                                                (lambda xrid=rid: (attach_target.__setitem__("run_id", xrid), shared_pick_osltt()))
                                                if not r.get("has_osltt")
                                                else None,
                                                lambda xrid=rid: (attach_target.__setitem__("run_id", xrid), shared_pick_pm()),
                                                lambda xrid=rid: (attach_target.__setitem__("run_id", xrid), shared_pick_cfx()),
                                            )

                                            row_opacity = "" if (in_agg or not cur_spec.is_latency) else "opacity: 0.72;"
                                            with ui.row().classes(
                                                "w-full ll-flat-row items-center px-2 py-1.5 flex-nowrap gap-1.5 text-xs cursor-pointer"
                                            ).style(row_opacity).on("click", lambda _e, xrid=rid: select_level3(cid, xrid)):
                                                ui.label(f"Run {idx + 1}").classes("w-11 shrink-0 font-semibold ll-text whitespace-nowrap")

                                                # Clean 2-line clipped CAPTURE cell (Line 1: label, Line 2: per_run_varying pills only)
                                                cap_tip = meta_part["per_run_tooltips"][idx]
                                                r_env = r.get("run_environment")
                                                if isinstance(r_env, dict):
                                                    env_tip_txt = format_run_environment_tooltip(r_env)
                                                    if env_tip_txt:
                                                        cap_tip += "\n" + env_tip_txt
                                                raw_varying = list(meta_part["per_run_varying"][idx])
                                                tagged_varying: list[dict[str, Any]] = []
                                                for vb_i in raw_varying:
                                                    vk = str(vb_i.get("key") or "")
                                                    v_code = (
                                                        "same_session"
                                                        if vk in ("same_session", "shared_launch")
                                                        else (
                                                            "sc_confounds"
                                                            if vk in ("sc_sfps", "sc_loss", "sc_menu")
                                                            else (
                                                                "env_confounds"
                                                                if vk in ("driver", "refresh")
                                                                else ("mixed_locations" if vk == "location" else "")
                                                            )
                                                        )
                                                    )
                                                    tagged_varying.append({**vb_i, "code": v_code})
                                                varying_badges = filter_warnings_for_view(tagged_varying, sup_w_l2)["visible"]
                                                r_mis_l2 = (cur_tc.get("misplaced_runs") or {}).get(rid)
                                                r_mis_l2_sev = str(r_mis_l2.get("severity") or "") if isinstance(r_mis_l2, dict) else ""
                                                show_mis_l2 = r_mis_l2_sev == "misplaced_likely" and "misplaced_run" not in sup_w_l2
                                                if r_mis_l2_sev == "metric_outlier" and "metric_outlier" not in sup_w_l2:
                                                    varying_badges.append({
                                                        "key": "metric_outlier",
                                                        "label": "Metric outlier",
                                                        "tone": "neutral",
                                                        "tooltip": "\n".join(str(x) for x in (r_mis_l2.get("reasons") or ())),
                                                    })
                                                r_pso_l2 = r.get("pso_analysis")
                                                r_pso_badge_l2 = format_saved_pso_badge(r_pso_l2) if isinstance(r_pso_l2, dict) else None
                                                if r_pso_badge_l2 is not None:
                                                    if r_pso_badge_l2["severity"] == "stall":
                                                        if "pso_stalls" not in sup_w_l2:
                                                            varying_badges.append({
                                                                "key": "pso_stalls",
                                                                "label": r_pso_badge_l2["label"],
                                                                "tone": "warn",
                                                                "tooltip": r_pso_badge_l2["tooltip"],
                                                            })
                                                    elif r_pso_badge_l2["severity"] == "warmup":
                                                        varying_badges.append({
                                                            "key": "pso_warmup",
                                                            "label": r_pso_badge_l2["label"],
                                                            "tone": "info",
                                                            "tooltip": r_pso_badge_l2["tooltip"],
                                                        })
                                                if cur_spec.is_latency and not in_agg:
                                                    varying_badges.append({
                                                        "key": "sw_only",
                                                        "label": "SW-only",
                                                        "tone": "neutral",
                                                        "tooltip": "Unpaired PresentMon/CapFrameX run kept separate from OSLTT HW E2E aggregate",
                                                    })
                                                r_note_prev = format_run_note_preview(r.get("note"))
                                                with ui.element("div").classes(
                                                    "flex-1 min-w-[190px] max-w-[260px] flex flex-col gap-0.5 overflow-hidden"
                                                ):
                                                    with ui.row().classes("w-full items-center gap-1 flex-nowrap min-w-0"):
                                                        ui.label(r["title"] or r["file_name"] or f"Run {idx + 1}").classes(
                                                            "truncate ll-num text-[0.6875rem] ll-text-muted flex-1 min-w-0"
                                                        ).props(f"title={json.dumps(cap_tip)}")
                                                        if r_note_prev["has_note"]:
                                                            ui.button(
                                                                icon="sticky_note_2",
                                                                color=None,
                                                                on_click=lambda _e, xcid=cid, xrid=rid, xidx=idx + 1, xnote=r.get("note"): open_run_note_dialog(
                                                                    xcid, xrid, run_label=f"Run {xidx}", current_note=xnote
                                                                ),
                                                            ).props("flat round dense size=xs").classes(
                                                                "ll-btn-ghost ll-text-muted shrink-0"
                                                            ).on("click.stop", lambda: None).tooltip(r_note_prev["tooltip"])
                                                    if varying_badges or show_mis_l2:
                                                        with ui.row().classes("w-full items-center gap-1 flex-wrap overflow-hidden"):
                                                            if show_mis_l2:
                                                                sug_l2 = r_mis_l2.get("suggested_case_id")
                                                                mis_l2_tip = "\n".join(str(x) for x in (r_mis_l2.get("reasons") or ()))
                                                                with ui.row().classes(
                                                                    "ll-badge ll-badge-misplaced ll-num text-[0.625rem] items-center gap-0.5"
                                                                ).tooltip(mis_l2_tip or "Context matches another case"):
                                                                    ui.icon("swap_horiz", size="11px")
                                                                    ui.label(f"Misplaced? → #{int(sug_l2)}" if sug_l2 is not None else "Misplaced?")
                                                                if sug_l2 is not None:
                                                                    ui.button(
                                                                        f"Move → #{int(sug_l2)}",
                                                                        color=None,
                                                                        on_click=lambda _e, xrid=rid, xsug=int(sug_l2): move_run_to_case(xrid, xsug),
                                                                    ).props("dense no-caps").classes(
                                                                        "ll-btn-warn text-[0.6rem] px-1.5 py-0 min-h-0 leading-tight"
                                                                    ).on("click.stop", lambda: None).tooltip(
                                                                        f"Move Run {idx + 1} immediately to Case #{int(sug_l2)} (reversible)"
                                                                    )
                                                            for vb in varying_badges:
                                                                tone_map = {
                                                                    "warn": "ll-badge-warn",
                                                                    "danger": "ll-badge-danger",
                                                                    "info": "ll-badge-info",
                                                                    "neutral": "ll-badge-neutral",
                                                                }
                                                                vb_cls = tone_map.get(str(vb.get("tone") or "neutral"), "ll-badge-neutral")
                                                                vb_el = ui.label(str(vb["label"])).classes(
                                                                    f"ll-badge {vb_cls} ll-num text-[0.625rem] max-w-full truncate"
                                                                )
                                                                if vb.get("tooltip"):
                                                                    vb_el.tooltip(str(vb["tooltip"]))

                                                if is_fps_view:
                                                    f_st = r.get("framerate_stats") or {}
                                                    r_avg_fps = f_st.get("avg_fps")
                                                    ui.label(f"{int(f_st.get('count') or 0)}").classes(
                                                        "w-11 text-right shrink-0 ll-num whitespace-nowrap"
                                                    )
                                                    ui.label(
                                                        format_metric_value(cur_spec.id, r_avg_fps)
                                                    ).classes("w-[4.5rem] text-right shrink-0 ll-num font-semibold ll-text-positive whitespace-nowrap")
                                                    ui.label(
                                                        f"±{fmt(f_st.get('stddev'), 1)}" if f_st.get("stddev") is not None else "—"
                                                    ).classes("w-12 text-right shrink-0 ll-num ll-text-muted whitespace-nowrap")
                                                    p1_v = f_st.get("p1_low_fps") if f_st.get("p1_low_fps") is not None else f_st.get("p05")
                                                    ui.label(
                                                        f"{fmt(p1_v, 1)}" if p1_v is not None else "—"
                                                    ).classes("w-12 text-right shrink-0 ll-num ll-text-muted whitespace-nowrap")
                                                    d_el = ui.label(d_txt).classes(f"w-[4.5rem] text-right shrink-0 ll-num whitespace-nowrap {d_cls}")
                                                    if d_tip:
                                                        d_el.props(f"title={json.dumps(d_tip)}")
                                                elif is_ft_view:
                                                    f_st = r.get("framerate_stats") or {}
                                                    r_avg_ft = f_st.get("avg_ft_ms")
                                                    ui.label(f"{int(f_st.get('count') or 0)}").classes(
                                                        "w-11 text-right shrink-0 ll-num whitespace-nowrap"
                                                    )
                                                    ui.label(
                                                        format_metric_value(cur_spec.id, r_avg_ft)
                                                    ).classes("w-[4.5rem] text-right shrink-0 ll-num font-semibold ll-text whitespace-nowrap")
                                                    ui.label(
                                                        f"±{fmt(f_st.get('stddev_ft_ms'), 2)}" if f_st.get("stddev_ft_ms") is not None else "—"
                                                    ).classes("w-12 text-right shrink-0 ll-num ll-text-muted whitespace-nowrap")
                                                    ui.label(
                                                        f"{fmt(f_st.get('p99_ft_ms'), 2)}" if f_st.get("p99_ft_ms") is not None else "—"
                                                    ).classes("w-12 text-right shrink-0 ll-num ll-text-muted whitespace-nowrap")
                                                    d_el = ui.label(d_txt).classes(f"w-[4.5rem] text-right shrink-0 ll-num whitespace-nowrap {d_cls}")
                                                    if d_tip:
                                                        d_el.props(f"title={json.dumps(d_tip)}")
                                                elif is_eff_view:
                                                    f_st = r.get("framerate_stats") or {}
                                                    hw_r = r.get("hw_telemetry") or {}
                                                    ui.label(f"{int(f_st.get('count') or 0)}").classes(
                                                        "w-11 text-right shrink-0 ll-num whitespace-nowrap"
                                                    )
                                                    ui.label(
                                                        format_metric_value(cur_spec.id, r_prim)
                                                    ).classes("w-[4.5rem] text-right shrink-0 ll-num font-semibold ll-text whitespace-nowrap")
                                                    ui.label(
                                                        f"{fmt(f_st.get('avg_fps'), 1)}" if f_st.get("avg_fps") is not None else "—"
                                                    ).classes("w-12 text-right shrink-0 ll-num ll-text-muted whitespace-nowrap")
                                                    ui.label(
                                                        format_metric_value("pm_gpu_power_w", hw_r.get("avg_gpu_power_w"))
                                                    ).classes("w-12 text-right shrink-0 ll-num ll-text-muted whitespace-nowrap")
                                                    d_el = ui.label(d_txt).classes(f"w-[4.5rem] text-right shrink-0 ll-num whitespace-nowrap {d_cls}")
                                                    if d_tip:
                                                        d_el.props(f"title={json.dumps(d_tip)}")
                                                else:
                                                    ui.label(f"{r['stats']['count']}/{len(r['measurements'])}").classes(
                                                        "w-11 text-right shrink-0 ll-num whitespace-nowrap"
                                                    )
                                                    ui.label(f"{fmt(gm)} ms").classes("w-[4.5rem] text-right shrink-0 ll-num font-semibold ll-text whitespace-nowrap")
                                                    ui.label(f"±{fmt(r['stats']['stddev'])}").classes("w-12 text-right shrink-0 ll-num ll-text-muted whitespace-nowrap")
                                                    anom_tip = (
                                                        f"Pooled case fences: {hard_cnt} hard anomal"
                                                        f"{'y' if hard_cnt == 1 else 'ies'} (<3.0 ms or >3× IQR), "
                                                        f"{soft_cnt} soft tail{'s' if soft_cnt != 1 else ''} (1.5×–3× IQR)"
                                                    )
                                                    with ui.row().classes(
                                                        "w-12 justify-end items-center gap-0.5 shrink-0 ll-num whitespace-nowrap"
                                                    ).props(f'title="{anom_tip}"'):
                                                        if hard_cnt == 0 and soft_cnt == 0:
                                                            ui.label("0").classes("ll-text-subtle")
                                                        else:
                                                            if hard_cnt > 0:
                                                                ui.icon("flag", size="12px").classes("ll-text-danger")
                                                            else:
                                                                ui.icon("flag", size="12px").classes("ll-text-warning")
                                                            ui.label(str(hard_cnt)).classes(
                                                                "ll-text-danger font-semibold" if hard_cnt > 0 else "ll-text-subtle"
                                                            )
                                                            ui.label("/").classes("ll-text-subtle")
                                                            ui.label(str(soft_cnt)).classes(
                                                                "ll-text-warning font-semibold" if soft_cnt > 0 else "ll-text-subtle"
                                                            )
                                                    d_el = ui.label(d_txt).classes(f"w-[4.5rem] text-right shrink-0 ll-num whitespace-nowrap {d_cls}")
                                                    if d_tip:
                                                        d_el.props(f"title={json.dumps(d_tip)}")

                                                r_clk = r.get("gpu_clock_mhz")
                                                if r_clk is not None and float(r_clk) > 0.0:
                                                    clk_i = round(float(r_clk))
                                                    drop_mhz = (peak_gpu_clk - float(r_clk)) if peak_gpu_clk is not None else 0.0
                                                    if drop_mhz >= 100.0:
                                                        clk_lbl_cls = "ll-text-warning font-semibold"
                                                        clk_row_tip = (
                                                            f"{clk_i} MHz (−{round(drop_mhz)} MHz vs peak {round(peak_gpu_clk)} MHz) "
                                                            "— possible thermal/power clock drop"
                                                        )
                                                    else:
                                                        clk_lbl_cls = "ll-text-muted"
                                                        clk_row_tip = f"Average GPU frequency: {clk_i} MHz"
                                                    ui.label(f"{clk_i}").classes(
                                                        f"w-14 text-right shrink-0 ll-num whitespace-nowrap {clk_lbl_cls}"
                                                    ).props(f'title="{clk_row_tip}"')
                                                else:
                                                    ui.label("—").classes(
                                                        "w-14 text-right shrink-0 ll-num ll-text-subtle whitespace-nowrap"
                                                    )

                                                with ui.row().classes("w-24 justify-end items-center gap-0.5 shrink-0 flex-nowrap").on(
                                                    "click.stop", lambda: None
                                                ):
                                                    ui.html(
                                                        '<button type="button" class="ll-ol-icon-btn material-icons" '
                                                        'title="Move run to another case">drive_file_move</button>',
                                                        sanitize=False,
                                                    ).on(
                                                        "click",
                                                        lambda _e, xrid=rid, ridx=idx + 1, xmis=r_mis_l2: open_move_run_dialog(
                                                            cid,
                                                            xrid,
                                                            run_label=f"Run {ridx}",
                                                            misplaced=xmis,
                                                        ),
                                                    )
                                                    if on_add_to_compare is not None:
                                                        ui.button(
                                                            icon="compare_arrows",
                                                            color=None,
                                                            on_click=lambda _e, xrid=rid, ridx=idx + 1, rcur=r: on_add_to_compare(
                                                                kind="run",
                                                                item_id=xrid,
                                                                label=_compare_run_label(cur_tc, f"R{ridx}"),
                                                                case_meta=cur_tc,
                                                                sublabel=f"{rcur['stats']['count']} valid" + (" · WF" if rcur.get("has_waveforms") else ""),
                                                                project_name=str(wb_data["proj"].get("name") or ""),
                                                                jump=False,
                                                            ),
                                                        ).props('flat round dense size=xs title="Add this Run to Compare tray"').classes("ll-btn-ghost")
                                                    if r.get("has_osltt"):
                                                        has_wf = bool(r.get("has_waveforms"))
                                                        wf_flags_n = int(r.get("waveform_flag_count") or 0)
                                                        wf_tip = (
                                                            f"Inspect Photodiode Waveforms ({wf_flags_n} fault{'s' if wf_flags_n != 1 else ''})"
                                                            if has_wf
                                                            else "Waveform Inspector (no raw traces stored — click to view or attach RAW CSV)"
                                                        )
                                                        wf_cls = (
                                                            "ll-text-warning"
                                                            if (has_wf and wf_flags_n > 0)
                                                            else ("ll-text-positive" if has_wf else "ll-text-subtle")
                                                        )
                                                        ui.button(
                                                            icon="waves",
                                                            color=None,
                                                            on_click=lambda _e, xrid=rid: (
                                                                wb.__setitem__("run_chart_mode", "waveforms"),
                                                                select_level3(cid, xrid),
                                                            ),
                                                        ).props(f'flat round dense size=xs title="{wf_tip}"').classes(
                                                            f"ll-btn-ghost {wf_cls}"
                                                        )
                                                    d_btn = ui.button(
                                                        icon="replay",
                                                        color=None,
                                                    ).props('flat round dense size=xs title="Discard & Re-arm"').classes(
                                                        "ll-btn-danger-soft"
                                                    )
                                                    d_btn.on_click(
                                                        lambda _e, xrid=rid, b=d_btn: discard_run(cid, xrid, rearm=True, btn=b)
                                                    )
                                                    ui.button(
                                                        icon="more_vert",
                                                        color=None,
                                                        on_click=lambda _e, rp=run_pickers, rr=r: _open_run_attach_dialog(rp, rr),
                                                    ).props(
                                                        'flat round dense size=xs title="Attach files"'
                                                    ).classes("ll-btn-ghost")
                            else:
                                ui.label("No runs recorded for this case yet. Arm the case or import a CSV from the ⋯ menu.").classes(
                                    "text-xs ll-text-subtle p-3"
                                )

                        if layout_state["has_pairwise"]:
                            with split_el.add_slot("secondary"):
                                # Compact split-only header (hidden in narrow tabbed mode, revealed when flowed out)
                                with ui.element("div").classes("bp-split-pane-header"):
                                    ui.html(
                                        f'<span class="text-[0.65rem] font-semibold tracking-wider ll-text-muted ll-num">'
                                        f'{layout_state["split_header_label"]} · Δ = ROW − COL '
                                        f'<span class="normal-case">({pw_matrix["unit"]})</span></span>',
                                        sanitize=False,
                                    )

                                @ui.refreshable
                                def l2_pairwise_body() -> None:
                                    pw_view = "list" if wb.get("pairwise_view") == "list" else "matrix"
                                    pw_mode = "full" if wb.get("pairwise_matrix_mode") == "full" else "triangle"
                                    sig_only = bool(wb.get("pairwise_sig_only", False))

                                    def _set_pw_view(v_mode: str) -> None:
                                        if wb.get("pairwise_view") != v_mode:
                                            wb["pairwise_view"] = v_mode
                                            safe_l2_pairwise_body()
                                            if not getattr(split_el, "is_deleted", False):
                                                split_el.remeasure()

                                    def _set_pw_matrix_mode(m_mode: str) -> None:
                                        if wb.get("pairwise_matrix_mode") != m_mode:
                                            wb["pairwise_matrix_mode"] = m_mode
                                            safe_l2_pairwise_body()
                                            if not getattr(split_el, "is_deleted", False):
                                                split_el.remeasure()

                                    def _on_sig_only_change(e: Any) -> None:
                                        wb["pairwise_sig_only"] = bool(e.value)
                                        safe_l2_pairwise_body()
                                        if not getattr(split_el, "is_deleted", False):
                                            split_el.remeasure()

                                    with ui.row().classes(
                                        "w-full items-center justify-between gap-2 flex-wrap px-2 py-1 ll-border-b"
                                    ):
                                        ui.html(
                                            f'<span class="ll-facet-label">Pairwise Mann-Whitney U</span> '
                                            f'<span class="text-[0.6875rem] font-medium ll-text-subtle ll-num normal-case">'
                                            f'(Holm · α = {pw_matrix["alpha"]:g})</span>',
                                            sanitize=False,
                                        )
                                        with ui.row().classes("items-center gap-1.5 shrink-0 flex-wrap"):
                                            if pw_view == "matrix":
                                                segmented_toggle(
                                                    [
                                                        ("triangle", "Triangle", None),
                                                        ("full", "Full", None),
                                                    ],
                                                    pw_mode,
                                                    _set_pw_matrix_mode,
                                                )
                                            else:
                                                ui.checkbox(
                                                    "Sig only",
                                                    value=sig_only,
                                                    on_change=_on_sig_only_change,
                                                ).props("dense size=xs").classes("text-[0.6875rem] ll-text-muted")
                                            segmented_toggle(
                                                [
                                                    ("matrix", "Matrix", None),
                                                    ("list", "List", None),
                                                ],
                                                pw_view,
                                                _set_pw_view,
                                            )

                                    if pw_view == "matrix":
                                        active_matrix = (
                                            pw_matrix
                                            if pw_mode == "triangle"
                                            else build_pairwise_matrix(
                                                runs,
                                                consistency.get("pairwise") or (),
                                                alpha=0.05,
                                                metric_id=cur_spec.id,
                                                mode="full",
                                            )
                                        )
                                        with ui.element("div").classes("w-full p-2 overflow-x-auto"):
                                            ui.html(render_pairwise_matrix_html(active_matrix), sanitize=False)
                                    else:
                                        pw_cells = [
                                            cell
                                            for row_cells in pw_matrix["rows"]
                                            for cell in row_cells
                                            if cell.get("kind") == "cell" and cell.get("delta") is not None
                                        ]
                                        if sig_only:
                                            pw_cells = [c for c in pw_cells if c.get("significant")]
                                        if not pw_cells:
                                            ui.label(
                                                "No statistically significant pairs at α = 0.05."
                                                if sig_only
                                                else "No pairwise comparisons available."
                                            ).classes("text-xs ll-text-subtle p-3").props('data-measure-intrinsic="1"')
                                        else:
                                            with ui.element("div").classes(
                                                "w-full p-2 grid grid-cols-1 xl:grid-cols-2 gap-1"
                                            ).props('data-measure-intrinsic="1"'):
                                                for cell in pw_cells:
                                                    is_sig_c = bool(cell["significant"])
                                                    dir_c = str(cell.get("direction") or "zero")
                                                    bg = "background-color: var(--ll-warning-bg);" if (is_sig_c and dir_c == "pos") else (
                                                        "background-color: var(--ll-accent-bg);" if (is_sig_c and dir_c == "neg") else ""
                                                    )
                                                    p_diff_txt = format_metric_delta(cur_spec.id, float(cell["delta"]))
                                                    p_diff_cls = (
                                                        "ll-pw-delta-pos font-semibold"
                                                        if (is_sig_c and dir_c == "pos")
                                                        else (
                                                            "ll-pw-delta-neg font-semibold"
                                                            if (is_sig_c and dir_c == "neg")
                                                            else "ll-text-muted"
                                                        )
                                                    )
                                                    row_box = ui.row().classes(
                                                        "items-center justify-between gap-2 px-2 py-1 ll-border text-[0.6875rem]"
                                                    ).style(f"border-radius: 2px; {bg}")
                                                    with row_box:
                                                        ui.tooltip(str(cell["tooltip"])).classes("whitespace-pre-line")
                                                        ui.label(
                                                            f"R{cell['row_run']} vs R{cell['col_run']}"
                                                        ).classes("truncate ll-text ll-num font-medium")
                                                        with ui.row().classes("gap-2 shrink-0 ll-num"):
                                                            ui.label(f"Δ {p_diff_txt}").classes(p_diff_cls)
                                                            ui.label(f"p={fmt_p(cell['p_adj'])}").classes(
                                                                (
                                                                    "ll-pw-delta-pos font-semibold"
                                                                    if dir_c == "pos"
                                                                    else "ll-pw-delta-neg font-semibold"
                                                                )
                                                                if is_sig_c
                                                                else "ll-text-subtle"
                                                            )

                                safe_l2_pairwise_body = guard_refreshable(l2_pairwise_body)
                                l2_pairwise_body()

                    # Right Pane: Unified Pooled Pipeline & Telemetry (Zero-Scroll Card)
                    l2_case_cap_ids = [
                        int(cp["id"])
                        for rr in runs
                        for cp in (rr.get("captures") or ())
                        if cp.get("id") is not None
                    ]
                    l2_hwinfo_summary = services.get_hwinfo_summaries_for_captures(l2_case_cap_ids)
                    l2_hw_snaps_map: OrderedDict[str, dict[str, Any]] = OrderedDict()
                    for rr in runs:
                        hws = rr.get("hardware_snapshot")
                        if isinstance(hws, dict) and hws.get("snapshot_hash"):
                            l2_hw_snaps_map.setdefault(str(hws["snapshot_hash"]), hws)
                    l2_hw_snaps = list(l2_hw_snaps_map.values())
                    pooled_hw = cur_data.get("pooled_hw_telemetry")
                    pooled_ft = cur_data.get("pooled_frame_time")
                    pooled_wm = cur_data.get("pooled_gpu_work")
                    env_cf_l2_pre = cur_data.get("env_confounds") if isinstance(cur_data.get("env_confounds"), dict) else None
                    l2_obs_hz = (
                        env_cf_l2_pre.get("dominant_display_refresh_hz")
                        if env_cf_l2_pre
                        else cur_tc.get("tested_refresh_rate_hz")
                    )
                    l2_obs_res = env_cf_l2_pre.get("dominant_display_resolution") if env_cf_l2_pre else None
                    l2_disp_bits = [str(l2_obs_res)] if l2_obs_res else []
                    if l2_obs_hz is not None:
                        l2_disp_bits.append(f"{float(l2_obs_hz):g} Hz")
                    l2_obs_disp_lbl = " @ ".join(l2_disp_bits) if l2_disp_bits else None
                    l2_graphics_api = (
                        (env_cf_l2_pre.get("dominant_graphics_api") if env_cf_l2_pre else None)
                        or ((pooled_ft or {}).get("present_runtime") if isinstance(pooled_ft, dict) else None)
                    )
                    # Prefer first run's raw pm_frametime flags (sync_interval / allows_tearing_pct / dropped_pct) when pooled_ft omits them
                    l2_pm_ft_sample = next(
                        (rr.get("pm_frametime") for rr in runs if isinstance(rr.get("pm_frametime"), dict)),
                        None,
                    )
                    l2_sync_heur = (
                        cur_data.get("pooled_sync_cap")
                        if isinstance(cur_data.get("pooled_sync_cap"), Mapping)
                        else classify_run_sync_and_cap(
                            {
                                **cur_data,
                                "frame_time": pooled_ft,
                                "pm_frametime": l2_pm_ft_sample or {},
                                "hw_telemetry": pooled_hw,
                                "gpu_work_metrics": pooled_wm,
                            },
                            refresh_hz=l2_obs_hz,
                        )
                    )
                    _set_sys_drawer_context(
                        (
                            "L2",
                            cid,
                            len(runs),
                            tuple(sorted(set(l2_case_cap_ids))),
                            tuple(l2_hw_snaps_map.keys()),
                        ),
                        {
                            "level": 2,
                            "title": (
                                f"Case #{cid} · {format_case_short_label(cur_tc)}"
                                if format_case_short_label(cur_tc)
                                else f"Case #{cid}"
                            ),
                            "subtitle": f"{len(runs)} run{'s' if len(runs) != 1 else ''}",
                            "env_confounds": cur_data.get("env_confounds"),
                            "run_environment": None,
                            "hardware_snapshots": l2_hw_snaps,
                            "frame_time": pooled_ft,
                            "hw_telemetry": pooled_hw,
                            "hwinfo_summary": l2_hwinfo_summary,
                            "run_timestamp": None,
                            "graphics_api": l2_graphics_api,
                            "sync_heuristic": l2_sync_heur,
                            "case_meta": cur_tc,
                        },
                    )
                    with ui.element("div").classes("ll-lower-col min-w-0"):
                        with ui.row().classes("w-full items-center justify-between ll-col-head"):
                            ui.label("Pooled Pipeline & Telemetry").classes("ll-section-label")
                            ui.label(
                                "PM + HWiNFO" if l2_hwinfo_summary else "OSLTT + PM / CFX"
                            ).classes("ll-num text-[0.6875rem] ll-text-subtle")

                        with ui.element("div").classes("ll-col-scroll"):
                            _render_bottleneck_banner(cur_data.get("pooled_bottleneck"))
                            _render_observed_telemetry_strip(
                                graphics_api=l2_graphics_api,
                                sync_heuristic=l2_sync_heur,
                                case_meta=cur_tc,
                                observed_display_label=l2_obs_disp_lbl,
                            )
                            pipe_dec = cur_data.get("pooled_pipeline_decomposition")
                            if pipe_dec:
                                pooled_sw = float(pipe_dec["pc_latency_median_ms"])
                                total_med = float(pipe_dec["total_e2e_median_ms"])
                                pooled_hw_oh = float(pipe_dec["peripheral_display_overhead_ms"])
                                sw_pct = float(pipe_dec["sw_pct"])
                                with ui.column().classes("w-full px-3 py-2 ll-border-b gap-1"):
                                    with ui.row().classes("w-full items-center justify-between text-[0.6875rem]"):
                                        ui.label("E2E Pipeline Decomposition (Median)").classes("ll-text-muted")
                                        ui.label(f"{fmt(total_med)} ms Total E2E").classes("ll-num font-semibold ll-text")
                                    with ui.element("div").classes("ll-pipe-bar"):
                                        with ui.element("div").classes("flex items-center justify-center px-1 truncate").style(
                                            f"width: {sw_pct:.1f}%; background: var(--ll-accent); color: {INK_ON_DARK};"
                                        ):
                                            ui.label(f"SW PC: {fmt(pooled_sw, 1)} ms")
                                        if pooled_hw_oh > 0.05:
                                            with ui.element("div").classes("flex items-center justify-center px-1 truncate").style(
                                                f"width: {100.0 - sw_pct:.1f}%; background: var(--ll-warning); color: {INK_ON_WARN};"
                                            ):
                                                ui.label(f"HW: {fmt(pooled_hw_oh, 1)} ms")
                                    if pooled_hw_oh < 0.0 and has_reprojection_warp(cur_tc):
                                        ui.label(f"Frame Warp Savings vs SW PC: {pooled_hw_oh:+.2f} ms").classes(
                                            "ll-num text-[0.6875rem] ll-text-info font-semibold"
                                        )

                            if pooled_hw or pooled_ft or l2_hwinfo_summary:
                                pooled_obj = {
                                    "hw_telemetry": pooled_hw,
                                    "frame_time": pooled_ft,
                                    "gpu_work_metrics": pooled_wm,
                                }
                                _render_telemetry_cells(
                                    _telemetry_cells_from_run(pooled_obj, hwinfo_summary=l2_hwinfo_summary),
                                    tooltips=_telemetry_tooltips_from_run(pooled_obj, hwinfo_summary=l2_hwinfo_summary),
                                    compact=True,
                                )
                            else:
                                ref_run = max(
                                    (r for r in runs if r.get("hw_telemetry") or r.get("frame_time") or r.get("pm_frametime")),
                                    key=lambda r: (bool(r.get("hw_telemetry")), bool(r.get("frame_time")), bool(r.get("pm_frametime"))),
                                    default=None,
                                )
                                if ref_run:
                                    _render_telemetry_cells(
                                        _telemetry_cells_from_run(ref_run, hwinfo_summary=l2_hwinfo_summary),
                                        tooltips=_telemetry_tooltips_from_run(ref_run, hwinfo_summary=l2_hwinfo_summary),
                                        compact=True,
                                    )
                                else:
                                    ui.label("Attach PresentMon or CapFrameX captures to view hardware & frame-time telemetry.").classes(
                                        "text-xs ll-text-subtle p-3"
                                    )

                            env_cf_l2 = cur_data.get("env_confounds")
                            has_l2_sys = bool(
                                (isinstance(env_cf_l2, dict) and int(env_cf_l2.get("observed_run_count") or 0) > 0)
                                or bool(l2_hw_snaps)
                            )
                            _render_telemetry_lower_5050_row(
                                hwinfo_summary=l2_hwinfo_summary,
                                hw_telemetry=pooled_hw,
                                engine_telemetry=cur_data.get("pooled_engine_telemetry"),
                                has_sys_info=has_l2_sys,
                                on_open_sys_drawer=_open_sys_drawer,
                                dark_mode=dark_mode,
                                ui_density=str(pal.get("density") or "comfortable"),
                                compact=False,
                            )

            l2_lower_split()
            safe_l2_pattern = guard_refreshable(l2_header_pattern)
            safe_l2_lower = guard_refreshable(l2_lower_split)

            def _update_l2_in_place() -> bool:
                if getattr(l2_upper_box, "is_deleted", False):
                    return False
                if l2_chart_state["chart"] is not None and getattr(l2_chart_state["chart"], "is_deleted", False):
                    return False
                fresh_tc = wb_data["cases_by_id"].get(cid)
                if not fresh_tc:
                    return False
                if l2_chart_state["mode"] != wb.get("case_chart_mode", "timeline"):
                    return False
                if l2_chart_state["metric"] != str(wb.get("case_display_metric") or "latency"):
                    return False
                cur_eff_focus = "power" if wb.get("case_eff_metric") == "power" else "energy"
                if l2_chart_state["eff_focus"] != cur_eff_focus:
                    return False
                fresh_data, resolved_mode = _fetch_l2_data(l2_chart_state["metric"], cur_eff_focus)
                if resolved_mode != l2_chart_state["metric"]:
                    return False
                if bool(fresh_data.get("has_framerate_data")) != has_fps_data:
                    return False
                if bool(fresh_data.get("has_efficiency_data")) != has_eff_data:
                    return False
                if l2_chart_state["metric"] == "efficiency":
                    fresh_mid = str(fresh_data.get("active_metric_id") or "pm_energy_per_frame_mj")
                    new_eff_opt = build_efficiency_runs_chart(
                        fresh_data["runs"],
                        pal,
                        focus_metric=fresh_mid,
                        sufficiency=(fresh_data.get("run_consistency") or {}).get("sufficiency"),
                    )
                    chart_el = l2_chart_state["chart"]
                    if (chart_el is None) != (new_eff_opt is None):
                        return False
                    if chart_el is not None and new_eff_opt is not None:
                        chart_el.options.clear()
                        chart_el.options.update(new_eff_opt)
                        chart_el.update()
                elif l2_chart_state["metric"] in ("framerate", "frametime"):
                    fresh_rwf = _extract_runs_with_fps(fresh_data["runs"])
                    chart_el = l2_chart_state["chart"]
                    if (chart_el is None) != (not fresh_rwf):
                        return False
                    if chart_el is not None and fresh_rwf:
                        fps_has_tl = any(bool(s) for _, _, s in fresh_rwf)
                        src_lbl_now = (
                            "Present"
                            if (
                                fresh_data.get("aggregate_display_framerate_stats") is None
                                and fresh_data.get("aggregate_present_framerate_stats") is not None
                            )
                            else "Display"
                        )
                        is_ft_now = l2_chart_state["metric"] == "frametime"
                        if l2_chart_state["mode"] == "timeline" and fps_has_tl:
                            fps_pts = sum(
                                len(s) + (len(r["present_frametime_array"]) if r.get("present_frametime_array") is not None else 0)
                                for _, r, s in fresh_rwf
                            )
                            want_renderer = "canvas" if is_ft_now else echart_renderer_for_points(fps_pts)
                            if want_renderer != l2_chart_state["renderer"]:
                                return False
                            ov_prefs = _ensure_overlay_prefs(ui_state)
                            fresh_sel_ids = list(ov_prefs.get("selected_ids") or ())
                            fresh_ov_specs: list[dict[str, Any]] = []
                            if fresh_sel_ids:
                                fresh_layout, _ = compute_l2_runs_layout(fresh_rwf, max_total_points=1800)
                                fresh_caps = [
                                    int(c_id) for seg in fresh_layout for c_id in (seg.get("capture_ids") or ())
                                ]
                                ov_chs, ov_traces, ov_sync_report = load_overlay_traces(
                                    fresh_caps,
                                    fresh_sel_ids,
                                    overlay_smooth_window_ms=float(ov_prefs.get("overlay_smooth_ms", 500)),
                                    sync_mode=str(ov_prefs.get("sync_mode") or "auto"),
                                    manual_offset_s=float(ov_prefs.get("manual_offset_s") or 0.0),
                                )
                                if l2_sync_status_ref.get("label") is not None:
                                    l2_sync_status_ref["label"].set_text(
                                        ov_sync_report.format_status(multi_run=(len(fresh_rwf) > 1))
                                    )
                                if ov_chs:
                                    fresh_ov_specs = build_l2_overlay_series(
                                        fresh_layout,
                                        ov_chs,
                                        ov_traces,
                                        mode="frametime" if is_ft_now else "framerate",
                                        sync_report=ov_sync_report,
                                    )
                            fresh_primary_specs, fresh_strip_specs = partition_overlay_specs(fresh_ov_specs)
                            if bool(fresh_strip_specs) != bool(l2_chart_state.get("strip_active")):
                                return False
                            fresh_y_scale = _get_y_scale_pref(
                                ov_prefs, kind="frametime" if is_ft_now else "framerate"
                            )
                            l2_chart_state["y_scale_ctx"] = {
                                "runs_with_fps": fresh_rwf,
                                "agg_stats": fresh_data.get("aggregate_framerate_stats") or {},
                                "present_agg_stats": fresh_data.get("aggregate_present_framerate_stats"),
                                "source_label": src_lbl_now,
                                "is_ft_mode": is_ft_now,
                                "primary_specs": fresh_primary_specs,
                                "strip_specs": fresh_strip_specs,
                            }
                            new_opt = (
                                build_case_frametime_timeline_option(
                                    fresh_rwf,
                                    fresh_data.get("aggregate_framerate_stats") or {},
                                    pal,
                                    source_label=src_lbl_now,
                                    present_agg_fps=fresh_data.get("aggregate_present_framerate_stats"),
                                    overlay_traces=fresh_primary_specs,
                                    strip_traces=fresh_strip_specs,
                                    y_scale=fresh_y_scale,
                                )
                                if is_ft_now
                                else build_case_framerate_timeline_option(
                                    fresh_rwf,
                                    fresh_data.get("aggregate_framerate_stats") or {},
                                    pal,
                                    source_label=src_lbl_now,
                                    present_agg_fps=fresh_data.get("aggregate_present_framerate_stats"),
                                    fps_window_ms=float(ov_prefs.get("fps_window_ms", 1000)),
                                    show_raw_trace=bool(ov_prefs.get("show_raw_fps", False)),
                                    overlay_traces=fresh_primary_specs,
                                    strip_traces=fresh_strip_specs,
                                    y_scale=fresh_y_scale,
                                )
                            )
                        else:
                            new_opt, new_rids = (
                                build_case_frametime_boxplot_option(
                                    fresh_rwf, pal, source_label=src_lbl_now
                                )
                                if is_ft_now
                                else build_case_framerate_boxplot_option(
                                    fresh_rwf, pal, source_label=src_lbl_now
                                )
                            )
                            l2_chart_state["run_ids_by_idx"] = list(new_rids)
                        chart_el.options.clear()
                        chart_el.options.update(new_opt)
                        chart_el.update()
                elif l2_chart_state["mode"] == "waveforms":
                    wf_h = l2_chart_state.get("wf_handle")
                    if wf_h is None or not any(r.get("has_osltt") for r in fresh_data["runs"]):
                        return False
                    wf_h["reload"]()
                else:
                    fresh_rwv = _extract_runs_with_vals(fresh_data["runs"])
                    chart_el = l2_chart_state["chart"]
                    if l2_chart_state.get("is_live_zero_run") and fresh_rwv:
                        return False
                    if (chart_el is None) != (not fresh_rwv):
                        return False
                    if chart_el is not None and fresh_rwv:
                        if l2_chart_state["mode"] == "timeline":
                            tl_pts = sum(len(v) for _, _, v, _ in fresh_rwv)
                            if echart_renderer_for_points(tl_pts) != l2_chart_state["renderer"]:
                                return False
                            new_opt = build_case_timeline_option(
                                fresh_rwv, fresh_data["aggregate_stats"], pal, pooled_fences=fresh_data.get("pooled_fences")
                            )
                            x_ax_max = new_opt.get("xAxis", {}).get("max")
                            l2_chart_state["live_x_offset"] = (
                                max(0, int(round(float(x_ax_max) + 0.5))) if x_ax_max is not None else 0
                            )
                            y_ax = new_opt.get("yAxis") or {}
                            l2_chart_state["live_y_bounds"] = (
                                (float(y_ax["min"]), float(y_ax["max"]))
                                if (y_ax.get("min") is not None and y_ax.get("max") is not None)
                                else None
                            )
                            if live_badge_row is not None and not getattr(live_badge_row, "is_deleted", False):
                                live_badge_row.set_visibility(False)
                        else:
                            new_opt, new_rids = build_case_boxplot_option(
                                fresh_rwv, pal, pooled_fences=fresh_data.get("pooled_fences")
                            )
                            l2_chart_state["run_ids_by_idx"] = list(new_rids)
                        chart_el.options.clear()
                        chart_el.options.update(new_opt)
                        chart_el.update()

                l2_ctx["tc"] = fresh_tc
                l2_ctx["data"] = fresh_data
                fresh_mid = str(fresh_data.get("active_metric_id") or "osltt_stock_ms")
                l2_ctx["active_metric_id"] = fresh_mid
                l2_ctx["active_spec"] = get_metric_spec(fresh_mid)

                if not getattr(status_sel, "is_deleted", False) and status_sel.value != fresh_tc["status"]:
                    status_sync["flag"] = True
                    try:
                        status_sel.set_value(fresh_tc["status"])
                    finally:
                        status_sync["flag"] = False
                _sync_l2_kpi_rail_in_place(fresh_data)
                safe_l2_pattern()
                safe_l2_lower()
                return True

            def _push_l2_live_plot(live_st: dict[str, Any]) -> None:
                ch = l2_chart_state.get("chart")
                if ch is None or getattr(ch, "is_deleted", False):
                    return
                if wb_client is not None and getattr(wb_client, "is_deleted", False):
                    return
                if not bool(wb.get("live_osltt_plot", True)):
                    return
                shots_now = live_st.get("shots") or []
                tgt_now = live_st.get("target_shots")
                patch = build_live_osltt_series_patch(
                    shots_now,
                    tgt_now,
                    pal=pal,
                    x_offset=int(l2_chart_state.get("live_x_offset") or 0),
                    existing_y_bounds=l2_chart_state.get("live_y_bounds"),
                )
                ch.run_chart_method("setOption", patch)
                if live_badge_lbl is not None and not getattr(live_badge_lbl, "is_deleted", False):
                    live_badge_lbl.set_text(_format_live_badge_text(shots_now, tgt_now))
                if live_badge_row is not None and not getattr(live_badge_row, "is_deleted", False):
                    live_badge_row.set_visibility(bool(live_st.get("active")))

            def _clear_l2_live_plot() -> None:
                ch = l2_chart_state.get("chart")
                if ch is not None and not getattr(ch, "is_deleted", False):
                    if wb_client is None or not getattr(wb_client, "is_deleted", False):
                        ch.run_chart_method("setOption", build_live_osltt_series_patch([], pal=pal))
                if live_badge_row is not None and not getattr(live_badge_row, "is_deleted", False):
                    live_badge_row.set_visibility(False)

            def _hide_l2_live_badge() -> None:
                if live_badge_row is not None and not getattr(live_badge_row, "is_deleted", False):
                    live_badge_row.set_visibility(False)

            def _handle_live_plot_toggle(enabled_now: bool) -> None:
                if not enabled_now:
                    _clear_l2_live_plot()
                    return
                st_now = capture_mgr.get_live_osltt_state(cid)
                if st_now.get("active"):
                    _push_l2_live_plot(st_now)

            live_toggle_cb_ref["fn"] = _handle_live_plot_toggle

            active_l2_ref["cid"] = cid
            active_l2_ref["update"] = _update_l2_in_place
            active_l2_live_ref["cid"] = cid
            active_l2_live_ref["push"] = _push_l2_live_plot
            active_l2_live_ref["clear"] = _clear_l2_live_plot
            active_l2_live_ref["hide_badge"] = _hide_l2_live_badge
            active_l2_live_ref["has_chart"] = (
                l2_chart_state.get("chart") is not None
                and l2_chart_state.get("metric") == "latency"
                and (l2_chart_state.get("mode") == "timeline" or bool(l2_chart_state.get("is_live_zero_run")))
            )
            active_l2_live_ref["metric"] = l2_chart_state.get("metric")
            active_l2_live_ref["mode"] = l2_chart_state.get("mode")

        # =====================================================================
        # LEVEL 3: INDIVIDUAL RUN VIEW (Shot Scatter + Overhead + 30-Sample Grid)
        # =====================================================================
        def _render_level3_run(tc: dict[str, Any], run_id: int) -> None:
            cid = int(tc["id"])
            data = services.list_test_runs(cid, framerate_source="display")
            r = next((x for x in data["runs"] if int(x["id"]) == run_id), None)
            if not r:
                _render_level2_case(tc)
                return

            measurements = r.get("measurements") or []
            lat_src = r.get("latency_source")
            is_hw_lat = (lat_src or {}).get("measurement_class") == "HARDWARE_MEASUREMENT"
            src_sys = "OSLTT" if is_hw_lat else ((lat_src or {}).get("source_system") or "PRESENTMON")
            diag = r.get("diagnostics") or {
                "flags": [],
                "hard_outlier_shot_ids": [],
                "soft_tail_shot_ids": [],
                "within_pooled_iqr_shot_ids": [],
                "outlier_shot_ids": [],
                "outlier_reasons": {},
            }
            iqr_fence = diag.get("upper_fence_ms")
            outlier_reasons: dict[int, str] = {
                int(k): str(v) for k, v in (diag.get("outlier_reasons") or {}).items()
            }
            hard_out_ids = {int(x) for x in (diag.get("hard_outlier_shot_ids") or [])}
            soft_tail_ids = {int(x) for x in (diag.get("soft_tail_shot_ids") or [])}
            within_pooled_ids = {int(x) for x in (diag.get("within_pooled_iqr_shot_ids") or [])}
            active_hard_ids = [
                int(m["sample_row_id"] if m.get("sample_row_id") is not None else m["id"])
                for m in measurements
                if not m.get("is_excluded") and int(m["sample_row_id"] if m.get("sample_row_id") is not None else m["id"]) in hard_out_ids
            ]
            active_soft_ids = [
                int(m["sample_row_id"] if m.get("sample_row_id") is not None else m["id"])
                for m in measurements
                if not m.get("is_excluded") and int(m["sample_row_id"] if m.get("sample_row_id") is not None else m["id"]) in soft_tail_ids
            ]
            hard_cnt = len(active_hard_ids)
            soft_cnt = len(active_soft_ids)
            captures = r.get("captures") or []
            prov_txt = " + ".join(cap["source_system"] for cap in captures) + (" · Shared" if r.get("is_shared") else "")

            async def toggle_sample(sample_row_id: int, new_excluded: bool, label_num: int) -> None:
                m_key = f"sample:{int(sample_row_id)}"
                if m_key in pending_mutations:
                    return
                pending_mutations.add(m_key)
                client = current_client()
                try:
                    await run.io_bound(services.set_sample_excluded, src_sys, int(sample_row_id), bool(new_excluded))
                except Exception as exc:
                    safe_notify(f"Failed to update sample: {exc}", client=client, type="negative")
                    return
                finally:
                    pending_mutations.discard(m_key)
                safe_notify(
                    f"Sample #{label_num} {'excluded' if new_excluded else 're-included'} — stats recalculated",
                    client=client,
                    type="info",
                )
                _notify_case_mutated({cid}, structural=False)

            excl_btn_ref: dict[str, Any] = {"btn": None}

            async def exclude_hard_anomalies() -> None:
                if not active_hard_ids:
                    return
                m_key = f"excl_hard:{int(run_id)}"
                if m_key in pending_mutations:
                    return
                pending_mutations.add(m_key)
                client = current_client()
                btn = excl_btn_ref.get("btn")
                if btn is not None:
                    btn.props("loading")
                    btn.disable()
                try:
                    n = await run.io_bound(services.set_samples_excluded_batch, src_sys, list(active_hard_ids), True)
                except Exception as exc:
                    if btn is not None and not getattr(btn, "is_deleted", False):
                        btn.props(remove="loading")
                        btn.enable()
                    safe_notify(f"Failed to exclude anomalies: {exc}", client=client, type="negative")
                    return
                finally:
                    pending_mutations.discard(m_key)
                safe_notify(
                    f"Excluded {n} hard anomaly sample(s) — stats recalculated",
                    client=client,
                    type="positive",
                )
                _notify_case_mutated({cid}, structural=False)

            # Hidden uploaders for quick attach from Level 3
            run_pickers = _create_run_attach_pickers(
                cid, run_id, r, lambda xid=cid: _notify_case_mutated({xid}, structural=False)
            )

            # Header
            sup_w_l3 = wb_data.get("suppressed_warnings") or set()
            l3_misplaced = (tc.get("misplaced_runs") or {}).get(int(run_id))
            l3_mis_sev = str(l3_misplaced.get("severity") or "") if isinstance(l3_misplaced, dict) else ""
            l3_run_idx = next(
                (int(rs["index"]) for rs in (tc.get("run_summaries") or []) if int(rs["id"]) == int(run_id)),
                None,
            )
            l3_run_lbl = f"Run {l3_run_idx}" if l3_run_idx is not None else f"Run #{run_id}"

            with ui.element("div").classes("ll-detail-header"):
                with ui.row().classes("w-full items-start justify-between gap-2 flex-wrap"):
                    with ui.column().classes("gap-0.5 min-w-0 flex-1"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label(r["title"] or r["file_name"] or f"Run #{run_id}").classes(
                                "ll-num text-[0.8125rem] font-semibold ll-text truncate"
                            ).tooltip(r["file_name"] or r["title"])
                            latency_source_pill(lat_src)
                            _render_pattern_badge(r.get("pattern"), suppressed_warnings=sup_w_l3)
                            if prov_txt:
                                ui.label(prov_txt).classes("text-[0.6875rem] ll-text-muted")
                            if r.get("game_pid") is not None:
                                proc_txt = f"{r.get('game_exe') or 'Game'} · PID {r['game_pid']}"
                                if r.get("game_start_time_str"):
                                    proc_txt += f" · {r['game_start_time_str']}"
                                ui.label(proc_txt).classes("ll-badge ll-badge-neutral ll-num")
                            r_sw3 = r.get("session_warning") or {}
                            if "same_session" not in sup_w_l3 and r_sw3.get("same_case_duplicate"):
                                sd3 = r_sw3["same_case_duplicate"]
                                with ui.row().classes("ll-badge ll-badge-warn ll-num items-center gap-1").tooltip(
                                    str(sd3.get("tooltip") or "")
                                ):
                                    ui.icon("warning_amber", size="12px")
                                    ui.label(f"Same Session (PID {sd3.get('game_pid')})")
                            if "same_session" not in sup_w_l3 and r_sw3.get("cross_case_duplicate"):
                                cd3 = r_sw3["cross_case_duplicate"]
                                with ui.row().classes("ll-badge ll-badge-warn items-center gap-1").tooltip(
                                    str(cd3.get("tooltip") or "")
                                ):
                                    ui.icon("warning_amber", size="12px")
                                    ui.label("Shared Launch")
                            l3_pso_badge = format_saved_pso_badge(r.get("pso_analysis")) if isinstance(r.get("pso_analysis"), dict) else None
                            if l3_pso_badge is not None:
                                if l3_pso_badge["severity"] == "stall" and "pso_stalls" not in sup_w_l3:
                                    with ui.row().classes("ll-badge ll-badge-warn ll-num items-center gap-1").tooltip(
                                        l3_pso_badge["tooltip"]
                                    ):
                                        ui.icon("bolt", size="12px")
                                        ui.label(l3_pso_badge["label"])
                                elif l3_pso_badge["severity"] == "warmup":
                                    with ui.row().classes("ll-badge ll-badge-info ll-num items-center gap-1").tooltip(
                                        l3_pso_badge["tooltip"]
                                    ):
                                        ui.icon("info", size="12px")
                                        ui.label(l3_pso_badge["label"])
                            if "sensor_anomalies" not in sup_w_l3:
                                for flag in diag.get("flags", []):
                                    if "pso stall" in flag.lower():
                                        continue
                                    is_hard_flag = "hard anomal" in flag.lower()
                                    b_cls = "ll-badge ll-badge-danger" if is_hard_flag else "ll-badge ll-badge-warn"
                                    with ui.row().classes(f"{b_cls} items-center gap-1"):
                                        ui.icon("flag", size="12px")
                                        ui.label(flag)
                            if l3_mis_sev == "metric_outlier" and "metric_outlier" not in sup_w_l3:
                                out3_tip = "\n".join(str(x) for x in (l3_misplaced.get("reasons") or ()))
                                with ui.row().classes("ll-badge ll-badge-neutral items-center gap-1").tooltip(
                                    out3_tip or "Performance outlier (environment matches current case)"
                                ):
                                    ui.icon("query_stats", size="12px")
                                    ui.label("Metric outlier")

                        l3_note_prev = format_run_note_preview(r.get("note"))
                        l3_identity = build_case_identity_display(
                            tc,
                            wb_data["cases"],
                            include_preset_in_title=True,
                            setting_defs=wb_data["ref_data"].get("application_setting_defs"),
                            ref_data=wb_data["ref_data"],
                            dark_mode=dark_mode,
                        )
                        l3_sub_bits = [
                            p for p in (l3_identity.get("preset"), l3_identity.get("distinguisher")) if p
                        ]
                        l3_case_sub = " · ".join(l3_sub_bits) or format_case_short_label(tc)
                        with ui.row().classes("items-center gap-1.5 text-[0.72rem] ll-num ll-text-muted flex-wrap"):
                            ui.label(
                                f"Case #{cid} ({l3_case_sub}) · Geomean"
                                if l3_case_sub
                                else f"Case #{cid} · Geomean"
                            )
                            ui.label(f"{fmt(r['stats']['geomean'])} ms").classes("ll-text font-semibold")
                            ui.label(f"· Median {fmt(r['stats']['median'])} ms · SD ±{fmt(r['stats']['stddev'])} · Hard:")
                            ui.label(str(hard_cnt)).classes(
                                "font-semibold " + ("ll-text-danger" if hard_cnt > 0 else "ll-text-positive")
                            )
                            ui.label("· Soft tails:")
                            ui.label(str(soft_cnt)).classes(
                                "font-semibold " + ("ll-text-warning" if soft_cnt > 0 else "ll-text-subtle")
                            )
                            if not l3_note_prev["has_note"]:
                                ui.button(
                                    "+ Add note",
                                    color=None,
                                    on_click=lambda xcid=cid, xrid=run_id, xlbl=l3_run_lbl: open_run_note_dialog(
                                        xcid, xrid, run_label=xlbl, current_note=None
                                    ),
                                ).props("flat dense no-caps size=xs").classes(
                                    "ll-btn-ghost text-[0.6875rem] px-1.5 py-0 min-h-0"
                                ).tooltip("Add a post-hoc note or comment to this run")

                        if l3_note_prev["has_note"]:
                            with ui.element("div").classes("ll-run-note-callout w-full max-w-2xl"):
                                ui.icon("notes", size="14px").classes("ll-text-accent shrink-0 mt-0.5")
                                ui.label(l3_note_prev["tooltip"]).classes(
                                    "whitespace-pre-line break-words flex-1 min-w-0 ll-text-muted"
                                )
                                ui.button(
                                    icon="edit",
                                    color=None,
                                    on_click=lambda xcid=cid, xrid=run_id, xlbl=l3_run_lbl, xnote=r.get("note"): open_run_note_dialog(
                                        xcid, xrid, run_label=xlbl, current_note=xnote
                                    ),
                                ).props("flat round dense size=xs").classes(
                                    "ll-btn-ghost shrink-0"
                                ).tooltip("Edit run note")

                    with ui.row().classes("items-center gap-1.5 shrink-0 flex-wrap"):
                        r_fps_samples = list(r.get("framerate_samples") or [])
                        r_fps_stats = r.get("framerate_stats") or {}
                        run_has_fps = bool(r_fps_samples or r.get("frametime_array") is not None)
                        raw_l3_mode = str(wb.get("case_display_metric") or "latency")
                        run_display_metric = (
                            raw_l3_mode
                            if (raw_l3_mode in ("framerate", "frametime") and run_has_fps)
                            else "latency"
                        )
                        l3_overlay_prefs = _ensure_overlay_prefs(ui_state)
                        l3_cap_ids = [int(c["id"]) for c in captures if c.get("id") is not None]
                        l3_sync_status_ref: dict[str, Any] = {"label": None}

                        if run_has_fps:
                            def set_run_display_metric(metric_val: str) -> None:
                                if wb.get("case_display_metric") != metric_val:
                                    wb["case_display_metric"] = metric_val
                                    _refresh_detail_safe()

                            segmented_toggle(
                                [
                                    ("latency", "Latency", "timer"),
                                    ("framerate", "Framerate", "speed"),
                                    ("frametime", "Frametime", "av_timer"),
                                ],
                                run_display_metric,
                                set_run_display_metric,
                            )

                            if run_display_metric in ("framerate", "frametime"):
                                l3_avail_overlays = discover_available_overlays(l3_cap_ids)
                                l3_y_scale_hook: dict[str, Callable[[], None] | None] = {"apply": None}
                                l3_pso_stalls_list = (
                                    list((r.get("pso_analysis") or {}).get("stall_details") or ())
                                    if isinstance(r.get("pso_analysis"), dict)
                                    else []
                                )
                                _render_overlays_menu_button(
                                    l3_overlay_prefs,
                                    l3_avail_overlays,
                                    is_fps_view=(run_display_metric == "framerate"),
                                    on_changed=_refresh_detail_safe,
                                    sync_status_ref=l3_sync_status_ref,
                                    pso_stall_count=len(l3_pso_stalls_list),
                                )
                                _render_y_axis_menu_button(
                                    l3_overlay_prefs,
                                    kind=run_display_metric,
                                    on_changed=lambda: (
                                        l3_y_scale_hook["apply"]()
                                        if callable(l3_y_scale_hook.get("apply"))
                                        else _refresh_detail_safe()
                                    ),
                                )

                        run_chart_mode = wb.get("run_chart_mode", "scatter")
                        if not r.get("has_osltt") or run_display_metric in ("framerate", "frametime"):
                            run_chart_mode = "scatter"

                        if r.get("has_osltt") and run_display_metric == "latency":
                            def set_run_chart_mode(mode: str) -> None:
                                if wb.get("run_chart_mode") != mode:
                                    wb["run_chart_mode"] = mode
                                    _refresh_detail_safe()

                            segmented_toggle(
                                [
                                    ("waveforms", "Waveforms", "waves"),
                                    ("scatter", "Shot Scatter", "scatter_plot"),
                                ],
                                run_chart_mode,
                                set_run_chart_mode,
                            )

                        if on_add_to_compare is not None:
                            ui.button(
                                icon="compare_arrows",
                                color=None,
                                on_click=lambda xrid=run_id: on_add_to_compare(
                                    kind="run",
                                    item_id=xrid,
                                    label=_compare_run_label(tc, str(r["title"] or f"Run #{xrid}")),
                                    case_meta=tc,
                                    sublabel=f"{r['stats']['count']} valid" + (" · WF" if r.get("has_waveforms") else ""),
                                    project_name=str(wb_data["proj"].get("name") or ""),
                                    jump=False,
                                ),
                            ).props("flat round dense size=sm").classes("ll-btn-ghost").tooltip(
                                "Add this Run to Compare tray"
                            )

                        ui.button(
                            "Move…",
                            icon="drive_file_move",
                            color=None,
                            on_click=lambda: open_move_run_dialog(
                                cid,
                                run_id,
                                run_label=l3_run_lbl,
                                misplaced=l3_misplaced,
                            ),
                        ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5").tooltip(
                            "Move this run to another case in the project"
                        )

                        l3_discard_btn = ui.button(
                            "Discard & Re-arm",
                            color=None,
                        ).props("dense no-caps").classes("ll-btn-danger-soft text-xs px-2.5")
                        l3_discard_btn.on_click(
                            lambda _e, b=l3_discard_btn: discard_run(cid, run_id, rearm=True, btn=b)
                        )

                        excl_btn = ui.button(
                            f"Exclude Hard Anomalies ({hard_cnt})",
                            color=None,
                            on_click=exclude_hard_anomalies,
                        ).props("dense no-caps").classes("ll-btn-warn text-xs px-2.5").tooltip(
                            "Bulk-excludes only hard anomalies (<3.0 ms false triggers or >3× IQR); "
                            "soft 1.5× IQR tails are never bulk-excluded."
                        )
                        excl_btn_ref["btn"] = excl_btn
                        if hard_cnt == 0:
                            excl_btn.disable()

                        with ui.button(icon="more_vert", color=None).props("flat round dense size=sm").classes(
                            "ll-btn-ghost"
                        ).tooltip("Attach files"):
                            with ui.menu():
                                _render_run_attach_menu_items(run_pickers, r, short_labels=False)

                        ui.button(
                            f"Back to Case #{cid}",
                            icon="arrow_back",
                            color=None,
                            on_click=lambda: select_level2(cid),
                        ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2")

                if (
                    l3_mis_sev == "misplaced_likely"
                    and "misplaced_run" not in sup_w_l3
                    and l3_misplaced.get("suggested_case_id") is not None
                ):
                    sug_cid_l3 = int(l3_misplaced["suggested_case_id"])
                    sug_lbl_l3 = str(l3_misplaced.get("suggested_case_label") or f"#{sug_cid_l3}")
                    rsn_txt_l3 = " · ".join(str(x) for x in (l3_misplaced.get("reasons") or ())[:3])
                    with ui.row().classes(
                        "w-full ll-callout ll-callout-warn items-center justify-between gap-2 mt-1.5 py-1.5 px-2.5 flex-wrap"
                    ):
                        with ui.row().classes("items-center gap-1.5 min-w-0 flex-1"):
                            ui.icon("swap_horiz", size="16px").classes("ll-text-warning shrink-0")
                            with ui.column().classes("gap-0 min-w-0"):
                                ui.label(f"Possible misplaced run — matches {sug_lbl_l3}").classes(
                                    "text-xs font-semibold ll-text-warning leading-tight"
                                )
                                if rsn_txt_l3:
                                    ui.label(rsn_txt_l3).classes("text-[0.6875rem] ll-text-muted leading-snug")
                        with ui.row().classes("items-center gap-1.5 shrink-0 flex-nowrap"):
                            ui.button(
                                f"Move → #{sug_cid_l3}",
                                icon="drive_file_move",
                                color=None,
                                on_click=lambda _e, xrid=run_id, xsug=sug_cid_l3: move_run_to_case(xrid, xsug),
                            ).props("dense no-caps").classes("ll-btn-warn text-xs px-2.5").tooltip(
                                f"Move immediately to {sug_lbl_l3} (reversible via Undo toast)"
                            )
                            ui.button(
                                "Choose Case…",
                                color=None,
                                on_click=lambda: open_move_run_dialog(
                                    cid,
                                    run_id,
                                    run_label=l3_run_lbl,
                                    misplaced=l3_misplaced,
                                ),
                            ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2")

            # Upper ECharts Pane (~46%): Inline Waveforms OR Framerate Over Time OR Shot-by-Shot Scatter
            l3_wf_handle: dict[str, Any] | None = None
            l3_sel_refresh_ref: dict[str, Callable[[], None] | None] = {"fn": None}
            l3_upper_box = ui.element("div").classes("ll-upper-chart").style("flex: 0 0 46%;")
            with l3_upper_box:
                if run_display_metric in ("framerate", "frametime") and run_has_fps:
                    l3_sel_ids = list(l3_overlay_prefs.get("selected_ids") or ())
                    l3_ov_specs: list[dict[str, Any]] = []
                    if l3_sel_ids and l3_cap_ids:
                        ft_el_arr = r.get("frametime_elapsed_s")
                        l3_run_dur_s: float | None = None
                        if ft_el_arr is not None and len(ft_el_arr) > 0:
                            l3_run_dur_s = float(ft_el_arr[-1])
                        elif r_fps_samples and r_fps_samples[-1].get("timestamp_s") is not None:
                            l3_run_dur_s = float(r_fps_samples[-1]["timestamp_s"])
                        ov_chs, ov_traces, ov_sync_report = load_overlay_traces(
                            l3_cap_ids,
                            l3_sel_ids,
                            overlay_smooth_window_ms=float(l3_overlay_prefs.get("overlay_smooth_ms", 500)),
                            sync_mode=str(l3_overlay_prefs.get("sync_mode") or "auto"),
                            manual_offset_s=float(l3_overlay_prefs.get("manual_offset_s") or 0.0),
                        )
                        if l3_sync_status_ref.get("label") is not None:
                            l3_sync_status_ref["label"].set_text(ov_sync_report.format_status(multi_run=False))
                        if ov_chs:
                            l3_ov_specs = build_l3_overlay_series(
                                l3_cap_ids,
                                ov_chs,
                                ov_traces,
                                mode=run_display_metric,
                                sync_report=ov_sync_report,
                                run_duration_s=l3_run_dur_s,
                            )
                    l3_primary_specs, l3_strip_specs = partition_overlay_specs(l3_ov_specs)
                    if l3_strip_specs:
                        l3_upper_box.style("flex: 0 0 56%; min-height: 310px;")

                    def _build_l3_tl_opt() -> dict[str, Any]:
                        cur_l3_ov = _ensure_overlay_prefs(ui_state)
                        ys_l3 = _get_y_scale_pref(cur_l3_ov, kind=run_display_metric)
                        has_both_l3 = (
                            r.get("display_frametime_array") is not None
                            and r.get("present_frametime_array") is not None
                        )
                        l3_src_lbl = (
                            "Present"
                            if (
                                r.get("display_frametime_array") is None
                                and r.get("present_frametime_array") is not None
                            )
                            else "Display"
                        )
                        pres_ft_l3 = r.get("present_frametime_array") if has_both_l3 else None
                        pres_el_l3 = r.get("present_frametime_elapsed_s") if has_both_l3 else None
                        pres_st_l3 = r.get("present_framerate_stats") if has_both_l3 else None
                        if run_display_metric == "frametime":
                            l3_pso_markers = (
                                list((r.get("pso_analysis") or {}).get("stall_details") or ())
                                if (
                                    isinstance(r.get("pso_analysis"), dict)
                                    and bool(cur_l3_ov.get("show_pso_stalls", True))
                                )
                                else None
                            )
                            return build_run_frametime_option(
                                r_fps_samples,
                                r_fps_stats,
                                pal,
                                source_label=l3_src_lbl,
                                frametime_array=r.get("frametime_array"),
                                frametime_elapsed_s=r.get("frametime_elapsed_s"),
                                present_frametime_array=pres_ft_l3,
                                present_frametime_elapsed_s=pres_el_l3,
                                present_fps_stats=pres_st_l3,
                                overlay_traces=l3_primary_specs,
                                strip_traces=l3_strip_specs,
                                y_scale=ys_l3,
                                pso_stall_markers=l3_pso_markers,
                            )
                        return build_run_framerate_scatter_option(
                            r_fps_samples,
                            r_fps_stats,
                            pal,
                            source_label=l3_src_lbl,
                            frametime_array=r.get("frametime_array"),
                            frametime_elapsed_s=r.get("frametime_elapsed_s"),
                            present_frametime_array=pres_ft_l3,
                            present_frametime_elapsed_s=pres_el_l3,
                            present_fps_stats=pres_st_l3,
                            fps_window_ms=float(cur_l3_ov.get("fps_window_ms", 1000)),
                            show_raw_trace=bool(cur_l3_ov.get("show_raw_fps", False)),
                            overlay_traces=l3_primary_specs,
                            strip_traces=l3_strip_specs,
                            y_scale=ys_l3,
                        )

                    l3_chart_opt = _build_l3_tl_opt()
                    l3_pts = len(r_fps_samples) + (
                        len(r["present_frametime_array"]) if r.get("present_frametime_array") is not None else 0
                    )
                    l3_renderer = "canvas" if run_display_metric == "frametime" else echart_renderer_for_points(l3_pts)
                    l3_chart_el = ui.echart(
                        l3_chart_opt,
                        renderer=l3_renderer,
                    ).classes("ll-echart-box")

                    def _apply_l3_y_scale_in_place() -> None:
                        new_l3_opt = _build_l3_tl_opt()
                        l3_chart_el.options.clear()
                        l3_chart_el.options.update(new_l3_opt)
                        l3_chart_el.update()

                    l3_y_scale_hook["apply"] = _apply_l3_y_scale_in_place
                elif r.get("has_osltt") and run_chart_mode == "waveforms":
                    l3_wf_handle = render_run_waveform_pane(
                        run_id,
                        cid,
                        dark_mode=dark_mode,
                        ui_density=str(pal.get("density") or "comfortable"),
                        on_mutated=lambda: _notify_case_mutated({cid}, structural=False),
                        on_selection_changed=lambda _sid: (
                            l3_sel_refresh_ref["fn"]() if callable(l3_sel_refresh_ref.get("fn")) else None
                        ),
                    )
                elif not measurements:
                    with ui.column().classes("w-full h-full items-center justify-center"):
                        ui.label("No latency samples in this run.").classes("text-xs ll-text-muted")
                else:
                    scatter_opt = build_run_scatter_option(
                        measurements,
                        r["stats"],
                        diag,
                        pal,
                        is_hw_lat=is_hw_lat,
                        hard_out_ids=hard_out_ids,
                        soft_tail_ids=soft_tail_ids,
                        within_pooled_ids=within_pooled_ids,
                        outlier_reasons=outlier_reasons,
                    )

                    async def on_dot_click(e: Any) -> None:
                        if isinstance(e.data, dict) and e.data.get("sampleRowId") is not None:
                            await toggle_sample(
                                int(e.data["sampleRowId"]),
                                not bool(e.data.get("isExcluded")),
                                int(e.data.get("sampleIndex", 0)),
                            )

                    ui.echart(
                        scatter_opt,
                        on_point_click=on_dot_click,
                        renderer=echart_renderer_for_points(len(measurements)),
                    ).classes("ll-echart-box")

            # Lower 2-Column Split (~54%): Left Derived Overhead & Telemetry (45%) + Right Samples Grid (55%)
            with ui.element("div").classes("ll-lower-split"):
                # Left 45%: Derived Overhead + 3-col Hardware Telemetry
                with ui.element("div").classes("ll-lower-col ll-lower-col-left").style("flex: 0 0 45%;"):
                    with ui.row().classes("w-full items-center justify-between ll-col-head"):
                        ui.label("Derived Overhead & Hardware Telemetry").classes("ll-section-label")

                    if r.get("peripheral_display_overhead_ms") is not None and r.get("pc_latency_stats"):
                        pc_med = float(r["pc_latency_stats"]["median"])
                        oh = float(r["peripheral_display_overhead_ms"])
                        has_warp = has_reprojection_warp(tc)
                        with ui.column().classes("w-full ll-callout ll-callout-ok ll-border-b gap-0.5 ll-num text-[0.72rem] shrink-0"):
                            ui.label(f"OSLTT E2E Med: {fmt(r['stats']['median'])} ms").classes("ll-text font-semibold")
                            ui.label(f"{r.get('pc_latency_source') or 'PC Latency'} Med: {fmt(pc_med)} ms").classes("ll-text-info")
                            if oh < 0.0 and has_warp:
                                ui.label(f"Frame Warp Savings vs SW PC: {oh:+.2f} ms").classes("ll-text-info font-semibold")
                            elif oh < 0.0:
                                ui.label(f"E2E vs SW PC Delta: {oh:+.2f} ms").classes("ll-text-warning font-semibold")
                            else:
                                ui.label(f"Derived Peripheral + Display Overhead: {fmt(oh)} ms").classes("ll-text-warning font-semibold")

                    l3_hwinfo_summary = services.get_hwinfo_summaries_for_captures(l3_cap_ids)
                    l3_hw_snap = r.get("hardware_snapshot") if isinstance(r.get("hardware_snapshot"), dict) else None
                    l3_run_env = r.get("run_environment") if isinstance(r.get("run_environment"), dict) else {}
                    l3_ft = r.get("frame_time") or r.get("pm_frametime")
                    l3_obs_hz = l3_run_env.get("display_refresh_hz") or tc.get("tested_refresh_rate_hz")
                    l3_obs_res = l3_run_env.get("display_resolution")
                    l3_disp_bits = [str(l3_obs_res)] if l3_obs_res else []
                    if l3_obs_hz is not None:
                        l3_disp_bits.append(f"{float(l3_obs_hz):g} Hz")
                    l3_obs_disp_lbl = " @ ".join(l3_disp_bits) if l3_disp_bits else None
                    l3_graphics_api = (
                        l3_run_env.get("graphics_api")
                        or ((l3_ft or {}).get("present_runtime") if isinstance(l3_ft, dict) else None)
                    )
                    l3_sync_heur = (
                        r.get("sync_cap")
                        if isinstance(r.get("sync_cap"), Mapping)
                        else classify_run_sync_and_cap(r, refresh_hz=l3_obs_hz)
                    )
                    _set_sys_drawer_context(
                        ("L3", run_id, tuple(sorted(set(l3_cap_ids))), r.get("hw_snapshot_hash") or ""),
                        {
                            "level": 3,
                            "title": str(r.get("title") or f"Run #{run_id}"),
                            "subtitle": f"Case #{cid} · {fg_title(tc)}",
                            "env_confounds": None,
                            "run_environment": r.get("run_environment"),
                            "hardware_snapshots": [l3_hw_snap] if l3_hw_snap else [],
                            "frame_time": l3_ft,
                            "hw_telemetry": r.get("hw_telemetry"),
                            "hwinfo_summary": l3_hwinfo_summary,
                            "run_timestamp": r.get("run_timestamp"),
                            "graphics_api": l3_graphics_api,
                            "sync_heuristic": l3_sync_heur,
                            "case_meta": tc,
                        },
                    )
                    with ui.element("div").classes("ll-col-scroll"):
                        _render_bottleneck_banner(r.get("bottleneck"))
                        _render_observed_telemetry_strip(
                            graphics_api=l3_graphics_api,
                            sync_heuristic=l3_sync_heur,
                            case_meta=tc,
                            observed_display_label=l3_obs_disp_lbl,
                        )
                        if r.get("note"):
                            ui.label(f"Note: {r['note']}").classes("text-xs ll-text-muted px-3 py-1.5 ll-divider-b")
                        cells = _telemetry_cells_from_run(r, hwinfo_summary=l3_hwinfo_summary)
                        if cells:
                            _render_telemetry_cells(
                                cells,
                                tooltips=_telemetry_tooltips_from_run(r, hwinfo_summary=l3_hwinfo_summary),
                                compact=True,
                            )
                        elif not r.get("sc_telemetry") and not l3_hwinfo_summary:
                            ui.label("No companion PresentMon / CapFrameX telemetry attached to this run.").classes(
                                "text-xs ll-text-subtle p-3"
                            )
                        _render_telemetry_lower_5050_row(
                            hwinfo_summary=l3_hwinfo_summary,
                            hw_telemetry=r.get("hw_telemetry"),
                            sc_run_meta=r.get("sc_telemetry") if isinstance(r.get("sc_telemetry"), dict) else None,
                            sc_run_id=run_id,
                            has_sys_info=bool(r.get("run_environment") or l3_hw_snap),
                            on_open_sys_drawer=_open_sys_drawer,
                            dark_mode=dark_mode,
                            ui_density=str(pal.get("density") or "comfortable"),
                            compact=True,
                        )

                # Right 55%: Dense Scrollable Samples Table
                incl_n = int(r["stats"]["count"])
                excl_n = max(0, len(measurements) - incl_n)
                with ui.element("div").classes("ll-lower-col").style("flex: 1;"):
                    with ui.row().classes("w-full items-center justify-between ll-col-head gap-2"):
                        ui.label(f"Samples ({incl_n} included · {excl_n} excluded)").classes("ll-section-label")
                        hint_txt = (
                            "Click row to highlight waveform trace · checkbox to exclude"
                            if l3_wf_handle is not None
                            else "Click dot on chart or checkbox to toggle"
                        )
                        ui.label(hint_txt).classes("text-[0.6875rem] ll-text-subtle")

                    with ui.element("div").classes("ll-col-scroll"):
                        if len(measurements) > _MAX_INLINE_SAMPLES:
                            with ui.column().classes("p-3 gap-1.5 text-xs ll-text-muted ll-num"):
                                ui.label(
                                    f"High-frequency {src_sys} trace ({len(measurements):,} samples): "
                                    f"Min {fmt(r['stats']['min'])} · Med {fmt(r['stats']['median'])} · "
                                    f"P95 {fmt(r['stats']['p95'])} · Max {fmt(r['stats']['max'])} ms"
                                )
                                ui.label(
                                    f"Inline per-sample checkboxes are enabled for captures with ≤ {_MAX_INLINE_SAMPLES} samples. "
                                    "You can still click individual dots on the chart above or use 'Exclude Hard Anomalies'."
                                ).classes("text-[0.6875rem] ll-text-subtle")
                        else:
                            show_wf_col = bool(is_hw_lat and r.get("has_waveforms"))

                            @ui.refreshable
                            def l3_samples_rows() -> None:
                                sel_wf_sid = (
                                    l3_wf_handle["get_selected_shot_id"]() if l3_wf_handle is not None else None
                                )
                                with ui.row().classes(
                                    "w-full ll-table-head px-2.5 py-1.5 items-center flex-nowrap gap-2 sticky top-0 z-10"
                                ):
                                    ui.label("#").classes("w-10 shrink-0")
                                    if is_hw_lat:
                                        ui.label("Click").classes("w-14 text-right shrink-0")
                                        ui.label("Proc").classes("w-14 text-right shrink-0")
                                        ui.label("Display").classes("w-16 text-right shrink-0")
                                    else:
                                        ui.label("Time (s)").classes("w-20 text-right shrink-0")
                                    ui.label("Total (ms)").classes("w-20 text-right shrink-0")
                                    if show_wf_col:
                                        ui.label("Centroid").classes("w-16 text-right shrink-0").tooltip(
                                            "Integrated effective response time (ms)"
                                        )
                                    ui.label("Flag").classes("flex-1 min-w-0")
                                    ui.label("Exclude").classes("w-14 text-right shrink-0")

                                for m in measurements:
                                    s_rid = int(m["sample_row_id"] if m.get("sample_row_id") is not None else m["id"])
                                    is_excl = bool(m.get("is_excluded"))
                                    is_hard = (not is_excl) and (s_rid in hard_out_ids)
                                    is_soft = (not is_excl) and (not is_hard) and (s_rid in soft_tail_ids)
                                    is_within_pooled = (
                                        (not is_excl) and (not is_hard) and (not is_soft) and (s_rid in within_pooled_ids)
                                    )
                                    is_wf_sel = sel_wf_sid is not None and int(sel_wf_sid) == s_rid
                                    row_cls = "w-full ll-flat-row items-center px-2.5 py-1 flex-nowrap gap-2 text-xs ll-num"
                                    if l3_wf_handle is not None:
                                        row_cls += " cursor-pointer"
                                    if is_excl:
                                        row_cls += " ll-flat-row--excluded"
                                    elif is_hard:
                                        row_cls += " ll-flat-row--hard-outlier"
                                    elif is_soft:
                                        row_cls += " ll-flat-row--outlier"
                                    sel_style = (
                                        "background-color: var(--ll-selected); border-left: 2px solid var(--ll-accent);"
                                        if is_wf_sel
                                        else ""
                                    )

                                    row_el = ui.row().classes(row_cls).style(sel_style)
                                    if l3_wf_handle is not None:
                                        row_el.on(
                                            "click",
                                            lambda _e, target_id=s_rid, h=l3_wf_handle: h["select_shot"](target_id),
                                        )
                                    with row_el:
                                        ui.label(f"#{m['sample_index']}" if is_hw_lat else f"F{m['sample_index']}").classes(
                                            "w-10 shrink-0 ll-text-subtle"
                                        )
                                        if is_hw_lat:
                                            ui.label(fmt(m.get("click_time_ms"), 3)).classes("w-14 text-right shrink-0 ll-text-muted")
                                            ui.label(fmt(m.get("processing_latency_ms"), 3)).classes("w-14 text-right shrink-0 ll-text-subtle")
                                            ui.label(fmt(m.get("display_latency_ms"), 3)).classes("w-16 text-right shrink-0 ll-text")
                                        else:
                                            ts_txt = f"{fmt(m.get('timestamp_s'), 2)}s" if m.get("timestamp_s") is not None else "—"
                                            ui.label(ts_txt).classes("w-20 text-right shrink-0 ll-text-muted")

                                        tot_cls = (
                                            "ll-text-danger"
                                            if is_hard
                                            else ("ll-text-warning" if is_soft else ("ll-text-positive" if is_hw_lat else "ll-text-info"))
                                        )
                                        ui.label(fmt(m["latency_ms"], 3)).classes(f"w-20 text-right shrink-0 font-semibold {tot_cls}")
                                        if show_wf_col:
                                            cent_v = m.get("t_centroid_ms")
                                            t50_v = m.get("t50_ms")
                                            steps_n = int(m.get("interp_step_count") or 0)
                                            wf_cell_v = cent_v if cent_v is not None else t50_v
                                            wf_tip_s = (
                                                f"Centroid: {fmt(cent_v, 2)} ms · t50: {fmt(t50_v, 2)} ms · "
                                                f"t90: {fmt(m.get('t90_ms'), 2)} ms · Steps: {steps_n}"
                                            )
                                            ui.label(fmt(wf_cell_v, 2) if wf_cell_v is not None else "—").classes(
                                                "w-16 text-right shrink-0 "
                                                + ("ll-text-warning font-semibold" if m.get("waveform_flags") else "ll-text-info")
                                            ).tooltip(wf_tip_s)

                                        with ui.row().classes("flex-1 min-w-0 items-center gap-1 flex-wrap"):
                                            if is_excl:
                                                ui.label("EXCLUDED").classes("ll-badge ll-badge-neutral")
                                            elif is_hard:
                                                reason_txt = outlier_reasons.get(s_rid) or "Hard anomaly (<3.0 ms or >3× IQR)"
                                                ui.label("HARD ANOMALY").classes("ll-badge ll-badge-danger").tooltip(reason_txt)
                                            elif is_soft:
                                                reason_txt = outlier_reasons.get(s_rid) or (
                                                    f"Soft tail outside 1.5× IQR ({fmt(iqr_fence)} ms)" if iqr_fence else "Soft tail (1.5× IQR)"
                                                )
                                                ui.label("SOFT TAIL").classes("ll-badge ll-badge-warn").tooltip(reason_txt)
                                            elif is_within_pooled:
                                                reason_txt = outlier_reasons.get(s_rid) or "Within pooled case IQR"
                                                ui.label("WITHIN POOLED IQR").classes("ll-badge ll-badge-neutral").tooltip(reason_txt)
                                            elif not m.get("waveform_flags"):
                                                ui.label("OK").classes("text-xs ll-text-subtle")
                                            if show_wf_col and m.get("waveform_flags"):
                                                render_waveform_flag_pills(m.get("waveform_flags"), compact=True)

                                        with ui.row().classes("w-14 justify-end shrink-0").on("click.stop", lambda: None):
                                            ui.checkbox(
                                                value=is_excl,
                                                on_change=lambda e, xrid=s_rid, sidx=int(m["sample_index"]): toggle_sample(
                                                    xrid, bool(e.value), sidx
                                                ),
                                            ).props("dense")

                            l3_samples_rows()
                            l3_sel_refresh_ref["fn"] = guard_refreshable(l3_samples_rows)

        @ui.refreshable
        def sys_sensors_drawer() -> None:
            ctx = sys_drawer_state.get("ctx")
            if not isinstance(ctx, dict):
                return
            is_open = bool(sys_drawer_state.get("open", False))
            hw_sum = ctx.get("hwinfo_summary") if isinstance(ctx.get("hwinfo_summary"), dict) else None
            sensor_cnt = len(hw_sum.get("sensors") or ()) if hw_sum else 0

            # Slim CapFrameX-style vertical right-edge handle (always accessible on L2 & L3)
            if not is_open:
                tab_txt = f"SYSTEM & SENSORS ({sensor_cnt})" if sensor_cnt > 0 else "SYSTEM & SENSORS"
                with ui.element("div").classes("ll-sys-edge-tab").on("click", _toggle_sys_drawer).tooltip(
                    "Open System Information & full HWiNFO Sensors sidebar"
                ):
                    ui.label(tab_txt)
                return

            # Docked push sidebar (sibling of detail_shell inside ll-wb-split — pushes content left)
            with ui.element("aside").classes("ll-sys-sidebar"):
                # Header
                with ui.row().classes(
                    "w-full items-center justify-between gap-2 px-3 py-2 ll-border-b shrink-0"
                ).style("background-color: var(--ll-surface);"):
                    with ui.column().classes("gap-0 min-w-0"):
                        ui.label("System & Sensors").classes("text-xs font-semibold uppercase tracking-wide ll-text")
                        sub = " · ".join(p for p in (ctx.get("title"), ctx.get("subtitle")) if p)
                        ui.label(sub).classes("text-[0.65rem] ll-num ll-text-subtle truncate")
                    ui.button(icon="close", color=None, on_click=_close_sys_drawer).props(
                        "flat round dense size=sm"
                    ).classes("ll-btn-ghost").tooltip("Close System & Sensors sidebar")

                # Scrollable body: Section 1 (System Info) + Section 2 (HWiNFO Sensors Min|Avg|Max)
                with ui.column().classes("w-full flex-1 min-h-0 overflow-y-auto gap-0 flex-nowrap"):
                    # --- Section 1: SYSTEM INFORMATION ---
                    sys_rows: list[tuple[str, str]] = []
                    hw_devs = extract_hwinfo_device_names(hw_sum)
                    env_cf = ctx.get("env_confounds") if isinstance(ctx.get("env_confounds"), dict) else None
                    run_env = ctx.get("run_environment") if isinstance(ctx.get("run_environment"), dict) else None
                    hw_snaps = [
                        s
                        for s in (ctx.get("hardware_snapshots") or ())
                        if isinstance(s, dict) and s.get("snapshot_hash")
                    ]
                    first_sm = (
                        (hw_snaps[0].get("config") or {}).get("smbios")
                        if hw_snaps and isinstance(hw_snaps[0].get("config"), dict)
                        else {}
                    )
                    if not isinstance(first_sm, dict):
                        first_sm = {}
                    ft_d = ctx.get("frame_time") if isinstance(ctx.get("frame_time"), dict) else {}

                    obs_gpu = (
                        (env_cf.get("dominant_gpu_name") if env_cf else None)
                        or (run_env.get("gpu_name") if run_env else None)
                        or hw_devs.get("gpu")
                    )
                    obs_drv = (
                        (" / ".join(env_cf["unique_gpu_drivers"][:3]) if (env_cf and env_cf.get("unique_gpu_drivers")) else None)
                        or (run_env.get("gpu_driver_version") if run_env else None)
                    )
                    obs_cpu = (
                        (run_env.get("cpu_name") if run_env else None)
                        or first_sm.get("cpu_version")
                        or hw_devs.get("cpu")
                    )
                    obs_mobo = (
                        hw_devs.get("motherboard")
                        or (
                            " ".join(
                                str(x)
                                for x in (first_sm.get("board_manufacturer"), first_sm.get("board_product"))
                                if x
                            ).strip()
                            or None
                        )
                    )
                    obs_os = (
                        (env_cf.get("dominant_os_version") if env_cf else None)
                        or (run_env.get("os_version") if run_env else None)
                    )
                    d_res = (
                        (env_cf.get("dominant_display_resolution") if env_cf else None)
                        or (run_env.get("display_resolution") if run_env else None)
                    )
                    d_hz = (
                        (env_cf.get("dominant_display_refresh_hz") if env_cf else None)
                        or (run_env.get("display_refresh_hz") if run_env else None)
                    )
                    d_parts = [str(d_res)] if d_res else []
                    if d_hz is not None:
                        d_parts.append(f"{float(d_hz):g} Hz")
                    obs_disp = " @ ".join(d_parts) if d_parts else None
                    obs_graphics_api = (
                        ctx.get("graphics_api")
                        or (env_cf.get("dominant_graphics_api") if env_cf else None)
                        or (run_env.get("graphics_api") if run_env else None)
                        or ft_d.get("present_runtime")
                    )
                    pres_mode = ft_d.get("present_mode")
                    ctx_sync_heur = ctx.get("sync_heuristic") if isinstance(ctx.get("sync_heuristic"), Mapping) else None
                    ctx_case_meta = ctx.get("case_meta") if isinstance(ctx.get("case_meta"), Mapping) else None

                    if obs_gpu:
                        sys_rows.append(("Observed GPU", str(obs_gpu)))
                    if obs_drv:
                        sys_rows.append(("Observed Driver", str(obs_drv)))
                    if obs_cpu:
                        sys_rows.append(("CPU", str(obs_cpu)))
                    if obs_mobo:
                        sys_rows.append(("Motherboard", str(obs_mobo)))
                    if obs_os:
                        sys_rows.append(("Observed OS", str(obs_os)))
                    if obs_disp:
                        sys_rows.append(("Observed Display", str(obs_disp)))
                    if obs_graphics_api:
                        sys_rows.append(("Graphics API", str(obs_graphics_api)))
                    if pres_mode:
                        sys_rows.append(("Present Mode", str(pres_mode)))
                    if ctx.get("run_timestamp"):
                        sys_rows.append(("Captured At", str(ctx["run_timestamp"])))
                    elif env_cf and int(env_cf.get("observed_run_count") or 0) > 0:
                        obs_n = int(env_cf["observed_run_count"])
                        sys_rows.append(("Observed Runs", f"{obs_n} run{'s' if obs_n != 1 else ''}"))
                    if hw_sum and int(hw_sum.get("sample_count") or 0) > 0:
                        sys_rows.append(("HWiNFO Samples", f"{int(hw_sum['sample_count']):,} ticks"))

                    with ui.column().classes("w-full px-3 py-2.5 ll-border-b gap-1 shrink-0"):
                        ui.label("System Information").classes("ll-section-label")
                        if sys_rows:
                            for sk, sv in sys_rows:
                                with ui.row().classes(
                                    "w-full items-center justify-between gap-2 text-[0.6875rem] flex-nowrap"
                                ):
                                    ui.label(sk).classes("ll-text-muted shrink-0")
                                    ui.label(sv).classes("ll-num ll-text truncate text-right").tooltip(sv)
                        elif not hw_snaps:
                            ui.label("No observed host environment recorded for this selection.").classes(
                                "text-[0.6875rem] ll-text-subtle"
                            )

                        if (
                            ctx_sync_heur is not None
                            and str(ctx_sync_heur.get("regime") or "") in ("vsync_fifo", "vsync_mailbox", "fps_cap")
                            and str(ctx_sync_heur.get("label") or "").strip()
                        ):
                            sh_lbl = str(ctx_sync_heur["label"]).strip()
                            sh_tip, sh_mis = _format_sync_heuristic_tooltip(
                                ctx_sync_heur,
                                case_vsync_condition=(
                                    ctx_case_meta.get("tested_v_sync_condition") if ctx_case_meta else None
                                ),
                            )
                            sh_cls = "ll-badge-warn" if sh_mis else "ll-badge-info"
                            with ui.row().classes(
                                "w-full items-center justify-between gap-2 text-[0.6875rem] flex-nowrap pt-0.5"
                            ):
                                ui.label("Detected Sync / Cap").classes("ll-text-muted shrink-0")
                                ui.label(sh_lbl).classes(
                                    f"ll-badge {sh_cls} ll-num text-[0.64rem] truncate"
                                ).tooltip(sh_tip)

                        if (
                            ctx_case_meta is not None
                            and ctx_case_meta.get("display_id") is None
                            and str(ctx_case_meta.get("created_via") or "").strip().lower() == "quick_capture"
                            and obs_disp
                        ):
                            ui.label(
                                f"Unmatched display ({obs_disp}) — assign in Edit Case or add in Library"
                            ).classes("text-[0.65rem] ll-text-subtle leading-snug pt-0.5")

                    # --- Section 1B: IMMUTABLE HARDWARE SNAPSHOT (SMBIOS + HWiNFO TUNING) ---
                    if hw_snaps:
                        with ui.column().classes("w-full px-3 py-2.5 ll-border-b gap-1.5 shrink-0"):
                            with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                                ui.label("Hardware Snapshot").classes("ll-section-label")
                                if len(hw_snaps) > 1:
                                    ui.label(f"{len(hw_snaps)} configs").classes(
                                        "ll-tag ll-tag-mono text-[0.625rem] ll-text-warning"
                                    ).tooltip("Multiple distinct hardware/BIOS/RAM snapshots detected across runs")
                            for hws in hw_snaps:
                                snap_hash = str(hws.get("snapshot_hash") or "")
                                short_hash = snap_hash[:8]
                                summary_lbl = str(hws.get("summary_label") or "").strip()
                                cfg_d = hws.get("config") if isinstance(hws.get("config"), dict) else {}
                                raw_d = hws.get("raw_sources") if isinstance(hws.get("raw_sources"), dict) else {}
                                sm_d = raw_d.get("smbios") if isinstance(raw_d.get("smbios"), dict) else (cfg_d.get("smbios") or {})
                                tn_raw = raw_d.get("hwinfo_tuning") if isinstance(raw_d.get("hwinfo_tuning"), dict) else {}
                                tn_cfg = cfg_d.get("tuning_config") if isinstance(cfg_d.get("tuning_config"), dict) else {}

                                with ui.column().classes("w-full gap-1 p-2 ll-border rounded").style(
                                    "background-color: var(--ll-surface);"
                                ):
                                    with ui.row().classes("w-full items-center justify-between gap-1.5 flex-nowrap"):
                                        ui.label(f"HW #{short_hash}").classes(
                                            "ll-tag ll-tag-mono text-[0.625rem] shrink-0"
                                        ).tooltip(f"SHA-256: {snap_hash}")
                                        if hws.get("created_at"):
                                            ui.label(str(hws["created_at"])[:19].replace("T", " ")).classes(
                                                "text-[0.6rem] ll-num ll-text-subtle truncate"
                                            )
                                    if summary_lbl:
                                        ui.label(summary_lbl).classes(
                                            "text-[0.6875rem] ll-num ll-text break-words leading-snug"
                                        )
                                    with ui.row().classes("w-full items-center justify-end"):
                                        def _capture_from_snap(snap_obj: dict[str, Any] = hws) -> None:
                                            try:
                                                res_map = services.capture_rig_profiles_from_snapshot(snap_obj)
                                                if not res_map:
                                                    ui.notify("No Motherboard or RAM fields found in this snapshot.", type="warning")
                                                    return
                                                wb_data["ref_data"] = services.get_reference_data()
                                                bits = [
                                                    f"{COMPONENT_DOMAIN_LABELS[d]}: {info['name']} ({'new' if info['created'] else 'matched'})"
                                                    for d, info in res_map.items()
                                                ]
                                                ui.notify("Captured rig profiles — " + " · ".join(bits), type="positive")
                                                _refresh_detail_safe()
                                            except Exception as exc:
                                                ui.notify(f"Failed capturing profiles: {exc}", type="negative")

                                        ui.button(
                                            "Capture Current Rig Profiles",
                                            icon="bookmark_add",
                                            color=None,
                                            on_click=_capture_from_snap,
                                        ).props("flat dense no-caps").classes(
                                            "ll-btn-secondary text-[0.625rem] px-2 py-0.5"
                                        ).tooltip(
                                            "Extract and deduplicate Motherboard + RAM Component Profiles from this captured snapshot"
                                        )

                                    with ui.expansion(
                                        "Details & JSON",
                                        icon="memory",
                                    ).props("dense header-class='text-[0.6875rem] px-1 py-0.5 ll-text-muted'").classes(
                                        "w-full"
                                    ):
                                        with ui.column().classes("w-full gap-1.5 pt-1 text-[0.65rem]"):
                                            # SMBIOS structured rows
                                            sm_rows: list[tuple[str, str]] = []
                                            bios_bits = [
                                                str(x)
                                                for x in (
                                                    sm_d.get("bios_version"),
                                                    sm_d.get("bios_release_date"),
                                                )
                                                if x
                                            ]
                                            if bios_bits:
                                                sm_rows.append(("BIOS", " · ".join(bios_bits)))
                                            if sm_d.get("bios_vendor"):
                                                sm_rows.append(("BIOS Vendor", str(sm_d["bios_vendor"])))
                                            board_bits = [
                                                str(x)
                                                for x in (
                                                    sm_d.get("board_manufacturer"),
                                                    sm_d.get("board_product"),
                                                    sm_d.get("board_version"),
                                                )
                                                if x
                                            ]
                                            if board_bits:
                                                sm_rows.append(("Baseboard", " ".join(board_bits)))
                                            if sm_d.get("cpu_version"):
                                                cpu_extra = ""
                                                if sm_d.get("cpu_core_count") and sm_d.get("cpu_thread_count"):
                                                    cpu_extra = f" ({sm_d['cpu_core_count']}C/{sm_d['cpu_thread_count']}T)"
                                                sm_rows.append(("CPU (SMBIOS)", f"{sm_d['cpu_version']}{cpu_extra}"))
                                            if sm_rows:
                                                ui.label("SMBIOS").classes("ll-section-label text-[0.6rem]")
                                                for dk, dv in sm_rows:
                                                    with ui.row().classes(
                                                        "w-full items-center justify-between gap-2 flex-nowrap"
                                                    ):
                                                        ui.label(dk).classes("ll-text-muted shrink-0")
                                                        ui.label(dv).classes("ll-num ll-text truncate text-right").tooltip(dv)

                                            dimm_list = sm_d.get("dimms") if isinstance(sm_d.get("dimms"), list) else []
                                            if dimm_list:
                                                ui.label(f"DIMMs ({len(dimm_list)})").classes(
                                                    "ll-section-label text-[0.6rem] pt-1"
                                                )
                                                for dm in dimm_list:
                                                    if not isinstance(dm, dict):
                                                        continue
                                                    loc_parts = [
                                                        str(x)
                                                        for x in (dm.get("bank_locator"), dm.get("device_locator"))
                                                        if x
                                                    ]
                                                    loc = " · ".join(loc_parts) if loc_parts else "DIMM"
                                                    d_bits: list[str] = []
                                                    if dm.get("capacity_gb") is not None:
                                                        d_bits.append(f"{dm['capacity_gb']}GB")
                                                    if dm.get("memory_type"):
                                                        d_bits.append(str(dm["memory_type"]))
                                                    if dm.get("configured_mts") is not None:
                                                        spd_s = f"{dm['configured_mts']} MT/s"
                                                        if dm.get("rated_mts") and dm["rated_mts"] != dm["configured_mts"]:
                                                            spd_s += f" (JEDEC {dm['rated_mts']})"
                                                        d_bits.append(spd_s)
                                                    elif dm.get("rated_mts") is not None:
                                                        d_bits.append(f"{dm['rated_mts']} MT/s")
                                                    if dm.get("part_number"):
                                                        d_bits.append(str(dm["part_number"]))
                                                    d_txt = " · ".join(d_bits) or "Populated"
                                                    with ui.row().classes(
                                                        "w-full items-center justify-between gap-2 flex-nowrap"
                                                    ):
                                                        ui.label(loc).classes("ll-text-muted shrink-0")
                                                        ui.label(d_txt).classes("ll-num ll-text truncate text-right").tooltip(d_txt)

                                            # HWiNFO64 unrounded tuning rows
                                            tn_rows: list[tuple[str, str]] = []
                                            for tk, t_lbl, t_unit in (
                                                ("mclk_mhz", "MCLK", "MHz"),
                                                ("uclk_mhz", "UCLK", "MHz"),
                                                ("fclk_mhz", "FCLK", "MHz"),
                                                ("bclk_mhz", "BCLK", "MHz"),
                                            ):
                                                tv = tn_raw.get(tk) if tn_raw.get(tk) is not None else tn_cfg.get(tk)
                                                if tv is not None:
                                                    tn_rows.append((t_lbl, f"{float(tv):.2f} {t_unit}" if isinstance(tv, float) else f"{tv} {t_unit}"))
                                            ratio_v = tn_raw.get("uclk_mclk_ratio") or tn_cfg.get("uclk_mclk_ratio")
                                            if ratio_v:
                                                tn_rows.append(("UCLK:MCLK", str(ratio_v)))
                                            t_parts = [
                                                tn_raw.get(k) if tn_raw.get(k) is not None else tn_cfg.get(k)
                                                for k in ("tcl", "trcd", "trp", "tras")
                                            ]
                                            if any(v is not None for v in t_parts):
                                                tn_rows.append(
                                                    (
                                                        "Primary Timings",
                                                        "-".join(str(v) if v is not None else "?" for v in t_parts),
                                                    )
                                                )
                                            for tk, t_lbl in (("trc", "tRC"), ("trfc", "tRFC"), ("command_rate", "CR")):
                                                tv = tn_raw.get(tk) if tn_raw.get(tk) is not None else tn_cfg.get(tk)
                                                if tv is not None:
                                                    tn_rows.append((t_lbl, f"{tv}T" if tk == "command_rate" else str(tv)))
                                            for rk, r_lbl, r_unit in (
                                                ("vsoc_v", "VSOC", "V"),
                                                ("dram_vdd_v", "DRAM VDD", "V"),
                                                ("dram_vddq_v", "DRAM VDDQ", "V"),
                                                ("cpu_ppt_limit_w", "PPT Limit", "W"),
                                                ("cpu_tdc_limit_a", "TDC Limit", "A"),
                                                ("cpu_edc_limit_a", "EDC Limit", "A"),
                                                ("cpu_boost_override_mhz", "Boost Override", "MHz"),
                                            ):
                                                rv = tn_raw.get(rk)
                                                if rv is not None:
                                                    fmt_v = f"{float(rv):.3f}" if r_unit == "V" else f"{float(rv):g}"
                                                    tn_rows.append((r_lbl, f"{fmt_v} {r_unit}"))
                                            if tn_rows:
                                                ui.label("HWiNFO Tuning (Audit)").classes(
                                                    "ll-section-label text-[0.6rem] pt-1"
                                                )
                                                for tk, tv in tn_rows:
                                                    with ui.row().classes(
                                                        "w-full items-center justify-between gap-2 flex-nowrap"
                                                    ):
                                                        ui.label(tk).classes("ll-text-muted shrink-0")
                                                        ui.label(tv).classes("ll-num ll-text truncate text-right").tooltip(tv)

                                            # Expandable full JSON audit payload
                                            with ui.expansion(
                                                "Raw Snapshot JSON",
                                                icon="code",
                                            ).props("dense header-class='text-[0.625rem] px-1 py-0.5 ll-text-subtle'").classes(
                                                "w-full"
                                            ):
                                                pretty_json = json.dumps(
                                                    {
                                                        "snapshot_hash": snap_hash,
                                                        "schema_version": hws.get("schema_version", 1),
                                                        "summary_label": summary_lbl or None,
                                                        "config": cfg_d,
                                                        "raw_sources": raw_d,
                                                    },
                                                    indent=2,
                                                    sort_keys=True,
                                                )
                                                ui.label(pretty_json).classes(
                                                    "w-full font-mono text-[0.6rem] ll-text-muted p-1.5 rounded ll-border overflow-x-auto max-h-56 whitespace-pre"
                                                ).style("background-color: var(--ll-bg);")

                    # --- Section 2: HWINFO SENSORS (MIN | AVG | MAX) ---
                    # Omit redundant 6-pin current rows when the tall 12V-2x6 Pin Balance widget already renders them
                    pin_sum_drawer = extract_12vhpwr_pin_summary(hw_sum)
                    hidden_pin_ids = set(pin_sum_drawer.get("pin_sensor_ids") or ()) if pin_sum_drawer else set()
                    raw_grouped = group_and_sort_hwinfo_summaries(hw_sum)
                    grouped_sensors: list[tuple[str, list[dict[str, Any]]]] = []
                    visible_sensor_cnt = 0
                    for cat_name, items in raw_grouped:
                        kept = [it for it in items if str(it.get("id") or "") not in hidden_pin_ids]
                        if kept:
                            grouped_sensors.append((cat_name, kept))
                            visible_sensor_cnt += len(kept)

                    with ui.column().classes("w-full px-3 py-2.5 gap-2 flex-1 min-h-0"):
                        with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                            ui.label(f"HWiNFO Sensors ({visible_sensor_cnt})").classes("ll-section-label")
                            ui.label("Min · Avg · Max").classes("text-[0.625rem] ll-num ll-text-subtle")

                        if not grouped_sensors:
                            ui.label("No HWiNFO telemetry recorded for this run.").classes(
                                "text-xs ll-text-subtle py-4"
                            )
                        else:
                            safe_sensors_ref: dict[str, Callable[[], None]] = {}

                            def _on_flt(e: Any) -> None:
                                sys_drawer_state["filter"] = str(e.value or "")
                                if "fn" in safe_sensors_ref:
                                    safe_sensors_ref["fn"]()

                            ui.input(
                                value=str(sys_drawer_state.get("filter") or ""),
                                placeholder="Filter sensors (e.g. CPU, GPU, Pin, Water)...",
                                on_change=_on_flt,
                            ).props("dense outlined clearable").classes("w-full text-xs")

                            @ui.refreshable
                            def _sensors_table() -> None:
                                fq = str(sys_drawer_state.get("filter") or "").strip().lower()
                                any_rows = False
                                with ui.column().classes("w-full gap-1.5 pb-4"):
                                    for cat_name, items in grouped_sensors:
                                        matched = [
                                            it
                                            for it in items
                                            if (
                                                not fq
                                                or fq
                                                in f"{cat_name} {it.get('label', '')} {it.get('group', '')} {it.get('unit', '')}".lower()
                                            )
                                        ]
                                        if not matched:
                                            continue
                                        any_rows = True
                                        with ui.column().classes("w-full gap-0 ll-border rounded overflow-hidden").style(
                                            "background-color: var(--ll-surface);"
                                        ):
                                            with ui.row().classes(
                                                "w-full items-center justify-between px-2 py-1 ll-table-head flex-nowrap gap-1"
                                            ):
                                                ui.label(cat_name).classes("flex-1 min-w-0 truncate font-semibold")
                                                ui.label("Min").classes("w-14 text-right shrink-0")
                                                ui.label("Avg").classes("w-14 text-right shrink-0")
                                                ui.label("Max").classes("w-14 text-right shrink-0")

                                            for it in matched:
                                                lbl = str(it.get("label") or "")
                                                unit = str(it.get("unit") or "")
                                                is_fl = bool(it.get("is_flag")) or unit.lower() == "yes/no"
                                                if is_fl:
                                                    tripped = bool(it.get("tripped"))
                                                    min_s = "Yes" if (it.get("min") or 0) >= 0.5 else "No"
                                                    avg_s = "Yes" if tripped else "No"
                                                    max_s = "Yes" if (it.get("max") or 0) >= 0.5 else "No"
                                                    if tripped:
                                                        val_cls = (
                                                            "ll-text-warning font-semibold"
                                                            if is_thermal_limit_flag(lbl)
                                                            else "ll-text font-semibold"
                                                        )
                                                    else:
                                                        val_cls = "ll-text-subtle"
                                                else:
                                                    min_s = _fmt_hwinfo_val(it.get("min"), unit)
                                                    avg_s = _fmt_hwinfo_val(it.get("avg"), unit)
                                                    max_s = _fmt_hwinfo_val(it.get("max"), unit)
                                                    val_cls = "ll-text font-semibold"
                                                u_lbl = "" if is_fl else unit
                                                tip = f"{it.get('group') or cat_name} · {lbl}" + (f" ({u_lbl})" if u_lbl else "")
                                                with ui.row().classes(
                                                    "w-full items-center px-2 py-1 ll-flat-row text-[0.6875rem] ll-num flex-nowrap gap-1"
                                                ).tooltip(tip):
                                                    with ui.row().classes("flex-1 min-w-0 items-center gap-1 flex-nowrap"):
                                                        ui.label(lbl).classes("truncate ll-text-muted")
                                                        if u_lbl:
                                                            ui.label(u_lbl).classes("text-[0.58rem] ll-text-subtle shrink-0")
                                                    ui.label(min_s).classes("w-14 text-right shrink-0 ll-text-subtle")
                                                    ui.label(avg_s).classes(f"w-14 text-right shrink-0 {val_cls}")
                                                    ui.label(max_s).classes("w-14 text-right shrink-0 ll-text-muted")

                                    if not any_rows:
                                        ui.label("No sensors match that filter.").classes("text-xs ll-text-subtle py-3")

                            _sensors_table()
                            safe_sensors_ref["fn"] = guard_refreshable(_sensors_table)

        with detail_shell:
            detail_pane()
        # Docked sibling inside .ll-wb-split so opening pushes detail_shell cleanly to the left
        with ui.element("div").classes("ll-sys-slot"):
            sys_sensors_drawer()
        safe_detail_ref["fn"] = guard_refreshable(detail_pane)
        safe_sys_drawer_ref["fn"] = guard_refreshable(sys_sensors_drawer)

    def _refresh_case_data(affected_case_ids: set[int] | frozenset[int] | None, structural: bool) -> None:
        t0 = time.perf_counter()
        prev_sel = dict(wb["sel"])
        prev_dom = normalize_project_domain(wb_data["proj"].get("primary_domain"))
        prev_sup = set(wb_data.get("suppressed_warnings") or ())
        prev_misplaced = {
            int(c["id"]): c.get("misplaced_runs")
            for c in (wb_data.get("cases") or ())
        }
        _reload_wb_data(reload_refs=structural)
        domain_or_warn_changed = (
            normalize_project_domain(wb_data["proj"].get("primary_domain")) != prev_dom
            or set(wb_data.get("suppressed_warnings") or ()) != prev_sup
        )
        if domain_or_warn_changed:
            fn_w = safe_warn_btn_ref.get("fn")
            if fn_w is not None:
                fn_w()
        normalize_selection()
        new_tree = get_visible_tree()
        new_sig = _layout_sig(new_tree)
        for nid_k, nd in new_tree["nodes_by_id"].items():
            wb_data["group_invariants"][nid_k] = analyze_case_invariants(
                nd["all_cases"],
                wb_data["ref_data"],
                group_by="app-cap-tech",
            )
            wb_data["node_hoisted"][nid_k] = nd["hoisted_dimensions"]
            wb_data["node_varying_hw_pills"][nid_k] = nd.get("varying_hw_profile_pills") or {}
            wb_data["node_baseline"][nid_k] = nd.get("baseline_resolution") or {}
            wb_data["node_case_ids"][nid_k] = tuple(int(c["id"]) for c in (nd.get("all_cases") or ()))

        target_ids = {int(x) for x in (affected_case_ids or ())}
        for c in wb_data.get("cases") or ():
            cid_chk = int(c["id"])
            if prev_misplaced.get(cid_chk) != c.get("misplaced_runs"):
                target_ids.add(cid_chk)
        if prev_sel.get("case_id") != wb["sel"].get("case_id"):
            if prev_sel.get("case_id") is not None:
                target_ids.add(int(prev_sel["case_id"]))
            if wb["sel"].get("case_id") is not None:
                target_ids.add(int(wb["sel"]["case_id"]))

        can_patch_rows = (
            not structural
            and not domain_or_warn_changed
            and bool(target_ids)
            and new_sig == wb_data["tree_layout_sig"]
            and all(cid in case_row_refreshers for cid in target_ids)
        )
        if can_patch_rows:
            if prev_sel.get("level") == 1 and prev_sel.get("group_key") in group_header_refreshers and wb["sel"].get("level") != 1:
                group_header_refreshers[str(prev_sel["group_key"])]()
            for cid in sorted(target_ids):
                case_row_refreshers[cid]()
        else:
            safe_facets_refs["toggle"]()
            safe_facets_refs["bar"]()
            if wb["facets_open"]:
                safe_facets_refs["panel"]()
            _refresh_outliner_full()

        in_place_ok = False
        if (
            not structural
            and wb["sel"].get("level") == 2
            and wb["sel"].get("case_id") == active_l2_ref.get("cid")
            and callable(active_l2_ref.get("update"))
        ):
            in_place_ok = bool(active_l2_ref["update"]())
        if not in_place_ok:
            _refresh_detail_safe()
        _refresh_protocol_safe()
        services.log_slow_operation(
            "ui_workbench_refresh",
            (time.perf_counter() - t0) * 1000.0,
            threshold_ms=100.0,
            detail=f"structural={structural} in_place={in_place_ok} cases={len(target_ids)}",
        )

    def _refresh_arm_state(prev_armed: int | None, new_armed: int | None) -> None:
        if "fn" in project_root_refresher:
            project_root_refresher["fn"]()
        touched = {int(x) for x in (prev_armed, new_armed) if x is not None}
        if touched and all(cid in case_row_refreshers for cid in touched):
            for cid in sorted(touched):
                case_row_refreshers[cid]()
        elif touched:
            _refresh_outliner_full()
        sel = wb["sel"]
        if sel.get("level") == 0 or (sel.get("level") == 2 and sel.get("case_id") in touched):
            _refresh_detail_safe()
        _refresh_protocol_safe()

    def _focus_case(case_id: int) -> None:
        cid = int(case_id)
        prev_sel = dict(wb["sel"])
        wb["collapsed_cases"].discard(cid)
        wb["sel"] = {"level": 2, "group_key": wb["sel"].get("group_key"), "case_id": cid, "run_id": None}
        _refresh_selection_visuals(prev_sel, wb["sel"])
        _refresh_protocol_safe()
        _refresh_detail_safe()

    def _on_osltt_live_event(events: list[dict[str, Any]]) -> None:
        """Apply zero-overhead incremental OSLTT shot patches on NiceGUI's asyncio loop (no SQLite/DOM rebuild)."""
        if not events:
            return
        if wb["sel"].get("level") != 2:
            return
        viewed_cid = wb["sel"].get("case_id")
        if viewed_cid is None or active_l2_live_ref.get("cid") != int(viewed_cid):
            return
        viewed_cid_i = int(viewed_cid)

        saw_active_for_case = False
        saw_clear = False
        saw_saved = False
        for ev in events:
            kind = str(ev.get("kind") or "")
            raw_cid = ev.get("case_id") if ev.get("case_id") is not None else ev.get("test_case_id")
            ev_cid = int(raw_cid) if raw_cid is not None else None
            if kind in ("armed", "running", "shot"):
                if ev_cid is None or ev_cid == viewed_cid_i:
                    saw_active_for_case = True
                    saw_clear = False
                    saw_saved = False
            elif kind in ("aborted", "run_empty", "disconnected"):
                if ev_cid is None or ev_cid == viewed_cid_i:
                    saw_clear = True
                    saw_active_for_case = False
            elif kind == "run_saved":
                if ev_cid is None or ev_cid == viewed_cid_i:
                    saw_saved = True
                    saw_active_for_case = False

        if saw_clear:
            clear_fn = active_l2_live_ref.get("clear")
            if callable(clear_fn):
                clear_fn()
            return

        if saw_saved:
            hide_fn = active_l2_live_ref.get("hide_badge")
            if callable(hide_fn):
                hide_fn()
            return

        if not saw_active_for_case:
            return
        if not bool(wb.get("live_osltt_plot", True)):
            return

        live_st = capture_mgr.get_live_osltt_state(viewed_cid_i)
        if not live_st.get("active"):
            return

        if not active_l2_live_ref.get("has_chart"):
            # Zero-run planned case showing placeholder: mount Shots Over Time once on run start
            if active_l2_live_ref.get("metric") == "latency" and active_l2_live_ref.get("mode") != "waveforms":
                wb["case_chart_mode"] = "timeline"
                _refresh_detail_safe()
            return

        push_fn = active_l2_live_ref.get("push")
        if callable(push_fn):
            push_fn(live_st)

    return WorkbenchHandles(
        project_id=pid_int,
        refresh_case_data=_refresh_case_data,
        refresh_arm_state=_refresh_arm_state,
        focus_case=_focus_case,
        refresh_detail=_refresh_detail_safe,
        refresh_tree=_refresh_outliner_full,
        on_osltt_live_event=_on_osltt_live_event,
    )
