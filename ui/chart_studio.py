from __future__ import annotations

import asyncio
from dataclasses import fields as dc_fields, replace as dc_replace
import io
import math
import re
import threading
import time
from typing import Any

from matplotlib.figure import Figure
from nicegui import background_tasks, run, ui

from analysis.laft import (
    DEFAULT_LAFT_PRESET,
    LAFT_PRESETS,
    LAFT_PRESET_ORDER,
    is_laft_contour_pair,
    normalize_laft_preset,
)
from analysis.pareto import PARETO_AXIS_METRICS, build_pareto_point_tooltip
from analysis.settings import sort_cases_by_setting_order
import services
from ui.chart_renderers import (
    CUSTOM_HATCH_PATTERN_OPTIONS,
    ChartConfig,
    DEFAULT_TEXTURE_OPACITY_BY_MODE,
    MAX_ADDITIONAL_BAR_METRICS,
    METRIC_SPECS,
    OPTIONAL_PILL_GROUPS,
    PILL_GROUPS,
    SETTINGS_DISPLAY_OPTIONS,
    SUBBAR_TEXTURE_MODE_OPTIONS,
    TELEMETRY_KEYS,
    VALUE_LABEL_PLACEMENT_OPTIONS,
    build_grouped_subtitle_pills,
    case_facets,
    case_label_lines,
    compute_auto_y_limits,
    draw_chart,
    extract_metric,
    figure_size,
    format_metric,
    get_combined_common_props,
    get_compatible_grouped_metrics,
    get_quick_grouped_combos,
    is_transparent_chart_theme,
    list_scaling_series,
    pareto_uses_latency,
    pick_waterfall_case,
    resolve_additional_bar_metrics,
    resolve_chart_theme,
    resolve_subbar_textures,
)
from ui.theme import CHART_THEME_LABELS, CHART_THEME_LIGHT, CHART_THEME_VIDEO_OVERLAY
from ui.helpers import bar_color_for_case, current_client, fg_title, is_case_measured, safe_notify
from ui.workbench_helpers import build_compare_case_labels


_FACET_SPECS = [
    ("app", "Application"),
    ("scene", "Scene"),
    ("stimulus", "Input Stimulus"),
    ("fg_tech", "FG / Warp Tech"),
    ("app_version", "App Version"),
    ("model_version", "Model Version"),
    ("factor", "Factor / Mode"),
    ("capture_api", "Capture API"),
    ("queue_target", "Queue Target"),
]
_FG_FACET_KEYS = tuple(k for k, _ in _FACET_SPECS if k not in ("app", "scene", "stimulus"))

_BD_BADGE = {
    "PAIRED": "OSLTT+PM",
    "PM_ONLY": "PM-only",
    "OSLTT_ONLY": "OSLTT-only",
}

_DEBOUNCE_S = 0.12
_MPL_RENDER_LOCK = threading.Lock()


def _snapshot_cfg(cfg: ChartConfig) -> ChartConfig:
    """Create an isolated shallow copy of ChartConfig safe to pass to a worker thread."""
    return dc_replace(
        cfg,
        pill_groups=set(cfg.pill_groups),
        additional_bar_metrics=list(cfg.additional_bar_metrics),
        subbar_custom_patterns=list(cfg.subbar_custom_patterns),
        custom_labels=dict(cfg.custom_labels),
        custom_colors=dict(cfg.custom_colors),
        custom_series_colors=dict(cfg.custom_series_colors),
    )


def _render_chart_locked(
    cfg_snap: ChartConfig,
    chosen: list[dict[str, Any]],
    props_cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
    total_measured: int,
    target_runs_per_case: int,
    omnibus: dict[str, Any] | None,
    *,
    fmt: str,
    dpi: int | None = None,
    include_facecolor: bool = False,
) -> str | bytes:
    """Thread-safe shared Matplotlib render helper for both live SVG preview and export downloads."""
    active_metrics = {
        cfg_snap.metric,
        cfg_snap.overlay_metric,
        *resolve_additional_bar_metrics(cfg_snap.metric, cfg_snap.additional_bar_metrics),
    }
    if "p01_low_fps" in active_metrics:
        try:
            services.hydrate_cases_p01_low_fps(chosen)
        except Exception:
            pass
    with _MPL_RENDER_LOCK:
        n_bars = (
            1 + len(resolve_additional_bar_metrics(cfg_snap.metric, cfg_snap.additional_bar_metrics))
            if cfg_snap.chart_type == "bars"
            else 1
        )
        fig_kwargs: dict[str, Any] = {
            "figsize": figure_size(
                cfg_snap.chart_type,
                len(chosen),
                cfg_snap.waterfall_layout,
                n_bars_per_case=n_bars,
            ),
        }
        if dpi is not None:
            fig_kwargs["dpi"] = dpi
        fig = Figure(**fig_kwargs)
        c_set, auto_pills = build_grouped_subtitle_pills(
            props_cases,
            ref_data,
            cfg_snap,
            total_measured=total_measured,
            target_runs_per_case=target_runs_per_case,
            fallback_omnibus=omnibus,
            omnibus_cases=chosen,
        )
        draw_chart(fig, chosen, c_set, auto_pills, cfg_snap)
        is_trans = is_transparent_chart_theme(cfg_snap)
        save_kwargs: dict[str, Any] = {"format": fmt}
        if is_trans:
            save_kwargs["transparent"] = True
            save_kwargs["facecolor"] = "none"
        elif include_facecolor:
            save_kwargs["facecolor"] = fig.get_facecolor()
        if dpi is not None and fmt == "png":
            save_kwargs["dpi"] = dpi
        if fmt == "svg" and not include_facecolor:
            buf_txt = io.StringIO()
            fig.savefig(buf_txt, **save_kwargs)
            result: str | bytes = buf_txt.getvalue()
        else:
            buf_bin = io.BytesIO()
            fig.savefig(buf_bin, **save_kwargs)
            result = buf_bin.getvalue()
        fig.clear()
    return result


def _render_chart_svg_sync(
    cfg_snap: ChartConfig,
    chosen: list[dict[str, Any]],
    props_cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
    total_measured: int,
    target_runs_per_case: int,
    omnibus: dict[str, Any] | None,
) -> tuple[str, float]:
    """Render Chart Studio figure to an SVG string off the asyncio event loop (thread-safe)."""
    t0 = time.perf_counter()
    svg_str = str(
        _render_chart_locked(
            cfg_snap,
            chosen,
            props_cases,
            ref_data,
            total_measured,
            target_runs_per_case,
            omnibus,
            fmt="svg",
        )
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return svg_str, elapsed_ms


def _export_chart_bytes_sync(
    fmt: str,
    cfg_snap: ChartConfig,
    chosen: list[dict[str, Any]],
    props_cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
    total_measured: int,
    target_runs_per_case: int,
    omnibus: dict[str, Any] | None,
) -> bytes:
    """Render Chart Studio figure to PNG (300 DPI) or SVG bytes off the event loop."""
    data = _render_chart_locked(
        cfg_snap,
        chosen,
        props_cases,
        ref_data,
        total_measured,
        target_runs_per_case,
        omnibus,
        fmt=fmt,
        dpi=300,
        include_facecolor=True,
    )
    return data if isinstance(data, bytes) else data.encode("utf-8")


def _preview_cache_key(
    cfg_snap: ChartConfig,
    chosen: list[dict[str, Any]],
    *,
    total_measured: int = 0,
    target_runs_per_case: int = 3,
) -> tuple[Any, ...]:
    """Build a deterministic key for (ChartConfig + ordered chosen case summaries) for instant SVG reuse."""
    cfg_parts: list[Any] = []
    for f in dc_fields(ChartConfig):
        v = getattr(cfg_snap, f.name)
        if isinstance(v, set):
            cfg_parts.append(tuple(sorted(v)))
        elif isinstance(v, list):
            cfg_parts.append(tuple(v))
        elif isinstance(v, dict):
            cfg_parts.append(tuple(sorted(v.items())))
        else:
            cfg_parts.append(v)

    def _r(v: Any, nd: int = 4) -> float:
        try:
            return round(float(v), nd) if v is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

    case_parts = tuple(
        (
            int(c["id"]),
            int(c.get("run_count") or 0),
            int((c.get("stats") or {}).get("count") or 0),
            _r((c.get("stats") or {}).get("geomean")),
            _r((c.get("stats") or {}).get("stddev")),
            _r((c.get("stats") or {}).get("ci_95_moe_ms")),
            int(((c.get("stage_stats") or {}).get("PC_LATENCY") or {}).get("count") or 0),
            _r(((c.get("stage_stats") or {}).get("PC_LATENCY") or {}).get("geomean")),
            _r(c.get("avg_disp_ms")),
            _r(c.get("avg_present_ms")),
            _r(c.get("avg_gpu_power_w"), 3),
            _r(c.get("avg_gpu_load_pct"), 2),
            _r(c.get("avg_gpu_clock_mhz"), 1),
            _r(c.get("gpu_work_index_pct"), 2),
            _r(c.get("mj_per_frame"), 2),
            bool(c.get("pipeline_breakdown")),
            str(c.get("tested_app") or ""),
            str(c.get("tech_stack_key") or ""),
            (
                (
                    (c.get("sc_telemetry_summary") or {}).get("dominant_location"),
                    (c.get("sc_telemetry_summary") or {}).get("dominant_shard_id"),
                    _r((c.get("sc_telemetry_summary") or {}).get("server_fps_mean_avg"), 1),
                    _r((c.get("sc_telemetry_summary") or {}).get("ping_ms_mean_avg"), 0),
                )
                if isinstance(c.get("sc_telemetry_summary"), dict)
                else None
            ),
        )
        for c in chosen
    )
    return (tuple(cfg_parts), int(total_measured), int(target_runs_per_case), case_parts)


_METRIC_TITLE_NAMES: dict[str, str] = {
    "gpu_power_w": "GPU Power",
    "gpu_load_pct": "GPU Load",
    "gpu_busy_pct": "GPU Busy",
    "gpu_clock_mhz": "GPU Clock",
    "gpu_work_index_pct": "GPU Work Index",
    "clock_norm_load_pct": "Clock-Normalized GPU Load",
    "mj_per_frame": "Energy per Frame",
    "fps_per_watt": "FPS / Watt",
    "vram_used_mb": "VRAM Usage",
    "presented_fps": "Presented FPS",
    "displayed_fps": "Displayed FPS",
    "p1_low_fps": "1% Low FPS",
    "p01_low_fps": "0.1% Low FPS",
    "avg_frametime_ms": "Avg Frametime",
    "p99_frametime_ms": "P99 Frametime",
    "laft_ms": "LAFT",
    "latency_p95_ms": "P95 Latency",
}

_PARETO_TITLE_NAMES: dict[str, str] = {
    "effective_fps": "Effective FPS",
    "gpu_power_w": "GPU Power",
    "gpu_work_index_pct": "GPU Work Index",
    "mj_per_frame": "Energy per Frame",
    "fps_per_watt": "FPS / Watt",
    "weighted_score": "Weighted Score",
    "laft_ms": "LAFT",
    "effective_display_ft_ms": "Effective Display FT",
    "effective_latency_ms": "Effective Latency",
}


def _metric_title_name(metric_key: str, latency_stage: str = "AUTO") -> str:
    spec = METRIC_SPECS.get(metric_key)
    if spec and spec.get("is_latency"):
        if latency_stage == "PC_LATENCY":
            return "PC Latency"
        if latency_stage == "END_TO_END_CENTROID":
            return "Effective / Centroid Latency"
        if latency_stage == "END_TO_END_T50":
            return "50% Rise Latency (t50)"
        if latency_stage == "END_TO_END_T90":
            return "90% Complete Latency (t90)"
        return "Latency"
    if metric_key in _METRIC_TITLE_NAMES:
        return _METRIC_TITLE_NAMES[metric_key]
    return str((spec or {}).get("label") or metric_key)


def _pareto_metric_title_name(metric_key: str, latency_stage: str = "AUTO", *, laft_preset: str = DEFAULT_LAFT_PRESET) -> str:
    if metric_key in ("latency_geomean_ms", "latency_median_ms"):
        return "PC Latency" if latency_stage == "PC_LATENCY" else "Latency"
    if metric_key == "latency_p95_ms":
        return "P95 PC Latency" if latency_stage == "PC_LATENCY" else "P95 Latency"
    if metric_key == "laft_ms":
        p_short = str(LAFT_PRESETS[normalize_laft_preset(laft_preset)]["short"])
        return f"LAFT ({p_short})"
    if metric_key == "effective_latency_ms":
        return "Effective PC Latency" if latency_stage == "PC_LATENCY" else "Effective Latency"
    if metric_key in _PARETO_TITLE_NAMES:
        return _PARETO_TITLE_NAMES[metric_key]
    spec = PARETO_AXIS_METRICS.get(metric_key) or {}
    return str(spec.get("label") or metric_key)


def build_default_chart_title(proj_name: str, cfg: ChartConfig) -> str:
    """Build an automatic, metric-aware default chart title for the active Chart Studio config."""
    prefix = (proj_name or "").strip()
    ct = cfg.chart_type
    stage = cfg.latency_stage

    if ct == "waterfall":
        suffix = "Pipeline Waterfall" if cfg.waterfall_layout == "stepped" else "Pipeline Breakdown"
    elif ct == "pareto":
        y_name = _pareto_metric_title_name(cfg.pareto_y_metric, stage, laft_preset=cfg.pareto_laft_preset)
        x_name = _pareto_metric_title_name(cfg.pareto_x_metric, stage, laft_preset=cfg.pareto_laft_preset)
        suffix = f"{y_name} vs. {x_name} Pareto Frontier"
    elif ct == "scaling":
        primary_name = _metric_title_name(cfg.metric, stage)
        suffix = f"{primary_name} Scaling"
    elif ct == "scaling_bands":
        primary_name = _metric_title_name(cfg.metric, stage)
        suffix = f"{primary_name} Scaling (95% CI Bands)"
    elif ct == "range":
        primary_name = _metric_title_name(cfg.metric, stage)
        if cfg.overlay_metric and cfg.overlay_metric != "none":
            ov_name = _metric_title_name(cfg.overlay_metric, stage)
            suffix = f"{primary_name} Distribution & {ov_name}"
        else:
            suffix = f"{primary_name} Distribution"
    else:
        primary_name = _metric_title_name(cfg.metric, stage)
        extra_bars = (
            resolve_additional_bar_metrics(cfg.metric, cfg.additional_bar_metrics)
            if ct == "bars"
            else []
        )
        if extra_bars:
            names = [primary_name] + [_metric_title_name(k, stage) for k in extra_bars]
            if len(names) == 2:
                suffix = f"{names[0]} & {names[1]}"
            else:
                suffix = f"{', '.join(names[:-1])} & {names[-1]}"
        elif cfg.overlay_metric and cfg.overlay_metric != "none":
            ov_name = _metric_title_name(cfg.overlay_metric, stage)
            suffix = f"{primary_name} & {ov_name}"
        else:
            suffix = f"{primary_name} Comparison"

    return f"{prefix} — {suffix}" if prefix else suffix


def restore_or_init_studio_session(
    session_store: dict[str, Any] | None,
    proj: dict[str, Any],
    measured: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
    available_facets: dict[str, list[str]],
    *,
    dark_mode: bool = True,
    ui_density: str = "comfortable",
    initial_excluded_ids: set[int] | None = None,
    initial_chart_type: str | None = None,
) -> tuple[ChartConfig, dict[str, Any]]:
    """Restore a saved Chart Studio session for this project or initialize a fresh one."""
    valid_chart_types = ("bars", "vbars", "range", "scaling", "scaling_bands", "waterfall", "pareto")
    measured_ids = {int(c["id"]) for c in measured}
    default_wf_case = pick_waterfall_case(measured)

    if session_store is not None and "cfg" in session_store and "ui_state" in session_store:
        cfg: ChartConfig = session_store["cfg"]
        ui_state: dict[str, Any] = session_store["ui_state"]
        ui_state["suppress_update"] = False

        # Reconcile against any DB changes made while away (deleted/added cases, updated facets)
        ui_state["excluded_ids"].intersection_update(measured_ids)
        for k, _ in _FACET_SPECS:
            valid_vals = set(available_facets.get(k, ()))
            ui_state["filters"].setdefault(k, set()).intersection_update(valid_vals)
        for c in measured:
            cid = int(c["id"])
            if cid not in cfg.custom_colors:
                cfg.custom_colors[cid] = bar_color_for_case(c)
        if cfg.waterfall_case_id not in measured_ids:
            cfg.waterfall_case_id = default_wf_case["id"] if default_wf_case else None
        cfg.ui_density = ui_density

        # Explicit one-shot handoff from Workbench ("Send to Chart Studio") updates focus/template
        if initial_excluded_ids is not None:
            ui_state["excluded_ids"] = set(initial_excluded_ids) & measured_ids
            for s in ui_state["filters"].values():
                s.clear()
            ui_state["include_baseline"] = True
        ui_state.setdefault("title_is_custom", False)
        if initial_chart_type in valid_chart_types and cfg.chart_type != initial_chart_type:
            cfg.chart_type = initial_chart_type
            cfg.y_min = None
            cfg.y_max = None
            if not ui_state["title_is_custom"]:
                cfg.title = build_default_chart_title(proj["name"], cfg)
        return cfg, ui_state

    _, header_labels = get_combined_common_props(measured, ref_data)
    init_type = initial_chart_type if initial_chart_type in valid_chart_types else "bars"
    init_laft_preset = normalize_laft_preset(
        session_store.get("laft_preset") if isinstance(session_store, dict) else DEFAULT_LAFT_PRESET
    )
    cfg = ChartConfig(
        chart_type=init_type,
        title="",
        subtitle=" · ".join(header_labels),
        waterfall_case_id=default_wf_case["id"] if default_wf_case else None,
        dark_mode=dark_mode,
        ui_density=ui_density,
        pareto_laft_preset=init_laft_preset,
        custom_colors={int(c["id"]): bar_color_for_case(c) for c in measured},
    )
    cfg.title = build_default_chart_title(proj["name"], cfg)
    ui_state = {
        "sort_order": "asc",
        "filters": {key: set() for key, _ in _FACET_SPECS},
        "include_baseline": True,
        "excluded_ids": set(initial_excluded_ids or ()) & measured_ids,
        "suppress_update": False,
        "title_is_custom": False,
    }
    if session_store is not None:
        session_store["cfg"] = cfg
        session_store["ui_state"] = ui_state
    return cfg, ui_state


def render_chart_studio_workspace(
    proj: dict[str, Any],
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
    omnibus: dict[str, Any] | None = None,
    *,
    dark_mode: bool = True,
    ui_density: str = "comfortable",
    height_css: str = "calc(100vh - 70px)",
    initial_excluded_ids: set[int] | None = None,
    initial_chart_type: str | None = None,
    session_store: dict[str, Any] | None = None,
) -> bool:
    """Render the full 3-column Matplotlib Chart Studio workspace inline (Tab 4 or modal)."""
    studio_client = current_client()
    measured = [c for c in cases if is_case_measured(c)]
    if not measured:
        with ui.column().classes("w-full items-center justify-center py-20 gap-2"):
            ui.icon("bar_chart", size="36px").classes("ll-text-subtle")
            ui.label("Import at least one OSLTT or PresentMon run to use Chart Studio.").classes(
                "text-sm ll-text-muted"
            )
        return False

    has_baselines = any(not c.get("fg_technology") for c in measured)
    facets_by_id = {c["id"]: case_facets(c) for c in measured}
    available_facets = {
        key: vals
        for key, _ in _FACET_SPECS
        if (vals := sorted({facets_by_id[c["id"]][key] for c in measured if key in facets_by_id[c["id"]]}))
    }

    primary_opts = {k: v["label"] for k, v in METRIC_SPECS.items()}
    overlay_opts = {"none": "None"} | {k: METRIC_SPECS[k]["label"] for k in TELEMETRY_KEYS}
    stage_opts = {
        "AUTO": "Auto (Best Available)",
        "END_TO_END": "Hardware E2E · Stock (First Change)",
    }
    if any((c.get("stage_stats") or {}).get("END_TO_END_CENTROID") for c in measured):
        stage_opts["END_TO_END_CENTROID"] = "Effective / Centroid (OSLTT)"
    if any((c.get("stage_stats") or {}).get("END_TO_END_T50") for c in measured):
        stage_opts["END_TO_END_T50"] = "50% Rise (t50)"
    if any((c.get("stage_stats") or {}).get("END_TO_END_T90") for c in measured):
        stage_opts["END_TO_END_T90"] = "90% Complete (t90)"
    stage_opts["PC_LATENCY"] = "Software PC Latency (PM / CFX)"

    cfg, state = restore_or_init_studio_session(
        session_store,
        proj,
        measured,
        ref_data,
        available_facets,
        dark_mode=dark_mode,
        ui_density=ui_density,
        initial_excluded_ids=initial_excluded_ids,
        initial_chart_type=initial_chart_type,
    )

    def get_filtered_cases() -> list[dict[str, Any]]:
        app_filter = state["filters"]["app"]
        scene_filter = state["filters"]["scene"]
        stim_filter = state["filters"]["stimulus"]
        result = []
        for c in measured:
            cf = facets_by_id[c["id"]]
            if app_filter and cf.get("app") not in app_filter:
                continue
            if scene_filter and cf.get("scene") not in scene_filter:
                continue
            if stim_filter and cf.get("stimulus") not in stim_filter:
                continue
            if not c.get("fg_technology"):
                if state["include_baseline"]:
                    result.append(c)
                continue
            if all(not state["filters"][k] or cf.get(k) in state["filters"][k] for k in _FG_FACET_KEYS):
                result.append(c)
        return result

    def sort_cases(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if state["sort_order"] == "id":
            return sorted(items, key=lambda c: c["id"])
        if state["sort_order"] == "setting_order":
            return sort_cases_by_setting_order(items, ref_data.get("application_setting_defs"))
        reverse = state["sort_order"] == "desc"
        with_val = [(c, extract_metric(c, cfg.metric, cfg.latency_stage)) for c in items]
        valid = sorted([(c, v) for c, v in with_val if v is not None], key=lambda pair: pair[1], reverse=reverse)
        missing = [c for c, v in with_val if v is None]
        return [c for c, _ in valid] + missing

    def get_ordered_cases() -> list[dict[str, Any]]:
        return sort_cases([c for c in get_filtered_cases() if c["id"] not in state["excluded_ids"]])

    def _waterfall_case_options(chosen: list[dict[str, Any]]) -> dict[int, str]:
        lbl_map = build_compare_case_labels(
            chosen,
            context_cases=cases,
            include_case_id=True,
            include_app_name=False,
            ref_data=ref_data,
        )
        opts: dict[int, str] = {}
        for c in chosen:
            cid = int(c["id"])
            bd = c.get("pipeline_breakdown")
            tag = _BD_BADGE.get(bd["mode"], "") if bd else "no data"
            short = str((lbl_map.get(cid) or {}).get("short_label") or f"#{cid} {fg_title(c)}")
            opts[cid] = f"{short} [{tag}]"
        return opts

    def _props_cases_for_mode(chosen: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if cfg.chart_type == "waterfall" and cfg.waterfall_layout == "stepped":
            focus = pick_waterfall_case(chosen, cfg.waterfall_case_id)
            if focus is not None:
                return [focus]
        return chosen

    target_runs_per_case = int(proj.get("target_runs_per_case") or 3)
    preview_state: dict[str, Any] = {
        "seq": 0,
        "debounce_task": None,
        "host": None,
        "empty_lbl": None,
        "spinner": None,
        "has_rendered": False,
    }

    async def _run_preview_render(seq: int) -> None:
        host = preview_state["host"]
        empty_lbl = preview_state["empty_lbl"]
        spinner = preview_state["spinner"]
        if host is None or host.is_deleted:
            return
        chosen = get_ordered_cases()
        if not chosen:
            if spinner is not None and not spinner.is_deleted:
                spinner.set_visibility(False)
            host.set_visibility(False)
            if empty_lbl is not None and not empty_lbl.is_deleted:
                empty_lbl.set_visibility(True)
            return

        if empty_lbl is not None and not empty_lbl.is_deleted:
            empty_lbl.set_visibility(False)
        if not preview_state["has_rendered"] and spinner is not None and not spinner.is_deleted:
            spinner.set_visibility(True)

        cfg_snap = _snapshot_cfg(cfg)
        props_cases = _props_cases_for_mode(chosen)
        svg_key = _preview_cache_key(
            cfg_snap,
            chosen,
            total_measured=len(measured),
            target_runs_per_case=target_runs_per_case,
        )
        if (
            session_store is not None
            and session_store.get("last_svg_key") == svg_key
            and isinstance(session_store.get("last_svg"), str)
        ):
            preview_state["has_rendered"] = True
            if spinner is not None and not spinner.is_deleted:
                spinner.set_visibility(False)
            host.set_visibility(True)
            host._props["innerHTML"] = session_store["last_svg"]
            host.update()
            return

        try:
            svg_str, render_ms = await run.io_bound(
                _render_chart_svg_sync,
                cfg_snap,
                list(chosen),
                list(props_cases),
                ref_data,
                len(measured),
                target_runs_per_case,
                omnibus,
            )
        except Exception as exc:
            if seq == preview_state["seq"] and spinner is not None and not spinner.is_deleted:
                spinner.set_visibility(False)
            safe_notify(f"Chart render failed: {exc}", client=studio_client, type="negative")
            return
        # Latest-wins guard: discard stale renders if user changed another control
        if seq != preview_state["seq"] or host.is_deleted:
            return
        preview_state["has_rendered"] = True
        if session_store is not None:
            session_store["last_svg_key"] = svg_key
            session_store["last_svg"] = svg_str
        if spinner is not None and not spinner.is_deleted:
            spinner.set_visibility(False)
        host.set_visibility(True)
        host._props["innerHTML"] = svg_str
        host.update()
        services._record_profile(
            "chart_studio_render",
            {
                "chart_type": cfg_snap.chart_type,
                "cases": len(chosen),
                "render_ms": round(render_ms, 2),
                "svg_kb": round(len(svg_str.encode("utf-8")) / 1024.0, 1),
            },
        )

    def schedule_preview(*, debounce: bool = False) -> None:
        """Schedule a non-blocking in-place preview update (optionally debounced by 120 ms).

        Uses an asyncio task rather than ui.timer so calling schedule_preview() after a
        @ui.refreshable section refreshes (and deletes the triggering button's slot) never
        orphans or cancels the pending render.
        """
        prev_task = preview_state["debounce_task"]
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()
        preview_state["seq"] += 1
        seq = preview_state["seq"]
        delay_s = _DEBOUNCE_S if debounce else 0.0

        async def _debounced_kick() -> None:
            try:
                if delay_s > 0.0:
                    await asyncio.sleep(delay_s)
                if seq != preview_state["seq"]:
                    return
                await _run_preview_render(seq)
            except asyncio.CancelledError:
                return

        preview_state["debounce_task"] = background_tasks.create(_debounced_kick())

    def _nice_range_bounds(auto_lo: float, auto_hi: float, cur_lo: float, cur_hi: float, is_pct: bool) -> tuple[float, float, float]:
        raw_top = max(auto_hi * (1.15 if is_pct else 1.5), cur_hi, 10.0)
        if is_pct:
            raw_top = max(100.0, raw_top)
        if raw_top <= 20:
            step, mult = 0.5, 2.0
        elif raw_top <= 150:
            step, mult = 1.0, 10.0
        elif raw_top <= 1000:
            step, mult = 5.0, 25.0
        else:
            step, mult = 50.0, 250.0
        track_max = float(math.ceil(raw_top / mult) * mult)
        track_min = min(0.0, float(math.floor(min(auto_lo, cur_lo) / step) * step))
        return track_min, track_max, step

    with ui.row().classes("w-full min-h-0 flex-nowrap gap-0").style(f"height: {height_css};"):
        # 1. Left Control Sidebar (responsive width so dropdown labels stay fully readable)
        with ui.element("div").classes(
            "shrink-0 h-full overflow-y-auto p-3 space-y-2.5 ll-surface-alt ll-border-r"
        ).style("width: clamp(21.5rem, 23vw, 26rem);"):
                with ui.grid(columns=2).classes("w-full gap-2"):
                    chart_type_sel = ui.select(
                        {
                            "bars": "Horizontal Bars",
                            "vbars": "Vertical Bars",
                            "range": "Range Plot",
                            "scaling": "Scaling Curves (vs Multiplier)",
                            "scaling_bands": "Scaling CI Bands (vs Multiplier)",
                            "waterfall": "Pipeline Waterfall",
                            "pareto": "Pareto Frontier (2D Trade-off)",
                        },
                        value=cfg.chart_type,
                        label="Chart Template",
                        on_change=lambda e: _update("chart_type", e.value),
                    ).props("dense outlined").classes("col-span-2")

                    sort_sel = ui.select(
                        {
                            "asc": "Lowest First",
                            "desc": "Highest First",
                            "setting_order": "Setting Order (Defined)",
                            "id": "Test Case ID",
                        },
                        value=state["sort_order"],
                        label="Sort Order",
                        on_change=lambda e: _update("sort_order", e.value),
                    ).props("dense outlined")

                    ui.select(
                        CHART_THEME_LABELS,
                        value=resolve_chart_theme(cfg),
                        label="Chart Theme",
                        on_change=lambda e: _update("chart_theme", str(e.value)),
                    ).props("dense outlined")

                    scaling_group_sel = ui.select(
                        {
                            "auto": "Auto (Tech & Version / Config)",
                            "model_version": "Tech + Model Version",
                            "app_version": "Tech + App Version",
                            "quality_preset": "Tech + Quality Preset",
                            "capture_api": "Tech + Capture API",
                            "queue_target": "Tech + Queue Target",
                        },
                        value=cfg.scaling_group_by,
                        label="Series Grouping",
                        on_change=lambda e: _update("scaling_group_by", e.value),
                    ).props("dense outlined").classes("col-span-2")
                    scaling_group_sel.set_visibility(False)

                    scaling_curve_sel = ui.select(
                        {"smooth": "Smooth Curve", "linear": "Linear"},
                        value=cfg.scaling_curve_style,
                        label="Curve Style",
                        on_change=lambda e: _update("scaling_curve_style", e.value),
                    ).props("dense outlined")
                    scaling_curve_sel.set_visibility(False)

                    scaling_base_sel = ui.select(
                        {
                            "reference": "Ref Line (1×)",
                            "anchor": "Anchor at 1×",
                            "off": "Hide Baseline",
                        },
                        value=cfg.scaling_baseline_mode,
                        label="Baseline (1×)",
                        on_change=lambda e: _update("scaling_baseline_mode", e.value),
                    ).props("dense outlined")
                    scaling_base_sel.set_visibility(False)

                    wf_layout_sel = ui.select(
                        {
                            "stepped": "Stepped Waterfall (1 Case)",
                            "stacked": "Stacked Breakdown (Compare Cases)",
                        },
                        value=cfg.waterfall_layout,
                        label="Waterfall Layout",
                        on_change=lambda e: _update("waterfall_layout", e.value),
                    ).props("dense outlined").classes("col-span-2")
                    wf_layout_sel.set_visibility(False)

                    wf_case_sel = ui.select(
                        _waterfall_case_options(measured),
                        value=cfg.waterfall_case_id,
                        label="Focus Test Case",
                        on_change=lambda e: _update("waterfall_case_id", e.value),
                    ).props("dense outlined").classes("col-span-2")
                    wf_case_sel.set_visibility(False)

                    primary_sel = ui.select(
                        primary_opts,
                        value=cfg.metric,
                        label="Primary Metric (Bars)",
                        on_change=lambda e: _update("metric", e.value),
                    ).props("dense outlined").classes("col-span-2")

                @ui.refreshable
                def grouped_bars_section() -> None:
                    if cfg.chart_type != "bars":
                        return
                    compat = get_compatible_grouped_metrics(cfg.metric)
                    if not compat:
                        return
                    compat_opts = {m["key"]: m["label"] for m in compat}
                    cur_extras = resolve_additional_bar_metrics(cfg.metric, cfg.additional_bar_metrics)
                    cfg.additional_bar_metrics = list(cur_extras)
                    combos = get_quick_grouped_combos(cfg.metric)

                    def _on_extras_change(e: Any) -> None:
                        picked = resolve_additional_bar_metrics(cfg.metric, list(e.value or ()))
                        if len(e.value or ()) > MAX_ADDITIONAL_BAR_METRICS:
                            safe_notify(
                                f"Up to {MAX_ADDITIONAL_BAR_METRICS} additional bars allowed (max 4 per case).",
                                client=studio_client,
                                type="info",
                            )
                        _update("additional_bar_metrics", picked)

                    with ui.column().classes("w-full gap-1.5"):
                        ui.select(
                            compat_opts,
                            value=cur_extras,
                            multiple=True,
                            label="Additional Grouped Bars (same unit)",
                            on_change=_on_extras_change,
                        ).props("dense outlined use-chips options-dense").classes("w-full text-xs")

                        if combos or cur_extras:
                            with ui.row().classes("w-full items-center gap-1 flex-wrap"):
                                for c_lbl, c_keys in combos:
                                    is_active = tuple(cur_extras) == tuple(c_keys)

                                    def _pick_combo(keys: tuple[str, ...] = c_keys) -> None:
                                        _update("additional_bar_metrics", list(keys))

                                    ui.button(c_lbl, color=None, on_click=_pick_combo).props(
                                        "flat dense no-caps"
                                    ).classes("ll-chip-on" if is_active else "ll-chip-off")
                                if cur_extras:
                                    ui.button(
                                        "Clear",
                                        color=None,
                                        on_click=lambda: _update("additional_bar_metrics", []),
                                    ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.66rem] px-1.5")

                grouped_bars_section()

                with ui.grid(columns=2).classes("w-full gap-2"):
                    stage_sel = ui.select(
                        stage_opts,
                        value=cfg.latency_stage,
                        label="Latency Source",
                        on_change=lambda e: _update("latency_stage", e.value),
                    ).props("dense outlined").classes("col-span-2")

                    overlay_sel = ui.select(
                        overlay_opts,
                        value=cfg.overlay_metric,
                        label="Secondary Overlay (Axis 2)",
                        on_change=lambda e: _update("overlay_metric", e.value),
                    ).props("dense outlined").classes("col-span-2")

                    bar_style_sel = ui.select(
                        {"vendor": "Vendor Colors", "gray_fg_border": "Gray + Amber FG", "custom": "Custom Colors"},
                        value=cfg.bar_style,
                        label="Bar Style",
                        on_change=lambda e: _update("bar_style", e.value),
                    ).props("dense outlined").classes("col-span-2")

                    scaling_color_style_sel = ui.select(
                        {
                            "vendor": "Vendor Colors",
                            "palette": "Distinct Palette",
                            "custom": "Custom Colors",
                        },
                        value=cfg.scaling_color_style,
                        label="Color Style",
                        on_change=lambda e: _update("scaling_color_style", e.value),
                    ).props("dense outlined").classes("col-span-2")
                    scaling_color_style_sel.set_visibility(False)

                    bar_err_sel = ui.select(
                        {
                            "ci95": "95% CI (Cluster)",
                            "sd": "±1 SD (Samples)",
                            "both": "Both (95% CI + ±1 SD)",
                            "off": "Off",
                        },
                        value=cfg.bar_error_bars,
                        label="Error Bars",
                        on_change=lambda e: _update("bar_error_bars", e.value),
                    ).props("dense outlined").classes("col-span-2")

                bar_ci_txt_chk = ui.checkbox(
                    "Show ± 95% CI on value labels",
                    value=cfg.show_bar_ci_text,
                    on_change=lambda e: _update("show_bar_ci_text", bool(e.value)),
                ).props("dense").classes("text-xs ll-text")

                range_ci_chk = ui.checkbox(
                    "Show 95% CI ticks on SD column",
                    value=cfg.range_show_ci,
                    on_change=lambda e: _update("range_show_ci", bool(e.value)),
                ).props("dense").classes("text-xs ll-text")

                @ui.refreshable
                def bar_texture_and_labels_section() -> None:
                    if cfg.chart_type != "bars":
                        return
                    extras = resolve_additional_bar_metrics(cfg.metric, cfg.additional_bar_metrics)
                    active_metrics = [cfg.metric, *extras]
                    has_grouped = len(extras) > 0
                    tex_mode = str(cfg.subbar_texture_mode or "subtle").strip().lower()
                    if tex_mode not in SUBBAR_TEXTURE_MODE_OPTIONS:
                        tex_mode = "subtle"

                    with ui.column().classes("w-full gap-2"):
                        with ui.grid(columns=2 if has_grouped else 1).classes("w-full gap-2"):
                            ui.select(
                                VALUE_LABEL_PLACEMENT_OPTIONS,
                                value=str(cfg.bar_label_placement or "auto"),
                                label="Value Labels",
                                on_change=lambda e: _update("bar_label_placement", str(e.value or "auto")),
                            ).props("dense outlined")

                            if has_grouped:
                                ui.select(
                                    SUBBAR_TEXTURE_MODE_OPTIONS,
                                    value=tex_mode,
                                    label="Sub-Bar Texture",
                                    on_change=lambda e: _update("subbar_texture_mode", str(e.value or "subtle")),
                                ).props("dense outlined")

                        if has_grouped and tex_mode != "solid":
                            with ui.column().classes("w-full gap-1.5 p-2 rounded ll-surface-inset ll-border"):
                                cur_op = max(0.10, min(1.0, float(cfg.subbar_texture_opacity or 0.35)))
                                op_lbl = ui.label(
                                    f"Texture Opacity: {int(round(cur_op * 100))}%"
                                ).classes("text-[0.6875rem] ll-text-subtle ll-num")
                                op_slider = ui.slider(
                                    min=0.10,
                                    max=1.00,
                                    step=0.05,
                                    value=cur_op,
                                ).props("dense color=primary").classes("w-full px-1")

                                def _on_op_move(e: Any) -> None:
                                    if e.value is not None:
                                        cfg.subbar_texture_opacity = round(max(0.10, min(1.0, float(e.value))), 2)
                                        op_lbl.text = f"Texture Opacity: {int(round(cfg.subbar_texture_opacity * 100))}%"
                                        schedule_preview(debounce=True)

                                def _on_op_release(e: Any) -> None:
                                    val = e.args if isinstance(e.args, (int, float)) else op_slider.value
                                    if val is not None:
                                        cfg.subbar_texture_opacity = round(max(0.10, min(1.0, float(val))), 2)
                                        op_lbl.text = f"Texture Opacity: {int(round(cfg.subbar_texture_opacity * 100))}%"
                                        schedule_preview(debounce=False)

                                op_slider.on_value_change(_on_op_move)
                                op_slider.on("change", _on_op_release)

                                if tex_mode == "custom":
                                    while len(cfg.subbar_custom_patterns) < len(active_metrics):
                                        cfg.subbar_custom_patterns.append("none")
                                    with ui.grid(columns=2).classes("w-full gap-1.5 pt-1 ll-divider-t"):
                                        for s_idx, m_key in enumerate(active_metrics):
                                            m_lbl = str(METRIC_SPECS[m_key].get("short_label") or METRIC_SPECS[m_key]["label"])
                                            cur_pat = str(cfg.subbar_custom_patterns[s_idx] or "none")
                                            if cur_pat not in CUSTOM_HATCH_PATTERN_OPTIONS:
                                                cur_pat = "none"

                                            def _on_pat_change(e: Any, idx: int = s_idx) -> None:
                                                pats = list(cfg.subbar_custom_patterns)
                                                while len(pats) <= idx:
                                                    pats.append("none")
                                                pats[idx] = str(e.value or "none")
                                                _update("subbar_custom_patterns", pats)

                                            ui.select(
                                                CUSTOM_HATCH_PATTERN_OPTIONS,
                                                value=cur_pat,
                                                label=m_lbl,
                                                on_change=_on_pat_change,
                                            ).props("dense outlined options-dense").classes("text-xs")

                bar_texture_and_labels_section()

                @ui.refreshable
                def color_shift_section() -> None:
                    show_shift = (
                        (cfg.chart_type == "range")
                        or (cfg.chart_type in ("bars", "vbars") and cfg.bar_style == "vendor")
                        or (cfg.chart_type in ("scaling", "scaling_bands") and cfg.scaling_color_style == "vendor")
                    )
                    if not show_shift:
                        return
                    dir_labels = {
                        "hue": {-1: "− (Warmer / CCW)", 0: "± (Centered)", 1: "+ (Cooler / CW)"},
                        "saturation": {-1: "− (Desaturate)", 0: "± (Spread)", 1: "+ (Ramp Up)"},
                        "luminosity": {-1: "− (Darker)", 0: "± (Spread)", 1: "+ (Lighter)"},
                    }
                    active_dir_map = dir_labels.get(cfg.vendor_shift_mode, {-1: "−", 0: "±", 1: "+"})

                    with ui.column().classes(
                        "w-full gap-2 p-2.5 rounded ll-surface-inset ll-border"
                    ):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Procedural Color Shift").classes("ll-section-label")
                            ui.switch(
                                value=cfg.vendor_color_shift,
                                on_change=lambda e: _update("vendor_color_shift", bool(e.value)),
                            ).props("dense color=primary")

                        if cfg.vendor_color_shift:
                            with ui.column().classes("w-full gap-2 pt-1.5 ll-divider-t"):
                                ui.toggle(
                                    {"hue": "Hue", "saturation": "Saturation", "luminosity": "Luminosity"},
                                    value=cfg.vendor_shift_mode,
                                    on_change=lambda e: _update("vendor_shift_mode", e.value),
                                ).props("dense no-caps unelevated spread size=sm").classes("w-full text-[0.6875rem]")

                                with ui.column().classes("w-full gap-0.5"):
                                    dir_lbl = ui.label(
                                        f"Direction: {active_dir_map.get(int(cfg.vendor_shift_direction), '±')}"
                                    ).classes("text-[0.6875rem] ll-text-subtle ll-num")
                                    dir_slider = ui.slider(
                                        min=-1,
                                        max=1,
                                        step=1,
                                        value=int(cfg.vendor_shift_direction),
                                    ).props("dense snap markers color=primary").classes("w-full px-1")

                                with ui.column().classes("w-full gap-0.5"):
                                    mag_lbl = ui.label(
                                        f"Magnitude: {int(round(cfg.vendor_shift_magnitude * 100))}%"
                                    ).classes("text-[0.6875rem] ll-text-subtle ll-num")
                                    mag_slider = ui.slider(
                                        min=0.05,
                                        max=1.0,
                                        step=0.05,
                                        value=cfg.vendor_shift_magnitude,
                                    ).props("dense color=primary").classes("w-full px-1")

                                def _on_dir_move(e: Any) -> None:
                                    if e.value is not None:
                                        cfg.vendor_shift_direction = int(round(float(e.value)))
                                        dir_lbl.text = f"Direction: {active_dir_map.get(cfg.vendor_shift_direction, '±')}"
                                        schedule_preview(debounce=True)

                                def _on_dir_release(e: Any) -> None:
                                    val = e.args if isinstance(e.args, (int, float)) else dir_slider.value
                                    if val is not None:
                                        cfg.vendor_shift_direction = int(round(float(val)))
                                        dir_lbl.text = f"Direction: {active_dir_map.get(cfg.vendor_shift_direction, '±')}"
                                        schedule_preview(debounce=False)

                                def _on_mag_move(e: Any) -> None:
                                    if e.value is not None:
                                        cfg.vendor_shift_magnitude = round(float(e.value), 2)
                                        mag_lbl.text = f"Magnitude: {int(round(cfg.vendor_shift_magnitude * 100))}%"
                                        schedule_preview(debounce=True)

                                def _on_mag_release(e: Any) -> None:
                                    val = e.args if isinstance(e.args, (int, float)) else mag_slider.value
                                    if val is not None:
                                        cfg.vendor_shift_magnitude = round(float(val), 2)
                                        mag_lbl.text = f"Magnitude: {int(round(cfg.vendor_shift_magnitude * 100))}%"
                                        schedule_preview(debounce=False)

                                dir_slider.on_value_change(_on_dir_move)
                                dir_slider.on("change", _on_dir_release)
                                mag_slider.on_value_change(_on_mag_move)
                                mag_slider.on("change", _on_mag_release)

                color_shift_section()

                @ui.refreshable
                def scaling_custom_colors_section() -> None:
                    if cfg.chart_type not in ("scaling", "scaling_bands") or cfg.scaling_color_style != "custom":
                        return
                    chosen = get_ordered_cases()
                    if not chosen:
                        return
                    c_set, _ = get_combined_common_props(chosen, ref_data)
                    series_entries = list_scaling_series(chosen, c_set, cfg)
                    if not series_entries:
                        return

                    with ui.column().classes("w-full gap-2 p-2.5 rounded ll-surface-inset ll-border"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Series Colors").classes("ll-section-label")

                            def _reset_series_colors() -> None:
                                cfg.custom_series_colors.clear()
                                scaling_custom_colors_section.refresh()
                                schedule_preview(debounce=False)

                            ui.button("Reset", on_click=_reset_series_colors).props("flat dense no-caps").classes(
                                "ll-btn-ghost text-[0.6875rem] px-1.5"
                            )

                        for s_key, s_lbl, s_clr in series_entries:
                            with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                                ui.label(s_lbl).classes("text-xs ll-text min-w-0 truncate")

                                def _on_series_color(e: Any, sk: str = s_key) -> None:
                                    if e.value:
                                        cfg.custom_series_colors[sk] = str(e.value)
                                        schedule_preview(debounce=True)

                                ui.color_input(
                                    value=cfg.custom_series_colors.get(s_key, s_clr),
                                    on_change=_on_series_color,
                                ).props("dense outlined").classes("w-32 shrink-0 ll-num text-xs")

                scaling_custom_colors_section()

                @ui.refreshable
                def pareto_controls_section() -> None:
                    if cfg.chart_type != "pareto":
                        return
                    axis_opts = {k: v["label"] for k, v in PARETO_AXIS_METRICS.items()}
                    third_opts = {
                        "none": "None (Family Colors)",
                        "gpu_power_w": "Color by GPU Power (W)",
                        "weighted_score": "Color by Weighted Score",
                        "pareto_3d": "Highlight 3D Pareto Optimal (FPS + Lat + W)",
                    }
                    err_opts = {
                        "off": "Off",
                        "frontier": "Frontier Only",
                        "all": "All Cases",
                    }
                    uses_weighted = (
                        "weighted_score" in (cfg.pareto_x_metric, cfg.pareto_y_metric)
                        or cfg.pareto_third_dim == "weighted_score"
                    )
                    can_show_contours = is_laft_contour_pair(cfg.pareto_x_metric, cfg.pareto_y_metric)
                    uses_laft = (
                        "laft_ms" in (cfg.pareto_x_metric, cfg.pareto_y_metric)
                        or (bool(cfg.pareto_show_laft_contours) and can_show_contours)
                    )
                    laft_opts = {pk: str(LAFT_PRESETS[pk]["label"]) for pk in LAFT_PRESET_ORDER}

                    with ui.column().classes("w-full gap-2 p-2.5 rounded ll-surface-inset ll-border"):
                        ui.label("Pareto Frontier Axes & Encoding").classes("ll-section-label")
                        ui.select(
                            axis_opts,
                            value=cfg.pareto_x_metric,
                            label="X-Axis Metric",
                            on_change=lambda e: _update("pareto_x_metric", e.value),
                        ).props("dense outlined").classes("w-full")

                        ui.select(
                            axis_opts,
                            value=cfg.pareto_y_metric,
                            label="Y-Axis Metric",
                            on_change=lambda e: _update("pareto_y_metric", e.value),
                        ).props("dense outlined").classes("w-full")

                        ui.select(
                            third_opts,
                            value=cfg.pareto_third_dim,
                            label="3rd-Dimension Encoding",
                            on_change=lambda e: _update("pareto_third_dim", e.value),
                        ).props("dense outlined").classes("w-full")

                        if uses_laft:
                            ui.select(
                                laft_opts,
                                value=normalize_laft_preset(cfg.pareto_laft_preset),
                                label="LAFT Weight",
                                on_change=lambda e: _update("pareto_laft_preset", normalize_laft_preset(e.value)),
                            ).props("dense outlined").classes("w-full")

                        if uses_weighted:
                            def _norm_pct_text(wl: int, wf: int, wp: int) -> str:
                                tot = max(1, wl + wf + wp)
                                return (
                                    f"Normalized Weights: "
                                    f"Lat {round(100 * wl / tot)}% · "
                                    f"FPS {round(100 * wf / tot)}% · "
                                    f"Power {round(100 * wp / tot)}%"
                                )

                            with ui.column().classes("w-full gap-1.5 pt-1.5 ll-divider-t"):
                                norm_lbl = ui.label(
                                    _norm_pct_text(cfg.pareto_w_latency, cfg.pareto_w_fps, cfg.pareto_w_power)
                                ).classes("text-[0.6875rem] ll-text-subtle ll-num")

                                def _make_weight_slider(label_prefix: str, attr_name: str, init_val: int) -> None:
                                    with ui.column().classes("w-full gap-0.5"):
                                        lbl = ui.label(f"{label_prefix}: {init_val}%").classes(
                                            "text-[0.6875rem] ll-text-subtle ll-num"
                                        )
                                        sl = ui.slider(
                                            min=0,
                                            max=100,
                                            step=5,
                                            value=init_val,
                                        ).props("dense color=primary").classes("w-full px-1")

                                        def _on_move(e: Any) -> None:
                                            if e.value is None:
                                                return
                                            v = int(round(float(e.value)))
                                            setattr(cfg, attr_name, v)
                                            lbl.text = f"{label_prefix}: {v}%"
                                            norm_lbl.text = _norm_pct_text(
                                                cfg.pareto_w_latency, cfg.pareto_w_fps, cfg.pareto_w_power
                                            )
                                            schedule_preview(debounce=True)

                                        def _on_release(e: Any) -> None:
                                            val = e.args if isinstance(e.args, (int, float)) else sl.value
                                            if val is None:
                                                return
                                            v = int(round(float(val)))
                                            setattr(cfg, attr_name, v)
                                            lbl.text = f"{label_prefix}: {v}%"
                                            norm_lbl.text = _norm_pct_text(
                                                cfg.pareto_w_latency, cfg.pareto_w_fps, cfg.pareto_w_power
                                            )
                                            y_axis_range_section.refresh()
                                            schedule_preview(debounce=False)

                                        sl.on_value_change(_on_move)
                                        sl.on("change", _on_release)

                                _make_weight_slider("Latency Weight", "pareto_w_latency", int(cfg.pareto_w_latency))
                                _make_weight_slider("Effective FPS Weight", "pareto_w_fps", int(cfg.pareto_w_fps))
                                _make_weight_slider("GPU Power Weight", "pareto_w_power", int(cfg.pareto_w_power))

                        ui.select(
                            err_opts,
                            value=cfg.pareto_error_bars,
                            label="Latency Error Bars",
                            on_change=lambda e: _update("pareto_error_bars", e.value),
                        ).props("dense outlined").classes("w-full")

                        has_lat_axis = (
                            PARETO_AXIS_METRICS.get(cfg.pareto_x_metric, {}).get("is_latency", False)
                            or PARETO_AXIS_METRICS.get(cfg.pareto_y_metric, {}).get("is_latency", False)
                        )
                        if cfg.pareto_error_bars != "off" and has_lat_axis:
                            ui.select(
                                {
                                    "ci95": "95% CI (Cluster)",
                                    "sd": "±1 SD (Samples)",
                                    "both": "Both (95% CI + ±1 SD)",
                                },
                                value=cfg.pareto_error_bar_type,
                                label="Error Bar Metric",
                                on_change=lambda e: _update("pareto_error_bar_type", e.value),
                            ).props("dense outlined").classes("w-full")

                        with ui.column().classes("w-full gap-1 pt-1"):
                            if can_show_contours:
                                ui.switch(
                                    "Show LAFT Iso-Contours",
                                    value=bool(cfg.pareto_show_laft_contours),
                                    on_change=lambda e: _update("pareto_show_laft_contours", bool(e.value)),
                                ).props("dense size=xs").classes("text-xs ll-text")
                            ui.checkbox(
                                "Show Family Trajectories",
                                value=cfg.pareto_show_trajectories,
                                on_change=lambda e: _update("pareto_show_trajectories", bool(e.value)),
                            ).props("dense").classes("text-xs ll-text")
                            ui.checkbox(
                                "Show Baseline Crosshairs",
                                value=cfg.pareto_show_baseline,
                                on_change=lambda e: _update("pareto_show_baseline", bool(e.value)),
                            ).props("dense").classes("text-xs ll-text")
                            ui.checkbox(
                                "Show Callout Labels",
                                value=cfg.pareto_show_labels,
                                on_change=lambda e: _update("pareto_show_labels", bool(e.value)),
                            ).props("dense").classes("text-xs ll-text")

                pareto_controls_section()

                connect_chk = ui.checkbox(
                    "Connect overlay points with line",
                    value=cfg.connect_overlay,
                    on_change=lambda e: _update("connect_overlay", bool(e.value)),
                ).props("dense").classes("text-xs ll-text")
                connect_chk.set_visibility(False)

                scaling_opts_row = ui.column().classes("w-full gap-1")
                with scaling_opts_row:
                    ui.checkbox(
                        "Show point values",
                        value=cfg.scaling_show_values,
                        on_change=lambda e: _update("scaling_show_values", bool(e.value)),
                    ).props("dense").classes("text-xs ll-text")
                    scaling_bands_ci_txt_chk = ui.checkbox(
                        "Show ± 95% CI on data labels",
                        value=cfg.scaling_bands_show_ci_text,
                        on_change=lambda e: _update("scaling_bands_show_ci_text", bool(e.value)),
                    ).props("dense").classes("text-xs ll-text")
                    scaling_bands_center_chk = ui.checkbox(
                        "Show center trend line",
                        value=cfg.scaling_bands_show_center,
                        on_change=lambda e: _update("scaling_bands_show_center", bool(e.value)),
                    ).props("dense").classes("text-xs ll-text")
                    scaling_bands_opacity_box = ui.column().classes("w-full gap-0.5 pt-1")
                    with scaling_bands_opacity_box:
                        cfg.scaling_bands_opacity = min(0.15, max(0.0, round(float(cfg.scaling_bands_opacity), 2)))
                        ci_op_lbl = ui.label(
                            f"CI Band Opacity: {int(round(cfg.scaling_bands_opacity * 100))}%"
                        ).classes("text-[0.6875rem] ll-text-subtle ll-num")
                        ci_op_slider = ui.slider(
                            min=0.0,
                            max=0.15,
                            step=0.01,
                            value=cfg.scaling_bands_opacity,
                        ).props("dense color=primary").classes("w-full px-1")

                        def _on_ci_op_move(e: Any) -> None:
                            if e.value is not None:
                                cfg.scaling_bands_opacity = round(float(e.value), 2)
                                ci_op_lbl.text = f"CI Band Opacity: {int(round(cfg.scaling_bands_opacity * 100))}%"
                                schedule_preview(debounce=True)

                        def _on_ci_op_release(e: Any) -> None:
                            val = e.args if isinstance(e.args, (int, float)) else ci_op_slider.value
                            if val is not None:
                                cfg.scaling_bands_opacity = round(float(val), 2)
                                ci_op_lbl.text = f"CI Band Opacity: {int(round(cfg.scaling_bands_opacity * 100))}%"
                                schedule_preview(debounce=False)

                        ci_op_slider.on_value_change(_on_ci_op_move)
                        ci_op_slider.on("change", _on_ci_op_release)
                scaling_opts_row.set_visibility(False)

                @ui.refreshable
                def y_axis_range_section() -> None:
                    chosen = get_ordered_cases()
                    if not chosen or cfg.chart_type not in ("vbars", "range", "scaling", "scaling_bands", "pareto"):
                        return
                    c_set, _ = get_combined_common_props(chosen, ref_data)
                    auto_lims = compute_auto_y_limits(chosen, c_set, cfg)
                    if not auto_lims:
                        return
                    auto_lo, auto_hi = auto_lims
                    cur_lo = float(cfg.y_min) if cfg.y_min is not None else auto_lo
                    cur_hi = float(cfg.y_max) if cfg.y_max is not None else auto_hi
                    if cfg.chart_type == "pareto":
                        p_spec = PARETO_AXIS_METRICS.get(cfg.pareto_y_metric, PARETO_AXIS_METRICS["latency_geomean_ms"])
                        unit = str(p_spec.get("unit") or "").strip()
                        is_pct = cfg.pareto_y_metric == "weighted_score"
                    else:
                        spec = METRIC_SPECS[cfg.metric]
                        unit = spec["suffix"].strip()
                        is_pct = bool(spec.get("pct_scale"))
                    is_custom = cfg.y_min is not None or cfg.y_max is not None
                    track_min, track_max, step = _nice_range_bounds(
                        auto_lo, auto_hi, cur_lo, cur_hi, is_pct
                    )
                    syncing = {"flag": False}

                    with ui.column().classes("w-full gap-1.5 pt-2 pb-1 ll-divider-t"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(f"Y-Axis Range ({unit})" if unit else "Y-Axis Range").classes(
                                "ll-section-label"
                            )
                            if is_custom:
                                def reset_y_auto() -> None:
                                    cfg.y_min = None
                                    cfg.y_max = None
                                    y_axis_range_section.refresh()
                                    schedule_preview(debounce=False)

                                ui.button("Auto", on_click=reset_y_auto).props("flat dense no-caps").classes(
                                    "ll-btn-ghost text-[0.6875rem] px-1.5"
                                )

                        range_slider = ui.range(
                            min=track_min,
                            max=track_max,
                            step=step,
                            value={"min": round(cur_lo, 1), "max": round(cur_hi, 1)},
                        ).props("dense color=primary").classes("w-full px-1")

                        with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                            min_in = ui.number(
                                value=round(cur_lo, 1),
                                step=step,
                                format="%.1f" if step < 1 else "%.0f",
                            ).props(f'dense outlined input-class="text-center ll-num" suffix="{unit}"').classes("flex-1 min-w-0")
                            ui.label("–").classes("ll-text-muted text-xs shrink-0")
                            max_in = ui.number(
                                value=round(cur_hi, 1),
                                step=step,
                                format="%.1f" if step < 1 else "%.0f",
                            ).props(f'dense outlined input-class="text-center ll-num" suffix="{unit}"').classes("flex-1 min-w-0")

                        def _on_slider_move(e: Any) -> None:
                            if syncing["flag"] or not isinstance(e.value, dict):
                                return
                            syncing["flag"] = True
                            try:
                                lo = round(float(e.value.get("min", cur_lo)), 1)
                                hi = round(float(e.value.get("max", cur_hi)), 1)
                                min_in.value = lo
                                max_in.value = hi
                            finally:
                                syncing["flag"] = False

                        def _on_slider_release(e: Any) -> None:
                            val = e.args if isinstance(e.args, dict) else range_slider.value
                            if not isinstance(val, dict):
                                return
                            lo = round(float(val.get("min", cur_lo)), 1)
                            hi = round(float(val.get("max", cur_hi)), 1)
                            if hi <= lo:
                                hi = round(lo + step, 1)
                            cfg.y_min = lo
                            cfg.y_max = hi
                            y_axis_range_section.refresh()
                            schedule_preview(debounce=True)

                        def _on_number_edit(_e: Any) -> None:
                            if syncing["flag"]:
                                return
                            try:
                                lo = float(min_in.value) if min_in.value is not None else auto_lo
                                hi = float(max_in.value) if max_in.value is not None else auto_hi
                            except (TypeError, ValueError):
                                return
                            if hi <= lo:
                                return
                            cfg.y_min = round(lo, 1)
                            cfg.y_max = round(hi, 1)
                            if hi > track_max or lo < track_min:
                                y_axis_range_section.refresh()
                            else:
                                syncing["flag"] = True
                                try:
                                    range_slider.value = {"min": cfg.y_min, "max": cfg.y_max}
                                finally:
                                    syncing["flag"] = False
                            schedule_preview(debounce=True)

                        range_slider.on_value_change(_on_slider_move)
                        range_slider.on("change", _on_slider_release)
                        min_in.on_value_change(_on_number_edit)
                        max_in.on_value_change(_on_number_edit)

                y_axis_range_section()

                title_in = ui.input(
                    "Chart Title", value=cfg.title, on_change=lambda e: _update("title", e.value)
                ).props("dense outlined").classes("w-full")

                def _reset_title_auto() -> None:
                    state["title_is_custom"] = False
                    auto_title = build_default_chart_title(proj["name"], cfg)
                    cfg.title = auto_title
                    state["suppress_update"] = True
                    try:
                        title_in.value = auto_title
                    finally:
                        state["suppress_update"] = False
                    reset_title_btn.set_visibility(False)
                    schedule_preview(debounce=False)

                with title_in.add_slot("append"):
                    reset_title_btn = (
                        ui.button("Auto", on_click=_reset_title_auto)
                        .props("flat dense no-caps")
                        .classes("ll-btn-ghost text-[0.6875rem] px-1")
                    )
                    reset_title_btn.tooltip("Reset to automatic metric-based title")
                    reset_title_btn.set_visibility(bool(state.get("title_is_custom", False)))

                ui.select(
                    {"auto": "Auto (Pill Badges)", "custom": "Custom Text"},
                    value=cfg.subtitle_mode,
                    label="Subtitle Mode",
                    on_change=lambda e: _update("subtitle_mode", e.value),
                ).props("dense outlined").classes("w-full")

                @ui.refreshable
                def pill_groups_section() -> None:
                    if cfg.subtitle_mode != "auto":
                        return
                    with ui.column().classes("w-full gap-1"):
                        ui.label("Visible Pill Groups").classes("text-[0.6875rem] ll-text-subtle")
                        with ui.row().classes("w-full gap-1 flex-wrap"):
                            groups_to_show = list(PILL_GROUPS)
                            if any(isinstance(c.get("sc_telemetry_summary"), dict) for c in measured):
                                groups_to_show.extend(OPTIONAL_PILL_GROUPS)
                            for gid, glabel in groups_to_show:
                                is_on = gid in cfg.pill_groups

                                def _toggle_grp(group_id: str = gid) -> None:
                                    cfg.pill_groups.symmetric_difference_update({group_id})
                                    pill_groups_section.refresh()
                                    schedule_preview(debounce=False)

                                ui.button(glabel, color=None, on_click=_toggle_grp).props(
                                    "flat dense no-caps"
                                ).classes("ll-chip-on" if is_on else "ll-chip-off")
                        if "app_settings" in cfg.pill_groups:
                            ui.select(
                                SETTINGS_DISPLAY_OPTIONS,
                                value=cfg.settings_display,
                                label="Settings Display",
                                on_change=lambda e: _update("settings_display", str(e.value)),
                            ).props("dense outlined options-dense").classes("w-full text-xs mt-1")

                pill_groups_section()

                subtitle_in = ui.textarea(
                    "Custom Subtitle", value=cfg.subtitle, on_change=lambda e: _update("subtitle", e.value)
                ).props("dense outlined rows=2").classes("w-full")
                subtitle_in.set_visibility(cfg.subtitle_mode == "custom")

                async def _export_chart(fmt: str) -> None:
                    client = current_client() or studio_client
                    chosen = get_ordered_cases()
                    if not chosen:
                        safe_notify("Select at least one test case.", client=client, type="warning")
                        return
                    cfg_snap = _snapshot_cfg(cfg)
                    props_cases = _props_cases_for_mode(chosen)
                    try:
                        payload = await run.io_bound(
                            _export_chart_bytes_sync,
                            fmt,
                            cfg_snap,
                            list(chosen),
                            list(props_cases),
                            ref_data,
                            len(measured),
                            target_runs_per_case,
                            omnibus,
                        )
                    except Exception as exc:
                        safe_notify(f"Chart export failed: {exc}", client=client, type="negative")
                        return
                    if client is not None and getattr(client, "is_deleted", False):
                        return
                    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", proj["name"]).strip("_") or "chart"
                    if cfg_snap.chart_type == "waterfall":
                        suffix = f"waterfall_{cfg_snap.waterfall_layout}"
                    elif cfg_snap.chart_type == "scaling":
                        suffix = f"scaling_{cfg_snap.metric}"
                    elif cfg_snap.chart_type == "scaling_bands":
                        suffix = f"scaling_bands_{cfg_snap.metric}"
                    elif cfg_snap.chart_type == "pareto":
                        suffix = f"pareto_{cfg_snap.pareto_x_metric}_vs_{cfg_snap.pareto_y_metric}"
                    else:
                        suffix = cfg_snap.chart_type
                    try:
                        if client is not None:
                            with client:
                                ui.download(payload, filename=f"back_porch_{safe_name}_{suffix}.{fmt}")
                        else:
                            ui.download(payload, filename=f"back_porch_{safe_name}_{suffix}.{fmt}")
                    except RuntimeError:
                        pass

                with ui.row().classes("w-full gap-1.5 flex-nowrap"):
                    ui.button(
                        "PNG (300 DPI)", icon="download", on_click=lambda: _export_chart("png")
                    ).props("dense no-caps").classes("flex-1 ll-btn-primary text-xs")
                    ui.button(
                        "SVG", icon="code", color=None, on_click=lambda: _export_chart("svg")
                    ).props("dense no-caps").classes("shrink-0 ll-btn-secondary text-xs px-2.5")

                @ui.refreshable
                def filters_section() -> None:
                    has_active = any(state["filters"].values()) or (has_baselines and not state["include_baseline"])
                    with ui.row().classes("w-full items-center justify-between pt-2.5 ll-divider-t"):
                        ui.label("Condition Filters").classes("ll-section-label")
                        if has_active:
                            def clear_filters() -> None:
                                for s in state["filters"].values():
                                    s.clear()
                                state["include_baseline"] = True
                                _sync(refresh_filters=True)

                            ui.button("Clear Filters", on_click=clear_filters).props("flat dense no-caps").classes(
                                "text-[0.6875rem] ll-text-warning"
                            )

                    pill_on = "ll-chip-on"
                    pill_off = "ll-chip-off"

                    for key, label in _FACET_SPECS:
                        if vals := available_facets.get(key):
                            if key == "stimulus" and len(vals) <= 1:
                                continue
                            with ui.column().classes("w-full gap-1"):
                                ui.label(label).classes("text-[0.6875rem] ll-text-subtle")
                                with ui.row().classes("w-full gap-1 flex-wrap"):
                                    for v in vals:
                                        def toggle_facet(k: str = key, val: str = v) -> None:
                                            state["filters"][k].symmetric_difference_update({val})
                                            _sync(refresh_filters=True)

                                        ui.button(v, color=None, on_click=toggle_facet).props("flat dense no-caps").classes(
                                            pill_on if v in state["filters"][key] else pill_off
                                        )

                        if key == "app" and has_baselines:
                            with ui.column().classes("w-full gap-1"):
                                ui.label("Baseline Reference").classes("text-[0.6875rem] ll-text-subtle")

                                def toggle_baseline() -> None:
                                    state["include_baseline"] = not state["include_baseline"]
                                    _sync(refresh_filters=True)

                                ui.button("Include Baseline", color=None, on_click=toggle_baseline).props(
                                    "flat dense no-caps"
                                ).classes((pill_on if state["include_baseline"] else pill_off) + " w-fit")

                filters_section()

        # 2. Center: Live Preview (persistent in-place SVG host — never torn down on toggles)
        with ui.element("div").classes(
            "flex-1 min-w-0 h-full overflow-auto ll-surface-inset p-4 flex items-center justify-center"
        ):
            preview_state["spinner"] = ui.spinner(size="md", color="primary")
            preview_state["empty_lbl"] = ui.label("Select at least one test case.").classes(
                "ll-text-muted py-16 text-sm"
            )
            preview_state["empty_lbl"].set_visibility(False)
            preview_host_cls = (
                "ll-chart-preview ll-chart-preview--checkerboard"
                if is_transparent_chart_theme(cfg)
                else "ll-chart-preview"
            )
            preview_state["host"] = ui.element("div").classes(preview_host_cls)

            # Instant 0-ms restore when returning to Chart Studio with unchanged data & config
            init_chosen = get_ordered_cases()
            init_key = (
                _preview_cache_key(
                    _snapshot_cfg(cfg),
                    init_chosen,
                    total_measured=len(measured),
                    target_runs_per_case=target_runs_per_case,
                )
                if init_chosen
                else None
            )
            if (
                init_chosen
                and session_store is not None
                and session_store.get("last_svg_key") == init_key
                and isinstance(session_store.get("last_svg"), str)
            ):
                preview_state["has_rendered"] = True
                preview_state["spinner"].set_visibility(False)
                preview_state["host"]._props["innerHTML"] = session_store["last_svg"]
                preview_state["host"].set_visibility(True)
            else:
                preview_state["host"].set_visibility(False)
                schedule_preview(debounce=False)

        # 3. Right Sidebar: Matching Cases
        with ui.element("div").classes(
            "shrink-0 h-full overflow-y-auto p-3 space-y-2 ll-surface-alt ll-border-l"
        ).style("width: clamp(19.5rem, 21vw, 24rem);"):
                @ui.refreshable
                def cases_editor() -> None:
                    filtered = sort_cases(get_filtered_cases())
                    active_cases = [c for c in filtered if c["id"] not in state["excluded_ids"]]
                    c_set, _ = get_combined_common_props(active_cases or filtered, ref_data)
                    show_colors = cfg.chart_type in ("bars", "vbars") and cfg.bar_style == "custom"
                    is_stepped_wf = cfg.chart_type == "waterfall" and cfg.waterfall_layout == "stepped"
                    show_case_labels = not is_stepped_wf and cfg.chart_type not in ("scaling", "scaling_bands")

                    with ui.row().classes("w-full items-center justify-between pb-1.5 ll-divider-b"):
                        ui.label(f"Matching Cases ({len(active_cases)}/{len(filtered)})").classes("ll-section-label")

                        def reset_labels() -> None:
                            cfg.custom_labels.clear()
                            cases_editor.refresh()
                            schedule_preview(debounce=False)

                        ui.button("Reset Labels", on_click=reset_labels).props("flat dense no-caps").classes(
                            "ll-btn-ghost text-[0.6875rem] px-1.5"
                        )

                    if not filtered:
                        ui.label("No test cases match the active filters.").classes("text-xs ll-text-warning py-2")
                        return

                    studio_lbl_map = build_compare_case_labels(
                        filtered,
                        context_cases=cases,
                        include_case_id=True,
                        include_app_name=False,
                        ref_data=ref_data,
                    )
                    with ui.column().classes("w-full gap-0"):
                        for tc in filtered:
                            cid = tc["id"]
                            included = cid not in state["excluded_ids"]
                            default_lbl = "\n".join(case_label_lines(tc, c_set))
                            current_lbl = cfg.custom_labels.get(cid, default_lbl)
                            m_str = format_metric(
                                extract_metric(tc, cfg.metric, cfg.latency_stage), cfg.metric, with_suffix=True
                            )
                            bd = tc.get("pipeline_breakdown")
                            bd_tag = _BD_BADGE.get(bd["mode"], "") if bd else ""
                            cb_short = str((studio_lbl_map.get(int(cid)) or {}).get("short_label") or f"#{cid} {fg_title(tc)}")

                            with ui.column().classes("w-full py-2 ll-divider-b last:border-b-0 gap-1.5"):
                                with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                                    def on_toggle(e: Any, case_id: int = cid) -> None:
                                        (state["excluded_ids"].discard if e.value else state["excluded_ids"].add)(case_id)
                                        _sync()

                                    cb_el = ui.checkbox(
                                        f"{cb_short} ({m_str})", value=included, on_change=on_toggle
                                    ).props("dense").classes("text-xs ll-text min-w-0 truncate")
                                    if cfg.chart_type == "pareto":
                                        pt_tip = build_pareto_point_tooltip(
                                            tc,
                                            laft_preset=cfg.pareto_laft_preset,
                                            latency_stage=cfg.latency_stage,
                                        )
                                        if pt_tip:
                                            cb_el.tooltip(pt_tip)

                                    if "author" not in c_set and tc.get("author_name"):
                                        ui.label(str(tc["author_name"])).classes(
                                            "ll-tag ll-tag-neutral text-[0.625rem] shrink-0"
                                        )

                                    if cfg.chart_type == "waterfall" and bd_tag:
                                        badge_cls = (
                                            "ll-badge-ok"
                                            if bd["mode"] == "PAIRED"
                                            else "ll-badge-info"
                                            if bd["mode"] == "PM_ONLY"
                                            else "ll-badge-neutral"
                                        )
                                        ui.label(bd_tag).classes(f"ll-badge ll-num shrink-0 {badge_cls}")

                                    if is_stepped_wf and included:
                                        is_focused = cfg.waterfall_case_id == cid

                                        def focus_case(case_id: int = cid) -> None:
                                            cfg.waterfall_case_id = case_id
                                            state["suppress_update"] = True
                                            try:
                                                wf_case_sel.value = case_id
                                            finally:
                                                state["suppress_update"] = False
                                            cases_editor.refresh()
                                            schedule_preview(debounce=False)

                                        ui.button(
                                            "Focused" if is_focused else "Focus",
                                            on_click=focus_case,
                                        ).props("flat dense no-caps").classes(
                                            "text-[0.6875rem] shrink-0 "
                                            + ("ll-text-positive font-semibold" if is_focused else "ll-text-accent")
                                        )

                                    if show_colors:
                                        def on_color(e: Any, case_id: int = cid) -> None:
                                            cfg.custom_colors[case_id] = e.value
                                            schedule_preview(debounce=True)

                                        ui.color_input(
                                            value=cfg.custom_colors.get(cid, bar_color_for_case(tc)),
                                            on_change=on_color,
                                        ).props("dense outlined").classes("w-36 shrink-0 ll-num text-xs")

                                if included and show_case_labels:
                                    def on_label_change(e: Any, case_id: int = cid) -> None:
                                        cfg.custom_labels[case_id] = e.value
                                        schedule_preview(debounce=True)

                                    ui.textarea(value=current_lbl, on_change=on_label_change).props(
                                        "dense outlined autogrow"
                                    ).classes("w-full text-[0.6875rem] ll-num")

                cases_editor()

        def _sync_waterfall_selector(chosen: list[dict[str, Any]]) -> None:
            opts = _waterfall_case_options(chosen)
            wf_case_sel.options = opts
            if cfg.waterfall_case_id not in opts:
                picked = pick_waterfall_case(chosen)
                cfg.waterfall_case_id = picked["id"] if picked else (next(iter(opts)) if opts else None)
            state["suppress_update"] = True
            try:
                wf_case_sel.value = cfg.waterfall_case_id
                wf_case_sel.update()
            finally:
                state["suppress_update"] = False

        def _sync(refresh_filters: bool = False) -> None:
            chosen = get_ordered_cases()
            _sync_waterfall_selector(chosen)
            if chosen and cfg.subtitle_mode == "auto":
                _, new_headers = get_combined_common_props(_props_cases_for_mode(chosen), ref_data)
                cfg.subtitle = " · ".join(new_headers)
                state["suppress_update"] = True
                try:
                    subtitle_in.value = cfg.subtitle
                finally:
                    state["suppress_update"] = False
            if refresh_filters:
                filters_section.refresh()
            scaling_custom_colors_section.refresh()
            y_axis_range_section.refresh()
            cases_editor.refresh()
            schedule_preview(debounce=refresh_filters)

        def _apply_control_visibility() -> None:
            is_waterfall = cfg.chart_type == "waterfall"
            is_scaling = cfg.chart_type in ("scaling", "scaling_bands")
            is_scaling_bands = cfg.chart_type == "scaling_bands"
            is_pareto = cfg.chart_type == "pareto"
            is_bar_mode = cfg.chart_type in ("bars", "vbars")
            p_uses_lat = pareto_uses_latency(cfg)

            wf_layout_sel.set_visibility(is_waterfall)
            wf_case_sel.set_visibility(is_waterfall and cfg.waterfall_layout == "stepped")
            scaling_group_sel.set_visibility(is_scaling)
            scaling_curve_sel.set_visibility(is_scaling)
            scaling_base_sel.set_visibility(is_scaling)
            scaling_opts_row.set_visibility(is_scaling)
            scaling_bands_ci_txt_chk.set_visibility(is_scaling_bands and cfg.scaling_show_values)
            scaling_bands_center_chk.set_visibility(is_scaling_bands)
            scaling_bands_opacity_box.set_visibility(is_scaling_bands)
            sort_sel.set_visibility(
                not is_scaling and not is_pareto and not (is_waterfall and cfg.waterfall_layout == "stepped")
            )
            primary_sel.set_visibility(not is_waterfall and not is_pareto)
            primary_sel.props(
                f'label="{"Y-Axis Metric" if (is_scaling or cfg.chart_type == "range") else "Primary Metric (Bars)"}"'
            )
            primary_sel.update()
            bar_style_sel.set_visibility(is_bar_mode)
            scaling_color_style_sel.set_visibility(is_scaling)
            is_lat_metric = METRIC_SPECS[cfg.metric]["is_latency"]
            has_grouped_bars = cfg.chart_type == "bars" and bool(
                resolve_additional_bar_metrics(cfg.metric, cfg.additional_bar_metrics)
            )
            bar_err_sel.set_visibility(is_bar_mode and (is_lat_metric or has_grouped_bars))
            bar_ci_txt_chk.set_visibility((is_bar_mode or cfg.chart_type == "range") and (is_lat_metric or has_grouped_bars))
            range_ci_chk.set_visibility(cfg.chart_type == "range" and is_lat_metric)
            overlay_sel.set_visibility((is_bar_mode or cfg.chart_type == "range") and not has_grouped_bars)
            stage_sel.set_visibility(
                (is_pareto and p_uses_lat)
                or (
                    not is_waterfall
                    and not is_pareto
                    and (
                        METRIC_SPECS[cfg.metric]["is_latency"]
                        or "laft_ms" in cfg.additional_bar_metrics
                        or cfg.metric == "laft_ms"
                    )
                )
            )
            connect_chk.set_visibility(cfg.chart_type in ("vbars", "range") and cfg.overlay_metric != "none")
            subtitle_in.set_visibility(cfg.subtitle_mode == "custom")
            host_el = preview_state.get("host")
            if host_el is not None and not getattr(host_el, "is_deleted", False):
                if is_transparent_chart_theme(cfg):
                    host_el.classes(add="ll-chart-preview--checkerboard")
                else:
                    host_el.classes(remove="ll-chart-preview--checkerboard")

        def _update(key: str, value: Any) -> None:
            if state["suppress_update"]:
                return
            if key == "sort_order":
                state["sort_order"] = value
            elif key == "chart_theme":
                cfg.chart_theme = str(value)
                cfg.dark_mode = str(value) != CHART_THEME_LIGHT
            else:
                setattr(cfg, key, value)
                if key == "pareto_laft_preset" and isinstance(session_store, dict):
                    session_store["laft_preset"] = normalize_laft_preset(value)

            if key == "subbar_texture_mode":
                mode_k = str(value or "subtle").strip().lower()
                if mode_k in DEFAULT_TEXTURE_OPACITY_BY_MODE and mode_k != "solid":
                    cfg.subbar_texture_opacity = float(DEFAULT_TEXTURE_OPACITY_BY_MODE[mode_k])
            if key == "metric":
                cfg.additional_bar_metrics = resolve_additional_bar_metrics(
                    cfg.metric, cfg.additional_bar_metrics
                )
            if key == "additional_bar_metrics" and cfg.additional_bar_metrics:
                cfg.overlay_metric = "none"
                state["suppress_update"] = True
                try:
                    overlay_sel.value = "none"
                finally:
                    state["suppress_update"] = False

            if key == "title":
                auto_title = build_default_chart_title(proj["name"], cfg)
                is_custom = str(value or "") != auto_title
                state["title_is_custom"] = is_custom
                reset_title_btn.set_visibility(is_custom)

            if key in {
                "chart_type",
                "metric",
                "additional_bar_metrics",
                "latency_stage",
                "pareto_x_metric",
                "pareto_y_metric",
                "pareto_laft_preset",
            }:
                cfg.y_min = None
                cfg.y_max = None

            if key == "overlay_metric" and value != "none" and cfg.chart_type == "bars":
                cfg.chart_type = "vbars"
                state["suppress_update"] = True
                try:
                    chart_type_sel.value = "vbars"
                finally:
                    state["suppress_update"] = False
                cfg.y_min = None
                cfg.y_max = None
            if key == "chart_type" and value == "waterfall":
                _sync_waterfall_selector(get_ordered_cases())

            if not state.get("title_is_custom", False) and key in {
                "chart_type",
                "metric",
                "additional_bar_metrics",
                "latency_stage",
                "overlay_metric",
                "waterfall_layout",
                "pareto_x_metric",
                "pareto_y_metric",
                "pareto_laft_preset",
            }:
                auto_title = build_default_chart_title(proj["name"], cfg)
                if cfg.title != auto_title:
                    cfg.title = auto_title
                    state["suppress_update"] = True
                    try:
                        title_in.value = auto_title
                    finally:
                        state["suppress_update"] = False

            _apply_control_visibility()

            if key in {"subtitle_mode", "settings_display"}:
                pill_groups_section.refresh()
            if key in {"chart_type", "metric", "additional_bar_metrics"}:
                grouped_bars_section.refresh()
            if key in {"chart_type", "metric", "additional_bar_metrics", "subbar_texture_mode", "bar_label_placement"}:
                bar_texture_and_labels_section.refresh()
            if key in {
                "chart_type",
                "pareto_x_metric",
                "pareto_y_metric",
                "pareto_third_dim",
                "pareto_error_bars",
                "pareto_show_laft_contours",
                "pareto_laft_preset",
            }:
                pareto_controls_section.refresh()
            if key in {
                "chart_type",
                "bar_style",
                "scaling_color_style",
                "vendor_color_shift",
                "vendor_shift_mode",
                "vendor_shift_direction",
            }:
                color_shift_section.refresh()
            if key in {
                "chart_type",
                "scaling_color_style",
                "scaling_group_by",
                "metric",
                "latency_stage",
                "dark_mode",
                "chart_theme",
            }:
                scaling_custom_colors_section.refresh()
            if key in {
                "chart_type",
                "metric",
                "latency_stage",
                "bar_error_bars",
                "range_show_ci",
                "scaling_baseline_mode",
                "scaling_group_by",
                "overlay_metric",
                "pareto_x_metric",
                "pareto_y_metric",
                "pareto_error_bars",
                "pareto_error_bar_type",
                "pareto_laft_preset",
            }:
                y_axis_range_section.refresh()
            if key in {
                "chart_type",
                "waterfall_layout",
                "waterfall_case_id",
                "bar_style",
                "sort_order",
                "metric",
                "latency_stage",
                "pareto_laft_preset",
            }:
                cases_editor.refresh()
            schedule_preview(debounce=key in {"title", "subtitle"})

        _apply_control_visibility()

    return True
