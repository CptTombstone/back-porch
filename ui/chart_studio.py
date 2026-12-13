from __future__ import annotations

import io
import re
from typing import Any

from matplotlib.figure import Figure
from nicegui import ui

from ui.chart_renderers import (
    ChartConfig,
    METRIC_SPECS,
    PillItem,
    TELEMETRY_KEYS,
    build_omnibus_pills,
    case_facets,
    case_label_lines,
    draw_chart,
    extract_metric,
    figure_size,
    format_metric,
    get_combined_common_props,
    pick_waterfall_case,
)
from ui.helpers import bar_color_for_case, fg_title


_FACET_SPECS = [
    ("app", "Application"),
    ("stimulus", "Input Stimulus"),
    ("fg_tech", "FG / Warp Tech"),
    ("app_version", "App Version"),
    ("model_version", "Model Version"),
    ("factor", "Factor / Mode"),
    ("capture_api", "Capture API"),
    ("queue_target", "Queue Target"),
]
_FG_FACET_KEYS = tuple(k for k, _ in _FACET_SPECS if k not in ("app", "stimulus"))

_BD_BADGE = {
    "PAIRED": "OSLTT+PM",
    "PM_ONLY": "PM-only",
    "OSLTT_ONLY": "OSLTT-only",
}


def open_chart_studio(
    proj: dict[str, Any],
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
    omnibus: dict[str, Any] | None = None,
) -> None:
    """Open the Matplotlib Chart Studio & PNG Export modal."""
    measured = [c for c in cases if c["stats"].get("geomean") is not None]
    if not measured:
        ui.notify("Import at least one OSLTT or PresentMon run before opening Chart Studio.", type="warning")
        return

    has_baselines = any(not c.get("fg_technology") for c in measured)
    facets_by_id = {c["id"]: case_facets(c) for c in measured}
    available_facets = {
        key: vals
        for key, _ in _FACET_SPECS
        if (vals := sorted({facets_by_id[c["id"]][key] for c in measured if key in facets_by_id[c["id"]]}))
    }

    _, header_labels = get_combined_common_props(measured, ref_data)
    primary_opts = {k: v["label"] for k, v in METRIC_SPECS.items()}
    overlay_opts = {"none": "None"} | {k: METRIC_SPECS[k]["label"] for k in TELEMETRY_KEYS}
    stage_opts = {
        "AUTO": "Auto (Best Available)",
        "END_TO_END": "Hardware E2E (OSLTT)",
        "PC_LATENCY": "Software PC Latency (PM / CFX)",
    }

    default_wf_case = pick_waterfall_case(measured)
    cfg = ChartConfig(
        title=f"{proj['name']} — Latency Comparison",
        subtitle=" · ".join(header_labels),
        waterfall_case_id=default_wf_case["id"] if default_wf_case else None,
        custom_colors={c["id"]: bar_color_for_case(c) for c in measured},
    )
    state: dict[str, Any] = {
        "sort_order": "asc",
        "filters": {key: set() for key, _ in _FACET_SPECS},
        "include_baseline": True,
        "excluded_ids": set(),
    }

    def get_filtered_cases() -> list[dict[str, Any]]:
        app_filter = state["filters"]["app"]
        stim_filter = state["filters"]["stimulus"]
        result = []
        for c in measured:
            cf = facets_by_id[c["id"]]
            if app_filter and cf.get("app") not in app_filter:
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
        reverse = state["sort_order"] == "desc"
        with_val = [(c, extract_metric(c, cfg.metric, cfg.latency_stage)) for c in items]
        valid = sorted([(c, v) for c, v in with_val if v is not None], key=lambda pair: pair[1], reverse=reverse)
        missing = [c for c, v in with_val if v is None]
        return [c for c, _ in valid] + missing

    def get_ordered_cases() -> list[dict[str, Any]]:
        return sort_cases([c for c in get_filtered_cases() if c["id"] not in state["excluded_ids"]])

    def _waterfall_case_options(chosen: list[dict[str, Any]]) -> dict[int, str]:
        opts: dict[int, str] = {}
        for c in chosen:
            bd = c.get("pipeline_breakdown")
            tag = _BD_BADGE.get(bd["mode"], "") if bd else "no data"
            opts[c["id"]] = f"#{c['id']} {fg_title(c)} [{tag}]"
        return opts

    def _props_cases_for_mode(chosen: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if cfg.chart_type == "waterfall" and cfg.waterfall_layout == "stepped":
            focus = pick_waterfall_case(chosen, cfg.waterfall_case_id)
            if focus is not None:
                return [focus]
        return chosen

    def render_into(fig: Figure, chosen: list[dict[str, Any]]) -> None:
        c_set, common_pills = get_combined_common_props(_props_cases_for_mode(chosen), ref_data)
        auto_pills: list[PillItem] = list(common_pills)
        if cfg.chart_type != "waterfall" and METRIC_SPECS[cfg.metric]["is_latency"]:
            auto_pills.extend(
                build_omnibus_pills(
                    chosen,
                    total_measured=len(measured),
                    target_runs_per_case=int(proj.get("target_runs_per_case") or 3),
                    latency_stage=cfg.latency_stage,
                    fallback_omnibus=omnibus,
                )
            )
        draw_chart(fig, chosen, c_set, auto_pills, cfg)

    with ui.dialog() as dialog, ui.card().classes(
        "bg-slate-900 border border-slate-700 p-5 flex flex-col flex-nowrap gap-3"
    ).style("width: 96vw; max-width: 96vw; height: 93vh;"):
        with ui.row().classes("w-full items-center justify-between border-b border-slate-800 pb-2 shrink-0"):
            with ui.row().classes("items-center gap-3"):
                ui.label("Chart Studio").classes("text-lg font-bold text-emerald-400")
                ui.label("Matplotlib · 300 DPI PNG Export").classes(
                    "text-xs text-slate-400 border border-slate-700 rounded px-2 py-0.5"
                )
            ui.button(icon="close", on_click=dialog.close).props("flat round dense").classes("text-slate-400")

        with ui.row().classes("w-full flex-1 min-h-0 flex-nowrap gap-4"):
            # 1. Left Sidebar
            with ui.element("div").classes(
                "w-[340px] shrink-0 h-full overflow-y-auto pr-3 space-y-3 border-r border-slate-800"
            ):
                with ui.grid(columns=2).classes("w-full gap-2"):
                    chart_type_sel = ui.select(
                        {
                            "bars": "Horizontal Bars",
                            "vbars": "Vertical Bars",
                            "range": "Range Plot",
                            "waterfall": "Pipeline Waterfall",
                        },
                        value=cfg.chart_type,
                        label="Chart Template",
                        on_change=lambda e: _update("chart_type", e.value),
                    ).props("dense outlined")

                    sort_sel = ui.select(
                        {"asc": "Lowest First", "desc": "Highest First", "id": "Test Case ID"},
                        value=state["sort_order"],
                        label="Sort Order",
                        on_change=lambda e: _update("sort_order", e.value),
                    ).props("dense outlined")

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

                    stage_sel = ui.select(
                        stage_opts,
                        value=cfg.latency_stage,
                        label="Latency Stage / Source",
                        on_change=lambda e: _update("latency_stage", e.value),
                    ).props("dense outlined").classes("col-span-2")

                    overlay_sel = ui.select(
                        overlay_opts,
                        value=cfg.overlay_metric,
                        label="Secondary Overlay (Axis 2)",
                        on_change=lambda e: _update("overlay_metric", e.value),
                    ).props("dense outlined").classes("col-span-2")

                    bar_style_sel = ui.select(
                        {"vendor": "Vendor Colors", "gray_fg_border": "Gray + Yellow FG", "custom": "Custom Colors"},
                        value=cfg.bar_style,
                        label="Bar Style",
                        on_change=lambda e: _update("bar_style", e.value),
                    ).props("dense outlined").classes("col-span-2")

                connect_chk = ui.checkbox(
                    "Connect overlay points with line",
                    value=cfg.connect_overlay,
                    on_change=lambda e: _update("connect_overlay", bool(e.value)),
                ).props("dense").classes("text-xs text-slate-300")
                connect_chk.set_visibility(False)

                ui.input("Chart Title", value=cfg.title, on_change=lambda e: _update("title", e.value)).props(
                    "dense outlined"
                ).classes("w-full")

                ui.select(
                    {"auto": "Auto (Pill Badges)", "custom": "Custom Text"},
                    value=cfg.subtitle_mode,
                    label="Subtitle Mode",
                    on_change=lambda e: _update("subtitle_mode", e.value),
                ).props("dense outlined").classes("w-full")

                subtitle_in = ui.textarea(
                    "Custom Subtitle", value=cfg.subtitle, on_change=lambda e: _update("subtitle", e.value)
                ).props("dense outlined rows=2").classes("w-full")
                subtitle_in.set_visibility(cfg.subtitle_mode == "custom")

                def download_png() -> None:
                    chosen = get_ordered_cases()
                    if not chosen:
                        ui.notify("Select at least one test case.", type="warning")
                        return
                    fig = Figure(
                        figsize=figure_size(cfg.chart_type, len(chosen), cfg.waterfall_layout),
                        dpi=300,
                    )
                    render_into(fig, chosen)
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=300, facecolor=fig.get_facecolor())
                    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", proj["name"]).strip("_") or "latency_chart"
                    suffix = f"waterfall_{cfg.waterfall_layout}" if cfg.chart_type == "waterfall" else cfg.chart_type
                    ui.download(buf.getvalue(), filename=f"{safe_name}_{suffix}.png")

                ui.button("Download PNG (300 DPI)", icon="download", on_click=download_png).props("no-caps").classes(
                    "w-full bg-emerald-600 text-white text-xs"
                )

                @ui.refreshable
                def filters_section() -> None:
                    has_active = any(state["filters"].values()) or (has_baselines and not state["include_baseline"])
                    with ui.row().classes("w-full items-center justify-between pt-2 border-t border-slate-800"):
                        ui.label("CONDITION FILTERS").classes("text-xs font-semibold tracking-wider text-slate-400")
                        if has_active:
                            def clear_filters() -> None:
                                for s in state["filters"].values():
                                    s.clear()
                                state["include_baseline"] = True
                                _sync(refresh_filters=True)

                            ui.button("Clear Filters", on_click=clear_filters).props("flat dense no-caps").classes(
                                "text-[11px] text-amber-300"
                            )

                    pill_on = "text-[11px] px-2 py-0.5 rounded border bg-emerald-950/80 text-emerald-300 border-emerald-600"
                    pill_off = "text-[11px] px-2 py-0.5 rounded border bg-slate-950 text-slate-400 border-slate-800 hover:border-slate-600"

                    for key, label in _FACET_SPECS:
                        if vals := available_facets.get(key):
                            if key == "stimulus" and len(vals) <= 1:
                                continue
                            with ui.column().classes("w-full gap-1"):
                                ui.label(label).classes("text-[11px] text-slate-500")
                                with ui.row().classes("w-full gap-1 flex-wrap"):
                                    for v in vals:
                                        def toggle_facet(k: str = key, val: str = v) -> None:
                                            state["filters"][k].symmetric_difference_update({val})
                                            _sync(refresh_filters=True)

                                        ui.button(v, on_click=toggle_facet).props("flat dense no-caps").classes(
                                            pill_on if v in state["filters"][key] else pill_off
                                        )

                        if key == "app" and has_baselines:
                            with ui.column().classes("w-full gap-1"):
                                ui.label("Baseline Reference").classes("text-[11px] text-slate-500")

                                def toggle_baseline() -> None:
                                    state["include_baseline"] = not state["include_baseline"]
                                    _sync(refresh_filters=True)

                                ui.button("Include Baseline", on_click=toggle_baseline).props(
                                    "flat dense no-caps"
                                ).classes((pill_on if state["include_baseline"] else pill_off) + " w-fit")

                filters_section()

            # 2. Center: Live Preview
            with ui.element("div").classes(
                "flex-1 min-w-0 h-full overflow-auto bg-slate-950/60 border border-slate-800 rounded-lg p-4 flex items-center justify-center"
            ):
                @ui.refreshable
                def preview() -> None:
                    chosen = get_ordered_cases()
                    if not chosen:
                        ui.label("Select at least one test case.").classes("text-slate-400 py-16 text-sm")
                        return
                    with ui.matplotlib(
                        figsize=figure_size(cfg.chart_type, len(chosen), cfg.waterfall_layout)
                    ).figure as fig:
                        render_into(fig, chosen)

                preview()

            # 3. Right Sidebar: Matching Cases
            with ui.element("div").classes(
                "w-[440px] shrink-0 h-full overflow-y-auto pl-3 space-y-2 border-l border-slate-800"
            ):
                @ui.refreshable
                def cases_editor() -> None:
                    filtered = sort_cases(get_filtered_cases())
                    active_cases = [c for c in filtered if c["id"] not in state["excluded_ids"]]
                    c_set, _ = get_combined_common_props(active_cases or filtered, ref_data)
                    show_colors = cfg.chart_type in ("bars", "vbars") and cfg.bar_style == "custom"
                    is_stepped_wf = cfg.chart_type == "waterfall" and cfg.waterfall_layout == "stepped"

                    with ui.row().classes("w-full items-center justify-between pb-1 border-b border-slate-800"):
                        ui.label(f"MATCHING CASES ({len(active_cases)}/{len(filtered)})").classes(
                            "text-xs font-semibold tracking-wider text-slate-400"
                        )

                        def reset_labels() -> None:
                            cfg.custom_labels.clear()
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
                            default_lbl = "\n".join(case_label_lines(tc, c_set))
                            current_lbl = cfg.custom_labels.get(cid, default_lbl)
                            m_str = format_metric(
                                extract_metric(tc, cfg.metric, cfg.latency_stage), cfg.metric, with_suffix=True
                            )
                            bd = tc.get("pipeline_breakdown")
                            bd_tag = _BD_BADGE.get(bd["mode"], "") if bd else ""

                            with ui.card().classes("w-full bg-slate-950/70 border border-slate-800 p-2.5 gap-2"):
                                with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                                    def on_toggle(e: Any, case_id: int = cid) -> None:
                                        (state["excluded_ids"].discard if e.value else state["excluded_ids"].add)(case_id)
                                        _sync()

                                    ui.checkbox(
                                        f"#{cid} {fg_title(tc)} ({m_str})", value=included, on_change=on_toggle
                                    ).props("dense").classes("text-xs text-slate-200 min-w-0 truncate")

                                    if cfg.chart_type == "waterfall" and bd_tag:
                                        badge_cls = (
                                            "bg-emerald-950/80 text-emerald-300 border-emerald-700/70"
                                            if bd["mode"] == "PAIRED"
                                            else "bg-cyan-950/80 text-cyan-300 border-cyan-700/70"
                                            if bd["mode"] == "PM_ONLY"
                                            else "bg-slate-800 text-slate-300 border-slate-700"
                                        )
                                        ui.label(bd_tag).classes(
                                            f"font-mono text-[10px] px-1.5 py-0.5 rounded border shrink-0 {badge_cls}"
                                        )

                                    if is_stepped_wf and included:
                                        is_focused = cfg.waterfall_case_id == cid

                                        def focus_case(case_id: int = cid) -> None:
                                            cfg.waterfall_case_id = case_id
                                            wf_case_sel.value = case_id
                                            cases_editor.refresh()
                                            preview.refresh()

                                        ui.button(
                                            "Focused" if is_focused else "Focus",
                                            on_click=focus_case,
                                        ).props("flat dense no-caps").classes(
                                            "text-[11px] shrink-0 "
                                            + ("text-emerald-300 font-semibold" if is_focused else "text-sky-400")
                                        )

                                    if show_colors:
                                        def on_color(e: Any, case_id: int = cid) -> None:
                                            cfg.custom_colors[case_id] = e.value
                                            preview.refresh()

                                        ui.color_input(
                                            value=cfg.custom_colors.get(cid, bar_color_for_case(tc)),
                                            on_change=on_color,
                                        ).props("dense outlined").classes("w-36 shrink-0 font-mono text-xs")

                                if included and not is_stepped_wf:
                                    def on_label_change(e: Any, case_id: int = cid) -> None:
                                        cfg.custom_labels[case_id] = e.value
                                        preview.refresh()

                                    ui.textarea(value=current_lbl, on_change=on_label_change).props(
                                        "dense outlined autogrow"
                                    ).classes("w-full text-[11px] font-mono")

                cases_editor()

        def _sync_waterfall_selector(chosen: list[dict[str, Any]]) -> None:
            opts = _waterfall_case_options(chosen)
            wf_case_sel.options = opts
            if cfg.waterfall_case_id not in opts:
                picked = pick_waterfall_case(chosen)
                cfg.waterfall_case_id = picked["id"] if picked else (next(iter(opts)) if opts else None)
            wf_case_sel.value = cfg.waterfall_case_id
            wf_case_sel.update()

        def _sync(refresh_filters: bool = False) -> None:
            chosen = get_ordered_cases()
            _sync_waterfall_selector(chosen)
            if chosen and cfg.subtitle_mode == "auto":
                _, new_headers = get_combined_common_props(_props_cases_for_mode(chosen), ref_data)
                cfg.subtitle = " · ".join(new_headers)
                subtitle_in.value = cfg.subtitle
            if refresh_filters:
                filters_section.refresh()
            cases_editor.refresh()
            preview.refresh()

        def _update(key: str, value: Any) -> None:
            if key == "sort_order":
                state["sort_order"] = value
            else:
                setattr(cfg, key, value)

            if key == "overlay_metric" and value != "none" and cfg.chart_type == "bars":
                cfg.chart_type = "vbars"
                chart_type_sel.value = "vbars"
            if key == "chart_type" and value == "range" and not METRIC_SPECS[cfg.metric]["is_latency"]:
                cfg.metric = "geomean"
                primary_sel.value = "geomean"
            if key == "chart_type" and value == "waterfall":
                _sync_waterfall_selector(get_ordered_cases())

            is_waterfall = cfg.chart_type == "waterfall"
            is_bar_mode = cfg.chart_type in ("bars", "vbars")

            wf_layout_sel.set_visibility(is_waterfall)
            wf_case_sel.set_visibility(is_waterfall and cfg.waterfall_layout == "stepped")
            sort_sel.set_visibility(not (is_waterfall and cfg.waterfall_layout == "stepped"))
            primary_sel.set_visibility(not is_waterfall)
            bar_style_sel.set_visibility(is_bar_mode)
            overlay_sel.set_visibility(is_bar_mode)
            stage_sel.set_visibility(not is_waterfall and METRIC_SPECS[cfg.metric]["is_latency"])
            connect_chk.set_visibility(cfg.chart_type == "vbars" and cfg.overlay_metric != "none")
            subtitle_in.set_visibility(cfg.subtitle_mode == "custom")

            if key in {"chart_type", "waterfall_layout", "waterfall_case_id", "bar_style", "sort_order", "metric", "latency_stage"}:
                cases_editor.refresh()
            preview.refresh()

    dialog.open()
