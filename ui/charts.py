from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

from ui.helpers import (
    bar_color_for_case,
    collect_common_props,
    fg_title,
    fmt,
    fmt_p,
    format_cap,
    latency_source_pill,
    neutral_pill,
    parse_extra,
    render_fg_pills,
    short_run_label,
    stimulus_label,
)


def get_common_project_props(
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
) -> tuple[set[str], list[str]]:
    """Identify properties shared across all measured cases to hoist into the chart header."""
    sys_by_id = {s["id"]: s for s in ref_data.get("system_profiles", [])}
    os_by_id = {o["id"]: o for o in ref_data.get("operating_systems", [])}

    def _display_hz(tc: dict[str, Any]) -> str:
        res = (
            f"{tc['tested_resolution_w']}x{tc['tested_resolution_h']} "
            if tc.get("tested_resolution_w") and tc.get("tested_resolution_h")
            else ""
        )
        return f"{tc['display_model']} · {res}{tc['tested_refresh_rate_hz']:g}Hz"

    def _vsync(tc: dict[str, Any]) -> str:
        cond = tc["tested_v_sync_condition"]
        prov = tc.get("tested_v_sync_provider")
        return f"{cond} ({prov})" if (prov and cond != "OFF") else cond

    def _sys(tc: dict[str, Any]) -> str | None:
        s = sys_by_id.get(tc.get("system_profile_id"))
        return f"{s['gpu']} / {s['cpu']}" if s else None

    def _os(tc: dict[str, Any]) -> str | None:
        o = os_by_id.get(tc.get("operating_system_id"))
        return " ".join(p for p in (o.get("type"), o.get("distro"), o.get("version")) if p) if o else None

    specs: list[tuple[str, str | None, Callable[[dict[str, Any]], str | None]]] = [
        ("tested_app", "App", lambda tc: tc.get("tested_app")),
        ("display_hz", "Display", _display_hz),
        ("vsync", "V-Sync", _vsync),
        ("vrr", "VRR", lambda tc: "ON" if tc.get("tested_vrr_condition") else "OFF"),
        ("cap", "Cap", lambda tc: format_cap(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"), prefix="", suffix=" FPS")),
        ("lat_tech", "Lat-Tech", lambda tc: tc.get("tested_latency_reduction_tech") or "None"),
        ("input_stimulus", "Input", lambda tc: stimulus_label(tc.get("input_stimulus"), tc.get("input_action"))),
        ("sys_profile", "System", _sys),
        ("os", "OS", _os),
    ]
    common_set, header_labels = collect_common_props(cases, specs)

    app_settings_list = [parse_extra(tc.get("app_settings_json")) for tc in cases]
    if app_settings_list and all(app_settings_list):
        shared_keys = sorted(set.intersection(*(set(d.keys()) for d in app_settings_list)))
        for k in shared_keys:
            vals = {str(d[k]) for d in app_settings_list}
            if len(vals) == 1:
                common_set.add(f"app_setting:{k}")
                header_labels.append(f"{k}: {next(iter(vals))}")

    return common_set, header_labels


_get_common_project_props = get_common_project_props


def render_project_comparison_chart(
    cases: list[dict[str, Any]],
    omnibus: dict[str, Any],
    ref_data: dict[str, list[dict[str, Any]]],
    on_case_click: Callable[[int], None] | None = None,
) -> None:
    """Render the horizontal latency comparison chart with hoisted common properties and KW stats."""
    with_data = sorted(
        [c for c in cases if c["stats"]["geomean"] is not None],
        key=lambda c: c["stats"]["geomean"],
    )

    with ui.card().classes("w-full bg-slate-900 border border-slate-800 p-4 gap-3"):
        if not with_data:
            ui.label("Latency Comparison (Geomean ± StdDev)").classes(
                "text-sm font-semibold text-slate-200"
            )
            ui.label("Import an OSLTT or PresentMon CSV to see the latency comparison chart.").classes(
                "py-10 text-center text-xs text-slate-500 w-full"
            )
            return

        common_set, header_labels = get_common_project_props(with_data, ref_data)
        total_shots = sum(c["stats"]["count"] or 0 for c in with_data)
        mixed = bool(omnibus.get("mixed_measurement_classes"))
        all_sw = all(
            (c.get("latency_source") or {}).get("measurement_class") == "SOFTWARE_ESTIMATE"
            for c in with_data
        )
        chart_heading = (
            "PC Latency Estimate (Software)"
            if all_sw
            else "Latency Comparison (Mixed HW E2E + SW PC)"
            if mixed
            else "End-to-End Latency"
        )

        # Chart Header
        with ui.row().classes("w-full items-start justify-between border-b border-slate-800/80 pb-2.5 gap-2"):
            with ui.column().classes("gap-1.5"):
                ui.label(
                    f"{chart_heading} · {len(with_data)} cases · {total_shots} valid samples"
                ).classes("text-sm font-semibold text-slate-200")

                if mixed:
                    ui.label(
                        "⚠ Mixed sources: some cases use Hardware E2E (OSLTT) and others use Software PC Latency (PresentMon/CFX). "
                        "Use Chart Studio to filter by stage for apples-to-apples comparisons."
                    ).classes("text-xs bg-amber-950/70 text-amber-200 border border-amber-700/70 rounded px-2.5 py-1")

                if header_labels:
                    with ui.row().classes("gap-1.5 flex-wrap items-center"):
                        for text in header_labels:
                            neutral_pill(text)

                if omnibus.get("cases_with_data", 0) >= 2:
                    shot_p = omnibus["shot_level"]["p_value"]
                    run_p = omnibus["run_level"]["p_value"]

                    def _p_cls(p: float | None) -> str:
                        if p is None:
                            return "bg-slate-800 text-slate-400 border-slate-700"
                        return (
                            "bg-emerald-950/80 text-emerald-300 border-emerald-700/70"
                            if p < 0.05
                            else "bg-amber-950/80 text-amber-300 border-amber-700/70"
                        )

                    with ui.row().classes("gap-2 flex-wrap items-center pt-0.5"):
                        ui.label(f"Project KW (samples): p = {fmt_p(shot_p)}").classes(
                            f"px-2 py-0.5 rounded border font-mono text-[11px] {_p_cls(shot_p)}"
                        ).tooltip("Kruskal-Wallis across all valid samples per test case")

                        if run_p is not None:
                            ui.label(f"Run-Median KW: p = {fmt_p(run_p)}").classes(
                                f"px-2 py-0.5 rounded border font-mono text-[11px] {_p_cls(run_p)}"
                            ).tooltip("Stricter Kruskal-Wallis across per-run medians")

                        if omnibus.get("advisory"):
                            ui.label(omnibus["advisory"]).classes("text-[11px] text-amber-300/90")

            ui.label("milliseconds · lower is better").classes("text-[11px] text-slate-500 shrink-0")

        # Horizontal Bars
        max_upper = max(
            (c["stats"]["geomean"] + (c["stats"]["stddev"] or 0.0) for c in with_data),
            default=1.0,
        )
        scale_max = max(max_upper, 1.0) * 1.08

        for tc in with_data:
            geom = float(tc["stats"]["geomean"])
            sd = float(tc["stats"]["stddev"] or 0.0)
            bar_pct = min(100.0, max(2.0, (geom / scale_max) * 100.0))
            err_start = min(100.0, max(0.0, ((geom - sd) / scale_max) * 100.0))
            err_end = min(100.0, max(0.0, ((geom + sd) / scale_max) * 100.0))
            err_width = max(0.0, err_end - err_start)

            row_classes = "w-full items-center gap-4 py-2 px-2 rounded border-b border-slate-800/60 hover:bg-slate-800/40"
            if on_case_click:
                row_classes += " cursor-pointer"

            with ui.row().classes(row_classes).on(
                "click", lambda _e, cid=tc["id"]: on_case_click(cid) if on_case_click else None
            ):
                with ui.column().classes("w-full lg:w-[32%] xl:w-[26%] gap-1 shrink-0"):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        ui.label(f"#{tc['id']}").classes("font-mono text-xs text-slate-400")
                        ui.label(fg_title(tc)).classes("font-semibold text-sm text-slate-100")
                        ui.label(f"({tc['stats']['count']} n)").classes("text-[11px] text-slate-500")
                        if mixed or all_sw:
                            latency_source_pill(tc.get("latency_source"))

                    with ui.row().classes("gap-1 flex-wrap items-center"):
                        render_fg_pills(tc)
                        ms = tc.get("avg_disp_ms") or tc.get("avg_present_ms")
                        if ms and ms > 0:
                            neutral_pill(f"{round(1000.0 / ms)} FPS")
                        if "lat_tech" not in common_set and tc.get("tested_latency_reduction_tech"):
                            neutral_pill(tc["tested_latency_reduction_tech"])
                        if "cap" not in common_set and tc.get("tested_framerate_cap") and tc["tested_framerate_cap"] > 0:
                            neutral_pill(format_cap(tc["tested_framerate_cap"], tc.get("tested_framerate_cap_provider"), parens=False))
                        if "vsync" not in common_set and tc.get("tested_v_sync_condition") != "OFF":
                            neutral_pill(f"VSync {tc['tested_v_sync_condition']}")
                        if "vrr" not in common_set:
                            neutral_pill(f"VRR {'ON' if tc.get('tested_vrr_condition') else 'OFF'}")
                        if "display_hz" not in common_set:
                            neutral_pill(f"{tc['display_model']} {tc['tested_refresh_rate_hz']:g}Hz")
                        if "tested_app" not in common_set:
                            neutral_pill(tc["tested_app"])

                with ui.row().classes("flex-1 items-center gap-3 min-w-[260px]"):
                    with ui.element("div").classes(
                        "relative flex-1 h-7 bg-slate-950/80 border border-slate-800/80 rounded overflow-visible"
                    ):
                        ui.element("div").classes("h-full rounded-l").style(
                            f"width: {bar_pct:.2f}%; background-color: {bar_color_for_case(tc)};"
                        )
                        if sd > 0:
                            with ui.element("div").classes(
                                "absolute top-1/2 -translate-y-1/2 h-0.5 bg-rose-500 pointer-events-none"
                            ).style(f"left: {err_start:.2f}%; width: {err_width:.2f}%;"):
                                ui.element("span").classes("absolute left-0 -top-1.5 w-0.5 h-3.5 bg-rose-500")
                                ui.element("span").classes("absolute right-0 -top-1.5 w-0.5 h-3.5 bg-rose-500")

                    with ui.row().classes("w-24 justify-end items-baseline gap-1 font-mono shrink-0").tooltip(
                        f"±StdDev: {fmt(sd)} ms"
                    ):
                        ui.label(fmt(geom)).classes("text-sm font-bold text-slate-100")
                        ui.label(f"±{fmt(sd, 1)}").classes("text-[11px] text-slate-400")

        with ui.row().classes("w-full justify-between text-[11px] font-mono text-slate-500 pt-1 lg:pl-[33%] xl:pl-[27%] pr-28"):
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                ui.label(f"{fmt(scale_max * frac, 0)} ms")


def render_runs_box_plot(runs: list[dict[str, Any]]) -> None:
    """Render an interactive Plotly box plot for all runs within a test case."""
    if not runs:
        ui.label("No runs imported yet.").classes("text-xs text-slate-500 py-6 text-center w-full")
        return

    traces = []
    for idx, r in enumerate(runs):
        valid_vals = [
            float(m.get("latency_ms", m.get("total_system_input_lag_ms", 0.0)))
            for m in r["measurements"]
            if not m.get("is_excluded")
        ]
        if not valid_vals:
            continue
        is_hw = (r.get("latency_source") or {}).get("measurement_class") == "HARDWARE_MEASUREMENT"
        color = "#f59e0b" if r.get("is_anomaly") else ("#34d399" if is_hw else "#38bdf8")
        traces.append(
            {
                "type": "box",
                "name": short_run_label(r, idx),
                "customdata": [r["file_name"] or r["title"]] * len(valid_vals),
                "y": valid_vals,
                "boxpoints": "all" if len(valid_vals) <= 200 else "outliers",
                "jitter": 0.3,
                "marker": {"color": color},
                "hovertemplate": "<b>%{x}</b> (%{customdata})<br>Latency: %{y:.2f} ms<extra></extra>",
            }
        )

    if not traces:
        ui.label("No latency samples in runs yet.").classes("text-xs text-slate-500 py-6 text-center w-full")
        return

    fig = {
        "data": traces,
        "layout": {
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "font": {"color": "#cbd5e1", "size": 11},
            "margin": {"t": 10, "r": 20, "b": 40, "l": 50},
            "yaxis": {"title": "Latency (ms)", "gridcolor": "#1e293b"},
            "showlegend": False,
            "height": 250,
        },
    }
    ui.plotly(fig).classes("w-full")
