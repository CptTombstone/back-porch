from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

import services
from ui.charts import render_runs_box_plot
from ui.helpers import build_osltt_label, fmt, fmt_p, short_run_label


_OPEN_SHOT_INSPECTORS: set[int] = set()


async def _read_upload_bytes(e: Any) -> tuple[bytes, str]:
    """Read uploaded bytes compatibly across NiceGUI 2.x, 3.x, and 4.x."""
    if hasattr(e, "content"):
        return e.content.read(), e.name
    return await e.file.read(), e.file.name


def _format_date_span(first_ts: str | None, last_ts: str | None) -> str:
    d1 = str(first_ts)[:10] if first_ts else ""
    d2 = str(last_ts)[:10] if last_ts else ""
    if d1 and d2 and d1 != d2:
        return f"{d1} to {d2}"
    return d2 or d1


def render_runs_drawer(
    tc: dict[str, Any],
    proj: dict[str, Any],
    on_data_changed: Callable[[], None],
) -> None:
    """Render the inline expandable runs inspector for a single test case."""

    def confirm_delete_run(rid: int, run_title: str) -> None:
        with ui.dialog() as dlg, ui.card().classes("bg-slate-900 border border-slate-700 p-5 gap-4"):
            ui.label(f'Delete test run "{run_title}" and its measurements?').classes("text-sm text-slate-200")

            def do_delete() -> None:
                services.delete_test_run(rid)
                _OPEN_SHOT_INSPECTORS.discard(rid)
                dlg.close()
                ui.notify("Deleted test run", type="info")
                on_data_changed()

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat no-caps").classes("text-slate-400")
                ui.button("Delete", on_click=do_delete).props("no-caps").classes("bg-rose-700 text-white")

        dlg.open()

    @ui.refreshable
    def drawer_body() -> None:
        data = services.list_test_runs(tc["id"])
        runs = data["runs"]
        agg = data["aggregate_stats"]
        consistency = data["run_consistency"]
        matching_sources = [
            s for s in (data.get("matching_sources") or []) if s.get("new_runs", 0) > 0
        ]
        osltt_label = build_osltt_label(tc)

        # Header: Aggregate Stats, Copy OSLTT Label, Status Selector
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-3 border-b border-slate-800 pb-3"):
            with ui.column().classes("gap-1"):
                with ui.row().classes("items-center gap-2 flex-wrap"):
                    ui.label(osltt_label).classes(
                        "font-mono text-xs bg-slate-950 border border-slate-700 rounded px-2 py-0.5 text-slate-200"
                    )

                    def copy_label() -> None:
                        ui.clipboard.write(osltt_label)
                        ui.notify(f"Copied {osltt_label}", type="positive")

                    ui.button("Copy Label", on_click=copy_label).props("dense flat no-caps").classes(
                        "text-xs text-emerald-400"
                    )

                ui.label(
                    f"Combined ({agg['count']} valid shots): Geomean {fmt(agg['geomean'])} ms · "
                    f"Median {fmt(agg['median'])} ms · StdDev {fmt(agg['stddev'])} ms · P95 {fmt(agg['p95'])} ms"
                ).classes("text-xs text-slate-400")

            def on_status_change(e: Any) -> None:
                services.update_test_case_status(tc["id"], e.value)
                tc["status"] = e.value
                on_data_changed()

            ui.select(
                ["PLANNED", "IN-PROGRESS", "COMPLETED"],
                value=tc["status"],
                label="Status",
                on_change=on_status_change,
            ).props("dense outlined").classes("w-40")

        # Compact Single-Line OSLTT CSV Upload Bar
        with ui.row().classes("w-full items-center gap-3 bg-slate-950/60 border border-slate-800 rounded-lg px-3 py-2 flex-wrap"):
            title_input = ui.input(label="Run Title (optional)", placeholder="Defaults to filename").props(
                "dense outlined"
            ).classes("w-60")
            note_input = ui.input(label="Note (optional)", placeholder="e.g. Run 1").props(
                "dense outlined"
            ).classes("w-60")

            async def handle_osltt_upload(e: Any) -> None:
                try:
                    raw_bytes, filename = await _read_upload_bytes(e)
                    services.import_osltt_bytes(
                        tc["id"],
                        raw_bytes,
                        filename=filename,
                        title=title_input.value or "",
                        note=note_input.value or "",
                    )
                    title_input.value = ""
                    note_input.value = ""
                    ui.notify(f"Imported {filename}", type="positive")

                    if tc.get("status") == "PLANNED":
                        tc["status"] = "IN-PROGRESS"

                    on_data_changed()
                except Exception as exc:
                    ui.notify(f"Import failed: {exc}", type="negative")
                finally:
                    try:
                        osltt_uploader.reset()
                    except Exception:
                        pass

            osltt_uploader = ui.upload(
                auto_upload=True,
                on_upload=handle_osltt_upload,
            ).props('accept=".csv"').classes("hidden")

            ui.button(
                "Import OSLTT CSV",
                icon="upload_file",
                on_click=lambda: osltt_uploader.run_method("pickFiles"),
            ).props("no-caps").classes("bg-emerald-600 text-white text-xs")

        # Opt-in Banner: Matching Runs Available in Other Projects
        if matching_sources:
            with ui.card().classes("w-full bg-sky-950/30 border border-sky-800/60 px-3.5 py-2.5 gap-2"):
                ui.label("MATCHING RUNS IN OTHER PROJECTS").classes(
                    "text-[11px] font-semibold tracking-wider text-sky-300"
                )
                for src in matching_sources:
                    span = _format_date_span(src.get("first_run_ts"), src.get("last_run_ts"))
                    cfx_txt = f" · {src['new_cfx_count']} with CapFrameX" if src.get("new_cfx_count") else ""
                    date_txt = f" · {span}" if span else ""
                    count_txt = (
                        f"{src['new_runs']} new of {src['total_runs']} runs"
                        if src["new_runs"] < src["total_runs"]
                        else f"{src['new_runs']} {'run' if src['new_runs'] == 1 else 'runs'}"
                    )

                    def handle_copy_runs(
                        src_id: int = src["test_case_id"],
                        src_proj: str = src["project_name"],
                    ) -> None:
                        try:
                            res = services.copy_runs_from_case(src_id, tc["id"])
                            if res["copied"] > 0:
                                skip_note = f" ({res['skipped']} already present)" if res["skipped"] else ""
                                ui.notify(
                                    f"Copied {res['copied']} run(s) from '{src_proj}' (#{src_id}){skip_note}",
                                    type="positive",
                                )
                                if tc.get("status") == "PLANNED":
                                    tc["status"] = "IN-PROGRESS"
                                on_data_changed()
                            else:
                                ui.notify("All matching runs are already present in this test case.", type="info")
                        except Exception as exc:
                            ui.notify(f"Copy failed: {exc}", type="negative")

                    with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
                        with ui.row().classes("items-center gap-2 text-xs flex-wrap"):
                            ui.label(f"{src['project_name']}").classes("font-semibold text-slate-100")
                            ui.label(f"Case #{src['test_case_id']}").classes(
                                "font-mono text-[11px] text-sky-300 bg-sky-950/80 border border-sky-800/70 rounded px-1.5 py-0.5"
                            )
                            ui.label(f"{count_txt}{cfx_txt}{date_txt}").classes("text-slate-300")

                        ui.button(
                            f"Copy {src['new_runs']} {'Run' if src['new_runs'] == 1 else 'Runs'}",
                            icon="content_copy",
                            on_click=handle_copy_runs,
                        ).props("dense outline no-caps").classes(
                            "text-xs text-sky-200 border-sky-700 bg-sky-900/40 px-2.5"
                        )

        # Box Plot
        render_runs_box_plot(runs)

        # Run-to-Run Consistency Panel
        if consistency["run_count"] >= 2:
            label_by_id = {r["id"]: short_run_label(r, idx) for idx, r in enumerate(runs)}
            with ui.card().classes("w-full bg-slate-950/70 border border-slate-800 p-3.5 gap-2.5"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        ui.label("RUN-TO-RUN CONSISTENCY").classes(
                            "text-xs font-semibold tracking-wider text-slate-400"
                        )
                        if consistency["is_consistent"]:
                            ui.label(
                                f"✓ Runs consistent · KW p = {fmt_p(consistency['omnibus_p'])}"
                            ).classes(
                                "text-xs font-mono px-2 py-0.5 rounded border bg-emerald-950/80 text-emerald-300 border-emerald-700/70"
                            )
                        else:
                            ui.label(
                                f"⚠ Run-to-run variance detected · KW p = {fmt_p(consistency['omnibus_p'])}"
                            ).classes(
                                "text-xs font-mono px-2 py-0.5 rounded border bg-amber-950/80 text-amber-300 border-amber-700/70"
                            )
                    ui.label("Pairwise Mann-Whitney U (Holm-adjusted)").classes("text-[11px] text-slate-500")

                pattern = consistency.get("pattern")
                if pattern:
                    is_info = pattern.get("severity") == "info"
                    box_cls = (
                        "bg-sky-950/35 border-sky-700/50"
                        if is_info
                        else "bg-amber-950/35 border-amber-700/50"
                    )
                    badge_cls = "text-sky-300" if is_info else "text-amber-300"
                    icon = "ℹ" if is_info else "⚑"

                    with ui.row().classes(
                        f"w-full items-center gap-2.5 {box_cls} border rounded px-3 py-2 text-xs flex-wrap"
                    ):
                        ui.label(f"{icon} {pattern['badge']}").classes(
                            f"font-semibold {badge_cls} shrink-0"
                        )
                        ui.label(pattern["summary"]).classes("text-slate-200")
                        ui.label(pattern["advice"]).classes("text-slate-400 italic")

                with ui.grid(columns=3).classes("w-full gap-2"):
                    for p in consistency["pairwise"]:
                        a = label_by_id.get(p["run_a_id"], p["run_a_title"])
                        b = label_by_id.get(p["run_b_id"], p["run_b_title"])
                        diff_str = f"{p['median_diff_ms']:+.2f} ms"
                        cls = (
                            "bg-amber-950/50 border-amber-700/70 text-amber-200"
                            if p["significant"]
                            else "bg-slate-900/80 border-slate-800 text-slate-300"
                        )
                        with ui.row().classes(
                            f"items-center justify-between gap-2 px-2.5 py-1.5 rounded border text-xs font-mono {cls}"
                        ).tooltip(f"Raw p = {fmt_p(p['p_raw'])} | Holm-adjusted p = {fmt_p(p['p_adj'])}"):
                            ui.label(f"{a} vs {b}").classes("truncate")
                            with ui.row().classes("gap-2 shrink-0"):
                                ui.label(f"Δ {diff_str}").classes("text-slate-400")
                                ui.label(f"p = {fmt_p(p['p_adj'])}").classes(
                                    "text-amber-300 font-semibold" if p["significant"] else "text-emerald-400"
                                )

        # Individual Runs List
        for r in runs:
            low_shots = r["stats"]["count"] < proj["min_valid_shots_per_run"]
            perf = r["performance_capture"]
            diag = r.get("diagnostics") or {"flags": [], "outlier_shot_ids": []}
            outlier_set = set(diag.get("outlier_shot_ids") or [])

            with ui.card().classes("w-full bg-slate-950 border border-slate-800 px-4 py-3 gap-2.5"):
                # Compact Single-Line Run Header
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        ui.label(r["title"]).classes("font-semibold text-sm text-slate-100")
                        ui.label(f"({r['file_name']})").classes("text-xs text-slate-500")
                        if r.get("is_anomaly"):
                            ui.label("⚠ Anomaly vs other runs").classes(
                                "text-xs bg-amber-950 text-amber-300 border border-amber-700 px-2 py-0.5 rounded"
                            )
                        if low_shots:
                            ui.label(
                                f"Low shots: {r['stats']['count']}/{proj['min_valid_shots_per_run']}"
                            ).classes(
                                "text-xs bg-rose-950 text-rose-300 border border-rose-800 px-2 py-0.5 rounded"
                            )
                        for flag in diag.get("flags", []):
                            ui.label(f"⚑ {flag}").classes(
                                "text-xs bg-amber-950/90 text-amber-300 border border-amber-700/80 px-2 py-0.5 rounded"
                            )

                    with ui.row().classes("items-center gap-3 text-xs"):
                        ui.label(f"Geomean: {fmt(r['stats']['geomean'])} ms").classes("font-mono text-emerald-400")
                        ui.label(f"StdDev: {fmt(r['stats']['stddev'])} ms").classes("font-mono text-slate-400")

                        cfx_uploader_ref: list[Any] = []

                        async def handle_cfx(e: Any, rid: int = r["id"], uref: list[Any] = cfx_uploader_ref) -> None:
                            try:
                                raw_bytes, filename = await _read_upload_bytes(e)
                                services.import_capframex_bytes(rid, raw_bytes, filename)
                                ui.notify(f"Attached {filename}", type="positive")
                                on_data_changed()
                            except Exception as exc:
                                ui.notify(f"CapFrameX import failed: {exc}", type="negative")
                            finally:
                                if uref:
                                    try:
                                        uref[0].reset()
                                    except Exception:
                                        pass

                        cfx_uploader = ui.upload(
                            auto_upload=True,
                            on_upload=handle_cfx,
                        ).props('accept=".json"').classes("hidden")
                        cfx_uploader_ref.append(cfx_uploader)

                        ui.button(
                            "Replace CapFrameX" if perf else "+ CapFrameX JSON",
                            on_click=lambda u=cfx_uploader: u.run_method("pickFiles"),
                        ).props("dense outline no-caps").classes(
                            "text-xs text-sky-300 border-sky-800 bg-sky-950/60 px-2"
                        )

                        ui.button(
                            "Delete",
                            on_click=lambda rid=r["id"], rtitle=r["title"]: confirm_delete_run(rid, rtitle),
                        ).props("dense flat no-caps").classes("text-xs text-rose-400")

                if r.get("note"):
                    ui.label(f"Note: {r['note']}").classes("text-xs text-slate-400 italic")

                # CapFrameX Telemetry Grid
                if perf:
                    with ui.grid(columns=6).classes(
                        "w-full gap-2 bg-slate-900/80 border border-slate-800 rounded p-2.5 text-xs"
                    ):
                        metrics = [
                            ("GPU Load / Active", f"{fmt(perf['avg_gpu_core_load_pct'], 1)}% / {fmt(perf['avg_gpu_active_ms'])} ms", "text-slate-200"),
                            ("PC Latency", f"{fmt(perf['avg_pc_latency_ms'])} ms", "text-sky-300"),
                            ("Presents Avg / P99", f"{fmt(perf['avg_ms_between_presents'])} / {fmt(perf['p99_ms_between_presents'])} ms", "text-slate-200"),
                            ("Disp Chg Avg / P99", f"{fmt(perf['avg_ms_between_display_change'])} / {fmt(perf['p99_ms_between_display_change'])} ms", "text-slate-200"),
                            ("GPU W / Temp", f"{fmt(perf['avg_gpu_power_w'], 0)}W / {fmt(perf['avg_gpu_temp_c'], 1)}°C", "text-slate-200"),
                            ("CPU Max / Total", f"{fmt(perf['avg_cpu_core_max_load_pct'], 1)}% / {fmt(perf['avg_cpu_total_load_pct'], 1)}%", "text-slate-200"),
                        ]
                        for label, val, val_cls in metrics:
                            with ui.column().classes("gap-0"):
                                ui.label(label).classes("text-slate-500 text-[11px]")
                                ui.label(val).classes(f"font-mono {val_cls}")

                def on_inspector_toggle(e: Any, rid: int = r["id"]) -> None:
                    if e.value:
                        _OPEN_SHOT_INSPECTORS.add(rid)
                    else:
                        _OPEN_SHOT_INSPECTORS.discard(rid)

                # Expandable Multi-Column Shot Grid (auto-flows 1 -> 2 -> 3 -> 4 columns by width)
                with ui.expansion(
                    f"Inspect {len(r['measurements'])} shots ({r['stats']['count']} included)",
                    value=r["id"] in _OPEN_SHOT_INSPECTORS,
                    on_value_change=on_inspector_toggle,
                ).props("dense").classes("w-full text-xs text-slate-400"):
                    ui.label("Columns: # · Click · Proc · Display · Total (ms) · Exclude").classes(
                        "text-[11px] font-mono text-slate-500 pb-1.5"
                    )
                    with ui.element("div").classes(
                        "w-full grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4 gap-1.5 font-mono text-xs"
                    ):
                        for m in r["measurements"]:
                            is_excl = bool(m["is_excluded"])
                            is_outlier = m["id"] in outlier_set
                            row_cls = (
                                "opacity-40 line-through bg-slate-900/40 border-slate-800/50"
                                if is_excl
                                else "bg-amber-950/30 border-amber-700/60 text-amber-200"
                                if is_outlier
                                else "bg-slate-900/60 border-slate-800/70 text-slate-200"
                            )

                            def on_excl_change(e: Any, mid: int = m["id"]) -> None:
                                services.set_measurement_excluded(mid, bool(e.value))
                                on_data_changed()

                            with ui.row().classes(
                                f"items-center justify-between gap-1.5 px-2 py-0.5 rounded border flex-nowrap {row_cls}"
                            ):
                                ui.label(f"#{m['shot_number']}").classes("w-8 text-slate-400 shrink-0")
                                ui.label(fmt(m["click_time_ms"], 3)).classes("w-12 text-right text-slate-400")
                                ui.label(fmt(m["processing_latency_ms"], 3)).classes("w-12 text-right text-slate-400")
                                ui.label(fmt(m["display_latency_ms"], 3)).classes("w-14 text-right text-slate-300")
                                ui.label(fmt(m["total_system_input_lag_ms"], 3)).classes(
                                    "w-14 text-right font-semibold "
                                    + ("text-amber-300" if is_outlier else "text-emerald-300")
                                )
                                ui.checkbox(value=is_excl, on_change=on_excl_change).props("dense").tooltip("Exclude shot")

    drawer_body()
