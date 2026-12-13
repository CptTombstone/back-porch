from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

import services
from ui.charts import render_runs_box_plot
from ui.helpers import (
    build_osltt_label,
    confirm_dialog,
    copy_to_clipboard,
    fmt,
    fmt_p,
    latency_source_pill,
    short_run_label,
)


_OPEN_SHOT_INSPECTORS: set[int] = set()
_MAX_INLINE_SAMPLES = 250


async def _read_upload_bytes(e: Any) -> tuple[bytes, str]:
    """Read uploaded bytes compatibly across NiceGUI 2.x, 3.x, and 4.x."""
    if hasattr(e, "content"):
        return e.content.read(), e.name
    return await e.file.read(), e.file.name


def _format_date_span(first_ts: str | None, last_ts: str | None) -> str:
    d1, d2 = (str(first_ts)[:10] if first_ts else ""), (str(last_ts)[:10] if last_ts else "")
    return f"{d1} to {d2}" if (d1 and d2 and d1 != d2) else (d2 or d1)


def _upload_button(
    *,
    accept: str,
    button_label: str,
    on_bytes: Callable[[bytes, str], None],
    error_prefix: str,
    props: str = "no-caps",
    classes: str = "",
    icon: str | None = None,
) -> None:
    uploader_ref: list[Any] = []

    async def _on_upload(e: Any) -> None:
        try:
            raw_bytes, filename = await _read_upload_bytes(e)
            on_bytes(raw_bytes, filename)
        except Exception as exc:
            ui.notify(f"{error_prefix}: {exc}", type="negative")
        finally:
            if uploader_ref:
                try:
                    uploader_ref[0].reset()
                except Exception:
                    pass

    uploader = ui.upload(auto_upload=True, on_upload=_on_upload).props(f'accept="{accept}"').classes("hidden")
    uploader_ref.append(uploader)

    btn_kwargs = {"icon": icon} if icon else {}
    ui.button(
        button_label, on_click=lambda: uploader.run_method("pickFiles"), **btn_kwargs
    ).props(props).classes(classes)


def _render_matching_sources_banner(
    tc: dict[str, Any],
    matching_sources: list[dict[str, Any]],
    on_data_changed: Callable[[], None],
) -> None:
    if not matching_sources:
        return
    with ui.card().classes("w-full bg-sky-950/30 border border-sky-800/60 px-3.5 py-2.5 gap-2"):
        ui.label("MATCHING RUNS IN OTHER PROJECTS (ZERO-COPY LINK)").classes(
            "text-[11px] font-semibold tracking-wider text-sky-300"
        )
        for src in matching_sources:
            span = _format_date_span(src.get("first_run_ts"), src.get("last_run_ts"))
            extras = []
            if src.get("new_pm_count"):
                extras.append(f"{src['new_pm_count']} PresentMon")
            if src.get("new_cfx_count"):
                extras.append(f"{src['new_cfx_count']} CapFrameX")
            extra_txt = f" · {' + '.join(extras)}" if extras else ""
            date_txt = f" · {span}" if span else ""
            count_txt = (
                f"{src['new_runs']} new of {src['total_runs']} runs"
                if src["new_runs"] < src["total_runs"]
                else f"{src['new_runs']} {'run' if src['new_runs'] == 1 else 'runs'}"
            )

            def handle_link(src_id: int = src["test_case_id"], src_proj: str = src["project_name"]) -> None:
                try:
                    res = services.link_runs_from_case(src_id, tc["id"])
                    if res["linked"] > 0:
                        skip_note = f" ({res['skipped']} already linked)" if res["skipped"] else ""
                        ui.notify(
                            f"Linked {res['linked']} run(s) from '{src_proj}' (#{src_id}){skip_note}",
                            type="positive",
                        )
                        if tc.get("status") == "PLANNED":
                            tc["status"] = "IN-PROGRESS"
                        on_data_changed()
                    else:
                        ui.notify("All matching captures are already linked to this test case.", type="info")
                except Exception as exc:
                    ui.notify(f"Link failed: {exc}", type="negative")

            with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
                with ui.row().classes("items-center gap-2 text-xs flex-wrap"):
                    ui.label(src["project_name"]).classes("font-semibold text-slate-100")
                    ui.label(f"Case #{src['test_case_id']}").classes(
                        "font-mono text-[11px] text-sky-300 bg-sky-950/80 border border-sky-800/70 rounded px-1.5 py-0.5"
                    )
                    ui.label(f"{count_txt}{extra_txt}{date_txt}").classes("text-slate-300")

                ui.button(
                    f"Link {src['new_runs']} {'Run' if src['new_runs'] == 1 else 'Runs'}",
                    icon="link",
                    on_click=handle_link,
                ).props("dense outline no-caps").classes(
                    "text-xs text-sky-200 border-sky-700 bg-sky-900/40 px-2.5"
                )


def _render_consistency_panel(runs: list[dict[str, Any]], consistency: dict[str, Any]) -> None:
    if consistency["run_count"] < 2:
        return
    label_by_id = {r["id"]: short_run_label(r, idx) for idx, r in enumerate(runs)}

    with ui.card().classes("w-full bg-slate-950/70 border border-slate-800 p-3.5 gap-2.5"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                ui.label("RUN-TO-RUN CONSISTENCY").classes("text-xs font-semibold tracking-wider text-slate-400")
                if consistency["is_consistent"]:
                    ui.label(f"✓ Runs consistent · KW p = {fmt_p(consistency['omnibus_p'])}").classes(
                        "text-xs font-mono px-2 py-0.5 rounded border bg-emerald-950/80 text-emerald-300 border-emerald-700/70"
                    )
                else:
                    ui.label(f"⚠ Run-to-run variance detected · KW p = {fmt_p(consistency['omnibus_p'])}").classes(
                        "text-xs font-mono px-2 py-0.5 rounded border bg-amber-950/80 text-amber-300 border-amber-700/70"
                    )
            ui.label("Pairwise Mann-Whitney U (Holm-adjusted)").classes("text-[11px] text-slate-500")

        if pattern := consistency.get("pattern"):
            is_info = pattern.get("severity") == "info"
            box_cls = "bg-sky-950/35 border-sky-700/50" if is_info else "bg-amber-950/35 border-amber-700/50"
            badge_cls = "text-sky-300" if is_info else "text-amber-300"
            icon = "ℹ" if is_info else "⚑"
            with ui.row().classes(f"w-full items-center gap-2.5 {box_cls} border rounded px-3 py-2 text-xs flex-wrap"):
                ui.label(f"{icon} {pattern['badge']}").classes(f"font-semibold {badge_cls} shrink-0")
                ui.label(pattern["summary"]).classes("text-slate-200")
                ui.label(pattern["advice"]).classes("text-slate-400 italic")

        with ui.grid(columns=3).classes("w-full gap-2"):
            for p in consistency["pairwise"]:
                a = label_by_id.get(p["run_a_id"], p["run_a_title"])
                b = label_by_id.get(p["run_b_id"], p["run_b_title"])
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
                        ui.label(f"Δ {p['median_diff_ms']:+.2f} ms").classes("text-slate-400")
                        ui.label(f"p = {fmt_p(p['p_adj'])}").classes(
                            "text-amber-300 font-semibold" if p["significant"] else "text-emerald-400"
                        )


def _render_run_card(
    tc: dict[str, Any],
    r: dict[str, Any],
    proj: dict[str, Any],
    on_data_changed: Callable[[], None],
) -> None:
    low_shots = r["stats"]["count"] < proj["min_valid_shots_per_run"]
    hw = r.get("hw_telemetry")
    ft = r.get("frame_time")
    pm_ft = r.get("pm_frametime")
    diag = r.get("diagnostics") or {"flags": [], "outlier_shot_ids": []}
    outlier_set = set(diag.get("outlier_shot_ids") or [])
    rid = r["id"]
    lat_src = r.get("latency_source")
    is_hw_lat = (lat_src or {}).get("measurement_class") == "HARDWARE_MEASUREMENT"

    def _delete_run() -> None:
        services.delete_test_run(rid)
        _OPEN_SHOT_INSPECTORS.discard(rid)
        ui.notify("Deleted test run", type="info")
        on_data_changed()

    def _attach_osltt(raw_bytes: bytes, filename: str) -> None:
        services.import_osltt_bytes(tc["id"], raw_bytes, filename, run_id=rid)
        ui.notify(f"Attached OSLTT {filename}", type="positive")
        on_data_changed()

    def _attach_pm(raw_bytes: bytes, filename: str) -> None:
        services.import_presentmon_bytes(tc["id"], raw_bytes, filename, run_id=rid)
        ui.notify(f"Attached PresentMon {filename}", type="positive")
        on_data_changed()

    def _attach_cfx(raw_bytes: bytes, filename: str) -> None:
        services.import_capframex_bytes(rid, raw_bytes, filename)
        ui.notify(f"Attached CapFrameX {filename}", type="positive")
        on_data_changed()

    with ui.card().classes("w-full bg-slate-950 border border-slate-800 px-4 py-3 gap-2.5"):
        # Header Row
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                ui.label(r["title"]).classes("font-semibold text-sm text-slate-100")
                latency_source_pill(lat_src)

                # Source capture provenance pills
                for cap in r.get("captures") or []:
                    src_sys = cap["source_system"]
                    c_cls = {
                        "OSLTT": "bg-emerald-950/70 text-emerald-300 border-emerald-800",
                        "PRESENTMON": "bg-cyan-950/70 text-cyan-300 border-cyan-800",
                        "CAPFRAMEX": "bg-indigo-950/70 text-indigo-300 border-indigo-800",
                    }.get(src_sys, "bg-slate-900 text-slate-300 border-slate-700")
                    ui.label(src_sys).classes(
                        f"font-mono text-[10px] px-1.5 py-0.5 rounded border {c_cls}"
                    ).tooltip(f"{cap['file_name']} ({cap['ingest_method']})")

                if r.get("is_shared"):
                    ui.label("Shared").classes(
                        "font-mono text-[10px] px-1.5 py-0.5 rounded border bg-sky-950/70 text-sky-300 border-sky-800"
                    ).tooltip("Capture is linked across multiple projects (zero-copy)")

                if r.get("is_anomaly"):
                    ui.label("⚠ Anomaly vs other runs").classes(
                        "text-xs bg-amber-950 text-amber-300 border border-amber-700 px-2 py-0.5 rounded"
                    )
                if low_shots and r["stats"]["count"] > 0:
                    ui.label(f"Low samples: {r['stats']['count']}/{proj['min_valid_shots_per_run']}").classes(
                        "text-xs bg-rose-950 text-rose-300 border border-rose-800 px-2 py-0.5 rounded"
                    )
                for flag in diag.get("flags", []):
                    ui.label(f"⚑ {flag}").classes(
                        "text-xs bg-amber-950/90 text-amber-300 border border-amber-700/80 px-2 py-0.5 rounded"
                    )

            with ui.row().classes("items-center gap-2 text-xs flex-wrap"):
                ui.label(f"Geomean: {fmt(r['stats']['geomean'])} ms").classes("font-mono text-emerald-400")
                ui.label(f"StdDev: {fmt(r['stats']['stddev'])} ms").classes("font-mono text-slate-400")

                if not r.get("has_osltt"):
                    _upload_button(
                        accept=".csv",
                        button_label="+ OSLTT",
                        on_bytes=_attach_osltt,
                        error_prefix="OSLTT import failed",
                        props="dense outline no-caps",
                        classes="text-xs text-emerald-300 border-emerald-800 bg-emerald-950/50 px-2",
                    )

                _upload_button(
                    accept=".csv",
                    button_label="Replace PM" if r.get("has_presentmon") else "+ PresentMon",
                    on_bytes=_attach_pm,
                    error_prefix="PresentMon import failed",
                    props="dense outline no-caps",
                    classes="text-xs text-cyan-300 border-cyan-800 bg-cyan-950/50 px-2",
                )

                _upload_button(
                    accept=".json",
                    button_label="Replace CFX" if r.get("has_capframex") else "+ CapFrameX",
                    on_bytes=_attach_cfx,
                    error_prefix="CapFrameX import failed",
                    props="dense outline no-caps",
                    classes="text-xs text-sky-300 border-sky-800 bg-sky-950/60 px-2",
                )

                ui.button(
                    "Delete",
                    on_click=lambda: confirm_dialog(
                        f'Delete test run "{r["title"]}"? (Shared captures stay intact in other projects.)',
                        _delete_run,
                    ),
                ).props("dense flat no-caps").classes("text-xs text-rose-400")

        if r.get("note"):
            ui.label(f"Note: {r['note']}").classes("text-xs text-slate-400 italic")

        # Derived Peripheral + Display Overhead (or Frame Warp reduction) when OSLTT and SW PC Latency coexist
        if r.get("peripheral_display_overhead_ms") is not None and r.get("pc_latency_stats"):
            pc_med = r["pc_latency_stats"]["median"]
            oh = float(r["peripheral_display_overhead_ms"])
            has_warp = any(
                str(s.get("mechanism") or "").upper() == "REPROJECTION_WARP"
                or "WARP" in str(s.get("technology_name") or "").upper()
                for s in (tc.get("tech_stack") or [])
            )
            with ui.row().classes(
                "w-full items-center gap-3 bg-emerald-950/25 border border-emerald-800/50 rounded px-3 py-1.5 text-xs font-mono flex-wrap"
            ):
                ui.label(f"OSLTT E2E Median: {fmt(r['stats']['median'])} ms").classes("text-emerald-300")
                ui.label(f"{r.get('pc_latency_source') or 'PC Latency'} Median: {fmt(pc_med)} ms").classes("text-sky-300")
                if oh < 0.0 and has_warp:
                    ui.label(f"Frame Warp Savings vs SW PC: {oh:+.2f} ms").classes(
                        "text-cyan-300 font-semibold"
                    ).tooltip("Actual reprojection reduction is even larger because OSLTT E2E still includes display scanout + pixel response.")
                elif oh < 0.0:
                    delta_cls = "text-slate-300" if abs(oh) <= 2.0 else "text-amber-300 font-semibold"
                    ui.label(f"E2E vs SW PC Delta: {oh:+.2f} ms").classes(delta_cls)
                else:
                    ui.label(f"Derived Peripheral + Display Overhead: {fmt(oh)} ms").classes("text-amber-300 font-semibold")

        # Coalesced Telemetry & Frame Time Grid
        if hw or ft:
            metrics: list[tuple[str, str, str]] = []
            if hw:
                gpu_load = fmt(hw.get("avg_gpu_load_pct"), 1)
                gpu_busy = fmt(ft.get("avg_gpu_busy_ms")) if ft else "—"
                metrics.append(("GPU Load / Busy", f"{gpu_load}% / {gpu_busy} ms", "text-slate-200"))
                pwr = fmt(hw.get("avg_gpu_power_w"), 0)
                tmp = fmt(hw.get("avg_gpu_temp_c"), 1)
                metrics.append(("GPU W / Temp", f"{pwr}W / {tmp}°C", "text-slate-200"))
                if hw.get("avg_vram_used_mb"):
                    metrics.append(("VRAM Used", f"{fmt(hw['avg_vram_used_mb'] / 1024.0, 2)} GB", "text-slate-200"))
                cpu_tot = fmt(hw.get("avg_cpu_total_load_pct"), 1)
                cpu_max = fmt(hw.get("avg_cpu_core_max_load_pct"), 1)
                metrics.append(("CPU Total / Max", f"{cpu_tot}% / {cpu_max}%", "text-slate-200"))
            if ft:
                metrics.append((
                    "Presents Avg / P99",
                    f"{fmt(ft.get('avg_ms_between_presents'))} / {fmt(ft.get('p99_ms_between_presents'))} ms",
                    "text-slate-200",
                ))
                metrics.append((
                    "Disp Chg Avg / P99",
                    f"{fmt(ft.get('avg_ms_between_display_change'))} / {fmt(ft.get('p99_ms_between_display_change'))} ms",
                    "text-slate-200",
                ))
            if r.get("pc_latency_stats"):
                metrics.append(("PC Latency (SW)", f"{fmt(r['pc_latency_stats']['geomean'])} ms", "text-sky-300"))
            elif ft and ft.get("legacy_avg_pc_latency_ms"):
                metrics.append(("PC Latency (CFX)", f"{fmt(ft['legacy_avg_pc_latency_ms'])} ms", "text-sky-300"))
            if pm_ft:
                if pm_ft.get("present_mode"):
                    metrics.append(("Present Mode", str(pm_ft["present_mode"]), "text-cyan-300"))
                if pm_ft.get("avg_ms_until_displayed"):
                    metrics.append(("Until Displayed", f"{fmt(pm_ft['avg_ms_until_displayed'])} ms", "text-slate-200"))
                if pm_ft.get("avg_abs_animation_error_ms") is not None:
                    metrics.append(("Anim Error (|avg|)", f"{fmt(pm_ft['avg_abs_animation_error_ms'], 3)} ms", "text-slate-200"))

            if metrics:
                with ui.element("div").classes(
                    "w-full grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-2 bg-slate-900/80 border border-slate-800 rounded p-2.5 text-xs"
                ):
                    for label, val, val_cls in metrics:
                        with ui.column().classes("gap-0 min-w-0"):
                            ui.label(label).classes("text-slate-500 text-[11px]")
                            ui.label(val).classes(f"font-mono truncate {val_cls}").tooltip(val)

        # Sample Inspector (DOM-safe cap for high-frequency PresentMon captures)
        measurements = r.get("measurements") or []
        if measurements:
            def on_inspector_toggle(e: Any) -> None:
                (_OPEN_SHOT_INSPECTORS.add if e.value else _OPEN_SHOT_INSPECTORS.discard)(rid)

            src_sys = (lat_src or {}).get("source_system") or "OSLTT"
            with ui.expansion(
                f"Inspect {len(measurements)} samples ({r['stats']['count']} included)",
                value=rid in _OPEN_SHOT_INSPECTORS,
                on_value_change=on_inspector_toggle,
            ).props("dense").classes("w-full text-xs text-slate-400"):
                if len(measurements) > _MAX_INLINE_SAMPLES:
                    ui.label(
                        f"Showing summary only: {len(measurements)} high-frequency {src_sys} samples "
                        f"(Min {fmt(r['stats']['min'])} · Med {fmt(r['stats']['median'])} · "
                        f"P95 {fmt(r['stats']['p95'])} · Max {fmt(r['stats']['max'])} ms). "
                        f"Individual checkboxes are enabled for captures with ≤ {_MAX_INLINE_SAMPLES} samples."
                    ).classes("text-xs text-slate-400 py-1")
                elif is_hw_lat:
                    ui.label("Columns: # · Click · Proc · Display · Total (ms) · Exclude").classes(
                        "text-[11px] font-mono text-slate-500 pb-1.5"
                    )
                    with ui.element("div").classes(
                        "w-full grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4 gap-1.5 font-mono text-xs"
                    ):
                        for m in measurements:
                            is_excl = bool(m["is_excluded"])
                            row_id = int(m.get("sample_row_id", m["id"]))
                            is_outlier = row_id in outlier_set
                            row_cls = (
                                "opacity-40 line-through bg-slate-900/40 border-slate-800/50"
                                if is_excl
                                else "bg-amber-950/30 border-amber-700/60 text-amber-200"
                                if is_outlier
                                else "bg-slate-900/60 border-slate-800/70 text-slate-200"
                            )

                            def on_excl_hw(e: Any, mid: int = row_id) -> None:
                                services.set_sample_excluded("OSLTT", mid, bool(e.value))
                                on_data_changed()

                            with ui.row().classes(
                                f"items-center justify-between gap-1.5 px-2 py-0.5 rounded border flex-nowrap {row_cls}"
                            ):
                                ui.label(f"#{m['sample_index']}").classes("w-8 text-slate-400 shrink-0")
                                ui.label(fmt(m.get("click_time_ms"), 3)).classes("w-12 text-right text-slate-400")
                                ui.label(fmt(m.get("processing_latency_ms"), 3)).classes("w-12 text-right text-slate-400")
                                ui.label(fmt(m.get("display_latency_ms"), 3)).classes("w-14 text-right text-slate-300")
                                ui.label(fmt(m["latency_ms"], 3)).classes(
                                    "w-14 text-right font-semibold "
                                    + ("text-amber-300" if is_outlier else "text-emerald-300")
                                )
                                ui.checkbox(value=is_excl, on_change=on_excl_hw).props("dense").tooltip("Exclude shot")
                else:
                    ui.label("Columns: Frame · Time (s) · Latency (ms) · Exclude").classes(
                        "text-[11px] font-mono text-slate-500 pb-1.5"
                    )
                    with ui.element("div").classes(
                        "w-full grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4 gap-1.5 font-mono text-xs"
                    ):
                        for m in measurements:
                            is_excl = bool(m["is_excluded"])
                            row_id = int(m["sample_row_id"])
                            is_outlier = row_id in outlier_set
                            row_cls = (
                                "opacity-40 line-through bg-slate-900/40 border-slate-800/50"
                                if is_excl
                                else "bg-amber-950/30 border-amber-700/60 text-amber-200"
                                if is_outlier
                                else "bg-slate-900/60 border-slate-800/70 text-slate-200"
                            )

                            def on_excl_sw(e: Any, mid: int = row_id, sys_name: str = src_sys) -> None:
                                services.set_sample_excluded(sys_name, mid, bool(e.value))
                                on_data_changed()

                            with ui.row().classes(
                                f"items-center justify-between gap-1.5 px-2 py-0.5 rounded border flex-nowrap {row_cls}"
                            ):
                                ui.label(f"F{m['sample_index']}").classes("w-12 text-slate-400 shrink-0")
                                ui.label(fmt(m.get("timestamp_s"), 2) + "s" if m.get("timestamp_s") is not None else "—").classes("w-14 text-right text-slate-400")
                                ui.label(fmt(m["latency_ms"], 3)).classes(
                                    "w-16 text-right font-semibold "
                                    + ("text-amber-300" if is_outlier else "text-sky-300")
                                )
                                ui.checkbox(value=is_excl, on_change=on_excl_sw).props("dense").tooltip("Exclude sample")


def render_runs_drawer(
    tc: dict[str, Any],
    proj: dict[str, Any],
    on_data_changed: Callable[[], None],
) -> None:
    """Render the inline expandable runs inspector for a single v2 test case."""
    data = services.list_test_runs(tc["id"])
    runs = data["runs"]
    agg = data["aggregate_stats"]
    consistency = data["run_consistency"]
    matching_sources = [s for s in (data.get("matching_sources") or []) if s.get("new_runs", 0) > 0]
    osltt_label = build_osltt_label(tc)

    # Header: Aggregate Stats, Copy OSLTT Label, Status Selector
    with ui.row().classes("w-full items-center justify-between flex-wrap gap-3 border-b border-slate-800 pb-3"):
        with ui.column().classes("gap-1"):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                ui.label(osltt_label).classes(
                    "font-mono text-xs bg-slate-950 border border-slate-700 rounded px-2 py-0.5 text-slate-200"
                )
                ui.button("Copy Label", on_click=lambda: copy_to_clipboard(osltt_label)).props(
                    "dense flat no-caps"
                ).classes("text-xs text-emerald-400")

            ui.label(
                f"Combined ({agg['count']} valid samples): Geomean {fmt(agg['geomean'])} ms · "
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

    # Compact Run Import Bar (OSLTT CSV or PresentMon 2.6 CSV)
    with ui.row().classes("w-full items-center gap-3 bg-slate-950/60 border border-slate-800 rounded-lg px-3 py-2 flex-wrap"):
        title_input = ui.input(label="Run Title (optional)", placeholder="Defaults to filename").props(
            "dense outlined"
        ).classes("w-56")
        note_input = ui.input(label="Note (optional)", placeholder="e.g. Run 1").props(
            "dense outlined"
        ).classes("w-56")

        def _import_osltt(raw_bytes: bytes, filename: str) -> None:
            services.import_osltt_bytes(
                tc["id"], raw_bytes, filename=filename, title=title_input.value or "", note=note_input.value or ""
            )
            title_input.value = ""
            note_input.value = ""
            ui.notify(f"Imported OSLTT {filename}", type="positive")
            if tc.get("status") == "PLANNED":
                tc["status"] = "IN-PROGRESS"
            on_data_changed()

        def _import_presentmon(raw_bytes: bytes, filename: str) -> None:
            services.import_presentmon_bytes(
                tc["id"], raw_bytes, filename=filename, title=title_input.value or "", note=note_input.value or ""
            )
            title_input.value = ""
            note_input.value = ""
            ui.notify(f"Imported PresentMon {filename}", type="positive")
            if tc.get("status") == "PLANNED":
                tc["status"] = "IN-PROGRESS"
            on_data_changed()

        _upload_button(
            accept=".csv",
            button_label="Import OSLTT CSV",
            on_bytes=_import_osltt,
            error_prefix="OSLTT import failed",
            icon="upload_file",
            classes="bg-emerald-600 text-white text-xs",
        )
        _upload_button(
            accept=".csv",
            button_label="Import PresentMon CSV",
            on_bytes=_import_presentmon,
            error_prefix="PresentMon import failed",
            icon="upload_file",
            classes="bg-cyan-700 text-white text-xs",
        )

    _render_matching_sources_banner(tc, matching_sources, on_data_changed)
    render_runs_box_plot(runs)
    _render_consistency_panel(runs, consistency)
    for r in runs:
        _render_run_card(tc, r, proj, on_data_changed)
