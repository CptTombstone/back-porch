from __future__ import annotations

import asyncio
from typing import Any, Callable

from nicegui import background_tasks, run, ui

import services
from ui.echart_helpers import build_waveform_overlay_option, echart_palette
from ui.helpers import create_hidden_uploader, current_client, fmt, safe_notify, segmented_toggle


_FLAG_META: dict[str, tuple[str, str, str]] = {
    "prestep_shelf": (
        "SHELF",
        "ll-badge-warn",
        "Intermediate partial-rise shelf (>= 2 ms stall before full transition — classic Frame Gen blended-frame staircase)",
    ),
    "spike_rebound": (
        "SPIKE",
        "ll-badge-warn",
        "Earlier transient spike crossed threshold and rebounded to baseline before the true transition",
    ),
    "stock_early_trigger": (
        "EARLY",
        "ll-badge-danger",
        "OSLTT stock latency triggered significantly earlier than t50 (likely caught on a prestep shelf or early glitch)",
    ),
    "low_contrast": (
        "LOW-C",
        "ll-badge-warn",
        "Low photodiode contrast / SNR between baseline and plateau ADC",
    ),
    "no_transition": (
        "NO-TR",
        "ll-badge-danger",
        "Signal did not sustain a 90% transition within the capture window",
    ),
}


def _render_flag_pills(flags: list[str] | tuple[str, ...]) -> None:
    if not flags:
        ui.label("—").classes("ll-text-subtle text-[0.6875rem]")
        return
    with ui.row().classes("items-center gap-1 flex-wrap"):
        for f in flags:
            short_lbl, badge_cls, tip = _FLAG_META.get(
                f, (f.upper()[:6], "ll-badge-neutral", f)
            )
            ui.label(short_lbl).classes(
                f"ll-badge {badge_cls} text-[0.625rem] px-1 py-0"
            ).tooltip(tip)


def _format_bytes(n_bytes: int) -> str:
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024.0 * 1024.0):.2f} MB"
    if n_bytes >= 1024:
        return f"{n_bytes / 1024.0:.1f} KB"
    return f"{n_bytes} B"


def _compute_live_summary(shots: list[dict[str, Any]]) -> dict[str, float | None]:
    """Recompute active (non-excluded) summary means/medians immediately after a toggle."""
    stock_vals = [float(s["stock_ms"]) for s in shots if not s.get("is_excluded")]
    t50_vals = [float(s["t50_ms"]) for s in shots if not s.get("is_excluded") and s.get("t50_ms") is not None]
    t10_vals = [float(s["t10_ms"]) for s in shots if not s.get("is_excluded") and s.get("t10_ms") is not None]
    t90_vals = [float(s["t90_ms"]) for s in shots if not s.get("is_excluded") and s.get("t90_ms") is not None]
    rise_vals = [
        float(s["rise_time_ms"]) for s in shots if not s.get("is_excluded") and s.get("rise_time_ms") is not None
    ]

    def _mean(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 3) if xs else None

    def _med(xs: list[float]) -> float | None:
        if not xs:
            return None
        s = sorted(xs)
        m = len(s) // 2
        return round((s[m] if len(s) % 2 == 1 else 0.5 * (s[m - 1] + s[m])), 3)

    return {
        "mean_stock_ms": _mean(stock_vals),
        "median_stock_ms": _med(stock_vals),
        "mean_t50_ms": _mean(t50_vals),
        "median_t50_ms": _med(t50_vals),
        "mean_t10_ms": _mean(t10_vals),
        "mean_t90_ms": _mean(t90_vals),
        "mean_rise_ms": _mean(rise_vals),
    }


def open_run_waveform_inspector(
    run_id: int,
    case_id: int,
    run_title: str,
    *,
    dark_mode: bool = True,
    ui_density: str = "comfortable",
    on_mutated: Callable[[], None] | None = None,
) -> None:
    """Open the lazy-loaded Run Waveform Inspector dialog (all DB/blob work runs in run.io_bound)."""
    pal = echart_palette(dark_mode, density=ui_density)
    state: dict[str, Any] = {
        "loading": True,
        "error": None,
        "bundle": None,
        "y_mode": "normalized",
        "zoom_mode": "transition",
        "show_excluded": True,
        "flagged_only": False,
        "selected_shot_id": None,
        "busy": False,
    }
    chart_holder: dict[str, Any] = {"chart": None}
    client = current_client()

    with ui.dialog().props("maximized=false") as dlg:
        with ui.card().classes("ll-dialog p-0 gap-0 overflow-hidden").style(
            "width: 92vw; max-width: 1420px; height: 86vh; max-height: 920px; display: flex; flex-direction: column;"
        ):
            def _chart_option() -> dict[str, Any]:
                b = state["bundle"]
                shots = b["shots"]
                x_max = b.get("suggested_x_max_ms") if state["zoom_mode"] == "transition" else b.get("max_capture_ms")
                return build_waveform_overlay_option(
                    shots,
                    b["summary"],
                    pal,
                    y_mode=state["y_mode"],
                    selected_shot_id=state["selected_shot_id"],
                    x_max_ms=x_max,
                    full_x_max_ms=b.get("max_capture_ms"),
                    show_excluded=state["show_excluded"],
                    flagged_only=state["flagged_only"],
                )

            def _update_chart_in_place() -> None:
                ch = chart_holder.get("chart")
                if ch is None or state["bundle"] is None:
                    return
                new_opt = _chart_option()
                ch.options.clear()
                ch.options.update(new_opt)
                ch.update()

            async def _load_bundle(*, preserve_selection: bool = False) -> None:
                state["loading"] = True
                state["error"] = None
                if not preserve_selection:
                    state["selected_shot_id"] = None
                inspector_body.refresh()
                try:
                    bundle = await run.io_bound(services.get_run_waveforms, int(run_id))
                except Exception as exc:
                    state["error"] = str(exc)
                    state["loading"] = False
                    inspector_body.refresh()
                    return
                state["bundle"] = bundle
                state["loading"] = False
                inspector_body.refresh()

            async def _recompute_thresholds() -> None:
                if state["busy"]:
                    return
                state["busy"] = True
                try:
                    res = await run.io_bound(services.recompute_run_waveforms, int(run_id))
                    bundle = await run.io_bound(services.get_run_waveforms, int(run_id))
                    state["bundle"] = bundle
                    inspector_body.refresh()
                    safe_notify(
                        f"Recomputed {res['recomputed']} waveform(s) ({res['flagged']} flagged)",
                        client=client,
                        type="positive",
                    )
                    if on_mutated is not None:
                        on_mutated()
                except Exception as exc:
                    safe_notify(f"Recompute failed: {exc}", client=client, type="negative")
                finally:
                    state["busy"] = False

            async def _attach_raw_csv(raw_bytes: bytes, filename: str) -> None:
                if state["busy"]:
                    return
                state["busy"] = True
                try:
                    res = await run.io_bound(
                        services.attach_raw_osltt_waveforms_to_run,
                        int(run_id),
                        raw_bytes,
                        filename,
                    )
                    bundle = await run.io_bound(services.get_run_waveforms, int(run_id))
                    state["bundle"] = bundle
                    inspector_body.refresh()
                    safe_notify(
                        f"Attached {res['attached']}/{res['total_shots']} raw waveforms from {filename}",
                        client=client,
                        type="positive",
                    )
                    if on_mutated is not None:
                        on_mutated()
                except Exception as exc:
                    safe_notify(f"Raw waveform attach failed: {exc}", client=client, type="negative")
                finally:
                    state["busy"] = False

            pick_raw_csv = create_hidden_uploader(
                accept=".csv",
                on_bytes=lambda b, fn: background_tasks.create(_attach_raw_csv(b, fn)),
                error_prefix="Raw OSLTT upload failed",
            )

            async def _toggle_shot_excluded(shot: dict[str, Any], new_excl: bool) -> None:
                if state["busy"]:
                    return
                state["busy"] = True
                s_rid = int(shot["sample_row_id"])
                try:
                    await run.io_bound(services.set_sample_excluded, "OSLTT", s_rid, bool(new_excl))
                except Exception as exc:
                    safe_notify(f"Failed to update shot: {exc}", client=client, type="negative")
                    state["busy"] = False
                    return
                state["busy"] = False
                shot["is_excluded"] = bool(new_excl)
                b = state["bundle"]
                if b is not None:
                    b["summary"] = _compute_live_summary(b["shots"])
                    b["excluded_count"] = sum(1 for s in b["shots"] if s["is_excluded"])
                    b["valid_count"] = sum(1 for s in b["shots"] if not s["is_excluded"])
                    b["flagged_count"] = sum(
                        1 for s in b["shots"] if not s["is_excluded"] and bool(s["flags"])
                    )
                _update_chart_in_place()
                summary_strip.refresh()
                shot_table_panel.refresh()
                selected_strip.refresh()
                safe_notify(
                    f"Shot #{shot['shot_number']} {'excluded' if new_excl else 're-included'} — stats recalculated",
                    client=client,
                    type="info",
                )
                if on_mutated is not None:
                    on_mutated()

            # --- Dialog Header ---
            with ui.row().classes(
                "w-full items-center justify-between px-4 py-2.5 ll-surface-alt ll-border-b shrink-0 gap-2"
            ):
                with ui.row().classes("items-center gap-2 min-w-0 flex-1"):
                    ui.icon("waves", size="18px").classes("ll-text-accent shrink-0")
                    ui.label(f"Waveform Inspector — {run_title}").classes(
                        "text-sm font-semibold ll-text truncate"
                    ).tooltip(run_title)
                    ui.label(f"Case #{case_id} · Run #{run_id}").classes(
                        "ll-badge ll-badge-neutral ll-num shrink-0"
                    )
                ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

            # --- Scoped Body Refreshable ---
            @ui.refreshable
            def summary_strip() -> None:
                b = state["bundle"]
                if not b or not b.get("has_waveforms"):
                    return
                sm = b["summary"]
                m_stock = sm.get("mean_stock_ms")
                m_t50 = sm.get("mean_t50_ms")
                m_rise = sm.get("mean_rise_ms")
                delta = (float(m_t50) - float(m_stock)) if (m_t50 is not None and m_stock is not None) else None
                delta_cls = (
                    "ll-badge-warn"
                    if (delta is not None and abs(delta) >= 1.5)
                    else "ll-badge-neutral"
                )
                with ui.row().classes("items-center gap-2 flex-wrap ll-num text-xs"):
                    ui.label(f"Stock: {fmt(m_stock)} ms").classes("ll-badge ll-badge-neutral")
                    ui.label(f"t50: {fmt(m_t50)} ms").classes("ll-badge ll-badge-ok")
                    if delta is not None:
                        ui.label(f"Δ t50−Stock: {delta:+.2f} ms").classes(f"ll-badge {delta_cls}").tooltip(
                            "Positive delta indicates stock OSLTT triggered earlier than 50% optical rise"
                        )
                    ui.label(f"Rise (10–90%): {fmt(m_rise)} ms").classes("ll-badge ll-badge-info")
                    if b["flagged_count"] > 0:
                        ui.label(f"Flagged: {b['flagged_count']}").classes("ll-badge ll-badge-warn")
                    else:
                        ui.label("Flagged: 0").classes("ll-badge ll-badge-ok")
                    ui.label(
                        f"{b['waveform_count']} traces · {_format_bytes(int(b['total_blob_bytes']))}"
                    ).classes("text-[0.6875rem] ll-text-subtle")

            @ui.refreshable
            def selected_strip() -> None:
                b = state["bundle"]
                if not b or not b.get("has_waveforms"):
                    return
                sel_id = state["selected_shot_id"]
                shot = next(
                    (s for s in b["shots"] if int(s["sample_row_id"]) == sel_id),
                    None,
                )
                with ui.row().classes(
                    "w-full items-center justify-between px-3 py-1.5 ll-surface-alt ll-divider-t text-xs ll-num gap-2 flex-wrap shrink-0"
                ):
                    if shot is None:
                        ui.label(
                            "Click any shot in the table to highlight its trace and inspect t10 / t50 / t90 markers."
                        ).classes("text-[0.72rem] ll-text-subtle font-sans")
                    else:
                        d_shot = (
                            (float(shot["t50_ms"]) - float(shot["stock_ms"]))
                            if shot.get("t50_ms") is not None
                            else None
                        )
                        with ui.row().classes("items-center gap-2.5 flex-wrap"):
                            ui.label(f"Shot #{shot['shot_number']}").classes("font-semibold ll-text")
                            ui.label(f"Stock {fmt(shot['stock_ms'], 2)} ms").classes("ll-text-warning")
                            ui.label(f"t10 {fmt(shot['t10_ms'], 2)}").classes("ll-text-info")
                            ui.label(f"t50 {fmt(shot['t50_ms'], 2)} ms").classes("ll-text-positive font-semibold")
                            ui.label(f"t90 {fmt(shot['t90_ms'], 2)}").classes("ll-text-muted")
                            ui.label(f"Rise {fmt(shot['rise_time_ms'], 2)} ms").classes("ll-text-muted")
                            if d_shot is not None:
                                ui.label(f"Δ {d_shot:+.2f} ms").classes(
                                    "ll-text-warning font-semibold" if abs(d_shot) >= 1.5 else "ll-text-muted"
                                )
                            ui.label(
                                f"ADC {fmt(shot['baseline_adc'], 0)}→{fmt(shot['plateau_adc'], 0)} (Δ {fmt(shot['contrast_adc'], 0)})"
                            ).classes("ll-text-subtle")
                            _render_flag_pills(shot.get("flags") or [])
                        ui.button(
                            "Clear",
                            color=None,
                            on_click=lambda: (
                                state.__setitem__("selected_shot_id", None),
                                _update_chart_in_place(),
                                shot_table_panel.refresh(),
                                selected_strip.refresh(),
                            ),
                        ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.6875rem] px-1.5")

            @ui.refreshable
            def shot_table_panel() -> None:
                b = state["bundle"]
                if not b or not b.get("has_waveforms"):
                    return
                shots = b["shots"]
                vis_shots = [
                    s
                    for s in shots
                    if (state["show_excluded"] or not s["is_excluded"])
                    and (not state["flagged_only"] or bool(s["flags"]))
                ]
                sel_id = state["selected_shot_id"]

                with ui.column().classes("w-full gap-0"):
                    with ui.row().classes(
                        "w-full ll-table-head px-2 py-1.5 items-center flex-nowrap gap-1.5 sticky top-0 z-10"
                    ):
                        ui.label("#").classes("w-7 shrink-0")
                        ui.label("Stock").classes("w-12 text-right shrink-0")
                        ui.label("t10").classes("w-11 text-right shrink-0")
                        ui.label("t50").classes("w-12 text-right shrink-0")
                        ui.label("t90").classes("w-11 text-right shrink-0")
                        ui.label("Rise").classes("w-11 text-right shrink-0")
                        ui.label("Flags").classes("flex-1 min-w-0")
                        ui.label("Excl").classes("w-8 text-right shrink-0")

                    if not vis_shots:
                        ui.label("No shots match the current filter.").classes("text-xs ll-text-subtle p-3")
                        return

                    for s in vis_shots:
                        s_rid = int(s["sample_row_id"])
                        is_excl = bool(s["is_excluded"])
                        is_flagged = bool(s["flags"])
                        is_sel = sel_id == s_rid

                        row_cls = (
                            "w-full ll-flat-row items-center px-2 py-1 flex-nowrap gap-1.5 text-[0.72rem] ll-num cursor-pointer"
                        )
                        if is_excl:
                            row_cls += " ll-flat-row--excluded"
                        elif is_flagged:
                            row_cls += " ll-flat-row--outlier"
                        extra_style = (
                            "background-color: var(--ll-selected); border-left: 2px solid var(--ll-accent);"
                            if is_sel
                            else ""
                        )

                        def _select_row(_e: Any = None, target_id: int = s_rid) -> None:
                            state["selected_shot_id"] = None if state["selected_shot_id"] == target_id else target_id
                            _update_chart_in_place()
                            shot_table_panel.refresh()
                            selected_strip.refresh()

                        with ui.row().classes(row_cls).style(extra_style).on("click", _select_row):
                            ui.label(f"#{s['shot_number']}").classes("w-7 shrink-0 ll-text-subtle")
                            ui.label(fmt(s["stock_ms"], 2)).classes("w-12 text-right shrink-0 ll-text-muted")
                            ui.label(fmt(s["t10_ms"], 1) if s["t10_ms"] is not None else "—").classes(
                                "w-11 text-right shrink-0 ll-text-subtle"
                            )
                            ui.label(fmt(s["t50_ms"], 2) if s["t50_ms"] is not None else "—").classes(
                                "w-12 text-right shrink-0 font-semibold "
                                + ("ll-text-warning" if is_flagged and not is_excl else "ll-text-positive")
                            )
                            ui.label(fmt(s["t90_ms"], 1) if s["t90_ms"] is not None else "—").classes(
                                "w-11 text-right shrink-0 ll-text-subtle"
                            )
                            ui.label(fmt(s["rise_time_ms"], 1) if s["rise_time_ms"] is not None else "—").classes(
                                "w-11 text-right shrink-0 ll-text-muted"
                            )
                            with ui.element("div").classes("flex-1 min-w-0"):
                                _render_flag_pills(s.get("flags") or [])
                            with ui.row().classes("w-8 justify-end shrink-0").on("click.stop", lambda: None):
                                ui.checkbox(
                                    value=is_excl,
                                    on_change=lambda e, sh=s: background_tasks.create(
                                        _toggle_shot_excluded(sh, bool(e.value))
                                    ),
                                ).props("dense")

            @ui.refreshable
            def inspector_body() -> None:
                chart_holder["chart"] = None
                if state["loading"]:
                    with ui.column().classes("w-full flex-1 items-center justify-center gap-2 p-8"):
                        ui.spinner("dots", size="32px").classes("ll-text-accent")
                        ui.label("Decompressing raw photodiode traces…").classes("text-xs ll-text-muted")
                    return

                if state["error"]:
                    with ui.column().classes("w-full flex-1 items-center justify-center gap-2 p-8"):
                        ui.icon("error_outline", size="32px").classes("ll-text-danger")
                        ui.label(f"Could not load waveforms: {state['error']}").classes("text-xs ll-text-danger")
                    return

                b = state["bundle"]
                if not b or not b.get("has_waveforms"):
                    sm = (b or {}).get("summary") or {}
                    with ui.column().classes("w-full flex-1 items-center justify-center gap-3 p-8 text-center"):
                        ui.icon("waves", size="40px").classes("ll-text-subtle opacity-60")
                        ui.label("No Raw Photodiode Waveforms Stored for This Run").classes(
                            "text-sm font-semibold ll-text"
                        )
                        ui.label(
                            "This run was recorded before raw ADC waveform capture was enabled or imported from a processed-only OSLTT CSV. "
                            "All future Direct Serial runs and raw OSLTT CSV imports will store full compressed traces automatically."
                        ).classes("text-xs ll-text-muted max-w-lg")
                        if sm.get("mean_stock_ms") is not None:
                            ui.label(
                                f"Stock OSLTT Summary: Mean {fmt(sm['mean_stock_ms'])} ms · Median {fmt(sm['median_stock_ms'])} ms · {b['valid_count']}/{b['shot_count']} valid shots"
                            ).classes("ll-badge ll-badge-neutral ll-num")
                        if b and b.get("shot_count", 0) > 0:
                            ui.button(
                                "Attach Matching *-RAW-OSLTT.csv…",
                                icon="upload_file",
                                color=None,
                                on_click=pick_raw_csv,
                            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-3 mt-1")
                    return

                # Toolbar
                with ui.row().classes(
                    "w-full items-center justify-between px-4 py-2 ll-surface ll-border-b gap-2 flex-wrap shrink-0"
                ):
                    summary_strip()

                    with ui.row().classes("items-center gap-2 flex-wrap shrink-0"):
                        def _set_y(mode: str) -> None:
                            if state["y_mode"] != mode:
                                state["y_mode"] = mode
                                _update_chart_in_place()

                        segmented_toggle(
                            [
                                ("normalized", "Normalized (0–100%)", "percent"),
                                ("raw", "Raw ADC", "memory"),
                            ],
                            state["y_mode"],
                            _set_y,
                        )

                        def _set_zoom(mode: str) -> None:
                            if state["zoom_mode"] != mode:
                                state["zoom_mode"] = mode
                                _update_chart_in_place()

                        segmented_toggle(
                            [
                                ("transition", "Transition Zoom", "zoom_in"),
                                ("full", "Full Window", "fit_screen"),
                            ],
                            state["zoom_mode"],
                            _set_zoom,
                        )

                        def _toggle_excl_vis(e: Any) -> None:
                            state["show_excluded"] = bool(e.value)
                            _update_chart_in_place()
                            shot_table_panel.refresh()

                        def _toggle_flagged_only(e: Any) -> None:
                            state["flagged_only"] = bool(e.value)
                            _update_chart_in_place()
                            shot_table_panel.refresh()

                        ui.checkbox("Excluded", value=state["show_excluded"], on_change=_toggle_excl_vis).props(
                            "dense"
                        ).classes("text-xs ll-text-muted")
                        ui.checkbox("Flagged Only", value=state["flagged_only"], on_change=_toggle_flagged_only).props(
                            "dense"
                        ).classes("text-xs ll-text-muted")

                        ui.button(
                            "Recompute Thresholds",
                            icon="refresh",
                            color=None,
                            on_click=lambda: background_tasks.create(_recompute_thresholds()),
                        ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5").tooltip(
                            "Re-analyze stored ADC blobs and update t10/t50/t90 & diagnostic flags without altering stock latency"
                        )

                # Main Split: Left Chart (64%) + Right Shot Table (36%)
                with ui.row().classes("w-full flex-1 min-h-0 gap-0 flex-nowrap overflow-hidden"):
                    with ui.column().classes("h-full min-w-0 gap-0 ll-border-r").style("flex: 0 0 64%;"):
                        with ui.element("div").classes("w-full flex-1 min-h-0 relative"):
                            chart_holder["chart"] = ui.echart(
                                _chart_option(),
                                renderer="canvas",
                            ).classes("w-full h-full")
                        selected_strip()

                    with ui.column().classes("h-full min-w-0 gap-0 overflow-hidden").style("flex: 1;"):
                        with ui.row().classes("w-full items-center justify-between px-2.5 py-1.5 ll-surface-alt ll-border-b shrink-0"):
                            ui.label("Per-Shot Thresholds & Flags").classes("ll-section-label")
                            ui.label("Click row to highlight").classes("text-[0.6875rem] ll-text-subtle")
                        with ui.element("div").classes("w-full flex-1 overflow-y-auto"):
                            shot_table_panel()

            inspector_body()

    dlg.open()
    background_tasks.create(_load_bundle())


def open_case_waveform_inspector(
    case_id: int,
    case_title: str,
    *,
    dark_mode: bool = True,
    ui_density: str = "comfortable",
    on_mutated: Callable[[], None] | None = None,
) -> None:
    """Open the case-level Waveform Inspector overlaying all runs of a test case."""
    pal = echart_palette(dark_mode, density=ui_density)
    state: dict[str, Any] = {
        "loading": True,
        "error": None,
        "bundle": None,
        "y_mode": "normalized",
        "zoom_mode": "transition",
        "show_excluded": False,
        "flagged_only": False,
        "hidden_runs": set(),
    }
    chart_holder: dict[str, Any] = {"chart": None}

    with ui.dialog().props("maximized=false") as dlg:
        with ui.card().classes("ll-dialog p-0 gap-0 overflow-hidden").style(
            "width: 92vw; max-width: 1420px; height: 84vh; max-height: 900px; display: flex; flex-direction: column;"
        ):
            def _visible_shots() -> list[dict[str, Any]]:
                b = state["bundle"]
                if not b:
                    return []
                out: list[dict[str, Any]] = []
                for rb in b["runs"]:
                    if int(rb["run_id"]) in state["hidden_runs"]:
                        continue
                    r_idx = int(rb["run_index"])
                    for sh in rb["shots"]:
                        if sh.get("has_waveform"):
                            out.append({**sh, "run_index": r_idx})
                return out

            def _chart_option() -> dict[str, Any]:
                b = state["bundle"]
                shots = _visible_shots()
                summary = _compute_live_summary(shots) if shots else b["summary"]
                x_max = b.get("suggested_x_max_ms") if state["zoom_mode"] == "transition" else b.get("max_capture_ms")
                return build_waveform_overlay_option(
                    shots,
                    summary,
                    pal,
                    y_mode=state["y_mode"],
                    x_max_ms=x_max,
                    full_x_max_ms=b.get("max_capture_ms"),
                    show_excluded=state["show_excluded"],
                    flagged_only=state["flagged_only"],
                )

            def _update_chart() -> None:
                ch = chart_holder.get("chart")
                if ch is None or state["bundle"] is None:
                    return
                opt = _chart_option()
                ch.options.clear()
                ch.options.update(opt)
                ch.update()

            async def _load_case() -> None:
                state["loading"] = True
                state["error"] = None
                body.refresh()
                try:
                    bundle = await run.io_bound(services.get_case_waveforms, int(case_id))
                except Exception as exc:
                    state["error"] = str(exc)
                    state["loading"] = False
                    body.refresh()
                    return
                state["bundle"] = bundle
                state["loading"] = False
                body.refresh()

            with ui.row().classes(
                "w-full items-center justify-between px-4 py-2.5 ll-surface-alt ll-border-b shrink-0 gap-2"
            ):
                with ui.row().classes("items-center gap-2 min-w-0 flex-1"):
                    ui.icon("waves", size="18px").classes("ll-text-accent shrink-0")
                    ui.label(f"Case Waveforms — {case_title}").classes("text-sm font-semibold ll-text truncate")
                    ui.label(f"Case #{case_id}").classes("ll-badge ll-badge-neutral ll-num shrink-0")
                ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

            @ui.refreshable
            def body() -> None:
                chart_holder["chart"] = None
                if state["loading"]:
                    with ui.column().classes("w-full flex-1 items-center justify-center gap-2 p-8"):
                        ui.spinner("dots", size="32px").classes("ll-text-accent")
                        ui.label("Loading case waveform overlays…").classes("text-xs ll-text-muted")
                    return
                if state["error"]:
                    with ui.column().classes("w-full flex-1 items-center justify-center gap-2 p-8"):
                        ui.label(f"Error loading case waveforms: {state['error']}").classes("text-xs ll-text-danger")
                    return
                b = state["bundle"]
                if not b or not b.get("has_waveforms"):
                    with ui.column().classes("w-full flex-1 items-center justify-center gap-2 p-8 text-center"):
                        ui.icon("waves", size="40px").classes("ll-text-subtle opacity-60")
                        ui.label("No Raw Photodiode Waveforms Stored for This Test Case").classes(
                            "text-sm font-semibold ll-text"
                        )
                        ui.label(
                            "None of the runs in this case have raw OSLTT ADC traces stored yet. "
                            "Open any individual run to attach a historical *-RAW-OSLTT.csv, or record a new Direct Serial run."
                        ).classes("text-xs ll-text-muted max-w-lg")
                    return

                sm = b["summary"]
                with ui.row().classes(
                    "w-full items-center justify-between px-4 py-2 ll-surface ll-border-b gap-2 flex-wrap shrink-0"
                ):
                    with ui.row().classes("items-center gap-2 flex-wrap ll-num text-xs"):
                        ui.label(f"Mean Stock: {fmt(sm.get('mean_stock_ms'))} ms").classes("ll-badge ll-badge-neutral")
                        ui.label(f"Mean t50: {fmt(sm.get('mean_t50_ms'))} ms").classes("ll-badge ll-badge-ok")
                        ui.label(f"Mean Rise: {fmt(sm.get('mean_rise_ms'))} ms").classes("ll-badge ll-badge-info")
                        ui.label(f"{b['waveform_count']} traces across {b['run_count']} runs").classes(
                            "text-[0.6875rem] ll-text-subtle"
                        )

                    with ui.row().classes("items-center gap-2 flex-wrap shrink-0"):
                        segmented_toggle(
                            [("normalized", "Normalized (0–100%)", "percent"), ("raw", "Raw ADC", "memory")],
                            state["y_mode"],
                            lambda m: (state.__setitem__("y_mode", m), _update_chart()),
                        )
                        segmented_toggle(
                            [("transition", "Transition Zoom", "zoom_in"), ("full", "Full Window", "fit_screen")],
                            state["zoom_mode"],
                            lambda m: (state.__setitem__("zoom_mode", m), _update_chart()),
                        )
                        ui.checkbox(
                            "Flagged Only",
                            value=state["flagged_only"],
                            on_change=lambda e: (state.__setitem__("flagged_only", bool(e.value)), _update_chart()),
                        ).props("dense").classes("text-xs ll-text-muted")

                with ui.row().classes("w-full flex-1 min-h-0 gap-0 flex-nowrap overflow-hidden"):
                    with ui.element("div").classes("h-full min-w-0 ll-border-r relative").style("flex: 0 0 72%;"):
                        chart_holder["chart"] = ui.echart(_chart_option(), renderer="canvas").classes("w-full h-full")

                    with ui.column().classes("h-full min-w-0 gap-0 overflow-hidden").style("flex: 1;"):
                        with ui.row().classes("w-full items-center justify-between px-3 py-1.5 ll-surface-alt ll-border-b shrink-0"):
                            ui.label("Runs Overlay").classes("ll-section-label")
                            ui.label("Toggle visibility").classes("text-[0.6875rem] ll-text-subtle")
                        with ui.element("div").classes("w-full flex-1 overflow-y-auto"):
                            for rb in b["runs"]:
                                rid = int(rb["run_id"])
                                has_wf = bool(rb["has_waveforms"])
                                r_sm = rb["summary"]
                                with ui.row().classes(
                                    "w-full ll-flat-row items-center justify-between px-2.5 py-1.5 gap-2 text-xs ll-num flex-nowrap"
                                ):
                                    def _toggle_run(e: Any, xrid: int = rid) -> None:
                                        if bool(e.value):
                                            state["hidden_runs"].discard(xrid)
                                        else:
                                            state["hidden_runs"].add(xrid)
                                        _update_chart()

                                    with ui.row().classes("items-center gap-1.5 min-w-0 flex-1 flex-nowrap"):
                                        cb = ui.checkbox(
                                            value=(has_wf and rid not in state["hidden_runs"]),
                                            on_change=_toggle_run,
                                        ).props("dense")
                                        if not has_wf:
                                            cb.disable()
                                        with ui.column().classes("gap-0 min-w-0"):
                                            ui.label(f"Run {rb['run_index']} · {rb['title']}").classes(
                                                "truncate font-semibold ll-text text-[0.72rem]"
                                            )
                                            if has_wf:
                                                ui.label(
                                                    f"Stock {fmt(r_sm.get('mean_stock_ms'), 1)} · t50 {fmt(r_sm.get('mean_t50_ms'), 1)} ms · {rb['flagged_count']} flagged"
                                                ).classes("text-[0.66rem] ll-text-muted")
                                            else:
                                                ui.label("No raw traces").classes("text-[0.66rem] ll-text-subtle")

                                    ui.button(
                                        "Inspect",
                                        color=None,
                                        on_click=lambda xrid=rid, rt=rb["title"]: open_run_waveform_inspector(
                                            xrid,
                                            case_id,
                                            rt,
                                            dark_mode=dark_mode,
                                            ui_density=ui_density,
                                            on_mutated=on_mutated,
                                        ),
                                    ).props("dense no-caps").classes("ll-btn-secondary text-[0.66rem] px-2 shrink-0")

            body()

    dlg.open()
    background_tasks.create(_load_case())
