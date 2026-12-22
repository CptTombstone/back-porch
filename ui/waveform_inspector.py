from __future__ import annotations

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


def render_waveform_flag_pills(flags: list[str] | tuple[str, ...] | str | None, *, compact: bool = False) -> None:
    """Render concise diagnostic flag pills for a single OSLTT waveform shot."""
    if isinstance(flags, str):
        parsed = [tok.strip() for tok in flags.split(",") if tok.strip()]
    else:
        parsed = [str(tok).strip() for tok in (flags or ()) if str(tok).strip()]
    if not parsed:
        if not compact:
            ui.label("—").classes("ll-text-subtle text-[0.6875rem]")
        return
    with ui.row().classes("items-center gap-1 flex-wrap"):
        for f in parsed:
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


def _render_summary_badges(
    sm: dict[str, Any],
    *,
    flagged_count: int | None = None,
    meta_label: str = "",
) -> None:
    m_stock = sm.get("mean_stock_ms")
    m_t50 = sm.get("mean_t50_ms")
    m_rise = sm.get("mean_rise_ms")
    delta = (float(m_t50) - float(m_stock)) if (m_t50 is not None and m_stock is not None) else None
    delta_cls = "ll-badge-warn" if (delta is not None and abs(delta) >= 1.5) else "ll-badge-neutral"

    with ui.row().classes("items-center gap-1.5 flex-wrap ll-num text-[0.72rem]"):
        ui.label(f"Stock: {fmt(m_stock)} ms").classes("ll-badge ll-badge-neutral")
        ui.label(f"t50: {fmt(m_t50)} ms").classes("ll-badge ll-badge-ok")
        if delta is not None:
            ui.label(f"Δ {delta:+.2f} ms").classes(f"ll-badge {delta_cls}").tooltip(
                "Mean t50 minus Mean Stock (positive = stock triggered early on partial rise / shelf)"
            )
        ui.label(f"Rise: {fmt(m_rise)} ms").classes("ll-badge ll-badge-info").tooltip(
            "Mean 10%→90% optical rise time"
        )
        if flagged_count is not None:
            ui.label(f"Flagged: {flagged_count}").classes(
                "ll-badge ll-badge-warn" if flagged_count > 0 else "ll-badge ll-badge-ok"
            )
        if meta_label:
            ui.label(meta_label).classes("text-[0.6875rem] ll-text-subtle")


def render_case_waveform_pane(
    case_id: int,
    *,
    dark_mode: bool = True,
    ui_density: str = "comfortable",
) -> dict[str, Any]:
    """Render the full-width inline Case Waveform Inspector inside Workbench Level 2's upper chart pane.

    Loads raw compressed blobs lazily via `run.io_bound(services.get_case_waveforms, case_id)`.
    Returns a lightweight handle with `reload()` for scoped in-place updates.
    """
    pal = echart_palette(dark_mode, density=ui_density)
    state: dict[str, Any] = {
        "loading": True,
        "error": None,
        "bundle": None,
        "y_mode": "normalized",
        "zoom_mode": "transition",
        "flagged_only": False,
        "hidden_runs": set(),
        "load_seq": 0,
    }
    chart_holder: dict[str, Any] = {"chart": None}
    root_el = ui.element("div").classes("w-full h-full flex flex-col overflow-hidden")

    def _is_alive() -> bool:
        return not getattr(root_el, "is_deleted", False)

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
            show_excluded=False,
            flagged_only=state["flagged_only"],
        )

    def _update_chart_in_place() -> None:
        ch = chart_holder.get("chart")
        if ch is None or state["bundle"] is None or not _is_alive():
            return
        opt = _chart_option()
        ch.options.clear()
        ch.options.update(opt)
        ch.update()

    with root_el:
        @ui.refreshable
        def summary_and_runs_bar() -> None:
            b = state["bundle"]
            if not b or not b.get("has_waveforms"):
                return
            shots = _visible_shots()
            sm = _compute_live_summary(shots) if shots else b["summary"]
            vis_flagged = sum(1 for s in shots if not s.get("is_excluded") and bool(s.get("flags")))
            with ui.row().classes("items-center gap-1.5 flex-wrap min-w-0"):
                _render_summary_badges(
                    sm,
                    flagged_count=vis_flagged,
                    meta_label=f"{len(shots)}/{b['waveform_count']} traces",
                )
                wf_runs = [rb for rb in b["runs"] if rb.get("has_waveforms")]
                if len(wf_runs) >= 2:
                    ui.element("div").classes("ll-status-sep mx-0.5")
                    for rb in wf_runs:
                        rid = int(rb["run_id"])
                        is_on = rid not in state["hidden_runs"]

                        def _toggle_run(xrid: int = rid) -> None:
                            if xrid in state["hidden_runs"]:
                                state["hidden_runs"].discard(xrid)
                            else:
                                state["hidden_runs"].add(xrid)
                            summary_and_runs_bar.refresh()
                            _update_chart_in_place()

                        r_sm = rb["summary"]
                        tip = (
                            f"Run {rb['run_index']} ({rb['title']}): "
                            f"Stock {fmt(r_sm.get('mean_stock_ms'), 1)} ms · "
                            f"t50 {fmt(r_sm.get('mean_t50_ms'), 1)} ms · "
                            f"{rb['flagged_count']} flagged"
                        )
                        ui.button(
                            f"Run {rb['run_index']}",
                            color=None,
                            on_click=_toggle_run,
                        ).props("flat dense no-caps").classes(
                            "ll-chip-on ll-num" if is_on else "ll-chip-off ll-num"
                        ).tooltip(tip)

        @ui.refreshable
        def body() -> None:
            chart_holder["chart"] = None
            if state["loading"]:
                with ui.column().classes("w-full h-full items-center justify-center gap-2"):
                    ui.spinner("dots", size="28px").classes("ll-text-accent")
                    ui.label("Decompressing case photodiode waveforms…").classes("text-xs ll-text-muted")
                return
            if state["error"]:
                with ui.column().classes("w-full h-full items-center justify-center gap-1.5 p-4"):
                    ui.icon("error_outline", size="28px").classes("ll-text-danger")
                    ui.label(f"Failed to load waveforms: {state['error']}").classes("text-xs ll-text-danger")
                return
            b = state["bundle"]
            if not b or not b.get("has_waveforms"):
                with ui.column().classes("w-full h-full items-center justify-center gap-1.5 p-6 text-center"):
                    ui.icon("waves", size="34px").classes("ll-text-subtle opacity-60")
                    ui.label("No Raw Photodiode Waveforms Stored for This Case").classes(
                        "text-xs font-semibold ll-text"
                    )
                    ui.label(
                        "Historical runs imported from processed-only OSLTT CSVs have no raw ADC traces. "
                        "Open any individual run to attach a matching *-RAW-OSLTT.csv, or record a new Direct Serial run."
                    ).classes("text-[0.72rem] ll-text-muted max-w-lg")
                return

            with ui.row().classes(
                "w-full items-center justify-between px-3 py-1 ll-surface-alt ll-divider-b gap-2 flex-wrap shrink-0"
            ):
                summary_and_runs_bar()

                with ui.row().classes("items-center gap-1.5 flex-wrap shrink-0"):
                    segmented_toggle(
                        [("normalized", "Normalized (0–100%)", "percent"), ("raw", "Raw ADC", "memory")],
                        state["y_mode"],
                        lambda m: (state.__setitem__("y_mode", m), _update_chart_in_place()),
                    )
                    segmented_toggle(
                        [("transition", "Transition Zoom", "zoom_in"), ("full", "Full Window", "fit_screen")],
                        state["zoom_mode"],
                        lambda m: (state.__setitem__("zoom_mode", m), _update_chart_in_place()),
                    )
                    ui.checkbox(
                        "Flagged Only",
                        value=state["flagged_only"],
                        on_change=lambda e: (state.__setitem__("flagged_only", bool(e.value)), _update_chart_in_place()),
                    ).props("dense").classes("text-xs ll-text-muted")

            with ui.element("div").classes("w-full flex-1 min-h-0 relative"):
                chart_holder["chart"] = ui.echart(_chart_option(), renderer="canvas").classes("ll-echart-box")

        body()

    async def _load() -> None:
        state["load_seq"] += 1
        my_seq = state["load_seq"]
        state["loading"] = True
        state["error"] = None
        if _is_alive():
            body.refresh()
        try:
            bundle = await run.io_bound(services.get_case_waveforms, int(case_id))
        except Exception as exc:
            if my_seq != state["load_seq"] or not _is_alive():
                return
            state["error"] = str(exc)
            state["loading"] = False
            body.refresh()
            return
        if my_seq != state["load_seq"] or not _is_alive():
            return
        valid_rids = {int(rb["run_id"]) for rb in bundle["runs"]}
        state["hidden_runs"].intersection_update(valid_rids)
        state["bundle"] = bundle
        state["loading"] = False
        body.refresh()

    def _reload() -> None:
        if _is_alive():
            background_tasks.create(_load())

    background_tasks.create(_load())
    return {"reload": _reload}


def render_run_waveform_pane(
    run_id: int,
    case_id: int,
    *,
    dark_mode: bool = True,
    ui_density: str = "comfortable",
    on_mutated: Callable[[], None] | None = None,
    on_selection_changed: Callable[[int | None], None] | None = None,
) -> dict[str, Any]:
    """Render the full-width inline Run Waveform Inspector inside Workbench Level 3's upper chart pane.

    Syncs bidirectionally with the Level 3 Samples Table below via `select_shot(sample_row_id)`.
    All DB/blob decompression, recompute, and attach operations execute inside `run.io_bound`.
    """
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
        "load_seq": 0,
    }
    chart_holder: dict[str, Any] = {"chart": None}
    client = current_client()
    root_el = ui.element("div").classes("w-full h-full flex flex-col overflow-hidden")

    def _is_alive() -> bool:
        return not getattr(root_el, "is_deleted", False)

    def _chart_option() -> dict[str, Any]:
        b = state["bundle"]
        x_max = b.get("suggested_x_max_ms") if state["zoom_mode"] == "transition" else b.get("max_capture_ms")
        return build_waveform_overlay_option(
            b["shots"],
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
        if ch is None or state["bundle"] is None or not _is_alive():
            return
        opt = _chart_option()
        ch.options.clear()
        ch.options.update(opt)
        ch.update()

    async def _recompute_thresholds() -> None:
        if state["busy"]:
            return
        state["busy"] = True
        try:
            res = await run.io_bound(services.recompute_run_waveforms, int(run_id))
            bundle = await run.io_bound(services.get_run_waveforms, int(run_id))
            if _is_alive():
                state["bundle"] = bundle
                body.refresh()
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
            if _is_alive():
                state["bundle"] = bundle
                body.refresh()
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

    with root_el:
        pick_raw_csv = create_hidden_uploader(
            accept=".csv",
            on_bytes=lambda b, fn: background_tasks.create(_attach_raw_csv(b, fn)),
            error_prefix="Raw OSLTT upload failed",
        )

        @ui.refreshable
        def selected_strip() -> None:
            b = state["bundle"]
            sel_id = state["selected_shot_id"]
            if not b or not b.get("has_waveforms") or sel_id is None:
                return
            shot = next((s for s in b["shots"] if int(s["sample_row_id"]) == int(sel_id)), None)
            if shot is None:
                return
            d_shot = (
                (float(shot["t50_ms"]) - float(shot["stock_ms"]))
                if shot.get("t50_ms") is not None
                else None
            )
            with ui.row().classes(
                "w-full items-center justify-between px-3 py-1 ll-surface-alt ll-divider-t text-[0.72rem] ll-num gap-2 flex-wrap shrink-0"
            ):
                with ui.row().classes("items-center gap-2.5 flex-wrap"):
                    ui.label(f"Selected Shot #{shot['shot_number']}").classes("font-semibold ll-text")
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
                    render_waveform_flag_pills(shot.get("flags") or [], compact=True)
                ui.button(
                    "Clear",
                    color=None,
                    on_click=lambda: _select_shot(None),
                ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.6875rem] px-1.5")

        @ui.refreshable
        def body() -> None:
            chart_holder["chart"] = None
            if state["loading"]:
                with ui.column().classes("w-full h-full items-center justify-center gap-2"):
                    ui.spinner("dots", size="28px").classes("ll-text-accent")
                    ui.label("Decompressing raw photodiode traces…").classes("text-xs ll-text-muted")
                return
            if state["error"]:
                with ui.column().classes("w-full h-full items-center justify-center gap-1.5 p-4"):
                    ui.icon("error_outline", size="28px").classes("ll-text-danger")
                    ui.label(f"Failed to load waveforms: {state['error']}").classes("text-xs ll-text-danger")
                return
            b = state["bundle"]
            if not b or not b.get("has_waveforms"):
                sm = (b or {}).get("summary") or {}
                with ui.column().classes("w-full h-full items-center justify-center gap-2 p-6 text-center"):
                    ui.icon("waves", size="34px").classes("ll-text-subtle opacity-60")
                    ui.label("No Raw Photodiode Waveforms Stored for This Run").classes(
                        "text-xs font-semibold ll-text"
                    )
                    ui.label(
                        "This historical run was recorded before raw ADC waveform capture or imported from a processed-only OSLTT CSV."
                    ).classes("text-[0.72rem] ll-text-muted max-w-lg")
                    with ui.row().classes("items-center gap-2 flex-wrap justify-center"):
                        if sm.get("mean_stock_ms") is not None:
                            ui.label(
                                f"Stock Mean {fmt(sm['mean_stock_ms'])} ms · {b['valid_count']}/{b['shot_count']} valid"
                            ).classes("ll-badge ll-badge-neutral ll-num")
                        if b and b.get("shot_count", 0) > 0:
                            ui.button(
                                "Attach Matching *-RAW-OSLTT.csv…",
                                icon="upload_file",
                                color=None,
                                on_click=pick_raw_csv,
                            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")
                return

            with ui.row().classes(
                "w-full items-center justify-between px-3 py-1 ll-surface-alt ll-divider-b gap-2 flex-wrap shrink-0"
            ):
                _render_summary_badges(
                    b["summary"],
                    flagged_count=int(b["flagged_count"]),
                    meta_label=f"{b['waveform_count']} traces · {_format_bytes(int(b['total_blob_bytes']))}",
                )

                with ui.row().classes("items-center gap-1.5 flex-wrap shrink-0"):
                    segmented_toggle(
                        [("normalized", "Normalized (0–100%)", "percent"), ("raw", "Raw ADC", "memory")],
                        state["y_mode"],
                        lambda m: (state.__setitem__("y_mode", m), _update_chart_in_place()),
                    )
                    segmented_toggle(
                        [("transition", "Transition Zoom", "zoom_in"), ("full", "Full Window", "fit_screen")],
                        state["zoom_mode"],
                        lambda m: (state.__setitem__("zoom_mode", m), _update_chart_in_place()),
                    )
                    ui.checkbox(
                        "Excluded",
                        value=state["show_excluded"],
                        on_change=lambda e: (state.__setitem__("show_excluded", bool(e.value)), _update_chart_in_place()),
                    ).props("dense").classes("text-xs ll-text-muted")
                    ui.checkbox(
                        "Flagged Only",
                        value=state["flagged_only"],
                        on_change=lambda e: (state.__setitem__("flagged_only", bool(e.value)), _update_chart_in_place()),
                    ).props("dense").classes("text-xs ll-text-muted")
                    ui.button(
                        "Recompute",
                        icon="refresh",
                        color=None,
                        on_click=lambda: background_tasks.create(_recompute_thresholds()),
                    ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2").tooltip(
                        "Re-analyze stored ADC blobs and update t10/t50/t90 & flags without altering stock latency"
                    )

            with ui.element("div").classes("w-full flex-1 min-h-0 relative"):
                chart_holder["chart"] = ui.echart(_chart_option(), renderer="canvas").classes("ll-echart-box")
            selected_strip()

        body()

    def _select_shot(sample_row_id: int | None) -> None:
        if sample_row_id is not None and state["selected_shot_id"] == int(sample_row_id):
            state["selected_shot_id"] = None
        else:
            state["selected_shot_id"] = int(sample_row_id) if sample_row_id is not None else None
        _update_chart_in_place()
        if _is_alive():
            selected_strip.refresh()
        if on_selection_changed is not None:
            on_selection_changed(state["selected_shot_id"])

    async def _load() -> None:
        state["load_seq"] += 1
        my_seq = state["load_seq"]
        state["loading"] = True
        state["error"] = None
        if _is_alive():
            body.refresh()
        try:
            bundle = await run.io_bound(services.get_run_waveforms, int(run_id))
        except Exception as exc:
            if my_seq != state["load_seq"] or not _is_alive():
                return
            state["error"] = str(exc)
            state["loading"] = False
            body.refresh()
            return
        if my_seq != state["load_seq"] or not _is_alive():
            return
        state["bundle"] = bundle
        state["loading"] = False
        body.refresh()

    def _reload() -> None:
        if _is_alive():
            background_tasks.create(_load())

    background_tasks.create(_load())
    return {
        "select_shot": _select_shot,
        "get_selected_shot_id": lambda: state["selected_shot_id"],
        "reload": _reload,
    }
