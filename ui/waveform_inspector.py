from __future__ import annotations

import math
from typing import Any, Callable

from nicegui import background_tasks, run, ui

import services
from ui.echart_helpers import build_waveform_overlay_option, echart_palette
from ui.helpers import create_hidden_uploader, current_client, fmt, format_bytes, safe_notify, segmented_toggle
from ui.refresh_coalescer import guard_refreshable


_FLAG_META: dict[str, tuple[str, str, str]] = {
    "spike_rebound": (
        "SPIKE",
        "ll-badge-warn",
        "Non-monotonic transient spike crossed threshold and rebounded back toward baseline before the true transition",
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
    """Render concise fault flag pills for a single OSLTT waveform shot."""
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
    return format_bytes(n_bytes)


def _compute_live_summary(shots: list[dict[str, Any]]) -> dict[str, float | None]:
    """Recompute active (non-excluded) summary means/medians immediately after filtering or toggling."""
    stock_vals = [float(s["stock_ms"]) for s in shots if not s.get("is_excluded")]
    cent_vals = [
        float(s["t_centroid_ms"])
        for s in shots
        if not s.get("is_excluded") and s.get("t_centroid_ms") is not None
    ]
    t50_vals = [float(s["t50_ms"]) for s in shots if not s.get("is_excluded") and s.get("t50_ms") is not None]
    t10_vals = [float(s["t10_ms"]) for s in shots if not s.get("is_excluded") and s.get("t10_ms") is not None]
    t90_vals = [float(s["t90_ms"]) for s in shots if not s.get("is_excluded") and s.get("t90_ms") is not None]
    rise_vals = [
        float(s["rise_time_ms"]) for s in shots if not s.get("is_excluded") and s.get("rise_time_ms") is not None
    ]
    step_vals = [
        int(s["interp_step_count"])
        for s in shots
        if not s.get("is_excluded") and s.get("has_waveform") and s.get("interp_step_count") is not None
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
        "mean_centroid_ms": _mean(cent_vals),
        "median_centroid_ms": _med(cent_vals),
        "mean_t50_ms": _mean(t50_vals),
        "median_t50_ms": _med(t50_vals),
        "mean_t10_ms": _mean(t10_vals),
        "mean_t90_ms": _mean(t90_vals),
        "mean_rise_ms": _mean(rise_vals),
        "avg_interp_steps": round(sum(step_vals) / len(step_vals), 2) if step_vals else None,
    }


_OLED_DEDIP_TOOLTIP = (
    "Display-only 1.0 ms 1D morphological closing to remove OLED refresh dips. "
    "Stored ADC data and all latency metrics remain untouched."
)
_OLED_DEDIP_BADGE_TEXT = "Display filter: 1D Morph (1.0 ms) · Raw metrics"
_GEOMEAN_COMPOSITE_TOOLTIP = (
    "Display-only onset-aligned Geomean Composite trace (pointwise median of valid included shots "
    "anchored at the Geomean onset latency). Stored ADC data and all metrics remain untouched."
)


def _compute_geomean_composite_summary(shots: list[dict[str, Any]]) -> tuple[float, int] | None:
    """Return `(geomean_onset_ms, trace_count)` for valid, included, non-faulted waveform shots."""
    onsets: list[float] = []
    for sh in shots:
        if not sh.get("has_waveform") and not (sh.get("norm_points") or sh.get("raw_points")):
            continue
        if sh.get("is_excluded") or sh.get("flags"):
            continue
        raw_v = sh.get("stock_ms")
        try:
            v = float(raw_v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and v > 0.0:
            onsets.append(v)
    if not onsets:
        return None
    gm = math.exp(sum(math.log(x) for x in onsets) / float(len(onsets)))
    return gm, len(onsets)


def _render_summary_badges(
    sm: dict[str, Any],
    *,
    fault_count: int | None = None,
    meta_label: str = "",
    oled_dedip: bool = True,
    geomean_info: tuple[float, int] | None = None,
    show_geomean: bool = True,
) -> dict[str, Any]:
    m_stock = sm.get("mean_stock_ms")
    m_cent = sm.get("mean_centroid_ms")
    m_t50 = sm.get("mean_t50_ms")
    m_t90 = sm.get("mean_t90_ms")
    avg_steps = sm.get("avg_interp_steps")
    delta = (float(m_cent) - float(m_stock)) if (m_cent is not None and m_stock is not None) else None

    badges: dict[str, Any] = {"dedip": None, "geomean": None}
    with ui.row().classes("items-center gap-1.5 flex-wrap ll-num text-[0.72rem]"):
        ui.label(f"Stock (Onset): {fmt(m_stock)} ms").classes("ll-badge ll-badge-neutral").tooltip(
            "OSLTT native first-change latency"
        )
        if m_cent is not None:
            cent_txt = f"Centroid: {fmt(m_cent)} ms"
            if delta is not None:
                cent_txt += f" ({delta:+.2f})"
            ui.label(cent_txt).classes("ll-badge ll-badge-ok").tooltip(
                "Integrated effective response time ∫(1 − y_norm) dt up to steady plateau (cliff-free across Frame Gen staircases)"
            )
        if m_t50 is not None:
            ui.label(f"t50: {fmt(m_t50)} ms").classes("ll-badge ll-badge-neutral").tooltip(
                "50% normalized optical rise crossing"
            )
        if m_t90 is not None:
            ui.label(f"t90: {fmt(m_t90)} ms").classes("ll-badge ll-badge-neutral").tooltip(
                "90% optical completion crossing"
            )
        if avg_steps is not None and float(avg_steps) > 0.05:
            ui.label(f"Steps: ~{float(avg_steps):.1f}").classes("ll-badge ll-badge-info").tooltip(
                "Average monotonic intermediate Frame Gen shelves detected per shot (informational, not a fault)"
            )
        if fault_count is not None:
            ui.label(f"Faults: {fault_count}").classes(
                "ll-badge ll-badge-warn" if fault_count > 0 else "ll-badge ll-badge-ok"
            ).tooltip(
                "Genuine measurement faults only (low_contrast, no_transition, spike_rebound)"
            )
        if geomean_info is not None:
            gm_ms, gm_cnt = geomean_info
            gm_badge = ui.label(
                f"Geomean Composite: {gm_ms:.2f} ms ({gm_cnt} trace{'s' if gm_cnt != 1 else ''})"
            ).classes("ll-badge ll-badge-neutral text-[0.6875rem]").tooltip(_GEOMEAN_COMPOSITE_TOOLTIP)
            gm_badge.set_visibility(bool(show_geomean))
            badges["geomean"] = gm_badge
        dedip_badge = ui.label(_OLED_DEDIP_BADGE_TEXT).classes(
            "ll-badge ll-badge-info text-[0.6875rem]"
        ).tooltip(_OLED_DEDIP_TOOLTIP)
        dedip_badge.set_visibility(bool(oled_dedip))
        badges["dedip"] = dedip_badge
        if meta_label:
            ui.label(meta_label).classes("text-[0.6875rem] ll-text-subtle")
    return badges


def render_case_waveform_pane(
    case_id: int,
    *,
    dark_mode: bool = True,
    ui_density: str = "comfortable",
    on_mutated: Callable[[], None] | None = None,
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
        "faults_only": False,
        "show_t50_t90": False,
        "oled_dedip": True,
        "show_geomean": True,
        "hidden_runs": set(),
        "busy": False,
        "load_seq": 0,
    }
    chart_holder: dict[str, Any] = {"chart": None}
    safe_refs: dict[str, Callable[[], None]] = {}
    client = current_client()
    root_el = ui.element("div").classes("w-full h-full flex flex-col overflow-hidden")

    def _safe_body_refresh() -> None:
        fn = safe_refs.get("body")
        if fn is not None:
            fn()

    def _safe_summary_refresh() -> None:
        fn = safe_refs.get("summary")
        if fn is not None:
            fn()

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
            flagged_only=state["faults_only"],
            show_t50_t90=state["show_t50_t90"],
            oled_dedip=bool(state["oled_dedip"]),
            show_geomean_composite=bool(state["show_geomean"]),
        )

    def _update_chart_in_place() -> None:
        ch = chart_holder.get("chart")
        if ch is None or state["bundle"] is None or not _is_alive():
            return
        opt = _chart_option()
        ch.options.clear()
        ch.options.update(opt)
        ch.update()

    async def _recompute_case() -> None:
        if state["busy"]:
            return
        state["busy"] = True
        try:
            res = await run.io_bound(services.recompute_case_waveforms, int(case_id))
            bundle = await run.io_bound(services.get_case_waveforms, int(case_id))
            if _is_alive():
                state["bundle"] = bundle
                _safe_body_refresh()
            safe_notify(
                f"Recomputed {res['recomputed']} waveform(s) across {res['captures']} capture(s) ({res['faults']} fault(s))",
                client=client,
                type="positive",
            )
            if on_mutated is not None:
                on_mutated()
        except Exception as exc:
            safe_notify(f"Recompute failed: {exc}", client=client, type="negative")
        finally:
            state["busy"] = False

    with root_el:
        @ui.refreshable
        def summary_and_runs_bar() -> None:
            b = state["bundle"]
            if not b or not b.get("has_waveforms"):
                return
            shots = _visible_shots()
            sm = _compute_live_summary(shots) if shots else b["summary"]
            vis_faults = sum(1 for s in shots if not s.get("is_excluded") and bool(s.get("flags")))
            with ui.row().classes("items-center gap-1.5 flex-wrap min-w-0"):
                _render_summary_badges(
                    sm,
                    fault_count=vis_faults,
                    meta_label=f"{len(shots)}/{b['waveform_count']} traces",
                    oled_dedip=bool(state["oled_dedip"]),
                    geomean_info=_compute_geomean_composite_summary(shots),
                    show_geomean=bool(state["show_geomean"]) and not bool(state["faults_only"]),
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
                            _safe_summary_refresh()
                            _update_chart_in_place()

                        r_sm = rb["summary"]
                        tip = (
                            f"Run {rb['run_index']} ({rb['title']}): "
                            f"Stock {fmt(r_sm.get('mean_stock_ms'), 1)} ms · "
                            f"Centroid {fmt(r_sm.get('mean_centroid_ms'), 1)} ms · "
                            f"{rb['flagged_count']} fault(s)"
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
                safe_refs["summary"] = guard_refreshable(summary_and_runs_bar)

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
                        "t50/t90",
                        value=state["show_t50_t90"],
                        on_change=lambda e: (state.__setitem__("show_t50_t90", bool(e.value)), _update_chart_in_place()),
                    ).props("dense").classes("text-xs ll-text-muted").tooltip(
                        "Show Mean t50 & Mean t90 vertical guide lines"
                    )
                    ui.checkbox(
                        "Faults Only",
                        value=state["faults_only"],
                        on_change=lambda e: (
                            state.__setitem__("faults_only", bool(e.value)),
                            _safe_summary_refresh(),
                            _update_chart_in_place(),
                        ),
                    ).props("dense").classes("text-xs ll-text-muted")
                    ui.checkbox(
                        "1D Morph",
                        value=state["oled_dedip"],
                        on_change=lambda e: (
                            state.__setitem__("oled_dedip", bool(e.value)),
                            _safe_summary_refresh(),
                            _update_chart_in_place(),
                        ),
                    ).props("dense").classes("text-xs ll-text-muted").tooltip(_OLED_DEDIP_TOOLTIP)
                    ui.checkbox(
                        "Geomean",
                        value=state["show_geomean"],
                        on_change=lambda e: (
                            state.__setitem__("show_geomean", bool(e.value)),
                            _safe_summary_refresh(),
                            _update_chart_in_place(),
                        ),
                    ).props("dense").classes("text-xs ll-text-muted").tooltip(_GEOMEAN_COMPOSITE_TOOLTIP)
                    ui.button(
                        "Recompute Waveforms",
                        icon="refresh",
                        color=None,
                        on_click=lambda: background_tasks.create(_recompute_case()),
                    ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2").tooltip(
                        "Re-analyze stored ADC blobs for all runs in this case without altering stock latency"
                    )

            with ui.element("div").classes("w-full flex-1 min-h-0 relative"):
                chart_holder["chart"] = ui.echart(_chart_option(), renderer="canvas").classes("ll-echart-box")

        body()
        safe_refs["body"] = guard_refreshable(body)

    async def _load(*, initial: bool = False) -> None:
        state["load_seq"] += 1
        my_seq = state["load_seq"]
        state["loading"] = True
        state["error"] = None
        if not initial and _is_alive():
            _safe_body_refresh()
        try:
            bundle = await run.io_bound(services.get_case_waveforms, int(case_id))
        except Exception as exc:
            if my_seq != state["load_seq"] or not _is_alive():
                return
            state["error"] = str(exc)
            state["loading"] = False
            _safe_body_refresh()
            return
        if my_seq != state["load_seq"] or not _is_alive():
            return
        valid_rids = {int(rb["run_id"]) for rb in bundle["runs"]}
        state["hidden_runs"].intersection_update(valid_rids)
        state["bundle"] = bundle
        state["loading"] = False
        _safe_body_refresh()

    def _reload() -> None:
        if _is_alive():
            background_tasks.create(_load())

    background_tasks.create(_load(initial=True))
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
        "faults_only": False,
        "show_t50_t90": False,
        "oled_dedip": True,
        "show_geomean": True,
        "selected_shot_id": None,
        "busy": False,
        "load_seq": 0,
    }
    chart_holder: dict[str, Any] = {"chart": None}
    safe_refs: dict[str, Callable[[], None]] = {}
    client = current_client()
    root_el = ui.element("div").classes("w-full h-full flex flex-col overflow-hidden")

    def _safe_body_refresh() -> None:
        fn = safe_refs.get("body")
        if fn is not None:
            fn()

    def _safe_selected_refresh() -> None:
        fn = safe_refs.get("selected")
        if fn is not None:
            fn()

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
            flagged_only=state["faults_only"],
            show_t50_t90=state["show_t50_t90"],
            oled_dedip=bool(state["oled_dedip"]),
            show_geomean_composite=bool(state["show_geomean"]),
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
                _safe_body_refresh()
            safe_notify(
                f"Recomputed {res['recomputed']} waveform(s) ({res['faults']} fault(s))",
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
                _safe_body_refresh()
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
            cent_v = shot.get("t_centroid_ms")
            d_shot = (float(cent_v) - float(shot["stock_ms"])) if cent_v is not None else None
            steps_n = int(shot.get("interp_step_count") or 0)
            with ui.row().classes(
                "w-full items-center justify-between px-3 py-1 ll-surface-alt ll-divider-t text-[0.72rem] ll-num gap-2 flex-wrap shrink-0"
            ):
                with ui.row().classes("items-center gap-2.5 flex-wrap"):
                    ui.label(f"Selected Shot #{shot['shot_number']}").classes("font-semibold ll-text")
                    ui.label(f"Stock {fmt(shot['stock_ms'], 2)} ms").classes("ll-text-warning")
                    ui.label(f"Centroid {fmt(cent_v, 2)} ms").classes("ll-text-positive font-semibold")
                    if d_shot is not None:
                        ui.label(f"Δ {d_shot:+.2f} ms").classes("ll-text-muted")
                    ui.label(f"t10 {fmt(shot['t10_ms'], 2)}").classes("ll-text-info")
                    ui.label(f"t50 {fmt(shot['t50_ms'], 2)}").classes("ll-text-muted")
                    ui.label(f"t90 {fmt(shot['t90_ms'], 2)}").classes("ll-text-muted")
                    if steps_n > 0:
                        ui.label(f"{steps_n} step{'s' if steps_n != 1 else ''}").classes("ll-badge ll-badge-info")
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
                run_badges = _render_summary_badges(
                    b["summary"],
                    fault_count=int(b["flagged_count"]),
                    meta_label=f"{b['waveform_count']} traces · {_format_bytes(int(b['total_blob_bytes']))}",
                    oled_dedip=bool(state["oled_dedip"]),
                    geomean_info=_compute_geomean_composite_summary(b["shots"]),
                    show_geomean=bool(state["show_geomean"]) and not bool(state["faults_only"]),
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
                        "t50/t90",
                        value=state["show_t50_t90"],
                        on_change=lambda e: (state.__setitem__("show_t50_t90", bool(e.value)), _update_chart_in_place()),
                    ).props("dense").classes("text-xs ll-text-muted").tooltip(
                        "Show Mean t50 & Mean t90 vertical guide lines"
                    )
                    ui.checkbox(
                        "Excluded",
                        value=state["show_excluded"],
                        on_change=lambda e: (state.__setitem__("show_excluded", bool(e.value)), _update_chart_in_place()),
                    ).props("dense").classes("text-xs ll-text-muted")

                    def _sync_run_geomean_badge(bmap: dict[str, Any] = run_badges) -> None:
                        gm_el = bmap.get("geomean")
                        if gm_el is not None and not getattr(gm_el, "is_deleted", False):
                            gm_el.set_visibility(bool(state["show_geomean"]) and not bool(state["faults_only"]))

                    def _on_run_faults_only_change(e: Any) -> None:
                        state["faults_only"] = bool(e.value)
                        _sync_run_geomean_badge()
                        _update_chart_in_place()

                    ui.checkbox(
                        "Faults Only",
                        value=state["faults_only"],
                        on_change=_on_run_faults_only_change,
                    ).props("dense").classes("text-xs ll-text-muted")

                    def _on_run_dedip_change(e: Any, bmap: dict[str, Any] = run_badges) -> None:
                        val = bool(e.value)
                        state["oled_dedip"] = val
                        badge_el = bmap.get("dedip")
                        if badge_el is not None and not getattr(badge_el, "is_deleted", False):
                            badge_el.set_visibility(val)
                        _update_chart_in_place()

                    ui.checkbox(
                        "1D Morph",
                        value=state["oled_dedip"],
                        on_change=_on_run_dedip_change,
                    ).props("dense").classes("text-xs ll-text-muted").tooltip(_OLED_DEDIP_TOOLTIP)

                    def _on_run_geomean_change(e: Any) -> None:
                        state["show_geomean"] = bool(e.value)
                        _sync_run_geomean_badge()
                        _update_chart_in_place()

                    ui.checkbox(
                        "Geomean",
                        value=state["show_geomean"],
                        on_change=_on_run_geomean_change,
                    ).props("dense").classes("text-xs ll-text-muted").tooltip(_GEOMEAN_COMPOSITE_TOOLTIP)
                    ui.button(
                        "Recompute Waveforms",
                        icon="refresh",
                        color=None,
                        on_click=lambda: background_tasks.create(_recompute_thresholds()),
                    ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2").tooltip(
                        "Re-analyze stored ADC blobs and update centroid/thresholds without altering stock latency"
                    )

            with ui.element("div").classes("w-full flex-1 min-h-0 relative"):
                chart_holder["chart"] = ui.echart(_chart_option(), renderer="canvas").classes("ll-echart-box")
            selected_strip()
            safe_refs["selected"] = guard_refreshable(selected_strip)

        body()
        safe_refs["body"] = guard_refreshable(body)

    def _select_shot(sample_row_id: int | None) -> None:
        if sample_row_id is not None and state["selected_shot_id"] == int(sample_row_id):
            state["selected_shot_id"] = None
        else:
            state["selected_shot_id"] = int(sample_row_id) if sample_row_id is not None else None
        _update_chart_in_place()
        if _is_alive():
            _safe_selected_refresh()
        if on_selection_changed is not None:
            on_selection_changed(state["selected_shot_id"])

    async def _load(*, initial: bool = False) -> None:
        state["load_seq"] += 1
        my_seq = state["load_seq"]
        state["loading"] = True
        state["error"] = None
        if not initial and _is_alive():
            _safe_body_refresh()
        try:
            bundle = await run.io_bound(services.get_run_waveforms, int(run_id))
        except Exception as exc:
            if my_seq != state["load_seq"] or not _is_alive():
                return
            state["error"] = str(exc)
            state["loading"] = False
            _safe_body_refresh()
            return
        if my_seq != state["load_seq"] or not _is_alive():
            return
        state["bundle"] = bundle
        state["loading"] = False
        _safe_body_refresh()

    def _reload() -> None:
        if _is_alive():
            background_tasks.create(_load())

    background_tasks.create(_load(initial=True))
    return {
        "select_shot": _select_shot,
        "get_selected_shot_id": lambda: state["selected_shot_id"],
        "reload": _reload,
    }
