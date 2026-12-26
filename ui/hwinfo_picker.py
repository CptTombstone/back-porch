"""Reusable HWiNFO64 REST API configuration controls and searchable Sensor Picker dialog.

Strictly read-only against HWiNFO64: only queries ``/api/ping``, ``/api/sensors/sdb``,
and ``/api/sensors/read`` (never mutates HWiNFO's Sensor Status window).
"""
from __future__ import annotations

from typing import Any, Callable

from nicegui import run, ui

from capture.watcher import CaptureManager
from hwinfo_client import (
    DEFAULT_HWINFO_BASE_URL,
    DEFAULT_HWINFO_POLL_MS,
    ReadSnapshot,
    SDBReading,
    normalize_base_url,
)
from hwinfo_watchlist import (
    POLL_INTERVAL_OPTIONS_MS,
    auto_select_recommended_sensors,
    group_sdb_readings_by_sensor,
)
from ui.helpers import current_client, safe_notify


def open_hwinfo_sensor_picker_dialog(
    manager: CaptureManager,
    *,
    base_url: str | None = None,
    verify_tls: bool | None = None,
    on_saved: Callable[[list[str]], None] | None = None,
) -> None:
    """Open a searchable HWiNFO64 Sensor Picker dialog grouped by HWiNFO sensor device."""
    s = manager.settings
    eff_url = (base_url if base_url is not None else s.hwinfo_base_url).strip() or DEFAULT_HWINFO_BASE_URL
    eff_tls = bool(s.hwinfo_verify_tls if verify_tls is None else verify_tls)

    state: dict[str, Any] = {
        "loading": True,
        "error": "",
        "sdb": [],
        "read_snap": None,
        "selected": set(s.hwinfo_selected_sensor_ids or ()),
        "query": "",
    }

    with ui.dialog() as dlg, ui.card().classes("ll-dialog w-[52rem] max-w-[96vw] max-h-[86vh] p-4 gap-3 flex-nowrap"):
        with ui.row().classes("w-full items-center justify-between gap-2 pb-2 ll-divider-b shrink-0"):
            with ui.column().classes("gap-0.5 min-w-0"):
                ui.label("HWiNFO64 Sensor Watchlist").classes("text-base font-semibold ll-text")
                ui.label(f"Endpoint: {eff_url} · Read-only client watchlist").classes(
                    "text-[0.6875rem] ll-num ll-text-subtle truncate"
                )
            ui.button(icon="close", on_click=dlg.close).props("flat round dense").classes("ll-btn-ghost")

        # Top toolbar: search + Auto-Select Recommended + Clear + selected count pill
        with ui.row().classes("w-full items-center gap-2 flex-wrap shrink-0"):
            ui.input(
                placeholder="Search sensors, devices, units (e.g. GPU Temp, Power, Clock, °C)...",
                on_change=lambda e: _on_search_change(str(e.value or "")),
            ).props("dense outlined clearable").classes("flex-1 min-w-[14rem] text-xs")

            count_pill = ui.label(f"{len(state['selected'])} selected").classes(
                "ll-badge ll-badge-info ll-num text-xs shrink-0"
            )

            def _update_count_pill() -> None:
                if not count_pill.is_deleted:
                    count_pill.set_text(f"{len(state['selected'])} selected")

            def _do_auto_select() -> None:
                sdb_list: list[SDBReading] = state["sdb"]
                if not sdb_list:
                    return
                rec = auto_select_recommended_sensors(sdb_list)
                state["selected"] = set(rec)
                _update_count_pill()
                sensor_list.refresh()
                ui.notify(
                    f"Auto-selected {len(rec)} recommended sensors (CPU/GPU/Memory + detected 12VHPWR & coolant)",
                    type="positive",
                )

            def _do_clear() -> None:
                state["selected"].clear()
                _update_count_pill()
                sensor_list.refresh()

            auto_btn = ui.button(
                "Auto-Select Recommended",
                icon="auto_awesome",
                color=None,
                on_click=_do_auto_select,
            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5 shrink-0")

            clear_btn = ui.button(
                "Clear",
                icon="clear_all",
                color=None,
                on_click=_do_clear,
            ).props("dense flat no-caps").classes("ll-btn-ghost text-xs px-2 shrink-0")

        def _on_search_change(val: str) -> None:
            state["query"] = val
            sensor_list.refresh()

        @ui.refreshable
        def sensor_list() -> None:
            if state["loading"]:
                with ui.column().classes("w-full items-center justify-center py-10 gap-2"):
                    ui.spinner(size="md")
                    ui.label("Loading active sensors from HWiNFO64 REST API...").classes("text-xs ll-text-muted")
                return

            if state["error"]:
                with ui.column().classes("w-full ll-callout ll-callout-warn p-3 gap-1.5"):
                    ui.label("Could not load HWiNFO64 Sensor Database").classes("text-xs font-semibold ll-text-warning")
                    ui.label(state["error"]).classes("text-xs ll-text-muted")
                    ui.label(
                        "Tip: Verify HWiNFO64 Sensor Status is open with its REST API enabled (default port 8085), "
                        "and note that HWiNFO's free-tier REST server stops automatically after 12 hours."
                    ).classes("text-[0.6875rem] ll-text-subtle")
                return

            sdb_list: list[SDBReading] = state["sdb"]
            read_snap: ReadSnapshot | None = state["read_snap"]
            query = str(state["query"] or "").strip()
            grouped = group_sdb_readings_by_sensor(sdb_list, active_only=True, query=query)

            if not grouped:
                with ui.column().classes("w-full items-center justify-center py-8 gap-1"):
                    ui.label("No active sensors match your search." if query else "No active sensors returned by HWiNFO64.").classes(
                        "text-xs ll-text-muted"
                    )
                return

            for sensor_name, items in grouped:
                sel_in_grp = sum(1 for r in items if r.reading_id in state["selected"])
                expand_default = bool(query) or sel_in_grp > 0
                hdr_title = f"{sensor_name}  ({sel_in_grp}/{len(items)})" if sel_in_grp > 0 else f"{sensor_name}  ({len(items)})"
                with ui.expansion(hdr_title, value=expand_default).props("dense header-class='text-xs font-semibold ll-text py-1'").classes(
                    "w-full ll-border rounded"
                ):
                    with ui.column().classes("w-full gap-0.5 px-2 pb-2"):
                        for rec in items:
                            rid = rec.reading_id
                            rv = read_snap.readings.get(rid) if read_snap is not None else None
                            live_txt = ""
                            if rv is not None and rv.raw_value:
                                live_txt = f"{rv.raw_value} {rec.unit}".strip() if rec.unit and rec.unit != "Yes/No" else rv.raw_value

                            def _on_chk(e: Any, target_id: str = rid) -> None:
                                if bool(e.value):
                                    state["selected"].add(target_id)
                                else:
                                    state["selected"].discard(target_id)
                                _update_count_pill()

                            row_el = ui.row().classes(
                                "w-full items-center justify-between gap-2 py-0.5 px-1 rounded ll-row-hover flex-nowrap"
                            )
                            if rec.tooltip:
                                row_el.tooltip(rec.tooltip)
                            with row_el:
                                with ui.row().classes("items-center gap-1.5 min-w-0 flex-1 flex-nowrap"):
                                    ui.checkbox(
                                        rec.reading_label,
                                        value=(rid in state["selected"]),
                                        on_change=_on_chk,
                                    ).props("dense").classes("text-xs ll-text")
                                    if rec.group_label:
                                        ui.label(rec.group_label).classes(
                                            "text-[0.65rem] ll-text-subtle truncate"
                                        )
                                with ui.row().classes("items-center gap-2 shrink-0 flex-nowrap ll-num"):
                                    if live_txt:
                                        ui.label(live_txt).classes("text-[0.6875rem] ll-text-muted")
                                    if rec.unit:
                                        ui.label(rec.unit).classes("ll-tag ll-tag-neutral text-[0.625rem]")

        with ui.element("div").classes("w-full flex-1 min-h-[16rem] max-h-[54vh] overflow-y-auto pr-1"):
            sensor_list()

        ui.label(
            "Showing active readings only (hide = 0, monitoring = 1). Hidden or unmonitored sensors in HWiNFO "
            "are omitted by the REST API. Back Porch keeps this watchlist client-side and never edits HWiNFO's Sensor Status window."
        ).classes("text-[0.65rem] ll-text-subtle leading-snug shrink-0")

        def _save_selection() -> None:
            sdb_order = {r.reading_id: i for i, r in enumerate(state["sdb"])}
            ordered = sorted(state["selected"], key=lambda x: sdb_order.get(x, 10**9))
            manager.patch_settings(hwinfo_selected_sensor_ids=ordered)
            ui.notify(f"Saved HWiNFO watchlist ({len(ordered)} sensor{'s' if len(ordered) != 1 else ''})", type="positive")
            dlg.close()
            if on_saved is not None:
                on_saved(ordered)

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t shrink-0"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button("Save Watchlist", icon="save", on_click=_save_selection).props("dense no-caps").classes(
                "ll-btn-primary px-3.5"
            )

    async def _load_sdb() -> None:
        auto_btn.disable()
        clear_btn.disable()
        try:
            sdb, rd = await run.io_bound(manager.fetch_hwinfo_sdb_and_read, eff_url, eff_tls, 1.5)
            state["sdb"] = sdb
            state["read_snap"] = rd
            state["error"] = ""
        except Exception as exc:
            state["error"] = str(exc)
        finally:
            state["loading"] = False
            if not dlg.is_deleted:
                if not state["error"]:
                    auto_btn.enable()
                    clear_btn.enable()
                sensor_list.refresh()

    dlg.open()
    ui.timer(0.05, _load_sdb, once=True)


def render_hwinfo_config_section(
    manager: CaptureManager,
    *,
    on_changed: Callable[[], None] | None = None,
    inline_persist: bool = True,
    compact: bool = False,
) -> dict[str, Any]:
    """Render a compact, reusable HWiNFO64 REST API configuration block.

    When ``inline_persist=True``, control changes immediately persist via ``manager.patch_settings``.
    Returns a dict of UI input handles so outer Save dialogs can also read values directly.
    """
    s = manager.settings
    sel_cnt = len(s.hwinfo_selected_sensor_ids or ())

    with ui.column().classes("w-full gap-2"):
        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
            ui.label("HWiNFO64 REST API Telemetry (Read-Only)").classes("ll-section-label")
            ui.label("Port 8085 default · Client watchlist").classes("text-[0.65rem] ll-text-subtle ll-num")

        def _persist_if_inline(**kwargs: Any) -> None:
            if inline_persist:
                manager.patch_settings(**kwargs)
                if on_changed is not None:
                    on_changed()

        def _on_en_change(e: Any) -> None:
            _persist_if_inline(hwinfo_enabled=bool(e.value))

        def _on_url_blur(_e: Any = None) -> None:
            raw = (url_in.value or "").strip() or DEFAULT_HWINFO_BASE_URL
            try:
                norm = normalize_base_url(raw)
            except ValueError as exc:
                ui.notify(str(exc), type="warning")
                return
            url_in.value = norm
            _persist_if_inline(hwinfo_base_url=norm)

        def _on_poll_change(e: Any) -> None:
            val = int(e.value if e.value is not None else DEFAULT_HWINFO_POLL_MS)
            _persist_if_inline(hwinfo_poll_interval_ms=val)

        def _on_tls_change(e: Any) -> None:
            _persist_if_inline(hwinfo_verify_tls=bool(e.value))

        with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
            en_chk = ui.checkbox(
                "Enable HWiNFO64 Hardware Telemetry",
                value=bool(s.hwinfo_enabled),
                on_change=_on_en_change,
            ).props("dense").classes("text-xs ll-text")
            tls_chk = ui.checkbox(
                "Verify TLS cert (HTTPS)",
                value=bool(s.hwinfo_verify_tls),
                on_change=_on_tls_change,
            ).props("dense").classes("text-xs ll-text-muted").tooltip(
                "Keep OFF for HWiNFO's self-signed HTTPS certificate; ignored for http://"
            )

        grid_cols = 1 if compact else 2
        with ui.grid(columns=grid_cols).classes("w-full gap-2"):
            url_in = ui.input(
                "Base URL",
                value=str(s.hwinfo_base_url or DEFAULT_HWINFO_BASE_URL),
                placeholder=DEFAULT_HWINFO_BASE_URL,
            ).props("dense outlined").classes("ll-num text-xs")
            url_in.on("blur", _on_url_blur)

            poll_opts = {ms: f"{ms} ms" for ms in POLL_INTERVAL_OPTIONS_MS}
            cur_poll = int(s.hwinfo_poll_interval_ms or DEFAULT_HWINFO_POLL_MS)
            if cur_poll not in poll_opts:
                poll_opts[cur_poll] = f"{cur_poll} ms"
            poll_sel = ui.select(
                poll_opts,
                value=cur_poll,
                label="Poll Interval",
                on_change=_on_poll_change,
            ).props("dense outlined options-dense").classes("ll-num text-xs")

        prev_health = manager.hwinfo.last_health()
        hw_reg = manager.source_health("hwinfo")
        if s.hwinfo_enabled:
            if hw_reg.state == "recording":
                init_pill_txt = "Polling HWiNFO64 sensors..."
                init_pill_cls = "ll-badge ll-badge-ok ll-num text-[0.6875rem] self-start"
            elif hw_reg.state == "checking":
                init_pill_txt = "Checking HWiNFO64 REST API..."
                init_pill_cls = "ll-badge ll-badge-warn text-[0.6875rem] self-start"
            elif hw_reg.state in ("offline", "error"):
                detail_txt = hw_reg.detail or (prev_health.message if prev_health and not prev_health.connected else "")
                init_pill_txt = (
                    f"HWiNFO64 Offline ({detail_txt})" if detail_txt else "HWiNFO64 REST API unreachable"
                )
                init_pill_cls = "ll-badge ll-badge-danger text-[0.6875rem] self-start"
            elif hw_reg.state == "ready":
                init_pill_txt = (
                    prev_health.message
                    if (prev_health is not None and prev_health.connected and prev_health.base_url == s.hwinfo_base_url)
                    else "Connected · HWiNFO64 REST API ready"
                )
                init_pill_cls = "ll-badge ll-badge-ok ll-num text-[0.6875rem] self-start"
            else:
                init_pill_txt = "HWiNFO64 REST API unreachable"
                init_pill_cls = "ll-badge ll-badge-danger text-[0.6875rem] self-start"
        elif prev_health is not None and prev_health.connected:
            init_pill_txt = prev_health.message
            init_pill_cls = "ll-badge ll-badge-ok ll-num text-[0.6875rem] self-start"
        elif prev_health is not None:
            init_pill_txt = prev_health.message or "HWiNFO64 REST API unreachable"
            init_pill_cls = "ll-badge ll-badge-danger text-[0.6875rem] self-start"
        else:
            init_pill_txt = "Records silently during Live Capture · Workbench overlays default OFF."
            init_pill_cls = "text-[0.6875rem] ll-text-subtle"

        status_pill = ui.label(init_pill_txt).classes(init_pill_cls)

        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
            test_btn = ui.button(
                "Test Connection",
                icon="wifi_tethering",
                color=None,
            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")

            cfg_btn = ui.button(
                f"Configure Sensors ({sel_cnt} selected)",
                icon="tune",
                color=None,
            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")

        async def _do_test() -> None:
            client = current_client()
            raw_url = (url_in.value or "").strip() or DEFAULT_HWINFO_BASE_URL
            try:
                norm_url = normalize_base_url(raw_url)
            except ValueError as exc:
                safe_notify(str(exc), client=client, type="warning")
                return
            vtls = bool(tls_chk.value)
            test_btn.props("loading")
            test_btn.disable()
            try:
                st = await run.io_bound(manager.test_hwinfo_connection, norm_url, vtls, 1.0)
            except Exception as exc:
                err_txt = f"Connection test failed: {exc}"
                if not status_pill.is_deleted:
                    status_pill.set_text(err_txt)
                    status_pill.classes(replace="ll-badge ll-badge-danger text-[0.6875rem] self-start")
                safe_notify(err_txt, client=client, type="negative")
                return
            finally:
                if not test_btn.is_deleted:
                    test_btn.props(remove="loading")
                    test_btn.enable()
            if not status_pill.is_deleted:
                if st.connected:
                    status_pill.set_text(st.message)
                    status_pill.classes(replace="ll-badge ll-badge-ok ll-num text-[0.6875rem] self-start")
                else:
                    status_pill.set_text(st.message or "HWiNFO64 REST API unreachable")
                    status_pill.classes(replace="ll-badge ll-badge-danger text-[0.6875rem] self-start")
            safe_notify(
                f"HWiNFO64: {st.message}" if st.connected else (st.message or "HWiNFO64 REST API unreachable"),
                client=client,
                type="positive" if st.connected else "negative",
            )
            if on_changed is not None:
                on_changed()

        def _open_picker() -> None:
            raw_url = (url_in.value or "").strip() or DEFAULT_HWINFO_BASE_URL
            vtls = bool(tls_chk.value)

            def _after_saved(ordered: list[str]) -> None:
                if not cfg_btn.is_deleted:
                    cfg_btn.set_text(f"Configure Sensors ({len(ordered)} selected)")
                if on_changed is not None:
                    on_changed()

            open_hwinfo_sensor_picker_dialog(
                manager,
                base_url=raw_url,
                verify_tls=vtls,
                on_saved=_after_saved,
            )

        test_btn.on_click(_do_test)
        cfg_btn.on_click(_open_picker)

    return {
        "enabled_chk": en_chk,
        "url_in": url_in,
        "poll_sel": poll_sel,
        "tls_chk": tls_chk,
        "status_pill": status_pill,
        "cfg_btn": cfg_btn,
    }
