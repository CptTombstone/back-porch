from __future__ import annotations

import math
from typing import Any, Callable

from nicegui import ui

from capture.hotkey import parse_hotkey
from capture.watcher import (
    CaptureManager,
    CaptureSettings,
    HAS_WATCHDOG,
    HOTKEY_MODE_OPTIONS,
)
from drivers.osltt_serial import (
    HAS_PYSERIAL,
    INTERVAL_OPTIONS,
    MOUSE_ACTION_OPTIONS,
    OslttConfig,
    TRIGGER_OPTIONS,
    infer_mouse_action_from_case,
    list_serial_ports,
)
import services
from stats import compute_latency_stats
from ui.helpers import build_osltt_label, fg_title, fmt, stimulus_label


def _round_shots_10(n: int) -> int:
    return max(10, min(990, int(math.ceil(max(10, n) / 10.0) * 10)))


def open_watcher_settings_dialog(
    manager: CaptureManager,
    on_saved: Callable[[], None],
) -> None:
    """Modal to configure Tier 1 watch folders, pairing window, CSV backup, and Companion Capture Hotkey."""
    s = manager.settings
    with ui.dialog() as dlg, ui.card().classes(
        "bg-slate-900 border border-slate-700 p-5 gap-3"
    ).style("width: 700px; max-width: 94vw;"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Capture & Folder Watcher Settings").classes("text-lg font-bold text-slate-100")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense").classes("text-slate-400")

        backend_note = (
            "Backend: watchdog (instant OS filesystem events)"
            if HAS_WATCHDOG
            else "Backend: built-in 1.0s folder poller (optional: pip install watchdog for instant events)"
        )
        ui.label(backend_note).classes("text-xs text-slate-400")

        with ui.column().classes("w-full overflow-y-auto max-h-[72vh] pr-1 gap-3"):
            osltt_in = ui.input(
                "OSLTT Results Folder (watches *-PROCESSED-OSLTT.csv recursively)",
                value=s.osltt_dir,
                placeholder=r"e.g. C:\OSLTT\Results",
            ).props("dense outlined").classes("w-full font-mono")

            pm_in = ui.input(
                "PresentMon Captures Folder (watches pmcap-*.csv)",
                value=s.presentmon_dir,
                placeholder=r"e.g. D:\Documents\PresentMon\Captures",
            ).props("dense outlined").classes("w-full font-mono")

            cfx_in = ui.input(
                "CapFrameX Captures Folder (watches *.json)",
                value=s.capframex_dir,
                placeholder=r"e.g. D:\Documents\CapFrameX\Captures\LatencyLab",
            ).props("dense outlined").classes("w-full font-mono")

            backup_in = ui.input(
                "Tier 2 Direct OSLTT CSV Backup Folder (saved using Test Case label)",
                value=s.direct_csv_backup_dir,
                placeholder="Leave blank to store in SQLite only",
            ).props("dense outlined").classes("w-full font-mono")

            with ui.row().classes("w-full items-center gap-4 flex-wrap"):
                pair_in = ui.number(
                    "Auto-Pair Window (seconds)",
                    value=s.pair_window_s,
                    min=0,
                    max=600,
                    step=10,
                ).props("dense outlined").classes("w-48").tooltip(
                    "PresentMon / CapFrameX / OSLTT files arriving within this window attach to the same Test Run"
                )
                auto_chk = ui.checkbox(
                    "Auto-start Folder Watcher when arming a test case",
                    value=s.auto_watch_on_arm,
                ).props("dense").classes("text-xs text-slate-300")

            # Companion Capture Hotkey Section (PresentMon 2.6 / CapFrameX)
            with ui.card().classes("w-full bg-slate-950/70 border border-slate-800 p-3.5 gap-2.5"):
                ui.label("COMPANION CAPTURE HOTKEY (PRESENTMON 2.6 / CAPFRAMEX)").classes(
                    "text-[11px] font-semibold tracking-wider text-cyan-300"
                )
                hk_enabled_chk = ui.checkbox(
                    "Send global hotkey automatically when OSLTT burst starts (Shot #1)",
                    value=s.hotkey_enabled,
                ).props("dense").classes("text-xs text-slate-200")

                with ui.grid(columns=2).classes("w-full gap-2.5"):
                    hk_combo_in = ui.input(
                        "Hotkey Combination",
                        value=s.hotkey_combo or "Shift+PageDown",
                        placeholder="e.g. Shift+PageDown",
                    ).props("dense outlined").classes("font-mono")
                    hk_mode_sel = ui.select(
                        HOTKEY_MODE_OPTIONS,
                        value=s.hotkey_mode if s.hotkey_mode in HOTKEY_MODE_OPTIONS else "START_ONLY",
                        label="Trigger Mode",
                    ).props("dense outlined")

                def do_test_hotkey() -> None:
                    combo = (hk_combo_in.value or "").strip()
                    try:
                        parse_hotkey(combo)
                        manager.trigger_test_hotkey(combo, delay_s=2.0)
                        ui.notify(f"Sending '{combo}' in 2 seconds — watch PresentMon / CapFrameX!", type="info")
                    except Exception as exc:
                        ui.notify(str(exc), type="negative")

                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    ui.label(
                        "Uses Windows SendInput (with extended-key scan codes). "
                        "Use 'Start Only' when PM/CFX stops on its own timer; 'Toggle' sends it again on AUTO FINISHED."
                    ).classes("text-[11px] text-slate-500 flex-1")
                    ui.button("Test Hotkey (2s)", icon="keyboard", on_click=do_test_hotkey).props(
                        "dense outline no-caps"
                    ).classes("text-xs text-cyan-300 border-cyan-800 shrink-0")

        def save() -> None:
            combo = (hk_combo_in.value or "").strip() or "Shift+PageDown"
            if hk_enabled_chk.value:
                try:
                    parse_hotkey(combo)
                except ValueError as exc:
                    ui.notify(str(exc), type="warning")
                    return

            new_s = CaptureSettings(
                osltt_dir=(osltt_in.value or "").strip(),
                presentmon_dir=(pm_in.value or "").strip(),
                capframex_dir=(cfx_in.value or "").strip(),
                direct_csv_backup_dir=(backup_in.value or "").strip(),
                pair_window_s=max(0, int(pair_in.value or 0)),
                auto_watch_on_arm=bool(auto_chk.value),
                hotkey_enabled=bool(hk_enabled_chk.value),
                hotkey_combo=combo,
                hotkey_mode=str(hk_mode_sel.value or "START_ONLY"),
            )
            manager.update_settings(new_s)
            ui.notify("Capture & hotkey settings saved", type="positive")
            dlg.close()
            on_saved()

        with ui.row().classes("w-full justify-end gap-2 pt-2 border-t border-slate-800"):
            ui.button("Cancel", on_click=dlg.close).props("flat no-caps").classes("text-slate-400")
            ui.button("Save Settings", on_click=save).props("no-caps").classes("bg-emerald-600 text-white")

    dlg.open()


def build_capture_deck(
    manager: CaptureManager,
    ui_state: dict[str, Any],
    on_workspace_refresh: Callable[[], None],
) -> tuple[Callable[[], None], Callable[[], None]]:
    """
    Render the compact Live Capture Deck (Tier 1 Folder Watcher + Tier 2 OSLTT Serial Controller + Companion Hotkey).
    Returns (refresh_deck, refresh_live_status) callbacks so main.py can update without flickering.
    """
    deck_state: dict[str, Any] = ui_state.setdefault(
        "capture_deck",
        {
            "hw_open": False,
            "log_open": False,
            "selected_port": None,
            "trigger_mode": "BUTTON",
            "mouse_action": 3,
            "shot_count": 30,
            "time_between_s": 0.5,
            "auto_click": True,
            "run_title": "",
            "run_note": "",
            "last_synced_case_id": None,
        },
    )

    def _sync_defaults_from_armed_case() -> dict[str, Any] | None:
        cid = manager.armed_case_id
        if cid is None:
            return None
        tc = services.get_test_case_brief(cid)
        if not tc:
            manager.arm_case(None)
            return None
        if deck_state["last_synced_case_id"] != cid:
            deck_state["last_synced_case_id"] = cid
            deck_state["mouse_action"] = infer_mouse_action_from_case(tc)
            deck_state["shot_count"] = _round_shots_10(int(tc.get("min_valid_shots_per_run") or 30))
        return tc

    @ui.refreshable
    def live_progress_strip() -> None:
        snap = manager.osltt.snapshot()
        if not snap.connected and not snap.last_error:
            return

        if snap.state in ("ARMED", "RUNNING"):
            n_valid = len(snap.shots)
            frac = min(1.0, n_valid / max(1, snap.target_shots))
            vals = [s.total_system_input_lag_ms for s in snap.shots]
            st = compute_latency_stats(vals) if vals else None
            last_ms = vals[-1] if vals else None

            with ui.column().classes(
                "w-full bg-emerald-950/30 border border-emerald-700/60 rounded-lg px-3.5 py-2.5 gap-1.5"
            ):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 text-xs"):
                    hk_note = (
                        f" · auto-triggers {manager.settings.hotkey_combo}"
                        if manager.settings.hotkey_enabled and manager.settings.hotkey_combo
                        else ""
                    )
                    status_lbl = (
                        f"ARMED — Press the physical button on OSLTT to start{hk_note}"
                        if snap.state == "ARMED"
                        else f"CAPTURING — Shot {n_valid} / {snap.target_shots}"
                    )
                    ui.label(status_lbl).classes("font-semibold text-emerald-300")
                    if st and last_ms is not None:
                        ui.label(
                            f"Last: {fmt(last_ms)} ms · Med: {fmt(st['median'])} ms · "
                            f"Geomean: {fmt(st['geomean'])} ms · StdDev: ±{fmt(st['stddev'])} ms"
                            + (f" · {snap.failed_shots} missed" if snap.failed_shots else "")
                        ).classes("font-mono text-slate-200")
                ui.linear_progress(value=frac, show_value=False).props("color=emerald-4 track-color=slate-800").classes("w-full")
        elif snap.last_error:
            ui.label(f"OSLTT Error: {snap.last_error}").classes(
                "w-full text-xs text-rose-300 bg-rose-950/40 border border-rose-800/60 rounded px-3 py-1.5"
            )

    @ui.refreshable
    def deck_container() -> None:
        armed_tc = _sync_defaults_from_armed_case()
        snap = manager.osltt.snapshot()
        watching = manager.is_watching()
        s = manager.settings

        with ui.card().classes("w-full bg-slate-900/90 border border-slate-800 px-4 py-3 gap-3"):
            # Top Compact Bar (always visible)
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2.5"):
                with ui.row().classes("items-center gap-2 flex-wrap"):
                    ui.label("LIVE CAPTURE").classes(
                        "text-[11px] font-semibold tracking-wider text-slate-400"
                    )
                    if armed_tc:
                        stim_txt = stimulus_label(armed_tc.get("input_stimulus"), armed_tc.get("input_action"))
                        ui.label(
                            f"ARMED: #{armed_tc['id']} {armed_tc['tested_app']} · {fg_title(armed_tc)} · {stim_txt}"
                        ).classes(
                            "font-mono text-xs px-2.5 py-0.5 rounded border bg-emerald-950/80 text-emerald-300 border-emerald-600/70"
                        )

                        def disarm() -> None:
                            manager.arm_case(None)
                            deck_state["last_synced_case_id"] = None
                            on_workspace_refresh()

                        ui.button("Disarm", on_click=disarm).props("flat dense no-caps").classes(
                            "text-[11px] text-slate-400 hover:text-slate-200"
                        )
                    else:
                        ui.label("No test case armed — click 'Arm' on any test case row below").classes(
                            "text-xs text-slate-500 italic"
                        )

                with ui.row().classes("items-center gap-2 flex-wrap"):
                    # Companion Hotkey quick badge (opens settings on click)
                    hk_mode_short = "Toggle" if s.hotkey_mode == "TOGGLE" else "Timed"
                    hk_lbl = (
                        f"Hotkey: {s.hotkey_combo} ({hk_mode_short})"
                        if s.hotkey_enabled and s.hotkey_combo
                        else "Hotkey: OFF"
                    )
                    hk_cls = (
                        "text-xs bg-indigo-950/80 text-indigo-200 border-indigo-700"
                        if s.hotkey_enabled and s.hotkey_combo
                        else "text-xs text-slate-400 border-slate-700"
                    )
                    ui.button(
                        hk_lbl,
                        icon="keyboard",
                        on_click=lambda: open_watcher_settings_dialog(manager, deck_container.refresh),
                    ).props("dense outline no-caps").classes(hk_cls).tooltip(
                        "Companion PresentMon / CapFrameX hotkey triggered on OSLTT Shot #1"
                    )

                    def toggle_watcher() -> None:
                        if manager.is_watching():
                            manager.stop_watching()
                        else:
                            ok, msg = manager.start_watching()
                            if not ok:
                                ui.notify(msg, type="warning")
                                open_watcher_settings_dialog(manager, deck_container.refresh)
                                return
                        deck_container.refresh()

                    watch_cls = (
                        "text-xs bg-cyan-950/80 text-cyan-200 border-cyan-600"
                        if watching
                        else "text-xs text-slate-300 border-slate-700"
                    )
                    ui.button(
                        f"Watch Folders: ON ({manager.watcher_backend})" if watching else "Watch Folders: OFF",
                        icon="folder_open",
                        on_click=toggle_watcher,
                    ).props("dense outline no-caps").classes(watch_cls)

                    ui.button(
                        icon="settings",
                        on_click=lambda: open_watcher_settings_dialog(manager, deck_container.refresh),
                    ).props("flat round dense").classes("text-slate-400").tooltip("Configure Watch Folders, Hotkey & Pairing")

                    if snap.connected:
                        osltt_lbl = f"OSLTT: {snap.board_name or 'Connected'} FW {snap.firmware_version or '?'} ({snap.state})"
                        osltt_cls = (
                            "text-xs bg-amber-950/80 text-amber-200 border-amber-600"
                            if snap.state in ("ARMED", "RUNNING")
                            else "text-xs bg-emerald-950/80 text-emerald-200 border-emerald-600"
                        )
                    else:
                        osltt_lbl = "OSLTT Hardware"
                        osltt_cls = "text-xs text-slate-300 border-slate-700"

                    def toggle_hw_panel() -> None:
                        deck_state["hw_open"] = not deck_state["hw_open"]
                        deck_container.refresh()

                    ui.button(osltt_lbl, icon="usb", on_click=toggle_hw_panel).props(
                        "dense outline no-caps"
                    ).classes(osltt_cls)

                    log_entries = manager.activity_log()
                    if log_entries:
                        def toggle_log() -> None:
                            deck_state["log_open"] = not deck_state["log_open"]
                            deck_container.refresh()

                        ui.button(f"Log ({len(log_entries)})", on_click=toggle_log).props(
                            "flat dense no-caps"
                        ).classes("text-[11px] text-slate-400")

            live_progress_strip()

            # Expandable Tier 2 OSLTT Direct Serial Panel
            if deck_state["hw_open"]:
                with ui.column().classes("w-full bg-slate-950/70 border border-slate-800 rounded-lg p-3.5 gap-3"):
                    if not HAS_PYSERIAL:
                        ui.label(
                            "pyserial is not installed in this Python environment. "
                            "Run `pip install pyserial` and restart Latency Lab to connect directly to your OSLTT device."
                        ).classes("text-xs text-amber-300 bg-amber-950/40 border border-amber-800/60 rounded px-3 py-2")
                    else:
                        ports = list_serial_ports()
                        port_opts = {p["device"]: p["label"] for p in ports}
                        if deck_state["selected_port"] not in port_opts:
                            deck_state["selected_port"] = ports[0]["device"] if ports else None

                        # Row 1: Connection Controls
                        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                            port_sel = ui.select(
                                port_opts,
                                value=deck_state["selected_port"],
                                label="Serial COM Port",
                                on_change=lambda e: deck_state.__setitem__("selected_port", e.value),
                            ).props("dense outlined").classes("w-72 font-mono")
                            if snap.connected:
                                port_sel.disable()

                            ui.button(
                                icon="refresh",
                                on_click=deck_container.refresh,
                            ).props("flat round dense").classes("text-slate-400").tooltip("Rescan COM ports")

                            if not snap.connected:
                                def do_auto_connect() -> None:
                                    try:
                                        info = manager.osltt.auto_connect()
                                        deck_state["selected_port"] = info["port"]
                                        ui.notify(
                                            f"Connected to {info['board_name']} on {info['port']} (FW {info['firmware_version']})",
                                            type="positive",
                                        )
                                    except Exception as exc:
                                        ui.notify(str(exc), type="negative")
                                    deck_container.refresh()

                                def do_connect() -> None:
                                    if not deck_state["selected_port"]:
                                        ui.notify("Select a COM port first (or click Auto-Connect).", type="warning")
                                        return
                                    try:
                                        info = manager.osltt.connect(deck_state["selected_port"])
                                        ui.notify(
                                            f"Connected to {info['board_name']} on {info['port']} (FW {info['firmware_version']})",
                                            type="positive",
                                        )
                                    except Exception as exc:
                                        ui.notify(str(exc), type="negative")
                                    deck_container.refresh()

                                ui.button("Auto-Connect", icon="bolt", on_click=do_auto_connect).props("no-caps").classes(
                                    "bg-emerald-600 text-white text-xs"
                                )
                                ui.button("Connect", on_click=do_connect).props("outline no-caps").classes(
                                    "text-xs text-slate-200 border-slate-700"
                                )
                            else:
                                ui.label(
                                    f"{snap.port} · {snap.board_name or 'OSLTT'} · FW {snap.firmware_version or '?'}"
                                ).classes("font-mono text-xs text-emerald-300")

                                def do_disconnect() -> None:
                                    manager.osltt.disconnect()
                                    ui.notify("Disconnected OSLTT", type="info")
                                    deck_container.refresh()

                                ui.button("Disconnect", on_click=do_disconnect).props("outline no-caps").classes(
                                    "text-xs text-rose-300 border-rose-800"
                                )

                        # Row 2: Hardware Run Settings
                        is_busy = snap.state in ("ARMED", "RUNNING")
                        with ui.grid(columns=5).classes("w-full gap-2.5"):
                            trig_sel = ui.select(
                                TRIGGER_OPTIONS,
                                value=deck_state["trigger_mode"],
                                label="Trigger Type",
                                on_change=lambda e: deck_state.__setitem__("trigger_mode", e.value),
                            ).props("dense outlined")

                            action_sel = ui.select(
                                MOUSE_ACTION_OPTIONS,
                                value=deck_state["mouse_action"],
                                label="Mouse Action (Game)",
                                on_change=lambda e: deck_state.__setitem__("mouse_action", int(e.value)),
                            ).props("dense outlined")

                            shots_in = ui.number(
                                "Shots (×10)",
                                value=deck_state["shot_count"],
                                min=10,
                                max=300,
                                step=10,
                                on_change=lambda e: deck_state.__setitem__("shot_count", int(e.value or 30)),
                            ).props("dense outlined")

                            int_sel = ui.select(
                                INTERVAL_OPTIONS,
                                value=deck_state["time_between_s"],
                                label="Interval",
                                on_change=lambda e: deck_state.__setitem__("time_between_s", float(e.value)),
                            ).props("dense outlined")

                            auto_chk = ui.checkbox(
                                "Auto-Click Burst",
                                value=deck_state["auto_click"],
                                on_change=lambda e: deck_state.__setitem__("auto_click", bool(e.value)),
                            ).props("dense").classes("text-xs text-slate-300 self-center")

                            if is_busy:
                                for ctrl in (trig_sel, action_sel, shots_in, int_sel, auto_chk):
                                    ctrl.disable()

                        # Row 3: Optional Title/Note + Arm / Stop / Abort Actions
                        with ui.row().classes("w-full items-center gap-2.5 flex-wrap"):
                            title_in = ui.input(
                                "Run Title (optional)",
                                value=deck_state["run_title"],
                                placeholder="Defaults to OSLTT Direct HHMMSS",
                                on_change=lambda e: deck_state.__setitem__("run_title", e.value or ""),
                            ).props("dense outlined").classes("w-56")
                            note_in = ui.input(
                                "Note (optional)",
                                value=deck_state["run_note"],
                                placeholder="e.g. Run 1",
                                on_change=lambda e: deck_state.__setitem__("run_note", e.value or ""),
                            ).props("dense outlined").classes("w-56")
                            if is_busy:
                                title_in.disable()
                                note_in.disable()

                            if not is_busy:
                                def do_arm_osltt() -> None:
                                    if not snap.connected:
                                        ui.notify("Connect your OSLTT device first.", type="warning")
                                        return
                                    if manager.armed_case_id is None:
                                        ui.notify("Click 'Arm' on a test case row first.", type="warning")
                                        return
                                    cfg = OslttConfig(
                                        sensor_type=1,
                                        trigger_mode=deck_state["trigger_mode"],
                                        auto_click=bool(deck_state["auto_click"]),
                                        test_source=3,
                                        shot_count=_round_shots_10(int(deck_state["shot_count"] or 30)),
                                        time_between_s=float(deck_state["time_between_s"] or 0.5),
                                        mouse_action=int(deck_state["mouse_action"]),
                                    )
                                    label_prefix = build_osltt_label(armed_tc) if armed_tc else ""
                                    try:
                                        manager.osltt.arm_run(
                                            manager.armed_case_id,
                                            cfg,
                                            title=deck_state["run_title"],
                                            note=deck_state["run_note"],
                                            label_prefix=label_prefix,
                                            save_csv_dir=(manager.settings.direct_csv_backup_dir or "").strip() or None,
                                        )
                                        deck_state["run_title"] = ""
                                        deck_state["run_note"] = ""
                                        ui.notify(
                                            f"OSLTT armed ({MOUSE_ACTION_OPTIONS.get(cfg.mouse_action)}) — press OSLTT button in-game!",
                                            type="positive",
                                        )
                                    except Exception as exc:
                                        ui.notify(f"Failed to arm OSLTT: {exc}", type="negative")
                                    deck_container.refresh()

                                arm_btn = ui.button("Sync & Arm OSLTT", icon="play_arrow", on_click=do_arm_osltt).props(
                                    "no-caps"
                                ).classes("bg-emerald-600 text-white text-xs")
                                if not snap.connected or manager.armed_case_id is None:
                                    arm_btn.disable()
                            else:
                                def do_stop_save() -> None:
                                    manager.osltt.stop_run(save=True)
                                    deck_container.refresh()
                                    on_workspace_refresh()

                                def do_abort() -> None:
                                    manager.osltt.stop_run(save=False)
                                    ui.notify("OSLTT run aborted", type="info")
                                    deck_container.refresh()

                                ui.button("Stop & Save", icon="stop", on_click=do_stop_save).props("no-caps").classes(
                                    "bg-amber-600 text-white text-xs"
                                )
                                ui.button("Abort", icon="close", on_click=do_abort).props("flat no-caps").classes(
                                    "text-xs text-rose-400"
                                )

                        ui.label(
                            "Tip: Pressing the OSLTT button starts the burst and sends your companion hotkey on Shot #1. "
                            "PresentMon/CapFrameX captures landing within the pairing window attach automatically to the same run."
                        ).classes("text-[11px] text-slate-500")

            # Optional Recent Activity Log
            if deck_state["log_open"]:
                entries = manager.activity_log()
                with ui.column().classes(
                    "w-full bg-slate-950/70 border border-slate-800 rounded p-2.5 gap-1 max-h-36 overflow-y-auto font-mono text-[11px]"
                ):
                    for item in entries:
                        clr = {
                            "POSITIVE": "text-emerald-300",
                            "WARNING": "text-amber-300",
                            "NEGATIVE": "text-rose-300",
                        }.get(item["level"], "text-slate-400")
                        ui.label(f"[{item['ts']}] {item['message']}").classes(clr)

    deck_container()
    return deck_container.refresh, live_progress_strip.refresh
