from __future__ import annotations

from dataclasses import dataclass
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
    LiveSessionSnapshot,
    MOUSE_ACTION_OPTIONS,
    OslttConfig,
    TRIGGER_OPTIONS,
    infer_mouse_action_from_case,
    list_serial_ports,
)
import services
from stats import compute_latency_stats
from ui.colors import HEADER_STATUS_DOT_COLORS
from ui.helpers import build_osltt_label, fg_title, fmt, stimulus_label


def _round_shots_10(n: int) -> int:
    return max(10, min(990, int(math.ceil(max(10, n) / 10.0) * 10)))


def resolve_capture_header_status(
    snap: Any,
    *,
    armed_tc: Any = None,
    watching: bool = False,
) -> tuple[str, str]:
    """Resolve (dot_color, label_text) for the global Live Capture header button."""
    fallback = HEADER_STATUS_DOT_COLORS.get("idle", "rgba(255,255,255,0.45)")
    state = getattr(snap, "state", None)
    if state == "RUNNING":
        shots = getattr(snap, "shots", ()) or ()
        target = getattr(snap, "target_shots", 0)
        return HEADER_STATUS_DOT_COLORS.get("ok", fallback), f"Capturing {len(shots)}/{target}"
    if getattr(snap, "last_error", None):
        return HEADER_STATUS_DOT_COLORS.get("error", fallback), "Capture Error"
    if state == "ARMED":
        return HEADER_STATUS_DOT_COLORS.get("armed", fallback), "Live Capture"
    if getattr(snap, "connected", False) or armed_tc or watching:
        return HEADER_STATUS_DOT_COLORS.get("ok", fallback), "Live Capture"
    return fallback, "Live Capture"


@dataclass
class CaptureDrawerHandles:
    render_header_button: Callable[[], None]
    render_drawer_body: Callable[[], None]
    refresh_deck: Callable[[], None]
    refresh_live_progress: Callable[[], None]
    smart_arm_case: Callable[[int | None], None]


def open_watcher_settings_dialog(
    manager: CaptureManager,
    on_saved: Callable[[], None],
) -> None:
    """Modal to configure Tier 1 watch folders, pairing window, CSV backup, and Companion Capture Hotkey."""
    s = manager.settings
    with ui.dialog() as dlg, ui.card().classes(
        "ll-dialog p-5 gap-3"
    ).style("width: 700px; max-width: 94vw;"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label("Capture & Folder Watcher Settings").classes("text-base font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        backend_note = (
            "Backend: watchdog (instant OS filesystem events)"
            if HAS_WATCHDOG
            else "Backend: built-in 1.0s folder poller (optional: pip install watchdog for instant events)"
        )
        ui.label(backend_note).classes("text-xs ll-text-muted")

        with ui.column().classes("w-full overflow-y-auto max-h-[72vh] pr-1 gap-3"):
            osltt_in = ui.input(
                "OSLTT Results Folder (watches *-PROCESSED-OSLTT.csv recursively)",
                value=s.osltt_dir,
                placeholder=r"e.g. C:\OSLTT\Results",
            ).props("dense outlined").classes("w-full ll-num")
            pm_in = ui.input(
                "PresentMon Captures Folder (watches pmcap-*.csv)",
                value=s.presentmon_dir,
                placeholder=r"e.g. D:\Documents\PresentMon\Captures",
            ).props("dense outlined").classes("w-full ll-num")
            cfx_in = ui.input(
                "CapFrameX Captures Folder (watches *.json)",
                value=s.capframex_dir,
                placeholder=r"e.g. D:\Documents\CapFrameX\Captures\LatencyLab",
            ).props("dense outlined").classes("w-full ll-num")
            backup_in = ui.input(
                "Tier 2 Direct OSLTT CSV Backup Folder (saved using Test Case label)",
                value=s.direct_csv_backup_dir,
                placeholder="Leave blank to store in SQLite only",
            ).props("dense outlined").classes("w-full ll-num")

            with ui.row().classes("w-full items-center gap-4 flex-wrap"):
                pair_in = ui.number(
                    "Auto-Pair Window (seconds)", value=s.pair_window_s, min=0, max=600, step=10
                ).props("dense outlined").classes("w-48").tooltip(
                    "PresentMon / CapFrameX / OSLTT files arriving within this window attach to the same Test Run"
                )
                auto_chk = ui.checkbox(
                    "Auto-start Folder Watcher when arming a test case", value=s.auto_watch_on_arm
                ).props("dense").classes("text-xs ll-text")

            with ui.column().classes("w-full pt-3 ll-divider-t gap-2.5"):
                ui.label("Companion Capture Hotkey (PresentMon 2.6 / CapFrameX)").classes("ll-section-label")
                hk_enabled_chk = ui.checkbox(
                    "Send global hotkey automatically when OSLTT burst starts (Shot #1)", value=s.hotkey_enabled
                ).props("dense").classes("text-xs ll-text")

                with ui.grid(columns=2).classes("w-full gap-2.5"):
                    hk_combo_in = ui.input(
                        "Hotkey Combination",
                        value=s.hotkey_combo or "Shift+PageDown",
                        placeholder="e.g. Shift+PageDown",
                    ).props("dense outlined").classes("ll-num")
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
                    ).classes("text-[11px] ll-text-subtle flex-1")
                    ui.button("Test Hotkey (2s)", icon="keyboard", color=None, on_click=do_test_hotkey).props(
                        "dense no-caps"
                    ).classes("ll-btn-secondary text-xs px-2.5 shrink-0")

        def save() -> None:
            combo = (hk_combo_in.value or "").strip() or "Shift+PageDown"
            if hk_enabled_chk.value:
                try:
                    parse_hotkey(combo)
                except ValueError as exc:
                    ui.notify(str(exc), type="warning")
                    return

            manager.update_settings(
                CaptureSettings(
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
            )
            ui.notify("Capture & hotkey settings saved", type="positive")
            dlg.close()
            on_saved()

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button("Save Settings", on_click=save).props("dense no-caps").classes("ll-btn-primary px-3.5")

    dlg.open()


def _render_hw_connection_section(
    manager: CaptureManager,
    deck_state: dict[str, Any],
    snap: LiveSessionSnapshot,
    refresh_deck: Callable[[], None],
) -> None:
    ports = list_serial_ports()
    port_opts = {p["device"]: p["label"] for p in ports}
    if deck_state["selected_port"] not in port_opts:
        deck_state["selected_port"] = ports[0]["device"] if ports else None

    with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
        port_sel = ui.select(
            port_opts,
            value=deck_state["selected_port"],
            label="Serial COM Port",
            on_change=lambda e: deck_state.__setitem__("selected_port", e.value),
        ).props("dense outlined").classes("flex-1 min-w-0 ll-num")
        if snap.connected:
            port_sel.disable()

        ui.button(icon="refresh", on_click=refresh_deck).props("flat round dense size=sm").classes(
            "ll-btn-ghost shrink-0"
        ).tooltip("Rescan COM ports")

    if not snap.connected:
        def _connect_with(fn: Callable[[], dict[str, Any]]) -> None:
            try:
                info = fn()
                deck_state["selected_port"] = info["port"]
                ui.notify(
                    f"Connected to {info['board_name']} on {info['port']} (FW {info['firmware_version']})",
                    type="positive",
                )
            except Exception as exc:
                ui.notify(str(exc), type="negative")
            refresh_deck()

        def do_connect() -> None:
            if not deck_state["selected_port"]:
                ui.notify("Select a COM port first (or click Auto-Connect).", type="warning")
                return
            _connect_with(lambda: manager.osltt.connect(deck_state["selected_port"]))

        with ui.row().classes("w-full gap-1.5 flex-nowrap"):
            ui.button("Auto-Connect", icon="bolt", on_click=lambda: _connect_with(manager.osltt.auto_connect)).props(
                "dense no-caps"
            ).classes("ll-btn-primary text-xs flex-1")
            ui.button("Connect", color=None, on_click=do_connect).props("dense no-caps").classes(
                "ll-btn-secondary text-xs px-3"
            )
    else:
        with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
            ui.label(f"{snap.port} · {snap.board_name or 'OSLTT'} · FW {snap.firmware_version or '?'}").classes(
                "ll-num text-[11px] ll-text-positive truncate"
            )

            def do_disconnect() -> None:
                manager.osltt.disconnect()
                ui.notify("Disconnected OSLTT", type="info")
                refresh_deck()

            ui.button("Disconnect", on_click=do_disconnect).props("flat dense no-caps").classes(
                "ll-btn-danger-ghost text-[11px] px-2 shrink-0"
            )


def _render_hw_controls_section(
    manager: CaptureManager,
    deck_state: dict[str, Any],
    snap: LiveSessionSnapshot,
    armed_tc: dict[str, Any] | None,
    refresh_deck: Callable[[], None],
    on_workspace_refresh: Callable[[], None],
) -> None:
    is_busy = snap.state in ("ARMED", "RUNNING")
    with ui.grid(columns=2).classes("w-full gap-2"):
        trig_sel = ui.select(
            TRIGGER_OPTIONS,
            value=deck_state["trigger_mode"],
            label="Trigger Type",
            on_change=lambda e: deck_state.__setitem__("trigger_mode", e.value),
        ).props("dense outlined")
        action_sel = ui.select(
            MOUSE_ACTION_OPTIONS,
            value=deck_state["mouse_action"],
            label="Mouse Action",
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
    ).props("dense").classes("text-xs ll-text")

    title_in = ui.input(
        "Run Title (optional)",
        value=deck_state["run_title"],
        placeholder="Defaults to OSLTT Direct HHMMSS",
        on_change=lambda e: deck_state.__setitem__("run_title", e.value or ""),
    ).props("dense outlined").classes("w-full")
    note_in = ui.input(
        "Note (optional)",
        value=deck_state["run_note"],
        placeholder="e.g. Run 1",
        on_change=lambda e: deck_state.__setitem__("run_note", e.value or ""),
    ).props("dense outlined").classes("w-full")

    if is_busy:
        for ctrl in (trig_sel, action_sel, shots_in, int_sel, auto_chk, title_in, note_in):
            ctrl.disable()

    if not is_busy:
        def do_arm_osltt() -> None:
            if not snap.connected:
                ui.notify("Connect your OSLTT device first.", type="warning")
                return
            if manager.armed_case_id is None:
                ui.notify("Click 'Arm' on a test case first.", type="warning")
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
            refresh_deck()

        arm_btn = ui.button("Sync & Arm OSLTT", icon="play_arrow", on_click=do_arm_osltt).props(
            "dense no-caps"
        ).classes("ll-btn-primary text-xs w-full")
        if not snap.connected or manager.armed_case_id is None:
            arm_btn.disable()
    else:
        def do_stop_save() -> None:
            manager.osltt.stop_run(save=True)
            refresh_deck()
            on_workspace_refresh()

        def do_abort() -> None:
            manager.osltt.stop_run(save=False)
            ui.notify("OSLTT run aborted", type="info")
            refresh_deck()

        with ui.row().classes("w-full gap-1.5 flex-nowrap"):
            ui.button("Stop & Save", icon="stop", color=None, on_click=do_stop_save).props("dense no-caps").classes(
                "ll-btn-primary text-xs flex-1"
            )
            ui.button("Abort", icon="close", on_click=do_abort).props("flat dense no-caps").classes(
                "ll-btn-danger-ghost text-xs px-2.5"
            )


def _render_activity_log(entries: list[dict[str, str]]) -> None:
    if not entries:
        ui.label("No ingest activity yet.").classes("text-[11px] ll-text-subtle")
        return
    with ui.column().classes(
        "w-full ll-surface-inset ll-border px-2.5 py-2 gap-0.5 max-h-40 overflow-y-auto ll-num text-[11px]"
    ).style("border-radius: 2px;"):
        for item in entries:
            clr = {
                "POSITIVE": "ll-text-positive",
                "WARNING": "ll-text-warning",
                "NEGATIVE": "ll-text-danger",
            }.get(item["level"], "ll-text-muted")
            ui.label(f"[{item['ts']}] {item['message']}").classes(f"{clr} break-words")


def create_capture_drawer(
    manager: CaptureManager,
    ui_state: dict[str, Any],
    *,
    on_workspace_refresh: Callable[[], None],
    on_status_refresh: Callable[[], None],
    on_toggle_drawer: Callable[[], None],
    on_set_drawer: Callable[[bool], None],
    on_jump_to_case: Callable[[int], None] | None = None,
) -> CaptureDrawerHandles:
    """
    Create the global slide-out Live Capture Drawer (340px right drawer) + top header button.
    Preserves smart arming: if OSLTT is connected, arming updates silently; if disconnected, auto-opens the drawer.
    """
    deck_state: dict[str, Any] = ui_state.setdefault(
        "capture_deck",
        {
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

    def _refresh_all_capture() -> None:
        header_button.refresh()
        drawer_body.refresh()
        on_status_refresh()

    def smart_arm_case(tc_id: int | None) -> None:
        if tc_id is None:
            manager.arm_case(None)
            deck_state["last_synced_case_id"] = None
            ui.notify("Disarmed live capture target", type="info")
        else:
            manager.arm_case(tc_id)
            snap = manager.osltt.snapshot()
            if not snap.connected:
                on_set_drawer(True)
                ui.notify(f"Armed Case #{tc_id} — connect OSLTT in the Live Capture drawer", type="positive")
            else:
                ui.notify(f"Armed Case #{tc_id} for Live Capture", type="positive")
        _refresh_all_capture()
        on_workspace_refresh()

    @ui.refreshable
    def header_button() -> None:
        armed_tc = _sync_defaults_from_armed_case()
        snap = manager.osltt.snapshot()
        watching = manager.is_watching()
        drawer_open = bool(ui_state.get("capture_drawer_open", False))

        dot_color, label_txt = resolve_capture_header_status(snap, armed_tc=armed_tc, watching=watching)

        btn_cls = "ll-btn-header-active" if drawer_open else "ll-btn-header"
        with ui.button(on_click=on_toggle_drawer).props("flat dense no-caps color=white").classes(
            f"{btn_cls} px-2.5 text-xs"
        ).tooltip("Toggle Live Capture Drawer (OSLTT Serial, Folder Watcher & Hotkey)"):
            with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                ui.element("span").classes("ll-dot").style(f"background-color: {dot_color};")
                ui.label(label_txt).classes("text-xs whitespace-nowrap")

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

            with ui.column().classes("w-full ll-callout ll-callout-ok gap-1.5"):
                with ui.row().classes("w-full items-center justify-between gap-1 text-xs"):
                    with ui.row().classes("items-center gap-1.5"):
                        ui.icon("sensors", size="15px").classes("ll-text-positive")
                        ui.label(
                            "ARMED — Press OSLTT button"
                            if snap.state == "ARMED"
                            else f"CAPTURING — {n_valid} / {snap.target_shots}"
                        ).classes("font-semibold ll-text-positive ll-num")
                if snap.state == "ARMED" and manager.settings.hotkey_enabled and manager.settings.hotkey_combo:
                    ui.label(f"Auto-triggers {manager.settings.hotkey_combo} on Shot #1").classes(
                        "text-[11px] ll-text-muted ll-num"
                    )
                if st and last_ms is not None:
                    ui.label(
                        f"Last {fmt(last_ms)} · Med {fmt(st['median'])} · GM {fmt(st['geomean'])} · SD ±{fmt(st['stddev'])} ms"
                        + (f" · {snap.failed_shots} missed" if snap.failed_shots else "")
                    ).classes("ll-num text-[11px] ll-text")
                ui.linear_progress(value=frac, show_value=False).props("color=positive").classes("w-full")
        elif snap.last_error:
            with ui.row().classes("w-full items-start gap-2 ll-callout ll-callout-err text-xs"):
                ui.icon("error_outline", size="15px").classes("ll-text-danger shrink-0 mt-0.5")
                ui.label(f"OSLTT Error: {snap.last_error}").classes("ll-text-danger break-words")

    @ui.refreshable
    def drawer_body() -> None:
        armed_tc = _sync_defaults_from_armed_case()
        snap = manager.osltt.snapshot()
        watching = manager.is_watching()
        s = manager.settings

        # Drawer Header
        with ui.row().classes("w-full items-center justify-between px-3 py-2 ll-border-b shrink-0"):
            with ui.row().classes("items-center gap-2"):
                ui.label("Live Capture").classes("text-[13px] font-semibold ll-text")
                if snap.connected:
                    badge_cls = "ll-badge-warn" if snap.state in ("ARMED", "RUNNING") else "ll-badge-ok"
                    ui.label(snap.state).classes(f"ll-badge ll-num {badge_cls}")
                else:
                    ui.label("OFFLINE").classes("ll-badge ll-badge-neutral ll-num")

            with ui.row().classes("items-center gap-0.5"):
                ui.button(
                    icon="settings",
                    on_click=lambda: open_watcher_settings_dialog(manager, _refresh_all_capture),
                ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip(
                    "Configure Watch Folders, Hotkey & Pairing"
                )
                ui.button(
                    icon="close",
                    on_click=lambda: on_set_drawer(False),
                ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Close Drawer")

        # Scrollable Content
        with ui.column().classes("w-full flex-1 overflow-y-auto px-3 py-3 gap-3"):
            # 1. Armed Target Section
            if armed_tc:
                stim_txt = stimulus_label(armed_tc.get("input_stimulus"), armed_tc.get("input_action"))
                with ui.column().classes("w-full ll-callout ll-callout-ok gap-1"):
                    with ui.row().classes("w-full items-center justify-between gap-1"):
                        with ui.row().classes("items-center gap-1.5"):
                            ui.label("ARMED TARGET").classes("ll-section-label ll-text-positive")
                            ui.label(f"#{armed_tc['id']}").classes("ll-num text-xs font-semibold ll-text-positive")
                        with ui.row().classes("items-center gap-0.5"):
                            if on_jump_to_case is not None:
                                ui.button(
                                    icon="open_in_new",
                                    on_click=lambda cid=armed_tc["id"]: on_jump_to_case(cid),
                                ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Jump to Armed Case")
                            ui.button("Disarm", on_click=lambda: smart_arm_case(None)).props(
                                "flat dense no-caps"
                            ).classes("ll-btn-ghost text-[11px] px-1.5")
                    ui.label(f"{armed_tc['tested_app']} · {fg_title(armed_tc)}").classes("text-xs font-medium ll-text")
                    ui.label(f"Stimulus: {stim_txt}").classes("text-[11px] ll-text-muted")
            else:
                with ui.column().classes("w-full ll-callout gap-0.5"):
                    ui.label("No Test Case Armed").classes("text-xs font-medium ll-text-muted")
                    ui.label("Click Arm on any test case in Workbench to bind live captures.").classes(
                        "text-[11px] ll-text-subtle"
                    )

            # 2. Live Progress Strip
            live_progress_strip()

            # 3. OSLTT 2.0 Serial Controller
            with ui.column().classes("w-full pt-2.5 ll-divider-t gap-2"):
                ui.label("OSLTT 2.0 Hardware Serial").classes("ll-section-label")
                if not HAS_PYSERIAL:
                    with ui.row().classes("w-full items-start gap-2 ll-callout ll-callout-warn text-xs"):
                        ui.icon("warning_amber", size="15px").classes("ll-text-warning shrink-0 mt-0.5")
                        ui.label(
                            "pyserial is not installed. Run `pip install pyserial` and restart Latency Lab."
                        ).classes("ll-text")
                else:
                    _render_hw_connection_section(manager, deck_state, snap, _refresh_all_capture)
                    _render_hw_controls_section(
                        manager, deck_state, snap, armed_tc, _refresh_all_capture, on_workspace_refresh
                    )

            # 4. Watch Folders & Companion Hotkey
            with ui.column().classes("w-full pt-2.5 ll-divider-t gap-2"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Watch Folders & Hotkey").classes("ll-section-label")
                    ui.button(
                        "Configure",
                        on_click=lambda: open_watcher_settings_dialog(manager, _refresh_all_capture),
                    ).props("flat dense no-caps").classes("ll-btn-ghost text-[11px] px-1.5")

                def toggle_watcher() -> None:
                    if manager.is_watching():
                        manager.stop_watching()
                    else:
                        ok, msg = manager.start_watching()
                        if not ok:
                            ui.notify(msg, type="warning")
                            open_watcher_settings_dialog(manager, _refresh_all_capture)
                            return
                    _refresh_all_capture()

                with ui.button(on_click=toggle_watcher, color=None).props("dense no-caps").classes(
                    "ll-btn-secondary text-xs w-full justify-between px-2.5"
                ):
                    with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                        ui.element("span").classes("ll-dot").style(
                            "background-color: var(--ll-positive);" if watching else "background-color: var(--ll-text-subtle);"
                        )
                        ui.label(f"Watch Folders: ON ({manager.watcher_backend})" if watching else "Watch Folders: OFF").classes(
                            "text-xs"
                        )

                configured_dirs = [
                    lbl
                    for lbl, val in (("OSLTT", s.osltt_dir), ("PM", s.presentmon_dir), ("CFX", s.capframex_dir))
                    if (val or "").strip()
                ]
                hk_mode_short = "Toggle" if s.hotkey_mode == "TOGGLE" else "Timed"
                hk_txt = (
                    f"{s.hotkey_combo} ({hk_mode_short})"
                    if (s.hotkey_enabled and s.hotkey_combo)
                    else "OFF"
                )
                with ui.column().classes("w-full gap-0.5 text-[11px] ll-text-muted"):
                    ui.label(
                        f"Folders: {' + '.join(configured_dirs)}" if configured_dirs else "Folders: None configured"
                    )
                    ui.label(f"Companion Hotkey: {hk_txt}").classes("ll-num")
                    ui.label(f"Auto-Pair Window: {s.pair_window_s}s").classes("ll-num")

            # 5. Recent Ingest Log
            log_entries = manager.activity_log()
            with ui.column().classes("w-full pt-2.5 ll-divider-t gap-1.5"):
                ui.label(f"Recent Ingest Log ({len(log_entries)})").classes("ll-section-label")
                _render_activity_log(log_entries)

    def refresh_progress() -> None:
        header_button.refresh()
        live_progress_strip.refresh()
        on_status_refresh()

    return CaptureDrawerHandles(
        render_header_button=header_button,
        render_drawer_body=drawer_body,
        refresh_deck=_refresh_all_capture,
        refresh_live_progress=refresh_progress,
        smart_arm_case=smart_arm_case,
    )
