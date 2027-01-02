from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

from nicegui import run, ui

from capture.hotkey import js_code_to_hotkey, parse_hotkey
from capture.overlay_client import (
    DEFAULT_GRAPH_REFRESH_HZ,
    MAX_GRAPH_REFRESH_HZ,
    MIN_GRAPH_REFRESH_HZ,
    OVERLAY_CAPTURE_BEHAVIOR_OPTIONS,
    OVERLAY_CORNER_OPTIONS,
    OVERLAY_SCALE_OPTIONS,
    OVERLAY_VISIBILITY_OPTIONS,
    check_overlay_availability,
    clamp_overlay_graph_hz,
    clamp_overlay_scale,
    format_monitor_option_label,
    list_overlay_monitors,
    normalize_overlay_capture_behavior,
    normalize_overlay_corner,
    normalize_overlay_visibility_mode,
)
from capture.presentmon_bridge import (
    check_bridge_availability,
    infer_target_process_from_case,
    inspect_bridge,
    is_lossless_scaling_process,
)
from capture.watcher import (
    CAPTURE_SOURCE_DESCRIPTIONS,
    CAPTURE_SOURCE_OPTIONS,
    CaptureManager,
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
from drivers.sc_telemetry import DEFAULT_SC_ENDPOINT
from analysis.sc_telemetry import leaf_location, short_shard_id
from hwinfo_client import DEFAULT_HWINFO_BASE_URL, DEFAULT_HWINFO_POLL_MS, normalize_base_url
import services
from stats import compute_latency_stats
from ui.colors import HEADER_STATUS_DOT_COLORS
from ui.helpers import build_osltt_label, current_client, fg_title, fmt, safe_notify, stimulus_label
from ui.hwinfo_picker import render_hwinfo_config_section
from ui.refresh_coalescer import guard_refreshable


def _round_shots_10(n: int) -> int:
    return max(10, min(990, int(math.ceil(max(10, n) / 10.0) * 10)))


def _build_osltt_config(deck_state: dict[str, Any]) -> OslttConfig:
    return OslttConfig(
        sensor_type=1,
        trigger_mode=deck_state["trigger_mode"],
        auto_click=bool(deck_state["auto_click"]),
        test_source=3,
        shot_count=_round_shots_10(int(deck_state["shot_count"] or 30)),
        time_between_s=float(deck_state["time_between_s"] or 0.5),
        mouse_action=int(deck_state["mouse_action"]),
    )


def resolve_capture_header_status(
    snap: Any,
    *,
    armed_tc: Any = None,
    quick_armed_project: Any = None,
    watching: bool = False,
    bridge_snap: Any = None,
    ac_snap: Any = None,
    standalone_snap: Any = None,
    capture_source: str | None = None,
) -> tuple[str, str]:
    """Resolve (dot_color, label_text) for the global Live Capture header button."""
    fallback = HEADER_STATUS_DOT_COLORS.get("idle", "rgba(255,255,255,0.45)")
    state = getattr(snap, "state", None)
    b_state = getattr(bridge_snap, "state", None) if bridge_snap is not None else None
    ac_running = bool(getattr(ac_snap, "running", False)) if ac_snap is not None else False
    st_active = bool(getattr(standalone_snap, "active", False)) if standalone_snap is not None else False
    st_phase = str(getattr(standalone_snap, "phase", "") or "") if standalone_snap is not None else ""
    osltt_is_primary = str(capture_source or "OSLTT_COMPANION") == "OSLTT_COMPANION"
    if state == "RUNNING":
        shots = getattr(snap, "shots", ()) or ()
        target = getattr(snap, "target_shots", 0)
        return HEADER_STATUS_DOT_COLORS.get("ok", fallback), f"Capturing {len(shots)}/{target}"
    if ac_running:
        ac_runs = int(getattr(ac_snap, "completed_runs", 0) or 0)
        ac_max = int(getattr(ac_snap, "max_runs", 10) or 10)
        ac_state = str(getattr(ac_snap, "state", "") or "")
        dot = HEADER_STATUS_DOT_COLORS.get("ok" if ac_state == "TRIGGERING_OSLTT" else "armed", fallback)
        return dot, f"Auto {min(ac_runs + 1, ac_max)}/{ac_max}"
    if b_state == "ERROR" or (getattr(snap, "last_error", None) and (osltt_is_primary or getattr(snap, "connected", False))):
        return HEADER_STATUS_DOT_COLORS.get("error", fallback), "Capture Error"
    if st_active and st_phase == "COUNTDOWN":
        rem = float(getattr(standalone_snap, "countdown_remaining_s", 0.0) or 0.0)
        return HEADER_STATUS_DOT_COLORS.get("armed", fallback), f"Bridge {rem:.1f}s…"
    if b_state == "RECORDING":
        if st_active and float(getattr(standalone_snap, "duration_s", 0.0) or 0.0) > 0.0:
            el = float(getattr(standalone_snap, "elapsed_s", 0.0) or 0.0)
            dur = float(getattr(standalone_snap, "duration_s", 0.0) or 0.0)
            return HEADER_STATUS_DOT_COLORS.get("ok", fallback), f"Bridge {el:.0f}/{dur:.0f}s"
        b_frames = int(getattr(bridge_snap, "frames", 0) or 0)
        return HEADER_STATUS_DOT_COLORS.get("ok", fallback), f"Bridge {b_frames}f"
    if b_state == "LOCKED":
        return HEADER_STATUS_DOT_COLORS.get("ok", fallback), "Bridge Ready"
    if state == "ARMED" or b_state in ("STARTING", "WAITING_PROCESS", "WAITING_FRAMES"):
        return HEADER_STATUS_DOT_COLORS.get("armed", fallback), "Live Capture"
    if quick_armed_project:
        return "#22D3EE", "Quick Arm"
    if getattr(snap, "connected", False) or armed_tc or watching:
        return HEADER_STATUS_DOT_COLORS.get("ok", fallback), "Live Capture"
    return fallback, "Live Capture"


@dataclass
class CaptureDrawerHandles:
    render_header_button: Callable[[], None]
    render_drawer_body: Callable[[], None]
    refresh_header_button: Callable[[], None]
    refresh_deck: Callable[..., None]
    refresh_live_progress: Callable[[], None]
    smart_arm_case: Callable[[int | None], None]
    smart_arm_project_root: Callable[[int | None, str], None]


@dataclass
class _HotkeyRecorderHandle:
    get_value: Callable[[], str]
    set_value: Callable[[str], None]
    cancel: Callable[[], None]

    @property
    def value(self) -> str:
        return self.get_value()


def _render_hotkey_recorder(
    manager: CaptureManager,
    *,
    label: str,
    initial_value: str,
    pause_reason: str,
    placeholder_empty: str = "None (disabled)",
    manual_placeholder: str = "e.g. Shift+PageDown or Ctrl+Shift+O",
    on_change: Callable[[str], None] | None = None,
) -> _HotkeyRecorderHandle:
    """Press-to-record hotkey capture widget backed by physical ``KeyboardEvent.code``.

    Pauses global hotkey listeners via ``CaptureManager`` while recording or manually editing,
    and always resumes on commit, cancel, blur, or dialog close.
    """
    rec_state: dict[str, Any] = {
        "value": str(initial_value or "").strip(),
        "recording": False,
        "manual": False,
    }
    manual_pause_reason = f"{pause_reason}_manual"

    with ui.column().classes("w-full gap-1") as container:
        ui.label(label).classes("text-[0.6875rem] ll-text-muted leading-tight")
        with ui.row().classes("w-full items-center gap-1.5 flex-nowrap") as wrap_row:
            capture_box = ui.element("div").props('tabindex="0"').classes(
                "flex-1 min-w-0 flex items-center px-2.5 ll-surface-inset ll-border cursor-pointer select-none"
            ).style("height: 32px; border-radius: 2px; outline: none;")
            with capture_box:
                display_lbl = ui.label("").classes("text-xs ll-num truncate w-full")

            record_btn = ui.button("Record", icon="fiber_manual_record", color=None).props(
                "dense no-caps"
            ).classes("ll-btn-secondary text-xs px-2 shrink-0").tooltip(
                "Click and press any key combination (Esc cancels, Backspace/Delete clears)"
            )
            clear_btn = ui.button(icon="close", color=None).props(
                "flat round dense size=sm"
            ).classes("ll-btn-ghost shrink-0").tooltip("Clear / disable hotkey")
            manual_btn = ui.button(icon="edit", color=None).props(
                "flat round dense size=sm"
            ).classes("ll-btn-ghost shrink-0").tooltip(
                "Manual text edit fallback for browser-reserved combos (e.g. Ctrl+W, Alt+F4, Win+...)"
            )

        manual_row = ui.row().classes("w-full items-center gap-1.5 flex-nowrap")
        manual_row.set_visibility(False)
        with manual_row:
            manual_in = ui.input(
                value=rec_state["value"],
                placeholder=manual_placeholder,
            ).props("dense outlined clearable").classes("flex-1 min-w-0 ll-num")
            manual_apply_btn = ui.button("Apply", color=None).props("dense no-caps").classes(
                "ll-btn-secondary text-xs px-2 shrink-0"
            )

    def _sync_ui() -> None:
        if display_lbl.is_deleted:
            return
        val = rec_state["value"]
        is_rec = bool(rec_state["recording"])
        if is_rec:
            capture_box.style(
                "height: 32px; border-radius: 2px; outline: none; "
                "border-color: var(--ll-accent); background: var(--ll-accent-bg);"
            )
            display_lbl.set_text("Press key combo… (Esc cancel · Backspace clear)")
            display_lbl.classes(replace="text-xs ll-num ll-text-accent font-medium truncate w-full")
            record_btn.set_text("Cancel")
            record_btn.props("icon=stop")
        else:
            capture_box.style("height: 32px; border-radius: 2px; outline: none;")
            if val:
                display_lbl.set_text(val)
                display_lbl.classes(replace="text-xs ll-num ll-text font-semibold truncate w-full")
            else:
                display_lbl.set_text(placeholder_empty)
                display_lbl.classes(replace="text-xs ll-text-subtle italic truncate w-full")
            record_btn.set_text("Record")
            record_btn.props("icon=fiber_manual_record")
        if not clear_btn.is_deleted:
            if val or is_rec:
                clear_btn.enable()
            else:
                clear_btn.disable()

    def _stop_client_listener() -> None:
        try:
            ui.run_javascript(
                f"(function(){{ if (window.__llHotkeyRec && window.__llHotkeyRec.boxId === {capture_box.id}) "
                f"{{ window.__llHotkeyRec.stop(false); }} }})();"
            )
        except Exception:
            pass

    def _stop_recording(*, stop_js: bool = True) -> None:
        was_rec = bool(rec_state["recording"])
        rec_state["recording"] = False
        if stop_js:
            _stop_client_listener()
        if was_rec:
            manager.resume_bridge_hotkey(pause_reason)
        _sync_ui()

    def _start_recording() -> None:
        if rec_state["recording"]:
            return
        if rec_state["manual"]:
            rec_state["manual"] = False
            manual_row.set_visibility(False)
            manager.resume_bridge_hotkey(manual_pause_reason)
        rec_state["recording"] = True
        manager.pause_bridge_hotkey(pause_reason)
        _sync_ui()
        js = f"""
        (function () {{
          var box = getHtmlElement({capture_box.id});
          var wrap = getHtmlElement({wrap_row.id});
          var lbl = getHtmlElement({display_lbl.id});
          if (!box) return;
          if (window.__llHotkeyRec && window.__llHotkeyRec.stop) {{
            window.__llHotkeyRec.stop(true);
          }}
          var MOD_CODES = {{
            ShiftLeft: 1, ShiftRight: 1,
            ControlLeft: 1, ControlRight: 1,
            AltLeft: 1, AltRight: 1,
            MetaLeft: 1, MetaRight: 1,
            OSLeft: 1, OSRight: 1
          }};
          var active = true;
          function updatePreview(e) {{
            if (!lbl) return;
            var parts = [];
            if (e.ctrlKey) parts.push('Ctrl');
            if (e.shiftKey) parts.push('Shift');
            if (e.altKey) parts.push('Alt');
            if (e.metaKey) parts.push('Win');
            lbl.textContent = parts.length
              ? (parts.join(' + ') + ' + ...')
              : 'Press key combo\u2026 (Esc cancel \u00b7 Backspace clear)';
          }}
          function cleanup() {{
            if (!active) return;
            active = false;
            window.removeEventListener('keydown', onKeyDown, true);
            window.removeEventListener('keyup', onKeyUp, true);
            window.removeEventListener('blur', onBlur, true);
            document.removeEventListener('mousedown', onMouseDown, true);
            if (window.__llHotkeyRec && window.__llHotkeyRec.boxId === {capture_box.id}) {{
              window.__llHotkeyRec = null;
            }}
          }}
          function cancelRec() {{
            if (!active) return;
            cleanup();
            box.dispatchEvent(new CustomEvent('hotkey_cancel'));
          }}
          function onKeyDown(e) {{
            if (!active) return;
            e.preventDefault();
            e.stopPropagation();
            if (e.repeat) return;
            var code = e.code || '';
            if (MOD_CODES[code]) {{
              updatePreview(e);
              return;
            }}
            if (code === 'Escape') {{
              cancelRec();
              return;
            }}
            if ((code === 'Backspace' || code === 'Delete') && !e.ctrlKey && !e.shiftKey && !e.altKey && !e.metaKey) {{
              cleanup();
              box.dispatchEvent(new CustomEvent('hotkey_clear'));
              return;
            }}
            cleanup();
            box.dispatchEvent(new CustomEvent('hotkey_commit', {{
              detail: {{
                code: code,
                ctrl: !!e.ctrlKey,
                shift: !!e.shiftKey,
                alt: !!e.altKey,
                meta: !!e.metaKey
              }}
            }}));
          }}
          function onKeyUp(e) {{
            if (!active) return;
            e.preventDefault();
            e.stopPropagation();
            updatePreview(e);
          }}
          function onBlur() {{
            cancelRec();
          }}
          function onMouseDown(e) {{
            if (!active) return;
            if (wrap && wrap.contains(e.target)) return;
            cancelRec();
          }}
          window.__llHotkeyRec = {{
            boxId: {capture_box.id},
            stop: function (emitCancel) {{
              if (emitCancel) cancelRec();
              else cleanup();
            }}
          }};
          window.addEventListener('keydown', onKeyDown, true);
          window.addEventListener('keyup', onKeyUp, true);
          window.addEventListener('blur', onBlur, true);
          document.addEventListener('mousedown', onMouseDown, true);
          box.focus();
        }})();
        """
        ui.run_javascript(js)

    def _apply_value(new_val: str) -> None:
        clean = str(new_val or "").strip()
        rec_state["value"] = clean
        if not manual_in.is_deleted:
            manual_in.value = clean
        _sync_ui()
        if on_change is not None:
            on_change(clean)

    def _on_commit(e: Any) -> None:
        detail = (e.args or {}).get("detail") if isinstance(e.args, dict) else None
        try:
            if not isinstance(detail, dict):
                return
            combo = js_code_to_hotkey(
                str(detail.get("code") or ""),
                ctrl=bool(detail.get("ctrl")),
                shift=bool(detail.get("shift")),
                alt=bool(detail.get("alt")),
                meta=bool(detail.get("meta")),
            )
            if combo is None:
                return
            parse_hotkey(combo)
            _apply_value(combo)
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
        finally:
            _stop_recording(stop_js=False)

    def _on_cancel(_e: Any = None) -> None:
        _stop_recording(stop_js=False)

    def _on_clear(_e: Any = None) -> None:
        _stop_recording(stop_js=True)
        _apply_value("")

    def _toggle_record() -> None:
        if rec_state["recording"]:
            _stop_recording(stop_js=True)
        else:
            _start_recording()

    def _toggle_manual() -> None:
        if rec_state["recording"]:
            _stop_recording(stop_js=True)
        rec_state["manual"] = not rec_state["manual"]
        manual_row.set_visibility(rec_state["manual"])
        if rec_state["manual"]:
            manual_in.value = rec_state["value"]
        else:
            manager.resume_bridge_hotkey(manual_pause_reason)

    def _commit_manual() -> None:
        cand = str(manual_in.value or "").strip()
        if cand:
            try:
                parse_hotkey(cand)
            except ValueError as exc:
                ui.notify(str(exc), type="warning")
                return
        _apply_value(cand)
        rec_state["manual"] = False
        manual_row.set_visibility(False)
        manager.resume_bridge_hotkey(manual_pause_reason)

    def _cancel_all() -> None:
        _stop_recording(stop_js=True)
        manager.resume_bridge_hotkey(manual_pause_reason)

    capture_box.on("click", lambda _e: _start_recording())
    capture_box.on("hotkey_commit", _on_commit, args=["detail"])
    capture_box.on("hotkey_cancel", _on_cancel, args=[])
    capture_box.on("hotkey_clear", _on_clear, args=[])
    record_btn.on_click(_toggle_record)
    clear_btn.on_click(_on_clear)
    manual_btn.on_click(_toggle_manual)
    manual_in.on("focus", lambda _e: manager.pause_bridge_hotkey(manual_pause_reason))
    manual_in.on("blur", lambda _e: manager.resume_bridge_hotkey(manual_pause_reason))
    manual_in.on("keydown.enter", lambda _e: _commit_manual())
    manual_apply_btn.on_click(_commit_manual)

    _sync_ui()

    def _get_current() -> str:
        if rec_state["manual"] and not manual_in.is_deleted:
            return str(manual_in.value or "").strip()
        return str(rec_state["value"] or "").strip()

    return _HotkeyRecorderHandle(
        get_value=_get_current,
        set_value=_apply_value,
        cancel=_cancel_all,
    )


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
                placeholder=r"e.g. D:\Documents\CapFrameX\Captures\BackPorch",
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
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    ui.label("Capture Hotkey (Bridge Listener & Companion Sender)").classes("ll-section-label")
                    eff_combo_now = s.effective_bridge_hotkey_combo()
                    if s.capture_source == "PRESENTMON_BRIDGE":
                        role_txt = (
                            f"Active Mode: Listening globally for {eff_combo_now} to trigger PresentMon Bridge"
                            if s.bridge_hotkey_enabled
                            else "Active Mode: PresentMon Bridge (Global Hotkey Listener OFF)"
                        )
                        role_cls = "ll-badge-ok" if s.bridge_hotkey_enabled else "ll-badge-neutral"
                    else:
                        role_txt = f"Active Mode: Sending {s.hotkey_combo or 'Shift+PageDown'} on OSLTT burst (Watch Folders)"
                        role_cls = "ll-badge-info"
                    ui.label(role_txt).classes(f"ll-badge {role_cls} text-[0.66rem]")

                with ui.grid(columns=2).classes("w-full gap-2.5 items-start"):
                    hk_combo_in = _render_hotkey_recorder(
                        manager,
                        label="Hotkey Combination",
                        initial_value=str(s.hotkey_combo or ""),
                        pause_reason="hotkey_record_bridge",
                        placeholder_empty="None (disabled)",
                        manual_placeholder="e.g. Shift+PageDown",
                    )
                    hk_mode_sel = ui.select(
                        HOTKEY_MODE_OPTIONS,
                        value=s.hotkey_mode if s.hotkey_mode in HOTKEY_MODE_OPTIONS else "START_ONLY",
                        label="Watch Folders Trigger Mode",
                    ).props("dense outlined")

                hk_enabled_chk = ui.checkbox(
                    "Watch Folders: send hotkey automatically via SendInput when OSLTT burst starts (Shot #1)",
                    value=s.hotkey_enabled,
                ).props("dense").classes("text-xs ll-text")

                def do_test_hotkey() -> None:
                    combo = (hk_combo_in.value or "").strip()
                    if not combo:
                        ui.notify("Record or enter a Capture Hotkey first before testing.", type="warning")
                        return
                    try:
                        parse_hotkey(combo)
                        manager.trigger_test_hotkey(combo, delay_s=2.0)
                        ui.notify(f"Sending '{combo}' in 2 seconds (Bridge listener paused automatically)!", type="info")
                    except Exception as exc:
                        ui.notify(str(exc), type="negative")

                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    ui.label(
                        "In PresentMon Bridge mode this combo listens globally (RegisterHotKey + Raw Input fallback) without calling SendInput. "
                        "In Watch Folders mode it sends via Windows SendInput."
                    ).classes("text-[0.6875rem] ll-text-subtle flex-1")
                    ui.button("Test Hotkey (2s)", icon="keyboard", color=None, on_click=do_test_hotkey).props(
                        "dense no-caps"
                    ).classes("ll-btn-secondary text-xs px-2.5 shrink-0")

            with ui.column().classes("w-full pt-3 ll-divider-t gap-2.5"):
                init_avail = check_bridge_availability((s.presentmon_bridge_path or "").strip())

                def _bridge_badge_state(avail: dict[str, Any]) -> tuple[str, str]:
                    if not avail["available"]:
                        return str(avail["reason"]), "ll-badge-warn"
                    if avail.get("version_status") == "outdated":
                        return str(avail["reason"]), "ll-badge-warn"
                    return str(avail["reason"]), "ll-badge-ok"

                init_b_txt, init_b_cls = _bridge_badge_state(init_avail)
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    ui.label("PresentMon Bridge (Managed SDK Backend)").classes("ll-section-label")
                    bridge_status_badge = ui.label(init_b_txt).classes(f"ll-badge {init_b_cls} text-[0.66rem]")

                bridge_in = ui.input(
                    "Custom presentmon-bridge.exe Path (blank = bundled native/presentmon-bridge/)",
                    value=s.presentmon_bridge_path,
                    placeholder=r"Leave blank for bundled default, or enter custom path to presentmon-bridge.exe",
                ).props("dense outlined").classes("w-full ll-num")
                bridge_status_lbl = ui.label("").classes("text-[0.6875rem] ll-num ll-text-muted")

                def _apply_bridge_avail_ui(avail: dict[str, Any]) -> None:
                    b_txt, b_cls = _bridge_badge_state(avail)
                    if not bridge_status_badge.is_deleted:
                        bridge_status_badge.set_text(b_txt)
                        bridge_status_badge.classes(replace=f"ll-badge {b_cls} text-[0.66rem]")
                    if bridge_status_lbl.is_deleted:
                        return
                    if not avail["available"]:
                        bridge_status_lbl.set_text(f"Unavailable: {avail['reason']}")
                        bridge_status_lbl.classes(replace="text-[0.6875rem] ll-num ll-text-warning")
                        return
                    src_lbl = "Custom" if avail.get("source") == "custom" else "Bundled"
                    bridge_status_lbl.set_text(
                        f"{src_lbl}: {avail['exe_path']} (PresentMonAPI2Loader.dll verified)"
                    )
                    lbl_cls = (
                        "text-[0.6875rem] ll-num ll-text-warning"
                        if avail.get("version_status") == "outdated"
                        else "text-[0.6875rem] ll-num ll-text-positive"
                    )
                    bridge_status_lbl.classes(replace=lbl_cls)

                async def _refresh_bridge_probe(run_inspect: bool = False) -> None:
                    path_val = (bridge_in.value or "").strip()
                    avail = await run.io_bound(check_bridge_availability, path_val)
                    _apply_bridge_avail_ui(avail)
                    if not avail["available"] or not run_inspect:
                        return
                    try:
                        info = await run.io_bound(inspect_bridge, path_val)
                        if bridge_status_lbl.is_deleted:
                            return
                        bridge_status_lbl.set_text(
                            f"OK · PM Service v{info.get('api_version', '?')} · {info.get('gpu', 'Unknown GPU')} "
                            f"({info.get('frame_metrics_count', 0)} frame / {info.get('dynamic_metrics_count', 0)} HW metrics)"
                        )
                        bridge_status_lbl.classes(replace="text-[0.6875rem] ll-num ll-text-positive")
                    except Exception as exc:
                        if bridge_status_lbl.is_deleted:
                            return
                        bridge_status_lbl.set_text(f"Inspect failed: {exc}")
                        bridge_status_lbl.classes(replace="text-[0.6875rem] ll-num ll-text-danger")

                _apply_bridge_avail_ui(init_avail)

                with ui.grid(columns=2).classes("w-full gap-2.5"):
                    bridge_dur_in = ui.number(
                        "Default Bridge Capture Duration (s, 0 = Toggle)",
                        value=int(getattr(s, "bridge_capture_duration_s", 20)),
                        min=0,
                        max=600,
                        step=5,
                    ).props("dense outlined").classes("ll-num")
                    bridge_delay_in = ui.number(
                        "Lead-in Delay (s, 0–5s before start)",
                        value=int(getattr(s, "bridge_hotkey_delay_s", 0)),
                        min=0,
                        max=15,
                        step=1,
                    ).props("dense outlined").classes("ll-num")
                    bridge_poll_in = ui.number(
                        "Telemetry Poll Interval (ms)", value=s.bridge_poll_ms, min=50, max=5000, step=50
                    ).props("dense outlined")
                    bridge_idle_in = ui.number(
                        "Auto-Stop Idle Failsafe (ms, LSFG)", value=s.bridge_auto_stop_idle_ms, min=0, max=30000, step=500
                    ).props("dense outlined")

                with ui.row().classes("w-full items-center gap-4 flex-wrap"):
                    bridge_hk_en_chk = ui.checkbox(
                        "Enable Global Hotkey Trigger when PresentMon Bridge is selected",
                        value=bool(getattr(s, "bridge_hotkey_enabled", True)),
                    ).props("dense").classes("text-xs ll-text")
                    bridge_dup_blk_chk = ui.checkbox(
                        "Block hotkey start on duplicate PID",
                        value=bool(getattr(s, "bridge_block_duplicate_pid", False)),
                    ).props("dense").classes("text-xs ll-text-muted").tooltip(
                        "OFF (default): plays a warning chime and flags the run in Workbench instead of silently refusing to start in-game"
                    )

                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    bridge_audio_chk = ui.checkbox(
                        "Audio cues (mid chime on lock-on, high on trigger, low on capture end/warning)",
                        value=s.bridge_audio_cues,
                    ).props("dense").classes("text-xs ll-text")
                    ui.button(
                        "Inspect Service",
                        icon="troubleshoot",
                        color=None,
                        on_click=lambda: _refresh_bridge_probe(run_inspect=True),
                    ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5 shrink-0")

            with ui.column().classes("w-full pt-3 ll-divider-t gap-2.5"):
                ui.label("Star Citizen Local Telemetry (gRPC Enrichment)").classes("ll-section-label")
                with ui.row().classes("w-full items-center gap-4 flex-wrap"):
                    sc_enabled_chk = ui.checkbox(
                        "Star Citizen Telemetry Enrichment",
                        value=bool(getattr(s, "sc_telemetry_enabled", False)),
                    ).props("dense").classes("text-xs ll-text")
                    sc_auto_chk = ui.checkbox(
                        "Auto-connect only when StarCitizen.exe is detected",
                        value=bool(getattr(s, "sc_telemetry_auto_star_citizen_only", True)),
                    ).props("dense").classes("text-xs ll-text-muted")

                with ui.grid(columns=2).classes("w-full gap-2.5"):
                    sc_ep_in = ui.input(
                        "gRPC Endpoint",
                        value=str(getattr(s, "sc_telemetry_endpoint", DEFAULT_SC_ENDPOINT) or DEFAULT_SC_ENDPOINT),
                        placeholder=DEFAULT_SC_ENDPOINT,
                    ).props("dense outlined").classes("ll-num")
                    sc_pw_in = ui.input(
                        "Comms Telemetry Passphrase (masked, stored locally)",
                        value=str(getattr(s, "sc_telemetry_passphrase", "") or ""),
                        password=True,
                        password_toggle_button=True,
                        placeholder="Passphrase from SC Comms settings",
                    ).props("dense outlined").classes("ll-num")

                sc_status_row = ui.row().classes("w-full items-center justify-between gap-2 flex-wrap")
                with sc_status_row:
                    sc_status_pill = ui.label(
                        "Optional fail-soft plugin · never blocks or delays OSLTT / PresentMon captures."
                    ).classes("text-[0.6875rem] ll-text-subtle flex-1 min-w-[14rem]")

                    sc_test_btn = ui.button(
                        "Test Connection",
                        icon="wifi_tethering",
                        color=None,
                    ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5 shrink-0")

                async def _do_test_sc_conn() -> None:
                    ep = (sc_ep_in.value or "").strip() or DEFAULT_SC_ENDPOINT
                    pw = str(sc_pw_in.value or "")
                    sc_test_btn.props("loading")
                    sc_test_btn.disable()
                    try:
                        st = await run.io_bound(manager.test_sc_telemetry_connection, ep, pw, 2.5)
                    except Exception as exc:
                        if not sc_status_pill.is_deleted:
                            sc_status_pill.set_text(f"Connection test failed: {exc}")
                            sc_status_pill.classes(replace="ll-badge ll-badge-danger text-[0.6875rem]")
                        return
                    finally:
                        if not sc_test_btn.is_deleted:
                            sc_test_btn.props(remove="loading")
                            sc_test_btn.enable()
                    if sc_status_pill.is_deleted:
                        return
                    if st.connected and st.debug_info_enabled:
                        bits = ["Connected"]
                        if st.shard_id or st.shard_name:
                            bits.append(f"Shard {short_shard_id(st.shard_id, st.shard_name, max_len=14)}")
                        if st.server_fps is not None:
                            bits.append(f"{st.server_fps:.1f} sFPS")
                        loc = leaf_location(st.location_hierarchy)
                        if loc:
                            bits.append(loc)
                        elif st.game_mode:
                            bits.append(st.game_mode)
                        sc_status_pill.set_text(" ".join(bits))
                        sc_status_pill.classes(replace="ll-badge ll-badge-ok ll-num text-[0.6875rem]")
                    elif st.connected:
                        sc_status_pill.set_text(
                            "Connected (Debug Info OFF — enable server.game.telemetry.debug.displayinfo = 1)"
                        )
                        sc_status_pill.classes(replace="ll-badge ll-badge-warn text-[0.6875rem]")
                    else:
                        sc_status_pill.set_text(st.message or f"Not connected ({st.status_code})")
                        sc_status_pill.classes(replace="ll-badge ll-badge-danger text-[0.6875rem]")

                sc_test_btn.on_click(_do_test_sc_conn)

            with ui.column().classes("w-full pt-3 ll-divider-t gap-2"):
                hw_ctrls = render_hwinfo_config_section(
                    manager,
                    on_changed=on_saved,
                    inline_persist=False,
                    compact=False,
                )

            with ui.column().classes("w-full pt-3 ll-divider-t gap-2.5"):
                ov_avail = check_overlay_availability()
                ov_st_now = manager.overlay_status()
                ov_ver = ov_avail.get("installed_version")
                ov_ver_suffix = f" ({ov_ver})" if ov_ver else ""
                def _resolve_ov_badge(st_obj: Any) -> tuple[str, str]:
                    if not ov_avail["available"] or ov_avail.get("version_status") == "outdated":
                        return str(ov_avail["reason"]), "ll-badge-warn"
                    if not st_obj.enabled:
                        return f"Off{ov_ver_suffix}", "ll-badge-neutral"
                    if st_obj.hud_mode == "live":
                        app_sfx = f" · {st_obj.active_app}" if st_obj.active_app else ""
                        return f"Live{app_sfx}{ov_ver_suffix}", "ll-badge-ok"
                    if st_obj.hud_mode == "hidden":
                        return f"Standby (Auto-Hidden){ov_ver_suffix}", "ll-badge-info"
                    if st_obj.hud_mode == "capturing":
                        return f"Cloaked{ov_ver_suffix}", "ll-badge-info"
                    if st_obj.hud_mode == "capturing_frozen":
                        return f"Frozen{ov_ver_suffix}", "ll-badge-warn"
                    if st_obj.running and st_obj.visible:
                        return f"Active{ov_ver_suffix}", "ll-badge-ok"
                    if st_obj.running and st_obj.cloaked:
                        return f"Cloaked{ov_ver_suffix}", "ll-badge-info"
                    return str(ov_avail["reason"]), "ll-badge-neutral"

                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    ui.label("Native Overlay (DirectComposition)").classes("ll-section-label")
                    ov_badge_txt, ov_badge_cls = _resolve_ov_badge(ov_st_now)
                    ov_status_badge = ui.label(ov_badge_txt).classes(f"ll-badge {ov_badge_cls} text-[0.66rem]")

                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    ov_enabled_chk = ui.checkbox(
                        "Enable Native DirectComposition HUD Overlay (MPO-safe, zero DLL injection)",
                        value=bool(getattr(s, "overlay_enabled", False)),
                    ).props("dense").classes("text-xs ll-text")

                    ov_power_btn = ui.button(
                        "Stop" if getattr(s, "overlay_enabled", False) else "Start",
                        icon="power_settings_new",
                        color=None,
                    ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5 shrink-0").tooltip(
                        "Start or stop the native overlay module & passive PresentMon feed (same as global hotkey)"
                    )

                    def _sync_ov_dlg_controls() -> None:
                        st_live = manager.overlay_status()
                        if not ov_enabled_chk.is_deleted:
                            ov_enabled_chk.set_value(bool(manager.settings.overlay_enabled))
                        if not ov_power_btn.is_deleted:
                            ov_power_btn.set_text("Stop" if manager.settings.overlay_enabled else "Start")
                        if not ov_status_badge.is_deleted:
                            b_txt, b_cls = _resolve_ov_badge(st_live)
                            ov_status_badge.set_text(b_txt)
                            ov_status_badge.classes(replace=f"ll-badge {b_cls} text-[0.66rem]")

                    def _do_toggle_ov_module() -> None:
                        manager.toggle_overlay_module()
                        _sync_ov_dlg_controls()
                        on_saved()

                    ov_power_btn.on_click(_do_toggle_ov_module)

                ov_monitors = list_overlay_monitors()
                ov_mon_opts = {int(m["index"]): format_monitor_option_label(m) for m in ov_monitors}
                cur_mon = int(getattr(s, "overlay_monitor_index", 0))
                if cur_mon not in ov_mon_opts:
                    ov_mon_opts[cur_mon] = f"#{cur_mon}: Display {cur_mon + 1}"

                cur_scale = clamp_overlay_scale(getattr(s, "overlay_scale", 1.15))
                ov_scale_opts = dict(OVERLAY_SCALE_OPTIONS)
                if cur_scale not in ov_scale_opts:
                    ov_scale_opts[cur_scale] = f"{cur_scale:g}x"

                with ui.grid(columns=3).classes("w-full gap-2.5"):
                    ov_mon_sel = ui.select(
                        ov_mon_opts,
                        value=cur_mon,
                        label="Monitor",
                    ).props("dense outlined options-dense")
                    ov_corner_sel = ui.select(
                        OVERLAY_CORNER_OPTIONS,
                        value=normalize_overlay_corner(getattr(s, "overlay_corner", "tl")),
                        label="Corner",
                    ).props("dense outlined options-dense")
                    ov_scale_sel = ui.select(
                        ov_scale_opts,
                        value=cur_scale,
                        label="UI Scale",
                    ).props("dense outlined options-dense")

                with ui.grid(columns=2).classes("w-full gap-2.5"):
                    ov_vis_sel = ui.select(
                        OVERLAY_VISIBILITY_OPTIONS,
                        value=normalize_overlay_visibility_mode(getattr(s, "overlay_visibility_mode", "auto")),
                        label="Visibility Mode",
                    ).props("dense outlined options-dense")
                    ov_cap_sel = ui.select(
                        OVERLAY_CAPTURE_BEHAVIOR_OPTIONS,
                        value=normalize_overlay_capture_behavior(getattr(s, "overlay_capture_behavior", "auto_cloak")),
                        label="During Capture",
                    ).props("dense outlined options-dense")

                cur_graph_hz = clamp_overlay_graph_hz(getattr(s, "overlay_graph_hz", DEFAULT_GRAPH_REFRESH_HZ))
                with ui.column().classes("w-full gap-1"):
                    with ui.row().classes("w-full items-center justify-between gap-2"):
                        ui.label("Graph Update Rate").classes("text-xs ll-text")
                        ov_hz_val_lbl = ui.label(f"{cur_graph_hz} Hz").classes(
                            "ll-badge ll-badge-info ll-num text-[0.6875rem]"
                        )
                    ov_hz_slider = ui.slider(
                        min=MIN_GRAPH_REFRESH_HZ,
                        max=MAX_GRAPH_REFRESH_HZ,
                        step=1,
                        value=cur_graph_hz,
                        on_change=lambda e: ov_hz_val_lbl.set_text(f"{clamp_overlay_graph_hz(e.value)} Hz"),
                    ).props("dense color=primary").classes("w-full")
                    with ui.row().classes("w-full items-center justify-between text-[0.65rem] ll-text-subtle ll-num"):
                        ui.label(f"{MIN_GRAPH_REFRESH_HZ} Hz (lowest overhead)")
                        ui.label(f"{MAX_GRAPH_REFRESH_HZ} Hz (smoothest scroll)")

                ov_hk_in = _render_hotkey_recorder(
                    manager,
                    label="Global Overlay On/Off Hotkey (blank = disabled)",
                    initial_value=str(getattr(s, "overlay_toggle_hotkey", "") or ""),
                    pause_reason="hotkey_record_overlay",
                    placeholder_empty="None (disabled)",
                    manual_placeholder="e.g. Ctrl+Shift+O",
                )
                ui.label(
                    "Auto hides the HUD via DWMWA_CLOAK on the desktop and reveals it for focused 3D apps or armed cases. "
                    "Hotkey starts/stops the overlay module without changing settings."
                ).classes("text-[0.6875rem] ll-text-subtle")

        def _cleanup_recorders() -> None:
            hk_combo_in.cancel()
            ov_hk_in.cancel()
            manager.resume_bridge_hotkey("settings_edit")

        def _close_dlg() -> None:
            _cleanup_recorders()
            dlg.close()

        dlg.on("hide", lambda: _cleanup_recorders())

        def save() -> None:
            raw_combo = (hk_combo_in.value or "").strip()
            eff_hk_enabled = bool(hk_enabled_chk.value)
            eff_bridge_hk_enabled = bool(bridge_hk_en_chk.value)
            if not raw_combo:
                # Cleared hotkey disables global/companion hotkey triggering cleanly
                eff_hk_enabled = False
                eff_bridge_hk_enabled = False
                combo = ""
            else:
                combo = raw_combo
                try:
                    parse_hotkey(combo)
                except ValueError as exc:
                    ui.notify(str(exc), type="warning")
                    return

            raw_hw_url = (hw_ctrls["url_in"].value or "").strip() or DEFAULT_HWINFO_BASE_URL
            try:
                norm_hw_url = normalize_base_url(raw_hw_url)
            except ValueError as exc:
                ui.notify(str(exc), type="warning")
                return

            ov_hk_val = (ov_hk_in.value or "").strip()
            if ov_hk_val:
                try:
                    parse_hotkey(ov_hk_val)
                except ValueError as exc:
                    ui.notify(f"Invalid Overlay Hotkey: {exc}", type="warning")
                    return

            _cleanup_recorders()
            manager.patch_settings(
                osltt_dir=(osltt_in.value or "").strip(),
                presentmon_dir=(pm_in.value or "").strip(),
                capframex_dir=(cfx_in.value or "").strip(),
                direct_csv_backup_dir=(backup_in.value or "").strip(),
                pair_window_s=max(0, int(pair_in.value or 0)),
                auto_watch_on_arm=bool(auto_chk.value),
                hotkey_enabled=eff_hk_enabled,
                hotkey_combo=combo,
                hotkey_mode=str(hk_mode_sel.value or "START_ONLY"),
                presentmon_bridge_path=(bridge_in.value or "").strip(),
                bridge_audio_cues=bool(bridge_audio_chk.value),
                bridge_poll_ms=max(50, min(5000, int(bridge_poll_in.value or 250))),
                bridge_auto_stop_idle_ms=max(0, int(bridge_idle_in.value or 0)),
                bridge_hotkey_enabled=eff_bridge_hk_enabled,
                bridge_hotkey_combo="",
                bridge_capture_duration_s=max(0, min(600, int(bridge_dur_in.value if bridge_dur_in.value not in (None, "") else 20))),
                bridge_hotkey_delay_s=max(0, min(15, int(bridge_delay_in.value if bridge_delay_in.value not in (None, "") else 0))),
                bridge_block_duplicate_pid=bool(bridge_dup_blk_chk.value),
                sc_telemetry_enabled=bool(sc_enabled_chk.value),
                sc_telemetry_auto_star_citizen_only=bool(sc_auto_chk.value),
                sc_telemetry_endpoint=(sc_ep_in.value or "").strip() or DEFAULT_SC_ENDPOINT,
                sc_telemetry_passphrase=str(sc_pw_in.value or ""),
                hwinfo_enabled=bool(hw_ctrls["enabled_chk"].value),
                hwinfo_base_url=norm_hw_url,
                hwinfo_poll_interval_ms=max(
                    200,
                    min(5000, int(hw_ctrls["poll_sel"].value or DEFAULT_HWINFO_POLL_MS)),
                ),
                hwinfo_verify_tls=bool(hw_ctrls["tls_chk"].value),
                overlay_enabled=bool(ov_enabled_chk.value),
                overlay_monitor_index=max(0, int(ov_mon_sel.value if ov_mon_sel.value is not None else 0)),
                overlay_corner=normalize_overlay_corner(ov_corner_sel.value),
                overlay_scale=clamp_overlay_scale(ov_scale_sel.value),
                overlay_visibility_mode=normalize_overlay_visibility_mode(ov_vis_sel.value),
                overlay_capture_behavior=normalize_overlay_capture_behavior(ov_cap_sel.value),
                overlay_graph_hz=clamp_overlay_graph_hz(ov_hz_slider.value),
                overlay_toggle_hotkey=ov_hk_val,
            )
            ui.notify("Capture & bridge settings saved", type="positive")
            dlg.close()
            on_saved()

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
            ui.button("Cancel", on_click=_close_dlg).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button("Save Settings", on_click=save).props("dense no-caps").classes("ll-btn-primary px-3.5")

    dlg.open()


open_capture_settings_dialog = open_watcher_settings_dialog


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
        async def _connect_with(fn: Callable[[], dict[str, Any]]) -> None:
            client = current_client()
            try:
                info = await run.io_bound(fn)
                deck_state["selected_port"] = info["port"]
                safe_notify(
                    f"Connected to {info['board_name']} on {info['port']} (FW {info['firmware_version']})",
                    client=client,
                    type="positive",
                )
            except Exception as exc:
                safe_notify(str(exc), client=client, type="negative")
            refresh_deck()

        async def do_connect() -> None:
            if not deck_state["selected_port"]:
                ui.notify("Select a COM port first (or click Auto-Connect).", type="warning")
                return
            await _connect_with(lambda: manager.osltt.connect(deck_state["selected_port"]))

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
                "ll-num text-[0.6875rem] ll-text-positive truncate"
            )

            def do_disconnect() -> None:
                manager.osltt.disconnect()
                ui.notify("Disconnected OSLTT", type="info")
                refresh_deck()

            ui.button("Disconnect", on_click=do_disconnect).props("flat dense no-caps").classes(
                "ll-btn-danger-ghost text-[0.6875rem] px-2 shrink-0"
            )


def _render_hw_controls_section(
    manager: CaptureManager,
    deck_state: dict[str, Any],
    snap: LiveSessionSnapshot,
    armed_tc: dict[str, Any] | None,
    refresh_deck: Callable[[], None],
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
            cfg = _build_osltt_config(deck_state)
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
                # When PresentMon Bridge backend is active and not already running, arm it in lock-on standby
                # (locks onto fullscreen swapchain & beeps, but waits for OSLTT Shot #1 before recording CSV rows).
                if manager.settings.capture_source in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION"):
                    target_proc = (deck_state.get("bridge_process") or "").strip()
                    req_fs = bool(deck_state.get("bridge_require_fullscreen"))
                    manager.configure_bridge_target(target_proc, require_fullscreen=req_fs)
                    if not manager.bridge.is_active() and target_proc:
                        try:
                            manager.start_bridge(
                                manager.armed_case_id,
                                target_proc,
                                require_fullscreen=req_fs,
                                wait_for_start=True,
                            )
                        except Exception as b_exc:
                            ui.notify(f"OSLTT armed, but PresentMon Bridge did not start: {b_exc}", type="warning")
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
            refresh_deck(force_body=True)

        def do_abort() -> None:
            manager.osltt.stop_run(save=False)
            if manager.bridge.is_active():
                manager.stop_bridge(ingest=False)
            ui.notify("OSLTT run aborted", type="info")
            refresh_deck(force_body=True)

        with ui.row().classes("w-full gap-1.5 flex-nowrap"):
            ui.button("Stop & Save", icon="stop", color=None, on_click=do_stop_save).props("dense no-caps").classes(
                "ll-btn-primary text-xs flex-1"
            )
            ui.button("Abort", icon="close", on_click=do_abort).props("flat dense no-caps").classes(
                "ll-btn-danger-ghost text-xs px-2.5"
            )


def _render_activity_log(entries: list[dict[str, str]]) -> None:
    if not entries:
        ui.label("No ingest activity yet.").classes("text-[0.6875rem] ll-text-subtle")
        return
    with ui.column().classes(
        "w-full ll-surface-inset ll-border px-2.5 py-2 gap-0.5 max-h-40 overflow-y-auto ll-num text-[0.6875rem]"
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
    on_arm_changed: Callable[[int | None, int | None], None] | None = None,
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
            "bridge_process": "",
            "bridge_require_fullscreen": False,
            "bridge_inspect_text": "",
            "ac_reset_ls": False,
            "osltt_expanded": None,  # None -> auto-collapse when disconnected + Bridge hotkey active
        },
    )
    deck_state.setdefault("ac_reset_ls", False)
    deck_state.setdefault("osltt_expanded", None)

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
            inferred_proc = infer_target_process_from_case(tc)
            is_ls = is_lossless_scaling_process(inferred_proc)
            deck_state["bridge_process"] = inferred_proc
            deck_state["bridge_require_fullscreen"] = is_ls
            deck_state["ac_reset_ls"] = is_ls
            manager.configure_bridge_target(
                inferred_proc,
                require_fullscreen=is_ls,
            )
        return tc

    last_body_sig: dict[str, Any] = {"sig": None}

    def _current_drawer_body_sig() -> tuple[Any, ...]:
        snap = manager.osltt.snapshot()
        b_snap = manager.bridge.snapshot()
        ac_snap = manager.auto_converge.snapshot()
        hk_st = manager.bridge_hotkey_status()
        st_snap = manager.standalone_bridge_snapshot()
        ov_st = manager.overlay_status()
        src_health = manager.all_source_health()
        health_sig = tuple(
            (k, src_health[k].state, src_health[k].detail)
            for k in sorted(src_health)
        )
        s = manager.settings
        return (
            bool(snap.connected),
            snap.state,
            snap.port,
            snap.board_name,
            snap.firmware_version,
            manager.armed_case_id,
            s.capture_source,
            manager.is_watching(),
            manager.bridge.is_active(),
            bool(st_snap.active),
            st_snap.phase,
            b_snap.stop_reason if b_snap.state == "IDLE" else None,
            bool(ac_snap.running),
            deck_state.get("bridge_process") or "",
            bool(deck_state.get("bridge_require_fullscreen")),
            deck_state.get("bridge_inspect_text") or "",
            deck_state.get("osltt_expanded"),
            s.hotkey_enabled,
            s.hotkey_combo,
            s.hotkey_mode,
            s.bridge_hotkey_enabled,
            s.effective_bridge_hotkey_combo(),
            s.bridge_capture_duration_s,
            s.bridge_hotkey_delay_s,
            hk_st.backend_mode,
            hk_st.paused,
            s.pair_window_s,
            s.osltt_dir,
            s.presentmon_dir,
            s.capframex_dir,
            s.hwinfo_enabled,
            s.hwinfo_base_url,
            len(s.hwinfo_selected_sensor_ids or ()),
            s.overlay_enabled,
            s.overlay_monitor_index,
            s.overlay_corner,
            s.overlay_scale,
            s.overlay_visibility_mode,
            s.overlay_capture_behavior,
            s.overlay_graph_hz,
            ov_st.running,
            ov_st.visible,
            ov_st.cloaked,
            ov_st.hud_mode,
            ov_st.active_app,
            health_sig,
        )

    def _refresh_all_capture(*, force_body: bool = False) -> None:
        cur_sig = _current_drawer_body_sig()
        safe_header_button()
        if force_body or last_body_sig["sig"] != cur_sig:
            safe_drawer_body()
        else:
            safe_live_progress()
            safe_bridge_action()
            safe_activity_log()
        on_status_refresh()

    def smart_arm_case(tc_id: int | None) -> None:
        prev_armed = manager.armed_case_id
        if tc_id is None:
            manager.arm_case(None)
            deck_state["last_synced_case_id"] = None
            ui.notify("Disarmed live capture target", type="info")
        else:
            manager.arm_case(tc_id)
            snap = manager.osltt.snapshot()
            hk_st = manager.bridge_hotkey_status()
            bridge_ready = (
                manager.settings.capture_source == "PRESENTMON_BRIDGE"
                and manager.settings.bridge_hotkey_enabled
                and hk_st.active
            )
            if snap.connected:
                ui.notify(f"Armed Case #{tc_id} for Live Capture", type="positive")
            elif bridge_ready:
                ui.notify(
                    f"Armed Case #{tc_id} — press {hk_st.combo} in-game to record PresentMon Bridge",
                    type="positive",
                )
            else:
                on_set_drawer(True)
                ui.notify(
                    f"Armed Case #{tc_id} — configure PresentMon Bridge or connect OSLTT in Live Capture",
                    type="positive",
                )
        _refresh_all_capture(force_body=True)
        if on_arm_changed is not None:
            on_arm_changed(prev_armed, manager.armed_case_id)
        else:
            on_workspace_refresh()

    def smart_arm_project_root(project_id: int | None, project_name: str = "") -> None:
        prev_armed = manager.armed_case_id
        if project_id is None:
            manager.disarm()
            deck_state["last_synced_case_id"] = None
            ui.notify("Disarmed Quick-Capture target", type="info")
        else:
            manager.arm_project_root(int(project_id), str(project_name or ""))
            deck_state["last_synced_case_id"] = None
            hk_st = manager.bridge_hotkey_status()
            if hk_st.active:
                ui.notify(
                    f"Quick Armed '{project_name or f'Project #{project_id}'}' — press {hk_st.combo} in any 3D app",
                    type="positive",
                )
            else:
                ui.notify(
                    f"Quick Armed '{project_name or f'Project #{project_id}'}' — focus a 3D app and press capture hotkey",
                    type="positive",
                )
        _refresh_all_capture(force_body=True)
        if on_arm_changed is not None:
            on_arm_changed(prev_armed, manager.armed_case_id)
        else:
            on_workspace_refresh()

    @ui.refreshable
    def header_button() -> None:
        armed_tc = _sync_defaults_from_armed_case()
        arm_t = manager.arm_target
        quick_armed_proj = arm_t if (arm_t and arm_t.get("kind") == "project_root") else None
        snap = manager.osltt.snapshot()
        b_snap = manager.bridge.snapshot()
        ac_snap = manager.auto_converge.snapshot()
        st_snap = manager.standalone_bridge_snapshot()
        watching = manager.is_watching()
        drawer_open = bool(ui_state.get("capture_drawer_open", False))

        dot_color, label_txt = resolve_capture_header_status(
            snap,
            armed_tc=armed_tc,
            quick_armed_project=quick_armed_proj,
            watching=watching,
            bridge_snap=b_snap,
            ac_snap=ac_snap,
            standalone_snap=st_snap,
            capture_source=manager.settings.capture_source,
        )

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
        b_snap = manager.bridge.snapshot()
        ac_snap = manager.auto_converge.snapshot()

        # Live Auto-Converge status strip
        if ac_snap.running or (ac_snap.state == "FINISHED" and ac_snap.halt_reason):
            ac_state_labels = {
                "CHECKING_PRECISION": "Checking Precision",
                "ARMING_BRIDGE": "Arming Bridge",
                "TOGGLING_LS_ON": "Toggling LS On",
                "WAITING_LOCK": "Waiting for Lock",
                "TRIGGERING_OSLTT": "Waiting for OSLTT button...",
                "RECORDING": "Recording Burst",
                "INGESTING": "Flushing & Ingesting",
                "COOLDOWN": "Phase-Reset Cooldown",
                "FINISHED": "Finished",
            }
            if ac_snap.running:
                run_disp = min(ac_snap.completed_runs + 1, ac_snap.max_runs)
                ci_txt = f"±{ac_snap.current_moe_ms:.2f} ms" if ac_snap.current_moe_ms is not None else "n/a"
                st_txt = ac_state_labels.get(ac_snap.state, ac_snap.state)
                c_cls = "ll-callout-ok" if ac_snap.state == "TRIGGERING_OSLTT" else "ll-callout-info"
                t_cls = "ll-text-positive" if ac_snap.state == "TRIGGERING_OSLTT" else "ll-text-info"
                with ui.column().classes(f"w-full ll-callout {c_cls} gap-1"):
                    ui.label(
                        f"Auto-Converge: Run {run_disp}/{ac_snap.max_runs} · CI {ci_txt} (target ±{ac_snap.target_precision_ms:g} ms)"
                    ).classes(f"text-xs font-semibold ll-num {t_cls}")
                    ui.label(f"State: {st_txt}").classes("text-[0.6875rem] ll-text")
                    if ac_snap.message:
                        ui.label(ac_snap.message).classes("text-[0.6875rem] ll-text-muted break-words")
            else:
                reason = ac_snap.halt_reason or "stopped"
                if reason == "converged":
                    c_cls, t_cls = "ll-callout-ok", "ll-text-positive"
                elif reason in ("systemic_drift", "lock_timeout", "bridge_error", "osltt_error", "ingest_timeout"):
                    c_cls, t_cls = "ll-callout-warn", "ll-text-warning"
                else:
                    c_cls, t_cls = "ll-callout-info", "ll-text-muted"
                with ui.column().classes(f"w-full ll-callout {c_cls} gap-0.5"):
                    ui.label(f"Auto-Converge: {reason.replace('_', ' ').title()}").classes(f"text-xs font-semibold {t_cls}")
                    if ac_snap.message:
                        ui.label(ac_snap.message).classes("text-[0.6875rem] ll-text-muted break-words")

        if snap.connected or snap.last_error:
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
                    if snap.state == "ARMED":
                        if manager.settings.capture_source in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION"):
                            b_proc = (deck_state.get("bridge_process") or b_snap.process_name or "target").strip()
                            ui.label(f"Bridge ({b_proc}) records from Shot #1 → Finish").classes(
                                "text-[0.6875rem] ll-text-muted ll-num"
                            )
                        elif manager.settings.hotkey_enabled and manager.settings.hotkey_combo:
                            ui.label(f"Auto-triggers {manager.settings.hotkey_combo} on Shot #1").classes(
                                "text-[0.6875rem] ll-text-muted ll-num"
                            )
                    if st and last_ms is not None:
                        ui.label(
                            f"Last {fmt(last_ms)} · Med {fmt(st['median'])} · GM {fmt(st['geomean'])} · SD ±{fmt(st['stddev'])} ms"
                            + (f" · {snap.failed_shots} missed" if snap.failed_shots else "")
                        ).classes("ll-num text-[0.6875rem] ll-text")
                    ui.linear_progress(value=frac, show_value=False).props("color=positive").classes("w-full")
            elif snap.last_error and (
                snap.connected or manager.settings.capture_source == "OSLTT_COMPANION"
            ):
                with ui.row().classes("w-full items-start gap-2 ll-callout ll-callout-err text-xs"):
                    ui.icon("error_outline", size="15px").classes("ll-text-danger shrink-0 mt-0.5")
                    ui.label(f"OSLTT Error: {snap.last_error}").classes("ll-text-danger break-words")

        # Live PresentMon Bridge status strip (updates on 1s recording heartbeats + standalone timer ticks)
        st_snap = manager.standalone_bridge_snapshot()
        if st_snap.active and st_snap.phase == "COUNTDOWN":
            with ui.column().classes("w-full ll-callout ll-callout-warn gap-1"):
                ui.label(f"BRIDGE COUNTDOWN · {st_snap.countdown_remaining_s:.1f}s").classes(
                    "font-semibold ll-num text-xs ll-text-warning"
                )
                ui.label("Press hotkey or Cancel to abort before recording begins.").classes(
                    "text-[0.6875rem] ll-text-muted"
                )
        elif b_snap.state != "IDLE":
            if b_snap.state == "ERROR":
                with ui.row().classes("w-full items-start gap-2 ll-callout ll-callout-err text-xs"):
                    ui.icon("error_outline", size="15px").classes("ll-text-danger shrink-0 mt-0.5")
                    ui.label(f"Bridge Error: {b_snap.last_error or 'unknown'}").classes("ll-text-danger break-words")
            else:
                is_ready_or_rec = b_snap.state in ("LOCKED", "RECORDING")
                callout_cls = "ll-callout-ok" if is_ready_or_rec else "ll-callout-warn"
                timer_suffix = ""
                if b_snap.state == "RECORDING" and st_snap.active and st_snap.phase == "RECORDING":
                    if st_snap.duration_s > 0.0:
                        timer_suffix = f" ({st_snap.elapsed_s:.1f}s / {st_snap.duration_s:g}s)"
                    else:
                        timer_suffix = f" ({st_snap.elapsed_s:.1f}s)"
                state_lbl = {
                    "STARTING": "BRIDGE STARTING",
                    "WAITING_PROCESS": f"WAITING PROCESS ({b_snap.process_name})",
                    "WAITING_FRAMES": f"WAITING FRAMES (PID {b_snap.pid or '?'})",
                    "LOCKED": "LOCKED · Ready for OSLTT button",
                    "RECORDING": f"RECORDING · {b_snap.frames:,} frames{timer_suffix}",
                    "STOPPING": "FLUSHING & STOPPING",
                }.get(b_snap.state, b_snap.state)
                with ui.column().classes(f"w-full ll-callout {callout_cls} gap-1"):
                    with ui.row().classes("w-full items-center justify-between gap-1 text-xs"):
                        ui.label(state_lbl).classes(
                            f"font-semibold ll-num {'ll-text-positive' if is_ready_or_rec else 'll-text-warning'}"
                        )
                    if b_snap.lock_fps:
                        ft_ms = 1000.0 / float(b_snap.lock_fps) if float(b_snap.lock_fps) > 0 else 0.0
                        ui.label(f"{b_snap.lock_fps:.0f} FPS · {ft_ms:.1f} ms").classes("ll-num text-[0.6875rem] ll-text-muted")
                    meta_bits: list[str] = []
                    if b_snap.pid:
                        meta_bits.append(f"PID {b_snap.pid}")
                    if b_snap.swapchain:
                        meta_bits.append(f"SC {b_snap.swapchain[-8:]}")
                    if b_snap.fullscreen_window:
                        meta_bits.append(f"{b_snap.fullscreen_window['w']}×{b_snap.fullscreen_window['h']}")
                    if meta_bits:
                        ui.label(" · ".join(meta_bits)).classes("ll-num text-[0.6875rem] ll-text-muted")
                    tele_bits: list[str] = []
                    if b_snap.gpu_power_w is not None:
                        tele_bits.append(f"{b_snap.gpu_power_w:.0f}W")
                    if b_snap.gpu_load_pct is not None:
                        tele_bits.append(f"GPU {b_snap.gpu_load_pct:.0f}%")
                    if b_snap.gpu_temp_c is not None:
                        tele_bits.append(f"{b_snap.gpu_temp_c:.0f}°C")
                    if b_snap.vram_used_mb is not None:
                        tele_bits.append(f"{b_snap.vram_used_mb / 1024.0:.1f} GB")
                    if tele_bits:
                        ui.label(" · ".join(tele_bits)).classes("ll-num text-[0.6875rem] ll-text")

    @ui.refreshable
    def bridge_action_bar() -> None:
        b_avail_now = manager.bridge_availability()
        b_active_now = manager.bridge.is_active()
        b_snap_now = manager.bridge.snapshot()
        st_now = manager.standalone_bridge_snapshot()

        if st_now.active and st_now.phase == "COUNTDOWN":
            def _cancel_cd() -> None:
                manager.cancel_standalone_countdown()
                _refresh_all_capture(force_body=True)

            ui.button(
                f"■ Cancel Countdown ({st_now.countdown_remaining_s:.1f}s)",
                color=None,
                on_click=_cancel_cd,
            ).props("dense no-caps").classes("ll-btn-warn ll-num text-xs w-full")
        elif not b_active_now:
            async def _do_start_bridge() -> None:
                proc_name = (deck_state.get("bridge_process") or "").strip()
                if not proc_name:
                    ui.notify("Enter or pick a target process (.exe) first.", type="warning")
                    return
                if manager.armed_case_id is None:
                    ui.notify("Arm a Test Case in Workbench first.", type="warning")
                    return
                client = current_client()
                try:
                    await run.io_bound(
                        lambda: manager.start_standalone_bridge(
                            manager.armed_case_id,
                            process_name=proc_name,
                            require_fullscreen=bool(deck_state.get("bridge_require_fullscreen")),
                            triggered_by="button",
                        )
                    )
                    safe_notify(f"PresentMon Bridge started for {proc_name}", client=client, type="positive")
                except Exception as exc:
                    safe_notify(f"Failed starting PresentMon Bridge: {exc}", client=client, type="negative")
                _refresh_all_capture(force_body=True)

            start_b_btn = ui.button(
                "Start Bridge Capture",
                icon="play_circle",
                color=None,
                on_click=_do_start_bridge,
            ).props("dense no-caps").classes("ll-btn-secondary text-xs w-full")
            if not b_avail_now["available"] or manager.armed_case_id is None:
                start_b_btn.disable()
        else:
            async def _do_stop_bridge(ingest: bool) -> None:
                client = current_client()
                try:
                    await run.io_bound(lambda: manager.stop_bridge(ingest=ingest))
                except Exception as exc:
                    safe_notify(f"Failed stopping PresentMon Bridge: {exc}", client=client, type="negative")
                _refresh_all_capture(force_body=True)

            if st_now.active and st_now.phase == "RECORDING":
                if st_now.duration_s > 0.0:
                    stop_lbl = f"■ Stop Bridge Capture ({st_now.elapsed_s:.1f}s / {st_now.duration_s:g}s)"
                else:
                    stop_lbl = f"■ Stop Bridge Capture ({st_now.elapsed_s:.1f}s)"
            elif b_snap_now.state == "RECORDING":
                stop_lbl = f"■ Stop Bridge Capture ({b_snap_now.frames:,}f)"
            else:
                stop_lbl = "■ Stop & Ingest"

            with ui.row().classes("w-full gap-1.5 flex-nowrap"):
                ui.button(
                    stop_lbl,
                    color=None,
                    on_click=lambda: _do_stop_bridge(True),
                ).props("dense no-caps").classes("ll-btn-danger ll-num text-xs flex-1")
                ui.button(
                    "Abort",
                    icon="close",
                    on_click=lambda: _do_stop_bridge(False),
                ).props("flat dense no-caps").classes("ll-btn-danger-ghost text-xs px-2.5 shrink-0")

    @ui.refreshable
    def activity_log_section() -> None:
        log_entries = manager.activity_log()
        with ui.column().classes("w-full pt-2.5 ll-divider-t gap-1.5"):
            ui.label(f"Recent Ingest Log ({len(log_entries)})").classes("ll-section-label")
            _render_activity_log(log_entries)

    @ui.refreshable
    def drawer_body() -> None:
        armed_tc = _sync_defaults_from_armed_case()
        last_body_sig["sig"] = _current_drawer_body_sig()
        snap = manager.osltt.snapshot()
        watching = manager.is_watching()
        s = manager.settings

        # Drawer Header
        cur_source = s.capture_source if s.capture_source in CAPTURE_SOURCE_OPTIONS else "PRESENTMON_BRIDGE"
        b_snap_hdr = manager.bridge.snapshot()
        with ui.row().classes("w-full items-center justify-between px-3 py-2 ll-border-b shrink-0"):
            with ui.row().classes("items-center gap-2"):
                ui.label("Live Capture").classes("text-[0.8125rem] font-semibold ll-text")
                if cur_source == "PRESENTMON_BRIDGE":
                    if b_snap_hdr.state in ("LOCKED", "RECORDING"):
                        ui.label(b_snap_hdr.state).classes("ll-badge ll-badge-ok ll-num")
                    elif b_snap_hdr.state in ("STARTING", "WAITING_PROCESS", "WAITING_FRAMES"):
                        ui.label("WAITING").classes("ll-badge ll-badge-warn ll-num")
                    else:
                        ui.label("BRIDGE").classes("ll-badge ll-badge-info ll-num")
                elif cur_source == "WATCH_FOLDERS":
                    ui.label("WATCHING" if watching else "STANDBY").classes(
                        f"ll-badge ll-num {'ll-badge-ok' if watching else 'll-badge-neutral'}"
                    )
                elif snap.connected:
                    badge_cls = "ll-badge-warn" if snap.state in ("ARMED", "RUNNING") else "ll-badge-ok"
                    ui.label(snap.state).classes(f"ll-badge ll-num {badge_cls}")
                else:
                    ui.label("STANDBY").classes("ll-badge ll-badge-neutral ll-num")

            with ui.row().classes("items-center gap-0.5"):
                ui.button(
                    icon="settings",
                    on_click=lambda: open_watcher_settings_dialog(
                        manager, lambda: (_refresh_all_capture(), on_workspace_refresh())
                    ),
                ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip(
                    "Configure Watch Folders, Hotkey, Bridge & Star Citizen Telemetry"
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
                            ).classes("ll-btn-ghost text-[0.6875rem] px-1.5")
                    ui.label(f"{armed_tc['tested_app']} · {fg_title(armed_tc)}").classes("text-xs font-medium ll-text")
                    if armed_tc.get("component_profiles_summary"):
                        ui.label(f"Profiles: {armed_tc['component_profiles_summary']}").classes("text-[0.6875rem] ll-num ll-text-muted")
                    if stim_txt:
                        ui.label(f"Stimulus: {stim_txt}").classes("text-[0.6875rem] ll-text-muted")

                    tv = manager.armed_tuning_verification()
                    if isinstance(tv, dict) and tv.get("case_id") == armed_tc["id"]:
                        tv_status = str(tv.get("status") or "")
                        tv_sum = str(tv.get("summary") or "")
                        chips = [str(c) for c in (tv.get("domain_chips") or []) if str(c).strip()]
                        chips_txt = " · ".join(chips)
                        if tv_status == "mismatch":
                            with ui.row().classes(
                                "w-full items-start justify-between gap-1.5 ll-callout ll-callout-warn py-1.5 px-2 mt-1 flex-nowrap"
                            ):
                                with ui.column().classes("gap-0.5 min-w-0 flex-1"):
                                    with ui.row().classes("items-center gap-1 flex-wrap"):
                                        ui.icon("warning_amber", size="14px").classes("ll-text-warning shrink-0")
                                        ui.label(chips_txt or "PROFILE MISMATCH").classes(
                                            "text-[0.6875rem] font-semibold ll-text-warning tracking-wide"
                                        )
                                    ui.label(tv_sum).classes("text-[0.6875rem] ll-num ll-text break-words")
                                ui.button(
                                    icon="refresh",
                                    color=None,
                                    on_click=lambda cid=armed_tc["id"]: (
                                        manager.verify_armed_tuning(cid),
                                        _refresh_all_capture(force_body=True),
                                    ),
                                ).props("flat round dense size=xs").classes("ll-btn-ghost shrink-0").tooltip(
                                    "Re-check live SMBIOS + HWiNFO64 against linked component profiles"
                                )
                        elif tv_status == "match":
                            with ui.row().classes("items-center gap-1 pt-0.5 flex-wrap").tooltip(tv_sum):
                                ui.icon("verified", size="13px").classes("ll-text-positive shrink-0")
                                ui.label(chips_txt or "Profiles verified").classes("text-[0.6875rem] font-medium ll-text-positive ll-num")
                        elif tv_status in ("partial", "unverifiable"):
                            lbl_t = chips_txt or ("Partial check (HWiNFO offline)" if tv_status == "partial" else "Profiles unverifiable")
                            with ui.row().classes("items-center gap-1 pt-0.5 flex-wrap").tooltip(tv_sum):
                                ui.icon("info_outline", size="13px").classes("ll-text-subtle shrink-0")
                                ui.label(lbl_t).classes("text-[0.6875rem] ll-text-subtle ll-num")
            else:
                arm_t_now = manager.arm_target
                if arm_t_now and arm_t_now.get("kind") == "project_root":
                    qp_name = str(arm_t_now.get("project_name") or f"Project #{arm_t_now.get('project_id')}")
                    with ui.column().classes("w-full ll-callout gap-1").style(
                        "border-left: 3px solid #22D3EE; background: rgba(6, 182, 212, 0.08);"
                    ):
                        with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                            with ui.row().classes("items-center gap-1.5 min-w-0 flex-nowrap"):
                                ui.icon("bolt", size="14px").style("color: #22D3EE;")
                                ui.label(f"QUICK ARMED · {qp_name}").classes(
                                    "text-xs font-semibold truncate"
                                ).style("color: #22D3EE;")
                            ui.button(
                                "Disarm",
                                color=None,
                                on_click=lambda: smart_arm_project_root(None, ""),
                            ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.66rem] px-1.5 shrink-0")
                        ui.label(
                            f"Press {manager.settings.effective_bridge_hotkey_combo()} in any 3D app to auto-create a new test case."
                        ).classes("text-[0.6875rem] ll-text-muted leading-snug")
                else:
                    with ui.column().classes("w-full ll-callout gap-0.5"):
                        ui.label("No Capture Target Armed").classes("text-xs font-medium ll-text-muted")
                        ui.label("Arm a Test Case or the Project Root Node in Workbench to bind live captures.").classes(
                            "text-[0.6875rem] ll-text-subtle"
                        )

            # 2. Live Progress Strip
            live_progress_strip()

            # 3. Top-Level Modular Capture Source Selector (3 Equal Peers)
            b_snap = manager.bridge.snapshot()
            b_avail = manager.bridge_availability()

            def _set_capture_source(new_src: str) -> None:
                if manager.settings.capture_source == new_src:
                    return
                ui_state["manual_capture_source_override"] = new_src
                # Reset manual collapse state so OSLTT opens cleanly in OSLTT_COMPANION and collapses in Bridge mode
                deck_state["osltt_expanded"] = None
                manager.patch_settings(capture_source=new_src)
                _refresh_all_capture(force_body=True)

            with ui.column().classes("w-full pt-2.5 ll-divider-t gap-2"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Capture Source").classes("ll-section-label")
                    ui.button(
                        "Configure",
                        on_click=lambda: open_watcher_settings_dialog(
                            manager, lambda: (_refresh_all_capture(), on_workspace_refresh())
                        ),
                    ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.6875rem] px-1.5")

                with ui.column().classes("w-full gap-1"):
                    for src_key in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION", "WATCH_FOLDERS"):
                        src_title, src_icon, src_desc = CAPTURE_SOURCE_DESCRIPTIONS[src_key]
                        active = cur_source == src_key
                        row_cls = (
                            "w-full items-center gap-2.5 px-2.5 py-2 cursor-pointer select-none flex-nowrap "
                            + ("ll-panel" if active else "ll-surface-inset ll-border")
                        )
                        row_style = (
                            "border-radius: 2px; border-left: 3px solid var(--ll-accent);"
                            if active
                            else "border-radius: 2px; opacity: 0.85;"
                        )
                        with ui.row().classes(row_cls).style(row_style).on(
                            "click", lambda _e, k=src_key: _set_capture_source(k)
                        ):
                            ui.icon(src_icon, size="16px").classes(
                                ("ll-text-accent" if active else "ll-text-muted") + " shrink-0"
                            )
                            with ui.column().classes("min-w-0 flex-1 gap-0.5"):
                                ui.label(src_title).classes(
                                    "w-full text-xs font-semibold " + ("ll-text" if active else "ll-text-muted")
                                )
                                ui.label(src_desc).classes("w-full text-[0.65rem] ll-text-subtle leading-snug")
                            if active:
                                ui.label("Active").classes("ll-badge ll-badge-info text-[0.6rem] shrink-0")

            def _render_osltt_module(*, force_open: bool = False) -> None:
                default_osltt_open = force_open or (cur_source == "OSLTT_COMPANION")
                osltt_open = (
                    default_osltt_open
                    if deck_state.get("osltt_expanded") is None
                    else bool(deck_state["osltt_expanded"])
                )

                def _toggle_osltt_section() -> None:
                    deck_state["osltt_expanded"] = not osltt_open
                    _refresh_all_capture(force_body=True)

                with ui.column().classes("w-full pt-2.5 ll-divider-t gap-2"):
                    with ui.row().classes(
                        "w-full items-center justify-between gap-1 cursor-pointer select-none"
                    ).on("click", _toggle_osltt_section):
                        with ui.row().classes("items-center gap-1"):
                            ui.icon("expand_more" if osltt_open else "chevron_right", size="16px").classes("ll-text-muted")
                            ui.label(
                                "OSLTT 2.0 Hardware Serial"
                                if cur_source == "OSLTT_COMPANION"
                                else "OSLTT Hardware"
                            ).classes("ll-section-label")
                        if snap.connected:
                            ui.label(snap.port or "CONNECTED").classes("ll-badge ll-badge-ok ll-num text-[0.625rem]")
                        elif cur_source == "OSLTT_COMPANION":
                            ui.label("Standby").classes("ll-badge ll-badge-neutral text-[0.625rem]")
                        else:
                            ui.label("Optional Collapsed" if not osltt_open else "Optional").classes(
                                "ll-badge ll-badge-neutral text-[0.625rem]"
                            )

                    if osltt_open:
                        if not HAS_PYSERIAL:
                            with ui.row().classes("w-full items-start gap-2 ll-callout ll-callout-warn text-xs"):
                                ui.icon("warning_amber", size="15px").classes("ll-text-warning shrink-0 mt-0.5")
                                ui.label(
                                    "pyserial is not installed. Run `pip install pyserial` and restart Back Porch."
                                ).classes("ll-text")
                        else:
                            _render_hw_connection_section(manager, deck_state, snap, _refresh_all_capture)
                            _render_hw_controls_section(
                                manager, deck_state, snap, armed_tc, _refresh_all_capture
                            )

            def _render_bridge_module(*, companion_mode: bool = False) -> None:
                async def _run_quick_inspect() -> None:
                    client = current_client()
                    try:
                        info = await run.io_bound(inspect_bridge, s.presentmon_bridge_path)
                        deck_state["bridge_inspect_text"] = (
                            f"PM v{info.get('api_version', '?')} · {info.get('gpu', 'Unknown GPU')}"
                        )
                        safe_notify(
                            f"PresentMon Service OK ({deck_state['bridge_inspect_text']})",
                            client=client,
                            type="positive",
                        )
                    except Exception as exc:
                        deck_state["bridge_inspect_text"] = f"Inspect error: {exc}"
                        safe_notify(str(exc), client=client, type="negative")
                    _refresh_all_capture()

                with ui.column().classes("w-full pt-2.5 ll-divider-t gap-2"):
                    with ui.row().classes("w-full items-center justify-between gap-1"):
                        ui.label(
                            "Companion PresentMon Pairing (Optional)"
                            if companion_mode
                            else "PresentMon Bridge Controls"
                        ).classes("ll-section-label")
                        if not companion_mode:
                            eff_combo_badge = s.effective_bridge_hotkey_combo()
                            ui.label(eff_combo_badge).classes("ll-badge ll-badge-info ll-num text-[0.625rem]")

                    with ui.row().classes("w-full items-center justify-between gap-1 text-[0.6875rem]"):
                        with ui.row().classes("items-center gap-1.5 min-w-0 flex-1"):
                            dot_color = (
                                "var(--ll-warning)"
                                if (b_avail["available"] and b_avail.get("version_status") == "outdated")
                                else ("var(--ll-positive)" if b_avail["available"] else "var(--ll-danger)")
                            )
                            ui.element("span").classes("ll-dot").style(f"background-color: {dot_color};")
                            default_bridge_status = (
                                b_avail["reason"]
                                if b_avail.get("version_status") in ("matching", "outdated", "dev")
                                else "Bridge Ready (SDK)"
                            )
                            status_txt = (
                                deck_state.get("bridge_inspect_text") or default_bridge_status
                                if b_avail["available"]
                                else b_avail["reason"]
                            )
                            ui.label(status_txt).classes("ll-num ll-text-muted truncate").tooltip(
                                b_avail["exe_path"] or b_avail["reason"]
                            )
                        ui.button(
                            icon="troubleshoot",
                            on_click=_run_quick_inspect,
                        ).props("flat round dense size=xs").classes("ll-btn-ghost shrink-0").tooltip(
                            "Inspect PresentMon Service & GPU (--inspect)"
                        )

                    # Target process input + quick-fill presets
                    b_active = manager.bridge.is_active()

                    def _on_proc_change(e: Any) -> None:
                        val = (e.value or "").strip()
                        deck_state["bridge_process"] = val
                        if is_lossless_scaling_process(val):
                            deck_state["bridge_require_fullscreen"] = True
                            deck_state["ac_reset_ls"] = True
                        manager.configure_bridge_target(
                            val,
                            require_fullscreen=bool(deck_state.get("bridge_require_fullscreen")),
                        )

                    proc_in = ui.input(
                        "Target Process (.exe)",
                        value=deck_state.get("bridge_process") or "",
                        placeholder="e.g. Cyberpunk2077.exe or StarCitizen.exe",
                        on_change=_on_proc_change,
                    ).props("dense outlined").classes("w-full ll-num")
                    if b_active:
                        proc_in.disable()

                    preset_exes: list[str] = []
                    case_exe = str((armed_tc or {}).get("app_executable") or "").strip()
                    if case_exe:
                        preset_exes.append(case_exe)
                    if not any(e.lower() == "losslessscaling.exe" for e in preset_exes):
                        preset_exes.append("LosslessScaling.exe")

                    def _apply_preset(exe_name: str) -> None:
                        deck_state["bridge_process"] = exe_name
                        is_ls = is_lossless_scaling_process(exe_name)
                        deck_state["bridge_require_fullscreen"] = is_ls
                        deck_state["ac_reset_ls"] = is_ls
                        manager.configure_bridge_target(
                            exe_name,
                            require_fullscreen=is_ls,
                        )
                        _refresh_all_capture()

                    with ui.row().classes("w-full items-center gap-1 flex-wrap"):
                        ui.label("Target:").classes("text-[0.6875rem] ll-text-subtle")
                        for p_exe in preset_exes:
                            is_cur = (deck_state.get("bridge_process") or "").strip().lower() == p_exe.lower()
                            btn = ui.button(
                                p_exe,
                                color=None,
                                on_click=lambda pe=p_exe: _apply_preset(pe),
                            ).props("dense no-caps").classes(
                                ("ll-btn-primary" if is_cur else "ll-btn-secondary")
                                + " ll-num text-[0.66rem] px-1.5 py-0 min-h-0"
                            )
                            if b_active:
                                btn.disable()

                    def _toggle_audio(e: Any) -> None:
                        manager.patch_settings(bridge_audio_cues=bool(e.value))

                    def _on_fs_change(e: Any) -> None:
                        deck_state["bridge_require_fullscreen"] = bool(e.value)
                        manager.configure_bridge_target(
                            (deck_state.get("bridge_process") or "").strip(),
                            require_fullscreen=bool(e.value),
                        )

                    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                        fs_chk = ui.checkbox(
                            "Fullscreen Gate",
                            value=bool(deck_state.get("bridge_require_fullscreen")),
                            on_change=_on_fs_change,
                        ).props("dense").classes("text-xs ll-text").tooltip(
                            "Wait for a full-monitor window & auto-stop if unscaled (recommended for Lossless Scaling)"
                        )
                        if b_active:
                            fs_chk.disable()
                        ui.checkbox(
                            "Audio Cues",
                            value=bool(s.bridge_audio_cues),
                            on_change=_toggle_audio,
                        ).props("dense").classes("text-xs ll-text").tooltip(
                            "Mid chime on lock-on ready; high chime on trigger; low chime on end (or warning tone on error/unscale)"
                        )

                        def _on_dur_change(e: Any) -> None:
                            try:
                                val = max(0, min(600, int(e.value if e.value not in (None, "") else 0)))
                            except (TypeError, ValueError):
                                return
                            if val != int(manager.settings.bridge_capture_duration_s):
                                manager.patch_settings(bridge_capture_duration_s=val)

                        dur_in = ui.number(
                            "Duration (s)",
                            value=int(s.bridge_capture_duration_s),
                            min=0,
                            max=600,
                            step=5,
                            on_change=_on_dur_change,
                        ).props("dense outlined").classes("w-24 ll-num").tooltip(
                            "Auto-stop duration in seconds (0 = Manual Toggle — press hotkey again to stop)"
                        )
                        if b_active:
                            dur_in.disable()

                    if not companion_mode:
                        # Hotkey Trigger Status Row (Global Listener for Standalone PresentMon Bridge)
                        hk_st = manager.bridge_hotkey_status()
                        eff_combo = s.effective_bridge_hotkey_combo()

                        def _toggle_bridge_hk(e: Any) -> None:
                            manager.patch_settings(bridge_hotkey_enabled=bool(e.value))
                            _refresh_all_capture(force_body=True)

                        with ui.row().classes("w-full items-center justify-between gap-1.5 flex-wrap"):
                            ui.checkbox(
                                f"Hotkey Trigger ({eff_combo})",
                                value=bool(s.bridge_hotkey_enabled),
                                on_change=_toggle_bridge_hk,
                            ).props("dense").classes("text-xs ll-text ll-num").tooltip(
                                "Press this global hotkey in-game to start/stop a standalone PresentMon Bridge capture (no OSLTT needed)"
                            )
                            if not s.bridge_hotkey_enabled:
                                ui.label("Off").classes("ll-badge ll-badge-neutral text-[0.625rem]")
                            elif hk_st.paused:
                                ui.label("Paused").classes("ll-badge ll-badge-neutral text-[0.625rem]").tooltip(
                                    hk_st.status_detail
                                )
                            elif hk_st.backend_mode == "register_hotkey":
                                ui.label("Listening").classes("ll-badge ll-badge-ok text-[0.625rem]").tooltip(
                                    hk_st.status_detail
                                )
                            elif hk_st.backend_mode == "raw_input_fallback":
                                ui.label("Listening (Raw Input)").classes("ll-badge ll-badge-info text-[0.625rem]").tooltip(
                                    hk_st.status_detail
                                )
                            elif hk_st.backend_mode == "error":
                                ui.label("Hotkey Error").classes("ll-badge ll-badge-danger text-[0.625rem]").tooltip(
                                    hk_st.status_detail
                                )
                            else:
                                ui.label("Inactive").classes("ll-badge ll-badge-neutral text-[0.625rem]")

                    bridge_action_bar()

                    if b_snap.stop_reason and b_snap.state == "IDLE":
                        ui.label(f"Last stop: {b_snap.stop_reason} ({b_snap.frames:,} frames)").classes(
                            "ll-num text-[0.6875rem] ll-text-muted"
                        )

            def _render_watch_folders_module() -> None:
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

                with ui.column().classes("w-full pt-2.5 ll-divider-t gap-2"):
                    ui.label("Watch Folders Controls").classes("ll-section-label")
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
                    with ui.column().classes("w-full gap-0.5 text-[0.6875rem] ll-text-muted"):
                        ui.label(
                            f"Folders: {' + '.join(configured_dirs)}" if configured_dirs else "Folders: None configured"
                        )
                        ui.label(f"Companion Hotkey: {hk_txt}").classes("ll-num")
                        ui.label(f"Auto-Pair Window: {s.pair_window_s}s").classes("ll-num")

            # 4. Active Source Module First, Optional Secondary Modules Cleanly Below
            if cur_source == "PRESENTMON_BRIDGE":
                _render_bridge_module(companion_mode=False)
                _render_osltt_module(force_open=False)
            elif cur_source == "OSLTT_COMPANION":
                _render_osltt_module(force_open=True)
                _render_bridge_module(companion_mode=True)
            else:
                _render_watch_folders_module()
                _render_osltt_module(force_open=False)

            # 4B. Auto-Converge Capture Loop (shown when OSLTT mode is active or OSLTT is connected/running)
            ac_snap = manager.auto_converge.snapshot()
            ac_running = bool(ac_snap.running)
            if cur_source == "OSLTT_COMPANION" or snap.connected or ac_running:
                def _persist_ac_settings(**overrides: Any) -> None:
                    manager.patch_settings(**overrides)

                with ui.column().classes("w-full pt-2.5 ll-divider-t gap-2"):
                    armed_ci_target = manager.effective_target_precision_ms(armed_tc)
                    with ui.row().classes("w-full items-center justify-between gap-1"):
                        ui.label("Auto-Converge Loop").classes("ll-section-label")
                        ui.label(f"Target ±{armed_ci_target:g} ms · Assisted").classes(
                            "text-[0.6875rem] ll-num ll-text-subtle"
                        )

                    with ui.grid(columns=2).classes("w-full gap-2"):
                        ac_max_in = ui.number(
                            "Max Runs",
                            value=int(s.auto_converge_max_runs),
                            min=3,
                            max=50,
                            step=1,
                            on_change=lambda e: _persist_ac_settings(
                                auto_converge_max_runs=max(3, min(50, int(e.value or 10)))
                            ),
                        ).props("dense outlined").classes("ll-num")
                        ac_cd_in = ui.number(
                            "Cooldown (s)",
                            value=float(s.auto_converge_cooldown_s),
                            min=0.0,
                            max=30.0,
                            step=0.5,
                            on_change=lambda e: _persist_ac_settings(
                                auto_converge_cooldown_s=max(0.0, min(30.0, float(e.value if e.value not in (None, "") else 2.0)))
                            ),
                        ).props("dense outlined").classes("ll-num")

                    with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                        ac_ls_chk = ui.checkbox(
                            "Reset LS Hotkey",
                            value=bool(deck_state.get("ac_reset_ls")),
                            on_change=lambda e: deck_state.__setitem__("ac_reset_ls", bool(e.value)),
                        ).props("dense").classes("text-xs ll-text shrink-0").tooltip(
                            "Toggle Lossless Scaling off/on between runs so WGC resets its capture-phase lock"
                        )

                        def _persist_ac_hotkey(e: Any) -> None:
                            cand = str(e.value or "").strip()
                            if not cand:
                                return
                            try:
                                parse_hotkey(cand)
                            except ValueError:
                                return
                            _persist_ac_settings(auto_converge_ls_hotkey=cand)

                        ac_hk_in = ui.input(
                            "LS Hotkey",
                            value=str(s.auto_converge_ls_hotkey or "Ctrl+Alt+S"),
                            placeholder="Ctrl+Alt+S",
                            on_change=_persist_ac_hotkey,
                        ).props("dense outlined").classes("flex-1 min-w-0 ll-num")

                    if ac_running:
                        for ctrl in (ac_max_in, ac_cd_in, ac_ls_chk, ac_hk_in):
                            ctrl.disable()

                        def _do_stop_ac() -> None:
                            manager.stop_auto_converge(wait=False)
                            ui.notify("Stopping Auto-Converge loop (ingested runs preserved)...", type="info")
                            _refresh_all_capture()

                        ui.button("Stop Loop", icon="stop_circle", on_click=_do_stop_ac).props(
                            "dense no-caps"
                        ).classes("ll-btn-danger text-xs w-full")
                    else:
                        def _do_start_ac() -> None:
                            if manager.armed_case_id is None:
                                ui.notify("Arm a Test Case in Workbench first.", type="warning")
                                return
                            if not snap.connected:
                                ui.notify("Connect your OSLTT device first.", type="warning")
                                return
                            hk_val = (str(ac_hk_in.value or "").strip() or "Ctrl+Alt+S")
                            if deck_state.get("ac_reset_ls"):
                                try:
                                    parse_hotkey(hk_val)
                                except ValueError as exc:
                                    ui.notify(f"Invalid LS Hotkey: {exc}", type="warning")
                                    return
                            cfg = _build_osltt_config(deck_state)
                            label_prefix = build_osltt_label(armed_tc) if armed_tc else ""
                            try:
                                manager.start_auto_converge(
                                    osltt_config=cfg,
                                    case_id=manager.armed_case_id,
                                    label_prefix=label_prefix,
                                    max_runs=max(3, int(ac_max_in.value or s.auto_converge_max_runs)),
                                    reset_ls_between_runs=bool(deck_state.get("ac_reset_ls")),
                                    ls_hotkey=hk_val,
                                    cooldown_s=max(0.0, float(ac_cd_in.value if ac_cd_in.value not in (None, "") else s.auto_converge_cooldown_s)),
                                    bridge_process=(deck_state.get("bridge_process") or "").strip(),
                                    bridge_require_fullscreen=bool(deck_state.get("bridge_require_fullscreen")),
                                )
                            except Exception as exc:
                                ui.notify(f"Could not start Auto-Converge: {exc}", type="negative")
                            _refresh_all_capture()

                        start_ac_btn = ui.button(
                            "Start Auto-Converge",
                            icon="autorenew",
                            on_click=_do_start_ac,
                        ).props("dense no-caps").classes("ll-btn-primary text-xs w-full")
                        if manager.armed_case_id is None or not snap.connected:
                            start_ac_btn.disable()

            # 4b. Optional HWiNFO64 REST API Hardware Telemetry (Collapsible)
            hw_open = bool(deck_state.get("hwinfo_section_open", False))
            hw_sel_cnt = len(s.hwinfo_selected_sensor_ids or ())
            hw_st = manager.hwinfo.snapshot_status()
            hw_reg = manager.source_health("hwinfo")

            def _toggle_hwinfo_section() -> None:
                deck_state["hwinfo_section_open"] = not bool(deck_state.get("hwinfo_section_open", False))
                _refresh_all_capture(force_body=True)

            with ui.column().classes("w-full pt-2.5 ll-divider-t gap-2"):
                with ui.row().classes(
                    "w-full items-center justify-between gap-1 cursor-pointer select-none"
                ).on("click", _toggle_hwinfo_section):
                    with ui.row().classes("items-center gap-1"):
                        ui.icon("expand_more" if hw_open else "chevron_right", size="16px").classes("ll-text-muted")
                        ui.label("HWiNFO64 Telemetry").classes("ll-section-label")
                    if not s.hwinfo_enabled or hw_reg.state == "disabled":
                        ui.label("Off").classes("ll-badge ll-badge-neutral text-[0.625rem]")
                    elif hw_reg.state == "recording" or hw_st.get("recording"):
                        ui.label(f"Polling ({hw_st.get('tick_count', 0)}t)").classes(
                            "ll-badge ll-badge-ok ll-num text-[0.625rem]"
                        )
                    elif hw_reg.state == "checking":
                        ui.label("Checking...").classes("ll-badge ll-badge-warn text-[0.625rem]")
                    elif hw_reg.state in ("offline", "error"):
                        lbl_off = ui.label("Offline").classes("ll-badge ll-badge-danger text-[0.625rem]")
                        if hw_reg.detail:
                            lbl_off.tooltip(hw_reg.detail)
                    elif hw_reg.state == "ready":
                        ui.label(f"Ready ({hw_sel_cnt} sensors)").classes(
                            "ll-badge ll-badge-ok ll-num text-[0.625rem]"
                            if hw_sel_cnt > 0
                            else "ll-badge ll-badge-warn text-[0.625rem]"
                        )
                    else:
                        ui.label("Offline").classes("ll-badge ll-badge-danger text-[0.625rem]")

                if hw_open:
                    render_hwinfo_config_section(
                        manager,
                        on_changed=lambda: _refresh_all_capture(force_body=True),
                        inline_persist=True,
                        compact=True,
                    )

            # 4c. Compact Native Overlay (DirectComposition) Row
            ov_st = manager.overlay_status()

            def _toggle_overlay_enabled(e: Any) -> None:
                manager.patch_settings(overlay_enabled=bool(e.value))
                _refresh_all_capture(force_body=True)

            with ui.column().classes("w-full pt-2.5 ll-divider-t gap-1.5"):
                with ui.row().classes("w-full items-center justify-between gap-1.5 flex-nowrap"):
                    ui.checkbox(
                        "Native Overlay",
                        value=bool(s.overlay_enabled),
                        on_change=_toggle_overlay_enabled,
                    ).props("dense").classes("text-xs font-semibold ll-text").tooltip(
                        "MPO-safe DirectComposition HUD overlay (configured in Capture Settings)"
                    )
                    with ui.row().classes("items-center gap-1 flex-nowrap shrink-0"):
                        if not ov_st.available:
                            ui.label("Not installed").classes("ll-badge ll-badge-warn text-[0.625rem]").tooltip(
                                ov_st.reason
                            )
                        elif ov_st.version_status == "outdated":
                            ui.label("Outdated").classes("ll-badge ll-badge-warn text-[0.625rem]").tooltip(
                                ov_st.reason
                            )
                        elif not s.overlay_enabled:
                            ui.label("Off").classes("ll-badge ll-badge-neutral text-[0.625rem]").tooltip(
                                ov_st.reason
                            )
                        elif ov_st.hud_mode == "live":
                            ui.label("Live").classes("ll-badge ll-badge-ok text-[0.625rem]").tooltip(
                                f"Live monitor active ({ov_st.active_app or '3D App'})"
                            )
                        elif ov_st.hud_mode == "hidden":
                            ui.label("Auto-Hidden").classes("ll-badge ll-badge-info text-[0.625rem]").tooltip(
                                "Auto-cloaked on desktop; reveals automatically for 3D apps or armed cases"
                            )
                        elif ov_st.hud_mode == "capturing":
                            ui.label("Cloaked").classes("ll-badge ll-badge-info text-[0.625rem]").tooltip(
                                "Auto-cloaked during capture"
                            )
                        elif ov_st.hud_mode == "capturing_frozen":
                            ui.label("Frozen").classes("ll-badge ll-badge-warn text-[0.625rem]").tooltip(
                                "Graph frozen during capture (zero redraws)"
                            )
                        elif ov_st.running and ov_st.visible:
                            ui.label("Active").classes("ll-badge ll-badge-ok text-[0.625rem]").tooltip(
                                ov_st.reason
                            )
                        elif ov_st.running and ov_st.cloaked:
                            ui.label("Cloaked").classes("ll-badge ll-badge-info text-[0.625rem]").tooltip(
                                ov_st.reason
                            )
                        else:
                            ui.label("Stopped").classes("ll-badge ll-badge-neutral text-[0.625rem]").tooltip(
                                ov_st.reason
                            )

                        ui.button(
                            icon="tune",
                            on_click=lambda: open_watcher_settings_dialog(
                                manager, lambda: (_refresh_all_capture(force_body=True), on_workspace_refresh())
                            ),
                        ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip(
                            "Configure Overlay Monitor, Corner, Scale, Visibility, Capture Behavior & Hotkey"
                        )
                if s.overlay_enabled:
                    vis_short = "Auto" if s.overlay_visibility_mode == "auto" else "Always On"
                    cap_short = {
                        "auto_cloak": "Auto-Cloak",
                        "freeze_graph": "Freeze",
                        "keep_live": "Keep Live",
                    }.get(s.overlay_capture_behavior, "Auto-Cloak")
                    app_part = f" · {ov_st.active_app}" if ov_st.active_app else ""
                    ui.label(
                        f"Display #{s.overlay_monitor_index} · {s.overlay_corner.upper()} · {s.overlay_scale:g}x · "
                        f"{clamp_overlay_graph_hz(s.overlay_graph_hz)} Hz · {vis_short} · {cap_short}{app_part}"
                    ).classes("text-[0.66rem] ll-num ll-text-subtle pl-6")

            # 5. Recent Ingest Log (scoped refreshable so log updates don't rebuild drawer inputs)
            activity_log_section()

    safe_header_button = guard_refreshable(header_button)
    safe_live_progress = guard_refreshable(live_progress_strip)
    safe_bridge_action = guard_refreshable(bridge_action_bar)
    safe_activity_log = guard_refreshable(activity_log_section)
    safe_drawer_body = guard_refreshable(drawer_body)

    def refresh_progress() -> None:
        safe_header_button()
        safe_live_progress()
        safe_bridge_action()
        on_status_refresh()

    return CaptureDrawerHandles(
        render_header_button=header_button,
        render_drawer_body=drawer_body,
        refresh_header_button=safe_header_button,
        refresh_deck=_refresh_all_capture,
        refresh_live_progress=refresh_progress,
        smart_arm_case=smart_arm_case,
        smart_arm_project_root=smart_arm_project_root,
    )
