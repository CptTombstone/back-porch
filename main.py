from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any, Callable, TextIO
import warnings

_APP_DIR = Path(__file__).resolve().parent
_LOG_PATH = _APP_DIR / "back_porch.log"
_STDIO_LOG_STREAM: TextIO | None = None


def ensure_stdio_streams(log_path: Path | None = None) -> TextIO | None:
    """Redirect None sys.stdout/sys.stderr (under pythonw.exe) to an append-mode UTF-8 log file."""
    global _STDIO_LOG_STREAM
    if sys.stdout is not None and sys.stderr is not None:
        return None
    target = _LOG_PATH if log_path is None else Path(log_path)
    try:
        stream: TextIO = open(target, "a", encoding="utf-8", errors="replace", buffering=1)
    except OSError:
        stream = open(os.devnull, "a", encoding="utf-8", errors="replace")
    _STDIO_LOG_STREAM = stream
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream
    return stream


# Guard windowless pythonw.exe launches before NiceGUI/Uvicorn import or configure logging.
ensure_stdio_streams()

from nicegui import app, background_tasks, native as nicegui_native, run, ui

from capture.watcher import CaptureSettings, get_capture_manager, shutdown_capture_manager
from catalog_sync import sync_catalog_db
from db import get_env_bool, init_db, resolve_db_path
from identity import read_settings_file, update_settings_file
import services
from ui.capture_deck import create_capture_drawer
from ui.chart_studio import render_chart_studio_workspace
from ui.compare import add_item_to_compare_tray, render_compare_tab
from ui.helpers import confirm_dialog, fg_title, is_case_measured
from ui.projects import open_new_project_wizard, render_projects_tab
from ui.refs_dialog import render_refs_workspace
from ui.refresh_coalescer import PostRunRefreshCoalescer, RefreshBatch, guard_refreshable
from ui.theme import apply_density_js, install_theme, normalize_ui_density, register_static_fonts
from ui.workbench import WorkbenchHandles, ensure_wb_state, render_workbench


_STATIC_DIR = Path(__file__).resolve().parent / "static"
_FAVICON_PATH = _STATIC_DIR / "favicon.svg"
_FAVICON_ICO_PATH = _STATIC_DIR / "favicon.ico"
_BRAND_ICON_PATH = _STATIC_DIR / "back_porch_icon.svg"
_BRAND_ICON_SVG = _BRAND_ICON_PATH.read_text(encoding="utf-8").strip() if _BRAND_ICON_PATH.is_file() else ""

DEFAULT_PORT = 8080
DEFAULT_NATIVE_HOST = "127.0.0.1"
DEFAULT_NATIVE_WINDOW_SIZE: tuple[int, int] = (1480, 920)
DEFAULT_NATIVE_MIN_SIZE: tuple[int, int] = (1100, 720)
MAX_NATIVE_WINDOW_SIZE: tuple[int, int] = (16384, 16384)
_WINDOW_WIDTH_KEY = "window_width"
_WINDOW_HEIGHT_KEY = "window_height"
_WINDOW_MAXIMIZED_KEY = "window_maximized"
_WINDOW_SAVE_DEBOUNCE_S = 0.4
_MIN_VALID_WINDOW_EVENT_DIM = 100
_RELOAD_WORKER_ENV = "_BACK_PORCH_RELOAD_WORKER"
_WEBVIEW2_ARGS_ENV = "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"
_WEBVIEW2_DISABLE_GPU_FLAG = "--disable-gpu"
_WE_ADDED_WEBVIEW2_DISABLE_GPU = False
_LIFECYCLE_REGISTERED = False
_NATIVE_WINDOW_EVENTS_REGISTERED = False
_WINDOW_TRACKER: NativeWindowStateTracker | None = None


def _is_env_truthy(env_map: dict[str, str], suffix: str) -> bool:
    for prefix in ("BACK_PORCH_", "LATENCY_LAB_"):
        raw = str(env_map.get(f"{prefix}{suffix}", "") or "").strip().lower()
        if raw:
            return raw in {"1", "true", "yes", "on"}
    return False


def configure_webview2_env(
    enable_gpu: bool = False,
    *,
    platform_name: str | None = None,
    env: dict[str, str] | None = None,
) -> str | None:
    """Default Windows WebView2 to software rendering (--disable-gpu) unless opted out."""
    global _WE_ADDED_WEBVIEW2_DISABLE_GPU
    plat = platform_name if platform_name is not None else sys.platform
    if plat != "win32":
        return None

    target_env = os.environ if env is None else env
    existing = str(target_env.get(_WEBVIEW2_ARGS_ENV, "") or "").strip()
    tokens = existing.split() if existing else []

    if enable_gpu or _is_env_truthy(target_env, "WEBVIEW_GPU"):
        return existing or None

    if _WEBVIEW2_DISABLE_GPU_FLAG not in tokens:
        tokens.append(_WEBVIEW2_DISABLE_GPU_FLAG)
        updated = " ".join(tokens)
        target_env[_WEBVIEW2_ARGS_ENV] = updated
        if env is None:
            _WE_ADDED_WEBVIEW2_DISABLE_GPU = True
        return updated
    return existing


def _revoke_auto_webview2_disable_gpu() -> None:
    """Undo module-level --disable-gpu injection when the user explicitly passed --webview-gpu."""
    global _WE_ADDED_WEBVIEW2_DISABLE_GPU
    if not _WE_ADDED_WEBVIEW2_DISABLE_GPU:
        return
    existing = str(os.environ.get(_WEBVIEW2_ARGS_ENV, "") or "").strip()
    tokens = [tok for tok in existing.split() if tok != _WEBVIEW2_DISABLE_GPU_FLAG]
    if tokens:
        os.environ[_WEBVIEW2_ARGS_ENV] = " ".join(tokens)
    else:
        os.environ.pop(_WEBVIEW2_ARGS_ENV, None)
    _WE_ADDED_WEBVIEW2_DISABLE_GPU = False


def configure_native_app(*, platform_name: str | None = None, devtools: bool | None = None) -> None:
    """Configure ``app.native`` settings at module level so spawned window processes inherit them."""
    plat = platform_name if platform_name is not None else sys.platform
    enable_devtools = get_env_bool("DEVTOOLS", default=False) if devtools is None else bool(devtools)

    app.native.settings["ALLOW_DOWNLOADS"] = True
    app.native.window_args["resizable"] = True
    app.native.window_args["min_size"] = DEFAULT_NATIVE_MIN_SIZE
    if plat.startswith("linux"):
        app.native.start_args["gui"] = "qt"
    else:
        app.native.start_args.pop("gui", None)
    if enable_devtools:
        app.native.start_args["debug"] = True
    else:
        app.native.start_args.pop("debug", None)


# Must run at module top level (outside __main__) so NiceGUI's spawned pywebview process sees it.
configure_webview2_env()
configure_native_app()

_NAV_TABS: tuple[tuple[str, str], ...] = (
    ("projects", "1. Projects"),
    ("workbench", "2. Workbench"),
    ("compare", "3. Compare"),
    ("chart_studio", "4. Chart Studio"),
    ("library", "5. Library & DB"),
)


@ui.page("/")
def main_page() -> None:
    capture_mgr = get_capture_manager()
    initial_density = normalize_ui_density(capture_mgr.settings.ui_density)
    dark_ctrl = install_theme(dark=True, density=initial_density)

    state: dict[str, Any] = {
        "dark_mode": True,
        "ui_density": initial_density,
        "active_tab": "workbench",
        "capture_drawer_open": False,
        "projects": services.list_projects(),
        "project_id": None,
        "db_status": services.get_db_status_summary(),
        "last_template": None,
        "studio_focus_case_ids": None,
        "studio_sessions": {},
        "library_state": {},
        "last_event_seq": capture_mgr.latest_event_seq(),
    }
    if state["projects"]:
        state["project_id"] = state["projects"][0]["id"]

    right_drawer: Any = None
    active_wb_handles: dict[str, WorkbenchHandles | None] = {"handles": None}
    header_proj_sig: dict[str, Any] = {"opts": None, "pid": None}
    refresh_refs: dict[str, Callable[[], None]] = {}

    def _projects_header_sig() -> tuple[tuple[tuple[int, str], ...], int | None]:
        opts = tuple((int(p["id"]), str(p["name"])) for p in (state["projects"] or []))
        return opts, state["project_id"]

    def _sync_header_project_select(*, force: bool = False) -> None:
        opts, pid = _projects_header_sig()
        if force or header_proj_sig["opts"] != opts or header_proj_sig["pid"] != pid:
            header_proj_sig["opts"] = opts
            header_proj_sig["pid"] = pid
            fn = refresh_refs.get("header_project_select")
            if fn is not None:
                fn()

    def _safe_status_bar() -> None:
        fn = refresh_refs.get("status_bar")
        if fn is not None:
            fn()

    def _safe_main_view() -> None:
        fn = refresh_refs.get("main_view")
        if fn is not None:
            fn()

    def _safe_nav_tabs() -> None:
        fn = refresh_refs.get("nav_tabs")
        if fn is not None:
            fn()

    def set_capture_drawer(open_flag: bool) -> None:
        state["capture_drawer_open"] = bool(open_flag)
        if right_drawer is not None:
            right_drawer.set_value(state["capture_drawer_open"])
        capture_ui.refresh_header_button()

    def toggle_capture_drawer() -> None:
        set_capture_drawer(not state["capture_drawer_open"])

    def switch_tab(tab_id: str) -> None:
        if state["active_tab"] == tab_id:
            return
        if tab_id != "chart_studio":
            state["studio_focus_case_ids"] = None
        if tab_id != "workbench":
            active_wb_handles["handles"] = None
        state["active_tab"] = tab_id
        _safe_nav_tabs()
        _safe_main_view()

    def select_project(pid: int | None, *, open_workbench: bool = False) -> None:
        if pid is None:
            return
        pid_int = int(pid)
        if state["project_id"] == pid_int and (not open_workbench or state["active_tab"] == "workbench"):
            return
        state["project_id"] = pid_int
        state["last_template"] = None
        state["studio_focus_case_ids"] = None
        state["manual_capture_source_override"] = None
        active_wb_handles["handles"] = None
        proj_obj = next((p for p in (state["projects"] or []) if int(p["id"]) == int(pid)), None)
        if proj_obj is not None:
            capture_mgr.apply_project_domain_source(proj_obj.get("primary_domain"))
            capture_ui.refresh_deck()
        if open_workbench:
            state["active_tab"] = "workbench"
            _safe_nav_tabs()
        _sync_header_project_select()
        _safe_main_view()

    def _apply_scoped_refresh(batch: RefreshBatch) -> None:
        """Apply a coalesced data refresh without tearing down the static header or unrelated tabs."""
        t0 = time.perf_counter()
        state["db_status"] = services.get_db_status_summary()

        # Focus newly-ingested case inside Workbench only on capture ingestions (never on Level 3 sample edits)
        focus_cid: int | None = (
            next(iter(batch.case_ids))
            if batch.focus_case and len(batch.case_ids) == 1 and not batch.structural
            else None
        )
        if focus_cid is not None:
            _focus_ingested_case(focus_cid)

        if batch.deck_refresh:
            capture_ui.refresh_deck()
        else:
            _safe_status_bar()

        tab = state["active_tab"]
        wb_h = active_wb_handles["handles"]
        if tab == "workbench" and wb_h is not None and wb_h.project_id == state["project_id"]:
            wb_h.refresh_case_data(batch.case_ids or None, batch.structural)
        elif tab == "projects":
            state["projects"] = services.list_projects()
            _sync_header_project_select()
            _safe_main_view()
        elif tab == "chart_studio":
            _safe_main_view()
        elif tab == "compare":
            _safe_main_view()
        elif tab == "workbench":
            _safe_main_view()
        # Note: tab == "library" intentionally untouched on run ingests so open forms stay intact.
        services.log_slow_operation(
            "ui_scoped_refresh",
            (time.perf_counter() - t0) * 1000.0,
            threshold_ms=100.0,
            detail=f"tab={tab} structural={batch.structural} cases={len(batch.case_ids)}",
        )

    post_run_coalescer = PostRunRefreshCoalescer(
        _apply_scoped_refresh,
        default_delay_s=0.28,
        pair_wait_s=0.65,
        paired_settle_s=0.06,
    )

    def refresh_case_scoped(case_ids: set[int], structural: bool = False) -> None:
        post_run_coalescer.request(
            case_ids=case_ids,
            structural=structural,
            deck_refresh=False,
            immediate=True,
        )

    def refresh_all() -> None:
        """Structural refresh (project create/edit/delete, library edits, bulk edits, matrix creation)."""
        post_run_coalescer.clear()
        state["projects"] = services.list_projects()
        state["db_status"] = services.get_db_status_summary()
        valid_pids = {int(p["id"]) for p in state["projects"]}
        for stale_pid in [pid for pid in state["studio_sessions"] if pid not in valid_pids]:
            del state["studio_sessions"][stale_pid]
        if state["project_id"] and not any(p["id"] == state["project_id"] for p in state["projects"]):
            state["project_id"] = state["projects"][0]["id"] if state["projects"] else None
        elif state["project_id"] is None and state["projects"]:
            state["project_id"] = state["projects"][0]["id"]
        _sync_header_project_select()
        capture_ui.refresh_deck()
        wb_h = active_wb_handles["handles"]
        if (
            state["active_tab"] == "workbench"
            and wb_h is not None
            and wb_h.project_id == state["project_id"]
        ):
            wb_h.refresh_case_data(None, True)
        elif state["active_tab"] == "library":
            # Library modal/tab already refreshes its own scoped view; avoid tearing down open forms.
            pass
        else:
            active_wb_handles["handles"] = None
            _safe_main_view()

    def _on_arm_changed(prev_armed: int | None, new_armed: int | None) -> None:
        wb_h = active_wb_handles["handles"]
        if (
            state["active_tab"] == "workbench"
            and wb_h is not None
            and wb_h.project_id == state["project_id"]
        ):
            wb_h.refresh_arm_state(prev_armed, new_armed)
        elif state["active_tab"] == "workbench":
            _safe_main_view()

    def toggle_theme() -> None:
        state["dark_mode"] = not state["dark_mode"]
        dark_ctrl.set_value(state["dark_mode"])
        active_wb_handles["handles"] = None
        refresh_refs["theme_toggle_btn"]()
        _safe_main_view()

    def toggle_density() -> None:
        new_density = "compact" if state["ui_density"] == "comfortable" else "comfortable"
        state["ui_density"] = new_density
        updated = CaptureSettings(**{**capture_mgr.settings.__dict__, "ui_density": new_density})
        capture_mgr.update_settings(updated)
        ui.run_javascript(apply_density_js(new_density))
        if right_drawer is not None:
            right_drawer.props(f"width={400 if new_density == 'comfortable' else 340} breakpoint=1200")
        active_wb_handles["handles"] = None
        refresh_refs["density_toggle_btn"]()
        _safe_main_view()

    def jump_to_case(cid: int) -> None:
        tc_brief = services.get_test_case_brief(cid)
        switched_proj = False
        if tc_brief and tc_brief.get("project_id") != state["project_id"]:
            state["project_id"] = int(tc_brief["project_id"])
            active_wb_handles["handles"] = None
            switched_proj = True
            _sync_header_project_select()
        wb_h = active_wb_handles["handles"]
        if (
            not switched_proj
            and state["active_tab"] == "workbench"
            and wb_h is not None
            and wb_h.project_id == state["project_id"]
        ):
            wb_h.focus_case(int(cid))
            return
        wb = ensure_wb_state(state, state["project_id"])
        wb["collapsed_cases"].discard(int(cid))
        wb["sel"] = {"level": 2, "group_key": wb["sel"].get("group_key"), "case_id": int(cid), "run_id": None}
        state["active_tab"] = "workbench"
        _safe_nav_tabs()
        _safe_main_view()

    def send_group_to_studio(visible_case_ids: list[int], *, chart_type: str | None = None) -> None:
        state["studio_focus_case_ids"] = set(int(i) for i in visible_case_ids) if visible_case_ids else None
        state["studio_initial_chart_type"] = chart_type
        active_wb_handles["handles"] = None
        state["active_tab"] = "chart_studio"
        _safe_nav_tabs()
        _safe_main_view()
        target_lbl = "Pareto Frontier" if chart_type == "pareto" else "Chart Studio"
        ui.notify(f"Loaded {len(visible_case_ids)} case(s) into {target_lbl}", type="info")

    def add_to_compare(
        *,
        kind: str,
        item_id: int,
        label: str,
        case_meta: dict[str, Any] | None = None,
        sublabel: str = "",
        project_name: str = "",
        jump: bool = False,
    ) -> None:
        added, msg = add_item_to_compare_tray(
            state,
            kind=kind,
            item_id=item_id,
            label=label,
            case_meta=case_meta,
            sublabel=sublabel,
            project_name=project_name,
        )
        ui.notify(msg, type="positive" if added else "info")
        if jump:
            switch_tab("compare")

    def open_new_project_dialog() -> None:
        def _after_create(pid: int) -> None:
            state["projects"] = services.list_projects()
            state["db_status"] = services.get_db_status_summary()
            select_project(pid, open_workbench=True)
            _safe_status_bar()

        open_new_project_wizard(on_created=_after_create)

    def delete_project(proj: dict[str, Any]) -> None:
        async def _do_delete() -> None:
            await run.io_bound(services.delete_project, int(proj["id"]))
            refresh_all()

        confirm_dialog(f'Delete project "{proj["name"]}" and all its test cases?', _do_delete)

    capture_ui = create_capture_drawer(
        capture_mgr,
        state,
        on_workspace_refresh=lambda: post_run_coalescer.request(structural=False, deck_refresh=False, immediate=True),
        on_status_refresh=_safe_status_bar,
        on_toggle_drawer=toggle_capture_drawer,
        on_set_drawer=set_capture_drawer,
        on_jump_to_case=jump_to_case,
        on_arm_changed=_on_arm_changed,
    )

    # --- 1. Top Header Bar (44px, #1976D2, 4 Primary Navigation Tabs + Global Controls) ---
    with ui.header().classes("ll-header items-center justify-between flex-nowrap"):
        with ui.row().classes("items-center gap-0 flex-nowrap h-full"):
            with ui.row().classes("items-center gap-1.5 pr-3 mr-1 flex-nowrap"):
                if _BRAND_ICON_SVG:
                    ui.html(_BRAND_ICON_SVG, sanitize=False, tag="span").classes("ll-brand-icon")
                ui.label("Back Porch").classes("text-sm font-semibold tracking-tight text-white whitespace-nowrap")

            @ui.refreshable
            def nav_tabs() -> None:
                with ui.row().classes("items-center gap-0 flex-nowrap h-full"):
                    for tid, lbl in _NAV_TABS:
                        cls = "ll-header-tab ll-header-tab--active" if state["active_tab"] == tid else "ll-header-tab"
                        ui.button(lbl, on_click=lambda t=tid: switch_tab(t)).props(
                            "flat dense no-caps color=white"
                        ).classes(cls)

            nav_tabs()
            refresh_refs["nav_tabs"] = guard_refreshable(nav_tabs)

        with ui.row().classes("items-center gap-1.5 flex-nowrap"):
            @ui.refreshable
            def header_project_select() -> None:
                header_proj_sig["opts"], header_proj_sig["pid"] = _projects_header_sig()
                if not state["projects"]:
                    ui.button("+ New Project", on_click=open_new_project_dialog).props(
                        "flat dense no-caps color=white"
                    ).classes("ll-btn-header text-xs px-2.5")
                    return
                opts = {p["id"]: p["name"] for p in state["projects"]}
                cur = state["project_id"] if state["project_id"] in opts else next(iter(opts))
                ui.select(
                    opts,
                    value=cur,
                    on_change=lambda e: select_project(e.value),
                ).props("dense outlined options-dense").classes("ll-header-select w-56")

            header_project_select()
            refresh_refs["header_project_select"] = guard_refreshable(header_project_select)

            capture_ui.render_header_button()

            @ui.refreshable
            def density_toggle_btn() -> None:
                is_comfy = state["ui_density"] == "comfortable"
                ui.button(
                    "Comfortable" if is_comfy else "Compact",
                    icon="view_comfy" if is_comfy else "view_compact",
                    on_click=toggle_density,
                ).props("flat dense no-caps color=white").classes("ll-btn-header text-xs px-2").tooltip(
                    "Density: Comfortable (~125% scale) — click to switch to Compact"
                    if is_comfy
                    else "Density: Compact — click to switch to Comfortable (~125% scale)"
                )

            density_toggle_btn()
            refresh_refs["density_toggle_btn"] = guard_refreshable(density_toggle_btn)

            @ui.refreshable
            def theme_toggle_btn() -> None:
                is_dark = state["dark_mode"]
                ui.button(
                    "Light" if is_dark else "Dark",
                    icon="light_mode" if is_dark else "dark_mode",
                    on_click=toggle_theme,
                ).props("flat dense no-caps color=white").classes("ll-btn-header text-xs px-2").tooltip(
                    "Switch to Light Mode" if is_dark else "Switch to Dark Mode"
                )

            theme_toggle_btn()
            refresh_refs["theme_toggle_btn"] = guard_refreshable(theme_toggle_btn)

    # --- 2. Global Slide-Out Right Drawer (Live Capture Deck) ---
    def _on_drawer_change(e: Any) -> None:
        val = bool(e.value)
        if state["capture_drawer_open"] != val:
            state["capture_drawer_open"] = val
            capture_ui.refresh_header_button()

    with ui.right_drawer(
        value=False,
        fixed=True,
        bordered=False,
    ).props(f"width={400 if initial_density == 'comfortable' else 340} breakpoint=1200").on_value_change(_on_drawer_change).classes(
        "ll-right-drawer p-0 flex flex-col flex-nowrap overflow-hidden"
    ) as right_drawer:
        capture_ui.render_drawer_body()

    # --- 3. Persistent 26px Bottom Status Bar ---
    with ui.footer().classes("ll-statusbar items-center justify-between flex-nowrap"):
        @ui.refreshable
        def status_bar() -> None:
            snap = capture_mgr.osltt.snapshot()
            watching = capture_mgr.is_watching()
            s = capture_mgr.settings
            armed_cid = capture_mgr.armed_case_id
            armed_tc = services.get_test_case_brief(armed_cid) if armed_cid is not None else None
            db_info = state["db_status"]

            with ui.row().classes("w-full items-center justify-between flex-nowrap gap-2"):
                with ui.row().classes("items-center gap-1.5 flex-nowrap min-w-0 overflow-hidden"):
                    active_srcs = [
                        lbl
                        for lbl, path_val in (("OSLTT", s.osltt_dir), ("PM", s.presentmon_dir), ("CFX", s.capframex_dir))
                        if (path_val or "").strip()
                    ]
                    b_snap = capture_mgr.bridge.snapshot()
                    pm_health = capture_mgr.source_health("pm_bridge")
                    osltt_health = capture_mgr.source_health("osltt")
                    hw_health_reg = capture_mgr.source_health("hwinfo")
                    cur_src = s.capture_source or "PRESENTMON_BRIDGE"

                    # Primary source status pill (PresentMon Bridge or Watch Folders)
                    if cur_src in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION") or b_snap.state not in ("IDLE", "ERROR"):
                        if b_snap.state == "RECORDING":
                            w_dot = "var(--ll-positive)"
                            w_txt = f"PM Bridge: Recording ({b_snap.frames}f)"
                        elif b_snap.state == "LOCKED":
                            w_dot = "var(--ll-positive)"
                            w_txt = "PM Bridge: Locked (Standby)"
                        elif b_snap.state in ("STARTING", "WAITING_PROCESS", "WAITING_FRAMES", "STOPPING"):
                            w_dot = "var(--ll-warning)"
                            w_txt = f"PM Bridge: {b_snap.state.replace('_', ' ').title()}"
                        elif b_snap.state == "ERROR" or pm_health.state == "error":
                            w_dot = "var(--ll-danger)"
                            w_txt = "PM Bridge: Error"
                        elif pm_health.state == "checking":
                            w_dot = "var(--ll-warning)"
                            w_txt = "PM Bridge: Checking..."
                        elif pm_health.state == "offline":
                            w_dot = "var(--ll-danger)"
                            w_txt = "PM Bridge: Offline"
                        else:
                            w_dot = "var(--ll-positive)" if cur_src == "PRESENTMON_BRIDGE" else "var(--ll-text-subtle)"
                            w_txt = "PM Bridge: Ready"
                    elif watching:
                        w_dot = "var(--ll-positive)"
                        w_txt = f"Watchers: {' + '.join(active_srcs) or 'Active'} ({capture_mgr.watcher_backend})"
                    else:
                        w_dot = "var(--ll-text-subtle)"
                        w_txt = "Watchers: Standby"

                    with ui.button(on_click=toggle_capture_drawer).props("flat dense no-caps").classes(
                        "ll-status-btn"
                    ).tooltip("Toggle Live Capture Drawer"):
                        with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                            ui.element("span").classes("ll-dot").style(f"background-color: {w_dot};")
                            ui.label(w_txt).classes("whitespace-nowrap")

                    # Calm optional OSLTT status pill (prominent when connected or in OSLTT_COMPANION; muted Standby otherwise)
                    if snap.connected or cur_src == "OSLTT_COMPANION" or osltt_health.state == "error":
                        ui.element("span").classes("ll-status-sep")
                        if snap.connected:
                            osltt_dot = (
                                "var(--ll-warning)" if snap.state in ("ARMED", "RUNNING") else "var(--ll-positive)"
                            )
                            state_txt = (
                                f"Capturing {len(snap.shots)}/{snap.target_shots}"
                                if snap.state == "RUNNING"
                                else "Armed"
                                if snap.state == "ARMED"
                                else "Ready"
                            )
                            osltt_txt = f"OSLTT: {snap.port} ({state_txt})"
                        elif osltt_health.state == "error":
                            osltt_dot = "var(--ll-danger)"
                            osltt_txt = "OSLTT: Error"
                        else:
                            osltt_dot = "var(--ll-text-subtle)"
                            osltt_txt = "OSLTT · Standby"

                        with ui.button(on_click=toggle_capture_drawer).props("flat dense no-caps").classes(
                            "ll-status-btn"
                        ).tooltip(osltt_health.detail or "OSLTT Hardware Serial (optional)"):
                            with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                                ui.element("span").classes("ll-dot").style(f"background-color: {osltt_dot};")
                                ui.label(osltt_txt).classes("ll-num whitespace-nowrap ll-text-muted")
                    else:
                        ui.element("span").classes("ll-status-sep")
                        with ui.button(on_click=toggle_capture_drawer).props("flat dense no-caps").classes(
                            "ll-status-btn"
                        ).tooltip("OSLTT Hardware Serial (optional — click to open Live Capture)"):
                            ui.label("OSLTT · Standby").classes("ll-text-subtle whitespace-nowrap")

                    if s.hwinfo_enabled:
                        ui.element("span").classes("ll-status-sep")
                        hw_st = capture_mgr.hwinfo.snapshot_status()
                        hw_cnt = len(s.hwinfo_selected_sensor_ids or ())
                        if hw_health_reg.state == "recording" or hw_st.get("recording"):
                            hw_dot = "var(--ll-positive)"
                            hw_txt = f"HWiNFO: Polling ({hw_st.get('tick_count', 0)}t)"
                        elif hw_health_reg.state == "checking":
                            hw_dot = "var(--ll-warning)"
                            hw_txt = "HWiNFO: Checking..."
                        elif hw_health_reg.state in ("offline", "error"):
                            hw_dot = "var(--ll-danger)"
                            hw_txt = "HWiNFO: Offline"
                        elif hw_health_reg.state == "ready":
                            hw_dot = "var(--ll-positive)" if hw_cnt > 0 else "var(--ll-warning)"
                            hw_txt = f"HWiNFO: Ready ({hw_cnt} sensors)"
                        else:
                            hw_dot = "var(--ll-danger)"
                            hw_txt = "HWiNFO: Offline"

                        hw_tip = f"HWiNFO64 REST API ({s.hwinfo_base_url})"
                        if hw_health_reg.detail:
                            hw_tip = f"{hw_tip} — {hw_health_reg.detail}"

                        with ui.button(on_click=toggle_capture_drawer).props("flat dense no-caps").classes(
                            "ll-status-btn"
                        ).tooltip(hw_tip):
                            with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                                ui.element("span").classes("ll-dot").style(f"background-color: {hw_dot};")
                                ui.label(hw_txt).classes("ll-num whitespace-nowrap ll-text-muted")

                    ov_st = capture_mgr.overlay_status()
                    if s.overlay_enabled or ov_st.available:
                        ui.element("span").classes("ll-status-sep")
                        if not s.overlay_enabled:
                            ov_dot = "var(--ll-text-subtle)"
                            ov_txt = "Overlay: Off"
                        elif not ov_st.available:
                            ov_dot = "var(--ll-warning)"
                            ov_txt = "Overlay: Missing"
                        elif ov_st.hud_mode == "live":
                            ov_dot = "var(--ll-positive)"
                            ov_txt = f"Overlay: Live ({ov_st.active_app})" if ov_st.active_app else "Overlay: Live"
                        elif ov_st.hud_mode == "hidden":
                            ov_dot = "var(--ll-info)"
                            ov_txt = "Overlay: Standby (Auto-Hidden)"
                        elif ov_st.hud_mode == "capturing":
                            ov_dot = "var(--ll-info)"
                            ov_txt = "Overlay: Cloaked"
                        elif ov_st.hud_mode == "capturing_frozen":
                            ov_dot = "var(--ll-warning)"
                            ov_txt = "Overlay: Frozen"
                        elif ov_st.hud_mode == "capturing_live":
                            ov_dot = "var(--ll-positive)"
                            ov_txt = "Overlay: Capturing"
                        elif ov_st.hud_mode == "armed":
                            ov_dot = "var(--ll-warning)"
                            ov_txt = "Overlay: Armed"
                        elif ov_st.hud_mode == "standby":
                            ov_dot = "var(--ll-positive)"
                            ov_txt = "Overlay: Standby"
                        elif ov_st.running and ov_st.visible:
                            ov_dot = "var(--ll-positive)"
                            ov_txt = "Overlay: Active"
                        elif ov_st.running and ov_st.cloaked:
                            ov_dot = "var(--ll-info)"
                            ov_txt = "Overlay: Cloaked"
                        else:
                            ov_dot = "var(--ll-text-subtle)"
                            ov_txt = "Overlay: Off"

                        def _click_overlay_status() -> None:
                            if not ov_st.available:
                                toggle_capture_drawer()
                                return
                            capture_mgr.toggle_overlay_module()
                            capture_ui.refresh_deck()

                        hk_hint = f" ({s.overlay_toggle_hotkey})" if s.overlay_toggle_hotkey else ""
                        with ui.button(on_click=_click_overlay_status).props("flat dense no-caps").classes(
                            "ll-status-btn"
                        ).tooltip(
                            f"Native DirectComposition Overlay — click to Start / Stop module{hk_hint}"
                            if ov_st.available
                            else ov_st.reason
                        ):
                            with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                                ui.element("span").classes("ll-dot").style(f"background-color: {ov_dot};")
                                ui.label(ov_txt).classes("ll-num whitespace-nowrap ll-text-muted")

                    if armed_tc:
                        ui.element("span").classes("ll-status-sep")
                        with ui.button(
                            on_click=lambda cid=armed_tc["id"]: jump_to_case(cid)
                        ).props("flat dense no-caps").classes("ll-status-btn").tooltip(
                            "Jump to armed test case in Workbench"
                        ):
                            with ui.row().classes("items-center gap-1 flex-nowrap"):
                                ui.icon("bolt", size="13px").classes("ll-text-positive")
                                ui.label(f"Armed: #{armed_tc['id']} {fg_title(armed_tc)}").classes(
                                    "ll-text-positive font-medium truncate max-w-xs"
                                )
                    elif capture_mgr.is_project_root_armed():
                        arm_t_sb = capture_mgr.arm_target or {}
                        qp_sb_name = str(arm_t_sb.get("project_name") or f"Project #{arm_t_sb.get('project_id')}")
                        ui.element("span").classes("ll-status-sep")
                        with ui.row().classes("items-center gap-1 flex-nowrap px-1").tooltip(
                            "Project Root quick-armed: press capture hotkey in any 3D app to create a new case"
                        ):
                            ui.icon("bolt", size="13px").style("color: #22D3EE;")
                            ui.label(f"Quick Arm: {qp_sb_name}").classes(
                                "font-medium truncate max-w-xs"
                            ).style("color: #22D3EE;")

                with ui.row().classes("items-center gap-2 flex-nowrap shrink-0 ll-num"):
                    ui.label(
                        f"SQLite {db_info['journal_mode']} · {db_info['sample_count']:,} samples"
                    ).classes("ll-text-muted whitespace-nowrap")
                    ui.element("span").classes("ll-status-sep")
                    ui.label("Back Porch v3").classes("ll-text-subtle whitespace-nowrap")

        status_bar()
        refresh_refs["status_bar"] = guard_refreshable(status_bar)

    # --- EventBus Polling Timer (Multi-Tab Safe Sequence Ring Buffer + Coalesced Scoped Refreshes) ---
    def _focus_ingested_case(case_id: int | None) -> None:
        if case_id is None:
            return
        tc_brief = services.get_test_case_brief(case_id)
        if not tc_brief or int(tc_brief["project_id"]) != state["project_id"]:
            return
        wb = ensure_wb_state(state, state["project_id"])
        wb["collapsed_cases"].discard(int(case_id))
        wb["sel"] = {"level": 2, "group_key": wb["sel"].get("group_key"), "case_id": int(case_id), "run_id": None}

    def drain_capture_events() -> None:
        new_seq, events = capture_mgr.events_since(state["last_event_seq"])
        if not events:
            post_run_coalescer.tick()
            if capture_mgr.standalone_bridge_snapshot().active:
                capture_ui.refresh_live_progress()
            return
        state["last_event_seq"] = new_seq

        need_deck_refresh = False
        need_progress_refresh = False
        osltt_live_events: list[dict[str, Any]] = []

        for ev in events:
            if ev.get("type") == "source_status_changed":
                need_deck_refresh = True
                continue
            src = ev.get("source")
            kind = ev.get("kind")

            if src == "WATCHER":
                msg = ev.get("message")
                if msg:
                    ui.notify(msg, type=ev.get("level", "info"))
                if ev.get("refresh"):
                    cid_raw = ev.get("case_id")
                    cid_val = int(cid_raw) if cid_raw is not None else (
                        int(capture_mgr.armed_case_id) if capture_mgr.armed_case_id is not None else None
                    )
                    ingest_src = str(ev.get("ingest_source") or "")
                    awaiting_bridge = bool(ev.get("awaiting_bridge"))
                    pair_done = ingest_src == "PRESENTMON_BRIDGE" or bool(ev.get("paired"))
                    is_quick_cap = bool(ev.get("quick_capture")) or bool(ev.get("structural"))
                    post_run_coalescer.request(
                        case_id=cid_val,
                        structural=is_quick_cap,
                        deck_refresh=True,
                        focus_case=not is_quick_cap,
                        awaiting_pair=awaiting_bridge,
                        pair_completed=pair_done,
                    )
                else:
                    if kind in ("bridge_empty", "bridge_error", "bridge_aborted"):
                        post_run_coalescer.notify_pair_ended()
                    need_deck_refresh = True
            elif src == "OSLTT_SERIAL":
                if kind in ("armed", "running", "shot", "aborted", "run_empty", "disconnected", "run_saved"):
                    osltt_live_events.append(ev)
                if kind == "shot":
                    need_progress_refresh = True
                elif kind in ("connected", "disconnected", "device_info", "armed", "running", "aborted"):
                    need_deck_refresh = True
                elif kind == "run_saved":
                    cid_raw = ev.get("test_case_id")
                    cid_val = int(cid_raw) if cid_raw is not None else None
                    bridge_stopping = (
                        capture_mgr.bridge.is_active()
                        and cid_val is not None
                        and capture_mgr.bridge.snapshot().case_id == cid_val
                    )
                    post_run_coalescer.request(
                        case_id=cid_val,
                        deck_refresh=True,
                        focus_case=True,
                        awaiting_pair=bridge_stopping,
                    )
                elif kind == "run_empty":
                    ui.notify(
                        f"OSLTT run ended with 0 valid shots ({ev.get('failed_shots', 0)} missed). Check sensor alignment.",
                        type="warning",
                    )
                    post_run_coalescer.notify_pair_ended()
                    need_deck_refresh = True
                elif kind in ("error", "warning"):
                    ui.notify(ev.get("message") or "OSLTT notice", type="negative" if kind == "error" else "warning")
                    need_deck_refresh = True
            elif src == "PM_BRIDGE":
                if kind in ("recording", "standalone_tick"):
                    need_progress_refresh = True
                elif kind in ("started", "session_open", "waiting_for_process", "waiting_for_frames", "locked", "recording_started", "stopped_event", "finished"):
                    if kind == "finished":
                        post_run_coalescer.notify_pair_ended()
                    need_deck_refresh = True
                    if kind == "locked":
                        fps_txt = f" @ {ev['lock_fps']:.0f} FPS" if ev.get("lock_fps") else ""
                        if ev.get("wait_for_start"):
                            ui.notify(f"PresentMon Bridge locked{fps_txt} — press OSLTT button to start recording!", type="positive")
                        else:
                            ui.notify(f"PresentMon Bridge locked & recording{fps_txt}", type="positive")
                elif kind == "error":
                    ui.notify(ev.get("message") or "PresentMon Bridge error", type="negative")
                    post_run_coalescer.notify_pair_ended()
                    need_deck_refresh = True
            elif src == "OVERLAY":
                need_deck_refresh = True
            elif src == "AUTO_CONVERGE":
                if ev.get("notify") and ev.get("message"):
                    ui.notify(ev["message"], type=ev.get("level", "info"))
                if ev.get("refresh"):
                    cid_raw = ev.get("case_id")
                    post_run_coalescer.request(
                        case_id=int(cid_raw) if cid_raw is not None else None,
                        deck_refresh=True,
                        focus_case=True,
                    )
                elif kind in ("started", "finished"):
                    need_deck_refresh = True
                else:
                    need_progress_refresh = True

        if osltt_live_events and state["active_tab"] == "workbench":
            wb_h_live = active_wb_handles["handles"]
            if wb_h_live is not None and wb_h_live.project_id == state["project_id"]:
                wb_h_live.on_osltt_live_event(osltt_live_events)

        flushed = post_run_coalescer.tick()
        if not flushed:
            if post_run_coalescer.has_pending:
                # While waiting for paired bridge completion, only repaint the tiny live strip (no full drawer/tree rebuild).
                if need_deck_refresh or need_progress_refresh:
                    capture_ui.refresh_live_progress()
            elif need_deck_refresh:
                capture_ui.refresh_deck()
            elif need_progress_refresh:
                capture_ui.refresh_live_progress()

    ui.timer(0.15, drain_capture_events)

    # --- Tab 1: Projects Portfolio & Release Curation ---
    def _render_projects_tab() -> None:
        active_wb_handles["handles"] = None
        render_projects_tab(
            state,
            on_select_project=lambda pid, open_wb: (select_project(pid, open_workbench=open_wb), _safe_status_bar()),
            on_data_changed=refresh_all,
            on_delete_project=delete_project,
        )

    # --- Tab 2: Master-Detail Workbench (Outliner + 3-Level ECharts Analytics) ---
    def _render_workbench_tab(proj: dict[str, Any] | None) -> None:
        if not proj:
            active_wb_handles["handles"] = None
            with ui.column().classes("w-full items-center justify-center py-20 gap-3"):
                ui.icon("folder_open", size="36px").classes("ll-text-subtle")
                ui.label("Select or create a project to get started.").classes("text-sm ll-text-muted")
                ui.button("Create Project", icon="add", on_click=open_new_project_dialog).props(
                    "dense no-caps"
                ).classes("ll-btn-primary text-xs px-3.5")
            return

        active_wb_handles["handles"] = render_workbench(
            proj,
            state,
            capture_mgr,
            on_data_changed=refresh_all,
            on_smart_arm=capture_ui.smart_arm_case,
            on_smart_arm_project_root=capture_ui.smart_arm_project_root,
            on_send_to_studio=send_group_to_studio,
            on_case_mutated=refresh_case_scoped,
            on_add_to_compare=add_to_compare,
        )

    # --- Tab 3: Interactive Compare (Cases + Runs across Bars, Lines/L-Shapes, Variances, Dist, Waveforms) ---
    def _render_compare_tab() -> None:
        active_wb_handles["handles"] = None
        render_compare_tab(
            state,
            active_project_id=state["project_id"],
            dark_mode=state["dark_mode"],
            ui_density=state.get("ui_density", "comfortable"),
        )

    # --- Tab 3: Chart Studio (Full-Viewport 3-Column Matplotlib Workspace — Zero Feature Loss) ---
    def _render_chart_studio_tab(proj: dict[str, Any] | None) -> None:
        active_wb_handles["handles"] = None
        if not proj:
            with ui.column().classes("w-full items-center justify-center py-20 gap-2"):
                ui.icon("bar_chart", size="36px").classes("ll-text-subtle")
                ui.label("Select or create a project to open Chart Studio.").classes("text-sm ll-text-muted")
            return

        proj_id = int(proj["id"])
        focus_ids = state.pop("studio_focus_case_ids", None)
        init_chart_type = state.pop("studio_initial_chart_type", None)
        studio_session = state["studio_sessions"].setdefault(proj_id, {})

        def _mount_workspace(
            ref_data: dict[str, list[dict[str, Any]]],
            cases: list[dict[str, Any]],
            omnibus: dict[str, Any] | None,
        ) -> None:
            initial_excluded: set[int] | None = None
            if focus_ids:
                measured_ids = {int(c["id"]) for c in cases if is_case_measured(c)}
                if measured_ids & focus_ids:
                    initial_excluded = measured_ids - focus_ids
            render_chart_studio_workspace(
                proj,
                cases,
                ref_data,
                omnibus=omnibus,
                dark_mode=state["dark_mode"],
                ui_density=state.get("ui_density", "comfortable"),
                height_css="calc(100vh - 70px)",
                initial_excluded_ids=initial_excluded,
                initial_chart_type=init_chart_type,
                session_store=studio_session,
            )

        # Hot-cache fast path (~0.3 ms): mount immediately with zero flicker
        if services.is_project_summary_cached(proj_id):
            ref_data = services.get_reference_data()
            cases, omnibus = services.list_test_cases_with_stats(proj_id)
            _mount_workspace(ref_data, cases, omnibus)
            return

        # Cold-cache non-blocking path: paint loading frame immediately and compute off-thread
        studio_host = ui.column().classes("w-full gap-0 p-0")
        with studio_host:
            with ui.column().classes("w-full items-center justify-center py-24 gap-3"):
                ui.spinner(size="md", color="primary")
                ui.label(f"Loading {proj['name']} summaries for Chart Studio…").classes(
                    "text-xs ll-text-muted"
                )

        def _load_cold_payload() -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], dict[str, Any]]:
            rd = services.get_reference_data()
            cs, om = services.list_test_cases_with_stats(proj_id)
            return rd, cs, om

        async def _hydrate_studio() -> None:
            try:
                ref_data, cases, omnibus = await run.io_bound(_load_cold_payload)
            except Exception as exc:
                if not studio_host.is_deleted:
                    studio_host.clear()
                    with studio_host:
                        ui.label(f"Failed to load Chart Studio: {exc}").classes("text-xs ll-text-danger p-6")
                return
            if studio_host.is_deleted or state["active_tab"] != "chart_studio" or state["project_id"] != proj_id:
                return
            studio_host.clear()
            with studio_host:
                _mount_workspace(ref_data, cases, omnibus)

        background_tasks.create(_hydrate_studio())

    # --- Tab 4: Library & DB ---
    def _render_library_tab() -> None:
        active_wb_handles["handles"] = None
        render_refs_workspace(
            on_changed=refresh_all,
            height_css="calc(100vh - 70px)",
            session_store=state["library_state"],
        )

    # --- Main Content Switcher ---
    @ui.refreshable
    def main_view() -> None:
        proj = next((p for p in state["projects"] if p["id"] == state["project_id"]), None)
        tab = state["active_tab"]
        if tab == "projects":
            _render_projects_tab()
        elif tab == "compare":
            _render_compare_tab()
        elif tab == "chart_studio":
            _render_chart_studio_tab(proj)
        elif tab == "library":
            _render_library_tab()
        else:
            _render_workbench_tab(proj)

    main_view()
    refresh_refs["main_view"] = guard_refreshable(main_view)


@dataclass(frozen=True)
class LaunchConfig:
    native: bool
    port: int
    host: str | None
    reload: bool
    devtools: bool
    window_size: tuple[int, int] | None
    favicon: Path | None
    window_maximized: bool = False
    webview_gpu: bool = False
    fallback_reason: str | None = None
    port_fallback_note: str | None = None


def _parse_window_dim(raw: Any, default: int, minimum: int, maximum: int) -> int:
    """Parse a positive integer window dimension and clamp it to ``[minimum, maximum]``."""
    if raw is None or isinstance(raw, bool):
        return default
    try:
        if isinstance(raw, int):
            val = raw
        elif isinstance(raw, float):
            if not math.isfinite(raw):
                return default
            val = int(round(raw))
        elif isinstance(raw, str):
            text = raw.strip()
            if not text:
                return default
            fval = float(text)
            if not math.isfinite(fval):
                return default
            val = int(round(fval))
        else:
            return default
    except (TypeError, ValueError):
        return default
    if val <= 0:
        return default
    return max(minimum, min(maximum, val))


def _clamp_window_size(width: int, height: int) -> tuple[int, int]:
    return (
        max(DEFAULT_NATIVE_MIN_SIZE[0], min(MAX_NATIVE_WINDOW_SIZE[0], int(width))),
        max(DEFAULT_NATIVE_MIN_SIZE[1], min(MAX_NATIVE_WINDOW_SIZE[1], int(height))),
    )


def load_native_window_state(
    settings_path: Path | str | None = None,
) -> tuple[tuple[int, int], bool]:
    """Load persisted native window ``((width, height), maximized)`` from ``lab_settings.json``."""
    raw = read_settings_file(settings_path)
    width = _parse_window_dim(
        raw.get(_WINDOW_WIDTH_KEY),
        DEFAULT_NATIVE_WINDOW_SIZE[0],
        DEFAULT_NATIVE_MIN_SIZE[0],
        MAX_NATIVE_WINDOW_SIZE[0],
    )
    height = _parse_window_dim(
        raw.get(_WINDOW_HEIGHT_KEY),
        DEFAULT_NATIVE_WINDOW_SIZE[1],
        DEFAULT_NATIVE_MIN_SIZE[1],
        MAX_NATIVE_WINDOW_SIZE[1],
    )
    maximized = raw.get(_WINDOW_MAXIMIZED_KEY) is True
    return (width, height), maximized


def save_native_window_state(
    width: int,
    height: int,
    *,
    maximized: bool = False,
    settings_path: Path | str | None = None,
) -> bool:
    """Persist native window dimensions and maximized state to ``lab_settings.json``."""
    clamped_w, clamped_h = _clamp_window_size(width, height)
    try:
        update_settings_file(
            {
                _WINDOW_WIDTH_KEY: clamped_w,
                _WINDOW_HEIGHT_KEY: clamped_h,
                _WINDOW_MAXIMIZED_KEY: bool(maximized),
            },
            settings_path=settings_path,
        )
        return True
    except (OSError, ValueError):
        return False


class NativeWindowStateTracker:
    """Track native window resize/maximize transitions and persist debounced updates."""

    def __init__(
        self,
        initial_size: tuple[int, int],
        *,
        initial_maximized: bool = False,
        settings_path: Path | str | None = None,
        debounce_s: float = _WINDOW_SAVE_DEBOUNCE_S,
        persist_fn: Callable[[int, int, bool], Any] | None = None,
    ) -> None:
        w, h = _clamp_window_size(initial_size[0], initial_size[1])
        self._width = w
        self._height = h
        self._maximized = bool(initial_maximized)
        self._minimized = False
        self._dirty = False
        self._settings_path = settings_path
        self._debounce_s = max(0.0, float(debounce_s))
        self._persist_fn = persist_fn
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._timer: threading.Timer | None = None

    @property
    def state(self) -> tuple[int, int, bool]:
        with self._lock:
            return (self._width, self._height, self._maximized)

    def _schedule_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._debounce_s <= 0.0:
            return
        timer = threading.Timer(self._debounce_s, self.flush)
        timer.daemon = True
        self._timer = timer
        timer.start()

    def on_resized(self, width: Any, height: Any) -> None:
        if width is None or height is None or isinstance(width, bool) or isinstance(height, bool):
            return
        try:
            fw = float(width)
            fh = float(height)
            if not (math.isfinite(fw) and math.isfinite(fh)):
                return
            raw_w = int(round(fw))
            raw_h = int(round(fh))
        except (TypeError, ValueError, OverflowError):
            return
        if raw_w < _MIN_VALID_WINDOW_EVENT_DIM or raw_h < _MIN_VALID_WINDOW_EVENT_DIM:
            return

        flush_now = False
        with self._lock:
            if self._maximized or self._minimized:
                return
            clamped_w, clamped_h = _clamp_window_size(raw_w, raw_h)
            if abs(clamped_w - self._width) <= 1 and abs(clamped_h - self._height) <= 1:
                return
            self._width = clamped_w
            self._height = clamped_h
            self._dirty = True
            if self._debounce_s <= 0.0:
                flush_now = True
            else:
                self._schedule_locked()
        if flush_now:
            self.flush()

    def on_maximized(self) -> None:
        flush_now = False
        with self._lock:
            self._minimized = False
            if self._maximized:
                return
            self._maximized = True
            self._dirty = True
            if self._debounce_s <= 0.0:
                flush_now = True
            else:
                self._schedule_locked()
        if flush_now:
            self.flush()

    def on_minimized(self) -> None:
        with self._lock:
            self._minimized = True

    def on_restored(self) -> None:
        flush_now = False
        with self._lock:
            was_maximized = self._maximized
            self._minimized = False
            self._maximized = False
            if not was_maximized:
                return
            self._dirty = True
            if self._debounce_s <= 0.0:
                flush_now = True
            else:
                self._schedule_locked()
        if flush_now:
            self.flush()

    def on_closed(self) -> None:
        self.flush()

    def flush(self) -> bool:
        with self._write_lock:
            with self._lock:
                if self._timer is not None:
                    self._timer.cancel()
                    self._timer = None
                if not self._dirty:
                    return False
                width = self._width
                height = self._height
                maximized = self._maximized
                self._dirty = False

            if self._persist_fn is not None:
                self._persist_fn(width, height, maximized)
                return True
            return save_native_window_state(
                width,
                height,
                maximized=maximized,
                settings_path=self._settings_path,
            )


def _on_native_window_resized(e: Any) -> None:
    tracker = _WINDOW_TRACKER
    if tracker is None:
        return
    args = getattr(e, "args", None)
    if isinstance(args, dict):
        tracker.on_resized(args.get("width"), args.get("height"))


def _on_native_window_maximized(_e: Any = None) -> None:
    tracker = _WINDOW_TRACKER
    if tracker is not None:
        tracker.on_maximized()


def _on_native_window_minimized(_e: Any = None) -> None:
    tracker = _WINDOW_TRACKER
    if tracker is not None:
        tracker.on_minimized()


def _on_native_window_restored(_e: Any = None) -> None:
    tracker = _WINDOW_TRACKER
    if tracker is not None:
        tracker.on_restored()


def _on_native_window_closed(_e: Any = None) -> None:
    tracker = _WINDOW_TRACKER
    if tracker is not None:
        tracker.on_closed()


def _attach_native_window_tracker(tracker: NativeWindowStateTracker | None) -> None:
    global _WINDOW_TRACKER, _NATIVE_WINDOW_EVENTS_REGISTERED
    _WINDOW_TRACKER = tracker
    if tracker is not None and not _NATIVE_WINDOW_EVENTS_REGISTERED:
        app.native.on("resized", _on_native_window_resized)
        app.native.on("maximized", _on_native_window_maximized)
        app.native.on("minimized", _on_native_window_minimized)
        app.native.on("restored", _on_native_window_restored)
        app.native.on("closed", _on_native_window_closed)
        _NATIVE_WINDOW_EVENTS_REGISTERED = True


def can_use_native_mode(
    *,
    platform_name: str | None = None,
    import_fn: Callable[[str], Any] | None = None,
) -> tuple[bool, str]:
    """Return ``(True, 'ok')`` if pywebview and its platform backend can be imported cleanly."""
    plat = platform_name if platform_name is not None else sys.platform
    importer = importlib.import_module if import_fn is None else import_fn

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            importer("webview")
    except Exception as exc:
        return False, f"pywebview is unavailable ({exc}); install with `pip install pywebview`"

    if plat.startswith("linux"):
        try:
            importer("PySide6.QtWebEngineWidgets")
        except Exception as exc:
            return (
                False,
                f"PySide6 QtWebEngine is unavailable ({exc}); install with `pip install 'pywebview[pyside6]'`",
            )

    return True, "ok"


def _is_port_available(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
            return True
    except OSError:
        return False


def _resolve_favicon(native_mode: bool, *, platform_name: str | None = None) -> Path | None:
    plat = platform_name if platform_name is not None else sys.platform
    if native_mode and plat == "win32" and _FAVICON_ICO_PATH.is_file():
        return _FAVICON_ICO_PATH
    if _FAVICON_PATH.is_file():
        return _FAVICON_PATH
    if _FAVICON_ICO_PATH.is_file():
        return _FAVICON_ICO_PATH
    return None


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="back-porch",
        description="Back Porch v3.0 — local PC game benchmarking workbench.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--native",
        action="store_true",
        help="Force desktop window mode via pywebview (default when available).",
    )
    mode_group.add_argument(
        "--browser",
        action="store_true",
        help="Open in your default web browser instead of a native desktop window.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"HTTP server port (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--devtools",
        action="store_true",
        help="Enable webview DevTools in native desktop mode (sets BACK_PORCH_DEVTOOLS=1).",
    )
    parser.add_argument(
        "--webview-gpu",
        action="store_true",
        help="Enable GPU acceleration in Windows WebView2 (opt out of default --disable-gpu software rendering).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable NiceGUI auto-reload (honored in --browser mode only; forced off in native mode).",
    )
    args = parser.parse_args(argv)
    if not (1 <= int(args.port) <= 65535):
        parser.error(f"--port must be between 1 and 65535 (got {args.port})")
    return args


def resolve_launch_config(
    args: argparse.Namespace,
    *,
    platform_name: str | None = None,
    native_check: Callable[[], tuple[bool, str]] | None = None,
    port_available_fn: Callable[[str, int], bool] | None = None,
    find_open_port_fn: Callable[[], int] | None = None,
    settings_path: Path | str | None = None,
) -> LaunchConfig:
    """Resolve effective native/browser launch settings from CLI flags and environment variables."""
    plat = platform_name if platform_name is not None else sys.platform
    devtools = bool(args.devtools) or get_env_bool("DEVTOOLS", default=False)
    webview_gpu = bool(getattr(args, "webview_gpu", False)) or get_env_bool("WEBVIEW_GPU", default=False)

    if args.browser:
        want_native = False
        explicit_native = False
    elif args.native:
        want_native = True
        explicit_native = True
    elif get_env_bool("BROWSER", default=False):
        want_native = False
        explicit_native = False
    else:
        want_native = True
        explicit_native = False

    fallback_reason: str | None = None
    if want_native:
        check_fn = native_check if native_check is not None else (lambda: can_use_native_mode(platform_name=plat))
        native_ok, reason = check_fn()
        if native_ok:
            use_native = True
        elif explicit_native:
            raise RuntimeError(f"Native desktop mode requested via --native, but unavailable: {reason}")
        else:
            use_native = False
            fallback_reason = reason
    else:
        use_native = False

    requested_reload = bool(args.reload) or get_env_bool("RELOAD", default=False)
    reload_enabled = False if use_native else requested_reload

    resolved_port = int(args.port)
    port_fallback_note: str | None = None
    if use_native:
        host: str | None = DEFAULT_NATIVE_HOST
        check_port = port_available_fn if port_available_fn is not None else _is_port_available
        if not check_port(DEFAULT_NATIVE_HOST, resolved_port):
            finder = find_open_port_fn if find_open_port_fn is not None else nicegui_native.find_open_port
            alt_port = int(finder())
            port_fallback_note = f"Port {resolved_port} is already in use; using open port {alt_port} for native mode."
            resolved_port = alt_port
    else:
        host = None

    if use_native:
        window_size, window_maximized = load_native_window_state(settings_path)
    else:
        window_size = None
        window_maximized = False

    return LaunchConfig(
        native=use_native,
        port=resolved_port,
        host=host,
        reload=reload_enabled,
        devtools=devtools,
        window_size=window_size,
        window_maximized=window_maximized,
        favicon=_resolve_favicon(use_native, platform_name=plat),
        webview_gpu=webview_gpu,
        fallback_reason=fallback_reason,
        port_fallback_note=port_fallback_note,
    )


def _startup_backend() -> None:
    """Initialize SQLite schema, sync reference catalog, and mount bundled fonts once per server process."""
    active_db = resolve_db_path()
    init_db(active_db)
    try:
        cat_sync = sync_catalog_db(active_db, force=False)
        if not cat_sync.get("skipped") and (cat_sync.get("added") or cat_sync.get("updated")):
            print(
                f"[Catalog] Synced reference catalog: {cat_sync['added']} added, "
                f"{cat_sync['updated']} updated ({cat_sync['unchanged']} unchanged)."
            )
    except Exception as cat_exc:
        print(f"[Catalog] WARNING: Startup catalog sync skipped due to error: {cat_exc}")
    register_static_fonts(app)


def _shutdown_backend() -> None:
    """Flush persisted native window state and stop CaptureManager cleanly."""
    tracker = _WINDOW_TRACKER
    if tracker is not None:
        tracker.flush()
    shutdown_capture_manager()


def _register_lifecycle_hooks() -> None:
    global _LIFECYCLE_REGISTERED
    if _LIFECYCLE_REGISTERED:
        return
    app.on_startup(_startup_backend)
    app.on_shutdown(_shutdown_backend)
    _LIFECYCLE_REGISTERED = True


def main(argv: list[str] | None = None) -> int:
    is_reload_worker = __name__ == "__mp_main__" and os.environ.get(_RELOAD_WORKER_ENV) == "1"
    args = parse_cli_args(argv)
    try:
        cfg = resolve_launch_config(
            args,
            port_available_fn=(lambda _h, _p: True) if is_reload_worker else None,
        )
    except RuntimeError as exc:
        print(f"[Back Porch] ERROR: {exc}", file=sys.stderr)
        return 1

    if cfg.devtools:
        os.environ["BACK_PORCH_DEVTOOLS"] = "1"
    if cfg.webview_gpu:
        os.environ["BACK_PORCH_WEBVIEW_GPU"] = "1"
        _revoke_auto_webview2_disable_gpu()
    configure_webview2_env(enable_gpu=cfg.webview_gpu)
    configure_native_app(devtools=cfg.devtools)
    _register_lifecycle_hooks()

    if not is_reload_worker:
        if cfg.fallback_reason:
            print(f"[Back Porch] Native desktop mode unavailable ({cfg.fallback_reason}); falling back to browser mode.")
        if cfg.port_fallback_note:
            print(f"[Back Porch] {cfg.port_fallback_note}")
        if cfg.native and (args.reload or get_env_bool("RELOAD", default=False)):
            print("[Back Porch] Auto-reload is disabled in native desktop mode (use --browser --reload for UI dev).")
        active_db = resolve_db_path()
        mode_label = "Desktop App (native)" if cfg.native else "Browser"
        display_host = cfg.host or "localhost"
        print(f"Back Porch v3.0 | {mode_label} | DB: {active_db.name} | http://{display_host}:{cfg.port}")

    if cfg.reload:
        os.environ[_RELOAD_WORKER_ENV] = "1"
    else:
        os.environ.pop(_RELOAD_WORKER_ENV, None)

    run_kwargs: dict[str, Any] = {
        "title": "Back Porch",
        "favicon": cfg.favicon,
        "port": cfg.port,
        "reload": cfg.reload,
        "native": cfg.native,
    }
    if cfg.native:
        if cfg.window_maximized:
            app.native.window_args["maximized"] = True
        else:
            app.native.window_args.pop("maximized", None)
        _attach_native_window_tracker(
            NativeWindowStateTracker(
                cfg.window_size or DEFAULT_NATIVE_WINDOW_SIZE,
                initial_maximized=cfg.window_maximized,
            )
        )
        run_kwargs["window_size"] = cfg.window_size
        run_kwargs["host"] = cfg.host or DEFAULT_NATIVE_HOST
    else:
        app.native.window_args.pop("maximized", None)
        _attach_native_window_tracker(None)
        if cfg.host is not None:
            run_kwargs["host"] = cfg.host

    ui.run(**run_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
elif __name__ == "__mp_main__" and os.environ.get(_RELOAD_WORKER_ENV) == "1":
    main()
