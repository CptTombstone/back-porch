from __future__ import annotations

import os
from typing import Any

from nicegui import app, background_tasks, run, ui

from capture.watcher import CaptureSettings, get_capture_manager
from db import init_db
import publish_release as release_exporter
import services
from ui.capture_deck import create_capture_drawer
from ui.chart_studio import render_chart_studio_workspace
from ui.helpers import confirm_dialog, fg_title
from ui.refs_dialog import render_refs_workspace
from ui.theme import apply_density_js, install_theme, normalize_ui_density, register_static_fonts
from ui.workbench import ensure_wb_state, render_workbench


_NAV_TABS: tuple[tuple[str, str], ...] = (
    ("projects", "1. Projects"),
    ("workbench", "2. Workbench"),
    ("chart_studio", "3. Chart Studio"),
    ("library", "4. Library & DB"),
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
        "last_event_seq": capture_mgr.latest_event_seq(),
    }
    if state["projects"]:
        state["project_id"] = state["projects"][0]["id"]

    right_drawer: Any = None

    def set_capture_drawer(open_flag: bool) -> None:
        state["capture_drawer_open"] = bool(open_flag)
        if right_drawer is not None:
            right_drawer.set_value(state["capture_drawer_open"])
        capture_ui.render_header_button.refresh()

    def toggle_capture_drawer() -> None:
        set_capture_drawer(not state["capture_drawer_open"])

    def switch_tab(tab_id: str) -> None:
        if state["active_tab"] == tab_id:
            return
        if tab_id != "chart_studio":
            state["studio_focus_case_ids"] = None
        state["active_tab"] = tab_id
        nav_tabs.refresh()
        main_view.refresh()

    def select_project(pid: int | None, *, open_workbench: bool = False) -> None:
        if pid is None:
            return
        state["project_id"] = int(pid)
        state["last_template"] = None
        state["studio_focus_case_ids"] = None
        if open_workbench:
            state["active_tab"] = "workbench"
            nav_tabs.refresh()
        header_project_select.refresh()
        main_view.refresh()

    def refresh_all() -> None:
        state["projects"] = services.list_projects()
        state["db_status"] = services.get_db_status_summary()
        valid_pids = {int(p["id"]) for p in state["projects"]}
        for stale_pid in [pid for pid in state["studio_sessions"] if pid not in valid_pids]:
            del state["studio_sessions"][stale_pid]
        if state["project_id"] and not any(p["id"] == state["project_id"] for p in state["projects"]):
            state["project_id"] = state["projects"][0]["id"] if state["projects"] else None
        elif state["project_id"] is None and state["projects"]:
            state["project_id"] = state["projects"][0]["id"]
        header_project_select.refresh()
        capture_ui.refresh_deck()
        status_bar.refresh()
        main_view.refresh()

    def toggle_theme() -> None:
        state["dark_mode"] = not state["dark_mode"]
        dark_ctrl.set_value(state["dark_mode"])
        theme_toggle_btn.refresh()
        main_view.refresh()

    def toggle_density() -> None:
        new_density = "compact" if state["ui_density"] == "comfortable" else "comfortable"
        state["ui_density"] = new_density
        updated = CaptureSettings(**{**capture_mgr.settings.__dict__, "ui_density": new_density})
        capture_mgr.update_settings(updated)
        ui.run_javascript(apply_density_js(new_density))
        if right_drawer is not None:
            right_drawer.props(f"width={400 if new_density == 'comfortable' else 340} breakpoint=1200")
        density_toggle_btn.refresh()
        main_view.refresh()

    def jump_to_case(cid: int) -> None:
        tc_brief = services.get_test_case_brief(cid)
        if tc_brief and tc_brief.get("project_id") != state["project_id"]:
            state["project_id"] = int(tc_brief["project_id"])
            header_project_select.refresh()
        wb = ensure_wb_state(state, state["project_id"])
        wb["collapsed_cases"].discard(int(cid))
        wb["sel"] = {"level": 2, "group_key": wb["sel"].get("group_key"), "case_id": int(cid), "run_id": None}
        state["active_tab"] = "workbench"
        nav_tabs.refresh()
        main_view.refresh()

    def send_group_to_studio(visible_case_ids: list[int], *, chart_type: str | None = None) -> None:
        state["studio_focus_case_ids"] = set(int(i) for i in visible_case_ids) if visible_case_ids else None
        state["studio_initial_chart_type"] = chart_type
        state["active_tab"] = "chart_studio"
        nav_tabs.refresh()
        main_view.refresh()
        target_lbl = "Pareto Frontier" if chart_type == "pareto" else "Chart Studio"
        ui.notify(f"Loaded {len(visible_case_ids)} case(s) into {target_lbl}", type="info")

    def open_project_dialog(editing_proj: dict[str, Any] | None = None) -> None:
        is_edit = editing_proj is not None
        with ui.dialog() as dlg, ui.card().classes("ll-dialog w-full max-w-md p-5 gap-3"):
            with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
                ui.label(f"Edit Project #{editing_proj['id']}" if is_edit else "New Project").classes(
                    "text-base font-semibold ll-text"
                )
                ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

            name_in = ui.input("Name *", value=(editing_proj or {}).get("name") or "").props("dense outlined").classes("w-full")
            desc_in = ui.textarea("Description", value=(editing_proj or {}).get("description") or "").props(
                "dense outlined rows=2"
            ).classes("w-full")
            with ui.row().classes("w-full gap-3"):
                runs_in = ui.number(
                    "Target Runs / Case", value=(editing_proj or {}).get("target_runs_per_case", 3), min=1
                ).props("dense outlined").classes("flex-1")
                shots_in = ui.number(
                    "Min Valid Shots / Run", value=(editing_proj or {}).get("min_valid_shots_per_run", 30), min=1
                ).props("dense outlined").classes("flex-1")

            def save_proj() -> None:
                name_val = (name_in.value or "").strip()
                if not name_val:
                    ui.notify("Project name is required", type="warning")
                    return
                t_runs = max(1, int(runs_in.value or 3))
                m_shots = max(1, int(shots_in.value or 30))
                if is_edit:
                    services.update_project(
                        int(editing_proj["id"]),
                        name=name_val,
                        description=desc_in.value,
                        target_runs_per_case=t_runs,
                        min_valid_shots_per_run=m_shots,
                    )
                    dlg.close()
                    ui.notify(f'Updated project "{name_val}"', type="positive")
                    refresh_all()
                else:
                    pid = services.create_project(
                        name=name_val,
                        description=desc_in.value,
                        target_runs_per_case=t_runs,
                        min_valid_shots_per_run=m_shots,
                    )
                    dlg.close()
                    state["projects"] = services.list_projects()
                    select_project(pid, open_workbench=True)
                    status_bar.refresh()

            with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
                ui.button("Save Changes" if is_edit else "Create Project", on_click=save_proj).props(
                    "dense no-caps"
                ).classes("ll-btn-primary px-3.5")

        dlg.open()

    def open_new_project_dialog() -> None:
        open_project_dialog(None)

    def open_publish_release_dialog() -> None:
        published = [p for p in state["projects"] if p.get("is_published")]
        total_cases = sum(int(p.get("test_case_count") or 0) for p in published)
        total_runs = sum(int(p.get("run_count") or 0) for p in published)

        with ui.dialog() as dlg, ui.card().classes("ll-dialog w-full max-w-lg p-5 gap-3"):
            with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
                ui.label("Publish Cumulative Release ZIP").classes("text-base font-semibold ll-text")
                ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

            if not published:
                with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-warn text-xs"):
                    ui.icon("warning_amber", size="16px").classes("ll-text-warning shrink-0")
                    ui.label("No projects are marked Publish yet. Check at least one project in the table first.").classes(
                        "ll-text"
                    )
                with ui.row().classes("w-full justify-end pt-2 ll-divider-t"):
                    ui.button("Close", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
                dlg.open()
                return

            with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-ok text-xs"):
                ui.icon("inventory_2", size="16px").classes("ll-text-positive shrink-0")
                ui.label(
                    f"Cumulative Bundle: {len(published)} published project(s) · {total_cases} cases · {total_runs} runs"
                ).classes("ll-text font-medium ll-num")

            with ui.column().classes("w-full gap-0.5 text-xs ll-text-muted"):
                ui.label("Included Projects (is_published = 1)").classes("ll-section-label mb-1")
                for p in published:
                    ui.label(f"• {p['name']} ({p['test_case_count']} cases, {p.get('run_count', 0)} runs)").classes("ll-text")

            tag_in = ui.input("Release Tag *", value="dataset-v1", placeholder="e.g. dataset-v1").props(
                "dense outlined"
            ).classes("w-full ll-num")
            notes_in = ui.textarea(
                "Release Notes (optional)", placeholder="Summary of hardware rig, display/cap settings, and tested games"
            ).props("dense outlined rows=2").classes("w-full")
            raw_chk = ui.checkbox(
                "Include matched raw PresentMon / CapFrameX watch-folder captures", value=True
            ).props("dense").classes("text-xs ll-text")

            status_lbl = ui.label("").classes("text-xs ll-text-muted ll-num")
            status_lbl.set_visibility(False)

            async def generate_zip() -> None:
                tag_val = (tag_in.value or "").strip()
                if not tag_val:
                    ui.notify("Release tag is required", type="warning")
                    return
                gen_btn.disable()
                status_lbl.text = "Building compacted SQLite snapshot, CSVs, and ZIP archive..."
                status_lbl.set_visibility(True)
                try:
                    out_path = await run.io_bound(
                        release_exporter.publish_release,
                        tag_val,
                        include_raw_captures=bool(raw_chk.value),
                        notes=(notes_in.value or "").strip(),
                    )
                    ui.notify(f"Exported {out_path.name} ({out_path.stat().st_size / (1024 * 1024):.1f} MB)", type="positive")
                    dlg.close()
                except Exception as exc:
                    ui.notify(f"Release export failed: {exc}", type="negative")
                    status_lbl.text = f"Error: {exc}"
                    gen_btn.enable()

            with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
                gen_btn = ui.button("Generate Release ZIP", icon="archive", on_click=generate_zip).props(
                    "dense no-caps"
                ).classes("ll-btn-primary px-3.5")

        dlg.open()

    def delete_project(proj: dict[str, Any]) -> None:
        def _do_delete() -> None:
            services.delete_project(proj["id"])
            refresh_all()

        confirm_dialog(f'Delete project "{proj["name"]}" and all its test cases?', _do_delete)

    capture_ui = create_capture_drawer(
        capture_mgr,
        state,
        on_workspace_refresh=lambda: main_view.refresh(),
        on_status_refresh=lambda: status_bar.refresh(),
        on_toggle_drawer=toggle_capture_drawer,
        on_set_drawer=set_capture_drawer,
        on_jump_to_case=jump_to_case,
    )

    # --- 1. Top Header Bar (44px, #1976D2, 4 Primary Navigation Tabs + Global Controls) ---
    with ui.header().classes("ll-header items-center justify-between flex-nowrap"):
        with ui.row().classes("items-center gap-0 flex-nowrap h-full"):
            with ui.row().classes("items-center gap-1.5 pr-3 mr-1 flex-nowrap"):
                ui.icon("show_chart", size="18px").classes("text-white")
                ui.label("Latency Lab").classes("text-sm font-semibold tracking-tight text-white whitespace-nowrap")

            @ui.refreshable
            def nav_tabs() -> None:
                with ui.row().classes("items-center gap-0 flex-nowrap h-full"):
                    for tid, lbl in _NAV_TABS:
                        cls = "ll-header-tab ll-header-tab--active" if state["active_tab"] == tid else "ll-header-tab"
                        ui.button(lbl, on_click=lambda t=tid: switch_tab(t)).props(
                            "flat dense no-caps color=white"
                        ).classes(cls)

            nav_tabs()

        with ui.row().classes("items-center gap-1.5 flex-nowrap"):
            @ui.refreshable
            def header_project_select() -> None:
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

    # --- 2. Global Slide-Out Right Drawer (Live Capture Deck) ---
    def _on_drawer_change(e: Any) -> None:
        val = bool(e.value)
        if state["capture_drawer_open"] != val:
            state["capture_drawer_open"] = val
            capture_ui.render_header_button.refresh()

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
                    else:
                        osltt_dot = "var(--ll-text-subtle)"
                        osltt_txt = "OSLTT: Offline"

                    with ui.button(on_click=toggle_capture_drawer).props("flat dense no-caps").classes(
                        "ll-status-btn"
                    ).tooltip("Toggle Live Capture Drawer"):
                        with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                            ui.element("span").classes("ll-dot").style(f"background-color: {osltt_dot};")
                            ui.label(osltt_txt).classes("ll-num whitespace-nowrap")

                    ui.element("span").classes("ll-status-sep")

                    active_srcs = [
                        lbl
                        for lbl, path_val in (("OSLTT", s.osltt_dir), ("PM", s.presentmon_dir), ("CFX", s.capframex_dir))
                        if (path_val or "").strip()
                    ]
                    if watching:
                        w_dot = "var(--ll-positive)"
                        w_txt = f"Watchers: {' + '.join(active_srcs) or 'Active'} ({capture_mgr.watcher_backend})"
                    else:
                        w_dot = "var(--ll-text-subtle)"
                        w_txt = "Watchers: Off"

                    b_snap = capture_mgr.bridge.snapshot()
                    if s.capture_source == "PRESENTMON_BRIDGE" or b_snap.state not in ("IDLE", "ERROR"):
                        if b_snap.state == "RECORDING":
                            w_dot = "var(--ll-positive)"
                            w_txt = f"PM Bridge: Recording ({b_snap.frames}f)"
                        elif b_snap.state == "LOCKED":
                            w_dot = "var(--ll-positive)"
                            w_txt = "PM Bridge: Locked (Standby)"
                        elif b_snap.state in ("STARTING", "WAITING_PROCESS", "WAITING_FRAMES", "STOPPING"):
                            w_dot = "var(--ll-warning)"
                            w_txt = f"PM Bridge: {b_snap.state.replace('_', ' ').title()}"
                        elif b_snap.state == "ERROR":
                            w_dot = "var(--ll-danger)"
                            w_txt = "PM Bridge: Error"
                        else:
                            w_dot = "var(--ll-text-subtle)"
                            w_txt = "PM Bridge: Ready"

                    with ui.button(on_click=toggle_capture_drawer).props("flat dense no-caps").classes(
                        "ll-status-btn"
                    ).tooltip("Configure / Toggle Watch Folders"):
                        with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                            ui.element("span").classes("ll-dot").style(f"background-color: {w_dot};")
                            ui.label(w_txt).classes("whitespace-nowrap")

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

                with ui.row().classes("items-center gap-2 flex-nowrap shrink-0 ll-num"):
                    ui.label(
                        f"SQLite {db_info['journal_mode']} · {db_info['sample_count']:,} samples"
                    ).classes("ll-text-muted whitespace-nowrap")
                    ui.element("span").classes("ll-status-sep")
                    ui.label("Latency Lab v2").classes("ll-text-subtle whitespace-nowrap")

        status_bar()

    # --- EventBus Polling Timer (Multi-Tab Safe Sequence Ring Buffer + Level 3 Auto-Select) ---
    def _auto_select_latest_run(case_id: int | None) -> None:
        if case_id is None:
            return
        tc_brief = services.get_test_case_brief(case_id)
        if not tc_brief or int(tc_brief["project_id"]) != state["project_id"]:
            return
        run_data = services.list_test_runs(case_id)
        if not run_data["runs"]:
            return
        newest_rid = int(run_data["runs"][-1]["id"])
        wb = ensure_wb_state(state, state["project_id"])
        wb["collapsed_cases"].discard(int(case_id))
        wb["sel"] = {"level": 3, "group_key": wb["sel"].get("group_key"), "case_id": int(case_id), "run_id": newest_rid}

    def drain_capture_events() -> None:
        new_seq, events = capture_mgr.events_since(state["last_event_seq"])
        if not events:
            return
        state["last_event_seq"] = new_seq

        need_workspace_refresh = False
        need_deck_refresh = False
        need_progress_refresh = False
        ingested_case_id: int | None = None

        for ev in events:
            src = ev.get("source")
            kind = ev.get("kind")

            if src == "WATCHER":
                msg = ev.get("message")
                if msg:
                    ui.notify(msg, type=ev.get("level", "info"))
                if ev.get("refresh"):
                    need_workspace_refresh = True
                    if kind == "ingested" and capture_mgr.armed_case_id is not None:
                        ingested_case_id = int(capture_mgr.armed_case_id)
                else:
                    need_deck_refresh = True
            elif src == "OSLTT_SERIAL":
                if kind == "shot":
                    need_progress_refresh = True
                elif kind in ("connected", "disconnected", "armed", "aborted"):
                    need_deck_refresh = True
                elif kind == "run_saved":
                    need_workspace_refresh = True
                    if ev.get("test_case_id") is not None:
                        ingested_case_id = int(ev["test_case_id"])
                elif kind == "run_empty":
                    ui.notify(
                        f"OSLTT run ended with 0 valid shots ({ev.get('failed_shots', 0)} missed). Check sensor alignment.",
                        type="warning",
                    )
                    need_deck_refresh = True
                elif kind in ("error", "warning"):
                    ui.notify(ev.get("message") or "OSLTT notice", type="negative" if kind == "error" else "warning")
                    need_deck_refresh = True
            elif src == "PM_BRIDGE":
                if kind == "recording":
                    need_progress_refresh = True
                elif kind in ("started", "session_open", "waiting_for_process", "waiting_for_frames", "locked", "recording_started", "stopped_event", "finished"):
                    need_deck_refresh = True
                    if kind == "locked":
                        fps_txt = f" @ {ev['lock_fps']:.0f} FPS" if ev.get("lock_fps") else ""
                        if ev.get("wait_for_start"):
                            ui.notify(f"PresentMon Bridge locked{fps_txt} — press OSLTT button to start recording!", type="positive")
                        else:
                            ui.notify(f"PresentMon Bridge locked & recording{fps_txt}", type="positive")
                elif kind == "error":
                    ui.notify(ev.get("message") or "PresentMon Bridge error", type="negative")
                    need_deck_refresh = True
            elif src == "AUTO_CONVERGE":
                if ev.get("notify") and ev.get("message"):
                    ui.notify(ev["message"], type=ev.get("level", "info"))
                if ev.get("refresh"):
                    need_workspace_refresh = True
                elif kind in ("started", "finished"):
                    need_deck_refresh = True
                else:
                    need_progress_refresh = True

        if ingested_case_id is not None:
            _auto_select_latest_run(ingested_case_id)

        if need_workspace_refresh:
            refresh_all()
        elif need_deck_refresh:
            capture_ui.refresh_deck()
        elif need_progress_refresh:
            capture_ui.refresh_live_progress()

    ui.timer(0.4, drain_capture_events)

    # --- Tab 1: Projects Portfolio & Release Curation ---
    def _render_projects_tab() -> None:
        with ui.column().classes("w-full gap-0"):
            # Flat CapFrameX Toolbar
            with ui.row().classes("w-full items-center justify-between px-3 py-2 ll-surface-alt ll-border-b flex-wrap gap-2"):
                with ui.row().classes("items-baseline gap-2"):
                    ui.label("Projects Portfolio").classes("ll-section-label")
                    ui.label(f"({len(state['projects'])} projects)").classes("text-xs ll-text-subtle ll-num")
                with ui.row().classes("items-center gap-2"):
                    ui.button("New Project", icon="add", color=None, on_click=open_new_project_dialog).props(
                        "dense no-caps"
                    ).classes("ll-btn-secondary text-xs px-2.5")
                    ui.button("Publish Release ZIP", icon="archive", on_click=open_publish_release_dialog).props(
                        "dense no-caps"
                    ).classes("ll-btn-primary text-xs px-3")

            if not state["projects"]:
                with ui.column().classes("w-full py-16 items-center gap-3"):
                    ui.icon("folder_open", size="36px").classes("ll-text-subtle")
                    ui.label("No projects yet. Create one to start benchmarking.").classes("text-sm ll-text-muted")
                    ui.button("Create Project", icon="add", on_click=open_new_project_dialog).props(
                        "dense no-caps"
                    ).classes("ll-btn-primary text-xs px-3.5")
                return

            with ui.element("div").classes("w-full overflow-x-auto"):
                with ui.row().classes("w-full ll-table-head px-3 py-2 items-center flex-nowrap gap-3"):
                    ui.label("Publish").classes("w-16 shrink-0")
                    ui.label("Project Name & Description").classes("flex-1 min-w-[14rem]")
                    ui.label("Progress").classes("w-40 shrink-0")
                    ui.label("Runs").classes("w-14 text-right shrink-0")
                    ui.label("Data Health").classes("w-44 shrink-0")
                    ui.label("Last Modified").classes("w-28 shrink-0")
                    ui.label("Action").classes("w-52 text-right shrink-0")

                for p in state["projects"]:
                    pid = int(p["id"])
                    is_active = pid == state["project_id"]
                    total_c = int(p.get("test_case_count") or 0)
                    done_c = int(p.get("completed_case_count") or 0)
                    pct = int(round((done_c / total_c) * 100)) if total_c > 0 else 0
                    run_cnt = int(p.get("run_count") or 0)
                    out_cnt = int(p.get("outlier_count") or 0)
                    row_style = "box-shadow: inset 3px 0 0 var(--ll-accent);" if is_active else ""

                    def on_pub_toggle(e: Any, proj_id: int = pid, proj_name: str = p["name"]) -> None:
                        services.set_project_published(proj_id, bool(e.value))
                        state["projects"] = services.list_projects()
                        ui.notify(
                            f'"{proj_name}" {"marked for" if e.value else "removed from"} public release',
                            type="info",
                        )

                    with ui.row().classes(
                        "w-full ll-flat-row items-center px-3 py-2 flex-nowrap gap-3 text-xs"
                    ).style(row_style):
                        with ui.row().classes("w-16 shrink-0 items-center"):
                            ui.checkbox(
                                value=bool(p.get("is_published")),
                                on_change=on_pub_toggle,
                            ).props("dense").tooltip("Include in cumulative GitHub Release ZIP (is_published)")

                        with ui.column().classes("flex-1 min-w-[14rem] gap-0.5"):
                            ui.label(p["name"]).classes("text-[0.845rem] font-semibold ll-text truncate")
                            desc_bits: list[str] = []
                            if p.get("description"):
                                desc_bits.append(str(p["description"]))
                            desc_bits.append(
                                f"Target: {p['target_runs_per_case']} runs/case · Min {p['min_valid_shots_per_run']} samples/run"
                            )
                            ui.label(" · ".join(desc_bits)).classes("text-xs ll-text-muted truncate")

                        # Flat Progress Bar + completed / total
                        with ui.row().classes("w-40 shrink-0 items-center gap-2 flex-nowrap"):
                            with ui.element("div").classes("ll-progress-track"):
                                ui.element("div").classes("ll-progress-fill").style(f"width: {pct}%;")
                            ui.label(f"{done_c} / {total_c}").classes("ll-num text-xs ll-text whitespace-nowrap")

                        # Runs Count
                        ui.label(str(run_cnt)).classes("w-14 text-right shrink-0 ll-num text-xs ll-text")

                        # Data Health Metric
                        with ui.row().classes("w-44 shrink-0 items-center"):
                            if total_c == 0:
                                ui.label("Empty").classes("ll-badge ll-badge-neutral")
                            elif done_c < total_c:
                                with ui.row().classes("ll-badge ll-badge-neutral items-center gap-1"):
                                    ui.icon("radio_button_unchecked", size="12px")
                                    ui.label(f"In progress ({done_c}/{total_c})")
                            elif out_cnt > 0:
                                with ui.row().classes("ll-badge ll-badge-warn ll-num items-center gap-1"):
                                    ui.icon("warning_amber", size="13px")
                                    ui.label(f"{out_cnt} outlier{'s' if out_cnt != 1 else ''}")
                            else:
                                with ui.row().classes("ll-badge ll-badge-ok items-center gap-1"):
                                    ui.icon("check_circle", size="13px")
                                    ui.label("Strong (KW OK)")

                        # Last Modified
                        ui.label(str(p.get("ts_last_modified") or "—")[:10]).classes(
                            "w-28 shrink-0 ll-num text-xs ll-text-muted"
                        )

                        # Actions: Single-line Open Workbench + Edit + Delete
                        with ui.row().classes("w-52 justify-end items-center gap-1 shrink-0 flex-nowrap"):
                            ui.button(
                                "Open Workbench",
                                on_click=lambda xid=pid: select_project(xid, open_workbench=True),
                            ).props("dense no-caps icon-right=arrow_forward").classes(
                                "ll-btn-primary text-xs px-2.5 whitespace-nowrap"
                            )
                            ui.button(
                                icon="edit",
                                on_click=lambda proj=p: open_project_dialog(proj),
                            ).props("flat round dense size=sm").classes("ll-btn-ghost").tooltip("Edit Project")
                            ui.button(
                                icon="delete_outline",
                                on_click=lambda proj=p: delete_project(proj),
                            ).props("flat round dense size=sm").classes("ll-btn-danger-ghost").tooltip("Delete Project")

    # --- Tab 2: Master-Detail Workbench (Outliner + 3-Level ECharts Analytics) ---
    def _render_workbench_tab(proj: dict[str, Any] | None) -> None:
        if not proj:
            with ui.column().classes("w-full items-center justify-center py-20 gap-3"):
                ui.icon("folder_open", size="36px").classes("ll-text-subtle")
                ui.label("Select or create a project to get started.").classes("text-sm ll-text-muted")
                ui.button("Create Project", icon="add", on_click=open_new_project_dialog).props(
                    "dense no-caps"
                ).classes("ll-btn-primary text-xs px-3.5")
            return

        render_workbench(
            proj,
            state,
            capture_mgr,
            on_data_changed=refresh_all,
            on_smart_arm=capture_ui.smart_arm_case,
            on_send_to_studio=send_group_to_studio,
        )

    # --- Tab 3: Chart Studio (Full-Viewport 3-Column Matplotlib Workspace — Zero Feature Loss) ---
    def _render_chart_studio_tab(proj: dict[str, Any] | None) -> None:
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
                measured_ids = {int(c["id"]) for c in cases if c["stats"].get("geomean") is not None}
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
        render_refs_workspace(on_changed=refresh_all, height_css="calc(100vh - 70px)")

    # --- Main Content Switcher ---
    @ui.refreshable
    def main_view() -> None:
        proj = next((p for p in state["projects"] if p["id"] == state["project_id"]), None)
        tab = state["active_tab"]
        if tab == "projects":
            _render_projects_tab()
        elif tab == "chart_studio":
            _render_chart_studio_tab(proj)
        elif tab == "library":
            _render_library_tab()
        else:
            _render_workbench_tab(proj)

    main_view()


init_db()
register_static_fonts(app)
app.on_shutdown(lambda: get_capture_manager().shutdown())
_dev_reload = os.environ.get("LATENCY_LAB_RELOAD", "").strip().lower() in ("1", "true", "yes")
ui.run(title="Latency Lab", port=8080, reload=_dev_reload)
