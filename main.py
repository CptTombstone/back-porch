from __future__ import annotations

import os
from typing import Any

from nicegui import ui

from capture.watcher import get_capture_manager
from db import init_db
import services
from ui.capture_deck import build_capture_deck
from ui.case_dialog import open_case_dialog
from ui.chart_studio import open_chart_studio
from ui.charts import render_project_comparison_chart
from ui.helpers import (
    build_osltt_label,
    confirm_dialog,
    copy_to_clipboard,
    fg_title,
    fmt,
    format_cap,
    latency_source_pill,
    render_fg_pills,
    status_pill,
)
from ui.refs_dialog import open_refs_dialog
from ui.runs_drawer import render_runs_drawer


_SORT_FIELDS = [
    ("id", "ID"),
    ("app", "App"),
    ("fg", "Pipeline Tech"),
    ("runs", "Runs"),
    ("geomean", "Geomean"),
    ("stddev", "StdDev"),
    ("status", "Status"),
]
_STATUS_RANK = {"IN-PROGRESS": 0, "PLANNED": 1, "COMPLETED": 2}

_RESPONSIVE_CASE_LIST_CSS = """
<style>
.tc-list {
    container-type: inline-size;
    container-name: tc-list;
}
.tc-header-grid {
    display: grid;
    width: 100%;
    min-width: 0;
    align-items: center;
    column-gap: 0.75rem;
    row-gap: 0.45rem;
    grid-template-columns: 2.25rem minmax(0, 1fr);
    grid-template-areas:
        "id app"
        "fg fg"
        "disp disp"
        "label label"
        "meta meta";
}
.tc-id    { grid-area: id; min-width: 0; }
.tc-app   { grid-area: app; min-width: 0; }
.tc-label { grid-area: label; min-width: 0; }
.tc-disp  { grid-area: disp; min-width: 0; }
.tc-fg    { grid-area: fg; min-width: 0; }
.tc-meta  {
    grid-area: meta;
    min-width: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem 0.75rem;
    padding-top: 0.45rem;
    border-top: 1px solid rgba(30, 41, 59, 0.85);
}

@container tc-list (min-width: 600px) {
    .tc-header-grid {
        grid-template-columns: 2.25rem minmax(0, 1fr) minmax(0, 1fr);
        grid-template-areas:
            "id app fg"
            ".  disp label"
            "meta meta meta";
    }
}

@container tc-list (min-width: 880px) {
    .tc-header-grid {
        grid-template-columns: 2.25rem minmax(9rem, 1fr) minmax(9rem, 1.4fr) auto;
        grid-template-areas:
            "id app fg meta"
            ".  disp label label";
    }
    .tc-meta {
        justify-content: flex-end;
        flex-wrap: nowrap;
        gap: 0.75rem;
        padding-top: 0;
        border-top: none;
    }
}

@container tc-list (min-width: 1300px) {
    .tc-header-grid {
        column-gap: 0.9rem;
        grid-template-columns:
            2.4rem
            minmax(9.5rem, 1.05fr)
            minmax(13rem, 1.7fr)
            minmax(10.5rem, 1.05fr)
            minmax(11.5rem, 1.55fr)
            auto;
        grid-template-areas: "id app label disp fg meta";
    }
    .tc-meta {
        gap: 1rem;
    }
}
</style>
"""


@ui.page("/")
def main_page() -> None:
    ui.dark_mode(True)
    ui.add_head_html(_RESPONSIVE_CASE_LIST_CSS)
    ui.query("body").classes("bg-slate-950 text-slate-100")

    capture_mgr = get_capture_manager()

    state: dict[str, Any] = {
        "projects": services.list_projects(),
        "project_id": None,
        "sort_by": "id",
        "sort_asc": True,
        "expanded_case_ids": set(),
        "open_shot_inspectors": set(),
        "last_template": None,
        "last_event_seq": capture_mgr.latest_event_seq(),
    }
    if state["projects"]:
        state["project_id"] = state["projects"][0]["id"]

    def open_new_project_dialog() -> None:
        with ui.dialog() as dlg, ui.card().classes("w-full max-w-md bg-slate-900 border border-slate-700 p-5 gap-3"):
            ui.label("New Project").classes("text-lg font-bold text-slate-100")
            name_in = ui.input("Name *").props("dense outlined").classes("w-full")
            desc_in = ui.textarea("Description").props("dense outlined rows=2").classes("w-full")
            with ui.row().classes("w-full gap-3"):
                runs_in = ui.number("Target Runs / Case", value=3, min=1).props("dense outlined").classes("flex-1")
                shots_in = ui.number("Min Valid Shots / Run", value=30, min=1).props("dense outlined").classes("flex-1")

            def create() -> None:
                name_val = (name_in.value or "").strip()
                if not name_val:
                    ui.notify("Project name is required", type="warning")
                    return
                pid = services.create_project(
                    name=name_val,
                    description=desc_in.value,
                    target_runs_per_case=max(1, int(runs_in.value or 3)),
                    min_valid_shots_per_run=max(1, int(shots_in.value or 30)),
                )
                dlg.close()
                state["projects"] = services.list_projects()
                select_project(pid)

            with ui.row().classes("w-full justify-end gap-2 pt-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat no-caps").classes("text-slate-400")
                ui.button("Create", on_click=create).props("no-caps").classes("bg-emerald-600 text-white")

        dlg.open()

    def delete_project(proj: dict[str, Any]) -> None:
        def _do_delete() -> None:
            services.delete_project(proj["id"])
            state["projects"] = services.list_projects()
            state["project_id"] = state["projects"][0]["id"] if state["projects"] else None
            state["expanded_case_ids"].clear()
            project_list.refresh()
            refresh_deck()
            workspace.refresh()

        confirm_dialog(f'Delete project "{proj["name"]}" and all its test cases?', _do_delete)

    # --- Sidebar: Projects ---
    with ui.left_drawer(value=True).classes("bg-slate-900/50 border-r border-slate-800 p-4") as left_drawer:
        ui.label("PROJECTS").classes("text-xs font-semibold tracking-wider text-slate-400 mb-3")

        @ui.refreshable
        def project_list() -> None:
            if not state["projects"]:
                ui.label("No projects yet.").classes("text-xs text-slate-500")
                return
            for p in state["projects"]:
                active = p["id"] == state["project_id"]
                cls = (
                    "w-full text-left px-3 py-2 rounded text-sm mb-1.5 bg-emerald-900/50 text-emerald-300 border border-emerald-700/60"
                    if active
                    else "w-full text-left px-3 py-2 rounded text-sm mb-1.5 hover:bg-slate-800 text-slate-300"
                )
                with ui.button(on_click=lambda pid=p["id"]: select_project(pid)).props(
                    "flat no-caps align=left"
                ).classes(cls):
                    with ui.column().classes("gap-0 w-full"):
                        ui.label(p["name"]).classes("font-medium truncate")
                        ui.label(f"{p['test_case_count']} cases").classes("text-xs text-slate-400")

        project_list()

    # --- Top Bar ---
    with ui.header().classes("bg-slate-900/90 border-b border-slate-800 px-4 py-3 items-center justify-between"):
        with ui.row().classes("items-center gap-3"):
            ui.button(icon="menu", on_click=left_drawer.toggle).props("flat round dense").classes(
                "text-slate-300"
            ).tooltip("Toggle Projects Sidebar")
            ui.label("Latency Lab").classes("text-lg font-bold tracking-tight text-emerald-400")
            ui.label("OSLTT · PresentMon · CapFrameX").classes(
                "text-xs text-slate-400 border border-slate-700 rounded px-2 py-0.5"
            )
        with ui.row().classes("items-center gap-2"):
            ui.button(
                "Hardware, Apps & Tech",
                on_click=lambda: open_refs_dialog(on_changed=workspace.refresh),
            ).props("outline no-caps").classes("text-xs text-slate-200 border-slate-700")
            ui.button("+ New Project", on_click=open_new_project_dialog).props("no-caps").classes(
                "text-xs bg-emerald-600 text-white"
            )

    def select_project(pid: int) -> None:
        state["project_id"] = pid
        state["expanded_case_ids"].clear()
        state["last_template"] = None
        project_list.refresh()
        workspace.refresh()

    def set_sort(field: str) -> None:
        if state["sort_by"] == field:
            state["sort_asc"] = not state["sort_asc"]
        else:
            state["sort_by"] = field
            state["sort_asc"] = True
        workspace.refresh()

    def refresh_all() -> None:
        state["projects"] = services.list_projects()
        project_list.refresh()
        refresh_deck()
        workspace.refresh()

    # --- Persistent Live Capture Deck (Tier 1 Folder Watcher + Tier 2 OSLTT Serial) ---
    with ui.column().classes("w-full px-4 pt-3 pb-0"):
        refresh_deck, refresh_live_progress = build_capture_deck(
            capture_mgr, state, on_workspace_refresh=refresh_all
        )

    def drain_capture_events() -> None:
        new_seq, events = capture_mgr.events_since(state["last_event_seq"])
        if not events:
            return
        state["last_event_seq"] = new_seq

        need_workspace_refresh = False
        need_deck_refresh = False
        need_progress_refresh = False

        for ev in events:

            src = ev.get("source")
            kind = ev.get("kind")

            if src == "WATCHER":
                msg = ev.get("message")
                if msg:
                    ui.notify(msg, type=ev.get("level", "info"))
                if ev.get("refresh"):
                    need_workspace_refresh = True
                else:
                    need_deck_refresh = True
            elif src == "OSLTT_SERIAL":
                if kind == "shot":
                    need_progress_refresh = True
                elif kind in ("connected", "disconnected", "armed", "aborted"):
                    need_deck_refresh = True
                elif kind == "run_saved":
                    need_workspace_refresh = True
                elif kind == "run_empty":
                    ui.notify(
                        f"OSLTT run ended with 0 valid shots ({ev.get('failed_shots', 0)} missed). Check sensor alignment.",
                        type="warning",
                    )
                    need_deck_refresh = True
                elif kind in ("error", "warning"):
                    ui.notify(ev.get("message") or "OSLTT notice", type="negative" if kind == "error" else "warning")
                    need_deck_refresh = True

        if need_workspace_refresh:
            refresh_all()
        elif need_deck_refresh:
            refresh_deck()
        elif need_progress_refresh:
            refresh_live_progress()

    ui.timer(0.4, drain_capture_events)

    # --- Main Workspace ---
    @ui.refreshable
    def workspace() -> None:
        proj = next((p for p in state["projects"] if p["id"] == state["project_id"]), None)
        if not proj:
            ui.label("Select or create a project to get started.").classes(
                "text-center text-slate-400 py-20 w-full"
            )
            return

        ref_data = services.get_reference_data()
        cases, omnibus = services.list_test_cases_with_stats(proj["id"])
        if not state["last_template"] and cases:
            state["last_template"] = dict(cases[-1])

        def on_case_saved(payload: dict[str, Any]) -> None:
            state["last_template"] = dict(payload)
            refresh_all()

        def jump_to_case(cid: int) -> None:
            state["expanded_case_ids"].add(cid)
            workspace.refresh()
            ui.run_javascript(
                f"""
                setTimeout(() => {{
                    const el = document.getElementById('tc-row-{cid}');
                    if (el) el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
                }}, 80);
                """
            )

        with ui.column().classes("w-full px-4 py-2 gap-5"):
            with ui.row().classes("w-full items-start justify-between border-b border-slate-800 pb-4 flex-wrap gap-3"):
                with ui.column().classes("gap-0.5"):
                    ui.label(proj["name"]).classes("text-2xl font-bold text-slate-100")
                    if proj.get("description"):
                        ui.label(proj["description"]).classes("text-sm text-slate-400")
                    ui.label(
                        f"Target: {proj['target_runs_per_case']} runs/case · Min {proj['min_valid_shots_per_run']} valid samples/run"
                    ).classes("text-xs text-slate-500")

                with ui.row().classes("gap-2"):
                    ui.button(
                        "+ Add Test Case",
                        on_click=lambda: open_case_dialog(
                            proj["id"], ref_data, on_saved=on_case_saved, template_case=state["last_template"]
                        ),
                    ).props("no-caps").classes("text-xs bg-emerald-600 text-white")

                    ui.button(
                        "Chart Studio",
                        icon="bar_chart",
                        on_click=lambda: open_chart_studio(proj, cases, ref_data, omnibus=omnibus),
                    ).props("outline no-caps").classes("text-xs text-sky-300 border-sky-700 bg-sky-950/50")

                    ui.button(
                        "Delete Project", on_click=lambda: delete_project(proj)
                    ).props("outline no-caps").classes("text-xs text-rose-300 border-rose-800 bg-rose-950/60")

            render_project_comparison_chart(cases, omnibus, ref_data, on_case_click=jump_to_case)

            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                ui.label("Test Cases (click any row to expand runs)").classes("text-sm font-semibold text-slate-300")
                with ui.row().classes("gap-1.5 flex-wrap"):
                    for field, label in _SORT_FIELDS:
                        arrow = (" ▲" if state["sort_asc"] else " ▼") if state["sort_by"] == field else ""
                        ui.button(f"{label}{arrow}", on_click=lambda f=field: set_sort(f)).props(
                            "dense outline no-caps"
                        ).classes("text-xs text-slate-300 border-slate-700")

            key_fn = {
                "id": lambda c: c["id"],
                "app": lambda c: (c["tested_app"] or "").lower(),
                "fg": lambda c: fg_title(c).lower(),
                "runs": lambda c: c["run_count"],
                "geomean": lambda c: c["stats"]["geomean"] if c["stats"]["geomean"] is not None else 1e9,
                "stddev": lambda c: c["stats"]["stddev"] if c["stats"]["stddev"] is not None else 1e9,
                "status": lambda c: _STATUS_RANK.get(c["status"], 99),
            }[state["sort_by"]]
            sorted_cases = sorted(cases, key=key_fn, reverse=not state["sort_asc"])

            if not sorted_cases:
                ui.label('No test cases yet. Click "+ Add Test Case".').classes(
                    "w-full text-center text-slate-500 py-8"
                )
                return

            with ui.element("div").classes("tc-list w-full flex flex-col gap-1.5"):
                for tc in sorted_cases:
                    _render_case_row(tc, proj, ref_data, state, on_case_saved, refresh_all)

    def _render_case_row(
        tc: dict[str, Any],
        proj: dict[str, Any],
        ref_data: dict[str, list[dict[str, Any]]],
        state: dict[str, Any],
        on_case_saved: Any,
        on_refresh: Any,
    ) -> None:
        is_expanded = tc["id"] in state["expanded_case_ids"]
        is_armed = capture_mgr.armed_case_id == tc["id"]
        osltt_label = build_osltt_label(tc)
        loaded = {"done": False}
        drawer_holder: ui.column | None = None

        def load_drawer() -> None:
            if not loaded["done"] and drawer_holder is not None:
                loaded["done"] = True
                with drawer_holder:
                    render_runs_drawer(tc, proj, on_data_changed=on_refresh, open_inspectors=state['open_shot_inspectors'])

        def on_toggle(e: Any) -> None:
            if e.value:
                state["expanded_case_ids"].add(tc["id"])
                load_drawer()
            else:
                state["expanded_case_ids"].discard(tc["id"])

        def toggle_arm() -> None:
            if capture_mgr.armed_case_id == tc["id"]:
                capture_mgr.arm_case(None)
                ui.notify(f"Disarmed Case #{tc['id']}", type="info")
            else:
                capture_mgr.arm_case(tc["id"])
                ui.notify(f"Armed Case #{tc['id']} for Live Capture", type="positive")
            refresh_deck()
            workspace.refresh()

        def delete_case() -> None:
            def _do_delete() -> None:
                if capture_mgr.armed_case_id == tc["id"]:
                    capture_mgr.arm_case(None)
                services.delete_test_case(tc["id"])
                state["expanded_case_ids"].discard(tc["id"])
                ui.notify(f"Deleted test case #{tc['id']}", type="info")
                on_refresh()

            confirm_dialog(
                f'Delete test case #{tc["id"]} ({tc["tested_app"]} · {fg_title(tc)}) and all its runs?',
                _do_delete,
            )

        border_cls = "border-emerald-600/80 ring-1 ring-emerald-500/30" if is_armed else "border-slate-800"
        with ui.expansion(value=is_expanded, on_value_change=on_toggle).props(
            f'id="tc-row-{tc["id"]}"'
        ).classes(f"w-full bg-slate-900 border {border_cls} rounded-lg scroll-mt-20") as exp:
            with exp.add_slot("header"):
                with ui.element("div").classes("tc-header-grid flex-1 pr-2"):
                    # 1. ID
                    ui.label(f"#{tc['id']}").classes("tc-id font-mono text-xs text-slate-400 whitespace-nowrap")

                    # 2. App + Lat-Tech / Cap
                    cap_str = format_cap(
                        tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"), prefix="Cap: "
                    )
                    app_sub = f"{tc.get('tested_latency_reduction_tech') or 'No Lat-Tech'} · {cap_str}"
                    with ui.element("div").classes("tc-app flex flex-col gap-0"):
                        ui.label(tc["tested_app"]).classes("text-sm font-medium text-slate-100 truncate").tooltip(tc["tested_app"])
                        ui.label(app_sub).classes("text-[11px] text-slate-400 truncate").tooltip(app_sub)

                    # 3. Copyable OSLTT Label
                    with ui.row().classes(
                        "tc-label w-full items-center justify-between gap-2 bg-slate-950 border border-slate-800 rounded px-2.5 py-1 flex-nowrap"
                    ).on("click.stop", lambda: None):
                        ui.label(osltt_label).classes("font-mono text-[11px] text-slate-300 truncate min-w-0").tooltip(osltt_label)
                        ui.button("Copy", on_click=lambda: copy_to_clipboard(osltt_label)).props(
                            "flat dense no-caps"
                        ).classes("text-[11px] text-emerald-400 shrink-0")

                    # 4. Display + V-Sync / VRR
                    disp_title = f"{tc['display_model']} ({tc['tested_refresh_rate_hz']:g} Hz)"
                    disp_sub = f"V-Sync: {tc['tested_v_sync_condition']} · VRR: {'ON' if tc['tested_vrr_condition'] else 'OFF'}"
                    with ui.element("div").classes("tc-disp flex flex-col gap-0"):
                        ui.label(disp_title).classes("text-xs text-slate-300 truncate").tooltip(disp_title)
                        ui.label(disp_sub).classes("text-[11px] text-slate-500 truncate").tooltip(disp_sub)

                    # 5. Pipeline Tech Title + Pills
                    with ui.element("div").classes("tc-fg flex flex-col gap-1"):
                        ui.label(fg_title(tc)).classes("text-xs font-semibold text-slate-200")
                        render_fg_pills(tc)

                    # 6. Stats, Status & Actions
                    with ui.element("div").classes("tc-meta font-mono text-xs"):
                        with ui.row().classes("items-center gap-3 flex-nowrap"):
                            ui.label(f"{tc['run_count']} / {proj['target_runs_per_case']}").classes(
                                "w-11 text-right whitespace-nowrap "
                                + ("text-emerald-400" if tc["run_count"] >= proj["target_runs_per_case"] else "text-amber-400")
                            )
                            is_sw = (tc.get("latency_source") or {}).get("measurement_class") == "SOFTWARE_ESTIMATE"
                            ui.label(f"{fmt(tc['stats']['geomean'])} ms").classes(
                                ("text-sky-300" if is_sw else "text-emerald-300") + " w-20 text-right whitespace-nowrap"
                            ).tooltip((tc.get("latency_source") or {}).get("label") or "")
                            ui.label(f"±{fmt(tc['stats']['stddev'])}").classes(
                                "text-slate-400 w-14 text-right whitespace-nowrap"
                            )
                        with ui.row().classes("items-center gap-2 flex-nowrap"):
                            if is_sw:
                                latency_source_pill(tc.get("latency_source"))
                            with ui.element("div").classes("w-24 flex justify-center shrink-0"):
                                status_pill(tc["status"])
                            with ui.row().classes("gap-1 shrink-0 flex-nowrap").on("click.stop", lambda: None):
                                arm_cls = (
                                    "text-xs bg-emerald-700 text-white px-2 rounded"
                                    if is_armed
                                    else "text-xs text-emerald-400"
                                )
                                ui.button("Armed" if is_armed else "Arm", on_click=toggle_arm).props(
                                    "dense no-caps" if is_armed else "flat dense no-caps"
                                ).classes(arm_cls).tooltip("Set as active target for Folder Watcher & OSLTT Serial")
                                ui.button(
                                    "Edit",
                                    on_click=lambda: open_case_dialog(
                                        proj["id"], ref_data, on_saved=on_case_saved, editing_case=tc
                                    ),
                                ).props("flat dense no-caps").classes("text-xs text-sky-400")
                                ui.button("Delete", on_click=delete_case).props("flat dense no-caps").classes(
                                    "text-xs text-rose-400"
                                )

            drawer_holder = ui.column().classes("w-full p-4 gap-4 bg-slate-950/50 border-t border-slate-800")
            if is_expanded:
                load_drawer()

    workspace()


init_db()
_dev_reload = os.environ.get("LATENCY_LAB_RELOAD", "").strip().lower() in ("1", "true", "yes")
ui.run(title="Latency Lab", port=8080, reload=_dev_reload)
