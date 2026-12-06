from __future__ import annotations

from typing import Any

from nicegui import ui

import services
from db import init_db
from ui.case_dialog import open_case_dialog
from ui.chart_studio import open_chart_studio
from ui.charts import render_project_comparison_chart
from ui.helpers import (
    build_osltt_label,
    fg_title,
    fmt,
    render_fg_pills,
    status_pill,
)
from ui.refs_dialog import open_refs_dialog
from ui.runs_drawer import render_runs_drawer


@ui.page("/")
def main_page() -> None:
    ui.dark_mode(True)
    ui.query("body").classes("bg-slate-950 text-slate-100")

    state: dict[str, Any] = {
        "projects": services.list_projects(),
        "project_id": None,
        "sort_by": "id",
        "sort_asc": True,
        "expanded_case_ids": set(),
        "last_template": None,
    }
    if state["projects"]:
        state["project_id"] = state["projects"][0]["id"]

    # --- Project Dialogs ---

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

    def confirm_delete_project(proj: dict[str, Any]) -> None:
        with ui.dialog() as dlg, ui.card().classes("bg-slate-900 border border-slate-700 p-5 gap-4"):
            ui.label(f'Delete project "{proj["name"]}" and all its test cases?').classes("text-sm text-slate-200")

            def do_delete() -> None:
                services.delete_project(proj["id"])
                dlg.close()
                state["projects"] = services.list_projects()
                state["project_id"] = state["projects"][0]["id"] if state["projects"] else None
                state["expanded_case_ids"].clear()
                project_list.refresh()
                workspace.refresh()

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat no-caps").classes("text-slate-400")
                ui.button("Delete", on_click=do_delete).props("no-caps").classes("bg-rose-700 text-white")

        dlg.open()

    # --- Top Bar ---

    with ui.header().classes("bg-slate-900/90 border-b border-slate-800 px-6 py-3 items-center justify-between"):
        with ui.row().classes("items-center gap-3"):
            ui.label("Latency Lab").classes("text-lg font-bold tracking-tight text-emerald-400")
            ui.label("OSLTT + CapFrameX").classes(
                "text-xs text-slate-400 border border-slate-700 rounded px-2 py-0.5"
            )
        with ui.row().classes("items-center gap-2"):
            ui.button(
                "Hardware & Configs",
                on_click=lambda: open_refs_dialog(on_changed=workspace.refresh),
            ).props("outline no-caps").classes("text-xs text-slate-200 border-slate-700")
            ui.button("+ New Project", on_click=open_new_project_dialog).props("no-caps").classes(
                "text-xs bg-emerald-600 text-white"
            )

    # --- Sidebar: Projects ---

    with ui.left_drawer(value=True).classes("bg-slate-900/50 border-r border-slate-800 p-4"):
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
        workspace.refresh()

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
                    if (el) {{
                        el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
                    }}
                }}, 80);
                """
            )

        with ui.column().classes("w-full px-4 py-2 gap-5"):
            # Project Header
            with ui.row().classes("w-full items-start justify-between border-b border-slate-800 pb-4 flex-wrap gap-3"):
                with ui.column().classes("gap-0.5"):
                    ui.label(proj["name"]).classes("text-2xl font-bold text-slate-100")
                    if proj.get("description"):
                        ui.label(proj["description"]).classes("text-sm text-slate-400")
                    ui.label(
                        f"Target: {proj['target_runs_per_case']} runs/case · Min {proj['min_valid_shots_per_run']} valid shots/run"
                    ).classes("text-xs text-slate-500")

                with ui.row().classes("gap-2"):
                    ui.button(
                        "+ Add Test Case",
                        on_click=lambda: open_case_dialog(
                            proj["id"],
                            ref_data,
                            on_saved=on_case_saved,
                            template_case=state["last_template"],
                        ),
                    ).props("no-caps").classes("text-xs bg-emerald-600 text-white")

                    ui.button(
                        "Chart Studio",
                        icon="bar_chart",
                        on_click=lambda: open_chart_studio(proj, cases, ref_data, omnibus=omnibus),
                    ).props("outline no-caps").classes("text-xs text-sky-300 border-sky-700 bg-sky-950/50")

                    ui.button(
                        "Delete Project",
                        on_click=lambda: confirm_delete_project(proj),
                    ).props("outline no-caps").classes("text-xs text-rose-300 border-rose-800 bg-rose-950/60")

            # Comparison Chart
            render_project_comparison_chart(cases, omnibus, ref_data, on_case_click=jump_to_case)

            # Test Cases Header & Sort Bar
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                ui.label("Test Cases (click any row to expand runs)").classes("text-sm font-semibold text-slate-300")
                with ui.row().classes("gap-1.5"):
                    for field, label in [
                        ("id", "ID"),
                        ("app", "App"),
                        ("fg", "Frame Gen"),
                        ("runs", "Runs"),
                        ("geomean", "Geomean"),
                        ("stddev", "StdDev"),
                        ("status", "Status"),
                    ]:
                        arrow = (" ▲" if state["sort_asc"] else " ▼") if state["sort_by"] == field else ""
                        ui.button(f"{label}{arrow}", on_click=lambda f=field: set_sort(f)).props(
                            "dense outline no-caps"
                        ).classes("text-xs text-slate-300 border-slate-700")

            # Sort Test Cases
            status_rank = {"IN-PROGRESS": 0, "PLANNED": 1, "COMPLETED": 2}
            key_fn = {
                "id": lambda c: c["id"],
                "app": lambda c: (c["tested_app"] or "").lower(),
                "fg": lambda c: fg_title(c).lower(),
                "runs": lambda c: c["run_count"],
                "geomean": lambda c: c["stats"]["geomean"] if c["stats"]["geomean"] is not None else 1e9,
                "stddev": lambda c: c["stats"]["stddev"] if c["stats"]["stddev"] is not None else 1e9,
                "status": lambda c: status_rank.get(c["status"], 99),
            }[state["sort_by"]]
            sorted_cases = sorted(cases, key=key_fn, reverse=not state["sort_asc"])

            if not sorted_cases:
                ui.label('No test cases yet. Click "+ Add Test Case".').classes(
                    "w-full text-center text-slate-500 py-8"
                )
                return

            # Expandable Test Case Rows
            with ui.column().classes("w-full gap-1.5"):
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
        osltt_label = build_osltt_label(tc)
        loaded = {"done": False}
        drawer_holder: ui.column | None = None

        def load_drawer() -> None:
            if not loaded["done"] and drawer_holder is not None:
                loaded["done"] = True
                with drawer_holder:
                    render_runs_drawer(tc, proj, on_data_changed=on_refresh)

        def on_toggle(e: Any) -> None:
            if e.value:
                state["expanded_case_ids"].add(tc["id"])
                load_drawer()
            else:
                state["expanded_case_ids"].discard(tc["id"])

        def copy_label() -> None:
            ui.clipboard.write(osltt_label)
            ui.notify(f"Copied {osltt_label}", type="positive")

        def confirm_delete_case() -> None:
            with ui.dialog() as dlg, ui.card().classes("bg-slate-900 border border-slate-700 p-5 gap-4"):
                ui.label(
                    f'Delete test case #{tc["id"]} ({tc["tested_app"]} · {fg_title(tc)}) and all its runs?'
                ).classes("text-sm text-slate-200")

                def do_delete() -> None:
                    services.delete_test_case(tc["id"])
                    state["expanded_case_ids"].discard(tc["id"])
                    dlg.close()
                    ui.notify(f"Deleted test case #{tc['id']}", type="info")
                    on_refresh()

                with ui.row().classes("w-full justify-end gap-2"):
                    ui.button("Cancel", on_click=dlg.close).props("flat no-caps").classes("text-slate-400")
                    ui.button("Delete", on_click=do_delete).props("no-caps").classes("bg-rose-700 text-white")

            dlg.open()

        with ui.expansion(value=is_expanded, on_value_change=on_toggle).props(
            f'id="tc-row-{tc["id"]}"'
        ).classes(
            "w-full bg-slate-900 border border-slate-800 rounded-lg scroll-mt-20"
        ) as exp:
            with exp.add_slot("header"):
                with ui.row().classes("w-full items-center justify-between gap-4 pr-2 flex-nowrap"):
                    with ui.row().classes("items-center gap-4 flex-nowrap min-w-0 flex-1"):
                        ui.label(f"#{tc['id']}").classes("font-mono text-xs text-slate-400 w-9 shrink-0")

                        with ui.column().classes("gap-0 w-48 shrink-0"):
                            ui.label(tc["tested_app"]).classes("text-sm font-medium text-slate-100 truncate")
                            cap_str = (
                                f"Cap: {tc['tested_framerate_cap']}"
                                + (f" ({tc['tested_framerate_cap_provider']})" if tc.get("tested_framerate_cap_provider") else "")
                                if tc.get("tested_framerate_cap") and tc["tested_framerate_cap"] > 0
                                else "Uncapped"
                            )
                            ui.label(f"{tc.get('tested_latency_reduction_tech') or 'No Lat-Tech'} · {cap_str}").classes(
                                "text-[11px] text-slate-400 truncate"
                            )

                        # Copyable OSLTT Label
                        with ui.row().classes(
                            "items-center justify-between gap-2 bg-slate-950 border border-slate-800 rounded px-2.5 py-1 w-72 xl:w-96 shrink-0 flex-nowrap"
                        ).on("click.stop", lambda: None):
                            ui.label(osltt_label).classes("font-mono text-[11px] text-slate-300 truncate").tooltip(osltt_label)
                            ui.button("Copy", on_click=copy_label).props("flat dense no-caps").classes(
                                "text-[11px] text-emerald-400 shrink-0"
                            )

                        with ui.column().classes("gap-0 w-52 shrink-0"):
                            ui.label(f"{tc['display_model']} ({tc['tested_refresh_rate_hz']:g} Hz)").classes("text-xs text-slate-300 truncate")
                            ui.label(
                                f"V-Sync: {tc['tested_v_sync_condition']} · VRR: {'ON' if tc['tested_vrr_condition'] else 'OFF'}"
                            ).classes("text-[11px] text-slate-500")

                        with ui.column().classes("gap-1 min-w-0 flex-1"):
                            ui.label(fg_title(tc)).classes("text-xs font-semibold text-slate-200")
                            render_fg_pills(tc)

                    with ui.row().classes("items-center gap-5 font-mono text-xs shrink-0 flex-nowrap"):
                        ui.label(f"{tc['run_count']} / {proj['target_runs_per_case']}").classes(
                            "w-12 text-right "
                            + ("text-emerald-400" if tc["run_count"] >= proj["target_runs_per_case"] else "text-amber-400")
                        )
                        ui.label(f"{fmt(tc['stats']['geomean'])} ms").classes("text-emerald-300 w-20 text-right")
                        ui.label(f"±{fmt(tc['stats']['stddev'])}").classes("text-slate-400 w-16 text-right")
                        with ui.element("div").classes("w-28 flex justify-center"):
                            status_pill(tc["status"])

                        with ui.row().classes("gap-1 shrink-0").on("click.stop", lambda: None):
                            ui.button(
                                "Edit",
                                on_click=lambda: open_case_dialog(
                                    proj["id"], ref_data, on_saved=on_case_saved, editing_case=tc
                                ),
                            ).props("flat dense no-caps").classes("text-xs text-sky-400")
                            ui.button("Delete", on_click=confirm_delete_case).props("flat dense no-caps").classes(
                                "text-xs text-rose-400"
                            )

            drawer_holder = ui.column().classes("w-full p-4 gap-4 bg-slate-950/50 border-t border-slate-800")
            if is_expanded:
                load_drawer()

    workspace()


init_db()
ui.run(title="Latency Lab", port=8080, reload=True)
