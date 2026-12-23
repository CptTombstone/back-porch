from __future__ import annotations

import math
from typing import Any, Callable

from nicegui import run, ui

from analysis.metrics import (
    DEFAULT_CI_TARGET_MODE,
    DEFAULT_CI_TARGET_PCT,
    PRECISION_TIERS,
    format_project_precision_summary,
    normalize_ci_target_mode,
    precision_tier_for_config,
)
import publish_release as release_exporter
import services
from stats import DEFAULT_TARGET_MOE_MS
from ui.matrix_planner import (
    build_matrix_planner_state,
    open_matrix_planner_dialog,
    render_matrix_planner_workspace,
)


_PRECISION_PRESET_OPTIONS: dict[str, str] = {
    "screening": PRECISION_TIERS["screening"]["label"],
    "standard": PRECISION_TIERS["standard"]["label"],
    "strict": PRECISION_TIERS["strict"]["label"],
    "custom_pct": "Custom (%)",
    "absolute": "Custom Fixed (native unit)",
}


def _render_precision_target_selector(
    *,
    init_mode: str = DEFAULT_CI_TARGET_MODE,
    init_pct: float = DEFAULT_CI_TARGET_PCT,
    init_abs: float = DEFAULT_TARGET_MOE_MS,
) -> Callable[[], tuple[str, float, float]]:
    """Render unified Project Precision Target selector with live resolvable-delta helper."""
    norm_mode = normalize_ci_target_mode(init_mode)
    cur_pct = max(0.1, float(init_pct or DEFAULT_CI_TARGET_PCT))
    cur_abs = max(0.1, float(init_abs or DEFAULT_TARGET_MOE_MS))
    init_preset = precision_tier_for_config(norm_mode, cur_pct)

    state: dict[str, Any] = {
        "preset": init_preset,
        "pct": cur_pct,
        "abs": cur_abs,
    }

    def _helper_text() -> str:
        p = state["preset"]
        if p == "absolute":
            v = max(0.05, float(state["abs"] or DEFAULT_TARGET_MOE_MS))
            res_d = math.sqrt(2.0) * v
            return (
                f"Fixed (±{v:g} native units) · Resolves ≥ {res_d:.2g}-unit two-case differences "
                "using the active metric's native unit (ms, FPS, W, or mJ/frame)."
            )
        pct_v = float(PRECISION_TIERS[p]["pct"]) if p in PRECISION_TIERS else max(0.1, float(state["pct"] or DEFAULT_CI_TARGET_PCT))
        res_pct = math.sqrt(2.0) * pct_v
        tier_lbl = PRECISION_TIERS[p]["label"] if p in PRECISION_TIERS else f"Custom (±{pct_v:g}%)"
        return (
            f"{tier_lbl} · Resolves ≥ {res_pct:.1f}% differences across Latency, FPS, Frametime, "
            "and Energy (with practical measurement noise floors)."
        )

    with ui.column().classes("w-full gap-1.5"):
        with ui.row().classes("w-full gap-2.5 items-center flex-nowrap"):
            preset_sel = ui.select(
                _PRECISION_PRESET_OPTIONS,
                value=init_preset,
                label="Precision Target",
            ).props("dense outlined options-dense").classes("flex-1")

            custom_pct_in = ui.number(
                "Target (± %)",
                value=cur_pct,
                min=0.1,
                max=50.0,
                step=0.25,
                format="%.2f",
            ).props("dense outlined").classes("w-36 ll-num")

            custom_abs_in = ui.number(
                "Fixed (± unit)",
                value=cur_abs,
                min=0.1,
                max=5000.0,
                step=0.1,
                format="%.2f",
            ).props("dense outlined").classes("w-36 ll-num")

        helper_lbl = ui.label(_helper_text()).classes("text-[0.6875rem] ll-text-subtle leading-snug")

    def _sync_vis() -> None:
        p = str(preset_sel.value or "standard")
        state["preset"] = p
        custom_pct_in.set_visibility(p == "custom_pct")
        custom_abs_in.set_visibility(p == "absolute")
        helper_lbl.set_text(_helper_text())

    def _on_pct_change(e: Any) -> None:
        try:
            state["pct"] = max(0.1, min(50.0, float(e.value)))
        except (TypeError, ValueError):
            pass
        helper_lbl.set_text(_helper_text())

    def _on_abs_change(e: Any) -> None:
        try:
            state["abs"] = max(0.05, float(e.value))
        except (TypeError, ValueError):
            pass
        helper_lbl.set_text(_helper_text())

    preset_sel.on_value_change(lambda _e: _sync_vis())
    custom_pct_in.on_value_change(_on_pct_change)
    custom_abs_in.on_value_change(_on_abs_change)
    _sync_vis()

    def _read() -> tuple[str, float, float]:
        p = str(preset_sel.value or "standard")
        if p == "absolute":
            val_abs = max(0.1, float(custom_abs_in.value if custom_abs_in.value not in (None, "") else cur_abs))
            return ("absolute", cur_pct, val_abs)
        if p in PRECISION_TIERS:
            val_pct = float(PRECISION_TIERS[p]["pct"])
        else:
            val_pct = max(0.1, min(50.0, float(custom_pct_in.value if custom_pct_in.value not in (None, "") else cur_pct)))
        return ("relative", val_pct, cur_abs)

    return _read


def format_compact_sample_count(count: int | None) -> str:
    """Format large sample/frame counts compactly for the Projects Portfolio table."""
    n = int(count or 0)
    if n <= 0:
        return "—"
    if n < 10_000:
        return f"{n:,}"
    if n < 1_000_000:
        return f"{n / 1000.0:.1f}k"
    return f"{n / 1_000_000.0:.2f}M"


def open_edit_project_dialog(
    editing_proj: dict[str, Any],
    *,
    on_saved: Callable[[], None],
) -> None:
    """Open the Edit Project modal with target runs, min shots, and unified Precision Target."""
    with ui.dialog() as dlg, ui.card().classes("ll-dialog w-full max-w-md p-5 gap-3"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label(f"Edit Project #{editing_proj['id']}").classes("text-base font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        name_in = ui.input("Name *", value=editing_proj.get("name") or "").props("dense outlined").classes("w-full")
        desc_in = ui.textarea("Description", value=editing_proj.get("description") or "").props(
            "dense outlined rows=2"
        ).classes("w-full")
        with ui.row().classes("w-full gap-2.5 flex-nowrap"):
            runs_in = ui.number(
                "Target Runs / Case",
                value=int(editing_proj.get("target_runs_per_case") or 3),
                min=1,
            ).props("dense outlined").classes("flex-1 ll-num")
            shots_in = ui.number(
                "Min Valid Shots / Run",
                value=int(editing_proj.get("min_valid_shots_per_run") or 30),
                min=1,
            ).props("dense outlined").classes("flex-1 ll-num")

        read_precision = _render_precision_target_selector(
            init_mode=str(editing_proj.get("ci_target_mode") or DEFAULT_CI_TARGET_MODE),
            init_pct=float(editing_proj.get("ci_target_pct") or DEFAULT_CI_TARGET_PCT),
            init_abs=float(editing_proj.get("target_ci_moe_ms") or DEFAULT_TARGET_MOE_MS),
        )

        def save_proj() -> None:
            name_val = (name_in.value or "").strip()
            if not name_val:
                ui.notify("Project name is required", type="warning")
                return
            t_runs = max(1, int(runs_in.value or 3))
            m_shots = max(1, int(shots_in.value or 30))
            ci_mode, ci_pct, ci_abs = read_precision()
            try:
                services.update_project(
                    int(editing_proj["id"]),
                    name=name_val,
                    description=desc_in.value,
                    target_runs_per_case=t_runs,
                    min_valid_shots_per_run=m_shots,
                    target_ci_moe_ms=ci_abs,
                    ci_target_mode=ci_mode,
                    ci_target_pct=ci_pct,
                )
            except Exception as exc:
                ui.notify(f"Failed updating project: {exc}", type="negative")
                return
            dlg.close()
            ui.notify(f'Updated project "{name_val}"', type="positive")
            on_saved()

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button("Save Changes", on_click=save_proj).props("dense no-caps").classes("ll-btn-primary px-3.5")

    dlg.open()


def open_new_project_wizard(
    *,
    on_created: Callable[[int], None],
) -> None:
    """Open the 2-step New Project wizard (Details & Targets -> Optional Experiment Matrix Planner)."""
    ref_data = services.get_reference_data()
    has_matrix_refs = bool(ref_data.get("applications") and ref_data.get("displays"))
    m_state = build_matrix_planner_state(ref_data, project_id=None) if has_matrix_refs else None

    _step1_style = "width: min(92vw, 44rem); max-width: 96vw; height: auto;"
    _step2_style = "width: 96vw; max-width: 112rem; height: 90vh;"

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-2 column no-wrap overflow-hidden").style(
        _step1_style
    ) as dlg_card:
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b shrink-0"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("create_new_folder", size="18px").classes("ll-text-accent")
                ui.label("New Project Wizard").classes("text-base font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        with ui.stepper().props("flat keep-alive header-nav=false").classes(
            "ll-wizard-stepper flex-1 min-h-0"
        ) as stepper:
            # --- STEP 1: Project Details & Targets ---
            with ui.step("Project Details & Targets", icon="tune"):
                with ui.column().classes("w-full py-2 gap-3"):
                    ui.label("Configure project metadata and statistical precision targets.").classes(
                        "text-xs ll-text-muted"
                    )
                    name_in = ui.input(
                        "Name *", placeholder="e.g. Lossless Scaling 3.3.0 Release"
                    ).props("dense outlined").classes("w-full")
                    desc_in = ui.textarea(
                        "Description",
                        placeholder="Hardware rig, driver version, or test matrix notes (optional)",
                    ).props("dense outlined rows=3").classes("w-full")
                    with ui.row().classes("w-full gap-3 flex-nowrap"):
                        runs_in = ui.number(
                            "Target Runs / Case", value=3, min=1
                        ).props("dense outlined").classes("flex-1 ll-num")
                        shots_in = ui.number(
                            "Min Valid Shots / Run", value=30, min=1
                        ).props("dense outlined").classes("flex-1 ll-num")

                    read_precision = _render_precision_target_selector(
                        init_mode=DEFAULT_CI_TARGET_MODE,
                        init_pct=DEFAULT_CI_TARGET_PCT,
                        init_abs=DEFAULT_TARGET_MOE_MS,
                    )

                    def _read_step1() -> dict[str, Any] | None:
                        name_val = (name_in.value or "").strip()
                        if not name_val:
                            ui.notify("Project name is required", type="warning")
                            return None
                        ci_mode, ci_pct, ci_abs = read_precision()
                        return {
                            "name": name_val,
                            "description": desc_in.value,
                            "target_runs_per_case": max(1, int(runs_in.value or 3)),
                            "min_valid_shots_per_run": max(1, int(shots_in.value or 30)),
                            "target_ci_moe_ms": ci_abs,
                            "ci_target_mode": ci_mode,
                            "ci_target_pct": ci_pct,
                        }

                    def _create_empty() -> None:
                        meta = _read_step1()
                        if not meta:
                            return
                        try:
                            pid = services.create_project(**meta)
                            dlg.close()
                            ui.notify(f'Created project "{meta["name"]}"', type="positive")
                            on_created(pid)
                        except Exception as exc:
                            ui.notify(f"Failed creating project: {exc}", type="negative")

                    def _go_step2() -> None:
                        if not _read_step1():
                            return
                        dlg_card.style(replace=_step2_style if has_matrix_refs else _step1_style)
                        stepper.next()

                    def _go_step1() -> None:
                        stepper.previous()
                        dlg_card.style(replace=_step1_style)

                    with ui.row().classes("w-full justify-between items-center gap-2 pt-3 mt-1 ll-divider-t"):
                        ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes(
                            "ll-btn-ghost px-3"
                        )
                        with ui.row().classes("items-center gap-2"):
                            ui.button(
                                "Create Empty Project",
                                icon="add",
                                color=None,
                                on_click=_create_empty,
                            ).props("dense no-caps").classes("ll-btn-secondary px-3")
                            ui.button(
                                "Next: Plan Test Matrix",
                                icon="arrow_forward",
                                on_click=_go_step2,
                            ).props("dense no-caps").classes("ll-btn-primary px-3.5")

            # --- STEP 2: Plan Initial Test Matrix (Optional) ---
            with ui.step("Plan Initial Test Matrix (Optional)", icon="grid_on"):
                if not has_matrix_refs or m_state is None:
                    with ui.column().classes("w-full py-4 gap-3"):
                        with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-warn text-xs"):
                            ui.icon("warning_amber", size="16px").classes("ll-text-warning shrink-0")
                            ui.label(
                                "Add at least one Application and Display in '4. Library & DB' before planning a test matrix."
                            ).classes("ll-text")
                        with ui.row().classes("w-full justify-between items-center pt-2 ll-divider-t"):
                            ui.button("Back", icon="arrow_back", color=None, on_click=_go_step1).props(
                                "flat dense no-caps"
                            ).classes("ll-btn-ghost px-3")
                            ui.button(
                                "Create Empty Project",
                                icon="add",
                                on_click=_create_empty,
                            ).props("dense no-caps").classes("ll-btn-primary px-3.5")
                else:
                    with ui.column().classes("w-full flex-1 min-h-0 gap-2 column no-wrap overflow-hidden"):
                        def _render_wizard_footer(selected_rows: list[dict[str, Any]]) -> None:
                            def _create_with_matrix() -> None:
                                meta = _read_step1()
                                if not meta:
                                    _go_step1()
                                    return
                                try:
                                    res = services.create_project_with_matrix(
                                        **meta,
                                        planned_rows=list(selected_rows),
                                    )
                                    dlg.close()
                                    n_c = int(res["created_count"])
                                    msg = (
                                        f'Created project "{meta["name"]}" with {n_c} planned case{"s" if n_c != 1 else ""}'
                                        if n_c > 0
                                        else f'Created empty project "{meta["name"]}"'
                                    )
                                    ui.notify(msg, type="positive")
                                    on_created(int(res["project_id"]))
                                except Exception as exc:
                                    ui.notify(f"Failed creating project & matrix: {exc}", type="negative")

                            with ui.row().classes(
                                "w-full justify-between items-center gap-2 pt-2 ll-divider-t shrink-0"
                            ):
                                ui.button("Back", icon="arrow_back", color=None, on_click=_go_step1).props(
                                    "flat dense no-caps"
                                ).classes("ll-btn-ghost px-3")
                                with ui.row().classes("items-center gap-2"):
                                    ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes(
                                        "ll-btn-ghost px-3"
                                    )
                                    n_sel = len(selected_rows)
                                    btn_lbl = (
                                        f"Create Project & {n_sel} Case{'s' if n_sel != 1 else ''}"
                                        if n_sel > 0
                                        else "Create Empty Project"
                                    )
                                    ui.button(
                                        btn_lbl,
                                        icon="add_task" if n_sel > 0 else "add",
                                        on_click=_create_with_matrix,
                                    ).props("dense no-caps").classes("ll-btn-primary px-3.5")

                        render_matrix_planner_workspace(m_state, render_footer=_render_wizard_footer)

    dlg.open()


def open_publish_release_dialog(projects: list[dict[str, Any]]) -> None:
    """Open the Cumulative Release ZIP export modal."""
    published = [p for p in projects if p.get("is_published")]
    total_cases = sum(int(p.get("publishable_case_count", p.get("test_case_count") or 0)) for p in published)
    total_runs = sum(int(p.get("publishable_run_count", p.get("run_count") or 0)) for p in published)
    total_priv = sum(int(p.get("private_case_count") or 0) for p in published)

    with ui.dialog() as dlg, ui.card().classes("ll-dialog w-full max-w-lg p-5 gap-3"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label("Publish Cumulative Release ZIP").classes("text-base font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        if not published:
            with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-warn text-xs"):
                ui.icon("warning_amber", size="16px").classes("ll-text-warning shrink-0")
                ui.label(
                    "No projects are marked Publish yet. Check at least one project in the table first."
                ).classes("ll-text")
            with ui.row().classes("w-full justify-end pt-2 ll-divider-t"):
                ui.button("Close", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            dlg.open()
            return

        priv_note = f" · {total_priv} private excluded" if total_priv > 0 else ""
        with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-ok text-xs"):
            ui.icon("inventory_2", size="16px").classes("ll-text-positive shrink-0")
            ui.label(
                f"Cumulative Bundle: {len(published)} published project(s) · {total_cases} cases · {total_runs} runs{priv_note}"
            ).classes("ll-text font-medium ll-num")

        with ui.column().classes("w-full gap-0.5 text-xs ll-text-muted"):
            ui.label("Included Projects (is_published = 1)").classes("ll-section-label mb-1")
            for p in published:
                pub_c = int(p.get("publishable_case_count", p.get("test_case_count") or 0))
                pub_r = int(p.get("publishable_run_count", p.get("run_count") or 0))
                priv_c = int(p.get("private_case_count") or 0)
                p_priv = f", {priv_c} private excluded" if priv_c > 0 else ""
                ui.label(f"• {p['name']} ({pub_c} cases, {pub_r} runs{p_priv})").classes("ll-text")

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
                ui.notify(
                    f"Exported {out_path.name} ({out_path.stat().st_size / (1024 * 1024):.1f} MB)",
                    type="positive",
                )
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


def render_projects_tab(
    state: dict[str, Any],
    *,
    on_select_project: Callable[[int, bool], None],
    on_data_changed: Callable[[], None],
    on_delete_project: Callable[[dict[str, Any]], None],
) -> None:
    """Render Tab 1: Projects Portfolio & Release Curation."""
    projects = state["projects"]

    def _on_created_project(pid: int) -> None:
        state["projects"] = services.list_projects()
        on_select_project(pid, True)

    with ui.column().classes("w-full gap-0"):
        # Flat CapFrameX Toolbar
        with ui.row().classes(
            "w-full items-center justify-between px-3 py-2 ll-surface-alt ll-border-b flex-wrap gap-2"
        ):
            with ui.row().classes("items-baseline gap-2"):
                ui.label("Projects Portfolio").classes("ll-section-label")
                ui.label(f"({len(projects)} projects)").classes("text-xs ll-text-subtle ll-num")
            with ui.row().classes("items-center gap-2"):
                ui.button(
                    "New Project",
                    icon="add",
                    color=None,
                    on_click=lambda: open_new_project_wizard(on_created=_on_created_project),
                ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")
                ui.button(
                    "Publish Release ZIP",
                    icon="archive",
                    on_click=lambda: open_publish_release_dialog(state["projects"]),
                ).props("dense no-caps").classes("ll-btn-primary text-xs px-3")

        if not projects:
            with ui.column().classes("w-full py-16 items-center gap-3"):
                ui.icon("folder_open", size="36px").classes("ll-text-subtle")
                ui.label("No projects yet. Create one to start benchmarking.").classes("text-sm ll-text-muted")
                ui.button(
                    "Create Project",
                    icon="add",
                    on_click=lambda: open_new_project_wizard(on_created=_on_created_project),
                ).props("dense no-caps").classes("ll-btn-primary text-xs px-3.5")
            return

        with ui.element("div").classes("w-full overflow-x-auto"):
            with ui.row().classes("w-full ll-table-head px-3 py-2 items-center flex-nowrap gap-3"):
                ui.label("Publish").classes("w-14 shrink-0")
                ui.label("Project Name & Description").classes("flex-1 min-w-[14rem]")
                ui.label("Progress").classes("w-32 shrink-0")
                ui.label("Runs").classes("w-12 text-right shrink-0")
                ui.label("Samples").classes("w-28 shrink-0")
                ui.label("CI Target").classes("w-36 shrink-0")
                ui.label("Data Health").classes("w-36 shrink-0")
                ui.label("Last Modified").classes("w-24 shrink-0")
                ui.label("Action").classes("w-60 text-right shrink-0")

            for p in projects:
                pid = int(p["id"])
                is_active = pid == state["project_id"]
                total_c = int(p.get("test_case_count") or 0)
                done_c = int(p.get("completed_case_count") or 0)
                pct = int(round((done_c / total_c) * 100)) if total_c > 0 else 0
                run_cnt = int(p.get("run_count") or 0)
                out_cnt = int(p.get("outlier_count") or 0)
                osltt_n = int(p.get("osltt_sample_count") or 0)
                pm_n = int(p.get("presentmon_sample_count") or 0)
                ci_target = float(p.get("target_ci_moe_ms") or DEFAULT_TARGET_MOE_MS)
                ci_mode = normalize_ci_target_mode(p.get("ci_target_mode"))
                ci_pct_cfg = float(p.get("ci_target_pct") or DEFAULT_CI_TARGET_PCT)
                ci_summary_lbl = format_project_precision_summary(ci_mode, ci_pct_cfg, ci_target)
                ci_total = int(p.get("ci_target_case_count", p.get("publishable_case_count", total_c)) or 0)
                ci_conv = int(p.get("ci_converged_count") or 0)
                ci_pct = p.get("ci_converged_pct")
                priv_c = int(p.get("private_case_count") or 0)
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
                    # Publish checkbox
                    with ui.row().classes("w-14 shrink-0 items-center"):
                        ui.checkbox(
                            value=bool(p.get("is_published")),
                            on_change=on_pub_toggle,
                        ).props("dense").tooltip("Include in cumulative GitHub Release ZIP (is_published)")

                    # Name, Description & Targets subtitle
                    with ui.column().classes("flex-1 min-w-[14rem] gap-0.5"):
                        ui.label(p["name"]).classes("text-[0.845rem] font-semibold ll-text truncate")
                        desc_bits: list[str] = []
                        if p.get("description"):
                            desc_bits.append(str(p["description"]))
                        desc_bits.append(
                            f"Target: {p['target_runs_per_case']} runs/case · Min {p['min_valid_shots_per_run']} samples/run · CI {ci_summary_lbl}"
                        )
                        ui.label(" · ".join(desc_bits)).classes("text-xs ll-text-muted truncate")

                    # Flat Progress Bar + completed / total
                    with ui.row().classes("w-32 shrink-0 items-center gap-1.5 flex-nowrap"):
                        with ui.element("div").classes("ll-progress-track"):
                            ui.element("div").classes("ll-progress-fill").style(f"width: {pct}%;")
                        ui.label(f"{done_c}/{total_c}").classes("ll-num text-xs ll-text whitespace-nowrap")

                    # Runs Count
                    ui.label(str(run_cnt)).classes("w-12 text-right shrink-0 ll-num text-xs ll-text")

                    # Samples (two-line OSLTT + PresentMon cell)
                    with ui.column().classes("w-28 shrink-0 gap-0 leading-tight ll-num").tooltip(
                        f"OSLTT valid shots: {osltt_n:,} · PresentMon frames/samples: {pm_n:,}"
                    ):
                        osltt_txt = f"{osltt_n:,} OSLTT" if osltt_n > 0 else "— OSLTT"
                        pm_txt = f"{format_compact_sample_count(pm_n)} PM" if pm_n > 0 else "— PM"
                        ui.label(osltt_txt).classes("text-[0.72rem] ll-text whitespace-nowrap")
                        ui.label(pm_txt).classes("text-[0.6875rem] ll-text-muted whitespace-nowrap")

                    # CI Target Convergence column (excludes COMPLETED-PRIVATE cases)
                    ci_tip = f"Publishable cases converged within {ci_summary_lbl} 95% CI ({ci_conv} of {ci_total}"
                    ci_tip += f", {priv_c} private excluded)" if priv_c > 0 else ")"
                    with ui.column().classes("w-36 shrink-0 gap-0.5").tooltip(ci_tip):
                        if ci_total == 0 or ci_pct is None:
                            ui.label("—").classes("ll-num text-xs ll-text-subtle")
                        else:
                            ci_pct_int = int(ci_pct)
                            if ci_pct_int >= 100:
                                ci_badge_cls = "ll-badge ll-badge-ok"
                                fill_color = "var(--ll-positive)"
                            elif ci_pct_int > 0:
                                ci_badge_cls = "ll-badge ll-badge-info"
                                fill_color = "var(--ll-info)"
                            else:
                                ci_badge_cls = "ll-badge ll-badge-neutral"
                                fill_color = "var(--ll-border-strong)"
                            with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                                ui.label(f"{ci_pct_int}% ({ci_conv}/{ci_total})").classes(
                                    f"{ci_badge_cls} ll-num whitespace-nowrap"
                                )
                            with ui.element("div").classes("ll-progress-track").style("width: 100%; max-width: 7.5rem;"):
                                ui.element("div").classes("ll-progress-fill").style(
                                    f"width: {ci_pct_int}%; background-color: {fill_color};"
                                )

                    # Data Health Metric
                    with ui.row().classes("w-36 shrink-0 items-center"):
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
                        "w-24 shrink-0 ll-num text-xs ll-text-muted"
                    )

                    # Actions: Open Workbench + Plan Matrix + Edit + Delete
                    with ui.row().classes("w-60 justify-end items-center gap-1 shrink-0 flex-nowrap"):
                        ui.button(
                            "Open Workbench",
                            on_click=lambda xid=pid: on_select_project(xid, True),
                        ).props("dense no-caps icon-right=arrow_forward").classes(
                            "ll-btn-primary text-xs px-2.5 whitespace-nowrap"
                        )
                        ui.button(
                            icon="grid_on",
                            on_click=lambda xid=pid, pname=p["name"]: open_matrix_planner_dialog(
                                xid,
                                on_created=on_data_changed,
                                seed_title=pname,
                            ),
                        ).props("flat round dense size=sm").classes("ll-btn-ghost").tooltip("Plan Matrix")
                        ui.button(
                            icon="edit",
                            on_click=lambda proj=p: open_edit_project_dialog(proj, on_saved=on_data_changed),
                        ).props("flat round dense size=sm").classes("ll-btn-ghost").tooltip("Edit Project")
                        ui.button(
                            icon="delete_outline",
                            on_click=lambda proj=p: on_delete_project(proj),
                        ).props("flat round dense size=sm").classes("ll-btn-danger-ghost").tooltip("Delete Project")
