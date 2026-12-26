from __future__ import annotations

import math
from typing import Any, Callable

from nicegui import run, ui

from analysis.metrics import (
    DEFAULT_CI_TARGET_MODE,
    DEFAULT_CI_TARGET_PCT,
    DEFAULT_PROJECT_DOMAIN,
    PRECISION_TIERS,
    PROJECT_DOMAIN_ORDER,
    PROJECT_DOMAINS,
    format_project_precision_summary,
    normalize_ci_target_mode,
    normalize_project_domain,
    precision_tier_for_config,
    project_domain_meta,
)
from analysis.settings import COMMON_SETTING_TEMPLATES
import publish_release as release_exporter
import services
from stats import DEFAULT_TARGET_MOE_MS
from ui.app_compat_picker import render_app_tech_compat_picker
from ui.case_matrix_dialogs import (
    open_inline_new_preset_dialog,
    open_inline_new_scene_dialog,
    open_inline_new_version_dialog,
)
from ui.helpers import (
    build_author_filter_options,
    current_client,
    format_bytes,
    matches_author_filter,
    safe_notify,
)
from ui.identity_sync_panel import trigger_single_project_bundle_export
from ui.matrix_planner import (
    build_matrix_planner_state,
    open_matrix_planner_dialog,
    render_matrix_planner_workspace,
)
from ui.refresh_coalescer import guard_refreshable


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


def _render_primary_domain_selector(
    *,
    init_domain: str = DEFAULT_PROJECT_DOMAIN,
    on_change: Callable[[str], None] | None = None,
) -> Callable[[], str]:
    """Render crisp 4-domain Primary Domain selector with contextual 1-line helper hint."""
    state: dict[str, str] = {"domain": normalize_project_domain(init_domain)}

    with ui.column().classes("w-full gap-1.5"):
        ui.label("Primary Benchmark Domain").classes("ll-section-label")

        @ui.refreshable
        def _pills() -> None:
            cur = state["domain"]
            with ui.row().classes("w-full gap-1.5 flex-nowrap"):
                for dom_key in PROJECT_DOMAIN_ORDER:
                    meta = PROJECT_DOMAINS[dom_key]
                    is_on = cur == dom_key

                    def _pick(k: str = dom_key) -> None:
                        if state["domain"] == k:
                            return
                        state["domain"] = k
                        _pills.refresh()
                        if on_change is not None:
                            on_change(k)

                    ui.button(
                        str(meta["label"]),
                        icon=str(meta["icon"]),
                        color=None,
                        on_click=_pick,
                    ).props("dense no-caps").classes(
                        ("ll-btn-primary" if is_on else "ll-btn-secondary") + " text-xs flex-1"
                    )
            ui.label(str(PROJECT_DOMAINS[cur]["hint"])).classes("text-[0.6875rem] ll-text-subtle leading-snug")

        _pills()

    return lambda: state["domain"]


def open_edit_project_dialog(
    editing_proj: dict[str, Any],
    *,
    on_saved: Callable[[], None],
) -> None:
    """Open the Edit Project modal with Primary Domain, target runs, min samples, and Precision Target."""
    init_dom = normalize_project_domain(editing_proj.get("primary_domain"))
    init_dom_meta = project_domain_meta(init_dom)

    with ui.dialog() as dlg, ui.card().classes("ll-dialog w-full max-w-lg p-5 gap-3"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label(f"Edit Project #{editing_proj['id']}").classes("text-base font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        shots_holder: dict[str, Any] = {"ctrl": None}

        def _on_dom_change(new_dom: str) -> None:
            ctrl = shots_holder.get("ctrl")
            if ctrl is not None:
                ctrl.props(f'label="{project_domain_meta(new_dom)["sample_target_label"]}"')
                ctrl.update()

        read_domain = _render_primary_domain_selector(init_domain=init_dom, on_change=_on_dom_change)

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
                str(init_dom_meta["sample_target_label"]),
                value=int(editing_proj.get("min_valid_shots_per_run") or 30),
                min=1,
            ).props("dense outlined").classes("flex-1 ll-num")
            shots_holder["ctrl"] = shots_in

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
            prim_dom = read_domain()
            try:
                services.update_project(
                    int(editing_proj["id"]),
                    name=name_val,
                    description=desc_in.value,
                    primary_domain=prim_dom,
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
    """Open the 3-step New Project Wizard:
      Step 1: Project Details & Targets
      Step 2: Application & Compatibility (with inline New App, Versions, Presets, and Common Knobs)
      Step 3: Plan Conditions (scoped Plan Matrix with compatibility filtering & Multi-Game loop)
    """
    init_ref = services.get_reference_data()
    init_apps = init_ref.get("applications") or []
    init_app_id = int(init_apps[0]["id"]) if init_apps else None

    wiz: dict[str, Any] = {
        "ref_data": init_ref,
        "created_project_id": None,
        "total_saved_cases": 0,
        "saved_games": [],  # list[tuple[str, int]]
        "selected_app_id": init_app_id,
        "selected_version_id": None,
        "selected_preset_id": None,
        "selected_scene_ids": [],
        "show_new_app_form": not bool(init_apps),
        "m_state": None,
    }

    _step1_style = "width: min(92vw, 44rem); max-width: 96vw; height: auto;"
    _step2_style = "width: min(94vw, 56rem); max-width: 96vw; max-height: 90vh;"
    _step3_style = "width: 96vw; max-width: 112rem; height: 90vh;"

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-2 column no-wrap overflow-hidden").style(
        _step1_style
    ) as dlg_card:
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b shrink-0"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("create_new_folder", size="18px").classes("ll-text-accent")
                ui.label("New Project Wizard").classes("text-base font-semibold ll-text")
            ui.button(
                icon="close",
                on_click=lambda: (
                    dlg.close(),
                    on_created(int(wiz["created_project_id"])) if wiz["created_project_id"] is not None else None,
                ),
            ).props("flat round dense size=sm").classes("ll-btn-ghost")

        with ui.stepper().props("flat keep-alive header-nav=false").classes(
            "ll-wizard-stepper flex-1 min-h-0"
        ) as stepper:
            # =================================================================
            # STEP 1: Project Details & Targets
            # =================================================================
            with ui.step("Project Details & Targets", icon="tune"):
                with ui.column().classes("w-full py-2 gap-3"):
                    wiz_shots_holder: dict[str, Any] = {"ctrl": None, "user_edited": False}

                    def _on_wiz_dom_change(new_dom: str) -> None:
                        ctrl = wiz_shots_holder.get("ctrl")
                        dmeta = project_domain_meta(new_dom)
                        if ctrl is not None:
                            ctrl.props(f'label="{dmeta["sample_target_label"]}"')
                            if not wiz_shots_holder["user_edited"]:
                                ctrl.value = int(dmeta["default_sample_target"])
                            ctrl.update()

                    read_wiz_domain = _render_primary_domain_selector(
                        init_domain="framerate",
                        on_change=_on_wiz_dom_change,
                    )

                    name_in = ui.input(
                        "Name *", placeholder="e.g. Cyberpunk 2077 DLSS-SR Scaling"
                    ).props("dense outlined").classes("w-full")
                    desc_in = ui.textarea(
                        "Description",
                        placeholder="Hardware rig, test notes, or experiment hypothesis (optional)",
                    ).props("dense outlined rows=2").classes("w-full")
                    with ui.row().classes("w-full gap-3 flex-nowrap"):
                        runs_in = ui.number(
                            "Target Runs / Case", value=3, min=1
                        ).props("dense outlined").classes("flex-1 ll-num")
                        init_wmeta = project_domain_meta("framerate")
                        shots_in = ui.number(
                            str(init_wmeta["sample_target_label"]),
                            value=int(init_wmeta["default_sample_target"]),
                            min=1,
                            on_change=lambda _e: wiz_shots_holder.__setitem__("user_edited", True),
                        ).props("dense outlined").classes("flex-1 ll-num")
                        wiz_shots_holder["ctrl"] = shots_in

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
                            "primary_domain": read_wiz_domain(),
                            "target_runs_per_case": max(1, int(runs_in.value or 3)),
                            "min_valid_shots_per_run": max(1, int(shots_in.value or 30)),
                            "target_ci_moe_ms": ci_abs,
                            "ci_target_mode": ci_mode,
                            "ci_target_pct": ci_pct,
                        }

                    def _persist_project_if_needed(
                        planned_rows: list[dict[str, Any]] | None = None,
                    ) -> tuple[int, int, int] | None:
                        """Create the project once (or append cases to an already-created project in this wizard)."""
                        meta = _read_step1()
                        if not meta:
                            return None
                        rows_list = list(planned_rows or [])
                        if wiz["created_project_id"] is None:
                            if rows_list:
                                res = services.create_project_with_matrix(**meta, planned_rows=rows_list)
                                pid = int(res["project_id"])
                                wiz["created_project_id"] = pid
                                return pid, int(res["created_count"]), int(res["skipped_existing"])
                            pid = int(services.create_project(**meta))
                            wiz["created_project_id"] = pid
                            return pid, 0, 0

                        pid = int(wiz["created_project_id"])
                        services.update_project(pid, **meta)
                        if rows_list:
                            res = services.create_planned_cases_batch(pid, rows_list)
                            return pid, int(res["created_count"]), int(res["skipped_existing"])
                        return pid, 0, 0

                    def _create_empty_or_finish() -> None:
                        try:
                            out = _persist_project_if_needed([])
                            if out is None:
                                return
                            pid, _, _ = out
                            dlg.close()
                            if wiz["total_saved_cases"] > 0:
                                ui.notify(
                                    f'Project saved with {wiz["total_saved_cases"]} planned case(s)',
                                    type="positive",
                                )
                            else:
                                ui.notify(f'Created project "{(name_in.value or "").strip()}"', type="positive")
                            on_created(pid)
                        except Exception as exc:
                            ui.notify(f"Failed creating project: {exc}", type="negative")

                    def _go_step2() -> None:
                        if not _read_step1():
                            return
                        wiz["ref_data"] = services.get_reference_data()
                        step2_body.refresh()
                        dlg_card.style(replace=_step2_style)
                        stepper.next()

                    def _go_step1() -> None:
                        stepper.previous()
                        dlg_card.style(replace=_step1_style)

                    with ui.row().classes("w-full justify-between items-center gap-2 pt-3 mt-1 ll-divider-t"):
                        ui.button(
                            "Cancel",
                            on_click=lambda: (
                                dlg.close(),
                                on_created(int(wiz["created_project_id"]))
                                if wiz["created_project_id"] is not None
                                else None,
                            ),
                        ).props("flat dense no-caps").classes(
                            "ll-btn-ghost px-3"
                        )
                        with ui.row().classes("items-center gap-2"):
                            ui.button(
                                "+ Create Empty Project",
                                color=None,
                                on_click=_create_empty_or_finish,
                            ).props("dense no-caps").classes("ll-btn-secondary px-3")
                            ui.button(
                                "Next: Select Application",
                                icon="arrow_forward",
                                on_click=_go_step2,
                            ).props("dense no-caps").classes("ll-btn-primary px-3.5")

            # =================================================================
            # STEP 2: Application & Compatibility
            # =================================================================
            with ui.step("Application & Compatibility", icon="apps"):
                @ui.refreshable
                def step2_body() -> None:
                    rd = wiz["ref_data"]
                    apps = rd.get("applications") or []
                    app_by_id = {int(a["id"]): a for a in apps}
                    cur_aid = wiz.get("selected_app_id")
                    if cur_aid is not None and int(cur_aid) not in app_by_id:
                        cur_aid = int(apps[0]["id"]) if apps else None
                        wiz["selected_app_id"] = cur_aid
                    elif cur_aid is None and apps and not wiz.get("show_new_app_form"):
                        cur_aid = int(apps[0]["id"])
                        wiz["selected_app_id"] = cur_aid

                    has_displays = bool(rd.get("displays"))

                    with ui.column().classes("w-full flex-1 min-h-0 overflow-y-auto pr-1 py-1 gap-3"):
                        # Running multi-game confirmation strip
                        if wiz["saved_games"]:
                            summary_bits = ", ".join(f"{g} ({cnt})" for g, cnt in wiz["saved_games"])
                            with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-ok text-xs"):
                                ui.icon("check_circle", size="15px").classes("ll-text-positive shrink-0")
                                ui.label(
                                    f"Project saved · {wiz['total_saved_cases']} planned case(s) committed: {summary_bits}"
                                ).classes("ll-text font-medium")

                        # Application Selector + Inline "+ Register New Application"
                        with ui.column().classes("w-full ll-panel p-3 gap-2.5"):
                            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                                ui.label("Target Application").classes("ll-section-label")
                                ui.button(
                                    "Cancel New App" if wiz["show_new_app_form"] else "+ Register New Application",
                                    icon="close" if wiz["show_new_app_form"] else "add",
                                    color=None,
                                    on_click=lambda: (
                                        wiz.__setitem__("show_new_app_form", not wiz["show_new_app_form"]),
                                        step2_body.refresh(),
                                    ),
                                ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")

                            if wiz["show_new_app_form"]:
                                with ui.column().classes("w-full ll-surface-inset ll-border p-2.5 gap-2").style(
                                    "border-radius: 2px;"
                                ):
                                    ui.label("Register New Application").classes("text-xs font-semibold ll-text")
                                    with ui.grid(columns=3).classes("w-full gap-2"):
                                        na_title = ui.input(
                                            "Title *", placeholder="e.g. Cyberpunk 2077"
                                        ).props("dense outlined").classes("col-span-3")
                                        na_exe = ui.input(
                                            "Executable", placeholder="e.g. Cyberpunk2077.exe"
                                        ).props("dense outlined").classes("col-span-2 ll-num")
                                        na_ver = ui.input(
                                            "Initial Version (optional)", placeholder="e.g. 2.5.1"
                                        ).props("dense outlined").classes("ll-num")

                                    def _register_app() -> None:
                                        t_val = (na_title.value or "").strip()
                                        if not t_val:
                                            ui.notify("Application Title is required.", type="warning")
                                            return
                                        v_init = (na_ver.value or "").strip() or None
                                        try:
                                            new_aid = services.save_application(
                                                {
                                                    "title": t_val,
                                                    "executable_name": (na_exe.value or "").strip() or None,
                                                    "version": v_init,
                                                }
                                            )
                                            fresh_rd = services.get_reference_data()
                                            wiz["ref_data"] = fresh_rd
                                            wiz["selected_app_id"] = int(new_aid)
                                            wiz["selected_preset_id"] = None
                                            wiz["selected_scene_ids"] = []
                                            init_v_row = next(
                                                (
                                                    av
                                                    for av in (fresh_rd.get("application_versions") or [])
                                                    if int(av["application_id"]) == int(new_aid)
                                                    and v_init
                                                    and str(av["version_label"]).strip() == v_init
                                                ),
                                                None,
                                            )
                                            wiz["selected_version_id"] = int(init_v_row["id"]) if init_v_row else None
                                            wiz["show_new_app_form"] = False
                                            ui.notify(f"Registered '{t_val}'", type="positive")
                                            step2_body.refresh()
                                        except Exception as exc:
                                            ui.notify(f"Failed registering application: {exc}", type="negative")

                                    with ui.row().classes("w-full justify-end gap-1.5"):
                                        ui.button("Register & Select", color=None, on_click=_register_app).props(
                                            "dense no-caps"
                                        ).classes("ll-btn-primary text-xs px-3")
                            elif apps:
                                app_opts = {
                                    int(a["id"]): (
                                        f"{a['title']} ({a['executable_name']})"
                                        if a.get("executable_name")
                                        else str(a["title"])
                                    )
                                    for a in apps
                                }

                                def _on_app_pick(e: Any) -> None:
                                    new_aid = int(e.value) if e.value is not None else None
                                    if new_aid != wiz["selected_app_id"]:
                                        wiz["selected_app_id"] = new_aid
                                        wiz["selected_version_id"] = None
                                        wiz["selected_preset_id"] = None
                                        wiz["selected_scene_ids"] = []
                                        step2_body.refresh()

                                ui.select(
                                    app_opts,
                                    value=cur_aid,
                                    label="Select Existing Application",
                                    with_input=True,
                                    on_change=_on_app_pick,
                                ).props("dense outlined").classes("w-full")
                            else:
                                ui.label("Register your first application above to configure compatibility and conditions.").classes(
                                    "text-xs ll-text-subtle"
                                )

                        if cur_aid is not None and cur_aid in app_by_id:
                            # Supported In-Game Technologies (Shared Compatibility Chip Picker)
                            compat_map = services.build_app_compat_map(rd)
                            render_app_tech_compat_picker(
                                int(cur_aid),
                                rd.get("pipeline_technologies") or [],
                                initial_compat=compat_map.get(int(cur_aid)),
                                title="Supported In-Game Technologies",
                                on_changed=lambda _c: wiz.__setitem__("ref_data", services.get_reference_data()),
                            )

                            # Baseline Context: App Version + Settings Preset
                            app_vers = [
                                av
                                for av in (rd.get("application_versions") or [])
                                if int(av["application_id"]) == int(cur_aid)
                            ]
                            ver_opts: dict[Any, str] = {None: "None (Unspecified)"}
                            for av in app_vers:
                                ver_opts[int(av["id"])] = f"v{av['version_label']}"
                            if wiz["selected_version_id"] not in ver_opts:
                                wiz["selected_version_id"] = None

                            app_presets = [
                                pr
                                for pr in (rd.get("application_presets") or [])
                                if int(pr["application_id"]) == int(cur_aid)
                            ]
                            preset_opts: dict[Any, str] = {None: "None (No Preset)"}
                            for pr in app_presets:
                                preset_opts[int(pr["id"])] = str(pr["name"])
                            if wiz["selected_preset_id"] not in preset_opts:
                                wiz["selected_preset_id"] = None

                            app_scenes = [
                                sc
                                for sc in (rd.get("application_scenes") or [])
                                if int(sc["application_id"]) == int(cur_aid)
                            ]
                            valid_scene_ids = {int(sc["id"]) for sc in app_scenes}
                            wiz["selected_scene_ids"] = [
                                int(sid) for sid in (wiz.get("selected_scene_ids") or []) if int(sid) in valid_scene_ids
                            ]
                            sel_scene_set = set(wiz["selected_scene_ids"])

                            with ui.grid(columns=3).classes("w-full gap-3"):
                                with ui.column().classes("w-full ll-panel p-2.5 gap-1.5"):
                                    with ui.row().classes("w-full items-center justify-between"):
                                        ui.label("App Version").classes("text-xs font-semibold ll-text")

                                        def _on_new_ver(new_vid: int, _aid: int) -> None:
                                            wiz["ref_data"] = services.get_reference_data()
                                            wiz["selected_version_id"] = int(new_vid)
                                            step2_body.refresh()

                                        ui.button(
                                            "+ New",
                                            color=None,
                                            on_click=lambda: open_inline_new_version_dialog(
                                                wiz["ref_data"],
                                                default_app_id=int(cur_aid),
                                                on_created=_on_new_ver,
                                            ),
                                        ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-1.5")

                                    ui.select(
                                        ver_opts,
                                        value=wiz["selected_version_id"],
                                        on_change=lambda e: wiz.__setitem__("selected_version_id", e.value),
                                    ).props("dense outlined").classes("w-full")

                                with ui.column().classes("w-full ll-panel p-2.5 gap-1.5"):
                                    with ui.row().classes("w-full items-center justify-between"):
                                        ui.label("Settings Preset").classes("text-xs font-semibold ll-text")

                                        def _on_new_preset(new_pid: int, _aid: int) -> None:
                                            wiz["ref_data"] = services.get_reference_data()
                                            wiz["selected_preset_id"] = int(new_pid)
                                            step2_body.refresh()

                                        ui.button(
                                            "+ New",
                                            color=None,
                                            on_click=lambda: open_inline_new_preset_dialog(
                                                wiz["ref_data"],
                                                default_app_id=int(cur_aid),
                                                on_created=_on_new_preset,
                                            ),
                                        ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-1.5")

                                    ui.select(
                                        preset_opts,
                                        value=wiz["selected_preset_id"],
                                        on_change=lambda e: wiz.__setitem__("selected_preset_id", e.value),
                                    ).props("dense outlined").classes("w-full")

                                with ui.column().classes("w-full ll-panel p-2.5 gap-1.5"):
                                    with ui.row().classes("w-full items-center justify-between gap-1 flex-nowrap"):
                                        with ui.row().classes("items-center gap-1 min-w-0 flex-nowrap"):
                                            ui.label("Benchmark Scene(s)").classes("text-xs font-semibold ll-text truncate")
                                            if len(sel_scene_set) >= 2:
                                                ui.label(f"{len(sel_scene_set)} · Sweep").classes(
                                                    "ll-badge ll-badge-info ll-num shrink-0"
                                                )
                                            elif len(sel_scene_set) == 1:
                                                ui.label("1 · Const").classes(
                                                    "ll-badge ll-badge-neutral ll-num shrink-0"
                                                )

                                        def _on_new_scene(new_sid: int, _aid: int) -> None:
                                            wiz["ref_data"] = services.get_reference_data()
                                            if int(new_sid) not in wiz["selected_scene_ids"]:
                                                wiz["selected_scene_ids"].append(int(new_sid))
                                            step2_body.refresh()

                                        ui.button(
                                            "+ New Scene",
                                            color=None,
                                            on_click=lambda: open_inline_new_scene_dialog(
                                                wiz["ref_data"],
                                                default_app_id=int(cur_aid),
                                                on_created=_on_new_scene,
                                            ),
                                        ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-1.5 shrink-0")

                                    if app_scenes:
                                        with ui.row().classes("w-full items-center gap-1 flex-wrap"):
                                            for sc in app_scenes:
                                                sid_i = int(sc["id"])
                                                is_sc_on = sid_i in sel_scene_set
                                                lp = str(sc.get("load_profile") or "").strip()
                                                sc_lbl = f"{sc['name']} ({lp})" if lp else str(sc["name"])

                                                def _toggle_wiz_scene(xid: int = sid_i) -> None:
                                                    cur_l: list[int] = wiz["selected_scene_ids"]
                                                    if xid in cur_l:
                                                        cur_l.remove(xid)
                                                    else:
                                                        cur_l.append(xid)
                                                    step2_body.refresh()

                                                btn_sc = ui.button(
                                                    sc_lbl,
                                                    color=None,
                                                    on_click=_toggle_wiz_scene,
                                                ).props("flat dense no-caps").classes(
                                                    "ll-chip-on" if is_sc_on else "ll-chip-off"
                                                )
                                                if sc.get("route_notes"):
                                                    btn_sc.tooltip(str(sc["route_notes"]))
                                    else:
                                        ui.label(
                                            "Optional — leave empty or add locations (e.g. Lorville, Deep Space)."
                                        ).classes("text-[0.6875rem] ll-text-subtle leading-snug")

                            # Tracked Settings Snapshot + "+ Add Common Knobs"
                            _RECON_SKIP = {"upscaling", "upscaler", "ray_reconstruction"}
                            app_defs = [
                                sd
                                for sd in (rd.get("application_setting_defs") or [])
                                if int(sd["application_id"]) == int(cur_aid)
                                and str(sd.get("setting_key") or "").strip().lower() not in _RECON_SKIP
                            ]
                            with ui.column().classes("w-full ll-panel p-2.5 gap-1.5"):
                                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                                    ui.label(f"Tracked Settings ({len(app_defs)})").classes("ll-section-label")
                                    with ui.button("+ Add Common Knobs", icon="auto_fix_high", color=None).props(
                                        "dense no-caps"
                                    ).classes("ll-btn-secondary text-xs px-2"):
                                        with ui.menu().classes("p-3 gap-2").style("width: 22rem; max-width: 90vw;"):
                                            ui.label("Add Common Graphics Knobs").classes("ll-section-label")
                                            ex_low = {str(d["setting_key"]).lower() for d in app_defs}
                                            sel_common: set[str] = set()
                                            with ui.column().classes("w-full max-h-56 overflow-y-auto gap-1 pr-1"):
                                                for tmpl in COMMON_SETTING_TEMPLATES:
                                                    tk = str(tmpl["setting_key"])
                                                    already = tk.lower() in ex_low
                                                    chk = ui.checkbox(
                                                        tmpl["display_label"],
                                                        value=already,
                                                        on_change=lambda e, k=tk: (
                                                            sel_common.add(k) if e.value else sel_common.discard(k)
                                                        ),
                                                    ).props("dense").classes("text-xs")
                                                    if already:
                                                        chk.disable()

                                            def _apply_wiz_knobs() -> None:
                                                if not sel_common:
                                                    ui.notify("Select at least one knob to add.", type="info")
                                                    return
                                                n_add = services.bulk_add_common_setting_defs(int(cur_aid), sorted(sel_common))
                                                wiz["ref_data"] = services.get_reference_data()
                                                ui.notify(f"Added {n_add} tracked setting(s)", type="positive")
                                                step2_body.refresh()

                                            ui.button("Add Selected Knobs", color=None, on_click=_apply_wiz_knobs).props(
                                                "dense no-caps"
                                            ).classes("ll-btn-primary text-xs px-3 w-full")

                                if app_defs:
                                    with ui.row().classes("w-full items-center gap-1.5 flex-wrap"):
                                        for sd in app_defs:
                                            ui.label(str(sd["display_label"])).classes("ll-tag ll-tag-neutral text-[0.6875rem]")
                                else:
                                    ui.label(
                                        "No tracked settings yet. Click '+ Add Common Knobs' to add sweepable settings (Textures, Shadows, etc.)."
                                    ).classes("text-[0.6875rem] ll-text-subtle")

                        if not has_displays:
                            with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-warn text-xs"):
                                ui.icon("warning_amber", size="16px").classes("ll-text-warning shrink-0")
                                ui.label(
                                    "Add at least one Display in '5. Library & DB' before planning test conditions."
                                ).classes("ll-text")

                        # Step 2 Footer
                        def _go_step3() -> None:
                            if wiz.get("selected_app_id") is None:
                                ui.notify("Select or register an Application first.", type="warning")
                                return
                            fresh_rd = services.get_reference_data()
                            if not fresh_rd.get("displays"):
                                ui.notify("Add at least one Display in Library & DB first.", type="warning")
                                return
                            wiz["ref_data"] = fresh_rd
                            ms = build_matrix_planner_state(
                                fresh_rd,
                                project_id=wiz["created_project_id"],
                                primary_domain=read_wiz_domain(),
                            )
                            ms["modes"]["application_id"] = "const"
                            ms["const_vals"]["application_id"] = int(wiz["selected_app_id"])
                            ms["var_vals"]["application_id"] = [int(wiz["selected_app_id"])]
                            ms["modes"]["application_version_id"] = "const"
                            ms["const_vals"]["application_version_id"] = wiz.get("selected_version_id")
                            ms["var_vals"]["application_version_id"] = [wiz.get("selected_version_id")]
                            ms["modes"]["application_preset_id"] = "const"
                            ms["const_vals"]["application_preset_id"] = wiz.get("selected_preset_id")
                            ms["var_vals"]["application_preset_id"] = [wiz.get("selected_preset_id")]
                            valid_sids = {
                                int(sc["id"])
                                for sc in (fresh_rd.get("application_scenes") or [])
                                if int(sc["application_id"]) == int(wiz["selected_app_id"])
                            }
                            chosen_scenes = [
                                int(sid) for sid in (wiz.get("selected_scene_ids") or []) if int(sid) in valid_sids
                            ]
                            if len(chosen_scenes) >= 2:
                                ms["modes"]["scene_id"] = "var"
                                ms["const_vals"]["scene_id"] = chosen_scenes[0]
                                ms["var_vals"]["scene_id"] = list(chosen_scenes)
                            elif len(chosen_scenes) == 1:
                                ms["modes"]["scene_id"] = "const"
                                ms["const_vals"]["scene_id"] = chosen_scenes[0]
                                ms["var_vals"]["scene_id"] = [chosen_scenes[0]]
                            else:
                                ms["modes"]["scene_id"] = "const"
                                ms["const_vals"]["scene_id"] = None
                                ms["var_vals"]["scene_id"] = [None]
                            ms["show_unsupported_techs"] = False
                            wiz["m_state"] = ms
                            step3_body.refresh()
                            dlg_card.style(replace=_step3_style)
                            stepper.next()

                        with ui.row().classes("w-full justify-between items-center gap-2 pt-2 ll-divider-t shrink-0"):
                            ui.button("Back", icon="arrow_back", color=None, on_click=_go_step1).props(
                                "flat dense no-caps"
                            ).classes("ll-btn-ghost px-3")
                            with ui.row().classes("items-center gap-2"):
                                empty_lbl = (
                                    f"Finish ({wiz['total_saved_cases']} Cases Saved)"
                                    if wiz["total_saved_cases"] > 0
                                    else "+ Create Empty Project"
                                )
                                ui.button(
                                    empty_lbl,
                                    color=None,
                                    on_click=_create_empty_or_finish,
                                ).props("dense no-caps").classes("ll-btn-secondary px-3")
                                next_btn = ui.button(
                                    "Next: Plan Conditions",
                                    icon="arrow_forward",
                                    on_click=_go_step3,
                                ).props("dense no-caps").classes("ll-btn-primary px-3.5")
                                if cur_aid is None or not has_displays:
                                    next_btn.disable()

                step2_body()

            # =================================================================
            # STEP 3: Plan Conditions (Scoped to Step 2 Application + Multi-Game Loop)
            # =================================================================
            with ui.step("Plan Conditions", icon="grid_on"):
                @ui.refreshable
                def step3_body() -> None:
                    ms = wiz.get("m_state")
                    if ms is None:
                        return
                    rd = ms["ref_data"]
                    aid = int(ms["const_vals"]["application_id"])
                    vid = ms["const_vals"].get("application_version_id")
                    pid_pr = ms["const_vals"].get("application_preset_id")
                    app_row = next((a for a in (rd.get("applications") or []) if int(a["id"]) == aid), None)
                    ver_row = (
                        next((v for v in (rd.get("application_versions") or []) if int(v["id"]) == int(vid)), None)
                        if vid is not None
                        else None
                    )
                    pr_row = (
                        next((p for p in (rd.get("application_presets") or []) if int(p["id"]) == int(pid_pr)), None)
                        if pid_pr is not None
                        else None
                    )
                    scene_by_id = {int(sc["id"]): sc for sc in (rd.get("application_scenes") or [])}
                    app_title = str((app_row or {}).get("title") or f"App #{aid}")
                    ctx_bits = [app_title]
                    if ver_row:
                        ctx_bits.append(f"v{ver_row['version_label']}")
                    if pr_row:
                        ctx_bits.append(f"Preset: {pr_row['name']}")
                    if ms["modes"].get("scene_id") == "var":
                        var_sc_names = [
                            str(scene_by_id[int(sid)]["name"])
                            for sid in (ms["var_vals"].get("scene_id") or [])
                            if sid is not None and int(sid) in scene_by_id
                        ]
                        if var_sc_names:
                            sc_sum = ", ".join(var_sc_names) if len(var_sc_names) <= 3 else f"{len(var_sc_names)} scenes"
                            ctx_bits.append(f"Scenes: {sc_sum}")
                    else:
                        const_sid = ms["const_vals"].get("scene_id")
                        if const_sid is not None and int(const_sid) in scene_by_id:
                            ctx_bits.append(f"Scene: {scene_by_id[int(const_sid)]['name']}")

                    def _back_to_step2() -> None:
                        wiz["ref_data"] = services.get_reference_data()
                        step2_body.refresh()
                        stepper.previous()
                        dlg_card.style(replace=_step2_style)

                    with ui.column().classes("w-full flex-1 min-h-0 gap-2 column no-wrap overflow-hidden"):
                        # Compact Scoped Workload Context Strip
                        with ui.row().classes(
                            "w-full items-center justify-between gap-2 px-3 py-1.5 ll-surface-inset ll-border shrink-0"
                        ).style("border-radius: 2px;"):
                            with ui.row().classes("items-center gap-2 min-w-0 flex-wrap"):
                                ui.icon("sports_esports", size="15px").classes("ll-text-accent shrink-0")
                                ui.label(" · ".join(ctx_bits)).classes("text-xs font-semibold ll-text")
                            if wiz["total_saved_cases"] > 0:
                                ui.label(f"{wiz['total_saved_cases']} case(s) already saved in project").classes(
                                    "ll-badge ll-badge-ok ll-num shrink-0"
                                )

                        def _render_step3_footer(selected_rows: list[dict[str, Any]]) -> None:
                            n_sel = len(selected_rows)
                            already_created = wiz["created_project_id"] is not None

                            def _save_and_add_another() -> None:
                                try:
                                    out = _persist_project_if_needed(list(selected_rows))
                                    if out is None:
                                        return
                                    _pid, n_added, n_skip = out
                                    wiz["total_saved_cases"] += n_added
                                    wiz["saved_games"].append((app_title, n_added))
                                    skip_txt = f" ({n_skip} duplicate skipped)" if n_skip else ""
                                    ui.notify(
                                        f"Saved {n_added} case(s) for {app_title}{skip_txt} · Running total: {wiz['total_saved_cases']}",
                                        type="positive",
                                    )
                                    wiz["ref_data"] = services.get_reference_data()
                                    wiz["selected_version_id"] = None
                                    wiz["selected_preset_id"] = None
                                    wiz["selected_scene_ids"] = []
                                    step2_body.refresh()
                                    stepper.previous()
                                    dlg_card.style(replace=_step2_style)
                                except Exception as exc:
                                    ui.notify(f"Failed saving cases: {exc}", type="negative")

                            def _finish_wizard() -> None:
                                try:
                                    out = _persist_project_if_needed(list(selected_rows))
                                    if out is None:
                                        return
                                    pid, n_added, _ = out
                                    total_n = wiz["total_saved_cases"] + n_added
                                    dlg.close()
                                    p_name = (name_in.value or "").strip()
                                    if total_n > 0:
                                        msg = f'Project "{p_name}" ready with {total_n} planned case{"s" if total_n != 1 else ""}'
                                    else:
                                        msg = f'Created empty project "{p_name}"'
                                    ui.notify(msg, type="positive")
                                    on_created(pid)
                                except Exception as exc:
                                    ui.notify(f"Failed saving project & cases: {exc}", type="negative")

                            with ui.row().classes(
                                "w-full justify-between items-center gap-2 pt-2 ll-divider-t shrink-0"
                            ):
                                ui.button("Back", icon="arrow_back", color=None, on_click=_back_to_step2).props(
                                    "flat dense no-caps"
                                ).classes("ll-btn-ghost px-3")

                                with ui.row().classes("items-center gap-2 flex-wrap"):
                                    add_more_btn = ui.button(
                                        "Save & Add Another Game",
                                        icon="library_add",
                                        color=None,
                                        on_click=_save_and_add_another,
                                    ).props("dense no-caps").classes("ll-btn-secondary px-3")
                                    if n_sel == 0:
                                        add_more_btn.disable()

                                    if already_created:
                                        finish_lbl = (
                                            f"Finish & Add {n_sel} Case{'s' if n_sel != 1 else ''}"
                                            if n_sel > 0
                                            else f"Finish ({wiz['total_saved_cases']} Cases Saved)"
                                        )
                                    else:
                                        finish_lbl = (
                                            f"Create Project & {n_sel} Case{'s' if n_sel != 1 else ''}"
                                            if n_sel > 0
                                            else "Create Empty Project"
                                        )
                                    ui.button(
                                        finish_lbl,
                                        icon="add_task" if n_sel > 0 else "check",
                                        on_click=_finish_wizard,
                                    ).props("dense no-caps").classes("ll-btn-primary px-3.5")

                        render_matrix_planner_workspace(
                            ms,
                            render_footer=_render_step3_footer,
                            scoped_workload=True,
                        )

                step3_body()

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
            client = current_client()
            tag_val = (tag_in.value or "").strip()
            if not tag_val:
                safe_notify("Release tag is required", client=client, type="warning")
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
                safe_notify(
                    f"Exported {out_path.name} ({format_bytes(out_path.stat().st_size)})",
                    client=client,
                    type="positive",
                )
                if not dlg.is_deleted:
                    dlg.close()
            except Exception as exc:
                safe_notify(f"Release export failed: {exc}", client=client, type="negative")
                if not status_lbl.is_deleted:
                    status_lbl.text = f"Error: {exc}"
                if not gen_btn.is_deleted:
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
    all_projects = state["projects"]
    ref_meta = services.get_reference_data()
    local_author_id = str(ref_meta.get("local_author_id") or "")
    authors_list: list[dict[str, Any]] = list(ref_meta.get("authors") or [])
    is_multi_author = bool(ref_meta.get("is_multi_author")) or any(
        bool(p.get("mixed_authors")) for p in all_projects
    )

    state.setdefault("projects_author_filter", "all")

    def _on_created_project(pid: int) -> None:
        state["projects"] = services.list_projects()
        on_select_project(pid, True)

    portfolio_ref: dict[str, Callable[[], None]] = {}

    def _safe_portfolio_refresh() -> None:
        fn = portfolio_ref.get("fn")
        if fn is not None:
            fn()

    @ui.refreshable
    def portfolio_view() -> None:
        all_projs = state["projects"]
        author_filter = str(state.get("projects_author_filter") or "all")
        if is_multi_author and author_filter != "all":
            projects = [
                p
                for p in all_projs
                if matches_author_filter(
                    p.get("author_id"),
                    author_filter,
                    local_author_id,
                    child_author_ids=p.get("contributor_ids") or (),
                )
            ]
        else:
            projects = all_projs

        with ui.column().classes("w-full gap-0"):
            # Flat CapFrameX Toolbar
            with ui.row().classes(
                "w-full items-center justify-between px-3 py-2 ll-surface-alt ll-border-b flex-wrap gap-2"
            ):
                with ui.row().classes("items-center gap-2.5 flex-wrap"):
                    with ui.row().classes("items-baseline gap-2"):
                        ui.label("Projects Portfolio").classes("ll-section-label")
                        cnt_txt = (
                            f"({len(projects)}/{len(all_projs)} projects)"
                            if len(projects) != len(all_projs)
                            else f"({len(projects)} projects)"
                        )
                        ui.label(cnt_txt).classes("text-xs ll-text-subtle ll-num")
                    if is_multi_author:
                        auth_opts = build_author_filter_options(authors_list)
                        if author_filter not in auth_opts:
                            author_filter = "all"
                            state["projects_author_filter"] = "all"
                        ui.select(
                            auth_opts,
                            value=author_filter,
                            label="Author",
                            on_change=lambda e: (
                                state.__setitem__("projects_author_filter", str(e.value or "all")),
                                _safe_portfolio_refresh(),
                            ),
                        ).props("dense outlined options-dense").classes("w-44 text-xs")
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

            if not all_projs:
                with ui.column().classes("w-full py-16 items-center gap-3"):
                    ui.icon("folder_open", size="36px").classes("ll-text-subtle")
                    ui.label("No projects yet. Create one to start benchmarking.").classes("text-sm ll-text-muted")
                    ui.button(
                        "Create Project",
                        icon="add",
                        on_click=lambda: open_new_project_wizard(on_created=_on_created_project),
                    ).props("dense no-caps").classes("ll-btn-primary text-xs px-3.5")
                return

            if not projects:
                with ui.column().classes("w-full py-12 items-center gap-2"):
                    ui.label("No projects match the selected author filter.").classes("text-sm ll-text-muted")
                    ui.button(
                        "Show All Authors",
                        color=None,
                        on_click=lambda: (
                            state.__setitem__("projects_author_filter", "all"),
                            _safe_portfolio_refresh(),
                        ),
                    ).props("dense no-caps").classes("ll-btn-secondary text-xs px-3")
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
                    ui.label("Action").classes("w-68 text-right shrink-0")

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
                        p_dom_meta = project_domain_meta(p.get("primary_domain"))
                        p_auth_id = str(p.get("author_id") or "")
                        p_auth_name = str(p.get("author_name") or "").strip()
                        p_mixed = bool(p.get("mixed_authors"))
                        p_is_remote = bool(local_author_id and p_auth_id and p_auth_id != local_author_id)
                        with ui.column().classes("flex-1 min-w-[14rem] gap-0.5"):
                            with ui.row().classes("items-center gap-1.5 flex-nowrap min-w-0"):
                                ui.label(p["name"]).classes("text-[0.845rem] font-semibold ll-text truncate")
                                ui.label(str(p_dom_meta["short_label"])).classes(
                                    "ll-badge ll-badge-info text-[0.625rem] shrink-0"
                                ).tooltip(f"Primary Domain: {p_dom_meta['label']}")
                                if is_multi_author:
                                    if p_mixed:
                                        contrib_names = ", ".join(p.get("contributor_names") or [])
                                        with ui.row().classes(
                                            "ll-tag ll-tag-neutral items-center gap-0.5 text-[0.625rem] shrink-0"
                                        ).tooltip(f"Contributors: {contrib_names or 'Multiple authors'}"):
                                            ui.icon("group", size="11px")
                                            ui.label(f"{len(p.get('contributor_ids') or [])} authors")
                                    elif p_is_remote and p_auth_name:
                                        with ui.row().classes(
                                            "ll-tag ll-tag-neutral items-center gap-0.5 text-[0.625rem] shrink-0"
                                        ).tooltip(f"Imported from {p_auth_name}"):
                                            ui.icon("person", size="11px")
                                            ui.label(p_auth_name)
                            desc_bits: list[str] = []
                            if p.get("description"):
                                desc_bits.append(str(p["description"]))
                            unit_word = "shots" if p_dom_meta["requires_latency_inputs"] else "frames"
                            desc_bits.append(
                                f"Target: {p['target_runs_per_case']} runs/case · Min {p['min_valid_shots_per_run']} {unit_word}/run · CI {ci_summary_lbl}"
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
                                    fill_color = "var(--ll-border)"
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

                        # Actions: Open Workbench + Export Bundle + Plan Matrix + Edit + Delete
                        with ui.row().classes("w-68 justify-end items-center gap-1 shrink-0 flex-nowrap"):
                            ui.button(
                                "Open Workbench",
                                on_click=lambda xid=pid: on_select_project(xid, True),
                            ).props("dense no-caps icon-right=arrow_forward").classes(
                                "ll-btn-primary text-xs px-2.5 whitespace-nowrap"
                            )
                            ui.button(
                                icon="file_download",
                                on_click=lambda proj=p: trigger_single_project_bundle_export(proj),
                            ).props("flat round dense size=sm").classes("ll-btn-ghost").tooltip(
                                "Export Slim Project Bundle (.db)"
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

    portfolio_view()
    portfolio_ref["fn"] = guard_refreshable(portfolio_view)
