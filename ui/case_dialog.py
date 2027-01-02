from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

from analysis.case_matrix import (
    CAP_PROVIDER_OPTIONS,
    CASE_STATUS_LABELS,
    DEFAULT_ACTION_BY_STIMULUS,
    VSYNC_CONDITIONS,
    VSYNC_PROVIDERS,
)
from analysis.metrics import DEFAULT_PROJECT_DOMAIN, normalize_project_domain, project_domain_meta
from analysis.settings import (
    coerce_setting_value,
    compute_sparse_overrides,
    format_setting_label,
    format_setting_token,
    format_setting_value,
    is_reconstruction_tech,
    parse_allowed_values,
    parse_json_dict,
)
from capture.hw_snapshot import (
    COMPONENT_DOMAIN_LABELS,
    COMPONENT_DOMAIN_ORDER,
    format_component_profile_badge,
    resolve_effective_profiles,
)
import services
from ui.case_matrix_dialogs import open_inline_new_scene_dialog
from ui.helpers import app_option, build_hardware_option_maps, layer_rank, tech_config_option
from ui.refs_dialog import open_component_profile_dialog


_VSYNC_CONDITIONS: dict[str | None, str] = {
    None: "Unspecified",
    **{c: c for c in VSYNC_CONDITIONS},
}
_VSYNC_PROVIDERS = {p: (p if p is not None else "None") for p in VSYNC_PROVIDERS}
_VRR_OPTIONS: dict[bool | None, str] = {
    None: "Unspecified",
    True: "ON",
    False: "OFF",
}
_CAP_PROVIDERS = dict(CAP_PROVIDER_OPTIONS)
_STIMULUS_OPTIONS = {
    None: "None (Not Applicable)",
    "CLICK": "Click (Left Click / Fire)",
    "MOUSE_MOVE": "Mouse Move (Camera Pan / Frame Warp)",
    "HOLD_CLICK": "Hold Click",
    "KEY_PRESS": "Key Press",
    "GAMEPAD": "Gamepad",
    "AUDIO": "Audio",
}
_DEFAULT_ACTION_BY_STIMULUS = dict(DEFAULT_ACTION_BY_STIMULUS)


def _parse_num(val: Any) -> float | None:
    if val in (None, ""):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _opt_map(
    items: list[dict[str, Any]],
    formatter: Callable[[dict[str, Any]], str],
    none_label: str | None = "None",
) -> dict[Any, str]:
    opts: dict[Any, str] = {} if none_label is None else {None: none_label}
    for item in items:
        opts[item["id"]] = formatter(item)
    return opts


def open_case_dialog(
    project_id: int,
    ref_data: dict[str, list[dict[str, Any]]],
    on_saved: Callable[[dict[str, Any]], None],
    editing_case: dict[str, Any] | None = None,
    template_case: dict[str, Any] | None = None,
    primary_domain: str | None = None,
) -> None:
    """Open the v2 Add / Edit Test Case modal with Application picker, domain-gated inputs, and Composable Tech Stack."""
    if not ref_data["applications"]:
        ui.notify("Add at least one Application in '5. Library & DB' first.", type="warning")
        return
    if editing_case is None and not ref_data["displays"]:
        ui.notify("Add at least one Display in '5. Library & DB' first.", type="warning")
        return

    src = editing_case or template_case or {}
    is_edit = editing_case is not None
    eff_domain = normalize_project_domain(primary_domain or DEFAULT_PROJECT_DOMAIN)
    is_latency_domain = bool(project_domain_meta(eff_domain)["requires_latency_inputs"])

    app_opts = _opt_map(ref_data["applications"], app_option, none_label=None)
    all_versions = ref_data.get("application_versions") or []
    versions_by_app: dict[int, list[dict[str, Any]]] = {}
    for av in all_versions:
        versions_by_app.setdefault(int(av["application_id"]), []).append(av)

    def _version_opts_for(app_id: Any) -> dict[Any, str]:
        opts: dict[Any, str] = {None: "None (Unspecified)"}
        if app_id is not None:
            for av in versions_by_app.get(int(app_id), []):
                opts[int(av["id"])] = f"v{av['version_label']}"
        return opts

    all_defs = ref_data.get("application_setting_defs") or []
    defs_by_app: dict[int, list[dict[str, Any]]] = {}
    for sd in all_defs:
        defs_by_app.setdefault(int(sd["application_id"]), []).append(sd)

    all_presets = ref_data.get("application_presets") or []
    presets_by_app: dict[int, list[dict[str, Any]]] = {}
    preset_by_id: dict[int, dict[str, Any]] = {}
    for pr in all_presets:
        pid_int = int(pr["id"])
        aid_int = int(pr["application_id"])
        preset_by_id[pid_int] = pr
        presets_by_app.setdefault(aid_int, []).append(pr)

    def _preset_opts_for(app_id: Any) -> dict[Any, str]:
        opts: dict[Any, str] = {None: "None (No Preset)"}
        if app_id is not None:
            for pr in presets_by_app.get(int(app_id), []):
                opts[int(pr["id"])] = str(pr["name"])
        return opts

    scenes_by_app: dict[int, list[dict[str, Any]]] = {}

    def _rebuild_scenes_index(rd_src: dict[str, list[dict[str, Any]]]) -> None:
        scenes_by_app.clear()
        for sc in rd_src.get("application_scenes") or []:
            scenes_by_app.setdefault(int(sc["application_id"]), []).append(sc)

    _rebuild_scenes_index(ref_data)

    def _scene_opts_for(app_id: Any) -> dict[Any, str]:
        opts: dict[Any, str] = {None: "None (No Scene)"}
        if app_id is not None:
            for sc in scenes_by_app.get(int(app_id), []):
                lp = str(sc.get("load_profile") or "").strip()
                opts[int(sc["id"])] = f"{sc['name']} ({lp})" if lp else str(sc["name"])
        return opts
    hw_maps = build_hardware_option_maps(ref_data)
    disp_opts: dict[Any, str] = {None: "Unassigned / Unmatched", **dict(hw_maps["displays"])}
    sys_opts: dict[Any, str] = {None: "None", **dict(hw_maps["systems"])}
    os_opts: dict[Any, str] = {None: "None", **dict(hw_maps["os"])}
    periph_opts: dict[Any, str] = {None: "None", **dict(hw_maps["peripherals"])}

    def _domain_profile_opts(dom: str) -> dict[Any, str]:
        opts: dict[Any, str] = {None: "Untracked (None)"}
        for prof in ref_data.get("component_profiles") or []:
            if str(prof.get("domain") or "").lower() == dom:
                opts[int(prof["id"])] = format_component_profile_badge(prof, domain=dom) or f"Profile #{prof['id']}"
        return opts

    def _selected_domain_prof(dom: str, fkey: str, opts: dict[Any, str]) -> Any:
        val = src.get(fkey)
        if val is None:
            cp_ids = src.get("component_profile_ids")
            if isinstance(cp_ids, dict):
                val = cp_ids.get(dom)
            elif isinstance(src.get("component_profiles"), dict) and isinstance(src["component_profiles"].get(dom), dict):
                val = src["component_profiles"][dom].get("id")
        return int(val) if (val is not None and int(val) in opts) else None

    tech_cfgs = ref_data["pipeline_tech_configs"]
    tech_by_id = {c["id"]: c for c in tech_cfgs}
    tech_opts = _opt_map(tech_cfgs, tech_config_option, none_label=None)

    def _selected(key: str, opts: dict[Any, str], default: Any = None) -> Any:
        val = src.get(key)
        return val if val in opts else default

    if is_edit:
        raw_vsync = src.get("tested_v_sync_condition")
        init_vsync = str(raw_vsync).strip() if raw_vsync not in (None, "") else None
        init_vrr = None if src.get("tested_vrr_condition") is None else bool(src["tested_vrr_condition"])
    else:
        raw_vsync = src.get("tested_v_sync_condition")
        init_vsync = (str(raw_vsync).strip() if raw_vsync not in (None, "") else ("OFF" if not template_case else None))
        init_vrr = True if src.get("tested_vrr_condition") is None else bool(src["tested_vrr_condition"])
    init_vsync_prov = None if init_vsync in (None, "OFF") else src.get("tested_v_sync_provider")
    raw_cap = _parse_num(src.get("tested_framerate_cap"))
    if raw_cap is not None and raw_cap >= 0:
        init_cap: int | None = int(raw_cap)
    elif is_edit or template_case:
        init_cap = None
    else:
        init_cap = 0
    init_cap_prov = None if (init_cap is None or init_cap <= 0) else src.get("tested_framerate_cap_provider")
    if is_edit or template_case:
        raw_stim = src.get("input_stimulus")
        init_stimulus = str(raw_stim).strip().upper() if raw_stim not in (None, "") else None
        init_action = src.get("input_action") or (_DEFAULT_ACTION_BY_STIMULUS.get(init_stimulus, "") if init_stimulus else "")
    elif is_latency_domain:
        init_stimulus = "CLICK"
        init_action = _DEFAULT_ACTION_BY_STIMULUS["CLICK"]
    else:
        init_stimulus = None
        init_action = ""
    init_gpu_driver = str(src.get("gpu_driver_version") or "").strip()
    show_lat_state: dict[str, bool] = {
        "open": is_latency_domain or bool(init_stimulus) or bool(init_action) or (src.get("peripheral_id") is not None)
    }

    active_stack_ids: list[int] = [
        int(cid) for cid in (src.get("tech_config_ids") or []) if int(cid) in tech_by_id
    ]
    active_overrides: dict[str, Any] = parse_json_dict(src.get("setting_overrides_json"))
    override_ui_state: dict[str, Any] = {"adding": False, "picked_key": None}

    with ui.dialog() as dialog, ui.card().classes(
        "ll-dialog p-5 gap-4"
    ).style("width: 880px; max-width: 92vw;"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label(f"Edit Test Case #{editing_case['id']}" if is_edit else "Add Test Case").classes(
                "text-base font-semibold ll-text"
            )
            with ui.row().classes("items-center gap-2"):
                if not is_edit and template_case:
                    hint = (
                        f"Copied from #{template_case['id']} {template_case.get('tested_app', '')}"
                        if template_case.get("id")
                        else "Pre-filled from last case"
                    )
                    ui.label(hint).classes("text-xs ll-text-accent")
                ui.button(icon="close", on_click=dialog.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        init_app_id = _selected("application_id", app_opts, next(iter(app_opts)))
        init_ver_opts = _version_opts_for(init_app_id)
        init_ver_id = _selected("application_version_id", init_ver_opts, None)
        init_preset_opts = _preset_opts_for(init_app_id)
        init_preset_id = _selected("application_preset_id", init_preset_opts, None)
        init_scene_opts = _scene_opts_for(init_app_id)
        init_scene_id = _selected("scene_id", init_scene_opts, None)

        with ui.column().classes("w-full overflow-y-auto max-h-[74vh] pr-2 gap-3"):
            with ui.grid(columns=2).classes("w-full gap-3"):
                app_sel = ui.select(
                    app_opts,
                    value=init_app_id,
                    label="Application *",
                ).props("dense outlined")
                ver_sel = ui.select(
                    init_ver_opts,
                    value=init_ver_id,
                    label="Version (optional)",
                ).props("dense outlined")
                preset_sel = ui.select(
                    init_preset_opts,
                    value=init_preset_id,
                    label="Settings Preset (optional)",
                ).props("dense outlined")
                with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                    scene_sel = ui.select(
                        init_scene_opts,
                        value=init_scene_id,
                        label="Benchmark Scene (optional)",
                    ).props("dense outlined").classes("flex-1 min-w-0")

                    def _on_new_scene_in_case(new_sid: int, aid: int) -> None:
                        fresh_rd = services.get_reference_data()
                        ref_data["application_scenes"] = fresh_rd.get("application_scenes") or []
                        _rebuild_scenes_index(ref_data)
                        if app_sel.value != aid:
                            app_sel.value = aid
                            app_sel.update()
                        scene_sel.options = _scene_opts_for(aid)
                        scene_sel.value = int(new_sid)
                        scene_sel.update()

                    ui.button(
                        "+ New",
                        color=None,
                        on_click=lambda: open_inline_new_scene_dialog(
                            ref_data,
                            default_app_id=int(app_sel.value) if app_sel.value is not None else None,
                            on_created=_on_new_scene_in_case,
                        ),
                    ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2 shrink-0").tooltip(
                        "Create a new Benchmark Scene for this Application"
                    )

            @ui.refreshable
            def preset_and_overrides_section() -> None:
                cur_aid = int(app_sel.value) if app_sel.value is not None else None
                cur_pid = preset_sel.value
                pr_obj = preset_by_id.get(int(cur_pid)) if cur_pid is not None else None
                base_settings = parse_json_dict(pr_obj.get("settings_json")) if pr_obj else {}
                app_defs = defs_by_app.get(cur_aid, []) if cur_aid is not None else []
                defs_by_key = {str(d["setting_key"]): d for d in app_defs}

                if pr_obj:
                    with ui.column().classes(
                        "w-full ll-surface-inset ll-border px-2.5 py-1.5 gap-1"
                    ).style("border-radius: 2px;"):
                        ui.label(f"Preset Baseline — {pr_obj['name']}").classes("ll-facet-label")
                        if base_settings:
                            with ui.row().classes("w-full gap-1 flex-wrap"):
                                ordered_keys = [
                                    str(d["setting_key"]) for d in app_defs if str(d["setting_key"]) in base_settings
                                ] + sorted(k for k in base_settings if k not in defs_by_key)
                                for k in ordered_keys:
                                    tok = format_setting_token(k, base_settings[k], setting_def=defs_by_key.get(k))
                                    if tok:
                                        ui.label(tok).classes("ll-tag ll-tag-neutral")
                        else:
                            ui.label("No baseline settings defined for this preset.").classes(
                                "text-[0.6875rem] ll-text-subtle"
                            )

                # Setting Overrides (Delta vs. Preset)
                with ui.column().classes("w-full ll-panel p-2.5 gap-2"):
                    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                        ui.label(f"Setting Overrides (Delta vs. Preset) · {len(active_overrides)}").classes("ll-section-label")
                        if app_defs:
                            ui.button(
                                "+ Override Setting",
                                icon="tune",
                                color=None,
                                on_click=lambda: (
                                    override_ui_state.__setitem__("adding", not override_ui_state["adding"]),
                                    preset_and_overrides_section.refresh(),
                                ),
                            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2")

                    if active_overrides:
                        with ui.row().classes("w-full items-center gap-1.5 flex-wrap"):
                            ordered_ov = [
                                str(d["setting_key"]) for d in app_defs if str(d["setting_key"]) in active_overrides
                            ] + sorted(k for k in active_overrides if k not in defs_by_key)
                            for ok in ordered_ov:
                                sd = defs_by_key.get(ok)
                                lbl = (str(sd["display_label"]) if sd else format_setting_label(ok))
                                new_v_str = format_setting_value(active_overrides[ok])
                                if ok in base_settings:
                                    old_v_str = format_setting_value(base_settings[ok])
                                    chip_txt = f"{lbl}: {new_v_str} (was {old_v_str})"
                                else:
                                    chip_txt = f"{lbl}: {new_v_str}"
                                with ui.row().classes("items-center gap-1 ll-tag ll-badge-warn pr-1"):
                                    ui.label(chip_txt).classes("text-xs font-medium")
                                    ui.button(
                                        icon="close",
                                        color=None,
                                        on_click=lambda k=ok: (
                                            active_overrides.pop(k, None),
                                            preset_and_overrides_section.refresh(),
                                        ),
                                    ).props("flat round dense size=xs").classes("ll-btn-ghost")
                    elif not override_ui_state["adding"]:
                        hint_txt = (
                            "No overrides — inherits preset baseline verbatim."
                            if pr_obj
                            else ("Click '+ Override Setting' to specify per-case tracked settings." if app_defs else "Define tracked settings on this Application in '5. Library & DB' to add typed overrides.")
                        )
                        ui.label(hint_txt).classes("text-[0.6875rem] ll-text-subtle")

                    if override_ui_state["adding"] and app_defs:
                        pick_opts = {str(d["setting_key"]): str(d["display_label"]) for d in app_defs}
                        cur_pick = override_ui_state.get("picked_key")
                        if cur_pick not in pick_opts:
                            cur_pick = next(iter(pick_opts))
                            override_ui_state["picked_key"] = cur_pick
                        picked_def = defs_by_key[cur_pick]
                        ptype = str(picked_def.get("value_type") or "choice")
                        allowed = parse_allowed_values(picked_def.get("allowed_values_json"))
                        cur_eff_val = active_overrides.get(cur_pick, base_settings.get(cur_pick))

                        with ui.row().classes("w-full items-center gap-2 ll-surface-inset ll-border p-2 flex-nowrap").style(
                            "border-radius: 2px;"
                        ):
                            ui.select(
                                pick_opts,
                                value=cur_pick,
                                label="Tracked Setting",
                                on_change=lambda e: (
                                    override_ui_state.__setitem__("picked_key", str(e.value)),
                                    preset_and_overrides_section.refresh(),
                                ),
                            ).props("dense outlined").classes("w-48 shrink-0")

                            val_holder: dict[str, Any] = {"val": cur_eff_val}
                            if ptype == "choice":
                                opts_c = list(allowed)
                                cur_s = str(cur_eff_val).strip() if cur_eff_val not in (None, "") else ""
                                if cur_s and cur_s not in opts_c:
                                    opts_c.append(cur_s)
                                init_c = cur_s if cur_s in opts_c else (opts_c[0] if opts_c else "")
                                val_holder["val"] = init_c
                                ui.select(
                                    opts_c,
                                    value=init_c,
                                    label="Override Value",
                                    on_change=lambda e: val_holder.__setitem__("val", e.value),
                                ).props("dense outlined").classes("flex-1")
                            elif ptype == "boolean":
                                init_b = bool(cur_eff_val) if cur_eff_val is not None else True
                                val_holder["val"] = init_b
                                sw_el = ui.switch(
                                    "On" if init_b else "Off",
                                    value=init_b,
                                ).props("dense").classes("flex-1 text-xs")

                                def _on_bool_toggle(e: Any, sw: Any = sw_el) -> None:
                                    b_val = bool(e.value)
                                    val_holder["val"] = b_val
                                    sw.text = "On" if b_val else "Off"

                                sw_el.on_value_change(_on_bool_toggle)
                            elif ptype == "number":
                                init_n = coerce_setting_value(cur_eff_val, "number") if cur_eff_val not in (None, "") else None
                                val_holder["val"] = init_n
                                ui.number(
                                    "Override Value",
                                    value=init_n if isinstance(init_n, (int, float)) else None,
                                    on_change=lambda e: val_holder.__setitem__("val", coerce_setting_value(e.value, "number")),
                                ).props("dense outlined").classes("flex-1 ll-num")
                            else:
                                init_t = str(cur_eff_val) if cur_eff_val not in (None, "") else ""
                                val_holder["val"] = init_t
                                ui.input(
                                    "Override Value",
                                    value=init_t,
                                    on_change=lambda e: val_holder.__setitem__("val", (e.value or "").strip()),
                                ).props("dense outlined").classes("flex-1")

                            def _apply_override(k: str = cur_pick, vt: str = ptype) -> None:
                                coerced = coerce_setting_value(val_holder["val"], vt)
                                if coerced is None:
                                    ui.notify("Select or enter a value.", type="warning")
                                    return
                                active_overrides[k] = coerced
                                override_ui_state["adding"] = False
                                preset_and_overrides_section.refresh()

                            ui.button("Apply", color=None, on_click=_apply_override).props("dense no-caps").classes(
                                "ll-btn-primary text-xs px-2.5 shrink-0"
                            )

            preset_and_overrides_section()

            suppress_preset_refresh = {"flag": False}

            def on_app_change(e: Any) -> None:
                suppress_preset_refresh["flag"] = True
                try:
                    new_v_opts = _version_opts_for(e.value)
                    ver_sel.options = new_v_opts
                    if ver_sel.value not in new_v_opts:
                        ver_sel.value = None
                    ver_sel.update()

                    new_opts = _preset_opts_for(e.value)
                    preset_sel.options = new_opts
                    if preset_sel.value not in new_opts:
                        preset_sel.value = None
                    preset_sel.update()

                    new_sc_opts = _scene_opts_for(e.value)
                    scene_sel.options = new_sc_opts
                    if scene_sel.value not in new_sc_opts:
                        scene_sel.value = None
                    scene_sel.update()
                    active_overrides.clear()
                    override_ui_state["adding"] = False
                    override_ui_state["picked_key"] = None
                finally:
                    suppress_preset_refresh["flag"] = False
                preset_and_overrides_section.refresh()

            def _on_preset_change(_e: Any) -> None:
                if not suppress_preset_refresh["flag"]:
                    preset_and_overrides_section.refresh()

            app_sel.on_value_change(on_app_change)
            preset_sel.on_value_change(_on_preset_change)

            with ui.grid(columns=2).classes("w-full gap-3"):

                default_disp_val = None if is_edit else next(iter(hw_maps["displays"]), None)
                disp_sel = ui.select(
                    disp_opts,
                    value=_selected("display_id", disp_opts, default_disp_val),
                    label="Display" if is_edit else "Display *",
                ).props("dense outlined").classes("col-span-2")

                init_hz = src.get("tested_refresh_rate_hz") if is_edit else (src.get("tested_refresh_rate_hz") or 240)
                hz_in = ui.number("Refresh Rate (Hz)" if is_edit else "Refresh Rate (Hz) *", value=init_hz, min=1, step=0.01).props("dense outlined")
                with ui.row().classes("w-full gap-2"):
                    res_w = ui.number("Res W", value=src.get("tested_resolution_w") if is_edit else src.get("tested_resolution_w", 3840), min=1).props("dense outlined").classes("flex-1")
                    res_h = ui.number("Res H", value=src.get("tested_resolution_h") if is_edit else src.get("tested_resolution_h", 2160), min=1).props("dense outlined").classes("flex-1")

                vsync_sel = ui.select(_VSYNC_CONDITIONS, value=init_vsync, label="V-Sync Condition").props("dense outlined")
                vsync_prov = ui.select(_VSYNC_PROVIDERS, value=init_vsync_prov, label="V-Sync Provider").props("dense outlined")

                cap_in = ui.number(
                    "Framerate Cap",
                    value=init_cap,
                    min=0,
                    placeholder="Blank = Unspecified · 0 = Uncapped",
                ).props("dense outlined")
                cap_prov = ui.select(_CAP_PROVIDERS, value=init_cap_prov, label="Cap Provider").props("dense outlined")

                vrr_sel = ui.select(_VRR_OPTIONS, value=init_vrr, label="VRR").props("dense outlined")
                status_sel = ui.select(CASE_STATUS_LABELS, value=src.get("status", "PLANNED") if is_edit else "PLANNED", label="Status").props("dense outlined")

                sys_sel = ui.select(sys_opts, value=_selected("system_profile_id", sys_opts), label="System Profile").props("dense outlined")
                drv_in = ui.input(
                    "GPU Driver Version (optional)",
                    value=init_gpu_driver,
                    placeholder="Auto (Observed) — pin only for Driver A/B",
                ).props("dense outlined").classes("ll-num")
                os_sel = ui.select(os_opts, value=_selected("operating_system_id", os_opts), label="Operating System").props("dense outlined")
                with ui.row().classes("items-center"):
                    baseline_chk = ui.checkbox(
                        "Set as Baseline",
                        value=bool(src.get("is_baseline")) if is_edit else False,
                    ).props("dense").classes("text-xs ll-text-muted").tooltip(
                        "Explicitly designate this test case as the comparison baseline (Δ BASE reference)"
                    )

            # 4-Domain Component Profiles (Motherboard, RAM, CPU, GPU) + live interaction preview
            with ui.column().classes("w-full ll-surface-inset ll-border p-2.5 gap-2").style("border-radius: 2px;"):
                ui.label("Component Profiles (Optional · Untracked vs. Explicit Baseline/OC)").classes("ll-facet-label")
                cp_sels: dict[str, Any] = {}
                cp_dom_keys = (
                    ("motherboard", "mb_profile_id"),
                    ("ram", "ram_profile_id"),
                    ("cpu", "cpu_profile_id"),
                    ("gpu", "gpu_profile_id"),
                )
                interaction_lbl = ui.label("").classes("text-[0.6875rem] ll-num ll-text-info")
                interaction_lbl.set_visibility(False)

                def _refresh_interaction_preview() -> None:
                    profs_by_id = {int(p["id"]): p for p in (ref_data.get("component_profiles") or [])}
                    linked: dict[str, dict[str, Any]] = {}
                    for dom_i, _fk in cp_dom_keys:
                        sel_el = cp_sels.get(dom_i)
                        if sel_el is not None and sel_el.value is not None:
                            p_obj = profs_by_id.get(int(sel_el.value))
                            if p_obj is not None:
                                linked[dom_i] = p_obj
                    res = resolve_effective_profiles(linked)
                    inters = res.get("interactions") or []
                    if inters:
                        interaction_lbl.set_text(" · ".join(inters))
                        interaction_lbl.set_visibility(True)
                    else:
                        interaction_lbl.set_text("")
                        interaction_lbl.set_visibility(False)

                with ui.grid(columns=2).classes("w-full gap-2"):
                    for dom_i, fk_i in cp_dom_keys:
                        d_opts = _domain_profile_opts(dom_i)
                        with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                            sel_i = ui.select(
                                d_opts,
                                value=_selected_domain_prof(dom_i, fk_i, d_opts),
                                label=COMPONENT_DOMAIN_LABELS[dom_i],
                                on_change=lambda _e: _refresh_interaction_preview(),
                            ).props("dense outlined").classes("flex-1 min-w-0")
                            cp_sels[dom_i] = sel_i

                            def _make_new_cb(d_name: str = dom_i, s_el: Any = sel_i) -> Callable[[int], None]:
                                def _cb(new_pid: int) -> None:
                                    fresh_rd = services.get_reference_data()
                                    ref_data["component_profiles"] = fresh_rd.get("component_profiles") or []
                                    s_el.options = _domain_profile_opts(d_name)
                                    s_el.value = int(new_pid)
                                    s_el.update()
                                    _refresh_interaction_preview()
                                return _cb

                            ui.button(
                                "+",
                                color=None,
                                on_click=lambda d_name=dom_i, cb=_make_new_cb(): open_component_profile_dialog(
                                    ref_data, domain=d_name, on_saved=cb
                                ),
                            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2 shrink-0").tooltip(
                                f"Create new {COMPONENT_DOMAIN_LABELS[dom_i]} Profile"
                            )
                _refresh_interaction_preview()

            if not is_latency_domain:
                with ui.row().classes("w-full items-center justify-between pt-1"):
                    lat_toggle_chk = ui.checkbox(
                        "Show latency inputs (Input Stimulus, Action & Peripheral)",
                        value=show_lat_state["open"],
                    ).props("dense").classes("text-xs ll-text-muted")
            else:
                lat_toggle_chk = None

            with ui.grid(columns=2).classes("w-full gap-3") as lat_inputs_grid:
                stim_sel = ui.select(
                    _STIMULUS_OPTIONS,
                    value=init_stimulus if init_stimulus in _STIMULUS_OPTIONS else None,
                    label="Input Stimulus *" if is_latency_domain else "Input Stimulus (optional)",
                ).props("dense outlined")
                action_in = ui.input("Input Action (OSLTT Mouse Action)", value=init_action, placeholder="e.g. Left Click / (L) Small Move").props("dense outlined")
                periph_sel = ui.select(periph_opts, value=_selected("peripheral_id", periph_opts), label="Peripheral").props("dense outlined").classes("col-span-2")

            lat_inputs_grid.set_visibility(show_lat_state["open"])
            if lat_toggle_chk is not None:
                def _on_lat_toggle(e: Any) -> None:
                    on = bool(e.value)
                    show_lat_state["open"] = on
                    lat_inputs_grid.set_visibility(on)
                    if not on:
                        stim_sel.value = None
                        action_in.value = ""
                        periph_sel.value = None
                lat_toggle_chk.on_value_change(_on_lat_toggle)

            # Composable Pipeline Tech Stack Builder
            with ui.column().classes("w-full pt-3 ll-divider-t gap-2.5"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Pipeline Tech Stack (Reconstruction · Frame Gen · Frame Warp · Latency)").classes(
                        "ll-section-label"
                    )
                    ui.label("Empty = No Pipeline Tech").classes("text-[0.6875rem] ll-text-subtle")

                if tech_opts:
                    with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                        add_sel = ui.select(
                            tech_opts,
                            value=next(iter(tech_opts)),
                            label="Add Pipeline Stage",
                            with_input=True,
                        ).props("dense outlined").classes("flex-1")

                        def add_stage() -> None:
                            cid = add_sel.value
                            if cid is None:
                                return
                            cid_int = int(cid)
                            if cid_int in active_stack_ids:
                                ui.notify("That config is already in the pipeline stack.", type="warning")
                                return
                            new_cfg = tech_by_id.get(cid_int) or {}
                            if is_reconstruction_tech(new_cfg):
                                existing_recon = [
                                    x for x in active_stack_ids if is_reconstruction_tech(tech_by_id.get(x))
                                ]
                                if existing_recon:
                                    old_names = ", ".join(
                                        str((tech_by_id.get(x) or {}).get("technology_name") or f"#{x}")
                                        for x in existing_recon
                                    )
                                    active_stack_ids[:] = [x for x in active_stack_ids if x not in existing_recon]
                                    ui.notify(
                                        f"Replaced {old_names} with {new_cfg.get('technology_name')} (at most one Reconstruction stage per case).",
                                        type="info",
                                    )
                            active_stack_ids.append(cid_int)
                            # Auto-order by stage + integration layer
                            active_stack_ids.sort(
                                key=lambda x: (
                                    0 if is_reconstruction_tech(tech_by_id.get(x)) else 1,
                                    layer_rank((tech_by_id.get(x) or {}).get("integration_layer")),
                                )
                            )
                            stack_list.refresh()

                        ui.button("Add Stage", icon="add", color=None, on_click=add_stage).props("dense no-caps").classes(
                            "ll-btn-secondary text-xs px-2.5 shrink-0"
                        )
                else:
                    ui.label("No Pipeline Tech Configs created yet. Add them in '5. Library & DB'.").classes(
                        "text-xs ll-text-subtle"
                    )

                @ui.refreshable
                def stack_list() -> None:
                    if not active_stack_ids:
                        ui.label("No pipeline stages active (empty tech stack)").classes(
                            "text-xs ll-text-subtle py-1"
                        )
                        return
                    with ui.column().classes("w-full gap-0 ll-panel"):
                        for idx, cid in enumerate(active_stack_ids):
                            cfg = tech_by_id.get(cid)
                            if not cfg:
                                continue

                            def move_up(i: int = idx) -> None:
                                if i > 0:
                                    active_stack_ids[i - 1], active_stack_ids[i] = active_stack_ids[i], active_stack_ids[i - 1]
                                    stack_list.refresh()

                            def move_down(i: int = idx) -> None:
                                if i < len(active_stack_ids) - 1:
                                    active_stack_ids[i + 1], active_stack_ids[i] = active_stack_ids[i], active_stack_ids[i + 1]
                                    stack_list.refresh()

                            def remove_stage(i: int = idx) -> None:
                                active_stack_ids.pop(i)
                                stack_list.refresh()

                            with ui.row().classes(
                                "w-full items-center justify-between gap-2 px-2.5 py-1.5 ll-divider-b last:border-b-0 flex-nowrap"
                            ):
                                with ui.row().classes("items-center gap-2 min-w-0 flex-nowrap"):
                                    ui.label(f"{idx + 1}.").classes("ll-num text-xs ll-text-accent w-5 shrink-0")
                                    ui.label(tech_config_option(cfg)).classes("text-xs ll-text truncate")
                                with ui.row().classes("gap-0.5 shrink-0 flex-nowrap"):
                                    ui.button(icon="arrow_upward", on_click=move_up).props("flat round dense size=xs").classes("ll-btn-ghost")
                                    ui.button(icon="arrow_downward", on_click=move_down).props("flat round dense size=xs").classes("ll-btn-ghost")
                                    ui.button(icon="close", on_click=remove_stage).props("flat round dense size=xs").classes("ll-btn-danger-ghost")

                stack_list()

        def sync_providers() -> None:
            if vsync_sel.value == "OFF":
                vsync_prov.value = None
                vsync_prov.disable()
            else:
                vsync_prov.enable()

            cap_num = _parse_num(cap_in.value)
            if cap_num is None or cap_num <= 0:
                cap_prov.value = None
                cap_prov.disable()
            else:
                cap_prov.enable()

        def on_stimulus_change(e: Any) -> None:
            if e.value is None:
                if action_in.value in _DEFAULT_ACTION_BY_STIMULUS.values():
                    action_in.value = ""
                return
            if not action_in.value or action_in.value in _DEFAULT_ACTION_BY_STIMULUS.values():
                action_in.value = _DEFAULT_ACTION_BY_STIMULUS.get(str(e.value), "")

        vsync_sel.on_value_change(lambda _: sync_providers())
        cap_in.on_value_change(lambda _: sync_providers())
        stim_sel.on_value_change(on_stimulus_change)
        sync_providers()

        def save() -> None:
            hz_val = _parse_num(hz_in.value)
            if not app_sel.value:
                ui.notify("Application is required.", type="warning")
                return
            if not is_edit and (hz_val is None or hz_val <= 0 or not disp_sel.value):
                ui.notify("Application, Display, and a positive Refresh Rate are required.", type="warning")
                return
            if hz_val is not None and hz_val <= 0:
                ui.notify("Refresh Rate must be a positive number.", type="warning")
                return

            w_val, h_val = _parse_num(res_w.value), _parse_num(res_h.value)
            if (w_val is not None and w_val <= 0) or (h_val is not None and h_val <= 0):
                ui.notify("Resolution width and height must be positive numbers.", type="warning")
                return

            cap_num = _parse_num(cap_in.value)
            if cap_num is not None and cap_num < 0:
                ui.notify("Framerate Cap must be 0 (Uncapped) or a positive number.", type="warning")
                return
            cap_val = int(cap_num) if cap_num is not None and cap_num >= 0 else None

            sel_pid = int(preset_sel.value) if preset_sel.value is not None else None
            pr_obj = preset_by_id.get(sel_pid) if sel_pid is not None else None
            base_settings = parse_json_dict(pr_obj.get("settings_json")) if pr_obj else {}
            sparse_ov = compute_sparse_overrides(base_settings, active_overrides) if pr_obj else dict(active_overrides)

            payload = {
                "project_id": project_id,
                "application_id": int(app_sel.value),
                "application_version_id": int(ver_sel.value) if ver_sel.value is not None else None,
                "application_preset_id": sel_pid,
                "scene_id": int(scene_sel.value) if scene_sel.value is not None else None,
                "setting_overrides_json": sparse_ov,
                "display_id": int(disp_sel.value) if disp_sel.value is not None else None,
                "operating_system_id": os_sel.value,
                "system_profile_id": sys_sel.value,
                "mb_profile_id": int(cp_sels["motherboard"].value) if cp_sels["motherboard"].value is not None else None,
                "ram_profile_id": int(cp_sels["ram"].value) if cp_sels["ram"].value is not None else None,
                "cpu_profile_id": int(cp_sels["cpu"].value) if cp_sels["cpu"].value is not None else None,
                "gpu_profile_id": int(cp_sels["gpu"].value) if cp_sels["gpu"].value is not None else None,
                "gpu_driver_version": (drv_in.value or "").strip() or None,
                "peripheral_id": periph_sel.value if show_lat_state["open"] else None,
                "tested_resolution_w": int(w_val) if w_val is not None else None,
                "tested_resolution_h": int(h_val) if h_val is not None else None,
                "tested_refresh_rate_hz": hz_val,
                "tested_v_sync_condition": vsync_sel.value,
                "tested_v_sync_provider": None if vsync_sel.value in (None, "OFF") else vsync_prov.value,
                "tested_vrr_condition": (bool(vrr_sel.value) if vrr_sel.value is not None else None),
                "tested_framerate_cap": cap_val,
                "tested_framerate_cap_provider": None if (cap_val is None or cap_val <= 0) else cap_prov.value,
                "input_stimulus": stim_sel.value if show_lat_state["open"] else None,
                "input_action": ((action_in.value or "").strip() or None) if show_lat_state["open"] else None,
                "tech_config_ids": list(active_stack_ids),
                "status": status_sel.value,
                "is_baseline": bool(baseline_chk.value),
            }

            try:
                services.save_test_case(payload, test_case_id=editing_case["id"] if is_edit else None)
                ui.notify("Test case saved", type="positive")
                dialog.close()
                on_saved(payload)
            except Exception as exc:
                ui.notify(str(exc), type="negative")

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
            ui.button("Cancel", on_click=dialog.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button("Save Changes" if is_edit else "Create Test Case", on_click=save).props("dense no-caps").classes(
                "ll-btn-primary px-3.5"
            )

    dialog.open()
