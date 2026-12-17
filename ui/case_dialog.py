from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

from analysis.invariants import format_app_setting_entry
import services
from ui.helpers import app_option, layer_rank, parse_extra, tech_config_option


_VSYNC_CONDITIONS = ["OFF", "DOUBLE_BUFFER", "TRIPLE_BUFFER", "MAILBOX"]
_VSYNC_PROVIDERS = {None: "None", "APP": "APP", "DRIVER": "DRIVER"}
_VRR_OPTIONS = {True: "ON", False: "OFF"}
_CAP_PROVIDERS = {None: "None", "APP": "APP", "DRIVER": "DRIVER", "RTSS": "RTSS", "SPECIALK": "SPECIALK"}
_STATUS_OPTIONS = ["PLANNED", "IN-PROGRESS", "COMPLETED"]
_STIMULUS_OPTIONS = {
    "CLICK": "Click (Left Click / Fire)",
    "MOUSE_MOVE": "Mouse Move (Camera Pan / Frame Warp)",
    "HOLD_CLICK": "Hold Click",
    "KEY_PRESS": "Key Press",
    "GAMEPAD": "Gamepad",
    "AUDIO": "Audio",
}
_DEFAULT_ACTION_BY_STIMULUS = {
    "CLICK": "Left Click",
    "MOUSE_MOVE": "(L) Small Move",
    "HOLD_CLICK": "Hold Left Click",
    "KEY_PRESS": "Key Press",
    "GAMEPAD": "Button Press",
    "AUDIO": "Audio Cue",
}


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
) -> None:
    """Open the v2 Add / Edit Test Case modal with Application picker, Input Stimulus, and Composable Tech Stack."""
    if not ref_data["displays"]:
        ui.notify("Add at least one Display in '4. Library & DB' first.", type="warning")
        return
    if not ref_data["applications"]:
        ui.notify("Add at least one Application in '4. Library & DB' first.", type="warning")
        return

    src = editing_case or template_case or {}
    is_edit = editing_case is not None

    app_opts = _opt_map(ref_data["applications"], app_option, none_label=None)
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
    disp_opts = _opt_map(
        ref_data["displays"],
        lambda d: f"{d['model']} ({d['display_panel_type']}, {d['max_refresh_rate']:g}Hz)",
        none_label=None,
    )
    sys_opts = _opt_map(ref_data["system_profiles"], lambda s: f"{s['gpu']} / {s['cpu']} ({s['gpu_driver']})")
    os_opts = _opt_map(
        ref_data["operating_systems"],
        lambda o: " ".join(p for p in (o["type"], o.get("distro"), o["version"]) if p),
    )
    periph_opts = _opt_map(
        ref_data["peripherals"],
        lambda p: f"{p['model']} ({p['type']}, {p['connection_method']})",
    )

    tech_cfgs = ref_data["pipeline_tech_configs"]
    tech_by_id = {c["id"]: c for c in tech_cfgs}
    tech_opts = _opt_map(tech_cfgs, tech_config_option, none_label=None)

    def _selected(key: str, opts: dict[Any, str], default: Any = None) -> Any:
        val = src.get(key)
        return val if val in opts else default

    init_vsync = src.get("tested_v_sync_condition") or "OFF"
    init_vsync_prov = None if init_vsync == "OFF" else src.get("tested_v_sync_provider")
    raw_cap = _parse_num(src.get("tested_framerate_cap"))
    init_cap = int(raw_cap) if raw_cap is not None and raw_cap > 0 else None
    init_cap_prov = None if init_cap is None else src.get("tested_framerate_cap_provider")
    init_vrr = True if src.get("tested_vrr_condition") is None else bool(src["tested_vrr_condition"])
    init_stimulus = str(src.get("input_stimulus") or "CLICK")
    init_action = src.get("input_action") or _DEFAULT_ACTION_BY_STIMULUS.get(init_stimulus, "")

    active_stack_ids: list[int] = [
        int(cid) for cid in (src.get("tech_config_ids") or []) if int(cid) in tech_by_id
    ]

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
        init_preset_opts = _preset_opts_for(init_app_id)
        init_preset_id = _selected("application_preset_id", init_preset_opts, None)

        with ui.column().classes("w-full overflow-y-auto max-h-[74vh] pr-2 gap-3"):
            with ui.grid(columns=2).classes("w-full gap-3"):
                app_sel = ui.select(
                    app_opts,
                    value=init_app_id,
                    label="Application *",
                ).props("dense outlined")
                preset_sel = ui.select(
                    init_preset_opts,
                    value=init_preset_id,
                    label="Settings Preset (optional)",
                ).props("dense outlined")

                @ui.refreshable
                def preset_preview() -> None:
                    cur_pid = preset_sel.value
                    pr_obj = preset_by_id.get(int(cur_pid)) if cur_pid is not None else None
                    if not pr_obj:
                        return
                    parsed_settings = parse_extra(pr_obj.get("settings_json"))
                    with ui.column().classes(
                        "col-span-2 w-full ll-surface-inset ll-border px-2.5 py-1.5 gap-1"
                    ).style("border-radius: 2px;"):
                        ui.label(f"Preset Settings Preview — {pr_obj['name']}").classes(
                            "ll-facet-label"
                        )
                        if parsed_settings:
                            with ui.row().classes("w-full gap-1 flex-wrap"):
                                for k, v in sorted(parsed_settings.items()):
                                    tok = format_app_setting_entry(str(k), v)
                                    if tok:
                                        ui.label(tok).classes("ll-tag ll-tag-neutral")
                        else:
                            ui.label("No settings_json keys defined for this preset.").classes(
                                "text-[0.6875rem] ll-text-subtle"
                            )

                preset_preview()

                def on_app_change(e: Any) -> None:
                    new_opts = _preset_opts_for(e.value)
                    preset_sel.options = new_opts
                    if preset_sel.value not in new_opts:
                        preset_sel.value = None
                    preset_sel.update()
                    preset_preview.refresh()

                app_sel.on_value_change(on_app_change)
                preset_sel.on_value_change(lambda _e: preset_preview.refresh())

                disp_sel = ui.select(
                    disp_opts,
                    value=_selected("display_id", disp_opts, next(iter(disp_opts))),
                    label="Display *",
                ).props("dense outlined").classes("col-span-2")

                hz_in = ui.number("Refresh Rate (Hz) *", value=src.get("tested_refresh_rate_hz", 240), min=1, step=0.01).props("dense outlined")
                with ui.row().classes("w-full gap-2"):
                    res_w = ui.number("Res W", value=src.get("tested_resolution_w", 3840), min=1).props("dense outlined").classes("flex-1")
                    res_h = ui.number("Res H", value=src.get("tested_resolution_h", 2160), min=1).props("dense outlined").classes("flex-1")

                vsync_sel = ui.select(_VSYNC_CONDITIONS, value=init_vsync, label="V-Sync Condition *").props("dense outlined")
                vsync_prov = ui.select(_VSYNC_PROVIDERS, value=init_vsync_prov, label="V-Sync Provider").props("dense outlined")

                cap_in = ui.number("Framerate Cap", value=init_cap, min=1, placeholder="Uncapped").props("dense outlined")
                cap_prov = ui.select(_CAP_PROVIDERS, value=init_cap_prov, label="Cap Provider").props("dense outlined")

                stim_sel = ui.select(_STIMULUS_OPTIONS, value=init_stimulus, label="Input Stimulus *").props("dense outlined")
                action_in = ui.input("Input Action (OSLTT Mouse Action)", value=init_action, placeholder="e.g. Left Click / (L) Small Move").props("dense outlined")

                vrr_sel = ui.select(_VRR_OPTIONS, value=init_vrr, label="VRR *").props("dense outlined")
                status_sel = ui.select(_STATUS_OPTIONS, value=src.get("status", "PLANNED") if is_edit else "PLANNED", label="Status").props("dense outlined")

                sys_sel = ui.select(sys_opts, value=_selected("system_profile_id", sys_opts), label="System Profile").props("dense outlined")
                os_sel = ui.select(os_opts, value=_selected("operating_system_id", os_opts), label="Operating System").props("dense outlined")
                periph_sel = ui.select(periph_opts, value=_selected("peripheral_id", periph_opts), label="Peripheral").props("dense outlined").classes("col-span-2")

            # Composable Pipeline Tech Stack Builder
            with ui.column().classes("w-full pt-3 ll-divider-t gap-2.5"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Pipeline Tech Stack (Latency Tech · Frame Gen · Frame Warp)").classes(
                        "ll-section-label"
                    )
                    ui.label("Empty = Pure Baseline").classes("text-[0.6875rem] ll-text-subtle")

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
                            active_stack_ids.append(cid_int)
                            # Auto-order by integration layer (IN_GAME -> INJECTOR_MOD -> DRIVER -> EXTERNAL_APP)
                            active_stack_ids.sort(
                                key=lambda x: layer_rank((tech_by_id.get(x) or {}).get("integration_layer"))
                            )
                            stack_list.refresh()

                        ui.button("Add Stage", icon="add", color=None, on_click=add_stage).props("dense no-caps").classes(
                            "ll-btn-secondary text-xs px-2.5 shrink-0"
                        )
                else:
                    ui.label("No Pipeline Tech Configs created yet. Add them in '4. Library & DB'.").classes(
                        "text-xs ll-text-subtle"
                    )

                @ui.refreshable
                def stack_list() -> None:
                    if not active_stack_ids:
                        ui.label("Pure Baseline (no latency tech, frame gen, or frame warp active)").classes(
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
            if not action_in.value or action_in.value in _DEFAULT_ACTION_BY_STIMULUS.values():
                action_in.value = _DEFAULT_ACTION_BY_STIMULUS.get(str(e.value), "")

        vsync_sel.on_value_change(lambda _: sync_providers())
        cap_in.on_value_change(lambda _: sync_providers())
        stim_sel.on_value_change(on_stimulus_change)
        sync_providers()

        def save() -> None:
            hz_val = _parse_num(hz_in.value)
            if not app_sel.value or hz_val is None or hz_val <= 0 or not disp_sel.value:
                ui.notify("Application, Display, and a positive Refresh Rate are required.", type="warning")
                return

            w_val, h_val = _parse_num(res_w.value), _parse_num(res_h.value)
            if (w_val is not None and w_val <= 0) or (h_val is not None and h_val <= 0):
                ui.notify("Resolution width and height must be positive numbers.", type="warning")
                return

            cap_num = _parse_num(cap_in.value)
            cap_val = int(cap_num) if cap_num is not None and cap_num > 0 else None

            payload = {
                "project_id": project_id,
                "application_id": int(app_sel.value),
                "application_preset_id": int(preset_sel.value) if preset_sel.value is not None else None,
                "display_id": int(disp_sel.value),
                "operating_system_id": os_sel.value,
                "system_profile_id": sys_sel.value,
                "peripheral_id": periph_sel.value,
                "tested_resolution_w": int(w_val) if w_val is not None else None,
                "tested_resolution_h": int(h_val) if h_val is not None else None,
                "tested_refresh_rate_hz": hz_val,
                "tested_v_sync_condition": vsync_sel.value,
                "tested_v_sync_provider": None if vsync_sel.value == "OFF" else vsync_prov.value,
                "tested_vrr_condition": bool(vrr_sel.value),
                "tested_framerate_cap": cap_val,
                "tested_framerate_cap_provider": None if cap_val is None else cap_prov.value,
                "input_stimulus": stim_sel.value,
                "input_action": (action_in.value or "").strip() or None,
                "tech_config_ids": list(active_stack_ids),
                "status": status_sel.value,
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
