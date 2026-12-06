from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

import services
from ui.helpers import fg_config_option


def open_case_dialog(
    project_id: int,
    ref_data: dict[str, list[dict[str, Any]]],
    on_saved: Callable[[dict[str, Any]], None],
    editing_case: dict[str, Any] | None = None,
    template_case: dict[str, Any] | None = None,
) -> None:
    """Open the Add / Edit Test Case modal."""
    if not ref_data["displays"]:
        ui.notify("Add at least one Display in 'Hardware & Configs' first.", type="warning")
        return

    src = editing_case or template_case or {}
    is_edit = editing_case is not None

    disp_opts = {
        d["id"]: f"{d['model']} ({d['display_panel_type']}, {d['max_refresh_rate']:g}Hz)"
        for d in ref_data["displays"]
    }
    fg_opts: dict[Any, str] = {None: "None (Baseline)"}
    for c in ref_data["frame_gen_configs"]:
        fg_opts[c["id"]] = fg_config_option(c)

    sys_opts: dict[Any, str] = {None: "None"}
    for s in ref_data["system_profiles"]:
        sys_opts[s["id"]] = f"{s['gpu']} / {s['cpu']} ({s['gpu_driver']})"

    os_opts: dict[Any, str] = {None: "None"}
    for o in ref_data["operating_systems"]:
        os_opts[o["id"]] = " ".join(p for p in (o["type"], o.get("distro"), o["version"]) if p)

    periph_opts: dict[Any, str] = {None: "None"}
    for p in ref_data["peripherals"]:
        periph_opts[p["id"]] = f"{p['model']} ({p['type']}, {p['connection_method']})"

    default_disp = src.get("display_id") if src.get("display_id") in disp_opts else next(iter(disp_opts))
    init_vsync = src.get("tested_v_sync_condition") or "OFF"
    init_vsync_prov = None if init_vsync == "OFF" else src.get("tested_v_sync_provider")
    init_cap = src.get("tested_framerate_cap")
    if init_cap is not None and init_cap <= 0:
        init_cap = None
    init_cap_prov = None if init_cap is None else src.get("tested_framerate_cap_provider")

    with ui.dialog() as dialog, ui.card().classes(
        "bg-slate-900 border border-slate-700 p-5 gap-4"
    ).style("width: 860px; max-width: 90vw;"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(f"Edit Test Case #{editing_case['id']}" if is_edit else "Add Test Case").classes(
                "text-lg font-bold text-slate-100"
            )
            if not is_edit and template_case:
                hint = (
                    f"Copied from #{template_case['id']} {template_case['tested_app']}"
                    if template_case.get("id")
                    else "Pre-filled from last case"
                )
                ui.label(hint).classes("text-xs text-emerald-400")

        with ui.column().classes("w-full overflow-y-auto max-h-[72vh] pr-2"):
            with ui.grid(columns=2).classes("w-full gap-3"):
                app_in = ui.input("Tested App *", value=src.get("tested_app") or "", placeholder="e.g. Cyberpunk 2077").props("dense outlined")
                disp_sel = ui.select(disp_opts, value=default_disp, label="Display *").props("dense outlined")
                hz_in = ui.number("Refresh Rate (Hz) *", value=src.get("tested_refresh_rate_hz", 240), min=1, step=0.01).props("dense outlined")

                with ui.row().classes("w-full gap-2"):
                    res_w = ui.number("Res W", value=src.get("tested_resolution_w", 3840), min=1).props("dense outlined").classes("flex-1")
                    res_h = ui.number("Res H", value=src.get("tested_resolution_h", 2160), min=1).props("dense outlined").classes("flex-1")

                vsync_sel = ui.select(
                    ["OFF", "DOUBLE_BUFFER", "TRIPLE_BUFFER", "MAILBOX"],
                    value=init_vsync,
                    label="V-Sync Condition *",
                ).props("dense outlined")
                vsync_prov = ui.select(
                    {None: "None", "APP": "APP", "DRIVER": "DRIVER"},
                    value=init_vsync_prov,
                    label="V-Sync Provider",
                ).props("dense outlined")

                vrr_sel = ui.select(
                    {True: "ON", False: "OFF"},
                    value=bool(src.get("tested_vrr_condition", True)),
                    label="VRR *",
                ).props("dense outlined")
                lat_tech = ui.select(
                    {
                        None: "None",
                        "Reflex": "Reflex",
                        "ULLM": "ULLM",
                        "LLM": "LLM",
                        "ANTI-LAG1": "ANTI-LAG1",
                        "ANTI-LAG2": "ANTI-LAG2",
                        "XELL": "XELL",
                    },
                    value=src.get("tested_latency_reduction_tech"),
                    label="Latency Reduction Tech",
                ).props("dense outlined")

                cap_in = ui.number("Framerate Cap", value=init_cap, min=1, placeholder="Uncapped").props("dense outlined")
                cap_prov = ui.select(
                    {None: "None", "APP": "APP", "DRIVER": "DRIVER", "RTSS": "RTSS", "SPECIALK": "SPECIALK"},
                    value=init_cap_prov,
                    label="Cap Provider",
                ).props("dense outlined")

                fg_sel = ui.select(
                    fg_opts,
                    value=src.get("frame_gen_config_id") if src.get("frame_gen_config_id") in fg_opts else None,
                    label="Frame Gen Config",
                ).props("dense outlined").classes("col-span-2 font-mono")

                sys_sel = ui.select(
                    sys_opts,
                    value=src.get("system_profile_id") if src.get("system_profile_id") in sys_opts else None,
                    label="System Profile",
                ).props("dense outlined")
                os_sel = ui.select(
                    os_opts,
                    value=src.get("operating_system_id") if src.get("operating_system_id") in os_opts else None,
                    label="Operating System",
                ).props("dense outlined")
                periph_sel = ui.select(
                    periph_opts,
                    value=src.get("peripheral_id") if src.get("peripheral_id") in periph_opts else None,
                    label="Peripheral",
                ).props("dense outlined")
                status_sel = ui.select(
                    ["PLANNED", "IN-PROGRESS", "COMPLETED"],
                    value=src.get("status", "PLANNED") if is_edit else "PLANNED",
                    label="Status",
                ).props("dense outlined")

        def sync_providers() -> None:
            if vsync_sel.value == "OFF":
                vsync_prov.value = None
                vsync_prov.disable()
            else:
                vsync_prov.enable()

            has_cap = cap_in.value is not None and float(cap_in.value) > 0
            if not has_cap:
                cap_prov.value = None
                cap_prov.disable()
            else:
                cap_prov.enable()

        vsync_sel.on_value_change(lambda _: sync_providers())
        cap_in.on_value_change(lambda _: sync_providers())
        sync_providers()

        def save() -> None:
            app_name = (app_in.value or "").strip()
            if not app_name or hz_in.value is None or float(hz_in.value) <= 0 or not disp_sel.value:
                ui.notify("App, Display, and a positive Refresh Rate are required.", type="warning")
                return

            if (res_w.value is not None and float(res_w.value) <= 0) or (
                res_h.value is not None and float(res_h.value) <= 0
            ):
                ui.notify("Resolution width and height must be positive numbers.", type="warning")
                return

            cap_val = int(cap_in.value) if (cap_in.value is not None and float(cap_in.value) > 0) else None
            vsync_prov_val = None if vsync_sel.value == "OFF" else vsync_prov.value
            cap_prov_val = None if cap_val is None else cap_prov.value

            payload = {
                "project_id": project_id,
                "display_id": disp_sel.value,
                "operating_system_id": os_sel.value,
                "system_profile_id": sys_sel.value,
                "peripheral_id": periph_sel.value,
                "frame_gen_config_id": fg_sel.value,
                "tested_app": app_name,
                "tested_resolution_w": int(res_w.value) if res_w.value is not None else None,
                "tested_resolution_h": int(res_h.value) if res_h.value is not None else None,
                "tested_refresh_rate_hz": float(hz_in.value),
                "tested_v_sync_condition": vsync_sel.value,
                "tested_v_sync_provider": vsync_prov_val,
                "tested_vrr_condition": bool(vrr_sel.value),
                "tested_latency_reduction_tech": lat_tech.value,
                "tested_framerate_cap": cap_val,
                "tested_framerate_cap_provider": cap_prov_val,
                "status": status_sel.value,
            }

            try:
                services.save_test_case(payload, test_case_id=editing_case["id"] if is_edit else None)
                ui.notify("Test case saved", type="positive")
                dialog.close()
                on_saved(payload)
            except Exception as exc:
                ui.notify(str(exc), type="negative")

        with ui.row().classes("w-full justify-end gap-2 pt-2 border-t border-slate-800"):
            ui.button("Cancel", on_click=dialog.close).props("flat no-caps").classes("text-slate-400")
            ui.button("Save Changes" if is_edit else "Create Test Case", on_click=save).props("no-caps").classes(
                "bg-emerald-600 text-white"
            )

    dialog.open()
