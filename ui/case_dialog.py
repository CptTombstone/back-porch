from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

import services
from ui.helpers import fg_config_option


_VSYNC_CONDITIONS = ["OFF", "DOUBLE_BUFFER", "TRIPLE_BUFFER", "MAILBOX"]
_VSYNC_PROVIDERS = {None: "None", "APP": "APP", "DRIVER": "DRIVER"}
_VRR_OPTIONS = {True: "ON", False: "OFF"}
_LATENCY_TECHS = {
    None: "None",
    "Reflex": "Reflex",
    "ULLM": "ULLM",
    "LLM": "LLM",
    "ANTI-LAG1": "ANTI-LAG1",
    "ANTI-LAG2": "ANTI-LAG2",
    "XELL": "XELL",
}
_CAP_PROVIDERS = {None: "None", "APP": "APP", "DRIVER": "DRIVER", "RTSS": "RTSS", "SPECIALK": "SPECIALK"}
_STATUS_OPTIONS = ["PLANNED", "IN-PROGRESS", "COMPLETED"]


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
    """Open the Add / Edit Test Case modal."""
    if not ref_data["displays"]:
        ui.notify("Add at least one Display in 'Hardware & Configs' first.", type="warning")
        return

    src = editing_case or template_case or {}
    is_edit = editing_case is not None

    disp_opts = _opt_map(
        ref_data["displays"],
        lambda d: f"{d['model']} ({d['display_panel_type']}, {d['max_refresh_rate']:g}Hz)",
        none_label=None,
    )
    fg_opts = _opt_map(ref_data["frame_gen_configs"], fg_config_option, none_label="None (Baseline)")
    sys_opts = _opt_map(ref_data["system_profiles"], lambda s: f"{s['gpu']} / {s['cpu']} ({s['gpu_driver']})")
    os_opts = _opt_map(
        ref_data["operating_systems"],
        lambda o: " ".join(p for p in (o["type"], o.get("distro"), o["version"]) if p),
    )
    periph_opts = _opt_map(
        ref_data["peripherals"],
        lambda p: f"{p['model']} ({p['type']}, {p['connection_method']})",
    )

    def _selected(key: str, opts: dict[Any, str], default: Any = None) -> Any:
        val = src.get(key)
        return val if val in opts else default

    init_vsync = src.get("tested_v_sync_condition") or "OFF"
    init_vsync_prov = None if init_vsync == "OFF" else src.get("tested_v_sync_provider")
    raw_cap = _parse_num(src.get("tested_framerate_cap"))
    init_cap = int(raw_cap) if raw_cap is not None and raw_cap > 0 else None
    init_cap_prov = None if init_cap is None else src.get("tested_framerate_cap_provider")
    init_vrr = True if src.get("tested_vrr_condition") is None else bool(src["tested_vrr_condition"])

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
                disp_sel = ui.select(disp_opts, value=_selected("display_id", disp_opts, next(iter(disp_opts))), label="Display *").props("dense outlined")
                hz_in = ui.number("Refresh Rate (Hz) *", value=src.get("tested_refresh_rate_hz", 240), min=1, step=0.01).props("dense outlined")

                with ui.row().classes("w-full gap-2"):
                    res_w = ui.number("Res W", value=src.get("tested_resolution_w", 3840), min=1).props("dense outlined").classes("flex-1")
                    res_h = ui.number("Res H", value=src.get("tested_resolution_h", 2160), min=1).props("dense outlined").classes("flex-1")

                vsync_sel = ui.select(_VSYNC_CONDITIONS, value=init_vsync, label="V-Sync Condition *").props("dense outlined")
                vsync_prov = ui.select(_VSYNC_PROVIDERS, value=init_vsync_prov, label="V-Sync Provider").props("dense outlined")

                vrr_sel = ui.select(_VRR_OPTIONS, value=init_vrr, label="VRR *").props("dense outlined")
                lat_tech = ui.select(_LATENCY_TECHS, value=src.get("tested_latency_reduction_tech"), label="Latency Reduction Tech").props("dense outlined")

                cap_in = ui.number("Framerate Cap", value=init_cap, min=1, placeholder="Uncapped").props("dense outlined")
                cap_prov = ui.select(_CAP_PROVIDERS, value=init_cap_prov, label="Cap Provider").props("dense outlined")

                fg_sel = ui.select(fg_opts, value=_selected("frame_gen_config_id", fg_opts), label="Frame Gen Config").props("dense outlined").classes("col-span-2 font-mono")
                sys_sel = ui.select(sys_opts, value=_selected("system_profile_id", sys_opts), label="System Profile").props("dense outlined")
                os_sel = ui.select(os_opts, value=_selected("operating_system_id", os_opts), label="Operating System").props("dense outlined")
                periph_sel = ui.select(periph_opts, value=_selected("peripheral_id", periph_opts), label="Peripheral").props("dense outlined")
                status_sel = ui.select(_STATUS_OPTIONS, value=src.get("status", "PLANNED") if is_edit else "PLANNED", label="Status").props("dense outlined")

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

        vsync_sel.on_value_change(lambda _: sync_providers())
        cap_in.on_value_change(lambda _: sync_providers())
        sync_providers()

        def save() -> None:
            app_name = (app_in.value or "").strip()
            hz_val = _parse_num(hz_in.value)
            if not app_name or hz_val is None or hz_val <= 0 or not disp_sel.value:
                ui.notify("App, Display, and a positive Refresh Rate are required.", type="warning")
                return

            w_val, h_val = _parse_num(res_w.value), _parse_num(res_h.value)
            if (w_val is not None and w_val <= 0) or (h_val is not None and h_val <= 0):
                ui.notify("Resolution width and height must be positive numbers.", type="warning")
                return

            cap_num = _parse_num(cap_in.value)
            cap_val = int(cap_num) if cap_num is not None and cap_num > 0 else None

            payload = {
                "project_id": project_id,
                "display_id": disp_sel.value,
                "operating_system_id": os_sel.value,
                "system_profile_id": sys_sel.value,
                "peripheral_id": periph_sel.value,
                "frame_gen_config_id": fg_sel.value,
                "tested_app": app_name,
                "tested_resolution_w": int(w_val) if w_val is not None else None,
                "tested_resolution_h": int(h_val) if h_val is not None else None,
                "tested_refresh_rate_hz": hz_val,
                "tested_v_sync_condition": vsync_sel.value,
                "tested_v_sync_provider": None if vsync_sel.value == "OFF" else vsync_prov.value,
                "tested_vrr_condition": bool(vrr_sel.value),
                "tested_latency_reduction_tech": lat_tech.value,
                "tested_framerate_cap": cap_val,
                "tested_framerate_cap_provider": None if cap_val is None else cap_prov.value,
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
