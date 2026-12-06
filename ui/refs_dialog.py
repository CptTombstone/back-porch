from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

import services
from ui.helpers import parse_extra


def open_refs_dialog(on_changed: Callable[[], None]) -> None:
    """Open the tabbed Hardware & Configs management modal."""
    state: dict[str, Any] = {
        "tab": "fg",
        "editing_id": None,
        "cloning_item": None,
    }

    with ui.dialog() as dialog, ui.card().classes(
        "bg-slate-900 border border-slate-700 p-5 flex flex-col flex-nowrap gap-3"
    ).style("width: 1100px; max-width: 92vw; height: 82vh;"):
        with ui.row().classes("w-full items-center justify-between shrink-0"):
            ui.label("Hardware & Configs").classes("text-lg font-bold text-slate-100")
            ui.button(icon="close", on_click=dialog.close).props("flat round dense").classes("text-slate-400")

        tabs_config = [
            ("fg", "Frame Gen Configs"),
            ("display", "Displays"),
            ("system", "System Profiles"),
            ("os", "Operating Systems"),
            ("peripheral", "Peripherals"),
        ]

        @ui.refreshable
        def modal_content() -> None:
            ref_data = services.get_reference_data()

            def switch_tab(tab_id: str) -> None:
                state["tab"] = tab_id
                state["editing_id"] = None
                state["cloning_item"] = None
                modal_content.refresh()

            def get_source(collection_key: str) -> dict[str, Any] | None:
                if state["editing_id"] is not None:
                    return next((x for x in ref_data[collection_key] if x["id"] == state["editing_id"]), None)
                return state["cloning_item"]

            def handle_delete(table: str, item_id: int) -> None:
                try:
                    services.delete_reference_item(table, item_id)
                    if state["editing_id"] == item_id:
                        state["editing_id"] = None
                    ui.notify("Deleted", type="info")
                    modal_content.refresh()
                    on_changed()
                except Exception as exc:
                    ui.notify(f"Cannot delete: {exc}", type="negative")

            with ui.column().classes("w-full flex-nowrap gap-3").style("height: calc(82vh - 96px);"):
                # Tab Bar
                with ui.row().classes("w-full gap-1 border-b border-slate-800 pb-1 shrink-0"):
                    for tid, label in tabs_config:
                        active = state["tab"] == tid
                        cls = (
                            "text-xs font-medium bg-slate-800 text-emerald-300 border-b-2 border-emerald-400"
                            if active
                            else "text-xs text-slate-400 hover:text-slate-200"
                        )
                        ui.button(label, on_click=lambda t=tid: switch_tab(t)).props("flat dense no-caps").classes(cls)

                tab = state["tab"]
                if tab == "fg":
                    _render_fg_tab(ref_data, get_source, state, handle_delete, modal_content.refresh, on_changed)
                elif tab == "display":
                    _render_display_tab(ref_data, get_source, state, handle_delete, modal_content.refresh, on_changed)
                elif tab == "system":
                    _render_system_tab(ref_data, get_source, state, handle_delete, modal_content.refresh, on_changed)
                elif tab == "os":
                    _render_os_tab(ref_data, get_source, state, handle_delete, modal_content.refresh, on_changed)
                elif tab == "peripheral":
                    _render_peripheral_tab(ref_data, get_source, state, handle_delete, modal_content.refresh, on_changed)

        modal_content()

    dialog.open()


def _form_header(title: str, state: dict[str, Any], on_cancel: Callable[[], None]) -> None:
    with ui.row().classes("w-full items-center justify-between"):
        if state["editing_id"]:
            label = f"Editing {title} #{state['editing_id']}"
        elif state["cloning_item"]:
            label = f"New {title} (Copied from Row)"
        else:
            label = f"New {title}"
        ui.label(label).classes("text-xs font-semibold uppercase tracking-wider text-emerald-400")
        if state["editing_id"] or state["cloning_item"]:
            ui.button("Clear / Cancel", on_click=on_cancel).props("flat dense no-caps").classes("text-xs text-slate-400")


def _make_form_actions(
    ref_data: dict[str, list[dict[str, Any]]],
    collection_key: str,
    state: dict[str, Any],
    refresh_form: Callable[[], None],
) -> tuple[Callable[[], None], Callable[[int], None], Callable[[int], None]]:
    """Return (cancel_edit, start_edit, start_clone) callbacks that only refresh the form."""

    def cancel_edit() -> None:
        state["editing_id"] = None
        state["cloning_item"] = None
        refresh_form()

    def start_edit(item_id: int) -> None:
        state["cloning_item"] = None
        state["editing_id"] = item_id
        refresh_form()

    def start_clone(item_id: int) -> None:
        src = next((x for x in ref_data[collection_key] if x["id"] == item_id), None)
        if not src:
            return
        state["editing_id"] = None
        cloned = dict(src)
        cloned.pop("id", None)
        state["cloning_item"] = cloned
        refresh_form()

    return cancel_edit, start_edit, start_clone


# --- 1. Frame Gen Configs ---


def _render_fg_tab(
    ref_data: dict[str, list[dict[str, Any]]],
    get_source: Callable[[str], dict[str, Any] | None],
    state: dict[str, Any],
    on_delete: Callable[[str, int], None],
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    techs = ref_data["frame_gen_technologies"]
    tech_opts = {t["id"]: f"{t['name']} ({t['vendor']})" for t in techs}
    tech_names = {t["id"]: t["name"] for t in techs}

    @ui.refreshable
    def form_section() -> None:
        item = get_source("frame_gen_configs")
        extra = parse_extra(item.get("extra_params")) if item else {}
        default_tech = item["technology_id"] if item else (techs[0]["id"] if techs else None)
        default_mode = item["mode"] if item else "FIXED"

        with ui.card().classes("w-full bg-slate-950/60 border border-slate-800 p-4 gap-3 shrink-0"):
            _form_header("Frame Gen Config", state, cancel_edit)

            with ui.grid(columns=3).classes("w-full gap-2.5"):
                tech_sel = ui.select(tech_opts, value=default_tech, label="Technology").props("dense outlined")
                app_ver = ui.input("App Version", value=(item or {}).get("app_version") or "", placeholder="e.g. 3.2.2").props("dense outlined")
                model_ver = ui.input("Model Version", value=(item or {}).get("model_version") or "", placeholder="e.g. 3.1").props("dense outlined")
                preset = ui.input("Quality Preset", value=(item or {}).get("quality_preset") or "", placeholder="e.g. Performance").props("dense outlined")
                mode_sel = ui.select(["FIXED", "ADAPTIVE", "DYNAMIC"], value=default_mode, label="Mode").props("dense outlined")
                mult_in = ui.number("Multiplier", value=(item or {}).get("multiplier"), min=0.5, step=0.5, placeholder="e.g. 2").props("dense outlined")
                target_in = ui.number("Target FPS", value=(item or {}).get("target_fps"), min=1, placeholder="e.g. 144").props("dense outlined")

            with ui.grid(columns=3).classes("w-full gap-2.5 bg-slate-900/60 border border-slate-800 rounded p-2.5") as lsfg_box:
                api_sel = ui.select({"": "None", "DXGI": "DXGI", "WGC": "WGC"}, value=extra.get("capture_api") or "", label="Capture API").props("dense outlined")
                qt_sel = ui.select({"": "None", 0: "0", 1: "1", 2: "2"}, value=extra.get("queue_target") if extra.get("queue_target") is not None else "", label="Queue Target").props("dense outlined")
                flow_in = ui.number("Flow Scale (%)", value=extra.get("flow_scale"), min=25, max=100, placeholder="e.g. 100").props("dense outlined")

            def sync_visibility() -> None:
                mult_in.set_visibility(mode_sel.value == "FIXED")
                target_in.set_visibility(mode_sel.value == "ADAPTIVE")
                lsfg_box.set_visibility(tech_names.get(tech_sel.value) == "LSFG")

            tech_sel.on_value_change(lambda _: sync_visibility())
            mode_sel.on_value_change(lambda _: sync_visibility())
            sync_visibility()

            def save() -> None:
                if not tech_sel.value:
                    ui.notify("Select a technology", type="warning")
                    return
                if mode_sel.value == "FIXED" and mult_in.value is not None and float(mult_in.value) <= 0:
                    ui.notify("Multiplier must be positive", type="warning")
                    return
                if mode_sel.value == "ADAPTIVE" and target_in.value is not None and float(target_in.value) <= 0:
                    ui.notify("Target FPS must be positive", type="warning")
                    return

                extra_params = None
                if tech_names.get(tech_sel.value) == "LSFG":
                    ep: dict[str, Any] = {}
                    if api_sel.value:
                        ep["capture_api"] = api_sel.value
                    if qt_sel.value not in ("", None):
                        ep["queue_target"] = int(qt_sel.value)
                    if flow_in.value is not None:
                        ep["flow_scale"] = int(flow_in.value)
                    if ep:
                        extra_params = ep

                try:
                    services.save_fg_config(
                        {
                            "technology_id": tech_sel.value,
                            "app_version": (app_ver.value or "").strip() or None,
                            "model_version": (model_ver.value or "").strip() or None,
                            "quality_preset": (preset.value or "").strip() or None,
                            "mode": mode_sel.value,
                            "multiplier": mult_in.value if mode_sel.value == "FIXED" else None,
                            "target_fps": int(target_in.value) if (mode_sel.value == "ADAPTIVE" and target_in.value is not None) else None,
                            "extra_params": extra_params,
                        },
                        item_id=state["editing_id"],
                    )
                    state["editing_id"] = None
                    state["cloning_item"] = None
                    ui.notify("Saved Frame Gen Config", type="positive")
                    refresh_modal()
                    on_changed()
                except Exception as exc:
                    ui.notify(f"Save failed: {exc}", type="negative")

            ui.button("Update FG Config" if state["editing_id"] else "Add FG Config", on_click=save).props("no-caps").classes(
                "bg-emerald-600 text-white text-xs w-fit"
            )

    cancel_edit, start_edit, start_clone = _make_form_actions(ref_data, "frame_gen_configs", state, form_section.refresh)
    form_section()

    # List Table (stays mounted so scroll position is preserved)
    with ui.element("div").classes("w-full flex-1 min-h-0 border border-slate-800 rounded-lg overflow-y-auto"):
        with ui.row().classes("w-full bg-slate-800 text-slate-400 text-xs uppercase px-3 py-2 font-semibold sticky top-0 z-10"):
            ui.label("Tech").classes("w-24")
            ui.label("App / Model").classes("w-28")
            ui.label("Preset").classes("w-28")
            ui.label("Mode / Factor").classes("w-28")
            ui.label("Extra Params").classes("flex-1")
            ui.label("Actions").classes("w-28 text-right")

        for c in ref_data["frame_gen_configs"]:
            ex = parse_extra(c.get("extra_params"))
            ex_text = ", ".join(f"{k}: {v}" for k, v in ex.items()) or "—"
            factor = (
                f"X{float(c['multiplier']):g}" if c["mode"] == "FIXED" and c.get("multiplier")
                else f"Target {c['target_fps']}" if c["mode"] == "ADAPTIVE" and c.get("target_fps")
                else c["mode"]
            )
            ver = " / ".join(p for p in (c.get("app_version"), c.get("model_version")) if p) or "—"

            with ui.row().classes("w-full items-center text-xs px-3 py-2 border-t border-slate-800 cursor-pointer hover:bg-slate-800/50").on(
                "click", lambda _e, cid=c["id"]: start_clone(cid)
            ).tooltip("Click row to copy into form"):
                ui.label(c["technology_name"]).classes("w-24 font-medium text-slate-200")
                ui.label(ver).classes("w-28 text-slate-300")
                ui.label(c.get("quality_preset") or "—").classes("w-28 text-slate-300")
                ui.label(factor).classes("w-28 font-mono text-emerald-300")
                ui.label(ex_text).classes("flex-1 font-mono text-slate-400 truncate")
                with ui.row().classes("w-28 justify-end gap-2").on("click.stop", lambda: None):
                    ui.button("Edit", on_click=lambda cid=c["id"]: start_edit(cid)).props("flat dense no-caps").classes("text-xs text-sky-400")
                    ui.button("Delete", on_click=lambda cid=c["id"]: on_delete("frame_gen_config", cid)).props("flat dense no-caps").classes("text-xs text-rose-400")


# --- 2. Displays ---


def _render_display_tab(
    ref_data: dict[str, list[dict[str, Any]]],
    get_source: Callable[[str], dict[str, Any] | None],
    state: dict[str, Any],
    on_delete: Callable[[str, int], None],
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    @ui.refreshable
    def form_section() -> None:
        item = get_source("displays")
        with ui.card().classes("w-full bg-slate-950/60 border border-slate-800 p-4 gap-3 shrink-0"):
            _form_header("Display", state, cancel_edit)
            with ui.grid(columns=4).classes("w-full gap-2.5"):
                model_in = ui.input("Model *", value=(item or {}).get("model") or "").props("dense outlined").classes("col-span-2")
                panel_sel = ui.select(["OLED", "LCD", "LCD-with-FALD", "CRT"], value=(item or {}).get("display_panel_type") or "OLED", label="Panel").props("dense outlined")
                hz_in = ui.number("Max Hz *", value=(item or {}).get("max_refresh_rate"), min=1, step=0.01).props("dense outlined")
                w_in = ui.number("Max Width *", value=(item or {}).get("max_resolution_w"), min=1).props("dense outlined")
                h_in = ui.number("Max Height *", value=(item or {}).get("max_resolution_h"), min=1).props("dense outlined")
                vrr_sel = ui.select(["G-sync-compatible/Freesync", "G-sync-Module", "No-VRR"], value=(item or {}).get("vrr_type") or "G-sync-compatible/Freesync", label="VRR Type").props("dense outlined")
                vrr_min_in = ui.number("VRR Min Hz", value=(item or {}).get("vrr_min_hz"), min=1, step=1, placeholder="Optional").props("dense outlined")

            def save() -> None:
                model_val = (model_in.value or "").strip()
                if not model_val or hz_in.value is None or w_in.value is None or h_in.value is None:
                    ui.notify("Fill in all required display fields", type="warning")
                    return
                if float(hz_in.value) <= 0 or float(w_in.value) <= 0 or float(h_in.value) <= 0:
                    ui.notify("Refresh rate and resolution must be positive", type="warning")
                    return
                if vrr_min_in.value is not None and float(vrr_min_in.value) <= 0:
                    ui.notify("VRR Min Hz must be positive", type="warning")
                    return

                try:
                    services.save_display(
                        {
                            "model": model_val,
                            "display_panel_type": panel_sel.value,
                            "max_refresh_rate": float(hz_in.value),
                            "max_resolution_w": int(w_in.value),
                            "max_resolution_h": int(h_in.value),
                            "vrr_type": vrr_sel.value,
                            "vrr_min_hz": float(vrr_min_in.value) if vrr_min_in.value is not None else None,
                        },
                        item_id=state["editing_id"],
                    )
                    state["editing_id"] = None
                    state["cloning_item"] = None
                    ui.notify("Saved Display", type="positive")
                    refresh_modal()
                    on_changed()
                except Exception as exc:
                    ui.notify(f"Save failed: {exc}", type="negative")

            ui.button("Update Display" if state["editing_id"] else "Add Display", on_click=save).props("no-caps").classes(
                "bg-emerald-600 text-white text-xs w-fit"
            )

    cancel_edit, start_edit, start_clone = _make_form_actions(ref_data, "displays", state, form_section.refresh)
    form_section()

    with ui.element("div").classes("w-full flex-1 min-h-0 border border-slate-800 rounded-lg overflow-y-auto"):
        with ui.row().classes("w-full bg-slate-800 text-slate-400 text-xs uppercase px-3 py-2 font-semibold sticky top-0 z-10"):
            ui.label("Model").classes("flex-1")
            ui.label("Panel").classes("w-28")
            ui.label("Resolution").classes("w-28")
            ui.label("Max Hz").classes("w-20")
            ui.label("VRR").classes("w-48")
            ui.label("Actions").classes("w-28 text-right")

        for d in ref_data["displays"]:
            vrr_text = (
                f"{d['vrr_type']} ({d['vrr_min_hz']:g}+ Hz)"
                if d.get("vrr_min_hz") is not None
                else d["vrr_type"]
            )
            with ui.row().classes("w-full items-center text-xs px-3 py-2 border-t border-slate-800 cursor-pointer hover:bg-slate-800/50").on(
                "click", lambda _e, did=d["id"]: start_clone(did)
            ):
                ui.label(d["model"]).classes("flex-1 font-medium text-slate-200")
                ui.label(d["display_panel_type"]).classes("w-28")
                ui.label(f"{d['max_resolution_w']}x{d['max_resolution_h']}").classes("w-28 font-mono")
                ui.label(f"{d['max_refresh_rate']:g}").classes("w-20 font-mono")
                ui.label(vrr_text).classes("w-48 text-slate-400 truncate")
                with ui.row().classes("w-28 justify-end gap-2").on("click.stop", lambda: None):
                    ui.button("Edit", on_click=lambda did=d["id"]: start_edit(did)).props("flat dense no-caps").classes("text-xs text-sky-400")
                    ui.button("Delete", on_click=lambda did=d["id"]: on_delete("display", did)).props("flat dense no-caps").classes("text-xs text-rose-400")


# --- 3. System Profiles ---


def _render_system_tab(
    ref_data: dict[str, list[dict[str, Any]]],
    get_source: Callable[[str], dict[str, Any] | None],
    state: dict[str, Any],
    on_delete: Callable[[str, int], None],
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    @ui.refreshable
    def form_section() -> None:
        item = get_source("system_profiles")
        with ui.card().classes("w-full bg-slate-950/60 border border-slate-800 p-4 gap-3 shrink-0"):
            _form_header("System Profile", state, cancel_edit)
            with ui.grid(columns=3).classes("w-full gap-2.5"):
                cpu_in = ui.input("CPU *", value=(item or {}).get("cpu") or "").props("dense outlined")
                gpu_in = ui.input("GPU *", value=(item or {}).get("gpu") or "").props("dense outlined")
                drv_in = ui.input("GPU Driver *", value=(item or {}).get("gpu_driver") or "").props("dense outlined")

            def save() -> None:
                cpu_val = (cpu_in.value or "").strip()
                gpu_val = (gpu_in.value or "").strip()
                drv_val = (drv_in.value or "").strip()
                if not cpu_val or not gpu_val or not drv_val:
                    ui.notify("Fill in CPU, GPU, and Driver", type="warning")
                    return
                try:
                    services.save_system_profile(
                        {"cpu": cpu_val, "gpu": gpu_val, "gpu_driver": drv_val},
                        item_id=state["editing_id"],
                    )
                    state["editing_id"] = None
                    state["cloning_item"] = None
                    ui.notify("Saved System Profile", type="positive")
                    refresh_modal()
                    on_changed()
                except Exception as exc:
                    ui.notify(f"Save failed: {exc}", type="negative")

            ui.button("Update Profile" if state["editing_id"] else "Add Profile", on_click=save).props("no-caps").classes(
                "bg-emerald-600 text-white text-xs w-fit"
            )

    cancel_edit, start_edit, start_clone = _make_form_actions(ref_data, "system_profiles", state, form_section.refresh)
    form_section()

    with ui.element("div").classes("w-full flex-1 min-h-0 border border-slate-800 rounded-lg overflow-y-auto"):
        with ui.row().classes("w-full bg-slate-800 text-slate-400 text-xs uppercase px-3 py-2 font-semibold sticky top-0 z-10"):
            ui.label("CPU").classes("flex-1")
            ui.label("GPU").classes("flex-1")
            ui.label("Driver").classes("w-36")
            ui.label("Actions").classes("w-28 text-right")

        for s in ref_data["system_profiles"]:
            with ui.row().classes("w-full items-center text-xs px-3 py-2 border-t border-slate-800 cursor-pointer hover:bg-slate-800/50").on(
                "click", lambda _e, sid=s["id"]: start_clone(sid)
            ):
                ui.label(s["cpu"]).classes("flex-1")
                ui.label(s["gpu"]).classes("flex-1 font-medium text-slate-200")
                ui.label(s["gpu_driver"]).classes("w-36 font-mono text-slate-400")
                with ui.row().classes("w-28 justify-end gap-2").on("click.stop", lambda: None):
                    ui.button("Edit", on_click=lambda sid=s["id"]: start_edit(sid)).props("flat dense no-caps").classes("text-xs text-sky-400")
                    ui.button("Delete", on_click=lambda sid=s["id"]: on_delete("system_profile", sid)).props("flat dense no-caps").classes("text-xs text-rose-400")


# --- 4. Operating Systems ---


def _render_os_tab(
    ref_data: dict[str, list[dict[str, Any]]],
    get_source: Callable[[str], dict[str, Any] | None],
    state: dict[str, Any],
    on_delete: Callable[[str, int], None],
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    @ui.refreshable
    def form_section() -> None:
        item = get_source("operating_systems")
        with ui.card().classes("w-full bg-slate-950/60 border border-slate-800 p-4 gap-3 shrink-0"):
            _form_header("Operating System", state, cancel_edit)
            with ui.grid(columns=3).classes("w-full gap-2.5"):
                type_sel = ui.select(["Windows", "Linux", "Mac"], value=(item or {}).get("type") or "Windows", label="Type").props("dense outlined")
                distro_in = ui.input("Distro (optional)", value=(item or {}).get("distro") or "").props("dense outlined")
                ver_in = ui.input("Version *", value=(item or {}).get("version") or "").props("dense outlined")

            def save() -> None:
                ver_val = (ver_in.value or "").strip()
                if not ver_val:
                    ui.notify("Enter OS version", type="warning")
                    return
                try:
                    services.save_operating_system(
                        {"type": type_sel.value, "distro": (distro_in.value or "").strip() or None, "version": ver_val},
                        item_id=state["editing_id"],
                    )
                    state["editing_id"] = None
                    state["cloning_item"] = None
                    ui.notify("Saved OS", type="positive")
                    refresh_modal()
                    on_changed()
                except Exception as exc:
                    ui.notify(f"Save failed: {exc}", type="negative")

            ui.button("Update OS" if state["editing_id"] else "Add OS", on_click=save).props("no-caps").classes(
                "bg-emerald-600 text-white text-xs w-fit"
            )

    cancel_edit, start_edit, start_clone = _make_form_actions(ref_data, "operating_systems", state, form_section.refresh)
    form_section()

    with ui.element("div").classes("w-full flex-1 min-h-0 border border-slate-800 rounded-lg overflow-y-auto"):
        with ui.row().classes("w-full bg-slate-800 text-slate-400 text-xs uppercase px-3 py-2 font-semibold sticky top-0 z-10"):
            ui.label("Type").classes("w-28")
            ui.label("Distro").classes("flex-1")
            ui.label("Version").classes("flex-1")
            ui.label("Actions").classes("w-28 text-right")

        for o in ref_data["operating_systems"]:
            with ui.row().classes("w-full items-center text-xs px-3 py-2 border-t border-slate-800 cursor-pointer hover:bg-slate-800/50").on(
                "click", lambda _e, oid=o["id"]: start_clone(oid)
            ):
                ui.label(o["type"]).classes("w-28 font-medium text-slate-200")
                ui.label(o.get("distro") or "—").classes("flex-1")
                ui.label(o["version"]).classes("flex-1 font-mono text-slate-400")
                with ui.row().classes("w-28 justify-end gap-2").on("click.stop", lambda: None):
                    ui.button("Edit", on_click=lambda oid=o["id"]: start_edit(oid)).props("flat dense no-caps").classes("text-xs text-sky-400")
                    ui.button("Delete", on_click=lambda oid=o["id"]: on_delete("operating_system", oid)).props("flat dense no-caps").classes("text-xs text-rose-400")


# --- 5. Peripherals ---


def _render_peripheral_tab(
    ref_data: dict[str, list[dict[str, Any]]],
    get_source: Callable[[str], dict[str, Any] | None],
    state: dict[str, Any],
    on_delete: Callable[[str, int], None],
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    @ui.refreshable
    def form_section() -> None:
        item = get_source("peripherals")
        with ui.card().classes("w-full bg-slate-950/60 border border-slate-800 p-4 gap-3 shrink-0"):
            _form_header("Peripheral", state, cancel_edit)
            with ui.grid(columns=4).classes("w-full gap-2.5"):
                model_in = ui.input("Model *", value=(item or {}).get("model") or "").props("dense outlined")
                type_sel = ui.select(["MOUSE", "KEYBOARD", "CONTROLLER"], value=(item or {}).get("type") or "MOUSE", label="Type").props("dense outlined")
                conn_sel = ui.select(["WIRED", "RADIO", "BLUETOOTH"], value=(item or {}).get("connection_method") or "WIRED", label="Connection").props("dense outlined")
                poll_in = ui.number("Polling (Hz)", value=(item or {}).get("polling_rate_hz"), min=1).props("dense outlined")

            def save() -> None:
                model_val = (model_in.value or "").strip()
                if not model_val:
                    ui.notify("Enter peripheral model", type="warning")
                    return
                if poll_in.value is not None and float(poll_in.value) <= 0:
                    ui.notify("Polling rate must be positive", type="warning")
                    return
                try:
                    services.save_peripheral(
                        {
                            "model": model_val,
                            "type": type_sel.value,
                            "connection_method": conn_sel.value,
                            "polling_rate_hz": int(poll_in.value) if poll_in.value is not None else None,
                        },
                        item_id=state["editing_id"],
                    )
                    state["editing_id"] = None
                    state["cloning_item"] = None
                    ui.notify("Saved Peripheral", type="positive")
                    refresh_modal()
                    on_changed()
                except Exception as exc:
                    ui.notify(f"Save failed: {exc}", type="negative")

            ui.button("Update Peripheral" if state["editing_id"] else "Add Peripheral", on_click=save).props("no-caps").classes(
                "bg-emerald-600 text-white text-xs w-fit"
            )

    cancel_edit, start_edit, start_clone = _make_form_actions(ref_data, "peripherals", state, form_section.refresh)
    form_section()

    with ui.element("div").classes("w-full flex-1 min-h-0 border border-slate-800 rounded-lg overflow-y-auto"):
        with ui.row().classes("w-full bg-slate-800 text-slate-400 text-xs uppercase px-3 py-2 font-semibold sticky top-0 z-10"):
            ui.label("Model").classes("flex-1")
            ui.label("Type").classes("w-28")
            ui.label("Connection").classes("w-28")
            ui.label("Polling").classes("w-24")
            ui.label("Actions").classes("w-28 text-right")

        for p in ref_data["peripherals"]:
            with ui.row().classes("w-full items-center text-xs px-3 py-2 border-t border-slate-800 cursor-pointer hover:bg-slate-800/50").on(
                "click", lambda _e, pid=p["id"]: start_clone(pid)
            ):
                ui.label(p["model"]).classes("flex-1 font-medium text-slate-200")
                ui.label(p["type"]).classes("w-28")
                ui.label(p["connection_method"]).classes("w-28")
                ui.label(f"{p['polling_rate_hz']} Hz" if p.get("polling_rate_hz") else "—").classes("w-24 font-mono text-slate-400")
                with ui.row().classes("w-28 justify-end gap-2").on("click.stop", lambda: None):
                    ui.button("Edit", on_click=lambda pid=p["id"]: start_edit(pid)).props("flat dense no-caps").classes("text-xs text-sky-400")
                    ui.button("Delete", on_click=lambda pid=p["id"]: on_delete("peripheral", pid)).props("flat dense no-caps").classes("text-xs text-rose-400")
