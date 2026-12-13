from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable

from nicegui import ui

import services
from ui.helpers import fg_factor_label, is_warp_tech, parse_extra


_TABS_CONFIG = [
    ("app", "Applications"),
    ("tech", "Pipeline Tech Configs"),
    ("display", "Displays"),
    ("system", "System Profiles"),
    ("os", "Operating Systems"),
    ("peripheral", "Peripherals"),
]

_TECH_MODES = ["ON", "BOOST", "FIXED", "ADAPTIVE", "DYNAMIC", "WARP_ONLY", "WARP_EXTRA_FRAMES", "CUSTOM"]


@dataclass(frozen=True)
class FieldSpec:
    key: str
    label: str
    kind: str = "text"  # 'text' | 'number' | 'select' | 'json'
    required: bool = False
    default: Any = ""
    placeholder: str = ""
    options: list[str] | None = None
    classes: str = ""
    num_type: type = float  # float | int
    min_val: float | None = None
    step: float | None = None
    positive: bool = False


@dataclass(frozen=True)
class RefTabSpec:
    collection_key: str
    table_name: str
    form_title: str
    entity_label: str
    grid_cols: int
    fields: tuple[FieldSpec, ...]
    save_fn: Callable[..., int]
    columns: tuple[tuple[str, str, Callable[[dict[str, Any]], str], str], ...]


_GENERIC_TAB_SPECS: dict[str, RefTabSpec] = {
    "app": RefTabSpec(
        collection_key="applications",
        table_name="application",
        form_title="Application Profile",
        entity_label="Application",
        grid_cols=4,
        fields=(
            FieldSpec("title", "Title *", required=True, placeholder="e.g. Cyberpunk 2077"),
            FieldSpec("executable_name", "Executable (optional)", placeholder="e.g. Cyberpunk2077.exe"),
            FieldSpec("version", "Version (optional)", placeholder="e.g. 2.21"),
            FieldSpec("preset_name", "Preset Name (optional)", placeholder="e.g. RT Overdrive"),
            FieldSpec(
                "settings_json",
                "Settings JSON (optional)",
                kind="json",
                placeholder='e.g. {"path_tracing": true, "upscaler": "DLSS Quality"}',
                classes="col-span-4 font-mono",
            ),
        ),
        save_fn=services.save_application,
        columns=(
            ("Title", "w-48", lambda a: a["title"], "font-medium text-slate-200 truncate"),
            ("Preset", "w-32", lambda a: a.get("preset_name") or "—", "text-emerald-300 truncate"),
            ("Version", "w-24", lambda a: a.get("version") or "—", "font-mono text-slate-400"),
            ("Executable", "w-40", lambda a: a.get("executable_name") or "—", "font-mono text-slate-400 truncate"),
            ("Settings JSON", "flex-1", lambda a: a.get("settings_json") or "—", "font-mono text-slate-400 truncate"),
        ),
    ),
    "display": RefTabSpec(
        collection_key="displays",
        table_name="display",
        form_title="Display",
        entity_label="Display",
        grid_cols=4,
        fields=(
            FieldSpec("model", "Model *", required=True, classes="col-span-2"),
            FieldSpec("display_panel_type", "Panel", kind="select", options=["OLED", "LCD", "LCD-with-FALD", "CRT"], default="OLED"),
            FieldSpec("max_refresh_rate", "Max Hz *", kind="number", required=True, positive=True, min_val=1, step=0.01, num_type=float),
            FieldSpec("max_resolution_w", "Max Width *", kind="number", required=True, positive=True, min_val=1, num_type=int),
            FieldSpec("max_resolution_h", "Max Height *", kind="number", required=True, positive=True, min_val=1, num_type=int),
            FieldSpec("vrr_type", "VRR Type", kind="select", options=["G-sync-compatible/Freesync", "G-sync-Module", "No-VRR"], default="G-sync-compatible/Freesync"),
            FieldSpec("vrr_min_hz", "VRR Min Hz", kind="number", positive=True, min_val=1, step=1, placeholder="Optional", num_type=float),
        ),
        save_fn=services.save_display,
        columns=(
            ("Model", "flex-1", lambda d: d["model"], "font-medium text-slate-200"),
            ("Panel", "w-28", lambda d: d["display_panel_type"], ""),
            ("Resolution", "w-28", lambda d: f"{d['max_resolution_w']}x{d['max_resolution_h']}", "font-mono"),
            ("Max Hz", "w-20", lambda d: f"{d['max_refresh_rate']:g}", "font-mono"),
            ("VRR", "w-48", lambda d: f"{d['vrr_type']} ({d['vrr_min_hz']:g}+ Hz)" if d.get("vrr_min_hz") is not None else d["vrr_type"], "text-slate-400 truncate"),
        ),
    ),
    "system": RefTabSpec(
        collection_key="system_profiles",
        table_name="system_profile",
        form_title="System Profile",
        entity_label="System Profile",
        grid_cols=3,
        fields=(
            FieldSpec("cpu", "CPU *", required=True),
            FieldSpec("gpu", "GPU *", required=True),
            FieldSpec("gpu_driver", "GPU Driver *", required=True),
        ),
        save_fn=services.save_system_profile,
        columns=(
            ("CPU", "flex-1", lambda s: s["cpu"], ""),
            ("GPU", "flex-1", lambda s: s["gpu"], "font-medium text-slate-200"),
            ("Driver", "w-36", lambda s: s["gpu_driver"], "font-mono text-slate-400"),
        ),
    ),
    "os": RefTabSpec(
        collection_key="operating_systems",
        table_name="operating_system",
        form_title="Operating System",
        entity_label="OS",
        grid_cols=3,
        fields=(
            FieldSpec("type", "Type", kind="select", options=["Windows", "Linux", "Mac"], default="Windows"),
            FieldSpec("distro", "Distro (optional)"),
            FieldSpec("version", "Version *", required=True),
        ),
        save_fn=services.save_operating_system,
        columns=(
            ("Type", "w-28", lambda o: o["type"], "font-medium text-slate-200"),
            ("Distro", "flex-1", lambda o: o.get("distro") or "—", ""),
            ("Version", "flex-1", lambda o: o["version"], "font-mono text-slate-400"),
        ),
    ),
    "peripheral": RefTabSpec(
        collection_key="peripherals",
        table_name="peripheral",
        form_title="Peripheral",
        entity_label="Peripheral",
        grid_cols=4,
        fields=(
            FieldSpec("model", "Model *", required=True),
            FieldSpec("type", "Type", kind="select", options=["MOUSE", "KEYBOARD", "CONTROLLER"], default="MOUSE"),
            FieldSpec("connection_method", "Connection", kind="select", options=["WIRED", "RADIO", "BLUETOOTH"], default="WIRED"),
            FieldSpec("polling_rate_hz", "Polling (Hz)", kind="number", positive=True, min_val=1, num_type=int),
        ),
        save_fn=services.save_peripheral,
        columns=(
            ("Model", "flex-1", lambda p: p["model"], "font-medium text-slate-200"),
            ("Type", "w-28", lambda p: p["type"], ""),
            ("Connection", "w-28", lambda p: p["connection_method"], ""),
            ("Polling", "w-24", lambda p: f"{p['polling_rate_hz']} Hz" if p.get("polling_rate_hz") else "—", "font-mono text-slate-400"),
        ),
    ),
}


def open_refs_dialog(on_changed: Callable[[], None], initial_tab: str = "app") -> None:
    """Open the tabbed Hardware, Applications & Pipeline Tech Configs modal."""
    state: dict[str, Any] = {"tab": initial_tab, "editing_id": None, "cloning_item": None}

    with ui.dialog() as dialog, ui.card().classes(
        "bg-slate-900 border border-slate-700 p-5 flex flex-col flex-nowrap gap-3"
    ).style("width: 1140px; max-width: 94vw; height: 84vh;"):
        with ui.row().classes("w-full items-center justify-between shrink-0"):
            ui.label("Hardware, Apps & Pipeline Tech").classes("text-lg font-bold text-slate-100")
            ui.button(icon="close", on_click=dialog.close).props("flat round dense").classes("text-slate-400")

        @ui.refreshable
        def modal_content() -> None:
            ref_data = services.get_reference_data()

            def switch_tab(tab_id: str) -> None:
                state.update(tab=tab_id, editing_id=None, cloning_item=None)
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
                    ui.notify(f"Cannot delete (likely referenced by a test case): {exc}", type="negative")

            with ui.column().classes("w-full flex-nowrap gap-3").style("height: calc(84vh - 96px);"):
                with ui.row().classes("w-full gap-1 border-b border-slate-800 pb-1 shrink-0 flex-wrap"):
                    for tid, label in _TABS_CONFIG:
                        cls = (
                            "text-xs font-medium bg-slate-800 text-emerald-300 border-b-2 border-emerald-400"
                            if state["tab"] == tid
                            else "text-xs text-slate-400 hover:text-slate-200"
                        )
                        ui.button(label, on_click=lambda t=tid: switch_tab(t)).props("flat dense no-caps").classes(cls)

                if state["tab"] == "tech":
                    _render_tech_tab(ref_data, get_source, state, handle_delete, modal_content.refresh, on_changed)
                else:
                    _render_generic_ref_tab(
                        _GENERIC_TAB_SPECS[state["tab"]],
                        ref_data,
                        get_source,
                        state,
                        handle_delete,
                        modal_content.refresh,
                        on_changed,
                    )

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
        state["cloning_item"] = {k: v for k, v in src.items() if k != "id"}
        refresh_form()

    return cancel_edit, start_edit, start_clone


def _run_save(
    save_fn: Callable[[], Any],
    state: dict[str, Any],
    label: str,
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    try:
        save_fn()
        state["editing_id"] = None
        state["cloning_item"] = None
        ui.notify(f"Saved {label}", type="positive")
        refresh_modal()
        on_changed()
    except Exception as exc:
        ui.notify(f"Save failed: {exc}", type="negative")


def _render_ref_table(
    columns: tuple[tuple[str, str, Callable[[dict[str, Any]], str], str], ...] | list[tuple[str, str, Callable[[dict[str, Any]], str], str]],
    items: list[dict[str, Any]],
    table_name: str,
    on_clone: Callable[[int], None],
    on_edit: Callable[[int], None],
    on_delete: Callable[[str, int], None],
    row_tooltip: str | None = "Click row to copy into form",
) -> None:
    with ui.element("div").classes("w-full flex-1 min-h-0 border border-slate-800 rounded-lg overflow-y-auto"):
        with ui.row().classes("w-full bg-slate-800 text-slate-400 text-xs uppercase px-3 py-2 font-semibold sticky top-0 z-10"):
            for header, width_cls, _, _ in columns:
                ui.label(header).classes(width_cls)
            ui.label("Actions").classes("w-28 text-right")

        for item in items:
            iid = item["id"]
            row = ui.row().classes(
                "w-full items-center text-xs px-3 py-2 border-t border-slate-800 cursor-pointer hover:bg-slate-800/50"
            ).on("click", lambda _e, xid=iid: on_clone(xid))
            if row_tooltip:
                row.tooltip(row_tooltip)
            with row:
                for _, width_cls, getter, extra_cls in columns:
                    ui.label(getter(item)).classes(f"{width_cls} {extra_cls}".strip())
                with ui.row().classes("w-28 justify-end gap-2").on("click.stop", lambda: None):
                    ui.button("Edit", on_click=lambda xid=iid: on_edit(xid)).props("flat dense no-caps").classes(
                        "text-xs text-sky-400"
                    )
                    ui.button("Delete", on_click=lambda xid=iid: on_delete(table_name, xid)).props(
                        "flat dense no-caps"
                    ).classes("text-xs text-rose-400")


def _parse_json_object(raw: str, label: str) -> tuple[bool, dict[str, Any] | None]:
    if not raw:
        return True, None
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            ui.notify(f"{label} must be a JSON object {{...}}", type="warning")
            return False, None
        return True, parsed
    except json.JSONDecodeError as exc:
        ui.notify(f"Invalid {label}: {exc}", type="warning")
        return False, None


# --- Generic Declarative Reference Tab (Applications, Displays, Systems, OS, Peripherals) ---


def _render_generic_ref_tab(
    spec: RefTabSpec,
    ref_data: dict[str, list[dict[str, Any]]],
    get_source: Callable[[str], dict[str, Any] | None],
    state: dict[str, Any],
    on_delete: Callable[[str, int], None],
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    @ui.refreshable
    def form_section() -> None:
        item = get_source(spec.collection_key) or {}
        controls: dict[str, Any] = {}

        with ui.card().classes("w-full bg-slate-950/60 border border-slate-800 p-4 gap-3 shrink-0"):
            _form_header(spec.form_title, state, cancel_edit)
            with ui.grid(columns=spec.grid_cols).classes("w-full gap-2.5"):
                for f in spec.fields:
                    val = item.get(f.key)
                    if f.kind == "select":
                        ctrl = ui.select(f.options or [], value=val or f.default, label=f.label).props("dense outlined")
                    elif f.kind == "number":
                        kw: dict[str, Any] = {"value": val}
                        if f.min_val is not None:
                            kw["min"] = f.min_val
                        if f.step is not None:
                            kw["step"] = f.step
                        if f.placeholder:
                            kw["placeholder"] = f.placeholder
                        ctrl = ui.number(f.label, **kw).props("dense outlined")
                    else:
                        ctrl = ui.input(f.label, value=val or "", placeholder=f.placeholder).props("dense outlined")
                    if f.classes:
                        ctrl.classes(f.classes)
                    controls[f.key] = ctrl

            def save() -> None:
                payload: dict[str, Any] = {}
                for f in spec.fields:
                    raw = controls[f.key].value
                    if f.kind == "select":
                        payload[f.key] = raw
                    elif f.kind == "number":
                        if raw is None or raw == "":
                            if f.required:
                                ui.notify(f"Fill in {f.label.rstrip(' *')}", type="warning")
                                return
                            payload[f.key] = None
                        else:
                            num = float(raw)
                            if f.positive and num <= 0:
                                ui.notify(f"{f.label.rstrip(' *')} must be positive", type="warning")
                                return
                            payload[f.key] = f.num_type(num)
                    elif f.kind == "json":
                        s_val = (raw or "").strip()
                        ok, _ = _parse_json_object(s_val, f.label.replace(" (optional)", ""))
                        if not ok:
                            return
                        payload[f.key] = s_val or None
                    else:
                        s_val = (raw or "").strip()
                        if f.required and not s_val:
                            ui.notify(f"Fill in {f.label.rstrip(' *')}", type="warning")
                            return
                        payload[f.key] = s_val or None

                _run_save(
                    lambda: spec.save_fn(payload, item_id=state["editing_id"]),
                    state,
                    spec.entity_label,
                    refresh_modal,
                    on_changed,
                )

            btn_lbl = f"Update {spec.entity_label}" if state["editing_id"] else f"Add {spec.entity_label}"
            ui.button(btn_lbl, on_click=save).props("no-caps").classes("bg-emerald-600 text-white text-xs w-fit")

    cancel_edit, start_edit, start_clone = _make_form_actions(ref_data, spec.collection_key, state, form_section.refresh)
    form_section()
    _render_ref_table(
        columns=spec.columns,
        items=ref_data[spec.collection_key],
        table_name=spec.table_name,
        on_clone=start_clone,
        on_edit=start_edit,
        on_delete=on_delete,
    )


# --- Custom Tab: Pipeline Tech Configs (Latency Reduction + Frame Gen + Reflex 2 Frame Warp) ---


def _render_tech_tab(
    ref_data: dict[str, list[dict[str, Any]]],
    get_source: Callable[[str], dict[str, Any] | None],
    state: dict[str, Any],
    on_delete: Callable[[str, int], None],
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    techs = ref_data["pipeline_technologies"]
    tech_by_id = {t["id"]: t for t in techs}
    tech_opts = {t["id"]: f"{t['name']} ({t['vendor']} · {t['integration_layer']})" for t in techs}

    @ui.refreshable
    def form_section() -> None:
        item = get_source("pipeline_tech_configs")
        extra = parse_extra(item.get("extra_params")) if item else {}
        default_tech = item["technology_id"] if item else (techs[0]["id"] if techs else None)
        default_mode = item["mode"] if item else "FIXED"

        known_keys = {"capture_api", "queue_target", "flow_scale", "draw_ahead", "input_delay", "warp_generated_frames"}
        other_extra = {k: v for k, v in extra.items() if k not in known_keys}

        with ui.card().classes("w-full bg-slate-950/60 border border-slate-800 p-4 gap-3 shrink-0"):
            _form_header("Pipeline Tech Config", state, cancel_edit)
            with ui.grid(columns=4).classes("w-full gap-2.5"):
                tech_sel = ui.select(tech_opts, value=default_tech, label="Technology").props("dense outlined").classes("col-span-2")
                mode_sel = ui.select(_TECH_MODES, value=default_mode, label="Mode").props("dense outlined")
                preset = ui.input("Quality Preset", value=(item or {}).get("quality_preset") or "", placeholder="e.g. Performance").props("dense outlined")

                app_ver = ui.input("App / Mod Version", value=(item or {}).get("app_version") or "", placeholder="e.g. 3.3.0 / 0.4.0").props("dense outlined")
                model_ver = ui.input("Model Version", value=(item or {}).get("model_version") or "", placeholder="e.g. 4.0").props("dense outlined")
                mult_in = ui.number("Multiplier", value=(item or {}).get("multiplier"), min=0.5, step=0.5, placeholder="e.g. 2 or 4").props("dense outlined")
                target_in = ui.number("Target FPS", value=(item or {}).get("target_fps"), min=1, placeholder="e.g. 144").props("dense outlined")

            with ui.grid(columns=3).classes("w-full gap-2.5 bg-slate-900/60 border border-slate-800 rounded p-2.5") as lsfg_box:
                api_sel = ui.select({"": "None", "DXGI": "DXGI", "WGC": "WGC"}, value=extra.get("capture_api") or "", label="Capture API").props("dense outlined")
                qt_sel = ui.select({"": "None", 0: "0", 1: "1", 2: "2"}, value=extra.get("queue_target") if extra.get("queue_target") is not None else "", label="Queue Target").props("dense outlined")
                flow_in = ui.number("Flow Scale (%)", value=extra.get("flow_scale"), min=25, max=100, placeholder="e.g. 100").props("dense outlined")

            with ui.grid(columns=3).classes("w-full gap-2.5 bg-cyan-950/20 border border-cyan-900/60 rounded p-2.5") as r2_box:
                da_in = ui.number("Draw Ahead", value=extra.get("draw_ahead"), step=0.1, placeholder="e.g. 0.5").props("dense outlined")
                id_in = ui.number("Input Delay (ms)", value=extra.get("input_delay"), step=0.5, placeholder="Optional").props("dense outlined")
                wgf_val = "true" if extra.get("warp_generated_frames") is True else "false" if extra.get("warp_generated_frames") is False else ""
                wgf_sel = ui.select({"": "Default", "true": "True", "false": "False"}, value=wgf_val, label="Warp Generated Frames").props("dense outlined")

            custom_extra_in = ui.input(
                "Additional Extra Params JSON (optional)",
                value=json.dumps(other_extra, sort_keys=True) if other_extra else "",
                placeholder='e.g. {"inpainting": "fast"}',
            ).props("dense outlined").classes("w-full font-mono")

            def sync_visibility() -> None:
                tech = tech_by_id.get(tech_sel.value) or {}
                mult_in.set_visibility(mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES"))
                target_in.set_visibility(mode_sel.value == "ADAPTIVE")
                lsfg_box.set_visibility(str(tech.get("name") or "").upper() == "LSFG")
                r2_box.set_visibility(is_warp_tech(tech))

            tech_sel.on_value_change(lambda _: sync_visibility())
            mode_sel.on_value_change(lambda _: sync_visibility())
            sync_visibility()

            def save() -> None:
                if not tech_sel.value:
                    ui.notify("Select a technology", type="warning")
                    return
                if mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES") and mult_in.value is not None and float(mult_in.value) <= 0:
                    ui.notify("Multiplier must be positive", type="warning")
                    return
                if mode_sel.value == "ADAPTIVE" and target_in.value is not None and float(target_in.value) <= 0:
                    ui.notify("Target FPS must be positive", type="warning")
                    return

                ok, parsed_c = _parse_json_object((custom_extra_in.value or "").strip(), "Additional Extra Params")
                if not ok:
                    return
                ep: dict[str, Any] = dict(parsed_c or {})

                tech = tech_by_id.get(tech_sel.value) or {}
                if str(tech.get("name") or "").upper() == "LSFG":
                    if api_sel.value:
                        ep["capture_api"] = api_sel.value
                    if qt_sel.value not in ("", None):
                        ep["queue_target"] = int(qt_sel.value)
                    if flow_in.value is not None:
                        ep["flow_scale"] = int(flow_in.value)
                elif is_warp_tech(tech):
                    if da_in.value is not None:
                        ep["draw_ahead"] = float(da_in.value)
                    if id_in.value is not None:
                        ep["input_delay"] = float(id_in.value)
                    if wgf_sel.value in ("true", "false"):
                        ep["warp_generated_frames"] = wgf_sel.value == "true"

                payload = {
                    "technology_id": tech_sel.value,
                    "app_version": (app_ver.value or "").strip() or None,
                    "model_version": (model_ver.value or "").strip() or None,
                    "quality_preset": (preset.value or "").strip() or None,
                    "mode": mode_sel.value,
                    "multiplier": mult_in.value if mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES") else None,
                    "target_fps": int(target_in.value) if (mode_sel.value == "ADAPTIVE" and target_in.value is not None) else None,
                    "extra_params": ep or None,
                }
                _run_save(
                    lambda: services.save_tech_config(payload, item_id=state["editing_id"]),
                    state,
                    "Pipeline Tech Config",
                    refresh_modal,
                    on_changed,
                )

            ui.button("Update Tech Config" if state["editing_id"] else "Add Tech Config", on_click=save).props("no-caps").classes(
                "bg-emerald-600 text-white text-xs w-fit"
            )

    cancel_edit, start_edit, start_clone = _make_form_actions(ref_data, "pipeline_tech_configs", state, form_section.refresh)
    form_section()
    _render_ref_table(
        columns=[
            ("Tech", "w-44", lambda c: c["technology_name"], "font-medium text-slate-200 truncate"),
            ("Layer", "w-28", lambda c: c.get("integration_layer") or "—", "text-slate-400 text-[11px]"),
            ("App / Model", "w-28", lambda c: " / ".join(p for p in (c.get("app_version"), c.get("model_version")) if p) or "—", "text-slate-300"),
            ("Mode / Factor", "w-28", lambda c: fg_factor_label(c["mode"], c.get("multiplier"), c.get("target_fps"), adaptive_prefix="Target ") or c["mode"], "font-mono text-emerald-300"),
            ("Extra Params", "flex-1", lambda c: ", ".join(f"{k}: {v}" for k, v in parse_extra(c.get("extra_params")).items()) or "—", "font-mono text-slate-400 truncate"),
        ],
        items=ref_data["pipeline_tech_configs"],
        table_name="pipeline_tech_config",
        on_clone=start_clone,
        on_edit=start_edit,
        on_delete=on_delete,
    )
