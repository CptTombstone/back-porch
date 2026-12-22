from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable

from nicegui import background_tasks, run, ui

from analysis.case_matrix import detect_vendor_casing_duplicates
import services
from ui.colors import VENDOR_COLORS, vendor_family_for_tech
from ui.helpers import current_client, fg_factor_label, is_warp_tech, parse_extra, safe_notify


_TABS_CONFIG = [
    ("app", "Applications"),
    ("tech", "Pipeline Tech Configs"),
    ("technologies", "Technologies & DB"),
    ("display", "Displays"),
    ("system", "System Profiles"),
    ("os", "Operating Systems"),
    ("peripheral", "Peripherals"),
]

_TECH_MODES = ["ON", "BOOST", "FIXED", "ADAPTIVE", "DYNAMIC", "WARP_ONLY", "WARP_EXTRA_FRAMES", "CUSTOM"]
_INTEGRATION_LAYERS = ["IN_GAME", "INJECTOR_MOD", "DRIVER", "EXTERNAL_APP"]
_MECHANISMS = ["CPU_GPU_SYNC", "QUEUE_LIMIT", "AI_INTERP", "OPTICAL_FLOW", "REPROJECTION_WARP", "OTHER"]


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
            ("Model", "flex-1", lambda d: d["model"], "font-medium ll-text"),
            ("Panel", "w-28", lambda d: d["display_panel_type"], "ll-text-muted"),
            ("Resolution", "w-28", lambda d: f"{d['max_resolution_w']}x{d['max_resolution_h']}", "ll-num ll-text"),
            ("Max Hz", "w-20", lambda d: f"{d['max_refresh_rate']:g}", "ll-num ll-text"),
            ("VRR", "w-48", lambda d: f"{d['vrr_type']} ({d['vrr_min_hz']:g}+ Hz)" if d.get("vrr_min_hz") is not None else d["vrr_type"], "ll-text-muted truncate"),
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
            FieldSpec("gpu_ref_clock_mhz", "GPU Ref Clock (MHz)", kind="number", positive=True, min_val=1, step=10, placeholder="e.g. 2950", num_type=float),
            FieldSpec("gpu_idle_power_w", "GPU Idle Power (W)", kind="number", min_val=0, step=1, placeholder="e.g. 40", num_type=float),
            FieldSpec("gpu_tdp_w", "GPU TDP (W)", kind="number", positive=True, min_val=1, step=5, placeholder="e.g. 575", num_type=float),
        ),
        save_fn=services.save_system_profile,
        columns=(
            ("CPU", "flex-1", lambda s: s["cpu"], "ll-text"),
            ("GPU", "flex-1", lambda s: s["gpu"], "font-medium ll-text"),
            ("Driver", "w-28", lambda s: s["gpu_driver"], "ll-num ll-text-muted"),
            ("Ref Clock", "w-24", lambda s: f"{s['gpu_ref_clock_mhz']:g} MHz" if s.get("gpu_ref_clock_mhz") is not None else "—", "ll-num ll-text-muted"),
            ("Idle / TDP", "w-28", lambda s: (
                f"{s['gpu_idle_power_w']:g}W / {s['gpu_tdp_w']:g}W"
                if (s.get("gpu_idle_power_w") is not None and s.get("gpu_tdp_w") is not None)
                else (
                    f"{s['gpu_idle_power_w']:g}W / —"
                    if s.get("gpu_idle_power_w") is not None
                    else (f"— / {s['gpu_tdp_w']:g}W" if s.get("gpu_tdp_w") is not None else "—")
                )
            ), "ll-num ll-text-muted"),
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
            ("Type", "w-28", lambda o: o["type"], "font-medium ll-text"),
            ("Distro", "flex-1", lambda o: o.get("distro") or "—", "ll-text-muted"),
            ("Version", "flex-1", lambda o: o["version"], "ll-num ll-text-muted"),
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
            ("Model", "flex-1", lambda p: p["model"], "font-medium ll-text"),
            ("Type", "w-28", lambda p: p["type"], "ll-text-muted"),
            ("Connection", "w-28", lambda p: p["connection_method"], "ll-text-muted"),
            ("Polling", "w-24", lambda p: f"{p['polling_rate_hz']} Hz" if p.get("polling_rate_hz") else "—", "ll-num ll-text-muted"),
        ),
    ),
}


_VALID_TABS = {tid for tid, _ in _TABS_CONFIG}


def render_refs_workspace(
    on_changed: Callable[[], None],
    initial_tab: str = "app",
    *,
    height_css: str = "calc(100vh - 4.375rem)",
    session_store: dict[str, Any] | None = None,
) -> None:
    """Render the tabbed Hardware, Applications & Pipeline Tech catalog inline (Tab 4 or modal)."""
    state: dict[str, Any] = session_store if session_store is not None else {}
    if state.get("tab") not in _VALID_TABS:
        state["tab"] = initial_tab if initial_tab in _VALID_TABS else "app"
    state.setdefault("editing_id", None)
    state.setdefault("cloning_item", None)
    state.setdefault("selected_app_id", None)
    state.setdefault("editing_preset_id", None)
    state.setdefault("cloning_preset", None)

    @ui.refreshable
    def modal_content() -> None:
        ref_data = services.get_reference_data()

        def switch_tab(tab_id: str) -> None:
            state.update(
                tab=tab_id,
                editing_id=None,
                cloning_item=None,
                editing_preset_id=None,
                cloning_preset=None,
            )
            modal_content.refresh()

        def get_source(collection_key: str) -> dict[str, Any] | None:
            if state["editing_id"] is not None:
                return next((x for x in ref_data[collection_key] if x["id"] == state["editing_id"]), None)
            return state["cloning_item"]

        def handle_delete(table: str, item_id: int) -> None:
            try:
                services.delete_reference_item(table, item_id)
                if table == "application_presets" and state["editing_preset_id"] == item_id:
                    state["editing_preset_id"] = None
                elif table != "application_presets" and state["editing_id"] == item_id:
                    state["editing_id"] = None
                if table == "application" and state["selected_app_id"] == item_id:
                    state["selected_app_id"] = None
                ui.notify("Deleted", type="info")
                modal_content.refresh()
                on_changed()
            except Exception as exc:
                ui.notify(f"Cannot delete (likely referenced by a test case): {exc}", type="negative")

        with ui.column().classes("w-full flex-nowrap gap-3 p-4").style(f"height: {height_css};"):
            with ui.row().classes("w-full gap-1 ll-border-b shrink-0 flex-wrap"):
                for tid, label in _TABS_CONFIG:
                    cls = "ll-tab ll-tab--active" if state["tab"] == tid else "ll-tab"
                    ui.button(label, on_click=lambda t=tid: switch_tab(t)).props("flat dense no-caps").classes(cls)

            if state["tab"] == "app":
                _render_applications_tab(ref_data, state, handle_delete, modal_content.refresh, on_changed)
            elif state["tab"] == "tech":
                _render_tech_tab(ref_data, get_source, state, handle_delete, modal_content.refresh, on_changed)
            elif state["tab"] == "technologies":
                _render_technologies_tab(ref_data, state, handle_delete, modal_content.refresh, on_changed)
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


def _form_header(title: str, state: dict[str, Any], on_cancel: Callable[[], None]) -> None:
    with ui.row().classes("w-full items-center justify-between"):
        if state["editing_id"]:
            label = f"Editing {title} #{state['editing_id']}"
        elif state["cloning_item"]:
            label = f"New {title} (Copied from Row)"
        else:
            label = f"New {title}"
        ui.label(label).classes("ll-section-label")
        if state["editing_id"] or state["cloning_item"]:
            ui.button("Clear / Cancel", on_click=on_cancel).props("flat dense no-caps").classes("text-xs ll-btn-ghost px-2")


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
    with ui.element("div").classes("w-full flex-1 min-h-0 ll-panel overflow-y-auto"):
        with ui.row().classes("w-full ll-table-head px-3 py-1.5 sticky top-0 z-10 flex-nowrap"):
            for header, width_cls, _, _ in columns:
                ui.label(header).classes(width_cls)
            ui.label("Actions").classes("w-20 text-right shrink-0")

        for item in items:
            iid = item["id"]
            row = ui.row().classes(
                "w-full items-center text-xs px-3 py-1.5 ll-divider-t cursor-pointer ll-row-hover flex-nowrap"
            ).on("click", lambda _e, xid=iid: on_clone(xid))
            if row_tooltip:
                row.tooltip(row_tooltip)
            with row:
                for _, width_cls, getter, extra_cls in columns:
                    ui.label(getter(item)).classes(f"{width_cls} {extra_cls}".strip())
                with ui.row().classes("w-20 justify-end gap-0.5 shrink-0").on("click.stop", lambda: None):
                    ui.button(icon="edit", on_click=lambda xid=iid: on_edit(xid)).props(
                        "flat round dense size=xs"
                    ).classes("ll-btn-ghost").tooltip("Edit")
                    ui.button(icon="delete_outline", on_click=lambda xid=iid: on_delete(table_name, xid)).props(
                        "flat round dense size=xs"
                    ).classes("ll-btn-danger-ghost").tooltip("Delete")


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

        with ui.column().classes("w-full pb-3 ll-divider-b gap-2.5 shrink-0"):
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
            ui.button(btn_lbl, on_click=save).props("dense no-caps").classes("ll-btn-primary text-xs px-3.5 w-fit")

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

        with ui.column().classes("w-full pb-3 ll-divider-b gap-2.5 shrink-0"):
            _form_header("Pipeline Tech Config", state, cancel_edit)
            with ui.grid(columns=4).classes("w-full gap-2.5"):
                tech_sel = ui.select(tech_opts, value=default_tech, label="Technology").props("dense outlined").classes("col-span-2")
                mode_sel = ui.select(_TECH_MODES, value=default_mode, label="Mode").props("dense outlined")
                preset = ui.input("Quality Preset", value=(item or {}).get("quality_preset") or "", placeholder="e.g. Performance").props("dense outlined")

                app_ver = ui.input("App / Mod Version", value=(item or {}).get("app_version") or "", placeholder="e.g. 3.3.0 / 0.4.0").props("dense outlined")
                model_ver = ui.input("Model Version", value=(item or {}).get("model_version") or "", placeholder="e.g. 4.0").props("dense outlined")
                mult_in = ui.number("Multiplier", value=(item or {}).get("multiplier"), min=0.5, step=0.5, placeholder="e.g. 2 or 4").props("dense outlined")
                target_in = ui.number("Target FPS", value=(item or {}).get("target_fps"), min=1, placeholder="e.g. 144").props("dense outlined")

            with ui.grid(columns=3).classes("w-full gap-2.5 ll-callout p-2.5") as lsfg_box:
                api_sel = ui.select({"": "None", "DXGI": "DXGI", "WGC": "WGC"}, value=extra.get("capture_api") or "", label="Capture API").props("dense outlined")
                qt_sel = ui.select({"": "None", 0: "0", 1: "1", 2: "2"}, value=extra.get("queue_target") if extra.get("queue_target") is not None else "", label="Queue Target").props("dense outlined")
                flow_in = ui.number("Flow Scale (%)", value=extra.get("flow_scale"), min=25, max=100, placeholder="e.g. 100").props("dense outlined")

            with ui.grid(columns=3).classes("w-full gap-2.5 ll-callout ll-callout-info p-2.5") as r2_box:
                da_in = ui.number("Draw Ahead", value=extra.get("draw_ahead"), step=0.1, placeholder="e.g. 0.5").props("dense outlined")
                id_in = ui.number("Input Delay (ms)", value=extra.get("input_delay"), step=0.5, placeholder="Optional").props("dense outlined")
                wgf_val = "true" if extra.get("warp_generated_frames") is True else "false" if extra.get("warp_generated_frames") is False else ""
                wgf_sel = ui.select({"": "Default", "true": "True", "false": "False"}, value=wgf_val, label="Warp Generated Frames").props("dense outlined")

            custom_extra_in = ui.input(
                "Additional Extra Params JSON (optional)",
                value=json.dumps(other_extra, sort_keys=True) if other_extra else "",
                placeholder='e.g. {"inpainting": "fast"}',
            ).props("dense outlined").classes("w-full ll-num")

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

            ui.button("Update Tech Config" if state["editing_id"] else "Add Tech Config", on_click=save).props("dense no-caps").classes(
                "ll-btn-primary text-xs px-3.5 w-fit"
            )

    cancel_edit, start_edit, start_clone = _make_form_actions(ref_data, "pipeline_tech_configs", state, form_section.refresh)
    form_section()
    _render_ref_table(
        columns=[
            ("Tech", "w-44", lambda c: c["technology_name"], "font-medium ll-text truncate"),
            ("Layer", "w-28", lambda c: c.get("integration_layer") or "—", "ll-text-muted text-[0.6875rem]"),
            ("App / Model", "w-28", lambda c: " / ".join(p for p in (c.get("app_version"), c.get("model_version")) if p) or "—", "ll-text"),
            ("Mode / Factor", "w-28", lambda c: fg_factor_label(c["mode"], c.get("multiplier"), c.get("target_fps"), adaptive_prefix="Target ") or c["mode"], "ll-num ll-text-accent"),
            ("Extra Params", "flex-1", lambda c: ", ".join(f"{k}: {v}" for k, v in parse_extra(c.get("extra_params")).items()) or "—", "ll-num ll-text-muted truncate"),
        ],
        items=ref_data["pipeline_tech_configs"],
        table_name="pipeline_tech_config",
        on_clone=start_clone,
        on_edit=start_edit,
        on_delete=on_delete,
    )


# --- Normalized Applications & Linked Settings Presets Tab ---


def _render_applications_tab(
    ref_data: dict[str, list[dict[str, Any]]],
    state: dict[str, Any],
    on_delete: Callable[[str, int], None],
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    apps = ref_data["applications"]
    presets = ref_data.get("application_presets") or []
    app_by_id = {int(a["id"]): a for a in apps}
    preset_count_by_app: dict[int, int] = {}
    for p in presets:
        aid = int(p["application_id"])
        preset_count_by_app[aid] = preset_count_by_app.get(aid, 0) + 1

    sel_app_id = state.get("selected_app_id")
    if sel_app_id is not None and int(sel_app_id) not in app_by_id:
        sel_app_id = None
        state["selected_app_id"] = None

    with ui.row().classes("w-full flex-1 min-h-0 gap-4 flex-nowrap overflow-hidden"):
        # Left Column (44%): Applications (title, executable, version)
        with ui.column().classes("h-full min-h-0 gap-2.5 flex-nowrap overflow-hidden").style("flex: 0 0 44%;"):
            @ui.refreshable
            def app_form() -> None:
                editing_app = (
                    app_by_id.get(int(state["editing_id"]))
                    if state["editing_id"] is not None
                    else state["cloning_item"]
                ) or {}

                def cancel_app() -> None:
                    state["editing_id"] = None
                    state["cloning_item"] = None
                    app_form.refresh()

                with ui.column().classes("w-full pb-2.5 ll-divider-b gap-2 shrink-0"):
                    _form_header("Application", state, cancel_app)
                    with ui.grid(columns=3).classes("w-full gap-2"):
                        title_in = ui.input(
                            "Title *", value=editing_app.get("title") or "", placeholder="e.g. Cyberpunk 2077"
                        ).props("dense outlined").classes("col-span-3")
                        exe_in = ui.input(
                            "Executable",
                            value=editing_app.get("executable_name") or "",
                            placeholder="e.g. Cyberpunk2077.exe",
                        ).props("dense outlined").classes("col-span-2 ll-num")
                        ver_in = ui.input(
                            "Version", value=editing_app.get("version") or "", placeholder="e.g. 2.21"
                        ).props("dense outlined").classes("ll-num")

                    def save_app() -> None:
                        t_val = (title_in.value or "").strip()
                        if not t_val:
                            ui.notify("Application Title is required.", type="warning")
                            return
                        payload = {
                            "title": t_val,
                            "executable_name": (exe_in.value or "").strip() or None,
                            "version": (ver_in.value or "").strip() or None,
                        }
                        try:
                            new_id = services.save_application(payload, item_id=state["editing_id"])
                            state["editing_id"] = None
                            state["cloning_item"] = None
                            state["selected_app_id"] = int(new_id)
                            ui.notify(f"Saved Application '{t_val}'", type="positive")
                            refresh_modal()
                            on_changed()
                        except Exception as exc:
                            ui.notify(f"Save failed: {exc}", type="negative")

                    ui.button(
                        "Update Application" if state["editing_id"] else "Add Application",
                        on_click=save_app,
                    ).props("dense no-caps").classes("ll-btn-primary text-xs px-3.5 w-fit")

            app_form()

            def select_app_filter(aid: int | None) -> None:
                state["selected_app_id"] = aid
                state["editing_preset_id"] = None
                state["cloning_preset"] = None
                refresh_modal()

            with ui.element("div").classes("w-full flex-1 min-h-0 ll-panel overflow-y-auto"):
                with ui.row().classes("w-full ll-table-head px-3 py-1.5 sticky top-0 z-10 flex-nowrap gap-2"):
                    ui.label("Application").classes("flex-1 min-w-0")
                    ui.label("Ver").classes("w-16 shrink-0")
                    ui.label("Presets").classes("w-14 text-right shrink-0")
                    ui.label("Actions").classes("w-16 text-right shrink-0")

                for app in apps:
                    aid = int(app["id"])
                    is_sel = sel_app_id == aid
                    p_cnt = preset_count_by_app.get(aid, 0)
                    row_cls = "w-full items-center text-xs px-3 py-1.5 ll-divider-t cursor-pointer ll-row-hover flex-nowrap gap-2"
                    row_style = "background-color: var(--ll-selected);" if is_sel else ""
                    with ui.row().classes(row_cls).style(row_style).on(
                        "click", lambda _e, xid=aid: select_app_filter(None if sel_app_id == xid else xid)
                    ).tooltip("Click to filter Settings Presets on the right"):
                        with ui.column().classes("flex-1 min-w-0 gap-0"):
                            ui.label(app["title"]).classes("font-medium ll-text truncate")
                            if app.get("executable_name"):
                                ui.label(app["executable_name"]).classes("ll-num text-[0.6875rem] ll-text-subtle truncate")
                        ui.label(app.get("version") or "—").classes("w-16 shrink-0 ll-num ll-text-muted truncate")
                        ui.label(str(p_cnt)).classes(
                            "w-14 text-right shrink-0 ll-num " + ("ll-text-accent font-semibold" if p_cnt else "ll-text-subtle")
                        )
                        with ui.row().classes("w-16 justify-end gap-0.5 shrink-0").on("click.stop", lambda: None):
                            def _edit_app(xid: int = aid) -> None:
                                state["cloning_item"] = None
                                state["editing_id"] = xid
                                state["selected_app_id"] = xid
                                refresh_modal()

                            ui.button(icon="edit", on_click=_edit_app).props("flat round dense size=xs").classes(
                                "ll-btn-ghost"
                            ).tooltip("Edit Application")
                            ui.button(
                                icon="delete_outline",
                                on_click=lambda xid=aid: on_delete("application", xid),
                            ).props("flat round dense size=xs").classes("ll-btn-danger-ghost").tooltip("Delete Application")

        # Right Column (56%): Linked Settings Presets (application_id, name, settings_json)
        with ui.column().classes("flex-1 h-full min-h-0 min-w-0 gap-2.5 flex-nowrap overflow-hidden"):
            app_opts = {int(a["id"]): f"#{a['id']} · {a['title']}" + (f" (v{a['version']})" if a.get("version") else "") for a in apps}
            preset_by_id = {int(p["id"]): p for p in presets}

            @ui.refreshable
            def preset_form() -> None:
                editing_p = (
                    preset_by_id.get(int(state["editing_preset_id"]))
                    if state["editing_preset_id"] is not None
                    else state["cloning_preset"]
                ) or {}

                def cancel_preset() -> None:
                    state["editing_preset_id"] = None
                    state["cloning_preset"] = None
                    preset_form.refresh()

                with ui.column().classes("w-full pb-2.5 ll-divider-b gap-2 shrink-0"):
                    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                        if state["editing_preset_id"]:
                            hdr = f"Editing Settings Preset #{state['editing_preset_id']}"
                        elif state["cloning_preset"]:
                            hdr = "New Settings Preset (Copied)"
                        else:
                            hdr = "New Settings Preset"
                        ui.label(hdr).classes("ll-section-label")
                        with ui.row().classes("items-center gap-1.5"):
                            if sel_app_id is not None and sel_app_id in app_by_id:
                                ui.label(f"Filtered: {app_by_id[sel_app_id]['title']}").classes("ll-badge ll-badge-info")
                                ui.button(
                                    "Show All",
                                    on_click=lambda: select_app_filter(None),
                                ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-1.5")
                            if state["editing_preset_id"] or state["cloning_preset"]:
                                ui.button("Clear / Cancel", on_click=cancel_preset).props("flat dense no-caps").classes(
                                    "text-xs ll-btn-ghost px-2"
                                )

                    if not app_opts:
                        ui.label("Add an Application on the left before creating Settings Presets.").classes(
                            "text-xs ll-text-subtle py-1"
                        )
                        return

                    default_app_id = editing_p.get("application_id")
                    if default_app_id not in app_opts:
                        default_app_id = sel_app_id if sel_app_id in app_opts else next(iter(app_opts))

                    with ui.grid(columns=2).classes("w-full gap-2"):
                        p_app_sel = ui.select(app_opts, value=default_app_id, label="Application *").props("dense outlined")
                        p_name_in = ui.input(
                            "Preset Name *",
                            value=editing_p.get("name") or "",
                            placeholder="e.g. RT Overdrive",
                        ).props("dense outlined")
                        p_json_in = ui.input(
                            "Settings JSON (optional)",
                            value=editing_p.get("settings_json") or "",
                            placeholder='e.g. {"path_tracing": true, "upscaler": "DLSS Performance"}',
                        ).props("dense outlined").classes("col-span-2 font-mono")

                    def save_preset() -> None:
                        p_name = (p_name_in.value or "").strip()
                        if not p_name or not p_app_sel.value:
                            ui.notify("Application and Preset Name are required.", type="warning")
                            return
                        ok, parsed = _parse_json_object((p_json_in.value or "").strip(), "Settings JSON")
                        if not ok:
                            return
                        payload = {
                            "application_id": int(p_app_sel.value),
                            "name": p_name,
                            "settings_json": parsed,
                        }
                        try:
                            services.save_application_preset(payload, item_id=state["editing_preset_id"])
                            state["editing_preset_id"] = None
                            state["cloning_preset"] = None
                            ui.notify(f"Saved Preset '{p_name}'", type="positive")
                            refresh_modal()
                            on_changed()
                        except Exception as exc:
                            ui.notify(f"Save failed: {exc}", type="negative")

                    ui.button(
                        "Update Preset" if state["editing_preset_id"] else "Add Preset",
                        on_click=save_preset,
                    ).props("dense no-caps").classes("ll-btn-primary text-xs px-3.5 w-fit")

            preset_form()

            visible_presets = (
                [p for p in presets if int(p["application_id"]) == int(sel_app_id)]
                if sel_app_id is not None
                else presets
            )

            with ui.element("div").classes("w-full flex-1 min-h-0 ll-panel overflow-y-auto"):
                with ui.row().classes("w-full ll-table-head px-3 py-1.5 sticky top-0 z-10 flex-nowrap gap-2"):
                    ui.label("Application").classes("w-36 shrink-0")
                    ui.label("Preset Name").classes("w-36 shrink-0")
                    ui.label("Settings JSON").classes("flex-1 min-w-0")
                    ui.label("Actions").classes("w-16 text-right shrink-0")

                if not visible_presets:
                    ui.label("No settings presets yet for this selection.").classes("text-xs ll-text-subtle p-3")
                else:
                    for pr in visible_presets:
                        pid = int(pr["id"])
                        def _clone_preset(xid: int = pid) -> None:
                            src_p = preset_by_id.get(xid)
                            if not src_p:
                                return
                            state["editing_preset_id"] = None
                            state["cloning_preset"] = {k: v for k, v in src_p.items() if k != "id"}
                            preset_form.refresh()

                        def _edit_preset(xid: int = pid) -> None:
                            state["cloning_preset"] = None
                            state["editing_preset_id"] = xid
                            preset_form.refresh()

                        with ui.row().classes(
                            "w-full items-center text-xs px-3 py-1.5 ll-divider-t cursor-pointer ll-row-hover flex-nowrap gap-2"
                        ).on("click", lambda _e, fn=_clone_preset: fn()).tooltip("Click row to clone preset into form"):
                            ui.label(pr.get("app_title") or f"App #{pr['application_id']}").classes(
                                "w-36 shrink-0 ll-text-muted truncate"
                            )
                            ui.label(pr["name"]).classes("w-36 shrink-0 font-medium ll-text-accent truncate")
                            ui.label(pr.get("settings_json") or "—").classes(
                                "flex-1 min-w-0 ll-num text-[0.6875rem] ll-text-subtle truncate"
                            ).tooltip(pr.get("settings_json") or "")
                            with ui.row().classes("w-16 justify-end gap-0.5 shrink-0").on("click.stop", lambda: None):
                                ui.button(icon="edit", on_click=_edit_preset).props("flat round dense size=xs").classes(
                                    "ll-btn-ghost"
                                ).tooltip("Edit Preset")
                                ui.button(
                                    icon="delete_outline",
                                    on_click=lambda xid=pid: on_delete("application_presets", xid),
                                ).props("flat round dense size=xs").classes("ll-btn-danger-ghost").tooltip("Delete Preset")


# --- Technologies Editor & Vendor Reconciliation Tab ---


def _render_technologies_tab(
    ref_data: dict[str, list[dict[str, Any]]],
    state: dict[str, Any],
    on_delete: Callable[[str, int], None],
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    """Manage pipeline_technology rows inline and reconcile/merge vendor naming duplicates."""
    techs = sorted(
        ref_data.get("pipeline_technologies") or [],
        key=lambda t: (str(t.get("vendor") or "").lower(), str(t.get("name") or "").lower()),
    )
    duplicates = detect_vendor_casing_duplicates(techs)

    # Distinct vendors with (tech_count, config_count) for manual rename/merge
    vendor_stats: dict[str, dict[str, int]] = {}
    for t in techs:
        v = str(t.get("vendor") or "").strip()
        if not v:
            continue
        st = vendor_stats.setdefault(v, {"techs": 0, "configs": 0})
        st["techs"] += 1
        st["configs"] += int(t.get("config_count") or 0)
    vendor_names = sorted(vendor_stats.keys(), key=lambda s: (s.lower(), s))

    with ui.column().classes("w-full flex-1 min-h-0 gap-3 flex-nowrap overflow-hidden"):
        # 1. Vendor Normalization & Reconciliation Panel
        with ui.column().classes("w-full ll-panel p-3 gap-2.5 shrink-0"):
            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                ui.label("Vendor Normalization & Reconciliation").classes("ll-section-label")
                ui.label(f"{len(vendor_names)} distinct vendor(s) · {len(techs)} technologies").classes(
                    "text-xs ll-text-subtle ll-num"
                )

            if duplicates:
                with ui.column().classes("w-full ll-callout ll-callout-warn gap-2"):
                    with ui.row().classes("items-center gap-1.5"):
                        ui.icon("warning_amber", size="16px").classes("ll-text-warning shrink-0")
                        ui.label(
                            f"Detected {len(duplicates)} case-insensitive vendor duplicate group(s):"
                        ).classes("text-xs font-semibold ll-text-warning")

                    for grp in duplicates:
                        variants = grp["variants"]
                        target_holder = {"val": grp["canonical_suggestion"]}

                        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                            with ui.row().classes("items-center gap-1.5 flex-wrap"):
                                for var in variants:
                                    ui.label(
                                        f"{var['vendor']} ({var['tech_count']} tech · {var['config_count']} cfg)"
                                    ).classes("ll-tag ll-tag-neutral ll-num")

                            with ui.row().classes("items-center gap-1.5 shrink-0 flex-nowrap"):
                                v_opts = [v["vendor"] for v in variants]
                                ui.select(
                                    v_opts,
                                    value=target_holder["val"],
                                    label="Canonical",
                                    on_change=lambda e, h=target_holder: h.__setitem__("val", str(e.value)),
                                ).props("dense outlined").classes("w-36")

                                def _merge_dup_group(
                                    vs: list[dict[str, Any]] = variants,
                                    h: dict[str, str] = target_holder,
                                ) -> None:
                                    target = h["val"]
                                    total_upd = 0
                                    try:
                                        for var in vs:
                                            if var["vendor"] != target:
                                                total_upd += services.merge_technology_vendor(var["vendor"], target)
                                        ui.notify(
                                            f"Merged duplicate variants into '{target}' ({total_upd} technology row(s) updated)",
                                            type="positive",
                                        )
                                        refresh_modal()
                                        on_changed()
                                    except Exception as exc:
                                        ui.notify(f"Vendor merge failed: {exc}", type="negative")

                                ui.button("Merge Group", icon="merge_type", on_click=_merge_dup_group).props(
                                    "dense no-caps"
                                ).classes("ll-btn-warn text-xs px-2.5 shrink-0")
            else:
                with ui.row().classes("w-full items-center gap-1.5 ll-callout ll-callout-ok"):
                    ui.icon("check_circle", size="15px").classes("ll-text-positive shrink-0")
                    ui.label("No case-insensitive vendor duplicates detected.").classes("text-xs ll-text-positive")

            # Manual Vendor Rename / Merge strip
            if vendor_names:
                src_opts = {
                    v: f"{v} ({vendor_stats[v]['techs']} tech · {vendor_stats[v]['configs']} cfg)"
                    for v in vendor_names
                }
                with ui.row().classes("w-full items-center gap-2 flex-wrap pt-1 ll-divider-t"):
                    src_sel = ui.select(src_opts, value=vendor_names[0], label="Source Vendor").props("dense outlined").classes("w-60")
                    ui.icon("arrow_forward", size="16px").classes("ll-text-subtle shrink-0")
                    dst_in = ui.input(
                        "Target Canonical Vendor",
                        placeholder="Type new name or pick existing...",
                    ).props("dense outlined").classes("flex-1 min-w-[12rem]")

                    dst_quick = ui.select(
                        {v: v for v in vendor_names},
                        value=None,
                        label="Quick-fill Existing",
                        on_change=lambda e: dst_in.set_value(e.value) if e.value else None,
                    ).props("dense outlined clearable").classes("w-44")
                    _ = dst_quick

                    def _do_manual_merge() -> None:
                        src_v = str(src_sel.value or "").strip()
                        dst_v = str(dst_in.value or "").strip()
                        if not src_v or not dst_v:
                            ui.notify("Select a Source Vendor and enter a Target Vendor.", type="warning")
                            return
                        if src_v == dst_v:
                            ui.notify("Source and Target vendor names are identical.", type="warning")
                            return
                        try:
                            n_upd = services.merge_technology_vendor(src_v, dst_v)
                            ui.notify(
                                f"Merged '{src_v}' → '{dst_v}' ({n_upd} technology row(s) updated)",
                                type="positive",
                            )
                            refresh_modal()
                            on_changed()
                        except Exception as exc:
                            ui.notify(f"Vendor merge failed: {exc}", type="negative")

                    ui.button("Merge / Rename Vendor", icon="merge_type", on_click=_do_manual_merge).props(
                        "dense no-caps"
                    ).classes("ll-btn-primary text-xs px-3 shrink-0")

        # 1B. Waveform Database Maintenance Strip (non-blocking bulk recompute)
        with ui.row().classes("w-full ll-panel px-3 py-2 items-center justify-between gap-2 flex-wrap shrink-0"):
            with ui.row().classes("items-center gap-2 min-w-0 flex-1"):
                ui.icon("waves", size="16px").classes("ll-text-accent shrink-0")
                with ui.column().classes("gap-0 min-w-0"):
                    ui.label("Photodiode Waveform Maintenance").classes("ll-section-label")
                    ui.label(
                        "Re-analyze all stored raw OSLTT blobs to refresh Centroid (Effective), t10/t50/t90, step counts, and fault flags without modifying stock latency."
                    ).classes("text-[0.6875rem] ll-text-muted")

            recomp_busy = {"active": False}
            recomp_btn_ref: dict[str, Any] = {"btn": None}
            client_ref = current_client()

            async def _recompute_all_waveforms() -> None:
                if recomp_busy["active"]:
                    return
                recomp_busy["active"] = True
                btn = recomp_btn_ref.get("btn")
                if btn is not None:
                    btn.props("loading")
                    btn.disable()
                try:
                    res = await run.io_bound(services.recompute_all_waveforms)
                    safe_notify(
                        f"Recomputed {res['recomputed']} waveform shot(s) across {res['captures']} capture(s) ({res['faults']} fault(s))",
                        client=client_ref,
                        type="positive",
                    )
                    on_changed()
                except Exception as exc:
                    safe_notify(f"Waveform recompute failed: {exc}", client=client_ref, type="negative")
                finally:
                    recomp_busy["active"] = False
                    if btn is not None and not getattr(btn, "is_deleted", False):
                        btn.props(remove="loading")
                        btn.enable()

            recomp_btn = ui.button(
                "Recompute All Stored Waveforms",
                icon="refresh",
                color=None,
                on_click=lambda: background_tasks.create(_recompute_all_waveforms()),
            ).props("dense no-caps").classes("ll-btn-secondary text-xs px-3 shrink-0")
            recomp_btn_ref["btn"] = recomp_btn

        # 2. Compact "+ Add Technology" Strip
        with ui.expansion("Add New Technology", icon="add").props("dense header-class='text-xs font-semibold ll-text'").classes(
            "w-full ll-panel shrink-0"
        ):
            with ui.row().classes("w-full items-center gap-2 p-2.5 flex-wrap"):
                new_name = ui.input("Name *", placeholder="e.g. FSR 4").props("dense outlined").classes("w-44")
                new_vendor = ui.input("Vendor *", placeholder="e.g. AMD").props("dense outlined").classes("w-36")
                new_layer = ui.select(_INTEGRATION_LAYERS, value="IN_GAME", label="Layer").props("dense outlined").classes("w-36")
                new_mech = ui.select(_MECHANISMS, value="AI_INTERP", label="Mechanism").props("dense outlined").classes("w-40")
                new_lat = ui.checkbox("Reduces Latency", value=False).props("dense").classes("text-xs ll-text-muted")
                new_fg = ui.checkbox("Generates Frames", value=True).props("dense").classes("text-xs ll-text-muted")

                def _add_new_tech() -> None:
                    try:
                        services.save_pipeline_technology(
                            {
                                "name": new_name.value,
                                "vendor": new_vendor.value,
                                "integration_layer": new_layer.value,
                                "mechanism": new_mech.value,
                                "reduces_latency": bool(new_lat.value),
                                "generates_frames": bool(new_fg.value),
                            }
                        )
                        ui.notify(f"Added technology '{(new_name.value or '').strip()}'", type="positive")
                        refresh_modal()
                        on_changed()
                    except Exception as exc:
                        ui.notify(f"Failed adding technology: {exc}", type="negative")

                ui.button("Add Technology", on_click=_add_new_tech).props("dense no-caps").classes(
                    "ll-btn-primary text-xs px-3 shrink-0"
                )

        # 3. Technologies Table with Row-Level Inline Editing
        @ui.refreshable
        def tech_table() -> None:
            with ui.element("div").classes("w-full flex-1 min-h-0 ll-panel overflow-y-auto"):
                with ui.row().classes("w-full ll-table-head px-3 py-1.5 sticky top-0 z-10 flex-nowrap gap-2"):
                    ui.label("Technology Name").classes("flex-1 min-w-[10rem]")
                    ui.label("Vendor").classes("w-44 shrink-0")
                    ui.label("Layer").classes("w-36 shrink-0")
                    ui.label("Mechanism").classes("w-36 shrink-0")
                    ui.label("Role").classes("w-24 shrink-0")
                    ui.label("Configs").classes("w-16 text-right shrink-0")
                    ui.label("Actions").classes("w-24 text-right shrink-0")

                if not techs:
                    ui.label("No pipeline technologies defined.").classes("text-xs ll-text-subtle p-3")
                    return

                for t in techs:
                    tid = int(t["id"])
                    is_editing = state.get("editing_id") == tid

                    if is_editing:
                        with ui.row().classes("w-full items-center text-xs px-3 py-1.5 ll-divider-t ll-surface-alt flex-nowrap gap-2"):
                            ed_name = ui.input(value=t["name"]).props("dense outlined").classes("flex-1 min-w-[10rem]")
                            ed_vendor = ui.input(value=t["vendor"]).props("dense outlined").classes("w-44 shrink-0")
                            ed_layer = ui.select(
                                _INTEGRATION_LAYERS, value=t["integration_layer"]
                            ).props("dense outlined").classes("w-36 shrink-0")
                            ed_mech = ui.select(
                                _MECHANISMS, value=t["mechanism"]
                            ).props("dense outlined").classes("w-36 shrink-0")
                            with ui.row().classes("w-24 shrink-0 items-center gap-1 flex-nowrap"):
                                ed_lat = ui.checkbox("Lat", value=bool(t.get("reduces_latency"))).props("dense").classes("text-[0.6875rem]")
                                ed_fg = ui.checkbox("FG", value=bool(t.get("generates_frames"))).props("dense").classes("text-[0.6875rem]")
                            ui.label(str(int(t.get("config_count") or 0))).classes(
                                "w-16 text-right shrink-0 ll-num ll-text-muted"
                            )

                            def _save_inline(
                                xid: int = tid,
                                n_in=ed_name,
                                v_in=ed_vendor,
                                l_sel=ed_layer,
                                m_sel=ed_mech,
                                lat_c=ed_lat,
                                fg_c=ed_fg,
                            ) -> None:
                                try:
                                    services.save_pipeline_technology(
                                        {
                                            "name": n_in.value,
                                            "vendor": v_in.value,
                                            "integration_layer": l_sel.value,
                                            "mechanism": m_sel.value,
                                            "reduces_latency": bool(lat_c.value),
                                            "generates_frames": bool(fg_c.value),
                                        },
                                        item_id=xid,
                                    )
                                    state["editing_id"] = None
                                    ui.notify(f"Updated technology '{(n_in.value or '').strip()}'", type="positive")
                                    refresh_modal()
                                    on_changed()
                                except Exception as exc:
                                    ui.notify(f"Update failed: {exc}", type="negative")

                            def _cancel_inline() -> None:
                                state["editing_id"] = None
                                tech_table.refresh()

                            with ui.row().classes("w-24 justify-end gap-0.5 shrink-0"):
                                ui.button(icon="check", on_click=_save_inline).props("flat round dense size=xs").classes(
                                    "ll-btn-positive"
                                ).tooltip("Save")
                                ui.button(icon="close", on_click=_cancel_inline).props("flat round dense size=xs").classes(
                                    "ll-btn-ghost"
                                ).tooltip("Cancel")
                    else:
                        fam = vendor_family_for_tech(t["name"], t["vendor"])
                        v_hex = VENDOR_COLORS.get(fam) or VENDOR_COLORS["OTHER"]
                        cfg_cnt = int(t.get("config_count") or 0)
                        role_bits = []
                        if t.get("generates_frames"):
                            role_bits.append("FG")
                        if t.get("reduces_latency"):
                            role_bits.append("Lat")
                        role_str = " + ".join(role_bits) if role_bits else "Other"

                        with ui.row().classes(
                            "w-full items-center text-xs px-3 py-1.5 ll-divider-t ll-row-hover flex-nowrap gap-2"
                        ):
                            ui.label(t["name"]).classes("flex-1 min-w-[10rem] font-medium ll-text truncate")
                            with ui.row().classes("w-44 shrink-0 items-center gap-1.5 flex-nowrap min-w-0"):
                                ui.element("span").classes("ll-dot").style(f"background-color: {v_hex};")
                                ui.label(t["vendor"]).classes("ll-text truncate")
                            ui.label(t["integration_layer"]).classes(
                                "w-36 shrink-0 ll-text-muted text-[0.6875rem] ll-num truncate"
                            )
                            ui.label(t["mechanism"]).classes(
                                "w-36 shrink-0 ll-text-subtle text-[0.6875rem] ll-num truncate"
                            )
                            ui.label(role_str).classes("w-24 shrink-0 ll-tag ll-tag-neutral")
                            ui.label(str(cfg_cnt)).classes("w-16 text-right shrink-0 ll-num ll-text-muted")
                            with ui.row().classes("w-24 justify-end gap-0.5 shrink-0"):
                                ui.button(
                                    icon="edit",
                                    on_click=lambda xid=tid: (state.__setitem__("editing_id", xid), tech_table.refresh()),
                                ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Edit inline")
                                del_btn = ui.button(
                                    icon="delete_outline",
                                    on_click=lambda xid=tid: on_delete("pipeline_technology", xid),
                                ).props("flat round dense size=xs").classes("ll-btn-danger-ghost").tooltip(
                                    "Delete" if cfg_cnt == 0 else f"In use by {cfg_cnt} config(s)"
                                )
                                if cfg_cnt > 0:
                                    del_btn.disable()

        tech_table()
