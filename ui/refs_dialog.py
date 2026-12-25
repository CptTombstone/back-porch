from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable

from nicegui import background_tasks, run, ui

from analysis.case_matrix import SCENE_LOAD_PROFILES, detect_vendor_casing_duplicates
from analysis.settings import (
    COMMON_SETTING_TEMPLATES,
    INSTRUCTION_SUGGESTIONS,
    MODEL_VARIANT_SUGGESTIONS,
    PIPELINE_STAGE_CATEGORIES,
    SCALING_MODE_OPTIONS,
    coerce_setting_value,
    default_render_scale_for_mode,
    format_model_preset,
    format_preset_variant_clause,
    format_scaling_clause,
    format_setting_token,
    format_setting_value,
    is_reconstruction_tech,
    model_preset_suggestions_for_tech,
    normalize_setting_key,
    parse_allowed_values,
    parse_json_dict,
    suggest_model_variant_for_preset,
)
from capture.watcher import get_capture_manager
import services
from ui.app_compat_picker import render_app_tech_compat_picker
from ui.colors import VENDOR_COLORS, vendor_family_for_tech
from ui.hwinfo_picker import render_hwinfo_config_section
from ui.identity_sync_panel import render_identity_sync_tab
from ui.refresh_coalescer import guard_refreshable
from ui.helpers import (
    confirm_dialog,
    current_client,
    fg_factor_label,
    is_warp_tech,
    parse_extra,
    safe_notify,
)


_TABS_CONFIG = [
    ("app", "Applications"),
    ("tech", "Pipeline Tech Configs"),
    ("technologies", "Technologies & DB"),
    ("identity", "Identity & Merge"),
    ("display", "Displays"),
    ("system", "System Profiles"),
    ("os", "Operating Systems"),
    ("peripheral", "Peripherals"),
]

_TECH_MODES = ["ON", "OFF", "BOOST", "FIXED", "ADAPTIVE", "DYNAMIC", "WARP_ONLY", "WARP_EXTRA_FRAMES", "CUSTOM"]
_RECON_MODES = ["ON", "OFF"]
_STAGE_CATEGORY_LABELS = {
    "reconstruction": "Reconstruction",
    "frame_gen": "Frame Gen",
    "latency": "Latency",
    "other": "Other",
}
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
        form_title="System Profile (Hardware & Tuning)",
        entity_label="System Profile",
        grid_cols=3,
        fields=(
            FieldSpec("cpu", "CPU *", required=True, placeholder="e.g. Ryzen 7 9800X3D"),
            FieldSpec("gpu", "GPU *", required=True, placeholder="e.g. RTX 5090"),
            FieldSpec("ram", "RAM (optional)", placeholder="e.g. 64GB DDR5-6000 CL30"),
            FieldSpec("tuning_notes", "Tuning / Notes (optional)", placeholder="e.g. Stock / Undervolt 0.890V / PBO -20"),
            FieldSpec("gpu_ref_clock_mhz", "GPU Ref Clock (MHz)", kind="number", positive=True, min_val=1, step=10, placeholder="e.g. 2950", num_type=float),
            FieldSpec("gpu_idle_power_w", "GPU Idle Power (W)", kind="number", min_val=0, step=1, placeholder="e.g. 40", num_type=float),
            FieldSpec("gpu_tdp_w", "GPU TDP (W)", kind="number", positive=True, min_val=1, step=5, placeholder="e.g. 575", num_type=float),
        ),
        save_fn=services.save_system_profile,
        columns=(
            ("CPU", "flex-1", lambda s: s["cpu"], "ll-text"),
            ("GPU", "flex-1", lambda s: s["gpu"], "font-medium ll-text"),
            ("RAM / Tuning", "flex-1", lambda s: " · ".join(p for p in (s.get("ram"), s.get("tuning_notes")) if p) or "Stock", "ll-text-muted truncate"),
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

    modal_ref: dict[str, Callable[[], None]] = {}

    def _safe_modal_refresh() -> None:
        fn = modal_ref.get("fn")
        if fn is not None:
            fn()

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
            _safe_modal_refresh()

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
                _safe_modal_refresh()
                on_changed()
            except Exception as exc:
                ui.notify(f"Cannot delete (likely referenced by a test case): {exc}", type="negative")

        def _do_sync_catalog_now() -> None:
            try:
                res = services.sync_reference_catalog(force=True)
                if res.get("skipped"):
                    ui.notify(f"Catalog sync skipped ({res.get('reason') or 'no catalog files'})", type="info")
                else:
                    ui.notify(
                        f"Catalog synced: {res['added']} added, {res['updated']} updated, {res['unchanged']} unchanged",
                        type="positive",
                    )
                _safe_modal_refresh()
                on_changed()
            except Exception as exc:
                ui.notify(f"Catalog sync failed: {exc}", type="negative")

        with ui.column().classes("w-full flex-nowrap gap-3 p-4").style(f"height: {height_css};"):
            with ui.row().classes("w-full items-center justify-between gap-2 ll-border-b shrink-0 flex-wrap"):
                with ui.row().classes("gap-1 flex-wrap"):
                    for tid, label in _TABS_CONFIG:
                        cls = "ll-tab ll-tab--active" if state["tab"] == tid else "ll-tab"
                        ui.button(label, on_click=lambda t=tid: switch_tab(t)).props("flat dense no-caps").classes(cls)
                ui.button(
                    "Sync Catalog",
                    icon="sync",
                    color=None,
                    on_click=_do_sync_catalog_now,
                ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5 mb-1 shrink-0").tooltip(
                    "Idempotently import shared Technologies, Pipeline Configs, and Applications from catalog/ without removing local data"
                )

            if state["tab"] == "app":
                _render_applications_tab(ref_data, state, handle_delete, _safe_modal_refresh, on_changed)
            elif state["tab"] == "tech":
                _render_tech_tab(ref_data, get_source, state, handle_delete, _safe_modal_refresh, on_changed)
            elif state["tab"] == "technologies":
                _render_technologies_tab(ref_data, state, handle_delete, _safe_modal_refresh, on_changed)
            elif state["tab"] == "identity":
                render_identity_sync_tab(
                    on_changed=on_changed,
                    refresh_modal=_safe_modal_refresh,
                    state=state,
                )
            else:
                _render_generic_ref_tab(
                    _GENERIC_TAB_SPECS[state["tab"]],
                    ref_data,
                    get_source,
                    state,
                    handle_delete,
                    _safe_modal_refresh,
                    on_changed,
                )

    modal_content()
    modal_ref["fn"] = guard_refreshable(modal_content)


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
    local_author_id: str | None = None,
    show_owner_badges: bool = False,
) -> None:
    local_aid = str(local_author_id or "").strip()
    has_imported = any(
        local_aid and str(it.get("author_id") or "").strip() and str(it.get("author_id") or "").strip() != local_aid
        for it in items
    )
    render_owner = bool(show_owner_badges and has_imported)
    with ui.element("div").classes("w-full flex-1 min-h-0 ll-panel overflow-y-auto"):
        with ui.row().classes("w-full ll-table-head px-3 py-1.5 sticky top-0 z-10 flex-nowrap gap-2"):
            for header, width_cls, _, _ in columns:
                ui.label(header).classes(width_cls)
            if render_owner:
                ui.label("Owner").classes("w-32 shrink-0")
            ui.label("Actions").classes("w-20 text-right shrink-0")

        for item in items:
            iid = item["id"]
            row = ui.row().classes(
                "w-full items-center text-xs px-3 py-1.5 ll-divider-t cursor-pointer ll-row-hover flex-nowrap gap-2"
            ).on("click", lambda _e, xid=iid: on_clone(xid))
            if row_tooltip:
                row.tooltip(row_tooltip)
            with row:
                for _, width_cls, getter, extra_cls in columns:
                    ui.label(getter(item)).classes(f"{width_cls} {extra_cls}".strip())
                if render_owner:
                    item_aid = str(item.get("author_id") or "").strip()
                    is_remote = bool(local_aid and item_aid and item_aid != local_aid)
                    with ui.row().classes("w-32 shrink-0 items-center"):
                        if is_remote:
                            owner_nm = str(item.get("author_name") or "").strip() or "Imported"
                            ui.label(f"Imported · {owner_nm}").classes(
                                "ll-badge ll-badge-info text-[0.625rem] truncate max-w-full"
                            ).tooltip(f"Owned by {owner_nm} ({item_aid})")
                        else:
                            ui.label("Local").classes("ll-badge ll-badge-neutral text-[0.625rem]")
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
        local_author_id=ref_data.get("local_author_id"),
        show_owner_badges=True,
    )


# --- Custom Tab: Pipeline Tech Configs (Latency Reduction + Frame Gen + Reflex 2 Frame Warp) ---


def _format_tech_table_version(c: dict[str, Any]) -> str:
    app_v = str(c.get("app_version") or "").strip()
    mod_v = str(c.get("model_version") or "").strip()
    if is_reconstruction_tech(c):
        if mod_v and app_v:
            return f"Model {mod_v} ({app_v})"
        if mod_v:
            return f"Model {mod_v}"
        return app_v or "—"
    return " / ".join(p for p in (app_v, mod_v) if p) or "—"


def _format_tech_table_config(c: dict[str, Any]) -> str:
    if is_reconstruction_tech(c):
        bits: list[str] = []
        mode = str(c.get("mode") or "ON").strip().upper()
        if mode == "OFF":
            bits.append("OFF")
        sc = format_scaling_clause(c.get("scaling_mode"), c.get("render_scale_pct"))
        if sc:
            bits.append(sc)
        pv = format_preset_variant_clause(
            c.get("model_preset"), c.get("model_variant"), c.get("instruction")
        )
        if pv:
            bits.append(pv)
        return " · ".join(bits) if bits else mode
    base = fg_factor_label(c["mode"], c.get("multiplier"), c.get("target_fps"), adaptive_prefix="Target ") or c["mode"]
    mp = format_model_preset(c.get("model_preset"))
    if mp:
        return f"{base} · {mp}"
    return base


def _format_tech_table_details(c: dict[str, Any]) -> str:
    parts: list[str] = []
    if not is_reconstruction_tech(c):
        qp = str(c.get("quality_preset") or "").strip()
        mp = format_model_preset(c.get("model_preset"))
        qp_norm = format_model_preset(qp) if qp else None
        if qp and (not mp or (qp.lower() != mp.lower() and (qp_norm or "").lower() != mp.lower())):
            parts.append(qp)
    for k, v in parse_extra(c.get("extra_params")).items():
        parts.append(f"{k}: {v}")
    return ", ".join(parts) if parts else "—"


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
        init_tech_obj = tech_by_id.get(default_tech) or {}
        init_is_recon = is_reconstruction_tech(init_tech_obj)
        default_mode = item["mode"] if item else ("ON" if init_is_recon else "FIXED")

        known_keys = {
            "capture_api",
            "queue_target",
            "flow_scale",
            "draw_ahead",
            "input_delay",
            "warp_generated_frames",
            "model_preset",
            "model_architecture",
            "model_variant",
            "instruction",
            "scaling_mode",
            "render_scale_pct",
        }
        other_extra = {k: v for k, v in extra.items() if k not in known_keys}

        init_preset_val = format_model_preset((item or {}).get("model_preset")) or ""
        init_variant_val = str((item or {}).get("model_variant") or "").strip()
        init_instr_val = str((item or {}).get("instruction") or "").strip()
        init_scaling_val = str((item or {}).get("scaling_mode") or "").strip()
        if init_scaling_val.lower() == "dlaa / native":
            init_scaling_val = "Native"
        init_scale_pct = (item or {}).get("render_scale_pct")

        def _preset_opts_for_tech(t_obj: dict[str, Any], cur: str = "") -> list[str]:
            opts = list(model_preset_suggestions_for_tech(t_obj.get("name")))
            if cur and cur not in opts:
                opts.append(cur)
            return opts

        def _variant_opts(cur: str = "") -> list[str]:
            opts = list(MODEL_VARIANT_SUGGESTIONS)
            if cur and cur not in opts:
                opts.append(cur)
            return opts

        def _instr_opts(cur: str = "") -> list[str]:
            opts = list(INSTRUCTION_SUGGESTIONS)
            if cur and cur not in opts:
                opts.append(cur)
            return opts

        with ui.column().classes("w-full pb-3 ll-divider-b gap-2.5 shrink-0"):
            _form_header("Pipeline Tech Config", state, cancel_edit)

            # Row 1: Technology, Mode, Model Version, App / Mod Version (+ Multiplier / Target FPS / Preset for non-recon)
            with ui.grid(columns=4).classes("w-full gap-2.5"):
                tech_sel = ui.select(tech_opts, value=default_tech, label="Technology").props("dense outlined").classes("col-span-2")
                mode_sel = ui.select(
                    _RECON_MODES if init_is_recon else _TECH_MODES,
                    value=default_mode,
                    label="Mode",
                ).props("dense outlined")
                model_ver = ui.input(
                    "Model Version",
                    value=(item or {}).get("model_version") or "",
                    placeholder="e.g. 310.9.16.0 / 4.0.2 / 2.0.2",
                ).props("dense outlined")

                app_ver = ui.input(
                    "App / Mod Version (optional)",
                    value=(item or {}).get("app_version") or "",
                    placeholder="e.g. OptiScaler / 3.3.0",
                ).props("dense outlined")
                preset = ui.input(
                    "Quality Preset",
                    value=(item or {}).get("quality_preset") or "",
                    placeholder="e.g. Performance",
                ).props("dense outlined")
                fg_preset_sel = ui.select(
                    _preset_opts_for_tech(init_tech_obj, init_preset_val),
                    value=init_preset_val or None,
                    label="Model Preset",
                    with_input=True,
                    new_value_mode="add-unique",
                ).props("dense outlined clearable")
                mult_in = ui.number("Multiplier", value=(item or {}).get("multiplier"), min=0.5, step=0.5, placeholder="e.g. 2 or 4").props("dense outlined")
                target_in = ui.number("Target FPS", value=(item or {}).get("target_fps"), min=1, placeholder="e.g. 144").props("dense outlined")

            # Row 2 (Reconstruction stage): Scaling Mode, Render Scale (%), Model Preset, Model Arch, Instruction (optional)
            with ui.grid(columns=5).classes("w-full gap-2.5 ll-callout ll-callout-ok p-2.5") as recon_box:
                recon_scaling_sel = ui.select(
                    list(SCALING_MODE_OPTIONS),
                    value=init_scaling_val if init_scaling_val in SCALING_MODE_OPTIONS else (init_scaling_val or None),
                    label="Scaling Mode",
                    with_input=True,
                    new_value_mode="add-unique",
                ).props("dense outlined clearable")
                recon_scale_in = ui.number(
                    "Render Scale (%)",
                    value=init_scale_pct,
                    min=10,
                    max=200,
                    step=1,
                    placeholder="e.g. 67",
                ).props("dense outlined").classes("ll-num")
                recon_preset_sel = ui.select(
                    _preset_opts_for_tech(init_tech_obj, init_preset_val),
                    value=init_preset_val or None,
                    label="Model Preset",
                    with_input=True,
                    new_value_mode="add-unique",
                ).props("dense outlined clearable")
                recon_variant_sel = ui.select(
                    _variant_opts(init_variant_val),
                    value=init_variant_val or None,
                    label="Model Arch",
                    with_input=True,
                    new_value_mode="add-unique",
                ).props("dense outlined clearable")
                recon_instr_sel = ui.select(
                    _instr_opts(init_instr_val),
                    value=init_instr_val or None,
                    label="Instruction (optional)",
                    with_input=True,
                    new_value_mode="add-unique",
                ).props("dense outlined clearable")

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

            def _on_scaling_change(e: Any) -> None:
                sm_val = str(e.value or "").strip()
                if sm_val and sm_val.lower() != "custom":
                    pct = default_render_scale_for_mode(sm_val)
                    if pct is not None:
                        recon_scale_in.set_value(int(pct) if pct.is_integer() else pct)

            def _on_recon_preset_change(e: Any) -> None:
                tech = tech_by_id.get(tech_sel.value) or {}
                suggested = suggest_model_variant_for_preset(tech.get("name"), e.value)
                if suggested:
                    opts_now = list(recon_variant_sel.options or [])
                    if suggested not in opts_now:
                        opts_now.append(suggested)
                        recon_variant_sel.options = opts_now
                        recon_variant_sel.update()
                    recon_variant_sel.set_value(suggested)

            recon_scaling_sel.on_value_change(_on_scaling_change)
            recon_preset_sel.on_value_change(_on_recon_preset_change)

            def sync_visibility(*, tech_changed: bool = False) -> None:
                tech = tech_by_id.get(tech_sel.value) or {}
                is_recon = is_reconstruction_tech(tech)
                t_up = str(tech.get("name") or "").upper()
                is_dlss_fg = bool(tech.get("generates_frames")) and "DLSS" in t_up

                if tech_changed:
                    mode_sel.options = _RECON_MODES if is_recon else _TECH_MODES
                    if is_recon and mode_sel.value not in _RECON_MODES:
                        mode_sel.value = "ON"
                    elif not is_recon and mode_sel.value == "OFF":
                        mode_sel.value = "FIXED" if tech.get("generates_frames") else "ON"
                    mode_sel.update()

                    new_p_opts = _preset_opts_for_tech(tech, str(recon_preset_sel.value or ""))
                    recon_preset_sel.options = new_p_opts
                    recon_preset_sel.update()
                    fg_preset_sel.options = _preset_opts_for_tech(tech, str(fg_preset_sel.value or ""))
                    fg_preset_sel.update()

                recon_box.set_visibility(is_recon)
                preset.set_visibility((not is_recon) and (not is_dlss_fg))
                fg_preset_sel.set_visibility(is_dlss_fg)
                mult_in.set_visibility((not is_recon) and mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES"))
                target_in.set_visibility((not is_recon) and mode_sel.value == "ADAPTIVE")
                lsfg_box.set_visibility(t_up == "LSFG")
                r2_box.set_visibility(is_warp_tech(tech))

            tech_sel.on_value_change(lambda _: sync_visibility(tech_changed=True))
            mode_sel.on_value_change(lambda _: sync_visibility(tech_changed=False))
            sync_visibility(tech_changed=False)

            def save() -> None:
                if not tech_sel.value:
                    ui.notify("Select a technology", type="warning")
                    return
                tech = tech_by_id.get(tech_sel.value) or {}
                is_recon = is_reconstruction_tech(tech)
                t_up = str(tech.get("name") or "").upper()
                is_dlss_fg = bool(tech.get("generates_frames")) and "DLSS" in t_up

                if not is_recon and mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES") and mult_in.value is not None and float(mult_in.value) <= 0:
                    ui.notify("Multiplier must be positive", type="warning")
                    return
                if not is_recon and mode_sel.value == "ADAPTIVE" and target_in.value is not None and float(target_in.value) <= 0:
                    ui.notify("Target FPS must be positive", type="warning")
                    return

                ok, parsed_c = _parse_json_object((custom_extra_in.value or "").strip(), "Additional Extra Params")
                if not ok:
                    return
                ep: dict[str, Any] = dict(parsed_c or {})

                if t_up == "LSFG":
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

                if is_recon:
                    sm_val = (str(recon_scaling_sel.value or "").strip() or None)
                    rs_val = float(recon_scale_in.value) if recon_scale_in.value not in (None, "") else None
                    mp_val = format_model_preset(recon_preset_sel.value)
                    mv_val = (str(recon_variant_sel.value or "").strip() or None)
                    ins_val = (str(recon_instr_sel.value or "").strip() or None)
                    qp_val = None
                elif is_dlss_fg:
                    sm_val, rs_val, mv_val, ins_val = None, None, None, None
                    mp_val = format_model_preset(fg_preset_sel.value)
                    qp_val = mp_val
                else:
                    sm_val, rs_val, mp_val, mv_val, ins_val = None, None, None, None, None
                    qp_val = (preset.value or "").strip() or None

                payload = {
                    "technology_id": tech_sel.value,
                    "app_version": (app_ver.value or "").strip() or None,
                    "model_version": (model_ver.value or "").strip() or None,
                    "quality_preset": qp_val,
                    "scaling_mode": sm_val,
                    "render_scale_pct": rs_val,
                    "model_preset": mp_val,
                    "model_variant": mv_val,
                    "instruction": ins_val,
                    "mode": mode_sel.value,
                    "multiplier": mult_in.value if ((not is_recon) and mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES")) else None,
                    "target_fps": int(target_in.value) if ((not is_recon) and mode_sel.value == "ADAPTIVE" and target_in.value is not None) else None,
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
            ("Layer", "w-24", lambda c: c.get("integration_layer") or "—", "ll-text-muted text-[0.6875rem]"),
            ("Model / App", "w-36", _format_tech_table_version, "ll-num ll-text truncate"),
            ("Mode / Config", "w-56", _format_tech_table_config, "ll-num ll-text-accent truncate"),
            ("Details / Extra", "flex-1", _format_tech_table_details, "ll-num ll-text-muted truncate"),
        ],
        items=ref_data["pipeline_tech_configs"],
        table_name="pipeline_tech_config",
        on_clone=start_clone,
        on_edit=start_edit,
        on_delete=on_delete,
    )


# --- Zero-JSON Application, Tracked Settings & Form-Driven Preset Workbench ---

_SETTING_TYPE_LABELS: dict[str, str] = {
    "choice": "Choice",
    "boolean": "Toggle",
    "number": "Number",
    "text": "Text",
}


def open_preset_editor_dialog(
    application_id: int,
    *,
    editing_preset: dict[str, Any] | None = None,
    duplicate_from: dict[str, Any] | None = None,
    allow_app_switch: bool = False,
    on_saved: Callable[[int, int], None],
) -> None:
    """Form-driven zero-JSON preset editor built dynamically from `application_setting_def`."""
    ref_init = services.get_reference_data()
    apps = ref_init.get("applications") or []
    app_by_id = {int(a["id"]): a for a in apps}
    if int(application_id) not in app_by_id:
        if not apps:
            ui.notify("Add an Application first.", type="warning")
            return
        application_id = int(apps[0]["id"])

    src = editing_preset or duplicate_from or {}
    init_name = str(src.get("name") or "")
    if duplicate_from and init_name:
        init_name = f"{init_name} (Copy)"
    init_settings = parse_json_dict(src.get("settings_json"))

    dlg_state: dict[str, Any] = {
        "ref_data": ref_init,
        "app_id": int(application_id),
        "name": init_name,
        "values": dict(init_settings),
        "raw_json_override": None,
        "show_quick_track": False,
        "quick_track_choices": [],
    }

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-3 flex flex-col flex-nowrap overflow-hidden").style(
        "width: 44rem; max-width: 95vw; max-height: 88vh;"
    ):
        title_txt = (
            f"Edit Preset #{editing_preset['id']}"
            if editing_preset
            else ("Duplicate Preset" if duplicate_from else "New Settings Preset")
        )
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b shrink-0"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("tune", size="17px").classes("ll-text-accent")
                ui.label(title_txt).classes("text-sm font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        @ui.refreshable
        def body() -> None:
            rd = dlg_state["ref_data"]
            cur_aid = int(dlg_state["app_id"])
            cur_app = next((a for a in (rd.get("applications") or []) if int(a["id"]) == cur_aid), None)
            defs = [
                d
                for d in (rd.get("application_setting_defs") or [])
                if int(d["application_id"]) == cur_aid
            ]
            tracked_keys = {str(d["setting_key"]) for d in defs}
            vals = dlg_state["values"]

            with ui.column().classes("w-full flex-1 min-h-0 overflow-y-auto pr-1 gap-3"):
                with ui.grid(columns=2).classes("w-full gap-2.5"):
                    if allow_app_switch and editing_preset is None:
                        app_opts = {int(a["id"]): str(a["title"]) for a in (rd.get("applications") or [])}
                        ui.select(
                            app_opts,
                            value=cur_aid,
                            label="Application *",
                            on_change=lambda e: (
                                dlg_state.__setitem__("app_id", int(e.value)),
                                body.refresh(),
                            ),
                        ).props("dense outlined")
                    else:
                        with ui.column().classes("gap-0.5 justify-center px-2 py-1 ll-surface-inset ll-border").style(
                            "border-radius: 2px;"
                        ):
                            ui.label("Application").classes("text-[0.65rem] ll-text-subtle uppercase tracking-wider")
                            ui.label((cur_app or {}).get("title") or f"App #{cur_aid}").classes("text-xs font-semibold ll-text truncate")

                    ui.input(
                        "Preset Name *",
                        value=dlg_state["name"],
                        placeholder="e.g. Ultra / RT Overdrive",
                        on_change=lambda e: dlg_state.__setitem__("name", str(e.value or "")),
                    ).props("dense outlined")

                # Tracked Settings Dynamic Controls
                with ui.row().classes("w-full items-center justify-between gap-2 pt-1"):
                    ui.label(f"Tracked Settings ({len(defs)})").classes("ll-section-label")
                    ui.button(
                        "+ Track another setting",
                        color=None,
                        on_click=lambda: (
                            dlg_state.__setitem__("show_quick_track", not dlg_state["show_quick_track"]),
                            body.refresh(),
                        ),
                    ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2 ll-text-accent")

                if dlg_state["show_quick_track"]:
                    with ui.column().classes("w-full ll-surface-inset ll-border p-2.5 gap-2").style("border-radius: 2px;"):
                        ui.label("Quick-Add Tracked Setting").classes("text-xs font-semibold ll-text")
                        qt_lbl = ui.input("Setting Label *", placeholder="e.g. Volumetric Clouds").props("dense outlined").classes("w-full")
                        with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                            qt_type = ui.select(
                                _SETTING_TYPE_LABELS,
                                value="choice",
                                label="Type",
                            ).props("dense outlined").classes("w-32 shrink-0")
                            qt_choices_in = ui.input(
                                "Ordered Choices (comma-separated)",
                                placeholder="e.g. Low, Medium, High, Ultra",
                            ).props("dense outlined").classes("flex-1")

                        def _sync_qt() -> None:
                            qt_choices_in.set_visibility(qt_type.value == "choice")

                        qt_type.on_value_change(lambda _: _sync_qt())
                        _sync_qt()

                        def _add_quick_setting() -> None:
                            lbl_s = (qt_lbl.value or "").strip()
                            if not lbl_s:
                                ui.notify("Enter a setting label.", type="warning")
                                return
                            choices = [
                                c.strip()
                                for c in str(qt_choices_in.value or "").split(",")
                                if c.strip()
                            ]
                            try:
                                services.save_application_setting_def(
                                    {
                                        "application_id": cur_aid,
                                        "display_label": lbl_s,
                                        "value_type": qt_type.value,
                                        "allowed_values": choices,
                                    }
                                )
                                dlg_state["ref_data"] = services.get_reference_data()
                                dlg_state["show_quick_track"] = False
                                ui.notify(f"Tracked '{lbl_s}'", type="positive")
                                body.refresh()
                            except Exception as exc:
                                ui.notify(f"Failed adding setting: {exc}", type="negative")

                        with ui.row().classes("w-full justify-end gap-1.5"):
                            ui.button(
                                "Cancel",
                                color=None,
                                on_click=lambda: (dlg_state.__setitem__("show_quick_track", False), body.refresh()),
                            ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2")
                            ui.button("Add Setting", color=None, on_click=_add_quick_setting).props(
                                "dense no-caps"
                            ).classes("ll-btn-primary text-xs px-2.5")

                if not defs:
                    with ui.row().classes("w-full ll-callout ll-callout-info items-center gap-2"):
                        ui.icon("info_outline", size="15px").classes("ll-text-info shrink-0")
                        ui.label(
                            "No tracked settings defined on this Application yet. Click '+ Track another setting' above or add Common Knobs in Applications."
                        ).classes("text-xs ll-text-muted")
                else:
                    with ui.column().classes("w-full gap-2"):
                        for sd in defs:
                            sd_id = int(sd["id"])
                            skey = str(sd["setting_key"])
                            slabel = str(sd["display_label"])
                            stype = str(sd.get("value_type") or "choice")
                            allowed = parse_allowed_values(sd.get("allowed_values_json"))
                            cur_val = vals.get(skey)

                            with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                                ui.label(slabel).classes("w-40 shrink-0 text-xs font-medium ll-text truncate").tooltip(
                                    f"key: {skey}"
                                )

                                if stype == "choice":
                                    opt_list = list(allowed)
                                    cur_str = str(cur_val).strip() if cur_val not in (None, "") else ""
                                    if cur_str and cur_str not in opt_list:
                                        opt_list.append(cur_str)
                                    sel_opts = {"": "— Unset —", **{v: v for v in opt_list}}

                                    def _on_choice(e: Any, k: str = skey) -> None:
                                        if e.value in (None, ""):
                                            vals.pop(k, None)
                                        else:
                                            vals[k] = str(e.value)

                                    ui.select(
                                        sel_opts,
                                        value=cur_str if cur_str in sel_opts else "",
                                        on_change=_on_choice,
                                    ).props("dense outlined").classes("flex-1 min-w-0")

                                    # Quick "+ Value" popover to append a new choice directly back to the setting def
                                    with ui.button(icon="add", color=None).props("flat round dense size=xs").classes(
                                        "ll-btn-ghost shrink-0"
                                    ).tooltip(f"Add new choice value to {slabel}"):
                                        with ui.menu().classes("p-2.5 gap-2"):
                                            nv_in = ui.input("New choice value", placeholder="e.g. Psycho").props(
                                                "dense outlined"
                                            ).classes("w-44")
                                            save_to_def = ui.checkbox("Save to setting options", value=True).props(
                                                "dense"
                                            ).classes("text-xs")

                                            def _apply_new_choice(
                                                x_sd_id: int = sd_id,
                                                k: str = skey,
                                                inp=nv_in,
                                                chk=save_to_def,
                                            ) -> None:
                                                v_txt = (inp.value or "").strip()
                                                if not v_txt:
                                                    return
                                                try:
                                                    if chk.value:
                                                        services.append_allowed_value_to_setting_def(x_sd_id, v_txt)
                                                        dlg_state["ref_data"] = services.get_reference_data()
                                                    vals[k] = v_txt
                                                    body.refresh()
                                                except Exception as exc:
                                                    ui.notify(f"Failed adding value: {exc}", type="negative")

                                            ui.button("Apply", color=None, on_click=_apply_new_choice).props(
                                                "dense no-caps"
                                            ).classes("ll-btn-primary text-xs px-2.5 w-full")

                                elif stype == "boolean":
                                    is_set = skey in vals and vals[skey] is not None
                                    bool_val = bool(vals[skey]) if is_set else False

                                    with ui.row().classes("flex-1 items-center gap-3 flex-nowrap"):
                                        def _on_sw(e: Any, k: str = skey) -> None:
                                            vals[k] = bool(e.value)
                                            body.refresh()

                                        ui.switch(
                                            "On" if (is_set and bool_val) else ("Off" if is_set else "Unset"),
                                            value=bool_val,
                                            on_change=_on_sw,
                                        ).props("dense").classes("text-xs")
                                        if is_set:
                                            ui.button(
                                                "Clear",
                                                color=None,
                                                on_click=lambda k=skey: (vals.pop(k, None), body.refresh()),
                                            ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.6875rem] px-1.5")

                                elif stype == "number":
                                    def _on_num(e: Any, k: str = skey) -> None:
                                        if e.value in (None, ""):
                                            vals.pop(k, None)
                                        else:
                                            vals[k] = coerce_setting_value(e.value, "number")

                                    num_init = coerce_setting_value(cur_val, "number") if cur_val not in (None, "") else None
                                    ui.number(
                                        value=num_init if isinstance(num_init, (int, float)) else None,
                                        placeholder="Unset",
                                        on_change=_on_num,
                                    ).props("dense outlined").classes("flex-1 ll-num")

                                else:
                                    def _on_txt(e: Any, k: str = skey) -> None:
                                        s = str(e.value or "").strip()
                                        if not s:
                                            vals.pop(k, None)
                                        else:
                                            vals[k] = s

                                    ui.input(
                                        value=str(cur_val) if cur_val not in (None, "") else "",
                                        placeholder="Unset",
                                        on_change=_on_txt,
                                    ).props("dense outlined").classes("flex-1")

                # Show any preserved untracked legacy keys subtly
                untracked = {k: v for k, v in vals.items() if k not in tracked_keys}
                if untracked:
                    with ui.row().classes("w-full items-center gap-1.5 flex-wrap pt-1"):
                        ui.label("Additional keys:").classes("text-[0.6875rem] ll-text-subtle")
                        for uk, uv in untracked.items():
                            ui.label(f"{uk}: {format_setting_value(uv)}").classes("ll-tag ll-tag-neutral")

                # Collapsed Advanced: Raw JSON inspection / power-user edit
                with ui.expansion("Advanced: Raw JSON", icon="code").props(
                    "dense header-class='text-xs ll-text-muted'"
                ).classes("w-full ll-surface-inset ll-border").style("border-radius: 2px;"):
                    raw_preview = json.dumps(vals, indent=2, sort_keys=True) if vals else "{}"
                    raw_area = ui.textarea(
                        value=raw_preview,
                        placeholder="{}",
                    ).props("dense outlined rows=4").classes("w-full font-mono text-xs p-2")

                    def _apply_raw_json() -> None:
                        ok, parsed = _parse_json_object((raw_area.value or "").strip(), "Raw JSON")
                        if not ok:
                            return
                        dlg_state["values"] = dict(parsed or {})
                        ui.notify("Applied Raw JSON to form", type="positive")
                        body.refresh()

                    with ui.row().classes("w-full justify-end px-2 pb-2"):
                        ui.button("Apply Raw JSON to Form", color=None, on_click=_apply_raw_json).props(
                            "dense no-caps"
                        ).classes("ll-btn-secondary text-xs px-2.5")

        body()

        def _save_preset() -> None:
            p_name = str(dlg_state["name"] or "").strip()
            if not p_name:
                ui.notify("Preset Name is required.", type="warning")
                return
            clean_vals = {
                k: v
                for k, v in dlg_state["values"].items()
                if v is not None and not (isinstance(v, str) and not v.strip())
            }
            try:
                saved_id = services.save_application_preset(
                    {
                        "application_id": int(dlg_state["app_id"]),
                        "name": p_name,
                        "settings_json": clean_vals or None,
                    },
                    item_id=int(editing_preset["id"]) if editing_preset else None,
                )
                ui.notify(f"Saved Preset '{p_name}'", type="positive")
                dlg.close()
                on_saved(int(saved_id), int(dlg_state["app_id"]))
            except Exception as exc:
                ui.notify(f"Save failed: {exc}", type="negative")

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t shrink-0"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button(
                "Update Preset" if editing_preset else "Save Preset",
                color=None,
                on_click=_save_preset,
            ).props("dense no-caps").classes("ll-btn-primary px-3.5")

    dlg.open()


def _render_applications_tab(
    ref_data: dict[str, list[dict[str, Any]]],
    state: dict[str, Any],
    on_delete: Callable[[str, int], None],
    refresh_modal: Callable[[], None],
    on_changed: Callable[[], None],
) -> None:
    apps = ref_data.get("applications") or []
    versions = ref_data.get("application_versions") or []
    scenes = ref_data.get("application_scenes") or []
    setting_defs = ref_data.get("application_setting_defs") or []
    presets = ref_data.get("application_presets") or []

    app_by_id = {int(a["id"]): a for a in apps}
    versions_by_app: dict[int, list[dict[str, Any]]] = {}
    for v in versions:
        versions_by_app.setdefault(int(v["application_id"]), []).append(v)
    scenes_by_app: dict[int, list[dict[str, Any]]] = {}
    for sc in scenes:
        scenes_by_app.setdefault(int(sc["application_id"]), []).append(sc)
    defs_by_app: dict[int, list[dict[str, Any]]] = {}
    for sd in setting_defs:
        defs_by_app.setdefault(int(sd["application_id"]), []).append(sd)
    presets_by_app: dict[int, list[dict[str, Any]]] = {}
    for p in presets:
        presets_by_app.setdefault(int(p["application_id"]), []).append(p)

    sel_app_id = state.get("selected_app_id")
    if sel_app_id is None or int(sel_app_id) not in app_by_id:
        sel_app_id = int(apps[0]["id"]) if apps else None
        state["selected_app_id"] = sel_app_id

    state.setdefault("editing_setting_def_id", None)
    state.setdefault("setting_form_open", False)
    state.setdefault("setting_draft_label", "")
    state.setdefault("setting_draft_type", "choice")
    state.setdefault("setting_draft_choices", [])

    def _select_app(aid: int) -> None:
        state["selected_app_id"] = int(aid)
        state["editing_setting_def_id"] = None
        state["setting_form_open"] = False
        refresh_modal()

    with ui.row().classes("w-full flex-1 min-h-0 gap-3 flex-nowrap overflow-hidden"):
        # =====================================================================
        # LEFT PANE (34%): Applications List + Compact Add/Edit Application
        # =====================================================================
        with ui.column().classes("h-full min-h-0 gap-2.5 flex-nowrap overflow-hidden").style("flex: 0 0 34%;"):
            @ui.refreshable
            def app_form() -> None:
                editing_app = (
                    app_by_id.get(int(state["editing_id"]))
                    if state["editing_id"] is not None
                    else None
                ) or {}

                def cancel_app() -> None:
                    state["editing_id"] = None
                    app_form.refresh()

                with ui.column().classes("w-full ll-panel p-2.5 gap-2 shrink-0"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(
                            f"Edit Application #{state['editing_id']}" if state["editing_id"] else "Add Application"
                        ).classes("ll-section-label")
                        if state["editing_id"]:
                            ui.button("Cancel", on_click=cancel_app).props("flat dense no-caps").classes(
                                "ll-btn-ghost text-xs px-1.5"
                            )
                    title_in = ui.input(
                        "Title *", value=editing_app.get("title") or "", placeholder="e.g. Cyberpunk 2077"
                    ).props("dense outlined").classes("w-full")
                    with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                        exe_in = ui.input(
                            "Executable",
                            value=editing_app.get("executable_name") or "",
                            placeholder="e.g. Cyberpunk2077.exe",
                        ).props("dense outlined").classes("flex-1 ll-num")

                        def save_app() -> None:
                            t_val = (title_in.value or "").strip()
                            if not t_val:
                                ui.notify("Application Title is required.", type="warning")
                                return
                            try:
                                new_id = services.save_application(
                                    {
                                        "title": t_val,
                                        "executable_name": (exe_in.value or "").strip() or None,
                                    },
                                    item_id=state["editing_id"],
                                )
                                state["editing_id"] = None
                                state["selected_app_id"] = int(new_id)
                                ui.notify(f"Saved Application '{t_val}'", type="positive")
                                refresh_modal()
                                on_changed()
                            except Exception as exc:
                                ui.notify(f"Save failed: {exc}", type="negative")

                        ui.button(
                            "Update" if state["editing_id"] else "+ Add",
                            color=None,
                            on_click=save_app,
                        ).props("dense no-caps").classes("ll-btn-primary text-xs px-3 shrink-0")

            app_form()

            with ui.element("div").classes("w-full flex-1 min-h-0 ll-panel overflow-y-auto"):
                with ui.row().classes("w-full ll-table-head px-3 py-1.5 sticky top-0 z-10 flex-nowrap gap-2"):
                    ui.label(f"Applications ({len(apps)})").classes("flex-1 min-w-0")
                    ui.label("Actions").classes("w-14 text-right shrink-0")

                if not apps:
                    ui.label("Add your first Application above.").classes("text-xs ll-text-subtle p-3")
                else:
                    for app in apps:
                        aid = int(app["id"])
                        is_sel = sel_app_id == aid
                        v_cnt = len(versions_by_app.get(aid) or [])
                        sc_cnt = len(scenes_by_app.get(aid) or [])
                        s_cnt = len(defs_by_app.get(aid) or [])
                        p_cnt = len(presets_by_app.get(aid) or [])
                        row_cls = "w-full items-center text-xs px-3 py-2 ll-divider-t cursor-pointer ll-row-hover flex-nowrap gap-2"
                        row_style = "background-color: var(--ll-selected);" if is_sel else ""

                        with ui.row().classes(row_cls).style(row_style).on(
                            "click", lambda _e, xid=aid: _select_app(xid)
                        ):
                            with ui.column().classes("flex-1 min-w-0 gap-0.5"):
                                ui.label(app["title"]).classes("font-semibold ll-text truncate")
                                if app.get("executable_name"):
                                    ui.label(app["executable_name"]).classes("ll-num text-[0.6875rem] ll-text-subtle truncate")
                                ui.label(
                                    f"{v_cnt} ver · {sc_cnt} scene{'s' if sc_cnt != 1 else ''} · "
                                    f"{s_cnt} setting{'s' if s_cnt != 1 else ''} · "
                                    f"{p_cnt} preset{'s' if p_cnt != 1 else ''}"
                                ).classes("text-[0.6875rem] ll-text-muted ll-num truncate")

                            with ui.row().classes("w-14 justify-end gap-0.5 shrink-0").on("click.stop", lambda: None):
                                def _edit_app(xid: int = aid) -> None:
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

        # =====================================================================
        # RIGHT PANE (66%): Selected Application Workbench (A, B, C)
        # =====================================================================
        with ui.column().classes("flex-1 h-full min-h-0 min-w-0 gap-3 flex-nowrap overflow-y-auto pr-1"):
            if sel_app_id is None or sel_app_id not in app_by_id:
                with ui.column().classes("w-full h-full items-center justify-center ll-panel p-6 gap-2"):
                    ui.icon("apps", size="28px").classes("ll-text-subtle")
                    ui.label("Select or add an Application on the left to manage its versions, tracked settings, and presets.").classes(
                        "text-xs ll-text-muted text-center"
                    )
                return

            sel_app = app_by_id[int(sel_app_id)]
            app_versions = versions_by_app.get(int(sel_app_id), [])
            app_scenes = scenes_by_app.get(int(sel_app_id), [])
            app_defs = defs_by_app.get(int(sel_app_id), [])
            app_presets = presets_by_app.get(int(sel_app_id), [])
            defs_by_key = {str(d["setting_key"]): d for d in app_defs}

            # Selected App Title Banner
            def _do_export_selected_app() -> None:
                try:
                    res = services.export_application_to_catalog(int(sel_app_id))
                    ui.notify(
                        f"Exported '{res['title']}' -> catalog/apps/{res['app_slug']}.json "
                        f"({res['versions']} ver · {res['scenes']} scenes · {res['settings']} settings · {res['presets']} presets)",
                        type="positive",
                    )
                except Exception as exc:
                    ui.notify(f"Catalog export failed: {exc}", type="negative")

            with ui.row().classes("w-full items-center justify-between gap-2 pb-1 ll-divider-b shrink-0"):
                with ui.row().classes("items-baseline gap-2 min-w-0 flex-wrap"):
                    ui.label(sel_app["title"]).classes("text-sm font-semibold ll-text")
                    if sel_app.get("executable_name"):
                        ui.label(sel_app["executable_name"]).classes("ll-num text-xs ll-text-subtle")
                ui.button(
                    "Export to Catalog",
                    icon="upload_file",
                    color=None,
                    on_click=_do_export_selected_app,
                ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5 shrink-0").tooltip(
                    "Write this Application's versions, scenes, supported technologies, tracked settings, and presets to catalog/apps/<slug>.json"
                )

            # -----------------------------------------------------------------
            # SECTION A: Versions Strip
            # -----------------------------------------------------------------
            def _open_version_dialog(editing_ver: dict[str, Any] | None = None) -> None:
                is_ver_edit = editing_ver is not None
                cur_lbl = str((editing_ver or {}).get("version_label") or "")
                cur_notes = str((editing_ver or {}).get("release_notes") or "")
                linked_cnt = int((editing_ver or {}).get("case_count") or 0)
                with ui.dialog() as ver_dlg, ui.card().classes("ll-dialog p-4 gap-3").style(
                    "width: 28rem; max-width: 92vw;"
                ):
                    with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
                        ui.label(
                            f"Edit Version — v{cur_lbl}" if is_ver_edit else f"Add Version — {sel_app['title']}"
                        ).classes("text-sm font-semibold ll-text")
                        ui.button(icon="close", on_click=ver_dlg.close).props("flat round dense size=sm").classes(
                            "ll-btn-ghost"
                        )
                    if is_ver_edit and linked_cnt > 0:
                        ui.label(
                            f"Renaming updates all {linked_cnt} linked test case{'s' if linked_cnt != 1 else ''} automatically."
                        ).classes("text-xs ll-text-muted")
                    ver_lbl_in = ui.input(
                        "Version Label *",
                        value=cur_lbl,
                        placeholder="e.g. 5.0 / 2.5.1 / Patch 1.4",
                    ).props("dense outlined").classes("w-full")
                    ver_notes_in = ui.input(
                        "Release Notes (optional)",
                        value=cur_notes,
                        placeholder="Optional note",
                    ).props("dense outlined").classes("w-full")

                    def _save_version() -> None:
                        v_txt = (ver_lbl_in.value or "").strip()
                        if not v_txt:
                            ui.notify("Enter a version label.", type="warning")
                            return
                        try:
                            services.save_application_version(
                                {
                                    "application_id": int(sel_app_id),
                                    "version_label": v_txt,
                                    "release_notes": (ver_notes_in.value or "").strip() or None,
                                },
                                item_id=int(editing_ver["id"]) if is_ver_edit else None,
                            )
                            ui.notify(
                                f"Updated version to v{v_txt}" if is_ver_edit else f"Added version v{v_txt}",
                                type="positive",
                            )
                            ver_dlg.close()
                            refresh_modal()
                            on_changed()
                        except Exception as exc:
                            ui.notify(f"Failed saving version: {exc}", type="negative")

                    ver_lbl_in.on("keydown.enter", lambda _e: _save_version())
                    ver_notes_in.on("keydown.enter", lambda _e: _save_version())
                    with ui.row().classes("w-full justify-end gap-2 pt-1"):
                        ui.button("Cancel", color=None, on_click=ver_dlg.close).props("flat dense no-caps").classes(
                            "ll-btn-ghost text-xs px-2.5"
                        )
                        ui.button(
                            "Save Changes" if is_ver_edit else "Save Version",
                            color=None,
                            on_click=_save_version,
                        ).props("dense no-caps").classes("ll-btn-primary text-xs px-3")
                ver_dlg.open()

            with ui.column().classes("w-full ll-panel p-3 gap-2 shrink-0"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    ui.label(f"A. Versions ({len(app_versions)})").classes("ll-section-label")
                    ui.button(
                        "+ Add Version",
                        icon="add",
                        color=None,
                        on_click=lambda: _open_version_dialog(None),
                    ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")

                if not app_versions:
                    ui.label("No patch/build versions recorded yet. Add versions to run patch-vs-patch sweeps.").classes(
                        "text-xs ll-text-subtle"
                    )
                else:
                    with ui.row().classes("w-full items-center gap-1.5 flex-wrap"):
                        for av in app_versions:
                            avid = int(av["id"])
                            v_lbl = str(av["version_label"])
                            c_cnt = int(av.get("case_count") or 0)
                            tip = f"v{v_lbl} · {c_cnt} test case{'s' if c_cnt != 1 else ''} · Click to edit"
                            if av.get("release_notes"):
                                tip += f"\n{av['release_notes']}"

                            def _del_version(xid: int = avid, lbl: str = v_lbl, cnt: int = c_cnt) -> None:
                                if cnt > 0:
                                    confirm_dialog(
                                        f"Version v{lbl} is referenced by {cnt} test case(s). Deleting it will detach those test cases from this version (runs and captures remain intact). Continue?",
                                        on_confirm=lambda: (
                                            services.delete_application_version(xid, force_detach=True),
                                            ui.notify(f"Deleted version v{lbl}", type="info"),
                                            refresh_modal(),
                                            on_changed(),
                                        ),
                                        confirm_label="Detach & Delete",
                                    )
                                else:
                                    try:
                                        services.delete_application_version(xid, force_detach=False)
                                        ui.notify(f"Deleted version v{lbl}", type="info")
                                        refresh_modal()
                                        on_changed()
                                    except Exception as exc:
                                        ui.notify(f"Cannot delete version: {exc}", type="negative")

                            with ui.row().classes("items-center gap-1 ll-tag ll-tag-neutral ll-num pr-1").tooltip(tip):
                                ui.label(f"v{v_lbl}").classes("font-semibold ll-text cursor-pointer").on(
                                    "click", lambda _e, v_obj=av: _open_version_dialog(v_obj)
                                )
                                if c_cnt > 0:
                                    ui.label(f"({c_cnt})").classes("text-[0.65rem] ll-text-subtle")
                                ui.button(
                                    icon="edit",
                                    color=None,
                                    on_click=lambda v_obj=av: _open_version_dialog(v_obj),
                                ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Edit / rename version")
                                ui.button(icon="close", color=None, on_click=_del_version).props(
                                    "flat round dense size=xs"
                                ).classes("ll-btn-ghost").tooltip("Delete version")

            # -----------------------------------------------------------------
            # SECTION B: Benchmark Scenes
            # -----------------------------------------------------------------
            def _open_scene_dialog(editing_sc: dict[str, Any] | None = None) -> None:
                is_sc_edit = editing_sc is not None
                init_lp = str((editing_sc or {}).get("load_profile") or "").strip() or None
                lp_opts = list(SCENE_LOAD_PROFILES)
                if init_lp and init_lp not in lp_opts:
                    lp_opts.append(init_lp)
                with ui.dialog() as sc_dlg, ui.card().classes("ll-dialog p-4 gap-3").style(
                    "width: 30rem; max-width: 92vw;"
                ):
                    with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
                        ui.label(
                            f"Edit Scene — {editing_sc['name']}" if is_sc_edit else f"Add Scene — {sel_app['title']}"
                        ).classes("text-sm font-semibold ll-text")
                        ui.button(icon="close", on_click=sc_dlg.close).props("flat round dense size=sm").classes(
                            "ll-btn-ghost"
                        )
                    sc_name_in = ui.input(
                        "Scene Name *",
                        value=str((editing_sc or {}).get("name") or ""),
                        placeholder="e.g. Lorville, Deep Space, Rostok, Built-in Benchmark",
                    ).props("dense outlined").classes("w-full")
                    sc_prof_in = ui.select(
                        lp_opts,
                        value=init_lp,
                        label="Load Profile (optional)",
                        with_input=True,
                        new_value_mode="add-unique",
                    ).props("dense outlined clearable").classes("w-full")
                    sc_notes_in = ui.textarea(
                        "Route / Save Notes (optional)",
                        value=str((editing_sc or {}).get("route_notes") or ""),
                        placeholder="Reproducible route, save slot, weather, or camera instructions",
                    ).props("dense outlined rows=3").classes("w-full")

                    def _save_scene() -> None:
                        s_name = (sc_name_in.value or "").strip()
                        if not s_name:
                            ui.notify("Scene Name is required.", type="warning")
                            return
                        lp_v = str(sc_prof_in.value or "").strip() or None
                        rn_v = (sc_notes_in.value or "").strip() or None
                        try:
                            if is_sc_edit:
                                services.update_application_scene(
                                    int(editing_sc["id"]), name=s_name, load_profile=lp_v, route_notes=rn_v
                                )
                                ui.notify(f"Updated scene '{s_name}'", type="positive")
                            else:
                                services.create_application_scene(
                                    int(sel_app_id), name=s_name, load_profile=lp_v, route_notes=rn_v
                                )
                                ui.notify(f"Added scene '{s_name}'", type="positive")
                            sc_dlg.close()
                            refresh_modal()
                            on_changed()
                        except Exception as exc:
                            ui.notify(f"Failed saving scene: {exc}", type="negative")

                    with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
                        ui.button("Cancel", on_click=sc_dlg.close).props("flat dense no-caps").classes(
                            "ll-btn-ghost px-3"
                        )
                        ui.button("Save Changes" if is_sc_edit else "Add Scene", on_click=_save_scene).props(
                            "dense no-caps"
                        ).classes("ll-btn-primary px-3.5")
                sc_dlg.open()

            with ui.column().classes("w-full ll-panel p-3 gap-2 shrink-0"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.column().classes("gap-0"):
                        ui.label(f"B. Benchmark Scenes ({len(app_scenes)})").classes("ll-section-label")
                        ui.label(
                            "Reusable in-game test locations/routes (e.g. Lorville vs. Deep Space) for matrix sweeps & run blocking."
                        ).classes("text-[0.6875rem] ll-text-subtle")
                    ui.button(
                        "+ Add Scene",
                        icon="add",
                        color=None,
                        on_click=lambda: _open_scene_dialog(None),
                    ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")

                if not app_scenes:
                    ui.label(
                        "No scenes defined yet (optional). Add scenes when identical settings run across distinct locations or benchmarks."
                    ).classes("text-xs ll-text-subtle")
                else:
                    with ui.element("div").classes("w-full ll-border").style("border-radius: 2px;"):
                        with ui.row().classes("w-full ll-table-head px-2.5 py-1 flex-nowrap gap-2"):
                            ui.label("Scene Name").classes("w-40 shrink-0")
                            ui.label("Load Profile").classes("w-28 shrink-0")
                            ui.label("Route / Save Notes").classes("flex-1 min-w-0")
                            ui.label("Actions").classes("w-20 text-right shrink-0")

                        for sc in app_scenes:
                            sc_id = int(sc["id"])
                            sc_name = str(sc["name"])
                            sc_lp = str(sc.get("load_profile") or "").strip()
                            sc_notes = str(sc.get("route_notes") or "").strip()
                            sc_cnt = int(sc.get("case_count") or 0)

                            def _del_scene(xid: int = sc_id, nm: str = sc_name, cnt: int = sc_cnt) -> None:
                                if cnt > 0:
                                    confirm_dialog(
                                        f"Scene '{nm}' is referenced by {cnt} test case(s). Deleting it will detach those test cases from this scene (cases and runs remain intact). Continue?",
                                        on_confirm=lambda: (
                                            services.delete_application_scene(xid, force_detach=True),
                                            ui.notify(f"Deleted scene '{nm}' ({cnt} case(s) detached)", type="info"),
                                            refresh_modal(),
                                            on_changed(),
                                        ),
                                        confirm_label="Detach & Delete",
                                    )
                                else:
                                    try:
                                        services.delete_application_scene(xid, force_detach=True)
                                        ui.notify(f"Deleted scene '{nm}'", type="info")
                                        refresh_modal()
                                        on_changed()
                                    except Exception as exc:
                                        ui.notify(f"Cannot delete scene: {exc}", type="negative")

                            with ui.row().classes(
                                "w-full items-center text-xs px-2.5 py-1.5 ll-divider-t ll-row-hover flex-nowrap gap-2"
                            ):
                                with ui.row().classes("w-40 shrink-0 items-center gap-1 min-w-0 flex-nowrap overflow-hidden"):
                                    ui.label(sc_name).classes("min-w-0 font-medium ll-text truncate").tooltip(sc_name)
                                    if sc_cnt > 0:
                                        ui.label(f"({sc_cnt})").classes("ll-num text-[0.65rem] ll-text-subtle shrink-0")
                                with ui.row().classes("w-28 shrink-0 items-center"):
                                    if sc_lp:
                                        ui.label(sc_lp).classes("ll-tag ll-tag-neutral text-[0.6875rem]")
                                    else:
                                        ui.label("—").classes("ll-text-subtle")
                                notes_lbl = ui.label(sc_notes or "—").classes(
                                    "flex-1 min-w-0 truncate " + ("ll-text-muted" if sc_notes else "ll-text-subtle")
                                )
                                if sc_notes:
                                    notes_lbl.tooltip(sc_notes)
                                with ui.row().classes("w-20 justify-end gap-0.5 shrink-0 flex-nowrap"):
                                    ui.button(
                                        icon="edit",
                                        color=None,
                                        on_click=lambda row=sc: _open_scene_dialog(row),
                                    ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Edit scene")
                                    ui.button(
                                        icon="delete_outline",
                                        color=None,
                                        on_click=_del_scene,
                                    ).props("flat round dense size=xs").classes("ll-btn-danger-ghost").tooltip(
                                        "Delete scene"
                                    )

            # -----------------------------------------------------------------
            # SECTION C: Supported In-Game Technologies (Compatibility Profile)
            # -----------------------------------------------------------------
            compat_map = services.build_app_compat_map(ref_data)
            render_app_tech_compat_picker(
                int(sel_app_id),
                ref_data.get("pipeline_technologies") or [],
                initial_compat=compat_map.get(int(sel_app_id)),
                title="C. Supported In-Game Technologies",
                on_changed=lambda _c: on_changed(),
            )

            # -----------------------------------------------------------------
            # SECTION D: Tracked Settings
            # -----------------------------------------------------------------
            with ui.column().classes("w-full ll-panel p-3 gap-2.5 shrink-0"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.column().classes("gap-0"):
                        ui.label(f"D. Tracked Settings · {len(app_defs)}").classes("ll-section-label")
                        ui.label("Define knobs once with exact quality order (Low → Medium → High → Ultra) for presets, overrides, and Plan Matrix sweeps.").classes(
                            "text-[0.6875rem] ll-text-subtle"
                        )
                    with ui.row().classes("items-center gap-1.5 shrink-0 flex-wrap"):
                        # + Common Knobs quick-template popover
                        with ui.button("+ Common Knobs", icon="auto_fix_high", color=None).props("dense no-caps").classes(
                            "ll-btn-secondary text-xs px-2.5"
                        ):
                            with ui.menu().classes("p-3 gap-2").style("width: 24rem; max-width: 90vw;"):
                                ui.label("Add Common Graphics Knobs").classes("ll-section-label")
                                existing_keys_low = {str(d["setting_key"]).lower() for d in app_defs}
                                selected_common: set[str] = set()

                                with ui.column().classes("w-full max-h-64 overflow-y-auto gap-1 pr-1"):
                                    for tmpl in COMMON_SETTING_TEMPLATES:
                                        tkey = str(tmpl["setting_key"])
                                        already = tkey.lower() in existing_keys_low
                                        sub = (
                                            " → ".join(tmpl["allowed_values"])
                                            if tmpl["value_type"] == "choice"
                                            else _SETTING_TYPE_LABELS.get(tmpl["value_type"], tmpl["value_type"])
                                        )
                                        with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                                            chk = ui.checkbox(
                                                tmpl["display_label"],
                                                value=already,
                                                on_change=lambda e, k=tkey: (
                                                    selected_common.add(k) if e.value else selected_common.discard(k)
                                                ),
                                            ).props("dense").classes("text-xs font-medium shrink-0")
                                            if already:
                                                chk.disable()
                                            ui.label(sub).classes("text-[0.65rem] ll-text-subtle truncate flex-1")

                                def _apply_common() -> None:
                                    if not selected_common:
                                        ui.notify("Select at least one knob to add.", type="info")
                                        return
                                    n_add = services.bulk_add_common_setting_defs(int(sel_app_id), sorted(selected_common))
                                    ui.notify(f"Added {n_add} tracked setting(s)", type="positive")
                                    refresh_modal()
                                    on_changed()

                                ui.button("Add Selected Knobs", color=None, on_click=_apply_common).props(
                                    "dense no-caps"
                                ).classes("ll-btn-primary text-xs px-3 w-full")

                        def _open_new_setting_form() -> None:
                            state["editing_setting_def_id"] = None
                            state["setting_draft_label"] = ""
                            state["setting_draft_type"] = "choice"
                            state["setting_draft_choices"] = ["Low", "Medium", "High", "Ultra"]
                            state["setting_form_open"] = not state.get("setting_form_open", False)
                            setting_editor_box.refresh()

                        ui.button("+ Add Custom Setting", icon="add", color=None, on_click=_open_new_setting_form).props(
                            "dense no-caps"
                        ).classes("ll-btn-primary text-xs px-2.5")

                # Inline Add/Edit Custom Setting Form with Interactive Ordered Value Chip Editor
                @ui.refreshable
                def setting_editor_box() -> None:
                    if not state.get("setting_form_open"):
                        return
                    ed_sd_id = state.get("editing_setting_def_id")
                    is_choice = state.get("setting_draft_type") == "choice"
                    draft_choices: list[str] = list(state.get("setting_draft_choices") or [])

                    with ui.column().classes("w-full ll-surface-inset ll-border p-2.5 gap-2").style("border-radius: 2px;"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(
                                f"Edit Tracked Setting #{ed_sd_id}" if ed_sd_id else "New Custom Tracked Setting"
                            ).classes("text-xs font-semibold ll-text")
                            ui.button(
                                "Cancel",
                                color=None,
                                on_click=lambda: (
                                    state.__setitem__("setting_form_open", False),
                                    state.__setitem__("editing_setting_def_id", None),
                                    setting_editor_box.refresh(),
                                ),
                            ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-1.5")

                        with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                            lbl_in = ui.input(
                                "Display Label *",
                                value=state.get("setting_draft_label") or "",
                                placeholder="e.g. Crowd Density",
                                on_change=lambda e: state.__setitem__("setting_draft_label", str(e.value or "")),
                            ).props("dense outlined").classes("flex-1")
                            ui.select(
                                _SETTING_TYPE_LABELS,
                                value=state.get("setting_draft_type") or "choice",
                                label="Type",
                                on_change=lambda e: (
                                    state.__setitem__("setting_draft_type", str(e.value)),
                                    setting_editor_box.refresh(),
                                ),
                            ).props("dense outlined").classes("w-36 shrink-0")

                        if is_choice:
                            ui.label("Allowed Values (Ordered — drag/arrow order is preserved in presets & charts):").classes(
                                "text-[0.6875rem] ll-text-muted"
                            )

                            @ui.refreshable
                            def chips_editor() -> None:
                                cur_list: list[str] = state["setting_draft_choices"]
                                with ui.row().classes("w-full items-center gap-1.5 flex-wrap"):
                                    if not cur_list:
                                        ui.label("No choices yet — type below and press Enter.").classes(
                                            "text-[0.6875rem] ll-text-subtle"
                                        )
                                    for idx, val_txt in enumerate(cur_list):
                                        def _mv(i: int = idx, delta: int = -1) -> None:
                                            lst = state["setting_draft_choices"]
                                            j = i + delta
                                            if 0 <= j < len(lst):
                                                lst[i], lst[j] = lst[j], lst[i]
                                                chips_editor.refresh()

                                        def _rm(i: int = idx) -> None:
                                            lst = state["setting_draft_choices"]
                                            if 0 <= i < len(lst):
                                                lst.pop(i)
                                                chips_editor.refresh()

                                        with ui.row().classes(
                                            "items-center gap-0.5 ll-tag ll-tag-neutral px-1.5 py-0.5 flex-nowrap"
                                        ):
                                            if idx > 0:
                                                ui.button(
                                                    icon="chevron_left",
                                                    color=None,
                                                    on_click=lambda i=idx: _mv(i, -1),
                                                ).props("flat round dense size=xs").classes("ll-btn-ghost")
                                            ui.label(val_txt).classes("text-xs ll-text font-medium px-0.5")
                                            if idx < len(cur_list) - 1:
                                                ui.button(
                                                    icon="chevron_right",
                                                    color=None,
                                                    on_click=lambda i=idx: _mv(i, 1),
                                                ).props("flat round dense size=xs").classes("ll-btn-ghost")
                                            ui.button(
                                                icon="close",
                                                color=None,
                                                on_click=lambda i=idx: _rm(i),
                                            ).props("flat round dense size=xs").classes("ll-btn-ghost")

                            chips_editor()

                            with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                                add_chip_in = ui.input(
                                    placeholder="Type choice value (e.g. Cinematic) and press Enter...",
                                ).props("dense outlined").classes("flex-1")

                                def _append_chip() -> None:
                                    raw = (add_chip_in.value or "").strip()
                                    if not raw:
                                        return
                                    for part in (p.strip() for p in raw.split(",") if p.strip()):
                                        if part not in state["setting_draft_choices"]:
                                            state["setting_draft_choices"].append(part)
                                    add_chip_in.set_value("")
                                    chips_editor.refresh()

                                add_chip_in.on("keydown.enter", lambda _: _append_chip())
                                ui.button("+ Add Value", color=None, on_click=_append_chip).props(
                                    "dense no-caps"
                                ).classes("ll-btn-secondary text-xs px-2.5 shrink-0")

                        def _save_setting_def() -> None:
                            lbl_s = (lbl_in.value or "").strip()
                            if not lbl_s:
                                ui.notify("Display Label is required.", type="warning")
                                return
                            # Preserve existing setting_key when editing; auto-generate snake_case when adding
                            ex_key = None
                            if ed_sd_id is not None:
                                ex_row = next((d for d in app_defs if int(d["id"]) == int(ed_sd_id)), None)
                                ex_key = ex_row["setting_key"] if ex_row else None
                            try:
                                services.save_application_setting_def(
                                    {
                                        "application_id": int(sel_app_id),
                                        "setting_key": ex_key or normalize_setting_key(lbl_s),
                                        "display_label": lbl_s,
                                        "value_type": state["setting_draft_type"],
                                        "allowed_values": state["setting_draft_choices"] if state["setting_draft_type"] == "choice" else [],
                                    },
                                    item_id=ed_sd_id,
                                )
                                state["setting_form_open"] = False
                                state["editing_setting_def_id"] = None
                                ui.notify(f"Saved tracked setting '{lbl_s}'", type="positive")
                                refresh_modal()
                                on_changed()
                            except Exception as exc:
                                ui.notify(f"Save failed: {exc}", type="negative")

                        with ui.row().classes("w-full justify-end"):
                            ui.button(
                                "Update Setting" if ed_sd_id else "Save Setting",
                                color=None,
                                on_click=_save_setting_def,
                            ).props("dense no-caps").classes("ll-btn-primary text-xs px-3")

                setting_editor_box()

                # Tracked Settings Compact Table
                if not app_defs:
                    ui.label("No tracked settings yet. Click '+ Common Knobs' or '+ Add Custom Setting' above.").classes(
                        "text-xs ll-text-subtle py-1"
                    )
                else:
                    with ui.element("div").classes("w-full ll-border").style("border-radius: 2px;"):
                        with ui.row().classes("w-full ll-table-head px-2.5 py-1 flex-nowrap gap-2"):
                            ui.label("Setting").classes("w-60 shrink-0")
                            ui.label("Type").classes("w-16 shrink-0")
                            ui.label("Allowed Values (Ordered)").classes("flex-1 min-w-0")
                            ui.label("Actions").classes("w-24 text-right shrink-0")

                        for idx, sd in enumerate(app_defs):
                            sd_id = int(sd["id"])
                            stype = str(sd.get("value_type") or "choice")
                            allowed = parse_allowed_values(sd.get("allowed_values_json"))

                            def _edit_sd(row: dict[str, Any] = sd) -> None:
                                state["editing_setting_def_id"] = int(row["id"])
                                state["setting_draft_label"] = str(row["display_label"])
                                state["setting_draft_type"] = str(row.get("value_type") or "choice")
                                state["setting_draft_choices"] = parse_allowed_values(row.get("allowed_values_json"))
                                state["setting_form_open"] = True
                                setting_editor_box.refresh()

                            def _move_sd(xid: int = sd_id, delta: int = -1) -> None:
                                if services.reorder_application_setting_def(xid, delta):
                                    refresh_modal()
                                    on_changed()

                            with ui.row().classes("w-full items-center text-xs px-2.5 py-1.5 ll-divider-t ll-row-hover flex-nowrap gap-2"):
                                with ui.column().classes("w-60 shrink-0 gap-0 min-w-0 overflow-hidden"):
                                    ui.label(sd["display_label"]).classes("w-full font-medium ll-text truncate").tooltip(
                                        str(sd["display_label"])
                                    )
                                    ui.label(sd["setting_key"]).classes(
                                        "w-full ll-num text-[0.625rem] ll-text-subtle truncate"
                                    ).tooltip(str(sd["setting_key"]))
                                ui.label(_SETTING_TYPE_LABELS.get(stype, stype)).classes(
                                    "w-16 shrink-0 ll-tag ll-tag-neutral text-center"
                                )
                                with ui.row().classes("flex-1 min-w-0 items-center gap-1 flex-wrap"):
                                    if stype == "choice" and allowed:
                                        for av_txt in allowed:
                                            ui.label(av_txt).classes("ll-tag ll-tag-neutral text-[0.6875rem]")
                                    elif stype == "boolean":
                                        ui.label("Off / On").classes("text-[0.6875rem] ll-text-subtle")
                                    elif stype == "number":
                                        ui.label("Numeric").classes("text-[0.6875rem] ll-text-subtle")
                                    else:
                                        ui.label("Free text").classes("text-[0.6875rem] ll-text-subtle")

                                with ui.row().classes("w-24 justify-end gap-0.5 shrink-0 flex-nowrap"):
                                    b_up = ui.button(
                                        icon="arrow_upward", color=None, on_click=lambda xid=sd_id: _move_sd(xid, -1)
                                    ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Move up")
                                    if idx == 0:
                                        b_up.disable()
                                    b_dn = ui.button(
                                        icon="arrow_downward", color=None, on_click=lambda xid=sd_id: _move_sd(xid, 1)
                                    ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Move down")
                                    if idx == len(app_defs) - 1:
                                        b_dn.disable()
                                    ui.button(icon="edit", color=None, on_click=_edit_sd).props(
                                        "flat round dense size=xs"
                                    ).classes("ll-btn-ghost").tooltip("Edit setting")
                                    ui.button(
                                        icon="delete_outline",
                                        color=None,
                                        on_click=lambda xid=sd_id: on_delete("application_setting_def", xid),
                                    ).props("flat round dense size=xs").classes("ll-btn-danger-ghost").tooltip("Delete setting")

            # -----------------------------------------------------------------
            # SECTION E: Presets (Form-Driven, Zero JSON Required)
            # -----------------------------------------------------------------
            with ui.column().classes("w-full ll-panel p-3 gap-2.5 shrink-0"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    ui.label(f"E. Presets ({len(app_presets)})").classes("ll-section-label")
                    ui.button(
                        "+ New Preset",
                        icon="add",
                        color=None,
                        on_click=lambda: open_preset_editor_dialog(
                            int(sel_app_id),
                            on_saved=lambda _pid, _aid: (refresh_modal(), on_changed()),
                        ),
                    ).props("dense no-caps").classes("ll-btn-primary text-xs px-2.5")

                if not app_presets:
                    ui.label("No presets yet for this Application. Click '+ New Preset' to create one using your tracked settings.").classes(
                        "text-xs ll-text-subtle py-1"
                    )
                else:
                    with ui.element("div").classes("w-full ll-border").style("border-radius: 2px;"):
                        with ui.row().classes("w-full ll-table-head px-2.5 py-1 flex-nowrap gap-2"):
                            ui.label("Preset Name").classes("w-44 shrink-0")
                            ui.label("Settings").classes("flex-1 min-w-0")
                            ui.label("Actions").classes("w-24 text-right shrink-0")

                        for pr in app_presets:
                            pid = int(pr["id"])
                            p_dict = parse_json_dict(pr.get("settings_json"))
                            with ui.row().classes("w-full items-center text-xs px-2.5 py-1.5 ll-divider-t ll-row-hover flex-nowrap gap-2"):
                                ui.label(pr["name"]).classes("w-44 shrink-0 font-semibold ll-text-accent truncate").tooltip(
                                    pr["name"]
                                )
                                with ui.row().classes("flex-1 min-w-0 items-center gap-1 flex-wrap"):
                                    if not p_dict:
                                        ui.label("—").classes("ll-text-subtle")
                                    else:
                                        # Order chips by tracked setting sort_order first
                                        ordered_p_keys = [
                                            str(d["setting_key"]) for d in app_defs if str(d["setting_key"]) in p_dict
                                        ] + sorted(k for k in p_dict if k not in defs_by_key)
                                        for pk in ordered_p_keys:
                                            tok = format_setting_token(pk, p_dict[pk], setting_def=defs_by_key.get(pk))
                                            ui.label(tok).classes("ll-tag ll-tag-neutral text-[0.6875rem]")

                                with ui.row().classes("w-24 justify-end gap-0.5 shrink-0 flex-nowrap"):
                                    ui.button(
                                        icon="edit",
                                        color=None,
                                        on_click=lambda row=pr: open_preset_editor_dialog(
                                            int(sel_app_id),
                                            editing_preset=row,
                                            on_saved=lambda _pid, _aid: (refresh_modal(), on_changed()),
                                        ),
                                    ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Edit Preset")
                                    ui.button(
                                        icon="content_copy",
                                        color=None,
                                        on_click=lambda row=pr: open_preset_editor_dialog(
                                            int(sel_app_id),
                                            duplicate_from=row,
                                            on_saved=lambda _pid, _aid: (refresh_modal(), on_changed()),
                                        ),
                                    ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Duplicate Preset")
                                    ui.button(
                                        icon="delete_outline",
                                        color=None,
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

    with ui.column().classes("w-full flex-1 min-h-0 gap-3 flex-nowrap overflow-y-auto"):
        # 0. Database Storage & Maintenance Card
        @ui.refreshable
        def storage_card() -> None:
            st = services.get_db_storage_stats()
            mb = 1024.0 * 1024.0
            disk_mb = st["total_disk_bytes"] / mb
            wal_mb = st["wal_bytes"] / mb
            reclaim_mb = st["reclaimable_bytes"] / mb
            payload_mb = st["total_compressed_bytes"] / mb

            with ui.column().classes("w-full ll-panel p-3 gap-2 shrink-0"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-2 flex-wrap min-w-0"):
                        ui.label("Database Storage & Maintenance").classes("ll-section-label")
                        ui.label(f"{st['db_name']}").classes("ll-tag ll-tag-neutral ll-num font-medium").tooltip(
                            st["db_path"]
                        )
                        ui.label(f"SQLite {st['journal_mode']}").classes("text-[0.6875rem] ll-text-subtle ll-num")

                    compact_btn_ref: dict[str, Any] = {"btn": None}

                    async def _do_compact() -> None:
                        client = current_client()
                        btn = compact_btn_ref.get("btn")
                        if btn is not None:
                            btn.disable()
                        try:
                            res = await run.io_bound(services.compact_database)
                            before_mb = res["bytes_before"] / mb
                            after_mb = res["bytes_after"] / mb
                            safe_notify(
                                f"Compacted {res['db_name']}: {before_mb:.1f} MB → {after_mb:.1f} MB",
                                client=client,
                                type="positive",
                            )
                            storage_card.refresh()
                            on_changed()
                        except Exception as exc:
                            safe_notify(f"Database compaction failed: {exc}", client=client, type="negative")
                            if btn is not None:
                                btn.enable()

                    compact_btn = ui.button(
                        "Compact Database (VACUUM)",
                        icon="compress",
                        color=None,
                        on_click=_do_compact,
                    ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5 shrink-0").tooltip(
                        "Run PRAGMA wal_checkpoint(TRUNCATE) + VACUUM to reclaim unused SQLite pages"
                    )
                    compact_btn_ref["btn"] = compact_btn

                with ui.row().classes("w-full items-center gap-4 flex-wrap text-xs"):
                    with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                        ui.label("On-Disk Size:").classes("ll-text-muted")
                        size_txt = f"{disk_mb:.2f} MB" + (f" (WAL {wal_mb:.2f} MB)" if wal_mb >= 0.01 else "")
                        ui.label(size_txt).classes("font-semibold ll-text ll-num")

                    with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                        ui.label("Reclaimable Free Space:").classes("ll-text-muted")
                        reclaim_cls = "font-semibold ll-text-warning ll-num" if reclaim_mb >= 1.0 else "font-semibold ll-text ll-num"
                        ui.label(f"{reclaim_mb:.2f} MB").classes(reclaim_cls).tooltip(
                            f"{st['freelist_count']:,} free pages × {st['page_size']:,} B"
                        )

                    with ui.row().classes("items-center gap-1.5 flex-nowrap"):
                        ui.label("Compressed Payloads:").classes("ll-text-muted")
                        ui.label(
                            f"{payload_mb:.2f} MB ({st['total_compressed_samples']:,} frames/samples)"
                        ).classes("font-semibold ll-text ll-num")

                with ui.row().classes("w-full items-center gap-1.5 flex-wrap pt-1 ll-divider-t text-[0.6875rem]"):
                    ui.label(
                        f"PM Series: {st['pm_captures']:,} cap · {st['pm_frames']:,} frames ({st['pm_bytes'] / mb:.2f} MB)"
                    ).classes("ll-tag ll-tag-neutral ll-num")
                    if st["cfx_captures"] > 0:
                        ui.label(
                            f"CFX Series: {st['cfx_captures']:,} cap · {st['cfx_frames']:,} frames ({st['cfx_bytes'] / mb:.2f} MB)"
                        ).classes("ll-tag ll-tag-neutral ll-num")
                    ui.label(
                        f"Frametime Traces: {st['frametime_captures']:,} cap · {st['frametime_frames']:,} frames ({st['frametime_bytes'] / mb:.2f} MB)"
                    ).classes("ll-tag ll-tag-neutral ll-num")
                    ui.label(
                        f"OSLTT Waveforms: {st['waveform_captures']:,} cap / {st['waveform_shots']:,} shots ({st['waveform_bytes'] / mb:.2f} MB)"
                    ).classes("ll-tag ll-tag-neutral ll-num")
                    if st["sc_captures"] > 0:
                        ui.label(
                            f"SC Telemetry: {st['sc_captures']:,} cap · {st['sc_ticks']:,} ticks ({st['sc_bytes'] / mb:.2f} MB)"
                        ).classes("ll-tag ll-tag-neutral ll-num")
                    if st.get("hwinfo_captures", 0) > 0:
                        ui.label(
                            f"HWiNFO Telemetry: {st['hwinfo_captures']:,} cap · {st['hwinfo_ticks']:,} ticks ({st['hwinfo_bytes'] / mb:.2f} MB)"
                        ).classes("ll-tag ll-tag-neutral ll-num")

        storage_card()

        # 0a. Reference Catalog (`catalog/`) Sync & Export Card
        @ui.refreshable
        def catalog_card() -> None:
            cat_st = services.get_reference_catalog_status()

            def _sync_from_card() -> None:
                try:
                    res = services.sync_reference_catalog(force=True)
                    if res.get("skipped"):
                        ui.notify(f"Catalog sync skipped ({res.get('reason') or 'empty'})", type="info")
                    else:
                        ui.notify(
                            f"Catalog synced: {res['added']} added, {res['updated']} updated, {res['unchanged']} unchanged",
                            type="positive",
                        )
                    refresh_modal()
                    on_changed()
                except Exception as exc:
                    ui.notify(f"Catalog sync failed: {exc}", type="negative")

            def _export_all_from_card() -> None:
                try:
                    res = services.export_all_reference_catalog()
                    ui.notify(
                        f"Exported full catalog: {res['technologies_count']} technologies, "
                        f"{res['pipeline_configs_count']} pipeline configs, {res['apps_count']} app(s) -> catalog/",
                        type="positive",
                    )
                    catalog_card.refresh()
                except Exception as exc:
                    ui.notify(f"Catalog export failed: {exc}", type="negative")

            with ui.column().classes("w-full ll-panel p-3 gap-2 shrink-0"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-2 flex-wrap min-w-0"):
                        ui.label("Reference Catalog (catalog/)").classes("ll-section-label")
                        if not cat_st["has_catalog"]:
                            ui.label("No catalog files").classes("ll-badge ll-badge-neutral text-[0.66rem]")
                        elif cat_st["in_sync"]:
                            ui.label("In Sync").classes("ll-badge ll-badge-ok text-[0.66rem]")
                        else:
                            ui.label("Pending Sync").classes("ll-badge ll-badge-warn text-[0.66rem]")
                        if cat_st["current_hash"]:
                            ui.label(f"SHA {cat_st['current_hash'][:10]}").classes(
                                "text-[0.6875rem] ll-text-subtle ll-num"
                            ).tooltip(cat_st["current_hash"])

                    with ui.row().classes("items-center gap-1.5 shrink-0 flex-wrap"):
                        ui.button(
                            "Sync Catalog",
                            icon="sync",
                            color=None,
                            on_click=_sync_from_card,
                        ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5").tooltip(
                            "Force-sync catalog/ JSON files into SQLite (additive; preserves local apps, hardware, and runs)"
                        )
                        ui.button(
                            "Export All to Catalog",
                            icon="upload_file",
                            color=None,
                            on_click=_export_all_from_card,
                        ).props("dense no-caps").classes("ll-btn-primary text-xs px-2.5").tooltip(
                            "Export all shared Technologies, Pipeline Configs, and Applications to Git-diffable JSON under catalog/"
                        )

                with ui.row().classes("w-full items-center gap-1.5 flex-wrap text-[0.6875rem]"):
                    ui.label(
                        f"Apps: {cat_st['app_file_count']} file(s) · "
                        f"technologies.json: {'present' if cat_st['has_technologies_file'] else 'missing'} · "
                        f"pipeline_configs.json: {'present' if cat_st['has_pipeline_configs_file'] else 'missing'}"
                    ).classes("ll-tag ll-tag-neutral ll-num")
                    if cat_st["last_synced_at"]:
                        ui.label(f"Last synced: {cat_st['last_synced_at']}").classes(
                            "ll-tag ll-tag-neutral ll-num"
                        )
                    ui.label(
                        "Shared reference metadata only (Hardware profiles, Projects, Test Cases & Runs stay local)."
                    ).classes("ll-text-subtle")

        catalog_card()

        # 0b. HWiNFO64 REST API Telemetry Configuration Card
        with ui.column().classes("w-full ll-panel p-3 gap-2 shrink-0"):
            render_hwinfo_config_section(
                get_capture_manager(),
                on_changed=on_changed,
                inline_persist=True,
                compact=False,
            )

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
                new_stage = ui.select(_STAGE_CATEGORY_LABELS, value="reconstruction", label="Stage").props("dense outlined").classes("w-36")
                new_lat = ui.checkbox("Reduces Latency", value=False).props("dense").classes("text-xs ll-text-muted")
                new_fg = ui.checkbox("Generates Frames", value=False).props("dense").classes("text-xs ll-text-muted")

                def _add_new_tech() -> None:
                    st_cat = str(new_stage.value or "other")
                    try:
                        services.save_pipeline_technology(
                            {
                                "name": new_name.value,
                                "vendor": new_vendor.value,
                                "integration_layer": new_layer.value,
                                "mechanism": new_mech.value,
                                "stage_category": st_cat,
                                "reduces_latency": bool(new_lat.value) or st_cat == "latency",
                                "generates_frames": bool(new_fg.value) or st_cat == "frame_gen",
                                "upscales_frames": st_cat == "reconstruction",
                                "denoises_frames": False,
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
                            with ui.row().classes("w-36 shrink-0 items-center gap-1 flex-nowrap"):
                                ed_stage = ui.select(
                                    _STAGE_CATEGORY_LABELS,
                                    value=t.get("stage_category") or ("reconstruction" if is_reconstruction_tech(t) else "other"),
                                ).props("dense outlined").classes("w-full")
                            ui.label(str(int(t.get("config_count") or 0))).classes(
                                "w-16 text-right shrink-0 ll-num ll-text-muted"
                            )

                            def _save_inline(
                                xid: int = tid,
                                orig: dict[str, Any] = t,
                                n_in=ed_name,
                                v_in=ed_vendor,
                                l_sel=ed_layer,
                                m_sel=ed_mech,
                                st_sel=ed_stage,
                            ) -> None:
                                st_cat = str(st_sel.value or "other")
                                try:
                                    services.save_pipeline_technology(
                                        {
                                            "name": n_in.value,
                                            "vendor": v_in.value,
                                            "integration_layer": l_sel.value,
                                            "mechanism": m_sel.value,
                                            "stage_category": st_cat,
                                            "reduces_latency": st_cat == "latency" or bool(orig.get("reduces_latency") and st_cat == "latency"),
                                            "generates_frames": st_cat == "frame_gen" or bool(orig.get("generates_frames") and st_cat == "latency"),
                                            "upscales_frames": st_cat == "reconstruction",
                                            "denoises_frames": bool(orig.get("denoises_frames")) if st_cat == "reconstruction" else False,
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
                        if is_reconstruction_tech(t):
                            role_str = "Reconstruction"
                        else:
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
