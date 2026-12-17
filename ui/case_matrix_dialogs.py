from __future__ import annotations

import json
from typing import Any, Callable

from nicegui import ui

from analysis.case_matrix import (
    CAP_PROVIDERS,
    CASE_FIELD_BY_KEY,
    CASE_STATUSES,
    DEFAULT_ACTION_BY_STIMULUS,
    FACET_NONE_TOKEN,
    INPUT_STIMULI,
    MIXED_SENTINEL,
    QUICK_FPS_CAPS,
    QUICK_REFRESH_RATES,
    QUICK_RESOLUTIONS,
    VSYNC_CONDITIONS,
    VSYNC_PROVIDERS,
    build_bulk_patch,
    build_tech_config_tree,
    collect_branch_leaf_ids,
    compose_tech_stacks,
    decompose_tech_stacks,
    extract_scoped_facets,
    facet_group_label,
    filter_configs_by_facets,
    filter_tech_config_tree,
    format_cap_pair,
    format_extra_facet_chip_label,
    format_resolution,
    format_tech_config_chip_label,
    format_tech_stack_label,
    generate_matrix_permutations,
    normalize_cap_pair,
    normalize_resolution,
    normalize_tech_stack,
    seed_matrix_from_cases,
    summarize_group_fields,
)
from analysis.invariants import format_app_setting_entry
import services
from ui.colors import VENDOR_COLORS, vendor_family_for_tech
from ui.helpers import app_option, is_warp_tech, layer_rank, parse_extra, segmented_toggle


_TECH_MODES: list[str] = ["ON", "BOOST", "FIXED", "ADAPTIVE", "DYNAMIC", "WARP_ONLY", "WARP_EXTRA_FRAMES", "CUSTOM"]
_KEEP_TOKEN = "__LL_KEEP_MIXED__"
_NONE_TOKEN = "__LL_NONE__"

# Ordered dimensions exposed in the Experiment Matrix Planner
_MATRIX_DIM_ORDER: tuple[str, ...] = (
    "application_id",
    "application_preset_id",
    "tech_config_ids",
    "framerate_cap_pair",
    "tested_v_sync_condition",
    "tested_v_sync_provider",
    "tested_vrr_condition",
    "display_id",
    "tested_refresh_rate_hz",
    "resolution",
    "input_stimulus",
    "input_action",
    "system_profile_id",
    "operating_system_id",
    "peripheral_id",
)


def _parse_json_obj(raw: str, label: str) -> tuple[bool, dict[str, Any] | None]:
    txt = (raw or "").strip()
    if not txt:
        return True, None
    try:
        parsed = json.loads(txt)
        if not isinstance(parsed, dict):
            ui.notify(f"{label} must be a JSON object {{...}}", type="warning")
            return False, None
        return True, parsed
    except json.JSONDecodeError as exc:
        ui.notify(f"Invalid {label}: {exc}", type="warning")
        return False, None


def _presets_by_app_map(ref_data: dict[str, Any]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for p in ref_data.get("application_presets") or []:
        out.setdefault(int(p["application_id"]), []).append(int(p["id"]))
    return out


def _collect_branch_keys(nodes: list[dict[str, Any]], *, kinds: set[str] | None = None) -> set[str]:
    out: set[str] = set()

    def _walk(node: dict[str, Any]) -> None:
        if node["kind"] == "leaf":
            return
        if kinds is None or node["kind"] in kinds:
            out.add(node["key"])
        for ch in node.get("children") or []:
            _walk(ch)

    for root in nodes:
        _walk(root)
    return out


def _ancestors_for_config(nodes: list[dict[str, Any]], target_cid: int) -> set[str]:
    out: set[str] = set()

    def _walk(node: dict[str, Any]) -> bool:
        if node["kind"] == "leaf":
            return int(node["config_id"]) == int(target_cid)
        hit = False
        for ch in node.get("children") or []:
            if _walk(ch):
                hit = True
        if hit:
            out.add(node["key"])
        return hit

    for root in nodes:
        _walk(root)
    return out


def _collect_scoped_leaf_ids(nodes: list[dict[str, Any]], configured_branch_keys: set[str] | None) -> list[int]:
    """Collect ordered unique leaf config IDs across all branches currently toggled into Configure scope."""
    if not configured_branch_keys:
        return []
    seen: set[int] = set()
    ordered: list[int] = []

    def _walk(node: dict[str, Any]) -> None:
        if node["kind"] == "leaf":
            return
        if node["key"] in configured_branch_keys:
            for cid in collect_branch_leaf_ids(node):
                if cid not in seen:
                    seen.add(cid)
                    ordered.append(cid)
            return
        for ch in node.get("children") or []:
            _walk(ch)

    for root in nodes:
        _walk(root)
    return ordered


def _render_tech_tree_browser(
    get_tech_configs: Callable[[], list[dict[str, Any]]],
    expanded_keys: set[str],
    search_holder: dict[str, str],
    *,
    extra_filters: dict[str, set[str]] | None = None,
    configured_branch_keys: set[str] | None = None,
    fill_height: bool = False,
    mode: str = "composable",  # 'composable' (Pin + Vary + Configure) | 'stack' (Single Select toggle)
    get_pinned_ids: Callable[[], set[int]] | None = None,
    get_varied_single_ids: Callable[[], set[int]] | None = None,
    on_toggle_pin: Callable[[int], None] | None = None,
    on_toggle_vary: Callable[[int], None] | None = None,
    on_toggle_branch_vary: Callable[[list[int], bool], None] | None = None,
    on_toggle_configure: Callable[[str], None] | None = None,
    on_clear_scope: Callable[[], None] | None = None,
    on_facets_changed: Callable[[], None] | None = None,
    get_selected_ids: Callable[[], set[int]] | None = None,
    on_toggle_select: Callable[[int], None] | None = None,
) -> Callable[[], None]:
    """
    Reusable searchable collapsible tree browser for pipeline_tech_configs:
      Vendor -> Technology -> [App Version] -> [Model Version] -> Leaf
    Includes procedural scoped facet chips (multiplier, preset, mode, extra_params) and
    branch-level 'Configure' + '+ Vary (N)' controls.
    Returns a refresh callable that updates facet chips and tree rows without losing search input focus.
    """
    active_filters: dict[str, set[str]] = extra_filters if extra_filters is not None else {}
    scoped_keys: set[str] = configured_branch_keys if configured_branch_keys is not None else set()

    with ui.row().classes("w-full items-center gap-1 flex-nowrap shrink-0"):
        search_in = ui.input(
            value=search_holder.get("q", ""),
            placeholder="Filter vendor, tech, version, multiplier, params...",
        ).props("dense outlined clearable").classes("flex-1 min-w-0")
        with search_in.add_slot("prepend"):
            ui.icon("search", size="14px").classes("ll-text-subtle")

        def _expand_all() -> None:
            tree = build_tech_config_tree(get_tech_configs())
            expanded_keys.update(_collect_branch_keys(tree))
            tree_list.refresh()

        def _collapse_all() -> None:
            expanded_keys.clear()
            tree_list.refresh()

        ui.button(icon="unfold_more", color=None, on_click=_expand_all).props("flat round dense size=xs").classes(
            "ll-btn-ghost shrink-0"
        ).tooltip("Expand all levels")
        ui.button(icon="unfold_less", color=None, on_click=_collapse_all).props("flat round dense size=xs").classes(
            "ll-btn-ghost shrink-0"
        ).tooltip("Collapse all levels")

    @ui.refreshable
    def facet_bar() -> None:
        all_cfgs = get_tech_configs()
        raw_tree = build_tech_config_tree(all_cfgs)
        scoped_ids = _collect_scoped_leaf_ids(raw_tree, scoped_keys)
        is_scoped = bool(scoped_keys) and bool(scoped_ids)

        grouped_facets = extract_scoped_facets(all_cfgs, scoped_ids if is_scoped else None)
        has_any_active = any(bool(vs) for vs in active_filters.values())

        if not is_scoped and not grouped_facets:
            return

        def _toggle_facet(fkey: str, fval: str) -> None:
            bucket = active_filters.setdefault(fkey, set())
            if fval in bucket:
                bucket.discard(fval)
                if not bucket:
                    active_filters.pop(fkey, None)
            else:
                bucket.add(fval)
            if on_facets_changed is not None:
                on_facets_changed()
            else:
                facet_bar.refresh()
                tree_list.refresh()

        def _clear_facets() -> None:
            active_filters.clear()
            if on_facets_changed is not None:
                on_facets_changed()
            else:
                facet_bar.refresh()
                tree_list.refresh()

        with ui.column().classes("w-full gap-1 shrink-0"):
            if is_scoped:
                cfg_by_id = {int(c["id"]): c for c in all_cfgs}
                scoped_cfgs = [cfg_by_id[cid] for cid in scoped_ids if cid in cfg_by_id]
                matched_cnt = len(filter_configs_by_facets(scoped_cfgs, active_filters))
                n_br = len(scoped_keys)
                with ui.row().classes(
                    "w-full items-center justify-between gap-1.5 ll-callout ll-callout-ok py-1 px-2 flex-wrap"
                ):
                    ui.label(
                        f"Configured: {n_br} branch{'es' if n_br != 1 else ''} · {matched_cnt} matching"
                    ).classes("text-[0.6875rem] font-semibold ll-text-positive ll-num")
                    with ui.row().classes("items-center gap-1 shrink-0"):
                        if has_any_active:
                            ui.button("Reset Chips", color=None, on_click=_clear_facets).props(
                                "flat dense no-caps"
                            ).classes("ll-btn-ghost text-[0.6875rem] px-1.5")
                        if on_clear_scope is not None:
                            ui.button("Clear Scope", color=None, on_click=on_clear_scope).props(
                                "flat dense no-caps"
                            ).classes("ll-btn-ghost text-[0.6875rem] px-1.5")

            if grouped_facets:
                with ui.row().classes("w-full items-center gap-x-2.5 gap-y-1 flex-wrap"):
                    for fk, fvals in grouped_facets.items():
                        with ui.row().classes("items-center gap-1 flex-wrap"):
                            ui.label(f"{facet_group_label(fk)}:").classes("ll-facet-label")
                            if is_scoped and len(fvals) == 1:
                                # Constant single-value attribute in the active scope: display as informative chip
                                ui.label(format_extra_facet_chip_label(fk, fvals[0])).classes(
                                    "ll-tag ll-tag-neutral ll-tag-mono"
                                ).tooltip(f"Constant across all configured branches ({fk} = {fvals[0]})")
                            else:
                                for fv in fvals:
                                    is_on = fv in active_filters.get(fk, set())
                                    flbl = format_extra_facet_chip_label(fk, fv)
                                    tip_val = "None (not set)" if fv == FACET_NONE_TOKEN else fv
                                    ui.button(
                                        flbl,
                                        color=None,
                                        on_click=lambda k=fk, v=fv: _toggle_facet(k, v),
                                    ).props("flat dense no-caps").classes(
                                        "ll-chip-on" if is_on else "ll-chip-off"
                                    ).tooltip(f"Filter {fk} = {tip_val}")
                    if not is_scoped and has_any_active:
                        ui.button("Clear filters", color=None, on_click=_clear_facets).props(
                            "flat dense no-caps"
                        ).classes("ll-btn-ghost text-[0.6875rem] px-1.5")

    @ui.refreshable
    def tree_list() -> None:
        raw_tree = build_tech_config_tree(get_tech_configs())
        q = (search_holder.get("q") or "").strip()
        is_scoped = bool(scoped_keys)
        has_extra = any(bool(vs) for vs in active_filters.values())
        # When Configure scope is active, keep all branches browsable (so user can scope multiple techs or pin Reflex);
        # facet chips apply directly to configured branches via applicable-key filtering.
        filtered = filter_tech_config_tree(
            raw_tree,
            query=q,
            extra_filters=None if is_scoped else active_filters,
        )
        force_open = bool(q) or (has_extra and not is_scoped)

        pinned_set = get_pinned_ids() if get_pinned_ids else set()
        varied_set = get_varied_single_ids() if get_varied_single_ids else set()
        selected_set = get_selected_ids() if get_selected_ids else set()

        tree_cls = "w-full ll-tech-tree ll-tech-tree--fill" if fill_height else "w-full ll-tech-tree"
        with ui.element("div").classes(tree_cls):
            if not filtered:
                msg = (
                    "No pipeline tech configs match the active search / parameter filters."
                    if (q or has_extra)
                    else "No pipeline tech configs in database yet."
                )
                ui.label(msg).classes("text-xs ll-text-subtle px-2 py-3")
                return

            def _render_node(node: dict[str, Any]) -> None:
                kind = node["kind"]
                if kind == "leaf":
                    cid = int(node["config_id"])
                    with ui.element("div").classes("ll-tech-leaf"):
                        with ui.row().classes("items-center gap-1.5 min-w-0 flex-1 flex-wrap"):
                            ui.label(node["short_label"]).classes("text-xs font-semibold ll-text ll-num shrink-0")
                            if node.get("extra_summary"):
                                ui.label(node["extra_summary"]).classes("ll-tag ll-tag-neutral ll-tag-mono")
                        with ui.row().classes("items-center gap-1 shrink-0 flex-nowrap"):
                            if mode == "composable":
                                is_pin = cid in pinned_set
                                is_var = cid in varied_set
                                ui.button(
                                    "Pin",
                                    color=None,
                                    on_click=lambda x=cid: on_toggle_pin(x) if on_toggle_pin else None,
                                ).props("flat dense no-caps").classes(
                                    "ll-btn-pin-on" if is_pin else "ll-btn-pin-off"
                                ).tooltip("Include as constant layer in every generated case")
                                ui.button(
                                    "Vary",
                                    color=None,
                                    on_click=lambda x=cid: on_toggle_vary(x) if on_toggle_vary else None,
                                ).props("flat dense no-caps").classes(
                                    "ll-btn-vary-on" if is_var else "ll-btn-vary-off"
                                ).tooltip("Sweep as a variable option across generated cases")
                            else:
                                is_sel = cid in selected_set
                                ui.button(
                                    "Selected" if is_sel else "Add",
                                    color=None,
                                    on_click=lambda x=cid: on_toggle_select(x) if on_toggle_select else None,
                                ).props("flat dense no-caps").classes(
                                    "ll-btn-vary-on" if is_sel else "ll-btn-vary-off"
                                )
                    return

                n_key = node["key"]
                is_open = force_open or (n_key in expanded_keys)
                branch_ids = collect_branch_leaf_ids(node)
                desc_ids = set(branch_ids)
                n_pin = len(desc_ids & pinned_set)
                n_var = len(desc_ids & varied_set)
                n_sel = len(desc_ids & selected_set)
                all_branch_varied = bool(branch_ids) and all(cid in varied_set for cid in branch_ids)
                is_configured = n_key in scoped_keys

                def _toggle_branch(k: str = n_key) -> None:
                    if k in expanded_keys:
                        expanded_keys.discard(k)
                    else:
                        expanded_keys.add(k)
                    tree_list.refresh()

                with ui.element("div").classes("ll-tech-node").on("click", _toggle_branch):
                    with ui.row().classes("items-center gap-1 min-w-0 flex-1 flex-nowrap"):
                        ui.icon("expand_more" if is_open else "chevron_right", size="16px").classes(
                            "ll-text-muted shrink-0"
                        )
                        if kind == "vendor":
                            fam = vendor_family_for_tech(node["label"], node["label"])
                            v_hex = VENDOR_COLORS.get(fam) or VENDOR_COLORS["OTHER"]
                            ui.element("span").classes("ll-dot").style(f"background-color: {v_hex};")
                            ui.label(node["label"]).classes("text-xs font-semibold ll-text truncate")
                        elif kind == "tech":
                            ui.label(node["label"]).classes("text-xs font-medium ll-text truncate")
                        elif kind == "app_version":
                            ui.label(f"v{node['label']}").classes("text-xs ll-text-muted ll-num truncate")
                        elif kind == "model_version":
                            ui.label(f"Model {node['label']}").classes("text-xs ll-text-muted ll-num truncate")

                    with ui.row().classes("items-center gap-1 shrink-0 flex-nowrap"):
                        if mode == "composable":
                            if n_pin:
                                ui.label(f"{n_pin} pin").classes("ll-badge ll-badge-warn ll-num")
                            if n_var and (kind == "vendor" or not all_branch_varied):
                                ui.label(f"{n_var} vary").classes("ll-badge ll-badge-info ll-num")
                            if kind in ("tech", "app_version", "model_version") and branch_ids:
                                with ui.row().classes("items-center gap-1 shrink-0 flex-nowrap").on("click.stop", lambda: None):
                                    if on_toggle_configure is not None:
                                        ui.button(
                                            "Configure",
                                            color=None,
                                            on_click=lambda k=n_key: on_toggle_configure(k),
                                        ).props("flat dense no-caps").classes(
                                            "ll-btn-scope-on" if is_configured else "ll-btn-scope-off"
                                        ).tooltip(
                                            "Remove this branch from scoped facet configuration"
                                            if is_configured
                                            else "Add this branch to scoped facet configuration (live-filters matching leaves into Varying)"
                                        )
                                    if on_toggle_branch_vary is not None:
                                        btn_lbl = f"− Remove ({len(branch_ids)})" if all_branch_varied else f"+ Vary ({len(branch_ids)})"
                                        btn_cls = "ll-btn-vary-on" if all_branch_varied else "ll-btn-vary-off"
                                        tip_txt = (
                                            f"Remove all {len(branch_ids)} visible config(s) under this branch from Varying"
                                            if all_branch_varied
                                            else f"Add all {len(branch_ids)} visible config(s) under this branch to Varying"
                                        )
                                        ui.button(
                                            btn_lbl,
                                            color=None,
                                            on_click=lambda ids=branch_ids, rm=all_branch_varied: on_toggle_branch_vary(ids, rm),
                                        ).props("flat dense no-caps").classes(btn_cls).tooltip(tip_txt)
                            elif kind == "vendor":
                                ui.label(str(node["leaf_count"])).classes("text-[0.6875rem] ll-text-subtle ll-num px-1")
                        else:
                            if n_sel:
                                ui.label(f"{n_sel} on").classes("ll-badge ll-badge-info ll-num")
                            ui.label(str(node["leaf_count"])).classes("text-[0.6875rem] ll-text-subtle ll-num px-1")

                if is_open:
                    with ui.element("div").classes("ll-tech-rail"):
                        for child in node.get("children") or []:
                            _render_node(child)

            for root in filtered:
                _render_node(root)

    def _on_search_change(e: Any) -> None:
        search_holder["q"] = str(e.value or "")
        tree_list.refresh()

    search_in.on_value_change(_on_search_change)
    facet_bar()
    if fill_height:
        with ui.column().classes("w-full flex-1 min-h-0 flex-nowrap overflow-hidden"):
            tree_list()
    else:
        tree_list()

    def _refresh_all() -> None:
        facet_bar.refresh()
        tree_list.refresh()

    return _refresh_all


# =============================================================================
# 1. INLINE "+ NEW" ENTITY CREATORS (1:1 parity with Library & DB Tab #4)
# =============================================================================


def open_inline_new_preset_dialog(
    ref_data: dict[str, list[dict[str, Any]]],
    *,
    default_app_id: int | None = None,
    on_created: Callable[[int, int], None],
) -> None:
    """Compact inline modal to create an application_presets row directly from Bulk Edit or Matrix Planner."""
    apps = ref_data.get("applications") or []
    if not apps:
        ui.notify("Create at least one Application in '4. Library & DB' first.", type="warning")
        return
    app_opts = {int(a["id"]): app_option(a) for a in apps}
    init_app = default_app_id if default_app_id in app_opts else next(iter(app_opts))

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-3").style("width: 34rem; max-width: 92vw;"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label("New Settings Preset").classes("text-sm font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        app_sel = ui.select(app_opts, value=init_app, label="Application *").props("dense outlined").classes("w-full")
        name_in = ui.input("Preset Name *", placeholder="e.g. RT Overdrive").props("dense outlined").classes("w-full")
        json_in = ui.input(
            "Settings JSON (optional)",
            placeholder='e.g. {"path_tracing": true, "upscaler": "DLSS Performance"}',
        ).props("dense outlined").classes("w-full font-mono")

        def save() -> None:
            p_name = (name_in.value or "").strip()
            if not p_name or not app_sel.value:
                ui.notify("Application and Preset Name are required.", type="warning")
                return
            ok, parsed = _parse_json_obj(json_in.value or "", "Settings JSON")
            if not ok:
                return
            try:
                app_id_int = int(app_sel.value)
                new_id = services.save_application_preset(
                    {"application_id": app_id_int, "name": p_name, "settings_json": parsed}
                )
                ui.notify(f"Created Settings Preset '{p_name}'", type="positive")
                dlg.close()
                on_created(int(new_id), app_id_int)
            except Exception as exc:
                ui.notify(f"Failed creating preset: {exc}", type="negative")

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button("Create Preset", on_click=save).props("dense no-caps").classes("ll-btn-primary px-3.5")

    dlg.open()


def open_inline_new_tech_config_dialog(
    ref_data: dict[str, list[dict[str, Any]]],
    *,
    on_created: Callable[[int], None],
) -> None:
    """Compact inline modal mirroring Library & DB Tab #4's Pipeline Tech Config creator."""
    techs = ref_data.get("pipeline_technologies") or []
    if not techs:
        ui.notify("No Pipeline Technologies found in database.", type="warning")
        return
    tech_by_id = {int(t["id"]): t for t in techs}
    tech_opts = {int(t["id"]): f"{t['name']} ({t['vendor']} · {t['integration_layer']})" for t in techs}
    default_tech = int(techs[0]["id"])

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-3").style("width: 44rem; max-width: 94vw;"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label("New Pipeline Tech Config").classes("text-sm font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        with ui.grid(columns=4).classes("w-full gap-2.5"):
            tech_sel = ui.select(tech_opts, value=default_tech, label="Technology *").props("dense outlined").classes("col-span-2")
            mode_sel = ui.select(_TECH_MODES, value="FIXED", label="Mode").props("dense outlined")
            preset_in = ui.input("Quality Preset", placeholder="e.g. Performance / C").props("dense outlined")

            app_ver = ui.input("App / Mod Version", placeholder="e.g. 3.3.0").props("dense outlined")
            model_ver = ui.input("Model Version", placeholder="e.g. 4.0").props("dense outlined")
            mult_in = ui.number("Multiplier", min=0.5, step=0.5, placeholder="e.g. 2 or 4").props("dense outlined")
            target_in = ui.number("Target FPS", min=1, placeholder="e.g. 144").props("dense outlined")

        with ui.grid(columns=3).classes("w-full gap-2.5 ll-callout p-2.5") as lsfg_box:
            api_sel = ui.select({"": "None", "DXGI": "DXGI", "WGC": "WGC"}, value="", label="Capture API").props("dense outlined")
            qt_sel = ui.select({"": "None", 0: "0", 1: "1", 2: "2"}, value="", label="Queue Target").props("dense outlined")
            flow_in = ui.number("Flow Scale (%)", min=25, max=100, placeholder="e.g. 100").props("dense outlined")

        with ui.grid(columns=3).classes("w-full gap-2.5 ll-callout ll-callout-info p-2.5") as r2_box:
            da_in = ui.number("Draw Ahead", step=0.1, placeholder="e.g. 0.5").props("dense outlined")
            id_in = ui.number("Input Delay (ms)", step=0.5, placeholder="Optional").props("dense outlined")
            wgf_sel = ui.select({"": "Default", "true": "True", "false": "False"}, value="", label="Warp Generated Frames").props("dense outlined")

        custom_extra_in = ui.input(
            "Additional Extra Params JSON (optional)",
            placeholder='e.g. {"inpainting": "fast"}',
        ).props("dense outlined").classes("w-full ll-num")

        def sync_vis() -> None:
            t = tech_by_id.get(int(tech_sel.value)) if tech_sel.value else {}
            mult_in.set_visibility(mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES"))
            target_in.set_visibility(mode_sel.value == "ADAPTIVE")
            lsfg_box.set_visibility(str((t or {}).get("name") or "").upper() == "LSFG")
            r2_box.set_visibility(is_warp_tech(t))

        tech_sel.on_value_change(lambda _: sync_vis())
        mode_sel.on_value_change(lambda _: sync_vis())
        sync_vis()

        def save() -> None:
            if not tech_sel.value:
                ui.notify("Select a technology.", type="warning")
                return
            if mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES") and mult_in.value is not None and float(mult_in.value) <= 0:
                ui.notify("Multiplier must be positive.", type="warning")
                return
            if mode_sel.value == "ADAPTIVE" and target_in.value is not None and float(target_in.value) <= 0:
                ui.notify("Target FPS must be positive.", type="warning")
                return
            ok, parsed_c = _parse_json_obj(custom_extra_in.value or "", "Additional Extra Params")
            if not ok:
                return
            ep: dict[str, Any] = dict(parsed_c or {})
            t = tech_by_id.get(int(tech_sel.value)) or {}
            if str(t.get("name") or "").upper() == "LSFG":
                if api_sel.value:
                    ep["capture_api"] = api_sel.value
                if qt_sel.value not in ("", None):
                    ep["queue_target"] = int(qt_sel.value)
                if flow_in.value is not None:
                    ep["flow_scale"] = int(flow_in.value)
            elif is_warp_tech(t):
                if da_in.value is not None:
                    ep["draw_ahead"] = float(da_in.value)
                if id_in.value is not None:
                    ep["input_delay"] = float(id_in.value)
                if wgf_sel.value in ("true", "false"):
                    ep["warp_generated_frames"] = wgf_sel.value == "true"

            payload = {
                "technology_id": int(tech_sel.value),
                "app_version": (app_ver.value or "").strip() or None,
                "model_version": (model_ver.value or "").strip() or None,
                "quality_preset": (preset_in.value or "").strip() or None,
                "mode": mode_sel.value,
                "multiplier": float(mult_in.value) if (mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES") and mult_in.value is not None) else None,
                "target_fps": int(target_in.value) if (mode_sel.value == "ADAPTIVE" and target_in.value is not None) else None,
                "extra_params": ep or None,
            }
            try:
                new_id = services.save_tech_config(payload)
                ui.notify("Created Pipeline Tech Config", type="positive")
                dlg.close()
                on_created(int(new_id))
            except Exception as exc:
                ui.notify(f"Failed creating tech config: {exc}", type="negative")

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button("Create Tech Config", on_click=save).props("dense no-caps").classes("ll-btn-primary px-3.5")

    dlg.open()


# =============================================================================
# 2. GROUP BULK EDIT MODAL (Explicit Patch Semantics + Coupled App/Preset)
# =============================================================================


def open_bulk_edit_group_dialog(
    group_label: str,
    group_cases: list[dict[str, Any]],
    *,
    on_applied: Callable[[], None],
) -> None:
    """Multi-field bulk patch modal for all test cases in a sidebar group."""
    if not group_cases:
        ui.notify("No test cases in this group.", type="warning")
        return

    case_ids = [int(c["id"]) for c in group_cases]
    initial_summary = summarize_group_fields(group_cases)
    ref_data_init = services.get_reference_data()
    state: dict[str, Any] = {
        "ref_data": ref_data_init,
        "edited": dict(initial_summary),
        "cap_mode": "keep" if initial_summary["framerate_cap_pair"] is MIXED_SENTINEL else ("uncapped" if initial_summary["framerate_cap_pair"][0] is None else "custom"),
        "cap_val": None if initial_summary["framerate_cap_pair"] is MIXED_SENTINEL else initial_summary["framerate_cap_pair"][0],
        "cap_prov": None if initial_summary["framerate_cap_pair"] is MIXED_SENTINEL else initial_summary["framerate_cap_pair"][1],
        "res_mode": "keep" if initial_summary["resolution"] is MIXED_SENTINEL else "set",
        "res_w": None if initial_summary["resolution"] is MIXED_SENTINEL else initial_summary["resolution"][0],
        "res_h": None if initial_summary["resolution"] is MIXED_SENTINEL else initial_summary["resolution"][1],
        "tech_keep": initial_summary["tech_config_ids"] is MIXED_SENTINEL,
        "tech_stack": [] if initial_summary["tech_config_ids"] is MIXED_SENTINEL else list(initial_summary["tech_config_ids"]),
        "tech_tree_expanded": _collect_branch_keys(
            build_tech_config_tree(ref_data_init.get("pipeline_tech_configs") or []),
            kinds={"vendor"},
        ),
        "tech_tree_search": {"q": ""},
        "tech_extra_filters": {},
        "hz_keep": initial_summary["tested_refresh_rate_hz"] is MIXED_SENTINEL,
        "action_keep": initial_summary["input_action"] is MIXED_SENTINEL,
    }

    def _compute_patch() -> tuple[dict[str, Any] | None, str | None]:
        ed = dict(state["edited"])
        if state["cap_mode"] == "keep":
            ed["framerate_cap_pair"] = MIXED_SENTINEL
        elif state["cap_mode"] == "uncapped":
            ed["framerate_cap_pair"] = (None, None)
        else:
            ed["framerate_cap_pair"] = normalize_cap_pair(state["cap_val"], state["cap_prov"])

        if state["res_mode"] == "keep":
            ed["resolution"] = MIXED_SENTINEL
        else:
            ed["resolution"] = normalize_resolution(state["res_w"], state["res_h"])

        ed["tech_config_ids"] = MIXED_SENTINEL if state["tech_keep"] else tuple(state["tech_stack"])
        if state["hz_keep"]:
            ed["tested_refresh_rate_hz"] = MIXED_SENTINEL
        if state["action_keep"]:
            ed["input_action"] = MIXED_SENTINEL

        try:
            patch = build_bulk_patch(initial_summary, ed, ref_data=state["ref_data"])
            return patch, None
        except ValueError as exc:
            return None, str(exc)

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-5 gap-3").style("width: 56rem; max-width: 94vw;"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            with ui.column().classes("gap-0.5 min-w-0"):
                ui.label(f"Bulk Edit Group ({len(case_ids)} cases)").classes("text-base font-semibold ll-text")
                ui.label(group_label).classes("text-xs ll-text-muted truncate")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        @ui.refreshable
        def form_body() -> None:
            rd = state["ref_data"]
            ed = state["edited"]
            preset_by_id = {int(p["id"]): p for p in (rd.get("application_presets") or [])}
            tech_by_id = {int(c["id"]): c for c in (rd.get("pipeline_tech_configs") or [])}

            def _select_opts(raw_pairs: list[tuple[Any, str]], *, allow_mixed: bool, allow_none: bool = False) -> dict[Any, str]:
                opts: dict[Any, str] = {}
                if allow_mixed:
                    opts[_KEEP_TOKEN] = "(Mixed — keep existing)"
                if allow_none:
                    opts[_NONE_TOKEN] = "None"
                for k, lbl in raw_pairs:
                    if k is None:
                        continue
                    opts[k] = lbl
                return opts

            def _to_sel(val: Any) -> Any:
                if val is MIXED_SENTINEL:
                    return _KEEP_TOKEN
                if val is None:
                    return _NONE_TOKEN
                return val

            def _from_sel(val: Any) -> Any:
                if val == _KEEP_TOKEN:
                    return MIXED_SENTINEL
                if val == _NONE_TOKEN:
                    return None
                return val

            app_opts = _select_opts(
                [(int(a["id"]), app_option(a)) for a in (rd.get("applications") or [])],
                allow_mixed=(initial_summary["application_id"] is MIXED_SENTINEL),
            )
            cur_app = ed["application_id"]
            if cur_app is MIXED_SENTINEL:
                preset_opts: dict[Any, str] = {_KEEP_TOKEN: "(Mixed — select an Application first)", _NONE_TOKEN: "None (Clear Preset)"}
            else:
                app_presets = [p for p in (rd.get("application_presets") or []) if int(p["application_id"]) == int(cur_app)]
                preset_opts = {}
                if initial_summary["application_preset_id"] is MIXED_SENTINEL and cur_app == initial_summary["application_id"]:
                    preset_opts[_KEEP_TOKEN] = "(Mixed — keep existing)"
                preset_opts[_NONE_TOKEN] = "None (No Preset)"
                for pr in app_presets:
                    preset_opts[int(pr["id"])] = str(pr["name"])

            disp_opts = _select_opts(
                [(int(d["id"]), f"{d['model']} ({d['display_panel_type']}, {d['max_refresh_rate']:g}Hz)") for d in (rd.get("displays") or [])],
                allow_mixed=(initial_summary["display_id"] is MIXED_SENTINEL),
            )
            sys_opts = _select_opts(
                [(int(s["id"]), f"{s['gpu']} / {s['cpu']} ({s['gpu_driver']})") for s in (rd.get("system_profiles") or [])],
                allow_mixed=(initial_summary["system_profile_id"] is MIXED_SENTINEL),
                allow_none=True,
            )
            os_opts = _select_opts(
                [(int(o["id"]), " ".join(p for p in (o.get("type"), o.get("distro"), o.get("version")) if p)) for o in (rd.get("operating_systems") or [])],
                allow_mixed=(initial_summary["operating_system_id"] is MIXED_SENTINEL),
                allow_none=True,
            )
            periph_opts = _select_opts(
                [(int(p["id"]), f"{p['model']} ({p['type']})") for p in (rd.get("peripherals") or [])],
                allow_mixed=(initial_summary["peripheral_id"] is MIXED_SENTINEL),
                allow_none=True,
            )
            vsync_opts = _select_opts([(v, v) for v in VSYNC_CONDITIONS], allow_mixed=(initial_summary["tested_v_sync_condition"] is MIXED_SENTINEL))
            vsync_prov_opts = _select_opts(
                [(v, v) for v in VSYNC_PROVIDERS if v is not None],
                allow_mixed=(initial_summary["tested_v_sync_provider"] is MIXED_SENTINEL),
                allow_none=True,
            )
            vrr_opts = _select_opts([(True, "ON"), (False, "OFF")], allow_mixed=(initial_summary["tested_vrr_condition"] is MIXED_SENTINEL))
            stim_opts = _select_opts([(s, s) for s in INPUT_STIMULI], allow_mixed=(initial_summary["input_stimulus"] is MIXED_SENTINEL))
            status_opts = _select_opts([(s, s) for s in CASE_STATUSES], allow_mixed=(initial_summary["status"] is MIXED_SENTINEL))

            with ui.column().classes("w-full overflow-y-auto max-h-[62vh] pr-2 gap-3"):
                with ui.grid(columns=2).classes("w-full gap-2.5"):
                    def on_app_chg(e: Any) -> None:
                        new_app = _from_sel(e.value)
                        ed["application_id"] = new_app
                        # Coupled reset: if app changed, ensure preset stays relationally valid
                        if new_app is MIXED_SENTINEL:
                            ed["application_preset_id"] = MIXED_SENTINEL
                        else:
                            cur_pid = ed.get("application_preset_id")
                            if cur_pid not in (None, MIXED_SENTINEL):
                                pr = preset_by_id.get(int(cur_pid))
                                if not pr or int(pr["application_id"]) != int(new_app):
                                    ed["application_preset_id"] = None
                            elif new_app != initial_summary.get("application_id"):
                                ed["application_preset_id"] = None
                        form_body.refresh()
                        patch_footer.refresh()

                    ui.select(
                        app_opts,
                        value=_to_sel(ed["application_id"]),
                        label="Application",
                        on_change=on_app_chg,
                    ).props("dense outlined")

                    with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                        p_sel_val = _to_sel(ed["application_preset_id"])
                        if p_sel_val not in preset_opts:
                            p_sel_val = _NONE_TOKEN if _NONE_TOKEN in preset_opts else next(iter(preset_opts))

                        def on_preset_chg(e: Any) -> None:
                            ed["application_preset_id"] = _from_sel(e.value)
                            form_body.refresh()
                            patch_footer.refresh()

                        ui.select(
                            preset_opts,
                            value=p_sel_val,
                            label="Settings Preset",
                            on_change=on_preset_chg,
                        ).props("dense outlined").classes("flex-1 min-w-0")

                        def _new_preset_cb(new_pid: int, app_id_int: int) -> None:
                            state["ref_data"] = services.get_reference_data()
                            if ed["application_id"] is MIXED_SENTINEL or int(ed["application_id"]) != app_id_int:
                                ed["application_id"] = app_id_int
                            ed["application_preset_id"] = new_pid
                            form_body.refresh()
                            patch_footer.refresh()

                        ui.button(
                            "+ New",
                            color=None,
                            on_click=lambda: open_inline_new_preset_dialog(
                                state["ref_data"],
                                default_app_id=int(cur_app) if cur_app not in (None, MIXED_SENTINEL) else None,
                                on_created=_new_preset_cb,
                            ),
                        ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2 shrink-0").tooltip(
                            "Create a new Settings Preset in SQLite"
                        )

                    # Read-only settings_json preview when a concrete preset is chosen
                    if ed["application_preset_id"] not in (None, MIXED_SENTINEL):
                        pr_obj = preset_by_id.get(int(ed["application_preset_id"]))
                        if pr_obj:
                            parsed = parse_extra(pr_obj.get("settings_json"))
                            with ui.column().classes(
                                "col-span-2 w-full ll-surface-inset ll-border px-2.5 py-1.5 gap-1"
                            ).style("border-radius: 2px;"):
                                ui.label(f"Preset Preview — {pr_obj['name']}").classes("ll-facet-label")
                                if parsed:
                                    with ui.row().classes("w-full gap-1 flex-wrap"):
                                        for k, v in sorted(parsed.items()):
                                            tok = format_app_setting_entry(str(k), v)
                                            if tok:
                                                ui.label(tok).classes("ll-tag ll-tag-neutral")
                                else:
                                    ui.label("No settings_json keys defined.").classes("text-[0.6875rem] ll-text-subtle")

                    ui.select(
                        disp_opts,
                        value=_to_sel(ed["display_id"]),
                        label="Display",
                        on_change=lambda e: (ed.__setitem__("display_id", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")

                    # Refresh rate (Hz) with keep-mixed support
                    with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                        hz_in = ui.number(
                            "Refresh Rate (Hz)",
                            value=None if state["hz_keep"] else ed["tested_refresh_rate_hz"],
                            min=1,
                            step=0.01,
                            placeholder="(Mixed — keep existing)" if state["hz_keep"] else "e.g. 165",
                            on_change=lambda e: (
                                state.__setitem__("hz_keep", e.value in (None, "") and initial_summary["tested_refresh_rate_hz"] is MIXED_SENTINEL),
                                ed.__setitem__("tested_refresh_rate_hz", float(e.value) if e.value not in (None, "") else initial_summary["tested_refresh_rate_hz"]),
                                patch_footer.refresh(),
                            ),
                        ).props("dense outlined").classes("flex-1 min-w-0")

                    # V-Sync & Provider
                    def on_vsync_chg(e: Any) -> None:
                        nv = _from_sel(e.value)
                        ed["tested_v_sync_condition"] = nv
                        if nv == "OFF":
                            ed["tested_v_sync_provider"] = None
                        form_body.refresh()
                        patch_footer.refresh()

                    ui.select(
                        vsync_opts,
                        value=_to_sel(ed["tested_v_sync_condition"]),
                        label="V-Sync Condition",
                        on_change=on_vsync_chg,
                    ).props("dense outlined")

                    vp_sel = ui.select(
                        vsync_prov_opts,
                        value=_to_sel(ed["tested_v_sync_provider"]),
                        label="V-Sync Provider",
                        on_change=lambda e: (ed.__setitem__("tested_v_sync_provider", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")
                    if ed["tested_v_sync_condition"] == "OFF":
                        vp_sel.disable()

                    # VRR & Status
                    ui.select(
                        vrr_opts,
                        value=_to_sel(ed["tested_vrr_condition"]),
                        label="VRR",
                        on_change=lambda e: (ed.__setitem__("tested_vrr_condition", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")
                    ui.select(
                        status_opts,
                        value=_to_sel(ed["status"]),
                        label="Status",
                        on_change=lambda e: (ed.__setitem__("status", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")

                    # Framerate Cap + Provider (free-form custom entry)
                    with ui.column().classes("col-span-2 w-full ll-surface-inset ll-border p-2.5 gap-2").style("border-radius: 2px;"):
                        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                            ui.label("Framerate Cap & Provider").classes("ll-facet-label")
                            cap_mode_opts: list[tuple[str, str, str | None]] = []
                            if initial_summary["framerate_cap_pair"] is MIXED_SENTINEL:
                                cap_mode_opts.append(("keep", "Keep Mixed", None))
                            cap_mode_opts.extend([("uncapped", "Uncapped", None), ("custom", "Custom FPS", None)])
                            segmented_toggle(
                                cap_mode_opts,
                                state["cap_mode"],
                                lambda m: (state.__setitem__("cap_mode", m), form_body.refresh(), patch_footer.refresh()),
                            )
                        if state["cap_mode"] == "custom":
                            with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                                ui.number(
                                    "FPS Cap",
                                    value=state["cap_val"],
                                    min=1,
                                    placeholder="e.g. 158",
                                    on_change=lambda e: (
                                        state.__setitem__("cap_val", int(e.value) if e.value not in (None, "") else None),
                                        patch_footer.refresh(),
                                    ),
                                ).props("dense outlined").classes("w-40 ll-num")
                                ui.select(
                                    {None: "None", "APP": "APP", "DRIVER": "DRIVER", "RTSS": "RTSS", "SPECIALK": "SPECIALK"},
                                    value=state["cap_prov"],
                                    label="Cap Provider",
                                    on_change=lambda e: (state.__setitem__("cap_prov", e.value), patch_footer.refresh()),
                                ).props("dense outlined").classes("flex-1")

                    # Resolution W x H
                    with ui.column().classes("col-span-2 w-full ll-surface-inset ll-border p-2.5 gap-2").style("border-radius: 2px;"):
                        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                            ui.label("Resolution (W × H)").classes("ll-facet-label")
                            if initial_summary["resolution"] is MIXED_SENTINEL:
                                segmented_toggle(
                                    [("keep", "Keep Mixed", None), ("set", "Set Resolution", None)],
                                    state["res_mode"],
                                    lambda m: (state.__setitem__("res_mode", m), form_body.refresh(), patch_footer.refresh()),
                                )
                        if state["res_mode"] == "set":
                            with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                                ui.number(
                                    "Res W",
                                    value=state["res_w"],
                                    min=1,
                                    placeholder="e.g. 5120",
                                    on_change=lambda e: (
                                        state.__setitem__("res_w", int(e.value) if e.value not in (None, "") else None),
                                        patch_footer.refresh(),
                                    ),
                                ).props("dense outlined").classes("flex-1 ll-num")
                                ui.number(
                                    "Res H",
                                    value=state["res_h"],
                                    min=1,
                                    placeholder="e.g. 2160",
                                    on_change=lambda e: (
                                        state.__setitem__("res_h", int(e.value) if e.value not in (None, "") else None),
                                        patch_footer.refresh(),
                                    ),
                                ).props("dense outlined").classes("flex-1 ll-num")

                    # Input Stimulus & Action
                    ui.select(
                        stim_opts,
                        value=_to_sel(ed["input_stimulus"]),
                        label="Input Stimulus",
                        on_change=lambda e: (ed.__setitem__("input_stimulus", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")
                    ui.input(
                        "Input Action",
                        value="" if state["action_keep"] else (ed["input_action"] or ""),
                        placeholder="(Mixed — keep existing)" if state["action_keep"] else "e.g. Left Click / (L) Small Move",
                        on_change=lambda e: (
                            state.__setitem__("action_keep", False),
                            ed.__setitem__("input_action", (e.value or "").strip() or None),
                            patch_footer.refresh(),
                        ),
                    ).props("dense outlined")

                    # System / OS / Peripheral
                    ui.select(
                        sys_opts,
                        value=_to_sel(ed["system_profile_id"]),
                        label="System Profile",
                        on_change=lambda e: (ed.__setitem__("system_profile_id", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")
                    ui.select(
                        os_opts,
                        value=_to_sel(ed["operating_system_id"]),
                        label="Operating System",
                        on_change=lambda e: (ed.__setitem__("operating_system_id", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")
                    ui.select(
                        periph_opts,
                        value=_to_sel(ed["peripheral_id"]),
                        label="Peripheral",
                        on_change=lambda e: (ed.__setitem__("peripheral_id", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined").classes("col-span-2")

                # Pipeline Tech Stack (optional bulk replace)
                with ui.column().classes("w-full ll-surface-inset ll-border p-2.5 gap-2").style("border-radius: 2px;"):
                    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                        ui.label("Pipeline Tech Stack").classes("ll-facet-label")
                        with ui.row().classes("items-center gap-1.5"):
                            if initial_summary["tech_config_ids"] is MIXED_SENTINEL:
                                segmented_toggle(
                                    [("keep", "Keep Mixed", None), ("replace", "Replace Stack", None)],
                                    "keep" if state["tech_keep"] else "replace",
                                    lambda m: (state.__setitem__("tech_keep", m == "keep"), form_body.refresh(), patch_footer.refresh()),
                                )
                            def _new_tech_cb(new_cfg_id: int) -> None:
                                state["ref_data"] = services.get_reference_data()
                                state["tech_keep"] = False
                                if new_cfg_id not in state["tech_stack"]:
                                    state["tech_stack"].append(new_cfg_id)
                                new_tree = build_tech_config_tree(state["ref_data"].get("pipeline_tech_configs") or [])
                                state["tech_tree_expanded"].update(_ancestors_for_config(new_tree, new_cfg_id))
                                form_body.refresh()
                                patch_footer.refresh()

                            ui.button(
                                "+ New Tech",
                                color=None,
                                on_click=lambda: open_inline_new_tech_config_dialog(state["ref_data"], on_created=_new_tech_cb),
                            ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2")

                    if not state["tech_keep"]:
                        with ui.row().classes("w-full items-center gap-1 flex-wrap"):
                            if not state["tech_stack"]:
                                ui.label("Pure Baseline (no pipeline stages)").classes("text-[0.6875rem] ll-text-subtle")
                            else:
                                for tid in list(state["tech_stack"]):
                                    with ui.row().classes("ll-badge ll-badge-info items-center gap-1"):
                                        ui.label(format_tech_stack_label((tid,), rd))
                                        ui.button(
                                            icon="close",
                                            on_click=lambda x=tid: (
                                                state["tech_stack"].remove(x) if x in state["tech_stack"] else None,
                                                form_body.refresh(),
                                                patch_footer.refresh(),
                                            ),
                                        ).props("flat round dense size=xs").classes("ll-btn-ghost")

                        def _toggle_bulk_tech(cid: int) -> None:
                            if cid in state["tech_stack"]:
                                state["tech_stack"].remove(cid)
                            else:
                                state["tech_stack"].append(cid)
                                state["tech_stack"].sort(
                                    key=lambda x: layer_rank((tech_by_id.get(x) or {}).get("integration_layer"))
                                )
                            form_body.refresh()
                            patch_footer.refresh()

                        _render_tech_tree_browser(
                            lambda: state["ref_data"].get("pipeline_tech_configs") or [],
                            state["tech_tree_expanded"],
                            state["tech_tree_search"],
                            extra_filters=state["tech_extra_filters"],
                            mode="stack",
                            get_selected_ids=lambda: set(state["tech_stack"]),
                            on_toggle_select=_toggle_bulk_tech,
                        )

        @ui.refreshable
        def patch_footer() -> None:
            patch, err = _compute_patch()
            with ui.column().classes("w-full pt-2 ll-divider-t gap-2"):
                if err:
                    with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-err text-xs"):
                        ui.icon("error_outline", size="14px").classes("ll-text-danger shrink-0")
                        ui.label(err).classes("ll-text-danger")
                elif patch and patch["summary_lines"]:
                    with ui.column().classes("w-full ll-callout ll-callout-info gap-1 text-xs"):
                        ui.label(f"Patch Summary ({len(patch['summary_lines'])} field change(s) → {len(case_ids)} cases)").classes(
                            "font-semibold ll-text-info"
                        )
                        with ui.row().classes("w-full gap-1 flex-wrap"):
                            for ln in patch["summary_lines"]:
                                ui.label(ln).classes("ll-tag ll-tag-neutral")
                else:
                    ui.label("No fields modified yet — untouched (and mixed) fields remain unchanged.").classes(
                        "text-xs ll-text-subtle"
                    )

                def _apply() -> None:
                    p, e_msg = _compute_patch()
                    if e_msg or not p or not p["changed_keys"]:
                        return
                    try:
                        n_upd = services.apply_bulk_case_patch(case_ids, p)
                        ui.notify(f"Updated {n_upd} test case(s) ({len(p['summary_lines'])} field(s) patched)", type="positive")
                        dlg.close()
                        on_applied()
                    except Exception as exc:
                        ui.notify(f"Bulk update failed: {exc}", type="negative")

                with ui.row().classes("w-full justify-end gap-2"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
                    apply_btn = ui.button(f"Apply to {len(case_ids)} Case(s)", icon="done_all", on_click=_apply).props(
                        "dense no-caps"
                    ).classes("ll-btn-primary px-3.5")
                    if err or not patch or not patch["changed_keys"]:
                        apply_btn.disable()

        form_body()
        patch_footer()

    dlg.open()


# =============================================================================
# 3. DYNAMIC EXPERIMENT MATRIX / PERMUTATION PLANNER MODAL
# =============================================================================


def open_matrix_planner_dialog(
    project_id: int,
    *,
    on_created: Callable[[], None],
    seed_cases: list[dict[str, Any]] | None = None,
    seed_title: str | None = None,
) -> None:
    """Two-pane Dynamic Experiment Matrix Planner with live Const|Var toggles and relational preview."""
    ref_data = services.get_reference_data()
    if not ref_data.get("applications") or not ref_data.get("displays"):
        ui.notify("Add at least one Application and Display in '4. Library & DB' first.", type="warning")
        return

    existing_sigs = services.list_project_case_signatures(int(project_id))

    # Initialize Const / Var buckets either from seed_cases ('Clone into Matrix...') or smart DB defaults
    default_app_id = int(ref_data["applications"][0]["id"])
    default_disp = ref_data["displays"][0]
    default_disp_id = int(default_disp["id"])
    default_hz = float(default_disp.get("max_refresh_rate") or 240.0)
    default_res = normalize_resolution(default_disp.get("max_resolution_w"), default_disp.get("max_resolution_h"))
    default_sys = int(ref_data["system_profiles"][0]["id"]) if ref_data.get("system_profiles") else None
    default_os = int(ref_data["operating_systems"][0]["id"]) if ref_data.get("operating_systems") else None
    default_periph = int(ref_data["peripherals"][0]["id"]) if ref_data.get("peripherals") else None

    if seed_cases:
        seed_consts, seed_vars = seed_matrix_from_cases(seed_cases)
    else:
        seed_consts = {
            "application_id": default_app_id,
            "application_preset_id": None,
            "display_id": default_disp_id,
            "tested_refresh_rate_hz": default_hz,
            "resolution": default_res,
            "tested_v_sync_condition": "OFF",
            "tested_v_sync_provider": None,
            "tested_vrr_condition": True,
            "framerate_cap_pair": (None, None),
            "input_stimulus": "CLICK",
            "input_action": DEFAULT_ACTION_BY_STIMULUS["CLICK"],
            "system_profile_id": default_sys,
            "operating_system_id": default_os,
            "peripheral_id": default_periph,
            "status": "PLANNED",
        }
        seed_vars = {"tech_config_ids": [()]}

    # Track modes ('const' | 'var'), constant value, variable value list, custom chips, and composable tech stacks
    modes: dict[str, str] = {}
    const_vals: dict[str, Any] = {}
    var_vals: dict[str, list[Any]] = {}
    for k in _MATRIX_DIM_ORDER:
        if k == "tech_config_ids":
            continue
        if k in seed_vars:
            modes[k] = "var"
            var_vals[k] = list(seed_vars[k])
            const_vals[k] = seed_vars[k][0] if seed_vars[k] else None
        else:
            modes[k] = "const"
            c_val = seed_consts.get(k)
            const_vals[k] = c_val
            var_vals[k] = [c_val] if c_val is not None or k in ("application_preset_id", "framerate_cap_pair", "tested_v_sync_provider", "system_profile_id", "operating_system_id", "peripheral_id", "resolution", "input_action") else []

    # Initialize composable Pipeline Tech Stack (pinned constant layers + varied layers)
    if seed_cases:
        seed_stacks = [
            normalize_tech_stack(
                c.get("tech_config_ids")
                if c.get("tech_config_ids") is not None
                else [s["tech_config_id"] for s in (c.get("tech_stack") or []) if s.get("tech_config_id") is not None]
            )
            for c in seed_cases
        ]
        init_pinned, init_varied_lists = decompose_tech_stacks(seed_stacks)
        init_varied: list[tuple[int, ...]] = [tuple(v) for v in init_varied_lists]
    else:
        init_pinned = []
        init_varied = [()]

    init_tree = build_tech_config_tree(ref_data.get("pipeline_tech_configs") or [])
    init_expanded = _collect_branch_keys(init_tree, kinds={"vendor"})
    for cid in init_pinned:
        init_expanded.update(_ancestors_for_config(init_tree, cid))
    for st in init_varied:
        for cid in st:
            init_expanded.update(_ancestors_for_config(init_tree, cid))

    custom_caps: list[tuple[int | None, str | None]] = list(QUICK_FPS_CAPS)
    for c_pair in ([const_vals.get("framerate_cap_pair")] + list(var_vals.get("framerate_cap_pair") or [])):
        if isinstance(c_pair, tuple) and c_pair not in custom_caps:
            custom_caps.append(c_pair)

    custom_hzs: list[float] = list(QUICK_REFRESH_RATES)
    for hz_v in ([const_vals.get("tested_refresh_rate_hz")] + list(var_vals.get("tested_refresh_rate_hz") or [])):
        if hz_v is not None and float(hz_v) not in custom_hzs:
            custom_hzs.append(float(hz_v))

    custom_resolutions: list[tuple[int, int]] = list(QUICK_RESOLUTIONS)
    for r_pair in ([const_vals.get("resolution")] + list(var_vals.get("resolution") or [])):
        if isinstance(r_pair, tuple) and r_pair[0] and r_pair[1] and r_pair not in custom_resolutions:
            custom_resolutions.append((int(r_pair[0]), int(r_pair[1])))

    m_state: dict[str, Any] = {
        "ref_data": ref_data,
        "existing_sigs": existing_sigs,
        "modes": modes,
        "const_vals": const_vals,
        "var_vals": var_vals,
        "pinned_tech_ids": list(init_pinned),
        "varied_tech_stacks": list(init_varied),
        "tech_tree_expanded": init_expanded,
        "tech_tree_search": {"q": ""},
        "tech_extra_filters": {},
        "configured_branch_keys": set(),
        "scoped_contributed_ids": set(),
        "custom_caps": custom_caps,
        "custom_hzs": custom_hzs,
        "custom_resolutions": custom_resolutions,
        "unchecked_sigs": set(),
    }

    def _active_app_ids() -> list[int]:
        if m_state["modes"]["application_id"] == "var":
            return [int(a) for a in m_state["var_vals"]["application_id"] if a is not None]
        v = m_state["const_vals"].get("application_id")
        return [int(v)] if v is not None else []

    def _build_rows() -> list[dict[str, Any]]:
        consts: dict[str, Any] = {"status": "PLANNED"}
        vars_dict: dict[str, list[Any]] = {}
        for k in _MATRIX_DIM_ORDER:
            if k == "tech_config_ids":
                continue
            if m_state["modes"][k] == "var":
                vars_dict[k] = list(m_state["var_vals"][k])
            else:
                consts[k] = m_state["const_vals"].get(k)
        return generate_matrix_permutations(
            consts,
            vars_dict,
            _presets_by_app_map(m_state["ref_data"]),
            m_state["existing_sigs"],
            pinned_tech_ids=m_state["pinned_tech_ids"],
            varied_tech_stacks=m_state["varied_tech_stacks"],
        )

    def _toggle_mode(k: str, new_mode: str) -> None:
        if m_state["modes"][k] == new_mode:
            return
        m_state["modes"][k] = new_mode
        if new_mode == "var" and not m_state["var_vals"][k]:
            cv = m_state["const_vals"].get(k)
            if cv is not None or k in ("application_preset_id", "framerate_cap_pair", "tested_v_sync_provider"):
                m_state["var_vals"][k] = [cv]
        elif new_mode == "const" and m_state["var_vals"][k]:
            m_state["const_vals"][k] = m_state["var_vals"][k][0]
        left_pane.refresh()
        right_pane.refresh()

    def _toggle_var_chip(k: str, val: Any) -> None:
        lst = m_state["var_vals"][k]
        if val in lst:
            lst.remove(val)
        else:
            lst.append(val)
        left_pane.refresh()
        right_pane.refresh()

    def _format_cell(k: str, row: dict[str, Any]) -> str:
        spec = CASE_FIELD_BY_KEY[k]
        if k == "framerate_cap_pair":
            val = (row.get("tested_framerate_cap"), row.get("tested_framerate_cap_provider"))
        elif k == "resolution":
            val = (row.get("tested_resolution_w"), row.get("tested_resolution_h"))
        else:
            val = row.get(k)
        return spec.formatter(val, m_state["ref_data"]) if spec.formatter else str(val)

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-3 flex flex-col flex-nowrap overflow-hidden").style(
        "width: 96vw; max-width: 112rem; height: 88vh;"
    ):
        # Modal Header
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b shrink-0"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("grid_on", size="18px").classes("ll-text-accent")
                title_txt = f"Plan Experiment Matrix — {seed_title}" if seed_title else "Plan Experiment Matrix"
                ui.label(title_txt).classes("text-base font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        # Main 3-Column Split: [1: Pipeline Tech Stack] | [2: Dimensions & Constants] | [3: Generated Plan Preview]
        with ui.row().classes("w-full flex-1 min-h-0 gap-3 flex-nowrap overflow-hidden"):
            # COLUMN 1 (34%): Dedicated Full-Height Composable Pipeline Tech Stack Column
            with ui.column().classes("h-full min-h-0 ll-panel p-2.5 gap-2 flex-nowrap overflow-hidden").style("flex: 0 0 34%;"):
                tree_refresh_ref: dict[str, Callable[[], None] | None] = {"fn": None}

                def _sync_tech_views() -> None:
                    tech_header_and_summary.refresh()
                    if tree_refresh_ref["fn"] is not None:
                        tree_refresh_ref["fn"]()
                    right_pane.refresh()

                def _sync_configured_scope() -> None:
                    """Recompute scoped matching configs from configured branches + active facets into varied_tech_stacks."""
                    all_cfgs = m_state["ref_data"].get("pipeline_tech_configs") or []
                    cfg_by_id = {int(c["id"]): c for c in all_cfgs}
                    raw_tree = build_tech_config_tree(all_cfgs)
                    scoped_keys = m_state["configured_branch_keys"]
                    scoped_ids = _collect_scoped_leaf_ids(raw_tree, scoped_keys)

                    # Prune stale active facet chips that are no longer present in the current scope
                    if scoped_ids:
                        avail_facets = extract_scoped_facets(all_cfgs, scoped_ids)
                        for fk in list(m_state["tech_extra_filters"].keys()):
                            valid_vals = set(avail_facets.get(fk) or ())
                            kept = m_state["tech_extra_filters"][fk] & valid_vals
                            if kept:
                                m_state["tech_extra_filters"][fk] = kept
                            else:
                                m_state["tech_extra_filters"].pop(fk, None)
                        scoped_cfgs = [cfg_by_id[cid] for cid in scoped_ids if cid in cfg_by_id]
                        matched_ids = [
                            int(c["id"])
                            for c in filter_configs_by_facets(scoped_cfgs, m_state["tech_extra_filters"])
                        ]
                    else:
                        matched_ids = []

                    pinned_set = set(m_state["pinned_tech_ids"])
                    new_contrib = [cid for cid in matched_ids if cid not in pinned_set]
                    new_contrib_set = set(new_contrib)
                    prev_contrib_set: set[int] = m_state["scoped_contributed_ids"]

                    # Remove only previously scope-contributed singletons that no longer match
                    # (preserves pinned_tech_ids, Baseline (), and manually added individual leaves!)
                    removed_set = prev_contrib_set - new_contrib_set
                    if removed_set:
                        rm_tuples = {(cid,) for cid in removed_set}
                        m_state["varied_tech_stacks"] = [
                            st for st in m_state["varied_tech_stacks"] if st not in rm_tuples
                        ]

                    existing_v = set(m_state["varied_tech_stacks"])
                    for cid in new_contrib:
                        tup = (cid,)
                        if tup not in existing_v:
                            m_state["varied_tech_stacks"].append(tup)
                            existing_v.add(tup)

                    m_state["scoped_contributed_ids"] = new_contrib_set

                def _toggle_configure(branch_key: str) -> None:
                    sk = m_state["configured_branch_keys"]
                    if branch_key in sk:
                        sk.discard(branch_key)
                    else:
                        sk.add(branch_key)
                    _sync_configured_scope()
                    _sync_tech_views()

                def _clear_scope() -> None:
                    m_state["configured_branch_keys"].clear()
                    m_state["tech_extra_filters"].clear()
                    _sync_configured_scope()
                    _sync_tech_views()

                def _on_facets_changed() -> None:
                    if m_state["configured_branch_keys"]:
                        _sync_configured_scope()
                    _sync_tech_views()

                def _toggle_pin(cid: int) -> None:
                    pinned = m_state["pinned_tech_ids"]
                    if cid in pinned:
                        pinned.remove(cid)
                    else:
                        pinned.append(cid)
                        pinned.sort()
                        # Remove redundant singleton entry from varied_tech_stacks
                        if (cid,) in m_state["varied_tech_stacks"]:
                            m_state["varied_tech_stacks"].remove((cid,))
                        m_state["scoped_contributed_ids"].discard(cid)
                    if m_state["configured_branch_keys"]:
                        _sync_configured_scope()
                    _sync_tech_views()

                def _toggle_vary(cid: int) -> None:
                    varied = m_state["varied_tech_stacks"]
                    tup = (cid,)
                    if tup in varied:
                        varied.remove(tup)
                        m_state["scoped_contributed_ids"].discard(cid)
                    else:
                        varied.append(tup)
                        # Remove from pinned if user switched it to Vary
                        if cid in m_state["pinned_tech_ids"]:
                            m_state["pinned_tech_ids"].remove(cid)
                    _sync_tech_views()

                def _toggle_branch_vary(cids: list[int], remove_all: bool) -> None:
                    varied = m_state["varied_tech_stacks"]
                    pinned = m_state["pinned_tech_ids"]
                    if remove_all:
                        rm_set = {(int(c),) for c in cids}
                        m_state["varied_tech_stacks"] = [st for st in varied if st not in rm_set]
                        m_state["scoped_contributed_ids"].difference_update(int(c) for c in cids)
                    else:
                        existing_v = set(varied)
                        for c in cids:
                            ci = int(c)
                            tup = (ci,)
                            if tup not in existing_v:
                                varied.append(tup)
                                existing_v.add(tup)
                            if ci in pinned:
                                pinned.remove(ci)
                    _sync_tech_views()

                def _toggle_baseline(include: bool) -> None:
                    varied = m_state["varied_tech_stacks"]
                    if include and () not in varied:
                        varied.insert(0, ())
                    elif not include and () in varied:
                        varied.remove(())
                    _sync_tech_views()

                def _remove_varied(st: tuple[int, ...]) -> None:
                    if st in m_state["varied_tech_stacks"]:
                        m_state["varied_tech_stacks"].remove(st)
                    if len(st) == 1:
                        m_state["scoped_contributed_ids"].discard(int(st[0]))
                    _sync_tech_views()

                def _on_new_tech(new_cid: int) -> None:
                    m_state["ref_data"] = services.get_reference_data()
                    tup = (int(new_cid),)
                    if tup not in m_state["varied_tech_stacks"]:
                        m_state["varied_tech_stacks"].append(tup)
                    new_tree = build_tech_config_tree(m_state["ref_data"].get("pipeline_tech_configs") or [])
                    m_state["tech_tree_expanded"].update(_ancestors_for_config(new_tree, int(new_cid)))
                    _sync_tech_views()

                @ui.refreshable
                def tech_header_and_summary() -> None:
                    rd_now = m_state["ref_data"]
                    cfgs_by_id = {int(c["id"]): c for c in (rd_now.get("pipeline_tech_configs") or [])}
                    pinned = m_state["pinned_tech_ids"]
                    varied = m_state["varied_tech_stacks"]
                    composed = compose_tech_stacks(pinned, varied)

                    with ui.row().classes("w-full items-center justify-between gap-1.5 flex-nowrap shrink-0"):
                        with ui.row().classes("items-center gap-1.5 min-w-0 flex-wrap"):
                            ui.label("Pipeline Tech Stack").classes("text-xs font-semibold ll-text")
                            if len(composed) > 1:
                                lbl_st = f"Sweeping {len(composed)}" + (f" · {len(pinned)} Pinned" if pinned else "")
                                ui.label(lbl_st).classes("ll-badge ll-badge-info ll-num")
                            elif len(composed) == 1 and pinned:
                                ui.label(f"Const · {len(pinned)} Pinned").classes("ll-badge ll-badge-warn ll-num")
                            elif len(composed) == 1:
                                ui.label("Const · 1 Stack").classes("ll-badge ll-badge-neutral ll-num")
                            else:
                                ui.label("None Selected").classes("ll-badge ll-badge-warn")

                        ui.button(
                            "+ New",
                            color=None,
                            on_click=lambda: open_inline_new_tech_config_dialog(
                                m_state["ref_data"],
                                on_created=_on_new_tech,
                            ),
                        ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-1.5 shrink-0")

                    # Top Summary Strip: Pinned (Constant) + Varying (Swept)
                    with ui.column().classes("w-full ll-surface-inset ll-border p-2 gap-1.5 shrink-0").style("border-radius: 2px;"):
                        with ui.row().classes("w-full items-center gap-1.5 flex-wrap"):
                            ui.label("Pinned (Constant in all cases):").classes("ll-facet-label shrink-0")
                            if not pinned:
                                ui.label("None").classes("text-[0.6875rem] ll-text-subtle")
                            else:
                                for pid_t in list(pinned):
                                    cfg_obj = cfgs_by_id.get(int(pid_t))
                                    lbl = format_tech_config_chip_label(cfg_obj) if cfg_obj else f"#{pid_t}"
                                    with ui.row().classes("ll-badge ll-badge-warn items-center gap-0.5"):
                                        ui.label(lbl)
                                        ui.button(
                                            icon="close",
                                            on_click=lambda x=pid_t: _toggle_pin(x),
                                        ).props("flat round dense size=xs").classes("ll-btn-ghost")

                        with ui.row().classes("w-full items-center justify-between gap-1.5 flex-wrap pt-1 ll-divider-t"):
                            ui.label("Varying (Swept across cases):").classes("ll-facet-label shrink-0")
                            ui.checkbox(
                                "Include Baseline (no variable layer)",
                                value=() in varied,
                                on_change=lambda e: _toggle_baseline(bool(e.value)),
                            ).props("dense").classes("text-[0.6875rem] ll-text-muted")

                        with ui.row().classes("w-full items-center gap-1 flex-wrap overflow-y-auto").style("max-height: 7.5rem;"):
                            if not varied:
                                empty_msg = (
                                    "Pinned only (Constant across all cases)"
                                    if pinned
                                    else "Select Baseline above or click Vary on any config below"
                                )
                                ui.label(empty_msg).classes("text-[0.6875rem] ll-text-subtle")
                            else:
                                for st in list(varied):
                                    if st == ():
                                        v_lbl = "Baseline (Pinned only)" if pinned else "Pure Baseline"
                                    else:
                                        v_lbl = format_tech_stack_label(st, rd_now)
                                    with ui.row().classes("ll-badge ll-badge-info items-center gap-0.5"):
                                        ui.label(v_lbl)
                                        ui.button(
                                            icon="close",
                                            on_click=lambda s=st: _remove_varied(s),
                                        ).props("flat round dense size=xs").classes("ll-btn-ghost")

                tech_header_and_summary()

                tree_refresh_ref["fn"] = _render_tech_tree_browser(
                    lambda: m_state["ref_data"].get("pipeline_tech_configs") or [],
                    m_state["tech_tree_expanded"],
                    m_state["tech_tree_search"],
                    extra_filters=m_state["tech_extra_filters"],
                    configured_branch_keys=m_state["configured_branch_keys"],
                    fill_height=True,
                    mode="composable",
                    get_pinned_ids=lambda: set(m_state["pinned_tech_ids"]),
                    get_varied_single_ids=lambda: {st[0] for st in m_state["varied_tech_stacks"] if len(st) == 1},
                    on_toggle_pin=_toggle_pin,
                    on_toggle_vary=_toggle_vary,
                    on_toggle_branch_vary=_toggle_branch_vary,
                    on_toggle_configure=_toggle_configure,
                    on_clear_scope=_clear_scope,
                    on_facets_changed=_on_facets_changed,
                )

            # COLUMN 2 (31%): Additional Variation Axes & Shared Constants
            with ui.column().classes("h-full min-h-0 overflow-y-auto pr-1.5 gap-3").style("flex: 0 0 31%;"):
                @ui.refreshable
                def left_pane() -> None:
                    rd = m_state["ref_data"]
                    app_ids_active = _active_app_ids()

                    def _dim_header(k: str, extra_btn: Callable[[], None] | None = None) -> None:
                        spec = CASE_FIELD_BY_KEY[k]
                        with ui.row().classes("w-full items-center justify-between gap-1.5 flex-nowrap"):
                            ui.label(spec.label).classes("text-xs font-semibold ll-text")
                            with ui.row().classes("items-center gap-1 shrink-0 flex-nowrap"):
                                if extra_btn is not None:
                                    extra_btn()
                                segmented_toggle(
                                    [("const", "Const", None), ("var", "Var", None)],
                                    m_state["modes"][k],
                                    lambda nm, key=k: _toggle_mode(key, nm),
                                )

                    def _render_dim_control(k: str) -> None:
                        spec = CASE_FIELD_BY_KEY[k]
                        is_var = m_state["modes"][k] == "var"

                        # Inline +New button hook for Settings Preset
                        extra_fn: Callable[[], None] | None = None
                        if k == "application_preset_id":
                            def _on_new_preset(new_pid: int, aid: int) -> None:
                                m_state["ref_data"] = services.get_reference_data()
                                if m_state["modes"]["application_id"] == "const":
                                    m_state["const_vals"]["application_id"] = aid
                                elif aid not in m_state["var_vals"]["application_id"]:
                                    m_state["var_vals"]["application_id"].append(aid)
                                if m_state["modes"]["application_preset_id"] == "var":
                                    if new_pid not in m_state["var_vals"]["application_preset_id"]:
                                        m_state["var_vals"]["application_preset_id"].append(new_pid)
                                else:
                                    m_state["const_vals"]["application_preset_id"] = new_pid
                                left_pane.refresh()
                                right_pane.refresh()

                            extra_fn = lambda: ui.button(
                                "+ New",
                                color=None,
                                on_click=lambda: open_inline_new_preset_dialog(
                                    m_state["ref_data"],
                                    default_app_id=app_ids_active[0] if app_ids_active else None,
                                    on_created=_on_new_preset,
                                ),
                            ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-1.5")

                        with ui.column().classes("w-full ll-panel p-2.5 gap-1.5"):
                            _dim_header(k, extra_btn=extra_fn)

                            # 1. Framerate Cap + Provider (custom FPS + quick chips)
                            if k == "framerate_cap_pair":
                                if not is_var:
                                    cur_pair = m_state["const_vals"].get(k) or (None, None)
                                    with ui.row().classes("w-full gap-1 flex-wrap"):
                                        for pair in m_state["custom_caps"]:
                                            is_on = cur_pair == pair
                                            ui.button(
                                                format_cap_pair(pair),
                                                color=None,
                                                on_click=lambda p=pair: (
                                                    m_state["const_vals"].__setitem__(k, p),
                                                    left_pane.refresh(),
                                                    right_pane.refresh(),
                                                ),
                                            ).props("flat dense no-caps").classes("ll-chip-on" if is_on else "ll-chip-off")
                                else:
                                    sel_caps = m_state["var_vals"][k]
                                    with ui.row().classes("w-full gap-1 flex-wrap"):
                                        for pair in m_state["custom_caps"]:
                                            is_on = pair in sel_caps
                                            ui.button(
                                                format_cap_pair(pair),
                                                color=None,
                                                on_click=lambda p=pair: _toggle_var_chip(k, p),
                                            ).props("flat dense no-caps").classes("ll-chip-on" if is_on else "ll-chip-off")

                                with ui.row().classes("w-full items-center gap-1.5 pt-1 flex-nowrap"):
                                    cfps_in = ui.number("Custom FPS", min=1, placeholder="e.g. 141").props("dense outlined").classes("w-28 ll-num")
                                    cprov_sel = ui.select(
                                        {None: "None", "APP": "APP", "DRIVER": "DRIVER", "RTSS": "RTSS", "SPECIALK": "SPECIALK"},
                                        value="DRIVER",
                                        label="Provider",
                                    ).props("dense outlined").classes("flex-1")

                                    def _add_custom_cap() -> None:
                                        if cfps_in.value in (None, "") or float(cfps_in.value) <= 0:
                                            ui.notify("Enter a positive FPS cap value.", type="warning")
                                            return
                                        pair = normalize_cap_pair(cfps_in.value, cprov_sel.value)
                                        if pair not in m_state["custom_caps"]:
                                            m_state["custom_caps"].append(pair)
                                        if m_state["modes"][k] == "var":
                                            if pair not in m_state["var_vals"][k]:
                                                m_state["var_vals"][k].append(pair)
                                        else:
                                            m_state["const_vals"][k] = pair
                                        left_pane.refresh()
                                        right_pane.refresh()

                                    ui.button("+ Add", color=None, on_click=_add_custom_cap).props("dense no-caps").classes(
                                        "ll-btn-secondary text-[0.6875rem] px-2 shrink-0"
                                    )
                                return

                            # 3. Refresh Rate (Hz) with custom input
                            if k == "tested_refresh_rate_hz":
                                if not is_var:
                                    ui.number(
                                        "Hz",
                                        value=m_state["const_vals"].get(k),
                                        min=1,
                                        step=0.01,
                                        on_change=lambda e: (
                                            m_state["const_vals"].__setitem__(k, float(e.value) if e.value not in (None, "") else 240.0),
                                            right_pane.refresh(),
                                        ),
                                    ).props("dense outlined").classes("w-full ll-num")
                                else:
                                    sel_hzs = m_state["var_vals"][k]
                                    with ui.row().classes("w-full gap-1 flex-wrap"):
                                        for hz in m_state["custom_hzs"]:
                                            ui.button(
                                                f"{hz:g} Hz",
                                                color=None,
                                                on_click=lambda v=hz: _toggle_var_chip(k, v),
                                            ).props("flat dense no-caps").classes("ll-chip-on" if hz in sel_hzs else "ll-chip-off")
                                    with ui.row().classes("w-full items-center gap-1.5 pt-1 flex-nowrap"):
                                        chz_in = ui.number("Custom Hz", min=1, step=0.01, placeholder="e.g. 280").props("dense outlined").classes("flex-1 ll-num")

                                        def _add_hz() -> None:
                                            if chz_in.value in (None, "") or float(chz_in.value) <= 0:
                                                return
                                            hv = float(chz_in.value)
                                            if hv not in m_state["custom_hzs"]:
                                                m_state["custom_hzs"].append(hv)
                                            if hv not in m_state["var_vals"][k]:
                                                m_state["var_vals"][k].append(hv)
                                            left_pane.refresh()
                                            right_pane.refresh()

                                        ui.button("+ Add", color=None, on_click=_add_hz).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2 shrink-0")
                                return

                            # 4. Resolution (W x H)
                            if k == "resolution":
                                if not is_var:
                                    rw, rh = m_state["const_vals"].get(k) or (None, None)
                                    with ui.row().classes("w-full gap-2 flex-nowrap"):
                                        ui.number(
                                            "Width",
                                            value=rw,
                                            min=1,
                                            on_change=lambda e: (
                                                m_state["const_vals"].__setitem__(k, normalize_resolution(e.value, (m_state["const_vals"].get(k) or (None, None))[1])),
                                                right_pane.refresh(),
                                            ),
                                        ).props("dense outlined").classes("flex-1 ll-num")
                                        ui.number(
                                            "Height",
                                            value=rh,
                                            min=1,
                                            on_change=lambda e: (
                                                m_state["const_vals"].__setitem__(k, normalize_resolution((m_state["const_vals"].get(k) or (None, None))[0], e.value)),
                                                right_pane.refresh(),
                                            ),
                                        ).props("dense outlined").classes("flex-1 ll-num")
                                else:
                                    sel_res = m_state["var_vals"][k]
                                    with ui.row().classes("w-full gap-1 flex-wrap"):
                                        for r_p in m_state["custom_resolutions"]:
                                            ui.button(
                                                format_resolution(r_p),
                                                color=None,
                                                on_click=lambda v=r_p: _toggle_var_chip(k, v),
                                            ).props("flat dense no-caps").classes("ll-chip-on" if r_p in sel_res else "ll-chip-off")
                                return

                            # 5. Free-text Input Action
                            if k == "input_action":
                                if not is_var:
                                    ui.input(
                                        value=m_state["const_vals"].get(k) or "",
                                        placeholder="e.g. Left Click / (L) Small Move",
                                        on_change=lambda e: (
                                            m_state["const_vals"].__setitem__(k, (e.value or "").strip() or None),
                                            right_pane.refresh(),
                                        ),
                                    ).props("dense outlined").classes("w-full")
                                else:
                                    sel_acts = m_state["var_vals"][k]
                                    with ui.row().classes("w-full gap-1 flex-wrap"):
                                        for act in list(sel_acts):
                                            ui.button(
                                                act or "Default",
                                                color=None,
                                                on_click=lambda v=act: _toggle_var_chip(k, v),
                                            ).props("flat dense no-caps").classes("ll-chip-on")
                                    with ui.row().classes("w-full items-center gap-1.5 pt-1 flex-nowrap"):
                                        cact_in = ui.input("Add Action", placeholder="e.g. (L) Small Move").props("dense outlined").classes("flex-1")

                                        def _add_act() -> None:
                                            av = (cact_in.value or "").strip()
                                            if av and av not in m_state["var_vals"][k]:
                                                m_state["var_vals"][k].append(av)
                                                left_pane.refresh()
                                                right_pane.refresh()

                                        ui.button("+ Add", color=None, on_click=_add_act).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2 shrink-0")
                                return

                            # 6. Generic DB-driven Entity / Coupled Entity / Enum / Bool dimensions
                            parent_arg = app_ids_active if k == "application_preset_id" else None
                            raw_opts = spec.options_loader(rd, parent_arg) if spec.options_loader else []
                            if not is_var:
                                opt_dict = {v: lbl for v, lbl in raw_opts}
                                cur_v = m_state["const_vals"].get(k)
                                if cur_v not in opt_dict and opt_dict:
                                    cur_v = next(iter(opt_dict))
                                    m_state["const_vals"][k] = cur_v

                                def _on_const_sel(e: Any, key: str = k) -> None:
                                    m_state["const_vals"][key] = e.value
                                    if key == "application_id":
                                        # Re-scope preset to new app
                                        valid_p = set(_presets_by_app_map(m_state["ref_data"]).get(int(e.value), ()))
                                        if m_state["const_vals"].get("application_preset_id") not in valid_p:
                                            m_state["const_vals"]["application_preset_id"] = None
                                        m_state["var_vals"]["application_preset_id"] = [
                                            p for p in m_state["var_vals"]["application_preset_id"]
                                            if p is None or int(p) in valid_p
                                        ] or [None]
                                    elif key == "input_stimulus":
                                        if m_state["modes"]["input_action"] == "const":
                                            m_state["const_vals"]["input_action"] = DEFAULT_ACTION_BY_STIMULUS.get(str(e.value), "")
                                    elif key == "tested_v_sync_condition" and e.value == "OFF":
                                        m_state["const_vals"]["tested_v_sync_provider"] = None
                                    left_pane.refresh()
                                    right_pane.refresh()

                                ui.select(opt_dict, value=cur_v, on_change=_on_const_sel).props("dense outlined").classes("w-full")
                            else:
                                sel_list = m_state["var_vals"][k]
                                with ui.row().classes("w-full gap-1 flex-wrap"):
                                    for opt_val, opt_lbl in raw_opts:
                                        is_on = opt_val in sel_list
                                        ui.button(
                                            opt_lbl,
                                            color=None,
                                            on_click=lambda v=opt_val, key=k: _toggle_var_chip(key, v),
                                        ).props("flat dense no-caps").classes("ll-chip-on" if is_on else "ll-chip-off")

                    other_dims = [k for k in _MATRIX_DIM_ORDER if k != "tech_config_ids"]
                    var_keys = [k for k in other_dims if m_state["modes"][k] == "var"]
                    const_keys = [k for k in other_dims if m_state["modes"][k] == "const"]

                    ui.label(f"1. Additional Variation Axes ({len(var_keys)})").classes("ll-section-label")
                    if not var_keys:
                        ui.label("Toggle any dimension below to 'Var' to sweep across multiple values.").classes("text-xs ll-text-subtle")
                    for vk in var_keys:
                        _render_dim_control(vk)

                    ui.label(f"2. Shared Constants ({len(const_keys)})").classes("ll-section-label pt-2")
                    for ck in const_keys:
                        _render_dim_control(ck)

                left_pane()

            # RIGHT PANE (52%): Live Generated Plan Preview
            with ui.column().classes("flex-1 h-full min-h-0 min-w-0 gap-2 flex-nowrap overflow-hidden"):
                @ui.refreshable
                def right_pane() -> None:
                    rd = m_state["ref_data"]
                    rows = _build_rows()
                    composed_stacks = compose_tech_stacks(m_state["pinned_tech_ids"], m_state["varied_tech_stacks"])
                    tech_is_varying = len(composed_stacks) > 1
                    other_dims = [k for k in _MATRIX_DIM_ORDER if k != "tech_config_ids"]
                    active_var_keys = [
                        k for k in _MATRIX_DIM_ORDER
                        if (k == "tech_config_ids" and tech_is_varying)
                        or (k != "tech_config_ids" and m_state["modes"][k] == "var")
                    ]
                    const_keys = [k for k in other_dims if m_state["modes"][k] == "const"]
                    if not active_var_keys:
                        active_var_keys = ["application_id", "tech_config_ids"]

                    # Compact Shared Constants Pill Bar
                    with ui.column().classes("w-full ll-surface-inset ll-border p-2 gap-1 shrink-0").style("border-radius: 2px;"):
                        ui.label("Shared Constants").classes("ll-facet-label")
                        with ui.row().classes("w-full gap-1 flex-wrap"):
                            # Reflect pinned/constant tech stack cleanly in the Shared Constants pill bar
                            if not tech_is_varying and composed_stacks:
                                ui.label(
                                    f"Pipeline Tech Stack: {format_tech_stack_label(composed_stacks[0], rd)}"
                                ).classes("ll-tag ll-badge-warn" if m_state["pinned_tech_ids"] else "ll-tag ll-tag-neutral")
                            elif tech_is_varying and m_state["pinned_tech_ids"]:
                                ui.label(
                                    f"Pinned Tech: {format_tech_stack_label(m_state['pinned_tech_ids'], rd)}"
                                ).classes("ll-tag ll-badge-warn")

                            for ck in const_keys:
                                cv = m_state["const_vals"].get(ck)
                                if cv is None and ck in ("system_profile_id", "operating_system_id", "peripheral_id", "tested_v_sync_provider"):
                                    continue
                                spec = CASE_FIELD_BY_KEY[ck]
                                fmt_v = spec.formatter(cv, rd) if spec.formatter else str(cv)
                                ui.label(f"{spec.label}: {fmt_v}").classes("ll-tag ll-tag-neutral")

                    new_rows = [r for r in rows if not r["exists"]]
                    exist_rows = [r for r in rows if r["exists"]]
                    selected_rows = [r for r in new_rows if r["signature"] not in m_state["unchecked_sigs"]]

                    with ui.row().classes("w-full items-center justify-between gap-2 shrink-0 flex-wrap"):
                        with ui.row().classes("items-center gap-2"):
                            ui.label(f"Generated Plan ({len(rows)})").classes("ll-section-label")
                            ui.label(f"{len(new_rows)} New").classes("ll-badge ll-badge-ok ll-num")
                            if exist_rows:
                                ui.label(f"{len(exist_rows)} Already Exists").classes("ll-badge ll-badge-neutral ll-num")
                        with ui.row().classes("items-center gap-1"):
                            ui.button(
                                "Select All New",
                                color=None,
                                on_click=lambda: (m_state["unchecked_sigs"].clear(), right_pane.refresh()),
                            ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.6875rem] px-2")
                            ui.button(
                                "Clear",
                                color=None,
                                on_click=lambda: (
                                    m_state["unchecked_sigs"].update(r["signature"] for r in new_rows),
                                    right_pane.refresh(),
                                ),
                            ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.6875rem] px-2")

                    # Preview Table
                    with ui.element("div").classes("w-full flex-1 min-h-0 ll-panel overflow-auto"):
                        if not rows:
                            ui.label("Select at least one value on every Variation Axis to preview permutations.").classes(
                                "text-xs ll-text-subtle p-4"
                            )
                        else:
                            with ui.row().classes("w-full ll-table-head px-2.5 py-1.5 items-center flex-nowrap gap-2 sticky top-0 z-10"):
                                ui.label("").classes("w-7 shrink-0")
                                for vk in active_var_keys:
                                    ui.label(CASE_FIELD_BY_KEY[vk].label).classes("flex-1 min-w-[6rem]")
                                ui.label("Status").classes("w-24 text-right shrink-0")

                            for r in rows:
                                sig = r["signature"]
                                is_ex = bool(r["exists"])
                                is_chk = (not is_ex) and (sig not in m_state["unchecked_sigs"])

                                def _toggle_row(checked: bool, s: tuple[Any, ...] = sig) -> None:
                                    if checked:
                                        m_state["unchecked_sigs"].discard(s)
                                    else:
                                        m_state["unchecked_sigs"].add(s)
                                    right_pane.refresh()

                                row_cls = "w-full ll-flat-row items-center px-2.5 py-1.5 flex-nowrap gap-2 text-xs"
                                if is_ex:
                                    row_cls += " opacity-50"
                                with ui.row().classes(row_cls):
                                    chk = ui.checkbox(
                                        value=is_chk,
                                        on_change=lambda e, fn=_toggle_row: fn(bool(e.value)),
                                    ).props("dense").classes("w-7 shrink-0")
                                    if is_ex:
                                        chk.disable()

                                    for vk in active_var_keys:
                                        ui.label(_format_cell(vk, r)).classes("flex-1 min-w-[6rem] truncate ll-text")

                                    with ui.row().classes("w-24 justify-end shrink-0"):
                                        if is_ex:
                                            ui.label("Already Exists").classes("ll-badge ll-badge-neutral")
                                        else:
                                            ui.label("New").classes("ll-badge ll-badge-ok")

                    # Action Footer
                    def _create_all() -> None:
                        if not selected_rows:
                            return
                        try:
                            res = services.create_planned_cases_batch(int(project_id), selected_rows)
                            msg = f"Created {res['created_count']} planned test case(s)"
                            if res["skipped_existing"]:
                                msg += f" ({res['skipped_existing']} duplicate(s) skipped)"
                            ui.notify(msg, type="positive")
                            dlg.close()
                            on_created()
                        except Exception as exc:
                            ui.notify(f"Failed creating planned cases: {exc}", type="negative")

                    with ui.row().classes("w-full justify-end items-center gap-2 pt-2 ll-divider-t shrink-0"):
                        ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
                        create_btn = ui.button(
                            f"Create {len(selected_rows)} Planned Case{'s' if len(selected_rows) != 1 else ''}",
                            icon="add_task",
                            on_click=_create_all,
                        ).props("dense no-caps").classes("ll-btn-primary px-3.5")
                        if not selected_rows:
                            create_btn.disable()

                right_pane()

    dlg.open()
