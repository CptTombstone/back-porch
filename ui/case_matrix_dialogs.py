from __future__ import annotations

import json
from typing import Any, Callable

from nicegui import run, ui

from analysis.case_matrix import (
    CAP_PROVIDER_OPTIONS,
    CASE_STATUS_LABELS,
    CASE_STATUSES,
    FACET_NONE_TOKEN,
    INPUT_STIMULI,
    MIXED_SENTINEL,
    SCENE_LOAD_PROFILES,
    TECH_MODES,
    VSYNC_CONDITIONS,
    VSYNC_PROVIDERS,
    build_bulk_patch,
    build_tech_config_tree,
    collect_branch_leaf_ids,
    extract_scoped_facets,
    facet_group_label,
    filter_configs_by_facets,
    filter_tech_config_tree,
    format_extra_facet_chip_label,
    format_tech_stack_label,
    normalize_cap_pair,
    normalize_resolution,
    summarize_group_fields,
)
from analysis.environment import format_system_profile_label
from analysis.invariants import format_app_setting_entry
from analysis.settings import (
    INSTRUCTION_SUGGESTIONS,
    MODEL_VARIANT_SUGGESTIONS,
    SCALING_MODE_OPTIONS,
    default_render_scale_for_mode,
    format_model_preset,
    is_reconstruction_tech,
    model_preset_suggestions_for_tech,
    suggest_model_variant_for_preset,
)
from capture.hw_snapshot import (
    COMPONENT_DOMAIN_LABELS,
    format_component_profile_badge,
    resolve_effective_profiles,
)
import services
from ui.colors import VENDOR_COLORS, vendor_family_for_tech
from ui.helpers import (
    app_option,
    build_hardware_option_maps,
    current_client,
    is_warp_tech,
    layer_rank,
    parse_extra,
    parse_json_object_input,
    safe_notify,
    segmented_toggle,
)
from ui.refs_dialog import open_component_profile_dialog, open_preset_editor_dialog


_TECH_MODES: list[str] = list(TECH_MODES)
_KEEP_TOKEN = "__LL_KEEP_MIXED__"
_NONE_TOKEN = "__LL_NONE__"


def _parse_json_obj(raw: str, label: str) -> tuple[bool, dict[str, Any] | None]:
    return parse_json_object_input(raw, label)


def _presets_by_app_map(ref_data: dict[str, Any]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for p in ref_data.get("application_presets") or []:
        out.setdefault(int(p["application_id"]), []).append(int(p["id"]))
    return out


def _versions_by_app_map(ref_data: dict[str, Any]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for v in ref_data.get("application_versions") or []:
        out.setdefault(int(v["application_id"]), []).append(int(v["id"]))
    return out


def _scenes_by_app_map(ref_data: dict[str, Any]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for sc in ref_data.get("application_scenes") or []:
        out.setdefault(int(sc["application_id"]), []).append(int(sc["id"]))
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
    get_extra_filters: Callable[[], dict[str, set[str]]] | None = None,
    get_configured_branch_keys: Callable[[], set[str]] | None = None,
    get_active_axis_label: Callable[[], str | None] | None = None,
    get_other_axis_badges: Callable[[int], list[tuple[str, int]]] | None = None,
    get_branch_other_axis_badges: Callable[[list[int]], list[tuple[str, int]]] | None = None,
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
    get_unsupported_toggle: Callable[[], tuple[int, bool]] | None = None,
    on_toggle_show_unsupported: Callable[[], None] | None = None,
) -> Callable[[], None]:
    """
    Reusable searchable collapsible tree browser for pipeline_tech_configs:
      Vendor -> Technology -> [App Version] -> [Model Version] -> Leaf
    Includes procedural scoped facet chips (multiplier, preset, mode, extra_params) and
    branch-level 'Configure' + '+ Vary (N)' controls.
    Returns a refresh callable that updates facet chips and tree rows without losing search input focus.
    """
    fallback_filters: dict[str, set[str]] = extra_filters if extra_filters is not None else {}
    fallback_scoped: set[str] = configured_branch_keys if configured_branch_keys is not None else set()

    def _cur_filters() -> dict[str, set[str]]:
        return get_extra_filters() if get_extra_filters is not None else fallback_filters

    def _cur_scoped() -> set[str]:
        return get_configured_branch_keys() if get_configured_branch_keys is not None else fallback_scoped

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
        active_filters = _cur_filters()
        scoped_keys = _cur_scoped()
        axis_lbl = get_active_axis_label() if get_active_axis_label is not None else None
        all_cfgs = get_tech_configs()
        raw_tree = build_tech_config_tree(all_cfgs)
        scoped_ids = _collect_scoped_leaf_ids(raw_tree, scoped_keys)
        is_scoped = bool(scoped_keys) and bool(scoped_ids)

        grouped_facets = extract_scoped_facets(all_cfgs, scoped_ids if is_scoped else None)
        has_any_active = any(bool(vs) for vs in active_filters.values())
        unsup_cnt, show_unsup = (
            get_unsupported_toggle() if get_unsupported_toggle is not None else (0, False)
        )

        if not is_scoped and not grouped_facets and unsup_cnt <= 0:
            return

        def _toggle_facet(fkey: str, fval: str) -> None:
            cur_f = _cur_filters()
            bucket = cur_f.setdefault(fkey, set())
            if fval in bucket:
                bucket.discard(fval)
                if not bucket:
                    cur_f.pop(fkey, None)
            else:
                bucket.add(fval)
            if on_facets_changed is not None:
                on_facets_changed()
            else:
                facet_bar.refresh()
                tree_list.refresh()

        def _clear_facets() -> None:
            _cur_filters().clear()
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
                scope_prefix = f"Configured ({axis_lbl})" if axis_lbl else "Configured"
                with ui.row().classes(
                    "w-full items-center justify-between gap-1.5 ll-callout ll-callout-ok py-1 px-2 flex-wrap"
                ):
                    ui.label(
                        f"{scope_prefix}: {n_br} branch{'es' if n_br != 1 else ''} · {matched_cnt} matching"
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

            if grouped_facets or unsup_cnt > 0:
                with ui.row().classes("w-full items-center gap-x-2.5 gap-y-1 flex-wrap"):
                    if unsup_cnt > 0 and on_toggle_show_unsupported is not None:
                        pill_lbl = (
                            f"Showing unsupported ({unsup_cnt})"
                            if show_unsup
                            else f"Show unsupported ({unsup_cnt})"
                        )
                        ui.button(
                            pill_lbl,
                            icon="visibility" if show_unsup else "visibility_off",
                            color=None,
                            on_click=on_toggle_show_unsupported,
                        ).props("flat dense no-caps").classes(
                            "ll-chip-on" if show_unsup else "ll-chip-off"
                        ).tooltip(
                            "Toggle visibility of IN_GAME tech configs outside this application's compatibility profile (does not modify saved compatibility)"
                        )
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
        active_filters = _cur_filters()
        scoped_keys = _cur_scoped()
        axis_lbl = get_active_axis_label() if get_active_axis_label is not None else None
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
                    other_badges = get_other_axis_badges(cid) if get_other_axis_badges is not None else []
                    with ui.element("div").classes("ll-tech-leaf"):
                        with ui.row().classes("items-center gap-1.5 min-w-0 flex-1 flex-wrap"):
                            ui.label(node["short_label"]).classes("text-xs font-semibold ll-text ll-num shrink-0")
                            if node.get("extra_summary"):
                                ui.label(node["extra_summary"]).classes("ll-tag ll-tag-neutral ll-tag-mono")
                        with ui.row().classes("items-center gap-1 shrink-0 flex-nowrap"):
                            if mode == "composable":
                                for ax_tag, ax_idx in other_badges:
                                    ui.label(ax_tag).classes(
                                        f"ll-badge ll-axis-badge-{ax_idx % 3} ll-num"
                                    ).tooltip(f"Selected in Axis {ax_idx + 1}")
                                is_pin = cid in pinned_set
                                is_var = cid in varied_set
                                vary_tip = (
                                    f"Sweep in {axis_lbl}" if axis_lbl else "Sweep as a variable option across generated cases"
                                )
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
                                ).tooltip(vary_tip)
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
                            branch_other_badges = (
                                get_branch_other_axis_badges(branch_ids)
                                if get_branch_other_axis_badges is not None
                                else []
                            )
                            for ax_tag, ax_idx in branch_other_badges:
                                ui.label(ax_tag).classes(
                                    f"ll-badge ll-axis-badge-{ax_idx % 3} ll-num"
                                ).tooltip(f"Contains configs selected in Axis {ax_idx + 1}")
                            if kind in ("tech", "app_version", "model_version") and branch_ids:
                                target_name = axis_lbl or "Varying"
                                with ui.row().classes("items-center gap-1 shrink-0 flex-nowrap").on("click.stop", lambda: None):
                                    if on_toggle_configure is not None:
                                        ui.button(
                                            "Configure",
                                            color=None,
                                            on_click=lambda k=n_key: on_toggle_configure(k),
                                        ).props("flat dense no-caps").classes(
                                            "ll-btn-scope-on" if is_configured else "ll-btn-scope-off"
                                        ).tooltip(
                                            f"Remove this branch from {target_name} scoped facet configuration"
                                            if is_configured
                                            else f"Add this branch to {target_name} scoped facet configuration (live-filters matching leaves)"
                                        )
                                    if on_toggle_branch_vary is not None:
                                        btn_lbl = f"− Remove ({len(branch_ids)})" if all_branch_varied else f"+ Vary ({len(branch_ids)})"
                                        btn_cls = "ll-btn-vary-on" if all_branch_varied else "ll-btn-vary-off"
                                        tip_txt = (
                                            f"Remove all {len(branch_ids)} visible config(s) under this branch from {target_name}"
                                            if all_branch_varied
                                            else f"Add all {len(branch_ids)} visible config(s) under this branch to {target_name}"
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
    """Open the zero-JSON form-driven preset editor inline from Bulk Edit or Matrix Planner."""
    apps = ref_data.get("applications") or []
    if not apps:
        ui.notify("Create at least one Application in '5. Library & DB' first.", type="warning")
        return
    valid_ids = {int(a["id"]) for a in apps}
    init_app = int(default_app_id) if (default_app_id is not None and int(default_app_id) in valid_ids) else int(apps[0]["id"])
    open_preset_editor_dialog(init_app, allow_app_switch=True, on_saved=on_created)


def open_inline_new_version_dialog(
    ref_data: dict[str, list[dict[str, Any]]],
    *,
    default_app_id: int | None = None,
    on_created: Callable[[int, int], None],
) -> None:
    """Compact inline modal to create an application_version row directly from Matrix Planner."""
    apps = ref_data.get("applications") or []
    if not apps:
        ui.notify("Create at least one Application in '5. Library & DB' first.", type="warning")
        return
    app_opts = {int(a["id"]): app_option(a) for a in apps}
    init_app = default_app_id if default_app_id in app_opts else next(iter(app_opts))

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-3").style("width: 30rem; max-width: 92vw;"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label("New Application Version").classes("text-sm font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        app_sel = ui.select(app_opts, value=init_app, label="Application *").props("dense outlined").classes("w-full")
        ver_in = ui.input("Version Label *", placeholder="e.g. 2.5.1").props("dense outlined").classes("w-full")
        notes_in = ui.input("Release Notes (optional)").props("dense outlined").classes("w-full")

        def save() -> None:
            v_lbl = (ver_in.value or "").strip()
            if not v_lbl or not app_sel.value:
                ui.notify("Application and Version Label are required.", type="warning")
                return
            try:
                aid = int(app_sel.value)
                new_id = services.save_application_version(
                    {
                        "application_id": aid,
                        "version_label": v_lbl,
                        "release_notes": (notes_in.value or "").strip() or None,
                    }
                )
                ui.notify(f"Created Version v{v_lbl}", type="positive")
                dlg.close()
                on_created(int(new_id), aid)
            except Exception as exc:
                ui.notify(f"Failed creating version: {exc}", type="negative")

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button("Create Version", on_click=save).props("dense no-caps").classes("ll-btn-primary px-3.5")

    dlg.open()


def open_inline_new_scene_dialog(
    ref_data: dict[str, list[dict[str, Any]]],
    *,
    default_app_id: int | None = None,
    editing_scene: dict[str, Any] | None = None,
    on_created: Callable[[int, int], None],
) -> None:
    """Compact flat modal to create or edit an application_scene row inline."""
    apps = ref_data.get("applications") or []
    if not apps:
        ui.notify("Create at least one Application in '5. Library & DB' first.", type="warning")
        return
    app_opts = {int(a["id"]): app_option(a) for a in apps}
    is_edit = editing_scene is not None
    init_app = (
        int(editing_scene["application_id"])
        if is_edit and editing_scene.get("application_id") in app_opts
        else (default_app_id if default_app_id in app_opts else next(iter(app_opts)))
    )
    init_name = str((editing_scene or {}).get("name") or "")
    init_profile = str((editing_scene or {}).get("load_profile") or "").strip() or None
    init_notes = str((editing_scene or {}).get("route_notes") or "")
    profile_opts = list(SCENE_LOAD_PROFILES)
    if init_profile and init_profile not in profile_opts:
        profile_opts.append(init_profile)

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-3").style("width: 32rem; max-width: 92vw;"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label(
                f"Edit Benchmark Scene #{editing_scene['id']}" if is_edit else "New Benchmark Scene"
            ).classes("text-sm font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        app_sel = ui.select(app_opts, value=init_app, label="Application *").props("dense outlined").classes("w-full")
        if is_edit:
            app_sel.disable()
        name_in = ui.input(
            "Scene Name *",
            value=init_name,
            placeholder="e.g. Lorville, Deep Space, Rostok, Built-in Benchmark",
        ).props("dense outlined").classes("w-full")
        profile_in = ui.select(
            profile_opts,
            value=init_profile,
            label="Load Profile (optional)",
            with_input=True,
            new_value_mode="add-unique",
        ).props("dense outlined clearable").classes("w-full")
        notes_in = ui.textarea(
            "Route / Save Notes (optional)",
            value=init_notes,
            placeholder="Reproducible walk/fly path, savegame slot, weather, or camera position",
        ).props("dense outlined rows=3").classes("w-full")

        def save() -> None:
            sc_name = (name_in.value or "").strip()
            if not sc_name or not app_sel.value:
                ui.notify("Application and Scene Name are required.", type="warning")
                return
            lp_val = str(profile_in.value or "").strip() or None
            rn_val = (notes_in.value or "").strip() or None
            try:
                aid = int(app_sel.value)
                if is_edit:
                    saved_id = services.update_application_scene(
                        int(editing_scene["id"]),
                        name=sc_name,
                        load_profile=lp_val,
                        route_notes=rn_val,
                    )
                    ui.notify(f"Updated scene '{sc_name}'", type="positive")
                else:
                    saved_id = services.create_application_scene(
                        aid,
                        name=sc_name,
                        load_profile=lp_val,
                        route_notes=rn_val,
                    )
                    ui.notify(f"Created scene '{sc_name}'", type="positive")
                dlg.close()
                on_created(int(saved_id), aid)
            except Exception as exc:
                ui.notify(f"Failed saving scene: {exc}", type="negative")

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button("Save Changes" if is_edit else "Create Scene", on_click=save).props("dense no-caps").classes(
                "ll-btn-primary px-3.5"
            )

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
    init_tech = tech_by_id[default_tech]
    init_is_recon = is_reconstruction_tech(init_tech)
    recon_modes = ["ON", "OFF"]

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-3").style("width: 48rem; max-width: 94vw;"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label("New Pipeline Tech Config").classes("text-sm font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        with ui.grid(columns=4).classes("w-full gap-2.5"):
            tech_sel = ui.select(tech_opts, value=default_tech, label="Technology *").props("dense outlined").classes("col-span-2")
            mode_sel = ui.select(recon_modes if init_is_recon else _TECH_MODES, value="ON" if init_is_recon else "FIXED", label="Mode").props("dense outlined")
            model_ver = ui.input("Model Version", placeholder="e.g. 310.9.16.0 / 4.0.2").props("dense outlined")

            app_ver = ui.input("App / Mod Version (optional)", placeholder="e.g. OptiScaler / 3.3.0").props("dense outlined")
            preset_in = ui.input("Quality Preset", placeholder="e.g. Performance").props("dense outlined")
            fg_preset_sel = ui.select(
                list(model_preset_suggestions_for_tech(init_tech.get("name"))),
                value=None,
                label="Model Preset",
                with_input=True,
                new_value_mode="add-unique",
            ).props("dense outlined clearable")
            mult_in = ui.number("Multiplier", min=0.5, step=0.5, placeholder="e.g. 2 or 4").props("dense outlined")
            target_in = ui.number("Target FPS", min=1, placeholder="e.g. 144").props("dense outlined")

        with ui.grid(columns=5).classes("w-full gap-2.5 ll-callout ll-callout-ok p-2.5") as recon_box:
            recon_scaling_sel = ui.select(
                list(SCALING_MODE_OPTIONS),
                value="Quality",
                label="Scaling Mode",
                with_input=True,
                new_value_mode="add-unique",
            ).props("dense outlined clearable")
            recon_scale_in = ui.number("Render Scale (%)", value=67, min=10, max=200, step=1, placeholder="e.g. 67").props("dense outlined").classes("ll-num")
            recon_preset_sel = ui.select(
                list(model_preset_suggestions_for_tech(init_tech.get("name"))),
                value=None,
                label="Model Preset",
                with_input=True,
                new_value_mode="add-unique",
            ).props("dense outlined clearable")
            recon_variant_sel = ui.select(
                list(MODEL_VARIANT_SUGGESTIONS),
                value=None,
                label="Model Arch",
                with_input=True,
                new_value_mode="add-unique",
            ).props("dense outlined clearable")
            recon_instr_sel = ui.select(
                list(INSTRUCTION_SUGGESTIONS),
                value=None,
                label="Instruction (optional)",
                with_input=True,
                new_value_mode="add-unique",
            ).props("dense outlined clearable")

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

        def _on_sm_chg(e: Any) -> None:
            sm_v = str(e.value or "").strip()
            if sm_v and sm_v.lower() != "custom":
                pct = default_render_scale_for_mode(sm_v)
                if pct is not None:
                    recon_scale_in.set_value(int(pct) if pct.is_integer() else pct)

        def _on_rp_chg(e: Any) -> None:
            t = tech_by_id.get(int(tech_sel.value)) if tech_sel.value else {}
            sug = suggest_model_variant_for_preset((t or {}).get("name"), e.value)
            if sug:
                opts = list(recon_variant_sel.options or [])
                if sug not in opts:
                    opts.append(sug)
                    recon_variant_sel.options = opts
                    recon_variant_sel.update()
                recon_variant_sel.set_value(sug)

        recon_scaling_sel.on_value_change(_on_sm_chg)
        recon_preset_sel.on_value_change(_on_rp_chg)

        def sync_vis(*, tech_changed: bool = False) -> None:
            t = tech_by_id.get(int(tech_sel.value)) if tech_sel.value else {}
            is_recon = is_reconstruction_tech(t)
            t_up = str((t or {}).get("name") or "").upper()
            is_dlss_fg = bool((t or {}).get("generates_frames")) and "DLSS" in t_up

            if tech_changed:
                mode_sel.options = recon_modes if is_recon else _TECH_MODES
                if is_recon and mode_sel.value not in recon_modes:
                    mode_sel.value = "ON"
                elif not is_recon and mode_sel.value == "OFF":
                    mode_sel.value = "FIXED" if (t or {}).get("generates_frames") else "ON"
                mode_sel.update()
                sugg_p = list(model_preset_suggestions_for_tech((t or {}).get("name")))
                recon_preset_sel.options = sugg_p
                recon_preset_sel.update()
                fg_preset_sel.options = sugg_p
                fg_preset_sel.update()

            recon_box.set_visibility(is_recon)
            preset_in.set_visibility((not is_recon) and (not is_dlss_fg))
            fg_preset_sel.set_visibility(is_dlss_fg)
            mult_in.set_visibility((not is_recon) and mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES"))
            target_in.set_visibility((not is_recon) and mode_sel.value == "ADAPTIVE")
            lsfg_box.set_visibility(t_up == "LSFG")
            r2_box.set_visibility(is_warp_tech(t))

        tech_sel.on_value_change(lambda _: sync_vis(tech_changed=True))
        mode_sel.on_value_change(lambda _: sync_vis(tech_changed=False))
        sync_vis(tech_changed=False)

        def save() -> None:
            if not tech_sel.value:
                ui.notify("Select a technology.", type="warning")
                return
            t = tech_by_id.get(int(tech_sel.value)) or {}
            is_recon = is_reconstruction_tech(t)
            t_up = str(t.get("name") or "").upper()
            is_dlss_fg = bool(t.get("generates_frames")) and "DLSS" in t_up

            if not is_recon and mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES") and mult_in.value is not None and float(mult_in.value) <= 0:
                ui.notify("Multiplier must be positive.", type="warning")
                return
            if not is_recon and mode_sel.value == "ADAPTIVE" and target_in.value is not None and float(target_in.value) <= 0:
                ui.notify("Target FPS must be positive.", type="warning")
                return
            ok, parsed_c = _parse_json_obj(custom_extra_in.value or "", "Additional Extra Params")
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
            elif is_warp_tech(t):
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
                qp_val = (preset_in.value or "").strip() or None

            payload = {
                "technology_id": int(tech_sel.value),
                "app_version": (app_ver.value or "").strip() or None,
                "model_version": (model_ver.value or "").strip() or None,
                "quality_preset": qp_val,
                "scaling_mode": sm_val,
                "render_scale_pct": rs_val,
                "model_preset": mp_val,
                "model_variant": mv_val,
                "instruction": ins_val,
                "mode": mode_sel.value,
                "multiplier": float(mult_in.value) if ((not is_recon) and mode_sel.value in ("FIXED", "WARP_EXTRA_FRAMES") and mult_in.value is not None) else None,
                "target_fps": int(target_in.value) if ((not is_recon) and mode_sel.value == "ADAPTIVE" and target_in.value is not None) else None,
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


def _bulk_select_opts(
    raw_pairs: list[tuple[Any, str]],
    *,
    allow_mixed: bool,
    allow_none: bool = False,
    none_label: str = "None",
) -> dict[Any, str]:
    opts: dict[Any, str] = {}
    if allow_mixed:
        opts[_KEEP_TOKEN] = "(Mixed — keep existing)"
    if allow_none:
        opts[_NONE_TOKEN] = none_label
    for k, lbl in raw_pairs:
        if k is None:
            continue
        opts[k] = lbl
    return opts


def _to_bulk_sel(val: Any) -> Any:
    if val is MIXED_SENTINEL:
        return _KEEP_TOKEN
    if val is None:
        return _NONE_TOKEN
    return val


def _from_bulk_sel(val: Any) -> Any:
    if val == _KEEP_TOKEN:
        return MIXED_SENTINEL
    if val == _NONE_TOKEN:
        return None
    return val


def _safe_bulk_sel_val(opts: dict[Any, str], raw_val: Any) -> Any:
    sel_val = _to_bulk_sel(raw_val)
    if sel_val in opts:
        return sel_val
    if _NONE_TOKEN in opts:
        return _NONE_TOKEN
    if _KEEP_TOKEN in opts:
        return _KEEP_TOKEN
    return next(iter(opts)) if opts else None


def build_bulk_edit_select_options(
    initial_summary: dict[str, Any],
    edited: dict[str, Any],
    ref_data: dict[str, Any],
) -> dict[str, tuple[dict[Any, str], Any]]:
    """Build validated `(options, value)` pairs for every select in Bulk Edit Group."""
    rd = ref_data or {}
    cur_app = edited.get("application_id")

    app_opts = _bulk_select_opts(
        [(int(a["id"]), app_option(a)) for a in (rd.get("applications") or [])],
        allow_mixed=(initial_summary.get("application_id") is MIXED_SENTINEL),
    )

    if cur_app is MIXED_SENTINEL or cur_app is None:
        version_opts: dict[Any, str] = {
            _KEEP_TOKEN: "(Mixed — select an Application first)",
            _NONE_TOKEN: "None (Clear Version)",
        }
    else:
        app_versions = [
            av for av in (rd.get("application_versions") or []) if int(av["application_id"]) == int(cur_app)
        ]
        version_opts = _bulk_select_opts(
            [(int(av["id"]), f"v{av['version_label']}") for av in app_versions],
            allow_mixed=(
                initial_summary.get("application_version_id") is MIXED_SENTINEL
                and cur_app == initial_summary.get("application_id")
            ),
            allow_none=True,
            none_label="None (No Version)",
        )

    if cur_app is MIXED_SENTINEL or cur_app is None:
        preset_opts: dict[Any, str] = {
            _KEEP_TOKEN: "(Mixed — select an Application first)",
            _NONE_TOKEN: "None (Clear Preset)",
        }
    else:
        app_presets = [p for p in (rd.get("application_presets") or []) if int(p["application_id"]) == int(cur_app)]
        preset_opts = _bulk_select_opts(
            [(int(pr["id"]), str(pr["name"])) for pr in app_presets],
            allow_mixed=(
                initial_summary.get("application_preset_id") is MIXED_SENTINEL
                and cur_app == initial_summary.get("application_id")
            ),
            allow_none=True,
            none_label="None (No Preset)",
        )

    if cur_app is MIXED_SENTINEL or cur_app is None:
        scene_opts: dict[Any, str] = {
            _KEEP_TOKEN: "(Mixed — select an Application first)",
            _NONE_TOKEN: "None (Clear Scene)",
        }
    else:
        app_scenes = [sc for sc in (rd.get("application_scenes") or []) if int(sc["application_id"]) == int(cur_app)]
        scene_opts = _bulk_select_opts(
            [
                (
                    int(sc["id"]),
                    f"{sc['name']} ({str(sc.get('load_profile') or '').strip()})"
                    if str(sc.get("load_profile") or "").strip()
                    else str(sc["name"]),
                )
                for sc in app_scenes
            ],
            allow_mixed=(
                initial_summary.get("scene_id") is MIXED_SENTINEL
                and cur_app == initial_summary.get("application_id")
            ),
            allow_none=True,
            none_label="None (No Scene)",
        )

    hw_maps = build_hardware_option_maps(rd)
    disp_opts = _bulk_select_opts(
        hw_maps["displays"],
        allow_mixed=(initial_summary.get("display_id") is MIXED_SENTINEL),
    )
    sys_opts = _bulk_select_opts(
        hw_maps["systems"],
        allow_mixed=(initial_summary.get("system_profile_id") is MIXED_SENTINEL),
        allow_none=True,
    )
    all_cp = rd.get("component_profiles") or []
    cp_opts_by_key: dict[str, dict[Any, str]] = {}
    for fk, dom in (
        ("mb_profile_id", "motherboard"),
        ("ram_profile_id", "ram"),
        ("cpu_profile_id", "cpu"),
        ("gpu_profile_id", "gpu"),
    ):
        cp_opts_by_key[fk] = _bulk_select_opts(
            [
                (int(p["id"]), format_component_profile_badge(p, domain=dom) or f"Profile #{p['id']}")
                for p in all_cp
                if str(p.get("domain") or "").lower() == dom
            ],
            allow_mixed=(initial_summary.get(fk) is MIXED_SENTINEL),
            allow_none=True,
            none_label="Untracked (None)",
        )
    os_opts = _bulk_select_opts(
        hw_maps["os"],
        allow_mixed=(initial_summary.get("operating_system_id") is MIXED_SENTINEL),
        allow_none=True,
    )
    periph_opts = _bulk_select_opts(
        hw_maps["peripherals"],
        allow_mixed=(initial_summary.get("peripheral_id") is MIXED_SENTINEL),
        allow_none=True,
    )
    vsync_opts = _bulk_select_opts(
        [(v, v) for v in VSYNC_CONDITIONS],
        allow_mixed=(initial_summary.get("tested_v_sync_condition") is MIXED_SENTINEL),
    )
    vsync_prov_opts = _bulk_select_opts(
        [(v, v) for v in VSYNC_PROVIDERS if v is not None],
        allow_mixed=(initial_summary.get("tested_v_sync_provider") is MIXED_SENTINEL),
        allow_none=True,
    )
    vrr_opts = _bulk_select_opts(
        [(True, "ON"), (False, "OFF")],
        allow_mixed=(initial_summary.get("tested_vrr_condition") is MIXED_SENTINEL),
    )
    stim_opts = _bulk_select_opts(
        [(s, s) for s in INPUT_STIMULI],
        allow_mixed=(initial_summary.get("input_stimulus") is MIXED_SENTINEL),
        allow_none=True,
        none_label="None (Not Applicable)",
    )
    status_opts = _bulk_select_opts(
        [(s, CASE_STATUS_LABELS.get(s, s)) for s in CASE_STATUSES],
        allow_mixed=(initial_summary.get("status") is MIXED_SENTINEL),
    )

    pairs: dict[str, dict[Any, str]] = {
        "application_id": app_opts,
        "application_version_id": version_opts,
        "application_preset_id": preset_opts,
        "scene_id": scene_opts,
        "display_id": disp_opts,
        "system_profile_id": sys_opts,
        "mb_profile_id": cp_opts_by_key["mb_profile_id"],
        "ram_profile_id": cp_opts_by_key["ram_profile_id"],
        "cpu_profile_id": cp_opts_by_key["cpu_profile_id"],
        "gpu_profile_id": cp_opts_by_key["gpu_profile_id"],
        "operating_system_id": os_opts,
        "peripheral_id": periph_opts,
        "tested_v_sync_condition": vsync_opts,
        "tested_v_sync_provider": vsync_prov_opts,
        "tested_vrr_condition": vrr_opts,
        "input_stimulus": stim_opts,
        "status": status_opts,
    }
    return {k: (opts, _safe_bulk_sel_val(opts, edited.get(k))) for k, opts in pairs.items()}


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
            ver_by_id = {int(v["id"]): v for v in (rd.get("application_versions") or [])}
            preset_by_id = {int(p["id"]): p for p in (rd.get("application_presets") or [])}
            scene_by_id = {int(sc["id"]): sc for sc in (rd.get("application_scenes") or [])}
            tech_by_id = {int(c["id"]): c for c in (rd.get("pipeline_tech_configs") or [])}

            _from_sel = _from_bulk_sel
            cur_app = ed["application_id"]
            sel_specs = build_bulk_edit_select_options(initial_summary, ed, rd)
            app_opts, app_sel_val = sel_specs["application_id"]
            ver_opts, ver_sel_val = sel_specs["application_version_id"]
            preset_opts, p_sel_val = sel_specs["application_preset_id"]
            scene_opts, sc_sel_val = sel_specs["scene_id"]
            disp_opts, disp_sel_val = sel_specs["display_id"]
            sys_opts, sys_sel_val = sel_specs["system_profile_id"]
            mb_opts, mb_sel_val = sel_specs["mb_profile_id"]
            ram_opts, ram_sel_val = sel_specs["ram_profile_id"]
            cpu_opts, cpu_sel_val = sel_specs["cpu_profile_id"]
            gpu_opts, gpu_sel_val = sel_specs["gpu_profile_id"]
            os_opts, os_sel_val = sel_specs["operating_system_id"]
            periph_opts, periph_sel_val = sel_specs["peripheral_id"]
            vsync_opts, vsync_sel_val = sel_specs["tested_v_sync_condition"]
            vsync_prov_opts, vsync_prov_sel_val = sel_specs["tested_v_sync_provider"]
            vrr_opts, vrr_sel_val = sel_specs["tested_vrr_condition"]
            stim_opts, stim_sel_val = sel_specs["input_stimulus"]
            status_opts, status_sel_val = sel_specs["status"]

            with ui.column().classes("w-full overflow-y-auto max-h-[62vh] pr-2 gap-3"):
                with ui.grid(columns=2).classes("w-full gap-2.5"):
                    def on_app_chg(e: Any) -> None:
                        new_app = _from_sel(e.value)
                        ed["application_id"] = new_app
                        # Coupled reset: if app changed, ensure version, preset and scene stay relationally valid
                        if new_app is MIXED_SENTINEL:
                            ed["application_version_id"] = MIXED_SENTINEL
                            ed["application_preset_id"] = MIXED_SENTINEL
                            ed["scene_id"] = MIXED_SENTINEL
                        else:
                            cur_vid = ed.get("application_version_id")
                            if cur_vid not in (None, MIXED_SENTINEL):
                                vr = ver_by_id.get(int(cur_vid))
                                if not vr or int(vr["application_id"]) != int(new_app):
                                    ed["application_version_id"] = None
                            elif new_app != initial_summary.get("application_id"):
                                ed["application_version_id"] = None
                            cur_pid = ed.get("application_preset_id")
                            if cur_pid not in (None, MIXED_SENTINEL):
                                pr = preset_by_id.get(int(cur_pid))
                                if not pr or int(pr["application_id"]) != int(new_app):
                                    ed["application_preset_id"] = None
                            elif new_app != initial_summary.get("application_id"):
                                ed["application_preset_id"] = None
                            cur_sid = ed.get("scene_id")
                            if cur_sid not in (None, MIXED_SENTINEL):
                                sc = scene_by_id.get(int(cur_sid))
                                if not sc or int(sc["application_id"]) != int(new_app):
                                    ed["scene_id"] = None
                            elif new_app != initial_summary.get("application_id"):
                                ed["scene_id"] = None
                        form_body.refresh()
                        patch_footer.refresh()

                    ui.select(
                        app_opts,
                        value=app_sel_val,
                        label="Application",
                        on_change=on_app_chg,
                    ).props("dense outlined")

                    # Application Version (coupled with Application)
                    with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                        def on_ver_chg(e: Any) -> None:
                            ed["application_version_id"] = _from_sel(e.value)
                            patch_footer.refresh()

                        ui.select(
                            ver_opts,
                            value=ver_sel_val,
                            label="Application Version",
                            on_change=on_ver_chg,
                        ).props("dense outlined").classes("flex-1 min-w-0")

                        def _new_ver_cb(new_vid: int, app_id_int: int) -> None:
                            state["ref_data"] = services.get_reference_data()
                            if ed["application_id"] is MIXED_SENTINEL or int(ed["application_id"]) != app_id_int:
                                ed["application_id"] = app_id_int
                            ed["application_version_id"] = new_vid
                            form_body.refresh()
                            patch_footer.refresh()

                        ui.button(
                            "+ New",
                            color=None,
                            on_click=lambda: open_inline_new_version_dialog(
                                state["ref_data"],
                                default_app_id=int(cur_app) if cur_app not in (None, MIXED_SENTINEL) else None,
                                on_created=_new_ver_cb,
                            ),
                        ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2 shrink-0").tooltip(
                            "Create a new Application Version in SQLite"
                        )

                    with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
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

                    # Benchmark Scene (coupled with Application)
                    with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                        def on_scene_chg(e: Any) -> None:
                            ed["scene_id"] = _from_sel(e.value)
                            patch_footer.refresh()

                        ui.select(
                            scene_opts,
                            value=sc_sel_val,
                            label="Benchmark Scene",
                            on_change=on_scene_chg,
                        ).props("dense outlined").classes("flex-1 min-w-0")

                        def _new_scene_cb(new_sid: int, app_id_int: int) -> None:
                            state["ref_data"] = services.get_reference_data()
                            if ed["application_id"] is MIXED_SENTINEL or int(ed["application_id"]) != app_id_int:
                                ed["application_id"] = app_id_int
                            ed["scene_id"] = new_sid
                            form_body.refresh()
                            patch_footer.refresh()

                        ui.button(
                            "+ New",
                            color=None,
                            on_click=lambda: open_inline_new_scene_dialog(
                                state["ref_data"],
                                default_app_id=int(cur_app) if cur_app not in (None, MIXED_SENTINEL) else None,
                                on_created=_new_scene_cb,
                            ),
                        ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2 shrink-0").tooltip(
                            "Create a new Benchmark Scene for this Application"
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
                        value=disp_sel_val,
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
                        value=vsync_sel_val,
                        label="V-Sync Condition",
                        on_change=on_vsync_chg,
                    ).props("dense outlined")

                    vp_sel = ui.select(
                        vsync_prov_opts,
                        value=vsync_prov_sel_val,
                        label="V-Sync Provider",
                        on_change=lambda e: (ed.__setitem__("tested_v_sync_provider", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")
                    if ed["tested_v_sync_condition"] == "OFF":
                        vp_sel.disable()

                    # VRR & Status
                    ui.select(
                        vrr_opts,
                        value=vrr_sel_val,
                        label="VRR",
                        on_change=lambda e: (ed.__setitem__("tested_vrr_condition", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")
                    ui.select(
                        status_opts,
                        value=status_sel_val,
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
                                        state.__setitem__("cap_val", int(float(e.value)) if e.value not in (None, "") else None),
                                        patch_footer.refresh(),
                                    ),
                                ).props("dense outlined").classes("w-40 ll-num")
                                ui.select(
                                    CAP_PROVIDER_OPTIONS,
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
                                        state.__setitem__("res_w", int(float(e.value)) if e.value not in (None, "") else None),
                                        patch_footer.refresh(),
                                    ),
                                ).props("dense outlined").classes("flex-1 ll-num")
                                ui.number(
                                    "Res H",
                                    value=state["res_h"],
                                    min=1,
                                    placeholder="e.g. 2160",
                                    on_change=lambda e: (
                                        state.__setitem__("res_h", int(float(e.value)) if e.value not in (None, "") else None),
                                        patch_footer.refresh(),
                                    ),
                                ).props("dense outlined").classes("flex-1 ll-num")

                    # Input Stimulus & Action
                    ui.select(
                        stim_opts,
                        value=stim_sel_val,
                        label="Input Stimulus",
                        on_change=lambda e: (ed.__setitem__("input_stimulus", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")

                    def _on_action_change(e: Any) -> None:
                        val = (e.value or "").strip()
                        if not val and initial_summary["input_action"] is MIXED_SENTINEL:
                            state["action_keep"] = True
                            ed["input_action"] = MIXED_SENTINEL
                        else:
                            state["action_keep"] = False
                            ed["input_action"] = val or None
                        patch_footer.refresh()

                    ui.input(
                        "Input Action",
                        value="" if state["action_keep"] else (ed["input_action"] or ""),
                        placeholder="(Mixed — keep existing)" if state["action_keep"] else "e.g. Left Click / (L) Small Move",
                        on_change=_on_action_change,
                    ).props("dense outlined")

                    # System / OS / Peripheral
                    ui.select(
                        sys_opts,
                        value=sys_sel_val,
                        label="System Profile",
                        on_change=lambda e: (ed.__setitem__("system_profile_id", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")
                    ui.select(
                        os_opts,
                        value=os_sel_val,
                        label="Operating System",
                        on_change=lambda e: (ed.__setitem__("operating_system_id", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")
                    ui.select(
                        periph_opts,
                        value=periph_sel_val,
                        label="Peripheral",
                        on_change=lambda e: (ed.__setitem__("peripheral_id", _from_sel(e.value)), patch_footer.refresh()),
                    ).props("dense outlined")

                # 4-Domain Component Profiles (independent per-domain bulk patching)
                with ui.column().classes("w-full ll-surface-inset ll-border p-2.5 gap-2").style("border-radius: 2px;"):
                    ui.label("Component Profiles (Patch domains independently; Mixed domains stay untouched)").classes("ll-facet-label")
                    with ui.grid(columns=2).classes("w-full gap-2"):
                        for fk_cp, dom_cp, opts_cp, val_cp in (
                            ("mb_profile_id", "motherboard", mb_opts, mb_sel_val),
                            ("ram_profile_id", "ram", ram_opts, ram_sel_val),
                            ("cpu_profile_id", "cpu", cpu_opts, cpu_sel_val),
                            ("gpu_profile_id", "gpu", gpu_opts, gpu_sel_val),
                        ):
                            with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                                ui.select(
                                    opts_cp,
                                    value=val_cp,
                                    label=COMPONENT_DOMAIN_LABELS[dom_cp],
                                    on_change=lambda e, xk=fk_cp: (
                                        ed.__setitem__(xk, _from_sel(e.value)),
                                        form_body.refresh(),
                                        patch_footer.refresh(),
                                    ),
                                ).props("dense outlined").classes("flex-1 min-w-0")

                                def _make_bulk_cp_cb(xk: str = fk_cp) -> Callable[[int], None]:
                                    def _cb(new_pid: int) -> None:
                                        state["ref_data"] = services.get_reference_data()
                                        ed[xk] = int(new_pid)
                                        form_body.refresh()
                                        patch_footer.refresh()
                                    return _cb

                                ui.button(
                                    "+",
                                    color=None,
                                    on_click=lambda d_n=dom_cp, cb=_make_bulk_cp_cb(): open_component_profile_dialog(
                                        state["ref_data"], domain=d_n, on_saved=cb
                                    ),
                                ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2 shrink-0").tooltip(
                                    f"Create new {COMPONENT_DOMAIN_LABELS[dom_cp]} Profile"
                                )
                    cp_by_id = {int(p["id"]): p for p in (rd.get("component_profiles") or [])}
                    preview_linked = {
                        dom_cp: cp_by_id[int(ed[fk_cp])]
                        for fk_cp, dom_cp in (
                            ("mb_profile_id", "motherboard"),
                            ("ram_profile_id", "ram"),
                            ("cpu_profile_id", "cpu"),
                            ("gpu_profile_id", "gpu"),
                        )
                        if ed.get(fk_cp) not in (None, MIXED_SENTINEL) and int(ed[fk_cp]) in cp_by_id
                    }
                    bulk_inters = resolve_effective_profiles(preview_linked).get("interactions") or []
                    if bulk_inters:
                        ui.label(" · ".join(bulk_inters)).classes("text-[0.6875rem] ll-num ll-text-info")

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
                        tree_refresh_ref: dict[str, Callable[[], None] | None] = {"fn": None}

                        @ui.refreshable
                        def bulk_stack_chips() -> None:
                            with ui.row().classes("w-full items-center gap-1 flex-wrap"):
                                if not state["tech_stack"]:
                                    ui.label("No pipeline stages active (empty tech stack)").classes("text-[0.6875rem] ll-text-subtle")
                                else:
                                    for tid in list(state["tech_stack"]):
                                        with ui.row().classes("ll-badge ll-badge-info items-center gap-1"):
                                            ui.label(format_tech_stack_label((tid,), rd))
                                            ui.button(
                                                icon="close",
                                                on_click=lambda x=tid: (
                                                    state["tech_stack"].remove(x) if x in state["tech_stack"] else None,
                                                    bulk_stack_chips.refresh(),
                                                    tree_refresh_ref["fn"]() if tree_refresh_ref["fn"] else None,
                                                    patch_footer.refresh(),
                                                ),
                                            ).props("flat round dense size=xs").classes("ll-btn-ghost")

                        bulk_stack_chips()

                        def _toggle_bulk_tech(cid: int) -> None:
                            if cid in state["tech_stack"]:
                                state["tech_stack"].remove(cid)
                            else:
                                state["tech_stack"].append(cid)
                                state["tech_stack"].sort(
                                    key=lambda x: layer_rank((tech_by_id.get(x) or {}).get("integration_layer"))
                                )
                            bulk_stack_chips.refresh()
                            if tree_refresh_ref["fn"] is not None:
                                tree_refresh_ref["fn"]()
                            patch_footer.refresh()

                        tree_refresh_ref["fn"] = _render_tech_tree_browser(
                            lambda: state["ref_data"].get("pipeline_tech_configs") or [],
                            state["tech_tree_expanded"],
                            state["tech_tree_search"],
                            extra_filters=state["tech_extra_filters"],
                            mode="stack",
                            get_selected_ids=lambda: set(state["tech_stack"]),
                            on_toggle_select=_toggle_bulk_tech,
                        )

        apply_busy = {"flag": False}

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

                with ui.row().classes("w-full justify-end gap-2"):
                    cancel_btn = ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
                    apply_btn = ui.button(f"Apply to {len(case_ids)} Case(s)", icon="done_all").props(
                        "dense no-caps"
                    ).classes("ll-btn-primary px-3.5")
                    if err or not patch or not patch["changed_keys"] or apply_busy["flag"]:
                        apply_btn.disable()

                async def _apply() -> None:
                    if apply_busy["flag"]:
                        return
                    p, e_msg = _compute_patch()
                    if e_msg or not p or not p["changed_keys"]:
                        return
                    client = current_client()
                    apply_busy["flag"] = True
                    if not apply_btn.is_deleted:
                        apply_btn.props("loading")
                        apply_btn.disable()
                    if not cancel_btn.is_deleted:
                        cancel_btn.disable()
                    try:
                        n_upd = await run.io_bound(services.apply_bulk_case_patch, case_ids, p)
                        safe_notify(
                            f"Updated {n_upd} test case(s) ({len(p['summary_lines'])} field(s) patched)",
                            client=client,
                            type="positive",
                        )
                        if not dlg.is_deleted:
                            dlg.close()
                        on_applied()
                    except Exception as exc:
                        apply_busy["flag"] = False
                        if not apply_btn.is_deleted:
                            apply_btn.props(remove="loading")
                            apply_btn.enable()
                        if not cancel_btn.is_deleted:
                            cancel_btn.enable()
                        safe_notify(f"Bulk update failed: {exc}", client=client, type="negative")

                apply_btn.on_click(_apply)

        form_body()
        patch_footer()

    dlg.open()
