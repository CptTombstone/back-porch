from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

from analysis.case_matrix import (
    CASE_FIELD_BY_KEY,
    DEFAULT_ACTION_BY_STIMULUS,
    QUICK_FPS_CAPS,
    QUICK_REFRESH_RATES,
    QUICK_RESOLUTIONS,
    axis_option_lists_from_vary_axes,
    build_tech_config_tree,
    compose_tech_stack_axes,
    compose_tech_stacks,
    decompose_tech_stacks,
    extract_scoped_facets,
    filter_configs_by_facets,
    format_cap_pair,
    format_resolution,
    format_tech_config_chip_label,
    format_tech_stack_label,
    generate_matrix_permutations,
    normalize_cap_pair,
    normalize_resolution,
    normalize_tech_stack,
    seed_matrix_from_cases,
)
from analysis.metrics import DEFAULT_PROJECT_DOMAIN, normalize_project_domain, project_domain_meta
from analysis.settings import (
    coerce_setting_value,
    format_setting_label,
    format_setting_value,
    is_reconstruction_tech,
    parse_allowed_values,
    parse_json_dict,
)
import services
from ui.case_matrix_dialogs import (
    _ancestors_for_config,
    _collect_branch_keys,
    _collect_scoped_leaf_ids,
    _presets_by_app_map,
    _render_tech_tree_browser,
    _scenes_by_app_map,
    _versions_by_app_map,
    open_inline_new_preset_dialog,
    open_inline_new_scene_dialog,
    open_inline_new_tech_config_dialog,
    open_inline_new_version_dialog,
)
from ui.helpers import segmented_toggle
from ui.refs_dialog import open_component_profile_dialog


# Ordered dimensions exposed in the Experiment Matrix Planner
MATRIX_DIM_ORDER: tuple[str, ...] = (
    "application_id",
    "application_version_id",
    "application_preset_id",
    "scene_id",
    "tech_config_ids",
    "mb_profile_id",
    "ram_profile_id",
    "cpu_profile_id",
    "gpu_profile_id",
    "resolution",
    "framerate_cap_pair",
    "tested_v_sync_condition",
    "tested_v_sync_provider",
    "tested_vrr_condition",
    "display_id",
    "tested_refresh_rate_hz",
    "system_profile_id",
    "gpu_driver_version",
    "operating_system_id",
    "input_stimulus",
    "input_action",
    "peripheral_id",
)

_LATENCY_INPUT_DIMS: frozenset[str] = frozenset({"input_stimulus", "input_action", "peripheral_id"})
_PASSIVE_ENV_DIMS: frozenset[str] = frozenset(
    {"display_id", "tested_refresh_rate_hz", "system_profile_id", "gpu_driver_version", "operating_system_id"}
)


_MAX_VARY_AXES = 3


def make_vary_axis(
    index: int,
    *,
    config_ids: list[int] | None = None,
    include_none: bool = True,
    extra_stacks: list[tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Create a per-axis state dictionary for multi-axis Pipeline Tech Stack cross-sweeps."""
    idx = int(index)
    return {
        "id": f"axis_{idx + 1}",
        "index": idx,
        "name": f"Axis {idx + 1}",
        "short_tag": f"Ax{idx + 1}",
        "include_none": bool(include_none),
        "config_ids": list(config_ids or []),
        "extra_stacks": [tuple(int(x) for x in st) for st in (extra_stacks or []) if st],
        "scoped_branches": set(),
        "scoped_contributed_ids": set(),
        "active_facets": {},
    }


def _reindex_vary_axes(axes: list[dict[str, Any]]) -> None:
    for i, ax in enumerate(axes):
        ax["id"] = f"axis_{i + 1}"
        ax["index"] = i
        ax["name"] = f"Axis {i + 1}"
        ax["short_tag"] = f"Ax{i + 1}"


def build_matrix_planner_state(
    ref_data: dict[str, Any],
    *,
    project_id: int | None = None,
    seed_cases: list[dict[str, Any]] | None = None,
    primary_domain: str | None = None,
) -> dict[str, Any]:
    """Initialize mutable Matrix Planner state for either an existing project or a draft new project.

    - Existing Project Mode (project_id is int): loads existing project signatures for duplicate detection.
    - Draft / New Project Mode (project_id is None): skips duplicate lookup so all generated permutations are New.
    """
    existing_sigs = (
        services.list_project_case_signatures(int(project_id))
        if project_id is not None
        else set()
    )
    resolved_domain = primary_domain
    if resolved_domain is None and project_id is not None:
        proj_match = next((p for p in services.list_projects() if int(p["id"]) == int(project_id)), None)
        if proj_match is not None:
            resolved_domain = proj_match.get("primary_domain")
    eff_domain = normalize_project_domain(resolved_domain or DEFAULT_PROJECT_DOMAIN)
    is_latency_domain = bool(project_domain_meta(eff_domain)["requires_latency_inputs"])

    default_app_id = int(ref_data["applications"][0]["id"]) if ref_data.get("applications") else None
    default_disp = ref_data["displays"][0] if ref_data.get("displays") else {}
    default_disp_id = int(default_disp["id"]) if default_disp else None
    default_hz = float(default_disp.get("max_refresh_rate") or 240.0)
    default_res = normalize_resolution(default_disp.get("max_resolution_w"), default_disp.get("max_resolution_h"))
    default_sys = int(ref_data["system_profiles"][0]["id"]) if ref_data.get("system_profiles") else None
    default_os = int(ref_data["operating_systems"][0]["id"]) if ref_data.get("operating_systems") else None
    default_periph = (
        int(ref_data["peripherals"][0]["id"])
        if (is_latency_domain and ref_data.get("peripherals"))
        else None
    )

    if seed_cases:
        seed_consts, seed_vars = seed_matrix_from_cases(seed_cases)
    else:
        seed_consts = {
            "application_id": default_app_id,
            "application_version_id": None,
            "application_preset_id": None,
            "scene_id": None,
            "display_id": default_disp_id,
            "tested_refresh_rate_hz": default_hz,
            "resolution": default_res,
            "tested_v_sync_condition": "OFF",
            "tested_v_sync_provider": None,
            "tested_vrr_condition": True,
            "framerate_cap_pair": (None, None),
            "input_stimulus": "CLICK" if is_latency_domain else None,
            "input_action": DEFAULT_ACTION_BY_STIMULUS["CLICK"] if is_latency_domain else None,
            "system_profile_id": default_sys,
            "mb_profile_id": None,
            "ram_profile_id": None,
            "cpu_profile_id": None,
            "gpu_profile_id": None,
            "gpu_driver_version": None,
            "operating_system_id": default_os,
            "peripheral_id": default_periph,
            "status": "PLANNED",
        }
        seed_vars = {"tech_config_ids": [()]}

    modes: dict[str, str] = {}
    const_vals: dict[str, Any] = {}
    var_vals: dict[str, list[Any]] = {}
    nullable_var_dims = (
        "application_version_id",
        "application_preset_id",
        "scene_id",
        "framerate_cap_pair",
        "tested_v_sync_provider",
        "system_profile_id",
        "mb_profile_id",
        "ram_profile_id",
        "cpu_profile_id",
        "gpu_profile_id",
        "gpu_driver_version",
        "operating_system_id",
        "peripheral_id",
        "resolution",
        "input_stimulus",
        "input_action",
    )
    for k in MATRIX_DIM_ORDER:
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
            var_vals[k] = [c_val] if (c_val is not None or k in nullable_var_dims) else []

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
        init_inc_none = any(len(v) == 0 for v in init_varied_lists)
        init_single_ids = [int(v[0]) for v in init_varied_lists if len(v) == 1]
        init_multi_stacks = [tuple(int(x) for x in v) for v in init_varied_lists if len(v) > 1]
        init_axis_0 = make_vary_axis(
            0,
            config_ids=init_single_ids,
            include_none=init_inc_none,
            extra_stacks=init_multi_stacks,
        )
    else:
        init_pinned = []
        init_axis_0 = make_vary_axis(0, config_ids=[], include_none=True)

    init_tree = build_tech_config_tree(ref_data.get("pipeline_tech_configs") or [])
    init_expanded = _collect_branch_keys(init_tree, kinds={"vendor"})
    for cid in init_pinned:
        init_expanded.update(_ancestors_for_config(init_tree, cid))
    for cid in init_axis_0["config_ids"]:
        init_expanded.update(_ancestors_for_config(init_tree, cid))
    for st in init_axis_0["extra_stacks"]:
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

    custom_drivers: list[str] = [
        str(d).strip() for d in (ref_data.get("gpu_driver_versions") or []) if str(d).strip()
    ]
    for drv_v in ([const_vals.get("gpu_driver_version")] + list(var_vals.get("gpu_driver_version") or [])):
        if drv_v not in (None, "") and str(drv_v).strip() not in custom_drivers:
            custom_drivers.append(str(drv_v).strip())

    has_seeded_lat = any(
        (modes.get(dk) == "var") or (const_vals.get(dk) not in (None, ""))
        for dk in _LATENCY_INPUT_DIMS
    )

    return {
        "project_id": int(project_id) if project_id is not None else None,
        "primary_domain": eff_domain,
        "show_latency_inputs": is_latency_domain or (bool(seed_cases) and has_seeded_lat),
        "env_section_open": False,
        "ref_data": ref_data,
        "existing_sigs": existing_sigs,
        "modes": modes,
        "const_vals": const_vals,
        "var_vals": var_vals,
        "pinned_tech_ids": list(init_pinned),
        "vary_axes": [init_axis_0],
        "active_axis_index": 0,
        "tech_tree_expanded": init_expanded,
        "tech_tree_search": {"q": ""},
        "custom_caps": custom_caps,
        "custom_hzs": custom_hzs,
        "custom_resolutions": custom_resolutions,
        "custom_drivers": custom_drivers,
        "setting_sweeps": {},
        "setting_sweep_enabled": set(),
        "show_unsupported_techs": False,
        "unchecked_sigs": set(),
    }


def visible_tech_configs_for_state(m_state: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Return (visible_configs, hidden_unsupported_count) applying single-app IN_GAME compatibility filtering."""
    rd = m_state.get("ref_data") or {}
    all_cfgs: list[dict[str, Any]] = list(rd.get("pipeline_tech_configs") or [])
    if m_state.get("modes", {}).get("application_id") != "const":
        return all_cfgs, 0
    app_id = m_state.get("const_vals", {}).get("application_id")
    if app_id in (None, ""):
        return all_cfgs, 0
    compat = services.build_app_compat_map(rd).get(int(app_id))
    if not compat or not compat.get("configured"):
        return all_cfgs, 0

    compatible = [c for c in all_cfgs if services.is_tech_compatible_for_app(c, compat)]
    unsupported_cnt = len(all_cfgs) - len(compatible)
    if m_state.get("show_unsupported_techs"):
        return all_cfgs, unsupported_cnt
    return compatible, unsupported_cnt


def _preset_settings_by_id_map(ref_data: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {
        int(p["id"]): parse_json_dict(p.get("settings_json"))
        for p in (ref_data.get("application_presets") or [])
    }


def compute_matrix_plan(m_state: dict[str, Any]) -> dict[str, Any]:
    """Compute generated permutations, active variation columns, and selected new rows from m_state."""
    consts: dict[str, Any] = {"status": "PLANNED"}
    vars_dict: dict[str, list[Any]] = {}
    for k in MATRIX_DIM_ORDER:
        if k == "tech_config_ids":
            continue
        if m_state["modes"][k] == "var":
            vars_dict[k] = list(m_state["var_vals"][k])
        else:
            consts[k] = m_state["const_vals"].get(k)

    rd = m_state["ref_data"]
    # Collect enabled tracked-setting sweeps (ordered by application_setting_def sort_order)
    active_app_ids = (
        [int(a) for a in m_state["var_vals"]["application_id"] if a is not None]
        if m_state["modes"]["application_id"] == "var"
        else ([int(m_state["const_vals"]["application_id"])] if m_state["const_vals"].get("application_id") is not None else [])
    )
    app_defs = [
        d
        for d in (rd.get("application_setting_defs") or [])
        if int(d["application_id"]) in set(active_app_ids)
    ]
    enabled_sweeps: set[str] = set(m_state.get("setting_sweep_enabled") or set())
    raw_sweeps: dict[str, list[Any]] = dict(m_state.get("setting_sweeps") or {})
    ordered_setting_sweeps: dict[str, list[Any]] = {}
    seen_skeys: set[str] = set()
    for sd in app_defs:
        sk = str(sd["setting_key"])
        if sk in enabled_sweeps and sk not in seen_skeys:
            vals = list(raw_sweeps.get(sk) or [])
            if vals:
                ordered_setting_sweeps[sk] = vals
                seen_skeys.add(sk)
    # Include any custom/test-injected setting sweeps not yet matched by app_defs
    for sk, vals in raw_sweeps.items():
        if sk in enabled_sweeps and sk not in seen_skeys and vals:
            ordered_setting_sweeps[sk] = list(vals)
            seen_skeys.add(sk)

    versions_map = _versions_by_app_map(rd)
    presets_map = _presets_by_app_map(rd)
    scenes_map = _scenes_by_app_map(rd)
    preset_settings_map = _preset_settings_by_id_map(rd)
    tech_configs_by_id = {int(c["id"]): c for c in (rd.get("pipeline_tech_configs") or [])}

    # Support legacy callers/tests that explicitly assign m_state["varied_tech_stacks"]
    if "varied_tech_stacks" in m_state and m_state["varied_tech_stacks"] is not None:
        rows = generate_matrix_permutations(
            consts,
            vars_dict,
            presets_map,
            m_state["existing_sigs"],
            pinned_tech_ids=m_state["pinned_tech_ids"],
            varied_tech_stacks=m_state["varied_tech_stacks"],
            tech_configs_by_id=tech_configs_by_id,
            versions_by_app=versions_map,
            scenes_by_app=scenes_map,
            setting_sweeps=ordered_setting_sweeps or None,
            preset_settings_by_id=preset_settings_map,
        )
        composed_stacks = compose_tech_stacks(
            m_state["pinned_tech_ids"], m_state["varied_tech_stacks"], configs_by_id=tech_configs_by_id
        )
    else:
        vary_axes = m_state.get("vary_axes") or []
        rows = generate_matrix_permutations(
            consts,
            vars_dict,
            presets_map,
            m_state["existing_sigs"],
            pinned_tech_ids=m_state["pinned_tech_ids"],
            tech_vary_axes=vary_axes,
            tech_configs_by_id=tech_configs_by_id,
            versions_by_app=versions_map,
            scenes_by_app=scenes_map,
            setting_sweeps=ordered_setting_sweeps or None,
            preset_settings_by_id=preset_settings_map,
        )
        composed_stacks = [
            tuple(s)
            for s in compose_tech_stack_axes(
                m_state["pinned_tech_ids"], vary_axes, configs_by_id=tech_configs_by_id
            )
        ]

    tech_is_varying = len(composed_stacks) > 1
    other_dims = [k for k in MATRIX_DIM_ORDER if k != "tech_config_ids"]
    active_var_keys = [
        k
        for k in MATRIX_DIM_ORDER
        if (k == "tech_config_ids" and tech_is_varying)
        or (k != "tech_config_ids" and m_state["modes"][k] == "var")
    ]
    active_setting_keys = list(ordered_setting_sweeps.keys())
    const_keys = [k for k in other_dims if m_state["modes"][k] == "const"]
    if not active_var_keys and not active_setting_keys:
        active_var_keys = ["application_id", "tech_config_ids"]

    new_rows = [r for r in rows if not r["exists"]]
    exist_rows = [r for r in rows if r["exists"]]
    selected_rows = [r for r in new_rows if r["signature"] not in m_state["unchecked_sigs"]]

    return {
        "rows": rows,
        "new_rows": new_rows,
        "exist_rows": exist_rows,
        "selected_rows": selected_rows,
        "active_var_keys": active_var_keys,
        "active_setting_keys": active_setting_keys,
        "const_keys": const_keys,
        "composed_stacks": composed_stacks,
        "tech_is_varying": tech_is_varying,
    }


def render_matrix_planner_workspace(
    m_state: dict[str, Any],
    *,
    render_footer: Callable[[list[dict[str, Any]]], None] | None = None,
    on_selection_changed: Callable[[list[dict[str, Any]]], None] | None = None,
    scoped_workload: bool = False,
) -> dict[str, Callable[[], None]]:
    """Render the reusable 3-column Experiment Matrix Planner workspace inside the current NiceGUI container.

    Works identically in Existing Project Mode (m_state['existing_sigs'] populated) and
    Draft / New Project Mode (m_state['existing_sigs'] empty). When ``scoped_workload=True``
    (New Project Wizard Step 3), Application / Version / Preset are displayed in a compact top
    context strip instead of repeating selectors in Column 2.
    """
    tree_refresh_ref: dict[str, Callable[[], None] | None] = {"fn": None}

    def _refresh_tree() -> None:
        if tree_refresh_ref["fn"] is not None:
            tree_refresh_ref["fn"]()

    def _active_app_ids() -> list[int]:
        if m_state["modes"]["application_id"] == "var":
            return [int(a) for a in m_state["var_vals"]["application_id"] if a is not None]
        v = m_state["const_vals"].get("application_id")
        return [int(v)] if v is not None else []

    def _toggle_mode(k: str, new_mode: str) -> None:
        if m_state["modes"][k] == new_mode:
            return
        m_state["modes"][k] = new_mode
        if new_mode == "var" and not m_state["var_vals"][k]:
            cv = m_state["const_vals"].get(k)
            if cv is not None or k in ("application_version_id", "application_preset_id", "scene_id", "framerate_cap_pair", "tested_v_sync_provider"):
                m_state["var_vals"][k] = [cv]
        elif new_mode == "const" and m_state["var_vals"][k]:
            m_state["const_vals"][k] = m_state["var_vals"][k][0]
        if k == "application_id":
            _refresh_tree()
        left_pane.refresh()
        right_pane.refresh()

    def _toggle_var_chip(k: str, val: Any) -> None:
        lst = m_state["var_vals"][k]
        if val in lst:
            lst.remove(val)
            if k == "application_id":
                # Prune orphaned versions, settings presets, & scenes belonging to the removed application
                valid_vids: set[int] = set()
                v_map = _versions_by_app_map(m_state["ref_data"])
                valid_pids: set[int] = set()
                p_map = _presets_by_app_map(m_state["ref_data"])
                valid_sids: set[int] = set()
                s_map = _scenes_by_app_map(m_state["ref_data"])
                for aid in lst:
                    valid_vids.update(v_map.get(int(aid), []))
                    valid_pids.update(p_map.get(int(aid), []))
                    valid_sids.update(s_map.get(int(aid), []))
                m_state["var_vals"]["application_version_id"] = [
                    v for v in m_state["var_vals"].get("application_version_id", [])
                    if v is None or int(v) in valid_vids
                ]
                cur_v = m_state["const_vals"].get("application_version_id")
                if cur_v is not None and int(cur_v) not in valid_vids:
                    m_state["const_vals"]["application_version_id"] = None
                m_state["var_vals"]["application_preset_id"] = [
                    p for p in m_state["var_vals"].get("application_preset_id", [])
                    if p is None or int(p) in valid_pids
                ]
                cur_p = m_state["const_vals"].get("application_preset_id")
                if cur_p is not None and int(cur_p) not in valid_pids:
                    m_state["const_vals"]["application_preset_id"] = None
                m_state["var_vals"]["scene_id"] = [
                    s for s in m_state["var_vals"].get("scene_id", [])
                    if s is None or int(s) in valid_sids
                ]
                cur_s = m_state["const_vals"].get("scene_id")
                if cur_s is not None and int(cur_s) not in valid_sids:
                    m_state["const_vals"]["scene_id"] = None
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

    # Main 3-Column Split: [1: Pipeline Tech Stack] | [2: Dimensions & Constants] | [3: Generated Plan Preview]
    with ui.row().classes("w-full flex-1 min-h-0 gap-3 flex-nowrap overflow-hidden"):
        # COLUMN 1 (34%): Dedicated Full-Height Composable Pipeline Tech Stack Column
        with ui.column().classes("h-full min-h-0 ll-panel p-2.5 gap-2 flex-nowrap overflow-hidden").style("flex: 0 0 34%;"):

            def _get_axes() -> list[dict[str, Any]]:
                axes = m_state.get("vary_axes")
                if not axes:
                    axes = [make_vary_axis(0, config_ids=[], include_none=True)]
                    m_state["vary_axes"] = axes
                return axes

            def _active_axis() -> dict[str, Any]:
                axes = _get_axes()
                idx = int(m_state.get("active_axis_index", 0))
                if idx < 0 or idx >= len(axes):
                    idx = 0
                    m_state["active_axis_index"] = 0
                return axes[idx]

            def _sync_tech_views() -> None:
                tech_header_and_summary.refresh()
                if tree_refresh_ref["fn"] is not None:
                    tree_refresh_ref["fn"]()
                right_pane.refresh()

            def _sync_configured_scope_for(axis: dict[str, Any]) -> None:
                """Recompute scoped matching configs from an axis's configured branches + active facets."""
                all_cfgs = m_state["ref_data"].get("pipeline_tech_configs") or []
                cfg_by_id = {int(c["id"]): c for c in all_cfgs}
                raw_tree = build_tech_config_tree(all_cfgs)
                scoped_keys: set[str] = axis["scoped_branches"]
                facets: dict[str, set[str]] = axis["active_facets"]
                scoped_ids = _collect_scoped_leaf_ids(raw_tree, scoped_keys)

                if scoped_ids:
                    avail_facets = extract_scoped_facets(all_cfgs, scoped_ids)
                    for fk in list(facets.keys()):
                        valid_vals = set(avail_facets.get(fk) or ())
                        kept = facets[fk] & valid_vals
                        if kept:
                            facets[fk] = kept
                        else:
                            facets.pop(fk, None)
                    scoped_cfgs = [cfg_by_id[cid] for cid in scoped_ids if cid in cfg_by_id]
                    matched_ids = [
                        int(c["id"])
                        for c in filter_configs_by_facets(scoped_cfgs, facets)
                    ]
                else:
                    matched_ids = []

                pinned_set = set(m_state["pinned_tech_ids"])
                new_contrib = [cid for cid in matched_ids if cid not in pinned_set]
                new_contrib_set = set(new_contrib)
                prev_contrib_set: set[int] = axis["scoped_contributed_ids"]

                removed_set = prev_contrib_set - new_contrib_set
                if removed_set:
                    axis["config_ids"] = [cid for cid in axis["config_ids"] if cid not in removed_set]

                existing_ids = set(axis["config_ids"])
                for cid in new_contrib:
                    if cid not in existing_ids:
                        axis["config_ids"].append(cid)
                        existing_ids.add(cid)

                axis["scoped_contributed_ids"] = new_contrib_set

            def _select_axis(idx: int) -> None:
                axes = _get_axes()
                if 0 <= idx < len(axes) and m_state.get("active_axis_index") != idx:
                    m_state["active_axis_index"] = idx
                    _sync_tech_views()

            def _add_cross_axis() -> None:
                axes = _get_axes()
                if len(axes) >= _MAX_VARY_AXES:
                    return
                new_idx = len(axes)
                axes.append(make_vary_axis(new_idx, config_ids=[], include_none=True))
                m_state["active_axis_index"] = new_idx
                _sync_tech_views()

            def _remove_cross_axis(idx: int) -> None:
                axes = _get_axes()
                if len(axes) <= 1 or idx <= 0 or idx >= len(axes):
                    return
                axes.pop(idx)
                _reindex_vary_axes(axes)
                cur = int(m_state.get("active_axis_index", 0))
                if cur >= len(axes):
                    m_state["active_axis_index"] = len(axes) - 1
                elif cur == idx:
                    m_state["active_axis_index"] = max(0, idx - 1)
                _sync_tech_views()

            def _toggle_configure(branch_key: str) -> None:
                ax = _active_axis()
                sk: set[str] = ax["scoped_branches"]
                if branch_key in sk:
                    sk.discard(branch_key)
                else:
                    sk.add(branch_key)
                _sync_configured_scope_for(ax)
                _sync_tech_views()

            def _clear_scope() -> None:
                ax = _active_axis()
                ax["scoped_branches"].clear()
                ax["active_facets"].clear()
                _sync_configured_scope_for(ax)
                _sync_tech_views()

            def _on_facets_changed() -> None:
                ax = _active_axis()
                if ax["scoped_branches"]:
                    _sync_configured_scope_for(ax)
                _sync_tech_views()

            def _toggle_pin(cid: int) -> None:
                pinned = m_state["pinned_tech_ids"]
                if cid in pinned:
                    pinned.remove(cid)
                else:
                    cfgs_by_id = {int(c["id"]): c for c in (m_state["ref_data"].get("pipeline_tech_configs") or [])}
                    if is_reconstruction_tech(cfgs_by_id.get(int(cid))):
                        # Enforce at most one pinned Reconstruction config
                        pinned[:] = [p for p in pinned if not is_reconstruction_tech(cfgs_by_id.get(int(p)))]
                    pinned.append(cid)
                    pinned.sort()
                    for ax in _get_axes():
                        if cid in ax["config_ids"]:
                            ax["config_ids"].remove(cid)
                        ax["scoped_contributed_ids"].discard(cid)
                for ax in _get_axes():
                    if ax["scoped_branches"]:
                        _sync_configured_scope_for(ax)
                _sync_tech_views()

            def _toggle_vary(cid: int) -> None:
                ax = _active_axis()
                cids_list: list[int] = ax["config_ids"]
                if cid in cids_list:
                    cids_list.remove(cid)
                    ax["scoped_contributed_ids"].discard(cid)
                else:
                    cids_list.append(cid)
                    if cid in m_state["pinned_tech_ids"]:
                        m_state["pinned_tech_ids"].remove(cid)
                _sync_tech_views()

            def _toggle_branch_vary(cids: list[int], remove_all: bool) -> None:
                ax = _active_axis()
                cids_list: list[int] = ax["config_ids"]
                pinned = m_state["pinned_tech_ids"]
                if remove_all:
                    rm_set = {int(c) for c in cids}
                    ax["config_ids"] = [c for c in cids_list if c not in rm_set]
                    ax["scoped_contributed_ids"].difference_update(rm_set)
                else:
                    existing_ids = set(cids_list)
                    for c in cids:
                        ci = int(c)
                        if ci not in existing_ids:
                            cids_list.append(ci)
                            existing_ids.add(ci)
                        if ci in pinned:
                            pinned.remove(ci)
                _sync_tech_views()

            def _toggle_axis_none(axis_idx: int, include: bool) -> None:
                axes = _get_axes()
                if 0 <= axis_idx < len(axes):
                    axes[axis_idx]["include_none"] = bool(include)
                    _sync_tech_views()

            def _remove_axis_config(axis_idx: int, cid: int) -> None:
                axes = _get_axes()
                if 0 <= axis_idx < len(axes):
                    ax = axes[axis_idx]
                    if cid in ax["config_ids"]:
                        ax["config_ids"].remove(cid)
                    ax["scoped_contributed_ids"].discard(cid)
                    _sync_tech_views()

            def _remove_axis_extra_stack(axis_idx: int, st: tuple[int, ...]) -> None:
                axes = _get_axes()
                if 0 <= axis_idx < len(axes):
                    ax = axes[axis_idx]
                    if st in ax["extra_stacks"]:
                        ax["extra_stacks"].remove(st)
                    _sync_tech_views()

            def _on_new_tech(new_cid: int) -> None:
                m_state["ref_data"] = services.get_reference_data()
                ax = _active_axis()
                ci = int(new_cid)
                if ci not in ax["config_ids"]:
                    ax["config_ids"].append(ci)
                new_tree = build_tech_config_tree(m_state["ref_data"].get("pipeline_tech_configs") or [])
                m_state["tech_tree_expanded"].update(_ancestors_for_config(new_tree, ci))
                _sync_tech_views()

            def _other_axis_badges_for_leaf(cid: int) -> list[tuple[str, int]]:
                axes = _get_axes()
                if len(axes) <= 1:
                    return []
                act_idx = int(m_state.get("active_axis_index", 0))
                return [
                    (ax["short_tag"], i)
                    for i, ax in enumerate(axes)
                    if i != act_idx and cid in ax["config_ids"]
                ]

            def _other_axis_badges_for_branch(branch_ids: list[int]) -> list[tuple[str, int]]:
                axes = _get_axes()
                if len(axes) <= 1 or not branch_ids:
                    return []
                act_idx = int(m_state.get("active_axis_index", 0))
                b_set = set(branch_ids)
                return [
                    (ax["short_tag"], i)
                    for i, ax in enumerate(axes)
                    if i != act_idx and (b_set & set(ax["config_ids"]))
                ]

            @ui.refreshable
            def tech_header_and_summary() -> None:
                rd_now = m_state["ref_data"]
                cfgs_by_id = {int(c["id"]): c for c in (rd_now.get("pipeline_tech_configs") or [])}
                pinned = m_state["pinned_tech_ids"]
                axes = _get_axes()
                act_idx = int(m_state.get("active_axis_index", 0))
                composed = compose_tech_stack_axes(pinned, axes, configs_by_id=cfgs_by_id)
                opt_lists = axis_option_lists_from_vary_axes(axes)
                multi_axes = len(axes) > 1
                populated_counts = [len(ol) for ol in opt_lists if len(ol) > 1 or (multi_axes and len(ol) >= 1)]

                with ui.row().classes("w-full items-center justify-between gap-1.5 flex-nowrap shrink-0"):
                    with ui.row().classes("items-center gap-1.5 min-w-0 flex-wrap"):
                        ui.label("Pipeline Tech Stack").classes("text-xs font-semibold ll-text")
                        if len(composed) > 1:
                            cross_part = ""
                            if multi_axes and len(populated_counts) >= 2 and sum(1 for a in axes if a["config_ids"]) >= 2:
                                cross_part = f" ({' × '.join(str(n) for n in populated_counts)})"
                            lbl_st = f"Sweeping {len(composed)}{cross_part}" + (f" {len(pinned)} Pinned" if pinned else "")
                            ui.label(lbl_st).classes("ll-badge ll-badge-info ll-num")
                        elif len(composed) == 1 and pinned:
                            ui.label(f"Const {len(pinned)} Pinned").classes("ll-badge ll-badge-warn ll-num")
                        elif len(composed) == 1:
                            ui.label("Const 1 Stack").classes("ll-badge ll-badge-neutral ll-num")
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

                with ui.column().classes("w-full ll-surface-inset ll-border p-2 gap-1.5 shrink-0").style("border-radius: 2px;"):
                    # Global Pinned (Constant) Row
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

                    # Single-Axis Mode (Zero Clutter Default) vs Multi-Axis Cross-Sweep Cards
                    if not multi_axes:
                        ax0 = axes[0]
                        with ui.row().classes("w-full items-center justify-between gap-1.5 flex-wrap pt-1 ll-divider-t"):
                            ui.label("Varying (Swept across cases):").classes("ll-facet-label shrink-0")
                            with ui.row().classes("items-center gap-1.5 flex-wrap"):
                                ui.checkbox(
                                    "Include Empty Pipeline (no variable layer)",
                                    value=bool(ax0["include_none"]),
                                    on_change=lambda e: _toggle_axis_none(0, bool(e.value)),
                                ).props("dense").classes("text-[0.6875rem] ll-text-muted")
                                ui.button(
                                    "+ Cross Axis",
                                    color=None,
                                    on_click=_add_cross_axis,
                                ).props("dense no-caps").classes(
                                    "ll-btn-secondary text-[0.6875rem] px-1.5 shrink-0"
                                ).tooltip("Add an orthogonal cross-sweep axis (e.g. DLSS-FG × with/without Reflex 2)")

                        has_items = bool(ax0["include_none"] or ax0["config_ids"] or ax0["extra_stacks"])
                        with ui.row().classes("w-full items-center gap-1 flex-wrap overflow-y-auto").style("max-height: 7.5rem;"):
                            if not has_items:
                                empty_msg = (
                                    "Pinned only (Constant across all cases)"
                                    if pinned
                                    else "Select Empty Pipeline above or click Vary on any config below"
                                )
                                ui.label(empty_msg).classes("text-[0.6875rem] ll-text-subtle")
                            else:
                                if ax0["include_none"]:
                                    v_lbl = "Pinned only" if pinned else "No Pipeline Tech"
                                    with ui.row().classes("ll-badge ll-axis-badge-0 items-center gap-0.5"):
                                        ui.label(v_lbl)
                                        ui.button(
                                            icon="close",
                                            on_click=lambda: _toggle_axis_none(0, False),
                                        ).props("flat round dense size=xs").classes("ll-btn-ghost")
                                for cid_v in list(ax0["config_ids"]):
                                    v_lbl = format_tech_stack_label((cid_v,), rd_now)
                                    with ui.row().classes("ll-badge ll-axis-badge-0 items-center gap-0.5"):
                                        ui.label(v_lbl)
                                        ui.button(
                                            icon="close",
                                            on_click=lambda x=cid_v: _remove_axis_config(0, x),
                                        ).props("flat round dense size=xs").classes("ll-btn-ghost")
                                for st_v in list(ax0["extra_stacks"]):
                                    v_lbl = format_tech_stack_label(st_v, rd_now)
                                    with ui.row().classes("ll-badge ll-axis-badge-0 items-center gap-0.5"):
                                        ui.label(v_lbl)
                                        ui.button(
                                            icon="close",
                                            on_click=lambda s=st_v: _remove_axis_extra_stack(0, s),
                                        ).props("flat round dense size=xs").classes("ll-btn-ghost")
                    else:
                        with ui.row().classes("w-full items-center justify-between gap-1.5 flex-wrap pt-1 ll-divider-t"):
                            ui.label("Varying Axes (Cross-Sweep):").classes("ll-facet-label shrink-0")
                            if len(axes) < _MAX_VARY_AXES:
                                ui.button(
                                    "+ Cross Axis",
                                    color=None,
                                    on_click=_add_cross_axis,
                                ).props("dense no-caps").classes(
                                    "ll-btn-secondary text-[0.6875rem] px-1.5 shrink-0"
                                ).tooltip("Add another orthogonal cross-sweep axis (up to 3)")

                        with ui.column().classes("w-full gap-1.5 overflow-y-auto").style("max-height: 11.5rem;"):
                            for i, ax in enumerate(axes):
                                is_act = i == act_idx
                                badge_cls = f"ll-axis-badge-{i % 3}"
                                card_cls = f"w-full ll-axis-card ll-axis-card-active-{i % 3}" if is_act else "w-full ll-axis-card"
                                opt_cnt = (1 if ax["include_none"] else 0) + len(ax["config_ids"]) + len(ax["extra_stacks"])
                                title_lbl = ax["name"] if i == 0 else f"{ax['name']} (× Cross)"
                                none_lbl = "Include None (empty)" if i == 0 else "Include None (without)"

                                with ui.column().classes(f"{card_cls} gap-1").on(
                                    "click", lambda idx=i: _select_axis(idx)
                                ):
                                    with ui.row().classes("w-full items-center justify-between gap-1 flex-nowrap"):
                                        with ui.row().classes("items-center gap-1 min-w-0 flex-nowrap"):
                                            ui.label(ax["short_tag"]).classes(f"ll-badge {badge_cls} ll-num shrink-0")
                                            ui.label(title_lbl).classes("text-[0.72rem] font-semibold ll-text truncate")
                                            ui.label(f"({opt_cnt})").classes("text-[0.6875rem] ll-text-subtle ll-num shrink-0")
                                            if is_act:
                                                ui.label("Active Target").classes(f"ll-badge {badge_cls} shrink-0")
                                        with ui.row().classes("items-center gap-1 shrink-0 flex-nowrap").on(
                                            "click.stop", lambda: None
                                        ):
                                            ui.checkbox(
                                                none_lbl,
                                                value=bool(ax["include_none"]),
                                                on_change=lambda e, idx=i: _toggle_axis_none(idx, bool(e.value)),
                                            ).props("dense").classes("text-[0.6875rem] ll-text-muted")
                                            if i > 0:
                                                ui.button(
                                                    icon="close",
                                                    on_click=lambda idx=i: _remove_cross_axis(idx),
                                                ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip(
                                                    f"Remove {ax['name']}"
                                                )

                                    with ui.row().classes("w-full items-center gap-1 flex-wrap"):
                                        if not ax["config_ids"] and not ax["extra_stacks"]:
                                            hint = (
                                                f"Click Vary / Configure below to add to {ax['name']}"
                                                if is_act
                                                else f"None only (click card to target {ax['name']})"
                                            )
                                            ui.label(hint).classes("text-[0.6875rem] ll-text-subtle")
                                        else:
                                            for cid_v in list(ax["config_ids"]):
                                                v_lbl = format_tech_stack_label((cid_v,), rd_now)
                                                with ui.row().classes(f"ll-badge {badge_cls} items-center gap-0.5").on(
                                                    "click.stop", lambda: None
                                                ):
                                                    ui.label(v_lbl)
                                                    ui.button(
                                                        icon="close",
                                                        on_click=lambda idx=i, x=cid_v: _remove_axis_config(idx, x),
                                                    ).props("flat round dense size=xs").classes("ll-btn-ghost")
                                            for st_v in list(ax["extra_stacks"]):
                                                v_lbl = format_tech_stack_label(st_v, rd_now)
                                                with ui.row().classes(f"ll-badge {badge_cls} items-center gap-0.5").on(
                                                    "click.stop", lambda: None
                                                ):
                                                    ui.label(v_lbl)
                                                    ui.button(
                                                        icon="close",
                                                        on_click=lambda idx=i, s=st_v: _remove_axis_extra_stack(idx, s),
                                                    ).props("flat round dense size=xs").classes("ll-btn-ghost")

            tech_header_and_summary()

            def _toggle_show_unsupported() -> None:
                m_state["show_unsupported_techs"] = not bool(m_state.get("show_unsupported_techs"))
                _sync_tech_views()

            tree_refresh_ref["fn"] = _render_tech_tree_browser(
                lambda: visible_tech_configs_for_state(m_state)[0],
                m_state["tech_tree_expanded"],
                m_state["tech_tree_search"],
                get_extra_filters=lambda: _active_axis()["active_facets"],
                get_configured_branch_keys=lambda: _active_axis()["scoped_branches"],
                get_active_axis_label=lambda: _active_axis()["name"] if len(_get_axes()) > 1 else None,
                get_other_axis_badges=_other_axis_badges_for_leaf,
                get_branch_other_axis_badges=_other_axis_badges_for_branch,
                fill_height=True,
                mode="composable",
                get_pinned_ids=lambda: set(m_state["pinned_tech_ids"]),
                get_varied_single_ids=lambda: set(_active_axis()["config_ids"]),
                on_toggle_pin=_toggle_pin,
                on_toggle_vary=_toggle_vary,
                on_toggle_branch_vary=_toggle_branch_vary,
                on_toggle_configure=_toggle_configure,
                on_clear_scope=_clear_scope,
                on_facets_changed=_on_facets_changed,
                get_unsupported_toggle=lambda: (
                    visible_tech_configs_for_state(m_state)[1],
                    bool(m_state.get("show_unsupported_techs")),
                ),
                on_toggle_show_unsupported=_toggle_show_unsupported,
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

                    extra_fn: Callable[[], None] | None = None
                    if k == "application_version_id":
                        def _on_new_version(new_vid: int, aid: int) -> None:
                            m_state["ref_data"] = services.get_reference_data()
                            if m_state["modes"]["application_id"] == "const":
                                m_state["const_vals"]["application_id"] = aid
                            elif aid not in m_state["var_vals"]["application_id"]:
                                m_state["var_vals"]["application_id"].append(aid)
                            if m_state["modes"]["application_version_id"] == "var":
                                if new_vid not in m_state["var_vals"]["application_version_id"]:
                                    m_state["var_vals"]["application_version_id"].append(new_vid)
                            else:
                                m_state["const_vals"]["application_version_id"] = new_vid
                            left_pane.refresh()
                            right_pane.refresh()

                        extra_fn = lambda: ui.button(
                            "+ New",
                            color=None,
                            on_click=lambda: open_inline_new_version_dialog(
                                m_state["ref_data"],
                                default_app_id=app_ids_active[0] if app_ids_active else None,
                                on_created=_on_new_version,
                            ),
                        ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-1.5")
                    elif k == "application_preset_id":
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
                    elif k == "scene_id":
                        def _on_new_scene(new_sid: int, aid: int) -> None:
                            m_state["ref_data"] = services.get_reference_data()
                            if m_state["modes"]["application_id"] == "const":
                                m_state["const_vals"]["application_id"] = aid
                            elif aid not in m_state["var_vals"]["application_id"]:
                                m_state["var_vals"]["application_id"].append(aid)
                            if m_state["modes"]["scene_id"] == "var":
                                if m_state["var_vals"]["scene_id"] == [None]:
                                    m_state["var_vals"]["scene_id"] = [new_sid]
                                elif new_sid not in m_state["var_vals"]["scene_id"]:
                                    m_state["var_vals"]["scene_id"].append(new_sid)
                            else:
                                m_state["const_vals"]["scene_id"] = new_sid
                            left_pane.refresh()
                            right_pane.refresh()

                        extra_fn = lambda: ui.button(
                            "+ New",
                            color=None,
                            on_click=lambda: open_inline_new_scene_dialog(
                                m_state["ref_data"],
                                default_app_id=app_ids_active[0] if app_ids_active else None,
                                on_created=_on_new_scene,
                            ),
                        ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-1.5")
                    elif k in ("mb_profile_id", "ram_profile_id", "cpu_profile_id", "gpu_profile_id"):
                        _k_to_dom = {
                            "mb_profile_id": "motherboard",
                            "ram_profile_id": "ram",
                            "cpu_profile_id": "cpu",
                            "gpu_profile_id": "gpu",
                        }
                        dom_for_k = _k_to_dom[k]

                        def _make_new_cp_handler(dim_k: str = k) -> Callable[[int], None]:
                            def _on_new_cp(new_cp_id: int) -> None:
                                m_state["ref_data"] = services.get_reference_data()
                                if m_state["modes"][dim_k] == "var":
                                    if m_state["var_vals"][dim_k] == [None]:
                                        m_state["var_vals"][dim_k] = [new_cp_id]
                                    elif new_cp_id not in m_state["var_vals"][dim_k]:
                                        m_state["var_vals"][dim_k].append(new_cp_id)
                                else:
                                    m_state["const_vals"][dim_k] = new_cp_id
                                left_pane.refresh()
                                right_pane.refresh()
                            return _on_new_cp

                        extra_fn = lambda d_n=dom_for_k, cb=_make_new_cp_handler(): ui.button(
                            "+ New",
                            color=None,
                            on_click=lambda: open_component_profile_dialog(
                                m_state["ref_data"],
                                domain=d_n,
                                on_saved=cb,
                            ),
                        ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-1.5")

                    with ui.column().classes("w-full ll-panel p-2.5 gap-1.5"):
                        _dim_header(k, extra_btn=extra_fn)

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

                        if k == "gpu_driver_version":
                            known_drvs = list(m_state.setdefault("custom_drivers", []))
                            if not is_var:
                                cur_drv = m_state["const_vals"].get(k) or ""
                                drv_in = ui.input(
                                    value=str(cur_drv),
                                    placeholder="Auto (Observed) — e.g. 621.47",
                                    on_change=lambda e: (
                                        m_state["const_vals"].__setitem__(k, (e.value or "").strip() or None),
                                        right_pane.refresh(),
                                    ),
                                ).props("dense outlined").classes("w-full ll-num")
                                if known_drvs:
                                    with ui.row().classes("w-full gap-1 flex-wrap pt-0.5"):
                                        ui.button(
                                            "Auto",
                                            color=None,
                                            on_click=lambda: (
                                                m_state["const_vals"].__setitem__(k, None),
                                                left_pane.refresh(),
                                                right_pane.refresh(),
                                            ),
                                        ).props("flat dense no-caps").classes(
                                            "ll-chip-on" if not cur_drv else "ll-chip-off"
                                        )
                                        for dv in known_drvs[:8]:
                                            ui.button(
                                                dv,
                                                color=None,
                                                on_click=lambda v=dv: (
                                                    m_state["const_vals"].__setitem__(k, v),
                                                    left_pane.refresh(),
                                                    right_pane.refresh(),
                                                ),
                                            ).props("flat dense no-caps").classes(
                                                ("ll-chip-on" if str(cur_drv) == dv else "ll-chip-off") + " ll-num"
                                            )
                            else:
                                sel_drvs = m_state["var_vals"][k]
                                all_drv_chips = list(known_drvs)
                                for sv in sel_drvs:
                                    if sv not in (None, "") and str(sv) not in all_drv_chips:
                                        all_drv_chips.append(str(sv))
                                if all_drv_chips:
                                    with ui.row().classes("w-full gap-1 flex-wrap"):
                                        for dv in all_drv_chips:
                                            ui.button(
                                                dv,
                                                color=None,
                                                on_click=lambda v=dv: _toggle_var_chip(k, v),
                                            ).props("flat dense no-caps").classes(
                                                ("ll-chip-on" if dv in sel_drvs else "ll-chip-off") + " ll-num"
                                            )
                                with ui.row().classes("w-full items-center gap-1.5 pt-1 flex-nowrap"):
                                    cdrv_in = ui.input("Add Driver", placeholder="e.g. 621.47").props("dense outlined").classes("flex-1 ll-num")

                                    def _add_drv() -> None:
                                        dv = (cdrv_in.value or "").strip()
                                        if not dv:
                                            return
                                        if dv not in m_state["custom_drivers"]:
                                            m_state["custom_drivers"].append(dv)
                                        # Drop placeholder None when user adds explicit drivers to sweep
                                        if None in m_state["var_vals"][k]:
                                            m_state["var_vals"][k].remove(None)
                                        if dv not in m_state["var_vals"][k]:
                                            m_state["var_vals"][k].append(dv)
                                        left_pane.refresh()
                                        right_pane.refresh()

                                    ui.button("+ Add", color=None, on_click=_add_drv).props("dense no-caps").classes(
                                        "ll-btn-secondary text-[0.6875rem] px-2 shrink-0"
                                    )
                            return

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

                        parent_arg = app_ids_active if k in ("application_version_id", "application_preset_id", "scene_id") else None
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
                                    valid_v = set(_versions_by_app_map(m_state["ref_data"]).get(int(e.value), ()))
                                    if m_state["const_vals"].get("application_version_id") not in valid_v:
                                        m_state["const_vals"]["application_version_id"] = None
                                    m_state["var_vals"]["application_version_id"] = [
                                        v for v in m_state["var_vals"]["application_version_id"]
                                        if v is None or int(v) in valid_v
                                    ] or [None]
                                    valid_p = set(_presets_by_app_map(m_state["ref_data"]).get(int(e.value), ()))
                                    if m_state["const_vals"].get("application_preset_id") not in valid_p:
                                        m_state["const_vals"]["application_preset_id"] = None
                                    m_state["var_vals"]["application_preset_id"] = [
                                        p for p in m_state["var_vals"]["application_preset_id"]
                                        if p is None or int(p) in valid_p
                                    ] or [None]
                                    valid_s = set(_scenes_by_app_map(m_state["ref_data"]).get(int(e.value), ()))
                                    if m_state["const_vals"].get("scene_id") not in valid_s:
                                        m_state["const_vals"]["scene_id"] = None
                                    m_state["var_vals"]["scene_id"] = [
                                        s for s in m_state["var_vals"]["scene_id"]
                                        if s is None or int(s) in valid_s
                                    ] or [None]
                                    m_state["show_unsupported_techs"] = False
                                    _refresh_tree()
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

                _WORKLOAD_DIMS: tuple[str, ...] = (
                    "application_id",
                    "application_version_id",
                    "application_preset_id",
                    "scene_id",
                )
                eff_dom = normalize_project_domain(m_state.get("primary_domain"))
                is_lat_dom = bool(project_domain_meta(eff_dom)["requires_latency_inputs"])
                show_lat = is_lat_dom or bool(m_state.get("show_latency_inputs"))

                other_dims = [k for k in MATRIX_DIM_ORDER if k != "tech_config_ids"]
                non_workload_dims = [
                    k for k in other_dims
                    if k not in _WORKLOAD_DIMS and (show_lat or k not in _LATENCY_INPUT_DIMS)
                ]
                var_keys = [k for k in non_workload_dims if m_state["modes"][k] == "var"]
                if scoped_workload and m_state["modes"].get("scene_id") == "var":
                    var_keys = ["scene_id", *var_keys]
                const_keys = [k for k in non_workload_dims if m_state["modes"][k] == "const"]
                if is_lat_dom:
                    primary_const_keys = list(const_keys)
                    passive_env_const_keys: list[str] = []
                else:
                    primary_const_keys = [k for k in const_keys if k not in _PASSIVE_ENV_DIMS]
                    passive_env_const_keys = [k for k in const_keys if k in _PASSIVE_ENV_DIMS]

                # Tracked Settings Sweep Axes for selected Application(s)
                # (Exclude legacy 'upscaling'/'upscaler'/'ray_reconstruction' keys because Reconstruction lives in Pipeline Tech Stack)
                _RECON_LEGACY_SETTING_KEYS = {"upscaling", "upscaler", "ray_reconstruction"}
                app_setting_defs = [
                    sd
                    for sd in (rd.get("application_setting_defs") or [])
                    if int(sd["application_id"]) in set(app_ids_active)
                    and str(sd.get("setting_key") or "").strip().lower() not in _RECON_LEGACY_SETTING_KEYS
                ]
                seen_sd_keys: set[str] = set()
                unique_app_defs: list[dict[str, Any]] = []
                for sd in app_setting_defs:
                    sk = str(sd["setting_key"])
                    if sk not in seen_sd_keys:
                        seen_sd_keys.add(sk)
                        unique_app_defs.append(sd)

                enabled_sweeps: set[str] = m_state.setdefault("setting_sweep_enabled", set())
                sweep_vals_map: dict[str, list[Any]] = m_state.setdefault("setting_sweeps", {})
                active_setting_defs = [sd for sd in unique_app_defs if str(sd["setting_key"]) in enabled_sweeps]
                inactive_defs = [sd for sd in unique_app_defs if str(sd["setting_key"]) not in enabled_sweeps]

                def _render_setting_sweep_card(sd: dict[str, Any]) -> None:
                    skey = str(sd["setting_key"])
                    slabel = str(sd["display_label"])
                    stype = str(sd.get("value_type") or "choice")
                    allowed = parse_allowed_values(sd.get("allowed_values_json"))
                    is_on = skey in enabled_sweeps
                    cur_vals: list[Any] = sweep_vals_map.setdefault(skey, [])

                    def _toggle_setting_mode(nm: str, k: str = skey, t: str = stype, al: list[str] = allowed) -> None:
                        if nm == "var":
                            enabled_sweeps.add(k)
                            if not sweep_vals_map.get(k):
                                if t == "choice" and al:
                                    sweep_vals_map[k] = list(al)
                                elif t == "boolean":
                                    sweep_vals_map[k] = [False, True]
                        else:
                            enabled_sweeps.discard(k)
                        left_pane.refresh()
                        right_pane.refresh()

                    def _toggle_sval(val: Any, k: str = skey, al: list[str] = allowed, t: str = stype) -> None:
                        lst = sweep_vals_map.setdefault(k, [])
                        if val in lst:
                            lst.remove(val)
                        else:
                            lst.append(val)
                            # Keep exact allowed_values order for choice settings
                            if t == "choice" and al:
                                order_idx = {v: i for i, v in enumerate(al)}
                                lst.sort(key=lambda x: (order_idx.get(str(x), 9999), str(x)))
                        left_pane.refresh()
                        right_pane.refresh()

                    with ui.column().classes("w-full ll-panel p-2.5 gap-1.5"):
                        with ui.row().classes("w-full items-center justify-between gap-1.5 flex-nowrap"):
                            ui.label(slabel).classes("text-xs font-semibold ll-text truncate")
                            segmented_toggle(
                                [("const", "Preset", None), ("var", "Sweep", None)],
                                "var" if is_on else "const",
                                lambda nm: _toggle_setting_mode(nm),
                            )
                        if is_on:
                            if stype == "choice":
                                if allowed:
                                    with ui.row().classes("w-full gap-1 flex-wrap"):
                                        for opt_v in allowed:
                                            ui.button(
                                                opt_v,
                                                color=None,
                                                on_click=lambda v=opt_v: _toggle_sval(v),
                                            ).props("flat dense no-caps").classes(
                                                "ll-chip-on" if opt_v in cur_vals else "ll-chip-off"
                                            )
                                else:
                                    ui.label("No choices defined on this setting yet.").classes("text-[0.6875rem] ll-text-subtle")
                            elif stype == "boolean":
                                with ui.row().classes("w-full gap-1 flex-wrap"):
                                    for b_val, b_lbl in ((False, "Off"), (True, "On")):
                                        ui.button(
                                            b_lbl,
                                            color=None,
                                            on_click=lambda v=b_val: _toggle_sval(v),
                                        ).props("flat dense no-caps").classes(
                                            "ll-chip-on" if b_val in cur_vals else "ll-chip-off"
                                        )
                            else:
                                with ui.row().classes("w-full gap-1 flex-wrap"):
                                    for sv in list(cur_vals):
                                        ui.button(
                                            format_setting_value(sv),
                                            color=None,
                                            on_click=lambda v=sv: _toggle_sval(v),
                                        ).props("flat dense no-caps").classes("ll-chip-on")
                                with ui.row().classes("w-full items-center gap-1.5 pt-1 flex-nowrap"):
                                    c_in = (
                                        ui.number("Add Value", placeholder="e.g. 90").props("dense outlined").classes("flex-1 ll-num")
                                        if stype == "number"
                                        else ui.input("Add Value", placeholder="Value...").props("dense outlined").classes("flex-1")
                                    )

                                    def _add_sv(inp=c_in, k: str = skey, t: str = stype) -> None:
                                        coerced = coerce_setting_value(inp.value, t)
                                        if coerced is None:
                                            return
                                        lst = sweep_vals_map.setdefault(k, [])
                                        if coerced not in lst:
                                            lst.append(coerced)
                                        left_pane.refresh()
                                        right_pane.refresh()

                                    ui.button("+ Add", color=None, on_click=_add_sv).props("dense no-caps").classes(
                                        "ll-btn-secondary text-[0.6875rem] px-2 shrink-0"
                                    )

                # 1. Target Workload Strip (promoted above Tracked Settings in single-screen Workbench mode)
                if not scoped_workload:
                    ui.label("Target Workload").classes("ll-section-label")
                    for wk in _WORKLOAD_DIMS:
                        _render_dim_control(wk)

                # 2. Additional Variation Axes (hidden completely when empty to eliminate dead space)
                extra_var_cnt = len(var_keys) + len(active_setting_defs)
                if extra_var_cnt > 0:
                    ui.label(f"Active Variation Axes ({extra_var_cnt})").classes(
                        "ll-section-label" + (" pt-2" if not scoped_workload else "")
                    )
                    for vk in var_keys:
                        _render_dim_control(vk)
                    for sd in active_setting_defs:
                        _render_setting_sweep_card(sd)

                # 3. Tracked Settings (available to sweep)
                if inactive_defs:
                    ui.label(f"Tracked Settings ({len(inactive_defs)})").classes(
                        "ll-section-label" + (" pt-2" if (not scoped_workload or extra_var_cnt > 0) else "")
                    )
                    for sd in inactive_defs:
                        _render_setting_sweep_card(sd)

                # 4. Shared Constants (domain-tailored: active run controls visible; passive env collapsible on non-latency)
                with ui.row().classes("w-full items-center justify-between pt-2 gap-2"):
                    ui.label(f"Shared Constants ({len(primary_const_keys)})").classes("ll-section-label")
                    if not is_lat_dom:
                        def _toggle_lat_inputs() -> None:
                            nxt = not bool(m_state.get("show_latency_inputs"))
                            m_state["show_latency_inputs"] = nxt
                            if not nxt:
                                for lk in _LATENCY_INPUT_DIMS:
                                    m_state["modes"][lk] = "const"
                                    m_state["const_vals"][lk] = None
                                    m_state["var_vals"][lk] = [None]
                            left_pane.refresh()
                            right_pane.refresh()

                        ui.button(
                            "Hide latency inputs" if show_lat else "Show latency inputs",
                            color=None,
                            on_click=_toggle_lat_inputs,
                        ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.6875rem] px-1.5")

                for ck in primary_const_keys:
                    _render_dim_control(ck)

                if passive_env_const_keys:
                    env_open = bool(m_state.get("env_section_open"))
                    # Compact 1-line summary of current environment defaults
                    env_bits: list[str] = []
                    for ek in passive_env_const_keys:
                        ev = m_state["const_vals"].get(ek)
                        if ev in (None, ""):
                            continue
                        sp = CASE_FIELD_BY_KEY[ek]
                        fv = sp.formatter(ev, rd) if sp.formatter else str(ev)
                        if fv and fv not in ("None", "Auto", "—"):
                            env_bits.append(fv)
                    env_summary = " · ".join(env_bits[:3]) if env_bits else "Auto-captured from host"

                    def _toggle_env_sec() -> None:
                        m_state["env_section_open"] = not bool(m_state.get("env_section_open"))
                        left_pane.refresh()

                    with ui.column().classes("w-full pt-1 gap-1.5"):
                        with ui.row().classes(
                            "w-full items-center justify-between gap-1.5 px-2.5 py-1.5 ll-surface-inset ll-border cursor-pointer select-none"
                        ).style("border-radius: 2px;").on("click", _toggle_env_sec):
                            with ui.column().classes("min-w-0 flex-1 gap-0"):
                                with ui.row().classes("items-center gap-1 flex-nowrap"):
                                    ui.icon("expand_more" if env_open else "chevron_right", size="16px").classes("ll-text-muted shrink-0")
                                    ui.label("Environment & Display (Auto-Captured)").classes("text-[0.72rem] font-semibold ll-text truncate")
                                if not env_open:
                                    ui.label(env_summary).classes("text-[0.66rem] ll-text-muted truncate pl-5")
                            ui.label(f"{len(passive_env_const_keys)}").classes("ll-badge ll-badge-neutral ll-num shrink-0")

                        if env_open:
                            for ek in passive_env_const_keys:
                                _render_dim_control(ek)

            left_pane()

        # COLUMN 3: Live Generated Plan Preview
        with ui.column().classes("flex-1 h-full min-h-0 min-w-0 gap-2 flex-nowrap overflow-hidden"):
            @ui.refreshable
            def right_pane() -> None:
                rd = m_state["ref_data"]
                plan = compute_matrix_plan(m_state)
                rows = plan["rows"]
                new_rows = plan["new_rows"]
                exist_rows = plan["exist_rows"]
                selected_rows = plan["selected_rows"]
                active_var_keys = plan["active_var_keys"]
                active_setting_keys = plan.get("active_setting_keys") or []
                const_keys = plan["const_keys"]
                composed_stacks = plan["composed_stacks"]
                tech_is_varying = plan["tech_is_varying"]
                sd_label_by_key = {
                    str(d["setting_key"]): str(d["display_label"])
                    for d in (rd.get("application_setting_defs") or [])
                }

                if on_selection_changed is not None:
                    on_selection_changed(selected_rows)

                # Compact Shared Constants Pill Bar
                with ui.column().classes("w-full ll-surface-inset ll-border p-2 gap-1 shrink-0").style("border-radius: 2px;"):
                    ui.label("Shared Constants").classes("ll-facet-label")
                    with ui.row().classes("w-full gap-1 flex-wrap"):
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
                            if cv in (None, "") and ck in (
                                "system_profile_id",
                                "gpu_driver_version",
                                "operating_system_id",
                                "peripheral_id",
                                "tested_v_sync_provider",
                                "input_stimulus",
                                "input_action",
                                "application_version_id",
                                "application_preset_id",
                                "scene_id",
                            ):
                                continue
                            spec = CASE_FIELD_BY_KEY[ck]
                            fmt_v = spec.formatter(cv, rd) if spec.formatter else str(cv)
                            ui.label(f"{spec.label}: {fmt_v}").classes("ll-tag ll-tag-neutral")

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
                            for sk in active_setting_keys:
                                ui.label(sd_label_by_key.get(sk) or format_setting_label(sk)).classes("flex-1 min-w-[6rem]")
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
                                for sk in active_setting_keys:
                                    s_val = (r.get("setting_sweep_values") or {}).get(sk)
                                    ui.label(format_setting_value(s_val)).classes("flex-1 min-w-[6rem] truncate ll-text font-medium")

                                with ui.row().classes("w-24 justify-end shrink-0"):
                                    if is_ex:
                                        ui.label("Already Exists").classes("ll-badge ll-badge-neutral")
                                    else:
                                        ui.label("New").classes("ll-badge ll-badge-ok")

                if render_footer is not None:
                    render_footer(selected_rows)

            right_pane()

    return {
        "refresh_all": lambda: (tech_header_and_summary.refresh(), left_pane.refresh(), right_pane.refresh()),
        "refresh_preview": right_pane.refresh,
    }


def open_matrix_planner_dialog(
    project_id: int,
    *,
    on_created: Callable[[], None],
    seed_cases: list[dict[str, Any]] | None = None,
    seed_title: str | None = None,
    primary_domain: str | None = None,
) -> None:
    """Open the standalone Experiment Matrix Planner modal for an existing project."""
    ref_data = services.get_reference_data()
    if not ref_data.get("applications") or not ref_data.get("displays"):
        ui.notify("Add at least one Application and Display in '5. Library & DB' first.", type="warning")
        return

    m_state = build_matrix_planner_state(
        ref_data,
        project_id=int(project_id),
        seed_cases=seed_cases,
        primary_domain=primary_domain,
    )

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-3 flex flex-col flex-nowrap overflow-hidden").style(
        "width: 96vw; max-width: 112rem; height: 88vh;"
    ):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b shrink-0"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("grid_on", size="18px").classes("ll-text-accent")
                title_txt = f"Plan Experiment Matrix — {seed_title}" if seed_title else "Plan Experiment Matrix"
                ui.label(title_txt).classes("text-base font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        def _render_footer(selected_rows: list[dict[str, Any]]) -> None:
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

        render_matrix_planner_workspace(m_state, render_footer=_render_footer)

    dlg.open()
