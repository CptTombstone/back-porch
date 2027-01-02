"""Stage 2 Quick-Capture Duplicate-Case Triage Wizard (3-step cluster-aware NiceGUI dialog).

Allows users to inspect colliding quick-captured cases, merge repeat runs into one case
chronologically, or differentiate distinct settings across selected factor columns —
assisted by read-only telemetry hints and explicit editable Stage 1.5 suggestions.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from typing import Any

from nicegui import ui

from analysis.case_matrix import (
    CAP_PROVIDER_OPTIONS,
    VSYNC_CONDITIONS,
    VSYNC_PROVIDERS,
    normalize_cap_pair,
)
from analysis.duplicate_cases import (
    compute_case_experiment_signature,
    compute_cluster_similarity_hint,
    find_duplicate_case_clusters,
)
from analysis.settings import canonical_overrides_json, parse_json_dict
from capture.hw_snapshot import COMPONENT_DOMAIN_ORDER, format_component_profile_badge
import services
from ui.case_matrix_dialogs import open_inline_new_scene_dialog
from ui.helpers import tech_config_option
from ui.workbench_helpers import (
    build_quick_capture_fallback_pill,
    compute_sibling_pill_plan,
)

_WIZARD_VSYNC_OPTS: dict[str | None, str] = {
    None: "Unspecified",
    **{c: c for c in VSYNC_CONDITIONS},
}
_WIZARD_VSYNC_PROV_OPTS: dict[str | None, str] = {
    p: (p if p is not None else "None") for p in VSYNC_PROVIDERS
}
_WIZARD_CAP_PROV_OPTS: dict[str | None, str] = dict(CAP_PROVIDER_OPTIONS)
_WIZARD_VRR_OPTS: dict[bool | None, str] = {
    None: "Unspecified",
    True: "ON",
    False: "OFF",
}

_FACTOR_DEFS: tuple[tuple[str, str, str], ...] = (
    ("vsync", "V-Sync", "V-Sync Condition & Provider"),
    ("fps_cap", "Framerate Cap", "Framerate Cap (blank=Unspecified, 0=Uncapped) & Provider"),
    ("vrr", "VRR", "Variable Refresh Rate ON / OFF / Unspecified"),
    ("preset", "Settings Preset", "Application Settings Preset"),
    ("scene", "Benchmark Scene", "Application Scene / Route"),
    ("pipeline", "Pipeline Tech", "Upscaling / Frame Gen / Latency / Denoiser stack"),
    ("component_profiles", "Component Profiles", "Motherboard / RAM / CPU / GPU tuning profiles"),
    ("setting_override", "Setting Override", "Per-case tracked setting override (key + value)"),
    ("version_driver", "Version / Driver", "Application Version & GPU Driver Version"),
    ("note", "Note / Tag", "Run note (readability only — does not separate duplicate signatures)"),
)


def _fmt_num(val: float | None, decimals: int = 1, suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return "—"


def _parse_optional_cap(val: Any) -> int | None:
    if val in (None, ""):
        return None
    try:
        iv = int(round(float(val)))
        return iv if iv >= 0 else None
    except (TypeError, ValueError):
        return None


def _apply_draft_to_case_copy(
    tc: Mapping[str, Any],
    upd: Mapping[str, Any],
    *,
    ref_data: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a deep-ish copy of `tc` with sparse `upd` fields applied for in-memory preview."""
    out = copy.deepcopy(dict(tc))
    if not upd:
        return out

    presets_by_id = {
        int(p["id"]): p for p in ((ref_data or {}).get("application_presets") or ()) if p.get("id") is not None
    }
    scenes_by_id = {
        int(s["id"]): s for s in ((ref_data or {}).get("application_scenes") or ()) if s.get("id") is not None
    }
    vers_by_id = {
        int(v["id"]): v for v in ((ref_data or {}).get("application_versions") or ()) if v.get("id") is not None
    }
    tech_by_id = {
        int(t["id"]): t for t in ((ref_data or {}).get("pipeline_tech_configs") or ()) if t.get("id") is not None
    }
    profs_by_id = {
        int(cp["id"]): cp for cp in ((ref_data or {}).get("component_profiles") or ()) if cp.get("id") is not None
    }

    if "tested_v_sync_condition" in upd:
        vs = upd["tested_v_sync_condition"]
        out["tested_v_sync_condition"] = vs
        if vs in (None, "OFF"):
            out["tested_v_sync_provider"] = None
    if "tested_v_sync_provider" in upd and out.get("tested_v_sync_condition") not in (None, "OFF"):
        out["tested_v_sync_provider"] = upd["tested_v_sync_provider"]

    if "tested_framerate_cap" in upd or "tested_framerate_cap_provider" in upd:
        raw_c = upd["tested_framerate_cap"] if "tested_framerate_cap" in upd else out.get("tested_framerate_cap")
        raw_cp = (
            upd["tested_framerate_cap_provider"]
            if "tested_framerate_cap_provider" in upd
            else out.get("tested_framerate_cap_provider")
        )
        c_val, cp_val = normalize_cap_pair(raw_c, raw_cp)
        out["tested_framerate_cap"] = c_val
        out["tested_framerate_cap_provider"] = cp_val

    if "tested_vrr_condition" in upd:
        out["tested_vrr_condition"] = upd["tested_vrr_condition"]

    if "application_preset_id" in upd:
        pr_id = upd["application_preset_id"]
        out["application_preset_id"] = pr_id
        pr_obj = presets_by_id.get(int(pr_id)) if pr_id is not None else None
        out["app_preset_name"] = str(pr_obj.get("name") or "") if pr_obj else None

    if "scene_id" in upd:
        sc_id = upd["scene_id"]
        out["scene_id"] = sc_id
        sc_obj = scenes_by_id.get(int(sc_id)) if sc_id is not None else None
        out["scene_name"] = str(sc_obj.get("name") or "") if sc_obj else None

    if "application_version_id" in upd:
        av_id = upd["application_version_id"]
        out["application_version_id"] = av_id
        av_obj = vers_by_id.get(int(av_id)) if av_id is not None else None
        out["app_version_label"] = str(av_obj.get("version_label") or "") if av_obj else None

    if "gpu_driver_version" in upd:
        out["gpu_driver_version"] = (str(upd["gpu_driver_version"]).strip() or None) if upd["gpu_driver_version"] else None

    if "setting_overrides_json" in upd:
        ov_str = canonical_overrides_json(upd["setting_overrides_json"])
        out["setting_overrides_json"] = ov_str
        out["setting_overrides"] = parse_json_dict(ov_str)

    if "tech_config_ids" in upd:
        t_ids = [int(x) for x in (upd["tech_config_ids"] or ()) if x is not None]
        out["tech_config_ids"] = t_ids
        out["tech_stack"] = [dict(tech_by_id[i]) for i in t_ids if i in tech_by_id]

    if "component_profile_ids" in upd and isinstance(upd["component_profile_ids"], Mapping):
        cur_ids = dict(out.get("component_profile_ids") or {})
        cur_badges = dict(out.get("component_profile_badges") or {})
        for dom, pid_v in upd["component_profile_ids"].items():
            cur_ids[dom] = int(pid_v) if pid_v is not None else None
            p_obj = profs_by_id.get(int(pid_v)) if pid_v is not None else None
            cur_badges[dom] = format_component_profile_badge(p_obj, domain=dom) if p_obj else ""
        out["component_profile_ids"] = cur_ids
        out["component_profile_badges"] = cur_badges
        out["resolved_profiles"] = {"domain_badges": cur_badges}

    if "note" in upd and isinstance(out.get("run_summaries"), list) and out["run_summaries"]:
        out["run_summaries"][0]["note"] = (str(upd["note"]).strip() or None) if upd["note"] is not None else None

    return out


def build_differentiate_preview(
    cluster_cases: Sequence[Mapping[str, Any]],
    updates_by_case_id: Mapping[int, Mapping[str, Any]],
    *,
    ref_data: Mapping[str, Any] | None = None,
    dark_mode: bool = True,
) -> dict[str, Any]:
    """Pure in-memory preview of resulting Outliner pills & remaining duplicate clusters."""
    simulated = [
        _apply_draft_to_case_copy(
            tc,
            updates_by_case_id.get(int(tc["id"]), {}),
            ref_data=ref_data,
        )
        for tc in cluster_cases
    ]
    pill_plan = compute_sibling_pill_plan(
        simulated,
        hoisted_dimensions=frozenset(),
        ref_data=ref_data,
        dark_mode=dark_mode,
    )
    remaining_clusters = find_duplicate_case_clusters(
        simulated,
        require_quick_capture=False,
    )
    return {
        "simulated_cases": simulated,
        "case_pills": pill_plan["case_pills"],
        "shared_constants": pill_plan["shared_constants"],
        "remaining_clusters": remaining_clusters,
        "fully_resolved": len(remaining_clusters) == 0,
    }


def _render_preview_pills(pills: Sequence[Mapping[str, Any]]) -> None:
    if not pills:
        ui.label("(no varying pills)").classes("text-[0.68rem] ll-text-subtle italic")
        return
    with ui.row().classes("items-center gap-1 flex-wrap"):
        for p in pills:
            cls = str(p.get("css_class") or f"ll-tag {p.get('tone') or 'll-tag-neutral'}")
            sty = str(p.get("css_style") or "")
            lbl = ui.label(str(p.get("text") or "")).classes(cls)
            if sty:
                lbl.style(sty)
            if p.get("tooltip"):
                lbl.tooltip(str(p["tooltip"]))


def open_duplicate_triage_wizard(
    *,
    project_id: int,
    cluster: Mapping[str, Any],
    project_cases: Sequence[Mapping[str, Any]],
    ref_data: Mapping[str, Any],
    dark_mode: bool = True,
    on_resolved: Callable[[dict[str, Any]], None],
    on_dismissed: Callable[[str], None] | None = None,
) -> None:
    """Open the non-blocking 3-step Duplicate-Case Triage Wizard dialog for a colliding cluster."""
    ref_local: dict[str, Any] = dict(ref_data)
    all_cases_by_id: dict[int, dict[str, Any]] = {int(c["id"]): dict(c) for c in project_cases}

    state: dict[str, Any] = {
        "step": 1,  # 1 = Inspect & Select, 2 = Choose Action, 3 = Preview & Apply
        "cluster": dict(cluster),
        "cluster_case_ids": [int(x) for x in (cluster.get("case_ids") or ())],
        "triage_rows": [],
        "selected_ids": set(int(x) for x in (cluster.get("case_ids") or ())),
        "action": "merge",  # "merge" | "differentiate"
        "merge_target_id": min(int(x) for x in (cluster.get("case_ids") or (0,))),
        "active_factors": set(),
        "draft": {},  # {case_id: {field: val}}
        "override_key": "",
        "status_banner": None,
        "suggestions_applied": False,
    }

    def _init_draft_from_rows() -> None:
        state["draft"] = {}
        for row in state["triage_rows"]:
            cid = int(row["case_id"])
            tc = all_cases_by_id.get(cid) or row.get("case") or {}
            ov = parse_json_dict(tc.get("setting_overrides_json"))
            cp_ids = dict(tc.get("component_profile_ids") or {})
            state["draft"][cid] = {
                "tested_v_sync_condition": tc.get("tested_v_sync_condition"),
                "tested_v_sync_provider": tc.get("tested_v_sync_provider"),
                "tested_framerate_cap": tc.get("tested_framerate_cap"),
                "tested_framerate_cap_provider": tc.get("tested_framerate_cap_provider"),
                "tested_vrr_condition": (
                    None if tc.get("tested_vrr_condition") is None else bool(tc["tested_vrr_condition"])
                ),
                "application_preset_id": tc.get("application_preset_id"),
                "scene_id": tc.get("scene_id"),
                "application_version_id": tc.get("application_version_id"),
                "gpu_driver_version": str(tc.get("gpu_driver_version") or "").strip() or None,
                "tech_config_ids": [int(x) for x in (tc.get("tech_config_ids") or ())],
                "component_profile_ids": {
                    dom: (int(cp_ids[dom]) if cp_ids.get(dom) is not None else None)
                    for dom in COMPONENT_DOMAIN_ORDER
                },
                "setting_overrides_dict": dict(ov),
                "override_val": "",
                "note": row.get("run_note") or "",
            }

    def _load_triage_rows() -> None:
        rows = services.get_duplicate_cluster_triage_rows(
            state["cluster_case_ids"],
            cases_by_id=all_cases_by_id,
        )
        state["triage_rows"] = rows
        valid_ids = [int(r["case_id"]) for r in rows]
        state["cluster_case_ids"] = valid_ids
        state["selected_ids"] = set(valid_ids)
        if valid_ids:
            state["merge_target_id"] = valid_ids[0]
        hint = compute_cluster_similarity_hint(rows)
        if hint.get("suggested_action") == "differentiate":
            state["action"] = "differentiate"
        elif hint.get("suggested_action") == "merge" and len(valid_ids) >= 2:
            state["action"] = "merge"
        else:
            state["action"] = "differentiate" if len(valid_ids) < 2 else "merge"
        state["active_factors"] = set()
        state["suggestions_applied"] = False
        _init_draft_from_rows()

    _load_triage_rows()

    def _checked_rows() -> list[dict[str, Any]]:
        return [r for r in state["triage_rows"] if int(r["case_id"]) in state["selected_ids"]]

    def _build_sparse_differentiate_updates() -> dict[int, dict[str, Any]]:
        """Build `{case_id: sparse_update_dict}` strictly for checked cases & active factors."""
        factors = state["active_factors"]
        out: dict[int, dict[str, Any]] = {}
        for row in _checked_rows():
            cid = int(row["case_id"])
            tc = all_cases_by_id.get(cid) or row.get("case") or {}
            d = state["draft"].get(cid) or {}
            upd: dict[str, Any] = {}

            if "vsync" in factors:
                vs_c = d.get("tested_v_sync_condition")
                vs_p = None if vs_c in (None, "OFF") else d.get("tested_v_sync_provider")
                if vs_c != tc.get("tested_v_sync_condition") or vs_p != tc.get("tested_v_sync_provider"):
                    upd["tested_v_sync_condition"] = vs_c
                    upd["tested_v_sync_provider"] = vs_p

            if "fps_cap" in factors:
                c_val, cp_val = normalize_cap_pair(
                    d.get("tested_framerate_cap"),
                    d.get("tested_framerate_cap_provider"),
                )
                orig_c, orig_cp = normalize_cap_pair(
                    tc.get("tested_framerate_cap"),
                    tc.get("tested_framerate_cap_provider"),
                )
                if c_val != orig_c or cp_val != orig_cp:
                    upd["tested_framerate_cap"] = c_val
                    upd["tested_framerate_cap_provider"] = cp_val

            if "vrr" in factors:
                orig_vrr = None if tc.get("tested_vrr_condition") is None else bool(tc["tested_vrr_condition"])
                if d.get("tested_vrr_condition") != orig_vrr:
                    upd["tested_vrr_condition"] = d.get("tested_vrr_condition")

            if "preset" in factors:
                if d.get("application_preset_id") != tc.get("application_preset_id"):
                    upd["application_preset_id"] = d.get("application_preset_id")

            if "scene" in factors:
                if d.get("scene_id") != tc.get("scene_id"):
                    upd["scene_id"] = d.get("scene_id")

            if "version_driver" in factors:
                if d.get("application_version_id") != tc.get("application_version_id"):
                    upd["application_version_id"] = d.get("application_version_id")
                drv_new = (str(d.get("gpu_driver_version") or "").strip() or None)
                drv_old = (str(tc.get("gpu_driver_version") or "").strip() or None)
                if drv_new != drv_old:
                    upd["gpu_driver_version"] = drv_new

            if "pipeline" in factors:
                new_t = sorted(int(x) for x in (d.get("tech_config_ids") or ()))
                old_t = sorted(int(x) for x in (tc.get("tech_config_ids") or ()))
                if new_t != old_t:
                    upd["tech_config_ids"] = list(d.get("tech_config_ids") or ())

            if "component_profiles" in factors:
                old_cp = dict(tc.get("component_profile_ids") or {})
                new_cp = dict(d.get("component_profile_ids") or {})
                diff_doms: dict[str, int | None] = {}
                for dom in COMPONENT_DOMAIN_ORDER:
                    ov_d = int(old_cp[dom]) if old_cp.get(dom) is not None else None
                    nv_d = int(new_cp[dom]) if new_cp.get(dom) is not None else None
                    if nv_d != ov_d:
                        diff_doms[dom] = nv_d
                if diff_doms:
                    upd["component_profile_ids"] = diff_doms

            if "setting_override" in factors:
                ok = str(state.get("override_key") or "").strip()
                if ok:
                    base_ov = dict(d.get("setting_overrides_dict") or {})
                    raw_val = str(d.get("override_val") or "").strip()
                    if raw_val:
                        base_ov[ok] = raw_val
                    else:
                        base_ov.pop(ok, None)
                    old_ov_str = canonical_overrides_json(tc.get("setting_overrides_json"))
                    new_ov_str = canonical_overrides_json(base_ov)
                    if new_ov_str != old_ov_str:
                        upd["setting_overrides_json"] = base_ov

            if "note" in factors:
                n_new = str(d.get("note") or "").strip()
                n_old = str(row.get("run_note") or "").strip()
                if n_new != n_old:
                    upd["note"] = n_new or None

            if upd:
                out[cid] = upd
        return out

    def _app_id_for_cluster() -> int | None:
        raw = state["cluster"].get("app_id")
        return int(raw) if raw is not None else None

    def _preset_opts() -> dict[Any, str]:
        aid = _app_id_for_cluster()
        opts: dict[Any, str] = {None: "None"}
        for p in (ref_local.get("application_presets") or ()):
            if aid is None or int(p.get("application_id") or 0) == aid:
                opts[int(p["id"])] = str(p["name"])
        return opts

    def _scene_opts() -> dict[Any, str]:
        aid = _app_id_for_cluster()
        opts: dict[Any, str] = {None: "None"}
        for sc in (ref_local.get("application_scenes") or ()):
            if aid is None or int(sc.get("application_id") or 0) == aid:
                opts[int(sc["id"])] = str(sc["name"])
        return opts

    def _version_opts() -> dict[Any, str]:
        aid = _app_id_for_cluster()
        opts: dict[Any, str] = {None: "None"}
        for av in (ref_local.get("application_versions") or ()):
            if aid is None or int(av.get("application_id") or 0) == aid:
                opts[int(av["id"])] = f"v{av['version_label']}"
        return opts

    def _tech_opts() -> dict[int, str]:
        return {
            int(cfg["id"]): tech_config_option(cfg)
            for cfg in (ref_local.get("pipeline_tech_configs") or ())
            if cfg.get("id") is not None
        }

    def _domain_profile_opts(dom: str) -> dict[Any, str]:
        opts: dict[Any, str] = {None: "Untracked"}
        for cp in (ref_local.get("component_profiles") or ()):
            if str(cp.get("domain") or "").lower() == dom:
                opts[int(cp["id"])] = format_component_profile_badge(cp, domain=dom) or f"#{cp['id']}"
        return opts

    with ui.dialog() as dialog, ui.card().classes("ll-dialog p-5 gap-3").style(
        "width: 1020px; max-width: 95vw;"
    ):
        @ui.refreshable
        def wizard_body() -> None:
            app_name = str(state["cluster"].get("app_name") or "Application")
            n_total = len(state["triage_rows"])
            step = int(state["step"])

            # Header
            with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b flex-nowrap"):
                with ui.row().classes("items-center gap-2 min-w-0"):
                    ui.icon("dynamic_feed", size="18px").classes("ll-text-accent shrink-0")
                    ui.label(
                        f"Resolve Duplicate Cases — {app_name} ({n_total} {'case' if n_total == 1 else 'cases'})"
                    ).classes("text-base font-semibold ll-text truncate")
                ui.button(icon="close", on_click=dialog.close).props("flat round dense size=sm").classes("ll-btn-ghost")

            # 3-Step Indicator Bar
            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                for s_idx, s_lbl in (
                    (1, "1. Inspect & Select"),
                    (2, "2. Choose Action"),
                    (3, "3. Preview & Apply"),
                ):
                    if s_idx == step:
                        cls = "ll-badge ll-badge-info font-semibold text-xs px-2.5 py-0.5"
                    elif s_idx < step:
                        cls = "ll-badge ll-badge-ok text-xs px-2.5 py-0.5"
                    else:
                        cls = "ll-badge ll-badge-neutral text-xs px-2.5 py-0.5 opacity-70"
                    ui.label(s_lbl).classes(cls)
                    if s_idx < 3:
                        ui.icon("chevron_right", size="14px").classes("ll-text-subtle")

            if state.get("status_banner"):
                with ui.row().classes("w-full items-center gap-2 px-3 py-1.5 ll-badge ll-badge-ok text-xs"):
                    ui.icon("check_circle", size="15px")
                    ui.label(str(state["status_banner"]))

            # -----------------------------------------------------------------
            # STEP 1: INSPECT & SELECT
            # -----------------------------------------------------------------
            if step == 1:
                checked = _checked_rows()
                hint = compute_cluster_similarity_hint(checked)

                # Similarity Hint Banner (strictly read-only guidance)
                hint_cls = (
                    "ll-badge-info"
                    if hint["kind"] == "likely_repeat"
                    else ("ll-badge-warn" if hint["kind"] == "likely_distinct" else "ll-badge-neutral")
                )
                hint_icon = (
                    "merge_type"
                    if hint["kind"] == "likely_repeat"
                    else ("tune" if hint["kind"] == "likely_distinct" else "info")
                )
                with ui.row().classes(f"w-full items-center gap-2 px-3 py-2 ll-badge {hint_cls} text-xs"):
                    ui.icon(hint_icon, size="16px").classes("shrink-0")
                    ui.label(str(hint["message"])).classes("leading-snug")

                # Select All / None quick controls
                with ui.row().classes("w-full items-center justify-between text-xs"):
                    ui.label(
                        f"{len(checked)} of {n_total} selected — uncheck cases to resolve a subset first"
                    ).classes("ll-text-muted")
                    with ui.row().classes("items-center gap-1.5"):
                        ui.button(
                            "Select All",
                            color=None,
                            on_click=lambda: (
                                state.__setitem__("selected_ids", {int(r["case_id"]) for r in state["triage_rows"]}),
                                wizard_body.refresh(),
                            ),
                        ).props("dense flat no-caps").classes("ll-btn-ghost text-[0.7rem] px-1.5")
                        ui.button(
                            "Clear",
                            color=None,
                            on_click=lambda: (
                                state.__setitem__("selected_ids", set()),
                                wizard_body.refresh(),
                            ),
                        ).props("dense flat no-caps").classes("ll-btn-ghost text-[0.7rem] px-1.5")

                # Compact side-by-side comparison table
                with ui.column().classes("w-full ll-panel overflow-y-auto max-h-[46vh] gap-0"):
                    with ui.element("div").classes(
                        "w-full grid items-center gap-2 px-2.5 py-1.5 ll-surface-inset ll-divider-b text-[0.68rem] font-semibold ll-text-muted"
                    ).style("grid-template-columns: 28px 108px 54px 40px 76px 76px 66px 58px 1fr 165px;"):
                        ui.label("")
                        ui.label("Case")
                        ui.label("Time")
                        ui.label("Runs")
                        ui.label("Display FPS")
                        ui.label("Present FPS")
                        ui.label("P99 FT")
                        ui.label("GPU W")
                        ui.label("Detected Sync / Cap")
                        ui.label("Run Note")

                    for row in state["triage_rows"]:
                        cid = int(row["case_id"])
                        is_chk = cid in state["selected_ids"]

                        def _on_chk(e: Any, xid: int = cid) -> None:
                            if bool(e.value):
                                state["selected_ids"].add(xid)
                            else:
                                state["selected_ids"].discard(xid)
                            # Keep recommended action sensible as user narrows selection
                            h_now = compute_cluster_similarity_hint(_checked_rows())
                            if h_now.get("suggested_action") == "merge" and len(state["selected_ids"]) >= 2:
                                state["action"] = "merge"
                            elif h_now.get("suggested_action") == "differentiate":
                                state["action"] = "differentiate"
                            elif len(state["selected_ids"]) < 2:
                                state["action"] = "differentiate"
                            wizard_body.refresh()

                        with ui.element("div").classes(
                            "w-full grid items-center gap-2 px-2.5 py-1.5 ll-divider-b last:border-b-0 text-xs"
                        ).style("grid-template-columns: 28px 108px 54px 40px 76px 76px 66px 58px 1fr 165px;"):
                            ui.checkbox(value=is_chk, on_change=_on_chk).props("dense")
                            with ui.row().classes("items-center gap-1 min-w-0 flex-nowrap"):
                                ui.label(f"#{cid}").classes("ll-num font-semibold ll-text shrink-0")
                                if str(row.get("created_via") or "").lower() == "quick_capture":
                                    ui.label("Quick").classes("ll-tag ll-tag-neutral text-[0.6rem] shrink-0")
                            ui.label(row.get("captured_str") or "—").classes("ll-num text-[0.72rem] ll-text-muted")
                            ui.label(str(int(row.get("run_count") or 0))).classes("ll-num text-[0.72rem] ll-text")
                            ui.label(_fmt_num(row.get("display_fps"), 1)).classes("ll-num font-semibold ll-text")
                            ui.label(_fmt_num(row.get("present_fps"), 1)).classes("ll-num ll-text-muted")
                            ui.label(_fmt_num(row.get("p99_ft_ms"), 2, " ms")).classes("ll-num ll-text-muted")
                            ui.label(_fmt_num(row.get("gpu_power_w"), 0, " W")).classes("ll-num ll-text-muted")
                            det_lbl = str(row.get("detected_label") or "").strip()
                            if det_lbl:
                                det_tip = " · ".join(str(x) for x in (row.get("detected_evidence") or ()))
                                ui.label(det_lbl).classes(
                                    "ll-badge ll-badge-info ll-num text-[0.65rem] truncate"
                                ).tooltip(det_tip or det_lbl)
                            else:
                                ui.label("Uncapped / VRR").classes("text-[0.68rem] ll-text-subtle")
                            note_txt = str(row.get("run_note") or "").strip()
                            ui.label(note_txt or "—").classes(
                                "text-[0.7rem] truncate " + ("ll-text" if note_txt else "ll-text-subtle")
                            ).tooltip(note_txt or "No run note")

                # Footer Step 1
                with ui.row().classes("w-full items-center justify-between pt-2 ll-divider-t"):
                    def _do_dismiss() -> None:
                        ckey = str(state["cluster"].get("cluster_key") or "")
                        if ckey:
                            services.dismiss_duplicate_cluster(project_id, ckey)
                            if on_dismissed is not None:
                                on_dismissed(ckey)
                        dialog.close()
                        ui.notify("Cluster dismissed (re-appears automatically if another identical case is captured).", type="info")

                    with ui.row().classes("items-center gap-2"):
                        ui.button("Cancel", color=None, on_click=dialog.close).props("flat no-caps dense").classes("ll-btn-ghost text-xs px-2.5")
                        ui.button(
                            "Keep Separate (Dismiss)",
                            color=None,
                            on_click=_do_dismiss,
                        ).props("flat no-caps dense").classes("ll-btn-ghost text-xs ll-text-subtle px-2")

                    def _go_step2() -> None:
                        if not state["selected_ids"]:
                            return
                        sel_sorted = sorted(state["selected_ids"])
                        if state["merge_target_id"] not in state["selected_ids"]:
                            state["merge_target_id"] = sel_sorted[0]
                        if len(sel_sorted) < 2:
                            state["action"] = "differentiate"
                        state["status_banner"] = None
                        state["step"] = 2
                        wizard_body.refresh()

                    next_btn = ui.button(
                        "Next: Choose Action →",
                        color=None,
                        on_click=_go_step2,
                    ).props("no-caps dense").classes("ll-btn-primary text-xs px-3.5")
                    if not checked:
                        next_btn.disable()

            # -----------------------------------------------------------------
            # STEP 2: CHOOSE ACTION (MERGE OR DIFFERENTIATE)
            # -----------------------------------------------------------------
            elif step == 2:
                checked = _checked_rows()
                can_merge = len(checked) >= 2
                if not can_merge and state["action"] == "merge":
                    state["action"] = "differentiate"
                hint = compute_cluster_similarity_hint(checked)

                # Action choice cards
                with ui.grid(columns=2).classes("w-full gap-2.5"):
                    for act_key, act_title, act_desc, enabled in (
                        (
                            "merge",
                            "Merge Selected Into One Case",
                            "Combine repeat runs chronologically under one case and remove emptied duplicates.",
                            can_merge,
                        ),
                        (
                            "differentiate",
                            "Differentiate Selected Cases",
                            "Pick the varying factor column(s) and assign distinct metadata per case.",
                            len(checked) >= 1,
                        ),
                    ):
                        is_sel_act = state["action"] == act_key
                        is_rec = hint.get("suggested_action") == act_key
                        card_cls = "ll-panel p-3 gap-1 cursor-pointer"
                        if not enabled:
                            card_cls += " opacity-45"
                        card_style = (
                            "border: 1px solid var(--ll-accent); background: rgba(56, 189, 248, 0.08);"
                            if is_sel_act
                            else ""
                        )

                        def _pick_act(k: str = act_key, ok: bool = enabled) -> None:
                            if not ok:
                                return
                            state["action"] = k
                            wizard_body.refresh()

                        with ui.column().classes(card_cls).style(card_style).on("click", _pick_act):
                            with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
                                with ui.row().classes("items-center gap-1.5"):
                                    ui.icon(
                                        "radio_button_checked" if is_sel_act else "radio_button_unchecked",
                                        size="16px",
                                    ).classes("ll-text-accent" if is_sel_act else "ll-text-subtle")
                                    ui.label(act_title).classes("text-xs font-semibold ll-text")
                                if is_rec and enabled:
                                    ui.label("Suggested").classes("ll-badge ll-badge-info text-[0.6rem]")
                            ui.label(act_desc).classes("text-[0.7rem] ll-text-muted pl-5")

                # --- Branch A: Merge ---
                if state["action"] == "merge" and can_merge:
                    with ui.column().classes("w-full ll-panel p-3 gap-2"):
                        ui.label("Select Target Case (keeps its ID & metadata)").classes("ll-section-label")
                        tgt_opts = {}
                        for r in checked:
                            cid = int(r["case_id"])
                            n_r = int(r.get("run_count") or 0)
                            fps_s = _fmt_num(r.get("display_fps"), 1, " FPS")
                            nt = str(r.get("run_note") or "").strip()
                            lbl = f"#{cid} · {n_r} {'run' if n_r == 1 else 'runs'} · {fps_s}"
                            if nt:
                                lbl += f" · \"{nt[:32]}\""
                            tgt_opts[cid] = lbl
                        if state["merge_target_id"] not in tgt_opts:
                            state["merge_target_id"] = next(iter(tgt_opts))
                        ui.radio(
                            tgt_opts,
                            value=state["merge_target_id"],
                            on_change=lambda e: (
                                state.__setitem__("merge_target_id", int(e.value)),
                                wizard_body.refresh(),
                            ),
                        ).props("dense").classes("text-xs")
                        ui.label(
                            f"All runs, frame/PSO series, HWiNFO telemetry, and notes move chronologically onto "
                            f"#{state['merge_target_id']}; emptied duplicate cases are removed."
                        ).classes("text-[0.7rem] ll-text-subtle pt-1")

                # --- Branch B: Differentiate ---
                else:
                    has_any_suggestion = any(
                        (r.get("suggested_vsync_db") is not None or r.get("suggested_cap_fps") is not None)
                        for r in checked
                    )

                    def _apply_detected_suggestions() -> None:
                        added_vs = False
                        added_cap = False
                        for r in checked:
                            cid = int(r["case_id"])
                            d = state["draft"][cid]
                            if r.get("suggested_vsync_db"):
                                d["tested_v_sync_condition"] = r["suggested_vsync_db"]
                                added_vs = True
                            if r.get("suggested_cap_fps") is not None:
                                d["tested_framerate_cap"] = int(r["suggested_cap_fps"])
                                added_cap = True
                        if added_vs:
                            state["active_factors"].add("vsync")
                        if added_cap:
                            state["active_factors"].add("fps_cap")
                        state["suggestions_applied"] = True
                        wizard_body.refresh()

                    with ui.column().classes("w-full ll-panel p-3 gap-2.5"):
                        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                            ui.label("Select Varying Factor Column(s)").classes("ll-section-label")
                            if has_any_suggestion:
                                ui.button(
                                    "Apply Detected Suggestions",
                                    icon="auto_fix_high",
                                    color=None,
                                    on_click=_apply_detected_suggestions,
                                ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5").tooltip(
                                    "Pre-fill editable V-Sync / Framerate Cap values from Stage 1.5 telemetry heuristics"
                                )

                        # Multi-select factor chips
                        with ui.row().classes("w-full items-center gap-1.5 flex-wrap"):
                            for f_key, f_lbl, f_tip in _FACTOR_DEFS:
                                is_on = f_key in state["active_factors"]

                                def _toggle_factor(fk: str = f_key) -> None:
                                    if fk in state["active_factors"]:
                                        state["active_factors"].discard(fk)
                                    else:
                                        state["active_factors"].add(fk)
                                    wizard_body.refresh()

                                btn_cls = (
                                    "ll-btn-primary text-[0.7rem] px-2 py-0.5 min-h-0"
                                    if is_on
                                    else "ll-btn-secondary text-[0.7rem] px-2 py-0.5 min-h-0"
                                )
                                ui.button(f_lbl, color=None, on_click=_toggle_factor).props(
                                    "dense no-caps"
                                ).classes(btn_cls).tooltip(f_tip)

                        if "note" in state["active_factors"]:
                            ui.label(
                                "Note: Run notes improve card readability, but structured fields are required to separate duplicate signatures."
                            ).classes("text-[0.68rem] ll-text-warning")

                        if "scene" in state["active_factors"]:
                            with ui.row().classes("w-full items-center justify-end"):
                                def _on_scene_created(_new_sid: int, _aid: int) -> None:
                                    fresh_rd = services.get_reference_data()
                                    ref_local["application_scenes"] = fresh_rd.get("application_scenes") or []
                                    wizard_body.refresh()

                                ui.button(
                                    "+ New Scene",
                                    color=None,
                                    on_click=lambda: open_inline_new_scene_dialog(
                                        ref_local,
                                        default_app_id=_app_id_for_cluster(),
                                        on_created=_on_scene_created,
                                    ),
                                ).props("dense no-caps").classes("ll-btn-secondary text-[0.68rem] px-2")

                        if "setting_override" in state["active_factors"]:
                            ui.input(
                                "Tracked Setting Key (e.g. ray_tracing, shadow_quality)",
                                value=str(state.get("override_key") or ""),
                                on_change=lambda e: state.__setitem__("override_key", str(e.value or "").strip()),
                            ).props("dense outlined").classes("w-72 text-xs")

                        if not state["active_factors"]:
                            ui.label(
                                "Toggle one or more factor chips above (or click 'Apply Detected Suggestions') to edit per-case values inline."
                            ).classes("text-xs ll-text-subtle py-2")
                        else:
                            preset_o = _preset_opts() if "preset" in state["active_factors"] else {}
                            scene_o = _scene_opts() if "scene" in state["active_factors"] else {}
                            ver_o = _version_opts() if "version_driver" in state["active_factors"] else {}
                            tech_o = _tech_opts() if "pipeline" in state["active_factors"] else {}
                            cp_opts_by_dom = (
                                {dom: _domain_profile_opts(dom) for dom in COMPONENT_DOMAIN_ORDER}
                                if "component_profiles" in state["active_factors"]
                                else {}
                            )

                            with ui.column().classes("w-full overflow-y-auto max-h-[34vh] gap-2 pr-1"):
                                for r in checked:
                                    cid = int(r["case_id"])
                                    d = state["draft"][cid]
                                    with ui.column().classes("w-full ll-surface-inset ll-border p-2 gap-1.5").style(
                                        "border-radius: 3px;"
                                    ):
                                        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                                            with ui.row().classes("items-center gap-2"):
                                                ui.label(f"#{cid}").classes("ll-num text-xs font-semibold ll-text")
                                                ui.label(_fmt_num(r.get("display_fps"), 1, " FPS")).classes(
                                                    "ll-num text-[0.7rem] ll-text-muted"
                                                )
                                                if r.get("detected_label"):
                                                    ui.label(str(r["detected_label"])).classes(
                                                        "ll-badge ll-badge-info text-[0.62rem]"
                                                    )
                                            if r.get("run_note"):
                                                ui.label(f"Note: {r['run_note']}").classes(
                                                    "text-[0.68rem] ll-text-subtle truncate max-w-[320px]"
                                                )

                                        with ui.row().classes("w-full items-start gap-2 flex-wrap"):
                                            if "vsync" in state["active_factors"]:
                                                ui.select(
                                                    _WIZARD_VSYNC_OPTS,
                                                    value=d.get("tested_v_sync_condition"),
                                                    label="V-Sync",
                                                    on_change=lambda e, xid=cid: (
                                                        state["draft"][xid].__setitem__("tested_v_sync_condition", e.value),
                                                        state["draft"][xid].__setitem__(
                                                            "tested_v_sync_provider",
                                                            None if e.value in (None, "OFF") else state["draft"][xid].get("tested_v_sync_provider"),
                                                        ),
                                                        wizard_body.refresh(),
                                                    ),
                                                ).props("dense outlined").classes("w-36")
                                                vp_sel = ui.select(
                                                    _WIZARD_VSYNC_PROV_OPTS,
                                                    value=d.get("tested_v_sync_provider"),
                                                    label="V-Sync Prov",
                                                    on_change=lambda e, xid=cid: state["draft"][xid].__setitem__(
                                                        "tested_v_sync_provider", e.value
                                                    ),
                                                ).props("dense outlined").classes("w-28")
                                                if d.get("tested_v_sync_condition") in (None, "OFF"):
                                                    vp_sel.disable()

                                            if "fps_cap" in state["active_factors"]:
                                                with ui.column().classes("gap-0.5"):
                                                    ui.number(
                                                        "Framerate Cap",
                                                        value=d.get("tested_framerate_cap"),
                                                        min=0,
                                                        placeholder="Blank=Unspec · 0=Uncapped",
                                                        on_change=lambda e, xid=cid: (
                                                            state["draft"][xid].__setitem__(
                                                                "tested_framerate_cap",
                                                                _parse_optional_cap(e.value),
                                                            ),
                                                        ),
                                                    ).props("dense outlined").classes("w-44 ll-num")
                                                    note_hint = r.get("note_cap_hint")
                                                    cur_cap = d.get("tested_framerate_cap")
                                                    if note_hint is not None and cur_cap != note_hint:
                                                        with ui.row().classes("items-center gap-1"):
                                                            ui.label(
                                                                f"Note says {note_hint} FPS"
                                                            ).classes("text-[0.64rem] ll-text-warning")
                                                            ui.button(
                                                                f"Use {note_hint}",
                                                                color=None,
                                                                on_click=lambda xid=cid, nh=note_hint: (
                                                                    state["draft"][xid].__setitem__("tested_framerate_cap", int(nh)),
                                                                    wizard_body.refresh(),
                                                                ),
                                                            ).props("dense flat no-caps").classes(
                                                                "ll-btn-ghost text-[0.64rem] px-1 min-h-0"
                                                            )
                                                ui.select(
                                                    _WIZARD_CAP_PROV_OPTS,
                                                    value=d.get("tested_framerate_cap_provider"),
                                                    label="Cap Prov",
                                                    on_change=lambda e, xid=cid: state["draft"][xid].__setitem__(
                                                        "tested_framerate_cap_provider", e.value
                                                    ),
                                                ).props("dense outlined").classes("w-28")

                                            if "vrr" in state["active_factors"]:
                                                ui.select(
                                                    _WIZARD_VRR_OPTS,
                                                    value=d.get("tested_vrr_condition"),
                                                    label="VRR",
                                                    on_change=lambda e, xid=cid: state["draft"][xid].__setitem__(
                                                        "tested_vrr_condition", e.value
                                                    ),
                                                ).props("dense outlined").classes("w-32")

                                            if "preset" in state["active_factors"]:
                                                ui.select(
                                                    preset_o,
                                                    value=d.get("application_preset_id"),
                                                    label="Preset",
                                                    on_change=lambda e, xid=cid: state["draft"][xid].__setitem__(
                                                        "application_preset_id", e.value
                                                    ),
                                                ).props("dense outlined").classes("w-40")

                                            if "scene" in state["active_factors"]:
                                                ui.select(
                                                    scene_o,
                                                    value=d.get("scene_id"),
                                                    label="Scene",
                                                    on_change=lambda e, xid=cid: state["draft"][xid].__setitem__(
                                                        "scene_id", e.value
                                                    ),
                                                ).props("dense outlined").classes("w-44")

                                            if "pipeline" in state["active_factors"]:
                                                ui.select(
                                                    tech_o,
                                                    value=list(d.get("tech_config_ids") or ()),
                                                    multiple=True,
                                                    label="Pipeline Stages",
                                                    on_change=lambda e, xid=cid: state["draft"][xid].__setitem__(
                                                        "tech_config_ids",
                                                        [int(v) for v in (e.value or ()) if v is not None],
                                                    ),
                                                ).props("dense outlined use-chips").classes("w-64")

                                            if "component_profiles" in state["active_factors"]:
                                                for dom, dlbl in (
                                                    ("motherboard", "MB"),
                                                    ("ram", "RAM"),
                                                    ("cpu", "CPU"),
                                                    ("gpu", "GPU"),
                                                ):
                                                    ui.select(
                                                        cp_opts_by_dom[dom],
                                                        value=(d.get("component_profile_ids") or {}).get(dom),
                                                        label=dlbl,
                                                        on_change=lambda e, xid=cid, dm=dom: state["draft"][xid][
                                                            "component_profile_ids"
                                                        ].__setitem__(dm, e.value),
                                                    ).props("dense outlined").classes("w-36")

                                            if "setting_override" in state["active_factors"]:
                                                ui.input(
                                                    f"Value ({state.get('override_key') or 'key'})",
                                                    value=str(d.get("override_val") or ""),
                                                    on_change=lambda e, xid=cid: state["draft"][xid].__setitem__(
                                                        "override_val", str(e.value or "")
                                                    ),
                                                ).props("dense outlined").classes("w-40")

                                            if "version_driver" in state["active_factors"]:
                                                ui.select(
                                                    ver_o,
                                                    value=d.get("application_version_id"),
                                                    label="Version",
                                                    on_change=lambda e, xid=cid: state["draft"][xid].__setitem__(
                                                        "application_version_id", e.value
                                                    ),
                                                ).props("dense outlined").classes("w-32")
                                                ui.input(
                                                    "GPU Driver",
                                                    value=str(d.get("gpu_driver_version") or ""),
                                                    on_change=lambda e, xid=cid: state["draft"][xid].__setitem__(
                                                        "gpu_driver_version", str(e.value or "").strip() or None
                                                    ),
                                                ).props("dense outlined").classes("w-32 ll-num")

                                            if "note" in state["active_factors"]:
                                                ui.input(
                                                    "Run Note",
                                                    value=str(d.get("note") or ""),
                                                    on_change=lambda e, xid=cid: state["draft"][xid].__setitem__(
                                                        "note", str(e.value or "")
                                                    ),
                                                ).props("dense outlined").classes("w-52")

                # Footer Step 2
                with ui.row().classes("w-full items-center justify-between pt-2 ll-divider-t"):
                    ui.button(
                        "← Back",
                        color=None,
                        on_click=lambda: (state.__setitem__("step", 1), wizard_body.refresh()),
                    ).props("flat no-caps dense").classes("ll-btn-ghost text-xs px-2.5")

                    def _go_step3() -> None:
                        if state["action"] == "differentiate":
                            upds = _build_sparse_differentiate_updates()
                            if not upds:
                                ui.notify("Edit at least one field before previewing.", type="warning")
                                return
                        state["step"] = 3
                        wizard_body.refresh()

                    ui.button(
                        "Next: Preview →",
                        color=None,
                        on_click=_go_step3,
                    ).props("no-caps dense").classes("ll-btn-primary text-xs px-3.5")

            # -----------------------------------------------------------------
            # STEP 3: PREVIEW & ATOMIC COMMIT
            # -----------------------------------------------------------------
            else:
                checked = _checked_rows()
                if state["action"] == "merge":
                    tgt_id = int(state["merge_target_id"])
                    src_ids = [int(r["case_id"]) for r in checked if int(r["case_id"]) != tgt_id]
                    all_runs_merged: list[dict[str, Any]] = []
                    moved_runs = 0
                    for r in checked:
                        cid = int(r["case_id"])
                        for rr in (r.get("runs") or ()):
                            all_runs_merged.append({**rr, "source_case_id": cid})
                            if cid != tgt_id:
                                moved_runs += 1
                    all_runs_merged.sort(key=lambda x: (str(x.get("run_timestamp") or ""), int(x["id"])))

                    with ui.column().classes("w-full ll-panel p-3 gap-2"):
                        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                            ui.label(
                                f"Merge Preview — Case #{tgt_id} ({len(all_runs_merged)} total runs, +{moved_runs} moved)"
                            ).classes("ll-section-label")
                            ui.label(
                                "Deleting: " + ", ".join(f"#{s}" for s in src_ids)
                            ).classes("ll-badge ll-badge-warn ll-num text-[0.68rem]")

                        with ui.column().classes("w-full ll-surface-inset ll-border max-h-[34vh] overflow-y-auto gap-0"):
                            for seq_i, rr in enumerate(all_runs_merged, start=1):
                                with ui.row().classes(
                                    "w-full items-center justify-between gap-2 px-2.5 py-1.5 ll-divider-b last:border-b-0 text-xs flex-nowrap"
                                ):
                                    with ui.row().classes("items-center gap-2 min-w-0 flex-nowrap"):
                                        ui.label(f"Run {seq_i}").classes("ll-num font-semibold ll-text-accent shrink-0")
                                        ui.label(f"(from #{rr['source_case_id']})").classes("ll-num text-[0.68rem] ll-text-subtle shrink-0")
                                        ui.label(str(rr.get("run_timestamp") or "")).classes("ll-num text-[0.68rem] ll-text-muted shrink-0")
                                    with ui.row().classes("items-center gap-2 shrink-0"):
                                        ui.label(_fmt_num(rr.get("avg_fps"), 1, " FPS")).classes("ll-num font-semibold ll-text")
                                        if rr.get("note"):
                                            ui.label(str(rr["note"])).classes("text-[0.68rem] ll-text-muted truncate max-w-[200px]")

                    remaining_after = [
                        cid for cid in state["cluster_case_ids"] if cid not in src_ids
                    ]
                    if len(remaining_after) >= 2:
                        with ui.row().classes("w-full items-center gap-2 px-3 py-1.5 ll-badge ll-badge-info text-xs"):
                            ui.icon("info", size="15px")
                            ui.label(
                                f"After merging, {len(remaining_after)} cases ({', '.join(f'#{c}' for c in remaining_after)}) "
                                f"will still share this signature — you can resolve them next."
                            )

                else:
                    upds = _build_sparse_differentiate_updates()
                    cluster_tcs = [
                        all_cases_by_id[cid]
                        for cid in state["cluster_case_ids"]
                        if cid in all_cases_by_id
                    ]
                    prev = build_differentiate_preview(
                        cluster_tcs,
                        upds,
                        ref_data=ref_local,
                        dark_mode=dark_mode,
                    )

                    if prev["fully_resolved"]:
                        with ui.row().classes("w-full items-center gap-2 px-3 py-1.5 ll-badge ll-badge-ok text-xs"):
                            ui.icon("check_circle", size="15px")
                            ui.label("Cluster fully resolved — every case will have a distinct experiment signature.")
                    else:
                        rem_desc = "; ".join(
                            " & ".join(f"#{c}" for c in cl["case_ids"])
                            for cl in prev["remaining_clusters"]
                        )
                        with ui.row().classes("w-full items-center gap-2 px-3 py-1.5 ll-badge ll-badge-warn text-xs"):
                            ui.icon("warning_amber", size="15px")
                            ui.label(f"{rem_desc} will still match — you can resolve them next.")

                    with ui.column().classes("w-full ll-panel p-3 gap-2"):
                        ui.label("Resulting Outliner Card Labels & Pills").classes("ll-section-label")
                        with ui.column().classes("w-full ll-surface-inset ll-border max-h-[34vh] overflow-y-auto gap-0"):
                            for sim_tc in prev["simulated_cases"]:
                                cid = int(sim_tc["id"])
                                pills = list(prev["case_pills"].get(cid) or ())
                                if not pills:
                                    fb = build_quick_capture_fallback_pill(sim_tc)
                                    if fb is not None:
                                        pills = [fb]
                                changed_badge = cid in upds
                                with ui.row().classes(
                                    "w-full items-center justify-between gap-2 px-2.5 py-2 ll-divider-b last:border-b-0 flex-wrap"
                                ):
                                    with ui.row().classes("items-center gap-2 flex-wrap"):
                                        ui.label(f"#{cid}").classes("ll-num text-xs font-semibold ll-text")
                                        _render_preview_pills(pills)
                                    if changed_badge:
                                        ui.label("Updated").classes("ll-badge ll-badge-info text-[0.62rem]")
                                    else:
                                        ui.label("Unchanged").classes("ll-badge ll-badge-neutral text-[0.62rem]")

                # Footer Step 3
                with ui.row().classes("w-full items-center justify-between pt-2 ll-divider-t"):
                    ui.button(
                        "← Back",
                        color=None,
                        on_click=lambda: (state.__setitem__("step", 2), wizard_body.refresh()),
                    ).props("flat no-caps dense").classes("ll-btn-ghost text-xs px-2.5")

                    def _apply_changes() -> None:
                        try:
                            if state["action"] == "merge":
                                tgt_id = int(state["merge_target_id"])
                                src_ids = [int(r["case_id"]) for r in _checked_rows() if int(r["case_id"]) != tgt_id]
                                res = services.merge_cases(tgt_id, src_ids)
                                receipt = {
                                    "action": "merge",
                                    "target_case_id": tgt_id,
                                    "deleted_case_ids": list(src_ids),
                                    "updated_case_ids": [tgt_id],
                                    "result": res,
                                }
                                summary_msg = (
                                    f"Merged {', '.join(f'#{s}' for s in src_ids)} into #{tgt_id} "
                                    f"({res['total_runs']} total runs)"
                                )
                            else:
                                upds = _build_sparse_differentiate_updates()
                                res = services.differentiate_cases(upds)
                                receipt = {
                                    "action": "differentiate",
                                    "deleted_case_ids": [],
                                    "updated_case_ids": list(res["updated_case_ids"]),
                                    "result": res,
                                }
                                summary_msg = f"Updated {len(res['updated_case_ids'])} case(s)"
                        except Exception as exc:
                            ui.notify(f"Failed applying changes: {exc}", type="negative")
                            return

                        # Notify Workbench to refresh Outliner & selection/arming safely
                        on_resolved(receipt)

                        # Check if a subset of the original cluster still collides
                        fresh_cases, _ = services.list_test_cases_with_stats(project_id)
                        all_cases_by_id.clear()
                        for fc in fresh_cases:
                            all_cases_by_id[int(fc["id"])] = dict(fc)

                        deleted_set = set(receipt["deleted_case_ids"])
                        surviving_ids = [
                            cid for cid in state["cluster_case_ids"] if cid not in deleted_set and cid in all_cases_by_id
                        ]
                        surviving_cases = [all_cases_by_id[cid] for cid in surviving_ids]
                        rem_clusters = find_duplicate_case_clusters(
                            surviving_cases,
                            require_quick_capture=False,
                        )
                        if rem_clusters:
                            next_cl = rem_clusters[0]
                            state["cluster"] = next_cl
                            state["cluster_case_ids"] = list(next_cl["case_ids"])
                            state["step"] = 1
                            state["status_banner"] = (
                                f"{summary_msg} — {len(next_cl['case_ids'])} cases remain in this cluster."
                            )
                            _load_triage_rows()
                            wizard_body.refresh()
                            ui.notify(summary_msg, type="positive")
                        else:
                            dialog.close()
                            ui.notify(f"{summary_msg} — duplicate cluster resolved!", type="positive")

                    ui.button(
                        "Apply Changes",
                        icon="check",
                        color=None,
                        on_click=_apply_changes,
                    ).props("no-caps dense").classes("ll-btn-primary text-xs px-4")

        wizard_body()
    dialog.open()
