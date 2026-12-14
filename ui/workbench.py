from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any, Callable

from nicegui import ui
import numpy as np

from capture.watcher import CaptureManager
import services
from stats import compute_project_omnibus
from ui.case_dialog import open_case_dialog
from ui.echart_helpers import (
    build_group_range_option,
    build_group_tradeoff_option,
    build_sd_reference_overlays,
    compute_y_bounds,
    echart_category_axis,
    echart_palette,
    echart_tooltip,
    echart_value_axis,
)
from ui.helpers import (
    bar_color_for_case,
    build_osltt_label,
    confirm_dialog,
    copy_to_clipboard,
    create_hidden_uploader,
    extract_stage_facet_tokens,
    fg_stages_for_case,
    fg_title,
    fmt,
    fmt_p,
    format_cap,
    get_common_project_props,
    has_reprojection_warp,
    latency_source_pill,
    render_matching_sources_banner,
    render_pipeline_tech_tags,
    short_run_label,
)


_MAX_INLINE_SAMPLES = 250


def _ensure_wb_state(ui_state: dict[str, Any], project_id: int) -> dict[str, Any]:
    wb = ui_state.setdefault(
        "wb",
        {
            "project_id": project_id,
            "group_by": "app-cap-tech",
            "search": "",
            "facets_open": False,
            "active_facets": {},
            "collapsed_groups": set(),
            "collapsed_cases": set(),
            "group_chart_mode": "bars",
            "tradeoff_x_metric": "fps",
            "case_chart_mode": "boxplot",
            "sel": {"level": 1, "group_key": None, "case_id": None, "run_id": None},
        },
    )
    if wb.get("project_id") != project_id:
        wb["project_id"] = project_id
        wb["active_facets"] = {}
        wb["collapsed_groups"] = set()
        wb["collapsed_cases"] = set()
        wb["sel"] = {"level": 1, "group_key": None, "case_id": None, "run_id": None}
    return wb


_PATTERN_FACET_LABEL = {
    "sawtooth_drift": "Phase Drift",
    "bimodal": "Bimodal",
    "spikes": "Spikes",
    "regime_shift": "Regime Shift",
    "stable": "Stable",
}

_PATTERN_BADGE_SPEC = {
    "sawtooth_drift": ("ll-badge-warn", "timeline", "Phase Drift"),
    "bimodal": ("ll-badge-info", "compare_arrows", "Bimodal"),
    "spikes": ("ll-badge-warn", "bolt", "Spikes"),
    "regime_shift": ("ll-badge-warn", "trending_up", "Regime Shift"),
    "stable": ("ll-badge-ok", "check_circle", "Stable"),
    "insufficient_data": ("ll-badge-neutral", "hourglass_empty", "Insufficient Data"),
}


def _render_pattern_badge(pat: dict[str, Any] | None) -> None:
    if not pat:
        return
    code = str(pat.get("code") or "")
    if code not in _PATTERN_BADGE_SPEC or code == "insufficient_data":
        return
    cls, icon_name, short_lbl = _PATTERN_BADGE_SPEC[code]
    metric = str(pat.get("short_metric") or "").strip()
    text = f"{short_lbl} · {metric}" if metric else short_lbl
    with ui.row().classes(f"ll-badge {cls} ll-num items-center gap-1").tooltip(pat.get("tooltip") or text):
        ui.icon(icon_name, size="13px")
        ui.label(text)


def _case_facet_values(tc: dict[str, Any]) -> dict[str, set[str]]:
    """Extract atomic facet tokens for a test case (OR within group, AND across groups)."""
    techs: set[str] = set()
    versions: set[str] = set()
    modes: set[str] = set()
    qts: set[str] = set()
    patterns: set[str] = set()
    statuses: set[str] = {str(tc.get("status") or "PLANNED")}

    fg_stages = fg_stages_for_case(tc)
    if not fg_stages:
        techs.add("Baseline")
    else:
        techs.add(fg_title(tc))
        for st in fg_stages:
            toks = extract_stage_facet_tokens(st)
            if "app_version" in toks:
                versions.add(toks["app_version"])
            if "model_version" in toks:
                versions.add(toks["model_version"])
            if "quality_preset" in toks:
                modes.add(toks["quality_preset"])
            if "capture_api" in toks:
                modes.add(toks["capture_api"])
            if "queue_target" in toks:
                qts.add(toks["queue_target"])

    lat_tech = tc.get("tested_latency_reduction_tech")
    if lat_tech:
        for part in str(lat_tech).split(" + "):
            if part.strip():
                techs.add(part.strip())
    elif not fg_stages:
        techs.add("No Lat-Tech")

    if int(tc.get("total_outliers") or 0) > 0:
        statuses.add("Has Outliers")

    pat = tc.get("pattern")
    if isinstance(pat, dict):
        p_lbl = _PATTERN_FACET_LABEL.get(str(pat.get("code") or ""))
        if p_lbl:
            patterns.add(p_lbl)

    return {
        "tech": techs,
        "version": versions,
        "mode": modes,
        "qt": qts,
        "pattern": patterns,
        "status": statuses,
    }


def _build_facet_catalog(cases: list[dict[str, Any]]) -> list[tuple[str, str, list[str]]]:
    buckets: dict[str, set[str]] = {
        "tech": set(),
        "version": set(),
        "mode": set(),
        "qt": set(),
        "pattern": set(),
        "status": set(),
    }
    for tc in cases:
        fv = _case_facet_values(tc)
        for k, vals in fv.items():
            buckets[k].update(vals)

    specs = [
        ("tech", "Technology / Feature"),
        ("version", "Version"),
        ("mode", "Capture / Mode"),
        ("qt", "Queue Target"),
        ("pattern", "Pattern"),
        ("status", "Status"),
    ]
    out: list[tuple[str, str, list[str]]] = []
    for fid, label in specs:
        vals = sorted(buckets[fid])
        if vals:
            out.append((fid, label, vals))
    return out


def _case_matches_filters(
    tc: dict[str, Any],
    active_facets: dict[str, set[str]],
    search_q: str,
) -> bool:
    fv = _case_facet_values(tc)
    for fid, sel_set in active_facets.items():
        if sel_set and not (fv.get(fid, set()) & sel_set):
            return False

    q = search_q.strip().lower()
    if not q:
        return True
    parts = [
        f"#{tc['id']}",
        str(tc.get("tested_app") or ""),
        fg_title(tc),
        str(tc.get("tested_latency_reduction_tech") or ""),
        format_cap(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider")),
        str(tc.get("display_model") or ""),
        str(tc.get("status") or ""),
        " ".join(sorted(fv["version"] | fv["mode"] | fv["qt"])),
        " ".join(rs.get("title", "") for rs in (tc.get("run_summaries") or [])),
    ]
    return q in " ".join(parts).lower()


def _group_cases(cases: list[dict[str, Any]], group_by: str) -> list[dict[str, Any]]:
    groups: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for tc in cases:
        if group_by == "tech-version":
            key = f"tech:{fg_title(tc)}"
            label = fg_title(tc)
        elif group_by == "status":
            st = str(tc.get("status") or "PLANNED")
            key = f"status:{st}"
            label = st
        else:
            cap_str = format_cap(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"))
            vrr_str = "VRR ON" if tc.get("tested_vrr_condition") else "VRR OFF"
            hz = f"{tc['tested_refresh_rate_hz']:g}Hz"
            key = f"{tc['tested_app']}|{cap_str}|{hz}|{vrr_str}"
            label = f"{tc['tested_app']} · {cap_str} · {hz} {vrr_str}"

        if key not in groups:
            groups[key] = {"key": key, "label": label, "cases": []}
        groups[key]["cases"].append(tc)
    return list(groups.values())


def _fps_for_case(tc: dict[str, Any]) -> int | None:
    ms = tc.get("avg_disp_ms") or tc.get("avg_present_ms")
    if ms and float(ms) > 0:
        return int(round(1000.0 / float(ms)))
    return None


def _render_telemetry_cells(cells: list[tuple[str, str, str]]) -> None:
    with ui.element("div").classes("ll-tele-grid"):
        for lbl, val, extra_cls in cells:
            with ui.element("div").classes("ll-tele-cell"):
                ui.label(lbl).classes("ll-tele-label truncate")
                ui.label(val).classes(f"ll-tele-val truncate {extra_cls}").tooltip(val)


def _telemetry_cells_from_run(r: dict[str, Any]) -> list[tuple[str, str, str]]:
    hw, ft, pm_ft = r.get("hw_telemetry"), r.get("frame_time"), r.get("pm_frametime")
    cells: list[tuple[str, str, str]] = []
    if hw:
        gpu_busy = fmt(ft.get("avg_gpu_busy_ms")) if ft else "—"
        cells.append(("GPU Load / Busy", f"{fmt(hw.get('avg_gpu_load_pct'), 1)}% / {gpu_busy} ms", ""))
        cells.append(("GPU W / Temp", f"{fmt(hw.get('avg_gpu_power_w'), 0)}W / {fmt(hw.get('avg_gpu_temp_c'), 1)}°C", ""))
        vram = f"{fmt(hw['avg_vram_used_mb'] / 1024.0, 2)} GB" if hw.get("avg_vram_used_mb") else "—"
        cells.append(("VRAM Used", vram, ""))
        cells.append(("CPU Total / Max", f"{fmt(hw.get('avg_cpu_total_load_pct'), 1)}% / {fmt(hw.get('avg_cpu_core_max_load_pct'), 1)}%", ""))
    if ft:
        cells.append(("Presents Avg/P99", f"{fmt(ft.get('avg_ms_between_presents'))} / {fmt(ft.get('p99_ms_between_presents'))} ms", ""))
        cells.append(("Disp Chg Avg/P99", f"{fmt(ft.get('avg_ms_between_display_change'))} / {fmt(ft.get('p99_ms_between_display_change'))} ms", ""))
    if pm_ft:
        if pm_ft.get("avg_ms_until_displayed") is not None:
            cells.append(("Until Displayed", f"{fmt(pm_ft['avg_ms_until_displayed'])} ms", ""))
        if pm_ft.get("avg_abs_animation_error_ms") is not None:
            cells.append(("Anim Error", f"{fmt(pm_ft['avg_abs_animation_error_ms'], 3)} ms", ""))
        if pm_ft.get("present_mode"):
            cells.append(("Present Mode", str(pm_ft["present_mode"]), "ll-text-accent"))
    return cells


def _open_import_csv_dialog(
    tc: dict[str, Any],
    on_imported: Callable[[int], None],
) -> None:
    """Compact modal for manual OSLTT / PresentMon CSV import into a test case."""
    with ui.dialog() as dlg, ui.card().classes("ll-dialog w-full max-w-md p-5 gap-3"):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            ui.label(f"Import Capture into Case #{tc['id']}").classes("text-base font-semibold ll-text")
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        osltt_label = build_osltt_label(tc)
        with ui.row().classes("w-full items-center justify-between gap-2"):
            ui.label(osltt_label).classes("ll-code-inline truncate flex-1").tooltip(osltt_label)
            ui.button(icon="content_copy", on_click=lambda: copy_to_clipboard(osltt_label)).props(
                "flat round dense size=xs"
            ).classes("ll-btn-ghost").tooltip("Copy OSLTT Label")

        title_in = ui.input("Run Title (optional)", placeholder="Defaults to filename").props("dense outlined").classes("w-full")
        note_in = ui.input("Note (optional)", placeholder="e.g. Run 1").props("dense outlined").classes("w-full")

        def _do_import(importer: Callable[..., int], label: str, raw_bytes: bytes, filename: str) -> None:
            rid = importer(tc["id"], raw_bytes, filename=filename, title=title_in.value or "", note=note_in.value or "")
            ui.notify(f"Imported {label} {filename}", type="positive")
            dlg.close()
            on_imported(rid)

        pick_osltt = create_hidden_uploader(
            accept=".csv",
            on_bytes=lambda b, fn: _do_import(services.import_osltt_bytes, "OSLTT", b, fn),
            error_prefix="OSLTT import failed",
        )
        pick_pm = create_hidden_uploader(
            accept=".csv",
            on_bytes=lambda b, fn: _do_import(services.import_presentmon_bytes, "PresentMon", b, fn),
            error_prefix="PresentMon import failed",
        )

        with ui.row().classes("w-full gap-2 pt-2 ll-divider-t"):
            ui.button("Import OSLTT CSV", icon="upload_file", on_click=pick_osltt).props("dense no-caps").classes(
                "ll-btn-primary text-xs flex-1"
            )
            ui.button("Import PresentMon CSV", icon="upload_file", on_click=pick_pm).props("dense no-caps").classes(
                "ll-btn-secondary text-xs flex-1"
            )

    dlg.open()


def render_workbench(
    proj: dict[str, Any],
    ui_state: dict[str, Any],
    capture_mgr: CaptureManager,
    *,
    on_data_changed: Callable[[], None],
    on_smart_arm: Callable[[int | None], None],
    on_send_to_studio: Callable[[list[int]], None],
) -> None:
    """Render Tab 2: Master-Detail Workbench (355px Hierarchical Outliner + 3-Level ECharts Detail Pane)."""
    wb = _ensure_wb_state(ui_state, int(proj["id"]))
    ref_data = services.get_reference_data()
    cases, omnibus = services.list_test_cases_with_stats(proj["id"])
    if not ui_state.get("last_template") and cases:
        ui_state["last_template"] = dict(cases[-1])

    cases_by_id = {int(c["id"]): c for c in cases}
    facet_catalog = _build_facet_catalog(cases)
    dark_mode = bool(ui_state.get("dark_mode", True))
    pal = echart_palette(dark_mode)

    def get_visible_groups() -> list[dict[str, Any]]:
        filtered = [c for c in cases if _case_matches_filters(c, wb["active_facets"], wb["search"])]
        return _group_cases(filtered, wb["group_by"])

    def active_facet_count() -> int:
        return sum(len(s) for s in wb["active_facets"].values())

    # Validate current selection against active project data
    def normalize_selection() -> None:
        sel = wb["sel"]
        lvl = sel.get("level", 1)
        if lvl == 3:
            tc = cases_by_id.get(sel.get("case_id"))
            if not tc:
                lvl = 1
            elif not any(rs["id"] == sel.get("run_id") for rs in tc.get("run_summaries") or []):
                sel["level"] = 2
                sel["run_id"] = None
                return
        if lvl == 2:
            if sel.get("case_id") not in cases_by_id:
                lvl = 1
        if lvl == 1:
            groups = get_visible_groups()
            if groups:
                if not any(g["key"] == sel.get("group_key") for g in groups):
                    sel["group_key"] = groups[0]["key"]
            else:
                sel["group_key"] = None
            sel["level"] = 1

    normalize_selection()

    def on_case_saved(payload: dict[str, Any]) -> None:
        ui_state["last_template"] = dict(payload)
        on_data_changed()

    def select_level1(group_key: str) -> None:
        wb["sel"] = {"level": 1, "group_key": group_key, "case_id": None, "run_id": None}
        outliner_tree.refresh()
        detail_pane.refresh()

    def select_level2(case_id: int) -> None:
        wb["sel"] = {"level": 2, "group_key": wb["sel"].get("group_key"), "case_id": int(case_id), "run_id": None}
        outliner_tree.refresh()
        detail_pane.refresh()

    def select_level3(case_id: int, run_id: int) -> None:
        wb["collapsed_cases"].discard(int(case_id))
        wb["sel"] = {"level": 3, "group_key": wb["sel"].get("group_key"), "case_id": int(case_id), "run_id": int(run_id)}
        outliner_tree.refresh()
        detail_pane.refresh()

    def discard_run(case_id: int, run_id: int, *, rearm: bool) -> None:
        services.delete_test_run(run_id)
        capture_mgr.forget_run(run_id)
        wb["sel"] = {"level": 2, "group_key": wb["sel"].get("group_key"), "case_id": int(case_id), "run_id": None}
        if rearm:
            on_smart_arm(case_id)
            ui.notify(f"Discarded run & kept Case #{case_id} armed", type="info")
        else:
            ui.notify(f"Discarded run from Case #{case_id}", type="info")
        on_data_changed()

    def delete_case(tc: dict[str, Any]) -> None:
        def _do_delete() -> None:
            if capture_mgr.armed_case_id == tc["id"]:
                capture_mgr.arm_case(None)
            services.delete_test_case(tc["id"])
            if wb["sel"].get("case_id") == tc["id"]:
                wb["sel"] = {"level": 1, "group_key": None, "case_id": None, "run_id": None}
            ui.notify(f"Deleted test case #{tc['id']}", type="info")
            on_data_changed()

        confirm_dialog(
            f'Delete test case #{tc["id"]} ({tc["tested_app"]} · {fg_title(tc)}) and all its runs?',
            _do_delete,
        )

    # =========================================================================
    # MASTER-DETAIL SPLIT PANE
    # =========================================================================
    with ui.element("div").classes("ll-wb-split"):
        # ---------------------------------------------------------------------
        # LEFT PANE: HIERARCHICAL OUTLINER (~355px)
        # ---------------------------------------------------------------------
        with ui.element("aside").classes("ll-ol-pane"):
            # Outliner Controls
            with ui.element("div").classes("ll-ol-controls"):
                with ui.row().classes("w-full items-center gap-1.5 flex-nowrap"):
                    ui.label("Group:").classes("text-[11px] ll-text-muted shrink-0")

                    def on_group_change(e: Any) -> None:
                        wb["group_by"] = e.value
                        wb["collapsed_groups"].clear()
                        if wb["sel"]["level"] == 1:
                            wb["sel"]["group_key"] = None
                            normalize_selection()
                        outliner_tree.refresh()
                        if wb["sel"]["level"] == 1:
                            detail_pane.refresh()

                    ui.select(
                        {
                            "app-cap-tech": "App ▸ Cap ▸ Tech",
                            "tech-version": "Tech ▸ Version",
                            "status": "Status",
                        },
                        value=wb["group_by"],
                        on_change=on_group_change,
                    ).props("dense outlined options-dense").classes("flex-1 min-w-0 text-xs")

                    ui.button(
                        "+ Case",
                        on_click=lambda: open_case_dialog(
                            proj["id"], ref_data, on_saved=on_case_saved, template_case=ui_state.get("last_template")
                        ),
                    ).props("dense no-caps").classes("ll-btn-primary text-[11px] px-2 shrink-0")

                with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                    def on_search_change(e: Any) -> None:
                        wb["search"] = e.value or ""
                        facets_bar.refresh()
                        outliner_tree.refresh()
                        if wb["sel"]["level"] == 1:
                            detail_pane.refresh()

                    ui.input(
                        value=wb["search"],
                        placeholder="Filter cases, tech, QT, runs...",
                        on_change=on_search_change,
                    ).props("dense outlined clearable").classes("flex-1 min-w-0 text-xs")

                    @ui.refreshable
                    def facets_toggle_btn() -> None:
                        cnt = active_facet_count()
                        lbl = f"Facets ({cnt})" if cnt > 0 else "Facets"
                        cls = "ll-btn-primary" if (wb["facets_open"] or cnt > 0) else "ll-btn-secondary"

                        def toggle_facets() -> None:
                            wb["facets_open"] = not wb["facets_open"]
                            facets_toggle_btn.refresh()
                            facets_panel.refresh()

                        ui.button(lbl, on_click=toggle_facets, color=None).props("dense no-caps").classes(
                            f"{cls} text-[11px] px-2 shrink-0"
                        ).tooltip("Toggle Atomic Facet Filters")

                    facets_toggle_btn()

                    def expand_all() -> None:
                        wb["collapsed_groups"].clear()
                        wb["collapsed_cases"].clear()
                        outliner_tree.refresh()

                    def collapse_all() -> None:
                        for tc in cases:
                            wb["collapsed_cases"].add(int(tc["id"]))
                        outliner_tree.refresh()

                    ui.button(icon="unfold_more", on_click=expand_all, color=None).props("flat dense size=xs").classes(
                        "ll-btn-secondary px-1 shrink-0"
                    ).tooltip("Expand All")
                    ui.button(icon="unfold_less", on_click=collapse_all, color=None).props("flat dense size=xs").classes(
                        "ll-btn-secondary px-1 shrink-0"
                    ).tooltip("Collapse Runs")

                @ui.refreshable
                def facets_bar() -> None:
                    cnt = active_facet_count()
                    if cnt == 0 and not wb["search"].strip():
                        return
                    vis_count = sum(len(g["cases"]) for g in get_visible_groups())
                    with ui.row().classes("w-full items-center justify-between text-[11px]"):
                        ui.label(f"Filtered: {vis_count} / {len(cases)} cases").classes("ll-num ll-text-accent")

                        def clear_facets() -> None:
                            wb["active_facets"] = {}
                            wb["search"] = ""
                            facets_toggle_btn.refresh()
                            facets_bar.refresh()
                            facets_panel.refresh()
                            outliner_tree.refresh()
                            if wb["sel"]["level"] == 1:
                                normalize_selection()
                                detail_pane.refresh()

                        ui.button("Clear", on_click=clear_facets).props("flat dense no-caps").classes(
                            "text-[11px] ll-text-accent px-1"
                        )

                facets_bar()

            # Collapsible Atomic Facets Panel
            @ui.refreshable
            def facets_panel() -> None:
                if not wb["facets_open"] or not facet_catalog:
                    return
                with ui.element("div").classes("ll-facets-panel"):
                    for fid, label, vals in facet_catalog:
                        sel_set: set[str] = wb["active_facets"].get(fid, set())
                        with ui.column().classes("w-full gap-0.5"):
                            ui.label(label).classes("ll-facet-label")
                            with ui.row().classes("w-full gap-1 flex-wrap"):
                                for v in vals:
                                    is_on = v in sel_set

                                    def toggle_chip(k: str = fid, val: str = v) -> None:
                                        s = wb["active_facets"].setdefault(k, set())
                                        if val in s:
                                            s.remove(val)
                                        else:
                                            s.add(val)
                                        facets_toggle_btn.refresh()
                                        facets_bar.refresh()
                                        facets_panel.refresh()
                                        normalize_selection()
                                        outliner_tree.refresh()
                                        if wb["sel"]["level"] == 1:
                                            detail_pane.refresh()

                                    ui.button(v, on_click=toggle_chip).props("flat dense no-caps").classes(
                                        "ll-chip-on" if is_on else "ll-chip-off"
                                    )

            facets_panel()

            # Recessed Outliner Tree Well (persistent scroll container outside @ui.refreshable)
            pid_int = int(proj["id"])
            with ui.element("div").classes("ll-ol-tree").props('id="ll-ol-tree-scroll"'):
                @ui.refreshable
                def outliner_tree() -> None:
                    groups = get_visible_groups()
                    sel = wb["sel"]
                    with ui.element("div").classes("flex flex-col gap-1.5 w-full"):
                        if not groups:
                            with ui.column().classes("w-full items-center py-8 gap-2"):
                                ui.label("No matching cases or runs.").classes("text-xs ll-text-muted")
                                if active_facet_count() > 0 or wb["search"].strip():
                                    def _reset() -> None:
                                        wb["active_facets"] = {}
                                        wb["search"] = ""
                                        facets_toggle_btn.refresh()
                                        facets_bar.refresh()
                                        facets_panel.refresh()
                                        normalize_selection()
                                        outliner_tree.refresh()
                                        detail_pane.refresh()

                                    ui.button("Clear Filters", on_click=_reset).props("dense no-caps").classes(
                                        "ll-btn-secondary text-xs px-2.5"
                                    )
                            return

                        for grp in groups:
                            g_key = grp["key"]
                            g_collapsed = g_key in wb["collapsed_groups"]
                            g_selected = sel["level"] == 1 and sel.get("group_key") == g_key

                            with ui.element("div").classes("ll-ol-group-block"):
                                g_cls = "ll-ol-group ll-ol-group--selected" if g_selected else "ll-ol-group"
                                with ui.element("div").classes(g_cls).on("click", lambda _e, gk=g_key: select_level1(gk)):
                                    with ui.row().classes("items-center gap-1 min-w-0 flex-1 flex-nowrap"):
                                        def _toggle_grp(gk: str = g_key) -> None:
                                            (wb["collapsed_groups"].discard if gk in wb["collapsed_groups"] else wb["collapsed_groups"].add)(gk)
                                            outliner_tree.refresh()

                                        with ui.element("span").classes("ll-chevron-btn").on(
                                            "click.stop", lambda _e, fn=_toggle_grp: fn()
                                        ):
                                            ui.icon("chevron_right" if g_collapsed else "expand_more", size="16px")
                                        ui.label(grp["label"]).classes("truncate text-[11.5px] font-semibold").tooltip(grp["label"])
                                    ui.label(str(len(grp["cases"]))).classes("ll-badge ll-badge-neutral ll-num shrink-0")

                                if not g_collapsed:
                                    with ui.element("div").classes("ll-ol-children"):
                                        for tc in grp["cases"]:
                                            cid = int(tc["id"])
                                            c_collapsed = cid in wb["collapsed_cases"]
                                            c_selected = sel["level"] == 2 and sel.get("case_id") == cid
                                            is_armed = capture_mgr.armed_case_id == cid
                                            runs_list = tc.get("run_summaries") or []
                                            fps = _fps_for_case(tc)
                                            osltt_lbl = build_osltt_label(tc)

                                            c_cls = "ll-ol-case"
                                            if is_armed:
                                                c_cls += " ll-ol-case--armed"
                                            if c_selected:
                                                c_cls += " ll-ol-case--selected"

                                            with ui.element("div").classes("ll-ol-case-block"):
                                                with ui.element("div").classes(c_cls).on(
                                                    "click", lambda _e, xid=cid: select_level2(xid)
                                                ):
                                                    # Line 1: Chevron + #ID + flat color-coded tech tags
                                                    with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                                                        def _toggle_case(xid: int = cid) -> None:
                                                            (wb["collapsed_cases"].discard if xid in wb["collapsed_cases"] else wb["collapsed_cases"].add)(xid)
                                                            outliner_tree.refresh()

                                                        with ui.element("span").classes("ll-chevron-btn").on(
                                                            "click.stop", lambda _e, fn=_toggle_case: fn()
                                                        ):
                                                            if runs_list:
                                                                ui.icon("chevron_right" if c_collapsed else "expand_more", size="16px")
                                                            else:
                                                                ui.icon("fiber_manual_record", size="6px").classes("opacity-40")

                                                        ui.label(f"#{cid}").classes("ll-num text-[11px] ll-text-muted shrink-0")
                                                        with ui.element("div").classes("flex-1 min-w-0"):
                                                            render_pipeline_tech_tags(tc)

                                                    # Line 2: runs/target · Geomean · ±SD · FPS + Arm + overflow
                                                    with ui.row().classes(
                                                        "w-full items-center justify-between gap-1 pl-5 flex-nowrap"
                                                    ):
                                                        run_cnt = int(tc["run_count"])
                                                        target_cnt = int(proj["target_runs_per_case"])
                                                        with ui.row().classes("items-baseline gap-1 ll-num text-[11px] min-w-0 truncate flex-nowrap"):
                                                            ui.label(f"{run_cnt}/{target_cnt}").classes(
                                                                "ll-text-positive font-semibold" if run_cnt >= target_cnt else "ll-text-muted"
                                                            )
                                                            if tc["stats"]["geomean"] is not None:
                                                                ui.label("·").classes("ll-text-subtle")
                                                                ui.label(f"{fmt(tc['stats']['geomean'])} ms").classes("ll-text font-semibold")
                                                                ui.label(f"±{fmt(tc['stats']['stddev'], 1)}").classes("ll-text-muted")
                                                                if fps:
                                                                    ui.label(f"· {fps} FPS").classes("ll-text-subtle")
                                                            else:
                                                                ui.label("· PLANNED").classes("ll-text-subtle")

                                                        with ui.row().classes("items-center gap-0.5 shrink-0 flex-nowrap").on(
                                                            "click.stop", lambda: None
                                                        ):
                                                            arm_cls = (
                                                                "ll-btn-positive text-[10.5px] px-1.5 py-0 min-h-0"
                                                                if is_armed
                                                                else "ll-btn-secondary ll-ol-case-arm text-[10.5px] px-1.5 py-0 min-h-0"
                                                            )
                                                            ui.button(
                                                                "Armed" if is_armed else "Arm",
                                                                icon="bolt" if is_armed else None,
                                                                color=None,
                                                                on_click=lambda xid=cid, armed=is_armed: on_smart_arm(None if armed else xid),
                                                            ).props("dense no-caps").classes(arm_cls)

                                                            with ui.button(icon="more_vert").props(
                                                                "flat round dense size=xs"
                                                            ).classes("ll-btn-ghost ll-ol-case-arm").tooltip("Case actions"):
                                                                with ui.menu():
                                                                    with ui.menu_item(on_click=lambda lbl=osltt_lbl: copy_to_clipboard(lbl)):
                                                                        with ui.row().classes("items-center gap-2 text-xs"):
                                                                            ui.icon("content_copy", size="14px").classes("ll-text-muted")
                                                                            ui.label("Copy OSLTT Label")
                                                                    with ui.menu_item(
                                                                        on_click=lambda cur=tc: open_case_dialog(
                                                                            proj["id"], ref_data, on_saved=on_case_saved, editing_case=cur
                                                                        )
                                                                    ):
                                                                        with ui.row().classes("items-center gap-2 text-xs"):
                                                                            ui.icon("edit", size="14px").classes("ll-text-muted")
                                                                            ui.label("Edit Test Case")
                                                                    ui.separator()
                                                                    with ui.menu_item(
                                                                        on_click=lambda cur=tc: delete_case(cur)
                                                                    ).classes("ll-text-danger"):
                                                                        with ui.row().classes("items-center gap-2 text-xs"):
                                                                            ui.icon("delete_outline", size="14px")
                                                                            ui.label("Delete Test Case")

                                                # Level 3: Individual Runs
                                                if not c_collapsed and runs_list:
                                                    with ui.element("div").classes("ll-ol-runs"):
                                                        for rs in runs_list:
                                                            rid = int(rs["id"])
                                                            r_selected = sel["level"] == 3 and sel.get("run_id") == rid
                                                            out_cnt = int(rs["outlier_count"])
                                                            r_cls = "ll-ol-run"
                                                            if out_cnt > 0:
                                                                r_cls += " ll-ol-run--outlier"
                                                            if r_selected:
                                                                r_cls += " ll-ol-run--selected"

                                                            with ui.element("div").classes(r_cls).on(
                                                                "click", lambda _e, xid=cid, xrid=rid: select_level3(xid, xrid)
                                                            ):
                                                                with ui.row().classes("items-center gap-1 ll-num min-w-0 truncate flex-nowrap"):
                                                                    ui.label(f"Run {rs['index']} · {rs['time_str']} ·").classes("ll-text-muted")
                                                                    ui.label(f"{fmt(rs['geomean'], 1)} ms").classes("ll-text font-semibold")

                                                                with ui.row().classes("items-center gap-1 shrink-0 flex-nowrap"):
                                                                    if out_cnt > 0:
                                                                        o_cls = "ll-text-danger" if out_cnt >= 5 else "ll-text-warning"
                                                                        with ui.row().classes(f"items-center gap-0.5 ll-num font-semibold {o_cls}"):
                                                                            ui.icon("flag", size="12px")
                                                                            ui.label(str(out_cnt))
                                                                    ui.button(
                                                                        icon="close",
                                                                        on_click=lambda xid=cid, xrid=rid: discard_run(xid, xrid, rearm=False),
                                                                    ).props("flat round dense size=xs").classes(
                                                                        "ll-btn-danger-ghost ll-ol-run-trash"
                                                                    ).on("click.stop", lambda: None).tooltip("Discard run")

                    # Bind passive scroll tracking and restore saved scrollTop after refresh/re-render
                    ui.run_javascript(
                        f"""
                        (() => {{
                            const pid = {pid_int};
                            window.__llOlScrollByProj = window.__llOlScrollByProj || {{}};
                            const el = document.getElementById('ll-ol-tree-scroll');
                            if (!el) return;
                            if (!el.dataset.llScrollBound || el.dataset.llScrollPid !== String(pid)) {{
                                el.dataset.llScrollBound = '1';
                                el.dataset.llScrollPid = String(pid);
                                el.addEventListener('scroll', () => {{
                                    if (el.dataset.llScrollPid === String(pid) && el.scrollHeight > el.clientHeight + 2) {{
                                        window.__llOlScrollByProj[pid] = el.scrollTop;
                                    }}
                                }}, {{ passive: true }});
                            }}
                            const saved = window.__llOlScrollByProj[pid];
                            if (typeof saved === 'number' && saved > 0) {{
                                const apply = () => {{
                                    const cur = document.getElementById('ll-ol-tree-scroll');
                                    if (cur && cur.scrollHeight > cur.clientHeight) {{
                                        cur.scrollTop = saved;
                                    }}
                                }};
                                requestAnimationFrame(() => {{ apply(); requestAnimationFrame(apply); }});
                            }}
                        }})();
                        """
                    )

                outliner_tree()

        # ---------------------------------------------------------------------
        # RIGHT PANE: CONTEXT-SENSITIVE ANALYTICS DETAIL (LEVELS 1, 2, 3)
        # ---------------------------------------------------------------------
        @ui.refreshable
        def detail_pane() -> None:
            with ui.element("div").classes("ll-detail-pane"):
                if not cases:
                    with ui.column().classes("w-full h-full items-center justify-center gap-3"):
                        ui.icon("analytics", size="40px").classes("ll-text-subtle")
                        ui.label("No test cases in this project yet.").classes("text-sm ll-text-muted")
                        ui.button(
                            "Add Test Case",
                            icon="add",
                            on_click=lambda: open_case_dialog(proj["id"], ref_data, on_saved=on_case_saved),
                        ).props("dense no-caps").classes("ll-btn-primary text-xs px-3.5")
                    return

                sel = wb["sel"]
                if sel["level"] == 1:
                    _render_level1_group()
                elif sel["level"] == 2:
                    tc = cases_by_id.get(sel.get("case_id"))
                    if tc:
                        _render_level2_case(tc)
                    else:
                        _render_level1_group()
                else:
                    tc = cases_by_id.get(sel.get("case_id"))
                    rid = sel.get("run_id")
                    if tc and rid:
                        _render_level3_run(tc, int(rid))
                    elif tc:
                        _render_level2_case(tc)
                    else:
                        _render_level1_group()

        # =====================================================================
        # LEVEL 1: CONDITION GROUP COMPARISON (ECharts Horizontal Bars + Table)
        # =====================================================================
        def _render_level1_group() -> None:
            groups = get_visible_groups()
            grp = next((g for g in groups if g["key"] == wb["sel"].get("group_key")), None) or (groups[0] if groups else None)
            visible_cases = grp["cases"] if grp else []
            measured = sorted(
                [c for c in visible_cases if c["stats"]["geomean"] is not None],
                key=lambda c: float(c["stats"]["geomean"]),
            )
            planned = [c for c in visible_cases if c["stats"]["geomean"] is None]
            is_filtered = active_facet_count() > 0 or bool(wb["search"].strip())

            # Compute subset KW omnibus for visible group
            grp_omnibus_items = [c["_omnibus_group"] for c in measured if c.get("_omnibus_group")]
            grp_om = (
                compute_project_omnibus(grp_omnibus_items, target_runs_per_case=int(proj["target_runs_per_case"]))
                if len(grp_omnibus_items) >= 2
                else omnibus
            )
            shot_p = (grp_om.get("shot_level") or {}).get("p_value")
            common_set, common_labels = get_common_project_props(measured or visible_cases, ref_data)
            total_samples = sum(int(c["stats"]["count"] or 0) for c in measured)
            mixed_cls = len(
                {(c.get("latency_source") or {}).get("measurement_class") for c in measured if c.get("latency_source")}
            ) > 1

            # Header
            with ui.element("div").classes("ll-detail-header"):
                with ui.row().classes("w-full items-start justify-between gap-2 flex-wrap"):
                    with ui.column().classes("gap-0.5 min-w-0 flex-1"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label(grp["label"] if grp else proj["name"]).classes("text-[13.5px] font-semibold ll-text")
                            if is_filtered:
                                ui.label(f"Filtered ({len(visible_cases)} / {len(cases)} cases)").classes(
                                    "ll-badge ll-badge-info ll-num"
                                )
                            if shot_p is not None:
                                kw_cls = "ll-badge-ok" if shot_p < 0.05 else "ll-badge-warn"
                                ui.label(f"Subset KW (samples): p = {fmt_p(shot_p)}").classes(
                                    f"ll-badge {kw_cls} ll-num"
                                )
                            if mixed_cls:
                                ui.label("Mixed HW E2E + SW PC").classes("ll-badge ll-badge-warn")

                        sub_bits = [f"{len(measured)} measured", f"{len(planned)} planned", f"{total_samples:,} valid samples"]
                        if common_labels:
                            sub_bits.append(" · ".join(common_labels))
                        ui.label(" · ".join(sub_bits)).classes("text-[11.5px] ll-text-muted truncate")

                    with ui.row().classes("items-center gap-1.5 shrink-0 flex-wrap"):
                        group_mode = wb.get("group_chart_mode", "bars")
                        tradeoff_x = wb.get("tradeoff_x_metric", "fps")

                        def set_group_chart_mode(mode: str) -> None:
                            if wb.get("group_chart_mode") != mode:
                                wb["group_chart_mode"] = mode
                                detail_pane.refresh()

                        def set_tradeoff_x_metric(metric: str) -> None:
                            if wb.get("tradeoff_x_metric") != metric:
                                wb["tradeoff_x_metric"] = metric
                                detail_pane.refresh()

                        if measured:
                            with ui.row().classes("items-center gap-0 flex-nowrap"):
                                ui.button(
                                    "Bars",
                                    icon="bar_chart",
                                    color=None,
                                    on_click=lambda: set_group_chart_mode("bars"),
                                ).props("dense no-caps").classes(
                                    ("ll-btn-primary" if group_mode == "bars" else "ll-btn-secondary")
                                    + " text-xs px-2"
                                ).style("border-top-right-radius: 0 !important; border-bottom-right-radius: 0 !important;")
                                ui.button(
                                    "Range",
                                    icon="linear_scale",
                                    color=None,
                                    on_click=lambda: set_group_chart_mode("range"),
                                ).props("dense no-caps").classes(
                                    ("ll-btn-primary" if group_mode == "range" else "ll-btn-secondary")
                                    + " text-xs px-2"
                                ).style("border-radius: 0 !important; border-left: none !important;")
                                ui.button(
                                    "2D Trade-off",
                                    icon="scatter_plot",
                                    color=None,
                                    on_click=lambda: set_group_chart_mode("tradeoff"),
                                ).props("dense no-caps").classes(
                                    ("ll-btn-primary" if group_mode == "tradeoff" else "ll-btn-secondary")
                                    + " text-xs px-2"
                                ).style(
                                    "border-top-left-radius: 0 !important; border-bottom-left-radius: 0 !important; border-left: none !important;"
                                )

                            if group_mode == "tradeoff":
                                with ui.row().classes("items-center gap-0 flex-nowrap"):
                                    ui.button(
                                        "X: Effective FPS",
                                        color=None,
                                        on_click=lambda: set_tradeoff_x_metric("fps"),
                                    ).props("dense no-caps").classes(
                                        ("ll-btn-primary" if tradeoff_x == "fps" else "ll-btn-secondary")
                                        + " text-xs px-2"
                                    ).style("border-top-right-radius: 0 !important; border-bottom-right-radius: 0 !important;")
                                    ui.button(
                                        "X: GPU Power (W)",
                                        color=None,
                                        on_click=lambda: set_tradeoff_x_metric("gpu_power_w"),
                                    ).props("dense no-caps").classes(
                                        ("ll-btn-primary" if tradeoff_x == "gpu_power_w" else "ll-btn-secondary")
                                        + " text-xs px-2"
                                    ).style(
                                        "border-top-left-radius: 0 !important; border-bottom-left-radius: 0 !important; border-left: none !important;"
                                    )

                        ui.button(
                            "Send to Chart Studio",
                            icon="arrow_forward",
                            on_click=lambda ids=[int(c["id"]) for c in measured]: on_send_to_studio(ids),
                        ).props("dense no-caps").classes("ll-btn-primary text-xs px-2.5")

            if not measured:
                with ui.column().classes("w-full flex-1 items-center justify-center gap-2 p-6"):
                    ui.label("No measured test cases in this group yet.").classes("text-sm ll-text-muted")
                    if planned:
                        p0 = planned[0]
                        ui.button(
                            f"Arm Next Planned Case (#{p0['id']})",
                            icon="bolt",
                            color=None,
                            on_click=lambda xid=int(p0["id"]): (on_smart_arm(xid), select_level2(xid)),
                        ).props("dense no-caps").classes("ll-btn-positive text-xs px-3")
                return

            # Upper ECharts Pane (~47%): Bars | Range | 2D Trade-off
            rev = list(reversed(measured))
            labels = []
            labels_by_id: dict[int, str] = {}
            colors_by_id: dict[int, str] = {}
            for c in rev:
                extra_tag = ""
                if "tested_app" not in common_set:
                    extra_tag = f" ({c['tested_app']})"
                elif c.get("fg_app_version"):
                    extra_tag = f" ({c['fg_app_version']})"
                elif c.get("tested_latency_reduction_tech"):
                    extra_tag = f" ({c['tested_latency_reduction_tech']})"
                lbl = f"#{c['id']} {fg_title(c)}{extra_tag}"
                labels.append(lbl)
                labels_by_id[int(c["id"])] = lbl
                colors_by_id[int(c["id"])] = bar_color_for_case(c)

            group_mode = wb.get("group_chart_mode", "bars")
            tradeoff_x = wb.get("tradeoff_x_metric", "fps")

            with ui.element("div").classes("ll-upper-chart relative"):
                if group_mode == "range":
                    range_opt = build_group_range_option(
                        rev,
                        labels,
                        pal,
                        [colors_by_id[int(c["id"])] for c in rev],
                    )

                    def on_range_click(e: Any) -> None:
                        if isinstance(e.data, dict) and e.data.get("caseId"):
                            select_level2(int(e.data["caseId"]))
                        elif isinstance(e.data_index, int) and 0 <= e.data_index < len(rev):
                            select_level2(int(rev[e.data_index]["id"]))

                    ui.echart(range_opt, on_point_click=on_range_click).classes("ll-echart-box")

                elif group_mode == "tradeoff":
                    tradeoff_res = build_group_tradeoff_option(
                        measured,
                        labels_by_id,
                        pal,
                        colors_by_id,
                        x_metric=tradeoff_x,
                    )
                    if tradeoff_res["option"] is None:
                        metric_lbl = "Effective FPS" if tradeoff_x == "fps" else "GPU Power (W)"
                        with ui.column().classes("w-full h-full items-center justify-center gap-1 p-4"):
                            ui.label(f"No cases in this group have valid {metric_lbl} telemetry.").classes(
                                "text-xs ll-text-muted"
                            )
                            ui.label(
                                f"{tradeoff_res['omitted_count']} case(s) omitted: missing FPS/Power telemetry"
                            ).classes("text-[11px] ll-text-subtle")
                    else:
                        if tradeoff_res["omitted_count"] > 0:
                            ui.label(
                                f"{tradeoff_res['omitted_count']} case(s) omitted: missing FPS/Power telemetry"
                            ).classes("text-[11px] ll-text-subtle").style(
                                "position: absolute; top: 5px; right: 26px; z-index: 10; pointer-events: none;"
                            )

                        def on_tradeoff_click(e: Any) -> None:
                            if isinstance(e.data, dict) and e.data.get("caseId"):
                                select_level2(int(e.data["caseId"]))

                        ui.echart(tradeoff_res["option"], on_point_click=on_tradeoff_click).classes("ll-echart-box")

                else:
                    bar_data = [
                        {
                            "value": round(float(c["stats"]["geomean"]), 2),
                            "caseId": int(c["id"]),
                            "itemStyle": {"color": colors_by_id[int(c["id"])]},
                        }
                        for c in rev
                    ]
                    err_data = [
                        [
                            idx,
                            round(max(0.0, float(c["stats"]["geomean"]) - float(c["stats"]["stddev"] or 0.0)), 2),
                            round(float(c["stats"]["geomean"]) + float(c["stats"]["stddev"] or 0.0), 2),
                            round(float(c["stats"]["geomean"]), 2),
                            round(float(c["stats"]["stddev"] or 0.0), 1),
                        ]
                        for idx, c in enumerate(rev)
                    ]
                    max_upper = max((row[2] for row in err_data), default=10.0)
                    if max_upper >= 10.0:
                        x_max = float(math.ceil((max_upper * 1.06) / 5.0) * 5.0)
                    else:
                        x_max = round(max(max_upper * 1.15, 1.0), 1)

                    render_err_js = (
                        "function(params, api) {"
                        "  const yIdx = api.value(0);"
                        "  const low = api.coord([api.value(1), yIdx]);"
                        "  const high = api.coord([api.value(2), yIdx]);"
                        "  const gm = Number(api.value(3)).toFixed(2);"
                        "  const sd = Number(api.value(4));"
                        "  const lbl = sd > 0 ? (gm + ' ms (±' + sd.toFixed(1) + ')') : (gm + ' ms');"
                        "  const children = ["
                        f"    {{ type: 'line', shape: {{ x1: low[0], y1: low[1], x2: high[0], y2: high[1] }}, style: {{ stroke: '{pal['danger']}', lineWidth: 1.6 }} }},"
                        f"    {{ type: 'line', shape: {{ x1: low[0], y1: low[1] - 4, x2: low[0], y2: low[1] + 4 }}, style: {{ stroke: '{pal['danger']}', lineWidth: 1.6 }} }},"
                        f"    {{ type: 'line', shape: {{ x1: high[0], y1: high[1] - 4, x2: high[0], y2: high[1] + 4 }}, style: {{ stroke: '{pal['danger']}', lineWidth: 1.6 }} }},"
                        "    { type: 'text', style: {"
                        "        text: lbl, x: high[0] + 8, y: high[1],"
                        f"        fill: '{pal['text']}',"
                        "        font: '600 12px JetBrains Mono, Consolas, monospace',"
                        "        textVerticalAlign: 'middle', textAlign: 'left'"
                        "    } }"
                        "  ];"
                        "  return { type: 'group', children: children };"
                        "}"
                    )

                    def on_bar_click(e: Any) -> None:
                        if isinstance(e.data, dict) and e.data.get("caseId"):
                            select_level2(int(e.data["caseId"]))

                    ui.echart(
                        {
                            "backgroundColor": pal["surface"],
                            "animationDuration": 180,
                            "grid": {"left": 225, "right": 135, "top": 14, "bottom": 34},
                            "tooltip": echart_tooltip(
                                pal,
                                trigger="axis",
                                axis_pointer={"type": "shadow"},
                            ),
                            "xAxis": echart_value_axis(
                                pal,
                                name="End-to-End Latency (ms) — lower is better",
                                min_val=0,
                                max_val=x_max,
                                show_grid=True,
                                show_axis_line=True,
                                name_location="middle",
                                name_gap=22,
                            ),
                            "yAxis": echart_category_axis(
                                pal,
                                labels,
                                show_tick=False,
                            ),
                            "series": [
                                {
                                    "name": "Geomean (ms)",
                                    "type": "bar",
                                    "barWidth": 18,
                                    "data": bar_data,
                                    "label": {"show": False},
                                },
                                {
                                    "name": "±1 SD",
                                    "type": "custom",
                                    "data": err_data,
                                    "z": 6,
                                    "silent": True,
                                    ":renderItem": render_err_js,
                                },
                            ],
                        },
                        on_point_click=on_bar_click,
                    ).classes("ll-echart-box")

            # Lower 2-Column Split (~53%): Left Comparison Table (65%) + Right Group Diagnostics (35%)
            baseline = next((c for c in measured if not c.get("has_frame_gen")), measured[0])
            base_gm = float(baseline["stats"]["geomean"])

            with ui.element("div").classes("ll-lower-split"):
                # Left 65%: Group Comparison Table
                with ui.element("div").classes("ll-lower-col ll-lower-col-left").style("flex: 0 0 65%;"):
                    with ui.row().classes("w-full items-center justify-between ll-col-head"):
                        ui.label("Group Comparison Table (click row to inspect case)").classes("ll-section-label")
                        ui.label(f"Baseline: #{baseline['id']} ({fmt(base_gm)} ms)").classes("ll-num text-[11px] ll-text-subtle")

                    with ui.element("div").classes("ll-col-scroll"):
                        with ui.row().classes("w-full ll-table-head px-2.5 py-1.5 items-center flex-nowrap gap-2 sticky top-0 z-10"):
                            ui.label("Case").classes("w-11 shrink-0")
                            ui.label("Tech Stack").classes("flex-1 min-w-0")
                            ui.label("Runs").classes("w-11 text-right shrink-0")
                            ui.label("Geomean").classes("w-20 text-right shrink-0")
                            ui.label("Δ Base").classes("w-20 text-right shrink-0")
                            ui.label("SD").classes("w-14 text-right shrink-0")
                            ui.label("FPS").classes("w-12 text-right shrink-0")
                            ui.label("GPU W").classes("w-14 text-right shrink-0")

                        for c in measured:
                            cid = int(c["id"])
                            gm = float(c["stats"]["geomean"])
                            delta = gm - base_gm
                            if cid == int(baseline["id"]):
                                d_txt, d_cls = "—", "ll-text-muted"
                            else:
                                d_txt = f"{delta:+.2f} ms"
                                d_cls = "ll-text-positive" if delta < -0.5 else ("ll-text-danger" if delta > 0.5 else "ll-text-muted")
                            fps = _fps_for_case(c)
                            gpu_w = f"{fmt(c.get('avg_gpu_power_w'), 0)}W" if c.get("avg_gpu_power_w") else "—"

                            with ui.row().classes(
                                "w-full ll-flat-row items-center px-2.5 py-1.5 flex-nowrap gap-2 text-xs cursor-pointer"
                            ).on("click", lambda _e, xid=cid: select_level2(xid)):
                                ui.label(f"#{cid}").classes("w-11 shrink-0 ll-num ll-text-muted")
                                with ui.element("div").classes("flex-1 min-w-0"):
                                    render_pipeline_tech_tags(c)
                                ui.label(str(c["run_count"])).classes("w-11 text-right shrink-0 ll-num")
                                ui.label(f"{fmt(gm)} ms").classes("w-20 text-right shrink-0 ll-num font-semibold ll-text")
                                ui.label(d_txt).classes(f"w-20 text-right shrink-0 ll-num {d_cls}")
                                ui.label(f"±{fmt(c['stats']['stddev'])}").classes("w-14 text-right shrink-0 ll-num ll-text-muted")
                                ui.label(str(fps) if fps else "—").classes("w-12 text-right shrink-0 ll-num")
                                ui.label(gpu_w).classes("w-14 text-right shrink-0 ll-num ll-text-muted")

                # Right 35%: Group Diagnostics & Shared Constants
                with ui.element("div").classes("ll-lower-col").style("flex: 1;"):
                    with ui.row().classes("w-full items-center justify-between ll-col-head"):
                        ui.label("Group Diagnostics").classes("ll-section-label")
                    with ui.column().classes("ll-col-scroll p-3 gap-3"):
                        if mixed_cls:
                            with ui.row().classes("w-full items-start gap-2 ll-callout ll-callout-warn text-xs"):
                                ui.icon("warning_amber", size="15px").classes("ll-text-warning shrink-0 mt-0.5")
                                ui.label(
                                    "Mixed HW E2E (OSLTT) and SW PC Latency (PresentMon/CFX) in this group. "
                                    "Use Chart Studio stage filter for apples-to-apples comparisons."
                                ).classes("ll-text")

                        if grp_om.get("advisory"):
                            with ui.row().classes("w-full items-start gap-2 ll-callout ll-callout-info text-xs"):
                                ui.icon("info", size="15px").classes("ll-text-info shrink-0 mt-0.5")
                                ui.label(grp_om["advisory"]).classes("ll-text")

                        with ui.column().classes("gap-1"):
                            ui.label("Shared Constants").classes("ll-facet-label")
                            ui.label(
                                " · ".join(common_labels) if common_labels else "Varying hardware/display configurations."
                            ).classes("text-xs ll-text-muted leading-snug")

                        run_p = (grp_om.get("run_level") or {}).get("p_value")
                        if shot_p is not None or run_p is not None:
                            with ui.column().classes("gap-0.5 ll-num text-[11px] pt-2 ll-divider-t"):
                                if shot_p is not None:
                                    ui.label(f"Sample-Level KW p = {fmt_p(shot_p)}").classes(
                                        "ll-text-positive" if shot_p < 0.05 else "ll-text-warning"
                                    )
                                if run_p is not None:
                                    ui.label(f"Run-Median KW p = {fmt_p(run_p)}").classes(
                                        "ll-text-positive" if run_p < 0.05 else "ll-text-warning"
                                    )

                        with ui.element("div").classes("mt-auto w-full pt-2"):
                            if planned:
                                p0 = planned[0]
                                ui.button(
                                    f"Arm Next Planned Case (#{p0['id']})",
                                    icon="bolt",
                                    color=None,
                                    on_click=lambda xid=int(p0["id"]): (on_smart_arm(xid), select_level2(xid)),
                                ).props("dense no-caps").classes("ll-btn-positive text-xs w-full")
                            else:
                                with ui.row().classes("w-full items-center gap-2 ll-callout ll-callout-ok text-xs"):
                                    ui.icon("check_circle", size="15px").classes("ll-text-positive shrink-0")
                                    ui.label("All cases in this group have recorded runs.").classes("ll-text")

        # =====================================================================
        # LEVEL 2: TEST CASE VIEW (ECharts Boxplot + Consistency + Pooled Tele)
        # =====================================================================
        def _render_level2_case(tc: dict[str, Any]) -> None:
            cid = int(tc["id"])
            data = services.list_test_runs(cid)
            runs = data["runs"]
            agg = data["aggregate_stats"]
            consistency = data["run_consistency"]
            matching_sources = [s for s in (data.get("matching_sources") or []) if s.get("new_runs", 0) > 0]
            is_armed = capture_mgr.armed_case_id == cid
            groups = get_visible_groups()
            back_group_key = wb["sel"].get("group_key") or (groups[0]["key"] if groups else "")

            # Header
            with ui.element("div").classes("ll-detail-header"):
                with ui.row().classes("w-full items-start justify-between gap-2 flex-wrap"):
                    with ui.column().classes("gap-1 min-w-0 flex-1"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label(f"#{cid}").classes("ll-num text-xs ll-text-muted")
                            ui.label(f"{tc['tested_app']} — {fg_title(tc)}").classes("text-[13.5px] font-semibold ll-text")
                            render_pipeline_tech_tags(tc)
                            _render_pattern_badge(data.get("case_pattern"))

                        if agg["count"] > 0:
                            ui.label(
                                f"Combined ({agg['count']} valid samples): Geomean {fmt(agg['geomean'])} ms · "
                                f"Median {fmt(agg['median'])} ms · SD ±{fmt(agg['stddev'])} · P95 {fmt(agg['p95'])} ms"
                            ).classes("text-[11.5px] ll-text-muted ll-num")
                        else:
                            ui.label("PLANNED — 0 runs captured yet. Arm this case or import a CSV.").classes(
                                "text-[11.5px] ll-text-subtle"
                            )

                    with ui.row().classes("items-center gap-1.5 shrink-0 flex-wrap"):
                        chart_mode = wb.get("case_chart_mode", "boxplot")

                        def set_case_chart_mode(mode: str) -> None:
                            if wb.get("case_chart_mode") != mode:
                                wb["case_chart_mode"] = mode
                                detail_pane.refresh()

                        with ui.row().classes("items-center gap-0 flex-nowrap"):
                            ui.button(
                                "Boxplot",
                                icon="candlestick_chart",
                                color=None,
                                on_click=lambda: set_case_chart_mode("boxplot"),
                            ).props("dense no-caps").classes(
                                ("ll-btn-primary" if chart_mode == "boxplot" else "ll-btn-secondary")
                                + " text-xs px-2"
                            ).style("border-top-right-radius: 0 !important; border-bottom-right-radius: 0 !important;")
                            ui.button(
                                "Shots Over Time",
                                icon="show_chart",
                                color=None,
                                on_click=lambda: set_case_chart_mode("timeline"),
                            ).props("dense no-caps").classes(
                                ("ll-btn-primary" if chart_mode == "timeline" else "ll-btn-secondary")
                                + " text-xs px-2"
                            ).style(
                                "border-top-left-radius: 0 !important; border-bottom-left-radius: 0 !important; border-left: none !important;"
                            )

                        def on_status_change(e: Any) -> None:
                            services.update_test_case_status(cid, e.value)
                            on_data_changed()

                        ui.select(
                            ["PLANNED", "IN-PROGRESS", "COMPLETED"],
                            value=tc["status"],
                            on_change=on_status_change,
                        ).props("dense outlined options-dense").classes("w-40 min-w-[155px] text-xs")

                        ui.button(
                            "Armed" if is_armed else "Arm Case",
                            icon="bolt" if is_armed else "sensors",
                            color=None,
                            on_click=lambda: on_smart_arm(None if is_armed else cid),
                        ).props("dense no-caps").classes(
                            "ll-btn-positive text-xs px-2.5" if is_armed else "ll-btn-secondary text-xs px-2.5"
                        )

                        ui.button(
                            "Import CSV",
                            icon="upload_file",
                            color=None,
                            on_click=lambda: _open_import_csv_dialog(
                                tc, on_imported=lambda new_rid: (wb["sel"].update({"level": 3, "case_id": cid, "run_id": new_rid}), on_data_changed())
                            ),
                        ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")

                        ui.button(
                            "Back to Group",
                            icon="arrow_back",
                            color=None,
                            on_click=lambda gk=back_group_key: select_level1(gk),
                        ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2")

            # Upper ECharts Pane (~47%): Run-to-Run Boxplot OR Multi-Run Shots Over Time
            with ui.element("div").classes("ll-upper-chart"):
                runs_with_vals: list[tuple[int, dict[str, Any], list[float], set[int]]] = []
                for idx, r in enumerate(runs):
                    vals = [
                        float(m["latency_ms"])
                        for m in r["measurements"]
                        if not m.get("is_excluded")
                    ]
                    if vals:
                        diag_outs = {int(x) for x in ((r.get("diagnostics") or {}).get("outlier_shot_ids") or [])}
                        runs_with_vals.append((idx, r, vals, diag_outs))

                if not runs_with_vals:
                    with ui.column().classes("w-full h-full items-center justify-center gap-2"):
                        ui.label(f"No runs recorded for Case #{cid} yet.").classes("text-xs ll-text-muted")
                elif wb.get("case_chart_mode", "boxplot") == "timeline":
                    # Multi-run Shots Over Time with dotted vertical run-boundary lines
                    total_active = sum(len(vals) for _, _, vals, _ in runs_with_vals)
                    step = max(1, total_active // 1800)

                    line_pts: list[list[float] | None] = []
                    scatter_pts_all: list[dict[str, Any]] = []
                    boundary_marks: list[dict[str, Any]] = []
                    all_y_vals: list[float] = []
                    cursor = 0
                    first_is_hw = (runs_with_vals[0][1].get("latency_source") or {}).get("measurement_class") == "HARDWARE_MEASUREMENT"
                    base_clr = pal["positive"] if first_is_hw else pal["accent"]

                    for run_pos, (orig_idx, r, _vals, diag_outs) in enumerate(runs_with_vals):
                        rid = int(r["id"])
                        run_lbl = f"Run {orig_idx + 1}"
                        out_cnt = len(diag_outs)
                        reasons_map = {
                            int(k): str(v) for k, v in ((r.get("diagnostics") or {}).get("outlier_reasons") or {}).items()
                        }
                        if run_pos > 0:
                            # Break connecting line between runs and draw dotted vertical divider
                            line_pts.append(None)
                            boundary_marks.append(
                                {
                                    "xAxis": cursor - 0.5,
                                    "lineStyle": {"type": "dotted", "color": pal["spine"], "width": 1.5},
                                    "label": {
                                        "position": "insideEndTop",
                                        "formatter": run_lbl,
                                        "color": pal["text_muted"],
                                        "fontFamily": "Segoe UI, Inter, sans-serif",
                                        "fontSize": 11.5,
                                    },
                                }
                            )
                        else:
                            boundary_marks.append(
                                {
                                    "xAxis": 0,
                                    "lineStyle": {"color": "transparent", "width": 0},
                                    "label": {
                                        "position": "insideEndTop",
                                        "formatter": run_lbl,
                                        "color": pal["text_muted"],
                                        "fontFamily": "Segoe UI, Inter, sans-serif",
                                        "fontSize": 11.5,
                                    },
                                }
                            )

                        active_ms = [m for m in r["measurements"] if not m.get("is_excluded")][::step]
                        for m in active_ms:
                            val = round(float(m["latency_ms"]), 3)
                            s_rid = int(m.get("sample_row_id", m["id"]))
                            is_out = s_rid in diag_outs
                            pt_clr = (pal["danger"] if out_cnt >= 5 else pal["warning"]) if is_out else base_clr
                            line_pts.append([cursor, val])
                            all_y_vals.append(val)
                            scatter_pts_all.append(
                                {
                                    "value": [cursor, val],
                                    "runId": rid,
                                    "runLabel": run_lbl,
                                    "sampleIndex": int(m["sample_index"]),
                                    "isOutlier": is_out,
                                    "reason": reasons_map.get(s_rid, ""),
                                    "symbolSize": 8 if is_out else (5 if total_active <= 300 else 3.5),
                                    "itemStyle": {
                                        "color": pt_clr,
                                        "borderColor": pal["danger"] if is_out else pt_clr,
                                        "borderWidth": 1,
                                    },
                                }
                            )
                            cursor += 1

                    # Pooled Median + ±1 SD band & reference lines across all included runs
                    horiz_marks, mark_areas_all, ref_y_vals = build_sd_reference_overlays(
                        pal,
                        median=agg.get("median"),
                        mean=agg.get("mean"),
                        stddev=agg.get("stddev"),
                    )
                    y_min, y_max = compute_y_bounds(all_y_vals, extra_vals=ref_y_vals, pad_lo=0.12, pad_hi=0.16)

                    def on_timeline_click(e: Any) -> None:
                        if isinstance(e.data, dict) and e.data.get("runId"):
                            select_level3(cid, int(e.data["runId"]))

                    tl_tooltip_js = (
                        "function(p) {"
                        "  const d = p.data || {};"
                        "  const val = Array.isArray(d.value) ? d.value[1] : p.value;"
                        "  const reason = d.reason ? ('<br/><span style=\"color:" + pal["warning"] + "\">' + d.reason + '</span>') : '';"
                        "  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:12px\">'"
                        "    + '<b>' + (d.runLabel || '') + ' · #' + (d.sampleIndex || '') + '</b>: ' + Number(val).toFixed(3) + ' ms'"
                        "    + reason"
                        "    + '<br/><span style=\"color:" + pal["text_muted"] + "\">Click dot to inspect run</span></div>';"
                        "}"
                    )

                    tl_line_series: dict[str, Any] = {
                        "name": "Series",
                        "type": "line",
                        "data": line_pts,
                        "connectNulls": False,
                        "showSymbol": False,
                        "lineStyle": {"color": base_clr, "width": 1.3, "opacity": 0.55},
                        "markLine": {"silent": True, "symbol": "none", "data": [*horiz_marks, *boundary_marks]},
                    }
                    if mark_areas_all:
                        tl_line_series["markArea"] = {"silent": True, "data": mark_areas_all}

                    ui.echart(
                        {
                            "backgroundColor": pal["surface"],
                            "animationDuration": 160,
                            "grid": {"left": 58, "right": 24, "top": 24, "bottom": 30},
                            "tooltip": echart_tooltip(pal, formatter_js=tl_tooltip_js),
                            "xAxis": echart_value_axis(
                                pal,
                                name="Sequential Sample # (all runs)",
                                min_val=-0.5,
                                max_val=max(1.0, cursor - 0.5),
                                show_grid=False,
                                show_axis_line=True,
                                name_location="middle",
                                name_gap=20,
                                name_font_size=11.5,
                            ),
                            "yAxis": echart_value_axis(
                                pal,
                                name="Total E2E (ms)" if first_is_hw else "PC Latency (ms)",
                                min_val=y_min,
                                max_val=y_max,
                                show_grid=True,
                            ),
                            "series": [
                                tl_line_series,
                                {
                                    "name": "Samples",
                                    "type": "scatter",
                                    "data": scatter_pts_all,
                                    "z": 6,
                                },
                            ],
                        },
                        on_point_click=on_timeline_click,
                    ).classes("ll-echart-box")
                else:
                    categories: list[str] = []
                    box_data: list[list[float]] = []
                    scatter_data: list[dict[str, Any]] = []
                    run_ids_by_idx: list[int] = []

                    for pos, (orig_idx, r, vals, iqr_outs) in enumerate(runs_with_vals):
                        rid = int(r["id"])
                        run_ids_by_idx.append(rid)
                        categories.append(short_run_label(r, orig_idx))
                        arr = np.asarray(vals, dtype=float)
                        q_vals = np.percentile(arr, [0, 25, 50, 75, 100])
                        box_data.append([round(float(v), 2) for v in q_vals])

                        is_hw = (r.get("latency_source") or {}).get("measurement_class") == "HARDWARE_MEASUREMENT"
                        base_color = pal["positive"] if is_hw else pal["accent"]
                        out_cnt = len(iqr_outs)
                        only_outliers = len(vals) > 200
                        for s_i, m in enumerate(r["measurements"]):
                            if m.get("is_excluded"):
                                continue
                            s_rid = int(m.get("sample_row_id", m["id"]))
                            is_out = s_rid in iqr_outs
                            if only_outliers and not is_out:
                                continue
                            jitter = (((pos + 1) * 37 + (s_i + 1) * 53) % 100) / 100.0 - 0.5
                            pt_color = (pal["danger"] if out_cnt >= 5 else pal["warning"]) if is_out else base_color
                            scatter_data.append(
                                {
                                    "value": [round(pos + jitter * 0.22 - 0.25, 3), round(float(m["latency_ms"]), 3)],
                                    "runId": rid,
                                    "itemStyle": {"color": pt_color},
                                }
                            )

                    def on_box_click(e: Any) -> None:
                        if isinstance(e.data, dict) and e.data.get("runId"):
                            select_level3(cid, int(e.data["runId"]))
                        elif isinstance(e.data_index, int) and 0 <= e.data_index < len(run_ids_by_idx):
                            select_level3(cid, run_ids_by_idx[e.data_index])

                    ui.echart(
                        {
                            "backgroundColor": pal["surface"],
                            "animationDuration": 180,
                            "grid": {"left": 56, "right": 20, "top": 18, "bottom": 28},
                            "tooltip": echart_tooltip(pal),
                            "xAxis": [
                                echart_category_axis(pal, categories),
                                {
                                    "type": "value",
                                    "min": -0.5,
                                    "max": max(0.5, len(categories) - 0.5),
                                    "show": False,
                                },
                            ],
                            "yAxis": echart_value_axis(pal, name="Latency (ms)", scale=True, show_grid=True),
                            "series": [
                                {
                                    "name": "Run Distribution",
                                    "type": "boxplot",
                                    "boxWidth": [20, 44],
                                    "data": box_data,
                                    "itemStyle": {
                                        "color": "rgba(32, 201, 151, 0.22)",
                                        "borderColor": pal["positive"],
                                        "borderWidth": 1.5,
                                    },
                                },
                                {
                                    "name": "Samples",
                                    "type": "scatter",
                                    "xAxisIndex": 1,
                                    "symbolSize": 5,
                                    "data": scatter_data,
                                },
                            ],
                        },
                        on_point_click=on_box_click,
                    ).classes("ll-echart-box")

            # Lower 2-Column Split (~53%): Left Consistency & Runs Table (60%) + Right Pooled Pipeline/Telemetry (40%)
            with ui.element("div").classes("ll-lower-split"):
                # Left 60%: Run-to-Run Consistency & Runs Table
                with ui.element("div").classes("ll-lower-col ll-lower-col-left").style("flex: 0 0 60%;"):
                    with ui.row().classes("w-full items-center justify-between ll-col-head gap-2 flex-wrap"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label("Run-to-Run Consistency").classes("ll-section-label")
                            if consistency["run_count"] >= 2:
                                if consistency["is_consistent"]:
                                    with ui.row().classes("ll-badge ll-badge-ok ll-num items-center gap-1"):
                                        ui.icon("check_circle", size="12px")
                                        ui.label(f"Consistent · KW p = {fmt_p(consistency['omnibus_p'])}")
                                else:
                                    with ui.row().classes("ll-badge ll-badge-warn ll-num items-center gap-1"):
                                        ui.icon("warning_amber", size="12px")
                                        ui.label(f"Variance · KW p = {fmt_p(consistency['omnibus_p'])}")
                            else:
                                ui.label("Need ≥ 2 runs").classes("ll-badge ll-badge-neutral")
                            _render_pattern_badge(data.get("case_pattern"))
                        ui.label("Click a run to inspect samples").classes("text-[11px] ll-text-subtle")

                    if pattern := consistency.get("pattern"):
                        is_info = pattern.get("severity") == "info"
                        with ui.row().classes(
                            f"w-full items-center gap-2 {'ll-callout ll-callout-info' if is_info else 'll-callout ll-callout-warn'} ll-border-b text-xs shrink-0"
                        ):
                            ui.icon("info" if is_info else "flag", size="14px").classes(
                                "ll-text-info" if is_info else "ll-text-warning"
                            )
                            ui.label(f"{pattern['badge']}:").classes("font-semibold shrink-0")
                            banner_msg = f"{pattern['summary']} {pattern['advice']}".strip() if pattern.get("advice") else pattern["summary"]
                            ui.label(banner_msg).classes("ll-text")

                    with ui.element("div").classes("ll-col-scroll"):
                        if matching_sources:
                            with ui.element("div").classes("p-2 ll-border-b"):
                                render_matching_sources_banner(tc, matching_sources, on_data_changed)

                        if runs:
                            with ui.row().classes("w-full ll-table-head px-2.5 py-1.5 items-center flex-nowrap gap-2 sticky top-0 z-10"):
                                ui.label("Run").classes("w-14 shrink-0")
                                ui.label("Capture").classes("flex-1 min-w-0")
                                ui.label("Valid").classes("w-14 text-right shrink-0")
                                ui.label("Geomean").classes("w-20 text-right shrink-0")
                                ui.label("SD").classes("w-14 text-right shrink-0")
                                ui.label("Outliers").classes("w-14 text-right shrink-0")
                                ui.label("Δ Run 1").classes("w-16 text-right shrink-0")
                                ui.label("Actions").classes("w-36 text-right shrink-0")

                            first_gm = runs[0]["stats"]["geomean"]
                            for idx, r in enumerate(runs):
                                rid = int(r["id"])
                                diag_outs = {int(x) for x in ((r.get("diagnostics") or {}).get("outlier_shot_ids") or [])}
                                out_cnt = len(diag_outs)
                                gm = r["stats"]["geomean"]
                                d_txt = "—"
                                if idx > 0 and gm is not None and first_gm is not None:
                                    d_txt = f"{(float(gm) - float(first_gm)):+.2f}"

                                # Hidden upload pickers mounted outside menu
                                def _att_osltt(b: bytes, fn: str, xrid: int = rid) -> None:
                                    services.import_osltt_bytes(cid, b, fn, run_id=xrid)
                                    ui.notify(f"Attached OSLTT {fn}", type="positive")
                                    on_data_changed()

                                def _att_pm(b: bytes, fn: str, xrid: int = rid) -> None:
                                    services.import_presentmon_bytes(cid, b, fn, run_id=xrid)
                                    ui.notify(f"Attached PresentMon {fn}", type="positive")
                                    on_data_changed()

                                def _att_cfx(b: bytes, fn: str, xrid: int = rid) -> None:
                                    services.import_capframex_bytes(xrid, b, fn)
                                    ui.notify(f"Attached CapFrameX {fn}", type="positive")
                                    on_data_changed()

                                p_osltt = (
                                    create_hidden_uploader(accept=".csv", on_bytes=_att_osltt, error_prefix="OSLTT import failed")
                                    if not r.get("has_osltt")
                                    else None
                                )
                                p_pm = create_hidden_uploader(accept=".csv", on_bytes=_att_pm, error_prefix="PresentMon import failed")
                                p_cfx = create_hidden_uploader(accept=".json", on_bytes=_att_cfx, error_prefix="CapFrameX import failed")

                                with ui.row().classes(
                                    "w-full ll-flat-row items-center px-2.5 py-1.5 flex-nowrap gap-2 text-xs cursor-pointer"
                                ).on("click", lambda _e, xrid=rid: select_level3(cid, xrid)):
                                    ui.label(f"Run {idx + 1}").classes("w-14 shrink-0 font-semibold ll-text")
                                    ui.label(r["title"] or r["file_name"] or f"Run {idx + 1}").classes(
                                        "flex-1 min-w-0 truncate ll-num text-[11px] ll-text-muted"
                                    ).tooltip(r["file_name"] or r["title"])
                                    ui.label(f"{r['stats']['count']}/{len(r['measurements'])}").classes(
                                        "w-14 text-right shrink-0 ll-num"
                                    )
                                    ui.label(f"{fmt(gm)} ms").classes("w-20 text-right shrink-0 ll-num font-semibold ll-text")
                                    ui.label(f"±{fmt(r['stats']['stddev'])}").classes("w-14 text-right shrink-0 ll-num ll-text-muted")
                                    o_cls = "ll-text-danger" if out_cnt >= 5 else ("ll-text-warning" if out_cnt > 0 else "ll-text-subtle")
                                    with ui.row().classes(f"w-14 justify-end items-center gap-0.5 shrink-0 ll-num {o_cls}"):
                                        if out_cnt > 0:
                                            ui.icon("flag", size="12px")
                                        ui.label(str(out_cnt))
                                    ui.label(d_txt).classes("w-16 text-right shrink-0 ll-num ll-text-muted")

                                    with ui.row().classes("w-36 justify-end items-center gap-1 shrink-0 flex-nowrap").on(
                                        "click.stop", lambda: None
                                    ):
                                        ui.button(
                                            "Discard & Re-arm",
                                            color=None,
                                            on_click=lambda xrid=rid: discard_run(cid, xrid, rearm=True),
                                        ).props("dense no-caps").classes(
                                            "ll-btn-danger-soft text-[11px] px-2 whitespace-nowrap"
                                        )
                                        with ui.button(icon="more_vert", color=None).props(
                                            "flat round dense size=xs"
                                        ).classes("ll-btn-ghost"):
                                            with ui.menu():
                                                if p_osltt is not None:
                                                    with ui.menu_item(on_click=p_osltt):
                                                        ui.label("Attach OSLTT CSV").classes("text-xs")
                                                with ui.menu_item(on_click=p_pm):
                                                    ui.label("Replace PM CSV" if r.get("has_presentmon") else "Attach PM CSV").classes("text-xs")
                                                with ui.menu_item(on_click=p_cfx):
                                                    ui.label("Replace CFX JSON" if r.get("has_capframex") else "Attach CFX JSON").classes("text-xs")

                        # Pairwise Mann-Whitney U (Holm-adjusted) compact grid
                        if consistency.get("pairwise"):
                            label_by_id = {r["id"]: short_run_label(r, i) for i, r in enumerate(runs)}
                            with ui.column().classes("w-full p-2.5 gap-1.5 ll-divider-t"):
                                ui.label("Pairwise Mann-Whitney U (Holm-adjusted)").classes("ll-facet-label")
                                with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-1"):
                                    for p in consistency["pairwise"]:
                                        a = label_by_id.get(p["run_a_id"], p["run_a_title"])
                                        b = label_by_id.get(p["run_b_id"], p["run_b_title"])
                                        bg = "background-color: var(--ll-warning-bg);" if p["significant"] else ""
                                        with ui.row().classes(
                                            "items-center justify-between gap-2 px-2 py-1 ll-border text-[11px]"
                                        ).style(f"border-radius: 2px; {bg}").tooltip(
                                            f"Raw p = {fmt_p(p['p_raw'])} | Holm p = {fmt_p(p['p_adj'])}"
                                        ):
                                            ui.label(f"{a} vs {b}").classes("truncate ll-text")
                                            with ui.row().classes("gap-2 shrink-0 ll-num"):
                                                ui.label(f"Δ {p['median_diff_ms']:+.2f}").classes("ll-text-muted")
                                                ui.label(f"p={fmt_p(p['p_adj'])}").classes(
                                                    "ll-text-warning font-semibold" if p["significant"] else "ll-text-positive"
                                                )

                # Right 40%: Pooled Pipeline Decomposition & Telemetry
                with ui.element("div").classes("ll-lower-col").style("flex: 1;"):
                    with ui.row().classes("w-full items-center justify-between ll-col-head"):
                        ui.label("Pooled Pipeline & Telemetry").classes("ll-section-label")
                        ui.label("OSLTT + PM / CFX").classes("ll-num text-[11px] ll-text-subtle")

                    with ui.element("div").classes("ll-col-scroll"):
                        pc_meds = [
                            float(r["pc_latency_stats"]["median"])
                            for r in runs
                            if r.get("pc_latency_stats") and r["pc_latency_stats"].get("median") is not None
                        ]
                        if agg["median"] is not None and pc_meds:
                            pooled_sw = float(np.mean(pc_meds))
                            total_med = float(agg["median"])
                            pooled_hw = total_med - pooled_sw
                            sw_pct = min(90.0, max(15.0, (pooled_sw / max(total_med, 0.1)) * 100.0)) if pooled_hw >= 0 else 100.0
                            with ui.column().classes("w-full p-3 ll-border-b gap-1.5"):
                                with ui.row().classes("w-full items-center justify-between text-[11px]"):
                                    ui.label("E2E Pipeline Decomposition (Median)").classes("ll-text-muted")
                                    ui.label(f"{fmt(total_med)} ms Total E2E").classes("ll-num font-semibold ll-text")
                                with ui.element("div").classes("ll-pipe-bar"):
                                    with ui.element("div").classes("flex items-center justify-center px-1 truncate").style(
                                        f"width: {sw_pct:.1f}%; background: var(--ll-accent); color: #FFFFFF;"
                                    ):
                                        ui.label(f"SW PC: {fmt(pooled_sw, 1)} ms")
                                    if pooled_hw > 0.05:
                                        with ui.element("div").classes("flex items-center justify-center px-1 truncate").style(
                                            f"width: {100.0 - sw_pct:.1f}%; background: var(--ll-warning); color: #1A1A1C;"
                                        ):
                                            ui.label(f"HW: {fmt(pooled_hw, 1)} ms")
                                if pooled_hw < 0.0 and has_reprojection_warp(tc):
                                    ui.label(f"Frame Warp Savings vs SW PC: {pooled_hw:+.2f} ms").classes(
                                        "ll-num text-[11px] ll-text-info font-semibold"
                                    )

                        ref_run = next((r for r in runs if r.get("hw_telemetry") or r.get("frame_time") or r.get("pm_frametime")), None)
                        if ref_run:
                            _render_telemetry_cells(_telemetry_cells_from_run(ref_run))
                        else:
                            ui.label("Attach PresentMon or CapFrameX captures to view hardware & frame-time telemetry.").classes(
                                "text-xs ll-text-subtle p-3"
                            )

        # =====================================================================
        # LEVEL 3: INDIVIDUAL RUN VIEW (Shot Scatter + Overhead + 30-Sample Grid)
        # =====================================================================
        def _render_level3_run(tc: dict[str, Any], run_id: int) -> None:
            cid = int(tc["id"])
            data = services.list_test_runs(cid)
            r = next((x for x in data["runs"] if int(x["id"]) == run_id), None)
            if not r:
                _render_level2_case(tc)
                return

            measurements = r.get("measurements") or []
            lat_src = r.get("latency_source")
            is_hw_lat = (lat_src or {}).get("measurement_class") == "HARDWARE_MEASUREMENT"
            src_sys = "OSLTT" if is_hw_lat else ((lat_src or {}).get("source_system") or "PRESENTMON")
            diag = r.get("diagnostics") or {"flags": [], "outlier_shot_ids": [], "outlier_reasons": {}}
            med_val = diag.get("median_ms")
            iqr_fence = diag.get("upper_fence_ms")
            outlier_reasons: dict[int, str] = {
                int(k): str(v) for k, v in (diag.get("outlier_reasons") or {}).items()
            }
            all_out_ids = {int(x) for x in (diag.get("outlier_shot_ids") or [])}
            active_out_ids = [
                int(m.get("sample_row_id", m["id"]))
                for m in measurements
                if not m.get("is_excluded") and int(m.get("sample_row_id", m["id"])) in all_out_ids
            ]
            out_cnt = len(active_out_ids)
            captures = r.get("captures") or []
            prov_txt = " + ".join(cap["source_system"] for cap in captures) + (" · Shared" if r.get("is_shared") else "")

            def toggle_sample(sample_row_id: int, new_excluded: bool, label_num: int) -> None:
                services.set_sample_excluded(src_sys, sample_row_id, new_excluded)
                ui.notify(
                    f"Sample #{label_num} {'excluded' if new_excluded else 're-included'} — stats recalculated",
                    type="info",
                )
                on_data_changed()

            def exclude_all_outliers() -> None:
                if not active_out_ids:
                    return
                n = services.set_samples_excluded_batch(src_sys, active_out_ids, True)
                ui.notify(f"Excluded {n} outlier sample(s) — stats recalculated", type="positive")
                on_data_changed()

            # Hidden uploaders for quick attach from Level 3
            def _att_osltt(b: bytes, fn: str) -> None:
                services.import_osltt_bytes(cid, b, fn, run_id=run_id)
                ui.notify(f"Attached OSLTT {fn}", type="positive")
                on_data_changed()

            def _att_pm(b: bytes, fn: str) -> None:
                services.import_presentmon_bytes(cid, b, fn, run_id=run_id)
                ui.notify(f"Attached PresentMon {fn}", type="positive")
                on_data_changed()

            def _att_cfx(b: bytes, fn: str) -> None:
                services.import_capframex_bytes(run_id, b, fn)
                ui.notify(f"Attached CapFrameX {fn}", type="positive")
                on_data_changed()

            pick_osltt = (
                create_hidden_uploader(accept=".csv", on_bytes=_att_osltt, error_prefix="OSLTT import failed")
                if not r.get("has_osltt")
                else None
            )
            pick_pm = create_hidden_uploader(accept=".csv", on_bytes=_att_pm, error_prefix="PresentMon import failed")
            pick_cfx = create_hidden_uploader(accept=".json", on_bytes=_att_cfx, error_prefix="CapFrameX import failed")

            # Header
            with ui.element("div").classes("ll-detail-header"):
                with ui.row().classes("w-full items-start justify-between gap-2 flex-wrap"):
                    with ui.column().classes("gap-0.5 min-w-0 flex-1"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label(r["title"] or r["file_name"] or f"Run #{run_id}").classes(
                                "ll-num text-[13px] font-semibold ll-text truncate"
                            ).tooltip(r["file_name"] or r["title"])
                            latency_source_pill(lat_src)
                            _render_pattern_badge(r.get("pattern"))
                            if prov_txt:
                                ui.label(prov_txt).classes("text-[11px] ll-text-muted")
                            for flag in diag.get("flags", []):
                                with ui.row().classes("ll-badge ll-badge-warn items-center gap-1"):
                                    ui.icon("flag", size="12px")
                                    ui.label(flag)

                        with ui.row().classes("items-center gap-1.5 text-[11.5px] ll-num ll-text-muted flex-wrap"):
                            ui.label(f"Case #{cid} ({fg_title(tc)}) · Geomean")
                            ui.label(f"{fmt(r['stats']['geomean'])} ms").classes("ll-text font-semibold")
                            ui.label(f"· Median {fmt(r['stats']['median'])} ms · SD ±{fmt(r['stats']['stddev'])} · Outliers:")
                            ui.label(str(out_cnt)).classes(
                                "font-semibold " + ("ll-text-danger" if out_cnt >= 5 else ("ll-text-warning" if out_cnt > 0 else "ll-text-positive"))
                            )

                    with ui.row().classes("items-center gap-1.5 shrink-0 flex-wrap"):
                        ui.button(
                            "Discard & Re-arm",
                            color=None,
                            on_click=lambda: discard_run(cid, run_id, rearm=True),
                        ).props("dense no-caps").classes("ll-btn-danger-soft text-xs px-2.5")

                        excl_btn = ui.button(
                            f"Exclude All Outliers ({out_cnt})",
                            color=None,
                            on_click=exclude_all_outliers,
                        ).props("dense no-caps").classes("ll-btn-warn text-xs px-2.5")
                        if out_cnt == 0:
                            excl_btn.disable()

                        with ui.button(icon="more_vert", color=None).props("flat round dense size=sm").classes(
                            "ll-btn-ghost"
                        ).tooltip("Attach files"):
                            with ui.menu():
                                if pick_osltt is not None:
                                    with ui.menu_item(on_click=pick_osltt):
                                        ui.label("Attach OSLTT CSV").classes("text-xs")
                                with ui.menu_item(on_click=pick_pm):
                                    ui.label("Replace PresentMon CSV" if r.get("has_presentmon") else "Attach PresentMon CSV").classes("text-xs")
                                with ui.menu_item(on_click=pick_cfx):
                                    ui.label("Replace CapFrameX JSON" if r.get("has_capframex") else "Attach CapFrameX JSON").classes("text-xs")

                        ui.button(
                            f"Back to Case #{cid}",
                            icon="arrow_back",
                            color=None,
                            on_click=lambda: select_level2(cid),
                        ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-2")

            # Upper ECharts Pane (~46%): Shot-by-Shot Scatter + Line + MarkLines
            with ui.element("div").classes("ll-upper-chart").style("flex: 0 0 46%;"):
                if not measurements:
                    with ui.column().classes("w-full h-full items-center justify-center"):
                        ui.label("No latency samples in this run.").classes("text-xs ll-text-muted")
                else:
                    # Decimate display only if extremely large PresentMon trace (> 1500 frames)
                    step = max(1, len(measurements) // 1500)
                    plot_m = measurements[::step]
                    x_labels = [f"#{m['sample_index']}" if is_hw_lat else f"F{m['sample_index']}" for m in plot_m]
                    line_data = [None if m.get("is_excluded") else round(float(m["latency_ms"]), 3) for m in plot_m]

                    base_clr = pal["positive"] if is_hw_lat else pal["accent"]
                    scatter_pts: list[dict[str, Any]] = []
                    for pos, m in enumerate(plot_m):
                        s_rid = int(m.get("sample_row_id", m["id"]))
                        is_excl = bool(m.get("is_excluded"))
                        is_out = (not is_excl) and (s_rid in all_out_ids)
                        val = round(float(m["latency_ms"]), 3)
                        pt_clr = (
                            pal["text_muted"]
                            if is_excl
                            else ((pal["danger"] if out_cnt >= 5 else pal["warning"]) if is_out else base_clr)
                        )
                        scatter_pts.append(
                            {
                                "value": [pos, val],
                                "sampleRowId": s_rid,
                                "sampleIndex": int(m["sample_index"]),
                                "isExcluded": is_excl,
                                "isOutlier": is_out,
                                "reason": outlier_reasons.get(s_rid, ""),
                                "symbol": "emptyCircle" if is_excl else "circle",
                                "symbolSize": 9 if is_out else (6 if len(plot_m) <= 250 else 4),
                                "itemStyle": {
                                    "color": pt_clr,
                                    "borderColor": pal["danger"] if is_out else pt_clr,
                                    "borderWidth": 1.5 if is_excl else 1,
                                    "opacity": 0.45 if is_excl else 1.0,
                                },
                            }
                        )

                    mark_lines, mark_areas, ref_y_vals = build_sd_reference_overlays(
                        pal,
                        median=med_val,
                        mean=r["stats"].get("mean"),
                        stddev=r["stats"].get("stddev"),
                        upper_fence=iqr_fence,
                    )
                    y_min, y_max = compute_y_bounds(
                        (float(m["latency_ms"]) for m in plot_m),
                        extra_vals=ref_y_vals,
                        pad_lo=0.12,
                        pad_hi=0.14,
                    )

                    def on_dot_click(e: Any) -> None:
                        if isinstance(e.data, dict) and e.data.get("sampleRowId") is not None:
                            toggle_sample(
                                int(e.data["sampleRowId"]),
                                not bool(e.data.get("isExcluded")),
                                int(e.data.get("sampleIndex", 0)),
                            )

                    dot_tooltip_js = (
                        "function(p) {"
                        "  const d = p.data || {};"
                        "  const val = Array.isArray(d.value) ? d.value[1] : p.value;"
                        "  const status = d.isExcluded ? 'EXCLUDED' : (d.isOutlier ? 'OUTLIER' : 'OK');"
                        "  const reason = d.reason ? ('<br/><span style=\"color:" + pal["warning"] + "\">' + d.reason + '</span>') : '';"
                        "  return '<div style=\"font-family:JetBrains Mono,Consolas,monospace;font-size:12px\">'"
                        "    + '<b>' + p.name + '</b>: ' + Number(val).toFixed(3) + ' ms'"
                        "    + '<br/>Status: <b>' + status + '</b>' + reason"
                        "    + '<br/><span style=\"color:" + pal["text_muted"] + "\">Click dot to toggle exclude</span></div>';"
                        "}"
                    )

                    line_series: dict[str, Any] = {
                        "name": "Series",
                        "type": "line",
                        "data": line_data,
                        "connectNulls": True,
                        "showSymbol": False,
                        "lineStyle": {"color": base_clr, "width": 1.4, "opacity": 0.5},
                        "markLine": {"silent": True, "symbol": "none", "data": mark_lines},
                    }
                    if mark_areas:
                        line_series["markArea"] = {"silent": True, "data": mark_areas}

                    ui.echart(
                        {
                            "backgroundColor": pal["surface"],
                            "animationDuration": 140,
                            "grid": {"left": 58, "right": 26, "top": 24, "bottom": 28},
                            "tooltip": echart_tooltip(pal, formatter_js=dot_tooltip_js),
                            "xAxis": echart_category_axis(pal, x_labels, mono=True, text_muted=True),
                            "yAxis": echart_value_axis(
                                pal,
                                name="Total E2E (ms)" if is_hw_lat else "PC Latency (ms)",
                                min_val=y_min,
                                max_val=y_max,
                                show_grid=True,
                            ),
                            "series": [
                                line_series,
                                {
                                    "name": "Samples",
                                    "type": "scatter",
                                    "data": scatter_pts,
                                    "z": 6,
                                },
                            ],
                        },
                        on_point_click=on_dot_click,
                    ).classes("ll-echart-box")

            # Lower 2-Column Split (~54%): Left Derived Overhead & Telemetry (45%) + Right Samples Grid (55%)
            with ui.element("div").classes("ll-lower-split"):
                # Left 45%: Derived Overhead + 3-col Hardware Telemetry
                with ui.element("div").classes("ll-lower-col ll-lower-col-left").style("flex: 0 0 45%;"):
                    with ui.row().classes("w-full items-center justify-between ll-col-head"):
                        ui.label("Derived Overhead & Hardware Telemetry").classes("ll-section-label")

                    if r.get("peripheral_display_overhead_ms") is not None and r.get("pc_latency_stats"):
                        pc_med = float(r["pc_latency_stats"]["median"])
                        oh = float(r["peripheral_display_overhead_ms"])
                        has_warp = has_reprojection_warp(tc)
                        with ui.column().classes("w-full ll-callout ll-callout-ok ll-border-b gap-0.5 ll-num text-[11.5px] shrink-0"):
                            ui.label(f"OSLTT E2E Med: {fmt(r['stats']['median'])} ms").classes("ll-text font-semibold")
                            ui.label(f"{r.get('pc_latency_source') or 'PC Latency'} Med: {fmt(pc_med)} ms").classes("ll-text-info")
                            if oh < 0.0 and has_warp:
                                ui.label(f"Frame Warp Savings vs SW PC: {oh:+.2f} ms").classes("ll-text-info font-semibold")
                            elif oh < 0.0:
                                ui.label(f"E2E vs SW PC Delta: {oh:+.2f} ms").classes("ll-text-warning font-semibold")
                            else:
                                ui.label(f"Derived Peripheral + Display Overhead: {fmt(oh)} ms").classes("ll-text-warning font-semibold")

                    with ui.element("div").classes("ll-col-scroll"):
                        if r.get("note"):
                            ui.label(f"Note: {r['note']}").classes("text-xs ll-text-muted px-3 py-2 ll-divider-b")
                        cells = _telemetry_cells_from_run(r)
                        if cells:
                            _render_telemetry_cells(cells)
                        else:
                            ui.label("No companion PresentMon / CapFrameX telemetry attached to this run.").classes(
                                "text-xs ll-text-subtle p-3"
                            )

                # Right 55%: Dense Scrollable Samples Table
                incl_n = int(r["stats"]["count"])
                excl_n = max(0, len(measurements) - incl_n)
                with ui.element("div").classes("ll-lower-col").style("flex: 1;"):
                    with ui.row().classes("w-full items-center justify-between ll-col-head gap-2"):
                        ui.label(f"Samples ({incl_n} included · {excl_n} excluded)").classes("ll-section-label")
                        ui.label("Click dot on chart or checkbox to toggle").classes("text-[11px] ll-text-subtle")

                    with ui.element("div").classes("ll-col-scroll"):
                        if len(measurements) > _MAX_INLINE_SAMPLES:
                            with ui.column().classes("p-3 gap-1.5 text-xs ll-text-muted ll-num"):
                                ui.label(
                                    f"High-frequency {src_sys} trace ({len(measurements):,} samples): "
                                    f"Min {fmt(r['stats']['min'])} · Med {fmt(r['stats']['median'])} · "
                                    f"P95 {fmt(r['stats']['p95'])} · Max {fmt(r['stats']['max'])} ms"
                                )
                                ui.label(
                                    f"Inline per-sample checkboxes are enabled for captures with ≤ {_MAX_INLINE_SAMPLES} samples. "
                                    "You can still click individual outlier dots on the chart above or use 'Exclude All Outliers'."
                                ).classes("text-[11px] ll-text-subtle")
                        else:
                            with ui.row().classes(
                                "w-full ll-table-head px-2.5 py-1.5 items-center flex-nowrap gap-2 sticky top-0 z-10"
                            ):
                                ui.label("#").classes("w-10 shrink-0")
                                if is_hw_lat:
                                    ui.label("Click").classes("w-14 text-right shrink-0")
                                    ui.label("Proc").classes("w-14 text-right shrink-0")
                                    ui.label("Display").classes("w-16 text-right shrink-0")
                                else:
                                    ui.label("Time (s)").classes("w-20 text-right shrink-0")
                                ui.label("Total (ms)").classes("w-20 text-right shrink-0")
                                ui.label("Flag").classes("flex-1 min-w-0")
                                ui.label("Exclude").classes("w-14 text-right shrink-0")

                            for m in measurements:
                                s_rid = int(m.get("sample_row_id", m["id"]))
                                is_excl = bool(m.get("is_excluded"))
                                is_out = (not is_excl) and (s_rid in all_out_ids)
                                row_cls = "w-full ll-flat-row items-center px-2.5 py-1 flex-nowrap gap-2 text-xs ll-num"
                                if is_excl:
                                    row_cls += " ll-flat-row--excluded"
                                elif is_out:
                                    row_cls += " ll-flat-row--outlier"

                                with ui.row().classes(row_cls):
                                    ui.label(f"#{m['sample_index']}" if is_hw_lat else f"F{m['sample_index']}").classes(
                                        "w-10 shrink-0 ll-text-subtle"
                                    )
                                    if is_hw_lat:
                                        ui.label(fmt(m.get("click_time_ms"), 3)).classes("w-14 text-right shrink-0 ll-text-muted")
                                        ui.label(fmt(m.get("processing_latency_ms"), 3)).classes("w-14 text-right shrink-0 ll-text-subtle")
                                        ui.label(fmt(m.get("display_latency_ms"), 3)).classes("w-16 text-right shrink-0 ll-text")
                                    else:
                                        ts_txt = f"{fmt(m.get('timestamp_s'), 2)}s" if m.get("timestamp_s") is not None else "—"
                                        ui.label(ts_txt).classes("w-20 text-right shrink-0 ll-text-muted")

                                    tot_cls = "ll-text-danger" if is_out else ("ll-text-positive" if is_hw_lat else "ll-text-info")
                                    ui.label(fmt(m["latency_ms"], 3)).classes(f"w-20 text-right shrink-0 font-semibold {tot_cls}")

                                    with ui.element("div").classes("flex-1 min-w-0"):
                                        if is_excl:
                                            ui.label("EXCLUDED").classes("ll-badge ll-badge-neutral")
                                        elif is_out:
                                            reason_txt = outlier_reasons.get(s_rid) or (
                                                f"Exceeds IQR upper fence ({fmt(iqr_fence)} ms)" if iqr_fence else "Statistical outlier"
                                            )
                                            ui.label("OUTLIER").classes("ll-badge ll-badge-warn").tooltip(reason_txt)
                                        else:
                                            ui.label("OK").classes("text-xs ll-text-subtle")

                                    with ui.row().classes("w-14 justify-end shrink-0"):
                                        ui.checkbox(
                                            value=is_excl,
                                            on_change=lambda e, xrid=s_rid, sidx=int(m["sample_index"]): toggle_sample(
                                                xrid, bool(e.value), sidx
                                            ),
                                        ).props("dense")

        detail_pane()
