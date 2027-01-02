from __future__ import annotations

import json
from typing import Any

from nicegui import background_tasks, run, ui

from analysis.compare import (
    CompareItem,
    OSLTT_BAR_AGGS,
    OSLTT_COMPARE_METRICS,
    PM_BAR_METRICS,
    PM_LINE_METRICS,
    compute_compare_bars,
    compute_compare_distribution,
    compute_compare_lines_and_lshape,
    compute_compare_variances,
    compute_compare_waveforms,
    list_compare_candidates,
)
from analysis.invariants import format_upscaling_stage_label, upscaling_stages_for_case
from analysis.sc_telemetry import leaf_location, short_shard_id
from analysis.settings import format_setting_token, parse_json_dict
import services
from ui.colors import (
    COMPARE_SWATCH_PRESETS,
    assign_compare_tray_colors,
)
from ui.echart_helpers import (
    build_compare_bars_option,
    build_compare_distribution_option,
    build_compare_lines_option,
    build_compare_lshape_option,
    build_compare_variances_option,
    build_compare_waveform_strip_option,
    build_compare_waveforms_overlaid_option,
    echart_palette,
)
from ui.helpers import (
    build_author_filter_options,
    current_client,
    fmt,
    format_compact_count,
    matches_author_filter,
    safe_notify,
    segmented_toggle,
)
from ui.refresh_coalescer import guard_refreshable
from ui.sc_telemetry_views import format_sc_meta_tooltip, open_sc_series_dialog
from ui.workbench_helpers import (
    build_compare_case_labels,
    format_compare_run_label,
)


_MAX_TRAY_ITEMS = 10

_COMPARE_SUBTABS: tuple[tuple[str, str, str], ...] = (
    ("bars", "Bar Charts", "bar_chart"),
    ("lines", "Line Charts / L-Shapes", "show_chart"),
    ("variances", "Variances", "stacked_bar_chart"),
    ("distribution", "Distribution", "area_chart"),
    ("waveforms", "Waveforms", "waves"),
)

_SWATCH_PRESETS: tuple[str, ...] = COMPARE_SWATCH_PRESETS


def ensure_compare_state(ui_state: dict[str, Any], active_project_id: int | None) -> dict[str, Any]:
    """Ensure persistent Compare session state exists on ui_state across tab switches."""
    cs = ui_state.setdefault(
        "compare_state",
        {
            "tray": [],  # list of dicts: {kind, id, label, sublabel, case_meta, visible, custom_color, key}
            "subtab": "bars",
            "domain": "OSLTT",
            "osltt_metric": "centroid",
            "osltt_agg": "geomean",
            "pm_bar_metric": "avg_fps",
            "pm_line_metric": "display_time",
            "var_preset": "tight",
            "var_full_scale": False,
            "lshape_full_cdf": False,
            "wf_layout": "overlaid",  # "overlaid" | "stacked"
            "wf_normalized": True,
            "wf_zoom": "transition",
            "wf_show_raw": True,
            "wf_show_iqr": True,
            "show_labels": True,
            "sort_best_first": False,
            "show_slider": True,
            "picker_open": True,
            "picker_scope": "active",  # "active" | "all" | int project_id
            "picker_search": "",
            "picker_filter": "all",  # "all" | "cases" | "runs"
            "picker_author": "all",  # "all" | "mine" | <author_id>
            "expanded_cases": set(),
            "last_active_pid": active_project_id,
        },
    )
    cs.setdefault("expanded_cases", set())
    cs.setdefault("sort_best_first", False)
    cs.setdefault("picker_author", "all")
    cs["last_active_pid"] = active_project_id
    return cs


def _format_count_short(n: int) -> str:
    return format_compact_count(n)


def _render_compare_pills(pill_dicts: list[dict[str, Any]]) -> None:
    """Render compact variance-aware pills matching Workbench Outliner card styling."""
    if not pill_dicts:
        return
    with ui.row().classes("items-center gap-1 flex-wrap"):
        for p in pill_dicts:
            cls = str(p.get("css_class") or f"ll-tag {p.get('tone') or 'll-tag-neutral'}")
            sty = str(p.get("css_style") or "")
            lbl = ui.label(str(p.get("text") or "")).classes(cls)
            if sty:
                lbl.style(sty)
            if p.get("tooltip"):
                lbl.tooltip(str(p["tooltip"]))


def _build_case_label(
    tc: dict[str, Any],
    *,
    context_cases: list[dict[str, Any]] | None = None,
    include_project: bool = False,
    include_author: bool = False,
    ref_data: dict[str, Any] | None = None,
    dark_mode: bool = True,
) -> str:
    """Build variance-aware case label via shared `build_compare_case_labels()`."""
    cid = int(tc["id"])
    lbl_map = build_compare_case_labels(
        [tc],
        context_cases=context_cases,
        include_case_id=True,
        include_app_name=True,
        ref_data=ref_data,
        dark_mode=dark_mode,
    )
    base = str((lbl_map.get(cid) or {}).get("short_label") or f"#{cid}")
    if include_project and tc.get("project_name"):
        base += f" [{tc['project_name']}]"
    if include_author and tc.get("author_name"):
        base += f" ({tc['author_name']})"
    return base


def _build_tray_sublabel(
    kind: str,
    *,
    run_count: int = 0,
    osltt_shots: int = 0,
    pm_frames: int = 0,
    has_waveforms: bool = False,
) -> str:
    bits: list[str] = []
    if kind == "case" and run_count > 0:
        bits.append(f"{run_count} run{'s' if run_count != 1 else ''}")
    if osltt_shots > 0:
        bits.append(f"{osltt_shots} shots")
    if pm_frames > 0:
        bits.append(f"{_format_count_short(pm_frames)} PM")
    if has_waveforms:
        bits.append("WF")
    return " · ".join(bits) if bits else "No telemetry"


def add_item_to_compare_tray(
    ui_state: dict[str, Any],
    *,
    kind: str,
    item_id: int,
    label: str,
    case_meta: dict[str, Any] | None = None,
    sublabel: str = "",
    project_name: str = "",
    run_index: int | None = None,
    run_note: str | None = None,
    custom_label: str = "",
) -> tuple[bool, str]:
    """Append a Case or Run to the persistent Compare tray (deduplicated, capped at 10 items)."""
    cs = ensure_compare_state(ui_state, ui_state.get("project_id"))
    tray: list[dict[str, Any]] = cs["tray"]
    key = (str(kind).lower(), int(item_id))
    for existing in tray:
        if (existing["kind"], int(existing["id"])) == key:
            existing["visible"] = True
            return False, f"{existing.get('label') or label} is already in Compare"
    if len(tray) >= _MAX_TRAY_ITEMS:
        return False, f"Compare tray is full (max {_MAX_TRAY_ITEMS} items)"

    tray.append(
        {
            "kind": key[0],
            "id": key[1],
            "label": label,
            "custom_label": str(custom_label or "").strip(),
            "sublabel": sublabel,
            "project_name": project_name,
            "case_meta": dict(case_meta) if isinstance(case_meta, dict) else None,
            "run_index": int(run_index) if run_index is not None else None,
            "run_note": str(run_note or "").strip() if run_note else "",
            "visible": True,
            "custom_color": "",
        }
    )
    return True, f"Added {label} to Compare ({len(tray)})"


def render_compare_tab(
    ui_state: dict[str, Any],
    *,
    active_project_id: int | None,
    dark_mode: bool = True,
    ui_density: str = "comfortable",
) -> None:
    """Render Tab 3: 3-Column Interactive Compare Workspace (Picker | Chart Stage | Comparisons Tray)."""
    cs = ensure_compare_state(ui_state, active_project_id)
    pal = echart_palette(dark_mode, density=ui_density)
    projects = ui_state.get("projects") or services.list_projects()
    ref_meta = services.get_reference_data()
    local_author_id = str(ref_meta.get("local_author_id") or "")
    ref_authors: list[dict[str, Any]] = list(ref_meta.get("authors") or [])
    is_multi_author = bool(ref_meta.get("is_multi_author"))
    client = current_client()

    # Local mutable view state
    view_state: dict[str, Any] = {
        "candidates": [],
        "picker_loading": True,
        "picker_seq": 0,
        "chart_loading": False,
        "chart_error": None,
        "chart_payload": None,
        "chart_seq": 0,
        "primary_chart_id": None,
        "sc_meta_by_key": {},
        "sc_meta_seq": 0,
    }
    safe_refs: dict[str, Any] = {}

    def _resolved_tray_colors() -> list[str]:
        return assign_compare_tray_colors(cs["tray"], dark_mode=dark_mode)

    def _sync_tray_labels() -> None:
        """Recompute variance-aware labels across the active tray (preserving explicit custom_label)."""
        tray: list[dict[str, Any]] = cs["tray"]
        if not tray:
            return
        cands_by_id: dict[int, dict[str, Any]] = {
            int(c["id"]): c for c in (view_state.get("candidates") or ()) if c.get("id") is not None
        }
        run_info_by_rid: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
        for c in cands_by_id.values():
            for r in (c.get("runs") or ()):
                if r.get("id") is not None:
                    run_info_by_rid[int(r["id"])] = (c, r)

        tray_cases: list[dict[str, Any]] = []
        seen_cids: set[int] = set()
        resolved_meta_per_item: list[tuple[dict[str, Any] | None, dict[str, Any] | None]] = []
        for item in tray:
            kind = str(item.get("kind") or "case").lower()
            iid = int(item["id"])
            tc_meta = item.get("case_meta") if isinstance(item.get("case_meta"), dict) else None
            r_obj: dict[str, Any] | None = None
            if kind == "case" and iid in cands_by_id:
                tc_meta = cands_by_id[iid]
                item["case_meta"] = dict(tc_meta)
            elif kind == "run" and iid in run_info_by_rid:
                tc_meta, r_obj = run_info_by_rid[iid]
                item["case_meta"] = dict(tc_meta)
                if item.get("run_index") is None and r_obj.get("index") is not None:
                    item["run_index"] = int(r_obj["index"])
                if not item.get("run_note") and r_obj.get("note"):
                    item["run_note"] = str(r_obj["note"]).strip()
            elif tc_meta is not None and tc_meta.get("id") is not None and int(tc_meta["id"]) in cands_by_id:
                tc_meta = cands_by_id[int(tc_meta["id"])]
                item["case_meta"] = dict(tc_meta)
            resolved_meta_per_item.append((tc_meta, r_obj))
            if tc_meta is not None and tc_meta.get("id") is not None:
                cid = int(tc_meta["id"])
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    tray_cases.append(tc_meta)

        if not tray_cases:
            return

        ctx_cases = view_state.get("candidates") or None
        lbl_map = build_compare_case_labels(
            tray_cases,
            context_cases=ctx_cases,
            include_case_id=True,
            include_app_name=True,
            ref_data=ref_meta,
            dark_mode=dark_mode,
        )
        proj_names = {
            str(it.get("project_name") or (m.get("project_name") if m else "") or "").strip()
            for it, (m, _r) in zip(tray, resolved_meta_per_item)
        }
        proj_names.discard("")
        multi_proj_tray = len(proj_names) > 1

        for item, (tc_meta, r_obj) in zip(tray, resolved_meta_per_item):
            if str(item.get("custom_label") or "").strip():
                item["label"] = str(item["custom_label"]).strip()
                continue
            if tc_meta is None or tc_meta.get("id") is None:
                continue
            cid = int(tc_meta["id"])
            info = lbl_map.get(cid)
            if not info:
                continue
            p_name = str(item.get("project_name") or tc_meta.get("project_name") or "").strip() if multi_proj_tray else ""
            auth_name = (
                str((r_obj or {}).get("author_name") or tc_meta.get("author_name") or "").strip()
                if is_multi_author
                else ""
            )
            if str(item.get("kind") or "case").lower() == "run":
                r_idx = item.get("run_index")
                if r_idx is None and r_obj is not None and r_obj.get("index") is not None:
                    r_idx = int(r_obj["index"])
                r_note = item.get("run_note") or ((r_obj or {}).get("note") if r_obj else None)
                if r_idx is not None:
                    item["label"] = format_compare_run_label(
                        info,
                        int(r_idx),
                        case_id=cid,
                        run_note=r_note,
                        project_name=p_name or None,
                        author_name=auth_name or None,
                    )
                else:
                    lbl = f"{info['short_label']} · Run #{int(item['id'])}"
                    if p_name:
                        lbl += f" [{p_name}]"
                    if auth_name:
                        lbl += f" ({auth_name})"
                    item["label"] = lbl
            else:
                lbl = str(info["short_label"])
                if p_name:
                    lbl += f" [{p_name}]"
                if auth_name:
                    lbl += f" ({auth_name})"
                item["label"] = lbl

    def _build_compare_items() -> list[CompareItem]:
        _sync_tray_labels()
        colors = _resolved_tray_colors()
        out: list[CompareItem] = []
        for item, clr in zip(cs["tray"], colors):
            out.append(
                CompareItem(
                    kind=str(item["kind"]),
                    id=int(item["id"]),
                    label=str(item["label"]),
                    color=clr,
                    visible=bool(item.get("visible", True)),
                )
            )
        return out

    def _resolve_picker_pid() -> int | None:
        sc = cs.get("picker_scope", "active")
        if sc == "all":
            return None
        if sc == "active":
            return int(active_project_id) if active_project_id is not None else None
        try:
            return int(sc)
        except (TypeError, ValueError):
            return None

    def _refresh_picker() -> None:
        if fn := safe_refs.get("picker"):
            fn()

    def _refresh_tray() -> None:
        if fn := safe_refs.get("tray"):
            fn()

    def _refresh_stage() -> None:
        if fn := safe_refs.get("stage"):
            fn()

    async def _load_candidates() -> None:
        view_state["picker_seq"] += 1
        my_seq = view_state["picker_seq"]
        view_state["picker_loading"] = True
        _refresh_picker()
        pid = _resolve_picker_pid()
        search_q = str(cs.get("picker_search") or "")
        try:
            cands = await run.io_bound(list_compare_candidates, pid, search_q)
        except Exception as exc:
            if my_seq != view_state["picker_seq"]:
                return
            view_state["candidates"] = []
            view_state["picker_loading"] = False
            safe_notify(f"Failed loading compare library: {exc}", client=client, type="negative")
            _refresh_picker()
            return
        if my_seq != view_state["picker_seq"]:
            return
        view_state["candidates"] = cands
        view_state["picker_loading"] = False
        prev_labels = [str(it.get("label") or "") for it in cs["tray"]]
        _sync_tray_labels()
        new_labels = [str(it.get("label") or "") for it in cs["tray"]]
        _refresh_picker()
        if prev_labels != new_labels:
            _refresh_tray()
            if cs["tray"]:
                _trigger_chart_reload()

    async def _load_active_chart() -> None:
        view_state["chart_seq"] += 1
        my_seq = view_state["chart_seq"]
        items = _build_compare_items()
        vis_items = [it for it in items if it.visible]
        if not vis_items:
            view_state["chart_loading"] = False
            view_state["chart_error"] = None
            view_state["chart_payload"] = None
            _refresh_stage()
            return

        view_state["chart_loading"] = True
        view_state["chart_error"] = None
        _refresh_stage()

        subtab = str(cs.get("subtab") or "bars")
        dom = str(cs.get("domain") or "OSLTT")

        try:
            if subtab == "bars":
                metric = cs["osltt_metric"] if dom == "OSLTT" else cs["pm_bar_metric"]
                payload = await run.io_bound(
                    compute_compare_bars,
                    vis_items,
                    dom,
                    metric,
                    agg=cs["osltt_agg"],
                    sort_best_first=bool(cs.get("sort_best_first", False)),
                )
            elif subtab == "lines":
                metric = cs["osltt_metric"] if dom == "OSLTT" else cs["pm_line_metric"]
                payload = await run.io_bound(
                    compute_compare_lines_and_lshape,
                    vis_items,
                    dom,
                    metric,
                    max_points=2000,
                    full_cdf=bool(cs.get("lshape_full_cdf", False)),
                )
            elif subtab == "variances":
                metric = cs["osltt_metric"] if dom == "OSLTT" else cs["pm_line_metric"]
                payload = await run.io_bound(
                    compute_compare_variances,
                    vis_items,
                    dom,
                    metric,
                    preset=str(cs.get("var_preset") or "tight"),
                )
            elif subtab == "distribution":
                metric = cs["osltt_metric"] if dom == "OSLTT" else cs["pm_line_metric"]
                payload = await run.io_bound(
                    compute_compare_distribution,
                    vis_items,
                    dom,
                    metric,
                )
            else:
                payload = await run.io_bound(
                    compute_compare_waveforms,
                    vis_items,
                    normalized=bool(cs.get("wf_normalized", True)),
                    max_traces_per_item=60,
                )
        except Exception as exc:
            if my_seq != view_state["chart_seq"]:
                return
            view_state["chart_loading"] = False
            view_state["chart_error"] = str(exc)
            view_state["chart_payload"] = None
            _refresh_stage()
            return

        if my_seq != view_state["chart_seq"]:
            return
        view_state["chart_loading"] = False
        view_state["chart_error"] = None
        view_state["chart_payload"] = payload
        _refresh_stage()

    async def _load_tray_sc_meta() -> None:
        view_state["sc_meta_seq"] += 1
        my_seq = view_state["sc_meta_seq"]
        keys = [(str(it["kind"]).lower(), int(it["id"])) for it in cs["tray"]]
        if not keys:
            view_state["sc_meta_by_key"] = {}
            return
        try:
            loaded = await run.io_bound(services.get_items_sc_telemetry_meta, keys)
        except Exception:
            return
        if my_seq != view_state["sc_meta_seq"]:
            return
        view_state["sc_meta_by_key"] = loaded
        _refresh_tray()

    def _trigger_chart_reload() -> None:
        background_tasks.create(_load_active_chart())
        background_tasks.create(_load_tray_sc_meta())

    def _trigger_picker_reload() -> None:
        background_tasks.create(_load_candidates())

    def _export_active_png() -> None:
        bg_hex = pal["surface"]
        header_bg_hex = pal["bg"]
        border_hex = pal["grid"]
        text_hex = pal["text"]
        muted_hex = pal["text_muted"]
        subtab = str(cs.get("subtab") or "compare")
        cfg_json = json.dumps(
            {
                "bg": bg_hex,
                "headerBg": header_bg_hex,
                "border": border_hex,
                "text": text_hex,
                "muted": muted_hex,
                "filename": f"back_porch_compare_{subtab}.png",
            }
        )
        ui.run_javascript(
            f"""
            (() => {{
                const cfg = {cfg_json};
                const host = document.getElementById('ll-compare-chart-stage');
                if (!host) return;
                const SCALE = Math.max(2, Math.min(3, Math.ceil(window.devicePixelRatio || 2)));
                const nodes = Array.from(host.querySelectorAll('[_echarts_instance_]'));
                const entries = nodes.map(el => {{
                    let ch = null;
                    if (window.__llGetEChart) ch = window.__llGetEChart(el);
                    if (!ch && typeof getElement === 'function') {{
                        const c = getElement(el);
                        if (c && c.chart) ch = c.chart;
                    }}
                    if (!ch) {{
                        const p = el.__vueParentComponent && el.__vueParentComponent.proxy;
                        ch = p && p.chart ? p.chart : null;
                    }}
                    if (!ch) return null;
                    const cssW = Math.max(1, Math.round(ch.getWidth() || el.clientWidth || 1));
                    const cssH = Math.max(1, Math.round(ch.getHeight() || el.clientHeight || 1));
                    const stripEl = el.closest('[data-ll-export-title]');
                    return {{
                        ch,
                        cssW,
                        cssH,
                        targetW: Math.round(cssW * SCALE),
                        targetH: Math.round(cssH * SCALE),
                        stripTitle: stripEl ? (stripEl.getAttribute('data-ll-export-title') || '') : '',
                        stripMeta: stripEl ? (stripEl.getAttribute('data-ll-export-meta') || '') : '',
                        stripColor: stripEl ? (stripEl.getAttribute('data-ll-export-color') || '') : '',
                    }};
                }}).filter(Boolean);
                if (!entries.length) return;

                function _normalizeUrl(url, cssW, cssH, targetW, targetH) {{
                    if (!url || !url.startsWith('data:image/svg+xml')) return url;
                    try {{
                        let svgText = '';
                        if (url.includes(';base64,')) {{
                            svgText = atob(url.split(';base64,')[1]);
                        }} else {{
                            svgText = decodeURIComponent(url.split(',')[1] || '');
                        }}
                        svgText = svgText.replace(/<svg\\b([^>]*)>/i, (m, attrs) => {{
                            let next = attrs
                                .replace(/\\bwidth\\s*=\\s*["'][^"']*["']/i, '')
                                .replace(/\\bheight\\s*=\\s*["'][^"']*["']/i, '');
                            if (!/\\bviewBox\\s*=/i.test(next)) {{
                                next += ' viewBox="0 0 ' + cssW + ' ' + cssH + '"';
                            }}
                            return '<svg' + next + ' width="' + targetW + '" height="' + targetH + '">';
                        }});
                        return 'data:image/svg+xml;charset=UTF-8,' + encodeURIComponent(svgText);
                    }} catch (_) {{
                        return url;
                    }}
                }}

                const loadPromises = entries.map(ent => new Promise((resolve, reject) => {{
                    const rawUrl = ent.ch.getDataURL({{
                        type: 'png',
                        pixelRatio: SCALE,
                        backgroundColor: cfg.bg,
                    }});
                    const img = new Image();
                    img.onload = () => resolve({{ ...ent, img }});
                    img.onerror = reject;
                    img.src = _normalizeUrl(rawUrl, ent.cssW, ent.cssH, ent.targetW, ent.targetH);
                }}));

                Promise.all(loadPromises).then(loaded => {{
                    const STRIP_HDR_H = Math.round(24 * SCALE);
                    const DIV_H = Math.max(1, Math.round(1 * SCALE));
                    const W = Math.max(...loaded.map(x => x.targetW));
                    let totalH = 0;
                    loaded.forEach((item, idx) => {{
                        if (idx > 0) totalH += DIV_H;
                        if (item.stripTitle) totalH += STRIP_HDR_H;
                        totalH += item.targetH;
                    }});

                    const c = document.createElement('canvas');
                    c.width = W;
                    c.height = totalH;
                    const ctx = c.getContext('2d');
                    ctx.fillStyle = cfg.bg;
                    ctx.fillRect(0, 0, W, totalH);

                    let y = 0;
                    loaded.forEach((item, idx) => {{
                        if (idx > 0) {{
                            ctx.fillStyle = cfg.border;
                            ctx.fillRect(0, y, W, DIV_H);
                            y += DIV_H;
                        }}
                        if (item.stripTitle) {{
                            ctx.fillStyle = cfg.headerBg;
                            ctx.fillRect(0, y, W, STRIP_HDR_H);
                            if (item.stripColor) {{
                                ctx.fillStyle = item.stripColor;
                                ctx.fillRect(0, y, Math.round(3 * SCALE), STRIP_HDR_H);
                            }}
                            ctx.textBaseline = 'middle';
                            const midY = y + STRIP_HDR_H / 2;
                            ctx.fillStyle = cfg.text;
                            ctx.font = '600 ' + Math.round(11 * SCALE) + 'px "Roboto Condensed", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
                            ctx.textAlign = 'left';
                            ctx.fillText(item.stripTitle, Math.round(10 * SCALE), midY);
                            if (item.stripMeta) {{
                                ctx.fillStyle = cfg.muted;
                                ctx.font = '400 ' + Math.round(10.5 * SCALE) + 'px "JetBrains Mono", Consolas, monospace';
                                ctx.textAlign = 'right';
                                ctx.fillText(item.stripMeta, W - Math.round(10 * SCALE), midY);
                            }}
                            ctx.fillStyle = cfg.border;
                            ctx.fillRect(0, y + STRIP_HDR_H - Math.max(1, Math.round(0.75 * SCALE)), W, Math.max(1, Math.round(0.75 * SCALE)));
                            y += STRIP_HDR_H;
                        }}
                        ctx.drawImage(item.img, 0, y, item.targetW, item.targetH);
                        if (item.stripColor) {{
                            ctx.fillStyle = item.stripColor;
                            ctx.fillRect(0, y, Math.round(3 * SCALE), item.targetH);
                        }}
                        y += item.targetH;
                    }});

                    const a = document.createElement('a');
                    a.href = c.toDataURL('image/png');
                    a.download = cfg.filename;
                    a.click();
                }}).catch(() => {{}});
            }})();
            """
        )

    # =========================================================================
    # 3-COLUMN COMPARE WORKSPACE
    # =========================================================================
    with ui.element("div").classes("ll-wb-split"):
        # ---------------------------------------------------------------------
        # 1. LEFT PANEL: COLLAPSIBLE LIBRARY PICKER (@ui.refreshable)
        # ---------------------------------------------------------------------
        @ui.refreshable
        def picker_panel() -> None:
            is_open = bool(cs.get("picker_open", True))
            if not is_open:
                with ui.element("aside").classes(
                    "ll-surface-alt ll-border-r flex flex-col items-center py-2 shrink-0"
                ).style("width: 34px;"):
                    ui.button(
                        icon="chevron_right",
                        color=None,
                        on_click=lambda: (cs.__setitem__("picker_open", True), _refresh_picker()),
                    ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Expand Library Picker")
                return

            tray_keys = {(str(x["kind"]), int(x["id"])) for x in cs["tray"]}
            scope_opts: dict[Any, str] = {
                "active": "Active Project",
                "all": "All Projects (Cross-Project)",
            }
            for p in projects:
                scope_opts[int(p["id"])] = str(p["name"])
            cur_scope = cs.get("picker_scope", "active")
            if cur_scope not in scope_opts:
                cur_scope = "active"
                cs["picker_scope"] = "active"

            with ui.element("aside").classes("ll-ol-pane").style("width: 21rem; min-width: 19rem; max-width: 23rem;"):
                with ui.element("div").classes("ll-ol-controls"):
                    with ui.row().classes("w-full items-center justify-between gap-1 flex-nowrap"):
                        ui.label("Compare Library").classes("ll-section-label")
                        ui.button(
                            icon="chevron_left",
                            color=None,
                            on_click=lambda: (cs.__setitem__("picker_open", False), _refresh_picker()),
                        ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Collapse Picker")

                    ui.select(
                        scope_opts,
                        value=cur_scope,
                        on_change=lambda e: (cs.__setitem__("picker_scope", e.value), _trigger_picker_reload()),
                    ).props("dense outlined options-dense").classes("w-full text-xs")

                    with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                        ui.input(
                            value=cs.get("picker_search", ""),
                            placeholder="Search cases, tech, runs…",
                            on_change=lambda e: (cs.__setitem__("picker_search", e.value or ""), _trigger_picker_reload()),
                        ).props("dense outlined clearable debounce=220").classes("flex-1 min-w-0 text-xs")

                        segmented_toggle(
                            [("all", "All", None), ("cases", "Cases", None), ("runs", "Runs", None)],
                            str(cs.get("picker_filter") or "all"),
                            lambda m: (cs.__setitem__("picker_filter", m), _refresh_picker()),
                        )

                    if is_multi_author:
                        c_auth_opts = build_author_filter_options(ref_authors)
                        cur_ca = str(cs.get("picker_author") or "all")
                        if cur_ca not in c_auth_opts:
                            cur_ca = "all"
                            cs["picker_author"] = "all"
                        ui.select(
                            c_auth_opts,
                            value=cur_ca,
                            label="Author",
                            on_change=lambda e: (cs.__setitem__("picker_author", str(e.value or "all")), _refresh_picker()),
                        ).props("dense outlined options-dense").classes("w-full text-xs")

                with ui.element("div").classes("ll-ol-tree"):
                    if view_state["picker_loading"]:
                        with ui.column().classes("w-full items-center py-8 gap-2"):
                            ui.spinner("dots", size="24px").classes("ll-text-accent")
                            ui.label("Loading library…").classes("text-xs ll-text-muted")
                        return

                    cands: list[dict[str, Any]] = list(view_state["candidates"])
                    ca_filter = str(cs.get("picker_author") or "all")
                    if is_multi_author and ca_filter != "all":
                        cands = [
                            c
                            for c in cands
                            if matches_author_filter(
                                c.get("author_id"),
                                ca_filter,
                                local_author_id,
                                child_author_ids=(r.get("author_id") for r in (c.get("runs") or ())),
                            )
                        ]
                    if not cands:
                        with ui.column().classes("w-full items-center py-8 gap-1 text-center"):
                            ui.label("No measured cases or runs found.").classes("text-xs ll-text-muted")
                        return

                    p_filter = str(cs.get("picker_filter") or "all")
                    multi_proj = cs.get("picker_scope") == "all"
                    expanded: set[int] = cs["expanded_cases"]
                    lib_labels = build_compare_case_labels(
                        cands,
                        include_case_id=True,
                        include_app_name=True,
                        ref_data=ref_meta,
                        dark_mode=dark_mode,
                    )

                    with ui.element("div").classes("flex flex-col gap-1.5 w-full"):
                        for tc in cands:
                            cid = int(tc["id"])
                            is_exp = (cid in expanded) or (p_filter == "runs")
                            case_in_tray = ("case", cid) in tray_keys
                            runs_list = tc.get("runs") or []
                            c_lbl_info = lib_labels.get(cid) or {}
                            case_lbl = str(c_lbl_info.get("short_label") or f"#{cid}")
                            if multi_proj and tc.get("project_name"):
                                case_lbl += f" [{tc['project_name']}]"
                            if is_multi_author and tc.get("author_name"):
                                case_lbl += f" ({tc['author_name']})"
                            case_sub = _build_tray_sublabel(
                                "case",
                                run_count=len(runs_list),
                                osltt_shots=int(tc.get("osltt_shots") or 0),
                                pm_frames=int(tc.get("pm_frames") or 0),
                                has_waveforms=bool(tc.get("has_waveforms")),
                            )

                            def _add_case(
                                xid: int = cid,
                                lbl: str = case_lbl,
                                sub: str = case_sub,
                                meta: dict[str, Any] = tc,
                            ) -> None:
                                added, msg = add_item_to_compare_tray(
                                    ui_state,
                                    kind="case",
                                    item_id=xid,
                                    label=lbl,
                                    case_meta=meta,
                                    sublabel=sub,
                                    project_name=str(meta.get("project_name") or ""),
                                )
                                _sync_tray_labels()
                                safe_notify(msg, client=client, type="positive" if added else "info")
                                _refresh_picker()
                                _refresh_tray()
                                _trigger_chart_reload()

                            with ui.element("div").classes("ll-ol-case-block"):
                                if p_filter != "runs":
                                    with ui.element("div").classes("ll-ol-case"):
                                        with ui.row().classes("w-full items-center gap-1 flex-nowrap"):
                                            def _toggle_exp(xid: int = cid) -> None:
                                                (expanded.discard if xid in expanded else expanded.add)(xid)
                                                _refresh_picker()

                                            with ui.element("span").classes("ll-chevron-btn").on("click", _toggle_exp):
                                                ui.icon("expand_more" if is_exp else "chevron_right", size="16px")

                                            ui.label(f"#{cid}").classes("ll-num text-[0.6875rem] ll-text-muted shrink-0")
                                            with ui.element("div").classes("flex-1 min-w-0 overflow-hidden"):
                                                _render_compare_pills(list(c_lbl_info.get("pill_dicts") or ()))

                                            ui.button(
                                                icon="check" if case_in_tray else "add",
                                                color=None,
                                                on_click=_add_case,
                                            ).props("flat round dense size=xs").classes(
                                                "ll-text-positive shrink-0" if case_in_tray else "ll-btn-primary shrink-0"
                                            ).tooltip("In tray" if case_in_tray else "Add Case (aggregate) to Compare")

                                        with ui.row().classes("w-full items-center justify-between gap-1 pl-5 flex-nowrap"):
                                            app_txt = str(c_lbl_info.get("app_name") or tc.get("tested_app") or "").split("(")[0].strip()
                                            if multi_proj:
                                                app_txt = f"{tc['project_name']} · {app_txt}"
                                            ui.label(app_txt).classes(
                                                "text-[0.6875rem] ll-text-muted truncate min-w-0 flex-1"
                                            ).tooltip(case_lbl)
                                            tc_aid = str(tc.get("author_id") or "")
                                            tc_aname = str(tc.get("author_name") or "").strip()
                                            if is_multi_author and local_author_id and tc_aid and tc_aid != local_author_id and tc_aname:
                                                ui.label(tc_aname).classes(
                                                    "ll-tag ll-tag-neutral text-[0.58rem] shrink-0"
                                                )
                                            with ui.row().classes("items-center gap-1 shrink-0 ll-num text-[0.66rem] ll-text-subtle"):
                                                if tc.get("has_waveforms"):
                                                    ui.icon("waves", size="12px").classes("ll-text-positive").tooltip("Has raw waveforms")
                                                ui.label(case_sub)

                                if is_exp and runs_list and p_filter != "cases":
                                    with ui.element("div").classes("ll-ol-runs"):
                                        for r in runs_list:
                                            rid = int(r["id"])
                                            run_in_tray = ("run", rid) in tray_keys
                                            r_aname = str(r.get("author_name") or tc.get("author_name") or "").strip() if is_multi_author else ""
                                            run_lbl = format_compare_run_label(
                                                c_lbl_info,
                                                int(r["index"]),
                                                case_id=cid,
                                                run_note=r.get("note"),
                                                project_name=str(tc.get("project_name") or "") if multi_proj else None,
                                                author_name=r_aname or None,
                                            )
                                            run_sub = _build_tray_sublabel(
                                                "run",
                                                osltt_shots=int(r.get("osltt_shots") or 0),
                                                pm_frames=int(r.get("pm_frames") or 0),
                                                has_waveforms=bool(r.get("has_waveforms")),
                                            )

                                            def _add_run(
                                                xrid: int = rid,
                                                lbl: str = run_lbl,
                                                sub: str = run_sub,
                                                meta: dict[str, Any] = tc,
                                                r_idx: int = int(r["index"]),
                                                r_nt: str = str(r.get("note") or ""),
                                            ) -> None:
                                                added, msg = add_item_to_compare_tray(
                                                    ui_state,
                                                    kind="run",
                                                    item_id=xrid,
                                                    label=lbl,
                                                    case_meta=meta,
                                                    sublabel=sub,
                                                    project_name=str(meta.get("project_name") or ""),
                                                    run_index=r_idx,
                                                    run_note=r_nt,
                                                )
                                                _sync_tray_labels()
                                                safe_notify(msg, client=client, type="positive" if added else "info")
                                                _refresh_picker()
                                                _refresh_tray()
                                                _trigger_chart_reload()

                                            with ui.element("div").classes("ll-ol-run"):
                                                with ui.row().classes("items-center gap-1 min-w-0 flex-1 ll-num flex-nowrap"):
                                                    ui.label(f"Run {r['index']} · {r['time_str']}").classes("ll-text-muted shrink-0")
                                                    if r.get("geomean") is not None:
                                                        ui.label(f"{fmt(r['geomean'], 1)} ms").classes("ll-text font-semibold shrink-0")
                                                    if r.get("has_waveforms"):
                                                        ui.icon("waves", size="11px").classes("ll-text-positive shrink-0")
                                                    r_note_s = " ".join(str(r.get("note") or "").split())
                                                    if r_note_s:
                                                        ui.label(r_note_s).classes("text-[0.64rem] ll-text-muted italic truncate").tooltip(r_note_s)
                                                    else:
                                                        ui.label(run_sub).classes("text-[0.64rem] ll-text-subtle truncate")

                                                ui.button(
                                                    icon="check" if run_in_tray else "add",
                                                    color=None,
                                                    on_click=_add_run,
                                                ).props("flat round dense size=xs").classes(
                                                    "ll-text-positive shrink-0" if run_in_tray else "ll-btn-secondary shrink-0"
                                                ).tooltip("In tray" if run_in_tray else f"Add Run {r['index']} to Compare")

        picker_panel()
        safe_refs["picker"] = guard_refreshable(picker_panel)

        # ---------------------------------------------------------------------
        # 2. CENTER PANEL: SUB-TABS + INTERACTIVE CHART STAGE (@ui.refreshable)
        # ---------------------------------------------------------------------
        @ui.refreshable
        def chart_stage() -> None:
            subtab = str(cs.get("subtab") or "bars")
            dom = str(cs.get("domain") or "OSLTT")
            vis_count = sum(1 for it in cs["tray"] if it.get("visible", True))

            with ui.element("div").classes("ll-detail-pane ll-border-r"):
                # Sub-Tab Bar
                with ui.row().classes(
                    "w-full items-center justify-between px-3 py-1.5 ll-surface-alt ll-border-b gap-2 flex-wrap shrink-0"
                ):
                    with ui.row().classes("items-center gap-0.5 flex-wrap"):
                        for tid, tlbl, ticon in _COMPARE_SUBTABS:
                            active = subtab == tid
                            cls = "ll-tab ll-tab--active" if active else "ll-tab"

                            def _switch_sub(target: str = tid) -> None:
                                if cs["subtab"] == target:
                                    return
                                cs["subtab"] = target
                                # Clear stale payload from previous sub-tab before repainting stage
                                view_state["chart_payload"] = None
                                view_state["chart_loading"] = bool(
                                    any(it.get("visible", True) for it in cs["tray"])
                                )
                                _refresh_stage()
                                _trigger_chart_reload()

                            ui.button(tlbl, icon=ticon, on_click=_switch_sub).props("flat dense no-caps").classes(cls)

                    ui.button(
                        "Export PNG",
                        icon="download",
                        color=None,
                        on_click=_export_active_png,
                    ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5 shrink-0").tooltip(
                        "Download current comparison chart as 2× PNG"
                    )

                # Sub-Tab Specific Controls Bar
                with ui.row().classes(
                    "w-full items-center justify-between px-3 py-1.5 ll-surface ll-divider-b gap-2 flex-wrap shrink-0"
                ):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        if subtab != "waveforms":
                            segmented_toggle(
                                [("OSLTT", "OSLTT HW", "sensors"), ("PRESENTMON", "PresentMon", "speed")],
                                dom,
                                lambda d: (cs.__setitem__("domain", d), _trigger_chart_reload()),
                            )

                            if subtab == "bars":
                                if dom == "OSLTT":
                                    ui.select(
                                        OSLTT_COMPARE_METRICS,
                                        value=cs["osltt_metric"],
                                        label="Basis",
                                        on_change=lambda e: (cs.__setitem__("osltt_metric", e.value), _trigger_chart_reload()),
                                    ).props("dense outlined options-dense").classes("w-48 text-xs")
                                    ui.select(
                                        OSLTT_BAR_AGGS,
                                        value=cs["osltt_agg"],
                                        label="Stat",
                                        on_change=lambda e: (cs.__setitem__("osltt_agg", e.value), _trigger_chart_reload()),
                                    ).props("dense outlined options-dense").classes("w-28 text-xs")
                                else:
                                    ui.select(
                                        {k: v["label"] for k, v in PM_BAR_METRICS.items()},
                                        value=cs["pm_bar_metric"],
                                        label="Metric",
                                        on_change=lambda e: (cs.__setitem__("pm_bar_metric", e.value), _trigger_chart_reload()),
                                    ).props("dense outlined options-dense").classes("w-48 text-xs")
                            else:
                                if dom == "OSLTT":
                                    ui.select(
                                        OSLTT_COMPARE_METRICS,
                                        value=cs["osltt_metric"],
                                        label="Metric",
                                        on_change=lambda e: (cs.__setitem__("osltt_metric", e.value), _trigger_chart_reload()),
                                    ).props("dense outlined options-dense").classes("w-48 text-xs")
                                else:
                                    ui.select(
                                        PM_LINE_METRICS,
                                        value=cs["pm_line_metric"],
                                        label="Metric",
                                        on_change=lambda e: (cs.__setitem__("pm_line_metric", e.value), _trigger_chart_reload()),
                                    ).props("dense outlined options-dense").classes("w-48 text-xs")
                        else:
                            segmented_toggle(
                                [("overlaid", "Overlaid", "layers"), ("stacked", "Stacked", "view_agenda")],
                                str(cs.get("wf_layout") or "overlaid"),
                                lambda m: (cs.__setitem__("wf_layout", m), _refresh_stage()),
                            )
                            segmented_toggle(
                                [("norm", "Normalized (0–100%)", "percent"), ("raw", "Raw ADC", "memory")],
                                "norm" if cs.get("wf_normalized", True) else "raw",
                                lambda m: (cs.__setitem__("wf_normalized", m == "norm"), _trigger_chart_reload()),
                            )
                            segmented_toggle(
                                [("transition", "Transition Zoom", "zoom_in"), ("full", "Full Window", "fit_screen")],
                                str(cs.get("wf_zoom") or "transition"),
                                lambda m: (cs.__setitem__("wf_zoom", m), _refresh_stage()),
                            )

                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        if subtab == "bars":
                            ui.checkbox(
                                "Best First",
                                value=bool(cs.get("sort_best_first", False)),
                                on_change=lambda e: (cs.__setitem__("sort_best_first", bool(e.value)), _trigger_chart_reload()),
                            ).props("dense").classes("text-xs ll-text-muted").tooltip(
                                "Sort bars by metric polarity (higher FPS first, lower latency/power first)"
                            )
                        if subtab in ("bars", "variances"):
                            ui.checkbox(
                                "Labels",
                                value=bool(cs.get("show_labels", True)),
                                on_change=lambda e: (cs.__setitem__("show_labels", bool(e.value)), _refresh_stage()),
                            ).props("dense").classes("text-xs ll-text-muted")
                        if subtab in ("lines", "distribution"):
                            ui.checkbox(
                                "Range Slider",
                                value=bool(cs.get("show_slider", True)),
                                on_change=lambda e: (cs.__setitem__("show_slider", bool(e.value)), _refresh_stage()),
                            ).props("dense").classes("text-xs ll-text-muted")
                        if subtab == "lines":
                            ui.checkbox(
                                "Full P1–P99.9 CDF",
                                value=bool(cs.get("lshape_full_cdf", False)),
                                on_change=lambda e: (cs.__setitem__("lshape_full_cdf", bool(e.value)), _trigger_chart_reload()),
                            ).props("dense").classes("text-xs ll-text-muted")
                        if subtab == "variances":
                            segmented_toggle(
                                [("tight", "Tight (2/4/8/12)", None), ("wide", "Wide (2/5/10/20)", None)],
                                str(cs.get("var_preset") or "tight"),
                                lambda p: (cs.__setitem__("var_preset", p), _trigger_chart_reload()),
                            )
                            ui.checkbox(
                                "Full 0–100%",
                                value=bool(cs.get("var_full_scale", False)),
                                on_change=lambda e: (cs.__setitem__("var_full_scale", bool(e.value)), _refresh_stage()),
                            ).props("dense").classes("text-xs ll-text-muted")
                        if subtab == "waveforms" and cs.get("wf_layout") == "overlaid":
                            ui.checkbox(
                                "Raw Traces",
                                value=bool(cs.get("wf_show_raw", True)),
                                on_change=lambda e: (cs.__setitem__("wf_show_raw", bool(e.value)), _refresh_stage()),
                            ).props("dense").classes("text-xs ll-text-muted")
                            ui.checkbox(
                                "IQR Envelope",
                                value=bool(cs.get("wf_show_iqr", True)),
                                on_change=lambda e: (cs.__setitem__("wf_show_iqr", bool(e.value)), _refresh_stage()),
                            ).props("dense").classes("text-xs ll-text-muted")

                # Main Chart Body
                with ui.element("div").classes("w-full flex-1 min-h-0 flex flex-col overflow-hidden p-2").props(
                    'id="ll-compare-chart-stage"'
                ):
                    if vis_count == 0:
                        with ui.column().classes("w-full h-full items-center justify-center gap-2.5 text-center p-8"):
                            ui.icon("compare_arrows", size="42px").classes("ll-text-subtle opacity-60")
                            ui.label("Add Test Cases or Runs to Compare").classes("text-sm font-semibold ll-text")
                            ui.label(
                                "Use the '+' buttons in the Library Picker on the left (or the Compare icon on any Case or Run in Workbench) "
                                "to compare aggregated cases and individual runs side-by-side—even across projects."
                            ).classes("text-xs ll-text-muted max-w-md")
                        return

                    if view_state["chart_loading"]:
                        with ui.column().classes("w-full h-full items-center justify-center gap-2"):
                            ui.spinner("dots", size="32px").classes("ll-text-accent")
                            ui.label("Computing comparison analytics…").classes("text-xs ll-text-muted")
                        return

                    if view_state["chart_error"]:
                        with ui.column().classes("w-full h-full items-center justify-center gap-2 p-6"):
                            ui.icon("error_outline", size="30px").classes("ll-text-danger")
                            ui.label(f"Comparison failed: {view_state['chart_error']}").classes("text-xs ll-text-danger")
                        return

                    payload = view_state["chart_payload"]
                    if not payload:
                        return

                    if subtab == "bars":
                        valid_bars = [b for b in (payload.get("bars") or []) if b.get("value") is not None]
                        missing_bars = [b for b in (payload.get("bars") or []) if b.get("value") is None]
                        if not valid_bars:
                            with ui.column().classes("w-full h-full items-center justify-center gap-1.5"):
                                ui.label(f"No {payload.get('metric_label')} data available for the selected items.").classes(
                                    "text-xs ll-text-muted"
                                )
                            return
                        if missing_bars:
                            ui.label(
                                "No data for: " + ", ".join(str(b["label"]) for b in missing_bars)
                            ).classes("text-[0.6875rem] ll-text-subtle px-2 pb-1 shrink-0")
                        opt = build_compare_bars_option(payload, pal, show_labels=bool(cs.get("show_labels", True)))
                        ui.echart(opt, renderer="canvas").classes("w-full flex-1 min-h-0")

                    elif subtab == "lines":
                        valid_s = [s for s in (payload.get("series") or []) if s.get("has_data")]
                        if not valid_s:
                            with ui.column().classes("w-full h-full items-center justify-center"):
                                ui.label("No time-series samples available for the selected domain / metric.").classes(
                                    "text-xs ll-text-muted"
                                )
                            return
                        opt_top = build_compare_lines_option(
                            payload, pal, show_slider=bool(cs.get("show_slider", True))
                        )
                        opt_bot = build_compare_lshape_option(payload, pal)
                        with ui.element("div").classes("w-full flex-1 min-h-0 flex flex-col gap-1"):
                            with ui.element("div").classes("w-full min-h-0 ll-border-b").style("flex: 0 0 56%;"):
                                ui.echart(opt_top, renderer="canvas").classes("ll-echart-box")
                            with ui.element("div").classes("w-full flex-1 min-h-0"):
                                ui.echart(opt_bot, renderer="canvas").classes("ll-echart-box")

                    elif subtab == "variances":
                        valid_r = [r for r in (payload.get("rows") or []) if r.get("has_data")]
                        if not valid_r:
                            with ui.column().classes("w-full h-full items-center justify-center"):
                                ui.label("No consecutive frame/shot pairs available for variance analysis.").classes(
                                    "text-xs ll-text-muted"
                                )
                            return
                        opt = build_compare_variances_option(
                            payload,
                            pal,
                            full_scale=bool(cs.get("var_full_scale", False)),
                            show_labels=bool(cs.get("show_labels", True)),
                        )
                        ui.echart(opt, renderer="canvas").classes("w-full flex-1 min-h-0")

                    elif subtab == "distribution":
                        valid_s = [s for s in (payload.get("series") or []) if s.get("has_data")]
                        if not valid_s:
                            with ui.column().classes("w-full h-full items-center justify-center"):
                                ui.label("No distribution samples available for the selected metric.").classes(
                                    "text-xs ll-text-muted"
                                )
                            return
                        opt = build_compare_distribution_option(
                            payload, pal, show_slider=bool(cs.get("show_slider", False))
                        )
                        ui.echart(opt, renderer="canvas").classes("w-full flex-1 min-h-0")

                    else:
                        if not payload.get("has_any_waveforms"):
                            with ui.column().classes("w-full h-full items-center justify-center gap-1.5 text-center p-6"):
                                ui.icon("waves", size="36px").classes("ll-text-subtle opacity-60")
                                ui.label("None of the visible tray items have raw OSLTT waveforms stored.").classes(
                                    "text-xs font-semibold ll-text"
                                )
                                ui.label(
                                    "Add a Case or Run marked with the waveform icon in the Library Picker."
                                ).classes("text-[0.72rem] ll-text-muted")
                            return

                        wf_items = payload.get("items") or []
                        missing_wf = [x for x in wf_items if not x.get("has_waveforms")]
                        if missing_wf:
                            ui.label(
                                "No stored waveforms for: " + ", ".join(str(x["label"]) for x in missing_wf)
                            ).classes("text-[0.6875rem] ll-text-subtle px-2 pb-1 shrink-0")

                        if cs.get("wf_layout") == "stacked":
                            present = [x for x in wf_items if x.get("has_waveforms")]
                            full_x = float(payload.get("max_capture_ms") or 100.0)
                            sugg_x = float(payload.get("suggested_x_max_ms") or full_x)
                            shared_x = full_x if cs.get("wf_zoom") == "full" else sugg_x
                            is_norm = bool(payload.get("normalized", True))
                            with ui.element("div").classes("w-full flex-1 min-h-0 overflow-y-auto flex flex-col gap-1"):
                                for s_idx, w_it in enumerate(present):
                                    is_last = s_idx == len(present) - 1
                                    strip_h = 155 if is_last else 132
                                    steps_v = w_it.get("avg_interp_steps")
                                    meta_bits = [
                                        f"Stock {fmt(w_it.get('mean_stock_ms'), 1)} ms",
                                        f"Centroid {fmt(w_it.get('mean_centroid_ms'), 1)} ms",
                                    ]
                                    if steps_v is not None and float(steps_v) > 0.05:
                                        meta_bits.append(f"Steps ~{float(steps_v):.1f}")
                                    meta_bits.append(f"{w_it['waveform_count']} traces")
                                    meta_str = " · ".join(meta_bits)
                                    strip_clr = str(w_it.get("color") or pal["accent"])
                                    with ui.column().classes("w-full gap-0 ll-border shrink-0").style(
                                        f"height: {strip_h}px; border-left: 3px solid {strip_clr};"
                                    ) as strip_col:
                                        strip_col._props["data-ll-export-title"] = str(w_it["label"])
                                        strip_col._props["data-ll-export-meta"] = meta_str
                                        strip_col._props["data-ll-export-color"] = strip_clr
                                        with ui.row().classes(
                                            "w-full items-center justify-between px-2.5 py-0.5 ll-surface-alt ll-divider-b text-[0.6875rem] ll-num shrink-0"
                                        ):
                                            ui.label(str(w_it["label"])).classes("font-semibold ll-text truncate")
                                            ui.label(meta_str).classes("ll-text-muted shrink-0")
                                        strip_opt = build_compare_waveform_strip_option(
                                            w_it,
                                            pal,
                                            x_max_ms=shared_x,
                                            normalized=is_norm,
                                            is_bottom=is_last,
                                        )
                                        ui.echart(strip_opt, renderer="canvas").classes("w-full flex-1 min-h-0")
                        else:
                            opt = build_compare_waveforms_overlaid_option(
                                payload,
                                pal,
                                zoom_mode=str(cs.get("wf_zoom") or "transition"),
                                show_raw=bool(cs.get("wf_show_raw", True)),
                                show_iqr=bool(cs.get("wf_show_iqr", True)),
                            )
                            ui.echart(opt, renderer="canvas").classes("w-full flex-1 min-h-0")

        chart_stage()
        safe_refs["stage"] = guard_refreshable(chart_stage)

        # ---------------------------------------------------------------------
        # 3. RIGHT PANEL: COMPARISONS TRAY (@ui.refreshable)
        # ---------------------------------------------------------------------
        @ui.refreshable
        def tray_panel() -> None:
            _sync_tray_labels()
            tray: list[dict[str, Any]] = cs["tray"]
            colors = _resolved_tray_colors()

            with ui.element("aside").classes("ll-ol-pane").style(
                "width: 18.5rem; min-width: 17rem; max-width: 21rem; border-right: none;"
            ):
                with ui.row().classes(
                    "w-full items-center justify-between px-3 py-2 ll-surface-alt ll-border-b shrink-0"
                ):
                    ui.label("Comparisons").classes("ll-section-label")
                    ui.label(f"{len(tray)} / {_MAX_TRAY_ITEMS}").classes("ll-badge ll-badge-neutral ll-num")

                with ui.element("div").classes("ll-ol-tree"):
                    if not tray:
                        with ui.column().classes("w-full items-center py-8 gap-1.5 text-center px-3"):
                            ui.icon("playlist_add", size="28px").classes("ll-text-subtle opacity-60")
                            ui.label("Tray is empty").classes("text-xs ll-text-muted")
                            ui.label("Click '+' on any Case or Run in the Library Picker.").classes(
                                "text-[0.6875rem] ll-text-subtle"
                            )
                    else:
                        with ui.element("div").classes("flex flex-col gap-1.5 w-full"):
                            for idx, (item, clr) in enumerate(zip(tray, colors)):
                                is_vis = bool(item.get("visible", True))
                                is_case = item["kind"] == "case"

                                def _toggle_vis(i: int = idx) -> None:
                                    tray[i]["visible"] = not bool(tray[i].get("visible", True))
                                    _refresh_tray()
                                    _trigger_chart_reload()

                                def _move_item(i: int = idx, delta: int = -1) -> None:
                                    j = i + delta
                                    if 0 <= j < len(tray):
                                        tray[i], tray[j] = tray[j], tray[i]
                                        _refresh_tray()
                                        _trigger_chart_reload()

                                def _remove_item(i: int = idx) -> None:
                                    if 0 <= i < len(tray):
                                        tray.pop(i)
                                        _sync_tray_labels()
                                        _refresh_picker()
                                        _refresh_tray()
                                        _trigger_chart_reload()

                                def _set_color(i: int = idx, hex_val: str = "") -> None:
                                    tray[i]["custom_color"] = hex_val
                                    _refresh_tray()
                                    _trigger_chart_reload()

                                card_style = f"border-left: 3px solid {clr};" + ("" if is_vis else " opacity: 0.50;")
                                with ui.element("div").classes("ll-ol-case").style(card_style):
                                    with ui.row().classes("w-full items-center justify-between gap-1 flex-nowrap"):
                                        with ui.row().classes("items-center gap-1.5 min-w-0 flex-1 flex-nowrap"):
                                            # Color swatch button with compact color picker menu
                                            with ui.button(color=None).props("flat round dense size=xs").style(
                                                f"width: 14px; height: 14px; min-width: 14px; min-height: 14px; border-radius: 2px; background-color: {clr};"
                                            ).tooltip("Click to change series color"):
                                                with ui.menu().classes("ll-dialog p-2.5"):
                                                    with ui.column().classes("gap-2"):
                                                        ui.label("Series Color").classes("ll-section-label")
                                                        with ui.row().classes("gap-1 flex-wrap").style("max-width: 165px;"):
                                                            for sw in _SWATCH_PRESETS:
                                                                ui.button(
                                                                    color=None,
                                                                    on_click=lambda _e, i=idx, c=sw: _set_color(i, c),
                                                                ).props("flat dense").style(
                                                                    f"width: 22px; height: 22px; min-width: 22px; min-height: 22px; border-radius: 2px; background-color: {sw};"
                                                                )
                                                        with ui.row().classes("items-center gap-1.5"):
                                                            hex_in = ui.input(
                                                                value=item.get("custom_color") or clr,
                                                                placeholder="#76B900",
                                                            ).props("dense outlined").classes("w-24 ll-num text-xs")
                                                            ui.button(
                                                                "Apply",
                                                                on_click=lambda _e, i=idx, inp=hex_in: _set_color(
                                                                    i, str(inp.value or "").strip()
                                                                ),
                                                            ).props("dense no-caps").classes("ll-btn-primary text-xs px-2")
                                                            ui.button(
                                                                "Auto",
                                                                color=None,
                                                                on_click=lambda _e, i=idx: _set_color(i, ""),
                                                            ).props("flat dense no-caps").classes("ll-btn-ghost text-xs px-1.5")

                                            ui.label("CASE" if is_case else "RUN").classes(
                                                "ll-badge " + ("ll-badge-info" if is_case else "ll-badge-neutral")
                                            )
                                            ui.label(str(item["label"])).classes(
                                                "text-[0.72rem] font-semibold ll-text truncate min-w-0 flex-1"
                                            ).tooltip(str(item["label"]))

                                        with ui.row().classes("items-center gap-0 shrink-0 flex-nowrap"):
                                            ui.button(
                                                icon="visibility" if is_vis else "visibility_off",
                                                color=None,
                                                on_click=_toggle_vis,
                                            ).props("flat round dense size=xs").classes(
                                                "ll-btn-ghost" if is_vis else "ll-text-subtle"
                                            ).tooltip("Hide series" if is_vis else "Show series")
                                            ui.button(
                                                icon="arrow_upward",
                                                color=None,
                                                on_click=lambda _e, i=idx: _move_item(i, -1),
                                            ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Move up")
                                            ui.button(
                                                icon="arrow_downward",
                                                color=None,
                                                on_click=lambda _e, i=idx: _move_item(i, 1),
                                            ).props("flat round dense size=xs").classes("ll-btn-ghost").tooltip("Move down")
                                            ui.button(
                                                icon="close",
                                                color=None,
                                                on_click=_remove_item,
                                            ).props("flat round dense size=xs").classes("ll-btn-danger-ghost").tooltip("Remove")

                                    if item.get("sublabel"):
                                        ui.label(str(item["sublabel"])).classes(
                                            "text-[0.66rem] ll-num ll-text-subtle pl-5 truncate"
                                        )

                                    sc_entry = view_state["sc_meta_by_key"].get((str(item["kind"]).lower(), int(item["id"])))
                                    if isinstance(sc_entry, dict):
                                        if sc_entry.get("kind") == "run" and isinstance(sc_entry.get("meta"), dict):
                                            sc_m = sc_entry["meta"]
                                            sc_bits: list[str] = []
                                            loc_s = leaf_location(sc_m.get("location_hierarchy"))
                                            if loc_s:
                                                sc_bits.append(loc_s)
                                            if sc_m.get("server_fps_avg") is not None:
                                                sc_bits.append(f"{float(sc_m['server_fps_avg']):.1f} sFPS")
                                            if sc_m.get("ping_ms_avg") is not None:
                                                sc_bits.append(f"{float(sc_m['ping_ms_avg']):.0f}ms")
                                            if not sc_bits and sc_m.get("shard_id"):
                                                sc_bits.append(short_shard_id(sc_m.get("shard_id"), sc_m.get("shard_name"), max_len=12))
                                            with ui.row().classes(
                                                "w-full items-center justify-between gap-1 pl-5 pt-0.5 flex-nowrap"
                                            ):
                                                ui.label("SC: " + (" · ".join(sc_bits) if sc_bits else "Telemetry")).classes(
                                                    "text-[0.64rem] ll-num ll-text-accent truncate min-w-0"
                                                ).tooltip(format_sc_meta_tooltip(sc_m))
                                                ui.button(
                                                    icon="timeline",
                                                    color=None,
                                                    on_click=lambda _e, xrid=int(item["id"]), xlbl=str(item["label"]): open_sc_series_dialog(
                                                        xrid,
                                                        title=f"SC 1 Hz Timeline · {xlbl}",
                                                        dark_mode=dark_mode,
                                                        ui_density=ui_density,
                                                    ),
                                                ).props("flat round dense size=xs").classes("ll-btn-ghost shrink-0").tooltip(
                                                    "Inspect 1 Hz Star Citizen telemetry timeline"
                                                )
                                        elif sc_entry.get("kind") == "case" and isinstance(sc_entry.get("summary"), dict):
                                            sc_s = sc_entry["summary"]
                                            sc_bits = []
                                            loc_s = leaf_location(sc_s.get("dominant_location"))
                                            if loc_s:
                                                sc_bits.append(loc_s)
                                            if sc_s.get("server_fps_mean_avg") is not None:
                                                sc_bits.append(f"{float(sc_s['server_fps_mean_avg']):.1f} sFPS")
                                            if sc_s.get("ping_ms_mean_avg") is not None:
                                                sc_bits.append(f"{float(sc_s['ping_ms_mean_avg']):.0f}ms")
                                            if sc_s.get("warnings"):
                                                sc_bits.append(f"⚠ {len(sc_s['warnings'])}")
                                            sc_tip = "\n".join(
                                                [
                                                    f"Star Citizen ({sc_s.get('run_count', 0)} run(s))",
                                                    f"Location: {sc_s.get('dominant_location') or '—'}",
                                                    f"Shard: {sc_s.get('dominant_shard_id') or '—'}",
                                                    *[str(w.get("detail") or "") for w in (sc_s.get("warnings") or ())],
                                                ]
                                            )
                                            ui.label("SC: " + (" · ".join(sc_bits) if sc_bits else "Telemetry")).classes(
                                                "text-[0.64rem] ll-num pl-5 pt-0.5 truncate "
                                                + ("ll-text-warning" if sc_s.get("warnings") else "ll-text-accent")
                                            ).tooltip(sc_tip)

                with ui.row().classes(
                    "w-full items-center justify-between px-3 py-2 ll-surface-alt ll-border-t shrink-0"
                ):
                    vis_n = sum(1 for x in tray if x.get("visible", True))
                    ui.label(f"{vis_n} visible").classes("text-[0.6875rem] ll-num ll-text-muted")

                    def _clear_all() -> None:
                        tray.clear()
                        _refresh_picker()
                        _refresh_tray()
                        _trigger_chart_reload()

                    clr_btn = ui.button(
                        "Clear All",
                        icon="delete_sweep",
                        color=None,
                        on_click=_clear_all,
                    ).props("dense no-caps").classes("ll-btn-danger-soft text-xs px-2.5")
                    if not tray:
                        clr_btn.disable()

        tray_panel()
        safe_refs["tray"] = guard_refreshable(tray_panel)

    # Kick off lazy non-blocking initial loads
    _trigger_picker_reload()
    if cs["tray"]:
        _trigger_chart_reload()
