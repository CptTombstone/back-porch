"""Shared UI components for Star Citizen Local Telemetry badges, confound banners, and lazy 1 Hz timeline inspector."""
from __future__ import annotations

from typing import Any

from nicegui import run, ui

from analysis.sc_telemetry import (
    SC_MENU_OPEN_WARN_PCT,
    SC_SFPS_LOW_WARN_THRESHOLD,
    leaf_location,
    short_shard_id,
)
import services
from ui.colors import PIPELINE_OVERLAY_COLORS
from ui.echart_helpers import echart_palette, echart_tooltip
from ui.helpers import current_client, fmt, safe_notify


def format_sc_meta_tooltip(meta: dict[str, Any]) -> str:
    """Build a rich multi-line hover tooltip for a ``sat_sc_telemetry_meta`` record."""
    lines: list[str] = ["Star Citizen Telemetry"]
    if meta.get("shard_id") or meta.get("shard_name"):
        sid = str(meta.get("shard_id") or "")
        sname = str(meta.get("shard_name") or "")
        lines.append(f"Shard: {sname} ({sid})" if (sname and sid) else f"Shard: {sname or sid}")
    if meta.get("game_mode"):
        lines.append(f"Mode: {meta['game_mode']}")
    if meta.get("location_hierarchy"):
        lines.append(f"Location: {meta['location_hierarchy']}")
    if meta.get("jurisdiction"):
        arm = " (Armistice)" if meta.get("armistice_zone") else ""
        lines.append(f"Jurisdiction: {meta['jurisdiction']}{arm}")
    if meta.get("locomotion_state"):
        lines.append(f"Locomotion: {meta['locomotion_state']}")
    if meta.get("vehicle_name") or meta.get("vehicle_class"):
        v_txt = str(meta.get("vehicle_name") or meta.get("vehicle_class"))
        if meta.get("master_mode"):
            v_txt += f" · {meta['master_mode']}"
        lines.append(f"Vehicle: {v_txt}")
    if meta.get("server_fps_avg") is not None:
        smin = meta.get("server_fps_min")
        sp05 = meta.get("server_fps_p05")
        lines.append(
            f"Server FPS: avg {fmt(meta['server_fps_avg'], 1)} · min {fmt(smin, 1)} · p05 {fmt(sp05, 1)}"
        )
    if meta.get("ping_ms_avg") is not None:
        loss = meta.get("packet_loss_pct_avg")
        loss_txt = f" · Loss {fmt(loss, 2)}%" if loss is not None else ""
        lines.append(
            f"Network: Ping {fmt(meta['ping_ms_avg'], 1)} ms (max {fmt(meta.get('ping_ms_max'), 1)}){loss_txt}"
        )
    if meta.get("sc_main_thread_ms_avg") is not None or meta.get("sc_gpu_ms_avg") is not None:
        lines.append(
            f"SC Engine: Main {fmt(meta.get('sc_main_thread_ms_avg'), 2)} ms · "
            f"Render {fmt(meta.get('sc_render_thread_ms_avg'), 2)} ms · "
            f"GPU {fmt(meta.get('sc_gpu_ms_avg'), 2)} ms"
        )
    if meta.get("vram_used_mb_avg") is not None:
        bud = meta.get("vram_budget_mb")
        lines.append(
            f"SC VRAM: {fmt(meta['vram_used_mb_avg'], 0)} MB"
            + (f" / {fmt(bud, 0)} MB budget" if bud else "")
        )
    if meta.get("menu_open_pct") is not None and float(meta["menu_open_pct"]) > 0.0:
        lines.append(f"Menu Open: {fmt(meta['menu_open_pct'], 1)}% of ticks")
    if not int(meta.get("debug_info_enabled") or 0):
        lines.append("Debug Info was OFF (sFPS/Ping unavailable)")
    return "\n".join(lines)


def render_sc_run_badges(meta: dict[str, Any] | None, *, compact: bool = True) -> None:
    """Render compact Star Citizen telemetry pills for a single run (Shard, sFPS, Ping/Loss, Location, Vehicle)."""
    if not isinstance(meta, dict):
        return
    full_tip = format_sc_meta_tooltip(meta)
    size_cls = "text-[0.625rem]" if compact else "text-[0.6875rem]"

    with ui.row().classes(f"items-center gap-1 flex-wrap ll-num {size_cls}").tooltip(full_tip):
        if meta.get("shard_id") or meta.get("shard_name"):
            s_lbl = short_shard_id(meta.get("shard_id"), meta.get("shard_name"), max_len=14 if compact else 20)
            ui.label(f"Shard {s_lbl}").classes("ll-badge ll-badge-info shrink-0")

        sfps_avg = meta.get("server_fps_avg")
        sfps_min = meta.get("server_fps_min")
        if sfps_avg is not None:
            sfps_f = float(sfps_avg)
            s_cls = (
                "ll-badge-danger"
                if sfps_f < 10.0
                else ("ll-badge-warn" if sfps_f < SC_SFPS_LOW_WARN_THRESHOLD else "ll-badge-ok")
            )
            txt = f"{sfps_f:.1f} sFPS" if compact else f"sFPS {sfps_f:.1f} (min {fmt(sfps_min, 1)})"
            ui.label(txt).classes(f"ll-badge {s_cls} shrink-0")
        elif not int(meta.get("debug_info_enabled") or 0):
            ui.label("SC Debug OFF").classes("ll-badge ll-badge-neutral shrink-0")

        ping_avg = meta.get("ping_ms_avg")
        loss_avg = meta.get("packet_loss_pct_avg")
        if ping_avg is not None:
            loss_f = float(loss_avg) if loss_avg is not None else 0.0
            p_txt = f"{float(ping_avg):.0f}ms" + (f"/{loss_f:.1f}%" if loss_f > 0.05 else "")
            p_cls = "ll-badge-warn" if loss_f >= 1.0 else "ll-badge-neutral"
            ui.label(p_txt).classes(f"ll-badge {p_cls} shrink-0")

        loc = leaf_location(meta.get("location_hierarchy"))
        if loc:
            ui.label(loc).classes("ll-badge ll-badge-neutral shrink-0")

        veh = str(meta.get("vehicle_name") or "").strip()
        if veh:
            v_short = veh if len(veh) <= 20 else (veh[:19] + "…")
            ui.label(v_short).classes("ll-badge ll-badge-neutral shrink-0")

        menu_pct = meta.get("menu_open_pct")
        if menu_pct is not None and float(menu_pct) > SC_MENU_OPEN_WARN_PCT:
            ui.label(f"Menu {float(menu_pct):.0f}%").classes("ll-badge ll-badge-warn shrink-0")


def render_sc_case_confounds_banner(sc_confounds: dict[str, Any] | None) -> None:
    """Render automatic Case-level Star Citizen confound warnings when >= 2 runs carry SC telemetry."""
    if not isinstance(sc_confounds, dict) or not sc_confounds.get("warnings"):
        return
    warnings = sc_confounds["warnings"]
    has_danger = any(w.get("severity") == "danger" for w in warnings)
    callout_cls = "ll-callout-err" if has_danger else "ll-callout-warn"

    with ui.column().classes(f"w-full ll-callout {callout_cls} ll-border-b gap-1 text-xs shrink-0"):
        with ui.row().classes("w-full items-center gap-1.5 flex-wrap"):
            ui.icon("public", size="14px").classes("ll-text-warning shrink-0")
            ui.label("Star Citizen Context Confounds").classes("font-semibold ll-text text-[0.72rem]")
            for w in warnings:
                b_cls = "ll-badge-danger" if w.get("severity") == "danger" else "ll-badge-warn"
                with ui.row().classes(f"ll-badge {b_cls} items-center gap-0.5 ll-num").tooltip(
                    str(w.get("detail") or "")
                ):
                    ui.icon("warning_amber", size="11px")
                    ui.label(str(w.get("badge") or "Confound"))
        ui.label(" · ".join(str(w.get("detail") or "") for w in warnings)).classes(
            "text-[0.6875rem] ll-text-muted"
        )


def render_sc_run_telemetry_panel(
    run_id: int,
    meta: dict[str, Any] | None,
    *,
    dark_mode: bool = True,
    ui_density: str = "comfortable",
) -> None:
    """Render detailed Star Citizen telemetry cells + lazy 1 Hz timeline button in Level 3 Run Inspector."""
    if not isinstance(meta, dict):
        return

    with ui.column().classes("w-full p-2.5 ll-border-b gap-2"):
        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
            with ui.row().classes("items-center gap-1.5"):
                ui.icon("public", size="14px").classes("ll-text-accent")
                ui.label("Star Citizen Telemetry").classes("ll-section-label")
                ui.label(f"{int(meta.get('sample_count') or 0)} ticks · {meta.get('sdk_version') or 'sc-5.0.4'}").classes(
                    "ll-num text-[0.6875rem] ll-text-subtle"
                )
            ui.button(
                "1 Hz Timeline",
                icon="timeline",
                color=None,
                on_click=lambda: open_sc_series_dialog(
                    run_id, dark_mode=dark_mode, ui_density=ui_density
                ),
            ).props("dense no-caps").classes("ll-btn-secondary text-[0.6875rem] px-2")

        render_sc_run_badges(meta, compact=False)

        rows: list[tuple[str, str, str | None]] = []
        if meta.get("location_hierarchy"):
            rows.append(("Location", leaf_location(meta["location_hierarchy"]), str(meta["location_hierarchy"])))
        if meta.get("shard_id") or meta.get("shard_name"):
            rows.append(
                (
                    "Shard",
                    short_shard_id(meta.get("shard_id"), meta.get("shard_name"), max_len=20),
                    f"{meta.get('shard_name') or ''} {meta.get('shard_id') or ''}".strip(),
                )
            )
        if meta.get("server_fps_avg") is not None:
            rows.append(
                (
                    "Server FPS",
                    f"{fmt(meta['server_fps_avg'], 1)} (min {fmt(meta.get('server_fps_min'), 1)})",
                    f"Avg {fmt(meta['server_fps_avg'], 2)} · Min {fmt(meta.get('server_fps_min'), 2)} · "
                    f"P05 {fmt(meta.get('server_fps_p05'), 2)} · Hitches {meta.get('server_hitch_count_total') or 0}",
                )
            )
        if meta.get("ping_ms_avg") is not None:
            loss_s = f" · {fmt(meta.get('packet_loss_pct_avg'), 2)}% loss" if meta.get("packet_loss_pct_avg") is not None else ""
            rows.append(
                (
                    "Ping / Loss",
                    f"{fmt(meta['ping_ms_avg'], 1)} ms{loss_s}",
                    f"Avg {fmt(meta['ping_ms_avg'], 2)} ms · Max {fmt(meta.get('ping_ms_max'), 2)} ms · "
                    f"Loss avg {fmt(meta.get('packet_loss_pct_avg'), 3)}% / max {fmt(meta.get('packet_loss_pct_max'), 3)}%",
                )
            )
        if meta.get("sc_main_thread_ms_avg") is not None or meta.get("sc_gpu_ms_avg") is not None:
            rows.append(
                (
                    "SC Main / Rnd / GPU",
                    f"{fmt(meta.get('sc_main_thread_ms_avg'), 1)} / {fmt(meta.get('sc_render_thread_ms_avg'), 1)} / {fmt(meta.get('sc_gpu_ms_avg'), 1)} ms",
                    f"In-engine Client FPS: {fmt(meta.get('sc_client_fps_avg'), 1)} · FrameTime: {fmt(meta.get('sc_frame_time_ms_avg'), 2)} ms",
                )
            )
        if meta.get("vram_used_mb_avg") is not None:
            bud = meta.get("vram_budget_mb")
            rows.append(
                (
                    "SC VRAM",
                    f"{fmt(meta['vram_used_mb_avg'], 0)} / {fmt(bud, 0)} MB" if bud else f"{fmt(meta['vram_used_mb_avg'], 0)} MB",
                    "Dedicated VRAM reported by Star Citizen client renderer",
                )
            )
        if meta.get("vehicle_name") or meta.get("locomotion_state"):
            val = str(meta.get("vehicle_name") or meta.get("locomotion_state") or "—")
            if meta.get("master_mode"):
                val += f" ({meta['master_mode']})"
            rows.append(("State / Vehicle", val, f"Locomotion: {meta.get('locomotion_state') or '—'} · Class: {meta.get('vehicle_class') or '—'}"))

        if rows:
            with ui.element("div").classes("ll-tele-grid"):
                for label, value, tip in rows:
                    cell = ui.element("div").classes("ll-tele-cell")
                    if tip:
                        cell.tooltip(tip)
                    with cell:
                        ui.label(label).classes("ll-tele-label")
                        ui.label(value).classes("ll-tele-val truncate")


def build_sc_series_echart_option(ticks: list[dict[str, Any]], pal: dict[str, Any]) -> dict[str, Any] | None:
    """Build the ECharts option dict for a run's decoded 1 Hz Star Citizen telemetry timeline."""
    if not ticks:
        return None
    xs = [round(float(t.get("t_rel_s") or 0.0), 1) for t in ticks]
    sfps_s = [t.get("server_fps") for t in ticks]
    ping_s = [t.get("ping_ms") for t in ticks]
    main_s = [t.get("sc_main_thread_ms") for t in ticks]
    rnd_s = [t.get("sc_render_thread_ms") for t in ticks]
    gpu_s = [t.get("sc_gpu_ms") for t in ticks]

    series_list: list[dict[str, Any]] = []
    if any(v is not None for v in sfps_s):
        series_list.append(
            {
                "name": "Server FPS",
                "type": "line",
                "yAxisIndex": 0,
                "showSymbol": len(ticks) <= 45,
                "data": sfps_s,
                "itemStyle": {"color": pal["positive"]},
                "lineStyle": {"color": pal["positive"], "width": 2},
            }
        )
    if any(v is not None for v in ping_s):
        series_list.append(
            {
                "name": "Ping (ms)",
                "type": "line",
                "yAxisIndex": 1,
                "showSymbol": False,
                "data": ping_s,
                "itemStyle": {"color": pal["warning"]},
                "lineStyle": {"color": pal["warning"], "width": 1.6, "type": "dashed"},
            }
        )
    if any(v is not None for v in main_s):
        clr_main = PIPELINE_OVERLAY_COLORS["sc.main_thread"]
        series_list.append(
            {
                "name": "Main Thread (ms)",
                "type": "line",
                "yAxisIndex": 1,
                "showSymbol": False,
                "data": main_s,
                "itemStyle": {"color": clr_main},
                "lineStyle": {"color": clr_main, "width": 1.5},
            }
        )
    if any(v is not None for v in rnd_s):
        clr_rnd = PIPELINE_OVERLAY_COLORS["sc.render_thread"]
        series_list.append(
            {
                "name": "Render Thread (ms)",
                "type": "line",
                "yAxisIndex": 1,
                "showSymbol": False,
                "data": rnd_s,
                "itemStyle": {"color": clr_rnd},
                "lineStyle": {"color": clr_rnd, "width": 1.5},
            }
        )
    if any(v is not None for v in gpu_s):
        clr_gpu = PIPELINE_OVERLAY_COLORS["sc.gpu"]
        series_list.append(
            {
                "name": "SC GPU (ms)",
                "type": "line",
                "yAxisIndex": 1,
                "showSymbol": False,
                "data": gpu_s,
                "itemStyle": {"color": clr_gpu},
                "lineStyle": {"color": clr_gpu, "width": 1.5},
            }
        )

    if not series_list:
        return None

    muted_clr = pal["text_muted"]
    grid_clr = pal["grid"]
    fonts = pal.get("fonts") if isinstance(pal.get("fonts"), dict) else {}
    leg_fs = int(fonts.get("legend", 11))
    ax_fs = int(fonts.get("axis_label", 11))
    return {
        "backgroundColor": "transparent",
        "tooltip": echart_tooltip(pal, trigger="axis"),
        "legend": {"top": 4, "textStyle": {"color": muted_clr, "fontSize": leg_fs}},
        "grid": {"left": 48, "right": 52, "top": 36, "bottom": 34},
        "xAxis": {
            "type": "category",
            "data": [f"{x:.1f}s" for x in xs],
            "axisLabel": {"color": muted_clr, "fontSize": ax_fs},
            "axisLine": {"lineStyle": {"color": grid_clr}},
        },
        "yAxis": [
            {
                "type": "value",
                "name": "sFPS",
                "nameTextStyle": {"color": muted_clr, "fontSize": ax_fs},
                "axisLabel": {"color": muted_clr, "fontSize": ax_fs},
                "splitLine": {"lineStyle": {"color": grid_clr}},
            },
            {
                "type": "value",
                "name": "ms",
                "nameTextStyle": {"color": muted_clr, "fontSize": ax_fs},
                "axisLabel": {"color": muted_clr, "fontSize": ax_fs},
                "splitLine": {"show": False},
            },
        ],
        "series": series_list,
    }


def open_sc_series_dialog(
    run_id: int,
    *,
    title: str | None = None,
    dark_mode: bool = True,
    ui_density: str = "comfortable",
) -> None:
    """Open an on-demand dialog that lazily decodes ``sat_sc_telemetry_series`` for one run."""
    pal = echart_palette(dark_mode, density=ui_density)
    client = current_client()

    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-4 gap-3").style(
        "width: 860px; max-width: 95vw; max-height: 88vh;"
    ):
        with ui.row().classes("w-full items-center justify-between pb-2 ll-divider-b"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("public", size="18px").classes("ll-text-accent")
                ui.label(title or f"Star Citizen 1 Hz Telemetry Timeline · Run #{run_id}").classes(
                    "text-sm font-semibold ll-text"
                )
            ui.button(icon="close", on_click=dlg.close).props("flat round dense size=sm").classes("ll-btn-ghost")

        body = ui.column().classes("w-full gap-2.5 overflow-y-auto")
        with body:
            with ui.row().classes("w-full items-center justify-center py-8 gap-2"):
                ui.spinner("dots", size="24px").classes("ll-text-accent")
                ui.label("Decoding compressed 1 Hz Star Citizen telemetry series…").classes("text-xs ll-text-muted")

    dlg.open()

    async def _load() -> None:
        try:
            payload = await run.io_bound(services.get_run_sc_telemetry_series, int(run_id))
        except Exception as exc:
            safe_notify(f"Failed to decode SC telemetry series: {exc}", client=client, type="negative")
            if not body.is_deleted:
                body.clear()
                with body:
                    ui.label(f"Failed to load telemetry timeline: {exc}").classes("text-xs ll-text-danger py-4")
            return
        if body.is_deleted:
            return
        body.clear()
        with body:
            if not payload:
                ui.label("No Star Citizen telemetry stored for this run.").classes("text-xs ll-text-muted py-4")
                return
            meta = payload.get("meta") or {}
            ticks = payload.get("ticks") or []
            render_sc_run_badges(meta, compact=False)

            if not ticks:
                ui.label("Summary metadata is present, but no 1 Hz timeline series ticks were stored.").classes(
                    "text-xs ll-text-muted py-3"
                )
                return

            opt = build_sc_series_echart_option(ticks, pal)
            if opt is not None:
                ui.echart(opt, renderer="canvas").classes("w-full").style("height: 290px;")

            ui.label(
                f"Decoded {len(ticks)} ticks ({payload.get('encoding') or 'json_zlib'}) · "
                f"Location: {meta.get('location_hierarchy') or '—'}"
            ).classes("text-[0.6875rem] ll-num ll-text-subtle")

    ui.timer(0.01, _load, once=True)
