"""Pure, framework-agnostic view-model helpers for the Back Porch Workbench.

Strict separation from NiceGUI: contains zero UI widget imports so all KPI card
aggregation, formatting, and edge-case degradation logic is unit-testable in
isolation and reuses ``analysis/metrics.py`` as the single source of truth for
units, precision, and estimators.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import html as _html
import math
from typing import Any

from analysis.invariants import (
    denoiser_stages_for_case,
    fg_factor_label,
    fg_stages_or_fallback,
    format_upscaling_stage_label,
    format_vsync_label,
    lat_stages_for_case,
    stimulus_label,
    tech_role_for_stage,
    upscaling_stages_for_case,
)
from analysis.laft import (
    DEFAULT_LAFT_PRESET,
    LAFT_METRIC_META,
    LAFT_PRESETS,
    compute_effective_display_frametime,
    compute_effective_latency,
    compute_laft,
    extract_case_laft,
    normalize_laft_preset,
)
from analysis.metrics import (
    METRIC_REGISTRY,
    classify_delta,
    format_metric_delta,
    format_metric_value,
    get_metric_spec,
    normalize_project_domain,
)
from analysis.sc_telemetry import (
    SC_MENU_OPEN_WARN_PCT,
    SC_SFPS_LOW_WARN_THRESHOLD,
    leaf_location,
    short_shard_id,
)
from analysis.settings import (
    diff_case_settings,
    format_setting_token,
    parse_json_dict,
    resolve_effective_settings,
)
from ui.colors import (
    OVERLAY_TAG_TONES_DARK,
    _stage_pill_colors_for_group,
    css_color_to_hex,
    format_stage_pill_spec,
    pill_style_css,
    resolve_tech_pill_colors,
)


KPI_CARD_ORDER: tuple[str, ...] = ("latency", "framerate", "frametime", "efficiency", "laft")


def _finite(val: Any, *, positive: bool = False, nonneg: bool = False) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    if positive and fv <= 0.0:
        return None
    if nonneg and fv < 0.0:
        return None
    return fv


def _resolve_latency_metric_id(data: dict[str, Any], runs: list[dict[str, Any]]) -> str:
    """Resolve the active latency MetricSpec ID without ever mixing HW and SW sources."""
    raw_primary = str(data.get("case_primary_metric") or "").strip()
    if raw_primary in METRIC_REGISTRY and get_metric_spec(raw_primary).is_latency:
        return raw_primary
    if any(bool(r.get("has_osltt")) for r in runs if isinstance(r, dict)):
        return "osltt_stock_ms"
    return "pm_pc_latency_ms"


def _build_latency_card(data: dict[str, Any], runs: list[dict[str, Any]], has_any_runs: bool) -> dict[str, Any]:
    lat_id = _resolve_latency_metric_id(data, runs)
    lat_spec = get_metric_spec(lat_id)
    is_hw = lat_spec.source == "osltt"
    src_short = "HW E2E" if is_hw else "SW PC"
    src_full = "Hardware E2E (OSLTT)" if is_hw else "Software PC Latency (PresentMon)"

    agg = data.get("aggregate_stats") if isinstance(data.get("aggregate_stats"), dict) else {}
    cnt = int(agg.get("count") or 0)
    geomean = _finite(agg.get("geomean"), positive=True)
    median = _finite(agg.get("median"), positive=True)
    stddev = _finite(agg.get("stddev"), nonneg=True)
    p95 = _finite(agg.get("p95"), positive=True)
    p99 = _finite(agg.get("p99"), positive=True)

    if cnt > 0 and (geomean is not None or median is not None):
        headline_val = geomean if geomean is not None else median
        primary_value = format_metric_value(lat_id, headline_val)
        src_prefix = "Geomean" if geomean is not None else "Median"
        sec_lines: list[str] = [f"{src_prefix} {src_short}"]

        if stddev is not None:
            sec_lines.append(f"StdDev: ±{format_metric_value(lat_id, stddev)}")
        if p95 is not None:
            sec_lines.append(f"P95: {format_metric_value(lat_id, p95)}")
        if stddev is None and p95 is None:
            sec_lines.append(f"{cnt:,} valid samples")

        tip_lines = [
            f"Source: {src_full}",
            f"Valid samples: {cnt:,}",
        ]
        tip_rows: list[dict[str, str | None]] = [
            {
                "label": "Source",
                "value": "Hardware E2E (OSLTT)" if is_hw else "Software PC (PresentMon)",
                "detail": None,
            },
            {"label": "Valid samples", "value": f"{cnt:,}", "detail": None},
        ]
        if geomean is not None:
            gm_txt = format_metric_value(lat_id, geomean)
            tip_lines.append(f"Geomean: {gm_txt}")
            tip_rows.append({"label": "Geomean", "value": gm_txt, "detail": None})
        if median is not None:
            med_txt = format_metric_value(lat_id, median)
            tip_lines.append(f"Median: {med_txt}")
            tip_rows.append({"label": "Median", "value": med_txt, "detail": None})
        if stddev is not None:
            sd_txt = f"±{format_metric_value(lat_id, stddev)}"
            tip_lines.append(f"Std Dev: {sd_txt}")
            tip_rows.append({"label": "Std Dev", "value": sd_txt, "detail": None})
        if p95 is not None:
            p95_txt = format_metric_value(lat_id, p95)
            tip_lines.append(f"P95: {p95_txt}")
            tip_rows.append({"label": "P95", "value": p95_txt, "detail": None})
        if p99 is not None:
            p99_txt = format_metric_value(lat_id, p99)
            tip_lines.append(f"P99: {p99_txt}")
            tip_rows.append({"label": "P99", "value": p99_txt, "detail": None})

        return {
            "key": "latency",
            "title": "Latency",
            "available": True,
            "primary_value": primary_value,
            "secondary_lines": sec_lines,
            "source_prefix": src_prefix,
            "source_tag": src_short,
            "tooltip": "\n".join(tip_lines),
            "tooltip_model": {"rows": tip_rows, "footer": "Lower is better"},
        }

    empty_msg = "No runs yet" if not has_any_runs else "No latency samples"
    empty_tip = "No valid latency samples recorded for this case yet."
    return {
        "key": "latency",
        "title": "Latency",
        "available": False,
        "primary_value": "—",
        "secondary_lines": [empty_msg],
        "tooltip": empty_tip,
        "tooltip_model": {"rows": [], "footer": empty_tip},
    }


def _select_primary_fps_dicts(
    data: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, bool]:
    """Return ``(primary_dict, display_dict, present_dict, is_display_primary)`` for FPS/FT cards."""
    d_raw = data.get("aggregate_display_framerate_stats")
    p_raw = data.get("aggregate_present_framerate_stats")
    f_raw = data.get("aggregate_framerate_stats")

    d_agg = d_raw if isinstance(d_raw, dict) else None
    p_agg = p_raw if isinstance(p_raw, dict) else None
    f_agg = f_raw if isinstance(f_raw, dict) else None

    has_d = d_agg is not None and (
        _finite(d_agg.get("avg_fps"), positive=True) is not None
        or _finite(d_agg.get("avg_ft_ms"), positive=True) is not None
    )
    has_p = p_agg is not None and (
        _finite(p_agg.get("avg_fps"), positive=True) is not None
        or _finite(p_agg.get("avg_ft_ms"), positive=True) is not None
    )
    has_f = f_agg is not None and (
        _finite(f_agg.get("avg_fps"), positive=True) is not None
        or _finite(f_agg.get("avg_ft_ms"), positive=True) is not None
    )

    if has_d:
        return d_agg, d_agg, (p_agg if has_p else None), True
    if has_f:
        is_disp = str(f_agg.get("source") or "display").lower() != "present"
        return f_agg, (d_agg if has_d else None), (p_agg if has_p else None), is_disp
    if has_p:
        return p_agg, None, p_agg, False
    return None, None, None, True


def _build_framerate_card(data: dict[str, Any], has_any_runs: bool) -> dict[str, Any]:
    primary_d, d_agg, p_agg, is_disp = _select_primary_fps_dicts(data)
    avg_fps = _finite(primary_d.get("avg_fps"), positive=True) if primary_d else None

    if primary_d is not None and avg_fps is not None:
        fps_id = "pm_fps_display" if is_disp else "pm_fps_present"
        p1_id = "pm_fps_1pct_low_display" if is_disp else "pm_fps_1pct_low_present"
        p01_id = "pm_fps_01pct_low_display" if is_disp else "pm_fps_01pct_low_present"

        primary_value = format_metric_value(fps_id, avg_fps)
        p1_low = _finite(primary_d.get("p1_low_fps"), positive=True)
        p01_low = _finite(primary_d.get("p01_low_fps"), positive=True)
        med_fps = _finite(primary_d.get("median"), positive=True)
        sd_fps = _finite(primary_d.get("stddev"), nonneg=True)
        cnt = int(primary_d.get("count") or 0)
        unit_lbl = "frames" if primary_d.get("is_full_frame", True) else "windows"

        pres_avg = _finite(p_agg.get("avg_fps"), positive=True) if (is_disp and p_agg is not None) else None
        pres_p1 = _finite(p_agg.get("p1_low_fps"), positive=True) if (is_disp and p_agg is not None) else None

        src_lbl = "Display" if is_disp else "Present"
        sec_lines: list[str] = [f"Average {src_lbl}"]
        if med_fps is not None:
            sec_lines.append(f"Median: {format_metric_value(fps_id, med_fps)}")
        if p1_low is not None:
            sec_lines.append(f"1% Low: {format_metric_value(p1_id, p1_low)}")

        tip_lines = [f"{src_lbl} Avg: {primary_value}"]
        if p1_low is not None:
            tip_lines.append(f"{src_lbl} 1% Low: {format_metric_value(p1_id, p1_low)}")
        if p01_low is not None:
            tip_lines.append(f"{src_lbl} 0.1% Low: {format_metric_value(p01_id, p01_low)}")
        if med_fps is not None:
            tip_lines.append(f"{src_lbl} Median: {format_metric_value(fps_id, med_fps)}")
        if sd_fps is not None:
            tip_lines.append(f"{src_lbl} SD: ±{format_metric_value(fps_id, sd_fps)}")
        if pres_avg is not None:
            tip_lines.append(f"Present Avg: {format_metric_value('pm_fps_present', pres_avg)}")
            if pres_p1 is not None:
                tip_lines.append(f"Present 1% Low: {format_metric_value('pm_fps_1pct_low_present', pres_p1)}")
        if cnt > 0:
            tip_lines.append(f"Pooled count: {cnt:,} {unit_lbl}")

        avg_detail_parts: list[str] = []
        if med_fps is not None:
            avg_detail_parts.append(f"Med {format_metric_value(fps_id, med_fps)}")
        if sd_fps is not None:
            avg_detail_parts.append(f"SD ±{format_metric_value(fps_id, sd_fps)}")
        tip_rows: list[dict[str, str | None]] = [
            {
                "label": f"{src_lbl} Avg",
                "value": primary_value,
                "detail": " · ".join(avg_detail_parts) if avg_detail_parts else None,
            }
        ]
        if p1_low is not None:
            tip_rows.append(
                {
                    "label": "1% Low",
                    "value": format_metric_value(p1_id, p1_low),
                    "detail": f"0.1% Low {format_metric_value(p01_id, p01_low)}" if p01_low is not None else None,
                }
            )
        if pres_avg is not None:
            tip_rows.append(
                {
                    "label": "Present Avg",
                    "value": format_metric_value("pm_fps_present", pres_avg),
                    "detail": (
                        f"1% Low {format_metric_value('pm_fps_1pct_low_present', pres_p1)}"
                        if pres_p1 is not None
                        else None
                    ),
                }
            )
        fps_footer = f"Higher is better · {cnt:,} {unit_lbl}" if cnt > 0 else "Higher is better"

        return {
            "key": "framerate",
            "title": "Framerate",
            "available": True,
            "primary_value": primary_value,
            "secondary_lines": sec_lines,
            "source_prefix": "Average",
            "source_tag": src_lbl,
            "tooltip": "\n".join(tip_lines),
            "tooltip_model": {"rows": tip_rows, "footer": fps_footer},
        }

    empty_msg = "No runs yet" if not has_any_runs else "No framerate telemetry"
    empty_tip = "No framerate telemetry recorded for this case yet."
    return {
        "key": "framerate",
        "title": "Framerate",
        "available": False,
        "primary_value": "—",
        "secondary_lines": [empty_msg],
        "tooltip": empty_tip,
        "tooltip_model": {"rows": [], "footer": empty_tip},
    }


def _build_frametime_card(data: dict[str, Any], has_any_runs: bool) -> dict[str, Any]:
    primary_d, d_agg, p_agg, is_disp = _select_primary_fps_dicts(data)
    avg_ft = _finite(primary_d.get("avg_ft_ms"), positive=True) if primary_d else None

    if primary_d is not None and avg_ft is not None:
        ft_id = "pm_frametime_display_ms" if is_disp else "pm_frametime_present_ms"
        primary_value = format_metric_value(ft_id, avg_ft)

        p99_ft = _finite(primary_d.get("p99_ft_ms"), positive=True)
        med_ft = _finite(primary_d.get("median_ft_ms"), positive=True)
        sd_ft = _finite(primary_d.get("stddev_ft_ms"), nonneg=True)
        cnt = int(primary_d.get("count") or 0)

        pres_avg_ft = _finite(p_agg.get("avg_ft_ms"), positive=True) if (is_disp and p_agg is not None) else None
        pres_p99_ft = _finite(p_agg.get("p99_ft_ms"), positive=True) if (is_disp and p_agg is not None) else None

        src_lbl = "Display" if is_disp else "Present"
        sec_lines: list[str] = [f"Average {src_lbl}"]
        if med_ft is not None:
            sec_lines.append(f"Median: {format_metric_value(ft_id, med_ft)}")
        if p99_ft is not None:
            sec_lines.append(f"P99: {format_metric_value(ft_id, p99_ft)}")

        tip_lines = [f"{src_lbl} Avg Frametime: {primary_value}"]
        if med_ft is not None:
            tip_lines.append(f"{src_lbl} Median: {format_metric_value(ft_id, med_ft)}")
        if sd_ft is not None:
            tip_lines.append(f"{src_lbl} SD: ±{format_metric_value(ft_id, sd_ft)}")
        if p99_ft is not None:
            tip_lines.append(f"{src_lbl} P99: {format_metric_value(ft_id, p99_ft)}")
        if pres_avg_ft is not None:
            tip_lines.append(f"Present Avg Frametime: {format_metric_value('pm_frametime_present_ms', pres_avg_ft)}")
            if pres_p99_ft is not None:
                tip_lines.append(f"Present P99: {format_metric_value('pm_frametime_present_ms', pres_p99_ft)}")
        if cnt > 0:
            tip_lines.append(f"Pooled frames: {cnt:,}")

        ft_detail_parts: list[str] = []
        if med_ft is not None:
            ft_detail_parts.append(f"Med {format_metric_value(ft_id, med_ft)}")
        if sd_ft is not None:
            ft_detail_parts.append(f"SD ±{format_metric_value(ft_id, sd_ft)}")
        tip_rows: list[dict[str, str | None]] = [
            {
                "label": f"{src_lbl} Avg",
                "value": primary_value,
                "detail": " · ".join(ft_detail_parts) if ft_detail_parts else None,
            }
        ]
        if p99_ft is not None:
            tip_rows.append(
                {
                    "label": "P99",
                    "value": format_metric_value(ft_id, p99_ft),
                    "detail": None,
                }
            )
        if pres_avg_ft is not None:
            tip_rows.append(
                {
                    "label": "Present Avg",
                    "value": format_metric_value("pm_frametime_present_ms", pres_avg_ft),
                    "detail": (
                        f"P99 {format_metric_value('pm_frametime_present_ms', pres_p99_ft)}"
                        if pres_p99_ft is not None
                        else None
                    ),
                }
            )
        ft_footer = f"Lower is better · {cnt:,} frames" if cnt > 0 else "Lower is better"

        return {
            "key": "frametime",
            "title": "Frametime",
            "available": True,
            "primary_value": primary_value,
            "secondary_lines": sec_lines,
            "source_prefix": "Average",
            "source_tag": src_lbl,
            "tooltip": "\n".join(tip_lines),
            "tooltip_model": {"rows": tip_rows, "footer": ft_footer},
        }

    empty_msg = "No runs yet" if not has_any_runs else "No frametime telemetry"
    empty_tip = "No frametime telemetry recorded for this case yet."
    return {
        "key": "frametime",
        "title": "Frametime",
        "available": False,
        "primary_value": "—",
        "secondary_lines": [empty_msg],
        "tooltip": empty_tip,
        "tooltip_model": {"rows": [], "footer": empty_tip},
    }


def _build_efficiency_card(data: dict[str, Any], has_any_runs: bool) -> dict[str, Any]:
    p_hw = data.get("pooled_hw_telemetry") if isinstance(data.get("pooled_hw_telemetry"), dict) else {}
    p_gw = data.get("pooled_gpu_work") if isinstance(data.get("pooled_gpu_work"), dict) else {}

    avg_pwr = _finite(p_hw.get("avg_gpu_power_w"), positive=True)
    mj_per_frame = _finite(p_gw.get("mj_per_frame"), positive=True)

    primary_fps_d, _d_agg, _p_agg, is_disp = _select_primary_fps_dicts(data)
    eff_fps = _finite(primary_fps_d.get("avg_fps"), positive=True) if primary_fps_d else None
    if eff_fps is None and avg_pwr is not None and mj_per_frame is not None and mj_per_frame > 0.0:
        eff_fps = (1000.0 * avg_pwr) / mj_per_frame

    fps_per_watt: float | None = None
    if eff_fps is not None and avg_pwr is not None and avg_pwr > 0.0:
        fps_per_watt = eff_fps / avg_pwr
    elif mj_per_frame is not None and mj_per_frame > 0.0:
        fps_per_watt = 1000.0 / mj_per_frame

    if fps_per_watt is not None or mj_per_frame is not None or avg_pwr is not None:
        fps_id = "pm_fps_display" if is_disp else "pm_fps_present"
        if fps_per_watt is not None:
            primary_value = format_metric_value("pm_fps_per_watt", fps_per_watt)
        elif mj_per_frame is not None:
            primary_value = format_metric_value("pm_energy_per_frame_mj", mj_per_frame)
        else:
            primary_value = format_metric_value("pm_gpu_power_w", avg_pwr)

        line1_bits: list[str] = []
        if avg_pwr is not None:
            pwr_num = format_metric_value("pm_gpu_power_w", avg_pwr, include_unit=False)
            pwr_unit = get_metric_spec("pm_gpu_power_w").unit
            line1_bits.append(f"{pwr_num}{pwr_unit} Avg")
        if eff_fps is not None:
            line1_bits.append(format_metric_value(fps_id, eff_fps))
        elif mj_per_frame is not None and fps_per_watt is not None:
            line1_bits.append(format_metric_value("pm_energy_per_frame_mj", mj_per_frame))

        sec_lines = [" · ".join(line1_bits)] if line1_bits else ["Power telemetry active"]

        tip_lines: list[str] = []
        tip_rows: list[dict[str, str | None]] = []
        if fps_per_watt is not None:
            eff_txt = format_metric_value("pm_fps_per_watt", fps_per_watt)
            tip_lines.append(f"Efficiency: {eff_txt}")
            tip_rows.append({"label": "Efficiency", "value": eff_txt, "detail": None})
        if mj_per_frame is not None:
            mj_txt = format_metric_value("pm_energy_per_frame_mj", mj_per_frame)
            tip_lines.append(f"Energy per Frame: {mj_txt}")
            tip_rows.append({"label": "Energy / Frame", "value": mj_txt, "detail": None})
        if avg_pwr is not None:
            pwr_txt = format_metric_value("pm_gpu_power_w", avg_pwr)
            tip_lines.append(f"Avg GPU Power: {pwr_txt}")
            tip_rows.append({"label": "Avg GPU Power", "value": pwr_txt, "detail": None})
        if eff_fps is not None:
            fps_txt = format_metric_value(fps_id, eff_fps)
            tip_lines.append(f"Effective FPS: {fps_txt}")
            tip_rows.append({"label": "Effective FPS", "value": fps_txt, "detail": None})
        avg_clk = _finite(p_hw.get("avg_gpu_clock_mhz"), positive=True)
        if avg_clk is not None:
            clk_txt = f"{avg_clk:.0f} MHz"
            tip_lines.append(f"Avg GPU Clock: {clk_txt}")
            tip_rows.append({"label": "Avg GPU Clock", "value": clk_txt, "detail": None})
        avg_temp = _finite(p_hw.get("avg_gpu_temp_c"), nonneg=True)
        if avg_temp is not None:
            temp_txt = f"{avg_temp:.1f} °C"
            tip_lines.append(f"Avg GPU Temp: {temp_txt}")
            tip_rows.append({"label": "Avg GPU Temp", "value": temp_txt, "detail": None})
        work_idx = _finite(p_gw.get("gpu_work_index_pct"), nonneg=True)
        if work_idx is not None:
            wk_txt = f"{work_idx:.1f}%"
            tip_lines.append(f"GPU Work Index: {wk_txt}")
            tip_rows.append({"label": "GPU Work Index", "value": wk_txt, "detail": None})

        return {
            "key": "efficiency",
            "title": "Efficiency",
            "available": True,
            "primary_value": primary_value,
            "secondary_lines": sec_lines,
            "tooltip": "\n".join(tip_lines),
            "tooltip_model": {"rows": tip_rows, "footer": "Higher FPS/W · Lower mJ/frame"},
        }

    empty_msg = "No runs yet" if not has_any_runs else "No power telemetry"
    empty_tip = "No GPU power telemetry recorded for this case yet."
    return {
        "key": "efficiency",
        "title": "Efficiency",
        "available": False,
        "primary_value": "—",
        "secondary_lines": [empty_msg],
        "tooltip": empty_tip,
        "tooltip_model": {"rows": [], "footer": empty_tip},
    }


def build_laft_tooltip_model(laft: Mapping[str, Any]) -> dict[str, Any]:
    """Build a structured 2-column tooltip view-model for a computed LAFT result.

    Returns ``{"rows": [{"label", "value", "detail"}, ...], "footer": str}`` with
    explicit fallback provenance when legacy captures lack per-frame P99 frametime
    or P95 latency tail samples.
    """
    norm_preset = normalize_laft_preset(laft.get("preset"))
    p_meta = LAFT_PRESETS[norm_preset]
    preset_label = str(p_meta["label"])

    ft_eff = float(laft["ft_eff_ms"])
    l_eff = float(laft["l_eff_ms"])
    l_comp = float(laft["latency_component_ms"])
    w_val = float(laft["w"])

    ft_med = _finite(laft.get("ft_median_ms"), positive=True)
    ft_p99 = _finite(laft.get("ft_p99_ms"), positive=True)
    ft_is_fb = bool(laft.get("ft_is_avg_fallback")) or ft_med is None or ft_p99 is None
    refresh_clamped = bool(laft.get("refresh_clamped"))

    if ft_is_fb:
        ft_detail = "(avg fallback)"
    else:
        ft_detail = f"Med {ft_med:.2f} · P99 {ft_p99:.2f}"
    if refresh_clamped:
        ft_detail += " · Hz-clamped"

    l_med = _finite(laft.get("l_median_ms"), positive=True)
    l_p95 = _finite(laft.get("l_p95_ms"), positive=True)
    lat_is_fb = bool(laft.get("latency_is_avg_fallback")) or l_med is None or l_p95 is None

    if lat_is_fb:
        lat_detail = "(avg fallback)"
    else:
        lat_detail = f"Med {l_med:.2f} · P95 {l_p95:.2f}"

    src_val = (
        "Hardware E2E (OSLTT)"
        if str(laft.get("latency_source") or "").strip().lower() == "hw_e2e"
        else "Software PC (PresentMon)"
    )

    rows: list[dict[str, str | None]] = [
        {
            "label": "Eff. Frametime",
            "value": f"{ft_eff:.2f} ms",
            "detail": ft_detail,
        },
        {
            "label": "Eff. Latency",
            "value": f"{l_eff:.2f} ms",
            "detail": lat_detail,
        },
        {
            "label": "Weighted Latency",
            "value": f"+{l_comp:.2f} ms",
            "detail": f"× {w_val:.2f} · {preset_label}",
        },
        {
            "label": "Source",
            "value": src_val,
            "detail": None,
        },
    ]

    footer = (
        "Lower is better · Legacy avg fallback (no tail samples)"
        if (ft_is_fb or lat_is_fb)
        else "Lower is better · 70/30 Med/Tail blend"
    )
    return {"rows": rows, "footer": footer}


def _tooltip_model_to_plain_text(model: Mapping[str, Any]) -> str:
    lines: list[str] = []
    for row in model.get("rows") or ():
        lbl = str(row.get("label") or "")
        val = str(row.get("value") or "")
        det = str(row.get("detail") or "").strip()
        lines.append(f"{lbl}: {val}" + (f" ({det})" if det else ""))
    footer = str(model.get("footer") or "").strip()
    if footer:
        lines.append(footer)
    return "\n".join(lines)


def _build_laft_card(
    data: dict[str, Any],
    runs: list[dict[str, Any]],
    has_any_runs: bool,
    *,
    laft_preset: str = DEFAULT_LAFT_PRESET,
) -> dict[str, Any]:
    norm_preset = normalize_laft_preset(laft_preset)
    p_meta = LAFT_PRESETS[norm_preset]

    # 1. Display frametime component (MsBetweenDisplayChange only)
    ft_stats = data.get("laft_display_ft_stats") if isinstance(data.get("laft_display_ft_stats"), dict) else None
    if ft_stats is None:
        d_raw = data.get("aggregate_display_framerate_stats")
        if not isinstance(d_raw, dict):
            f_raw = data.get("aggregate_framerate_stats")
            if isinstance(f_raw, dict) and str(f_raw.get("source") or "").lower() == "display":
                d_raw = f_raw
        if isinstance(d_raw, dict):
            ft_med = _finite(d_raw.get("median_ft_ms"), positive=True)
            ft_p99 = _finite(d_raw.get("p99_ft_ms"), positive=True)
            ft_avg = _finite(d_raw.get("avg_ft_ms"), positive=True)
            hz = _finite(data.get("effective_refresh_hz"), positive=True)
            ft_stats = compute_effective_display_frametime(
                None,
                ft_median_ms=ft_med,
                ft_p99_ms=ft_p99,
                ft_avg_fallback_ms=ft_avg,
                refresh_hz=hz,
                clamp_to_refresh=True,
            )

    # 2. Latency component (prefer HW E2E; explicitly tagged if SW PC)
    lat_id = _resolve_latency_metric_id(data, runs)
    lat_spec = get_metric_spec(lat_id)
    is_hw = lat_spec.source == "osltt"
    lat_src_key = "hw_e2e" if is_hw else "sw_pc"
    src_short = "HW E2E" if is_hw else "SW PC"

    agg = data.get("aggregate_stats") if isinstance(data.get("aggregate_stats"), dict) else {}
    cnt = int(agg.get("count") or 0)
    lat_stats: dict[str, Any] | None = None
    if cnt > 0:
        l_med = _finite(agg.get("median"), positive=True)
        l_p95 = _finite(agg.get("p95"), positive=True)
        l_avg_fb = l_med or _finite(agg.get("geomean"), positive=True)
        lat_stats = compute_effective_latency(
            None,
            l_median_ms=l_med,
            l_p95_ms=l_p95,
            l_avg_fallback_ms=l_avg_fb,
            latency_source=lat_src_key,
        )

    laft = compute_laft(ft_stats, lat_stats, preset=norm_preset)
    if laft is not None:
        primary_value = f"{LAFT_METRIC_META['fmt'].format(laft['laft_ms'])} {LAFT_METRIC_META['unit']}"
        ft_ms = laft["ft_eff_ms"]
        ft_fps = laft["ft_eff_fps"]
        l_comp = laft["latency_component_ms"]

        sec_lines = [
            f"FT {ft_ms:.2f} ms ({round(ft_fps)} FPS)",
            f"+ {l_comp:.2f} ms ({laft['preset_short']} · L)",
        ]
        tip_model = build_laft_tooltip_model(laft)

        return {
            "key": "laft",
            "title": "LAFT",
            "available": True,
            "primary_value": primary_value,
            "secondary_lines": sec_lines,
            "source_tag": src_short,
            "latency_source": lat_src_key,
            "preset": norm_preset,
            "preset_short": p_meta["short"],
            "laft": laft,
            "tooltip": _tooltip_model_to_plain_text(tip_model),
            "tooltip_model": tip_model,
        }

    empty_msg = "No runs yet" if not has_any_runs else "Needs Display FT + Latency"
    empty_model: dict[str, Any] = {
        "rows": [
            {
                "label": "Preset",
                "value": str(p_meta["label"]),
                "detail": f"{p_meta['desc']} (w = {float(p_meta['w']):.2f})",
            }
        ],
        "footer": "Requires Display Frametime and Latency samples",
    }
    return {
        "key": "laft",
        "title": "LAFT",
        "available": False,
        "primary_value": "—",
        "secondary_lines": [empty_msg],
        "source_tag": "",
        "latency_source": None,
        "preset": norm_preset,
        "preset_short": p_meta["short"],
        "laft": None,
        "tooltip": _tooltip_model_to_plain_text(empty_model),
        "tooltip_model": empty_model,
    }


def build_case_kpi_cards(
    data: dict[str, Any] | None,
    *,
    laft_preset: str = DEFAULT_LAFT_PRESET,
) -> list[dict[str, Any]]:
    """Build the 5 ordered KPI rail card payloads for Workbench Case View (L2).

    Consumes the already-fetched ``services.list_test_runs(...)`` payload with
    zero additional DB queries. Missing domains degrade cleanly to ``"—"`` with
    ``available=False`` and never fabricate zeros.
    """
    safe_data = data if isinstance(data, dict) else {}
    runs = list(safe_data.get("runs") or ())
    has_any_runs = len(runs) > 0
    return [
        _build_latency_card(safe_data, runs, has_any_runs),
        _build_framerate_card(safe_data, has_any_runs),
        _build_frametime_card(safe_data, has_any_runs),
        _build_efficiency_card(safe_data, has_any_runs),
        _build_laft_card(safe_data, runs, has_any_runs, laft_preset=laft_preset),
    ]


# ---------------------------------------------------------------------------
# Bottom Consistency Panel Helpers: Shared Metadata Hoisting & Pairwise Matrix
# ---------------------------------------------------------------------------

_HOISTABLE_RUN_FIELDS: tuple[str, ...] = ("driver", "refresh", "shard", "location", "ship")


def _extract_run_context_fields(run: dict[str, Any]) -> dict[str, str]:
    """Extract normalized hoistable context attributes for a single run dict."""
    out: dict[str, str] = {}
    r_env = run.get("run_environment") if isinstance(run.get("run_environment"), dict) else {}
    drv = str(r_env.get("gpu_driver_version") or run.get("driver_version") or "").strip()
    if drv:
        out["driver"] = drv if drv.lower().startswith("drv ") else f"Drv {drv}"

    hz_raw = r_env.get("display_refresh_hz")
    if hz_raw is None:
        hz_raw = run.get("refresh_hz")
    hz_val = _finite(hz_raw, positive=True)
    if hz_val is not None:
        out["refresh"] = f"{hz_val:g}Hz"

    sc = run.get("sc_telemetry") if isinstance(run.get("sc_telemetry"), dict) else {}
    if sc.get("shard_id") or sc.get("shard_name"):
        s_short = short_shard_id(sc.get("shard_id"), sc.get("shard_name"), max_len=14)
        if s_short:
            out["shard"] = f"Shard {s_short}"
    elif run.get("shard"):
        s_raw = str(run["shard"]).strip()
        if s_raw:
            out["shard"] = s_raw if s_raw.lower().startswith("shard ") else f"Shard {s_raw}"

    loc = leaf_location(sc.get("location_hierarchy")) if sc else None
    if not loc and run.get("location"):
        loc = str(run["location"]).strip()
    if loc:
        out["location"] = loc

    ship = str(sc.get("vehicle_name") or sc.get("vehicle_class") or run.get("ship") or "").strip()
    if ship:
        out["ship"] = ship

    return out


def _format_p_compact(p_val: float | None) -> str:
    if p_val is None or not math.isfinite(p_val):
        return "—"
    if p_val < 0.0001:
        return "< 0.0001"
    return f"{p_val:.4f}"


def partition_run_metadata(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Partition per-run environment & context metadata into hoisted ``shared`` constants
    versus compact ``per_run_varying`` badges (varying fields + active diagnostic/confound flags).

    - When ``len(runs) >= 1`` and all runs share the exact same non-empty value for a
      hoistable field (``driver``, ``refresh``, ``shard``, ``location``, ``ship``), it is
      hoisted into ``shared`` so individual table rows stay clean.
    - Active confounds (e.g., ``Same Session · PID <pid>`` when > 1 run shares a PID,
      ``Shared Launch``, Star Citizen low sFPS / menu open / high packet loss) are never
      hoisted and always appear in ``per_run_varying`` for the affected run(s).
    - Full metadata for every run is preserved in ``per_run_tooltips`` for hover inspection.
    """
    run_list = [r if isinstance(r, dict) else {} for r in (runs or ())]
    n_runs = len(run_list)
    if n_runs == 0:
        return {
            "shared": {},
            "shared_summary": "",
            "per_run_varying": [],
            "per_run_tooltips": [],
        }

    ctx_by_run = [_extract_run_context_fields(r) for r in run_list]

    # Identify fields that are non-empty and identical across EVERY run
    shared: dict[str, str] = {}
    for fkey in _HOISTABLE_RUN_FIELDS:
        vals = [c.get(fkey) for c in ctx_by_run]
        if all(vals) and len(set(vals)) == 1:
            shared[fkey] = str(vals[0])

    shared_summary = " · ".join(shared[k] for k in _HOISTABLE_RUN_FIELDS if k in shared)

    # Count PIDs across runs to detect shared-session confounds even without precomputed session_warning
    pid_counts: dict[Any, int] = {}
    for r in run_list:
        pid_v = r.get("game_pid") if r.get("game_pid") is not None else r.get("pid")
        if pid_v is not None:
            pid_counts[pid_v] = pid_counts.get(pid_v, 0) + 1

    per_run_varying: list[list[dict[str, Any]]] = []
    per_run_tooltips: list[str] = []

    for idx, (r, ctx) in enumerate(zip(run_list, ctx_by_run)):
        badges: list[dict[str, Any]] = []
        tip_lines: list[str] = [str(r.get("file_name") or r.get("title") or f"Run {idx + 1}")]

        pid_v = r.get("game_pid") if r.get("game_pid") is not None else r.get("pid")
        if pid_v is not None:
            exe_txt = str(r.get("game_exe") or "Game")
            start_txt = str(r.get("game_start_time_str") or "").strip()
            proc_line = f"Process: {exe_txt} · PID {pid_v}" + (f" · started {start_txt}" if start_txt else "")
            tip_lines.append(proc_line)
        if r.get("scaler_pid") is not None:
            tip_lines.append(
                f"Scaler: {r.get('scaler_exe') or 'Scaler'} · PID {r['scaler_pid']}"
                + (f" · started {r['scaler_start_time_str']}" if r.get("scaler_start_time_str") else "")
            )

        # 1. Active session / launch confound flags
        r_sw = r.get("session_warning") if isinstance(r.get("session_warning"), dict) else {}
        same_dup = r_sw.get("same_case_duplicate")
        cross_dup = r_sw.get("cross_case_duplicate")
        is_same_pid_dup = bool(same_dup) or (n_runs > 1 and pid_v is not None and pid_counts.get(pid_v, 0) > 1)
        if is_same_pid_dup:
            dup_pid = (same_dup.get("game_pid") if isinstance(same_dup, dict) else None)
            if dup_pid is None:
                dup_pid = pid_v
            lbl = f"Same Session · PID {dup_pid}" if dup_pid is not None else "Same Session"
            tip = (
                str(same_dup.get("tooltip") or "")
                if isinstance(same_dup, dict)
                else f"Multiple runs in this case share PID {dup_pid} (same game launch)"
            )
            badges.append({"key": "same_session", "label": lbl, "tone": "warn", "tooltip": tip or lbl})
        if cross_dup:
            tip = (
                str(cross_dup.get("tooltip") or "Shared game launch across test cases")
                if isinstance(cross_dup, dict)
                else "Shared game launch across test cases"
            )
            badges.append({"key": "shared_launch", "label": "Shared Launch", "tone": "warn", "tooltip": tip})

        # 2. Varying hoistable context attributes (driver, refresh, shard, location, ship)
        for fkey in _HOISTABLE_RUN_FIELDS:
            val = ctx.get(fkey)
            if not val:
                continue
            tip_lines.append(f"{fkey.title()}: {val}")
            if fkey not in shared:
                disp = val if (fkey != "ship" or len(val) <= 20) else (val[:19] + "…")
                tone = "info" if fkey == "shard" else ("warn" if fkey == "driver" else "neutral")
                badges.append({"key": fkey, "label": disp, "tone": tone, "tooltip": f"{fkey.title()}: {val}"})

        # 3. Star Citizen dynamic run-level telemetry flags (sFPS, packet loss, menu open, debug OFF)
        sc = r.get("sc_telemetry") if isinstance(r.get("sc_telemetry"), dict) else None
        if sc:
            sfps_avg = _finite(sc.get("server_fps_avg"), nonneg=True)
            if sfps_avg is not None:
                tip_lines.append(f"Server FPS: {sfps_avg:.1f} sFPS")
                if sfps_avg < 10.0:
                    badges.append({
                        "key": "sc_sfps",
                        "label": f"{sfps_avg:.1f} sFPS",
                        "tone": "danger",
                        "tooltip": f"Severely degraded Star Citizen server tick rate ({sfps_avg:.1f} sFPS)",
                    })
                elif sfps_avg < SC_SFPS_LOW_WARN_THRESHOLD:
                    badges.append({
                        "key": "sc_sfps",
                        "label": f"{sfps_avg:.1f} sFPS",
                        "tone": "warn",
                        "tooltip": f"Low Star Citizen server tick rate ({sfps_avg:.1f} sFPS)",
                    })
            elif not int(sc.get("debug_info_enabled") or 0):
                badges.append({
                    "key": "sc_debug_off",
                    "label": "SC Debug OFF",
                    "tone": "neutral",
                    "tooltip": "Star Citizen r_DisplayInfo was OFF during this run",
                })

            ping_avg = _finite(sc.get("ping_ms_avg"), nonneg=True)
            loss_avg = _finite(sc.get("packet_loss_pct_avg"), nonneg=True)
            if ping_avg is not None:
                loss_f = loss_avg if loss_avg is not None else 0.0
                tip_lines.append(f"Network: {ping_avg:.0f} ms ping" + (f" / {loss_f:.1f}% loss" if loss_f > 0.05 else ""))
                if loss_f >= 1.0:
                    badges.append({
                        "key": "sc_loss",
                        "label": f"Loss {loss_f:.1f}%",
                        "tone": "warn",
                        "tooltip": f"Elevated packet loss ({loss_f:.1f}%) · Ping {ping_avg:.0f} ms",
                    })

            menu_pct = _finite(sc.get("menu_open_pct"), nonneg=True)
            if menu_pct is not None and menu_pct > SC_MENU_OPEN_WARN_PCT:
                badges.append({
                    "key": "sc_menu",
                    "label": f"Menu {menu_pct:.0f}%",
                    "tone": "warn",
                    "tooltip": f"In-game menu was open for {menu_pct:.1f}% of telemetry ticks",
                })

        per_run_varying.append(badges)
        per_run_tooltips.append("\n".join(tip_lines))

    return {
        "shared": shared,
        "shared_summary": shared_summary,
        "per_run_varying": per_run_varying,
        "per_run_tooltips": per_run_tooltips,
    }


def build_pairwise_matrix(
    runs: Sequence[dict[str, Any]],
    pairwise_results: Sequence[dict[str, Any]],
    *,
    alpha: float = 0.05,
    metric_id: str | None = None,
    mode: str = "triangle",
) -> dict[str, Any]:
    """Build a deterministic 2D Mann-Whitney U matrix for ``R1..RN``.

    Modes:
      - ``"triangle"`` (default): trimmed ``(N-1) × (N-1)`` lower triangle
        (rows ``R2..RN``, columns ``R1..R(N-1)``) with diagonal ``col_header``
        cells positioned immediately above each column's first data cell.
      - ``"full"``: symmetric ``N × N`` grid (rows & columns ``R1..RN``) with
        ``diag`` self-cells and antisymmetric mirrored upper triangle.

    Sign convention:
      Every comparison cell ``(row_run, col_run)`` enforces
      ``delta = value(Row) - value(Col)`` so Column 1 (``R2 vs R1``, ``R3 vs R1``, …)
      matches the exact sign of ``Δ Run 1`` in the Runs table.
      ``total_pairs`` and ``significant_count`` always count unique unordered pairs
      (never double-counted in ``"full"`` mode).
    """
    norm_mode = str(mode or "triangle").strip().lower()
    if norm_mode not in ("triangle", "full"):
        raise ValueError(f"Unsupported pairwise matrix mode: {mode!r} (expected 'triangle' or 'full')")

    run_list = [r if isinstance(r, dict) else {} for r in (runs or ())]
    n = len(run_list)

    resolved_mid = str(metric_id or "").strip()
    if not resolved_mid:
        for p in (pairwise_results or ()):
            if isinstance(p, dict) and p.get("metric_id"):
                resolved_mid = str(p["metric_id"]).strip()
                break

    spec = METRIC_REGISTRY.get(resolved_mid) if resolved_mid else None
    unit = spec.unit if spec is not None else ""
    if not unit:
        for p in (pairwise_results or ()):
            if isinstance(p, dict) and p.get("unit"):
                unit = str(p["unit"]).strip()
                break
    if not unit:
        unit = "ms"

    if spec is not None:
        decimals = int(spec.decimals)
    elif unit.upper() == "FPS":
        decimals = 1
    elif unit in ("W", "mJ/frame"):
        decimals = 0
    else:
        decimals = 2

    if n < 2:
        return {
            "mode": norm_mode,
            "labels": [],
            "label_tooltips": [],
            "row_runs": [],
            "row_labels": [],
            "row_tooltips": [],
            "col_runs": [],
            "col_labels": [],
            "col_tooltips": [],
            "rows": [],
            "total_pairs": 0,
            "significant_count": 0,
            "unit": unit,
            "alpha": float(alpha),
            "metric_id": resolved_mid or None,
        }

    labels = [f"R{i + 1}" for i in range(n)]
    label_tooltips: list[str] = []
    run_idx_by_id: dict[Any, int] = {}
    for i, r in enumerate(run_list):
        if r.get("id") is not None:
            run_idx_by_id[r["id"]] = i
            try:
                run_idx_by_id[int(r["id"])] = i
            except (TypeError, ValueError):
                pass
        r_title = str(r.get("title") or r.get("file_name") or f"Run {i + 1}")
        val_txt = ""
        if spec is not None:
            if spec.is_fps:
                v = (r.get("framerate_stats") or {}).get("avg_fps")
                if v is not None:
                    val_txt = format_metric_value(spec.id, v)
            elif spec.domain == "frametime":
                v = (r.get("framerate_stats") or {}).get("avg_ft_ms")
                if v is not None:
                    val_txt = format_metric_value(spec.id, v)
            elif spec.id == "pm_energy_per_frame_mj":
                v = (r.get("gpu_work_metrics") or {}).get("mj_per_frame")
                if v is not None:
                    val_txt = format_metric_value(spec.id, v)
            elif spec.id == "pm_gpu_power_w":
                v = (r.get("hw_telemetry") or {}).get("avg_gpu_power_w")
                if v is not None:
                    val_txt = format_metric_value(spec.id, v)
            elif spec.is_latency:
                v = (r.get("stats") or {}).get("geomean")
                if v is not None:
                    val_txt = format_metric_value(spec.id, v)
        tip = f"R{i + 1} · {r_title}" + (f" ({val_txt})" if val_txt else "")
        label_tooltips.append(tip)

    pair_by_coord: dict[tuple[int, int], dict[str, Any]] = {}
    for p in (pairwise_results or ()):
        if not isinstance(p, dict):
            continue
        id_a = p.get("run_a_id")
        id_b = p.get("run_b_id")
        idx_a = run_idx_by_id.get(id_a)
        idx_b = run_idx_by_id.get(id_b)
        if idx_a is None or idx_b is None or idx_a == idx_b:
            continue

        raw_d = _finite(p.get("diff") if p.get("diff") is not None else p.get("median_diff_ms"))
        if raw_d is None:
            raw_d = 0.0

        # Normalize to lower triangle (row > col) with delta = value(Row) - value(Col).
        # stats.py computes diff = value(run_b) - value(run_a).
        if idx_b > idx_a:
            row_i, col_j = idx_b, idx_a
            delta = float(raw_d)
        else:
            row_i, col_j = idx_a, idx_b
            delta = float(-raw_d)

        p_raw = _finite(p.get("p_raw"), nonneg=True)
        p_adj = _finite(p.get("p_adj"), nonneg=True)
        if p_adj is None:
            p_adj = p_raw if p_raw is not None else 1.0

        pair_by_coord[(row_i, col_j)] = {
            "delta": delta,
            "p_raw": p_raw,
            "p_adj": p_adj,
        }

    # Count unique unordered pairs once (identical across "triangle" and "full" modes)
    total_pairs = len(pair_by_coord)
    significant_count = sum(1 for e in pair_by_coord.values() if float(e["p_adj"]) < float(alpha))
    zero_eps = 0.5 * (10.0 ** (-decimals))

    def _build_cell(row_run_1b: int, col_run_1b: int) -> dict[str, Any]:
        r_idx = row_run_1b - 1
        c_idx = col_run_1b - 1
        if r_idx > c_idx:
            entry = pair_by_coord.get((r_idx, c_idx))
            sign = 1.0
        else:
            entry = pair_by_coord.get((c_idx, r_idx))
            sign = -1.0

        if entry is None:
            return {
                "kind": "cell",
                "row_run": row_run_1b,
                "col_run": col_run_1b,
                "delta": None,
                "p_adj": None,
                "p_raw": None,
                "significant": False,
                "direction": "zero",
                "polarity": "neutral",
                "formatted_delta": "—",
                "tooltip": f"R{row_run_1b} vs R{col_run_1b}: No pairwise comparison available",
            }

        delta = float(entry["delta"]) * sign
        if abs(delta) == 0.0:
            delta = 0.0
        p_adj = float(entry["p_adj"])
        p_raw = entry["p_raw"]
        is_sig = p_adj < float(alpha)

        if abs(delta) < zero_eps:
            direction = "zero"
            fmt_delta = f"0.{''.join('0' for _ in range(decimals))}" if decimals > 0 else "0"
        elif delta > 0.0:
            direction = "pos"
            fmt_delta = f"+{delta:.{decimals}f}"
        else:
            direction = "neg"
            fmt_delta = f"{delta:.{decimals}f}"

        if spec is not None:
            polarity = classify_delta(spec.id, delta)
            full_delta = format_metric_delta(spec.id, delta)
        else:
            polarity = "neutral"
            full_delta = f"{fmt_delta} {unit}".strip()

        sig_txt = f"significant, α = {alpha:g}" if is_sig else f"not significant, α = {alpha:g}"
        tip_lines = [
            f"R{row_run_1b} vs R{col_run_1b} (Row − Col)",
            f"Δ = {full_delta}",
            f"Holm p_adj = {_format_p_compact(p_adj)} ({sig_txt})",
        ]
        if p_raw is not None:
            tip_lines.append(f"Raw p = {_format_p_compact(p_raw)}")

        return {
            "kind": "cell",
            "row_run": row_run_1b,
            "col_run": col_run_1b,
            "delta": delta,
            "p_adj": p_adj,
            "p_raw": p_raw,
            "significant": is_sig,
            "direction": direction,
            "polarity": polarity,
            "formatted_delta": fmt_delta,
            "tooltip": "\n".join(tip_lines),
        }

    rows: list[list[dict[str, Any]]] = []
    if norm_mode == "triangle":
        row_runs = list(range(2, n + 1))
        col_runs = list(range(1, n))
        for rr in row_runs:
            row_cells: list[dict[str, Any]] = []
            for cc in col_runs:
                if cc < rr:
                    row_cells.append(_build_cell(rr, cc))
                elif cc == rr:
                    row_cells.append({
                        "kind": "col_header",
                        "run": cc,
                        "row_run": rr,
                        "col_run": cc,
                        "label": f"R{cc}",
                        "tooltip": label_tooltips[cc - 1],
                    })
                else:
                    row_cells.append({"kind": "empty", "row_run": rr, "col_run": cc})
            rows.append(row_cells)
    else:
        row_runs = list(range(1, n + 1))
        col_runs = list(range(1, n + 1))
        for rr in row_runs:
            row_cells = []
            for cc in col_runs:
                if rr == cc:
                    row_cells.append({"kind": "diag", "run": rr, "row_run": rr, "col_run": cc})
                else:
                    row_cells.append(_build_cell(rr, cc))
            rows.append(row_cells)

    row_labels = [f"R{r}" for r in row_runs]
    row_tooltips = [label_tooltips[r - 1] for r in row_runs]
    col_labels = [f"R{c}" for c in col_runs]
    col_tooltips = [label_tooltips[c - 1] for c in col_runs]

    return {
        "mode": norm_mode,
        "labels": labels,
        "label_tooltips": label_tooltips,
        "row_runs": row_runs,
        "row_labels": row_labels,
        "row_tooltips": row_tooltips,
        "col_runs": col_runs,
        "col_labels": col_labels,
        "col_tooltips": col_tooltips,
        "rows": rows,
        "total_pairs": total_pairs,
        "significant_count": significant_count,
        "unit": unit,
        "alpha": float(alpha),
        "metric_id": resolved_mid or None,
    }


def build_consistency_layout_state(
    run_count: int,
    active_tab: str,
    significant_pairs: int,
    *,
    has_pairwise_results: bool | None = None,
) -> dict[str, Any]:
    """Compute deterministic layout & badge state for the container-query Consistency panel.

    - ``has_pairwise`` is True only when ``run_count >= 2`` (and ``has_pairwise_results`` is
      not explicitly False), ensuring 0-run and 1-run cases never trigger a split column.
    - ``active_tab`` is normalized to ``"runs"`` or ``"pairwise"`` and forced to ``"runs"``
      whenever ``has_pairwise`` is False.
    - ``inner_classes`` includes ``"bp-has-pairwise"`` strictly when ``has_pairwise`` is True.
    """
    n_runs = max(0, int(run_count or 0))
    n_sig = max(0, int(significant_pairs or 0))
    has_pw = n_runs >= 2 and (True if has_pairwise_results is None else bool(has_pairwise_results))

    raw_tab = str(active_tab or "runs").strip().lower()
    norm_tab = "pairwise" if (has_pw and raw_tab == "pairwise") else "runs"

    if has_pw:
        pw_badge_text = f"{n_sig} sig" if n_sig > 0 else "All NS"
        pw_tab_label = f"Pairwise ({pw_badge_text})"
        split_header_label = f"PAIRWISE · {pw_badge_text.upper()}"
    else:
        pw_badge_text = ""
        pw_tab_label = "Pairwise"
        split_header_label = "PAIRWISE"

    inner_classes = "bp-consistency-inner bp-has-pairwise" if has_pw else "bp-consistency-inner"

    return {
        "has_pairwise": has_pw,
        "active_tab": norm_tab,
        "runs_tab_label": f"Runs ({n_runs})",
        "pairwise_badge_text": pw_badge_text,
        "pairwise_tab_label": pw_tab_label,
        "split_header_label": split_header_label,
        "inner_classes": inner_classes,
    }


def render_pairwise_matrix_html(matrix: dict[str, Any]) -> str:
    """Render a compact, XSS-safe HTML Mann-Whitney U matrix as a single DOM node.

    Supports both trimmed ``"triangle"`` mode (diagonal column headers sitting right
    above each column's first cell) and symmetric ``"full"`` mode, embedding
    ``data-row-run``, ``data-col-run``, and ``data-run-label`` attributes for
    zero-lag client-side L-shaped hover crosshairs.
    """
    rows = list(matrix.get("rows") or ())
    row_runs = list(matrix.get("row_runs") or ())
    row_labels = list(matrix.get("row_labels") or ())
    row_tips = list(matrix.get("row_tooltips") or ())
    col_runs = list(matrix.get("col_runs") or ())
    col_labels = list(matrix.get("col_labels") or ())
    col_tips = list(matrix.get("col_tooltips") or ())
    mode = str(matrix.get("mode") or "triangle")
    sig_cnt = int(matrix.get("significant_count") or 0)
    alpha_v = float(matrix.get("alpha") or 0.05)

    if not rows or not row_runs or not col_runs:
        return ""

    esc = lambda s: _html.escape(str(s or ""), quote=True)

    parts: list[str] = [
        f'<table class="ll-pw-table bp-pairwise-matrix" data-measure-intrinsic="1" data-matrix-mode="{esc(mode)}">'
        '<thead><tr><th class="ll-pw-row-hdr"></th>'
    ]
    if mode == "triangle":
        # Top header places R1 immediately above (R2, R1); R2..R(N-1) sit diagonally in tbody
        for j_idx, col_run in enumerate(col_runs):
            if j_idx == 0:
                tip = esc(col_tips[0] if col_tips else col_labels[0])
                parts.append(
                    f'<th class="ll-pw-hdr ll-pw-col-hdr ll-num" data-run-label="{int(col_run)}" title="{tip}">'
                    f'{esc(col_labels[0])}</th>'
                )
            else:
                parts.append('<th class="ll-pw-hdr-empty"></th>')
    else:
        for j_idx, col_run in enumerate(col_runs):
            lbl = col_labels[j_idx] if j_idx < len(col_labels) else f"R{col_run}"
            tip = esc(col_tips[j_idx] if j_idx < len(col_tips) else lbl)
            parts.append(
                f'<th class="ll-pw-hdr ll-pw-col-hdr ll-num" data-run-label="{int(col_run)}" title="{tip}">'
                f'{esc(lbl)}</th>'
            )
    parts.append("</tr></thead><tbody>")

    for i_idx, row_cells in enumerate(rows):
        row_run = int(row_runs[i_idx])
        row_lbl = row_labels[i_idx] if i_idx < len(row_labels) else f"R{row_run}"
        rtip = esc(row_tips[i_idx] if i_idx < len(row_tips) else row_lbl)
        parts.append(
            f'<tr><th class="ll-pw-row-hdr ll-num" data-run-label="{row_run}" title="{rtip}">{esc(row_lbl)}</th>'
        )
        for cell in row_cells:
            ckind = cell.get("kind")
            if ckind == "empty":
                parts.append('<td class="ll-pw-cell-empty"></td>')
            elif ckind == "col_header":
                c_run = int(cell["run"])
                c_lbl = esc(cell.get("label") or f"R{c_run}")
                c_tip = esc(cell.get("tooltip") or c_lbl)
                parts.append(
                    f'<th class="ll-pw-hdr ll-pw-diag-hdr ll-num" data-run-label="{c_run}" title="{c_tip}">'
                    f'{c_lbl}</th>'
                )
            elif ckind == "diag":
                r_r = int(cell.get("row_run") or row_run)
                c_r = int(cell.get("col_run") or row_run)
                parts.append(
                    f'<td class="ll-pw-cell-diag ll-num" data-row-run="{r_r}" data-col-run="{c_r}">·</td>'
                )
            else:
                r_r = int(cell.get("row_run") or row_run)
                c_r = int(cell.get("col_run") or 1)
                if cell.get("significant"):
                    dir_k = cell.get("direction")
                    c_cls = (
                        "ll-pw-cell ll-pw-cell-sig-pos ll-num"
                        if dir_k == "pos"
                        else (
                            "ll-pw-cell ll-pw-cell-sig-neg ll-num"
                            if dir_k == "neg"
                            else "ll-pw-cell ll-pw-cell-sig-zero ll-num"
                        )
                    )
                    c_txt = esc(cell.get("formatted_delta") or "—")
                else:
                    c_cls = "ll-pw-cell ll-pw-cell-ns ll-num"
                    c_txt = "—"
                ctip = esc(cell.get("tooltip") or "")
                parts.append(
                    f'<td class="{c_cls}" data-row-run="{r_r}" data-col-run="{c_r}" title="{ctip}">{c_txt}</td>'
                )
        parts.append("</tr>")

    mirror_cue = (
        f'<span class="ll-pw-mirror-note">· Mirrored · {sig_cnt} unique sig pair{"s" if sig_cnt != 1 else ""}</span>'
        if mode == "full"
        else ""
    )
    parts.append(
        '</tbody></table>'
        '<div class="ll-pw-legend">'
        f'<span class="ll-pw-legend-item"><span class="ll-pw-swatch ll-pw-cell-sig-pos"></span>+Δ (p &lt; {alpha_v:g})</span>'
        f'<span class="ll-pw-legend-item"><span class="ll-pw-swatch ll-pw-cell-sig-neg"></span>−Δ (p &lt; {alpha_v:g})</span>'
        '<span>— Not significant · Hover cell or run label for crosshairs</span>'
        f'{mirror_cue}'
        '</div>'
    )
    return "".join(parts)


# ---------------------------------------------------------------------------
# Project-Domain-Aware Outliner & Group View KPI Helpers
# ---------------------------------------------------------------------------

_DOMAIN_FALLBACK_ORDER: tuple[str, ...] = ("framerate", "frametime", "latency", "efficiency")


def _extract_case_domain_values(case_stats: Mapping[str, Any] | None) -> dict[str, float | None]:
    """Extract normalized domain values from a test-case summary dict (or flat test fixture)."""
    tc = case_stats if isinstance(case_stats, Mapping) else {}
    st = tc.get("stats") if isinstance(tc.get("stats"), Mapping) else {}
    tel = tc.get("telemetry_stats") if isinstance(tc.get("telemetry_stats"), Mapping) else {}
    gw = tc.get("gpu_work_metrics") if isinstance(tc.get("gpu_work_metrics"), Mapping) else {}

    avg_ft = (
        _finite(tc.get("avg_disp_ms"), positive=True)
        or _finite(tc.get("avg_ft_ms"), positive=True)
        or _finite(tc.get("avg_present_ms"), positive=True)
    )
    p99_ft = (
        _finite(tc.get("p99_disp_ms"), positive=True)
        or _finite(tc.get("p99_ft_ms"), positive=True)
        or _finite(tc.get("p99_present_ms"), positive=True)
    )

    eff_fps_tel = tel.get("effective_fps") if isinstance(tel.get("effective_fps"), Mapping) else {}
    avg_fps = (
        _finite(tc.get("avg_fps"), positive=True)
        or _finite(eff_fps_tel.get("mean"), positive=True)
        or ((1000.0 / avg_ft) if avg_ft is not None else None)
    )
    if avg_ft is None and avg_fps is not None:
        avg_ft = 1000.0 / avg_fps

    p1_low_fps = _finite(tc.get("p1_low_fps"), positive=True)
    if p1_low_fps is None and p99_ft is not None:
        p1_low_fps = 1000.0 / p99_ft
    if p99_ft is None and p1_low_fps is not None:
        p99_ft = 1000.0 / p1_low_fps

    fps_sd = _finite(tc.get("fps_stddev"), nonneg=True)
    if fps_sd is None:
        fps_sd = _finite(eff_fps_tel.get("stddev"), nonneg=True)

    lat_val = (
        _finite(st.get("geomean"), positive=True)
        or _finite(st.get("median"), positive=True)
        or _finite(tc.get("geomean"), positive=True)
        or _finite(tc.get("median"), positive=True)
        or _finite(tc.get("latency_ms"), positive=True)
    )
    lat_sd = _finite(st.get("stddev"), nonneg=True)
    if lat_sd is None:
        lat_sd = _finite(tc.get("stddev"), nonneg=True)

    avg_pwr = _finite(tc.get("avg_gpu_power_w"), positive=True)
    if avg_pwr is None:
        pwr_tel = tel.get("gpu_power_w") if isinstance(tel.get("gpu_power_w"), Mapping) else {}
        avg_pwr = _finite(pwr_tel.get("mean"), positive=True)

    mj_frame = _finite(tc.get("mj_per_frame"), positive=True)
    if mj_frame is None:
        mj_frame = _finite(gw.get("mj_per_frame"), positive=True)
    if mj_frame is None and avg_pwr is not None and avg_ft is not None:
        mj_frame = avg_pwr * avg_ft

    fps_per_w = _finite(tc.get("fps_per_watt"), positive=True)
    if fps_per_w is None and avg_fps is not None and avg_pwr is not None:
        fps_per_w = avg_fps / avg_pwr
    if fps_per_w is None and mj_frame is not None:
        fps_per_w = 1000.0 / mj_frame

    return {
        "avg_fps": avg_fps,
        "p1_low_fps": p1_low_fps,
        "fps_sd": fps_sd,
        "avg_ft_ms": avg_ft,
        "p99_ft_ms": p99_ft,
        "lat_val": lat_val,
        "lat_sd": lat_sd,
        "avg_pwr": avg_pwr,
        "fps_per_w": fps_per_w,
        "mj_per_frame": mj_frame,
    }


def _build_domain_tooltip(vals: Mapping[str, float | None], *, is_fallback: bool = False, requested: str = "") -> str:
    lines: list[str] = []
    if is_fallback and requested:
        lines.append(f"Fallback display ({requested.title()} telemetry unavailable)")
    if vals.get("avg_fps") is not None:
        fps_line = f"Framerate: {format_metric_value('pm_fps_display', vals['avg_fps'])}"
        if vals.get("p1_low_fps") is not None:
            fps_line += f" (1%L {vals['p1_low_fps']:.1f})"
        lines.append(fps_line)
    if vals.get("avg_ft_ms") is not None:
        ft_line = f"Frametime: {format_metric_value('pm_frametime_display_ms', vals['avg_ft_ms'])}"
        if vals.get("p99_ft_ms") is not None:
            ft_line += f" (P99 {vals['p99_ft_ms']:.2f} ms)"
        lines.append(ft_line)
    if vals.get("lat_val") is not None:
        lat_line = f"Latency: {format_metric_value('osltt_stock_ms', vals['lat_val'])}"
        if vals.get("lat_sd") is not None:
            lat_line += f" ±{vals['lat_sd']:.1f}"
        lines.append(lat_line)
    if vals.get("fps_per_w") is not None:
        eff_line = f"Efficiency: {format_metric_value('pm_fps_per_watt', vals['fps_per_w'])}"
        extras: list[str] = []
        if vals.get("avg_pwr") is not None:
            extras.append(f"{vals['avg_pwr']:.0f}W")
        if vals.get("mj_per_frame") is not None:
            extras.append(f"{vals['mj_per_frame']:.0f} mJ/f")
        if extras:
            eff_line += f" ({' · '.join(extras)})"
        lines.append(eff_line)
    elif vals.get("avg_pwr") is not None:
        lines.append(f"GPU Power: {vals['avg_pwr']:.0f}W")
    return "\n".join(lines)


def format_outliner_case_kpi(
    case_stats: Mapping[str, Any] | None,
    primary_domain: str | None,
) -> dict[str, Any]:
    """Format a Case's Outliner summary KPI respecting ``primary_domain`` with deterministic fallback."""
    req = normalize_project_domain(primary_domain)
    vals = _extract_case_domain_values(case_stats)

    def _fmt_domain(dom: str) -> tuple[str, str] | None:
        if dom == "framerate":
            if vals["avg_fps"] is None:
                return None
            prim = format_metric_value("pm_fps_display", vals["avg_fps"])
            if vals["p1_low_fps"] is not None:
                sec = f"1%L {vals['p1_low_fps']:.1f}"
            elif vals["fps_sd"] is not None:
                sec = f"±{vals['fps_sd']:.1f}"
            else:
                sec = ""
            return prim, sec
        if dom == "frametime":
            if vals["avg_ft_ms"] is None:
                return None
            prim = format_metric_value("pm_frametime_display_ms", vals["avg_ft_ms"])
            if vals["p99_ft_ms"] is not None:
                sec = f"P99 {vals['p99_ft_ms']:.2f} ms"
            elif vals["avg_fps"] is not None:
                sec = f"{round(vals['avg_fps'])} FPS"
            else:
                sec = ""
            return prim, sec
        if dom == "latency":
            if vals["lat_val"] is None:
                return None
            prim = format_metric_value("osltt_stock_ms", vals["lat_val"])
            if vals["lat_sd"] is not None:
                prim = f"{prim} ±{vals['lat_sd']:.1f}"
            sec = f"{round(vals['avg_fps'])} FPS" if vals["avg_fps"] is not None else ""
            return prim, sec
        if dom == "efficiency":
            if vals["fps_per_w"] is None:
                return None
            prim = format_metric_value("pm_fps_per_watt", vals["fps_per_w"])
            bits: list[str] = []
            if vals["avg_pwr"] is not None:
                bits.append(f"{vals['avg_pwr']:.0f}W")
            if vals["avg_fps"] is not None:
                bits.append(f"{round(vals['avg_fps'])} FPS")
            return prim, " · ".join(bits)
        return None

    order = (req,) + tuple(d for d in _DOMAIN_FALLBACK_ORDER if d != req)
    for dom in order:
        rendered = _fmt_domain(dom)
        if rendered is not None:
            is_fb = dom != req
            return {
                "primary": rendered[0],
                "secondary": rendered[1],
                "domain_used": dom,
                "is_fallback": is_fb,
                "tooltip": _build_domain_tooltip(vals, is_fallback=is_fb, requested=req),
            }

    return {
        "primary": "",
        "secondary": "",
        "domain_used": req,
        "is_fallback": False,
        "tooltip": "",
    }


def format_outliner_run_kpi(
    run_stats: Mapping[str, Any] | None,
    primary_domain: str | None,
) -> dict[str, Any]:
    """Format a nested Outliner Run row KPI respecting ``primary_domain`` with deterministic fallback."""
    req = normalize_project_domain(primary_domain)
    vals = _extract_case_domain_values(run_stats)

    def _fmt_run_domain(dom: str) -> str | None:
        if dom == "framerate":
            return format_metric_value("pm_fps_display", vals["avg_fps"]) if vals["avg_fps"] is not None else None
        if dom == "frametime":
            return (
                format_metric_value("pm_frametime_display_ms", vals["avg_ft_ms"])
                if vals["avg_ft_ms"] is not None
                else None
            )
        if dom == "latency":
            return f"{vals['lat_val']:.1f} ms" if vals["lat_val"] is not None else None
        if dom == "efficiency":
            return format_metric_value("pm_fps_per_watt", vals["fps_per_w"]) if vals["fps_per_w"] is not None else None
        return None

    order = (req,) + tuple(d for d in _DOMAIN_FALLBACK_ORDER if d != req)
    for dom in order:
        prim = _fmt_run_domain(dom)
        if prim is not None:
            is_fb = dom != req
            return {
                "primary": prim,
                "domain_used": dom,
                "is_fallback": is_fb,
                "tooltip": _build_domain_tooltip(vals, is_fallback=is_fb, requested=req),
            }

    return {
        "primary": "—",
        "domain_used": req,
        "is_fallback": False,
        "tooltip": "",
    }


def resolve_group_view_metric_spec(
    primary_domain: str | None,
    *,
    laft_preset: str = DEFAULT_LAFT_PRESET,
) -> dict[str, Any]:
    """Return Group View visualization & comparison-table metadata for ``primary_domain`` (including ``'laft'``)."""
    raw_dom = str(primary_domain or "").strip().lower()
    if raw_dom == "laft":
        p_key = normalize_laft_preset(laft_preset)
        p_meta = LAFT_PRESETS[p_key]
        return {
            "domain": "laft",
            "metric_id": "laft_ms",
            "label": f"LAFT ({p_meta['short']})",
            "axis_label": f"LAFT {p_meta['short']} ({LAFT_METRIC_META['unit']}) · {LAFT_METRIC_META['direction_hint']}",
            "direction_cue": LAFT_METRIC_META["direction_hint"],
            "higher_is_better": LAFT_METRIC_META["higher_is_better"],
            "primary_col": f"LAFT {p_meta['short']}",
            "secondary_col": "FT / L",
            "unit": LAFT_METRIC_META["unit"],
            "decimals": int(LAFT_METRIC_META["decimals"]),
            "delta_tol": 0.5,
            "positive_delta_is_good": False,
            "laft_preset": p_key,
            "laft_short": p_meta["short"],
        }
    dom = normalize_project_domain(primary_domain)
    if dom == "framerate":
        spec = get_metric_spec("pm_fps_display")
        return {
            "domain": "framerate",
            "metric_id": spec.id,
            "label": "Avg FPS",
            "axis_label": "Average Framerate (FPS) · higher is better",
            "direction_cue": "higher is better",
            "higher_is_better": True,
            "primary_col": "Avg FPS",
            "secondary_col": "1% Low",
            "unit": spec.unit,
            "decimals": spec.decimals,
            "delta_tol": 1.0,
            "positive_delta_is_good": True,
        }
    if dom == "frametime":
        spec = get_metric_spec("pm_frametime_display_ms")
        return {
            "domain": "frametime",
            "metric_id": spec.id,
            "label": "Frametime",
            "axis_label": "Average Frametime (ms) · lower is better",
            "direction_cue": "lower is better",
            "higher_is_better": False,
            "primary_col": "Avg ms",
            "secondary_col": "P99",
            "unit": spec.unit,
            "decimals": spec.decimals,
            "delta_tol": 0.25,
            "positive_delta_is_good": False,
        }
    if dom == "efficiency":
        spec = get_metric_spec("pm_fps_per_watt")
        return {
            "domain": "efficiency",
            "metric_id": spec.id,
            "label": "Efficiency",
            "axis_label": "Efficiency (FPS/W) · higher is better",
            "direction_cue": "higher is better",
            "higher_is_better": True,
            "primary_col": "FPS/W",
            "secondary_col": "Avg W",
            "unit": spec.unit,
            "decimals": spec.decimals,
            "delta_tol": 0.02,
            "positive_delta_is_good": True,
        }
    # Default: latency
    spec = get_metric_spec("osltt_stock_ms")
    return {
        "domain": "latency",
        "metric_id": spec.id,
        "label": "Latency",
        "axis_label": "Latency (ms) · lower is better",
        "direction_cue": "lower is better",
        "higher_is_better": False,
        "primary_col": "Geomean",
        "secondary_col": "SD",
        "unit": spec.unit,
        "decimals": spec.decimals,
        "delta_tol": 0.5,
        "positive_delta_is_good": False,
    }


def extract_case_group_metric(
    case_dict: Mapping[str, Any] | None,
    domain: str | None,
    *,
    laft_preset: str = DEFAULT_LAFT_PRESET,
) -> dict[str, Any]:
    """Extract primary value, spread, range endpoints, and secondary column text for Group View."""
    raw_dom = str(domain or "").strip().lower()
    tc = case_dict if isinstance(case_dict, Mapping) else {}
    if raw_dom == "laft":
        laft = extract_case_laft(tc, preset=laft_preset)
        if laft is None:
            return {"value": None, "secondary_text": "—", "laft": None, "latency_source": None}
        v = float(laft["laft_ms"])
        return {
            "value": v,
            "median": v,
            "min": v,
            "max": v,
            "p5": v,
            "p95": v,
            "sd": 0.0,
            "secondary_text": f"{laft['ft_eff_ms']:.1f} / {laft['l_eff_ms']:.1f}",
            "laft": laft,
            "latency_source": laft["latency_source"],
        }

    dom = normalize_project_domain(domain)
    vals = _extract_case_domain_values(tc)
    tel = tc.get("telemetry_stats") if isinstance(tc.get("telemetry_stats"), Mapping) else {}
    st = tc.get("stats") if isinstance(tc.get("stats"), Mapping) else {}

    def _dist_from_tel(tel_key: str, primary_v: float) -> dict[str, float]:
        t = tel.get(tel_key) if isinstance(tel.get(tel_key), Mapping) else {}
        med = _finite(t.get("median"), positive=True) or primary_v
        v_min = _finite(t.get("min"), positive=True) or primary_v
        v_max = _finite(t.get("max"), positive=True) or primary_v
        p5 = _finite(t.get("p5"), positive=True) or v_min
        p95 = _finite(t.get("p95"), positive=True) or v_max
        sd = _finite(t.get("stddev"), nonneg=True) or 0.0
        return {
            "value": primary_v,
            "median": med,
            "min": min(v_min, primary_v),
            "max": max(v_max, primary_v),
            "p5": p5,
            "p95": p95,
            "sd": sd,
        }

    if dom == "framerate":
        v = vals["avg_fps"]
        if v is None:
            return {"value": None, "secondary_text": "—"}
        d = _dist_from_tel("effective_fps", v)
        d["secondary_text"] = f"{vals['p1_low_fps']:.1f}" if vals["p1_low_fps"] is not None else "—"
        return d

    if dom == "frametime":
        v = vals["avg_ft_ms"]
        if v is None:
            return {"value": None, "secondary_text": "—"}
        # Derive per-run frametime spread from run_summaries if available
        r_fts = [
            _finite(rs.get("avg_ft_ms"), positive=True)
            for rs in (tc.get("run_summaries") or ())
            if isinstance(rs, Mapping)
        ]
        ft_nums = [x for x in r_fts if x is not None]
        if len(ft_nums) >= 2:
            ft_nums.sort()
            mean_ft = sum(ft_nums) / len(ft_nums)
            var_ft = sum((x - mean_ft) ** 2 for x in ft_nums) / max(1, len(ft_nums) - 1)
            sd_ft = math.sqrt(var_ft)
            v_min, v_max = ft_nums[0], ft_nums[-1]
            med_ft = ft_nums[len(ft_nums) // 2]
        else:
            sd_ft = 0.0
            v_min = v_max = med_ft = v
        p99 = vals["p99_ft_ms"]
        return {
            "value": v,
            "median": med_ft,
            "min": min(v_min, v),
            "max": max(v_max, p99 if p99 is not None else v),
            "p5": v_min,
            "p95": p99 if p99 is not None else v_max,
            "sd": sd_ft,
            "secondary_text": f"{p99:.2f} ms" if p99 is not None else "—",
        }

    if dom == "efficiency":
        v = vals["fps_per_w"]
        if v is None:
            return {"value": None, "secondary_text": "—"}
        d = _dist_from_tel("fps_per_watt", v)
        d["secondary_text"] = f"{vals['avg_pwr']:.0f}W" if vals["avg_pwr"] is not None else "—"
        return d

    # Latency
    v = vals["lat_val"]
    if v is None:
        return {"value": None, "secondary_text": "—"}
    med = _finite(st.get("median"), positive=True) or v
    v_min = _finite(st.get("min"), positive=True) or v
    v_max = _finite(st.get("max"), positive=True) or v
    p5 = _finite(st.get("p5"), positive=True) or v_min
    p95 = _finite(st.get("p95"), positive=True) or v_max
    sd = _finite(st.get("stddev"), nonneg=True) or 0.0
    return {
        "value": v,
        "median": med,
        "min": v_min,
        "max": v_max,
        "p5": p5,
        "p95": p95,
        "sd": sd,
        "secondary_text": f"±{sd:.2f}" if vals["lat_sd"] is not None else "—",
    }


# ---------------------------------------------------------------------------
# Canonical Warning Registry & Presentation-Only Suppression Filter
# ---------------------------------------------------------------------------

WARNING_TIERS: tuple[dict[str, str], ...] = (
    {
        "key": "protocol_confounds",
        "label": "Protocol & Confounds",
        "hint": "Experimental setup & session advisories",
    },
    {
        "key": "data_integrity",
        "label": "Data Integrity",
        "hint": "Recommended to keep visible",
    },
)

WARNING_REGISTRY: tuple[dict[str, str], ...] = (
    # Tier 1: Protocol & Confounds
    {
        "code": "same_session",
        "tier": "protocol_confounds",
        "label": "Same Session / Shared PID",
        "description": "Runs captured within the same game launch without restarting between runs or cases.",
        "icon": "warning_amber",
    },
    {
        "code": "mixed_locations",
        "tier": "protocol_confounds",
        "label": "Mixed Locations / Context",
        "description": "Runs inside one case were captured across multiple in-game locations (e.g., Star Citizen zones).",
        "icon": "public",
    },
    {
        "code": "sc_confounds",
        "tier": "protocol_confounds",
        "label": "Server / Network Confounds",
        "description": "Mixed Star Citizen shards, low or diverging server tickrate (sFPS), packet loss, or pause menu open.",
        "icon": "dns",
    },
    {
        "code": "env_confounds",
        "tier": "protocol_confounds",
        "label": "Host Environment Drift",
        "description": "Mixed GPU drivers, OS build drift, or active display resolution/refresh mismatch across runs.",
        "icon": "computer",
    },
    {
        "code": "bimodal",
        "tier": "protocol_confounds",
        "label": "Bimodal / Distribution Pattern",
        "description": "Time-series pattern advisories (Bimodal, Phase Drift, Spikes, Regime Shift) in Case View.",
        "icon": "compare_arrows",
    },
    {
        "code": "metric_outlier",
        "tier": "protocol_confounds",
        "label": "Metric Outlier (Advisory)",
        "description": "Tier 2 performance-only outlier indicator where all observed hardware/location context matches.",
        "icon": "query_stats",
    },
    # Tier 2: Data Integrity
    {
        "code": "hw_mismatch",
        "tier": "data_integrity",
        "label": "Hardware Tuning Mismatch",
        "description": "Live SMBIOS/HWiNFO hardware snapshot disagrees with a case's linked Component Profiles.",
        "icon": "memory",
    },
    {
        "code": "misplaced_run",
        "tier": "data_integrity",
        "label": "Potentially Misplaced Run",
        "description": "Tier 1 hardware, app, location, or Frame Gen ratio contradicts current case and matches another.",
        "icon": "swap_horiz",
    },
    {
        "code": "sensor_anomalies",
        "tier": "data_integrity",
        "label": "Capture / Sensor Anomalies",
        "description": "Hard anomaly / soft tail flags from pooled case fences or photodiode waveform faults.",
        "icon": "flag",
    },
    {
        "code": "pso_stalls",
        "tier": "data_integrity",
        "label": "PSO Shader Stalls",
        "description": "Frame-correlated shader PSO compilation hitches exceeding live frame budget.",
        "icon": "bolt",
    },
)

WARNING_REGISTRY_BY_CODE: dict[str, dict[str, str]] = {w["code"]: w for w in WARNING_REGISTRY}


def map_confound_kind_to_warning_code(kind: str | None, group: str = "") -> str:
    """Map an existing confound warning ``kind`` (SC / Env / Session) to a canonical ``WARNING_REGISTRY`` code."""
    k = str(kind or "").strip().lower()
    g = str(group or "").strip().lower()
    if k in ("same_session", "shared_launch", "same_case_duplicate", "cross_case_duplicate") or g == "session":
        return "same_session"
    if k == "location_mismatch":
        return "mixed_locations"
    if k in ("mixed_shards", "server_fps_divergence", "low_server_fps", "menu_open", "sc_sfps", "sc_loss", "sc_menu"):
        return "sc_confounds"
    if k in ("mixed_gpu_drivers", "os_build_drift", "refresh_rate_mismatch", "resolution_mismatch") or g == "environment":
        return "env_confounds"
    if g == "star citizen":
        return "sc_confounds"
    return k or "sc_confounds"


def filter_warnings_for_view(
    warnings: Sequence[Mapping[str, Any]],
    suppressed_codes: set[str] | frozenset[str] | Sequence[str] | None,
) -> dict[str, Any]:
    """Filter warning objects for presentation without mutating inputs.

    Returns ``{"visible": [...], "hidden": [...], "hidden_counts_by_code": {code: int}}``.
    """
    sup = {str(c).strip() for c in (suppressed_codes or ()) if str(c).strip()}
    visible: list[dict[str, Any]] = []
    hidden: list[dict[str, Any]] = []
    hidden_counts: dict[str, int] = {}

    for item in warnings or ():
        if not isinstance(item, Mapping):
            continue
        code = str(item.get("code") or "").strip()
        if code and code in sup:
            hidden.append(item)  # type: ignore[arg-type]
            hidden_counts[code] = hidden_counts.get(code, 0) + 1
        else:
            visible.append(item)  # type: ignore[arg-type]

    return {
        "visible": visible,
        "hidden": hidden,
        "hidden_counts_by_code": hidden_counts,
    }


def count_project_active_warnings(
    cases: Sequence[Mapping[str, Any]],
    *,
    armed_tuning_verification: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Count active warning occurrences per canonical warning code across a project (ignores suppressions)."""
    counts: dict[str, int] = {w["code"]: 0 for w in WARNING_REGISTRY}
    for tc in cases or ():
        if not isinstance(tc, Mapping):
            continue
        c_sw = tc.get("session_warning")
        if isinstance(c_sw, Mapping) and int(c_sw.get("same_case_duplicate_run_count") or 0) > 0:
            counts["same_session"] += int(c_sw.get("same_case_duplicate_run_count") or 1)
        else:
            for rs in tc.get("run_summaries") or ():
                r_sw = rs.get("session_warning") if isinstance(rs, Mapping) else None
                if isinstance(r_sw, Mapping) and (r_sw.get("same_case_duplicate") or r_sw.get("cross_case_duplicate")):
                    counts["same_session"] += 1

        c_sc = tc.get("sc_telemetry_summary")
        if isinstance(c_sc, Mapping):
            for w in c_sc.get("warnings") or ():
                code = map_confound_kind_to_warning_code(w.get("kind") if isinstance(w, Mapping) else "", "star citizen")
                if code in counts:
                    counts[code] += 1

        c_env = tc.get("env_confounds")
        if isinstance(c_env, Mapping) and c_env.get("has_warnings"):
            counts["env_confounds"] += len(c_env.get("warnings") or ())

        pat = tc.get("pattern")
        if isinstance(pat, Mapping) and str(pat.get("code") or "") in ("bimodal", "sawtooth_drift", "spikes", "regime_shift"):
            counts["bimodal"] += 1

        for rs in tc.get("run_summaries") or ():
            if not isinstance(rs, Mapping):
                continue
            if int(rs.get("outlier_count") or 0) > 0:
                counts["sensor_anomalies"] += 1
            pso_s = rs.get("pso_summary")
            if isinstance(pso_s, Mapping) and str(pso_s.get("severity") or "") == "stall":
                counts["pso_stalls"] += 1
            mis = rs.get("misplaced")
            if isinstance(mis, Mapping):
                sev = str(mis.get("severity") or "")
                if sev == "misplaced_likely":
                    counts["misplaced_run"] += 1
                elif sev == "metric_outlier":
                    counts["metric_outlier"] += 1

    if isinstance(armed_tuning_verification, Mapping) and str(armed_tuning_verification.get("status") or "") == "mismatch":
        counts["hw_mismatch"] += 1

    return counts


# ---------------------------------------------------------------------------
# Run Note / Comment Preview Formatting
# ---------------------------------------------------------------------------

def format_run_note_preview(note: str | None) -> dict[str, Any]:
    """Normalize a run note for Outliner line-clamp display, tooltips, and overflow menu labels."""
    if note is None:
        cleaned = ""
    else:
        cleaned = str(note).replace("\r\n", "\n").replace("\r", "\n").strip()

    if not cleaned:
        return {
            "has_note": False,
            "inline_text": "",
            "tooltip": "",
            "menu_label": "Add Note",
        }

    # Collapse consecutive blank lines for compact 2-line Outliner clamping while keeping full text in tooltip
    lines = [ln.strip() for ln in cleaned.split("\n")]
    compact_lines = [ln for ln in lines if ln]
    inline_text = "\n".join(compact_lines) if compact_lines else cleaned

    return {
        "has_note": True,
        "inline_text": inline_text,
        "tooltip": cleaned,
        "menu_label": "Edit Note",
    }


# ---------------------------------------------------------------------------
# Multi-Level Outliner Hierarchy & Depth-Aware Width Helpers
# ---------------------------------------------------------------------------

OUTLINER_GROUP_DIMENSIONS: tuple[str, ...] = (
    "hw_config",
    "app_cap",
    "preset",
    "sync",
    "scene",
    "hw_profile",
    "tech",
)

SUPPORTED_DIMENSIONS: tuple[str, ...] = OUTLINER_GROUP_DIMENSIONS

OUTLINER_DIMENSION_LABELS: dict[str, str] = {
    "hw_config": "HW Config",
    "app_cap": "App · Cap",
    "preset": "App Preset",
    "sync": "Sync (V-Sync / VRR)",
    "scene": "Scene",
    "hw_profile": "HW Profile",
    "tech": "Tech",
}

DEFAULT_AUTO_LEVELS: tuple[str, ...] = (
    "hw_config",
    "app_cap",
    "preset",
    "scene",
    "hw_profile",
)

_HW_PROFILE_DOMAIN_ORDER: tuple[str, ...] = ("motherboard", "ram", "cpu", "gpu")
_HW_PROFILE_DOMAIN_PREFIX: dict[str, str] = {
    "motherboard": "MB",
    "ram": "RAM",
    "cpu": "CPU",
    "gpu": "GPU",
}


def normalize_outliner_grouping(
    mode: str | None = "auto",
    custom_levels: Sequence[str] | None = None,
    smart_collapse: bool = True,
) -> dict[str, Any]:
    """Normalize Outliner grouping configuration into canonical ``auto`` / ``custom`` settings."""
    norm_mode = str(mode or "auto").strip().lower()
    if norm_mode not in ("auto", "custom"):
        norm_mode = "auto"

    valid_set = set(OUTLINER_GROUP_DIMENSIONS)
    clean_custom: list[str] = []
    for lv in (custom_levels or ()):
        tok = str(lv or "").strip().lower()
        if tok in valid_set and tok not in clean_custom:
            clean_custom.append(tok)
    if not clean_custom:
        clean_custom = ["app_cap"]

    eff_collapse = True if norm_mode == "auto" else bool(smart_collapse)
    active_levels = list(DEFAULT_AUTO_LEVELS) if norm_mode == "auto" else list(clean_custom)
    summary_label = (
        "Auto"
        if norm_mode == "auto"
        else " › ".join(OUTLINER_DIMENSION_LABELS[lv] for lv in active_levels)
    )
    return {
        "mode": norm_mode,
        "custom_levels": clean_custom,
        "smart_collapse": eff_collapse,
        "active_levels": active_levels,
        "summary_label": summary_label,
    }


def _format_cap_pure(cap: Any, provider: Any) -> str:
    """Format framerate cap with 3-state semantics: None='' (Unspecified), 0='Uncapped', >0='Cap N'."""
    if cap in (None, ""):
        return ""
    try:
        cap_f = float(cap)
        if cap_f <= 0.0:
            return "Uncapped"
        cap_s = f"{int(cap_f)}" if cap_f.is_integer() else f"{cap_f:g}"
    except (TypeError, ValueError):
        cap_s = str(cap).strip()
        if not cap_s or cap_s == "0":
            return "Uncapped" if cap_s == "0" else ""
    prov = str(provider or "").strip()
    return f"Cap {cap_s} ({prov})" if prov else f"Cap {cap_s}"


def _extract_case_hw_config(
    tc: Mapping[str, Any],
    ref_data: Mapping[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Return ``(key, short_label, tooltip)`` for a case's physical Hardware Configuration."""
    explicit_lbl = str(tc.get("hw_config_label") or "").strip()
    explicit_key = str(tc.get("hw_config_key") or "").strip()

    cpu = str(tc.get("system_cpu") or tc.get("cpu") or "").strip()
    gpu = str(tc.get("system_gpu") or tc.get("gpu") or "").strip()
    disp = str(tc.get("display_model") or "").strip()
    os_type = str(tc.get("os_type") or "").strip()
    os_ver = str(tc.get("os_version") or "").strip()
    os_lbl = " ".join(p for p in (os_type, os_ver) if p).strip()

    sp_id = tc.get("system_profile_id")
    if (not cpu or not gpu) and sp_id not in (None, "") and isinstance(ref_data, Mapping):
        for sp in (ref_data.get("systems") or ref_data.get("system_profiles") or ()):
            if isinstance(sp, Mapping) and str(sp.get("id")) == str(sp_id):
                cpu = cpu or str(sp.get("cpu") or "").strip()
                gpu = gpu or str(sp.get("gpu") or "").strip()
                break
    os_id = tc.get("operating_system_id")
    if not os_lbl and os_id not in (None, "") and isinstance(ref_data, Mapping):
        for os_r in (ref_data.get("operating_systems") or ()):
            if isinstance(os_r, Mapping) and str(os_r.get("id")) == str(os_id):
                os_lbl = " ".join(
                    p for p in (str(os_r.get("type") or "").strip(), str(os_r.get("version") or "").strip()) if p
                ).strip()
                break

    if explicit_lbl:
        short_lbl = explicit_lbl
    else:
        rig_bits = [b for b in (cpu, gpu) if b]
        if rig_bits:
            short_lbl = " · ".join(rig_bits)
        elif disp:
            short_lbl = disp
        elif sp_id not in (None, ""):
            short_lbl = f"System #{sp_id}"
        else:
            short_lbl = "Default System"

    tip_bits = [b for b in (short_lbl, disp if disp and disp not in short_lbl else "", os_lbl) if b]
    tooltip = " · ".join(tip_bits) if tip_bits else short_lbl

    if explicit_key:
        key = explicit_key.lower()
    elif cpu or gpu or disp or os_lbl:
        key = "|".join(
            [
                cpu.lower(),
                gpu.lower(),
                disp.lower(),
                os_lbl.lower(),
            ]
        )
    elif sp_id not in (None, ""):
        key = f"sp:{sp_id}|disp:{tc.get('display_id') or ''}|os:{os_id or ''}"
    else:
        key = "__default_hw__"

    return key, short_lbl, tooltip


def _extract_case_preset_name(tc: Mapping[str, Any]) -> str:
    return str(tc.get("app_preset_name") or tc.get("preset_name") or "").strip()


def _extract_case_base_app(tc: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(app_identity_key, base_app_name)`` strictly excluding preset."""
    app_title = str(tc.get("app_title") or "").strip()
    preset = _extract_case_preset_name(tc)
    tested_app = str(tc.get("tested_app") or tc.get("application") or "").strip()
    if app_title:
        base_name = app_title
    elif tested_app:
        if preset and tested_app.endswith(f" ({preset})"):
            base_name = tested_app[: -(len(preset) + 3)].strip() or tested_app
        else:
            base_name = tested_app
    else:
        base_name = "Unknown App"

    app_id = tc.get("application_id")
    if app_id not in (None, ""):
        try:
            id_key = f"id:{int(app_id)}"
        except (TypeError, ValueError):
            id_key = base_name.lower()
    else:
        id_key = base_name.lower()
    return id_key, base_name


def _format_app_cap_label(
    base_app: str,
    cap_str: str,
    disp_tail: str,
    *,
    inline_preset: str | None = None,
) -> str:
    app_part = f"{base_app} ({inline_preset})" if inline_preset else base_app
    return " · ".join(p for p in (app_part, cap_str, disp_tail) if p)


def _extract_case_app_cap(tc: Mapping[str, Any]) -> tuple[str, str, str, dict[str, str]]:
    """Extract decoupled ``app_cap`` grouping key (excluding preset and V-Sync) and label parts."""
    app_id_key, base_app = _extract_case_base_app(tc)
    cap_raw = tc.get("tested_framerate_cap")
    cap_prov = tc.get("tested_framerate_cap_provider")
    cap_str = _format_cap_pure(cap_raw, cap_prov)
    if cap_raw in (None, ""):
        cap_key = "unspecified"
    elif cap_str == "Uncapped":
        cap_key = "uncapped"
    else:
        try:
            cap_num_s = f"{int(float(cap_raw))}" if float(cap_raw).is_integer() else f"{float(cap_raw):g}"
        except (TypeError, ValueError):
            cap_num_s = str(cap_raw).strip().lower()
        prov_k = str(cap_prov or "").strip().lower()
        cap_key = f"cap_{cap_num_s}_{prov_k}" if prov_k else f"cap_{cap_num_s}"
    raw_hz = tc.get("tested_refresh_rate_hz")
    hz_str = ""
    if raw_hz not in (None, ""):
        try:
            hz_str = f"{float(raw_hz):g}Hz"
        except (TypeError, ValueError):
            hz_str = str(raw_hz).strip()
    vrr_raw = tc.get("tested_vrr_condition")
    vrr_str = "" if vrr_raw is None else ("VRR ON" if bool(vrr_raw) else "VRR OFF")

    disp_tail = " ".join(p for p in (hz_str, vrr_str) if p).strip()
    label = _format_app_cap_label(base_app, cap_str, disp_tail)
    key = f"{app_id_key}|{cap_key}|{hz_str.lower()}|{vrr_str.lower()}"
    parts = {
        "base_app": base_app,
        "cap_str": cap_str,
        "hz_str": hz_str,
        "vrr_str": vrr_str,
        "disp_tail": disp_tail,
    }
    return key, label, label, parts


def _extract_case_preset(tc: Mapping[str, Any]) -> tuple[str, str, str]:
    p_name = _extract_case_preset_name(tc)
    if not p_name:
        return "__no_preset__", "Default / No Preset", "No application preset assigned"
    return p_name.lower(), p_name, p_name


def _extract_case_sync(
    tc: Mapping[str, Any],
    *,
    include_vrr: bool = False,
) -> tuple[str, str, str]:
    vs_lbl = format_vsync_label(tc.get("tested_v_sync_condition"), tc.get("tested_v_sync_provider"))
    vrr_raw = tc.get("tested_vrr_condition")
    vrr_lbl = "" if vrr_raw is None else ("VRR ON" if bool(vrr_raw) else "VRR OFF")

    bits: list[str] = []
    if vs_lbl:
        bits.append(vs_lbl)
    if include_vrr and vrr_lbl:
        bits.append(vrr_lbl)
    if not bits:
        return "__unspecified_sync__", "Sync Unspecified", "No V-Sync/VRR condition set"
    lbl = " · ".join(bits)
    tip = " · ".join(p for p in (vs_lbl, vrr_lbl) if p) or lbl
    return lbl.lower(), lbl, tip


def _case_effective_settings_dict(tc: Mapping[str, Any]) -> dict[str, Any]:
    pre = tc.get("effective_settings")
    if isinstance(pre, Mapping):
        return dict(pre)
    base_src = tc.get("app_settings_json")
    if base_src is None:
        base_src = tc.get("preset_settings_json")
    if base_src is None:
        base_src = tc.get("preset_settings")
    if base_src is None:
        base_src = tc.get("app_settings")
    ov_src = tc.get("setting_overrides_json")
    if ov_src is None:
        ov_src = tc.get("setting_overrides")
    return resolve_effective_settings(base_src, ov_src)


def _case_setting_overrides_dict(tc: Mapping[str, Any]) -> dict[str, Any]:
    ov_src = tc.get("setting_overrides_json")
    if ov_src is None:
        ov_src = tc.get("setting_overrides")
    return parse_json_dict(ov_src)


def _extract_case_scene(tc: Mapping[str, Any]) -> tuple[str, str, str]:
    sc_name = str(tc.get("scene_name") or "").strip()
    if not sc_name:
        return "__unassigned_scene__", "Unassigned Scene", "No scene assigned"
    lp = str(tc.get("scene_load_profile") or "").strip()
    tip = f"{sc_name} ({lp})" if lp else sc_name
    return sc_name.lower(), sc_name, tip


def _extract_case_hw_profile_domains(tc: Mapping[str, Any]) -> dict[str, str]:
    """Extract normalized 4-domain Data Vault tuning labels (``motherboard``, ``ram``, ``cpu``, ``gpu``)."""
    resolved = tc.get("resolved_profiles") if isinstance(tc.get("resolved_profiles"), Mapping) else None
    badges = tc.get("component_profile_badges") if isinstance(tc.get("component_profile_badges"), Mapping) else None

    if resolved is None and badges is None and isinstance(tc.get("component_profiles"), Mapping) and tc["component_profiles"]:
        try:
            from capture.hw_snapshot import resolve_effective_profiles

            resolved = resolve_effective_profiles(tc["component_profiles"])
        except Exception:
            resolved = None

    dom_badges = (
        resolved.get("domain_badges")
        if isinstance(resolved, Mapping) and isinstance(resolved.get("domain_badges"), Mapping)
        else (badges or {})
    )
    comp_profs = tc.get("component_profiles") if isinstance(tc.get("component_profiles"), Mapping) else {}

    out: dict[str, str] = {}
    for dom in _HW_PROFILE_DOMAIN_ORDER:
        val = str(dom_badges.get(dom) or "").strip()
        if not val and isinstance(comp_profs.get(dom), Mapping):
            val = str(comp_profs[dom].get("name") or "").strip()
        out[dom] = val
    return out


def _extract_case_hw_profile_key(tc: Mapping[str, Any]) -> tuple[str, dict[str, str]]:
    doms = _extract_case_hw_profile_domains(tc)
    if not any(doms.values()):
        return "__default_profile__", doms
    key = "|".join(f"{d}={doms[d].lower()}" for d in _HW_PROFILE_DOMAIN_ORDER)
    return key, doms


def is_empty_pipeline_case(tc: Mapping[str, Any]) -> bool:
    """Return True iff ``tc`` has no active rendering/latency pipeline tech enabled.

    Strictly evaluates canonical pipeline tech fields and ignores hardware tuning
    profiles, scenes, settings presets, and display/rig metadata.
    """
    if not isinstance(tc, Mapping):
        return True

    stack = tc.get("tech_stack")
    if isinstance(stack, Sequence) and not isinstance(stack, (str, bytes)):
        if any(isinstance(st, Mapping) and bool(st) for st in stack):
            return False

    cfg_ids = tc.get("tech_config_ids")
    if isinstance(cfg_ids, Sequence) and not isinstance(cfg_ids, (str, bytes)):
        if len(cfg_ids) > 0:
            return False

    if str(tc.get("tech_stack_key") or "").strip():
        return False

    if bool(tc.get("has_frame_gen")):
        return False

    for field_name in (
        "fg_technology",
        "tested_latency_reduction_tech",
        "reconstruction_technology",
        "upscaling_technology",
        "denoiser_technology",
    ):
        val = str(tc.get(field_name) or "").strip()
        if val and val.upper() not in ("NONE", "OFF"):
            return False

    for shorthand_name in ("tested_frame_generation_tech", "tech_label"):
        val = str(tc.get(shorthand_name) or "").strip()
        if val and val.upper() not in ("NONE", "OFF", "BASELINE", "PURE BASELINE", "NO PIPELINE TECH"):
            return False

    return True


def resolve_group_baseline(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Resolve the comparison baseline for a group of test cases without fabricating false references.

    Resolution priority:
      1. **Explicit (``source="explicit"``):** Any case with ``bool(c.get("is_baseline"))``.
         If multiple exist (e.g. parent group spanning sub-groups), picks the earliest by ID
         and reports all explicit IDs in ``all_explicit_ids``.
      2. **Self-Evident Auto (``source="auto"``):** Zero explicit baselines, ``len(cases) >= 2``,
         and **exactly 1** case with an empty pipeline tech stack.
      3. **Unset (``source="none"``):** Otherwise leaves baseline unset with a clear ``reason``.
    """
    case_list = [c for c in (cases or ()) if isinstance(c, Mapping)]
    explicit_cases = [c for c in case_list if bool(c.get("is_baseline"))]
    if explicit_cases:
        explicit_sorted = sorted(
            explicit_cases,
            key=lambda c: int(c["id"]) if c.get("id") is not None else 0,
        )
        all_explicit_ids = [int(c["id"]) for c in explicit_sorted if c.get("id") is not None]
        chosen_id = all_explicit_ids[0] if all_explicit_ids else None
        return {
            "baseline_case_id": chosen_id,
            "source": "explicit",
            "all_explicit_ids": all_explicit_ids,
            "reason": "multiple_explicit" if len(all_explicit_ids) > 1 else "explicit",
        }

    if len(case_list) < 2:
        return {
            "baseline_case_id": None,
            "source": "none",
            "all_explicit_ids": [],
            "reason": "single_case",
        }

    empty_cases = [c for c in case_list if is_empty_pipeline_case(c)]
    if len(empty_cases) == 1:
        cid = int(empty_cases[0]["id"]) if empty_cases[0].get("id") is not None else None
        return {
            "baseline_case_id": cid,
            "source": "auto",
            "all_explicit_ids": [],
            "reason": "sole_empty_pipeline",
        }
    if len(empty_cases) >= 2:
        return {
            "baseline_case_id": None,
            "source": "none",
            "all_explicit_ids": [],
            "reason": "ambiguous_empty_pipelines",
        }
    return {
        "baseline_case_id": None,
        "source": "none",
        "all_explicit_ids": [],
        "reason": "no_empty_pipeline",
    }


def compute_varying_hw_profile_pills(
    cases: Sequence[Mapping[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    """Compute per-case varying 4-domain Data Vault pills (``MB``, ``RAM``, ``CPU``, ``GPU``)
    across sibling cases whenever their hardware profiles differ without being hoisted.
    """
    case_list = [c for c in (cases or ()) if isinstance(c, Mapping) and c.get("id") is not None]
    if len(case_list) < 2:
        return {}

    key_by_cid: dict[int, str] = {}
    doms_by_key: dict[str, dict[str, str]] = {}
    for tc in case_list:
        cid = int(tc["id"])
        bkey, doms = _extract_case_hw_profile_key(tc)
        key_by_cid[cid] = bkey
        if bkey not in doms_by_key:
            doms_by_key[bkey] = doms

    if len(doms_by_key) < 2:
        return {}

    diffed = _format_hw_profile_sibling_labels(doms_by_key)
    out: dict[int, list[dict[str, Any]]] = {}
    for cid, bkey in key_by_cid.items():
        d_info = diffed[bkey]
        full_tip = str(d_info.get("tooltip") or "")
        out[cid] = [
            {
                **p,
                "tooltip": full_tip,
            }
            for p in (d_info.get("pills") or ())
        ]
    return out


def format_case_short_label(
    tc: Mapping[str, Any],
    *,
    varying_hw_pills: Sequence[Mapping[str, Any]] | None = None,
    card_pills: Sequence[Mapping[str, Any]] | None = None,
    include_app: bool = False,
) -> str:
    """Format a clean human-readable label for a test case without synthesizing ``Baseline``."""
    parts: list[str] = []
    if include_app:
        _app_k, base_app = _extract_case_base_app(tc)
        if base_app and base_app != "Unknown App":
            parts.append(base_app)

    if card_pills is not None:
        pill_texts = [
            str(p.get("text") or "").strip()
            for p in card_pills
            if str(p.get("text") or "").strip()
        ]
        if pill_texts:
            parts.extend(pill_texts)
            return " · ".join(parts)

    if not is_empty_pipeline_case(tc):
        _k, tech_lbl, _tip = _extract_case_tech(tc)
        if tech_lbl and tech_lbl.lower() not in ("no pipeline tech", "baseline"):
            parts.append(tech_lbl)

    if varying_hw_pills:
        hw_txt = " · ".join(str(p.get("text") or "").strip() for p in varying_hw_pills if str(p.get("text") or "").strip())
        if hw_txt:
            parts.append(hw_txt)
    elif not parts:
        for fallback_key in ("component_profiles_summary", "scene_name", "app_preset_name", "gpu_driver_version"):
            fb = str(tc.get(fallback_key) or "").strip()
            if fb:
                parts.append(fb)
                break

    return " · ".join(parts)


_HW_PROFILE_TONES: dict[str, str] = {
    "motherboard": "ll-tag-neutral",
    "ram": "ll-tag-qt1",
    "cpu": "ll-tag-qt2",
    "gpu": "ll-tag-qt0",
    "default": "ll-tag-neutral",
}


def _make_pill(
    text: str,
    category: str,
    tone: str,
    *,
    css_class: str | None = None,
    css_style: str | None = None,
    tooltip: str | None = None,
    slot: str | None = None,
    bg: str | None = None,
    border: str | None = None,
    fg: str | None = None,
) -> dict[str, Any]:
    if bg is None or border is None or fg is None:
        tone_palette = OVERLAY_TAG_TONES_DARK.get(tone, OVERLAY_TAG_TONES_DARK["ll-tag-neutral"])
        bg = bg or css_color_to_hex(tone_palette["bg"])
        border = border or css_color_to_hex(tone_palette["border"])
        fg = fg or css_color_to_hex(tone_palette["fg"])
    out: dict[str, Any] = {
        "text": text,
        "category": category,
        "tone": tone,
        "css_class": css_class or (f"ll-tag {tone}" if tone else "ll-tag"),
        "css_style": css_style,
        "tooltip": tooltip,
        "bg": bg,
        "border": border,
        "fg": fg,
    }
    if slot:
        out["slot"] = slot
    return out


def _extract_case_pipeline_slot_pills(
    tc: Mapping[str, Any],
    *,
    invariants: Mapping[str, Any] | None = None,
    dark_mode: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Extract per-slot pipeline pills (``upscaling``, ``denoiser``, ``frame_gen``, ``latency``)."""
    tc_dict = dict(tc)
    inv_dict = dict(invariants) if isinstance(invariants, Mapping) else None

    ups_pills: list[dict[str, Any]] = []
    for st in upscaling_stages_for_case(tc_dict):
        role = tech_role_for_stage(st)
        clrs = _stage_pill_colors_for_group(st, role, inv_dict, dark_mode=dark_mode)
        pill_txt = format_upscaling_stage_label(st, invariants=inv_dict)
        full_tip = format_upscaling_stage_label(st, invariants=None)
        if pill_txt:
            ups_pills.append(
                _make_pill(
                    pill_txt,
                    "pipeline",
                    "vendor",
                    css_class="ll-tag",
                    css_style=pill_style_css(clrs),
                    tooltip=full_tip or None,
                    slot="upscaling",
                    bg=css_color_to_hex(clrs["bg"]),
                    border=css_color_to_hex(clrs["border"]),
                    fg=css_color_to_hex(clrs["text"]),
                )
            )

    den_pills: list[dict[str, Any]] = []
    for st in denoiser_stages_for_case(tc_dict):
        clrs = _stage_pill_colors_for_group(st, "denoiser", inv_dict, dark_mode=dark_mode)
        pill_txt = format_upscaling_stage_label(st, invariants=inv_dict)
        full_tip = format_upscaling_stage_label(st, invariants=None)
        if pill_txt:
            den_pills.append(
                _make_pill(
                    pill_txt,
                    "pipeline",
                    "vendor",
                    css_class="ll-tag",
                    css_style=pill_style_css(clrs),
                    tooltip=full_tip or None,
                    slot="denoiser",
                    bg=css_color_to_hex(clrs["bg"]),
                    border=css_color_to_hex(clrs["border"]),
                    fg=css_color_to_hex(clrs["text"]),
                )
            )

    fg_pills: list[dict[str, Any]] = []
    for st in fg_stages_or_fallback(tc_dict):
        role = tech_role_for_stage(st)
        clrs = _stage_pill_colors_for_group(st, role, inv_dict, dark_mode=dark_mode)
        pill_txt, tip_txt, extra_tags = format_stage_pill_spec(st, invariants=inv_dict)
        if pill_txt:
            fg_pills.append(
                _make_pill(
                    pill_txt,
                    "pipeline",
                    "vendor",
                    css_class="ll-tag",
                    css_style=pill_style_css(clrs),
                    tooltip=tip_txt or None,
                    slot="frame_gen",
                    bg=css_color_to_hex(clrs["bg"]),
                    border=css_color_to_hex(clrs["border"]),
                    fg=css_color_to_hex(clrs["text"]),
                )
            )
        for tag_txt, tone_cls in extra_tags:
            fg_pills.append(
                _make_pill(
                    tag_txt,
                    "pipeline",
                    tone_cls,
                    css_class=f"ll-tag ll-tag-mono {tone_cls}",
                    slot="frame_gen",
                )
            )

    lat_pills: list[dict[str, Any]] = []
    lat_stages = lat_stages_for_case(tc_dict)
    if lat_stages:
        for st in lat_stages:
            clrs = _stage_pill_colors_for_group(st, "latency", inv_dict, dark_mode=dark_mode)
            pill_txt, tip_txt, extra_tags = format_stage_pill_spec(st, invariants=inv_dict)
            if pill_txt:
                lat_pills.append(
                    _make_pill(
                        pill_txt,
                        "pipeline",
                        "vendor",
                        css_class="ll-tag",
                        css_style=pill_style_css(clrs),
                        tooltip=tip_txt or None,
                        slot="latency",
                        bg=css_color_to_hex(clrs["bg"]),
                        border=css_color_to_hex(clrs["border"]),
                        fg=css_color_to_hex(clrs["text"]),
                    )
                )
            for tag_txt, tone_cls in extra_tags:
                lat_pills.append(
                    _make_pill(
                        tag_txt,
                        "pipeline",
                        tone_cls,
                        css_class=f"ll-tag ll-tag-mono {tone_cls}",
                        slot="latency",
                    )
                )
    elif tc_dict.get("tested_latency_reduction_tech"):
        for part in str(tc_dict["tested_latency_reduction_tech"]).split(" + "):
            tok = part.strip()
            if tok and tok.upper() not in ("NONE", "OFF"):
                clrs = resolve_tech_pill_colors(tok, "latency", dark_mode=dark_mode)
                lat_pills.append(
                    _make_pill(
                        tok,
                        "pipeline",
                        "vendor",
                        css_class="ll-tag",
                        css_style=pill_style_css(clrs),
                        slot="latency",
                        bg=css_color_to_hex(clrs["bg"]),
                        border=css_color_to_hex(clrs["border"]),
                        fg=css_color_to_hex(clrs["text"]),
                    )
                )

    # Shorthand fallback for lightweight test fixtures specifying tech_label / tested_frame_generation_tech
    if not (ups_pills or den_pills or fg_pills or lat_pills):
        for fb_k in ("tested_frame_generation_tech", "tech_label"):
            val = str(tc_dict.get(fb_k) or "").strip()
            if val and val.upper() not in ("NONE", "OFF", "BASELINE", "PURE BASELINE", "NO PIPELINE TECH"):
                clrs = resolve_tech_pill_colors(val, "fg", dark_mode=dark_mode)
                fg_pills.append(
                    _make_pill(
                        val,
                        "pipeline",
                        "vendor",
                        css_class="ll-tag",
                        css_style=pill_style_css(clrs),
                        slot="frame_gen",
                        bg=css_color_to_hex(clrs["bg"]),
                        border=css_color_to_hex(clrs["border"]),
                        fg=css_color_to_hex(clrs["text"]),
                    )
                )
                break

    return {
        "upscaling": ups_pills,
        "denoiser": den_pills,
        "frame_gen": fg_pills,
        "latency": lat_pills,
    }


def build_quick_capture_fallback_pill(tc: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build a subtle muted non-structural card label for identical quick-captured cases.

    Only intended when ``created_via == 'quick_capture'`` and the case has zero varying
    structured pills against its siblings, keeping structured fields (preset, scene,
    pipeline, sync) untouched for Stage 2 duplicate-triage detection.
    Prefers the first non-empty run note snippet; falls back to ``Quick · HH:MM``.
    """
    if str(tc.get("created_via") or "").strip().lower() != "quick_capture":
        return None

    runs = tc.get("run_summaries") or ()
    # 1. Prefer first non-empty run note snippet
    for rs in runs:
        if not isinstance(rs, Mapping):
            continue
        raw_note = " ".join(str(rs.get("note") or "").split())
        if raw_note:
            snippet = raw_note if len(raw_note) <= 28 else (raw_note[:27].rstrip() + "…")
            return _make_pill(
                snippet,
                "quick_fallback",
                "ll-tag-neutral",
                css_class="ll-tag ll-tag-neutral italic opacity-80",
                tooltip=f"Quick Capture note: {raw_note}",
                slot="quick_fallback",
            )

    # 2. Fall back to creation / first-run HH:MM timestamp
    hhmm = ""
    for rs in runs:
        if not isinstance(rs, Mapping):
            continue
        t_str = str(rs.get("time_str") or "").strip()
        if len(t_str) >= 5 and ":" in t_str:
            # Formats like "14:23" or "Jan 02 14:23"
            for tok in reversed(t_str.split()):
                if ":" in tok and len(tok) >= 4:
                    hhmm = tok[:5]
                    break
            if hhmm:
                break
        ts_raw = str(rs.get("run_timestamp") or "").strip()
        if "T" in ts_raw:
            t_part = ts_raw.split("T", 1)[1]
            if len(t_part) >= 5:
                hhmm = t_part[:5]
                break
        elif " " in ts_raw:
            t_part = ts_raw.split(" ", 1)[1]
            if len(t_part) >= 5:
                hhmm = t_part[:5]
                break

    if not hhmm:
        upd = str(tc.get("updated_at") or "").strip()
        if "T" in upd:
            t_part = upd.split("T", 1)[1]
            if len(t_part) >= 5:
                hhmm = t_part[:5]
        elif " " in upd:
            t_part = upd.split(" ", 1)[1]
            if len(t_part) >= 5:
                hhmm = t_part[:5]

    lbl = f"Quick · {hhmm}" if hhmm else "Quick"
    return _make_pill(
        lbl,
        "quick_fallback",
        "ll-tag-neutral",
        css_class="ll-tag ll-tag-neutral ll-num opacity-75",
        tooltip="Quick-captured case (pending triage)",
        slot="quick_fallback",
    )


def compute_sibling_pill_plan(
    cases: Sequence[Mapping[str, Any]],
    *,
    hoisted_dimensions: frozenset[str] | set[str] = frozenset(),
    invariants: Mapping[str, Any] | None = None,
    setting_defs: Sequence[Mapping[str, Any]] | None = None,
    ref_data: Mapping[str, Any] | None = None,
    dark_mode: bool = True,
) -> dict[str, Any]:
    """Generalized sibling-variance pill & constant-hoisting planner across all experimental factors.

    Pure, deterministic, and NiceGUI-free. Diffs sibling cases across:
      - ``preset`` (App Preset)
      - ``scene`` (Application Scene)
      - ``pipeline`` (per-slot: ``upscaling``, ``denoiser``, ``frame_gen``, ``latency``, plus varying ``app_version`` / ``input_stimulus``)
      - ``sync`` (``vsync``, ``vrr``, ``fps_cap``, ``display_refresh``)
      - ``app_settings`` (differing effective settings within the same preset or when preset is absent/identical)
      - ``hw_profile`` (4-domain Data Vault diff + varying ``gpu_driver_version``)
      - ``hw_config`` (rig identity)

    Returns ``{"case_pills": {case_id: [...]}, "shared_constants": [...]}`` where every pill entry
    includes ``{"text": str, "category": str, "tone": str, ...}``.
    """
    case_list = [c for c in (cases or ()) if isinstance(c, Mapping) and c.get("id") is not None]
    hoisted = frozenset(str(d).strip().lower() for d in (hoisted_dimensions or ()) if str(d).strip())
    if not case_list:
        return {"case_pills": {}, "shared_constants": []}

    cids = [int(c["id"]) for c in case_list]
    case_pills: dict[int, list[dict[str, Any]]] = {cid: [] for cid in cids}
    shared_constants: list[dict[str, Any]] = []
    n_cases = len(case_list)

    eff_setting_defs = setting_defs
    if eff_setting_defs is None and isinstance(ref_data, Mapping):
        eff_setting_defs = ref_data.get("application_setting_defs")

    # Normalize effective settings onto lightweight copies for diff_case_settings
    settings_inputs: list[dict[str, Any]] = []
    for tc in case_list:
        eff_s = _case_effective_settings_dict(tc)
        settings_inputs.append(
            {
                "id": int(tc["id"]),
                "application_id": tc.get("application_id"),
                "effective_settings": eff_s,
            }
        )
    settings_diff = diff_case_settings(settings_inputs, setting_defs=eff_setting_defs)

    # Pre-extract per-case atomic slot values
    presets_by_cid: dict[int, str] = {}
    scenes_by_cid: dict[int, str] = {}
    scene_tips_by_cid: dict[int, str | None] = {}
    pipe_slots_by_cid: dict[int, dict[str, list[dict[str, Any]]]] = {}
    app_vers_by_cid: dict[int, str] = {}
    stim_by_cid: dict[int, tuple[str, str]] = {}
    vsync_by_cid: dict[int, str] = {}
    vrr_by_cid: dict[int, str] = {}
    cap_by_cid: dict[int, str] = {}
    disp_ref_by_cid: dict[int, str] = {}
    drv_by_cid: dict[int, str] = {}
    hw_cfg_by_cid: dict[int, tuple[str, str, str]] = {}

    for tc in case_list:
        cid = int(tc["id"])
        presets_by_cid[cid] = _extract_case_preset_name(tc)

        sc_name = str(tc.get("scene_name") or "").strip()
        scenes_by_cid[cid] = sc_name
        sc_lp = str(tc.get("scene_load_profile") or "").strip()
        sc_notes = str(tc.get("scene_route_notes") or "").strip()
        sc_tip = " · ".join(p for p in (sc_name, sc_lp) if p)
        if sc_notes:
            sc_tip = f"{sc_tip}\n{sc_notes}"
        scene_tips_by_cid[cid] = sc_tip if (sc_lp or sc_notes) else None

        pipe_slots_by_cid[cid] = _extract_case_pipeline_slot_pills(
            tc,
            invariants=invariants,
            dark_mode=dark_mode,
        )

        av = str(tc.get("app_version_label") or tc.get("app_version") or "").strip()
        app_vers_by_cid[cid] = f"v{av}" if av else ""

        stim_code = str(tc.get("input_stimulus") or "CLICK").strip().upper()
        stim_lbl = stimulus_label(stim_code, tc.get("input_action")) if stim_code != "CLICK" else ""
        stim_by_cid[cid] = (stim_code, stim_lbl)

        vsync_by_cid[cid] = format_vsync_label(
            tc.get("tested_v_sync_condition"),
            tc.get("tested_v_sync_provider"),
        )
        vrr_raw = tc.get("tested_vrr_condition")
        vrr_by_cid[cid] = "" if vrr_raw is None else ("VRR ON" if bool(vrr_raw) else "VRR OFF")
        cap_by_cid[cid] = (
            _format_cap_pure(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"))
            if "tested_framerate_cap" in tc
            else ""
        )
        raw_hz = tc.get("tested_refresh_rate_hz")
        hz_txt = ""
        if raw_hz not in (None, ""):
            try:
                hz_txt = f"{float(raw_hz):g}Hz"
            except (TypeError, ValueError):
                hz_txt = str(raw_hz).strip()
        disp_m = str(tc.get("display_model") or "").strip()
        disp_ref_by_cid[cid] = " · ".join(p for p in (disp_m, hz_txt) if p)

        drv_raw = str(tc.get("gpu_driver_version") or "").strip()
        drv_by_cid[cid] = (drv_raw if drv_raw.lower().startswith("drv ") else f"Drv {drv_raw}") if drv_raw else ""

        hw_cfg_by_cid[cid] = _extract_case_hw_config(tc, ref_data)

    # ------------------------------------------------------------------
    # Single-case group (len == 1): emit non-hoisted factual pills (never blank)
    # ------------------------------------------------------------------
    if n_cases == 1:
        tc = case_list[0]
        cid = cids[0]
        out = case_pills[cid]

        # 1. preset
        if "preset" not in hoisted and presets_by_cid[cid]:
            out.append(_make_pill(presets_by_cid[cid], "preset", "ll-tag-preset", slot="preset"))

        # 2. scene
        if "scene" not in hoisted and scenes_by_cid[cid]:
            out.append(
                _make_pill(
                    scenes_by_cid[cid],
                    "scene",
                    "ll-badge-info",
                    tooltip=scene_tips_by_cid[cid],
                    slot="scene",
                )
            )

        # 3. pipeline
        if "tech" not in hoisted:
            if app_vers_by_cid[cid] and invariants is not None and invariants.get("app_version_varies"):
                out.append(
                    _make_pill(
                        app_vers_by_cid[cid],
                        "pipeline",
                        "ll-tag-neutral",
                        css_class="ll-tag ll-tag-neutral ll-num",
                        slot="app_version",
                    )
                )
            for sname in ("upscaling", "denoiser", "frame_gen", "latency"):
                out.extend(pipe_slots_by_cid[cid][sname])
            if stim_by_cid[cid][1]:
                out.append(_make_pill(stim_by_cid[cid][1], "pipeline", "ll-tag-stim", slot="input_stimulus"))

        # 4. sync (non-default V-Sync on lone cards; VRR/Cap/Refresh only when app_cap isn't hoisted)
        if "sync" not in hoisted:
            vs_txt = vsync_by_cid[cid]
            vs_cond_up = str(tc.get("tested_v_sync_condition") or "").strip().upper()
            if vs_txt and vs_cond_up != "OFF":
                out.append(_make_pill(vs_txt, "sync", "ll-tag-sync", slot="vsync"))
            if "app_cap" not in hoisted:
                if vrr_by_cid[cid]:
                    out.append(_make_pill(vrr_by_cid[cid], "sync", "ll-tag-sync", slot="vrr"))
                if cap_by_cid[cid] and cap_by_cid[cid] != "Uncapped":
                    out.append(_make_pill(cap_by_cid[cid], "sync", "ll-tag-sync", slot="fps_cap"))

        # 5. app_settings (explicit sparse overrides only for a single case)
        ov_dict = _case_setting_overrides_dict(tc)
        defs_by_key = settings_diff["defs_by_key"]
        for sk, sv in sorted(ov_dict.items()):
            tok = format_setting_token(sk, sv, setting_def=defs_by_key.get(sk))
            if tok:
                out.append(_make_pill(tok, "app_settings", "ll-tag-setting", slot=f"setting:{sk}"))

        # 6. hw_profile
        if "hw_profile" not in hoisted:
            doms = _extract_case_hw_profile_domains(tc)
            populated = [d for d in _HW_PROFILE_DOMAIN_ORDER if doms.get(d)]
            for dom in populated:
                pref = _HW_PROFILE_DOMAIN_PREFIX[dom]
                p_txt = f"{pref}: {doms[dom]}" if len(populated) > 1 else doms[dom]
                tone = _HW_PROFILE_TONES.get(dom, "ll-tag-neutral")
                out.append(
                    _make_pill(
                        p_txt,
                        "hw_profile",
                        tone,
                        css_class=f"ll-tag ll-tag-mono {tone}",
                        slot=f"hw_profile:{dom}",
                    )
                )
            if drv_by_cid[cid]:
                out.append(
                    _make_pill(
                        drv_by_cid[cid],
                        "hw_profile",
                        "ll-tag-neutral",
                        css_class="ll-tag ll-tag-mono ll-tag-neutral",
                        slot="gpu_driver",
                    )
                )

        if not out:
            fb_pill = build_quick_capture_fallback_pill(tc)
            if fb_pill is not None:
                out.append(fb_pill)

        return {"case_pills": case_pills, "shared_constants": shared_constants}

    # ------------------------------------------------------------------
    # Multi-case group (len >= 2): classify every non-hoisted slot as varying vs. constant
    # Strict pill order: preset -> scene -> pipeline -> sync -> app_settings -> hw_profile -> hw_config
    # ------------------------------------------------------------------

    # 1. PRESET
    if "preset" not in hoisted:
        distinct_presets = {presets_by_cid[cid].lower() for cid in cids}
        if len(distinct_presets) >= 2:
            for cid in cids:
                p_val = presets_by_cid[cid]
                if p_val:
                    case_pills[cid].append(_make_pill(p_val, "preset", "ll-tag-preset", slot="preset"))
        elif len(distinct_presets) == 1:
            only_p = presets_by_cid[cids[0]]
            if only_p:
                shared_constants.append(_make_pill(only_p, "preset", "ll-tag-preset", slot="preset"))

    # 2. SCENE
    if "scene" not in hoisted:
        distinct_scenes = {scenes_by_cid[cid].lower() for cid in cids}
        if len(distinct_scenes) >= 2:
            for cid in cids:
                sc_val = scenes_by_cid[cid]
                if sc_val:
                    case_pills[cid].append(
                        _make_pill(
                            sc_val,
                            "scene",
                            "ll-badge-info",
                            tooltip=scene_tips_by_cid[cid],
                            slot="scene",
                        )
                    )
        elif len(distinct_scenes) == 1:
            only_sc = scenes_by_cid[cids[0]]
            if only_sc:
                shared_constants.append(
                    _make_pill(
                        only_sc,
                        "scene",
                        "ll-badge-info",
                        tooltip=scene_tips_by_cid[cids[0]],
                        slot="scene",
                    )
                )

    # 3. PIPELINE (diffed per slot: upscaling, denoiser, frame_gen, latency, plus app_version & stimulus)
    if "tech" not in hoisted:
        distinct_av = {app_vers_by_cid[cid].lower() for cid in cids}
        if len(distinct_av) >= 2:
            for cid in cids:
                if app_vers_by_cid[cid]:
                    case_pills[cid].append(
                        _make_pill(
                            app_vers_by_cid[cid],
                            "pipeline",
                            "ll-tag-neutral",
                            css_class="ll-tag ll-tag-neutral ll-num",
                            slot="app_version",
                        )
                    )

        for sname in ("upscaling", "denoiser", "frame_gen", "latency"):
            sigs: dict[int, tuple[str, ...]] = {
                cid: tuple(p["text"].strip().lower() for p in pipe_slots_by_cid[cid][sname])
                for cid in cids
            }
            distinct_sigs = set(sigs.values())
            if len(distinct_sigs) >= 2:
                for cid in cids:
                    if pipe_slots_by_cid[cid][sname]:
                        case_pills[cid].extend(pipe_slots_by_cid[cid][sname])
            elif len(distinct_sigs) == 1:
                only_sig = next(iter(distinct_sigs))
                if only_sig:
                    shared_constants.extend(pipe_slots_by_cid[cids[0]][sname])

        distinct_stim = {stim_by_cid[cid][1].lower() for cid in cids}
        if len(distinct_stim) >= 2:
            for cid in cids:
                if stim_by_cid[cid][1]:
                    case_pills[cid].append(
                        _make_pill(stim_by_cid[cid][1], "pipeline", "ll-tag-stim", slot="input_stimulus")
                    )

    # 4. SYNC (V-Sync, VRR, FPS Cap, Display/Refresh)
    if "sync" not in hoisted:
        distinct_vs = {vsync_by_cid[cid].lower() for cid in cids}
        if len(distinct_vs) >= 2:
            for cid in cids:
                if vsync_by_cid[cid]:
                    case_pills[cid].append(_make_pill(vsync_by_cid[cid], "sync", "ll-tag-sync", slot="vsync"))
        elif len(distinct_vs) == 1:
            only_vs = vsync_by_cid[cids[0]]
            if only_vs:
                shared_constants.append(_make_pill(only_vs, "sync", "ll-tag-sync", slot="vsync"))

    if "app_cap" not in hoisted and "sync" not in hoisted:
        distinct_vrr = {vrr_by_cid[cid].lower() for cid in cids}
        if len(distinct_vrr) >= 2:
            for cid in cids:
                if vrr_by_cid[cid]:
                    case_pills[cid].append(_make_pill(vrr_by_cid[cid], "sync", "ll-tag-sync", slot="vrr"))
        elif len(distinct_vrr) == 1 and vrr_by_cid[cids[0]]:
            shared_constants.append(_make_pill(vrr_by_cid[cids[0]], "sync", "ll-tag-sync", slot="vrr"))

    if "app_cap" not in hoisted:
        distinct_cap = {cap_by_cid[cid].lower() for cid in cids}
        if len(distinct_cap) >= 2:
            for cid in cids:
                if cap_by_cid[cid]:
                    case_pills[cid].append(_make_pill(cap_by_cid[cid], "sync", "ll-tag-sync", slot="fps_cap"))
        elif len(distinct_cap) == 1 and cap_by_cid[cids[0]]:
            shared_constants.append(_make_pill(cap_by_cid[cids[0]], "sync", "ll-tag-sync", slot="fps_cap"))

        distinct_disp = {disp_ref_by_cid[cid].lower() for cid in cids}
        if len(distinct_disp) >= 2:
            for cid in cids:
                if disp_ref_by_cid[cid]:
                    case_pills[cid].append(
                        _make_pill(disp_ref_by_cid[cid], "sync", "ll-tag-sync", slot="display_refresh")
                    )

    # 5. APP_SETTINGS (only emit keys varying within the same preset, when preset is absent/identical, or explicit overrides)
    varying_setting_keys: list[str] = list(settings_diff["varying_keys"])
    if varying_setting_keys:
        distinct_preset_buckets: dict[str, list[int]] = {}
        for cid in cids:
            distinct_preset_buckets.setdefault(presets_by_cid[cid].lower(), []).append(cid)

        eff_by_cid = settings_diff["effective_by_case"]
        overrides_by_cid = {int(tc["id"]): _case_setting_overrides_dict(tc) for tc in case_list}
        single_or_absent_preset = len(distinct_preset_buckets) <= 1

        allowed_setting_keys: set[str] = set()
        if single_or_absent_preset:
            allowed_setting_keys = set(varying_setting_keys)
        else:
            for sk in varying_setting_keys:
                varies_within_preset = False
                for p_cids in distinct_preset_buckets.values():
                    if len(p_cids) < 2:
                        continue
                    vals_in_p = {
                        str(eff_by_cid.get(cid, {}).get(sk, "__MISSING__")).strip().lower()
                        for cid in p_cids
                    }
                    if len(vals_in_p) >= 2:
                        varies_within_preset = True
                        break
                has_explicit_override = any(sk in overrides_by_cid.get(cid, {}) for cid in cids)
                if varies_within_preset or has_explicit_override:
                    allowed_setting_keys.add(sk)

        if allowed_setting_keys:
            per_case_diff = settings_diff["per_case_diff"]
            for cid in cids:
                for entry in per_case_diff.get(cid) or ():
                    sk = str(entry.get("key") or "")
                    tok = str(entry.get("token") or "").strip()
                    if sk in allowed_setting_keys and tok:
                        case_pills[cid].append(
                            _make_pill(tok, "app_settings", "ll-tag-setting", slot=f"setting:{sk}")
                        )

    # 6. HW_PROFILE (4-domain Data Vault diff + varying GPU driver)
    if "hw_profile" not in hoisted:
        varying_hw = compute_varying_hw_profile_pills(case_list)
        if varying_hw:
            for cid in cids:
                for vp in varying_hw.get(cid) or ():
                    p_txt = str(vp.get("text") or "").strip()
                    if not p_txt:
                        continue
                    p_dom = str(vp.get("domain") or "default").strip().lower()
                    tone = _HW_PROFILE_TONES.get(p_dom, "ll-tag-neutral")
                    case_pills[cid].append(
                        _make_pill(
                            p_txt,
                            "hw_profile",
                            tone,
                            css_class=f"ll-tag ll-tag-mono {tone}",
                            tooltip=str(vp.get("tooltip") or "").strip() or None,
                            slot=f"hw_profile:{p_dom}",
                        )
                    )
        else:
            # All cases share identical hw_profile; record non-empty domains in shared_constants
            first_doms = _extract_case_hw_profile_domains(case_list[0])
            for dom in _HW_PROFILE_DOMAIN_ORDER:
                if first_doms.get(dom):
                    pref = _HW_PROFILE_DOMAIN_PREFIX[dom]
                    tone = _HW_PROFILE_TONES.get(dom, "ll-tag-neutral")
                    shared_constants.append(
                        _make_pill(
                            f"{pref}: {first_doms[dom]}",
                            "hw_profile",
                            tone,
                            css_class=f"ll-tag ll-tag-mono {tone}",
                            slot=f"hw_profile:{dom}",
                        )
                    )

        distinct_drv = {drv_by_cid[cid].lower() for cid in cids}
        if len(distinct_drv) >= 2:
            for cid in cids:
                if drv_by_cid[cid]:
                    case_pills[cid].append(
                        _make_pill(
                            drv_by_cid[cid],
                            "hw_profile",
                            "ll-tag-neutral",
                            css_class="ll-tag ll-tag-mono ll-tag-neutral",
                            slot="gpu_driver",
                        )
                    )
        elif len(distinct_drv) == 1 and drv_by_cid[cids[0]]:
            shared_constants.append(
                _make_pill(
                    drv_by_cid[cids[0]],
                    "hw_profile",
                    "ll-tag-neutral",
                    css_class="ll-tag ll-tag-mono ll-tag-neutral",
                    slot="gpu_driver",
                )
            )

    # 7. HW_CONFIG
    if "hw_config" not in hoisted:
        distinct_hw_keys = {hw_cfg_by_cid[cid][0] for cid in cids}
        if len(distinct_hw_keys) >= 2:
            for cid in cids:
                h_key, h_lbl, h_tip = hw_cfg_by_cid[cid]
                if h_lbl and h_key != "__default_hw__":
                    case_pills[cid].append(
                        _make_pill(
                            h_lbl,
                            "hw_config",
                            "ll-tag-neutral",
                            tooltip=h_tip if h_tip != h_lbl else None,
                            slot="hw_config",
                        )
                    )

    # 8. Non-structural fallback card label for identical quick-captured cases (never mutates structured fields)
    for tc in case_list:
        cid = int(tc["id"])
        if not case_pills[cid]:
            fb_pill = build_quick_capture_fallback_pill(tc)
            if fb_pill is not None:
                case_pills[cid].append(fb_pill)

    return {
        "case_pills": case_pills,
        "shared_constants": shared_constants,
    }


def _extract_case_tech(tc: Mapping[str, Any]) -> tuple[str, str, str]:
    explicit = str(tc.get("tech_label") or "").strip()
    if explicit and explicit.lower() not in ("baseline", "pure baseline", "no pipeline tech"):
        return explicit.lower(), explicit, explicit
    tc_dict = dict(tc)
    names: list[str] = []
    for st in upscaling_stages_for_case(tc_dict):
        u_lbl = format_upscaling_stage_label(st)
        if u_lbl:
            names.append(u_lbl)
    for st in denoiser_stages_for_case(tc_dict):
        d_lbl = format_upscaling_stage_label(st)
        if d_lbl:
            names.append(d_lbl)
    for st in fg_stages_or_fallback(tc_dict):
        nm = str(st.get("display_name") or st.get("short_name") or st.get("technology_name") or "").strip()
        if nm:
            fac = fg_factor_label(st.get("mode"), st.get("multiplier"), st.get("target_fps"))
            names.append(f"{nm} {fac}".strip() if fac else nm)
    lat_stages = lat_stages_for_case(tc_dict)
    if lat_stages:
        for st in lat_stages:
            nm = str(st.get("display_name") or st.get("short_name") or st.get("technology_name") or "").strip()
            if nm:
                fac = fg_factor_label(st.get("mode"), st.get("multiplier"), st.get("target_fps"))
                names.append(f"{nm} {fac}".strip() if fac else nm)
    elif tc_dict.get("tested_latency_reduction_tech"):
        for part in str(tc_dict["tested_latency_reduction_tech"]).split(" + "):
            tok = part.strip()
            if tok and tok.upper() not in ("NONE", "OFF"):
                names.append(tok)
    if names:
        lbl = " + ".join(names)
        return lbl.lower(), lbl, lbl
    fg = str(tc.get("tested_frame_generation_tech") or "").strip()
    if fg and fg.upper() not in ("NONE", "OFF", "BASELINE", "PURE BASELINE"):
        return fg.lower(), fg, fg
    return "__empty_pipeline__", "No Pipeline Tech", "No pipeline technologies active"


_IDENTITY_CATEGORY_ORDER: dict[str, int] = {
    "scene": 0,
    "sync": 1,
    "pipeline": 2,
    "app_settings": 3,
    "hw_profile": 4,
    "version": 5,
    "hw_config": 6,
}


def _concise_pipeline_distinguisher_tokens(tc: Mapping[str, Any]) -> list[str]:
    """Return concise canonical pipeline stage tokens (never raw enum names like ``DLSS-FG FIXED``)."""
    tc_dict = dict(tc)
    fg_tokens: list[str] = []
    for st in fg_stages_or_fallback(tc_dict):
        nm = str(st.get("technology_name") or "").strip()
        if not nm:
            continue
        fac = fg_factor_label(st.get("mode"), st.get("multiplier"), st.get("target_fps"))
        fg_tokens.append(f"{nm} {fac}".strip())
    if fg_tokens:
        return fg_tokens

    other_tokens: list[str] = []
    for st in upscaling_stages_for_case(tc_dict):
        u_lbl = format_upscaling_stage_label(st)
        if u_lbl:
            other_tokens.append(u_lbl)
    for st in denoiser_stages_for_case(tc_dict):
        d_lbl = format_upscaling_stage_label(st)
        if d_lbl:
            other_tokens.append(d_lbl)
    lat_stages = lat_stages_for_case(tc_dict)
    if lat_stages:
        for st in lat_stages:
            nm = str(st.get("technology_name") or "").strip()
            if nm:
                fac = fg_factor_label(st.get("mode"), st.get("multiplier"), st.get("target_fps"))
                other_tokens.append(f"{nm} {fac}".strip())
    elif tc_dict.get("tested_latency_reduction_tech"):
        for part in str(tc_dict["tested_latency_reduction_tech"]).split(" + "):
            tok = part.strip()
            if tok and tok.upper() not in ("NONE", "OFF"):
                other_tokens.append(tok)
    if other_tokens:
        return other_tokens

    for fb_k in ("tested_frame_generation_tech", "tech_label"):
        val = str(tc_dict.get(fb_k) or "").strip()
        if val and val.upper() not in ("NONE", "OFF", "BASELINE", "PURE BASELINE", "NO PIPELINE TECH"):
            return [val]
    return []


def _concise_pipeline_slot_token(tc: Mapping[str, Any], slot: str) -> str:
    """Return a concise title-friendly token for a single varying pipeline slot (stripping long version strings)."""
    tc_dict = dict(tc)
    if slot == "frame_gen":
        bits = []
        for st in fg_stages_or_fallback(tc_dict):
            nm = str(st.get("technology_name") or "").strip()
            if nm:
                fac = fg_factor_label(st.get("mode"), st.get("multiplier"), st.get("target_fps"))
                bits.append(f"{nm} {fac}".strip())
        if bits:
            return " + ".join(bits)
    elif slot == "upscaling":
        bits = [format_upscaling_stage_label(st) for st in upscaling_stages_for_case(tc_dict)]
        bits = [b for b in bits if b]
        if bits:
            return " + ".join(bits)
    elif slot == "denoiser":
        bits = [format_upscaling_stage_label(st) for st in denoiser_stages_for_case(tc_dict)]
        bits = [b for b in bits if b]
        if bits:
            return " + ".join(bits)
    elif slot == "latency":
        lat_stages = lat_stages_for_case(tc_dict)
        if lat_stages:
            bits = []
            for st in lat_stages:
                nm = str(st.get("technology_name") or "").strip()
                if nm:
                    fac = fg_factor_label(st.get("mode"), st.get("multiplier"), st.get("target_fps"))
                    bits.append(f"{nm} {fac}".strip())
            if bits:
                return " + ".join(bits)
        elif tc_dict.get("tested_latency_reduction_tech"):
            return str(tc_dict["tested_latency_reduction_tech"]).strip()
    return ""


def build_case_identity_display(
    case: Mapping[str, Any],
    sibling_cases: Sequence[Mapping[str, Any]] | None = None,
    *,
    include_preset_in_title: bool = True,
    setting_defs: Sequence[Mapping[str, Any]] | None = None,
    ref_data: Mapping[str, Any] | None = None,
    dark_mode: bool = True,
) -> dict[str, Any]:
    """Build the unified, self-contained Case Identity Display model shared by
    the Workbench Case Identity Header and the Live Capture Overlay.

    Pure, deterministic, and NiceGUI-free. Reuses ``compute_sibling_pill_plan()``
    against same-app siblings so the title's ``— <distinguisher>`` suffix and the
    front of the pill strip always reflect the true experimental variable(s),
    while retaining all constant factual pills for self-contained screenshots/HUDs.
    """
    if not isinstance(case, Mapping):
        return {
            "base_title": "",
            "preset": None,
            "distinguisher": "",
            "full_title": "",
            "pills": [],
            "varying_categories": [],
        }

    cid_raw = case.get("id")
    cid = int(cid_raw) if cid_raw not in (None, "") else 0
    app_id_key, base_app = _extract_case_base_app(case)
    preset = _extract_case_preset_name(case) or None

    id_prefix = f"#{cid} " if cid_raw not in (None, "") else ""
    preset_suffix = f" ({preset})" if (include_preset_in_title and preset) else ""
    base_title = f"{id_prefix}{base_app}{preset_suffix}".strip()

    eff_setting_defs = setting_defs
    if eff_setting_defs is None and isinstance(ref_data, Mapping):
        eff_setting_defs = ref_data.get("application_setting_defs")

    # Scope siblings to the same base application, ensuring `case` itself is included once
    scoped_siblings: list[Mapping[str, Any]] = []
    seen_ids: set[int] = set()
    has_self = False
    for sc in (sibling_cases or ()):
        if not isinstance(sc, Mapping):
            continue
        if _extract_case_base_app(sc)[0] != app_id_key:
            continue
        sc_id_raw = sc.get("id")
        if sc_id_raw not in (None, ""):
            sc_id = int(sc_id_raw)
            if sc_id in seen_ids:
                continue
            seen_ids.add(sc_id)
            if sc_id == cid and cid_raw not in (None, ""):
                scoped_siblings.append(case)
                has_self = True
                continue
        scoped_siblings.append(sc)
    if not has_self:
        scoped_siblings.insert(0, case)

    # Compute sibling variance plan (preset is hoisted into base_title)
    varying_slot_keys: set[str] = set()
    varying_plan_pills: list[dict[str, Any]] = []
    any_sibling_varies = False
    if len(scoped_siblings) >= 2 and cid_raw not in (None, ""):
        plan = compute_sibling_pill_plan(
            scoped_siblings,
            hoisted_dimensions=frozenset({"preset"}),
            setting_defs=eff_setting_defs,
            ref_data=ref_data,
            dark_mode=dark_mode,
        )
        varying_plan_pills = list(plan["case_pills"].get(cid) or ())
        for vp in varying_plan_pills:
            sl = str(vp.get("slot") or "").strip()
            if sl:
                varying_slot_keys.add(sl)
        any_sibling_varies = any(bool(plist) for plist in plan["case_pills"].values())

    # ------------------------------------------------------------------
    # Build Distinguisher Suffix (after `—`)
    # ------------------------------------------------------------------
    distinguisher_tokens: list[str] = []
    if varying_plan_pills:
        seen_slots: set[str] = set()
        # Prioritize canonical order: scene -> sync -> pipeline -> app_settings -> hw_profile -> version -> hw_config
        ordered_varying = sorted(
            enumerate(varying_plan_pills),
            key=lambda pair: (
                _IDENTITY_CATEGORY_ORDER.get(
                    "version" if pair[1].get("slot") == "app_version" else str(pair[1].get("category") or ""),
                    99,
                ),
                pair[0],
            ),
        )
        for _idx, vp in ordered_varying:
            sl = str(vp.get("slot") or "")
            if sl in ("upscaling", "denoiser", "frame_gen", "latency"):
                if sl in seen_slots:
                    continue
                seen_slots.add(sl)
                concise = _concise_pipeline_slot_token(case, sl) or str(vp.get("text") or "").strip()
                if concise and concise not in distinguisher_tokens:
                    distinguisher_tokens.append(concise)
            else:
                txt = str(vp.get("text") or "").strip()
                if txt and txt not in distinguisher_tokens:
                    distinguisher_tokens.append(txt)
            if len(distinguisher_tokens) >= 3:
                break
    elif not any_sibling_varies:
        # Single-case group (or all siblings completely identical): fall back cleanly
        pipe_toks = _concise_pipeline_distinguisher_tokens(case)
        if pipe_toks:
            distinguisher_tokens.append(" + ".join(pipe_toks))
        else:
            vs_fb = format_vsync_label(case.get("tested_v_sync_condition"), case.get("tested_v_sync_provider"))
            if vs_fb:
                distinguisher_tokens.append(vs_fb)
            else:
                cp_sum = str(case.get("component_profiles_summary") or "").strip()
                sc_fb = str(case.get("scene_name") or "").strip()
                if cp_sum:
                    distinguisher_tokens.append(cp_sum)
                elif sc_fb:
                    distinguisher_tokens.append(sc_fb)

    distinguisher = " · ".join(t for t in distinguisher_tokens if t)
    full_title = f"{base_title} — {distinguisher}" if distinguisher else base_title

    # ------------------------------------------------------------------
    # Build Complete, Self-Contained Pill List (Varying First, Constants Retained)
    # ------------------------------------------------------------------
    raw_pills: list[dict[str, Any]] = []
    seen_pill_texts: set[str] = set()

    def _push_pill(pill: dict[str, Any], *, is_varying: bool) -> None:
        txt = str(pill.get("text") or "").strip()
        if not txt:
            return
        dedup_k = f"{pill.get('category', '')}|{txt.lower()}"
        if dedup_k in seen_pill_texts:
            return
        seen_pill_texts.add(dedup_k)
        p_copy = dict(pill)
        p_copy["is_varying"] = bool(is_varying)
        raw_pills.append(p_copy)

    # 1. Scene
    sc_name = str(case.get("scene_name") or "").strip()
    if sc_name:
        sc_lp = str(case.get("scene_load_profile") or "").strip()
        sc_notes = str(case.get("scene_route_notes") or "").strip()
        sc_tip = " · ".join(p for p in (sc_name, sc_lp) if p)
        if sc_notes:
            sc_tip = f"{sc_tip}\nRoute / Save Notes:\n{sc_notes}"
        _push_pill(
            _make_pill(
                sc_name,
                "scene",
                "ll-badge-info",
                tooltip=sc_tip if (sc_lp or sc_notes) else f"Scene: {sc_name}",
                slot="scene",
            ),
            is_varying=("scene" in varying_slot_keys),
        )

    # 2. Sync (always include canonical V-Sync when configured; include Cap/VRR/Display when varying or capped)
    vs_lbl = format_vsync_label(case.get("tested_v_sync_condition"), case.get("tested_v_sync_provider"))
    if vs_lbl:
        _push_pill(
            _make_pill(vs_lbl, "sync", "ll-tag-sync", slot="vsync"),
            is_varying=("vsync" in varying_slot_keys),
        )

    vrr_raw = case.get("tested_vrr_condition")
    if vrr_raw is not None:
        vrr_lbl = "VRR ON" if bool(vrr_raw) else "VRR OFF"
        if "vrr" in varying_slot_keys:
            _push_pill(
                _make_pill(vrr_lbl, "sync", "ll-tag-sync", slot="vrr"),
                is_varying=True,
            )

    cap_raw = case.get("tested_framerate_cap")
    if "tested_framerate_cap" in case:
        cap_lbl = _format_cap_pure(cap_raw, case.get("tested_framerate_cap_provider"))
        if cap_lbl and ("fps_cap" in varying_slot_keys or cap_lbl != "Uncapped"):
            _push_pill(
                _make_pill(cap_lbl, "sync", "ll-tag-sync", slot="fps_cap"),
                is_varying=("fps_cap" in varying_slot_keys),
            )

    if "display_refresh" in varying_slot_keys:
        for vp in varying_plan_pills:
            if vp.get("slot") == "display_refresh":
                _push_pill(vp, is_varying=True)

    # 3. Differing app_settings (from sibling variance plan when >=2 siblings, or sparse overrides when single)
    if len(scoped_siblings) >= 2:
        for vp in varying_plan_pills:
            if vp.get("category") == "app_settings":
                _push_pill(vp, is_varying=True)
    else:
        ov_dict = _case_setting_overrides_dict(case)
        if ov_dict:
            defs_map: dict[str, dict[str, Any]] = {}
            for sd in (eff_setting_defs or ()):
                sk = str(sd.get("setting_key") or "").strip()
                if sk and sk not in defs_map:
                    defs_map[sk] = dict(sd)
            for sk, sv in sorted(ov_dict.items()):
                tok = format_setting_token(sk, sv, setting_def=defs_map.get(sk))
                if tok:
                    _push_pill(
                        _make_pill(tok, "app_settings", "ll-tag-setting", slot=f"setting:{sk}"),
                        is_varying=False,
                    )

    # 4. Pipeline (full detailed versioned pills, per-slot is_varying)
    pipe_slots = _extract_case_pipeline_slot_pills(case, invariants=None, dark_mode=dark_mode)
    for sname in ("upscaling", "denoiser", "frame_gen", "latency"):
        slot_is_var = sname in varying_slot_keys
        for p_item in pipe_slots[sname]:
            _push_pill(p_item, is_varying=slot_is_var)

    stim_code = str(case.get("input_stimulus") or "CLICK").strip().upper()
    if stim_code != "CLICK":
        stim_lbl = stimulus_label(stim_code, case.get("input_action"))
        if stim_lbl:
            _push_pill(
                _make_pill(stim_lbl, "pipeline", "ll-tag-stim", slot="input_stimulus"),
                is_varying=("input_stimulus" in varying_slot_keys),
            )

    # 5. Hardware Profile (all populated Data Vault domains + pinned GPU driver, per-domain is_varying)
    doms = _extract_case_hw_profile_domains(case)
    populated_doms = [d for d in _HW_PROFILE_DOMAIN_ORDER if doms.get(d)]
    comp_profs = case.get("component_profiles") if isinstance(case.get("component_profiles"), Mapping) else {}
    interactions = case.get("profile_interactions") if isinstance(case.get("profile_interactions"), list) else []
    for dom in populated_doms:
        pref = _HW_PROFILE_DOMAIN_PREFIX[dom]
        val = doms[dom]
        p_txt = f"{pref}: {val}"
        tone = _HW_PROFILE_TONES.get(dom, "ll-tag-neutral")
        p_obj = comp_profs.get(dom) if isinstance(comp_profs.get(dom), Mapping) else {}
        sat_d = p_obj.get("satellite") if isinstance(p_obj.get("satellite"), Mapping) else {}
        tip_bits: list[str] = [p_txt]
        if dom == "ram" and sat_d.get("primary_timings"):
            tip_bits.append(f"Timings: {sat_d['primary_timings']}")
        if dom == "motherboard" and sat_d.get("bclk_mhz"):
            tip_bits.append(f"BCLK: {sat_d['bclk_mhz']} MHz ({sat_d.get('bclk_mode') or 'unspecified'})")
        if interactions and dom in ("motherboard", "ram"):
            tip_bits.extend(str(ix) for ix in interactions)
        _push_pill(
            _make_pill(
                p_txt,
                "hw_profile",
                tone,
                css_class=f"ll-tag ll-tag-mono {tone}",
                tooltip="\n".join(tip_bits) if len(tip_bits) > 1 else None,
                slot=f"hw_profile:{dom}",
            ),
            is_varying=(f"hw_profile:{dom}" in varying_slot_keys),
        )

    drv_raw = str(case.get("gpu_driver_version") or "").strip()
    if drv_raw:
        drv_txt = drv_raw if drv_raw.lower().startswith("drv ") else f"Drv {drv_raw}"
        _push_pill(
            _make_pill(
                drv_txt,
                "hw_profile",
                "ll-tag-neutral",
                css_class="ll-tag ll-tag-mono ll-tag-neutral",
                slot="gpu_driver",
            ),
            is_varying=("gpu_driver" in varying_slot_keys),
        )

    # 6. App Version
    app_ver = str(case.get("app_version_label") or case.get("app_version") or "").strip()
    if app_ver:
        _push_pill(
            _make_pill(
                f"v{app_ver}",
                "version",
                "ll-tag-neutral",
                css_class="ll-tag ll-tag-neutral ll-num",
                slot="app_version",
            ),
            is_varying=("app_version" in varying_slot_keys),
        )

    # 7. HW Config (only if varying across same-app siblings)
    if "hw_config" in varying_slot_keys:
        for vp in varying_plan_pills:
            if vp.get("slot") == "hw_config":
                _push_pill(vp, is_varying=True)

    # Sort: varying first (canonical category order), then constant factual pills (canonical category order)
    indexed = list(enumerate(raw_pills))
    indexed.sort(
        key=lambda pair: (
            0 if pair[1]["is_varying"] else 1,
            _IDENTITY_CATEGORY_ORDER.get(str(pair[1].get("category") or ""), 99),
            pair[0],
        )
    )
    ordered_pills: list[dict[str, Any]] = []
    varying_categories: list[str] = []
    for prio, (_orig_i, pill) in enumerate(indexed):
        pill["priority"] = prio
        ordered_pills.append(pill)
        cat = str(pill.get("category") or "")
        if pill["is_varying"] and cat and cat not in varying_categories:
            varying_categories.append(cat)

    return {
        "base_title": base_title,
        "preset": preset,
        "distinguisher": distinguisher,
        "full_title": full_title,
        "pills": ordered_pills,
        "varying_categories": varying_categories,
    }


def _format_hw_profile_sibling_labels(
    bucket_doms_by_key: Mapping[str, dict[str, str]],
) -> dict[str, dict[str, Any]]:
    """Diff 4-domain Data Vault signatures across sibling ``hw_profile`` buckets.

    Returns ``{bucket_key: {"label": str, "pills": list[dict], "tooltip": str, "varying_domains": list[str]}}``.
    """
    keys = list(bucket_doms_by_key.keys())
    varying_doms: list[str] = []
    for dom in _HW_PROFILE_DOMAIN_ORDER:
        distinct_vals = {bucket_doms_by_key[k].get(dom, "").strip().lower() for k in keys}
        if len(distinct_vals) >= 2:
            varying_doms.append(dom)

    result: dict[str, dict[str, Any]] = {}
    for bk in keys:
        doms = bucket_doms_by_key[bk]
        populated_all = [
            f"{_HW_PROFILE_DOMAIN_PREFIX[d]}: {doms[d]}"
            for d in _HW_PROFILE_DOMAIN_ORDER
            if doms.get(d)
        ]
        full_tip = " · ".join(populated_all) if populated_all else "Default / No Profile"

        if not populated_all:
            result[bk] = {
                "label": "Default / No Profile",
                "pills": [{"domain": "default", "prefix": "", "text": "Default / No Profile"}],
                "tooltip": full_tip,
                "varying_domains": list(varying_doms),
            }
            continue

        show_doms = varying_doms if varying_doms else [d for d in _HW_PROFILE_DOMAIN_ORDER if doms.get(d)]
        pills: list[dict[str, Any]] = []
        label_parts: list[str] = []
        for dom in show_doms:
            pref = _HW_PROFILE_DOMAIN_PREFIX[dom]
            val = doms.get(dom, "").strip()
            disp_val = val if val else "Default"
            pill_txt = f"{pref}: {disp_val}"
            pills.append({"domain": dom, "prefix": pref, "text": pill_txt, "value": disp_val})
            label_parts.append(pill_txt)

        result[bk] = {
            "label": " · ".join(label_parts) if label_parts else full_tip,
            "pills": pills,
            "tooltip": full_tip,
            "varying_domains": list(varying_doms),
        }
    return result


def build_outliner_tree(
    cases: Sequence[Mapping[str, Any]],
    *,
    mode: str = "auto",
    custom_levels: Sequence[str] | None = None,
    smart_collapse: bool = True,
    ref_data: Mapping[str, Any] | None = None,
    dark_mode: bool = True,
) -> dict[str, Any]:
    """Recursively partition cases into a multi-level Outliner hierarchy with Smart Variance Collapse.

    Pure, deterministic, and NiceGUI-free. Returns:
      ``{"roots": [...], "max_group_depth": int, "nodes_by_id": {...}, "config": {...}}``.
    """
    cfg = normalize_outliner_grouping(mode, custom_levels, smart_collapse)
    norm_mode: str = str(cfg["mode"])
    active_levels: list[str] = list(cfg["active_levels"])
    eff_collapse: bool = bool(cfg["smart_collapse"])
    case_list = [c for c in (cases or ()) if isinstance(c, Mapping)]
    setting_defs = (
        ref_data.get("application_setting_defs")
        if isinstance(ref_data, Mapping)
        else None
    )

    nodes_by_id: dict[str, dict[str, Any]] = {}

    if not case_list:
        return {
            "roots": [],
            "max_group_depth": 0,
            "nodes_by_id": nodes_by_id,
            "config": cfg,
        }

    def _partition_by_level(
        branch_cases: list[Mapping[str, Any]],
        level_type: str,
        tail_levels: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        buckets: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        hw_prof_doms_by_key: dict[str, dict[str, str]] = {}

        sync_vrr_varies = False
        if level_type == "sync":
            vrr_vals = {
                bool(c.get("tested_vrr_condition"))
                for c in branch_cases
                if c.get("tested_vrr_condition") is not None
            }
            sync_vrr_varies = len(vrr_vals) >= 2

        for tc in branch_cases:
            app_parts: dict[str, str] | None = None
            if level_type == "hw_config":
                bkey, blbl, btip = _extract_case_hw_config(tc, ref_data)
                pills = [{"domain": "hw_config", "text": blbl}]
            elif level_type == "app_cap":
                bkey, blbl, btip, app_parts = _extract_case_app_cap(tc)
                pills = []
            elif level_type == "preset":
                bkey, blbl, btip = _extract_case_preset(tc)
                pills = [{"domain": "preset", "text": blbl}]
            elif level_type == "sync":
                bkey, blbl, btip = _extract_case_sync(tc, include_vrr=sync_vrr_varies)
                pills = [{"domain": "sync", "text": blbl}]
            elif level_type == "scene":
                bkey, blbl, btip = _extract_case_scene(tc)
                pills = [{"domain": "scene", "text": blbl}]
            elif level_type == "hw_profile":
                bkey, doms = _extract_case_hw_profile_key(tc)
                hw_prof_doms_by_key[bkey] = doms
                blbl, btip, pills = "", "", []
            else:
                bkey, blbl, btip = _extract_case_tech(tc)
                pills = [{"domain": "tech", "text": blbl}]

            if bkey not in buckets:
                order.append(bkey)
                buckets[bkey] = {
                    "bucket_key": bkey,
                    "label": blbl,
                    "tooltip": btip,
                    "pills": pills,
                    "cases": [],
                }
                if app_parts is not None:
                    buckets[bkey]["app_parts"] = app_parts
            buckets[bkey]["cases"].append(tc)

        if level_type == "app_cap":
            # Smart Inline Preset Rollup: if all cases inside an app_cap bucket share 1 single
            # preset (and preset won't be forced as an explicit uncollapsed sub-group), append it inline.
            preset_forced_child = (not eff_collapse) and ("preset" in tail_levels)
            for bk in order:
                b_obj = buckets[bk]
                b_cases = b_obj["cases"]
                p_names = [_extract_case_preset_name(c) for c in b_cases]
                non_empty_p = {p for p in p_names if p}
                all_have_same_preset = bool(non_empty_p) and len(non_empty_p) == 1 and all(p_names)
                if all_have_same_preset and not preset_forced_child:
                    only_p = next(iter(non_empty_p))
                    ap = b_obj.get("app_parts") or {}
                    lbl_inline = _format_app_cap_label(
                        str(ap.get("base_app") or b_obj["label"]),
                        str(ap.get("cap_str") or ""),
                        str(ap.get("disp_tail") or ""),
                        inline_preset=only_p,
                    )
                    b_obj["label"] = lbl_inline
                    b_obj["tooltip"] = lbl_inline
                    b_obj["inline_preset"] = only_p
                else:
                    b_obj["inline_preset"] = None
        elif level_type == "preset":
            # Enrich preset sub-group tooltips with differing app_settings across sibling presets
            s_inputs = [
                {
                    "id": int(c["id"]) if c.get("id") not in (None, "") else idx,
                    "application_id": c.get("application_id"),
                    "effective_settings": _case_effective_settings_dict(c),
                }
                for idx, c in enumerate(branch_cases)
            ]
            s_diff = diff_case_settings(s_inputs, setting_defs=setting_defs)
            per_case_diff = s_diff["per_case_diff"]
            id_lookup = {
                id(c): (int(c["id"]) if c.get("id") not in (None, "") else idx)
                for idx, c in enumerate(branch_cases)
            }
            for bk in order:
                b_obj = buckets[bk]
                b_cases = b_obj["cases"]
                tok_sets: list[list[str]] = []
                for c in b_cases:
                    cid_l = id_lookup[id(c)]
                    tok_sets.append(
                        [
                            str(e.get("token") or "").strip()
                            for e in (per_case_diff.get(cid_l) or ())
                            if str(e.get("token") or "").strip()
                        ]
                    )
                if tok_sets:
                    # Prefer tokens shared by all cases in this preset; else union preserving order
                    common_toks = [t for t in tok_sets[0] if all(t in ts for ts in tok_sets[1:])]
                    if not common_toks:
                        seen_t: set[str] = set()
                        for ts in tok_sets:
                            for t in ts:
                                if t not in seen_t:
                                    seen_t.add(t)
                                    common_toks.append(t)
                    if common_toks:
                        b_obj["diff_settings"] = common_toks
                        b_obj["tooltip"] = f"{b_obj['label']}\n" + " · ".join(common_toks)
        elif level_type == "hw_profile":
            diffed = _format_hw_profile_sibling_labels(hw_prof_doms_by_key)
            for bk in order:
                d_info = diffed[bk]
                buckets[bk]["label"] = d_info["label"]
                buckets[bk]["tooltip"] = d_info["tooltip"]
                buckets[bk]["pills"] = d_info["pills"]
                buckets[bk]["varying_domains"] = d_info["varying_domains"]
        elif level_type == "hw_config" and len(order) >= 2:
            # If two distinct rigs share the same CPU+GPU label (differing only in display/OS),
            # disambiguate their labels using their full tooltip cleanly.
            lbl_counts: dict[str, int] = {}
            for bk in order:
                lb = buckets[bk]["label"]
                lbl_counts[lb] = lbl_counts.get(lb, 0) + 1
            for bk in order:
                if lbl_counts.get(buckets[bk]["label"], 0) > 1 and buckets[bk]["tooltip"]:
                    buckets[bk]["label"] = buckets[bk]["tooltip"]
                    buckets[bk]["pills"] = [{"domain": "hw_config", "text": buckets[bk]["label"]}]

        return [buckets[bk] for bk in order]

    def _build_branch(
        branch_cases: list[Mapping[str, Any]],
        remaining_levels: list[str],
        depth: int,
        ancestor_path: tuple[tuple[str, str], ...],
        ancestor_breadcrumb: tuple[str, ...],
        ancestor_hoisted: frozenset[str],
        ancestor_inline_hoisted: frozenset[str],
        parent_id: str | None,
    ) -> list[dict[str, Any]]:
        if not branch_cases or not remaining_levels:
            return []

        for idx, level_type in enumerate(remaining_levels):
            tail_levels = remaining_levels[idx + 1 :]
            buckets = _partition_by_level(branch_cases, level_type, tail_levels)
            is_singleton_split = (
                norm_mode == "auto"
                and depth >= 1
                and len(buckets) >= 2
                and max((len(b["cases"]) for b in buckets), default=0) == 1
            )
            can_skip = (
                eff_collapse
                and level_type != "app_cap"
                and (
                    (len(buckets) < 2 and (depth >= 1 or len(tail_levels) > 0))
                    or is_singleton_split
                )
            )
            if can_skip:
                continue

            nodes: list[dict[str, Any]] = []
            for b in buckets:
                b_cases = b["cases"]
                b_key = str(b["bucket_key"])
                b_lbl = str(b["label"])
                node_path = ancestor_path + ((level_type, b_key),)
                node_id = "/".join(f"{lt}:{bk}" for lt, bk in node_path)
                breadcrumb = list(ancestor_breadcrumb) + [b_lbl]
                hoisted = ancestor_hoisted | frozenset((level_type,))
                inline_preset = b.get("inline_preset")
                inline_hoisted = ancestor_inline_hoisted | (
                    frozenset(("preset",)) if inline_preset else frozenset()
                )

                children = _build_branch(
                    b_cases,
                    tail_levels,
                    depth + 1,
                    node_path,
                    tuple(breadcrumb),
                    hoisted,
                    inline_hoisted,
                    node_id,
                )

                if children:
                    desc_ids: list[int] = []
                    for ch in children:
                        desc_ids.extend(ch["case_ids"])
                    direct_cases: list[dict[str, Any]] = []
                else:
                    desc_ids = [int(c["id"]) for c in b_cases if c.get("id") is not None]
                    direct_cases = list(b_cases)  # type: ignore[arg-type]

                varying_hw_pills = (
                    compute_varying_hw_profile_pills(direct_cases)
                    if (direct_cases and "hw_profile" not in hoisted)
                    else {}
                )
                pill_plan = compute_sibling_pill_plan(
                    b_cases,
                    hoisted_dimensions=hoisted | inline_hoisted,
                    setting_defs=setting_defs,
                    ref_data=ref_data,
                    dark_mode=dark_mode,
                )
                baseline_res = resolve_group_baseline(b_cases)

                node: dict[str, Any] = {
                    "node_id": node_id,
                    "parent_id": parent_id,
                    "level_type": level_type,
                    "depth": depth,
                    "label": b_lbl,
                    "pills": list(b.get("pills") or ()),
                    "tooltip": str(b.get("tooltip") or b_lbl),
                    "breadcrumb": breadcrumb,
                    "breadcrumb_ids": [
                        "/".join(f"{lt}:{bk}" for lt, bk in node_path[: k + 1])
                        for k in range(len(node_path))
                    ],
                    "case_ids": desc_ids,
                    "all_cases": list(b_cases),
                    "hoisted_dimensions": hoisted,
                    "effective_hoisted_dimensions": hoisted | inline_hoisted,
                    "inline_preset": inline_preset,
                    "varying_hw_profile_pills": varying_hw_pills,
                    "card_pills": pill_plan["case_pills"],
                    "shared_constants": pill_plan["shared_constants"],
                    "baseline_resolution": baseline_res,
                    "children": children,
                    "cases": direct_cases,
                }
                if "varying_domains" in b:
                    node["varying_domains"] = list(b["varying_domains"])
                if "diff_settings" in b:
                    node["diff_settings"] = list(b["diff_settings"])
                nodes_by_id[node_id] = node
                nodes.append(node)
            return nodes

        return []

    roots = _build_branch(
        case_list,
        active_levels,
        0,
        (),
        (),
        frozenset(),
        frozenset(),
        None,
    )
    max_group_depth = max((int(n["depth"]) + 1 for n in nodes_by_id.values()), default=0)

    return {
        "roots": roots,
        "max_group_depth": max_group_depth,
        "nodes_by_id": nodes_by_id,
        "config": cfg,
    }


def compute_outliner_min_width(
    max_group_depth: int,
    viewport_width: int | None = None,
    *,
    base_min_px: int = 310,
    indent_step_px: int = 16,
    hard_min_px: int = 260,
    max_viewport_ratio: float = 0.38,
) -> dict[str, int]:
    """Compute depth-aware Outliner minimum width floor and double-click auto-fit snap width."""
    depth_i = max(0, int(max_group_depth or 0))
    extra_levels = max(0, depth_i - 1)
    raw_floor = int(base_min_px) + extra_levels * int(indent_step_px)

    if viewport_width is not None and int(viewport_width) > 0:
        vp_cap = int(float(viewport_width) * float(max_viewport_ratio))
        min_width_px = max(int(hard_min_px), min(raw_floor, vp_cap))
        auto_fit_px = max(min_width_px, min(min_width_px + 48, max(min_width_px, vp_cap)))
    else:
        min_width_px = max(int(hard_min_px), raw_floor)
        auto_fit_px = min_width_px + 48

    return {
        "extra_levels": extra_levels,
        "raw_floor_px": raw_floor,
        "min_width_px": min_width_px,
        "auto_fit_px": auto_fit_px,
    }


def _first_run_note_snippet(tc: Mapping[str, Any], *, max_len: int = 28) -> str:
    """Extract the first non-empty run note snippet from `run_summaries` or `runs`."""
    runs = tc.get("run_summaries") or tc.get("runs") or ()
    for rs in runs:
        if not isinstance(rs, Mapping):
            continue
        raw = " ".join(str(rs.get("note") or "").split())
        if raw:
            return raw if len(raw) <= max_len else (raw[: max_len - 1].rstrip() + "…")
    return ""


def _concise_case_descriptor(tc: Mapping[str, Any]) -> str:
    """Build a concise non-empty structured descriptor when no varying pills exist."""
    bits: list[str] = []

    preset = _extract_case_preset_name(tc)
    if preset:
        bits.append(preset)

    scene = str(tc.get("scene_name") or "").strip()
    if scene:
        bits.append(scene)

    if not is_empty_pipeline_case(tc):
        _k, tech_lbl, _tip = _extract_case_tech(tc)
        if tech_lbl and tech_lbl.lower() not in ("no pipeline tech", "baseline"):
            bits.append(tech_lbl)

    cap_lbl = _format_cap_pure(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"))
    if cap_lbl:
        bits.append(cap_lbl)

    vs_lbl = format_vsync_label(tc.get("tested_v_sync_condition"), tc.get("tested_v_sync_provider"))
    if vs_lbl:
        bits.append(vs_lbl)

    drv_raw = str(tc.get("gpu_driver_version") or "").strip()
    if drv_raw and not bits:
        bits.append(drv_raw if drv_raw.lower().startswith("drv ") else f"Drv {drv_raw}")

    raw_hz = tc.get("tested_refresh_rate_hz")
    if raw_hz not in (None, ""):
        try:
            hz_txt = f"{float(raw_hz):g}Hz"
        except (TypeError, ValueError):
            hz_txt = str(raw_hz).strip()
        if hz_txt and len(bits) < 2:
            bits.append(hz_txt)

    return " · ".join(bits[:3])


def _case_search_text(
    tc: Mapping[str, Any],
    *,
    cid: int,
    base_app: str,
    pills: Sequence[str],
    fallback_tag: str,
) -> str:
    """Build comprehensive lowercase search haystack covering ID, app, pills, cap/sync/tech, and run notes."""
    cap_str = _format_cap_pure(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"))
    vs_lbl = format_vsync_label(tc.get("tested_v_sync_condition"), tc.get("tested_v_sync_provider"))
    vrr_raw = tc.get("tested_vrr_condition")
    vrr_lbl = "" if vrr_raw is None else ("VRR ON" if bool(vrr_raw) else "VRR OFF")
    tech_names = [
        str(st.get("technology_name") or "")
        for st in (tc.get("tech_stack") or ())
        if isinstance(st, Mapping)
    ]
    runs = tc.get("run_summaries") or tc.get("runs") or ()
    run_bits: list[str] = []
    for rs in runs:
        if not isinstance(rs, Mapping):
            continue
        if rs.get("title"):
            run_bits.append(str(rs["title"]))
        if rs.get("note"):
            run_bits.append(str(rs["note"]))
        if rs.get("author_name"):
            run_bits.append(str(rs["author_name"]))

    parts = [
        f"#{cid}",
        str(cid),
        base_app,
        str(tc.get("tested_app") or ""),
        str(tc.get("project_name") or ""),
        str(tc.get("author_name") or ""),
        str(tc.get("app_preset_name") or tc.get("preset_name") or ""),
        str(tc.get("scene_name") or ""),
        str(tc.get("display_model") or ""),
        str(tc.get("gpu_driver_version") or ""),
        str(tc.get("component_profiles_summary") or ""),
        cap_str,
        vs_lbl,
        vrr_lbl,
        " ".join(tech_names),
        " ".join(pills),
        fallback_tag,
        " ".join(run_bits),
    ]
    return " ".join(p for p in parts if p).lower()


def build_compare_case_labels(
    cases: Sequence[Mapping[str, Any]],
    *,
    context_cases: Sequence[Mapping[str, Any]] | None = None,
    include_case_id: bool = True,
    include_app_name: bool = True,
    ref_data: Mapping[str, Any] | None = None,
    dark_mode: bool = True,
) -> dict[int, dict[str, Any]]:
    """Build variance-aware labels, pill lists, subtitles, and search text for Compare & Chart Studio.

    Powered directly by Workbench's `compute_sibling_pill_plan()`:
    - When `len(cases) >= 2`, diffs across `cases`.
    - When `len(cases) == 1`, diffs across `context_cases` (e.g. active project) if available,
      otherwise emits factual single-case pills / concise structured descriptor.
    - Respects 3-state `fps_cap` (`None` omitted, `0` = `Uncapped`, `> 0` = `Cap N`).
    - Falls back cleanly to run-note snippet or `Quick · HH:MM` for unresolved identical quick captures,
      only using `"Baseline"` when explicitly marked `is_baseline` or no other descriptor exists.
    """
    unique_cases: list[Mapping[str, Any]] = []
    seen_ids: set[int] = set()
    for tc in (cases or ()):
        if not isinstance(tc, Mapping) or tc.get("id") is None:
            continue
        cid = int(tc["id"])
        if cid not in seen_ids:
            seen_ids.add(cid)
            unique_cases.append(tc)

    if not unique_cases:
        return {}

    def _normalize_for_planner(tc_in: Mapping[str, Any]) -> Mapping[str, Any]:
        # Ensure `run_summaries` is populated if caller passed Compare candidates with `runs`
        if "run_summaries" not in tc_in and isinstance(tc_in.get("runs"), Sequence):
            return {**tc_in, "run_summaries": tc_in["runs"]}
        return tc_in

    norm_cases = [_normalize_for_planner(tc) for tc in unique_cases]

    if len(norm_cases) >= 2:
        plan = compute_sibling_pill_plan(
            norm_cases,
            hoisted_dimensions=frozenset(),
            ref_data=ref_data,
            dark_mode=dark_mode,
        )
    else:
        single_cid = int(norm_cases[0]["id"])
        ctx_list = [
            _normalize_for_planner(c)
            for c in (context_cases or ())
            if isinstance(c, Mapping) and c.get("id") is not None
        ]
        ctx_ids = {int(c["id"]) for c in ctx_list}
        if len(ctx_list) >= 2 and single_cid in ctx_ids:
            plan = compute_sibling_pill_plan(
                ctx_list,
                hoisted_dimensions=frozenset(),
                ref_data=ref_data,
                dark_mode=dark_mode,
            )
            # If the single case had zero varying pills against context, fall back to single-case factual pills
            if not [
                p for p in (plan["case_pills"].get(single_cid) or ()) if p.get("category") != "quick_fallback"
            ]:
                plan = compute_sibling_pill_plan(
                    norm_cases,
                    hoisted_dimensions=frozenset(),
                    ref_data=ref_data,
                    dark_mode=dark_mode,
                )
        else:
            plan = compute_sibling_pill_plan(
                norm_cases,
                hoisted_dimensions=frozenset(),
                ref_data=ref_data,
                dark_mode=dark_mode,
            )

    out: dict[int, dict[str, Any]] = {}
    for tc in norm_cases:
        cid = int(tc["id"])
        _app_k, base_app = _extract_case_base_app(tc)
        app_display = base_app if (base_app and base_app != "Unknown App") else ""

        raw_pills = list(plan["case_pills"].get(cid) or ())
        structured_pill_dicts = [
            p
            for p in raw_pills
            if p.get("category") != "quick_fallback" and str(p.get("text") or "").strip()
        ]
        pills = [str(p["text"]).strip() for p in structured_pill_dicts]

        fallback_tag = ""
        display_pill_dicts = list(structured_pill_dicts)
        if not pills:
            note_snip = _first_run_note_snippet(tc)
            if note_snip:
                fallback_tag = note_snip
                display_pill_dicts = [
                    _make_pill(
                        note_snip,
                        "quick_fallback",
                        "ll-tag-neutral",
                        css_class="ll-tag ll-tag-neutral italic opacity-85",
                        slot="note_fallback",
                    )
                ]
            elif str(tc.get("created_via") or "").strip().lower() == "quick_capture":
                fb_p = build_quick_capture_fallback_pill(tc)
                if fb_p is not None and str(fb_p.get("text") or "").strip():
                    fallback_tag = str(fb_p["text"]).strip()
                    display_pill_dicts = [fb_p]
            if not fallback_tag:
                desc = _concise_case_descriptor(tc)
                if desc:
                    fallback_tag = desc
                    display_pill_dicts = [
                        _make_pill(
                            desc,
                            "descriptor",
                            "ll-tag-neutral",
                            css_class="ll-tag ll-tag-neutral",
                            slot="descriptor",
                        )
                    ]
                elif bool(tc.get("is_baseline")) or not app_display:
                    fallback_tag = "Baseline"
                    display_pill_dicts = [
                        _make_pill("Baseline", "descriptor", "ll-tag-neutral", slot="baseline_fallback")
                    ]
                else:
                    fallback_tag = "Baseline"
                    display_pill_dicts = [
                        _make_pill("Baseline", "descriptor", "ll-tag-neutral", slot="baseline_fallback")
                    ]

        tokens = list(pills) if pills else ([fallback_tag] if fallback_tag else [])

        if include_app_name and app_display:
            body = " · ".join([app_display, *tokens]) if tokens else app_display
            short_label = f"#{cid} {body}" if include_case_id else body
        else:
            if include_case_id:
                short_label = " · ".join([f"#{cid}", *tokens]) if tokens else f"#{cid}"
            else:
                short_label = " · ".join(tokens) if tokens else (app_display or f"#{cid}")

        subtitle = " · ".join([app_display, *tokens]) if app_display else " · ".join(tokens)
        search_text = _case_search_text(
            tc,
            cid=cid,
            base_app=app_display,
            pills=pills,
            fallback_tag=fallback_tag,
        )

        out[cid] = {
            "case_id": cid,
            "app_name": app_display,
            "pills": pills,
            "pill_dicts": display_pill_dicts,
            "fallback_tag": fallback_tag,
            "short_label": short_label,
            "subtitle": subtitle,
            "search_text": search_text,
        }
    return out


def format_compare_run_label(
    case_label_info: Mapping[str, Any] | None,
    run_index: int,
    *,
    case_id: int | None = None,
    run_note: str | None = None,
    project_name: str | None = None,
    author_name: str | None = None,
) -> str:
    """Format a Compare label for an individual RUN preserving its resolved case identity + Run N."""
    base = str((case_label_info or {}).get("short_label") or "").strip()
    if not base:
        base = f"#{int(case_id)}" if case_id is not None else "Case"
    lbl = f"{base} · Run {int(run_index)}"
    note_clean = " ".join(str(run_note or "").split())
    if note_clean:
        snip = note_clean if len(note_clean) <= 24 else (note_clean[:23].rstrip() + "…")
        if snip.lower() not in base.lower():
            lbl = f"{lbl} ({snip})"
    if project_name:
        lbl += f" [{project_name}]"
    if author_name:
        lbl += f" ({author_name})"
    return lbl
