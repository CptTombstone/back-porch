from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import sqlite3
import threading
from typing import Any

import numpy as np

from analysis.frametime_series import (
    FRAMETIME_SERIES_ENCODING,
    cumulative_seconds,
    decode_float32_series,
)
from analysis.invariants import format_cap, format_vsync_label
from analysis.metrics import (
    classify_delta,
    compute_energy_per_frame_mj,
    compute_metric_from_frametimes,
    get_metric_spec,
)
from analysis.waveform import decode_waveform, downsample_trace_minmax, normalize_waveform, parse_waveform_flags
from capture.hw_snapshot import resolve_effective_profiles
from db import (
    get_connection,
    get_db_cache_token,
    get_profiles_for_cases,
    get_test_case_profiles,
    read_cfx_frame_series_bulk,
    read_pm_frame_series_bulk,
    schema_has_author_provenance,
)
import services
from stats import compute_cluster_ci95, compute_latency_stats, compute_pooled_ci95, compute_series_ci95


# --- Domain, Metric & Bucket Specifications (Backed by analysis/metrics.py METRIC_REGISTRY) ---

COMPARE_DOMAINS: dict[str, str] = {
    "OSLTT": "OSLTT Hardware E2E",
    "PRESENTMON": "PresentMon / Frame Pacing",
}

OSLTT_METRIC_ID_MAP: dict[str, str] = {
    "centroid": "osltt_centroid_ms",
    "stock": "osltt_stock_ms",
    "t50": "osltt_t50_ms",
    "t90": "osltt_t90_ms",
}

OSLTT_COMPARE_METRICS: dict[str, str] = {
    k: f"{get_metric_spec(mid).label} ({get_metric_spec(mid).unit})"
    for k, mid in OSLTT_METRIC_ID_MAP.items()
}

OSLTT_BAR_AGGS: dict[str, str] = {
    "geomean": "Geomean",
    "median": "Median",
    "mean": "Mean",
    "p95": "P95",
    "p99": "P99",
}

PM_LINE_METRIC_ID_MAP: dict[str, str] = {
    "display_time": "pm_frametime_display_ms",
    "frametime": "pm_frametime_present_ms",
    "pc_latency": "pm_pc_latency_ms",
    "until_displayed": "pm_until_displayed_ms",
    "render_present": "pm_pc_latency_ms",
}

PM_LINE_METRICS: dict[str, str] = {
    "display_time": f"{get_metric_spec('pm_frametime_display_ms').label} ({get_metric_spec('pm_frametime_display_ms').unit})",
    "frametime": f"{get_metric_spec('pm_frametime_present_ms').label} ({get_metric_spec('pm_frametime_present_ms').unit})",
    "pc_latency": f"{get_metric_spec('pm_pc_latency_ms').label} ({get_metric_spec('pm_pc_latency_ms').unit})",
    "until_displayed": f"{get_metric_spec('pm_until_displayed_ms').label} ({get_metric_spec('pm_until_displayed_ms').unit})",
    "render_present": "Render Present (ms)",
}


def _pm_bar_entry(metric_id: str, label_override: str | None = None) -> dict[str, Any]:
    spec = get_metric_spec(metric_id)
    lbl = label_override or (
        f"{spec.label} ({spec.unit})"
        if spec.unit and f"({spec.unit})" not in spec.label and spec.unit not in spec.label.split()
        else spec.label
    )
    return {
        "metric_id": spec.id,
        "label": lbl,
        "unit": spec.unit,
        "higher_is_better": spec.higher_is_better,
        "direction_hint": spec.direction_hint,
        "decimals": spec.decimals,
    }


PM_BAR_METRICS: dict[str, dict[str, Any]] = {
    "avg_fps": _pm_bar_entry("pm_fps_display", "Avg FPS"),
    "p1_low_fps": _pm_bar_entry("pm_fps_1pct_low_display", "1% Low FPS"),
    "p01_low_fps": _pm_bar_entry("pm_fps_01pct_low_display", "0.1% Low FPS"),
    "avg_display_time": _pm_bar_entry("pm_frametime_display_ms", "Avg Display Time (ms)"),
    "avg_frametime": _pm_bar_entry("pm_frametime_present_ms", "Avg Frametime (ms)"),
    "p95_frametime": _pm_bar_entry("pm_frametime_display_ms", "P95 Frametime (ms)"),
    "p99_frametime": _pm_bar_entry("pm_frametime_display_ms", "P99 Frametime (ms)"),
    "avg_pc_latency": _pm_bar_entry("pm_pc_latency_ms", "Avg PC Latency (ms)"),
    "avg_gpu_busy": _pm_bar_entry("pm_gpu_busy_ms", "GPU Busy (ms)"),
    "gpu_power_w": _pm_bar_entry("pm_gpu_power_w", "GPU Power (W)"),
    "energy_per_frame_mj": _pm_bar_entry("pm_energy_per_frame_mj", "Energy per Frame (mJ/frame)"),
}

VARIANCE_PRESETS: dict[str, tuple[float, ...]] = {
    "tight": (2.0, 4.0, 8.0, 12.0),
    "wide": (2.0, 5.0, 10.0, 20.0),
}

LSHAPE_TAIL_PERCENTILES: tuple[float, ...] = (
    90.0, 91.0, 92.0, 93.0, 94.0, 95.0, 96.0, 97.0, 98.0, 99.0, 99.5, 99.8, 99.9
)
LSHAPE_FULL_PERCENTILES: tuple[float, ...] = (
    1.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 95.0, 98.0, 99.0, 99.5, 99.8, 99.9
)

REFRESH_RATE_GUIDES_HZ: tuple[int, ...] = (540, 360, 240, 144, 120, 90, 60, 30)


@dataclass(frozen=True)
class CompareItem:
    kind: str  # "case" | "run"
    id: int
    label: str = ""
    color: str = ""
    visible: bool = True


def normalize_compare_items(items: Sequence[CompareItem | dict[str, Any]]) -> list[CompareItem]:
    out: list[CompareItem] = []
    for raw in items:
        if isinstance(raw, CompareItem):
            out.append(raw)
        elif isinstance(raw, dict):
            kind = str(raw.get("kind") or "case").strip().lower()
            if kind not in ("case", "run"):
                continue
            out.append(
                CompareItem(
                    kind=kind,
                    id=int(raw["id"]),
                    label=str(raw.get("label") or ""),
                    color=str(raw.get("color") or ""),
                    visible=bool(raw.get("visible", True)),
                )
            )
    return out


# --- In-Memory LRU Caches Keyed by (db_token_prefix, item_kind, item_id, ...) ---

_LRU_LOCK = threading.Lock()
_CANDIDATES_LRU: OrderedDict[tuple[Any, ...], list[dict[str, Any]]] = OrderedDict()
_CANDIDATES_LRU_MAX = 16
_SERIES_LRU: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_SERIES_LRU_MAX = 64
_WF_LRU: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_WF_LRU_MAX = 32


def invalidate_compare_caches() -> None:
    with _LRU_LOCK:
        _CANDIDATES_LRU.clear()
        _SERIES_LRU.clear()
        _WF_LRU.clear()


def _lru_get(cache: OrderedDict[tuple[Any, ...], dict[str, Any]], key: tuple[Any, ...]) -> dict[str, Any] | None:
    with _LRU_LOCK:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _lru_put(
    cache: OrderedDict[tuple[Any, ...], dict[str, Any]],
    key: tuple[Any, ...],
    val: dict[str, Any],
    max_size: int,
) -> None:
    with _LRU_LOCK:
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > max_size:
            cache.popitem(last=False)


def _db_version_key(conn: sqlite3.Connection) -> tuple[Any, ...] | None:
    return get_db_cache_token(conn)


# --- Spike-Preserving Min/Max Downsampling ---


def downsample_xy_minmax(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    max_points: int = 2000,
) -> list[list[float]]:
    """Downsample paired (x, y) 1-D arrays to <= max_points using min/max envelope bucketing.

    Preserves every stutter spike and sharp excursion while keeping WebSocket payloads compact.
    """
    n = min(int(xs.size), int(ys.size))
    if n <= 0:
        return []
    if n <= max_points:
        return [[round(float(xs[i]), 3), round(float(ys[i]), 3)] for i in range(n)]

    n_buckets = max(1, int(max_points) // 2)
    edges = np.linspace(0, n, n_buckets + 1, dtype=np.int64)
    pts: list[list[float]] = []
    for b in range(n_buckets):
        a = int(edges[b])
        c = int(edges[b + 1])
        if c <= a:
            continue
        chunk = ys[a:c]
        i_min = a + int(np.argmin(chunk))
        i_max = a + int(np.argmax(chunk))
        if i_min == i_max:
            pts.append([round(float(xs[i_min]), 3), round(float(ys[i_min]), 3)])
        elif i_min < i_max:
            pts.append([round(float(xs[i_min]), 3), round(float(ys[i_min]), 3)])
            pts.append([round(float(xs[i_max]), 3), round(float(ys[i_max]), 3)])
        else:
            pts.append([round(float(xs[i_max]), 3), round(float(ys[i_max]), 3)])
            pts.append([round(float(xs[i_min]), 3), round(float(ys[i_min]), 3)])
    return pts


# --- 1. Lightweight Library Picker (NEVER touches raw sat_pm_latency or sat_osltt_waveform) ---


def _format_run_time_short(ts: Any) -> str:
    raw = str(ts or "").strip()
    if not raw:
        return "—"
    if "T" in raw:
        date_p, time_p = raw.split("T", 1)
        return f"{date_p[5:]} {time_p[:5]}" if len(date_p) >= 10 else raw[:16]
    return raw[:16]


def list_compare_candidates(
    project_id: int | None = None,
    search: str = "",
) -> list[dict[str, Any]]:
    """Return lightweight Cases expandable into Runs for the Compare Library Picker.

    Strict hot-path isolation: queries only metadata + 1-row-per-capture summary tables
    (`sat_pm_frametime`, `sat_cfx_frametime`) and grouped per-run OSLTT aggregates —
    NEVER scans raw `sat_pm_latency` frames or `sat_osltt_waveform` blobs.
    """
    pid_filter = int(project_id) if project_id is not None else None
    base_list: list[dict[str, Any]] | None = None

    with get_connection() as conn:
        token = get_db_cache_token(conn)
        cache_key = (token, pid_filter) if token is not None else None
        if cache_key is not None:
            with _LRU_LOCK:
                cached = _CANDIDATES_LRU.get(cache_key)
                if cached is not None:
                    _CANDIDATES_LRU.move_to_end(cache_key)
                    base_list = cached

        if base_list is None:
            where_sql = "WHERE tc.project_id = ?" if pid_filter is not None else ""
            params: tuple[Any, ...] = (pid_filter,) if pid_filter is not None else ()

            has_tc_author = schema_has_author_provenance(conn, "test_case")
            has_run_author = schema_has_author_provenance(conn, "test_run")
            tc_author_sel = "ha.display_name AS author_name," if has_tc_author else "NULL AS author_name,"
            tc_author_join = "LEFT JOIN hub_author ha ON ha.author_id = tc.author_id" if has_tc_author else ""
            case_rows = conn.execute(
                f"""
                SELECT tc.*,
                       {tc_author_sel}
                       p.name AS project_name,
                       a.title AS app_title,
                       a.executable_name AS app_executable,
                       COALESCE(av.version_label, a.version) AS app_version,
                       av.version_label AS app_version_label,
                       ap.name AS app_preset_name,
                       ap.settings_json AS app_settings_json,
                       sc.name AS scene_name,
                       sc.load_profile AS scene_load_profile,
                       sc.route_notes AS scene_route_notes,
                       d.model AS display_model,
                       sp.cpu AS system_cpu,
                       sp.gpu AS system_gpu,
                       os.type AS os_type,
                       os.version AS os_version
                FROM test_case tc
                {tc_author_join}
                JOIN project p ON p.id = tc.project_id
                JOIN application a ON a.id = tc.application_id
                LEFT JOIN application_version av ON av.id = tc.application_version_id
                LEFT JOIN application_presets ap ON ap.id = tc.application_preset_id
                LEFT JOIN application_scene sc ON sc.id = tc.scene_id
                LEFT JOIN display d ON d.id = tc.display_id
                LEFT JOIN system_profile sp ON sp.id = tc.system_profile_id
                LEFT JOIN operating_system os ON os.id = tc.operating_system_id
                {where_sql}
                ORDER BY p.ts_last_modified DESC, p.id DESC, tc.id ASC;
                """,
                params,
            ).fetchall()

            case_ids = [int(r["id"]) for r in case_rows]
            if not case_ids:
                base_list = []
            else:
                stacks_by_case = services._load_tech_stacks_for_cases(conn, case_ids)
                profiles_by_case = get_profiles_for_cases(conn, case_ids)
                runs_by_case: dict[int, list[dict[str, Any]]] = defaultdict(list)
                all_run_ids: list[int] = []
                run_author_sel = (
                    "tr.author_id, rha.display_name AS author_name"
                    if has_run_author
                    else "NULL AS author_id, NULL AS author_name"
                )
                run_author_join = (
                    "LEFT JOIN hub_author rha ON rha.author_id = tr.author_id"
                    if has_run_author
                    else ""
                )
                for i in range(0, len(case_ids), 500):
                    chunk = case_ids[i : i + 500]
                    ph = ", ".join("?" for _ in chunk)
                    for rr in conn.execute(
                        f"""
                        SELECT tr.id, tr.test_case_id, tr.title, tr.run_timestamp, tr.note,
                               {run_author_sel}
                        FROM test_run tr
                        {run_author_join}
                        WHERE tr.test_case_id IN ({ph})
                        ORDER BY tr.test_case_id ASC, tr.id ASC;
                        """,
                        chunk,
                    ):
                        rid = int(rr["id"])
                        runs_by_case[int(rr["test_case_id"])].append(dict(rr))
                        all_run_ids.append(rid)

                run_meta_extra: dict[int, dict[str, Any]] = defaultdict(
                    lambda: {
                        "osltt_shots": 0,
                        "geomean": None,
                        "log_sum": 0.0,
                        "log_cnt": 0,
                        "pm_frames": 0,
                        "has_waveforms": False,
                        "has_cfx": False,
                    }
                )

                for i in range(0, len(all_run_ids), 500):
                    chunk = all_run_ids[i : i + 500]
                    ph = ", ".join("?" for _ in chunk)

                    # Grouped 1-row-per-run OSLTT aggregate (never fetches raw per-shot rows or blobs)
                    try:
                        o_rows = conn.execute(
                            f"""
                            SELECT lrc.test_run_id,
                                   COUNT(*) AS valid_shots,
                                   SUM(CASE WHEN s.total_system_input_lag_ms > 0 THEN LN(s.total_system_input_lag_ms) ELSE 0.0 END) AS log_sum,
                                   SUM(CASE WHEN s.total_system_input_lag_ms > 0 THEN 1 ELSE 0 END) AS log_cnt,
                                   MAX(CASE WHEN s.t_centroid_ms IS NOT NULL OR s.t50_ms IS NOT NULL THEN 1 ELSE 0 END) AS has_wf
                            FROM lnk_run_capture lrc
                            JOIN sat_osltt_latency s ON s.capture_id = lrc.capture_id
                            WHERE lrc.test_run_id IN ({ph}) AND s.is_excluded = 0
                            GROUP BY lrc.test_run_id;
                            """,
                            chunk,
                        ).fetchall()
                        used_ln = True
                    except sqlite3.OperationalError:
                        o_rows = conn.execute(
                            f"""
                            SELECT lrc.test_run_id,
                                   COUNT(*) AS valid_shots,
                                   AVG(s.total_system_input_lag_ms) AS avg_ms,
                                   MAX(CASE WHEN s.t_centroid_ms IS NOT NULL OR s.t50_ms IS NOT NULL THEN 1 ELSE 0 END) AS has_wf
                            FROM lnk_run_capture lrc
                            JOIN sat_osltt_latency s ON s.capture_id = lrc.capture_id
                            WHERE lrc.test_run_id IN ({ph}) AND s.is_excluded = 0
                            GROUP BY lrc.test_run_id;
                            """,
                            chunk,
                        ).fetchall()
                        used_ln = False

                    for r in o_rows:
                        info = run_meta_extra[int(r["test_run_id"])]
                        info["osltt_shots"] = int(r["valid_shots"] or 0)
                        info["has_waveforms"] = bool(r["has_wf"])
                        if used_ln:
                            lc = int(r["log_cnt"] or 0)
                            ls = float(r["log_sum"] or 0.0)
                            info["log_cnt"] = lc
                            info["log_sum"] = ls
                            info["geomean"] = math.exp(ls / lc) if lc > 0 else None
                        else:
                            info["geomean"] = float(r["avg_ms"]) if r["avg_ms"] is not None else None

                    # PresentMon frame count strictly via 1-row-per-capture sat_pm_frametime
                    for r in conn.execute(
                        f"""
                        SELECT lrc.test_run_id, COALESCE(SUM(ft.total_frames), 0) AS pm_frames
                        FROM lnk_run_capture lrc
                        JOIN sat_pm_frametime ft ON ft.capture_id = lrc.capture_id
                        WHERE lrc.test_run_id IN ({ph})
                        GROUP BY lrc.test_run_id;
                        """,
                        chunk,
                    ):
                        run_meta_extra[int(r["test_run_id"])]["pm_frames"] = int(r["pm_frames"] or 0)

                    # CapFrameX presence strictly via 1-row-per-capture sat_cfx_frametime
                    for r in conn.execute(
                        f"""
                        SELECT DISTINCT lrc.test_run_id
                        FROM lnk_run_capture lrc
                        JOIN sat_cfx_frametime ft ON ft.capture_id = lrc.capture_id
                        WHERE lrc.test_run_id IN ({ph});
                        """,
                        chunk,
                    ):
                        run_meta_extra[int(r["test_run_id"])]["has_cfx"] = True

                built: list[dict[str, Any]] = []
                for r in case_rows:
                    cid = int(r["id"])
                    c_runs = runs_by_case.get(cid, [])
                    if not c_runs:
                        continue
                    tc = dict(r)
                    app_t = str(tc.get("app_title") or "Unknown")
                    preset_t = str(tc.get("app_preset_name") or "").strip()
                    tc["tested_app"] = f"{app_t} ({preset_t})" if preset_t else app_t
                    services._attach_component_profiles_summary(tc, profiles_by_case.get(cid, {}))
                    services._attach_stack_summary(tc, stacks_by_case.get(cid, []))

                    runs_out: list[dict[str, Any]] = []
                    tot_osltt = 0
                    tot_pm = 0
                    any_wf = False
                    case_log_sum = 0.0
                    case_log_cnt = 0
                    run_gms: list[float] = []
                    for idx, rm in enumerate(c_runs, start=1):
                        rid = int(rm["id"])
                        extra = run_meta_extra[rid]
                        o_n = int(extra["osltt_shots"])
                        pm_n = int(extra["pm_frames"])
                        has_wf = bool(extra["has_waveforms"])
                        tot_osltt += o_n
                        tot_pm += pm_n
                        if has_wf:
                            any_wf = True
                        case_log_sum += float(extra["log_sum"])
                        case_log_cnt += int(extra["log_cnt"])
                        if extra["geomean"] is not None:
                            run_gms.append(float(extra["geomean"]))
                        runs_out.append(
                            {
                                "id": rid,
                                "case_id": cid,
                                "project_id": int(tc["project_id"]),
                                "project_name": str(tc.get("project_name") or f"Project #{tc['project_id']}"),
                                "index": idx,
                                "title": str(rm.get("title") or f"Run {idx}"),
                                "note": rm.get("note"),
                                "author_id": rm.get("author_id"),
                                "author_name": rm.get("author_name"),
                                "time_str": _format_run_time_short(rm.get("run_timestamp")),
                                "run_timestamp": str(rm.get("run_timestamp") or ""),
                                "geomean": extra["geomean"],
                                "stddev": None,
                                "osltt_shots": o_n,
                                "pm_frames": pm_n,
                                "has_waveforms": has_wf,
                                "has_cfx": bool(extra["has_cfx"]),
                            }
                        )

                    case_gm = (
                        math.exp(case_log_sum / case_log_cnt)
                        if case_log_cnt > 0
                        else (float(np.mean(run_gms)) if run_gms else None)
                    )
                    built.append(
                        {
                            "id": cid,
                            "author_id": tc.get("author_id"),
                            "author_name": tc.get("author_name"),
                            "project_id": int(tc["project_id"]),
                            "project_name": str(tc.get("project_name") or f"Project #{tc['project_id']}"),
                            "application_id": tc.get("application_id"),
                            "app_title": tc.get("app_title"),
                            "app_executable": tc.get("app_executable"),
                            "app_version": tc.get("app_version"),
                            "app_version_label": tc.get("app_version_label"),
                            "application_version_id": tc.get("application_version_id"),
                            "application_preset_id": tc.get("application_preset_id"),
                            "app_preset_name": tc.get("app_preset_name"),
                            "app_settings_json": tc.get("app_settings_json"),
                            "setting_overrides_json": tc.get("setting_overrides_json"),
                            "tested_app": tc["tested_app"],
                            "scene_id": tc.get("scene_id"),
                            "scene_name": tc.get("scene_name"),
                            "scene_load_profile": tc.get("scene_load_profile"),
                            "scene_route_notes": tc.get("scene_route_notes"),
                            "system_profile_id": tc.get("system_profile_id"),
                            "system_cpu": tc.get("system_cpu"),
                            "system_gpu": tc.get("system_gpu"),
                            "operating_system_id": tc.get("operating_system_id"),
                            "os_type": tc.get("os_type"),
                            "os_version": tc.get("os_version"),
                            "gpu_driver_version": tc.get("gpu_driver_version"),
                            "component_profiles": tc.get("component_profiles") or {},
                            "component_profile_ids": tc.get("component_profile_ids") or {},
                            "component_profile_badges": tc.get("component_profile_badges") or {},
                            "component_profiles_summary": tc.get("component_profiles_summary") or "",
                            "resolved_profiles": tc.get("resolved_profiles") or {},
                            "profile_interactions": tc.get("profile_interactions") or [],
                            "display_id": tc.get("display_id"),
                            "display_model": tc.get("display_model"),
                            "tested_resolution_w": tc.get("tested_resolution_w"),
                            "tested_resolution_h": tc.get("tested_resolution_h"),
                            "tested_v_sync_condition": tc.get("tested_v_sync_condition"),
                            "tested_v_sync_provider": tc.get("tested_v_sync_provider"),
                            "input_stimulus": tc.get("input_stimulus"),
                            "input_action": tc.get("input_action"),
                            "created_via": tc.get("created_via"),
                            "is_baseline": bool(tc.get("is_baseline")),
                            "updated_at": tc.get("updated_at"),
                            "fg_technology": tc.get("fg_technology"),
                            "fg_mode": tc.get("fg_mode"),
                            "fg_multiplier": tc.get("fg_multiplier"),
                            "fg_target_fps": tc.get("fg_target_fps"),
                            "fg_app_version": tc.get("fg_app_version"),
                            "fg_model_version": tc.get("fg_model_version"),
                            "fg_quality_preset": tc.get("fg_quality_preset"),
                            "fg_extra_params": tc.get("fg_extra_params"),
                            "tech_config_ids": tc.get("tech_config_ids") or [],
                            "tech_stack_key": tc.get("tech_stack_key") or "",
                            "tech_stack": tc.get("tech_stack") or [],
                            "upscaling_stages": tc.get("upscaling_stages") or [],
                            "denoiser_stages": tc.get("denoiser_stages") or [],
                            "tested_latency_reduction_tech": tc.get("tested_latency_reduction_tech"),
                            "tested_framerate_cap": tc.get("tested_framerate_cap"),
                            "tested_framerate_cap_provider": tc.get("tested_framerate_cap_provider"),
                            "tested_refresh_rate_hz": tc.get("tested_refresh_rate_hz"),
                            "tested_vrr_condition": tc.get("tested_vrr_condition"),
                            "has_frame_gen": bool(tc.get("has_frame_gen")),
                            "run_count": len(runs_out),
                            "osltt_shots": tot_osltt,
                            "pm_frames": tot_pm,
                            "has_waveforms": any_wf,
                            "stats": {"geomean": case_gm, "n": tot_osltt},
                            "stage_stats": {},
                            "runs": runs_out,
                            "run_summaries": runs_out,
                        }
                    )
                base_list = built

            if cache_key is not None:
                with _LRU_LOCK:
                    _CANDIDATES_LRU[cache_key] = base_list
                    while len(_CANDIDATES_LRU) > _CANDIDATES_LRU_MAX:
                        _CANDIDATES_LRU.popitem(last=False)

    def _clone_candidate(tc: dict[str, Any]) -> dict[str, Any]:
        c = dict(tc)
        c["runs"] = [dict(r) for r in (tc.get("runs") or ())]
        c["stats"] = dict(tc.get("stats") or {})
        return c

    q = (search or "").strip().lower()
    if not q:
        return [_clone_candidate(tc) for tc in base_list]

    filtered: list[dict[str, Any]] = []
    for tc in base_list:
        tech_names = [str(s.get("technology_name") or "") for s in (tc.get("tech_stack") or [])]
        cap_tok = format_cap(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"))
        vs_tok = format_vsync_label(tc.get("tested_v_sync_condition"), tc.get("tested_v_sync_provider"))
        vrr_raw = tc.get("tested_vrr_condition")
        vrr_tok = "" if vrr_raw is None else ("VRR ON" if bool(vrr_raw) else "VRR OFF")
        hz_raw = tc.get("tested_refresh_rate_hz")
        hz_tok = f"{float(hz_raw):g}Hz" if hz_raw not in (None, "") else ""
        haystack = " ".join(
            [
                f"#{tc['id']}",
                str(tc["id"]),
                str(tc.get("project_name") or ""),
                str(tc.get("app_title") or ""),
                str(tc.get("tested_app") or ""),
                str(tc.get("app_preset_name") or ""),
                str(tc.get("app_version_label") or tc.get("app_version") or ""),
                str(tc.get("gpu_driver_version") or ""),
                str(tc.get("fg_technology") or ""),
                " ".join(tech_names),
                str(tc.get("tested_latency_reduction_tech") or ""),
                cap_tok,
                vs_tok,
                vrr_tok,
                hz_tok,
                str(tc.get("scene_name") or ""),
                str(tc.get("component_profiles_summary") or ""),
                " ".join(str(v) for v in (tc.get("component_profile_badges") or {}).values()),
                str(tc.get("display_model") or ""),
                str(tc.get("author_name") or ""),
                " ".join(r.get("title") or "" for r in (tc.get("runs") or [])),
                " ".join(str(r.get("note") or "") for r in (tc.get("runs") or [])),
            ]
        ).lower()
        if q in haystack:
            filtered.append(_clone_candidate(tc))
    return filtered


# --- Internal On-Demand Per-Item Data Loader (LRU Cached) ---


def _resolve_item_runs(conn: sqlite3.Connection, item: CompareItem) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (item_meta, list_of_run_rows) for either a Case or a single Run."""
    if item.kind == "case":
        tc = conn.execute(
            """
            SELECT tc.id, tc.project_id, p.name AS project_name,
                   a.title AS app_title, ap.name AS app_preset_name,
                   sc.name AS scene_name
            FROM test_case tc
            JOIN project p ON p.id = tc.project_id
            JOIN application a ON a.id = tc.application_id
            LEFT JOIN application_presets ap ON ap.id = tc.application_preset_id
            LEFT JOIN application_scene sc ON sc.id = tc.scene_id
            WHERE tc.id = ?;
            """,
            (int(item.id),),
        ).fetchone()
        if not tc:
            return ({"exists": False, "default_label": item.label or f"Case #{item.id}"}, [])
        runs = [
            dict(r)
            for r in conn.execute(
                "SELECT id, title, run_timestamp FROM test_run WHERE test_case_id = ? ORDER BY id ASC;",
                (int(item.id),),
            ).fetchall()
        ]
        app_lbl = f"{tc['app_title']} ({tc['app_preset_name']})" if tc["app_preset_name"] else str(tc["app_title"])
        sc_name = str(tc["scene_name"] or "").strip()
        sc_bit = f" · {sc_name}" if sc_name else ""
        linked_profs = get_test_case_profiles(conn, int(tc["id"]))
        resolved = resolve_effective_profiles(linked_profs)
        prof_summary = str(resolved.get("summary_badge") or "").strip()
        eff_ram = (resolved.get("effective") or {}).get("ram_mts")
        nom_ram = (resolved.get("nominal") or {}).get("ram_mts")
        if eff_ram and nom_ram and eff_ram != nom_ram:
            prof_summary = f"{prof_summary} (Eff {eff_ram} MT/s)" if prof_summary else f"Eff {eff_ram} MT/s"
        prof_bit = f" · {prof_summary}" if prof_summary else ""
        return (
            {
                "exists": True,
                "case_id": int(tc["id"]),
                "project_id": int(tc["project_id"]),
                "project_name": str(tc["project_name"]),
                "default_label": item.label or f"Case #{tc['id']} · {app_lbl}{sc_bit}{prof_bit}",
                "component_profiles": linked_profs,
                "resolved_profiles": resolved,
            },
            runs,
        )

    rr = conn.execute(
        """
        SELECT tr.id, tr.test_case_id, tr.title, tr.run_timestamp,
               tc.project_id, p.name AS project_name
        FROM test_run tr
        JOIN test_case tc ON tc.id = tr.test_case_id
        JOIN project p ON p.id = tc.project_id
        WHERE tr.id = ?;
        """,
        (int(item.id),),
    ).fetchone()
    if not rr:
        return ({"exists": False, "default_label": item.label or f"Run #{item.id}"}, [])
    return (
        {
            "exists": True,
            "case_id": int(rr["test_case_id"]),
            "project_id": int(rr["project_id"]),
            "project_name": str(rr["project_name"]),
            "default_label": item.label or str(rr["title"] or f"Run #{rr['id']}"),
        },
        [{"id": int(rr["id"]), "title": str(rr["title"] or f"Run #{rr['id']}"), "run_timestamp": str(rr["run_timestamp"] or "")}],
    )


def _load_item_osltt_series(conn: sqlite3.Connection, item: CompareItem) -> dict[str, Any]:
    """Load per-run OSLTT arrays for a Case or Run (LRU-cached by db version)."""
    ver_key = _db_version_key(conn)
    cache_key = (ver_key, "OSLTT", item.kind, int(item.id)) if ver_key is not None else None
    if cache_key is not None:
        hit = _lru_get(_SERIES_LRU, cache_key)
        if hit is not None:
            return hit

    meta, runs = _resolve_item_runs(conn, item)
    run_ids = [int(r["id"]) for r in runs]
    per_run: list[dict[str, Any]] = []

    if run_ids:
        ph = ", ".join("?" for _ in run_ids)
        rows_by_run: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        cur = conn.cursor()
        cur.row_factory = None
        for rid, stock, cent, t50, t90 in cur.execute(
            f"""
            SELECT lrc.test_run_id,
                   s.total_system_input_lag_ms,
                   s.t_centroid_ms,
                   s.t50_ms,
                   s.t90_ms
            FROM lnk_run_capture lrc
            JOIN sat_osltt_latency s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph}) AND s.is_excluded = 0
            ORDER BY lrc.test_run_id ASC, s.shot_number ASC, s.id ASC;
            """,
            run_ids,
        ):
            rows_by_run[int(rid)].append((stock, cent, t50, t90))

        for r in runs:
            rid = int(r["id"])
            r_rows = rows_by_run.get(rid, [])
            if not r_rows:
                continue
            stock_arr = np.array([float(x[0]) for x in r_rows if x[0] is not None], dtype=np.float64)
            cent_arr = np.array([float(x[1]) for x in r_rows if x[1] is not None], dtype=np.float64)
            t50_arr = np.array([float(x[2]) for x in r_rows if x[2] is not None], dtype=np.float64)
            t90_arr = np.array([float(x[3]) for x in r_rows if x[3] is not None], dtype=np.float64)
            per_run.append(
                {
                    "run_id": rid,
                    "title": r["title"],
                    "stock": stock_arr,
                    "centroid": cent_arr,
                    "t50": t50_arr,
                    "t90": t90_arr,
                }
            )

    payload = {"meta": meta, "runs": per_run}
    if cache_key is not None:
        _lru_put(_SERIES_LRU, cache_key, payload, _SERIES_LRU_MAX)
    return payload


def _load_item_pm_series(conn: sqlite3.Connection, item: CompareItem) -> dict[str, Any]:
    """Load per-run PresentMon/CapFrameX frame arrays + frametime summaries (LRU-cached by db version)."""
    ver_key = _db_version_key(conn)
    cache_key = (ver_key, "PRESENTMON", item.kind, int(item.id)) if ver_key is not None else None
    if cache_key is not None:
        hit = _lru_get(_SERIES_LRU, cache_key)
        if hit is not None:
            return hit

    meta, runs = _resolve_item_runs(conn, item)
    run_ids = [int(r["id"]) for r in runs]
    per_run: list[dict[str, Any]] = []

    if run_ids:
        ph = ", ".join("?" for _ in run_ids)
        ft_by_run: dict[int, dict[str, Any]] = {}
        for r in conn.execute(
            f"""
            SELECT lrc.test_run_id, s.*
            FROM lnk_run_capture lrc
            JOIN sat_pm_frametime s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph});
            """,
            run_ids,
        ):
            ft_by_run[int(r["test_run_id"])] = dict(r)

        cfx_ft_by_run: dict[int, dict[str, Any]] = {}
        for r in conn.execute(
            f"""
            SELECT lrc.test_run_id, s.*
            FROM lnk_run_capture lrc
            JOIN sat_cfx_frametime s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph});
            """,
            run_ids,
        ):
            cfx_ft_by_run[int(r["test_run_id"])] = dict(r)

        # 1-row-per-capture HW telemetry summaries for GPU Power & Energy/Frame (lazy, Compare-only)
        hw_by_run: dict[int, dict[str, Any]] = {}
        for r in conn.execute(
            f"""
            SELECT lrc.test_run_id, s.avg_gpu_power_w, s.avg_gpu_load_pct, s.avg_gpu_clock_mhz
            FROM lnk_run_capture lrc
            JOIN sat_pm_hw_telemetry s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph});
            """,
            run_ids,
        ):
            hw_by_run[int(r["test_run_id"])] = dict(r)
        for r in conn.execute(
            f"""
            SELECT lrc.test_run_id, s.avg_gpu_power_w,
                   s.avg_gpu_core_load_pct AS avg_gpu_load_pct,
                   s.avg_gpu_core_clock_mhz AS avg_gpu_clock_mhz
            FROM lnk_run_capture lrc
            JOIN sat_cfx_hw_telemetry s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph});
            """,
            run_ids,
        ):
            rid_h = int(r["test_run_id"])
            if rid_h not in hw_by_run or hw_by_run[rid_h].get("avg_gpu_power_w") is None:
                hw_by_run[rid_h] = dict(r)

        # Full per-frame compressed frametime & display-time series (prefers PresentMon over CapFrameX)
        ft_series_by_run: dict[int, dict[str, Any]] = {}
        for r in conn.execute(
            f"""
            SELECT lrc.test_run_id, hc.source_system, s.frame_count, s.encoding, s.presents_blob, s.display_blob
            FROM lnk_run_capture lrc
            JOIN hub_capture hc ON hc.id = lrc.capture_id
            JOIN sat_frametime_series s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph})
            ORDER BY CASE WHEN hc.source_system = 'PRESENTMON' THEN 0 ELSE 1 END ASC, s.capture_id DESC;
            """,
            run_ids,
        ):
            rid_k = int(r["test_run_id"])
            if rid_k not in ft_series_by_run:
                ft_series_by_run[rid_k] = dict(r)

        # Fetch compressed PresentMon frame series ONLY for these specific compare runs via series_store
        pm_run_caps: dict[int, list[int]] = defaultdict(list)
        cfx_run_caps: dict[int, list[int]] = defaultdict(list)
        for row in conn.execute(
            f"""
            SELECT lrc.test_run_id, lrc.capture_id, hc.source_system
            FROM lnk_run_capture lrc
            JOIN hub_capture hc ON hc.id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph})
              AND hc.source_system IN ('PRESENTMON', 'CAPFRAMEX')
            ORDER BY lrc.test_run_id ASC, lrc.capture_id ASC;
            """,
            run_ids,
        ):
            src_s = str(row["source_system"]).upper()
            if src_s == "PRESENTMON":
                pm_run_caps[int(row["test_run_id"])].append(int(row["capture_id"]))
            else:
                cfx_run_caps[int(row["test_run_id"])].append(int(row["capture_id"]))

        all_pm_cap_ids = sorted({cid for cids in pm_run_caps.values() for cid in cids})
        pm_series_by_cap = read_pm_frame_series_bulk(
            conn,
            all_pm_cap_ids,
            columns=(
                "frame_idx",
                "time_in_seconds",
                "pc_latency_ms",
                "until_displayed_ms",
                "render_present_latency_ms",
                "click_to_photon_ms",
                "all_input_to_photon_ms",
                "is_excluded",
            ),
        )

        # Fallback to CapFrameX frame series only for runs lacking PresentMon frame series
        missing_pm_rids = [
            rid
            for rid in run_ids
            if not any(pm_series_by_cap.get(cid) for cid in pm_run_caps.get(rid, ()))
        ]
        all_cfx_cap_ids = sorted(
            {cid for rid in missing_pm_rids for cid in cfx_run_caps.get(rid, ())}
        )
        cfx_series_by_cap = read_cfx_frame_series_bulk(
            conn,
            all_cfx_cap_ids,
            columns=("frame_idx", "pc_latency_ms", "until_displayed_ms", "until_render_complete_ms", "is_excluded"),
        )

        def _merge_run_series(
            cap_ids: Sequence[int],
            by_cap: dict[int, dict[str, np.ndarray]],
            col_names: Sequence[str],
        ) -> dict[str, np.ndarray] | None:
            chunks: dict[str, list[np.ndarray]] = {k: [] for k in col_names}
            has_any = False
            for cid in cap_ids:
                sc = by_cap.get(cid)
                if not sc or "frame_idx" not in sc:
                    continue
                n_r = int(sc["frame_idx"].shape[0])
                if n_r == 0:
                    continue
                ex = sc.get("is_excluded")
                keep = (ex == 0) if ex is not None else np.ones(n_r, dtype=bool)
                n_k = int(np.count_nonzero(keep))
                if n_k == 0:
                    continue
                has_any = True
                for k in col_names:
                    arr = sc.get(k)
                    if arr is not None:
                        chunks[k].append(arr[keep])
                    elif k == "frame_idx":
                        chunks[k].append(np.arange(n_k, dtype=np.int64))
                    else:
                        chunks[k].append(np.full(n_k, np.nan, dtype=np.float64))
            if not has_any:
                return None
            merged = {
                k: (
                    np.concatenate(chunks[k]).astype(np.int64 if k == "frame_idx" else np.float64, copy=False)
                )
                for k in col_names
            }
            order = np.argsort(merged["frame_idx"], kind="mergesort")
            return {k: v[order] for k, v in merged.items()}

        pm_cols_needed = (
            "frame_idx",
            "time_in_seconds",
            "pc_latency_ms",
            "until_displayed_ms",
            "render_present_latency_ms",
            "click_to_photon_ms",
            "all_input_to_photon_ms",
        )
        cfx_cols_needed = ("frame_idx", "pc_latency_ms", "until_displayed_ms", "until_render_complete_ms")

        for r in runs:
            rid = int(r["id"])
            ft_row = ft_by_run.get(rid) or cfx_ft_by_run.get(rid)
            hw_row = hw_by_run.get(rid)
            ft_s_rec = ft_series_by_run.get(rid)
            pm_data = _merge_run_series(pm_run_caps.get(rid, ()), pm_series_by_cap, pm_cols_needed)
            cfx_data = (
                _merge_run_series(cfx_run_caps.get(rid, ()), cfx_series_by_cap, cfx_cols_needed)
                if pm_data is None
                else None
            )

            if pm_data is None and cfx_data is None and not ft_row and not ft_s_rec and not hw_row:
                continue

            entry: dict[str, Any] = {
                "run_id": rid,
                "title": r["title"],
                "ft_summary": ft_row,
                "hw_summary": hw_row,
                "duration_s": 0.0,
                "series": {},
            }

            # 1. Preferred: true 100% per-frame series from sat_frametime_series
            if ft_s_rec is not None:
                enc = str(ft_s_rec.get("encoding") or FRAMETIME_SERIES_ENCODING)
                pres_arr = decode_float32_series(ft_s_rec.get("presents_blob"), enc)
                if pres_arr.size > 0:
                    pres_t = cumulative_seconds(pres_arr)
                    entry["series"]["frametime"] = (pres_t, pres_arr)
                    entry["duration_s"] = max(entry["duration_s"], float(pres_t[-1]))
                disp_arr = decode_float32_series(ft_s_rec.get("display_blob"), enc)
                if disp_arr.size > 0:
                    disp_t = cumulative_seconds(disp_arr)
                    entry["series"]["display_time"] = (disp_t, disp_arr)
                    entry["duration_s"] = max(entry["duration_s"], float(disp_t[-1]))

            if pm_data is not None:
                fi = pm_data["frame_idx"]
                ts_raw = pm_data["time_in_seconds"]
                valid_ts_mask = np.isfinite(ts_raw)
                t0 = float(np.nanmin(ts_raw)) if np.any(valid_ts_mask) else 0.0
                rel_t = ts_raw - t0 if np.any(valid_ts_mask) else np.arange(fi.size, dtype=np.float64) * 0.01
                entry["duration_s"] = max(entry["duration_s"], float(np.nanmax(rel_t)) if rel_t.size else 0.0)

                # Legacy fallback Frametime when sat_frametime_series is absent
                if "frametime" not in entry["series"] and ts_raw.size >= 2 and np.any(valid_ts_mask):
                    df = np.diff(fi)
                    dt_pres = np.diff(ts_raw) * 1000.0
                    valid_pair = valid_ts_mask[:-1] & valid_ts_mask[1:] & (df > 0) & (dt_pres > 0.0)
                    contig = valid_pair & (df == 1) & (dt_pres < 2000.0)
                    if np.count_nonzero(contig) >= 10:
                        entry["series"]["frametime"] = (rel_t[1:][contig], dt_pres[contig])
                    else:
                        # Sparse PC-latency capture: normalize elapsed time by Δframe_idx so multi-frame gaps don't fake stutters
                        norm_ms = np.where(df > 0, dt_pres / np.maximum(df, 1), np.nan)
                        keep_s = valid_pair & (norm_ms > 0.0) & (norm_ms < 2000.0)
                        if np.any(keep_s):
                            entry["series"]["frametime"] = (rel_t[1:][keep_s], norm_ms[keep_s])

                # Legacy fallback Display Time when sat_frametime_series is absent (guards against sparse frame gaps!)
                ud_raw = pm_data["until_displayed_ms"]
                if "display_time" not in entry["series"]:
                    both_valid = valid_ts_mask & np.isfinite(ud_raw)
                    if np.count_nonzero(both_valid) >= 2:
                        fi_b = fi[both_valid]
                        t_disp_b = ts_raw[both_valid] + ud_raw[both_valid] / 1000.0
                        df_b = np.diff(fi_b)
                        dt_disp_b = np.diff(t_disp_b) * 1000.0
                        td_rel_b = t_disp_b[1:] - float(t_disp_b[0])
                        valid_d = (df_b > 0) & (dt_disp_b > 0.0)
                        contig_d = valid_d & (df_b == 1) & (dt_disp_b < 2000.0)
                        if np.count_nonzero(contig_d) >= 10:
                            entry["series"]["display_time"] = (td_rel_b[contig_d], dt_disp_b[contig_d])
                            entry["duration_s"] = max(entry["duration_s"], float(td_rel_b[contig_d][-1]))
                        else:
                            norm_d = np.where(df_b > 0, dt_disp_b / np.maximum(df_b, 1), np.nan)
                            keep_d = valid_d & (norm_d > 0.0) & (norm_d < 2000.0)
                            if np.any(keep_d):
                                entry["series"]["display_time"] = (td_rel_b[keep_d], norm_d[keep_d])
                                entry["duration_s"] = max(entry["duration_s"], float(td_rel_b[keep_d][-1]))

                # PC Latency (prefer pc_latency_ms, fallback to click_to_photon / all_input)
                pc_vals = pm_data["pc_latency_ms"]
                if not np.any(np.isfinite(pc_vals)):
                    ctp = pm_data["click_to_photon_ms"]
                    aip = pm_data["all_input_to_photon_ms"]
                    pc_vals = np.where(np.isfinite(ctp), ctp, aip)
                pc_m = np.isfinite(pc_vals) & np.isfinite(rel_t)
                if np.any(pc_m):
                    entry["series"]["pc_latency"] = (rel_t[pc_m], pc_vals[pc_m])

                ud_m = np.isfinite(ud_raw) & np.isfinite(rel_t)
                if np.any(ud_m):
                    entry["series"]["until_displayed"] = (rel_t[ud_m], ud_raw[ud_m])

                rp_raw = pm_data["render_present_latency_ms"]
                rp_m = np.isfinite(rp_raw) & np.isfinite(rel_t)
                if np.any(rp_m):
                    entry["series"]["render_present"] = (rel_t[rp_m], rp_raw[rp_m])
            elif cfx_data is not None:
                avg_ft = float((ft_row or {}).get("avg_ms_between_presents") or 10.0)
                n_cfx = int(cfx_data["frame_idx"].size)
                idx_t = np.arange(n_cfx, dtype=np.float64) * (avg_ft / 1000.0)
                entry["duration_s"] = float(idx_t[-1]) if idx_t.size else 0.0
                pc_raw = cfx_data["pc_latency_ms"]
                pc_m = np.isfinite(pc_raw)
                if np.any(pc_m):
                    entry["series"]["pc_latency"] = (idx_t[pc_m], pc_raw[pc_m])
                ud_vals = cfx_data["until_displayed_ms"]
                ud_m = np.isfinite(ud_vals)
                if np.any(ud_m):
                    entry["series"]["until_displayed"] = (idx_t[ud_m], ud_vals[ud_m])

            per_run.append(entry)

    payload = {"meta": meta, "runs": per_run}
    if cache_key is not None:
        _lru_put(_SERIES_LRU, cache_key, payload, _SERIES_LRU_MAX)
    return payload


def _extract_metric_runs(
    conn: sqlite3.Connection,
    item: CompareItem,
    domain: str,
    metric: str,
) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray]]]:
    """Return (meta, [(x_arr, y_arr), ...]) strictly per run for domain/metric."""
    dom = str(domain or "OSLTT").upper()
    if dom == "OSLTT":
        loaded = _load_item_osltt_series(conn, item)
        m_key = metric if metric in OSLTT_COMPARE_METRICS else "centroid"
        out_runs: list[tuple[np.ndarray, np.ndarray]] = []
        for r in loaded["runs"]:
            arr = r.get(m_key)
            if arr is not None and arr.size > 0:
                xs = np.arange(1, arr.size + 1, dtype=np.float64)
                out_runs.append((xs, arr))
        return loaded["meta"], out_runs

    loaded = _load_item_pm_series(conn, item)
    m_key = metric if metric in PM_LINE_METRICS else "display_time"
    out_runs = []
    for r in loaded["runs"]:
        pair = r["series"].get(m_key)
        if pair is None and m_key == "display_time":
            pair = r["series"].get("frametime")
        if pair is not None and pair[1].size > 0:
            out_runs.append(pair)
    return loaded["meta"], out_runs


# --- 2. Bar Chart Summary ---


def compute_compare_bars(
    items: Sequence[CompareItem | dict[str, Any]],
    domain: str = "OSLTT",
    metric: str = "centroid",
    *,
    agg: str = "geomean",
    sort_best_first: bool = False,
) -> dict[str, Any]:
    """Compute bar chart summary values + 95% CIs across any mix of Cases and Runs."""
    norm_items = [it for it in normalize_compare_items(items) if it.visible]
    dom = str(domain or "OSLTT").upper()
    bars: list[dict[str, Any]] = []

    with get_connection() as conn:
        if dom == "OSLTT":
            m_key = metric if metric in OSLTT_COMPARE_METRICS else "centroid"
            agg_key = agg if agg in OSLTT_BAR_AGGS else "geomean"
            m_spec = get_metric_spec(OSLTT_METRIC_ID_MAP[m_key])
            metric_id = m_spec.id
            metric_label = f"{m_spec.label} · {OSLTT_BAR_AGGS[agg_key]}"
            unit = m_spec.unit
            higher_is_better = m_spec.higher_is_better
            direction_hint = m_spec.direction_hint
            decimals = m_spec.decimals

            for it in norm_items:
                meta, run_pairs = _extract_metric_runs(conn, it, "OSLTT", m_key)
                run_arrays = [y.tolist() for _, y in run_pairs if y.size > 0]
                pooled = np.concatenate([y for _, y in run_pairs]) if run_pairs else np.empty(0, dtype=np.float64)
                if pooled.size == 0:
                    bars.append(
                        {
                            "kind": it.kind,
                            "id": it.id,
                            "label": it.label or meta["default_label"],
                            "color": it.color,
                            "value": None,
                            "ci_low": None,
                            "ci_high": None,
                            "ci_half": None,
                            "n_samples": 0,
                            "n_runs": 0,
                            "missing_reason": f"No OSLTT {m_key} samples",
                        }
                    )
                    continue
                st = compute_latency_stats(pooled.tolist())
                if agg_key == "p99":
                    val = float(np.percentile(pooled, 99))
                else:
                    val = float(st[agg_key]) if st.get(agg_key) is not None else float(np.mean(pooled))

                ci_low: float | None = None
                ci_high: float | None = None
                ci_half: float | None = None
                if agg_key in ("geomean", "mean") and run_arrays:
                    if len(run_arrays) >= 2 or agg_key == "geomean":
                        ci = compute_cluster_ci95(run_arrays)
                        if agg_key == "geomean" and ci["geomean_ci_low"] is not None and ci["geomean_ci_high"] is not None:
                            ci_low = float(ci["geomean_ci_low"])
                            ci_high = float(ci["geomean_ci_high"])
                            ci_half = 0.5 * (ci_high - ci_low)
                        elif ci["moe_95_ms"] is not None:
                            ci_half = float(ci["moe_95_ms"])
                            ci_low = max(0.0, val - ci_half)
                            ci_high = val + ci_half
                    else:
                        pmoe = compute_pooled_ci95(st.get("stddev"), st.get("count"))
                        if pmoe is not None:
                            ci_half = float(pmoe)
                            ci_low = max(0.0, val - ci_half)
                            ci_high = val + ci_half

                bars.append(
                    {
                        "kind": it.kind,
                        "id": it.id,
                        "label": it.label or meta["default_label"],
                        "color": it.color,
                        "value": round(val, 3),
                        "ci_low": round(ci_low, 3) if ci_low is not None else None,
                        "ci_high": round(ci_high, 3) if ci_high is not None else None,
                        "ci_half": round(ci_half, 3) if ci_half is not None else None,
                        "stddev": round(float(st["stddev"]), 3) if st.get("stddev") is not None else None,
                        "median": round(float(st["median"]), 3) if st.get("median") is not None else None,
                        "p95": round(float(st["p95"]), 3) if st.get("p95") is not None else None,
                        "n_samples": int(pooled.size),
                        "n_runs": len(run_arrays),
                        "missing_reason": None,
                    }
                )
        else:
            m_key = metric if metric in PM_BAR_METRICS else "avg_fps"
            spec_d = PM_BAR_METRICS[m_key]
            m_spec = get_metric_spec(str(spec_d["metric_id"]))
            metric_id = m_spec.id
            metric_label = str(spec_d["label"])
            unit = m_spec.unit
            higher_is_better = m_spec.higher_is_better
            direction_hint = m_spec.direction_hint
            decimals = m_spec.decimals

            for it in norm_items:
                loaded = _load_item_pm_series(conn, it)
                meta = loaded["meta"]
                runs = loaded["runs"]
                ft_rows = [r["ft_summary"] for r in runs if isinstance(r.get("ft_summary"), dict)]
                hw_rows = [r["hw_summary"] for r in runs if isinstance(r.get("hw_summary"), dict)]

                disp_arrs = [
                    r["series"]["display_time"][1]
                    for r in runs
                    if "display_time" in r["series"] and r["series"]["display_time"][1].size > 0
                ]
                pres_arrs = [
                    r["series"]["frametime"][1]
                    for r in runs
                    if "frametime" in r["series"] and r["series"]["frametime"][1].size > 0
                ]
                pc_arrs = [
                    r["series"]["pc_latency"][1]
                    for r in runs
                    if "pc_latency" in r["series"] and r["series"]["pc_latency"][1].size > 0
                ]
                disp_all = np.concatenate(disp_arrs) if disp_arrs else np.empty(0, dtype=np.float64)
                pres_all = np.concatenate(pres_arrs) if pres_arrs else np.empty(0, dtype=np.float64)
                pc_all = np.concatenate(pc_arrs) if pc_arrs else np.empty(0, dtype=np.float64)
                pace_all = disp_all if disp_all.size > 0 else pres_all

                def _ft_mean(col: str) -> float | None:
                    vals = [float(f[col]) for f in ft_rows if f.get(col) is not None and float(f[col]) > 0.0]
                    return float(np.mean(vals)) if vals else None

                val: float | None = None
                ci_low = ci_high = ci_half = None
                n_samples = int(pace_all.size)
                if m_key == "avg_fps":
                    ms_v = _ft_mean("avg_ms_between_display_change") or _ft_mean("avg_ms_between_presents")
                    if ms_v is not None and ms_v > 0.0:
                        val = 1000.0 / ms_v
                    elif pace_all.size > 0:
                        v_harm = compute_metric_from_frametimes(pace_all, "pm_fps_display")
                        val = float(v_harm) if math.isfinite(v_harm) else None
                elif m_key == "p1_low_fps":
                    if pace_all.size > 0:
                        v_p1 = compute_metric_from_frametimes(pace_all, "pm_fps_1pct_low_display")
                        val = float(v_p1) if math.isfinite(v_p1) else None
                    else:
                        p99_ft = _ft_mean("p99_ms_between_display_change") or _ft_mean("p99_ms_between_presents")
                        val = (1000.0 / p99_ft) if (p99_ft is not None and p99_ft > 0.0) else None
                elif m_key == "p01_low_fps":
                    if pace_all.size > 0:
                        v_p01 = compute_metric_from_frametimes(pace_all, "pm_fps_01pct_low_display")
                        val = float(v_p01) if math.isfinite(v_p01) else None
                elif m_key == "avg_display_time":
                    val = _ft_mean("avg_ms_between_display_change") or (
                        float(np.mean(disp_all)) if disp_all.size > 0 else None
                    )
                    n_samples = int(disp_all.size)
                elif m_key == "avg_frametime":
                    val = _ft_mean("avg_ms_between_presents") or (
                        float(np.mean(pres_all)) if pres_all.size > 0 else None
                    )
                    n_samples = int(pres_all.size)
                elif m_key == "p95_frametime":
                    val = float(np.percentile(pace_all, 95.0)) if pace_all.size > 0 else None
                elif m_key == "p99_frametime":
                    val = (
                        float(np.percentile(pace_all, 99.0))
                        if pace_all.size > 0
                        else (_ft_mean("p99_ms_between_display_change") or _ft_mean("p99_ms_between_presents"))
                    )
                elif m_key == "avg_pc_latency":
                    val = float(np.mean(pc_all)) if pc_all.size > 0 else _ft_mean("avg_pc_latency_ms")
                    n_samples = int(pc_all.size)
                elif m_key == "avg_gpu_busy":
                    val = _ft_mean("avg_ms_gpu_busy") or _ft_mean("avg_gpu_active_ms")
                elif m_key == "gpu_power_w":
                    p_vals = [
                        float(h["avg_gpu_power_w"])
                        for h in hw_rows
                        if h.get("avg_gpu_power_w") is not None and float(h["avg_gpu_power_w"]) > 0.0
                    ]
                    if p_vals:
                        val = float(np.mean(p_vals))
                        n_samples = len(p_vals)
                        moe_p = compute_series_ci95(p_vals)
                        if moe_p is not None:
                            ci_half = float(moe_p)
                            ci_low = max(0.0, val - ci_half)
                            ci_high = val + ci_half
                elif m_key == "energy_per_frame_mj":
                    mj_vals: list[float] = []
                    for r in runs:
                        hw_r = r.get("hw_summary") or {}
                        ft_r = r.get("ft_summary") or {}
                        pw_r = hw_r.get("avg_gpu_power_w")
                        ft_ms_r = (
                            ft_r.get("avg_ms_between_display_change")
                            or ft_r.get("avg_ms_between_presents")
                        )
                        if ft_ms_r is None:
                            pair_r = r["series"].get("display_time") or r["series"].get("frametime")
                            if pair_r is not None and pair_r[1].size > 0:
                                ft_ms_r = float(np.mean(pair_r[1]))
                        mj_r = compute_energy_per_frame_mj(pw_r, ft_ms_r)
                        if mj_r is not None:
                            mj_vals.append(mj_r)
                    if mj_vals:
                        val = float(np.mean(mj_vals))
                        n_samples = len(mj_vals)
                        moe_e = compute_series_ci95(mj_vals)
                        if moe_e is not None:
                            ci_half = float(moe_e)
                            ci_low = max(0.0, val - ci_half)
                            ci_high = val + ci_half

                bars.append(
                    {
                        "kind": it.kind,
                        "id": it.id,
                        "label": it.label or meta["default_label"],
                        "color": it.color,
                        "value": round(val, 2) if val is not None else None,
                        "ci_low": round(ci_low, 2) if ci_low is not None else None,
                        "ci_high": round(ci_high, 2) if ci_high is not None else None,
                        "ci_half": round(ci_half, 2) if ci_half is not None else None,
                        "n_samples": n_samples,
                        "n_runs": len(runs),
                        "missing_reason": None if val is not None else f"No PresentMon {spec_d['label']} data",
                    }
                )

    if sort_best_first:
        valid_b = [b for b in bars if b.get("value") is not None]
        missing_b = [b for b in bars if b.get("value") is None]
        valid_b.sort(key=lambda b: float(b["value"]), reverse=bool(higher_is_better))
        bars = valid_b + missing_b

    # Annotate deltas vs. the first valid reference bar with polarity from MetricSpec
    ref_val = next((float(b["value"]) for b in bars if b.get("value") is not None), None)
    for b in bars:
        if b.get("value") is None or ref_val is None:
            b["delta"] = None
            b["delta_pct"] = None
            b["polarity"] = "neutral"
        else:
            dv = float(b["value"]) - ref_val
            b["delta"] = round(dv, 3)
            b["delta_pct"] = round((dv / abs(ref_val)) * 100.0, 2) if abs(ref_val) > 1e-12 else 0.0
            b["polarity"] = classify_delta(metric_id, dv, tolerance=1e-6)

    return {
        "domain": dom,
        "metric": metric,
        "metric_id": metric_id,
        "agg": agg,
        "metric_label": metric_label,
        "unit": unit,
        "higher_is_better": higher_is_better,
        "direction_hint": direction_hint,
        "decimals": decimals,
        "bars": bars,
    }


# --- 3. Line Charts & Percentile L-Shapes ---


def compute_compare_lines_and_lshape(
    items: Sequence[CompareItem | dict[str, Any]],
    domain: str = "PRESENTMON",
    metric: str = "display_time",
    *,
    max_points: int = 2000,
    full_cdf: bool = False,
) -> dict[str, Any]:
    """Compute spike-preserving downsampled time-series traces + exact full-resolution L-shape percentiles."""
    norm_items = [it for it in normalize_compare_items(items) if it.visible]
    dom = str(domain or "PRESENTMON").upper()
    pct_grid = LSHAPE_FULL_PERCENTILES if full_cdf else LSHAPE_TAIL_PERCENTILES
    x_label = "Shot Index" if dom == "OSLTT" else "Recording Time (s)"
    y_label = (
        OSLTT_COMPARE_METRICS.get(metric, "Latency (ms)")
        if dom == "OSLTT"
        else PM_LINE_METRICS.get(metric, "Frametime (ms)")
    )

    series_out: list[dict[str, Any]] = []
    baseline_pcts: list[float] | None = None

    with get_connection() as conn:
        for it in norm_items:
            meta, run_pairs = _extract_metric_runs(conn, it, dom, metric)
            if not run_pairs:
                series_out.append(
                    {
                        "kind": it.kind,
                        "id": it.id,
                        "label": it.label or meta["default_label"],
                        "color": it.color,
                        "has_data": False,
                        "raw_count": 0,
                        "n_runs": 0,
                        "points": [],
                        "run_boundaries": [],
                        "lshape": [],
                        "summary": {},
                    }
                )
                continue

            xs_parts: list[np.ndarray] = []
            ys_parts: list[np.ndarray] = []
            boundaries: list[float] = []
            offset = 0.0
            for r_idx, (rx, ry) in enumerate(run_pairs):
                if r_idx > 0:
                    boundaries.append(round(offset, 3))
                if dom == "OSLTT":
                    shifted_x = rx + offset
                    offset = float(shifted_x[-1])
                else:
                    rx_zero = rx - float(rx[0]) if rx.size else rx
                    shifted_x = rx_zero + offset
                    span = float(rx_zero[-1]) if rx_zero.size else 0.0
                    offset += max(span, 0.05) + 0.05
                xs_parts.append(shifted_x)
                ys_parts.append(ry)

            full_x = np.concatenate(xs_parts)
            full_y = np.concatenate(ys_parts)
            pts = downsample_xy_minmax(full_x, full_y, max_points=max_points)

            # Exact percentiles on un-downsampled full array
            pct_vals = [float(v) for v in np.percentile(full_y, pct_grid)]
            if baseline_pcts is None:
                baseline_pcts = pct_vals

            lshape_rows: list[dict[str, Any]] = []
            for p_idx, (p_lbl, p_val) in enumerate(zip(pct_grid, pct_vals)):
                base_v = baseline_pcts[p_idx] if baseline_pcts is not None else p_val
                d_ms = p_val - base_v
                d_pct = ((p_val - base_v) / base_v * 100.0) if base_v > 0.0 else 0.0
                lshape_rows.append(
                    {
                        "percentile": p_lbl,
                        "label": f"{p_lbl:g}%",
                        "value": round(p_val, 3),
                        "delta_ms": round(d_ms, 3),
                        "delta_pct": round(d_pct, 2),
                    }
                )

            series_out.append(
                {
                    "kind": it.kind,
                    "id": it.id,
                    "label": it.label or meta["default_label"],
                    "color": it.color,
                    "has_data": True,
                    "raw_count": int(full_y.size),
                    "n_runs": len(run_pairs),
                    "points": pts,
                    "run_boundaries": boundaries,
                    "lshape": lshape_rows,
                    "summary": {
                        "mean": round(float(np.mean(full_y)), 3),
                        "median": round(float(np.median(full_y)), 3),
                        "p95": round(float(np.percentile(full_y, 95.0)), 3),
                        "p99": round(float(np.percentile(full_y, 99.0)), 3),
                        "p999": round(float(np.percentile(full_y, 99.9)), 3),
                        "max": round(float(np.max(full_y)), 3),
                    },
                }
            )

    return {
        "domain": dom,
        "metric": metric,
        "full_cdf": full_cdf,
        "x_label": x_label,
        "y_label": y_label,
        "percentiles": [f"{p:g}%" for p in pct_grid],
        "series": series_out,
    }


# --- 4. Consecutive Variances (Run-Boundary-Safe) ---


def compute_compare_variances(
    items: Sequence[CompareItem | dict[str, Any]],
    domain: str = "PRESENTMON",
    metric: str = "display_time",
    *,
    preset: str = "tight",
) -> dict[str, Any]:
    """Compute consecutive sample |delta| bucket percentages strictly within each run."""
    norm_items = [it for it in normalize_compare_items(items) if it.visible]
    dom = str(domain or "PRESENTMON").upper()
    thresholds = VARIANCE_PRESETS.get(preset, VARIANCE_PRESETS["tight"])
    bucket_labels = [*(f"< {t:g} ms" for t in thresholds), f"> {thresholds[-1]:g} ms"]

    rows_out: list[dict[str, Any]] = []
    min_first_bucket = 100.0

    with get_connection() as conn:
        for it in norm_items:
            meta, run_pairs = _extract_metric_runs(conn, it, dom, metric)
            # Compute consecutive diffs STRICTLY within each run so Run N -> Run N+1 never creates fake spikes!
            diff_chunks = [np.abs(np.diff(y)) for _, y in run_pairs if y.size >= 2]
            if not diff_chunks:
                rows_out.append(
                    {
                        "kind": it.kind,
                        "id": it.id,
                        "label": it.label or meta["default_label"],
                        "color": it.color,
                        "has_data": False,
                        "total_deltas": 0,
                        "n_runs": len(run_pairs),
                        "buckets_pct": [0.0] * len(bucket_labels),
                        "buckets_count": [0] * len(bucket_labels),
                    }
                )
                continue

            all_diffs = np.concatenate(diff_chunks)
            total = int(all_diffs.size)
            counts: list[int] = []
            prev_lo = -1.0
            for t_hi in thresholds:
                if prev_lo < 0.0:
                    c = int(np.count_nonzero(all_diffs < t_hi))
                else:
                    c = int(np.count_nonzero((all_diffs >= prev_lo) & (all_diffs < t_hi)))
                counts.append(c)
                prev_lo = t_hi
            counts.append(int(np.count_nonzero(all_diffs >= thresholds[-1])))
            pcts = [round((c / float(total)) * 100.0, 4) for c in counts]
            min_first_bucket = min(min_first_bucket, pcts[0])

            rows_out.append(
                {
                    "kind": it.kind,
                    "id": it.id,
                    "label": it.label or meta["default_label"],
                    "color": it.color,
                    "has_data": True,
                    "total_deltas": total,
                    "n_runs": len(run_pairs),
                    "buckets_pct": pcts,
                    "buckets_count": counts,
                }
            )

    # Smart auto-zoom X lower bound (like CapFrameX zooming to 99.3%–100.0% when all items are tight)
    has_any = any(r["has_data"] for r in rows_out)
    if not has_any or min_first_bucket <= 10.0:
        auto_x_min = 0.0
    elif min_first_bucket >= 99.0:
        span = max(0.1, 100.0 - min_first_bucket)
        auto_x_min = max(0.0, round(math.floor((min_first_bucket - span * 0.25) * 10.0) / 10.0, 2))
    elif min_first_bucket >= 90.0:
        auto_x_min = float(max(0, int(math.floor(min_first_bucket - 1.0))))
    else:
        auto_x_min = float(max(0, int(math.floor((min_first_bucket - 3.0) / 5.0) * 5)))

    return {
        "domain": dom,
        "metric": metric,
        "preset": preset,
        "thresholds": list(thresholds),
        "bucket_labels": bucket_labels,
        "auto_x_min_pct": auto_x_min,
        "rows": rows_out,
    }


# --- 5. Distribution (Shared-Grid Frequency Density Curves + Dynamic Guides) ---


def compute_compare_distribution(
    items: Sequence[CompareItem | dict[str, Any]],
    domain: str = "PRESENTMON",
    metric: str = "display_time",
    *,
    bin_width_ms: float | None = None,
) -> dict[str, Any]:
    """Compute normalized frequency distributions (% of samples per bin) on a shared X grid."""
    norm_items = [it for it in normalize_compare_items(items) if it.visible]
    dom = str(domain or "PRESENTMON").upper()
    x_label = (
        OSLTT_COMPARE_METRICS.get(metric, "Latency (ms)")
        if dom == "OSLTT"
        else PM_LINE_METRICS.get(metric, "Frametime (ms)")
    )

    loaded_arrays: list[tuple[CompareItem, dict[str, Any], np.ndarray]] = []
    x_lo_candidates: list[float] = []
    x_hi_candidates: list[float] = []

    with get_connection() as conn:
        for it in norm_items:
            meta, run_pairs = _extract_metric_runs(conn, it, dom, metric)
            arr = np.concatenate([y for _, y in run_pairs]) if run_pairs else np.empty(0, dtype=np.float64)
            loaded_arrays.append((it, meta, arr))
            if arr.size >= 2:
                lo_p, hi_p = np.percentile(arr, [0.5, 99.5])
                x_lo_candidates.append(float(lo_p))
                x_hi_candidates.append(float(hi_p))
            elif arr.size == 1:
                x_lo_candidates.append(float(arr[0]))
                x_hi_candidates.append(float(arr[0]))

    if not x_lo_candidates:
        return {
            "domain": dom,
            "metric": metric,
            "x_label": x_label,
            "bin_width_ms": 0.0,
            "x_min": 0.0,
            "x_max": 10.0,
            "guides": [],
            "series": [],
        }

    raw_lo = min(x_lo_candidates)
    raw_hi = max(x_hi_candidates)
    span = max(1.0, raw_hi - raw_lo)
    x_min = max(0.0, raw_lo - span * 0.08)
    x_max = raw_hi + span * 0.10

    if bin_width_ms is not None and float(bin_width_ms) > 0.0:
        bw = float(bin_width_ms)
        n_bins = max(12, min(160, int(math.ceil((x_max - x_min) / bw))))
    else:
        max_n = max((int(a.size) for _, _, a in loaded_arrays), default=0)
        n_bins = 90 if max_n >= 500 else (45 if max_n >= 100 else 28)
        bw = (x_max - x_min) / float(n_bins)

    edges = np.linspace(x_min, x_max, n_bins + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])

    series_out: list[dict[str, Any]] = []
    guides: list[dict[str, Any]] = []

    for it, meta, arr in loaded_arrays:
        lbl = it.label or meta["default_label"]
        if arr.size == 0:
            series_out.append(
                {
                    "kind": it.kind,
                    "id": it.id,
                    "label": lbl,
                    "color": it.color,
                    "has_data": False,
                    "n_samples": 0,
                    "points": [],
                    "geomean": None,
                    "median": None,
                }
            )
            continue

        hist, _ = np.histogram(arr, bins=edges)
        pct = (hist.astype(np.float64) / float(arr.size)) * 100.0
        pts = [[round(float(cx), 3), round(float(py), 3)] for cx, py in zip(centers, pct)]
        pos = arr[arr > 0.0]
        gm = float(np.exp(np.mean(np.log(pos)))) if pos.size else float(np.mean(arr))
        med = float(np.median(arr))
        series_out.append(
            {
                "kind": it.kind,
                "id": it.id,
                "label": lbl,
                "color": it.color,
                "has_data": True,
                "n_samples": int(arr.size),
                "points": pts,
                "geomean": round(gm, 3),
                "median": round(med, 3),
            }
        )
        if dom == "OSLTT" or metric not in ("display_time", "frametime"):
            guides.append({"x": round(gm, 3), "label": f"{lbl[:18]} {gm:.1f}ms", "color": it.color})

    if dom == "PRESENTMON" and metric in ("display_time", "frametime"):
        for hz in REFRESH_RATE_GUIDES_HZ:
            ms_v = 1000.0 / float(hz)
            if x_min <= ms_v <= x_max:
                guides.append({"x": round(ms_v, 3), "label": f"{hz} Hz ({ms_v:.1f} ms)", "color": None})

    return {
        "domain": dom,
        "metric": metric,
        "x_label": x_label,
        "bin_width_ms": round(bw, 3),
        "x_min": round(x_min, 2),
        "x_max": round(x_max, 2),
        "guides": guides,
        "series": series_out,
    }


# --- 6. Waveform Comparison (Lazy sat_osltt_waveform Decoder + Mean/IQR Envelope) ---


def _load_item_waveforms_cached(
    conn: sqlite3.Connection,
    item: CompareItem,
    *,
    normalized: bool,
    max_traces_per_item: int,
) -> dict[str, Any]:
    ver_key = _db_version_key(conn)
    cache_key = (
        (ver_key, "WF", item.kind, int(item.id), bool(normalized), int(max_traces_per_item))
        if ver_key is not None
        else None
    )
    if cache_key is not None:
        hit = _lru_get(_WF_LRU, cache_key)
        if hit is not None:
            return hit

    meta, runs = _resolve_item_runs(conn, item)
    run_ids = [int(r["id"]) for r in runs]
    if not run_ids:
        empty_res = {
            "meta": meta,
            "has_waveforms": False,
            "waveform_count": 0,
            "mean_stock_ms": None,
            "mean_centroid_ms": None,
            "mean_t50_ms": None,
            "mean_t90_ms": None,
            "avg_interp_steps": None,
            "fault_count": 0,
            "max_capture_ms": 0.0,
            "suggested_x_max_ms": None,
            "mean_curve": [],
            "median_curve": [],
            "iqr_band": [],
            "raw_traces": [],
        }
        return empty_res

    ph = ", ".join("?" for _ in run_ids)
    rows = conn.execute(
        f"""
        SELECT lrc.test_run_id,
               w.capture_id,
               w.shot_index,
               w.sample_count,
               w.sample_interval_us,
               w.baseline_adc,
               w.plateau_adc,
               w.encoding,
               w.adc_blob,
               s.click_time_ms,
               s.total_system_input_lag_ms,
               s.t_centroid_ms,
               s.t50_ms,
               s.t90_ms,
               s.interp_step_count,
               s.waveform_flags,
               s.is_excluded
        FROM lnk_run_capture lrc
        JOIN sat_osltt_waveform w ON w.capture_id = lrc.capture_id
        LEFT JOIN sat_osltt_latency s
               ON s.capture_id = w.capture_id AND s.shot_number = w.shot_index
        WHERE lrc.test_run_id IN ({ph}) AND COALESCE(s.is_excluded, 0) = 0
        ORDER BY lrc.test_run_id ASC, w.shot_index ASC;
        """,
        run_ids,
    ).fetchall()

    if not rows:
        res_none = {
            "meta": meta,
            "has_waveforms": False,
            "waveform_count": 0,
            "mean_stock_ms": None,
            "mean_centroid_ms": None,
            "mean_t50_ms": None,
            "mean_t90_ms": None,
            "avg_interp_steps": None,
            "fault_count": 0,
            "max_capture_ms": 0.0,
            "suggested_x_max_ms": None,
            "mean_curve": [],
            "median_curve": [],
            "iqr_band": [],
            "raw_traces": [],
        }
        if cache_key is not None:
            _lru_put(_WF_LRU, cache_key, res_none, _WF_LRU_MAX)
        return res_none

    decoded_traces: list[tuple[np.ndarray, np.ndarray, float, float, bool]] = []
    stock_vals: list[float] = []
    cent_vals: list[float] = []
    t50_vals: list[float] = []
    t90_vals: list[float] = []
    step_vals: list[int] = []
    fault_count = 0
    max_cap_ms = 0.0
    max_trans_ms = 0.0

    for r in rows:
        dt_us = float(r["sample_interval_us"])
        sc = int(r["sample_count"])
        click_ms = float(r["click_time_ms"] or 0.0)
        arr = decode_waveform(bytes(r["adc_blob"]), sc, str(r["encoding"]))
        if normalized:
            vals = normalize_waveform(arr, r["baseline_adc"], r["plateau_adc"])
        else:
            vals = arr.astype(np.float64)
        dur_ms = click_ms + (sc * dt_us) / 1000.0
        max_cap_ms = max(max_cap_ms, dur_ms)

        if r["total_system_input_lag_ms"] is not None:
            sv = float(r["total_system_input_lag_ms"])
            stock_vals.append(sv)
            max_trans_ms = max(max_trans_ms, sv)
        if r["t_centroid_ms"] is not None:
            cv = float(r["t_centroid_ms"])
            cent_vals.append(cv)
            max_trans_ms = max(max_trans_ms, cv)
        if r["t50_ms"] is not None:
            t50_vals.append(float(r["t50_ms"]))
        if r["t90_ms"] is not None:
            t90_v = float(r["t90_ms"])
            t90_vals.append(t90_v)
            max_trans_ms = max(max_trans_ms, t90_v)
        if r["interp_step_count"] is not None:
            step_vals.append(int(r["interp_step_count"]))
        flags = parse_waveform_flags(r["waveform_flags"])
        has_fault = bool(flags)
        if has_fault:
            fault_count += 1
        t_axis = click_ms + np.arange(vals.size, dtype=np.float64) * (dt_us / 1000.0)
        decoded_traces.append((t_axis, vals, dt_us, click_ms, has_fault))

    # Interpolate all decoded shots onto a uniform 400-point time grid for crisp mean/median/IQR curves
    grid_max = max(20.0, max_cap_ms)
    grid_t = np.linspace(0.0, grid_max, 400, dtype=np.float64)
    interp_mat = np.vstack([np.interp(grid_t, t_ax, v_ax) for t_ax, v_ax, _, _, _ in decoded_traces])
    mean_y = np.mean(interp_mat, axis=0)
    med_y = np.median(interp_mat, axis=0)
    p25_y = np.percentile(interp_mat, 25.0, axis=0)
    p75_y = np.percentile(interp_mat, 75.0, axis=0)

    # Stratified sample of raw traces (capped at max_traces_per_item)
    n_tot = len(decoded_traces)
    if n_tot <= max_traces_per_item:
        sample_idxs = list(range(n_tot))
    else:
        sample_idxs = sorted({int(round(i)) for i in np.linspace(0, n_tot - 1, max_traces_per_item)})

    raw_traces: list[dict[str, Any]] = []
    for idx in sample_idxs:
        _t_ax, v_ax, dt_us, click_ms, has_fault = decoded_traces[idx]
        pts = downsample_trace_minmax(v_ax, dt_us, click_time_ms=click_ms, max_points=260)
        raw_traces.append({"points": pts, "is_fault": has_fault})

    suggested_x = min(max_cap_ms, max(40.0, float(math.ceil((max_trans_ms + 18.0) / 10.0) * 10.0)))

    res = {
        "meta": meta,
        "has_waveforms": True,
        "waveform_count": n_tot,
        "mean_stock_ms": round(float(np.mean(stock_vals)), 3) if stock_vals else None,
        "mean_centroid_ms": round(float(np.mean(cent_vals)), 3) if cent_vals else None,
        "mean_t50_ms": round(float(np.mean(t50_vals)), 3) if t50_vals else None,
        "mean_t90_ms": round(float(np.mean(t90_vals)), 3) if t90_vals else None,
        "avg_interp_steps": round(float(np.mean(step_vals)), 2) if step_vals else None,
        "fault_count": fault_count,
        "max_capture_ms": round(max_cap_ms, 2),
        "suggested_x_max_ms": round(suggested_x, 1),
        "mean_curve": [[round(float(tx), 3), round(float(ty), 2)] for tx, ty in zip(grid_t, mean_y)],
        "median_curve": [[round(float(tx), 3), round(float(ty), 2)] for tx, ty in zip(grid_t, med_y)],
        "iqr_band": [
            [round(float(tx), 3), round(float(lo), 2), round(float(hi), 2)]
            for tx, lo, hi in zip(grid_t, p25_y, p75_y)
        ],
        "raw_traces": raw_traces,
    }
    if cache_key is not None:
        _lru_put(_WF_LRU, cache_key, res, _WF_LRU_MAX)
    return res


def compute_compare_waveforms(
    items: Sequence[CompareItem | dict[str, Any]],
    *,
    normalized: bool = True,
    max_traces_per_item: int = 60,
) -> dict[str, Any]:
    """Lazily decode and compare OSLTT photodiode waveforms across visible Compare tray items."""
    norm_items = [it for it in normalize_compare_items(items) if it.visible]
    items_out: list[dict[str, Any]] = []
    max_cap_ms = 0.0
    max_sugg_ms = 0.0

    with get_connection() as conn:
        for it in norm_items:
            res = _load_item_waveforms_cached(
                conn, it, normalized=normalized, max_traces_per_item=max_traces_per_item
            )
            if res["max_capture_ms"] > max_cap_ms:
                max_cap_ms = float(res["max_capture_ms"])
            if res.get("suggested_x_max_ms") and float(res["suggested_x_max_ms"]) > max_sugg_ms:
                max_sugg_ms = float(res["suggested_x_max_ms"])
            items_out.append(
                {
                    "kind": it.kind,
                    "id": it.id,
                    "label": it.label or res["meta"]["default_label"],
                    "color": it.color,
                    **{k: v for k, v in res.items() if k != "meta"},
                }
            )

    return {
        "normalized": bool(normalized),
        "has_any_waveforms": any(x["has_waveforms"] for x in items_out),
        "max_capture_ms": round(max_cap_ms, 2) if max_cap_ms > 0.0 else None,
        "suggested_x_max_ms": round(max_sugg_ms, 1) if max_sugg_ms > 0.0 else None,
        "items": items_out,
    }
