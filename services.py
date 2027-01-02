from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Callable

import numpy as np

from analysis.case_matrix import (
    EXCLUDED_FROM_PUBLISH_STATUSES,
    apply_bulk_patch as _apply_bulk_patch_conn,
    create_planned_cases as _create_planned_cases_conn,
    load_project_case_signatures as _load_project_case_signatures_conn,
    normalize_cap_pair,
    normalize_tech_stack,
    tech_stack_key,
    utc_now_iso,
)
from analysis.environment import compute_environment_confounds
from analysis.frametime_series import (
    FRAMETIME_SERIES_ENCODING,
    build_per_frame_fps_samples,
    cumulative_seconds,
    decode_float32_series,
    encode_float32_series,
)
from analysis.misplaced_runs import detect_misplaced_runs
from analysis.laft import compute_effective_display_frametime
from analysis.metrics import (
    DEFAULT_CI_TARGET_MODE,
    DEFAULT_CI_TARGET_PCT,
    DEFAULT_PROJECT_DOMAIN,
    compute_metric_from_frametimes,
    get_metric_spec,
    normalize_ci_target_mode,
    normalize_project_domain,
    resolve_workbench_metric_id,
)
from analysis.pareto import extract_effective_fps
from analysis.patterns import PatternResult, aggregate_case_patterns, classify_run_pattern
from analysis.protocol import (
    QUEUE_GROUP_SCOPES,
    RESTART_WARN_MODES,
    QueueFactorOption,
    QueueGroupScope,
    RestartWarnMode,
    SessionConflict,
    SplitPlotStep,
    StepTransition,
    check_live_session_conflict_conn as _check_live_session_conflict_conn,
    complete_queue_step_for_run_conn as _complete_queue_step_for_run_conn,
    compute_case_setup_transition_conn as _compute_case_setup_transition_conn,
    compute_step_transition,
    discover_varying_queue_factors,
    extract_case_factor_value,
    format_queue_step_label,
    generate_split_plot_order,
    get_or_init_project_queue_conn as _get_or_init_project_queue_conn,
    get_project_session_warnings_conn as _get_project_session_warnings_conn,
    normalize_group_by_factors,
    normalize_group_scope,
    normalize_restart_warn_mode,
    rebuild_pending_queue_conn as _rebuild_pending_queue_conn,
    reshuffle_pending_block_conn as _reshuffle_pending_block_conn,
    skip_queue_step_conn as _skip_queue_step_conn,
    sync_queue_with_project_cases_conn as _sync_queue_with_project_cases_conn,
)
from analysis.sc_telemetry import (
    SC_SDK_VERSION,
    SC_SERIES_ENCODING,
    compute_sc_case_confounds,
    decode_sc_series,
    encode_sc_series,
)
from analysis.settings import (
    COMMON_SETTING_TEMPLATES,
    PIPELINE_STAGE_CATEGORIES,
    SETTING_VALUE_TYPES,
    canonical_json_str,
    canonical_overrides_json,
    default_render_scale_for_mode,
    format_model_preset,
    format_setting_label,
    is_reconstruction_tech,
    normalize_legacy_model_variant,
    normalize_setting_key,
    parse_allowed_values,
    parse_json_dict,
    resolve_effective_settings,
)
from analysis.waveform import (
    WAVEFORM_ENCODING,
    analyze_waveform,
    decode_waveform,
    downsample_trace_minmax,
    encode_waveform,
    normalize_waveform,
    parse_waveform_flags,
)
from capture.app_metadata import extract_exe_metadata
from capture.display_matcher import match_registered_display
from capture.graphics_api import classify_graphics_api
from capture.hw_snapshot import (
    build_component_profiles_from_snapshot,
    format_component_profile_badge,
    resolve_effective_profiles,
)
from capture.process_identity import CaptureProcessSnapshot, format_start_time_local
from capture.quick_capture import (
    CREATED_VIA_QUICK_CAPTURE,
    build_quick_capture_case_spec,
    extract_rich_telemetry_for_quick_capture,
    parse_resolution,
)
from catalog_sync import (
    DEFAULT_CATALOG_DIR,
    export_all_to_catalog as _export_all_to_catalog_conn,
    export_app_to_catalog as _export_app_to_catalog_conn,
    get_catalog_status as _get_catalog_status_db,
    sync_catalog as _sync_catalog_conn,
)
from db import (
    COMPONENT_PROFILE_DOMAINS,
    build_pipeline_config_slug,
    clear_case_baseline as _clear_case_baseline_conn,
    compact_database_file,
    deduplicate_catalog_slug,
    delete_component_profile as _delete_component_profile_conn,
    find_or_create_component_profile as _find_or_create_component_profile_conn,
    format_hardware_owner_label,
    get_cfx_frame_count,
    get_component_profile as _get_component_profile_conn,
    get_connection,
    set_case_baseline as _set_case_baseline_conn,
    get_database_storage_stats,
    get_db_cache_token,
    get_db_instance_id,
    get_db_local_author_id,
    get_env_bool,
    get_hardware_snapshot,
    get_hardware_snapshots_bulk,
    get_pm_frame_count,
    get_profiles_for_cases as _get_profiles_for_cases_conn,
    get_suppressed_warnings as _get_suppressed_warnings_conn,
    get_test_case_profiles as _get_test_case_profiles_conn,
    iter_id_chunks,
    list_component_profiles as _list_component_profiles_conn,
    load_or_create_local_author,
    load_pm_pso_series,
    load_pm_pso_series_bulk,
    make_frame_sample_id,
    populate_provenance_fields,
    read_cfx_frame_series_bulk,
    read_hwinfo_summaries,
    read_pm_frame_series_bulk,
    read_pm_pso_summaries,
    reassign_run_to_case as _reassign_run_to_case_conn,
    reset_suppressed_warnings as _reset_suppressed_warnings_conn,
    save_local_author,
    save_pm_pso_series,
    schema_has_author_provenance,
    set_test_case_profiles as _set_test_case_profiles_conn,
    set_warning_suppressed as _set_warning_suppressed_conn,
    slugify_catalog_key,
    sort_hardware_local_first,
    split_frame_sample_id,
    table_columns,
    table_names,
    undo_run_reassignment as _undo_run_reassignment_conn,
    update_cfx_frame_exclusions,
    update_pm_frame_exclusions,
    update_run_note as _update_run_note_conn,
    upsert_author,
    upsert_component_profile as _upsert_component_profile_conn,
    upsert_hardware_snapshot,
    write_cfx_latency_rows,
    write_hwinfo_series,
    write_pm_latency_rows,
)
from hwinfo_watchlist import aggregate_hwinfo_summaries
from analysis.duplicate_cases import (
    DUP_CLUSTER_DISMISS_PREFIX,
    extract_note_cap_hint,
    normalize_vsync_suggestion_to_db,
)
from analysis.pso import (
    classify_capture_pso_series,
    classify_legacy_pso_summary,
    detect_frametime_spikes,
)
from analysis.sync_heuristics import classify_run_sync_and_cap
from parsers.capframex import parse_capframex_json
from parsers.osltt import parse_osltt_csv, parse_osltt_raw_csv
from parsers.presentmon import parse_presentmon_csv
from pipeline_analysis import classify_bottleneck
from stats import (
    DEFAULT_TARGET_MOE_MS,
    HARD_MIN_LATENCY_MS,
    analyze_run_shots,
    analyze_sampling_sufficiency,
    classify_run_pooled_anomalies,
    compute_cluster_ci95,
    compute_gpu_work_metrics,
    compute_latency_stats,
    compute_project_omnibus,
    compute_run_consistency,
    detect_total_latency_outliers,
)


_REF_TABLES = {
    "application",
    "application_version",
    "application_scene",
    "application_setting_def",
    "application_presets",
    "operating_system",
    "system_profile",
    "component_profiles",
    "display",
    "peripheral",
    "pipeline_technology",
    "pipeline_tech_config",
}

_SOURCE_SAMPLE_TABLE = {
    "OSLTT": "sat_osltt_latency",
}

_METRIC_META: dict[str, dict[str, str]] = {
    "OSLTT_TOTAL": {
        "stage": "END_TO_END",
        "measurement_class": "HARDWARE_MEASUREMENT",
        "source_system": "OSLTT",
        "label": "OSLTT E2E (HW)",
    },
    "OSLTT_CENTROID": {
        "stage": "END_TO_END_CENTROID",
        "measurement_class": "HARDWARE_MEASUREMENT",
        "source_system": "OSLTT",
        "label": "Effective / Centroid (OSLTT)",
    },
    "OSLTT_T50": {
        "stage": "END_TO_END_T50",
        "measurement_class": "HARDWARE_MEASUREMENT",
        "source_system": "OSLTT",
        "label": "50% Rise (t50)",
    },
    "OSLTT_T90": {
        "stage": "END_TO_END_T90",
        "measurement_class": "HARDWARE_MEASUREMENT",
        "source_system": "OSLTT",
        "label": "90% Complete (t90)",
    },
    "PM_PC_LATENCY": {
        "stage": "PC_LATENCY",
        "measurement_class": "SOFTWARE_ESTIMATE",
        "source_system": "PRESENTMON",
        "label": "PresentMon PC Latency (SW)",
    },
    "CFX_PC_LATENCY": {
        "stage": "PC_LATENCY",
        "measurement_class": "SOFTWARE_ESTIMATE",
        "source_system": "CAPFRAMEX",
        "label": "CapFrameX PC Latency (SW)",
    },
    "PM_CLICK_TO_PHOTON": {
        "stage": "PC_LATENCY",
        "measurement_class": "SOFTWARE_ESTIMATE",
        "source_system": "PRESENTMON",
        "label": "PresentMon Click-to-Photon (SW)",
    },
    "PM_ALL_INPUT_TO_PHOTON": {
        "stage": "PC_LATENCY",
        "measurement_class": "SOFTWARE_ESTIMATE",
        "source_system": "PRESENTMON",
        "label": "PresentMon All-Input (SW)",
    },
    "PM_INSTRUMENTED": {
        "stage": "GAME_RENDER_LATENCY",
        "measurement_class": "SOFTWARE_ESTIMATE",
        "source_system": "PRESENTMON",
        "label": "PresentMon Instrumented (SW)",
    },
}


_now_iso = utc_now_iso


def _opt_num(val: Any, cast: Callable[[Any], Any]) -> Any:
    return cast(val) if val not in (None, "") else None


_canonical_json = canonical_json_str


def _upsert_row(
    conn: sqlite3.Connection,
    table: str,
    fields: dict[str, Any],
    item_id: int | None = None,
) -> int:
    if item_id is not None:
        cols = list(fields.keys())
        vals = [fields[c] for c in cols]
        set_sql = ", ".join(f"{c} = ?" for c in cols)
        conn.execute(f"UPDATE {table} SET {set_sql} WHERE id = ?;", (*vals, item_id))
        return int(item_id)
    insert_fields = populate_provenance_fields(conn, table, fields)
    cols = list(insert_fields.keys())
    vals = [insert_fields[c] for c in cols]
    col_sql = ", ".join(cols)
    ph_sql = ", ".join("?" for _ in cols)
    cur = conn.execute(f"INSERT INTO {table} ({col_sql}) VALUES ({ph_sql});", vals)
    return int(cur.lastrowid)


def _touch_project(conn: sqlite3.Connection, project_id: int | None) -> None:
    if project_id is not None:
        conn.execute(
            "UPDATE project SET ts_last_modified = ? WHERE id = ?;",
            (_now_iso(), int(project_id)),
        )


def _project_id_for_case(conn: sqlite3.Connection, test_case_id: int) -> int | None:
    row = conn.execute("SELECT project_id FROM test_case WHERE id = ?;", (test_case_id,)).fetchone()
    return int(row["project_id"]) if row else None


def _mark_case_in_progress(conn: sqlite3.Connection, test_case_id: int) -> None:
    conn.execute(
        "UPDATE test_case SET status = 'IN-PROGRESS' WHERE id = ? AND status = 'PLANNED';",
        (test_case_id,),
    )


def _sync_existing_queue_if_present(conn: sqlite3.Connection, project_id: int | None) -> None:
    """Keep an already-initialized project RCBD queue in sync when cases are added, removed, or re-classified."""
    if project_id is None:
        return
    exists = conn.execute(
        "SELECT 1 FROM project_run_queue WHERE project_id = ? LIMIT 1;",
        (int(project_id),),
    ).fetchone()
    if exists is not None:
        _sync_queue_with_project_cases_conn(conn, int(project_id))


def _normalize_session_fields(
    process_snapshot: CaptureProcessSnapshot | dict[str, Any] | None,
) -> dict[str, Any]:
    if process_snapshot is None:
        return {}
    if isinstance(process_snapshot, CaptureProcessSnapshot):
        raw = process_snapshot.to_db_fields()
    elif isinstance(process_snapshot, dict):
        raw = dict(process_snapshot)
    else:
        return {}
    keys = (
        "game_exe",
        "game_pid",
        "game_start_time_ms",
        "game_session_key",
        "scaler_exe",
        "scaler_pid",
        "scaler_start_time_ms",
        "scaler_session_key",
    )
    return {k: raw.get(k) for k in keys if raw.get(k) is not None}


def _enrich_run_session_fields_conn(
    conn: sqlite3.Connection,
    run_id: int,
    session_fields: dict[str, Any],
) -> None:
    """Fill missing game_* or scaler_* session columns on an existing test_run without clobbering existing values."""
    if not session_fields:
        return
    cur = conn.execute(
        "SELECT game_session_key, scaler_session_key FROM test_run WHERE id = ?;",
        (int(run_id),),
    ).fetchone()
    if cur is None:
        return
    updates: dict[str, Any] = {}
    if not cur["game_session_key"] and session_fields.get("game_session_key"):
        for k in ("game_exe", "game_pid", "game_start_time_ms", "game_session_key"):
            if k in session_fields:
                updates[k] = session_fields[k]
    if not cur["scaler_session_key"] and session_fields.get("scaler_session_key"):
        for k in ("scaler_exe", "scaler_pid", "scaler_start_time_ms", "scaler_session_key"):
            if k in session_fields:
                updates[k] = session_fields[k]
    if updates:
        set_sql = ", ".join(f"{k} = ?" for k in updates)
        conn.execute(f"UPDATE test_run SET {set_sql} WHERE id = ?;", (*updates.values(), int(run_id)))


def _cleanup_orphan_captures(
    conn: sqlite3.Connection,
    candidate_capture_ids: Sequence[int] | None = None,
) -> list[int]:
    """Remove immutable hub_capture rows no longer referenced by any test_run link.

    When ``candidate_capture_ids`` is provided, checks ONLY those capture IDs instead
    of scanning the entire ``hub_capture`` table. Returns the deleted capture IDs.
    """
    if candidate_capture_ids is not None:
        uniq = sorted({int(c) for c in candidate_capture_ids if c is not None})
        if not uniq:
            return []
        deleted: list[int] = []
        for i in range(0, len(uniq), 500):
            chunk = uniq[i : i + 500]
            ph = ", ".join("?" for _ in chunk)
            orphans = [
                int(r[0])
                for r in conn.execute(
                    f"""
                    SELECT hc.id
                    FROM hub_capture hc
                    WHERE hc.id IN ({ph})
                      AND NOT EXISTS (SELECT 1 FROM lnk_run_capture lrc WHERE lrc.capture_id = hc.id);
                    """,
                    chunk,
                ).fetchall()
            ]
            if orphans:
                oph = ", ".join("?" for _ in orphans)
                conn.execute(f"DELETE FROM hub_capture WHERE id IN ({oph});", orphans)
                deleted.extend(orphans)
        return deleted

    orphans = [
        int(r[0])
        for r in conn.execute(
            """
            SELECT hc.id
            FROM hub_capture hc
            WHERE NOT EXISTS (SELECT 1 FROM lnk_run_capture lrc WHERE lrc.capture_id = hc.id);
            """
        ).fetchall()
    ]
    if orphans:
        for i in range(0, len(orphans), 500):
            chunk = orphans[i : i + 500]
            ph = ", ".join("?" for _ in chunk)
            conn.execute(f"DELETE FROM hub_capture WHERE id IN ({ph});", chunk)
    return orphans


def _normalize_tech_ids(tech_config_ids: list[int] | None) -> list[int]:
    return list(normalize_tech_stack(tech_config_ids))


def _tech_stack_key(tech_config_ids: list[int]) -> str:
    return tech_stack_key(tech_config_ids)


def _extract_profile_id_map(data: Mapping[str, Any]) -> dict[str, int | None]:
    """Extract normalized ``{domain: profile_id | None}`` from either ``component_profile_ids``
    or flat domain keys (``mb_profile_id`` / ``motherboard_profile_id``, ``ram_profile_id``, etc.)."""
    out: dict[str, int | None] = {d: None for d in COMPONENT_PROFILE_DOMAINS}
    nested = data.get("component_profile_ids")
    if isinstance(nested, Mapping):
        for d in COMPONENT_PROFILE_DOMAINS:
            raw = nested.get(d)
            out[d] = int(raw) if raw not in (None, "") else None
    else:
        linked = data.get("component_profiles")
        if isinstance(linked, Mapping):
            for d in COMPONENT_PROFILE_DOMAINS:
                p = linked.get(d)
                if isinstance(p, Mapping) and p.get("id") not in (None, ""):
                    out[d] = int(p["id"])
    key_aliases: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("motherboard", ("mb_profile_id", "motherboard_profile_id")),
        ("ram", ("ram_profile_id",)),
        ("cpu", ("cpu_profile_id",)),
        ("gpu", ("gpu_profile_id",)),
    )
    for dom, aliases in key_aliases:
        for ak in aliases:
            if ak in data:
                raw = data.get(ak)
                out[dom] = int(raw) if raw not in (None, "") else None
                break
    return out


def _profile_id_tuple(profile_map: Mapping[str, int | None]) -> tuple[int | None, ...]:
    return tuple(
        int(profile_map[d]) if profile_map.get(d) not in (None, "") else None
        for d in COMPONENT_PROFILE_DOMAINS
    )


def _case_identity_where(data: dict[str, Any], alias: str = "") -> tuple[str, list[Any]]:
    """Build the SQL predicate + params uniquely identifying a v2 test case configuration."""
    p = f"{alias}." if alias else ""
    clauses = [
        f"{p}application_id = ?",
        f"{p}application_version_id IS ?",
        f"{p}application_preset_id IS ?",
        f"{p}scene_id IS ?",
        f"{p}setting_overrides_json = ?",
        f"{p}operating_system_id IS ?",
        f"{p}system_profile_id IS ?",
        f"{p}gpu_driver_version IS ?",
        f"{p}display_id IS ?",
        f"{p}peripheral_id IS ?",
        f"{p}tested_resolution_w IS ?",
        f"{p}tested_resolution_h IS ?",
        f"{p}tested_refresh_rate_hz IS ?",
        f"{p}tested_v_sync_condition IS ?",
        f"{p}tested_v_sync_provider IS ?",
        f"{p}tested_vrr_condition IS ?",
        f"{p}tested_framerate_cap IS ?",
        f"{p}tested_framerate_cap_provider IS ?",
        f"{p}input_stimulus IS ?",
        f"{p}input_action IS ?",
        f"{p}tech_stack_key = ?",
    ]
    stack_key = data.get("tech_stack_key")
    if stack_key is None:
        stack_key = _tech_stack_key(_normalize_tech_ids(data.get("tech_config_ids")))

    raw_version_id = data.get("application_version_id")
    version_id = int(raw_version_id) if raw_version_id not in (None, "") else None
    raw_preset_id = data.get("application_preset_id")
    preset_id = int(raw_preset_id) if raw_preset_id not in (None, "") else None
    raw_scene_id = data.get("scene_id")
    scene_id = int(raw_scene_id) if raw_scene_id not in (None, "") else None
    overrides_str = canonical_overrides_json(data.get("setting_overrides_json"))
    raw_vsync = data.get("tested_v_sync_condition")
    vsync_cond = str(raw_vsync).strip() if raw_vsync not in (None, "") else None
    vsync_prov = None if (vsync_cond is None or vsync_cond == "OFF") else (data.get("tested_v_sync_provider") or None)
    cap_val, cap_prov = normalize_cap_pair(data.get("tested_framerate_cap"), data.get("tested_framerate_cap_provider"))
    if "input_stimulus" in data:
        raw_stim = data.get("input_stimulus")
        stim_norm = (str(raw_stim).strip().upper() or None) if raw_stim not in (None, "") else None
    else:
        stim_norm = "CLICK"
    action_norm = (str(data.get("input_action") or "").strip() or None)
    drv_norm = (str(data.get("gpu_driver_version") or "").strip() or None)
    raw_disp_id = data.get("display_id")
    disp_id = int(raw_disp_id) if raw_disp_id not in (None, "") else None
    raw_hz = data.get("tested_refresh_rate_hz")
    hz_val = float(raw_hz) if raw_hz not in (None, "") else None
    raw_vrr = data.get("tested_vrr_condition")
    vrr_val = int(bool(raw_vrr)) if raw_vrr is not None else None
    params: list[Any] = [
        int(data["application_id"]),
        version_id,
        preset_id,
        scene_id,
        overrides_str,
        data.get("operating_system_id"),
        data.get("system_profile_id"),
        drv_norm,
        disp_id,
        data.get("peripheral_id"),
        data.get("tested_resolution_w"),
        data.get("tested_resolution_h"),
        hz_val,
        vsync_cond,
        vsync_prov,
        vrr_val,
        cap_val,
        cap_prov,
        stim_norm,
        action_norm,
        str(stack_key),
    ]
    return " AND ".join(clauses), params


def _preferred_metrics(input_stimulus: str, stage_filter: str | None = None) -> list[str]:
    is_click = str(input_stimulus or "CLICK").upper() in ("CLICK", "HOLD_CLICK")
    pc_order = (
        ["PM_PC_LATENCY", "CFX_PC_LATENCY", "PM_CLICK_TO_PHOTON", "PM_ALL_INPUT_TO_PHOTON"]
        if is_click
        else ["PM_PC_LATENCY", "CFX_PC_LATENCY", "PM_ALL_INPUT_TO_PHOTON", "PM_CLICK_TO_PHOTON"]
    )
    if stage_filter == "END_TO_END":
        return ["OSLTT_TOTAL"]
    if stage_filter == "PC_LATENCY":
        return pc_order
    return ["OSLTT_TOTAL", *pc_order, "PM_INSTRUMENTED"]


def _pick_metric_series(
    available_metrics: set[str],
    input_stimulus: str,
    stage_filter: str | None = None,
) -> str | None:
    for metric in _preferred_metrics(input_stimulus, stage_filter=stage_filter):
        if metric in available_metrics:
            return metric
    return None


def aggregate_case_run_metrics(
    metrics_by_run: dict[int, dict[str, list[float]]],
    input_stimulus: str,
) -> dict[str, Any]:
    """Resolve one canonical primary latency metric for a test case without mixing HW and SW runs.

    If ANY run in the case has valid ``OSLTT_TOTAL`` (HW E2E) samples, the case's primary metric
    is ``OSLTT_TOTAL`` and only runs containing ``OSLTT_TOTAL`` are marked ``included_in_aggregate``.
    Otherwise, the case falls back to the highest-priority software PC latency metric across runs.
    """
    avail_case_metrics = {
        metric
        for run_dict in metrics_by_run.values()
        for metric, vals in run_dict.items()
        if vals
    }
    case_primary_metric = _pick_metric_series(avail_case_metrics, input_stimulus)

    pooled_vals: list[float] = []
    run_info: dict[int, dict[str, Any]] = {}
    for rid, run_dict in metrics_by_run.items():
        avail_run = {m for m, vals in run_dict.items() if vals}
        run_metric = _pick_metric_series(avail_run, input_stimulus)
        if case_primary_metric and run_dict.get(case_primary_metric):
            included = True
            display_metric = case_primary_metric
            vals = list(run_dict[case_primary_metric])
            pooled_vals.extend(vals)
        else:
            included = False
            display_metric = run_metric
            vals = list(run_dict[run_metric]) if run_metric else []

        run_info[rid] = {
            "metric_source": display_metric,
            "included_in_aggregate": included,
            "values": vals,
            "stats": compute_latency_stats(vals),
        }

    return {
        "case_primary_metric": case_primary_metric,
        "pooled_values": pooled_vals,
        "aggregate_stats": compute_latency_stats(pooled_vals),
        "runs": run_info,
    }


def _load_tech_stacks_for_cases(
    conn: sqlite3.Connection, case_ids: list[int]
) -> dict[int, list[dict[str, Any]]]:
    if not case_ids:
        return {}
    stacks: dict[int, list[dict[str, Any]]] = defaultdict(list)
    chunk_size = 500
    for i in range(0, len(case_ids), chunk_size):
        chunk = case_ids[i : i + chunk_size]
        placeholders = ", ".join("?" for _ in chunk)
        rows = conn.execute(
            f"""
            SELECT l.test_case_id,
                   l.pipeline_order,
                   cfg.id AS config_id,
                   cfg.technology_id,
                   cfg.app_version,
                   cfg.model_version,
                   cfg.quality_preset,
                   cfg.scaling_mode,
                   cfg.render_scale_pct,
                   cfg.model_preset,
                   cfg.model_variant,
                   cfg.instruction,
                   cfg.mode,
                   cfg.multiplier,
                   cfg.target_fps,
                   cfg.extra_params,
                   t.name AS technology_name,
                   t.vendor,
                   t.integration_layer,
                   t.mechanism,
                   t.stage_category,
                   t.reduces_latency,
                   t.generates_frames,
                   t.upscales_frames,
                   t.denoises_frames
            FROM lnk_case_tech_config l
            JOIN pipeline_tech_config cfg ON cfg.id = l.tech_config_id
            JOIN pipeline_technology t ON t.id = cfg.technology_id
            WHERE l.test_case_id IN ({placeholders})
            ORDER BY l.test_case_id ASC, l.pipeline_order ASC;
            """,
            chunk,
        ).fetchall()
        for r in rows:
            stacks[int(r["test_case_id"])].append(dict(r))
    return stacks


def _attach_stack_summary(tc: dict[str, Any], stack: list[dict[str, Any]]) -> None:
    """Attach composable tech_stack list + derived convenience fields onto a test_case dict."""
    tc["tech_stack"] = stack
    tc["tech_config_ids"] = [int(s["config_id"]) for s in stack]
    fg_items = [s for s in stack if s.get("generates_frames")]
    tc["has_frame_gen"] = len(fg_items) > 0

    eff_mult = 1.0
    for item in fg_items:
        if item.get("mode") in ("FIXED", "WARP_EXTRA_FRAMES") and item.get("multiplier"):
            eff_mult *= float(item["multiplier"])
    tc["effective_fg_multiplier"] = eff_mult

    # Primary FG item (last frame-generating stage, e.g. LSFG if stacked, or Reflex 2 / DLSS-MFG)
    primary_fg = fg_items[-1] if fg_items else None
    tc["fg_technology"] = primary_fg["technology_name"] if primary_fg else None
    tc["fg_app_version"] = primary_fg["app_version"] if primary_fg else None
    tc["fg_model_version"] = primary_fg["model_version"] if primary_fg else None
    tc["fg_mode"] = primary_fg["mode"] if primary_fg else None
    tc["fg_multiplier"] = primary_fg["multiplier"] if primary_fg else None
    tc["fg_target_fps"] = primary_fg["target_fps"] if primary_fg else None
    tc["fg_quality_preset"] = primary_fg["quality_preset"] if primary_fg else None
    tc["fg_extra_params"] = primary_fg["extra_params"] if primary_fg else None

    lat_items = [
        s
        for s in stack
        if s.get("reduces_latency")
        and not s.get("generates_frames")
        and not is_reconstruction_tech(s)
    ]
    tc["tested_latency_reduction_tech"] = (
        " + ".join(s["technology_name"] for s in lat_items) if lat_items else None
    )

    recon_items = [s for s in stack if is_reconstruction_tech(s)]
    den_items = [s for s in stack if s.get("denoises_frames")]
    tc["reconstruction_stages"] = recon_items
    tc["upscaling_stages"] = recon_items
    tc["denoiser_stages"] = den_items
    primary_rec = recon_items[-1] if recon_items else None
    tc["reconstruction_technology"] = primary_rec["technology_name"] if primary_rec else None
    tc["reconstruction_scaling_mode"] = primary_rec.get("scaling_mode") if primary_rec else None
    tc["reconstruction_render_scale_pct"] = primary_rec.get("render_scale_pct") if primary_rec else None
    tc["reconstruction_model_preset"] = primary_rec.get("model_preset") if primary_rec else None
    tc["reconstruction_model_variant"] = primary_rec.get("model_variant") if primary_rec else None
    tc["reconstruction_instruction"] = primary_rec.get("instruction") if primary_rec else None
    tc["upscaling_technology"] = tc["reconstruction_technology"]
    tc["upscaling_quality_preset"] = (
        (primary_rec.get("scaling_mode") or primary_rec.get("quality_preset")) if primary_rec else None
    )
    tc["denoiser_technology"] = den_items[-1]["technology_name"] if den_items else None

    # Effective settings & sparse overrides
    tc["setting_overrides"] = parse_json_dict(tc.get("setting_overrides_json"))
    tc["effective_settings"] = resolve_effective_settings(
        tc.get("app_settings_json"),
        tc.get("setting_overrides_json"),
    )

    # Display app string
    title = str(tc.get("app_title") or "Unknown")
    preset = tc.get("app_preset_name")
    tc["tested_app"] = f"{title} ({preset})" if preset else title


_PROFILE_LOGGER = logging.getLogger("latency_lab.profile")
_SUMMARY_CACHE_LOCK = threading.Lock()
_PROJECT_CASES_CACHE: dict[tuple[Any, int], tuple[list[dict[str, Any]], dict[str, Any]]] = {}
_REF_DATA_CACHE: dict[Any, dict[str, list[dict[str, Any]]]] = {}
_PROJECTS_LIST_CACHE: dict[Any, list[dict[str, Any]]] = {}
# Per-capture immutable sample/breakdown/stats LRU cache keyed by (db_key, source_system, capture_id)
_CAPTURE_SAMPLES_CACHE: OrderedDict[tuple[str, str, int], dict[str, Any]] = OrderedDict()
_CAPTURE_SAMPLES_CACHE_MAX = 512
# Last db_mutation_version written by services.py (detects out-of-band raw SQL writes cleanly)
_KNOWN_SERVICES_MUTATION_VER: dict[str, int] = {}
_CACHE_STATS: dict[str, int] = {"hits": 0, "misses": 0, "capture_hits": 0, "capture_misses": 0}
_LAST_PROFILE: dict[str, dict[str, Any]] = {}


def _profiling_enabled() -> bool:
    return get_env_bool("PROFILE", default=False)


def log_slow_operation(stage: str, elapsed_ms: float, *, threshold_ms: float = 50.0, detail: str = "") -> None:
    """When BACK_PORCH_PROFILE=1 (or legacy LATENCY_LAB_PROFILE=1), warn if an operation exceeds threshold_ms."""
    if _profiling_enabled() and elapsed_ms >= threshold_ms:
        suffix = f" ({detail})" if detail else ""
        _PROFILE_LOGGER.warning("[slow:%s] %.1f ms (threshold %.0f ms)%s", stage, elapsed_ms, threshold_ms, suffix)


def _record_profile(stage: str, metrics: dict[str, Any]) -> None:
    _LAST_PROFILE[stage] = dict(metrics)
    if _profiling_enabled():
        parts = " | ".join(f"{k}={v}" for k, v in metrics.items())
        _PROFILE_LOGGER.warning("[profile:%s] %s", stage, parts)
        tot = metrics.get("total_ms")
        if isinstance(tot, (int, float)) and tot >= 50.0:
            _PROFILE_LOGGER.warning("[slow:%s] %.1f ms", stage, float(tot))


def invalidate_summary_cache() -> None:
    """Clear all in-memory summary and per-capture caches."""
    with _SUMMARY_CACHE_LOCK:
        _PROJECT_CASES_CACHE.clear()
        _REF_DATA_CACHE.clear()
        _PROJECTS_LIST_CACHE.clear()
        _CAPTURE_SAMPLES_CACHE.clear()
        _KNOWN_SERVICES_MUTATION_VER.clear()


def get_summary_cache_stats() -> dict[str, int]:
    """Return in-memory summary cache hit/miss counters and current entry counts."""
    with _SUMMARY_CACHE_LOCK:
        return {
            "hits": _CACHE_STATS["hits"],
            "misses": _CACHE_STATS["misses"],
            "capture_hits": _CACHE_STATS["capture_hits"],
            "capture_misses": _CACHE_STATS["capture_misses"],
            "project_entries": len(_PROJECT_CASES_CACHE),
            "ref_entries": len(_REF_DATA_CACHE),
            "projects_list_entries": len(_PROJECTS_LIST_CACHE),
            "capture_entries": len(_CAPTURE_SAMPLES_CACHE),
        }


def _mark_services_mutation(
    *,
    affected_project_ids: Sequence[int] | set[int] | None = None,
    evicted_capture_ids: Sequence[int] | set[int] | None = None,
    ref_data_changed: bool = False,
) -> None:
    """
    Record an in-process mutation performed via services.py so:
      1. Untouched captures remain hot in _CAPTURE_SAMPLES_CACHE (only evicted_capture_ids drop).
      2. Untouched sibling projects in _PROJECT_CASES_CACHE are re-keyed to the new DB token
         so deleting/updating a run in Project A does NOT evict Project B.
      3. Reference data cache stays warm when no reference table changed.
    Out-of-band direct SQL writes bypass this helper and automatically clear caches on next token check.
    """
    with get_connection() as conn:
        new_token = get_db_cache_token(conn)
    if new_token is None:
        return
    db_key, new_mut_ver = new_token[0], int(new_token[1])
    aff_pids = {int(p) for p in (affected_project_ids or ()) if p is not None}
    evict_caps = {int(c) for c in (evicted_capture_ids or ()) if c is not None}

    with _SUMMARY_CACHE_LOCK:
        prev_known = _KNOWN_SERVICES_MUTATION_VER.get(db_key)
        can_rekey = prev_known is not None and new_mut_ver == prev_known + 1
        _KNOWN_SERVICES_MUTATION_VER[db_key] = new_mut_ver

        if not can_rekey and prev_known is not None and new_mut_ver != prev_known:
            # An untracked out-of-band SQL write happened between prev_known and this mutation
            for k in [k for k in _CAPTURE_SAMPLES_CACHE if k[0] == db_key]:
                del _CAPTURE_SAMPLES_CACHE[k]
        elif evict_caps:
            for k in [k for k in _CAPTURE_SAMPLES_CACHE if k[0] == db_key and k[2] in evict_caps]:
                del _CAPTURE_SAMPLES_CACHE[k]

        # Re-key untouched sibling projects only when no out-of-band write intervened
        if affected_project_ids is not None:
            to_rekey: list[tuple[tuple[Any, int], tuple[list[dict[str, Any]], dict[str, Any]]]] = []
            for k in list(_PROJECT_CASES_CACHE.keys()):
                tok, pid = k
                if tok[0] != db_key:
                    continue
                val = _PROJECT_CASES_CACHE.pop(k)
                if can_rekey and int(tok[1]) == prev_known and pid not in aff_pids:
                    to_rekey.append(((new_token, pid), val))
            for nk, val in to_rekey:
                _PROJECT_CASES_CACHE[nk] = val
        elif ref_data_changed:
            for k in [k for k in _PROJECT_CASES_CACHE if k[0][0] == db_key]:
                del _PROJECT_CASES_CACHE[k]

        # Preserve _REF_DATA_CACHE only when ref data did not change AND no out-of-band write intervened
        if ref_data_changed:
            for k in [k for k in _REF_DATA_CACHE if k[0] == db_key]:
                del _REF_DATA_CACHE[k]
        else:
            for k in list(_REF_DATA_CACHE.keys()):
                if k[0] == db_key and k != new_token:
                    val = _REF_DATA_CACHE.pop(k)
                    if can_rekey and int(k[1]) == prev_known:
                        _REF_DATA_CACHE[new_token] = val


def _sync_capture_cache_for_token(token: Any) -> str | None:
    """Verify _CAPTURE_SAMPLES_CACHE against token; clear DB entries if an out-of-band write occurred."""
    if token is None:
        return None
    db_key, cur_mut_ver = token[0], int(token[1])
    with _SUMMARY_CACHE_LOCK:
        known = _KNOWN_SERVICES_MUTATION_VER.get(db_key)
        if known is None:
            _KNOWN_SERVICES_MUTATION_VER[db_key] = cur_mut_ver
        elif known != cur_mut_ver:
            # Out-of-band direct SQL write detected -> clear per-capture cache for this DB
            for k in [k for k in _CAPTURE_SAMPLES_CACHE if k[0] == db_key]:
                del _CAPTURE_SAMPLES_CACHE[k]
            _KNOWN_SERVICES_MUTATION_VER[db_key] = cur_mut_ver
    return db_key


def _compute_pm_breakdown_for_rows(
    rows: list[tuple[Any, ...]],
    col_priority: list[tuple[int, str]],
) -> dict[str, Any] | None:
    """Compute exact PresentMon pipeline breakdown from (pc, ctp, aip, inst, render, ud) tuples."""
    chosen = None
    for col_idx, metric_code in col_priority:
        valid = [r for r in rows if r[col_idx] is not None]
        if valid:
            chosen = (col_idx, metric_code, valid)
            break
    if not chosen:
        return None
    col_idx, metric_code, valid = chosen
    inst_valid = [r for r in valid if r[3] is not None]
    os_sampling: float | None = None
    game_cpu: float | None = None
    use_rows = valid
    if len(inst_valid) >= max(1, int(len(valid) * 0.5)):
        n_inst = float(len(inst_valid))
        inst_pc = sum(float(r[col_idx]) for r in inst_valid) / n_inst
        inst_val = sum(float(r[3]) for r in inst_valid) / n_inst
        inst_ud = sum(float(r[5]) for r in inst_valid) / n_inst
        cand_os = inst_pc - inst_val
        cand_game = inst_val - inst_ud
        if cand_os >= 0.0 and cand_game >= 0.0:
            use_rows = inst_valid
            os_sampling = cand_os
            game_cpu = cand_game

    n_use = float(len(use_rows))
    pm_pc = sum(float(r[col_idx]) for r in use_rows) / n_use
    until_disp = sum(float(r[5]) for r in use_rows) / n_use
    render = sum(float(r[4]) for r in use_rows) / n_use
    return {
        "n_samples": len(use_rows),
        "source_metric": metric_code,
        "pm_pc_ms": pm_pc,
        "os_sampling_ms": os_sampling,
        "game_cpu_ms": game_cpu,
        "os_game_cpu_ms": pm_pc - until_disp,
        "render_ms": render,
        "flip_wait_ms": until_disp - render,
        "until_displayed_ms": until_disp,
    }


def _compute_cfx_breakdown_for_rows(rows: list[tuple[Any, Any, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    valid_ud = [r for r in rows if r[1] is not None]
    if valid_ud:
        use_rows = valid_ud
        valid_urc = [
            r for r in use_rows
            if r[2] is not None and 0.0 < float(r[2]) <= float(r[1])
        ]
        if len(valid_urc) >= max(1, int(len(use_rows) * 0.5)):
            use_rows = valid_urc
            n_u = float(len(use_rows))
            pm_pc = sum(float(r[0]) for r in use_rows) / n_u
            until_disp: float | None = sum(float(r[1]) for r in use_rows) / n_u
            render_ms: float | None = sum(float(r[2]) for r in use_rows) / n_u
            flip_wait_ms: float | None = float(until_disp) - float(render_ms)
        else:
            n_u = float(len(use_rows))
            pm_pc = sum(float(r[0]) for r in use_rows) / n_u
            until_disp = sum(float(r[1]) for r in use_rows) / n_u
            render_ms = None
            flip_wait_ms = until_disp
        os_game = pm_pc - float(until_disp)
    else:
        use_rows = rows
        pm_pc = sum(float(r[0]) for r in use_rows) / float(len(use_rows))
        until_disp = None
        render_ms = None
        flip_wait_ms = None
        os_game = pm_pc

    return {
        "n_samples": len(use_rows),
        "source_metric": "CFX_PC_LATENCY",
        "source_system": "CAPFRAMEX",
        "pm_pc_ms": pm_pc,
        "os_sampling_ms": None,
        "game_cpu_ms": None,
        "os_game_cpu_ms": os_game,
        "render_ms": render_ms,
        "flip_wait_ms": flip_wait_ms,
        "until_displayed_ms": until_disp,
    }


def _ensure_captures_cached(
    conn: sqlite3.Connection,
    cap_pairs: Sequence[tuple[int, str]] | set[tuple[int, str]],
) -> dict[tuple[int, str], dict[str, Any]]:
    """
    Return exact per-capture latency arrays, precomputed PC stats, and pipeline breakdowns
    for every ``(capture_id, source_system)`` in ``cap_pairs``, querying SQLite ONLY for
    uncached captures in a single indexed pass per source table.
    """
    uniq_pairs = {(int(cid), str(src).upper()) for cid, src in cap_pairs if cid is not None and src}
    if not uniq_pairs:
        return {}

    token = get_db_cache_token(conn)
    db_key = _sync_capture_cache_for_token(token)

    result: dict[tuple[int, str], dict[str, Any]] = {}
    missing_by_src: dict[str, list[int]] = defaultdict(list)

    if db_key is not None:
        with _SUMMARY_CACHE_LOCK:
            for cid, src in uniq_pairs:
                ck = (db_key, src, cid)
                hit = _CAPTURE_SAMPLES_CACHE.get(ck)
                if hit is not None:
                    _CAPTURE_SAMPLES_CACHE.move_to_end(ck)
                    result[(cid, src)] = hit
                    _CACHE_STATS["capture_hits"] += 1
                else:
                    missing_by_src[src].append(cid)
                    _CACHE_STATS["capture_misses"] += 1
    else:
        for cid, src in uniq_pairs:
            missing_by_src[src].append(cid)

    if not missing_by_src:
        return result

    t0 = time.perf_counter()
    cur = conn.cursor()
    cur.row_factory = None
    newly_loaded: dict[tuple[int, str], dict[str, Any]] = {}

    # 1. OSLTT captures (single pass: valid totals + derived t_centroid/t50/t90 + breakdown means; NEVER joins sat_osltt_waveform)
    osltt_ids = sorted(missing_by_src.get("OSLTT") or ())
    if osltt_ids:
        o_totals: dict[int, list[float]] = {c: [] for c in osltt_ids}
        o_centroids: dict[int, list[float]] = {c: [] for c in osltt_ids}
        o_t50s: dict[int, list[float]] = {c: [] for c in osltt_ids}
        o_t90s: dict[int, list[float]] = {c: [] for c in osltt_ids}
        o_clicks: dict[int, list[float]] = {c: [] for c in osltt_ids}
        o_procs: dict[int, list[float]] = {c: [] for c in osltt_ids}
        o_disps: dict[int, list[float]] = {c: [] for c in osltt_ids}
        for i in range(0, len(osltt_ids), 500):
            chunk = osltt_ids[i : i + 500]
            ph = ", ".join("?" for _ in chunk)
            for cap_id, clk, proc, disp, tot, t50, t90, tcent in cur.execute(
                f"""
                SELECT capture_id, click_time_ms, processing_latency_ms, display_latency_ms,
                       total_system_input_lag_ms, t50_ms, t90_ms, t_centroid_ms
                FROM sat_osltt_latency
                WHERE capture_id IN ({ph}) AND is_excluded = 0 AND total_system_input_lag_ms IS NOT NULL
                ORDER BY capture_id ASC, shot_number ASC;
                """,
                chunk,
            ):
                o_totals[cap_id].append(float(tot))
                if tcent is not None:
                    o_centroids[cap_id].append(float(tcent))
                if t50 is not None:
                    o_t50s[cap_id].append(float(t50))
                if t90 is not None:
                    o_t90s[cap_id].append(float(t90))
                if clk is not None:
                    o_clicks[cap_id].append(float(clk))
                if proc is not None:
                    o_procs[cap_id].append(float(proc))
                if disp is not None:
                    o_disps[cap_id].append(float(disp))
        for cap_id in osltt_ids:
            tots = o_totals[cap_id]
            cents = o_centroids[cap_id]
            t50s = o_t50s[cap_id]
            t90s = o_t90s[cap_id]
            bd = None
            if tots:
                n = len(tots)
                bd = {
                    "n_shots": n,
                    "hid_ms": (sum(o_clicks[cap_id]) / len(o_clicks[cap_id])) if o_clicks[cap_id] else 0.0,
                    "proc_ms": (sum(o_procs[cap_id]) / len(o_procs[cap_id])) if o_procs[cap_id] else 0.0,
                    "disp_ms": (sum(o_disps[cap_id]) / len(o_disps[cap_id])) if o_disps[cap_id] else 0.0,
                    "e2e_ms": sum(tots) / n,
                }
            m_out: dict[str, list[float]] = {}
            if tots:
                m_out["OSLTT_TOTAL"] = tots
            if cents:
                m_out["OSLTT_CENTROID"] = cents
            if t50s:
                m_out["OSLTT_T50"] = t50s
            if t90s:
                m_out["OSLTT_T90"] = t90s
            newly_loaded[(cap_id, "OSLTT")] = {
                "metrics": m_out,
                "valid_count": len(tots),
                "pc_stats": {},
                "breakdown": bd,
            }

    # 2. PresentMon captures (decode compressed columnar BLOBs via series_store; NEVER raw SQL)
    pm_ids = sorted(missing_by_src.get("PRESENTMON") or ())
    if pm_ids:
        pm_series_map = read_pm_frame_series_bulk(
            conn,
            pm_ids,
            columns=(
                "pc_latency_ms",
                "click_to_photon_ms",
                "all_input_to_photon_ms",
                "instrumented_latency_ms",
                "render_present_latency_ms",
                "until_displayed_ms",
                "is_excluded",
            ),
        )
        click_prio = [(0, "PM_PC_LATENCY"), (1, "PM_CLICK_TO_PHOTON"), (2, "PM_ALL_INPUT_TO_PHOTON")]
        move_prio = [(0, "PM_PC_LATENCY"), (2, "PM_ALL_INPUT_TO_PHOTON"), (1, "PM_CLICK_TO_PHOTON")]

        for cap_id in pm_ids:
            s_cols = pm_series_map.get(cap_id)
            if not s_cols:
                newly_loaded[(cap_id, "PRESENTMON")] = {
                    "metrics": {},
                    "valid_count": 0,
                    "pc_stats": {},
                    "breakdown_click": None,
                    "breakdown_nonclick": None,
                }
                continue

            # Determine row count & valid (non-excluded) mask
            first_arr = next(iter(s_cols.values()))
            n_rows = int(first_arr.shape[0])
            excl = s_cols.get("is_excluded")
            valid_mask = (excl == 0) if excl is not None else np.ones(n_rows, dtype=bool)
            valid_count = int(np.count_nonzero(valid_mask))

            def _col_valid(name: str) -> np.ndarray | None:
                arr = s_cols.get(name)
                if arr is None:
                    return None
                return arr[valid_mask].astype(np.float64, copy=False)

            pc_arr = _col_valid("pc_latency_ms")
            ctp_arr = _col_valid("click_to_photon_ms")
            aip_arr = _col_valid("all_input_to_photon_ms")
            inst_arr = _col_valid("instrumented_latency_ms")
            rp_arr = _col_valid("render_present_latency_ms")
            ud_arr = _col_valid("until_displayed_ms")

            m_dict: dict[str, list[float]] = {}
            for m_key, arr in (
                ("PM_PC_LATENCY", pc_arr),
                ("PM_CLICK_TO_PHOTON", ctp_arr),
                ("PM_ALL_INPUT_TO_PHOTON", aip_arr),
                ("PM_INSTRUMENTED", inst_arr),
            ):
                if arr is not None:
                    fin = arr[np.isfinite(arr)]
                    if fin.size > 0:
                        m_dict[m_key] = fin.tolist()

            pc_st: dict[str, dict[str, Any]] = {}
            for m_k in ("PM_PC_LATENCY", "PM_CLICK_TO_PHOTON", "PM_ALL_INPUT_TO_PHOTON"):
                if m_k in m_dict:
                    pc_st[m_k] = compute_latency_stats(m_dict[m_k])

            b_rows: list[tuple[Any, ...]] = []
            if ud_arr is not None and rp_arr is not None and valid_count > 0:
                bd_mask = np.isfinite(ud_arr) & np.isfinite(rp_arr)
                if np.any(bd_mask):
                    idxs = np.flatnonzero(bd_mask)
                    pc_list = pc_arr[idxs].tolist() if pc_arr is not None else [None] * len(idxs)
                    ctp_list = ctp_arr[idxs].tolist() if ctp_arr is not None else [None] * len(idxs)
                    aip_list = aip_arr[idxs].tolist() if aip_arr is not None else [None] * len(idxs)
                    inst_list = inst_arr[idxs].tolist() if inst_arr is not None else [None] * len(idxs)
                    rp_list = rp_arr[idxs].tolist()
                    ud_list = ud_arr[idxs].tolist()
                    b_rows = [
                        (
                            v_pc if (v_pc is not None and math.isfinite(v_pc)) else None,
                            v_ctp if (v_ctp is not None and math.isfinite(v_ctp)) else None,
                            v_aip if (v_aip is not None and math.isfinite(v_aip)) else None,
                            v_inst if (v_inst is not None and math.isfinite(v_inst)) else None,
                            v_rp,
                            v_ud,
                        )
                        for v_pc, v_ctp, v_aip, v_inst, v_rp, v_ud in zip(
                            pc_list, ctp_list, aip_list, inst_list, rp_list, ud_list
                        )
                    ]

            newly_loaded[(cap_id, "PRESENTMON")] = {
                "metrics": m_dict,
                "valid_count": valid_count,
                "pc_stats": pc_st,
                "breakdown_click": _compute_pm_breakdown_for_rows(b_rows, click_prio) if b_rows else None,
                "breakdown_nonclick": _compute_pm_breakdown_for_rows(b_rows, move_prio) if b_rows else None,
            }

    # 3. CapFrameX captures (decode compressed columnar BLOBs via series_store; NEVER raw SQL)
    cfx_ids = sorted(missing_by_src.get("CAPFRAMEX") or ())
    if cfx_ids:
        cfx_series_map = read_cfx_frame_series_bulk(
            conn,
            cfx_ids,
            columns=("pc_latency_ms", "until_displayed_ms", "until_render_complete_ms", "is_excluded"),
        )
        for cap_id in cfx_ids:
            s_cols = cfx_series_map.get(cap_id)
            if not s_cols or "pc_latency_ms" not in s_cols:
                newly_loaded[(cap_id, "CAPFRAMEX")] = {
                    "metrics": {},
                    "valid_count": 0,
                    "pc_stats": {},
                    "breakdown": None,
                }
                continue
            pc_raw = s_cols["pc_latency_ms"].astype(np.float64, copy=False)
            excl = s_cols.get("is_excluded")
            valid_mask = ((excl == 0) if excl is not None else np.ones(pc_raw.shape[0], dtype=bool)) & np.isfinite(pc_raw)
            vals = pc_raw[valid_mask].tolist()
            ud_raw = s_cols.get("until_displayed_ms")
            urc_raw = s_cols.get("until_render_complete_ms")
            ud_list = (
                [v if math.isfinite(v) else None for v in ud_raw[valid_mask].astype(np.float64, copy=False).tolist()]
                if ud_raw is not None
                else [None] * len(vals)
            )
            urc_list = (
                [v if math.isfinite(v) else None for v in urc_raw[valid_mask].astype(np.float64, copy=False).tolist()]
                if urc_raw is not None
                else [None] * len(vals)
            )
            cfx_bd_rows = list(zip(vals, ud_list, urc_list))
            newly_loaded[(cap_id, "CAPFRAMEX")] = {
                "metrics": {"CFX_PC_LATENCY": vals} if vals else {},
                "valid_count": len(vals),
                "pc_stats": {"CFX_PC_LATENCY": compute_latency_stats(vals)} if vals else {},
                "breakdown": _compute_cfx_breakdown_for_rows(cfx_bd_rows) if cfx_bd_rows else None,
            }

    if db_key is not None and newly_loaded:
        with _SUMMARY_CACHE_LOCK:
            for (cid, src), entry in newly_loaded.items():
                ck = (db_key, src, cid)
                _CAPTURE_SAMPLES_CACHE[ck] = entry
                _CAPTURE_SAMPLES_CACHE.move_to_end(ck)
                while len(_CAPTURE_SAMPLES_CACHE) > _CAPTURE_SAMPLES_CACHE_MAX:
                    _CAPTURE_SAMPLES_CACHE.popitem(last=False)

    result.update(newly_loaded)
    log_slow_operation(
        "ensure_captures_cached",
        (time.perf_counter() - t0) * 1000.0,
        detail=f"loaded={len(newly_loaded)} (osltt={len(osltt_ids)}, pm={len(pm_ids)}, cfx={len(cfx_ids)})",
    )
    return result


def _load_hw_and_ft_for_runs(
    conn: sqlite3.Connection,
    run_ids: Sequence[int],
) -> tuple[dict[int, dict[str, Any]], dict[int, str], dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """
    Direct indexed fetch of coalesced HW telemetry + preferred Frame Time + raw PM frametime
    for the given ``run_ids``, avoiding full-table view scans on ``vw_run_hw_telemetry_coalesced``
    and ``vw_run_frame_time``.

    Returns ``(hw_by_run, hw_source_by_run, ft_by_run, pm_ft_by_run)``.
    """
    uniq_runs = sorted({int(r) for r in run_ids if r is not None})
    if not uniq_runs:
        return {}, {}, {}, {}

    cfx_hw_by_run: dict[int, dict[str, Any]] = {}
    pm_hw_by_run: dict[int, dict[str, Any]] = {}
    cfx_ft_by_run: dict[int, dict[str, Any]] = {}
    pm_ft_by_run: dict[int, dict[str, Any]] = {}

    for i in range(0, len(uniq_runs), 500):
        chunk = uniq_runs[i : i + 500]
        ph = ", ".join("?" for _ in chunk)

        for r in conn.execute(
            f"""
            SELECT lrc.test_run_id, s.*
            FROM lnk_run_capture lrc
            JOIN sat_cfx_hw_telemetry s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph});
            """,
            chunk,
        ):
            cfx_hw_by_run[int(r["test_run_id"])] = dict(r)

        for r in conn.execute(
            f"""
            SELECT lrc.test_run_id, s.*
            FROM lnk_run_capture lrc
            JOIN sat_pm_hw_telemetry s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph});
            """,
            chunk,
        ):
            pm_hw_by_run[int(r["test_run_id"])] = dict(r)

        for r in conn.execute(
            f"""
            SELECT lrc.test_run_id, s.*
            FROM lnk_run_capture lrc
            JOIN sat_pm_frametime s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph});
            """,
            chunk,
        ):
            pm_ft_by_run[int(r["test_run_id"])] = dict(r)

        for r in conn.execute(
            f"""
            SELECT lrc.test_run_id, s.*
            FROM lnk_run_capture lrc
            JOIN sat_cfx_frametime s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph});
            """,
            chunk,
        ):
            cfx_ft_by_run[int(r["test_run_id"])] = dict(r)

    hw_by_run: dict[int, dict[str, Any]] = {}
    hw_source_by_run: dict[int, str] = {}
    ft_by_run: dict[int, dict[str, Any]] = {}

    def _coal(cfx_d: dict[str, Any] | None, cfx_k: str, pm_d: dict[str, Any] | None, pm_k: str) -> Any:
        if cfx_d is not None and cfx_d.get(cfx_k) is not None:
            return cfx_d.get(cfx_k)
        if pm_d is not None and pm_d.get(pm_k) is not None:
            return pm_d.get(pm_k)
        return None

    for rid in uniq_runs:
        c_hw = cfx_hw_by_run.get(rid)
        p_hw = pm_hw_by_run.get(rid)
        if c_hw is not None or p_hw is not None:
            hw_source_by_run[rid] = "CAPFRAMEX" if c_hw is not None else "PRESENTMON"
            hw_by_run[rid] = {
                "test_run_id": rid,
                "avg_gpu_load_pct": _coal(c_hw, "avg_gpu_core_load_pct", p_hw, "avg_gpu_load_pct"),
                "avg_gpu_power_w": _coal(c_hw, "avg_gpu_power_w", p_hw, "avg_gpu_power_w"),
                "avg_gpu_temp_c": _coal(c_hw, "avg_gpu_temp_c", p_hw, "avg_gpu_temp_c"),
                "avg_gpu_clock_mhz": _coal(c_hw, "avg_gpu_core_clock_mhz", p_hw, "avg_gpu_clock_mhz"),
                "avg_gpu_power_limit_pct": c_hw.get("avg_gpu_power_limit_pct") if c_hw else None,
                "avg_vram_used_mb": _coal(c_hw, "avg_vram_used_mb", p_hw, "avg_vram_used_mb"),
                "avg_cpu_total_load_pct": _coal(c_hw, "avg_cpu_total_load_pct", p_hw, "avg_cpu_load_pct"),
                "avg_cpu_core_max_load_pct": c_hw.get("avg_cpu_core_max_load_pct") if c_hw else None,
                "avg_cpu_clock_mhz": _coal(c_hw, "avg_cpu_core_clock_mhz", p_hw, "avg_cpu_clock_mhz"),
                "avg_cpu_power_w": _coal(c_hw, "avg_cpu_power_w", p_hw, "avg_cpu_power_w"),
                "avg_cpu_temp_c": _coal(c_hw, "avg_cpu_temp_c", p_hw, "avg_cpu_temp_c"),
            }

        p_ft = pm_ft_by_run.get(rid)
        c_ft = cfx_ft_by_run.get(rid)
        if p_ft is not None:
            gpu_b = p_ft.get("avg_ms_gpu_busy")
            pres = p_ft.get("avg_ms_between_presents")
            busy_pct = (float(gpu_b) / float(pres) * 100.0) if (gpu_b and float(gpu_b) > 0 and pres and float(pres) > 0) else None
            ft_by_run[rid] = {
                "test_run_id": rid,
                "capture_id": p_ft["capture_id"],
                "source_system": "PRESENTMON",
                "source_priority": 1,
                "avg_ms_between_presents": pres,
                "p99_ms_between_presents": p_ft.get("p99_ms_between_presents"),
                "p999_ms_between_presents": p_ft.get("p999_ms_between_presents"),
                "avg_ms_between_display_change": p_ft.get("avg_ms_between_display_change"),
                "p99_ms_between_display_change": p_ft.get("p99_ms_between_display_change"),
                "p999_ms_between_display_change": p_ft.get("p999_ms_between_display_change"),
                "avg_gpu_busy_ms": gpu_b,
                "avg_gpu_busy_pct": busy_pct,
                "avg_ms_gpu_wait": p_ft.get("avg_ms_gpu_wait"),
                "avg_ms_cpu_busy": p_ft.get("avg_ms_cpu_busy"),
                "avg_ms_cpu_wait": p_ft.get("avg_ms_cpu_wait"),
                "avg_ms_until_displayed": p_ft.get("avg_ms_until_displayed"),
                "avg_ms_in_present_api": None,
                "avg_ms_until_render_complete": None,
                "present_mode": p_ft.get("present_mode"),
                "generated_frame_pct": p_ft.get("generated_frame_pct"),
                "avg_abs_animation_error_ms": p_ft.get("avg_abs_animation_error_ms"),
                "pso_compile_count": p_ft.get("pso_compile_count"),
                "total_pso_compile_ms": p_ft.get("total_pso_compile_ms"),
                "duration_s": p_ft.get("duration_s"),
                "legacy_avg_pc_latency_ms": None,
            }
        elif c_ft is not None:
            gpu_b = c_ft.get("avg_gpu_active_ms")
            pres = c_ft.get("avg_ms_between_presents")
            busy_pct = (float(gpu_b) / float(pres) * 100.0) if (gpu_b and float(gpu_b) > 0 and pres and float(pres) > 0) else None
            ft_by_run[rid] = {
                "test_run_id": rid,
                "capture_id": c_ft["capture_id"],
                "source_system": "CAPFRAMEX",
                "source_priority": 2,
                "avg_ms_between_presents": pres,
                "p99_ms_between_presents": c_ft.get("p99_ms_between_presents"),
                "p999_ms_between_presents": c_ft.get("p999_ms_between_presents"),
                "avg_ms_between_display_change": c_ft.get("avg_ms_between_display_change"),
                "p99_ms_between_display_change": c_ft.get("p99_ms_between_display_change"),
                "p999_ms_between_display_change": c_ft.get("p999_ms_between_display_change"),
                "avg_gpu_busy_ms": gpu_b,
                "avg_gpu_busy_pct": busy_pct,
                "avg_ms_cpu_busy": c_ft.get("avg_ms_cpu_busy"),
                "avg_ms_until_displayed": c_ft.get("avg_ms_until_displayed"),
                "avg_ms_in_present_api": c_ft.get("avg_ms_in_present_api"),
                "avg_ms_until_render_complete": c_ft.get("avg_ms_until_render_complete"),
                "present_mode": c_ft.get("present_mode"),
                "generated_frame_pct": c_ft.get("generated_frame_pct"),
                "avg_abs_animation_error_ms": c_ft.get("avg_abs_animation_error_ms"),
                "pso_compile_count": None,
                "total_pso_compile_ms": None,
                "duration_s": None,
                "legacy_avg_pc_latency_ms": c_ft.get("avg_pc_latency_ms"),
            }

    return hw_by_run, hw_source_by_run, ft_by_run, pm_ft_by_run


_SC_META_COLUMNS: tuple[str, ...] = (
    "sdk_version",
    "debug_info_enabled",
    "sample_count",
    "shard_id",
    "shard_name",
    "game_mode",
    "location_hierarchy",
    "jurisdiction",
    "armistice_zone",
    "locomotion_state",
    "vehicle_name",
    "vehicle_class",
    "master_mode",
    "menu_open_pct",
    "server_fps_avg",
    "server_fps_min",
    "server_fps_p05",
    "server_min_frame_ms_avg",
    "server_max_frame_ms_max",
    "server_hitch_count_total",
    "ping_ms_avg",
    "ping_ms_max",
    "packet_loss_pct_avg",
    "packet_loss_pct_max",
    "bps_in_avg",
    "bps_out_avg",
    "sc_client_fps_avg",
    "sc_frame_time_ms_avg",
    "sc_main_thread_ms_avg",
    "sc_render_thread_ms_avg",
    "sc_gpu_ms_avg",
    "vram_used_mb_avg",
    "vram_budget_mb",
    "raw_extra_json",
)


_RUN_ENV_COLUMNS: tuple[str, ...] = (
    "gpu_name",
    "gpu_driver_version",
    "cpu_name",
    "os_version",
    "display_name",
    "display_friendly_name",
    "display_resolution",
    "display_refresh_hz",
    "graphics_api",
    "capture_source",
    "captured_at",
)


def _persist_run_environment_conn(
    conn: sqlite3.Connection,
    capture_id: int,
    run_environment: dict[str, Any] | None,
) -> bool:
    """Fail-soft, savepoint-isolated upsert into ``sat_run_environment``."""
    if not isinstance(run_environment, dict):
        return False
    existing_cols = set(table_columns(conn, "sat_run_environment"))
    if not existing_cols:
        return False
    row_env: dict[str, Any] = {"capture_id": int(capture_id)}
    has_any = False
    for col in _RUN_ENV_COLUMNS:
        if col not in run_environment or col not in existing_cols:
            continue
        val = run_environment[col]
        if col == "display_refresh_hz":
            if val not in (None, ""):
                try:
                    fval = float(val)
                    if fval > 0:
                        row_env[col] = fval
                        has_any = True
                except (TypeError, ValueError):
                    pass
        else:
            sval = str(val).strip() if val is not None else ""
            if sval:
                row_env[col] = sval
                if col not in ("capture_source", "captured_at"):
                    has_any = True
    if not has_any:
        return False
    row_env.setdefault("captured_at", _now_iso())
    try:
        conn.execute("SAVEPOINT run_env_sp;")
        try:
            cols = list(row_env.keys())
            ph = ", ".join("?" for _ in cols)
            conn.execute(
                f"INSERT OR REPLACE INTO sat_run_environment ({', '.join(cols)}) VALUES ({ph});",
                [row_env[c] for c in cols],
            )
            conn.execute("RELEASE SAVEPOINT run_env_sp;")
            return True
        except Exception:
            conn.execute("ROLLBACK TO SAVEPOINT run_env_sp;")
            conn.execute("RELEASE SAVEPOINT run_env_sp;")
            return False
    except Exception:
        return False


def _load_run_environments_for_runs(
    conn: sqlite3.Connection,
    run_ids: Sequence[int],
) -> dict[int, dict[str, Any]]:
    """Direct indexed fetch of ``sat_run_environment`` rows for Level 2/3 run inspection (never hot-path lists)."""
    uniq_runs = sorted({int(r) for r in run_ids if r is not None})
    if not uniq_runs or "sat_run_environment" not in table_names(conn):
        return {}
    out: dict[int, dict[str, Any]] = {}
    for i in range(0, len(uniq_runs), 500):
        chunk = uniq_runs[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for row in conn.execute(
            f"""
            SELECT lrc.test_run_id, e.*
            FROM lnk_run_capture lrc
            JOIN sat_run_environment e ON e.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph})
            ORDER BY (e.gpu_driver_version IS NOT NULL) DESC, e.capture_id DESC;
            """,
            chunk,
        ):
            rid = int(row["test_run_id"])
            if rid not in out:
                d = dict(row)
                d.pop("test_run_id", None)
                out[rid] = d
    return out


def get_case_run_environments(test_case_id: int) -> dict[int, dict[str, Any]]:
    """Return ``{test_run_id: sat_run_environment dict}`` for all runs of a single Test Case."""
    with get_connection() as conn:
        run_ids = [
            int(r[0])
            for r in conn.execute("SELECT id FROM test_run WHERE test_case_id = ?;", (int(test_case_id),))
        ]
        return _load_run_environments_for_runs(conn, run_ids)


def _persist_hardware_snapshot_conn(
    conn: sqlite3.Connection,
    hardware_snapshot: Mapping[str, Any] | str | None,
) -> str | None:
    """Fail-soft, savepoint-isolated content-addressed upsert into ``hardware_snapshots``."""
    if hardware_snapshot is None:
        return None
    if isinstance(hardware_snapshot, str):
        clean = hardware_snapshot.strip()
        return clean or None
    if not isinstance(hardware_snapshot, Mapping):
        return None
    if "hardware_snapshots" not in table_names(conn):
        return None
    try:
        conn.execute("SAVEPOINT hw_snap_sp;")
        try:
            snap_hash = upsert_hardware_snapshot(conn, hardware_snapshot)
            conn.execute("RELEASE SAVEPOINT hw_snap_sp;")
            return snap_hash
        except Exception:
            conn.execute("ROLLBACK TO SAVEPOINT hw_snap_sp;")
            conn.execute("RELEASE SAVEPOINT hw_snap_sp;")
            return None
    except Exception:
        return None


def _snapshot_has_hwinfo_tuning(snapshot: Mapping[str, Any] | None) -> bool:
    if not isinstance(snapshot, Mapping):
        return False
    raw = snapshot.get("raw_sources")
    if isinstance(raw, Mapping):
        ht = raw.get("hwinfo_tuning")
        if isinstance(ht, Mapping) and ht.get("available"):
            return True
    cfg = snapshot.get("config")
    if isinstance(cfg, Mapping):
        tc = cfg.get("tuning_config")
        if isinstance(tc, Mapping) and any(v is not None for v in tc.values()):
            return True
    return False


def get_hardware_snapshot_by_hash(snapshot_hash: str | None) -> dict[str, Any] | None:
    """Fetch a single ``hardware_snapshots`` record by its SHA-256 ``snapshot_hash``."""
    if not snapshot_hash:
        return None
    with get_connection() as conn:
        return get_hardware_snapshot(conn, snapshot_hash)


def _load_sc_meta_for_runs(
    conn: sqlite3.Connection,
    run_ids: Sequence[int],
) -> dict[int, dict[str, Any]]:
    """Direct indexed fetch of hot-path ``sat_sc_telemetry_meta`` rows for ``run_ids``.

    Never joins or touches ``sat_sc_telemetry_series``.
    """
    uniq_runs = sorted({int(r) for r in run_ids if r is not None})
    if not uniq_runs:
        return {}

    out: dict[int, dict[str, Any]] = {}
    for i in range(0, len(uniq_runs), 500):
        chunk = uniq_runs[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for row in conn.execute(
            f"""
            SELECT lrc.test_run_id, m.*
            FROM lnk_run_capture lrc
            JOIN sat_sc_telemetry_meta m ON m.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph})
            ORDER BY m.debug_info_enabled DESC, m.sample_count DESC, m.capture_id DESC;
            """,
            chunk,
        ):
            rid = int(row["test_run_id"])
            if rid not in out:
                d = dict(row)
                d.pop("test_run_id", None)
                out[rid] = d
    return out


def _persist_sc_telemetry_conn(
    conn: sqlite3.Connection,
    capture_id: int,
    sc_telemetry: Any,
) -> bool:
    """Fail-soft, savepoint-isolated insert into ``sat_sc_telemetry_meta`` and ``sat_sc_telemetry_series``."""
    if sc_telemetry is None:
        return False
    try:
        if isinstance(sc_telemetry, dict):
            meta = sc_telemetry.get("meta")
            series_blob = sc_telemetry.get("series_blob")
            series_ticks = sc_telemetry.get("series_ticks")
            encoding = str(sc_telemetry.get("encoding") or SC_SERIES_ENCODING)
            tick_count = int(
                sc_telemetry.get("tick_count") or (len(series_ticks) if isinstance(series_ticks, list) else 0)
            )
        else:
            meta = getattr(sc_telemetry, "meta", None)
            series_blob = getattr(sc_telemetry, "series_blob", None)
            series_ticks = getattr(sc_telemetry, "series_ticks", None)
            encoding = str(getattr(sc_telemetry, "encoding", SC_SERIES_ENCODING) or SC_SERIES_ENCODING)
            tick_count = int(
                getattr(sc_telemetry, "tick_count", 0) or (len(series_ticks) if isinstance(series_ticks, list) else 0)
            )

        if not isinstance(meta, dict):
            return False

        row_meta: dict[str, Any] = {"capture_id": int(capture_id)}
        for col in _SC_META_COLUMNS:
            if col in meta:
                row_meta[col] = meta[col]
        row_meta.setdefault("sdk_version", SC_SDK_VERSION)
        row_meta["debug_info_enabled"] = 1 if int(row_meta.get("debug_info_enabled") or 0) else 0
        row_meta["sample_count"] = max(0, int(row_meta.get("sample_count") or tick_count or 0))

        if series_blob is None and isinstance(series_ticks, list) and series_ticks:
            series_blob = encode_sc_series(series_ticks)
            tick_count = len(series_ticks)
            encoding = SC_SERIES_ENCODING

        conn.execute("SAVEPOINT sc_telem_sp;")
        try:
            cols = list(row_meta.keys())
            ph = ", ".join("?" for _ in cols)
            conn.execute(
                f"INSERT OR REPLACE INTO sat_sc_telemetry_meta ({', '.join(cols)}) VALUES ({ph});",
                [row_meta[c] for c in cols],
            )
            if series_blob is not None and tick_count > 0:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO sat_sc_telemetry_series (
                        capture_id, encoding, tick_count, series_blob
                    ) VALUES (?, ?, ?, ?);
                    """,
                    (int(capture_id), encoding, int(tick_count), sqlite3.Binary(bytes(series_blob))),
                )
            conn.execute("RELEASE SAVEPOINT sc_telem_sp;")
            return True
        except Exception as exc:
            conn.execute("ROLLBACK TO SAVEPOINT sc_telem_sp;")
            conn.execute("RELEASE SAVEPOINT sc_telem_sp;")
            logging.getLogger(__name__).warning(
                "Failed persisting Star Citizen telemetry for capture #%s (ignored): %s",
                capture_id,
                exc,
            )
            return False
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Invalid Star Citizen telemetry payload for capture #%s (ignored): %s",
            capture_id,
            exc,
        )
        return False


def _persist_hwinfo_telemetry_conn(
    conn: sqlite3.Connection,
    capture_id: int,
    hwinfo_telemetry: Any,
) -> bool:
    """Fail-soft, savepoint-isolated insert into ``sat_hwinfo_series`` via ``series_store``."""
    if hwinfo_telemetry is None:
        return False
    try:
        if isinstance(hwinfo_telemetry, dict):
            columns = hwinfo_telemetry.get("columns")
            sensor_meta = hwinfo_telemetry.get("sensor_meta")
            summary = hwinfo_telemetry.get("summary")
        else:
            columns = getattr(hwinfo_telemetry, "columns", None)
            sensor_meta = getattr(hwinfo_telemetry, "sensor_meta", None)
            summary = getattr(hwinfo_telemetry, "summary", None)

        if not isinstance(columns, dict) or not columns:
            return False

        conn.execute("SAVEPOINT hwinfo_telem_sp;")
        try:
            write_hwinfo_series(
                conn,
                int(capture_id),
                columns,
                sensor_meta=sensor_meta,
                summary=summary,
            )
            conn.execute("RELEASE SAVEPOINT hwinfo_telem_sp;")
            return True
        except Exception as exc:
            conn.execute("ROLLBACK TO SAVEPOINT hwinfo_telem_sp;")
            conn.execute("RELEASE SAVEPOINT hwinfo_telem_sp;")
            logging.getLogger(__name__).warning(
                "Failed persisting HWiNFO telemetry for capture #%s (ignored): %s",
                capture_id,
                exc,
            )
            return False
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Invalid HWiNFO telemetry payload for capture #%s (ignored): %s",
            capture_id,
            exc,
        )
        return False


def get_hwinfo_summaries_for_captures(capture_ids: Sequence[int]) -> dict[str, Any] | None:
    """Return pooled HWiNFO summary stats for ``capture_ids`` using metadata-only SQL (no BLOB decode)."""
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq:
        return None
    with get_connection() as conn:
        by_cap = read_hwinfo_summaries(conn, uniq)
    if not by_cap:
        return None
    return aggregate_hwinfo_summaries([by_cap[cid] for cid in sorted(by_cap.keys())])


def get_run_sc_telemetry_series(test_run_id: int) -> dict[str, Any] | None:
    """On-demand loader for one run's Star Citizen telemetry meta + decoded 1 Hz timeline.

    Strictly isolated from hot read paths — call only in Run Inspector / Compare when inspecting SC telemetry.
    """
    with get_connection() as conn:
        meta_map = _load_sc_meta_for_runs(conn, [int(test_run_id)])
        meta = meta_map.get(int(test_run_id))
        if meta is None:
            return None
        cap_id = int(meta["capture_id"])
        s_row = conn.execute(
            """
            SELECT encoding, tick_count, series_blob
            FROM sat_sc_telemetry_series
            WHERE capture_id = ?;
            """,
            (cap_id,),
        ).fetchone()
        ticks: list[dict[str, Any]] = []
        encoding = SC_SERIES_ENCODING
        if s_row is not None and s_row["series_blob"] is not None:
            encoding = str(s_row["encoding"] or SC_SERIES_ENCODING)
            ticks = decode_sc_series(s_row["series_blob"], encoding)
        return {
            "run_id": int(test_run_id),
            "capture_id": cap_id,
            "meta": meta,
            "encoding": encoding,
            "tick_count": len(ticks),
            "ticks": ticks,
        }


def get_items_sc_telemetry_meta(
    items: Sequence[tuple[str, int]],
) -> dict[tuple[str, int], dict[str, Any]]:
    """Lightweight hot-path loader of Star Citizen telemetry summaries for Compare tray items (cases & runs).

    Reads only ``sat_sc_telemetry_meta`` — never touches ``sat_sc_telemetry_series``.
    """
    case_ids = sorted({int(item_id) for kind, item_id in items if str(kind).lower() == "case"})
    run_ids = sorted({int(item_id) for kind, item_id in items if str(kind).lower() == "run"})
    if not case_ids and not run_ids:
        return {}

    result: dict[tuple[str, int], dict[str, Any]] = {}
    with get_connection() as conn:
        case_run_map: dict[int, list[int]] = defaultdict(list)
        all_rids: set[int] = set(run_ids)
        if case_ids:
            for i in range(0, len(case_ids), 500):
                chunk = case_ids[i : i + 500]
                ph = ", ".join("?" for _ in chunk)
                for r in conn.execute(
                    f"SELECT id, test_case_id FROM test_run WHERE test_case_id IN ({ph}) ORDER BY id ASC;",
                    chunk,
                ):
                    rid = int(r["id"])
                    case_run_map[int(r["test_case_id"])].append(rid)
                    all_rids.add(rid)

        meta_by_run = _load_sc_meta_for_runs(conn, sorted(all_rids))
        for rid in run_ids:
            if rid in meta_by_run:
                result[("run", rid)] = {"kind": "run", "meta": meta_by_run[rid]}
        for cid in case_ids:
            metas = [meta_by_run[rid] for rid in case_run_map.get(cid, []) if rid in meta_by_run]
            summary = compute_sc_case_confounds(metas)
            if summary is not None:
                result[("case", cid)] = {"kind": "case", "summary": summary}
    return result


def is_project_summary_cached(project_id: int) -> bool:
    """Return True if ``list_test_cases_with_stats(project_id)`` is currently hot in memory."""
    pid = int(project_id)
    with get_connection() as conn:
        token = get_db_cache_token(conn)
    if token is None:
        return False
    with _SUMMARY_CACHE_LOCK:
        return (token, pid) in _PROJECT_CASES_CACHE


def _clone_ref_data(data: dict[str, Any]) -> dict[str, Any]:
    return {
        k: (
            [dict(r) if isinstance(r, dict) else r for r in rows]
            if isinstance(rows, list)
            else (dict(rows) if isinstance(rows, dict) else rows)
        )
        for k, rows in data.items()
    }


def _clone_cases_and_omnibus(
    cases: list[dict[str, Any]], omnibus: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return [dict(c) for c in cases], dict(omnibus)


def _prune_cache_for_db(cache: dict[Any, Any], current_token: Any, *, tuple_key: bool) -> None:
    """Evict stale token versions for the same DB path while keeping sibling projects cached."""
    db_key = current_token[0]
    stale = [
        k for k in cache
        if (
            (k[0][0] == db_key and k[0] != current_token)
            if tuple_key
            else (k[0] == db_key and k != current_token)
        )
    ]
    for k in stale:
        del cache[k]


def _load_project_latency_samples_fast(
    conn: sqlite3.Connection,
    project_id: int,
) -> dict[int, dict[str, dict[int, list[float]]]]:
    """Direct indexed capture-cached fetch replacing repeated full-table latency scans."""
    cur = conn.cursor()
    cur.row_factory = None
    links = list(
        cur.execute(
            """
            SELECT tr.test_case_id, tr.id, lrc.capture_id, hc.source_system
            FROM test_case tc
            JOIN test_run tr ON tr.test_case_id = tc.id
            JOIN lnk_run_capture lrc ON lrc.test_run_id = tr.id
            JOIN hub_capture hc ON hc.id = lrc.capture_id
            WHERE tc.project_id = ?
            ORDER BY tr.test_case_id ASC, tr.id ASC;
            """,
            (project_id,),
        )
    )
    cap_cache = _ensure_captures_cached(conn, {(int(cap_id), str(src)) for _, _, cap_id, src in links})

    samples_map: dict[int, dict[str, dict[int, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for cid, rid, cap_id, src in links:
        entry = cap_cache.get((int(cap_id), str(src).upper()))
        if not entry:
            continue
        c_map = samples_map[int(cid)]
        for metric_key, vals in entry["metrics"].items():
            if vals:
                c_map[metric_key][int(rid)].extend(vals)
    return samples_map


# --- Reference Data ---


def get_identity_summary() -> dict[str, Any]:
    """Return local persona, DB instance ID, and per-author project/case/capture counts."""
    with get_connection() as conn:
        instance_id = get_db_instance_id(conn) or ""
        local_author_id = get_db_local_author_id(conn) or ""
        has_hub_author = "hub_author" in table_names(conn)

        if has_hub_author:
            proj_cnt_sql = (
                "(SELECT COUNT(*) FROM project p WHERE p.author_id = ha.author_id)"
                if schema_has_author_provenance(conn, "project")
                else "0"
            )
            case_cnt_sql = (
                "(SELECT COUNT(*) FROM test_case tc WHERE tc.author_id = ha.author_id)"
                if schema_has_author_provenance(conn, "test_case")
                else "0"
            )
            cap_cnt_sql = (
                "(SELECT COUNT(*) FROM hub_capture hc WHERE hc.author_id = ha.author_id)"
                if schema_has_author_provenance(conn, "hub_capture")
                else "0"
            )
            authors_rows = conn.execute(
                f"""
                SELECT ha.author_id,
                       ha.display_name,
                       ha.created_at,
                       ha.updated_at,
                       {proj_cnt_sql} AS project_count,
                       {case_cnt_sql} AS case_count,
                       {cap_cnt_sql} AS capture_count
                FROM hub_author ha
                ORDER BY CASE WHEN ha.author_id = ? THEN 0 ELSE 1 END ASC, LOWER(ha.display_name) ASC;
                """,
                (local_author_id,),
            ).fetchall()
        else:
            authors_rows = []

        authors = [
            {
                "author_id": str(r["author_id"]),
                "display_name": str(r["display_name"]),
                "created_at": str(r["created_at"] or ""),
                "updated_at": str(r["updated_at"] or ""),
                "is_local": bool(local_author_id and str(r["author_id"]) == local_author_id),
                "project_count": int(r["project_count"] or 0),
                "case_count": int(r["case_count"] or 0),
                "capture_count": int(r["capture_count"] or 0),
            }
            for r in authors_rows
        ]
        local_entry = next((a for a in authors if a["is_local"]), None)
        if local_entry is not None:
            eff_id = local_entry["author_id"]
            eff_name = local_entry["display_name"]
        else:
            eff_id, eff_name = load_or_create_local_author(persist=False)

    return {
        "author_id": eff_id,
        "author_name": eff_name,
        "instance_id": instance_id,
        "authors": authors,
        "is_multi_author": len(authors) > 1,
    }


def update_local_persona(
    display_name: str,
    *,
    settings_path: Path | str | None = None,
) -> dict[str, str]:
    """Update local author's display name in both `lab_settings.json` and `hub_author` without altering `author_id`."""
    clean_name = str(display_name or "").strip()
    if not clean_name:
        raise ValueError("Display name cannot be empty.")

    with get_connection() as conn:
        db_local_id = get_db_local_author_id(conn)
        if db_local_id:
            saved_id, saved_name = save_local_author(
                clean_name,
                author_id=db_local_id,
                settings_path=settings_path,
            )
        else:
            saved_id, saved_name = save_local_author(
                clean_name,
                settings_path=settings_path,
            )
        now = _now_iso()
        upsert_author(
            conn,
            saved_id,
            saved_name,
            updated_at=now,
            protect_existing_name=False,
        )
    invalidate_summary_cache()
    _mark_services_mutation(ref_data_changed=True)
    return {"author_id": saved_id, "author_name": saved_name, "updated_at": now}


def get_reference_data() -> dict[str, Any]:
    queries = {
        "applications": "SELECT id, title, executable_name, version, tech_compat_configured FROM application ORDER BY LOWER(title) ASC, id ASC;",
        "app_supported_techs": "SELECT application_id, technology_id FROM lnk_app_supported_tech ORDER BY application_id ASC, technology_id ASC;",
        "application_versions": """
            SELECT av.id,
                   av.application_id,
                   av.version_label,
                   av.release_notes,
                   av.created_at,
                   a.title AS app_title,
                   (SELECT COUNT(*) FROM test_case tc WHERE tc.application_version_id = av.id) AS case_count
            FROM application_version av
            JOIN application a ON a.id = av.application_id
            ORDER BY av.application_id ASC, av.id ASC;
        """,
        "application_setting_defs": """
            SELECT sd.id,
                   sd.application_id,
                   sd.setting_key,
                   sd.display_label,
                   sd.value_type,
                   sd.allowed_values_json,
                   sd.sort_order,
                   a.title AS app_title
            FROM application_setting_def sd
            JOIN application a ON a.id = sd.application_id
            ORDER BY sd.application_id ASC, sd.sort_order ASC, sd.id ASC;
        """,
        "application_presets": """
            SELECT ap.id,
                   ap.application_id,
                   ap.name,
                   ap.settings_json,
                   a.title AS app_title
            FROM application_presets ap
            JOIN application a ON a.id = ap.application_id
            ORDER BY LOWER(a.title) ASC, LOWER(ap.name) ASC, ap.id ASC;
        """,
        "application_scenes": """
            SELECT sc.id,
                   sc.application_id,
                   sc.name,
                   sc.load_profile,
                   sc.route_notes,
                   sc.created_at,
                   a.title AS app_title,
                   (SELECT COUNT(*) FROM test_case tc WHERE tc.scene_id = sc.id) AS case_count
            FROM application_scene sc
            JOIN application a ON a.id = sc.application_id
            ORDER BY sc.application_id ASC, LOWER(sc.name) ASC, sc.id ASC;
        """,
        "operating_systems": """
            SELECT o.*, ha.display_name AS author_name
            FROM operating_system o
            LEFT JOIN hub_author ha ON ha.author_id = o.author_id
            ORDER BY o.id DESC;
        """,
        "system_profiles": """
            SELECT sp.*, ha.display_name AS author_name
            FROM system_profile sp
            LEFT JOIN hub_author ha ON ha.author_id = sp.author_id
            ORDER BY sp.id DESC;
        """,
        "displays": """
            SELECT d.*, ha.display_name AS author_name
            FROM display d
            LEFT JOIN hub_author ha ON ha.author_id = d.author_id
            ORDER BY d.id DESC;
        """,
        "peripherals": """
            SELECT p.*, ha.display_name AS author_name
            FROM peripheral p
            LEFT JOIN hub_author ha ON ha.author_id = p.author_id
            ORDER BY p.id DESC;
        """,
        "pipeline_technologies": """
            SELECT t.*,
                   (SELECT COUNT(*) FROM pipeline_tech_config cfg WHERE cfg.technology_id = t.id) AS config_count
            FROM pipeline_technology t
            ORDER BY t.upscales_frames DESC, t.denoises_frames DESC, t.generates_frames ASC, t.reduces_latency DESC, t.name ASC;
        """,
        "pipeline_tech_configs": """
            SELECT cfg.*,
                   t.name AS technology_name,
                   t.vendor,
                   t.integration_layer,
                   t.mechanism,
                   t.stage_category,
                   t.reduces_latency,
                   t.generates_frames,
                   t.upscales_frames,
                   t.denoises_frames
            FROM pipeline_tech_config cfg
            JOIN pipeline_technology t ON t.id = cfg.technology_id
            ORDER BY cfg.id DESC;
        """,
    }
    with get_connection() as conn:
        token = get_db_cache_token(conn)
        if token is not None:
            with _SUMMARY_CACHE_LOCK:
                cached = _REF_DATA_CACHE.get(token)
                if cached is not None:
                    return _clone_ref_data(cached)
        existing_tables = table_names(conn)
        has_hub_author = "hub_author" in existing_tables
        for hw_key, tbl, alias in (
            ("operating_systems", "operating_system", "o"),
            ("system_profiles", "system_profile", "sp"),
            ("displays", "display", "d"),
            ("peripherals", "peripheral", "p"),
        ):
            if not schema_has_author_provenance(conn, tbl):
                queries[hw_key] = f"SELECT {alias}.*, NULL AS author_name FROM {tbl} {alias} ORDER BY {alias}.id DESC;"
        fresh: dict[str, Any] = {
            key: [dict(r) for r in conn.execute(sql)]
            for key, sql in queries.items()
        }
        all_comp_profs = _list_component_profiles_conn(conn)
        fresh["component_profiles"] = all_comp_profs
        fresh["component_profiles_by_domain"] = {
            d: [p for p in all_comp_profs if p.get("domain") == d]
            for d in COMPONENT_PROFILE_DOMAINS
        }
        local_author_id = get_db_local_author_id(conn) or ""
        authors_list = (
            [
                {
                    "author_id": str(r["author_id"]),
                    "display_name": str(r["display_name"]),
                    "is_local": bool(local_author_id and str(r["author_id"]) == local_author_id),
                }
                for r in conn.execute(
                    """
                    SELECT author_id, display_name
                    FROM hub_author
                    ORDER BY CASE WHEN author_id = ? THEN 0 ELSE 1 END ASC, LOWER(display_name) ASC;
                    """,
                    (local_author_id,),
                ).fetchall()
            ]
            if has_hub_author
            else []
        )
        fresh["local_author_id"] = local_author_id
        fresh["authors"] = authors_list
        fresh["is_multi_author"] = len(authors_list) > 1

        # Sort Tier 2 personal hardware profiles with local owner first so new cases default to local rig
        for hw_key in ("operating_systems", "system_profiles", "displays", "peripherals"):
            sorted_hw = sort_hardware_local_first(fresh[hw_key], local_author_id)
            for hw_row in sorted_hw:
                aid = str(hw_row.get("author_id") or "").strip()
                hw_row["is_local_owner"] = not bool(local_author_id and aid and aid != local_author_id)
            fresh[hw_key] = sorted_hw
        # Lightweight distinct GPU driver versions (test_case + sat_run_environment) for matrix sweeps
        if "sat_run_environment" in existing_tables:
            drv_rows = conn.execute(
                """
                SELECT DISTINCT TRIM(gpu_driver_version) AS drv
                FROM (
                    SELECT gpu_driver_version FROM test_case
                    WHERE gpu_driver_version IS NOT NULL AND TRIM(gpu_driver_version) != ''
                    UNION
                    SELECT gpu_driver_version FROM sat_run_environment
                    WHERE gpu_driver_version IS NOT NULL AND TRIM(gpu_driver_version) != ''
                )
                ORDER BY drv DESC;
                """
            ).fetchall()
        else:
            drv_rows = conn.execute(
                """
                SELECT DISTINCT TRIM(gpu_driver_version) AS drv
                FROM test_case
                WHERE gpu_driver_version IS NOT NULL AND TRIM(gpu_driver_version) != ''
                ORDER BY drv DESC;
                """
            ).fetchall()
        fresh["gpu_driver_versions"] = [str(r["drv"]) for r in drv_rows if str(r["drv"]).strip()]
        if token is not None:
            with _SUMMARY_CACHE_LOCK:
                _prune_cache_for_db(_REF_DATA_CACHE, token, tuple_key=False)
                _REF_DATA_CACHE[token] = fresh
        return _clone_ref_data(fresh)


def _unique_table_slug(
    conn: sqlite3.Connection,
    table: str,
    base_slug: str,
    *,
    parent_col: str | None = None,
    parent_id: int | None = None,
    exclude_id: int | None = None,
) -> str:
    conds: list[str] = ["slug IS NOT NULL", "TRIM(slug) != ''"]
    params: list[Any] = []
    if parent_col and parent_id is not None:
        conds.append(f"{parent_col} = ?")
        params.append(int(parent_id))
    if exclude_id is not None:
        conds.append("id != ?")
        params.append(int(exclude_id))
    used = {
        str(r["slug"]).strip()
        for r in conn.execute(f"SELECT slug FROM {table} WHERE {' AND '.join(conds)};", params).fetchall()
    }
    return deduplicate_catalog_slug(base_slug, used)


def save_application(data: dict[str, Any], item_id: int | None = None) -> int:
    title = str(data.get("title") or "").strip()
    if not title:
        raise ValueError("Application title is required.")
    legacy_ver = (data.get("version") or "").strip() or None
    fields: dict[str, Any] = {
        "title": title,
        "executable_name": (data.get("executable_name") or "").strip() or None,
        "version": None,
    }
    with get_connection() as conn:
        if item_id is None:
            raw_slug = str(data.get("slug") or "").strip() or slugify_catalog_key(title, fallback="app")
            fields["slug"] = _unique_table_slug(conn, "application", raw_slug)
        saved_id = _upsert_row(conn, "application", fields, item_id)
        if legacy_ver:
            conn.execute(
                "INSERT OR IGNORE INTO application_version (application_id, version_label) VALUES (?, ?);",
                (saved_id, legacy_ver),
            )
    _mark_services_mutation(ref_data_changed=True)
    return saved_id


def save_application_version(data: dict[str, Any], item_id: int | None = None) -> int:
    if data.get("application_id") in (None, ""):
        raise ValueError("Application is required for a version.")
    app_id = int(data["application_id"])
    v_label = str(data.get("version_label") or "").strip()
    if not v_label:
        raise ValueError("Version label is required.")
    fields = {
        "application_id": app_id,
        "version_label": v_label,
        "release_notes": (data.get("release_notes") or "").strip() or None,
    }
    touched_pids: set[int] = set()
    with get_connection() as conn:
        dup_sql = (
            "SELECT id FROM application_version WHERE application_id = ? AND LOWER(version_label) = LOWER(?)"
            + (" AND id != ?" if item_id is not None else "")
            + " LIMIT 1;"
        )
        dup_params: list[Any] = [app_id, v_label]
        if item_id is not None:
            dup_params.append(int(item_id))
        if conn.execute(dup_sql, dup_params).fetchone() is not None:
            raise ValueError(f"Version 'v{v_label}' already exists for this application.")
        saved_id = _upsert_row(conn, "application_version", fields, item_id)
        if item_id is not None:
            ref_rows = conn.execute(
                "SELECT DISTINCT project_id FROM test_case WHERE application_version_id = ?;",
                (int(saved_id),),
            ).fetchall()
            touched_pids = {int(r["project_id"]) for r in ref_rows}
    _mark_services_mutation(ref_data_changed=True, affected_project_ids=touched_pids or None)
    return saved_id


def delete_application_version(version_id: int, *, force_detach: bool = False) -> None:
    vid = int(version_id)
    touched_pids: set[int] = set()
    with get_connection() as conn:
        ref_rows = conn.execute(
            "SELECT DISTINCT project_id FROM test_case WHERE application_version_id = ?;",
            (vid,),
        ).fetchall()
        if ref_rows and not force_detach:
            cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM test_case WHERE application_version_id = ?;",
                    (vid,),
                ).fetchone()[0]
            )
            raise ValueError(
                f"Version is referenced by {cnt} test case(s). Confirm detach before deleting."
            )
        touched_pids = {int(r["project_id"]) for r in ref_rows}
        conn.execute("DELETE FROM application_version WHERE id = ?;", (vid,))
    _mark_services_mutation(ref_data_changed=True, affected_project_ids=touched_pids or None)


def list_application_scenes(application_id: int | None = None) -> list[dict[str, Any]]:
    """List reusable benchmark scenes for an application (or all applications when None)."""
    with get_connection() as conn:
        if application_id is not None:
            rows = conn.execute(
                """
                SELECT sc.id,
                       sc.application_id,
                       sc.name,
                       sc.load_profile,
                       sc.route_notes,
                       sc.created_at,
                       a.title AS app_title,
                       (SELECT COUNT(*) FROM test_case tc WHERE tc.scene_id = sc.id) AS case_count
                FROM application_scene sc
                JOIN application a ON a.id = sc.application_id
                WHERE sc.application_id = ?
                ORDER BY LOWER(sc.name) ASC, sc.id ASC;
                """,
                (int(application_id),),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT sc.id,
                       sc.application_id,
                       sc.name,
                       sc.load_profile,
                       sc.route_notes,
                       sc.created_at,
                       a.title AS app_title,
                       (SELECT COUNT(*) FROM test_case tc WHERE tc.scene_id = sc.id) AS case_count
                FROM application_scene sc
                JOIN application a ON a.id = sc.application_id
                ORDER BY sc.application_id ASC, LOWER(sc.name) ASC, sc.id ASC;
                """
            ).fetchall()
    return [dict(r) for r in rows]


def create_application_scene(
    application_id: int,
    name: str,
    load_profile: str | None = None,
    route_notes: str | None = None,
) -> int:
    """Create a reusable benchmark scene belonging to `application_id`."""
    if application_id in (None, ""):
        raise ValueError("Application is required for a benchmark scene.")
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Scene name is required.")
    clean_profile = str(load_profile or "").strip() or None
    clean_notes = str(route_notes or "").strip() or None
    fields = {
        "application_id": int(application_id),
        "name": clean_name,
        "load_profile": clean_profile,
        "route_notes": clean_notes,
    }
    with get_connection() as conn:
        fields["slug"] = _unique_table_slug(
            conn,
            "application_scene",
            slugify_catalog_key(clean_name, fallback="scene"),
            parent_col="application_id",
            parent_id=int(application_id),
        )
        saved_id = _upsert_row(conn, "application_scene", fields, None)
    _mark_services_mutation(ref_data_changed=True)
    return saved_id


def update_application_scene(
    scene_id: int,
    name: str,
    load_profile: str | None = None,
    route_notes: str | None = None,
) -> int:
    """Update an existing benchmark scene's name, load profile, and route notes."""
    sid = int(scene_id)
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Scene name is required.")
    clean_profile = str(load_profile or "").strip() or None
    clean_notes = str(route_notes or "").strip() or None
    touched_pids: set[int] = set()
    with get_connection() as conn:
        ex = conn.execute("SELECT id FROM application_scene WHERE id = ?;", (sid,)).fetchone()
        if not ex:
            raise ValueError(f"Benchmark scene #{sid} not found.")
        touched_pids = {
            int(r["project_id"])
            for r in conn.execute("SELECT DISTINCT project_id FROM test_case WHERE scene_id = ?;", (sid,)).fetchall()
        }
        conn.execute(
            """
            UPDATE application_scene
            SET name = ?, load_profile = ?, route_notes = ?
            WHERE id = ?;
            """,
            (clean_name, clean_profile, clean_notes, sid),
        )
    _mark_services_mutation(ref_data_changed=True, affected_project_ids=touched_pids or None)
    return sid


def delete_application_scene(scene_id: int, *, force_detach: bool = True) -> dict[str, Any]:
    """Delete a benchmark scene, detaching referencing test_case.scene_id via ON DELETE SET NULL.

    Reports `detached_case_count`. If `force_detach=False` and cases reference this scene, raises ValueError.
    """
    sid = int(scene_id)
    touched_pids: set[int] = set()
    with get_connection() as conn:
        ref_rows = conn.execute(
            "SELECT DISTINCT project_id FROM test_case WHERE scene_id = ?;",
            (sid,),
        ).fetchall()
        cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM test_case WHERE scene_id = ?;",
                (sid,),
            ).fetchone()[0]
        )
        if cnt > 0 and not force_detach:
            raise ValueError(
                f"Scene is referenced by {cnt} test case(s). Confirm detach before deleting."
            )
        touched_pids = {int(r["project_id"]) for r in ref_rows}
        conn.execute("DELETE FROM application_scene WHERE id = ?;", (sid,))
    _mark_services_mutation(ref_data_changed=True, affected_project_ids=touched_pids or None)
    return {"deleted_id": sid, "detached_case_count": cnt}


def save_application_setting_def(data: dict[str, Any], item_id: int | None = None) -> int:
    if data.get("application_id") in (None, ""):
        raise ValueError("Application is required for a tracked setting.")
    app_id = int(data["application_id"])
    display_label = str(data.get("display_label") or "").strip()
    raw_key = str(data.get("setting_key") or "").strip()
    setting_key = raw_key if raw_key else normalize_setting_key(display_label)
    if not setting_key:
        raise ValueError("Setting label / key is required.")
    if not display_label:
        display_label = format_setting_label(setting_key) or setting_key
    value_type = str(data.get("value_type") or "choice").strip().lower()
    if value_type not in SETTING_VALUE_TYPES:
        raise ValueError(f"Unsupported setting value_type: {value_type}")
    allowed = (
        parse_allowed_values(
            data.get("allowed_values") if "allowed_values" in data else data.get("allowed_values_json")
        )
        if value_type == "choice"
        else []
    )
    with get_connection() as conn:
        if data.get("sort_order") is not None:
            sort_order = int(data["sort_order"])
        elif item_id is not None:
            ex = conn.execute("SELECT sort_order FROM application_setting_def WHERE id = ?;", (int(item_id),)).fetchone()
            sort_order = int(ex["sort_order"]) if ex else 0
        else:
            mx = conn.execute(
                "SELECT COALESCE(MAX(sort_order), -1) AS m FROM application_setting_def WHERE application_id = ?;",
                (app_id,),
            ).fetchone()
            sort_order = int(mx["m"]) + 1 if mx else 0

        fields = {
            "application_id": app_id,
            "setting_key": setting_key,
            "display_label": display_label,
            "value_type": value_type,
            "allowed_values_json": json.dumps(allowed),
            "sort_order": sort_order,
        }
        saved_id = _upsert_row(conn, "application_setting_def", fields, item_id)
    _mark_services_mutation(ref_data_changed=True)
    return saved_id


def reorder_application_setting_def(setting_def_id: int, direction: int) -> bool:
    """Move an application_setting_def up (direction < 0) or down (direction > 0) within its application."""
    sd_id = int(setting_def_id)
    step = -1 if int(direction) < 0 else 1
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, application_id FROM application_setting_def WHERE id = ?;", (sd_id,)
        ).fetchone()
        if not row:
            return False
        app_id = int(row["application_id"])
        siblings = [
            int(r["id"])
            for r in conn.execute(
                "SELECT id FROM application_setting_def WHERE application_id = ? ORDER BY sort_order ASC, id ASC;",
                (app_id,),
            ).fetchall()
        ]
        if sd_id not in siblings:
            return False
        idx = siblings.index(sd_id)
        target = idx + step
        if target < 0 or target >= len(siblings):
            return False
        siblings[idx], siblings[target] = siblings[target], siblings[idx]
        for new_order, sid in enumerate(siblings):
            conn.execute(
                "UPDATE application_setting_def SET sort_order = ? WHERE id = ?;",
                (new_order, sid),
            )
    _mark_services_mutation(ref_data_changed=True)
    return True


def bulk_add_common_setting_defs(application_id: int, setting_keys: Sequence[str]) -> int:
    """Idempotently add selected COMMON_SETTING_TEMPLATES to an application."""
    app_id = int(application_id)
    wanted = {str(k).strip().lower() for k in setting_keys if str(k).strip()}
    if not wanted:
        return 0
    tmpl_by_key = {str(t["setting_key"]).lower(): t for t in COMMON_SETTING_TEMPLATES}
    added = 0
    with get_connection() as conn:
        existing = {
            str(r["setting_key"]).lower()
            for r in conn.execute(
                "SELECT setting_key FROM application_setting_def WHERE application_id = ?;",
                (app_id,),
            ).fetchall()
        }
        mx = conn.execute(
            "SELECT COALESCE(MAX(sort_order), -1) AS m FROM application_setting_def WHERE application_id = ?;",
            (app_id,),
        ).fetchone()
        next_order = int(mx["m"]) + 1 if mx else 0
        for t in COMMON_SETTING_TEMPLATES:
            tk = str(t["setting_key"]).lower()
            if tk not in wanted or tk in existing:
                continue
            conn.execute(
                """
                INSERT OR IGNORE INTO application_setting_def (
                    application_id, setting_key, display_label, value_type, allowed_values_json, sort_order
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    app_id,
                    t["setting_key"],
                    t["display_label"],
                    t["value_type"],
                    json.dumps(t["allowed_values"]),
                    next_order,
                ),
            )
            existing.add(tk)
            next_order += 1
            added += 1
    if added > 0:
        _mark_services_mutation(ref_data_changed=True)
    return added


def append_allowed_value_to_setting_def(setting_def_id: int, new_value: str) -> list[str]:
    """Append a new choice value onto an existing choice application_setting_def (preserving order)."""
    val = str(new_value or "").strip()
    if not val:
        raise ValueError("Choice value cannot be empty.")
    sd_id = int(setting_def_id)
    changed = False
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, value_type, allowed_values_json FROM application_setting_def WHERE id = ?;",
            (sd_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"Setting definition #{sd_id} not found.")
        allowed = parse_allowed_values(row["allowed_values_json"])
        if val not in allowed:
            allowed.append(val)
            conn.execute(
                "UPDATE application_setting_def SET allowed_values_json = ? WHERE id = ?;",
                (json.dumps(allowed), sd_id),
            )
            changed = True
    if changed:
        _mark_services_mutation(ref_data_changed=True)
    return allowed


def is_tech_compatible_for_app(
    tech_row: dict[str, Any],
    compat_info: dict[str, Any] | None,
) -> bool:
    """Return True if a technology (or tech config) is compatible with an application's profile.

    - Non-IN_GAME technologies (EXTERNAL_APP, DRIVER, INJECTOR_MOD such as LSFG, AFMF, Smooth Motion)
      are always compatible.
    - Unconfigured applications (`configured=False`) show all IN_GAME technologies.
    - Configured applications (`configured=True`) allow only technologies in `supported_tech_ids`.
    """
    layer = str(tech_row.get("integration_layer") or "").strip().upper()
    if layer != "IN_GAME":
        return True
    if not compat_info or not bool(compat_info.get("configured")):
        return True
    raw_tid = tech_row.get("technology_id") if tech_row.get("technology_id") is not None else tech_row.get("id")
    if raw_tid in (None, ""):
        return True
    supported = {int(x) for x in (compat_info.get("supported_tech_ids") or ())}
    return int(raw_tid) in supported


def build_app_compat_map(ref_data: dict[str, Any] | None) -> dict[int, dict[str, Any]]:
    """Build {application_id: {'configured': bool, 'supported_tech_ids': set[int]}} from reference data."""
    rd = ref_data or {}
    out: dict[int, dict[str, Any]] = {}
    for app in rd.get("applications") or []:
        aid = int(app["id"])
        out[aid] = {
            "configured": bool(app.get("tech_compat_configured")),
            "supported_tech_ids": set(),
        }
    for row in rd.get("app_supported_techs") or []:
        aid = int(row["application_id"])
        tid = int(row["technology_id"])
        entry = out.setdefault(aid, {"configured": False, "supported_tech_ids": set()})
        entry["supported_tech_ids"].add(tid)
    return out


def get_app_tech_compatibility(application_id: int) -> dict[str, Any]:
    """Return {'configured': bool, 'supported_tech_ids': set[int]} for an application."""
    aid = int(application_id)
    with get_connection() as conn:
        app_row = conn.execute(
            "SELECT tech_compat_configured FROM application WHERE id = ?;",
            (aid,),
        ).fetchone()
        if not app_row:
            return {"configured": False, "supported_tech_ids": set()}
        configured = bool(app_row["tech_compat_configured"])
        ids = {
            int(r["technology_id"])
            for r in conn.execute(
                "SELECT technology_id FROM lnk_app_supported_tech WHERE application_id = ?;",
                (aid,),
            ).fetchall()
        }
    return {"configured": configured, "supported_tech_ids": ids}


def set_app_tech_compatibility(
    application_id: int,
    technology_ids: Iterable[int],
    configured: bool = True,
) -> dict[str, Any]:
    """Atomically save an application's IN_GAME technology compatibility profile."""
    aid = int(application_id)
    is_conf = bool(configured)
    clean_ids = sorted({int(tid) for tid in (technology_ids or ())}) if is_conf else []
    with get_connection() as conn:
        exists = conn.execute("SELECT 1 FROM application WHERE id = ?;", (aid,)).fetchone()
        if not exists:
            raise ValueError(f"Application #{aid} does not exist.")
        conn.execute(
            "UPDATE application SET tech_compat_configured = ? WHERE id = ?;",
            (1 if is_conf else 0, aid),
        )
        conn.execute("DELETE FROM lnk_app_supported_tech WHERE application_id = ?;", (aid,))
        if clean_ids:
            conn.executemany(
                "INSERT OR IGNORE INTO lnk_app_supported_tech (application_id, technology_id) VALUES (?, ?);",
                [(aid, tid) for tid in clean_ids],
            )
    _mark_services_mutation(ref_data_changed=True)
    return {"configured": is_conf, "supported_tech_ids": set(clean_ids)}


def save_application_preset(data: dict[str, Any], item_id: int | None = None) -> int:
    name = str(data.get("name") or "").strip()
    if not name:
        raise ValueError("Preset name is required.")
    if data.get("application_id") in (None, ""):
        raise ValueError("Application is required for a settings preset.")
    fields = {
        "application_id": int(data["application_id"]),
        "name": name,
        "settings_json": _canonical_json(data.get("settings_json")),
    }
    with get_connection() as conn:
        if item_id is None:
            raw_slug = str(data.get("slug") or "").strip() or slugify_catalog_key(name, fallback="preset")
            fields["slug"] = _unique_table_slug(
                conn,
                "application_presets",
                raw_slug,
                parent_col="application_id",
                parent_id=int(data["application_id"]),
            )
        saved_id = _upsert_row(conn, "application_presets", fields, item_id)
    _mark_services_mutation(ref_data_changed=True)
    return saved_id


def save_operating_system(data: dict[str, Any], item_id: int | None = None) -> int:
    fields = {
        "type": data["type"],
        "distro": data.get("distro") or None,
        "version": data["version"],
    }
    with get_connection() as conn:
        saved_id = _upsert_row(conn, "operating_system", fields, item_id)
    _mark_services_mutation(ref_data_changed=True)
    return saved_id


def save_system_profile(data: dict[str, Any], item_id: int | None = None) -> int:
    ref_clk = _opt_num(data.get("gpu_ref_clock_mhz"), float)
    idle_w = _opt_num(data.get("gpu_idle_power_w"), float)
    tdp_w = _opt_num(data.get("gpu_tdp_w"), float)
    if ref_clk is not None and ref_clk <= 0:
        raise ValueError("GPU Ref Clock (MHz) must be positive.")
    if idle_w is not None and idle_w < 0:
        raise ValueError("GPU Idle Power (W) cannot be negative.")
    if tdp_w is not None and tdp_w <= 0:
        raise ValueError("GPU TDP (W) must be positive.")
    if idle_w is not None and tdp_w is not None and tdp_w <= idle_w:
        raise ValueError("GPU TDP (W) must be greater than GPU Idle Power (W).")
    fields = {
        "cpu": str(data["cpu"]).strip(),
        "gpu": str(data["gpu"]).strip(),
        "ram": (str(data.get("ram") or "").strip() or None),
        "tuning_notes": (str(data.get("tuning_notes") or "").strip() or None),
        "gpu_driver": (str(data.get("gpu_driver") or "").strip() or None),
        "gpu_ref_clock_mhz": ref_clk,
        "gpu_idle_power_w": idle_w,
        "gpu_tdp_w": tdp_w,
    }
    with get_connection() as conn:
        saved_id = _upsert_row(conn, "system_profile", fields, item_id)
    _mark_services_mutation(ref_data_changed=True)
    return saved_id


def save_display(data: dict[str, Any], item_id: int | None = None) -> int:
    fields = {
        "model": data["model"],
        "display_panel_type": data["display_panel_type"],
        "max_refresh_rate": float(data["max_refresh_rate"]),
        "max_resolution_w": int(data["max_resolution_w"]),
        "max_resolution_h": int(data["max_resolution_h"]),
        "vrr_type": data["vrr_type"],
        "vrr_min_hz": _opt_num(data.get("vrr_min_hz"), float),
    }
    with get_connection() as conn:
        saved_id = _upsert_row(conn, "display", fields, item_id)
    _mark_services_mutation(ref_data_changed=True)
    return saved_id


def save_peripheral(data: dict[str, Any], item_id: int | None = None) -> int:
    fields = {
        "model": data["model"],
        "type": data["type"],
        "polling_rate_hz": _opt_num(data.get("polling_rate_hz"), int),
        "connection_method": data["connection_method"],
    }
    with get_connection() as conn:
        saved_id = _upsert_row(conn, "peripheral", fields, item_id)
    _mark_services_mutation(ref_data_changed=True)
    return saved_id


def save_pipeline_technology(data: dict[str, Any], item_id: int | None = None) -> int:
    name = str(data.get("name") or "").strip()
    vendor = str(data.get("vendor") or "").strip()
    if not name:
        raise ValueError("Technology name is required.")
    if not vendor:
        raise ValueError("Vendor name is required.")
    layer = str(data.get("integration_layer") or "IN_GAME").strip().upper()
    if layer not in ("IN_GAME", "INJECTOR_MOD", "DRIVER", "EXTERNAL_APP"):
        raise ValueError(f"Unsupported integration layer: {layer}")
    mechanism = str(data.get("mechanism") or "OTHER").strip().upper()
    if mechanism not in ("CPU_GPU_SYNC", "QUEUE_LIMIT", "AI_INTERP", "OPTICAL_FLOW", "REPROJECTION_WARP", "OTHER"):
        raise ValueError(f"Unsupported mechanism: {mechanism}")
    raw_cat = str(data.get("stage_category") or "").strip().lower()
    if raw_cat in ("upscaling", "denoiser"):
        raw_cat = "reconstruction"
    is_lat = bool(data.get("reduces_latency", False))
    is_fg = bool(data.get("generates_frames", False))
    is_ups = bool(data.get("upscales_frames", False))
    is_den = bool(data.get("denoises_frames", False))
    if raw_cat in PIPELINE_STAGE_CATEGORIES:
        stage_cat = raw_cat
    elif is_ups or is_den:
        stage_cat = "reconstruction"
    elif is_lat:
        stage_cat = "latency"
    elif is_fg:
        stage_cat = "frame_gen"
    else:
        stage_cat = "other"
    if stage_cat == "reconstruction":
        is_ups = True
    fields = {
        "name": name,
        "vendor": vendor,
        "integration_layer": layer,
        "mechanism": mechanism,
        "stage_category": stage_cat,
        "reduces_latency": 1 if is_lat else 0,
        "generates_frames": 1 if is_fg else 0,
        "upscales_frames": 1 if is_ups else 0,
        "denoises_frames": 1 if is_den else 0,
    }
    with get_connection() as conn:
        if item_id is None:
            raw_slug = str(data.get("slug") or "").strip() or slugify_catalog_key(name, fallback="tech")
            fields["slug"] = _unique_table_slug(conn, "pipeline_technology", raw_slug)
        saved_id = _upsert_row(conn, "pipeline_technology", fields, item_id)
    _mark_services_mutation(ref_data_changed=True)
    return saved_id


def merge_technology_vendor(source_vendor: str, target_vendor: str) -> int:
    """Atomically rename/merge a vendor string on pipeline_technology rows."""
    src = str(source_vendor or "").strip()
    dst = str(target_vendor or "").strip()
    if not src or not dst:
        raise ValueError("Both source and target vendor names are required.")
    if src == dst:
        return 0
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE pipeline_technology SET vendor = ? WHERE vendor = ?;",
            (dst, src),
        )
        updated = max(0, int(cur.rowcount or 0))
    if updated > 0:
        _mark_services_mutation(ref_data_changed=True)
    return updated


def save_tech_config(data: dict[str, Any], item_id: int | None = None) -> int:
    scaling_mode = (str(data.get("scaling_mode") or "").strip() or None)
    render_scale = _opt_num(data.get("render_scale_pct"), float)
    if render_scale is not None and (render_scale <= 0 or render_scale > 200):
        raise ValueError("Render Scale (%) must be between 0 and 200.")
    if render_scale is None and scaling_mode:
        render_scale = default_render_scale_for_mode(scaling_mode)
    model_preset = format_model_preset(data.get("model_preset"))
    model_variant = normalize_legacy_model_variant(data.get("model_variant"))
    instruction = (str(data.get("instruction") or "").strip() or None)

    fields = {
        "technology_id": int(data["technology_id"]),
        "app_version": (data.get("app_version") or "").strip() or None,
        "model_version": (data.get("model_version") or "").strip() or None,
        "quality_preset": (data.get("quality_preset") or "").strip() or None,
        "scaling_mode": scaling_mode,
        "render_scale_pct": render_scale,
        "model_preset": model_preset,
        "model_variant": model_variant,
        "instruction": instruction,
        "mode": str(data.get("mode") or "ON").strip().upper(),
        "multiplier": _opt_num(data.get("multiplier"), float),
        "target_fps": _opt_num(data.get("target_fps"), int),
        "extra_params": _canonical_json(data.get("extra_params")),
    }
    with get_connection() as conn:
        # Guard against exact duplicate pipeline_tech_config records while keeping distinct presets/variants/instructions/scales separate
        dup_sql = """
            SELECT id FROM pipeline_tech_config
            WHERE technology_id = ?
              AND app_version IS ?
              AND model_version IS ?
              AND quality_preset IS ?
              AND scaling_mode IS ?
              AND render_scale_pct IS ?
              AND model_preset IS ?
              AND model_variant IS ?
              AND instruction IS ?
              AND mode = ?
              AND multiplier IS ?
              AND target_fps IS ?
              AND extra_params IS ?
        """
        dup_params: list[Any] = [
            fields["technology_id"],
            fields["app_version"],
            fields["model_version"],
            fields["quality_preset"],
            fields["scaling_mode"],
            fields["render_scale_pct"],
            fields["model_preset"],
            fields["model_variant"],
            fields["instruction"],
            fields["mode"],
            fields["multiplier"],
            fields["target_fps"],
            fields["extra_params"],
        ]
        if item_id is not None:
            dup_sql += " AND id != ?"
            dup_params.append(int(item_id))
        dup_row = conn.execute(dup_sql + " LIMIT 1;", dup_params).fetchone()
        if dup_row:
            raise ValueError(
                f"An identical pipeline tech config already exists (#{dup_row['id']})."
            )
        if item_id is None:
            t_row = conn.execute(
                "SELECT slug, name FROM pipeline_technology WHERE id = ?;",
                (int(fields["technology_id"]),),
            ).fetchone()
            t_slug = (
                str(t_row["slug"]).strip()
                if (t_row and str(t_row["slug"] or "").strip())
                else slugify_catalog_key(t_row["name"] if t_row else f"tech_{fields['technology_id']}")
            )
            raw_slug = str(data.get("slug") or "").strip() or build_pipeline_config_slug(t_slug, fields)
            fields["slug"] = _unique_table_slug(conn, "pipeline_tech_config", raw_slug)
        saved_id = _upsert_row(conn, "pipeline_tech_config", fields, item_id)
    _mark_services_mutation(ref_data_changed=True)
    return saved_id


# --- Version-Controlled Reference Catalog (`catalog/`) ---


def get_reference_catalog_status(catalog_dir: Path = DEFAULT_CATALOG_DIR) -> dict[str, Any]:
    """Return status of `catalog/` files vs local DB `catalog_meta` sync hash."""
    return _get_catalog_status_db(catalog_dir=catalog_dir)


def sync_reference_catalog(
    *,
    force: bool = False,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
) -> dict[str, Any]:
    """Idempotently sync `catalog/` JSON files into the active SQLite DB and invalidate ref caches."""
    with get_connection() as conn:
        res = _sync_catalog_conn(conn, catalog_dir=catalog_dir, force=force)
    if not res.get("skipped") and (res.get("added") or res.get("updated")):
        _mark_services_mutation(ref_data_changed=True)
    return res


def export_application_to_catalog(
    application_id: int,
    *,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
) -> dict[str, Any]:
    """Export a single application (plus its referenced technologies) into `catalog/`."""
    with get_connection() as conn:
        return _export_app_to_catalog_conn(conn, int(application_id), catalog_dir=catalog_dir)


def export_all_reference_catalog(
    *,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
) -> dict[str, Any]:
    """Export all shared reference metadata (technologies, pipeline configs, applications) into `catalog/`."""
    with get_connection() as conn:
        return _export_all_to_catalog_conn(conn, catalog_dir=catalog_dir)



def delete_reference_item(table: str, item_id: int) -> None:
    if table not in _REF_TABLES:
        raise ValueError(f"Unsupported reference table: {table}")
    with get_connection() as conn:
        conn.execute(f"DELETE FROM {table} WHERE id = ?;", (item_id,))
    _mark_services_mutation(ref_data_changed=True)


def list_component_profiles(
    *,
    domain: str | None = None,
    hardware_id: int | None = None,
) -> list[dict[str, Any]]:
    with get_connection() as conn:
        return _list_component_profiles_conn(conn, domain=domain, hardware_id=hardware_id)


def get_component_profile(profile_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        return _get_component_profile_conn(conn, int(profile_id))


def save_component_profile(data: dict[str, Any], item_id: int | None = None) -> int:
    with get_connection() as conn:
        saved_id = _upsert_component_profile_conn(conn, data, profile_id=item_id)
        affected_pids = [
            int(r[0])
            for r in conn.execute(
                """
                SELECT DISTINCT tc.project_id
                FROM lnk_test_case_profile l
                JOIN test_case tc ON tc.id = l.test_case_id
                WHERE l.component_profile_id = ?;
                """,
                (saved_id,),
            ).fetchall()
        ]
    _mark_services_mutation(affected_project_ids=affected_pids or None, ref_data_changed=True)
    return saved_id


def delete_component_profile(item_id: int) -> None:
    with get_connection() as conn:
        affected_pids = [
            int(r[0])
            for r in conn.execute(
                """
                SELECT DISTINCT tc.project_id
                FROM lnk_test_case_profile l
                JOIN test_case tc ON tc.id = l.test_case_id
                WHERE l.component_profile_id = ?;
                """,
                (int(item_id),),
            ).fetchall()
        ]
        _delete_component_profile_conn(conn, int(item_id))
    _mark_services_mutation(affected_project_ids=affected_pids or None, ref_data_changed=True)


def capture_rig_profiles_from_snapshot(
    snapshot: Mapping[str, Any] | None,
    *,
    hardware_id: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract active Motherboard + RAM profiles from a Step 1 snapshot and match/create
    deduplicated ``component_profiles`` rows by ``(domain, config_hash)``."""
    extracted = build_component_profiles_from_snapshot(snapshot)
    if not extracted:
        return {}
    results: dict[str, dict[str, Any]] = {}
    any_created = False
    with get_connection() as conn:
        for dom, spec in extracted.items():
            pid, created = _find_or_create_component_profile_conn(
                conn,
                dom,
                spec["name"],
                spec.get("satellite"),
                hardware_id=hardware_id,
                extra_json=spec.get("extra_json"),
                notes=spec.get("notes"),
            )
            prof = _get_component_profile_conn(conn, pid)
            results[dom] = {
                "id": pid,
                "created": created,
                "name": str(prof["name"]) if prof else spec["name"],
                "profile": prof,
            }
            if created:
                any_created = True
    if any_created:
        _mark_services_mutation(ref_data_changed=True)
    return results


def _attach_component_profiles_summary(
    tc: dict[str, Any],
    linked_profiles: Mapping[str, dict[str, Any]] | None = None,
) -> None:
    """Attach 4-domain ``component_profiles``, flat domain IDs, Business Vault ``resolved_profiles``,
    domain badges, and interaction notes onto a ``test_case`` dict."""
    lp = dict(linked_profiles) if isinstance(linked_profiles, Mapping) else {}
    resolved = resolve_effective_profiles(lp)
    tc["component_profiles"] = lp
    tc["component_profile_ids"] = {
        d: (int(lp[d]["id"]) if d in lp and lp[d].get("id") is not None else None)
        for d in COMPONENT_PROFILE_DOMAINS
    }
    tc["mb_profile_id"] = tc["component_profile_ids"]["motherboard"]
    tc["ram_profile_id"] = tc["component_profile_ids"]["ram"]
    tc["cpu_profile_id"] = tc["component_profile_ids"]["cpu"]
    tc["gpu_profile_id"] = tc["component_profile_ids"]["gpu"]
    tc["resolved_profiles"] = resolved
    tc["component_profile_badges"] = dict(resolved["domain_badges"])
    tc["component_profiles_summary"] = str(resolved["summary_badge"] or "")
    tc["profile_interactions"] = list(resolved["interactions"])


# --- Projects ---


def list_projects() -> list[dict[str, Any]]:
    with get_connection() as conn:
        token = get_db_cache_token(conn)
        if token is not None:
            with _SUMMARY_CACHE_LOCK:
                cached = _PROJECTS_LIST_CACHE.get(token)
                if cached is not None:
                    return [dict(item) for item in cached]

        proj_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(project);")}
        tc_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(test_case);")}
        has_hub_author = (
            conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='hub_author';").fetchone()
            is not None
        )
        has_proj_author = has_hub_author and "author_id" in proj_cols
        author_select_sql = "ha.display_name AS author_name," if has_proj_author else "NULL AS author_name,"
        author_join_sql = "LEFT JOIN hub_author ha ON ha.author_id = p.author_id" if has_proj_author else ""

        rows = conn.execute(
            f"""
            SELECT p.*,
                   {author_select_sql}
                   (SELECT COUNT(*) FROM test_case tc WHERE tc.project_id = p.id) AS test_case_count,
                   (SELECT COUNT(*) FROM test_case tc WHERE tc.project_id = p.id AND tc.status IN ('COMPLETED', 'COMPLETED-PRIVATE')) AS completed_case_count,
                   (SELECT COUNT(*) FROM test_case tc WHERE tc.project_id = p.id AND tc.status = 'COMPLETED-PRIVATE') AS private_case_count,
                   (SELECT COUNT(*) FROM test_case tc WHERE tc.project_id = p.id AND tc.status != 'COMPLETED-PRIVATE') AS publishable_case_count,
                   (
                       SELECT COUNT(*)
                       FROM test_run tr
                       JOIN test_case tc ON tc.id = tr.test_case_id
                       WHERE tc.project_id = p.id
                   ) AS run_count,
                   (
                       SELECT COUNT(*)
                       FROM test_run tr
                       JOIN test_case tc ON tc.id = tr.test_case_id
                       WHERE tc.project_id = p.id AND tc.status != 'COMPLETED-PRIVATE'
                   ) AS publishable_run_count,
                   (
                       SELECT COUNT(DISTINCT lrc.capture_id)
                       FROM lnk_run_capture lrc
                       JOIN test_run tr ON tr.id = lrc.test_run_id
                       JOIN test_case tc ON tc.id = tr.test_case_id
                       WHERE tc.project_id = p.id
                   ) AS capture_count
            FROM project p
            {author_join_sql}
            ORDER BY p.ts_last_modified DESC, p.id DESC;
            """
        ).fetchall()

        # Lightweight distinct case authors per project for multi-author badges & filtering
        contrib_by_proj: dict[int, list[tuple[str, str]]] = defaultdict(list)
        if has_hub_author and "author_id" in tc_cols:
            for ar in conn.execute(
                """
                SELECT DISTINCT tc.project_id,
                                tc.author_id,
                                COALESCE(ha.display_name, 'Unknown') AS author_name
                FROM test_case tc
                LEFT JOIN hub_author ha ON ha.author_id = tc.author_id
                WHERE tc.author_id IS NOT NULL
                ORDER BY tc.project_id ASC, LOWER(author_name) ASC;
                """
            ).fetchall():
                contrib_by_proj[int(ar["project_id"])].append((str(ar["author_id"]), str(ar["author_name"])))

        # Fast capture-link scan: avoids scanning 543k+ sat_pm_latency rows for HW OSLTT cases or already-cached captures
        cur = conn.cursor()
        cur.row_factory = None
        all_links = list(
            cur.execute(
                """
                SELECT tc.project_id,
                       tc.id,
                       tr.id,
                       tc.input_stimulus,
                       tc.status,
                       lrc.capture_id,
                       hc.source_system,
                       COALESCE(ft.total_frames, 0) AS pm_total_frames
                FROM test_case tc
                JOIN test_run tr ON tr.test_case_id = tc.id
                JOIN lnk_run_capture lrc ON lrc.test_run_id = tr.id
                JOIN hub_capture hc ON hc.id = lrc.capture_id
                LEFT JOIN sat_pm_frametime ft ON ft.capture_id = hc.id AND hc.source_system = 'PRESENTMON';
                """
            )
        )

        # Load OSLTT captures first to determine which cases actually have non-excluded OSLTT shots
        osltt_caps = {
            (int(cap_id), "OSLTT")
            for _pid_i, _cid_i, _rid_i, _stim, _status_s, cap_id, src, _pm_tf in all_links
            if str(src).upper() == "OSLTT"
        }
        osltt_cache = _ensure_captures_cached(conn, osltt_caps) if osltt_caps else {}
        cases_with_osltt: set[tuple[int, int]] = set()
        for pid_i, cid_i, _rid_i, _stim, _status_s, cap_id, src, _pm_tf in all_links:
            if str(src).upper() == "OSLTT":
                entry = osltt_cache.get((int(cap_id), "OSLTT"))
                if entry and entry["metrics"].get("OSLTT_TOTAL"):
                    cases_with_osltt.add((pid_i, cid_i))

        sw_needed_caps: set[tuple[int, str]] = set()
        for pid_i, cid_i, _rid_i, _stim, _status_s, cap_id, src, pm_tf in all_links:
            src_u = str(src).upper()
            if src_u == "OSLTT":
                continue
            if (pid_i, cid_i) not in cases_with_osltt:
                sw_needed_caps.add((int(cap_id), src_u))
            elif src_u == "PRESENTMON" and int(pm_tf or 0) <= 0:
                sw_needed_caps.add((int(cap_id), "PRESENTMON"))

        cap_cache = dict(osltt_cache)
        if sw_needed_caps:
            cap_cache.update(_ensure_captures_cached(conn, sw_needed_caps))

        case_run_samples: dict[tuple[int, int, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        case_stimulus: dict[tuple[int, int], str] = {}
        case_status: dict[tuple[int, int], str] = {}
        osltt_samples_by_proj: dict[int, int] = defaultdict(int)
        pm_samples_by_proj: dict[int, int] = defaultdict(int)

        for pid_i, cid_i, rid_i, stim, status_s, cap_id, src, pm_tf in all_links:
            case_stimulus[(pid_i, cid_i)] = str(stim or "CLICK")
            case_status[(pid_i, cid_i)] = str(status_s or "PLANNED").upper()
            src_u = str(src).upper()
            entry = cap_cache.get((int(cap_id), src_u))
            if src_u == "PRESENTMON":
                if int(pm_tf or 0) > 0:
                    pm_samples_by_proj[pid_i] += int(pm_tf)
                elif entry is not None:
                    pm_samples_by_proj[pid_i] += int(entry.get("valid_count") or 0)
            if entry is None:
                continue
            if src_u == "OSLTT":
                tots = entry["metrics"].get("OSLTT_TOTAL")
                if tots:
                    case_run_samples[(pid_i, cid_i, "OSLTT_TOTAL")][rid_i].extend(tots)
                    osltt_samples_by_proj[pid_i] += len(tots)
            elif (pid_i, cid_i) not in cases_with_osltt:
                for m_key, vals in entry["metrics"].items():
                    if vals:
                        case_run_samples[(pid_i, cid_i, m_key)][rid_i].extend(vals)

    proj_target_ci: dict[int, float] = {}
    proj_target_mode: dict[int, str] = {}
    proj_target_pct: dict[int, float] = {}
    for r in rows:
        pid_i = int(r["id"])
        keys = set(r.keys())
        raw_ci = r["target_ci_moe_ms"] if "target_ci_moe_ms" in keys else None
        raw_mode = r["ci_target_mode"] if "ci_target_mode" in keys else None
        raw_pct = r["ci_target_pct"] if "ci_target_pct" in keys else None
        proj_target_ci[pid_i] = max(0.1, float(raw_ci)) if raw_ci is not None and float(raw_ci) > 0 else DEFAULT_TARGET_MOE_MS
        proj_target_mode[pid_i] = normalize_ci_target_mode(raw_mode)
        proj_target_pct[pid_i] = (
            max(0.1, float(raw_pct)) if raw_pct is not None and float(raw_pct) > 0 else DEFAULT_CI_TARGET_PCT
        )

    # Pick the same primary metric per (project_id, test_case_id) as the Workbench and evaluate pooled fences + CI convergence
    metrics_by_case: dict[tuple[int, int], dict[str, dict[int, list[float]]]] = defaultdict(dict)
    for (pid, cid, metric), run_map in case_run_samples.items():
        metrics_by_case[(pid, cid)][metric] = run_map

    outliers_by_proj: dict[int, int] = defaultdict(int)
    converged_by_proj: dict[int, int] = defaultdict(int)
    for (pid, cid), m_dict in metrics_by_case.items():
        prim = _pick_metric_series(set(m_dict.keys()), case_stimulus.get((pid, cid), "CLICK"))
        if prim and prim in m_dict:
            run_map = m_dict[prim]
            pooled_vals = [v for rvals in run_map.values() for v in rvals]
            min_ms = HARD_MIN_LATENCY_MS if prim == "OSLTT_TOTAL" else None
            outliers_by_proj[pid] += int(
                detect_total_latency_outliers(pooled_vals, min_valid_ms=min_ms)["count"]
            )
            if case_status.get((pid, cid), "PLANNED") not in EXCLUDED_FROM_PUBLISH_STATUSES:
                valid_runs_samples = [rvals for rvals in run_map.values() if len(rvals) >= 2]
                prim_spec = get_metric_spec(resolve_workbench_metric_id("latency", case_primary_metric=prim))
                suff = analyze_sampling_sufficiency(
                    valid_runs_samples,
                    metric_spec=prim_spec,
                    ci_target_mode=proj_target_mode.get(pid, DEFAULT_CI_TARGET_MODE),
                    ci_target_pct=proj_target_pct.get(pid, DEFAULT_CI_TARGET_PCT),
                    ci_target_abs=proj_target_ci.get(pid, DEFAULT_TARGET_MOE_MS),
                )
                if suff.get("status") == "converged":
                    converged_by_proj[pid] += 1

    result: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        pid_i = int(item["id"])
        ci_total_c = int(item.get("publishable_case_count") or 0)
        conv_c = int(converged_by_proj.get(pid_i, 0))
        item["target_ci_moe_ms"] = proj_target_ci.get(pid_i, DEFAULT_TARGET_MOE_MS)
        item["ci_target_mode"] = proj_target_mode.get(pid_i, DEFAULT_CI_TARGET_MODE)
        item["ci_target_pct"] = proj_target_pct.get(pid_i, DEFAULT_CI_TARGET_PCT)
        item["outlier_count"] = outliers_by_proj.get(pid_i, 0)
        item["osltt_sample_count"] = int(osltt_samples_by_proj.get(pid_i, 0))
        item["presentmon_sample_count"] = int(pm_samples_by_proj.get(pid_i, 0))
        item["ci_target_case_count"] = ci_total_c
        item["ci_converged_count"] = conv_c
        item["ci_converged_pct"] = int(round((conv_c / ci_total_c) * 100.0)) if ci_total_c > 0 else None
        contribs = contrib_by_proj.get(pid_i, [])
        all_aids = {aid for aid, _ in contribs}
        if item.get("author_id"):
            all_aids.add(str(item["author_id"]))
        item["contributor_ids"] = sorted(all_aids)
        item["contributor_names"] = [nm for _, nm in contribs]
        item["mixed_authors"] = len(all_aids) > 1
        result.append(item)

    if token is not None:
        with _SUMMARY_CACHE_LOCK:
            _prune_cache_for_db(_PROJECTS_LIST_CACHE, token, tuple_key=False)
            _PROJECTS_LIST_CACHE[token] = result
    return [dict(item) for item in result]


def create_project(
    name: str,
    description: str | None = None,
    target_runs_per_case: int = 3,
    min_valid_shots_per_run: int = 30,
    target_ci_moe_ms: float = DEFAULT_TARGET_MOE_MS,
    ci_target_mode: str = DEFAULT_CI_TARGET_MODE,
    ci_target_pct: float = DEFAULT_CI_TARGET_PCT,
    primary_domain: str = DEFAULT_PROJECT_DOMAIN,
) -> int:
    now = _now_iso()
    fields = {
        "name": name.strip(),
        "description": (description or "").strip() or None,
        "primary_domain": normalize_project_domain(primary_domain),
        "target_runs_per_case": max(1, int(target_runs_per_case)),
        "min_valid_shots_per_run": max(1, int(min_valid_shots_per_run)),
        "target_ci_moe_ms": max(0.1, float(target_ci_moe_ms)),
        "ci_target_mode": normalize_ci_target_mode(ci_target_mode),
        "ci_target_pct": max(0.1, min(50.0, float(ci_target_pct))),
        "ts_created": now,
        "ts_last_modified": now,
    }
    with get_connection() as conn:
        proj_cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
        if "primary_domain" not in proj_cols:
            fields.pop("primary_domain", None)
        pid = _upsert_row(conn, "project", fields)
    _mark_services_mutation(affected_project_ids=[pid])
    return pid


def create_project_with_matrix(
    *,
    name: str,
    description: str | None = None,
    target_runs_per_case: int = 3,
    min_valid_shots_per_run: int = 30,
    target_ci_moe_ms: float = DEFAULT_TARGET_MOE_MS,
    ci_target_mode: str = DEFAULT_CI_TARGET_MODE,
    ci_target_pct: float = DEFAULT_CI_TARGET_PCT,
    primary_domain: str = DEFAULT_PROJECT_DOMAIN,
    planned_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Atomically create a project and all selected initial matrix test cases in a single SQLite transaction."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Project name is required.")
    now = _now_iso()
    fields = {
        "name": clean_name,
        "description": (description or "").strip() or None,
        "primary_domain": normalize_project_domain(primary_domain),
        "target_runs_per_case": max(1, int(target_runs_per_case)),
        "min_valid_shots_per_run": max(1, int(min_valid_shots_per_run)),
        "target_ci_moe_ms": max(0.1, float(target_ci_moe_ms)),
        "ci_target_mode": normalize_ci_target_mode(ci_target_mode),
        "ci_target_pct": max(0.1, min(50.0, float(ci_target_pct))),
        "ts_created": now,
        "ts_last_modified": now,
    }
    with get_connection() as conn:
        proj_cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
        if "primary_domain" not in proj_cols:
            fields.pop("primary_domain", None)
        pid = _upsert_row(conn, "project", fields)
        batch_res = (
            _create_planned_cases_conn(conn, pid, planned_rows)
            if planned_rows
            else {"created_count": 0, "skipped_existing": 0, "created_ids": []}
        )
    _mark_services_mutation(affected_project_ids=[int(pid)])
    return {
        "project_id": int(pid),
        "created_count": int(batch_res.get("created_count", 0)),
        "skipped_existing": int(batch_res.get("skipped_existing", 0)),
        "created_ids": list(batch_res.get("created_ids", [])),
    }


def update_project(
    project_id: int,
    *,
    name: str,
    description: str | None = None,
    target_runs_per_case: int = 3,
    min_valid_shots_per_run: int = 30,
    target_ci_moe_ms: float | None = None,
    ci_target_mode: str | None = None,
    ci_target_pct: float | None = None,
    primary_domain: str | None = None,
) -> None:
    fields: dict[str, Any] = {
        "name": name.strip(),
        "description": (description or "").strip() or None,
        "target_runs_per_case": max(1, int(target_runs_per_case)),
        "min_valid_shots_per_run": max(1, int(min_valid_shots_per_run)),
        "ts_last_modified": _now_iso(),
    }
    if primary_domain is not None:
        fields["primary_domain"] = normalize_project_domain(primary_domain)
    if target_ci_moe_ms is not None:
        fields["target_ci_moe_ms"] = max(0.1, float(target_ci_moe_ms))
    if ci_target_mode is not None:
        fields["ci_target_mode"] = normalize_ci_target_mode(ci_target_mode)
    elif target_ci_moe_ms is not None and ci_target_pct is None:
        # Preserve backward compatibility for legacy callers updating only target_ci_moe_ms
        fields["ci_target_mode"] = "absolute"
    if ci_target_pct is not None:
        fields["ci_target_pct"] = max(0.1, min(50.0, float(ci_target_pct)))
    with get_connection() as conn:
        if "primary_domain" in fields:
            proj_cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
            if "primary_domain" not in proj_cols:
                fields.pop("primary_domain", None)
        _upsert_row(conn, "project", fields, item_id=int(project_id))
    _mark_services_mutation(affected_project_ids=[int(project_id)])


def update_project_precision_target(
    project_id: int,
    *,
    ci_target_mode: str,
    ci_target_pct: float | None = None,
    target_ci_moe_ms: float | None = None,
) -> dict[str, Any]:
    """Update only a project's CI precision target configuration (used by Workbench banner quick-switch)."""
    pid = int(project_id)
    norm_mode = normalize_ci_target_mode(ci_target_mode)
    fields: dict[str, Any] = {
        "ci_target_mode": norm_mode,
        "ts_last_modified": _now_iso(),
    }
    if ci_target_pct is not None:
        fields["ci_target_pct"] = max(0.1, min(50.0, float(ci_target_pct)))
    if target_ci_moe_ms is not None:
        fields["target_ci_moe_ms"] = max(0.05, float(target_ci_moe_ms))
    with get_connection() as conn:
        _upsert_row(conn, "project", fields, item_id=pid)
        row = conn.execute(
            "SELECT ci_target_mode, ci_target_pct, target_ci_moe_ms FROM project WHERE id = ?;",
            (pid,),
        ).fetchone()
    _mark_services_mutation(affected_project_ids=[pid])
    return {
        "ci_target_mode": normalize_ci_target_mode(row["ci_target_mode"]) if row else norm_mode,
        "ci_target_pct": float(row["ci_target_pct"]) if (row and row["ci_target_pct"]) else DEFAULT_CI_TARGET_PCT,
        "target_ci_moe_ms": float(row["target_ci_moe_ms"]) if (row and row["target_ci_moe_ms"]) else DEFAULT_TARGET_MOE_MS,
    }


def set_project_published(project_id: int, is_published: bool) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE project SET is_published = ?, ts_last_modified = ? WHERE id = ?;",
            (1 if is_published else 0, _now_iso(), int(project_id)),
        )
    _mark_services_mutation(affected_project_ids=[int(project_id)])


_UNSET = object()


def update_project_protocol_settings(
    project_id: int,
    *,
    require_restart_between_cases: bool | None = None,
    restart_warn_mode: RestartWarnMode | str | None = None,
    block_queue_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | str | None = None,
    target_game_exe: Any = _UNSET,
) -> dict[str, Any]:
    """Update project-level run protocol / split-plot / restart-guard settings and return the updated values."""
    pid = int(project_id)
    with get_connection() as conn:
        proj_cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
        cur_row = conn.execute("SELECT * FROM project WHERE id = ?;", (pid,)).fetchone()
        if not cur_row:
            raise ValueError(f"Project #{pid} not found.")
        cur_d = dict(cur_row)

        updates: dict[str, Any] = {}

        if restart_warn_mode is not None:
            norm_rmode = normalize_restart_warn_mode(restart_warn_mode)
            if "restart_warn_mode" in proj_cols:
                updates["restart_warn_mode"] = norm_rmode
            updates["require_restart_between_cases"] = 0 if norm_rmode == "off" else 1
        elif require_restart_between_cases is not None:
            req_b = bool(require_restart_between_cases)
            updates["require_restart_between_cases"] = 1 if req_b else 0
            if "restart_warn_mode" in proj_cols:
                updates["restart_warn_mode"] = "every_case" if req_b else "off"

        if group_by_factors is not None:
            norm_factors = normalize_group_by_factors(list(group_by_factors))
            if "queue_group_by_json" in proj_cols:
                updates["queue_group_by_json"] = json.dumps(norm_factors)
            updates["block_queue_by_scene"] = 1 if "scene" in norm_factors else 0
        elif block_queue_by_scene is not None:
            bbs = bool(block_queue_by_scene)
            updates["block_queue_by_scene"] = 1 if bbs else 0
            if "queue_group_by_json" in proj_cols:
                cur_factors = normalize_group_by_factors(cur_d.get("queue_group_by_json"))
                if bbs:
                    next_factors = ["scene", *[f for f in cur_factors if f != "scene"]]
                else:
                    next_factors = [f for f in cur_factors if f != "scene"]
                updates["queue_group_by_json"] = json.dumps(next_factors)

        if group_scope is not None and "queue_group_scope" in proj_cols:
            updates["queue_group_scope"] = normalize_group_scope(group_scope)

        if target_game_exe is not _UNSET:
            clean_exe = str(target_game_exe or "").strip() or None
            updates["target_game_exe"] = clean_exe

        if updates:
            updates["ts_last_modified"] = _now_iso()
            set_sql = ", ".join(f"{k} = ?" for k in updates)
            conn.execute(f"UPDATE project SET {set_sql} WHERE id = ?;", (*updates.values(), pid))

        row = conn.execute("SELECT * FROM project WHERE id = ?;", (pid,)).fetchone()
    if updates:
        _mark_services_mutation(affected_project_ids=[pid])
    if not row:
        raise ValueError(f"Project #{pid} not found.")
    rd = dict(row)
    req_legacy = bool(int(rd["require_restart_between_cases"])) if rd.get("require_restart_between_cases") is not None else True
    bbs_legacy = bool(int(rd["block_queue_by_scene"])) if rd.get("block_queue_by_scene") is not None else True
    rmode = normalize_restart_warn_mode(rd.get("restart_warn_mode"), fallback_require_restart=req_legacy)
    factors = (
        normalize_group_by_factors(rd.get("queue_group_by_json"))
        if rd.get("queue_group_by_json") is not None
        else (["scene"] if bbs_legacy else [])
    )
    return {
        "project_id": pid,
        "require_restart_between_cases": rmode != "off",
        "restart_warn_mode": rmode,
        "block_queue_by_scene": "scene" in factors,
        "group_by_factors": factors,
        "group_scope": normalize_group_scope(rd.get("queue_group_scope")),
        "target_game_exe": str(rd.get("target_game_exe") or "").strip() or None,
    }


def get_or_init_project_queue(
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: Any = None,
) -> dict[str, Any]:
    """Return the active split-plot/RCBD queue for `project_id`, initializing or rolling over blocks as needed."""
    pid = int(project_id)
    with get_connection() as conn:
        queue_dict, mutated = _get_or_init_project_queue_conn(
            conn,
            pid,
            block_by_scene=block_by_scene,
            group_by_factors=group_by_factors,
            group_scope=group_scope,
            rng=rng,
        )
    if mutated:
        _mark_services_mutation(affected_project_ids=[pid])
    return queue_dict


def complete_queue_step_for_run(
    project_id: int,
    test_case_id: int,
    run_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: Any = None,
) -> bool:
    """Mark the earliest pending queue slot for `test_case_id` as completed and roll over to Block N+1 if done."""
    pid = int(project_id)
    with get_connection() as conn:
        completed = _complete_queue_step_for_run_conn(
            conn,
            pid,
            int(test_case_id),
            int(run_id),
            block_by_scene=block_by_scene,
            group_by_factors=group_by_factors,
            group_scope=group_scope,
            rng=rng,
        )
    if completed:
        _mark_services_mutation(affected_project_ids=[pid])
    return completed


def skip_queue_step(
    queue_item_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: Any = None,
) -> dict[str, Any]:
    """Mark a pending queue item as skipped and return the updated project queue."""
    with get_connection() as conn:
        pid, queue_dict = _skip_queue_step_conn(
            conn,
            int(queue_item_id),
            block_by_scene=block_by_scene,
            group_by_factors=group_by_factors,
            group_scope=group_scope,
            rng=rng,
        )
    _mark_services_mutation(affected_project_ids=[pid])
    return queue_dict


def reshuffle_pending_block(
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: Any = None,
) -> dict[str, Any]:
    """Reshuffle only pending items in the active block, preserving completed and skipped history."""
    pid = int(project_id)
    with get_connection() as conn:
        queue_dict, mutated = _reshuffle_pending_block_conn(
            conn,
            pid,
            block_by_scene=block_by_scene,
            group_by_factors=group_by_factors,
            group_scope=group_scope,
            rng=rng,
        )
    if mutated:
        _mark_services_mutation(affected_project_ids=[pid])
    return queue_dict


def rebuild_pending_queue(
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: Any = None,
) -> dict[str, Any]:
    """Regenerate pending queue items for the current split-plot grouping/scope without altering completed history."""
    pid = int(project_id)
    with get_connection() as conn:
        queue_dict, mutated = _rebuild_pending_queue_conn(
            conn,
            pid,
            block_by_scene=block_by_scene,
            group_by_factors=group_by_factors,
            group_scope=group_scope,
            rng=rng,
        )
    if mutated:
        _mark_services_mutation(affected_project_ids=[pid])
    return queue_dict


def compute_case_setup_transition(
    prev_case_id: int | None,
    next_case_id: int | None,
) -> StepTransition:
    """Compute any split-plot group boundary setup delta between two test cases in the same project."""
    with get_connection() as conn:
        return _compute_case_setup_transition_conn(conn, prev_case_id, next_case_id)


def get_project_session_warnings(project_id: int) -> dict[str, Any]:
    """Return same-case and (if enabled) cross-case game session collision warnings for a project."""
    with get_connection() as conn:
        return _get_project_session_warnings_conn(conn, int(project_id))


def check_live_session_conflict(
    project_id: int,
    test_case_id: int,
    *,
    resolver: Callable[..., CaptureProcessSnapshot] | None = None,
) -> SessionConflict | None:
    """Check whether the currently running game process already recorded a run in this case or project."""
    with get_connection() as conn:
        return _check_live_session_conflict_conn(
            conn,
            int(project_id),
            int(test_case_id),
            resolver=resolver,
        )


def delete_project(project_id: int) -> None:
    deleted_caps: list[int] = []
    with get_connection() as conn:
        cand_caps = [
            int(r[0])
            for r in conn.execute(
                """
                SELECT DISTINCT lrc.capture_id
                FROM lnk_run_capture lrc
                JOIN test_run tr ON tr.id = lrc.test_run_id
                JOIN test_case tc ON tc.id = tr.test_case_id
                WHERE tc.project_id = ?;
                """,
                (project_id,),
            ).fetchall()
        ]
        conn.execute("DELETE FROM project WHERE id = ?;", (project_id,))
        deleted_caps = _cleanup_orphan_captures(conn, cand_caps)
    _mark_services_mutation(
        affected_project_ids=[int(project_id)],
        evicted_capture_ids=deleted_caps,
        ref_data_changed=True,
    )


# --- Test Cases & Project Stats ---



def _load_pipeline_breakdowns(
    conn: sqlite3.Connection,
    project_id: int,
    stimulus_by_case: dict[int, str],
) -> dict[int, dict[str, Any]]:
    """Compute run-aligned pipeline latency breakdowns (OSLTT + PresentMon/CapFrameX) from cached captures."""
    cur = conn.cursor()
    cur.row_factory = None
    links = list(
        cur.execute(
            """
            SELECT tr.test_case_id, tr.id, lrc.capture_id, hc.source_system
            FROM test_case tc
            JOIN test_run tr ON tr.test_case_id = tc.id
            JOIN lnk_run_capture lrc ON lrc.test_run_id = tr.id
            JOIN hub_capture hc ON hc.id = lrc.capture_id
            WHERE tc.project_id = ?;
            """,
            (project_id,),
        )
    )
    cap_cache = _ensure_captures_cached(conn, {(int(cap_id), str(src)) for _, _, cap_id, src in links})

    osltt_by_case: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    pm_by_case: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    cfx_candidates: list[tuple[int, int, dict[str, Any]]] = []

    for cid, rid, cap_id, src in links:
        cid_i, rid_i, src_u = int(cid), int(rid), str(src).upper()
        entry = cap_cache.get((int(cap_id), src_u))
        if not entry:
            continue
        if src_u == "OSLTT":
            bd = entry.get("breakdown")
            if bd is not None:
                osltt_by_case[cid_i][rid_i] = bd
        elif src_u == "PRESENTMON":
            stim = str(stimulus_by_case.get(cid_i) or "CLICK").upper()
            bd = entry.get("breakdown_click") if stim in ("CLICK", "HOLD_CLICK") else entry.get("breakdown_nonclick")
            if bd is not None:
                pm_by_case[cid_i][rid_i] = bd
        elif src_u == "CAPFRAMEX":
            bd = entry.get("breakdown")
            if bd is not None:
                cfx_candidates.append((cid_i, rid_i, bd))

    for cid_i, rid_i, bd in cfx_candidates:
        if rid_i not in pm_by_case[cid_i]:
            pm_by_case[cid_i][rid_i] = bd

    def _aggregate_pm_runs(p_sel: list[dict[str, Any]]) -> dict[str, Any]:
        pm_pc_ms = float(np.mean([x["pm_pc_ms"] for x in p_sel]))
        render_vals = [x["render_ms"] for x in p_sel if x.get("render_ms") is not None]
        flip_vals = [x["flip_wait_ms"] for x in p_sel if x.get("flip_wait_ms") is not None]
        render_ms = float(np.mean(render_vals)) if len(render_vals) == len(p_sel) else None
        flip_wait_ms = float(np.mean(flip_vals)) if len(flip_vals) == len(p_sel) else None
        has_split = all(x["os_sampling_ms"] is not None and x["game_cpu_ms"] is not None for x in p_sel)
        if has_split:
            os_samp: float | None = float(np.mean([x["os_sampling_ms"] for x in p_sel]))
            game_cpu: float | None = float(np.mean([x["game_cpu_ms"] for x in p_sel]))
            os_game = os_samp + game_cpu
        else:
            os_samp = None
            game_cpu = None
            os_game = float(np.mean([x["os_game_cpu_ms"] for x in p_sel]))
        src_metric = p_sel[0]["source_metric"]
        src_sys = p_sel[0].get("source_system") or _METRIC_META.get(src_metric, {}).get("source_system", "PRESENTMON")
        return {
            "pm_samples": sum(x["n_samples"] for x in p_sel),
            "pm_source_metric": src_metric,
            "pm_source_system": src_sys,
            "pm_source_label": _METRIC_META.get(src_metric, {}).get("label", "PresentMon"),
            "os_sampling_ms": os_samp,
            "game_cpu_ms": game_cpu,
            "os_game_cpu_ms": os_game,
            "render_ms": render_ms,
            "flip_wait_ms": flip_wait_ms,
            "pm_pc_ms": pm_pc_ms,
        }

    # 3. Combine per test case (run-aligned when both exist)
    breakdowns: dict[int, dict[str, Any]] = {}
    all_case_ids = set(osltt_by_case.keys()) | set(pm_by_case.keys())

    for cid in all_case_ids:
        o_runs = osltt_by_case.get(cid, {})
        p_runs = pm_by_case.get(cid, {})
        paired_ids = sorted(set(o_runs) & set(p_runs))

        if paired_ids:
            o_sel = [o_runs[rid] for rid in paired_ids]
            pm_agg = _aggregate_pm_runs([p_runs[rid] for rid in paired_ids])
            hid_ms = float(np.mean([x["hid_ms"] for x in o_sel]))
            e2e_ms = float(np.mean([x["e2e_ms"] for x in o_sel]))
            display_raw = e2e_ms - hid_ms - pm_agg["pm_pc_ms"]
            breakdowns[cid] = {
                "mode": "PAIRED",
                "paired_runs": len(paired_ids),
                "total_osltt_runs": len(o_runs),
                "total_pm_runs": len(p_runs),
                "osltt_shots": sum(x["n_shots"] for x in o_sel),
                **pm_agg,
                "hid_ms": hid_ms,
                "display_ms": max(0.0, display_raw),
                "display_raw_ms": display_raw,
                "overlap_ms": max(0.0, -display_raw),
                "e2e_ms": e2e_ms,
            }
        elif p_runs:
            pm_agg = _aggregate_pm_runs(list(p_runs.values()))
            breakdowns[cid] = {
                "mode": "PM_ONLY",
                "paired_runs": 0,
                "total_osltt_runs": 0,
                "total_pm_runs": len(p_runs),
                "osltt_shots": 0,
                **pm_agg,
                "hid_ms": None,
                "display_ms": None,
                "display_raw_ms": None,
                "overlap_ms": 0.0,
                "e2e_ms": None,
            }
        elif o_runs:
            o_sel = list(o_runs.values())
            hid_ms = float(np.mean([x["hid_ms"] for x in o_sel]))
            proc_ms = float(np.mean([x["proc_ms"] for x in o_sel]))
            e2e_ms = float(np.mean([x["e2e_ms"] for x in o_sel]))
            has_pretest = proc_ms > 0.05 and (e2e_ms - hid_ms - proc_ms) > 0.05
            breakdowns[cid] = {
                "mode": "OSLTT_ONLY",
                "paired_runs": 0,
                "total_osltt_runs": len(o_runs),
                "total_pm_runs": 0,
                "osltt_shots": sum(x["n_shots"] for x in o_sel),
                "pm_samples": 0,
                "pm_source_metric": None,
                "pm_source_label": None,
                "hid_ms": hid_ms,
                "osltt_proc_ms": proc_ms if has_pretest else None,
                "osltt_rest_ms": max(0.0, e2e_ms - hid_ms - (proc_ms if has_pretest else 0.0)),
                "e2e_ms": e2e_ms,
            }

    return breakdowns


def list_test_cases_with_stats(
    project_id: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t_start = time.perf_counter()
    pid = int(project_id)
    with get_connection() as conn:
        token = get_db_cache_token(conn)
        if token is not None:
            cache_key = (token, pid)
            with _SUMMARY_CACHE_LOCK:
                cached = _PROJECT_CASES_CACHE.get(cache_key)
                if cached is not None:
                    _CACHE_STATS["hits"] += 1
                    _record_profile(
                        "list_test_cases_with_stats",
                        {
                            "project_id": pid,
                            "cache_hit": True,
                            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                        },
                    )
                    return _clone_cases_and_omnibus(cached[0], cached[1])
            with _SUMMARY_CACHE_LOCK:
                _CACHE_STATS["misses"] += 1

        proj = conn.execute(
            "SELECT target_runs_per_case FROM project WHERE id = ?;", (pid,)
        ).fetchone()
        target_runs = int(proj["target_runs_per_case"]) if proj else 3

        has_tc_author = schema_has_author_provenance(conn, "test_case")
        tc_author_sel = "ha.display_name AS author_name," if has_tc_author else "NULL AS author_name,"
        tc_author_join = "LEFT JOIN hub_author ha ON ha.author_id = tc.author_id" if has_tc_author else ""
        rows = conn.execute(
            f"""
            SELECT tc.*,
                   {tc_author_sel}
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
                   os.version AS os_version,
                   sp.gpu_ref_clock_mhz,
                   sp.gpu_idle_power_w,
                   sp.gpu_tdp_w
            FROM test_case tc
            {tc_author_join}
            JOIN application a ON a.id = tc.application_id
            LEFT JOIN application_version av ON av.id = tc.application_version_id
            LEFT JOIN application_presets ap ON ap.id = tc.application_preset_id
            LEFT JOIN application_scene sc ON sc.id = tc.scene_id
            LEFT JOIN system_profile sp ON sp.id = tc.system_profile_id
            LEFT JOIN operating_system os ON os.id = tc.operating_system_id
            LEFT JOIN display d ON d.id = tc.display_id
            WHERE tc.project_id = ?
            ORDER BY tc.id ASC;
            """,
            (pid,),
        ).fetchall()

        case_ids = [int(r["id"]) for r in rows]
        stacks_by_case = _load_tech_stacks_for_cases(conn, case_ids)
        profiles_by_case = _get_profiles_for_cases_conn(conn, case_ids)
        samples_map = _load_project_latency_samples_fast(conn, pid)

        stimulus_by_case = {int(r["id"]): str(r["input_stimulus"] or "CLICK") for r in rows}
        breakdowns_by_case = _load_pipeline_breakdowns(conn, pid, stimulus_by_case)

        runs_meta_by_case: dict[int, list[dict[str, Any]]] = defaultdict(list)
        all_run_ids: list[int] = []
        has_hw_snap_col = "hw_snapshot_hash" in set(table_columns(conn, "test_run"))
        hw_snap_sel = ", tr.hw_snapshot_hash" if has_hw_snap_col else ", NULL AS hw_snapshot_hash"
        for rr in conn.execute(
            f"""
            SELECT tr.id, tr.test_case_id, tr.title, tr.run_timestamp, tr.note,
                   tr.author_id, rha.display_name AS author_name,
                   tr.game_exe, tr.game_pid, tr.game_start_time_ms, tr.game_session_key{hw_snap_sel}
            FROM test_run tr
            LEFT JOIN hub_author rha ON rha.author_id = tr.author_id
            JOIN test_case tc ON tc.id = tr.test_case_id
            WHERE tc.project_id = ?
            ORDER BY tr.test_case_id ASC, tr.id ASC;
            """,
            (pid,),
        ):
            r_dict = dict(rr)
            runs_meta_by_case[int(rr["test_case_id"])].append(r_dict)
            all_run_ids.append(int(rr["id"]))

        session_warnings = _get_project_session_warnings_conn(conn, pid)
        hw_by_run, hw_src_by_run, ft_by_run, _pm_ft_by_run = _load_hw_and_ft_for_runs(conn, all_run_ids)
        sc_meta_by_run = _load_sc_meta_for_runs(conn, all_run_ids)
        env_by_run = _load_run_environments_for_runs(conn, all_run_ids)
        pso_cap_ids_proj = [
            int(p_ft["capture_id"])
            for p_ft in _pm_ft_by_run.values()
            if p_ft.get("capture_id") is not None and int(p_ft.get("pso_compile_count") or 0) > 0
        ]
        pso_summaries_by_cap = (
            read_pm_pso_summaries(conn, pso_cap_ids_proj) if pso_cap_ids_proj else {}
        )
        hw_snap_hashes = {
            str(rm.get("hw_snapshot_hash") or "").strip()
            for c_runs in runs_meta_by_case.values()
            for rm in c_runs
            if rm.get("hw_snapshot_hash")
        }
        hw_snaps_by_hash = get_hardware_snapshots_bulk(conn, hw_snap_hashes) if hw_snap_hashes else {}

        run_telemetry_by_case: dict[int, list[dict[str, Any]]] = defaultdict(list)
        case_hw_ft_agg: dict[int, dict[str, float | None]] = {}
        for cid in case_ids:
            c_runs = runs_meta_by_case.get(cid, [])
            load_vals: list[float] = []
            pwr_vals: list[float] = []
            temp_vals: list[float] = []
            clk_vals: list[float] = []
            vram_vals: list[float] = []
            disp_vals: list[float] = []
            pres_vals: list[float] = []
            p99_disp_vals: list[float] = []
            p99_pres_vals: list[float] = []
            p999_disp_vals: list[float] = []
            p999_pres_vals: list[float] = []
            active_vals: list[float] = []
            busy_pct_vals: list[float] = []
            for rm in c_runs:
                rid = int(rm["id"])
                hw = hw_by_run.get(rid)
                ft = ft_by_run.get(rid)
                r_load = hw.get("avg_gpu_load_pct") if hw else None
                r_pwr = hw.get("avg_gpu_power_w") if (hw and hw.get("avg_gpu_power_w") is not None and float(hw["avg_gpu_power_w"]) > 0) else None
                r_temp = hw.get("avg_gpu_temp_c") if (hw and hw.get("avg_gpu_temp_c") is not None and float(hw["avg_gpu_temp_c"]) > 0) else None
                r_clk = hw.get("avg_gpu_clock_mhz") if (hw and hw.get("avg_gpu_clock_mhz") is not None and float(hw["avg_gpu_clock_mhz"]) > 0) else None
                r_vram = hw.get("avg_vram_used_mb") if (hw and hw.get("avg_vram_used_mb") is not None and float(hw["avg_vram_used_mb"]) > 0) else None
                r_disp = ft.get("avg_ms_between_display_change") if (ft and ft.get("avg_ms_between_display_change") is not None and float(ft["avg_ms_between_display_change"]) > 0) else None
                r_pres = ft.get("avg_ms_between_presents") if (ft and ft.get("avg_ms_between_presents") is not None and float(ft["avg_ms_between_presents"]) > 0) else None
                r_p99_disp = ft.get("p99_ms_between_display_change") if (ft and ft.get("p99_ms_between_display_change") is not None and float(ft["p99_ms_between_display_change"]) > 0) else None
                r_p99_pres = ft.get("p99_ms_between_presents") if (ft and ft.get("p99_ms_between_presents") is not None and float(ft["p99_ms_between_presents"]) > 0) else None
                r_p999_disp = ft.get("p999_ms_between_display_change") if (ft and ft.get("p999_ms_between_display_change") is not None and float(ft["p999_ms_between_display_change"]) > 0) else None
                r_p999_pres = ft.get("p999_ms_between_presents") if (ft and ft.get("p999_ms_between_presents") is not None and float(ft["p999_ms_between_presents"]) > 0) else None
                r_act = ft.get("avg_gpu_busy_ms") if (ft and ft.get("avg_gpu_busy_ms") is not None and float(ft["avg_gpu_busy_ms"]) > 0) else None
                r_bpct = ft.get("avg_gpu_busy_pct") if ft else None

                if r_load is not None:
                    load_vals.append(float(r_load))
                if r_pwr is not None:
                    pwr_vals.append(float(r_pwr))
                if r_temp is not None:
                    temp_vals.append(float(r_temp))
                if r_clk is not None:
                    clk_vals.append(float(r_clk))
                if r_vram is not None:
                    vram_vals.append(float(r_vram))
                if r_disp is not None:
                    disp_vals.append(float(r_disp))
                if r_pres is not None:
                    pres_vals.append(float(r_pres))
                if r_p99_disp is not None:
                    p99_disp_vals.append(float(r_p99_disp))
                if r_p99_pres is not None:
                    p99_pres_vals.append(float(r_p99_pres))
                if r_p999_disp is not None:
                    p999_disp_vals.append(float(r_p999_disp))
                if r_p999_pres is not None:
                    p999_pres_vals.append(float(r_p999_pres))
                if r_act is not None:
                    active_vals.append(float(r_act))
                if r_bpct is not None:
                    busy_pct_vals.append(float(r_bpct))

                run_telemetry_by_case[cid].append(
                    {
                        "test_run_id": rid,
                        "test_case_id": cid,
                        "hw_source_system": hw_src_by_run.get(rid),
                        "ft_source_system": ft.get("source_system") if ft else None,
                        "avg_gpu_load_pct": r_load,
                        "avg_gpu_power_w": r_pwr,
                        "avg_gpu_temp_c": r_temp,
                        "avg_gpu_clock_mhz": r_clk,
                        "avg_vram_used_mb": r_vram,
                        "avg_disp_ms": r_disp,
                        "avg_present_ms": r_pres,
                        "p99_disp_ms": r_p99_disp,
                        "p99_present_ms": r_p99_pres,
                        "p999_disp_ms": r_p999_disp,
                        "p999_present_ms": r_p999_pres,
                        "avg_gpu_active_ms": r_act,
                        "avg_gpu_busy_pct": r_bpct,
                    }
                )
            avg_disp_case = (sum(disp_vals) / len(disp_vals)) if disp_vals else None
            avg_pres_case = (sum(pres_vals) / len(pres_vals)) if pres_vals else None
            p99_disp_case = (sum(p99_disp_vals) / len(p99_disp_vals)) if p99_disp_vals else None
            p99_pres_case = (sum(p99_pres_vals) / len(p99_pres_vals)) if p99_pres_vals else None
            p999_disp_case = (sum(p999_disp_vals) / len(p999_disp_vals)) if p999_disp_vals else None
            p999_pres_case = (sum(p999_pres_vals) / len(p999_pres_vals)) if p999_pres_vals else None
            eff_ft_case = avg_disp_case if avg_disp_case is not None else avg_pres_case
            eff_p99_case = p99_disp_case if p99_disp_case is not None else p99_pres_case
            eff_p999_case = p999_disp_case if p999_disp_case is not None else p999_pres_case
            avg_fps_case = (1000.0 / eff_ft_case) if (eff_ft_case is not None and eff_ft_case > 0.0) else None
            p1_low_case = (1000.0 / eff_p99_case) if (eff_p99_case is not None and eff_p99_case > 0.0) else None
            p01_low_case = (1000.0 / eff_p999_case) if (eff_p999_case is not None and eff_p999_case > 0.0) else None
            avg_pwr_case = (sum(pwr_vals) / len(pwr_vals)) if pwr_vals else None
            fps_per_w_case = (
                (avg_fps_case / avg_pwr_case)
                if (avg_fps_case is not None and avg_pwr_case is not None and avg_pwr_case > 0.0)
                else None
            )
            case_hw_ft_agg[cid] = {
                "run_count": len(c_runs),
                "avg_gpu_load_pct": (sum(load_vals) / len(load_vals)) if load_vals else None,
                "avg_gpu_power_w": avg_pwr_case,
                "avg_gpu_temp_c": (sum(temp_vals) / len(temp_vals)) if temp_vals else None,
                "avg_gpu_clock_mhz": (sum(clk_vals) / len(clk_vals)) if clk_vals else None,
                "avg_vram_used_mb": (sum(vram_vals) / len(vram_vals)) if vram_vals else None,
                "avg_disp_ms": avg_disp_case,
                "avg_present_ms": avg_pres_case,
                "p99_disp_ms": p99_disp_case,
                "p99_present_ms": p99_pres_case,
                "p999_disp_ms": p999_disp_case,
                "p999_present_ms": p999_pres_case,
                "avg_ft_ms": eff_ft_case,
                "p99_ft_ms": eff_p99_case,
                "p999_ft_ms": eff_p999_case,
                "avg_fps": avg_fps_case,
                "p1_low_fps": p1_low_case,
                "p01_low_fps": p01_low_case,
                "fps_per_watt": fps_per_w_case,
                "avg_gpu_active_ms": (sum(active_vals) / len(active_vals)) if active_vals else None,
                "avg_gpu_busy_pct": (sum(busy_pct_vals) / len(busy_pct_vals)) if busy_pct_vals else None,
            }

    t_sql_done = time.perf_counter()

    cases: list[dict[str, Any]] = []
    omnibus_groups: list[dict[str, Any]] = []

    for r in rows:
        tc = dict(r)
        cid = int(tc["id"])
        tc["is_baseline"] = bool(int(tc.get("is_baseline") or 0))
        tc.update(case_hw_ft_agg.get(cid, {}))
        _attach_component_profiles_summary(tc, profiles_by_case.get(cid, {}))
        _attach_stack_summary(tc, stacks_by_case.get(cid, []))

        case_metrics = samples_map.get(cid, {})
        avail_keys = set(case_metrics.keys())
        primary_metric = _pick_metric_series(avail_keys, tc["input_stimulus"])
        pc_metric = _pick_metric_series(avail_keys, tc["input_stimulus"], stage_filter="PC_LATENCY")

        def _summarize_metric(metric_key: str | None) -> tuple[dict[str, Any], list[float], list[float]]:
            if not metric_key or metric_key not in case_metrics:
                return compute_latency_stats([]), [], []
            all_vals: list[float] = []
            run_meds: list[float] = []
            run_arrays: list[list[float]] = []
            for vals in case_metrics[metric_key].values():
                all_vals.extend(vals)
                run_meds.append(float(np.median(vals)))
                run_arrays.append(vals)
            st = compute_latency_stats(all_vals)
            ci = compute_cluster_ci95(run_arrays)
            st["ci_95_run_count"] = ci["run_count"]
            st["ci_95_moe_ms"] = ci["moe_95_ms"]
            st["mean_ci_low"] = ci["mean_ci_low"]
            st["mean_ci_high"] = ci["mean_ci_high"]
            st["geomean_ci_low"] = ci["geomean_ci_low"]
            st["geomean_ci_high"] = ci["geomean_ci_high"]
            st["geomean_ci_half_ms"] = ci["geomean_half_ms"]
            st["geomean_ci_moe_pct"] = ci["geomean_moe_pct"]
            return st, all_vals, run_meds

        primary_stats, all_shots, run_medians = _summarize_metric(primary_metric)
        pc_stats, pc_shots, pc_run_medians = _summarize_metric(pc_metric)
        e2e_stats, e2e_shots, e2e_run_medians = _summarize_metric("OSLTT_TOTAL" if "OSLTT_TOTAL" in avail_keys else None)
        e2e_cent_stats, e2e_cent_shots, e2e_cent_run_medians = _summarize_metric(
            "OSLTT_CENTROID" if "OSLTT_CENTROID" in avail_keys else None
        )
        e2e_t50_stats, e2e_t50_shots, e2e_t50_run_medians = _summarize_metric(
            "OSLTT_T50" if "OSLTT_T50" in avail_keys else None
        )
        e2e_t90_stats, e2e_t90_shots, e2e_t90_run_medians = _summarize_metric(
            "OSLTT_T90" if "OSLTT_T90" in avail_keys else None
        )

        run_summaries: list[dict[str, Any]] = []
        run_patterns: list[PatternResult] = []
        primary_by_run = case_metrics.get(primary_metric, {}) if primary_metric else {}
        prim_min_ms = HARD_MIN_LATENCY_MS if primary_metric == "OSLTT_TOTAL" else None
        pooled_case_fences = detect_total_latency_outliers(all_shots, min_valid_ms=prim_min_ms) if all_shots else None
        for idx, rm in enumerate(runs_meta_by_case.get(cid, []), start=1):
            rid = int(rm["id"])
            vals = primary_by_run.get(rid, [])
            r_st = compute_latency_stats(vals)
            pat = classify_run_pattern(vals)
            if vals:
                run_patterns.append(pat)
            out_info = detect_total_latency_outliers(
                vals, reference_fences=pooled_case_fences, min_valid_ms=prim_min_ms
            )
            hard_cnt = int(out_info["hard_count"])
            soft_cnt = int(out_info["soft_count"])
            out_cnt = int(out_info["count"])
            ts_raw = str(rm.get("run_timestamp") or "")
            time_str = ts_raw[11:16] if len(ts_raw) >= 16 else ts_raw[:10]
            r_ft_d = ft_by_run.get(rid) or {}
            r_hw_d = hw_by_run.get(rid) or {}
            r_disp_ms = r_ft_d.get("avg_ms_between_display_change")
            r_disp_ms = float(r_disp_ms) if (r_disp_ms is not None and float(r_disp_ms) > 0) else None
            r_pres_ms = r_ft_d.get("avg_ms_between_presents")
            r_pres_ms = float(r_pres_ms) if (r_pres_ms is not None and float(r_pres_ms) > 0) else None
            r_p99_disp = r_ft_d.get("p99_ms_between_display_change")
            r_p99_disp = float(r_p99_disp) if (r_p99_disp is not None and float(r_p99_disp) > 0) else None
            r_p99_pres = r_ft_d.get("p99_ms_between_presents")
            r_p99_pres = float(r_p99_pres) if (r_p99_pres is not None and float(r_p99_pres) > 0) else None
            r_p999_disp = r_ft_d.get("p999_ms_between_display_change")
            r_p999_disp = float(r_p999_disp) if (r_p999_disp is not None and float(r_p999_disp) > 0) else None
            r_p999_pres = r_ft_d.get("p999_ms_between_presents")
            r_p999_pres = float(r_p999_pres) if (r_p999_pres is not None and float(r_p999_pres) > 0) else None
            r_eff_ft = r_disp_ms if r_disp_ms is not None else r_pres_ms
            r_eff_p99 = r_p99_disp if r_p99_disp is not None else r_p99_pres
            r_eff_p999 = r_p999_disp if r_p999_disp is not None else r_p999_pres
            r_avg_fps = (1000.0 / r_eff_ft) if (r_eff_ft is not None and r_eff_ft > 0) else None
            r_p1_low = (1000.0 / r_eff_p99) if (r_eff_p99 is not None and r_eff_p99 > 0) else None
            r_p01_low = (1000.0 / r_eff_p999) if (r_eff_p999 is not None and r_eff_p999 > 0) else None
            r_gpu_w = r_hw_d.get("avg_gpu_power_w")
            r_gpu_w = float(r_gpu_w) if (r_gpu_w is not None and float(r_gpu_w) > 0) else None
            r_fps_per_w = (r_avg_fps / r_gpu_w) if (r_avg_fps is not None and r_gpu_w is not None) else None
            r_mj_frame = (r_gpu_w * r_eff_ft) if (r_gpu_w is not None and r_eff_ft is not None) else None
            r_pm_ft_d = _pm_ft_by_run.get(rid) or {}
            r_pso_cnt = r_pm_ft_d.get("pso_compile_count")
            r_pso_ms = r_pm_ft_d.get("total_pso_compile_ms")
            r_pso_summary: dict[str, Any] | None = None
            if r_pso_cnt is not None and int(r_pso_cnt) > 0:
                p_cid = r_pm_ft_d.get("capture_id")
                cached_pso = pso_summaries_by_cap.get(int(p_cid)) if p_cid is not None else None
                if cached_pso is not None:
                    r_pso_summary = dict(cached_pso)
                else:
                    r_pso_summary = classify_legacy_pso_summary(
                        r_pso_cnt,
                        r_pso_ms,
                        r_pm_ft_d.get("duration_s"),
                    )
            run_summaries.append(
                {
                    "id": rid,
                    "index": idx,
                    "title": str(rm.get("title") or f"Run {idx}"),
                    "note": rm.get("note"),
                    "run_timestamp": ts_raw,
                    "time_str": time_str or "—",
                    "geomean": r_st["geomean"],
                    "median": r_st["median"],
                    "stddev": r_st["stddev"],
                    "count": r_st["count"],
                    "avg_disp_ms": r_disp_ms,
                    "avg_present_ms": r_pres_ms,
                    "p99_disp_ms": r_p99_disp,
                    "p99_present_ms": r_p99_pres,
                    "p999_disp_ms": r_p999_disp,
                    "p999_present_ms": r_p999_pres,
                    "avg_ft_ms": r_eff_ft,
                    "p99_ft_ms": r_eff_p99,
                    "p999_ft_ms": r_eff_p999,
                    "avg_fps": r_avg_fps,
                    "p1_low_fps": r_p1_low,
                    "p01_low_fps": r_p01_low,
                    "avg_gpu_power_w": r_gpu_w,
                    "fps_per_watt": r_fps_per_w,
                    "mj_per_frame": r_mj_frame,
                    "hard_outlier_count": hard_cnt,
                    "soft_tail_count": soft_cnt,
                    "outlier_count": out_cnt,
                    "pso_compile_count": r_pso_cnt,
                    "total_pso_compile_ms": r_pso_ms,
                    "pso_summary": r_pso_summary,
                    "pattern": pat.to_dict(),
                    "game_pid": rm.get("game_pid"),
                    "author_id": rm.get("author_id"),
                    "author_name": rm.get("author_name"),
                    "session_warning": session_warnings["by_run"].get(rid),
                    "sc_telemetry": sc_meta_by_run.get(rid),
                }
            )
        tc["run_summaries"] = run_summaries
        tc["sc_telemetry_summary"] = compute_sc_case_confounds(
            [sc_meta_by_run[int(rm["id"])] for rm in runs_meta_by_case.get(cid, []) if int(rm["id"]) in sc_meta_by_run]
        )
        tc["session_warning"] = session_warnings["by_case"].get(cid)
        tc["total_hard_outliers"] = sum(rs["hard_outlier_count"] for rs in run_summaries)
        tc["total_soft_tails"] = sum(rs["soft_tail_count"] for rs in run_summaries)
        tc["total_outliers"] = sum(rs["outlier_count"] for rs in run_summaries)
        tc["pattern"] = aggregate_case_patterns(run_patterns).to_dict() if run_patterns else None

        tc["stats"] = primary_stats
        tc["latency_source"] = (
            {**_METRIC_META[primary_metric], "source_metric": primary_metric}
            if primary_metric in _METRIC_META
            else None
        )
        tc["stage_stats"] = {
            "END_TO_END": e2e_stats if e2e_stats["count"] > 0 else None,
            "END_TO_END_CENTROID": e2e_cent_stats if e2e_cent_stats["count"] > 0 else None,
            "END_TO_END_T50": e2e_t50_stats if e2e_t50_stats["count"] > 0 else None,
            "END_TO_END_T90": e2e_t90_stats if e2e_t90_stats["count"] > 0 else None,
            "PC_LATENCY": pc_stats if pc_stats["count"] > 0 else None,
        }
        tc["pc_latency_metric"] = pc_metric
        tc["pipeline_breakdown"] = breakdowns_by_case.get(cid)

        tc["_stage_omnibus_groups"] = {
            "END_TO_END": (
                {
                    "test_case_id": cid,
                    "run_count": len(e2e_run_medians),
                    "shots": e2e_shots,
                    "run_medians": e2e_run_medians,
                    "measurement_class": "HARDWARE_MEASUREMENT",
                }
                if e2e_shots
                else None
            ),
            "END_TO_END_CENTROID": (
                {
                    "test_case_id": cid,
                    "run_count": len(e2e_cent_run_medians),
                    "shots": e2e_cent_shots,
                    "run_medians": e2e_cent_run_medians,
                    "measurement_class": "HARDWARE_MEASUREMENT",
                }
                if e2e_cent_shots
                else None
            ),
            "END_TO_END_T50": (
                {
                    "test_case_id": cid,
                    "run_count": len(e2e_t50_run_medians),
                    "shots": e2e_t50_shots,
                    "run_medians": e2e_t50_run_medians,
                    "measurement_class": "HARDWARE_MEASUREMENT",
                }
                if e2e_t50_shots
                else None
            ),
            "END_TO_END_T90": (
                {
                    "test_case_id": cid,
                    "run_count": len(e2e_t90_run_medians),
                    "shots": e2e_t90_shots,
                    "run_medians": e2e_t90_run_medians,
                    "measurement_class": "HARDWARE_MEASUREMENT",
                }
                if e2e_t90_shots
                else None
            ),
            "PC_LATENCY": (
                {
                    "test_case_id": cid,
                    "run_count": len(pc_run_medians),
                    "shots": pc_shots,
                    "run_medians": pc_run_medians,
                    "measurement_class": "SOFTWARE_ESTIMATE",
                }
                if pc_shots
                else None
            ),
        }

        if all_shots:
            group = {
                "test_case_id": cid,
                "run_count": len(run_medians),
                "shots": all_shots,
                "run_medians": run_medians,
                "measurement_class": tc["latency_source"]["measurement_class"] if tc["latency_source"] else None,
            }
            tc["_omnibus_group"] = group
            omnibus_groups.append(group)
        else:
            tc["_omnibus_group"] = None
        cases.append(tc)

    # Compute per-profile (and project-wide fallback) max GPU clock & power for normalized work metrics
    max_clk_by_prof: dict[Any, float] = {}
    max_pwr_by_prof: dict[Any, float] = {}
    proj_max_clk: float | None = None
    proj_max_pwr: float | None = None
    for tc in cases:
        sp_key = tc.get("system_profile_id")
        c_val = tc.get("avg_gpu_clock_mhz")
        if c_val is not None and float(c_val) > 0.0:
            fc = float(c_val)
            max_clk_by_prof[sp_key] = max(fc, max_clk_by_prof.get(sp_key, 0.0))
            proj_max_clk = fc if proj_max_clk is None else max(proj_max_clk, fc)
        p_val = tc.get("avg_gpu_power_w")
        if p_val is not None and float(p_val) > 0.0:
            fp = float(p_val)
            max_pwr_by_prof[sp_key] = max(fp, max_pwr_by_prof.get(sp_key, 0.0))
            proj_max_pwr = fp if proj_max_pwr is None else max(proj_max_pwr, fp)

    for tc in cases:
        sp_key = tc.get("system_profile_id")
        fb_clk = max_clk_by_prof.get(sp_key) or proj_max_clk
        fb_pwr = max_pwr_by_prof.get(sp_key) or proj_max_pwr
        eff_fps = extract_effective_fps(tc)
        wm = compute_gpu_work_metrics(
            tc.get("avg_gpu_load_pct"),
            tc.get("avg_gpu_clock_mhz"),
            tc.get("avg_gpu_power_w"),
            eff_fps,
            ref_clock_mhz=tc.get("gpu_ref_clock_mhz"),
            idle_power_w=tc.get("gpu_idle_power_w"),
            tdp_w=tc.get("gpu_tdp_w"),
            fallback_max_clock=fb_clk,
            fallback_max_power=fb_pwr,
        )
        tc["gpu_work_metrics"] = wm
        tc["clock_norm_load_pct"] = wm["clock_norm_load_pct"]
        tc["net_power_frac"] = wm["net_power_frac"]
        tc["gpu_work_index_pct"] = wm["gpu_work_index_pct"]
        tc["mj_per_frame"] = wm["mj_per_frame"]

        # Build per-run telemetry series, source provenance & distribution summaries
        run_series: dict[str, list[float]] = defaultdict(list)
        run_sources: dict[str, set[str]] = defaultdict(set)
        pres_ft_ms_runs: list[float] = []
        disp_ft_ms_runs: list[float] = []
        eff_ft_ms_runs: list[float] = []

        def _rec_src(metric_k: str, *srcs: str | None) -> None:
            for s in srcs:
                if s:
                    run_sources[metric_k].add(str(s).upper())

        for rt in run_telemetry_by_case.get(int(tc["id"]), []):
            hw_src = rt.get("hw_source_system")
            ft_src = rt.get("ft_source_system")
            r_load = rt.get("avg_gpu_load_pct")
            r_pwr = rt.get("avg_gpu_power_w")
            r_clk = rt.get("avg_gpu_clock_mhz")
            r_vram = rt.get("avg_vram_used_mb")
            r_disp = rt.get("avg_disp_ms")
            r_pres = rt.get("avg_present_ms")
            r_busy_pct = rt.get("avg_gpu_busy_pct")
            if r_busy_pct is None and rt.get("avg_gpu_active_ms") and r_pres and float(r_pres) > 0:
                r_busy_pct = (float(rt["avg_gpu_active_ms"]) / float(r_pres)) * 100.0

            if r_pwr is not None and float(r_pwr) > 0.0:
                run_series["gpu_power_w"].append(float(r_pwr))
                _rec_src("gpu_power_w", hw_src)
            if r_load is not None:
                run_series["gpu_load_pct"].append(float(r_load))
                _rec_src("gpu_load_pct", hw_src)
            if r_busy_pct is not None:
                run_series["gpu_busy_pct"].append(float(r_busy_pct))
                _rec_src("gpu_busy_pct", ft_src)
            if r_clk is not None and float(r_clk) > 0.0:
                run_series["gpu_clock_mhz"].append(float(r_clk))
                _rec_src("gpu_clock_mhz", hw_src)
            if r_vram is not None and float(r_vram) > 0.0:
                run_series["vram_used_mb"].append(float(r_vram))
                _rec_src("vram_used_mb", hw_src)
            if r_pres is not None and float(r_pres) > 0.0:
                pres_ft_ms_runs.append(float(r_pres))
                run_series["presented_fps"].append(1000.0 / float(r_pres))
                _rec_src("presented_fps", ft_src)
            if r_disp is not None and float(r_disp) > 0.0:
                disp_ft_ms_runs.append(float(r_disp))
                run_series["displayed_fps"].append(1000.0 / float(r_disp))
                _rec_src("displayed_fps", ft_src)

            r_eff_fps = extract_effective_fps(rt)
            if r_eff_fps is not None and r_eff_fps > 0.0:
                eff_ft_ms_runs.append(1000.0 / float(r_eff_fps))
                run_series["effective_fps"].append(float(r_eff_fps))
                _rec_src("effective_fps", ft_src)
                if r_pwr is not None and float(r_pwr) > 0.0:
                    run_series["fps_per_watt"].append(float(r_eff_fps) / float(r_pwr))
                    _rec_src("fps_per_watt", hw_src, ft_src)

            r_wm = compute_gpu_work_metrics(
                r_load,
                r_clk,
                r_pwr,
                r_eff_fps,
                ref_clock_mhz=tc.get("gpu_ref_clock_mhz"),
                idle_power_w=tc.get("gpu_idle_power_w"),
                tdp_w=tc.get("gpu_tdp_w"),
                fallback_max_clock=fb_clk,
                fallback_max_power=fb_pwr,
            )
            for k in ("clock_norm_load_pct", "gpu_work_index_pct"):
                if r_wm.get(k) is not None:
                    run_series[k].append(float(r_wm[k]))
                    _rec_src(k, hw_src)
            if r_wm.get("mj_per_frame") is not None:
                run_series["mj_per_frame"].append(float(r_wm["mj_per_frame"]))
                _rec_src("mj_per_frame", hw_src, ft_src)

        tc["telemetry_run_values"] = {k: vals for k, vals in run_series.items() if vals}
        tel_stats = {k: compute_latency_stats(vals) for k, vals in run_series.items() if vals}
        # Preserve harmonic FPS invariant (1000 / mean(ft_ms)) on pooled FPS means
        for fps_key, ft_list in (
            ("effective_fps", eff_ft_ms_runs),
            ("displayed_fps", disp_ft_ms_runs),
            ("presented_fps", pres_ft_ms_runs),
        ):
            if fps_key in tel_stats and ft_list:
                tel_stats[fps_key]["mean"] = 1000.0 / float(np.mean(ft_list))
        tc["telemetry_stats"] = tel_stats
        tc["telemetry_sources"] = {k: sorted(srcs) for k, srcs in run_sources.items() if srcs}

    # Two-tier misplaced-run detection across all pre-loaded runs in this project (zero DB I/O)
    detector_runs: list[dict[str, Any]] = []
    for tc in cases:
        cid_i = int(tc["id"])
        rm_by_id = {int(rm["id"]): rm for rm in runs_meta_by_case.get(cid_i, [])}
        for rs in tc.get("run_summaries") or []:
            rid_i = int(rs["id"])
            rm_d = rm_by_id.get(rid_i, {})
            ft_d = ft_by_run.get(rid_i) or {}
            pm_ft_d = _pm_ft_by_run.get(rid_i) or {}
            detector_runs.append(
                {
                    "id": rid_i,
                    "test_case_id": cid_i,
                    "hw_snapshot_hash": rm_d.get("hw_snapshot_hash"),
                    "game_exe": rm_d.get("game_exe"),
                    "app_exe": pm_ft_d.get("app_exe"),
                    "run_environment": env_by_run.get(rid_i),
                    "sc_telemetry": sc_meta_by_run.get(rid_i),
                    "avg_ms_between_display_change": ft_d.get("avg_ms_between_display_change"),
                    "avg_ms_between_presents": ft_d.get("avg_ms_between_presents"),
                    "geomean": rs.get("geomean"),
                }
            )
    misplaced_by_run = detect_misplaced_runs(
        cases,
        detector_runs,
        profiles_by_case=profiles_by_case,
        snapshots_by_hash=hw_snaps_by_hash,
    )
    for tc in cases:
        c_mis: dict[int, dict[str, Any]] = {}
        for rs in tc.get("run_summaries") or []:
            rid_i = int(rs["id"])
            finding = misplaced_by_run.get(rid_i)
            rs["misplaced"] = finding
            if finding is not None:
                c_mis[rid_i] = finding
        tc["misplaced_runs"] = c_mis
        tc["misplaced_likely_count"] = sum(
            1 for f in c_mis.values() if f.get("severity") == "misplaced_likely"
        )

    classes = {g["measurement_class"] for g in omnibus_groups if g.get("measurement_class")}
    if len(classes) > 1:
        omnibus = compute_project_omnibus([], target_runs_per_case=target_runs)
        omnibus["mixed_measurement_classes"] = True
    else:
        omnibus = compute_project_omnibus(omnibus_groups, target_runs_per_case=target_runs)
        omnibus["mixed_measurement_classes"] = False

    t_end = time.perf_counter()
    if token is not None:
        with _SUMMARY_CACHE_LOCK:
            _prune_cache_for_db(_PROJECT_CASES_CACHE, token, tuple_key=True)
            _PROJECT_CASES_CACHE[(token, pid)] = (cases, omnibus)
    total_ms = round((t_end - t_start) * 1000.0, 2)
    log_slow_operation(
        "list_test_cases_with_stats",
        total_ms,
        detail=f"project_id={pid} cases={len(cases)} sql={round((t_sql_done - t_start) * 1000.0, 1)}ms",
    )
    _record_profile(
        "list_test_cases_with_stats",
        {
            "project_id": pid,
            "cache_hit": False,
            "cases": len(cases),
            "sql_ms": round((t_sql_done - t_start) * 1000.0, 2),
            "stats_ms": round((t_end - t_sql_done) * 1000.0, 2),
            "total_ms": total_ms,
        },
    )
    return _clone_cases_and_omnibus(cases, omnibus)


def _assert_not_duplicate_test_case(
    conn: sqlite3.Connection,
    data: dict[str, Any],
    exclude_id: int | None = None,
) -> None:
    where_sql, params = _case_identity_where(data)
    sql = f"SELECT id FROM test_case WHERE project_id = ? AND {where_sql}"
    query_params: list[Any] = [int(data["project_id"]), *params]
    if exclude_id is not None:
        sql += " AND id != ?"
        query_params.append(exclude_id)
    cand_ids = [int(r["id"]) for r in conn.execute(sql + ";", query_params).fetchall()]
    if not cand_ids:
        return
    target_prof_tuple = _profile_id_tuple(_extract_profile_id_map(data))
    cand_profs = _get_profiles_for_cases_conn(conn, cand_ids)
    for cid in cand_ids:
        c_map = {
            d: (int(cand_profs.get(cid, {})[d]["id"]) if d in cand_profs.get(cid, {}) else None)
            for d in COMPONENT_PROFILE_DOMAINS
        }
        if _profile_id_tuple(c_map) == target_prof_tuple:
            raise ValueError(
                f"An identical test case already exists in this project (Test Case #{cid})."
            )


def save_test_case(data: dict[str, Any], test_case_id: int | None = None) -> int:
    tech_ids = _normalize_tech_ids(data.get("tech_config_ids"))
    stack_key = _tech_stack_key(tech_ids)
    raw_version_id = data.get("application_version_id")
    version_id = int(raw_version_id) if raw_version_id not in (None, "") else None
    raw_preset_id = data.get("application_preset_id")
    preset_id = int(raw_preset_id) if raw_preset_id not in (None, "") else None
    raw_scene_id = data.get("scene_id")
    scene_id = int(raw_scene_id) if raw_scene_id not in (None, "") else None
    profile_id_map = _extract_profile_id_map(data)
    overrides_str = canonical_overrides_json(data.get("setting_overrides_json"))
    app_id = int(data["application_id"])
    raw_vsync = data.get("tested_v_sync_condition")
    vsync_cond = str(raw_vsync).strip() if raw_vsync not in (None, "") else None
    vsync_prov = None if (vsync_cond is None or vsync_cond == "OFF") else (data.get("tested_v_sync_provider") or None)
    cap_val, cap_prov = normalize_cap_pair(data.get("tested_framerate_cap"), data.get("tested_framerate_cap_provider"))
    if "input_stimulus" in data:
        raw_stim = data.get("input_stimulus")
        stim_norm = (str(raw_stim).strip().upper() or None) if raw_stim not in (None, "") else None
    else:
        stim_norm = "CLICK"
    action_norm = (str(data.get("input_action") or "").strip() or None)
    drv_norm = (str(data.get("gpu_driver_version") or "").strip() or None)
    raw_disp_id = data.get("display_id")
    disp_id = int(raw_disp_id) if raw_disp_id not in (None, "") else None
    raw_hz = data.get("tested_refresh_rate_hz")
    hz_val = float(raw_hz) if raw_hz not in (None, "") else None
    raw_vrr = data.get("tested_vrr_condition")
    vrr_val = int(bool(raw_vrr)) if raw_vrr is not None else None

    payload_for_check = {
        **data,
        "application_id": app_id,
        "application_version_id": version_id,
        "application_preset_id": preset_id,
        "scene_id": scene_id,
        "component_profile_ids": profile_id_map,
        "setting_overrides_json": overrides_str,
        "gpu_driver_version": drv_norm,
        "display_id": disp_id,
        "tested_refresh_rate_hz": hz_val,
        "tested_v_sync_condition": vsync_cond,
        "tested_v_sync_provider": vsync_prov,
        "tested_vrr_condition": vrr_val,
        "tested_framerate_cap": cap_val,
        "tested_framerate_cap_provider": cap_prov,
        "input_stimulus": stim_norm,
        "input_action": action_norm,
        "tech_stack_key": stack_key,
    }
    fields = {
        "project_id": int(data["project_id"]),
        "application_id": app_id,
        "application_version_id": version_id,
        "application_preset_id": preset_id,
        "scene_id": scene_id,
        "setting_overrides_json": overrides_str,
        "operating_system_id": data.get("operating_system_id"),
        "system_profile_id": data.get("system_profile_id"),
        "gpu_driver_version": drv_norm,
        "display_id": disp_id,
        "peripheral_id": data.get("peripheral_id"),
        "tested_resolution_w": data.get("tested_resolution_w"),
        "tested_resolution_h": data.get("tested_resolution_h"),
        "tested_refresh_rate_hz": hz_val,
        "tested_v_sync_condition": vsync_cond,
        "tested_v_sync_provider": vsync_prov,
        "tested_vrr_condition": vrr_val,
        "tested_framerate_cap": cap_val,
        "tested_framerate_cap_provider": cap_prov,
        "input_stimulus": stim_norm,
        "input_action": action_norm,
        "tech_stack_key": stack_key,
        "status": data.get("status", "PLANNED"),
    }
    if "is_baseline" in data:
        fields["is_baseline"] = 1 if bool(data.get("is_baseline")) else 0
    elif test_case_id is None:
        fields["is_baseline"] = 0

    with get_connection() as conn:
        tc_cols = set(table_columns(conn, "test_case"))
        if "is_baseline" not in tc_cols:
            fields.pop("is_baseline", None)
        if "updated_at" in tc_cols:
            fields["updated_at"] = _now_iso()
        if version_id is not None:
            v_row = conn.execute(
                "SELECT application_id FROM application_version WHERE id = ?;", (version_id,)
            ).fetchone()
            if not v_row:
                raise ValueError(f"Application version #{version_id} does not exist.")
            if int(v_row["application_id"]) != app_id:
                raise ValueError("Selected Application Version belongs to a different Application.")
        if preset_id is not None:
            p_row = conn.execute(
                "SELECT application_id FROM application_presets WHERE id = ?;", (preset_id,)
            ).fetchone()
            if not p_row:
                raise ValueError(f"Settings preset #{preset_id} does not exist.")
            if int(p_row["application_id"]) != app_id:
                raise ValueError("Selected Settings Preset belongs to a different Application.")
        if scene_id is not None:
            sc_row = conn.execute(
                "SELECT application_id FROM application_scene WHERE id = ?;", (scene_id,)
            ).fetchone()
            if not sc_row:
                raise ValueError(f"Benchmark scene #{scene_id} does not exist.")
            if int(sc_row["application_id"]) != app_id:
                raise ValueError("Selected Benchmark Scene belongs to a different Application.")
        if tech_ids:
            ph = ", ".join("?" for _ in tech_ids)
            rec_rows = conn.execute(
                f"""
                SELECT cfg.id, t.name, t.stage_category, t.upscales_frames, t.denoises_frames
                FROM pipeline_tech_config cfg
                JOIN pipeline_technology t ON t.id = cfg.technology_id
                WHERE cfg.id IN ({ph});
                """,
                tech_ids,
            ).fetchall()
            recon_hits = [dict(r) for r in rec_rows if is_reconstruction_tech(dict(r))]
            if len(recon_hits) > 1:
                names = ", ".join(str(r["name"]) for r in recon_hits)
                raise ValueError(
                    f"A test case can have at most one Reconstruction stage (attempted to combine: {names})."
                )
        _assert_not_duplicate_test_case(conn, payload_for_check, exclude_id=test_case_id)
        saved_id = _upsert_row(conn, "test_case", fields, test_case_id)
        _set_test_case_profiles_conn(conn, saved_id, profile_id_map, replace_all=True)

        conn.execute("DELETE FROM lnk_case_tech_config WHERE test_case_id = ?;", (saved_id,))
        if tech_ids:
            conn.executemany(
                "INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order) VALUES (?, ?, ?);",
                [(saved_id, cfg_id, idx) for idx, cfg_id in enumerate(tech_ids, start=1)],
            )
        _sync_existing_queue_if_present(conn, fields["project_id"])
        _touch_project(conn, fields["project_id"])
    _mark_services_mutation(affected_project_ids=[fields["project_id"]], ref_data_changed=True)
    return saved_id


def bulk_reassign_preset(case_ids: list[int] | tuple[int, ...], application_preset_id: int | None) -> int:
    """Reassign `application_preset_id` (or clear to None) for a group of test cases atomically."""
    unique_ids = sorted({int(cid) for cid in case_ids})
    if not unique_ids:
        return 0
    preset_id = int(application_preset_id) if application_preset_id not in (None, "") else None
    placeholders = ", ".join("?" for _ in unique_ids)

    touched_pids: set[int] = set()
    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT id, project_id, application_id FROM test_case WHERE id IN ({placeholders});",
            unique_ids,
        ).fetchall()
        if not rows:
            return 0
        if preset_id is not None:
            p_row = conn.execute(
                "SELECT application_id FROM application_presets WHERE id = ?;",
                (preset_id,),
            ).fetchone()
            if not p_row:
                raise ValueError(f"Settings preset #{preset_id} does not exist.")
            preset_app_id = int(p_row["application_id"])
            mismatched = [int(r["id"]) for r in rows if int(r["application_id"]) != preset_app_id]
            if mismatched:
                raise ValueError(
                    f"Cannot assign preset #{preset_id} to test case(s) with a different application: {mismatched}"
                )

        cur = conn.execute(
            f"UPDATE test_case SET application_preset_id = ? WHERE id IN ({placeholders});",
            [preset_id, *unique_ids],
        )
        touched_pids = {int(r["project_id"]) for r in rows}
        for pid in touched_pids:
            _touch_project(conn, pid)
        updated = max(0, int(cur.rowcount or 0))
    if touched_pids:
        _mark_services_mutation(affected_project_ids=touched_pids)
    return updated


def apply_bulk_case_patch(case_ids: list[int] | tuple[int, ...], patch: dict[str, Any]) -> int:
    """Apply a multi-field bulk patch to test_case rows in a single atomic SQLite transaction."""
    unique_ids = sorted({int(cid) for cid in case_ids})
    touched_pids: set[int] = set()
    with get_connection() as conn:
        for chunk in iter_id_chunks(unique_ids):
            ph = ", ".join("?" for _ in chunk)
            touched_pids.update(
                int(r[0])
                for r in conn.execute(
                    f"SELECT DISTINCT project_id FROM test_case WHERE id IN ({ph});",
                    chunk,
                ).fetchall()
            )
        updated = _apply_bulk_patch_conn(conn, case_ids, patch)
        if updated > 0:
            for pid_t in touched_pids:
                _sync_existing_queue_if_present(conn, pid_t)
    if updated > 0 and touched_pids:
        _mark_services_mutation(affected_project_ids=touched_pids, ref_data_changed=True)
    return updated


def list_project_case_signatures(project_id: int) -> set[tuple[Any, ...]]:
    """Return canonical full-condition signatures for all existing test_cases in a project."""
    with get_connection() as conn:
        return _load_project_case_signatures_conn(conn, int(project_id))


def create_planned_cases_batch(project_id: int, planned_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Create multiple planned matrix test cases atomically, skipping exact duplicates."""
    with get_connection() as conn:
        res = _create_planned_cases_conn(conn, int(project_id), planned_rows)
        if int(res.get("created_count", 0)) > 0:
            _sync_existing_queue_if_present(conn, int(project_id))
    if int(res.get("created_count", 0)) > 0:
        _mark_services_mutation(affected_project_ids=[int(project_id)], ref_data_changed=True)
    return res


def update_test_case_status(test_case_id: int, status: str) -> None:
    proj_id: int | None = None
    with get_connection() as conn:
        proj_id = _project_id_for_case(conn, test_case_id)
        if proj_id is not None:
            conn.execute("UPDATE test_case SET status = ? WHERE id = ?;", (status, test_case_id))
            _sync_existing_queue_if_present(conn, proj_id)
            _touch_project(conn, proj_id)
    if proj_id is not None:
        _mark_services_mutation(affected_project_ids=[proj_id])


def set_case_baseline(
    conn_or_case_id: sqlite3.Connection | int,
    case_id_or_siblings: int | Sequence[int] | None = None,
    sibling_case_ids: Sequence[int] | None = None,
    *,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Set explicit baseline on a test case, clearing any prior baseline in ``sibling_case_ids``.

    Accepts either ``(conn, case_id, sibling_case_ids=None)`` or ``(case_id, sibling_case_ids=None)``.
    """
    if isinstance(conn_or_case_id, sqlite3.Connection):
        if case_id_or_siblings is None or isinstance(case_id_or_siblings, Sequence):
            raise TypeError("case_id must be an integer when passing an open sqlite3.Connection.")
        return _set_case_baseline_conn(
            conn_or_case_id,
            int(case_id_or_siblings),
            sibling_case_ids,
            updated_at=updated_at,
        )
    cid = int(conn_or_case_id)
    sibs = case_id_or_siblings if not isinstance(case_id_or_siblings, int) else sibling_case_ids
    with get_connection() as conn:
        res = _set_case_baseline_conn(conn, cid, sibs, updated_at=updated_at)
    proj_id = res.get("project_id")
    if proj_id is not None:
        _mark_services_mutation(affected_project_ids=[int(proj_id)])
    return res


def clear_case_baseline(
    conn_or_case_id: sqlite3.Connection | int,
    case_id: int | None = None,
    *,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Clear explicit baseline on a test case.

    Accepts either ``(conn, case_id)`` or ``(case_id,)``.
    """
    if isinstance(conn_or_case_id, sqlite3.Connection):
        if case_id is None:
            raise TypeError("case_id is required when passing an open sqlite3.Connection.")
        return _clear_case_baseline_conn(conn_or_case_id, int(case_id), updated_at=updated_at)
    cid = int(conn_or_case_id)
    with get_connection() as conn:
        res = _clear_case_baseline_conn(conn, cid, updated_at=updated_at)
    proj_id = res.get("project_id")
    if proj_id is not None:
        _mark_services_mutation(affected_project_ids=[int(proj_id)])
    return res


def delete_test_case(test_case_id: int) -> None:
    t0 = time.perf_counter()
    proj_id: int | None = None
    deleted_caps: list[int] = []
    with get_connection() as conn:
        proj_id = _project_id_for_case(conn, test_case_id)
        cand_caps = [
            int(r[0])
            for r in conn.execute(
                """
                SELECT DISTINCT lrc.capture_id
                FROM lnk_run_capture lrc
                JOIN test_run tr ON tr.id = lrc.test_run_id
                WHERE tr.test_case_id = ?;
                """,
                (test_case_id,),
            ).fetchall()
        ]
        conn.execute("DELETE FROM test_case WHERE id = ?;", (test_case_id,))
        deleted_caps = _cleanup_orphan_captures(conn, cand_caps)
        _sync_existing_queue_if_present(conn, proj_id)
        _touch_project(conn, proj_id)
    _mark_services_mutation(
        affected_project_ids=[proj_id] if proj_id is not None else [],
        evicted_capture_ids=deleted_caps,
        ref_data_changed=True,
    )
    log_slow_operation("delete_test_case", (time.perf_counter() - t0) * 1000.0, detail=f"case_id={test_case_id}")


# --- Cross-Project Matching & Zero-Copy Linking ---


def _find_matching_cases_with_runs(
    conn: sqlite3.Connection,
    tc: dict[str, Any],
) -> list[dict[str, Any]]:
    """Find test cases in other projects with identical v2 settings that have unlinked captures."""
    existing_cap_ids = {
        int(r["capture_id"])
        for r in conn.execute(
            """
            SELECT lrc.capture_id
            FROM lnk_run_capture lrc
            JOIN test_run tr ON tr.id = lrc.test_run_id
            WHERE tr.test_case_id = ?;
            """,
            (tc["id"],),
        )
    }

    where_sql, params = _case_identity_where(tc, alias="tc")
    rows = conn.execute(
        f"""
        SELECT tc.id AS test_case_id,
               tc.project_id,
               p.name AS project_name,
               COUNT(tr.id) AS total_runs,
               MIN(tr.run_timestamp) AS first_run_ts,
               MAX(tr.run_timestamp) AS last_run_ts
        FROM test_case tc
        JOIN project p ON p.id = tc.project_id
        JOIN test_run tr ON tr.test_case_id = tc.id
        WHERE tc.project_id != ? AND {where_sql}
        GROUP BY tc.id
        ORDER BY last_run_ts DESC, tc.id DESC;
        """,
        [int(tc["project_id"]), *params],
    ).fetchall()

    src_prof_map = _get_test_case_profiles_conn(conn, int(tc["id"]))
    src_prof_sig = tuple(
        (str(src_prof_map[d]["config_hash"]) if d in src_prof_map else None)
        for d in COMPONENT_PROFILE_DOMAINS
    )
    cand_prof_map = _get_profiles_for_cases_conn(conn, [int(r["test_case_id"]) for r in rows]) if rows else {}
    rows = [
        r for r in rows
        if tuple(
            (str(cand_prof_map.get(int(r["test_case_id"]), {})[d]["config_hash"])
             if d in cand_prof_map.get(int(r["test_case_id"]), {}) else None)
            for d in COMPONENT_PROFILE_DOMAINS
        ) == src_prof_sig
    ]

    results: list[dict[str, Any]] = []
    for row in rows:
        src_runs = conn.execute(
            "SELECT id FROM test_run WHERE test_case_id = ?;", (row["test_case_id"],)
        ).fetchall()

        new_runs = 0
        new_cfx = 0
        new_pm = 0
        for sr in src_runs:
            caps = conn.execute(
                """
                SELECT hc.id, hc.source_system
                FROM lnk_run_capture lrc
                JOIN hub_capture hc ON hc.id = lrc.capture_id
                WHERE lrc.test_run_id = ?;
                """,
                (sr["id"],),
            ).fetchall()
            if not caps:
                continue
            cap_ids = {int(c["id"]) for c in caps}
            if cap_ids.issubset(existing_cap_ids):
                continue
            new_runs += 1
            sources = {c["source_system"] for c in caps}
            if "CAPFRAMEX" in sources:
                new_cfx += 1
            if "PRESENTMON" in sources:
                new_pm += 1

        results.append(
            {
                "test_case_id": int(row["test_case_id"]),
                "project_id": int(row["project_id"]),
                "project_name": str(row["project_name"]),
                "total_runs": int(row["total_runs"]),
                "new_runs": new_runs,
                "new_cfx_count": new_cfx,
                "new_pm_count": new_pm,
                "first_run_ts": row["first_run_ts"],
                "last_run_ts": row["last_run_ts"],
            }
        )
    return results


def link_runs_from_case(source_case_id: int, target_case_id: int) -> dict[str, int]:
    """Share runs from source_case_id to target_case_id via lnk_run_capture (zero capture duplication)."""
    if source_case_id == target_case_id:
        raise ValueError("Source and target test cases must be different.")

    with get_connection() as conn:
        target_proj_id = _project_id_for_case(conn, target_case_id)
        if target_proj_id is None:
            raise ValueError("Target test case not found.")

        existing_cap_ids = {
            int(r["capture_id"])
            for r in conn.execute(
                """
                SELECT lrc.capture_id
                FROM lnk_run_capture lrc
                JOIN test_run tr ON tr.id = lrc.test_run_id
                WHERE tr.test_case_id = ?;
                """,
                (target_case_id,),
            )
        }

        source_runs = conn.execute(
            "SELECT * FROM test_run WHERE test_case_id = ? ORDER BY id ASC;",
            (source_case_id,),
        ).fetchall()

        now = _now_iso()
        linked = skipped = 0
        for sr in source_runs:
            cap_ids = [
                int(r["capture_id"])
                for r in conn.execute(
                    "SELECT capture_id FROM lnk_run_capture WHERE test_run_id = ?;",
                    (sr["id"],),
                )
            ]
            if not cap_ids or set(cap_ids).issubset(existing_cap_ids):
                skipped += 1
                continue

            new_run_id = _upsert_row(
                conn,
                "test_run",
                {
                    "test_case_id": target_case_id,
                    "title": sr["title"],
                    "run_timestamp": sr["run_timestamp"],
                    "note": sr["note"],
                    "game_exe": sr["game_exe"],
                    "game_pid": sr["game_pid"],
                    "game_start_time_ms": sr["game_start_time_ms"],
                    "game_session_key": sr["game_session_key"],
                    "scaler_exe": sr["scaler_exe"],
                    "scaler_pid": sr["scaler_pid"],
                    "scaler_start_time_ms": sr["scaler_start_time_ms"],
                    "scaler_session_key": sr["scaler_session_key"],
                },
            )
            conn.executemany(
                "INSERT OR IGNORE INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                [(new_run_id, cid, now) for cid in cap_ids],
            )
            existing_cap_ids.update(cap_ids)
            linked += 1

        if linked > 0:
            _mark_case_in_progress(conn, target_case_id)
            _touch_project(conn, target_proj_id)

    if linked > 0:
        _mark_services_mutation(affected_project_ids=[target_proj_id])
    return {"copied": linked, "linked": linked, "skipped": skipped}



# --- Runs, Captures & Ingestion ---


def pool_run_telemetry(
    runs: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Pool hardware and frame-time telemetry across runs, ignoring NULL/non-positive gaps cleanly."""
    hw_list = [r["hw_telemetry"] for r in runs if isinstance(r.get("hw_telemetry"), dict)]
    ft_list = [r["frame_time"] for r in runs if isinstance(r.get("frame_time"), dict)]
    pm_ft_list = [r["pm_frametime"] for r in runs if isinstance(r.get("pm_frametime"), dict)]

    def _mean_pos(dicts: list[dict[str, Any]], key: str, *, allow_zero: bool = False) -> float | None:
        vals: list[float] = []
        for d in dicts:
            v = d.get(key)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(fv):
                continue
            if allow_zero and fv >= 0.0:
                vals.append(fv)
            elif not allow_zero and fv > 0.0:
                vals.append(fv)
        return float(np.mean(vals)) if vals else None

    pooled_hw: dict[str, Any] | None = None
    if hw_list:
        clk_vals = [
            float(d["avg_gpu_clock_mhz"])
            for d in hw_list
            if d.get("avg_gpu_clock_mhz") is not None and float(d["avg_gpu_clock_mhz"]) > 0.0
        ]
        pooled_hw = {
            "avg_gpu_load_pct": _mean_pos(hw_list, "avg_gpu_load_pct", allow_zero=True),
            "avg_gpu_power_w": _mean_pos(hw_list, "avg_gpu_power_w"),
            "avg_gpu_temp_c": _mean_pos(hw_list, "avg_gpu_temp_c"),
            "avg_gpu_clock_mhz": float(np.mean(clk_vals)) if clk_vals else None,
            "gpu_clock_min_mhz": float(min(clk_vals)) if clk_vals else None,
            "gpu_clock_max_mhz": float(max(clk_vals)) if clk_vals else None,
            "gpu_clock_run_count": len(clk_vals),
            "avg_vram_used_mb": _mean_pos(hw_list, "avg_vram_used_mb"),
            "avg_cpu_total_load_pct": _mean_pos(hw_list, "avg_cpu_total_load_pct", allow_zero=True),
            "avg_cpu_core_max_load_pct": _mean_pos(hw_list, "avg_cpu_core_max_load_pct", allow_zero=True),
            "avg_cpu_clock_mhz": _mean_pos(hw_list, "avg_cpu_clock_mhz"),
            "avg_cpu_power_w": _mean_pos(hw_list, "avg_cpu_power_w"),
            "avg_cpu_temp_c": _mean_pos(hw_list, "avg_cpu_temp_c"),
            "run_count": len(hw_list),
        }

    pooled_ft: dict[str, Any] | None = None
    ft_sources = ft_list or pm_ft_list
    if ft_sources:
        all_ft = ft_list if ft_list else pm_ft_list
        extra_ft = ft_list + [d for d in pm_ft_list if d not in ft_list]
        modes = Counter(
            str(d["present_mode"]).strip()
            for d in extra_ft
            if d.get("present_mode") and str(d["present_mode"]).strip()
        )
        pooled_ft = {
            "avg_gpu_busy_ms": _mean_pos(all_ft, "avg_gpu_busy_ms"),
            "avg_ms_gpu_wait": _mean_pos(extra_ft, "avg_ms_gpu_wait", allow_zero=True),
            "avg_ms_cpu_busy": _mean_pos(extra_ft, "avg_ms_cpu_busy"),
            "avg_ms_cpu_wait": _mean_pos(extra_ft, "avg_ms_cpu_wait", allow_zero=True),
            "avg_ms_between_presents": _mean_pos(all_ft, "avg_ms_between_presents"),
            "p99_ms_between_presents": _mean_pos(all_ft, "p99_ms_between_presents"),
            "avg_ms_between_display_change": _mean_pos(all_ft, "avg_ms_between_display_change"),
            "p99_ms_between_display_change": _mean_pos(all_ft, "p99_ms_between_display_change"),
            "avg_ms_until_displayed": _mean_pos(extra_ft, "avg_ms_until_displayed"),
            "avg_abs_animation_error_ms": _mean_pos(extra_ft, "avg_abs_animation_error_ms", allow_zero=True),
            "present_mode": modes.most_common(1)[0][0] if modes else None,
            "run_count": len(all_ft),
        }

    return pooled_hw, pooled_ft


_SW_METRIC_COL_MAP: dict[str, tuple[str, str, bool, int, str]] = {
    "PM_PC_LATENCY": ("PRESENTMON", "pc_latency_ms", True, 1, "PC_LATENCY"),
    "CFX_PC_LATENCY": ("CAPFRAMEX", "pc_latency_ms", False, 2, "PC_LATENCY"),
    "PM_CLICK_TO_PHOTON": ("PRESENTMON", "click_to_photon_ms", True, 3, "PC_LATENCY"),
    "PM_ALL_INPUT_TO_PHOTON": ("PRESENTMON", "all_input_to_photon_ms", True, 4, "PC_LATENCY"),
    "PM_INSTRUMENTED": ("PRESENTMON", "instrumented_latency_ms", True, 1, "GAME_RENDER_LATENCY"),
}


def _load_sw_measurements_for_runs(
    conn: sqlite3.Connection,
    run_metric_pairs: list[tuple[int, str]],
) -> dict[int, list[dict[str, Any]]]:
    """Load per-frame measurement rows ONLY for runs whose primary display metric is software."""
    if not run_metric_pairs:
        return {}
    by_metric: dict[str, list[int]] = defaultdict(list)
    for rid, metric in run_metric_pairs:
        if metric in _SW_METRIC_COL_MAP:
            by_metric[metric].append(int(rid))

    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for metric, rids in by_metric.items():
        src_sys, col, has_ts, prio, stage = _SW_METRIC_COL_MAP[metric]
        run_caps: list[tuple[int, int]] = []
        for i in range(0, len(rids), 500):
            chunk = rids[i : i + 500]
            ph = ", ".join("?" for _ in chunk)
            for r in conn.execute(
                f"""
                SELECT lrc.test_run_id, lrc.capture_id
                FROM lnk_run_capture lrc
                JOIN hub_capture hc ON hc.id = lrc.capture_id
                WHERE lrc.test_run_id IN ({ph}) AND hc.source_system = ?
                ORDER BY lrc.test_run_id ASC, lrc.capture_id ASC;
                """,
                (*chunk, src_sys),
            ):
                run_caps.append((int(r["test_run_id"]), int(r["capture_id"])))
        if not run_caps:
            continue

        cap_ids = sorted({cid for _, cid in run_caps})
        if src_sys == "PRESENTMON":
            req_cols = ("frame_idx", "time_in_seconds", col, "is_excluded")
            series_map = read_pm_frame_series_bulk(conn, cap_ids, columns=req_cols)
        else:
            req_cols = ("frame_idx", col, "is_excluded")
            series_map = read_cfx_frame_series_bulk(conn, cap_ids, columns=req_cols)

        for rid, cap_id in run_caps:
            s_cols = series_map.get(cap_id)
            if not s_cols or col not in s_cols or "frame_idx" not in s_cols:
                continue
            lat_arr = s_cols[col].astype(np.float64, copy=False)
            fidx_arr = s_cols["frame_idx"]
            ts_arr = s_cols.get("time_in_seconds") if has_ts else None
            excl_arr = s_cols.get("is_excluded")
            fin_idxs = np.flatnonzero(np.isfinite(lat_arr))
            for pos in fin_idxs.tolist():
                fidx = int(fidx_arr[pos])
                s_rid = make_frame_sample_id(cap_id, fidx)
                ts_val = (
                    float(ts_arr[pos])
                    if (ts_arr is not None and math.isfinite(float(ts_arr[pos])))
                    else None
                )
                is_excl = int(excl_arr[pos]) if excl_arr is not None else 0
                out[rid].append(
                    {
                        "id": s_rid,
                        "test_run_id": rid,
                        "capture_id": cap_id,
                        "sample_row_id": s_rid,
                        "latency_stage": stage,
                        "measurement_class": "SOFTWARE_ESTIMATE",
                        "source_system": src_sys,
                        "source_metric": metric,
                        "stage_priority": prio,
                        "sample_index": fidx,
                        "timestamp_s": ts_val,
                        "latency_ms": float(lat_arr[pos]),
                        "is_excluded": is_excl,
                    }
                )
        for rid in rids:
            if rid in out:
                out[rid].sort(key=lambda item: item["sample_index"])
    return out


def _compute_fps_stats(
    fps_vals: Sequence[float],
    *,
    summary_avg_fps: float | None = None,
    frametimes_ms: np.ndarray | Sequence[float] | None = None,
) -> dict[str, Any]:
    ft_arr = (
        np.asarray(frametimes_ms, dtype=np.float64)
        if frametimes_ms is not None
        else np.empty(0, dtype=np.float64)
    )
    ft_arr = ft_arr[np.isfinite(ft_arr) & (ft_arr > 0.0)]

    arr = np.asarray(
        [float(v) for v in fps_vals if v is not None and np.isfinite(float(v)) and float(v) > 0.0],
        dtype=np.float64,
    )
    if ft_arr.size > 0:
        # Derive exact distribution stats from the full un-downsampled frametime array whenever available
        arr = np.clip(1000.0 / ft_arr, 0.1, 2000.0)
    elif arr.size > 0:
        ft_arr = 1000.0 / arr

    if arr.size == 0 and ft_arr.size == 0:
        return {
            "count": 0,
            "avg_fps": round(float(summary_avg_fps), 2) if (summary_avg_fps and summary_avg_fps > 0.0) else None,
            "p1_low_fps": None,
            "p01_low_fps": None,
            "avg_ft_ms": round(1000.0 / float(summary_avg_fps), 3) if (summary_avg_fps and summary_avg_fps > 0.0) else None,
            "median_ft_ms": None,
            "stddev_ft_ms": None,
            "p99_ft_ms": None,
            "p999_ft_ms": None,
            "mean": None,
            "median": None,
            "stddev": None,
            "min": None,
            "p05": None,
            "p95": None,
            "max": None,
        }

    # Always compute Avg FPS via true harmonic mean (1000 / mean(ft_ms)), never arithmetic mean of per-frame FPS
    harm_fps = compute_metric_from_frametimes(ft_arr, "pm_fps_display") if ft_arr.size > 0 else float("nan")
    if summary_avg_fps is not None and float(summary_avg_fps) > 0.0:
        avg_fps = float(summary_avg_fps)
    elif np.isfinite(harm_fps):
        avg_fps = float(harm_fps)
    else:
        avg_fps = float(np.mean(arr))

    p1_low = compute_metric_from_frametimes(ft_arr, "pm_fps_1pct_low_display") if ft_arr.size > 0 else float("nan")
    p01_low = compute_metric_from_frametimes(ft_arr, "pm_fps_01pct_low_display") if ft_arr.size > 0 else float("nan")
    avg_ft = float(np.mean(ft_arr)) if ft_arr.size > 0 else (1000.0 / avg_fps if avg_fps > 0 else None)
    med_ft = float(np.median(ft_arr)) if ft_arr.size > 0 else None
    sd_ft = float(np.std(ft_arr, ddof=1)) if ft_arr.size >= 2 else (0.0 if ft_arr.size == 1 else None)
    p99_ft = float(np.percentile(ft_arr, 99.0)) if ft_arr.size > 0 else None
    p999_ft = float(np.percentile(ft_arr, 99.9)) if ft_arr.size > 0 else None

    return {
        "count": int(arr.size),
        "avg_fps": round(avg_fps, 2),
        "p1_low_fps": round(float(p1_low), 2) if np.isfinite(p1_low) else None,
        "p01_low_fps": round(float(p01_low), 2) if np.isfinite(p01_low) else None,
        "avg_ft_ms": round(avg_ft, 3) if avg_ft is not None else None,
        "median_ft_ms": round(med_ft, 3) if med_ft is not None else None,
        "stddev_ft_ms": round(sd_ft, 3) if sd_ft is not None else None,
        "p99_ft_ms": round(p99_ft, 3) if p99_ft is not None else None,
        "p999_ft_ms": round(p999_ft, 3) if p999_ft is not None else None,
        "mean": round(avg_fps, 2),
        "median": round(float(np.median(arr)), 2),
        "stddev": round(float(np.std(arr, ddof=1)), 2) if arr.size >= 2 else 0.0,
        "min": round(float(np.min(arr)), 2),
        "p05": round(float(np.percentile(arr, 5)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def _persist_frametime_series_conn(
    conn: sqlite3.Connection,
    capture_id: int,
    ft_series: dict[str, Any] | None,
) -> bool:
    """Persist compressed per-frame MsBetweenPresents / MsBetweenDisplayChange BLOBs into sat_frametime_series."""
    if not isinstance(ft_series, dict):
        return False
    pres_blob = encode_float32_series(ft_series.get("presents_ms"))
    disp_blob = encode_float32_series(ft_series.get("display_ms"))
    if pres_blob is None and disp_blob is None:
        return False
    frame_count = int(
        ft_series.get("frame_count")
        or max(
            len(ft_series.get("presents_ms") or ()),
            len(ft_series.get("display_ms") or ()),
        )
    )
    conn.execute(
        """
        INSERT OR REPLACE INTO sat_frametime_series (
            capture_id, frame_count, encoding, presents_blob, display_blob
        ) VALUES (?, ?, ?, ?, ?);
        """,
        (
            int(capture_id),
            max(0, frame_count),
            FRAMETIME_SERIES_ENCODING,
            sqlite3.Binary(pres_blob) if pres_blob is not None else None,
            sqlite3.Binary(disp_blob) if disp_blob is not None else None,
        ),
    )
    return True


def _p999_from_blob(blob: bytes | None, encoding: str | None) -> float | None:
    if not blob:
        return None
    arr = decode_float32_series(blob, str(encoding or FRAMETIME_SERIES_ENCODING))
    if arr.size == 0:
        return None
    valid = arr[np.isfinite(arr) & (arr > 0.0) & (arr < 10_000.0)]
    if valid.size == 0:
        return None
    p999 = float(np.percentile(valid, 99.9))
    return p999 if (math.isfinite(p999) and p999 > 0.0) else None


def hydrate_cases_p01_low_fps(cases: Sequence[dict[str, Any]]) -> bool:
    """Lazily compute and backfill 0.1% Low FPS (P99.9 frametime) for cases missing summary P99.9.

    Intended to be called from worker threads (e.g. Chart Studio inside ``run.io_bound``),
    never from hot-path listing queries. Backfills ``p999_ms_between_display_change`` and
    ``p999_ms_between_presents`` onto ``sat_pm_frametime`` / ``sat_cfx_frametime`` once so
    subsequent hot-path loads have ``p01_low_fps`` immediately with zero BLOB decoding.
    """
    missing_cases: dict[int, dict[str, Any]] = {}
    for tc in cases:
        if not isinstance(tc, dict):
            continue
        if (
            tc.get("p01_low_fps") is not None
            or tc.get("p999_disp_ms") is not None
            or tc.get("p999_ft_ms") is not None
            or tc.get("p999_present_ms") is not None
        ):
            continue
        cid = tc.get("id")
        if cid is None:
            continue
        try:
            missing_cases[int(cid)] = tc
        except (TypeError, ValueError):
            continue
    if not missing_cases:
        return False

    case_ids = sorted(missing_cases.keys())
    updated_any = False
    with get_connection() as conn:
        pm_cols = set(table_columns(conn, "sat_pm_frametime"))
        cfx_cols = set(table_columns(conn, "sat_cfx_frametime"))
        has_pm_p999 = "p999_ms_between_display_change" in pm_cols
        has_cfx_p999 = "p999_ms_between_display_change" in cfx_cols
        pm_sel = (
            "pm.p999_ms_between_display_change AS pm_p999_disp, pm.p999_ms_between_presents AS pm_p999_pres"
            if has_pm_p999
            else "NULL AS pm_p999_disp, NULL AS pm_p999_pres"
        )
        cfx_sel = (
            "cfx.p999_ms_between_display_change AS cfx_p999_disp, cfx.p999_ms_between_presents AS cfx_p999_pres"
            if has_cfx_p999
            else "NULL AS cfx_p999_disp, NULL AS cfx_p999_pres"
        )

        ph = ", ".join("?" for _ in case_ids)
        rows = conn.execute(
            f"""
            SELECT
                tr.test_case_id,
                tr.id AS test_run_id,
                hc.id AS capture_id,
                hc.source_system,
                s.encoding,
                s.presents_blob,
                s.display_blob,
                {pm_sel},
                {cfx_sel}
            FROM test_run tr
            JOIN lnk_run_capture lrc ON lrc.test_run_id = tr.id
            JOIN hub_capture hc ON hc.id = lrc.capture_id
            LEFT JOIN sat_frametime_series s ON s.capture_id = hc.id
            LEFT JOIN sat_pm_frametime pm ON pm.capture_id = hc.id AND hc.source_system = 'PRESENTMON'
            LEFT JOIN sat_cfx_frametime cfx ON cfx.capture_id = hc.id AND hc.source_system = 'CAPFRAMEX'
            WHERE tr.test_case_id IN ({ph})
              AND hc.source_system IN ('PRESENTMON', 'CAPFRAMEX')
            ORDER BY tr.test_case_id ASC, tr.id ASC,
                     CASE WHEN hc.source_system = 'PRESENTMON' THEN 0 ELSE 1 END ASC,
                     hc.id DESC;
            """,
            case_ids,
        ).fetchall()

        per_case_disp: dict[int, list[float]] = defaultdict(list)
        per_case_pres: dict[int, list[float]] = defaultdict(list)
        seen_runs: set[int] = set()
        pm_backfills: list[tuple[float | None, float | None, int]] = []
        cfx_backfills: list[tuple[float | None, float | None, int]] = []

        for r in rows:
            rid = int(r["test_run_id"])
            if rid in seen_runs:
                continue
            src = str(r["source_system"] or "").upper()
            cap_id = int(r["capture_id"])
            p999_disp = r["pm_p999_disp"] if src == "PRESENTMON" else r["cfx_p999_disp"]
            p999_pres = r["pm_p999_pres"] if src == "PRESENTMON" else r["cfx_p999_pres"]

            computed = False
            if p999_disp is None and r["display_blob"]:
                p999_disp = _p999_from_blob(r["display_blob"], r["encoding"])
                computed = computed or (p999_disp is not None)
            if p999_pres is None and r["presents_blob"]:
                p999_pres = _p999_from_blob(r["presents_blob"], r["encoding"])
                computed = computed or (p999_pres is not None)

            if p999_disp is None and p999_pres is None:
                continue
            seen_runs.add(rid)
            cid = int(r["test_case_id"])
            if p999_disp is not None and float(p999_disp) > 0:
                per_case_disp[cid].append(float(p999_disp))
            if p999_pres is not None and float(p999_pres) > 0:
                per_case_pres[cid].append(float(p999_pres))
            if computed:
                if src == "PRESENTMON" and has_pm_p999:
                    pm_backfills.append((p999_pres, p999_disp, cap_id))
                elif src == "CAPFRAMEX" and has_cfx_p999:
                    cfx_backfills.append((p999_pres, p999_disp, cap_id))

        if pm_backfills:
            conn.executemany(
                """
                UPDATE sat_pm_frametime
                SET p999_ms_between_presents = COALESCE(p999_ms_between_presents, ?),
                    p999_ms_between_display_change = COALESCE(p999_ms_between_display_change, ?)
                WHERE capture_id = ?;
                """,
                pm_backfills,
            )
        if cfx_backfills:
            conn.executemany(
                """
                UPDATE sat_cfx_frametime
                SET p999_ms_between_presents = COALESCE(p999_ms_between_presents, ?),
                    p999_ms_between_display_change = COALESCE(p999_ms_between_display_change, ?)
                WHERE capture_id = ?;
                """,
                cfx_backfills,
            )

        for cid, tc in missing_cases.items():
            d_vals = per_case_disp.get(cid) or []
            p_vals = per_case_pres.get(cid) or []
            p999_disp_case = (sum(d_vals) / len(d_vals)) if d_vals else None
            p999_pres_case = (sum(p_vals) / len(p_vals)) if p_vals else None
            eff_p999 = p999_disp_case if p999_disp_case is not None else p999_pres_case
            if eff_p999 is not None and eff_p999 > 0.0:
                tc["p999_disp_ms"] = p999_disp_case
                tc["p999_present_ms"] = p999_pres_case
                tc["p999_ft_ms"] = eff_p999
                tc["p01_low_fps"] = 1000.0 / eff_p999
                updated_any = True

    return updated_any


def _load_framerate_series_for_runs(
    conn: sqlite3.Connection,
    run_ids: Sequence[int],
    ft_by_run: dict[int, dict[str, Any]],
    *,
    framerate_source: str = "display",
    min_window_s: float = 0.05,
) -> tuple[
    dict[int, list[dict[str, Any]]],
    dict[int, dict[str, Any]],
    set[str],
    dict[int, np.ndarray],
    dict[int, dict[str, Any]],
]:
    """Load true per-frame FPS series from ``sat_frametime_series`` (preferred) or fall back to
    50 ms anti-aliased ``Δframe_idx / Δtime_in_seconds`` from ``sat_pm_latency`` for legacy captures.

    ``framerate_source`` selects ``'display'`` (MsBetweenDisplayChange) or ``'present'`` (MsBetweenPresents)
    for the primary series while ``dual_ft_by_run`` always returns both Display and Present arrays/stats
    when available so charts can overlay both on a single timeline.
    """
    src_mode = "present" if str(framerate_source or "").strip().lower() == "present" else "display"
    uniq_runs = sorted({int(r) for r in run_ids if r is not None})
    if not uniq_runs:
        return {}, {}, set(), {}, {}

    # 1. Preferred path: full per-frame compressed BLOBs from sat_frametime_series (PM > CFX priority)
    series_by_run: dict[int, dict[str, Any]] = {}
    avail_sources: set[str] = set()
    for i in range(0, len(uniq_runs), 500):
        chunk = uniq_runs[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for row in conn.execute(
            f"""
            SELECT lrc.test_run_id, hc.source_system, s.frame_count, s.encoding, s.presents_blob, s.display_blob
            FROM lnk_run_capture lrc
            JOIN hub_capture hc ON hc.id = lrc.capture_id
            JOIN sat_frametime_series s ON s.capture_id = lrc.capture_id
            WHERE lrc.test_run_id IN ({ph})
            ORDER BY CASE WHEN hc.source_system = 'PRESENTMON' THEN 0 ELSE 1 END ASC, s.capture_id DESC;
            """,
            chunk,
        ):
            rid = int(row["test_run_id"])
            if rid not in series_by_run:
                d_row = dict(row)
                series_by_run[rid] = d_row
                if d_row.get("display_blob"):
                    avail_sources.add("display")
                if d_row.get("presents_blob"):
                    avail_sources.add("present")

    # 2. Legacy fallback: read timestamps from sat_pm_frame_series ONLY for runs lacking sat_frametime_series
    fallback_rids = [rid for rid in uniq_runs if rid not in series_by_run]
    rows_by_run: dict[int, list[tuple[int, float]]] = defaultdict(list)
    if fallback_rids:
        fb_run_caps: list[tuple[int, int]] = []
        for i in range(0, len(fallback_rids), 500):
            chunk = fallback_rids[i : i + 500]
            ph = ", ".join("?" for _ in chunk)
            for row in conn.execute(
                f"""
                SELECT lrc.test_run_id, lrc.capture_id
                FROM lnk_run_capture lrc
                JOIN hub_capture hc ON hc.id = lrc.capture_id
                WHERE lrc.test_run_id IN ({ph}) AND hc.source_system = 'PRESENTMON'
                ORDER BY lrc.test_run_id ASC, lrc.capture_id ASC;
                """,
                chunk,
            ):
                fb_run_caps.append((int(row["test_run_id"]), int(row["capture_id"])))
        if fb_run_caps:
            fb_series = read_pm_frame_series_bulk(
                conn,
                [cid for _, cid in fb_run_caps],
                columns=("frame_idx", "time_in_seconds", "is_excluded"),
            )
            for rid, cid in fb_run_caps:
                s_cols = fb_series.get(cid)
                if not s_cols or "frame_idx" not in s_cols or "time_in_seconds" not in s_cols:
                    continue
                fi_arr = s_cols["frame_idx"]
                ts_arr = s_cols["time_in_seconds"].astype(np.float64, copy=False)
                ex_arr = s_cols.get("is_excluded")
                keep = ((ex_arr == 0) if ex_arr is not None else np.ones(ts_arr.shape[0], dtype=bool)) & np.isfinite(ts_arr)
                if np.any(keep):
                    for fi_v, ts_v in zip(fi_arr[keep].tolist(), ts_arr[keep].tolist()):
                        rows_by_run[rid].append((int(fi_v), float(ts_v)))
            for rid in rows_by_run:
                rows_by_run[rid].sort(key=lambda pair: pair[0])

    samples_by_run: dict[int, list[dict[str, Any]]] = {}
    stats_by_run: dict[int, dict[str, Any]] = {}
    ft_arrays_by_run: dict[int, np.ndarray] = {}
    dual_ft_by_run: dict[int, dict[str, Any]] = {}

    def _build_source_series_stats(
        raw_arr: np.ndarray,
        src_name: str,
        fallback_ms: float | None,
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        if raw_arr.size == 0:
            return np.empty(0, dtype=np.float64), None
        valid_ms = raw_arr[np.isfinite(raw_arr) & (raw_arr > 0.0) & (raw_arr < 10_000.0)]
        if valid_ms.size == 0:
            return np.empty(0, dtype=np.float64), None
        all_fps = np.clip(1000.0 / valid_ms, 0.1, 2000.0)
        metric_id = "pm_fps_present" if src_name == "present" else "pm_fps_display"
        fb_fps = (1000.0 / float(fallback_ms)) if (fallback_ms is not None and float(fallback_ms) > 0.0) else None
        exact_avg_fps = compute_metric_from_frametimes(valid_ms, metric_id)
        if exact_avg_fps is None or not np.isfinite(exact_avg_fps):
            exact_avg_fps = fb_fps
        st_out = _compute_fps_stats(
            all_fps.tolist(),
            summary_avg_fps=exact_avg_fps or fb_fps,
            frametimes_ms=valid_ms,
        )
        st_out["is_full_frame"] = True
        st_out["source"] = src_name
        return valid_ms, st_out

    for rid in uniq_runs:
        ft = ft_by_run.get(rid)
        ms_ref = None
        disp_ms_ref = ft.get("avg_ms_between_display_change") if ft else None
        pres_ms_ref = ft.get("avg_ms_between_presents") if ft else None
        if ft:
            if disp_ms_ref:
                avail_sources.add("display")
            if pres_ms_ref:
                avail_sources.add("present")
            if src_mode == "present":
                ms_ref = pres_ms_ref or disp_ms_ref
            else:
                ms_ref = disp_ms_ref or pres_ms_ref
        summary_avg_fps = (1000.0 / float(ms_ref)) if (ms_ref is not None and float(ms_ref) > 0.0) else None

        s_rec = series_by_run.get(rid)
        if s_rec is not None:
            enc = str(s_rec.get("encoding") or FRAMETIME_SERIES_ENCODING)
            disp_arr = decode_float32_series(s_rec.get("display_blob"), enc)
            pres_arr = decode_float32_series(s_rec.get("presents_blob"), enc)
            disp_valid, disp_st = _build_source_series_stats(disp_arr, "display", disp_ms_ref)
            pres_valid, pres_st = _build_source_series_stats(pres_arr, "present", pres_ms_ref)
            dual_ft_by_run[rid] = {
                "display_array": disp_valid if disp_valid.size > 0 else None,
                "display_stats": disp_st,
                "present_array": pres_valid if pres_valid.size > 0 else None,
                "present_stats": pres_st,
            }
            if src_mode == "present":
                valid_ms = pres_valid if pres_valid.size > 0 else disp_valid
                chosen_st = pres_st if pres_valid.size > 0 else disp_st
            else:
                valid_ms = disp_valid if disp_valid.size > 0 else pres_valid
                chosen_st = disp_st if disp_valid.size > 0 else pres_st
            if valid_ms.size > 0 and chosen_st is not None:
                samples_by_run[rid] = build_per_frame_fps_samples(valid_ms, max_points=2000)
                ft_arrays_by_run[rid] = valid_ms
                stats_by_run[rid] = dict(chosen_st)
                continue

        pts = rows_by_run.get(rid, [])
        derived: list[dict[str, Any]] = []
        if len(pts) >= 2:
            t_start = pts[0][1]
            idx = 0
            n_pts = len(pts)
            while idx < n_pts - 1:
                f0, t0 = pts[idx]
                j = idx + 1
                while j < n_pts - 1 and (pts[j][1] - t0) < min_window_s:
                    j += 1
                f1, t1 = pts[j]
                df = f1 - f0
                dt = t1 - t0
                if df > 0 and 0.005 <= dt <= 5.0:
                    fps_v = float(df) / float(dt)
                    if 1.0 <= fps_v <= 2000.0:
                        derived.append(
                            {
                                "sample_index": int(f1),
                                "timestamp_s": round(max(0.0, t1 - t_start), 3),
                                "fps": round(fps_v, 2),
                                "frametime_ms": round(1000.0 / fps_v, 3),
                            }
                        )
                idx = j
        samples_by_run[rid] = derived
        if derived:
            derived_ft = np.asarray([float(p["frametime_ms"]) for p in derived], dtype=np.float64)
            ft_arrays_by_run[rid] = derived_ft
            st = _compute_fps_stats(
                [p["fps"] for p in derived],
                summary_avg_fps=summary_avg_fps,
                frametimes_ms=derived_ft,
            )
            st["is_full_frame"] = False
            st["source"] = src_mode
            stats_by_run[rid] = st
        elif summary_avg_fps is not None and ms_ref is not None and float(ms_ref) > 0.0:
            ft_arrays_by_run[rid] = np.asarray([float(ms_ref)], dtype=np.float64)
            st = _compute_fps_stats([], summary_avg_fps=summary_avg_fps)
            p99_col = "p99_ms_between_presents" if src_mode == "present" else "p99_ms_between_display_change"
            p99_fb = ft.get(p99_col) if ft else None
            if p99_fb is None and ft:
                p99_fb = ft.get("p99_ms_between_display_change") or ft.get("p99_ms_between_presents")
            if p99_fb is not None and float(p99_fb) > 0.0:
                st["p99_ft_ms"] = round(float(p99_fb), 3)
                st["p1_low_fps"] = round(1000.0 / float(p99_fb), 2)
            st["is_full_frame"] = False
            st["source"] = src_mode
            stats_by_run[rid] = st
        else:
            ft_arrays_by_run[rid] = np.empty(0, dtype=np.float64)
            st = _compute_fps_stats([])
            st["is_full_frame"] = False
            st["source"] = src_mode
            stats_by_run[rid] = st
    return samples_by_run, stats_by_run, avail_sources, ft_arrays_by_run, dual_ft_by_run


def list_test_runs(
    test_case_id: int,
    *,
    target_moe_ms: float | None = None,
    framerate_source: str = "display",
    active_metric_id: str | None = None,
    ci_target: float | None = None,
    ci_target_mode: str | None = None,
    ci_target_pct: float | None = None,
    ci_target_abs: float | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    with get_connection() as conn:
        tc_row = conn.execute(
            """
            SELECT tc.*,
                   p.target_ci_moe_ms AS project_target_ci_moe_ms,
                   p.ci_target_mode AS project_ci_target_mode,
                   p.ci_target_pct AS project_ci_target_pct,
                   a.title AS app_title,
                   a.executable_name AS app_executable,
                   ap.name AS app_preset_name,
                   ap.settings_json AS app_settings_json,
                   sp.gpu_ref_clock_mhz,
                   sp.gpu_idle_power_w,
                   sp.gpu_tdp_w
            FROM test_case tc
            JOIN project p ON p.id = tc.project_id
            JOIN application a ON a.id = tc.application_id
            LEFT JOIN application_presets ap ON ap.id = tc.application_preset_id
            LEFT JOIN system_profile sp ON sp.id = tc.system_profile_id
            WHERE tc.id = ?;
            """,
            (test_case_id,),
        ).fetchone()
        tc_dict = dict(tc_row) if tc_row else None
        raw_proj_ci = tc_dict.get("project_target_ci_moe_ms") if tc_dict else None
        proj_abs = (
            max(0.1, float(raw_proj_ci))
            if raw_proj_ci is not None and float(raw_proj_ci) > 0
            else DEFAULT_TARGET_MOE_MS
        )
        proj_mode = normalize_ci_target_mode(tc_dict.get("project_ci_target_mode") if tc_dict else None)
        raw_proj_pct = tc_dict.get("project_ci_target_pct") if tc_dict else None
        proj_pct = (
            max(0.1, float(raw_proj_pct))
            if raw_proj_pct is not None and float(raw_proj_pct) > 0
            else DEFAULT_CI_TARGET_PCT
        )
        resolved_target_moe_ms = max(0.1, float(target_moe_ms)) if target_moe_ms is not None else proj_abs
        fb_max_clock: float | None = None
        fb_max_power: float | None = None
        if tc_dict:
            stacks = _load_tech_stacks_for_cases(conn, [test_case_id])
            _attach_stack_summary(tc_dict, stacks.get(test_case_id, []))
            if tc_dict.get("gpu_ref_clock_mhz") is None or tc_dict.get("gpu_tdp_w") is None:
                proj_run_ids = [
                    int(r[0])
                    for r in conn.execute(
                        """
                        SELECT tr2.id
                        FROM test_case tc2
                        JOIN test_run tr2 ON tr2.test_case_id = tc2.id
                        WHERE tc2.project_id = ?
                          AND (tc2.system_profile_id IS ? OR ? IS NULL);
                        """,
                        (tc_dict["project_id"], tc_dict.get("system_profile_id"), tc_dict.get("system_profile_id")),
                    ).fetchall()
                ]
                fb_hw_by_run, _, _, _ = _load_hw_and_ft_for_runs(conn, proj_run_ids)
                for hw_d in fb_hw_by_run.values():
                    clk = hw_d.get("avg_gpu_clock_mhz")
                    if clk is not None and float(clk) > 0.0:
                        fc = float(clk)
                        fb_max_clock = fc if fb_max_clock is None else max(fb_max_clock, fc)
                    pwr = hw_d.get("avg_gpu_power_w")
                    if pwr is not None and float(pwr) > 0.0:
                        fp = float(pwr)
                        fb_max_power = fp if fb_max_power is None else max(fb_max_power, fp)

        has_run_author = schema_has_author_provenance(conn, "test_run")
        run_rows = conn.execute(
            """
            SELECT tr.*, ha.display_name AS author_name
            FROM test_run tr
            LEFT JOIN hub_author ha ON ha.author_id = tr.author_id
            WHERE tr.test_case_id = ?
            ORDER BY tr.id ASC;
            """
            if has_run_author
            else """
            SELECT tr.*, NULL AS author_name
            FROM test_run tr
            WHERE tr.test_case_id = ?
            ORDER BY tr.id ASC;
            """,
            (test_case_id,),
        ).fetchall()
        run_ids = [int(rr["id"]) for rr in run_rows]

        # Batch-load linked captures + satellites for all runs in this case
        caps_by_run: dict[int, list[dict[str, Any]]] = defaultdict(list)
        all_cap_pairs: set[tuple[int, str]] = set()
        for c in conn.execute(
            """
            SELECT lrc.test_run_id, hc.*,
                   (SELECT COUNT(*) FROM lnk_run_capture l2 WHERE l2.capture_id = hc.id) AS ref_count
            FROM lnk_run_capture lrc
            JOIN hub_capture hc ON hc.id = lrc.capture_id
            JOIN test_run tr ON tr.id = lrc.test_run_id
            WHERE tr.test_case_id = ?
            ORDER BY lrc.test_run_id ASC, hc.source_system ASC;
            """,
            (test_case_id,),
        ):
            cd = dict(c)
            caps_by_run[int(c["test_run_id"])].append(cd)
            all_cap_pairs.add((int(cd["id"]), str(cd["source_system"]).upper()))

        # OSLTT detailed shots (for click/proc/disp breakdown in inspector)
        osltt_shots_by_run: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for s in conn.execute(
            """
            SELECT lrc.test_run_id, s.*
            FROM lnk_run_capture lrc
            JOIN test_run tr ON tr.id = lrc.test_run_id
            JOIN sat_osltt_latency s ON s.capture_id = lrc.capture_id
            WHERE tr.test_case_id = ?
            ORDER BY lrc.test_run_id ASC, s.shot_number ASC, s.id ASC;
            """,
            (test_case_id,),
        ):
            row_d = dict(s)
            row_d["sample_row_id"] = row_d["id"]
            row_d["sample_index"] = row_d["shot_number"]
            row_d["latency_ms"] = row_d["total_system_input_lag_ms"]
            row_d["source_system"] = "OSLTT"
            osltt_shots_by_run[int(s["test_run_id"])].append(row_d)

        # Cached exact per-capture latency arrays & precomputed PC stats (zero full-view scan!)
        cap_cache = _ensure_captures_cached(conn, all_cap_pairs)
        stimulus = tc_dict["input_stimulus"] if tc_dict else "CLICK"

        metrics_by_run_valid: dict[int, dict[str, list[float]]] = {}
        precomputed_pc_stats: dict[int, dict[str, dict[str, Any]]] = {}
        for rid in run_ids:
            per_metric: dict[str, list[float]] = defaultdict(list)
            metric_cap_counts: dict[str, int] = defaultdict(int)
            single_cap_pc: dict[str, dict[str, Any]] = {}
            for cap in caps_by_run.get(rid, []):
                entry = cap_cache.get((int(cap["id"]), str(cap["source_system"]).upper()))
                if not entry:
                    continue
                for m_key, vals in entry["metrics"].items():
                    if vals:
                        per_metric[m_key].extend(vals)
                        metric_cap_counts[m_key] += 1
                for pc_k, st_d in entry.get("pc_stats", {}).items():
                    single_cap_pc[pc_k] = st_d
            metrics_by_run_valid[rid] = dict(per_metric)
            precomputed_pc_stats[rid] = {
                k: v for k, v in single_cap_pc.items() if metric_cap_counts.get(k, 0) == 1
            }

        # Determine canonical case-level primary metric first so HW (OSLTT_TOTAL) and SW-only runs never mix
        case_agg = aggregate_case_run_metrics(metrics_by_run_valid, stimulus)
        case_primary_metric = case_agg["case_primary_metric"]

        # Only fetch per-frame SW measurement rows for runs whose primary metric is SW (not OSLTT_TOTAL)
        sw_targets: list[tuple[int, str]] = []
        run_primary_metric_map: dict[int, str | None] = {}
        for rid in run_ids:
            run_agg_entry = case_agg["runs"].get(rid, {})
            avail_keys = set(metrics_by_run_valid.get(rid, {}).keys())
            pm = run_agg_entry.get("metric_source") or _pick_metric_series(avail_keys, stimulus)
            if pm is None and osltt_shots_by_run.get(rid):
                pm = "OSLTT_TOTAL"
            elif pm is None:
                # Fallback for all-excluded SW runs so Level 3 still lists excluded frames across any PM metric
                cap_srcs = {str(c["source_system"]).upper() for c in caps_by_run.get(rid, [])}
                if "PRESENTMON" in cap_srcs:
                    pm_cap_ids = [
                        int(c["id"])
                        for c in caps_by_run.get(rid, [])
                        if str(c["source_system"]).upper() == "PRESENTMON"
                    ]
                    pm_series = read_pm_frame_series_bulk(
                        conn,
                        pm_cap_ids,
                        columns=(
                            "pc_latency_ms",
                            "click_to_photon_ms",
                            "all_input_to_photon_ms",
                            "instrumented_latency_ms",
                        ),
                    )
                    present_pm: set[str] = set()
                    for s_cols in pm_series.values():
                        for col_n, m_k in (
                            ("pc_latency_ms", "PM_PC_LATENCY"),
                            ("click_to_photon_ms", "PM_CLICK_TO_PHOTON"),
                            ("all_input_to_photon_ms", "PM_ALL_INPUT_TO_PHOTON"),
                            ("instrumented_latency_ms", "PM_INSTRUMENTED"),
                        ):
                            arr = s_cols.get(col_n)
                            if arr is not None and np.any(np.isfinite(arr)):
                                present_pm.add(m_k)
                    pm = _pick_metric_series(present_pm, stimulus) or "PM_PC_LATENCY"
                elif "CAPFRAMEX" in cap_srcs:
                    pm = "CFX_PC_LATENCY"
            run_primary_metric_map[rid] = pm
            if pm and pm != "OSLTT_TOTAL":
                sw_targets.append((rid, pm))

        sw_measurements_by_run = _load_sw_measurements_for_runs(conn, sw_targets)

        # Direct indexed HW telemetry & Frame Time fetch (no vw_run_hw_telemetry_coalesced / vw_run_frame_time scan)
        hw_by_run, _hw_src_by_run, ft_by_run, pm_ft_by_run = _load_hw_and_ft_for_runs(conn, run_ids)
        fps_samples_by_run, fps_stats_by_run, fps_sources_avail, ft_arrays_by_run, dual_ft_by_run = (
            _load_framerate_series_for_runs(
                conn, run_ids, ft_by_run, framerate_source=framerate_source
            )
        )
        sc_meta_by_run = _load_sc_meta_for_runs(conn, run_ids)
        run_env_by_run = _load_run_environments_for_runs(conn, run_ids)
        pso_cap_ids_runs = [
            int(p_ft["capture_id"])
            for p_ft in pm_ft_by_run.values()
            if p_ft.get("capture_id") is not None and int(p_ft.get("pso_compile_count") or 0) > 0
        ]
        pso_events_by_cap = (
            load_pm_pso_series_bulk(conn, pso_cap_ids_runs) if pso_cap_ids_runs else {}
        )
        pso_pm_series_by_cap = (
            read_pm_frame_series_bulk(
                conn,
                list(pso_events_by_cap.keys()),
                columns=(
                    "frame_idx",
                    "time_in_seconds",
                    "ms_between_display_change",
                    "ms_between_presents",
                ),
            )
            if pso_events_by_cap
            else {}
        )
        hw_snap_hashes = [
            str(rr["hw_snapshot_hash"]).strip()
            for rr in run_rows
            if "hw_snapshot_hash" in rr.keys() and rr["hw_snapshot_hash"]
        ]
        hw_snaps_by_hash = get_hardware_snapshots_bulk(conn, hw_snap_hashes) if hw_snap_hashes else {}
        session_warnings = (
            _get_project_session_warnings_conn(conn, int(tc_dict["project_id"]))
            if tc_dict
            else {"by_run": {}, "by_case": {}, "same_case_count": 0, "cross_case_count": 0}
        )

        matching_sources = _find_matching_cases_with_runs(conn, tc_dict) if tc_dict else []

    runs: list[dict[str, Any]] = []
    agg_runs: list[dict[str, Any]] = []
    agg_patterns: list[PatternResult] = []
    all_valid_totals: list[float] = []
    run_medians: list[tuple[int, float]] = []

    for rr in run_rows:
        run = dict(rr)
        rid = int(run["id"])
        caps = caps_by_run.get(rid, [])
        run["captures"] = caps
        sources_present = {c["source_system"] for c in caps}
        run["has_osltt"] = "OSLTT" in sources_present
        run["has_presentmon"] = "PRESENTMON" in sources_present
        run["has_capframex"] = "CAPFRAMEX" in sources_present
        run["file_name"] = ", ".join(c["file_name"] for c in caps) if caps else ""
        run["is_shared"] = any(int(c.get("ref_count") or 1) > 1 for c in caps)
        run["session_warning"] = session_warnings["by_run"].get(rid)
        run["game_start_time_str"] = (
            format_start_time_local(run.get("game_start_time_ms"))
            if run.get("game_start_time_ms") is not None
            else None
        )
        run["scaler_start_time_str"] = (
            format_start_time_local(run.get("scaler_start_time_ms"))
            if run.get("scaler_start_time_ms") is not None
            else None
        )

        run_valid_map = metrics_by_run_valid.get(rid, {})
        run_agg_entry = case_agg["runs"].get(rid, {})
        primary_metric = run_primary_metric_map.get(rid)
        included_in_agg = bool(run_agg_entry.get("included_in_aggregate", False))
        pc_metric = _pick_metric_series(set(run_valid_map.keys()), stimulus, stage_filter="PC_LATENCY")

        if primary_metric == "OSLTT_TOTAL":
            measurements = osltt_shots_by_run.get(rid, [])
            is_hw = True
        elif primary_metric:
            measurements = sw_measurements_by_run.get(rid, [])
            is_hw = False
        else:
            measurements = []
            is_hw = False

        valid_totals = [
            float(m["latency_ms"]) for m in measurements if not m.get("is_excluded")
        ]
        if included_in_agg:
            all_valid_totals.extend(valid_totals)

        run["measurements"] = measurements
        run["stats"] = compute_latency_stats(valid_totals)
        run["included_in_aggregate"] = included_in_agg
        if is_hw:
            o_shots = osltt_shots_by_run.get(rid, [])
            run["has_waveforms"] = any(
                m.get("t_centroid_ms") is not None
                or m.get("t50_ms") is not None
                or m.get("contrast_adc") is not None
                or bool(m.get("waveform_flags"))
                for m in o_shots
            )
            cent_valid = [
                float(m["t_centroid_ms"])
                for m in o_shots
                if not m.get("is_excluded") and m.get("t_centroid_ms") is not None
            ]
            t50_valid = [
                float(m["t50_ms"])
                for m in o_shots
                if not m.get("is_excluded") and m.get("t50_ms") is not None
            ]
            step_valid = [
                int(m["interp_step_count"])
                for m in o_shots
                if not m.get("is_excluded") and m.get("interp_step_count") is not None
            ]
            run["centroid_stats"] = compute_latency_stats(cent_valid) if cent_valid else None
            run["t50_stats"] = compute_latency_stats(t50_valid) if t50_valid else None
            run["avg_interp_steps"] = round(float(np.mean(step_valid)), 2) if step_valid else None
            run["waveform_flag_count"] = sum(
                1 for m in o_shots if not m.get("is_excluded") and bool(m.get("waveform_flags"))
            )
        else:
            run["has_waveforms"] = False
            run["centroid_stats"] = None
            run["t50_stats"] = None
            run["avg_interp_steps"] = None
            run["waveform_flag_count"] = 0
        run_pat = classify_run_pattern(valid_totals)
        run["pattern"] = run_pat.to_dict()
        run["latency_source"] = (
            {**_METRIC_META[primary_metric], "source_metric": primary_metric}
            if primary_metric in _METRIC_META
            else None
        )

        # Secondary software PC Latency & derived Peripheral + Display Overhead when both exist
        if pc_metric:
            cached_pc = precomputed_pc_stats.get(rid, {}).get(pc_metric)
            if cached_pc is not None:
                run["pc_latency_stats"] = dict(cached_pc)
            else:
                pc_vals = run_valid_map.get(pc_metric, [])
                run["pc_latency_stats"] = compute_latency_stats(pc_vals) if pc_vals else None
        else:
            run["pc_latency_stats"] = None
        run["pc_latency_source"] = _METRIC_META[pc_metric]["label"] if pc_metric in _METRIC_META else None

        if (
            is_hw
            and run["stats"]["median"] is not None
            and run["pc_latency_stats"]
            and run["pc_latency_stats"]["median"] is not None
        ):
            run["peripheral_display_overhead_ms"] = (
                float(run["stats"]["median"]) - float(run["pc_latency_stats"]["median"])
            )
        else:
            run["peripheral_display_overhead_ms"] = None

        if included_in_agg and run["stats"]["median"] is not None:
            run_medians.append((rid, float(run["stats"]["median"])))

        hw_row = hw_by_run.get(rid)
        run["hw_telemetry"] = hw_row
        raw_clk = hw_row.get("avg_gpu_clock_mhz") if hw_row else None
        run["gpu_clock_mhz"] = float(raw_clk) if (raw_clk is not None and float(raw_clk) > 0.0) else None
        run["frame_time"] = ft_by_run.get(rid)
        run["pm_frametime"] = pm_ft_by_run.get(rid)
        run["framerate_samples"] = fps_samples_by_run.get(rid, [])
        run["framerate_stats"] = fps_stats_by_run.get(rid, _compute_fps_stats([]))
        raw_ft_arr = ft_arrays_by_run.get(rid)
        run["frametime_array"] = raw_ft_arr if (raw_ft_arr is not None and raw_ft_arr.size > 0) else None
        run["frametime_elapsed_s"] = (
            cumulative_seconds(raw_ft_arr) if (raw_ft_arr is not None and raw_ft_arr.size > 0) else None
        )
        dual_ft = dual_ft_by_run.get(rid) or {}
        d_arr = dual_ft.get("display_array")
        p_arr = dual_ft.get("present_array")
        run["display_frametime_array"] = d_arr if (d_arr is not None and d_arr.size > 0) else None
        run["display_frametime_elapsed_s"] = (
            cumulative_seconds(d_arr) if (d_arr is not None and d_arr.size > 0) else None
        )
        run["display_framerate_stats"] = dual_ft.get("display_stats")
        run["present_frametime_array"] = p_arr if (p_arr is not None and p_arr.size > 0) else None
        run["present_frametime_elapsed_s"] = (
            cumulative_seconds(p_arr) if (p_arr is not None and p_arr.size > 0) else None
        )
        run["present_framerate_stats"] = dual_ft.get("present_stats")

        # Dynamic P95-anchored Display Frametime spike detection (Frame-Gen-proof; zero re-import needed)
        ft_spike_src = (
            d_arr
            if (d_arr is not None and d_arr.size >= 10)
            else (raw_ft_arr if (raw_ft_arr is not None and raw_ft_arr.size >= 10) else None)
        )
        run_ft_spikes = detect_frametime_spikes(ft_spike_src) if ft_spike_src is not None else None
        run["frametime_spikes"] = run_ft_spikes
        if (not is_hw) and run.get("has_presentmon") and run_ft_spikes is not None:
            sp_cnt = int(run_ft_spikes.get("spike_count") or 0)
            sp_thresh = run_ft_spikes.get("threshold_ms")
            sp_med = run_ft_spikes.get("med_ms")
            sp_p95 = run_ft_spikes.get("p95_ms")
            sp_max = run_ft_spikes.get("max_spike_ms")
            if sp_cnt > 0 and sp_thresh is not None and sp_med is not None and sp_p95 is not None:
                run_pat = PatternResult(
                    code="spikes",
                    label="Spikes / Stutter",
                    severity="warn",
                    short_metric=f"{sp_cnt} spike{'s' if sp_cnt != 1 else ''}",
                    tooltip=(
                        f"Display FT Spikes: {sp_cnt} frame{'s' if sp_cnt != 1 else ''} "
                        f"\u2265 {float(sp_thresh):.1f} ms (P95-anchored threshold; "
                        f"med {float(sp_med):.1f} ms, P95 {float(sp_p95):.1f} ms"
                        + (f", peak {float(sp_max):.1f} ms" if sp_max is not None else "")
                        + ")."
                    ),
                    details={
                        "spike_count": sp_cnt,
                        "spike_indices": list(run_ft_spikes.get("spike_indices") or ()),
                        "threshold_ms": float(sp_thresh),
                        "med_ms": float(sp_med),
                        "p95_ms": float(sp_p95),
                        "max_spike_ms": float(sp_max) if sp_max is not None else None,
                    },
                )
                run["pattern"] = run_pat.to_dict()
            elif sp_cnt == 0 and run_pat.code == "spikes":
                run_pat = PatternResult(
                    code="stable",
                    label="Stable",
                    severity="ok",
                    short_metric="",
                    tooltip=(
                        f"Stable Display Frametime (P95-anchored threshold {float(sp_thresh):.1f} ms; "
                        f"med {float(sp_med):.1f} ms, P95 {float(sp_p95):.1f} ms, 0 spikes)."
                        if (sp_thresh is not None and sp_med is not None and sp_p95 is not None)
                        else "Stable Display Frametime (0 spikes above P95-anchored threshold)."
                    ),
                    details={
                        "spike_count": 0,
                        "threshold_ms": float(sp_thresh) if sp_thresh is not None else None,
                        "med_ms": float(sp_med) if sp_med is not None else None,
                        "p95_ms": float(sp_p95) if sp_p95 is not None else None,
                    },
                )
                run["pattern"] = run_pat.to_dict()

        run["sc_telemetry"] = sc_meta_by_run.get(rid)
        run["run_environment"] = run_env_by_run.get(rid)
        hw_h = str(run.get("hw_snapshot_hash") or "").strip()
        run["hardware_snapshot"] = hw_snaps_by_hash.get(hw_h) if hw_h else None
        r_pm_d = run["pm_frametime"] or {}
        run_pso_analysis: dict[str, Any] | None = None
        if r_pm_d and r_pm_d.get("pso_compile_count") is not None and int(r_pm_d.get("pso_compile_count") or 0) > 0:
            p_cid_r = int(r_pm_d["capture_id"]) if r_pm_d.get("capture_id") is not None else None
            ev_list = pso_events_by_cap.get(p_cid_r) if p_cid_r is not None else None
            if ev_list:
                pm_cols = pso_pm_series_by_cap.get(p_cid_r) if p_cid_r is not None else None
                t_origin: float | None = None
                if pm_cols and "ms_between_display_change" in pm_cols:
                    pm_t = pm_cols.get("time_in_seconds")
                    if pm_t is not None and pm_t.size > 0:
                        fin_t = pm_t[np.isfinite(pm_t)]
                        if fin_t.size > 0:
                            t_origin = float(np.min(fin_t))
                    run_pso_analysis = classify_capture_pso_series(
                        pm_cols.get("ms_between_display_change"),
                        pm_cols.get("ms_between_presents"),
                        ev_list,
                        capture_duration_s=r_pm_d.get("duration_s"),
                        raw_total_count=r_pm_d.get("pso_compile_count"),
                        raw_total_ms=r_pm_d.get("total_pso_compile_ms"),
                        frame_indices=pm_cols.get("frame_idx"),
                        time_origin_s=t_origin,
                    )
                else:
                    if pm_cols and pm_cols.get("time_in_seconds") is not None and pm_cols["time_in_seconds"].size > 0:
                        fin_t = pm_cols["time_in_seconds"][np.isfinite(pm_cols["time_in_seconds"])]
                        if fin_t.size > 0:
                            t_origin = float(np.min(fin_t))
                    run_pso_analysis = classify_capture_pso_series(
                        d_arr,
                        p_arr,
                        ev_list,
                        capture_duration_s=r_pm_d.get("duration_s"),
                        raw_total_count=r_pm_d.get("pso_compile_count"),
                        raw_total_ms=r_pm_d.get("total_pso_compile_ms"),
                        time_origin_s=t_origin,
                    )
            else:
                run_pso_analysis = classify_legacy_pso_summary(
                    r_pm_d.get("pso_compile_count"),
                    r_pm_d.get("total_pso_compile_ms"),
                    r_pm_d.get("duration_s"),
                )
        run["pso_analysis"] = run_pso_analysis
        run["_is_hw_primary"] = is_hw
        run["is_anomaly"] = False
        runs.append(run)
        if included_in_agg:
            agg_runs.append(run)
            agg_patterns.append(run_pat)

    case_is_hw = case_primary_metric == "OSLTT_TOTAL"
    pooled_out_info = (
        detect_total_latency_outliers(
            all_valid_totals,
            min_valid_ms=HARD_MIN_LATENCY_MS if case_is_hw else None,
        )
        if all_valid_totals
        else None
    )
    agg_run_count = sum(1 for r in agg_runs if r["stats"]["count"] > 0)

    for run in runs:
        run_is_hw = bool(run.pop("_is_hw_primary", False))
        in_agg = bool(run.get("included_in_aggregate", True))
        use_pooled = pooled_out_info if (in_agg and pooled_out_info is not None) else None
        run["diagnostics"] = analyze_run_shots(
            run["measurements"],
            frame_time=run["frame_time"],
            test_case=tc_dict,
            hw_telemetry=run["hw_telemetry"],
            is_hardware=run_is_hw,
            pooled_fences=use_pooled if agg_run_count >= 2 else None,
            pooled_run_count=agg_run_count if in_agg else 1,
            pso_analysis=run.get("pso_analysis"),
        )
        run["pooled_anomalies"] = classify_run_pooled_anomalies(
            run["measurements"],
            use_pooled,
            is_hardware=run_is_hw,
        )

    if len(run_medians) >= 3:
        med_vals = np.array([m for _, m in run_medians], dtype=float)
        q1, q3 = np.percentile(med_vals, [25, 75])
        iqr = float(q3 - q1)
        if iqr > 0:
            low_fence, high_fence = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
            flagged = {rid for rid, med in run_medians if med < low_fence or med > high_fence}
            for run in runs:
                run["is_anomaly"] = run["id"] in flagged

    case_pattern = aggregate_case_patterns(agg_patterns) if agg_patterns else None
    case_pattern_dict = case_pattern.to_dict() if case_pattern else None
    excluded_sw_runs = sum(
        1
        for r in runs
        if not r["included_in_aggregate"] and r["stats"]["count"] > 0
    )

    pooled_fences_summary = (
        {
            "median": pooled_out_info["median"],
            "q1": pooled_out_info["q1"],
            "q3": pooled_out_info["q3"],
            "iqr": pooled_out_info["iqr"],
            "upper_fence": pooled_out_info["upper_fence"],
            "lower_fence": pooled_out_info["lower_fence"],
            "hard_upper_fence": pooled_out_info["hard_upper_fence"],
            "hard_lower_fence": pooled_out_info["hard_lower_fence"],
            "min_valid_ms": pooled_out_info["min_valid_ms"],
            "hard_count": pooled_out_info["hard_count"],
            "soft_count": pooled_out_info["soft_count"],
            "count": pooled_out_info["count"],
        }
        if pooled_out_info is not None
        else None
    )

    pooled_hw_telemetry, pooled_frame_time = pool_run_telemetry(agg_runs or runs)

    ref_clk = tc_dict.get("gpu_ref_clock_mhz") if tc_dict else None
    idle_w = tc_dict.get("gpu_idle_power_w") if tc_dict else None
    tdp_w = tc_dict.get("gpu_tdp_w") if tc_dict else None

    def _work_for(hw_d: dict[str, Any] | None, ft_d: dict[str, Any] | None) -> dict[str, Any]:
        ms_fps = (
            (ft_d.get("avg_ms_between_display_change") or ft_d.get("avg_ms_between_presents"))
            if isinstance(ft_d, dict)
            else None
        )
        eff_fps = (1000.0 / float(ms_fps)) if (ms_fps is not None and float(ms_fps) > 0.0) else None
        return compute_gpu_work_metrics(
            hw_d.get("avg_gpu_load_pct") if isinstance(hw_d, dict) else None,
            hw_d.get("avg_gpu_clock_mhz") if isinstance(hw_d, dict) else None,
            hw_d.get("avg_gpu_power_w") if isinstance(hw_d, dict) else None,
            eff_fps,
            ref_clock_mhz=ref_clk,
            idle_power_w=idle_w,
            tdp_w=tdp_w,
            fallback_max_clock=fb_max_clock,
            fallback_max_power=fb_max_power,
        )

    for run in runs:
        run["gpu_work_metrics"] = _work_for(run.get("hw_telemetry"), run.get("frame_time"))
    pooled_gpu_work = _work_for(pooled_hw_telemetry, pooled_frame_time)

    agg_stats = compute_latency_stats(all_valid_totals)
    fps_source_runs = agg_runs or runs
    fps_ft_chunks = [
        ft_arrays_by_run[int(r["id"])]
        for r in fps_source_runs
        if ft_arrays_by_run.get(int(r["id"]), np.empty(0)).size > 0
    ]
    if not fps_ft_chunks:
        fps_source_runs = runs
        fps_ft_chunks = [
            ft_arrays_by_run[int(r["id"])]
            for r in fps_source_runs
            if ft_arrays_by_run.get(int(r["id"]), np.empty(0)).size > 0
        ]
    all_fps_vals = [
        float(p["fps"])
        for r in fps_source_runs
        for p in (r.get("framerate_samples") or ())
        if p.get("fps") is not None
    ]
    pooled_ft_all = np.concatenate(fps_ft_chunks) if fps_ft_chunks else np.empty(0, dtype=np.float64)
    if pooled_ft_all.size > 0:
        pooled_avg_fps: float | None = compute_metric_from_frametimes(pooled_ft_all, "pm_fps_display")
        if not np.isfinite(pooled_avg_fps):
            pooled_avg_fps = None
    else:
        run_avg_ft_vals = [
            1000.0 / float(r["framerate_stats"]["avg_fps"])
            for r in fps_source_runs
            if (r.get("framerate_stats") or {}).get("avg_fps") not in (None, 0)
            and float(r["framerate_stats"]["avg_fps"]) > 0.0
        ]
        pooled_avg_fps = (1000.0 / float(np.mean(run_avg_ft_vals))) if run_avg_ft_vals else None
    agg_fps_stats = _compute_fps_stats(
        all_fps_vals,
        summary_avg_fps=pooled_avg_fps,
        frametimes_ms=pooled_ft_all if pooled_ft_all.size > 0 else None,
    )
    any_full_frame = any(bool((r.get("framerate_stats") or {}).get("is_full_frame")) for r in fps_source_runs)
    if any_full_frame:
        agg_fps_stats["count"] = sum(int((r.get("framerate_stats") or {}).get("count") or 0) for r in fps_source_runs)
    agg_fps_stats["is_full_frame"] = any_full_frame
    agg_fps_stats["source"] = "present" if str(framerate_source or "").strip().lower() == "present" else "display"

    def _compute_agg_source_stats(source_key: str) -> dict[str, Any] | None:
        arr_key = f"{source_key}_frametime_array"
        ft_col = "avg_ms_between_presents" if source_key == "present" else "avg_ms_between_display_change"
        metric_id = "pm_fps_present" if source_key == "present" else "pm_fps_display"
        chunks = [
            r[arr_key]
            for r in fps_source_runs
            if isinstance(r.get(arr_key), np.ndarray) and r[arr_key].size > 0
        ]
        if chunks:
            pooled = np.concatenate(chunks)
            avg_v = compute_metric_from_frametimes(pooled, metric_id)
            if avg_v is None or not np.isfinite(avg_v):
                avg_v = None
            fps_vals = np.clip(1000.0 / pooled, 0.1, 2000.0).tolist()
            st_src = _compute_fps_stats(fps_vals, summary_avg_fps=avg_v, frametimes_ms=pooled)
            st_src["count"] = int(pooled.size)
            st_src["is_full_frame"] = True
            st_src["source"] = source_key
            return st_src
        ft_vals = [
            float((r.get("frame_time") or {}).get(ft_col))
            for r in fps_source_runs
            if (r.get("frame_time") or {}).get(ft_col) is not None
            and float((r.get("frame_time") or {}).get(ft_col)) > 0.0
        ]
        if ft_vals:
            avg_v = 1000.0 / float(np.mean(ft_vals))
            st_src = _compute_fps_stats([], summary_avg_fps=avg_v)
            st_src["is_full_frame"] = False
            st_src["source"] = source_key
            return st_src
        return None

    agg_display_fps_stats = _compute_agg_source_stats("display")
    agg_present_fps_stats = _compute_agg_source_stats("present")

    # Resolve effective monitor refresh rate for LAFT sub-refresh tearing floor clamping
    env_hz_vals = [
        float(r["run_environment"]["display_refresh_hz"])
        for r in (agg_runs or runs)
        if isinstance(r.get("run_environment"), dict)
        and r["run_environment"].get("display_refresh_hz") is not None
        and float(r["run_environment"]["display_refresh_hz"]) > 0.0
    ]
    effective_refresh_hz: float | None = (
        float(np.median(env_hz_vals))
        if env_hz_vals
        else (
            float(tc_dict["tested_refresh_rate_hz"])
            if (tc_dict and tc_dict.get("tested_refresh_rate_hz") and float(tc_dict["tested_refresh_rate_hz"]) > 0.0)
            else None
        )
    )
    disp_chunks_for_laft = [
        r["display_frametime_array"]
        for r in fps_source_runs
        if isinstance(r.get("display_frametime_array"), np.ndarray) and r["display_frametime_array"].size > 0
    ]
    if disp_chunks_for_laft:
        laft_display_ft_stats = compute_effective_display_frametime(
            np.concatenate(disp_chunks_for_laft),
            refresh_hz=effective_refresh_hz,
            clamp_to_refresh=True,
        )
    elif isinstance(agg_display_fps_stats, dict):
        laft_display_ft_stats = compute_effective_display_frametime(
            None,
            ft_median_ms=agg_display_fps_stats.get("median_ft_ms"),
            ft_p99_ms=agg_display_fps_stats.get("p99_ft_ms"),
            ft_avg_fallback_ms=agg_display_fps_stats.get("avg_ft_ms"),
            refresh_hz=effective_refresh_hz,
            clamp_to_refresh=True,
        )
    else:
        laft_display_ft_stats = None
    has_framerate_data = bool(all_fps_vals or pooled_avg_fps is not None)
    has_efficiency_data = any(
        isinstance(r.get("hw_telemetry"), dict)
        and r["hw_telemetry"].get("avg_gpu_power_w") is not None
        and float(r["hw_telemetry"]["avg_gpu_power_w"]) > 0.0
        for r in runs
    )
    pooled_pipeline_decomposition: dict[str, Any] | None = None
    if case_is_hw and agg_stats.get("median") is not None:
        pc_meds = [
            float(r["pc_latency_stats"]["median"])
            for r in agg_runs
            if r.get("pc_latency_stats") and r["pc_latency_stats"].get("median") is not None
        ]
        if pc_meds:
            pooled_sw = float(np.mean(pc_meds))
            pooled_tot = float(agg_stats["median"])
            pooled_ovh = pooled_tot - pooled_sw
            sw_pct = min(90.0, max(15.0, (pooled_sw / max(pooled_tot, 0.1)) * 100.0)) if pooled_ovh >= 0.0 else 100.0
            pooled_pipeline_decomposition = {
                "total_e2e_median_ms": pooled_tot,
                "pc_latency_median_ms": pooled_sw,
                "peripheral_display_overhead_ms": pooled_ovh,
                "sw_pct": sw_pct,
                "ovh_pct": max(0.0, 100.0 - sw_pct),
                "paired_run_count": len(pc_meds),
            }

    # Resolve active MetricSpec & project-level precision config for Run-to-Run Consistency
    resolved_metric_id = (
        active_metric_id
        if active_metric_id
        else resolve_workbench_metric_id("latency", case_primary_metric=case_primary_metric)
    )
    active_spec = get_metric_spec(resolved_metric_id)
    if ci_target_mode is not None:
        eff_mode = normalize_ci_target_mode(ci_target_mode)
        eff_pct = float(ci_target_pct) if ci_target_pct is not None else proj_pct
        eff_abs = float(ci_target_abs) if ci_target_abs is not None else (
            float(ci_target) if ci_target is not None else resolved_target_moe_ms
        )
    elif ci_target is not None or target_moe_ms is not None:
        # Explicit numeric override (e.g. Auto-Converge or direct unit tests) uses absolute mode
        eff_mode = "absolute"
        eff_pct = proj_pct
        eff_abs = float(ci_target) if (ci_target is not None and float(ci_target) > 0) else resolved_target_moe_ms
    else:
        eff_mode = proj_mode
        eff_pct = proj_pct
        eff_abs = proj_abs

    explicit_abs = (ci_target_abs is not None) or (ci_target is not None) or (target_moe_ms is not None)
    eff_abs_for_domain: float | None = (
        eff_abs
        if (explicit_abs or active_spec.domain in ("latency_hw", "latency_sw", "frametime", "pacing"))
        else None
    )

    if active_spec.domain in ("latency_hw", "latency_sw"):
        run_consistency = compute_run_consistency(
            agg_runs,
            case_pattern=case_pattern_dict,
            target_moe_ms=eff_abs,
            metric_spec=active_spec,
            ci_target_mode=eff_mode,
            ci_target_pct=eff_pct,
            ci_target_abs=eff_abs,
        )
    elif active_spec.domain in ("framerate", "frametime"):
        if active_spec.estimator in ("p99_fps", "p999_fps", "p99", "p999"):
            ft_run_series: list[tuple[dict[str, Any], Any]] = []
            for r in fps_source_runs:
                arr_ft = ft_arrays_by_run.get(int(r["id"]), np.empty(0))
                if arr_ft.size >= 1:
                    val_scalar = compute_metric_from_frametimes(arr_ft, active_spec.id)
                    if math.isfinite(val_scalar):
                        ft_run_series.append((r, [float(val_scalar)]))
        else:
            ft_run_series = [
                (r, ft_arrays_by_run[int(r["id"])])
                for r in fps_source_runs
                if ft_arrays_by_run.get(int(r["id"]), np.empty(0)).size >= 1
            ]
        run_consistency = compute_run_consistency(
            fps_source_runs,
            case_pattern=None,
            metric_spec=active_spec,
            ci_target_mode=eff_mode,
            ci_target_pct=eff_pct,
            ci_target_abs=eff_abs_for_domain,
            run_series=ft_run_series,
        )
    elif active_spec.domain == "efficiency":
        eff_series: list[tuple[dict[str, Any], list[float]]] = []
        for r in (agg_runs or runs):
            if active_spec.id == "pm_energy_per_frame_mj":
                v = (r.get("gpu_work_metrics") or {}).get("mj_per_frame")
            else:
                v = (r.get("hw_telemetry") or {}).get("avg_gpu_power_w")
            if v is not None and float(v) > 0.0:
                eff_series.append((r, [float(v)]))
        run_consistency = compute_run_consistency(
            agg_runs or runs,
            case_pattern=None,
            metric_spec=active_spec,
            ci_target_mode=eff_mode,
            ci_target_pct=eff_pct,
            ci_target_abs=eff_abs_for_domain,
            run_series=eff_series,
        )
    else:
        pacing_series: list[tuple[dict[str, Any], list[float]]] = []
        for r in (agg_runs or runs):
            ft_d = r.get("frame_time") or {}
            v = ft_d.get("avg_abs_animation_error_ms")
            if v is not None and float(v) >= 0.0:
                pacing_series.append((r, [float(v)]))
        run_consistency = compute_run_consistency(
            agg_runs or runs,
            case_pattern=None,
            metric_spec=active_spec,
            ci_target_mode=eff_mode,
            ci_target_pct=eff_pct,
            ci_target_abs=eff_abs_for_domain,
            run_series=pacing_series,
        )

    sc_runs_meta = [r["sc_telemetry"] for r in runs if isinstance(r.get("sc_telemetry"), dict)]
    pooled_engine_telemetry: dict[str, Any] | None = None
    if sc_runs_meta:
        def _sc_mean(key: str) -> float | None:
            vs = [float(m[key]) for m in sc_runs_meta if m.get(key) is not None and float(m[key]) > 0.0]
            return round(float(np.mean(vs)), 2) if vs else None

        def _sc_min(key: str) -> float | None:
            vs = [float(m[key]) for m in sc_runs_meta if m.get(key) is not None and float(m[key]) > 0.0]
            return round(float(min(vs)), 2) if vs else None

        def _sc_max(key: str) -> float | None:
            vs = [float(m[key]) for m in sc_runs_meta if m.get(key) is not None and float(m[key]) > 0.0]
            return round(float(max(vs)), 2) if vs else None

        sc_main = _sc_mean("sc_main_thread_ms_avg")
        sc_rnd = _sc_mean("sc_render_thread_ms_avg")
        sc_gpu = _sc_mean("sc_gpu_ms_avg")
        sc_ft = _sc_mean("sc_frame_time_ms_avg")
        sc_sfps_avg = _sc_mean("server_fps_avg")
        sc_sfps_min = _sc_min("server_fps_min")
        sc_ping_avg = _sc_mean("ping_ms_avg")
        sc_ping_max = _sc_max("ping_ms_max")
        locs = [str(m["location_hierarchy"]).strip() for m in sc_runs_meta if str(m.get("location_hierarchy") or "").strip()]
        uniq_locs = list(dict.fromkeys(locs))
        shards = [
            (str(m.get("shard_id") or "").strip(), str(m.get("shard_name") or "").strip())
            for m in sc_runs_meta
            if str(m.get("shard_id") or "").strip() or str(m.get("shard_name") or "").strip()
        ]
        uniq_shards = list(dict.fromkeys(shards))

        if any(v is not None for v in (sc_main, sc_rnd, sc_gpu, sc_sfps_avg, sc_ping_avg)):
            pooled_engine_telemetry = {
                "source": "Star Citizen",
                "main_thread_ms": sc_main,
                "render_thread_ms": sc_rnd,
                "gpu_ms": sc_gpu,
                "frame_time_ms": sc_ft,
                "server_fps_avg": sc_sfps_avg,
                "server_fps_min": sc_sfps_min,
                "ping_ms_avg": sc_ping_avg,
                "ping_ms_max": sc_ping_max,
                "location_hierarchy": uniq_locs[0] if len(uniq_locs) == 1 else (f"{uniq_locs[0]} (+{len(uniq_locs) - 1})" if uniq_locs else None),
                "shard_id": uniq_shards[0][0] if len(uniq_shards) == 1 else None,
                "shard_name": uniq_shards[0][1] if len(uniq_shards) == 1 else (f"{len(uniq_shards)} shards" if uniq_shards else None),
                "run_count": len(sc_runs_meta),
            }

    p_ft_d = pooled_frame_time or {}
    p_eng_d = pooled_engine_telemetry or {}
    case_explicit_cap = tc_dict.get("tested_framerate_cap") if tc_dict else None
    case_explicit_vsync = tc_dict.get("tested_v_sync_condition") if tc_dict else None

    for run in runs:
        r_env_d = run.get("run_environment") if isinstance(run.get("run_environment"), dict) else {}
        r_hz = (
            r_env_d.get("display_refresh_hz")
            or effective_refresh_hz
            or (tc_dict.get("tested_refresh_rate_hz") if tc_dict else None)
        )
        r_sync_cap = classify_run_sync_and_cap(run, refresh_hz=r_hz)
        run["sync_cap"] = r_sync_cap
        r_ft_d = run.get("frame_time") or {}
        r_pm_d = run.get("pm_frametime") or {}
        r_sc_d = run.get("sc_telemetry") or {}
        r_gw_d = run.get("gpu_work_metrics") or {}
        r_hw_d = run.get("hw_telemetry") or {}
        r_dfps = run.get("display_framerate_stats") or run.get("framerate_stats") or {}
        r_ft_ms = (
            r_ft_d.get("avg_ms_between_display_change")
            or r_ft_d.get("avg_ms_between_presents")
            or r_sc_d.get("sc_frame_time_ms_avg")
        )
        run["bottleneck"] = classify_bottleneck(
            r_ft_ms,
            gpu_busy_ms=r_ft_d.get("avg_gpu_busy_ms") or r_pm_d.get("avg_ms_gpu_busy"),
            cpu_busy_ms=r_ft_d.get("avg_ms_cpu_busy") or r_pm_d.get("avg_ms_cpu_busy"),
            cpu_wait_ms=r_ft_d.get("avg_ms_cpu_wait") if r_ft_d.get("avg_ms_cpu_wait") is not None else r_pm_d.get("avg_ms_cpu_wait"),
            gpu_wait_ms=r_ft_d.get("avg_ms_gpu_wait") if r_ft_d.get("avg_ms_gpu_wait") is not None else r_pm_d.get("avg_ms_gpu_wait"),
            engine_gpu_ms=r_sc_d.get("sc_gpu_ms_avg"),
            render_thread_ms=r_sc_d.get("sc_render_thread_ms_avg"),
            main_thread_ms=r_sc_d.get("sc_main_thread_ms_avg"),
            explicit_fps_cap=case_explicit_cap,
            explicit_vsync_mode=case_explicit_vsync,
            display_fps_med=r_dfps.get("median") or r_dfps.get("avg_fps"),
            refresh_hz=r_hz,
            gpu_busy_pct=r_gw_d.get("gpu_work_index_pct") if r_gw_d.get("gpu_work_index_pct") is not None else r_hw_d.get("avg_gpu_load_pct"),
            sync_cap_result=r_sync_cap,
        )

    pooled_disp_chunks = [
        r["display_frametime_array"]
        for r in (agg_runs or runs)
        if r.get("display_frametime_array") is not None and len(r["display_frametime_array"]) > 0
    ]
    pooled_pres_chunks = [
        r["present_frametime_array"]
        for r in (agg_runs or runs)
        if r.get("present_frametime_array") is not None and len(r["present_frametime_array"]) > 0
    ]
    pooled_disp_arr = np.concatenate(pooled_disp_chunks) if pooled_disp_chunks else (pooled_ft_all if pooled_ft_all.size > 0 else None)
    pooled_pres_arr = np.concatenate(pooled_pres_chunks) if pooled_pres_chunks else None
    sample_pm_ft = next(
        (rr.get("pm_frametime") for rr in (agg_runs or runs) if isinstance(rr.get("pm_frametime"), dict)),
        {},
    )
    pooled_hz = (
        effective_refresh_hz
        or (tc_dict.get("tested_refresh_rate_hz") if tc_dict else None)
    )
    pooled_sync_cap = classify_run_sync_and_cap(
        {
            "frame_time": pooled_frame_time or {},
            "pm_frametime": sample_pm_ft or {},
            "display_framerate_stats": agg_display_fps_stats or agg_fps_stats or {},
            "present_framerate_stats": agg_present_fps_stats or {},
            "hw_telemetry": pooled_hw_telemetry or {},
            "gpu_work_metrics": pooled_gpu_work or {},
            "effective_refresh_hz": pooled_hz,
        },
        refresh_hz=pooled_hz,
        display_ft_ms=pooled_disp_arr,
        present_ft_ms=pooled_pres_arr,
    )
    p_ft_ms = (
        p_ft_d.get("avg_ms_between_display_change")
        or p_ft_d.get("avg_ms_between_presents")
        or p_eng_d.get("frame_time_ms")
    )
    p_dfps = agg_display_fps_stats or agg_fps_stats or {}
    pooled_bottleneck = classify_bottleneck(
        p_ft_ms,
        gpu_busy_ms=p_ft_d.get("avg_gpu_busy_ms"),
        cpu_busy_ms=p_ft_d.get("avg_ms_cpu_busy"),
        cpu_wait_ms=p_ft_d.get("avg_ms_cpu_wait"),
        gpu_wait_ms=p_ft_d.get("avg_ms_gpu_wait"),
        engine_gpu_ms=p_eng_d.get("gpu_ms"),
        render_thread_ms=p_eng_d.get("render_thread_ms"),
        main_thread_ms=p_eng_d.get("main_thread_ms"),
        explicit_fps_cap=case_explicit_cap,
        explicit_vsync_mode=case_explicit_vsync,
        display_fps_med=p_dfps.get("median") or p_dfps.get("avg_fps"),
        refresh_hz=pooled_hz,
        gpu_busy_pct=(
            (pooled_gpu_work or {}).get("gpu_work_index_pct")
            if (pooled_gpu_work or {}).get("gpu_work_index_pct") is not None
            else (pooled_hw_telemetry or {}).get("avg_gpu_load_pct")
        ),
        sync_cap_result=pooled_sync_cap,
    )

    log_slow_operation(
        "list_test_runs",
        (time.perf_counter() - t_start) * 1000.0,
        detail=f"case_id={test_case_id} runs={len(runs)}",
    )
    return {
        "runs": runs,
        "case_primary_metric": case_primary_metric,
        "active_metric_id": active_spec.id,
        "project_precision": {
            "ci_target_mode": proj_mode,
            "ci_target_pct": proj_pct,
            "target_ci_moe_ms": proj_abs,
        },
        "excluded_sw_run_count": excluded_sw_runs,
        "aggregate_stats": agg_stats,
        "pooled_engine_telemetry": pooled_engine_telemetry,
        "pooled_sync_cap": pooled_sync_cap,
        "pooled_bottleneck": pooled_bottleneck,
        "aggregate_framerate_stats": agg_fps_stats,
        "aggregate_display_framerate_stats": agg_display_fps_stats,
        "aggregate_present_framerate_stats": agg_present_fps_stats,
        "effective_refresh_hz": effective_refresh_hz,
        "laft_display_ft_stats": laft_display_ft_stats,
        "has_framerate_data": has_framerate_data,
        "has_efficiency_data": has_efficiency_data,
        "framerate_source": agg_fps_stats["source"],
        "framerate_sources_available": sorted(fps_sources_avail),
        "pooled_fences": pooled_fences_summary,
        "pooled_hw_telemetry": pooled_hw_telemetry,
        "pooled_frame_time": pooled_frame_time,
        "pooled_gpu_work": pooled_gpu_work,
        "pooled_pipeline_decomposition": pooled_pipeline_decomposition,
        "run_consistency": run_consistency,
        "case_pattern": case_pattern_dict,
        "matching_sources": matching_sources,
        "session_warnings": session_warnings,
        "sc_confounds": compute_sc_case_confounds(agg_runs or runs),
        "env_confounds": compute_environment_confounds(runs),
    }


def _get_or_create_capture(
    conn: sqlite3.Connection,
    source_system: str,
    file_hash: str,
    file_name: str,
    ingest_method: str,
) -> tuple[int, bool]:
    existing = conn.execute(
        "SELECT id FROM hub_capture WHERE source_system = ? AND file_hash = ?;",
        (source_system, file_hash),
    ).fetchone()
    if existing:
        return int(existing["id"]), False
    cap_id = _upsert_row(
        conn,
        "hub_capture",
        {
            "source_system": source_system,
            "file_hash": file_hash,
            "file_name": file_name,
            "ingest_method": ingest_method,
            "captured_at": _now_iso(),
        },
    )
    return cap_id, True


def _replace_source_link(
    conn: sqlite3.Connection,
    run_id: int,
    source_system: str,
    capture_id: int,
) -> list[int]:
    old_caps = [
        int(r[0])
        for r in conn.execute(
            """
            SELECT lrc.capture_id
            FROM lnk_run_capture lrc
            JOIN hub_capture hc ON hc.id = lrc.capture_id
            WHERE lrc.test_run_id = ? AND hc.source_system = ?;
            """,
            (run_id, source_system),
        ).fetchall()
    ]
    if old_caps:
        ph = ", ".join("?" for _ in old_caps)
        conn.execute(
            f"DELETE FROM lnk_run_capture WHERE test_run_id = ? AND capture_id IN ({ph});",
            [run_id, *old_caps],
        )
    conn.execute(
        "INSERT OR IGNORE INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
        (run_id, capture_id, _now_iso()),
    )
    return [c for c in old_caps if c != capture_id]


def _resolve_case_and_project(
    conn: sqlite3.Connection,
    test_case_id: int,
    run_id: int | None,
) -> tuple[int, int]:
    """Resolve authoritative (test_case_id, project_id), verifying run_id if provided."""
    if run_id is not None:
        r_row = conn.execute("SELECT test_case_id FROM test_run WHERE id = ?;", (run_id,)).fetchone()
        if not r_row:
            raise ValueError("Test run not found.")
        test_case_id = int(r_row["test_case_id"])
    proj_id = _project_id_for_case(conn, test_case_id)
    if proj_id is None:
        raise ValueError("Test case not found.")
    return test_case_id, proj_id


def _finalize_run_capture(
    conn: sqlite3.Connection,
    test_case_id: int,
    proj_id: int,
    source_system: str,
    capture_id: int,
    *,
    run_id: int | None,
    filename: str,
    title: str = "",
    note: str = "",
    process_snapshot: CaptureProcessSnapshot | dict[str, Any] | None = None,
    hardware_snapshot: Mapping[str, Any] | str | None = None,
) -> tuple[int, list[int]]:
    session_fields = _normalize_session_fields(process_snapshot)
    hw_snap_hash = _persist_hardware_snapshot_conn(conn, hardware_snapshot)
    has_hw_snap_col = "hw_snapshot_hash" in set(table_columns(conn, "test_run"))
    is_new_run = run_id is None
    if is_new_run:
        run_payload: dict[str, Any] = {
            "test_case_id": test_case_id,
            "title": title.strip() or Path(filename).stem,
            "run_timestamp": _now_iso(),
            "note": note.strip() or None,
            **session_fields,
        }
        if has_hw_snap_col and hw_snap_hash:
            run_payload["hw_snapshot_hash"] = hw_snap_hash
        run_id = _upsert_row(conn, "test_run", run_payload)
    else:
        if session_fields:
            _enrich_run_session_fields_conn(conn, int(run_id), session_fields)
        if has_hw_snap_col and hw_snap_hash:
            cur_row = conn.execute(
                "SELECT hw_snapshot_hash FROM test_run WHERE id = ?;",
                (int(run_id),),
            ).fetchone()
            existing_hash = str(cur_row["hw_snapshot_hash"]).strip() if (cur_row and cur_row["hw_snapshot_hash"]) else ""
            should_set = not existing_hash
            if not should_set and existing_hash != hw_snap_hash and isinstance(hardware_snapshot, Mapping):
                if _snapshot_has_hwinfo_tuning(hardware_snapshot):
                    existing_snap = get_hardware_snapshot(conn, existing_hash)
                    if not _snapshot_has_hwinfo_tuning(existing_snap):
                        should_set = True
            if should_set:
                conn.execute(
                    "UPDATE test_run SET hw_snapshot_hash = ? WHERE id = ?;",
                    (hw_snap_hash, int(run_id)),
                )
    unlinked_caps = _replace_source_link(conn, run_id, source_system, capture_id)
    deleted_caps = _cleanup_orphan_captures(conn, unlinked_caps)
    _mark_case_in_progress(conn, test_case_id)
    if is_new_run:
        _complete_queue_step_for_run_conn(conn, proj_id, test_case_id, int(run_id))
    _touch_project(conn, proj_id)
    return run_id, deleted_caps


def _pair_raw_shots_to_measurements(
    measurements: Sequence[dict[str, Any]],
    raw_shots: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pair parsed `*-RAW-OSLTT.csv` rows to PROCESSED measurement rows by index or click_time_ms."""
    if not measurements or not raw_shots:
        return []
    if len(raw_shots) == len(measurements):
        return [
            {
                "shot_index": int(m["shot_number"]),
                "sample_interval_us": float(rs["sample_interval_us"]),
                "samples": list(rs["samples"]),
            }
            for m, rs in zip(measurements, raw_shots)
        ]

    # Fallback when RAW contains missed/unprocessed shots: sequential match by click_time_ms
    paired: list[dict[str, Any]] = []
    raw_idx = 0
    raw_n = len(raw_shots)
    for m in measurements:
        m_click = m.get("click_time_ms")
        matched: dict[str, Any] | None = None
        if m_click is not None:
            m_click_f = float(m_click)
            for j in range(raw_idx, raw_n):
                r_click = round(float(raw_shots[j]["click_time_us"]) / 1000.0, 3)
                if abs(r_click - m_click_f) <= 0.002:
                    matched = raw_shots[j]
                    raw_idx = j + 1
                    break
        if matched is not None:
            paired.append(
                {
                    "shot_index": int(m["shot_number"]),
                    "sample_interval_us": float(matched["sample_interval_us"]),
                    "samples": list(matched["samples"]),
                }
            )
    return paired


def _persist_osltt_capture(
    test_case_id: int,
    *,
    file_name: str,
    file_hash: str,
    ingest_method: str,
    meta: dict[str, Any],
    measurements: list[dict[str, Any]],
    waveforms: Sequence[dict[str, Any]] | None = None,
    title: str = "",
    note: str = "",
    run_id: int | None = None,
    process_snapshot: CaptureProcessSnapshot | dict[str, Any] | None = None,
    sc_telemetry: Any = None,
    hwinfo_telemetry: Any = None,
    run_environment: dict[str, Any] | None = None,
    hardware_snapshot: Mapping[str, Any] | str | None = None,
) -> int:
    if not measurements:
        raise ValueError("Cannot save OSLTT capture with 0 valid shots.")

    wf_by_shot: dict[int, dict[str, Any]] = {}
    for wf in waveforms or ():
        if wf is None:
            continue
        si = wf.get("shot_index", wf.get("shot_number"))
        if si is not None:
            wf_by_shot[int(si)] = dict(wf)

    with get_connection() as conn:
        test_case_id, proj_id = _resolve_case_and_project(conn, test_case_id, run_id)
        capture_id, created = _get_or_create_capture(conn, "OSLTT", file_hash, file_name, ingest_method)
        if created:
            _upsert_row(conn, "sat_osltt_meta", {"capture_id": capture_id, **meta})
            seen_shots: set[int] = set()
            rows_to_insert = []
            waveform_rows_to_insert = []
            for m in measurements:
                orig_sn = int(m["shot_number"])
                sn = orig_sn
                while sn in seen_shots:
                    sn += 100000
                seen_shots.add(sn)

                t10_ms = m.get("t10_ms")
                t50_ms = m.get("t50_ms")
                t90_ms = m.get("t90_ms")
                t_centroid_ms = m.get("t_centroid_ms")
                rise_time_ms = m.get("rise_time_ms")
                interp_step_count = m.get("interp_step_count")
                contrast_adc = m.get("contrast_adc")
                waveform_flags = m.get("waveform_flags")

                wf = wf_by_shot.get(orig_sn)
                if wf is not None:
                    dt_us = float(wf["sample_interval_us"])
                    stock_ms = float(m["total_system_input_lag_ms"])
                    click_ms = float(m.get("click_time_ms") or 0.0)
                    raw_samps = wf.get("samples")
                    if raw_samps is not None and len(raw_samps) > 0:
                        sample_count = len(raw_samps)
                        encoding = WAVEFORM_ENCODING
                        blob = encode_waveform(raw_samps)
                        analysis = analyze_waveform(
                            raw_samps,
                            dt_us,
                            stock_latency_ms=stock_ms,
                            click_time_ms=click_ms,
                        )
                    elif wf.get("adc_blob") is not None:
                        blob = bytes(wf["adc_blob"])
                        sample_count = int(wf["sample_count"])
                        encoding = str(wf.get("encoding") or WAVEFORM_ENCODING)
                        decoded = decode_waveform(blob, sample_count, encoding)
                        analysis = analyze_waveform(
                            decoded,
                            dt_us,
                            stock_latency_ms=stock_ms,
                            click_time_ms=click_ms,
                        )
                    else:
                        analysis = None
                        blob = b""
                        sample_count = 0
                        encoding = WAVEFORM_ENCODING

                    if analysis is not None and sample_count > 0:
                        t10_ms = analysis.t10_ms
                        t50_ms = analysis.t50_ms
                        t90_ms = analysis.t90_ms
                        t_centroid_ms = analysis.t_centroid_ms
                        rise_time_ms = analysis.rise_time_ms
                        interp_step_count = analysis.interp_step_count
                        contrast_adc = analysis.contrast_adc
                        waveform_flags = analysis.flags_csv
                        waveform_rows_to_insert.append(
                            (
                                capture_id,
                                sn,
                                sample_count,
                                dt_us,
                                analysis.baseline_adc,
                                analysis.plateau_adc,
                                analysis.adc_min,
                                analysis.adc_max,
                                encoding,
                                sqlite3.Binary(blob),
                            )
                        )

                rows_to_insert.append(
                    (
                        capture_id,
                        sn,
                        m.get("click_time_ms"),
                        m.get("processing_latency_ms"),
                        m.get("display_latency_ms"),
                        float(m["total_system_input_lag_ms"]),
                        int(m.get("is_excluded", 0)),
                        t10_ms,
                        t50_ms,
                        t90_ms,
                        t_centroid_ms,
                        rise_time_ms,
                        interp_step_count,
                        contrast_adc,
                        waveform_flags,
                    )
                )
            conn.executemany(
                """
                INSERT INTO sat_osltt_latency (
                    capture_id, shot_number, click_time_ms, processing_latency_ms,
                    display_latency_ms, total_system_input_lag_ms, is_excluded,
                    t10_ms, t50_ms, t90_ms, t_centroid_ms, rise_time_ms,
                    interp_step_count, contrast_adc, waveform_flags
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows_to_insert,
            )
            if waveform_rows_to_insert:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO sat_osltt_waveform (
                        capture_id, shot_index, sample_count, sample_interval_us,
                        baseline_adc, plateau_adc, adc_min, adc_max, encoding, adc_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    waveform_rows_to_insert,
                )

        if sc_telemetry is not None:
            _persist_sc_telemetry_conn(conn, capture_id, sc_telemetry)
        if hwinfo_telemetry is not None:
            _persist_hwinfo_telemetry_conn(conn, capture_id, hwinfo_telemetry)
        if run_environment is not None:
            _persist_run_environment_conn(conn, capture_id, run_environment)

        saved_run_id, deleted_caps = _finalize_run_capture(
            conn,
            test_case_id,
            proj_id,
            "OSLTT",
            capture_id,
            run_id=run_id,
            filename=file_name,
            title=title,
            note=note,
            process_snapshot=process_snapshot,
            hardware_snapshot=hardware_snapshot,
        )
    _mark_services_mutation(affected_project_ids=[proj_id], evicted_capture_ids=deleted_caps)
    return saved_run_id


def import_osltt_bytes(
    test_case_id: int,
    raw_bytes: bytes,
    filename: str,
    title: str = "",
    note: str = "",
    run_id: int | None = None,
    ingest_method: str = "FILE_IMPORT",
    raw_waveform_bytes: bytes | None = None,
    process_snapshot: CaptureProcessSnapshot | dict[str, Any] | None = None,
    sc_telemetry: Any = None,
    hwinfo_telemetry: Any = None,
    hardware_snapshot: Mapping[str, Any] | str | None = None,
) -> int:
    parsed = parse_osltt_csv(raw_bytes, filename=filename)
    file_hash = parsed.get("file_hash") or hashlib.sha256(raw_bytes).hexdigest()
    waveforms = parsed.get("waveforms")
    if not waveforms and raw_waveform_bytes:
        try:
            raw_shots = parse_osltt_raw_csv(raw_waveform_bytes, filename=filename)
            waveforms = _pair_raw_shots_to_measurements(parsed["measurements"], raw_shots)
        except Exception:
            waveforms = None
    return _persist_osltt_capture(
        test_case_id,
        file_name=filename,
        file_hash=file_hash,
        ingest_method=ingest_method,
        meta={
            "trigger_mode": parsed.get("trigger_mode"),
            "sensor_type": parsed.get("sensor_type"),
            "osltt_version": parsed.get("osltt_version"),
        },
        measurements=parsed["measurements"],
        waveforms=waveforms,
        title=title,
        note=note,
        run_id=run_id,
        process_snapshot=process_snapshot,
        sc_telemetry=sc_telemetry,
        hwinfo_telemetry=hwinfo_telemetry,
        hardware_snapshot=hardware_snapshot,
    )


def import_osltt_direct(
    test_case_id: int,
    *,
    file_name: str,
    file_hash: str,
    measurements: list[dict[str, Any]],
    waveforms: Sequence[dict[str, Any]] | None = None,
    title: str = "",
    note: str = "",
    trigger_mode: str | None = None,
    sensor_type: str | None = None,
    mouse_action: str | None = None,
    osltt_version: str | None = "BackPorch-Direct",
    firmware_version: str | None = None,
    board_name: str | None = None,
    run_id: int | None = None,
    process_snapshot: CaptureProcessSnapshot | dict[str, Any] | None = None,
    sc_telemetry: Any = None,
    hwinfo_telemetry: Any = None,
    run_environment: dict[str, Any] | None = None,
    hardware_snapshot: Mapping[str, Any] | str | None = None,
) -> int:
    """Persist a Tier 2 direct-serial OSLTT capture into hub_capture, sat_osltt_*, and test_run."""
    return _persist_osltt_capture(
        test_case_id,
        file_name=file_name,
        file_hash=file_hash,
        ingest_method="DIRECT_SERIAL",
        meta={
            "trigger_mode": trigger_mode,
            "sensor_type": sensor_type,
            "mouse_action": mouse_action,
            "osltt_version": osltt_version,
            "firmware_version": firmware_version,
            "board_name": board_name,
        },
        measurements=measurements,
        waveforms=waveforms,
        title=title,
        note=note,
        run_id=run_id,
        process_snapshot=process_snapshot,
        sc_telemetry=sc_telemetry,
        hwinfo_telemetry=hwinfo_telemetry,
        run_environment=run_environment,
        hardware_snapshot=hardware_snapshot,
    )


def _decode_run_waveform_rows(
    conn: sqlite3.Connection,
    test_run_id: int,
    *,
    max_plot_points: int = 500,
    time_window_ms: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """On-demand loader for one run's raw OSLTT waveforms (never called on hot paths)."""
    run_row = conn.execute(
        "SELECT id, test_case_id, title, run_timestamp FROM test_run WHERE id = ?;",
        (int(test_run_id),),
    ).fetchone()
    if not run_row:
        raise ValueError(f"Test run #{test_run_id} not found.")

    lat_rows = conn.execute(
        """
        SELECT s.id AS sample_row_id,
               s.capture_id,
               s.shot_number,
               s.click_time_ms,
               s.processing_latency_ms,
               s.display_latency_ms,
               s.total_system_input_lag_ms,
               s.is_excluded,
               s.t10_ms,
               s.t50_ms,
               s.t90_ms,
               s.t_centroid_ms,
               s.rise_time_ms,
               s.interp_step_count,
               s.contrast_adc,
               s.waveform_flags
        FROM lnk_run_capture lrc
        JOIN sat_osltt_latency s ON s.capture_id = lrc.capture_id
        WHERE lrc.test_run_id = ?
        ORDER BY s.shot_number ASC, s.id ASC;
        """,
        (int(test_run_id),),
    ).fetchall()

    wf_rows = conn.execute(
        """
        SELECT w.capture_id,
               w.shot_index,
               w.sample_count,
               w.sample_interval_us,
               w.baseline_adc,
               w.plateau_adc,
               w.adc_min,
               w.adc_max,
               w.encoding,
               w.adc_blob
        FROM lnk_run_capture lrc
        JOIN sat_osltt_waveform w ON w.capture_id = lrc.capture_id
        WHERE lrc.test_run_id = ?
        ORDER BY w.shot_index ASC;
        """,
        (int(test_run_id),),
    ).fetchall()

    wf_map = {(int(r["capture_id"]), int(r["shot_index"])): r for r in wf_rows}
    shots_out: list[dict[str, Any]] = []
    stock_valid: list[float] = []
    cent_valid: list[float] = []
    t50_valid: list[float] = []
    t10_valid: list[float] = []
    t90_valid: list[float] = []
    rise_valid: list[float] = []
    steps_valid: list[int] = []
    flagged_count = 0
    excluded_count = 0
    total_blob_bytes = 0
    max_capture_ms = 0.0
    max_transition_ms = 0.0

    for lr in lat_rows:
        cap_id = int(lr["capture_id"])
        shot_num = int(lr["shot_number"])
        is_excl = bool(lr["is_excluded"])
        stock_ms = float(lr["total_system_input_lag_ms"])
        click_ms = float(lr["click_time_ms"] or 0.0)
        flags_list = list(parse_waveform_flags(lr["waveform_flags"]))

        if is_excl:
            excluded_count += 1
        else:
            stock_valid.append(stock_ms)
            if lr["t_centroid_ms"] is not None:
                cent_valid.append(float(lr["t_centroid_ms"]))
            if lr["t50_ms"] is not None:
                t50_valid.append(float(lr["t50_ms"]))
            if lr["t10_ms"] is not None:
                t10_valid.append(float(lr["t10_ms"]))
            if lr["t90_ms"] is not None:
                t90_valid.append(float(lr["t90_ms"]))
            if lr["rise_time_ms"] is not None:
                rise_valid.append(float(lr["rise_time_ms"]))
            if lr["interp_step_count"] is not None:
                steps_valid.append(int(lr["interp_step_count"]))
            if flags_list:
                flagged_count += 1

        max_transition_ms = max(max_transition_ms, stock_ms)
        if lr["t90_ms"] is not None:
            max_transition_ms = max(max_transition_ms, float(lr["t90_ms"]))
        elif lr["t_centroid_ms"] is not None:
            max_transition_ms = max(max_transition_ms, float(lr["t_centroid_ms"]))
        elif lr["t50_ms"] is not None:
            max_transition_ms = max(max_transition_ms, float(lr["t50_ms"]))

        w_row = wf_map.get((cap_id, shot_num))
        norm_pts: list[list[float]] = []
        raw_pts: list[list[float]] = []
        sample_count = 0
        sample_interval_us: float | None = None
        baseline_adc: float | None = None
        plateau_adc: float | None = None
        blob_bytes = 0

        if w_row is not None:
            blob = bytes(w_row["adc_blob"])
            blob_bytes = len(blob)
            total_blob_bytes += blob_bytes
            sample_count = int(w_row["sample_count"])
            sample_interval_us = float(w_row["sample_interval_us"])
            baseline_adc = float(w_row["baseline_adc"]) if w_row["baseline_adc"] is not None else None
            plateau_adc = float(w_row["plateau_adc"]) if w_row["plateau_adc"] is not None else None
            dur_ms = click_ms + (sample_count * sample_interval_us) / 1000.0
            max_capture_ms = max(max_capture_ms, dur_ms)

            decoded = decode_waveform(blob, sample_count, str(w_row["encoding"]))
            norm_pct = normalize_waveform(decoded, baseline_adc, plateau_adc)
            norm_pts = downsample_trace_minmax(
                norm_pct,
                sample_interval_us,
                click_time_ms=click_ms,
                max_points=max_plot_points,
                time_window_ms=time_window_ms,
            )
            raw_pts = downsample_trace_minmax(
                decoded,
                sample_interval_us,
                click_time_ms=click_ms,
                max_points=max_plot_points,
                time_window_ms=time_window_ms,
            )

        shots_out.append(
            {
                "sample_row_id": int(lr["sample_row_id"]),
                "capture_id": cap_id,
                "shot_number": shot_num,
                "click_time_ms": round(click_ms, 3),
                "stock_ms": round(stock_ms, 3),
                "t10_ms": round(float(lr["t10_ms"]), 3) if lr["t10_ms"] is not None else None,
                "t50_ms": round(float(lr["t50_ms"]), 3) if lr["t50_ms"] is not None else None,
                "t90_ms": round(float(lr["t90_ms"]), 3) if lr["t90_ms"] is not None else None,
                "t_centroid_ms": round(float(lr["t_centroid_ms"]), 3) if lr["t_centroid_ms"] is not None else None,
                "rise_time_ms": round(float(lr["rise_time_ms"]), 3) if lr["rise_time_ms"] is not None else None,
                "interp_step_count": int(lr["interp_step_count"]) if lr["interp_step_count"] is not None else 0,
                "contrast_adc": round(float(lr["contrast_adc"]), 1) if lr["contrast_adc"] is not None else None,
                "flags": flags_list,
                "is_excluded": is_excl,
                "has_waveform": w_row is not None,
                "sample_count": sample_count,
                "sample_interval_us": round(sample_interval_us, 4) if sample_interval_us is not None else None,
                "baseline_adc": round(baseline_adc, 1) if baseline_adc is not None else None,
                "plateau_adc": round(plateau_adc, 1) if plateau_adc is not None else None,
                "blob_bytes": blob_bytes,
                "norm_points": norm_pts,
                "raw_points": raw_pts,
            }
        )

    has_wf = len(wf_rows) > 0
    suggested_x_max = (
        min(max_capture_ms, max(40.0, float(np.ceil((max_transition_ms + 18.0) / 10.0) * 10.0)))
        if has_wf and max_capture_ms > 0.0
        else None
    )

    return {
        "run_id": int(run_row["id"]),
        "test_case_id": int(run_row["test_case_id"]),
        "title": str(run_row["title"] or f"Run #{run_row['id']}"),
        "run_timestamp": str(run_row["run_timestamp"] or ""),
        "has_waveforms": has_wf,
        "waveform_count": len(wf_rows),
        "shot_count": len(shots_out),
        "valid_count": len(stock_valid),
        "excluded_count": excluded_count,
        "flagged_count": flagged_count,
        "fault_count": flagged_count,
        "total_blob_bytes": total_blob_bytes,
        "max_capture_ms": round(max_capture_ms, 2) if max_capture_ms > 0.0 else None,
        "suggested_x_max_ms": round(suggested_x_max, 1) if suggested_x_max is not None else None,
        "summary": {
            "mean_stock_ms": round(float(np.mean(stock_valid)), 3) if stock_valid else None,
            "median_stock_ms": round(float(np.median(stock_valid)), 3) if stock_valid else None,
            "mean_centroid_ms": round(float(np.mean(cent_valid)), 3) if cent_valid else None,
            "median_centroid_ms": round(float(np.median(cent_valid)), 3) if cent_valid else None,
            "mean_t50_ms": round(float(np.mean(t50_valid)), 3) if t50_valid else None,
            "median_t50_ms": round(float(np.median(t50_valid)), 3) if t50_valid else None,
            "mean_t10_ms": round(float(np.mean(t10_valid)), 3) if t10_valid else None,
            "mean_t90_ms": round(float(np.mean(t90_valid)), 3) if t90_valid else None,
            "mean_rise_ms": round(float(np.mean(rise_valid)), 3) if rise_valid else None,
            "avg_interp_steps": round(float(np.mean(steps_valid)), 2) if steps_valid else None,
        },
        "shots": shots_out,
    }


def get_run_waveforms(
    test_run_id: int,
    *,
    max_plot_points: int = 500,
    time_window_ms: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Load, decompress, and downsample raw OSLTT photodiode traces for a single test run on demand."""
    with get_connection() as conn:
        return _decode_run_waveform_rows(
            conn,
            int(test_run_id),
            max_plot_points=max_plot_points,
            time_window_ms=time_window_ms,
        )


def get_case_waveforms(
    test_case_id: int,
    *,
    max_plot_points: int = 350,
    time_window_ms: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Load and downsample raw OSLTT waveforms across all runs of a test case on demand."""
    with get_connection() as conn:
        run_rows = conn.execute(
            "SELECT id, title FROM test_run WHERE test_case_id = ? ORDER BY id ASC;",
            (int(test_case_id),),
        ).fetchall()
        runs_out: list[dict[str, Any]] = []
        all_stock: list[float] = []
        all_cent: list[float] = []
        all_t50: list[float] = []
        all_t90: list[float] = []
        all_rise: list[float] = []
        all_steps: list[int] = []
        total_wf = 0
        total_flagged = 0
        max_cap_ms = 0.0
        max_sugg_ms = 0.0
        for idx, rr in enumerate(run_rows, start=1):
            bundle = _decode_run_waveform_rows(
                conn,
                int(rr["id"]),
                max_plot_points=max_plot_points,
                time_window_ms=time_window_ms,
            )
            bundle["run_index"] = idx
            runs_out.append(bundle)
            total_wf += int(bundle["waveform_count"])
            total_flagged += int(bundle["flagged_count"])
            if bundle.get("max_capture_ms"):
                max_cap_ms = max(max_cap_ms, float(bundle["max_capture_ms"]))
            if bundle.get("suggested_x_max_ms"):
                max_sugg_ms = max(max_sugg_ms, float(bundle["suggested_x_max_ms"]))
            for sh in bundle["shots"]:
                if sh["is_excluded"]:
                    continue
                all_stock.append(float(sh["stock_ms"]))
                if sh.get("t_centroid_ms") is not None:
                    all_cent.append(float(sh["t_centroid_ms"]))
                if sh["t50_ms"] is not None:
                    all_t50.append(float(sh["t50_ms"]))
                if sh.get("t90_ms") is not None:
                    all_t90.append(float(sh["t90_ms"]))
                if sh["rise_time_ms"] is not None:
                    all_rise.append(float(sh["rise_time_ms"]))
                if sh.get("has_waveform") and sh.get("interp_step_count") is not None:
                    all_steps.append(int(sh["interp_step_count"]))

    return {
        "test_case_id": int(test_case_id),
        "has_waveforms": total_wf > 0,
        "run_count": len(runs_out),
        "waveform_count": total_wf,
        "flagged_count": total_flagged,
        "fault_count": total_flagged,
        "max_capture_ms": round(max_cap_ms, 2) if max_cap_ms > 0.0 else None,
        "suggested_x_max_ms": round(max_sugg_ms, 1) if max_sugg_ms > 0.0 else None,
        "summary": {
            "mean_stock_ms": round(float(np.mean(all_stock)), 3) if all_stock else None,
            "median_stock_ms": round(float(np.median(all_stock)), 3) if all_stock else None,
            "mean_centroid_ms": round(float(np.mean(all_cent)), 3) if all_cent else None,
            "median_centroid_ms": round(float(np.median(all_cent)), 3) if all_cent else None,
            "mean_t50_ms": round(float(np.mean(all_t50)), 3) if all_t50 else None,
            "median_t50_ms": round(float(np.median(all_t50)), 3) if all_t50 else None,
            "mean_t90_ms": round(float(np.mean(all_t90)), 3) if all_t90 else None,
            "mean_rise_ms": round(float(np.mean(all_rise)), 3) if all_rise else None,
            "avg_interp_steps": round(float(np.mean(all_steps)), 2) if all_steps else None,
        },
        "runs": runs_out,
    }


def _recompute_captures_waveforms(
    capture_ids: Sequence[int],
    *,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Re-analyze stored waveform BLOBs in clean batched commits without touching stock latency."""
    uniq_caps = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq_caps:
        return {"captures": 0, "recomputed": 0, "flagged": 0, "faults": 0, "projects": 0}

    total_updated = 0
    total_flagged = 0
    touched_caps: set[int] = set()
    touched_projects: set[int] = set()

    for i in range(0, len(uniq_caps), max(1, int(batch_size))):
        chunk = uniq_caps[i : i + max(1, int(batch_size))]
        ph = ", ".join("?" for _ in chunk)
        with get_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT w.capture_id,
                       w.shot_index,
                       w.sample_count,
                       w.sample_interval_us,
                       w.encoding,
                       w.adc_blob,
                       s.id AS latency_row_id,
                       s.click_time_ms,
                       s.total_system_input_lag_ms
                FROM sat_osltt_waveform w
                LEFT JOIN sat_osltt_latency s
                       ON s.capture_id = w.capture_id AND s.shot_number = w.shot_index
                WHERE w.capture_id IN ({ph})
                ORDER BY w.capture_id ASC, w.shot_index ASC;
                """,
                chunk,
            ).fetchall()

            wf_updates = []
            lat_updates = []
            chunk_caps: set[int] = set()
            for r in rows:
                cap_id = int(r["capture_id"])
                shot_idx = int(r["shot_index"])
                decoded = decode_waveform(bytes(r["adc_blob"]), int(r["sample_count"]), str(r["encoding"]))
                stock_ms = float(r["total_system_input_lag_ms"]) if r["total_system_input_lag_ms"] is not None else None
                click_ms = float(r["click_time_ms"] or 0.0)
                analysis = analyze_waveform(
                    decoded,
                    float(r["sample_interval_us"]),
                    stock_latency_ms=stock_ms,
                    click_time_ms=click_ms,
                )
                wf_updates.append(
                    (
                        analysis.baseline_adc,
                        analysis.plateau_adc,
                        analysis.adc_min,
                        analysis.adc_max,
                        cap_id,
                        shot_idx,
                    )
                )
                if r["latency_row_id"] is not None:
                    lat_updates.append(
                        (
                            analysis.t10_ms,
                            analysis.t50_ms,
                            analysis.t90_ms,
                            analysis.t_centroid_ms,
                            analysis.rise_time_ms,
                            analysis.interp_step_count,
                            analysis.contrast_adc,
                            analysis.flags_csv,
                            int(r["latency_row_id"]),
                        )
                    )
                chunk_caps.add(cap_id)
                total_updated += 1
                if analysis.flags:
                    total_flagged += 1

            if wf_updates:
                conn.executemany(
                    """
                    UPDATE sat_osltt_waveform
                    SET baseline_adc = ?, plateau_adc = ?, adc_min = ?, adc_max = ?
                    WHERE capture_id = ? AND shot_index = ?;
                    """,
                    wf_updates,
                )
            if lat_updates:
                conn.executemany(
                    """
                    UPDATE sat_osltt_latency
                    SET t10_ms = ?, t50_ms = ?, t90_ms = ?, t_centroid_ms = ?,
                        rise_time_ms = ?, interp_step_count = ?, contrast_adc = ?, waveform_flags = ?
                    WHERE id = ?;
                    """,
                    lat_updates,
                )
            chunk_projects: set[int] = set()
            if chunk_caps:
                cph = ", ".join("?" for _ in chunk_caps)
                p_rows = conn.execute(
                    f"""
                    SELECT DISTINCT tc.project_id
                    FROM lnk_run_capture lrc
                    JOIN test_run tr ON tr.id = lrc.test_run_id
                    JOIN test_case tc ON tc.id = tr.test_case_id
                    WHERE lrc.capture_id IN ({cph});
                    """,
                    sorted(chunk_caps),
                ).fetchall()
                for pr in p_rows:
                    pid_i = int(pr["project_id"])
                    chunk_projects.add(pid_i)
                    touched_projects.add(pid_i)
                    _touch_project(conn, pid_i)
                touched_caps.update(chunk_caps)
        if chunk_caps:
            _mark_services_mutation(
                affected_project_ids=chunk_projects,
                evicted_capture_ids=chunk_caps,
            )

    return {
        "captures": len(touched_caps),
        "recomputed": total_updated,
        "flagged": total_flagged,
        "faults": total_flagged,
        "projects": len(touched_projects),
    }


def recompute_run_waveforms(test_run_id: int) -> dict[str, Any]:
    """Re-analyze stored waveform BLOBs for a run and update derived columns without touching stock latency."""
    with get_connection() as conn:
        run_row = conn.execute(
            "SELECT test_case_id FROM test_run WHERE id = ?;",
            (int(test_run_id),),
        ).fetchone()
        if not run_row:
            raise ValueError(f"Test run #{test_run_id} not found.")
        cap_ids = [
            int(r[0])
            for r in conn.execute(
                """
                SELECT DISTINCT w.capture_id
                FROM lnk_run_capture lrc
                JOIN sat_osltt_waveform w ON w.capture_id = lrc.capture_id
                WHERE lrc.test_run_id = ?;
                """,
                (int(test_run_id),),
            ).fetchall()
        ]
    res = _recompute_captures_waveforms(cap_ids)
    return {"run_id": int(test_run_id), **res}


def recompute_case_waveforms(test_case_id: int) -> dict[str, Any]:
    """Re-analyze all stored waveform BLOBs across all runs of a test case without touching stock latency."""
    with get_connection() as conn:
        tc_row = conn.execute("SELECT id FROM test_case WHERE id = ?;", (int(test_case_id),)).fetchone()
        if not tc_row:
            raise ValueError(f"Test case #{test_case_id} not found.")
        cap_ids = [
            int(r[0])
            for r in conn.execute(
                """
                SELECT DISTINCT w.capture_id
                FROM test_run tr
                JOIN lnk_run_capture lrc ON lrc.test_run_id = tr.id
                JOIN sat_osltt_waveform w ON w.capture_id = lrc.capture_id
                WHERE tr.test_case_id = ?;
                """,
                (int(test_case_id),),
            ).fetchall()
        ]
    res = _recompute_captures_waveforms(cap_ids)
    return {"test_case_id": int(test_case_id), **res}


def recompute_all_waveforms(*, batch_size: int = 16) -> dict[str, Any]:
    """Re-analyze every capture with rows in sat_osltt_waveform in clean batched commits."""
    with get_connection() as conn:
        cap_ids = [
            int(r[0])
            for r in conn.execute(
                "SELECT DISTINCT capture_id FROM sat_osltt_waveform ORDER BY capture_id ASC;"
            ).fetchall()
        ]
    return _recompute_captures_waveforms(cap_ids, batch_size=batch_size)


def attach_raw_osltt_waveforms_to_run(
    test_run_id: int,
    raw_bytes: bytes,
    filename: str = "",
) -> dict[str, Any]:
    """Attach raw ADC traces from an official `*-RAW-OSLTT.csv` file onto an existing historical OSLTT run."""
    raw_shots = parse_osltt_raw_csv(raw_bytes, filename=filename)
    touched_caps: set[int] = set()
    proj_id: int | None = None
    attached = 0

    with get_connection() as conn:
        run_row = conn.execute(
            "SELECT test_case_id FROM test_run WHERE id = ?;",
            (int(test_run_id),),
        ).fetchone()
        if not run_row:
            raise ValueError(f"Test run #{test_run_id} not found.")
        proj_id = _project_id_for_case(conn, int(run_row["test_case_id"]))

        lat_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT s.id, s.capture_id, s.shot_number, s.click_time_ms, s.total_system_input_lag_ms
                FROM lnk_run_capture lrc
                JOIN sat_osltt_latency s ON s.capture_id = lrc.capture_id
                WHERE lrc.test_run_id = ?
                ORDER BY s.shot_number ASC, s.id ASC;
                """,
                (int(test_run_id),),
            ).fetchall()
        ]
        if not lat_rows:
            raise ValueError("This run has no OSLTT latency shots to attach waveforms to.")

        paired = _pair_raw_shots_to_measurements(lat_rows, raw_shots)
        if not paired:
            raise ValueError("Could not align any shots in the raw OSLTT CSV to this run.")

        lat_by_sn = {int(r["shot_number"]): r for r in lat_rows}
        wf_inserts = []
        lat_updates = []
        for wf in paired:
            sn = int(wf["shot_index"])
            lr = lat_by_sn.get(sn)
            if not lr:
                continue
            cap_id = int(lr["capture_id"])
            samps = wf["samples"]
            dt_us = float(wf["sample_interval_us"])
            click_ms = float(lr.get("click_time_ms") or 0.0)
            stock_ms = float(lr["total_system_input_lag_ms"])
            blob = encode_waveform(samps)
            analysis = analyze_waveform(samps, dt_us, stock_latency_ms=stock_ms, click_time_ms=click_ms)
            wf_inserts.append(
                (
                    cap_id,
                    sn,
                    len(samps),
                    dt_us,
                    analysis.baseline_adc,
                    analysis.plateau_adc,
                    analysis.adc_min,
                    analysis.adc_max,
                    WAVEFORM_ENCODING,
                    sqlite3.Binary(blob),
                )
            )
            lat_updates.append(
                (
                    analysis.t10_ms,
                    analysis.t50_ms,
                    analysis.t90_ms,
                    analysis.t_centroid_ms,
                    analysis.rise_time_ms,
                    analysis.interp_step_count,
                    analysis.contrast_adc,
                    analysis.flags_csv,
                    int(lr["id"]),
                )
            )
            touched_caps.add(cap_id)
            attached += 1

        if wf_inserts:
            conn.executemany(
                """
                INSERT OR REPLACE INTO sat_osltt_waveform (
                    capture_id, shot_index, sample_count, sample_interval_us,
                    baseline_adc, plateau_adc, adc_min, adc_max, encoding, adc_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                wf_inserts,
            )
        if lat_updates:
            conn.executemany(
                """
                UPDATE sat_osltt_latency
                SET t10_ms = ?, t50_ms = ?, t90_ms = ?, t_centroid_ms = ?,
                    rise_time_ms = ?, interp_step_count = ?, contrast_adc = ?, waveform_flags = ?
                WHERE id = ?;
                """,
                lat_updates,
            )
        if attached > 0 and proj_id is not None:
            _touch_project(conn, proj_id)

    if attached > 0:
        _mark_services_mutation(
            affected_project_ids=[proj_id] if proj_id is not None else [],
            evicted_capture_ids=touched_caps,
        )
    return {"run_id": int(test_run_id), "attached": attached, "total_shots": len(lat_rows)}


def _ingest_presentmon_parsed_conn(
    conn: sqlite3.Connection,
    test_case_id: int,
    proj_id: int,
    parsed: dict[str, Any],
    *,
    filename: str,
    title: str = "",
    note: str = "",
    run_id: int | None = None,
    ingest_method: str = "FILE_IMPORT",
    process_snapshot: CaptureProcessSnapshot | dict[str, Any] | None = None,
    sc_telemetry: Any = None,
    hwinfo_telemetry: Any = None,
    run_environment: dict[str, Any] | None = None,
    hardware_snapshot: Mapping[str, Any] | str | None = None,
) -> tuple[int, list[int]]:
    """Persist a parsed PresentMon capture + all satellites and link to a test run inside an open transaction."""
    file_hash = parsed["file_hash"]
    capture_id, created = _get_or_create_capture(conn, "PRESENTMON", file_hash, filename, ingest_method)
    if created:
        _upsert_row(conn, "sat_pm_hw_telemetry", {"capture_id": capture_id, **parsed["hw_telemetry"]})
        pm_ft_cols = set(table_columns(conn, "sat_pm_frametime"))
        pm_ft_row = {
            "capture_id": capture_id,
            **{k: v for k, v in parsed["frametime"].items() if (not pm_ft_cols or k in pm_ft_cols)},
        }
        _upsert_row(conn, "sat_pm_frametime", pm_ft_row)
        _persist_frametime_series_conn(conn, capture_id, parsed.get("frametime_series"))
        if parsed["latency_samples"]:
            write_pm_latency_rows(conn, capture_id, parsed["latency_samples"])
        if parsed.get("pso_events"):
            save_pm_pso_series(
                conn,
                capture_id,
                parsed["pso_events"],
                summary=parsed.get("pso_summary"),
            )

    if sc_telemetry is not None:
        _persist_sc_telemetry_conn(conn, capture_id, sc_telemetry)
    if hwinfo_telemetry is not None:
        _persist_hwinfo_telemetry_conn(conn, capture_id, hwinfo_telemetry)
    eff_run_env = dict(run_environment) if isinstance(run_environment, dict) else None
    pm_runtime = str((parsed.get("frametime") or {}).get("present_runtime") or "").strip() or None
    if eff_run_env is not None and not str(eff_run_env.get("graphics_api") or "").strip() and pm_runtime:
        fb_api = classify_graphics_api([], pm_runtime=pm_runtime).get("graphics_api")
        if fb_api:
            eff_run_env["graphics_api"] = fb_api
    elif eff_run_env is None and pm_runtime:
        fb_api = classify_graphics_api([], pm_runtime=pm_runtime).get("graphics_api")
        if fb_api:
            eff_run_env = {"graphics_api": fb_api, "capture_source": "presentmon"}
    if eff_run_env is not None:
        _persist_run_environment_conn(conn, capture_id, eff_run_env)

    return _finalize_run_capture(
        conn,
        test_case_id,
        proj_id,
        "PRESENTMON",
        capture_id,
        run_id=run_id,
        filename=filename,
        title=title,
        note=note,
        process_snapshot=process_snapshot,
        hardware_snapshot=hardware_snapshot,
    )


def import_presentmon_bytes(
    test_case_id: int,
    raw_bytes: bytes,
    filename: str,
    title: str = "",
    note: str = "",
    run_id: int | None = None,
    ingest_method: str = "FILE_IMPORT",
    process_snapshot: CaptureProcessSnapshot | dict[str, Any] | None = None,
    sc_telemetry: Any = None,
    hwinfo_telemetry: Any = None,
    run_environment: dict[str, Any] | None = None,
    hardware_snapshot: Mapping[str, Any] | str | None = None,
) -> int:
    parsed = parse_presentmon_csv(raw_bytes, filename=filename)

    with get_connection() as conn:
        test_case_id, proj_id = _resolve_case_and_project(conn, test_case_id, run_id)
        saved_run_id, deleted_caps = _ingest_presentmon_parsed_conn(
            conn,
            test_case_id,
            proj_id,
            parsed,
            filename=filename,
            title=title,
            note=note,
            run_id=run_id,
            ingest_method=ingest_method,
            process_snapshot=process_snapshot,
            sc_telemetry=sc_telemetry,
            hwinfo_telemetry=hwinfo_telemetry,
            run_environment=run_environment,
            hardware_snapshot=hardware_snapshot,
        )
    _mark_services_mutation(affected_project_ids=[proj_id], evicted_capture_ids=deleted_caps)
    return saved_run_id


def _lookup_application_by_exe_conn(conn: sqlite3.Connection, exe_name: str) -> dict[str, Any] | None:
    """Case-insensitive executable_name lookup against `application` (matching exact `.exe` filename)."""
    target = Path(str(exe_name or "").strip()).name.lower()
    if not target:
        return None
    row = conn.execute(
        """
        SELECT id, title, executable_name
        FROM application
        WHERE executable_name IS NOT NULL AND LOWER(TRIM(executable_name)) = ?
        ORDER BY id ASC
        LIMIT 1;
        """,
        (target,),
    ).fetchone()
    if row is not None:
        return dict(row)
    # Fallback: match if a legacy row stored a full path whose basename equals target
    for cand in conn.execute(
        "SELECT id, title, executable_name FROM application WHERE executable_name IS NOT NULL ORDER BY id ASC;"
    ).fetchall():
        if Path(str(cand["executable_name"] or "").strip()).name.lower() == target:
            return dict(cand)
    return None


def _resolve_default_rig_ids_conn(
    conn: sqlite3.Connection,
    run_environment: Mapping[str, Any] | None = None,
) -> tuple[int | None, int | None, int | None]:
    """Resolve active/default `(system_profile_id, operating_system_id, display_id)` without fabricating rows."""
    env = run_environment if isinstance(run_environment, Mapping) else {}

    # 1. System profile (prefer matching observed GPU/CPU, else most recent configured rig)
    sp_rows = [dict(r) for r in conn.execute("SELECT id, cpu, gpu FROM system_profile ORDER BY id DESC;").fetchall()]
    sp_id: int | None = None
    if sp_rows:
        obs_gpu = str(env.get("gpu_name") or "").strip().lower()
        obs_cpu = str(env.get("cpu_name") or "").strip().lower()
        for r in sp_rows:
            g = str(r.get("gpu") or "").strip().lower()
            c = str(r.get("cpu") or "").strip().lower()
            if obs_gpu and g and (obs_gpu in g or g in obs_gpu):
                if not obs_cpu or not c or obs_cpu in c or c in obs_cpu:
                    sp_id = int(r["id"])
                    break
        if sp_id is None:
            sp_id = int(sp_rows[0]["id"])

    # 2. Operating system (most recent configured OS if any)
    os_row = conn.execute("SELECT id FROM operating_system ORDER BY id DESC LIMIT 1;").fetchone()
    os_id = int(os_row["id"]) if os_row is not None else None

    # 3. Display: deterministic two-tier physical capability + EDID friendly name matcher (never assigns incompatible monitor)
    disp_rows = [
        dict(r)
        for r in conn.execute(
            "SELECT id, model, max_resolution_w, max_resolution_h, max_refresh_rate FROM display ORDER BY id ASC;"
        ).fetchall()
    ]
    obs_w, obs_h = parse_resolution(env.get("display_resolution"))
    obs_hz_raw = env.get("display_refresh_hz")
    try:
        obs_hz = float(obs_hz_raw) if obs_hz_raw not in (None, "") else None
    except (TypeError, ValueError):
        obs_hz = None
    friendly_disp = (
        str(env.get("display_friendly_name") or "").strip()
        or str(env.get("display_name") or "").strip()
        or None
    )
    disp_id = match_registered_display(
        disp_rows,
        obs_width=obs_w,
        obs_height=obs_h,
        obs_hz=obs_hz,
        friendly_device_name=friendly_disp,
    )

    return sp_id, os_id, disp_id


def finalize_quick_capture_run(
    *,
    project_id: int,
    exe_name: str,
    exe_path: str | None = None,
    raw_bytes: bytes | None = None,
    filename: str = "",
    ingest_method: str = "FOLDER_WATCH",
    process_snapshot: CaptureProcessSnapshot | dict[str, Any] | None = None,
    sc_telemetry: Any = None,
    hwinfo_telemetry: Any = None,
    run_environment: dict[str, Any] | None = None,
    hardware_snapshot: Mapping[str, Any] | str | None = None,
    rich_telemetry: Mapping[str, Any] | None = None,
    vrr_enabled: bool | None = None,
    title: str = "",
    note: str = "",
    version_reader: Callable[[str], Mapping[str, Any]] | None = None,
    _post_case_hook: Callable[[sqlite3.Connection, int], None] | None = None,
) -> dict[str, Any] | None:
    """Atomically finalize a Stage 1 Quick-Capture session inside a single SQLite transaction.

    Zero-orphan guarantee:
    - If `raw_bytes` is empty or yields 0 valid frames, returns `None` without touching SQLite.
    - Inside one atomic transaction:
      1. Looks up `exe_name` case-insensitively in `application`; if absent, auto-registers it
         with Win32 display metadata (`ProductName` -> `FileDescription` -> stem) and exact `.exe` key.
      2. Resolves observable metadata only (active rig/HW config, display resolution/refresh/VRR,
         GPU driver, exe version, rich telemetry scene) via `build_quick_capture_case_spec(...)`,
         leaving unobservable fields (`preset`, `v_sync`, `pipeline`, `app_settings`) honestly `NULL`/empty.
      3. Inserts the new `test_case` with `created_via = 'quick_capture'`.
      4. Ingests and attaches the PresentMon capture (`sat_pm_frame_series`, `sat_pm_pso_series`,
         HWiNFO, Star Citizen telemetry, host environment) to that newly created case.
    - Any exception inside the transaction rolls back everything cleanly.
    """
    if not raw_bytes:
        return None
    clean_exe = Path(str(exe_name or "").strip()).name
    if not clean_exe:
        raise ValueError("Executable name is required to finalize a quick capture.")

    eff_filename = filename.strip() or f"quick_{Path(clean_exe).stem}.csv"
    try:
        parsed = parse_presentmon_csv(raw_bytes, filename=eff_filename)
    except ValueError as exc:
        msg_low = str(exc).lower()
        if "no valid frame" in msg_low or "is empty" in msg_low:
            return None
        raise
    total_frames = int((parsed.get("frametime") or {}).get("total_frames") or 0)
    if total_frames <= 0:
        return None

    meta = extract_exe_metadata(exe_path, clean_exe, version_reader=version_reader)
    rich_meta = extract_rich_telemetry_for_quick_capture(
        exe_name=meta["exe_name"],
        sc_telemetry=sc_telemetry,
        rich_telemetry=rich_telemetry,
    )

    pid = int(project_id)
    app_created = False
    scene_created = False
    version_created = False
    deleted_caps: list[int] = []

    with get_connection() as conn:
        proj_row = conn.execute("SELECT id, name FROM project WHERE id = ?;", (pid,)).fetchone()
        if not proj_row:
            raise ValueError(f"Project #{pid} does not exist.")

        # 1. Lookup or auto-register application (case-insensitive by exact `.exe` filename)
        existing_app = _lookup_application_by_exe_conn(conn, meta["exe_name"])
        if existing_app is not None:
            app_id = int(existing_app["id"])
            app_title = str(existing_app["title"])
        else:
            app_title = str(meta["display_name"] or meta["exe_name"])
            app_slug = _unique_table_slug(
                conn,
                "application",
                slugify_catalog_key(app_title, fallback="app"),
            )
            app_id = _upsert_row(
                conn,
                "application",
                {
                    "title": app_title,
                    "executable_name": meta["exe_name"],
                    "version": None,
                    "slug": app_slug,
                },
                None,
            )
            app_created = True

        # 2. Resolve observable metadata & build honest quick-capture case spec
        sp_id, os_id, disp_id = _resolve_default_rig_ids_conn(conn, run_environment)
        env = run_environment if isinstance(run_environment, Mapping) else {}
        spec = build_quick_capture_case_spec(
            project_id=pid,
            app_id=app_id,
            hw_config_id=sp_id,
            operating_system_id=os_id,
            display_id=disp_id,
            resolution=env.get("display_resolution"),
            refresh_hz=env.get("display_refresh_hz"),
            vrr_enabled=vrr_enabled,
            app_version=meta.get("app_version"),
            gpu_driver_version=env.get("gpu_driver_version"),
            rich_telemetry=rich_meta,
        )

        # Optional application_version from observed exe/rich metadata
        app_version_id: int | None = None
        if spec.get("app_version"):
            v_lbl = str(spec["app_version"]).strip()
            v_row = conn.execute(
                "SELECT id FROM application_version WHERE application_id = ? AND LOWER(version_label) = LOWER(?) LIMIT 1;",
                (app_id, v_lbl),
            ).fetchone()
            if v_row is not None:
                app_version_id = int(v_row["id"])
            else:
                app_version_id = _upsert_row(
                    conn,
                    "application_version",
                    {"application_id": app_id, "version_label": v_lbl, "release_notes": None},
                    None,
                )
                version_created = True

        # Optional application_scene from rich telemetry (e.g., Star Citizen location)
        scene_id: int | None = None
        if spec.get("scene"):
            sc_name = str(spec["scene"]).strip()
            sc_row = conn.execute(
                "SELECT id FROM application_scene WHERE application_id = ? AND LOWER(name) = LOWER(?) LIMIT 1;",
                (app_id, sc_name),
            ).fetchone()
            if sc_row is not None:
                scene_id = int(sc_row["id"])
            else:
                sc_slug = _unique_table_slug(
                    conn,
                    "application_scene",
                    slugify_catalog_key(sc_name, fallback="scene"),
                    parent_col="application_id",
                    parent_id=app_id,
                )
                scene_id = _upsert_row(
                    conn,
                    "application_scene",
                    {
                        "application_id": app_id,
                        "name": sc_name,
                        "slug": sc_slug,
                        "load_profile": None,
                        "route_notes": None,
                    },
                    None,
                )
                scene_created = True

        # 3. Insert test_case atomically (honest NULLs on unobservable fields, created_via='quick_capture')
        tc_cols = set(table_columns(conn, "test_case"))
        case_fields: dict[str, Any] = {
            "project_id": pid,
            "application_id": app_id,
            "application_version_id": app_version_id,
            "application_preset_id": None,
            "scene_id": scene_id,
            "setting_overrides_json": "{}",
            "operating_system_id": spec["operating_system_id"],
            "system_profile_id": spec["system_profile_id"],
            "gpu_driver_version": spec["gpu_driver_version"],
            "display_id": spec["display_id"],
            "peripheral_id": None,
            "tested_resolution_w": spec["tested_resolution_w"],
            "tested_resolution_h": spec["tested_resolution_h"],
            "tested_refresh_rate_hz": spec["tested_refresh_rate_hz"],
            "tested_v_sync_condition": None,
            "tested_v_sync_provider": None,
            "tested_vrr_condition": spec["tested_vrr_condition"],
            "tested_framerate_cap": None,
            "tested_framerate_cap_provider": None,
            "input_stimulus": None,
            "input_action": None,
            "tech_stack_key": "",
            "status": "IN-PROGRESS",
        }
        if "is_baseline" in tc_cols:
            case_fields["is_baseline"] = 0
        if "created_via" in tc_cols:
            case_fields["created_via"] = CREATED_VIA_QUICK_CAPTURE
        if "updated_at" in tc_cols:
            case_fields["updated_at"] = _now_iso()

        case_id = _upsert_row(conn, "test_case", case_fields, None)

        if _post_case_hook is not None:
            _post_case_hook(conn, case_id)

        # 4. Ingest PresentMon capture + all satellites + attach run in the SAME atomic transaction
        saved_run_id, deleted_caps = _ingest_presentmon_parsed_conn(
            conn,
            case_id,
            pid,
            parsed,
            filename=eff_filename,
            title=title,
            note=note,
            run_id=None,
            ingest_method=ingest_method,
            process_snapshot=process_snapshot,
            sc_telemetry=sc_telemetry,
            hwinfo_telemetry=hwinfo_telemetry,
            run_environment=run_environment,
            hardware_snapshot=hardware_snapshot,
        )

    _mark_services_mutation(
        ref_data_changed=(app_created or scene_created or version_created),
        affected_project_ids=[pid],
        evicted_capture_ids=deleted_caps,
    )
    return {
        "project_id": pid,
        "application_id": app_id,
        "app_created": app_created,
        "app_title": app_title,
        "exe_name": meta["exe_name"],
        "case_id": case_id,
        "run_id": saved_run_id,
        "scene_id": scene_id,
        "scene_name": spec.get("scene"),
        "app_version_id": app_version_id,
        "app_version": spec.get("app_version"),
        "created_via": CREATED_VIA_QUICK_CAPTURE,
        "total_frames": total_frames,
    }


def import_capframex_bytes(
    run_id: int,
    raw_bytes: bytes,
    filename: str,
    ingest_method: str = "FILE_IMPORT",
) -> None:
    parsed = parse_capframex_json(raw_bytes, filename)
    capture_hash = parsed["capture_hash"]

    with get_connection() as conn:
        run_row = conn.execute("SELECT test_case_id FROM test_run WHERE id = ?;", (run_id,)).fetchone()
        if not run_row:
            raise ValueError("Test run not found.")
        tc_id = int(run_row["test_case_id"])
        proj_id = _project_id_for_case(conn, tc_id)

        capture_id, created = _get_or_create_capture(conn, "CAPFRAMEX", capture_hash, filename, ingest_method)
        if created:
            hw_row = {k: v for k, v in parsed["hw_telemetry"].items() if k != "avg_vram_used_gb"}
            _upsert_row(conn, "sat_cfx_hw_telemetry", {"capture_id": capture_id, **hw_row})
            cfx_ft_cols = set(table_columns(conn, "sat_cfx_frametime"))
            cfx_ft_row = {
                "capture_id": capture_id,
                **{k: v for k, v in parsed["frametime"].items() if (not cfx_ft_cols or k in cfx_ft_cols)},
            }
            _upsert_row(conn, "sat_cfx_frametime", cfx_ft_row)
            _persist_frametime_series_conn(conn, capture_id, parsed.get("frametime_series"))
            lat_rows = parsed.get("latency_samples")
            if lat_rows:
                write_cfx_latency_rows(conn, capture_id, lat_rows)
            elif parsed["pc_latency_samples"]:
                write_cfx_latency_rows(
                    conn,
                    capture_id,
                    [
                        {"frame_idx": idx, "pc_latency_ms": val, "is_excluded": 0}
                        for idx, val in parsed["pc_latency_samples"]
                    ],
                )

        _saved_run_id, deleted_caps = _finalize_run_capture(
            conn,
            tc_id,
            proj_id,
            "CAPFRAMEX",
            capture_id,
            run_id=run_id,
            filename=filename,
        )
    _mark_services_mutation(
        affected_project_ids=[proj_id] if proj_id is not None else [],
        evicted_capture_ids=deleted_caps,
    )


def set_sample_excluded(source_system: str, sample_row_id: int, is_excluded: bool) -> None:
    set_samples_excluded_batch(source_system, [sample_row_id], is_excluded)


def set_samples_excluded_batch(source_system: str, sample_row_ids: list[int], is_excluded: bool) -> int:
    t0 = time.perf_counter()
    src_u = source_system.upper()
    if src_u not in ("OSLTT", "PRESENTMON", "CAPFRAMEX"):
        raise ValueError(f"Unsupported sample source_system: {source_system}")
    ids = [int(i) for i in sample_row_ids]
    if not ids:
        return 0
    chunk_size = 500
    updated_total = 0
    touched_projects: set[int] = set()
    touched_captures: set[int] = set()
    with get_connection() as conn:
        if src_u == "OSLTT":
            table = _SOURCE_SAMPLE_TABLE["OSLTT"]
            for i in range(0, len(ids), chunk_size):
                chunk = ids[i : i + chunk_size]
                placeholders = ", ".join("?" for _ in chunk)
                cur = conn.execute(
                    f"UPDATE {table} SET is_excluded = ? WHERE id IN ({placeholders});",
                    (int(is_excluded), *chunk),
                )
                updated_total += int(cur.rowcount)
                cap_rows = conn.execute(
                    f"SELECT DISTINCT capture_id FROM {table} WHERE id IN ({placeholders});",
                    chunk,
                ).fetchall()
                touched_captures.update(int(r[0]) for r in cap_rows)
                proj_rows = conn.execute(
                    f"""
                    SELECT DISTINCT tc.project_id
                    FROM {table} s
                    JOIN lnk_run_capture lrc ON lrc.capture_id = s.capture_id
                    JOIN test_run tr ON tr.id = lrc.test_run_id
                    JOIN test_case tc ON tc.id = tr.test_case_id
                    WHERE s.id IN ({placeholders});
                    """,
                    chunk,
                ).fetchall()
                touched_projects.update(int(r["project_id"]) for r in proj_rows)
        else:
            by_cap: dict[int, list[int]] = defaultdict(list)
            for s_rid in ids:
                cap_id, frame_idx = split_frame_sample_id(s_rid)
                by_cap[cap_id].append(frame_idx)
            updater = update_pm_frame_exclusions if src_u == "PRESENTMON" else update_cfx_frame_exclusions
            for cap_id, frame_indices in by_cap.items():
                n_upd = updater(conn, cap_id, frame_indices, bool(is_excluded))
                if n_upd > 0:
                    updated_total += n_upd
                    touched_captures.add(cap_id)
            if touched_captures:
                cap_list = sorted(touched_captures)
                for i in range(0, len(cap_list), chunk_size):
                    chunk = cap_list[i : i + chunk_size]
                    placeholders = ", ".join("?" for _ in chunk)
                    proj_rows = conn.execute(
                        f"""
                        SELECT DISTINCT tc.project_id
                        FROM lnk_run_capture lrc
                        JOIN test_run tr ON tr.id = lrc.test_run_id
                        JOIN test_case tc ON tc.id = tr.test_case_id
                        WHERE lrc.capture_id IN ({placeholders});
                        """,
                        chunk,
                    ).fetchall()
                    touched_projects.update(int(r["project_id"]) for r in proj_rows)
        for pid in touched_projects:
            _touch_project(conn, pid)
    _mark_services_mutation(
        affected_project_ids=touched_projects,
        evicted_capture_ids=touched_captures,
    )
    log_slow_operation(
        "set_samples_excluded_batch",
        (time.perf_counter() - t0) * 1000.0,
        detail=f"src={source_system} n={len(ids)} updated={updated_total}",
    )
    return updated_total


def run_exists(run_id: int) -> bool:
    with get_connection() as conn:
        row = conn.execute("SELECT 1 FROM test_run WHERE id = ?;", (int(run_id),)).fetchone()
        return row is not None


def get_suppressed_warnings(project_id: int, author_id: str | None = None) -> set[str]:
    """Return suppressed warning codes for ``(project_id, author_id)`` (presentation-only)."""
    with get_connection() as conn:
        return _get_suppressed_warnings_conn(conn, int(project_id), author_id)


def set_warning_suppressed(
    project_id: int,
    author_id: str | None,
    warning_code: str,
    suppressed: bool,
) -> set[str]:
    """Persist a single warning suppression toggle for ``(project_id, author_id)`` and return the updated set."""
    with get_connection() as conn:
        _set_warning_suppressed_conn(conn, int(project_id), author_id, warning_code, bool(suppressed))
        return _get_suppressed_warnings_conn(conn, int(project_id), author_id)


def reset_suppressed_warnings(project_id: int, author_id: str | None = None) -> set[str]:
    """Unmute all warnings for ``(project_id, author_id)`` and return the empty set."""
    with get_connection() as conn:
        _reset_suppressed_warnings_conn(conn, int(project_id), author_id)
        return _get_suppressed_warnings_conn(conn, int(project_id), author_id)


def update_run_note(capture_id: int, note: str | None) -> dict[str, Any]:
    """Atomically update ``test_run.note`` (and ``updated_at``) and invalidate affected caches."""
    with get_connection() as conn:
        res = _update_run_note_conn(conn, int(capture_id), note)
    pid = res.get("project_id")
    _mark_services_mutation(affected_project_ids=[int(pid)] if pid is not None else None)
    return res


def reassign_run_to_case(capture_id: int, target_case_id: int) -> dict[str, Any]:
    """Atomically move a logical run (and all linked companion captures) to ``target_case_id``."""
    t0 = time.perf_counter()
    with get_connection() as conn:
        receipt = _reassign_run_to_case_conn(conn, int(capture_id), int(target_case_id))
    if not receipt.get("noop"):
        proj_ids = {
            int(p)
            for p in (receipt.get("source_project_id"), receipt.get("target_project_id"))
            if p is not None
        }
        _mark_services_mutation(affected_project_ids=proj_ids)
        log_slow_operation(
            "reassign_run_to_case",
            (time.perf_counter() - t0) * 1000.0,
            detail=f"run={capture_id} {receipt['source_case_id']}->{receipt['target_case_id']}",
        )
    return receipt


def undo_run_reassignment(receipt: Mapping[str, Any] | None) -> dict[str, Any]:
    """Atomically revert a prior ``reassign_run_to_case()`` receipt and invalidate affected caches."""
    with get_connection() as conn:
        res = _undo_run_reassignment_conn(conn, receipt)
    if res.get("undone"):
        _mark_services_mutation(affected_project_ids=res.get("affected_project_ids") or [])
    return res


def delete_test_run(run_id: int) -> None:
    t0 = time.perf_counter()
    proj_id: int | None = None
    deleted_caps: list[int] = []
    with get_connection() as conn:
        run_row = conn.execute("SELECT test_case_id FROM test_run WHERE id = ?;", (run_id,)).fetchone()
        if run_row:
            proj_id = _project_id_for_case(conn, int(run_row["test_case_id"]))
        cand_caps = [
            int(r[0])
            for r in conn.execute(
                "SELECT capture_id FROM lnk_run_capture WHERE test_run_id = ?;",
                (run_id,),
            ).fetchall()
        ]
        conn.execute("DELETE FROM test_run WHERE id = ?;", (run_id,))
        deleted_caps = _cleanup_orphan_captures(conn, cand_caps)
        if proj_id is not None:
            _touch_project(conn, proj_id)
    _mark_services_mutation(
        affected_project_ids=[proj_id] if proj_id is not None else [],
        evicted_capture_ids=deleted_caps,
        ref_data_changed=True,
    )
    log_slow_operation(
        "delete_test_run",
        (time.perf_counter() - t0) * 1000.0,
        detail=f"run_id={run_id} deleted_caps={len(deleted_caps)}",
    )


def get_test_case_brief(test_case_id: int) -> dict[str, Any] | None:
    """Fetch a lightweight v2 test_case dict (including tech_stack and project defaults) for live capture."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT tc.*,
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
                   os.version AS os_version,
                   p.name AS project_name,
                   p.target_runs_per_case,
                   p.min_valid_shots_per_run,
                   p.target_ci_moe_ms AS project_target_ci_moe_ms,
                   p.ci_target_mode AS project_ci_target_mode,
                   p.ci_target_pct AS project_ci_target_pct,
                   p.require_restart_between_cases,
                   p.block_queue_by_scene,
                   p.target_game_exe,
                   (SELECT COUNT(*) FROM test_run tr WHERE tr.test_case_id = tc.id) AS run_count
            FROM test_case tc
            JOIN application a ON a.id = tc.application_id
            LEFT JOIN application_version av ON av.id = tc.application_version_id
            LEFT JOIN application_presets ap ON ap.id = tc.application_preset_id
            LEFT JOIN application_scene sc ON sc.id = tc.scene_id
            LEFT JOIN system_profile sp ON sp.id = tc.system_profile_id
            LEFT JOIN operating_system os ON os.id = tc.operating_system_id
            LEFT JOIN display d ON d.id = tc.display_id
            JOIN project p ON p.id = tc.project_id
            WHERE tc.id = ?;
            """,
            (int(test_case_id),),
        ).fetchone()
        if not row:
            return None
        tc = dict(row)
        _attach_component_profiles_summary(tc, _get_test_case_profiles_conn(conn, int(test_case_id)))
        stacks = _load_tech_stacks_for_cases(conn, [int(test_case_id)])
        _attach_stack_summary(tc, stacks.get(int(test_case_id), []))
        return tc


def get_test_case_brief_with_siblings(
    test_case_id: int,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Fetch the target case brief alongside lightweight same-project/same-app sibling briefs.

    Hot-path safe: reads strictly metadata tables (never touches cold series/waveform BLOBs)
    so the Live Capture Overlay can compute sibling-aware titles and ordered pills identically
    to the Workbench Case Identity Header.
    """
    tid = int(test_case_id)
    with get_connection() as conn:
        anchor = conn.execute(
            "SELECT project_id, application_id FROM test_case WHERE id = ?;",
            (tid,),
        ).fetchone()
        if not anchor:
            return None, []
        pid = int(anchor["project_id"])
        aid = int(anchor["application_id"])
        rows = conn.execute(
            """
            SELECT tc.*,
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
                   os.version AS os_version,
                   p.name AS project_name,
                   p.target_runs_per_case,
                   p.min_valid_shots_per_run,
                   p.target_ci_moe_ms AS project_target_ci_moe_ms,
                   p.ci_target_mode AS project_ci_target_mode,
                   p.ci_target_pct AS project_ci_target_pct,
                   p.require_restart_between_cases,
                   p.block_queue_by_scene,
                   p.target_game_exe,
                   (SELECT COUNT(*) FROM test_run tr WHERE tr.test_case_id = tc.id) AS run_count
            FROM test_case tc
            JOIN application a ON a.id = tc.application_id
            LEFT JOIN application_version av ON av.id = tc.application_version_id
            LEFT JOIN application_presets ap ON ap.id = tc.application_preset_id
            LEFT JOIN application_scene sc ON sc.id = tc.scene_id
            LEFT JOIN system_profile sp ON sp.id = tc.system_profile_id
            LEFT JOIN operating_system os ON os.id = tc.operating_system_id
            LEFT JOIN display d ON d.id = tc.display_id
            JOIN project p ON p.id = tc.project_id
            WHERE tc.project_id = ? AND tc.application_id = ?
            ORDER BY tc.id ASC;
            """,
            (pid, aid),
        ).fetchall()
        if not rows:
            return None, []

        all_cids = [int(r["id"]) for r in rows]
        stacks_by_case = _load_tech_stacks_for_cases(conn, all_cids)
        profiles_by_case = _get_profiles_for_cases_conn(conn, all_cids)

        siblings: list[dict[str, Any]] = []
        target_brief: dict[str, Any] | None = None
        for r in rows:
            tc = dict(r)
            cid = int(tc["id"])
            _attach_component_profiles_summary(tc, profiles_by_case.get(cid, {}))
            _attach_stack_summary(tc, stacks_by_case.get(cid, []))
            siblings.append(tc)
            if cid == tid:
                target_brief = tc
        return target_brief, siblings


def get_db_status_summary() -> dict[str, Any]:
    """Return lightweight SQLite journal mode and valid latency sample count for the bottom status bar."""
    with get_connection() as conn:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).upper()
        osltt_n = int(conn.execute("SELECT COUNT(*) FROM sat_osltt_latency WHERE is_excluded = 0;").fetchone()[0])
        pm_n = get_pm_frame_count(conn, valid_only=True)
        cfx_n = get_cfx_frame_count(conn, valid_only=True)
    return {
        "journal_mode": mode,
        "sample_count": osltt_n + pm_n + cfx_n,
        "osltt_samples": osltt_n,
        "pm_samples": pm_n,
        "cfx_samples": cfx_n,
    }


def get_db_storage_stats() -> dict[str, Any]:
    """Return active DB footprint, reclaimable freelist space, and compressed series counts."""
    return get_database_storage_stats()


def compact_database() -> dict[str, Any]:
    """Checkpoint WAL, run SQLite VACUUM, clear caches, and return before/after sizes."""
    invalidate_summary_cache()
    res = compact_database_file()
    invalidate_summary_cache()
    return res


# ============================================================================
# Stage 2: Quick-Capture Duplicate Cluster Triage (Merge / Differentiate / Dismiss)
# ============================================================================

_GENERIC_RUN_TITLE_RX = re.compile(r"^run\s+\d+$", re.IGNORECASE)


def get_dismissed_duplicate_clusters(
    project_id: int,
    author_id: str | None = None,
) -> set[str]:
    """Return dismissed duplicate-cluster keys for `(project_id, author_id)` (prefix stripped)."""
    with get_connection() as conn:
        sup = _get_suppressed_warnings_conn(conn, int(project_id), author_id)
    return {
        code[len(DUP_CLUSTER_DISMISS_PREFIX):]
        for code in sup
        if code.startswith(DUP_CLUSTER_DISMISS_PREFIX) and len(code) > len(DUP_CLUSTER_DISMISS_PREFIX)
    }


def dismiss_duplicate_cluster(
    project_id: int,
    cluster_key: str,
    *,
    author_id: str | None = None,
) -> set[str]:
    """Persistently dismiss a specific duplicate-case cluster key for `(project_id, author_id)`."""
    clean_key = str(cluster_key or "").strip().removeprefix(DUP_CLUSTER_DISMISS_PREFIX)
    if not clean_key:
        return get_dismissed_duplicate_clusters(project_id, author_id)
    with get_connection() as conn:
        _set_warning_suppressed_conn(
            conn,
            int(project_id),
            author_id,
            f"{DUP_CLUSTER_DISMISS_PREFIX}{clean_key}",
            True,
        )
        sup = _get_suppressed_warnings_conn(conn, int(project_id), author_id)
    return {
        code[len(DUP_CLUSTER_DISMISS_PREFIX):]
        for code in sup
        if code.startswith(DUP_CLUSTER_DISMISS_PREFIX) and len(code) > len(DUP_CLUSTER_DISMISS_PREFIX)
    }


def restore_duplicate_cluster(
    project_id: int,
    cluster_key: str,
    *,
    author_id: str | None = None,
) -> set[str]:
    """Clear dismissal for a specific duplicate-case cluster key."""
    clean_key = str(cluster_key or "").strip().removeprefix(DUP_CLUSTER_DISMISS_PREFIX)
    if not clean_key:
        return get_dismissed_duplicate_clusters(project_id, author_id)
    with get_connection() as conn:
        _set_warning_suppressed_conn(
            conn,
            int(project_id),
            author_id,
            f"{DUP_CLUSTER_DISMISS_PREFIX}{clean_key}",
            False,
        )
        sup = _get_suppressed_warnings_conn(conn, int(project_id), author_id)
    return {
        code[len(DUP_CLUSTER_DISMISS_PREFIX):]
        for code in sup
        if code.startswith(DUP_CLUSTER_DISMISS_PREFIX) and len(code) > len(DUP_CLUSTER_DISMISS_PREFIX)
    }


def merge_cases_atomic(
    conn: sqlite3.Connection,
    target_case_id: int,
    source_case_ids: Sequence[int],
) -> dict[str, Any]:
    """Atomically merge `source_case_ids` into `target_case_id` inside one SQLite savepoint.

    - Validates every case exists and shares `(project_id, application_id)`.
    - Chronologically reparents all runs onto `target_case_id` (renumbering generic `Run N` titles
      and any optional `run_number` column cleanly without unique-constraint collisions).
    - Preserves all linked `hub_capture` artifacts, `sat_pm_frame_series`, `sat_pm_pso_series`,
      `sat_hwinfo_series`, `sat_run_environment`, run notes, timestamps, and exclusions untouched.
    - Deletes emptied `source_case_ids` after all runs are reparented (zero cascade loss).
    """
    tid = int(target_case_id)
    src_ids: list[int] = []
    seen: set[int] = set()
    for raw_sid in (source_case_ids or ()):
        sid = int(raw_sid)
        if sid == tid:
            raise ValueError(f"target_case_id (#{tid}) cannot also appear in source_case_ids.")
        if sid not in seen:
            seen.add(sid)
            src_ids.append(sid)
    if not src_ids:
        raise ValueError("At least one source case ID is required to merge.")

    all_ids = [tid, *src_ids]
    ph_all = ", ".join("?" for _ in all_ids)
    now = _now_iso()

    conn.execute("SAVEPOINT bp_merge_cases;")
    try:
        rows = conn.execute(
            f"SELECT id, project_id, application_id, status FROM test_case WHERE id IN ({ph_all});",
            all_ids,
        ).fetchall()
        by_id = {int(r["id"]): dict(r) for r in rows}
        missing = [cid for cid in all_ids if cid not in by_id]
        if missing:
            raise ValueError(f"Test case(s) not found: {missing}")

        tgt = by_id[tid]
        proj_id = int(tgt["project_id"])
        app_id = int(tgt["application_id"])
        for sid in src_ids:
            if int(by_id[sid]["project_id"]) != proj_id:
                raise ValueError(f"Case #{sid} belongs to a different project than target Case #{tid}.")
            if int(by_id[sid]["application_id"]) != app_id:
                raise ValueError(f"Case #{sid} belongs to a different application than target Case #{tid}.")

        tr_cols = set(table_columns(conn, "test_run"))
        has_tr_updated = "updated_at" in tr_cols
        has_run_number = "run_number" in tr_cols
        tc_cols = set(table_columns(conn, "test_case"))
        has_tc_updated = "updated_at" in tc_cols

        run_rows = conn.execute(
            f"""
            SELECT id, test_case_id, title, run_timestamp
            FROM test_run
            WHERE test_case_id IN ({ph_all})
            ORDER BY run_timestamp ASC, id ASC;
            """,
            all_ids,
        ).fetchall()

        moved_count = sum(1 for rr in run_rows if int(rr["test_case_id"]) != tid)

        # Safe temporary offset pass if a schema includes a UNIQUE(test_case_id, run_number) column
        if has_run_number and run_rows:
            for offset_idx, rr in enumerate(run_rows, start=1):
                conn.execute(
                    "UPDATE test_run SET run_number = ? WHERE id = ?;",
                    (1_000_000 + offset_idx, int(rr["id"])),
                )

        run_ids_ordered: list[int] = []
        for seq_idx, rr in enumerate(run_rows, start=1):
            rid = int(rr["id"])
            run_ids_ordered.append(rid)
            cur_title = str(rr["title"] or "").strip()
            new_title = f"Run {seq_idx}" if (not cur_title or _GENERIC_RUN_TITLE_RX.match(cur_title)) else cur_title
            sets = ["test_case_id = ?", "title = ?"]
            params: list[Any] = [tid, new_title]
            if has_run_number:
                sets.append("run_number = ?")
                params.append(seq_idx)
            if has_tr_updated:
                sets.append("updated_at = ?")
                params.append(now)
            params.append(rid)
            conn.execute(f"UPDATE test_run SET {', '.join(sets)} WHERE id = ?;", params)

        # Update target status lifecycle (keep COMPLETED-PRIVATE if already set)
        cur_status = str(tgt.get("status") or "PLANNED")
        new_status = cur_status
        if len(run_rows) > 0 and cur_status == "PLANNED":
            new_status = "COMPLETED"
        if has_tc_updated:
            conn.execute(
                "UPDATE test_case SET status = ?, updated_at = ? WHERE id = ?;",
                (new_status, now, tid),
            )
        else:
            conn.execute("UPDATE test_case SET status = ? WHERE id = ?;", (new_status, tid))

        # Delete emptied source cases (all runs were already reparented, so zero cascade data loss)
        ph_src = ", ".join("?" for _ in src_ids)
        remaining_on_src = int(
            conn.execute(
                f"SELECT COUNT(*) FROM test_run WHERE test_case_id IN ({ph_src});",
                src_ids,
            ).fetchone()[0]
        )
        if remaining_on_src > 0:
            raise RuntimeError(f"Refusing to delete source case(s) with {remaining_on_src} unmoved run(s).")
        conn.execute(f"DELETE FROM test_case WHERE id IN ({ph_src});", src_ids)

        _sync_existing_queue_if_present(conn, proj_id)
        _touch_project(conn, proj_id)

        conn.execute("RELEASE SAVEPOINT bp_merge_cases;")
        return {
            "target_case_id": tid,
            "merged_source_ids": src_ids,
            "total_runs": len(run_rows),
            "moved_run_count": moved_count,
            "project_id": proj_id,
            "run_ids": run_ids_ordered,
        }
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT bp_merge_cases;")
        conn.execute("RELEASE SAVEPOINT bp_merge_cases;")
        raise


def merge_cases(target_case_id: int, source_case_ids: Sequence[int]) -> dict[str, Any]:
    """Transactionally merge `source_case_ids` into `target_case_id` and invalidate caches."""
    t0 = time.perf_counter()
    with get_connection() as conn:
        res = merge_cases_atomic(conn, int(target_case_id), [int(x) for x in source_case_ids])
    proj_id = res.get("project_id")
    _mark_services_mutation(
        affected_project_ids=[int(proj_id)] if proj_id is not None else [],
        ref_data_changed=True,
    )
    log_slow_operation(
        "merge_cases",
        (time.perf_counter() - t0) * 1000.0,
        detail=f"target={target_case_id} sources={list(source_case_ids)} total_runs={res['total_runs']}",
    )
    return res


def differentiate_cases_atomic(
    conn: sqlite3.Connection,
    updates_by_case_id: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    """Atomically apply sparse factor-field updates across multiple test cases in one SQLite savepoint.

    Only explicitly included keys per case are modified; untouched observed metadata
    (`display_id`, resolution, refresh rate, `system_profile_id`, etc.) is left intact.
    """
    if not updates_by_case_id:
        return {"updated_case_ids": [], "project_ids": []}

    now = _now_iso()
    tc_cols = set(table_columns(conn, "test_case"))
    has_tc_updated = "updated_at" in tc_cols

    conn.execute("SAVEPOINT bp_differentiate_cases;")
    try:
        updated_ids: list[int] = []
        touched_projects: set[int] = set()

        for raw_cid, raw_upd in updates_by_case_id.items():
            cid = int(raw_cid)
            if not isinstance(raw_upd, Mapping):
                continue
            row = conn.execute(
                """
                SELECT id, project_id, application_id, tested_v_sync_condition, tested_v_sync_provider,
                       tested_framerate_cap, tested_framerate_cap_provider
                FROM test_case
                WHERE id = ?;
                """,
                (cid,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Test case #{cid} not found.")
            proj_id = int(row["project_id"])
            app_id = int(row["application_id"])
            touched_projects.add(proj_id)

            col_updates: dict[str, Any] = {}

            # 1. V-Sync Condition & Provider
            has_vs_cond = "tested_v_sync_condition" in raw_upd or "v_sync_condition" in raw_upd
            has_vs_prov = "tested_v_sync_provider" in raw_upd or "v_sync_provider" in raw_upd
            if has_vs_cond:
                v_raw = (
                    raw_upd["tested_v_sync_condition"]
                    if "tested_v_sync_condition" in raw_upd
                    else raw_upd["v_sync_condition"]
                )
                if v_raw in (None, ""):
                    vs_cond: str | None = None
                else:
                    v_up = str(v_raw).strip().upper()
                    vs_cond = normalize_vsync_suggestion_to_db(v_up) if v_up in ("ON", "FIFO") else v_up
                    if vs_cond not in ("OFF", "DOUBLE_BUFFER", "TRIPLE_BUFFER", "MAILBOX"):
                        raise ValueError(f"Invalid V-Sync condition '{v_raw}' for Case #{cid}.")
                col_updates["tested_v_sync_condition"] = vs_cond
                if vs_cond in (None, "OFF"):
                    col_updates["tested_v_sync_provider"] = None
                elif has_vs_prov:
                    vp_raw = (
                        raw_upd["tested_v_sync_provider"]
                        if "tested_v_sync_provider" in raw_upd
                        else raw_upd["v_sync_provider"]
                    )
                    vp = str(vp_raw).strip().upper() if vp_raw not in (None, "") else None
                    if vp is not None and vp not in ("APP", "DRIVER"):
                        raise ValueError(f"Invalid V-Sync provider '{vp_raw}' for Case #{cid}.")
                    col_updates["tested_v_sync_provider"] = vp
            elif has_vs_prov:
                cur_vs = row["tested_v_sync_condition"]
                vp_raw = (
                    raw_upd["tested_v_sync_provider"]
                    if "tested_v_sync_provider" in raw_upd
                    else raw_upd["v_sync_provider"]
                )
                vp = str(vp_raw).strip().upper() if vp_raw not in (None, "") else None
                if cur_vs in (None, "OFF"):
                    col_updates["tested_v_sync_provider"] = None
                else:
                    if vp is not None and vp not in ("APP", "DRIVER"):
                        raise ValueError(f"Invalid V-Sync provider '{vp_raw}' for Case #{cid}.")
                    col_updates["tested_v_sync_provider"] = vp

            # 2. Framerate Cap (strictly preserving None / 0 / int > 0) & Cap Provider
            has_cap = "tested_framerate_cap" in raw_upd or "fps_cap" in raw_upd
            has_cap_prov = "tested_framerate_cap_provider" in raw_upd or "cap_provider" in raw_upd
            if has_cap:
                c_raw = (
                    raw_upd["tested_framerate_cap"]
                    if "tested_framerate_cap" in raw_upd
                    else raw_upd["fps_cap"]
                )
                cp_raw = (
                    raw_upd.get("tested_framerate_cap_provider", raw_upd.get("cap_provider"))
                    if has_cap_prov
                    else row["tested_framerate_cap_provider"]
                )
                cap_val, cap_prov = normalize_cap_pair(c_raw, cp_raw)
                col_updates["tested_framerate_cap"] = cap_val
                col_updates["tested_framerate_cap_provider"] = cap_prov
            elif has_cap_prov:
                cp_raw = (
                    raw_upd["tested_framerate_cap_provider"]
                    if "tested_framerate_cap_provider" in raw_upd
                    else raw_upd["cap_provider"]
                )
                _cv, cap_prov = normalize_cap_pair(row["tested_framerate_cap"], cp_raw)
                col_updates["tested_framerate_cap_provider"] = cap_prov

            # 3. VRR
            if "tested_vrr_condition" in raw_upd or "vrr" in raw_upd:
                vrr_raw = (
                    raw_upd["tested_vrr_condition"]
                    if "tested_vrr_condition" in raw_upd
                    else raw_upd["vrr"]
                )
                col_updates["tested_vrr_condition"] = (int(bool(vrr_raw)) if vrr_raw is not None else None)

            # 4. Preset
            if "application_preset_id" in raw_upd or "preset_id" in raw_upd:
                pr_raw = (
                    raw_upd["application_preset_id"]
                    if "application_preset_id" in raw_upd
                    else raw_upd["preset_id"]
                )
                pr_id = int(pr_raw) if pr_raw not in (None, "") else None
                if pr_id is not None:
                    p_row = conn.execute(
                        "SELECT application_id FROM application_presets WHERE id = ?;", (pr_id,)
                    ).fetchone()
                    if not p_row or int(p_row["application_id"]) != app_id:
                        raise ValueError(f"Settings preset #{pr_id} is invalid for Case #{cid}'s application.")
                col_updates["application_preset_id"] = pr_id

            # 5. Benchmark Scene
            if "scene_id" in raw_upd:
                sc_raw = raw_upd["scene_id"]
                sc_id = int(sc_raw) if sc_raw not in (None, "") else None
                if sc_id is not None:
                    sc_row = conn.execute(
                        "SELECT application_id FROM application_scene WHERE id = ?;", (sc_id,)
                    ).fetchone()
                    if not sc_row or int(sc_row["application_id"]) != app_id:
                        raise ValueError(f"Benchmark scene #{sc_id} is invalid for Case #{cid}'s application.")
                col_updates["scene_id"] = sc_id

            # 6. Application Version
            if "application_version_id" in raw_upd:
                av_raw = raw_upd["application_version_id"]
                av_id = int(av_raw) if av_raw not in (None, "") else None
                if av_id is not None:
                    av_row = conn.execute(
                        "SELECT application_id FROM application_version WHERE id = ?;", (av_id,)
                    ).fetchone()
                    if not av_row or int(av_row["application_id"]) != app_id:
                        raise ValueError(f"Application version #{av_id} is invalid for Case #{cid}'s application.")
                col_updates["application_version_id"] = av_id

            # 7. GPU Driver Version
            if "gpu_driver_version" in raw_upd:
                drv_raw = raw_upd["gpu_driver_version"]
                col_updates["gpu_driver_version"] = (str(drv_raw).strip() or None) if drv_raw is not None else None

            # 8. Setting Overrides
            if "setting_overrides_json" in raw_upd or "setting_overrides" in raw_upd:
                ov_raw = (
                    raw_upd["setting_overrides_json"]
                    if "setting_overrides_json" in raw_upd
                    else raw_upd["setting_overrides"]
                )
                col_updates["setting_overrides_json"] = canonical_overrides_json(ov_raw)

            # 9. Pipeline Tech Stack
            tech_ids_to_set: list[int] | None = None
            if "tech_config_ids" in raw_upd or "pipeline_stages" in raw_upd:
                raw_t = (
                    raw_upd["tech_config_ids"]
                    if "tech_config_ids" in raw_upd
                    else raw_upd["pipeline_stages"]
                )
                tech_ids_to_set = _normalize_tech_ids(list(raw_t or ()))
                if tech_ids_to_set:
                    ph_t = ", ".join("?" for _ in tech_ids_to_set)
                    rec_rows = conn.execute(
                        f"""
                        SELECT cfg.id, t.name, t.stage_category, t.upscales_frames, t.denoises_frames
                        FROM pipeline_tech_config cfg
                        JOIN pipeline_technology t ON t.id = cfg.technology_id
                        WHERE cfg.id IN ({ph_t});
                        """,
                        tech_ids_to_set,
                    ).fetchall()
                    recon_hits = [dict(r) for r in rec_rows if is_reconstruction_tech(dict(r))]
                    if len(recon_hits) > 1:
                        names = ", ".join(str(r["name"]) for r in recon_hits)
                        raise ValueError(
                            f"Case #{cid}: at most one Reconstruction stage is allowed (got: {names})."
                        )
                col_updates["tech_stack_key"] = _tech_stack_key(tech_ids_to_set)

            # 10. Component Profiles (only touch explicitly passed domains)
            domain_updates: dict[str, int | None] = {}
            if isinstance(raw_upd.get("component_profile_ids"), Mapping):
                for dom, pval in raw_upd["component_profile_ids"].items():
                    dl = str(dom).strip().lower()
                    if dl in COMPONENT_PROFILE_DOMAINS:
                        domain_updates[dl] = int(pval) if pval not in (None, "") else None
            for dom, keys in (
                ("motherboard", ("mb_profile_id", "motherboard_id")),
                ("ram", ("ram_profile_id", "ram_id")),
                ("cpu", ("cpu_profile_id", "cpu_id")),
                ("gpu", ("gpu_profile_id", "gpu_id")),
            ):
                for k in keys:
                    if k in raw_upd:
                        pval = raw_upd[k]
                        domain_updates[dom] = int(pval) if pval not in (None, "") else None
                        break

            did_mutate = bool(col_updates or tech_ids_to_set is not None or domain_updates)

            if col_updates:
                if has_tc_updated:
                    col_updates["updated_at"] = now
                set_sql = ", ".join(f"{k} = ?" for k in col_updates.keys())
                conn.execute(
                    f"UPDATE test_case SET {set_sql} WHERE id = ?;",
                    [*col_updates.values(), cid],
                )

            if tech_ids_to_set is not None:
                conn.execute("DELETE FROM lnk_case_tech_config WHERE test_case_id = ?;", (cid,))
                if tech_ids_to_set:
                    conn.executemany(
                        "INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order) VALUES (?, ?, ?);",
                        [(cid, cfg_id, idx) for idx, cfg_id in enumerate(tech_ids_to_set, start=1)],
                    )

            if domain_updates:
                _set_test_case_profiles_conn(conn, cid, domain_updates, replace_all=False)
                if has_tc_updated and not col_updates:
                    conn.execute("UPDATE test_case SET updated_at = ? WHERE id = ?;", (now, cid))

            # 11. Optional Run Note update (attaches to earliest/primary run on this case)
            if "note" in raw_upd or "run_note" in raw_upd:
                n_raw = raw_upd["note"] if "note" in raw_upd else raw_upd["run_note"]
                target_run = conn.execute(
                    "SELECT id FROM test_run WHERE test_case_id = ? ORDER BY run_timestamp ASC, id ASC LIMIT 1;",
                    (cid,),
                ).fetchone()
                if target_run is not None:
                    _update_run_note_conn(conn, int(target_run["id"]), n_raw, updated_at=now)
                    did_mutate = True

            if did_mutate:
                updated_ids.append(cid)

        for pid in sorted(touched_projects):
            _sync_existing_queue_if_present(conn, pid)
            _touch_project(conn, pid)

        conn.execute("RELEASE SAVEPOINT bp_differentiate_cases;")
        return {
            "updated_case_ids": updated_ids,
            "project_ids": sorted(touched_projects),
        }
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT bp_differentiate_cases;")
        conn.execute("RELEASE SAVEPOINT bp_differentiate_cases;")
        raise


def differentiate_cases(updates_by_case_id: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Transactionally apply sparse factor-field edits across cases and invalidate caches."""
    t0 = time.perf_counter()
    with get_connection() as conn:
        res = differentiate_cases_atomic(conn, updates_by_case_id)
    proj_ids = res.get("project_ids") or []
    if proj_ids:
        _mark_services_mutation(affected_project_ids=proj_ids, ref_data_changed=True)
    log_slow_operation(
        "differentiate_cases",
        (time.perf_counter() - t0) * 1000.0,
        detail=f"updated={res['updated_case_ids']}",
    )
    return res


def get_duplicate_cluster_triage_rows(
    case_ids: Sequence[int],
    *,
    cases_by_id: Mapping[int, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Lazily assemble per-case telemetry + `classify_sync_and_cap` snapshots for Triage Wizard Step 1–3."""
    out: list[dict[str, Any]] = []
    for raw_cid in case_ids:
        cid = int(raw_cid)
        tc = dict(cases_by_id[cid]) if (cases_by_id and cid in cases_by_id) else {}
        run_data = list_test_runs(cid)
        runs = run_data.get("runs") or []
        sync_cap = run_data.get("pooled_sync_cap") or {}
        d_stats = run_data.get("aggregate_display_framerate_stats") or run_data.get("aggregate_framerate_stats") or {}
        p_stats = run_data.get("aggregate_present_framerate_stats") or {}
        p_ft = run_data.get("pooled_frame_time") or {}
        p_hw = run_data.get("pooled_hw_telemetry") or {}

        disp_fps = d_stats.get("avg_fps") or d_stats.get("median") or tc.get("avg_fps")
        pres_fps = p_stats.get("avg_fps") or p_stats.get("median")
        if pres_fps is None and p_ft.get("avg_ms_between_presents"):
            try:
                pm_ms = float(p_ft["avg_ms_between_presents"])
                if pm_ms > 0.0:
                    pres_fps = 1000.0 / pm_ms
            except (TypeError, ValueError):
                pass
        p99_ft = d_stats.get("p99_ft_ms") or p_ft.get("p99_ms_between_display_change") or tc.get("p99_ft_ms")
        gpu_w = p_hw.get("avg_gpu_power_w") or tc.get("avg_gpu_power_w")

        run_notes = [
            str(r.get("note") or "").strip()
            for r in runs
            if str(r.get("note") or "").strip()
        ]
        primary_note = run_notes[0] if run_notes else ""
        note_cap_hint = extract_note_cap_hint(primary_note)

        first_ts = str(runs[0].get("run_timestamp") or "") if runs else ""
        captured_str = ""
        if first_ts:
            if "T" in first_ts:
                captured_str = first_ts.split("T", 1)[1][:5]
            elif " " in first_ts:
                captured_str = first_ts.split(" ", 1)[1][:5]
            else:
                captured_str = first_ts[:16]

        compact_runs = [
            {
                "id": int(r["id"]),
                "title": str(r.get("title") or f"Run #{r['id']}"),
                "run_timestamp": str(r.get("run_timestamp") or ""),
                "note": str(r.get("note") or "").strip(),
                "avg_fps": (
                    (r.get("display_framerate_stats") or r.get("framerate_stats") or {}).get("avg_fps")
                ),
            }
            for r in runs
        ]

        out.append(
            {
                "case_id": cid,
                "case": tc,
                "created_via": tc.get("created_via"),
                "run_count": len(runs),
                "captured_str": captured_str,
                "display_fps": float(disp_fps) if disp_fps is not None else None,
                "present_fps": float(pres_fps) if pres_fps is not None else None,
                "p99_ft_ms": float(p99_ft) if p99_ft is not None else None,
                "gpu_power_w": float(gpu_w) if gpu_w is not None else None,
                "detected_regime": sync_cap.get("regime"),
                "detected_label": sync_cap.get("label"),
                "detected_confidence": sync_cap.get("confidence"),
                "detected_evidence": list(sync_cap.get("evidence") or ()),
                "suggested_vsync": sync_cap.get("suggested_vsync"),
                "suggested_vsync_db": normalize_vsync_suggestion_to_db(sync_cap.get("suggested_vsync")),
                "suggested_cap_fps": sync_cap.get("suggested_cap_fps"),
                "run_note": primary_note,
                "all_run_notes": run_notes,
                "note_cap_hint": note_cap_hint,
                "runs": compact_runs,
            }
        )
    return out
