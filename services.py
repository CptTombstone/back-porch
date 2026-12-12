from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable

import numpy as np

from db import get_connection
from parsers.capframex import parse_capframex_json
from parsers.osltt import parse_osltt_csv
from stats import (
    analyze_run_shots,
    compute_latency_stats,
    compute_project_omnibus,
    compute_run_consistency,
)


_REF_TABLES = {
    "operating_system",
    "system_profile",
    "display",
    "peripheral",
    "frame_gen_config",
}

_CFX_SUMMARY_FIELDS = (
    "avg_gpu_core_load_pct",
    "avg_gpu_active_ms",
    "avg_pc_latency_ms",
    "avg_ms_between_presents",
    "p99_ms_between_presents",
    "avg_ms_between_display_change",
    "p99_ms_between_display_change",
    "avg_gpu_power_w",
    "avg_gpu_temp_c",
    "avg_cpu_core_max_load_pct",
    "avg_cpu_total_load_pct",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _opt_num(val: Any, cast: Callable[[Any], Any]) -> Any:
    return cast(val) if val not in (None, "") else None


def _upsert_row(
    conn: sqlite3.Connection,
    table: str,
    fields: dict[str, Any],
    item_id: int | None = None,
) -> int:
    cols = list(fields.keys())
    vals = [fields[c] for c in cols]
    if item_id is not None:
        set_sql = ", ".join(f"{c} = ?" for c in cols)
        conn.execute(f"UPDATE {table} SET {set_sql} WHERE id = ?;", (*vals, item_id))
        return int(item_id)
    col_sql = ", ".join(cols)
    ph_sql = ", ".join("?" for _ in cols)
    cur = conn.execute(f"INSERT INTO {table} ({col_sql}) VALUES ({ph_sql});", vals)
    return int(cur.lastrowid)


def _clone_row(
    conn: sqlite3.Connection,
    table: str,
    source_row: sqlite3.Row,
    overrides: dict[str, Any],
) -> int:
    fields = {k: source_row[k] for k in source_row.keys() if k != "id"}
    fields.update(overrides)
    return _upsert_row(conn, table, fields)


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


def _case_identity_where(data: dict[str, Any], alias: str = "") -> tuple[str, list[Any]]:
    """Build the 15-column SQL predicate + params identifying a test case configuration."""
    p = f"{alias}." if alias else ""
    clauses = [
        f"{p}operating_system_id IS ?",
        f"{p}system_profile_id IS ?",
        f"{p}display_id = ?",
        f"{p}peripheral_id IS ?",
        f"{p}frame_gen_config_id IS ?",
        f"LOWER(TRIM({p}tested_app)) = LOWER(TRIM(?))",
        f"{p}tested_resolution_w IS ?",
        f"{p}tested_resolution_h IS ?",
        f"{p}tested_refresh_rate_hz = ?",
        f"{p}tested_v_sync_condition = ?",
        f"{p}tested_v_sync_provider IS ?",
        f"{p}tested_vrr_condition = ?",
        f"{p}tested_latency_reduction_tech IS ?",
        f"{p}tested_framerate_cap IS ?",
        f"{p}tested_framerate_cap_provider IS ?",
    ]
    params: list[Any] = [
        data.get("operating_system_id"),
        data.get("system_profile_id"),
        int(data["display_id"]),
        data.get("peripheral_id"),
        data.get("frame_gen_config_id"),
        data["tested_app"],
        data.get("tested_resolution_w"),
        data.get("tested_resolution_h"),
        float(data["tested_refresh_rate_hz"]),
        data["tested_v_sync_condition"],
        data.get("tested_v_sync_provider"),
        int(bool(data["tested_vrr_condition"])),
        data.get("tested_latency_reduction_tech"),
        data.get("tested_framerate_cap"),
        data.get("tested_framerate_cap_provider"),
    ]
    return " AND ".join(clauses), params


# --- Reference Data ---


def get_reference_data() -> dict[str, list[dict[str, Any]]]:
    simple_queries = {
        "operating_systems": "SELECT * FROM operating_system ORDER BY id DESC;",
        "system_profiles": "SELECT * FROM system_profile ORDER BY id DESC;",
        "displays": "SELECT * FROM display ORDER BY id DESC;",
        "peripherals": "SELECT * FROM peripheral ORDER BY id DESC;",
        "frame_gen_technologies": "SELECT * FROM frame_gen_technology ORDER BY name ASC;",
        "frame_gen_configs": """
            SELECT fgc.*, fgt.name AS technology_name
            FROM frame_gen_config fgc
            JOIN frame_gen_technology fgt ON fgt.id = fgc.technology_id
            ORDER BY fgc.id DESC;
        """,
    }
    with get_connection() as conn:
        return {
            key: [dict(r) for r in conn.execute(sql)]
            for key, sql in simple_queries.items()
        }


def save_operating_system(data: dict[str, Any], item_id: int | None = None) -> int:
    fields = {
        "type": data["type"],
        "distro": data.get("distro") or None,
        "version": data["version"],
    }
    with get_connection() as conn:
        return _upsert_row(conn, "operating_system", fields, item_id)


def save_system_profile(data: dict[str, Any], item_id: int | None = None) -> int:
    fields = {
        "cpu": data["cpu"],
        "gpu": data["gpu"],
        "gpu_driver": data["gpu_driver"],
    }
    with get_connection() as conn:
        return _upsert_row(conn, "system_profile", fields, item_id)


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
        return _upsert_row(conn, "display", fields, item_id)


def save_peripheral(data: dict[str, Any], item_id: int | None = None) -> int:
    fields = {
        "model": data["model"],
        "type": data["type"],
        "polling_rate_hz": _opt_num(data.get("polling_rate_hz"), int),
        "connection_method": data["connection_method"],
    }
    with get_connection() as conn:
        return _upsert_row(conn, "peripheral", fields, item_id)


def save_fg_config(data: dict[str, Any], item_id: int | None = None) -> int:
    extra = data.get("extra_params")
    if isinstance(extra, dict):
        extra_str = json.dumps(extra) if extra else None
    elif isinstance(extra, str):
        extra_str = extra.strip() or None
    else:
        extra_str = None

    fields = {
        "technology_id": int(data["technology_id"]),
        "app_version": data.get("app_version") or None,
        "model_version": data.get("model_version") or None,
        "quality_preset": data.get("quality_preset") or None,
        "mode": data["mode"],
        "multiplier": _opt_num(data.get("multiplier"), float),
        "target_fps": _opt_num(data.get("target_fps"), int),
        "extra_params": extra_str,
    }
    with get_connection() as conn:
        return _upsert_row(conn, "frame_gen_config", fields, item_id)


def delete_reference_item(table: str, item_id: int) -> None:
    if table not in _REF_TABLES:
        raise ValueError(f"Unsupported reference table: {table}")
    with get_connection() as conn:
        conn.execute(f"DELETE FROM {table} WHERE id = ?;", (item_id,))


# --- Projects ---


def list_projects() -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT p.*,
                   (SELECT COUNT(*) FROM test_case tc WHERE tc.project_id = p.id) AS test_case_count
            FROM project p
            ORDER BY p.ts_last_modified DESC, p.id DESC;
            """
        ).fetchall()
    return [dict(r) for r in rows]


def create_project(
    name: str,
    description: str | None = None,
    target_runs_per_case: int = 3,
    min_valid_shots_per_run: int = 30,
) -> int:
    now = _now_iso()
    fields = {
        "name": name.strip(),
        "description": (description or "").strip() or None,
        "target_runs_per_case": max(1, int(target_runs_per_case)),
        "min_valid_shots_per_run": max(1, int(min_valid_shots_per_run)),
        "ts_created": now,
        "ts_last_modified": now,
    }
    with get_connection() as conn:
        return _upsert_row(conn, "project", fields)


def delete_project(project_id: int) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM project WHERE id = ?;", (project_id,))


# --- Test Cases & Project Stats ---


def list_test_cases_with_stats(
    project_id: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with get_connection() as conn:
        proj = conn.execute(
            "SELECT target_runs_per_case FROM project WHERE id = ?;", (project_id,)
        ).fetchone()
        target_runs = int(proj["target_runs_per_case"]) if proj else 3

        rows = conn.execute(
            """
            SELECT tc.*,
                   d.model AS display_model,
                   fgt.name AS fg_technology,
                   fgc.app_version AS fg_app_version,
                   fgc.model_version AS fg_model_version,
                   fgc.mode AS fg_mode,
                   fgc.multiplier AS fg_multiplier,
                   fgc.target_fps AS fg_target_fps,
                   fgc.quality_preset AS fg_quality_preset,
                   fgc.extra_params AS fg_extra_params,
                   COALESCE(agg.run_count, 0) AS run_count,
                   agg.avg_disp_ms,
                   agg.avg_present_ms,
                   agg.avg_gpu_load_pct,
                   agg.avg_gpu_power_w,
                   agg.avg_gpu_active_ms,
                   agg.avg_gpu_busy_pct
            FROM test_case tc
            JOIN display d ON d.id = tc.display_id
            LEFT JOIN frame_gen_config fgc ON fgc.id = tc.frame_gen_config_id
            LEFT JOIN frame_gen_technology fgt ON fgt.id = fgc.technology_id
            LEFT JOIN (
                SELECT tr.test_case_id,
                       COUNT(DISTINCT tr.id) AS run_count,
                       AVG(CASE WHEN pc.avg_ms_between_display_change > 0
                                THEN pc.avg_ms_between_display_change END) AS avg_disp_ms,
                       AVG(CASE WHEN pc.avg_ms_between_presents > 0
                                THEN pc.avg_ms_between_presents END) AS avg_present_ms,
                       AVG(pc.avg_gpu_core_load_pct) AS avg_gpu_load_pct,
                       AVG(CASE WHEN pc.avg_gpu_power_w > 0
                                THEN pc.avg_gpu_power_w END) AS avg_gpu_power_w,
                       AVG(CASE WHEN pc.avg_gpu_active_ms > 0
                                THEN pc.avg_gpu_active_ms END) AS avg_gpu_active_ms,
                       AVG(CASE WHEN pc.avg_gpu_active_ms > 0 AND pc.avg_ms_between_presents > 0
                                THEN (pc.avg_gpu_active_ms / pc.avg_ms_between_presents) * 100.0 END) AS avg_gpu_busy_pct
                FROM test_run tr
                LEFT JOIN performance_capture pc ON pc.test_run_id = tr.id
                GROUP BY tr.test_case_id
            ) agg ON agg.test_case_id = tc.id
            WHERE tc.project_id = ?
            ORDER BY tc.id ASC;
            """,
            (project_id,),
        ).fetchall()

        # Fetch all valid shots for the project in a single pass
        shots_by_case_run: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for m in conn.execute(
            """
            SELECT tr.test_case_id, lm.test_run_id, lm.total_system_input_lag_ms
            FROM latency_measurement lm
            JOIN test_run tr ON tr.id = lm.test_run_id
            JOIN test_case tc ON tc.id = tr.test_case_id
            WHERE tc.project_id = ? AND lm.is_excluded = 0
            ORDER BY tr.test_case_id ASC, lm.test_run_id ASC, lm.id ASC;
            """,
            (project_id,),
        ):
            shots_by_case_run[int(m["test_case_id"])][int(m["test_run_id"])].append(
                float(m["total_system_input_lag_ms"])
            )

    cases: list[dict[str, Any]] = []
    omnibus_groups: list[dict[str, Any]] = []

    for r in rows:
        tc = dict(r)
        runs_map = shots_by_case_run.get(int(tc["id"]), {})
        all_shots: list[float] = []
        run_medians: list[float] = []
        for vals in runs_map.values():
            all_shots.extend(vals)
            run_medians.append(float(np.median(vals)))

        tc["stats"] = compute_latency_stats(all_shots)
        if all_shots:
            group = {
                "test_case_id": tc["id"],
                "run_count": int(tc["run_count"]),
                "shots": all_shots,
                "run_medians": run_medians,
            }
            tc["_omnibus_group"] = group
            omnibus_groups.append(group)
        else:
            tc["_omnibus_group"] = None
        cases.append(tc)

    omnibus = compute_project_omnibus(omnibus_groups, target_runs_per_case=target_runs)
    return cases, omnibus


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
    dup = conn.execute(sql + " LIMIT 1;", query_params).fetchone()
    if dup:
        raise ValueError(
            f"An identical test case already exists in this project (Test Case #{dup['id']})."
        )


def _find_matching_cases_with_runs(
    conn: sqlite3.Connection,
    tc: dict[str, Any],
) -> list[dict[str, Any]]:
    """Find test cases in other projects with identical settings that already have runs."""
    existing_hashes = {
        r["file_hash"]
        for r in conn.execute(
            "SELECT file_hash FROM test_run WHERE test_case_id = ? AND file_hash IS NOT NULL;",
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

    results: list[dict[str, Any]] = []
    for row in rows:
        src_runs = conn.execute(
            """
            SELECT tr.file_hash,
                   EXISTS(SELECT 1 FROM performance_capture pc WHERE pc.test_run_id = tr.id) AS has_cfx
            FROM test_run tr
            WHERE tr.test_case_id = ?;
            """,
            (row["test_case_id"],),
        ).fetchall()

        new_runs = [sr for sr in src_runs if sr["file_hash"] is None or sr["file_hash"] not in existing_hashes]
        results.append(
            {
                "test_case_id": int(row["test_case_id"]),
                "project_id": int(row["project_id"]),
                "project_name": str(row["project_name"]),
                "total_runs": int(row["total_runs"]),
                "new_runs": len(new_runs),
                "new_cfx_count": sum(1 for sr in new_runs if sr["has_cfx"]),
                "first_run_ts": row["first_run_ts"],
                "last_run_ts": row["last_run_ts"],
            }
        )
    return results


def copy_runs_from_case(source_case_id: int, target_case_id: int) -> dict[str, int]:
    """Duplicate all uncopied runs, shots (with exclusions), and CapFrameX captures to target_case_id."""
    if source_case_id == target_case_id:
        raise ValueError("Source and target test cases must be different.")

    with get_connection() as conn:
        target_proj_id = _project_id_for_case(conn, target_case_id)
        if target_proj_id is None:
            raise ValueError("Target test case not found.")

        existing_hashes = {
            r["file_hash"]
            for r in conn.execute(
                "SELECT file_hash FROM test_run WHERE test_case_id = ? AND file_hash IS NOT NULL;",
                (target_case_id,),
            )
        }
        source_runs = conn.execute(
            "SELECT * FROM test_run WHERE test_case_id = ? ORDER BY id ASC;",
            (source_case_id,),
        ).fetchall()

        copied = skipped = 0
        for sr in source_runs:
            fh = sr["file_hash"]
            if fh is not None and fh in existing_hashes:
                skipped += 1
                continue

            new_run_id = _clone_row(conn, "test_run", sr, {"test_case_id": target_case_id})
            for mr in conn.execute(
                "SELECT * FROM latency_measurement WHERE test_run_id = ? ORDER BY shot_number ASC, id ASC;",
                (sr["id"],),
            ):
                _clone_row(conn, "latency_measurement", mr, {"test_run_id": new_run_id})
            for pr in conn.execute(
                "SELECT * FROM performance_capture WHERE test_run_id = ?;",
                (sr["id"],),
            ):
                _clone_row(conn, "performance_capture", pr, {"test_run_id": new_run_id})

            if fh is not None:
                existing_hashes.add(fh)
            copied += 1

        if copied > 0:
            _mark_case_in_progress(conn, target_case_id)
            _touch_project(conn, target_proj_id)

        return {"copied": copied, "skipped": skipped}


def save_test_case(data: dict[str, Any], test_case_id: int | None = None) -> int:
    fields = {
        "project_id": int(data["project_id"]),
        "operating_system_id": data.get("operating_system_id"),
        "system_profile_id": data.get("system_profile_id"),
        "display_id": int(data["display_id"]),
        "peripheral_id": data.get("peripheral_id"),
        "frame_gen_config_id": data.get("frame_gen_config_id"),
        "tested_app": data["tested_app"].strip(),
        "tested_resolution_w": data.get("tested_resolution_w"),
        "tested_resolution_h": data.get("tested_resolution_h"),
        "tested_refresh_rate_hz": float(data["tested_refresh_rate_hz"]),
        "tested_v_sync_condition": data["tested_v_sync_condition"],
        "tested_v_sync_provider": data.get("tested_v_sync_provider"),
        "tested_vrr_condition": int(bool(data["tested_vrr_condition"])),
        "tested_latency_reduction_tech": data.get("tested_latency_reduction_tech"),
        "tested_framerate_cap": data.get("tested_framerate_cap"),
        "tested_framerate_cap_provider": data.get("tested_framerate_cap_provider"),
        "status": data.get("status", "PLANNED"),
    }
    with get_connection() as conn:
        _assert_not_duplicate_test_case(conn, data, exclude_id=test_case_id)
        saved_id = _upsert_row(conn, "test_case", fields, test_case_id)
        _touch_project(conn, fields["project_id"])
        return saved_id


def update_test_case_status(test_case_id: int, status: str) -> None:
    with get_connection() as conn:
        proj_id = _project_id_for_case(conn, test_case_id)
        if proj_id is not None:
            conn.execute("UPDATE test_case SET status = ? WHERE id = ?;", (status, test_case_id))
            _touch_project(conn, proj_id)


def delete_test_case(test_case_id: int) -> None:
    with get_connection() as conn:
        proj_id = _project_id_for_case(conn, test_case_id)
        conn.execute("DELETE FROM test_case WHERE id = ?;", (test_case_id,))
        _touch_project(conn, proj_id)


# --- Runs, Measurements & Imports ---


def list_test_runs(test_case_id: int) -> dict[str, Any]:
    with get_connection() as conn:
        tc_row = conn.execute(
            """
            SELECT tc.*, fgt.name AS fg_technology, fgc.multiplier AS fg_multiplier
            FROM test_case tc
            LEFT JOIN frame_gen_config fgc ON fgc.id = tc.frame_gen_config_id
            LEFT JOIN frame_gen_technology fgt ON fgt.id = fgc.technology_id
            WHERE tc.id = ?;
            """,
            (test_case_id,),
        ).fetchone()
        tc_dict = dict(tc_row) if tc_row else None

        run_rows = conn.execute(
            "SELECT * FROM test_run WHERE test_case_id = ? ORDER BY id ASC;",
            (test_case_id,),
        ).fetchall()

        # Batch-load measurements and performance captures for all runs of this case
        meas_by_run: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for m in conn.execute(
            """
            SELECT lm.*
            FROM latency_measurement lm
            JOIN test_run tr ON tr.id = lm.test_run_id
            WHERE tr.test_case_id = ?
            ORDER BY lm.test_run_id ASC, lm.shot_number ASC, lm.id ASC;
            """,
            (test_case_id,),
        ):
            meas_by_run[int(m["test_run_id"])].append(dict(m))

        perf_by_run: dict[int, dict[str, Any]] = {
            int(p["test_run_id"]): dict(p)
            for p in conn.execute(
                """
                SELECT pc.*
                FROM performance_capture pc
                JOIN test_run tr ON tr.id = pc.test_run_id
                WHERE tr.test_case_id = ?;
                """,
                (test_case_id,),
            )
        }

        matching_sources = _find_matching_cases_with_runs(conn, tc_dict) if tc_dict else []

    runs: list[dict[str, Any]] = []
    all_valid_totals: list[float] = []
    run_medians: list[tuple[int, float]] = []

    for rr in run_rows:
        run = dict(rr)
        rid = int(run["id"])
        measurements = meas_by_run.get(rid, [])
        valid_totals = [
            float(m["total_system_input_lag_ms"])
            for m in measurements
            if not m["is_excluded"]
        ]
        all_valid_totals.extend(valid_totals)
        run["measurements"] = measurements
        run["stats"] = compute_latency_stats(valid_totals)
        if run["stats"]["median"] is not None:
            run_medians.append((rid, float(run["stats"]["median"])))
        run["performance_capture"] = perf_by_run.get(rid)
        run["diagnostics"] = analyze_run_shots(
            measurements, perf_capture=run["performance_capture"], test_case=tc_dict
        )
        run["is_anomaly"] = False
        runs.append(run)

    if len(run_medians) >= 3:
        med_vals = np.array([m for _, m in run_medians], dtype=float)
        q1, q3 = np.percentile(med_vals, [25, 75])
        iqr = float(q3 - q1)
        if iqr > 0:
            low_fence, high_fence = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
            flagged = {rid for rid, med in run_medians if med < low_fence or med > high_fence}
            for run in runs:
                run["is_anomaly"] = run["id"] in flagged

    return {
        "runs": runs,
        "aggregate_stats": compute_latency_stats(all_valid_totals),
        "run_consistency": compute_run_consistency(runs),
        "matching_sources": matching_sources,
    }


def import_osltt_bytes(
    test_case_id: int,
    raw_bytes: bytes,
    filename: str,
    title: str = "",
    note: str = "",
) -> int:
    parsed = parse_osltt_csv(raw_bytes, filename=filename)
    file_hash = parsed.get("file_hash") or hashlib.sha256(raw_bytes).hexdigest()

    with get_connection() as conn:
        proj_id = _project_id_for_case(conn, test_case_id)
        if proj_id is None:
            raise ValueError("Test case not found.")

        run_id = _upsert_row(
            conn,
            "test_run",
            {
                "test_case_id": test_case_id,
                "title": title.strip() or Path(filename).stem,
                "file_name": filename,
                "file_hash": file_hash,
                "run_timestamp": _now_iso(),
                "trigger_mode": parsed.get("trigger_mode"),
                "osltt_version": parsed.get("osltt_version"),
                "note": note.strip() or None,
            },
        )
        conn.executemany(
            """
            INSERT INTO latency_measurement (
                test_run_id, shot_number, click_time_ms, processing_latency_ms,
                display_latency_ms, total_system_input_lag_ms, is_excluded
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            [
                (
                    run_id,
                    m["shot_number"],
                    m["click_time_ms"],
                    m["processing_latency_ms"],
                    m["display_latency_ms"],
                    m["total_system_input_lag_ms"],
                    int(m["is_excluded"]),
                )
                for m in parsed["measurements"]
            ],
        )
        _mark_case_in_progress(conn, test_case_id)
        _touch_project(conn, proj_id)
        return run_id


def import_capframex_bytes(run_id: int, raw_bytes: bytes, filename: str) -> None:
    parsed = parse_capframex_json(raw_bytes, filename)
    summary = parsed["metrics"]
    capture_hash = summary.get("capture_hash") or hashlib.sha256(raw_bytes).hexdigest()

    with get_connection() as conn:
        run_row = conn.execute("SELECT test_case_id FROM test_run WHERE id = ?;", (run_id,)).fetchone()
        if not run_row:
            raise ValueError("Test run not found.")

        conn.execute("DELETE FROM performance_capture WHERE test_run_id = ?;", (run_id,))
        fields = {
            "test_run_id": run_id,
            "file_name": filename,
            "capture_hash": capture_hash,
            **{k: summary.get(k) for k in _CFX_SUMMARY_FIELDS},
        }
        _upsert_row(conn, "performance_capture", fields)
        _touch_project(conn, _project_id_for_case(conn, int(run_row["test_case_id"])))


def set_measurement_excluded(measurement_id: int, is_excluded: bool) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE latency_measurement SET is_excluded = ? WHERE id = ?;",
            (int(is_excluded), measurement_id),
        )
        proj_row = conn.execute(
            """
            SELECT tc.project_id
            FROM latency_measurement lm
            JOIN test_run tr ON tr.id = lm.test_run_id
            JOIN test_case tc ON tc.id = tr.test_case_id
            WHERE lm.id = ?;
            """,
            (measurement_id,),
        ).fetchone()
        if proj_row:
            _touch_project(conn, int(proj_row["project_id"]))


def delete_test_run(run_id: int) -> None:
    with get_connection() as conn:
        run_row = conn.execute("SELECT test_case_id FROM test_run WHERE id = ?;", (run_id,)).fetchone()
        conn.execute("DELETE FROM test_run WHERE id = ?;", (run_id,))
        if run_row:
            _touch_project(conn, _project_id_for_case(conn, int(run_row["test_case_id"])))
