from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _touch_project(conn: sqlite3.Connection, project_id: int) -> None:
    conn.execute(
        "UPDATE project SET ts_last_modified = ? WHERE id = ?;",
        (_now_iso(), project_id),
    )


def _insert_cloned_row(
    conn: sqlite3.Connection,
    table: str,
    source_row: sqlite3.Row,
    overrides: dict[str, Any],
) -> int:
    data = dict(source_row)
    data.pop("id", None)
    data.update(overrides)
    cols = list(data.keys())
    placeholders = ", ".join("?" for _ in cols)
    col_sql = ", ".join(cols)
    cur = conn.execute(
        f"INSERT INTO {table} ({col_sql}) VALUES ({placeholders});",
        [data[c] for c in cols],
    )
    return int(cur.lastrowid)


# --- Reference Data ---


def get_reference_data() -> dict[str, list[dict[str, Any]]]:
    with get_connection() as conn:
        return {
            "operating_systems": [
                dict(r) for r in conn.execute("SELECT * FROM operating_system ORDER BY id DESC;")
            ],
            "system_profiles": [
                dict(r) for r in conn.execute("SELECT * FROM system_profile ORDER BY id DESC;")
            ],
            "displays": [
                dict(r) for r in conn.execute("SELECT * FROM display ORDER BY id DESC;")
            ],
            "peripherals": [
                dict(r) for r in conn.execute("SELECT * FROM peripheral ORDER BY id DESC;")
            ],
            "frame_gen_technologies": [
                dict(r) for r in conn.execute("SELECT * FROM frame_gen_technology ORDER BY name ASC;")
            ],
            "frame_gen_configs": [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT fgc.*, fgt.name AS technology_name
                    FROM frame_gen_config fgc
                    JOIN frame_gen_technology fgt ON fgt.id = fgc.technology_id
                    ORDER BY fgc.id DESC;
                    """
                )
            ],
        }


def save_operating_system(data: dict[str, Any], item_id: int | None = None) -> int:
    with get_connection() as conn:
        if item_id:
            conn.execute(
                "UPDATE operating_system SET type = ?, distro = ?, version = ? WHERE id = ?;",
                (data["type"], data.get("distro") or None, data["version"], item_id),
            )
            return item_id
        cur = conn.execute(
            "INSERT INTO operating_system (type, distro, version) VALUES (?, ?, ?);",
            (data["type"], data.get("distro") or None, data["version"]),
        )
        return int(cur.lastrowid)


def save_system_profile(data: dict[str, Any], item_id: int | None = None) -> int:
    with get_connection() as conn:
        if item_id:
            conn.execute(
                "UPDATE system_profile SET cpu = ?, gpu = ?, gpu_driver = ? WHERE id = ?;",
                (data["cpu"], data["gpu"], data["gpu_driver"], item_id),
            )
            return item_id
        cur = conn.execute(
            "INSERT INTO system_profile (cpu, gpu, gpu_driver) VALUES (?, ?, ?);",
            (data["cpu"], data["gpu"], data["gpu_driver"]),
        )
        return int(cur.lastrowid)


def save_display(data: dict[str, Any], item_id: int | None = None) -> int:
    with get_connection() as conn:
        params = (
            data["model"],
            data["display_panel_type"],
            float(data["max_refresh_rate"]),
            int(data["max_resolution_w"]),
            int(data["max_resolution_h"]),
            data["vrr_type"],
            float(data["vrr_min_hz"]) if data.get("vrr_min_hz") not in (None, "") else None,
        )
        if item_id:
            conn.execute(
                """
                UPDATE display
                SET model = ?, display_panel_type = ?, max_refresh_rate = ?,
                    max_resolution_w = ?, max_resolution_h = ?, vrr_type = ?, vrr_min_hz = ?
                WHERE id = ?;
                """,
                (*params, item_id),
            )
            return item_id
        cur = conn.execute(
            """
            INSERT INTO display (
                model, display_panel_type, max_refresh_rate,
                max_resolution_w, max_resolution_h, vrr_type, vrr_min_hz
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            params,
        )
        return int(cur.lastrowid)


def save_peripheral(data: dict[str, Any], item_id: int | None = None) -> int:
    with get_connection() as conn:
        poll = int(data["polling_rate_hz"]) if data.get("polling_rate_hz") not in (None, "") else None
        params = (data["model"], data["type"], poll, data["connection_method"])
        if item_id:
            conn.execute(
                """
                UPDATE peripheral
                SET model = ?, type = ?, polling_rate_hz = ?, connection_method = ?
                WHERE id = ?;
                """,
                (*params, item_id),
            )
            return item_id
        cur = conn.execute(
            """
            INSERT INTO peripheral (model, type, polling_rate_hz, connection_method)
            VALUES (?, ?, ?, ?);
            """,
            params,
        )
        return int(cur.lastrowid)


def save_fg_config(data: dict[str, Any], item_id: int | None = None) -> int:
    extra = data.get("extra_params")
    if isinstance(extra, dict):
        extra_str = json.dumps(extra) if extra else None
    elif isinstance(extra, str):
        extra_str = extra.strip() or None
    else:
        extra_str = None

    params = (
        int(data["technology_id"]),
        data.get("app_version") or None,
        data.get("model_version") or None,
        data.get("quality_preset") or None,
        data["mode"],
        float(data["multiplier"]) if data.get("multiplier") not in (None, "") else None,
        int(data["target_fps"]) if data.get("target_fps") not in (None, "") else None,
        extra_str,
    )
    with get_connection() as conn:
        if item_id:
            conn.execute(
                """
                UPDATE frame_gen_config
                SET technology_id = ?, app_version = ?, model_version = ?, quality_preset = ?,
                    mode = ?, multiplier = ?, target_fps = ?, extra_params = ?
                WHERE id = ?;
                """,
                (*params, item_id),
            )
            return item_id
        cur = conn.execute(
            """
            INSERT INTO frame_gen_config (
                technology_id, app_version, model_version, quality_preset,
                mode, multiplier, target_fps, extra_params
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            params,
        )
        return int(cur.lastrowid)


def delete_reference_item(table: str, item_id: int) -> None:
    allowed = {
        "operating_system",
        "system_profile",
        "display",
        "peripheral",
        "frame_gen_config",
    }
    if table not in allowed:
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
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO project (
                name, description, target_runs_per_case,
                min_valid_shots_per_run, ts_created, ts_last_modified
            ) VALUES (?, ?, ?, ?, ?, ?);
            """,
            (
                name.strip(),
                (description or "").strip() or None,
                max(1, int(target_runs_per_case)),
                max(1, int(min_valid_shots_per_run)),
                now,
                now,
            ),
        )
        return int(cur.lastrowid)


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
                   (SELECT COUNT(*) FROM test_run tr WHERE tr.test_case_id = tc.id) AS run_count,
                   (
                       SELECT AVG(pc.avg_ms_between_display_change)
                       FROM performance_capture pc
                       JOIN test_run tr ON tr.id = pc.test_run_id
                       WHERE tr.test_case_id = tc.id AND pc.avg_ms_between_display_change > 0
                   ) AS avg_disp_ms,
                   (
                       SELECT AVG(pc.avg_ms_between_presents)
                       FROM performance_capture pc
                       JOIN test_run tr ON tr.id = pc.test_run_id
                       WHERE tr.test_case_id = tc.id AND pc.avg_ms_between_presents > 0
                   ) AS avg_present_ms,
                   (
                       SELECT AVG(pc.avg_gpu_core_load_pct)
                       FROM performance_capture pc
                       JOIN test_run tr ON tr.id = pc.test_run_id
                       WHERE tr.test_case_id = tc.id AND pc.avg_gpu_core_load_pct IS NOT NULL
                   ) AS avg_gpu_load_pct,
                   (
                       SELECT AVG(pc.avg_gpu_power_w)
                       FROM performance_capture pc
                       JOIN test_run tr ON tr.id = pc.test_run_id
                       WHERE tr.test_case_id = tc.id AND pc.avg_gpu_power_w > 0
                   ) AS avg_gpu_power_w,
                   (
                       SELECT AVG(pc.avg_gpu_active_ms)
                       FROM performance_capture pc
                       JOIN test_run tr ON tr.id = pc.test_run_id
                       WHERE tr.test_case_id = tc.id AND pc.avg_gpu_active_ms > 0
                   ) AS avg_gpu_active_ms,
                   (
                       SELECT AVG(
                           CASE
                               WHEN pc.avg_gpu_active_ms > 0 AND pc.avg_ms_between_presents > 0
                               THEN (pc.avg_gpu_active_ms / pc.avg_ms_between_presents) * 100.0
                           END
                       )
                       FROM performance_capture pc
                       JOIN test_run tr ON tr.id = pc.test_run_id
                       WHERE tr.test_case_id = tc.id
                   ) AS avg_gpu_busy_pct
            FROM test_case tc
            JOIN display d ON d.id = tc.display_id
            LEFT JOIN frame_gen_config fgc ON fgc.id = tc.frame_gen_config_id
            LEFT JOIN frame_gen_technology fgt ON fgt.id = fgc.technology_id
            WHERE tc.project_id = ?
            ORDER BY tc.id ASC;
            """,
            (project_id,),
        ).fetchall()

        cases: list[dict[str, Any]] = []
        omnibus_groups: list[dict[str, Any]] = []

        for r in rows:
            tc = dict(r)
            run_rows = conn.execute(
                "SELECT id FROM test_run WHERE test_case_id = ? ORDER BY id ASC;",
                (tc["id"],),
            ).fetchall()

            all_shots: list[float] = []
            run_medians: list[float] = []
            for rr in run_rows:
                vals = [
                    float(m["total_system_input_lag_ms"])
                    for m in conn.execute(
                        """
                        SELECT total_system_input_lag_ms
                        FROM latency_measurement
                        WHERE test_run_id = ? AND is_excluded = 0;
                        """,
                        (rr["id"],),
                    ).fetchall()
                ]
                if vals:
                    all_shots.extend(vals)
                    run_medians.append(float(compute_latency_stats(vals)["median"]))

            tc["stats"] = compute_latency_stats(all_shots)
            if all_shots:
                group = {
                    "test_case_id": tc["id"],
                    "run_count": len(run_rows),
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
    sql = """
        SELECT id FROM test_case
        WHERE project_id = ?
          AND operating_system_id IS ?
          AND system_profile_id IS ?
          AND display_id = ?
          AND peripheral_id IS ?
          AND frame_gen_config_id IS ?
          AND LOWER(TRIM(tested_app)) = LOWER(TRIM(?))
          AND tested_resolution_w IS ?
          AND tested_resolution_h IS ?
          AND tested_refresh_rate_hz = ?
          AND tested_v_sync_condition = ?
          AND tested_v_sync_provider IS ?
          AND tested_vrr_condition = ?
          AND tested_latency_reduction_tech IS ?
          AND tested_framerate_cap IS ?
          AND tested_framerate_cap_provider IS ?
    """
    params: list[Any] = [
        data["project_id"],
        data.get("operating_system_id"),
        data.get("system_profile_id"),
        data["display_id"],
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
    if exclude_id is not None:
        sql += " AND id != ?"
        params.append(exclude_id)
    sql += " LIMIT 1;"

    dup = conn.execute(sql, params).fetchone()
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
        ).fetchall()
    }

    rows = conn.execute(
        """
        SELECT tc.id AS test_case_id,
               tc.project_id,
               p.name AS project_name,
               COUNT(tr.id) AS total_runs,
               MIN(tr.run_timestamp) AS first_run_ts,
               MAX(tr.run_timestamp) AS last_run_ts
        FROM test_case tc
        JOIN project p ON p.id = tc.project_id
        JOIN test_run tr ON tr.test_case_id = tc.id
        WHERE tc.project_id != ?
          AND tc.operating_system_id IS ?
          AND tc.system_profile_id IS ?
          AND tc.display_id = ?
          AND tc.peripheral_id IS ?
          AND tc.frame_gen_config_id IS ?
          AND LOWER(TRIM(tc.tested_app)) = LOWER(TRIM(?))
          AND tc.tested_resolution_w IS ?
          AND tc.tested_resolution_h IS ?
          AND tc.tested_refresh_rate_hz = ?
          AND tc.tested_v_sync_condition = ?
          AND tc.tested_v_sync_provider IS ?
          AND tc.tested_vrr_condition = ?
          AND tc.tested_latency_reduction_tech IS ?
          AND tc.tested_framerate_cap IS ?
          AND tc.tested_framerate_cap_provider IS ?
        GROUP BY tc.id
        ORDER BY last_run_ts DESC, tc.id DESC;
        """,
        (
            tc["project_id"],
            tc.get("operating_system_id"),
            tc.get("system_profile_id"),
            tc["display_id"],
            tc.get("peripheral_id"),
            tc.get("frame_gen_config_id"),
            tc["tested_app"],
            tc.get("tested_resolution_w"),
            tc.get("tested_resolution_h"),
            float(tc["tested_refresh_rate_hz"]),
            tc["tested_v_sync_condition"],
            tc.get("tested_v_sync_provider"),
            int(bool(tc["tested_vrr_condition"])),
            tc.get("tested_latency_reduction_tech"),
            tc.get("tested_framerate_cap"),
            tc.get("tested_framerate_cap_provider"),
        ),
    ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        src_runs = conn.execute(
            """
            SELECT tr.id,
                   tr.file_hash,
                   EXISTS(
                       SELECT 1 FROM performance_capture pc WHERE pc.test_run_id = tr.id
                   ) AS has_cfx
            FROM test_run tr
            WHERE tr.test_case_id = ?;
            """,
            (row["test_case_id"],),
        ).fetchall()

        new_runs = 0
        new_cfx = 0
        for sr in src_runs:
            h = sr["file_hash"]
            if h is not None and h in existing_hashes:
                continue
            new_runs += 1
            if sr["has_cfx"]:
                new_cfx += 1

        results.append(
            {
                "test_case_id": int(row["test_case_id"]),
                "project_id": int(row["project_id"]),
                "project_name": str(row["project_name"]),
                "total_runs": int(row["total_runs"]),
                "new_runs": new_runs,
                "new_cfx_count": new_cfx,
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
        target_row = conn.execute(
            "SELECT id, project_id FROM test_case WHERE id = ?;", (target_case_id,)
        ).fetchone()
        if not target_row:
            raise ValueError("Target test case not found.")

        existing_hashes = {
            r["file_hash"]
            for r in conn.execute(
                "SELECT file_hash FROM test_run WHERE test_case_id = ? AND file_hash IS NOT NULL;",
                (target_case_id,),
            ).fetchall()
        }

        source_runs = conn.execute(
            "SELECT * FROM test_run WHERE test_case_id = ? ORDER BY id ASC;",
            (source_case_id,),
        ).fetchall()

        copied = 0
        skipped = 0
        for sr in source_runs:
            fh = sr["file_hash"]
            if fh is not None and fh in existing_hashes:
                skipped += 1
                continue

            new_run_id = _insert_cloned_row(
                conn,
                "test_run",
                sr,
                {"test_case_id": target_case_id},
            )

            m_rows = conn.execute(
                "SELECT * FROM latency_measurement WHERE test_run_id = ? ORDER BY shot_number ASC, id ASC;",
                (sr["id"],),
            ).fetchall()
            for mr in m_rows:
                _insert_cloned_row(
                    conn,
                    "latency_measurement",
                    mr,
                    {"test_run_id": new_run_id},
                )

            perf_rows = conn.execute(
                "SELECT * FROM performance_capture WHERE test_run_id = ?;",
                (sr["id"],),
            ).fetchall()
            for pr in perf_rows:
                _insert_cloned_row(
                    conn,
                    "performance_capture",
                    pr,
                    {"test_run_id": new_run_id},
                )

            if fh is not None:
                existing_hashes.add(fh)
            copied += 1

        if copied > 0:
            conn.execute(
                """
                UPDATE test_case
                SET status = 'IN-PROGRESS'
                WHERE id = ? AND status = 'PLANNED';
                """,
                (target_case_id,),
            )
            _touch_project(conn, int(target_row["project_id"]))

        return {"copied": copied, "skipped": skipped}


def save_test_case(data: dict[str, Any], test_case_id: int | None = None) -> int:
    with get_connection() as conn:
        _assert_not_duplicate_test_case(conn, data, exclude_id=test_case_id)
        params = (
            int(data["project_id"]),
            data.get("operating_system_id"),
            data.get("system_profile_id"),
            int(data["display_id"]),
            data.get("peripheral_id"),
            data.get("frame_gen_config_id"),
            data["tested_app"].strip(),
            data.get("tested_resolution_w"),
            data.get("tested_resolution_h"),
            float(data["tested_refresh_rate_hz"]),
            data["tested_v_sync_condition"],
            data.get("tested_v_sync_provider"),
            int(bool(data["tested_vrr_condition"])),
            data.get("tested_latency_reduction_tech"),
            data.get("tested_framerate_cap"),
            data.get("tested_framerate_cap_provider"),
            data.get("status", "PLANNED"),
        )
        if test_case_id:
            conn.execute(
                """
                UPDATE test_case
                SET project_id = ?, operating_system_id = ?, system_profile_id = ?,
                    display_id = ?, peripheral_id = ?, frame_gen_config_id = ?,
                    tested_app = ?, tested_resolution_w = ?, tested_resolution_h = ?,
                    tested_refresh_rate_hz = ?, tested_v_sync_condition = ?,
                    tested_v_sync_provider = ?, tested_vrr_condition = ?,
                    tested_latency_reduction_tech = ?, tested_framerate_cap = ?,
                    tested_framerate_cap_provider = ?, status = ?
                WHERE id = ?;
                """,
                (*params, test_case_id),
            )
            _touch_project(conn, int(data["project_id"]))
            return test_case_id

        cur = conn.execute(
            """
            INSERT INTO test_case (
                project_id, operating_system_id, system_profile_id, display_id,
                peripheral_id, frame_gen_config_id, tested_app, tested_resolution_w,
                tested_resolution_h, tested_refresh_rate_hz, tested_v_sync_condition,
                tested_v_sync_provider, tested_vrr_condition, tested_latency_reduction_tech,
                tested_framerate_cap, tested_framerate_cap_provider, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            params,
        )
        _touch_project(conn, int(data["project_id"]))
        return int(cur.lastrowid)


def update_test_case_status(test_case_id: int, status: str) -> None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT project_id FROM test_case WHERE id = ?;", (test_case_id,)
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE test_case SET status = ? WHERE id = ?;", (status, test_case_id)
            )
            _touch_project(conn, int(row["project_id"]))


def delete_test_case(test_case_id: int) -> None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT project_id FROM test_case WHERE id = ?;", (test_case_id,)
        ).fetchone()
        conn.execute("DELETE FROM test_case WHERE id = ?;", (test_case_id,))
        if row:
            _touch_project(conn, int(row["project_id"]))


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

        runs: list[dict[str, Any]] = []
        all_valid_totals: list[float] = []
        run_medians: list[tuple[int, float]] = []

        for rr in run_rows:
            run = dict(rr)
            m_rows = conn.execute(
                "SELECT * FROM latency_measurement WHERE test_run_id = ? ORDER BY shot_number ASC, id ASC;",
                (run["id"],),
            ).fetchall()
            measurements = [dict(m) for m in m_rows]
            valid_totals = [
                float(m["total_system_input_lag_ms"])
                for m in measurements
                if not m["is_excluded"]
            ]
            all_valid_totals.extend(valid_totals)
            run["measurements"] = measurements
            run["stats"] = compute_latency_stats(valid_totals)
            if run["stats"]["median"] is not None:
                run_medians.append((run["id"], float(run["stats"]["median"])))

            perf_row = conn.execute(
                "SELECT * FROM performance_capture WHERE test_run_id = ?;",
                (run["id"],),
            ).fetchone()
            run["performance_capture"] = dict(perf_row) if perf_row else None
            run["diagnostics"] = analyze_run_shots(
                measurements,
                perf_capture=run["performance_capture"],
                test_case=tc_dict,
            )
            run["is_anomaly"] = False
            runs.append(run)

        if len(run_medians) >= 3:
            med_vals = np.array([m for _, m in run_medians], dtype=float)
            q1, q3 = np.percentile(med_vals, [25, 75])
            iqr = float(q3 - q1)
            if iqr > 0:
                low_fence = float(q1 - 1.5 * iqr)
                high_fence = float(q3 + 1.5 * iqr)
                flagged = {
                    rid for rid, med in run_medians if med < low_fence or med > high_fence
                }
                for run in runs:
                    if run["id"] in flagged:
                        run["is_anomaly"] = True

        matching_sources = _find_matching_cases_with_runs(conn, tc_dict) if tc_dict else []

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
    run_title = title.strip() or Path(filename).stem
    run_note = note.strip() or None
    file_hash = parsed.get("file_hash") or hashlib.sha256(raw_bytes).hexdigest()

    with get_connection() as conn:
        tc_row = conn.execute(
            "SELECT project_id FROM test_case WHERE id = ?;", (test_case_id,)
        ).fetchone()
        if not tc_row:
            raise ValueError("Test case not found.")

        cur = conn.execute(
            """
            INSERT INTO test_run (
                test_case_id, title, file_name, file_hash, run_timestamp,
                trigger_mode, osltt_version, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                test_case_id,
                run_title,
                filename,
                file_hash,
                _now_iso(),
                parsed.get("trigger_mode"),
                parsed.get("osltt_version"),
                run_note,
            ),
        )
        run_id = int(cur.lastrowid)

        for m in parsed["measurements"]:
            conn.execute(
                """
                INSERT INTO latency_measurement (
                    test_run_id, shot_number, click_time_ms, processing_latency_ms,
                    display_latency_ms, total_system_input_lag_ms, is_excluded
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    m["shot_number"],
                    m["click_time_ms"],
                    m["processing_latency_ms"],
                    m["display_latency_ms"],
                    m["total_system_input_lag_ms"],
                    int(m["is_excluded"]),
                ),
            )

        conn.execute(
            """
            UPDATE test_case
            SET status = 'IN-PROGRESS'
            WHERE id = ? AND status = 'PLANNED';
            """,
            (test_case_id,),
        )

        _touch_project(conn, int(tc_row["project_id"]))
        return run_id


def import_capframex_bytes(run_id: int, raw_bytes: bytes, filename: str) -> None:
    parsed = parse_capframex_json(raw_bytes, filename)
    summary = parsed["metrics"]
    capture_hash = summary.get("capture_hash") or hashlib.sha256(raw_bytes).hexdigest()

    with get_connection() as conn:
        run_row = conn.execute(
            "SELECT test_case_id FROM test_run WHERE id = ?;", (run_id,)
        ).fetchone()
        if not run_row:
            raise ValueError("Test run not found.")

        conn.execute("DELETE FROM performance_capture WHERE test_run_id = ?;", (run_id,))
        conn.execute(
            """
            INSERT INTO performance_capture (
                test_run_id, file_name, capture_hash, avg_gpu_core_load_pct, avg_gpu_active_ms,
                avg_pc_latency_ms, avg_ms_between_presents, p99_ms_between_presents,
                avg_ms_between_display_change, p99_ms_between_display_change,
                avg_gpu_power_w, avg_gpu_temp_c, avg_cpu_core_max_load_pct,
                avg_cpu_total_load_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                run_id,
                filename,
                capture_hash,
                summary.get("avg_gpu_core_load_pct"),
                summary.get("avg_gpu_active_ms"),
                summary.get("avg_pc_latency_ms"),
                summary.get("avg_ms_between_presents"),
                summary.get("p99_ms_between_presents"),
                summary.get("avg_ms_between_display_change"),
                summary.get("p99_ms_between_display_change"),
                summary.get("avg_gpu_power_w"),
                summary.get("avg_gpu_temp_c"),
                summary.get("avg_cpu_core_max_load_pct"),
                summary.get("avg_cpu_total_load_pct"),
            ),
        )
        tc_row = conn.execute(
            "SELECT project_id FROM test_case WHERE id = ?;", (run_row["test_case_id"],)
        ).fetchone()
        if tc_row:
            _touch_project(conn, int(tc_row["project_id"]))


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
        run_row = conn.execute(
            "SELECT test_case_id FROM test_run WHERE id = ?;", (run_id,)
        ).fetchone()
        conn.execute("DELETE FROM test_run WHERE id = ?;", (run_id,))
        if run_row:
            tc_row = conn.execute(
                "SELECT project_id FROM test_case WHERE id = ?;",
                (run_row["test_case_id"],),
            ).fetchone()
            if tc_row:
                _touch_project(conn, int(tc_row["project_id"]))
