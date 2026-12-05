from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from db import get_connection, init_db
from parsers.capframex import parse_capframex_json
from parsers.osltt import parse_osltt_csv
from stats import (
    analyze_run_shots,
    compute_latency_stats,
    compute_project_omnibus,
    compute_run_consistency,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Latency Lab", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(str(index_path))


# --- Pydantic Models ---


class ProjectCreate(BaseModel):
    name: str
    description: str | None = None
    target_runs_per_case: int = 3
    min_valid_shots_per_run: int = 30


class TestCaseCreate(BaseModel):
    project_id: int
    operating_system_id: int | None = None
    system_profile_id: int | None = None
    display_id: int
    peripheral_id: int | None = None
    frame_gen_config_id: int | None = None
    tested_app: str
    tested_resolution_w: int | None = None
    tested_resolution_h: int | None = None
    tested_refresh_rate_hz: float
    tested_v_sync_condition: str = "OFF"
    tested_v_sync_provider: str | None = None
    tested_vrr_condition: bool = False
    tested_latency_reduction_tech: str | None = None
    tested_framerate_cap: int | None = None
    tested_framerate_cap_provider: str | None = None
    status: str = "PLANNED"


class TestCaseStatusUpdate(BaseModel):
    status: str


class MeasurementUpdate(BaseModel):
    is_excluded: bool


class OperatingSystemCreate(BaseModel):
    type: str
    distro: str | None = None
    version: str


class SystemProfileCreate(BaseModel):
    gpu: str
    cpu: str
    gpu_driver: str


class DisplayCreate(BaseModel):
    model: str
    display_panel_type: str = "OLED"
    max_refresh_rate: float
    max_resolution_w: int = 3840
    max_resolution_h: int = 2160
    vrr_type: str = "G-sync-compatible/Freesync"
    vrr_min_hz: float | None = None


class PeripheralCreate(BaseModel):
    type: str = "MOUSE"
    model: str
    connection_method: str = "WIRED"
    polling_rate_hz: int | None = None


class FrameGenConfigCreate(BaseModel):
    technology_id: int
    app_version: str | None = None
    model_version: str | None = None
    mode: str = "FIXED"
    multiplier: float | None = None
    target_fps: int | None = None
    quality_preset: str | None = None
    extra_params: dict[str, Any] | str | None = None


# --- Helpers ---


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _touch_project(conn: sqlite3.Connection, project_id: int) -> None:
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(project);").fetchall()}
    if "ts_last_modified" in cols:
        conn.execute(
            "UPDATE project SET ts_last_modified = ? WHERE id = ?;",
            (_now_iso(), project_id),
        )
    elif "updated_at" in cols:
        conn.execute(
            "UPDATE project SET updated_at = ? WHERE id = ?;",
            (_now_iso(), project_id),
        )


def _get_case_measurement_values(conn: sqlite3.Connection, test_case_id: int) -> list[float]:
    rows = conn.execute(
        """
        SELECT lm.total_system_input_lag_ms
        FROM latency_measurement lm
        JOIN test_run tr ON tr.id = lm.test_run_id
        WHERE tr.test_case_id = ? AND lm.is_excluded = 0;
        """,
        (test_case_id,),
    ).fetchall()
    return [float(r["total_system_input_lag_ms"]) for r in rows]


def _assert_not_duplicate_test_case(
    conn: sqlite3.Connection,
    payload: TestCaseCreate,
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
        payload.project_id,
        payload.operating_system_id,
        payload.system_profile_id,
        payload.display_id,
        payload.peripheral_id,
        payload.frame_gen_config_id,
        payload.tested_app,
        payload.tested_resolution_w,
        payload.tested_resolution_h,
        payload.tested_refresh_rate_hz,
        payload.tested_v_sync_condition,
        payload.tested_v_sync_provider,
        int(payload.tested_vrr_condition),
        payload.tested_latency_reduction_tech,
        payload.tested_framerate_cap,
        payload.tested_framerate_cap_provider,
    ]
    if exclude_id is not None:
        sql += " AND id != ?"
        params.append(exclude_id)
    sql += " LIMIT 1;"

    dup = conn.execute(sql, params).fetchone()
    if dup:
        raise HTTPException(
            status_code=409,
            detail=f"An identical test case already exists in this project (Test Case #{dup['id']}).",
        )


# --- Reference Data Endpoints ---


@app.get("/api/reference")
def get_reference_data() -> dict[str, Any]:
    with get_connection() as conn:
        os_rows = [dict(r) for r in conn.execute("SELECT * FROM operating_system ORDER BY id DESC;")]
        sys_rows = [dict(r) for r in conn.execute("SELECT * FROM system_profile ORDER BY id DESC;")]
        disp_rows = [dict(r) for r in conn.execute("SELECT * FROM display ORDER BY id DESC;")]
        periph_rows = [dict(r) for r in conn.execute("SELECT * FROM peripheral ORDER BY id DESC;")]
        fg_tech_rows = [dict(r) for r in conn.execute("SELECT * FROM frame_gen_technology ORDER BY name ASC;")]
        fg_cfg_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT fgc.*, fgt.name AS technology_name
                FROM frame_gen_config fgc
                JOIN frame_gen_technology fgt ON fgt.id = fgc.technology_id
                ORDER BY fgc.id DESC;
                """
            )
        ]
    return {
        "operating_systems": os_rows,
        "system_profiles": sys_rows,
        "displays": disp_rows,
        "peripherals": periph_rows,
        "frame_gen_technologies": fg_tech_rows,
        "frame_gen_configs": fg_cfg_rows,
    }


@app.post("/api/reference/operating-systems")
def create_os(payload: OperatingSystemCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO operating_system (type, distro, version)
            VALUES (?, ?, ?);
            """,
            (payload.type, payload.distro, payload.version),
        )
        return dict(conn.execute("SELECT * FROM operating_system WHERE id = ?;", (cur.lastrowid,)).fetchone())


@app.delete("/api/reference/operating-systems/{item_id}")
def delete_os(item_id: int) -> dict[str, str]:
    with get_connection() as conn:
        conn.execute("DELETE FROM operating_system WHERE id = ?;", (item_id,))
    return {"status": "deleted"}


@app.post("/api/reference/system-profiles")
def create_system_profile(payload: SystemProfileCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO system_profile (gpu, cpu, gpu_driver)
            VALUES (?, ?, ?);
            """,
            (payload.gpu, payload.cpu, payload.gpu_driver),
        )
        return dict(conn.execute("SELECT * FROM system_profile WHERE id = ?;", (cur.lastrowid,)).fetchone())


@app.delete("/api/reference/system-profiles/{item_id}")
def delete_system_profile(item_id: int) -> dict[str, str]:
    with get_connection() as conn:
        conn.execute("DELETE FROM system_profile WHERE id = ?;", (item_id,))
    return {"status": "deleted"}


@app.post("/api/reference/displays")
def create_display(payload: DisplayCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type, vrr_min_hz)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                payload.model,
                payload.display_panel_type,
                payload.max_refresh_rate,
                payload.max_resolution_w,
                payload.max_resolution_h,
                payload.vrr_type,
                payload.vrr_min_hz,
            ),
        )
        return dict(conn.execute("SELECT * FROM display WHERE id = ?;", (cur.lastrowid,)).fetchone())


@app.delete("/api/reference/displays/{item_id}")
def delete_display(item_id: int) -> dict[str, str]:
    with get_connection() as conn:
        conn.execute("DELETE FROM display WHERE id = ?;", (item_id,))
    return {"status": "deleted"}


@app.post("/api/reference/peripherals")
def create_peripheral(payload: PeripheralCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO peripheral (type, model, connection_method, polling_rate_hz)
            VALUES (?, ?, ?, ?);
            """,
            (payload.type, payload.model, payload.connection_method, payload.polling_rate_hz),
        )
        return dict(conn.execute("SELECT * FROM peripheral WHERE id = ?;", (cur.lastrowid,)).fetchone())


@app.delete("/api/reference/peripherals/{item_id}")
def delete_peripheral(item_id: int) -> dict[str, str]:
    with get_connection() as conn:
        conn.execute("DELETE FROM peripheral WHERE id = ?;", (item_id,))
    return {"status": "deleted"}


@app.post("/api/reference/frame-gen-configs")
def create_fg_config(payload: FrameGenConfigCreate) -> dict[str, Any]:
    if isinstance(payload.extra_params, str):
        extra_str = payload.extra_params.strip() or None
        if extra_str:
            try:
                json.loads(extra_str)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid extra_params JSON: {exc}") from exc
    elif isinstance(payload.extra_params, dict):
        extra_str = json.dumps(payload.extra_params)
    else:
        extra_str = None

    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO frame_gen_config (
                technology_id, app_version, model_version, mode,
                multiplier, target_fps, quality_preset, extra_params
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                payload.technology_id,
                payload.app_version,
                payload.model_version,
                payload.mode,
                payload.multiplier,
                payload.target_fps,
                payload.quality_preset,
                extra_str,
            ),
        )
        return dict(conn.execute("SELECT * FROM frame_gen_config WHERE id = ?;", (cur.lastrowid,)).fetchone())


@app.delete("/api/reference/frame-gen-configs/{item_id}")
def delete_fg_config(item_id: int) -> dict[str, str]:
    with get_connection() as conn:
        conn.execute("DELETE FROM frame_gen_config WHERE id = ?;", (item_id,))
    return {"status": "deleted"}


# --- Projects ---


@app.get("/api/projects")
def list_projects() -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT p.*,
                   (SELECT COUNT(*) FROM test_case tc WHERE tc.project_id = p.id) AS test_case_count
            FROM project p
            ORDER BY p.id DESC;
            """
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/projects")
def create_project(payload: ProjectCreate) -> dict[str, Any]:
    now = _now_iso()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO project (name, description, target_runs_per_case, min_valid_shots_per_run, ts_created, ts_last_modified)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (
                payload.name,
                payload.description,
                payload.target_runs_per_case,
                payload.min_valid_shots_per_run,
                now,
                now,
            ),
        )
        row = dict(conn.execute("SELECT * FROM project WHERE id = ?;", (cur.lastrowid,)).fetchone())
        row["test_case_count"] = 0
        return row


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: int) -> dict[str, str]:
    with get_connection() as conn:
        conn.execute("DELETE FROM project WHERE id = ?;", (project_id,))
    return {"status": "deleted"}


# --- Test Cases ---


@app.get("/api/projects/{project_id}/test-cases")
def list_test_cases(project_id: int) -> list[dict[str, Any]]:
    with get_connection() as conn:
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
                   ) AS avg_present_ms
            FROM test_case tc
            JOIN display d ON d.id = tc.display_id
            LEFT JOIN frame_gen_config fgc ON fgc.id = tc.frame_gen_config_id
            LEFT JOIN frame_gen_technology fgt ON fgt.id = fgc.technology_id
            WHERE tc.project_id = ?
            ORDER BY tc.id ASC;
            """,
            (project_id,),
        ).fetchall()

        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            vals = _get_case_measurement_values(conn, item["id"])
            item["stats"] = compute_latency_stats(vals)
            result.append(item)
        return result


@app.get("/api/projects/{project_id}/stats")
def get_project_stats(project_id: int) -> dict[str, Any]:
    with get_connection() as conn:
        proj = conn.execute(
            "SELECT target_runs_per_case FROM project WHERE id = ?;", (project_id,)
        ).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

        tc_rows = conn.execute(
            "SELECT id FROM test_case WHERE project_id = ? ORDER BY id ASC;",
            (project_id,),
        ).fetchall()

        case_groups: list[dict[str, Any]] = []
        for tc in tc_rows:
            tc_id = tc["id"]
            run_rows = conn.execute(
                "SELECT id FROM test_run WHERE test_case_id = ? ORDER BY id ASC;",
                (tc_id,),
            ).fetchall()

            shots: list[float] = []
            run_medians: list[float] = []
            for rr in run_rows:
                vals = [
                    float(r["total_system_input_lag_ms"])
                    for r in conn.execute(
                        """
                        SELECT total_system_input_lag_ms
                        FROM latency_measurement
                        WHERE test_run_id = ? AND is_excluded = 0;
                        """,
                        (rr["id"],),
                    ).fetchall()
                ]
                if vals:
                    shots.extend(vals)
                    run_medians.append(float(compute_latency_stats(vals)["median"]))

            if shots:
                case_groups.append(
                    {
                        "test_case_id": tc_id,
                        "run_count": len(run_rows),
                        "shots": shots,
                        "run_medians": run_medians,
                    }
                )

        return compute_project_omnibus(
            case_groups,
            target_runs_per_case=int(proj["target_runs_per_case"]),
        )



@app.post("/api/test-cases")
def create_test_case(payload: TestCaseCreate) -> dict[str, Any]:
    with get_connection() as conn:
        _assert_not_duplicate_test_case(conn, payload)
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
            (
                payload.project_id,
                payload.operating_system_id,
                payload.system_profile_id,
                payload.display_id,
                payload.peripheral_id,
                payload.frame_gen_config_id,
                payload.tested_app,
                payload.tested_resolution_w,
                payload.tested_resolution_h,
                payload.tested_refresh_rate_hz,
                payload.tested_v_sync_condition,
                payload.tested_v_sync_provider,
                int(payload.tested_vrr_condition),
                payload.tested_latency_reduction_tech,
                payload.tested_framerate_cap,
                payload.tested_framerate_cap_provider,
                payload.status,
            ),
        )
        _touch_project(conn, payload.project_id)
        return dict(conn.execute("SELECT * FROM test_case WHERE id = ?;", (cur.lastrowid,)).fetchone())


@app.put("/api/test-cases/{test_case_id}")
def update_test_case(test_case_id: int, payload: TestCaseCreate) -> dict[str, Any]:
    with get_connection() as conn:
        existing = conn.execute(
            "SELECT project_id FROM test_case WHERE id = ?;", (test_case_id,)
        ).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Test case not found")

        _assert_not_duplicate_test_case(conn, payload, exclude_id=test_case_id)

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
            (
                payload.project_id,
                payload.operating_system_id,
                payload.system_profile_id,
                payload.display_id,
                payload.peripheral_id,
                payload.frame_gen_config_id,
                payload.tested_app,
                payload.tested_resolution_w,
                payload.tested_resolution_h,
                payload.tested_refresh_rate_hz,
                payload.tested_v_sync_condition,
                payload.tested_v_sync_provider,
                int(payload.tested_vrr_condition),
                payload.tested_latency_reduction_tech,
                payload.tested_framerate_cap,
                payload.tested_framerate_cap_provider,
                payload.status,
                test_case_id,
            ),
        )
        _touch_project(conn, existing["project_id"])
        _touch_project(conn, payload.project_id)
        return dict(conn.execute("SELECT * FROM test_case WHERE id = ?;", (test_case_id,)).fetchone())


@app.patch("/api/test-cases/{test_case_id}/status")
def update_test_case_status(test_case_id: int, payload: TestCaseStatusUpdate) -> dict[str, Any]:
    with get_connection() as conn:
        row = conn.execute("SELECT project_id FROM test_case WHERE id = ?;", (test_case_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Test case not found")
        conn.execute("UPDATE test_case SET status = ? WHERE id = ?;", (payload.status, test_case_id))
        _touch_project(conn, row["project_id"])
        return dict(conn.execute("SELECT * FROM test_case WHERE id = ?;", (test_case_id,)).fetchone())


@app.delete("/api/test-cases/{test_case_id}")
def delete_test_case(test_case_id: int) -> dict[str, str]:
    with get_connection() as conn:
        row = conn.execute("SELECT project_id FROM test_case WHERE id = ?;", (test_case_id,)).fetchone()
        conn.execute("DELETE FROM test_case WHERE id = ?;", (test_case_id,))
        if row:
            _touch_project(conn, row["project_id"])
    return {"status": "deleted"}


# --- Runs, Measurements & Imports ---


@app.get("/api/test-cases/{test_case_id}/runs")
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
            import numpy as np

            med_vals = np.array([m for _, m in run_medians], dtype=float)
            q1, q3 = np.percentile(med_vals, [25, 75])
            iqr = float(q3 - q1)
            if iqr > 0:
                low_fence = float(q1 - 1.5 * iqr)
                high_fence = float(q3 + 1.5 * iqr)
                flagged_ids = {
                    rid for rid, med in run_medians if med < low_fence or med > high_fence
                }
                for run in runs:
                    if run["id"] in flagged_ids:
                        run["is_anomaly"] = True

        return {
            "runs": runs,
            "aggregate_stats": compute_latency_stats(all_valid_totals),
            "run_consistency": compute_run_consistency(runs),
        }


@app.post("/api/test-cases/{test_case_id}/import-osltt")
async def import_osltt(
    test_case_id: int,
    file: UploadFile = File(...),
    title: str = Form(""),
    note: str = Form(""),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    try:
        parsed = parse_osltt_csv(raw_bytes, filename=file.filename or "osltt.csv")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run_title = title.strip() or Path(file.filename or "OSLTT Run").stem
    run_note = note.strip() or None
    file_hash = hashlib.sha256(raw_bytes).hexdigest()

    with get_connection() as conn:
        tc_row = conn.execute("SELECT project_id FROM test_case WHERE id = ?;", (test_case_id,)).fetchone()
        if not tc_row:
            raise HTTPException(status_code=404, detail="Test case not found")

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
                file.filename or "osltt.csv",
                file_hash,
                _now_iso(),
                parsed.get("trigger_mode"),
                parsed.get("osltt_version"),
                run_note,
            ),
        )
        run_id = cur.lastrowid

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

        _touch_project(conn, tc_row["project_id"])
        return dict(conn.execute("SELECT * FROM test_run WHERE id = ?;", (run_id,)).fetchone())


@app.post("/api/test-runs/{run_id}/import-capframex")
async def import_capframex(run_id: int, file: UploadFile = File(...)) -> dict[str, Any]:
    raw_bytes = await file.read()
    try:
        summary = parse_capframex_json(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    capture_hash = hashlib.sha256(raw_bytes).hexdigest()

    with get_connection() as conn:
        run_row = conn.execute("SELECT test_case_id FROM test_run WHERE id = ?;", (run_id,)).fetchone()
        if not run_row:
            raise HTTPException(status_code=404, detail="Test run not found")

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
                file.filename or "capframex.json",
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
        tc_row = conn.execute("SELECT project_id FROM test_case WHERE id = ?;", (run_row["test_case_id"],)).fetchone()
        if tc_row:
            _touch_project(conn, tc_row["project_id"])

        return dict(conn.execute("SELECT * FROM performance_capture WHERE test_run_id = ?;", (run_id,)).fetchone())


@app.patch("/api/measurements/{measurement_id}")
def update_measurement(measurement_id: int, payload: MeasurementUpdate) -> dict[str, Any]:
    with get_connection() as conn:
        row = conn.execute("SELECT test_run_id FROM latency_measurement WHERE id = ?;", (measurement_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Measurement not found")
        conn.execute(
            "UPDATE latency_measurement SET is_excluded = ? WHERE id = ?;",
            (int(payload.is_excluded), measurement_id),
        )
        return dict(conn.execute("SELECT * FROM latency_measurement WHERE id = ?;", (measurement_id,)).fetchone())


@app.delete("/api/test-runs/{run_id}")
def delete_test_run(run_id: int) -> dict[str, str]:
    with get_connection() as conn:
        run_row = conn.execute("SELECT test_case_id FROM test_run WHERE id = ?;", (run_id,)).fetchone()
        conn.execute("DELETE FROM test_run WHERE id = ?;", (run_id,))
        if run_row:
            tc_row = conn.execute("SELECT project_id FROM test_case WHERE id = ?;", (run_row["test_case_id"],)).fetchone()
            if tc_row:
                _touch_project(conn, tc_row["project_id"])
    return {"status": "deleted"}