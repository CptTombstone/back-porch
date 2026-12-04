import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from db import get_connection, init_db
from parsers.capframex import parse_capframex_json
from parsers.osltt import parse_osltt_csv
from stats import compute_latency_stats, detect_run_anomalies

app = FastAPI(title="Latency Lab API")
STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.on_event("startup")
def on_startup() -> None:
    init_db()


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


def _touch_project(conn: sqlite3.Connection, project_id: int) -> None:
    conn.execute(
        "UPDATE project SET ts_last_modified = datetime('now') WHERE id = ?;",
        (project_id,),
    )


# --- Pydantic Schemas ---

class ProjectCreate(BaseModel):
    name: str
    description: str | None = None
    target_runs_per_case: int = 3
    min_valid_shots_per_run: int = 30


class OSCreate(BaseModel):
    type: Literal["Linux", "Windows", "Mac"]
    distro: str | None = None
    version: str


class SystemProfileCreate(BaseModel):
    cpu: str
    gpu: str
    gpu_driver: str


class DisplayCreate(BaseModel):
    model: str
    display_panel_type: Literal["OLED", "LCD", "LCD-with-FALD", "CRT"]
    max_refresh_rate: float
    max_resolution_w: int
    max_resolution_h: int
    vrr_type: Literal["No-VRR", "G-sync-Module", "G-sync-compatible/Freesync"]
    vrr_min_hz: float | None = None


class PeripheralCreate(BaseModel):
    model: str
    type: Literal["MOUSE", "KEYBOARD", "CONTROLLER"]
    polling_rate_hz: int | None = None
    connection_method: Literal["WIRED", "RADIO", "BLUETOOTH"]


class FrameGenConfigCreate(BaseModel):
    technology_id: int
    app_version: str | None = None
    model_version: str | None = None
    quality_preset: str | None = None
    mode: Literal["FIXED", "ADAPTIVE", "DYNAMIC"]
    multiplier: float | None = None
    target_fps: int | None = None
    extra_params: dict[str, Any] | None = None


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
    tested_v_sync_condition: Literal["OFF", "DOUBLE_BUFFER", "TRIPLE_BUFFER", "MAILBOX"]
    tested_v_sync_provider: Literal["APP", "DRIVER"] | None = None
    tested_vrr_condition: bool
    tested_latency_reduction_tech: Literal[
        "Reflex", "ULLM", "LLM", "ANTI-LAG1", "ANTI-LAG2", "XELL"
    ] | None = None
    tested_framerate_cap: int | None = None
    tested_framerate_cap_provider: Literal["DRIVER", "RTSS", "SPECIALK", "APP"] | None = None
    status: Literal["PLANNED", "IN-PROGRESS", "COMPLETED"] = "PLANNED"


class StatusUpdate(BaseModel):
    status: Literal["PLANNED", "IN-PROGRESS", "COMPLETED"]


class ExcludeUpdate(BaseModel):
    is_excluded: bool


# --- Reference Data Endpoints ---

@app.get("/api/reference")
def get_reference_data() -> dict[str, Any]:
    with get_connection() as conn:
        return {
            "operating_systems": _rows_to_dicts(conn.execute("SELECT * FROM operating_system ORDER BY id;").fetchall()),
            "system_profiles": _rows_to_dicts(conn.execute("SELECT * FROM system_profile ORDER BY id;").fetchall()),
            "displays": _rows_to_dicts(conn.execute("SELECT * FROM display ORDER BY id;").fetchall()),
            "peripherals": _rows_to_dicts(conn.execute("SELECT * FROM peripheral ORDER BY id;").fetchall()),
            "frame_gen_technologies": _rows_to_dicts(conn.execute("SELECT * FROM frame_gen_technology ORDER BY id;").fetchall()),
            "frame_gen_configs": _rows_to_dicts(
                conn.execute(
                    """
                    SELECT c.*, t.name AS technology_name, t.vendor
                    FROM frame_gen_config c
                    JOIN frame_gen_technology t ON t.id = c.technology_id
                    ORDER BY c.id;
                    """
                ).fetchall()
            ),
        }


@app.post("/api/operating-systems")
def create_os(payload: OSCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO operating_system (type, distro, version) VALUES (?, ?, ?);",
            (payload.type, payload.distro, payload.version),
        )
        return dict(conn.execute("SELECT * FROM operating_system WHERE id = ?;", (cur.lastrowid,)).fetchone())


@app.post("/api/system-profiles")
def create_system_profile(payload: SystemProfileCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO system_profile (cpu, gpu, gpu_driver) VALUES (?, ?, ?);",
            (payload.cpu, payload.gpu, payload.gpu_driver),
        )
        return dict(conn.execute("SELECT * FROM system_profile WHERE id = ?;", (cur.lastrowid,)).fetchone())


@app.post("/api/displays")
def create_display(payload: DisplayCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO display (
                model, display_panel_type, max_refresh_rate,
                max_resolution_w, max_resolution_h, vrr_type, vrr_min_hz
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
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


@app.post("/api/peripherals")
def create_peripheral(payload: PeripheralCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO peripheral (model, type, polling_rate_hz, connection_method) VALUES (?, ?, ?, ?);",
            (payload.model, payload.type, payload.polling_rate_hz, payload.connection_method),
        )
        return dict(conn.execute("SELECT * FROM peripheral WHERE id = ?;", (cur.lastrowid,)).fetchone())


@app.post("/api/frame-gen-configs")
def create_fg_config(payload: FrameGenConfigCreate) -> dict[str, Any]:
    extra_json = json.dumps(payload.extra_params) if payload.extra_params is not None else None
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO frame_gen_config (
                technology_id, app_version, model_version, quality_preset,
                mode, multiplier, target_fps, extra_params
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                payload.technology_id,
                payload.app_version,
                payload.model_version,
                payload.quality_preset,
                payload.mode,
                payload.multiplier,
                payload.target_fps,
                extra_json,
            ),
        )
        return dict(conn.execute("SELECT * FROM frame_gen_config WHERE id = ?;", (cur.lastrowid,)).fetchone())



def _delete_reference_row(table: str, row_id: int, label: str) -> dict[str, str]:
    with get_connection() as conn:
        try:
            cur = conn.execute(f"DELETE FROM {table} WHERE id = ?;", (row_id,))
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail=f"Cannot delete this {label} because it is currently used by one or more test cases.",
            )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"{label} not found")
        return {"status": "deleted"}


@app.delete("/api/displays/{item_id}")
def delete_display(item_id: int) -> dict[str, str]:
    return _delete_reference_row("display", item_id, "Display")


@app.delete("/api/system-profiles/{item_id}")
def delete_system_profile(item_id: int) -> dict[str, str]:
    return _delete_reference_row("system_profile", item_id, "System Profile")


@app.delete("/api/frame-gen-configs/{item_id}")
def delete_fg_config(item_id: int) -> dict[str, str]:
    return _delete_reference_row("frame_gen_config", item_id, "Frame Gen Config")


@app.delete("/api/operating-systems/{item_id}")
def delete_os(item_id: int) -> dict[str, str]:
    return _delete_reference_row("operating_system", item_id, "Operating System")


@app.delete("/api/peripherals/{item_id}")
def delete_peripheral(item_id: int) -> dict[str, str]:
    return _delete_reference_row("peripheral", item_id, "Peripheral")




@app.put("/api/displays/{item_id}")
def update_display(item_id: int, payload: DisplayCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            """
            UPDATE display
            SET model = ?, display_panel_type = ?, max_refresh_rate = ?,
                max_resolution_w = ?, max_resolution_h = ?, vrr_type = ?, vrr_min_hz = ?
            WHERE id = ?;
            """,
            (
                payload.model, payload.display_panel_type, payload.max_refresh_rate,
                payload.max_resolution_w, payload.max_resolution_h, payload.vrr_type,
                payload.vrr_min_hz, item_id,
            ),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Display not found")
        return dict(conn.execute("SELECT * FROM display WHERE id = ?;", (item_id,)).fetchone())


@app.put("/api/system-profiles/{item_id}")
def update_system_profile(item_id: int, payload: SystemProfileCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE system_profile SET cpu = ?, gpu = ?, gpu_driver = ? WHERE id = ?;",
            (payload.cpu, payload.gpu, payload.gpu_driver, item_id),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="System Profile not found")
        return dict(conn.execute("SELECT * FROM system_profile WHERE id = ?;", (item_id,)).fetchone())


@app.put("/api/frame-gen-configs/{item_id}")
def update_fg_config(item_id: int, payload: FrameGenConfigCreate) -> dict[str, Any]:
    extra_json = json.dumps(payload.extra_params) if payload.extra_params is not None else None
    with get_connection() as conn:
        cur = conn.execute(
            """
            UPDATE frame_gen_config
            SET technology_id = ?, app_version = ?, model_version = ?, quality_preset = ?,
                mode = ?, multiplier = ?, target_fps = ?, extra_params = ?
            WHERE id = ?;
            """,
            (
                payload.technology_id, payload.app_version, payload.model_version,
                payload.quality_preset, payload.mode, payload.multiplier,
                payload.target_fps, extra_json, item_id,
            ),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Frame Gen Config not found")
        return dict(conn.execute("SELECT * FROM frame_gen_config WHERE id = ?;", (item_id,)).fetchone())


@app.put("/api/operating-systems/{item_id}")
def update_os(item_id: int, payload: OSCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE operating_system SET type = ?, distro = ?, version = ? WHERE id = ?;",
            (payload.type, payload.distro, payload.version, item_id),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Operating System not found")
        return dict(conn.execute("SELECT * FROM operating_system WHERE id = ?;", (item_id,)).fetchone())


@app.put("/api/peripherals/{item_id}")
def update_peripheral(item_id: int, payload: PeripheralCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            """
            UPDATE peripheral
            SET model = ?, type = ?, polling_rate_hz = ?, connection_method = ?
            WHERE id = ?;
            """,
            (payload.model, payload.type, payload.polling_rate_hz, payload.connection_method, item_id),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Peripheral not found")
        return dict(conn.execute("SELECT * FROM peripheral WHERE id = ?;", (item_id,)).fetchone())





# --- Projects ---

@app.get("/api/projects")
def list_projects() -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT p.*, COUNT(tc.id) AS test_case_count
            FROM project p
            LEFT JOIN test_case tc ON tc.project_id = p.id
            GROUP BY p.id
            ORDER BY p.ts_last_modified DESC;
            """
        ).fetchall()
        return _rows_to_dicts(rows)


@app.post("/api/projects")
def create_project(payload: ProjectCreate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO project (name, description, target_runs_per_case, min_valid_shots_per_run)
            VALUES (?, ?, ?, ?);
            """,
            (payload.name, payload.description, payload.target_runs_per_case, payload.min_valid_shots_per_run),
        )
        return dict(conn.execute("SELECT * FROM project WHERE id = ?;", (cur.lastrowid,)).fetchone())


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: int) -> dict[str, str]:
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM project WHERE id = ?;", (project_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Project not found")
        return {"status": "deleted"}


# --- Test Cases ---

@app.get("/api/projects/{project_id}/test-cases")
def list_test_cases(project_id: int) -> list[dict[str, Any]]:
    with get_connection() as conn:
        cases = _rows_to_dicts(
            conn.execute(
                """
                SELECT tc.*,
                       d.model AS display_model,
                       fgt.name AS fg_technology,
                       fgc.mode AS fg_mode,
                       fgc.multiplier AS fg_multiplier,
                       fgc.target_fps AS fg_target_fps,
                       fgc.quality_preset AS fg_quality_preset,
                       fgc.extra_params AS fg_extra_params,
                       (SELECT COUNT(*) FROM test_run tr WHERE tr.test_case_id = tc.id) AS run_count
                FROM test_case tc
                JOIN display d ON d.id = tc.display_id
                LEFT JOIN frame_gen_config fgc ON fgc.id = tc.frame_gen_config_id
                LEFT JOIN frame_gen_technology fgt ON fgt.id = fgc.technology_id
                WHERE tc.project_id = ?
                ORDER BY tc.id;
                """,
                (project_id,),
            ).fetchall()
        )

        # Attach aggregated latency stats across all non-excluded shots for each test case
        for case in cases:
            shots = conn.execute(
                """
                SELECT lm.total_system_input_lag_ms
                FROM latency_measurement lm
                JOIN test_run tr ON tr.id = lm.test_run_id
                WHERE tr.test_case_id = ? AND lm.is_excluded = 0;
                """,
                (case["id"],),
            ).fetchall()
            case["stats"] = compute_latency_stats([r["total_system_input_lag_ms"] for r in shots])
        return cases


@app.post("/api/test-cases")
def create_test_case(payload: TestCaseCreate) -> dict[str, Any]:
    with get_connection() as conn:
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


@app.patch("/api/test-cases/{test_case_id}/status")
def update_test_case_status(test_case_id: int, payload: StatusUpdate) -> dict[str, Any]:
    with get_connection() as conn:
        row = conn.execute("SELECT project_id FROM test_case WHERE id = ?;", (test_case_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Test case not found")
        conn.execute("UPDATE test_case SET status = ? WHERE id = ?;", (payload.status, test_case_id))
        _touch_project(conn, row["project_id"])
        return {"id": test_case_id, "status": payload.status}


@app.delete("/api/test-cases/{test_case_id}")
def delete_test_case(test_case_id: int) -> dict[str, str]:
    with get_connection() as conn:
        row = conn.execute("SELECT project_id FROM test_case WHERE id = ?;", (test_case_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Test case not found")
        conn.execute("DELETE FROM test_case WHERE id = ?;", (test_case_id,))
        _touch_project(conn, row["project_id"])
        return {"status": "deleted"}


# --- Test Runs & Imports ---

@app.get("/api/test-cases/{test_case_id}/runs")
def list_test_runs(test_case_id: int) -> dict[str, Any]:
    with get_connection() as conn:
        runs = _rows_to_dicts(
            conn.execute(
                "SELECT * FROM test_run WHERE test_case_id = ? ORDER BY run_timestamp, id;",
                (test_case_id,),
            ).fetchall()
        )

        run_geomeans: dict[int, float | None] = {}
        all_valid_totals: list[float] = []

        for run in runs:
            measurements = _rows_to_dicts(
                conn.execute(
                    "SELECT * FROM latency_measurement WHERE test_run_id = ? ORDER BY shot_number;",
                    (run["id"],),
                ).fetchall()
            )
            valid_totals = [
                m["total_system_input_lag_ms"] for m in measurements if not m["is_excluded"]
            ]
            all_valid_totals.extend(valid_totals)

            run["measurements"] = measurements
            run["stats"] = compute_latency_stats(valid_totals)
            run_geomeans[run["id"]] = run["stats"]["geomean"]

            perf = conn.execute(
                "SELECT * FROM performance_capture WHERE test_run_id = ?;", (run["id"],)
            ).fetchone()
            run["performance_capture"] = dict(perf) if perf else None

        anomaly_flags = detect_run_anomalies(run_geomeans)
        for run in runs:
            run["is_anomaly"] = anomaly_flags.get(run["id"], False)

        return {
            "runs": runs,
            "aggregate_stats": compute_latency_stats(all_valid_totals),
        }


@app.post("/api/test-cases/{test_case_id}/import-osltt")
async def import_osltt_csv(
    test_case_id: int,
    file: UploadFile = File(...),
    title: str | None = Form(None),
    trigger_mode: str | None = Form(None),
    osltt_version: str | None = Form(None),
    note: str | None = Form(None),
) -> dict[str, Any]:
    content = await file.read()
    filename = file.filename or "osltt.csv"

    try:
        parsed = parse_osltt_csv(content, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    run_title = title.strip() if title and title.strip() else Path(filename).stem
    resolved_trigger = trigger_mode or parsed["trigger_mode"]
    run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with get_connection() as conn:
        tc = conn.execute(
            "SELECT id, project_id, status FROM test_case WHERE id = ?;", (test_case_id,)
        ).fetchone()
        if not tc:
            raise HTTPException(status_code=404, detail="Test case not found")

        try:
            cur = conn.execute(
                """
                INSERT INTO test_run (
                    test_case_id, title, file_name, file_hash,
                    run_timestamp, trigger_mode, osltt_version, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    test_case_id,
                    run_title,
                    parsed["file_name"],
                    parsed["file_hash"],
                    run_ts,
                    resolved_trigger,
                    osltt_version,
                    note,
                ),
            )
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="This exact OSLTT CSV file has already been imported for this test case.",
            )

        run_id = cur.lastrowid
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
                    m["is_excluded"],
                )
                for m in parsed["measurements"]
            ],
        )

        # Auto-promote PLANNED -> IN-PROGRESS on first run
        if tc["status"] == "PLANNED":
            conn.execute("UPDATE test_case SET status = 'IN-PROGRESS' WHERE id = ?;", (test_case_id,))
        _touch_project(conn, tc["project_id"])

        return {"test_run_id": run_id, "shots_imported": len(parsed["measurements"])}


@app.post("/api/test-runs/{test_run_id}/import-capframex")
async def import_capframex(test_run_id: int, file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read()
    filename = file.filename or "capframex.json"

    try:
        parsed = parse_capframex_json(content, filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CapFrameX JSON: {exc}")

    m = parsed["metrics"]
    with get_connection() as conn:
        run_row = conn.execute(
            """
            SELECT tr.id, tc.project_id
            FROM test_run tr
            JOIN test_case tc ON tc.id = tr.test_case_id
            WHERE tr.id = ?;
            """,
            (test_run_id,),
        ).fetchone()
        if not run_row:
            raise HTTPException(status_code=404, detail="Test run not found")

        # Replace existing capture if re-importing for the same run
        conn.execute("DELETE FROM performance_capture WHERE test_run_id = ?;", (test_run_id,))
        conn.execute(
            """
            INSERT INTO performance_capture (
                test_run_id, file_name, capture_hash,
                avg_gpu_active_ms, avg_gpu_core_load_pct, avg_gpu_core_clock_mhz,
                avg_gpu_power_limit_pct, avg_gpu_power_w, avg_gpu_temp_c,
                avg_cpu_core_clock_mhz, avg_cpu_core_max_load_pct, avg_cpu_total_load_pct,
                avg_cpu_power_w, avg_cpu_temp_c,
                avg_ms_between_presents, p99_ms_between_presents,
                avg_ms_between_display_change, p99_ms_between_display_change,
                avg_pc_latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                test_run_id,
                m["file_name"],
                m["capture_hash"],
                m["avg_gpu_active_ms"],
                m["avg_gpu_core_load_pct"],
                m["avg_gpu_core_clock_mhz"],
                m["avg_gpu_power_limit_pct"],
                m["avg_gpu_power_w"],
                m["avg_gpu_temp_c"],
                m["avg_cpu_core_clock_mhz"],
                m["avg_cpu_core_max_load_pct"],
                m["avg_cpu_total_load_pct"],
                m["avg_cpu_power_w"],
                m["avg_cpu_temp_c"],
                m["avg_ms_between_presents"],
                m["p99_ms_between_presents"],
                m["avg_ms_between_display_change"],
                m["p99_ms_between_display_change"],
                m["avg_pc_latency_ms"],
            ),
        )
        _touch_project(conn, run_row["project_id"])
        return {"status": "imported", "info": parsed["info"], "metrics": m}


@app.patch("/api/measurements/{measurement_id}")
def toggle_measurement_excluded(measurement_id: int, payload: ExcludeUpdate) -> dict[str, Any]:
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE latency_measurement SET is_excluded = ? WHERE id = ?;",
            (int(payload.is_excluded), measurement_id),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Measurement not found")
        return {"id": measurement_id, "is_excluded": payload.is_excluded}


@app.delete("/api/test-runs/{test_run_id}")
def delete_test_run(test_run_id: int) -> dict[str, str]:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT tr.test_case_id, tc.project_id
            FROM test_run tr
            JOIN test_case tc ON tc.id = tr.test_case_id
            WHERE tr.id = ?;
            """,
            (test_run_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Test run not found")

        conn.execute("DELETE FROM test_run WHERE id = ?;", (test_run_id,))

        # Revert to PLANNED if no runs remain
        remaining = conn.execute(
            "SELECT COUNT(*) AS cnt FROM test_run WHERE test_case_id = ?;", (row["test_case_id"],)
        ).fetchone()["cnt"]
        if remaining == 0:
            conn.execute("UPDATE test_case SET status = 'PLANNED' WHERE id = ?;", (row["test_case_id"],))

        _touch_project(conn, row["project_id"])
        return {"status": "deleted"}


# --- Static Frontend ---

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return {"message": "Latency Lab API is running. Visit /docs to explore endpoints."}
    return FileResponse(index_path)