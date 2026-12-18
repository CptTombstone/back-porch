from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import db
import services
from ui.matrix_planner import build_matrix_planner_state, compute_matrix_plan
from ui.projects import format_compact_sample_count


def _seed_refs(conn: sqlite3.Connection) -> dict[str, int]:
    app_id = int(
        conn.execute(
            "INSERT INTO application (title, executable_name, version) VALUES ('TestGame', 'game.exe', '1.0');"
        ).lastrowid
    )
    disp_id = int(
        conn.execute(
            "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
            "VALUES ('OLED 540', 'OLED', 540, 2560, 1440, 'G-sync-compatible/Freesync');"
        ).lastrowid
    )
    sys_id = int(
        conn.execute(
            "INSERT INTO system_profile (cpu, gpu, gpu_driver) VALUES ('9800X3D', 'RTX 5090', '572.16');"
        ).lastrowid
    )
    os_id = int(
        conn.execute(
            "INSERT INTO operating_system (type, distro, version) VALUES ('Windows', '11 Pro', '26300');"
        ).lastrowid
    )
    tech_row = conn.execute("SELECT id FROM pipeline_technology WHERE name = 'LSFG';").fetchone()
    if tech_row:
        tech_id = int(tech_row["id"])
    else:
        tech_id = int(
            conn.execute(
                "INSERT INTO pipeline_technology (name, vendor, integration_layer, mechanism, reduces_latency, generates_frames) "
                "VALUES ('LSFG', 'Lossless Scaling', 'EXTERNAL_APP', 'OPTICAL_FLOW', 0, 1);"
            ).lastrowid
        )
    cfg_x2 = int(
        conn.execute(
            "INSERT INTO pipeline_tech_config (technology_id, app_version, model_version, mode, multiplier) "
            "VALUES (?, '3.3.0', '4.0', 'FIXED', 2.0);",
            (tech_id,),
        ).lastrowid
    )
    cfg_x4 = int(
        conn.execute(
            "INSERT INTO pipeline_tech_config (technology_id, app_version, model_version, mode, multiplier) "
            "VALUES (?, '3.3.0', '4.0', 'FIXED', 4.0);",
            (tech_id,),
        ).lastrowid
    )
    return {
        "app_id": app_id,
        "disp_id": disp_id,
        "sys_id": sys_id,
        "os_id": os_id,
        "cfg_x2": cfg_x2,
        "cfg_x4": cfg_x4,
    }


def _add_osltt_pm_run(
    conn: sqlite3.Connection,
    case_id: int,
    tag: str,
    shots: list[float],
    pm_total_frames: int | None = None,
) -> int:
    now = "2026-12-18T12:00:00+00:00"
    rid = int(
        conn.execute(
            "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, ?, ?);",
            (case_id, f"Run {tag}", now),
        ).lastrowid
    )
    oc = int(
        conn.execute(
            "INSERT INTO hub_capture (source_system, file_name, file_hash, captured_at) "
            "VALUES ('OSLTT', ?, ?, ?);",
            (f"osltt_{tag}.csv", f"ho_{tag}", now),
        ).lastrowid
    )
    conn.execute(
        "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
        (rid, oc, now),
    )
    for idx, ms in enumerate(shots, start=1):
        conn.execute(
            "INSERT INTO sat_osltt_latency (capture_id, shot_number, click_time_ms, processing_latency_ms, "
            "display_latency_ms, total_system_input_lag_ms, is_excluded) VALUES (?, ?, 0.2, 0.0, ?, ?, 0);",
            (oc, idx, ms - 0.2, ms),
        )
    if pm_total_frames is not None:
        pc = int(
            conn.execute(
                "INSERT INTO hub_capture (source_system, file_name, file_hash, captured_at) "
                "VALUES ('PRESENTMON', ?, ?, ?);",
                (f"pm_{tag}.csv", f"hp_{tag}", now),
            ).lastrowid
        )
        conn.execute(
            "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
            (rid, pc, now),
        )
        conn.execute(
            "INSERT INTO sat_pm_frametime (capture_id, total_frames, avg_ms_between_presents, avg_ms_between_display_change) "
            "VALUES (?, ?, 8.33, 8.33);",
            (pc, int(pm_total_frames)),
        )
    return rid


class TestProjectsPortfolioUpgrade(unittest.TestCase):
    def test_idempotent_target_ci_moe_ms_migration(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_ci_mig_") as td:
            db_path = Path(td) / "legacy_proj.db"
            db.init_db(db_path)

            # Simulate a pre-upgrade DB whose `project` table lacks `target_ci_moe_ms`
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute("PRAGMA foreign_keys = OFF;")
                conn.execute("DROP TABLE project;")
                conn.execute(
                    """
                    CREATE TABLE project (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        description TEXT,
                        target_runs_per_case INTEGER NOT NULL DEFAULT 3,
                        min_valid_shots_per_run INTEGER NOT NULL DEFAULT 30,
                        ts_created TEXT NOT NULL,
                        ts_last_modified TEXT NOT NULL,
                        is_published INTEGER NOT NULL DEFAULT 0
                    );
                    """
                )
                conn.execute(
                    "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Legacy Proj', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');"
                )
                conn.commit()
                conn.execute("PRAGMA foreign_keys = ON;")

            with db.get_connection(db_path) as conn:
                self.assertTrue(db.ensure_project_target_ci_column(conn))
                # Running a second time is a safe idempotent no-op
                self.assertFalse(db.ensure_project_target_ci_column(conn))
                row = conn.execute("SELECT target_ci_moe_ms FROM project WHERE name = 'Legacy Proj';").fetchone()
                self.assertAlmostEqual(float(row["target_ci_moe_ms"]), 2.0, places=4)

    def test_batched_portfolio_metrics_and_dynamic_ci_convergence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_port_") as td:
            db_path = Path(td) / "portfolio.db"
            db.init_db(db_path)

            with db.get_connection(db_path) as conn:
                refs = _seed_refs(conn)
                now = "2026-12-18T12:00:00+00:00"

                # Project A: 2 cases -> Case 1 tight (~±0.4 ms CI across 3 runs), Case 2 wide (~±5 ms CI across 3 runs)
                pid_a = int(
                    conn.execute(
                        "INSERT INTO project (name, target_runs_per_case, min_valid_shots_per_run, target_ci_moe_ms, ts_created, ts_last_modified) "
                        "VALUES ('Proj A', 3, 10, 2.0, ?, ?);",
                        (now, now),
                    ).lastrowid
                )
                # Project B: 1 case with OSLTT only (no PresentMon data)
                pid_b = int(
                    conn.execute(
                        "INSERT INTO project (name, target_runs_per_case, min_valid_shots_per_run, target_ci_moe_ms, ts_created, ts_last_modified) "
                        "VALUES ('Proj B OSLTT Only', 3, 10, 2.0, ?, ?);",
                        (now, now),
                    ).lastrowid
                )
                # Project C: Empty project (0 cases)
                pid_c = int(
                    conn.execute(
                        "INSERT INTO project (name, target_runs_per_case, min_valid_shots_per_run, target_ci_moe_ms, ts_created, ts_last_modified) "
                        "VALUES ('Proj C Empty', 3, 10, 2.0, ?, ?);",
                        (now, now),
                    ).lastrowid
                )

                c_tight = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, status) VALUES (?, ?, ?, 540, 'OFF', 1, 'COMPLETED');",
                        (pid_a, refs["app_id"], refs["disp_id"]),
                    ).lastrowid
                )
                c_wide = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, status) VALUES (?, ?, ?, 240, 'OFF', 1, 'IN-PROGRESS');",
                        (pid_a, refs["app_id"], refs["disp_id"]),
                    ).lastrowid
                )
                c_no_pm = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, status) VALUES (?, ?, ?, 144, 'OFF', 1, 'IN-PROGRESS');",
                        (pid_b, refs["app_id"], refs["disp_id"]),
                    ).lastrowid
                )

                # Tight case: 3 runs x 10 shots = 30 OSLTT shots, 3 x 1200 = 3600 PM frames
                for i, base in enumerate((20.0, 20.1, 20.05), start=1):
                    _add_osltt_pm_run(
                        conn, c_tight, f"tight_{i}", [base + (s % 3) * 0.05 for s in range(10)], pm_total_frames=1200
                    )
                # Wide case: 3 runs x 10 shots = 30 OSLTT shots, 3 x 2500 = 7500 PM frames (large between-run spread)
                for i, base in enumerate((18.0, 25.0, 21.5), start=1):
                    _add_osltt_pm_run(
                        conn, c_wide, f"wide_{i}", [base + (s % 4) * 0.2 for s in range(10)], pm_total_frames=2500
                    )
                # No-PM project: 1 run x 8 shots, no PresentMon capture
                _add_osltt_pm_run(conn, c_no_pm, "nopm_1", [15.0 + s * 0.1 for s in range(8)], pm_total_frames=None)

            services.invalidate_summary_cache()
            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                projs = {p["id"]: p for p in services.list_projects()}

                # Proj A: 60 OSLTT samples, 11,100 PM frames, 1/2 (50%) converged at ±2.0 ms
                self.assertEqual(projs[pid_a]["osltt_sample_count"], 60)
                self.assertEqual(projs[pid_a]["presentmon_sample_count"], 11100)
                self.assertEqual(projs[pid_a]["ci_converged_count"], 1)
                self.assertEqual(projs[pid_a]["ci_converged_pct"], 50)
                self.assertAlmostEqual(projs[pid_a]["target_ci_moe_ms"], 2.0, places=3)

                # Proj B: 8 OSLTT samples, 0 PM frames, 0/1 (0%) converged (only 1 run)
                self.assertEqual(projs[pid_b]["osltt_sample_count"], 8)
                self.assertEqual(projs[pid_b]["presentmon_sample_count"], 0)
                self.assertEqual(projs[pid_b]["ci_converged_count"], 0)
                self.assertEqual(projs[pid_b]["ci_converged_pct"], 0)

                # Proj C: 0 cases -> ci_converged_pct is None
                self.assertEqual(projs[pid_c]["osltt_sample_count"], 0)
                self.assertEqual(projs[pid_c]["presentmon_sample_count"], 0)
                self.assertEqual(projs[pid_c]["ci_converged_count"], 0)
                self.assertIsNone(projs[pid_c]["ci_converged_pct"])

                # Loosening Proj A's target_ci_moe_ms to 15.0 ms dynamically brings convergence to 2/2 (100%)
                services.update_project(pid_a, name="Proj A", target_ci_moe_ms=15.0)
                projs2 = {p["id"]: p for p in services.list_projects()}
                self.assertEqual(projs2[pid_a]["ci_converged_count"], 2)
                self.assertEqual(projs2[pid_a]["ci_converged_pct"], 100)

                # Tightening Proj A's target_ci_moe_ms to 0.1 ms drops convergence
                services.update_project(pid_a, name="Proj A", target_ci_moe_ms=0.1)
                # Check list_test_runs automatically resolves project's target_ci_moe_ms when not overridden
                runs_detail = services.list_test_runs(c_tight)
                self.assertAlmostEqual(runs_detail["run_consistency"]["sufficiency"]["target_moe_ms"], 0.1, places=3)

                # Marking the wide case COMPLETED-PRIVATE excludes it from CI Target metrics (1/1 = 100% at ±2.0 ms)
                services.update_project(pid_a, name="Proj A", target_ci_moe_ms=2.0)
                services.update_test_case_status(c_wide, "COMPLETED-PRIVATE")
                projs3 = {p["id"]: p for p in services.list_projects()}
                self.assertEqual(projs3[pid_a]["test_case_count"], 2)
                self.assertEqual(projs3[pid_a]["ci_target_case_count"], 1)
                self.assertEqual(projs3[pid_a]["ci_converged_count"], 1)
                self.assertEqual(projs3[pid_a]["ci_converged_pct"], 100)

                # Marking the converged case COMPLETED-PRIVATE too leaves 0 publishable cases -> None
                services.update_test_case_status(c_tight, "COMPLETED-PRIVATE")
                projs4 = {p["id"]: p for p in services.list_projects()}
                self.assertEqual(projs4[pid_a]["ci_target_case_count"], 0)
                self.assertEqual(projs4[pid_a]["ci_converged_count"], 0)
                self.assertIsNone(projs4[pid_a]["ci_converged_pct"])

    def test_atomic_create_project_with_matrix_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_atomic_") as td:
            db_path = Path(td) / "atomic.db"
            db.init_db(db_path)
            with db.get_connection(db_path) as conn:
                refs = _seed_refs(conn)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                ref_data = services.get_reference_data()
                # Draft mode (project_id=None) -> all permutations are New
                draft_state = build_matrix_planner_state(ref_data, project_id=None)
                draft_state["varied_tech_stacks"] = [(), (refs["cfg_x2"],), (refs["cfg_x4"],)]
                plan = compute_matrix_plan(draft_state)
                self.assertEqual(len(plan["rows"]), 3)
                self.assertEqual(len(plan["exist_rows"]), 0)
                self.assertEqual(len(plan["selected_rows"]), 3)

                # Atomic creation succeeds: project + 3 cases inserted together
                res = services.create_project_with_matrix(
                    name="Atomic Matrix Project",
                    description="Seeded from wizard",
                    target_runs_per_case=6,
                    min_valid_shots_per_run=25,
                    target_ci_moe_ms=1.5,
                    planned_rows=plan["selected_rows"],
                )
                pid = int(res["project_id"])
                self.assertEqual(res["created_count"], 3)

                # Existing Project Mode (project_id=pid) detects all 3 as Already Exists
                existing_state = build_matrix_planner_state(ref_data, project_id=pid)
                existing_state["varied_tech_stacks"] = [(), (refs["cfg_x2"],), (refs["cfg_x4"],)]
                existing_plan = compute_matrix_plan(existing_state)
                self.assertEqual(len(existing_plan["rows"]), 3)
                self.assertEqual(len(existing_plan["exist_rows"]), 3)
                self.assertEqual(len(existing_plan["new_rows"]), 0)

                # Rollback test: invalid FK display_id inside planned_rows must roll back project creation too
                bad_row = {**plan["selected_rows"][0], "display_id": 999999}
                with self.assertRaises(sqlite3.IntegrityError):
                    services.create_project_with_matrix(
                        name="Should Roll Back",
                        planned_rows=[bad_row],
                    )

            with db.get_connection(db_path) as conn:
                names = [str(r["name"]) for r in conn.execute("SELECT name FROM project;").fetchall()]
                self.assertEqual(names, ["Atomic Matrix Project"])

        # Compact sample count formatter sanity checks
        self.assertEqual(format_compact_sample_count(0), "—")
        self.assertEqual(format_compact_sample_count(4820), "4,820")
        self.assertEqual(format_compact_sample_count(142340), "142.3k")
        self.assertEqual(format_compact_sample_count(1_250_000), "1.25M")


if __name__ == "__main__":
    unittest.main()
