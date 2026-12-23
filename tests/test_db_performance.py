from __future__ import annotations

import logging
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

import db
import services


def _unindexed_fk_columns(conn) -> list[tuple[str, str, str]]:
    """Return any (table, column, ref_table) FK that lacks a leading index."""
    missing: list[tuple[str, str, str]] = []
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
        ).fetchall()
    ]
    for tbl in tables:
        tinfo = conn.execute(f"PRAGMA table_info({tbl});").fetchall()
        pk_cols = [r["name"] for r in tinfo if r["pk"] > 0]
        leading_indexed: set[str] = {pk_cols[0]} if len(pk_cols) == 1 else set()
        for idx in conn.execute(f"PRAGMA index_list({tbl});").fetchall():
            cols = conn.execute(f"PRAGMA index_info('{idx['name']}');").fetchall()
            if cols and cols[0]["name"]:
                leading_indexed.add(cols[0]["name"])
        for fk in conn.execute(f"PRAGMA foreign_key_list({tbl});").fetchall():
            if fk["from"] not in leading_indexed:
                missing.append((tbl, fk["from"], fk["table"]))
    return missing


class TestDbPerformanceAndIndexes(unittest.TestCase):
    def test_all_foreign_keys_have_leading_indexes_and_pragmas_configured(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "perf_schema.db"
            db.init_db(db_path)

            with db.get_connection(db_path) as conn:
                self.assertEqual(_unindexed_fk_columns(conn), [])
                self.assertEqual(str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower(), "wal")
                self.assertEqual(int(conn.execute("PRAGMA foreign_keys;").fetchone()[0]), 1)
                self.assertEqual(int(conn.execute("PRAGMA synchronous;").fetchone()[0]), 1)  # NORMAL
                self.assertEqual(int(conn.execute("PRAGMA busy_timeout;").fetchone()[0]), 5000)
                self.assertEqual(int(conn.execute("PRAGMA temp_store;").fetchone()[0]), 2)  # MEMORY
                self.assertEqual(int(conn.execute("PRAGMA cache_size;").fetchone()[0]), -64000)

    def test_delete_30k_sample_run_fast_clean_and_preserves_exact_pm_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "perf_delete_30k.db"
            db.init_db(db_path)
            services.invalidate_summary_cache()

            with db.get_connection(db_path) as conn:
                now = "2026-12-18 12:00:00"
                app_id = conn.execute(
                    "INSERT INTO application (title, executable_name, version) VALUES ('PerfApp', 'perf.exe', '1.0');"
                ).lastrowid
                disp_id = conn.execute(
                    "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                    "VALUES ('PerfOLED', 'OLED', 360, 2560, 1440, 'G-sync-compatible/Freesync');"
                ).lastrowid
                proj_a = conn.execute(
                    "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Proj A', ?, ?);",
                    (now, now),
                ).lastrowid
                proj_b = conn.execute(
                    "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Proj B', ?, ?);",
                    (now, now),
                ).lastrowid

                # Case A1: OSLTT + 30k PresentMon frames (we'll delete the 30k run)
                case_hw = conn.execute(
                    "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                    "tested_v_sync_condition, tested_vrr_condition, input_stimulus, tech_stack_key, status) "
                    "VALUES (?, ?, ?, 360, 'OFF', 1, 'CLICK', '', 'IN-PROGRESS');",
                    (proj_a, app_id, disp_id),
                ).lastrowid
                # Case A2: PresentMon-only case (verify exact geomean/median/P95 preserved!)
                case_pm_only = conn.execute(
                    "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                    "tested_v_sync_condition, tested_vrr_condition, input_stimulus, tech_stack_key, status) "
                    "VALUES (?, ?, ?, 240, 'OFF', 1, 'CLICK', '', 'IN-PROGRESS');",
                    (proj_a, app_id, disp_id),
                ).lastrowid
                # Case B1: Sibling project case (must stay cached after Proj A deletion)
                case_sib = conn.execute(
                    "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                    "tested_v_sync_condition, tested_vrr_condition, input_stimulus, tech_stack_key, status) "
                    "VALUES (?, ?, ?, 360, 'OFF', 1, 'CLICK', '', 'IN-PROGRESS');",
                    (proj_b, app_id, disp_id),
                ).lastrowid

                # Run 1 on case_hw: 30 OSLTT shots + 30,000 PM latency frames (deletion target)
                big_run_id = conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Big 30k Run', ?);",
                    (case_hw, now),
                ).lastrowid
                cap_big_osltt = conn.execute(
                    "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) VALUES ('OSLTT', 'big_o', 'big_o.csv', ?);",
                    (now,),
                ).lastrowid
                cap_big_pm = conn.execute(
                    "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) VALUES ('PRESENTMON', 'big_pm', 'big_pm.csv', ?);",
                    (now,),
                ).lastrowid
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (big_run_id, cap_big_osltt, now),
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (big_run_id, cap_big_pm, now),
                )
                conn.executemany(
                    "INSERT INTO sat_osltt_latency (capture_id, shot_number, click_time_ms, processing_latency_ms, display_latency_ms, total_system_input_lag_ms, is_excluded) "
                    "VALUES (?, ?, 1.0, 10.0, 5.0, ?, 0);",
                    [(cap_big_osltt, i, 18.0 + (i % 5) * 0.5) for i in range(1, 31)],
                )
                conn.execute(
                    "INSERT INTO sat_pm_hw_telemetry (capture_id, avg_gpu_load_pct, avg_gpu_power_w, avg_gpu_clock_mhz) VALUES (?, 80.0, 320.0, 2750.0);",
                    (cap_big_pm,),
                )
                conn.execute(
                    "INSERT INTO sat_pm_frametime (capture_id, total_frames, avg_ms_between_presents, avg_ms_between_display_change) VALUES (?, 30000, 8.33, 8.33);",
                    (cap_big_pm,),
                )
                db.write_pm_frame_series(
                    conn,
                    cap_big_pm,
                    {
                        "frame_idx": list(range(1, 30001)),
                        "pc_latency_ms": [12.0 + (i % 7) * 0.25 for i in range(1, 30001)],
                        "render_present_latency_ms": [4.0] * 30000,
                        "until_displayed_ms": [6.0] * 30000,
                        "is_excluded": [0] * 30000,
                    },
                )

                # Run 2 on case_hw (kept after deletion)
                keep_run_id = conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Keep Run', ?);",
                    (case_hw, now),
                ).lastrowid
                cap_keep_osltt = conn.execute(
                    "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) VALUES ('OSLTT', 'keep_o', 'keep_o.csv', ?);",
                    (now,),
                ).lastrowid
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (keep_run_id, cap_keep_osltt, now),
                )
                conn.executemany(
                    "INSERT INTO sat_osltt_latency (capture_id, shot_number, total_system_input_lag_ms, is_excluded) VALUES (?, ?, ?, 0);",
                    [(cap_keep_osltt, i, 20.0 + i * 0.1) for i in range(1, 11)],
                )

                # Run on PresentMon-only case (non-trivial distribution so arithmetic mean != geomean)
                pm_only_vals = [10.0, 12.0, 15.0, 20.0, 40.0]
                pm_only_run_id = conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'PM Only Run', ?);",
                    (case_pm_only, now),
                ).lastrowid
                cap_pm_only = conn.execute(
                    "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) VALUES ('PRESENTMON', 'pm_only', 'pm_only.csv', ?);",
                    (now,),
                ).lastrowid
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (pm_only_run_id, cap_pm_only, now),
                )
                db.write_pm_frame_series(
                    conn,
                    cap_pm_only,
                    {
                        "frame_idx": list(range(1, len(pm_only_vals) + 1)),
                        "pc_latency_ms": pm_only_vals,
                        "render_present_latency_ms": [3.0] * len(pm_only_vals),
                        "until_displayed_ms": [5.0] * len(pm_only_vals),
                        "is_excluded": [0] * len(pm_only_vals),
                    },
                )

                # Sibling project run
                sib_run_id = conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Sib Run', ?);",
                    (case_sib, now),
                ).lastrowid
                cap_sib = conn.execute(
                    "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) VALUES ('OSLTT', 'sib_o', 'sib_o.csv', ?);",
                    (now,),
                ).lastrowid
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (sib_run_id, cap_sib, now),
                )
                conn.executemany(
                    "INSERT INTO sat_osltt_latency (capture_id, shot_number, total_system_input_lag_ms, is_excluded) VALUES (?, ?, ?, 0);",
                    [(cap_sib, i, 15.0) for i in range(1, 6)],
                )

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                # Warm both projects
                services.list_test_cases_with_stats(proj_a)
                services.list_test_cases_with_stats(proj_b)
                self.assertTrue(services.is_project_summary_cached(proj_a))
                self.assertTrue(services.is_project_summary_cached(proj_b))

                # Delete the 30,030-row run and verify speed & zero orphans
                t0 = time.perf_counter()
                services.delete_test_run(big_run_id)
                elapsed_s = time.perf_counter() - t0
                self.assertLess(elapsed_s, 1.0, f"Deleting 30k-sample run took too long: {elapsed_s:.3f}s")

                # Affected project A invalidated; sibling project B preserved!
                self.assertFalse(services.is_project_summary_cached(proj_a))
                self.assertTrue(services.is_project_summary_cached(proj_b))

                # Verify zero orphans for the deleted captures
                with db.get_connection(db_path) as conn:
                    self.assertEqual(
                        conn.execute("SELECT COUNT(*) FROM hub_capture WHERE id IN (?, ?);", (cap_big_osltt, cap_big_pm)).fetchone()[0],
                        0,
                    )
                    self.assertEqual(
                        db.get_pm_frame_count(conn, [cap_big_pm]),
                        0,
                    )
                    self.assertEqual(
                        conn.execute("SELECT COUNT(*) FROM sat_osltt_latency WHERE capture_id = ?;", (cap_big_osltt,)).fetchone()[0],
                        0,
                    )
                    self.assertEqual(
                        conn.execute("SELECT COUNT(*) FROM lnk_run_capture WHERE test_run_id = ?;", (big_run_id,)).fetchone()[0],
                        0,
                    )

                # Verify exact geomean/median/P95 semantics preserved for PresentMon-only case
                expected_geomean = float(np.exp(np.mean(np.log(pm_only_vals))))
                expected_median = float(np.median(pm_only_vals))
                expected_p95 = float(np.percentile(pm_only_vals, 95))

                cases_a, _ = services.list_test_cases_with_stats(proj_a)
                pm_case = next(c for c in cases_a if c["id"] == case_pm_only)
                self.assertEqual(pm_case["latency_source"]["source_metric"], "PM_PC_LATENCY")
                self.assertAlmostEqual(pm_case["stats"]["geomean"], expected_geomean, places=6)
                self.assertAlmostEqual(pm_case["stats"]["median"], expected_median, places=6)
                self.assertAlmostEqual(pm_case["stats"]["p95"], expected_p95, places=6)

                pm_runs_res = services.list_test_runs(case_pm_only)
                self.assertEqual(pm_runs_res["case_primary_metric"], "PM_PC_LATENCY")
                self.assertEqual(len(pm_runs_res["runs"][0]["measurements"]), len(pm_only_vals))
                self.assertAlmostEqual(pm_runs_res["aggregate_stats"]["geomean"], expected_geomean, places=6)
                self.assertAlmostEqual(pm_runs_res["aggregate_stats"]["median"], expected_median, places=6)

    def test_slow_operation_profiler_opt_in(self) -> None:
        with patch.dict(os.environ, {"LATENCY_LAB_PROFILE": "0"}, clear=False):
            with self.assertNoLogs("latency_lab.profile", level="WARNING"):
                services.log_slow_operation("dummy_op", 250.0, threshold_ms=50.0)

        with patch.dict(os.environ, {"LATENCY_LAB_PROFILE": "1"}, clear=False):
            with self.assertLogs("latency_lab.profile", level=logging.WARNING) as cm:
                services.log_slow_operation("dummy_op", 123.4, threshold_ms=50.0, detail="rows=30000")
            self.assertTrue(any("dummy_op" in msg and "123.4" in msg for msg in cm.output))


if __name__ == "__main__":
    unittest.main()
