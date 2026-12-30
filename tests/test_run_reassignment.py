from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis.misplaced_runs import detect_misplaced_runs
import db
from db import (
    get_connection,
    init_db,
    reassign_run_to_case,
    undo_run_reassignment,
    upsert_hardware_snapshot,
    write_pm_frame_series,
)
from db_merge import merge_database
import services


def _make_ram_profile(profile_id: int, name: str, ram_mts: int, mclk_mhz: float) -> dict:
    return {
        "id": profile_id,
        "domain": "ram",
        "name": name,
        "satellite": {
            "ram_mts": ram_mts,
            "mclk_mhz": mclk_mhz,
            "uclk_mclk_ratio": "1:1",
            "fclk_mhz": 2000.0,
        },
    }


def _make_hw_snapshot(ram_mts: int, mclk_mhz: float, *, bios_version: str = "2401", bclk_mhz: float = 100.0) -> dict:
    return {
        "config": {
            "smbios": {
                "bios_version": bios_version,
                "configured_ram_mts": ram_mts,
                "memory_type": "DDR5",
            },
            "tuning": {
                "mclk_mhz": mclk_mhz,
                "uclk_mclk_ratio": "1:1",
                "fclk_mhz": 2000.0,
                "bclk_mhz": bclk_mhz,
            },
        },
        "raw_sources": {
            "tuning_raw": {
                "mclk_mhz": mclk_mhz,
                "uclk_mclk_ratio": "1:1",
                "fclk_mhz": 2000.0,
                "bclk_mhz": bclk_mhz,
            }
        },
    }


class TestMisplacedRunDetector(unittest.TestCase):
    def test_tier1_hardware_snapshot_mismatch(self) -> None:
        cases = [
            {"id": 101, "app_title": "Cyberpunk 2077", "app_executable": "Cyberpunk2077.exe"},
            {"id": 102, "app_title": "Cyberpunk 2077", "app_executable": "Cyberpunk2077.exe"},
        ]
        profiles_by_case = {
            101: {"ram": _make_ram_profile(1, "DDR5-6200", 6200, 3100.0)},
            102: {"ram": _make_ram_profile(2, "DDR5-4800", 4800, 2400.0)},
        }
        snaps = {
            "hash_6200": _make_hw_snapshot(6200, 3100.0),
            "hash_4800": _make_hw_snapshot(4800, 2400.0),
        }
        captures = [
            {"id": 1, "test_case_id": 101, "hw_snapshot_hash": "hash_6200", "game_exe": "Cyberpunk2077.exe", "avg_fps": 140.0},
            {"id": 2, "test_case_id": 101, "hw_snapshot_hash": "hash_4800", "game_exe": "Cyberpunk2077.exe", "avg_fps": 118.0},
            {"id": 3, "test_case_id": 102, "hw_snapshot_hash": "hash_4800", "game_exe": "Cyberpunk2077.exe", "avg_fps": 119.0},
        ]

        findings = detect_misplaced_runs(
            cases,
            captures,
            profiles_by_case=profiles_by_case,
            snapshots_by_hash=snaps,
        )
        self.assertNotIn(1, findings)
        self.assertNotIn(3, findings)
        self.assertIn(2, findings)
        f = findings[2]
        self.assertEqual(f["severity"], "misplaced_likely")
        self.assertEqual(f["confidence"], "high")
        self.assertEqual(f["suggested_case_id"], 102)
        self.assertTrue(any("4800" in r and "6200" in r for r in f["reasons"]))
        self.assertTrue(f["candidates"][0]["tier2_corroborated"])

    def test_tier1_star_citizen_location_mismatch(self) -> None:
        cases = [
            {"id": 144, "app_title": "Star Citizen", "app_executable": "StarCitizen.exe", "scene_name": "Hurston"},
            {"id": 145, "app_title": "Star Citizen", "app_executable": "StarCitizen.exe", "scene_name": "Security Post Kareah"},
        ]
        captures = [
            {
                "id": 10,
                "test_case_id": 144,
                "game_exe": "StarCitizen.exe",
                "sc_telemetry": {"location_hierarchy": "Stanton > Hurston > Lorville"},
                "avg_fps": 88.0,
            },
            {
                "id": 11,
                "test_case_id": 145,
                "game_exe": "StarCitizen.exe",
                "sc_telemetry": {"location_hierarchy": "Stanton > Crusader > Cellin > Security Post Kareah"},
                "avg_fps": 145.0,
            },
            {
                "id": 12,
                "test_case_id": 145,
                "game_exe": "StarCitizen.exe",
                "sc_telemetry": {"location_hierarchy": "Stanton > Hurston > Lorville"},
                "avg_fps": 86.0,
            },
        ]

        findings = detect_misplaced_runs(cases, captures)
        self.assertNotIn(10, findings)
        self.assertNotIn(11, findings)
        self.assertIn(12, findings)
        f = findings[12]
        self.assertEqual(f["severity"], "misplaced_likely")
        self.assertEqual(f["suggested_case_id"], 144)
        self.assertEqual(f["confidence"], "high")
        self.assertTrue(any("Lorville" in r for r in f["reasons"]))

    def test_tier1_fg_multiplier_mismatch_and_unobservable_fg_skip(self) -> None:
        fg3_stage = {
            "technology_name": "DLSS-MFG",
            "stage_category": "frame_gen",
            "generates_frames": 1,
            "mode": "FIXED",
            "multiplier": 3.0,
            "integration_layer": "IN_GAME",
        }
        lsfg_stage = {
            "technology_name": "LSFG",
            "stage_category": "frame_gen",
            "generates_frames": 1,
            "mode": "FIXED",
            "multiplier": 2.0,
            "integration_layer": "EXTERNAL_APP",
        }
        cases = [
            {"id": 201, "app_title": "Cyberpunk 2077", "app_executable": "Cyberpunk2077.exe", "tech_stack": []},
            {"id": 202, "app_title": "Cyberpunk 2077", "app_executable": "Cyberpunk2077.exe", "tech_stack": [fg3_stage]},
            {"id": 203, "app_title": "Cyberpunk 2077", "app_executable": "Cyberpunk2077.exe", "tech_stack": [lsfg_stage]},
        ]
        captures = [
            # Baseline case: 60 display / 60 present (ratio 1.0)
            {"id": 20, "test_case_id": 201, "display_fps": 60.0, "present_fps": 60.0},
            # FG X3 case: valid 180/60 (ratio 3.0) + misplaced baseline 60/60 (ratio 1.0)
            {"id": 21, "test_case_id": 202, "display_fps": 180.0, "present_fps": 60.0},
            {"id": 22, "test_case_id": 202, "display_fps": 60.0, "present_fps": 60.0},
            # External-app LSFG case: PresentMon sees 1.0x on game exe -> must NOT false-positive
            {"id": 23, "test_case_id": 203, "display_fps": 60.0, "present_fps": 60.0},
        ]

        findings = detect_misplaced_runs(cases, captures)
        self.assertNotIn(20, findings)
        self.assertNotIn(21, findings)
        self.assertNotIn(23, findings)
        self.assertIn(22, findings)
        self.assertEqual(findings[22]["severity"], "misplaced_likely")
        self.assertEqual(findings[22]["suggested_case_id"], 201)

    def test_tier1_app_executable_and_display_mismatch(self) -> None:
        cases = [
            {
                "id": 301,
                "app_title": "Cyberpunk 2077",
                "app_executable": "Cyberpunk2077.exe",
                "tested_resolution_w": 2560,
                "tested_resolution_h": 1440,
                "tested_refresh_rate_hz": 240.0,
            },
            {
                "id": 302,
                "app_title": "Star Citizen",
                "app_executable": "StarCitizen.exe",
                "tested_resolution_w": 3840,
                "tested_resolution_h": 2160,
                "tested_refresh_rate_hz": 120.0,
            },
        ]
        captures = [
            {
                "id": 30,
                "test_case_id": 301,
                "game_exe": "StarCitizen.exe",
                "run_environment": {"display_resolution": "3840x2160", "display_refresh_hz": 119.98},
            },
        ]

        findings = detect_misplaced_runs(cases, captures)
        self.assertIn(30, findings)
        self.assertEqual(findings[30]["severity"], "misplaced_likely")
        self.assertEqual(findings[30]["confidence"], "high")
        self.assertEqual(findings[30]["suggested_case_id"], 302)

    def test_tier2_scientific_guardrail_never_suggests_move_without_tier1_mismatch(self) -> None:
        cases = [
            {"id": 401, "app_title": "Star Citizen", "app_executable": "StarCitizen.exe", "scene_name": "Hurston"},
            {"id": 402, "app_title": "Star Citizen", "app_executable": "StarCitizen.exe", "scene_name": "Orison"},
        ]
        profiles_by_case = {
            401: {"ram": _make_ram_profile(1, "DDR5-6200", 6200, 3100.0)},
            402: {"ram": _make_ram_profile(1, "DDR5-6200", 6200, 3100.0)},
        }
        snaps = {"h6200": _make_hw_snapshot(6200, 3100.0)}

        # Case 401 has 4 runs all matching DDR5-6200 + Hurston + StarCitizen.exe + 1.0x FG.
        # Run 44 has a massive genuine regression (65 FPS vs ~120 FPS), matching Case 402's 65 FPS.
        captures = [
            {
                "id": 41,
                "test_case_id": 401,
                "hw_snapshot_hash": "h6200",
                "game_exe": "StarCitizen.exe",
                "sc_telemetry": {"location_hierarchy": "Stanton > Hurston > Lorville"},
                "display_fps": 120.0,
                "present_fps": 120.0,
                "geomean": 24.0,
            },
            {
                "id": 42,
                "test_case_id": 401,
                "hw_snapshot_hash": "h6200",
                "game_exe": "StarCitizen.exe",
                "sc_telemetry": {"location_hierarchy": "Stanton > Hurston > Lorville"},
                "display_fps": 121.0,
                "present_fps": 121.0,
                "geomean": 24.5,
            },
            {
                "id": 43,
                "test_case_id": 401,
                "hw_snapshot_hash": "h6200",
                "game_exe": "StarCitizen.exe",
                "sc_telemetry": {"location_hierarchy": "Stanton > Hurston > Lorville"},
                "display_fps": 119.5,
                "present_fps": 119.5,
                "geomean": 24.2,
            },
            {
                "id": 44,
                "test_case_id": 401,
                "hw_snapshot_hash": "h6200",
                "game_exe": "StarCitizen.exe",
                "sc_telemetry": {"location_hierarchy": "Stanton > Hurston > Lorville"},
                "display_fps": 65.0,
                "present_fps": 65.0,
                "geomean": 48.0,
            },
            # Case 402 happens to run at 65 FPS too
            {
                "id": 45,
                "test_case_id": 402,
                "hw_snapshot_hash": "h6200",
                "game_exe": "StarCitizen.exe",
                "sc_telemetry": {"location_hierarchy": "Stanton > Crusader > Orison"},
                "display_fps": 65.0,
                "present_fps": 65.0,
                "geomean": 48.0,
            },
        ]

        findings = detect_misplaced_runs(
            cases,
            captures,
            profiles_by_case=profiles_by_case,
            snapshots_by_hash=snaps,
        )
        self.assertIn(44, findings)
        f = findings[44]
        self.assertEqual(f["severity"], "metric_outlier")
        self.assertEqual(f["confidence"], "advisory")
        self.assertIsNone(f["suggested_case_id"])
        self.assertIsNone(f["suggested_case_label"])
        self.assertEqual(f["candidates"], [])

        # With n < 4 runs in case 401, Run 44 must not even emit metric_outlier (and never suggests moving)
        findings_small = detect_misplaced_runs(
            cases,
            [c for c in captures if c["id"] != 43],
            profiles_by_case=profiles_by_case,
            snapshots_by_hash=snaps,
        )
        self.assertNotIn(44, findings_small)


class TestRunReassignmentAndUndo(unittest.TestCase):
    def _seed_project(self, db_path: Path) -> dict[str, int | str]:
        init_db(db_path)
        now = "2026-12-30T10:00:00+00:00"
        with get_connection(db_path) as conn:
            pid = int(
                conn.execute(
                    "INSERT INTO project (name, ts_created, ts_last_modified) VALUES (?, ?, ?);",
                    ("Reassignment Project", now, now),
                ).lastrowid
            )
            app_id = int(
                conn.execute(
                    "INSERT INTO application (title, executable_name) VALUES (?, ?);",
                    ("Star Citizen", "StarCitizen.exe"),
                ).lastrowid
            )
            sc_hurston = int(
                conn.execute(
                    "INSERT INTO application_scene (application_id, name) VALUES (?, ?);",
                    (app_id, "Hurston"),
                ).lastrowid
            )
            sc_spk = int(
                conn.execute(
                    "INSERT INTO application_scene (application_id, name) VALUES (?, ?);",
                    (app_id, "Security Post Kareah"),
                ).lastrowid
            )
            os_id = int(
                conn.execute(
                    "INSERT INTO operating_system (type, version) VALUES ('Windows', '11');"
                ).lastrowid
            )
            sys_id = int(
                conn.execute(
                    "INSERT INTO system_profile (cpu, gpu) VALUES ('9800X3D', 'RTX 5090');"
                ).lastrowid
            )
            disp_id = int(
                conn.execute(
                    """
                    INSERT INTO display (
                        model, display_panel_type, max_refresh_rate,
                        max_resolution_w, max_resolution_h, vrr_type
                    ) VALUES ('LG OLED', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                    """
                ).lastrowid
            )

            # Case A (Hurston, PLANNED — empty target)
            tc_a = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        uid, project_id, application_id, scene_id, operating_system_id, system_profile_id,
                        display_id, tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                    ) VALUES ('uid-case-a', ?, ?, ?, ?, ?, ?, 240, 'OFF', 1, 'PLANNED');
                    """,
                    (pid, app_id, sc_hurston, os_id, sys_id, disp_id),
                ).lastrowid
            )
            # Case B (SPK, IN-PROGRESS — holds a misplaced Hurston run with companion OSLTT + PresentMon)
            tc_b = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        uid, project_id, application_id, scene_id, operating_system_id, system_profile_id,
                        display_id, tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                    ) VALUES ('uid-case-b', ?, ?, ?, ?, ?, ?, 240, 'OFF', 1, 'IN-PROGRESS');
                    """,
                    (pid, app_id, sc_spk, os_id, sys_id, disp_id),
                ).lastrowid
            )

            snap_hash = upsert_hardware_snapshot(
                conn,
                {
                    "snapshot_hash": "a" * 64,
                    "schema_version": 1,
                    "created_at": now,
                    "summary_label": "DDR5-6200",
                    "config": _make_hw_snapshot(6200, 3100.0)["config"],
                    "raw_sources": _make_hw_snapshot(6200, 3100.0)["raw_sources"],
                },
            )

            # Run 1 (paired OSLTT + PresentMon + SC telemetry + waveform) inside Case B
            run1_id = int(
                conn.execute(
                    """
                    INSERT INTO test_run (
                        uid, test_case_id, title, run_timestamp, game_exe, hw_snapshot_hash
                    ) VALUES ('uid-run-1', ?, 'Run 1', ?, 'StarCitizen.exe', ?);
                    """,
                    (tc_b, now, snap_hash),
                ).lastrowid
            )

            cap_osltt = int(
                conn.execute(
                    """
                    INSERT INTO hub_capture (uid, source_system, file_hash, file_name, captured_at)
                    VALUES ('uid-cap-osltt', 'OSLTT', 'hash-osltt-1', 'osltt_1.csv', ?);
                    """,
                    (now,),
                ).lastrowid
            )
            cap_pm = int(
                conn.execute(
                    """
                    INSERT INTO hub_capture (uid, source_system, file_hash, file_name, captured_at)
                    VALUES ('uid-cap-pm', 'PRESENTMON', 'hash-pm-1', 'pm_1.csv', ?);
                    """,
                    (now,),
                ).lastrowid
            )
            conn.execute(
                "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                (run1_id, cap_osltt, now),
            )
            conn.execute(
                "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                (run1_id, cap_pm, now),
            )
            for shot_i, ms in enumerate((25.1, 25.4, 24.9, 25.2, 25.0), start=1):
                conn.execute(
                    """
                    INSERT INTO sat_osltt_latency (
                        capture_id, shot_number, click_time_ms, processing_latency_ms,
                        display_latency_ms, total_system_input_lag_ms, is_excluded
                    ) VALUES (?, ?, 0.02, 0.0, ?, ?, 0);
                    """,
                    (cap_osltt, shot_i, ms - 0.02, ms),
                )
            conn.execute(
                """
                INSERT INTO sat_osltt_waveform (
                    capture_id, shot_index, sample_count, sample_interval_us, adc_blob
                ) VALUES (?, 1, 10, 100.0, ?);
                """,
                (cap_osltt, b"\x01\x02\x03\x04"),
            )
            conn.execute(
                """
                INSERT INTO sat_pm_frametime (
                    capture_id, app_exe, avg_ms_between_presents, avg_ms_between_display_change
                ) VALUES (?, 'StarCitizen.exe', 11.5, 11.5);
                """,
                (cap_pm,),
            )
            write_pm_frame_series(
                conn,
                cap_pm,
                {
                    "frame_idx": [1, 2, 3],
                    "time_in_seconds": [0.01, 0.02, 0.03],
                    "pc_latency_ms": [18.0, 18.2, 17.9],
                    "is_excluded": [0, 0, 0],
                },
            )
            conn.execute(
                """
                INSERT INTO sat_sc_telemetry_meta (capture_id, sample_count, location_hierarchy)
                VALUES (?, 20, 'Stanton > Hurston > Lorville');
                """,
                (cap_pm,),
            )
            # Queue rows: Case B completed by run1, Case A pending
            q_b = int(
                conn.execute(
                    """
                    INSERT INTO project_run_queue (project_id, block_index, position, test_case_id, status, completed_run_id)
                    VALUES (?, 1, 0, ?, 'completed', ?);
                    """,
                    (pid, tc_b, run1_id),
                ).lastrowid
            )
            q_a = int(
                conn.execute(
                    """
                    INSERT INTO project_run_queue (project_id, block_index, position, test_case_id, status, completed_run_id)
                    VALUES (?, 1, 1, ?, 'pending', NULL);
                    """,
                    (pid, tc_a),
                ).lastrowid
            )

        return {
            "project_id": pid,
            "tc_a": tc_a,
            "tc_b": tc_b,
            "run1_id": run1_id,
            "cap_osltt": cap_osltt,
            "cap_pm": cap_pm,
            "snap_hash": snap_hash,
            "q_a": q_a,
            "q_b": q_b,
        }

    def test_reassign_companion_captures_status_lifecycle_noop_and_undo(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_reassign_") as tmp:
            db_path = Path(tmp) / "bp.db"
            ids = self._seed_project(db_path)

            with get_connection(db_path) as conn:
                # No-op when target == source
                noop = reassign_run_to_case(conn, int(ids["run1_id"]), int(ids["tc_b"]))
                self.assertTrue(noop["noop"])

                # Move paired OSLTT + PresentMon run from Case B -> Case A
                receipt = reassign_run_to_case(conn, int(ids["run1_id"]), int(ids["tc_a"]))
                self.assertFalse(receipt["noop"])
                self.assertEqual(receipt["source_case_id"], ids["tc_b"])
                self.assertEqual(receipt["target_case_id"], ids["tc_a"])
                self.assertEqual(sorted(receipt["moved_capture_ids"]), sorted([ids["cap_osltt"], ids["cap_pm"]]))
                self.assertEqual(receipt["companion_count"], 1)
                self.assertEqual(receipt["prev_source_status"], "IN-PROGRESS")
                self.assertEqual(receipt["prev_target_status"], "PLANNED")

                # Verify run moved, updated_at set, raw satellites & hw_snapshot_hash intact
                r_row = conn.execute("SELECT * FROM test_run WHERE id = ?;", (ids["run1_id"],)).fetchone()
                self.assertEqual(int(r_row["test_case_id"]), ids["tc_a"])
                self.assertEqual(r_row["hw_snapshot_hash"], ids["snap_hash"])
                self.assertIsNotNone(r_row["updated_at"])

                linked_caps = sorted(
                    int(r["capture_id"])
                    for r in conn.execute(
                        "SELECT capture_id FROM lnk_run_capture WHERE test_run_id = ?;",
                        (ids["run1_id"],),
                    ).fetchall()
                )
                self.assertEqual(linked_caps, sorted([ids["cap_osltt"], ids["cap_pm"]]))
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM sat_osltt_latency WHERE capture_id = ?;", (ids["cap_osltt"],)).fetchone()[0],
                    5,
                )
                self.assertEqual(
                    conn.execute("SELECT adc_blob FROM sat_osltt_waveform WHERE capture_id = ?;", (ids["cap_osltt"],)).fetchone()[0],
                    b"\x01\x02\x03\x04",
                )

                # Case statuses updated: target PLANNED -> IN-PROGRESS, empty source IN-PROGRESS -> PLANNED
                st_a = conn.execute("SELECT status, updated_at FROM test_case WHERE id = ?;", (ids["tc_a"],)).fetchone()
                st_b = conn.execute("SELECT status, updated_at FROM test_case WHERE id = ?;", (ids["tc_b"],)).fetchone()
                self.assertEqual(st_a["status"], "IN-PROGRESS")
                self.assertEqual(st_b["status"], "PLANNED")
                self.assertIsNotNone(st_a["updated_at"])
                self.assertIsNotNone(st_b["updated_at"])

                # Queue pointers shifted cleanly
                qa_row = conn.execute("SELECT status, completed_run_id FROM project_run_queue WHERE id = ?;", (ids["q_a"],)).fetchone()
                qb_row = conn.execute("SELECT status, completed_run_id FROM project_run_queue WHERE id = ?;", (ids["q_b"],)).fetchone()
                self.assertEqual(qa_row["status"], "completed")
                self.assertEqual(int(qa_row["completed_run_id"]), ids["run1_id"])
                self.assertEqual(qb_row["status"], "pending")
                self.assertIsNone(qb_row["completed_run_id"])

                # Undo restores exact prior test_case_id, statuses, and queue state
                undone = undo_run_reassignment(conn, receipt)
                self.assertTrue(undone["undone"])
                self.assertEqual(
                    int(conn.execute("SELECT test_case_id FROM test_run WHERE id = ?;", (ids["run1_id"],)).fetchone()[0]),
                    ids["tc_b"],
                )
                self.assertEqual(
                    conn.execute("SELECT status FROM test_case WHERE id = ?;", (ids["tc_a"],)).fetchone()[0],
                    "PLANNED",
                )
                self.assertEqual(
                    conn.execute("SELECT status FROM test_case WHERE id = ?;", (ids["tc_b"],)).fetchone()[0],
                    "IN-PROGRESS",
                )
                qa_back = conn.execute("SELECT status, completed_run_id FROM project_run_queue WHERE id = ?;", (ids["q_a"],)).fetchone()
                qb_back = conn.execute("SELECT status, completed_run_id FROM project_run_queue WHERE id = ?;", (ids["q_b"],)).fetchone()
                self.assertEqual(qa_back["status"], "pending")
                self.assertIsNone(qa_back["completed_run_id"])
                self.assertEqual(qb_back["status"], "completed")
                self.assertEqual(int(qb_back["completed_run_id"]), ids["run1_id"])

                # Fail-soft undo when run was subsequently deleted
                conn.execute("DELETE FROM test_run WHERE id = ?;", (ids["run1_id"],))
                soft = undo_run_reassignment(conn, receipt)
                self.assertFalse(soft["undone"])
                self.assertEqual(soft["reason"], "run_deleted")

    def test_services_end_to_end_detection_move_undo_and_db_merge_sync(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_reassign_e2e_") as tmp:
            db_path = Path(tmp) / "primary.db"
            replica_path = Path(tmp) / "replica.db"
            ids = self._seed_project(db_path)

            # Checkpoint WAL and copy primary -> replica BEFORE reassignment so both share UIDs
            with get_connection(db_path) as c0:
                c0.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            replica_path.write_bytes(db_path.read_bytes())

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
                cases_before, _ = services.list_test_cases_with_stats(int(ids["project_id"]))
                by_id = {int(c["id"]): c for c in cases_before}
                # Run 1 in Case B (SPK) observed Hurston -> flagged as misplaced_likely -> Case A
                f_before = by_id[int(ids["tc_b"])]["misplaced_runs"].get(int(ids["run1_id"]))
                self.assertIsNotNone(f_before)
                self.assertEqual(f_before["severity"], "misplaced_likely")
                self.assertEqual(f_before["suggested_case_id"], ids["tc_a"])

                # Execute move through services (invalidates caches)
                receipt = services.reassign_run_to_case(int(ids["run1_id"]), int(ids["tc_a"]))
                self.assertFalse(receipt["noop"])

                cases_after, _ = services.list_test_cases_with_stats(int(ids["project_id"]))
                by_id_after = {int(c["id"]): c for c in cases_after}
                self.assertEqual(by_id_after[int(ids["tc_a"])]["run_count"], 1)
                self.assertEqual(by_id_after[int(ids["tc_b"])]["run_count"], 0)
                # Once moved to Hurston case, misplaced flag disappears cleanly
                self.assertEqual(by_id_after[int(ids["tc_a"])]["misplaced_runs"], {})

                # Merge primary (with reassigned run + newer updated_at) into replica -> syncs test_case_id!
                merge_database(replica_path, db_path, dry_run=False)
                with get_connection(replica_path) as rconn:
                    rep_tc = int(
                        rconn.execute(
                            "SELECT test_case_id FROM test_run WHERE uid = 'uid-run-1';"
                        ).fetchone()[0]
                    )
                    rep_case_a = int(
                        rconn.execute("SELECT id FROM test_case WHERE uid = 'uid-case-a';").fetchone()[0]
                    )
                    self.assertEqual(rep_tc, rep_case_a)

                # Undo via services restores Case B and re-flags misplaced run
                undo_res = services.undo_run_reassignment(receipt)
                self.assertTrue(undo_res["undone"])
                cases_undone, _ = services.list_test_cases_with_stats(int(ids["project_id"]))
                by_id_undone = {int(c["id"]): c for c in cases_undone}
                self.assertEqual(by_id_undone[int(ids["tc_b"])]["run_count"], 1)
                self.assertEqual(by_id_undone[int(ids["tc_a"])]["run_count"], 0)


if __name__ == "__main__":
    unittest.main()
