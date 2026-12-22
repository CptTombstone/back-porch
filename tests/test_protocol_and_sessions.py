from __future__ import annotations

import os
from pathlib import Path
import random
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from capture.process_identity import (
    CaptureProcessSnapshot,
    ProcessIdentity,
    build_session_key,
    get_process_identity,
    resolve_capture_processes,
)
import db
import services


def _seed_protocol_project(db_path: Path, *, num_cases: int = 3) -> dict[str, int | list[int]]:
    db.init_db(db_path)
    services.invalidate_summary_cache()
    now = "2026-12-22 12:00:00"
    with db.get_connection(db_path) as conn:
        pid = int(
            conn.execute(
                "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('RCBD Project', ?, ?);",
                (now, now),
            ).lastrowid
        )
        app_id = int(
            conn.execute(
                "INSERT INTO application (title, executable_name, version) VALUES ('Cyberpunk 2077', 'Cyberpunk2077.exe', '2.2');"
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
        case_ids: list[int] = []
        for idx in range(num_cases):
            cid = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        project_id, application_id, display_id,
                        tested_refresh_rate_hz, tested_v_sync_condition,
                        tested_vrr_condition, tested_framerate_cap,
                        input_stimulus, tech_stack_key, status
                    ) VALUES (?, ?, ?, 240, 'OFF', 1, ?, 'CLICK', '', 'PLANNED');
                    """,
                    (pid, app_id, disp_id, 60 + idx * 30),
                ).lastrowid
            )
            case_ids.append(cid)
    return {"project_id": pid, "app_id": app_id, "display_id": disp_id, "case_ids": case_ids}


def _insert_run_with_session(
    db_path: Path,
    case_id: int,
    title: str,
    *,
    game: ProcessIdentity | None = None,
    scaler: ProcessIdentity | None = None,
) -> int:
    snap = CaptureProcessSnapshot(game=game, scaler=scaler)
    fields = snap.to_db_fields()
    with db.get_connection(db_path) as conn:
        run_id = int(
            conn.execute(
                """
                INSERT INTO test_run (
                    test_case_id, title, run_timestamp,
                    game_exe, game_pid, game_start_time_ms, game_session_key,
                    scaler_exe, scaler_pid, scaler_start_time_ms, scaler_session_key
                ) VALUES (?, ?, '2026-12-22 12:05:00', ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    int(case_id),
                    title,
                    fields["game_exe"],
                    fields["game_pid"],
                    fields["game_start_time_ms"],
                    fields["game_session_key"],
                    fields["scaler_exe"],
                    fields["scaler_pid"],
                    fields["scaler_start_time_ms"],
                    fields["scaler_session_key"],
                ),
            ).lastrowid
        )
        cap_id = int(
            conn.execute(
                """
                INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at)
                VALUES ('OSLTT', ?, ?, '2026-12-22 12:05:00');
                """,
                (f"hash-{run_id}-{title}", f"{title}.csv"),
            ).lastrowid
        )
        conn.execute(
            "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-12-22 12:05:00');",
            (run_id, cap_id),
        )
        conn.executemany(
            """
            INSERT INTO sat_osltt_latency (capture_id, shot_number, total_system_input_lag_ms, is_excluded)
            VALUES (?, ?, ?, 0);
            """,
            [(cap_id, i, 25.0 + i * 0.2) for i in range(1, 6)],
        )
    return run_id


class TestRcbdQueueIntegrity(unittest.TestCase):
    def test_block_contains_each_active_case_once_and_excludes_private_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "rcbd_basic.db"
            ids = _seed_protocol_project(db_path, num_cases=4)
            pid = int(ids["project_id"])
            cids = list(ids["case_ids"])  # type: ignore[arg-type]

            with db.get_connection(db_path) as conn:
                conn.execute("UPDATE test_case SET status = 'COMPLETED-PRIVATE' WHERE id = ?;", (cids[3],))

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                q = services.get_or_init_project_queue(pid, rng=random.Random(42))

            self.assertEqual(q["block_index"], 1)
            self.assertEqual(q["total_count"], 3)
            self.assertEqual(sorted(it["test_case_id"] for it in q["items"]), sorted(cids[:3]))
            self.assertNotIn(cids[3], [it["test_case_id"] for it in q["items"]])
            self.assertTrue(all(it["status"] == "pending" for it in q["items"]))

    def test_block_boundary_anti_repeat_across_many_rollovers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "rcbd_boundary.db"
            # 2-case worst case: naive shuffle repeats across block boundary 50% of the time!
            ids = _seed_protocol_project(db_path, num_cases=2)
            pid = int(ids["project_id"])

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                rng = random.Random(12345)
                q = services.get_or_init_project_queue(pid, rng=rng)
                for block_num in range(1, 25):
                    self.assertEqual(q["block_index"], block_num)
                    order = [it["test_case_id"] for it in q["items"]]
                    self.assertEqual(len(set(order)), 2)

                    # Complete every item in order
                    last_cid = None
                    for idx, cid in enumerate(order):
                        run_id = _insert_run_with_session(db_path, cid, f"B{block_num}_R{idx}")
                        services.complete_queue_step_for_run(pid, cid, run_id, rng=rng)
                        last_cid = cid

                    q_next = services.get_or_init_project_queue(pid, rng=rng)
                    self.assertEqual(q_next["block_index"], block_num + 1)
                    first_next = q_next["items"][0]["test_case_id"]
                    self.assertNotEqual(
                        first_next,
                        last_cid,
                        f"Block {block_num + 1} started with {first_next}, repeating Block {block_num} end {last_cid}",
                    )
                    q = q_next

    def test_reshuffle_preserves_completed_and_skipped_slots(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "rcbd_reshuffle.db"
            ids = _seed_protocol_project(db_path, num_cases=5)
            pid = int(ids["project_id"])

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                q1 = services.get_or_init_project_queue(pid, rng=random.Random(7))
                first_item = q1["items"][0]
                second_item = q1["items"][1]

                rid = _insert_run_with_session(db_path, first_item["test_case_id"], "R1")
                self.assertTrue(services.complete_queue_step_for_run(pid, first_item["test_case_id"], rid))
                services.skip_queue_step(second_item["id"])

                q_before = services.get_or_init_project_queue(pid)
                fixed_before = [
                    (it["id"], it["position"], it["test_case_id"], it["status"], it["completed_run_id"])
                    for it in q_before["items"]
                    if it["status"] != "pending"
                ]
                pending_cases_before = sorted(
                    it["test_case_id"] for it in q_before["items"] if it["status"] == "pending"
                )

                q_after = services.reshuffle_pending_block(pid, rng=random.Random(99))
                fixed_after = [
                    (it["id"], it["position"], it["test_case_id"], it["status"], it["completed_run_id"])
                    for it in q_after["items"]
                    if it["status"] != "pending"
                ]
                pending_cases_after = sorted(
                    it["test_case_id"] for it in q_after["items"] if it["status"] == "pending"
                )

            self.assertEqual(fixed_before, fixed_after)
            self.assertEqual(pending_cases_before, pending_cases_after)
            self.assertEqual(q_after["completed_count"], 1)
            self.assertEqual(q_after["skipped_count"], 1)
            self.assertEqual(q_after["pending_count"], 3)

    def test_dynamic_case_addition_and_auto_advance_on_run_import(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "rcbd_dynamic.db"
            ids = _seed_protocol_project(db_path, num_cases=2)
            pid = int(ids["project_id"])
            app_id = int(ids["app_id"])
            disp_id = int(ids["display_id"])

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                q1 = services.get_or_init_project_queue(pid, rng=random.Random(11))
                first_cid = q1["items"][0]["test_case_id"]
                second_cid = q1["items"][1]["test_case_id"]

                # Save a direct OSLTT run for first_cid -> marks slot completed automatically
                run1 = services.import_osltt_direct(
                    first_cid,
                    file_name="r1.csv",
                    file_hash="osltt-h1",
                    measurements=[
                        {"shot_number": i, "total_system_input_lag_ms": 22.0 + i * 0.1, "is_excluded": 0}
                        for i in range(1, 6)
                    ],
                )
                q_mid = services.get_or_init_project_queue(pid)
                self.assertEqual(q_mid["block_index"], 1)
                self.assertEqual(q_mid["completed_count"], 1)
                done_item = next(it for it in q_mid["items"] if it["test_case_id"] == first_cid)
                self.assertEqual(done_item["status"], "completed")
                self.assertEqual(done_item["completed_run_id"], run1)

                # Add a 3rd test case mid-block -> inserted into remaining pending slots of Block 1
                third_cid = services.save_test_case(
                    {
                        "project_id": pid,
                        "application_id": app_id,
                        "display_id": disp_id,
                        "tested_refresh_rate_hz": 240.0,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": 1,
                        "tested_framerate_cap": 180,
                        "input_stimulus": "CLICK",
                    }
                )
                q_with_3 = services.get_or_init_project_queue(pid)
                self.assertEqual(q_with_3["block_index"], 1)
                self.assertEqual(q_with_3["total_count"], 3)
                self.assertEqual(q_with_3["completed_count"], 1)
                self.assertIn(third_cid, [it["test_case_id"] for it in q_with_3["items"] if it["status"] == "pending"])

                # Complete remaining two cases -> automatically rolls over to Block 2 with all 3 cases
                services.import_osltt_direct(
                    second_cid,
                    file_name="r2.csv",
                    file_hash="osltt-h2",
                    measurements=[
                        {"shot_number": i, "total_system_input_lag_ms": 24.0 + i * 0.1, "is_excluded": 0}
                        for i in range(1, 6)
                    ],
                )
                services.import_osltt_direct(
                    third_cid,
                    file_name="r3.csv",
                    file_hash="osltt-h3",
                    measurements=[
                        {"shot_number": i, "total_system_input_lag_ms": 26.0 + i * 0.1, "is_excluded": 0}
                        for i in range(1, 6)
                    ],
                )
                q_b2 = services.get_or_init_project_queue(pid)
                self.assertEqual(q_b2["block_index"], 2)
                self.assertEqual(q_b2["total_count"], 3)
                self.assertEqual(q_b2["pending_count"], 3)
                self.assertNotEqual(q_b2["items"][0]["test_case_id"], third_cid)


class TestSessionIdentityAndWarnings(unittest.TestCase):
    def test_same_session_duplicate_and_pid_reuse_safety_and_legacy_nulls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "sessions.db"
            ids = _seed_protocol_project(db_path, num_cases=2)
            pid = int(ids["project_id"])
            c1, c2 = ids["case_ids"]  # type: ignore[misc]

            launch_a = ProcessIdentity.create("Cyberpunk2077.exe", 14820, 1_766_000_100_000)
            # Same PID 14820 recycled after restart (different start_time_ms)
            launch_a_recycled = ProcessIdentity.create("Cyberpunk2077.exe", 14820, 1_766_000_999_000)

            r1 = _insert_run_with_session(db_path, c1, "Run 1", game=launch_a)
            r2 = _insert_run_with_session(db_path, c1, "Run 2", game=launch_a)
            r3 = _insert_run_with_session(db_path, c1, "Run 3 (PID recycled)", game=launch_a_recycled)
            # Legacy NULL session runs in Case 2 must never collide
            _insert_run_with_session(db_path, c2, "Legacy 1", game=None)
            _insert_run_with_session(db_path, c2, "Legacy 2", game=None)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                w = services.get_project_session_warnings(pid)
                cases, _ = services.list_test_cases_with_stats(pid)
                runs_c1 = services.list_test_runs(c1)

            # r1 and r2 collide; r3 (same PID, new start_time_ms) has ZERO warnings; legacy NULLs have ZERO warnings
            self.assertEqual(w["same_case_count"], 2)
            self.assertEqual(w["cross_case_count"], 0)
            self.assertIn(r1, w["by_run"])
            self.assertIn(r2, w["by_run"])
            self.assertNotIn(r3, w["by_run"])
            self.assertEqual(w["by_run"][r1]["same_case_duplicate"]["colliding_run_numbers"], [2])
            self.assertEqual(w["by_run"][r2]["same_case_duplicate"]["colliding_run_numbers"], [1])
            self.assertEqual(w["by_case"][c1]["same_case_duplicate_run_count"], 2)
            self.assertNotIn(c2, w["by_case"])

            # Hot-path list_test_cases_with_stats & list_test_runs surface warnings cleanly
            c1_dict = next(c for c in cases if c["id"] == c1)
            c2_dict = next(c for c in cases if c["id"] == c2)
            self.assertEqual(c1_dict["session_warning"]["same_case_duplicate_run_count"], 2)
            self.assertIsNone(c2_dict["session_warning"])
            r_map = {r["id"]: r for r in runs_c1["runs"]}
            self.assertIsNotNone(r_map[r1]["session_warning"]["same_case_duplicate"])
            self.assertIsNone(r_map[r3]["session_warning"])

            # Discarding one of the colliding runs clears the warning on the remaining run
            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                services.delete_test_run(r2)
                w_after = services.get_project_session_warnings(pid)
            self.assertEqual(w_after["same_case_count"], 0)
            self.assertEqual(w_after["by_run"], {})
            self.assertEqual(w_after["by_case"], {})

    def test_scaler_separation_no_false_warnings_when_lsfg_stays_open(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "scaler_sep.db"
            ids = _seed_protocol_project(db_path, num_cases=2)
            pid = int(ids["project_id"])
            c1, c2 = ids["case_ids"]  # type: ignore[misc]

            lsfg_same = ProcessIdentity.create("LosslessScaling.exe", 9001, 1_766_000_000_000)
            game_launch_1 = ProcessIdentity.create("Cyberpunk2077.exe", 11000, 1_766_000_100_000)
            game_launch_2 = ProcessIdentity.create("Cyberpunk2077.exe", 12000, 1_766_000_200_000)
            game_launch_3 = ProcessIdentity.create("Cyberpunk2077.exe", 13000, 1_766_000_300_000)

            _insert_run_with_session(db_path, c1, "LSFG Run 1", game=game_launch_1, scaler=lsfg_same)
            _insert_run_with_session(db_path, c1, "LSFG Run 2", game=game_launch_2, scaler=lsfg_same)
            _insert_run_with_session(db_path, c2, "LSFG Run 3", game=game_launch_3, scaler=lsfg_same)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                w = services.get_project_session_warnings(pid)

            self.assertEqual(w["same_case_count"], 0)
            self.assertEqual(w["cross_case_count"], 0)
            self.assertEqual(w["by_run"], {})

    def test_cross_case_warning_respects_project_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "cross_case.db"
            ids = _seed_protocol_project(db_path, num_cases=2)
            pid = int(ids["project_id"])
            c1, c2 = ids["case_ids"]  # type: ignore[misc]

            shared_launch = ProcessIdentity.create("Cyberpunk2077.exe", 22000, 1_766_000_500_000)
            r1 = _insert_run_with_session(db_path, c1, "Case1 R1", game=shared_launch)
            r2 = _insert_run_with_session(db_path, c2, "Case2 R1", game=shared_launch)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                # Enabled by default
                w_on = services.get_project_session_warnings(pid)
                self.assertTrue(w_on["require_restart_between_cases"])
                self.assertEqual(w_on["same_case_count"], 0)
                self.assertEqual(w_on["cross_case_count"], 2)
                self.assertIsNotNone(w_on["by_run"][r1]["cross_case_duplicate"])
                self.assertIsNotNone(w_on["by_run"][r2]["cross_case_duplicate"])

                # Disable cross-case warnings
                services.update_project_protocol_settings(pid, require_restart_between_cases=False)
                w_off = services.get_project_session_warnings(pid)
                self.assertFalse(w_off["require_restart_between_cases"])
                self.assertEqual(w_off["cross_case_count"], 0)
                self.assertEqual(w_off["by_run"], {})

    def test_pre_arm_live_session_conflict_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "pre_arm.db"
            ids = _seed_protocol_project(db_path, num_cases=2)
            pid = int(ids["project_id"])
            c1, c2 = ids["case_ids"]  # type: ignore[misc]

            live_game = ProcessIdentity.create("Cyberpunk2077.exe", 14820, 1_766_000_123_000)
            restarted_same_pid = ProcessIdentity.create("Cyberpunk2077.exe", 14820, 1_766_000_987_000)
            _insert_run_with_session(db_path, c1, "Run 1", game=live_game)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                # 1. Same-case collision detected
                c_same = services.check_live_session_conflict(
                    pid, c1, resolver=lambda **_kw: CaptureProcessSnapshot(game=live_game)
                )
                self.assertIsNotNone(c_same)
                self.assertEqual(c_same.kind, "same_case")
                self.assertEqual(c_same.process.pid, 14820)

                # 2. Cross-case collision detected when enabled
                c_cross = services.check_live_session_conflict(
                    pid, c2, resolver=lambda **_kw: CaptureProcessSnapshot(game=live_game)
                )
                self.assertIsNotNone(c_cross)
                self.assertEqual(c_cross.kind, "cross_case")

                # 3. Recycled PID with new start_time_ms -> NO conflict
                c_restarted = services.check_live_session_conflict(
                    pid, c1, resolver=lambda **_kw: CaptureProcessSnapshot(game=restarted_same_pid)
                )
                self.assertIsNone(c_restarted)

                # 4. Cross-case disabled -> NO conflict on c2, still conflicts on c1
                services.update_project_protocol_settings(pid, require_restart_between_cases=False)
                self.assertIsNone(
                    services.check_live_session_conflict(
                        pid, c2, resolver=lambda **_kw: CaptureProcessSnapshot(game=live_game)
                    )
                )
                self.assertIsNotNone(
                    services.check_live_session_conflict(
                        pid, c1, resolver=lambda **_kw: CaptureProcessSnapshot(game=live_game)
                    )
                )

                # 5. No running game -> NO conflict
                self.assertIsNone(
                    services.check_live_session_conflict(
                        pid, c1, resolver=lambda **_kw: CaptureProcessSnapshot(game=None)
                    )
                )


class TestProcessIdentityResolverAndMigrations(unittest.TestCase):
    def test_resolve_capture_processes_separates_lsfg_wrapper_from_game(self) -> None:
        lsfg = ProcessIdentity.create("LosslessScaling.exe", 5000, 1_766_000_000_000)
        game = ProcessIdentity.create("Cyberpunk2077.exe", 7777, 1_766_000_111_000)

        with (
            patch("capture.process_identity.get_process_identity", side_effect=lambda p: lsfg if p == 5000 else (game if p == 7777 else None)),
            patch("capture.process_identity.list_running_processes", return_value=[lsfg, game]),
            patch("capture.process_identity._win32_visible_window_areas_by_pid", return_value=(7777, {7777: 2560 * 1440, 5000: 2560 * 1440})),
        ):
            # PresentMon attached to LosslessScaling.exe -> scaler=LSFG, game=Cyberpunk2077.exe
            snap1 = resolve_capture_processes(presentmon_pid=5000, target_game_exe="Cyberpunk2077.exe")
            self.assertEqual(snap1.scaler, lsfg)
            self.assertEqual(snap1.game, game)

            # Fuzzy app_hint match when target_game_exe not explicitly set
            snap2 = resolve_capture_processes(presentmon_pid=5000, app_hint="Cyberpunk 2077")
            self.assertEqual(snap2.scaler, lsfg)
            self.assertEqual(snap2.game, game)

            # PresentMon attached directly to game -> game=Cyberpunk2077.exe, scaler still captured for diagnostics
            snap3 = resolve_capture_processes(presentmon_pid=7777)
            self.assertEqual(snap3.game, game)
            self.assertEqual(snap3.scaler, lsfg)

    def test_live_win32_self_process_identity_and_invalid_pid_safety(self) -> None:
        self.assertIsNone(get_process_identity(-1))
        self.assertIsNone(get_process_identity(0))
        self.assertIsNone(get_process_identity(999_999_999))
        if os.name == "nt":
            me = get_process_identity(os.getpid())
            self.assertIsNotNone(me)
            self.assertEqual(me.pid, os.getpid())
            self.assertGreater(me.start_time_ms, 1_500_000_000_000)
            self.assertEqual(me.session_key, build_session_key(me.exe, me.pid, me.start_time_ms))

    def test_idempotent_migration_on_older_v2_database(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "legacy_v2.db"
            db.init_db(db_path)
            # Simulate an older v2 DB missing the new columns and project_run_queue table
            with db.get_connection(db_path) as conn:
                conn.execute("DROP TABLE project_run_queue;")
            # Running migrate_db / init_db twice must recreate cleanly and remain idempotent
            db.migrate_db(db_path)
            db.migrate_db(db_path)
            with db.get_connection(db_path) as conn:
                tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';")}
                self.assertIn("project_run_queue", tables)
                proj_cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
                self.assertIn("require_restart_between_cases", proj_cols)
                self.assertIn("target_game_exe", proj_cols)
                run_cols = {r["name"] for r in conn.execute("PRAGMA table_info(test_run);")}
                for col in (
                    "game_exe",
                    "game_pid",
                    "game_start_time_ms",
                    "game_session_key",
                    "scaler_exe",
                    "scaler_pid",
                    "scaler_start_time_ms",
                    "scaler_session_key",
                ):
                    self.assertIn(col, run_cols)


if __name__ == "__main__":
    unittest.main()
