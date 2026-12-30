from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import db
from db import (
    get_connection,
    init_db,
    update_run_note,
    write_pm_frame_series,
)
from db_merge import merge_database
from identity import save_local_author
import services
from ui.workbench_helpers import format_run_note_preview


class TestFormatRunNotePreview(unittest.TestCase):
    def test_normal_and_multiline_and_whitespace_trimming(self) -> None:
        p = format_run_note_preview("  Thermal soak 15 min  ")
        self.assertTrue(p["has_note"])
        self.assertEqual(p["inline_text"], "Thermal soak 15 min")
        self.assertEqual(p["tooltip"], "Thermal soak 15 min")
        self.assertEqual(p["menu_label"], "Edit Note")

        # Multi-line preserves intentional line breaks and collapses blank inner lines for compact inline preview
        raw_multi = "  First line\r\n\r\n  Second line  \nThird line  "
        pm = format_run_note_preview(raw_multi)
        self.assertTrue(pm["has_note"])
        self.assertEqual(pm["inline_text"], "First line\nSecond line\nThird line")
        self.assertEqual(pm["tooltip"], "First line\n\n  Second line  \nThird line")
        self.assertEqual(pm["menu_label"], "Edit Note")

    def test_empty_whitespace_only_and_none(self) -> None:
        for val in (None, "", "   ", "\n\t  \r\n"):
            p = format_run_note_preview(val)
            self.assertFalse(p["has_note"])
            self.assertEqual(p["inline_text"], "")
            self.assertEqual(p["tooltip"], "")
            self.assertEqual(p["menu_label"], "Add Note")


class TestRunNotePersistenceAndMerge(unittest.TestCase):
    def _seed_case_and_runs(self, db_path: Path, *, settings_path: Path | None = None, proj_uid: str = "uid-proj-notes") -> dict[str, int]:
        init_db(db_path, settings_path=settings_path)
        now = "2026-12-30T10:00:00+00:00"
        with get_connection(db_path) as conn:
            pid = int(
                conn.execute(
                    "INSERT INTO project (uid, name, primary_domain, ts_created, ts_last_modified) VALUES (?, ?, 'framerate', ?, ?);",
                    (proj_uid, "Notes Project", now, now),
                ).lastrowid
            )
            app_id = int(
                conn.execute(
                    "INSERT INTO application (title, executable_name) VALUES ('Star Citizen', 'StarCitizen.exe');"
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
                    ) VALUES ('OLED', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                    """
                ).lastrowid
            )
            tc_id = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        uid, project_id, application_id, operating_system_id, system_profile_id,
                        display_id, tested_refresh_rate_hz, tested_v_sync_condition,
                        tested_vrr_condition, status
                    ) VALUES ('uid-tc-notes', ?, ?, ?, ?, ?, 240, 'OFF', 1, 'IN-PROGRESS');
                    """,
                    (pid, app_id, os_id, sys_id, disp_id),
                ).lastrowid
            )

            # Standalone run (single OSLTT capture)
            run_solo = int(
                conn.execute(
                    """
                    INSERT INTO test_run (uid, test_case_id, title, run_timestamp, note, updated_at)
                    VALUES ('uid-run-solo', ?, 'Run 1', ?, NULL, '2026-12-30T10:00:00+00:00');
                    """,
                    (tc_id, now),
                ).lastrowid
            )
            cap_solo = int(
                conn.execute(
                    """
                    INSERT INTO hub_capture (uid, source_system, file_hash, file_name, captured_at)
                    VALUES ('uid-cap-solo', 'OSLTT', 'hash-solo-1', 'solo_1.csv', ?);
                    """,
                    (now,),
                ).lastrowid
            )
            conn.execute(
                "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                (run_solo, cap_solo, now),
            )
            for shot_i, ms in enumerate((20.1, 20.3, 19.9), start=1):
                conn.execute(
                    """
                    INSERT INTO sat_osltt_latency (
                        capture_id, shot_number, click_time_ms, processing_latency_ms,
                        display_latency_ms, total_system_input_lag_ms, is_excluded
                    ) VALUES (?, ?, 0.02, 0.0, ?, ?, 0);
                    """,
                    (cap_solo, shot_i, ms - 0.02, ms),
                )

            # Paired OSLTT + PresentMon companion run
            run_paired = int(
                conn.execute(
                    """
                    INSERT INTO test_run (uid, test_case_id, title, run_timestamp, note, updated_at)
                    VALUES ('uid-run-paired', ?, 'Run 2', ?, 'Initial capture note', '2026-12-30T10:00:00+00:00');
                    """,
                    (tc_id, now),
                ).lastrowid
            )
            cap_osltt = int(
                conn.execute(
                    """
                    INSERT INTO hub_capture (uid, source_system, file_hash, file_name, captured_at)
                    VALUES ('uid-cap-pair-osltt', 'OSLTT', 'hash-pair-osltt', 'pair_osltt.csv', ?);
                    """,
                    (now,),
                ).lastrowid
            )
            cap_pm = int(
                conn.execute(
                    """
                    INSERT INTO hub_capture (uid, source_system, file_hash, file_name, captured_at)
                    VALUES ('uid-cap-pair-pm', 'PRESENTMON', 'hash-pair-pm', 'pair_pm.csv', ?);
                    """,
                    (now,),
                ).lastrowid
            )
            conn.execute(
                "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                (run_paired, cap_osltt, now),
            )
            conn.execute(
                "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                (run_paired, cap_pm, now),
            )
            conn.execute(
                """
                INSERT INTO sat_osltt_latency (
                    capture_id, shot_number, click_time_ms, processing_latency_ms,
                    display_latency_ms, total_system_input_lag_ms, is_excluded
                ) VALUES (?, 1, 0.02, 0.0, 22.0, 22.02, 0);
                """,
                (cap_osltt,),
            )
            conn.execute(
                """
                INSERT INTO sat_pm_frametime (
                    capture_id, app_exe, avg_ms_between_presents, avg_ms_between_display_change
                ) VALUES (?, 'StarCitizen.exe', 8.0, 8.0);
                """,
                (cap_pm,),
            )
            write_pm_frame_series(
                conn,
                cap_pm,
                {
                    "frame_idx": [1, 2, 3],
                    "time_in_seconds": [0.01, 0.02, 0.03],
                    "pc_latency_ms": [14.0, 14.2, 13.8],
                    "is_excluded": [0, 0, 0],
                },
            )
            conn.commit()
        return {
            "pid": pid,
            "tc_id": tc_id,
            "run_solo": run_solo,
            "cap_solo": cap_solo,
            "run_paired": run_paired,
            "cap_osltt": cap_osltt,
            "cap_pm": cap_pm,
        }

    def test_update_edit_clear_and_missing_run_note(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "notes.db"
            ids = self._seed_case_and_runs(db_path)

            with get_connection(db_path) as conn:
                # 1. Add note to standalone run -> bumps updated_at, preserves samples
                res = update_run_note(
                    conn,
                    ids["run_solo"],
                    "  Thermal soak 10m\nBrowser closed  ",
                    updated_at="2026-12-30T10:10:00+00:00",
                )
                self.assertEqual(res["updated_capture_ids"], [ids["cap_solo"]])
                self.assertEqual(res["note"], "Thermal soak 10m\nBrowser closed")
                self.assertTrue(res["has_note"])

                row = conn.execute(
                    "SELECT note, updated_at FROM test_run WHERE id = ?;",
                    (ids["run_solo"],),
                ).fetchone()
                self.assertEqual(row["note"], "Thermal soak 10m\nBrowser closed")
                self.assertEqual(row["updated_at"], "2026-12-30T10:10:00+00:00")
                # Raw samples completely untouched
                shot_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM sat_osltt_latency WHERE capture_id = ?;",
                        (ids["cap_solo"],),
                    ).fetchone()[0]
                )
                self.assertEqual(shot_cnt, 3)

                # 2. Paired OSLTT + PresentMon companion run returns BOTH linked capture IDs atomically
                res_pair = update_run_note(
                    conn,
                    ids["run_paired"],
                    "Paired run updated note",
                    updated_at="2026-12-30T10:12:00+00:00",
                )
                self.assertEqual(
                    sorted(res_pair["updated_capture_ids"]),
                    sorted([ids["cap_osltt"], ids["cap_pm"]]),
                )
                self.assertEqual(res_pair["note"], "Paired run updated note")
                self.assertTrue(res_pair["has_note"])

                # 3. Clearing via whitespace-only string stores NULL and bumps updated_at
                res_clr = update_run_note(
                    conn,
                    ids["run_solo"],
                    "   \n\t  ",
                    updated_at="2026-12-30T10:15:00+00:00",
                )
                self.assertIsNone(res_clr["note"])
                self.assertFalse(res_clr["has_note"])
                row_clr = conn.execute(
                    "SELECT note, updated_at FROM test_run WHERE id = ?;",
                    (ids["run_solo"],),
                ).fetchone()
                self.assertIsNone(row_clr["note"])
                self.assertEqual(row_clr["updated_at"], "2026-12-30T10:15:00+00:00")

                # 4. Missing capture_id raises ValueError without modifying existing rows
                with self.assertRaises(ValueError):
                    update_run_note(conn, 999999, "Ghost note")

                still_pair = conn.execute(
                    "SELECT note FROM test_run WHERE id = ?;",
                    (ids["run_paired"],),
                ).fetchone()["note"]
                self.assertEqual(still_pair, "Paired run updated note")

            # Verify services.list_test_cases_with_stats exposes run_summaries[*]["note"]
            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
                cases, _ = services.list_test_cases_with_stats(ids["pid"])
                by_rid = {int(rs["id"]): rs for rs in cases[0]["run_summaries"]}
                self.assertIsNone(by_rid[ids["run_solo"]]["note"])
                self.assertEqual(by_rid[ids["run_paired"]]["note"], "Paired run updated note")

    def test_db_merge_propagates_newer_note_edit_and_clear_via_lww(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_a = root / "a.db"
            db_b = root / "b.db"
            sa = root / "a.json"
            sb = root / "b.json"

            save_local_author("Alice", author_id="01950000-0000-7000-8000-00000000000a", settings_path=sa)
            save_local_author("Bob", author_id="01950000-0000-7000-8000-00000000000b", settings_path=sb)

            ids_a = self._seed_case_and_runs(db_a, settings_path=sa)
            ids_b = self._seed_case_and_runs(db_b, settings_path=sb)

            # On db_b: update solo run note at newer timestamp T=10:20, and try stale edit on paired run at T=09:50
            with get_connection(db_b) as cb:
                update_run_note(cb, ids_b["run_solo"], "Post-hoc soak note from B", updated_at="2026-12-30T10:20:00+00:00")
                update_run_note(cb, ids_b["run_paired"], "Stale note must lose", updated_at="2026-12-30T09:50:00+00:00")
                cb.commit()

            merge_database(db_a, db_b)

            with get_connection(db_a) as ca:
                solo_a = ca.execute("SELECT note, updated_at FROM test_run WHERE id = ?;", (ids_a["run_solo"],)).fetchone()
                pair_a = ca.execute("SELECT note, updated_at FROM test_run WHERE id = ?;", (ids_a["run_paired"],)).fetchone()
                # Newer note edit wins
                self.assertEqual(solo_a["note"], "Post-hoc soak note from B")
                self.assertEqual(solo_a["updated_at"], "2026-12-30T10:20:00+00:00")
                # Stale edit loses
                self.assertEqual(pair_a["note"], "Initial capture note")

            # Now clear solo run note on db_b at an even newer timestamp T=10:30 -> clearing propagates to NULL!
            with get_connection(db_b) as cb:
                update_run_note(cb, ids_b["run_solo"], None, updated_at="2026-12-30T10:30:00+00:00")
                cb.commit()

            merge_database(db_a, db_b)

            with get_connection(db_a) as ca:
                solo_cleared = ca.execute("SELECT note, updated_at FROM test_run WHERE id = ?;", (ids_a["run_solo"],)).fetchone()
                self.assertIsNone(solo_cleared["note"])
                self.assertEqual(solo_cleared["updated_at"], "2026-12-30T10:30:00+00:00")


if __name__ == "__main__":
    unittest.main()
