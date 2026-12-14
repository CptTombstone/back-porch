from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
import zipfile

from db import get_connection, init_db
from publish_release import publish_release


class PublishReleaseTests(unittest.TestCase):
    def _seed_sample_db(self, db_path: Path) -> tuple[int, int]:
        init_db(db_path)
        with get_connection(db_path) as conn:
            now = "2026-12-14T18:00:00+00:00"
            pub_pid = int(
                conn.execute(
                    "INSERT INTO project (name, is_published, ts_created, ts_last_modified) VALUES (?, 1, ?, ?);",
                    ("Published Project", now, now),
                ).lastrowid
            )
            draft_pid = int(
                conn.execute(
                    "INSERT INTO project (name, is_published, ts_created, ts_last_modified) VALUES (?, 0, ?, ?);",
                    ("Draft Project", now, now),
                ).lastrowid
            )
            app_id = int(
                conn.execute("INSERT INTO application (title) VALUES (?);", ("TestApp",)).lastrowid
            )
            os_id = int(
                conn.execute("INSERT INTO operating_system (type, version) VALUES (?, ?);", ("Windows", "11")).lastrowid
            )
            sys_id = int(
                conn.execute(
                    "INSERT INTO system_profile (cpu, gpu, gpu_driver) VALUES (?, ?, ?);",
                    ("9800X3D", "RTX 5090", "572.16"),
                ).lastrowid
            )
            disp_id = int(
                conn.execute(
                    """
                    INSERT INTO display (
                        model, display_panel_type, max_refresh_rate,
                        max_resolution_w, max_resolution_h, vrr_type
                    ) VALUES (?, 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                    """,
                    ("Test OLED",),
                ).lastrowid
            )

            for pid, title in ((pub_pid, "Pub Run 1"), (draft_pid, "Draft Run 1")):
                tc_id = int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            project_id, application_id, operating_system_id, system_profile_id, display_id,
                            tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                        ) VALUES (?, ?, ?, ?, ?, 240, 'OFF', 1, 'COMPLETED');
                        """,
                        (pid, app_id, os_id, sys_id, disp_id),
                    ).lastrowid
                )
                run_id = int(
                    conn.execute(
                        "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, ?, ?);",
                        (tc_id, title, now),
                    ).lastrowid
                )
                cap_id = int(
                    conn.execute(
                        """
                        INSERT INTO hub_capture (source_system, file_name, file_hash, captured_at)
                        VALUES ('OSLTT', ?, ?, ?);
                        """,
                        (f"{title}.csv", f"hash-{pid}", now),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (run_id, cap_id, now),
                )
                for idx, ms in enumerate((21.5, 22.0, 21.8, 22.3, 21.9), start=1):
                    conn.execute(
                        """
                        INSERT INTO sat_osltt_latency (
                            capture_id, shot_number, click_time_ms, processing_latency_ms,
                            display_latency_ms, total_system_input_lag_ms, is_excluded
                        ) VALUES (?, ?, 0.02, 0.0, ?, ?, 0);
                        """,
                        (cap_id, idx, ms - 0.02, ms),
                    )
        return pub_pid, draft_pid

    def test_publish_release_closes_handles_uses_delete_journal_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_test_pub_") as tmp_dir:
            root = Path(tmp_dir)
            src_db = root / "source.db"
            out_zip = root / "release.zip"
            pub_pid, _draft_pid = self._seed_sample_db(src_db)

            # Should complete cleanly on Windows without WinError 32 during TemporaryDirectory cleanup
            result_zip = publish_release(
                "test-v1",
                db_path=src_db,
                settings_path=root / "missing_settings.json",
                out_zip=out_zip,
                include_raw_captures=False,
                notes="Automated regression test",
            )
            self.assertEqual(result_zip, out_zip)
            self.assertTrue(out_zip.exists())

            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("latency_lab.db", names)
                self.assertIn("README.md", names)
                self.assertIn("csv/test_cases.csv", names)
                self.assertIn("csv/test_runs.csv", names)
                self.assertIn("csv/latency_samples.csv", names)
                self.assertNotIn("latency_lab.db-wal", names)
                self.assertNotIn("latency_lab.db-shm", names)

                extracted_db = root / "extracted.db"
                extracted_db.write_bytes(zf.read("latency_lab.db"))

            with closing(sqlite3.connect(extracted_db)) as conn:
                journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
                self.assertEqual(journal_mode, "delete")

                proj_ids = [int(r[0]) for r in conn.execute("SELECT id FROM project ORDER BY id;").fetchall()]
                self.assertEqual(proj_ids, [pub_pid])

                sample_cnt = int(conn.execute("SELECT COUNT(*) FROM sat_osltt_latency;").fetchone()[0])
                self.assertEqual(sample_cnt, 5)


if __name__ == "__main__":
    unittest.main()
