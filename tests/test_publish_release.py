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
                self.assertIn("back_porch.db", names)
                self.assertIn("README.md", names)
                self.assertIn("csv/test_cases.csv", names)
                self.assertIn("csv/test_runs.csv", names)
                self.assertIn("csv/latency_samples.csv", names)
                self.assertNotIn("back_porch.db-wal", names)
                self.assertNotIn("back_porch.db-shm", names)
                self.assertIn("Back Porch Dataset Release", zf.read("README.md").decode("utf-8"))

                extracted_db = root / "extracted.db"
                extracted_db.write_bytes(zf.read("back_porch.db"))

            with closing(sqlite3.connect(extracted_db)) as conn:
                journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
                self.assertEqual(journal_mode, "delete")

                proj_ids = [int(r[0]) for r in conn.execute("SELECT id FROM project ORDER BY id;").fetchall()]
                self.assertEqual(proj_ids, [pub_pid])

                sample_cnt = int(conn.execute("SELECT COUNT(*) FROM sat_osltt_latency;").fetchone()[0])
                self.assertEqual(sample_cnt, 5)

    def test_completed_private_migration_progress_and_excluded_from_publish(self) -> None:
        import csv
        import io
        from unittest.mock import patch

        from db import ensure_test_case_status_schema
        from publish_release import list_projects_summary
        import services
        from ui.workbench import ensure_wb_state, sync_default_case_collapse

        with tempfile.TemporaryDirectory(prefix="llab_test_priv_") as tmp_dir:
            root = Path(tmp_dir)
            src_db = root / "legacy_3status.db"
            out_zip = root / "release_priv.zip"
            pub_pid, _draft_pid = self._seed_sample_db(src_db)

            # Simulate an older DB whose test_case table still has the legacy 3-status CHECK constraint
            with closing(sqlite3.connect(src_db)) as conn:
                conn.execute("PRAGMA foreign_keys = OFF;")
                ddl = str(
                    conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='test_case';").fetchone()[0]
                )
                legacy_ddl = ddl.replace("'COMPLETED', 'COMPLETED-PRIVATE'", "'COMPLETED'").replace(
                    "CREATE TABLE test_case", "CREATE TABLE test_case__old"
                )
                conn.execute(legacy_ddl)
                conn.execute("INSERT INTO test_case__old SELECT * FROM test_case;")
                conn.execute("DROP TABLE test_case;")
                conn.execute("ALTER TABLE test_case__old RENAME TO test_case;")
                conn.commit()
                conn.execute("PRAGMA foreign_keys = ON;")

            # Migration widens CHECK cleanly and is idempotent
            self.assertTrue(ensure_test_case_status_schema(src_db))
            self.assertFalse(ensure_test_case_status_schema(src_db))

            # Add a COMPLETED-PRIVATE test case with its own run, OSLTT + PresentMon captures, and raw CSV
            pm_dir = root / "pm_watch"
            pm_dir.mkdir()
            (pm_dir / "private_pm.csv").write_text("Application,MsBetweenPresents\napp.exe,8.3\n", encoding="utf-8")
            (pm_dir / "public_pm.csv").write_text("Application,MsBetweenPresents\napp.exe,8.3\n", encoding="utf-8")
            settings_path = root / "lab_settings.json"
            settings_path.write_text(f'{{"presentmon_dir": "{pm_dir.as_posix()}"}}', encoding="utf-8")

            with get_connection(src_db) as conn:
                now = "2026-12-14T19:00:00+00:00"
                # Attach a PresentMon capture to the existing public run too
                pub_run_id = int(
                    conn.execute(
                        "SELECT tr.id FROM test_run tr JOIN test_case tc ON tc.id = tr.test_case_id WHERE tc.project_id = ?;",
                        (pub_pid,),
                    ).fetchone()["id"]
                )
                pub_pm_cap = int(
                    conn.execute(
                        "INSERT INTO hub_capture (source_system, file_name, file_hash, captured_at) VALUES ('PRESENTMON', 'public_pm.csv', 'h_pub_pm', ?);",
                        (now,),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (pub_run_id, pub_pm_cap, now),
                )

                base_tc = conn.execute("SELECT * FROM test_case WHERE project_id = ? LIMIT 1;", (pub_pid,)).fetchone()
                priv_tc_id = int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            project_id, application_id, operating_system_id, system_profile_id, display_id,
                            tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                        ) VALUES (?, ?, ?, ?, ?, 144, 'OFF', 1, 'COMPLETED-PRIVATE');
                        """,
                        (
                            pub_pid,
                            base_tc["application_id"],
                            base_tc["operating_system_id"],
                            base_tc["system_profile_id"],
                            base_tc["display_id"],
                        ),
                    ).lastrowid
                )
                priv_run_id = int(
                    conn.execute(
                        "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Private Run 1', ?);",
                        (priv_tc_id, now),
                    ).lastrowid
                )
                priv_osltt_cap = int(
                    conn.execute(
                        "INSERT INTO hub_capture (source_system, file_name, file_hash, captured_at) VALUES ('OSLTT', 'private_osltt.csv', 'h_priv_o', ?);",
                        (now,),
                    ).lastrowid
                )
                priv_pm_cap = int(
                    conn.execute(
                        "INSERT INTO hub_capture (source_system, file_name, file_hash, captured_at) VALUES ('PRESENTMON', 'private_pm.csv', 'h_priv_pm', ?);",
                        (now,),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (priv_run_id, priv_osltt_cap, now),
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (priv_run_id, priv_pm_cap, now),
                )
                for idx, ms in enumerate((31.0, 32.0, 33.0), start=1):
                    conn.execute(
                        "INSERT INTO sat_osltt_latency (capture_id, shot_number, click_time_ms, processing_latency_ms, display_latency_ms, total_system_input_lag_ms, is_excluded) "
                        "VALUES (?, ?, 0.1, 0.0, ?, ?, 0);",
                        (priv_osltt_cap, idx, ms - 0.1, ms),
                    )

            # Workbench default collapse treats COMPLETED-PRIVATE as completed
            wb = ensure_wb_state({}, pub_pid)
            sync_default_case_collapse(wb, [{"id": priv_tc_id, "status": "COMPLETED-PRIVATE"}])
            self.assertIn(priv_tc_id, wb["collapsed_cases"])

            # list_projects counts COMPLETED-PRIVATE as completed, while separating publishable counts
            services.invalidate_summary_cache()
            with patch.object(services, "get_connection", side_effect=lambda: get_connection(src_db)):
                projs = {p["id"]: p for p in services.list_projects()}
                self.assertEqual(projs[pub_pid]["test_case_count"], 2)
                self.assertEqual(projs[pub_pid]["completed_case_count"], 2)
                self.assertEqual(projs[pub_pid]["private_case_count"], 1)
                self.assertEqual(projs[pub_pid]["publishable_case_count"], 1)
                self.assertEqual(projs[pub_pid]["publishable_run_count"], 1)

            pub_summary = {p["id"]: p for p in list_projects_summary(src_db)}
            self.assertEqual(pub_summary[pub_pid]["case_count"], 1)
            self.assertEqual(pub_summary[pub_pid]["private_case_count"], 1)
            self.assertEqual(pub_summary[pub_pid]["run_count"], 1)

            # Publish release ZIP excludes COMPLETED-PRIVATE case, run, samples, captures, and raw CSV
            publish_release(
                "priv-test-v1",
                db_path=src_db,
                settings_path=settings_path,
                out_zip=out_zip,
                include_raw_captures=True,
            )

            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("raw/presentmon/public_pm.csv", names)
                self.assertNotIn("raw/presentmon/private_pm.csv", names)

                cases_rows = list(csv.DictReader(io.StringIO(zf.read("csv/test_cases.csv").decode("utf-8"))))
                self.assertEqual(len(cases_rows), 1)
                self.assertNotIn(str(priv_tc_id), [r["case_id"] for r in cases_rows])
                self.assertEqual(cases_rows[0]["status"], "COMPLETED")

                runs_rows = list(csv.DictReader(io.StringIO(zf.read("csv/test_runs.csv").decode("utf-8"))))
                self.assertEqual(len(runs_rows), 1)
                self.assertNotIn(str(priv_run_id), [r["run_id"] for r in runs_rows])

                extracted_db = root / "extracted_priv.db"
                extracted_db.write_bytes(zf.read("back_porch.db"))

            with closing(sqlite3.connect(extracted_db)) as conn:
                case_ids = [int(r[0]) for r in conn.execute("SELECT id FROM test_case;").fetchall()]
                self.assertEqual(len(case_ids), 1)
                self.assertNotIn(priv_tc_id, case_ids)
                cap_names = {str(r[0]) for r in conn.execute("SELECT file_name FROM hub_capture;").fetchall()}
                self.assertNotIn("private_osltt.csv", cap_names)
                self.assertNotIn("private_pm.csv", cap_names)
                self.assertEqual(int(conn.execute("SELECT COUNT(*) FROM sat_osltt_latency;").fetchone()[0]), 5)

            # Source DB still retains the private case untouched
            with get_connection(src_db) as conn:
                priv_row = conn.execute("SELECT status FROM test_case WHERE id = ?;", (priv_tc_id,)).fetchone()
                self.assertIsNotNone(priv_row)
                self.assertEqual(priv_row["status"], "COMPLETED-PRIVATE")

    def test_publish_release_includes_bundled_presentmon_bridge_when_present(self) -> None:
        from unittest.mock import patch
        import publish_release as pr_mod

        with tempfile.TemporaryDirectory(prefix="llab_test_pub_bridge_") as tmp_dir:
            root = Path(tmp_dir)
            src_db = root / "source.db"
            out_zip = root / "release_bridge.zip"
            self._seed_sample_db(src_db)

            bridge_dir = root / "native" / "presentmon-bridge"
            bridge_dir.mkdir(parents=True, exist_ok=True)
            (bridge_dir / "presentmon-bridge.exe").write_bytes(b"MZ-BRIDGE")
            (bridge_dir / "PresentMonAPI2Loader.dll").write_bytes(b"MZ-DLL")
            (bridge_dir / "THIRD_PARTY_NOTICES.txt").write_text("MIT License", encoding="utf-8")
            (bridge_dir / "release.json").write_text('{"tag": "v0.2.0"}', encoding="utf-8")

            with patch.object(pr_mod, "BASE_DIR", root):
                publish_release(
                    "bridge-bundle-v1",
                    db_path=src_db,
                    settings_path=root / "missing_settings.json",
                    out_zip=out_zip,
                    include_raw_captures=False,
                )

            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("native/presentmon-bridge/presentmon-bridge.exe", names)
                self.assertIn("native/presentmon-bridge/PresentMonAPI2Loader.dll", names)
                self.assertIn("native/presentmon-bridge/THIRD_PARTY_NOTICES.txt", names)
                self.assertIn("native/presentmon-bridge/release.json", names)
                self.assertIn("native/presentmon-bridge/", zf.read("README.md").decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
