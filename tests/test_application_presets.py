from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import db
import publish_release
import services


def _build_legacy_v2_db(db_path: Path) -> None:
    """Create a legacy v2 SQLite DB (pre-application_presets, matching dataset-v0.1.0 layout)."""
    schema_sql = db.SCHEMA_PATH.read_text(encoding="utf-8")
    # Build a fresh schema then revert `application` and `test_case` to the legacy pre-presets shape
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.executescript(schema_sql)
        conn.executescript(
            """
            DROP TABLE IF EXISTS application_presets;
            DROP INDEX IF EXISTS idx_test_case_app_preset;

            CREATE TABLE application_legacy (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                title           TEXT NOT NULL,
                executable_name TEXT,
                version         TEXT,
                preset_name     TEXT,
                settings_json   TEXT
            );
            DROP TABLE application;
            ALTER TABLE application_legacy RENAME TO application;

            CREATE TABLE test_case_legacy (
                id                            INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id                    INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
                application_id                INTEGER NOT NULL REFERENCES application(id) ON DELETE RESTRICT,
                operating_system_id           INTEGER REFERENCES operating_system(id) ON DELETE RESTRICT,
                system_profile_id             INTEGER REFERENCES system_profile(id) ON DELETE RESTRICT,
                display_id                    INTEGER NOT NULL REFERENCES display(id) ON DELETE RESTRICT,
                peripheral_id                 INTEGER REFERENCES peripheral(id) ON DELETE RESTRICT,
                tested_resolution_w           INTEGER CHECK (tested_resolution_w IS NULL OR tested_resolution_w > 0),
                tested_resolution_h           INTEGER CHECK (tested_resolution_h IS NULL OR tested_resolution_h > 0),
                tested_refresh_rate_hz        REAL NOT NULL CHECK (tested_refresh_rate_hz > 0),
                tested_v_sync_condition       TEXT NOT NULL,
                tested_v_sync_provider        TEXT,
                tested_vrr_condition          INTEGER NOT NULL DEFAULT 1,
                tested_framerate_cap          INTEGER,
                tested_framerate_cap_provider TEXT,
                input_stimulus                TEXT NOT NULL DEFAULT 'CLICK',
                input_action                  TEXT,
                tech_stack_key                TEXT NOT NULL DEFAULT '',
                status                        TEXT NOT NULL DEFAULT 'PLANNED'
            );
            DROP TABLE test_case;
            ALTER TABLE test_case_legacy RENAME TO test_case;
            """
        )

        now = "2026-12-17T10:00:00+00:00"
        conn.execute(
            "INSERT INTO project (id, name, ts_created, ts_last_modified, is_published) VALUES (1, 'Legacy Project', ?, ?, 1);",
            (now, now),
        )
        conn.execute(
            """
            INSERT INTO display (id, model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type)
            VALUES (1, 'LG 45GX950', 'OLED', 165, 5120, 2160, 'G-sync-compatible/Freesync');
            """
        )

        # Duplicate Cyberpunk 2077 rows sharing the exact same preset_name ('RT Overdrive') but different settings_json
        conn.execute(
            """
            INSERT INTO application (id, title, executable_name, version, preset_name, settings_json)
            VALUES (1, 'Cyberpunk 2077', 'Cyberpunk2077.exe', '2.5.0', 'RT Overdrive', '{"fov": 100, "path_tracing": true}');
            """
        )
        conn.execute(
            """
            INSERT INTO application (id, title, executable_name, version, preset_name, settings_json)
            VALUES (5, 'Cyberpunk 2077', 'Cyberpunk2077.exe', '2.5.0', 'RT Overdrive', '{"fov": 90, "path_tracing": true, "upscaler": "DLSS Performance"}');
            """
        )
        # Aperture Grille BtW with NO preset_name and NO settings_json
        conn.execute(
            """
            INSERT INTO application (id, title, executable_name, version, preset_name, settings_json)
            VALUES (7, 'Aperture Grille BtW', 'AGBlackToWhite.exe', NULL, NULL, NULL);
            """
        )

        # Linked test cases across all 3 legacy app rows
        for tc_id, app_id, cap in ((10, 1, 158), (11, 5, 120), (12, 7, 50)):
            conn.execute(
                """
                INSERT INTO test_case (
                    id, project_id, application_id, display_id,
                    tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition,
                    tested_framerate_cap, status
                ) VALUES (?, 1, ?, 1, 165, 'OFF', 1, ?, 'COMPLETED');
                """,
                (tc_id, app_id, cap),
            )
            conn.execute(
                "INSERT INTO test_run (id, test_case_id, title, run_timestamp) VALUES (?, ?, ?, ?);",
                (tc_id * 10, tc_id, f"Run {tc_id}", now),
            )
            conn.execute(
                "INSERT INTO hub_capture (id, source_system, file_hash, file_name, ingest_method, captured_at) VALUES (?, 'OSLTT', ?, ?, 'DIRECT_SERIAL', ?);",
                (tc_id * 10, f"hash-{tc_id}", f"TC{tc_id}.csv", now),
            )
            conn.execute(
                "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                (tc_id * 10, tc_id * 10, now),
            )
            for s_i in range(1, 6):
                conn.execute(
                    """
                    INSERT INTO sat_osltt_latency (
                        capture_id, shot_number, click_time_ms, processing_latency_ms,
                        display_latency_ms, total_system_input_lag_ms, is_excluded
                    ) VALUES (?, ?, 0.3, 0.0, ?, ?, 0);
                    """,
                    (tc_id * 10, s_i, 20.0 + tc_id + s_i * 0.2, 20.3 + tc_id + s_i * 0.2),
                )

        conn.commit()


class TestApplicationPresetsMigrationAndBulkReassign(unittest.TestCase):
    def test_legacy_db_migration_deduplicates_apps_creates_disambiguated_presets_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_presets_mig_") as td:
            db_path = Path(td) / "latency_lab.db"
            _build_legacy_v2_db(db_path)

            # First run: auto-backup + full normalization
            res1 = db.init_db(db_path)
            self.assertTrue(res1["migrated"])
            self.assertEqual(res1["presets_created"], 2)
            self.assertEqual(res1["apps_deduplicated"], 1)
            self.assertGreaterEqual(res1["cases_updated"], 2)

            bak = db_path.with_name("latency_lab.db.pre_presets.bak")
            self.assertTrue(bak.is_file(), "Expected one-time .pre_presets.bak backup file")

            with db.get_connection(db_path) as conn:
                apps = [dict(r) for r in conn.execute("SELECT * FROM application ORDER BY id ASC;")]
                self.assertEqual(len(apps), 2)
                self.assertEqual([a["id"] for a in apps], [1, 7])
                self.assertEqual([a["title"] for a in apps], ["Cyberpunk 2077", "Aperture Grille BtW"])

                presets = [dict(r) for r in conn.execute("SELECT * FROM application_presets ORDER BY id ASC;")]
                self.assertEqual(len(presets), 2)
                self.assertEqual([p["application_id"] for p in presets], [1, 1])
                self.assertEqual(presets[0]["name"], "RT Overdrive (#1)")
                self.assertEqual(presets[1]["name"], "RT Overdrive (#5)")
                self.assertEqual(json.loads(presets[0]["settings_json"])["fov"], 100)
                self.assertEqual(json.loads(presets[1]["settings_json"])["fov"], 90)

                cases = {
                    int(r["id"]): dict(r)
                    for r in conn.execute("SELECT * FROM test_case ORDER BY id ASC;")
                }
                self.assertEqual(set(cases.keys()), {10, 11, 12})
                # Both Cyberpunk cases point to canonical app_id=1 and their respective presets
                self.assertEqual(cases[10]["application_id"], 1)
                self.assertEqual(cases[10]["application_preset_id"], presets[0]["id"])
                self.assertEqual(cases[11]["application_id"], 1)
                self.assertEqual(cases[11]["application_preset_id"], presets[1]["id"])
                # Aperture Grille BtW has no preset
                self.assertEqual(cases[12]["application_id"], 7)
                self.assertIsNone(cases[12]["application_preset_id"])

                # Zero data loss across runs and samples
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM test_run;").fetchone()[0], 3)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM sat_osltt_latency;").fetchone()[0], 15)

            # Verify services & release export read preset_name & settings_json via LEFT JOIN application_presets
            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                cases_out, _ = services.list_test_cases_with_stats(1)
                by_id = {int(c["id"]): c for c in cases_out}
                self.assertEqual(by_id[10]["app_preset_name"], "RT Overdrive (#1)")
                self.assertEqual(by_id[11]["app_preset_name"], "RT Overdrive (#5)")
                self.assertIsNone(by_id[12]["app_preset_name"])
                self.assertIn("DLSS Performance", by_id[11]["app_settings_json"])

                brief11 = services.get_test_case_brief(11)
                self.assertIsNotNone(brief11)
                assert brief11 is not None
                self.assertEqual(brief11["app_preset_name"], "RT Overdrive (#5)")

                ref = services.get_reference_data()
                self.assertEqual(len(ref["applications"]), 2)
                self.assertEqual(len(ref["application_presets"]), 2)

            # Verify publish_release snapshot export works cleanly on the migrated DB
            zip_out = Path(td) / "dataset-presets-test.zip"
            zip_path = publish_release.publish_release(
                "dataset-presets-test",
                db_path=db_path,
                out_zip=zip_out,
                include_raw_captures=False,
            )
            self.assertTrue(zip_path.is_file())

            # Second migration run MUST be a clean no-op
            bak_mtime = bak.stat().st_mtime_ns
            res2 = db.init_db(db_path)
            self.assertFalse(res2["migrated"])
            self.assertEqual(res2["presets_created"], 0)
            self.assertEqual(res2["apps_deduplicated"], 0)
            self.assertEqual(bak.stat().st_mtime_ns, bak_mtime)

    def test_bulk_reassign_preset_across_group_and_mismatch_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_bulk_preset_") as td:
            db_path = Path(td) / "bulk.db"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                pid = services.create_project("Bulk Preset Test")
                disp_id = services.save_display(
                    {
                        "model": "LG OLED",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 165,
                        "max_resolution_w": 5120,
                        "max_resolution_h": 2160,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                app_cp = services.save_application({"title": "Cyberpunk 2077", "executable_name": "Cyberpunk2077.exe", "version": "2.5"})
                app_ag = services.save_application({"title": "Aperture Grille BtW", "executable_name": "AGBlackToWhite.exe"})

                pr_rt = services.save_application_preset(
                    {"application_id": app_cp, "name": "RT Overdrive", "settings_json": {"path_tracing": True}}
                )
                pr_raster = services.save_application_preset(
                    {"application_id": app_cp, "name": "Ultra Raster", "settings_json": {"path_tracing": False}}
                )

                tc1 = services.save_test_case(
                    {
                        "project_id": pid,
                        "application_id": app_cp,
                        "application_preset_id": pr_rt,
                        "display_id": disp_id,
                        "tested_refresh_rate_hz": 165,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "tested_framerate_cap": 158,
                        "tested_framerate_cap_provider": "DRIVER",
                        "input_stimulus": "MOUSE_MOVE",
                    }
                )
                tc2 = services.save_test_case(
                    {
                        "project_id": pid,
                        "application_id": app_cp,
                        "application_preset_id": None,
                        "display_id": disp_id,
                        "tested_refresh_rate_hz": 165,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "tested_framerate_cap": 120,
                        "tested_framerate_cap_provider": "DRIVER",
                        "input_stimulus": "MOUSE_MOVE",
                    }
                )
                tc_other = services.save_test_case(
                    {
                        "project_id": pid,
                        "application_id": app_ag,
                        "application_preset_id": None,
                        "display_id": disp_id,
                        "tested_refresh_rate_hz": 165,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "tested_framerate_cap": 50,
                        "tested_framerate_cap_provider": "APP",
                        "input_stimulus": "CLICK",
                    }
                )

                # Bulk assign Ultra Raster to both Cyberpunk cases
                updated = services.bulk_reassign_preset([tc1, tc2], pr_raster)
                self.assertEqual(updated, 2)

                cases_out, _ = services.list_test_cases_with_stats(pid)
                by_id = {int(c["id"]): c for c in cases_out}
                self.assertEqual(by_id[tc1]["application_preset_id"], pr_raster)
                self.assertEqual(by_id[tc1]["app_preset_name"], "Ultra Raster")
                self.assertEqual(by_id[tc2]["application_preset_id"], pr_raster)
                self.assertEqual(by_id[tc2]["app_preset_name"], "Ultra Raster")
                self.assertIsNone(by_id[tc_other]["application_preset_id"])

                # Cross-app assignment must be rejected
                with self.assertRaises(ValueError):
                    services.bulk_reassign_preset([tc1, tc_other], pr_rt)

                # Bulk clear preset to None
                cleared = services.bulk_reassign_preset([tc1, tc2], None)
                self.assertEqual(cleared, 2)
                cases_after, _ = services.list_test_cases_with_stats(pid)
                by_id_after = {int(c["id"]): c for c in cases_after}
                self.assertIsNone(by_id_after[tc1]["application_preset_id"])
                self.assertIsNone(by_id_after[tc2]["application_preset_id"])


if __name__ == "__main__":
    unittest.main()
