from __future__ import annotations

from contextlib import closing
import csv
import io
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import zlib

import numpy as np

import db
from publish_release import publish_release
from series_codec import decode_series, encode_series
import series_store
import services


class TestSeriesCodec(unittest.TestCase):
    def test_roundtrip_numeric_types_nan_inf_and_categorical_strings(self) -> None:
        cols = {
            "f32": [1.25, float("nan"), float("inf"), float("-inf"), None, 16.666],
            "f64": np.array([1000.123456789, 1000.131790122, np.nan, np.inf, -np.inf, 1000.140123455], dtype=np.float64),
            "i8": np.array([-128, -1, 0, 1, 42, 127], dtype=np.int8),
            "i16": np.array([-32768, -10, 0, 10, 2048, 32767], dtype=np.int16),
            "i32": [0, 1, 2, 100_000, -500_000, 2_000_000],
            "u16": np.array([0, 1, 512, 4095, 16384, 65535], dtype=np.uint16),
            "flags": [True, False, True, False, True, False],
            "mode": [
                "Hardware: Independent Flip",
                None,
                "Composed: Flip",
                "Hardware: Independent Flip",
                None,
                "Hardware: Legacy Flip",
            ],
        }
        hints = {
            "f32": "<f4",
            "f64": "<f8",
            "i8": "<i1",
            "i16": "<i2",
            "i32": "<i4",
            "u16": "<u2",
            "flags": "<i1",
            "mode": "category",
        }

        n, cols_json, payload = encode_series(cols, dtype_hints=hints)
        self.assertEqual(n, 6)
        self.assertIsInstance(payload, bytes)

        meta = json.loads(cols_json)
        mode_meta = next(c for c in meta if c["name"] == "mode")
        self.assertEqual(mode_meta["dtype"], "<i2")
        self.assertEqual(
            mode_meta["categories"],
            ["Hardware: Independent Flip", "Composed: Flip", "Hardware: Legacy Flip"],
        )

        decoded = decode_series(cols_json, payload, n)
        self.assertEqual(set(decoded.keys()), set(cols.keys()))

        # Float32 with NaN, None->NaN, +Inf, -Inf
        f32 = decoded["f32"]
        self.assertEqual(f32.dtype, np.dtype("<f4"))
        self.assertAlmostEqual(float(f32[0]), 1.25, places=5)
        self.assertTrue(math.isnan(float(f32[1])))
        self.assertTrue(math.isinf(float(f32[2])) and float(f32[2]) > 0)
        self.assertTrue(math.isinf(float(f32[3])) and float(f32[3]) < 0)
        self.assertTrue(math.isnan(float(f32[4])))
        self.assertAlmostEqual(float(f32[5]), 16.666, places=3)

        # Float64 exact precision
        np.testing.assert_array_equal(np.isnan(decoded["f64"]), np.isnan(cols["f64"]))
        self.assertEqual(float(decoded["f64"][0]), 1000.123456789)
        self.assertEqual(float(decoded["f64"][5]), 1000.140123455)

        # Signed / unsigned ints and booleans
        np.testing.assert_array_equal(decoded["i8"], cols["i8"])
        np.testing.assert_array_equal(decoded["i16"], cols["i16"])
        np.testing.assert_array_equal(decoded["i32"], np.array(cols["i32"], dtype="<i4"))
        np.testing.assert_array_equal(decoded["u16"], cols["u16"])
        np.testing.assert_array_equal(decoded["flags"], np.array([1, 0, 1, 0, 1, 0], dtype="<i1"))

        # Categorical strings with None
        self.assertEqual(decoded["mode"].tolist(), cols["mode"])

        # select_columns subsetting slices only requested columns
        sub = decode_series(cols_json, payload, n, select_columns=("f64", "mode"))
        self.assertEqual(set(sub.keys()), {"f64", "mode"})
        self.assertEqual(sub["mode"].tolist(), cols["mode"])
        self.assertEqual(float(sub["f64"][1]), 1000.131790122)

    def test_empty_series_roundtrip(self) -> None:
        n, cols_json, payload = encode_series(
            {"frame_idx": [], "pc_latency_ms": [], "mode": []},
            dtype_hints={"frame_idx": "<i4", "pc_latency_ms": "<f4", "mode": "category"},
        )
        self.assertEqual(n, 0)
        decoded = decode_series(cols_json, payload, 0)
        self.assertEqual(decoded["frame_idx"].size, 0)
        self.assertEqual(decoded["frame_idx"].dtype, np.dtype("<i4"))
        self.assertEqual(decoded["pc_latency_ms"].size, 0)
        self.assertEqual(decoded["pc_latency_ms"].dtype, np.dtype("<f4"))
        self.assertEqual(decoded["mode"].size, 0)
        self.assertEqual(decoded["mode"].dtype, object)

    def test_corruption_and_validation_errors(self) -> None:
        # Mismatched column lengths on encode
        with self.assertRaises(ValueError):
            encode_series({"a": [1, 2, 3], "b": [1, 2]})

        n, cols_json, payload = encode_series({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})

        # Wrong sample_count (byte length mismatch)
        with self.assertRaises(ValueError):
            decode_series(cols_json, payload, n + 1)

        # Truncated / corrupted zlib stream
        with self.assertRaises(ValueError):
            decode_series(cols_json, payload[:-4], n)

        with self.assertRaises(ValueError):
            decode_series(cols_json, b"not-a-zlib-stream", n)

        # Malformed columns_json
        with self.assertRaises(ValueError):
            decode_series("{bad-json", payload, n)

        # Out-of-range category code
        bad_cat_json = json.dumps([{"name": "mode", "dtype": "<i2", "categories": ["OnlyOne"]}])
        bad_cat_payload = zlib.compress(np.array([0, 99], dtype="<i2").tobytes())
        with self.assertRaises(ValueError):
            decode_series(bad_cat_json, bad_cat_payload, 2)


class TestLegacySeriesMigrationAndStorage(unittest.TestCase):
    def _build_legacy_db(self, db_path: Path) -> dict[str, int]:
        """Build a realistic pre-compression DB with legacy sat_pm_latency and sat_cfx_latency tables."""
        db.init_db(db_path)
        now = "2026-12-23T12:00:00+00:00"
        with db.get_connection(db_path) as conn:
            # Drop the new tables and recreate legacy row-per-frame tables + old view
            conn.execute("DROP TABLE IF EXISTS sat_pm_frame_series;")
            conn.execute("DROP TABLE IF EXISTS sat_cfx_frame_series;")
            conn.execute(
                """
                CREATE TABLE sat_pm_latency (
                    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
                    capture_id                INTEGER NOT NULL REFERENCES hub_capture(id) ON DELETE CASCADE,
                    frame_idx                 INTEGER NOT NULL,
                    time_in_seconds           REAL,
                    click_to_photon_ms        REAL,
                    all_input_to_photon_ms    REAL,
                    pc_latency_ms             REAL,
                    instrumented_latency_ms   REAL,
                    render_present_latency_ms REAL,
                    until_displayed_ms        REAL,
                    gpu_latency_ms            REAL,
                    is_excluded               INTEGER NOT NULL DEFAULT 0 CHECK (is_excluded IN (0, 1)),
                    UNIQUE (capture_id, frame_idx)
                );
                """
            )
            conn.execute("CREATE INDEX idx_sat_pm_lat_cap ON sat_pm_latency(capture_id, is_excluded);")
            conn.execute(
                """
                CREATE TABLE sat_cfx_latency (
                    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
                    capture_id               INTEGER NOT NULL REFERENCES hub_capture(id) ON DELETE CASCADE,
                    frame_idx                INTEGER NOT NULL,
                    pc_latency_ms            REAL NOT NULL,
                    until_displayed_ms       REAL,
                    until_render_complete_ms REAL,
                    is_excluded              INTEGER NOT NULL DEFAULT 0 CHECK (is_excluded IN (0, 1)),
                    UNIQUE (capture_id, frame_idx)
                );
                """
            )
            conn.execute("CREATE INDEX idx_sat_cfx_lat_cap ON sat_cfx_latency(capture_id, is_excluded);")

            pid = int(
                conn.execute(
                    "INSERT INTO project (name, is_published, ts_created, ts_last_modified) VALUES ('Migration Study', 1, ?, ?);",
                    (now, now),
                ).lastrowid
            )
            app_id = int(
                conn.execute(
                    "INSERT INTO application (title, executable_name) VALUES ('Star Citizen', 'StarCitizen.exe');"
                ).lastrowid
            )
            os_id = int(
                conn.execute("INSERT INTO operating_system (type, version) VALUES ('Windows', '11');").lastrowid
            )
            sys_id = int(
                conn.execute("INSERT INTO system_profile (cpu, gpu) VALUES ('9800X3D', 'RTX 5090');").lastrowid
            )
            disp_id = int(
                conn.execute(
                    "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                    "VALUES ('LG OLED', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');"
                ).lastrowid
            )
            tc_pm = int(
                conn.execute(
                    "INSERT INTO test_case (project_id, application_id, operating_system_id, system_profile_id, display_id, "
                    "tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status) "
                    "VALUES (?, ?, ?, ?, ?, 240, 'OFF', 1, 'COMPLETED');",
                    (pid, app_id, os_id, sys_id, disp_id),
                ).lastrowid
            )
            tc_cfx = int(
                conn.execute(
                    "INSERT INTO test_case (project_id, application_id, operating_system_id, system_profile_id, display_id, "
                    "tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, tested_framerate_cap, status) "
                    "VALUES (?, ?, ?, ?, ?, 240, 'OFF', 1, 120, 'COMPLETED');",
                    (pid, app_id, os_id, sys_id, disp_id),
                ).lastrowid
            )

            # 2 PresentMon runs (500 frames + 300 frames, with some excluded frames & NULLs)
            r_pm1 = int(
                conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'PM Run 1', ?);",
                    (tc_pm, now),
                ).lastrowid
            )
            r_pm2 = int(
                conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'PM Run 2', ?);",
                    (tc_pm, now),
                ).lastrowid
            )
            cap_pm1 = int(
                conn.execute(
                    "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) "
                    "VALUES ('PRESENTMON', 'mig_pm1', 'pm1.csv', ?);",
                    (now,),
                ).lastrowid
            )
            cap_pm2 = int(
                conn.execute(
                    "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) "
                    "VALUES ('PRESENTMON', 'mig_pm2', 'pm2.csv', ?);",
                    (now,),
                ).lastrowid
            )
            conn.execute("INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);", (r_pm1, cap_pm1, now))
            conn.execute("INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);", (r_pm2, cap_pm2, now))
            for cid, n_f in ((cap_pm1, 500), (cap_pm2, 300)):
                conn.execute(
                    "INSERT INTO sat_pm_frametime (capture_id, total_frames, avg_ms_between_presents, avg_ms_between_display_change) "
                    "VALUES (?, ?, 8.33, 8.33);",
                    (cid, n_f),
                )
                conn.executemany(
                    """
                    INSERT INTO sat_pm_latency (
                        capture_id, frame_idx, time_in_seconds, click_to_photon_ms,
                        all_input_to_photon_ms, pc_latency_ms, instrumented_latency_ms,
                        render_present_latency_ms, until_displayed_ms, gpu_latency_ms, is_excluded
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            cid,
                            i,
                            10.0 + i * 0.008333333,
                            None if i % 5 == 0 else 18.0 + (i % 7) * 0.25,
                            None,
                            16.5 + (i % 9) * 0.2,
                            12.0 + (i % 4) * 0.1,
                            4.2,
                            6.1,
                            3.5,
                            1 if i in (10, 20) else 0,
                        )
                        for i in range(1, n_f + 1)
                    ],
                )

            # 1 CapFrameX run (200 frames, 1 excluded)
            r_cfx = int(
                conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'CFX Run 1', ?);",
                    (tc_cfx, now),
                ).lastrowid
            )
            cap_cfx = int(
                conn.execute(
                    "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) "
                    "VALUES ('CAPFRAMEX', 'mig_cfx1', 'cfx1.json', ?);",
                    (now,),
                ).lastrowid
            )
            conn.execute("INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);", (r_cfx, cap_cfx, now))
            conn.execute(
                "INSERT INTO sat_cfx_frametime (capture_id, avg_ms_between_presents, avg_ms_between_display_change) VALUES (?, 8.33, 8.33);",
                (cap_cfx,),
            )
            conn.executemany(
                "INSERT INTO sat_cfx_latency (capture_id, frame_idx, pc_latency_ms, until_displayed_ms, until_render_complete_ms, is_excluded) "
                "VALUES (?, ?, ?, ?, ?, ?);",
                [(cap_cfx, i, 21.0 + (i % 5) * 0.3, 5.5, 4.0, 1 if i == 5 else 0) for i in range(1, 201)],
            )

        return {
            "pid": pid,
            "tc_pm": tc_pm,
            "tc_cfx": tc_cfx,
            "r_pm1": r_pm1,
            "r_pm2": r_pm2,
            "r_cfx": r_cfx,
            "cap_pm1": cap_pm1,
            "cap_pm2": cap_pm2,
            "cap_cfx": cap_cfx,
        }

    def test_legacy_migration_parity_idempotency_reads_exclusions_cascade_and_vacuum(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_series_mig_") as td:
            root = Path(td)
            db_path = root / "legacy_series.db"
            ids = self._build_legacy_db(db_path)

            # 1. Run init_db() -> migrates both legacy tables, drops them, vacuums once
            res1 = db.init_db(db_path)
            self.assertIn("migrated", res1)  # backward-compatible with install.ps1
            ser_res1 = res1["series_migration"]
            self.assertTrue(ser_res1["migrated"])
            self.assertTrue(ser_res1["vacuumed"])
            self.assertEqual(ser_res1["pm_captures_migrated"], 2)
            self.assertEqual(ser_res1["pm_frames_migrated"], 800)
            self.assertEqual(ser_res1["cfx_captures_migrated"], 1)
            self.assertEqual(ser_res1["cfx_frames_migrated"], 200)

            with db.get_connection(db_path) as conn:
                tables = {
                    str(r[0])
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
                }
                self.assertNotIn("sat_pm_latency", tables)
                self.assertNotIn("sat_cfx_latency", tables)
                self.assertIn("sat_pm_frame_series", tables)
                self.assertIn("sat_cfx_frame_series", tables)

                # Metadata-only frame counts (total vs valid)
                self.assertEqual(db.get_pm_frame_count(conn), 800)
                self.assertEqual(db.get_pm_frame_count(conn, valid_only=True), 796)  # 2 excluded per capture
                self.assertEqual(db.get_cfx_frame_count(conn), 200)
                self.assertEqual(db.get_cfx_frame_count(conn, valid_only=True), 199)

                # Single & bulk reads match original data numerically
                pm1 = db.read_pm_frame_series(conn, ids["cap_pm1"])
                self.assertIsNotNone(pm1)
                self.assertEqual(int(pm1["frame_idx"].size), 500)
                self.assertEqual(int(pm1["frame_idx"][0]), 1)
                self.assertEqual(int(pm1["frame_idx"][-1]), 500)
                self.assertAlmostEqual(float(pm1["time_in_seconds"][0]), 10.008333333, places=8)
                self.assertAlmostEqual(float(pm1["pc_latency_ms"][0]), 16.7, places=4)
                self.assertTrue(math.isnan(float(pm1["click_to_photon_ms"][4])))  # frame_idx=5 was NULL
                self.assertEqual(int(pm1["is_excluded"][9]), 1)  # frame_idx=10 excluded
                self.assertEqual(int(pm1["is_excluded"][0]), 0)

                bulk = db.read_pm_frame_series_bulk(
                    conn, [ids["cap_pm1"], ids["cap_pm2"]], columns=("frame_idx", "pc_latency_ms")
                )
                self.assertEqual(set(bulk.keys()), {ids["cap_pm1"], ids["cap_pm2"]})
                self.assertEqual(set(bulk[ids["cap_pm2"]].keys()), {"frame_idx", "pc_latency_ms"})
                self.assertEqual(int(bulk[ids["cap_pm2"]]["frame_idx"].size), 300)

            # 2. Second init_db() call is a fast, safe no-op (no VACUUM)
            res2 = db.init_db(db_path)
            self.assertFalse(res2["series_migration"]["migrated"])
            self.assertFalse(res2["series_migration"]["vacuumed"])

            # 3. Services status counts, Level 3 single-run reads, exclusion toggle & Release ZIP
            with (
                patch.object(db, "DB_PATH", db_path),
                patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)),
            ):
                services.invalidate_summary_cache()
                status = services.get_db_status_summary()
                self.assertEqual(status["pm_samples"], 796)
                self.assertEqual(status["cfx_samples"], 199)
                self.assertEqual(status["sample_count"], 995)

                # Level 3 single-run read
                run_bundle = services.list_test_runs(ids["tc_pm"])
                self.assertEqual(run_bundle["case_primary_metric"], "PM_PC_LATENCY")
                self.assertEqual(run_bundle["aggregate_stats"]["count"], 796)
                r1_obj = next(r for r in run_bundle["runs"] if r["id"] == ids["r_pm1"])
                self.assertEqual(len(r1_obj["measurements"]), 500)

                # Toggle per-frame exclusion via synthetic sample_row_id
                first_sample_id = int(r1_obj["measurements"][0]["sample_row_id"])
                services.set_sample_excluded("PRESENTMON", first_sample_id, True)
                self.assertEqual(services.get_db_status_summary()["pm_samples"], 795)
                services.set_sample_excluded("PRESENTMON", first_sample_id, False)
                self.assertEqual(services.get_db_status_summary()["pm_samples"], 796)

                # Release ZIP export includes all non-excluded PM & CFX latency samples
                out_zip = root / "release.zip"
                publish_release(
                    "series-test",
                    db_path=db_path,
                    settings_path=root / "missing.json",
                    out_zip=out_zip,
                    include_raw_captures=False,
                )
                with zipfile.ZipFile(out_zip, "r") as zf:
                    samp_rows = list(csv.DictReader(io.StringIO(zf.read("csv/latency_samples.csv").decode("utf-8"))))
                pm_pc_rows = [r for r in samp_rows if r["source_metric"] == "PM_PC_LATENCY"]
                cfx_pc_rows = [r for r in samp_rows if r["source_metric"] == "CFX_PC_LATENCY"]
                self.assertEqual(len(pm_pc_rows), 796)
                self.assertEqual(len(cfx_pc_rows), 199)

                # Storage stats & explicit VACUUM compaction
                st_before = services.get_db_storage_stats()
                self.assertEqual(st_before["pm_captures"], 2)
                self.assertEqual(st_before["pm_frames"], 800)
                self.assertEqual(st_before["cfx_captures"], 1)
                self.assertEqual(st_before["cfx_frames"], 200)
                self.assertGreater(st_before["total_compressed_bytes"], 0)

                # Deleting a hub_capture cascades and removes its sat_pm_frame_series row
                services.delete_test_run(ids["r_pm2"])
                with db.get_connection(db_path) as conn:
                    self.assertIsNone(db.read_pm_frame_series(conn, ids["cap_pm2"]))
                    self.assertEqual(db.get_pm_frame_count(conn), 500)

                compact_res = services.compact_database()
                self.assertEqual(compact_res["db_name"], "legacy_series.db")
                self.assertGreater(compact_res["bytes_after"], 0)

    def test_migration_aborts_and_preserves_legacy_table_on_parity_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_series_abort_") as td:
            db_path = Path(td) / "abort_test.db"
            self._build_legacy_db(db_path)

            # Simulate corrupted write that drops 1 frame -> parity check MUST abort & preserve sat_pm_latency
            orig_write = db.write_pm_frame_series

            def _bad_write(conn, cap_id, cols, **kw):
                truncated = {k: v[:-1] for k, v in cols.items()}
                return orig_write(conn, cap_id, truncated, **kw)

            with patch.object(db, "write_pm_frame_series", side_effect=_bad_write):
                with self.assertRaises(RuntimeError):
                    db.migrate_cold_series_storage(db_path)

            with closing(sqlite3.connect(db_path)) as conn:
                tables = {
                    str(r[0])
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
                }
                self.assertIn("sat_pm_latency", tables)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM sat_pm_latency;").fetchone()[0], 800)


if __name__ == "__main__":
    unittest.main()
