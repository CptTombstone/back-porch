from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analysis.compare import (
    CompareItem,
    compute_compare_lines_and_lshape,
    invalidate_compare_caches,
    list_compare_candidates,
)
from analysis.frametime_series import (
    FRAMETIME_SERIES_ENCODING,
    build_per_frame_fps_samples,
    decode_float32_series,
    encode_float32_series,
)
import db
import services


def _build_sparse_pcl_presentmon_csv(total_frames: int = 400, frame_ms: float = 6.25, pcl_every: int = 20) -> bytes:
    """Build a realistic PresentMon CSV where all frames have MsBetweenPresents/DisplayChange (~160 FPS)
    but MsPCLatency is only populated sparsely (every 20th frame, like Star Citizen)."""
    header = (
        "Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,PresentFlags,AllowsTearing,"
        "PresentMode,TimeInSeconds,MsBetweenPresents,MsBetweenDisplayChange,MsUntilDisplayed,MsPCLatency"
    )
    lines = [header]
    t = 0.0
    for i in range(total_frames):
        dt = frame_ms + (0.25 if (i % 5 == 0) else -0.06)
        t += dt / 1000.0
        pcl = f"{22.0 + (i % 4):.2f}" if (i % pcl_every == 0) else ""
        lines.append(
            f"StarCitizen.exe,9864,0x100,DXGI,0,0,1,Composed: Flip,{t:.6f},{dt:.4f},{dt:.4f},18.5,{pcl}"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


class TestFrametimeSeriesSatellite(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "ft_series.db"
        db.init_db(self.db_path)
        self._patch_db = patch.object(db, "DB_PATH", self.db_path)
        self._patch_svc_conn = patch.object(services, "get_connection", lambda: db.get_connection(self.db_path))
        self._patch_cmp_conn = patch("analysis.compare.get_connection", lambda: db.get_connection(self.db_path))
        self._patch_db.start()
        self._patch_svc_conn.start()
        self._patch_cmp_conn.start()
        services.invalidate_summary_cache()
        invalidate_compare_caches()

        now = "2026-12-23T11:30:00+00:00"
        with db.get_connection(self.db_path) as conn:
            self.pid = int(
                conn.execute(
                    "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('FT Project', ?, ?);",
                    (now, now),
                ).lastrowid
            )
            self.app_id = int(
                conn.execute(
                    "INSERT INTO application (title, executable_name) VALUES ('Star Citizen', 'StarCitizen.exe');"
                ).lastrowid
            )
            self.disp_id = int(
                conn.execute(
                    """
                    INSERT INTO display (
                        model, display_panel_type, max_refresh_rate,
                        max_resolution_w, max_resolution_h, vrr_type
                    ) VALUES ('OLED 240', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                    """
                ).lastrowid
            )
            self.tc_id = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        project_id, application_id, display_id,
                        tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                    ) VALUES (?, ?, ?, 240, 'OFF', 1, 'IN-PROGRESS');
                    """,
                    (self.pid, self.app_id, self.disp_id),
                ).lastrowid
            )

    def tearDown(self) -> None:
        self._patch_cmp_conn.stop()
        self._patch_svc_conn.stop()
        self._patch_db.stop()
        services.invalidate_summary_cache()
        invalidate_compare_caches()
        self._tmp.cleanup()

    def test_float32_zlib_codec_roundtrip(self) -> None:
        raw = np.linspace(5.5, 12.5, 3200, dtype=np.float64)
        blob = encode_float32_series(raw)
        self.assertIsNotNone(blob)
        assert blob is not None
        decoded = decode_float32_series(blob, FRAMETIME_SERIES_ENCODING)
        self.assertEqual(decoded.size, 3200)
        self.assertTrue(np.allclose(decoded, raw, atol=1e-4))
        samps = build_per_frame_fps_samples(decoded, max_points=500)
        self.assertLessEqual(len(samps), 500)
        self.assertGreater(len(samps), 400)

    def test_presentmon_persists_full_frame_series_and_eliminates_sparse_compare_spikes(self) -> None:
        csv_bytes = _build_sparse_pcl_presentmon_csv(total_frames=400, frame_ms=6.25, pcl_every=20)
        rid = services.import_presentmon_bytes(
            self.tc_id, csv_bytes, filename="sc_sparse_pcl.csv", ingest_method="FOLDER_WATCH"
        )

        # 1. Verify sat_frametime_series stored all 400 frames while sat_pm_latency has 20 sparse rows
        with db.get_connection(self.db_path) as conn:
            ft_row = conn.execute("SELECT frame_count, presents_blob, display_blob FROM sat_frametime_series;").fetchone()
            lat_n = conn.execute("SELECT COUNT(*) FROM sat_pm_latency;").fetchone()[0]
        self.assertIsNotNone(ft_row)
        self.assertEqual(int(ft_row["frame_count"]), 400)
        self.assertEqual(lat_n, 20)

        # 2. Workbench list_test_runs reports all 400 frames for both Display and Present sources
        run_data_disp = services.list_test_runs(self.tc_id, framerate_source="display")
        self.assertTrue(run_data_disp["has_framerate_data"])
        self.assertEqual(run_data_disp["framerate_source"], "display")
        self.assertEqual(set(run_data_disp["framerate_sources_available"]), {"display", "present"})
        agg_fps = run_data_disp["aggregate_framerate_stats"]
        self.assertTrue(agg_fps["is_full_frame"])
        self.assertEqual(agg_fps["count"], 400)
        self.assertAlmostEqual(agg_fps["avg_fps"], 160.0, delta=2.0)

        run_data_pres = services.list_test_runs(self.tc_id, framerate_source="present")
        self.assertEqual(run_data_pres["framerate_source"], "present")
        self.assertEqual(run_data_pres["aggregate_framerate_stats"]["source"], "present")
        self.assertEqual(run_data_pres["aggregate_framerate_stats"]["count"], 400)

        # 3. Compare display_time & frametime return true ~6.25 ms across all 400 frames (ZERO 125ms+ fake spikes)
        item = CompareItem(kind="run", id=rid, label="SC Run", color="#38BDF8")
        for metric in ("display_time", "frametime"):
            res = compute_compare_lines_and_lshape([item], "PRESENTMON", metric)
            s0 = res["series"][0]
            self.assertTrue(s0["has_data"])
            self.assertEqual(s0["raw_count"], 400)
            max_y = max(pt[1] for pt in s0["points"] if pt is not None)
            self.assertLess(max_y, 10.0, f"Expected real ~6.25ms {metric}, got spike {max_y}ms")

        # 4. Legacy sparse fallback (delete sat_frametime_series row) ALSO avoids fake 125ms gap spikes!
        with db.get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM sat_frametime_series;")
        invalidate_compare_caches()
        res_legacy = compute_compare_lines_and_lshape([item], "PRESENTMON", "display_time")
        s_leg = res_legacy["series"][0]
        self.assertTrue(s_leg["has_data"])
        max_leg_y = max(pt[1] for pt in s_leg["points"] if pt is not None)
        self.assertLess(max_leg_y, 10.0, f"Legacy sparse fallback spiked to {max_leg_y}ms")

        # 5. Hot paths never touch sat_frametime_series
        traced_sql: list[str] = []
        orig_get_conn = db.get_connection

        def _tracing_conn():
            cm = orig_get_conn(self.db_path)

            class _Wrap:
                def __enter__(self_inner):
                    c = cm.__enter__()
                    c.set_trace_callback(traced_sql.append)
                    return c

                def __exit__(self_inner, exc_type, exc, tb):
                    return cm.__exit__(exc_type, exc, tb)

            return _Wrap()

        services.invalidate_summary_cache()
        invalidate_compare_caches()
        with patch.object(services, "get_connection", _tracing_conn), patch("analysis.compare.get_connection", _tracing_conn):
            _ = services.list_projects()
            _ = services.list_test_cases_with_stats(self.pid)
            _ = list_compare_candidates(self.pid)
        bad_q = [q for q in traced_sql if "sat_frametime_series" in q.lower()]
        self.assertEqual(bad_q, [], f"Hot path scanned sat_frametime_series: {bad_q}")

        # 6. Deleting run cascades to sat_frametime_series
        rid2 = services.import_presentmon_bytes(
            self.tc_id, _build_sparse_pcl_presentmon_csv(total_frames=120), filename="sc_del.csv"
        )
        with db.get_connection(self.db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM sat_frametime_series;").fetchone()[0], 1)
        services.delete_test_run(rid2)
        with db.get_connection(self.db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM sat_frametime_series;").fetchone()[0], 0)

    def test_protocol_queue_label_formats_fg_stack_cleanly(self) -> None:
        with db.get_connection(self.db_path) as conn:
            tech_id = int(
                conn.execute("SELECT id FROM pipeline_technology WHERE name = 'DLSS-FG';").fetchone()[0]
            )
            cfg_id = int(
                conn.execute(
                    "INSERT INTO pipeline_tech_config (technology_id, mode, multiplier) VALUES (?, 'FIXED', 2.0);",
                    (tech_id,),
                ).lastrowid
            )
            conn.execute(
                "INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order) VALUES (?, ?, 1);",
                (self.tc_id, cfg_id),
            )
        q = services.get_or_init_project_queue(self.pid)
        lbl = q["items"][0]["case_label"]
        self.assertNotIn("{", lbl)
        self.assertIn("DLSS-FG X2", lbl)


if __name__ == "__main__":
    unittest.main()
