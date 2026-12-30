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

        # 1. Verify sat_frametime_series stored all 400 frames while sat_pm_frame_series has 20 sparse rows
        with db.get_connection(self.db_path) as conn:
            ft_row = conn.execute("SELECT frame_count, presents_blob, display_blob FROM sat_frametime_series;").fetchone()
            lat_n = db.get_pm_frame_count(conn)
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

    def test_unified_present_and_display_charts_and_spike_preservation(self) -> None:
        """CapFrameX-style unified charts plot Present (blue, underneath) + Display (green, on top)
        for both Frametime and Framerate across L2/L3 timelines and L2 boxplots, with spike-preserving
        envelope sampling for Frame Gen oscillating Present times."""
        from ui.echart_helpers import (
            build_case_framerate_boxplot_option,
            build_case_framerate_timeline_option,
            build_case_frametime_boxplot_option,
            build_case_frametime_timeline_option,
            build_run_framerate_scatter_option,
            build_run_frametime_option,
            echart_palette,
        )

        # Build a realistic 4x Frame Generation PresentMon CSV (2800 frames -> triggers downsampling > 2000)
        # Display stays smooth ~3.3 ms (~300 FPS); Present oscillates ~13.0 ms + three ~0.1 ms burst presents.
        header = (
            "Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,PresentFlags,AllowsTearing,"
            "PresentMode,TimeInSeconds,MsBetweenPresents,MsBetweenDisplayChange,MsUntilDisplayed,MsPCLatency"
        )
        lines = [header]
        t = 0.0
        for i in range(2800):
            disp_ms = 3.33 + (0.2 if (i % 17 == 0) else 0.0)
            pres_ms = 13.0 if (i % 4 == 0) else 0.15
            t += disp_ms / 1000.0
            pcl = "24.0" if (i % 100 == 0) else ""
            lines.append(
                f"Cyberpunk2077.exe,4400,0x100,DXGI,0,0,1,Hardware Composed: Independent Flip,"
                f"{t:.6f},{pres_ms:.4f},{disp_ms:.4f},18.0,{pcl}"
            )
        csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        services.import_presentmon_bytes(self.tc_id, csv_bytes, filename="cp2077_fg4x.csv")

        data = services.list_test_runs(self.tc_id)
        r0 = data["runs"][0]
        self.assertIsNotNone(r0["display_frametime_array"])
        self.assertIsNotNone(r0["present_frametime_array"])
        self.assertIsNotNone(data["aggregate_display_framerate_stats"])
        self.assertIsNotNone(data["aggregate_present_framerate_stats"])
        self.assertEqual(r0["display_frametime_array"].size, 2800)
        self.assertEqual(r0["present_frametime_array"].size, 2800)

        pal = echart_palette(dark=True)
        rwf = [(0, r0, r0["framerate_samples"])]

        # 1. L2 Frametime Timeline: Present (blue, z<Display) + Display (white on dark, on top) + readable metric pills
        opt_l2_ft = build_case_frametime_timeline_option(
            rwf,
            data["aggregate_framerate_stats"],
            pal,
            present_agg_fps=data["aggregate_present_framerate_stats"],
        )
        s_map_l2_ft = {s["name"]: s for s in opt_l2_ft["series"]}
        self.assertIn("Present Frametime", s_map_l2_ft)
        self.assertIn("Display Frametime", s_map_l2_ft)
        self.assertEqual(s_map_l2_ft["Present Frametime"]["itemStyle"]["color"], pal["accent"])
        self.assertEqual(s_map_l2_ft["Display Frametime"]["itemStyle"]["color"], pal["display_trace"])
        self.assertEqual(pal["display_trace"], "#FFFFFF")
        self.assertLess(s_map_l2_ft["Present Frametime"]["z"], s_map_l2_ft["Display Frametime"]["z"])
        # Verify reference metric markLine renders above traces with high-contrast pill labels
        ml_l2_ft = s_map_l2_ft["Display Frametime"]["markLine"]
        self.assertGreaterEqual(int(ml_l2_ft.get("z", 0)), 20)
        for item in ml_l2_ft["data"]:
            if "yAxis" in item:
                lbl = item["label"]
                self.assertTrue(lbl.get("backgroundColor"))
                self.assertEqual(lbl.get("borderWidth"), 1)
                self.assertGreaterEqual(int(lbl.get("fontWeight", 0)), 600)
        # Verify snappy hover performance settings for CPU software-rendered native mode:
        # zero CSS lag/shadow, isolated axisPointer on zlevel 2, triggerEmphasis disabled, no shadowBlur
        self.assertEqual(opt_l2_ft["tooltip"].get("transitionDuration"), 0)
        self.assertIs(opt_l2_ft["tooltip"].get("displayTransition"), False)
        self.assertIn("box-shadow: none", str(opt_l2_ft["tooltip"].get("extraCssText") or ""))
        self.assertIs(opt_l2_ft["tooltip"]["axisPointer"].get("animation"), False)
        self.assertEqual(opt_l2_ft["xAxis"]["axisPointer"].get("zlevel"), 2)
        self.assertIs(opt_l2_ft["xAxis"]["axisPointer"].get("triggerEmphasis"), False)
        self.assertTrue(s_map_l2_ft["Present Frametime"].get("emphasis", {}).get("disabled"))
        self.assertTrue(s_map_l2_ft["Present Frametime"].get("silent"))
        self.assertEqual(s_map_l2_ft["Present Frametime"].get("symbol"), "none")
        self.assertTrue(s_map_l2_ft["Display Frametime"].get("emphasis", {}).get("disabled"))
        for item in ml_l2_ft["data"]:
            if "yAxis" in item:
                self.assertNotIn("shadowBlur", item.get("lineStyle") or {})
        self.assertEqual(opt_l2_ft["yAxis"]["name"], "Frametime (ms)")
        # Verify Present envelope preserves both ~13 ms highs and ~0.15 ms lows despite 2800 -> <=2000 sampling
        pres_ys = [
            pt["value"][1] if isinstance(pt, dict) else pt[1]
            for pt in s_map_l2_ft["Present Frametime"]["data"]
            if pt is not None
        ]
        self.assertGreaterEqual(max(pres_ys), 12.5)
        self.assertLessEqual(min(pres_ys), 0.25)

        # 2. L2 Framerate Timeline: Present FPS + Display FPS on single chart
        opt_l2_fps = build_case_framerate_timeline_option(
            rwf,
            data["aggregate_framerate_stats"],
            pal,
            present_agg_fps=data["aggregate_present_framerate_stats"],
            fps_window_ms=1000.0,
            show_raw_trace=False,
        )
        s_map_l2_fps = {s["name"]: s for s in opt_l2_fps["series"]}
        self.assertIn("Present FPS (1000 ms)", s_map_l2_fps)
        self.assertIn("Display FPS (1000 ms)", s_map_l2_fps)
        self.assertEqual(s_map_l2_fps["Present FPS (1000 ms)"]["itemStyle"]["color"], pal["accent"])
        self.assertEqual(s_map_l2_fps["Display FPS (1000 ms)"]["itemStyle"]["color"], pal["display_trace"])
        self.assertEqual(opt_l2_fps["yAxis"]["name"], "Framerate (FPS)")

        # 3. L2 Boxplots (Frametime & Framerate): grouped Present + Display boxplots
        opt_ft_box, _ = build_case_frametime_boxplot_option(rwf, pal)
        self.assertEqual([s["name"] for s in opt_ft_box["series"]], ["Present Frametime", "Display Frametime"])
        opt_fps_box, _ = build_case_framerate_boxplot_option(rwf, pal)
        self.assertEqual([s["name"] for s in opt_fps_box["series"]], ["Present FPS", "Display FPS"])

        # 4. L3 Run Frametime & Framerate: both Present and Display on shared elapsed-time axis
        opt_l3_ft = build_run_frametime_option(
            r0["framerate_samples"],
            r0["framerate_stats"],
            pal,
            frametime_array=r0["frametime_array"],
            frametime_elapsed_s=r0["frametime_elapsed_s"],
            present_frametime_array=r0["present_frametime_array"],
            present_frametime_elapsed_s=r0["present_frametime_elapsed_s"],
            present_fps_stats=r0["present_framerate_stats"],
        )
        s_map_l3_ft = {s["name"]: s for s in opt_l3_ft["series"]}
        self.assertIn("Present Frametime", s_map_l3_ft)
        self.assertIn("Display Frametime", s_map_l3_ft)
        l3_pres_ys = [pt[1] for pt in s_map_l3_ft["Present Frametime"]["data"] if pt is not None]
        self.assertGreaterEqual(max(l3_pres_ys), 12.5)
        self.assertLessEqual(min(l3_pres_ys), 0.25)

        opt_l3_fps = build_run_framerate_scatter_option(
            r0["framerate_samples"],
            r0["framerate_stats"],
            pal,
            frametime_array=r0["frametime_array"],
            frametime_elapsed_s=r0["frametime_elapsed_s"],
            present_frametime_array=r0["present_frametime_array"],
            present_frametime_elapsed_s=r0["present_frametime_elapsed_s"],
            present_fps_stats=r0["present_framerate_stats"],
            fps_window_ms=1000.0,
            show_raw_trace=False,
        )
        s_map_l3_fps = {s["name"]: s for s in opt_l3_fps["series"]}
        self.assertIn("Present FPS (1000 ms)", s_map_l3_fps)
        self.assertIn("Display FPS (1000 ms)", s_map_l3_fps)

        # 5. Single-source fallback (no Present array): renders cleanly without duplicate series
        r_single = dict(r0)
        r_single["present_frametime_array"] = None
        r_single["present_frametime_elapsed_s"] = None
        opt_single_ft = build_case_frametime_timeline_option([(0, r_single, r0["framerate_samples"])], data["aggregate_framerate_stats"], pal)
        self.assertEqual([s["name"] for s in opt_single_ft["series"]], ["Frametime"])
        opt_single_box, _ = build_case_frametime_boxplot_option([(0, r_single, r0["framerate_samples"])], pal)
        self.assertEqual([s["name"] for s in opt_single_box["series"]], ["Run Frametime Distribution", "Frames"])

        # 6. Workbench no longer renders Display/Present segmented toggles for Framerate/Frametime
        wb_src = Path("ui/workbench.py").read_text(encoding="utf-8")
        self.assertNotIn("set_case_fps_source", wb_src)
        self.assertNotIn("set_run_fps_source", wb_src)
        # 7. Tooltip JS helper reads zero-copy chart.getModel().option and caches segment indices
        from ui.theme import _NEAREST_TOOLTIP_JS
        self.assertIn("chart.getModel()", _NEAREST_TOOLTIP_JS)
        self.assertIn("_segCache", _NEAREST_TOOLTIP_JS)

    def test_run_boundary_labels_sit_to_left_of_each_runs_right_divider(self) -> None:
        from ui.echart_helpers import (
            build_case_framerate_timeline_option,
            build_case_frametime_timeline_option,
            build_case_timeline_option,
            echart_palette,
        )

        pal = echart_palette(dark=True)

        # 3 runs of lengths 10, 15, 20 -> dividers at 9.5, 24.5; right edge at 44.5
        def _make_fps_run(rid: int, n: int) -> tuple[int, dict, list[dict]]:
            samples = [
                {"sample_index": i + 1, "timestamp_s": i * 0.01, "frametime_ms": 8.0, "fps": 125.0}
                for i in range(n)
            ]
            return (rid - 1, {"id": rid, "title": f"Run {rid}"}, samples)

        runs_fps = [_make_fps_run(1, 10), _make_fps_run(2, 15), _make_fps_run(3, 20)]
        agg_fps = {"avg_ft_ms": 8.0, "p99_ft_ms": 8.0, "avg_fps": 125.0}

        for opt in (
            build_case_frametime_timeline_option(runs_fps, agg_fps, pal),
            build_case_framerate_timeline_option(runs_fps, agg_fps, pal),
        ):
            marks = [
                m
                for s in opt["series"]
                for m in (s.get("markLine") or {}).get("data", [])
                if "xAxis" in m
            ]
            self.assertEqual([m["label"]["formatter"] for m in marks], ["Run 1", "Run 2", "Run 3"])
            self.assertEqual([m["xAxis"] for m in marks], [9.5, 24.5, 44.5])
            # Run 1 & Run 2 sit on visible dotted dividers; Run 3 sits on transparent right edge
            self.assertEqual(marks[0]["lineStyle"].get("type"), "dotted")
            self.assertEqual(marks[1]["lineStyle"].get("type"), "dotted")
            self.assertEqual(marks[2]["lineStyle"].get("color"), "transparent")
            # No markLine at x=0 colliding with the Y-axis
            self.assertNotIn(0, [m["xAxis"] for m in marks])

        # Shots Over Time (Latency) follows the exact same convention
        def _make_lat_run(rid: int, n: int) -> tuple[int, dict, list[float], set[int]]:
            meas = [
                {"id": rid * 100 + i, "sample_index": i + 1, "latency_ms": 20.0, "is_excluded": 0}
                for i in range(n)
            ]
            return (rid - 1, {"id": rid, "measurements": meas}, [20.0] * n, set())

        runs_lat = [_make_lat_run(1, 10), _make_lat_run(2, 15), _make_lat_run(3, 20)]
        opt_lat = build_case_timeline_option(runs_lat, {"median": 20.0, "mean": 20.0, "stddev": 0.0}, pal)
        lat_marks = [
            m
            for s in opt_lat["series"]
            for m in (s.get("markLine") or {}).get("data", [])
            if "xAxis" in m
        ]
        self.assertEqual([m["label"]["formatter"] for m in lat_marks], ["Run 1", "Run 2", "Run 3"])
        self.assertEqual([m["xAxis"] for m in lat_marks], [9.5, 24.5, 44.5])
        self.assertEqual(lat_marks[0]["lineStyle"].get("type"), "dotted")
        self.assertEqual(lat_marks[1]["lineStyle"].get("type"), "dotted")
        self.assertEqual(lat_marks[2]["lineStyle"].get("color"), "transparent")


if __name__ == "__main__":
    unittest.main()
