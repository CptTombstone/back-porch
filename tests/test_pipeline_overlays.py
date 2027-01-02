from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analysis.sc_telemetry import encode_sc_series
import db
from pipeline_analysis import (
    align_telemetry_to_frames,
    align_telemetry_to_time,
    classify_bottleneck,
    compute_smoothed_fps,
    estimate_series_lag,
    smooth_frametime_series,
)
from pipeline_overlays import (
    SC_DEFAULT_TIME_OFFSET_S,
    build_l2_overlay_series,
    build_l3_overlay_series,
    discover_available_overlays,
    load_overlay_traces,
)
import services
from ui.echart_helpers import (
    build_case_framerate_timeline_option,
    build_case_frametime_timeline_option,
    build_run_framerate_scatter_option,
    build_run_frametime_option,
    compute_l2_runs_layout,
    echart_palette,
)


def _build_presentmon_pipeline_csv(
    *,
    n_frames: int = 120,
    ft_ms: float = 10.0,
    gpu_busy_ms: float = 9.6,
    cpu_busy_ms: float = 5.2,
    cpu_wait_ms: float = 4.4,
    gpu_wait_ms: float = 0.2,
    pcl_every: int = 10,
) -> bytes:
    header = (
        "Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,PresentFlags,AllowsTearing,"
        "PresentMode,TimeInSeconds,MsBetweenPresents,MsBetweenDisplayChange,MsGPUBusy,MsGPUWait,"
        "MsCPUBusy,MsCPUWait,MsUntilDisplayed,MsPCLatency"
    )
    lines = [header]
    t = 0.0
    for i in range(n_frames):
        t += ft_ms / 1000.0
        pcl = f"{18.0 + (i % 3) * 0.5:.2f}" if (i % pcl_every == 0) else ""
        lines.append(
            f"StarCitizen.exe,4242,0x100,DXGI,0,0,1,Hardware: Independent Flip,{t:.6f},"
            f"{ft_ms:.3f},{ft_ms:.3f},{gpu_busy_ms:.3f},{gpu_wait_ms:.3f},{cpu_busy_ms:.3f},{cpu_wait_ms:.3f},12.0,{pcl}"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


class TestPipelineSignalProcessing(unittest.TestCase):
    def test_harmonic_smoothed_fps_constant_and_alternating_vs_arithmetic_mean(self) -> None:
        # 1. Constant 10 ms frametime -> exact 100.0 FPS everywhere
        ft_const = np.full(200, 10.0, dtype=np.float64)
        ts_const = np.cumsum(ft_const)
        fps_const = compute_smoothed_fps(ts_const, ft_const, window_ms=1000.0)
        np.testing.assert_allclose(fps_const, 100.0, rtol=1e-9, atol=1e-9)

        # 2. Alternating 5 ms (200 FPS) and 15 ms (66.67 FPS):
        #    True harmonic average FPS over any balanced window = 1000 / 10.0 = 100.0 FPS
        #    (Naive arithmetic mean of instantaneous FPS would wrongly give 133.33 FPS!)
        ft_alt = np.array([5.0, 15.0] * 100, dtype=np.float64)
        ts_alt = np.cumsum(ft_alt)
        fps_alt = compute_smoothed_fps(ts_alt, ft_alt, window_ms=1000.0)
        mid = fps_alt[40:160]
        arith_fps_wrong = float(np.mean(1000.0 / ft_alt))
        self.assertGreater(arith_fps_wrong, 130.0)
        # Centered harmonic FPS stays right around 100.0 FPS (within half-cycle edge of 1000 ms window)
        self.assertAlmostEqual(float(np.mean(mid)), 100.0, delta=0.5)
        self.assertLess(float(np.max(np.abs(mid - 100.0))), 1.5)

    def test_time_window_handles_jitter_edges_and_nans(self) -> None:
        # Non-uniform timestamps: first 5 samples span 100 ms, next sample is 2000 ms later
        ts_ms = np.array([0.0, 25.0, 50.0, 75.0, 100.0, 2100.0], dtype=np.float64)
        vals = np.array([10.0, np.nan, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
        sm = smooth_frametime_series(ts_ms, vals, window_ms=500.0)
        # First 5 points are all within 500 ms of each other; NaN at idx=1 is ignored -> mean(10, 20, 30, 40) = 25.0
        for i in range(5):
            self.assertAlmostEqual(float(sm[i]), 25.0, places=6)
        # Isolated point at 2100 ms has only itself inside [1850, 2350]
        self.assertAlmostEqual(float(sm[5]), 50.0, places=6)

    def test_align_telemetry_to_frames_multi_run_breaks_and_offset_trimming(self) -> None:
        run1_t = np.linspace(0.0, 10.0, 101)  # 101 slots at offset 0..100 (0.1 s per slot)
        run2_t = np.linspace(0.0, 10.0, 51)   # 51 slots at offset 101..151 (0.2 s per slot)

        # Negative offset (-1.5 s): ticks at 0.0 and 1.0 shift to -1.5 and -0.5 -> DROPPED (never stacked at frame 0!)
        # Tick at 12.0 shifts to 10.5 (> 10.0) -> DROPPED cleanly.
        pts = align_telemetry_to_frames(
            [
                {
                    "capture_id": 10,
                    "offset": 0,
                    "run_elapsed_s": run1_t,
                    "tick_elapsed_s": [0.0, 1.0, 2.0, 6.5, 12.0],
                    "tick_values": [7.5, 8.0, 8.5, 9.0, 9.5],
                },
                {
                    "capture_id": 20,
                    "offset": 101,
                    "run_elapsed_s": run2_t,
                    "tick_elapsed_s": [0.5, 2.5, 6.5, 11.5],
                    "tick_values": [10.0, 10.5, 11.0, 11.5],
                },
            ],
            time_offset_s={10: -1.5, 20: -1.5},
        )
        # Run 1 keeps shifted [0.5, 5.0] -> frame indices [5, 50]
        # Separator None
        # Run 2 keeps shifted [1.0, 5.0, 10.0] -> local indices [5, 25, 50] -> global [106, 126, 151]
        self.assertEqual(len(pts), 6)
        self.assertIsNone(pts[2])
        r1_xs = [p[0] for p in pts[:2]]
        r2_xs = [p[0] for p in pts[3:]]
        self.assertEqual(r1_xs, [5, 50])
        self.assertEqual(r2_xs, [106, 126, 151])
        self.assertTrue(all(x > 0 for x in r1_xs))  # No pre-zero ticks piled onto frame 0

        # L3 time alignment filters NaN, shifts cleanly, drops pre-zero & post-duration ticks, and sorts
        l3_pts = align_telemetry_to_time(
            [0.5, 2.0, 1.0, 4.0, 12.0],
            [7.0, 10.0, float("nan"), 11.0, 12.0],
            time_offset_s=-1.5,
            run_duration_s=10.0,
        )
        self.assertEqual(l3_pts, [[0.5, 10.0], [2.5, 11.0]])

    def test_estimate_series_lag_recovers_1_5s_lag_and_guards_flat_runs(self) -> None:
        # 1. Synthetic 100 Hz PresentMon frametimes over 30 s + 1 Hz telemetry lagged by +1.5 s
        ref_t = np.linspace(0.0, 30.0, 3001)
        signal_fn = lambda t: 10.0 + 2.0 * np.sin(0.6 * t) + 1.1 * np.cos(1.35 * t + 0.4)
        ref_v = signal_fn(ref_t)

        true_lag_s = 1.5  # Telemetry sees the event 1.5 s AFTER PresentMon -> requires -1.5 s shift
        tgt_t = np.arange(0.2, 30.0, 1.0)
        tgt_v = signal_fn(tgt_t - true_lag_s)

        offset_s, corr = estimate_series_lag(ref_t, ref_v, tgt_t, tgt_v)
        self.assertIsNotNone(offset_s)
        self.assertIsNotNone(corr)
        self.assertAlmostEqual(float(offset_s), -1.5, delta=0.1)
        self.assertGreaterEqual(float(corr), 0.95)

        # 2. Constant / flat capped run (16.67 ms) with tiny random noise -> MUST return None (no bogus shift)
        rng = np.random.default_rng(42)
        flat_ref = 16.67 + rng.normal(0.0, 0.015, size=ref_t.size)
        flat_tgt = 16.67 + rng.normal(0.0, 0.015, size=tgt_t.size)
        flat_off, _ = estimate_series_lag(ref_t, flat_ref, tgt_t, flat_tgt)
        self.assertIsNone(flat_off)

        # 3. Insufficient overlapping samples -> returns (None, None)
        short_off, short_corr = estimate_series_lag(ref_t, ref_v, np.array([1.0, 2.0, 3.0]), np.array([10.0, 12.0, 9.0]))
        self.assertIsNone(short_off)
        self.assertIsNone(short_corr)


class TestBottleneckClassifier(unittest.TestCase):
    def test_gpu_bound_with_main_thread_backpressure_is_gpu_bound(self) -> None:
        res = classify_bottleneck(
            9.9,
            gpu_busy_ms=9.6,
            engine_gpu_ms=9.5,
            main_thread_ms=9.7,
            render_thread_ms=2.8,
        )
        self.assertEqual(res.label, "GPU-Bound")
        self.assertGreaterEqual(res.primary_ratio_pct or 0.0, 95.0)
        self.assertIn("backpressure", res.detail_text.lower())

    def test_render_thread_bound(self) -> None:
        res = classify_bottleneck(
            16.0,
            gpu_busy_ms=9.0,
            render_thread_ms=15.1,
            main_thread_ms=15.4,
        )
        self.assertEqual(res.label, "Render-Thread-Bound")
        self.assertAlmostEqual(res.primary_ratio_pct or 0.0, 94.4, delta=0.2)

    def test_main_thread_bound(self) -> None:
        res = classify_bottleneck(
            16.0,
            gpu_busy_ms=9.0,
            render_thread_ms=4.0,
            main_thread_ms=15.2,
        )
        self.assertEqual(res.label, "Main-Thread-Bound")
        self.assertAlmostEqual(res.primary_ratio_pct or 0.0, 95.0, delta=0.2)

    def test_cap_sync_limited(self) -> None:
        res = classify_bottleneck(
            16.67,
            gpu_busy_ms=6.5,
            cpu_busy_ms=4.2,
            cpu_wait_ms=12.4,
        )
        self.assertEqual(res.label, "Wait / Limiter-Bound")
        self.assertEqual(res.category, "wait_limited")

        # Also via explicit FPS cap match
        res_cap = classify_bottleneck(10.0, gpu_busy_ms=6.0, fps_cap=100)
        self.assertEqual(res_cap.label, "Cap Limited")
        self.assertEqual(res_cap.category, "cap_limited")

    def test_generic_presentmon_cpu_bound_and_indeterminate(self) -> None:
        res = classify_bottleneck(12.0, gpu_busy_ms=6.0, cpu_busy_ms=11.0)
        self.assertEqual(res.label, "CPU-Bound")
        self.assertAlmostEqual(res.primary_ratio_pct or 0.0, 91.7, delta=0.2)

        res_ind = classify_bottleneck(12.0)
        self.assertEqual(res_ind.label, "Indeterminate")


class TestOverlayDiscoveryAndChartBuilders(unittest.TestCase):
    def test_discover_and_load_pm_only_vs_star_citizen_and_y_axis_clamping(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_overlays_") as td:
            db_path = Path(td) / "overlays.db"
            db.init_db(db_path)
            now = "2026-12-24T01:00:00+00:00"
            with db.get_connection(db_path) as conn:
                pid = int(
                    conn.execute(
                        "INSERT INTO project (name, primary_domain, ts_created, ts_last_modified) VALUES ('Overlay Test', 'framerate', ?, ?);",
                        (now, now),
                    ).lastrowid
                )
                app_id = int(
                    conn.execute(
                        "INSERT INTO application (title, executable_name) VALUES ('Star Citizen', 'StarCitizen.exe');"
                    ).lastrowid
                )
                disp_id = int(
                    conn.execute(
                        "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                        "VALUES ('OLED', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');"
                    ).lastrowid
                )
                tc_id = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, status) VALUES (?, ?, ?, 240, 'OFF', 1, 'IN-PROGRESS');",
                        (pid, app_id, disp_id),
                    ).lastrowid
                )

            with (
                patch.object(db, "DB_PATH", db_path),
                patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)),
            ):
                services.invalidate_summary_cache()
                csv_bytes = _build_presentmon_pipeline_csv(n_frames=120, ft_ms=10.0, gpu_busy_ms=9.6, cpu_busy_ms=5.2)
                rid = services.import_presentmon_bytes(tc_id, csv_bytes, filename="pm_pipe.csv")

                with db.get_connection(db_path) as conn:
                    cap_id = int(
                        conn.execute(
                            "SELECT capture_id FROM lnk_run_capture WHERE test_run_id = ?;", (rid,)
                        ).fetchone()[0]
                    )

                    # 1. Non-SC capture exposes PresentMon pipeline channels ONLY
                    pm_only_chs = discover_available_overlays([cap_id], conn=conn)
                    pm_only_ids = [ch.id for ch in pm_only_chs]
                    self.assertEqual(pm_only_ids, ["pm.gpu_busy", "pm.cpu_busy", "pm.cpu_wait", "pm.gpu_wait"])

                    # Status bar valid latency sample count stays scoped to the 12 sparse PCL frames (not 120!)
                    self.assertEqual(db.get_pm_frame_count(conn, [cap_id], valid_only=True), 12)
                    self.assertEqual(db.get_pm_frame_count(conn, [cap_id], valid_only=False), 120)

                    # 2. Attach Star Citizen telemetry -> auto-discovers SC Main / Render / GPU channels
                    sc_ticks = [
                        {
                            "t_rel_s": float(sec),
                            "sc_main_thread_ms": 9.7,
                            "sc_render_thread_ms": 2.8,  # ~357 FPS ceiling -> tests Y-axis clamping!
                            "sc_gpu_ms": 9.5,
                        }
                        for sec in range(0, 2)
                    ]
                    conn.execute(
                        """
                        INSERT INTO sat_sc_telemetry_meta (
                            capture_id, debug_info_enabled, sample_count,
                            sc_frame_time_ms_avg, sc_main_thread_ms_avg, sc_render_thread_ms_avg, sc_gpu_ms_avg
                        ) VALUES (?, 1, 2, 10.0, 9.7, 2.8, 9.5);
                        """,
                        (cap_id,),
                    )
                    conn.execute(
                        "INSERT INTO sat_sc_telemetry_series (capture_id, encoding, tick_count, series_blob) VALUES (?, 'json_zlib', 2, ?);",
                        (cap_id, sqlite3.Binary(encode_sc_series(sc_ticks))),
                    )

                    both_chs = discover_available_overlays([cap_id], conn=conn)
                    both_ids = [ch.id for ch in both_chs]
                    self.assertEqual(
                        both_ids,
                        [
                            "pm.gpu_busy",
                            "pm.cpu_busy",
                            "pm.cpu_wait",
                            "pm.gpu_wait",
                            "sc.main_thread",
                            "sc.render_thread",
                            "sc.gpu",
                        ],
                    )

                    chs_loaded, traces, sync_rep = load_overlay_traces(
                        [cap_id],
                        ["pm.gpu_busy", "sc.render_thread"],
                        conn=conn,
                        overlay_smooth_window_ms=500.0,
                        sync_mode="raw",
                    )
                    self.assertEqual([c.id for c in chs_loaded], ["pm.gpu_busy", "sc.render_thread"])
                    self.assertEqual(sync_rep.offset_map().get(cap_id), 0.0)
                    # 1 Hz SC Render Thread remains exact & unsmoothed
                    np.testing.assert_allclose(traces["sc.render_thread"][cap_id][1], [2.8, 2.8])

                # 3. Services list_test_runs exposes pooled_bottleneck (GPU-Bound despite 9.7ms Main Thread) + engine threads
                data = services.list_test_runs(tc_id)
                self.assertEqual(data["pooled_bottleneck"].label, "GPU-Bound")
                self.assertIsNotNone(data["pooled_engine_telemetry"])
                self.assertAlmostEqual(data["pooled_engine_telemetry"]["render_thread_ms"], 2.8, places=2)
                self.assertEqual(data["runs"][0]["bottleneck"].label, "GPU-Bound")

                # 4. ECharts Framerate view defaults to Smoothed FPS (raw hidden) & clamps Y-axis against 357 FPS ceiling
                pal = echart_palette(dark=True)
                rwf = [(0, data["runs"][0], data["runs"][0]["framerate_samples"])]
                layout, _ = compute_l2_runs_layout(rwf)
                l2_ov_fps = build_l2_overlay_series(layout, chs_loaded, traces, mode="framerate")
                opt_default = build_case_framerate_timeline_option(
                    rwf,
                    data["aggregate_framerate_stats"],
                    pal,
                    fps_window_ms=1000.0,
                    show_raw_trace=False,
                    overlay_traces=l2_ov_fps,
                )
                series_names = [s["name"] for s in opt_default["series"]]
                self.assertIn("Display FPS (1000 ms)", series_names)
                self.assertIn("Present FPS (1000 ms)", series_names)
                self.assertNotIn("Raw Display FPS", series_names)
                self.assertNotIn("Raw Present FPS", series_names)
                self.assertIn("SC Render Thread Ceiling", series_names)
                # Game is ~100 FPS; 2.8 ms Render Thread ceiling (~357 FPS) MUST NOT crush Y-axis max!
                self.assertLessEqual(float(opt_default["yAxis"]["max"]), 140.0)
                self.assertGreaterEqual(int(opt_default["grid"]["top"]), 54)
                ov_s = next(s for s in opt_default["series"] if s["name"] == "SC Render Thread Ceiling")
                self.assertTrue(ov_s["clip"])

                # With show_raw_trace=True, Raw Display & Raw Present FPS appear underneath with low opacity
                opt_raw = build_case_framerate_timeline_option(
                    rwf,
                    data["aggregate_framerate_stats"],
                    pal,
                    fps_window_ms=1000.0,
                    show_raw_trace=True,
                )
                raw_s = next(s for s in opt_raw["series"] if s["name"] == "Raw Display FPS")
                self.assertLessEqual(float(raw_s["lineStyle"]["opacity"]), 0.25)
                self.assertIn("Raw Present FPS", [s["name"] for s in opt_raw["series"]])

                # L2 Frametime & L3 Framerate/Frametime builders succeed cleanly with overlays
                l2_ov_ft = build_l2_overlay_series(layout, chs_loaded, traces, mode="frametime")
                opt_l2_ft = build_case_frametime_timeline_option(
                    rwf, data["aggregate_framerate_stats"], pal, overlay_traces=l2_ov_ft
                )
                self.assertIn("SC Render Thread", [s["name"] for s in opt_l2_ft["series"]])

                l3_ov_fps = build_l3_overlay_series([cap_id], chs_loaded, traces, mode="framerate")
                opt_l3_fps = build_run_framerate_scatter_option(
                    data["runs"][0]["framerate_samples"],
                    data["runs"][0]["framerate_stats"],
                    pal,
                    frametime_array=data["runs"][0]["frametime_array"],
                    frametime_elapsed_s=data["runs"][0]["frametime_elapsed_s"],
                    overlay_traces=l3_ov_fps,
                )
                self.assertLessEqual(float(opt_l3_fps["yAxis"]["max"]), 140.0)

                l3_ov_ft = build_l3_overlay_series([cap_id], chs_loaded, traces, mode="frametime")
                opt_l3_ft = build_run_frametime_option(
                    data["runs"][0]["framerate_samples"],
                    data["runs"][0]["framerate_stats"],
                    pal,
                    frametime_array=data["runs"][0]["frametime_array"],
                    frametime_elapsed_s=data["runs"][0]["frametime_elapsed_s"],
                    overlay_traces=l3_ov_ft,
                )
                self.assertIn("GPU Busy", [s["name"] for s in opt_l3_ft["series"]])

    def test_overlay_time_sync_modes_auto_default_manual_raw_and_sc_rebase(self) -> None:
        from drivers.sc_telemetry import StarCitizenTelemetryCollector

        # 1. Verify ingest t=0 rebasing on StarCitizenTelemetryCollector strips pre-roll and never leaks _t_mono
        collector = StarCitizenTelemetryCollector()
        with collector._lock:
            collector._recording = True
            collector._t0 = 100.0
            collector._ticks.append({"t_rel_s": 0.1, "_t_mono": 100.1, "sc_gpu_ms": 9.0, "debug_present": True, "menu_open": False})
            collector._ticks.append({"t_rel_s": 0.6, "_t_mono": 100.6, "sc_gpu_ms": 9.2, "debug_present": True, "menu_open": False})
            collector._ticks.append({"t_rel_s": 1.6, "_t_mono": 101.6, "sc_gpu_ms": 9.5, "debug_present": True, "menu_open": False})
        collector.rebase_t0(100.5)
        res = collector.stop()
        self.assertIsNotNone(res)
        # First tick at 100.1 (-0.4 s pre-roll) is dropped; remaining ticks rebase to 0.1 s and 1.1 s
        assert res is not None
        self.assertEqual([t["t_rel_s"] for t in res.series_ticks], [0.1, 1.1])
        self.assertTrue(all("_t_mono" not in t for t in res.series_ticks))

        # 2. Verify sync_mode="auto" / "default" / "manual" / "raw" end-to-end on synthetic lagged 30 s capture
        with tempfile.TemporaryDirectory(prefix="bp_sync_") as td:
            db_path = Path(td) / "sync.db"
            db.init_db(db_path)
            now = "2026-12-24T01:00:00+00:00"
            with db.get_connection(db_path) as conn:
                pid = int(
                    conn.execute(
                        "INSERT INTO project (name, primary_domain, ts_created, ts_last_modified) VALUES ('Sync Test', 'framerate', ?, ?);",
                        (now, now),
                    ).lastrowid
                )
                app_id = int(
                    conn.execute(
                        "INSERT INTO application (title, executable_name) VALUES ('Star Citizen', 'StarCitizen.exe');"
                    ).lastrowid
                )
                disp_id = int(
                    conn.execute(
                        "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                        "VALUES ('OLED', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');"
                    ).lastrowid
                )
                tc_id = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, status) VALUES (?, ?, ?, 240, 'OFF', 1, 'IN-PROGRESS');",
                        (pid, app_id, disp_id),
                    ).lastrowid
                )

            # Build a 25-second varying PresentMon CSV (dt ~ 10 ms)
            header = (
                "Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,PresentFlags,AllowsTearing,"
                "PresentMode,TimeInSeconds,MsBetweenPresents,MsBetweenDisplayChange,MsGPUBusy,MsGPUWait,"
                "MsCPUBusy,MsCPUWait,MsUntilDisplayed,MsPCLatency"
            )
            lines = [header]
            t = 0.0
            while t < 25.0:
                ft = 10.0 + 2.2 * np.sin(0.55 * t) + 1.0 * np.cos(1.25 * t)
                gb = ft * 0.94
                t += ft / 1000.0
                lines.append(
                    f"StarCitizen.exe,4242,0x100,DXGI,0,0,1,Hardware: Independent Flip,{t:.6f},"
                    f"{ft:.3f},{ft:.3f},{gb:.3f},0.200,5.000,4.500,12.0,"
                )
            csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")

            with (
                patch.object(db, "DB_PATH", db_path),
                patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)),
            ):
                services.invalidate_summary_cache()
                rid = services.import_presentmon_bytes(tc_id, csv_bytes, filename="pm_var.csv")
                with db.get_connection(db_path) as conn:
                    cap_id = int(
                        conn.execute(
                            "SELECT capture_id FROM lnk_run_capture WHERE test_run_id = ?;", (rid,)
                        ).fetchone()[0]
                    )
                    # Attach 1 Hz SC ticks lagged by +1.5 s relative to PresentMon
                    sc_ticks = []
                    for sec in range(0, 25):
                        t_sc = float(sec) + 0.1
                        t_true = t_sc - 1.5
                        ft_true = 10.0 + 2.2 * np.sin(0.55 * t_true) + 1.0 * np.cos(1.25 * t_true)
                        sc_ticks.append(
                            {
                                "t_rel_s": round(t_sc, 3),
                                "sc_main_thread_ms": round(float(ft_true * 0.97), 3),
                                "sc_render_thread_ms": 3.0,
                                "sc_gpu_ms": round(float(ft_true * 0.94), 3),
                            }
                        )
                    conn.execute(
                        """
                        INSERT INTO sat_sc_telemetry_meta (
                            capture_id, debug_info_enabled, sample_count,
                            sc_frame_time_ms_avg, sc_main_thread_ms_avg, sc_render_thread_ms_avg, sc_gpu_ms_avg
                        ) VALUES (?, 1, ?, 10.0, 9.7, 3.0, 9.4);
                        """,
                        (cap_id, len(sc_ticks)),
                    )
                    conn.execute(
                        "INSERT INTO sat_sc_telemetry_series (capture_id, encoding, tick_count, series_blob) VALUES (?, 'json_zlib', ?, ?);",
                        (cap_id, len(sc_ticks), sqlite3.Binary(encode_sc_series(sc_ticks))),
                    )

                    # Auto mode recovers -1.5 s within ±0.1 s with high r
                    chs_a, tr_a, rep_a = load_overlay_traces([cap_id], ["sc.gpu"], conn=conn, sync_mode="auto")
                    info_a = rep_a.per_capture[cap_id]
                    self.assertEqual(info_a.source, "auto")
                    self.assertAlmostEqual(info_a.offset_s, -1.5, delta=0.1)
                    self.assertGreaterEqual(info_a.corr or 0.0, 0.90)
                    self.assertIn("Auto-aligned:", rep_a.format_status(multi_run=False))

                    # Raw mode applies exact 0.0 s
                    chs_r, tr_r, rep_r = load_overlay_traces([cap_id], ["sc.gpu"], conn=conn, sync_mode="raw")
                    self.assertEqual(rep_r.per_capture[cap_id].offset_s, 0.0)
                    self.assertEqual(rep_r.per_capture[cap_id].source, "raw")
                    l3_raw = build_l3_overlay_series([cap_id], chs_r, tr_r, mode="frametime", sync_report=rep_r)
                    self.assertAlmostEqual(l3_raw[0]["points"][0][0], 0.1, places=3)

                    # Manual mode applies exact requested shift & trims shifted negative ticks
                    chs_m, tr_m, rep_m = load_overlay_traces(
                        [cap_id], ["sc.gpu"], conn=conn, sync_mode="manual", manual_offset_s=-2.0
                    )
                    self.assertEqual(rep_m.per_capture[cap_id].offset_s, -2.0)
                    self.assertEqual(rep_m.per_capture[cap_id].source, "manual")
                    l3_man = build_l3_overlay_series(
                        [cap_id], chs_m, tr_m, mode="frametime", sync_report=rep_m, run_duration_s=25.0
                    )
                    # Ticks at 0.1 and 1.1 shifted by -2.0 -> -1.9 and -0.9 are dropped; first kept tick is 2.1 - 2.0 = 0.1
                    self.assertAlmostEqual(l3_man[0]["points"][0][0], 0.1, places=3)
                    self.assertEqual(len(l3_man[0]["points"]), len(sc_ticks) - 2)

                    # Default mode uses provider default_time_offset_s
                    _, _, rep_d = load_overlay_traces([cap_id], ["sc.gpu"], conn=conn, sync_mode="default")
                    self.assertEqual(rep_d.per_capture[cap_id].offset_s, SC_DEFAULT_TIME_OFFSET_S)
                    self.assertEqual(rep_d.per_capture[cap_id].source, "default")

                    # Historical fallback: capture with NO sat_pm_frame_series row (only sat_frametime_series)
                    conn.execute("DELETE FROM sat_pm_frame_series WHERE capture_id = ?;", (cap_id,))
                    _, _, rep_hist = load_overlay_traces([cap_id], ["sc.gpu"], conn=conn, sync_mode="auto")
                    info_h = rep_hist.per_capture[cap_id]
                    self.assertEqual(info_h.source, "auto")
                    self.assertEqual(info_h.ref_metric, "frametime")
                    self.assertAlmostEqual(info_h.offset_s, -1.5, delta=0.1)
                    self.assertGreaterEqual(info_h.corr or 0.0, 0.90)


if __name__ == "__main__":
    unittest.main()
