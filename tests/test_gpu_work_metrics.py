from __future__ import annotations

from contextlib import closing
import io
import math
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.figure import Figure

from analysis.pareto import PARETO_AXIS_METRICS, extract_case_pareto_metrics, format_pareto_metric
import db
import services
from stats import compute_gpu_work_metrics
from ui.chart_renderers import (
    ChartConfig,
    METRIC_SPECS,
    TELEMETRY_KEYS,
    build_grouped_subtitle_pills,
    draw_chart,
    extract_metric,
    figure_size,
)
from ui.workbench import _telemetry_cells_from_run, _telemetry_tooltips_from_run


class TestGpuWorkMetrics(unittest.TestCase):
    def test_idempotent_system_profile_gpu_ref_migration_and_save(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "legacy_sysprof.db"
            db.init_db(db_path)

            # Simulate an older DB whose system_profile table lacks the 3 GPU reference columns
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute("PRAGMA foreign_keys = OFF;")
                conn.execute("DROP TABLE system_profile;")
                conn.execute(
                    """
                    CREATE TABLE system_profile (
                        id         INTEGER PRIMARY KEY AUTOINCREMENT,
                        cpu        TEXT NOT NULL,
                        gpu        TEXT NOT NULL,
                        gpu_driver TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    "INSERT INTO system_profile (id, cpu, gpu, gpu_driver) "
                    "VALUES (1, 'Ryzen 7 9800X3D', 'RTX 5090', '572.16');"
                )
                conn.commit()

            # First init_db adds the 3 columns cleanly without data loss
            db.init_db(db_path)
            with db.get_connection(db_path) as conn:
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(system_profile);")}
                self.assertTrue({"gpu_ref_clock_mhz", "gpu_idle_power_w", "gpu_tdp_w"}.issubset(cols))
                row = dict(conn.execute("SELECT * FROM system_profile WHERE id = 1;").fetchone())
                self.assertEqual(row["gpu"], "RTX 5090")
                self.assertIsNone(row["gpu_ref_clock_mhz"])
                self.assertIsNone(row["gpu_idle_power_w"])
                self.assertIsNone(row["gpu_tdp_w"])

            # Second pass is an exact no-op
            with db.get_connection(db_path) as conn:
                self.assertFalse(db.ensure_system_profile_gpu_ref_columns(conn))

            # Round-trip save & validation via services.save_system_profile
            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                services.save_system_profile(
                    {
                        "cpu": "Ryzen 7 9800X3D",
                        "gpu": "RTX 5090",
                        "gpu_driver": "572.16",
                        "gpu_ref_clock_mhz": 2950,
                        "gpu_idle_power_w": 40,
                        "gpu_tdp_w": 575,
                    },
                    item_id=1,
                )
                refs = services.get_reference_data()
                sp = next(s for s in refs["system_profiles"] if s["id"] == 1)
                self.assertEqual(sp["gpu_ref_clock_mhz"], 2950.0)
                self.assertEqual(sp["gpu_idle_power_w"], 40.0)
                self.assertEqual(sp["gpu_tdp_w"], 575.0)

                with self.assertRaises(ValueError):
                    services.save_system_profile(
                        {
                            "cpu": "CPU",
                            "gpu": "GPU",
                            "gpu_driver": "1.0",
                            "gpu_idle_power_w": 300,
                            "gpu_tdp_w": 250,
                        }
                    )

    def test_compute_gpu_work_metrics_formulas_and_edge_cases(self) -> None:
        # Low-clock baseline vs high-clock loaded at the SAME 50% reported GPU load
        low = compute_gpu_work_metrics(
            gpu_load_pct=50.0,
            gpu_clock_mhz=714.0,
            gpu_power_w=70.0,
            effective_fps=60.0,
            ref_clock_mhz=2950.0,
            idle_power_w=40.0,
            tdp_w=575.0,
        )
        high = compute_gpu_work_metrics(
            gpu_load_pct=50.0,
            gpu_clock_mhz=2934.0,
            gpu_power_w=250.0,
            effective_fps=240.0,
            ref_clock_mhz=2950.0,
            idle_power_w=40.0,
            tdp_w=575.0,
        )
        self.assertAlmostEqual(low["clock_norm_load_pct"], 50.0 * (714.0 / 2950.0), places=4)
        self.assertAlmostEqual(low["net_power_frac"], (70.0 - 40.0) / (575.0 - 40.0), places=6)
        self.assertAlmostEqual(
            low["gpu_work_index_pct"],
            100.0 * math.sqrt((low["clock_norm_load_pct"] / 100.0) * low["net_power_frac"]),
            places=4,
        )
        self.assertAlmostEqual(low["mj_per_frame"], 70000.0 / 60.0, places=3)
        self.assertLess(low["gpu_work_index_pct"], 10.0)
        self.assertGreater(high["gpu_work_index_pct"], 40.0)
        self.assertLess(low["gpu_work_index_pct"], high["gpu_work_index_pct"])
        self.assertAlmostEqual(high["mj_per_frame"], 250000.0 / 240.0, places=3)

        # Edge 1: gpu_power_w < idle_power_w clamps net_power_frac to 0.0
        below_idle = compute_gpu_work_metrics(
            gpu_load_pct=30.0,
            gpu_clock_mhz=1000.0,
            gpu_power_w=25.0,
            effective_fps=60.0,
            ref_clock_mhz=2950.0,
            idle_power_w=40.0,
            tdp_w=575.0,
        )
        self.assertEqual(below_idle["net_power_frac"], 0.0)
        self.assertEqual(below_idle["gpu_work_index_pct"], 0.0)

        # Edge 2: tdp_w <= idle_power_w or effective_fps == 0 returns None cleanly
        bad_refs = compute_gpu_work_metrics(
            gpu_load_pct=60.0,
            gpu_clock_mhz=2500.0,
            gpu_power_w=200.0,
            effective_fps=0.0,
            ref_clock_mhz=2950.0,
            idle_power_w=300.0,
            tdp_w=250.0,
        )
        self.assertIsNotNone(bad_refs["clock_norm_load_pct"])
        self.assertIsNone(bad_refs["net_power_frac"])
        self.assertIsNone(bad_refs["gpu_work_index_pct"])
        self.assertIsNone(bad_refs["mj_per_frame"])

        # Edge 3: NULL profile refs fall back cleanly to group max clock/power (idle defaults to 0W)
        fb = compute_gpu_work_metrics(
            gpu_load_pct=80.0,
            gpu_clock_mhz=1500.0,
            gpu_power_w=200.0,
            effective_fps=100.0,
            ref_clock_mhz=None,
            idle_power_w=None,
            tdp_w=None,
            fallback_max_clock=3000.0,
            fallback_max_power=400.0,
        )
        self.assertAlmostEqual(fb["clock_norm_load_pct"], 40.0, places=4)
        self.assertAlmostEqual(fb["net_power_frac"], 0.5, places=6)
        self.assertAlmostEqual(fb["gpu_work_index_pct"], 100.0 * math.sqrt(0.4 * 0.5), places=4)
        self.assertAlmostEqual(fb["mj_per_frame"], 2000.0, places=3)
        self.assertTrue(fb["used_clock_fallback"])
        self.assertTrue(fb["used_power_fallback"])

    def test_end_to_end_cached_summaries_workbench_and_chart_studio_overlays_pareto(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "gpu_work_e2e.db"
            db.init_db(db_path)

            with db.get_connection(db_path) as conn:
                proj_id = int(
                    conn.execute(
                        "INSERT INTO project (name, target_runs_per_case, min_valid_shots_per_run, ts_created, ts_last_modified) "
                        "VALUES ('WorkIdx', 3, 5, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');"
                    ).lastrowid
                )
                app_id = int(
                    conn.execute(
                        "INSERT INTO application (title, executable_name, version) VALUES ('Demo', 'demo.exe', '1.0');"
                    ).lastrowid
                )
                disp_id = int(
                    conn.execute(
                        "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                        "VALUES ('OLED', 'OLED', 540, 2560, 1440, 'G-sync-compatible/Freesync');"
                    ).lastrowid
                )
                sp_with_ref = int(
                    conn.execute(
                        "INSERT INTO system_profile (cpu, gpu, gpu_driver, gpu_ref_clock_mhz, gpu_idle_power_w, gpu_tdp_w) "
                        "VALUES ('9800X3D', 'RTX 5090', '572.16', 2950, 40, 575);"
                    ).lastrowid
                )
                sp_no_ref = int(
                    conn.execute(
                        "INSERT INTO system_profile (cpu, gpu, gpu_driver) VALUES ('9800X3D', 'RTX 5090', '572.16');"
                    ).lastrowid
                )

                c_low = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, system_profile_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, input_stimulus, status) "
                        "VALUES (?, ?, ?, ?, 540, 'OFF', 1, 'CLICK', 'COMPLETED');",
                        (proj_id, app_id, sp_with_ref, disp_id),
                    ).lastrowid
                )
                c_high = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, system_profile_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, input_stimulus, status) "
                        "VALUES (?, ?, ?, ?, 240, 'OFF', 1, 'CLICK', 'COMPLETED');",
                        (proj_id, app_id, sp_with_ref, disp_id),
                    ).lastrowid
                )
                c_fb = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, system_profile_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, input_stimulus, status) "
                        "VALUES (?, ?, ?, ?, 144, 'OFF', 1, 'CLICK', 'COMPLETED');",
                        (proj_id, app_id, sp_no_ref, disp_id),
                    ).lastrowid
                )

                specs = (
                    (c_low, "low", 11.4, 16.6667, 50.0, 714, 70.0),
                    (c_high, "high", 21.0, 4.1667, 50.0, 2934, 250.0),
                    (c_fb, "fb", 18.0, 8.3333, 60.0, 2400, 180.0),
                )
                for cid, tag, lat_ms, disp_ms, load_pct, clk_mhz, pwr_w in specs:
                    rid = int(
                        conn.execute(
                            "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                            (cid, f"Run {tag}"),
                        ).lastrowid
                    )
                    oc = int(
                        conn.execute(
                            "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                            "VALUES ('OSLTT', ?, ?, 'FILE_IMPORT', '2026-01-01T10:00:00Z');",
                            (f"o_{tag}", f"o_{tag}.csv"),
                        ).lastrowid
                    )
                    pc = int(
                        conn.execute(
                            "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                            "VALUES ('PRESENTMON', ?, ?, 'FILE_IMPORT', '2026-01-01T10:00:00Z');",
                            (f"p_{tag}", f"p_{tag}.csv"),
                        ).lastrowid
                    )
                    conn.execute(
                        "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                        (rid, oc),
                    )
                    conn.execute(
                        "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                        (rid, pc),
                    )
                    for shot in range(1, 6):
                        conn.execute(
                            "INSERT INTO sat_osltt_latency (capture_id, shot_number, total_system_input_lag_ms, is_excluded) "
                            "VALUES (?, ?, ?, 0);",
                            (oc, shot, lat_ms + shot * 0.1),
                        )
                    conn.execute(
                        "INSERT INTO sat_pm_hw_telemetry (capture_id, avg_gpu_power_w, avg_gpu_load_pct, avg_gpu_temp_c, avg_gpu_clock_mhz) "
                        "VALUES (?, ?, ?, 55.0, ?);",
                        (pc, pwr_w, load_pct, clk_mhz),
                    )
                    conn.execute(
                        "INSERT INTO sat_pm_frametime (capture_id, avg_ms_between_presents, avg_ms_between_display_change, total_frames) "
                        "VALUES (?, ?, ?, 1000);",
                        (pc, disp_ms, disp_ms),
                    )

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                cases, om = services.list_test_cases_with_stats(proj_id)
                by_id = {c["id"]: c for c in cases}

                self.assertLess(by_id[c_low]["gpu_work_index_pct"], by_id[c_high]["gpu_work_index_pct"])
                self.assertIsNotNone(by_id[c_fb]["gpu_work_index_pct"])
                self.assertTrue(by_id[c_fb]["gpu_work_metrics"]["used_clock_fallback"])
                self.assertTrue(by_id[c_fb]["gpu_work_metrics"]["used_power_fallback"])

                # Level 2 pooled telemetry cells + breakdown tooltip
                detail = services.list_test_runs(c_high)
                pooled_obj = {
                    "hw_telemetry": detail["pooled_hw_telemetry"],
                    "frame_time": detail["pooled_frame_time"],
                    "gpu_work_metrics": detail["pooled_gpu_work"],
                }
                cells = dict((lbl, val) for lbl, val, _ in _telemetry_cells_from_run(pooled_obj))
                tips = _telemetry_tooltips_from_run(pooled_obj)
                self.assertIn("%", cells["GPU Work Index"])
                self.assertIn("mJ/frame", cells["Energy / Frame"])
                self.assertIn("Clock-Norm Load:", tips["GPU Work Index"])
                self.assertIn("2950 MHz", tips["GPU Work Index"])
                self.assertIn("40–575W", tips["GPU Work Index"])

                # Chart Studio overlays (Bars & Range) + Pareto Frontier axes
                for key in ("gpu_work_index_pct", "clock_norm_load_pct", "mj_per_frame"):
                    self.assertIn(key, TELEMETRY_KEYS)
                    self.assertIn(key, METRIC_SPECS)
                    self.assertIsNotNone(extract_metric(by_id[c_high], key))

                for pkey in ("gpu_work_index_pct", "mj_per_frame"):
                    self.assertIn(pkey, PARETO_AXIS_METRICS)
                    self.assertEqual(PARETO_AXIS_METRICS[pkey]["direction"], "lower")
                    pm = extract_case_pareto_metrics(by_id[c_high])
                    self.assertIsNotNone(pm[pkey])
                self.assertEqual(format_pareto_metric(42.8, "gpu_work_index_pct"), "42.8%")
                self.assertEqual(format_pareto_metric(290.4, "mj_per_frame"), "290 mJ")

                # Render Range with overlay + Pareto with gpu_work_index_pct & mj_per_frame
                for cfg in (
                    ChartConfig(chart_type="range", overlay_metric="gpu_work_index_pct", title="Range + WorkIdx"),
                    ChartConfig(chart_type="vbars", overlay_metric="mj_per_frame", title="VBars + mJ"),
                    ChartConfig(
                        chart_type="pareto",
                        pareto_x_metric="effective_fps",
                        pareto_y_metric="gpu_work_index_pct",
                        title="Pareto FPS vs WorkIdx",
                    ),
                    ChartConfig(
                        chart_type="pareto",
                        pareto_x_metric="mj_per_frame",
                        pareto_y_metric="latency_geomean_ms",
                        title="Pareto mJ vs Latency",
                    ),
                ):
                    c_set, pills = build_grouped_subtitle_pills(cases, {}, cfg, fallback_omnibus=om)
                    fig = Figure(figsize=figure_size(cfg.chart_type, len(cases)), dpi=120)
                    draw_chart(fig, cases, c_set, pills, cfg)
                    svg_buf = io.BytesIO()
                    fig.savefig(svg_buf, format="svg")
                    self.assertIn(b"<svg", svg_buf.getvalue())

    def test_non_latency_range_plot_axis_and_telemetry_kw_significance(self) -> None:
        from stats import compute_metric_omnibus
        from ui.chart_renderers import compute_auto_y_limits

        # 1. Pure compute_metric_omnibus check
        sig = compute_metric_omnibus([[10.0, 10.5, 11.0, 10.2], [25.0, 26.0, 25.5, 24.8]])
        self.assertTrue(sig["significant"])
        self.assertIsNotNone(sig["p_value"])
        self.assertLess(sig["p_value"], 0.05)
        self.assertEqual(sig["total_runs"], 8)

        nonsig = compute_metric_omnibus([[10.0, 12.0, 14.0], [10.5, 12.1, 13.8]])
        self.assertFalse(nonsig["significant"])
        self.assertGreaterEqual(nonsig["p_value"], 0.05)

        insuff = compute_metric_omnibus([[10.0], [25.0]])
        self.assertIsNone(insuff["p_value"])
        self.assertEqual(insuff["cases_with_multi_runs"], 0)
        self.assertEqual(insuff["total_runs"], 2)

        # 2. End-to-end multi-run SQLite -> services -> Range Plot & KW pill on GPU Work Index (%)
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "range_telemetry.db"
            db.init_db(db_path)
            with db.get_connection(db_path) as conn:
                proj_id = int(
                    conn.execute(
                        "INSERT INTO project (name, target_runs_per_case, min_valid_shots_per_run, ts_created, ts_last_modified) "
                        "VALUES ('RangeTelem', 3, 5, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');"
                    ).lastrowid
                )
                app_id = int(
                    conn.execute(
                        "INSERT INTO application (title, executable_name, version) VALUES ('Demo', 'demo.exe', '1.0');"
                    ).lastrowid
                )
                disp_id = int(
                    conn.execute(
                        "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                        "VALUES ('OLED', 'OLED', 540, 2560, 1440, 'G-sync-compatible/Freesync');"
                    ).lastrowid
                )
                sp_id = int(
                    conn.execute(
                        "INSERT INTO system_profile (cpu, gpu, gpu_driver, gpu_ref_clock_mhz, gpu_idle_power_w, gpu_tdp_w) "
                        "VALUES ('9800X3D', 'RTX 5090', '572.16', 2950, 40, 575);"
                    ).lastrowid
                )
                c1 = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, system_profile_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, input_stimulus, status) "
                        "VALUES (?, ?, ?, ?, 540, 'OFF', 1, 'CLICK', 'COMPLETED');",
                        (proj_id, app_id, sp_id, disp_id),
                    ).lastrowid
                )
                c2 = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, system_profile_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, input_stimulus, status) "
                        "VALUES (?, ?, ?, ?, 240, 'OFF', 1, 'CLICK', 'COMPLETED');",
                        (proj_id, app_id, sp_id, disp_id),
                    ).lastrowid
                )
                # 4 runs per case with distinct GPU workloads
                run_specs = (
                    (c1, [(10.0, 700, 60.0), (11.0, 710, 62.0), (9.5, 695, 59.0), (10.5, 705, 61.0)]),
                    (c2, [(55.0, 2850, 260.0), (58.0, 2880, 272.0), (54.0, 2830, 255.0), (56.5, 2865, 265.0)]),
                )
                cap_idx = 0
                for cid, runs_data in run_specs:
                    for r_i, (load_pct, clk_mhz, pwr_w) in enumerate(runs_data, start=1):
                        cap_idx += 1
                        rid = int(
                            conn.execute(
                                "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                                (cid, f"Run {r_i}"),
                            ).lastrowid
                        )
                        oc = int(
                            conn.execute(
                                "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                                "VALUES ('OSLTT', ?, ?, 'FILE_IMPORT', '2026-01-01T10:00:00Z');",
                                (f"ro_{cap_idx}", f"ro_{cap_idx}.csv"),
                            ).lastrowid
                        )
                        pc = int(
                            conn.execute(
                                "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                                "VALUES ('PRESENTMON', ?, ?, 'FILE_IMPORT', '2026-01-01T10:00:00Z');",
                                (f"rp_{cap_idx}", f"rp_{cap_idx}.csv"),
                            ).lastrowid
                        )
                        conn.execute(
                            "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                            (rid, oc),
                        )
                        conn.execute(
                            "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                            (rid, pc),
                        )
                        for shot in range(1, 6):
                            conn.execute(
                                "INSERT INTO sat_osltt_latency (capture_id, shot_number, total_system_input_lag_ms, is_excluded) "
                                "VALUES (?, ?, ?, 0);",
                                (oc, shot, 15.0 + shot * 0.2),
                            )
                        conn.execute(
                            "INSERT INTO sat_pm_hw_telemetry (capture_id, avg_gpu_power_w, avg_gpu_load_pct, avg_gpu_temp_c, avg_gpu_clock_mhz) "
                            "VALUES (?, ?, ?, 55.0, ?);",
                            (pc, pwr_w, load_pct, clk_mhz),
                        )
                        conn.execute(
                            "INSERT INTO sat_pm_frametime (capture_id, avg_ms_between_presents, avg_ms_between_display_change, total_frames) "
                            "VALUES (?, 8.33, 8.33, 1000);",
                            (pc,),
                        )

            services.invalidate_summary_cache()
            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                cases, om = services.list_test_cases_with_stats(proj_id)
                by_id = {c["id"]: c for c in cases}

                self.assertEqual(len(by_id[c1]["telemetry_run_values"]["gpu_work_index_pct"]), 4)
                self.assertEqual(len(by_id[c2]["telemetry_run_values"]["gpu_work_index_pct"]), 4)
                self.assertGreater(by_id[c2]["telemetry_stats"]["gpu_work_index_pct"]["stddev"], 0.0)

                cfg = ChartConfig(chart_type="range", metric="gpu_work_index_pct", title="WorkIdx Range")
                c_set, pills = build_grouped_subtitle_pills(cases, {}, cfg, fallback_omnibus=om)
                pill_texts = [p[0] if isinstance(p, tuple) else p for p in pills]
                self.assertTrue(
                    any("Source: PresentMon · n = 8 runs" == t for t in pill_texts),
                    f"Expected PresentMon source pill for GPU Work Index, got {pill_texts}",
                )
                self.assertTrue(
                    any("KW (Runs):" in t and "p =" in t for t in pill_texts),
                    f"Expected run-level KW pill for GPU Work Index, got {pill_texts}",
                )

                auto_lims = compute_auto_y_limits(cases, c_set, cfg)
                self.assertIsNotNone(auto_lims)
                self.assertGreater(auto_lims[1], by_id[c2]["telemetry_stats"]["gpu_work_index_pct"]["max"])

                fig = Figure(figsize=figure_size("range", len(cases)), dpi=120)
                draw_chart(fig, cases, c_set, pills, cfg)
                ylabel = fig.axes[0].get_ylabel()
                self.assertIn("GPU Work Index (%)", ylabel)
                self.assertIn("n = 8 runs", ylabel)
                self.assertNotIn("System Latency", ylabel)

                # Non-latency Pareto chart also gets Source + run-level KW pills
                pareto_cfg = ChartConfig(
                    chart_type="pareto",
                    pareto_x_metric="effective_fps",
                    pareto_y_metric="gpu_work_index_pct",
                    title="Pareto Non-Latency",
                )
                _, p_pills = build_grouped_subtitle_pills(cases, {}, pareto_cfg, fallback_omnibus=om)
                p_texts = [p[0] if isinstance(p, tuple) else p for p in p_pills]
                self.assertTrue(
                    any("Source: PresentMon · n = 8 runs" == t for t in p_texts),
                    f"Expected PresentMon source pill for non-latency Pareto, got {p_texts}",
                )
                self.assertTrue(
                    any("KW (Runs):" in t for t in p_texts),
                    f"Expected run-level KW pill for non-latency Pareto, got {p_texts}",
                )

                # CapFrameX and mixed PresentMon + CapFrameX source provenance pills
                from ui.chart_renderers import build_telemetry_omnibus_pills

                cfx_cases = [
                    {
                        **by_id[c1],
                        "telemetry_sources": {"gpu_work_index_pct": ["CAPFRAMEX"]},
                    },
                    {
                        **by_id[c2],
                        "telemetry_sources": {"gpu_work_index_pct": ["CAPFRAMEX"]},
                    },
                ]
                cfx_texts = [
                    p[0] for p in build_telemetry_omnibus_pills(cfx_cases, "gpu_work_index_pct", total_measured=2)
                ]
                self.assertTrue(any("Source: CapFrameX · n = 8 runs" == t for t in cfx_texts), cfx_texts)

                mixed_cases = [by_id[c1], cfx_cases[1]]
                mixed_texts = [
                    p[0] for p in build_telemetry_omnibus_pills(mixed_cases, "gpu_work_index_pct", total_measured=2)
                ]
                self.assertTrue(
                    any("Source: PresentMon + CapFrameX · n = 8 runs" == t for t in mixed_texts), mixed_texts
                )


if __name__ == "__main__":
    unittest.main()
