from __future__ import annotations

from contextlib import closing
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.figure import Figure

import db
from parsers.presentmon import parse_presentmon_csv
import services
from ui.chart_renderers import (
    ChartConfig,
    METRIC_SPECS,
    TELEMETRY_KEYS,
    build_grouped_subtitle_pills,
    draw_chart,
    extract_metric,
    figure_size,
    format_metric,
)
from ui.workbench import _gpu_clock_tooltip, _telemetry_cells_from_run


class TestGpuClockTelemetry(unittest.TestCase):
    def test_idempotent_gpu_clock_schema_migration_preserves_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "legacy_no_clock.db"
            db.init_db(db_path)

            # Simulate an older DB missing avg_gpu_clock_mhz on sat_pm_hw_telemetry
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute("PRAGMA foreign_keys = OFF;")
                conn.execute("DROP VIEW IF EXISTS vw_run_hw_telemetry_coalesced;")
                conn.execute("DROP VIEW IF EXISTS vw_run_hw_telemetry;")
                conn.execute("DROP TABLE sat_pm_hw_telemetry;")
                conn.execute(
                    """
                    CREATE TABLE sat_pm_hw_telemetry (
                        capture_id        INTEGER PRIMARY KEY,
                        avg_gpu_power_w   REAL,
                        avg_gpu_load_pct  REAL,
                        avg_gpu_temp_c    REAL,
                        avg_vram_used_mb  REAL,
                        avg_cpu_load_pct  REAL,
                        avg_cpu_clock_mhz INTEGER,
                        avg_cpu_power_w   REAL,
                        avg_cpu_temp_c    REAL
                    );
                    """
                )
                conn.execute(
                    "INSERT INTO hub_capture (id, source_system, file_hash, file_name, ingest_method, captured_at) "
                    "VALUES (100, 'PRESENTMON', 'legacy_h', 'legacy.csv', 'FILE_IMPORT', '2026-01-01T00:00:00Z');"
                )
                conn.execute(
                    "INSERT INTO sat_pm_hw_telemetry (capture_id, avg_gpu_power_w, avg_gpu_load_pct, avg_gpu_temp_c, avg_vram_used_mb) "
                    "VALUES (100, 210.5, 88.0, 62.0, 8192.0);"
                )
                conn.commit()

            # First init_db() adds missing column and restores views without losing data
            db.init_db(db_path)
            with db.get_connection(db_path) as conn:
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(sat_pm_hw_telemetry);")}
                self.assertIn("avg_gpu_clock_mhz", cols)
                row = dict(conn.execute("SELECT * FROM sat_pm_hw_telemetry WHERE capture_id = 100;").fetchone())
                self.assertAlmostEqual(row["avg_gpu_power_w"], 210.5)
                self.assertIsNone(row["avg_gpu_clock_mhz"])
                view_cols = {r["name"] for r in conn.execute("PRAGMA table_info(vw_run_hw_telemetry_coalesced);")}
                self.assertIn("avg_gpu_clock_mhz", view_cols)

            # Second pass is a clean no-op
            with db.get_connection(db_path) as conn:
                self.assertFalse(db.ensure_gpu_clock_schema(conn))

    def test_presentmon_parser_filters_zero_warmup_gpu_frequency(self) -> None:
        csv_with_clk = (
            "Application,MsBetweenPresents,MsBetweenDisplayChange,GPUPower,GPUUtilization,GPUTemperature,GPUFrequency\n"
            "game.exe,10.0,10.0,0.0,0.0,0.0,0.0\n"
            "game.exe,10.1,10.1,320.0,95.0,61.0,2800.0\n"
            "game.exe,9.9,9.9,325.0,96.0,62.0,2840.0\n"
        ).encode("utf-8")
        parsed = parse_presentmon_csv(csv_with_clk, "with_clk.csv")
        self.assertEqual(parsed["hw_telemetry"]["avg_gpu_clock_mhz"], 2820)

        csv_no_clk = (
            "Application,MsBetweenPresents,MsBetweenDisplayChange,GPUPower\n"
            "game.exe,10.0,10.0,250.0\n"
        ).encode("utf-8")
        parsed_legacy = parse_presentmon_csv(csv_no_clk, "no_clk.csv")
        self.assertIsNone(parsed_legacy["hw_telemetry"]["avg_gpu_clock_mhz"])

    def test_pooled_gpu_clock_aggregation_and_legacy_null_handling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "gpu_clock_agg.db"
            db.init_db(db_path)

            with db.get_connection(db_path) as conn:
                proj_id = int(
                    conn.execute(
                        "INSERT INTO project (name, target_runs_per_case, min_valid_shots_per_run, ts_created, ts_last_modified) "
                        "VALUES ('ClockProj', 3, 5, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');"
                    ).lastrowid
                )
                app_id = int(
                    conn.execute(
                        "INSERT INTO application (title, executable_name, version) VALUES ('App', 'app.exe', '1.0');"
                    ).lastrowid
                )
                disp_id = int(
                    conn.execute(
                        "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                        "VALUES ('OLED', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');"
                    ).lastrowid
                )
                case_mixed = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, input_stimulus, status) "
                        "VALUES (?, ?, ?, 240, 'OFF', 1, 'CLICK', 'IN-PROGRESS');",
                        (proj_id, app_id, disp_id),
                    ).lastrowid
                )
                case_legacy = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                        "tested_v_sync_condition, tested_vrr_condition, input_stimulus, status) "
                        "VALUES (?, ?, ?, 144, 'OFF', 1, 'CLICK', 'IN-PROGRESS');",
                        (proj_id, app_id, disp_id),
                    ).lastrowid
                )

                # Seed 3 runs on case_mixed: 3120 MHz, 2940 MHz, and NULL (legacy run)
                for idx, (clk, lat_base) in enumerate(((3120, 15.0), (2940, 16.0), (None, 15.5)), start=1):
                    rid = int(
                        conn.execute(
                            "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                            (case_mixed, f"Run {idx}"),
                        ).lastrowid
                    )
                    o_cap = int(
                        conn.execute(
                            "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                            "VALUES ('OSLTT', ?, ?, 'FILE_IMPORT', '2026-01-01T10:00:00Z');",
                            (f"oh_{idx}", f"osltt_{idx}.csv"),
                        ).lastrowid
                    )
                    p_cap = int(
                        conn.execute(
                            "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                            "VALUES ('PRESENTMON', ?, ?, 'FILE_IMPORT', '2026-01-01T10:00:00Z');",
                            (f"ph_{idx}", f"pm_{idx}.csv"),
                        ).lastrowid
                    )
                    conn.execute(
                        "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                        (rid, o_cap),
                    )
                    conn.execute(
                        "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                        (rid, p_cap),
                    )
                    for shot in range(1, 6):
                        conn.execute(
                            "INSERT INTO sat_osltt_latency (capture_id, shot_number, total_system_input_lag_ms, is_excluded) "
                            "VALUES (?, ?, ?, 0);",
                            (o_cap, shot, lat_base + shot * 0.1),
                        )
                    conn.execute(
                        "INSERT INTO sat_pm_hw_telemetry (capture_id, avg_gpu_power_w, avg_gpu_load_pct, avg_gpu_temp_c, avg_gpu_clock_mhz) "
                        "VALUES (?, 350.0, 90.0, 58.0, ?);",
                        (p_cap, clk),
                    )

                # Seed 1 legacy run on case_legacy with NULL clock
                l_rid = int(
                    conn.execute(
                        "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Legacy 1', '2026-01-01T11:00:00Z');",
                        (case_legacy,),
                    ).lastrowid
                )
                l_cap = int(
                    conn.execute(
                        "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                        "VALUES ('PRESENTMON', 'legacy_pm', 'legacy_pm.csv', 'FILE_IMPORT', '2026-01-01T11:00:00Z');"
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T11:00:00Z');",
                    (l_rid, l_cap),
                )
                conn.execute(
                    "INSERT INTO sat_pm_hw_telemetry (capture_id, avg_gpu_power_w, avg_gpu_load_pct, avg_gpu_temp_c, avg_gpu_clock_mhz) "
                    "VALUES (?, 200.0, 75.0, 55.0, NULL);",
                    (l_cap,),
                )

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                cases, _ = services.list_test_cases_with_stats(proj_id)
                by_id = {c["id"]: c for c in cases}
                self.assertAlmostEqual(by_id[case_mixed]["avg_gpu_clock_mhz"], 3030.0, places=2)
                self.assertIsNone(by_id[case_legacy]["avg_gpu_clock_mhz"])

                detail = services.list_test_runs(case_mixed)
                self.assertEqual([r["gpu_clock_mhz"] for r in detail["runs"]], [3120.0, 2940.0, None])
                pooled_hw = detail["pooled_hw_telemetry"]
                self.assertIsNotNone(pooled_hw)
                self.assertAlmostEqual(pooled_hw["avg_gpu_clock_mhz"], 3030.0, places=2)
                self.assertEqual(pooled_hw["gpu_clock_min_mhz"], 2940.0)
                self.assertEqual(pooled_hw["gpu_clock_max_mhz"], 3120.0)
                self.assertEqual(pooled_hw["gpu_clock_run_count"], 2)

                cells = _telemetry_cells_from_run({"hw_telemetry": pooled_hw, "frame_time": None})
                clk_cell = next(c for c in cells if c[0] == "GPU Clock")
                self.assertEqual(clk_cell[1], "3030 MHz")
                self.assertEqual(clk_cell[2], "ll-text-warning")  # 180 MHz spread >= 100 MHz
                self.assertIn("2940–3120 MHz", _gpu_clock_tooltip(pooled_hw) or "")

                legacy_detail = services.list_test_runs(case_legacy)
                self.assertIsNone(legacy_detail["pooled_hw_telemetry"]["avg_gpu_clock_mhz"])
                legacy_cells = _telemetry_cells_from_run({"hw_telemetry": legacy_detail["pooled_hw_telemetry"], "frame_time": None})
                legacy_clk = next(c for c in legacy_cells if c[0] == "GPU Clock")
                self.assertEqual(legacy_clk[1], "—")

                # Verify Chart Studio secondary overlay supports gpu_clock_mhz cleanly
                self.assertIn("gpu_clock_mhz", TELEMETRY_KEYS)
                self.assertIn("gpu_clock_mhz", METRIC_SPECS)
                self.assertAlmostEqual(extract_metric(by_id[case_mixed], "gpu_clock_mhz"), 3030.0, places=2)
                self.assertIsNone(extract_metric(by_id[case_legacy], "gpu_clock_mhz"))
                self.assertEqual(format_metric(3030.0, "gpu_clock_mhz"), "3030 MHz")

                cfg = ChartConfig(
                    chart_type="vbars",
                    metric="geomean",
                    overlay_metric="gpu_clock_mhz",
                    title="Latency + GPU Clock Overlay",
                    dark_mode=True,
                )
                measured_cases = [by_id[case_mixed]]
                c_set, pills = build_grouped_subtitle_pills(measured_cases, {}, cfg)
                fig = Figure(figsize=figure_size("vbars", len(measured_cases)), dpi=120)
                draw_chart(fig, measured_cases, c_set, pills, cfg)
                svg_buf = io.BytesIO()
                fig.savefig(svg_buf, format="svg")
                self.assertIn(b"<svg", svg_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
