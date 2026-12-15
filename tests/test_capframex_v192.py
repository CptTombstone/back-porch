from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.figure import Figure

from db import get_connection, init_db
from parsers._common import (
    PRESENT_MODE_MAP,
    aggregate_animation_error_ms,
    filter_finite_floats,
    normalize_present_mode,
)
from parsers.capframex import parse_capframex_json
import services
from ui.chart_renderers import ChartConfig, draw_chart, figure_size
from ui.workbench import _telemetry_cells_from_run


def _cyberpunk_cfx_1924_fixture() -> bytes:
    payload = {
        "Hash": "cfx-1924-cp2077-hash",
        "Info": {
            "AppVersion": "1.9.2.4",
            "ProcessName": "Cyberpunk2077.exe",
            "PresentationMode": "Composed: Flip",  # Should be overridden by CaptureData.PresentMode
        },
        "Runs": [
            {
                "CaptureData": {
                    "MsBetweenPresents": [10.0, 10.2, 9.8, 10.0],
                    "MsBetweenDisplayChange": [10.0, 0.0, 20.0, 10.0],
                    "Dropped": [False, True, False, False],
                    "GpuActive": [8.4, 8.6, "NaN", 8.5],
                    "CpuActive": [4.1, 4.3, 4.2, "NaN"],
                    "MsUntilDisplayed": [12.0, 12.4, 11.6, 12.0],
                    "MsInPresentAPI": [0.15, 0.25, 0.20, "NaN"],
                    # CX 1.9.2 emits all-zero array when unavailable -> must become None
                    "MsUntilRenderComplete": [0.0, 0.0, 0.0, 0.0],
                    "PcLatency": [22.0, 23.0, "NaN", 21.0],
                    "AnimationError": [-0.4, 0.6, "NaN", -0.2],
                    "PresentMode": [8, 8, 8, 3],
                    "FrameType": ["Application", "Application", "NvidiaDLSSFG", "Application"],
                },
                "SensorData2": {
                    "s_cpu_max_load": {"Name": "CPU Max", "Type": "Load", "Values": ["NaN", 62.0, 68.0]},
                    "s_cpu_max_clk": {"Name": "CPU Max", "Type": "Clock", "Values": [5225.0, 5275.0]},
                    "s_cpu_tot_load": {"Name": "CPU Total", "Type": "Load", "Values": [38.0, 42.0]},
                    "s_cpu_pkg_pwr": {"Name": "CPU Package", "Type": "Power", "Values": ["NaN", 84.0, 86.0]},
                    "s_cpu_pkg_tmp": {"Name": "CPU Package", "Type": "Temperature", "Values": ["NaN", 67.0, 69.0]},
                    "s_gpu_load": {"Name": "GPU Core", "Type": "Load", "Values": [97.0, 99.0]},
                    "s_gpu_temp": {"Name": "GPU Core", "Type": "Temperature", "Values": [58.0, 60.0]},
                    "s_gpu_clk": {"Name": "GPU Core", "Type": "Clock", "Values": [2850.0, 2900.0]},
                    "s_gpu_pwr": {"Name": "GPU Power", "Type": "Power", "Values": ["NaN", 510.0, 530.0]},
                    "s_gpu_plim": {"Name": "GPU Power Limit", "Type": "Factor", "Values": [0.0, 1.0]},
                    # All four GPU Memory * sensors (plus Shared/Free/Total) to verify strict selection
                    "s_vram_alloc": {"Name": "GPU Memory Allocated", "Type": "Data", "Values": [24.80, 24.90]},
                    "s_vram_game": {"Name": "GPU Memory Dedicated Game", "Type": "Data", "Values": [18.10, 18.20]},
                    "s_vram_ded": {"Name": "GPU Memory Dedicated", "Type": "Data", "Values": [21.00, 21.20]},
                    "s_vram_used": {"Name": "GPU Memory Used", "Type": "Data", "Values": ["NaN", 20.30, 20.40]},
                    "s_vram_shared": {"Name": "GPU Memory Shared", "Type": "Data", "Values": [1.50, 1.60]},
                    "s_vram_free": {"Name": "GPU Memory Free", "Type": "Data", "Values": [11.50, 11.40]},
                    "s_vram_total": {"Name": "GPU Memory Total", "Type": "Data", "Values": [32.00, 32.00]},
                },
            }
        ],
    }
    return json.dumps(payload).encode("utf-8")


class TestSharedParserCommonHelpers(unittest.TestCase):
    def test_filter_finite_floats_and_present_mode_and_anim_error(self) -> None:
        raw = [1.5, 2, None, "NaN", "na", "", True, False, float("nan"), float("inf"), "-nan(ind)", -3.5, "4.25"]
        self.assertEqual(filter_finite_floats(raw), [1.5, 2.0, -3.5, 4.25])
        self.assertEqual(filter_finite_floats(raw, positive_only=True), [1.5, 2.0, 4.25])
        self.assertEqual(filter_finite_floats([0.0, -1.0, 2.0], non_negative=True), [0.0, 2.0])

        for code, expected in PRESENT_MODE_MAP.items():
            self.assertEqual(normalize_present_mode(code), expected)
            self.assertEqual(normalize_present_mode(str(code)), expected)
        self.assertEqual(normalize_present_mode("Hardware Composed: Independent Flip"), "Hardware Composed: Independent Flip")
        self.assertIsNone(normalize_present_mode("NaN"))
        self.assertIsNone(normalize_present_mode(None))

        # Signed animation error MAE matches PresentMon's avg_abs_animation_error_ms
        self.assertAlmostEqual(aggregate_animation_error_ms([-0.4, 0.6, "NaN", None, -0.2]), 0.4, places=6)
        self.assertIsNone(aggregate_animation_error_ms(["NaN", None]))


class TestCapFrameX192Parser(unittest.TestCase):
    def test_cyberpunk_1924_capture_data_and_sensor_data2_parity(self) -> None:
        parsed = parse_capframex_json(_cyberpunk_cfx_1924_fixture(), "cp2077_1924.json")
        ft = parsed["frametime"]
        hw = parsed["hw_telemetry"]

        # CaptureData parity
        self.assertAlmostEqual(ft["avg_ms_between_presents"], 10.0, places=4)
        # Dropped frame (idx 1, 0.0) excluded -> mean of [10.0, 20.0, 10.0] = 13.3333
        self.assertAlmostEqual(ft["avg_ms_between_display_change"], 40.0 / 3.0, places=4)
        self.assertAlmostEqual(ft["avg_gpu_active_ms"], 8.5, places=4)
        self.assertAlmostEqual(ft["avg_ms_cpu_busy"], 4.2, places=4)
        self.assertAlmostEqual(ft["avg_ms_until_displayed"], 12.0, places=4)
        self.assertAlmostEqual(ft["avg_ms_in_present_api"], 0.2, places=4)
        # All-0.0 MsUntilRenderComplete strictly guarded -> None
        self.assertIsNone(ft["avg_ms_until_render_complete"])
        self.assertAlmostEqual(ft["avg_abs_animation_error_ms"], 0.4, places=4)
        self.assertEqual(ft["present_mode"], "Hardware Composed: Independent Flip")
        self.assertAlmostEqual(ft["generated_frame_pct"], 25.0, places=4)

        # SW PC Latency samples (skipping "NaN" at idx 2)
        self.assertAlmostEqual(ft["avg_pc_latency_ms"], 22.0, places=4)
        self.assertEqual(parsed["pc_latency_samples"], [(0, 22.0), (1, 23.0), (3, 21.0)])
        self.assertEqual(len(parsed["latency_samples"]), 3)
        self.assertEqual(parsed["latency_samples"][0]["until_displayed_ms"], 12.0)
        self.assertIsNone(parsed["latency_samples"][0]["until_render_complete_ms"])

        # SensorData2: Type+Name disambiguation + "NaN" resilience + VRAM preference
        self.assertAlmostEqual(hw["avg_cpu_core_max_load_pct"], 65.0, places=4)
        self.assertEqual(hw["avg_cpu_core_clock_mhz"], 5250)
        self.assertAlmostEqual(hw["avg_cpu_total_load_pct"], 40.0, places=4)
        self.assertAlmostEqual(hw["avg_cpu_power_w"], 85.0, places=4)
        self.assertAlmostEqual(hw["avg_cpu_temp_c"], 68.0, places=4)
        self.assertAlmostEqual(hw["avg_gpu_core_load_pct"], 98.0, places=4)
        self.assertAlmostEqual(hw["avg_gpu_temp_c"], 59.0, places=4)
        self.assertEqual(hw["avg_gpu_core_clock_mhz"], 2875)
        self.assertAlmostEqual(hw["avg_gpu_power_w"], 520.0, places=4)
        self.assertAlmostEqual(hw["avg_gpu_power_limit_pct"], 50.0, places=4)
        # Prefers GPU Memory Used (20.35 GB) over Dedicated (21.10), Allocated (24.85), Dedicated Game (18.15)
        self.assertAlmostEqual(hw["avg_vram_used_gb"], 20.35, places=4)
        self.assertAlmostEqual(hw["avg_vram_used_mb"], 20.35 * 1024.0, places=4)

    def test_vram_fallback_mb_conversion_and_exclusions(self) -> None:
        base = {
            "Runs": [
                {
                    "CaptureData": {"MsBetweenPresents": [10.0, 10.0], "MsUntilRenderComplete": [5.2, 5.8]},
                    "SensorData2": {
                        "alloc": {"Name": "GPU Memory Allocated", "Type": "Data", "Values": [24.0]},
                        "game": {"Name": "GPU Memory Dedicated Game", "Type": "Data", "Values": [18.0]},
                        "ded": {"Name": "GPU Memory Dedicated", "Type": "Data", "Values": [16384.0]},  # MB > 256 -> GB
                    },
                }
            ]
        }
        parsed = parse_capframex_json(json.dumps(base).encode("utf-8"), "ded_mb.json")
        # Positive MsUntilRenderComplete populates cleanly
        self.assertAlmostEqual(parsed["frametime"]["avg_ms_until_render_complete"], 5.5, places=4)
        # Fallback to Dedicated + MB -> GB conversion (16384 MB -> 16.0 GB)
        self.assertAlmostEqual(parsed["hw_telemetry"]["avg_vram_used_gb"], 16.0, places=4)
        self.assertAlmostEqual(parsed["hw_telemetry"]["avg_vram_used_mb"], 16384.0, places=4)

        # Only excluded VRAM sensors present -> None
        excl_only = {
            "Runs": [
                {
                    "CaptureData": {"MsBetweenPresents": [10.0, 10.0]},
                    "SensorData2": {
                        "alloc": {"Name": "GPU Memory Allocated", "Type": "Data", "Values": [24.0]},
                        "game": {"Name": "GPU Memory Dedicated Game", "Type": "Data", "Values": [18.0]},
                        "shared": {"Name": "GPU Memory Shared", "Type": "Data", "Values": [2.0]},
                        "free": {"Name": "GPU Memory Free", "Type": "Data", "Values": [8.0]},
                        "total": {"Name": "GPU Memory Total", "Type": "Data", "Values": [32.0]},
                    },
                }
            ]
        }
        parsed_excl = parse_capframex_json(json.dumps(excl_only).encode("utf-8"), "excl.json")
        self.assertIsNone(parsed_excl["hw_telemetry"]["avg_vram_used_gb"])
        self.assertIsNone(parsed_excl["hw_telemetry"]["avg_vram_used_mb"])

    def test_lossless_scaling_and_legacy_fixture_graceful_none_fallbacks(self) -> None:
        lsfg_payload = {
            "Info": {
                "ProcessName": "LosslessScaling.exe",
                "PresentationMode": "Hardware: Independent Flip",
            },
            "Runs": [
                {
                    "CaptureData": {
                        "MsBetweenPresents": [5.0, 5.1, 4.9],
                        "MsBetweenDisplayChange": [5.0, 5.1, 4.9],
                        "PcLatency": ["NaN", "NaN", 0.0, -1.0],
                        "AnimationError": ["NaN", None],
                        "PresentMode": [],
                    },
                    "SensorData2": {
                        "gpu_load": {"Name": "GPU Core", "Type": "Load", "Values": ["NaN"]},
                    },
                }
            ],
        }
        parsed = parse_capframex_json(json.dumps(lsfg_payload).encode("utf-8"), "lsfg_legacy.json")
        ft = parsed["frametime"]
        self.assertIsNone(ft["avg_pc_latency_ms"])
        self.assertEqual(parsed["pc_latency_samples"], [])
        self.assertEqual(parsed["latency_samples"], [])
        self.assertIsNone(ft["avg_abs_animation_error_ms"])
        self.assertIsNone(ft["avg_ms_until_render_complete"])
        self.assertIsNone(ft["generated_frame_pct"])
        # Empty PresentMode array falls back cleanly to Info.PresentationMode
        self.assertEqual(ft["present_mode"], "Hardware: Independent Flip")
        self.assertIsNone(parsed["hw_telemetry"]["avg_gpu_core_load_pct"])

    def test_end_to_end_osltt_plus_cfx1924_db_workbench_and_waterfall(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_test_cfx192_") as tmp_dir:
            db_path = Path(tmp_dir) / "cfx192.db"
            init_db(db_path)
            now = "2026-12-15T19:45:00+00:00"
            with get_connection(db_path) as conn:
                pid = int(
                    conn.execute(
                        "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('CFX Parity', ?, ?);",
                        (now, now),
                    ).lastrowid
                )
                app_id = int(conn.execute("INSERT INTO application (title) VALUES ('Cyberpunk 2077');").lastrowid)
                os_id = int(conn.execute("INSERT INTO operating_system (type, version) VALUES ('Windows', '11');").lastrowid)
                sys_id = int(
                    conn.execute(
                        "INSERT INTO system_profile (cpu, gpu, gpu_driver) VALUES ('9800X3D', 'RTX 5090', '572.16');"
                    ).lastrowid
                )
                disp_id = int(
                    conn.execute(
                        """
                        INSERT INTO display (
                            model, display_panel_type, max_refresh_rate,
                            max_resolution_w, max_resolution_h, vrr_type
                        ) VALUES ('LG OLED', 'OLED', 165, 5120, 2160, 'G-sync-compatible/Freesync');
                        """
                    ).lastrowid
                )
                tc_id = int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            project_id, application_id, operating_system_id, system_profile_id, display_id,
                            tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                        ) VALUES (?, ?, ?, ?, ?, 165, 'OFF', 1, 'COMPLETED');
                        """,
                        (pid, app_id, os_id, sys_id, disp_id),
                    ).lastrowid
                )
                run_id = int(
                    conn.execute(
                        "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Run 1', ?);",
                        (tc_id, now),
                    ).lastrowid
                )
                cap_id = int(
                    conn.execute(
                        """
                        INSERT INTO hub_capture (source_system, file_name, file_hash, captured_at)
                        VALUES ('OSLTT', 'run1.csv', 'osltt-hash-1', ?);
                        """,
                        (now,),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (run_id, cap_id, now),
                )
                for idx, ms in enumerate((29.8, 30.0, 30.2, 30.0, 30.0), start=1):
                    conn.execute(
                        """
                        INSERT INTO sat_osltt_latency (
                            capture_id, shot_number, click_time_ms, processing_latency_ms,
                            display_latency_ms, total_system_input_lag_ms, is_excluded
                        ) VALUES (?, ?, 0.5, 0.0, ?, ?, 0);
                        """,
                        (cap_id, idx, ms - 0.5, ms),
                    )

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
                services.import_capframex_bytes(run_id, _cyberpunk_cfx_1924_fixture(), "cp2077_1924.json")
                run_bundle = services.list_test_runs(tc_id)
                cases, _ = services.list_test_cases_with_stats(pid)

            # HW vs SW strictly preserved: primary metric remains OSLTT_TOTAL (~30 ms, NOT mixed with 22 ms CFX)
            self.assertEqual(run_bundle["case_primary_metric"], "OSLTT_TOTAL")
            self.assertEqual(run_bundle["aggregate_stats"]["count"], 5)
            self.assertAlmostEqual(run_bundle["aggregate_stats"]["median"], 30.0, places=3)

            r = run_bundle["runs"][0]
            self.assertEqual(r["pc_latency_source"], "CapFrameX PC Latency (SW)")
            self.assertAlmostEqual(r["pc_latency_stats"]["median"], 22.0, places=3)
            self.assertAlmostEqual(r["peripheral_display_overhead_ms"], 8.0, places=3)

            # Workbench telemetry cells populate VRAM, Until Displayed, Anim Error, and Present Mode from CFX 1.9.2
            cells = {lbl: val for lbl, val, _ in _telemetry_cells_from_run(r)}
            self.assertEqual(cells["VRAM Used"], "20.35 GB")
            self.assertEqual(cells["Until Displayed"], "12.00 ms")
            self.assertEqual(cells["Anim Error"], "0.400 ms")
            self.assertEqual(cells["Present Mode"], "Hardware Composed: Independent Flip")

            # Pipeline breakdown & Waterfall render cleanly with CapFrameX source labels
            bd = cases[0]["pipeline_breakdown"]
            self.assertIsNotNone(bd)
            self.assertEqual(bd["mode"], "PAIRED")
            self.assertEqual(bd["pm_source_system"], "CAPFRAMEX")
            self.assertEqual(bd["pm_source_label"], "CapFrameX PC Latency (SW)")
            self.assertIsNone(bd["render_ms"])
            # Same-frame decomposition across valid PcLatency frames (indices 0, 1, 3 -> [12.0, 12.4, 12.0])
            expected_ud = (12.0 + 12.4 + 12.0) / 3.0
            self.assertAlmostEqual(bd["flip_wait_ms"], expected_ud, places=3)
            self.assertAlmostEqual(bd["os_game_cpu_ms"], 22.0 - expected_ud, places=3)

            for layout, expected_tok in (("stepped", "CapFrameX"), ("stacked", "CFX")):
                cfg = ChartConfig(
                    chart_type="waterfall",
                    waterfall_layout=layout,
                    waterfall_case_id=tc_id,
                    title=f"CFX Waterfall ({layout})",
                    dark_mode=True,
                )
                fig = Figure(figsize=figure_size("waterfall", len(cases), layout), dpi=100)
                draw_chart(fig, cases, set(), [], cfg)
                legend_txt = " ".join(
                    t.get_text()
                    for ax in fig.axes
                    for leg in ([ax.get_legend()] if ax.get_legend() else [])
                    for t in leg.get_texts()
                )
                all_text = " ".join(
                    [
                        legend_txt,
                        *(t.get_text() for ax in fig.axes for t in [*ax.texts, *ax.get_yticklabels(), ax.xaxis.label]),
                    ]
                )
                self.assertIn(expected_tok, all_text)


if __name__ == "__main__":
    unittest.main()
