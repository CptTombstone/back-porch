from __future__ import annotations

import io
import unittest

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from stats import (
    analyze_run_shots,
    count_total_latency_outliers,
    detect_total_latency_outliers,
    mad_raw,
    mad_sigma,
)
from ui.chart_renderers import ChartConfig, case_facets, draw_chart, figure_size, get_combined_common_props
from ui.echart_helpers import (
    build_sd_reference_overlays,
    compute_y_bounds,
    echart_category_axis,
    echart_palette,
    echart_tooltip,
    echart_value_axis,
)
from ui.helpers import extract_stage_facet_tokens, get_common_project_props


class RefactorInvariantTests(unittest.TestCase):
    def test_shared_mad_and_outlier_detection_parity(self) -> None:
        base = [24.0, 24.5, 25.0, 24.8, 25.1, 24.6, 24.9, 25.2, 24.7, 25.0]
        vals = base + [48.5]  # clear high outlier
        arr = np.asarray(vals, dtype=float)

        self.assertGreater(mad_raw(arr), 0.0)
        self.assertAlmostEqual(mad_sigma(arr), 1.4826 * mad_raw(arr), places=6)

        info = detect_total_latency_outliers(vals)
        self.assertEqual(info["count"], 1)
        self.assertEqual(count_total_latency_outliers(vals), 1)
        self.assertTrue(bool(info["outlier_mask"][-1]))
        self.assertFalse(bool(np.any(info["outlier_mask"][:-1])))

        # Verify analyze_run_shots matches and ignores sub-ms USB click jitter
        shots = [
            {
                "id": i + 1,
                "sample_row_id": i + 1,
                "sample_index": i + 1,
                "latency_ms": v,
                "click_time_ms": 0.013 + (0.004 if i == 3 else 0.0),
                "processing_latency_ms": 0.0,
                "display_latency_ms": v - 0.013,
                "is_excluded": 0,
            }
            for i, v in enumerate(vals)
        ]
        diag = analyze_run_shots(shots, is_hardware=True)
        self.assertEqual(diag["outlier_shot_ids"], [len(vals)])
        self.assertIn(len(vals), diag["outlier_reasons"])

    def test_stage_facet_tokens_and_chart_studio_facets(self) -> None:
        stage = {
            "technology_name": "LSFG",
            "app_version": "3.3.0",
            "model_version": "3.1",
            "quality_preset": "Performance",
            "extra_params": '{"capture_api": "wgc", "queue_target": 1}',
        }
        toks = extract_stage_facet_tokens(stage)
        self.assertEqual(toks["app_version"], "LS 3.3.0")
        self.assertEqual(toks["model_version"], "LSFG 3.1")
        self.assertEqual(toks["quality_preset"], "Performance")
        self.assertEqual(toks["capture_api"], "WGC")
        self.assertEqual(toks["queue_target"], "QT=1")

        tc = {
            "tested_app": "Cyberpunk 2077",
            "input_stimulus": "CLICK",
            "fg_technology": "LSFG",
            "fg_mode": "FIXED",
            "fg_multiplier": 2.0,
            "fg_app_version": "3.3.0",
            "fg_model_version": "3.1",
            "fg_extra_params": '{"capture_api": "wgc", "queue_target": 1}',
        }
        cf = case_facets(tc)
        self.assertEqual(cf["fg_tech"], "LSFG")
        self.assertEqual(cf["app_version"], "LS 3.3.0")
        self.assertEqual(cf["model_version"], "LSFG 3.1")
        self.assertEqual(cf["factor"], "X2")
        self.assertEqual(cf["capture_api"], "WGC")
        self.assertEqual(cf["queue_target"], "QT=1")

    def test_echart_helpers_dark_and_light(self) -> None:
        for dark in (True, False):
            pal = echart_palette(dark)
            self.assertEqual(pal["is_dark"], dark)
            tip = echart_tooltip(pal, trigger="axis", axis_pointer={"type": "shadow"})
            self.assertEqual(tip["backgroundColor"], pal["bg"])
            ax_v = echart_value_axis(pal, name="Latency (ms)", min_val=0, max_val=50)
            self.assertEqual(ax_v["max"], 50)
            ax_c = echart_category_axis(pal, ["Run 1", "Run 2"], mono=True)
            self.assertEqual(ax_c["data"], ["Run 1", "Run 2"])

            ml, ma, ref_y = build_sd_reference_overlays(
                pal, median=24.0, mean=24.5, stddev=3.0, upper_fence=34.0
            )
            self.assertEqual(len(ml), 4)
            self.assertEqual(len(ma), 1)
            self.assertEqual(len(ref_y), 3)
            ylo, yhi = compute_y_bounds([20.0, 26.0], extra_vals=ref_y)
            self.assertLessEqual(ylo, 20.0)
            self.assertGreaterEqual(yhi, 27.5)

    def test_chart_studio_renderers_all_types_dark_and_light(self) -> None:
        cases = [
            {
                "id": 1,
                "tested_app": "TestGame",
                "display_model": "OLED 240Hz",
                "tested_resolution_w": 2560,
                "tested_resolution_h": 1440,
                "tested_refresh_rate_hz": 240,
                "tested_v_sync_condition": "OFF",
                "tested_vrr_condition": 1,
                "tested_framerate_cap": 120,
                "tested_framerate_cap_provider": "APP",
                "tested_latency_reduction_tech": "Reflex",
                "input_stimulus": "CLICK",
                "fg_technology": None,
                "tech_stack": [],
                "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT", "label": "OSLTT"},
                "stats": {
                    "count": 30,
                    "geomean": 18.4,
                    "mean": 18.6,
                    "median": 18.2,
                    "min": 15.0,
                    "max": 22.0,
                    "stddev": 1.8,
                    "p95": 21.5,
                },
                "stage_stats": {},
                "pipeline_breakdown": {
                    "mode": "PAIRED",
                    "paired_runs": 3,
                    "osltt_shots": 90,
                    "pm_source_label": "PresentMon",
                    "pm_samples": 1200,
                    "hid_ms": 0.4,
                    "e2e_ms": 18.4,
                    "pm_pc_ms": 13.0,
                    "display_raw_ms": 5.0,
                    "os_sampling_ms": 1.2,
                    "game_cpu_ms": 4.0,
                    "render_ms": 5.5,
                    "flip_wait_ms": 2.3,
                },
                "avg_disp_ms": 8.33,
                "avg_present_ms": 8.33,
                "avg_gpu_power_w": 210.0,
            },
            {
                "id": 2,
                "tested_app": "TestGame",
                "display_model": "OLED 240Hz",
                "tested_resolution_w": 2560,
                "tested_resolution_h": 1440,
                "tested_refresh_rate_hz": 240,
                "tested_v_sync_condition": "OFF",
                "tested_vrr_condition": 1,
                "tested_framerate_cap": 120,
                "tested_framerate_cap_provider": "APP",
                "tested_latency_reduction_tech": "Reflex",
                "input_stimulus": "CLICK",
                "fg_technology": "DLSS-FG",
                "fg_mode": "FIXED",
                "fg_multiplier": 2.0,
                "tech_stack": [
                    {
                        "technology_name": "DLSS-FG",
                        "generates_frames": 1,
                        "mode": "FIXED",
                        "multiplier": 2.0,
                    }
                ],
                "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT", "label": "OSLTT"},
                "stats": {
                    "count": 30,
                    "geomean": 27.1,
                    "mean": 27.4,
                    "median": 27.0,
                    "min": 23.0,
                    "max": 32.0,
                    "stddev": 2.4,
                    "p95": 31.0,
                },
                "stage_stats": {},
                "pipeline_breakdown": {
                    "mode": "PAIRED",
                    "paired_runs": 3,
                    "osltt_shots": 90,
                    "pm_source_label": "PresentMon",
                    "pm_samples": 1200,
                    "hid_ms": 0.4,
                    "e2e_ms": 27.1,
                    "pm_pc_ms": 16.5,
                    "display_raw_ms": 10.2,
                    "os_sampling_ms": 1.3,
                    "game_cpu_ms": 4.5,
                    "render_ms": 7.0,
                    "flip_wait_ms": 3.7,
                },
                "avg_disp_ms": 4.17,
                "avg_present_ms": 8.33,
                "avg_gpu_power_w": 245.0,
            },
        ]
        ref_data = {"system_profiles": [], "operating_systems": []}
        common_set, labels = get_common_project_props(cases, ref_data)
        self.assertIn("tested_app", common_set)
        self.assertTrue(any("TestGame" in lbl for lbl in labels))

        comb_set, auto_pills = get_combined_common_props(cases, ref_data)
        for chart_type in ("bars", "vbars", "range", "scaling", "waterfall"):
            for dark in (True, False):
                cfg = ChartConfig(
                    chart_type=chart_type,
                    metric="gpu_power_w" if chart_type == "scaling" else "geomean",
                    title="Refactor Smoke",
                    dark_mode=dark,
                    waterfall_case_id=1,
                )
                w, h = figure_size(chart_type, len(cases), cfg.waterfall_layout)
                fig = Figure(figsize=(w, h), dpi=150)
                FigureCanvasAgg(fig)
                draw_chart(fig, cases, comb_set, auto_pills, cfg)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150)
                png = buf.getvalue()
                self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG for {chart_type} dark={dark}")
                self.assertGreater(len(png), 4000)

    def test_scaling_curves_grouping_and_modes(self) -> None:
        ref_data = {"system_profiles": [], "operating_systems": []}
        cases = []
        base = {
            "id": 10,
            "tested_app": "Cyberpunk 2077",
            "display_model": "OLED 240Hz",
            "tested_resolution_w": 2560,
            "tested_resolution_h": 1440,
            "tested_refresh_rate_hz": 240,
            "tested_v_sync_condition": "OFF",
            "tested_vrr_condition": 1,
            "tested_framerate_cap": 50,
            "tested_framerate_cap_provider": "APP",
            "tested_latency_reduction_tech": None,
            "input_stimulus": "CLICK",
            "fg_technology": None,
            "tech_stack": [],
            "stats": {"count": 30, "geomean": 18.0, "mean": 18.0, "median": 18.0, "stddev": 1.0},
            "stage_stats": {},
            "avg_gpu_load_pct": 50.0,
            "avg_gpu_power_w": 333.0,
        }
        cases.append(base)
        cid = 11
        for m_ver, app_ver, loads in (
            ("3.1", "3.2.2", [(2.0, 57.0), (4.0, 66.5), (6.0, 76.1)]),
            ("4.0", "3.3.0", [(2.0, 58.4), (4.0, 61.2), (6.0, 65.6)]),
        ):
            for mult, load in loads:
                cases.append(
                    {
                        **base,
                        "id": cid,
                        "fg_technology": "LSFG",
                        "fg_mode": "FIXED",
                        "fg_multiplier": mult,
                        "fg_app_version": app_ver,
                        "fg_model_version": m_ver,
                        "fg_extra_params": '{"capture_api": "WGC", "queue_target": 0}',
                        "tech_stack": [
                            {
                                "technology_name": "LSFG",
                                "generates_frames": 1,
                                "mode": "FIXED",
                                "multiplier": mult,
                                "app_version": app_ver,
                                "model_version": m_ver,
                            }
                        ],
                        "avg_gpu_load_pct": load,
                        "avg_gpu_power_w": 340.0 + mult * 8.0,
                    }
                )
                cid += 1

        comb_set, auto_pills = get_combined_common_props(cases, ref_data)
        for base_mode in ("reference", "anchor", "off"):
            for style in ("smooth", "linear"):
                cfg = ChartConfig(
                    chart_type="scaling",
                    metric="gpu_load_pct",
                    title="LSFG 3.1 vs 4.0 GPU Load Scaling",
                    scaling_curve_style=style,
                    scaling_baseline_mode=base_mode,
                    dark_mode=True,
                )
                w, h = figure_size("scaling", len(cases))
                fig = Figure(figsize=(w, h), dpi=150)
                FigureCanvasAgg(fig)
                draw_chart(fig, cases, comb_set, auto_pills, cfg)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150)
                self.assertTrue(buf.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
