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
from ui.chart_renderers import (
    ChartConfig,
    PILL_GROUPS,
    build_grouped_subtitle_pills,
    case_facets,
    case_label_lines,
    compute_auto_y_limits,
    draw_chart,
    figure_size,
    get_combined_common_props,
    get_common_fg_props,
    resolve_vendor_colors,
)
from ui.echart_helpers import (
    build_sd_reference_overlays,
    compute_y_bounds,
    echart_category_axis,
    echart_palette,
    echart_tooltip,
    echart_value_axis,
)
from ui.helpers import VENDOR_COLORS, bar_color_for_case, extract_stage_facet_tokens, get_common_project_props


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
        auto_lims = compute_auto_y_limits(
            cases,
            comb_set,
            ChartConfig(chart_type="scaling", metric="gpu_load_pct"),
        )
        self.assertIsNotNone(auto_lims)
        assert auto_lims is not None
        self.assertLess(auto_lims[0], 50.0)
        self.assertGreater(auto_lims[1], 76.1)

        for base_mode in ("reference", "anchor", "off"):
            for style in ("smooth", "linear"):
                cfg = ChartConfig(
                    chart_type="scaling",
                    metric="gpu_load_pct",
                    title="LSFG 3.1 vs 4.0 GPU Load Scaling",
                    scaling_curve_style=style,
                    scaling_baseline_mode=base_mode,
                    y_min=0.0 if base_mode == "off" else None,
                    y_max=100.0 if base_mode == "off" else None,
                    dark_mode=True,
                )
                w, h = figure_size("scaling", len(cases))
                fig = Figure(figsize=(w, h), dpi=150)
                FigureCanvasAgg(fig)
                draw_chart(fig, cases, comb_set, auto_pills, cfg)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150)
                self.assertTrue(buf.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_scaling_ci_bands_latency_telemetry_and_fallbacks(self) -> None:
        from stats import compute_series_ci95
        from ui.chart_renderers import active_metric_ci95, build_telemetry_omnibus_pills

        self.assertIsNone(compute_series_ci95([50.0]))
        ci_runs = compute_series_ci95([50.0, 52.0, 48.0, 51.0, 49.0])
        self.assertIsNotNone(ci_runs)
        assert ci_runs is not None
        self.assertGreater(ci_runs, 0.5)

        ref_data = {"system_profiles": [], "operating_systems": []}
        base = {
            "id": 100,
            "tested_app": "Cyberpunk 2077",
            "display_model": "OLED 240Hz",
            "tested_resolution_w": 2560,
            "tested_resolution_h": 1440,
            "tested_refresh_rate_hz": 240,
            "tested_v_sync_condition": "OFF",
            "tested_vrr_condition": 1,
            "tested_framerate_cap": 0,
            "tested_latency_reduction_tech": "Reflex",
            "input_stimulus": "MOVE",
            "fg_technology": None,
            "tech_stack": [{"technology_name": "Reflex", "generates_frames": 0}],
            "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT"},
            "stats": {
                "count": 120,
                "geomean": 32.2,
                "mean": 32.3,
                "median": 32.1,
                "stddev": 1.0,
                "ci_95_moe_ms": 0.35,
                "geomean_ci_low": 31.85,
                "geomean_ci_high": 32.55,
            },
            "stage_stats": {},
            "avg_gpu_load_pct": 52.0,
            "avg_gpu_power_w": 310.0,
            "avg_gpu_busy_pct": 50.0,
            "gpu_work_index_pct": 54.0,
            "telemetry_run_values": {
                "gpu_load_pct": [51.5, 52.4, 51.8, 52.3],
                "gpu_power_w": [306.0, 314.0, 309.0, 311.0],
                "gpu_busy_pct": [49.4, 50.6, 49.8, 50.2],
                "gpu_work_index_pct": [53.2, 54.8, 53.7, 54.3],
            },
            "telemetry_sources": {
                "gpu_load_pct": ["PRESENTMON"],
                "gpu_power_w": ["PRESENTMON"],
                "gpu_busy_pct": ["PRESENTMON"],
                "gpu_work_index_pct": ["PRESENTMON"],
            },
        }
        self.assertTrue(ChartConfig().scaling_bands_show_center)
        self.assertAlmostEqual(ChartConfig().scaling_bands_opacity, 0.05)
        self.assertEqual(ChartConfig().scaling_color_style, "vendor")

        cases = [base]
        cid = 101
        for m_ver, pts in (
            (
                "B",
                [
                    (2.0, 33.1, 0.25, 58.0, [57.6, 58.4, 57.9, 58.1]),
                    (4.0, 35.0, 0.35, 71.0, [70.4, 71.6, 70.9, 71.1]),
                    (5.0, 36.1, 0.42, 77.5, [76.8, 78.2, 77.2, 77.8]),
                    (6.0, 37.4, 0.40, 84.0, [83.4, 84.6, 83.9, 84.1]),
                ],
            ),
            (
                "C",
                [
                    (2.0, 34.2, 0.45, 49.0, [47.2, 50.8, 48.5, 49.5]),
                    (4.0, 34.4, 0.85, 56.5, [53.2, 59.8, 55.0, 58.0]),
                    # Intentionally skips 5.0x to verify bridged dashed gap rendering
                    (6.0, 33.7, 1.25, 59.0, [54.0, 64.0, 56.5, 61.5]),
                ],
            ),
        ):
            for mult, lat, moe, load, load_runs in pts:
                cases.append(
                    {
                        **base,
                        "id": cid,
                        "fg_technology": "DLSS-FG",
                        "fg_mode": "FIXED",
                        "fg_multiplier": mult,
                        "fg_app_version": "310.9.16.0",
                        "fg_model_version": m_ver,
                        "tech_stack": [
                            {"technology_name": "Reflex", "generates_frames": 0},
                            {
                                "technology_name": "DLSS-FG",
                                "vendor": "NVIDIA",
                                "generates_frames": 1,
                                "mode": "FIXED",
                                "multiplier": mult,
                                "app_version": "310.9.16.0",
                                "model_version": m_ver,
                            },
                        ],
                        "stats": {
                            "count": 120,
                            "geomean": lat,
                            "mean": lat,
                            "median": lat,
                            "stddev": moe * 2.5,
                            "ci_95_moe_ms": moe,
                            "geomean_ci_low": lat - moe,
                            "geomean_ci_high": lat + moe,
                        },
                        "avg_gpu_load_pct": load,
                        "avg_gpu_power_w": 320.0 + mult * 10.0,
                        "avg_gpu_busy_pct": load - 2.0,
                        "gpu_work_index_pct": load + 2.0,
                        "telemetry_run_values": {
                            "gpu_load_pct": load_runs,
                            "gpu_power_w": [320.0 + mult * 10.0],  # single-run fallback test
                            "gpu_busy_pct": [v - 2.0 for v in load_runs],
                            "gpu_work_index_pct": [v + 2.0 for v in load_runs],
                        },
                        "telemetry_sources": {
                            "gpu_load_pct": ["PRESENTMON"],
                            "gpu_power_w": ["PRESENTMON"],
                            "gpu_busy_pct": ["PRESENTMON"],
                            "gpu_work_index_pct": ["PRESENTMON"],
                        },
                    }
                )
                cid += 1

        # Telemetry CI helper resolves run-level CI and returns None for single-run metrics
        self.assertIsNotNone(active_metric_ci95(cases[1], "gpu_load_pct"))
        self.assertIsNone(active_metric_ci95(cases[1], "gpu_power_w"))
        self.assertIsNotNone(active_metric_ci95(cases[1], "geomean"))

        # Telemetry omnibus pills include 95% CI MoE range pill
        tel_pills = [p[0] for p in build_telemetry_omnibus_pills(cases, "gpu_load_pct", total_measured=len(cases))]
        self.assertTrue(any(t.startswith("95% CI MoE: ±") and t.endswith("%") for t in tel_pills), tel_pills)

        # Vendor colors + procedural shift + distinct palette + custom series colors
        from ui.chart_renderers import list_scaling_series
        from ui.colors import VENDOR_COLORS

        comb_set, auto_pills = get_combined_common_props(cases, ref_data)
        s_vendor_off = list_scaling_series(
            cases, comb_set, ChartConfig(chart_type="scaling_bands", scaling_color_style="vendor", vendor_color_shift=False)
        )
        self.assertEqual(len(s_vendor_off), 2)
        self.assertEqual(s_vendor_off[0][2], VENDOR_COLORS["NVIDIA"])
        self.assertEqual(s_vendor_off[1][2], VENDOR_COLORS["NVIDIA"])

        for mode in ("hue", "saturation", "luminosity"):
            s_shifted = list_scaling_series(
                cases,
                comb_set,
                ChartConfig(
                    chart_type="scaling_bands",
                    scaling_color_style="vendor",
                    vendor_color_shift=True,
                    vendor_shift_mode=mode,
                    vendor_shift_magnitude=0.5,
                ),
            )
            self.assertNotEqual(
                s_shifted[0][2],
                s_shifted[1][2],
                f"Expected distinct procedurally shifted series colors for mode={mode}",
            )

        s_palette = list_scaling_series(
            cases, comb_set, ChartConfig(chart_type="scaling_bands", scaling_color_style="palette")
        )
        self.assertNotEqual(s_palette[0][2], s_palette[1][2])

        first_key = s_vendor_off[0][0]
        s_custom = list_scaling_series(
            cases,
            comb_set,
            ChartConfig(
                chart_type="scaling_bands",
                scaling_color_style="custom",
                custom_series_colors={first_key: "#FF3399"},
            ),
        )
        self.assertEqual(s_custom[0][2], "#FF3399")
        self.assertEqual(s_custom[1][2], VENDOR_COLORS["NVIDIA"])

        # Auto Y-limits for scaling_bands expand beyond point-only scaling curves to enclose CI bounds
        lims_curves = compute_auto_y_limits(cases, comb_set, ChartConfig(chart_type="scaling", metric="geomean"))
        lims_bands = compute_auto_y_limits(cases, comb_set, ChartConfig(chart_type="scaling_bands", metric="geomean"))
        self.assertIsNotNone(lims_curves)
        self.assertIsNotNone(lims_bands)
        assert lims_curves is not None and lims_bands is not None
        self.assertLess(lims_bands[0], lims_curves[0])
        self.assertGreater(lims_bands[1], lims_curves[1])

        # Render latency, multi-run telemetry, and single-run fallback telemetry across modes/themes (PNG + SVG)
        for metric, base_mode, style, dark, show_center, show_ci_txt, band_op in (
            ("geomean", "reference", "smooth", True, True, True, 0.05),
            ("gpu_load_pct", "anchor", "smooth", True, True, True, 0.12),
            ("gpu_busy_pct", "off", "linear", False, False, True, 0.0),
            ("gpu_work_index_pct", "reference", "smooth", True, True, False, 0.08),
            ("gpu_power_w", "reference", "smooth", True, True, False, 0.15),
        ):
            cfg = ChartConfig(
                chart_type="scaling_bands",
                metric=metric,
                title=f"Scaling CI Bands ({metric})",
                scaling_baseline_mode=base_mode,
                scaling_curve_style=style,
                scaling_bands_show_center=show_center,
                scaling_bands_show_ci_text=show_ci_txt,
                scaling_bands_opacity=band_op,
                dark_mode=dark,
            )
            c_set, pills = build_grouped_subtitle_pills(cases, ref_data, cfg, total_measured=len(cases))
            w, h = figure_size("scaling_bands", len(cases))
            fig = Figure(figsize=(w, h), dpi=150)
            FigureCanvasAgg(fig)
            draw_chart(fig, cases, c_set, pills, cfg)
            ax = fig.axes[0]
            leg = ax.get_legend()
            self.assertIsNotNone(leg)
            assert leg is not None
            leg_texts = [t.get_text() for t in leg.get_texts()]
            self.assertIn("Estimate ± 95% CI", leg_texts)
            if show_center:
                self.assertIn("Bridged gap (unmeasured tick)", leg_texts)
            if base_mode == "reference":
                ax_texts = [t.get_text() for t in ax.texts]
                self.assertTrue(
                    any("Baseline (1×):" in txt and "±" in txt for txt in ax_texts),
                    f"Expected baseline CI text for {metric}, got {ax_texts}",
                )
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150)
            self.assertTrue(buf.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(buf.getvalue()), 4000)
            svg_buf = io.StringIO()
            fig.savefig(svg_buf, format="svg")
            self.assertIn("<svg", svg_buf.getvalue())
            self.assertGreater(len(svg_buf.getvalue()), 4000)

    def test_per_tech_version_pills_and_multistage_rows(self) -> None:
        cases = [
            {
                "id": 79,
                "fg_technology": "Reflex 2 Frame Warp (Mod)",
                "fg_app_version": "310.7.0.0",
                "fg_model_version": None,
                "tech_stack": [
                    {"technology_name": "Reflex", "generates_frames": 0},
                    {"technology_name": "Reflex 2 Frame Warp (Mod)", "generates_frames": 1, "app_version": "310.7.0.0"},
                ],
            },
            {
                "id": 80,
                "fg_technology": "DLSS-FG",
                "fg_app_version": None,
                "fg_model_version": "310.9.16.0",
                "tech_stack": [
                    {"technology_name": "Reflex", "generates_frames": 0},
                    {"technology_name": "DLSS-FG", "generates_frames": 1, "model_version": "310.9.16.0"},
                ],
            },
            {
                "id": 81,
                "fg_technology": "Reflex 2 Frame Warp (Mod)",
                "fg_app_version": "310.7.0.0",
                "fg_model_version": None,
                "tech_stack": [
                    {"technology_name": "Reflex", "generates_frames": 0},
                    {"technology_name": "DLSS-FG", "generates_frames": 1, "model_version": "310.9.16.0"},
                    {"technology_name": "Reflex 2 Frame Warp (Mod)", "generates_frames": 1, "app_version": "310.7.0.0"},
                ],
            },
        ]
        c_set, pills = get_common_fg_props(cases)
        self.assertIn("Reflex 2: 310.7.0.0", pills)
        self.assertIn("DLSS-FG: 310.9.16.0", pills)
        self.assertFalse(any(p.startswith("App Ver:") for p in pills))

        # When both versions are hoisted, multi-stage row label does not repeat them
        lbl_81 = case_label_lines(cases[2], c_set | {"tested_app", "input_stimulus", "cap", "lat_tech"})
        self.assertNotIn("310.7.0.0", " ".join(lbl_81))
        self.assertNotIn("310.9.16.0", " ".join(lbl_81))

        # Single-tech subset (only Reflex 2) still says 'Reflex 2: 310.7.0.0'
        _, r2_pills = get_common_fg_props([cases[0]])
        self.assertEqual(r2_pills, ["Reflex 2: 310.7.0.0"])

        # Shared single-letter DLSS-FG preset ('C') pools into the Tech pill as '(Preset C)'
        cases_preset_same = [
            {
                "id": 80,
                "fg_technology": "DLSS-FG",
                "fg_model_version": "310.9.16.0",
                "fg_quality_preset": "C",
                "tech_stack": [
                    {"technology_name": "DLSS-FG", "generates_frames": 1, "model_version": "310.9.16.0", "quality_preset": "C"},
                ],
            },
            {
                "id": 81,
                "fg_technology": "Reflex 2 Frame Warp (Mod)",
                "fg_app_version": "310.7.0.0",
                "tech_stack": [
                    {"technology_name": "DLSS-FG", "generates_frames": 1, "model_version": "310.9.16.0", "quality_preset": "C"},
                    {"technology_name": "Reflex 2 Frame Warp (Mod)", "generates_frames": 1, "app_version": "310.7.0.0"},
                ],
            },
        ]
        ps_set, ps_pills = get_common_fg_props(cases_preset_same)
        self.assertIn("DLSS-FG: 310.9.16.0 (Preset C)", ps_pills)
        lbl_80 = case_label_lines(cases_preset_same[0], ps_set | {"tested_app", "input_stimulus", "cap", "lat_tech"})
        self.assertNotIn("C", lbl_80)
        self.assertNotIn("Preset C", lbl_80)

        # Varying single-letter presets render as 'Preset C' / 'Preset D' on individual labels
        cases_preset_diff = [
            cases_preset_same[0],
            {
                "id": 83,
                "fg_technology": "DLSS-FG",
                "fg_model_version": "310.9.16.0",
                "fg_quality_preset": "D",
                "tech_stack": [
                    {"technology_name": "DLSS-FG", "generates_frames": 1, "model_version": "310.9.16.0", "quality_preset": "D"},
                ],
            },
        ]
        pd_set, pd_pills = get_common_fg_props(cases_preset_diff)
        self.assertFalse(any("Preset" in p for p in pd_pills))
        self.assertIn("Preset C", case_label_lines(cases_preset_diff[0], pd_set | {"tested_app", "input_stimulus", "cap", "lat_tech"}))
        self.assertIn("Preset D", case_label_lines(cases_preset_diff[1], pd_set | {"tested_app", "input_stimulus", "cap", "lat_tech"}))

    def test_stepped_waterfall_order_warp_arrow_and_json_pill_filter(self) -> None:
        ref_data = {"system_profiles": [], "operating_systems": []}
        warp_case = {
            "id": 79,
            "tested_app": "Cyberpunk 2077",
            "display_model": "OLED 165Hz",
            "tested_resolution_w": 5120,
            "tested_resolution_h": 2160,
            "tested_refresh_rate_hz": 165,
            "tested_v_sync_condition": "TRIPLE_BUFFER",
            "tested_v_sync_provider": "DRIVER",
            "tested_vrr_condition": 1,
            "tested_framerate_cap": 158,
            "tested_framerate_cap_provider": "DRIVER",
            "tested_latency_reduction_tech": "Reflex",
            "input_stimulus": "MOUSE_MOVE",
            "input_action": "(L) Small Move",
            "app_settings_json": '{"data": [{"group_name": "/controls/fpp"}], "upscaler": "DLSS"}',
            "fg_technology": "Reflex 2 Frame Warp (Mod)",
            "fg_app_version": "310.7.0.0",
            "tech_stack": [
                {
                    "technology_name": "Reflex 2 Frame Warp (Mod)",
                    "mechanism": "REPROJECTION_WARP",
                    "generates_frames": 1,
                    "app_version": "310.7.0.0",
                }
            ],
            "stats": {"count": 89, "geomean": 24.5, "mean": 24.56, "median": 24.4, "stddev": 2.1},
            "pipeline_breakdown": {
                "mode": "PAIRED",
                "paired_runs": 3,
                "osltt_shots": 89,
                "pm_source_label": "PresentMon PC Latency (SW)",
                "pm_samples": 2566,
                "hid_ms": 0.01,
                "e2e_ms": 24.56,
                "pm_pc_ms": 29.46,
                "display_raw_ms": -4.92,
                "os_sampling_ms": 7.56,
                "game_cpu_ms": 8.97,
                "render_ms": 12.77,
                "flip_wait_ms": 0.16,
            },
        }

        c_set, pills = get_combined_common_props([warp_case], ref_data)
        self.assertFalse(any("group_name" in p or p.startswith("data:") for p in pills))
        self.assertIn("upscaler: DLSS", pills)
        self.assertIn("Reflex 2: 310.7.0.0", pills)

        cfg = ChartConfig(
            chart_type="waterfall",
            waterfall_layout="stepped",
            waterfall_case_id=79,
            title="Reflex 2 Waterfall",
            dark_mode=True,
        )
        fig = Figure(figsize=figure_size("waterfall", 1, "stepped"), dpi=150)
        FigureCanvasAgg(fig)
        draw_chart(fig, [warp_case], c_set, pills, cfg)

        ax = fig.axes[0]
        # Top-to-bottom orientation: y_bottom > y_top (HID Input at y=0 top, Measured E2E at bottom)
        y_bottom, y_top = ax.get_ylim()
        self.assertGreater(y_bottom, y_top)
        ytick_labels = [t.get_text() for t in ax.get_yticklabels()]
        self.assertTrue(ytick_labels[0].startswith("HID Input"))
        self.assertTrue(ytick_labels[-1].startswith("Measured E2E"))
        self.assertFalse(any("Frame Warp Savings" in lbl for lbl in ytick_labels))

        all_texts = [t.get_text() for t in ax.texts] + [t.get_text() for t in fig.texts]
        self.assertTrue(any("Unwarped Render Pipeline (PM):" in txt for txt in all_texts))
        self.assertTrue(any("4.92 ms net E2E reduction" in txt for txt in all_texts))
        self.assertTrue(any("display scanout + pixel response" in txt for txt in all_texts))

        # Stacked breakdown must still render the Render + GPU (PM) value (12.8) when Frame Warp overlaps it
        cfg_stacked = ChartConfig(
            chart_type="waterfall",
            waterfall_layout="stacked",
            title="Reflex 2 Stacked",
            dark_mode=True,
        )
        fig_s = Figure(figsize=figure_size("waterfall", 1, "stacked"), dpi=150)
        FigureCanvasAgg(fig_s)
        draw_chart(fig_s, [warp_case], c_set, pills, cfg_stacked)
        stacked_texts = [t.get_text() for t in fig_s.axes[0].texts]
        self.assertIn("12.8", stacked_texts)

    def test_grouped_compound_subtitle_pills_and_toggles(self) -> None:
        ref_data = {
            "system_profiles": [{"id": 1, "gpu": "RTX 5090", "cpu": "Ryzen 7 9800X3D"}],
            "operating_systems": [{"id": 1, "type": "Windows", "distro": "11 Pro", "version": "26300"}],
        }
        base_case = {
            "id": 79,
            "tested_app": "Cyberpunk 2077 (RT Overdrive)",
            "display_model": "LG 45GX950",
            "tested_resolution_w": 5120,
            "tested_resolution_h": 2160,
            "tested_refresh_rate_hz": 165,
            "tested_v_sync_condition": "TRIPLE_BUFFER",
            "tested_v_sync_provider": "DRIVER",
            "tested_vrr_condition": 1,
            "tested_framerate_cap": 158,
            "tested_framerate_cap_provider": "DRIVER",
            "tested_latency_reduction_tech": "Reflex",
            "input_stimulus": "MOUSE_MOVE",
            "input_action": "(L) Small Move",
            "system_profile_id": 1,
            "operating_system_id": 1,
            "app_settings_json": (
                '{"path_tracing": true, "motion_blur": false, "fov": 100, '
                '"crowd_density": "High", "window_mode": "BorderlessWindowed", '
                '"data": [{"group_name": "/video"}]}'
            ),
            "fg_technology": "Reflex 2 Frame Warp (Mod)",
            "fg_app_version": "310.7.0.0",
            "tech_stack": [
                {"technology_name": "DLSS-FG", "generates_frames": 1, "model_version": "310.9.16.0"},
                {"technology_name": "Reflex 2 Frame Warp (Mod)", "generates_frames": 1, "app_version": "310.7.0.0"},
            ],
            "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT", "label": "OSLTT"},
            "stats": {"count": 30, "geomean": 24.5, "mean": 24.6, "median": 24.4, "stddev": 2.0},
            "_omnibus_group": {"shots": [24.0 + i * 0.1 for i in range(15)], "run_medians": [24.2, 24.5, 24.7], "run_count": 3},
        }
        case_b = {
            **base_case,
            "id": 80,
            "stats": {"count": 30, "geomean": 35.0, "mean": 35.1, "median": 35.0, "stddev": 2.0},
            "_omnibus_group": {"shots": [35.0 + i * 0.1 for i in range(15)], "run_medians": [34.8, 35.0, 35.2], "run_count": 3},
        }

        self.assertEqual(len(PILL_GROUPS), 6)
        cfg_all = ChartConfig(chart_type="bars", metric="geomean", dark_mode=True)
        c_set, pills = build_grouped_subtitle_pills([base_case, case_b], ref_data, cfg_all, total_measured=2)
        texts = [p[0] if isinstance(p, tuple) else p for p in pills]

        self.assertTrue(any(t.startswith("App: Cyberpunk 2077 (RT Overdrive) Input: (L) Small Move") for t in texts))
        self.assertTrue(any("Display: LG 45GX950 5120x2160 165Hz VRR ON V-Sync: TRIPLE_BUFFER (DRIVER) Cap: 158 FPS (DRIVER)" == t for t in texts))
        settings_pill = next(t for t in texts if t.startswith("Settings: "))
        self.assertIn("Path Tracing", settings_pill)
        self.assertNotIn("Path Tracing: True", settings_pill)
        self.assertNotIn("Motion Blur", settings_pill)
        self.assertIn("FOV: 100", settings_pill)
        self.assertIn("Crowd Density: High", settings_pill)
        self.assertIn("Window Mode: Borderless", settings_pill)
        self.assertNotIn("BorderlessWindowed", settings_pill)
        self.assertNotIn("group_name", settings_pill)
        self.assertTrue(any(t == "System: RTX 5090 / Ryzen 7 9800X3D Windows 11 Pro 26300" for t in texts))
        nv_item = next(
            p
            for p in pills
            if isinstance(p, tuple) and "DLSS-FG 310.9.16.0" in p[0] and "Reflex 2 310.7.0.0" in p[0]
        )
        self.assertEqual(nv_item[1]["ec"], "#76B900")  # Official NVIDIA green RGB(118, 185, 0)
        src_item = next(p for p in pills if isinstance(p, tuple) and p[0].startswith("Source: Hardware E2E (OSLTT)"))
        self.assertIn("n = 60 6 runs (3/case)", src_item[0])
        kw_item = next(p for p in pills if isinstance(p, tuple) and p[0].startswith("KW: Samples p"))
        self.assertIn("Run Medians", kw_item[0])

        # Uneven run counts across a plotted subset show total runs and min–max per-case range
        case_c = {
            **base_case,
            "id": 81,
            "stats": {"count": 50, "geomean": 40.0, "mean": 40.1, "median": 40.0, "stddev": 2.0},
            "_omnibus_group": {
                "shots": [40.0 + i * 0.1 for i in range(25)],
                "run_medians": [39.6, 39.8, 40.0, 40.2, 40.4],
                "run_count": 5,
            },
        }
        _, sub_pills = build_grouped_subtitle_pills([base_case, case_c], ref_data, cfg_all, total_measured=3)
        sub_src = next(p for p in sub_pills if isinstance(p, tuple) and p[0].startswith("Source: Hardware E2E (OSLTT)"))
        self.assertIn("n = 80 8 runs (3–5/case)", sub_src[0])
        self.assertTrue(any(isinstance(p, tuple) and p[0].startswith("Subset KW: Samples p") for p in sub_pills))

        # Single-case 1-run chart uses singular "1 run" without redundant per-case suffix
        single_run_case = {
            **base_case,
            "id": 82,
            "stats": {"count": 15, "geomean": 24.5, "mean": 24.6, "median": 24.4, "stddev": 1.0},
            "_omnibus_group": {"shots": [24.0 + i * 0.1 for i in range(15)], "run_medians": [24.5], "run_count": 1},
        }
        _, solo_pills = build_grouped_subtitle_pills([single_run_case], ref_data, cfg_all, total_measured=1)
        solo_src = next(p for p in solo_pills if isinstance(p, tuple) and p[0].startswith("Source: Hardware E2E (OSLTT)"))
        self.assertTrue(solo_src[0].endswith("n = 15 1 run"), solo_src[0])

        # Disabling app_settings and stats removes only those pills while preserving common_set
        cfg_sub = ChartConfig(
            chart_type="bars",
            metric="geomean",
            pill_groups={"workload", "display_sync", "system_os", "tech_versions"},
            dark_mode=True,
        )
        c_set2, pills2 = build_grouped_subtitle_pills([base_case, case_b], ref_data, cfg_sub, total_measured=2)
        texts2 = [p[0] if isinstance(p, tuple) else p for p in pills2]
        self.assertEqual(c_set, c_set2)
        self.assertFalse(any(t.startswith("Settings: ") for t in texts2))
        self.assertFalse(any(t.startswith("KW:") for t in texts2))
        self.assertEqual(len(texts2), 4)  # workload, display_sync, system_os, unified NVIDIA tech pill

        # Verify official brand vendor colors across all 4 vendors
        self.assertEqual(VENDOR_COLORS["NVIDIA"], "#76B900")
        self.assertEqual(VENDOR_COLORS["AMD"], "#ED1C24")
        self.assertEqual(VENDOR_COLORS["INTEL"], "#0071C5")
        self.assertEqual(VENDOR_COLORS["LSFG"], "#FFFF00")
        self.assertEqual(bar_color_for_case({"fg_technology": "Reflex 2 Frame Warp (Mod)"}), "#76B900")
        self.assertEqual(bar_color_for_case({"fg_technology": "DLSS-FG"}), "#76B900")
        self.assertEqual(bar_color_for_case({"fg_technology": "FSR-FG"}), "#ED1C24")
        self.assertEqual(bar_color_for_case({"fg_technology": "XeFG"}), "#0071C5")
        self.assertEqual(bar_color_for_case({"fg_technology": "LSFG"}), "#FFFF00")

        # Multi-vendor case (NVIDIA Reflex + LSFG) produces ONE unified Tech pill with vendor gradient
        lsfg_reflex_case = {
            **base_case,
            "id": 99,
            "tested_latency_reduction_tech": "Reflex",
            "fg_technology": "LSFG",
            "fg_app_version": "3.3.0",
            "fg_model_version": "4.0",
            "fg_extra_params": '{"capture_api": "WGC", "queue_target": 0}',
            "tech_stack": [
                {"technology_name": "Reflex", "vendor": "NVIDIA", "generates_frames": 0},
                {
                    "technology_name": "LSFG",
                    "vendor": "Lossless Scaling",
                    "generates_frames": 1,
                    "app_version": "3.3.0",
                    "model_version": "4.0",
                    "extra_params": '{"capture_api": "WGC", "queue_target": 0}',
                },
            ],
        }
        _, mv_pills = build_grouped_subtitle_pills([lsfg_reflex_case], ref_data, cfg_all, total_measured=1)
        tech_pills = [p for p in mv_pills if isinstance(p, tuple) and p[0].startswith("Tech: ")]
        self.assertEqual(len(tech_pills), 1)
        t_txt, t_style = tech_pills[0]
        self.assertIn("Reflex", t_txt)
        self.assertIn("LS 3.3.0", t_txt)
        self.assertEqual(t_style["grad_ec"], ["#76B900", "#FFFF00"])
        self.assertEqual(len(t_style["grad_fc"]), 2)

        # Verify gradient pill draws cleanly to PNG without warnings or errors
        fig_g = Figure(figsize=figure_size("bars", 1), dpi=150)
        FigureCanvasAgg(fig_g)
        draw_chart(fig_g, [lsfg_reflex_case], c_set, mv_pills, cfg_all)
        buf_g = io.BytesIO()
        fig_g.savefig(buf_g, format="png", dpi=150)
        self.assertTrue(buf_g.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_multi_app_background_bands_and_strip_xtick_app(self) -> None:
        ref_data = {"system_profiles": [], "operating_systems": []}
        base_fields = {
            "display_model": "OLED 330Hz",
            "tested_resolution_w": 2560,
            "tested_resolution_h": 1080,
            "tested_refresh_rate_hz": 330,
            "tested_v_sync_condition": "OFF",
            "tested_vrr_condition": 1,
            "tested_framerate_cap": 50,
            "tested_framerate_cap_provider": "APP",
            "tested_latency_reduction_tech": None,
            "input_stimulus": "CLICK",
            "fg_technology": "LSFG",
            "fg_mode": "FIXED",
            "fg_multiplier": 4.0,
            "tech_stack": [{"technology_name": "LSFG", "generates_frames": 1, "mode": "FIXED", "multiplier": 4.0}],
            "stage_stats": {},
        }
        cases = [
            {
                **base_fields,
                "id": 1,
                "tested_app": "Aperture Grille BtW",
                "stats": {"count": 30, "geomean": 27.5, "mean": 27.6, "median": 27.4, "min": 14.0, "max": 41.0, "stddev": 6.0},
            },
            {
                **base_fields,
                "id": 2,
                "tested_app": "Cyberpunk 2077",
                "stats": {"count": 30, "geomean": 64.0, "mean": 64.1, "median": 63.9, "min": 52.0, "max": 77.0, "stddev": 6.0},
            },
        ]
        cfg = ChartConfig(chart_type="range", title="Multi-App Range", dark_mode=True)
        c_set, pills = build_grouped_subtitle_pills(cases, ref_data, cfg, total_measured=2)
        fig = Figure(figsize=figure_size("range", len(cases)), dpi=150)
        FigureCanvasAgg(fig)
        draw_chart(fig, cases, c_set, pills, cfg)

        ax = fig.axes[0]
        ax_texts = [" ".join(t.get_text().split()) for t in ax.texts]
        self.assertTrue(any("Aperture Grille BtW" in t for t in ax_texts))
        self.assertTrue(any("Cyberpunk 2077" in t for t in ax_texts))
        xtick_texts = [t.get_text() for t in ax.get_xticklabels()]
        self.assertFalse(any("Aperture Grille" in t or "Cyberpunk 2077" in t for t in xtick_texts))

    def test_procedural_vendor_color_shift_hue_and_luminosity(self) -> None:
        cases = [
            {"id": 1, "fg_technology": None, "tech_stack": []},  # Baseline
            {
                "id": 2,
                "fg_technology": "LSFG",
                "fg_app_version": "3.2.2",
                "fg_model_version": "3.1",
                "fg_multiplier": 2.0,
                "tech_stack": [
                    {"technology_name": "LSFG", "vendor": "Lossless Scaling", "generates_frames": 1, "app_version": "3.2.2", "model_version": "3.1", "multiplier": 2.0}
                ],
            },
            {
                "id": 3,
                "fg_technology": "LSFG",
                "fg_app_version": "3.3.0",
                "fg_model_version": "4.0",
                "fg_multiplier": 2.0,
                "tech_stack": [
                    {"technology_name": "LSFG", "vendor": "Lossless Scaling", "generates_frames": 1, "app_version": "3.3.0", "model_version": "4.0", "multiplier": 2.0}
                ],
            },
            {
                "id": 4,
                "fg_technology": "LSFG",
                "fg_app_version": "3.3.0",
                "fg_model_version": "4.0",
                "fg_multiplier": 4.0,
                "tech_stack": [
                    {"technology_name": "LSFG", "vendor": "Lossless Scaling", "generates_frames": 1, "app_version": "3.3.0", "model_version": "4.0", "multiplier": 4.0}
                ],
            },
        ]

        # Off -> all LSFG cases keep exact #FFFF00
        off_clrs = resolve_vendor_colors(cases, ChartConfig(vendor_color_shift=False))
        self.assertEqual(off_clrs[1:], ["#FFFF00", "#FFFF00", "#FFFF00"])

        for mode in ("hue", "saturation", "luminosity"):
            for direction in (-1, 0, 1):
                shifted = resolve_vendor_colors(
                    cases,
                    ChartConfig(
                        vendor_color_shift=True,
                        vendor_shift_mode=mode,
                        vendor_shift_direction=direction,
                        vendor_shift_magnitude=0.5,
                    ),
                )
                # Baseline untouched
                self.assertEqual(shifted[0], off_clrs[0])
                # Different LSFG versions get distinct colors across all 3 HSL modes & all 3 directions
                self.assertNotEqual(shifted[1], shifted[2], f"Failed for mode={mode}, dir={direction}")
                # Same version across X2 and X4 keeps identical shifted color
                self.assertEqual(shifted[2], shifted[3])

        # Opposite hue directions yield distinct shifted targets
        hue_neg = resolve_vendor_colors(
            cases,
            ChartConfig(vendor_color_shift=True, vendor_shift_mode="hue", vendor_shift_direction=-1, vendor_shift_magnitude=0.5),
        )
        hue_pos = resolve_vendor_colors(
            cases,
            ChartConfig(vendor_color_shift=True, vendor_shift_mode="hue", vendor_shift_direction=1, vendor_shift_magnitude=0.5),
        )
        self.assertNotEqual(hue_neg[2], hue_pos[2])

        # Stacked NVIDIA combo (DLSS-FG + Reflex 2) shifts cleanly from single DLSS-FG
        nv_cases = [
            {
                "id": 80,
                "fg_technology": "DLSS-FG",
                "tech_stack": [{"technology_name": "DLSS-FG", "vendor": "NVIDIA", "generates_frames": 1}],
            },
            {
                "id": 81,
                "fg_technology": "Reflex 2 Frame Warp (Mod)",
                "tech_stack": [
                    {"technology_name": "DLSS-FG", "vendor": "NVIDIA", "generates_frames": 1},
                    {"technology_name": "Reflex 2 Frame Warp (Mod)", "vendor": "NVIDIA/Community", "generates_frames": 1},
                ],
            },
        ]
        nv_shifted = resolve_vendor_colors(
            nv_cases,
            ChartConfig(vendor_color_shift=True, vendor_shift_mode="hue", vendor_shift_magnitude=0.5),
        )
        self.assertNotEqual(nv_shifted[0], nv_shifted[1])

    def test_unified_echart_builders_contrast_and_wb_state_reset(self) -> None:
        from ui.echart_helpers import (
            build_case_boxplot_option,
            build_case_timeline_option,
            build_group_bars_option,
            build_run_scatter_option,
            echart_palette,
        )
        from ui.helpers import contrast_vendor_color
        from ui.workbench import ensure_wb_state, sync_default_case_collapse

        # Light-mode yellow contrast guard (pure + shifted yellow)
        self.assertEqual(contrast_vendor_color("#FFFF00", dark_mode=True), "#FFFF00")
        self.assertEqual(contrast_vendor_color("#FFFF00", dark_mode=False), "#B5A400")
        self.assertNotEqual(contrast_vendor_color("#FFF200", dark_mode=False), "#FFF200")
        self.assertEqual(contrast_vendor_color("#76B900", dark_mode=False), "#76B900")

        # Cross-project ensure_wb_state resets stale search, facets, and collapsed sets
        ui_state: dict = {}
        wb = ensure_wb_state(ui_state, 1)
        wb["search"] = "lsfg"
        wb["active_facets"] = {"tech": {"LSFG X4"}}
        wb["collapsed_cases"].add(10)
        wb2 = ensure_wb_state(ui_state, 2)
        self.assertEqual(wb2["project_id"], 2)
        self.assertEqual(wb2["search"], "")
        self.assertEqual(wb2["active_facets"], {})
        self.assertEqual(wb2["collapsed_cases"], set())

        # Completed cases default to collapsed on first sight; manual expand sticks across refreshes
        sample_cases = [
            {"id": 84, "status": "COMPLETED"},
            {"id": 102, "status": "IN-PROGRESS"},
            {"id": 103, "status": "PLANNED"},
        ]
        sync_default_case_collapse(wb2, sample_cases)
        self.assertEqual(wb2["collapsed_cases"], {84})
        wb2["collapsed_cases"].discard(84)
        sync_default_case_collapse(wb2, sample_cases)
        self.assertEqual(wb2["collapsed_cases"], set())

        # All 4 extracted Workbench ECharts builders work cleanly in Dark and Light mode
        sample_ms = [
            {"id": i + 1, "sample_row_id": i + 1, "sample_index": i + 1, "latency_ms": 20.0 + (i % 4), "is_excluded": 0}
            for i in range(10)
        ]
        run_obj = {
            "id": 99,
            "title": "Run 1",
            "measurements": sample_ms,
            "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT"},
            "diagnostics": {"median_ms": 21.5, "upper_fence_ms": 30.0, "outlier_shot_ids": [10], "outlier_reasons": {10: "IQR"}},
            "stats": {"geomean": 21.4, "mean": 21.5, "median": 21.5, "stddev": 1.2, "min": 20.0, "max": 23.0},
        }
        runs_with_vals = [(0, run_obj, [m["latency_ms"] for m in sample_ms], {10})]
        case_rev = [{"id": 5, "stats": run_obj["stats"]}]

        for dark in (True, False):
            pal = echart_palette(dark=dark)
            bars = build_group_bars_option(case_rev, ["#5 Baseline"], pal, ["#FFFF00"])
            self.assertEqual(len(bars["series"]), 2)
            tl = build_case_timeline_option(runs_with_vals, run_obj["stats"], pal)
            self.assertEqual(len(tl["series"]), 5)  # 2 persisted + 3 pre-registered live OSLTT series IDs
            tl_marks = tl["series"][0]["markLine"]["data"]
            tl_mark_fmts = [str((m.get("label") or {}).get("formatter") or "") for m in tl_marks]
            self.assertTrue(any("IQR High" in f for f in tl_mark_fmts))
            self.assertTrue(any("IQR Low" in f for f in tl_mark_fmts))
            iqr_marks = [m for m in tl_marks if "IQR " in str((m.get("label") or {}).get("formatter") or "")]
            for m in iqr_marks:
                self.assertEqual(m["lineStyle"]["color"], pal["warning"])
                self.assertGreaterEqual(m["yAxis"], tl["yAxis"]["min"])
                self.assertLessEqual(m["yAxis"], tl["yAxis"]["max"])
            box, rids = build_case_boxplot_option(runs_with_vals, pal)
            self.assertEqual(rids, [99])
            self.assertEqual(len(box["series"]), 2)
            sc = build_run_scatter_option(
                sample_ms,
                run_obj["stats"],
                run_obj["diagnostics"],
                pal,
                is_hw_lat=True,
                all_out_ids={10},
                out_cnt=1,
                outlier_reasons={10: "IQR"},
            )
            self.assertEqual(len(sc["series"]), 2)

        # Latency-reduction stages (Reflex, Anti-Lag 2, XeLL) extract cleanly with vendor-role colors
        from ui.helpers import lat_stages_for_case, resolve_tech_pill_colors, tech_role_for_stage, tech_stage_short

        tc_reflex = {
            "id": 78,
            "tech_stack": [
                {"technology_name": "Reflex", "vendor": "NVIDIA", "mode": "ON", "reduces_latency": 1, "generates_frames": 0}
            ],
        }
        lats = lat_stages_for_case(tc_reflex)
        self.assertEqual(len(lats), 1)
        self.assertEqual(tech_stage_short(lats[0]), "Reflex")
        self.assertEqual(tech_role_for_stage(lats[0]), "latency")
        self.assertEqual(tech_role_for_stage({"technology_name": "Reflex 2 Frame Warp (Mod)", "mode": "ON"}), "warp")
        self.assertNotEqual(
            resolve_tech_pill_colors("Reflex", "latency")["accent"],
            resolve_tech_pill_colors("DLSS-FG", "fg")["accent"],
        )

        # Group shared constants deduplicate app/cap/Hz/VRR under app-cap-tech and isolate System/OS + App Settings
        from ui.helpers import extract_group_shared_constants

        ref_data = {
            "system_profiles": [{"id": 1, "gpu": "RTX 5090", "cpu": "Ryzen 7 9800X3D"}],
            "operating_systems": [{"id": 1, "type": "Windows", "distro": "11 Pro", "version": "26300"}],
        }
        grp_cases = [
            {
                "tested_app": "Cyberpunk 2077 (RT Overdrive)",
                "display_model": "LG 45GX950",
                "tested_resolution_w": 5120,
                "tested_resolution_h": 2160,
                "tested_refresh_rate_hz": 165,
                "tested_v_sync_condition": "TRIPLE_BUFFER",
                "tested_v_sync_provider": "DRIVER",
                "tested_vrr_condition": 1,
                "tested_framerate_cap": 158,
                "tested_framerate_cap_provider": "DRIVER",
                "input_stimulus": "MOUSE_MOVE",
                "input_action": "(L) Small Move",
                "system_profile_id": 1,
                "operating_system_id": 1,
                "app_settings_json": (
                    '{"path_tracing": true, "motion_blur": false, "fov": 100, '
                    '"window_mode": "BorderlessWindowed", "nested": [{"a": 1}]}'
                ),
            }
        ]
        meta_act = extract_group_shared_constants(grp_cases, ref_data, group_by="app-cap-tech")
        joined_hdr = " · ".join(meta_act["header_bits"])
        self.assertNotIn("Cyberpunk 2077", joined_hdr)
        self.assertNotIn("158 FPS", joined_hdr)
        self.assertNotIn("165Hz", joined_hdr)
        self.assertNotIn("VRR", joined_hdr)
        self.assertIn("LG 45GX950 · 5120x2160", joined_hdr)
        self.assertIn("V-Sync: TRIPLE_BUFFER (DRIVER)", joined_hdr)
        self.assertIn("Input: (L) Small Move", joined_hdr)
        self.assertEqual(meta_act["system"], "RTX 5090 / Ryzen 7 9800X3D")
        self.assertEqual(meta_act["os"], "Windows 11 Pro 26300")
        self.assertIn("Path Tracing", meta_act["app_settings"])
        self.assertIn("FOV: 100", meta_act["app_settings"])
        self.assertIn("Window Mode: Borderless", meta_act["app_settings"])
        self.assertFalse(any("Motion Blur" in s for s in meta_act["app_settings"]))
        self.assertFalse(any("Nested" in s for s in meta_act["app_settings"]))

        meta_tech = extract_group_shared_constants(grp_cases, ref_data, group_by="tech-version")
        joined_tech_hdr = " · ".join(meta_tech["header_bits"])
        self.assertIn("App: Cyberpunk 2077 (RT Overdrive)", joined_tech_hdr)
        self.assertIn("165Hz", joined_tech_hdr)
        self.assertIn("Cap: 158 FPS (DRIVER)", joined_tech_hdr)

    def test_latency_axis_labels_disclose_aggregation_mode(self) -> None:
        from matplotlib.figure import Figure

        cases = [
            {
                "id": 1,
                "tested_app": "DemoApp",
                "fg_technology": "LSFG",
                "fg_mode": "FIXED",
                "fg_multiplier": 2.0,
                "fg_model_version": "4.0",
                "stats": {
                    "count": 30,
                    "geomean": 24.5,
                    "mean": 25.1,
                    "median": 24.0,
                    "stddev": 2.0,
                    "min": 20.0,
                    "max": 30.0,
                },
            },
            {
                "id": 2,
                "tested_app": "DemoApp",
                "fg_technology": "LSFG",
                "fg_mode": "FIXED",
                "fg_multiplier": 4.0,
                "fg_model_version": "4.0",
                "stats": {
                    "count": 30,
                    "geomean": 22.5,
                    "mean": 23.0,
                    "median": 22.1,
                    "stddev": 1.8,
                    "min": 18.0,
                    "max": 28.0,
                },
            },
        ]
        for metric_key, expected_word in (("geomean", "Geomean"), ("mean", "Mean"), ("median", "Median")):
            for chart_type in ("bars", "vbars", "range", "scaling"):
                cfg = ChartConfig(chart_type=chart_type, metric=metric_key, title="Test")
                fig = Figure(figsize=(10, 6), dpi=100)
                draw_chart(fig, cases, set(), [], cfg)
                axis_lbl = fig.axes[0].get_xlabel() if chart_type == "bars" else fig.axes[0].get_ylabel()
                self.assertIn(expected_word, axis_lbl, f"{chart_type}/{metric_key}: {axis_lbl!r}")
                self.assertIn("(ms)", axis_lbl, f"{chart_type}/{metric_key}: {axis_lbl!r}")

    def test_bar_95ci_whiskers_labels_and_stats_pill_moe(self) -> None:
        from stats import analyze_sampling_sufficiency, compute_cluster_ci95

        # Parity between compute_cluster_ci95 and analyze_sampling_sufficiency
        r1 = [31.5, 32.0, 32.2, 31.8, 32.1]
        r2 = [32.4, 32.8, 32.5, 32.7, 32.6]
        r3 = [31.9, 32.1, 32.3, 32.0, 32.2]
        ci = compute_cluster_ci95([r1, r2, r3])
        suff = analyze_sampling_sufficiency([r1, r2, r3])
        self.assertAlmostEqual(ci["moe_95_ms"], suff["moe_95_ms"], places=9)
        self.assertAlmostEqual(ci["geomean_ci_low"], suff["geomean_ci_low_ms"], places=9)
        self.assertAlmostEqual(ci["geomean_ci_high"], suff["geomean_ci_high_ms"], places=9)

        cases = [
            {
                "id": 101,
                "tested_app": "Cyberpunk 2077",
                "fg_technology": None,
                "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT", "label": "OSLTT"},
                "stats": {
                    "count": 255,
                    "geomean": 32.29,
                    "mean": 32.40,
                    "median": 32.20,
                    "stddev": 3.80,
                    "ci_95_moe_ms": 0.44,
                    "geomean_ci_low": 31.87,
                    "geomean_ci_high": 32.73,
                    "geomean_ci_half_ms": 0.43,
                },
                "_omnibus_group": {
                    "shots": [32.0 + i * 0.05 for i in range(20)],
                    "run_medians": [31.9, 32.3, 32.6],
                    "run_count": 3,
                },
            },
            {
                "id": 102,
                "tested_app": "Cyberpunk 2077",
                "fg_technology": "DLSS-FG",
                "fg_mode": "FIXED",
                "fg_multiplier": 2.0,
                "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT", "label": "OSLTT"},
                "stats": {
                    "count": 255,
                    "geomean": 34.25,
                    "mean": 34.40,
                    "median": 34.20,
                    "stddev": 4.40,
                    "ci_95_moe_ms": 0.72,
                    "geomean_ci_low": 33.56,
                    "geomean_ci_high": 34.96,
                    "geomean_ci_half_ms": 0.70,
                },
                "_omnibus_group": {
                    "shots": [34.0 + i * 0.05 for i in range(20)],
                    "run_medians": [33.8, 34.2, 34.7],
                    "run_count": 3,
                },
            },
        ]

        # Stats pill includes 95% CI MoE range across plotted subset
        cfg_base = ChartConfig(chart_type="bars", metric="geomean", title="CI Test", dark_mode=True)
        c_set, pills = build_grouped_subtitle_pills(cases, {}, cfg_base, total_measured=2)
        pill_texts = [p[0] if isinstance(p, tuple) else p for p in pills]
        self.assertTrue(
            any(t == "95% CI MoE: ±0.43–0.70 ms" for t in pill_texts),
            f"Expected 95% CI MoE range pill, got {pill_texts}",
        )

        # Single-case pill formats single MoE without range dash
        _, solo_pills = build_grouped_subtitle_pills([cases[0]], {}, cfg_base, total_measured=2)
        solo_texts = [p[0] if isinstance(p, tuple) else p for p in solo_pills]
        self.assertTrue(
            any(t == "95% CI MoE: ±0.43 ms" for t in solo_texts),
            f"Expected single-case 95% CI MoE pill, got {solo_texts}",
        )

        # Horizontal & vertical bars render all 4 error bar modes + numeric ± CI text toggle
        for chart_type in ("bars", "vbars"):
            for mode, exp_leg in (
                ("ci95", ["95% CI"]),
                ("sd", ["±1 SD"]),
                ("both", ["95% CI", "±1 SD"]),
                ("off", []),
            ):
                for show_txt in (False, True):
                    cfg = ChartConfig(
                        chart_type=chart_type,
                        metric="geomean",
                        title=f"{chart_type}-{mode}",
                        bar_error_bars=mode,
                        show_bar_ci_text=show_txt,
                        dark_mode=(mode != "sd"),
                    )
                    fig = Figure(figsize=(10, 6), dpi=100)
                    draw_chart(fig, cases, c_set, pills, cfg)
                    ax = fig.axes[0]
                    leg = ax.get_legend()
                    got_leg = [t.get_text() for t in leg.get_texts()] if leg is not None else []
                    self.assertEqual(got_leg, exp_leg, f"{chart_type}/{mode}: legend {got_leg!r}")
                    bar_texts = [t.get_text() for t in ax.texts]
                    if show_txt:
                        self.assertTrue(
                            any("± 0.43" in txt or "±0.43" in txt for txt in bar_texts),
                            f"{chart_type}/{mode}: expected numeric CI text in {bar_texts}",
                        )
                    else:
                        self.assertFalse(
                            any("±" in txt for txt in bar_texts),
                            f"{chart_type}/{mode}: unexpected ± text in {bar_texts}",
                        )

        # Range plot renders integrated 95% CI dashes inside ±1 SD columns & legend entry
        for show_ci, show_txt in ((True, False), (True, True), (False, False)):
            rcfg = ChartConfig(
                chart_type="range",
                metric="geomean",
                title="Range CI Test",
                range_show_ci=show_ci,
                show_bar_ci_text=show_txt,
                dark_mode=True,
            )
            rfig = Figure(figsize=(10, 6), dpi=100)
            draw_chart(rfig, cases, c_set, pills, rcfg)
            rax = rfig.axes[0]
            rleg = rax.get_legend()
            rleg_labels = [t.get_text() for t in rleg.get_texts()] if rleg is not None else []
            if show_ci:
                self.assertIn("95% CI", rleg_labels)
            else:
                self.assertNotIn("95% CI", rleg_labels)
            r_texts = [t.get_text() for t in rax.texts]
            if show_ci and show_txt:
                self.assertTrue(any("± 0.43" in txt for txt in r_texts), r_texts)
            else:
                self.assertFalse(any("±" in txt for txt in r_texts), r_texts)

        # Auto Y-limits on vbars respond to bar_error_bars mode (SD > CI > off)
        lim_off = compute_auto_y_limits(cases, c_set, ChartConfig(chart_type="vbars", bar_error_bars="off"))
        lim_ci = compute_auto_y_limits(cases, c_set, ChartConfig(chart_type="vbars", bar_error_bars="ci95"))
        lim_sd = compute_auto_y_limits(cases, c_set, ChartConfig(chart_type="vbars", bar_error_bars="sd"))
        self.assertIsNotNone(lim_off)
        self.assertIsNotNone(lim_ci)
        self.assertIsNotNone(lim_sd)
        self.assertLess(lim_off[1], lim_ci[1])
        self.assertLess(lim_ci[1], lim_sd[1])

    def test_audit_regression_fixes(self) -> None:
        from drivers.osltt_processor import parse_res_line
        from parsers._common import is_generated_frame_type
        from stats import analyze_run_shots, detect_total_latency_outliers
        import ui.case_matrix_dialogs as cmd
        from ui.chart_renderers import _extract_fg_multiplier
        from ui.echart_helpers import (
            build_case_boxplot_option,
            build_case_timeline_option,
            build_group_bars_option,
            compute_y_bounds,
            echart_palette,
        )
        from ui.refresh_coalescer import PostRunRefreshCoalescer

        # 1. Previously missing imports in ui/case_matrix_dialogs.py
        self.assertTrue(callable(cmd.filter_configs_by_facets))
        self.assertTrue(callable(cmd.format_tech_stack_label))
        self.assertTrue(callable(cmd.segmented_toggle))

        # 2. NaN-safe outlier detection, monotonic shot check before sorting, nullable display_latency_ms
        out_nan = detect_total_latency_outliers([20.0, 21.0, float("nan"), 20.5, 21.2, 55.0], min_valid_ms=1.0)
        self.assertIsNotNone(out_nan["median"])
        self.assertEqual(out_nan["hard_count"], 1)

        shots_unsorted = [
            {"id": i, "shot_number": sn, "click_time_ms": 0.2, "processing_latency_ms": 0.0,
             "display_latency_ms": None, "total_system_input_lag_ms": 25.0 + i * 0.1, "is_excluded": 0}
            for i, sn in enumerate([1, 3, 2, 4, 5], start=1)
        ]
        diag = analyze_run_shots(shots_unsorted, is_hardware=True)
        self.assertIn("Non-monotonic shot numbering", diag["flags"])
        self.assertEqual(diag["hard_outlier_shot_ids"], [])

        # 3. Float 0.0 / 1.0 FrameType normalization
        self.assertFalse(is_generated_frame_type(0.0))
        self.assertFalse(is_generated_frame_type(1.0))
        self.assertTrue(is_generated_frame_type(2.0))

        # 4. Strict RES: header parsing rejects corrupt leading token instead of shifting fields
        self.assertIsNone(parse_res_line("RES:BAD,10000,100,0," + ",".join(["500"] * 70)))

        # 5. Stacked multi-stage FG multiplier multiplies across stages
        stacked_tc = {
            "tech_stack": [
                {"technology_name": "DLSS-FG", "generates_frames": 1, "mode": "FIXED", "multiplier": 2.0},
                {"technology_name": "LSFG", "generates_frames": 1, "mode": "FIXED", "multiplier": 2.0},
            ]
        }
        self.assertAlmostEqual(_extract_fg_multiplier(stacked_tc), 4.0)

        # 6. ECharts safety: empty timeline/boxplot, NaN bounds, SW axis title, custom series tooltip suppressed
        pal = echart_palette(dark=True)
        self.assertEqual(compute_y_bounds([10.0, float("nan"), None, 20.0]), (8.8, 21.4))
        tl_opt = build_case_timeline_option([], {"median": None, "mean": None, "stddev": None}, pal)
        self.assertIn("series", tl_opt)
        bp_opt, _ = build_case_boxplot_option([(0, {"id": 1, "measurements": [], "latency_source": {"measurement_class": "SOFTWARE_ESTIMATE"}}, [], set())], pal)
        self.assertEqual(bp_opt["series"][0]["itemStyle"]["borderColor"], pal["accent"])

        sw_case = {
            "id": 7,
            "stats": {"geomean": 18.5, "stddev": 1.2, "count": 20},
            "latency_source": {"measurement_class": "SOFTWARE_ESTIMATE"},
        }
        bars_opt = build_group_bars_option([sw_case], ["Case #7"], pal, ["#76B900"])
        self.assertIn("PC Latency", bars_opt["xAxis"]["name"])
        self.assertEqual(bars_opt["series"][1]["tooltip"], {"show": False})

        # 7. PostRunRefreshCoalescer preserves focus_case=False for Level 3 edits
        batches = []
        c = PostRunRefreshCoalescer(batches.append)
        c.request(case_ids={7}, deck_refresh=False, immediate=True)
        self.assertFalse(batches[-1].focus_case)
        c.request(case_id=7, deck_refresh=True, focus_case=True, immediate=True)
        self.assertTrue(batches[-1].focus_case)


if __name__ == "__main__":
    unittest.main()
