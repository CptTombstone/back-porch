from __future__ import annotations

import io
import math
import unittest

from matplotlib.figure import Figure

from analysis.laft import (
    DEFAULT_FT_TAIL_WEIGHT,
    DEFAULT_LATENCY_TAIL_WEIGHT,
    LAFT_PRESETS,
    compare_laft_to_baseline,
    compute_effective_display_frametime,
    compute_effective_latency,
    compute_laft,
    generate_laft_iso_contours,
    is_laft_contour_pair,
)
from analysis.metrics import METRIC_REGISTRY, get_metric_spec
from analysis.pareto import (
    PARETO_AXIS_METRICS,
    build_pareto_point_tooltip,
    compute_pareto_frontier_2d,
    extract_case_pareto_metrics,
    resolve_pareto_laft_latency_stage,
)
from stats import compute_latency_stats
from ui.chart_renderers import ChartConfig, build_grouped_subtitle_pills, draw_chart, figure_size
from ui.workbench_helpers import (
    KPI_CARD_ORDER,
    build_case_kpi_cards,
    build_laft_tooltip_model,
    extract_case_group_metric,
    resolve_group_view_metric_spec,
)


class TestLaftCoreMathAndPresets(unittest.TestCase):
    def test_exact_70_30_blends_and_all_three_presets(self) -> None:
        self.assertAlmostEqual(DEFAULT_FT_TAIL_WEIGHT, 0.30)
        self.assertAlmostEqual(DEFAULT_LATENCY_TAIL_WEIGHT, 0.30)

        ft = compute_effective_display_frametime(
            None,
            ft_median_ms=8.0,
            ft_p99_ms=12.0,
            clamp_to_refresh=False,
        )
        self.assertIsNotNone(ft)
        assert ft is not None
        expected_ft = 0.70 * 8.0 + 0.30 * 12.0  # 9.2 ms
        self.assertAlmostEqual(ft["ft_eff_ms"], expected_ft, places=6)
        self.assertAlmostEqual(ft["ft_eff_fps"], 1000.0 / expected_ft, places=6)
        self.assertFalse(ft["refresh_clamped"])

        lat = compute_effective_latency(
            None,
            l_median_ms=30.0,
            l_p95_ms=40.0,
            latency_source="hw_e2e",
        )
        self.assertIsNotNone(lat)
        assert lat is not None
        expected_lat = 0.70 * 30.0 + 0.30 * 40.0  # 33.0 ms
        self.assertAlmostEqual(lat["l_eff_ms"], expected_lat, places=6)
        self.assertEqual(lat["latency_source"], "hw_e2e")

        # 1:1 (w = 1.0)
        l_11 = compute_laft(ft, lat, preset="latency_first")
        assert l_11 is not None
        self.assertAlmostEqual(l_11["w"], 1.0)
        self.assertEqual(l_11["preset_short"], "1:1")
        self.assertAlmostEqual(l_11["laft_ms"], 9.2 + 1.0 * 33.0, places=6)

        # 2:1 (w = 0.5, default)
        l_21 = compute_laft(ft, lat, preset="balanced")
        assert l_21 is not None
        self.assertAlmostEqual(l_21["w"], 0.5)
        self.assertEqual(l_21["preset_short"], "2:1")
        self.assertAlmostEqual(l_21["laft_ms"], 9.2 + 0.5 * 33.0, places=6)
        self.assertAlmostEqual(l_21["ft_component_ms"], 9.2, places=6)
        self.assertAlmostEqual(l_21["latency_component_ms"], 16.5, places=6)

        # 3:1 (w = 1/3)
        l_31 = compute_laft(ft, lat, preset="smoothness_first")
        assert l_31 is not None
        self.assertAlmostEqual(l_31["w"], 1.0 / 3.0, places=6)
        self.assertEqual(l_31["preset_short"], "3:1")
        self.assertAlmostEqual(l_31["laft_ms"], 9.2 + (1.0 / 3.0) * 33.0, places=6)

    def test_cyberpunk_reference_ordering_at_balanced_weight(self) -> None:
        # Reference scenarios (FT_med, FT_p99, L_med, L_p95) ordered at w = 0.5
        scenarios = [
            ("5090 MFG X4", 4.0, 4.8, 32.5, 37.5),
            ("FSR 3 FG", 8.2, 9.2, 26.8, 30.8),
            ("Dual LSFG X4", 4.2, 5.2, 36.5, 41.5),
            ("DLSS 4 FG", 8.2, 9.2, 30.8, 34.8),
            ("Baseline", 16.6, 18.0, 16.2, 18.8),
            ("DLSS 3 FG", 8.7, 9.7, 34.8, 38.8),
            ("Dual LSFG X2", 8.4, 9.7, 38.5, 43.5),
            ("Single LSFG X4", 5.1, 6.4, 48.0, 54.5),
            ("LSFG X2", 9.6, 11.0, 43.5, 48.5),
        ]
        scored: list[tuple[str, float]] = []
        for name, ft_m, ft_p99, l_m, l_p95 in scenarios:
            ft = compute_effective_display_frametime(None, ft_median_ms=ft_m, ft_p99_ms=ft_p99, clamp_to_refresh=False)
            lat = compute_effective_latency(None, l_median_ms=l_m, l_p95_ms=l_p95, latency_source="hw_e2e")
            res = compute_laft(ft, lat, preset="balanced")
            assert res is not None
            scored.append((name, res["laft_ms"]))

        ordered_names = [nm for nm, _ in sorted(scored, key=lambda pair: pair[1])]
        expected_order = [
            "5090 MFG X4",
            "FSR 3 FG",
            "Dual LSFG X4",
            "DLSS 4 FG",
            "Baseline",
            "DLSS 3 FG",
            "Dual LSFG X2",
            "Single LSFG X4",
            "LSFG X2",
        ]
        self.assertEqual(ordered_names, expected_order)

    def test_zero_singularities_at_ultra_low_latency_and_tail_monotonicity(self) -> None:
        ft_base = compute_effective_display_frametime(None, ft_median_ms=6.0, ft_p99_ms=7.5, clamp_to_refresh=False)
        for low_l in (0.5, 2.0, 6.0):
            lat = compute_effective_latency(None, l_median_ms=low_l, l_p95_ms=low_l * 1.15, latency_source="hw_e2e")
            res = compute_laft(ft_base, lat, preset="balanced")
            self.assertIsNotNone(res)
            assert res is not None
            self.assertTrue(math.isfinite(res["laft_ms"]))
            self.assertGreater(res["laft_ms"], ft_base["ft_eff_ms"])

        # Monotonic degradation when FT_p99 spikes at fixed median
        lat_fixed = compute_effective_latency(None, l_median_ms=25.0, l_p95_ms=28.0)
        lafts_ft_spike = [
            compute_laft(
                compute_effective_display_frametime(None, ft_median_ms=8.0, ft_p99_ms=p99, clamp_to_refresh=False),
                lat_fixed,
            )["laft_ms"]
            for p99 in (9.0, 14.0, 25.0, 45.0)
        ]
        self.assertEqual(lafts_ft_spike, sorted(lafts_ft_spike))
        self.assertEqual(len(set(lafts_ft_spike)), 4)

        # Monotonic degradation when L_p95 spikes at fixed median
        lafts_lat_spike = [
            compute_laft(
                ft_base,
                compute_effective_latency(None, l_median_ms=20.0, l_p95_ms=p95),
            )["laft_ms"]
            for p95 in (22.0, 30.0, 42.0, 60.0)
        ]
        self.assertEqual(lafts_lat_spike, sorted(lafts_lat_spike))
        self.assertEqual(len(set(lafts_lat_spike)), 4)


class TestLaftRefreshClampAndSourceIsolation(unittest.TestCase):
    def test_refresh_floor_clamping_on_uncapped_tearing_vs_vrr(self) -> None:
        hz = 165.0
        floor = 1000.0 / hz  # 6.060606...

        # Sub-refresh uncapped tearing frames (2.0 ms) clamp cleanly to 165 Hz floor
        clamped = compute_effective_display_frametime([2.0] * 100, refresh_hz=hz, clamp_to_refresh=True)
        assert clamped is not None
        self.assertTrue(clamped["refresh_clamped"])
        self.assertEqual(clamped["clamped_count"], 100)
        self.assertAlmostEqual(clamped["refresh_floor_ms"], floor, places=5)
        self.assertAlmostEqual(clamped["ft_eff_ms"], floor, places=5)
        self.assertAlmostEqual(clamped["ft_eff_fps"], hz, places=4)

        # Normal VRR frames (8.0 ms) pass through untouched
        vrr = compute_effective_display_frametime([8.0] * 100, refresh_hz=hz, clamp_to_refresh=True)
        assert vrr is not None
        self.assertFalse(vrr["refresh_clamped"])
        self.assertEqual(vrr["clamped_count"], 0)
        self.assertAlmostEqual(vrr["ft_eff_ms"], 8.0, places=6)

        # Missing / invalid inputs return None cleanly
        self.assertIsNone(compute_effective_display_frametime([]))
        self.assertIsNone(compute_effective_display_frametime([float("nan"), -1.0, 0.0]))
        self.assertIsNone(compute_laft(None, compute_effective_latency([20.0])))

    def test_compare_laft_to_baseline_enforces_hw_vs_sw_isolation(self) -> None:
        ft_a = compute_effective_display_frametime(None, ft_median_ms=8.0, ft_p99_ms=10.0, clamp_to_refresh=False)
        ft_b = compute_effective_display_frametime(None, ft_median_ms=16.0, ft_p99_ms=18.0, clamp_to_refresh=False)
        lat_hw_a = compute_effective_latency(None, l_median_ms=30.0, l_p95_ms=34.0, latency_source="hw_e2e")
        lat_hw_b = compute_effective_latency(None, l_median_ms=20.0, l_p95_ms=24.0, latency_source="hw_e2e")
        lat_sw_a = compute_effective_latency(None, l_median_ms=15.0, l_p95_ms=18.0, latency_source="sw_pc")

        laft_hw_a = compute_laft(ft_a, lat_hw_a, preset="balanced")
        laft_hw_b = compute_laft(ft_b, lat_hw_b, preset="balanced")
        laft_sw_a = compute_laft(ft_a, lat_sw_a, preset="balanced")
        assert laft_hw_a is not None and laft_hw_b is not None and laft_sw_a is not None

        # Same source -> compatible=True with exact delta_ms and ratio
        cmp_ok = compare_laft_to_baseline(laft_hw_a, laft_hw_b)
        assert cmp_ok is not None
        self.assertTrue(cmp_ok["compatible"])
        self.assertAlmostEqual(cmp_ok["delta_ms"], laft_hw_a["laft_ms"] - laft_hw_b["laft_ms"], places=6)
        self.assertAlmostEqual(cmp_ok["ratio"], laft_hw_b["laft_ms"] / laft_hw_a["laft_ms"], places=6)
        self.assertGreater(cmp_ok["ratio"], 1.0)
        self.assertLess(cmp_ok["delta_ms"], 0.0)

        # Mixed HW E2E vs SW PC -> refused cleanly
        cmp_mixed = compare_laft_to_baseline(laft_sw_a, laft_hw_b)
        assert cmp_mixed is not None
        self.assertFalse(cmp_mixed["compatible"])
        self.assertEqual(cmp_mixed["reason"], "mixed_latency_sources")


class TestLaftWorkbenchAndParetoIntegration(unittest.TestCase):
    def test_workbench_5th_kpi_card_and_group_view_metric(self) -> None:
        self.assertEqual(KPI_CARD_ORDER, ("latency", "framerate", "frametime", "efficiency", "laft"))
        self.assertIn("pm_effective_display_ft_ms", METRIC_REGISTRY)
        self.assertFalse(get_metric_spec("pm_effective_display_ft_ms").higher_is_better)

        data = {
            "runs": [{"id": 1, "has_osltt": True}],
            "case_primary_metric": "osltt_stock_ms",
            "effective_refresh_hz": 240.0,
            "aggregate_stats": {"count": 40, "geomean": 30.0, "median": 30.0, "p95": 35.0, "stddev": 1.8},
            "aggregate_display_framerate_stats": {
                "source": "display",
                "count": 3000,
                "avg_fps": 120.0,
                "avg_ft_ms": 8.33,
                "median_ft_ms": 8.0,
                "p99_ft_ms": 10.0,
            },
        }
        cards_21 = {c["key"]: c for c in build_case_kpi_cards(data, laft_preset="balanced")}
        laft_c = cards_21["laft"]
        self.assertTrue(laft_c["available"])
        self.assertEqual(laft_c["source_tag"], "HW E2E")
        self.assertEqual(laft_c["preset_short"], "2:1")
        # FT_eff = 0.7*8 + 0.3*10 = 8.60; L_eff = 0.7*30 + 0.3*35 = 31.50; LAFT = 8.60 + 0.5*31.50 = 24.35
        self.assertEqual(laft_c["primary_value"], "24.35 ms")
        self.assertIn("FT 8.60 ms", laft_c["secondary_lines"][0])
        self.assertIn("+ 15.75 ms", laft_c["secondary_lines"][1])
        self.assertNotIn("LAFT =", laft_c["tooltip"])
        self.assertNotIn("[", laft_c["tooltip"])
        self.assertEqual(laft_c["tooltip_model"]["footer"], "Lower is better · 70/30 Med/Tail blend")
        for key in KPI_CARD_ORDER:
            self.assertIn("tooltip_model", cards_21[key])
            self.assertIn("rows", cards_21[key]["tooltip_model"])

        # Missing Display FT -> clean degradation to "Needs Display FT + Latency"
        osltt_only = {
            "runs": [{"id": 2, "has_osltt": True}],
            "case_primary_metric": "osltt_stock_ms",
            "aggregate_stats": {"count": 30, "geomean": 20.0, "median": 20.0, "p95": 23.0},
        }
        laft_missing = {c["key"]: c for c in build_case_kpi_cards(osltt_only)}["laft"]
        self.assertFalse(laft_missing["available"])
        self.assertEqual(laft_missing["primary_value"], "—")
        self.assertEqual(laft_missing["secondary_lines"], ["Needs Display FT + Latency"])

        # Group View metric spec & extraction
        g_spec = resolve_group_view_metric_spec("laft", laft_preset="balanced")
        self.assertFalse(g_spec["higher_is_better"])
        self.assertFalse(g_spec["positive_delta_is_good"])
        tc_stub = {
            "id": 10,
            "stats": {"count": 30, "geomean": 30.0, "median": 30.0, "p95": 35.0},
            "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT"},
            "avg_disp_ms": 8.0,
            "p99_disp_ms": 10.0,
            "tested_refresh_rate_hz": 240.0,
        }
        g_val = extract_case_group_metric(tc_stub, "laft", laft_preset="balanced")
        self.assertAlmostEqual(g_val["value"], 24.35, places=2)
        self.assertEqual(g_val["latency_source"], "hw_e2e")

    def test_pareto_metrics_polarity_hull_and_mixed_source_guard(self) -> None:
        for mk in ("laft_ms", "effective_display_ft_ms", "effective_latency_ms"):
            self.assertIn(mk, PARETO_AXIS_METRICS)
            self.assertFalse(PARETO_AXIS_METRICS[mk]["higher_is_better"])
            self.assertEqual(PARETO_AXIS_METRICS[mk]["direction"], "lower")

        c1 = {
            "id": 1,
            "tested_app": "Cyberpunk 2077",
            "stats": compute_latency_stats([20.0, 21.0, 22.0, 23.0]),
            "stage_stats": {"END_TO_END": compute_latency_stats([20.0, 21.0, 22.0, 23.0])},
            "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT"},
            "avg_disp_ms": 8.0,
            "p99_disp_ms": 9.5,
            "avg_gpu_power_w": 220.0,
            "tested_refresh_rate_hz": 240.0,
        }
        c2 = {
            "id": 2,
            "tested_app": "Cyberpunk 2077",
            "stats": compute_latency_stats([32.0, 34.0, 36.0, 38.0]),
            "stage_stats": {"END_TO_END": compute_latency_stats([32.0, 34.0, 36.0, 38.0])},
            "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT"},
            "avg_disp_ms": 12.0,
            "p99_disp_ms": 15.0,
            "avg_gpu_power_w": 310.0,
            "tested_refresh_rate_hz": 240.0,
        }
        c_sw_only = {
            "id": 3,
            "tested_app": "Cyberpunk 2077",
            "stats": compute_latency_stats([14.0, 15.0, 16.0]),
            "stage_stats": {"PC_LATENCY": compute_latency_stats([14.0, 15.0, 16.0])},
            "latency_source": {"measurement_class": "SOFTWARE_ESTIMATE"},
            "avg_disp_ms": 8.0,
            "p99_disp_ms": 9.5,
            "avg_gpu_power_w": 210.0,
            "tested_refresh_rate_hz": 240.0,
        }

        # Lower LAFT + lower GPU Power (#1) dominates higher LAFT + higher GPU Power (#2)
        m1 = extract_case_pareto_metrics(c1, latency_stage="END_TO_END", laft_preset="balanced")
        m2 = extract_case_pareto_metrics(c2, latency_stage="END_TO_END", laft_preset="balanced")
        assert m1["laft_ms"] is not None and m2["laft_ms"] is not None
        self.assertLess(m1["laft_ms"], m2["laft_ms"])
        res = compute_pareto_frontier_2d(
            [(1, m1["laft_ms"], m1["gpu_power_w"]), (2, m2["laft_ms"], m2["gpu_power_w"])],
            x_dir=PARETO_AXIS_METRICS["laft_ms"]["direction"],
            y_dir=PARETO_AXIS_METRICS["gpu_power_w"]["direction"],
        )
        self.assertEqual(res.frontier_ids, [1])
        self.assertEqual(res.dominated_by, {2: 1})

        # Mixed HW E2E + SW-only in AUTO mode locks onto HW E2E and flags excluded SW-only count
        eff_stage, src_lbl, excl_cnt = resolve_pareto_laft_latency_stage([c1, c2, c_sw_only], "AUTO")
        self.assertEqual(eff_stage, "END_TO_END")
        self.assertEqual(src_lbl, "HW E2E")
        self.assertEqual(excl_cnt, 1)

        # Rich Pareto point tooltip includes LAFT, FT_eff (ms & FPS), and L_eff
        tip = build_pareto_point_tooltip(c1, m1, laft_preset="balanced", latency_stage="END_TO_END")
        self.assertIn("LAFT (2:1, HW E2E):", tip)
        self.assertIn("FT_eff:", tip)
        self.assertIn("FPS)", tip)
        self.assertIn("L_eff:", tip)

    def test_laft_iso_contours_linear_and_curved_and_matplotlib_render(self) -> None:
        self.assertTrue(is_laft_contour_pair("effective_display_ft_ms", "effective_latency_ms"))
        self.assertTrue(is_laft_contour_pair("effective_fps", "latency_geomean_ms"))
        self.assertFalse(is_laft_contour_pair("gpu_power_w", "laft_ms"))

        # 1. Linear contours on (Effective Display FT, Effective Latency)
        lin = generate_laft_iso_contours(
            "effective_display_ft_ms",
            "effective_latency_ms",
            (4.0, 20.0),
            (10.0, 60.0),
            w=0.5,
            anchor_laft_ms=25.0,
            num_levels=5,
        )
        self.assertGreaterEqual(len(lin), 2)
        self.assertTrue(any(c["is_baseline"] for c in lin))
        for c in lin:
            self.assertTrue(c["exact_axes"])
            self.assertGreaterEqual(len(c["points"]), 2)
            for x, y in c["points"]:
                self.assertTrue(math.isfinite(x) and math.isfinite(y))
                self.assertGreaterEqual(x, 4.0 - 1e-6)
                self.assertLessEqual(x, 20.0 + 1e-6)
                self.assertGreaterEqual(y, 10.0 - 1e-6)
                self.assertLessEqual(y, 60.0 + 1e-6)
                # Verify exact LAFT equation: FT + w * L == laft_ms
                self.assertAlmostEqual(x + 0.5 * y, c["laft_ms"], places=2)

        # 2. Curved contours on (Effective FPS, E2E Latency)
        crv = generate_laft_iso_contours(
            "effective_fps",
            "latency_geomean_ms",
            (40.0, 260.0),
            (10.0, 60.0),
            w=0.5,
            anchor_laft_ms=28.0,
            num_levels=5,
        )
        self.assertGreaterEqual(len(crv), 2)
        self.assertTrue(any(c["is_baseline"] for c in crv))
        for c in crv:
            self.assertFalse(c["exact_axes"])
            self.assertGreaterEqual(len(c["points"]), 4)
            for x, y in c["points"]:
                self.assertTrue(math.isfinite(x) and math.isfinite(y))
                self.assertGreaterEqual(x, 40.0 - 1e-6)
                self.assertLessEqual(x, 260.0 + 1e-6)
                self.assertGreaterEqual(y, 10.0 - 1e-6)
                self.assertLessEqual(y, 60.0 + 1e-6)
                self.assertAlmostEqual((1000.0 / x) + 0.5 * y, c["laft_ms"], places=2)

        # 3. Matplotlib Pareto render smoke test (LAFT axis + FPS-vs-Latency with iso-contours ON)
        cases = [
            {
                "id": 1,
                "tested_app": "Cyberpunk 2077",
                "fg_technology": None,
                "is_baseline": True,
                "stats": compute_latency_stats([16.0, 17.0, 18.0, 19.0]),
                "stage_stats": {"END_TO_END": compute_latency_stats([16.0, 17.0, 18.0, 19.0])},
                "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT"},
                "avg_disp_ms": 16.6,
                "p99_disp_ms": 18.0,
                "avg_gpu_power_w": 250.0,
                "display_model": "PG32UCDM",
                "tested_refresh_rate_hz": 240.0,
                "run_count": 3,
            },
            {
                "id": 2,
                "tested_app": "Cyberpunk 2077",
                "fg_technology": "DLSS-FG",
                "fg_mode": "FIXED",
                "fg_multiplier": 2.0,
                "is_baseline": False,
                "stats": compute_latency_stats([28.0, 30.0, 32.0, 34.0]),
                "stage_stats": {"END_TO_END": compute_latency_stats([28.0, 30.0, 32.0, 34.0])},
                "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT"},
                "avg_disp_ms": 8.3,
                "p99_disp_ms": 9.4,
                "avg_gpu_power_w": 290.0,
                "display_model": "PG32UCDM",
                "tested_refresh_rate_hz": 240.0,
                "run_count": 3,
            },
        ]
        for cfg in (
            ChartConfig(
                chart_type="pareto",
                title="LAFT vs Power",
                pareto_x_metric="laft_ms",
                pareto_y_metric="gpu_power_w",
                pareto_laft_preset="balanced",
            ),
            ChartConfig(
                chart_type="pareto",
                title="FPS vs Latency + Contours",
                pareto_x_metric="effective_fps",
                pareto_y_metric="latency_geomean_ms",
                pareto_laft_preset="smoothness_first",
                pareto_show_laft_contours=True,
            ),
        ):
            fig = Figure(figsize=figure_size("pareto", len(cases)), dpi=100)
            c_set, pills = build_grouped_subtitle_pills(cases, {}, cfg)
            draw_chart(fig, cases, c_set, pills, cfg)
            buf = io.BytesIO()
            fig.savefig(buf, format="svg")
            svg_txt = buf.getvalue().decode("utf-8")
            self.assertIn("<svg", svg_txt)
            self.assertIn("LAFT", svg_txt)


class TestLaftFallbackProvenanceAndTooltipModel(unittest.TestCase):
    def test_display_frametime_fallback_provenance_and_refresh_clamping(self) -> None:
        # 1. Raw samples -> is_avg_fallback == False
        raw_ft = compute_effective_display_frametime([8.0, 8.2, 8.5, 11.0], clamp_to_refresh=False)
        assert raw_ft is not None
        self.assertFalse(raw_ft["is_avg_fallback"])
        self.assertIsNotNone(raw_ft["ft_median_ms"])
        self.assertIsNotNone(raw_ft["ft_p99_ms"])

        # 2. Real pre-aggregated (median, p99) -> is_avg_fallback == False
        agg_ft = compute_effective_display_frametime(
            None, ft_median_ms=8.0, ft_p99_ms=10.5, clamp_to_refresh=False
        )
        assert agg_ft is not None
        self.assertFalse(agg_ft["is_avg_fallback"])
        self.assertAlmostEqual(agg_ft["ft_median_ms"], 8.0)
        self.assertAlmostEqual(agg_ft["ft_p99_ms"], 10.5)

        # 3. Legacy avg fallback without per-frame/P99 data -> is_avg_fallback == True
        fb_ft = compute_effective_display_frametime(
            None, ft_avg_fallback_ms=9.25, clamp_to_refresh=False
        )
        assert fb_ft is not None
        self.assertTrue(fb_ft["is_avg_fallback"])
        self.assertAlmostEqual(fb_ft["ft_eff_ms"], 9.25, places=6)
        self.assertAlmostEqual(fb_ft["ft_avg_ms"], 9.25, places=6)
        self.assertIsNone(fb_ft["ft_median_ms"])
        self.assertIsNone(fb_ft["ft_p99_ms"])
        self.assertFalse(fb_ft["refresh_clamped"])

        # 4. Legacy avg fallback still honors refresh-rate floor clamping
        hz = 120.0
        floor_ms = 1000.0 / hz
        fb_clamped = compute_effective_display_frametime(
            None, ft_avg_fallback_ms=4.0, refresh_hz=hz, clamp_to_refresh=True
        )
        assert fb_clamped is not None
        self.assertTrue(fb_clamped["is_avg_fallback"])
        self.assertTrue(fb_clamped["refresh_clamped"])
        self.assertEqual(fb_clamped["clamped_count"], 1)
        self.assertAlmostEqual(fb_clamped["ft_eff_ms"], floor_ms, places=5)
        self.assertAlmostEqual(fb_clamped["ft_avg_ms"], floor_ms, places=5)
        self.assertIsNone(fb_clamped["ft_median_ms"])
        self.assertIsNone(fb_clamped["ft_p99_ms"])

    def test_latency_fallback_provenance_and_compute_laft_propagation(self) -> None:
        raw_lat = compute_effective_latency([20.0, 21.0, 22.0, 25.0], latency_source="hw_e2e")
        assert raw_lat is not None
        self.assertFalse(raw_lat["is_avg_fallback"])

        agg_lat = compute_effective_latency(
            None, l_median_ms=25.0, l_p95_ms=30.0, latency_source="hw_e2e"
        )
        assert agg_lat is not None
        self.assertFalse(agg_lat["is_avg_fallback"])

        fb_lat = compute_effective_latency(
            None, l_avg_fallback_ms=27.5, latency_source="sw_pc"
        )
        assert fb_lat is not None
        self.assertTrue(fb_lat["is_avg_fallback"])
        self.assertAlmostEqual(fb_lat["l_eff_ms"], 27.5, places=6)
        self.assertAlmostEqual(fb_lat["l_avg_ms"], 27.5, places=6)
        self.assertIsNone(fb_lat["l_median_ms"])
        self.assertIsNone(fb_lat["l_p95_ms"])

        fb_ft = compute_effective_display_frametime(None, ft_avg_fallback_ms=8.5, clamp_to_refresh=False)
        real_ft = compute_effective_display_frametime(
            None, ft_median_ms=8.0, ft_p99_ms=10.0, clamp_to_refresh=False
        )

        laft_full = compute_laft(real_ft, agg_lat, preset="balanced")
        assert laft_full is not None
        self.assertFalse(laft_full["ft_is_avg_fallback"])
        self.assertFalse(laft_full["latency_is_avg_fallback"])

        laft_ft_fb = compute_laft(fb_ft, agg_lat, preset="balanced")
        assert laft_ft_fb is not None
        self.assertTrue(laft_ft_fb["ft_is_avg_fallback"])
        self.assertFalse(laft_ft_fb["latency_is_avg_fallback"])

        laft_both_fb = compute_laft(fb_ft, fb_lat, preset="balanced")
        assert laft_both_fb is not None
        self.assertTrue(laft_both_fb["ft_is_avg_fallback"])
        self.assertTrue(laft_both_fb["latency_is_avg_fallback"])

    def test_build_laft_tooltip_model_modern_and_legacy_fallback(self) -> None:
        # Modern capture with real tail percentiles
        ft_modern = compute_effective_display_frametime(
            None, ft_median_ms=8.0, ft_p99_ms=10.0, clamp_to_refresh=False
        )
        lat_modern = compute_effective_latency(
            None, l_median_ms=30.0, l_p95_ms=35.0, latency_source="hw_e2e"
        )
        laft_modern = compute_laft(ft_modern, lat_modern, preset="balanced")
        assert laft_modern is not None

        model = build_laft_tooltip_model(laft_modern)
        rows = model["rows"]
        self.assertEqual([r["label"] for r in rows], ["Eff. Frametime", "Eff. Latency", "Weighted Latency", "Source"])
        self.assertEqual(rows[0]["value"], "8.60 ms")
        self.assertEqual(rows[0]["detail"], "Med 8.00 · P99 10.00")
        self.assertEqual(rows[1]["value"], "31.50 ms")
        self.assertEqual(rows[1]["detail"], "Med 30.00 · P95 35.00")
        self.assertEqual(rows[2]["value"], "+15.75 ms")
        self.assertEqual(rows[2]["detail"], "× 0.50 · 2:1 Balanced")
        self.assertEqual(rows[3]["value"], "Hardware E2E (OSLTT)")
        self.assertIsNone(rows[3]["detail"])
        self.assertEqual(model["footer"], "Lower is better · 70/30 Med/Tail blend")

        # Confirm zero raw algebra or square brackets anywhere in the model
        all_text = " ".join(
            f"{r['label']} {r['value']} {r['detail'] or ''}" for r in rows
        ) + " " + model["footer"]
        self.assertNotIn("LAFT =", all_text)
        self.assertNotIn("[", all_text)
        self.assertNotIn("]", all_text)

        # Legacy capture missing P99 display frametime (and refresh-clamped)
        ft_legacy = compute_effective_display_frametime(
            None, ft_avg_fallback_ms=4.0, refresh_hz=120.0, clamp_to_refresh=True
        )
        laft_legacy = compute_laft(ft_legacy, lat_modern, preset="smoothness_first")
        assert laft_legacy is not None

        legacy_model = build_laft_tooltip_model(laft_legacy)
        l_rows = legacy_model["rows"]
        self.assertEqual(l_rows[0]["value"], "8.33 ms")
        self.assertEqual(l_rows[0]["detail"], "(avg fallback) · Hz-clamped")
        self.assertEqual(l_rows[1]["detail"], "Med 30.00 · P95 35.00")
        self.assertEqual(l_rows[2]["detail"], "× 0.33 · 3:1 Smoothness-First")
        self.assertEqual(legacy_model["footer"], "Lower is better · Legacy avg fallback (no tail samples)")

        # End-to-end Workbench KPI card with legacy summary-only display frametime (avg_ft_ms only)
        legacy_case_data = {
            "runs": [{"id": 99, "has_osltt": False}],
            "case_primary_metric": "pm_pc_latency_ms",
            "aggregate_stats": {"count": 50, "geomean": 24.0, "median": 24.0, "p95": 28.0},
            "aggregate_display_framerate_stats": {
                "source": "display",
                "is_full_frame": False,
                "count": 0,
                "avg_fps": 125.0,
                "avg_ft_ms": 8.0,
            },
        }
        cards = {c["key"]: c for c in build_case_kpi_cards(legacy_case_data, laft_preset="balanced")}
        laft_card = cards["laft"]
        self.assertTrue(laft_card["available"])
        self.assertTrue(laft_card["laft"]["ft_is_avg_fallback"])
        self.assertFalse(laft_card["laft"]["latency_is_avg_fallback"])
        self.assertEqual(laft_card["tooltip_model"]["rows"][0]["detail"], "(avg fallback)")
        self.assertEqual(laft_card["tooltip_model"]["rows"][3]["value"], "Software PC (PresentMon)")
        self.assertEqual(
            laft_card["tooltip_model"]["footer"],
            "Lower is better · Legacy avg fallback (no tail samples)",
        )


if __name__ == "__main__":
    unittest.main()
