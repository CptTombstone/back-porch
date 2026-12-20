from __future__ import annotations

import io
import logging
import unittest
import warnings

from matplotlib.figure import Figure

from analysis.pareto import (
    PARETO_AXIS_METRICS,
    compute_pareto_frontier,
    compute_pareto_frontier_2d,
    compute_pareto_frontier_3d,
    compute_weighted_scores,
    extract_case_pareto_metrics,
    format_pareto_metric,
)
from stats import compute_latency_stats
from ui.chart_renderers import (
    ChartConfig,
    build_grouped_subtitle_pills,
    compute_auto_y_limits,
    draw_chart,
    figure_size,
)
from ui.echart_helpers import (
    build_group_range_option,
    build_group_tradeoff_option,
    echart_palette,
)


class TestParetoFrontier(unittest.TestCase):
    def test_empty_and_single_point(self) -> None:
        empty = compute_pareto_frontier([], maximize_x=True)
        self.assertEqual(empty.frontier_ids, [])
        self.assertEqual(empty.dominated_by, {})

        single_fps = compute_pareto_frontier([(42, 120.0, 24.5)], maximize_x=True)
        self.assertEqual(single_fps.frontier_ids, [42])
        self.assertEqual(single_fps.dominated_by, {})

        single_pwr = compute_pareto_frontier([(42, 210.0, 24.5)], maximize_x=False)
        self.assertEqual(single_pwr.frontier_ids, [42])
        self.assertEqual(single_pwr.dominated_by, {})

    def test_maximize_x_effective_fps(self) -> None:
        # Higher FPS and lower Latency are better.
        points = [
            (1, 60.0, 15.0),   # Frontier: lowest latency
            (2, 120.0, 22.0),  # Frontier: mid FPS / mid latency
            (3, 240.0, 30.0),  # Frontier: highest FPS
            (4, 110.0, 26.0),  # Dominated by #2 (higher FPS, lower latency)
            (5, 200.0, 35.0),  # Dominated by #3 (higher FPS, lower latency)
            (6, 60.0, 20.0),   # Dominated by #1 (same FPS, strictly lower latency)
        ]
        res = compute_pareto_frontier(points, maximize_x=True)
        self.assertEqual(res.frontier_ids, [1, 2, 3])
        self.assertEqual(res.dominated_by[4], 2)
        self.assertEqual(res.dominated_by[5], 3)
        self.assertEqual(res.dominated_by[6], 1)

    def test_minimize_x_gpu_power(self) -> None:
        # Lower GPU Power (W) and lower Latency are better.
        points = [
            (10, 120.0, 42.0),  # Frontier: lowest power
            (11, 200.0, 28.0),  # Frontier: balanced
            (12, 320.0, 19.0),  # Frontier: lowest latency
            (13, 230.0, 31.0),  # Dominated by #11 (lower power, lower latency)
            (14, 350.0, 22.0),  # Dominated by #12 (lower power, lower latency)
            (15, 200.0, 35.0),  # Dominated by #11 (same power, strictly lower latency)
        ]
        res = compute_pareto_frontier(points, maximize_x=False)
        self.assertEqual(res.frontier_ids, [10, 11, 12])
        self.assertEqual(res.dominated_by[13], 11)
        self.assertEqual(res.dominated_by[14], 12)
        self.assertEqual(res.dominated_by[15], 11)

    def test_exact_ties_both_remain_pareto_optimal(self) -> None:
        points = [
            (101, 180.0, 25.0),
            (102, 180.0, 25.0),  # Exact tie with #101 -> neither dominates the other
            (103, 170.0, 28.0),  # Dominated by both #101 and #102
        ]
        res = compute_pareto_frontier(points, maximize_x=True)
        self.assertEqual(res.frontier_ids, [101, 102])
        self.assertIn(res.dominated_by[103], (101, 102))

    def test_partial_ties_strict_dominance(self) -> None:
        # Same Y, better X -> dominates
        fps_tie_y = compute_pareto_frontier([(1, 100.0, 25.0), (2, 150.0, 25.0)], maximize_x=True)
        self.assertEqual(fps_tie_y.frontier_ids, [2])
        self.assertEqual(fps_tie_y.dominated_by, {1: 2})

        pwr_tie_y = compute_pareto_frontier([(1, 200.0, 25.0), (2, 150.0, 25.0)], maximize_x=False)
        self.assertEqual(pwr_tie_y.frontier_ids, [2])
        self.assertEqual(pwr_tie_y.dominated_by, {1: 2})

    def test_closest_dominator_chosen_when_multiple_dominate(self) -> None:
        # Both #1 (120 FPS, 20 ms) and #2 (240 FPS, 25 ms) dominate #3 (110 FPS, 26 ms)
        # #1 is much closer to #3 in normalized (FPS, Latency) space.
        points = [
            (1, 120.0, 20.0),
            (2, 240.0, 25.0),
            (3, 110.0, 26.0),
        ]
        res = compute_pareto_frontier(points, maximize_x=True)
        self.assertEqual(res.frontier_ids, [1, 2])
        self.assertEqual(res.dominated_by[3], 1)

    def test_tuple_unpacking_and_non_finite_filtering(self) -> None:
        frontier_ids, dominated_by = compute_pareto_frontier(
            [(1, 100.0, 20.0), (2, float("nan"), 15.0), (3, 90.0, 25.0)],
            maximize_x=True,
        )
        self.assertEqual(frontier_ids, [1])
        self.assertEqual(dominated_by, {3: 1})

    def test_group_range_and_tradeoff_echart_builders(self) -> None:
        st1 = compute_latency_stats([14.0, 15.0, 15.5, 16.0, 17.5])
        st2 = compute_latency_stats([22.0, 24.0, 25.0, 26.5, 29.0])
        st3 = compute_latency_stats([26.0, 28.0, 30.0, 31.0, 35.0])
        self.assertIsNotNone(st1["p5"])
        self.assertLessEqual(st1["min"], st1["p5"])
        self.assertLessEqual(st1["p5"], st1["p95"])

        cases = [
            {"id": 1, "stats": st1, "avg_disp_ms": 1000.0 / 60.0, "avg_gpu_power_w": 180.0},
            {"id": 2, "stats": st2, "avg_disp_ms": 1000.0 / 180.0, "avg_gpu_power_w": 240.0},
            {"id": 3, "stats": st3, "avg_disp_ms": 1000.0 / 140.0, "avg_gpu_power_w": None},
        ]
        labels = ["#1 Baseline", "#2 LSFG X3", "#3 LSFG X2"]
        labels_by_id = {1: labels[0], 2: labels[1], 3: labels[2]}
        colors_by_id = {1: "#78909C", 2: "#FFFF00", 3: "#76B900"}

        for dark in (True, False):
            pal = echart_palette(dark=dark)
            rng_opt = build_group_range_option(cases, labels, pal, [colors_by_id[c["id"]] for c in cases])
            self.assertEqual(len(rng_opt["series"]), 2)
            self.assertEqual(rng_opt["series"][1]["symbol"], "diamond")
            if not dark:
                # LSFG yellow softened on light backgrounds
                self.assertEqual(rng_opt["series"][1]["data"][1]["itemStyle"]["color"], "#B5A400")

            tf_fps = build_group_tradeoff_option(cases, labels_by_id, pal, colors_by_id, x_metric="fps")
            self.assertIsNotNone(tf_fps["option"])
            self.assertEqual(tf_fps["plotted_count"], 3)
            self.assertEqual(tf_fps["omitted_count"], 0)
            self.assertEqual(tf_fps["frontier_ids"], [1, 2])
            self.assertEqual(tf_fps["dominated_by"], {3: 2})
            self.assertIn("Best: High FPS", tf_fps["option"]["graphic"][0]["style"]["text"])

            tf_pwr = build_group_tradeoff_option(cases, labels_by_id, pal, colors_by_id, x_metric="gpu_power_w")
            self.assertIsNotNone(tf_pwr["option"])
            self.assertEqual(tf_pwr["plotted_count"], 2)
            self.assertEqual(tf_pwr["omitted_count"], 1)
            self.assertEqual(tf_pwr["frontier_ids"], [1])
            self.assertEqual(tf_pwr["dominated_by"], {2: 1})
            self.assertIn("Best: Low Power", tf_pwr["option"]["graphic"][0]["style"]["text"])

    def test_pareto_2d_all_four_directions(self) -> None:
        # 1. higher X, lower Y (e.g., Effective FPS vs Latency)
        pts = [(1, 60.0, 12.0), (2, 180.0, 20.0), (3, 120.0, 24.0)]
        r_hl = compute_pareto_frontier_2d(pts, x_dir="higher", y_dir="lower")
        self.assertEqual(r_hl.frontier_ids, [1, 2])
        self.assertEqual(r_hl.dominated_by, {3: 2})

        # 2. lower X, lower Y (e.g., GPU Power vs Latency)
        pts_ll = [(1, 100.0, 25.0), (2, 200.0, 15.0), (3, 220.0, 20.0)]
        r_ll = compute_pareto_frontier_2d(pts_ll, x_dir="lower", y_dir="lower")
        self.assertEqual(r_ll.frontier_ids, [1, 2])
        self.assertEqual(r_ll.dominated_by, {3: 2})

        # 3. higher X, higher Y (e.g., Effective FPS vs Weighted Score)
        pts_hh = [(1, 120.0, 90.0), (2, 240.0, 80.0), (3, 180.0, 75.0)]
        r_hh = compute_pareto_frontier_2d(pts_hh, x_dir="higher", y_dir="higher")
        self.assertEqual(r_hh.frontier_ids, [1, 2])
        self.assertEqual(r_hh.dominated_by, {3: 2})

        # 4. lower X, higher Y (e.g., GPU Power vs FPS/Watt)
        pts_lh = [(1, 120.0, 2.5), (2, 200.0, 3.2), (3, 210.0, 2.8)]
        r_lh = compute_pareto_frontier_2d(pts_lh, x_dir="lower", y_dir="higher")
        self.assertEqual(r_lh.frontier_ids, [1, 2])
        self.assertEqual(r_lh.dominated_by, {3: 2})

        with self.assertRaises(ValueError):
            compute_pareto_frontier_2d(pts, x_dir="sideways", y_dir="lower")
        with self.assertRaises(ValueError):
            compute_pareto_frontier_2d(pts, x_dir="higher", y_dir="diagonal")

    def test_pareto_3d_preserves_low_power_optimal_case(self) -> None:
        # Case #1: 60 FPS, 11 ms, 180 W -> 2D & 3D optimal
        # Case #2: 240 FPS, 20 ms, 320 W -> 2D & 3D optimal
        # Case #3: 180 FPS, 22 ms, 110 W -> Dominated in 2D FPS-vs-Latency by #2,
        #          but 3D-optimal because its 110 W GPU power beats both #1 and #2!
        # Case #4: 180 FPS, 25 ms, 340 W -> Dominated in 3D by #2 (more FPS, less latency, less power)
        # Case #5: missing GPU power -> excluded from 3D frontier
        cases = [
            {"id": 1, "stats": compute_latency_stats([10.5, 11.0, 11.5]), "avg_disp_ms": 1000.0 / 60.0, "avg_gpu_power_w": 180.0},
            {"id": 2, "stats": compute_latency_stats([19.5, 20.0, 20.5]), "avg_disp_ms": 1000.0 / 240.0, "avg_gpu_power_w": 320.0},
            {"id": 3, "stats": compute_latency_stats([21.5, 22.0, 22.5]), "avg_disp_ms": 1000.0 / 180.0, "avg_gpu_power_w": 110.0},
            {"id": 4, "stats": compute_latency_stats([24.5, 25.0, 25.5]), "avg_disp_ms": 1000.0 / 180.0, "avg_gpu_power_w": 340.0},
            {"id": 5, "stats": compute_latency_stats([15.0, 15.5, 16.0]), "avg_disp_ms": 1000.0 / 120.0, "avg_gpu_power_w": None},
        ]
        f2d = compute_pareto_frontier_2d(
            [(c["id"], extract_case_pareto_metrics(c)["effective_fps"], extract_case_pareto_metrics(c)["latency_geomean_ms"]) for c in cases[:4]],
            x_dir="higher",
            y_dir="lower",
        )
        self.assertEqual(f2d.frontier_ids, [1, 2])
        self.assertIn(3, f2d.dominated_by)

        f3d = compute_pareto_frontier_3d(cases)
        self.assertEqual(f3d, {1, 2, 3})
        self.assertNotIn(4, f3d)
        self.assertNotIn(5, f3d)

    def test_weighted_scores_normalization_and_edge_cases(self) -> None:
        # Case #1: lowest latency, lowest FPS, lowest power
        # Case #2: highest latency, highest FPS, highest power
        cases = [
            {"id": 1, "stats": compute_latency_stats([10.0, 10.0, 10.0]), "avg_disp_ms": 1000.0 / 60.0, "avg_gpu_power_w": 100.0},
            {"id": 2, "stats": compute_latency_stats([30.0, 30.0, 30.0]), "avg_disp_ms": 1000.0 / 240.0, "avg_gpu_power_w": 300.0},
        ]
        # Pure latency preference -> Case #1 = 100, Case #2 = 0
        s_lat = compute_weighted_scores(cases, w_latency=100, w_fps=0, w_power=0)
        self.assertAlmostEqual(s_lat[1], 100.0, places=4)
        self.assertAlmostEqual(s_lat[2], 0.0, places=4)

        # Default 50/35/15 -> Case #1 gets (0.50*1 + 0.35*0 + 0.15*1)*100 = 65.0; Case #2 gets 35.0
        s_def = compute_weighted_scores(cases, w_latency=50, w_fps=35, w_power=15)
        self.assertAlmostEqual(s_def[1], 65.0, places=4)
        self.assertAlmostEqual(s_def[2], 35.0, places=4)

        # Zero-weight fallback behaves identically to default 50/35/15
        s_zero = compute_weighted_scores(cases, w_latency=0, w_fps=0, w_power=0)
        self.assertAlmostEqual(s_zero[1], 65.0, places=4)
        self.assertAlmostEqual(s_zero[2], 35.0, places=4)

        # Constant metric (zero spread on power) does not divide by zero and awards neutral 1.0
        const_pwr = [
            {"id": 1, "stats": compute_latency_stats([10.0, 10.0]), "avg_disp_ms": 1000.0 / 60.0, "avg_gpu_power_w": 200.0},
            {"id": 2, "stats": compute_latency_stats([20.0, 20.0]), "avg_disp_ms": 1000.0 / 120.0, "avg_gpu_power_w": 200.0},
        ]
        s_const = compute_weighted_scores(const_pwr, w_latency=50, w_fps=35, w_power=15)
        self.assertAlmostEqual(s_const[1], 65.0, places=4)  # 0.50*1 + 0.35*0 + 0.15*1
        self.assertAlmostEqual(s_const[2], 50.0, places=4)  # 0.50*0 + 0.35*1 + 0.15*1

        # Missing power re-normalizes across available dimensions cleanly
        missing_pwr = [
            {"id": 1, "stats": compute_latency_stats([10.0, 10.0]), "avg_disp_ms": 1000.0 / 60.0, "avg_gpu_power_w": None},
            {"id": 2, "stats": compute_latency_stats([20.0, 20.0]), "avg_disp_ms": 1000.0 / 120.0, "avg_gpu_power_w": 200.0},
        ]
        s_miss = compute_weighted_scores(missing_pwr, w_latency=50, w_fps=50, w_power=50)
        self.assertIsNotNone(s_miss[1])
        self.assertAlmostEqual(s_miss[1], 50.0, places=4)  # 50/(50+50) * 1.0 + 50/(50+50) * 0.0

        # Case with no metrics at all yields None
        empty_case = [{"id": 99, "stats": {}, "avg_disp_ms": None, "avg_gpu_power_w": None}]
        self.assertIsNone(compute_weighted_scores(empty_case)[99])

    def test_extract_case_pareto_metrics_and_formatting(self) -> None:
        tc = {
            "id": 10,
            "stats": compute_latency_stats([20.0, 22.0, 24.0, 26.0, 30.0]),
            "stage_stats": {
                "PC_LATENCY": compute_latency_stats([12.0, 13.0, 14.0]),
            },
            "avg_disp_ms": 1000.0 / 240.0,
            "avg_gpu_power_w": 120.0,
        }
        m_auto = extract_case_pareto_metrics(tc)
        self.assertAlmostEqual(m_auto["effective_fps"], 240.0, places=4)
        self.assertAlmostEqual(m_auto["fps_per_watt"], 2.0, places=4)
        self.assertIsNotNone(m_auto["latency_p95_ms"])
        self.assertIsNotNone(m_auto["latency_stddev_ms"])

        m_sw = extract_case_pareto_metrics(tc, latency_stage="PC_LATENCY")
        self.assertLess(m_sw["latency_geomean_ms"], m_auto["latency_geomean_ms"])

        self.assertEqual(format_pareto_metric(138.2, "gpu_power_w"), "138W")
        self.assertEqual(format_pareto_metric(480.0, "effective_fps"), "480 FPS")
        self.assertEqual(format_pareto_metric(None, "effective_fps"), "n/a")
        self.assertIn("weighted_score", PARETO_AXIS_METRICS)

    def test_chart_studio_pareto_renderer_modes_and_exports(self) -> None:
        base_fields = {
            "tested_app": "Aperture Grille BtW",
            "tested_framerate_cap": 60,
            "tested_framerate_cap_provider": "APP",
            "display_model": "LG 27GX790B",
            "tested_refresh_rate_hz": 540,
            "tested_resolution_w": 2560,
            "tested_resolution_h": 1440,
            "tested_vrr": "ON",
            "tested_vsync_condition": "OFF",
        }
        cases = [
            {
                **base_fields,
                "id": 1,
                "fg_technology": None,
                "fg_mode": None,
                "fg_multiplier": None,
                "stats": compute_latency_stats([10.8, 11.2, 11.4, 11.7, 12.1]),
                "avg_disp_ms": 1000.0 / 60.0,
                "avg_gpu_power_w": 95.0,
            },
            {
                **base_fields,
                "id": 2,
                "fg_technology": "LSFG",
                "fg_app_version": "3.2.2",
                "fg_model_version": "3.1",
                "fg_mode": "FIXED",
                "fg_multiplier": 2.0,
                "stats": compute_latency_stats([26.0, 27.1, 27.5, 28.0, 29.0]),
                "avg_disp_ms": 1000.0 / 120.0,
                "avg_gpu_power_w": 115.0,
            },
            {
                **base_fields,
                "id": 3,
                "fg_technology": "LSFG",
                "fg_app_version": "3.3.0",
                "fg_model_version": "4.0",
                "fg_mode": "FIXED",
                "fg_multiplier": 4.0,
                "stats": compute_latency_stats([20.2, 21.0, 21.4, 22.1, 22.8]),
                "avg_disp_ms": 1000.0 / 240.0,
                "avg_gpu_power_w": 128.0,
            },
            {
                **base_fields,
                "id": 4,
                "fg_technology": "LSFG",
                "fg_app_version": "3.3.0",
                "fg_model_version": "4.0",
                "fg_mode": "FIXED",
                "fg_multiplier": 8.0,
                "stats": compute_latency_stats([18.1, 18.8, 19.0, 19.4, 20.1]),
                "avg_disp_ms": 1000.0 / 480.0,
                "avg_gpu_power_w": 138.0,
            },
            {
                **base_fields,
                "id": 5,
                "fg_technology": "LSFG",
                "fg_app_version": "3.2.2",
                "fg_model_version": "3.1",
                "fg_mode": "FIXED",
                "fg_multiplier": 6.0,
                "stats": compute_latency_stats([24.0, 25.0, 25.5]),
                "avg_disp_ms": None,  # Missing FPS telemetry -> cleanly omitted with footer note
                "avg_gpu_power_w": None,
            },
        ]

        ref_data: dict[str, list[dict]] = {}
        combos = [
            (True, "effective_fps", "latency_geomean_ms", "none", "off", "ci95", "comfortable"),
            (False, "effective_fps", "latency_geomean_ms", "gpu_power_w", "frontier", "ci95", "compact"),
            (True, "effective_fps", "latency_geomean_ms", "none", "all", "both", "comfortable"),
            (True, "fps_per_watt", "weighted_score", "weighted_score", "all", "sd", "comfortable"),
            (False, "gpu_power_w", "latency_p95_ms", "pareto_3d", "frontier", "ci95", "comfortable"),
        ]
        for dark, x_m, y_m, dim3, err_b, err_t, dens in combos:
            cfg = ChartConfig(
                chart_type="pareto",
                title="Pareto Trade-off Test",
                dark_mode=dark,
                pareto_x_metric=x_m,
                pareto_y_metric=y_m,
                pareto_third_dim=dim3,
                pareto_error_bars=err_b,
                pareto_error_bar_type=err_t,
                ui_density=dens,
            )
            c_set, pills = build_grouped_subtitle_pills(cases, ref_data, cfg)
            auto_lims = compute_auto_y_limits(cases, c_set, cfg)
            self.assertIsNotNone(auto_lims)
            self.assertLess(auto_lims[0], auto_lims[1])

            fm_logger = logging.getLogger("matplotlib.font_manager")
            fm_records: list[logging.LogRecord] = []

            class _Cap(logging.Handler):
                def emit(self, record: logging.LogRecord) -> None:
                    fm_records.append(record)

            cap_h = _Cap(level=logging.WARNING)
            fm_logger.addHandler(cap_h)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fig = Figure(figsize=figure_size("pareto", len(cases)), dpi=150)
                    draw_chart(fig, cases, c_set, pills, cfg)

                    png_buf = io.BytesIO()
                    fig.savefig(png_buf, format="png", dpi=150, facecolor=fig.get_facecolor())
                    self.assertGreater(len(png_buf.getvalue()), 2000)

                    svg_buf = io.BytesIO()
                    fig.savefig(svg_buf, format="svg", facecolor=fig.get_facecolor())
                    self.assertIn(b"<svg", svg_buf.getvalue())
                    self.assertIn(b"RobotoCondensed", svg_buf.getvalue())
            finally:
                fm_logger.removeHandler(cap_h)

            font_warns = [w for w in caught if "font" in str(w.message).lower() or "glyph" in str(w.message).lower()]
            self.assertEqual(font_warns, [], f"Unexpected font warnings: {[str(w.message) for w in font_warns]}")
            self.assertEqual(
                [r.getMessage() for r in fm_records],
                [],
                f"Unexpected matplotlib.font_manager logs: {[r.getMessage() for r in fm_records]}",
            )


if __name__ == "__main__":
    unittest.main()
