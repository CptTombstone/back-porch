from __future__ import annotations

import unittest

from analysis.pareto import compute_pareto_frontier
from stats import compute_latency_stats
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


if __name__ == "__main__":
    unittest.main()
