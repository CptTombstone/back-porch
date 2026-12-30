from __future__ import annotations

import unittest

from analysis.metrics import get_metric_spec
from ui.workbench_helpers import (
    build_consistency_layout_state,
    build_pairwise_matrix,
    partition_run_metadata,
    render_pairwise_matrix_html,
)
from stats import compute_run_consistency


class TestPartitionRunMetadata(unittest.TestCase):
    def test_hoists_shared_fields_and_keeps_varying_and_same_session_flags(self) -> None:
        runs = [
            {
                "id": 1,
                "title": "Run 1",
                "file_name": "run1.csv",
                "game_pid": 3464,
                "game_exe": "StarCitizen.exe",
                "run_environment": {"gpu_driver_version": "621.47", "display_refresh_hz": 165.0},
                "sc_telemetry": {
                    "shard_id": "pub_use1b_101",
                    "location_hierarchy": "Stanton > Hurston",
                    "vehicle_name": "Anvil F7A Hornet Mk II",
                    "debug_info_enabled": 1,
                    "server_fps_avg": 24.5,
                },
            },
            {
                "id": 2,
                "title": "Run 2",
                "file_name": "run2.csv",
                "game_pid": 3464,
                "game_exe": "StarCitizen.exe",
                "run_environment": {"gpu_driver_version": "621.47", "display_refresh_hz": 165.0},
                "sc_telemetry": {
                    "shard_id": "pub_use1b_101",
                    "location_hierarchy": "Stanton > Crusader > Security Post Kareah",
                    "vehicle_name": "Anvil F7A Hornet Mk II",
                    "debug_info_enabled": 1,
                    "server_fps_avg": 26.0,
                },
            },
            {
                "id": 3,
                "title": "Run 3",
                "file_name": "run3.csv",
                "game_pid": 9912,
                "game_exe": "StarCitizen.exe",
                "run_environment": {"gpu_driver_version": "621.47", "display_refresh_hz": 165.0},
                "sc_telemetry": {
                    "shard_id": "pub_use1b_101",
                    "location_hierarchy": "Stanton > Hurston",
                    "vehicle_name": "Anvil F7A Hornet Mk II",
                    "debug_info_enabled": 1,
                    "server_fps_avg": 25.0,
                },
            },
        ]

        part = partition_run_metadata(runs)
        self.assertEqual(part["shared"]["driver"], "Drv 621.47")
        self.assertEqual(part["shared"]["refresh"], "165Hz")
        self.assertEqual(part["shared"]["ship"], "Anvil F7A Hornet Mk II")
        self.assertIn("shard", part["shared"])
        self.assertNotIn("location", part["shared"])
        self.assertIn("Drv 621.47", part["shared_summary"])
        self.assertIn("165Hz", part["shared_summary"])
        self.assertIn("Anvil F7A Hornet Mk II", part["shared_summary"])

        # Runs 1 and 2 share PID 3464 -> Same Session flag emitted on both; Run 3 has unique PID -> no Same Session flag
        r1_keys = {b["key"]: b for b in part["per_run_varying"][0]}
        r2_keys = {b["key"]: b for b in part["per_run_varying"][1]}
        r3_keys = {b["key"]: b for b in part["per_run_varying"][2]}

        self.assertIn("same_session", r1_keys)
        self.assertEqual(r1_keys["same_session"]["label"], "Same Session · PID 3464")
        self.assertEqual(r1_keys["same_session"]["tone"], "warn")
        self.assertIn("same_session", r2_keys)
        self.assertNotIn("same_session", r3_keys)

        # Varying location stays per-run; hoisted driver/refresh/ship do NOT repeat in per-run pills
        self.assertEqual(r1_keys["location"]["label"], "Hurston")
        self.assertEqual(r2_keys["location"]["label"], "Security Post Kareah")
        self.assertEqual(r3_keys["location"]["label"], "Hurston")
        for rmap in (r1_keys, r2_keys, r3_keys):
            self.assertNotIn("driver", rmap)
            self.assertNotIn("refresh", rmap)
            self.assertNotIn("ship", rmap)

    def test_single_run_and_empty_and_missing_fields(self) -> None:
        empty = partition_run_metadata([])
        self.assertEqual(empty["shared"], {})
        self.assertEqual(empty["shared_summary"], "")
        self.assertEqual(empty["per_run_varying"], [])

        one = partition_run_metadata([
            {
                "id": 7,
                "title": "Run 1",
                "file_name": "capture_01.csv",
                "game_pid": 4001,
                "run_environment": {"gpu_driver_version": "572.83", "display_refresh_hz": 240},
            }
        ])
        self.assertEqual(one["shared"], {"driver": "Drv 572.83", "refresh": "240Hz"})
        self.assertEqual(one["shared_summary"], "Drv 572.83 · 240Hz")
        self.assertEqual(one["per_run_varying"], [[]])
        self.assertIn("PID 4001", one["per_run_tooltips"][0])
        self.assertIn("Drv 572.83", one["per_run_tooltips"][0])

        sparse = partition_run_metadata([{"id": 1}, {"id": 2}])
        self.assertEqual(sparse["shared"], {})
        self.assertEqual(sparse["shared_summary"], "")
        self.assertEqual(sparse["per_run_varying"], [[], []])


class TestBuildPairwiseMatrix(unittest.TestCase):
    def _make_runs(self, n: int) -> list[dict]:
        return [{"id": 100 + i, "title": f"Run {i + 1}"} for i in range(n)]

    def _make_pairs(self, runs: list[dict]) -> list[dict]:
        n = len(runs)
        pairs: list[dict] = []
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append({
                    "run_a_id": runs[i]["id"],
                    "run_b_id": runs[j]["id"],
                    "metric_id": "pm_fps_display",
                    "unit": "FPS",
                    "diff": float(j - i) * 0.5,
                    "p_raw": 0.002 if j == n - 1 else 0.4,
                    "p_adj": 0.01 if j == n - 1 else 0.8,
                })
        return pairs

    def test_triangle_mode_trimmed_geometry_and_diagonal_headers_for_2_4_and_16_runs(self) -> None:
        for n in (2, 4, 16):
            runs = self._make_runs(n)
            pairs = self._make_pairs(runs)
            mat = build_pairwise_matrix(runs, pairs, alpha=0.05, mode="triangle")

            self.assertEqual(mat["mode"], "triangle")
            self.assertEqual(mat["row_runs"], list(range(2, n + 1)))
            self.assertEqual(mat["row_labels"], [f"R{k}" for k in range(2, n + 1)])
            self.assertEqual(mat["col_runs"], list(range(1, n)))
            self.assertEqual(mat["col_labels"], [f"R{k}" for k in range(1, n)])
            # Zero empty R1 row or RN column
            self.assertNotIn("R1", mat["row_labels"])
            self.assertNotIn(f"R{n}", mat["col_labels"])
            self.assertEqual(len(mat["rows"]), n - 1)
            self.assertEqual(mat["total_pairs"], n * (n - 1) // 2)
            self.assertEqual(mat["significant_count"], n - 1)
            self.assertEqual(mat["unit"], "FPS")

            cell_cnt = 0
            diag_hdr_runs: list[int] = []
            empty_cnt = 0
            for r_idx, row_run in enumerate(mat["row_runs"]):
                self.assertEqual(len(mat["rows"][r_idx]), n - 1)
                for c_idx, col_run in enumerate(mat["col_runs"]):
                    cell = mat["rows"][r_idx][c_idx]
                    if col_run < row_run:
                        self.assertEqual(cell["kind"], "cell")
                        self.assertEqual(cell["row_run"], row_run)
                        self.assertEqual(cell["col_run"], col_run)
                        cell_cnt += 1
                    elif col_run == row_run:
                        self.assertEqual(cell["kind"], "col_header")
                        self.assertEqual(cell["run"], col_run)
                        self.assertEqual(cell["label"], f"R{col_run}")
                        diag_hdr_runs.append(col_run)
                    else:
                        self.assertEqual(cell["kind"], "empty")
                        empty_cnt += 1

            self.assertEqual(cell_cnt, n * (n - 1) // 2)
            self.assertEqual(diag_hdr_runs, list(range(2, n)))
            self.assertEqual(len(diag_hdr_runs), max(0, n - 2))
            self.assertEqual(empty_cnt, (n - 1) * (n - 1) - cell_cnt - len(diag_hdr_runs))

    def test_full_mode_mirror_antisymmetry_and_unique_significant_counts(self) -> None:
        runs = self._make_runs(5)
        pairs = self._make_pairs(runs)
        tri = build_pairwise_matrix(runs, pairs, alpha=0.05, mode="triangle")
        full = build_pairwise_matrix(runs, pairs, alpha=0.05, mode="full")

        self.assertEqual(full["mode"], "full")
        self.assertEqual(full["row_runs"], [1, 2, 3, 4, 5])
        self.assertEqual(full["col_runs"], [1, 2, 3, 4, 5])
        self.assertEqual(len(full["rows"]), 5)
        # Never double-count total or significant pairs in full mode
        self.assertEqual(full["total_pairs"], tri["total_pairs"])
        self.assertEqual(full["significant_count"], tri["significant_count"])
        self.assertEqual(full["significant_count"], 4)

        diag_cnt = 0
        for i in range(5):
            self.assertEqual(len(full["rows"][i]), 5)
            for j in range(5):
                cell = full["rows"][i][j]
                if i == j:
                    self.assertEqual(cell["kind"], "diag")
                    self.assertEqual(cell["run"], i + 1)
                    diag_cnt += 1
                else:
                    self.assertEqual(cell["kind"], "cell")
                    mirror = full["rows"][j][i]
                    self.assertAlmostEqual(cell["delta"], -mirror["delta"], places=9)
                    self.assertEqual(cell["p_adj"], mirror["p_adj"])
                    self.assertEqual(cell["p_raw"], mirror["p_raw"])
                    self.assertEqual(cell["significant"], mirror["significant"])
                    if cell["direction"] == "pos":
                        self.assertEqual(mirror["direction"], "neg")
                    elif cell["direction"] == "neg":
                        self.assertEqual(mirror["direction"], "pos")
        self.assertEqual(diag_cnt, 5)

    def test_sign_convention_row_minus_col_regardless_of_input_order(self) -> None:
        runs = self._make_runs(3)
        # True values: R1=150.0, R2=150.4 (+0.4 vs R1), R3=149.7 (-0.3 vs R1, -0.7 vs R2)
        # Provide (R1, R2) in normal stats.py order (diff = B - A = +0.4)
        # Provide (R3, R1) in REVERSED order (run_a=R3, run_b=R1, diff = value(R1) - value(R3) = +0.3 -> must flip to -0.3!)
        # Provide (R2, R3) in normal order (diff = -0.7)
        pairs = [
            {"run_a_id": 100, "run_b_id": 101, "metric_id": "pm_fps_display", "diff": 0.4, "p_raw": 0.001, "p_adj": 0.003},
            {"run_a_id": 102, "run_b_id": 100, "metric_id": "pm_fps_display", "diff": 0.3, "p_raw": 0.002, "p_adj": 0.006},
            {"run_a_id": 101, "run_b_id": 102, "metric_id": "pm_fps_display", "diff": -0.7, "p_raw": 0.25, "p_adj": 0.25},
        ]
        mat = build_pairwise_matrix(runs, pairs, alpha=0.05)

        # In trimmed triangle mode: row 0 = R2, row 1 = R3; col 0 = R1, col 1 = R2
        c_r2_r1 = mat["rows"][0][0]
        self.assertAlmostEqual(c_r2_r1["delta"], 0.4, places=6)
        self.assertEqual(c_r2_r1["formatted_delta"], "+0.4")
        self.assertEqual(c_r2_r1["direction"], "pos")
        self.assertTrue(c_r2_r1["significant"])
        self.assertIn("R2 vs R1", c_r2_r1["tooltip"])
        self.assertIn("0.0030", c_r2_r1["tooltip"])
        self.assertIn("0.0010", c_r2_r1["tooltip"])

        c_r3_r1 = mat["rows"][1][0]
        self.assertAlmostEqual(c_r3_r1["delta"], -0.3, places=6)
        self.assertEqual(c_r3_r1["formatted_delta"], "-0.3")
        self.assertEqual(c_r3_r1["direction"], "neg")
        self.assertTrue(c_r3_r1["significant"])

        # R3 vs R2 -> -0.7, not significant
        c_r3_r2 = mat["rows"][1][1]
        self.assertAlmostEqual(c_r3_r2["delta"], -0.7, places=6)
        self.assertFalse(c_r3_r2["significant"])
        self.assertEqual(mat["significant_count"], 2)

        # Custom stricter alpha=0.005 excludes p_adj=0.006
        mat_strict = build_pairwise_matrix(runs, pairs, alpha=0.005)
        self.assertEqual(mat_strict["significant_count"], 1)
        self.assertFalse(mat_strict["rows"][1][0]["significant"])

    def test_integration_with_compute_run_consistency_matches_delta_run_1_sign(self) -> None:
        # R1 ~ 30 ms, R2 ~ 35 ms (+5 ms vs R1), R3 ~ 25 ms (-5 ms vs R1)
        runs = [
            {"id": 1, "title": "Run 1"},
            {"id": 2, "title": "Run 2"},
            {"id": 3, "title": "Run 3"},
        ]
        series = [
            (runs[0], [29.8, 30.0, 30.1, 30.2, 29.9, 30.0, 30.1, 29.9]),
            (runs[1], [34.8, 35.0, 35.1, 35.2, 34.9, 35.0, 35.1, 34.9]),
            (runs[2], [24.8, 25.0, 25.1, 25.2, 24.9, 25.0, 25.1, 24.9]),
        ]
        cons = compute_run_consistency(runs, metric_spec=get_metric_spec("osltt_stock_ms"), run_series=series)
        mat = build_pairwise_matrix(runs, cons["pairwise"], alpha=0.05, metric_id="osltt_stock_ms")
        self.assertEqual(mat["total_pairs"], 3)
        self.assertEqual(mat["significant_count"], 3)
        # Trimmed triangle: rows[0] = R2, rows[1] = R3; cols[0] = R1, cols[1] = R2
        self.assertGreater(mat["rows"][0][0]["delta"], 4.5)
        self.assertLess(mat["rows"][1][0]["delta"], -4.5)
        self.assertLess(mat["rows"][1][1]["delta"], -9.5)

    def test_zero_single_run_and_invalid_mode_edge_cases(self) -> None:
        for mode in ("triangle", "full"):
            for rlist in ([], [{"id": 1, "title": "Run 1"}]):
                mat = build_pairwise_matrix(rlist, [], alpha=0.05, metric_id="pm_fps_display", mode=mode)
                self.assertEqual(mat["mode"], mode)
                self.assertEqual(mat["total_pairs"], 0)
                self.assertEqual(mat["significant_count"], 0)
                self.assertEqual(mat["rows"], [])
                self.assertEqual(mat["labels"], [])

        with self.assertRaises(ValueError):
            build_pairwise_matrix(self._make_runs(3), [], mode="invalid")


class TestBuildConsistencyLayoutState(unittest.TestCase):
    def test_under_two_runs_disables_split_and_forces_runs_tab(self) -> None:
        for n in (0, 1):
            st = build_consistency_layout_state(n, "pairwise", 3)
            self.assertFalse(st["has_pairwise"])
            self.assertEqual(st["active_tab"], "runs")
            self.assertEqual(st["inner_classes"], "bp-consistency-inner")
            self.assertNotIn("bp-has-pairwise", st["inner_classes"])
            self.assertEqual(st["pairwise_badge_text"], "")
            self.assertEqual(st["pairwise_tab_label"], "Pairwise")
            self.assertEqual(st["runs_tab_label"], f"Runs ({n})")

    def test_two_or_more_runs_without_pairwise_results_stays_unsplit(self) -> None:
        st = build_consistency_layout_state(2, "pairwise", 0, has_pairwise_results=False)
        self.assertFalse(st["has_pairwise"])
        self.assertEqual(st["active_tab"], "runs")
        self.assertNotIn("bp-has-pairwise", st["inner_classes"])

    def test_two_or_more_runs_enables_split_and_formats_badges(self) -> None:
        st_sig = build_consistency_layout_state(9, "pairwise", 14)
        self.assertTrue(st_sig["has_pairwise"])
        self.assertEqual(st_sig["active_tab"], "pairwise")
        self.assertIn("bp-has-pairwise", st_sig["inner_classes"])
        self.assertEqual(st_sig["runs_tab_label"], "Runs (9)")
        self.assertEqual(st_sig["pairwise_badge_text"], "14 sig")
        self.assertEqual(st_sig["pairwise_tab_label"], "Pairwise (14 sig)")
        self.assertEqual(st_sig["split_header_label"], "PAIRWISE · 14 SIG")

        st_ns = build_consistency_layout_state(5, "runs", 0)
        self.assertTrue(st_ns["has_pairwise"])
        self.assertEqual(st_ns["active_tab"], "runs")
        self.assertIn("bp-has-pairwise", st_ns["inner_classes"])
        self.assertEqual(st_ns["pairwise_badge_text"], "All NS")
        self.assertEqual(st_ns["pairwise_tab_label"], "Pairwise (All NS)")
        self.assertEqual(st_ns["split_header_label"], "PAIRWISE · ALL NS")

        st_invalid = build_consistency_layout_state(4, "unknown", 2)
        self.assertEqual(st_invalid["active_tab"], "runs")

    def test_render_pairwise_matrix_html_triangle_full_crosshairs_and_escaping(self) -> None:
        runs = [{"id": 1, "title": 'Run <1> "A"'}, {"id": 2, "title": "Run 2"}, {"id": 3, "title": "Run 3"}]
        pairs = [
            {"run_a_id": 1, "run_b_id": 2, "metric_id": "pm_fps_display", "diff": 1.2, "p_raw": 0.001, "p_adj": 0.002},
            {"run_a_id": 1, "run_b_id": 3, "metric_id": "pm_fps_display", "diff": -0.8, "p_raw": 0.004, "p_adj": 0.008},
            {"run_a_id": 2, "run_b_id": 3, "metric_id": "pm_fps_display", "diff": -2.0, "p_raw": 0.4, "p_adj": 0.4},
        ]
        mat_tri = build_pairwise_matrix(runs, pairs, alpha=0.05, mode="triangle")
        html_tri = render_pairwise_matrix_html(mat_tri)
        self.assertIn('class="ll-pw-table bp-pairwise-matrix"', html_tri)
        self.assertIn('data-measure-intrinsic="1"', html_tri)
        self.assertIn('data-matrix-mode="triangle"', html_tri)
        self.assertIn('class="ll-pw-hdr ll-pw-diag-hdr ll-num" data-run-label="2"', html_tri)
        self.assertIn('data-row-run="2" data-col-run="1"', html_tri)
        self.assertIn("ll-pw-cell-sig-pos", html_tri)
        self.assertIn("ll-pw-cell-sig-neg", html_tri)
        self.assertIn("+1.2", html_tri)
        self.assertIn("-0.8", html_tri)
        self.assertIn("ll-pw-legend", html_tri)
        self.assertNotIn("Mirrored", html_tri)
        self.assertNotIn('Run <1> "A"', html_tri)
        self.assertIn("Run &lt;1&gt; &quot;A&quot;", html_tri)

        mat_full = build_pairwise_matrix(runs, pairs, alpha=0.05, mode="full")
        html_full = render_pairwise_matrix_html(mat_full)
        self.assertIn('data-matrix-mode="full"', html_full)
        self.assertIn("Mirrored · 2 unique sig pairs", html_full)
        self.assertIn('data-row-run="1" data-col-run="2"', html_full)
        self.assertIn("-1.2", html_full)


if __name__ == "__main__":
    unittest.main()
