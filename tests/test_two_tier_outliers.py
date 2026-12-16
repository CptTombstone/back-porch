from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from db import get_connection, init_db
import services
from stats import (
    HARD_MIN_LATENCY_MS,
    analyze_run_shots,
    classify_run_pooled_anomalies,
    count_total_latency_outliers,
    detect_total_latency_outliers,
)
from ui.echart_helpers import (
    build_case_boxplot_option,
    build_case_timeline_option,
    build_run_scatter_option,
    echart_palette,
)


def _make_hw_shots(vals: list[float], *, start_id: int = 1) -> list[dict]:
    return [
        {
            "id": start_id + i,
            "sample_row_id": start_id + i,
            "sample_index": i + 1,
            "latency_ms": float(v),
            "click_time_ms": 0.25,
            "processing_latency_ms": 0.0,
            "display_latency_ms": max(0.05, float(v) - 0.25),
            "is_excluded": 0,
        }
        for i, v in enumerate(vals)
    ]


class TestTwoTierOutliers(unittest.TestCase):
    def test_sub_3ms_sensor_false_trigger_is_hard_outlier(self) -> None:
        # Wide distribution where Q1 - 1.5*IQR is negative, so only the <3.0 ms rule catches 1.8 ms
        vals = [15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 22.0, 38.0, 1.8]
        info = detect_total_latency_outliers(vals)
        self.assertLess(info["lower_fence"], 0.0)
        self.assertEqual(info["hard_count"], 1)
        self.assertEqual(info["soft_count"], 0)
        self.assertTrue(bool(info["hard_mask"][-1]))
        self.assertTrue(bool(info["low_trigger_mask"][-1]))
        self.assertFalse(bool(info["soft_mask"][-1]))

        shots = _make_hw_shots(vals)
        diag = analyze_run_shots(shots, is_hardware=True)
        self.assertEqual(diag["hard_outlier_shot_ids"], [len(vals)])
        self.assertEqual(diag["soft_tail_shot_ids"], [])
        self.assertIn("sensor false trigger", diag["outlier_reasons"][len(vals)].lower())

        # Even with < 4 samples, a < 3.0 ms false trigger is still caught as hard_outlier
        tiny_shots = _make_hw_shots([25.0, 26.0, 2.4])
        tiny_diag = analyze_run_shots(tiny_shots, is_hardware=True)
        self.assertEqual(tiny_diag["hard_outlier_shot_ids"], [3])
        self.assertEqual(tiny_diag["soft_tail_shot_ids"], [])

        # Software PC latency (is_hardware=False) does not flag a legitimate 2.4 ms value as a sensor trigger
        sw_diag = analyze_run_shots(_make_hw_shots([2.4, 2.5, 2.6, 2.5, 2.4, 2.7]), is_hardware=False)
        self.assertEqual(sw_diag["hard_outlier_shot_ids"], [])

    def test_soft_1_5x_iqr_vs_hard_3_0x_iqr_separation(self) -> None:
        # Construct distribution with Q1=20, Q3=24 -> IQR=4.0
        # 1.5x fences: [14.0, 30.0]; 3.0x fences: [8.0, 36.0]
        base = [20.0] * 10 + [22.0] * 10 + [24.0] * 10
        # Add:
        #   - 29.0 (inside 1.5x -> OK)
        #   - 32.0 (between 1.5x and 3.0x -> soft_tail)
        #   - 11.0 (between 1.5x low and 3.0x low -> soft_tail)
        #   - 42.0 (above 3.0x -> hard_outlier)
        #   - 5.0  (below 3.0x -> hard_outlier)
        #   - 2.2  (< 3.0 ms -> hard_outlier)
        vals = base + [29.0, 32.0, 11.0, 42.0, 5.0, 2.2]
        info = detect_total_latency_outliers(vals)

        # Verify fence ordering
        self.assertLess(info["hard_lower_fence"], info["lower_fence"])
        self.assertGreater(info["hard_upper_fence"], info["upper_fence"])

        # Inspect each test point by index from the end
        idx_ok, idx_soft_hi, idx_soft_lo, idx_hard_hi, idx_hard_lo, idx_sub3 = range(len(base), len(vals))
        self.assertFalse(bool(info["outlier_mask"][idx_ok]))
        self.assertTrue(bool(info["soft_mask"][idx_soft_hi]))
        self.assertFalse(bool(info["hard_mask"][idx_soft_hi]))
        self.assertTrue(bool(info["soft_mask"][idx_soft_lo]))
        self.assertFalse(bool(info["hard_mask"][idx_soft_lo]))
        self.assertTrue(bool(info["hard_mask"][idx_hard_hi]))
        self.assertTrue(bool(info["hard_mask"][idx_hard_lo]))
        self.assertTrue(bool(info["hard_mask"][idx_sub3]))

        self.assertEqual(info["hard_count"], 3)
        self.assertEqual(info["soft_count"], 2)
        self.assertEqual(count_total_latency_outliers(vals, tier="hard"), 3)
        self.assertEqual(count_total_latency_outliers(vals, tier="soft"), 2)
        self.assertEqual(count_total_latency_outliers(vals, tier="all"), 5)

        shots = _make_hw_shots(vals)
        diag = analyze_run_shots(shots, is_hardware=True)
        self.assertEqual(
            set(diag["hard_outlier_shot_ids"]),
            {idx_hard_hi + 1, idx_hard_lo + 1, idx_sub3 + 1},
        )
        self.assertEqual(
            set(diag["soft_tail_shot_ids"]),
            {idx_soft_hi + 1, idx_soft_lo + 1},
        )
        # Soft tails must NEVER be in hard_outlier_shot_ids (bulk-exclude safety)
        self.assertTrue(set(diag["hard_outlier_shot_ids"]).isdisjoint(diag["soft_tail_shot_ids"]))

    def test_pooled_vs_single_run_fence_consistency_end_to_end(self) -> None:
        # 6 runs x 30 shots = 180 pooled samples:
        # - Run 1: tight cluster [30.0..33.0] + one point at 39.5 ms
        #   (outside Run 1's single-run 1.5x IQR upper fence ~36.0, inside 3.0x ~39.5? Make it 38.0 ms so strictly soft in Run 1!)
        # - Runs 2..6: wider legitimate phase-variance [26.0..42.0] so pooled 1.5x IQR upper fence >> 38.0 ms.
        # - Run 2 also contains a hard false trigger (2.1 ms) and an extreme spike (95.0 ms).
        # - Run 3 contains a genuine pooled soft tail (50.0 ms — outside pooled 1.5x, inside pooled 3.0x).
        run1_vals = [30.0 + (i % 4) for i in range(29)] + [38.0]
        # Verify 38.0 is indeed a single-run soft_tail in Run 1
        r1_solo = detect_total_latency_outliers(run1_vals)
        self.assertTrue(bool(r1_solo["soft_mask"][-1]), f"Expected 38.0 to be single-run soft tail, fences={r1_solo}")
        self.assertFalse(bool(r1_solo["hard_mask"][-1]))

        phase_base = [26.0 + (i % 17) for i in range(30)]  # spans 26..42 uniformly
        run2_vals = list(phase_base[:-2]) + [2.1, 95.0]
        run3_vals = list(phase_base[:-1]) + [50.0]
        run4_vals = list(phase_base)
        run5_vals = list(phase_base)
        run6_vals = list(phase_base)

        all_runs_vals = [run1_vals, run2_vals, run3_vals, run4_vals, run5_vals, run6_vals]
        pooled_all = [v for rv in all_runs_vals for v in rv]
        pooled_fences = detect_total_latency_outliers(pooled_all, min_valid_ms=HARD_MIN_LATENCY_MS)

        # Confirm 38.0 sits comfortably inside the 180-shot pooled 1.5x IQR fence
        self.assertLess(38.0, pooled_fences["upper_fence"])
        self.assertGreater(38.0, pooled_fences["lower_fence"])
        # Confirm 50.0 is a pooled soft_tail (outside 1.5x, inside 3.0x)
        self.assertGreater(50.0, pooled_fences["upper_fence"])
        self.assertLess(50.0, pooled_fences["hard_upper_fence"])

        with tempfile.TemporaryDirectory(prefix="llab_two_tier_") as td:
            db_path = Path(td) / "two_tier.db"
            init_db(db_path)
            now = "2026-12-16T20:00:00+00:00"
            with get_connection(db_path) as conn:
                pid = int(
                    conn.execute(
                        "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Outlier Test', ?, ?);",
                        (now, now),
                    ).lastrowid
                )
                app_id = int(
                    conn.execute(
                        "INSERT INTO application (title, executable_name) VALUES ('Cyberpunk', 'Cyberpunk2077.exe');"
                    ).lastrowid
                )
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
                        ) VALUES (?, ?, ?, ?, ?, 165, 'OFF', 1, 'IN-PROGRESS');
                        """,
                        (pid, app_id, os_id, sys_id, disp_id),
                    ).lastrowid
                )

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
                for r_idx, r_vals in enumerate(all_runs_vals, start=1):
                    services.import_osltt_direct(
                        tc_id,
                        file_name=f"TC01_Run{r_idx}_OSLTT.csv",
                        file_hash=f"hash-run-{r_idx}",
                        measurements=[
                            {
                                "shot_number": s_i + 1,
                                "click_time_ms": 0.25,
                                "processing_latency_ms": 0.0,
                                "display_latency_ms": max(0.05, v - 0.25),
                                "total_system_input_lag_ms": v,
                            }
                            for s_i, v in enumerate(r_vals)
                        ],
                        title=f"Run {r_idx}",
                    )

                case_data = services.list_test_runs(tc_id)
                runs = case_data["runs"]
                self.assertEqual(len(runs), 6)
                r1, r2, r3 = runs[0], runs[1], runs[2]

                # 1) Run 1 (the 38.0 ms shot):
                #    - Level 2 pooled_anomalies: NOT flagged at all!
                self.assertEqual(r1["pooled_anomalies"]["hard_count"], 0)
                self.assertEqual(r1["pooled_anomalies"]["soft_count"], 0)
                #    - Level 3 diagnostics: downgraded to within_pooled_iqr (NOT hard, NOT soft_tail)
                r1_last_rid = int(r1["measurements"][-1]["sample_row_id"])
                self.assertEqual(r1["diagnostics"]["hard_outlier_shot_ids"], [])
                self.assertEqual(r1["diagnostics"]["soft_tail_shot_ids"], [])
                self.assertIn(r1_last_rid, r1["diagnostics"]["within_pooled_iqr_shot_ids"])
                self.assertIn("Within pooled case IQR", r1["diagnostics"]["outlier_reasons"][r1_last_rid])

                # 2) Run 2 (2.1 ms false trigger + 95.0 ms extreme spike): both hard anomalies in Level 2 & Level 3
                self.assertEqual(r2["pooled_anomalies"]["hard_count"], 2)
                self.assertEqual(r2["pooled_anomalies"]["soft_count"], 0)
                self.assertEqual(len(r2["diagnostics"]["hard_outlier_shot_ids"]), 2)

                # 3) Run 3 (58.0 ms pooled soft tail): soft_tail in Level 2 & Level 3, zero hard anomalies
                self.assertEqual(r3["pooled_anomalies"]["hard_count"], 0)
                self.assertEqual(r3["pooled_anomalies"]["soft_count"], 1)
                self.assertEqual(r3["diagnostics"]["hard_outlier_shot_ids"], [])
                self.assertEqual(len(r3["diagnostics"]["soft_tail_shot_ids"]), 1)

                # 4) Outliner summary (list_test_cases_with_stats) agrees with pooled fences
                cases, _omnibus = services.list_test_cases_with_stats(pid)
                self.assertEqual(len(cases), 1)
                rs_by_idx = {rs["index"]: rs for rs in cases[0]["run_summaries"]}
                self.assertEqual(rs_by_idx[1]["outlier_count"], 0)
                self.assertEqual(rs_by_idx[2]["hard_outlier_count"], 2)
                self.assertEqual(rs_by_idx[3]["soft_tail_count"], 1)
                self.assertEqual(cases[0]["total_hard_outliers"], 2)
                self.assertEqual(cases[0]["total_soft_tails"], 1)

                # 5) ECharts Level 2 timeline & boxplot markers match pooled fences identically
                pal = echart_palette(dark=True)
                runs_with_vals = [
                    (
                        i,
                        r,
                        [float(m["latency_ms"]) for m in r["measurements"] if not m.get("is_excluded")],
                        set(r["pooled_anomalies"]["outlier_shot_ids"]),
                    )
                    for i, r in enumerate(runs)
                ]
                tl_opt = build_case_timeline_option(
                    runs_with_vals,
                    case_data["aggregate_stats"],
                    pal,
                    pooled_fences=case_data["pooled_fences"],
                )
                pts = tl_opt["series"][1]["data"]
                # Run 1's 38.0 ms point (index 29) must be tier='ok' and green (not flagged!)
                r1_pt = pts[29]
                self.assertAlmostEqual(r1_pt["value"][1], 38.0, places=2)
                self.assertEqual(r1_pt["tier"], "ok")
                self.assertEqual(r1_pt["itemStyle"]["color"], pal["positive"])
                # Run 2's 2.1 ms and 95.0 ms points must be red hard_outlier
                hard_pts = [p for p in pts if p["tier"] == "hard_outlier"]
                self.assertEqual(len(hard_pts), 2)
                for hp in hard_pts:
                    self.assertEqual(hp["itemStyle"]["color"], pal["danger"])
                # Run 3's 50.0 ms point must be amber soft_tail
                soft_pts = [p for p in pts if p["tier"] == "soft_tail"]
                self.assertEqual(len(soft_pts), 1)
                self.assertAlmostEqual(soft_pts[0]["value"][1], 50.0, places=2)
                self.assertEqual(soft_pts[0]["itemStyle"]["color"], pal["warning"])

                # Boxplot also reflects pooled tiers
                box_opt, _ = build_case_boxplot_option(
                    runs_with_vals, pal, pooled_fences=case_data["pooled_fences"]
                )
                box_pts = box_opt["series"][1]["data"]
                self.assertEqual(sum(1 for p in box_pts if p["tier"] == "hard_outlier"), 2)
                self.assertEqual(sum(1 for p in box_pts if p["tier"] == "soft_tail"), 1)

                # Level 3 scatter on Run 1 shows 38.0 ms as 'within_pooled_iqr' (not red/amber!)
                sc_opt = build_run_scatter_option(
                    r1["measurements"],
                    r1["stats"],
                    r1["diagnostics"],
                    pal,
                    is_hw_lat=True,
                )
                r1_sc_last = sc_opt["series"][1]["data"][-1]
                self.assertEqual(r1_sc_last["tier"], "within_pooled_iqr")
                self.assertFalse(r1_sc_last["isOutlier"])
                self.assertEqual(r1_sc_last["itemStyle"]["color"], pal["positive"])


if __name__ == "__main__":
    unittest.main()
