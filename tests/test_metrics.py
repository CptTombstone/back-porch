from __future__ import annotations

from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import analysis.compare as cmp_mod
from analysis.compare import (
    CompareItem,
    PM_BAR_METRICS,
    compute_compare_bars,
    invalidate_compare_caches,
)
from analysis.metrics import (
    DEFAULT_CI_TARGET_EFFICIENCY_MJ,
    DEFAULT_CI_TARGET_FPS,
    DEFAULT_CI_TARGET_FRAMETIME_MS,
    DEFAULT_CI_TARGET_LATENCY_MS,
    METRIC_REGISTRY,
    PRECISION_TIERS,
    MetricSpec,
    classify_delta,
    compute_energy_per_frame_mj,
    compute_metric_from_frametimes,
    delta_method_fps_se,
    format_metric_delta,
    format_metric_value,
    get_metric_spec,
    list_metrics,
    resolve_ci_target_for_metric,
    resolve_effective_ci_target,
)
from analysis.pareto import PARETO_AXIS_METRICS
from capture.watcher import CaptureSettings
import db
import services
from stats import (
    analyze_sampling_sufficiency,
    compute_fps_cluster_ci95,
    compute_run_consistency,
)
from ui.chart_renderers import METRIC_SPECS as STUDIO_METRIC_SPECS
from ui.echart_helpers import build_efficiency_runs_chart, echart_palette


def _centered_noise(n: int, sd: float) -> np.ndarray:
    lin = np.linspace(-1.0, 1.0, n)
    lin -= float(np.mean(lin))
    lin *= sd / float(np.std(lin, ddof=1))
    return lin


class TestMetricRegistryAndPolarity(unittest.TestCase):
    def test_all_registered_specs_valid_and_hw_sw_separated(self) -> None:
        required_ids = {
            "osltt_stock_ms",
            "osltt_centroid_ms",
            "osltt_t50_ms",
            "osltt_t90_ms",
            "pm_pc_latency_ms",
            "pm_until_displayed_ms",
            "pm_gpu_busy_ms",
            "pm_frametime_present_ms",
            "pm_frametime_display_ms",
            "pm_fps_present",
            "pm_fps_display",
            "pm_fps_1pct_low_present",
            "pm_fps_01pct_low_present",
            "pm_fps_1pct_low_display",
            "pm_fps_01pct_low_display",
            "pm_anim_error_ms",
            "pm_gpu_power_w",
            "pm_energy_per_frame_mj",
        }
        self.assertTrue(required_ids.issubset(set(METRIC_REGISTRY.keys())))

        valid_domains = {"latency_hw", "latency_sw", "frametime", "framerate", "efficiency", "pacing"}
        valid_sources = {"osltt", "presentmon"}
        valid_estimators = {"geomean", "harmonic_fps", "p99_fps", "p999_fps", "mean", "median"}

        for mid, spec in METRIC_REGISTRY.items():
            self.assertIsInstance(spec, MetricSpec)
            self.assertEqual(spec.id, mid)
            self.assertIn(spec.domain, valid_domains)
            self.assertIn(spec.source, valid_sources)
            self.assertIn(spec.estimator, valid_estimators)
            self.assertTrue(spec.unit)
            self.assertGreater(spec.default_ci_target, 0.0)
            self.assertEqual(
                spec.direction_hint,
                "higher is better" if spec.higher_is_better else "lower is better",
            )
            # Strict HW vs SW separation
            if spec.domain == "latency_hw":
                self.assertEqual(spec.source, "osltt")
            else:
                self.assertEqual(spec.source, "presentmon")

        self.assertEqual(len(list_metrics(source="osltt")), 4)
        self.assertEqual(len(list_metrics(domain="framerate")), 6)
        self.assertTrue(all(s.higher_is_better for s in list_metrics(domain="framerate")))

        with self.assertRaises(KeyError):
            get_metric_spec("nonexistent_metric")

    def test_classify_delta_and_formatting_respect_polarity(self) -> None:
        # Higher is better (FPS)
        self.assertEqual(classify_delta("pm_fps_present", +5.0), "improved")
        self.assertEqual(classify_delta("pm_fps_present", -5.0), "regressed")
        self.assertEqual(classify_delta("pm_fps_present", +0.1, tolerance=0.2), "neutral")

        # Lower is better (HW latency & Energy/Frame)
        self.assertEqual(classify_delta("osltt_centroid_ms", +5.0), "regressed")
        self.assertEqual(classify_delta("osltt_centroid_ms", -5.0), "improved")
        self.assertEqual(classify_delta("pm_energy_per_frame_mj", +5.0), "regressed")
        self.assertEqual(classify_delta("pm_energy_per_frame_mj", -5.0), "improved")

        self.assertEqual(format_metric_value("pm_fps_present", 123.456), "123.5 FPS")
        self.assertEqual(format_metric_value("pm_fps_present", 123.456, include_unit=False), "123.5")
        self.assertEqual(format_metric_value("osltt_centroid_ms", None), "—")
        self.assertEqual(format_metric_delta("pm_fps_present", 6.4), "+6.4 FPS")
        self.assertEqual(
            format_metric_delta("osltt_centroid_ms", -2.5, baseline=25.0, include_pct=True),
            "-2.50 ms (-10.0%)",
        )

    def test_studio_and_pareto_registries_aligned_with_metric_registry(self) -> None:
        self.assertTrue(STUDIO_METRIC_SPECS["presented_fps"]["higher_is_better"])
        self.assertIn("higher is better", STUDIO_METRIC_SPECS["presented_fps"]["v_axis"])
        self.assertFalse(STUDIO_METRIC_SPECS["mj_per_frame"]["higher_is_better"])
        self.assertIn("lower is better", STUDIO_METRIC_SPECS["mj_per_frame"]["v_axis"])
        self.assertEqual(PARETO_AXIS_METRICS["effective_fps"]["direction"], "higher")
        self.assertEqual(PARETO_AXIS_METRICS["mj_per_frame"]["direction"], "lower")
        self.assertIn("gpu_power_w", PM_BAR_METRICS)
        self.assertIn("energy_per_frame_mj", PM_BAR_METRICS)


class TestFramerateAndEnergyMath(unittest.TestCase):
    def test_harmonic_avg_fps_and_low_fps_math(self) -> None:
        ft = np.array([10.0, 10.0, 20.0, 20.0], dtype=np.float64)
        # Arithmetic mean of per-frame FPS would erroneously be (100+100+50+50)/4 = 75.0 FPS.
        # True harmonic Avg FPS = 1000 / mean(10, 10, 20, 20) = 1000 / 15 = 66.6666... FPS.
        avg_fps = compute_metric_from_frametimes(ft, "pm_fps_present")
        self.assertAlmostEqual(avg_fps, 1000.0 / 15.0, places=6)
        self.assertNotAlmostEqual(avg_fps, 75.0, places=1)

        # 1% Low FPS == 1000 / P99_ft_ms; 0.1% Low FPS == 1000 / P99.9_ft_ms
        ft_long = np.concatenate([np.full(980, 10.0), np.full(18, 25.0), np.array([40.0, 50.0])])
        expected_1pct = 1000.0 / float(np.percentile(ft_long, 99.0))
        expected_01pct = 1000.0 / float(np.percentile(ft_long, 99.9))
        self.assertAlmostEqual(
            compute_metric_from_frametimes(ft_long, "pm_fps_1pct_low_present"),
            expected_1pct,
            places=6,
        )
        self.assertAlmostEqual(
            compute_metric_from_frametimes(ft_long, "pm_fps_01pct_low_present"),
            expected_01pct,
            places=6,
        )
        self.assertAlmostEqual(
            compute_metric_from_frametimes(ft_long, "pm_fps_1pct_low_display"),
            expected_1pct,
            places=6,
        )

    def test_energy_per_frame_identity(self) -> None:
        # 400.0 W * 10.0 ms == 4000.0 mJ/frame
        mj = compute_energy_per_frame_mj(400.0, 10.0)
        self.assertIsNotNone(mj)
        self.assertAlmostEqual(float(mj), 4000.0, places=6)
        self.assertIsNone(compute_energy_per_frame_mj(None, 10.0))
        self.assertIsNone(compute_energy_per_frame_mj(400.0, 0.0))


class TestMetricAwareConsistencyAndSufficiency(unittest.TestCase):
    def test_fps_delta_method_consistency_and_sufficiency(self) -> None:
        # 4 runs with slightly varying mean frametimes (~10.0, 10.4, 9.8, 10.2 ms -> ~100, 96.15, 102.04, 98.04 FPS)
        noise_ft = _centered_noise(200, sd=0.6)
        ft_runs = [
            10.0 + noise_ft,
            10.4 + noise_ft,
            9.8 + noise_ft,
            10.2 + noise_ft,
        ]
        # Verify delta-method SE identity directly on Run 1
        r0_avg_fps = 1000.0 / float(np.mean(ft_runs[0]))
        r0_se_ft = float(np.std(ft_runs[0], ddof=1)) / np.sqrt(len(ft_runs[0]))
        expected_se_fps = (r0_avg_fps ** 2 / 1000.0) * r0_se_ft
        self.assertAlmostEqual(delta_method_fps_se(r0_avg_fps, r0_se_ft), expected_se_fps, places=8)

        fps_ci = compute_fps_cluster_ci95(ft_runs)
        self.assertEqual(fps_ci["run_count"], 4)
        self.assertAlmostEqual(fps_ci["run_within_se"][0], expected_se_fps, places=6)
        self.assertGreater(fps_ci["sigma2_between"], 0.0)
        self.assertGreater(fps_ci["ci_half_width"], 0.0)

        spec = get_metric_spec("pm_fps_display")
        suff = analyze_sampling_sufficiency(ft_runs, metric_spec=spec, ci_target=3.0)
        self.assertEqual(suff["metric_id"], "pm_fps_display")
        self.assertEqual(suff["unit"], "FPS")
        self.assertEqual(suff["ci_target"], 3.0)
        self.assertIsNotNone(suff["ci_half_width"])
        self.assertIsNotNone(suff["icc"])
        self.assertIsNotNone(suff["between_run_pct"])
        self.assertIsNotNone(suff["within_run_pct"])
        self.assertAlmostEqual(suff["between_run_pct"] + suff["within_run_pct"], 100.0, places=1)
        self.assertIn("FPS", suff["guidance"])
        self.assertNotIn(" ms", suff["guidance"])
        self.assertTrue(all("FPS" in step["label"] for step in suff["forecast_steps"]))

        # Verify compute_run_consistency with FPS run_series annotates positive FPS gain as "improved"
        run_dicts = [{"id": i + 1, "title": f"Run {i + 1}"} for i in range(4)]
        cons = compute_run_consistency(
            run_dicts,
            metric_spec=spec,
            ci_target=3.0,
            run_series=list(zip(run_dicts, ft_runs)),
        )
        self.assertEqual(cons["unit"], "FPS")
        self.assertEqual(cons["ci_target"], 3.0)
        # Run 3 (~102.04 FPS) vs Run 1 (~100.0 FPS): diff > 0 -> improved!
        pair_1_3 = next(p for p in cons["pairwise_tests"] if p["run_a_id"] == 1 and p["run_b_id"] == 3)
        self.assertGreater(pair_1_3["diff"], 1.5)
        self.assertEqual(pair_1_3["polarity"], "improved")
        self.assertIn("FPS", pair_1_3["formatted_diff"])
        # Run 2 (~96.15 FPS) vs Run 1 (~100.0 FPS): diff < 0 -> regressed!
        pair_1_2 = next(p for p in cons["pairwise_tests"] if p["run_a_id"] == 1 and p["run_b_id"] == 2)
        self.assertLess(pair_1_2["diff"], -3.0)
        self.assertEqual(pair_1_2["polarity"], "regressed")

    def test_frametime_consistency_uses_frametime_target(self) -> None:
        noise = _centered_noise(100, sd=0.2)
        ft_runs = [10.0 + noise, 10.1 + noise, 9.9 + noise]
        spec = get_metric_spec("pm_frametime_display_ms")
        suff = analyze_sampling_sufficiency(ft_runs, metric_spec=spec, ci_target=0.5)
        self.assertEqual(suff["unit"], "ms")
        self.assertEqual(suff["ci_target"], 0.5)
        self.assertTrue(suff["target_met"])
        self.assertIn("±0.50 ms", suff["guidance"])

    def test_latency_consistency_preserves_exact_backward_compatible_numbers(self) -> None:
        noise = _centered_noise(30, sd=5.0)
        runs = [(m + noise).tolist() for m in (25.2, 17.6, 17.0, 16.7, 21.5, 24.7)]
        legacy = analyze_sampling_sufficiency(runs, target_moe_ms=2.0)
        explicit = analyze_sampling_sufficiency(
            runs,
            metric_spec=get_metric_spec("osltt_stock_ms"),
            ci_target=2.0,
        )
        self.assertEqual(legacy["status"], explicit["status"])
        self.assertAlmostEqual(legacy["moe_95_ms"], explicit["ci_half_width"], places=10)
        self.assertAlmostEqual(legacy["icc"], explicit["icc"], places=10)
        self.assertEqual(legacy["additional_runs_needed"], explicit["additional_runs_needed"])
        self.assertEqual(explicit["unit"], "ms")
        self.assertEqual(explicit["ci_target"], 2.0)


class TestBackwardCompatibleSettings(unittest.TestCase):
    def test_legacy_settings_json_seeds_latency_and_domain_defaults(self) -> None:
        for legacy_key, val in (
            ("target_precision_ms", 1.5),
            ("target_ci_ms", 1.75),
            ("precision_target_ms", 1.25),
        ):
            with self.subTest(legacy_key=legacy_key):
                with tempfile.TemporaryDirectory(prefix="llab_leg_set_") as td:
                    p = Path(td) / "lab_settings.json"
                    p.write_text(json.dumps({legacy_key: val, "pair_window_s": 60}), encoding="utf-8")
                    loaded = CaptureSettings.load(p)
                    self.assertAlmostEqual(loaded.ci_target_latency_ms, val, places=6)
                    self.assertAlmostEqual(loaded.target_precision_ms, val, places=6)
                    self.assertAlmostEqual(loaded.ci_target_frametime_ms, DEFAULT_CI_TARGET_FRAMETIME_MS, places=6)
                    self.assertAlmostEqual(loaded.ci_target_fps, DEFAULT_CI_TARGET_FPS, places=6)
                    self.assertAlmostEqual(loaded.ci_target_efficiency_mj, DEFAULT_CI_TARGET_EFFICIENCY_MJ, places=6)

                    # Verify resolve_ci_target_for_metric routes each domain cleanly
                    self.assertAlmostEqual(resolve_ci_target_for_metric("osltt_stock_ms", loaded), val, places=6)
                    self.assertAlmostEqual(resolve_ci_target_for_metric("pm_frametime_display_ms", loaded), 0.5, places=6)
                    self.assertAlmostEqual(resolve_ci_target_for_metric("pm_fps_present", loaded), 3.0, places=6)
                    self.assertAlmostEqual(resolve_ci_target_for_metric("pm_energy_per_frame_mj", loaded), 50.0, places=6)

    def test_per_domain_targets_round_trip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_dom_set_") as td:
            p = Path(td) / "lab_settings.json"
            CaptureSettings(
                ci_target_latency_ms=1.5,
                ci_target_frametime_ms=0.25,
                ci_target_fps=2.5,
                ci_target_efficiency_mj=40.0,
            ).save(p)
            loaded = CaptureSettings.load(p)
            self.assertAlmostEqual(loaded.ci_target_latency_ms, 1.5, places=6)
            self.assertAlmostEqual(loaded.target_precision_ms, 1.5, places=6)
            self.assertAlmostEqual(loaded.ci_target_frametime_ms, 0.25, places=6)
            self.assertAlmostEqual(loaded.ci_target_fps, 2.5, places=6)
            self.assertAlmostEqual(loaded.ci_target_efficiency_mj, 40.0, places=6)


class TestCompareEfficiencyAndWorkbenchServiceIntegration(unittest.TestCase):
    def test_compare_power_energy_bars_sorting_and_list_test_runs_fps_consistency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_met_int_") as td:
            db_path = Path(td) / "metrics.db"
            db.init_db(db_path)
            now = "2026-12-23T12:00:00+00:00"
            with db.get_connection(db_path) as conn:
                pid = int(
                    conn.execute(
                        "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Metrics Proj', ?, ?);",
                        (now, now),
                    ).lastrowid
                )
                app_id = int(conn.execute("INSERT INTO application (title) VALUES ('Star Citizen');").lastrowid)
                disp_id = int(
                    conn.execute(
                        """
                        INSERT INTO display (
                            model, display_panel_type, max_refresh_rate,
                            max_resolution_w, max_resolution_h, vrr_type
                        ) VALUES ('OLED 240', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                        """
                    ).lastrowid
                )
                c1 = int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            project_id, application_id, display_id,
                            tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition,
                            tested_framerate_cap, status
                        ) VALUES (?, ?, ?, 240, 'OFF', 1, 100, 'COMPLETED');
                        """,
                        (pid, app_id, disp_id),
                    ).lastrowid
                )
                c2 = int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            project_id, application_id, display_id,
                            tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition,
                            tested_framerate_cap, status
                        ) VALUES (?, ?, ?, 240, 'OFF', 1, 200, 'COMPLETED');
                        """,
                        (pid, app_id, disp_id),
                    ).lastrowid
                )

                # Case 1: 3 runs at ~10 ms frametime (100 FPS) and 400 W -> 4000 mJ/frame
                for r_idx, ft_base in enumerate((10.0, 10.2, 9.8), start=1):
                    rid = int(
                        conn.execute(
                            "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, ?, ?);",
                            (c1, f"C1 Run {r_idx}", now),
                        ).lastrowid
                    )
                    cap_id = int(
                        conn.execute(
                            "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) VALUES ('PRESENTMON', ?, ?, ?);",
                            (f"h-c1-{r_idx}", f"c1_{r_idx}.csv", now),
                        ).lastrowid
                    )
                    conn.execute(
                        "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                        (rid, cap_id, now),
                    )
                    conn.execute(
                        """
                        INSERT INTO sat_pm_frametime (
                            capture_id, total_frames, avg_ms_between_presents, p99_ms_between_presents,
                            avg_ms_between_display_change, p99_ms_between_display_change
                        ) VALUES (?, 100, ?, ?, ?, ?);
                        """,
                        (cap_id, ft_base, ft_base + 1.0, ft_base, ft_base + 1.0),
                    )
                    conn.execute(
                        "INSERT INTO sat_pm_hw_telemetry (capture_id, avg_gpu_power_w) VALUES (?, 400.0);",
                        (cap_id,),
                    )
                    ft_series = ft_base + _centered_noise(100, sd=0.4)
                    services._persist_frametime_series_conn(
                        conn,
                        cap_id,
                        {"frame_count": 100, "presents_ms": ft_series.tolist(), "display_ms": ft_series.tolist()},
                    )

                # Case 2: 1 run at 5.0 ms frametime (200 FPS) and 300 W -> 1500 mJ/frame (better FPS & lower energy)
                rid2 = int(
                    conn.execute(
                        "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'C2 Run 1', ?);",
                        (c2, now),
                    ).lastrowid
                )
                cap2 = int(
                    conn.execute(
                        "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) VALUES ('PRESENTMON', 'h-c2-1', 'c2_1.csv', ?);",
                        (now,),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (rid2, cap2, now),
                )
                conn.execute(
                    """
                    INSERT INTO sat_pm_frametime (
                        capture_id, total_frames, avg_ms_between_presents, p99_ms_between_presents,
                        avg_ms_between_display_change, p99_ms_between_display_change
                    ) VALUES (?, 100, 5.0, 5.5, 5.0, 5.5);
                    """,
                    (cap2,),
                )
                conn.execute(
                    "INSERT INTO sat_pm_hw_telemetry (capture_id, avg_gpu_power_w) VALUES (?, 300.0);",
                    (cap2,),
                )

            services.invalidate_summary_cache()
            invalidate_compare_caches()

            with (
                patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)),
                patch.object(cmp_mod, "get_connection", side_effect=lambda: db.get_connection(db_path)),
            ):
                # 1. list_test_runs with active_metric_id="pm_fps_display" returns FPS consistency!
                l2 = services.list_test_runs(c1, active_metric_id="pm_fps_display", ci_target=3.0)
                rc = l2["run_consistency"]
                self.assertEqual(rc["unit"], "FPS")
                self.assertEqual(rc["ci_target"], 3.0)
                self.assertEqual(rc["sufficiency"]["unit"], "FPS")
                self.assertIn("FPS", rc["sufficiency"]["guidance"])

                # 2. Compare bars for GPU Power & Energy/Frame + Best First sorting polarity
                items = [
                    CompareItem(kind="case", id=c1, label="Case 100 FPS", color="#76B900"),
                    CompareItem(kind="case", id=c2, label="Case 200 FPS", color="#38BDF8"),
                ]
                pwr_bars = compute_compare_bars(items, "PRESENTMON", "gpu_power_w", sort_best_first=True)
                self.assertEqual(pwr_bars["unit"], "W")
                self.assertFalse(pwr_bars["higher_is_better"])
                # Best First (lower W first): 300 W comes before 400 W
                self.assertEqual(pwr_bars["bars"][0]["id"], c2)
                self.assertAlmostEqual(pwr_bars["bars"][0]["value"], 300.0, delta=0.1)
                self.assertAlmostEqual(pwr_bars["bars"][1]["value"], 400.0, delta=0.1)

                mj_bars = compute_compare_bars(items, "PRESENTMON", "energy_per_frame_mj", sort_best_first=True)
                self.assertEqual(mj_bars["unit"], "mJ/frame")
                self.assertFalse(mj_bars["higher_is_better"])
                self.assertEqual(mj_bars["bars"][0]["id"], c2)
                self.assertAlmostEqual(mj_bars["bars"][0]["value"], 1500.0, delta=5.0)
                self.assertAlmostEqual(mj_bars["bars"][1]["value"], 4000.0, delta=25.0)

                fps_bars = compute_compare_bars(items, "PRESENTMON", "avg_fps", sort_best_first=True)
                self.assertTrue(fps_bars["higher_is_better"])
                # Best First (higher FPS first): 200 FPS comes before 100 FPS
                self.assertEqual(fps_bars["bars"][0]["id"], c2)
                self.assertEqual(fps_bars["bars"][1]["polarity"], "regressed")


class TestRelativeCITargetsMigrationAndEfficiencyChart(unittest.TestCase):
    def test_relative_ci_target_floors_absolute_and_resolvable_delta(self) -> None:
        # 1. Standard (±2.5%) at 5357 mJ/frame -> ±133.925 mJ/frame (floor=20.0 NOT applied)
        res_mj = resolve_effective_ci_target(
            "pm_energy_per_frame_mj",
            5357.0,
            mode="relative",
            target_pct=PRECISION_TIERS["standard"]["pct"],
        )
        self.assertEqual(res_mj.mode, "relative")
        self.assertAlmostEqual(res_mj.effective_target, 5357.0 * 0.025, places=4)
        self.assertFalse(res_mj.floor_applied)
        self.assertEqual(res_mj.unit, "mJ/frame")
        self.assertAlmostEqual(res_mj.target_resolvable_delta_pct, math.sqrt(2.0) * 2.5, places=4)

        # 2. Strict (±1.0%) at 12.0 ms latency -> raw 0.12 ms clamped to 1.0 ms floor
        res_lat = resolve_effective_ci_target(
            "osltt_stock_ms",
            12.0,
            mode="relative",
            target_pct=PRECISION_TIERS["strict"]["pct"],
        )
        self.assertTrue(res_lat.floor_applied)
        self.assertAlmostEqual(res_lat.effective_target, 1.0, places=6)
        self.assertEqual(res_lat.unit, "ms")
        self.assertAlmostEqual(
            res_lat.target_resolvable_delta_pct,
            math.sqrt(2.0) * (1.0 / 12.0) * 100.0,
            places=4,
        )

        # 3. Absolute mode returns exact configured numeric target
        res_abs = resolve_effective_ci_target(
            "pm_fps_display",
            120.0,
            mode="absolute",
            target_abs=4.25,
        )
        self.assertEqual(res_abs.mode, "absolute")
        self.assertFalse(res_abs.floor_applied)
        self.assertAlmostEqual(res_abs.effective_target, 4.25, places=6)
        self.assertEqual(res_abs.unit, "FPS")

        # 4. current_resolvable_delta == sqrt(2) * ci_half_width in analyze_sampling_sufficiency & compute_run_consistency
        mj_runs = [[5100.0], [5450.0], [5320.0], [5560.0]]
        spec_mj = get_metric_spec("pm_energy_per_frame_mj")
        suff = analyze_sampling_sufficiency(
            mj_runs,
            metric_spec=spec_mj,
            ci_target_mode="relative",
            ci_target_pct=2.5,
        )
        self.assertEqual(suff["ci_target_mode"], "relative")
        self.assertAlmostEqual(suff["ci_target_pct"], 2.5, places=6)
        self.assertFalse(suff["ci_floor_applied"])
        self.assertIsNotNone(suff["ci_half_width"])
        self.assertAlmostEqual(
            suff["current_resolvable_delta"],
            math.sqrt(2.0) * float(suff["ci_half_width"]),
            places=6,
        )
        expected_pct = (suff["current_resolvable_delta"] / float(suff["estimate"])) * 100.0
        self.assertAlmostEqual(suff["current_resolvable_delta_pct"], expected_pct, places=4)

        run_dicts = [{"id": i + 1, "title": f"Run {i + 1}"} for i in range(4)]
        cons = compute_run_consistency(
            run_dicts,
            metric_spec=spec_mj,
            ci_target_mode="relative",
            ci_target_pct=2.5,
            run_series=list(zip(run_dicts, mj_runs)),
        )
        self.assertAlmostEqual(
            cons["current_resolvable_delta"],
            math.sqrt(2.0) * float(cons["ci_half_width"]),
            places=6,
        )

    def test_project_precision_migration_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_proj_prec_") as td:
            db_path = Path(td) / "legacy_prec.db"
            db.init_db(db_path)

            # Simulate legacy `project` table containing only `target_ci_moe_ms` (no ci_target_mode / ci_target_pct)
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute("PRAGMA foreign_keys = OFF;")
                conn.execute("DROP TABLE project;")
                conn.execute(
                    """
                    CREATE TABLE project (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        description TEXT,
                        target_runs_per_case INTEGER NOT NULL DEFAULT 3,
                        min_valid_shots_per_run INTEGER NOT NULL DEFAULT 30,
                        target_ci_moe_ms REAL NOT NULL DEFAULT 2.0,
                        ts_created TEXT NOT NULL,
                        ts_last_modified TEXT NOT NULL,
                        is_published INTEGER NOT NULL DEFAULT 0,
                        require_restart_between_cases INTEGER NOT NULL DEFAULT 1,
                        target_game_exe TEXT
                    );
                    """
                )
                conn.execute(
                    "INSERT INTO project (name, target_ci_moe_ms, ts_created, ts_last_modified) "
                    "VALUES ('Legacy Target Proj', 1.75, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');"
                )
                conn.commit()
                conn.execute("PRAGMA foreign_keys = ON;")

            # First migration adds columns; second run is an idempotent no-op
            with db.get_connection(db_path) as conn:
                self.assertTrue(db.ensure_project_target_ci_column(conn))
                self.assertFalse(db.ensure_project_target_ci_column(conn))
                row = conn.execute(
                    "SELECT target_ci_moe_ms, ci_target_mode, ci_target_pct FROM project WHERE name = 'Legacy Target Proj';"
                ).fetchone()
                self.assertAlmostEqual(float(row["target_ci_moe_ms"]), 1.75, places=6)
                self.assertEqual(row["ci_target_mode"], "relative")
                self.assertAlmostEqual(float(row["ci_target_pct"]), 2.5, places=6)

            services.invalidate_summary_cache()
            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                pid = services.create_project(
                    "Strict Bench Project",
                    ci_target_mode="relative",
                    ci_target_pct=1.0,
                    target_ci_moe_ms=2.0,
                )
                projs = {p["id"]: p for p in services.list_projects()}
                self.assertEqual(projs[pid]["ci_target_mode"], "relative")
                self.assertAlmostEqual(projs[pid]["ci_target_pct"], 1.0, places=6)

                services.update_project(
                    pid,
                    name="Strict Bench Project",
                    ci_target_mode="absolute",
                    target_ci_moe_ms=3.5,
                    ci_target_pct=1.0,
                )
                projs2 = {p["id"]: p for p in services.list_projects()}
                self.assertEqual(projs2[pid]["ci_target_mode"], "absolute")
                self.assertAlmostEqual(projs2[pid]["target_ci_moe_ms"], 3.5, places=6)

                # Quick-switch helper from Workbench Consistency Banner
                updated = services.update_project_precision_target(
                    pid,
                    ci_target_mode="relative",
                    ci_target_pct=5.0,
                )
                self.assertEqual(updated["ci_target_mode"], "relative")
                self.assertAlmostEqual(updated["ci_target_pct"], 5.0, places=6)

    def test_efficiency_runs_chart_dual_axis_and_empty_state(self) -> None:
        pal = echart_palette(dark=True)
        runs = [
            {
                "id": 101,
                "title": "Run 1",
                "hw_telemetry": {"avg_gpu_power_w": 395.0, "avg_gpu_clock_mhz": 2745, "avg_gpu_temp_c": 66.0},
                "framerate_stats": {"avg_fps": 100.0},
                "gpu_work_metrics": {"mj_per_frame": 3950.0},
                "gpu_clock_mhz": 2745.0,
            },
            {
                "id": 102,
                "title": "Run 2",
                "hw_telemetry": {"avg_gpu_power_w": 410.0, "avg_gpu_clock_mhz": 2760, "avg_gpu_temp_c": 68.0},
                "framerate_stats": {"avg_fps": 102.5},
                "gpu_work_metrics": {"mj_per_frame": 4000.0},
                "gpu_clock_mhz": 2760.0,
            },
            {
                "id": 103,
                "title": "Run 3",
                "hw_telemetry": {"avg_gpu_power_w": 388.0, "avg_gpu_clock_mhz": 2730, "avg_gpu_temp_c": 67.0},
                "framerate_stats": {"avg_fps": 99.5},
                "gpu_work_metrics": {"mj_per_frame": 3899.5},
                "gpu_clock_mhz": 2730.0,
            },
        ]

        opt = build_efficiency_runs_chart(runs, pal)
        self.assertIsNotNone(opt)
        assert opt is not None
        self.assertEqual(opt["xAxis"]["data"], ["Run 1", "Run 2", "Run 3"])
        self.assertIsInstance(opt["yAxis"], list)
        self.assertEqual(len(opt["yAxis"]), 2)
        self.assertIn("mJ/frame", opt["yAxis"][0]["name"])
        self.assertIn("GPU Power", opt["yAxis"][1]["name"])
        self.assertEqual(opt["yAxis"][1]["position"], "right")

        series_by_type = {s["type"]: s for s in opt["series"]}
        self.assertIn("bar", series_by_type)
        self.assertIn("line", series_by_type)
        self.assertIn("Energy per Frame", series_by_type["bar"]["name"])
        self.assertIn("GPU Power", series_by_type["line"]["name"])
        # Pooled mean markLine + 95% CI markArea present on bars
        self.assertIn("markLine", series_by_type["bar"])
        self.assertIn("markArea", series_by_type["bar"])
        # Never falls back to PC Latency
        serialized = json.dumps(opt)
        self.assertNotIn("PC Latency", serialized)

        # Empty / missing power telemetry returns None cleanly (no error, no latency fallback)
        empty_runs = [
            {"id": 201, "title": "Run 1", "hw_telemetry": None, "gpu_work_metrics": {}, "framerate_stats": {}},
            {"id": 202, "title": "Run 2", "hw_telemetry": {"avg_gpu_power_w": None}, "gpu_work_metrics": {}},
        ]
        self.assertIsNone(build_efficiency_runs_chart(empty_runs, pal))
        self.assertIsNone(build_efficiency_runs_chart([], pal))


if __name__ == "__main__":
    unittest.main()
