from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from capture.watcher import CaptureSettings
from stats import analyze_sampling_sufficiency, compute_run_consistency


def _centered_noise(n: int, sd: float) -> np.ndarray:
    """Deterministic zero-mean, exact sample-SD sequence for reproducible ANOVA tests."""
    lin = np.linspace(-1.0, 1.0, n)
    lin -= float(np.mean(lin))
    lin *= sd / float(np.std(lin, ddof=1))
    return lin


class TestSamplingSufficiency(unittest.TestCase):
    def test_low_icc_stable_case_converges(self) -> None:
        noise = _centered_noise(30, sd=1.8)
        runs = [
            (25.0 + noise).tolist(),
            (25.1 + noise).tolist(),
            (24.9 + noise).tolist(),
        ]
        res = analyze_sampling_sufficiency(runs, target_moe_ms=2.0)

        self.assertEqual(res["status"], "converged")
        self.assertEqual(res["verdict_label"], "Converged")
        self.assertEqual(res["severity"], "ok")
        self.assertEqual(res["run_count"], 3)
        self.assertEqual(res["total_samples"], 90)
        self.assertLess(res["icc"], 0.05)
        self.assertGreater(res["n_eff"], 75.0)
        self.assertLessEqual(res["moe_95_ms"], 2.0)
        self.assertEqual(res["additional_runs_needed"], 0)
        self.assertFalse(res["is_monotonic_drift"])
        self.assertIsNotNone(res["geomean_ci_low_ms"])
        self.assertIsNotNone(res["geomean_ci_high_ms"])

    def test_high_icc_stationary_lsfg_case_recommends_more_runs(self) -> None:
        # 6 runs oscillating like LSFG + WGC session-phase shifts, ~5 ms within-run SD
        run_means = [25.2, 17.6, 17.0, 16.7, 21.5, 24.7]
        noise = _centered_noise(30, sd=5.0)
        runs = [(m + noise).tolist() for m in run_means]

        res = analyze_sampling_sufficiency(runs, target_moe_ms=2.0)

        self.assertEqual(res["status"], "add_runs")
        self.assertEqual(res["verdict_label"], "Add Independent Runs")
        self.assertEqual(res["severity"], "warn")
        self.assertFalse(res["is_monotonic_drift"])
        self.assertGreaterEqual(res["icc"], 0.34)
        self.assertLessEqual(res["icc"], 0.42)
        self.assertGreater(res["between_error_share"], 0.90)
        self.assertGreater(res["moe_95_ms"], 3.5)
        self.assertLess(res["moe_95_ms"], 4.6)
        self.assertGreaterEqual(res["additional_runs_needed"], 8)
        self.assertLessEqual(res["additional_runs_needed"], 18)
        self.assertFalse(res["capped"])
        self.assertEqual(len(res["projections"]), 2)
        self.assertEqual(res["projections"][0]["add_runs"], 2)
        self.assertEqual(res["projections"][1]["add_runs"], 4)
        self.assertLess(res["projections"][1]["projected_moe_ms"], res["projections"][0]["projected_moe_ms"])
        self.assertIn("between runs", res["guidance"].lower())
        self.assertIn("+2 runs", res["guidance"])
        self.assertIn("+4 runs", res["guidance"])

    def test_monotonic_thermal_drift_flags_systemic_drift(self) -> None:
        noise = _centered_noise(30, sd=2.0)
        runs = [(m + noise).tolist() for m in (18.0, 20.0, 22.0, 24.0, 26.0)]

        res = analyze_sampling_sufficiency(runs, target_moe_ms=2.0)

        self.assertEqual(res["status"], "systemic_drift")
        self.assertEqual(res["verdict_label"], "Systemic Drift")
        self.assertEqual(res["severity"], "danger")
        self.assertTrue(res["is_monotonic_drift"])
        self.assertGreaterEqual(abs(res["drift_rho"]), 0.85)
        self.assertLessEqual(res["drift_p_value"], 0.05)
        self.assertEqual(res["drift_direction"], "upward")
        self.assertIsNone(res["additional_runs_needed"])
        self.assertIn("drift", res["guidance"].lower())

    def test_insufficient_runs_for_r_less_than_3(self) -> None:
        # R = 0
        r0 = analyze_sampling_sufficiency([], target_moe_ms=2.0)
        self.assertEqual(r0["status"], "insufficient_runs")
        self.assertEqual(r0["additional_runs_needed"], 3)

        # R = 1
        noise = _centered_noise(30, sd=2.5)
        r1 = analyze_sampling_sufficiency([(25.0 + noise).tolist()], target_moe_ms=2.0)
        self.assertEqual(r1["status"], "insufficient_runs")
        self.assertEqual(r1["additional_runs_needed"], 2)
        self.assertIsNotNone(r1["moe_95_ms"])

        # R = 2
        r2 = analyze_sampling_sufficiency([(25.0 + noise).tolist(), (25.2 + noise).tolist()], target_moe_ms=2.0)
        self.assertEqual(r2["status"], "insufficient_runs")
        self.assertEqual(r2["verdict_label"], "Need Baseline Runs")
        self.assertEqual(r2["additional_runs_needed"], 1)
        self.assertIsNotNone(r2["moe_95_ms"])
        self.assertEqual(len(r2["projections"]), 2)

    def test_within_run_dominated_recommends_add_samples_and_unbalanced_n0(self) -> None:
        # Large within-run variance, virtually zero between-run mean shift -> between_error_share < 0.5
        runs = [
            (30.0 + _centered_noise(15, sd=12.0)).tolist(),
            (30.1 + _centered_noise(20, sd=12.0)).tolist(),
            (29.9 + _centered_noise(25, sd=12.0)).tolist(),
        ]
        res = analyze_sampling_sufficiency(runs, target_moe_ms=2.0)
        self.assertEqual(res["status"], "add_samples")
        self.assertLess(res["between_error_share"], 0.5)
        # n0 = (60 - (15^2 + 20^2 + 25^2)/60) / (3 - 1) = (60 - 1250/60) / 2 = 19.5833...
        self.assertAlmostEqual(res["n0"], 19.5833, places=3)
        self.assertIn("within-run", res["guidance"].lower())

    def test_capped_forecast_and_compute_run_consistency_integration(self) -> None:
        # Huge between-run variance + tight 0.5 ms target -> caps at 25 additional runs
        noise = _centered_noise(30, sd=2.0)
        runs_raw = [(m + noise).tolist() for m in (20.0, 45.0, 22.0, 44.0)]
        res = analyze_sampling_sufficiency(runs_raw, target_moe_ms=0.5)
        self.assertEqual(res["status"], "add_runs")
        self.assertTrue(res["capped"])
        self.assertEqual(res["additional_runs_needed"], 25)
        self.assertIn(">25 more runs", res["guidance"])

        # Verify compute_run_consistency embeds sufficiency with custom target_moe_ms
        run_dicts = [
            {
                "id": idx + 1,
                "title": f"Run {idx + 1}",
                "measurements": [{"latency_ms": float(v), "is_excluded": 0} for v in rv],
            }
            for idx, rv in enumerate(runs_raw)
        ]
        cons = compute_run_consistency(run_dicts, target_moe_ms=0.5)
        self.assertIn("sufficiency", cons)
        self.assertEqual(cons["sufficiency"]["status"], "add_runs")
        self.assertTrue(cons["sufficiency"]["capped"])

    def test_target_precision_ms_setting_persists(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_prec_set_") as td:
            p = Path(td) / "lab_settings.json"
            CaptureSettings(target_precision_ms=1.25).save(p)
            loaded = CaptureSettings.load(p)
            self.assertAlmostEqual(loaded.target_precision_ms, 1.25, places=4)


if __name__ == "__main__":
    unittest.main()
