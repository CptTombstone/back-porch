from __future__ import annotations

import unittest

import numpy as np

from analysis.patterns import aggregate_case_patterns, classify_run_pattern


class TestWaveformPatternClassifier(unittest.TestCase):
    def test_sawtooth_drift_upward_and_downward(self) -> None:
        rng = np.random.default_rng(42)
        # 30-sample sawtooth with ~18 ms wraps every 9 shots (3 wraps total)
        period = 9
        base = 22.0
        amp = 18.0
        y_up = np.array(
            [base + (i % period) * (amp / (period - 1)) + rng.normal(0.0, 0.25) for i in range(30)]
        )
        res_up = classify_run_pattern(y_up)
        self.assertEqual(res_up.code, "sawtooth_drift")
        self.assertEqual(res_up.label, "Phase Drift")
        self.assertEqual(res_up.severity, "warn")
        self.assertAlmostEqual(res_up.details["wrap_amplitude_ms"], 18.0, delta=1.5)
        self.assertAlmostEqual(res_up.details["beat_period_shots"], 9.0, delta=0.5)
        self.assertGreater(res_up.details["r1"], 0.30)

        # Downward sawtooth (gradual drop + upward wrap jumps)
        y_down = np.array(
            [base + amp - (i % period) * (amp / (period - 1)) + rng.normal(0.0, 0.25) for i in range(30)]
        )
        res_down = classify_run_pattern(y_down)
        self.assertEqual(res_down.code, "sawtooth_drift")
        self.assertEqual(res_down.details["direction"], "downward")

    def test_bimodal_50_50_split(self) -> None:
        rng = np.random.default_rng(101)
        # 50/50 switching between two phase-locked tiers (~24 ms and ~38 ms)
        tiers = np.array([24.0 if (i % 2 == 0) else 38.0 for i in range(30)])
        rng.shuffle(tiers)
        # Ensure alternating enough not to be a single mid-run step
        tiers = np.array([24.0 if (i % 2 == 0) else 38.0 for i in range(30)])
        y = tiers + rng.normal(0.0, 0.7, size=30)

        res = classify_run_pattern(y)
        self.assertEqual(res.code, "bimodal")
        self.assertEqual(res.severity, "info")
        self.assertGreater(res.details["bc"], 0.555)
        self.assertGreaterEqual(res.details["gap_ms"], 10.0)

    def test_two_spike_stutter(self) -> None:
        rng = np.random.default_rng(7)
        y = 26.0 + rng.normal(0.0, 1.0, size=30)
        y[9] = 44.5
        y[22] = 47.2

        res = classify_run_pattern(y)
        self.assertEqual(res.code, "spikes")
        self.assertEqual(res.severity, "warn")
        self.assertEqual(res.details["spike_count"], 2)
        self.assertIn("2 spikes", res.short_metric)

    def test_mid_run_regime_shift(self) -> None:
        rng = np.random.default_rng(19)
        left = 25.0 + rng.normal(0.0, 0.9, size=15)
        right = 38.0 + rng.normal(0.0, 0.9, size=15)
        y = np.concatenate([left, right])

        res = classify_run_pattern(y)
        self.assertEqual(res.code, "regime_shift")
        self.assertEqual(res.severity, "warn")
        self.assertGreater(res.details["shift_ms"], 10.0)
        self.assertLess(res.details["p_value"], 0.01)

    def test_clean_uniform_noise_is_stable(self) -> None:
        rng = np.random.default_rng(55)
        # Uniform random jitter across a 12 ms frame-time window (e.g. 83 FPS V-Sync-off sampling)
        y = rng.uniform(22.0, 34.0, size=30)

        res = classify_run_pattern(y)
        self.assertEqual(res.code, "stable")
        self.assertEqual(res.severity, "ok")

    def test_insufficient_data(self) -> None:
        res = classify_run_pattern([20.0, 21.0, 22.0, 23.0, 24.0])
        self.assertEqual(res.code, "insufficient_data")

    def test_per_run_aggregation_prevents_boundary_false_sawtooth(self) -> None:
        # Three short upward-ramping runs WITHOUT internal wraps:
        # Concatenating them naively would create 2 fake wrap jumps at run boundaries (#30->#31, #60->#61)!
        # Evaluating per-run and aggregating must NEVER falsely classify this as sawtooth_drift.
        run1 = np.linspace(20.0, 36.0, 30)
        run2 = np.linspace(20.0, 36.0, 30)
        run3 = np.linspace(20.0, 36.0, 30)

        naive_concat = np.concatenate([run1, run2, run3])
        self.assertEqual(classify_run_pattern(naive_concat).code, "sawtooth_drift")

        per_run_results = [classify_run_pattern(r) for r in (run1, run2, run3)]
        for r in per_run_results:
            self.assertNotEqual(r.code, "sawtooth_drift")

        case_agg = aggregate_case_patterns(per_run_results)
        self.assertNotEqual(case_agg.code, "sawtooth_drift")

    def test_case_aggregation_majority_sawtooth(self) -> None:
        rng = np.random.default_rng(88)
        saw1 = np.array([20.0 + (i % 8) * 2.5 + rng.normal(0, 0.2) for i in range(30)])
        saw2 = np.array([21.0 + (i % 8) * 2.7 + rng.normal(0, 0.2) for i in range(30)])
        clean = rng.uniform(24.0, 32.0, size=30)

        agg = aggregate_case_patterns([classify_run_pattern(r) for r in (saw1, saw2, clean)])
        self.assertEqual(agg.code, "sawtooth_drift")
        self.assertEqual(agg.details["matching_runs"], 2)
        self.assertIn("wrap", agg.short_metric)


if __name__ == "__main__":
    unittest.main()
