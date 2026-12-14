from __future__ import annotations

import unittest

from analysis.patterns import PatternResult
from stats import build_consistency_banner, compute_run_consistency


class ConsistencyBannerTests(unittest.TestCase):
    def test_inconsistent_kw_warns_run_to_run_drift(self) -> None:
        banner = build_consistency_banner(kw_p=0.0021, n_runs=3, median_span_ms=5.4, case_pattern=None)
        self.assertIsNotNone(banner)
        assert banner is not None
        self.assertEqual(banner["severity"], "warning")
        self.assertEqual(banner["kind"], "inconsistent")
        self.assertIn("5.4 ms", banner["summary"])
        self.assertIn("differ significantly", banner["summary"])
        self.assertIn("thermal/power", banner["advice"])

    def test_consistent_with_sawtooth_drift_reports_wrap(self) -> None:
        pat = PatternResult(
            code="sawtooth_drift",
            label="Phase Drift",
            severity="warn",
            short_metric="~19.2 ms wrap",
            details={"wrap_amplitude_ms": 19.2},
        )
        banner = build_consistency_banner(kw_p=0.42, n_runs=3, median_span_ms=1.1, case_pattern=pat)
        self.assertIsNotNone(banner)
        assert banner is not None
        self.assertEqual(banner["kind"], "sawtooth_drift")
        self.assertIn("~19.2 ms wrap", banner["summary"])
        self.assertIn("oscillates", banner["summary"])

    def test_consistent_with_bimodal_suggests_reinitializing_pipeline(self) -> None:
        pat = {"code": "bimodal", "label": "Bimodal", "severity": "info", "details": {}}
        banner = build_consistency_banner(kw_p=0.31, n_runs=3, median_span_ms=1.2, case_pattern=pat)
        self.assertIsNotNone(banner)
        assert banner is not None
        self.assertEqual(banner["kind"], "bimodal")
        self.assertEqual(banner["severity"], "info")
        self.assertIn("re-initializing the test pipeline", banner["advice"])
        self.assertNotIn("capture/scaling", banner["advice"].lower())
        self.assertNotIn("lucky phase streak", banner["advice"].lower())

    def test_consistent_with_spikes_and_regime_shift(self) -> None:
        for code in ("spikes", "regime_shift"):
            banner = build_consistency_banner(
                kw_p=0.55,
                n_runs=4,
                median_span_ms=0.8,
                case_pattern={"code": code, "label": code, "severity": "warn", "details": {}},
            )
            self.assertIsNotNone(banner)
            assert banner is not None
            self.assertEqual(banner["kind"], code)
            self.assertEqual(banner["severity"], "warning")
            self.assertIn("intra-run anomalies", banner["summary"])

    def test_consistent_stable_low_sample_borderline_spread(self) -> None:
        stable = {"code": "stable", "label": "Stable", "severity": "ok", "details": {}}
        banner = build_consistency_banner(kw_p=0.1425, n_runs=3, median_span_ms=3.2, case_pattern=stable)
        self.assertIsNotNone(banner)
        assert banner is not None
        self.assertEqual(banner["kind"], "low_sample_borderline")
        self.assertEqual(banner["severity"], "info")
        self.assertIn("0.1425", banner["summary"])
        self.assertIn("3.2 ms", banner["summary"])
        self.assertIn("only 3 runs", banner["summary"])
        self.assertNotIn("50/50", banner["summary"])

    def test_consistent_stable_tight_spread_omits_banner(self) -> None:
        stable = {"code": "stable", "label": "Stable", "severity": "ok", "details": {}}
        # Tight spread with n=3 -> omitted
        self.assertIsNone(build_consistency_banner(kw_p=0.65, n_runs=3, median_span_ms=0.9, case_pattern=stable))
        # Tight spread (< 1 ms) even with borderline KW p -> omitted
        self.assertIsNone(build_consistency_banner(kw_p=0.08, n_runs=3, median_span_ms=0.4, case_pattern=stable))
        # n >= 4 even with 3.0 ms spread when consistent & stable -> omitted
        self.assertIsNone(build_consistency_banner(kw_p=0.35, n_runs=5, median_span_ms=3.0, case_pattern=stable))
        # n < 2 -> omitted
        self.assertIsNone(build_consistency_banner(kw_p=None, n_runs=1, median_span_ms=0.0, case_pattern=stable))

    def test_compute_run_consistency_passes_case_pattern_through(self) -> None:
        runs = [
            {
                "id": 1,
                "title": "Run 1",
                "measurements": [{"latency_ms": 24.0 + (i % 3) * 0.2, "is_excluded": 0} for i in range(20)],
            },
            {
                "id": 2,
                "title": "Run 2",
                "measurements": [{"latency_ms": 24.1 + (i % 3) * 0.2, "is_excluded": 0} for i in range(20)],
            },
        ]
        # Stable & tight -> banner omitted
        res_stable = compute_run_consistency(runs, case_pattern={"code": "stable", "details": {}})
        self.assertTrue(res_stable["is_consistent"])
        self.assertIsNone(res_stable["pattern"])

        # Same consistent runs with sawtooth_drift -> Phase Drift banner emitted
        res_drift = compute_run_consistency(
            runs,
            case_pattern={"code": "sawtooth_drift", "details": {"wrap_amplitude_ms": 16.5}},
        )
        self.assertTrue(res_drift["is_consistent"])
        self.assertIsNotNone(res_drift["pattern"])
        self.assertEqual(res_drift["pattern"]["kind"], "sawtooth_drift")
        self.assertIn("~16.5 ms wrap", res_drift["pattern"]["summary"])


if __name__ == "__main__":
    unittest.main()
