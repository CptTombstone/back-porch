from __future__ import annotations

import copy
import math
import unittest

import numpy as np

from analysis.waveform import analyze_waveform, apply_oled_dedip_filter, normalize_waveform
from ui.echart_helpers import build_waveform_overlay_option, echart_palette


class TestOledDedipFilter(unittest.TestCase):
    def test_removes_oled_refresh_dips_including_trailing_boundary_dip(self) -> None:
        # 200 samples at dt = 0.1 ms (0.0 .. 19.9 ms)
        dt_ms = 0.1
        n = 200
        times = [round(i * dt_ms, 4) for i in range(n)]
        vals = [100.0] * n

        # Inject 0.5-0.8 ms downward dips to 20% at 2.25 ms (~22..29), 6.7 ms (~67..74),
        # 13.4 ms (~134..139), and a 0.4 ms dip right on the final samples (196..199)
        for lo, hi in ((22, 30), (67, 75), (134, 140), (196, 200)):
            for i in range(lo, hi):
                vals[i] = 20.0

        orig_copy = list(vals)
        filtered = apply_oled_dedip_filter(times, vals, window_ms=1.0)

        # Input strictly unmutated
        self.assertEqual(vals, orig_copy)
        self.assertEqual(len(filtered), n)
        # Entire plateau flattened cleanly back to 100% (including final-sample dip)
        for i, v in enumerate(filtered):
            self.assertAlmostEqual(v, 100.0, places=6, msg=f"Dip remained at idx={i} (t={times[i]} ms): {v}")

    def test_zero_edge_shift_on_rising_staircase_and_falling_edge(self) -> None:
        dt_ms = 0.05  # 20 kHz sampling -> radius = 10 samples for 1.0 ms window
        n = 300
        times = [round(i * dt_ms, 4) for i in range(n)]

        # 1. Rising staircase: 0% for t < 3.0 ms (idx < 60),
        #    intermediate 540 Hz frame step (1.85 ms = 37 samples, idx 60..96) at 35%,
        #    full plateau 100% for idx >= 97 (t >= 4.85 ms)
        stair = [0.0] * 60 + [35.0] * 37 + [100.0] * (n - 97)
        filt_stair = apply_oled_dedip_filter(times, stair, window_ms=1.0)

        # Exact bit-for-bit preservation of edge onsets and 1.85 ms intermediate step!
        self.assertEqual(filt_stair[:60], [0.0] * 60)
        self.assertEqual(filt_stair[60:97], [35.0] * 37)
        self.assertEqual(filt_stair[97:], [100.0] * (n - 97))

        # Now add an OLED dip (0.6 ms = 12 samples) onto the 100% plateau -> dip removed, edges still exact!
        stair_with_dip = list(stair)
        for i in range(150, 162):
            stair_with_dip[i] = 20.0
        filt_dip = apply_oled_dedip_filter(times, stair_with_dip, window_ms=1.0)
        self.assertEqual(filt_dip[:60], [0.0] * 60)
        self.assertEqual(filt_dip[60:97], [35.0] * 37)
        self.assertEqual(filt_dip[97:], [100.0] * (n - 97))

        # 2. Falling edge: 100% for idx < 100, 0% for idx >= 100
        falling = [100.0] * 100 + [0.0] * (n - 100)
        filt_fall = apply_oled_dedip_filter(times, falling, window_ms=1.0)
        self.assertEqual(filt_fall[:100], [100.0] * 100)
        self.assertEqual(filt_fall[100:], [0.0] * (n - 100))

    def test_commutes_with_strictly_increasing_affine_transform(self) -> None:
        dt_ms = 0.1
        n = 150
        times = [round(i * dt_ms, 4) for i in range(n)]
        baseline_adc = 240.0
        plateau_adc = 3440.0
        raw_adc = [baseline_adc] * 40 + [baseline_adc + 0.4 * (plateau_adc - baseline_adc)] * 25 + [plateau_adc] * (n - 65)
        for i in range(95, 102):
            raw_adc[i] = baseline_adc + 0.15 * (plateau_adc - baseline_adc)

        # Path A: filter raw ADC, then normalize to 0-100%
        filt_raw = apply_oled_dedip_filter(times, raw_adc, window_ms=1.0)
        norm_after = normalize_waveform(np.asarray(filt_raw), baseline_adc, plateau_adc)

        # Path B: normalize to 0-100%, then filter
        norm_before = normalize_waveform(np.asarray(raw_adc), baseline_adc, plateau_adc)
        filt_norm = apply_oled_dedip_filter(times, norm_before.tolist(), window_ms=1.0)

        for a, b in zip(norm_after.tolist(), filt_norm):
            self.assertAlmostEqual(a, b, places=5)

    def test_immutability_and_edge_cases_and_non_finite_safety(self) -> None:
        # Empty & short inputs
        self.assertEqual(apply_oled_dedip_filter([], [], window_ms=1.0), [])
        self.assertEqual(apply_oled_dedip_filter([0.0], [50.0], window_ms=1.0), [50.0])
        self.assertEqual(apply_oled_dedip_filter([0.0, 0.1], [50.0, 100.0], window_ms=1.0), [50.0, 100.0])

        # Mismatched lengths & window_ms <= 0
        self.assertEqual(apply_oled_dedip_filter([0.0, 0.1], [1.0, 2.0, 3.0], window_ms=1.0), [1.0, 2.0, 3.0])
        self.assertEqual(apply_oled_dedip_filter([0.0, 0.1, 0.2], [100.0, 10.0, 100.0], window_ms=0.0), [100.0, 10.0, 100.0])
        self.assertEqual(apply_oled_dedip_filter([0.0, 0.1, 0.2], [100.0, 10.0, 100.0], window_ms=-1.0), [100.0, 10.0, 100.0])

        # Non-finite values must not poison neighboring samples
        times = [i * 0.1 for i in range(20)]
        vals = [100.0] * 20
        vals[8] = float("nan")
        vals[12] = float("inf")
        vals[4] = 20.0
        snap = list(vals)
        out = apply_oled_dedip_filter(times, vals, window_ms=1.0)
        # Input untouched
        self.assertTrue(math.isnan(vals[8]))
        self.assertEqual(vals[4], snap[4])
        # Dip at 4 removed; neighbors of NaN/inf stay finite 100.0
        self.assertAlmostEqual(out[4], 100.0, places=6)
        self.assertAlmostEqual(out[7], 100.0, places=6)
        self.assertAlmostEqual(out[9], 100.0, places=6)
        self.assertAlmostEqual(out[11], 100.0, places=6)
        self.assertAlmostEqual(out[13], 100.0, places=6)


class TestWaveformOverlayIntegrationAndDeclutter(unittest.TestCase):
    def _build_fixture_shots(self) -> tuple[list[dict], dict]:
        # Build 2 synthetic shots with OLED dips on the 100% plateau
        dt_ms = 0.1
        n = 120
        times = [round(i * dt_ms, 3) for i in range(n)]
        adc_vals = [100.0] * 30 + [3100.0] * (n - 30)
        for i in range(60, 66):
            adc_vals[i] = 600.0
        norm_vals = normalize_waveform(np.asarray(adc_vals), 100.0, 3100.0).tolist()

        wf_a = analyze_waveform(
            np.asarray(adc_vals, dtype=np.int16),
            sample_interval_us=100.0,
            stock_latency_ms=3.0,
            click_time_ms=0.0,
        )
        raw_pts = [[times[i], round(adc_vals[i], 2)] for i in range(n)]
        norm_pts = [[times[i], round(norm_vals[i], 2)] for i in range(n)]

        shots = [
            {
                "sample_row_id": 101,
                "shot_number": 1,
                "is_excluded": False,
                "flags": list(wf_a.flags),
                "stock_ms": 3.0,
                "t_centroid_ms": wf_a.t_centroid_ms,
                "t10_ms": wf_a.t10_ms,
                "t50_ms": wf_a.t50_ms,
                "t90_ms": wf_a.t90_ms,
                "interp_step_count": wf_a.interp_step_count,
                "norm_points": copy.deepcopy(norm_pts),
                "raw_points": copy.deepcopy(raw_pts),
            },
            {
                "sample_row_id": 102,
                "shot_number": 2,
                "is_excluded": False,
                "flags": [],
                "stock_ms": 3.2,
                "t_centroid_ms": wf_a.t_centroid_ms,
                "t10_ms": wf_a.t10_ms,
                "t50_ms": wf_a.t50_ms,
                "t90_ms": wf_a.t90_ms,
                "interp_step_count": wf_a.interp_step_count,
                "norm_points": copy.deepcopy(norm_pts),
                "raw_points": copy.deepcopy(raw_pts),
            },
        ]
        summary = {
            "mean_stock_ms": 3.1,
            "mean_centroid_ms": wf_a.t_centroid_ms,
            "mean_t50_ms": wf_a.t50_ms,
            "mean_t90_ms": wf_a.t90_ms,
        }
        return shots, summary

    def test_dedip_toggle_is_strictly_display_only_and_preserves_raw_reference_lines(self) -> None:
        shots, summary = self._build_fixture_shots()
        before_shots = copy.deepcopy(shots)
        pal = echart_palette(dark=True)

        opt_raw = build_waveform_overlay_option(shots, summary, pal, y_mode="normalized", show_t50_t90=True, oled_dedip=False)
        opt_filt = build_waveform_overlay_option(shots, summary, pal, y_mode="normalized", show_t50_t90=True, oled_dedip=True)

        # Stored shot dictionaries & arrays strictly untouched
        self.assertEqual(shots, before_shots)

        # Raw trace has the dip (~16.7%) at idx 62; filtered display trace removes it (~100%)
        raw_y_dip = opt_raw["series"][0]["data"][62][1]
        filt_y_dip = opt_filt["series"][0]["data"][62][1]
        self.assertLess(raw_y_dip, 30.0)
        self.assertAlmostEqual(filt_y_dip, 100.0, places=1)

        # All vertical reference lines (Mean Stock, Mean Centroid, t50, t90) remain bit-identical
        raw_marks = opt_raw["series"][-1]["markLine"]["data"]
        filt_marks = opt_filt["series"][-1]["markLine"]["data"]
        self.assertEqual(raw_marks, filt_marks)

    def test_selected_shot_declutters_background_and_restores_when_cleared(self) -> None:
        shots, summary = self._build_fixture_shots()
        pal = echart_palette(dark=True)

        # Full background opacity when Geomean Composite is off and no shot is selected
        opt_plain = build_waveform_overlay_option(shots, summary, pal, selected_shot_id=None, show_geomean_composite=False)
        self.assertAlmostEqual(opt_plain["series"][0]["lineStyle"]["opacity"], 0.30, places=2)

        # Gently dimmed background opacity when Geomean Composite is active by default
        opt_comp = build_waveform_overlay_option(shots, summary, pal, selected_shot_id=None, show_geomean_composite=True)
        bg_comp = next(s for s in opt_comp["series"] if s.get("id") != "geomean_composite" and s.get("data"))
        self.assertAlmostEqual(bg_comp["lineStyle"]["opacity"], 0.22, places=2)

        # Further decluttered background opacity when a specific shot is selected
        opt_sel = build_waveform_overlay_option(shots, summary, pal, selected_shot_id=101)
        bg_ser = next(
            s
            for s in opt_sel["series"]
            if "(Selected)" not in s["name"] and s.get("id") != "geomean_composite" and s.get("data")
        )
        sel_ser = next(s for s in opt_sel["series"] if "(Selected)" in s["name"])
        self.assertGreaterEqual(bg_ser["lineStyle"]["opacity"], 0.16)
        self.assertLessEqual(bg_ser["lineStyle"]["opacity"], 0.20)
        self.assertEqual(sel_ser["lineStyle"]["opacity"], 1.0)


if __name__ == "__main__":
    unittest.main()
