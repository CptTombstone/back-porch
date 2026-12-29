from __future__ import annotations

import copy
import math
import unittest

from analysis.waveform import build_geomean_composite_waveform
from ui.echart_helpers import build_waveform_overlay_option, echart_palette


def _make_staircase_trace(
    onset_ms: float,
    *,
    t_end_ms: float = 120.0,
    dt_ms: float = 0.2,
    baseline: float = 0.0,
    shelf_val: float = 40.0,
    shelf_width_ms: float = 3.0,
    plateau: float = 100.0,
    dip_offsets_ms: tuple[float, ...] = (),
    dip_width_ms: float = 0.6,
    dip_val: float = 20.0,
) -> dict:
    n = int(round(t_end_ms / dt_ms)) + 1
    times = [round(i * dt_ms, 4) for i in range(n)]
    vals: list[float] = []
    for t in times:
        if t < onset_ms:
            v = baseline
        elif t < onset_ms + shelf_width_ms:
            v = shelf_val
        else:
            v = plateau
        for d_off in dip_offsets_ms:
            d_start = onset_ms + d_off
            if d_start <= t < d_start + dip_width_ms:
                v = dip_val
                break
        vals.append(v)
    return {
        "onset_ms": onset_ms,
        "times_ms": times,
        "values": vals,
        "is_excluded": False,
        "flags": [],
    }


def _value_at(comp: dict, target_t: float) -> float:
    ts = comp["times_ms"]
    vs = comp["values"]
    idx = min(range(len(ts)), key=lambda i: abs(ts[i] - target_t))
    return float(vs[idx])


class TestGeomeanCompositeWaveform(unittest.TestCase):
    def test_geomean_anchor_accuracy_and_sharp_staircase_preservation(self) -> None:
        # Onsets [20, 40, 80] -> geometric mean = 40.0 ms (arithmetic mean would be 46.67 ms)
        traces = [
            _make_staircase_trace(20.0, t_end_ms=110.0, dt_ms=0.2, shelf_val=40.0, shelf_width_ms=3.0),
            _make_staircase_trace(40.0, t_end_ms=110.0, dt_ms=0.2, shelf_val=40.0, shelf_width_ms=3.0),
            _make_staircase_trace(80.0, t_end_ms=130.0, dt_ms=0.2, shelf_val=40.0, shelf_width_ms=3.0),
        ]
        snapshot = copy.deepcopy(traces)
        comp = build_geomean_composite_waveform(traces, dedip=False)

        self.assertIsNotNone(comp)
        assert comp is not None
        # Zero mutation of input traces
        self.assertEqual(traces, snapshot)

        self.assertEqual(comp["trace_count"], 3)
        self.assertAlmostEqual(comp["geomean_onset_ms"], 40.0, places=6)

        # Sharp step preserved at exact geomean onset (40.0 ms), NOT smeared or shifted to 46.67 ms!
        self.assertAlmostEqual(_value_at(comp, 38.5), 0.0, places=2)
        self.assertAlmostEqual(_value_at(comp, 39.6), 0.0, places=2)
        # Intermediate 40% shelf cleanly preserved from 40.0 .. 43.0 ms
        self.assertAlmostEqual(_value_at(comp, 41.5), 40.0, places=2)
        # Full 100% plateau cleanly reached right after 43.0 ms
        self.assertAlmostEqual(_value_at(comp, 44.0), 100.0, places=2)
        self.assertAlmostEqual(_value_at(comp, 55.0), 100.0, places=2)

    def test_zero_and_negative_baseline_safety(self) -> None:
        traces = [
            _make_staircase_trace(25.0, baseline=0.0, shelf_val=35.0, plateau=100.0),
            _make_staircase_trace(36.0, baseline=-0.5, shelf_val=35.0, plateau=100.0),
            _make_staircase_trace(50.0, baseline=-0.25, shelf_val=35.0, plateau=100.0),
        ]
        comp = build_geomean_composite_waveform(traces, dedip=False)
        self.assertIsNotNone(comp)
        assert comp is not None
        self.assertTrue(all(math.isfinite(v) for v in comp["values"]))
        self.assertTrue(all(math.isfinite(t) for t in comp["times_ms"]))
        expected_gm = math.exp((math.log(25.0) + math.log(36.0) + math.log(50.0)) / 3.0)
        self.assertAlmostEqual(comp["geomean_onset_ms"], expected_gm, places=6)
        # Pre-onset baseline is finite and near -0.25
        self.assertAlmostEqual(_value_at(comp, expected_gm - 4.0), -0.25, places=2)

    def test_oled_dedip_removes_phase_shifted_dips_and_preserves_geomean_onset(self) -> None:
        # Three traces at onsets [20, 40, 80] each with 0.6 ms dips on the plateau (even overlapping in aligned time!)
        traces = [
            _make_staircase_trace(20.0, dt_ms=0.1, shelf_val=40.0, shelf_width_ms=3.0, dip_offsets_ms=(10.0, 15.0)),
            _make_staircase_trace(40.0, dt_ms=0.1, shelf_val=40.0, shelf_width_ms=3.0, dip_offsets_ms=(10.0, 15.0)),
            _make_staircase_trace(80.0, dt_ms=0.1, shelf_val=40.0, shelf_width_ms=3.0, dip_offsets_ms=(10.0, 15.0)),
        ]
        comp_raw = build_geomean_composite_waveform(traces, dedip=False)
        comp_dedip = build_geomean_composite_waveform(traces, dedip=True, dedip_window_ms=1.0)
        assert comp_raw is not None and comp_dedip is not None

        # Without dedip, aligned dip at 40 + 10.2 = 50.2 ms drops to ~20%
        self.assertLess(_value_at(comp_raw, 50.2), 40.0)
        # With dedip=True, plateau is cleanly flattened to 100% while onset & 40% shelf stay exact at 40.0 ms!
        self.assertAlmostEqual(comp_dedip["geomean_onset_ms"], 40.0, places=6)
        self.assertAlmostEqual(_value_at(comp_dedip, 39.2), 0.0, places=2)
        self.assertAlmostEqual(_value_at(comp_dedip, 41.5), 40.0, places=2)
        self.assertAlmostEqual(_value_at(comp_dedip, 50.2), 100.0, places=1)
        self.assertAlmostEqual(_value_at(comp_dedip, 55.2), 100.0, places=1)

    def test_exclusion_faults_zero_onset_empty_and_single_trace_edge_cases(self) -> None:
        self.assertIsNone(build_geomean_composite_waveform([]))

        bad_only = [
            {**_make_staircase_trace(30.0), "is_excluded": True},
            {**_make_staircase_trace(30.0), "flags": ["spike_rebound"]},
            {**_make_staircase_trace(30.0), "onset_ms": 0.0},
            {**_make_staircase_trace(30.0), "onset_ms": -5.0},
            {**_make_staircase_trace(30.0), "onset_ms": float("nan")},
            {"onset_ms": 30.0, "times_ms": [], "values": []},
        ]
        self.assertIsNone(build_geomean_composite_waveform(bad_only))

        # Single valid trace alongside excluded/faulted traces returns that single trace cleanly
        good = _make_staircase_trace(33.5, dt_ms=0.5, t_end_ms=60.0)
        comp_one = build_geomean_composite_waveform([*bad_only, good])
        self.assertIsNotNone(comp_one)
        assert comp_one is not None
        self.assertEqual(comp_one["trace_count"], 1)
        self.assertAlmostEqual(comp_one["geomean_onset_ms"], 33.5, places=6)
        self.assertEqual(len(comp_one["times_ms"]), len(good["times_ms"]))

    def test_waveform_overlay_option_default_selected_and_toggle_off_states(self) -> None:
        t1 = _make_staircase_trace(20.0, t_end_ms=90.0, dt_ms=0.5)
        t2 = _make_staircase_trace(80.0, t_end_ms=110.0, dt_ms=0.5)
        shots = [
            {
                "sample_row_id": 1,
                "shot_number": 1,
                "stock_ms": 20.0,
                "is_excluded": False,
                "flags": [],
                "norm_points": [[x, y] for x, y in zip(t1["times_ms"], t1["values"])],
                "raw_points": [[x, 100.0 + 30.0 * y] for x, y in zip(t1["times_ms"], t1["values"])],
            },
            {
                "sample_row_id": 2,
                "shot_number": 2,
                "stock_ms": 80.0,
                "is_excluded": False,
                "flags": [],
                "norm_points": [[x, y] for x, y in zip(t2["times_ms"], t2["values"])],
                "raw_points": [[x, 100.0 + 30.0 * y] for x, y in zip(t2["times_ms"], t2["values"])],
            },
        ]
        summary = {"mean_stock_ms": 50.0, "mean_centroid_ms": 52.0}
        pal = echart_palette(dark=True)

        # 1. Default view (no shot selected, Geomean ON): bright solid foreground composite + dimmed background
        opt_def = build_waveform_overlay_option(shots, summary, pal, show_geomean_composite=True)
        comp_matches = [s for s in opt_def["series"] if s.get("id") == "geomean_composite"]
        self.assertEqual(len(comp_matches), 1)
        series_ids = [s.get("id") for s in opt_def["series"] if s.get("id") is not None]
        self.assertEqual(len(series_ids), len(set(series_ids)))
        comp_ser = comp_matches[0]
        self.assertEqual(comp_ser["name"], "Geomean Composite (2 traces)")
        self.assertEqual(comp_ser["lineStyle"]["opacity"], 1.0)
        self.assertNotEqual(comp_ser["lineStyle"].get("type"), "dashed")
        self.assertFalse(comp_ser["silent"])
        self.assertGreater(comp_ser["z"], 10)

        # 2. Specific shot selected: selected shot on top (z=18), Geomean Composite becomes subtle dashed ref (z=14)
        opt_sel = build_waveform_overlay_option(shots, summary, pal, selected_shot_id=1, show_geomean_composite=True)
        comp_ref_matches = [s for s in opt_sel["series"] if s.get("id") == "geomean_composite"]
        self.assertEqual(len(comp_ref_matches), 1)
        comp_ref = comp_ref_matches[0]
        sel_ser = next(s for s in opt_sel["series"] if "(Selected)" in s["name"])
        self.assertEqual(comp_ref["lineStyle"]["type"], "dashed")
        self.assertAlmostEqual(comp_ref["lineStyle"]["opacity"], 0.45, places=2)
        self.assertLess(comp_ref["z"], sel_ser["z"])

        # 3. Geomean toggled OFF: no composite series and full background opacity restored
        opt_off = build_waveform_overlay_option(shots, summary, pal, show_geomean_composite=False)
        self.assertFalse(any(s.get("id") == "geomean_composite" for s in opt_off["series"]))
        self.assertAlmostEqual(opt_off["series"][0]["lineStyle"]["opacity"], 0.30, places=2)

        # 4. Raw ADC mode works seamlessly
        opt_raw = build_waveform_overlay_option(shots, summary, pal, y_mode="raw", show_geomean_composite=True)
        comp_raw = next(s for s in opt_raw["series"] if s.get("id") == "geomean_composite")
        self.assertGreater(max(pt[1] for pt in comp_raw["data"]), 2500.0)


if __name__ == "__main__":
    unittest.main()
