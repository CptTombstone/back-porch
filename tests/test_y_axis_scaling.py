from __future__ import annotations

import math
import unittest

import numpy as np

from ui.echart_helpers import (
    FRAMERATE_Y_PRESETS,
    FRAMETIME_Y_PRESETS,
    build_case_framerate_timeline_option,
    build_case_frametime_timeline_option,
    build_run_framerate_scatter_option,
    build_run_frametime_option,
    default_y_scale_pref,
    echart_palette,
    format_y_scale_button_label,
    is_default_y_scale,
    normalize_y_scale_pref,
    resolve_primary_y_axis_bounds,
)
from ui.workbench import _ensure_overlay_prefs, _get_y_scale_pref, _set_y_scale_pref


def _make_run_fixture(
    ft_values: list[float],
    *,
    run_id: int = 1,
    title: str = "Run 1",
) -> tuple[dict, list[dict], np.ndarray, np.ndarray]:
    ft_arr = np.asarray(ft_values, dtype=np.float64)
    el_arr = np.cumsum(np.where(np.isfinite(ft_arr) & (ft_arr > 0.0), ft_arr, 10.0)) / 1000.0
    samples: list[dict] = []
    for idx, (t_s, ft) in enumerate(zip(el_arr.tolist(), ft_arr.tolist()), start=1):
        if math.isfinite(ft) and ft > 0.0:
            samples.append(
                {
                    "sample_index": idx,
                    "timestamp_s": round(t_s, 4),
                    "frametime_ms": ft,
                    "fps": 1000.0 / ft,
                }
            )
    valid_ft = ft_arr[np.isfinite(ft_arr) & (ft_arr > 0.0)]
    avg_ft = float(np.mean(valid_ft))
    p99_ft = float(np.percentile(valid_ft, 99))
    avg_fps = 1000.0 / avg_ft
    stats = {
        "avg_fps": avg_fps,
        "median": avg_fps,
        "avg_ft_ms": avg_ft,
        "p99_ft_ms": p99_ft,
    }
    run_dict = {
        "id": run_id,
        "title": title,
        "frametime_array": ft_arr,
        "frametime_elapsed_s": el_arr,
        "framerate_stats": stats,
        "framerate_samples": samples,
    }
    return run_dict, samples, ft_arr, el_arr


class TestPrimaryYAxisScaling(unittest.TestCase):
    def setUp(self) -> None:
        self.pal = echart_palette(dark=True)

    def test_auto_preserves_baseline_and_does_not_stretch_for_fast_overlay(self) -> None:
        # ~100 FPS game trace (10 ms/frame) + SC Render Thread overlay at 380-400 FPS
        run_d, samples, ft_arr, el_arr = _make_run_fixture([10.0] * 120)
        rwf = [(0, run_d, samples)]
        stats = run_d["framerate_stats"]
        render_ov = [
            {
                "name": "SC Render Thread Ceiling",
                "color": "#a855f7",
                "render_target": "primary",
                "points": [[i, 380.0 + (i % 21)] for i in range(len(samples))],
            },
            {
                "name": "SC Main Thread Ceiling",
                "color": "#38bdf8",
                "render_target": "primary",
                "points": [[i, 62.0] for i in range(len(samples))],
            },
        ]

        opt_l2_auto = build_case_framerate_timeline_option(
            rwf,
            stats,
            self.pal,
            fps_window_ms=1000.0,
            overlay_traces=render_ov,
            y_scale=default_y_scale_pref(),
        )
        self.assertLessEqual(float(opt_l2_auto["yAxis"]["max"]), 140.0)

        render_ov_l3 = [
            {
                "name": "SC Render Thread Ceiling",
                "color": "#a855f7",
                "render_target": "primary",
                "points": [[float(el_arr[i]), 395.0] for i in range(len(samples))],
            },
        ]
        opt_l3_auto = build_run_framerate_scatter_option(
            samples,
            stats,
            self.pal,
            frametime_array=ft_arr,
            frametime_elapsed_s=el_arr,
            overlay_traces=render_ov_l3,
            y_scale={"mode": "auto", "min": None, "max": None, "preset": None},
        )
        self.assertLessEqual(float(opt_l3_auto["yAxis"]["max"]), 140.0)

    def test_fit_all_expands_cleanly_to_enclose_fast_and_slow_primary_overlays(self) -> None:
        run_d, samples, ft_arr, el_arr = _make_run_fixture([10.0] * 100)
        rwf = [(0, run_d, samples)]
        stats = run_d["framerate_stats"]
        overlays_l2 = [
            {
                "name": "SC Render Thread Ceiling",
                "color": "#a855f7",
                "render_target": "primary",
                "points": [[i, 350.0 + (i % 51)] for i in range(len(samples))],  # up to 400 FPS
            },
            {
                "name": "SC Main Thread Ceiling",
                "color": "#38bdf8",
                "render_target": "primary",
                "points": [[i, 58.0 + (i % 5)] for i in range(len(samples))],  # ~60 FPS
            },
        ]
        fit_pref = {"mode": "fit_all", "min": None, "max": None, "preset": None}
        opt_l2 = build_case_framerate_timeline_option(
            rwf, stats, self.pal, overlay_traces=overlays_l2, y_scale=fit_pref
        )
        self.assertLessEqual(float(opt_l2["yAxis"]["min"]), 58.0)
        self.assertGreaterEqual(float(opt_l2["yAxis"]["min"]), 0.0)
        self.assertGreaterEqual(float(opt_l2["yAxis"]["max"]), 400.0)

        overlays_l3 = [
            {
                "name": "SC Render Thread Ceiling",
                "color": "#a855f7",
                "render_target": "primary",
                "points": [[float(el_arr[i]), 390.0] for i in range(len(samples))],
            },
            {
                "name": "SC Main Thread Ceiling",
                "color": "#38bdf8",
                "render_target": "primary",
                "points": [[float(el_arr[i]), 60.0] for i in range(len(samples))],
            },
        ]
        opt_l3 = build_run_framerate_scatter_option(
            samples,
            stats,
            self.pal,
            frametime_array=ft_arr,
            frametime_elapsed_s=el_arr,
            overlay_traces=overlays_l3,
            y_scale=fit_pref,
        )
        self.assertLessEqual(float(opt_l3["yAxis"]["min"]), 60.0)
        self.assertGreaterEqual(float(opt_l3["yAxis"]["max"]), 390.0)

    def test_full_raw_includes_extreme_stutter_spike_and_ignores_invalid_artifacts(self) -> None:
        # 99 stable ~10 ms frames + one 120 ms stutter spike
        ft_vals = [10.0 + (i % 3) * 0.2 for i in range(99)] + [120.0]
        run_d, samples, ft_arr, el_arr = _make_run_fixture(ft_vals)
        rwf = [(0, run_d, samples)]
        stats = run_d["framerate_stats"]

        # Auto (Core) keeps baseline readable instead of flattening against isolated 120 ms spike
        opt_auto_l2 = build_case_frametime_timeline_option(
            rwf, stats, self.pal, y_scale={"mode": "auto"}
        )
        self.assertLess(float(opt_auto_l2["yAxis"]["max"]), 40.0)

        # Full Fit (Raw) spans the full 120 ms spike on both L2 and L3
        opt_raw_l2 = build_case_frametime_timeline_option(
            rwf, stats, self.pal, y_scale={"mode": "full_raw"}
        )
        self.assertEqual(float(opt_raw_l2["yAxis"]["min"]), 0.0)
        self.assertGreaterEqual(float(opt_raw_l2["yAxis"]["max"]), 120.0)

        opt_raw_l3 = build_run_frametime_option(
            samples,
            stats,
            self.pal,
            frametime_array=ft_arr,
            frametime_elapsed_s=el_arr,
            y_scale={"mode": "full_raw"},
        )
        self.assertEqual(float(opt_raw_l3["yAxis"]["min"]), 0.0)
        self.assertGreaterEqual(float(opt_raw_l3["yAxis"]["max"]), 120.0)

        # Direct resolver ignores NaN, +inf, -inf, 0, and negative artifacts safely
        y_lo, y_hi = resolve_primary_y_axis_bounds(
            [10.0, 11.0, float("nan"), float("inf"), -5.0, 0.0],
            kind="frametime",
            y_scale={"mode": "full_raw"},
            raw_primary_vals=[10.0, 120.0, float("nan"), float("-inf"), 0.0, -3.0],
            overlay_traces=[
                {
                    "name": "GPU Busy",
                    "render_target": "primary",
                    "points": [[0, 8.5], [1, float("nan")], [2, float("inf")], [3, -1.0]],
                }
            ],
        )
        self.assertTrue(math.isfinite(y_lo) and math.isfinite(y_hi))
        self.assertEqual(y_lo, 0.0)
        self.assertGreaterEqual(y_hi, 120.0)
        self.assertLess(y_hi, 160.0)

    def test_mode_aware_presets_and_markline_clamping(self) -> None:
        run_d, samples, ft_arr, el_arr = _make_run_fixture([16.0] * 60)
        run_d["framerate_stats"]["p99_ft_ms"] = 45.0  # above 0-20 ms preset
        rwf = [(0, run_d, samples)]
        stats = run_d["framerate_stats"]

        for _lo, hi in FRAMETIME_Y_PRESETS:
            lo_r, hi_r = resolve_primary_y_axis_bounds(
                [16.0] * 10, kind="frametime", y_scale={"mode": "preset", "preset": hi}
            )
            self.assertEqual((lo_r, hi_r), (0.0, float(hi)))

        for _lo, hi in FRAMERATE_Y_PRESETS:
            lo_r, hi_r = resolve_primary_y_axis_bounds(
                [100.0] * 10, kind="framerate", y_scale={"mode": "preset", "preset": hi}
            )
            self.assertEqual((lo_r, hi_r), (0.0, float(hi)))

        # Out-of-range P99 markLine (45 ms) is omitted when preset is 0-20 ms so ECharts doesn't stretch/overlap
        opt_preset_ft = build_case_frametime_timeline_option(
            rwf, stats, self.pal, y_scale={"mode": "preset", "preset": 20.0}
        )
        self.assertEqual(float(opt_preset_ft["yAxis"]["min"]), 0.0)
        self.assertEqual(float(opt_preset_ft["yAxis"]["max"]), 20.0)
        primary_s = opt_preset_ft["series"][0]
        self.assertTrue(primary_s.get("clip"))
        y_marks = [m["yAxis"] for m in primary_s["markLine"]["data"] if "yAxis" in m]
        self.assertIn(16.0, y_marks)
        self.assertNotIn(45.0, y_marks)
        # Vertical run-boundary xAxis markLine is still preserved
        x_marks = [m["xAxis"] for m in primary_s["markLine"]["data"] if "xAxis" in m]
        self.assertTrue(len(x_marks) >= 1)

    def test_custom_full_half_open_and_invalid_bounds(self) -> None:
        primary = [90.0, 95.0, 100.0, 105.0]
        overlays = [
            {"name": "SC Render Thread Ceiling", "render_target": "primary", "points": [[0, 320.0], [1, 340.0]]}
        ]

        # Full bounds
        self.assertEqual(
            resolve_primary_y_axis_bounds(
                primary, kind="framerate", y_scale={"mode": "custom", "min": 60, "max": 240}
            ),
            (60.0, 240.0),
        )

        # Half-open: min only -> max resolved dynamically via fit_all (includes 340 FPS overlay)
        lo_min_only, hi_min_only = resolve_primary_y_axis_bounds(
            primary,
            kind="framerate",
            overlay_traces=overlays,
            y_scale={"mode": "custom", "min": 50, "max": None},
        )
        self.assertEqual(lo_min_only, 50.0)
        self.assertGreaterEqual(hi_min_only, 340.0)

        # Half-open: max only -> min resolved dynamically via fit_all (< max)
        lo_max_only, hi_max_only = resolve_primary_y_axis_bounds(
            primary,
            kind="framerate",
            y_scale={"mode": "custom", "min": None, "max": 200},
        )
        self.assertEqual(hi_max_only, 200.0)
        self.assertGreaterEqual(lo_max_only, 0.0)
        self.assertLess(lo_max_only, 200.0)

        # Half-open max below fit_all min clamps lower cleanly to 0.0 (never inverted)
        lo_tight, hi_tight = resolve_primary_y_axis_bounds(
            primary,
            kind="framerate",
            y_scale={"mode": "custom", "min": None, "max": 50},
        )
        self.assertEqual((lo_tight, hi_tight), (0.0, 50.0))

        # Invalid min >= max rejected cleanly and falls back to auto
        self.assertEqual(normalize_y_scale_pref({"mode": "custom", "min": 200, "max": 100})["mode"], "auto")
        self.assertEqual(normalize_y_scale_pref({"mode": "custom", "min": 100, "max": 100})["mode"], "auto")
        self.assertEqual(normalize_y_scale_pref({"mode": "custom", "min": None, "max": 0})["mode"], "auto")

        auto_lo, auto_hi = resolve_primary_y_axis_bounds(primary, kind="framerate", y_scale={"mode": "auto"})
        inv_lo, inv_hi = resolve_primary_y_axis_bounds(
            primary, kind="framerate", y_scale={"mode": "custom", "min": 240, "max": 60}
        )
        self.assertEqual((inv_lo, inv_hi), (auto_lo, auto_hi))

    def test_dual_grid_hwinfo_strip_axes_remain_untouched(self) -> None:
        run_d, samples, ft_arr, el_arr = _make_run_fixture([10.0] * 40)
        rwf = [(0, run_d, samples)]
        stats = run_d["framerate_stats"]

        strip_l2 = [
            {
                "name": "GPU Temperature",
                "unit": "°C",
                "color": "#f97316",
                "render_target": "strip",
                "is_flag": False,
                "points": [[i, 55.0 + (i % 6)] for i in range(40)],
            },
            {
                "name": "GPU Power",
                "unit": "W",
                "color": "#eab308",
                "render_target": "strip",
                "is_flag": False,
                "points": [[i, 420.0 + (i % 15)] for i in range(40)],
            },
        ]
        strip_l3 = [
            {
                **strip_l2[0],
                "points": [[float(el_arr[i]), 55.0 + (i % 6)] for i in range(40)],
            },
            {
                **strip_l2[1],
                "points": [[float(el_arr[i]), 420.0 + (i % 15)] for i in range(40)],
            },
        ]

        # Compare auto vs preset 0-360 FPS on dual-grid L2 & L3 Framerate
        fps_auto_l2 = build_case_framerate_timeline_option(
            rwf, stats, self.pal, strip_traces=strip_l2, y_scale={"mode": "auto"}
        )
        fps_preset_l2 = build_case_framerate_timeline_option(
            rwf, stats, self.pal, strip_traces=strip_l2, y_scale={"mode": "preset", "preset": 360}
        )
        self.assertEqual(len(fps_preset_l2["yAxis"]), 3)
        self.assertEqual((fps_preset_l2["yAxis"][0]["min"], fps_preset_l2["yAxis"][0]["max"]), (0.0, 360.0))
        # Strip axes yAxis[1] (°C) and yAxis[2] (W) are 100% identical regardless of primary Y-scale
        self.assertEqual(fps_preset_l2["yAxis"][1], fps_auto_l2["yAxis"][1])
        self.assertEqual(fps_preset_l2["yAxis"][2], fps_auto_l2["yAxis"][2])

        # Same check for L2 Frametime & L3 Frametime/Framerate
        ft_auto_l3 = build_run_frametime_option(
            samples, stats, self.pal, frametime_array=ft_arr, frametime_elapsed_s=el_arr, strip_traces=strip_l3
        )
        ft_custom_l3 = build_run_frametime_option(
            samples,
            stats,
            self.pal,
            frametime_array=ft_arr,
            frametime_elapsed_s=el_arr,
            strip_traces=strip_l3,
            y_scale={"mode": "custom", "min": 5.0, "max": 25.0},
        )
        self.assertEqual((ft_custom_l3["yAxis"][0]["min"], ft_custom_l3["yAxis"][0]["max"]), (5.0, 25.0))
        self.assertEqual(ft_custom_l3["yAxis"][1], ft_auto_l3["yAxis"][1])
        self.assertEqual(ft_custom_l3["yAxis"][2], ft_auto_l3["yAxis"][2])

        fps_auto_l3 = build_run_framerate_scatter_option(
            samples, stats, self.pal, frametime_array=ft_arr, frametime_elapsed_s=el_arr, strip_traces=strip_l3
        )
        fps_preset_l3 = build_run_framerate_scatter_option(
            samples,
            stats,
            self.pal,
            frametime_array=ft_arr,
            frametime_elapsed_s=el_arr,
            strip_traces=strip_l3,
            y_scale={"mode": "preset", "preset": 240},
        )
        self.assertEqual((fps_preset_l3["yAxis"][0]["min"], fps_preset_l3["yAxis"][0]["max"]), (0.0, 240.0))
        self.assertEqual(fps_preset_l3["yAxis"][1], fps_auto_l3["yAxis"][1])
        self.assertEqual(fps_preset_l3["yAxis"][2], fps_auto_l3["yAxis"][2])

    def test_frametime_and_framerate_prefs_are_independent_and_labels_format_cleanly(self) -> None:
        ui_state: dict = {}
        prefs = _ensure_overlay_prefs(ui_state)
        self.assertTrue(is_default_y_scale(_get_y_scale_pref(prefs, kind="frametime"), kind="frametime"))
        self.assertTrue(is_default_y_scale(_get_y_scale_pref(prefs, kind="framerate"), kind="framerate"))

        _set_y_scale_pref(prefs, {"mode": "preset", "preset": 33}, kind="frametime")
        _set_y_scale_pref(prefs, {"mode": "fit_all"}, kind="framerate")

        ft_p = _get_y_scale_pref(prefs, kind="frametime")
        fps_p = _get_y_scale_pref(prefs, kind="framerate")
        self.assertEqual(ft_p["mode"], "preset")
        self.assertEqual(ft_p["preset"], 33.0)
        self.assertEqual(fps_p["mode"], "fit_all")

        # Verify toolbar pill labels
        self.assertEqual(format_y_scale_button_label({"mode": "auto"}, kind="framerate"), "Y: Auto")
        self.assertEqual(format_y_scale_button_label({"mode": "fit_all"}, kind="framerate"), "Y: Fit All")
        self.assertEqual(format_y_scale_button_label({"mode": "full_raw"}, kind="frametime"), "Y: Full Fit")
        self.assertEqual(format_y_scale_button_label(ft_p, kind="frametime"), "Y: 0–33 ms")
        self.assertEqual(format_y_scale_button_label({"mode": "preset", "preset": 360}, kind="framerate"), "Y: 0–360")
        self.assertEqual(
            format_y_scale_button_label({"mode": "custom", "min": 60, "max": 240}, kind="framerate"),
            "Y: 60–240",
        )
        self.assertEqual(
            format_y_scale_button_label({"mode": "custom", "min": 0, "max": None}, kind="framerate"),
            "Y: 0–Auto",
        )

    def test_axis_tooltip_deduplicates_and_interpolates_sparse_overlays(self) -> None:
        from ui.theme import _NEAREST_TOOLTIP_JS

        self.assertIn("window.__llBuildAxisTooltipItems", _NEAREST_TOOLTIP_JS)
        self.assertIn("_sampleSeriesAtX", _NEAREST_TOOLTIP_JS)

        run_d, samples, ft_arr, el_arr = _make_run_fixture([10.0] * 40)
        opt = build_run_framerate_scatter_option(
            samples,
            run_d["framerate_stats"],
            self.pal,
            frametime_array=ft_arr,
            frametime_elapsed_s=el_arr,
        )
        fmt_js = str(opt["tooltip"].get(":formatter") or "")
        self.assertIn("window.__llBuildAxisTooltipItems", fmt_js)
        self.assertIn("seen[sName]", fmt_js)


if __name__ == "__main__":
    unittest.main()
