from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest

from capture.watcher import CaptureSettings
from ui.echart_helpers import (
    build_case_timeline_option,
    build_group_bars_option,
    build_group_range_option,
    echart_palette,
    echart_renderer_for_points,
)
import ui.theme as theme


class TestUiDensity(unittest.TestCase):
    def test_settings_ui_density_default_roundtrip_and_invalid_fallback(self) -> None:
        # Default is comfortable
        self.assertEqual(CaptureSettings().ui_density, "comfortable")

        with tempfile.TemporaryDirectory(prefix="llab_density_") as td:
            p = Path(td) / "lab_settings.json"

            # Missing file -> defaults to comfortable
            self.assertEqual(CaptureSettings.load(p).ui_density, "comfortable")

            # Round-trip compact
            CaptureSettings(ui_density="compact").save(p)
            self.assertEqual(CaptureSettings.load(p).ui_density, "compact")

            # Round-trip comfortable (case-insensitive normalization)
            CaptureSettings(ui_density="COMFORTABLE").save(p)
            self.assertEqual(CaptureSettings.load(p).ui_density, "comfortable")

            # Invalid value in JSON -> falls back cleanly to comfortable
            for bad_val in ("huge", "xl", "", None, 123):
                p.write_text(json.dumps({"ui_density": bad_val}), encoding="utf-8")
                self.assertEqual(CaptureSettings.load(p).ui_density, "comfortable")

            # Missing ui_density key in legacy settings JSON -> defaults to comfortable
            p.write_text(json.dumps({"pair_window_s": 90}), encoding="utf-8")
            self.assertEqual(CaptureSettings.load(p).ui_density, "comfortable")

    def test_chart_font_sizes_and_density_helpers(self) -> None:
        self.assertEqual(theme.normalize_ui_density("compact"), "compact")
        self.assertEqual(theme.normalize_ui_density("COMFORTABLE"), "comfortable")
        self.assertEqual(theme.normalize_ui_density("unknown"), "comfortable")
        self.assertEqual(theme.normalize_ui_density(None), "comfortable")

        comfy = theme.chart_font_sizes("comfortable")
        compact = theme.chart_font_sizes("compact")
        fallback = theme.chart_font_sizes("bogus")
        self.assertEqual(fallback, comfy)

        for key in ("axis_label", "axis_name", "data_label", "legend", "tooltip", "mark_label", "annotation"):
            self.assertEqual(
                comfy[key] - compact[key],
                2,
                f"Expected comfortable {key} to be 2px larger than compact ({comfy[key]} vs {compact[key]})",
            )

        # Verify SVG vs Canvas threshold helper
        self.assertEqual(echart_renderer_for_points(30), "svg")
        self.assertEqual(echart_renderer_for_points(300), "svg")
        self.assertEqual(echart_renderer_for_points(800), "svg")
        self.assertEqual(echart_renderer_for_points(2000), "canvas")

    def test_theme_root_scale_css_and_no_fixed_px_tailwind_micro_text(self) -> None:
        self.assertIn("html.density-comfortable", theme._THEME_CSS)
        self.assertIn("font-size: 19px;", theme._THEME_CSS)
        self.assertIn("html.density-compact", theme._THEME_CSS)
        self.assertIn("font-size: 16px;", theme._THEME_CSS)

        js_comfy = theme.apply_density_js("comfortable")
        js_compact = theme.apply_density_js("compact")
        self.assertIn("density-comfortable", js_comfy)
        self.assertIn("density-compact", js_compact)
        self.assertIn("chart.resize()", js_comfy)

        # Ensure no fixed text-[...px] Tailwind classes crept back into main.py or ui/*.py
        repo_root = Path(__file__).resolve().parent.parent
        checked_files = [repo_root / "main.py", *(repo_root / "ui").glob("*.py")]
        offenders: list[str] = []
        rx = re.compile(r"text-\[\d+(?:\.\d+)?px\]")
        for fpath in checked_files:
            txt = fpath.read_text(encoding="utf-8")
            for m in rx.finditer(txt):
                offenders.append(f"{fpath.name}: {m.group(0)}")
        self.assertEqual(offenders, [], f"Found hardcoded fixed-px Tailwind text classes: {offenders}")

    def test_echart_builders_scale_typography_with_density(self) -> None:
        pal_comfy = echart_palette(dark=True, density="comfortable")
        pal_compact = echart_palette(dark=True, density="compact")

        cases = [
            {
                "id": 1,
                "stats": {
                    "count": 30,
                    "geomean": 24.5,
                    "median": 24.4,
                    "mean": 24.6,
                    "stddev": 2.1,
                    "min": 20.0,
                    "p5": 21.0,
                    "p95": 28.0,
                    "max": 30.0,
                },
            }
        ]
        bars_comfy = build_group_bars_option(cases, ["#1 DLSS-FG"], pal_comfy, ["#76B900"])
        bars_compact = build_group_bars_option(cases, ["#1 DLSS-FG"], pal_compact, ["#76B900"])
        self.assertEqual(bars_comfy["xAxis"]["axisLabel"]["fontSize"], 13)
        self.assertEqual(bars_compact["xAxis"]["axisLabel"]["fontSize"], 11)
        self.assertIn("13px", bars_comfy["series"][1][":renderItem"])
        self.assertIn("11px", bars_compact["series"][1][":renderItem"])

        rng_comfy = build_group_range_option(cases, ["#1 DLSS-FG"], pal_comfy, ["#76B900"])
        rng_compact = build_group_range_option(cases, ["#1 DLSS-FG"], pal_compact, ["#76B900"])
        self.assertIn("13px", rng_comfy["graphic"][0]["style"]["font"])
        self.assertIn("11px", rng_compact["graphic"][0]["style"]["font"])

        sample_ms = [
            {"id": i + 1, "sample_row_id": i + 1, "sample_index": i + 1, "latency_ms": 22.0 + (i % 4), "is_excluded": 0}
            for i in range(10)
        ]
        run_obj = {
            "id": 9,
            "title": "Run 1",
            "measurements": sample_ms,
            "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT"},
            "stats": cases[0]["stats"],
        }
        runs_with_vals = [(0, run_obj, [m["latency_ms"] for m in sample_ms], set())]
        tl_comfy = build_case_timeline_option(runs_with_vals, cases[0]["stats"], pal_comfy)
        tl_compact = build_case_timeline_option(runs_with_vals, cases[0]["stats"], pal_compact)
        self.assertEqual(tl_comfy["yAxis"]["axisLabel"]["fontSize"], 13)
        self.assertEqual(tl_compact["yAxis"]["axisLabel"]["fontSize"], 11)
        self.assertEqual(tl_comfy["xAxis"]["nameTextStyle"]["fontSize"], 13)
        self.assertEqual(tl_compact["xAxis"]["nameTextStyle"]["fontSize"], 11)


if __name__ == "__main__":
    unittest.main()
