from __future__ import annotations

import io
import logging
from pathlib import Path
import re
import unittest
import warnings

from matplotlib import font_manager as fm
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from ui.chart_renderers import (
    ChartConfig,
    _register_bundled_fonts,
    build_grouped_subtitle_pills,
    draw_chart,
    figure_size,
)
from ui.echart_helpers import MONO_FONT, build_group_bars_option, echart_palette
import ui.theme as theme


class _FakeNiceGuiApp:
    def __init__(self) -> None:
        self.routes: list[object] = []
        self.mounts: list[tuple[str, Path]] = []

    def add_static_files(self, url_path: str, local_directory: str | Path, **_kwargs: object) -> None:
        self.mounts.append((url_path, Path(local_directory)))
        self.routes.append(type("_Route", (), {"path": url_path})())


class TestBundledRobotoCondensedFonts(unittest.TestCase):
    def test_theme_constants_css_guardrails_and_idempotent_mount(self) -> None:
        self.assertEqual(theme.FONT_FAMILY_NAME, "Roboto Condensed")
        self.assertIn("'Roboto Condensed'", theme.FONT_SANS)
        self.assertTrue(theme.BUNDLED_FONTS_DIR.is_dir())

        # CRITICAL: Never use wildcard `* { font-family: ... }` that breaks Material Icons / mono
        self.assertIsNone(re.search(r"\*\s*\{[^}]*font-family", theme._THEME_CSS))
        self.assertIn("--ll-font-sans:", theme._THEME_CSS)
        self.assertIn("--ll-font-mono:", theme._THEME_CSS)
        self.assertIn("font-variant-numeric: tabular-nums;", theme._THEME_CSS)
        self.assertIn(".font-mono, code, pre", theme._THEME_CSS)

        head_html = theme._build_font_head_html()
        for fname in (
            "RobotoCondensed-Regular.ttf",
            "RobotoCondensed-Medium.ttf",
            "RobotoCondensed-SemiBold.ttf",
            "RobotoCondensed-Bold.ttf",
            "RobotoCondensed-Italic.ttf",
        ):
            self.assertIn(f"/fonts/{fname}", head_html)
        for weight in ("400", "500", "600", "700"):
            self.assertIn(f"font-weight: {weight};", head_html)
        self.assertIn("font-style: italic;", head_html)
        self.assertIn("font-display: swap;", head_html)
        self.assertIn('rel="preload" as="font" type="font/ttf" href="/fonts/RobotoCondensed-Regular.ttf"', head_html)
        self.assertIn('rel="preload" as="font" type="font/ttf" href="/fonts/RobotoCondensed-SemiBold.ttf"', head_html)
        self.assertIn("document.fonts.ready", head_html)

        fake_app = _FakeNiceGuiApp()
        first = theme.register_static_fonts(fake_app)
        second = theme.register_static_fonts(fake_app)
        self.assertTrue(first)
        self.assertFalse(second)
        self.assertEqual(len(fake_app.mounts), 1)
        self.assertEqual(fake_app.mounts[0][0], "/fonts")
        self.assertEqual(fake_app.mounts[0][1].resolve(), theme.BUNDLED_FONTS_DIR.resolve())

    def test_echart_options_default_to_roboto_condensed_and_preserve_mono_numbers(self) -> None:
        pal = echart_palette(dark=True)
        cases = [
            {
                "id": 1,
                "stats": {"count": 30, "geomean": 24.5, "median": 24.4, "stddev": 2.1},
            }
        ]
        opt = build_group_bars_option(cases, ["DLSS-FG X2"], pal, ["#76B900"])
        self.assertEqual(opt["textStyle"]["fontFamily"], theme.FONT_SANS)
        self.assertEqual(opt["yAxis"]["axisLabel"]["fontFamily"], theme.FONT_SANS)
        self.assertEqual(opt["xAxis"]["axisLabel"]["fontFamily"], MONO_FONT)
        self.assertEqual(opt["xAxis"]["nameTextStyle"]["fontFamily"], theme.FONT_SANS)

    def test_matplotlib_bundled_font_registration_and_zero_warning_render(self) -> None:
        # Missing folder must not crash
        missing = _register_bundled_fonts(Path("nonexistent_fonts_folder_xyz"))
        self.assertEqual(missing, [])

        # Idempotent registration of bundled TTFs
        before_count = len(fm.fontManager.ttflist)
        reg1 = _register_bundled_fonts()
        mid_count = len(fm.fontManager.ttflist)
        reg2 = _register_bundled_fonts()
        after_count = len(fm.fontManager.ttflist)

        self.assertEqual(len(reg1), 5)
        self.assertEqual(reg1, reg2)
        self.assertEqual(mid_count, after_count)
        self.assertGreaterEqual(mid_count, before_count)

        self.assertEqual(plt.rcParams["font.sans-serif"][:2], ["Roboto Condensed", "DejaVu Sans"])

        # Verify every weight/style resolves to the bundled RobotoCondensed TTF (NOT DejaVu Sans)
        expected = [
            (400, "normal", "RobotoCondensed-Regular.ttf"),
            (500, "normal", "RobotoCondensed-Medium.ttf"),
            (600, "normal", "RobotoCondensed-SemiBold.ttf"),
            (700, "normal", "RobotoCondensed-Bold.ttf"),
            (400, "italic", "RobotoCondensed-Italic.ttf"),
        ]
        for weight, style, filename in expected:
            resolved = Path(fm.findfont(fm.FontProperties(family="sans-serif", weight=weight, style=style)))
            self.assertEqual(resolved.name, filename, f"weight={weight}, style={style} resolved to {resolved}")

        # Verify explicit monospace remains monospace (not Roboto Condensed)
        mono_resolved = Path(fm.findfont(fm.FontProperties(family="monospace")))
        self.assertNotIn("RobotoCondensed", mono_resolved.name)

        # Render a real Chart Studio figure with compound subtitle pills & special glyphs -> 0 font warnings
        ref_data = {
            "system_profiles": [{"id": 1, "gpu": "RTX 5090", "cpu": "Ryzen 7 9800X3D"}],
            "operating_systems": [{"id": 1, "type": "Windows", "distro": "11 Pro", "version": "26300"}],
        }
        cases = [
            {
                "id": 10,
                "tested_app": "Cyberpunk 2077 (RT Overdrive)",
                "display_model": "LG 45GX950",
                "tested_resolution_w": 5120,
                "tested_resolution_h": 2160,
                "tested_refresh_rate_hz": 165,
                "tested_v_sync_condition": "OFF",
                "tested_vrr_condition": 1,
                "tested_framerate_cap": 158,
                "tested_framerate_cap_provider": "DRIVER",
                "tested_latency_reduction_tech": "Reflex",
                "input_stimulus": "MOUSE_MOVE",
                "input_action": "(L) Small Move",
                "system_profile_id": 1,
                "operating_system_id": 1,
                "app_settings_json": '{"path_tracing": true, "fov": 100, "window_mode": "BorderlessWindowed"}',
                "tech_stack": [
                    {
                        "technology_name": "DLSS-FG",
                        "vendor": "NVIDIA",
                        "mode": "FIXED",
                        "multiplier": 2,
                        "model_version": "310.9.16.0",
                        "quality_preset": "C",
                        "generates_frames": 1,
                    }
                ],
                "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT", "label": "OSLTT"},
                "stats": {"count": 30, "geomean": 24.1, "mean": 24.3, "median": 24.0, "min": 18.0, "max": 33.1, "stddev": 3.5},
                "stage_stats": {},
            },
            {
                "id": 11,
                "tested_app": "Cyberpunk 2077 (RT Overdrive)",
                "display_model": "LG 45GX950",
                "tested_resolution_w": 5120,
                "tested_resolution_h": 2160,
                "tested_refresh_rate_hz": 165,
                "tested_v_sync_condition": "OFF",
                "tested_vrr_condition": 1,
                "tested_framerate_cap": 158,
                "tested_framerate_cap_provider": "DRIVER",
                "tested_latency_reduction_tech": "Reflex",
                "input_stimulus": "MOUSE_MOVE",
                "input_action": "(L) Small Move",
                "system_profile_id": 1,
                "operating_system_id": 1,
                "app_settings_json": '{"path_tracing": true, "fov": 100, "window_mode": "BorderlessWindowed"}',
                "tech_stack": [],
                "latency_source": {"measurement_class": "HARDWARE_MEASUREMENT", "label": "OSLTT"},
                "stats": {"count": 30, "geomean": 34.7, "mean": 34.9, "median": 34.5, "min": 26.5, "max": 42.9, "stddev": 4.4},
                "stage_stats": {},
            },
        ]
        fm_logger = logging.getLogger("matplotlib.font_manager")
        log_records: list[logging.LogRecord] = []

        class _ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                log_records.append(record)

        handler = _ListHandler(level=logging.WARNING)
        fm_logger.addHandler(handler)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for ctype in ("bars", "vbars", "range", "scaling", "scaling_bands", "waterfall", "pareto"):
                    cfg = ChartConfig(
                        chart_type=ctype,
                        title="Roboto Condensed Test — ±1 SD · Δ -10.6 ms → ★",
                        subtitle_mode="auto",
                        dark_mode=True,
                    )
                    common_set, pills = build_grouped_subtitle_pills(cases, ref_data, cfg, total_measured=len(cases))
                    fig = Figure(figsize=figure_size(cfg.chart_type, len(cases)), dpi=150)
                    draw_chart(fig, cases, common_set, pills, cfg)
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=150)
                    self.assertGreater(len(buf.getvalue()), 2000)
                    svg_buf = io.BytesIO()
                    fig.savefig(svg_buf, format="svg")
                    self.assertIn(b"RobotoCondensed", svg_buf.getvalue())
        finally:
            fm_logger.removeHandler(handler)

        font_warnings = [str(w.message) for w in caught if "Glyph" in str(w.message) or "font" in str(w.message).lower()]
        self.assertEqual(font_warnings, [], f"Unexpected font warnings: {font_warnings}")
        fm_logs = [r.getMessage() for r in log_records]
        self.assertEqual(fm_logs, [], f"Unexpected matplotlib.font_manager logs: {fm_logs}")


if __name__ == "__main__":
    unittest.main()
