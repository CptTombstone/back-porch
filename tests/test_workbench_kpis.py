from __future__ import annotations

import unittest

from analysis.metrics import format_metric_value, get_metric_spec
from ui.colors import OVERLAY_TAG_TONES_DARK, build_case_pill_specs
from ui.workbench_helpers import KPI_CARD_ORDER, build_case_kpi_cards


class TestBuildCaseKpiCards(unittest.TestCase):
    def test_full_hw_e2e_and_presentmon_case_all_four_cards(self) -> None:
        data = {
            "runs": [{"id": 1, "has_osltt": True}],
            "case_primary_metric": "osltt_stock_ms",
            "aggregate_stats": {
                "count": 48,
                "geomean": 43.12,
                "median": 44.60,
                "stddev": 2.35,
                "p95": 48.20,
                "p99": 50.10,
            },
            "aggregate_display_framerate_stats": {
                "source": "display",
                "is_full_frame": True,
                "count": 4456,
                "avg_fps": 157.3,
                "p1_low_fps": 112.7,
                "p01_low_fps": 88.4,
                "median": 158.1,
                "stddev": 5.2,
                "avg_ft_ms": 6.357,
                "median_ft_ms": 6.32,
                "stddev_ft_ms": 0.85,
                "p99_ft_ms": 8.88,
            },
            "aggregate_present_framerate_stats": {
                "source": "present",
                "is_full_frame": True,
                "count": 4456,
                "avg_fps": 157.5,
                "p1_low_fps": 47.7,
                "avg_ft_ms": 6.349,
                "p99_ft_ms": 20.96,
            },
            "aggregate_framerate_stats": {
                "source": "display",
                "is_full_frame": True,
                "count": 4456,
                "avg_fps": 157.3,
                "p1_low_fps": 112.7,
                "avg_ft_ms": 6.357,
                "p99_ft_ms": 8.88,
            },
            "pooled_hw_telemetry": {
                "avg_gpu_power_w": 593.0,
                "avg_gpu_clock_mhz": 2985.0,
                "avg_gpu_temp_c": 61.5,
            },
            "pooled_gpu_work": {
                "mj_per_frame": 3769.87,
                "gpu_work_index_pct": 94.2,
            },
        }

        cards = build_case_kpi_cards(data)
        self.assertEqual([c["key"] for c in cards], list(KPI_CARD_ORDER))
        by_key = {c["key"]: c for c in cards}

        # 1. Latency (HW E2E)
        lat = by_key["latency"]
        self.assertTrue(lat["available"])
        self.assertEqual(lat["primary_value"], format_metric_value("osltt_stock_ms", 43.12))
        self.assertEqual(lat["secondary_lines"][0], "Geomean HW E2E")
        self.assertEqual(lat["source_prefix"], "Geomean")
        self.assertEqual(lat["source_tag"], "HW E2E")
        self.assertEqual(lat["secondary_lines"][1], "StdDev: ±2.35 ms")
        self.assertEqual(lat["secondary_lines"][2], "P95: 48.20 ms")
        self.assertIn("Hardware E2E (OSLTT)", lat["tooltip"])
        self.assertIn("Valid samples: 48", lat["tooltip"])

        # 2. Framerate (Display primary; Present metrics omitted from card body, retained in tooltip)
        fps = by_key["framerate"]
        self.assertTrue(fps["available"])
        self.assertEqual(fps["primary_value"], "157.3 FPS")
        self.assertEqual(fps["source_prefix"], "Average")
        self.assertEqual(fps["source_tag"], "Display")
        self.assertEqual(fps["secondary_lines"], ["Average Display", "Median: 158.1 FPS", "1% Low: 112.7 FPS"])
        self.assertIn("Present 1% Low: 47.7 FPS", fps["tooltip"])
        self.assertIn("4,456 frames", fps["tooltip"])

        # 3. Frametime (Display primary; Present metrics omitted from card body, retained in tooltip)
        ft = by_key["frametime"]
        self.assertTrue(ft["available"])
        self.assertEqual(ft["primary_value"], "6.36 ms")
        self.assertEqual(ft["source_prefix"], "Average")
        self.assertEqual(ft["source_tag"], "Display")
        self.assertEqual(ft["secondary_lines"], ["Average Display", "Median: 6.32 ms", "P99: 8.88 ms"])
        self.assertIn("Present P99: 20.96 ms", ft["tooltip"])

        # 4. Efficiency (FPS/W + Avg GPU W + Effective FPS)
        eff = by_key["efficiency"]
        self.assertTrue(eff["available"])
        expected_fps_w = 157.3 / 593.0
        self.assertEqual(eff["primary_value"], format_metric_value("pm_fps_per_watt", expected_fps_w))
        self.assertEqual(eff["primary_value"], "0.27 FPS/W")
        self.assertEqual(eff["secondary_lines"][0], "593W Avg · 157.3 FPS")
        self.assertIn("3770 mJ/frame", eff["tooltip"])
        self.assertIn("593 W", eff["tooltip"])

    def test_presentmon_only_sw_pc_latency_and_no_power_telemetry(self) -> None:
        data = {
            "runs": [{"id": 10, "has_osltt": False}],
            "case_primary_metric": "pm_pc_latency_ms",
            "aggregate_stats": {
                "count": 1200,
                "geomean": 28.45,
                "median": 28.10,
                "stddev": 1.15,
                "p95": 31.00,
            },
            "aggregate_framerate_stats": {
                "source": "present",
                "is_full_frame": True,
                "count": 1200,
                "avg_fps": 144.0,
                "p1_low_fps": 118.5,
                "avg_ft_ms": 6.944,
                "p99_ft_ms": 8.44,
            },
            "pooled_hw_telemetry": {},
            "pooled_gpu_work": {},
        }

        cards = {c["key"]: c for c in build_case_kpi_cards(data)}

        self.assertTrue(cards["latency"]["available"])
        self.assertEqual(cards["latency"]["primary_value"], "28.45 ms")
        self.assertEqual(cards["latency"]["secondary_lines"][0], "Geomean SW PC")
        self.assertEqual(cards["latency"]["source_tag"], "SW PC")
        self.assertEqual(cards["latency"]["secondary_lines"][1], "StdDev: ±1.15 ms")
        self.assertEqual(cards["latency"]["secondary_lines"][2], "P95: 31.00 ms")
        self.assertIn("Software PC Latency (PresentMon)", cards["latency"]["tooltip"])

        self.assertTrue(cards["framerate"]["available"])
        self.assertEqual(cards["framerate"]["primary_value"], "144.0 FPS")

        self.assertTrue(cards["frametime"]["available"])
        self.assertEqual(cards["frametime"]["primary_value"], "6.94 ms")

        self.assertFalse(cards["efficiency"]["available"])
        self.assertEqual(cards["efficiency"]["primary_value"], "—")
        self.assertEqual(cards["efficiency"]["secondary_lines"], ["No power telemetry"])

    def test_osltt_only_run_leaves_fps_frametime_efficiency_unavailable(self) -> None:
        data = {
            "runs": [{"id": 2, "has_osltt": True}],
            "case_primary_metric": "osltt_stock_ms",
            "aggregate_stats": {"count": 30, "geomean": 19.8, "median": 19.5},
        }
        cards = {c["key"]: c for c in build_case_kpi_cards(data)}

        self.assertTrue(cards["latency"]["available"])
        self.assertEqual(cards["latency"]["primary_value"], "19.80 ms")
        for key in ("framerate", "frametime", "efficiency"):
            self.assertFalse(cards[key]["available"])
            self.assertEqual(cards[key]["primary_value"], "—")
            self.assertNotIn("0", cards[key]["primary_value"])

    def test_planned_zero_run_case_and_none_input_degrade_cleanly(self) -> None:
        for empty_payload in (None, {}, {"runs": [], "aggregate_stats": {"count": 0}}):
            cards = build_case_kpi_cards(empty_payload)
            self.assertEqual([c["key"] for c in cards], list(KPI_CARD_ORDER))
            for card in cards:
                self.assertFalse(card["available"])
                self.assertEqual(card["primary_value"], "—")
                self.assertEqual(card["secondary_lines"], ["No runs yet"])

    def test_efficiency_unit_registered_and_pill_groups_split_cleanly(self) -> None:
        spec = get_metric_spec("pm_fps_per_watt")
        self.assertEqual(spec.unit, "FPS/W")
        self.assertTrue(spec.higher_is_better)
        self.assertEqual(spec.decimals, 2)

        tc = {
            "id": 173,
            "component_profile_badges": {
                "motherboard": "BIOS 3205 · eCLK 104",
                "ram": "DDR5-6200 1:1 CL28",
                "cpu": "PBO +200 MHz",
                "gpu": "Everyday OC",
            },
            "tech_stack": [
                {"technology_name": "DLSS-FG", "vendor": "NVIDIA", "generates_frames": 1, "multiplier": 3},
                {"technology_name": "Reflex", "vendor": "NVIDIA", "reduces_latency": 1},
            ],
        }
        pills = build_case_pill_specs(tc, dark_mode=True, show_scene_tag=False)
        hw_pills = [p for p in pills if p.get("group") == "hardware"]
        pipe_pills = [p for p in pills if p.get("group") == "pipeline"]
        self.assertEqual(len(hw_pills), 4)
        self.assertGreaterEqual(len(pipe_pills), 2)
        # Ensure every hardware pill uses a valid defined tone class (regression guard for GPU pill outline)
        for p in hw_pills:
            cls_tokens = set(str(p["css_class"]).split())
            self.assertTrue(cls_tokens & set(OVERLAY_TAG_TONES_DARK.keys()), f"Missing valid tone class on {p}")


if __name__ == "__main__":
    unittest.main()
