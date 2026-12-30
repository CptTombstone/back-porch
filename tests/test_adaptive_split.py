from __future__ import annotations

import unittest

from nicegui import ui
from nicegui.client import Client
from nicegui.page import page as Page

from ui.components.adaptive_split import AdaptiveSplit, compute_adaptive_split_decision


class TestComputeAdaptiveSplitDecision(unittest.TestCase):
    def test_nine_run_case_stays_tucked_at_1040_and_1300_splits_at_1420_to_1460(self) -> None:
        # primaryW=780, secondaryW=460 -> sum=1240, breathing=max(96, round(99.2))=99, threshold=1372, enter=1396
        r_1040 = compute_adaptive_split_decision(1040, 780, 460, is_currently_split=False)
        r_1300 = compute_adaptive_split_decision(1300, 780, 460, is_currently_split=False)
        r_1420 = compute_adaptive_split_decision(1420, 780, 460, is_currently_split=False)
        r_1460 = compute_adaptive_split_decision(1460, 780, 460, is_currently_split=False)

        self.assertFalse(r_1040["is_split"])
        self.assertFalse(r_1300["is_split"])
        self.assertTrue(r_1420["is_split"])
        self.assertTrue(r_1460["is_split"])
        self.assertEqual(r_1420["threshold_px"], 1372.0)
        self.assertEqual(r_1420["enter_px"], 1396.0)
        self.assertEqual(r_1420["exit_px"], 1348.0)

    def test_three_run_compact_case_clamps_secondary_and_splits_earlier(self) -> None:
        # primaryW=720, raw secondaryW=240 -> clamped to 300 -> sum=1020, breathing=96, threshold=1149, enter=1173
        below = compute_adaptive_split_decision(1150, 720, 240, is_currently_split=False)
        at_1180 = compute_adaptive_split_decision(1180, 720, 240, is_currently_split=False)

        self.assertEqual(below["secondary_w"], 300.0)
        self.assertFalse(below["is_split"])
        self.assertTrue(at_1180["is_split"])

    def test_twelve_run_wide_case_waits_until_1550_plus(self) -> None:
        # primaryW=780, secondaryW=600 -> sum=1380, breathing=110, threshold=1523, enter=1547
        at_1460 = compute_adaptive_split_decision(1460, 780, 600, is_currently_split=False)
        at_1540 = compute_adaptive_split_decision(1540, 780, 600, is_currently_split=False)
        at_1560 = compute_adaptive_split_decision(1560, 780, 600, is_currently_split=False)

        self.assertFalse(at_1460["is_split"])
        self.assertFalse(at_1540["is_split"])
        self.assertTrue(at_1560["is_split"])

    def test_clamping_bounds_for_primary_and_secondary(self) -> None:
        tiny = compute_adaptive_split_decision(1500, 150, 120)
        self.assertEqual(tiny["primary_w"], 420.0)
        self.assertEqual(tiny["secondary_w"], 300.0)

        huge = compute_adaptive_split_decision(2000, 800, 1400)
        self.assertEqual(huge["secondary_w"], 680.0)

    def test_hysteresis_band_prevents_flicker_in_both_directions(self) -> None:
        # threshold = 1372, exit = 1348, enter = 1396
        base = compute_adaptive_split_decision(1372, 780, 460, is_currently_split=False)
        t = base["threshold_px"]
        self.assertEqual(t, 1372.0)

        # Growing from tucked: stays False everywhere below enter_px (t + 24)
        for w in (t - 24, t - 10, t, t + 10, t + 23):
            res = compute_adaptive_split_decision(w, 780, 460, is_currently_split=False)
            self.assertFalse(res["is_split"], f"Expected False while growing at {w}")
        self.assertTrue(compute_adaptive_split_decision(t + 24, 780, 460, is_currently_split=False)["is_split"])

        # Shrinking from split: stays True everywhere >= exit_px (t - 24)
        for w in (t + 24, t + 10, t, t - 10, t - 24):
            res = compute_adaptive_split_decision(w, 780, 460, is_currently_split=True)
            self.assertTrue(res["is_split"], f"Expected True while shrinking at {w}")
        self.assertFalse(compute_adaptive_split_decision(t - 25, 780, 460, is_currently_split=True)["is_split"])

    def test_split_disabled_always_returns_false_even_at_3000px(self) -> None:
        res_from_false = compute_adaptive_split_decision(3000, 780, 460, is_currently_split=False, split_enabled=False)
        res_from_true = compute_adaptive_split_decision(3000, 780, 460, is_currently_split=True, split_enabled=False)
        self.assertFalse(res_from_false["is_split"])
        self.assertFalse(res_from_true["is_split"])


class TestAdaptiveSplitNiceGuiElement(unittest.TestCase):
    def test_instantiation_default_props_slots_and_methods(self) -> None:
        client = Client(Page("/"), request=None)
        try:
            with client.layout:
                comp = AdaptiveSplit()
                self.assertTrue(comp._props["splitEnabled"])
                self.assertEqual(comp._props["activeTab"], "primary")
                self.assertEqual(comp._props["gapPx"], 33)
                self.assertEqual(comp._props["breathingPx"], 96)
                self.assertAlmostEqual(comp._props["breathingRatio"], 0.08, places=6)
                self.assertEqual(comp._props["hysteresisPx"], 24)
                self.assertEqual(comp._props["minPrimaryPx"], 420)
                self.assertEqual(comp._props["minSecondaryPx"], 300)
                self.assertEqual(comp._props["maxSecondaryPx"], 680)

                for sname in ("header_left", "header_tabs", "header_right", "summary", "primary", "secondary"):
                    with comp.add_slot(sname):
                        ui.label(sname)

                self.assertEqual(
                    {"header_left", "header_tabs", "header_right", "summary", "primary", "secondary"},
                    set(comp.slots.keys()) - {"default"},
                )

                comp.set_active_tab("secondary")
                self.assertEqual(comp._props["activeTab"], "secondary")

                # Disabling split forces activeTab back to primary
                comp.set_split_enabled(False)
                self.assertFalse(comp._props["splitEnabled"])
                self.assertEqual(comp._props["activeTab"], "primary")

                # Attempting to switch to secondary while split_enabled=False stays primary
                comp.set_active_tab("secondary")
                self.assertEqual(comp._props["activeTab"], "primary")

                # Client-side methods queue cleanly without raising
                comp.pulse_secondary()
                comp.remeasure()
        finally:
            client.delete()


if __name__ == "__main__":
    unittest.main()
