from __future__ import annotations

import colorsys
import unittest

from ui.colors import VENDOR_COLORS, hex_to_rgb01, resolve_tech_pill_colors
from ui.helpers import (
    compute_group_tech_invariants,
    format_stage_pill,
    tech_role_for_stage,
)


class TestOutlinerSmartPills(unittest.TestCase):
    def test_constant_versions_presets_and_stimulus_collapse_to_tooltip_and_summary(self) -> None:
        dlss_st = {
            "technology_name": "DLSS-FG",
            "vendor": "NVIDIA",
            "mode": "FIXED",
            "multiplier": 2,
            "model_version": "310.9.16.0",
            "quality_preset": "C",
            "generates_frames": 1,
            "reduces_latency": 0,
        }
        warp_st = {
            "technology_name": "Reflex 2 Frame Warp (Mod)",
            "vendor": "NVIDIA",
            "mode": "ON",
            "app_version": "310.7.0.0",
            "generates_frames": 1,
            "reduces_latency": 1,
        }
        reflex_st = {
            "technology_name": "Reflex",
            "vendor": "NVIDIA",
            "mode": "ON",
            "generates_frames": 0,
            "reduces_latency": 1,
        }
        cases = [
            {"id": 78, "input_stimulus": "MOUSE_MOVE", "input_action": "(L) Small Move", "tech_stack": [reflex_st]},
            {"id": 79, "input_stimulus": "MOUSE_MOVE", "input_action": "(L) Small Move", "tech_stack": [warp_st, reflex_st]},
            {"id": 80, "input_stimulus": "MOUSE_MOVE", "input_action": "(L) Small Move", "tech_stack": [dlss_st, reflex_st]},
            {"id": 81, "input_stimulus": "MOUSE_MOVE", "input_action": "(L) Small Move", "tech_stack": [dlss_st, warp_st, reflex_st]},
            {"id": 82, "input_stimulus": "MOUSE_MOVE", "input_action": "(L) Small Move", "tech_stack": []},
        ]

        inv = compute_group_tech_invariants(cases)
        self.assertEqual(inv["common_stimulus"], "(L) Small Move")
        self.assertEqual(inv["common_stimulus_code"], "MOUSE_MOVE")
        self.assertEqual(inv["tech_invariants"]["DLSS-FG"]["model_version"], "310.9.16.0")
        self.assertEqual(inv["tech_invariants"]["DLSS-FG"]["quality_preset"], "Preset C")
        self.assertEqual(inv["tech_invariants"]["REFLEX 2 FRAME WARP (MOD)"]["app_version"], "310.7.0.0")

        # Individual case pills omit constant version/preset, keeping them in the hover tooltip
        dlss_lbl, dlss_tip, dlss_ex = format_stage_pill(dlss_st, invariants=inv)
        self.assertEqual(dlss_lbl, "DLSS-FG X2")
        self.assertIn("310.9.16.0", dlss_tip)
        self.assertIn("Preset C", dlss_tip)
        self.assertEqual(dlss_ex, [])

        warp_lbl, warp_tip, _ = format_stage_pill(warp_st, invariants=inv)
        self.assertEqual(warp_lbl, "Reflex 2 Frame Warp (Mod)")
        self.assertIn("310.7.0.0", warp_tip)

        # Group header summary items carry the collapsed constants
        summary_labels = [it["label"] for it in inv["summary_items"]]
        self.assertTrue(any("DLSS-FG" in s and "310.9.16.0" in s and "Preset C" in s for s in summary_labels))
        self.assertTrue(any("Reflex 2" in s and "310.7.0.0" in s for s in summary_labels))

    def test_varying_versions_and_extra_params_stay_visible_inline(self) -> None:
        st_old = {
            "technology_name": "LSFG",
            "vendor": "Lossless Scaling",
            "mode": "FIXED",
            "multiplier": 2,
            "app_version": "3.2.2",
            "model_version": "4.0",
            "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
            "generates_frames": 1,
        }
        st_new = {
            "technology_name": "LSFG",
            "vendor": "Lossless Scaling",
            "mode": "FIXED",
            "multiplier": 2,
            "app_version": "3.3.0",
            "model_version": "4.0",
            "extra_params": '{"capture_api": "WGC", "queue_target": 1, "flow_scale": 100}',
            "generates_frames": 1,
        }
        cases = [
            {"id": 1, "input_stimulus": "CLICK", "tech_stack": [st_old]},
            {"id": 2, "input_stimulus": "MOUSE_MOVE", "input_action": "Pan", "tech_stack": [st_new]},
        ]

        inv = compute_group_tech_invariants(cases)
        # Stimulus varies -> not collapsed
        self.assertIsNone(inv["common_stimulus"])
        # App version varies, model_version is constant
        self.assertIsNone(inv["tech_invariants"]["LSFG"]["app_version"])
        self.assertEqual(inv["tech_invariants"]["LSFG"]["model_version"], "4.0")
        # WGC & FS=100% are constant; QT varies
        self.assertEqual(inv["tech_invariants"]["LSFG"]["extra_params"]["capture_api"], "WGC")
        self.assertNotIn("queue_target", inv["tech_invariants"]["LSFG"]["extra_params"])

        lbl_new, tip_new, ex_new = format_stage_pill(st_new, invariants=inv)
        self.assertEqual(lbl_new, "LSFG X2 · 3.3.0")
        self.assertIn("LS 3.3.0", tip_new)
        self.assertIn("LSFG 4.0", tip_new)
        self.assertIn("WGC", tip_new)
        # Only varying extra param (QT=1) remains as a sub-tag
        self.assertEqual([t for t, _ in ex_new], ["QT=1"])

    def test_single_case_and_empty_groups_behave_cleanly(self) -> None:
        empty = compute_group_tech_invariants([])
        self.assertEqual(empty["tech_invariants"], {})
        self.assertIsNone(empty["common_stimulus"])
        self.assertEqual(empty["summary_items"], [])

        single_st = {
            "technology_name": "DLSS-FG",
            "vendor": "NVIDIA",
            "mode": "FIXED",
            "multiplier": 4,
            "model_version": "310.9.16.0",
            "quality_preset": "C",
            "generates_frames": 1,
        }
        single_inv = compute_group_tech_invariants(
            [{"id": 99, "input_stimulus": "CLICK", "tech_stack": [single_st]}]
        )
        self.assertEqual(single_inv["common_stimulus"], "Click")
        self.assertEqual(single_inv["tech_invariants"]["DLSS-FG"]["model_version"], "310.9.16.0")
        lbl, tip, _ = format_stage_pill(single_st, invariants=single_inv)
        self.assertEqual(lbl, "DLSS-FG X4")
        self.assertIn("310.9.16.0", tip)
        self.assertIn("Preset C", tip)

        # Without invariants (e.g. Level 2 single-case header), version & preset remain inline
        full_lbl, _, _ = format_stage_pill(single_st, invariants=None)
        self.assertEqual(full_lbl, "DLSS-FG X4 · 310.9.16.0 · Preset C")

    def test_deterministic_vendor_role_colors(self) -> None:
        for dark in (True, False):
            # Identical inputs always produce identical color dicts
            c1 = resolve_tech_pill_colors("DLSS-FG", "fg", vendor="NVIDIA", dark_mode=dark)
            c2 = resolve_tech_pill_colors("DLSS-FG", "fg", vendor="NVIDIA", dark_mode=dark)
            self.assertEqual(c1, c2)

            # Distinct roles from the same vendor produce distinct colors
            nv_fg = resolve_tech_pill_colors("DLSS-FG", "fg", vendor="NVIDIA", dark_mode=dark)
            nv_warp = resolve_tech_pill_colors("Reflex 2 Frame Warp (Mod)", "warp", vendor="NVIDIA", dark_mode=dark)
            nv_lat = resolve_tech_pill_colors("Reflex", "latency", vendor="NVIDIA", dark_mode=dark)
            self.assertEqual(len({nv_fg["accent"], nv_warp["accent"], nv_lat["accent"]}), 3)
            self.assertEqual(len({nv_fg["text"], nv_warp["text"], nv_lat["text"]}), 3)

            # AMD & Intel roles also produce distinct colors
            amd_fg = resolve_tech_pill_colors("FSR-FG", "fg", vendor="AMD", dark_mode=dark)
            amd_lat = resolve_tech_pill_colors("Anti-Lag 2", "latency", vendor="AMD", dark_mode=dark)
            self.assertNotEqual(amd_fg["accent"], amd_lat["accent"])

            intel_fg = resolve_tech_pill_colors("XeFG", "fg", vendor="Intel", dark_mode=dark)
            intel_lat = resolve_tech_pill_colors("XeLL", "latency", vendor="Intel", dark_mode=dark)
            self.assertNotEqual(intel_fg["accent"], intel_lat["accent"])

        # Verify dark-mode FG accent matches centralized VENDOR_COLORS exactly
        self.assertEqual(resolve_tech_pill_colors("DLSS-FG", "fg")["accent"], VENDOR_COLORS["NVIDIA"])
        self.assertEqual(resolve_tech_pill_colors("FSR-FG", "fg")["accent"], VENDOR_COLORS["AMD"])
        self.assertEqual(resolve_tech_pill_colors("XeFG", "fg")["accent"], VENDOR_COLORS["INTEL"])
        self.assertEqual(resolve_tech_pill_colors("LSFG", "fg")["accent"], VENDOR_COLORS["LSFG"])

        # Verify +20° hue shift for warp vs fg and lower saturation for latency vs fg
        h_fg, _, s_fg = colorsys.rgb_to_hls(*hex_to_rgb01(resolve_tech_pill_colors("DLSS-FG", "fg")["accent"]))
        h_warp, _, _ = colorsys.rgb_to_hls(
            *hex_to_rgb01(resolve_tech_pill_colors("Reflex 2 Frame Warp (Mod)", "warp")["accent"])
        )
        _, _, s_lat = colorsys.rgb_to_hls(*hex_to_rgb01(resolve_tech_pill_colors("Reflex", "latency")["accent"]))
        dh_deg = ((h_warp - h_fg) % 1.0) * 360.0
        self.assertAlmostEqual(dh_deg, 20.0, delta=1.5)
        self.assertLess(s_lat, s_fg * 0.6)

        # Role classification helper
        self.assertEqual(tech_role_for_stage(None), "baseline")
        self.assertEqual(tech_role_for_stage({"technology_name": "DLSS-FG", "generates_frames": 1}), "fg")
        self.assertEqual(tech_role_for_stage({"technology_name": "Reflex 2 Frame Warp", "generates_frames": 1}), "warp")
        self.assertEqual(
            tech_role_for_stage({"technology_name": "Reflex", "generates_frames": 0, "reduces_latency": 1}),
            "latency",
        )


if __name__ == "__main__":
    unittest.main()
