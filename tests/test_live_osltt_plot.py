from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from capture.watcher import CaptureManager
from drivers.osltt_serial import OslttConfig
from ui.echart_helpers import (
    LIVE_OSLTT_INVALID_SERIES_ID,
    LIVE_OSLTT_MEDIAN_SERIES_ID,
    LIVE_OSLTT_VALID_SERIES_ID,
    build_case_timeline_option,
    build_live_osltt_series_patch,
    echart_palette,
    summarize_live_osltt_shots,
)


def _make_manager(tmp_dir: Path) -> CaptureManager:
    return CaptureManager(
        settings_path=tmp_dir / "lab_settings.json",
        start_health_monitor=False,
    )


class TestLiveOslttBufferLifecycle(unittest.TestCase):
    def test_buffer_appends_filters_non_finite_isolates_cases_and_resets(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_live_osltt_") as td:
            mgr = _make_manager(Path(td))
            try:
                # Initially idle
                st0 = mgr.get_live_osltt_state(10)
                self.assertFalse(st0["active"])
                self.assertEqual(st0["shots"], [])

                # Arm case 10 for 30 shots
                mgr.events.put({"source": "OSLTT_SERIAL", "kind": "armed", "case_id": 10, "target_shots": 30})
                st_armed = mgr.get_live_osltt_state(10)
                self.assertTrue(st_armed["active"])
                self.assertEqual(st_armed["case_id"], 10)
                self.assertEqual(st_armed["target_shots"], 30)
                self.assertEqual(st_armed["shots"], [])

                # Case isolation: another case sees inactive + empty shots
                st_other = mgr.get_live_osltt_state(99)
                self.assertFalse(st_other["active"])
                self.assertEqual(st_other["shots"], [])

                # Stream valid, invalid, and corrupt non-finite shots
                mgr.events.put(
                    {"source": "OSLTT_SERIAL", "kind": "shot", "case_id": 10, "shot_idx": 1, "e2e_ms": 28.4, "valid": True, "target_shots": 30}
                )
                mgr.events.put(
                    {"source": "OSLTT_SERIAL", "kind": "shot", "case_id": 10, "shot_idx": 2, "e2e_ms": float("nan"), "valid": True, "target_shots": 30}
                )
                mgr.events.put(
                    {"source": "OSLTT_SERIAL", "kind": "shot", "case_id": 10, "shot_idx": 3, "e2e_ms": float("inf"), "valid": True, "target_shots": 30}
                )
                mgr.events.put(
                    {"source": "OSLTT_SERIAL", "kind": "shot", "case_id": 10, "shot_idx": 4, "e2e_ms": None, "valid": False, "target_shots": 30}
                )
                mgr.events.put(
                    {"source": "OSLTT_SERIAL", "kind": "shot", "case_id": 10, "shot_idx": 5, "e2e_ms": 34.0, "valid": True, "target_shots": 30}
                )

                # Mid-run snapshot returns defensive copy of valid + invalid shots (non-finite filtered out)
                snap = mgr.get_live_osltt_state(10)
                self.assertTrue(snap["active"])
                self.assertEqual(len(snap["shots"]), 3)
                self.assertEqual(snap["shots"][0], {"shot_idx": 1, "e2e_ms": 28.4, "valid": True})
                self.assertEqual(snap["shots"][1], {"shot_idx": 4, "e2e_ms": None, "valid": False})
                self.assertEqual(snap["shots"][2], {"shot_idx": 5, "e2e_ms": 34.0, "valid": True})

                # Mutating returned snapshot does not corrupt internal buffer
                snap["shots"].append({"shot_idx": 999, "e2e_ms": 1.0, "valid": True})
                self.assertEqual(len(mgr.get_live_osltt_state(10)["shots"]), 3)

                # New arm resets buffer cleanly
                mgr.events.put({"source": "OSLTT_SERIAL", "kind": "armed", "case_id": 12, "target_shots": 20})
                self.assertFalse(mgr.get_live_osltt_state(10)["active"])
                st12 = mgr.get_live_osltt_state(12)
                self.assertTrue(st12["active"])
                self.assertEqual(st12["target_shots"], 20)
                self.assertEqual(st12["shots"], [])

                # Abort, disconnect, run_empty, and run_saved all reset cleanly
                for terminal_kind in ("aborted", "disconnected", "run_empty", "run_saved"):
                    mgr.events.put({"source": "OSLTT_SERIAL", "kind": "armed", "case_id": 12, "target_shots": 20})
                    mgr.events.put(
                        {"source": "OSLTT_SERIAL", "kind": "shot", "case_id": 12, "shot_idx": 1, "e2e_ms": 31.2, "valid": True, "target_shots": 20}
                    )
                    self.assertEqual(len(mgr.get_live_osltt_state(12)["shots"]), 1)
                    mgr.events.put({"source": "OSLTT_SERIAL", "kind": terminal_kind, "case_id": 12})
                    after = mgr.get_live_osltt_state(12)
                    self.assertFalse(after["active"], f"Expected reset on {terminal_kind}")
                    self.assertEqual(after["shots"], [], f"Expected empty shots on {terminal_kind}")
            finally:
                mgr.shutdown()

    def test_osltt_controller_emits_enriched_shot_payload_into_buffer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_live_osltt_drv_") as td:
            mgr = _make_manager(Path(td))
            try:
                ctrl = mgr.osltt
                with ctrl._lock:
                    ctrl._connected = True
                    ctrl._state = "ARMED"
                    ctrl._active_case_id = 42
                    ctrl._active_cfg = OslttConfig(shot_count=15)
                    ctrl._reset_run_state_locked()
                ctrl._emit("armed", case_id=42, test_case_id=42, target_shots=15)

                # Feed a synthetic valid RES line: RES:<click_us>,<time_taken_us>,<sample_count>,<pad>,<samples...>
                samples = [100] * 120 + [3000] * 220
                res_line = f"RES:1000,100000,{len(samples)},0," + ",".join(str(v) for v in samples)
                ctrl._handle_line(res_line)

                # Feed a flat invalid RES line (missed edge detection)
                flat_line = "RES:1000,100000,340,0," + ",".join(["100"] * 340)
                ctrl._handle_line(flat_line)

                _, evs = mgr.events_since(0)
                shot_evs = [e for e in evs if e.get("source") == "OSLTT_SERIAL" and e.get("kind") == "shot"]
                self.assertEqual(len(shot_evs), 2)
                self.assertEqual(shot_evs[0]["case_id"], 42)
                self.assertEqual(shot_evs[0]["shot_idx"], 1)
                self.assertEqual(shot_evs[0]["target_shots"], 15)
                self.assertTrue(shot_evs[0]["valid"])
                self.assertIsNotNone(shot_evs[0]["e2e_ms"])
                self.assertTrue(math.isfinite(shot_evs[0]["e2e_ms"]))

                self.assertEqual(shot_evs[1]["case_id"], 42)
                self.assertEqual(shot_evs[1]["shot_idx"], 2)
                self.assertFalse(shot_evs[1]["valid"])
                self.assertIsNone(shot_evs[1]["e2e_ms"])

                live_st = mgr.get_live_osltt_state(42)
                self.assertTrue(live_st["active"])
                self.assertEqual(live_st["target_shots"], 15)
                self.assertEqual(len(live_st["shots"]), 2)
                self.assertTrue(live_st["shots"][0]["valid"])
                self.assertFalse(live_st["shots"][1]["valid"])
            finally:
                mgr.shutdown()


class TestLiveOslttPatchBuilder(unittest.TestCase):
    def test_summarize_live_osltt_shots_counts_and_median(self) -> None:
        empty = summarize_live_osltt_shots([], target_shots=30)
        self.assertEqual(empty["valid_count"], 0)
        self.assertEqual(empty["invalid_count"], 0)
        self.assertEqual(empty["total_count"], 0)
        self.assertEqual(empty["target_shots"], 30)
        self.assertIsNone(empty["median_ms"])

        only_invalid = summarize_live_osltt_shots(
            [{"shot_idx": 1, "e2e_ms": None, "valid": False}],
            target_shots=30,
        )
        self.assertEqual(only_invalid["valid_count"], 0)
        self.assertEqual(only_invalid["invalid_count"], 1)
        self.assertEqual(only_invalid["total_count"], 1)
        self.assertIsNone(only_invalid["median_ms"])

        mixed = summarize_live_osltt_shots(
            [
                {"shot_idx": 1, "e2e_ms": 30.0, "valid": True},
                {"shot_idx": 2, "e2e_ms": 34.0, "valid": True},
                {"shot_idx": 3, "e2e_ms": None, "valid": False},
                {"shot_idx": 4, "e2e_ms": 31.4, "valid": True},
                {"shot_idx": 5, "e2e_ms": float("nan"), "valid": True},
            ],
            target_shots=30,
        )
        self.assertEqual(mixed["valid_count"], 3)
        self.assertEqual(mixed["invalid_count"], 1)
        self.assertEqual(mixed["total_count"], 4)
        self.assertAlmostEqual(mixed["median_ms"], 31.4, places=6)

    def test_build_live_osltt_series_patch_coordinates_median_invalid_and_animation_flags(self) -> None:
        shots = [
            {"shot_idx": 1, "e2e_ms": 30.0, "valid": True},
            {"shot_idx": 2, "e2e_ms": None, "valid": False},
            {"shot_idx": 3, "e2e_ms": 32.8, "valid": True},
            {"shot_idx": 4, "e2e_ms": float("inf"), "valid": True},
        ]
        patch = build_live_osltt_series_patch(shots, target_shots=30)
        by_id = {s["id"]: s for s in patch["series"]}

        self.assertEqual(
            set(by_id.keys()),
            {LIVE_OSLTT_VALID_SERIES_ID, LIVE_OSLTT_INVALID_SERIES_ID, LIVE_OSLTT_MEDIAN_SERIES_ID},
        )
        # Strict animation-free enforcement on every live series
        for sid, ser in by_id.items():
            self.assertIs(ser["animation"], False, f"{sid} must disable animation")
            self.assertEqual(ser["animationDurationUpdate"], 0, f"{sid} must set animationDurationUpdate=0")

        # Valid series: exact [shot_idx, e2e_ms] coordinates, high z-index
        valid_ser = by_id[LIVE_OSLTT_VALID_SERIES_ID]
        self.assertGreaterEqual(valid_ser["z"], 10)
        self.assertEqual([p["value"] for p in valid_ser["data"]], [[1, 30.0], [3, 32.8]])

        # Invalid series: plotted at running median (31.4 ms) with Invalid shot tooltip marker
        inv_ser = by_id[LIVE_OSLTT_INVALID_SERIES_ID]
        self.assertEqual(len(inv_ser["data"]), 1)
        self.assertEqual(inv_ser["data"][0]["value"], [2, 31.4])
        self.assertEqual(inv_ser["data"][0]["invalidReason"], "Invalid shot")

        # Live running median line labeled cleanly
        med_ser = by_id[LIVE_OSLTT_MEDIAN_SERIES_ID]
        med_marks = med_ser["markLine"]["data"]
        self.assertEqual(len(med_marks), 1)
        self.assertAlmostEqual(med_marks[0]["yAxis"], 31.4, places=3)
        self.assertEqual(med_marks[0]["label"]["formatter"], "Live Med: 31.4 ms")

        # x_offset shifts coordinates cleanly after existing runs
        offset_patch = build_live_osltt_series_patch(shots, target_shots=30, x_offset=60)
        offset_valid = next(s for s in offset_patch["series"] if s["id"] == LIVE_OSLTT_VALID_SERIES_ID)
        self.assertEqual([p["value"] for p in offset_valid["data"]], [[61, 30.0], [63, 32.8]])
        self.assertEqual(offset_patch["xAxis"]["max"], 90.5)

        # Empty clear patch returns same stable IDs with empty data and empty markLine
        clear_patch = build_live_osltt_series_patch([])
        clear_by_id = {s["id"]: s for s in clear_patch["series"]}
        self.assertEqual(set(clear_by_id.keys()), set(by_id.keys()))
        self.assertEqual(clear_by_id[LIVE_OSLTT_VALID_SERIES_ID]["data"], [])
        self.assertEqual(clear_by_id[LIVE_OSLTT_INVALID_SERIES_ID]["data"], [])
        self.assertEqual(clear_by_id[LIVE_OSLTT_MEDIAN_SERIES_ID]["markLine"]["data"], [])
        self.assertNotIn("xAxis", clear_patch)

    def test_build_case_timeline_option_preregisters_live_series_including_zero_run_case(self) -> None:
        pal = echart_palette(dark=True)
        opt_zero = build_case_timeline_option([], {}, pal, default_is_hw=True, initial_x_max=30)
        ids_zero = {s.get("id") for s in opt_zero["series"] if s.get("id")}
        self.assertTrue(
            {LIVE_OSLTT_VALID_SERIES_ID, LIVE_OSLTT_INVALID_SERIES_ID, LIVE_OSLTT_MEDIAN_SERIES_ID}.issubset(ids_zero)
        )
        self.assertEqual(opt_zero["yAxis"]["name"], "Total E2E (ms)")
        self.assertAlmostEqual(opt_zero["xAxis"]["max"], 30.5)


if __name__ == "__main__":
    unittest.main()
