from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

from capture.auto_converge import AutoConvergeConfig, AutoConvergeController
from capture.presentmon_bridge import BridgeSnapshot
from capture.watcher import CaptureSettings, EventBus
from drivers.osltt_serial import LiveSessionSnapshot, OslttConfig
from ui.capture_deck import resolve_capture_header_status


class _FakeHardwareHarness:
    """Fast deterministic mock for OSLTT Direct + PresentMon Bridge + Precision Advisor."""

    def __init__(
        self,
        *,
        precision_by_run_count: dict[int, dict[str, object]],
        initial_runs: int = 0,
        bridge_never_locks: bool = False,
        bridge_already_locked_on_start: bool = False,
        bridge_stop_reason: str = "stdin",
        bridge_frames_per_run: int = 900,
        auto_complete_runs: bool = True,
        on_osltt_armed: object = None,
    ) -> None:
        self.events = EventBus()
        self.precision_by_run_count = precision_by_run_count
        self.completed_runs = initial_runs
        self.bridge_never_locks = bridge_never_locks
        self.bridge_already_locked_on_start = bridge_already_locked_on_start
        self.bridge_stop_reason = bridge_stop_reason
        self.bridge_frames_per_run = bridge_frames_per_run
        self.auto_complete_runs = auto_complete_runs
        self.on_osltt_armed = on_osltt_armed

        self.osltt_state = "IDLE"
        self.bridge_snap = BridgeSnapshot(state="IDLE")
        self.bridge_active = False

        self.hotkeys_sent: list[str] = []
        self.beeps: list[tuple[int, int]] = []
        self.logs: list[tuple[str, str]] = []
        self.osltt_stop_calls: list[bool] = []
        self.bridge_stop_calls: list[bool] = []
        self.runs_armed = 0

    def evaluate_precision(self, _case_id: int, target_moe_ms: float) -> dict[str, object]:
        row = self.precision_by_run_count.get(self.completed_runs)
        if row is not None:
            return dict(row)
        return {
            "status": "add_runs" if self.completed_runs >= 3 else "insufficient_runs",
            "run_count": self.completed_runs,
            "moe_95_ms": 3.5 if self.completed_runs >= 2 else None,
            "target_moe_ms": target_moe_ms,
        }

    def get_osltt_snapshot(self) -> LiveSessionSnapshot:
        return LiveSessionSnapshot(connected=True, state=self.osltt_state)

    def get_bridge_snapshot(self) -> BridgeSnapshot:
        return self.bridge_snap

    def is_bridge_active(self) -> bool:
        return self.bridge_active

    def start_bridge(
        self,
        case_id: int,
        process_name: str,
        *,
        require_fullscreen: bool = False,
        wait_for_start: bool = True,
    ) -> BridgeSnapshot:
        self.bridge_active = True
        init_state = "LOCKED" if self.bridge_already_locked_on_start else "WAITING_FRAMES"
        self.bridge_snap = BridgeSnapshot(
            state=init_state,
            case_id=case_id,
            process_name=process_name,
            require_fullscreen=require_fullscreen,
            wait_for_start=wait_for_start,
        )
        if not self.bridge_never_locks and not self.bridge_already_locked_on_start:
            def _lock_soon() -> None:
                time.sleep(0.01)
                if self.bridge_active:
                    self.bridge_snap = BridgeSnapshot(
                        state="LOCKED",
                        case_id=case_id,
                        process_name=process_name,
                        lock_fps=144.0,
                        require_fullscreen=require_fullscreen,
                        wait_for_start=wait_for_start,
                    )

            threading.Thread(target=_lock_soon, daemon=True).start()
        return self.bridge_snap

    def stop_bridge(self, *, ingest: bool = True) -> BridgeSnapshot:
        self.bridge_stop_calls.append(bool(ingest))
        self.bridge_active = False
        self.bridge_snap = BridgeSnapshot(
            state="IDLE",
            case_id=self.bridge_snap.case_id,
            process_name=self.bridge_snap.process_name,
            frames=self.bridge_frames_per_run if ingest else 0,
            stop_reason=self.bridge_stop_reason if ingest else "aborted",
        )
        return self.bridge_snap

    def arm_osltt(self, case_id: int, cfg: OslttConfig, **_kwargs: object) -> None:
        self.runs_armed += 1
        self.osltt_state = "ARMED"
        if callable(self.on_osltt_armed):
            self.on_osltt_armed(self.runs_armed)
        if not self.auto_complete_runs:
            return

        run_num = self.runs_armed

        def _simulate_burst() -> None:
            time.sleep(0.015)
            if self.osltt_state != "ARMED":
                return
            self.osltt_state = "RUNNING"
            if self.bridge_active:
                self.bridge_snap = BridgeSnapshot(
                    state="RECORDING",
                    case_id=case_id,
                    process_name=self.bridge_snap.process_name,
                    frames=self.bridge_frames_per_run,
                )
            time.sleep(0.015)
            if self.osltt_state != "RUNNING":
                return
            self.completed_runs += 1
            self.osltt_state = "IDLE"
            self.events.put({"source": "OSLTT_SERIAL", "kind": "run_saved", "test_case_id": case_id, "run_num": run_num})
            if self.bridge_active:
                self.stop_bridge(ingest=True)

        threading.Thread(target=_simulate_burst, daemon=True).start()

    def stop_osltt(self, *, save: bool = True) -> None:
        self.osltt_stop_calls.append(bool(save))
        self.osltt_state = "IDLE"

    def send_hotkey(self, combo: str) -> None:
        self.hotkeys_sent.append(combo)

    def make_controller(self) -> AutoConvergeController:
        return AutoConvergeController(
            evaluate_precision=self.evaluate_precision,
            arm_osltt=self.arm_osltt,
            stop_osltt=self.stop_osltt,
            get_osltt_snapshot=self.get_osltt_snapshot,
            start_bridge=self.start_bridge,
            stop_bridge=self.stop_bridge,
            get_bridge_snapshot=self.get_bridge_snapshot,
            is_bridge_active=self.is_bridge_active,
            send_hotkey=self.send_hotkey,
            event_bus=self.events,
            beep_fn=lambda f, d: self.beeps.append((f, d)),
            async_audio=False,
            on_log=lambda lvl, msg: self.logs.append((lvl, msg)),
        )


class TestAutoConvergeLoop(unittest.TestCase):
    def _base_cfg(self, **overrides: object) -> AutoConvergeConfig:
        params: dict[str, object] = {
            "case_id": 42,
            "osltt_config": OslttConfig(shot_count=30),
            "max_runs": 10,
            "target_precision_ms": 2.0,
            "use_bridge": True,
            "bridge_process": "LosslessScaling.exe",
            "bridge_require_fullscreen": True,
            "reset_ls_between_runs": False,
            "ls_hotkey": "Ctrl+Alt+S",
            "cooldown_s": 0.01,
            "lock_timeout_s": 1.0,
            "lock_probe_s": 0.0,
            "ingest_timeout_s": 1.0,
            "audio_cues": True,
            "poll_interval_s": 0.005,
        }
        params.update(overrides)
        return AutoConvergeConfig(**params)  # type: ignore[arg-type]

    def test_loop_runs_until_converged_and_plays_ascending_chime(self) -> None:
        harness = _FakeHardwareHarness(
            initial_runs=1,
            precision_by_run_count={
                1: {"status": "insufficient_runs", "run_count": 1, "moe_95_ms": None},
                2: {"status": "insufficient_runs", "run_count": 2, "moe_95_ms": 4.2},
                3: {"status": "add_runs", "run_count": 3, "moe_95_ms": 2.8},
                4: {"status": "converged", "run_count": 4, "moe_95_ms": 1.65},
            },
        )
        ctrl = harness.make_controller()
        ctrl.start(self._base_cfg())
        ctrl.join(timeout_s=5.0)

        snap = ctrl.snapshot()
        self.assertFalse(snap.running)
        self.assertEqual(snap.state, "FINISHED")
        self.assertEqual(snap.halt_reason, "converged")
        self.assertEqual(snap.completed_runs, 4)
        self.assertEqual(snap.session_runs, 3)
        self.assertAlmostEqual(float(snap.current_moe_ms or 0.0), 1.65, places=2)
        # Ascending 3-tone converged triad (523 -> 659 -> 784 Hz) played at finish
        self.assertEqual([f for f, _ in harness.beeps[-3:]], [523, 659, 784])

    def test_loop_halts_immediately_on_systemic_drift(self) -> None:
        harness = _FakeHardwareHarness(
            initial_runs=3,
            bridge_already_locked_on_start=True,
            precision_by_run_count={
                3: {"status": "add_runs", "run_count": 3, "moe_95_ms": 3.1},
                4: {
                    "status": "systemic_drift",
                    "run_count": 4,
                    "moe_95_ms": 3.9,
                    "guidance": "Monotonic upward drift detected.",
                },
            },
        )
        ctrl = harness.make_controller()
        ctrl.start(self._base_cfg(reset_ls_between_runs=True))
        ctrl.join(timeout_s=5.0)

        snap = ctrl.snapshot()
        self.assertEqual(snap.state, "FINISHED")
        self.assertEqual(snap.halt_reason, "systemic_drift")
        self.assertEqual(snap.completed_runs, 4)
        self.assertEqual(snap.session_runs, 1)
        # No post-run LS reset hotkey fired once drift halted the loop
        self.assertEqual(harness.hotkeys_sent, [])
        # Warning tone (440 -> 330 Hz) played
        self.assertEqual([f for f, _ in harness.beeps[-2:]], [440, 330])

    def test_loop_respects_max_runs_cap_when_variance_stays_wide(self) -> None:
        harness = _FakeHardwareHarness(
            initial_runs=2,
            precision_by_run_count={
                2: {"status": "insufficient_runs", "run_count": 2, "moe_95_ms": 5.0},
                3: {"status": "add_runs", "run_count": 3, "moe_95_ms": 4.2},
                4: {"status": "add_runs", "run_count": 4, "moe_95_ms": 3.6},
                5: {"status": "add_runs", "run_count": 5, "moe_95_ms": 3.1},
            },
        )
        ctrl = harness.make_controller()
        ctrl.start(self._base_cfg(max_runs=5))
        ctrl.join(timeout_s=5.0)

        snap = ctrl.snapshot()
        self.assertEqual(snap.state, "FINISHED")
        self.assertEqual(snap.halt_reason, "max_runs_reached")
        self.assertEqual(snap.completed_runs, 5)
        self.assertEqual(snap.session_runs, 3)

    def test_user_abort_and_lock_timeout_and_fullscreen_lost_halt_cleanly(self) -> None:
        # 1. User abort while waiting for OSLTT button on Run #2 preserves Run #1
        ctrl_ref: list[AutoConvergeController] = []

        def _abort_on_second_arm(run_idx: int) -> None:
            if run_idx == 2:
                harness_abort.auto_complete_runs = False
                threading.Thread(
                    target=lambda: (time.sleep(0.015), ctrl_ref[0].stop()),
                    daemon=True,
                ).start()

        harness_abort = _FakeHardwareHarness(
            initial_runs=0,
            precision_by_run_count={
                0: {"status": "insufficient_runs", "run_count": 0, "moe_95_ms": None},
                1: {"status": "insufficient_runs", "run_count": 1, "moe_95_ms": None},
            },
            on_osltt_armed=_abort_on_second_arm,
        )
        ctrl_abort = harness_abort.make_controller()
        ctrl_ref.append(ctrl_abort)
        ctrl_abort.start(self._base_cfg(max_runs=5))
        ctrl_abort.join(timeout_s=5.0)

        snap_abort = ctrl_abort.snapshot()
        self.assertFalse(snap_abort.running)
        self.assertEqual(snap_abort.halt_reason, "user_aborted")
        self.assertEqual(snap_abort.session_runs, 1)
        self.assertEqual(harness_abort.completed_runs, 1)  # Run #1 preserved!
        self.assertIn(False, harness_abort.osltt_stop_calls)  # In-flight Run #2 aborted cleanly

        # 2. Lock timeout halts cleanly with warning tone
        harness_to = _FakeHardwareHarness(
            initial_runs=0,
            precision_by_run_count={0: {"status": "insufficient_runs", "run_count": 0, "moe_95_ms": None}},
            bridge_never_locks=True,
        )
        ctrl_to = harness_to.make_controller()
        ctrl_to.start(self._base_cfg(lock_timeout_s=0.12))
        ctrl_to.join(timeout_s=5.0)

        snap_to = ctrl_to.snapshot()
        self.assertEqual(snap_to.state, "FINISHED")
        self.assertEqual(snap_to.halt_reason, "lock_timeout")
        self.assertFalse(harness_to.bridge_active)
        self.assertEqual([f for f, _ in harness_to.beeps[-2:]], [440, 330])

        # 3. Bridge fullscreen_lost early stop halts with bridge_error + warning tone
        harness_fs = _FakeHardwareHarness(
            initial_runs=0,
            precision_by_run_count={
                0: {"status": "insufficient_runs", "run_count": 0, "moe_95_ms": None},
                1: {"status": "insufficient_runs", "run_count": 1, "moe_95_ms": None},
            },
            bridge_stop_reason="fullscreen_lost",
        )
        ctrl_fs = harness_fs.make_controller()
        ctrl_fs.start(self._base_cfg())
        ctrl_fs.join(timeout_s=5.0)
        self.assertEqual(ctrl_fs.snapshot().halt_reason, "bridge_error")
        self.assertEqual([f for f, _ in harness_fs.beeps[-2:]], [440, 330])

    def test_ls_hotkey_reset_sent_when_enabled_and_skipped_when_disabled(self) -> None:
        # Enabled: 2 runs needed (Run 2 -> Run 3 converges)
        # Run 1 starts unlocked -> sends LS hotkey ON; after Run 1 (not yet converged) -> sends LS hotkey OFF in cooldown;
        # Run 2 starts unlocked -> sends LS hotkey ON; after Run 2 (converged!) -> skips post-run hotkey!
        harness_on = _FakeHardwareHarness(
            initial_runs=1,
            precision_by_run_count={
                1: {"status": "insufficient_runs", "run_count": 1, "moe_95_ms": None},
                2: {"status": "insufficient_runs", "run_count": 2, "moe_95_ms": 3.4},
                3: {"status": "converged", "run_count": 3, "moe_95_ms": 1.4},
            },
        )
        ctrl_on = harness_on.make_controller()
        ctrl_on.start(self._base_cfg(reset_ls_between_runs=True, ls_hotkey="Ctrl+Alt+S"))
        ctrl_on.join(timeout_s=5.0)
        self.assertEqual(ctrl_on.snapshot().halt_reason, "converged")
        self.assertEqual(harness_on.hotkeys_sent, ["Ctrl+Alt+S", "Ctrl+Alt+S", "Ctrl+Alt+S"])

        # Disabled: zero hotkeys sent across the identical 2-run convergence sequence
        harness_off = _FakeHardwareHarness(
            initial_runs=1,
            precision_by_run_count={
                1: {"status": "insufficient_runs", "run_count": 1, "moe_95_ms": None},
                2: {"status": "insufficient_runs", "run_count": 2, "moe_95_ms": 3.4},
                3: {"status": "converged", "run_count": 3, "moe_95_ms": 1.4},
            },
        )
        ctrl_off = harness_off.make_controller()
        ctrl_off.start(self._base_cfg(reset_ls_between_runs=False, ls_hotkey="Ctrl+Alt+S"))
        ctrl_off.join(timeout_s=5.0)
        self.assertEqual(ctrl_off.snapshot().halt_reason, "converged")
        self.assertEqual(harness_off.hotkeys_sent, [])

    def test_auto_converge_settings_persistence_and_header_status(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_ac_settings_") as td:
            p = Path(td) / "lab_settings.json"
            s_def = CaptureSettings.load(p)
            self.assertEqual(s_def.auto_converge_max_runs, 10)
            self.assertEqual(s_def.auto_converge_ls_hotkey, "Ctrl+Alt+S")
            self.assertAlmostEqual(s_def.auto_converge_cooldown_s, 2.0)

            CaptureSettings(
                auto_converge_max_runs=14,
                auto_converge_ls_hotkey="Ctrl+Shift+L",
                auto_converge_cooldown_s=3.5,
            ).save(p)
            s_rt = CaptureSettings.load(p)
            self.assertEqual(s_rt.auto_converge_max_runs, 14)
            self.assertEqual(s_rt.auto_converge_ls_hotkey, "Ctrl+Shift+L")
            self.assertAlmostEqual(s_rt.auto_converge_cooldown_s, 3.5)

        dot, lbl = resolve_capture_header_status(
            SimpleNamespace(connected=True, state="IDLE", last_error=""),
            ac_snap=SimpleNamespace(running=True, completed_runs=3, max_runs=10, state="TRIGGERING_OSLTT"),
        )
        self.assertTrue(dot.startswith("#"))
        self.assertEqual(lbl, "Auto 4/10")


if __name__ == "__main__":
    unittest.main()
