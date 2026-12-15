from __future__ import annotations

import io
import json
from pathlib import Path
import queue
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from capture.presentmon_bridge import (
    BridgeSnapshot,
    PresentMonBridgeController,
    check_bridge_availability,
    infer_target_process_from_case,
    is_lossless_scaling_case,
)
from capture.watcher import CaptureManager, CaptureSettings, EventBus
from db import get_connection, init_db
import services
from ui.capture_deck import resolve_capture_header_status
from ui.colors import HEADER_STATUS_DOT_COLORS


_SAMPLE_BRIDGE_CSV = """\
Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,AllowsTearing,PresentMode,FrameType,Dropped,TimeInSeconds,MsBetweenPresents,MsInPresentAPI,MsBetweenDisplayChange,MsUntilDisplayed,MsRenderPresentLatency,MsGpuLatency,MsGpuBusy,MsGpuWait,MsCpuBusy,MsCpuWait,MsClickToPhotonLatency,MsAllInputToPhotonLatency,MsPcLatency,InstrumentedLatency,MsAnimationError,MsFlipDelay,PsoCompileCount,MsPsoCompileTime,GPUPower,GPUUtilization,GPUTemperature,GPUFrequency,GPUMemorySizeUsed,CPUUtilization,CPUFrequency,CPUPower,CPUTemperature
LosslessScaling.exe,4321,0x0000015f448ed720,DXGI,1,0,Hardware Composed: Independent Flip,Application,0,10.000,10.0,0.2,10.0,8.5,3.2,5.0,6.5,0.1,4.2,0.2,,,,,0.35,,0,0.0,320.0,96.0,61.0,2850.0,21474836480,32.0,5200.0,,
LosslessScaling.exe,4321,0x0000015f448ed720,DXGI,1,0,Hardware Composed: Independent Flip,Application,0,10.010,10.0,0.2,10.0,8.7,3.4,5.1,6.7,0.1,4.4,0.2,,,,,-0.25,,0,0.0,330.0,98.0,62.0,2870.0,21474836480,34.0,5220.0,,
"""


class _FakeStdin:
    def __init__(self, on_write: Any) -> None:
        self.written: list[str] = []
        self.closed = False
        self._on_write = on_write

    def write(self, data: str) -> int:
        self.written.append(data)
        self._on_write(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeStdout:
    def __init__(self, q: queue.Queue[str | None]) -> None:
        self._q = q

    def __iter__(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            yield item


class _FakeBridgeProcess:
    def __init__(
        self,
        cmd: list[str],
        *,
        initial_events: list[dict[str, Any]],
        start_event_payload: dict[str, Any] | None = None,
        stop_event_payload: dict[str, Any] | None = None,
        write_csv_on_stop: str | None = None,
        auto_exit_events: list[dict[str, Any]] | None = None,
        returncode: int = 0,
    ) -> None:
        self.cmd = cmd
        self._q: queue.Queue[str | None] = queue.Queue()
        self._done = threading.Event()
        self._rc = returncode
        self._start_payload = start_event_payload
        self._stop_payload = stop_event_payload
        self._write_csv = write_csv_on_stop
        self.stdin = _FakeStdin(self._handle_stdin)
        self.stdout = _FakeStdout(self._q)
        self.stderr = io.StringIO("")
        self.terminated = False

        # Resolve --output path from CLI flags
        self.output_csv: Path | None = None
        if "--output" in cmd:
            self.output_csv = Path(cmd[cmd.index("--output") + 1])

        for ev in initial_events:
            self._q.put(json.dumps(ev) + "\n")

        if auto_exit_events is not None:
            def _auto() -> None:
                time.sleep(0.03)
                if self._write_csv and self.output_csv:
                    self.output_csv.parent.mkdir(parents=True, exist_ok=True)
                    self.output_csv.write_text(self._write_csv, encoding="utf-8")
                for ev in auto_exit_events:
                    self._q.put(json.dumps(ev) + "\n")
                self._q.put(None)
                self._done.set()

            threading.Thread(target=_auto, daemon=True).start()

    def _handle_stdin(self, data: str) -> None:
        low = data.lower().strip()
        if low in ("start", "begin", "record") and not self._done.is_set():
            if self._start_payload is not None:
                self._q.put(json.dumps(self._start_payload) + "\n")
            return
        if "stop" in low and not self._done.is_set():
            if self._write_csv and self.output_csv:
                self.output_csv.parent.mkdir(parents=True, exist_ok=True)
                self.output_csv.write_text(self._write_csv, encoding="utf-8")
            if self._stop_payload is not None:
                self._q.put(json.dumps(self._stop_payload) + "\n")
            self._q.put(None)
            self._done.set()

    def wait(self, timeout: float | None = None) -> int:
        if not self._done.wait(timeout=timeout):
            raise TimeoutError("Fake bridge did not exit in time")
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        self._q.put(None)
        self._done.set()

    def kill(self) -> None:
        self.terminate()


class TestPresentMonBridgeIntegration(unittest.TestCase):
    def test_availability_check_and_target_process_inference(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_bridge_avail_") as td:
            root = Path(td)
            exe = root / "presentmon-bridge.exe"
            dll = root / "PresentMonAPI2Loader.dll"

            # Missing exe
            res0 = check_bridge_availability(str(exe))
            self.assertFalse(res0["available"])

            # Exe present, DLL missing
            exe.write_bytes(b"MZ")
            res1 = check_bridge_availability(str(exe))
            self.assertFalse(res1["available"])
            self.assertIn("PresentMonAPI2Loader.dll", res1["reason"])

            # Both present
            dll.write_bytes(b"MZ")
            res2 = check_bridge_availability(str(exe))
            self.assertTrue(res2["available"])
            self.assertTrue(res2["dll_present"])

        ls_case = {
            "app_executable": "Cyberpunk2077.exe",
            "tech_stack": [{"technology_name": "LSFG", "vendor": "Lossless Scaling"}],
        }
        game_case = {
            "app_executable": "Cyberpunk2077.exe",
            "tech_stack": [{"technology_name": "DLSS-FG", "vendor": "NVIDIA"}],
        }
        self.assertTrue(is_lossless_scaling_case(ls_case))
        self.assertEqual(infer_target_process_from_case(ls_case), "LosslessScaling.exe")
        self.assertFalse(is_lossless_scaling_case(game_case))
        self.assertEqual(infer_target_process_from_case(game_case), "Cyberpunk2077.exe")

    def test_full_lifecycle_lock_recording_stdin_stop_and_high_beep(self) -> None:
        beeps: list[tuple[int, int]] = []
        completed: list[dict[str, Any]] = []
        bus = EventBus()
        spawned: list[_FakeBridgeProcess] = []

        def _fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeBridgeProcess:
            proc = _FakeBridgeProcess(
                cmd,
                initial_events=[
                    {"event": "session_open", "api_version": "3.4.0", "gpu": "RTX 5090"},
                    {"event": "waiting_for_process", "process": "LosslessScaling.exe"},
                    {"event": "waiting_for_frames", "process": "LosslessScaling.exe", "pid": 4321},
                    {
                        "event": "locked",
                        "process": "LosslessScaling.exe",
                        "pid": 4321,
                        "frames": 1,
                        "swapchain": "0x0000015f448ed720",
                        "lock_fps": 144.0,
                        "fullscreen_window": {"w": 5120, "h": 2160},
                    },
                    {
                        "event": "recording",
                        "frames": 120,
                        "gpu_power_w": 325.0,
                        "gpu_load_pct": 97.0,
                        "gpu_temp_c": 61.5,
                        "vram_used_mb": 20480.0,
                        "cpu_load_pct": 33.0,
                    },
                ],
                stop_event_payload={
                    "event": "stopped",
                    "stop_reason": "stdin",
                    "frames": 240,
                    "telemetry_summary": {"avg_gpu_power_w": 325.0, "poll_count": 8},
                },
                write_csv_on_stop=_SAMPLE_BRIDGE_CSV,
            )
            spawned.append(proc)
            return proc

        with tempfile.TemporaryDirectory(prefix="llab_bridge_life_") as td:
            ctrl = PresentMonBridgeController(
                event_bus=bus,
                on_session_complete=lambda res: completed.append(res),
                popen_factory=_fake_popen,
                beep_fn=lambda f, d: beeps.append((f, d)),
                staging_dir=Path(td),
                async_audio=False,
            )
            ctrl.start(7, exe_path="presentmon-bridge.exe", process_name="LosslessScaling.exe")

            # Wait until locked & recording events are processed
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and ctrl.snapshot().frames < 120:
                time.sleep(0.01)

            # Verify LosslessScaling.exe automatically enables --require-fullscreen & --auto-stop-idle-ms 2000
            cmd = spawned[0].cmd
            self.assertIn("--require-fullscreen", cmd)
            self.assertIn("--auto-stop-idle-ms", cmd)
            self.assertEqual(cmd[cmd.index("--auto-stop-idle-ms") + 1], "2000")

            live = ctrl.snapshot()
            self.assertEqual(live.state, "RECORDING")
            self.assertEqual(live.pid, 4321)
            self.assertEqual(live.swapchain, "0x0000015f448ed720")
            self.assertEqual(live.lock_fps, 144.0)
            self.assertEqual(live.fullscreen_window, {"w": 5120, "h": 2160})
            self.assertEqual(live.gpu_power_w, 325.0)
            self.assertEqual(live.gpu_load_pct, 97.0)
            # High chime fired on immediate recording start (1320 Hz + 1760 Hz)
            self.assertEqual([f for f, _ in beeps], [1320, 1760])

            # Clean stdin stop -> lowest completion chime (660 Hz + 523 Hz)
            final = ctrl.stop(ingest=True)
            self.assertEqual(spawned[0].stdin.written, ["stop\n"])
            self.assertEqual(final.state, "IDLE")
            self.assertEqual(final.stop_reason, "stdin")
            self.assertEqual(final.frames, 240)
            self.assertEqual(len(completed), 1)
            self.assertFalse(completed[0]["early_stop"])
            self.assertEqual([f for f, _ in beeps], [1320, 1760, 660, 523])

    def test_early_stop_zero_frames_and_error_trigger_warning_tone(self) -> None:
        for scenario_name, auto_evts, exp_reason, exp_err in (
            (
                "idle_timeout",
                [{"event": "stopped", "stop_reason": "idle_timeout", "frames": 80}],
                "idle_timeout",
                False,
            ),
            (
                "fullscreen_lost",
                [{"event": "stopped", "stop_reason": "fullscreen_lost", "frames": 45}],
                "fullscreen_lost",
                False,
            ),
            (
                "zero_frames",
                [{"event": "stopped", "stop_reason": "stdin", "frames": 0}],
                "stdin",
                False,
            ),
            (
                "error_event",
                [{"event": "error", "code": "PM_STATUS_SERVICE_ERROR", "message": "Service unavailable"}],
                "unknown",
                True,
            ),
        ):
            with self.subTest(scenario=scenario_name):
                beeps: list[tuple[int, int]] = []
                completed: list[dict[str, Any]] = []
                done_ev = threading.Event()

                def _on_done(res: dict[str, Any]) -> None:
                    completed.append(res)
                    done_ev.set()

                with tempfile.TemporaryDirectory(prefix="llab_bridge_warn_") as td:
                    ctrl = PresentMonBridgeController(
                        on_session_complete=_on_done,
                        popen_factory=lambda cmd, **kw: _FakeBridgeProcess(
                            cmd,
                            initial_events=[{"event": "session_open", "api_version": "3.4.0"}],
                            auto_exit_events=auto_evts,
                            returncode=1 if exp_err else 0,
                        ),
                        beep_fn=lambda f, d: beeps.append((f, d)),
                        staging_dir=Path(td),
                        async_audio=False,
                    )
                    ctrl.start(9, exe_path="presentmon-bridge.exe", process_name="Cyberpunk2077.exe")
                    self.assertTrue(done_ev.wait(timeout=3.0))
                    self.assertEqual(len(completed), 1)
                    self.assertEqual(completed[0]["stop_reason"], exp_reason)
                    self.assertEqual(completed[0]["had_error"], exp_err)
                    # Low warning double-tone (440 Hz + 330 Hz) fired for every failure/early-stop/0-frame case
                    self.assertEqual([f for f, _ in beeps], [440, 330])

    def test_synchronized_osltt_save_stops_bridge_and_ingests_telemetry_to_same_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_bridge_e2e_") as td:
            root = Path(td)
            db_path = root / "bridge_e2e.db"
            settings_path = root / "lab_settings.json"
            init_db(db_path)

            now = "2026-12-15T22:15:00+00:00"
            with get_connection(db_path) as conn:
                pid = int(
                    conn.execute(
                        "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Bridge E2E', ?, ?);",
                        (now, now),
                    ).lastrowid
                )
                app_id = int(
                    conn.execute(
                        "INSERT INTO application (title, executable_name) VALUES ('Cyberpunk 2077', 'Cyberpunk2077.exe');"
                    ).lastrowid
                )
                os_id = int(conn.execute("INSERT INTO operating_system (type, version) VALUES ('Windows', '11');").lastrowid)
                sys_id = int(
                    conn.execute(
                        "INSERT INTO system_profile (cpu, gpu, gpu_driver) VALUES ('9800X3D', 'RTX 5090', '572.16');"
                    ).lastrowid
                )
                disp_id = int(
                    conn.execute(
                        """
                        INSERT INTO display (
                            model, display_panel_type, max_refresh_rate,
                            max_resolution_w, max_resolution_h, vrr_type
                        ) VALUES ('LG OLED', 'OLED', 165, 5120, 2160, 'G-sync-compatible/Freesync');
                        """
                    ).lastrowid
                )
                tc_id = int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            project_id, application_id, operating_system_id, system_profile_id, display_id,
                            tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                        ) VALUES (?, ?, ?, ?, ?, 165, 'OFF', 1, 'IN-PROGRESS');
                        """,
                        (pid, app_id, os_id, sys_id, disp_id),
                    ).lastrowid
                )

            exe = root / "presentmon-bridge.exe"
            dll = root / "PresentMonAPI2Loader.dll"
            exe.write_bytes(b"MZ")
            dll.write_bytes(b"MZ")

            CaptureSettings(
                capture_source="PRESENTMON_BRIDGE",
                presentmon_bridge_path=str(exe),
                bridge_audio_cues=True,
            ).save(settings_path)

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
                hotkeys_fired: list[str] = []
                beeps: list[tuple[int, int]] = []
                spawned: list[_FakeBridgeProcess] = []
                mgr = CaptureManager(
                    settings_path=settings_path,
                    hotkey_sender=lambda combo: hotkeys_fired.append(combo),
                )

                def _make_proc(cmd: list[str], **kw: Any) -> _FakeBridgeProcess:
                    p = _FakeBridgeProcess(
                        cmd,
                        initial_events=[
                            {"event": "session_open", "api_version": "3.4.0", "gpu": "RTX 5090"},
                            {
                                "event": "locked",
                                "process": "LosslessScaling.exe",
                                "pid": 4321,
                                "frames": 0,
                                "swapchain": "0x15f448ed720",
                                "lock_fps": 100.0,
                            },
                        ],
                        start_event_payload={
                            "event": "recording_started",
                            "process": "LosslessScaling.exe",
                            "pid": 4321,
                            "swapchain": "0x15f448ed720",
                        },
                        stop_event_payload={"event": "stopped", "stop_reason": "stdin", "frames": 2},
                        write_csv_on_stop=_SAMPLE_BRIDGE_CSV,
                    )
                    spawned.append(p)
                    return p

                mgr.bridge._popen_factory = _make_proc
                mgr.bridge._beep_fn = lambda f, d: beeps.append((f, d))
                mgr.bridge._staging_dir = root / "staging"
                mgr.bridge._async_audio = False

                # Arm bridge in lock-on standby (--wait-for-start): locks onto swapchain without recording yet
                mgr.start_bridge(tc_id, "LosslessScaling.exe", wait_for_start=True)
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and (mgr.bridge.snapshot().state != "LOCKED" or len(beeps) < 2):
                    time.sleep(0.01)

                self.assertIn("--wait-for-start", spawned[0].cmd)
                self.assertEqual(mgr.bridge.snapshot().state, "LOCKED")
                self.assertEqual(mgr.bridge.snapshot().frames, 0)
                self.assertEqual(spawned[0].stdin.written, [])
                # Lock-on standby cue (mid-low: 880 -> 1047 Hz)
                self.assertEqual([f for f, _ in beeps], [880, 1047])

                # Shot #1 trigger fires -> sends "start\n" to bridge (and does NOT fire global hotkey)
                mgr._handle_osltt_burst_started(tc_id, "shot_1")
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and (mgr.bridge.snapshot().state != "RECORDING" or len(beeps) < 4):
                    time.sleep(0.01)

                self.assertEqual(mgr.bridge.snapshot().state, "RECORDING")
                self.assertEqual(spawned[0].stdin.written, ["start\n"])
                self.assertEqual(hotkeys_fired, [])
                # Recording triggered cue (higher pitch: 1320 -> 1760 Hz)
                self.assertEqual([f for f, _ in beeps], [880, 1047, 1320, 1760])

                # Simulate OSLTT Direct finishing a burst -> sends "stop\n" and pairs CSV onto the exact same run!
                mgr._handle_osltt_burst_finished(tc_id, "auto_finished")
                self.assertEqual(hotkeys_fired, [])
                mgr._handle_osltt_direct_run(
                    {
                        "test_case_id": tc_id,
                        "file_name": "TC01_OSLTT.csv",
                        "file_hash": "osltt-sync-hash",
                        "measurements": [
                            {"shot_number": 1, "click_time_ms": 0.5, "processing_latency_ms": 0.0, "display_latency_ms": 29.5, "total_system_input_lag_ms": 30.0},
                            {"shot_number": 2, "click_time_ms": 0.5, "processing_latency_ms": 0.0, "display_latency_ms": 30.5, "total_system_input_lag_ms": 31.0},
                        ],
                        "title": "Run 1",
                        "note": "",
                        "trigger_mode": "BUTTON",
                        "sensor_type": 1,
                        "mouse_action": 3,
                        "osltt_version": "2.0",
                        "firmware_version": "2.0",
                        "board_name": "OSLTT",
                    }
                )

                # Wait for async bridge stop + CSV ingest + completion audio cue
                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline and (mgr.bridge.is_active() or len(beeps) < 6):
                    time.sleep(0.02)
                time.sleep(0.05)

                self.assertEqual(spawned[0].stdin.written, ["start\n", "stop\n"])
                # Clean capture end cue (lowest completion chime: 660 -> 523 Hz)
                self.assertEqual([f for f, _ in beeps], [880, 1047, 1320, 1760, 660, 523])
                runs_data = services.list_test_runs(tc_id)
                self.assertEqual(len(runs_data["runs"]), 1)
                r = runs_data["runs"][0]
                self.assertTrue(r["has_osltt"])
                self.assertTrue(r["has_presentmon"])
                self.assertAlmostEqual(r["hw_telemetry"]["avg_gpu_power_w"], 325.0, places=2)
                self.assertAlmostEqual(r["hw_telemetry"]["avg_gpu_load_pct"], 97.0, places=2)
                self.assertAlmostEqual(r["hw_telemetry"]["avg_vram_used_mb"], 20480.0, places=1)
                self.assertEqual(r["frame_time"]["present_mode"], "Hardware Composed: Independent Flip")

    def test_header_button_status_with_bridge_states(self) -> None:
        idle_osltt = type("_Snap", (), {"state": "IDLE", "connected": False, "last_error": None, "shots": (), "target_shots": 30})()
        dot, lbl = resolve_capture_header_status(idle_osltt, bridge_snap=BridgeSnapshot(state="WAITING_FRAMES"))
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["armed"])
        self.assertEqual(lbl, "Live Capture")

        dot, lbl = resolve_capture_header_status(idle_osltt, bridge_snap=BridgeSnapshot(state="LOCKED", frames=0))
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["ok"])
        self.assertEqual(lbl, "Bridge Ready")

        dot, lbl = resolve_capture_header_status(idle_osltt, bridge_snap=BridgeSnapshot(state="RECORDING", frames=180))
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["ok"])
        self.assertEqual(lbl, "Bridge 180f")

        dot, lbl = resolve_capture_header_status(idle_osltt, bridge_snap=BridgeSnapshot(state="ERROR", last_error="boom"))
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["error"])
        self.assertEqual(lbl, "Capture Error")


if __name__ == "__main__":
    unittest.main()
