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

from capture.hotkey_listener import (
    ERROR_HOTKEY_ALREADY_REGISTERED,
    GlobalHotkeyListener,
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_SHIFT,
    RI_KEY_BREAK,
    RI_KEY_E0,
    WM_HOTKEY,
    WM_INPUT,
    WM_QUIT,
    _HOTKEY_ID,
    parse_hotkey_spec,
)
from capture.presentmon_bridge import PresentMonBridgeController
from capture.watcher import CaptureManager, CaptureSettings
import db
from drivers.sc_proto.v5_0_4.sc.game.telemetry.v1 import api_pb2, types_pb2
from drivers.sc_telemetry import StarCitizenTelemetryCollector
import services
from ui.echart_helpers import (
    build_case_boxplot_option,
    build_case_framerate_boxplot_option,
    build_case_framerate_timeline_option,
    build_case_timeline_option,
    build_run_framerate_scatter_option,
    build_run_scatter_option,
    echart_palette,
)


_MINI_PM_CSV = "\n".join(
    [
        "Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,PresentFlags,AllowsTearing,PresentMode,TimeInSeconds,MsBetweenSimulationStart,MsBetweenPresents,MsBetweenDisplayChange,MsInPresentAPI,MsRenderPresentLatency,MsUntilDisplayed,MsPCLatency,GPUPower,GPUUtilization,GPUTemperature,GPUFrequency,GPUMemorySize,CPUUtilization",
        "StarCitizen.exe,4242,0x100,DXGI,0,0,1,Hardware: Independent Flip,0.010,10.0,10.0,10.0,0.2,4.5,6.0,18.0,260.0,95.0,62.0,2750,11500,38.0",
        "StarCitizen.exe,4242,0x100,DXGI,0,0,1,Hardware: Independent Flip,0.020,10.0,10.0,10.0,0.2,4.6,6.1,18.5,262.0,96.0,62.5,2750,11500,39.0",
        "StarCitizen.exe,4242,0x100,DXGI,0,0,1,Hardware: Independent Flip,0.030,10.0,10.0,10.0,0.2,4.4,5.9,17.8,258.0,94.0,62.0,2750,11500,37.0",
    ]
) + "\n"


class _FakeWin32Api:
    """Deterministic in-memory fake for GlobalHotkeyListener's Win32 API wrapper."""

    def __init__(self, *, register_hotkey_ok: bool = True, register_err: int = ERROR_HOTKEY_ALREADY_REGISTERED) -> None:
        self.register_hotkey_ok = register_hotkey_ok
        self.register_err = register_err
        self.msg_q: queue.Queue[tuple[int, int, int, int]] = queue.Queue()
        self.wnd_proc = None
        self.raw_events: dict[int, tuple[int, int, int]] = {}
        self.hotkey_registered = False
        self.hotkey_unregistered = False
        self.raw_registered = False
        self.raw_unregistered = False
        self.window_destroyed = False
        self._tid = 7777

    def get_current_thread_id(self) -> int:
        return self._tid

    def ensure_message_queue(self) -> None:
        pass

    def register_hotkey(self, hwnd, hotkey_id: int, modifiers: int, vk: int) -> tuple[bool, int]:
        if self.register_hotkey_ok:
            self.hotkey_registered = True
            return True, 0
        return False, self.register_err

    def unregister_hotkey(self, hwnd, hotkey_id: int) -> None:
        self.hotkey_unregistered = True

    def create_raw_input_window(self, wnd_proc, class_name: str):
        self.wnd_proc = wnd_proc
        return 0xBEEF, 0x1000, 0

    def register_raw_keyboard(self, hwnd) -> tuple[bool, int]:
        self.raw_registered = True
        return True, 0

    def unregister_raw_keyboard(self) -> None:
        self.raw_unregistered = True

    def destroy_window(self, hwnd, class_name: str, hinst) -> None:
        self.window_destroyed = True

    def read_raw_keyboard(self, lparam: int):
        return self.raw_events.get(lparam)

    def def_window_proc(self, hwnd, msg: int, wparam: int, lparam: int) -> int:
        return 0

    def get_message(self) -> tuple[int, int, int, int]:
        item = self.msg_q.get()
        ret, msg_id, wp, lp = item
        if msg_id == WM_INPUT and self.wnd_proc is not None:
            self.wnd_proc(0xBEEF, msg_id, wp, lp)
        return item

    def post_quit(self, thread_id: int) -> bool:
        self.msg_q.put((0, WM_QUIT, 0, 0))
        return True

    def push_hotkey(self) -> None:
        self.msg_q.put((1, WM_HOTKEY, _HOTKEY_ID, 0))

    def push_raw_key(self, handle_id: int, h_device: int, vkey: int, flags: int = 0, make_code: int = 0) -> None:
        self.raw_events[handle_id] = (h_device, vkey, flags, make_code)
        self.msg_q.put((1, WM_INPUT, 0, handle_id))


class _FakeBridgeStdin:
    def __init__(self, proc: "_FakeBridgeProc") -> None:
        self._proc = proc
        self.closed = False

    def write(self, data: str) -> int:
        if "stop" in data:
            self._proc.trigger_stop("stdin")
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeBridgeProc:
    """Fake presentmon-bridge.exe subprocess that emits JSON-lines events and writes a valid PM CSV on stop."""

    def __init__(self, cmd: list[str], **kwargs) -> None:
        self.cmd = list(cmd)
        out_idx = self.cmd.index("--output") + 1
        self.out_csv = Path(self.cmd[out_idx])
        self._stop_ev = threading.Event()
        self._done_ev = threading.Event()
        self._lines: queue.Queue[str | None] = queue.Queue()
        self.stdin = _FakeBridgeStdin(self)
        self.stderr = io.StringIO("")
        self.stdout = self._iter_stdout()
        self.returncode: int | None = None
        threading.Thread(target=self._run, daemon=True).start()

    def _iter_stdout(self):
        while True:
            item = self._lines.get()
            if item is None:
                break
            yield item

    def _run(self) -> None:
        self._lines.put(json.dumps({"event": "session_open", "api_version": "2.6", "gpu": "Test GPU"}) + "\n")
        self._lines.put(
            json.dumps(
                {
                    "event": "locked",
                    "pid": 4242,
                    "swapchain": "0x100",
                    "lock_fps": 100.0,
                    "frames": 0,
                }
            )
            + "\n"
        )
        frames = 0
        while not self._stop_ev.wait(0.03):
            frames += 3
            self._lines.put(json.dumps({"event": "recording", "frames": frames}) + "\n")

        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self.out_csv.write_text(_MINI_PM_CSV, encoding="utf-8")
        self._lines.put(
            json.dumps(
                {
                    "event": "stopped",
                    "frames": max(3, frames),
                    "stop_reason": "stdin",
                    "output": str(self.out_csv),
                }
            )
            + "\n"
        )
        self.returncode = 0
        self._lines.put(None)
        self._done_ev.set()

    def trigger_stop(self, _reason: str) -> None:
        self._stop_ev.set()

    def wait(self, timeout: float | None = None) -> int:
        self._done_ev.wait(timeout=timeout)
        return 0 if self.returncode is None else self.returncode

    def terminate(self) -> None:
        self._stop_ev.set()

    def kill(self) -> None:
        self._stop_ev.set()


class _FakeSCStream:
    def __init__(self) -> None:
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    def __iter__(self):
        seq = 1
        while not self._cancelled.is_set():
            resp = api_pb2.TelemetryStreamResponse(
                header=types_pb2.FrameHeader(sequence=seq, game_time_unix_ms=1_760_000_000_000 + seq * 1000),
                game=types_pb2.GameFrame(
                    state=types_pb2.GAME_STATE_IN_GAME,
                    menu_open=False,
                    game_mode="SC_Default",
                    debug=types_pb2.GameDebugInfo(
                        fps=92.0,
                        frame_time_ms=10.8,
                        main_thread_ms=6.1,
                        render_thread_ms=4.0,
                        gpu_ms=8.2,
                        server=types_pb2.ServerPerformance(fps=29.5),
                        network=types_pb2.NetworkStats(ping_ms=26.0, packet_loss_percent=0.0),
                        shard_id="pub_use1b_test_001",
                        shard_name="US-TEST-001",
                    ),
                ),
                actor=types_pb2.ActorFrame(
                    state=types_pb2.ActorState(
                        locomotion=types_pb2.ACTOR_LOCOMOTION_STATE_ON_FOOT,
                        location=types_pb2.ActorLocation(
                            hierarchy=[
                                types_pb2.LocationName(id="stanton", display_name="Stanton"),
                                types_pb2.LocationName(id="orison", display_name="Orison"),
                            ]
                        ),
                    )
                ),
            )
            seq += 1
            yield resp
            self._cancelled.wait(0.05)


class TestHotkeySpecAndListener(unittest.TestCase):
    def test_parse_hotkey_spec_valid_and_invalid(self) -> None:
        sp = parse_hotkey_spec("Shift+PageDown")
        self.assertEqual(sp.modifiers, MOD_SHIFT)
        self.assertEqual(sp.register_modifiers, MOD_SHIFT | MOD_NOREPEAT)
        self.assertEqual(sp.vk, 0x22)

        sp2 = parse_hotkey_spec("Ctrl+Alt+S")
        self.assertEqual(sp2.modifiers, MOD_CONTROL | MOD_ALT)
        self.assertEqual(sp2.register_modifiers, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT)
        self.assertEqual(sp2.vk, ord("S"))

        sp3 = parse_hotkey_spec("F10")
        self.assertEqual(sp3.modifiers, 0)
        self.assertEqual(sp3.register_modifiers, MOD_NOREPEAT)
        self.assertEqual(sp3.vk, 0x79)

        for bad in ("", "   ", "Shift", "Unknown+F10", "Ctrl+NotAKey"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_hotkey_spec(bad)

    def test_register_hotkey_primary_and_400ms_debounce(self) -> None:
        now = [100.0]
        fired = threading.Event()
        fire_count = [0]

        def _cb() -> None:
            fire_count[0] += 1
            fired.set()

        api = _FakeWin32Api(register_hotkey_ok=True)
        listener = GlobalHotkeyListener(_cb, debounce_ms=400, win32_api=api, clock=lambda: now[0])
        st = listener.start("Shift+PageDown")
        try:
            self.assertTrue(st.active)
            self.assertEqual(st.backend_mode, "register_hotkey")
            self.assertTrue(api.hotkey_registered)

            # First press fires
            api.push_hotkey()
            self.assertTrue(fired.wait(timeout=1.0))
            self.assertEqual(fire_count[0], 1)

            # Second press 200ms later (< 400ms debounce) is ignored
            fired.clear()
            now[0] += 0.200
            api.push_hotkey()
            time.sleep(0.06)
            self.assertEqual(fire_count[0], 1)

            # Third press 450ms later (>= 400ms debounce) fires again
            now[0] += 0.450
            api.push_hotkey()
            self.assertTrue(fired.wait(timeout=1.0))
            self.assertEqual(fire_count[0], 2)
        finally:
            st_end = listener.stop()
        self.assertEqual(st_end.backend_mode, "inactive")
        self.assertTrue(api.hotkey_unregistered)

    def test_raw_input_fallback_drops_injected_hdevice_zero_and_fires_on_hardware(self) -> None:
        now = [200.0]
        fired = threading.Event()
        fire_count = [0]

        def _cb() -> None:
            fire_count[0] += 1
            fired.set()

        api = _FakeWin32Api(register_hotkey_ok=False, register_err=ERROR_HOTKEY_ALREADY_REGISTERED)
        listener = GlobalHotkeyListener(_cb, debounce_ms=400, win32_api=api, clock=lambda: now[0])
        st = listener.start("Shift+PageDown")
        try:
            self.assertTrue(st.active)
            self.assertEqual(st.backend_mode, "raw_input_fallback")
            self.assertTrue(api.raw_registered)

            # Injected SendInput events (hDevice == 0) MUST be ignored
            api.push_raw_key(1, h_device=0, vkey=0x10, flags=0)  # VK_SHIFT down
            api.push_raw_key(2, h_device=0, vkey=0x22, flags=0)  # VK_NEXT down
            api.push_raw_key(3, h_device=0, vkey=0x22, flags=RI_KEY_BREAK)
            api.push_raw_key(4, h_device=0, vkey=0x10, flags=RI_KEY_BREAK)
            time.sleep(0.06)
            self.assertEqual(fire_count[0], 0)

            # Physical hardware keyboard events (hDevice != 0) MUST trigger
            api.push_raw_key(5, h_device=0x12345, vkey=0x10, flags=0)  # Shift down
            api.push_raw_key(6, h_device=0x12345, vkey=0x22, flags=0)  # PageDown down
            self.assertTrue(fired.wait(timeout=1.0))
            self.assertEqual(fire_count[0], 1)

            # Release both
            api.push_raw_key(7, h_device=0x12345, vkey=0x22, flags=RI_KEY_BREAK)
            api.push_raw_key(8, h_device=0x12345, vkey=0x10, flags=RI_KEY_BREAK)
        finally:
            listener.stop()
        self.assertTrue(api.raw_unregistered)
        self.assertTrue(api.window_destroyed)

    def test_ingame_ridev_nolegacy_raw_input_and_fake_shift_for_shift_pagedown(self) -> None:
        """Even when RegisterHotKey succeeded, Raw Input stays active for RIDEV_NOLEGACY games
        (e.g. Star Citizen) and ignores Windows' synthetic E0 2A fake-shift packets on PageDown."""
        now = [300.0]
        fired = threading.Event()
        fire_count = [0]

        def _cb() -> None:
            fire_count[0] += 1
            fired.set()

        api = _FakeWin32Api(register_hotkey_ok=True)
        listener = GlobalHotkeyListener(_cb, debounce_ms=400, win32_api=api, clock=lambda: now[0])
        st = listener.start("Shift+PageDown")
        try:
            self.assertEqual(st.backend_mode, "register_hotkey")
            self.assertTrue(api.hotkey_registered)
            self.assertTrue(api.raw_registered, "Raw Input must also be active for RIDEV_NOLEGACY games")

            # Simulate Star Citizen focusing (WM_HOTKEY suppressed) + hardware Shift + dedicated PageDown
            # including Windows' synthetic E0 2A fake-shift break before E0 51 PageDown!
            api.push_raw_key(1, h_device=0x5555, vkey=0x10, flags=0, make_code=0x2A)  # Left Shift down
            api.push_raw_key(2, h_device=0x5555, vkey=0x10, flags=RI_KEY_E0 | RI_KEY_BREAK, make_code=0x2A)  # Fake shift up
            api.push_raw_key(3, h_device=0x5555, vkey=0xFF, flags=RI_KEY_E0 | RI_KEY_BREAK, make_code=0x2A)  # Fake shift 0xFF
            api.push_raw_key(4, h_device=0x5555, vkey=0x22, flags=RI_KEY_E0, make_code=0x51)  # Dedicated PageDown down
            self.assertTrue(fired.wait(timeout=1.0))
            self.assertEqual(fire_count[0], 1)

            # Release keys
            api.push_raw_key(5, h_device=0x5555, vkey=0x22, flags=RI_KEY_E0 | RI_KEY_BREAK, make_code=0x51)
            api.push_raw_key(6, h_device=0x5555, vkey=0x10, flags=RI_KEY_BREAK, make_code=0x2A)
        finally:
            listener.stop()
        self.assertTrue(api.hotkey_unregistered)
        self.assertTrue(api.raw_unregistered)


class TestStandaloneBridgeHotkeyStateMachine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "bridge_hk.db"
        db.init_db(self.db_path)
        self._patch_db = patch.object(db, "DB_PATH", self.db_path)
        self._patch_svc_conn = patch.object(services, "get_connection", lambda: db.get_connection(self.db_path))
        self._patch_db.start()
        self._patch_svc_conn.start()
        services.invalidate_summary_cache()

        now = "2026-12-23T10:00:00+00:00"
        with db.get_connection(self.db_path) as conn:
            self.pid = int(
                conn.execute(
                    "INSERT INTO project (name, target_game_exe, ts_created, ts_last_modified) VALUES (?, ?, ?, ?);",
                    ("SC Standalone Bridge", "StarCitizen.exe", now, now),
                ).lastrowid
            )
            self.app_id = int(
                conn.execute(
                    "INSERT INTO application (title, executable_name) VALUES (?, ?);",
                    ("Star Citizen", "StarCitizen.exe"),
                ).lastrowid
            )
            self.disp_id = int(
                conn.execute(
                    """
                    INSERT INTO display (
                        model, display_panel_type, max_refresh_rate,
                        max_resolution_w, max_resolution_h, vrr_type
                    ) VALUES ('OLED 240', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                    """
                ).lastrowid
            )
            self.tc_id = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        project_id, application_id, display_id,
                        tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                    ) VALUES (?, ?, ?, 240, 'OFF', 1, 'PLANNED');
                    """,
                    (self.pid, self.app_id, self.disp_id),
                ).lastrowid
            )
        # Initialize RCBD block queue so we can verify queue advancement on hotkey ingest
        services.get_or_init_project_queue(self.pid)

    def tearDown(self) -> None:
        self._patch_svc_conn.stop()
        self._patch_db.stop()
        services.invalidate_summary_cache()
        self._tmp.cleanup()

    def _make_manager(
        self,
        *,
        duration_s: int = 1,
        capture_source: str = "PRESENTMON_BRIDGE",
        sc_enabled: bool = True,
    ) -> tuple[CaptureManager, _FakeWin32Api, list[tuple[int, int]]]:
        settings_path = Path(self._tmp.name) / f"settings_{time.time_ns()}.json"
        CaptureSettings(
            capture_source=capture_source,
            hotkey_combo="Shift+PageDown",
            bridge_hotkey_enabled=True,
            bridge_capture_duration_s=duration_s,
            bridge_hotkey_delay_s=0,
            bridge_audio_cues=True,
            sc_telemetry_enabled=sc_enabled,
            sc_telemetry_auto_star_citizen_only=True,
            sc_telemetry_endpoint="127.0.0.1:2942",
            sc_telemetry_passphrase="pw",
        ).save(settings_path)

        beeps: list[tuple[int, int]] = []
        fake_api = _FakeWin32Api(register_hotkey_ok=True)
        staging = Path(self._tmp.name) / f"stage_{time.time_ns()}"
        bridge = PresentMonBridgeController(
            popen_factory=_FakeBridgeProc,
            beep_fn=lambda f, d: beeps.append((f, d)),
            staging_dir=staging,
            async_audio=False,
        )

        class _FakeSCStub:
            def TelemetryStream(self, req, metadata=None, timeout=None):
                return _FakeSCStream()

        class _FakeCh:
            def close(self) -> None:
                pass

        sc_col = StarCitizenTelemetryCollector(
            channel_factory=lambda _ep: _FakeCh(),
            stub_factory=lambda _ch: _FakeSCStub(),
        )
        # Wire listener with fake Win32 API and pass manager's handler after creation
        holder: dict[str, CaptureManager] = {}
        listener = GlobalHotkeyListener(
            lambda: holder["mgr"].handle_bridge_hotkey_press(),
            debounce_ms=400,
            win32_api=fake_api,
        )
        mgr = CaptureManager(
            settings_path=settings_path,
            sc_collector=sc_col,
            hotkey_listener=listener,
            bridge_controller=bridge,
            beep_fn=lambda f, d: beeps.append((f, d)),
        )
        holder["mgr"] = mgr
        # Patch bridge_availability so no real presentmon-bridge.exe is required on disk
        mgr.bridge_availability = lambda: {  # type: ignore[method-assign]
            "available": True,
            "exe_path": "fake-presentmon-bridge.exe",
            "dll_present": True,
            "reason": "Ready",
        }
        return mgr, fake_api, beeps

    def test_hotkey_starts_bridge_and_sc_autostops_ingests_and_advances_rcbd_queue(self) -> None:
        mgr, _api, beeps = self._make_manager(duration_s=1, sc_enabled=True)
        try:
            # No OSLTT connected!
            self.assertFalse(mgr.osltt.snapshot().connected)
            mgr.arm_case(self.tc_id)

            with patch.object(services, "check_live_session_conflict", return_value=None):
                # Trigger via state machine with a short 0.25s override duration
                mgr.patch_settings(bridge_capture_duration_s=1)
                action = mgr.handle_bridge_hotkey_press()
                self.assertEqual(action, "started")

            # Wait up to 3.5s for 1s auto-stop timer + ingest to complete
            deadline = time.monotonic() + 3.5
            while time.monotonic() < deadline:
                runs = services.list_test_runs(self.tc_id)["runs"]
                if runs:
                    break
                time.sleep(0.05)

            runs = services.list_test_runs(self.tc_id)["runs"]
            self.assertEqual(len(runs), 1)
            run0 = runs[0]
            self.assertTrue(run0["has_presentmon"])
            # SC telemetry attached atomically
            self.assertIsNotNone(run0.get("sc_telemetry"))
            self.assertEqual(run0["sc_telemetry"]["shard_id"], "pub_use1b_test_001")

            # RCBD queue advanced automatically (Block 1 completed -> Block 2 generated)
            q = services.get_or_init_project_queue(self.pid)
            self.assertEqual(q["block_index"], 2)
            with db.get_connection(self.db_path) as conn:
                b1_rows = conn.execute(
                    "SELECT status, completed_run_id FROM project_run_queue WHERE project_id = ? AND block_index = 1;",
                    (self.pid,),
                ).fetchall()
            self.assertEqual(len(b1_rows), 1)
            self.assertEqual(b1_rows[0]["status"], "completed")
            self.assertEqual(int(b1_rows[0]["completed_run_id"]), int(run0["id"]))
            # Audio cues played (start + stop)
            self.assertGreaterEqual(len(beeps), 2)
        finally:
            mgr.shutdown()

    def test_second_hotkey_press_stops_early_and_ingests(self) -> None:
        mgr, _api, _beeps = self._make_manager(duration_s=30, sc_enabled=False)
        try:
            mgr.arm_case(self.tc_id)
            with patch.object(services, "check_live_session_conflict", return_value=None):
                self.assertEqual(mgr.handle_bridge_hotkey_press(), "started")
                # Wait for bridge to enter RECORDING
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and mgr.bridge.snapshot().state != "RECORDING":
                    time.sleep(0.02)
                self.assertEqual(mgr.bridge.snapshot().state, "RECORDING")

                # Second press stops early and ingests
                self.assertEqual(mgr.handle_bridge_hotkey_press(), "stopped_early")

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not services.list_test_runs(self.tc_id)["runs"]:
                time.sleep(0.05)

            runs = services.list_test_runs(self.tc_id)["runs"]
            self.assertEqual(len(runs), 1)
            self.assertTrue(runs[0]["has_presentmon"])
        finally:
            mgr.shutdown()

    def test_hotkey_with_no_armed_case_warns_without_starting_bridge(self) -> None:
        mgr, _api, beeps = self._make_manager(duration_s=10, sc_enabled=False)
        try:
            self.assertIsNone(mgr.armed_case_id)
            action = mgr.handle_bridge_hotkey_press()
            self.assertEqual(action, "no_armed_case")
            self.assertFalse(mgr.bridge.is_active())
            self.assertTrue(beeps, "Expected warning audio cue when no case is armed")
            logs = mgr.activity_log()
            self.assertTrue(any("arm a Test Case" in e["message"] for e in logs))
        finally:
            mgr.shutdown()

    def test_hotkey_ignored_when_osltt_burst_active(self) -> None:
        mgr, _api, _beeps = self._make_manager(duration_s=10, sc_enabled=False)
        try:
            mgr.arm_case(self.tc_id)
            fake_snap = type("Snap", (), {"state": "RUNNING", "connected": True})()
            with patch.object(mgr.osltt, "snapshot", return_value=fake_snap):
                action = mgr.handle_bridge_hotkey_press()
            self.assertEqual(action, "ignored_osltt_active")
            self.assertFalse(mgr.bridge.is_active())
        finally:
            mgr.shutdown()

    def test_listener_stops_when_switching_to_watch_folders_and_pauses_on_send_input(self) -> None:
        mgr, api, _beeps = self._make_manager(duration_s=10, capture_source="PRESENTMON_BRIDGE", sc_enabled=False)
        try:
            self.assertTrue(mgr.bridge_hotkey_status().active)
            self.assertTrue(api.hotkey_registered)

            # During _fire_hotkey (SendInput), listener MUST be paused so it cannot self-trigger
            paused_during_send = [False]
            mgr._hotkey_sender = lambda _combo: paused_during_send.__setitem__(0, mgr.bridge_hotkey_status().paused)
            mgr._fire_hotkey("Shift+PageDown", "unit test")
            self.assertTrue(paused_during_send[0])
            self.assertFalse(mgr.bridge_hotkey_status().paused)

            # Switching to WATCH_FOLDERS cleanly unregisters & stops listener
            mgr.patch_settings(capture_source="WATCH_FOLDERS")
            self.assertFalse(mgr.bridge_hotkey_status().active)
            self.assertEqual(mgr.bridge_hotkey_status().backend_mode, "inactive")
            self.assertTrue(api.hotkey_unregistered)
        finally:
            mgr.shutdown()

    def test_standalone_presentmon_run_renders_level2_and_level3_echarts_without_id_keyerror(self) -> None:
        """Regression test: SW/PresentMon measurements lacking 'id' (having 'sample_row_id') must not raise KeyError."""
        services.import_presentmon_bytes(
            self.tc_id,
            _MINI_PM_CSV.encode("utf-8"),
            filename="pm_standalone.csv",
            ingest_method="FOLDER_WATCH",
        )
        data = services.list_test_runs(self.tc_id)
        runs = data["runs"]
        self.assertEqual(len(runs), 1)
        run0 = runs[0]
        self.assertTrue(run0["measurements"])
        # Verify both live dict (now includes 'id') AND a dict with ONLY 'sample_row_id' render cleanly
        stripped_ms = [{k: v for k, v in m.items() if k != "id"} for m in run0["measurements"]]
        run_stripped = {**run0, "measurements": stripped_ms}
        vals = [float(m["latency_ms"]) for m in stripped_ms if not m.get("is_excluded")]
        pal = echart_palette(True)

        tl_opt = build_case_timeline_option([(0, run_stripped, vals, False)], data["aggregate_stats"], pal)
        self.assertIn("series", tl_opt)
        box_opt, rids = build_case_boxplot_option([(0, run_stripped, vals, False)], pal)
        self.assertEqual(len(rids), 1)
        self.assertIn("series", box_opt)
        sc_opt = build_run_scatter_option(stripped_ms, run0["stats"], run0["diagnostics"], pal, is_hw_lat=False)
        self.assertIn("series", sc_opt)

        # Verify framerate derivation & Level 2 / Level 3 Framerate ECharts builders
        self.assertTrue(data["has_framerate_data"])
        self.assertIsNotNone(data["aggregate_framerate_stats"]["avg_fps"])
        self.assertAlmostEqual(data["aggregate_framerate_stats"]["avg_fps"], 100.0, delta=1.0)
        self.assertTrue(run0["framerate_samples"])
        fps_tl = build_case_framerate_timeline_option(
            [(0, run0, run0["framerate_samples"])], data["aggregate_framerate_stats"], pal, source_label="Display"
        )
        self.assertEqual(fps_tl["yAxis"]["name"], "Display Framerate (FPS)")
        fps_box, fps_rids = build_case_framerate_boxplot_option(
            [(0, run0, run0["framerate_samples"])], pal, source_label="Present"
        )
        self.assertEqual(fps_rids, [int(run0["id"])])
        self.assertEqual(fps_box["yAxis"]["name"], "Present Framerate (FPS)")
        fps_l3 = build_run_framerate_scatter_option(
            run0["framerate_samples"], run0["framerate_stats"], pal, source_label="Present"
        )
        self.assertEqual(fps_l3["yAxis"]["name"], "Present Framerate (FPS)")


if __name__ == "__main__":
    unittest.main()
