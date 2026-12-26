from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from capture.hotkey import is_js_modifier_code, js_code_to_hotkey, parse_hotkey
from capture.hotkey_listener import parse_hotkey_spec
from capture.overlay_client import NativeOverlayClient, build_overlay_sources
from capture.watcher import CaptureManager, CaptureSettings
from hwinfo_client import HWiNFOTelemetryCollector, PingResult


class _FakeOverlayStdin:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.closed = False
        self._lock = threading.Lock()

    def write(self, text: str) -> int:
        if self.closed:
            raise ValueError("closed")
        with self._lock:
            for ln in text.splitlines():
                if ln:
                    self.lines.append(ln)
        return len(text)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def state_messages(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for ln in self.lines:
                obj = json.loads(ln)
                if obj.get("type") == "state":
                    out.append(obj)
            return out


class _FakeOverlayProc:
    def __init__(self, cmd: list[str]) -> None:
        self.cmd = list(cmd)
        self.stdin = _FakeOverlayStdin()
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9


class _ControllablePingClient:
    """Fake read-only HWiNFO client whose /api/ping behavior can be toggled live by tests."""

    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

    def ping(self) -> PingResult:
        with self._state["lock"]:
            self._state["ping_calls"] += 1
            gate = self._state.get("gate")
            should_fail = bool(self._state["fail"])
            exc_factory = self._state.get("exc_factory")
        if gate is not None:
            gate.wait(timeout=2.0)
            with self._state["lock"]:
                should_fail = bool(self._state["fail"])
                exc_factory = self._state.get("exc_factory")
        if should_fail:
            if exc_factory is not None:
                raise exc_factory()
            raise ConnectionRefusedError("Connection refused")
        return PingResult(pong=True, server_t_ms=1_760_000_000_000.0, rtt_ms=1.2, offset_ms=0.1)

    def close(self) -> None:
        pass


def _wait_until(pred, timeout_s: float = 2.0, step_s: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step_s)
    return bool(pred())


def _make_fake_overlay_repo(tmp_path: Path) -> Path:
    exe = tmp_path / "native" / "overlay" / "build" / "backporch-overlay.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"MZ")
    return tmp_path


class TestSourceHealthRegistryAndIdleProber:
    def test_cold_boot_hwinfo_enabled_never_starts_ready_and_recovers(self, tmp_path: Path) -> None:
        """Cold boot with hwinfo_enabled=True while /api/ping raises ConnectionRefusedError:
        - initial state is NOT 'ready' (starts in 'checking')
        - settles to 'offline' and emits 'source_status_changed'
        - flips to 'ready' and emits 'source_status_changed' once /api/ping starts succeeding
        """
        settings_path = tmp_path / "lab_settings.json"
        CaptureSettings(
            capture_source="PRESENTMON_BRIDGE",
            hwinfo_enabled=True,
            hwinfo_selected_sensor_ids=["GPU||Temp||Core||1"],
            sc_telemetry_enabled=True,
        ).save(settings_path)

        gate = threading.Event()
        ping_state: dict[str, Any] = {
            "lock": threading.Lock(),
            "fail": True,
            "ping_calls": 0,
            "gate": gate,
            "exc_factory": lambda: ConnectionRefusedError("HWiNFO REST server not running"),
        }
        hw_collector = HWiNFOTelemetryCollector(
            client_factory=lambda _u, _t, _to: _ControllablePingClient(ping_state)
        )

        recorded_events: list[dict[str, Any]] = []
        mgr = CaptureManager(
            settings_path=settings_path,
            hwinfo_collector=hw_collector,
            health_probe_interval_s=0.06,
            hwinfo_probe_timeout_s=0.2,
            start_health_monitor=False,
        )
        try:
            mgr.events.add_listener(recorded_events.append)

            # Cold-boot invariants before any probe completes
            assert mgr.source_health("hwinfo").state == "checking"
            assert mgr.source_health("hwinfo").state != "ready"
            assert mgr.source_health("pm_bridge").state == "checking"
            assert mgr.source_health("pm_bridge").state != "ready"
            assert mgr.source_health("osltt").state == "standby"
            assert mgr.source_health("sc_telemetry").state == "standby"

            # Start background health monitor and release startup ping gate
            mgr.probe_enabled_sources(force=True)
            assert mgr.source_health("hwinfo").state != "ready"
            gate.set()

            assert _wait_until(lambda: mgr.source_health("hwinfo").state == "offline")
            hw_events = [
                ev for ev in recorded_events
                if ev.get("type") == "source_status_changed" and ev.get("source") == "hwinfo"
            ]
            assert len(hw_events) == 1
            assert hw_events[0]["prev_state"] == "checking"
            assert hw_events[0]["state"] == "offline"
            assert hw_events[0]["detail"] == "Connection refused"

            # Start HWiNFO REST API later -> prober automatically flips offline -> ready
            with ping_state["lock"]:
                ping_state["fail"] = False

            assert _wait_until(lambda: mgr.source_health("hwinfo").state == "ready")
            hw_events = [
                ev for ev in recorded_events
                if ev.get("type") == "source_status_changed" and ev.get("source") == "hwinfo"
            ]
            assert len(hw_events) == 2
            assert hw_events[1]["prev_state"] == "offline"
            assert hw_events[1]["state"] == "ready"
        finally:
            gate.set()
            mgr.shutdown()

    def test_edge_triggered_source_health_and_coalesced_overlay_sync(self, tmp_path: Path) -> None:
        settings_path = tmp_path / "lab_settings.json"
        CaptureSettings(
            capture_source="WATCH_FOLDERS",
            hwinfo_enabled=True,
            hwinfo_selected_sensor_ids=["GPU||Temp||Core||1"],
            overlay_enabled=True,
        ).save(settings_path)

        fake_repo = _make_fake_overlay_repo(tmp_path)
        spawned: list[_FakeOverlayProc] = []

        def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeOverlayProc:
            p = _FakeOverlayProc(cmd)
            spawned.append(p)
            return p

        overlay_client = NativeOverlayClient(repo_root=fake_repo, popen_factory=fake_popen)
        mgr = CaptureManager(
            settings_path=settings_path,
            overlay_client=overlay_client,
            start_health_monitor=False,
        )
        try:
            events: list[dict[str, Any]] = []
            mgr.events.add_listener(events.append)

            # Edge-triggered: first transition emits, duplicate (state, detail) does not
            assert mgr._update_source_health("hwinfo", "ready", "") is True
            assert mgr._update_source_health("hwinfo", "ready", "") is False
            assert len(events) == 1
            assert events[0]["type"] == "source_status_changed"
            assert events[0]["source"] == "hwinfo"
            assert events[0]["prev_state"] == "checking"
            assert events[0]["state"] == "ready"

            assert len(spawned) == 1
            proc = spawned[0]
            assert _wait_until(
                lambda: any(
                    any(s["label"] == "HWiNFO" and s["state"] == "Ready" for s in m.get("sources") or [])
                    for m in proc.stdin.state_messages()
                )
            )

            # Transition ready -> offline immediately pushes updated overlay state
            assert mgr._update_source_health("hwinfo", "offline", "Connection refused") is True
            assert mgr._update_source_health("hwinfo", "offline", "Connection refused") is False
            assert len(events) == 2
            assert events[1]["prev_state"] == "ready"
            assert events[1]["state"] == "offline"

            assert _wait_until(
                lambda: bool(proc.stdin.state_messages())
                and any(
                    s["label"] == "HWiNFO" and s["state"] == "Offline"
                    for s in proc.stdin.state_messages()[-1].get("sources") or []
                )
            )

            # Detail change on same state also emits edge-triggered event
            assert mgr._update_source_health("hwinfo", "offline", "Timed out") is True
            assert len(events) == 3
            assert events[2]["prev_state"] == "offline"
            assert events[2]["state"] == "offline"
            assert events[2]["detail"] == "Timed out"
        finally:
            mgr.shutdown()

    def test_hwinfo_idle_prober_transitions_ready_offline_ready_and_skips_while_recording(self, tmp_path: Path) -> None:
        settings_path = tmp_path / "lab_settings.json"
        CaptureSettings(
            capture_source="WATCH_FOLDERS",
            hwinfo_enabled=True,
            hwinfo_selected_sensor_ids=["GPU||Temp||Core||1"],
        ).save(settings_path)

        ping_state: dict[str, Any] = {
            "lock": threading.Lock(),
            "fail": False,
            "ping_calls": 0,
        }
        hw_collector = HWiNFOTelemetryCollector(
            client_factory=lambda _u, _t, _to: _ControllablePingClient(ping_state)
        )
        mgr = CaptureManager(
            settings_path=settings_path,
            hwinfo_collector=hw_collector,
            health_probe_interval_s=0.05,
            hwinfo_probe_timeout_s=0.2,
            start_health_monitor=True,
        )
        try:
            # 1. Initial probe succeeds -> ready
            assert _wait_until(lambda: mgr.source_health("hwinfo").state == "ready")

            # 2. Simulate HWiNFO 12-hour REST server stop -> transitions ready -> offline
            with ping_state["lock"]:
                ping_state["fail"] = True
            assert _wait_until(lambda: mgr.source_health("hwinfo").state == "offline")

            # 3. Simulate HWiNFO restart -> transitions offline -> ready
            with ping_state["lock"]:
                ping_state["fail"] = False
            assert _wait_until(lambda: mgr.source_health("hwinfo").state == "ready")

            # 4. While actively recording, idle prober MUST NOT call /api/ping
            with hw_collector._lock:
                hw_collector._recording = True
            try:
                time.sleep(0.08)
                with ping_state["lock"]:
                    calls_before = ping_state["ping_calls"]
                mgr._run_health_probe_cycle(force=True)
                time.sleep(0.15)
                with ping_state["lock"]:
                    calls_after = ping_state["ping_calls"]
                assert calls_after == calls_before
            finally:
                with hw_collector._lock:
                    hw_collector._recording = False
        finally:
            mgr.shutdown()

    def test_build_overlay_sources_reflects_checking_and_offline_states(self) -> None:
        checking_srcs = build_overlay_sources(
            capture_source="PRESENTMON_BRIDGE",
            bridge_available=True,
            bridge_state="IDLE",
            osltt_connected=False,
            osltt_state="DISCONNECTED",
            hwinfo_enabled=True,
            hwinfo_sensor_count=4,
            bridge_health_state="checking",
            hwinfo_health_state="checking",
        )
        by_lbl = {s["label"]: s["state"] for s in checking_srcs}
        assert by_lbl["PM Bridge"] == "Checking"
        assert by_lbl["HWiNFO"] == "Checking"

        offline_srcs = build_overlay_sources(
            capture_source="PRESENTMON_BRIDGE",
            bridge_available=True,
            bridge_state="IDLE",
            osltt_connected=False,
            osltt_state="DISCONNECTED",
            hwinfo_enabled=True,
            hwinfo_sensor_count=4,
            bridge_health_state="ready",
            hwinfo_health_state="offline",
        )
        by_lbl_off = {s["label"]: s["state"] for s in offline_srcs}
        assert by_lbl_off["PM Bridge"] == "Ready"
        assert by_lbl_off["HWiNFO"] == "Offline"


class TestJsHotkeyCodeMapping:
    @pytest.mark.parametrize(
        ("code", "mods", "expected"),
        [
            ("KeyO", {}, "O"),
            ("KeyO", {"shift": True}, "Shift+O"),
            ("KeyO", {"ctrl": True, "shift": True}, "Ctrl+Shift+O"),
            ("F9", {}, "F9"),
            ("F12", {"alt": True}, "Alt+F12"),
            ("Numpad0", {}, "Num0"),
            ("Numpad9", {"ctrl": True}, "Ctrl+Num9"),
            ("NumpadMultiply", {"shift": True}, "Shift+NumMultiply"),
            ("Digit1", {"ctrl": True, "alt": True}, "Ctrl+Alt+1"),
            ("PageDown", {"shift": True}, "Shift+PageDown"),
            ("Insert", {}, "Insert"),
            ("Home", {"ctrl": True}, "Ctrl+Home"),
            ("Pause", {}, "Pause"),
            ("ArrowUp", {"ctrl": True, "shift": True}, "Ctrl+Shift+Up"),
            ("KeyS", {"ctrl": True, "alt": True}, "Ctrl+Alt+S"),
            ("KeyO", {"ctrl": True, "shift": True, "alt": True, "meta": True}, "Ctrl+Shift+Alt+Win+O"),
        ],
    )
    def test_valid_js_code_mapping_and_parser_roundtrip(
        self, code: str, mods: dict[str, bool], expected: str
    ) -> None:
        combo = js_code_to_hotkey(code, **mods)
        assert combo == expected
        # Must validate cleanly through both SendInput parser and Win32 global listener parser
        mod_vks, main_vk = parse_hotkey(combo)
        assert main_vk > 0
        assert len(mod_vks) == sum(1 for v in mods.values() if v)
        spec = parse_hotkey_spec(combo)
        assert spec.vk == main_vk

    @pytest.mark.parametrize(
        "mod_code",
        [
            "ShiftLeft",
            "ShiftRight",
            "ControlLeft",
            "ControlRight",
            "AltLeft",
            "AltRight",
            "MetaLeft",
            "MetaRight",
        ],
    )
    def test_lone_modifiers_return_none(self, mod_code: str) -> None:
        assert is_js_modifier_code(mod_code) is True
        assert js_code_to_hotkey(mod_code, shift=True) is None

    @pytest.mark.parametrize("bad_code", ["", "   ", "IntlBackslash", "BracketLeft", "Semicolon", "UnknownKey"])
    def test_unsupported_codes_raise_value_error(self, bad_code: str) -> None:
        assert is_js_modifier_code(bad_code) is False
        with pytest.raises(ValueError):
            js_code_to_hotkey(bad_code)
