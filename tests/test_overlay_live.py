from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from capture.hotkey_listener import GlobalHotkeyListener, HotkeyListenerStatus
from capture.overlay_client import (
    NativeOverlayClient,
    OverlayConfig,
    build_overlay_live_stats,
    build_overlay_stats_and_warning_from_run,
    build_pso_warning_banner,
)
from capture.overlay_live import (
    DEFAULT_GRAPH_REFRESH_HZ,
    Foreground3DState,
    Foreground3DTracker,
    LiveFrametimeRingBuffer,
    MAX_GRAPH_REFRESH_HZ,
    MIN_GRAPH_REFRESH_HZ,
    PassivePresentMonLiveStream,
    SmoothYScaleTracker,
    clamp_overlay_graph_hz,
    compute_target_y_max,
    compute_visible_clipped_peak,
    migrate_overlay_settings,
    resolve_overlay_runtime_state,
)
from capture.watcher import CaptureManager, CaptureSettings
from identity import read_settings_file


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


class _FakeStdin:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.closed = False

    def write(self, text: str) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        for ln in text.splitlines():
            if ln:
                self.lines.append(ln)
        return len(text)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeProc:
    def __init__(self, cmd: list[str], pid: int = 99991) -> None:
        self.cmd = list(cmd)
        self.pid = pid
        self.stdin = _FakeStdin()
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


class _FakeHotkeyListener:
    def __init__(self) -> None:
        self.active = False
        self.combo = ""
        self.rebind_calls: list[str] = []
        self.stop_calls = 0

    def status(self) -> HotkeyListenerStatus:
        return HotkeyListenerStatus(
            active=self.active,
            paused=False,
            combo=self.combo,
            backend_mode="register_hotkey" if self.active else "inactive",
            status_detail="Active" if self.active else "Inactive",
            last_error=None,
        )

    def rebind(self, combo: str, **_kwargs: Any) -> HotkeyListenerStatus:
        self.combo = combo
        self.active = True
        self.rebind_calls.append(combo)
        return self.status()

    def stop(self, **_kwargs: Any) -> HotkeyListenerStatus:
        self.active = False
        self.stop_calls += 1
        return self.status()

    def pause(self, _reason: str = "manual") -> None:
        pass

    def resume(self, _reason: str = "manual") -> None:
        pass


class _FakeLiveStream:
    def __init__(self) -> None:
        self.running = False
        self.start_calls = 0
        self.stop_calls = 0
        self.paused_push = False
        self.excluded_pids: list[int] = []
        self.hz_updates: list[int] = []
        self._fg_state = Foreground3DState(
            is_3d_app_focused=False,
            active_pid=None,
            active_exe="",
            foreground_pid=None,
            foreground_exe="",
            presents_in_window=0,
            debouncing_hide=False,
        )
        self.ring = LiveFrametimeRingBuffer()

    def is_running(self) -> bool:
        return self.running

    def start(self) -> bool:
        self.running = True
        self.start_calls += 1
        return True

    def stop(self, **_kwargs: Any) -> None:
        self.running = False
        self.stop_calls += 1

    def set_excluded_pids(self, pids: Any) -> None:
        self.excluded_pids = list(pids)

    def set_push_paused(self, paused: bool) -> None:
        self.paused_push = bool(paused)

    def set_update_hz(self, hz: int) -> int:
        c = clamp_overlay_graph_hz(hz)
        self.hz_updates.append(c)
        return c

    def current_state(self) -> Foreground3DState:
        return self._fg_state

    def set_fg_state(self, state: Foreground3DState) -> None:
        self._fg_state = state

    def snapshot_live_metrics_and_graph(self, *, frozen: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        return self.ring.summary(), self.ring.snapshot_graph_payload(frozen=frozen)


def _make_fake_repo(tmp_path: Path) -> Path:
    exe = tmp_path / "native" / "overlay" / "build" / "backporch-overlay.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"MZ")
    return tmp_path


class TestResolveOverlayRuntimeState:
    @pytest.mark.parametrize("vis_mode", ["auto", "always_on"])
    @pytest.mark.parametrize("cap_beh", ["auto_cloak", "freeze_graph", "keep_live"])
    @pytest.mark.parametrize("focused", [False, True])
    @pytest.mark.parametrize("sess", ["idle", "armed", "capturing", "saved"])
    def test_module_disabled_always_off(
        self,
        vis_mode: str,
        cap_beh: str,
        focused: bool,
        sess: str,
    ) -> None:
        res = resolve_overlay_runtime_state(
            module_enabled=False,
            visibility_mode=vis_mode,
            capture_behavior=cap_beh,
            is_3d_app_focused=focused,
            session_state=sess,
            saved_grace_active=True,
        )
        assert res == {
            "process_running": False,
            "passive_stream_active": False,
            "cloaked": True,
            "draw_graph": False,
            "hud_mode": "off",
        }

    def test_auto_visibility_mode_matrix(self) -> None:
        # Desktop idle -> cloaked & hidden
        r_idle_desk = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="auto",
            capture_behavior="auto_cloak",
            is_3d_app_focused=False,
            session_state="idle",
        )
        assert r_idle_desk["process_running"] is True
        assert r_idle_desk["passive_stream_active"] is True
        assert r_idle_desk["cloaked"] is True
        assert r_idle_desk["draw_graph"] is False
        assert r_idle_desk["hud_mode"] == "hidden"

        # Focused 3D app idle -> visible live HUD with graph
        r_idle_3d = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="auto",
            capture_behavior="auto_cloak",
            is_3d_app_focused=True,
            session_state="idle",
        )
        assert r_idle_3d["cloaked"] is False
        assert r_idle_3d["draw_graph"] is True
        assert r_idle_3d["hud_mode"] == "live"

        # Desktop armed -> ALWAYS visible, graph auto-collapsed
        r_armed_desk = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="auto",
            capture_behavior="auto_cloak",
            is_3d_app_focused=False,
            session_state="armed",
        )
        assert r_armed_desk["cloaked"] is False
        assert r_armed_desk["draw_graph"] is False
        assert r_armed_desk["hud_mode"] == "armed"

        # 3D app armed -> visible + live graph expanded
        r_armed_3d = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="auto",
            capture_behavior="auto_cloak",
            is_3d_app_focused=True,
            session_state="armed",
        )
        assert r_armed_3d["cloaked"] is False
        assert r_armed_3d["draw_graph"] is True
        assert r_armed_3d["hud_mode"] == "armed"

    def test_always_on_visibility_mode_matrix(self) -> None:
        r_desk = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="always_on",
            capture_behavior="auto_cloak",
            is_3d_app_focused=False,
            session_state="idle",
        )
        assert r_desk["cloaked"] is False
        assert r_desk["draw_graph"] is False
        assert r_desk["hud_mode"] == "standby"

        r_3d = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="always_on",
            capture_behavior="auto_cloak",
            is_3d_app_focused=True,
            session_state="idle",
        )
        assert r_3d["cloaked"] is False
        assert r_3d["draw_graph"] is True
        assert r_3d["hud_mode"] == "live"

    def test_capturing_across_all_three_behaviors(self) -> None:
        r_cloak = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="always_on",
            capture_behavior="auto_cloak",
            is_3d_app_focused=True,
            session_state="capturing",
        )
        assert r_cloak["cloaked"] is True
        assert r_cloak["draw_graph"] is False
        assert r_cloak["hud_mode"] == "capturing"

        r_freeze = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="auto",
            capture_behavior="freeze_graph",
            is_3d_app_focused=True,
            session_state="capturing",
        )
        assert r_freeze["cloaked"] is False
        assert r_freeze["draw_graph"] is False
        assert r_freeze["hud_mode"] == "capturing_frozen"

        r_live = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="auto",
            capture_behavior="keep_live",
            is_3d_app_focused=True,
            session_state="capturing",
        )
        assert r_live["cloaked"] is False
        assert r_live["draw_graph"] is True
        assert r_live["hud_mode"] == "capturing_live"

    def test_saved_grace_window_and_fallthrough(self) -> None:
        r_grace = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="auto",
            capture_behavior="auto_cloak",
            is_3d_app_focused=False,
            session_state="saved",
            saved_grace_active=True,
        )
        assert r_grace["cloaked"] is False
        assert r_grace["hud_mode"] == "saved"

        # Once grace window expires on desktop under auto -> re-cloaks
        r_expired = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="auto",
            capture_behavior="auto_cloak",
            is_3d_app_focused=False,
            session_state="saved",
            saved_grace_active=False,
        )
        assert r_expired["cloaked"] is True
        assert r_expired["hud_mode"] == "hidden"


class TestLegacyOverlaySettingsMigration:
    def test_migration_rules(self) -> None:
        # Fresh install
        assert migrate_overlay_settings({}) == ("auto", "auto_cloak")
        assert migrate_overlay_settings(None) == ("auto", "auto_cloak")

        # Legacy "always" / "always_on" -> always_on + keep_live
        assert migrate_overlay_settings({"overlay_visibility_mode": "always"}) == ("always_on", "keep_live")
        assert migrate_overlay_settings({"overlay_visibility_mode": "always_on"}) == ("always_on", "keep_live")
        assert migrate_overlay_settings({"visibility_mode": "always_on"}) == ("always_on", "keep_live")

        # Legacy "auto_cloak" / "auto_cloak_capture" -> always_on + auto_cloak
        assert migrate_overlay_settings({"overlay_visibility_mode": "auto_cloak"}) == ("always_on", "auto_cloak")
        assert migrate_overlay_settings({"overlay_visibility_mode": "auto_cloak_capture"}) == ("always_on", "auto_cloak")

        # Explicit new orthogonal pairs preserved verbatim
        assert migrate_overlay_settings(
            {"overlay_visibility_mode": "auto", "overlay_capture_behavior": "freeze_graph"}
        ) == ("auto", "freeze_graph")
        assert migrate_overlay_settings(
            {"overlay_visibility_mode": "always_on", "overlay_capture_behavior": "auto_cloak"}
        ) == ("always_on", "auto_cloak")
        assert migrate_overlay_settings(
            {"overlay_visibility_mode": "auto", "overlay_capture_behavior": "keep_live"}
        ) == ("auto", "keep_live")

    def test_capture_settings_loads_legacy_json_cleanly(self, tmp_path: Path) -> None:
        sp = tmp_path / "lab_settings.json"
        sp.write_text(
            json.dumps(
                {
                    "overlay_enabled": True,
                    "overlay_visibility_mode": "auto_cloak_capture",
                    "overlay_corner": "tr",
                    "overlay_scale": 1.25,
                }
            ),
            encoding="utf-8",
        )
        loaded = CaptureSettings.load(sp)
        assert loaded.overlay_visibility_mode == "always_on"
        assert loaded.overlay_capture_behavior == "auto_cloak"
        assert loaded.overlay_corner == "tr"
        assert loaded.overlay_scale == 1.25

        sp2 = tmp_path / "lab_settings_always.json"
        sp2.write_text(json.dumps({"overlay_visibility_mode": "always"}), encoding="utf-8")
        loaded2 = CaptureSettings.load(sp2)
        assert loaded2.overlay_visibility_mode == "always_on"
        assert loaded2.overlay_capture_behavior == "keep_live"


class TestForeground3DTracker:
    def test_denylisted_and_own_processes_never_trigger(self) -> None:
        clock = _FakeClock(10.0)
        tracker = Foreground3DTracker(clock=clock, excluded_pids=[55555])

        for idx, exe in enumerate(
            ("chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "code.exe", "explorer.exe", "dwm.exe", "python.exe", "discord.exe"),
            start=100,
        ):
            tracker.update_foreground(idx, exe, now=clock())
            st = tracker.record_presents(idx, count=30, now=clock(), exe_name=exe)
            assert st.is_3d_app_focused is False, exe

        # Own PID and excluded overlay PID never trigger even with a game-like exe name
        tracker.update_foreground(os.getpid(), "hl2.exe", now=clock())
        assert tracker.record_presents(os.getpid(), count=30, now=clock(), exe_name="hl2.exe").is_3d_app_focused is False
        tracker.update_foreground(55555, "hl2.exe", now=clock())
        assert tracker.record_presents(55555, count=30, now=clock(), exe_name="hl2.exe").is_3d_app_focused is False

    def test_sustained_presents_trigger_and_debounce_holds_transient_drop(self) -> None:
        clock = _FakeClock(50.0)
        tracker = Foreground3DTracker(
            min_presents_in_window=10,
            present_window_s=0.5,
            hide_debounce_s=1.0,
            clock=clock,
        )

        tracker.update_foreground(4242, "hl2.exe", now=clock())
        # Below threshold (9 presents in 500 ms) -> still inactive
        st = tracker.record_presents(4242, count=9, now=clock(), exe_name="hl2.exe")
        assert st.is_3d_app_focused is False

        # 10th present within 500 ms -> active!
        clock.advance(0.1)
        st = tracker.record_presents(4242, count=1, now=clock(), exe_name="hl2.exe")
        assert st.is_3d_app_focused is True
        assert st.active_pid == 4242
        assert st.active_exe == "hl2.exe"
        assert st.debouncing_hide is False

        # Transient focus drop to explorer.exe for 0.6s (< 1.0s debounce) -> holds visibility!
        clock.advance(0.1)
        st_drop = tracker.update_foreground(888, "explorer.exe", now=clock())
        assert st_drop.is_3d_app_focused is True
        assert st_drop.debouncing_hide is True

        clock.advance(0.6)
        st_hold = tracker.evaluate(now=clock())
        assert st_hold.is_3d_app_focused is True
        assert st_hold.debouncing_hide is True

        # Return to hl2.exe before 1.0s expires -> cancels debounce seamlessly
        clock.advance(0.2)
        tracker.update_foreground(4242, "hl2.exe", now=clock())
        st_back = tracker.record_presents(4242, count=12, now=clock(), exe_name="hl2.exe")
        assert st_back.is_3d_app_focused is True
        assert st_back.debouncing_hide is False

        # Now drop focus for >= 1.0s -> hides cleanly
        clock.advance(0.1)
        tracker.update_foreground(888, "explorer.exe", now=clock())
        clock.advance(1.05)
        st_gone = tracker.evaluate(now=clock())
        assert st_gone.is_3d_app_focused is False
        assert st_gone.active_pid is None


class TestLiveFrametimeRingBuffer:
    def test_preserves_single_frame_spike_inside_400fps_burst(self) -> None:
        clock = _FakeClock(100.0)
        buf = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240, clock=clock)

        # Feed 40 frames at 400 FPS (2.5 ms each) + ONE 22.1 ms hitch inside the same 25 ms bucket
        t0 = 100.000
        for i in range(40):
            ft = 22.1 if i == 5 else 2.5
            buf.push_frame(
                pid=1001,
                exe_name="hl2.exe",
                ts_s=t0 + i * 0.0025,
                present_ms=2.5 if i != 5 else 18.4,
                display_ms=ft,
                pc_latency_ms=7.8,
                present_mode="Hardware Composed: Independent Flip",
            )

        graph = buf.snapshot_graph_payload(now_s=t0 + 40 * 0.0025)
        assert graph["enabled"] is True
        assert graph["buckets"] == 240
        assert max(graph["d_max"]) == pytest.approx(22.1, abs=0.01)
        assert max(graph["p_max"]) == pytest.approx(18.4, abs=0.01)

        # Locate the exact spike bucket: d_min is still 2.5 while d_max is 22.1 (zero smoothing loss!)
        spike_idx = graph["d_max"].index(max(graph["d_max"]))
        assert graph["d_min"][spike_idx] == pytest.approx(2.5, abs=0.01)
        assert graph["d_max"][spike_idx] == pytest.approx(22.1, abs=0.01)

        # Harmonic FPS invariant: 1000 / mean(ft_ms), NOT mean(1000 / ft_ms)
        summ = buf.summary(now_s=t0 + 0.1)
        expected_mean_ft = (39 * 2.5 + 22.1) / 40.0
        assert summ["display_fps"] == pytest.approx(1000.0 / expected_mean_ft, rel=1e-4)
        assert summ["pc_latency_ms"] == pytest.approx(7.8, abs=0.01)
        assert summ["present_mode_short"] == "HW Indep. Flip"

        stats = build_overlay_live_stats(summ)
        assert any(s["label"] == "DISPLAY" for s in stats)
        assert any(s["label"] == "PC LAT" for s in stats)
        assert any(s["label"] == "MODE" and s["value"] == "HW Indep. Flip" for s in stats)

    def test_rolling_window_evicts_expired_buckets_and_resets_on_pid_switch(self) -> None:
        clock = _FakeClock(200.0)
        buf = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240, clock=clock)

        # Push spike at t=200.0 for hl2.exe (PID 1001)
        buf.push_frame(pid=1001, exe_name="hl2.exe", ts_s=200.0, present_ms=4.0, display_ms=25.0)
        g1 = buf.snapshot_graph_payload(now_s=200.0)
        assert max(g1["d_max"]) == pytest.approx(25.0, abs=0.01)

        # Advance 6.5 s (> 6.0 s window) -> old spike evicted cleanly
        buf.push_frame(pid=1001, exe_name="hl2.exe", ts_s=206.5, present_ms=4.0, display_ms=4.0)
        g2 = buf.snapshot_graph_payload(now_s=206.5)
        assert max(g2["d_max"]) == pytest.approx(4.0, abs=0.01)

        # Push spike for hl2.exe, then switch to ds2.exe (PID 2002) -> history resets immediately!
        buf.push_frame(pid=1001, exe_name="hl2.exe", ts_s=206.6, present_ms=4.0, display_ms=38.0)
        buf.push_frame(pid=2002, exe_name="ds2.exe", ts_s=206.7, present_ms=8.3, display_ms=8.3)
        assert buf.tracked_pid == 2002
        assert buf.tracked_exe == "ds2.exe"
        g3 = buf.snapshot_graph_payload(now_s=206.7)
        assert max(g3["d_max"]) == pytest.approx(8.3, abs=0.01)
        assert sum(1 for v in g3["d_max"] if v > 0.0) == 1


class TestMasterHotkeyAndFreezeGraphIntegration:
    def test_master_hotkey_toggles_module_without_mutating_settings(self, tmp_path: Path) -> None:
        repo = _make_fake_repo(tmp_path)
        sp = tmp_path / "lab_settings.json"
        CaptureSettings(
            overlay_enabled=True,
            overlay_monitor_index=1,
            overlay_corner="br",
            overlay_scale=1.25,
            overlay_visibility_mode="auto",
            overlay_capture_behavior="freeze_graph",
            overlay_toggle_hotkey="Ctrl+Shift+O",
        ).save(sp)

        spawned: list[_FakeProc] = []
        client = NativeOverlayClient(
            repo_root=repo,
            popen_factory=lambda cmd, **_kw: (spawned.append(_FakeProc(cmd)) or spawned[-1]),
        )
        hk = _FakeHotkeyListener()
        stream = _FakeLiveStream()
        mgr = CaptureManager(
            settings_path=sp,
            overlay_client=client,
            overlay_hotkey_listener=hk,  # type: ignore[arg-type]
            overlay_live_stream=stream,  # type: ignore[arg-type]
            start_health_monitor=False,
        )
        try:
            # Initially enabled: native process running, passive stream running, hotkey bound
            assert len(spawned) == 1
            assert stream.is_running() is True
            assert hk.active is True
            assert hk.combo == "Ctrl+Shift+O"

            # Press Ctrl+Shift+O -> stops overlay module + passive stream, keeps hotkey listener active!
            assert mgr.handle_overlay_toggle_hotkey() is False
            assert mgr.settings.overlay_enabled is False
            assert stream.is_running() is False
            assert spawned[0].stdin.closed is True
            assert hk.active is True
            assert hk.combo == "Ctrl+Shift+O"

            # Verify ALL orthogonal settings remained completely untouched (in memory AND persisted)
            persisted_off = read_settings_file(sp)
            for src in (mgr.settings.__dict__, persisted_off):
                assert src["overlay_visibility_mode"] == "auto"
                assert src["overlay_capture_behavior"] == "freeze_graph"
                assert src["overlay_monitor_index"] == 1
                assert src["overlay_corner"] == "br"
                assert src["overlay_scale"] == 1.25
                assert src["overlay_toggle_hotkey"] == "Ctrl+Shift+O"

            # Press Ctrl+Shift+O again while stopped -> restarts overlay module + passive stream with exact settings!
            assert mgr.handle_overlay_toggle_hotkey() is True
            assert mgr.settings.overlay_enabled is True
            assert len(spawned) == 2
            assert stream.is_running() is True
            assert "--monitor" in spawned[1].cmd and "1" in spawned[1].cmd
            assert "--corner" in spawned[1].cmd and "br" in spawned[1].cmd
            assert "--scale" in spawned[1].cmd and "1.25" in spawned[1].cmd
            assert mgr.settings.overlay_visibility_mode == "auto"
            assert mgr.settings.overlay_capture_behavior == "freeze_graph"
        finally:
            mgr.shutdown()

    def test_freeze_graph_halts_redraws_during_capture(self, tmp_path: Path) -> None:
        repo = _make_fake_repo(tmp_path)
        sp = tmp_path / "lab_settings.json"
        CaptureSettings(
            overlay_enabled=True,
            overlay_visibility_mode="auto",
            overlay_capture_behavior="freeze_graph",
        ).save(sp)

        spawned: list[_FakeProc] = []
        client = NativeOverlayClient(
            repo_root=repo,
            popen_factory=lambda cmd, **_kw: (spawned.append(_FakeProc(cmd)) or spawned[-1]),
        )
        hk = _FakeHotkeyListener()
        stream = _FakeLiveStream()
        stream.set_fg_state(
            Foreground3DState(
                is_3d_app_focused=True,
                active_pid=4242,
                active_exe="hl2.exe",
                foreground_pid=4242,
                foreground_exe="hl2.exe",
                presents_in_window=20,
            )
        )
        stream.ring.push_frame(pid=4242, exe_name="hl2.exe", ts_s=100.0, present_ms=4.0, display_ms=4.0)

        mgr = CaptureManager(
            settings_path=sp,
            overlay_client=client,
            overlay_hotkey_listener=hk,  # type: ignore[arg-type]
            overlay_live_stream=stream,  # type: ignore[arg-type]
            start_health_monitor=False,
        )
        try:
            # Simulate active PresentMon Bridge recording
            with mgr.bridge._lock:
                mgr.bridge._snap.state = "RECORDING"
                mgr.bridge._snap.frames = 100

            mgr.sync_overlay_state()
            lines_after_first = len(spawned[0].stdin.lines)
            frozen_msg = json.loads(spawned[0].stdin.lines[-1])
            assert frozen_msg["visible"] is True
            assert frozen_msg["header"]["status"] == "CAPTURING"
            assert frozen_msg["graph"]["frozen"] is True
            assert stream.paused_push is True

            # Subsequent bridge frame ticks during capture MUST NOT write a single IPC line (zero redraws/commits!)
            for fr in (200, 300, 400):
                with mgr.bridge._lock:
                    mgr.bridge._snap.frames = fr
                mgr.sync_overlay_state()
            assert len(spawned[0].stdin.lines) == lines_after_first

            # Capture ends -> unfreezes and resumes live graph
            with mgr.bridge._lock:
                mgr.bridge._snap.state = "IDLE"
            mgr.sync_overlay_state()
            resumed_msg = json.loads(spawned[0].stdin.lines[-1])
            assert resumed_msg["header"]["status"] == "LIVE"
            assert resumed_msg["graph"]["frozen"] is False
            assert stream.paused_push is False
        finally:
            mgr.shutdown()


class TestPresentMonSDKBlobUnpacking:
    def test_consume_frames_unpacks_ctypes_char_buffer_without_memoryview_error(self, tmp_path: Path) -> None:
        import ctypes
        import struct
        from capture.overlay_live import (
            _PM_METRIC_BETWEEN_DISPLAY_CHANGE,
            _PM_METRIC_BETWEEN_PRESENTS,
            _PM_METRIC_CLICK_TO_PHOTON_LATENCY,
            _PM_METRIC_DROPPED_FRAMES,
            _PM_METRIC_PC_LATENCY,
            _PM_METRIC_PRESENT_MODE,
            _PM_METRIC_PRESENT_START_TIME,
            _PM_METRIC_SWAP_CHAIN_ADDRESS,
            _PresentMonSDKClient,
        )

        stride = 64
        offsets = {
            _PM_METRIC_SWAP_CHAIN_ADDRESS: 0,
            _PM_METRIC_PRESENT_START_TIME: 8,
            _PM_METRIC_BETWEEN_PRESENTS: 16,
            _PM_METRIC_BETWEEN_DISPLAY_CHANGE: 24,
            _PM_METRIC_PRESENT_MODE: 32,
            _PM_METRIC_PC_LATENCY: 40,
            _PM_METRIC_CLICK_TO_PHOTON_LATENCY: 48,
            _PM_METRIC_DROPPED_FRAMES: 56,
        }

        class _FakeDll:
            def __init__(self) -> None:
                self.calls = 0

            def pmConsumeFrames(self, _fq: Any, _pid: int, buf: Any, num_ptr: Any) -> int:
                self.calls += 1
                if self.calls > 1:
                    num_ptr._obj.value = 0
                    return 0
                mv = memoryview(buf).cast("B")
                # Frame 0: normal displayed frame (165 FPS / 6.06 ms, HW Composed Indep Flip, 14.2 ms PC lat)
                # PM_METRIC_PRESENT_START_TIME is reported in PM_UNIT_MILLISECONDS (10006.0 ms -> 10.006 s)
                struct.pack_into("<Q", mv, 0 * stride + 0, 0x1234ABCD)
                struct.pack_into("<d", mv, 0 * stride + 8, 10006.0)
                struct.pack_into("<d", mv, 0 * stride + 16, 5.8)
                struct.pack_into("<d", mv, 0 * stride + 24, 6.06)
                struct.pack_into("<i", mv, 0 * stride + 32, 8)
                struct.pack_into("<d", mv, 0 * stride + 40, 14.2)
                struct.pack_into("<?", mv, 0 * stride + 56, False)
                # Frame 1: dropped frame (present valid, display ignored because dropped=True)
                struct.pack_into("<Q", mv, 1 * stride + 0, 0x1234ABCD)
                struct.pack_into("<d", mv, 1 * stride + 8, 10012.0)
                struct.pack_into("<d", mv, 1 * stride + 16, 5.9)
                struct.pack_into("<d", mv, 1 * stride + 24, 0.0)
                struct.pack_into("<i", mv, 1 * stride + 32, 8)
                struct.pack_into("<d", mv, 1 * stride + 40, 0.0)
                struct.pack_into("<d", mv, 1 * stride + 48, 18.5)
                struct.pack_into("<?", mv, 1 * stride + 56, True)
                num_ptr._obj.value = 2
                return 0

        client = _PresentMonSDKClient(tmp_path / "PresentMonAPI2Loader.dll")
        client._dll = _FakeDll()
        client._session = ctypes.c_void_p(1)
        client._frame_query = ctypes.c_void_p(2)
        client._blob_size = stride
        client._offsets = offsets
        client._tracked_pid = 4242
        client._blob_buf = ctypes.create_string_buffer(stride * 4)

        frames = client.consume_frames()
        assert len(frames) == 2
        assert frames[0] == (10.006, 5.8, 6.06, 14.2, "Hardware Composed: Independent Flip", 0x1234ABCD, 0, 0.0)
        assert frames[1] == (10.012, 5.9, None, 18.5, "Hardware Composed: Independent Flip", 0x1234ABCD, 0, 0.0)

    def test_batched_etw_flushes_with_qpc_timestamps_have_zero_gaps(self) -> None:
        # Simulate 4 ETW batches spaced 250 ms apart, each delivering 40 frames at 160 FPS (6.25 ms)
        buf = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240)
        ts = 50.0
        for _batch in range(4):
            for _f in range(40):
                ts += 0.00625
                buf.push_frame(
                    pid=4242,
                    exe_name="DS2.exe",
                    ts_s=ts,
                    present_ms=6.25,
                    display_ms=6.25,
                    present_mode="Hardware Composed: Independent Flip",
                )
        graph = buf.snapshot_graph_payload(now_s=None)
        # 1.0 s of continuous frames = 40 contiguous 25 ms buckets at the right edge, ZERO interior gaps!
        tail = graph["d_max"][-40:]
        assert all(v > 0.0 for v in tail), f"Found unexpected gap in continuous 1.0 s stream: {tail}"

    def test_present_start_time_milliseconds_does_not_wipe_ring_buckets(self, tmp_path: Path) -> None:
        """Regression guard: PresentMon reports PM_METRIC_PRESENT_START_TIME in ms; verify seconds conversion."""
        import ctypes
        import struct
        from capture.overlay_live import (
            _PM_METRIC_BETWEEN_DISPLAY_CHANGE,
            _PM_METRIC_BETWEEN_PRESENTS,
            _PM_METRIC_DROPPED_FRAMES,
            _PM_METRIC_PRESENT_MODE,
            _PM_METRIC_PRESENT_START_TIME,
            _PM_METRIC_SWAP_CHAIN_ADDRESS,
            _PresentMonSDKClient,
        )

        stride = 48
        offsets = {
            _PM_METRIC_SWAP_CHAIN_ADDRESS: 0,
            _PM_METRIC_PRESENT_START_TIME: 8,
            _PM_METRIC_BETWEEN_PRESENTS: 16,
            _PM_METRIC_BETWEEN_DISPLAY_CHANGE: 24,
            _PM_METRIC_PRESENT_MODE: 32,
            _PM_METRIC_DROPPED_FRAMES: 40,
        }

        class _FakeDll:
            def __init__(self) -> None:
                self.done = False

            def pmConsumeFrames(self, _fq: Any, _pid: int, buf: Any, num_ptr: Any) -> int:
                if self.done:
                    num_ptr._obj.value = 0
                    return 0
                self.done = True
                mv = memoryview(buf).cast("B")
                # Pack 50 consecutive 6.1 ms frames with PM_UNIT_MILLISECONDS timestamps (50000.0 ms .. 50305.0 ms)
                for i in range(50):
                    base = i * stride
                    struct.pack_into("<Q", mv, base + 0, 0xAAAA)
                    struct.pack_into("<d", mv, base + 8, 50000.0 + i * 6.1)
                    struct.pack_into("<d", mv, base + 16, 6.1)
                    struct.pack_into("<d", mv, base + 24, 6.1)
                    struct.pack_into("<i", mv, base + 32, 8)
                    struct.pack_into("<?", mv, base + 40, False)
                num_ptr._obj.value = 50
                return 0

        client = _PresentMonSDKClient(tmp_path / "PresentMonAPI2Loader.dll")
        client._dll = _FakeDll()
        client._session = ctypes.c_void_p(1)
        client._frame_query = ctypes.c_void_p(2)
        client._blob_size = stride
        client._offsets = offsets
        client._tracked_pid = 4242
        client._blob_buf = ctypes.create_string_buffer(stride * 64)

        frames = client.consume_frames()
        assert len(frames) == 50
        buf = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240)
        for ts_s, p_ms, d_ms, pc_ms, pm_str, _sc, pso_cnt, pso_ms in frames:
            buf.push_frame(
                pid=4242,
                exe_name="hl2.exe",
                ts_s=ts_s,
                present_ms=p_ms,
                display_ms=d_ms,
                pc_latency_ms=pc_ms,
                present_mode=pm_str,
                pso_compile_count=pso_cnt,
                pso_compile_ms=pso_ms,
            )

        graph = buf.snapshot_graph_payload(now_s=None)
        # 50 * 6.1 ms = 305 ms -> spans ~12-13 contiguous 25 ms buckets (NOT 1 wiped bucket!)
        nonzero = [v for v in graph["d_max"] if v > 0.0]
        assert len(nonzero) >= 12
        assert all(v > 0.0 for v in graph["d_max"][-12:])

    def test_passive_stream_primary_swapchain_filter_and_etw_burst_continuity(self, tmp_path: Path) -> None:
        """End-to-end PassivePresentMonLiveStream test for burst continuity + secondary swapchain filtering."""
        import threading

        fake_dll = tmp_path / "PresentMonAPI2Loader.dll"
        fake_dll.write_bytes(b"MZ")

        delivered_ev = threading.Event()
        batches_sent = 0

        class _BurstSdk:
            def __init__(self, _path: Path) -> None:
                self.is_open = False
                self.tracked_pid: int | None = None
                self._ts = 100.0

            def open(self) -> bool:
                self.is_open = True
                return True

            def set_tracked_pid(self, pid: int | None) -> bool:
                self.tracked_pid = pid
                return True

            def consume_frames(self) -> list[tuple[float | None, float | None, float | None, float | None, str | None, int | None]]:
                nonlocal batches_sent
                if batches_sent >= 3:
                    delivered_ev.set()
                    return []
                batches_sent += 1
                out = []
                # Each ETW burst spans ~250 ms (40 primary frames @ 6.25 ms + 2 secondary UI frames @ 16.67 ms)
                for i in range(40):
                    self._ts += 0.00625
                    out.append((self._ts, 6.25, 6.25, 12.0, "Hardware Composed: Independent Flip", 0xAAAA))
                    if i in (10, 30):
                        out.append((self._ts, 16.67, 16.67, None, "Composed: Flip", 0xBBBB))
                return out

            def close(self) -> None:
                self.is_open = False

        stream = PassivePresentMonLiveStream(
            dll_path_resolver=lambda: fake_dll,
            foreground_query=lambda: (4242, "DS2.exe"),
            sdk_factory=_BurstSdk,
            poll_interval_s=0.02,
            fg_poll_interval_s=0.02,
            emit_interval_s=0.05,
        )
        try:
            stream.start()
            assert delivered_ev.wait(timeout=2.0), "Fake burst SDK did not finish delivering frames"
            fg = stream.current_state()
            assert fg.is_3d_app_focused is True
            assert fg.active_exe == "DS2.exe"

            summ, graph = stream.snapshot_live_metrics_and_graph()
            # 3 bursts * 250 ms = 750 ms -> 30 contiguous 25 ms buckets with ZERO gaps
            tail = graph["d_max"][-28:]
            assert all(v > 0.0 for v in tail), f"Unexpected gap in ETW burst tail: {tail}"
            # Secondary swapchain (16.67 ms on 0xBBBB) must be filtered out; max must stay ~6.25 ms!
            assert max(graph["d_max"]) == pytest.approx(6.25, abs=0.02)
            assert summ["display_fps"] == pytest.approx(160.0, abs=1.0)
        finally:
            stream.stop()

    def test_passive_stream_recovers_from_transient_sdk_exception(self, tmp_path: Path) -> None:
        """Regression guard: a transient exception in consume_frames must never kill the live stream thread."""
        import threading

        fake_dll = tmp_path / "PresentMonAPI2Loader.dll"
        fake_dll.write_bytes(b"MZ")

        recovered_ev = threading.Event()
        attempts = {"open": 0}

        class _FlakySdk:
            def __init__(self, _path: Path) -> None:
                self.is_open = False
                self.tracked_pid: int | None = None
                self._id = attempts["open"]
                attempts["open"] += 1

            def open(self) -> bool:
                self.is_open = True
                return True

            def set_tracked_pid(self, pid: int | None) -> bool:
                self.tracked_pid = pid
                return True

            def consume_frames(self) -> list[tuple[float | None, float | None, float | None, float | None, str | None, int | None]]:
                if self._id == 0:
                    raise RuntimeError("transient SDK read error")
                recovered_ev.set()
                return [(200.0 + i * 0.005, 5.0, 5.0, None, "Hardware: Independent Flip", 0xCCCC) for i in range(15)]

            def close(self) -> None:
                self.is_open = False

        # Use a fast-advancing clock so the 5s reopen backoff triggers immediately in tests
        t_val = [100.0]

        def _fast_clock() -> float:
            t_val[0] += 6.0
            return t_val[0]

        stream = PassivePresentMonLiveStream(
            dll_path_resolver=lambda: fake_dll,
            foreground_query=lambda: (4242, "hl2.exe"),
            sdk_factory=_FlakySdk,
            clock=_fast_clock,
            poll_interval_s=0.02,
            fg_poll_interval_s=0.02,
        )
        try:
            stream.start()
            assert recovered_ev.wait(timeout=2.0), "Passive stream thread died instead of recovering"
            assert stream.is_running() is True
            assert attempts["open"] >= 2
        finally:
            stream.stop()


class TestGraphUpdateRateConfig:
    def test_clamp_overlay_graph_hz_and_settings_roundtrip(self, tmp_path: Path) -> None:
        assert clamp_overlay_graph_hz(None) == DEFAULT_GRAPH_REFRESH_HZ
        assert clamp_overlay_graph_hz("bad") == DEFAULT_GRAPH_REFRESH_HZ
        assert clamp_overlay_graph_hz(5) == MIN_GRAPH_REFRESH_HZ == 20
        assert clamp_overlay_graph_hz(20) == 20
        assert clamp_overlay_graph_hz(45) == 45
        assert clamp_overlay_graph_hz(60) == 60
        assert clamp_overlay_graph_hz(144) == MAX_GRAPH_REFRESH_HZ == 60

        sp = tmp_path / "lab_settings.json"
        s = CaptureSettings(overlay_enabled=True, overlay_graph_hz=60)
        assert s.overlay_graph_hz == 60
        s.save(sp)
        loaded = CaptureSettings.load(sp)
        assert loaded.overlay_graph_hz == 60

        # Out-of-range values clamp cleanly on load
        sp2 = tmp_path / "lab_settings_low.json"
        sp2.write_text(json.dumps({"overlay_graph_hz": 5}), encoding="utf-8")
        assert CaptureSettings.load(sp2).overlay_graph_hz == 20

    def test_passive_stream_set_update_hz_updates_emit_and_flush_cadence(self, tmp_path: Path) -> None:
        stream = PassivePresentMonLiveStream(
            dll_path_resolver=lambda: None,
            update_hz=20,
        )
        assert stream.update_hz() == 20
        assert stream.ring.emit_interval_s == pytest.approx(1.0 / 20.0, rel=1e-4)
        assert stream._etw_flush_ms == 50

        assert stream.set_update_hz(60) == 60
        assert stream.update_hz() == 60
        assert stream.ring.emit_interval_s == pytest.approx(1.0 / 60.0, rel=1e-4)
        assert stream._etw_flush_ms == 17
        assert stream._poll_interval_s <= (1.0 / 60.0)

        # Clamping bounds enforced live
        assert stream.set_update_hz(120) == 60
        assert stream.set_update_hz(1) == 20

    def test_master_hotkey_preserves_overlay_graph_hz(self, tmp_path: Path) -> None:
        repo = _make_fake_repo(tmp_path)
        sp = tmp_path / "lab_settings.json"
        CaptureSettings(
            overlay_enabled=True,
            overlay_graph_hz=45,
            overlay_toggle_hotkey="Ctrl+Shift+O",
        ).save(sp)

        spawned: list[_FakeProc] = []
        client = NativeOverlayClient(
            repo_root=repo,
            popen_factory=lambda cmd, **_kw: (spawned.append(_FakeProc(cmd)) or spawned[-1]),
        )
        hk = _FakeHotkeyListener()
        stream = _FakeLiveStream()
        mgr = CaptureManager(
            settings_path=sp,
            overlay_client=client,
            overlay_hotkey_listener=hk,  # type: ignore[arg-type]
            overlay_live_stream=stream,  # type: ignore[arg-type]
            start_health_monitor=False,
        )
        try:
            assert stream.hz_updates[-1] == 45
            assert mgr.handle_overlay_toggle_hotkey() is False
            assert mgr.settings.overlay_graph_hz == 45
            assert mgr.handle_overlay_toggle_hotkey() is True
            assert mgr.settings.overlay_graph_hz == 45
            assert stream.hz_updates[-1] == 45
        finally:
            mgr.shutdown()


class TestMedianCenteredYScaleAndClippedSpikes:
    def test_compute_target_y_max_non_fg_fg_floor_and_fallbacks(self) -> None:
        # Steady non-FG trace: display_med sits at exact 50% vertical height
        assert compute_target_y_max(6.1, 6.1) == pytest.approx(12.2, abs=1e-6)
        assert compute_target_y_max(6.1, 6.5) == pytest.approx(12.2, abs=1e-6)

        # Frame Gen split (4x FG: Display 4.0 ms, Present 16.0 ms -> max(8.0, 1.35 * 16.0 = 21.6))
        assert compute_target_y_max(4.0, 16.0) == pytest.approx(21.6, abs=1e-6)
        # 2x FG (Display 6.0 ms, Present 12.0 ms -> max(12.0, 1.35 * 12.0 = 16.2))
        assert compute_target_y_max(6.0, 12.0) == pytest.approx(16.2, abs=1e-6)

        # Ultra-high FPS menu respects min_y_max_ms=4.0 floor
        assert compute_target_y_max(1.2, 1.2) == pytest.approx(4.0, abs=1e-6)

        # Present-only and empty fallbacks
        assert compute_target_y_max(None, 8.0) == pytest.approx(16.0, abs=1e-6)
        assert compute_target_y_max(None, None) == pytest.approx(16.67, abs=1e-6)

    def test_smooth_y_scale_tracker_snap_deadband_glide_and_reset(self) -> None:
        tracker = SmoothYScaleTracker(tau_s=1.2, deadband_ratio=0.015, min_y_max_ms=4.0)

        # Instant snap on first update (never slowly ramping up from 0)
        y0 = tracker.update(12.2, now_s=100.0)
        assert y0 == pytest.approx(12.2, abs=1e-6)

        # Micro-jitter deadband (< 1.5% fluctuation holds y_max_ms completely constant)
        for delta in (0.05, -0.08, 0.12, -0.15):
            assert tracker.update(12.2 + delta, dt_s=0.125) == pytest.approx(12.2, abs=1e-6)

        # Sustained shift from 6.1 ms (y_max=12.2) to 12.5 ms (y_max=25.0) glides smoothly without overshoot
        vals: list[float] = []
        prev = y0
        for _ in range(30):
            cur = tracker.update(25.0, dt_s=0.2)
            assert cur >= prev
            assert cur <= 25.0
            vals.append(cur)
            prev = cur
        # After 1.2 s (6 steps of 0.2 s), EMA covers ~63.2% of gap -> ~20.3 ms
        assert vals[5] == pytest.approx(12.2 + (1.0 - 2.718281828 ** -1.0) * (25.0 - 12.2), abs=0.1)
        # After 6.0 s (30 steps), converged closely toward 25.0 ms
        assert vals[-1] > 24.5

        # Reset (PID switch) snaps instantly to the new game's target
        tracker.reset()
        assert tracker.value is None
        assert tracker.update(8.0, now_s=200.0) == pytest.approx(8.0, abs=1e-6)

    def test_ring_buffer_outlier_immunity_and_clipped_peak_lifecycle(self) -> None:
        clock = _FakeClock(100.0)
        buf = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240, clock=clock)

        # 1. Steady 164 FPS (6.1 ms) baseline + ONE massive 75.0 ms single-frame display spike
        t = 100.0
        for i in range(60):
            d_ft = 75.0 if i == 30 else 6.1
            p_ft = 22.0 if i == 30 else 6.1
            buf.push_frame(
                pid=4242,
                exe_name="DS2.exe",
                ts_s=t + i * 0.0061,
                present_ms=p_ft,
                display_ms=d_ft,
                present_mode="Hardware Composed: Independent Flip",
            )

        g1 = buf.snapshot_graph_payload(now_s=t + 60 * 0.0061)
        # Outlier immunity: y_max_ms stays anchored at 2 * median (~12.2 ms), NOT blown out to 75 ms!
        assert g1["y_max_ms"] == pytest.approx(12.2, abs=0.15)
        assert g1["y_mid_ms"] == pytest.approx(6.1, abs=0.1)
        assert g1["clipped_peak_ms"] == pytest.approx(75.0, abs=0.01)
        assert g1["clipped_peak_source"] == "display"

        # 2. Advance past the 6.0 s rolling window with steady 6.1 ms frames -> spike scrolls off & clears
        t2 = t + 6.4
        for i in range(40):
            buf.push_frame(
                pid=4242,
                exe_name="DS2.exe",
                ts_s=t2 + i * 0.0061,
                present_ms=6.1,
                display_ms=6.1,
                present_mode="Hardware Composed: Independent Flip",
            )
        g2 = buf.snapshot_graph_payload(now_s=t2 + 40 * 0.0061)
        assert g2["y_max_ms"] == pytest.approx(12.2, abs=0.15)
        assert g2["clipped_peak_ms"] is None
        assert g2["clipped_peak_source"] is None

        # 3. Present-only 20.0 ms spike (while Display stays smooth at 6.1 ms) -> source == "present"
        t3 = t2 + 0.3
        buf.push_frame(
            pid=4242,
            exe_name="DS2.exe",
            ts_s=t3,
            present_ms=20.0,
            display_ms=6.1,
            present_mode="Hardware Composed: Independent Flip",
        )
        g3 = buf.snapshot_graph_payload(now_s=t3)
        assert g3["y_max_ms"] == pytest.approx(12.2, abs=0.15)
        assert g3["clipped_peak_ms"] == pytest.approx(20.0, abs=0.01)
        assert g3["clipped_peak_source"] == "present"

        # 4. Direct helper edge check: display clip takes priority over higher/lower present clip
        pk, src = compute_visible_clipped_peak([6.1, 18.0, 6.1], [6.1, 24.5, 6.1], 12.2)
        assert pk == pytest.approx(24.5, abs=0.01)
        assert src == "display"


class TestOverlayPsoCompileWarnings:
    def test_live_sdk_unpacks_pso_uint64_and_ring_window_evicts_cleanly(self, tmp_path: Path) -> None:
        import ctypes
        import struct
        from capture.overlay_live import (
            _PM_METRIC_BETWEEN_DISPLAY_CHANGE,
            _PM_METRIC_BETWEEN_PRESENTS,
            _PM_METRIC_DROPPED_FRAMES,
            _PM_METRIC_PRESENT_MODE,
            _PM_METRIC_PRESENT_START_TIME,
            _PM_METRIC_PSO_COMPILE_COUNT,
            _PM_METRIC_PSO_COMPILE_TIME,
            _PM_METRIC_SWAP_CHAIN_ADDRESS,
            _PresentMonSDKClient,
        )

        stride = 64
        offsets = {
            _PM_METRIC_SWAP_CHAIN_ADDRESS: 0,
            _PM_METRIC_PRESENT_START_TIME: 8,
            _PM_METRIC_BETWEEN_PRESENTS: 16,
            _PM_METRIC_BETWEEN_DISPLAY_CHANGE: 24,
            _PM_METRIC_PRESENT_MODE: 32,
            _PM_METRIC_DROPPED_FRAMES: 40,
            _PM_METRIC_PSO_COMPILE_COUNT: 48,
            _PM_METRIC_PSO_COMPILE_TIME: 56,
        }

        class _PsoDll:
            def __init__(self) -> None:
                self.done = False

            def pmConsumeFrames(self, _fq: Any, _pid: int, buf: Any, num_ptr: Any) -> int:
                if self.done:
                    num_ptr._obj.value = 0
                    return 0
                self.done = True
                mv = memoryview(buf).cast("B")
                struct.pack_into("<Q", mv, 0, 0xAAAA)
                struct.pack_into("<d", mv, 8, 100000.0)
                struct.pack_into("<d", mv, 16, 6.1)
                struct.pack_into("<d", mv, 24, 6.1)
                struct.pack_into("<i", mv, 32, 8)
                struct.pack_into("<?", mv, 40, False)
                struct.pack_into("<Q", mv, 48, 42)
                struct.pack_into("<d", mv, 56, 18.4)
                num_ptr._obj.value = 1
                return 0

        client = _PresentMonSDKClient(tmp_path / "PresentMonAPI2Loader.dll")
        client._dll = _PsoDll()
        client._session = ctypes.c_void_p(1)
        client._frame_query = ctypes.c_void_p(2)
        client._blob_size = stride
        client._offsets = offsets
        client._tracked_pid = 4242
        client._blob_buf = ctypes.create_string_buffer(stride * 4)

        frames = client.consume_frames()
        assert len(frames) == 1
        assert frames[0][6] == 42
        assert frames[0][7] == pytest.approx(18.4, abs=1e-4)

        buf = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240)
        ts_s, p_ms, d_ms, pc_ms, pm_str, _sc, pso_cnt, pso_ms = frames[0]
        buf.push_frame(
            pid=4242,
            exe_name="DS2.exe",
            ts_s=ts_s,
            present_ms=p_ms,
            display_ms=d_ms,
            present_mode=pm_str,
            pso_compile_count=pso_cnt,
            pso_compile_ms=pso_ms,
        )
        s1 = buf.summary(now_s=ts_s)
        assert s1["pso_compile_count"] == 42
        assert s1["pso_compile_ms"] == pytest.approx(18.4, abs=0.01)
        # 42 events in 18.4 ms (0.44 ms/event) on a smooth 6.1 ms frame is micro-churn -> silent
        assert s1["pso_severity"] == "none"
        assert build_pso_warning_banner(pso_result=s1, live=True) is None

        # Push a couple steady 6.1 ms baseline frames so steady-state median is 6.1 ms,
        # then a real frame-correlated PSO stall (42.0 ms hitch with 8.5 ms compile) -> Tier 2 stall banner
        buf.push_frame(pid=4242, exe_name="DS2.exe", ts_s=ts_s + 0.01, present_ms=6.1, display_ms=6.1, present_mode=pm_str)
        buf.push_frame(pid=4242, exe_name="DS2.exe", ts_s=ts_s + 0.02, present_ms=6.1, display_ms=6.1, present_mode=pm_str)
        buf.push_frame(
            pid=4242,
            exe_name="DS2.exe",
            ts_s=ts_s + 0.05,
            present_ms=6.1,
            display_ms=42.0,
            present_mode=pm_str,
            pso_compile_count=2,
            pso_compile_ms=8.5,
        )
        s_stall = buf.summary(now_s=ts_s + 0.05)
        assert s_stall["pso_severity"] == "stall"
        live_banner = build_pso_warning_banner(pso_result=s_stall, live=True)
        assert live_banner is not None
        assert live_banner["severity"] == "stall"
        assert live_banner["icon"] == "!"
        assert "PSO STALL" in live_banner["text"]
        assert "42.0 ms" in live_banner["text"]

        # Advance > 6.0 s with clean frames -> PSO count scrolls off & banner clears!
        buf.push_frame(pid=4242, exe_name="DS2.exe", ts_s=ts_s + 6.6, present_ms=6.1, display_ms=6.1)
        s2 = buf.summary(now_s=ts_s + 6.6)
        assert s2["pso_compile_count"] == 0
        assert s2["pso_severity"] == "none"
        assert build_pso_warning_banner(pso_result=s2, live=True) is None

    def test_saved_run_pso_warning_standalone_and_combined_with_mpo(self) -> None:
        # Clean MPO + legacy 2,076 PSO compiles (no compile ms) -> blue PSO Warmup info banner
        run_pso = {
            "framerate_stats": {"geomean_ft_ms": 6.10, "p99_ft_ms": 11.40},
            "frame_time": {
                "present_mode": "Hardware Composed: Independent Flip",
                "pso_compile_count": 2076,
            },
        }
        _stats, warn = build_overlay_stats_and_warning_from_run(run_pso)
        assert warn is not None
        assert warn["severity"] == "warmup"
        assert warn["icon"] == "i"
        assert "PSO Warmup · 2,076 shaders" in warn["text"]

        # Clean MPO + micro-churn legacy summary (21,711 events in 4,000 ms = 0.18 ms/event) -> suppressed
        run_churn = {
            "framerate_stats": {"geomean_ft_ms": 6.10, "p99_ft_ms": 11.40},
            "frame_time": {
                "present_mode": "Hardware Composed: Independent Flip",
                "pso_compile_count": 21711,
                "total_pso_compile_ms": 4000.0,
            },
        }
        _stats_c, warn_c = build_overlay_stats_and_warning_from_run(run_churn)
        assert warn_c is None

        # Composed: Flip + 2,076 PSO compiles -> combined warning preserves both
        run_both = {
            "framerate_stats": {"geomean_ft_ms": 6.10, "p99_ft_ms": 11.40},
            "frame_time": {
                "present_mode": "Composed: Flip",
                "pso_compile_count": 2076,
            },
        }
        _stats2, warn2 = build_overlay_stats_and_warning_from_run(run_both)
        assert warn2 is not None
        assert "MPO FALLBACK" in warn2["text"]
        assert "PSO Warmup · 2,076 shaders" in warn2["text"]


class TestSwapchainSwitchRollbackAndWatchdog:
    def test_swapchain_selector_switches_promptly_on_dlss_fg_teardown_and_resists_ui_chatter(self) -> None:
        from capture.overlay_live import _SwapchainSelector

        sel = _SwapchainSelector(window_s=1.0, stale_timeout_s=0.5)
        sc_fg = 0xAAA1
        sc_ui = 0xBBB2
        sc_native = 0xCCC3

        # 1. DLSS-G swapchain runs hot for 5 s with occasional low-Hz UI swapchain frames
        t = 10.0
        for step in range(200):
            t = 10.0 + step * 0.025
            batch = [sc_fg, sc_fg, sc_fg, sc_fg]
            if step % 4 == 0:
                batch.append(sc_ui)
            prim = sel.observe(4242, batch, now=t)
            assert prim == sc_fg

        # 2. Brief 0.2 s hitch where only sc_ui emits -> must NOT flip to sc_ui (< 0.5 s stale timeout)
        prim_hitch = sel.observe(4242, [sc_ui], now=t + 0.20)
        assert prim_hitch == sc_fg

        # 3. User turns DLSS FG OFF -> sc_fg is destroyed; sc_native begins presenting on same PID
        t_off = t + 0.25
        for step in range(30):
            now_t = t_off + step * 0.025
            prim = sel.observe(4242, [sc_native, sc_native], now=now_t)
        # Well within 0.75 s (vs 15-30 s under old cumulative counter), selector locks cleanly onto sc_native
        assert sel.active_swapchain == sc_native
        assert prim == sc_native

    def test_ring_buffer_ignores_single_late_frame_but_recovers_on_qpc_timestamp_rollback(self) -> None:
        buf = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240)
        # Simulate 5 minutes of gameplay on PID 4242 (head around 300.0 s)
        for i in range(20):
            buf.push_frame(pid=4242, exe_name="DS2.exe", ts_s=299.5 + i * 0.025, present_ms=6.1, display_ms=6.1)
        head_before = buf._head_bucket_idx
        assert head_before is not None and head_before > 10000

        # A single rogue out-of-order frame behind the 6 s window must NOT wipe the ring buffer
        buf.push_frame(pid=4242, exe_name="DS2.exe", ts_s=1.0, present_ms=10.0, display_ms=10.0)
        assert buf._head_bucket_idx == head_before

        # 2nd consecutive frame from a reset PresentMon QPC epoch (same PID) triggers clean recovery
        buf.push_frame(pid=4242, exe_name="DS2.exe", ts_s=0.02, present_ms=11.5, display_ms=11.5)
        buf.push_frame(pid=4242, exe_name="DS2.exe", ts_s=0.04, present_ms=11.5, display_ms=11.5)
        summ = buf.summary(now_s=0.05)
        assert summ["sample_count"] == 2
        assert summ["display_ft_med"] == pytest.approx(11.5, abs=0.01)

    def test_passive_stream_watchdog_retracks_and_reopens_with_bounded_backoff(self, tmp_path: Path) -> None:
        import time

        dll_stub = tmp_path / "PresentMonAPI2Loader.dll"
        dll_stub.write_bytes(b"stub")

        now_ref = [100.0]
        events_log: list[str] = []
        mode = ["active"]  # active -> silent -> recovered

        class _FakeSdk:
            def __init__(self, _path: Path) -> None:
                self._open = False
                self._pid: int | None = None
                self.last_consume_status = 0

            @property
            def is_open(self) -> bool:
                return self._open

            @property
            def tracked_pid(self) -> int | None:
                return self._pid

            def open(self) -> bool:
                self._open = True
                events_log.append(f"open@{now_ref[0]:.1f}")
                return True

            def set_tracked_pid(self, pid: int | None) -> bool:
                self._pid = pid
                events_log.append(f"track:{pid}@{now_ref[0]:.1f}")
                return True

            def retrack_current_pid(self) -> bool:
                events_log.append(f"retrack:{self._pid}@{now_ref[0]:.1f}")
                return True

            def consume_frames(self) -> list[tuple[Any, ...]]:
                if mode[0] == "active":
                    return [(now_ref[0], 6.1, 6.1, 14.0, "Hardware Composed: Independent Flip", 0xAAA1, 0, 0.0)] * 4
                if mode[0] == "recovered":
                    return [(0.05, 11.0, 11.0, 18.0, "Hardware Composed: Independent Flip", 0xCCC3, 0, 0.0)] * 4
                return []

            def close(self) -> None:
                self._open = False
                events_log.append(f"close@{now_ref[0]:.1f}")

        stream = PassivePresentMonLiveStream(
            dll_path_resolver=lambda: dll_stub,
            foreground_query=lambda: (4242, "DS2.exe"),
            sdk_factory=_FakeSdk,
            clock=lambda: now_ref[0],
            poll_interval_s=0.008,
            fg_poll_interval_s=0.05,
        )
        stream.start()
        try:
            # Wait briefly for initial active frames
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and stream.ring.summary()["sample_count"] < 4:
                time.sleep(0.01)
            assert stream.ring.summary()["sample_count"] >= 4

            # Simulate PresentMon stalling after DLSS-G swapchain teardown
            mode[0] = "silent"
            now_ref[0] = 102.6  # > 2.5 s -> triggers attempt 0 (lightweight retrack)
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and not any(e.startswith("retrack:4242") for e in events_log):
                time.sleep(0.01)
            assert any(e.startswith("retrack:4242") for e in events_log)

            # Still silent after +6.0 s -> triggers attempt 1 (session close + reopen)
            now_ref[0] = 109.0
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and sum(1 for e in events_log if e.startswith("open@")) < 2:
                time.sleep(0.01)
            assert sum(1 for e in events_log if e.startswith("open@")) >= 2

            # Frames resume on new swapchain with rolled-back QPC timestamp -> ring recovers cleanly!
            mode[0] = "recovered"
            now_ref[0] = 109.2
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                s_rec = stream.ring.summary()
                if s_rec.get("display_ft_med") is not None and abs(float(s_rec["display_ft_med"]) - 11.0) < 0.1:
                    break
                time.sleep(0.01)
            assert stream.ring.summary()["display_ft_med"] == pytest.approx(11.0, abs=0.1)
        finally:
            stream.stop()






