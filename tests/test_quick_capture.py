from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pytest

import db
import services
from capture.app_metadata import extract_exe_metadata, humanize_exe_stem
from capture.overlay_client import NativeOverlayClient, OverlayConfig
from capture.overlay_live import Foreground3DState, PassivePresentMonLiveStream, resolve_overlay_runtime_state
from capture.presentmon_bridge import BridgeSnapshot
from capture.quick_capture import (
    ARM_KIND_CASE,
    ARM_KIND_PROJECT_ROOT,
    CREATED_VIA_QUICK_CAPTURE,
    build_quick_arm_overlay_header_and_pills,
    build_quick_capture_case_spec,
    resolve_default_arm_target,
)
from capture.watcher import CaptureManager
from drivers.sc_telemetry import SCTelemetryCaptureResult
from ui.workbench_helpers import compute_sibling_pill_plan


def _make_pm_csv(
    app_exe: str = "NewGame.exe",
    *,
    num_frames: int = 24,
    with_pso: bool = True,
    salt_offset_s: float = 0.0,
) -> bytes:
    header = (
        "Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,AllowsTearing,"
        "PresentMode,FrameType,Dropped,TimeInSeconds,MsBetweenPresents,MsInPresentAPI,"
        "MsBetweenDisplayChange,MsUntilDisplayed,MsRenderPresentLatency,MsGpuLatency,"
        "MsGpuBusy,MsGpuWait,MsCpuBusy,MsCpuWait,MsClickToPhotonLatency,"
        "MsAllInputToPhotonLatency,MsPcLatency,InstrumentedLatency,MsAnimationError,"
        "MsFlipDelay,PsoCompileCount,MsPsoCompileTime,GPUPower,GPUUtilization,"
        "GPUTemperature,GPUFrequency,GPUMemorySizeUsed,CPUUtilization,CPUFrequency,"
        "CPUPower,CPUTemperature"
    )
    rows = [header]
    t = 1.0 + float(salt_offset_s)
    for i in range(num_frames):
        is_stall = with_pso and i == 10
        ft = 42.0 if is_stall else 8.33
        pso_cnt = 4 if is_stall else 0
        pso_ms = 24.5 if is_stall else 0.0
        rows.append(
            f"{app_exe},4242,0x1234,DXGI,0,1,Hardware: Independent Flip,Application,0,"
            f"{t:.6f},{ft:.3f},0.200,{ft:.3f},6.500,5.000,4.800,4.500,0.300,2.500,5.800,"
            f"NA,NA,14.200,NA,0.120,0.000,{pso_cnt},{pso_ms:.2f},215.0,88.0,64.0,2640,7120,"
            f"32.0,4900,58.0,61.0"
        )
        t += ft / 1000.0
    return ("\n".join(rows) + "\n").encode("utf-8")


@pytest.fixture
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_file = tmp_path / "quick_cap_test.db"
    monkeypatch.setattr(db, "DB_PATH", db_file)
    db.init_db(db_file)
    services.invalidate_summary_cache()
    return db_file


def _create_project(name: str = "Quick Capture Lab") -> int:
    return services.create_project(name, primary_domain="framerate")


class _FakeOverlayStdin:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.closed = False

    def write(self, data: str) -> int:
        self.lines.append(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeOverlayProc:
    def __init__(self) -> None:
        self.pid = 7777
        self.stdin = _FakeOverlayStdin()
        self._rc: int | None = None

    def poll(self) -> int | None:
        return self._rc

    def wait(self, timeout: float | None = None) -> int:
        self._rc = 0
        return 0

    def terminate(self) -> None:
        self._rc = 0

    def kill(self) -> None:
        self._rc = -9


class _FakeBridgeController:
    """Minimal controllable PresentMonBridgeController double for quick-capture flow tests."""

    def __init__(self) -> None:
        self._on_session_complete: Any = None
        self._on_recording_started: Any = None
        self._active = False
        self._snap = BridgeSnapshot()
        self.started_calls: list[dict[str, Any]] = []
        self.recording_started_mono: float | None = None
        self.recording_started_epoch_s: float | None = None

    def snapshot(self) -> BridgeSnapshot:
        return self._snap

    def is_active(self) -> bool:
        return self._active

    def start(self, case_id: int, **kwargs: Any) -> BridgeSnapshot:
        self._active = True
        self.recording_started_mono = time.monotonic()
        self.recording_started_epoch_s = time.time()
        self.started_calls.append({"case_id": int(case_id), **kwargs})
        self._snap = BridgeSnapshot(
            state="RECORDING",
            case_id=int(case_id),
            process_name=str(kwargs.get("process_name") or ""),
            frames=24,
        )
        return self._snap

    def stop(self, *, ingest: bool = True) -> BridgeSnapshot:
        self._active = False
        self._snap = BridgeSnapshot(state="IDLE")
        return self._snap

    def complete(self, *, csv_path: Path | None, frames: int, discarded: bool = False) -> None:
        cid = int(self._snap.case_id or 0)
        proc = self._snap.process_name
        self._active = False
        self._snap = BridgeSnapshot(state="IDLE")
        if self._on_session_complete is not None:
            self._on_session_complete(
                {
                    "case_id": cid,
                    "process_name": proc,
                    "frames": frames,
                    "duration_s": 2.0,
                    "stop_reason": "stdin",
                    "early_stop": False,
                    "discarded": discarded,
                    "had_error": False,
                    "output_csv": csv_path,
                    "pid": 4242,
                    "recording_started_mono": self.recording_started_mono,
                    "recording_started_epoch_s": self.recording_started_epoch_s,
                }
            )

    def shutdown(self) -> None:
        self._active = False


class _FakeOverlayLiveStream:
    def __init__(self, fg_state: Foreground3DState, *, running: bool = True) -> None:
        from capture.overlay_live import Foreground3DTracker

        self.tracker = Foreground3DTracker()
        self._fg_state = fg_state
        self._running = running
        self.paused = False

    def set_state(self, fg_state: Foreground3DState) -> None:
        self._fg_state = fg_state

    def current_state(self) -> Foreground3DState:
        return self._fg_state

    def is_running(self) -> bool:
        return self._running

    def start(self) -> bool:
        self._running = True
        return True

    def stop(self) -> None:
        self._running = False

    def set_excluded_pids(self, _pids: Any) -> None:
        pass

    def set_update_hz(self, _hz: int) -> int:
        return 30

    def set_push_paused(self, paused: bool) -> None:
        self.paused = bool(paused)

    def snapshot_live_metrics_and_graph(self, *, frozen: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        return (
            {
                "pid": self._fg_state.active_pid,
                "exe": self._fg_state.active_exe,
                "sample_count": 30 if self._fg_state.is_3d_app_focused else 0,
                "display_fps": 120.0,
                "present_fps": 120.0,
                "display_ft_avg": 8.33,
                "present_ft_avg": 8.33,
                "pc_latency_ms": 12.4,
                "present_mode_short": "HW Indep. Flip",
                "present_mode_status": "ok",
                "pso_severity": "none",
            },
            {
                "enabled": True,
                "frozen": bool(frozen),
                "window_s": 6.0,
                "buckets": 16,
                "y_max_ms": 16.67,
                "y_mid_ms": 8.33,
                "p_min": [8.0] * 16,
                "p_max": [8.5] * 16,
                "d_min": [8.0] * 16,
                "d_max": [8.5] * 16,
            },
        )


# ---------------------------------------------------------------------------
# 1. Auto-Arming Policy & Unified Arm Target Model
# ---------------------------------------------------------------------------


def test_resolve_default_arm_target_empty_vs_nonempty_project() -> None:
    empty = resolve_default_arm_target(7, "Empty Lab", 0)
    assert empty == {"kind": ARM_KIND_PROJECT_ROOT, "project_id": 7, "project_name": "Empty Lab"}

    disarmed = resolve_default_arm_target(7, "Empty Lab", 0, user_explicitly_disarmed=True)
    assert disarmed is None

    assert resolve_default_arm_target(7, "Populated Lab", 1) is None
    assert resolve_default_arm_target(7, "Populated Lab", 12) is None


# ---------------------------------------------------------------------------
# 2. Win32 Executable Display-Name & Version Metadata Extraction
# ---------------------------------------------------------------------------


def test_extract_exe_metadata_priority_and_fallbacks() -> None:
    # Priority 1: Clean non-generic ProductName wins over FileDescription and stem
    m1 = extract_exe_metadata(
        r"C:\Games\HalfLife2\hl2.exe",
        "hl2.exe",
        version_reader=lambda _p: {
            "ProductName": "Half-Life 2",
            "FileDescription": "Source Engine Launcher",
            "ProductVersion": "1.2.3.4",
            "FileVersion": "1.0.0.0",
        },
    )
    assert m1 == {"exe_name": "hl2.exe", "display_name": "Half-Life 2", "app_version": "1.2.3.4"}

    # Priority 2: Generic ProductName falls back to clean FileDescription
    m2 = extract_exe_metadata(
        r"C:\Games\DS2\DS2.exe",
        "DS2.exe",
        version_reader=lambda _p: {
            "ProductName": "Application",
            "FileDescription": "Death Stranding 2",
            "FileVersion": "1, 0, 5, 2",
        },
    )
    assert m2 == {"exe_name": "DS2.exe", "display_name": "Death Stranding 2", "app_version": "1.0.5.2"}

    # Priority 3: Missing path / no version info falls back cleanly to humanized stem
    m3 = extract_exe_metadata(None, "hl2.exe")
    assert m3 == {"exe_name": "hl2.exe", "display_name": "hl2", "app_version": None}

    m4 = extract_exe_metadata(
        r"C:\missing\cyberpunk_2077.exe",
        "cyberpunk_2077.exe",
        version_reader=lambda _p: {"ProductName": "TODO: <Product name>", "FileVersion": "0.0.0.0"},
    )
    assert m4 == {"exe_name": "cyberpunk_2077.exe", "display_name": "Cyberpunk 2077", "app_version": None}
    assert humanize_exe_stem("MyGame-Win64-Shipping.exe") == "MyGame"


# ---------------------------------------------------------------------------
# 3. Observable Quick-Capture Case Builder (Honest NULLs)
# ---------------------------------------------------------------------------


def test_build_quick_capture_case_spec_only_observable_fields() -> None:
    spec = build_quick_capture_case_spec(
        project_id=3,
        app_id=9,
        hw_config_id=2,
        resolution="2560x1440",
        refresh_hz=240.0,
        vrr_enabled=True,
        app_version="2.13",
        gpu_driver_version="572.42",
        rich_telemetry={"scene": "Area18"},
    )
    assert spec["project_id"] == 3
    assert spec["application_id"] == 9
    assert spec["system_profile_id"] == 2
    assert spec["tested_resolution_w"] == 2560
    assert spec["tested_resolution_h"] == 1440
    assert spec["tested_refresh_rate_hz"] == 240.0
    assert spec["tested_vrr_condition"] == 1
    assert spec["app_version"] == "2.13"
    assert spec["gpu_driver_version"] == "572.42"
    assert spec["scene"] == "Area18"
    assert spec["created_via"] == CREATED_VIA_QUICK_CAPTURE

    # Unobservable fields MUST remain honestly NULL / empty
    assert spec["application_preset_id"] is None
    assert spec["tested_v_sync_condition"] is None
    assert spec["tested_v_sync_provider"] is None
    assert spec["tested_framerate_cap"] is None
    assert spec["tested_framerate_cap_provider"] is None
    assert spec["input_stimulus"] is None
    assert spec["input_action"] is None
    assert spec["tech_config_ids"] == []
    assert spec["tech_stack_key"] == ""
    assert spec["setting_overrides_json"] == "{}"


# ---------------------------------------------------------------------------
# 4. Atomic Quick-Capture Finalization & Rollback Guarantees
# ---------------------------------------------------------------------------


def test_finalize_quick_capture_new_exe_registers_app_case_and_satellites(temp_db: Path) -> None:
    pid = _create_project("New Game Quick Sweep")
    sp_id = services.save_system_profile({"cpu": "Ryzen 7 9800X3D", "gpu": "RTX 5090"})

    raw_csv = _make_pm_csv("NewGame.exe", num_frames=24, with_pso=True)
    res = services.finalize_quick_capture_run(
        project_id=pid,
        exe_name="NewGame.exe",
        exe_path=r"D:\Games\NewGame\NewGame.exe",
        raw_bytes=raw_csv,
        filename="pmbridge_NewGame.csv",
        run_environment={
            "gpu_name": "NVIDIA GeForce RTX 5090",
            "gpu_driver_version": "576.02",
            "cpu_name": "AMD Ryzen 7 9800X3D",
            "os_version": "Windows 11 24H2",
            "display_resolution": "3840x2160",
            "display_refresh_hz": 240.0,
            "capture_source": "presentmon_bridge",
        },
        version_reader=lambda _p: {"ProductName": "New Game Deluxe", "ProductVersion": "1.4.2"},
    )
    assert res is not None
    assert res["app_created"] is True
    assert res["app_title"] == "New Game Deluxe"
    assert res["exe_name"] == "NewGame.exe"
    assert res["created_via"] == "quick_capture"

    with db.get_connection() as conn:
        app_row = conn.execute("SELECT * FROM application WHERE id = ?;", (res["application_id"],)).fetchone()
        assert app_row["title"] == "New Game Deluxe"
        assert app_row["executable_name"] == "NewGame.exe"

        tc_row = conn.execute("SELECT * FROM test_case WHERE id = ?;", (res["case_id"],)).fetchone()
        assert tc_row["created_via"] == "quick_capture"
        assert tc_row["system_profile_id"] == sp_id
        assert tc_row["tested_resolution_w"] == 3840
        assert tc_row["tested_resolution_h"] == 2160
        assert tc_row["tested_refresh_rate_hz"] == 240.0
        assert tc_row["gpu_driver_version"] == "576.02"
        # Honest NULLs on unobservable fields
        assert tc_row["application_preset_id"] is None
        assert tc_row["tested_v_sync_condition"] is None
        assert tc_row["tested_v_sync_provider"] is None
        assert tc_row["tested_framerate_cap"] is None
        assert tc_row["input_stimulus"] is None
        assert tc_row["tech_stack_key"] == ""
        assert tc_row["setting_overrides_json"] == "{}"

        # Attached run + compressed PresentMon frame series + PSO series + run environment
        cap_row = conn.execute(
            "SELECT capture_id FROM lnk_run_capture WHERE test_run_id = ?;",
            (res["run_id"],),
        ).fetchone()
        assert cap_row is not None
        cap_id = int(cap_row["capture_id"])
        assert conn.execute("SELECT frame_count FROM sat_pm_frame_series WHERE capture_id = ?;", (cap_id,)).fetchone()["frame_count"] == 24
        assert conn.execute("SELECT event_count FROM sat_pm_pso_series WHERE capture_id = ?;", (cap_id,)).fetchone()["event_count"] == 1
        assert conn.execute("SELECT display_resolution FROM sat_run_environment WHERE capture_id = ?;", (cap_id,)).fetchone()["display_resolution"] == "3840x2160"

    # Hot-path list_test_cases_with_stats must load nullable quick-captured cases cleanly
    cases, _omnibus = services.list_test_cases_with_stats(pid)
    assert len(cases) == 1
    assert cases[0]["id"] == res["case_id"]
    assert cases[0]["created_via"] == "quick_capture"
    assert cases[0]["run_count"] == 1


def test_finalize_quick_capture_reuses_existing_app_case_insensitively(temp_db: Path) -> None:
    pid = _create_project("Reuse App Lab")
    existing_app_id = services.save_application({"title": "Death Stranding 2", "executable_name": "DS2.exe"})

    res = services.finalize_quick_capture_run(
        project_id=pid,
        exe_name="ds2.exe",
        raw_bytes=_make_pm_csv("ds2.exe", num_frames=16),
        filename="pmbridge_ds2.csv",
    )
    assert res is not None
    assert res["app_created"] is False
    assert res["application_id"] == existing_app_id
    assert res["app_title"] == "Death Stranding 2"

    with db.get_connection() as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM application WHERE LOWER(executable_name) = 'ds2.exe';").fetchone()[0]
        assert cnt == 1


def test_finalize_quick_capture_populates_rich_telemetry_scene(temp_db: Path) -> None:
    from analysis.sc_telemetry import encode_sc_series

    pid = _create_project("Star Citizen Quick Sweep")
    sc_ticks = [{"t_s": 0.0, "server_fps": 22.0}]
    sc_res = SCTelemetryCaptureResult(
        meta={
            "sdk_version": "sc-5.0.4",
            "debug_info_enabled": 1,
            "sample_count": 5,
            "location_hierarchy": "Stanton > ArcCorp > Area18",
            "game_mode": "PU",
            "shard_id": "pub_use1b_042",
        },
        series_ticks=sc_ticks,
        series_blob=encode_sc_series(sc_ticks),
        tick_count=len(sc_ticks),
    )
    res = services.finalize_quick_capture_run(
        project_id=pid,
        exe_name="StarCitizen.exe",
        raw_bytes=_make_pm_csv("StarCitizen.exe", num_frames=20),
        filename="pmbridge_sc.csv",
        sc_telemetry=sc_res,
    )
    assert res is not None
    assert res["scene_name"] == "Area18"
    assert res["scene_id"] is not None

    brief = services.get_test_case_brief(res["case_id"])
    assert brief is not None
    assert brief["scene_name"] == "Area18"
    assert brief["created_via"] == "quick_capture"


def test_finalize_quick_capture_zero_frames_and_exception_rollback_leave_zero_orphans(temp_db: Path) -> None:
    pid = _create_project("Zero Orphan Lab")

    # 1. 0 valid frames -> returns None and writes NOTHING
    header_only = _make_pm_csv("EmptyGame.exe", num_frames=0)
    assert (
        services.finalize_quick_capture_run(
            project_id=pid,
            exe_name="EmptyGame.exe",
            raw_bytes=header_only,
            filename="empty.csv",
        )
        is None
    )

    with db.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM application;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM test_case;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM test_run;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM hub_capture;").fetchone()[0] == 0

    # 2. Mid-transaction exception rolls back application, scene, case, run, and capture atomically
    def _boom(_conn: Any, _cid: int) -> None:
        raise RuntimeError("Simulated mid-transaction failure")

    with pytest.raises(RuntimeError, match="Simulated mid-transaction failure"):
        services.finalize_quick_capture_run(
            project_id=pid,
            exe_name="RollbackGame.exe",
            raw_bytes=_make_pm_csv("RollbackGame.exe", num_frames=20),
            filename="rollback.csv",
            rich_telemetry={"scene": "TestZone"},
            _post_case_hook=_boom,
        )

    with db.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM application;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM application_scene;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM test_case;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM test_run;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM hub_capture;").fetchone()[0] == 0


# ---------------------------------------------------------------------------
# 5. Hotkey Gating, Post-Capture Arming Retention & Overlay QUICK ARM State
# ---------------------------------------------------------------------------


def _make_test_manager(
    tmp_path: Path,
    *,
    fg_state: Foreground3DState,
    fake_bridge: _FakeBridgeController,
    fake_overlay_proc: _FakeOverlayProc | None = None,
    overlay_enabled: bool = False,
    capture_behavior: str = "auto_cloak",
) -> tuple[CaptureManager, _FakeOverlayLiveStream, list[dict[str, Any]]]:
    settings_file = tmp_path / "lab_settings.json"
    live_stream = _FakeOverlayLiveStream(fg_state, running=True)
    sent_procs: list[Any] = []

    overlay_client = None
    if overlay_enabled:
        fake_repo = tmp_path / "fake_repo"
        ov_bin = fake_repo / "native" / "overlay" / "build" / "backporch-overlay.exe"
        ov_bin.parent.mkdir(parents=True, exist_ok=True)
        ov_bin.write_bytes(b"MZ")
        proc_obj = fake_overlay_proc or _FakeOverlayProc()

        def _fake_popen(*_a: Any, **_kw: Any) -> Any:
            sent_procs.append(proc_obj)
            return proc_obj

        overlay_client = NativeOverlayClient(repo_root=fake_repo, popen_factory=_fake_popen)

    mgr = CaptureManager(
        settings_path=settings_file,
        bridge_controller=fake_bridge,  # type: ignore[arg-type]
        overlay_client=overlay_client,
        overlay_live_stream=live_stream,  # type: ignore[arg-type]
        start_overlay_live_stream=False,
        start_health_monitor=False,
        beep_fn=lambda *_a: None,
    )
    mgr.patch_settings(
        capture_source="PRESENTMON_BRIDGE",
        bridge_hotkey_enabled=False,
        bridge_capture_duration_s=0,
        bridge_hotkey_delay_s=0,
        overlay_enabled=overlay_enabled,
        overlay_visibility_mode="auto",
        overlay_capture_behavior=capture_behavior,
    )
    mgr.bridge_availability = lambda **_kw: {"available": True, "exe_path": "fake-bridge.exe", "reason": "OK"}  # type: ignore[method-assign]
    return mgr, live_stream, sent_procs


def _last_overlay_state(proc: _FakeOverlayProc) -> dict[str, Any]:
    states = [
        json.loads(line)
        for line in proc.stdin.lines
        if line.strip() and json.loads(line).get("type") == "state"
    ]
    assert states, "Expected at least one overlay state message"
    return states[-1]


def test_quick_capture_hotkey_blocked_on_desktop_and_denylisted_browser(
    temp_db: Path,
    tmp_path: Path,
) -> None:
    pid = _create_project("Desktop Gate Lab")
    fake_bridge = _FakeBridgeController()
    desktop_fg = Foreground3DState(
        is_3d_app_focused=False,
        active_pid=None,
        active_exe="",
        foreground_pid=101,
        foreground_exe="chrome.exe",
        presents_in_window=0,
    )
    mgr, _stream, _procs = _make_test_manager(tmp_path, fg_state=desktop_fg, fake_bridge=fake_bridge)
    try:
        mgr.arm_project_root(pid, "Desktop Gate Lab")
        assert mgr.is_project_root_armed(pid)
        assert mgr.armed_case_id is None

        action = mgr.handle_bridge_hotkey_press()
        assert action == "no_focused_3d_app"
        assert fake_bridge.started_calls == []

        with db.get_connection() as conn:
            assert conn.execute("SELECT COUNT(*) FROM application;").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM test_case;").fetchone()[0] == 0

        _seq, evs = mgr.events_since(0)
        assert any("Focus a 3D application to quick-capture" in str(ev.get("message") or "") for ev in evs)
    finally:
        mgr.shutdown()


def test_quick_capture_stays_armed_and_mints_independent_cases(
    temp_db: Path,
    tmp_path: Path,
) -> None:
    pid = _create_project("Multi Capture Sweep")
    fake_bridge = _FakeBridgeController()
    game_fg = Foreground3DState(
        is_3d_app_focused=True,
        active_pid=4242,
        active_exe="hl2.exe",
        foreground_pid=4242,
        foreground_exe="hl2.exe",
        presents_in_window=30,
        active_exe_path=r"C:\Games\HL2\hl2.exe",
        foreground_exe_path=r"C:\Games\HL2\hl2.exe",
    )
    mgr, _stream, _procs = _make_test_manager(tmp_path, fg_state=game_fg, fake_bridge=fake_bridge)
    try:
        mgr.arm_project_root(pid, "Multi Capture Sweep")

        # Capture #1
        assert mgr.handle_bridge_hotkey_press() == "started_quick_capture"
        csv1 = tmp_path / "cap1.csv"
        csv1.write_bytes(_make_pm_csv("hl2.exe", num_frames=20, salt_offset_s=0.0))
        fake_bridge.complete(csv_path=csv1, frames=20)

        # Project Root remains armed after Capture #1
        assert mgr.is_project_root_armed(pid)
        assert mgr.armed_case_id is None

        # Aborted capture writes nothing and keeps Project Root armed
        assert mgr.handle_bridge_hotkey_press() == "started_quick_capture"
        fake_bridge.complete(csv_path=None, frames=0, discarded=True)
        assert mgr.is_project_root_armed(pid)

        # Capture #2 mints a second independent case
        assert mgr.handle_bridge_hotkey_press() == "started_quick_capture"
        csv2 = tmp_path / "cap2.csv"
        csv2.write_bytes(_make_pm_csv("hl2.exe", num_frames=22, salt_offset_s=10.0))
        fake_bridge.complete(csv_path=csv2, frames=22)

        assert mgr.is_project_root_armed(pid)
        cases, _om = services.list_test_cases_with_stats(pid)
        assert len(cases) == 2
        assert cases[0]["id"] != cases[1]["id"]
        assert all(c["created_via"] == "quick_capture" for c in cases)
        assert all(c["run_count"] == 1 for c in cases)
    finally:
        mgr.shutdown()


def test_overlay_quick_arm_desktop_ingame_and_capture_modes(
    temp_db: Path,
    tmp_path: Path,
) -> None:
    # 1. Pure runtime state check for quick_armed / armed across all 3 During Capture modes
    rt_desk = resolve_overlay_runtime_state(
        module_enabled=True,
        visibility_mode="auto",
        capture_behavior="auto_cloak",
        is_3d_app_focused=False,
        session_state="armed",
    )
    assert rt_desk["cloaked"] is False
    assert rt_desk["draw_graph"] is False

    rt_game = resolve_overlay_runtime_state(
        module_enabled=True,
        visibility_mode="auto",
        capture_behavior="auto_cloak",
        is_3d_app_focused=True,
        session_state="armed",
    )
    assert rt_game["cloaked"] is False
    assert rt_game["draw_graph"] is True

    for cap_mode, exp_cloak, exp_graph in (
        ("auto_cloak", True, False),
        ("freeze_graph", False, False),
        ("keep_live", False, True),
    ):
        rt_cap = resolve_overlay_runtime_state(
            module_enabled=True,
            visibility_mode="auto",
            capture_behavior=cap_mode,
            is_3d_app_focused=True,
            session_state="capturing",
        )
        assert rt_cap["cloaked"] is exp_cloak
        assert rt_cap["draw_graph"] is exp_graph

    # 2. End-to-end CaptureManager -> NativeOverlayClient JSON payload verification
    pid = _create_project("New Empty Project")
    fake_bridge = _FakeBridgeController()
    fake_proc = _FakeOverlayProc()
    desk_fg = Foreground3DState(
        is_3d_app_focused=False,
        active_pid=None,
        active_exe="",
        foreground_pid=55,
        foreground_exe="explorer.exe",
        presents_in_window=0,
    )
    mgr, stream, _procs = _make_test_manager(
        tmp_path,
        fg_state=desk_fg,
        fake_bridge=fake_bridge,
        fake_overlay_proc=fake_proc,
        overlay_enabled=True,
        capture_behavior="auto_cloak",
    )
    try:
        mgr.arm_project_root(pid, "New Empty Project")
        st_desk = _last_overlay_state(fake_proc)
        assert st_desk["visible"] is True
        assert st_desk["header"]["status"] == "QUICK ARM"
        assert st_desk["header"]["title"] == "New Empty Project — Quick Capture"
        assert "graph" not in st_desk
        pill_texts = [p["text"] for p in st_desk["pills"]]
        assert "Project: New Empty Project" in pill_texts
        assert "Focus a 3D app to capture" in pill_texts
        assert "New case per capture" in pill_texts

        # Focus a 3D app -> live graph activates + dynamic title + Target pill
        stream.set_state(
            Foreground3DState(
                is_3d_app_focused=True,
                active_pid=4242,
                active_exe="DS2.exe",
                foreground_pid=4242,
                foreground_exe="DS2.exe",
                presents_in_window=25,
            )
        )
        mgr.sync_overlay_state()
        st_game = _last_overlay_state(fake_proc)
        assert st_game["visible"] is True
        assert st_game["header"]["status"] == "QUICK ARM"
        assert "DS2" in st_game["header"]["title"]
        assert "Quick Capture" in st_game["header"]["title"]
        assert st_game["graph"]["enabled"] is True
        assert "Target: DS2.exe" in [p["text"] for p in st_game["pills"]]

        # Start capturing under auto_cloak -> HUD cloaks
        assert mgr.handle_bridge_hotkey_press() == "started_quick_capture"
        mgr.sync_overlay_state()
        st_cap = _last_overlay_state(fake_proc)
        assert st_cap["visible"] is False
        assert st_cap["header"]["status"] == "CAPTURING"

        # Complete capture -> SAVED grace window shows new #<case_id> + KPIs
        csv_ok = tmp_path / "ds2_cap.csv"
        csv_ok.write_bytes(_make_pm_csv("DS2.exe", num_frames=20))
        fake_bridge.complete(csv_path=csv_ok, frames=20)
        st_saved = _last_overlay_state(fake_proc)
        assert st_saved["visible"] is True
        assert st_saved["header"]["status"] == "SAVED"
        assert st_saved["header"]["title"].startswith("#")
        assert len(st_saved["stats"]) >= 2

        # Expire SAVED grace window -> seamlessly reverts to QUICK ARM
        with mgr._overlay_cache_lock:
            mgr._overlay_saved_active = False
        mgr.sync_overlay_state()
        st_back = _last_overlay_state(fake_proc)
        assert st_back["visible"] is True
        assert st_back["header"]["status"] == "QUICK ARM"
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 6. Outliner Fallback Card Labels for Identical Quick-Captured Cases
# ---------------------------------------------------------------------------


def test_outliner_fallback_card_labels_for_identical_quick_cases() -> None:
    c1 = {
        "id": 101,
        "application_id": 1,
        "app_title": "Death Stranding 2",
        "created_via": "quick_capture",
        "tested_v_sync_condition": None,
        "tested_vrr_condition": None,
        "tech_stack": [],
        "run_summaries": [{"id": 1, "time_str": "14:22", "note": "DLSS Perf test"}],
    }
    c2 = {
        "id": 102,
        "application_id": 1,
        "app_title": "Death Stranding 2",
        "created_via": "quick_capture",
        "tested_v_sync_condition": None,
        "tested_vrr_condition": None,
        "tech_stack": [],
        "run_summaries": [{"id": 2, "time_str": "14:25", "note": ""}],
    }
    plan = compute_sibling_pill_plan([c1, c2])
    p1 = plan["case_pills"][101]
    p2 = plan["case_pills"][102]
    assert len(p1) == 1 and p1[0]["category"] == "quick_fallback" and p1[0]["text"] == "DLSS Perf test"
    assert len(p2) == 1 and p2[0]["category"] == "quick_fallback" and p2[0]["text"] == "Quick · 14:25"
    # Structured fields remain strictly untouched
    assert c1["tested_v_sync_condition"] is None
    assert c2["tested_v_sync_condition"] is None

    # Once differentiated by a structured field (e.g., scene), no fallback tag is shown for that case
    c2_diff = {**c2, "scene_name": "Capital Knot"}
    plan2 = compute_sibling_pill_plan([c1, c2_diff])
    assert any(p["category"] == "scene" and p["text"] == "Capital Knot" for p in plan2["case_pills"][102])
    assert not any(p["category"] == "quick_fallback" for p in plan2["case_pills"][102])


def test_quick_arm_overlay_header_and_pills_helper() -> None:
    t_desk, p_desk = build_quick_arm_overlay_header_and_pills(
        project_name="Lab A",
        is_3d_app_focused=False,
    )
    assert t_desk == "Lab A — Quick Capture"
    assert [p["text"] for p in p_desk] == [
        "Project: Lab A",
        "Focus a 3D app to capture",
        "New case per capture",
    ]

    t_game, p_game = build_quick_arm_overlay_header_and_pills(
        project_name="Lab A",
        focused_exe="hl2.exe",
        focused_display_name="Half-Life 2",
        is_3d_app_focused=True,
    )
    assert t_game == "Half-Life 2 — Quick Capture"
    assert [p["text"] for p in p_game] == [
        "Project: Lab A",
        "Target: hl2.exe",
        "New case per capture",
    ]
