from __future__ import annotations

from pathlib import Path

import pytest

import db
import services
from analysis.environment import compute_environment_confounds
from analysis.sync_heuristics import classify_run_sync_and_cap, classify_sync_and_cap
from capture.display_matcher import match_registered_display
from capture.graphics_api import classify_graphics_api
from parsers.presentmon import parse_presentmon_csv


def _make_pm_csv(
    app_exe: str = "hl2.exe",
    *,
    num_frames: int = 24,
    present_runtime: str = "DXGI",
    sync_interval: int = 1,
    allows_tearing: int = 0,
    dropped_every: int = 0,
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
    t = 1.0
    for i in range(num_frames):
        dropped = 1 if (dropped_every > 0 and i % dropped_every == 0) else 0
        ft = 6.06
        rows.append(
            f"{app_exe},4242,0x1234,{present_runtime},{sync_interval},{allows_tearing},"
            f"Hardware: Independent Flip,Application,{dropped},"
            f"{t:.6f},{ft:.3f},0.150,{ft:.3f},16.050,1.200,0.950,0.950,0.050,0.800,5.200,"
            f"NA,NA,17.200,NA,0.080,0.000,0,0.00,95.0,15.8,48.0,2200,2400,"
            f"18.0,4900,45.0,55.0"
        )
        t += ft / 1000.0
    return ("\n".join(rows) + "\n").encode("utf-8")


@pytest.fixture
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_file = tmp_path / "display_api_heuristics_test.db"
    monkeypatch.setattr(db, "DB_PATH", db_file)
    db.init_db(db_file)
    services.invalidate_summary_cache()
    return db_file


# ---------------------------------------------------------------------------
# 1. Two-Tier Physical Display Matcher (`match_registered_display`)
# ---------------------------------------------------------------------------


def test_match_registered_display_two_tier_capability_and_edid() -> None:
    catalog = [
        {
            "id": 1,
            "model": "LG 27GX790B",
            "max_resolution_w": 2560,
            "max_resolution_h": 1440,
            "max_refresh_rate": 720.0,
        },
        {
            "id": 2,
            "model": "LG 45GX950",
            "max_resolution_w": 5120,
            "max_resolution_h": 2160,
            "max_refresh_rate": 330.0,
        },
    ]

    # Observed 5120x2160 @ 165 Hz even with generic PnP name -> MUST pick LG 45GX950, never LG 27GX790B
    assert (
        match_registered_display(
            catalog,
            obs_width=5120,
            obs_height=2160,
            obs_hz=165.0,
            friendly_device_name="Generic PnP Monitor",
        )
        == 2
    )

    # Observed 2560x1440 @ 165 Hz with EDID friendly name containing "45GX950" -> EDID selects LG 45GX950
    assert (
        match_registered_display(
            catalog,
            obs_width=2560,
            obs_height=1440,
            obs_hz=165.0,
            friendly_device_name="LG ULTRAGEAR 45GX950",
        )
        == 2
    )

    # Observed 7680x2160 @ 240 Hz (no physically capable display in catalog) -> MUST return None
    assert (
        match_registered_display(
            catalog,
            obs_width=7680,
            obs_height=2160,
            obs_hz=240.0,
            friendly_device_name="Samsung Odyssey G9 57",
        )
        is None
    )

    # Fractional refresh tolerance (165.0 Hz vs 164.9 Hz) is allowed, while 400 Hz > 330 Hz excludes LG 45GX950
    assert (
        match_registered_display(
            [{"id": 10, "model": "Panel 165", "max_resolution_w": 2560, "max_resolution_h": 1440, "max_refresh_rate": 164.9}],
            obs_width=2560,
            obs_height=1440,
            obs_hz=165.0,
        )
        == 10
    )
    assert (
        match_registered_display(
            catalog,
            obs_width=2560,
            obs_height=1440,
            obs_hz=480.0,
            friendly_device_name="Generic PnP Monitor",
        )
        == 1
    )

    # Genuinely ambiguous identical displays with no EDID match -> returns None rather than guessing
    ambiguous = [
        {"id": 1, "model": "OLED A", "max_resolution_w": 3840, "max_resolution_h": 2160, "max_refresh_rate": 240.0},
        {"id": 2, "model": "OLED B", "max_resolution_w": 3840, "max_resolution_h": 2160, "max_refresh_rate": 240.0},
    ]
    assert (
        match_registered_display(
            ambiguous,
            obs_width=3840,
            obs_height=2160,
            obs_hz=240.0,
            friendly_device_name="Generic PnP Monitor",
        )
        is None
    )


# ---------------------------------------------------------------------------
# 2. Honest Quick-Capture Defaults, Physical Display Resolution & API Persistence
# ---------------------------------------------------------------------------


def test_finalize_quick_capture_honest_null_vsync_and_physical_display_match(temp_db: Path) -> None:
    pid = services.create_project("Display & API Lab", primary_domain="framerate")
    d_small = services.save_display(
        {
            "model": "LG 27GX790B",
            "display_panel_type": "OLED",
            "max_refresh_rate": 720.0,
            "max_resolution_w": 2560,
            "max_resolution_h": 1440,
            "vrr_type": "G-sync-compatible/Freesync",
        }
    )
    d_ultra = services.save_display(
        {
            "model": "LG 45GX950",
            "display_panel_type": "OLED",
            "max_refresh_rate": 330.0,
            "max_resolution_w": 5120,
            "max_resolution_h": 2160,
            "vrr_type": "G-sync-compatible/Freesync",
        }
    )

    raw_csv = _make_pm_csv("hl2.exe", num_frames=24, present_runtime="DXGI", sync_interval=1, allows_tearing=0)
    res = services.finalize_quick_capture_run(
        project_id=pid,
        exe_name="hl2.exe",
        exe_path=r"C:\Games\HalfLife2\hl2.exe",
        raw_bytes=raw_csv,
        filename="pmbridge_hl2.csv",
        run_environment={
            "gpu_name": "NVIDIA GeForce RTX 5090",
            "gpu_driver_version": "576.02",
            "cpu_name": "AMD Ryzen 7 9800X3D",
            "os_version": "Windows 11 24H2",
            "display_name": "Generic PnP Monitor",
            "display_friendly_name": "Generic PnP Monitor",
            "display_resolution": "5120x2160",
            "display_refresh_hz": 165.0,
            "graphics_api": "DXVK (D3D9 → Vulkan)",
            "capture_source": "presentmon_bridge",
        },
        version_reader=lambda _p: {"ProductName": "Half-Life 2"},
    )
    assert res is not None

    with db.get_connection() as conn:
        tc = conn.execute("SELECT * FROM test_case WHERE id = ?;", (res["case_id"],)).fetchone()
        assert tc["display_id"] == d_ultra
        assert tc["display_id"] != d_small
        assert tc["tested_v_sync_condition"] is None
        assert tc["tested_v_sync_provider"] is None
        assert tc["tested_vrr_condition"] is None
        assert tc["tested_framerate_cap"] is None

        cap_id = conn.execute(
            "SELECT capture_id FROM lnk_run_capture WHERE test_run_id = ?;",
            (res["run_id"],),
        ).fetchone()["capture_id"]
        env_row = conn.execute("SELECT * FROM sat_run_environment WHERE capture_id = ?;", (cap_id,)).fetchone()
        assert env_row["graphics_api"] == "DXVK (D3D9 → Vulkan)"
        ft_row = conn.execute("SELECT * FROM sat_pm_frametime WHERE capture_id = ?;", (cap_id,)).fetchone()
        assert ft_row["sync_interval"] == 1
        assert ft_row["allows_tearing_pct"] == pytest.approx(0.0)
        assert ft_row["dropped_pct"] == pytest.approx(0.0)

    # Incompatible mode (7680x2160) leaves display_id honestly NULL
    res_unmatched = services.finalize_quick_capture_run(
        project_id=pid,
        exe_name="hl2.exe",
        raw_bytes=_make_pm_csv("hl2.exe", num_frames=16, present_runtime="DXGI"),
        filename="pmbridge_hl2_8k.csv",
        run_environment={
            "display_resolution": "7680x2160",
            "display_refresh_hz": 240.0,
            "capture_source": "presentmon_bridge",
        },
    )
    assert res_unmatched is not None
    with db.get_connection() as conn:
        tc2 = conn.execute("SELECT display_id, tested_v_sync_condition FROM test_case WHERE id = ?;", (res_unmatched["case_id"],)).fetchone()
        assert tc2["display_id"] is None
        assert tc2["tested_v_sync_condition"] is None

    # Environment confounds expose dominant_graphics_api cleanly for Workbench System Information
    cf = compute_environment_confounds([{"graphics_api": "DXVK (D3D9 → Vulkan)", "display_resolution": "5120x2160"}])
    assert cf is not None
    assert cf["dominant_graphics_api"] == "DXVK (D3D9 → Vulkan)"


# ---------------------------------------------------------------------------
# 3. Zero-Injection Graphics API & DXVK Detector (`classify_graphics_api`)
# ---------------------------------------------------------------------------


def test_classify_graphics_api_dxvk_and_native_apis() -> None:
    # Local d3d9.dll (DXVK) + vulkan-1.dll + pm_runtime="DXGI" -> "DXVK (D3D9 → Vulkan)"
    res_dxvk9 = classify_graphics_api(
        [
            {"name": "d3d9.dll", "path": r"C:\Games\HL2\bin\d3d9.dll", "product_name": "DXVK", "file_description": "DXVK D3D9"},
            {"name": "vulkan-1.dll", "path": r"C:\Windows\SysWOW64\vulkan-1.dll", "product_name": None, "file_description": None},
            {"name": "dxgi.dll", "path": r"C:\Windows\SysWOW64\dxgi.dll", "product_name": None, "file_description": None},
        ],
        pm_runtime="DXGI",
    )
    assert res_dxvk9["graphics_api"] == "DXVK (D3D9 → Vulkan)"
    assert res_dxvk9["underlying_runtime"] == "Vulkan"
    assert res_dxvk9["translation_layer"] == "DXVK"

    # Local d3d11.dll (DXVK) + vulkan-1.dll -> "DXVK (D3D11 → Vulkan)"
    res_dxvk11 = classify_graphics_api(
        [
            {"name": "d3d11.dll", "path": r"D:\Games\SomeGame\d3d11.dll", "product_name": None, "file_description": "DXVK D3D11"},
            {"name": "vulkan-1.dll", "path": r"C:\Windows\System32\vulkan-1.dll", "product_name": None, "file_description": None},
        ],
        pm_runtime="DXGI",
    )
    assert res_dxvk11["graphics_api"] == "DXVK (D3D11 → Vulkan)"
    assert res_dxvk11["translation_layer"] == "DXVK"

    # System32 d3d12core.dll + d3d11.dll + pm_runtime="DXGI" -> "D3D12"
    res_d3d12 = classify_graphics_api(
        [
            {"name": "d3d12core.dll", "path": r"C:\Windows\System32\d3d12core.dll", "product_name": "Microsoft Windows", "file_description": "Direct3D 12 Core"},
            {"name": "d3d11.dll", "path": r"C:\Windows\System32\d3d11.dll", "product_name": "Microsoft Windows", "file_description": "Direct3D 11"},
        ],
        pm_runtime="DXGI",
    )
    assert res_d3d12["graphics_api"] == "D3D12"
    assert res_d3d12["translation_layer"] is None

    # System32 d3d9.dll only -> "D3D9"
    res_d3d9 = classify_graphics_api(
        [
            {"name": "d3d9.dll", "path": r"C:\Windows\SysWOW64\d3d9.dll", "product_name": "Microsoft Windows", "file_description": "Direct3D 9"},
        ]
    )
    assert res_d3d9["graphics_api"] == "D3D9"
    assert res_d3d9["translation_layer"] is None

    # Native Vulkan + benign wrapper Special K (kept in wrappers without polluting primary graphics_api)
    res_vk = classify_graphics_api(
        [
            {"name": "vulkan-1.dll", "path": r"C:\Windows\System32\vulkan-1.dll", "product_name": None, "file_description": None},
            {"name": "SpecialK64.dll", "path": r"C:\Games\Doom\SpecialK64.dll", "product_name": "Special K", "file_description": "Special K"},
        ],
        pm_runtime="Vulkan",
    )
    assert res_vk["graphics_api"] == "Vulkan"
    assert "Special K" in res_vk["wrappers"]


# ---------------------------------------------------------------------------
# 4. Sync & Cap Heuristic Classifier (`classify_sync_and_cap`)
# ---------------------------------------------------------------------------


def test_classify_sync_and_cap_all_regimes() -> None:
    # 1. Half-Life 2 exact capture numbers -> V-Sync ON (FIFO / Triple Buffer), high confidence
    hl2 = classify_sync_and_cap(
        display_fps_med=165.1,
        display_fps_sd=1.1,
        display_ft_med_ms=6.06,
        present_fps_med=165.1,
        refresh_hz=165.0,
        gpu_busy_pct=15.8,
        until_displayed_ms=16.05,
    )
    assert hl2["regime"] == "vsync_fifo"
    assert hl2["confidence"] == "high"
    assert hl2["label"] == "Likely V-Sync ON @ 165 Hz"
    assert hl2["suggested_vsync"] in ("DOUBLE_BUFFER", "TRIPLE_BUFFER")
    assert any("2.65 frames" in e for e in hl2["evidence"])

    # 2. Mailbox / Fast Sync (display 165 FPS, present 430 FPS, low queue 3.5 ms)
    mb = classify_sync_and_cap(
        display_fps_med=165.0,
        present_fps_med=430.0,
        refresh_hz=165.0,
        until_displayed_ms=3.5,
        is_frame_gen=False,
    )
    assert mb["regime"] == "vsync_mailbox"
    assert mb["label"] == "Likely V-Sync Mailbox @ 165 Hz"
    assert mb["suggested_vsync"] == "MAILBOX"

    # 3. NVIDIA Reflex VRR auto-cap (~157.5 FPS @ 165 Hz)
    reflex = classify_sync_and_cap(
        display_fps_med=157.5,
        display_fps_sd=0.6,
        refresh_hz=165.0,
        gpu_busy_pct=45.0,
        until_displayed_ms=4.2,
    )
    assert reflex["regime"] == "fps_cap"
    assert reflex["label"] is not None and "Reflex/VRR" in reflex["label"]
    assert reflex["suggested_cap_fps"] == 158
    assert reflex["suggested_vsync"] is None

    # 4. GPU-bound below refresh (110 FPS, GPU 97%, refresh 165 Hz) -> uncapped_or_vrr (no false cap/V-Sync)
    gpu_bound = classify_sync_and_cap(
        display_fps_med=110.0,
        display_fps_sd=1.0,
        refresh_hz=165.0,
        gpu_busy_pct=97.0,
        until_displayed_ms=8.5,
    )
    assert gpu_bound["regime"] == "uncapped_or_vrr"
    assert gpu_bound["label"] is None
    assert gpu_bound["suggested_vsync"] is None
    assert gpu_bound["suggested_cap_fps"] is None

    # 5. Below-refresh VRR with low GPU load and variable FPS (CV ~8%) -> uncapped_or_vrr
    vrr_var = classify_sync_and_cap(
        display_fps_med=128.0,
        display_fps_sd=10.2,
        refresh_hz=165.0,
        gpu_busy_pct=55.0,
        until_displayed_ms=5.0,
    )
    assert vrr_var["regime"] == "uncapped_or_vrr"
    assert vrr_var["label"] is None

    # 6. PresentMon parser extracts allows_tearing_pct & dropped_pct cleanly without mutating anything
    parsed = parse_presentmon_csv(
        _make_pm_csv("mb.exe", num_frames=20, sync_interval=0, allows_tearing=1, dropped_every=4),
        filename="mb.csv",
    )
    assert parsed["frametime"]["allows_tearing_pct"] == pytest.approx(100.0)
    assert parsed["frametime"]["dropped_pct"] == pytest.approx(25.0)

    # 7. Run-dict adapter preserves read-only contract (never mutates input dict)
    run_obj = {
        "display_framerate_stats": {"median": 165.1, "stddev": 1.1, "median_ft_ms": 6.06},
        "present_framerate_stats": {"median": 165.1},
        "frame_time": {"avg_ms_until_displayed": 16.05},
        "hw_telemetry": {"avg_gpu_load_pct": 15.8},
        "run_environment": {"display_refresh_hz": 165.0},
    }
    res_run = classify_run_sync_and_cap(run_obj)
    assert res_run["regime"] == "vsync_fifo"
    assert "tested_v_sync_condition" not in run_obj
