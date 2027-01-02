from __future__ import annotations

from pathlib import Path

import pytest

import db
import services
from analysis.environment import compute_environment_confounds
from analysis.sync_heuristics import classify_run_sync_and_cap, classify_sync_and_cap
from capture.display_matcher import match_registered_display
from capture.graphics_api import classify_graphics_api
from parsers.presentmon import gate_presentmon_csv_by_start_timestamp, parse_presentmon_csv
from pipeline_analysis import classify_bottleneck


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


# ---------------------------------------------------------------------------
# 5. Idempotent `tested_framerate_cap` 0 (Uncapped) vs NULL (Unspecified) Migration
# ---------------------------------------------------------------------------


def test_fps_cap_zero_migration_is_one_time_and_preserves_quick_capture_nulls(temp_db: Path) -> None:
    pid = services.create_project("Cap Migration Lab", primary_domain="framerate")
    app_id = services.save_application({"title": "Half-Life 2", "executable_name": "hl2.exe"})
    disp_id = services.save_display(
        {
            "model": "LG 45GX950",
            "display_panel_type": "OLED",
            "max_refresh_rate": 330.0,
            "max_resolution_w": 5120,
            "max_resolution_h": 2160,
            "vrr_type": "G-sync-compatible/Freesync",
        }
    )

    with db.get_connection() as conn:
        # Simulate pre-migration DB state: clear one-time marker and insert legacy manual NULL, quick_capture NULL, and explicit cap
        conn.execute("DELETE FROM db_meta WHERE key = 'fps_cap_zero_migration_v1';")
        c_manual = int(
            conn.execute(
                """
                INSERT INTO test_case (
                    project_id, application_id, display_id, tested_refresh_rate_hz,
                    tested_framerate_cap, created_via, status
                ) VALUES (?, ?, ?, 165.0, NULL, NULL, 'PLANNED');
                """,
                (pid, app_id, disp_id),
            ).lastrowid
        )
        c_quick = int(
            conn.execute(
                """
                INSERT INTO test_case (
                    project_id, application_id, display_id, tested_refresh_rate_hz,
                    tested_framerate_cap, created_via, status
                ) VALUES (?, ?, ?, 165.0, NULL, 'quick_capture', 'COMPLETED');
                """,
                (pid, app_id, disp_id),
            ).lastrowid
        )
        c_capped = int(
            conn.execute(
                """
                INSERT INTO test_case (
                    project_id, application_id, display_id, tested_refresh_rate_hz,
                    tested_framerate_cap, created_via, status
                ) VALUES (?, ?, ?, 165.0, 158, NULL, 'PLANNED');
                """,
                (pid, app_id, disp_id),
            ).lastrowid
        )

    assert db.ensure_framerate_cap_zero_schema(temp_db) is True

    with db.get_connection() as conn:
        rows = {
            int(r["id"]): r["tested_framerate_cap"]
            for r in conn.execute("SELECT id, tested_framerate_cap FROM test_case;").fetchall()
        }
        assert rows[c_manual] == 0
        assert rows[c_quick] is None
        assert rows[c_capped] == 158

        # User explicitly edits c_manual back to NULL -> subsequent migrations must NOT overwrite it
        conn.execute("UPDATE test_case SET tested_framerate_cap = NULL WHERE id = ?;", (c_manual,))

    assert db.ensure_framerate_cap_zero_schema(temp_db) is False
    db.migrate_db(temp_db)

    with db.get_connection() as conn:
        val_after = conn.execute(
            "SELECT tested_framerate_cap FROM test_case WHERE id = ?;",
            (c_manual,),
        ).fetchone()["tested_framerate_cap"]
        assert val_after is None


# ---------------------------------------------------------------------------
# 6. Robust Framerate Cap Detection with V-Sync Active & Startup Transients
# ---------------------------------------------------------------------------


def test_robust_cap_detection_with_vsync_active_and_startup_ramp() -> None:
    # #188 scenario: 156.8 FPS engine cap with SyncInterval=1, 6.38 ms avg / 6.74 ms P99, GPU 18.1%, UntilDisplayed 1.17 ms
    ft_188 = [6.38 + ((i % 5) - 2) * 0.04 for i in range(600)]
    res_188 = classify_sync_and_cap(
        display_fps_med=156.8,
        display_fps_sd=7.9,  # inflated SD should not veto robust percentile check
        display_ft_ms=ft_188,
        refresh_hz=165.0,
        gpu_busy_pct=18.1,
        until_displayed_ms=1.17,
        sync_interval_mode=1,
    )
    assert res_188["regime"] == "fps_cap"
    assert res_188["confidence"] in ("high", "medium")
    assert res_188["suggested_cap_fps"] == 157
    assert res_188["suggested_vsync"] == "ON"
    assert res_188["label"] is not None and "V-Sync Active" in res_188["label"]

    # #189 scenario: 60-frame leading 150 FPS ramp (6.67 ms) followed by steady 120 FPS cap (8.35 ms)
    # inflating overall SD to ~5.8 FPS, with SyncInterval=1, UntilDisplayed 1.16 ms, GPU 12.0%
    ramp_frames = [6.67] * 60
    steady_frames = [8.35 + ((i % 5) - 2) * 0.02 for i in range(2400)]
    ft_189 = ramp_frames + steady_frames
    res_189 = classify_sync_and_cap(
        display_fps_med=119.7,
        display_fps_sd=5.8,
        display_ft_ms=ft_189,
        refresh_hz=165.0,
        gpu_busy_pct=12.0,
        until_displayed_ms=1.16,
        sync_interval_mode=1,
    )
    assert res_189["regime"] == "fps_cap"
    assert res_189["confidence"] == "high"
    assert res_189["suggested_cap_fps"] == 120
    assert res_189["suggested_vsync"] == "ON"
    assert res_189["label"] is not None and "120 FPS Cap" in res_189["label"]


# ---------------------------------------------------------------------------
# 7. Limiter-Aware Bottleneck Classification
# ---------------------------------------------------------------------------


def test_limiter_aware_bottleneck_classification_all_scenarios() -> None:
    # 1. #185: GPU 20.7%, CPU Busy 98.5% (DXVK spin-wait), Likely V-Sync ON @ 165 Hz -> V-Sync Limited (NOT CPU-Bound!)
    vsync_heur = {
        "regime": "vsync_fifo",
        "label": "Likely V-Sync ON @ 165 Hz",
        "confidence": "high",
        "evidence": ["165.1 FPS", "Queue 2.71 frames", "SyncInterval=1"],
    }
    bn_185 = classify_bottleneck(
        6.06,
        gpu_busy_ms=1.63,
        cpu_busy_ms=5.97,
        cpu_wait_ms=0.09,
        gpu_busy_pct=20.7,
        refresh_hz=165.0,
        sync_cap_result=vsync_heur,
    )
    assert bn_185.category == "vsync_limited"
    assert bn_185.badge_text == "V-Sync Limited · 165 Hz"
    assert bn_185.severity == "info"

    # 2. #188 & #189: GPU 12-18%, CPU Busy ~99%, Likely ~157 / ~120 FPS Cap -> Cap Limited (NOT CPU-Bound!)
    bn_188 = classify_bottleneck(
        6.38,
        gpu_busy_ms=1.74,
        cpu_busy_ms=6.30,
        cpu_wait_ms=0.08,
        gpu_busy_pct=18.1,
        display_fps_med=156.8,
        refresh_hz=165.0,
        sync_cap_result={"regime": "fps_cap", "confidence": "high", "evidence": ["156.8 FPS", "SyncInterval=1"]},
    )
    assert bn_188.category == "cap_limited"
    assert bn_188.badge_text == "Cap Limited · ~157 FPS"

    bn_189 = classify_bottleneck(
        8.35,
        gpu_busy_ms=1.71,
        cpu_busy_ms=8.27,
        cpu_wait_ms=0.08,
        gpu_busy_pct=12.0,
        display_fps_med=119.7,
        refresh_hz=165.0,
        sync_cap_result={"regime": "fps_cap", "confidence": "high", "evidence": ["119.7 FPS", "SyncInterval=1"]},
    )
    assert bn_189.category == "cap_limited"
    assert bn_189.badge_text == "Cap Limited · ~120 FPS"

    # 3. Unrecognized limiter: GPU 25%, CPU Busy 15%, CPU Wait 85% -> Wait / Limiter-Bound
    bn_wait = classify_bottleneck(
        10.0,
        gpu_busy_pct=25.0,
        cpu_busy_pct=15.0,
        cpu_wait_pct=85.0,
    )
    assert bn_wait.category == "wait_limited"
    assert bn_wait.label == "Wait / Limiter-Bound"
    assert bn_wait.badge_text == "Wait / Limiter-Bound · 85%"
    assert bn_wait.severity == "slate"

    # 4. Genuine GPU saturation (GPU 96%) ALWAYS wins even with 165 Hz V-Sync & 158 FPS cap configured
    bn_gpu = classify_bottleneck(
        6.33,
        gpu_busy_ms=6.08,
        cpu_busy_ms=3.2,
        gpu_busy_pct=96.0,
        explicit_fps_cap=158,
        explicit_vsync_mode="TRIPLE_BUFFER",
        refresh_hz=165.0,
        sync_cap_result={"regime": "fps_cap", "confidence": "high", "evidence": []},
    )
    assert bn_gpu.category == "gpu_bound"
    assert bn_gpu.label == "GPU-Bound"
    assert bn_gpu.severity == "positive"

    # 5. Genuine CPU-limited run (GPU 62%, CPU Busy 92%, CPU Wait 8%, uncapped) -> CPU-Bound
    bn_cpu = classify_bottleneck(
        10.0,
        gpu_busy_ms=6.2,
        cpu_busy_ms=9.2,
        cpu_wait_ms=0.8,
        gpu_busy_pct=62.0,
        refresh_hz=165.0,
        sync_cap_result={"regime": "uncapped_or_vrr", "confidence": "low", "evidence": []},
    )
    assert bn_cpu.category == "cpu_bound"
    assert bn_cpu.label == "CPU-Bound"
    assert bn_cpu.severity == "warning"


# ---------------------------------------------------------------------------
# 8. Capture-Start QPC Timestamp Gate & Re-Zeroing
# ---------------------------------------------------------------------------


def test_gate_presentmon_csv_drops_pre_trigger_frames_and_rezeros_time() -> None:
    header = (
        "Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,AllowsTearing,"
        "PresentMode,FrameType,Dropped,TimeInSeconds,MsBetweenPresents,MsBetweenDisplayChange,"
        "MsUntilDisplayed,MsGpuBusy,MsCpuBusy,MsCpuWait"
    )
    capture_start_qpc = 133111.100000
    rows = [header]
    # 60 pre-trigger frames at 150 FPS (6.667 ms) BEFORE capture_start_qpc
    t = capture_start_qpc - 60 * 0.006667
    for _ in range(60):
        rows.append(
            f"hl2.exe,4242,0x100,DXGI,1,0,Hardware: Independent Flip,Application,0,"
            f"{t:.6f},6.667,6.667,1.200,1.700,6.500,0.080"
        )
        t += 0.006667
    # 120 post-trigger frames at 120 FPS (8.333 ms) AT/AFTER capture_start_qpc
    t = capture_start_qpc + 0.002000
    for _ in range(120):
        rows.append(
            f"hl2.exe,4242,0x100,DXGI,1,0,Hardware: Independent Flip,Application,0,"
            f"{t:.6f},8.333,8.333,1.160,1.710,8.250,0.080"
        )
        t += 0.008333

    raw_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    gated_bytes, info = gate_presentmon_csv_by_start_timestamp(raw_bytes, capture_start_qpc, rezero_time=True)

    assert info["gated"] is True
    assert info["dropped_pre_start"] == 60
    assert info["kept"] == 120
    assert info["rezeroed"] is True

    parsed = parse_presentmon_csv(gated_bytes, "gated_hl2.csv")
    assert parsed["frametime"]["total_frames"] == 120
    assert parsed["frametime"]["avg_ms_between_display_change"] == pytest.approx(8.333, abs=0.01)
    # First surviving frame's TimeInSeconds is cleanly re-zeroed to 0.0 s
    first_ts = parsed["latency_samples"][0]["time_in_seconds"]
    assert first_ts == pytest.approx(0.0, abs=1e-6)

    # Legacy/synthetic CSV outside QPC clock domain is NOT dropped, while TimeInSeconds still re-zeros cleanly
    legacy_csv = _make_pm_csv("hl2.exe", num_frames=16)
    out_legacy, info_legacy = gate_presentmon_csv_by_start_timestamp(legacy_csv, 134200.0, rezero_time=True)
    assert info_legacy["gated"] is False
    assert info_legacy["dropped_pre_start"] == 0
    assert info_legacy["kept"] == 16
    assert info_legacy["rezeroed"] is True
    parsed_legacy = parse_presentmon_csv(out_legacy, "legacy.csv")
    assert parsed_legacy["latency_samples"][0]["time_in_seconds"] == pytest.approx(0.0, abs=1e-6)

    # All frames pre-trigger within clock domain -> kept == 0 (caller writes nothing to SQLite)
    pre_only = ("\n".join(rows[:61]) + "\n").encode("utf-8")
    _out_empty, info_empty = gate_presentmon_csv_by_start_timestamp(pre_only, capture_start_qpc, rezero_time=True)
    assert info_empty["gated"] is True
    assert info_empty["dropped_pre_start"] == 60
    assert info_empty["kept"] == 0
