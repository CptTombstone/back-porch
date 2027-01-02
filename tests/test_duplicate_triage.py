from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest

from analysis.duplicate_cases import (
    compute_case_experiment_signature,
    compute_cluster_similarity_hint,
    extract_note_cap_hint,
    find_duplicate_case_clusters,
)
import db
import series_store
import services
from ui.duplicate_triage_wizard import build_differentiate_preview
from ui.workbench_helpers import compute_sibling_pill_plan


def _make_pm_csv(
    app_exe: str = "hl2.exe",
    *,
    ft_ms: float = 8.35,
    num_frames: int = 24,
    sync_interval: int = 1,
    until_disp_ms: float = 1.16,
    gpu_power_w: float = 109.0,
    pso_frame_idx: int | None = 5,
    t0: float = 1.0,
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
    t = t0
    for i in range(num_frames):
        pso_cnt = 1 if (pso_frame_idx is not None and i == pso_frame_idx) else 0
        pso_ms = 2.40 if pso_cnt else 0.0
        rows.append(
            f"{app_exe},4242,0x1234,DXGI,{sync_interval},0,"
            f"Hardware: Independent Flip,Application,0,"
            f"{t:.6f},{ft_ms:.3f},0.150,{ft_ms:.3f},{until_disp_ms:.3f},1.200,0.950,1.700,0.050,"
            f"{ft_ms - 0.08:.3f},0.080,NA,NA,14.200,NA,0.050,0.000,{pso_cnt},{pso_ms:.2f},"
            f"{gpu_power_w:.1f},15.0,48.0,2200,2400,18.0,4900,45.0,55.0"
        )
        t += ft_ms / 1000.0
    return ("\n".join(rows) + "\n").encode("utf-8")


@pytest.fixture
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_file = tmp_path / "dup_triage_test.db"
    monkeypatch.setattr(db, "DB_PATH", db_file)
    db.init_db(db_file)
    services.invalidate_summary_cache()
    return db_file


# ---------------------------------------------------------------------------
# 1. Signature Honesty (`compute_case_experiment_signature`)
# ---------------------------------------------------------------------------


def test_signature_ignores_non_structural_fields_and_preserves_three_state_cap() -> None:
    base_a = {
        "id": 185,
        "application_id": 9,
        "app_title": "Half-Life 2",
        "display_id": 1,
        "tested_resolution_w": 5120,
        "tested_resolution_h": 2160,
        "tested_refresh_rate_hz": 165.0,
        "tested_vrr_condition": None,
        "tested_v_sync_condition": None,
        "tested_v_sync_provider": None,
        "tested_framerate_cap": None,
        "tested_framerate_cap_provider": None,
        "system_profile_id": 1,
        "operating_system_id": 2,
        "gpu_driver_version": "621.47",
        "component_profile_ids": {"motherboard": None, "ram": None, "cpu": None, "gpu": None},
        "tech_config_ids": [],
        "setting_overrides_json": "{}",
        "created_via": "quick_capture",
        "updated_at": "2027-01-02T12:36:46+00:00",
        "status": "COMPLETED",
        "is_baseline": 1,
        "run_count": 1,
        "run_summaries": [{"id": 749, "note": "V-Sync run", "time_str": "12:36"}],
    }
    base_b = {
        **base_a,
        "id": 188,
        "tested_refresh_rate_hz": 164.9,  # fractional Hz jitter normalizes identically
        "created_via": "quick_capture",
        "updated_at": "2027-01-02T12:48:11+00:00",
        "status": "IN-PROGRESS",
        "is_baseline": 0,
        "run_count": 3,
        "run_summaries": [{"id": 752, "note": "158 fps engine-cap", "time_str": "12:48"}],
    }
    assert compute_case_experiment_signature(base_a) == compute_case_experiment_signature(base_b)

    # 3-state fps_cap: None (Unspecified) vs 0 (Uncapped) vs 120 (Cap 120) -> 3 distinct signatures
    sig_unspec = compute_case_experiment_signature({**base_a, "tested_framerate_cap": None})
    sig_uncapped = compute_case_experiment_signature({**base_a, "tested_framerate_cap": 0})
    sig_cap120 = compute_case_experiment_signature({**base_a, "tested_framerate_cap": 120})
    assert len({sig_unspec, sig_uncapped, sig_cap120}) == 3

    # V-Sync modes produce distinct signatures
    sig_vs_none = compute_case_experiment_signature({**base_a, "tested_v_sync_condition": None})
    sig_vs_off = compute_case_experiment_signature({**base_a, "tested_v_sync_condition": "OFF"})
    sig_vs_db = compute_case_experiment_signature({**base_a, "tested_v_sync_condition": "DOUBLE_BUFFER"})
    sig_vs_mb = compute_case_experiment_signature({**base_a, "tested_v_sync_condition": "MAILBOX"})
    assert len({sig_vs_none, sig_vs_off, sig_vs_db, sig_vs_mb}) == 4

    # Pipeline stage order and setting override order normalize deterministically
    sig_ord_1 = compute_case_experiment_signature(
        {
            **base_a,
            "tech_config_ids": [45, 12],
            "setting_overrides_json": '{"shadows": "High", "ray_tracing": true}',
        }
    )
    sig_ord_2 = compute_case_experiment_signature(
        {
            **base_a,
            "tech_config_ids": [12, 45],
            "setting_overrides_json": '{"ray_tracing": true, "shadows": "high"}',
        }
    )
    assert sig_ord_1 == sig_ord_2


# ---------------------------------------------------------------------------
# 2. Cluster Detection & Dismissal (`find_duplicate_case_clusters`)
# ---------------------------------------------------------------------------


def test_find_duplicate_case_clusters_rules_and_dismissal() -> None:
    def _qc(cid: int, *, created_via: str | None = "quick_capture", cap: int | None = None) -> dict:
        return {
            "id": cid,
            "application_id": 9,
            "app_title": "Half-Life 2",
            "display_id": 1,
            "tested_resolution_w": 5120,
            "tested_resolution_h": 2160,
            "tested_refresh_rate_hz": 165.0,
            "tested_v_sync_condition": None,
            "tested_framerate_cap": cap,
            "created_via": created_via,
        }

    # 4 identical quick-captured cases (#185, #188, #189, #190) -> 1 cluster of 4
    four = [_qc(190), _qc(185), _qc(189), _qc(188)]
    clusters = find_duplicate_case_clusters(four)
    assert len(clusters) == 1
    assert clusters[0]["case_ids"] == [185, 188, 189, 190]
    assert clusters[0]["app_name"] == "Half-Life 2"
    assert clusters[0]["has_quick_capture"] is True

    # Dismissing that exact cluster_key hides it
    ckey = clusters[0]["cluster_key"]
    assert find_duplicate_case_clusters(four, dismissed_keys={ckey}) == []

    # Capturing a 5th identical case (#191) changes the cluster_key -> automatically re-appears!
    clusters_after_new = find_duplicate_case_clusters(four + [_qc(191)], dismissed_keys={ckey})
    assert len(clusters_after_new) == 1
    assert clusters_after_new[0]["case_ids"] == [185, 188, 189, 190, 191]

    # Two identical manual cases are ignored when require_quick_capture=True
    manual_pair = [_qc(10, created_via=None, cap=0), _qc(11, created_via=None, cap=0)]
    assert find_duplicate_case_clusters(manual_pair, require_quick_capture=True) == []
    assert len(find_duplicate_case_clusters(manual_pair, require_quick_capture=False)) == 1

    # Mixed cluster (1 manual + 1 quick_capture with identical structured fields) IS included
    mixed = [_qc(20, created_via=None, cap=None), _qc(21, created_via="quick_capture", cap=None)]
    mixed_res = find_duplicate_case_clusters(mixed, require_quick_capture=True)
    assert len(mixed_res) == 1
    assert mixed_res[0]["case_ids"] == [20, 21]


# ---------------------------------------------------------------------------
# 3. Similarity Hints & Note Cap Extraction
# ---------------------------------------------------------------------------


def test_similarity_hints_and_note_cap_extraction() -> None:
    # #189 (119.7 FPS) + #190 (119.3 FPS) -> likely_repeat / merge
    h_merge = compute_cluster_similarity_hint(
        [
            {"display_fps": 119.7, "present_fps": 119.7, "detected_regime": "fps_cap", "suggested_cap_fps": 120},
            {"display_fps": 119.3, "present_fps": 119.3, "detected_regime": "fps_cap", "suggested_cap_fps": 119},
        ]
    )
    assert h_merge["kind"] == "likely_repeat"
    assert h_merge["suggested_action"] == "merge"

    # #185 (165.1 V-Sync) + #188 (156.8 cap) + #189 (119.7 cap) -> likely_distinct / differentiate
    h_diff = compute_cluster_similarity_hint(
        [
            {"display_fps": 165.1, "present_fps": 165.1, "detected_regime": "vsync_fifo", "suggested_cap_fps": None},
            {"display_fps": 156.8, "present_fps": 156.8, "detected_regime": "fps_cap", "suggested_cap_fps": 157},
            {"display_fps": 119.7, "present_fps": 119.7, "detected_regime": "fps_cap", "suggested_cap_fps": 120},
        ]
    )
    assert h_diff["kind"] == "likely_distinct"
    assert h_diff["suggested_action"] == "differentiate"

    # Fewer than 2 rows -> insufficient
    h_one = compute_cluster_similarity_hint([{"display_fps": 120.0}])
    assert h_one["kind"] == "insufficient"
    assert h_one["suggested_action"] is None

    # Note cap extraction
    assert extract_note_cap_hint("158 fps engine-cap") == 158
    assert extract_note_cap_hint("120 fps engine-cap") == 120
    assert extract_note_cap_hint("RTSS 240FPS locked") == 240
    assert extract_note_cap_hint("Smooth scene") is None
    assert extract_note_cap_hint(None) is None


# ---------------------------------------------------------------------------
# 4. Atomic Merge, Rollback Safety, Atomic Differentiate & Dismissal Persistence
# ---------------------------------------------------------------------------


def _seed_four_quick_hl2_cases(temp_db: Path) -> tuple[int, dict[str, int]]:
    pid = services.create_project("Stage 2 Triage Lab", primary_domain="framerate")
    services.save_display(
        {
            "model": "LG 45GX950",
            "display_panel_type": "OLED",
            "max_refresh_rate": 330.0,
            "max_resolution_w": 5120,
            "max_resolution_h": 2160,
            "vrr_type": "G-sync-compatible/Freesync",
        }
    )
    env = {
        "gpu_name": "RTX 5090",
        "gpu_driver_version": "621.47",
        "cpu_name": "9800X3D",
        "os_version": "Windows 11 24H2",
        "display_resolution": "5120x2160",
        "display_refresh_hz": 165.0,
        "graphics_api": "DXVK (D3D9 → Vulkan)",
        "capture_source": "presentmon_bridge",
    }
    specs = [
        ("c185", 6.06, 16.40, 160.0, 1.0, None),
        ("c188", 6.38, 1.17, 135.0, 10.0, "158 fps engine-cap"),
        ("c189", 8.35, 1.16, 109.0, 20.0, "120 fps engine-cap"),
        ("c190", 8.38, 1.16, 109.0, 30.0, "repeat 120 fps run"),
    ]
    ids: dict[str, int] = {}
    for key, ft_ms, ud_ms, pwr_w, t0, note in specs:
        res = services.finalize_quick_capture_run(
            project_id=pid,
            exe_name="hl2.exe",
            exe_path=r"C:\Games\HL2\hl2.exe",
            raw_bytes=_make_pm_csv(
                "hl2.exe",
                ft_ms=ft_ms,
                num_frames=24,
                sync_interval=1,
                until_disp_ms=ud_ms,
                gpu_power_w=pwr_w,
                pso_frame_idx=4,
                t0=t0,
            ),
            filename=f"pm_{key}.csv",
            run_environment=env,
            version_reader=lambda _p: {"ProductName": "Half-Life 2"},
        )
        assert res is not None
        ids[key] = int(res["case_id"])
        if note:
            services.update_run_note(int(res["run_id"]), note)
    return pid, ids


def test_merge_cases_atomic_preserves_satellites_renumbers_and_rolls_back_on_error(temp_db: Path) -> None:
    pid, ids = _seed_four_quick_hl2_cases(temp_db)
    c185, c188, c189, c190 = ids["c185"], ids["c188"], ids["c189"], ids["c190"]

    # Set generic "Run 1" titles on c189 and c190 to verify sequential chronological renumbering
    with db.get_connection() as conn:
        conn.execute(
            "UPDATE test_run SET title = 'Run 1', run_timestamp = '2027-01-02T12:50:00+00:00' WHERE test_case_id = ?;",
            (c189,),
        )
        conn.execute(
            "UPDATE test_run SET title = 'Run 1', run_timestamp = '2027-01-02T12:55:00+00:00' WHERE test_case_id = ?;",
            (c190,),
        )
        cap_190 = int(
            conn.execute(
                """
                SELECT lrc.capture_id FROM lnk_run_capture lrc
                JOIN test_run tr ON tr.id = lrc.test_run_id
                WHERE tr.test_case_id = ?;
                """,
                (c190,),
            ).fetchone()["capture_id"]
        )

    # Verify rollback on mid-transaction validation error (nonexistent source ID alongside valid c190)
    with db.get_connection() as conn:
        with pytest.raises(ValueError):
            services.merge_cases_atomic(conn, c189, [c190, 999999])
        # Zero side effects after rollback
        assert conn.execute("SELECT id FROM test_case WHERE id = ?;", (c190,)).fetchone() is not None
        assert conn.execute("SELECT COUNT(*) FROM test_run WHERE test_case_id = ?;", (c190,)).fetchone()[0] == 1

    # Perform real atomic merge: #190 -> #189
    res = services.merge_cases(c189, [c190])
    assert res["target_case_id"] == c189
    assert res["merged_source_ids"] == [c190]
    assert res["total_runs"] == 2
    assert res["moved_run_count"] == 1

    with db.get_connection() as conn:
        # Source case #190 is deleted; #185 and #188 untouched
        assert conn.execute("SELECT id FROM test_case WHERE id = ?;", (c190,)).fetchone() is None
        assert conn.execute("SELECT id FROM test_case WHERE id = ?;", (c185,)).fetchone() is not None
        assert conn.execute("SELECT id FROM test_case WHERE id = ?;", (c188,)).fetchone() is not None

        # Both runs are now on #189 in chronological order, renumbered Run 1 & Run 2, with notes preserved
        moved_runs = conn.execute(
            "SELECT id, title, note, run_timestamp FROM test_run WHERE test_case_id = ? ORDER BY run_timestamp ASC, id ASC;",
            (c189,),
        ).fetchall()
        assert len(moved_runs) == 2
        assert [r["title"] for r in moved_runs] == ["Run 1", "Run 2"]
        assert moved_runs[0]["note"] == "120 fps engine-cap"
        assert moved_runs[1]["note"] == "repeat 120 fps run"

        # Satellite frame series & PSO series from moved capture survive 100% intact
        pm_series = series_store.read_pm_frame_series(conn, cap_190)
        assert pm_series is not None and len(pm_series["ms_between_display_change"]) == 24
        pso_rows = conn.execute(
            "SELECT COUNT(*) FROM sat_pm_pso_series WHERE capture_id = ?;",
            (cap_190,),
        ).fetchone()[0]
        assert pso_rows >= 1


def test_differentiate_cases_atomic_resolves_cluster_preserves_untouched_and_supports_preview(temp_db: Path) -> None:
    pid, ids = _seed_four_quick_hl2_cases(temp_db)
    c185, c188, c189, c190 = ids["c185"], ids["c188"], ids["c189"], ids["c190"]

    cases_before, _ = services.list_test_cases_with_stats(pid)
    clusters_before = find_duplicate_case_clusters(cases_before)
    assert len(clusters_before) == 1
    assert clusters_before[0]["case_ids"] == [c185, c188, c189, c190]

    # Preview partial differentiation: #185 (V-Sync ON), #188 (Cap 158 + V-Sync ON), #189 & #190 (Cap 120 + V-Sync ON)
    # -> #189 and #190 will still collide, proving remaining-cluster continuation works!
    preview_partial = build_differentiate_preview(
        clusters_before[0]["cases"],
        {
            c185: {"tested_v_sync_condition": "DOUBLE_BUFFER"},
            c188: {"tested_v_sync_condition": "DOUBLE_BUFFER", "tested_framerate_cap": 158},
            c189: {"tested_v_sync_condition": "DOUBLE_BUFFER", "tested_framerate_cap": 120},
            c190: {"tested_v_sync_condition": "DOUBLE_BUFFER", "tested_framerate_cap": 120},
        },
        ref_data=services.get_reference_data(),
        dark_mode=True,
    )
    assert preview_partial["fully_resolved"] is False
    assert len(preview_partial["remaining_clusters"]) == 1
    assert preview_partial["remaining_clusters"][0]["case_ids"] == [c189, c190]

    # Now merge #190 into #189 first, then differentiate #185 / #188 / #189
    services.merge_cases(c189, [c190])
    cases_mid, _ = services.list_test_cases_with_stats(pid)
    clusters_mid = find_duplicate_case_clusters(cases_mid)
    assert len(clusters_mid) == 1
    assert clusters_mid[0]["case_ids"] == [c185, c188, c189]

    # Capture original observed fields before differentiate
    with db.get_connection() as conn:
        orig_185 = dict(conn.execute("SELECT * FROM test_case WHERE id = ?;", (c185,)).fetchone())

    # Differentiate #185 (V-Sync ON), #188 (Cap 158, V-Sync ON), #189 (Cap 120, V-Sync ON)
    diff_res = services.differentiate_cases(
        {
            c185: {"v_sync_condition": "ON"},
            c188: {"v_sync_condition": "ON", "fps_cap": 158},
            c189: {"v_sync_condition": "ON", "fps_cap": 120},
        }
    )
    assert sorted(diff_res["updated_case_ids"]) == [c185, c188, c189]

    # Untouched observed fields remain unchanged on #185
    with db.get_connection() as conn:
        after_185 = dict(conn.execute("SELECT * FROM test_case WHERE id = ?;", (c185,)).fetchone())
        assert after_185["display_id"] == orig_185["display_id"]
        assert after_185["tested_resolution_w"] == orig_185["tested_resolution_w"]
        assert after_185["tested_resolution_h"] == orig_185["tested_resolution_h"]
        assert after_185["tested_refresh_rate_hz"] == orig_185["tested_refresh_rate_hz"]
        assert after_185["system_profile_id"] == orig_185["system_profile_id"]
        assert after_185["tested_v_sync_condition"] == "DOUBLE_BUFFER"
        assert after_185["tested_framerate_cap"] is None

    # Duplicate cluster is now 100% resolved and sibling pills distinguish caps cleanly!
    cases_after, _ = services.list_test_cases_with_stats(pid)
    assert find_duplicate_case_clusters(cases_after) == []
    pill_plan = compute_sibling_pill_plan(cases_after, hoisted_dimensions=frozenset())
    assert "Cap 158" in [p["text"] for p in pill_plan["case_pills"][c188]]
    assert "Cap 120" in [p["text"] for p in pill_plan["case_pills"][c189]]
    assert "Uncapped" not in [p["text"] for p in pill_plan["case_pills"][c185]]


def test_persistent_cluster_dismissal_round_trip(temp_db: Path) -> None:
    pid = services.create_project("Dismissal Lab", primary_domain="framerate")
    ckey = "56998c6416d7e10b:185,188"
    assert services.get_dismissed_duplicate_clusters(pid) == set()
    services.dismiss_duplicate_cluster(pid, ckey)
    assert ckey in services.get_dismissed_duplicate_clusters(pid)
    services.restore_duplicate_cluster(pid, ckey)
    assert ckey not in services.get_dismissed_duplicate_clusters(pid)
