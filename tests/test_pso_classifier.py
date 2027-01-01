from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from analysis.pso import (
    classify_capture_pso_series,
    classify_legacy_pso_summary,
    classify_live_pso_window,
    compute_hitch_threshold_ms,
    detect_frametime_spikes,
    format_live_pso_banner_text,
    format_saved_pso_badge,
    is_non_churn_pso_stall_work,
)
from capture.overlay_client import (
    build_overlay_state_payload,
    build_pso_warning_banner,
)
from capture.overlay_live import LiveFrametimeRingBuffer, compute_target_y_max
import db
from parsers.presentmon import parse_presentmon_csv
import services
from stats import analyze_run_shots
from ui.echart_helpers import build_run_frametime_option, echart_palette
from ui.workbench_helpers import (
    WARNING_REGISTRY_BY_CODE,
    count_project_active_warnings,
)


def _build_pm_csv(
    rows: list[dict[str, object]],
    *,
    include_pso_cols: bool = True,
) -> bytes:
    headers = [
        "Application",
        "ProcessID",
        "SwapChainAddress",
        "PresentRuntime",
        "SyncInterval",
        "AllowsTearing",
        "PresentMode",
        "FrameType",
        "Dropped",
        "TimeInSeconds",
        "MsBetweenPresents",
        "MsInPresentAPI",
        "MsBetweenDisplayChange",
        "MsUntilDisplayed",
        "MsRenderPresentLatency",
        "MsGpuLatency",
        "MsGpuBusy",
        "MsGpuWait",
        "MsCpuBusy",
        "MsCpuWait",
        "MsPcLatency",
    ]
    if include_pso_cols:
        headers.extend(["PsoCompileCount", "MsPsoCompileTime"])
    lines = [",".join(headers)]
    for i, r in enumerate(rows):
        vals = [
            "Game.exe",
            "1234",
            "0x1000",
            "DXGI",
            "0",
            "1",
            "Hardware Composed: Independent Flip",
            "Application",
            "0",
            f"{float(r.get('t', 10.0 + i * 0.0061)):.4f}",
            f"{float(r.get('pres', 6.1)):.3f}",
            "0.2",
            f"{float(r.get('disp', 6.1)):.3f}",
            "5.0",
            "2.0",
            "3.0",
            "4.0",
            "0.1",
            "3.0",
            "0.1",
            f"{float(r.get('pc', 14.0)):.2f}",
        ]
        if include_pso_cols:
            vals.append(str(int(r.get("pso_cnt", 0))))
            vals.append(f"{float(r.get('pso_ms', 0.0)):.3f}")
        lines.append(",".join(vals))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _seed_project_and_case(db_path: Path) -> tuple[int, int]:
    db.init_db(db_path)
    now = "2026-12-31T12:00:00+00:00"
    with db.get_connection(db_path) as conn:
        pid = int(
            conn.execute(
                "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('PSO Proj', ?, ?);",
                (now, now),
            ).lastrowid
        )
        app_id = int(
            conn.execute("INSERT INTO application (title, executable_name) VALUES ('DS2', 'DS2.exe');").lastrowid
        )
        disp_id = int(
            conn.execute(
                "INSERT INTO display (model, display_panel_type, max_refresh_rate, "
                "max_resolution_w, max_resolution_h, vrr_type) "
                "VALUES ('OLED', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');"
            ).lastrowid
        )
        tc_id = int(
            conn.execute(
                "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, "
                "tested_v_sync_condition, tested_vrr_condition, input_stimulus, tech_stack_key, status) "
                "VALUES (?, ?, ?, 240, 'OFF', 1, 'CLICK', '', 'IN-PROGRESS');",
                (pid, app_id, disp_id),
            ).lastrowid
        )
    return pid, tc_id


class TestThreeTierPsoClassifier:
    def test_micro_churn_suppressed_death_stranding_2_scenario(self) -> None:
        # 3,185 PSO events totaling 649.4 ms (~0.20 ms/event) across 6.0 s (240 buckets)
        # with steady 6.1 ms frametimes -> Tier 0 ("none"), silent.
        n_buckets = 240
        base_cnt = 3185 // n_buckets
        rem_cnt = 3185 % n_buckets
        ms_per_event = 649.4 / 3185.0
        buckets = []
        for i in range(n_buckets):
            c = base_cnt + (1 if i < rem_cnt else 0)
            buckets.append(
                {
                    "display_max": 6.2,
                    "present_max": 6.1,
                    "pso_count": c,
                    "pso_ms": c * ms_per_event,
                }
            )
        res = classify_live_pso_window(
            buckets,
            display_med_ms=6.1,
            present_med_ms=6.1,
            window_duration_s=6.0,
        )
        assert res["severity"] == "none"
        assert res["stall_count"] == 0
        assert res["warmup_count"] == 0
        assert res["raw_pso_count"] == 3185
        assert res["raw_pso_ms"] == pytest.approx(649.4, abs=0.1)
        assert format_live_pso_banner_text(res) == ""
        assert build_pso_warning_banner(pso_result=res, live=True) is None

    def test_async_background_warmup_triggers_blue_info_tier(self) -> None:
        # 60 real async shaders averaging 4.5 ms each (270.0 ms total) across 6.0 s
        # while Display & Present frametimes stay flat around 6.1 ms -> Tier 1 ("warmup").
        buckets = [
            {"display_max": 6.2, "present_max": 6.1, "pso_count": 0, "pso_ms": 0.0}
            for _ in range(240)
        ]
        for idx in range(60):
            buckets[idx * 4]["pso_count"] = 1
            buckets[idx * 4]["pso_ms"] = 4.5

        res = classify_live_pso_window(
            buckets,
            display_med_ms=6.1,
            present_med_ms=6.1,
            window_duration_s=6.0,
        )
        assert res["severity"] == "warmup"
        assert res["warmup_count"] == 60
        assert res["warmup_ms"] == pytest.approx(270.0, abs=0.01)
        assert res["stall_count"] == 0

        banner = build_pso_warning_banner(pso_result=res, live=True)
        assert banner is not None
        assert banner["severity"] == "warmup"
        assert banner["icon"] == "i"
        assert "PSO WARMUP" in banner["text"]
        assert "60 shaders" in banner["text"]

    def test_frame_correlated_pso_stall_live_and_saved(self) -> None:
        # Single frame with Display FT = 42.0 ms (against 6.1 ms median) coinciding with 8.5 ms compile
        n = 200
        disp = [6.1] * n
        pres = [6.1] * n
        disp[120] = 42.0
        pso_events = [{"frame_idx": 120, "time_s": 10.732, "pso_count": 2, "pso_ms": 8.5}]

        res = classify_capture_pso_series(disp, pres, pso_events, time_origin_s=10.0)
        assert res["severity"] == "stall"
        assert res["stall_count"] == 1
        assert res["worst_stall_ft_ms"] == pytest.approx(42.0, abs=0.01)
        assert res["stall_frame_indices"] == [120]
        assert len(res["stall_details"]) == 1
        assert res["stall_details"][0]["frame_idx"] == 120

        badge = format_saved_pso_badge(res)
        assert badge is not None
        assert badge["severity"] == "stall"
        assert "1 PSO stall" in badge["label"]
        assert "42.0 ms" in badge["label"]

    def test_one_frame_display_offset_correlates_stall(self) -> None:
        # PSO compile on frame_idx=100 causes Display FT spike on frame_idx=101
        n = 200
        disp = [6.1] * n
        pres = [6.1] * n
        disp[101] = 35.4
        pso_events = [{"frame_idx": 100, "time_s": 10.610, "pso_count": 1, "pso_ms": 7.2}]

        res = classify_capture_pso_series(disp, pres, pso_events, time_origin_s=10.0)
        assert res["severity"] == "stall"
        assert res["stall_count"] == 1
        assert res["worst_stall_ft_ms"] == pytest.approx(35.4, abs=0.01)
        assert res["stall_frame_indices"] == [100]

    def test_frame_gen_present_stall_caught_when_display_stays_smooth(self) -> None:
        # Display FT stays < 2x median (6.1 -> 9.0 ms), while Present FT spikes > 2x present_med (12.2 -> 32.0 ms)
        n = 200
        disp = [6.1] * n
        pres = [12.2] * n
        disp[80] = 9.0
        pres[80] = 32.0
        pso_events = [{"frame_idx": 80, "time_s": 10.500, "pso_count": 2, "pso_ms": 9.0}]

        res = classify_capture_pso_series(disp, pres, pso_events, time_origin_s=10.0)
        assert res["severity"] == "stall"
        assert res["stall_count"] == 1
        assert res["worst_stall_ft_ms"] == pytest.approx(32.0, abs=0.01)
        assert res["stall_details"][0]["channel"] == "present"

    def test_hardware_fps_adaptability_60fps_vs_165fps(self) -> None:
        # At 60 FPS (16.7 ms median, 16.7 ms P95): hitch threshold = max(33.4, 25.05, 26.7) = 33.4 ms
        # A 4.0 ms compile with an 18.0 ms frame is NOT a stall at 60 FPS
        disp_60 = [16.7] * 120
        pres_60 = [16.7] * 120
        disp_60[50] = 18.0
        pres_60[50] = 18.0
        res_60 = classify_capture_pso_series(
            disp_60,
            pres_60,
            [{"frame_idx": 50, "time_s": 0.83, "pso_count": 1, "pso_ms": 4.0}],
        )
        assert res_60["severity"] != "stall"
        assert res_60["stall_count"] == 0

        # At 165 FPS (6.1 ms median, 6.1 ms P95): hitch threshold = max(12.2, 9.15, 16.1) = 16.1 ms
        # A 4.0 ms compile with an 18.0 ms frame IS a stall at 165 FPS
        disp_165 = [6.1] * 120
        pres_165 = [6.1] * 120
        disp_165[50] = 18.0
        pres_165[50] = 18.0
        res_165 = classify_capture_pso_series(
            disp_165,
            pres_165,
            [{"frame_idx": 50, "time_s": 0.30, "pso_count": 1, "pso_ms": 4.0}],
        )
        assert res_165["severity"] == "stall"
        assert res_165["stall_count"] == 1
        assert res_165["worst_stall_ft_ms"] == pytest.approx(18.0, abs=0.01)

    def test_tightened_non_churn_gate_rejects_cache_hits_and_catches_heavy_bursts(self) -> None:
        disp = [6.1] * 120
        pres = [6.1] * 120
        disp[40] = 48.0

        # Cache-hit churn (0.24 ms/event x 20 = 4.8 ms, or even 0.40 ms/event x 50 = 20 ms) -> rejected!
        res_churn = classify_capture_pso_series(
            disp,
            pres,
            [{"frame_idx": 40, "time_s": 0.25, "pso_count": 50, "pso_ms": 20.0}],
        )
        assert res_churn["severity"] == "none"
        assert res_churn["stall_count"] == 0

        # Heavy synchronous burst of moderate shaders (0.60 ms/event x 25 = 15.0 ms >= max(8.0, 0.25*(48-6.1)=10.48)) -> caught!
        res_burst = classify_capture_pso_series(
            disp,
            pres,
            [{"frame_idx": 40, "time_s": 0.25, "pso_count": 25, "pso_ms": 15.0}],
        )
        assert res_burst["severity"] == "stall"
        assert res_burst["stall_count"] == 1

    def test_ds2_dlss_fg_x3_smooth_sawtooth_zero_spikes_zero_stalls_zero_clip(self, tmp_path: Path) -> None:
        # Synthetic FG X3 sawtooth:
        # Display: 2 generated ~6.5 ms frames + 1 base ~14.5 ms frame (med ~6.7, P95 ~14.5, occasional 24.1 ms)
        # Present: 2 fast ~6.0 ms frames + 1 base ~21.5 ms frame (med ~6.2, P95 ~21.5, occasional 28.8 ms)
        # Paired with 0.24 ms/event background PSO churn including 18 events (4.32 ms) on a 22 ms base frame.
        n = 300
        disp: list[float] = []
        pres: list[float] = []
        pso_events: list[dict[str, object]] = []
        for i in range(n):
            if i % 3 == 2:
                d_v = 24.1 if i == 152 else 14.5
                p_v = 28.8 if i == 152 else 21.5
            else:
                d_v = 6.7
                p_v = 6.2
            disp.append(d_v)
            pres.append(p_v)
            if i % 3 == 2:
                cnt = 18 if i == 152 else 8
                pso_events.append({"frame_idx": i, "time_s": 10.0 + i * 0.009, "pso_count": cnt, "pso_ms": cnt * 0.24})

        # 1. P95-anchored Display FT spike detector -> 0 spikes!
        sp = detect_frametime_spikes(disp)
        assert sp["med_ms"] == pytest.approx(6.7, abs=0.1)
        assert sp["p95_ms"] == pytest.approx(14.5, abs=0.1)
        assert sp["threshold_ms"] == pytest.approx(24.5, abs=0.1)
        assert sp["spike_count"] == 0

        # 2. Saved capture PSO classifier -> severity == "none", stall_count == 0
        cap_res = classify_capture_pso_series(disp, pres, pso_events, time_origin_s=10.0)
        assert cap_res["severity"] == "none"
        assert cap_res["stall_count"] == 0

        # 3. Live graph target ceiling & live ring buffer -> ~29.0 ms ceiling, ZERO clipping, ZERO stalls
        y_max = compute_target_y_max(6.7, 6.2, display_p95_ms=14.5, present_p95_ms=21.5)
        assert y_max == pytest.approx(29.025, abs=0.05)

        buf = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240)
        t_cur = 100.0
        for i in range(n):
            ev_cnt = 18 if i == 152 else (8 if i % 3 == 2 else 0)
            ev_ms = ev_cnt * 0.24
            buf.push_frame(
                pid=4242,
                exe_name="DS2.exe",
                ts_s=t_cur,
                present_ms=pres[i],
                display_ms=disp[i],
                present_mode="Hardware Composed: Independent Flip",
                pso_compile_count=ev_cnt,
                pso_compile_ms=ev_ms,
            )
            t_cur += disp[i] / 1000.0

        summ = buf.summary(now_s=t_cur)
        graph = buf.snapshot_graph_payload(now_s=t_cur)
        assert summ["pso_severity"] == "none"
        assert summ["pso_stall_count"] == 0
        assert graph["y_max_ms"] >= 28.9
        assert graph["clipped_peak_ms"] is None
        assert graph["clipped_peak_is_pso"] is False
        assert graph["pso_stall_buckets"] == []

        # 4. Saved DB capture in Workbench services.list_test_runs -> NOT flagged as Spikes or PSO stall!
        db_path = tmp_path / "ds2_mfg.db"
        _pid, tc_id = _seed_project_and_case(db_path)
        csv_rows = [
            {
                "t": 10.0 + i * 0.009,
                "pres": pres[i],
                "disp": disp[i],
                "pc": 25.0 + (12.0 if i == 152 else 0.0),
                "pso_cnt": 18 if i == 152 else (8 if i % 3 == 2 else 0),
                "pso_ms": (18 if i == 152 else (8 if i % 3 == 2 else 0)) * 0.24,
            }
            for i in range(n)
        ]
        with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
            rid = services.import_presentmon_bytes(tc_id, _build_pm_csv(csv_rows, include_pso_cols=True), filename="ds2_mfg.csv")
            bundle = services.list_test_runs(tc_id)
        r0 = next(r for r in bundle["runs"] if int(r["id"]) == rid)
        assert r0["frametime_spikes"]["spike_count"] == 0
        assert r0["pattern"]["code"] != "spikes"
        assert r0["pso_analysis"]["severity"] == "none"
        assert r0["pso_analysis"]["stall_count"] == 0

    def test_ds2_native_startup_hitch_flagged_while_churn_ignored(self) -> None:
        # Steady 15.1 ms med / 18.5 ms P95 with one 51.6 ms spike + real 12.0 ms (4.0 ms/event) PSO compile,
        # plus ongoing 0.22 ms/event churn across other frames.
        n = 200
        disp = [18.5 if (i % 18 == 0) else 15.1 for i in range(n)]
        pres = list(disp)
        disp[10] = 51.6
        pres[10] = 51.6
        pso_events = [{"frame_idx": 10, "time_s": 10.15, "pso_count": 3, "pso_ms": 12.0}]
        for i in range(20, n, 5):
            pso_events.append({"frame_idx": i, "time_s": 10.0 + i * 0.015, "pso_count": 10, "pso_ms": 2.2})

        sp = detect_frametime_spikes(disp)
        assert sp["spike_count"] == 1
        assert sp["spike_indices"] == [10]
        assert sp["max_spike_ms"] == pytest.approx(51.6, abs=0.01)

        res = classify_capture_pso_series(disp, pres, pso_events, time_origin_s=10.0)
        assert res["severity"] == "stall"
        assert res["stall_count"] == 1
        assert res["worst_stall_ft_ms"] == pytest.approx(51.6, abs=0.01)
        assert res["stall_frame_indices"] == [10]

    def test_hl2_native_locked_165fps_centering_and_pso_vs_non_pso_clip_badges(self) -> None:
        # 1. Exact 50% vertical centering preserved when P95 ≈ median (6.1 ms med, 6.3 ms P95 -> 12.2 ms ceiling)
        assert compute_target_y_max(6.1, 6.1, display_p95_ms=6.3, present_p95_ms=6.3) == pytest.approx(12.2, abs=1e-6)

        # 2. Single 64.1 ms hitch WITHOUT PSO -> clipped_peak_ms == 64.1, clipped_peak_is_pso == False
        buf_no_pso = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240)
        t = 100.0
        for i in range(100):
            ft = 64.1 if i == 60 else (6.3 if i % 16 == 0 else 6.1)
            buf_no_pso.push_frame(pid=101, exe_name="hl2.exe", ts_s=t, present_ms=ft, display_ms=ft)
            t += ft / 1000.0
        g_no = buf_no_pso.snapshot_graph_payload(now_s=t)
        assert g_no["y_max_ms"] == pytest.approx(12.2, abs=0.15)
        assert g_no["clipped_peak_ms"] == pytest.approx(64.1, abs=0.01)
        assert g_no["clipped_peak_is_pso"] is False
        assert g_no["pso_stall_buckets"] == []

        # 3. Single 64.1 ms hitch WITH 6.0 ms (3.0 ms/event) PSO compile -> clipped_peak_is_pso == True
        buf_pso = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240)
        t = 100.0
        for i in range(100):
            ft = 64.1 if i == 60 else (6.3 if i % 16 == 0 else 6.1)
            p_cnt = 2 if i == 60 else 0
            p_ms = 6.0 if i == 60 else 0.0
            buf_pso.push_frame(
                pid=101,
                exe_name="hl2.exe",
                ts_s=t,
                present_ms=ft,
                display_ms=ft,
                pso_compile_count=p_cnt,
                pso_compile_ms=p_ms,
            )
            t += ft / 1000.0
        g_yes = buf_pso.snapshot_graph_payload(now_s=t)
        assert g_yes["y_max_ms"] == pytest.approx(12.2, abs=0.15)
        assert g_yes["clipped_peak_ms"] == pytest.approx(64.1, abs=0.01)
        assert g_yes["clipped_peak_is_pso"] is True
        assert len(g_yes["pso_stall_buckets"]) >= 1
        # Confirm at least one marked PSO stall bucket actually holds the 64.1 ms clipped peak
        assert any(g_yes["d_max"][idx] == pytest.approx(64.1, abs=0.05) for idx in g_yes["pso_stall_buckets"])

    def test_legacy_capture_fallback_micro_churn_vs_real_compiles(self) -> None:
        # 21,711 count / 4,000 ms (0.18 ms avg) -> demoted to "none"
        churn = classify_legacy_pso_summary(21711, 4000.0, capture_duration_s=30.0)
        assert churn["severity"] == "none"
        assert churn["is_legacy_summary"] is True

        # 144 count / 800 ms (5.55 ms avg) -> conservative "warmup" with is_legacy_summary=True
        real = classify_legacy_pso_summary(144, 800.0, capture_duration_s=30.0)
        assert real["severity"] == "warmup"
        assert real["is_legacy_summary"] is True
        assert real["stall_frame_indices"] == []
        badge = format_saved_pso_badge(real)
        assert badge is not None
        assert badge["severity"] == "warmup"
        assert "Legacy summary" in badge["tooltip"]

        # Clean 0 / None -> "none"
        assert classify_legacy_pso_summary(0, 0.0)["severity"] == "none"
        assert classify_legacy_pso_summary(None, None)["severity"] == "none"


class TestSparsePsoSatelliteAndIngestion:
    def test_sparse_round_trip_zero_vs_null_and_cascade_delete(self, tmp_path: Path) -> None:
        db_path = tmp_path / "pso_sat.db"
        pid, tc_id = _seed_project_and_case(db_path)

        # 1. Capture with sparse PSO stall + micro-churn -> stores ONLY non-zero rows in sat_pm_pso_series
        rows_stall = [{"t": 10.0 + i * 0.0061, "pres": 6.1, "disp": 6.1} for i in range(100)]
        rows_stall[45]["disp"] = 39.5
        rows_stall[45]["pso_cnt"] = 3
        rows_stall[45]["pso_ms"] = 11.2
        rows_stall[70]["pso_cnt"] = 1
        rows_stall[70]["pso_ms"] = 0.25  # smooth frame micro-churn

        # 2. Clean PresentMon capture WITH PSO columns (all zeros) -> 0 rows in sat_pm_pso_series, scalar == 0
        rows_clean = [{"t": 20.0 + i * 0.0061, "pres": 6.1, "disp": 6.1} for i in range(50)]

        # 3. Legacy/DX9 CSV WITHOUT PSO columns -> 0 rows in sat_pm_pso_series, scalar is None
        rows_legacy = [{"t": 30.0 + i * 0.0061, "pres": 6.1, "disp": 6.1} for i in range(50)]

        with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
            rid_stall = services.import_presentmon_bytes(
                tc_id, _build_pm_csv(rows_stall, include_pso_cols=True), filename="stall.csv"
            )
            rid_clean = services.import_presentmon_bytes(
                tc_id, _build_pm_csv(rows_clean, include_pso_cols=True), filename="clean.csv"
            )
            rid_legacy = services.import_presentmon_bytes(
                tc_id, _build_pm_csv(rows_legacy, include_pso_cols=False), filename="legacy.csv"
            )

        with db.get_connection(db_path) as conn:
            # Verify exact 0 vs NULL provenance on sat_pm_frametime
            ft_by_file = {
                r["file_name"]: (r["capture_id"], r["pso_compile_count"], r["total_pso_compile_ms"])
                for r in conn.execute(
                    """
                    SELECT hc.id AS capture_id, hc.file_name, s.pso_compile_count, s.total_pso_compile_ms
                    FROM hub_capture hc
                    JOIN sat_pm_frametime s ON s.capture_id = hc.id;
                    """
                ).fetchall()
            }
            cap_stall, cnt_stall, ms_stall = ft_by_file["stall.csv"]
            cap_clean, cnt_clean, ms_clean = ft_by_file["clean.csv"]
            cap_legacy, cnt_legacy, ms_legacy = ft_by_file["legacy.csv"]

            assert cnt_stall == 4
            assert ms_stall == pytest.approx(11.45, abs=0.01)
            assert cnt_clean == 0
            assert ms_clean == pytest.approx(0.0, abs=1e-6)
            assert cnt_legacy is None
            assert ms_legacy is None

            # Only the capture with non-zero PSO events has a sat_pm_pso_series row!
            assert db.load_pm_pso_series(conn, cap_clean) is None
            assert db.load_pm_pso_series(conn, cap_legacy) is None
            loaded = db.load_pm_pso_series(conn, cap_stall)
            assert loaded is not None
            assert len(loaded) == 2
            assert loaded[0]["frame_idx"] == 45
            assert loaded[0]["pso_count"] == 3
            assert loaded[0]["pso_ms"] == pytest.approx(11.2, abs=1e-4)
            assert loaded[1]["frame_idx"] == 70
            assert loaded[1]["pso_count"] == 1

            # Verify precomputed summary_json readable without decoding BLOB
            summaries = db.read_pm_pso_summaries(conn, [cap_stall, cap_clean])
            assert cap_stall in summaries
            assert cap_clean not in summaries
            assert summaries[cap_stall]["severity"] == "stall"
            assert summaries[cap_stall]["stall_count"] == 1

        # Verify services.list_test_runs correlates exact stall markers & Workbench chart renders them
        with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
            bundle = services.list_test_runs(tc_id)
            cases, _ = services.list_test_cases_with_stats(pid)

        runs_by_id = {int(r["id"]): r for r in bundle["runs"]}
        pso_stall_run = runs_by_id[rid_stall]["pso_analysis"]
        assert pso_stall_run is not None
        assert pso_stall_run["severity"] == "stall"
        assert pso_stall_run["stall_frame_indices"] == [45]
        assert runs_by_id[rid_clean]["pso_analysis"] is None
        assert runs_by_id[rid_legacy]["pso_analysis"] is None

        # Verify WARNING_REGISTRY & count_project_active_warnings count stall (and NOT clean/legacy)
        assert "pso_stalls" in WARNING_REGISTRY_BY_CODE
        w_counts = count_project_active_warnings(cases)
        assert w_counts["pso_stalls"] == 1

        # Verify Frametime chart adds PSO Stalls scatter & markLine cleanly
        pal = echart_palette(dark=True)
        opt = build_run_frametime_option(
            runs_by_id[rid_stall]["framerate_samples"],
            runs_by_id[rid_stall]["framerate_stats"],
            pal,
            frametime_array=runs_by_id[rid_stall]["frametime_array"],
            frametime_elapsed_s=runs_by_id[rid_stall]["frametime_elapsed_s"],
            pso_stall_markers=pso_stall_run["stall_details"],
        )
        pso_series = [s for s in opt["series"] if s.get("name") == "PSO Stalls"]
        assert len(pso_series) == 1
        assert len(pso_series[0]["data"]) == 1
        assert "Frame #45" in pso_series[0]["data"][0]["psoDetail"]

        # Verify cascade deletion removes sat_pm_pso_series cleanly
        with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
            services.delete_test_run(rid_stall)
        with db.get_connection(db_path) as conn:
            assert db.load_pm_pso_series(conn, cap_stall) is None

    def test_overlay_state_payload_includes_3tier_pso_fields(self) -> None:
        buf = LiveFrametimeRingBuffer(window_s=6.0, bucket_count=240)
        for i in range(60):
            buf.push_frame(
                pid=99,
                exe_name="Game.exe",
                ts_s=100.0 + i * 0.05,
                present_ms=6.1,
                display_ms=6.1,
                pso_compile_count=1,
                pso_compile_ms=4.5,
            )
        summ = buf.summary(now_s=103.0)
        assert summ["pso_severity"] == "warmup"
        banner = build_pso_warning_banner(pso_result=summ, live=True)
        payload = build_overlay_state_payload(
            status="LIVE",
            visible=True,
            warning=banner,
            pso_live=summ,
        )
        assert payload["pso_severity"] == "warmup"
        assert "PSO WARMUP" in payload["pso_banner_text"]
        assert payload["warning"]["severity"] == "warmup"
        assert payload["warning"]["icon"] == "i"
