from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import analysis.compare as cmp_mod
from analysis.compare import (
    CompareItem,
    compute_compare_bars,
    compute_compare_distribution,
    compute_compare_lines_and_lshape,
    compute_compare_variances,
    compute_compare_waveforms,
    downsample_xy_minmax,
    invalidate_compare_caches,
    list_compare_candidates,
)
import db
import services
from ui.colors import assign_compare_tray_colors
from ui.echart_helpers import (
    build_compare_bars_option,
    build_compare_distribution_option,
    build_compare_lines_option,
    build_compare_lshape_option,
    build_compare_variances_option,
    build_compare_waveform_strip_option,
    build_compare_waveforms_overlaid_option,
    echart_palette,
)


def _step_waveform(t_start_ms: float, *, n: int = 1000, dt_us: float = 100.0) -> list[int]:
    t_ms = np.arange(n, dtype=np.float64) * (dt_us / 1000.0)
    frac = np.clip((t_ms - t_start_ms) / 1.0, 0.0, 1.0)
    return np.round(100.0 + frac * 3000.0).astype(np.int16).tolist()


class TestCompareAnalyticsAndHotPath(unittest.TestCase):
    def _seed_two_projects(self, db_path: Path) -> dict[str, int]:
        db.init_db(db_path)
        now = "2026-12-22T14:00:00+00:00"
        with db.get_connection(db_path) as conn:
            p1 = int(
                conn.execute(
                    "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Project Alpha', ?, ?);",
                    (now, now),
                ).lastrowid
            )
            p2 = int(
                conn.execute(
                    "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Project Beta', ?, ?);",
                    (now, now),
                ).lastrowid
            )
            app_id = int(conn.execute("INSERT INTO application (title) VALUES ('Cyberpunk 2077');").lastrowid)
            disp_id = int(
                conn.execute(
                    """
                    INSERT INTO display (
                        model, display_panel_type, max_refresh_rate,
                        max_resolution_w, max_resolution_h, vrr_type
                    ) VALUES ('OLED 240', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                    """
                ).lastrowid
            )
            c1 = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        project_id, application_id, display_id,
                        tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                    ) VALUES (?, ?, ?, 240, 'OFF', 1, 'COMPLETED');
                    """,
                    (p1, app_id, disp_id),
                ).lastrowid
            )
            c2 = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        project_id, application_id, display_id,
                        tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                    ) VALUES (?, ?, ?, 240, 'OFF', 1, 'COMPLETED');
                    """,
                    (p2, app_id, disp_id),
                ).lastrowid
            )

        with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
            # Case 1 (Project Alpha): 2 runs with BOTH OSLTT waveforms AND PresentMon frames
            # Run 1: constant 10.0 ms OSLTT shots; Run 2: constant 40.0 ms OSLTT shots (tests run-boundary safety!)
            r1 = services.import_osltt_direct(
                c1,
                file_name="c1_r1.csv",
                file_hash="c1-r1-h",
                measurements=[
                    {
                        "shot_number": i,
                        "click_time_ms": 0.1,
                        "processing_latency_ms": 0.0,
                        "display_latency_ms": 9.9,
                        "total_system_input_lag_ms": 10.0,
                        "is_excluded": 0,
                    }
                    for i in range(1, 11)
                ],
                waveforms=[
                    {"shot_index": i, "sample_interval_us": 100.0, "samples": _step_waveform(10.0)}
                    for i in range(1, 11)
                ],
                title="Alpha Run 1",
            )
            r2 = services.import_osltt_direct(
                c1,
                file_name="c1_r2.csv",
                file_hash="c1-r2-h",
                measurements=[
                    {
                        "shot_number": i,
                        "click_time_ms": 0.1,
                        "processing_latency_ms": 0.0,
                        "display_latency_ms": 39.9,
                        "total_system_input_lag_ms": 40.0,
                        "is_excluded": 0,
                    }
                    for i in range(1, 11)
                ],
                waveforms=[
                    {"shot_index": i, "sample_interval_us": 100.0, "samples": _step_waveform(40.0)}
                    for i in range(1, 11)
                ],
                title="Alpha Run 2",
            )

            # Case 2 (Project Beta): 1 historical OSLTT run (no waveforms)
            hist_csv = (
                "Shot Number,Click Time (ms),Processing Latency (ms),Display Latency(ms),Total System Input Lag (ms)\n"
                + "\n".join(f"{i},0.1,0.0,{25.0 + (i % 3) * 0.5:.3f},{25.1 + (i % 3) * 0.5:.3f}" for i in range(1, 11))
                + "\n"
            ).encode("utf-8")
            r3 = services.import_osltt_bytes(c2, hist_csv, "beta_hist-PROCESSED-OSLTT.csv", title="Beta Run 1")

        # Attach PresentMon frames directly to r1 (steady ~8.33 ms = 120 FPS) and r2 (steady ~16.67 ms = 60 FPS)
        with db.get_connection(db_path) as conn:
            for rid, dt_s, tag in ((r1, 1.0 / 120.0, "pm1"), (r2, 1.0 / 60.0, "pm2")):
                cap_id = int(
                    conn.execute(
                        "INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) VALUES ('PRESENTMON', ?, ?, ?);",
                        (f"hash-{tag}", f"{tag}.csv", now),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (rid, cap_id, now),
                )
                dt_ms = dt_s * 1000.0
                conn.execute(
                    """
                    INSERT INTO sat_pm_frametime (
                        capture_id, total_frames, avg_ms_between_presents, p99_ms_between_presents,
                        avg_ms_between_display_change, p99_ms_between_display_change, avg_ms_gpu_busy
                    ) VALUES (?, 200, ?, ?, ?, ?, 4.5);
                    """,
                    (cap_id, dt_ms, dt_ms + 0.5, dt_ms, dt_ms + 0.5),
                )
                # Inject one single 45 ms stutter spike in r1 at frame 100
                t_cur = 10.0
                fidxs: list[int] = []
                ts_list: list[float] = []
                pc_list: list[float] = []
                for f_i in range(200):
                    step = 0.045 if (rid == r1 and f_i == 100) else dt_s
                    t_cur += step
                    fidxs.append(f_i)
                    ts_list.append(t_cur)
                    pc_list.append(15.0 + (f_i % 3) * 0.2)
                db.write_pm_frame_series(
                    conn,
                    cap_id,
                    {
                        "frame_idx": fidxs,
                        "time_in_seconds": ts_list,
                        "pc_latency_ms": pc_list,
                        "until_displayed_ms": [6.0] * 200,
                        "render_present_latency_ms": [4.0] * 200,
                        "is_excluded": [0] * 200,
                    },
                )

        return {"p1": p1, "p2": p2, "c1": c1, "c2": c2, "r1": r1, "r2": r2, "r3": r3}

    def test_spike_preserving_downsampling_and_payload_size(self) -> None:
        n = 250_000
        xs = np.linspace(0.0, 1000.0, n, dtype=np.float64)
        ys = np.full(n, 8.33, dtype=np.float64)
        ys[123_456] = 95.0  # Single stutter spike inside 250k frames

        pts = downsample_xy_minmax(xs, ys, max_points=2000)
        self.assertLessEqual(len(pts), 2000)
        self.assertEqual(max(p[1] for p in pts), 95.0)
        payload_bytes = len(json.dumps(pts).encode("utf-8"))
        self.assertLess(payload_bytes, 80 * 1024, f"Payload exceeded 80 KB: {payload_bytes} bytes")

    def test_picker_hotpath_isolation_and_cross_project_compare(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_cmp_") as td:
            db_path = Path(td) / "cmp.db"
            ids = self._seed_two_projects(db_path)
            services.invalidate_summary_cache()
            invalidate_compare_caches()

            executed_sql: list[str] = []

            def _traced_conn():
                cm = db.get_connection(db_path)

                class _Wrap:
                    def __enter__(self_inner):
                        c = cm.__enter__()
                        c.set_trace_callback(executed_sql.append)
                        return c

                    def __exit__(self_inner, exc_type, exc, tb):
                        return cm.__exit__(exc_type, exc, tb)

                return _Wrap()

            with (
                patch.object(services, "get_connection", side_effect=_traced_conn),
                patch.object(cmp_mod, "get_connection", side_effect=_traced_conn),
            ):
                # 1. Cross-project Library Picker NEVER scans sat_pm_frame_series or sat_osltt_waveform!
                cands_all = list_compare_candidates(project_id=None)
                self.assertEqual(len(cands_all), 2)
                self.assertFalse(
                    any("sat_osltt_waveform" in q.lower() for q in executed_sql),
                    "Picker touched sat_osltt_waveform!",
                )
                self.assertFalse(
                    any("sat_pm_frame_series" in q.lower() or "sat_pm_latency" in q.lower() for q in executed_sql),
                    "Picker touched compressed PM frame series!",
                )
                c1_cand = next(c for c in cands_all if c["id"] == ids["c1"])
                self.assertEqual(c1_cand["run_count"], 2)
                self.assertEqual(c1_cand["pm_frames"], 400)
                self.assertTrue(c1_cand["has_waveforms"])

            with (
                patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)),
                patch.object(cmp_mod, "get_connection", side_effect=lambda: db.get_connection(db_path)),
            ):
                # Mixed tray: Case #1 (aggregate of 2 runs, Project Alpha) + Run #1 (Project Alpha) + Case #2 (Project Beta)
                mixed_items = [
                    CompareItem(kind="case", id=ids["c1"], label="Alpha Case", color="#76B900"),
                    CompareItem(kind="run", id=ids["r1"], label="Alpha Run 1", color="#38BDF8"),
                    CompareItem(kind="case", id=ids["c2"], label="Beta Hist Case", color="#F97316"),
                ]

                # 2. Bar Charts (OSLTT Stock & Centroid + PresentMon Avg FPS)
                bars_stock = compute_compare_bars(mixed_items, "OSLTT", "stock", agg="geomean")
                self.assertEqual(len(bars_stock["bars"]), 3)
                self.assertAlmostEqual(bars_stock["bars"][0]["value"], 20.0, delta=0.1)  # geomean(10, 40) = 20
                self.assertAlmostEqual(bars_stock["bars"][1]["value"], 10.0, delta=0.1)
                self.assertIsNotNone(bars_stock["bars"][2]["value"])

                bars_cent = compute_compare_bars(mixed_items, "OSLTT", "centroid", agg="geomean")
                self.assertIsNotNone(bars_cent["bars"][0]["value"])
                self.assertIsNone(bars_cent["bars"][2]["value"])  # historical run lacks centroid gracefully

                bars_fps = compute_compare_bars(mixed_items[:2], "PRESENTMON", "avg_fps")
                self.assertAlmostEqual(bars_fps["bars"][1]["value"], 120.0, delta=1.5)

                # 3. Run-Boundary-Safe Variances (Invariant #4!)
                # Case 1 has Run 1 at constant 10 ms and Run 2 at constant 40 ms -> 30 ms jump BETWEEN runs, 0 ms WITHIN!
                var_osltt = compute_compare_variances(mixed_items[:1], "OSLTT", "stock", preset="tight")
                self.assertEqual(var_osltt["rows"][0]["buckets_pct"][0], 100.0)
                self.assertEqual(var_osltt["rows"][0]["buckets_pct"][-1], 0.0)

                # PresentMon variance on Run 1 (has 1 spike of 45 ms among 199 frames -> ~99% < 2ms, auto-zoomed!)
                var_pm = compute_compare_variances(mixed_items[:2], "PRESENTMON", "frametime", preset="tight")
                self.assertGreater(var_pm["rows"][1]["buckets_pct"][0], 95.0)
                self.assertGreater(var_pm["auto_x_min_pct"], 80.0)

                # 4. Line Charts & Full-Resolution L-Shape Percentiles
                lines_pm = compute_compare_lines_and_lshape(mixed_items[:2], "PRESENTMON", "frametime")
                r1_s = lines_pm["series"][1]
                self.assertTrue(r1_s["has_data"])
                self.assertGreater(r1_s["summary"]["max"], 40.0)  # preserved the 45 ms spike
                self.assertEqual(len(r1_s["lshape"]), 13)  # P90..P99.9

                # 5. Distribution + Dynamic Refresh-Rate Guides
                dist_pm = compute_compare_distribution(mixed_items[:2], "PRESENTMON", "display_time")
                self.assertTrue(any("120 Hz" in g["label"] for g in dist_pm["guides"]))
                self.assertTrue(any("60 Hz" in g["label"] for g in dist_pm["guides"]))

                # 6. Waveforms Comparison (graceful handling of Beta historical case with no waveforms)
                wf_cmp = compute_compare_waveforms(mixed_items, normalized=True)
                self.assertTrue(wf_cmp["has_any_waveforms"])
                self.assertTrue(wf_cmp["items"][0]["has_waveforms"])
                self.assertEqual(wf_cmp["items"][0]["waveform_count"], 20)
                self.assertEqual(len(wf_cmp["items"][0]["mean_curve"]), 400)
                self.assertEqual(len(wf_cmp["items"][0]["iqr_band"]), 400)
                self.assertFalse(wf_cmp["items"][2]["has_waveforms"])

                # 7. ECharts builders all produce clean valid option dicts with nearest-point tooltips
                pal = echart_palette(True)
                self.assertIn("series", build_compare_bars_option(bars_stock, pal))
                opt_lines = build_compare_lines_option(lines_pm, pal)
                opt_lshape = build_compare_lshape_option(lines_pm, pal)
                opt_dist = build_compare_distribution_option(dist_pm, pal)
                opt_wf = build_compare_waveforms_overlaid_option(wf_cmp, pal)
                self.assertIn("series", build_compare_variances_option(var_pm, pal))
                self.assertIn(
                    "series",
                    build_compare_waveform_strip_option(wf_cmp["items"][0], pal, x_max_ms=80.0, is_bottom=True),
                )
                for opt in (opt_lines, opt_lshape, opt_dist, opt_wf):
                    self.assertIn("series", opt)
                    tip = opt["tooltip"]
                    self.assertIn("__llPickNearestParam", tip.get(":formatter", ""))
                    self.assertIn("__llNearestTooltipPosition", tip.get(":position", ""))
                    self.assertEqual((tip.get("axisPointer") or {}).get("type"), "cross")

    def test_compare_tray_vendor_colors_and_procedural_shifts(self) -> None:
        nv_meta = {"fg_technology": "DLSS-FG", "tech_stack": [{"technology_name": "DLSS-FG", "vendor": "NVIDIA", "generates_frames": 1}]}
        tray = [
            {"case_meta": nv_meta, "custom_color": ""},
            {"case_meta": nv_meta, "custom_color": ""},
            {"case_meta": nv_meta, "custom_color": ""},
            {"case_meta": nv_meta, "custom_color": "#FF00FF"},
        ]
        clrs = assign_compare_tray_colors(tray, dark_mode=True)
        # First 3 share NVIDIA vendor -> procedurally shifted into 3 distinct colors
        self.assertEqual(len(set(clrs[:3])), 3)
        # 4th respects custom override
        self.assertEqual(clrs[3], "#FF00FF")


if __name__ == "__main__":
    unittest.main()
