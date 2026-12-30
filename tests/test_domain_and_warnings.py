from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import db
from db import (
    get_connection,
    get_suppressed_warnings,
    init_db,
    reset_suppressed_warnings,
    set_warning_suppressed,
)
from db_merge import merge_database
from identity import save_local_author
import services
from ui.echart_helpers import build_group_bars_option, build_group_range_option
from ui.theme import get_chart_palette
from ui.workbench_helpers import (
    WARNING_REGISTRY,
    WARNING_REGISTRY_BY_CODE,
    WARNING_TIERS,
    count_project_active_warnings,
    extract_case_group_metric,
    filter_warnings_for_view,
    format_outliner_case_kpi,
    format_outliner_run_kpi,
    map_confound_kind_to_warning_code,
    resolve_group_view_metric_spec,
)


class TestDomainKpiFormatting(unittest.TestCase):
    def _rich_case(self) -> dict:
        return {
            "id": 145,
            "name": "Case 145",
            "avg_fps": 157.8,
            "p1_low_fps": 110.5,
            "avg_ft_ms": 6.34,
            "p99_ft_ms": 8.99,
            "avg_gpu_power_w": 336.0,
            "fps_per_watt": 0.47,
            "stats": {
                "geomean": 45.52,
                "median": 45.10,
                "stddev": 7.8,
                "min": 35.0,
                "max": 60.0,
                "p5": 37.0,
                "p95": 58.0,
            },
            "telemetry_stats": {
                "effective_fps": {"mean": 157.8, "median": 158.0, "min": 140.0, "max": 170.0, "p5": 145.0, "p95": 168.0, "stddev": 4.2},
                "fps_per_watt": {"mean": 0.47, "median": 0.47, "min": 0.44, "max": 0.50, "p5": 0.45, "p95": 0.49, "stddev": 0.02},
                "gpu_power_w": {"mean": 336.0},
            },
            "run_summaries": [
                {"id": 1, "avg_ft_ms": 6.30, "avg_fps": 158.7, "geomean": 44.8, "fps_per_watt": 0.475},
                {"id": 2, "avg_ft_ms": 6.38, "avg_fps": 156.7, "geomean": 46.2, "fps_per_watt": 0.465},
            ],
        }

    def test_format_outliner_case_kpi_all_four_domains(self) -> None:
        case = self._rich_case()

        fr = format_outliner_case_kpi(case, "framerate")
        self.assertEqual(fr["domain_used"], "framerate")
        self.assertFalse(fr["is_fallback"])
        self.assertEqual(fr["primary"], "157.8 FPS")
        self.assertEqual(fr["secondary"], "1%L 110.5")
        self.assertIn("Framerate:", fr["tooltip"])
        self.assertIn("Latency:", fr["tooltip"])

        ft = format_outliner_case_kpi(case, "frametime")
        self.assertEqual(ft["domain_used"], "frametime")
        self.assertFalse(ft["is_fallback"])
        self.assertEqual(ft["primary"], "6.34 ms")
        self.assertEqual(ft["secondary"], "P99 8.99 ms")

        lat = format_outliner_case_kpi(case, "latency")
        self.assertEqual(lat["domain_used"], "latency")
        self.assertFalse(lat["is_fallback"])
        self.assertEqual(lat["primary"], "45.52 ms ±7.8")
        self.assertEqual(lat["secondary"], "158 FPS")

        eff = format_outliner_case_kpi(case, "efficiency")
        self.assertEqual(eff["domain_used"], "efficiency")
        self.assertFalse(eff["is_fallback"])
        self.assertEqual(eff["primary"], "0.47 FPS/W")
        self.assertEqual(eff["secondary"], "336W · 158 FPS")

    def test_format_outliner_case_kpi_fallbacks_and_planned(self) -> None:
        # Efficiency project without power sensors -> falls back cleanly to framerate
        no_power_case = {
            "avg_fps": 144.2,
            "p1_low_fps": 102.3,
            "avg_ft_ms": 6.93,
            "p99_ft_ms": 9.78,
            "stats": {"geomean": 19.4, "stddev": 1.2},
        }
        fb_eff = format_outliner_case_kpi(no_power_case, "efficiency")
        self.assertEqual(fb_eff["domain_used"], "framerate")
        self.assertTrue(fb_eff["is_fallback"])
        self.assertEqual(fb_eff["primary"], "144.2 FPS")
        self.assertEqual(fb_eff["secondary"], "1%L 102.3")
        self.assertIn("Fallback", fb_eff["tooltip"])

        # Latency project with PresentMon frametime-only capture (no latency) -> falls back cleanly to framerate
        pm_only_case = {"avg_ft_ms": 8.0, "p99_ft_ms": 10.0}
        fb_lat = format_outliner_case_kpi(pm_only_case, "latency")
        self.assertEqual(fb_lat["domain_used"], "framerate")
        self.assertTrue(fb_lat["is_fallback"])
        self.assertEqual(fb_lat["primary"], "125.0 FPS")
        self.assertEqual(fb_lat["secondary"], "1%L 100.0")

        # Framerate project with OSLTT-only run (no FPS/frametime) -> falls back to latency
        osltt_only = {"stats": {"geomean": 22.45, "stddev": 1.4}}
        fb_fr = format_outliner_case_kpi(osltt_only, "framerate")
        self.assertEqual(fb_fr["domain_used"], "latency")
        self.assertTrue(fb_fr["is_fallback"])
        self.assertEqual(fb_fr["primary"], "22.45 ms ±1.4")

        # Planned 0-run case with no metrics -> empty strings, not NaN or 0
        empty = format_outliner_case_kpi({}, "framerate")
        self.assertEqual(empty["primary"], "")
        self.assertEqual(empty["secondary"], "")
        self.assertFalse(empty["is_fallback"])

    def test_format_outliner_run_kpi_all_domains_and_fallbacks(self) -> None:
        run = {
            "avg_fps": 157.8,
            "p1_low_fps": 112.0,
            "avg_ft_ms": 6.34,
            "p99_ft_ms": 8.93,
            "geomean": 13.7,
            "avg_gpu_power_w": 335.0,
            "fps_per_watt": 0.47,
        }
        self.assertEqual(format_outliner_run_kpi(run, "framerate")["primary"], "157.8 FPS")
        self.assertEqual(format_outliner_run_kpi(run, "frametime")["primary"], "6.34 ms")
        self.assertEqual(format_outliner_run_kpi(run, "latency")["primary"], "13.7 ms")
        self.assertEqual(format_outliner_run_kpi(run, "efficiency")["primary"], "0.47 FPS/W")

        # Tooltip exposes all available domains
        tip = format_outliner_run_kpi(run, "framerate")["tooltip"]
        self.assertIn("Framerate:", tip)
        self.assertIn("Frametime:", tip)
        self.assertIn("Latency:", tip)
        self.assertIn("Efficiency:", tip)

        # Missing power falls back to framerate for efficiency project
        run_no_pwr = {"avg_fps": 120.0, "avg_ft_ms": 8.33, "geomean": 15.2}
        fb = format_outliner_run_kpi(run_no_pwr, "efficiency")
        self.assertTrue(fb["is_fallback"])
        self.assertEqual(fb["domain_used"], "framerate")
        self.assertEqual(fb["primary"], "120.0 FPS")

        # Empty run renders em-dash
        self.assertEqual(format_outliner_run_kpi({}, "latency")["primary"], "—")

    def test_resolve_group_view_metric_spec_and_echart_options(self) -> None:
        fr_spec = resolve_group_view_metric_spec("framerate")
        self.assertTrue(fr_spec["higher_is_better"])
        self.assertTrue(fr_spec["positive_delta_is_good"])
        self.assertEqual(fr_spec["direction_cue"], "higher is better")
        self.assertEqual(fr_spec["primary_col"], "Avg FPS")
        self.assertEqual(fr_spec["secondary_col"], "1% Low")
        self.assertEqual(fr_spec["unit"], "FPS")

        ft_spec = resolve_group_view_metric_spec("frametime")
        self.assertFalse(ft_spec["higher_is_better"])
        self.assertFalse(ft_spec["positive_delta_is_good"])
        self.assertEqual(ft_spec["direction_cue"], "lower is better")
        self.assertEqual(ft_spec["primary_col"], "Avg ms")
        self.assertEqual(ft_spec["secondary_col"], "P99")
        self.assertEqual(ft_spec["unit"], "ms")

        lat_spec = resolve_group_view_metric_spec("latency")
        self.assertFalse(lat_spec["higher_is_better"])
        self.assertFalse(lat_spec["positive_delta_is_good"])
        self.assertEqual(lat_spec["direction_cue"], "lower is better")
        self.assertEqual(lat_spec["primary_col"], "Geomean")
        self.assertEqual(lat_spec["secondary_col"], "SD")
        self.assertEqual(lat_spec["unit"], "ms")

        eff_spec = resolve_group_view_metric_spec("efficiency")
        self.assertTrue(eff_spec["higher_is_better"])
        self.assertTrue(eff_spec["positive_delta_is_good"])
        self.assertEqual(eff_spec["direction_cue"], "higher is better")
        self.assertEqual(eff_spec["primary_col"], "FPS/W")
        self.assertEqual(eff_spec["secondary_col"], "Avg W")
        self.assertEqual(eff_spec["unit"], "FPS/W")

        # Verify extract_case_group_metric + ECharts option builders handle non-latency domains cleanly
        case = self._rich_case()
        fr_m = extract_case_group_metric(case, "framerate")
        self.assertAlmostEqual(fr_m["value"], 157.8, places=1)
        self.assertEqual(fr_m["secondary_text"], "110.5")

        pal = get_chart_palette(dark=True)
        bars_opt = build_group_bars_option(
            [case],
            ["Case 145"],
            pal,
            ["#38bdf8"],
            metric_spec=fr_spec,
            values_by_case={case["id"]: fr_m},
        )
        self.assertEqual(bars_opt["xAxis"]["name"], fr_spec["axis_label"])
        self.assertEqual(bars_opt["series"][0]["data"][0]["value"], 157.8)

        range_opt = build_group_range_option(
            [case],
            ["Case 145"],
            pal,
            ["#38bdf8"],
            metric_spec=fr_spec,
            values_by_case={case["id"]: fr_m},
        )
        self.assertEqual(range_opt["xAxis"]["name"], fr_spec["axis_label"])
        self.assertTrue(len(range_opt["series"]) >= 2)


class TestWarningRegistryAndFilter(unittest.TestCase):
    def test_registry_tiers_and_expected_codes(self) -> None:
        tier_keys = {t["key"] for t in WARNING_TIERS}
        self.assertEqual(tier_keys, {"protocol_confounds", "data_integrity"})
        expected = {
            "same_session",
            "mixed_locations",
            "sc_confounds",
            "env_confounds",
            "bimodal",
            "metric_outlier",
            "hw_mismatch",
            "misplaced_run",
            "sensor_anomalies",
        }
        self.assertTrue(expected.issubset(set(WARNING_REGISTRY_BY_CODE.keys())))
        for entry in WARNING_REGISTRY:
            self.assertIn(entry["tier"], tier_keys)
            self.assertTrue(entry["label"])

    def test_filter_warnings_for_view_pure_and_non_mutating(self) -> None:
        original = [
            {"code": "same_session", "message": "8 runs same launch"},
            {"code": "mixed_locations", "message": "Mixed Locations (2)"},
            {"code": "same_session", "message": "shared PID"},
            {"code": "sensor_anomalies", "message": "3 hard anomalies"},
        ]
        snapshot = [dict(w) for w in original]

        res = filter_warnings_for_view(original, {"same_session"})
        self.assertEqual([w["code"] for w in res["visible"]], ["mixed_locations", "sensor_anomalies"])
        self.assertEqual([w["code"] for w in res["hidden"]], ["same_session", "same_session"])
        self.assertEqual(res["hidden_counts_by_code"], {"same_session": 2})
        # Inputs must never be mutated
        self.assertEqual(original, snapshot)

        # Empty suppression keeps everything visible
        res_all = filter_warnings_for_view(original, set())
        self.assertEqual(len(res_all["visible"]), 4)
        self.assertEqual(res_all["hidden"], [])
        self.assertEqual(res_all["hidden_counts_by_code"], {})

    def test_map_confound_kind_and_active_counts(self) -> None:
        self.assertEqual(map_confound_kind_to_warning_code("same_case_duplicate"), "same_session")
        self.assertEqual(map_confound_kind_to_warning_code("location_mismatch", "star citizen"), "mixed_locations")
        self.assertEqual(map_confound_kind_to_warning_code("mixed_shards", "star citizen"), "sc_confounds")
        self.assertEqual(map_confound_kind_to_warning_code("mixed_gpu_drivers", "environment"), "env_confounds")

        cases = [
            {
                "id": 1,
                "session_warning": {"same_case_duplicate_run_count": 3},
                "sc_telemetry_summary": {"warnings": [{"kind": "location_mismatch"}, {"kind": "mixed_shards"}]},
                "env_confounds": {"has_warnings": True, "warnings": [{"kind": "mixed_gpu_drivers"}]},
                "pattern": {"code": "bimodal"},
                "run_summaries": [
                    {"id": 10, "outlier_count": 2, "misplaced": {"severity": "misplaced_likely"}},
                    {"id": 11, "outlier_count": 0, "misplaced": {"severity": "metric_outlier"}},
                ],
            }
        ]
        counts = count_project_active_warnings(cases, armed_tuning_verification={"status": "mismatch"})
        self.assertEqual(counts["same_session"], 3)
        self.assertEqual(counts["mixed_locations"], 1)
        self.assertEqual(counts["sc_confounds"], 1)
        self.assertEqual(counts["env_confounds"], 1)
        self.assertEqual(counts["bimodal"], 1)
        self.assertEqual(counts["sensor_anomalies"], 1)
        self.assertEqual(counts["misplaced_run"], 1)
        self.assertEqual(counts["metric_outlier"], 1)
        self.assertEqual(counts["hw_mismatch"], 1)


class TestWarningSuppressionPersistenceAndMerge(unittest.TestCase):
    def _seed_two_projects(self, db_path: Path) -> tuple[int, int]:
        init_db(db_path)
        now = "2026-12-30T10:00:00+00:00"
        with get_connection(db_path) as conn:
            p1 = int(
                conn.execute(
                    "INSERT INTO project (name, primary_domain, ts_created, ts_last_modified) VALUES (?, ?, ?, ?);",
                    ("Project 9", "framerate", now, now),
                ).lastrowid
            )
            p2 = int(
                conn.execute(
                    "INSERT INTO project (name, primary_domain, ts_created, ts_last_modified) VALUES (?, ?, ?, ?);",
                    ("Project 10", "latency", now, now),
                ).lastrowid
            )
            conn.commit()
        return p1, p2

    def test_author_and_project_isolation_plus_unmute_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "bp.db"
            p9, p10 = self._seed_two_projects(db_path)

            with get_connection(db_path) as conn:
                # Initially empty
                self.assertEqual(get_suppressed_warnings(conn, p9, "author-a"), set())
                self.assertEqual(get_suppressed_warnings(conn, p9, "author-b"), set())

                # Author A suppresses same_session + bimodal on Project 9
                set_warning_suppressed(
                    conn, p9, "author-a", "same_session", True, updated_at="2026-12-30T10:05:00+00:00"
                )
                set_warning_suppressed(
                    conn, p9, "author-a", "bimodal", True, updated_at="2026-12-30T10:05:01+00:00"
                )
                conn.commit()

                # Visible strictly to (p9, author-a)
                self.assertEqual(get_suppressed_warnings(conn, p9, "author-a"), {"same_session", "bimodal"})
                # Author B on Project 9 still sees everything
                self.assertEqual(get_suppressed_warnings(conn, p9, "author-b"), set())
                # Author A on Project 10 still sees everything
                self.assertEqual(get_suppressed_warnings(conn, p10, "author-a"), set())

                # Unmute single code -> persists suppressed=0 with newer updated_at
                set_warning_suppressed(
                    conn, p9, "author-a", "same_session", False, updated_at="2026-12-30T10:06:00+00:00"
                )
                conn.commit()
                self.assertEqual(get_suppressed_warnings(conn, p9, "author-a"), {"bimodal"})
                row = conn.execute(
                    """
                    SELECT suppressed, updated_at FROM project_author_warning_prefs
                    WHERE project_id = ? AND author_id = ? AND warning_code = ?;
                    """,
                    (p9, "author-a", "same_session"),
                ).fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(int(row["suppressed"]), 0)
                self.assertEqual(row["updated_at"], "2026-12-30T10:06:00+00:00")

                # Reset all for (p9, author-a)
                reset_suppressed_warnings(conn, p9, "author-a", updated_at="2026-12-30T10:07:00+00:00")
                conn.commit()
                self.assertEqual(get_suppressed_warnings(conn, p9, "author-a"), set())
                bimodal_row = conn.execute(
                    """
                    SELECT suppressed, updated_at FROM project_author_warning_prefs
                    WHERE project_id = ? AND author_id = ? AND warning_code = 'bimodal';
                    """,
                    (p9, "author-a"),
                ).fetchone()
                self.assertEqual(int(bimodal_row["suppressed"]), 0)
                self.assertEqual(bimodal_row["updated_at"], "2026-12-30T10:07:00+00:00")

    def test_backend_always_computes_warnings_when_suppressed_and_returns_domain_kpis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "bp_invariant.db"
            init_db(db_path)
            now = "2026-12-30T11:00:00+00:00"

            with get_connection(db_path) as conn:
                pid = int(
                    conn.execute(
                        "INSERT INTO project (name, primary_domain, ts_created, ts_last_modified) VALUES (?, ?, ?, ?);",
                        ("Invariant Test", "framerate", now, now),
                    ).lastrowid
                )
                app_id = int(
                    conn.execute(
                        "INSERT INTO application (title, executable_name) VALUES ('Cyberpunk 2077', 'Cyberpunk2077.exe');"
                    ).lastrowid
                )
                os_id = int(
                    conn.execute(
                        "INSERT INTO operating_system (type, version) VALUES ('Windows', '11');"
                    ).lastrowid
                )
                sys_id = int(
                    conn.execute(
                        "INSERT INTO system_profile (cpu, gpu) VALUES ('9800X3D', 'RTX 5090');"
                    ).lastrowid
                )
                disp_id = int(
                    conn.execute(
                        """
                        INSERT INTO display (
                            model, display_panel_type, max_refresh_rate,
                            max_resolution_w, max_resolution_h, vrr_type
                        ) VALUES ('OLED', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                        """
                    ).lastrowid
                )
                tc_id = int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            uid, project_id, application_id, operating_system_id, system_profile_id,
                            display_id, tested_refresh_rate_hz, tested_v_sync_condition,
                            tested_vrr_condition, status
                        ) VALUES ('uid-tc-inv', ?, ?, ?, ?, ?, 240, 'OFF', 1, 'IN-PROGRESS');
                        """,
                        (pid, app_id, os_id, sys_id, disp_id),
                    ).lastrowid
                )
                # Two PresentMon runs sharing the same game_session_key (triggers same_session warning)
                for idx, (avg_ft, p99_ft, pwr_w, lat_ms) in enumerate(
                    ((6.25, 8.0, 320.0, 15.0), (6.40, 8.5, 340.0, 16.0)), start=1
                ):
                    rid = int(
                        conn.execute(
                            """
                            INSERT INTO test_run (
                                uid, test_case_id, title, run_timestamp, game_exe,
                                game_pid, game_session_key
                            ) VALUES (?, ?, ?, ?, 'Cyberpunk2077.exe', 4242, 'pid:4242:boot1');
                            """,
                            (f"uid-run-inv-{idx}", tc_id, f"Run {idx}", f"2026-12-30T11:0{idx}:00+00:00"),
                        ).lastrowid
                    )
                    cap_pm = int(
                        conn.execute(
                            """
                            INSERT INTO hub_capture (uid, source_system, file_hash, file_name, captured_at)
                            VALUES (?, 'PRESENTMON', ?, ?, ?);
                            """,
                            (f"uid-cap-inv-{idx}", f"hash-inv-{idx}", f"pm_run_{idx}.csv", now),
                        ).lastrowid
                    )
                    conn.execute(
                        "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                        (rid, cap_pm, now),
                    )
                    conn.execute(
                        """
                        INSERT INTO sat_pm_frametime (
                            capture_id, app_exe, avg_ms_between_presents, p99_ms_between_presents,
                            avg_ms_between_display_change, p99_ms_between_display_change
                        ) VALUES (?, 'Cyberpunk2077.exe', ?, ?, ?, ?);
                        """,
                        (cap_pm, avg_ft, p99_ft, avg_ft, p99_ft),
                    )
                    db.write_pm_frame_series(
                        conn,
                        cap_pm,
                        {
                            "frame_idx": [1, 2, 3, 4, 5],
                            "time_in_seconds": [0.01, 0.02, 0.03, 0.04, 0.05],
                            "pc_latency_ms": [lat_ms] * 5,
                            "is_excluded": [0] * 5,
                        },
                    )
                    conn.execute(
                        """
                        INSERT INTO sat_pm_hw_telemetry (capture_id, avg_gpu_power_w)
                        VALUES (?, ?);
                        """,
                        (cap_pm, pwr_w),
                    )
                # Suppress same_session for the active author
                local_aid = db.get_db_local_author_id(conn)
                set_warning_suppressed(conn, pid, local_aid, "same_session", True)
                conn.commit()

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
                cases, _ = services.list_test_cases_with_stats(pid)
                self.assertEqual(len(cases), 1)
                c = cases[0]
                # Hard backend invariant: session_warning MUST still be computed even though suppressed
                self.assertIsNotNone(c.get("session_warning"))
                self.assertGreaterEqual(int(c["session_warning"].get("same_case_duplicate_run_count") or 0), 2)
                # Enriched domain KPIs must be populated on both case and per-run summaries
                self.assertIsNotNone(c.get("avg_fps"))
                self.assertIsNotNone(c.get("p1_low_fps"))
                self.assertIsNotNone(c.get("avg_ft_ms"))
                self.assertIsNotNone(c.get("p99_ft_ms"))
                self.assertIsNotNone(c.get("fps_per_watt"))
                self.assertEqual(len(c["run_summaries"]), 2)
                for rs in c["run_summaries"]:
                    self.assertIsNotNone(rs.get("avg_fps"))
                    self.assertIsNotNone(rs.get("avg_ft_ms"))
                    self.assertIsNotNone(rs.get("fps_per_watt"))

    def test_db_merge_preserves_author_isolation_and_lww(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_a = root / "author_a.db"
            db_b = root / "author_b.db"
            settings_a = root / "settings_a.json"
            settings_b = root / "settings_b.json"

            aid_a = "01950000-0000-7000-8000-00000000000a"
            aid_b = "01950000-0000-7000-8000-00000000000b"
            proj_uuid = "01950000-0000-7000-8000-000000000999"
            now = "2026-12-30T10:00:00+00:00"

            save_local_author("Alice", author_id=aid_a, settings_path=settings_a)
            init_db(db_a, settings_path=settings_a)
            save_local_author("Bob", author_id=aid_b, settings_path=settings_b)
            init_db(db_b, settings_path=settings_b)

            # Seed the same logical project (matching uid) in both DBs
            with get_connection(db_a) as ca:
                pa_id = int(
                    ca.execute(
                        "INSERT INTO project (uid, name, primary_domain, ts_created, ts_last_modified) VALUES (?, ?, ?, ?, ?);",
                        (proj_uuid, "Shared Bench", "framerate", now, now),
                    ).lastrowid
                )
                set_warning_suppressed(ca, pa_id, aid_a, "same_session", True, updated_at="2026-12-30T10:05:00+00:00")
                ca.commit()

            with get_connection(db_b) as cb:
                pb_id = int(
                    cb.execute(
                        "INSERT INTO project (uid, name, primary_domain, ts_created, ts_last_modified) VALUES (?, ?, ?, ?, ?);",
                        (proj_uuid, "Shared Bench", "framerate", now, now),
                    ).lastrowid
                )
                # Bob mutes bimodal on his copy
                set_warning_suppressed(cb, pb_id, aid_b, "bimodal", True, updated_at="2026-12-30T10:06:00+00:00")
                # Bob also has a STALE record for Alice (earlier timestamp) trying to unmute same_session -> must NOT win
                set_warning_suppressed(cb, pb_id, aid_a, "same_session", False, updated_at="2026-12-30T10:01:00+00:00")
                cb.commit()

            # Merge Bob's DB into Alice's DB
            merge_database(db_a, db_b)

            with get_connection(db_a) as ca:
                # Alice keeps same_session muted (T=10:05 > T=10:01) and does NOT inherit Bob's bimodal mute
                self.assertEqual(get_suppressed_warnings(ca, pa_id, aid_a), {"same_session"})
                # Bob's bimodal mute is stored under Bob's author_id only
                self.assertEqual(get_suppressed_warnings(ca, pa_id, aid_b), {"bimodal"})

            # Now simulate Alice unmuting same_session at a NEWER timestamp on db_b and re-merging
            with get_connection(db_b) as cb:
                set_warning_suppressed(cb, pb_id, aid_a, "same_session", False, updated_at="2026-12-30T10:15:00+00:00")
                cb.commit()

            merge_database(db_a, db_b)

            with get_connection(db_a) as ca:
                self.assertEqual(get_suppressed_warnings(ca, pa_id, aid_a), set())
                self.assertEqual(get_suppressed_warnings(ca, pa_id, aid_b), {"bimodal"})


if __name__ == "__main__":
    unittest.main()
