from __future__ import annotations

import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from analysis.invariants import analyze_case_invariants, stage_version_key
from db import get_connection, init_db, write_pm_frame_series
from publish_release import publish_release
import services
from ui.capture_deck import resolve_capture_header_status
from ui.chart_renderers import build_omnibus_pills
from ui.colors import HEADER_STATUS_DOT_COLORS, resolve_tech_pill_colors


class TestHwSwLatencySeparation(unittest.TestCase):
    def _seed_mixed_db(self, db_path: Path) -> dict[str, int]:
        init_db(db_path)
        now = "2026-12-15T18:00:00+00:00"
        with get_connection(db_path) as conn:
            pid = int(
                conn.execute(
                    "INSERT INTO project (name, is_published, ts_created, ts_last_modified) VALUES (?, 1, ?, ?);",
                    ("HW-SW Separation Project", now, now),
                ).lastrowid
            )
            app_id = int(conn.execute("INSERT INTO application (title) VALUES (?);", ("Cyberpunk 2077",)).lastrowid)
            os_id = int(
                conn.execute("INSERT INTO operating_system (type, version) VALUES (?, ?);", ("Windows", "11")).lastrowid
            )
            sys_id = int(
                conn.execute(
                    "INSERT INTO system_profile (cpu, gpu, gpu_driver) VALUES (?, ?, ?);",
                    ("9800X3D", "RTX 5090", "572.16"),
                ).lastrowid
            )
            disp_id = int(
                conn.execute(
                    """
                    INSERT INTO display (
                        model, display_panel_type, max_refresh_rate,
                        max_resolution_w, max_resolution_h, vrr_type
                    ) VALUES (?, 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                    """,
                    ("LG OLED",),
                ).lastrowid
            )

            def _insert_case(cap: int) -> int:
                return int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            project_id, application_id, operating_system_id, system_profile_id, display_id,
                            tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition,
                            tested_framerate_cap, status
                        ) VALUES (?, ?, ?, ?, ?, 240, 'OFF', 1, ?, 'COMPLETED');
                        """,
                        (pid, app_id, os_id, sys_id, disp_id, cap),
                    ).lastrowid
                )

            def _attach_osltt(run_id: int, tag: str, values: tuple[float, ...]) -> None:
                cap_id = int(
                    conn.execute(
                        """
                        INSERT INTO hub_capture (source_system, file_name, file_hash, captured_at)
                        VALUES ('OSLTT', ?, ?, ?);
                        """,
                        (f"{tag}.csv", f"osltt-{tag}", now),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (run_id, cap_id, now),
                )
                for idx, ms in enumerate(values, start=1):
                    conn.execute(
                        """
                        INSERT INTO sat_osltt_latency (
                            capture_id, shot_number, click_time_ms, processing_latency_ms,
                            display_latency_ms, total_system_input_lag_ms, is_excluded
                        ) VALUES (?, ?, 0.02, 0.0, ?, ?, 0);
                        """,
                        (cap_id, idx, ms - 0.02, ms),
                    )

            def _attach_pm(run_id: int, tag: str, pc_lat_values: tuple[float, ...]) -> None:
                cap_id = int(
                    conn.execute(
                        """
                        INSERT INTO hub_capture (source_system, file_name, file_hash, captured_at)
                        VALUES ('PRESENTMON', ?, ?, ?);
                        """,
                        (f"{tag}_pm.csv", f"pm-{tag}", now),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                    (run_id, cap_id, now),
                )
                write_pm_frame_series(
                    conn,
                    cap_id,
                    {
                        "frame_idx": list(range(1, len(pc_lat_values) + 1)),
                        "time_in_seconds": [idx * 0.01 for idx in range(1, len(pc_lat_values) + 1)],
                        "pc_latency_ms": list(pc_lat_values),
                        "is_excluded": [0] * len(pc_lat_values),
                    },
                )

            # Case 1 (HW primary): 2 paired OSLTT+PM runs (~30ms HW, ~20ms PM) + 1 unpaired PM-only run (~12ms SW)
            tc_hw = _insert_case(100)
            r_hw1 = int(
                conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'HW Run 1', ?);",
                    (tc_hw, now),
                ).lastrowid
            )
            _attach_osltt(r_hw1, "hw1", (29.8, 30.1, 30.0, 30.2, 29.9))
            _attach_pm(r_hw1, "hw1", (19.5, 20.0, 19.8, 20.2, 20.1))

            r_hw2 = int(
                conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'HW Run 2', ?);",
                    (tc_hw, now),
                ).lastrowid
            )
            _attach_osltt(r_hw2, "hw2", (30.1, 29.9, 30.3, 30.0, 29.7))
            _attach_pm(r_hw2, "hw2", (20.1, 19.9, 20.3, 20.0, 19.7))

            r_sw_orphan = int(
                conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Orphan SW Run', ?);",
                    (tc_hw, now),
                ).lastrowid
            )
            _attach_pm(r_sw_orphan, "sw_orphan", (11.5, 12.0, 11.8, 12.2, 11.9))

            # Case 2 (SW-only): 2 PresentMon-only runs (~42ms SW)
            tc_sw = _insert_case(60)
            r_sw1 = int(
                conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'SW Run 1', ?);",
                    (tc_sw, now),
                ).lastrowid
            )
            _attach_pm(r_sw1, "sw1", (41.8, 42.1, 42.0, 42.3, 41.9))

            r_sw2 = int(
                conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'SW Run 2', ?);",
                    (tc_sw, now),
                ).lastrowid
            )
            _attach_pm(r_sw2, "sw2", (42.2, 41.9, 42.0, 42.4, 41.7))

        return {
            "project_id": pid,
            "tc_hw": tc_hw,
            "tc_sw": tc_sw,
            "r_hw1": r_hw1,
            "r_hw2": r_hw2,
            "r_sw_orphan": r_sw_orphan,
        }

    def test_mixed_hw_sw_runs_excluded_from_hw_case_and_release_export(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_test_hwsw_") as tmp_dir:
            root = Path(tmp_dir)
            db_path = root / "mixed.db"
            ids = self._seed_mixed_db(db_path)

            # 1. services.list_test_runs excludes the orphan SW-only run from the HW case aggregate
            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
                run_bundle = services.list_test_runs(ids["tc_hw"])
                cases, project_omnibus = services.list_test_cases_with_stats(ids["project_id"])

            self.assertEqual(run_bundle["case_primary_metric"], "OSLTT_TOTAL")
            self.assertEqual(run_bundle["excluded_sw_run_count"], 1)
            self.assertEqual(run_bundle["aggregate_stats"]["count"], 10)  # 2 HW runs x 5 shots (NOT 15)
            self.assertAlmostEqual(run_bundle["aggregate_stats"]["geomean"], 30.0, delta=0.15)
            self.assertEqual(run_bundle["run_consistency"]["run_count"], 2)

            runs_by_id = {r["id"]: r for r in run_bundle["runs"]}
            self.assertTrue(runs_by_id[ids["r_hw1"]]["included_in_aggregate"])
            self.assertTrue(runs_by_id[ids["r_hw2"]]["included_in_aggregate"])
            self.assertFalse(runs_by_id[ids["r_sw_orphan"]]["included_in_aggregate"])
            self.assertEqual(runs_by_id[ids["r_sw_orphan"]]["latency_source"]["source_metric"], "PM_PC_LATENCY")

            # 2. services.list_test_cases_with_stats matches list_test_runs & suppresses mixed omnibus KW
            by_id = {c["id"]: c for c in cases}
            tc_hw = by_id[ids["tc_hw"]]
            tc_sw = by_id[ids["tc_sw"]]

            self.assertEqual(tc_hw["latency_source"]["measurement_class"], "HARDWARE_MEASUREMENT")
            self.assertEqual(tc_hw["stats"]["count"], 10)
            self.assertAlmostEqual(tc_hw["stats"]["geomean"], run_bundle["aggregate_stats"]["geomean"], places=6)

            self.assertEqual(tc_sw["latency_source"]["measurement_class"], "SOFTWARE_ESTIMATE")
            self.assertEqual(tc_sw["stats"]["count"], 10)
            self.assertAlmostEqual(tc_sw["stats"]["geomean"], 42.0, delta=0.15)

            # Project omnibus KW suppressed because project mixes HW E2E + SW PC cases
            self.assertTrue(project_omnibus["mixed_measurement_classes"])
            self.assertIsNone(project_omnibus["shot_level"]["p_value"])
            self.assertIsNone(project_omnibus["run_level"]["p_value"])

            # 3. Chart Studio build_omnibus_pills suppresses pooled KW on mixed AUTO stage,
            #    but computes KW normally when the user explicitly selects PC_LATENCY.
            auto_pills = build_omnibus_pills(cases, total_measured=2, target_runs_per_case=2, latency_stage="AUTO")
            auto_texts = [t for t, _ in auto_pills]
            self.assertTrue(any("Mixed HW E2E + SW PC Latency" in t for t in auto_texts), auto_texts)
            self.assertTrue(
                any("KW: N/A (mixed HW/SW) · n = 20 · 4 runs (2/case)" == t for t in auto_texts),
                auto_texts,
            )
            self.assertFalse(any("Samples p" in t for t in auto_texts), auto_texts)
            self.assertFalse(any("95% CI MoE:" in t for t in auto_texts), auto_texts)

            pm_pills = build_omnibus_pills(cases, total_measured=2, target_runs_per_case=2, latency_stage="PC_LATENCY")
            pm_texts = [t for t, _ in pm_pills]
            self.assertTrue(
                any("Source: PC Latency (Software) · n = 25 · 5 runs (2–3/case)" == t for t in pm_texts),
                pm_texts,
            )
            self.assertTrue(any("KW:" in t and "Samples p" in t for t in pm_texts), pm_texts)
            self.assertTrue(any(t.startswith("95% CI MoE: ±") for t in pm_texts), pm_texts)
            self.assertFalse(any("N/A (mixed HW/SW)" in t for t in pm_texts), pm_texts)

            # Pure HW E2E under AUTO also emits Source: Hardware E2E (OSLTT) pill with 2 HW runs (excluding orphan SW run)
            hw_auto_pills = build_omnibus_pills([tc_hw], total_measured=1, target_runs_per_case=2, latency_stage="AUTO")
            hw_auto_texts = [t for t, _ in hw_auto_pills]
            self.assertTrue(
                any("Source: Hardware E2E (OSLTT) · n = 10 · 2 runs" == t for t in hw_auto_texts),
                hw_auto_texts,
            )
            self.assertTrue(any(t.startswith("95% CI MoE: ±") for t in hw_auto_texts), hw_auto_texts)
            self.assertEqual(tc_hw["stats"]["ci_95_run_count"], 2)
            self.assertIsNotNone(tc_hw["stats"]["geomean_ci_low"])
            self.assertIsNotNone(tc_hw["stats"]["geomean_ci_high"])
            self.assertEqual(tc_hw["stage_stats"]["PC_LATENCY"]["ci_95_run_count"], 3)

            # 4. publish_release CSV export uses the same canonical aggregation & flags excluded SW run
            out_zip = root / "release.zip"
            publish_release(
                "hw-sw-test",
                db_path=db_path,
                settings_path=root / "missing.json",
                out_zip=out_zip,
                include_raw_captures=False,
            )
            with zipfile.ZipFile(out_zip, "r") as zf:
                tc_rows = list(csv.DictReader(io.StringIO(zf.read("csv/test_cases.csv").decode("utf-8"))))
                run_rows = list(csv.DictReader(io.StringIO(zf.read("csv/test_runs.csv").decode("utf-8"))))

            tc_csv = {int(r["case_id"]): r for r in tc_rows}
            self.assertEqual(int(tc_csv[ids["tc_hw"]]["valid_samples"]), 10)
            self.assertAlmostEqual(
                float(tc_csv[ids["tc_hw"]]["geomean_ms"]),
                tc_hw["stats"]["geomean"],
                places=3,
            )
            self.assertEqual(tc_csv[ids["tc_hw"]]["primary_metric"], "OSLTT_TOTAL")
            self.assertEqual(tc_csv[ids["tc_sw"]]["primary_metric"], "PM_PC_LATENCY")
            self.assertEqual(int(tc_csv[ids["tc_sw"]]["valid_samples"]), 10)

            run_csv = {int(r["run_id"]): r for r in run_rows}
            self.assertEqual(run_csv[ids["r_hw1"]]["metric_source"], "OSLTT_TOTAL")
            self.assertEqual(int(run_csv[ids["r_hw1"]]["included_in_aggregate"]), 1)
            self.assertEqual(run_csv[ids["r_sw_orphan"]]["metric_source"], "PM_PC_LATENCY")
            self.assertEqual(int(run_csv[ids["r_sw_orphan"]]["included_in_aggregate"]), 0)


class TestCaseInvariantEngine(unittest.TestCase):
    def test_analyze_case_invariants_constant_vs_varying_and_distinct_versions(self) -> None:
        lsfg_322 = {
            "technology_name": "LSFG",
            "vendor": "Lossless Scaling",
            "mode": "FIXED",
            "multiplier": 2,
            "app_version": "3.2.2",
            "model_version": "3.1",
            "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
            "generates_frames": 1,
        }
        lsfg_330 = {
            "technology_name": "LSFG",
            "vendor": "Lossless Scaling",
            "mode": "FIXED",
            "multiplier": 4,
            "app_version": "3.3.0",
            "model_version": "4.0",
            "extra_params": '{"capture_api": "WGC", "queue_target": 1, "flow_scale": 100}',
            "generates_frames": 1,
        }
        dlss_c = {
            "technology_name": "DLSS-FG",
            "vendor": "NVIDIA",
            "mode": "FIXED",
            "multiplier": 2,
            "model_version": "310.9.16.0",
            "quality_preset": "C",
            "generates_frames": 1,
        }
        cases = [
            {
                "id": 1,
                "tested_app": "Cyberpunk 2077 (RT Overdrive)",
                "app_settings_json": '{"path_tracing": true, "window_mode": "BorderlessWindowed"}',
                "display_model": "LG 45GX950",
                "tested_resolution_w": 2560,
                "tested_resolution_h": 1080,
                "tested_refresh_rate_hz": 330,
                "tested_vrr_condition": 1,
                "tested_v_sync_condition": "TRIPLE_BUFFER",
                "tested_framerate_cap": 50,
                "input_stimulus": "CLICK",
                "tech_stack": [lsfg_322],
            },
            {
                "id": 2,
                "tested_app": "Cyberpunk 2077 (RT Overdrive)",
                "app_settings_json": '{"path_tracing": true, "window_mode": "BorderlessWindowed"}',
                "display_model": "LG 45GX950",
                "tested_resolution_w": 2560,
                "tested_resolution_h": 1080,
                "tested_refresh_rate_hz": 330,
                "tested_vrr_condition": 1,
                "tested_v_sync_condition": "TRIPLE_BUFFER",
                "tested_framerate_cap": 50,
                "input_stimulus": "CLICK",
                "tech_stack": [lsfg_330],
            },
            {
                "id": 3,
                "tested_app": "Cyberpunk 2077 (RT Overdrive)",
                "app_settings_json": '{"path_tracing": true, "window_mode": "BorderlessWindowed"}',
                "display_model": "LG 45GX950",
                "tested_resolution_w": 2560,
                "tested_resolution_h": 1080,
                "tested_refresh_rate_hz": 330,
                "tested_vrr_condition": 1,
                "tested_v_sync_condition": "TRIPLE_BUFFER",
                "tested_framerate_cap": 50,
                "input_stimulus": "CLICK",
                "tech_stack": [dlss_c],
            },
        ]

        inv = analyze_case_invariants(cases)
        # Constant stimulus, app, cap, settings
        self.assertEqual(inv["common_stimulus"], "Click")
        self.assertIn("tested_app", inv["project_common_set"])
        self.assertIn("cap", inv["project_common_set"])
        self.assertIn("Path Tracing", inv["group_header"]["app_settings"])
        self.assertIn("Window Mode: Borderless", inv["group_header"]["app_settings"])

        # LSFG has varying versions (3.2.2 vs 3.3.0) -> has_multiple_versions is True
        lsfg_info = inv["tech_invariants"]["LSFG"]
        self.assertIsNone(lsfg_info["app_version"])
        self.assertIsNone(lsfg_info["model_version"])
        self.assertTrue(lsfg_info["has_multiple_versions"])
        self.assertEqual(
            lsfg_info["distinct_versions"],
            [stage_version_key(lsfg_322), stage_version_key(lsfg_330)],
        )
        # Constant extra params collapsed; varying queue_target omitted
        self.assertEqual(lsfg_info["extra_params"]["capture_api"], "WGC")
        self.assertEqual(lsfg_info["extra_params"]["flow_scale"], "100")
        self.assertNotIn("queue_target", lsfg_info["extra_params"])

        # DLSS-FG has only one version -> constant model_version & quality_preset, has_multiple_versions is False
        dlss_info = inv["tech_invariants"]["DLSS-FG"]
        self.assertEqual(dlss_info["model_version"], "310.9.16.0")
        self.assertEqual(dlss_info["quality_preset"], "Preset C")
        self.assertFalse(dlss_info["has_multiple_versions"])
        self.assertEqual(len(dlss_info["distinct_versions"]), 1)


class TestDeterministicVersionColorShifting(unittest.TestCase):
    def test_version_keyed_hsl_shift_is_deterministic_and_distinct(self) -> None:
        versions_a = ["3.2.2|3.1", "3.3.0|4.0"]
        versions_b = ["3.3.0|4.0", "3.2.2|3.1"]  # reversed input order must yield identical shades

        for dark in (True, False):
            base = resolve_tech_pill_colors("LSFG", "fg", vendor="Lossless Scaling", dark_mode=dark)
            single = resolve_tech_pill_colors(
                "LSFG",
                "fg",
                vendor="Lossless Scaling",
                dark_mode=dark,
                version_key="3.3.0|4.0",
                distinct_versions=["3.3.0|4.0"],
            )
            # Single version in group keeps base color unshifted
            self.assertEqual(single, base)

            # Two versions produce distinct shades
            c_old_a = resolve_tech_pill_colors(
                "LSFG",
                "fg",
                vendor="Lossless Scaling",
                dark_mode=dark,
                version_key="3.2.2|3.1",
                distinct_versions=versions_a,
            )
            c_new_a = resolve_tech_pill_colors(
                "LSFG",
                "fg",
                vendor="Lossless Scaling",
                dark_mode=dark,
                version_key="3.3.0|4.0",
                distinct_versions=versions_a,
            )
            self.assertNotEqual(c_old_a["accent"], c_new_a["accent"])
            self.assertNotEqual(c_old_a["text"], c_new_a["text"])

            # Order independence: reversed distinct_versions produces identical per-version colors
            c_old_b = resolve_tech_pill_colors(
                "LSFG",
                "fg",
                vendor="Lossless Scaling",
                dark_mode=dark,
                version_key="3.2.2|3.1",
                distinct_versions=versions_b,
            )
            c_new_b = resolve_tech_pill_colors(
                "LSFG",
                "fg",
                vendor="Lossless Scaling",
                dark_mode=dark,
                version_key="3.3.0|4.0",
                distinct_versions=versions_b,
            )
            self.assertEqual(c_old_a, c_old_b)
            self.assertEqual(c_new_a, c_new_b)

            # Three versions produce 3 distinct accents
            v3 = ["3.1.0|2.3", "3.2.2|3.1", "3.3.0|4.0"]
            accents = {
                resolve_tech_pill_colors(
                    "LSFG",
                    "fg",
                    vendor="Lossless Scaling",
                    dark_mode=dark,
                    version_key=vk,
                    distinct_versions=v3,
                )["accent"]
                for vk in v3
            }
            self.assertEqual(len(accents), 3)

            # Standalone version_key (without distinct_versions) is deterministic
            solo1 = resolve_tech_pill_colors("DLSS-FG", "fg", vendor="NVIDIA", dark_mode=dark, version_key="310.9.16.0")
            solo2 = resolve_tech_pill_colors("DLSS-FG", "fg", vendor="NVIDIA", dark_mode=dark, version_key="310.9.16.0")
            self.assertEqual(solo1, solo2)


class TestCaptureHeaderStatusDot(unittest.TestCase):
    def test_header_button_status_dot_across_all_states(self) -> None:
        class _Snap:
            def __init__(
                self,
                *,
                state: str = "IDLE",
                connected: bool = False,
                last_error: str | None = None,
                shots: tuple[float, ...] = (),
                target_shots: int = 30,
            ) -> None:
                self.state = state
                self.connected = connected
                self.last_error = last_error
                self.shots = shots
                self.target_shots = target_shots

        # Idle
        dot, lbl = resolve_capture_header_status(_Snap(), armed_tc=None, watching=False)
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["idle"])
        self.assertEqual(lbl, "Live Capture")

        # Watching folder (active)
        dot, lbl = resolve_capture_header_status(_Snap(), armed_tc=None, watching=True)
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["ok"])
        self.assertEqual(lbl, "Live Capture")

        # Connected serial or armed case (active)
        dot, lbl = resolve_capture_header_status(_Snap(connected=True), armed_tc=None, watching=False)
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["ok"])
        dot, lbl = resolve_capture_header_status(_Snap(), armed_tc={"id": 42}, watching=False)
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["ok"])

        # Armed serial trigger
        dot, lbl = resolve_capture_header_status(_Snap(state="ARMED", connected=True), armed_tc={"id": 42}, watching=True)
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["armed"])
        self.assertEqual(lbl, "Live Capture")

        # Actively capturing shots
        dot, lbl = resolve_capture_header_status(
            _Snap(state="RUNNING", connected=True, shots=(1.0, 2.0, 3.0), target_shots=30),
            armed_tc={"id": 42},
            watching=True,
        )
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["ok"])
        self.assertEqual(lbl, "Capturing 3/30")

        # Error state
        dot, lbl = resolve_capture_header_status(_Snap(last_error="COM3 disconnected"), armed_tc=None, watching=True)
        self.assertEqual(dot, HEADER_STATUS_DOT_COLORS["error"])
        self.assertEqual(lbl, "Capture Error")

        # Defensive fallback when color map is missing a key (never raises KeyError)
        with patch.dict(HEADER_STATUS_DOT_COLORS, {}, clear=True):
            dot, lbl = resolve_capture_header_status(_Snap(state="RUNNING", shots=(1.0,), target_shots=10))
            self.assertTrue(bool(dot))
            self.assertEqual(lbl, "Capturing 1/10")


if __name__ == "__main__":
    unittest.main()
