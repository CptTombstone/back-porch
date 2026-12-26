"""Regression tests covering bug fixes & DRY consolidations from the full project refactoring pass."""
from __future__ import annotations

from datetime import timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from analysis.patterns import classify_run_pattern
import db
from db_merge import merge_database
from hwinfo_client import normalize_base_url
from hwinfo_watchlist import _is_coolant_sensor, extract_promoted_hwinfo_kpis
from identity import (
    canonicalize_uuid,
    generate_uuid7,
    parse_timestamp_utc,
    read_settings_file,
    update_settings_file,
)
from parsers.osltt import parse_osltt_csv
from pipeline_analysis import classify_bottleneck
from pipeline_overlays import _decimate_trace_xy, _PM_CHANNELS
import publish_release
from stats import analyze_run_shots, compute_cluster_ci95, compute_project_omnibus
from ui.helpers import (
    build_author_filter_options,
    build_hardware_option_maps,
    format_bytes,
    format_compact_count,
    is_case_measured,
    matches_author_filter,
    parse_json_object_input,
)
from ui.theme import _NEAREST_TOOLTIP_JS, get_chart_palette


class TestBatchADataAndSyncFixes(unittest.TestCase):
    def test_identity_settings_atomic_callable_and_corrupt_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_ref_ident_") as td:
            p = Path(td) / "lab_settings.json"
            update_settings_file({"custom_key": "keep_me", "author_name": "Alice"}, settings_path=p)
            res = update_settings_file(
                lambda cur: {**cur, "author_name": "Bob", "extra": 42},
                settings_path=p,
            )
            self.assertEqual(res["custom_key"], "keep_me")
            self.assertEqual(res["author_name"], "Bob")
            self.assertEqual(read_settings_file(p)["extra"], 42)

            # Corrupt non-empty JSON must never be silently overwritten
            p.write_text("{corrupt json", encoding="utf-8")
            with self.assertRaises(ValueError):
                update_settings_file({"author_name": "OverwriteAttempt"}, settings_path=p)
            self.assertEqual(p.read_text(encoding="utf-8"), "{corrupt json")

    def test_uuid_canonicalization_and_utc_timestamp_parsing(self) -> None:
        raw = "550E8400-E29B-41D4-A716-446655440000"
        self.assertEqual(canonicalize_uuid(f"  {{{raw}}}  "), raw.lower())
        self.assertIsNone(canonicalize_uuid("not-a-uuid"))

        dt_z = parse_timestamp_utc("2026-12-25T10:00:00Z")
        dt_plus2 = parse_timestamp_utc("2026-12-25T12:00:00+02:00")
        dt_sql = parse_timestamp_utc("2026-12-25 10:00:00")
        self.assertIsNotNone(dt_z)
        self.assertEqual(dt_z, dt_plus2)
        self.assertEqual(dt_z, dt_sql)
        self.assertEqual(dt_z.tzinfo, timezone.utc)

    def test_modern_db_does_not_retrigger_preset_migration_and_views_stay_transactional(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_ref_db_") as td:
            db_path = Path(td) / "modern.db"
            db.init_db(db_path)
            with db.get_connection(db_path) as conn:
                self.assertFalse(db._needs_application_presets_migration(conn))

                # Ensure _refresh_curated_views does not prematurely commit an active transaction
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    "INSERT INTO project (name, uid, ts_created, ts_last_modified) VALUES (?, ?, ?, ?);",
                    ("TxCheck", generate_uuid7(), "2026-12-25T00:00:00+00:00", "2026-12-25T00:00:00+00:00"),
                )
                db._refresh_curated_views(conn)
                self.assertTrue(conn.in_transaction)
                conn.rollback()
                cnt = conn.execute("SELECT COUNT(*) FROM project WHERE name = 'TxCheck';").fetchone()[0]
                self.assertEqual(cnt, 0)

    def test_merge_disambiguates_config_slug_and_preset_mismatch_and_compares_utc(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_ref_merge_") as td:
            root = Path(td)
            db_a = root / "a.db"
            db_b = root / "b.db"
            db.init_db(db_a)
            db.init_db(db_b)

            shared_author = "11111111-1111-4111-8111-111111111111"
            now = "2026-12-25T10:00:00+00:00"

            with db.get_connection(db_a) as ca:
                ca.execute(
                    "INSERT INTO hub_author (author_id, display_name, created_at, updated_at) VALUES (?, ?, ?, ?);",
                    (shared_author, "Older Name", now, "2026-12-25T10:30:00+02:00"),  # 08:30 UTC
                )
                app_id = int(
                    ca.execute(
                        "INSERT INTO application (title, slug, executable_name) VALUES ('Cyberpunk', 'cyberpunk', 'cp.exe');"
                    ).lastrowid
                )
                ca.execute(
                    "INSERT INTO application_presets (application_id, name, slug, settings_json) VALUES (?, 'Custom', 'cyberpunk-custom', ?);",
                    (app_id, '{"shadows": "High"}'),
                )
                tech_row = ca.execute("SELECT id FROM pipeline_technology WHERE name = 'DLSS-FG';").fetchone()
                tech_id = int(tech_row[0])
                ca.execute(
                    "INSERT INTO pipeline_tech_config (technology_id, slug, mode, multiplier) VALUES (?, 'shared-slug', 'FIXED', 2);",
                    (tech_id,),
                )
                ca.commit()

            with db.get_connection(db_b) as cb:
                cb.execute(
                    "INSERT INTO hub_author (author_id, display_name, created_at, updated_at) VALUES (?, ?, ?, ?);",
                    (shared_author, "Newer UTC Name", now, "2026-12-25T09:00:00Z"),  # 09:00 UTC > 08:30 UTC
                )
                app_id = int(
                    cb.execute(
                        "INSERT INTO application (title, slug, executable_name) VALUES ('Cyberpunk', 'cyberpunk', 'cp.exe');"
                    ).lastrowid
                )
                cb.execute(
                    "INSERT INTO application_presets (application_id, name, slug, settings_json) VALUES (?, 'Custom', 'cyberpunk-custom', ?);",
                    (app_id, '{"shadows": "Ultra"}'),
                )
                tech_row = cb.execute("SELECT id FROM pipeline_technology WHERE name = 'DLSS-FG';").fetchone()
                tech_id = int(tech_row[0])
                cb.execute(
                    "INSERT INTO pipeline_tech_config (technology_id, slug, mode, multiplier) VALUES (?, 'shared-slug', 'FIXED', 4);",
                    (tech_id,),
                )
                cb.commit()

            rep = merge_database(db_a, db_b, dry_run=False)
            self.assertTrue(any("collided" in w.lower() for w in rep.warnings))
            self.assertTrue(any("preset" in w.lower() for w in rep.warnings))

            with db.get_connection(db_a) as ca:
                # Newer UTC timestamp (09:00Z) beats later wall-clock string (10:30+02:00 = 08:30Z)
                auth_name = ca.execute(
                    "SELECT display_name FROM hub_author WHERE author_id = ?;", (shared_author,)
                ).fetchone()[0]
                self.assertEqual(auth_name, "Newer UTC Name")

                # Both multipliers preserved without clobbering
                mults = {
                    r[0]
                    for r in ca.execute("SELECT multiplier FROM pipeline_tech_config;").fetchall()
                }
                self.assertEqual(mults, {2, 4})

                # Both preset settings preserved via disambiguation
                preset_rows = ca.execute("SELECT name, settings_json FROM application_presets;").fetchall()
                self.assertEqual(len(preset_rows), 2)

            # Re-running merge must be idempotent (no duplicate disambiguated preset or config)
            rep2 = merge_database(db_a, db_b, dry_run=False)
            self.assertEqual(rep2.catalog_added, 0)

    def test_publish_release_harmonic_fps_and_recon_label(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_ref_pub_") as td:
            root = Path(td)
            db_path = root / "pub.db"
            db.init_db(db_path)
            now = "2026-12-25T10:00:00+00:00"
            with db.get_connection(db_path) as conn:
                pid = int(
                    conn.execute(
                        "INSERT INTO project (name, uid, ts_created, ts_last_modified) VALUES ('RelTest', ?, ?, ?);",
                        (generate_uuid7(), now, now),
                    ).lastrowid
                )
                app_id = int(
                    conn.execute(
                        "INSERT INTO application (title, slug, executable_name) VALUES ('Cyberpunk', 'cyberpunk', 'cp.exe');"
                    ).lastrowid
                )
                disp_id = int(
                    conn.execute(
                        "INSERT INTO display (uid, model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                        "VALUES (?, 'PG27UCDM', 'OLED', 240, 3840, 2160, 'G-sync-compatible/Freesync');",
                        (generate_uuid7(),),
                    ).lastrowid
                )
                tech_row = conn.execute("SELECT id FROM pipeline_technology WHERE name = 'DLSS-SR';").fetchone()
                if tech_row is not None:
                    tech_id = int(tech_row[0])
                else:
                    tech_id = int(
                        conn.execute(
                            "INSERT INTO pipeline_technology (name, slug, vendor, integration_layer, mechanism, stage_category, upscales_frames) "
                            "VALUES ('DLSS-SR', 'dlss-sr', 'NVIDIA', 'IN_GAME', 'AI_INTERP', 'reconstruction', 1);"
                        ).lastrowid
                    )
                cfg_id = int(
                    conn.execute(
                        "INSERT INTO pipeline_tech_config (technology_id, slug, mode, scaling_mode, render_scale_pct, model_preset, model_variant) "
                        "VALUES (?, 'dlss-sr-quality-k', 'ON', 'QUALITY', 66.7, 'K', 'Transformer');",
                        (tech_id,),
                    ).lastrowid
                )
                tc_id = int(
                    conn.execute(
                        "INSERT INTO test_case (uid, project_id, application_id, display_id, status, tested_refresh_rate_hz, tested_resolution_w, tested_resolution_h, tested_vrr_condition, tested_v_sync_condition) "
                        "VALUES (?, ?, ?, ?, 'COMPLETED', 240, 3840, 2160, 1, 'OFF');",
                        (generate_uuid7(), pid, app_id, disp_id),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order) VALUES (?, ?, 1);",
                    (tc_id, cfg_id),
                )
                # Two runs: 10 ms (100 FPS) and 20 ms (50 FPS) -> harmonic mean = 1000 / 15 = 66.67 FPS
                for idx, ft_ms in enumerate((10.0, 20.0), start=1):
                    rid = int(
                        conn.execute(
                            "INSERT INTO test_run (uid, test_case_id, title, run_timestamp) VALUES (?, ?, ?, ?);",
                            (generate_uuid7(), tc_id, f"Run {idx}", now),
                        ).lastrowid
                    )
                    cap_id = int(
                        conn.execute(
                            "INSERT INTO hub_capture (uid, source_system, file_name, file_hash, captured_at) VALUES (?, 'PRESENTMON', ?, ?, ?);",
                            (generate_uuid7(), f"pm_{idx}.csv", f"h{idx}", now),
                        ).lastrowid
                    )
                    conn.execute(
                        "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                        (rid, cap_id, now),
                    )
                    conn.execute(
                        "INSERT INTO sat_pm_frametime (capture_id, avg_ms_between_display_change, avg_ms_between_presents) "
                        "VALUES (?, ?, ?);",
                        (cap_id, ft_ms, ft_ms),
                    )
                conn.commit()

            _c_csv, _r_csv, _s_csv, case_rows, _run_rows, _n_cases, _n_samples = publish_release._collect_exports(db_path)
            self.assertEqual(len(case_rows), 1)
            self.assertIn("DLSS-SR", case_rows[0]["stack"])
            self.assertIn("QUALITY (66.7%)", case_rows[0]["stack"])
            self.assertIn("Preset K (Transformer)", case_rows[0]["stack"])
            self.assertAlmostEqual(float(case_rows[0]["fps"]), 66.7, places=1)


class TestBatchBAnalyticsFixes(unittest.TestCase):
    def test_pattern_regime_shift_and_bimodal_vectorized(self) -> None:
        # Step change right at index 30 with constant regimes -> detected cleanly
        shifted = np.concatenate([np.full(30, 20.0), np.full(30, 35.0)])
        shift_res = classify_run_pattern(shifted.tolist())
        self.assertEqual(shift_res.code, "regime_shift")

        # Pure white noise with low R^2 should NOT trigger regime shift
        rng = np.random.default_rng(12345)
        noise = rng.normal(25.0, 1.5, size=60)
        noise_res = classify_run_pattern(noise.tolist())
        self.assertNotEqual(noise_res.code, "regime_shift")

        # Alternating clean bimodal series -> detected accurately by O(n) prefix-sum solver
        bimodal = [16.0 if i % 2 == 0 else 33.0 for i in range(60)]
        bi_res = classify_run_pattern(bimodal)
        self.assertEqual(bi_res.code, "bimodal")

    def test_stats_small_sample_and_ci_overflow_guards(self) -> None:
        # >= 4 rows with < 4 finite values must not crash on upper_fence is None
        shots = [
            {"id": i, "sample_index": i, "latency_ms": v, "is_excluded": 0}
            for i, v in enumerate((15.0, 16.0, float("nan"), 17.0), start=1)
        ]
        out = analyze_run_shots(shots)
        self.assertIsNone(out["upper_fence_ms"])
        self.assertIsNone(out["lower_fence_ms"])

        # Extreme variance must not raise OverflowError in math.exp(log_mean + half_log); returns None gracefully
        ci = compute_cluster_ci95([[1e-9, 1e-9], [1e150, 1e150]])
        self.assertIsNone(ci["geomean_ci_high"])
        self.assertIsNone(ci["geomean_half_ms"])

        # Empty group in omnibus omits below_target advisory cleanly
        om = compute_project_omnibus(
            [{"test_case_id": 1, "run_count": 0, "shots": [], "run_medians": []}],
            target_runs_per_case=3,
        )
        self.assertIsNone(om["advisory"])
        self.assertEqual(om["cases_with_runs"], 0)

    def test_bottleneck_indeterminate_without_active_metrics(self) -> None:
        res = classify_bottleneck(gpu_busy_ms=None, cpu_busy_ms=None, frametime_ms=16.6, cpu_wait_ms=0.2)
        self.assertEqual(res.label, "Indeterminate")

    def test_overlay_wait_non_inversion_and_flag_spike_preservation(self) -> None:
        by_id = {ch.id: ch for _, ch in _PM_CHANNELS}
        self.assertTrue(by_id["pm.gpu_busy"].invert_for_fps)
        self.assertTrue(by_id["pm.cpu_busy"].invert_for_fps)
        self.assertFalse(by_id["pm.cpu_wait"].invert_for_fps)
        self.assertFalse(by_id["pm.gpu_wait"].invert_for_fps)

        # Narrow 1-sample flag spike inside 2000 samples must survive decimation when is_flag=True
        xs = np.linspace(0.0, 20.0, 2000)
        ys = np.zeros(2000, dtype=np.float64)
        ys[777] = 1.0
        out_x, out_y = _decimate_trace_xy(xs, ys, max_points=200, is_flag=True)
        self.assertEqual(out_x.shape[0], out_y.shape[0])
        self.assertGreaterEqual(float(np.max(out_y)), 1.0)


class TestBatchCDriversAndHWiNFOFixes(unittest.TestCase):
    def test_osltt_parser_rejects_nan_and_nul_bytes(self) -> None:
        nan_csv = (
            "Shot Number,Click Time (ms),Processing Latency (ms),Display Latency (ms),Total System Input Lag (ms)\n"
            "1,1.0,2.0,3.0,NaN\n"
        ).encode("utf-8")
        with self.assertRaises(ValueError):
            parse_osltt_csv(nan_csv, "LIGHT_1-OSLTT-Processed.csv")

        nul_csv = b"Shot Number,Click Time (ms)\x00,Processing Latency (ms),Display Latency (ms),Total System Input Lag (ms)\n1,1,2,3,6\n"
        with self.assertRaises(ValueError):
            parse_osltt_csv(nul_csv, "LIGHT_1-OSLTT-Processed.csv")

    def test_hwinfo_amd_kpis_coolant_pred_and_ipv6_url(self) -> None:
        self.assertFalse(_is_coolant_sensor("AMD Ryzen 9 9800X3D"))
        self.assertFalse(_is_coolant_sensor("GPU [#0]: AMD Radeon RX 9070 XT"))
        self.assertTrue(_is_coolant_sensor("Aquaero 6 Pro"))
        self.assertTrue(_is_coolant_sensor("Corsair Commander Core Coolant"))

        summary = {
            "sensors": [
                {"group": "GPU [#0]: AMD Radeon RX 9070 XT", "label": "GPU PPT", "unit": "W", "avg": 295.4},
                {"group": "GPU [#0]: AMD Radeon RX 9070 XT", "label": "GPU SCLK", "unit": "MHz", "avg": 2950.0},
            ]
        }
        kpis = extract_promoted_hwinfo_kpis(summary)
        self.assertAlmostEqual(kpis["gpu_power_w"], 295.4, places=1)
        self.assertAlmostEqual(kpis["gpu_clock_mhz"], 2950.0, places=1)

        self.assertEqual(normalize_base_url("[::1]:8085"), "http://[::1]:8085")
        self.assertEqual(normalize_base_url("http://[::1]:8085/"), "http://[::1]:8085")


class TestBatchDUIHelpersAndTheme(unittest.TestCase):
    def test_is_case_measured_handles_fps_only_cases(self) -> None:
        self.assertFalse(is_case_measured({"stats": {"geomean": None, "count": 0}, "run_count": 0}))
        self.assertTrue(is_case_measured({"stats": {"geomean": 18.2, "count": 30}, "run_count": 1}))
        self.assertTrue(is_case_measured({"stats": {"geomean": None, "count": 0}, "avg_disp_ms": 8.33, "run_count": 1}))
        self.assertTrue(is_case_measured({"stats": {"geomean": None, "count": 0}, "avg_gpu_power_w": 250.0, "run_count": 0}))

    def test_shared_author_filter_hardware_options_and_formatters(self) -> None:
        opts = build_author_filter_options(
            [
                {"author_id": "a1", "display_name": "Me", "is_local": True},
                {"author_id": "a2", "display_name": "Friend", "is_local": False},
            ]
        )
        self.assertEqual(opts["all"], "All Authors")
        self.assertEqual(opts["mine"], "Mine Only")
        self.assertEqual(opts["a1"], "Me (You)")
        self.assertEqual(opts["a2"], "Friend")

        self.assertTrue(matches_author_filter("a2", "all", "a1"))
        self.assertFalse(matches_author_filter("a2", "mine", "a1"))
        self.assertTrue(matches_author_filter("a2", "mine", "a1", child_author_ids=["a1"]))
        self.assertTrue(matches_author_filter("a2", "a2", "a1"))

        hw = build_hardware_option_maps(
            {
                "local_author_id": "a1",
                "displays": [
                    {"id": 1, "model": "PG27UCDM", "display_panel_type": "QD-OLED", "max_refresh_rate": 240, "author_id": "a1"},
                    {"id": 2, "model": "AW3225QF", "display_panel_type": "QD-OLED", "max_refresh_rate": 240, "author_id": "a2", "author_name": "Friend"},
                ],
                "system_profiles": [],
                "operating_systems": [],
                "peripherals": [],
            }
        )
        self.assertEqual(hw["displays"][0][1], "PG27UCDM (QD-OLED, 240Hz)")
        self.assertEqual(hw["displays"][1][1], "AW3225QF (QD-OLED, 240Hz) (Friend)")

        self.assertEqual(format_compact_count(850), "850")
        self.assertEqual(format_compact_count(12_500), "12k")
        self.assertEqual(format_compact_count(1_500_000), "1.5M")
        self.assertEqual(format_bytes(512), "512 B")
        self.assertEqual(format_bytes(2048), "2.0 KB")

        self.assertEqual(parse_json_object_input("", notify=False), (True, None))
        self.assertEqual(parse_json_object_input('{"a": 1}', notify=False), (True, {"a": 1}))
        self.assertEqual(parse_json_object_input("[1, 2]", notify=False), (False, None))
        self.assertEqual(parse_json_object_input("{bad", notify=False), (False, None))

    def test_theme_palette_tokens_and_resize_observer(self) -> None:
        for dark in (True, False):
            pal = get_chart_palette(dark=dark)
            self.assertIn("datazoom_fill", pal)
            self.assertIn("warn_band_bg", pal)
        self.assertIn("ResizeObserver", _NEAREST_TOOLTIP_JS)
        self.assertIn("MutationObserver", _NEAREST_TOOLTIP_JS)
        self.assertIn("_echarts_instance_", _NEAREST_TOOLTIP_JS)


if __name__ == "__main__":
    unittest.main()
