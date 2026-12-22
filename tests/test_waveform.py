from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analysis.waveform import (
    WAVEFORM_ENCODING,
    analyze_waveform,
    decode_waveform,
    downsample_trace_minmax,
    encode_waveform,
    normalize_waveform,
)
import db
from drivers.osltt_processor import RawOslttShot, parse_res_line, process_raw_shot
from parsers.osltt import parse_osltt_csv, parse_osltt_raw_csv
import services
from ui.chart_renderers import build_omnibus_pills, extract_metric
from ui.echart_helpers import build_waveform_overlay_option, echart_palette


def _make_step_trace(
    *,
    n: int = 1000,
    dt_us: float = 100.0,
    baseline: int = 100,
    plateau: int = 3100,
    t_start_ms: float = 20.0,
    rise_ms: float = 1.0,
    noise_amp: int = 4,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t_ms = np.arange(n, dtype=np.float64) * (dt_us / 1000.0)
    if rise_ms <= 0.0:
        frac = (t_ms >= t_start_ms).astype(np.float64)
    else:
        frac = np.clip((t_ms - t_start_ms) / rise_ms, 0.0, 1.0)
    sig = baseline + frac * (plateau - baseline)
    if noise_amp > 0:
        sig = sig + rng.integers(-noise_amp, noise_amp + 1, size=n)
    return np.round(sig).astype(np.int16)


class TestWaveformCodec(unittest.TestCase):
    def test_roundtrip_bit_exact_and_sub_1kb_compression(self) -> None:
        samples = _make_step_trace(n=1000, dt_us=100.0, baseline=100, plateau=3100, noise_amp=3)
        blob = encode_waveform(samples)
        self.assertLess(len(blob), 1024, f"Expected < 1 KB compressed blob, got {len(blob)} bytes")

        decoded = decode_waveform(blob, len(samples), WAVEFORM_ENCODING)
        self.assertEqual(decoded.dtype, np.int16)
        self.assertTrue(np.array_equal(decoded, samples))

    def test_roundtrip_extreme_int16_and_empty(self) -> None:
        empty_blob = encode_waveform([])
        dec_empty = decode_waveform(empty_blob, 0)
        self.assertEqual(dec_empty.size, 0)
        self.assertEqual(dec_empty.dtype, np.int16)

        extreme = np.array([-32768, 32767, -32768, 0, 12345, -12345], dtype=np.int16)
        dec_ext = decode_waveform(encode_waveform(extreme), extreme.size)
        self.assertTrue(np.array_equal(dec_ext, extreme))

    def test_codec_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            encode_waveform([0, 40000])
        blob = encode_waveform([10, 20, 30])
        with self.assertRaises(ValueError):
            decode_waveform(blob, 3, "unknown_codec")
        with self.assertRaises(ValueError):
            decode_waveform(blob, 4, WAVEFORM_ENCODING)


class TestWaveformAnalyzerScenarios(unittest.TestCase):
    def test_clean_single_step_rising_240_native(self) -> None:
        dt_us = 100.0
        samples = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=20.0, rise_ms=1.0, noise_amp=3
        )
        res = analyze_waveform(samples, dt_us, stock_latency_ms=20.1)
        self.assertEqual(res.polarity, "rising")
        self.assertAlmostEqual(res.baseline_adc, 100.0, delta=6.0)
        self.assertAlmostEqual(res.plateau_adc, 3100.0, delta=6.0)
        self.assertAlmostEqual(res.contrast_adc, 3000.0, delta=12.0)
        self.assertIsNotNone(res.t10_ms)
        self.assertIsNotNone(res.t50_ms)
        self.assertIsNotNone(res.t90_ms)
        self.assertAlmostEqual(float(res.t10_ms), 20.1, delta=0.15)
        self.assertAlmostEqual(float(res.t50_ms), 20.5, delta=0.15)
        self.assertAlmostEqual(float(res.t90_ms), 20.9, delta=0.15)
        self.assertAlmostEqual(float(res.rise_time_ms), 0.8, delta=0.2)
        self.assertEqual(res.flags, ())

    def test_clean_single_step_falling_edge(self) -> None:
        dt_us = 100.0
        samples = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=3200, plateau=100, t_start_ms=18.0, rise_ms=1.0, noise_amp=3
        )
        res = analyze_waveform(samples, dt_us, stock_latency_ms=18.1)
        self.assertEqual(res.polarity, "falling")
        self.assertAlmostEqual(float(res.t10_ms), 18.1, delta=0.15)
        self.assertAlmostEqual(float(res.t50_ms), 18.5, delta=0.15)
        self.assertAlmostEqual(float(res.t90_ms), 18.9, delta=0.15)
        self.assertEqual(res.flags, ())

    def test_two_sample_glitch_does_not_false_trigger(self) -> None:
        dt_us = 100.0
        samples = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=25.0, rise_ms=0.8, noise_amp=2
        )
        # Inject a 2-sample (0.2 ms) full-scale ADC glitch at t=5 ms
        samples[50:52] = 3100
        res = analyze_waveform(samples, dt_us, stock_latency_ms=25.0)
        self.assertAlmostEqual(float(res.t50_ms), 25.4, delta=0.15)
        self.assertNotIn("stock_early_trigger", res.flags)

    def test_frame_gen_prestep_shelf_and_stock_early_trigger(self) -> None:
        dt_us = 100.0
        n = 1000
        t_ms = np.arange(n, dtype=np.float64) * (dt_us / 1000.0)
        sig = np.full(n, 100.0)
        # Blended frame partial shelf at ~30% from 15.0 ms to 21.0 ms (6 ms duration)
        shelf_mask = (t_ms >= 15.0) & (t_ms < 21.0)
        sig[shelf_mask] = 1000.0  # 900 / 3000 = 30%
        # Final jump to 100% over 1.0 ms starting at 21.0 ms
        jump_mask = (t_ms >= 21.0) & (t_ms < 22.0)
        sig[jump_mask] = 1000.0 + ((t_ms[jump_mask] - 21.0) / 1.0) * 2100.0
        sig[t_ms >= 22.0] = 3100.0
        samples = np.round(sig).astype(np.int16)

        # Stock OSLTT triggered on the 30% blended shelf at 15.2 ms
        res = analyze_waveform(samples, dt_us, stock_latency_ms=15.2)
        self.assertIn("prestep_shelf", res.flags)
        self.assertIn("stock_early_trigger", res.flags)
        self.assertAlmostEqual(float(res.t10_ms), 15.0, delta=0.2)
        self.assertAlmostEqual(float(res.t50_ms), 21.25, delta=0.25)
        self.assertAlmostEqual(float(res.t90_ms), 21.85, delta=0.25)
        self.assertIsNotNone(res.shelf_duration_ms)
        self.assertGreaterEqual(float(res.shelf_duration_ms), 4.0)

    def test_smooth_slow_lcd_ramp_does_not_flag_shelf_or_early(self) -> None:
        dt_us = 100.0
        samples = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=15.0, rise_ms=8.0, noise_amp=2
        )
        res = analyze_waveform(samples, dt_us, stock_latency_ms=15.8)
        self.assertNotIn("prestep_shelf", res.flags)
        self.assertNotIn("stock_early_trigger", res.flags)
        self.assertAlmostEqual(float(res.t50_ms), 19.0, delta=0.2)

    def test_spike_rebound_ignored_by_thresholds_and_flagged(self) -> None:
        dt_us = 100.0
        samples = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=25.0, rise_ms=1.0, noise_amp=2
        )
        # 0.8 ms spike to 75% at t=6.0..6.8 ms that rebounds back to baseline
        samples[60:68] = 2350
        res = analyze_waveform(samples, dt_us, stock_latency_ms=6.1)
        self.assertIn("spike_rebound", res.flags)
        self.assertIn("stock_early_trigger", res.flags)
        self.assertAlmostEqual(float(res.t50_ms), 25.5, delta=0.2)

    def test_low_contrast_and_no_transition(self) -> None:
        dt_us = 100.0
        # Low contrast step (delta = 40 ADC < 80)
        low_c = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=140, t_start_ms=20.0, rise_ms=1.0, noise_amp=1
        )
        res_lc = analyze_waveform(low_c, dt_us)
        self.assertIn("low_contrast", res_lc.flags)

        # Flat noisy trace -> no_transition
        rng = np.random.default_rng(7)
        flat = (100 + rng.integers(-3, 4, size=1000)).astype(np.int16)
        res_nt = analyze_waveform(flat, dt_us)
        self.assertIn("low_contrast", res_nt.flags)
        self.assertIn("no_transition", res_nt.flags)
        self.assertIsNone(res_nt.t10_ms)
        self.assertIsNone(res_nt.t50_ms)
        self.assertIsNone(res_nt.t90_ms)

    def test_oled_periodic_scanline_dips_do_not_false_flag_spike_rebound(self) -> None:
        # 65.5 kHz (~15.26 us/sample) falling trace with 0.08 ms OLED refresh dips every 5 ms
        dt_us = 15.26
        n = 6000
        samples = _make_step_trace(
            n=n, dt_us=dt_us, baseline=3250, plateau=90, t_start_ms=30.0, rise_ms=0.1, noise_amp=6
        )
        for t_dip_ms in (5.0, 10.0, 15.0, 20.0, 25.0):
            i0 = int(round((t_dip_ms * 1000.0) / dt_us))
            samples[i0 : i0 + 5] = 2000  # 0.076 ms dip (~40% amplitude)
        res = analyze_waveform(samples, dt_us, stock_latency_ms=30.0)
        self.assertEqual(res.polarity, "falling")
        self.assertNotIn("spike_rebound", res.flags)
        self.assertAlmostEqual(float(res.t50_ms), 30.05, delta=0.15)

    def test_downsample_minmax_preserves_narrow_spike(self) -> None:
        arr = np.zeros(5000, dtype=np.float64)
        arr[1234] = 100.0
        pts = downsample_trace_minmax(arr, 15.0, max_points=400)
        self.assertLessEqual(len(pts), 402)
        self.assertEqual(max(p[1] for p in pts), 100.0)


class TestWaveformPersistenceAndIsolation(unittest.TestCase):
    def _seed_project_and_case(self, db_path: Path) -> tuple[int, int]:
        db.init_db(db_path)
        now = "2026-12-22T12:00:00+00:00"
        with db.get_connection(db_path) as conn:
            pid = int(
                conn.execute(
                    "INSERT INTO project (name, ts_created, ts_last_modified) VALUES (?, ?, ?);",
                    ("Waveform Test Proj", now, now),
                ).lastrowid
            )
            app_id = int(conn.execute("INSERT INTO application (title) VALUES (?);", ("TestApp",)).lastrowid)
            disp_id = int(
                conn.execute(
                    """
                    INSERT INTO display (
                        model, display_panel_type, max_refresh_rate,
                        max_resolution_w, max_resolution_h, vrr_type
                    ) VALUES (?, 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                    """,
                    ("OLED 240",),
                ).lastrowid
            )
            cid = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        project_id, application_id, display_id,
                        tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                    ) VALUES (?, ?, ?, 240, 'OFF', 1, 'IN-PROGRESS');
                    """,
                    (pid, app_id, disp_id),
                ).lastrowid
            )
        return pid, cid

    def test_idempotent_migration_from_pre_waveform_schema(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_wf_mig_") as td:
            db_path = Path(td) / "legacy_v2.db"
            db.init_db(db_path)
            # Simulate an existing pre-waveform v2 DB by dropping sat_osltt_waveform and rebuilding sat_osltt_latency
            with db.get_connection(db_path) as conn:
                conn.execute("DROP TABLE sat_osltt_waveform;")
                conn.execute("DROP VIEW IF EXISTS vw_run_latency_samples;")
                conn.execute("DROP TABLE sat_osltt_latency;")
                conn.execute(
                    """
                    CREATE TABLE sat_osltt_latency (
                        id                        INTEGER PRIMARY KEY AUTOINCREMENT,
                        capture_id                INTEGER NOT NULL REFERENCES hub_capture(id) ON DELETE CASCADE,
                        shot_number               INTEGER NOT NULL,
                        click_time_ms             REAL,
                        processing_latency_ms     REAL,
                        display_latency_ms        REAL,
                        total_system_input_lag_ms REAL NOT NULL,
                        is_excluded               INTEGER NOT NULL DEFAULT 0 CHECK (is_excluded IN (0, 1)),
                        UNIQUE (capture_id, shot_number)
                    );
                    """
                )
                db._refresh_curated_views(conn)

            # Run migrate_db twice to verify idempotency
            db.migrate_db(db_path)
            db.migrate_db(db_path)

            with db.get_connection(db_path) as conn:
                tables = {
                    r["name"]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                    )
                }
                self.assertIn("sat_osltt_waveform", tables)
                lat_cols = {r["name"] for r in conn.execute("PRAGMA table_info(sat_osltt_latency);")}
                for col in ("t10_ms", "t50_ms", "t90_ms", "rise_time_ms", "contrast_adc", "waveform_flags"):
                    self.assertIn(col, lat_cols)
                # Ensure vw_run_latency_samples NEVER references sat_osltt_waveform
                view_sql = str(
                    conn.execute(
                        "SELECT sql FROM sqlite_master WHERE type='view' AND name='vw_run_latency_samples';"
                    ).fetchone()["sql"]
                )
                self.assertNotIn("sat_osltt_waveform", view_sql.lower())

    def test_ingest_recompute_cascade_historical_and_hotpath_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_wf_e2e_") as td:
            db_path = Path(td) / "wf.db"
            pid, cid = self._seed_project_and_case(db_path)
            services.invalidate_summary_cache()

            dt_us = 100.0
            clean_trace = _make_step_trace(
                n=1000, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=20.0, rise_ms=1.0, noise_amp=2
            )
            # Frame-gen shelf trace
            t_ms = np.arange(1000, dtype=np.float64) * 0.1
            shelf_arr = np.full(1000, 100.0)
            shelf_arr[(t_ms >= 15.0) & (t_ms < 22.0)] = 950.0
            shelf_arr[t_ms >= 22.0] = 3100.0
            shelf_trace = shelf_arr.astype(np.int16)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                # 1. Historical OSLTT run (processed CSV only, no waveforms)
                hist_csv = (
                    "Shot Number,Click Time (ms),Processing Latency (ms),Display Latency(ms),Total System Input Lag (ms)\n"
                    "1,0.100,0.0,19.900,20.000\n"
                    "2,0.120,0.0,20.380,20.500\n"
                ).encode("utf-8")
                hist_run_id = services.import_osltt_bytes(cid, hist_csv, "hist-PROCESSED-OSLTT.csv")

                # 2. Direct Serial OSLTT run WITH waveforms
                wf_run_id = services.import_osltt_direct(
                    cid,
                    file_name="direct_wf.csv",
                    file_hash="wf-hash-001",
                    measurements=[
                        {
                            "shot_number": 1,
                            "click_time_ms": 0.1,
                            "processing_latency_ms": 0.0,
                            "display_latency_ms": 20.0,
                            "total_system_input_lag_ms": 20.1,
                            "is_excluded": 0,
                        },
                        {
                            "shot_number": 2,
                            "click_time_ms": 0.1,
                            "processing_latency_ms": 0.0,
                            "display_latency_ms": 15.1,
                            "total_system_input_lag_ms": 15.2,
                            "is_excluded": 0,
                        },
                    ],
                    waveforms=[
                        {"shot_index": 1, "sample_interval_us": dt_us, "samples": clean_trace.tolist()},
                        {"shot_index": 2, "sample_interval_us": dt_us, "samples": shelf_trace.tolist()},
                    ],
                    title="Direct WF Run",
                )

                # Verify hot-path SQL queries NEVER touch sat_osltt_waveform!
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

                services.invalidate_summary_cache()
                with patch.object(services, "get_connection", side_effect=_traced_conn):
                    projects = services.list_projects()
                    cases, _ = services.list_test_cases_with_stats(pid)
                    runs_bundle = services.list_test_runs(cid)

                self.assertEqual(len(projects), 1)
                self.assertEqual(len(cases), 1)
                self.assertFalse(
                    any("sat_osltt_waveform" in q.lower() for q in executed_sql),
                    f"Hot-path query unexpectedly touched sat_osltt_waveform: {[q for q in executed_sql if 'sat_osltt_waveform' in q.lower()]}",
                )

                # Verify graceful historical degradation vs waveform-backed run
                runs_by_id = {r["id"]: r for r in runs_bundle["runs"]}
                self.assertFalse(runs_by_id[hist_run_id]["has_waveforms"])
                self.assertTrue(runs_by_id[wf_run_id]["has_waveforms"])
                self.assertEqual(runs_by_id[wf_run_id]["waveform_flag_count"], 1)

                hist_wf = services.get_run_waveforms(hist_run_id)
                self.assertFalse(hist_wf["has_waveforms"])
                self.assertEqual(hist_wf["shot_count"], 2)
                self.assertAlmostEqual(hist_wf["summary"]["mean_stock_ms"], 20.25, places=2)

                # Verify on-demand waveform bundle & ECharts option builder
                wf_bundle = services.get_run_waveforms(wf_run_id)
                self.assertTrue(wf_bundle["has_waveforms"])
                self.assertEqual(wf_bundle["waveform_count"], 2)
                self.assertEqual(wf_bundle["flagged_count"], 1)
                self.assertIn("prestep_shelf", wf_bundle["shots"][1]["flags"])
                self.assertIn("stock_early_trigger", wf_bundle["shots"][1]["flags"])
                # Stock reading preserved verbatim
                self.assertAlmostEqual(wf_bundle["shots"][1]["stock_ms"], 15.2, places=3)
                self.assertGreater(float(wf_bundle["shots"][1]["t50_ms"]), 21.5)

                # Test Chart Studio END_TO_END_T50 metric basis wiring
                tc = cases[0]
                self.assertIsNotNone(tc["stage_stats"]["END_TO_END"])
                self.assertIsNotNone(tc["stage_stats"]["END_TO_END_T50"])
                t50_gm = extract_metric(tc, "geomean", "END_TO_END_T50")
                stock_gm = extract_metric(tc, "geomean", "END_TO_END")
                self.assertIsNotNone(t50_gm)
                self.assertIsNotNone(stock_gm)
                self.assertGreater(float(t50_gm), float(stock_gm))
                pills = build_omnibus_pills([tc], 1, 3, latency_stage="END_TO_END_T50")
                self.assertTrue(any("50% Rise (t50)" in str(p[0]) for p in pills))

                # Test ECharts overlay option builder (normalized & raw)
                pal = echart_palette(True)
                opt_norm = build_waveform_overlay_option(
                    wf_bundle["shots"],
                    wf_bundle["summary"],
                    pal,
                    y_mode="normalized",
                    selected_shot_id=wf_bundle["shots"][1]["sample_row_id"],
                )
                opt_raw = build_waveform_overlay_option(
                    wf_bundle["shots"], wf_bundle["summary"], pal, y_mode="raw"
                )
                self.assertEqual(opt_norm["yAxis"]["name"], "Normalized Response (%)")
                self.assertEqual(opt_raw["yAxis"]["name"], "Raw Photodiode ADC")

                # Test recompute_run_waveforms restores derived values without touching stock latency
                with db.get_connection(db_path) as conn:
                    conn.execute(
                        "UPDATE sat_osltt_latency SET t50_ms = 999.0, waveform_flags = 'stale';"
                    )
                recomp = services.recompute_run_waveforms(wf_run_id)
                self.assertEqual(recomp["recomputed"], 2)
                self.assertEqual(recomp["flagged"], 1)
                wf_after = services.get_run_waveforms(wf_run_id)
                self.assertAlmostEqual(wf_after["shots"][1]["stock_ms"], 15.2, places=3)
                self.assertLess(float(wf_after["shots"][1]["t50_ms"]), 25.0)
                self.assertIn("prestep_shelf", wf_after["shots"][1]["flags"])

                # Test case-level waveforms loader
                case_wf = services.get_case_waveforms(cid)
                self.assertTrue(case_wf["has_waveforms"])
                self.assertEqual(case_wf["run_count"], 2)
                self.assertEqual(case_wf["waveform_count"], 2)

                # Test ON DELETE CASCADE cleans up sat_osltt_waveform immediately on run discard
                services.delete_test_run(wf_run_id)
                with db.get_connection(db_path) as conn:
                    rem = conn.execute("SELECT COUNT(*) FROM sat_osltt_waveform;").fetchone()[0]
                    self.assertEqual(int(rem), 0)

    def test_raw_osltt_csv_parsing_and_direct_import(self) -> None:
        # Build synthetic 2-shot official RAW-OSLTT.csv
        dt_us = 15.26
        n = 4000
        time_us = int(round(n * dt_us))
        s1 = _make_step_trace(n=n, dt_us=dt_us, baseline=80, plateau=3250, t_start_ms=15.0, rise_ms=0.2, noise_amp=4)
        s2 = _make_step_trace(n=n, dt_us=dt_us, baseline=3250, plateau=80, t_start_ms=18.0, rise_ms=0.2, noise_amp=4)
        line1 = ",".join(["180", "0", str(time_us), str(n), *(str(int(v)) for v in s1)])
        line2 = ",".join(["220", "0", str(time_us), str(n), *(str(int(v)) for v in s2)])
        raw_bytes = (line1 + "\n" + line2 + "\n").encode("utf-8")

        parsed_raw = parse_osltt_raw_csv(raw_bytes, "TC001-LIGHT-001-RAW-OSLTT.csv")
        self.assertEqual(len(parsed_raw), 2)
        self.assertEqual(parsed_raw[0]["click_time_us"], 180)
        self.assertEqual(len(parsed_raw[0]["samples"]), n)

        parsed_auto = parse_osltt_csv(raw_bytes, "TC001-LIGHT-001-RAW-OSLTT.csv")
        self.assertEqual(len(parsed_auto["measurements"]), 2)
        self.assertEqual(len(parsed_auto["waveforms"]), 2)
        self.assertAlmostEqual(parsed_auto["measurements"][0]["total_system_input_lag_ms"], 15.2, delta=0.5)
        self.assertAlmostEqual(parsed_auto["measurements"][1]["total_system_input_lag_ms"], 18.2, delta=0.5)

        # Verify parse_res_line + process_raw_shot carries raw_samples & sample_interval_us
        res_line = f"RES:180,{time_us},{n},0," + ",".join(str(int(v)) for v in s1)
        raw_obj = parse_res_line(res_line)
        self.assertIsNotNone(raw_obj)
        proc = process_raw_shot(raw_obj, shot_number=1)
        self.assertTrue(proc.valid)
        self.assertEqual(len(proc.raw_samples or []), n)
        self.assertAlmostEqual(float(proc.sample_interval_us or 0.0), dt_us, delta=0.05)


if __name__ == "__main__":
    unittest.main()
