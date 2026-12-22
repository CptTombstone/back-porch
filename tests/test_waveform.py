from __future__ import annotations

from pathlib import Path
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
from drivers.osltt_processor import parse_res_line, process_raw_shot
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


def _make_ideal_staircase(
    *,
    multiplier: int,
    t0_ms: float = 50.0,
    frame_period_ms: float = 20.0,
    n: int = 1500,
    dt_us: float = 100.0,
    baseline: int = 100,
    plateau: int = 3100,
) -> np.ndarray:
    """Build an ideal M-multiplier Frame Gen staircase over base frame T after dead time t0."""
    t_ms = np.arange(n, dtype=np.float64) * (dt_us / 1000.0)
    sig = np.full(n, float(baseline), dtype=np.float64)
    step_dt = frame_period_ms / float(multiplier)
    for k in range(1, multiplier):
        lo = t0_ms + k * step_dt
        hi = t0_ms + (k + 1) * step_dt
        sig[(t_ms >= lo) & (t_ms < hi)] = baseline + (k / float(multiplier)) * (plateau - baseline)
    sig[t_ms >= t0_ms + frame_period_ms] = float(plateau)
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
    def test_clean_single_step_native_centroid_and_zero_steps(self) -> None:
        dt_us = 100.0
        samples = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=20.0, rise_ms=0.0, noise_amp=0
        )
        res = analyze_waveform(samples, dt_us, stock_latency_ms=20.0)
        self.assertEqual(res.polarity, "rising")
        self.assertIsNotNone(res.t_centroid_ms)
        self.assertAlmostEqual(float(res.t_centroid_ms), 20.0, delta=0.1)
        self.assertEqual(res.interp_step_count, 0)
        self.assertEqual(res.flags, ())
        self.assertIsNone(res.flags_csv)

    def test_clean_single_step_rising_and_falling_with_noise(self) -> None:
        dt_us = 100.0
        rising = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=20.0, rise_ms=1.0, noise_amp=3
        )
        res_r = analyze_waveform(rising, dt_us, stock_latency_ms=20.1)
        self.assertEqual(res_r.polarity, "rising")
        self.assertAlmostEqual(float(res_r.t10_ms), 20.1, delta=0.15)
        self.assertAlmostEqual(float(res_r.t50_ms), 20.5, delta=0.15)
        self.assertAlmostEqual(float(res_r.t90_ms), 20.9, delta=0.15)
        self.assertAlmostEqual(float(res_r.t_centroid_ms), 20.5, delta=0.15)
        self.assertEqual(res_r.interp_step_count, 0)
        self.assertEqual(res_r.flags, ())

        falling = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=3200, plateau=100, t_start_ms=18.0, rise_ms=1.0, noise_amp=3
        )
        res_f = analyze_waveform(falling, dt_us, stock_latency_ms=18.1)
        self.assertEqual(res_f.polarity, "falling")
        self.assertAlmostEqual(float(res_f.t50_ms), 18.5, delta=0.15)
        self.assertAlmostEqual(float(res_f.t_centroid_ms), 18.5, delta=0.15)
        self.assertEqual(res_f.interp_step_count, 0)
        self.assertEqual(res_f.flags, ())

    def test_ideal_frame_gen_staircases_m2_m4_m6(self) -> None:
        dt_us = 100.0
        t0_ms = 50.0
        frame_T = 20.0
        for mult, expected_steps in ((2, 1), (4, 3), (6, 5)):
            with self.subTest(multiplier=mult):
                samples = _make_ideal_staircase(
                    multiplier=mult, t0_ms=t0_ms, frame_period_ms=frame_T, n=1500, dt_us=dt_us
                )
                expected_centroid = t0_ms + frame_T * (mult + 1) / (2.0 * mult)
                res = analyze_waveform(samples, dt_us, stock_latency_ms=t0_ms + frame_T / mult)
                self.assertIsNotNone(res.t_centroid_ms)
                self.assertAlmostEqual(float(res.t_centroid_ms), expected_centroid, delta=0.15)
                self.assertEqual(res.interp_step_count, expected_steps)
                self.assertEqual(res.flags, ())

    def test_centroid_continuity_vs_t50_cliff(self) -> None:
        dt_us = 100.0
        n = 1000
        t_ms = np.arange(n, dtype=np.float64) * 0.1

        def _x2_with_shelf(shelf_frac: float) -> np.ndarray:
            sig = np.full(n, 100.0)
            sig[(t_ms >= 20.0) & (t_ms < 30.0)] = 100.0 + shelf_frac * 3000.0
            sig[t_ms >= 30.0] = 3100.0
            return np.round(sig).astype(np.int16)

        res_45 = analyze_waveform(_x2_with_shelf(0.45), dt_us)
        res_51 = analyze_waveform(_x2_with_shelf(0.51), dt_us)

        # t50 experiences a ~10 ms discontinuous cliff between 45% and 51% shelf height
        self.assertGreater(abs(float(res_45.t50_ms) - float(res_51.t50_ms)), 9.0)
        # t_centroid shifts smoothly by (0.51 - 0.45) * 10 ms = 0.6 ms with zero cliff!
        centroid_shift = float(res_45.t_centroid_ms) - float(res_51.t_centroid_ms)
        self.assertAlmostEqual(centroid_shift, 0.6, delta=0.12)
        self.assertEqual(res_45.interp_step_count, 1)
        self.assertEqual(res_51.interp_step_count, 1)
        self.assertEqual(res_45.flags, ())
        self.assertEqual(res_51.flags, ())

    def test_oled_post_plateau_refresh_dip_resilience(self) -> None:
        dt_us = 100.0
        n = 1500
        t_ms = np.arange(n, dtype=np.float64) * 0.1
        clean = _make_step_trace(
            n=n, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=25.0, rise_ms=0.5, noise_amp=2, seed=11
        )
        with_dips = clean.copy()
        # Inject periodic -20% brightness dips (0.6 ms wide every 5 ms) after reaching plateau
        for dip_t in np.arange(32.0, 148.0, 5.0):
            mask = (t_ms >= dip_t) & (t_ms < dip_t + 0.6)
            with_dips[mask] = np.round(100 + 0.80 * 3000).astype(np.int16)

        res_clean = analyze_waveform(clean, dt_us)
        res_dips = analyze_waveform(with_dips, dt_us)

        # Plateau stays anchored to ~3100 (no distortion pulling normalized plateau > 100%)
        self.assertAlmostEqual(res_dips.plateau_adc, res_clean.plateau_adc, delta=8.0)
        norm_dips = normalize_waveform(with_dips, res_dips.baseline_adc, res_dips.plateau_adc)
        self.assertLessEqual(float(np.percentile(norm_dips[t_ms >= 30.0], 95)), 101.0)
        # Centroid response time is unaffected by post-plateau dips
        self.assertAlmostEqual(float(res_dips.t_centroid_ms), float(res_clean.t_centroid_ms), delta=0.08)
        self.assertEqual(res_dips.flags, ())

    def test_two_sample_glitch_and_smooth_lcd_ramp(self) -> None:
        dt_us = 100.0
        samples = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=25.0, rise_ms=0.8, noise_amp=2
        )
        samples[50:52] = 3100  # 2-sample glitch
        res = analyze_waveform(samples, dt_us, stock_latency_ms=25.0)
        self.assertAlmostEqual(float(res.t50_ms), 25.4, delta=0.15)
        self.assertEqual(res.flags, ())

        lcd = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=15.0, rise_ms=8.0, noise_amp=2
        )
        res_lcd = analyze_waveform(lcd, dt_us, stock_latency_ms=15.8)
        self.assertEqual(res_lcd.interp_step_count, 0)
        self.assertEqual(res_lcd.flags, ())
        self.assertAlmostEqual(float(res_lcd.t_centroid_ms), 19.0, delta=0.2)

    def test_true_fault_flags_spike_rebound_low_contrast_no_transition(self) -> None:
        dt_us = 100.0
        # 1. Non-monotonic spike_rebound before true transition
        samples = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=25.0, rise_ms=1.0, noise_amp=2
        )
        samples[60:68] = 2350  # 0.8 ms spike to 75% at t=6.0..6.8 ms that drops back to baseline
        res_sr = analyze_waveform(samples, dt_us, stock_latency_ms=6.1)
        self.assertEqual(res_sr.flags, ("spike_rebound",))
        self.assertAlmostEqual(float(res_sr.t50_ms), 25.5, delta=0.2)

        # 2. Low contrast step
        low_c = _make_step_trace(
            n=1000, dt_us=dt_us, baseline=100, plateau=140, t_start_ms=20.0, rise_ms=1.0, noise_amp=1
        )
        res_lc = analyze_waveform(low_c, dt_us)
        self.assertIn("low_contrast", res_lc.flags)

        # 3. Flat noisy trace -> low_contrast + no_transition
        rng = np.random.default_rng(7)
        flat = (100 + rng.integers(-3, 4, size=1000)).astype(np.int16)
        res_nt = analyze_waveform(flat, dt_us)
        self.assertIn("low_contrast", res_nt.flags)
        self.assertIn("no_transition", res_nt.flags)
        self.assertIsNone(res_nt.t_centroid_ms)
        self.assertIsNone(res_nt.t50_ms)

    def test_oled_periodic_scanline_dips_do_not_false_flag_spike_rebound(self) -> None:
        dt_us = 15.26
        n = 6000
        samples = _make_step_trace(
            n=n, dt_us=dt_us, baseline=3250, plateau=90, t_start_ms=30.0, rise_ms=0.1, noise_amp=6
        )
        for t_dip_ms in (5.0, 10.0, 15.0, 20.0, 25.0):
            i0 = int(round((t_dip_ms * 1000.0) / dt_us))
            samples[i0 : i0 + 5] = 2000  # 0.076 ms dip
        res = analyze_waveform(samples, dt_us, stock_latency_ms=30.0)
        self.assertEqual(res.polarity, "falling")
        self.assertEqual(res.flags, ())
        self.assertAlmostEqual(float(res.t_centroid_ms), 30.05, delta=0.15)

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
                for col in (
                    "t10_ms",
                    "t50_ms",
                    "t90_ms",
                    "t_centroid_ms",
                    "rise_time_ms",
                    "interp_step_count",
                    "contrast_adc",
                    "waveform_flags",
                ):
                    self.assertIn(col, lat_cols)
                view_sql = str(
                    conn.execute(
                        "SELECT sql FROM sqlite_master WHERE type='view' AND name='vw_run_latency_samples';"
                    ).fetchone()["sql"]
                )
                self.assertNotIn("sat_osltt_waveform", view_sql.lower())

    def test_ingest_bulk_recompute_cascade_and_hotpath_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_wf_e2e_") as td:
            db_path = Path(td) / "wf.db"
            pid, cid = self._seed_project_and_case(db_path)
            services.invalidate_summary_cache()

            dt_us = 100.0
            clean_trace = _make_step_trace(
                n=1500, dt_us=dt_us, baseline=100, plateau=3100, t_start_ms=50.0, rise_ms=0.5, noise_amp=2
            )
            # Clean monotonic X4 staircase (3 steps, zero fault flags)
            x4_trace = _make_ideal_staircase(multiplier=4, t0_ms=50.0, frame_period_ms=20.0, n=1500, dt_us=dt_us)
            # Faulty trace with a non-monotonic spike_rebound
            fault_trace = clean_trace.copy()
            fault_trace[60:68] = 2400

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                # 1. Historical OSLTT run (processed CSV only, no waveforms)
                hist_csv = (
                    "Shot Number,Click Time (ms),Processing Latency (ms),Display Latency(ms),Total System Input Lag (ms)\n"
                    "1,0.100,0.0,49.900,50.000\n"
                    "2,0.120,0.0,50.380,50.500\n"
                ).encode("utf-8")
                hist_run_id = services.import_osltt_bytes(cid, hist_csv, "hist-PROCESSED-OSLTT.csv")

                # 2. Direct Serial OSLTT run WITH waveforms (clean + X4 staircase + spike fault)
                wf_run_id = services.import_osltt_direct(
                    cid,
                    file_name="direct_wf.csv",
                    file_hash="wf-hash-001",
                    measurements=[
                        {
                            "shot_number": 1,
                            "click_time_ms": 0.1,
                            "processing_latency_ms": 0.0,
                            "display_latency_ms": 50.0,
                            "total_system_input_lag_ms": 50.1,
                            "is_excluded": 0,
                        },
                        {
                            "shot_number": 2,
                            "click_time_ms": 0.1,
                            "processing_latency_ms": 0.0,
                            "display_latency_ms": 55.0,
                            "total_system_input_lag_ms": 55.1,
                            "is_excluded": 0,
                        },
                        {
                            "shot_number": 3,
                            "click_time_ms": 0.1,
                            "processing_latency_ms": 0.0,
                            "display_latency_ms": 6.0,
                            "total_system_input_lag_ms": 6.1,
                            "is_excluded": 0,
                        },
                    ],
                    waveforms=[
                        {"shot_index": 1, "sample_interval_us": dt_us, "samples": clean_trace.tolist()},
                        {"shot_index": 2, "sample_interval_us": dt_us, "samples": x4_trace.tolist()},
                        {"shot_index": 3, "sample_interval_us": dt_us, "samples": fault_trace.tolist()},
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

                # Verify historical vs waveform-backed run (only shot #3 has a real fault; X4 staircase has 0 faults!)
                runs_by_id = {r["id"]: r for r in runs_bundle["runs"]}
                self.assertFalse(runs_by_id[hist_run_id]["has_waveforms"])
                self.assertTrue(runs_by_id[wf_run_id]["has_waveforms"])
                self.assertEqual(runs_by_id[wf_run_id]["waveform_flag_count"], 1)

                wf_bundle = services.get_run_waveforms(wf_run_id)
                self.assertTrue(wf_bundle["has_waveforms"])
                self.assertEqual(wf_bundle["waveform_count"], 3)
                self.assertEqual(wf_bundle["fault_count"], 1)
                # Shot 2 (X4 staircase): 3 steps, 0 fault flags, centroid ~62.6 ms, stock preserved at 55.1 ms
                s2 = wf_bundle["shots"][1]
                self.assertEqual(s2["interp_step_count"], 3)
                self.assertEqual(s2["flags"], [])
                self.assertAlmostEqual(s2["stock_ms"], 55.1, places=3)
                self.assertAlmostEqual(float(s2["t_centroid_ms"]), 62.55, delta=0.2)
                # Shot 3 (spike_rebound): flagged as real fault
                self.assertEqual(wf_bundle["shots"][2]["flags"], ["spike_rebound"])

                # Verify Chart Studio metric bases: END_TO_END_CENTROID, END_TO_END_T50, END_TO_END_T90
                tc = cases[0]
                for stage_key in ("END_TO_END", "END_TO_END_CENTROID", "END_TO_END_T50", "END_TO_END_T90"):
                    self.assertIsNotNone(tc["stage_stats"][stage_key])
                    self.assertIsNotNone(extract_metric(tc, "geomean", stage_key))
                cent_pills = build_omnibus_pills([tc], 1, 3, latency_stage="END_TO_END_CENTROID")
                self.assertTrue(any("Effective / Centroid (OSLTT)" in str(p[0]) for p in cent_pills))
                t90_pills = build_omnibus_pills([tc], 1, 3, latency_stage="END_TO_END_T90")
                self.assertTrue(any("90% Complete (t90)" in str(p[0]) for p in t90_pills))

                # Verify ECharts option builder (with & without optional t50/t90 guides)
                pal = echart_palette(True)
                opt_default = build_waveform_overlay_option(wf_bundle["shots"], wf_bundle["summary"], pal)
                opt_guides = build_waveform_overlay_option(
                    wf_bundle["shots"], wf_bundle["summary"], pal, show_t50_t90=True
                )
                default_guides = opt_default["series"][-1]["markLine"]["data"]
                extra_guides = opt_guides["series"][-1]["markLine"]["data"]
                self.assertTrue(any("Mean Centroid" in str(m.get("label", {}).get("formatter", "")) for m in default_guides))
                self.assertGreater(len(extra_guides), len(default_guides))

                # Test bulk recompute_all_waveforms() restores derived metrics without touching stock latency
                with db.get_connection(db_path) as conn:
                    conn.execute(
                        "UPDATE sat_osltt_latency SET t_centroid_ms = 999.0, interp_step_count = 99, waveform_flags = 'prestep_shelf';"
                    )
                bulk_res = services.recompute_all_waveforms()
                self.assertEqual(bulk_res["captures"], 1)
                self.assertEqual(bulk_res["recomputed"], 3)
                self.assertEqual(bulk_res["faults"], 1)

                wf_after = services.get_run_waveforms(wf_run_id)
                self.assertAlmostEqual(wf_after["shots"][1]["stock_ms"], 55.1, places=3)
                self.assertAlmostEqual(float(wf_after["shots"][1]["t_centroid_ms"]), 62.55, delta=0.2)
                self.assertEqual(wf_after["shots"][1]["interp_step_count"], 3)
                self.assertEqual(wf_after["shots"][1]["flags"], [])

                # Also verify recompute_case_waveforms()
                case_recomp = services.recompute_case_waveforms(cid)
                self.assertEqual(case_recomp["recomputed"], 3)

                # Test ON DELETE CASCADE cleans up sat_osltt_waveform immediately on run discard
                services.delete_test_run(wf_run_id)
                with db.get_connection(db_path) as conn:
                    rem = conn.execute("SELECT COUNT(*) FROM sat_osltt_waveform;").fetchone()[0]
                    self.assertEqual(int(rem), 0)

    def test_raw_osltt_csv_parsing_and_direct_import(self) -> None:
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

        res_line = f"RES:180,{time_us},{n},0," + ",".join(str(int(v)) for v in s1)
        raw_obj = parse_res_line(res_line)
        self.assertIsNotNone(raw_obj)
        proc = process_raw_shot(raw_obj, shot_number=1)
        self.assertTrue(proc.valid)
        self.assertEqual(len(proc.raw_samples or []), n)
        self.assertAlmostEqual(float(proc.sample_interval_us or 0.0), dt_us, delta=0.05)


if __name__ == "__main__":
    unittest.main()
