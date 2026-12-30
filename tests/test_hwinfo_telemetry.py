from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from db import (
    get_compressed_storage_summary,
    get_connection,
    get_hwinfo_storage_stats,
    init_db,
    read_hwinfo_series,
    read_hwinfo_series_bulk,
    read_hwinfo_summaries,
    write_hwinfo_series,
)
from hwinfo_client import (
    HWiNFOAPIError,
    HWiNFOClient,
    HWiNFOTelemetryCollector,
    HWiNFOVersionError,
    build_hwinfo_capture_result,
    make_reading_id,
    parse_read,
    parse_reading_value,
    parse_sdb,
)
from hwinfo_watchlist import (
    aggregate_hwinfo_summaries,
    auto_select_recommended_sensors,
    classify_pin_current_level,
    compute_pin_chart_ceiling,
    extract_12vhpwr_pin_summary,
    extract_hwinfo_device_names,
    extract_promoted_hwinfo_kpis,
    find_12vhpwr_pin_sensor_ids,
    group_and_sort_hwinfo_summaries,
    group_sdb_readings_by_sensor,
    is_thermal_limit_flag,
    shorten_limit_flag_label,
    summarize_hwinfo_limits,
)
from ui.colors import pin_current_palette
from ui.workbench import _telemetry_cells_from_run
from pipeline_overlays import (
    HWINFO_OVERLAY_GROUP,
    HWiNFOProvider,
    build_l2_overlay_series,
    build_l3_overlay_series,
    discover_available_overlays,
    enforce_strip_unit_cap,
    load_overlay_traces,
    partition_overlay_specs,
)
from publish_release import publish_release
from ui.echart_helpers import (
    build_case_framerate_timeline_option,
    build_case_frametime_timeline_option,
    build_run_framerate_scatter_option,
    build_run_frametime_option,
    compute_l2_runs_layout,
    echart_palette,
)


def _sample_sdb_payload() -> dict:
    """Realistic HWiNFO64 /api/sensors/sdb payload exercising all spec edge cases."""
    return {
        "Version": 1,
        "System: ASUS ": {
            "Physical Memory Load": {
                "8": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "%",
                    "Tooltip": "Physical memory usage percentage.",
                }
            },
            "Virtual Memory Committed": {
                "8": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "MB",
                    "Tooltip": "Virtual memory committed.",
                }
            },
            "Hidden Sensor": {
                "8": {
                    "hide": 1,
                    "monitoring": 0,
                    "logging": 0,
                    "Unit": "MB",
                    "Tooltip": "Hidden in HWiNFO UI.",
                }
            },
            "Paused Sensor": {
                "8": {
                    "hide": 0,
                    "monitoring": 0,
                    "logging": 1,
                    "Unit": "MB",
                    "Tooltip": "Paused monitoring in HWiNFO.",
                }
            },
        },
        "CPU [#0]: AMD Ryzen 7 9800X3D": {
            "Core VIDs": {
                "2": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "V",
                    "Tooltip": "Group own voltage value.",
                },
                "Core 0 VID": {
                    "2": {
                        "hide": 0,
                        "monitoring": 1,
                        "logging": 1,
                        "Unit": "V",
                        "Tooltip": "Core 0 VID.",
                    }
                },
            },
            "Average Effective Clock": {
                "6": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "MHz",
                    "Tooltip": "Average effective clock.",
                }
            },
            "Total CPU Usage": {
                "7": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "%",
                    "Tooltip": "Total CPU usage.",
                }
            },
            # Multi-type reading under the exact same reading name
            "Dual Metric": {
                "1": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "°C",
                    "Tooltip": "Temp reading.",
                },
                "7": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "%",
                    "Tooltip": "Usage reading.",
                },
            },
        },
        "CPU [#0]: AMD Ryzen 7 9800X3D: Enhanced": {
            "CPU (Tctl/Tdie)": {
                "1": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "°C",
                    "Tooltip": "CPU die temperature.",
                }
            },
            "CPU Package Power": {
                "5": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "W",
                    "Tooltip": "CPU package power.",
                }
            },
            "Thermal Throttling (HTC)": {
                "8": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "Yes/No",
                    "Tooltip": "CPU HTC thermal throttling flag.",
                }
            },
        },
        "dGPU [#0]: NVIDIA GeForce RTX 5090": {
            "GPU Temperature": {
                "1": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "°C",
                    "Tooltip": "GPU core temp.",
                }
            },
            "GPU Hot Spot Temperature": {
                "1": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "°C",
                    "Tooltip": "GPU hot spot temp.",
                }
            },
            "GPU Power": {
                "5": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "W",
                    "Tooltip": "GPU board power.",
                }
            },
            "GPU Clock": {
                "6": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "MHz",
                    "Tooltip": "GPU core clock.",
                }
            },
            "Performance Limit - Thermal": {
                "8": {
                    "hide": 0,
                    "monitoring": 1,
                    "logging": 1,
                    "Unit": "Yes/No",
                    "Tooltip": "GPU thermal limit flag.",
                }
            },
        },
    }


def _sample_read_payload(
    *,
    ts_ms: float = 1794404589559.047,
    gpu_temp: str = "64.5",
    gpu_power: str = "345.2",
    gpu_clock: str = "2,760.0",
    thermal_limit: str = "No",
) -> dict:
    return {
        "Version": 1,
        "Timestamp RS": "11.11.2026 14:43:09.431",
        "Timestamp": "11.11.2026 14:43:09.559",
        "Timestamp RE": "11.11.2026 14:43:09.590",
        "Timestamp RS ms": ts_ms - 120.0,
        "Timestamp ms": ts_ms,
        "Timestamp RE ms": ts_ms + 30.0,
        "System: ASUS ": {
            "Physical Memory Load": {"8": {"Value": "42.3"}},
            "Virtual Memory Committed": {"8": {"Value": "19,324"}},
        },
        "CPU [#0]: AMD Ryzen 7 9800X3D": {
            "Core VIDs": {
                "2": {"Value": "1.172"},
                "Core 0 VID": {"2": {"Value": "1.185"}},
            },
            "Average Effective Clock": {"6": {"Value": "5,225.4"}},
            "Total CPU Usage": {"7": {"Value": "38.5"}},
            "Dual Metric": {
                "1": {"Value": "55.0"},
                "7": {"Value": "61.0"},
            },
        },
        "CPU [#0]: AMD Ryzen 7 9800X3D: Enhanced": {
            "CPU (Tctl/Tdie)": {"1": {"Value": "68.2"}},
            "CPU Package Power": {"5": {"Value": "84.7"}},
            "Thermal Throttling (HTC)": {"8": {"Value": "No"}},
        },
        "dGPU [#0]: NVIDIA GeForce RTX 5090": {
            "GPU Temperature": {"1": {"Value": gpu_temp}},
            "GPU Hot Spot Temperature": {"1": {"Value": "78.1"}},
            "GPU Power": {"5": {"Value": gpu_power}},
            "GPU Clock": {"6": {"Value": gpu_clock}},
            "Performance Limit - Thermal": {"8": {"Value": thermal_limit}},
        },
    }


class _FakeHTTPResponse:
    def __init__(self, status: int, body: bytes | str, *, will_close: bool = False) -> None:
        self.status = status
        self._body = body.encode("utf-8") if isinstance(body, str) else body
        self.will_close = will_close

    def read(self) -> bytes:
        return self._body


class _FakeHTTPConnection:
    def __init__(self, responder) -> None:
        self._responder = responder
        self.requests: list[tuple[str, str]] = []
        self._next_resp: _FakeHTTPResponse | None = None

    def request(self, method: str, path: str, headers=None) -> None:
        self.requests.append((method, path))
        self._next_resp = self._responder(method, path)

    def getresponse(self) -> _FakeHTTPResponse:
        assert self._next_resp is not None
        return self._next_resp

    def close(self) -> None:
        pass


class TestHWiNFOClientParsingAndValidation(unittest.TestCase):
    def test_parse_sdb_edge_cases_and_auto_select(self) -> None:
        sdb = parse_sdb(_sample_sdb_payload())
        by_id = {r.reading_id: r for r in sdb}

        # Trailing whitespace preserved in raw key / canonical ID, trimmed in display label
        mem_id = make_reading_id("System: ASUS ", "", "Virtual Memory Committed", "8")
        self.assertIn(mem_id, by_id)
        self.assertEqual(by_id[mem_id].raw_sensor, "System: ASUS ")
        self.assertEqual(by_id[mem_id].sensor_label, "System: ASUS")
        self.assertEqual(by_id[mem_id].unit, "MB")
        self.assertTrue(by_id[mem_id].active)

        # Group with both its own value leaf and nested child leaf
        grp_own_id = make_reading_id("CPU [#0]: AMD Ryzen 7 9800X3D", "", "Core VIDs", "2")
        grp_child_id = make_reading_id("CPU [#0]: AMD Ryzen 7 9800X3D", "Core VIDs", "Core 0 VID", "2")
        self.assertIn(grp_own_id, by_id)
        self.assertIn(grp_child_id, by_id)
        self.assertEqual(by_id[grp_child_id].group_path, "Core VIDs")

        # Multi-type reading under the same name
        dual_temp = make_reading_id("CPU [#0]: AMD Ryzen 7 9800X3D", "", "Dual Metric", "1")
        dual_use = make_reading_id("CPU [#0]: AMD Ryzen 7 9800X3D", "", "Dual Metric", "7")
        self.assertEqual(by_id[dual_temp].unit, "°C")
        self.assertEqual(by_id[dual_use].unit, "%")

        # Hidden / unmonitored sensors marked inactive
        hid_id = make_reading_id("System: ASUS ", "", "Hidden Sensor", "8")
        pau_id = make_reading_id("System: ASUS ", "", "Paused Sensor", "8")
        self.assertFalse(by_id[hid_id].active)
        self.assertFalse(by_id[pau_id].active)

        # Auto-select picks high-signal active CPU + GPU + System sensors and excludes hidden/paused
        rec = auto_select_recommended_sensors(sdb)
        self.assertGreaterEqual(len(rec), 9)
        self.assertNotIn(hid_id, rec)
        self.assertNotIn(pau_id, rec)
        self.assertIn(make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "GPU Temperature", "1"), rec)
        self.assertIn(make_reading_id("CPU [#0]: AMD Ryzen 7 9800X3D: Enhanced", "", "CPU (Tctl/Tdie)", "1"), rec)
        self.assertIn(make_reading_id("System: ASUS ", "", "Physical Memory Load", "8"), rec)

        # Search grouping filters active-only by default
        grouped_all = group_sdb_readings_by_sensor(sdb, active_only=True, query="")
        sys_items = dict(grouped_all)["System: ASUS"]
        self.assertEqual(len(sys_items), 2)

    def test_parse_read_commas_flags_and_missing_values(self) -> None:
        snap = parse_read(_sample_read_payload(thermal_limit="Yes"))
        self.assertEqual(snap.version, 1)
        self.assertAlmostEqual(snap.timestamp_ms or 0.0, 1794404589559.047, places=3)

        mem_id = make_reading_id("System: ASUS ", "", "Virtual Memory Committed", "8")
        self.assertEqual(snap.readings[mem_id].value, 19324.0)
        self.assertFalse(snap.readings[mem_id].is_flag)

        clk_id = make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "GPU Clock", "6")
        self.assertEqual(snap.readings[clk_id].value, 2760.0)

        lim_id = make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "Performance Limit - Thermal", "8")
        self.assertEqual(snap.readings[lim_id].value, 1.0)
        self.assertTrue(snap.readings[lim_id].is_flag)

        htc_id = make_reading_id("CPU [#0]: AMD Ryzen 7 9800X3D: Enhanced", "", "Thermal Throttling (HTC)", "8")
        self.assertEqual(snap.readings[htc_id].value, 0.0)
        self.assertTrue(snap.readings[htc_id].is_flag)

        # Unparseable / empty strings fall back to NaN
        val_nan, flag_nan = parse_reading_value("N/A")
        self.assertTrue(math.isnan(val_nan))
        self.assertFalse(flag_nan)

    def test_strict_version_validation_per_endpoint(self) -> None:
        for bad_payload in (
            {"System: ASUS ": {}},
            {"Version": 2},
            {"Version": 0},
            {"Version": "1"},
            {"Version": True},
        ):
            with self.assertRaises(HWiNFOVersionError):
                parse_sdb(bad_payload)
            with self.assertRaises(HWiNFOVersionError):
                parse_read(bad_payload)

    def test_http_error_handling_and_clock_sync(self) -> None:
        # Plain-text 404 & 503 server stopping & JSON 503 error
        for status, body, expected_sub in (
            (404, "404 Not Found", "404 Not Found"),
            (503, "503 server is stopping", "server is stopping"),
            (503, json.dumps({"error": "sensor source unavailable"}), "sensor source unavailable"),
        ):
            client = HWiNFOClient("http://127.0.0.1:8085")
            fake_conn = _FakeHTTPConnection(lambda _m, _p, st=status, b=body: _FakeHTTPResponse(st, b))
            with patch.object(client, "_build_connection", return_value=fake_conn):
                with self.assertRaises(HWiNFOAPIError) as ctx:
                    client.get_read()
                self.assertEqual(ctx.exception.status, status)
                self.assertIn(expected_sub, str(ctx.exception))
                # Strictly read-only GET
                self.assertTrue(all(m == "GET" for m, _ in fake_conn.requests))

        # Clock sync picks minimum-RTT ping sample out of 3
        # Simulate local clock ticks (in seconds):
        # Sample 1: t0=100.000, t3=100.050 (RTT=50ms), server_t=100025 + 100 = 100125ms
        # Sample 2: t0=100.100, t3=100.102 (RTT=2ms),  server_t=100101 + 12.5 = 100113.5ms  <-- min RTT
        # Sample 3: t0=100.200, t3=100.230 (RTT=30ms), server_t=100215 + 80 = 100295ms
        clock_seq = iter([100.000, 100.050, 100.100, 100.102, 100.200, 100.230])
        ping_ts = iter([100125.0, 100113.5, 100295.0])
        client = HWiNFOClient("http://127.0.0.1:8085", clock_fn=lambda: next(clock_seq))
        fake_conn = _FakeHTTPConnection(
            lambda _m, _p: _FakeHTTPResponse(200, json.dumps({"pong": True, "t": next(ping_ts)}))
        )
        with patch.object(client, "_build_connection", return_value=fake_conn):
            sync = client.measure_clock_offset(samples=3)
        self.assertAlmostEqual(sync.rtt_ms, 2.0, places=3)
        self.assertAlmostEqual(sync.offset_ms, 12.5, places=3)
        self.assertEqual(sync.samples, 3)


class TestHWiNFOStoragePollerAndWorkbench(unittest.TestCase):
    def _seed_capture_db(self, db_path: Path) -> dict[str, int]:
        init_db(db_path)
        now = "2026-12-24T12:00:00+00:00"
        with get_connection(db_path) as conn:
            pid = int(
                conn.execute(
                    "INSERT INTO project (name, is_published, ts_created, ts_last_modified) VALUES (?, 1, ?, ?);",
                    ("HWiNFO Test Project", now, now),
                ).lastrowid
            )
            app_id = int(conn.execute("INSERT INTO application (title) VALUES (?);", ("Test Game",)).lastrowid)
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
                        project_id, application_id, display_id,
                        tested_refresh_rate_hz, tested_v_sync_condition, status
                    ) VALUES (?, ?, ?, 240, 'OFF', 'COMPLETED');
                    """,
                    (pid, app_id, disp_id),
                ).lastrowid
            )
            run_id = int(
                conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Run 1', ?);",
                    (tc_id, now),
                ).lastrowid
            )
            cap_id = int(
                conn.execute(
                    """
                    INSERT INTO hub_capture (source_system, file_name, file_hash, captured_at)
                    VALUES ('PRESENTMON', 'run1_pm.csv', 'hash-pm-1', ?);
                    """,
                    (now,),
                ).lastrowid
            )
            conn.execute(
                "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                (run_id, cap_id, now),
            )
        return {"project_id": pid, "case_id": tc_id, "run_id": run_id, "capture_id": cap_id}

    def test_poller_timestamp_dedup_and_codec_storage_cascade(self) -> None:
        sdb_payload = _sample_sdb_payload()
        gpu_temp_id = make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "GPU Temperature", "1")
        gpu_pwr_id = make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "GPU Power", "5")
        gpu_clk_id = make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "GPU Clock", "6")
        gpu_lim_id = make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "Performance Limit - Thermal", "8")

        # Duplicate Timestamp ms twice in a row, then advance 2 seconds, then advance 2 more seconds with throttle=Yes
        t0_epoch_s = 1794404589.0
        read_seq = [
            _sample_read_payload(ts_ms=(t0_epoch_s + 0.5) * 1000.0, gpu_temp="60.0", gpu_power="300.0", thermal_limit="No"),
            _sample_read_payload(ts_ms=(t0_epoch_s + 0.5) * 1000.0, gpu_temp="60.0", gpu_power="300.0", thermal_limit="No"),  # duplicate!
            _sample_read_payload(ts_ms=(t0_epoch_s + 2.5) * 1000.0, gpu_temp="66.0", gpu_power="350.0", thermal_limit="No"),
            _sample_read_payload(ts_ms=(t0_epoch_s + 4.5) * 1000.0, gpu_temp="72.0", gpu_power="380.0", thermal_limit="Yes"),
        ]
        read_idx = {"i": 0}
        done_ev = threading.Event()

        def _fake_responder(method: str, path: str) -> _FakeHTTPResponse:
            assert method == "GET"
            assert "/filter/" not in path and "/logging/" not in path
            if path == "/api/ping":
                return _FakeHTTPResponse(200, json.dumps({"pong": True, "t": t0_epoch_s * 1000.0}))
            if path == "/api/sensors/sdb":
                return _FakeHTTPResponse(200, json.dumps(sdb_payload))
            if path == "/api/sensors/read":
                idx = min(read_idx["i"], len(read_seq) - 1)
                read_idx["i"] += 1
                if read_idx["i"] >= len(read_seq):
                    done_ev.set()
                return _FakeHTTPResponse(200, json.dumps(read_seq[idx]))
            return _FakeHTTPResponse(404, "404 Not Found")

        def _make_client(url: str, vtls: bool, to_s: float) -> HWiNFOClient:
            c = HWiNFOClient(url, verify_tls=vtls, timeout_s=to_s, clock_fn=lambda: t0_epoch_s)
            c._build_connection = lambda: _FakeHTTPConnection(_fake_responder)  # type: ignore[method-assign]
            return c

        collector = HWiNFOTelemetryCollector(client_factory=_make_client, clock_fn=lambda: t0_epoch_s)
        started = collector.start(
            base_url="http://127.0.0.1:8085",
            selected_sensor_ids=[gpu_temp_id, gpu_pwr_id, gpu_clk_id, gpu_lim_id],
            poll_interval_ms=200,
        )
        self.assertTrue(started)
        collector.rebase_t0(t0_epoch_s)
        done_ev.wait(timeout=3.0)
        res = collector.stop(timeout_s=2.0, discard=False, anchor_epoch_s=t0_epoch_s)

        self.assertIsNotNone(res)
        assert res is not None
        # 4 polls with 1 duplicate timestamp -> exactly 3 stored ticks!
        self.assertEqual(res.sample_count, 3)
        np.testing.assert_allclose(res.columns["elapsed_s"], [0.5, 2.5, 4.5], atol=1e-3)
        self.assertTrue(res.summary["any_tripped"])
        self.assertIn("Performance Limit - Thermal", res.summary["tripped_labels"])

        # Round-trip SQLite storage + summary_json + storage stats + release ZIP + ON DELETE CASCADE
        with tempfile.TemporaryDirectory(prefix="bp_hwinfo_test_") as tmp_dir:
            root = Path(tmp_dir)
            db_path = root / "test.db"
            ids = self._seed_capture_db(db_path)
            cap_id = ids["capture_id"]

            with get_connection(db_path) as conn:
                n_written = write_hwinfo_series(
                    conn,
                    cap_id,
                    res.columns,
                    sensor_meta=res.sensor_meta,
                    summary=res.summary,
                )
                self.assertEqual(n_written, 3)

                rec = read_hwinfo_series(conn, cap_id)
                self.assertIsNotNone(rec)
                assert rec is not None
                self.assertEqual(rec["sample_count"], 3)
                self.assertEqual(rec["columns"]["elapsed_s"].dtype, np.dtype("<f8"))
                self.assertEqual(rec["columns"]["s0"].dtype, np.dtype("<f4"))
                np.testing.assert_allclose(rec["columns"]["s0"], [60.0, 66.0, 72.0], atol=1e-3)

                # Bulk read selecting by canonical sensor ID
                bulk = read_hwinfo_series_bulk(conn, [cap_id], columns=["elapsed_s", gpu_pwr_id])
                self.assertIn(cap_id, bulk)
                np.testing.assert_allclose(bulk[cap_id]["columns"]["s1"], [300.0, 350.0, 380.0], atol=1e-3)

                # Metadata-only summary read + pooling
                sums = read_hwinfo_summaries(conn, [cap_id])
                self.assertIn(cap_id, sums)
                self.assertTrue(sums[cap_id]["any_tripped"])
                pooled = aggregate_hwinfo_summaries([sums[cap_id], sums[cap_id]])
                self.assertIsNotNone(pooled)
                assert pooled is not None
                self.assertEqual(pooled["capture_count"], 2)
                self.assertTrue(pooled["any_tripped"])

                # Storage stats & compressed storage summary
                hw_stats = get_hwinfo_storage_stats(conn)
                self.assertEqual(hw_stats["hwinfo_captures"], 1)
                self.assertEqual(hw_stats["hwinfo_ticks"], 3)
                self.assertGreater(hw_stats["hwinfo_bytes"], 0)

                comp_sum = get_compressed_storage_summary(conn)
                self.assertEqual(comp_sum["hwinfo_captures"], 1)
                self.assertEqual(comp_sum["hwinfo_ticks"], 3)
                self.assertEqual(comp_sum["hwinfo_bytes"], hw_stats["hwinfo_bytes"])

            # Publish release ZIP preserves sat_hwinfo_series for published project
            out_zip = root / "rel.zip"
            publish_release(
                "hwinfo-rel",
                db_path=db_path,
                settings_path=root / "none.json",
                out_zip=out_zip,
                include_raw_captures=False,
            )
            self.assertTrue(out_zip.is_file())
            with zipfile.ZipFile(out_zip, "r") as zf:
                snap_bytes = zf.read("back_porch.db")
            snap_path = root / "snap_check.db"
            snap_path.write_bytes(snap_bytes)
            with get_connection(snap_path) as sconn:
                self.assertEqual(get_hwinfo_storage_stats(sconn)["hwinfo_captures"], 1)

            # ON DELETE CASCADE removes sat_hwinfo_series when hub_capture is deleted
            with get_connection(db_path) as conn:
                conn.execute("DELETE FROM lnk_run_capture WHERE capture_id = ?;", (cap_id,))
                conn.execute("DELETE FROM hub_capture WHERE id = ?;", (cap_id,))
                self.assertIsNone(read_hwinfo_series(conn, cap_id))
                self.assertEqual(get_hwinfo_storage_stats(conn)["hwinfo_captures"], 0)

    def test_provider_unit_cap_and_echarts_single_vs_dual_grid(self) -> None:
        sdb = parse_sdb(_sample_sdb_payload())
        sdb_by_id = {r.reading_id: r for r in sdb}
        gpu_temp_id = make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "GPU Temperature", "1")
        cpu_temp_id = make_reading_id("CPU [#0]: AMD Ryzen 7 9800X3D: Enhanced", "", "CPU (Tctl/Tdie)", "1")
        gpu_pwr_id = make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "GPU Power", "5")
        gpu_clk_id = make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "GPU Clock", "6")
        gpu_lim_id = make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090", "", "Performance Limit - Thermal", "8")

        t0_s = 1794404589.0
        ticks = [
            (
                (t0_s + dt) * 1000.0,
                {
                    gpu_temp_id: (60.0 + dt * 2.0, False),
                    cpu_temp_id: (65.0 + dt * 1.5, False),
                    gpu_pwr_id: (300.0 + dt * 10.0, False),
                    gpu_clk_id: (2700.0 + dt * 5.0, False),
                    gpu_lim_id: (1.0 if dt >= 3.0 else 0.0, True),
                },
            )
            for dt in (0.0, 1.0, 2.0, 3.0, 4.0)
        ]
        res = build_hwinfo_capture_result(
            ticks,
            selected_sensor_ids=[gpu_temp_id, cpu_temp_id, gpu_pwr_id, gpu_clk_id, gpu_lim_id],
            sdb_by_id=sdb_by_id,
            anchor_epoch_s=t0_s,
            clock_offset_ms=0.0,
        )
        assert res is not None

        with tempfile.TemporaryDirectory(prefix="bp_hwinfo_ov_") as tmp_dir:
            db_path = Path(tmp_dir) / "ov.db"
            ids = self._seed_capture_db(db_path)
            cap_id = ids["capture_id"]
            with get_connection(db_path) as conn:
                write_hwinfo_series(
                    conn,
                    cap_id,
                    res.columns,
                    sensor_meta=res.sensor_meta,
                    summary=res.summary,
                )

                # 1. Discover via HWiNFOProvider: render_target="strip", default_enabled=False
                channels = discover_available_overlays([cap_id], conn=conn)
                hw_chs = [ch for ch in channels if ch.group == HWINFO_OVERLAY_GROUP]
                self.assertEqual(len(hw_chs), 5)
                for ch in hw_chs:
                    self.assertEqual(ch.render_target, "strip")
                    self.assertFalse(ch.default_enabled)
                    self.assertFalse(ch.supports_time_sync)

                # 2. Enforce 2-unit cap: 2x °C + 1x W allowed, 3rd unit (MHz) rejected!
                ch_gpu_t = f"hwinfo.{gpu_temp_id}"
                ch_cpu_t = f"hwinfo.{cpu_temp_id}"
                ch_gpu_p = f"hwinfo.{gpu_pwr_id}"
                ch_gpu_c = f"hwinfo.{gpu_clk_id}"
                ch_gpu_l = f"hwinfo.{gpu_lim_id}"
                accepted, units = enforce_strip_unit_cap(
                    hw_chs,
                    [ch_gpu_t, ch_cpu_t, ch_gpu_p, ch_gpu_c],
                    max_units=2,
                )
                self.assertEqual(accepted, [ch_gpu_t, ch_cpu_t, ch_gpu_p])
                self.assertEqual(units, ["°C", "W"])

                # 3. Load traces via registry & verify native units preserved even in Framerate mode
                loaded_chs, traces, _sync = load_overlay_traces(
                    [cap_id],
                    [ch_gpu_t, ch_gpu_p, ch_gpu_c],  # 3rd unit auto-capped
                    conn=conn,
                )
                self.assertEqual([c.id for c in loaded_chs], [ch_gpu_t, ch_gpu_p])

                # Synthetic L2/L3 frametime samples (4s @ 100 FPS = 400 frames)
                ft_arr = np.full(400, 10.0, dtype=np.float64)
                el_arr = np.cumsum(ft_arr) / 1000.0
                fps_samples = [
                    {"frametime_ms": 10.0, "fps": 100.0, "timestamp_s": float(el_arr[i])}
                    for i in range(400)
                ]
                run_dict = {
                    "id": ids["run_id"],
                    "title": "Run 1",
                    "captures": [{"id": cap_id}],
                    "frametime_array": ft_arr,
                    "frametime_elapsed_s": el_arr,
                }
                runs_with_fps = [(0, run_dict, fps_samples)]
                layout, _ = compute_l2_runs_layout(runs_with_fps)

                l2_specs = build_l2_overlay_series(layout, loaded_chs, traces, mode="framerate")
                l2_prim, l2_strip = partition_overlay_specs(l2_specs)
                self.assertEqual(l2_prim, [])
                self.assertEqual(len(l2_strip), 2)
                self.assertEqual(l2_strip[0]["unit"], "°C")
                self.assertEqual(l2_strip[1]["unit"], "W")

                l3_specs = build_l3_overlay_series([cap_id], loaded_chs, traces, mode="framerate", run_duration_s=4.0)
                l3_prim, l3_strip = partition_overlay_specs(l3_specs)
                self.assertEqual(l3_prim, [])
                self.assertEqual(len(l3_strip), 2)
                self.assertEqual(l3_strip[0]["unit"], "°C")

                # 4. ECharts single-grid (0 strip channels) vs linked dual-grid (1+ strip channels)
                pal = echart_palette(dark=True)
                agg_stats = {"avg_fps": 100.0, "avg_ft_ms": 10.0, "p99_ft_ms": 11.0}

                # 0 strip traces -> exact v3.2.0 single-grid layout
                for single_opt in (
                    build_case_frametime_timeline_option(runs_with_fps, agg_stats, pal, strip_traces=[]),
                    build_case_framerate_timeline_option(runs_with_fps, agg_stats, pal, strip_traces=[]),
                    build_run_frametime_option(fps_samples, agg_stats, pal, frametime_array=ft_arr, frametime_elapsed_s=el_arr, strip_traces=[]),
                    build_run_framerate_scatter_option(fps_samples, agg_stats, pal, frametime_array=ft_arr, frametime_elapsed_s=el_arr, strip_traces=[]),
                ):
                    self.assertIsInstance(single_opt["grid"], dict)
                    self.assertIsInstance(single_opt["xAxis"], dict)
                    self.assertIsInstance(single_opt["yAxis"], dict)
                    self.assertNotIn("dataZoom", single_opt)
                    self.assertNotIn("axisPointer", single_opt)

                # 1-unit strip -> grid length 2, yAxis length 2 (main + left strip), linked crosshair + dataZoom
                opt_1u = build_case_frametime_timeline_option(
                    runs_with_fps, agg_stats, pal, strip_traces=[l2_strip[0]]
                )
                self.assertIsInstance(opt_1u["grid"], list)
                self.assertEqual(len(opt_1u["grid"]), 2)
                self.assertEqual(len(opt_1u["xAxis"]), 2)
                self.assertFalse(opt_1u["xAxis"][0]["axisLabel"]["show"])
                self.assertEqual(len(opt_1u["yAxis"]), 2)
                self.assertEqual(opt_1u["yAxis"][1]["name"], "°C")
                self.assertEqual(opt_1u["axisPointer"]["link"], [{"xAxisIndex": "all"}])
                self.assertIs(opt_1u["axisPointer"].get("animation"), False)
                self.assertTrue(all(dz["xAxisIndex"] == [0, 1] for dz in opt_1u["dataZoom"]))

                # 2-unit strip on L2 Framerate & L3 Frametime/Framerate -> yAxis length 3 (left + right)
                for dual_opt in (
                    build_case_framerate_timeline_option(runs_with_fps, agg_stats, pal, strip_traces=l2_strip),
                    build_run_frametime_option(fps_samples, agg_stats, pal, frametime_array=ft_arr, frametime_elapsed_s=el_arr, strip_traces=l3_strip),
                    build_run_framerate_scatter_option(fps_samples, agg_stats, pal, frametime_array=ft_arr, frametime_elapsed_s=el_arr, strip_traces=l3_strip),
                ):
                    self.assertEqual(len(dual_opt["grid"]), 2)
                    self.assertEqual(len(dual_opt["xAxis"]), 2)
                    self.assertEqual(len(dual_opt["yAxis"]), 3)
                    self.assertEqual(dual_opt["yAxis"][1]["position"], "left")
                    self.assertEqual(dual_opt["yAxis"][2]["position"], "right")
                    self.assertEqual(dual_opt["axisPointer"]["link"], [{"xAxisIndex": "all"}])
                    self.assertIs(dual_opt["axisPointer"].get("animation"), False)
                    self.assertTrue(all(dz["xAxisIndex"] == [0, 1] for dz in dual_opt["dataZoom"]))

                # Flag channel renders stepped with areaStyle
                flag_chs, flag_traces, _ = load_overlay_traces([cap_id], [ch_gpu_l], conn=conn)
                flag_specs = build_l3_overlay_series([cap_id], flag_chs, flag_traces, mode="frametime", run_duration_s=4.0)
                _, flag_strip = partition_overlay_specs(flag_specs)
                opt_flag = build_run_frametime_option(
                    fps_samples, agg_stats, pal, frametime_array=ft_arr, frametime_elapsed_s=el_arr, strip_traces=flag_strip
                )
                flag_series = opt_flag["series"][-1]
                self.assertEqual(flag_series.get("step"), "end")
                self.assertIn("areaStyle", flag_series)
                self.assertEqual(opt_flag["yAxis"][1]["name"], "Flag")


class Test12VHPWRPinCurrentSummaryAndCoolant(unittest.TestCase):
    def _make_it8915_summary(
        self,
        pin_avgs: list[float],
        pin_maxs: list[float],
        *,
        total_power_w: float | None = 540.0,
        pin_voltages: list[float] | None = None,
        connector_temp_c: float | None = None,
        pin_count: int = 6,
        shuffled: bool = False,
    ) -> dict:
        grp = "dGPU [#0]: NVIDIA GeForce RTX 5090: ASUS ROG ASTRAL GeForce RTX 5090 OC: ITE IT8915FN"
        order = [3, 1, 6, 2, 5, 4] if shuffled else list(range(1, 7))
        sensors = []
        for idx in order[:pin_count]:
            sensors.append(
                {
                    "id": f"{grp}||GPU 12VHPWR Connector Currents||GPU 12VHPWR Pin{idx} Current||4",
                    "label": f"GPU 12VHPWR Pin{idx} Current",
                    "group": grp,
                    "sub_group": "GPU 12VHPWR Connector Currents",
                    "unit": "A",
                    "type_key": "4",
                    "is_flag": False,
                    "avg": pin_avgs[idx - 1],
                    "min": max(0.0, pin_avgs[idx - 1] - 0.5),
                    "max": pin_maxs[idx - 1],
                    "tripped": False,
                }
            )
        if pin_voltages is not None:
            for idx in range(1, pin_count + 1):
                sensors.append(
                    {
                        "id": f"{grp}||GPU 12VHPWR Connector Voltages||GPU 12VHPWR Pin{idx} Voltage||2",
                        "label": f"GPU 12VHPWR Pin{idx} Voltage",
                        "group": grp,
                        "sub_group": "GPU 12VHPWR Connector Voltages",
                        "unit": "V",
                        "type_key": "2",
                        "is_flag": False,
                        "avg": pin_voltages[idx - 1],
                        "min": pin_voltages[idx - 1],
                        "max": pin_voltages[idx - 1],
                        "tripped": False,
                    }
                )
        if total_power_w is not None:
            sensors.append(
                {
                    "id": f"{grp}||||GPU 12VHPWR Connector Total Power||5",
                    "label": "GPU 12VHPWR Connector Total Power",
                    "group": grp,
                    "sub_group": "",
                    "unit": "W",
                    "type_key": "5",
                    "is_flag": False,
                    "avg": total_power_w,
                    "min": total_power_w - 20.0,
                    "max": total_power_w + 15.0,
                    "tripped": False,
                }
            )
        if connector_temp_c is not None:
            sensors.append(
                {
                    "id": f"{grp}||||12VHPWR Connector Temperature||1",
                    "label": "12VHPWR Connector Temperature",
                    "group": grp,
                    "sub_group": "",
                    "unit": "°C",
                    "type_key": "1",
                    "is_flag": False,
                    "avg": connector_temp_c,
                    "min": connector_temp_c - 2.0,
                    "max": connector_temp_c + 3.0,
                    "tripped": False,
                }
            )
        return {"sample_count": 20, "any_tripped": False, "tripped_labels": [], "sensors": sensors}

    def test_pin_detection_ordering_and_graceful_none_when_incomplete(self) -> None:
        # Fewer than 6 pins -> None cleanly
        incomplete = self._make_it8915_summary(
            [7.0, 7.1, 7.2, 7.3, 7.4, 7.5],
            [7.5, 7.6, 7.7, 7.8, 7.9, 8.0],
            pin_count=5,
        )
        self.assertIsNone(extract_12vhpwr_pin_summary(incomplete))
        self.assertIsNone(extract_12vhpwr_pin_summary(None))
        self.assertIsNone(extract_12vhpwr_pin_summary([]))

        # Shuffled Pin 1..6 ITE IT8915FN inputs -> strictly ordered P1..P6
        shuffled = self._make_it8915_summary(
            [6.2, 7.8, 6.5, 7.1, 6.8, 7.0],
            [6.8, 8.5, 7.0, 7.6, 7.2, 7.5],
            total_power_w=496.8,
            connector_temp_c=46.5,
            shuffled=True,
        )
        res = extract_12vhpwr_pin_summary(shuffled)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual([p["pin"] for p in res["pins"]], [1, 2, 3, 4, 5, 6])
        self.assertEqual([p["short_label"] for p in res["pins"]], ["P1", "P2", "P3", "P4", "P5", "P6"])
        self.assertEqual(res["source_device"], "ITE IT8915FN")
        self.assertAlmostEqual(res["total_power_w"], 496.8, places=1)
        self.assertAlmostEqual(res["connector_temp_c"], 46.5, places=1)
        self.assertAlmostEqual(res["peak_pin_a"], 8.5, places=2)
        self.assertEqual(res["peak_pin_index"], 2)
        self.assertAlmostEqual(res["imbalance_delta_a"], 1.6, places=2)
        self.assertTrue(res["imbalance_warn"])
        self.assertEqual(res["y_max_a"], 10.0)

        # Fallback total connector watts = sum(pin_avgs) * avg_pin_voltage when no total power sensor exists
        no_total_w = self._make_it8915_summary(
            [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            [5.5, 5.5, 5.5, 5.5, 5.5, 5.5],
            total_power_w=None,
            pin_voltages=[12.0, 12.0, 12.0, 12.0, 12.0, 12.0],
        )
        res_fb = extract_12vhpwr_pin_summary(no_total_w)
        assert res_fb is not None
        self.assertAlmostEqual(res_fb["total_power_w"], 360.0, places=1)

    def test_multi_run_pooled_pin_stats_thresholds_and_ceiling_expansion(self) -> None:
        run1 = self._make_it8915_summary(
            [7.0, 8.2, 6.8, 7.4, 7.6, 8.0],
            [7.8, 9.0, 7.5, 8.1, 8.2, 8.8],
            total_power_w=540.0,
        )
        run2 = self._make_it8915_summary(
            [7.4, 8.6, 6.4, 7.6, 7.8, 8.4],
            [8.2, 10.4, 7.2, 8.3, 8.5, 9.3],
            total_power_w=560.0,
        )
        pooled = extract_12vhpwr_pin_summary([run1, run2])
        self.assertIsNotNone(pooled)
        assert pooled is not None

        # P2 avg = (8.2 + 8.6)/2 = 8.4, max = max(9.0, 10.4) = 10.4
        # P3 avg = (6.8 + 6.4)/2 = 6.6, max = max(7.5, 7.2) = 7.5
        p_by_num = {p["pin"]: p for p in pooled["pins"]}
        self.assertAlmostEqual(p_by_num[2]["avg_a"], 8.4, places=2)
        self.assertAlmostEqual(p_by_num[2]["max_a"], 10.4, places=2)
        self.assertAlmostEqual(p_by_num[3]["avg_a"], 6.6, places=2)
        self.assertAlmostEqual(p_by_num[3]["max_a"], 7.5, places=2)
        self.assertAlmostEqual(pooled["peak_pin_a"], 10.4, places=2)
        self.assertEqual(pooled["peak_pin_index"], 2)
        self.assertAlmostEqual(pooled["imbalance_delta_a"], 1.8, places=2)  # 8.4 - 6.6
        self.assertTrue(pooled["imbalance_warn"])
        self.assertAlmostEqual(pooled["total_power_w"], 550.0, places=1)

        # Dynamic Y-ceiling expansion above 10 A: ceil(10.4 + 1) = 12.0 A
        self.assertEqual(pooled["y_max_a"], 12.0)
        self.assertEqual(compute_pin_chart_ceiling(9.8), 10.0)
        self.assertEqual(compute_pin_chart_ceiling(10.0), 10.0)
        self.assertEqual(compute_pin_chart_ceiling(10.01), 12.0)
        self.assertEqual(compute_pin_chart_ceiling(11.3), 13.0)

        # Threshold classification (<8.0A cool, 8.0-9.1A warn, >=9.2A danger)
        self.assertEqual(classify_pin_current_level(0.72), "cool")
        self.assertEqual(classify_pin_current_level(7.99), "cool")
        self.assertEqual(classify_pin_current_level(8.0), "warn")
        self.assertEqual(classify_pin_current_level(9.19), "warn")
        self.assertEqual(classify_pin_current_level(9.2), "danger")
        self.assertEqual(classify_pin_current_level(10.4), "danger")

        self.assertEqual(p_by_num[3]["level"], "cool")    # max 7.5 A
        self.assertEqual(p_by_num[1]["level"], "warn")    # max 8.2 A
        self.assertEqual(p_by_num[6]["level"], "danger")  # max 9.3 A
        self.assertEqual(p_by_num[2]["level"], "danger")  # max 10.4 A
        self.assertEqual(pooled["peak_level"], "danger")

        # Centralized palette exists for dark & light modes
        for dm in (True, False):
            pal = pin_current_palette(dark_mode=dm)
            self.assertTrue(all(k in pal for k in ("cool", "warn", "danger", "limit", "peak_tick", "track")))

    def test_auto_select_includes_12vhpwr_pins_and_coolant_when_active(self) -> None:
        sdb_raw = _sample_sdb_payload()
        sdb_raw["ASUS EC: ASUS "] = {
            "Water Out T Sensor": {"1": {"hide": 0, "monitoring": 1, "logging": 1, "Unit": "°C", "Tooltip": "Water out temp"}},
            "Flow Rate": {"8": {"hide": 0, "monitoring": 1, "logging": 1, "Unit": "l/m", "Tooltip": "Coolant flow rate"}},
        }
        sdb_raw["dGPU [#0]: NVIDIA GeForce RTX 5090: ITE IT8915FN"] = {
            "GPU 12VHPWR Connector Currents": {
                f"GPU 12VHPWR Pin{i} Current": {
                    "4": {"hide": 0, "monitoring": 1, "logging": 1, "Unit": "A", "Tooltip": f"Pin {i}"}
                }
                for i in range(1, 7)
            },
            "GPU 12VHPWR Connector Total Power": {
                "5": {"hide": 0, "monitoring": 1, "logging": 1, "Unit": "W", "Tooltip": "Total connector watts"}
            },
        }
        sdb = parse_sdb(sdb_raw)
        pin_ids = find_12vhpwr_pin_sensor_ids(sdb)
        self.assertEqual(len(pin_ids), 6)

        rec = auto_select_recommended_sensors(sdb)
        for pid in pin_ids:
            self.assertIn(pid, rec)
        self.assertIn(
            make_reading_id("dGPU [#0]: NVIDIA GeForce RTX 5090: ITE IT8915FN", "", "GPU 12VHPWR Connector Total Power", "5"),
            rec,
        )
        self.assertIn(make_reading_id("ASUS EC: ASUS ", "", "Water Out T Sensor", "1"), rec)
        self.assertIn(make_reading_id("ASUS EC: ASUS ", "", "Flow Rate", "8"), rec)

    def test_promoted_kpis_logical_sorting_and_virtual_memory_exclusion(self) -> None:
        # 1. Auto-Select Recommended excludes Virtual Memory & Page File clutter, keeps Physical Memory Used & Load
        sdb_raw = _sample_sdb_payload()
        sdb_raw["System: ASUS "]["Physical Memory Used"] = {
            "8": {"hide": 0, "monitoring": 1, "logging": 1, "Unit": "MB", "Tooltip": "Physical RAM used"}
        }
        sdb_raw["System: ASUS "]["Virtual Memory Available"] = {
            "8": {"hide": 0, "monitoring": 1, "logging": 1, "Unit": "MB", "Tooltip": "Virt avail"}
        }
        sdb_raw["System: ASUS "]["Virtual Memory Load"] = {
            "8": {"hide": 0, "monitoring": 1, "logging": 1, "Unit": "%", "Tooltip": "Virt load"}
        }
        sdb_raw["System: ASUS "]["Page File Usage"] = {
            "8": {"hide": 0, "monitoring": 1, "logging": 1, "Unit": "%", "Tooltip": "Page file"}
        }
        sdb = parse_sdb(sdb_raw)
        rec = auto_select_recommended_sensors(sdb)
        rec_labels = {r.reading_label for r in sdb if r.reading_id in set(rec)}
        self.assertIn("Physical Memory Used", rec_labels)
        self.assertIn("Physical Memory Load", rec_labels)
        for noisy in ("Virtual Memory Committed", "Virtual Memory Available", "Virtual Memory Load", "Page File Usage"):
            self.assertNotIn(noisy, rec_labels)

        # 2. Promoted KPIs extract CPU/GPU/RAM(MB->GB)/Coolant and return None cleanly when absent
        empty_kpis = extract_promoted_hwinfo_kpis(None)
        self.assertTrue(all(v is None for v in empty_kpis.values()))

        summary = {
            "sample_count": 30,
            "any_tripped": False,
            "tripped_labels": [],
            "sensors": [
                # Deliberately put Virtual Memory & Page File FIRST (like raw HWiNFO SDB)
                {"id": "vm1", "label": "Virtual Memory Committed", "group": "System: ASUS", "unit": "MB", "type_key": "8", "is_flag": False, "min": 20000, "avg": 22000, "max": 24000},
                {"id": "pf1", "label": "Page File Usage", "group": "System: ASUS", "unit": "%", "type_key": "8", "is_flag": False, "min": 2.0, "avg": 2.5, "max": 3.0},
                {"id": "ram_u", "label": "Physical Memory Used", "group": "System: ASUS", "unit": "MB", "type_key": "8", "is_flag": False, "min": 40960.0, "avg": 43827.2, "max": 45056.0},
                {"id": "ram_l", "label": "Physical Memory Load", "group": "System: ASUS", "unit": "%", "type_key": "8", "is_flag": False, "min": 60.0, "avg": 66.8, "max": 70.0},
                {"id": "wt", "label": "Water Out T Sensor", "group": "ASUS EC: ASUS", "unit": "°C", "type_key": "1", "is_flag": False, "min": 29.0, "avg": 31.2, "max": 32.0},
                {"id": "fl", "label": "Flow Rate", "group": "ASUS EC: ASUS", "unit": "l/m", "type_key": "8", "is_flag": False, "min": 6.4, "avg": 6.55, "max": 6.6},
                {"id": "gpu_t", "label": "GPU Temperature", "group": "dGPU [#0]: NVIDIA GeForce RTX 5090", "unit": "°C", "type_key": "1", "is_flag": False, "min": 58.0, "avg": 64.5, "max": 68.0},
                {"id": "gpu_hs", "label": "GPU Hot Spot Temperature", "group": "dGPU [#0]: NVIDIA GeForce RTX 5090", "unit": "°C", "type_key": "1", "is_flag": False, "min": 66.0, "avg": 71.3, "max": 76.0},
                {"id": "cpu_t", "label": "CPU (Tctl/Tdie)", "group": "CPU [#0]: AMD Ryzen 7 9800X3D: Enhanced", "unit": "°C", "type_key": "1", "is_flag": False, "min": 55.0, "avg": 64.2, "max": 72.1},
                {"id": "cpu_p", "label": "CPU Package Power", "group": "CPU [#0]: AMD Ryzen 7 9800X3D: Enhanced", "unit": "W", "type_key": "5", "is_flag": False, "min": 95.0, "avg": 125.4, "max": 142.0},
                {"id": "cpu_c", "label": "Average Effective Clock", "group": "CPU [#0]: AMD Ryzen 7 9800X3D", "unit": "MHz", "type_key": "6", "is_flag": False, "min": 4950.0, "avg": 5120.0, "max": 5225.0},
                {"id": "flag1", "label": "Thermal Throttling (HTC)", "group": "CPU [#0]: AMD Ryzen 7 9800X3D: Enhanced", "unit": "Yes/No", "type_key": "8", "is_flag": True, "min": 0.0, "avg": 0.0, "max": 0.0, "tripped": False},
                {"id": "mobo1", "label": "VRM Temp", "group": "ASUS ROG CROSSHAIR X670E HERO (Nuvoton NCT6799D)", "unit": "°C", "type_key": "1", "is_flag": False, "min": 40.0, "avg": 42.0, "max": 44.0},
            ],
        }
        kpis = extract_promoted_hwinfo_kpis(summary)
        self.assertAlmostEqual(kpis["cpu_temp_c"] or 0.0, 64.2, places=1)
        self.assertAlmostEqual(kpis["cpu_power_w"] or 0.0, 125.4, places=1)
        self.assertAlmostEqual(kpis["cpu_eff_clock_mhz"] or 0.0, 5120.0, places=1)
        self.assertAlmostEqual(kpis["gpu_hotspot_c"] or 0.0, 71.3, places=1)
        self.assertAlmostEqual(kpis["ram_used_gb"] or 0.0, 42.8, places=1)
        self.assertAlmostEqual(kpis["ram_load_pct"] or 0.0, 66.8, places=1)
        self.assertAlmostEqual(kpis["water_temp_c"] or 0.0, 31.2, places=1)
        self.assertAlmostEqual(kpis["flow_rate_lpm"] or 0.0, 6.55, places=2)

        # Flow rate in L/h converts cleanly to L/m
        lh_kpis = extract_promoted_hwinfo_kpis(
            {"sensors": [{"label": "Flow Rate", "group": "Aquacomputer", "unit": "L/h", "type_key": "8", "avg": 300.0}]}
        )
        self.assertAlmostEqual(lh_kpis["flow_rate_lpm"] or 0.0, 5.0, places=2)

        # 3. Logical domain sorting puts CPU & GPU strictly before Cooling & Memory, and Physical RAM before Virtual/Page File
        grouped = group_and_sort_hwinfo_summaries(summary)
        cats = [c for c, _ in grouped]
        self.assertEqual(cats, ["CPU", "GPU", "Cooling", "Memory", "Throttle & Flags", "Other"])
        mem_labels = [it["label"] for it in dict(grouped)["Memory"]]
        self.assertEqual(
            mem_labels,
            ["Physical Memory Used", "Physical Memory Load", "Virtual Memory Committed", "Page File Usage"],
        )

        # Hardware device names extracted from headers
        devs = extract_hwinfo_device_names(summary)
        self.assertEqual(devs.get("cpu"), "AMD Ryzen 7 9800X3D")
        self.assertEqual(devs.get("motherboard"), "ASUS ROG CROSSHAIR X670E HERO")

        # 4. Unified KPI cells pair PresentMon + promoted HWiNFO cleanly, and gracefully show '—' when HWiNFO absent
        run_obj = {
            "hw_telemetry": {
                "avg_cpu_total_load_pct": 54.4,
                "avg_gpu_power_w": 345.0,
                "avg_gpu_temp_c": 64.5,
                "avg_vram_used_mb": 16.9 * 1024.0,
                "avg_gpu_clock_mhz": 2760.0,
            },
            "frame_time": {
                "avg_gpu_busy_ms": 9.5,
                "avg_ms_between_presents": 11.2,
                "p99_ms_between_presents": 14.8,
                "avg_ms_between_display_change": 11.2,
                "p99_ms_between_display_change": 15.1,
                "avg_ms_until_displayed": 3.4,
                "present_mode": "Hardware: Independent Flip",
            },
        }
        cells_with_hw = dict((lbl, val) for lbl, val, _ in _telemetry_cells_from_run(run_obj, hwinfo_summary=summary))
        self.assertEqual(cells_with_hw["CPU Load / Temp"], "54.4% / 64.2°C")
        self.assertEqual(cells_with_hw["CPU W / Eff. Clk"], "125 W / 5.12 GHz")
        self.assertIn("71.3°C HS", cells_with_hw["GPU W / Temp"])
        self.assertEqual(cells_with_hw["VRAM / RAM Used"], "16.9 / 42.8 GB")
        self.assertEqual(cells_with_hw["Water T / Flow"], "31.2°C / 6.5 L/m")

        cells_no_hw = dict((lbl, val) for lbl, val, _ in _telemetry_cells_from_run(run_obj, hwinfo_summary=None))
        self.assertEqual(cells_no_hw["CPU Load / Temp"], "54.4% / —")
        self.assertEqual(cells_no_hw["CPU W / Eff. Clk"], "— / —")
        self.assertEqual(cells_no_hw["VRAM Used"], "16.90 GB")
        self.assertNotIn("Water T / Flow", cells_no_hw)

    def test_limit_formatting_and_thermal_severity_split(self) -> None:
        # Routine GPU Power & Voltage limits -> crisp white text ("Limits : Power, Voltage"), has_thermal=False
        routine = summarize_hwinfo_limits(
            {
                "sensors": [
                    {"label": "Performance Limit - Power", "unit": "Yes/No", "is_flag": True, "tripped": True},
                    {"label": "Performance Limit - Reliability Voltage", "unit": "Yes/No", "is_flag": True, "tripped": True},
                    {"label": "Performance Limit - Thermal", "unit": "Yes/No", "is_flag": True, "tripped": False},
                    {"label": "Thermal Throttling (PROCHOT CPU)", "unit": "Yes/No", "is_flag": True, "tripped": False},
                ]
            }
        )
        self.assertEqual(routine["text"], "Limits : Power, Voltage")
        self.assertFalse(routine["has_thermal"])

        # Thermal PROCHOT CPU limit -> "Limits : PROCHOT CPU", has_thermal=True
        thermal = summarize_hwinfo_limits(
            {
                "sensors": [
                    {"label": "Thermal Throttling (PROCHOT CPU)", "unit": "Yes/No", "is_flag": True, "tripped": True},
                    {"label": "Performance Limit - Power", "unit": "Yes/No", "is_flag": True, "tripped": False},
                ]
            }
        )
        self.assertEqual(thermal["text"], "Limits : PROCHOT CPU")
        self.assertTrue(thermal["has_thermal"])

        # No limits tripped
        clean = summarize_hwinfo_limits(
            {"sensors": [{"label": "Performance Limit - Power", "unit": "Yes/No", "is_flag": True, "tripped": False}]}
        )
        self.assertEqual(clean["text"], "Limits : None")
        self.assertFalse(clean["has_thermal"])

        # GPU Power max promoted alongside avg
        kpis_pwr = extract_promoted_hwinfo_kpis(
            {
                "sensors": [
                    {"label": "GPU Power", "group": "dGPU [#0]: NVIDIA GeForce RTX 5090", "unit": "W", "type_key": "5", "avg": 488.9, "max": 551.5}
                ]
            }
        )
        self.assertAlmostEqual(kpis_pwr["gpu_power_w"] or 0.0, 488.9, places=1)
        self.assertAlmostEqual(kpis_pwr["gpu_power_max_w"] or 0.0, 551.5, places=1)
        self.assertTrue(is_thermal_limit_flag("Thermal Throttling (PROCHOT CPU)"))
        self.assertFalse(is_thermal_limit_flag("Performance Limit - Power"))
        self.assertEqual(shorten_limit_flag_label("Performance Limit - Reliability Voltage"), "Voltage")


if __name__ == "__main__":
    unittest.main()
