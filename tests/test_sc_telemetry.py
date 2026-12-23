from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

import grpc

from analysis.sc_telemetry import (
    SC_SDK_VERSION,
    SC_SERIES_ENCODING,
    build_sc_chart_studio_pill,
    compute_sc_case_confounds,
    decode_sc_series,
    encode_sc_series,
)
from capture.watcher import CaptureManager, CaptureSettings
import db
from drivers.sc_proto.v5_0_4.sc.game.telemetry.v1 import api_pb2, api_pb2_grpc, types_pb2
from drivers.sc_telemetry import (
    StarCitizenTelemetryCollector,
    aggregate_sc_ticks,
    extract_tick_from_response,
    is_star_citizen_target,
)
import services
from ui.chart_renderers import ChartConfig, build_grouped_subtitle_pills
from ui.echart_helpers import echart_palette
from ui.sc_telemetry_views import build_sc_series_echart_option


def _make_response(
    *,
    seq: int = 1,
    game_time_unix_ms: int = 1_760_000_000_000,
    game_state: int = types_pb2.GAME_STATE_IN_GAME,
    menu_open: bool = False,
    game_mode: str = "SC_Default",
    include_debug: bool = True,
    client_fps: float = 95.0,
    frame_time_ms: float = 10.5,
    main_thread_ms: float = 6.2,
    render_thread_ms: float = 4.1,
    gpu_ms: float | None = 8.4,
    vram_used_mb: int = 11200,
    vram_budget_mb: int = 23000,
    ping_ms: float = 28.0,
    packet_loss_pct: float = 0.2,
    bps_in: int = 420_000,
    bps_out: int = 95_000,
    server_fps: float = 29.5,
    server_min_ft: float = 25.0,
    server_max_ft: float = 42.0,
    server_hitches: int = 1,
    shard_id: str | None = "pub_use1b_sc_alpha_042",
    shard_name: str | None = "US-E1B-042",
    include_actor: bool = True,
    locomotion: int = types_pb2.ACTOR_LOCOMOTION_STATE_SEATED,
    hierarchy: list[tuple[str, str]] | None = None,
    jurisdiction: tuple[str, str] | None = ("crusader", "Crusader"),
    armistice_zone: bool = True,
    include_vehicle: bool = True,
    vehicle_name: str = "RSI Aurora Mk I MR",
    vehicle_class: str = "RSI_Aurora_MR",
    master_mode: int = types_pb2.VEHICLE_MASTER_MODE_SCM,
) -> api_pb2.TelemetryStreamResponse:
    resp = api_pb2.TelemetryStreamResponse(
        header=types_pb2.FrameHeader(sequence=seq, game_time_unix_ms=game_time_unix_ms),
        game=types_pb2.GameFrame(
            state=game_state,
            menu_open=menu_open,
            game_mode=game_mode,
        ),
    )
    if include_debug:
        dbg_kwargs: dict[str, object] = {
            "fps": client_fps,
            "frame_time_ms": frame_time_ms,
            "main_thread_ms": main_thread_ms,
            "render_thread_ms": render_thread_ms,
            "vram": types_pb2.VideoMemory(used_mb=vram_used_mb, budget_mb=vram_budget_mb),
            "network": types_pb2.NetworkStats(
                ping_ms=ping_ms,
                packet_loss_percent=packet_loss_pct,
                bits_per_second_in=bps_in,
                bits_per_second_out=bps_out,
            ),
            "server": types_pb2.ServerPerformance(
                fps=server_fps,
                min_frame_time_ms=server_min_ft,
                max_frame_time_ms=server_max_ft,
                hitch_count=server_hitches,
            ),
            "universe_time_unix_ms": game_time_unix_ms,
        }
        if gpu_ms is not None:
            dbg_kwargs["gpu_ms"] = gpu_ms
        if shard_id is not None:
            dbg_kwargs["shard_id"] = shard_id
        if shard_name is not None:
            dbg_kwargs["shard_name"] = shard_name
        resp.game.debug.CopyFrom(types_pb2.GameDebugInfo(**dbg_kwargs))

    if include_actor:
        loc_list = (
            [types_pb2.LocationName(id=lid, display_name=dn) for lid, dn in hierarchy]
            if hierarchy is not None
            else [
                types_pb2.LocationName(id="stanton", display_name="Stanton"),
                types_pb2.LocationName(id="crusader", display_name="Crusader"),
                types_pb2.LocationName(id="orison", display_name="Orison"),
            ]
        )
        loc_kwargs: dict[str, object] = {
            "hierarchy": loc_list,
            "armistice_zone": armistice_zone,
        }
        if jurisdiction is not None:
            loc_kwargs["jurisdiction"] = types_pb2.LocationName(id=jurisdiction[0], display_name=jurisdiction[1])
        resp.actor.CopyFrom(
            types_pb2.ActorFrame(
                state=types_pb2.ActorState(
                    locomotion=locomotion,
                    crew_role=types_pb2.ACTOR_CREW_ROLE_PILOT,
                    location=types_pb2.ActorLocation(**loc_kwargs),
                )
            )
        )

    if include_vehicle:
        resp.vehicle.CopyFrom(
            types_pb2.VehicleFrame(
                state=types_pb2.VehicleState(
                    name=vehicle_name,
                    class_name=vehicle_class,
                    manufacturer="Roberts Space Industries",
                    type=types_pb2.VEHICLE_TYPE_SPACESHIP,
                    master_mode=types_pb2.VehicleMasterModeState(mode=master_mode, spooled=True),
                )
            )
        )
    return resp


class _FakeRpcError(grpc.RpcError):
    def __init__(self, status_code: grpc.StatusCode, detail: str = "simulated error") -> None:
        super().__init__()
        self._code = status_code
        self._detail = detail

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return self._detail


class _FakeChannel:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeStreamCall:
    def __init__(self, responses: list[api_pb2.TelemetryStreamResponse], *, error: Exception | None = None) -> None:
        self._responses = list(responses)
        self._error = error
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def __iter__(self):
        if self._error is not None:
            raise self._error
        for r in self._responses:
            if self.cancelled:
                break
            yield r


class TestSCProtoAndAggregation(unittest.TestCase):
    def test_proto_stubs_import_and_construct_response(self) -> None:
        resp = _make_response(seq=7, server_fps=28.5)
        self.assertIsInstance(resp, api_pb2.TelemetryStreamResponse)
        self.assertTrue(hasattr(api_pb2_grpc, "GameTelemetryServiceStub"))
        self.assertEqual(resp.header.sequence, 7)
        self.assertTrue(resp.game.HasField("debug"))
        self.assertAlmostEqual(resp.game.debug.server.fps, 28.5, places=3)
        self.assertEqual(len(resp.actor.state.location.hierarchy), 3)

    def test_aggregator_handles_partial_no_debug_and_full_frames_and_zlib_roundtrip(self) -> None:
        # 1) Partial frame: front-end menu, no actor, no vehicle, no game.debug
        f1 = _make_response(
            seq=1,
            game_state=types_pb2.GAME_STATE_FRONT_END,
            menu_open=True,
            game_mode="",
            include_debug=False,
            include_actor=False,
            include_vehicle=False,
        )
        # 2) On-foot frame: actor present, no vehicle, debug present
        f2 = _make_response(
            seq=2,
            menu_open=False,
            include_debug=True,
            server_fps=30.0,
            ping_ms=26.0,
            packet_loss_pct=0.0,
            main_thread_ms=6.0,
            render_thread_ms=4.0,
            gpu_ms=8.0,
            vram_used_mb=10000,
            vram_budget_mb=24000,
            include_actor=True,
            locomotion=types_pb2.ACTOR_LOCOMOTION_STATE_ON_FOOT,
            include_vehicle=False,
        )
        # 3) Seated in vehicle, full debug
        f3 = _make_response(
            seq=3,
            menu_open=False,
            include_debug=True,
            server_fps=26.0,
            ping_ms=34.0,
            packet_loss_pct=0.5,
            main_thread_ms=7.0,
            render_thread_ms=5.0,
            gpu_ms=9.0,
            vram_used_mb=12000,
            vram_budget_mb=24000,
            server_hitches=2,
            include_actor=True,
            locomotion=types_pb2.ACTOR_LOCOMOTION_STATE_SEATED,
            include_vehicle=True,
        )
        # 4) Seated in vehicle, full debug
        f4 = _make_response(
            seq=4,
            menu_open=False,
            include_debug=True,
            server_fps=28.0,
            ping_ms=30.0,
            packet_loss_pct=0.1,
            main_thread_ms=6.5,
            render_thread_ms=4.5,
            gpu_ms=8.5,
            vram_used_mb=11000,
            vram_budget_mb=24000,
            server_hitches=1,
            include_actor=True,
            locomotion=types_pb2.ACTOR_LOCOMOTION_STATE_SEATED,
            include_vehicle=True,
        )

        ticks = [
            extract_tick_from_response(f, t_rel_s=float(i))
            for i, f in enumerate((f1, f2, f3, f4))
        ]
        res = aggregate_sc_ticks(ticks)
        self.assertIsNotNone(res)
        assert res is not None

        meta = res.meta
        self.assertEqual(meta["sdk_version"], SC_SDK_VERSION)
        self.assertEqual(meta["debug_info_enabled"], 1)
        self.assertEqual(meta["sample_count"], 4)
        self.assertEqual(meta["shard_id"], "pub_use1b_sc_alpha_042")
        self.assertEqual(meta["game_mode"], "SC_Default")
        self.assertEqual(meta["location_hierarchy"], "Stanton > Crusader > Orison")
        self.assertEqual(meta["jurisdiction"], "Crusader")
        self.assertEqual(meta["armistice_zone"], 1)
        self.assertEqual(meta["locomotion_state"], "SEATED")
        self.assertEqual(meta["vehicle_name"], "RSI Aurora Mk I MR")
        self.assertEqual(meta["vehicle_class"], "RSI_Aurora_MR")
        self.assertEqual(meta["master_mode"], "SCM")
        self.assertAlmostEqual(meta["menu_open_pct"], 25.0, places=2)
        self.assertAlmostEqual(meta["server_fps_avg"], 28.0, places=2)
        self.assertAlmostEqual(meta["server_fps_min"], 26.0, places=2)
        self.assertAlmostEqual(meta["ping_ms_avg"], 30.0, places=2)
        self.assertAlmostEqual(meta["ping_ms_max"], 34.0, places=2)
        self.assertAlmostEqual(meta["packet_loss_pct_avg"], 0.2, places=3)
        self.assertAlmostEqual(meta["packet_loss_pct_max"], 0.5, places=3)
        self.assertAlmostEqual(meta["sc_main_thread_ms_avg"], 6.5, places=3)
        self.assertAlmostEqual(meta["sc_render_thread_ms_avg"], 4.5, places=3)
        self.assertAlmostEqual(meta["sc_gpu_ms_avg"], 8.5, places=3)
        self.assertAlmostEqual(meta["vram_used_mb_avg"], 11000.0, places=1)
        self.assertAlmostEqual(meta["vram_budget_mb"], 24000.0, places=1)
        self.assertEqual(meta["server_hitch_count_total"], 4)

        # Round-trip compressed series BLOB
        self.assertEqual(res.encoding, SC_SERIES_ENCODING)
        self.assertEqual(res.tick_count, 4)
        decoded = decode_sc_series(res.series_blob, res.encoding)
        self.assertEqual(len(decoded), 4)
        self.assertTrue(decoded[0]["menu_open"])
        self.assertAlmostEqual(decoded[2]["server_fps"], 26.0, places=2)

    def test_aggregator_debug_off_sets_flag_zero(self) -> None:
        ticks = [
            extract_tick_from_response(_make_response(seq=i, include_debug=False), t_rel_s=float(i))
            for i in range(1, 4)
        ]
        res = aggregate_sc_ticks(ticks)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.meta["debug_info_enabled"], 0)
        self.assertIsNone(res.meta["server_fps_avg"])
        self.assertEqual(res.meta["location_hierarchy"], "Stanton > Crusader > Orison")

    def test_star_citizen_target_detection(self) -> None:
        self.assertTrue(is_star_citizen_target(target_exe="StarCitizen.exe"))
        self.assertTrue(is_star_citizen_target(app_title="Star Citizen 4.1"))
        self.assertFalse(is_star_citizen_target(target_exe="Cyberpunk2077.exe", app_title="Cyberpunk 2077"))


class TestSCFailSoftAndSecurity(unittest.TestCase):
    def test_unavailable_and_unauthenticated_never_raise_or_leak_passphrase(self) -> None:
        secret = "SUPER_SECRET_SC_PASSPHRASE_999"
        for code in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.UNAUTHENTICATED):
            captured_meta: list[object] = []

            class _FailStub:
                def TelemetryStream(self, req, metadata=None, timeout=None):
                    captured_meta.append(metadata)
                    return _FakeStreamCall([], error=_FakeRpcError(code, f"bad auth {secret}"))

            collector = StarCitizenTelemetryCollector(
                channel_factory=lambda _ep: _FakeChannel(),
                stub_factory=lambda _ch: _FailStub(),
            )
            status = collector.test_connection("127.0.0.1:2942", secret, timeout_s=1.0)
            self.assertFalse(status.connected)
            self.assertEqual(status.status_code, code.name)
            self.assertNotIn(secret, status.message)
            # Verify case-sensitive "Bearer " metadata header
            self.assertEqual(captured_meta[0], [("authorization", f"Bearer {secret}")])

            # Background start/stop also fails softly with zero exceptions and None result
            logs: list[tuple[str, str]] = []
            collector.start("127.0.0.1:2942", secret, on_status=lambda lvl, msg: logs.append((lvl, msg)))
            time.sleep(0.05)
            res = collector.stop(timeout_s=1.0)
            self.assertIsNone(res)
            for _lvl, msg in logs:
                self.assertNotIn(secret, msg)

    def test_connected_without_debug_warns_user_about_cvar(self) -> None:
        class _NoDebugStub:
            def TelemetryStream(self, req, metadata=None, timeout=None):
                return _FakeStreamCall([_make_response(seq=1, include_debug=False), _make_response(seq=2, include_debug=False)])

        collector = StarCitizenTelemetryCollector(
            channel_factory=lambda _ep: _FakeChannel(),
            stub_factory=lambda _ch: _NoDebugStub(),
        )
        status = collector.test_connection("127.0.0.1:2942", "pw", timeout_s=1.0)
        self.assertTrue(status.connected)
        self.assertFalse(status.debug_info_enabled)
        self.assertIn("server.game.telemetry.debug.displayinfo = 1", status.message)


class TestSCDatabaseCascadeIsolationAndConfounds(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "sc_test.db"
        db.init_db(self.db_path)
        self._patch_db = patch.object(db, "DB_PATH", self.db_path)
        self._patch_svc_conn = patch.object(services, "get_connection", lambda: db.get_connection(self.db_path))
        self._patch_db.start()
        self._patch_svc_conn.start()
        services.invalidate_summary_cache()

        now = "2026-12-20T12:00:00+00:00"
        with db.get_connection(self.db_path) as conn:
            self.pid = int(
                conn.execute(
                    "INSERT INTO project (name, target_game_exe, ts_created, ts_last_modified) VALUES (?, ?, ?, ?);",
                    ("SC Benchmark", "StarCitizen.exe", now, now),
                ).lastrowid
            )
            self.app_id = int(
                conn.execute(
                    "INSERT INTO application (title, executable_name) VALUES (?, ?);",
                    ("Star Citizen", "StarCitizen.exe"),
                ).lastrowid
            )
            self.disp_id = int(
                conn.execute(
                    """
                    INSERT INTO display (
                        model, display_panel_type, max_refresh_rate,
                        max_resolution_w, max_resolution_h, vrr_type
                    ) VALUES ('OLED 240', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');
                    """
                ).lastrowid
            )
            self.tc_id = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        project_id, application_id, display_id,
                        tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                    ) VALUES (?, ?, ?, 240, 'OFF', 1, 'IN-PROGRESS');
                    """,
                    (self.pid, self.app_id, self.disp_id),
                ).lastrowid
            )

    def tearDown(self) -> None:
        self._patch_svc_conn.stop()
        self._patch_db.stop()
        services.invalidate_summary_cache()
        self._tmp.cleanup()

    def _sample_osltt_measurements(self, base_ms: float = 25.0) -> list[dict[str, float | int]]:
        return [
            {
                "shot_number": i,
                "click_time_ms": 0.02,
                "processing_latency_ms": 0.0,
                "display_latency_ms": base_ms + (i % 3) * 0.4,
                "total_system_input_lag_ms": base_ms + (i % 3) * 0.4 + 0.02,
                "is_excluded": 0,
            }
            for i in range(1, 11)
        ]

    def test_capture_manager_fail_soft_on_grpc_error_still_saves_run(self) -> None:
        for code in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.UNAUTHENTICATED):
            class _ErrStub:
                def TelemetryStream(self, req, metadata=None, timeout=None):
                    return _FakeStreamCall([], error=_FakeRpcError(code))

            collector = StarCitizenTelemetryCollector(
                channel_factory=lambda _ep: _FakeChannel(),
                stub_factory=lambda _ch: _ErrStub(),
            )
            settings_path = Path(self._tmp.name) / f"settings_{code.name}.json"
            CaptureSettings(
                sc_telemetry_enabled=True,
                sc_telemetry_auto_star_citizen_only=True,
                sc_telemetry_endpoint="127.0.0.1:2942",
                sc_telemetry_passphrase="secret_pass_value",
            ).save(settings_path)
            mgr = CaptureManager(settings_path=settings_path, sc_collector=collector)
            try:
                mgr._handle_osltt_burst_started(self.tc_id, "auto")
                time.sleep(0.05)
                mgr._handle_osltt_direct_run(
                    {
                        "test_case_id": self.tc_id,
                        "file_name": f"osltt_{code.name}.csv",
                        "file_hash": f"hash_{code.name}",
                        "measurements": self._sample_osltt_measurements(24.0),
                        "title": f"Run {code.name}",
                        "note": "",
                        "trigger_mode": "CLICK",
                        "sensor_type": "LIGHT",
                        "mouse_action": "LEFT",
                        "osltt_version": "Direct",
                        "firmware_version": "1.0",
                        "board_name": "OSLTT",
                    }
                )
            finally:
                mgr.shutdown()

            with db.get_connection(self.db_path) as conn:
                run_cnt = conn.execute("SELECT COUNT(*) FROM test_run WHERE test_case_id = ?;", (self.tc_id,)).fetchone()[0]
                sc_cnt = conn.execute("SELECT COUNT(*) FROM sat_sc_telemetry_meta;").fetchone()[0]
            self.assertGreaterEqual(run_cnt, 1)
            self.assertEqual(sc_cnt, 0)

    def test_delete_run_cascades_both_satellites_and_hot_paths_never_scan_series(self) -> None:
        ticks = [
            extract_tick_from_response(_make_response(seq=i, server_fps=29.0 + i * 0.2, ping_ms=25.0 + i), t_rel_s=float(i))
            for i in range(1, 5)
        ]
        sc_res = aggregate_sc_ticks(ticks)
        assert sc_res is not None

        rid = services.import_osltt_direct(
            self.tc_id,
            file_name="sc_run_1.csv",
            file_hash="sc-hash-1",
            measurements=self._sample_osltt_measurements(26.0),
            title="SC Run 1",
            sc_telemetry=sc_res,
        )

        # Verify both satellite tables populated and on-demand decode works
        with db.get_connection(self.db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM sat_sc_telemetry_meta;").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM sat_sc_telemetry_series;").fetchone()[0], 1)

        lazy = services.get_run_sc_telemetry_series(rid)
        self.assertIsNotNone(lazy)
        assert lazy is not None
        self.assertEqual(lazy["tick_count"], 4)
        self.assertEqual(lazy["meta"]["shard_id"], "pub_use1b_sc_alpha_042")
        for dark in (True, False):
            opt = build_sc_series_echart_option(lazy["ticks"], echart_palette(dark))
            self.assertIsNotNone(opt)
            assert opt is not None
            self.assertGreaterEqual(len(opt["series"]), 1)

        # Verify hot paths NEVER touch or scan sat_sc_telemetry_series
        traced_sql: list[str] = []
        orig_get_conn = db.get_connection

        def _tracing_conn():
            cm = orig_get_conn(self.db_path)

            class _Wrap:
                def __enter__(self_inner):
                    conn = cm.__enter__()
                    conn.set_trace_callback(traced_sql.append)
                    return conn

                def __exit__(self_inner, exc_type, exc, tb):
                    return cm.__exit__(exc_type, exc, tb)

            return _Wrap()

        services.invalidate_summary_cache()
        with patch.object(services, "get_connection", _tracing_conn):
            _ = services.list_projects()
            _ = services.list_test_cases_with_stats(self.pid)
            _ = services.list_test_runs(self.tc_id)

        series_queries = [q for q in traced_sql if "sat_sc_telemetry_series" in q.lower()]
        self.assertEqual(series_queries, [], f"Hot path unexpectedly queried sat_sc_telemetry_series: {series_queries}")

        # Verify EXPLAIN QUERY PLAN for vw_run_latency_samples never scans sat_sc_telemetry_series
        with db.get_connection(self.db_path) as conn:
            plan_rows = [
                str(r["detail"])
                for r in conn.execute("EXPLAIN QUERY PLAN SELECT * FROM vw_run_latency_samples WHERE test_run_id = ?;", (rid,))
            ]
        self.assertFalse(any("sat_sc_telemetry_series" in line.lower() for line in plan_rows))

        # Verify deleting the run cascades cleanly to both sat_sc_telemetry_meta and sat_sc_telemetry_series
        services.delete_test_run(rid)
        with db.get_connection(self.db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM hub_capture;").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM sat_sc_telemetry_meta;").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM sat_sc_telemetry_series;").fetchone()[0], 0)

    def test_case_level_confounds_and_chart_studio_pill(self) -> None:
        # Run 1: Orison, Shard A, 29.8 sFPS, 28 ms ping, menu closed
        r1_sc = aggregate_sc_ticks(
            [
                extract_tick_from_response(
                    _make_response(
                        seq=i,
                        shard_id="pub_use1b_001",
                        shard_name="US-001",
                        server_fps=29.8,
                        ping_ms=28.0,
                        menu_open=False,
                        hierarchy=[
                            ("stanton", "Stanton"),
                            ("crusader", "Crusader"),
                            ("orison", "Orison"),
                        ],
                    ),
                    t_rel_s=float(i),
                )
                for i in range(1, 5)
            ]
        )
        # Run 2: Area18, Shard B, 12.2 sFPS (low + spread > 8), menu open 50%
        r2_sc = aggregate_sc_ticks(
            [
                extract_tick_from_response(
                    _make_response(
                        seq=i,
                        shard_id="pub_eu1a_009",
                        shard_name="EU-009",
                        server_fps=12.2,
                        ping_ms=44.0,
                        menu_open=(i % 2 == 0),
                        hierarchy=[
                            ("stanton", "Stanton"),
                            ("arccorp", "ArcCorp"),
                            ("area18", "Area18"),
                        ],
                    ),
                    t_rel_s=float(i),
                )
                for i in range(1, 5)
            ]
        )
        services.import_osltt_direct(
            self.tc_id,
            file_name="r1.csv",
            file_hash="r1-hash",
            measurements=self._sample_osltt_measurements(24.0),
            title="Run 1",
            sc_telemetry=r1_sc,
        )
        services.import_osltt_direct(
            self.tc_id,
            file_name="r2.csv",
            file_hash="r2-hash",
            measurements=self._sample_osltt_measurements(29.0),
            title="Run 2",
            sc_telemetry=r2_sc,
        )

        runs_payload = services.list_test_runs(self.tc_id)
        conf = runs_payload["sc_confounds"]
        self.assertIsNotNone(conf)
        self.assertTrue(conf["has_warnings"])
        kinds = {w["kind"] for w in conf["warnings"]}
        self.assertIn("mixed_shards", kinds)
        self.assertIn("server_fps_divergence", kinds)
        self.assertIn("low_server_fps", kinds)
        self.assertIn("location_mismatch", kinds)
        self.assertIn("menu_open", kinds)

        # Consistent case -> Chart Studio pill emitted & toggleable
        with db.get_connection(self.db_path) as conn:
            tc2_id = int(
                conn.execute(
                    """
                    INSERT INTO test_case (
                        project_id, application_id, display_id,
                        tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                    ) VALUES (?, ?, ?, 240, 'OFF', 0, 'COMPLETED');
                    """,
                    (self.pid, self.app_id, self.disp_id),
                ).lastrowid
            )
        services.import_osltt_direct(
            tc2_id,
            file_name="r3.csv",
            file_hash="r3-hash",
            measurements=self._sample_osltt_measurements(23.0),
            title="Run 3",
            sc_telemetry=r1_sc,
        )
        cases, _omnibus = services.list_test_cases_with_stats(self.pid)
        consistent_case = next(c for c in cases if int(c["id"]) == tc2_id)
        pill_txt = build_sc_chart_studio_pill([consistent_case])
        self.assertIsNotNone(pill_txt)
        assert pill_txt is not None
        self.assertIn("SC: Stanton › Orison", pill_txt)
        self.assertIn("sFPS 29.8", pill_txt)
        self.assertIn("Ping 28 ms", pill_txt)

        # Toggle via cfg.pill_groups
        ref_data = services.get_reference_data()
        cfg_on = ChartConfig(pill_groups={"sc_telemetry"})
        _, pills_on = build_grouped_subtitle_pills([consistent_case], ref_data, cfg_on)
        self.assertTrue(any(isinstance(p, str) and p.startswith("SC: ") for p in pills_on))

        cfg_off = ChartConfig(pill_groups=set())
        _, pills_off = build_grouped_subtitle_pills([consistent_case], ref_data, cfg_off)
        self.assertFalse(any(isinstance(p, str) and p.startswith("SC: ") for p in pills_off))


if __name__ == "__main__":
    unittest.main()
