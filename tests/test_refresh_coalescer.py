from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nicegui import Client, ui
from nicegui.page import page as Page

from capture.watcher import CaptureManager
import db
import services
from ui.refresh_coalescer import CoalescedRefreshable, PostRunRefreshCoalescer, RefreshBatch
from ui.workbench import render_workbench


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += float(dt)
        return self.now


class TestPostRunRefreshCoalescer(unittest.TestCase):
    def test_osltt_plus_presentmon_bridge_collapses_into_single_refresh(self) -> None:
        """Rapid OSLTT run completion + ~200 ms PresentMon Bridge pairing + Auto-Converge collapse into 1 flush."""
        clock = _FakeClock(10.0)
        flushed: list[RefreshBatch] = []
        coalescer = PostRunRefreshCoalescer(
            flushed.append,
            default_delay_s=0.28,
            pair_wait_s=0.65,
            paired_settle_s=0.06,
            clock=clock,
        )

        # T = 0.00s: OSLTT Direct saves run while PresentMon Bridge is flushing
        coalescer.request(case_id=102, deck_refresh=True, awaiting_pair=True)
        # T = 0.01s: OSLTT_SERIAL.run_saved arrives in the same burst
        clock.advance(0.01)
        coalescer.request(case_id=102, deck_refresh=True, awaiting_pair=True)
        self.assertTrue(coalescer.has_pending)
        self.assertTrue(coalescer.waiting_for_pair)

        # T = 0.15s: Timer tick before bridge finishes -> must NOT flush early
        clock.advance(0.14)
        self.assertFalse(coalescer.tick())
        self.assertEqual(len(flushed), 0)

        # T = 0.20s: PresentMon Bridge saves CSV & pairs with the same run
        clock.advance(0.05)
        coalescer.request(case_id=102, deck_refresh=True, pair_completed=True)
        self.assertFalse(coalescer.waiting_for_pair)

        # T = 0.22s: Optional trailing Auto-Converge refresh arrives inside settle window
        clock.advance(0.02)
        coalescer.request(case_id=102, deck_refresh=True)
        self.assertFalse(coalescer.tick())
        self.assertEqual(len(flushed), 0)

        # T = 0.28s: Past paired_settle_s -> flushes EXACTLY ONCE with all 4 triggers coalesced
        clock.advance(0.06)
        self.assertTrue(coalescer.tick())
        self.assertEqual(len(flushed), 1)
        self.assertEqual(coalescer.flush_count, 1)
        batch = flushed[0]
        self.assertEqual(batch.case_ids, frozenset({102}))
        self.assertFalse(batch.structural)
        self.assertTrue(batch.deck_refresh)
        self.assertEqual(batch.trigger_count, 4)

        # Subsequent ticks are no-ops
        clock.advance(1.0)
        self.assertFalse(coalescer.tick())
        self.assertEqual(len(flushed), 1)

    def test_pair_ended_early_and_timeout_fallback(self) -> None:
        clock = _FakeClock(50.0)
        flushed: list[RefreshBatch] = []
        coalescer = PostRunRefreshCoalescer(
            flushed.append,
            default_delay_s=0.28,
            pair_wait_s=0.65,
            paired_settle_s=0.06,
            clock=clock,
        )

        # Case A: Bridge exits with 0 frames / error at T+0.12s -> notify_pair_ended releases hold cleanly
        coalescer.request(case_id=42, deck_refresh=True, awaiting_pair=True)
        clock.advance(0.12)
        coalescer.notify_pair_ended()
        self.assertFalse(coalescer.waiting_for_pair)
        clock.advance(0.06)
        self.assertTrue(coalescer.tick())
        self.assertEqual(len(flushed), 1)
        self.assertEqual(flushed[0].case_ids, frozenset({42}))

        # Case B: Bridge hangs and never emits finished -> pair_wait_s deadline still flushes OSLTT run
        coalescer.request(case_id=43, deck_refresh=True, awaiting_pair=True)
        clock.advance(0.50)
        self.assertFalse(coalescer.tick())
        clock.advance(0.16)
        self.assertTrue(coalescer.tick())
        self.assertEqual(len(flushed), 2)
        self.assertEqual(flushed[1].case_ids, frozenset({43}))

    def test_per_refreshable_concurrency_guard_prevents_overlapping_refreshes(self) -> None:
        max_concurrent = 0
        active = 0
        invocations = 0

        def simulated_refresh() -> None:
            nonlocal active, max_concurrent, invocations
            active += 1
            max_concurrent = max(max_concurrent, active)
            invocations += 1
            try:
                if invocations == 1:
                    # Simulate 4 overlapping/re-entrant refresh calls arriving mid-render
                    for _ in range(4):
                        guarded()
            finally:
                active -= 1

        guarded = CoalescedRefreshable(simulated_refresh)
        guarded()

        # Never ran concurrently; collapsed all 4 overlapping requests into 1 single follow-up pass
        self.assertEqual(max_concurrent, 1)
        self.assertEqual(invocations, 2)
        self.assertEqual(guarded.call_count, 2)
        self.assertFalse(guarded.in_flight)

    def test_per_refreshable_async_concurrency_guard_collapses_same_tick_and_inflight(self) -> None:
        async def _scenario() -> None:
            max_concurrent = 0
            active = 0
            invocations = 0

            async def async_refresh() -> None:
                nonlocal max_concurrent, active, invocations
                active += 1
                max_concurrent = max(max_concurrent, active)
                invocations += 1
                try:
                    await asyncio.sleep(0.01)
                finally:
                    active -= 1

            guarded = CoalescedRefreshable(async_refresh)
            # 5 rapid triggers in the same tick before execution starts -> collapse into 1 pass
            for _ in range(5):
                guarded()
            await guarded.wait_idle()
            self.assertEqual(invocations, 1)
            self.assertEqual(max_concurrent, 1)

            # Trigger while an async refresh is actively mid-await -> 1 follow-up pass, never concurrent
            guarded()
            await asyncio.sleep(0.002)
            for _ in range(3):
                guarded()
            await guarded.wait_idle()
            self.assertEqual(invocations, 3)  # 1 from earlier + 1 active + 1 coalesced follow-up
            self.assertEqual(max_concurrent, 1)

        asyncio.run(_scenario())


class TestScopedWorkbenchPayloadReduction(unittest.TestCase):
    def test_scoped_post_ingest_refresh_payload_is_tiny_and_preserves_other_cases(self) -> None:
        """
        Mount a realistic 25-case Workbench inside a real NiceGUI Client, ingest a new run on
        one case, and verify:
          1. Scoped refresh creates far fewer elements & < 30 kB serialized JSON vs full rebuild.
          2. Unrelated outliner case rows keep their existing DOM element IDs (not destroyed).
          3. Zero `ll-ol-tree-scroll` run_javascript calls are emitted on single-case refresh.
        """
        with tempfile.TemporaryDirectory(prefix="llab_ws_payload_") as td:
            db_path = Path(td) / "payload.db"
            settings_path = Path(td) / "settings.json"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                pid = services.create_project("Payload Benchmark")
                app_id = services.save_application({"title": "Cyberpunk 2077", "executable_name": "Cyberpunk2077.exe"})
                disp_id = services.save_display(
                    {
                        "model": "LG 27GX790B",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 480,
                        "max_resolution_w": 2560,
                        "max_resolution_h": 1440,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                sys_id = services.save_system_profile(
                    {"gpu": "RTX 5090", "cpu": "9800X3D", "gpu_driver": "572.16"}
                )
                os_id = services.save_operating_system(
                    {"type": "Windows", "distro": "11 Pro", "version": "26300"}
                )
                ref = services.get_reference_data()
                lsfg_tid = next(int(t["id"]) for t in ref["pipeline_technologies"] if t["name"] == "LSFG")

                # Create 25 realistic test cases in the same group (typical project scale)
                case_ids: list[int] = []
                for idx in range(25):
                    cfg_id = services.save_tech_config(
                        {
                            "technology_id": lsfg_tid,
                            "mode": "FIXED",
                            "multiplier": float(2 + (idx % 4)),
                            "app_version": f"3.3.{idx // 5}",
                            "model_version": "4.0",
                            "extra_params": {"capture_api": "WGC", "queue_target": idx % 3, "flow_scale": 100},
                        }
                    )
                    cid = services.save_test_case(
                        {
                            "project_id": pid,
                            "application_id": app_id,
                            "display_id": disp_id,
                            "system_profile_id": sys_id,
                            "operating_system_id": os_id,
                            "tested_refresh_rate_hz": 480.0,
                            "tested_resolution_w": 2560,
                            "tested_resolution_h": 1440,
                            "tested_v_sync_condition": "OFF",
                            "tested_vrr_condition": True,
                            "tested_framerate_cap": 60,
                            "tested_framerate_cap_provider": "APP",
                            "input_stimulus": "MOUSE_MOVE",
                            "input_action": "(L) Small Move",
                            "status": "IN-PROGRESS",
                            "tech_config_ids": [cfg_id],
                        },
                    )
                    case_ids.append(cid)

                target_cid = case_ids[0]
                unrelated_cid = case_ids[-1]

                # Seed 1 initial run on target_cid
                shots_1 = [
                    {
                        "shot_number": i + 1,
                        "click_time_ms": 0.2,
                        "processing_latency_ms": 0.1,
                        "display_latency_ms": 22.0 + (i % 5) * 0.4,
                        "total_system_input_lag_ms": 22.3 + (i % 5) * 0.4,
                    }
                    for i in range(30)
                ]
                services.import_osltt_direct(
                    target_cid,
                    file_name="run1.csv",
                    file_hash="hash_run1",
                    measurements=shots_1,
                    title="OSLTT Direct 130000",
                    note="",
                    trigger_mode="BUTTON",
                    sensor_type="LIGHT",
                    mouse_action="Small Move",
                    osltt_version="LatencyLab-Direct",
                    firmware_version="2.10",
                    board_name="Seeed",
                )

                proj = next(p for p in services.list_projects() if int(p["id"]) == pid)
                capture_mgr = CaptureManager(settings_path=settings_path)
                ui_state = {
                    "dark_mode": True,
                    "ui_density": "comfortable",
                    "projects": [proj],
                    "wb": {
                        "project_id": pid,
                        "group_by": "app-cap-tech",
                        "search": "",
                        "facets_open": False,
                        "active_facets": {},
                        "collapsed_groups": set(),
                        "collapsed_cases": set(case_ids[1:]),
                        "seen_case_ids": set(case_ids),
                        "group_chart_mode": "range",
                        "case_chart_mode": "timeline",
                        "sel": {"level": 2, "group_key": None, "case_id": target_cid, "run_id": None},
                    },
                }

                async def _run_nicegui_benchmark() -> None:
                    js_calls: list[str] = []
                    client = Client(Page("/"), request=None)
                    try:
                        with patch.object(ui, "run_javascript", side_effect=lambda code, **_kw: js_calls.append(str(code))):
                            with client.layout:
                                wb_handles = render_workbench(
                                    proj,
                                    ui_state,
                                    capture_mgr,
                                    on_data_changed=lambda: None,
                                    on_smart_arm=lambda _cid: None,
                                    on_send_to_studio=lambda _ids: None,
                                )

                            # Measure full Workbench mount baseline (what the old monolithic main_view.refresh() sent)
                            baseline_ids = set(client.elements.keys())
                            baseline_el_count = len(baseline_ids)
                            baseline_bytes = len(
                                json.dumps(
                                    {eid: el._to_dict() for eid, el in client.elements.items()},
                                    default=str,
                                ).encode("utf-8")
                            )
                            # Scroll listener was bound exactly ONCE during initial mount
                            self.assertEqual(len(js_calls), 1)
                            self.assertIn("ll-ol-tree-scroll", js_calls[0])

                            # Record element IDs belonging to unrelated case label (#unrelated_cid)
                            unrelated_label_ids = {
                                eid
                                for eid, el in client.elements.items()
                                if getattr(el, "_text", None) == f"#{unrelated_cid}"
                            }
                            self.assertTrue(unrelated_label_ids)

                            # Ingest Run #2 on target_cid and trigger SCOPED refresh
                            shots_2 = [
                                {
                                    "shot_number": i + 1,
                                    "click_time_ms": 0.2,
                                    "processing_latency_ms": 0.1,
                                    "display_latency_ms": 23.0 + (i % 5) * 0.3,
                                    "total_system_input_lag_ms": 23.3 + (i % 5) * 0.3,
                                }
                                for i in range(30)
                            ]
                            services.import_osltt_direct(
                                target_cid,
                                file_name="run2.csv",
                                file_hash="hash_run2",
                                measurements=shots_2,
                                title="OSLTT Direct 130100",
                                note="",
                                trigger_mode="BUTTON",
                                sensor_type="LIGHT",
                                mouse_action="Small Move",
                                osltt_version="LatencyLab-Direct",
                                firmware_version="2.10",
                                board_name="Seeed",
                            )

                            js_calls.clear()
                            wb_handles.refresh_case_data({target_cid}, False)
                            # Let NiceGUI scheduled refresh tasks complete cleanly
                            await asyncio.sleep(0.05)

                            new_ids = set(client.elements.keys()) - baseline_ids
                            scoped_el_count = len(new_ids)
                            scoped_bytes = len(
                                json.dumps(
                                    {eid: client.elements[eid]._to_dict() for eid in new_ids},
                                    default=str,
                                ).encode("utf-8")
                            )

                            # 1. Scoped refresh is dramatically smaller than full rebuild AND well under 30 kB
                            print(
                                f"\n[Refresh Payload Benchmark] Full Workbench mount: {baseline_el_count} elements "
                                f"({baseline_bytes / 1024:.1f} kB) -> Scoped post-ingest refresh: {scoped_el_count} elements "
                                f"({scoped_bytes / 1024:.1f} kB) "
                                f"[{(1.0 - scoped_bytes / max(1, baseline_bytes)) * 100:.1f}% reduction]"
                            )
                            self.assertGreater(baseline_el_count, 500)
                            self.assertGreater(scoped_el_count, 20)
                            self.assertLess(scoped_el_count, baseline_el_count * 0.25)
                            self.assertLess(
                                scoped_bytes,
                                30_000,
                                f"Scoped payload too large: {scoped_bytes} B vs baseline {baseline_bytes} B",
                            )

                            # 2. Unrelated case row was NOT destroyed or recreated
                            for eid in unrelated_label_ids:
                                self.assertIn(eid, client.elements)

                            # 3. Zero ll-ol-tree-scroll JS calls emitted during single-case scoped refresh
                            self.assertEqual(js_calls, [])
                    finally:
                        capture_mgr.shutdown()
                        client.delete()

                asyncio.run(_run_nicegui_benchmark())


if __name__ == "__main__":
    unittest.main()
