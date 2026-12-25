from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import uuid
import zipfile

from analysis.case_matrix import _load_displays, _load_systems
from analysis.invariants import analyze_case_invariants
from db import get_connection, get_db_instance_id, init_db
from db_merge import (
    MergeReport,
    build_bundle_filename,
    create_pre_merge_backup,
    format_merge_report_lines,
    inspect_source_database,
    merge_database,
)
from identity import save_local_author
from publish_release import publish_release
import services
from ui.chart_renderers import case_label_lines
from ui.workbench import _case_matches_filters


def _minimal_presentmon_csv() -> bytes:
    lines = [
        "Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,PresentFlags,AllowsTearing,PresentMode,TimeInSeconds,MsBetweenSimulationStart,MsBetweenPresents,MsBetweenDisplayChange,MsInPresentAPI,MsRenderPresentLatency,MsUntilDisplayed,MsPCLatency,CPUStartTime,MsCPUBusy,MsCPUWait,MsGPULatency,MsGPUTime,MsGPUBusy,MsGPUWait",
        "Game.exe,1234,0x1,DXGI,0,0,1,Hardware: Independent Flip,1.000,8.33,8.33,8.33,0.12,12.4,6.2,18.4,0.99,3.1,5.2,1.1,6.0,5.8,0.2",
        "Game.exe,1234,0x1,DXGI,0,0,1,Hardware: Independent Flip,1.008,8.34,8.34,8.34,0.11,12.5,6.1,18.7,0.998,3.2,5.1,1.0,6.1,5.9,0.2",
        "Game.exe,1234,0x1,DXGI,0,0,1,Hardware: Independent Flip,1.016,8.32,8.32,8.32,0.13,12.3,6.0,18.5,1.006,3.0,5.3,1.2,5.9,5.7,0.2",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _minimal_capframex_json() -> bytes:
    doc = {
        "ProcessName": "Game.exe",
        "Runs": [
            {
                "CaptureData": {
                    "TimeInSeconds": [0.0, 0.01, 0.02, 0.03],
                    "MsBetweenPresents": [10.0, 10.1, 9.9, 10.0],
                    "MsBetweenDisplayChange": [10.0, 10.1, 9.9, 10.0],
                    "MsUntilDisplayed": [5.1, 5.2, 5.0, 5.1],
                    "MsUntilRenderComplete": [4.2, 4.3, 4.1, 4.2],
                    "MsInPresentAPI": [0.2, 0.2, 0.2, 0.2],
                    "GpuActive": [7.0, 7.1, 6.9, 7.0],
                    "CpuBusy": [3.0, 3.1, 2.9, 3.0],
                    "PcLatency": [16.5, 16.8, 16.4, 16.6],
                    "PresentMode": [1, 1, 1, 1],
                },
                "SensorData2": {
                    "MeasureTime": {"Values": [0.0, 1.0]},
                    "GpuUsage": {"Values": [95.0, 96.0]},
                    "GpuPower": {"Values": [300.0, 305.0]},
                    "GpuTemp": {"Values": [64.0, 65.0]},
                },
            }
        ],
    }
    return json.dumps(doc).encode("utf-8")


class TestPhase2BIdentityAndWorkflows(unittest.TestCase):
    def test_live_capture_ingestion_paths_populate_provenance(self) -> None:
        """Verify import_osltt_direct, import_presentmon_bytes, and import_capframex_bytes stamp uid/author/instance."""
        with tempfile.TemporaryDirectory(prefix="bp_live_prov_") as td:
            root = Path(td)
            db_path = root / "live.db"
            set_path = root / "lab_settings.json"
            aid = str(uuid.uuid4())
            save_local_author("Live Tester", author_id=aid, settings_path=set_path)
            init_db(db_path, settings_path=set_path)

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
                app_id = services.save_application({"title": "Live Game", "executable_name": "Game.exe"})
                disp_id = services.save_display(
                    {
                        "model": "Live OLED",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 240.0,
                        "max_resolution_w": 2560,
                        "max_resolution_h": 1440,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                proj_id = services.create_project("Live Capture Study")
                tc_id = services.save_test_case(
                    {
                        "project_id": proj_id,
                        "application_id": app_id,
                        "display_id": disp_id,
                        "tested_refresh_rate_hz": 240.0,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "input_stimulus": "CLICK",
                        "status": "PLANNED",
                    }
                )

                run_osltt = services.import_osltt_direct(
                    tc_id,
                    file_name="direct_run_1.csv",
                    file_hash="direct-hash-1",
                    measurements=[
                        {"shot_number": 1, "click_time_ms": 0.05, "processing_latency_ms": 20.0, "display_latency_ms": 5.0, "total_system_input_lag_ms": 25.05},
                        {"shot_number": 2, "click_time_ms": 0.05, "processing_latency_ms": 20.5, "display_latency_ms": 5.1, "total_system_input_lag_ms": 25.65},
                    ],
                    trigger_mode="CLICK",
                    sensor_type="PHOTODIODE",
                    osltt_version="2.1",
                )
                run_pm = services.import_presentmon_bytes(
                    tc_id,
                    _minimal_presentmon_csv(),
                    filename="pm_bridge_1.csv",
                    ingest_method="FOLDER_WATCH",
                )
                services.import_capframex_bytes(
                    run_osltt,
                    _minimal_capframex_json(),
                    filename="cfx_watch_1.json",
                    ingest_method="FOLDER_WATCH",
                )

            with get_connection(db_path) as conn:
                inst_id = get_db_instance_id(conn)
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

                runs = conn.execute(
                    "SELECT id, uid, author_id, origin_instance_id FROM test_run ORDER BY id ASC;"
                ).fetchall()
                self.assertEqual({int(r["id"]) for r in runs}, {run_osltt, run_pm})
                for r in runs:
                    self.assertEqual(uuid.UUID(str(r["uid"])).version, 7)
                    self.assertEqual(str(r["author_id"]), aid)
                    self.assertEqual(str(r["origin_instance_id"]), inst_id)

                caps = conn.execute(
                    "SELECT id, source_system, uid, author_id, origin_instance_id FROM hub_capture ORDER BY id ASC;"
                ).fetchall()
                self.assertEqual({str(c["source_system"]) for c in caps}, {"OSLTT", "PRESENTMON", "CAPFRAMEX"})
                for c in caps:
                    self.assertEqual(uuid.UUID(str(c["uid"])).version, 7)
                    self.assertEqual(str(c["author_id"]), aid)
                    self.assertEqual(str(c["origin_instance_id"]), inst_id)

    def test_update_local_persona_updates_settings_and_db_preserving_author_id(self) -> None:
        """Changing local author_name updates both lab_settings.json and hub_author without changing author_id."""
        with tempfile.TemporaryDirectory(prefix="bp_persona_upd_") as td:
            root = Path(td)
            db_path = root / "persona.db"
            set_path = root / "lab_settings.json"
            orig_aid = str(uuid.uuid4())
            save_local_author("Original Name", author_id=orig_aid, settings_path=set_path)
            init_db(db_path, settings_path=set_path)

            with get_connection(db_path) as conn:
                conn.execute(
                    "UPDATE hub_author SET updated_at = '2026-01-01T00:00:00+00:00' WHERE author_id = ?;",
                    (orig_aid,),
                )

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
                res = services.update_local_persona("Updated Persona Name", settings_path=set_path)
                ident = services.get_identity_summary()

            self.assertEqual(res["author_id"], orig_aid)
            self.assertEqual(res["author_name"], "Updated Persona Name")
            self.assertEqual(ident["author_id"], orig_aid)
            self.assertEqual(ident["author_name"], "Updated Persona Name")
            self.assertFalse(ident["is_multi_author"])

            # Verify lab_settings.json persisted the new name with unchanged author_id
            raw_set = json.loads(set_path.read_text(encoding="utf-8"))
            self.assertEqual(raw_set["author_id"], orig_aid)
            self.assertEqual(raw_set["author_name"], "Updated Persona Name")

            # Verify hub_author updated display_name and bumped updated_at
            with get_connection(db_path) as conn:
                row = conn.execute("SELECT * FROM hub_author WHERE author_id = ?;", (orig_aid,)).fetchone()
                self.assertEqual(row["display_name"], "Updated Persona Name")
                self.assertNotEqual(row["updated_at"], "2026-01-01T00:00:00+00:00")

    def test_inspect_preview_backup_filename_and_report_formatting_helpers(self) -> None:
        """Verify UI workflow helpers: inspect_source_database, bundle filename, pre-merge backup, report lines."""
        fixed_now = datetime(2026, 12, 25, 14, 30, 45, tzinfo=timezone.utc)
        self.assertEqual(
            build_bundle_filename(["Cyberpunk 2077 — DLSS 4"], now=fixed_now),
            "back_porch_bundle_cyberpunk_2077_dlss_4_20261225.db",
        )
        self.assertEqual(
            build_bundle_filename(["Study Alpha", "Study Beta", "Study Gamma"], now=fixed_now),
            "back_porch_bundle_study_alpha_plus_2_20261225.db",
        )
        self.assertEqual(
            build_bundle_filename([], now=fixed_now),
            "back_porch_bundle_projects_20261225.db",
        )

        rep = MergeReport(
            source_db="src.db",
            target_db="dst.db",
            dry_run=True,
            authors_added=1,
            catalog_added=3,
            hardware_added=2,
            hardware_reused=1,
            projects_added=1,
            projects_matched=1,
            cases_added=4,
            cases_skipped=2,
            runs_added=8,
            runs_skipped=1,
            captures_added=6,
            captures_skipped=2,
            satellites_copied=24,
        )
        lines = format_merge_report_lines(rep)
        self.assertTrue(any("Authors: +1 new" in ln for ln in lines))
        self.assertTrue(any("Projects: +1 new, 1 matched" in ln for ln in lines))
        self.assertTrue(any("Captures: +6 new, 2 skipped (24 satellite rows)" in ln for ln in lines))
        self.assertTrue(any("Reference Catalog: +3 new entries" in ln for ln in lines))

        with tempfile.TemporaryDirectory(prefix="bp_ui_helpers_") as td:
            root = Path(td)
            src_db = root / "incoming.db"
            aid = str(uuid.uuid4())
            init_db(src_db, author_id=aid, author_name="External Alice")
            with patch.object(services, "get_connection", side_effect=lambda: get_connection(src_db)):
                app_id = services.save_application({"title": "Inspect Game"})
                disp_id = services.save_display(
                    {
                        "model": "Inspect OLED",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 240.0,
                        "max_resolution_w": 2560,
                        "max_resolution_h": 1440,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                pid = services.create_project("Incoming Study")
                tc_id = services.save_test_case(
                    {
                        "project_id": pid,
                        "application_id": app_id,
                        "display_id": disp_id,
                        "tested_refresh_rate_hz": 240.0,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "status": "COMPLETED",
                    }
                )
                services.import_presentmon_bytes(tc_id, _minimal_presentmon_csv(), filename="pm.csv")

            mtime_before = src_db.stat().st_mtime_ns
            info = inspect_source_database(src_db)
            self.assertEqual(src_db.stat().st_mtime_ns, mtime_before)
            self.assertEqual(info["file_name"], "incoming.db")
            self.assertEqual(info["total_projects"], 1)
            self.assertEqual(info["total_cases"], 1)
            self.assertEqual(info["total_captures"], 1)
            self.assertEqual(info["projects"][0]["name"], "Incoming Study")
            self.assertEqual(info["projects"][0]["author_name"], "External Alice")
            self.assertEqual(info["projects"][0]["case_count"], 1)
            self.assertEqual(info["projects"][0]["capture_count"], 1)

            # Pre-merge backup creates valid timestamped SQLite snapshot and handles collisions
            bak1 = create_pre_merge_backup(src_db, now=fixed_now)
            bak2 = create_pre_merge_backup(src_db, now=fixed_now)
            self.assertEqual(bak1.name, "incoming.db.pre_merge_20261225_143045.bak")
            self.assertEqual(bak2.name, "incoming.db.pre_merge_20261225_143045_2.bak")
            with closing(sqlite3.connect(bak1)) as bconn:
                self.assertEqual(int(bconn.execute("SELECT COUNT(*) FROM project;").fetchone()[0]), 1)

    def test_local_first_hardware_sorting_owner_labels_and_multi_author_filters(self) -> None:
        """Verify local hardware sorts first, imported hardware gets owner suffix, and filters/labels disambiguate authors."""
        with tempfile.TemporaryDirectory(prefix="bp_hw_guard_") as td:
            root = Path(td)
            db_a = root / "alice.db"
            db_b = root / "bob.db"
            aid_a = str(uuid.uuid4())
            aid_b = str(uuid.uuid4())

            init_db(db_a, author_id=aid_a, author_name="Alice")
            init_db(db_b, author_id=aid_b, author_name="Bob")

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_a)):
                app_a = services.save_application({"title": "Shared Game"})
                disp_a = services.save_display(
                    {
                        "model": "Alice OLED",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 240.0,
                        "max_resolution_w": 2560,
                        "max_resolution_h": 1440,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                sys_a = services.save_system_profile({"cpu": "9800X3D", "gpu": "RTX 5090", "tuning_notes": "Main PC"})
                proj_a = services.create_project("Alice Project")
                services.save_test_case(
                    {
                        "project_id": proj_a,
                        "application_id": app_a,
                        "system_profile_id": sys_a,
                        "display_id": disp_a,
                        "tested_refresh_rate_hz": 240.0,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "status": "COMPLETED",
                    }
                )

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_b)):
                app_b = services.save_application({"title": "Shared Game"})
                disp_b = services.save_display(
                    {
                        "model": "Bob OLED",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 360.0,
                        "max_resolution_w": 2560,
                        "max_resolution_h": 1440,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                sys_b = services.save_system_profile({"cpu": "9800X3D", "gpu": "RTX 5090", "tuning_notes": "Main PC"})
                proj_b = services.create_project("Bob Project")
                services.save_test_case(
                    {
                        "project_id": proj_b,
                        "application_id": app_b,
                        "system_profile_id": sys_b,
                        "display_id": disp_b,
                        "tested_refresh_rate_hz": 360.0,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "status": "COMPLETED",
                    }
                )

            # Merge Bob into Alice (Bob's profiles get higher local integer IDs!)
            merge_database(db_a, db_b)
            services.invalidate_summary_cache()

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_a)):
                rd = services.get_reference_data()

            self.assertTrue(rd["is_multi_author"])
            self.assertEqual(rd["local_author_id"], aid_a)

            # Alice's local display & system profile MUST come FIRST (before Bob's higher-ID imported profiles)
            self.assertEqual(rd["displays"][0]["model"], "Alice OLED")
            self.assertTrue(rd["displays"][0]["is_local_owner"])
            self.assertEqual(rd["displays"][1]["model"], "Bob OLED")
            self.assertFalse(rd["displays"][1]["is_local_owner"])

            self.assertEqual(rd["system_profiles"][0]["author_id"], aid_a)
            self.assertEqual(rd["system_profiles"][1]["author_id"], aid_b)

            # Hardware dropdown option loaders label Bob's imported hardware clearly with "(Bob)"
            disp_opts = dict(_load_displays(rd))
            sys_opts = dict(_load_systems(rd))
            self.assertNotIn("(Alice)", disp_opts[rd["displays"][0]["id"]])
            self.assertTrue(disp_opts[rd["displays"][1]["id"]].endswith("(Bob)"))
            self.assertNotIn("(Alice)", sys_opts[rd["system_profiles"][0]["id"]])
            self.assertTrue(sys_opts[rd["system_profiles"][1]["id"]].endswith("(Bob)"))

            # Workbench author filter matches "all", "mine", and explicit author_id
            tc_alice = {"id": 1, "author_id": aid_a, "author_name": "Alice", "tested_app": "Shared Game", "tech_stack": []}
            tc_bob = {"id": 2, "author_id": aid_b, "author_name": "Bob", "tested_app": "Shared Game", "tech_stack": []}
            self.assertTrue(_case_matches_filters(tc_alice, {}, "", author_filter="mine", local_author_id=aid_a))
            self.assertFalse(_case_matches_filters(tc_bob, {}, "", author_filter="mine", local_author_id=aid_a))
            self.assertTrue(_case_matches_filters(tc_bob, {}, "", author_filter=aid_b, local_author_id=aid_a))

            # Chart Studio invariants: single-author omits [Author]; mixed-author includes [Author]
            inv_single = analyze_case_invariants([tc_alice], rd)
            self.assertIn("author", inv_single["common_set"])
            self.assertFalse(any("[Alice]" in ln for ln in case_label_lines(tc_alice, inv_single["common_set"])))

            inv_mixed = analyze_case_invariants([tc_alice, tc_bob], rd)
            self.assertNotIn("author", inv_mixed["common_set"])
            self.assertTrue(any("[Alice]" in ln for ln in case_label_lines(tc_alice, inv_mixed["common_set"])))
            self.assertTrue(any("[Bob]" in ln for ln in case_label_lines(tc_bob, inv_mixed["common_set"])))

    def test_publish_release_prunes_unpublished_authors_and_passes_fk_check(self) -> None:
        """Public release ZIP preserves published author provenance and prunes unpublished remote authors."""
        with tempfile.TemporaryDirectory(prefix="bp_pub_auth_") as td:
            root = Path(td)
            db_a = root / "alice.db"
            db_b = root / "bob.db"
            out_zip = root / "public_release.zip"
            aid_a = str(uuid.uuid4())
            aid_b = str(uuid.uuid4())

            init_db(db_a, author_id=aid_a, author_name="Published Alice")
            init_db(db_b, author_id=aid_b, author_name="Unpublished Bob")

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_a)):
                app_a = services.save_application({"title": "Pub Game"})
                disp_a = services.save_display(
                    {
                        "model": "Alice OLED",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 240.0,
                        "max_resolution_w": 2560,
                        "max_resolution_h": 1440,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                proj_a = services.create_project("Public Study")
                services.set_project_published(proj_a, True)
                tc_a = services.save_test_case(
                    {
                        "project_id": proj_a,
                        "application_id": app_a,
                        "display_id": disp_a,
                        "tested_refresh_rate_hz": 240.0,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "status": "COMPLETED",
                    }
                )
                services.import_presentmon_bytes(tc_a, _minimal_presentmon_csv(), filename="alice_pm.csv")

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_b)):
                app_b = services.save_application({"title": "Pub Game"})
                disp_b = services.save_display(
                    {
                        "model": "Bob Private Display",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 360.0,
                        "max_resolution_w": 2560,
                        "max_resolution_h": 1440,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                proj_b = services.create_project("Unpublished Bob Study")
                tc_b = services.save_test_case(
                    {
                        "project_id": proj_b,
                        "application_id": app_b,
                        "display_id": disp_b,
                        "tested_refresh_rate_hz": 360.0,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "status": "COMPLETED",
                    }
                )
                services.import_presentmon_bytes(tc_b, _minimal_presentmon_csv(), filename="bob_pm.csv")

            merge_database(db_a, db_b)
            publish_release(
                "multi-author-clean",
                db_path=db_a,
                settings_path=root / "missing.json",
                out_zip=out_zip,
                include_raw_captures=False,
            )

            extracted = root / "release_db.db"
            with zipfile.ZipFile(out_zip, "r") as zf:
                extracted.write_bytes(zf.read("back_porch.db"))

            with closing(sqlite3.connect(extracted)) as conn:
                conn.row_factory = sqlite3.Row
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])
                authors = [dict(r) for r in conn.execute("SELECT author_id, display_name FROM hub_author;").fetchall()]
                self.assertEqual(len(authors), 1)
                self.assertEqual(authors[0]["author_id"], aid_a)
                self.assertEqual(authors[0]["display_name"], "Published Alice")
                disp_models = [str(r["model"]) for r in conn.execute("SELECT model FROM display;").fetchall()]
                self.assertEqual(disp_models, ["Alice OLED"])

    def test_upload_reader_supports_nicegui_4_file_and_legacy_content_events(self) -> None:
        """Verify _read_upload_bytes (used by Identity & Merge upload) handles NiceGUI 4.x and 2.x events."""
        import asyncio
        import io
        from types import SimpleNamespace
        from ui.helpers import _read_upload_bytes

        class _NiceGui4File:
            name = "back_porch_bundle_test_20261225.db"

            async def read(self) -> bytes:
                return b"SQLite format 3\x00"

        ev4 = SimpleNamespace(file=_NiceGui4File())
        data4, name4 = asyncio.run(_read_upload_bytes(ev4))
        self.assertEqual(data4, b"SQLite format 3\x00")
        self.assertEqual(name4, "back_porch_bundle_test_20261225.db")

        ev2 = SimpleNamespace(name="legacy.db", content=io.BytesIO(b"SQLite format 3\x00"))
        data2, name2 = asyncio.run(_read_upload_bytes(ev2))
        self.assertEqual(data2, b"SQLite format 3\x00")
        self.assertEqual(name2, "legacy.db")

    def test_guard_refreshable_skips_deleted_containers_cleanly(self) -> None:
        """Verify guard_refreshable skips calling .refresh() when all NiceGUI target containers are deleted."""
        from types import SimpleNamespace
        from ui.refresh_coalescer import guard_refreshable

        called = {"count": 0}

        class _FakeRefreshable:
            def __init__(self, deleted: bool) -> None:
                self.targets = [SimpleNamespace(container=SimpleNamespace(is_deleted=deleted))]

            def refresh(self) -> None:
                called["count"] += 1

        dead = _FakeRefreshable(deleted=True)
        guard_refreshable(dead)()
        self.assertEqual(called["count"], 0)

        live = _FakeRefreshable(deleted=False)
        guard_refreshable(live)()
        self.assertEqual(called["count"], 1)


if __name__ == "__main__":
    unittest.main()
