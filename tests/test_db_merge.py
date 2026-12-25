from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import uuid

from capture.watcher import CaptureSettings
import db
from db import (
    PROVENANCE_TABLES,
    generate_uuid7,
    get_connection,
    get_db_instance_id,
    get_db_meta,
    init_db,
    write_cfx_frame_series,
    write_hwinfo_series,
    write_pm_frame_series,
)
from db_merge import (
    MergeCompatibilityError,
    export_project_bundle,
    merge_database,
)
from identity import load_or_create_local_author, save_local_author
import services


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_author_workspace(
    db_path: Path,
    *,
    author_id: str,
    author_name: str,
    settings_path: Path,
    project_name: str,
    app_title: str = "Cyberpunk 2077",
    app_exe: str = "Cyberpunk2077.exe",
    scene_name: str = "Dogtown Market",
    pc_label_cpu: str = "Main PC CPU 9800X3D",
    pc_label_gpu: str = "Main PC GPU RTX 5090",
    display_model: str = "Main OLED 240Hz",
    case_cap: int = 120,
    pm_latencies: tuple[float, ...] = (18.5, 19.0, 18.8, 19.2, 18.7),
    osltt_shots: tuple[float, ...] = (28.1, 28.4, 28.0, 28.5, 28.2),
    file_tag: str = "run1",
) -> dict[str, object]:
    """Initialize a DB for a simulated author and seed Tier 1/2/3 + binary satellites via `services`."""
    save_local_author(author_name, author_id=author_id, settings_path=settings_path)
    init_db(db_path, settings_path=settings_path)

    with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
        app_id = services.save_application({"title": app_title, "executable_name": app_exe})
        ver_id = services.save_application_version(
            {"application_id": app_id, "version_label": "2.21", "release_notes": "Patch 2.21"}
        )
        scene_id = services.create_application_scene(
            app_id,
            name=scene_name,
            load_profile="GPU-Heavy",
            route_notes="Walk down the main avenue",
        )
        services.save_application_setting_def(
            {
                "application_id": app_id,
                "setting_key": "ray_tracing",
                "display_label": "Ray Tracing",
                "value_type": "choice",
                "allowed_values": ["Off", "Ultra", "Overdrive"],
            }
        )
        preset_id = services.save_application_preset(
            {
                "application_id": app_id,
                "name": "RT Overdrive",
                "settings_json": {"ray_tracing": "Overdrive"},
            }
        )

        # Look up two canonical technologies and create pipeline configs
        with get_connection(db_path) as conn:
            dlss_sr_id = int(
                conn.execute("SELECT id FROM pipeline_technology WHERE slug = 'dlss_sr';").fetchone()["id"]
            )
            reflex_id = int(
                conn.execute("SELECT id FROM pipeline_technology WHERE slug = 'reflex';").fetchone()["id"]
            )
        services.set_app_tech_compatibility(app_id, [dlss_sr_id, reflex_id], configured=True)
        cfg_sr_id = services.save_tech_config(
            {
                "technology_id": dlss_sr_id,
                "mode": "ON",
                "scaling_mode": "Quality",
                "render_scale_pct": 67.0,
                "model_preset": "Preset K",
                "model_variant": "Transformer",
            }
        )
        cfg_ref_id = services.save_tech_config(
            {
                "technology_id": reflex_id,
                "mode": "BOOST",
            }
        )

        # Tier 2 Personal Hardware Inventory
        os_id = services.save_operating_system({"type": "Windows", "distro": "Pro", "version": "11 24H2"})
        sys_id = services.save_system_profile(
            {
                "cpu": pc_label_cpu,
                "gpu": pc_label_gpu,
                "ram": "64GB DDR5-6000",
                "tuning_notes": "Main PC",
                "gpu_tdp_w": 575.0,
            }
        )
        disp_id = services.save_display(
            {
                "model": display_model,
                "display_panel_type": "OLED",
                "max_refresh_rate": 240.0,
                "max_resolution_w": 2560,
                "max_resolution_h": 1440,
                "vrr_type": "G-sync-compatible/Freesync",
                "vrr_min_hz": 48.0,
            }
        )
        periph_id = services.save_peripheral(
            {
                "model": "Superlight 2",
                "type": "MOUSE",
                "polling_rate_hz": 4000,
                "connection_method": "RADIO",
            }
        )

        # Tier 3 Project + Test Case (with 2-stage pipeline tech stack)
        proj_id = services.create_project(project_name, description=f"Owned by {author_name}")
        tc_id = services.save_test_case(
            {
                "project_id": proj_id,
                "application_id": app_id,
                "application_version_id": ver_id,
                "application_preset_id": preset_id,
                "scene_id": scene_id,
                "setting_overrides_json": {"ray_tracing": "Ultra"},
                "operating_system_id": os_id,
                "system_profile_id": sys_id,
                "gpu_driver_version": "572.83",
                "display_id": disp_id,
                "peripheral_id": periph_id,
                "tested_resolution_w": 2560,
                "tested_resolution_h": 1440,
                "tested_refresh_rate_hz": 240.0,
                "tested_v_sync_condition": "OFF",
                "tested_vrr_condition": True,
                "tested_framerate_cap": case_cap,
                "tested_framerate_cap_provider": "RTSS",
                "input_stimulus": "CLICK",
                "input_action": "Left Click",
                "tech_config_ids": [cfg_sr_id, cfg_ref_id],
                "status": "COMPLETED",
            }
        )

        # Tier 3 Test Run + Captures + Binary Satellites (PM, OSLTT + waveform, CFX, HWiNFO, Env)
        with get_connection(db_path) as conn:
            now = "2026-12-25T12:00:00+00:00"
            run_id = services._upsert_row(
                conn,
                "test_run",
                {
                    "test_case_id": tc_id,
                    "title": f"{file_tag} run",
                    "run_timestamp": now,
                    "note": f"Captured by {author_name}",
                },
            )
            pm_cap_id = services._upsert_row(
                conn,
                "hub_capture",
                {
                    "source_system": "PRESENTMON",
                    "file_hash": f"pm-hash-{author_name}-{file_tag}",
                    "file_name": f"{file_tag}_pm.csv",
                    "ingest_method": "FILE_IMPORT",
                    "captured_at": now,
                },
            )
            conn.execute(
                "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                (run_id, pm_cap_id, now),
            )
            conn.execute(
                """
                INSERT INTO sat_pm_hw_telemetry (capture_id, avg_gpu_power_w, avg_gpu_load_pct, avg_gpu_clock_mhz)
                VALUES (?, 320.5, 98.2, 2850);
                """,
                (pm_cap_id,),
            )
            conn.execute(
                """
                INSERT INTO sat_pm_frametime (
                    capture_id, app_exe, present_mode, total_frames, avg_ms_between_presents, p99_ms_between_presents
                ) VALUES (?, ?, 'Hardware: Independent Flip', ?, 8.33, 9.90);
                """,
                (pm_cap_id, app_exe, len(pm_latencies)),
            )
            write_pm_frame_series(
                conn,
                pm_cap_id,
                {
                    "frame_idx": list(range(1, len(pm_latencies) + 1)),
                    "time_in_seconds": [i * 0.00833 for i in range(1, len(pm_latencies) + 1)],
                    "pc_latency_ms": list(pm_latencies),
                    "is_excluded": [0] * len(pm_latencies),
                },
            )
            write_hwinfo_series(
                conn,
                pm_cap_id,
                {"time_s": [0.0, 1.0, 2.0], "gpu_temp_c": [61.0, 62.5, 63.0]},
                summary={"gpu_temp_c": {"avg": 62.17, "min": 61.0, "max": 63.0}},
            )
            conn.execute(
                """
                INSERT INTO sat_run_environment (
                    capture_id, gpu_name, gpu_driver_version, os_version, display_refresh_hz, capture_source
                ) VALUES (?, ?, '572.83', 'Windows 11 24H2', 240.0, 'PRESENTMON_BRIDGE');
                """,
                (pm_cap_id, pc_label_gpu),
            )

            osltt_cap_id = services._upsert_row(
                conn,
                "hub_capture",
                {
                    "source_system": "OSLTT",
                    "file_hash": f"osltt-hash-{author_name}-{file_tag}",
                    "file_name": f"{file_tag}_osltt.csv",
                    "ingest_method": "DIRECT_SERIAL",
                    "captured_at": now,
                },
            )
            conn.execute(
                "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                (run_id, osltt_cap_id, now),
            )
            conn.execute(
                """
                INSERT INTO sat_osltt_meta (capture_id, trigger_mode, sensor_type, osltt_version)
                VALUES (?, 'CLICK', 'PHOTODIODE', '2.1');
                """,
                (osltt_cap_id,),
            )
            for idx, ms in enumerate(osltt_shots, start=1):
                conn.execute(
                    """
                    INSERT INTO sat_osltt_latency (
                        capture_id, shot_number, click_time_ms, processing_latency_ms,
                        display_latency_ms, total_system_input_lag_ms, is_excluded
                    ) VALUES (?, ?, 0.05, 22.0, ?, ?, 0);
                    """,
                    (osltt_cap_id, idx, round(ms - 22.05, 3), ms),
                )
            conn.execute(
                """
                INSERT INTO sat_osltt_waveform (
                    capture_id, shot_index, sample_count, sample_interval_us, adc_blob
                ) VALUES (?, 1, 4, 100.0, ?);
                """,
                (osltt_cap_id, b"\x01\x02\x03\x04\xfe\xff"),
            )

            # Also seed a project_run_queue row
            conn.execute(
                """
                INSERT INTO project_run_queue (project_id, block_index, position, test_case_id, status, completed_run_id)
                VALUES (?, 1, 0, ?, 'completed', ?);
                """,
                (proj_id, tc_id, run_id),
            )

            proj_uid = str(conn.execute("SELECT uid FROM project WHERE id = ?;", (proj_id,)).fetchone()["uid"])
            tc_uid = str(conn.execute("SELECT uid FROM test_case WHERE id = ?;", (tc_id,)).fetchone()["uid"])
            run_uid = str(conn.execute("SELECT uid FROM test_run WHERE id = ?;", (run_id,)).fetchone()["uid"])
            pm_cap_uid = str(conn.execute("SELECT uid FROM hub_capture WHERE id = ?;", (pm_cap_id,)).fetchone()["uid"])
            osltt_cap_uid = str(
                conn.execute("SELECT uid FROM hub_capture WHERE id = ?;", (osltt_cap_id,)).fetchone()["uid"]
            )
            sys_uid = str(conn.execute("SELECT uid FROM system_profile WHERE id = ?;", (sys_id,)).fetchone()["uid"])
            pm_blob = bytes(
                conn.execute("SELECT payload FROM sat_pm_frame_series WHERE capture_id = ?;", (pm_cap_id,)).fetchone()[
                    "payload"
                ]
            )
            instance_id = get_db_instance_id(conn)

    return {
        "instance_id": instance_id,
        "author_id": author_id,
        "proj_id": proj_id,
        "proj_uid": proj_uid,
        "tc_id": tc_id,
        "tc_uid": tc_uid,
        "run_id": run_id,
        "run_uid": run_uid,
        "pm_cap_id": pm_cap_id,
        "pm_cap_uid": pm_cap_uid,
        "pm_blob": pm_blob,
        "osltt_cap_id": osltt_cap_id,
        "osltt_cap_uid": osltt_cap_uid,
        "sys_id": sys_id,
        "sys_uid": sys_uid,
        "app_id": app_id,
        "disp_id": disp_id,
        "os_id": os_id,
        "periph_id": periph_id,
    }


class TestIdentityPrimitives(unittest.TestCase):
    def test_uuid7_format_version_variant_and_strict_monotonicity(self) -> None:
        batch = [generate_uuid7() for _ in range(3000)]
        self.assertEqual(len(set(batch)), len(batch))
        # Strict lexicographic monotonicity across tight burst within same millisecond
        self.assertEqual(batch, sorted(batch))
        for raw in batch[:50]:
            parsed = uuid.UUID(raw)
            self.assertEqual(parsed.version, 7)
            self.assertEqual(parsed.variant, uuid.RFC_4122)

    def test_lab_settings_author_persistence_and_capture_settings_safety(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_ident_set_") as td:
            settings_path = Path(td) / "lab_settings.json"
            settings_path.write_text(json.dumps({"pair_window_s": 75, "ui_density": "compact"}), encoding="utf-8")

            aid1, name1 = load_or_create_local_author(settings_path)
            self.assertEqual(uuid.UUID(aid1).version, 4)
            self.assertTrue(bool(name1))

            # Second load returns the exact same generated author_id without changing existing keys
            aid2, name2 = load_or_create_local_author(settings_path)
            self.assertEqual((aid1, name1), (aid2, name2))
            saved_raw = json.loads(settings_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_raw["pair_window_s"], 75)
            self.assertEqual(saved_raw["ui_density"], "compact")

            # CaptureSettings.load + save preserves author_id and author_name
            save_local_author("Alice Tester", author_id=aid1, settings_path=settings_path)
            cs = CaptureSettings.load(settings_path)
            self.assertEqual(cs.author_id, aid1)
            self.assertEqual(cs.author_name, "Alice Tester")
            cs.pair_window_s = 120
            cs.save(settings_path)

            after = json.loads(settings_path.read_text(encoding="utf-8"))
            self.assertEqual(after["author_id"], aid1)
            self.assertEqual(after["author_name"], "Alice Tester")
            self.assertEqual(after["pair_window_s"], 120)


class TestDbMigrationAndMergeEngine(unittest.TestCase):
    def test_1_legacy_db_migration_and_deterministic_backfill(self) -> None:
        """Legacy v2 DB without uid/author_id/instance_id migrates cleanly, backfills UUIDv7s, preserves FKs."""
        with tempfile.TemporaryDirectory(prefix="bp_legacy_mig_") as td:
            root = Path(td)
            legacy_db = root / "legacy_v2.db"
            settings_a = root / "settings_a.json"
            author_a = str(uuid.uuid4())
            save_local_author("Author Legacy", author_id=author_a, settings_path=settings_a)

            # Construct a legacy v2 SQLite DB lacking db_meta, hub_author, uid, author_id, origin_instance_id
            with closing(sqlite3.connect(legacy_db)) as conn:
                conn.executescript(
                    """
                    PRAGMA foreign_keys = ON;
                    PRAGMA user_version = 2;
                    CREATE TABLE project (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        description TEXT,
                        target_runs_per_case INTEGER NOT NULL DEFAULT 3,
                        min_valid_shots_per_run INTEGER NOT NULL DEFAULT 30,
                        ts_created TEXT NOT NULL,
                        ts_last_modified TEXT NOT NULL
                    );
                    CREATE TABLE operating_system (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        type TEXT NOT NULL,
                        distro TEXT,
                        version TEXT NOT NULL
                    );
                    CREATE TABLE system_profile (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        cpu TEXT NOT NULL,
                        gpu TEXT NOT NULL,
                        gpu_driver TEXT
                    );
                    CREATE TABLE display (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        model TEXT NOT NULL,
                        display_panel_type TEXT NOT NULL,
                        max_refresh_rate REAL NOT NULL,
                        max_resolution_w INTEGER NOT NULL,
                        max_resolution_h INTEGER NOT NULL,
                        vrr_type TEXT NOT NULL,
                        vrr_min_hz REAL
                    );
                    CREATE TABLE peripheral (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        model TEXT NOT NULL,
                        type TEXT NOT NULL,
                        polling_rate_hz INTEGER,
                        connection_method TEXT NOT NULL
                    );
                    CREATE TABLE application (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        title TEXT NOT NULL,
                        executable_name TEXT,
                        version TEXT
                    );
                    CREATE TABLE pipeline_technology (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL UNIQUE,
                        vendor TEXT NOT NULL,
                        integration_layer TEXT NOT NULL,
                        mechanism TEXT NOT NULL,
                        reduces_latency INTEGER NOT NULL DEFAULT 0,
                        generates_frames INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE TABLE pipeline_tech_config (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        technology_id INTEGER NOT NULL REFERENCES pipeline_technology(id),
                        app_version TEXT,
                        model_version TEXT,
                        quality_preset TEXT,
                        mode TEXT NOT NULL DEFAULT 'ON',
                        multiplier REAL,
                        target_fps INTEGER,
                        extra_params TEXT
                    );
                    CREATE TABLE test_case (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        project_id INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
                        application_id INTEGER NOT NULL REFERENCES application(id),
                        operating_system_id INTEGER REFERENCES operating_system(id),
                        system_profile_id INTEGER REFERENCES system_profile(id),
                        display_id INTEGER NOT NULL REFERENCES display(id),
                        peripheral_id INTEGER REFERENCES peripheral(id),
                        tested_resolution_w INTEGER,
                        tested_resolution_h INTEGER,
                        tested_refresh_rate_hz REAL NOT NULL,
                        tested_v_sync_condition TEXT NOT NULL,
                        tested_v_sync_provider TEXT,
                        tested_vrr_condition INTEGER NOT NULL DEFAULT 1,
                        tested_framerate_cap INTEGER,
                        tested_framerate_cap_provider TEXT,
                        input_stimulus TEXT,
                        input_action TEXT,
                        tech_stack_key TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL DEFAULT 'PLANNED'
                    );
                    CREATE TABLE lnk_case_tech_config (
                        test_case_id INTEGER NOT NULL REFERENCES test_case(id) ON DELETE CASCADE,
                        tech_config_id INTEGER NOT NULL REFERENCES pipeline_tech_config(id),
                        pipeline_order INTEGER NOT NULL,
                        PRIMARY KEY (test_case_id, tech_config_id)
                    );
                    CREATE TABLE test_run (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        test_case_id INTEGER NOT NULL REFERENCES test_case(id) ON DELETE CASCADE,
                        title TEXT NOT NULL,
                        run_timestamp TEXT NOT NULL,
                        note TEXT
                    );
                    CREATE TABLE hub_capture (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        source_system TEXT NOT NULL,
                        file_hash TEXT NOT NULL,
                        file_name TEXT NOT NULL,
                        ingest_method TEXT NOT NULL DEFAULT 'FILE_IMPORT',
                        captured_at TEXT NOT NULL,
                        UNIQUE (source_system, file_hash)
                    );
                    CREATE TABLE lnk_run_capture (
                        test_run_id INTEGER NOT NULL REFERENCES test_run(id) ON DELETE CASCADE,
                        capture_id INTEGER NOT NULL REFERENCES hub_capture(id),
                        linked_at TEXT NOT NULL,
                        PRIMARY KEY (test_run_id, capture_id)
                    );
                    CREATE TABLE sat_osltt_meta (capture_id INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE, trigger_mode TEXT);
                    CREATE TABLE sat_osltt_latency (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        capture_id INTEGER NOT NULL REFERENCES hub_capture(id) ON DELETE CASCADE,
                        shot_number INTEGER NOT NULL,
                        click_time_ms REAL,
                        processing_latency_ms REAL,
                        display_latency_ms REAL,
                        total_system_input_lag_ms REAL NOT NULL,
                        is_excluded INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE TABLE sat_pm_hw_telemetry (
                        capture_id INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
                        avg_gpu_power_w REAL, avg_gpu_load_pct REAL, avg_gpu_temp_c REAL,
                        avg_vram_used_mb REAL, avg_cpu_load_pct REAL, avg_cpu_clock_mhz INTEGER,
                        avg_cpu_power_w REAL, avg_cpu_temp_c REAL
                    );
                    CREATE TABLE sat_pm_frametime (
                        capture_id INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
                        app_exe TEXT, present_runtime TEXT, present_mode TEXT, sync_interval INTEGER,
                        allows_tearing INTEGER, duration_s REAL, total_frames INTEGER, generated_frame_pct REAL,
                        avg_ms_between_presents REAL, p99_ms_between_presents REAL,
                        avg_ms_between_display_change REAL, p99_ms_between_display_change REAL,
                        avg_ms_until_displayed REAL, avg_ms_render_present_latency REAL,
                        avg_ms_gpu_latency REAL, avg_ms_gpu_busy REAL, avg_ms_gpu_wait REAL,
                        avg_ms_cpu_busy REAL, avg_ms_cpu_wait REAL, avg_abs_animation_error_ms REAL,
                        avg_flip_delay_ms REAL, pso_compile_count INTEGER, total_pso_compile_ms REAL
                    );
                    CREATE TABLE sat_cfx_hw_telemetry (
                        capture_id INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
                        avg_gpu_core_load_pct REAL, avg_gpu_power_limit_pct REAL, avg_gpu_power_w REAL,
                        avg_gpu_temp_c REAL, avg_cpu_core_clock_mhz INTEGER, avg_cpu_core_max_load_pct REAL,
                        avg_cpu_total_load_pct REAL, avg_cpu_power_w REAL, avg_cpu_temp_c REAL
                    );
                    CREATE TABLE sat_cfx_frametime (
                        capture_id INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
                        avg_gpu_active_ms REAL, avg_ms_between_presents REAL, p99_ms_between_presents REAL,
                        avg_ms_between_display_change REAL, p99_ms_between_display_change REAL,
                        avg_pc_latency_ms REAL
                    );

                    INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Legacy Project', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
                    INSERT INTO operating_system (type, version) VALUES ('Windows', '11');
                    INSERT INTO system_profile (cpu, gpu, gpu_driver) VALUES ('7800X3D', 'RTX 4090', '566.36');
                    INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type)
                        VALUES ('AW3423DW', 'OLED', 175, 3440, 1440, 'G-sync-Module');
                    INSERT INTO peripheral (model, type, polling_rate_hz, connection_method) VALUES ('GPX', 'MOUSE', 1000, 'RADIO');
                    INSERT INTO application (title, executable_name) VALUES ('Legacy Game', 'Legacy.exe');
                    INSERT INTO test_case (
                        project_id, application_id, operating_system_id, system_profile_id, display_id, peripheral_id,
                        tested_refresh_rate_hz, tested_v_sync_condition, status
                    ) VALUES (1, 1, 1, 1, 1, 1, 175, 'OFF', 'COMPLETED');
                    INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (1, 'Legacy Run 1', '2026-01-01T01:00:00Z');
                    INSERT INTO hub_capture (source_system, file_hash, file_name, captured_at) VALUES ('OSLTT', 'legacy-h1', 'legacy.csv', '2026-01-01T01:00:00Z');
                    INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (1, 1, '2026-01-01T01:00:00Z');
                    INSERT INTO sat_osltt_latency (capture_id, shot_number, total_system_input_lag_ms) VALUES (1, 1, 25.4);
                    """
                )
                conn.commit()

            # Migrate via init_db
            init_db(legacy_db, settings_path=settings_a)

            with get_connection(legacy_db) as conn:
                inst_id = get_db_instance_id(conn)
                self.assertIsNotNone(inst_id)
                self.assertEqual(uuid.UUID(inst_id).version, 4)

                auth_row = conn.execute("SELECT * FROM hub_author WHERE author_id = ?;", (author_a,)).fetchone()
                self.assertIsNotNone(auth_row)
                self.assertEqual(auth_row["display_name"], "Author Legacy")

                seen_uids: set[str] = set()
                for tbl in PROVENANCE_TABLES:
                    rows = conn.execute(f"SELECT id, uid, author_id, origin_instance_id FROM {tbl};").fetchall()
                    self.assertEqual(len(rows), 1, f"Expected 1 backfilled row in {tbl}")
                    r = rows[0]
                    self.assertEqual(uuid.UUID(r["uid"]).version, 7)
                    self.assertNotIn(r["uid"], seen_uids)
                    seen_uids.add(r["uid"])
                    self.assertEqual(r["author_id"], author_a)
                    self.assertEqual(r["origin_instance_id"], inst_id)

                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

            # Re-running init_db is strictly idempotent and preserves instance_id + all backfilled UIDs
            init_db(legacy_db, settings_path=settings_a)
            with get_connection(legacy_db) as conn:
                self.assertEqual(get_db_instance_id(conn), inst_id)
                uids_after = {
                    str(conn.execute(f"SELECT uid FROM {tbl} WHERE id = 1;").fetchone()["uid"])
                    for tbl in PROVENANCE_TABLES
                }
                self.assertEqual(uids_after, seen_uids)

    def test_2_independent_projects_merge_no_collisions_and_byte_exact_blobs(self) -> None:
        """Merge B into A: zero PK collisions, both 'Main PC' profiles coexist, apps conform on slug, blobs exact."""
        with tempfile.TemporaryDirectory(prefix="bp_merge_indep_") as td:
            root = Path(td)
            db_a = root / "author_a.db"
            db_b = root / "author_b.db"
            author_a = str(uuid.uuid4())
            author_b = str(uuid.uuid4())

            seed_a = _seed_author_workspace(
                db_a,
                author_id=author_a,
                author_name="Author A",
                settings_path=root / "set_a.json",
                project_name="Author A Study",
                pc_label_cpu="9800X3D",
                pc_label_gpu="RTX 5090",
                case_cap=120,
                pm_latencies=(17.1, 17.5, 17.3, 17.8, 17.4),
                file_tag="a_run1",
            )
            seed_b = _seed_author_workspace(
                db_b,
                author_id=author_b,
                author_name="Author B",
                settings_path=root / "set_b.json",
                project_name="Author B Study",
                pc_label_cpu="9800X3D",  # Identical hardware name/tuning ("Main PC") but different author & UID!
                pc_label_gpu="RTX 5090",
                case_cap=90,
                pm_latencies=(22.4, 22.9, 22.1, 23.0, 22.6),
                file_tag="b_run1",
            )

            report = merge_database(db_a, db_b)
            self.assertFalse(report.dry_run)
            self.assertEqual(report.authors_added, 1)
            self.assertEqual(report.projects_added, 1)
            self.assertEqual(report.projects_matched, 0)
            self.assertEqual(report.cases_added, 1)
            self.assertEqual(report.cases_skipped, 0)
            self.assertEqual(report.runs_added, 1)
            self.assertEqual(report.captures_added, 2)  # PM + OSLTT
            self.assertEqual(report.hardware_added, 4)  # OS, sys_profile, display, peripheral
            self.assertGreater(report.satellites_copied, 5)

            with get_connection(db_a) as conn:
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

                # Target DB's own instance_id was NOT overwritten
                self.assertEqual(get_db_instance_id(conn), seed_a["instance_id"])
                self.assertNotEqual(seed_a["instance_id"], seed_b["instance_id"])

                # Both authors present in hub_author
                authors = {
                    str(r["author_id"]): str(r["display_name"])
                    for r in conn.execute("SELECT author_id, display_name FROM hub_author;").fetchall()
                }
                self.assertEqual(authors[author_a], "Author A")
                self.assertEqual(authors[author_b], "Author B")

                # Both users' "Main PC" system profiles coexist without colliding
                sp_rows = conn.execute(
                    "SELECT id, uid, author_id, tuning_notes FROM system_profile ORDER BY id ASC;"
                ).fetchall()
                self.assertEqual(len(sp_rows), 2)
                self.assertEqual({r["uid"] for r in sp_rows}, {seed_a["sys_uid"], seed_b["sys_uid"]})
                self.assertEqual({r["author_id"] for r in sp_rows}, {author_a, author_b})

                # Catalog application conformed on slug without duplicating
                app_rows = conn.execute("SELECT id, slug, title FROM application;").fetchall()
                self.assertEqual(len(app_rows), 1)
                self.assertEqual(app_rows[0]["slug"], "cyberpunk_2077")

                # Verify B's sat_pm_frame_series binary payload matches byte-for-byte
                b_cap_row = conn.execute(
                    "SELECT id, author_id, origin_instance_id FROM hub_capture WHERE uid = ?;",
                    (seed_b["pm_cap_uid"],),
                ).fetchone()
                self.assertIsNotNone(b_cap_row)
                self.assertEqual(b_cap_row["author_id"], author_b)
                self.assertEqual(b_cap_row["origin_instance_id"], seed_b["instance_id"])

                merged_blob = bytes(
                    conn.execute(
                        "SELECT payload FROM sat_pm_frame_series WHERE capture_id = ?;",
                        (int(b_cap_row["id"]),),
                    ).fetchone()["payload"]
                )
                self.assertEqual(merged_blob, seed_b["pm_blob"])

                # Verify B's test_case tech_stack_key matches its remapped lnk_case_tech_config rows
                b_tc = conn.execute(
                    "SELECT id, tech_stack_key FROM test_case WHERE uid = ?;",
                    (seed_b["tc_uid"],),
                ).fetchone()
                b_links = conn.execute(
                    "SELECT tech_config_id FROM lnk_case_tech_config WHERE test_case_id = ? ORDER BY pipeline_order ASC;",
                    (int(b_tc["id"]),),
                ).fetchall()
                self.assertEqual(b_tc["tech_stack_key"], ">".join(str(r["tech_config_id"]) for r in b_links))
                self.assertEqual(len(b_links), 2)

    def test_3_collaborative_shared_project_round_trip(self) -> None:
        """A exports Project P -> B imports -> B adds case+capture -> B exports P -> A merges back cleanly."""
        with tempfile.TemporaryDirectory(prefix="bp_collab_rt_") as td:
            root = Path(td)
            db_a = root / "user_a.db"
            db_b = root / "user_b.db"
            bundle_a_to_b = root / "project_p_from_a.db"
            bundle_b_to_a = root / "project_p_from_b.db"

            author_a = str(uuid.uuid4())
            author_b = str(uuid.uuid4())
            set_a = root / "set_a.json"
            set_b = root / "set_b.json"

            # 1. A has Project P plus an unrelated Private Project Q
            seed_a = _seed_author_workspace(
                db_a,
                author_id=author_a,
                author_name="Alice",
                settings_path=set_a,
                project_name="Shared Study P",
                file_tag="alice_r1",
            )
            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_a)):
                priv_pid = services.create_project("Alice Private Q", description="Must not leak into bundle")

            # 2. A exports slim bundle containing ONLY Project P
            exp_a = export_project_bundle(db_a, bundle_a_to_b, [str(seed_a["proj_uid"])])
            self.assertEqual(exp_a.projects_exported, 1)
            self.assertEqual(exp_a.cases_exported, 1)
            self.assertEqual(exp_a.runs_exported, 1)
            self.assertEqual(exp_a.captures_exported, 2)
            self.assertGreater(exp_a.output_bytes, 0)

            # Confirm slim bundle does NOT include Private Project Q or unreferenced seed technologies
            with closing(sqlite3.connect(bundle_a_to_b)) as bconn:
                bconn.row_factory = sqlite3.Row
                self.assertEqual(bconn.execute("PRAGMA foreign_key_check;").fetchall(), [])
                proj_names = [r["name"] for r in bconn.execute("SELECT name FROM project;").fetchall()]
                self.assertEqual(proj_names, ["Shared Study P"])
                tech_count = int(bconn.execute("SELECT COUNT(*) FROM pipeline_technology;").fetchone()[0])
                self.assertEqual(tech_count, 2)  # Only dlss_sr and reflex referenced!
                meta = get_db_meta(bconn)
                self.assertEqual(meta.get("bundle_type"), "project_bundle")

            # 3. B initializes own DB with B's hardware and imports A's Project P bundle
            save_local_author("Bob", author_id=author_b, settings_path=set_b)
            init_db(db_b, settings_path=set_b)
            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_b)):
                b_os_id = services.save_operating_system({"type": "Windows", "version": "11 24H2"})
                b_sys_id = services.save_system_profile({"cpu": "14900K", "gpu": "RX 7900 XTX"})
                b_disp_id = services.save_display(
                    {
                        "model": "Bob 360Hz OLED",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 360.0,
                        "max_resolution_w": 2560,
                        "max_resolution_h": 1440,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
            with get_connection(db_b) as conn:
                b_instance_id = get_db_instance_id(conn)

            imp_b = merge_database(db_b, bundle_a_to_b)
            self.assertEqual(imp_b.projects_added, 1)
            self.assertEqual(imp_b.cases_added, 1)
            self.assertEqual(imp_b.captures_added, 2)

            # 4. B adds a new Test Case + Run + Capture inside Shared Study P using B's hardware & author_id
            with get_connection(db_b) as conn:
                b_proj_p_id = int(
                    conn.execute("SELECT id FROM project WHERE uid = ?;", (seed_a["proj_uid"],)).fetchone()["id"]
                )
                b_app_id = int(
                    conn.execute("SELECT id FROM application WHERE slug = 'cyberpunk_2077';").fetchone()["id"]
                )

            with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_b)):
                b_tc_id = services.save_test_case(
                    {
                        "project_id": b_proj_p_id,
                        "application_id": b_app_id,
                        "operating_system_id": b_os_id,
                        "system_profile_id": b_sys_id,
                        "gpu_driver_version": "25.3.1",
                        "display_id": b_disp_id,
                        "tested_resolution_w": 2560,
                        "tested_resolution_h": 1440,
                        "tested_refresh_rate_hz": 360.0,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "tested_framerate_cap": 180,
                        "input_stimulus": "CLICK",
                        "status": "COMPLETED",
                    }
                )
                with get_connection(db_b) as conn:
                    now = "2026-12-25T15:30:00+00:00"
                    b_run_id = services._upsert_row(
                        conn,
                        "test_run",
                        {"test_case_id": b_tc_id, "title": "Bob Run 1", "run_timestamp": now},
                    )
                    b_cap_id = services._upsert_row(
                        conn,
                        "hub_capture",
                        {
                            "source_system": "CAPFRAMEX",
                            "file_hash": "cfx-bob-hash-1",
                            "file_name": "bob_cfx.json",
                            "ingest_method": "FILE_IMPORT",
                            "captured_at": now,
                        },
                    )
                    conn.execute(
                        "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                        (b_run_id, b_cap_id, now),
                    )
                    write_cfx_frame_series(
                        conn,
                        b_cap_id,
                        {
                            "frame_idx": [1, 2, 3, 4],
                            "pc_latency_ms": [14.2, 14.5, 14.1, 14.6],
                            "is_excluded": [0, 0, 0, 0],
                        },
                    )
                    b_tc_uid = str(conn.execute("SELECT uid FROM test_case WHERE id = ?;", (b_tc_id,)).fetchone()["uid"])
                    b_cap_uid = str(
                        conn.execute("SELECT uid FROM hub_capture WHERE id = ?;", (b_cap_id,)).fetchone()["uid"]
                    )
                    b_cfx_blob = bytes(
                        conn.execute(
                            "SELECT payload FROM sat_cfx_frame_series WHERE capture_id = ?;",
                            (b_cap_id,),
                        ).fetchone()["payload"]
                    )

            # 5. B exports Project P bundle and A merges it back
            exp_b = export_project_bundle(db_b, bundle_b_to_a, [str(seed_a["proj_uid"])])
            self.assertEqual(exp_b.projects_exported, 1)
            self.assertEqual(exp_b.cases_exported, 2)  # Alice's + Bob's
            self.assertEqual(exp_b.captures_exported, 3)

            imp_a = merge_database(db_a, bundle_b_to_a)
            self.assertEqual(imp_a.projects_added, 0)
            self.assertEqual(imp_a.projects_matched, 1)  # Project P matched, NOT duplicated!
            self.assertEqual(imp_a.cases_added, 1)       # Only Bob's new case added
            self.assertEqual(imp_a.cases_skipped, 1)     # Alice's original case untouched/skipped
            self.assertEqual(imp_a.runs_added, 1)
            self.assertEqual(imp_a.runs_skipped, 1)
            self.assertEqual(imp_a.captures_added, 1)    # Only Bob's CFX capture added
            self.assertEqual(imp_a.captures_skipped, 2)  # Alice's PM + OSLTT captures skipped
            self.assertGreaterEqual(imp_a.hardware_reused, 4)  # Alice's hardware reused by UID

            with get_connection(db_a) as conn:
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

                # Exactly 2 projects in A (Shared Study P + Alice Private Q)
                projs = conn.execute("SELECT id, name, uid FROM project ORDER BY id ASC;").fetchall()
                self.assertEqual(len(projs), 2)
                self.assertEqual(int(projs[0]["id"]), seed_a["proj_id"])
                self.assertEqual(int(projs[1]["id"]), priv_pid)

                # Project P now contains both Alice's untouched case and Bob's new case with Bob's provenance
                p_cases = conn.execute(
                    "SELECT id, uid, author_id, origin_instance_id, gpu_driver_version FROM test_case WHERE project_id = ? ORDER BY id ASC;",
                    (seed_a["proj_id"],),
                ).fetchall()
                self.assertEqual(len(p_cases), 2)
                self.assertEqual(p_cases[0]["uid"], seed_a["tc_uid"])
                self.assertEqual(p_cases[0]["author_id"], author_a)
                self.assertEqual(p_cases[1]["uid"], b_tc_uid)
                self.assertEqual(p_cases[1]["author_id"], author_b)
                self.assertEqual(p_cases[1]["origin_instance_id"], b_instance_id)
                self.assertEqual(p_cases[1]["gpu_driver_version"], "25.3.1")

                # Bob's CFX capture + compressed blob arrived intact with Bob's provenance
                cap_row = conn.execute(
                    "SELECT id, author_id, origin_instance_id FROM hub_capture WHERE uid = ?;",
                    (b_cap_uid,),
                ).fetchone()
                self.assertIsNotNone(cap_row)
                self.assertEqual(cap_row["author_id"], author_b)
                self.assertEqual(cap_row["origin_instance_id"], b_instance_id)
                got_blob = bytes(
                    conn.execute(
                        "SELECT payload FROM sat_cfx_frame_series WHERE capture_id = ?;",
                        (int(cap_row["id"]),),
                    ).fetchone()["payload"]
                )
                self.assertEqual(got_blob, b_cfx_blob)

    def test_4_idempotency_repeat_merge_is_noop(self) -> None:
        """Re-running merge_database on the exact same source adds 0 rows and preserves all local PKs."""
        with tempfile.TemporaryDirectory(prefix="bp_merge_idem_") as td:
            root = Path(td)
            db_a = root / "a.db"
            db_b = root / "b.db"
            _seed_author_workspace(
                db_a,
                author_id=str(uuid.uuid4()),
                author_name="Alice",
                settings_path=root / "sa.json",
                project_name="Proj A",
                file_tag="a1",
            )
            _seed_author_workspace(
                db_b,
                author_id=str(uuid.uuid4()),
                author_name="Bob",
                settings_path=root / "sb.json",
                project_name="Proj B",
                file_tag="b1",
            )

            first = merge_database(db_a, db_b)
            self.assertEqual(first.projects_added, 1)
            self.assertEqual(first.cases_added, 1)
            self.assertEqual(first.captures_added, 2)

            with get_connection(db_a) as conn:
                snap_before = {
                    tbl: [
                        (int(r["id"]), str(r["uid"]))
                        for r in conn.execute(f"SELECT id, uid FROM {tbl} ORDER BY id ASC;").fetchall()
                    ]
                    for tbl in PROVENANCE_TABLES
                }

            second = merge_database(db_a, db_b)
            self.assertEqual(second.authors_added, 0)
            self.assertEqual(second.catalog_added, 0)
            self.assertEqual(second.hardware_added, 0)
            self.assertEqual(second.hardware_reused, 4)
            self.assertEqual(second.projects_added, 0)
            self.assertEqual(second.projects_matched, 1)
            self.assertEqual(second.cases_added, 0)
            self.assertEqual(second.cases_skipped, 1)
            self.assertEqual(second.runs_added, 0)
            self.assertEqual(second.runs_skipped, 1)
            self.assertEqual(second.captures_added, 0)
            self.assertEqual(second.captures_skipped, 2)
            self.assertEqual(second.satellites_copied, 0)

            with get_connection(db_a) as conn:
                snap_after = {
                    tbl: [
                        (int(r["id"]), str(r["uid"]))
                        for r in conn.execute(f"SELECT id, uid FROM {tbl} ORDER BY id ASC;").fetchall()
                    ]
                    for tbl in PROVENANCE_TABLES
                }
                self.assertEqual(snap_after, snap_before)
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

    def test_5_dry_run_isolation_reports_exact_counts_without_mutating_target(self) -> None:
        """dry_run=True reports exact counts and rolls back completely, leaving target DB unmodified."""
        with tempfile.TemporaryDirectory(prefix="bp_merge_dry_") as td:
            root = Path(td)
            db_a = root / "a.db"
            db_b = root / "b.db"
            _seed_author_workspace(
                db_a,
                author_id=str(uuid.uuid4()),
                author_name="Alice",
                settings_path=root / "sa.json",
                project_name="Proj A",
                file_tag="a1",
            )
            _seed_author_workspace(
                db_b,
                author_id=str(uuid.uuid4()),
                author_name="Bob",
                settings_path=root / "sb.json",
                project_name="Proj B",
                file_tag="b1",
            )

            with get_connection(db_a) as conn:
                counts_before = {
                    tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0])
                    for tbl in (*PROVENANCE_TABLES, "hub_author", "sat_pm_frame_series", "sat_osltt_latency")
                }

            dry = merge_database(db_a, db_b, dry_run=True)
            self.assertTrue(dry.dry_run)
            self.assertEqual(dry.authors_added, 1)
            self.assertEqual(dry.hardware_added, 4)
            self.assertEqual(dry.projects_added, 1)
            self.assertEqual(dry.cases_added, 1)
            self.assertEqual(dry.runs_added, 1)
            self.assertEqual(dry.captures_added, 2)
            self.assertGreater(dry.satellites_copied, 5)

            with get_connection(db_a) as conn:
                counts_after = {
                    tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0])
                    for tbl in (*PROVENANCE_TABLES, "hub_author", "sat_pm_frame_series", "sat_osltt_latency")
                }
            self.assertEqual(counts_after, counts_before)

            # Real merge afterwards matches dry_run counts identically
            real = merge_database(db_a, db_b, dry_run=False)
            for field_name in (
                "authors_added",
                "catalog_added",
                "hardware_added",
                "hardware_reused",
                "projects_added",
                "projects_matched",
                "cases_added",
                "cases_skipped",
                "runs_added",
                "runs_skipped",
                "captures_added",
                "captures_skipped",
                "satellites_copied",
            ):
                self.assertEqual(getattr(real, field_name), getattr(dry, field_name), field_name)

    def test_6_source_db_never_mutated_including_legacy_source_and_local_author_protected(self) -> None:
        """Verify source_db file hash and mtime are untouched by merge_database (modern and legacy v2 sources)."""
        with tempfile.TemporaryDirectory(prefix="bp_merge_nomut_") as td:
            root = Path(td)
            db_a = root / "a.db"
            db_b = root / "b.db"
            author_a = str(uuid.uuid4())
            author_b = str(uuid.uuid4())

            _seed_author_workspace(
                db_a,
                author_id=author_a,
                author_name="Local Custom Name",
                settings_path=root / "sa.json",
                project_name="Proj A",
                file_tag="a1",
            )
            _seed_author_workspace(
                db_b,
                author_id=author_b,
                author_name="Bob Remote",
                settings_path=root / "sb.json",
                project_name="Proj B",
                file_tag="b1",
            )
            # Plant a stale/different display name for author_a inside db_b to verify local name protection
            with get_connection(db_b) as conn:
                conn.execute(
                    """
                    INSERT INTO hub_author (author_id, display_name, created_at, updated_at)
                    VALUES (?, 'Stale Remote Name', '2026-01-01T00:00:00Z', '2099-01-01T00:00:00Z');
                    """,
                    (author_a,),
                )

            hash_before = _sha256_file(db_b)
            mtime_before = db_b.stat().st_mtime_ns

            merge_database(db_a, db_b)

            self.assertEqual(_sha256_file(db_b), hash_before)
            self.assertEqual(db_b.stat().st_mtime_ns, mtime_before)

            # Local user's display name was NOT overwritten by incoming hub_author
            with get_connection(db_a) as conn:
                local_name = str(
                    conn.execute("SELECT display_name FROM hub_author WHERE author_id = ?;", (author_a,)).fetchone()[
                        "display_name"
                    ]
                )
                self.assertEqual(local_name, "Local Custom Name")

            # Also verify a legacy v2 source DB lacking uid columns is migrated via temp copy without mutating source
            legacy_src = root / "legacy_src.db"
            with closing(sqlite3.connect(legacy_src)) as conn:
                conn.executescript(db.SCHEMA_PATH.read_text(encoding="utf-8"))
                # Simulate older v2 DB by dropping hub_author/db_meta (after clearing FKs)
                conn.execute("PRAGMA foreign_keys = OFF;")
                conn.execute("DROP TABLE hub_author;")
                conn.execute("DROP TABLE db_meta;")
                conn.execute(
                    "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Old Source Project', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');"
                )
                conn.commit()

            leg_hash_before = _sha256_file(legacy_src)
            leg_mtime_before = legacy_src.stat().st_mtime_ns

            leg_report = merge_database(db_a, legacy_src)
            self.assertEqual(leg_report.projects_added, 1)
            self.assertTrue(any("without modifying the source file" in w for w in leg_report.warnings))
            self.assertEqual(_sha256_file(legacy_src), leg_hash_before)
            self.assertEqual(legacy_src.stat().st_mtime_ns, leg_mtime_before)

            # Corrupt/v1 DB raises MergeCompatibilityError cleanly
            bad_db = root / "v1_bad.db"
            with closing(sqlite3.connect(bad_db)) as conn:
                conn.execute("CREATE TABLE latency_measurement (id INTEGER PRIMARY KEY);")
                conn.commit()
            with self.assertRaises(MergeCompatibilityError):
                merge_database(db_a, bad_db)

    def test_7_cli_export_and_merge_round_trip(self) -> None:
        """Verify `python -m db_merge export` and `python -m db_merge merge --dry-run` CLI entry points."""
        with tempfile.TemporaryDirectory(prefix="bp_merge_cli_") as td:
            root = Path(td)
            db_a = root / "cli_a.db"
            db_b = root / "cli_b.db"
            bundle = root / "cli_bundle.db"

            seed_a = _seed_author_workspace(
                db_a,
                author_id=str(uuid.uuid4()),
                author_name="CLI Alice",
                settings_path=root / "sa.json",
                project_name="CLI Project",
                file_tag="cli_a",
            )
            init_db(db_b, author_id=str(uuid.uuid4()), author_name="CLI Bob")

            exp_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "db_merge",
                    "export",
                    "--source",
                    str(db_a),
                    "--output",
                    str(bundle),
                    "--project-uid",
                    str(seed_a["proj_uid"]),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            exp_payload = json.loads(exp_proc.stdout)
            self.assertEqual(exp_payload["projects_exported"], 1)
            self.assertTrue(bundle.is_file())

            mrg_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "db_merge",
                    "merge",
                    "--source",
                    str(bundle),
                    "--target",
                    str(db_b),
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            mrg_payload = json.loads(mrg_proc.stdout)
            self.assertTrue(mrg_payload["dry_run"])
            self.assertEqual(mrg_payload["projects_added"], 1)
            self.assertEqual(mrg_payload["cases_added"], 1)
            self.assertEqual(mrg_payload["captures_added"], 2)


if __name__ == "__main__":
    unittest.main()
