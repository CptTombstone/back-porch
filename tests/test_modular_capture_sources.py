from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from analysis.environment import (
    compute_environment_confounds,
    extract_trailing_driver_suffix,
    format_system_profile_label,
)
from analysis.invariants import analyze_case_invariants, stimulus_label
from analysis.metrics import default_capture_source_for_domain, normalize_project_domain
from capture.env_snapshot import capture_host_environment, clear_host_environment_cache
from capture.watcher import resolve_capture_source_for_project
import db
import services
from ui.capture_deck import resolve_capture_header_status
from ui.matrix_planner import build_matrix_planner_state, compute_matrix_plan


class _DummySnap:
    def __init__(self, *, connected: bool = False, state: str = "IDLE", last_error: str | None = None) -> None:
        self.connected = connected
        self.state = state
        self.last_error = last_error
        self.shots = ()
        self.target_shots = 0


def _sample_presentmon_csv(fps: float = 120.0, frames: int = 8) -> bytes:
    ft = 1000.0 / float(fps)
    lines = [
        "Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,PresentFlags,AllowsTearing,PresentMode,TimeInSeconds,MsBetweenSimulationStart,MsBetweenPresents,MsBetweenDisplayChange,MsInPresentAPI,MsRenderPresentLatency,MsUntilDisplayed,MsPCLatency,GPUPower,GPUTemperature,GPUUtilization,GPUFrequency"
    ]
    for i in range(frames):
        t = (i + 1) * (ft / 1000.0)
        lines.append(
            f"Cyberpunk2077.exe,4242,0x1,DXGI,0,0,1,Hardware: Independent Flip,{t:.6f},{ft:.3f},{ft:.3f},{ft:.3f},0.20,4.50,8.10,14.20,420.0,62.0,98.0,2850.0"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


class TestModularCaptureSources(unittest.TestCase):
    def test_system_profile_deduplication_and_driver_migration_idempotency(self) -> None:
        # Verify helper strips numeric driver suffixes without touching tuning labels
        self.assertEqual(
            extract_trailing_driver_suffix("RTX 5090 (621.47)"),
            ("RTX 5090", "621.47"),
        )
        self.assertEqual(
            extract_trailing_driver_suffix("RTX 5090 Undervolt (0.890V)"),
            ("RTX 5090 Undervolt (0.890V)", None),
        )

        with tempfile.TemporaryDirectory(prefix="llab_sysprof_mig_") as td:
            db_path = Path(td) / "legacy_sysprof.db"
            schema_sql = db.SCHEMA_PATH.read_text(encoding="utf-8")
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute("PRAGMA foreign_keys = OFF;")
                conn.executescript(schema_sql)
                # Simulate legacy NOT NULL gpu_driver + NOT NULL input_stimulus + missing gpu_driver_version
                conn.executescript(
                    """
                    CREATE TABLE system_profile_legacy (
                        id                INTEGER PRIMARY KEY AUTOINCREMENT,
                        cpu               TEXT NOT NULL,
                        gpu               TEXT NOT NULL,
                        gpu_driver        TEXT NOT NULL,
                        gpu_ref_clock_mhz REAL,
                        gpu_idle_power_w  REAL,
                        gpu_tdp_w         REAL
                    );
                    DROP TABLE system_profile;
                    ALTER TABLE system_profile_legacy RENAME TO system_profile;

                    CREATE TABLE test_case_legacy (
                        id                            INTEGER PRIMARY KEY AUTOINCREMENT,
                        project_id                    INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
                        application_id                INTEGER NOT NULL REFERENCES application(id) ON DELETE RESTRICT,
                        application_version_id        INTEGER REFERENCES application_version(id) ON DELETE SET NULL,
                        application_preset_id         INTEGER REFERENCES application_presets(id) ON DELETE SET NULL,
                        setting_overrides_json        TEXT NOT NULL DEFAULT '{}',
                        operating_system_id           INTEGER REFERENCES operating_system(id) ON DELETE RESTRICT,
                        system_profile_id             INTEGER REFERENCES system_profile(id) ON DELETE RESTRICT,
                        display_id                    INTEGER NOT NULL REFERENCES display(id) ON DELETE RESTRICT,
                        peripheral_id                 INTEGER REFERENCES peripheral(id) ON DELETE RESTRICT,
                        tested_resolution_w           INTEGER,
                        tested_resolution_h           INTEGER,
                        tested_refresh_rate_hz        REAL NOT NULL,
                        tested_v_sync_condition       TEXT NOT NULL,
                        tested_v_sync_provider        TEXT,
                        tested_vrr_condition          INTEGER NOT NULL DEFAULT 1,
                        tested_framerate_cap          INTEGER,
                        tested_framerate_cap_provider TEXT,
                        input_stimulus                TEXT NOT NULL DEFAULT 'CLICK',
                        input_action                  TEXT,
                        tech_stack_key                TEXT NOT NULL DEFAULT '',
                        status                        TEXT NOT NULL DEFAULT 'PLANNED'
                    );
                    DROP TABLE test_case;
                    ALTER TABLE test_case_legacy RENAME TO test_case;
                    """
                )
                # Two hardware-identical profiles differing only by driver version (both baked suffix & gpu_driver col)
                conn.execute(
                    """
                    INSERT INTO system_profile (id, cpu, gpu, gpu_driver, gpu_tdp_w)
                    VALUES (1, 'Ryzen 7 9800X3D', 'RTX 5090 (621.47)', '621.47', 575);
                    """
                )
                conn.execute(
                    """
                    INSERT INTO system_profile (id, cpu, gpu, gpu_driver, gpu_tdp_w)
                    VALUES (2, 'Ryzen 7 9800X3D', 'RTX 5090 (621.14)', '621.14', 575);
                    """
                )
                # Third genuinely distinct tuning profile must NEVER be merged
                conn.execute(
                    """
                    INSERT INTO system_profile (id, cpu, gpu, gpu_driver, gpu_tdp_w)
                    VALUES (3, 'Ryzen 7 9800X3D', 'RTX 5090 Undervolt', '621.47', 450);
                    """
                )
                conn.execute(
                    "INSERT INTO project (id, name, ts_created, ts_last_modified) VALUES (1, 'Driver Study', datetime('now'), datetime('now'));"
                )
                conn.execute("INSERT INTO application (id, title, executable_name) VALUES (1, 'Cyberpunk 2077', 'Cyberpunk2077.exe');")
                conn.execute(
                    "INSERT INTO display (id, model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) VALUES (1, 'LG OLED', 'OLED', 240, 3840, 2160, 'G-sync-compatible/Freesync');"
                )
                conn.execute(
                    "INSERT INTO test_case (id, project_id, application_id, system_profile_id, display_id, tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition) VALUES (10, 1, 1, 1, 1, 240, 'OFF', 1);"
                )
                conn.execute(
                    "INSERT INTO test_case (id, project_id, application_id, system_profile_id, display_id, tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition) VALUES (11, 1, 1, 2, 1, 240, 'OFF', 1);"
                )
                conn.execute(
                    "INSERT INTO test_case (id, project_id, application_id, system_profile_id, display_id, tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition) VALUES (12, 1, 1, 3, 1, 240, 'OFF', 1);"
                )
                conn.commit()

            # First migration pass
            db.init_db(db_path)
            with db.get_connection(db_path) as conn:
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])
                profiles = [dict(r) for r in conn.execute("SELECT * FROM system_profile ORDER BY id ASC;").fetchall()]
                # Profiles 1 & 2 merged into id=1; distinct undervolt profile id=3 preserved
                self.assertEqual([int(p["id"]) for p in profiles], [1, 3])
                self.assertEqual(profiles[0]["gpu"], "RTX 5090")
                self.assertIsNone(profiles[0]["gpu_driver"])
                self.assertEqual(profiles[1]["gpu"], "RTX 5090 Undervolt")
                self.assertIsNone(profiles[1]["gpu_driver"])
                self.assertEqual(format_system_profile_label(profiles[0]), "RTX 5090 / Ryzen 7 9800X3D")

                tcs = {
                    int(r["id"]): dict(r)
                    for r in conn.execute("SELECT id, system_profile_id, gpu_driver_version FROM test_case;").fetchall()
                }
                self.assertEqual(int(tcs[10]["system_profile_id"]), 1)
                self.assertEqual(tcs[10]["gpu_driver_version"], "621.47")
                self.assertEqual(int(tcs[11]["system_profile_id"]), 1)
                self.assertEqual(tcs[11]["gpu_driver_version"], "621.14")
                self.assertEqual(int(tcs[12]["system_profile_id"]), 3)
                self.assertEqual(tcs[12]["gpu_driver_version"], "621.47")

            # Second migration pass must be strictly idempotent (zero mutations, zero FK issues)
            summary2 = db.ensure_system_profile_and_case_env_schema(db_path)
            self.assertEqual(summary2["profiles_deduplicated"], 0)
            self.assertEqual(summary2["cases_driver_backfilled"], 0)
            self.assertEqual(summary2["profiles_cleaned"], 0)
            with db.get_connection(db_path) as conn:
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

    def test_domain_aware_case_creation_and_invariants_omit_null_latency_inputs(self) -> None:
        self.assertEqual(stimulus_label(None, None), "")
        self.assertEqual(stimulus_label("CLICK", None), "Click")
        self.assertEqual(normalize_project_domain("FRAMERATE"), "framerate")
        self.assertEqual(normalize_project_domain("unknown"), "latency")

        with tempfile.TemporaryDirectory(prefix="llab_domain_cases_") as td:
            db_path = Path(td) / "domain_cases.db"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                disp_id = services.save_display(
                    {
                        "model": "LG OLED",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 240,
                        "max_resolution_w": 3840,
                        "max_resolution_h": 2160,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                app_id = services.save_application({"title": "Star Citizen", "executable_name": "StarCitizen.exe"})
                sys_id = services.save_system_profile(
                    {"cpu": "Ryzen 7 9800X3D", "gpu": "RTX 5090", "ram": "64GB DDR5-6000", "tuning_notes": "Stock"}
                )
                periph_id = services.save_peripheral(
                    {"model": "Viper V3 Pro", "type": "MOUSE", "connection_method": "RADIO", "polling_rate_hz": 4000}
                )

                # 1. Framerate project: Plan Matrix defaults input_stimulus/input_action/peripheral_id to None
                pid_fps = services.create_project("SC Framerate Sweep", primary_domain="framerate")
                ref = services.get_reference_data()
                m_fps = build_matrix_planner_state(ref, project_id=pid_fps)
                self.assertEqual(m_fps["primary_domain"], "framerate")
                self.assertFalse(m_fps["show_latency_inputs"])
                self.assertIsNone(m_fps["const_vals"]["input_stimulus"])
                self.assertIsNone(m_fps["const_vals"]["input_action"])
                self.assertIsNone(m_fps["const_vals"]["peripheral_id"])
                m_fps["const_vals"]["application_id"] = app_id
                m_fps["const_vals"]["display_id"] = disp_id
                m_fps["const_vals"]["system_profile_id"] = sys_id
                m_fps["modes"]["gpu_driver_version"] = "var"
                m_fps["var_vals"]["gpu_driver_version"] = ["621.14", "621.47"]

                plan_fps = compute_matrix_plan(m_fps)
                self.assertEqual(len(plan_fps["selected_rows"]), 2)
                for row in plan_fps["selected_rows"]:
                    self.assertIsNone(row["input_stimulus"])
                    self.assertIsNone(row["input_action"])
                    self.assertIsNone(row["peripheral_id"])

                res_fps = services.create_planned_cases_batch(pid_fps, plan_fps["selected_rows"])
                self.assertEqual(res_fps["created_count"], 2)

                fps_cases, _ = services.list_test_cases_with_stats(pid_fps)
                self.assertEqual(len(fps_cases), 2)
                for tc in fps_cases:
                    self.assertIsNone(tc["input_stimulus"])
                    self.assertIsNone(tc["input_action"])
                    self.assertIsNone(tc["peripheral_id"])

                inv_fps = analyze_case_invariants(fps_cases, ref_data=ref)
                self.assertIsNone(inv_fps["common_stimulus"])
                self.assertIsNone(inv_fps["common_stimulus_code"])
                self.assertTrue(inv_fps["gpu_driver_varies"])
                all_labels_joined = " | ".join(
                    inv_fps["project_labels"]
                    + inv_fps["group_header"]["header_bits"]
                    + inv_fps["group_header"]["core_constants"]
                )
                self.assertNotIn("Input:", all_labels_joined)
                self.assertNotIn("Click", all_labels_joined)
                self.assertNotIn("CLICK", all_labels_joined)
                self.assertNotIn("Driver: None", all_labels_joined)
                self.assertNotIn("(None)", all_labels_joined)

                # 2. Latency project: continues to default and display input_stimulus, input_action, peripheral
                pid_lat = services.create_project("Latency Study", primary_domain="latency")
                m_lat = build_matrix_planner_state(ref, project_id=pid_lat)
                self.assertEqual(m_lat["primary_domain"], "latency")
                self.assertTrue(m_lat["show_latency_inputs"])
                self.assertEqual(m_lat["const_vals"]["input_stimulus"], "CLICK")
                self.assertEqual(m_lat["const_vals"]["input_action"], "Left Click")
                self.assertEqual(m_lat["const_vals"]["peripheral_id"], periph_id)

                m_lat["const_vals"]["application_id"] = app_id
                m_lat["const_vals"]["display_id"] = disp_id
                m_lat["const_vals"]["system_profile_id"] = sys_id
                plan_lat = compute_matrix_plan(m_lat)
                services.create_planned_cases_batch(pid_lat, plan_lat["selected_rows"])
                lat_cases, _ = services.list_test_cases_with_stats(pid_lat)
                inv_lat = analyze_case_invariants(lat_cases, ref_data=ref)
                self.assertEqual(inv_lat["common_stimulus"], "Left Click")
                self.assertEqual(inv_lat["common_stimulus_code"], "CLICK")
                self.assertTrue(any("Input: Left Click" in s for s in inv_lat["group_header"]["core_constants"]))

    def test_sat_run_environment_confound_detection_and_failsoft_sniffer(self) -> None:
        # 1. Fail-soft host sniffer never raises even when subprocess/ctypes/winreg fail
        clear_host_environment_cache()
        with patch("capture.env_snapshot.subprocess.run", side_effect=OSError("nvidia-smi missing")), \
             patch("capture.env_snapshot._probe_gpu_windows_registry", side_effect=RuntimeError("reg blocked")), \
             patch("capture.env_snapshot._probe_active_display", side_effect=RuntimeError("gdi error")), \
             patch("capture.env_snapshot._probe_os_version", side_effect=RuntimeError("os error")), \
             patch("capture.env_snapshot._probe_cpu_name", side_effect=RuntimeError("cpu error")):
            snap = capture_host_environment(capture_source="presentmon_bridge", use_cache=False)
            self.assertIsInstance(snap, dict)
            self.assertEqual(snap["capture_source"], "presentmon_bridge")
            self.assertIsNone(snap["gpu_driver_version"])
            self.assertIsNone(snap["display_refresh_hz"])

        # 2. Pure confound detection: matching environments produce zero warnings
        clean_cf = compute_environment_confounds(
            [
                {
                    "gpu_name": "NVIDIA GeForce RTX 5090",
                    "gpu_driver_version": "621.47",
                    "os_version": "Windows 11 Pro 26300.10253",
                    "display_resolution": "3840x2160",
                    "display_refresh_hz": 240.0,
                },
                {
                    "gpu_name": "NVIDIA GeForce RTX 5090",
                    "gpu_driver_version": "621.47",
                    "os_version": "Windows 11 Pro 26300.10253",
                    "display_resolution": "3840x2160",
                    "display_refresh_hz": 240.0,
                },
            ]
        )
        assert clean_cf is not None
        self.assertFalse(clean_cf["has_warnings"])
        self.assertEqual(clean_cf["warnings"], [])

        # 3. End-to-end persistence in sat_run_environment + list_test_runs confound detection
        with tempfile.TemporaryDirectory(prefix="llab_run_env_") as td:
            db_path = Path(td) / "run_env.db"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                pid = services.create_project("Env Confound Study", primary_domain="framerate")
                disp_id = services.save_display(
                    {
                        "model": "LG OLED",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 240,
                        "max_resolution_w": 3840,
                        "max_resolution_h": 2160,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                app_id = services.save_application({"title": "Cyberpunk 2077", "executable_name": "Cyberpunk2077.exe"})
                cid = services.save_test_case(
                    {
                        "project_id": pid,
                        "application_id": app_id,
                        "display_id": disp_id,
                        "tested_refresh_rate_hz": 240,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "input_stimulus": None,
                        "input_action": None,
                        "tech_config_ids": [],
                    }
                )

                r1 = services.import_presentmon_bytes(
                    cid,
                    _sample_presentmon_csv(120.0, frames=8),
                    filename="pm_run1.csv",
                    ingest_method="FOLDER_WATCH",
                    run_environment={
                        "gpu_name": "NVIDIA GeForce RTX 5090",
                        "gpu_driver_version": "621.14",
                        "cpu_name": "AMD Ryzen 7 9800X3D",
                        "os_version": "Windows 11 Pro 26300.1000",
                        "display_resolution": "3840x2160",
                        "display_refresh_hz": 165.0,
                        "capture_source": "presentmon_bridge",
                    },
                )
                r2 = services.import_presentmon_bytes(
                    cid,
                    _sample_presentmon_csv(125.0, frames=8),
                    filename="pm_run2.csv",
                    ingest_method="FOLDER_WATCH",
                    run_environment={
                        "gpu_name": "NVIDIA GeForce RTX 5090",
                        "gpu_driver_version": "621.47",
                        "cpu_name": "AMD Ryzen 7 9800X3D",
                        "os_version": "Windows 11 Pro 26300.10253",
                        "display_resolution": "3840x2160",
                        "display_refresh_hz": 240.0,
                        "capture_source": "presentmon_bridge",
                    },
                )

                env_map = services.get_case_run_environments(cid)
                self.assertEqual(env_map[r1]["gpu_driver_version"], "621.14")
                self.assertEqual(env_map[r2]["gpu_driver_version"], "621.47")

                # Known GPU driver versions appear in reference data for future matrix sweeps
                ref = services.get_reference_data()
                self.assertIn("621.14", ref["gpu_driver_versions"])
                self.assertIn("621.47", ref["gpu_driver_versions"])

                detail = services.list_test_runs(cid)
                env_cf = detail["env_confounds"]
                self.assertIsNotNone(env_cf)
                assert env_cf is not None
                self.assertTrue(env_cf["has_warnings"])
                warn_kinds = {w["kind"] for w in env_cf["warnings"]}
                self.assertIn("mixed_gpu_drivers", warn_kinds)
                self.assertIn("os_build_drift", warn_kinds)
                self.assertIn("refresh_rate_mismatch", warn_kinds)
                drv_warn = next(w for w in env_cf["warnings"] if w["kind"] == "mixed_gpu_drivers")
                self.assertIn("621.14", drv_warn["badge"])
                self.assertIn("621.47", drv_warn["badge"])

    def test_domain_driven_capture_source_defaulting_and_calm_bridge_header(self) -> None:
        # Domain -> default source mapping
        self.assertEqual(default_capture_source_for_domain("framerate"), "PRESENTMON_BRIDGE")
        self.assertEqual(default_capture_source_for_domain("frametime"), "PRESENTMON_BRIDGE")
        self.assertEqual(default_capture_source_for_domain("efficiency"), "PRESENTMON_BRIDGE")
        self.assertEqual(default_capture_source_for_domain("latency"), "OSLTT_COMPANION")

        # Resolution honors domain defaults when idle
        self.assertEqual(
            resolve_capture_source_for_project("framerate", current_source="OSLTT_COMPANION"),
            "PRESENTMON_BRIDGE",
        )
        self.assertEqual(
            resolve_capture_source_for_project("latency", current_source="PRESENTMON_BRIDGE"),
            "OSLTT_COMPANION",
        )

        # Manual override is preserved
        self.assertEqual(
            resolve_capture_source_for_project(
                "framerate",
                current_source="PRESENTMON_BRIDGE",
                manual_override="WATCH_FOLDERS",
            ),
            "WATCH_FOLDERS",
        )

        # Active capture is never disrupted when switching projects
        self.assertEqual(
            resolve_capture_source_for_project(
                "framerate",
                current_source="OSLTT_COMPANION",
                capture_active=True,
            ),
            "OSLTT_COMPANION",
        )

        # Disconnected OSLTT error does NOT trigger red "Capture Error" header while in PresentMon Bridge mode
        _dot, lbl_bridge = resolve_capture_header_status(
            _DummySnap(connected=False, state="IDLE", last_error="COM3 unplugged"),
            capture_source="PRESENTMON_BRIDGE",
        )
        self.assertEqual(lbl_bridge, "Live Capture")
        _dot2, lbl_osltt = resolve_capture_header_status(
            _DummySnap(connected=False, state="IDLE", last_error="COM3 unplugged"),
            capture_source="OSLTT_COMPANION",
        )
        self.assertEqual(lbl_osltt, "Capture Error")


if __name__ == "__main__":
    unittest.main()
