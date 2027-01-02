from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from analysis.case_matrix import (
    build_tech_config_tree,
    case_condition_signature,
    compose_tech_stack_axes,
    extract_scoped_facets,
    generate_matrix_permutations,
)
from analysis.invariants import (
    analyze_case_invariants,
    format_upscaling_stage_label,
    stage_version_key,
    tech_role_for_stage,
)
from analysis.settings import (
    COMMON_SETTING_TEMPLATES,
    compute_sparse_overrides,
    default_render_scale_for_mode,
    diff_case_settings,
    is_reconstruction_tech,
    resolve_effective_settings,
    setting_value_sort_key,
    sort_cases_by_setting_order,
    suggest_model_variant_for_preset,
)
import db
import services
from ui.app_compat_picker import group_in_game_technologies
from ui.chart_renderers import ChartConfig, build_grouped_subtitle_pills, case_label_lines
from ui.colors import resolve_tech_pill_colors
from ui.matrix_planner import (
    build_matrix_planner_state,
    compute_matrix_plan,
    make_vary_axis,
    visible_tech_configs_for_state,
)


def _build_pre_version_split_db(db_path: Path) -> None:
    """Seed a DB with two Cyberpunk 2077 application rows ('2.5.0' with 3 presets + 2 cases, '2.5.1' with 0 presets + 1 case)."""
    schema_sql = db.SCHEMA_PATH.read_text(encoding="utf-8")
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.executescript(schema_sql)
        # Drop new tables/columns to simulate a pre-feat/app-settings-model DB
        conn.executescript(
            """
            DROP TABLE IF EXISTS application_version;
            DROP TABLE IF EXISTS application_setting_def;
            CREATE TABLE test_case_old AS
            SELECT id, project_id, application_id, application_preset_id,
                   operating_system_id, system_profile_id, display_id, peripheral_id,
                   tested_resolution_w, tested_resolution_h, tested_refresh_rate_hz,
                   tested_v_sync_condition, tested_v_sync_provider, tested_vrr_condition,
                   tested_framerate_cap, tested_framerate_cap_provider,
                   input_stimulus, input_action, tech_stack_key, status
            FROM test_case WHERE 0;
            DROP TABLE test_case;
            CREATE TABLE test_case (
                id                            INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id                    INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
                application_id                INTEGER NOT NULL REFERENCES application(id) ON DELETE RESTRICT,
                application_preset_id         INTEGER REFERENCES application_presets(id) ON DELETE SET NULL,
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
            DROP TABLE test_case_old;
            """
        )

        now = "2026-12-23T12:00:00+00:00"
        conn.execute(
            "INSERT INTO project (id, name, ts_created, ts_last_modified, is_published) VALUES (1, 'CP77 Patch Test', ?, ?, 0);",
            (now, now),
        )
        conn.execute(
            """
            INSERT INTO display (id, model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type)
            VALUES (1, 'LG 45GX950', 'OLED', 165, 5120, 2160, 'G-sync-compatible/Freesync');
            """
        )

        # Two separate Cyberpunk 2077 rows differing only in version (plus casing/whitespace test)
        conn.execute(
            "INSERT INTO application (id, title, executable_name, version) VALUES (1, 'Cyberpunk 2077', 'Cyberpunk2077.exe', '2.5.0');"
        )
        conn.execute(
            "INSERT INTO application (id, title, executable_name, version) VALUES (2, ' cyberpunk 2077 ', 'cyberpunk2077.exe', '2.5.1');"
        )

        # 3 presets on v2.5.0 (id=1), 0 presets on v2.5.1 (id=2)
        conn.execute(
            """
            INSERT INTO application_presets (id, application_id, name, settings_json) VALUES
                (10, 1, 'RT Overdrive (DLSS Quality)', '{"fov": 100, "path_tracing": true, "textures": "Ultra"}'),
                (11, 1, 'Ultra Raster', '{"fov": 90, "path_tracing": false, "textures": "High"}'),
                (12, 1, 'Medium Baseline', '{"fov": 90, "path_tracing": false, "textures": "Medium"}');
            """
        )

        # 2 cases on v2.5.0 (app 1) and 1 case on v2.5.1 (app 2)
        for tc_id, app_id, pr_id, cap in ((100, 1, 10, 158), (101, 1, 11, 120), (102, 2, None, 158)):
            conn.execute(
                """
                INSERT INTO test_case (
                    id, project_id, application_id, application_preset_id, display_id,
                    tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition,
                    tested_framerate_cap, status
                ) VALUES (?, 1, ?, ?, 1, 165, 'OFF', 1, ?, 'COMPLETED');
                """,
                (tc_id, app_id, pr_id, cap),
            )
            conn.execute(
                "INSERT INTO test_run (id, test_case_id, title, run_timestamp) VALUES (?, ?, ?, ?);",
                (tc_id * 10, tc_id, f"Run {tc_id}", now),
            )
            conn.execute(
                "INSERT INTO hub_capture (id, source_system, file_hash, file_name, ingest_method, captured_at) VALUES (?, 'OSLTT', ?, ?, 'DIRECT_SERIAL', ?);",
                (tc_id * 10, f"hash-{tc_id}", f"TC{tc_id}.csv", now),
            )
            conn.execute(
                "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, ?);",
                (tc_id * 10, tc_id * 10, now),
            )
            conn.execute(
                """
                INSERT INTO sat_osltt_latency (
                    capture_id, shot_number, click_time_ms, processing_latency_ms,
                    display_latency_ms, total_system_input_lag_ms, is_excluded
                ) VALUES (?, 1, 0.3, 0.0, 20.0, 20.3, 0);
                """,
                (tc_id * 10,),
            )

        conn.commit()


class TestAppSettingsModel(unittest.TestCase):
    def test_deduplication_migration_safety_and_strict_idempotency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_app_dedup_") as td:
            db_path = Path(td) / "latency_lab.db"
            _build_pre_version_split_db(db_path)

            # Run first migration
            db.init_db(db_path)

            with db.get_connection(db_path) as conn:
                # 1. Exactly 1 unified application row remains
                apps = [dict(r) for r in conn.execute("SELECT * FROM application ORDER BY id ASC;")]
                self.assertEqual(len(apps), 1)
                self.assertEqual(apps[0]["id"], 1)
                self.assertEqual(apps[0]["title"], "Cyberpunk 2077")

                # 2. Exactly 2 application_version rows ('2.5.0', '2.5.1')
                versions = [
                    dict(r)
                    for r in conn.execute("SELECT * FROM application_version ORDER BY version_label ASC;")
                ]
                self.assertEqual([v["version_label"] for v in versions], ["2.5.0", "2.5.1"])
                ver_by_lbl = {v["version_label"]: int(v["id"]) for v in versions}
                self.assertTrue(all(int(v["application_id"]) == 1 for v in versions))

                # 3. All 3 presets preserved intact on unified application_id=1 (including RT Overdrive)
                presets = [dict(r) for r in conn.execute("SELECT * FROM application_presets ORDER BY id ASC;")]
                self.assertEqual(len(presets), 3)
                self.assertTrue(all(int(p["application_id"]) == 1 for p in presets))
                self.assertIn("RT Overdrive (DLSS Quality)", [p["name"] for p in presets])

                # 4. All 3 test cases preserve exact application_version_id and linked runs/captures
                cases = {
                    int(r["id"]): dict(r)
                    for r in conn.execute("SELECT * FROM test_case ORDER BY id ASC;")
                }
                self.assertEqual(set(cases.keys()), {100, 101, 102})
                self.assertEqual(cases[100]["application_id"], 1)
                self.assertEqual(cases[100]["application_version_id"], ver_by_lbl["2.5.0"])
                self.assertEqual(cases[101]["application_id"], 1)
                self.assertEqual(cases[101]["application_version_id"], ver_by_lbl["2.5.0"])
                self.assertEqual(cases[102]["application_id"], 1)
                self.assertEqual(cases[102]["application_version_id"], ver_by_lbl["2.5.1"])

                self.assertEqual(conn.execute("SELECT COUNT(*) FROM test_run;").fetchone()[0], 3)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM hub_capture;").fetchone()[0], 3)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM sat_osltt_latency;").fetchone()[0], 3)
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

                # 5. Auto-harvest populated application_setting_def with inferred types
                defs = {
                    str(r["setting_key"]): dict(r)
                    for r in conn.execute("SELECT * FROM application_setting_def WHERE application_id = 1;")
                }
                self.assertEqual(set(defs.keys()), {"fov", "path_tracing", "textures"})
                self.assertEqual(defs["fov"]["value_type"], "number")
                self.assertEqual(defs["path_tracing"]["value_type"], "boolean")
                self.assertEqual(defs["textures"]["value_type"], "choice")
                # Standard quality progression inferred on harvest: Medium -> High -> Ultra
                self.assertEqual(json.loads(defs["textures"]["allowed_values_json"]), ["Medium", "High", "Ultra"])

            # Run migration a second time: MUST be strictly idempotent (zero changes)
            mig2 = db.ensure_app_settings_model_schema(db_path)
            self.assertEqual(mig2["versions_created"], 0)
            self.assertEqual(mig2["apps_deduplicated"], 0)
            self.assertEqual(mig2["cases_version_linked"], 0)
            self.assertEqual(mig2["setting_defs_harvested"], 0)

            with db.get_connection(db_path) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM application;").fetchone()[0], 1)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM application_version;").fetchone()[0], 2)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM application_presets;").fetchone()[0], 3)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM application_setting_def;").fetchone()[0], 3)

    def test_ordered_setting_definitions_crud_and_version_delete_protection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_sdefs_") as td:
            db_path = Path(td) / "sdefs.db"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                pid = services.create_project("Settings Def Test")
                disp_id = services.save_display(
                    {
                        "model": "Test OLED",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 240,
                        "max_resolution_w": 2560,
                        "max_resolution_h": 1440,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                app_id = services.save_application({"title": "Alan Wake 2", "executable_name": "AlanWake2.exe"})
                v1 = services.save_application_version({"application_id": app_id, "version_label": "1.2.0"})

                # Bulk add common knobs
                added = services.bulk_add_common_setting_defs(app_id, ["textures", "shadows", "path_tracing"])
                self.assertEqual(added, 3)
                # Re-adding same keys is idempotent
                self.assertEqual(services.bulk_add_common_setting_defs(app_id, ["textures"]), 0)

                ref = services.get_reference_data()
                defs = [d for d in ref["application_setting_defs"] if int(d["application_id"]) == app_id]
                self.assertEqual([d["setting_key"] for d in defs], ["textures", "shadows", "path_tracing"])

                # Reorder shadows above textures
                self.assertTrue(services.reorder_application_setting_def(int(defs[1]["id"]), -1))
                ref2 = services.get_reference_data()
                defs2 = [d for d in ref2["application_setting_defs"] if int(d["application_id"]) == app_id]
                self.assertEqual([d["setting_key"] for d in defs2], ["shadows", "textures", "path_tracing"])

                # Append a new choice value onto textures preserving exact order
                tex_def = next(d for d in defs2 if d["setting_key"] == "textures")
                updated_vals = services.append_allowed_value_to_setting_def(int(tex_def["id"]), "Insane")
                self.assertEqual(updated_vals, ["Low", "Medium", "High", "Ultra", "Cinematic", "Insane"])

                # Non-alphabetical sort order check
                shuffled = ["Cinematic", "High", "Low", "Insane", "Ultra", "Medium"]
                tex_def_obj = {"value_type": "choice", "allowed_values": updated_vals}
                self.assertEqual(
                    sorted(shuffled, key=lambda v: setting_value_sort_key(tex_def_obj, v)),
                    ["Low", "Medium", "High", "Ultra", "Cinematic", "Insane"],
                )

                # Version delete protection when referenced by a test case
                tc_id = services.save_test_case(
                    {
                        "project_id": pid,
                        "application_id": app_id,
                        "application_version_id": v1,
                        "display_id": disp_id,
                        "tested_refresh_rate_hz": 240,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "input_stimulus": "CLICK",
                    }
                )
                with self.assertRaises(ValueError):
                    services.delete_application_version(v1, force_detach=False)
                services.delete_application_version(v1, force_detach=True)
                brief = services.get_test_case_brief(tc_id)
                self.assertIsNotNone(brief)
                assert brief is not None
                self.assertIsNone(brief["application_version_id"])

    def test_effective_settings_invariant_collapsing_and_defined_choice_order(self) -> None:
        setting_defs = [
            {
                "id": 1,
                "application_id": 1,
                "setting_key": "textures",
                "display_label": "Textures",
                "value_type": "choice",
                "allowed_values_json": json.dumps(["Low", "Medium", "High", "Ultra", "Cinematic"]),
                "sort_order": 0,
            },
            {
                "id": 2,
                "application_id": 1,
                "setting_key": "shadows",
                "display_label": "Shadows",
                "value_type": "choice",
                "allowed_values_json": json.dumps(["Off", "Low", "Medium", "High", "Ultra"]),
                "sort_order": 1,
            },
            {
                "id": 3,
                "application_id": 1,
                "setting_key": "volumetric_fog",
                "display_label": "Volumetric Fog",
                "value_type": "choice",
                "allowed_values_json": json.dumps(["Off", "Low", "Medium", "High", "Ultra"]),
                "sort_order": 2,
            },
        ]
        preset_json = json.dumps({"textures": "Ultra", "shadows": "Ultra", "volumetric_fog": "High"}, sort_keys=True)

        # Intentionally create cases in scrambled order to verify sort_cases_by_setting_order
        raw_tiers = [("Cinematic", 15), ("Low", 11), ("High", 13), ("Ultra", 14), ("Medium", 12)]
        cases: list[dict[str, object]] = []
        for tier, cid in raw_tiers:
            ov = compute_sparse_overrides(preset_json, {"textures": tier})
            eff = resolve_effective_settings(preset_json, ov)
            cases.append(
                {
                    "id": cid,
                    "application_id": 1,
                    "app_title": "Cyberpunk 2077",
                    "app_preset_name": "Ultra",
                    "tested_app": "Cyberpunk 2077 (Ultra)",
                    "app_version_label": "2.5.1",
                    "app_settings_json": preset_json,
                    "setting_overrides_json": json.dumps(ov, sort_keys=True),
                    "effective_settings": eff,
                    "display_model": "LG OLED",
                    "tested_refresh_rate_hz": 165.0,
                    "tested_v_sync_condition": "OFF",
                    "tested_vrr_condition": 1,
                    "tested_framerate_cap": None,
                    "input_stimulus": "CLICK",
                    "tech_stack": [
                        {
                            "technology_name": "DLSS-SR",
                            "vendor": "NVIDIA",
                            "quality_preset": "Quality",
                            "upscales_frames": 1,
                            "denoises_frames": 0,
                            "generates_frames": 0,
                            "reduces_latency": 0,
                        }
                    ],
                }
            )

        # Sparse override for Ultra MUST be empty '{}'
        ultra_case = next(c for c in cases if c["id"] == 14)
        self.assertEqual(ultra_case["setting_overrides_json"], "{}")
        self.assertEqual(ultra_case["effective_settings"]["textures"], "Ultra")

        inv = analyze_case_invariants(cases, {"application_setting_defs": setting_defs})

        # Unchanged baseline settings + version + constant upscaling MUST collapse into invariants
        self.assertIn("app_setting:shadows", inv["project_common_set"])
        self.assertIn("app_setting:volumetric_fog", inv["project_common_set"])
        self.assertNotIn("app_setting:textures", inv["project_common_set"])
        self.assertIn("Shadows: Ultra", inv["group_header"]["app_settings"])
        self.assertIn("Volumetric Fog: High", inv["group_header"]["app_settings"])
        self.assertEqual(inv["common_app_version"], "2.5.1")
        self.assertFalse(inv["app_version_varies"])
        self.assertEqual(inv["common_upscaling"], "DLSS-SR Quality")
        self.assertFalse(inv["upscaling_varies"])

        # Per-case diff surfaces ONLY 'Textures: <val>'
        self.assertEqual(inv["varying_setting_keys"], ["textures"])
        for tier, cid in raw_tiers:
            diffs = inv["case_setting_diffs"][cid]
            self.assertEqual(len(diffs), 1)
            self.assertEqual(diffs[0]["token"], f"Textures: {tier}")

        # Case ordering respects defined choice order (Low -> Medium -> High -> Ultra -> Cinematic)
        ordered = sort_cases_by_setting_order(cases, setting_defs)
        self.assertEqual(
            [c["effective_settings"]["textures"] for c in ordered],
            ["Low", "Medium", "High", "Ultra", "Cinematic"],
        )

        # Chart Studio case labels surface ONLY Textures: <val> (no redundant Shadows/Fog/Upscaling)
        # Default settings_display="preset_overrides" emits concise Preset pill;
        # settings_display="all_settings" lists the invariant Shadows/Volumetric Fog settings.
        c_set, pills = build_grouped_subtitle_pills(
            ordered,
            {"application_setting_defs": setting_defs},
            ChartConfig(),
        )
        pill_texts = [p[0] if isinstance(p, tuple) else p for p in pills]
        self.assertTrue(any("v2.5.1" in t for t in pill_texts))
        self.assertTrue(any("DLSS-SR Quality" in t for t in pill_texts))
        self.assertTrue(any("Preset: Ultra" in t for t in pill_texts))
        _, all_pills = build_grouped_subtitle_pills(
            ordered,
            {"application_setting_defs": setting_defs},
            ChartConfig(settings_display="all_settings"),
        )
        all_pill_texts = [p[0] if isinstance(p, tuple) else p for p in all_pills]
        self.assertTrue(any("Shadows: Ultra" in t for t in all_pill_texts))
        lbl_low = case_label_lines(ordered[0], c_set, invariants=inv)
        self.assertIn("Textures: Low", lbl_low)
        self.assertFalse(any("Shadows" in line for line in lbl_low))

    def test_upscaling_pipeline_and_plan_matrix_cartesian_product(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_ups_matrix_") as td:
            db_path = Path(td) / "matrix_ups.db"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                ref0 = services.get_reference_data()
                techs_by_name = {t["name"]: t for t in ref0["pipeline_technologies"]}

                # Verify seeded Reconstruction technologies exist with proper flags
                for expected_ups in ("DLSS-SR", "AMD FSR", "Intel XeSS", "Unreal TSR", "Native"):
                    self.assertIn(expected_ups, techs_by_name)
                    self.assertEqual(int(techs_by_name[expected_ups]["upscales_frames"]), 1)
                self.assertIn("DLSS-RR", techs_by_name)
                self.assertEqual(int(techs_by_name["DLSS-RR"]["denoises_frames"]), 1)

                # Verify distinct non-colliding pill colors across NVIDIA roles (FG vs Warp vs Upscaling vs Denoiser vs Latency)
                c_fg = resolve_tech_pill_colors("DLSS-FG", "fg", vendor="NVIDIA")["accent"]
                c_warp = resolve_tech_pill_colors("Reflex 2 Frame Warp", "warp", vendor="NVIDIA")["accent"]
                c_ups = resolve_tech_pill_colors("DLSS-SR", "upscaling", vendor="NVIDIA")["accent"]
                c_den = resolve_tech_pill_colors("DLSS-RR", "denoiser", vendor="NVIDIA")["accent"]
                c_lat = resolve_tech_pill_colors("Reflex", "latency", vendor="NVIDIA")["accent"]
                self.assertEqual(len({c_fg, c_warp, c_ups, c_den, c_lat}), 5)

                # Create project, display, app, versions, tracked settings, preset, and 2 DLSS SR configs
                pid = services.create_project("Upscaling x Textures Sweep")
                disp_id = services.save_display(
                    {
                        "model": "LG 45GX950",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 165,
                        "max_resolution_w": 5120,
                        "max_resolution_h": 2160,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                app_id = services.save_application({"title": "Cyberpunk 2077", "executable_name": "Cyberpunk2077.exe"})
                v250 = services.save_application_version({"application_id": app_id, "version_label": "2.5.0"})
                v251 = services.save_application_version({"application_id": app_id, "version_label": "2.5.1"})
                services.bulk_add_common_setting_defs(app_id, ["textures", "shadows"])
                pr_ultra = services.save_application_preset(
                    {
                        "application_id": app_id,
                        "name": "Ultra",
                        "settings_json": {"textures": "Ultra", "shadows": "Ultra"},
                    }
                )

                dlss_sr_id = int(techs_by_name["DLSS-SR"]["id"])
                cfg_qual = services.save_tech_config(
                    {
                        "technology_id": dlss_sr_id,
                        "app_version": "3.10.2",
                        "quality_preset": "Quality",
                        "mode": "ON",
                        "extra_params": {"model_preset": "Transformer", "render_scale_pct": 67},
                    }
                )
                cfg_perf = services.save_tech_config(
                    {
                        "technology_id": dlss_sr_id,
                        "app_version": "3.10.2",
                        "quality_preset": "Performance",
                        "mode": "ON",
                        "extra_params": {"model_preset": "Transformer", "render_scale_pct": 50},
                    }
                )

                ref = services.get_reference_data()

                # 1. Plan Matrix: Upscaling (2) x Textures (5) = 10 cases sharing Preset: Ultra
                m_state = build_matrix_planner_state(ref, project_id=pid)
                m_state["const_vals"]["application_id"] = app_id
                m_state["const_vals"]["application_version_id"] = v251
                m_state["const_vals"]["application_preset_id"] = pr_ultra
                m_state["const_vals"]["display_id"] = disp_id
                m_state["vary_axes"] = [make_vary_axis(0, config_ids=[cfg_qual, cfg_perf], include_none=False)]
                m_state["setting_sweep_enabled"] = {"textures"}
                m_state["setting_sweeps"] = {"textures": ["Low", "Medium", "High", "Ultra", "Cinematic"]}

                plan = compute_matrix_plan(m_state)
                self.assertEqual(len(plan["rows"]), 10)
                self.assertEqual(len(plan["new_rows"]), 10)
                self.assertEqual(plan["active_setting_keys"], ["textures"])

                # Verify sparse overrides: Ultra rows get '{}' while Low/Medium/High/Cinematic get '{"textures":...}'
                ultra_rows = [r for r in plan["rows"] if r["setting_sweep_values"]["textures"] == "Ultra"]
                self.assertEqual(len(ultra_rows), 2)
                self.assertTrue(all(r["setting_overrides_json"] == "{}" for r in ultra_rows))
                low_rows = [r for r in plan["rows"] if r["setting_sweep_values"]["textures"] == "Low"]
                self.assertEqual(len(low_rows), 2)
                self.assertTrue(all(r["setting_overrides_json"] == '{"textures":"Low"}' for r in low_rows))

                # Persist all 10 cases atomically
                created = services.create_planned_cases_batch(pid, plan["selected_rows"])
                self.assertEqual(created["created_count"], 10)
                self.assertEqual(created["skipped_existing"], 0)

                # Re-running the exact same batch detects all 10 as duplicates and skips cleanly
                created_dup = services.create_planned_cases_batch(pid, plan["selected_rows"])
                self.assertEqual(created_dup["created_count"], 0)
                self.assertEqual(created_dup["skipped_existing"], 10)

                # Verify DB persistence & lnk_case_tech_config
                cases_loaded, _ = services.list_test_cases_with_stats(pid)
                self.assertEqual(len(cases_loaded), 10)
                for tc in cases_loaded:
                    self.assertEqual(tc["application_version_id"], v251)
                    self.assertEqual(tc["app_version_label"], "2.5.1")
                    self.assertEqual(tc["upscaling_technology"], "DLSS-SR")
                    self.assertEqual(len(tc["tech_config_ids"]), 1)

                # 2. Plan Matrix: Application Version sweep (2.5.0 vs 2.5.1) on Quality + Ultra
                m_ver = build_matrix_planner_state(ref, project_id=pid)
                m_ver["const_vals"]["application_id"] = app_id
                m_ver["modes"]["application_version_id"] = "var"
                m_ver["var_vals"]["application_version_id"] = [v250, v251]
                m_ver["const_vals"]["application_preset_id"] = pr_ultra
                m_ver["const_vals"]["display_id"] = disp_id
                m_ver["vary_axes"] = [make_vary_axis(0, config_ids=[cfg_qual], include_none=False)]

                ver_plan = compute_matrix_plan(m_ver)
                self.assertEqual(len(ver_plan["rows"]), 2)
                # v251 + Quality + Ultra ALREADY EXISTS from sweep #1; v250 is NEW!
                self.assertEqual(len(ver_plan["exist_rows"]), 1)
                self.assertEqual(len(ver_plan["new_rows"]), 1)
                self.assertEqual(ver_plan["new_rows"][0]["application_version_id"], v250)

                created_ver = services.create_planned_cases_batch(pid, ver_plan["selected_rows"])
                self.assertEqual(created_ver["created_count"], 1)

    def test_reconstruction_migration_backfill_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_recon_mig_") as td:
            db_path = Path(td) / "recon_mig.db"
            schema_sql = db.SCHEMA_PATH.read_text(encoding="utf-8")
            # Build a DB with pre-refinement pipeline_tech_config (no scaling_mode/render_scale_pct/model_preset/model_variant)
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute("PRAGMA foreign_keys = OFF;")
                conn.executescript(schema_sql)
                conn.executescript(
                    """
                    CREATE TABLE pipeline_tech_config_legacy (
                        id             INTEGER PRIMARY KEY AUTOINCREMENT,
                        technology_id  INTEGER NOT NULL REFERENCES pipeline_technology(id) ON DELETE RESTRICT,
                        app_version    TEXT,
                        model_version  TEXT,
                        quality_preset TEXT,
                        mode           TEXT NOT NULL DEFAULT 'ON',
                        multiplier     REAL,
                        target_fps     INTEGER,
                        extra_params   TEXT
                    );
                    DROP TABLE pipeline_tech_config;
                    ALTER TABLE pipeline_tech_config_legacy RENAME TO pipeline_tech_config;
                    """
                )
                # Also simulate legacy verbose names ('DLSS Super Resolution' / 'DLSS Ray Reconstruction')
                conn.execute("UPDATE pipeline_technology SET name = 'DLSS Super Resolution' WHERE name = 'DLSS-SR';")
                conn.execute("UPDATE pipeline_technology SET name = 'DLSS Ray Reconstruction' WHERE name = 'DLSS-RR';")
                sr_id = conn.execute("SELECT id FROM pipeline_technology WHERE name = 'DLSS Super Resolution';").fetchone()[0]
                rr_id = conn.execute("SELECT id FROM pipeline_technology WHERE name = 'DLSS Ray Reconstruction';").fetchone()[0]
                fg_id = conn.execute("SELECT id FROM pipeline_technology WHERE name = 'DLSS-FG';").fetchone()[0]
                ls_id = conn.execute("SELECT id FROM pipeline_technology WHERE name = 'LSFG';").fetchone()[0]

                conn.execute(
                    """
                    INSERT INTO pipeline_tech_config (id, technology_id, model_version, quality_preset, mode, extra_params)
                    VALUES (1, ?, '310.9.16.0', 'Quality', 'ON', '{"model_architecture":"Transformer","custom_flag":1}');
                    """,
                    (sr_id,),
                )
                conn.execute(
                    """
                    INSERT INTO pipeline_tech_config (id, technology_id, model_version, quality_preset, mode)
                    VALUES (4, ?, '310.9.16.0', 'Quality', 'ON');
                    """,
                    (rr_id,),
                )
                conn.execute(
                    """
                    INSERT INTO pipeline_tech_config (id, technology_id, model_version, quality_preset, mode, multiplier)
                    VALUES (2, ?, '310.2.1', 'Preset B', 'FIXED', 2);
                    """,
                    (fg_id,),
                )
                conn.execute(
                    """
                    INSERT INTO pipeline_tech_config (id, technology_id, model_version, quality_preset, mode, multiplier)
                    VALUES (3, ?, '3.1', 'Performance', 'FIXED', 2);
                    """,
                    (ls_id,),
                )
                conn.commit()

            # First migration run
            db.init_db(db_path)
            with db.get_connection(db_path) as conn:
                r1 = dict(conn.execute("SELECT * FROM pipeline_tech_config WHERE id = 1;").fetchone())
                r2 = dict(conn.execute("SELECT * FROM pipeline_tech_config WHERE id = 2;").fetchone())
                r3 = dict(conn.execute("SELECT * FROM pipeline_tech_config WHERE id = 3;").fetchone())
                self.assertEqual(r1["scaling_mode"], "Quality")
                self.assertAlmostEqual(float(r1["render_scale_pct"]), 67.0)
                self.assertEqual(r1["model_variant"], "Transformer")
                self.assertIsNone(r1["instruction"])
                self.assertIsNone(r1["quality_preset"])
                # Non-migrated custom extra_params key preserved; migrated key removed
                self.assertEqual(json.loads(r1["extra_params"]), {"custom_flag": 1})

                self.assertEqual(r2["model_preset"], "Preset B")
                # LSFG 'Performance' stays untouched in quality_preset
                self.assertEqual(r3["quality_preset"], "Performance")
                self.assertIsNone(r3["model_preset"])

                # All 6 reconstruction technologies share stage_category='reconstruction'
                recon_names = {
                    r["name"]
                    for r in conn.execute(
                        "SELECT name FROM pipeline_technology WHERE stage_category = 'reconstruction';"
                    ).fetchall()
                }
                self.assertEqual(
                    recon_names,
                    {
                        "DLSS-SR",
                        "DLSS-RR",
                        "AMD FSR",
                        "Intel XeSS",
                        "Unreal TSR",
                        "Native",
                    },
                )
                # Legacy DLSS-SR / DLSS-RR configs preserved under consolidated names
                r4_tech = conn.execute(
                    "SELECT t.name FROM pipeline_tech_config c JOIN pipeline_technology t ON t.id = c.technology_id WHERE c.id = 4;"
                ).fetchone()["name"]
                self.assertEqual(r4_tech, "DLSS-RR")

            # Second migration run MUST be a clean no-op
            with db.get_connection(db_path) as conn:
                changed2 = db.ensure_pipeline_upscaling_schema(conn)
                self.assertFalse(changed2)

    def test_smart_defaults_custom_extensibility_and_common_knobs_cleanup(self) -> None:
        # DLSS-SR preset -> arch smart suggestions (CNN / Transformer)
        for p in ("C", "Preset C", "E", "Preset E", "F", "Preset F"):
            self.assertEqual(suggest_model_variant_for_preset("DLSS-SR", p), "CNN")
        for p in ("J", "Preset J", "K", "Preset K", "L", "Preset L", "M", "Preset M"):
            self.assertEqual(suggest_model_variant_for_preset("DLSS-SR", p), "Transformer")

        # DLSS-RR preset -> arch smart suggestions
        for p in ("D", "Preset D", "E", "Preset E", "F", "Preset F"):
            self.assertEqual(suggest_model_variant_for_preset("DLSS-RR", p), "Transformer")

        # Scaling-to-percent defaults
        self.assertEqual(default_render_scale_for_mode("Native"), 100.0)
        self.assertEqual(default_render_scale_for_mode("DLAA / Native"), 100.0)
        self.assertEqual(default_render_scale_for_mode("Quality"), 67.0)
        self.assertEqual(default_render_scale_for_mode("Balanced"), 58.0)
        self.assertEqual(default_render_scale_for_mode("Performance"), 50.0)
        self.assertEqual(default_render_scale_for_mode("Ultra Performance"), 33.0)
        self.assertIsNone(default_render_scale_for_mode("Custom"))

        # Common Knobs no longer includes Ray Reconstruction
        common_keys = {t["setting_key"] for t in COMMON_SETTING_TEMPLATES}
        self.assertNotIn("ray_reconstruction", common_keys)

        # Optional instruction field (INT8 / FP8) + custom render scale (77%) + distinct Preset K vs Preset M
        with tempfile.TemporaryDirectory(prefix="llab_recon_ext_") as td:
            db_path = Path(td) / "ext.db"
            db.init_db(db_path)
            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                ref = services.get_reference_data()
                t_map = {t["name"]: int(t["id"]) for t in ref["pipeline_technologies"]}

                c_k = services.save_tech_config(
                    {
                        "technology_id": t_map["DLSS-SR"],
                        "model_version": "310.9.16.0",
                        "scaling_mode": "Quality",
                        "render_scale_pct": 67.0,
                        "model_preset": "Preset K",
                        "model_variant": "Transformer",
                        "mode": "ON",
                    }
                )
                c_m = services.save_tech_config(
                    {
                        "technology_id": t_map["DLSS-SR"],
                        "model_version": "310.9.16.0",
                        "scaling_mode": "Quality",
                        "render_scale_pct": 67.0,
                        "model_preset": "Preset M",
                        "model_variant": "Transformer",
                        "mode": "ON",
                    }
                )
                c_fsr = services.save_tech_config(
                    {
                        "technology_id": t_map["AMD FSR"],
                        "model_version": "4.0.2",
                        "scaling_mode": "Custom",
                        "render_scale_pct": 77.0,
                        "instruction": "INT8",
                        "mode": "ON",
                    }
                )
                c_fp8 = services.save_tech_config(
                    {
                        "technology_id": t_map["AMD FSR"],
                        "model_version": "4.0.2",
                        "scaling_mode": "Custom",
                        "render_scale_pct": 77.0,
                        "instruction": "FP8",
                        "mode": "ON",
                    }
                )
                self.assertEqual(len({c_k, c_m, c_fsr, c_fp8}), 4)

                # Exact duplicate is rejected cleanly
                with self.assertRaises(ValueError):
                    services.save_tech_config(
                        {
                            "technology_id": t_map["DLSS-SR"],
                            "model_version": "310.9.16.0",
                            "scaling_mode": "Quality",
                            "render_scale_pct": 67.0,
                            "model_preset": "Preset M",
                            "model_variant": "Transformer",
                            "mode": "ON",
                        }
                    )

                ref2 = services.get_reference_data()
                facets = extract_scoped_facets(ref2["pipeline_tech_configs"])
                self.assertIn("scaling_mode", facets)
                self.assertIn("model_variant", facets)
                self.assertIn("instruction", facets)
                self.assertIn("INT8", facets["instruction"])
                self.assertIn("FP8", facets["instruction"])
                self.assertIn("Transformer", facets["model_variant"])

    def test_reconstruction_stage_exclusivity_and_matrix_cross_sweep(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_recon_excl_") as td:
            db_path = Path(td) / "excl.db"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                pid = services.create_project("Recon Exclusivity Matrix")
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
                services.bulk_add_common_setting_defs(app_id, ["textures"])
                pr_ultra = services.save_application_preset(
                    {"application_id": app_id, "name": "Ultra", "settings_json": {"textures": "Ultra"}}
                )

                ref0 = services.get_reference_data()
                t_map = {t["name"]: int(t["id"]) for t in ref0["pipeline_technologies"]}

                cfg_sr_k = services.save_tech_config(
                    {
                        "technology_id": t_map["DLSS-SR"],
                        "model_version": "310.9.16.0",
                        "scaling_mode": "Quality",
                        "render_scale_pct": 67.0,
                        "model_preset": "Preset K",
                        "model_variant": "TRN",
                        "mode": "ON",
                    }
                )
                cfg_sr_m = services.save_tech_config(
                    {
                        "technology_id": t_map["DLSS-SR"],
                        "model_version": "310.9.16.0",
                        "scaling_mode": "Quality",
                        "render_scale_pct": 67.0,
                        "model_preset": "Preset M",
                        "model_variant": "TRNv2",
                        "mode": "ON",
                    }
                )
                cfg_rr_f = services.save_tech_config(
                    {
                        "technology_id": t_map["DLSS-RR"],
                        "model_version": "310.9.16.0",
                        "scaling_mode": "Quality",
                        "render_scale_pct": 67.0,
                        "model_preset": "Preset F",
                        "model_variant": "TRNv2",
                        "mode": "ON",
                    }
                )
                cfg_fg_b = services.save_tech_config(
                    {
                        "technology_id": t_map["DLSS-FG"],
                        "model_version": "310.9.16.0",
                        "model_preset": "Preset B",
                        "mode": "FIXED",
                        "multiplier": 2.0,
                    }
                )

                ref = services.get_reference_data()
                cfgs_by_id = {int(c["id"]): c for c in ref["pipeline_tech_configs"]}

                # 1. Varying [DLSS-SR K, DLSS-SR M, DLSS-RR F] x [DLSS-FG X2 Preset B] x [Textures: High, Ultra] -> 6 cases
                m_state = build_matrix_planner_state(ref, project_id=pid)
                m_state["const_vals"]["application_id"] = app_id
                m_state["const_vals"]["application_preset_id"] = pr_ultra
                m_state["const_vals"]["display_id"] = disp_id
                m_state["pinned_tech_ids"] = [cfg_fg_b]
                m_state["vary_axes"] = [
                    make_vary_axis(0, config_ids=[cfg_sr_k, cfg_sr_m, cfg_rr_f], include_none=False)
                ]
                m_state["setting_sweep_enabled"] = {"textures"}
                m_state["setting_sweeps"] = {"textures": ["High", "Ultra"]}

                plan = compute_matrix_plan(m_state)
                self.assertEqual(len(plan["rows"]), 6)
                stack_keys = set()
                for row in plan["rows"]:
                    recon_in_row = [cid for cid in row["tech_config_ids"] if is_reconstruction_tech(cfgs_by_id[cid])]
                    self.assertEqual(len(recon_in_row), 1)
                    self.assertIn(cfg_fg_b, row["tech_config_ids"])
                    stack_keys.add(tuple(row["tech_config_ids"]))
                self.assertEqual(len(stack_keys), 3)

                res = services.create_planned_cases_batch(pid, plan["selected_rows"])
                self.assertEqual(res["created_count"], 6)

                # 2. Attempting to cross two reconstruction configs across two axes never emits SR + RR together
                bad_cross = compose_tech_stack_axes(
                    [],
                    [
                        make_vary_axis(0, config_ids=[cfg_sr_k], include_none=False),
                        make_vary_axis(1, config_ids=[cfg_rr_f], include_none=False),
                    ],
                    configs_by_id=cfgs_by_id,
                )
                self.assertEqual(bad_cross, [])

                # 3. Direct save_test_case rejects combining SR + RR on a single case
                with self.assertRaises(ValueError):
                    services.save_test_case(
                        {
                            "project_id": pid,
                            "application_id": app_id,
                            "display_id": disp_id,
                            "tested_refresh_rate_hz": 240,
                            "tested_v_sync_condition": "OFF",
                            "tested_vrr_condition": True,
                            "tech_config_ids": [cfg_sr_k, cfg_rr_f],
                        }
                    )

    def test_granular_reconstruction_invariant_collapsing_and_deterministic_hsl_shifts(self) -> None:
        def _mk_case(
            cid: int,
            tech_name: str,
            vendor: str,
            mod_ver: str,
            scaling_mode: str,
            scale_pct: float,
            model_preset: str | None = None,
            model_variant: str | None = None,
            instruction: str | None = None,
            denoises: int = 0,
        ) -> dict[str, object]:
            return {
                "id": cid,
                "application_id": 1,
                "tested_app": "Cyberpunk 2077 (Ultra)",
                "display_model": "LG OLED",
                "tested_refresh_rate_hz": 165.0,
                "tested_v_sync_condition": "OFF",
                "tested_vrr_condition": 1,
                "tested_framerate_cap": None,
                "input_stimulus": "CLICK",
                "tech_stack": [
                    {
                        "technology_name": tech_name,
                        "vendor": vendor,
                        "stage_category": "reconstruction",
                        "upscales_frames": 1,
                        "denoises_frames": denoises,
                        "generates_frames": 0,
                        "reduces_latency": 0,
                        "model_version": mod_ver,
                        "scaling_mode": scaling_mode,
                        "render_scale_pct": scale_pct,
                        "model_preset": model_preset,
                        "model_variant": model_variant,
                        "instruction": instruction,
                    }
                ],
            }

        # Scenario A: Sweep across presets/upscalers at fixed 67% Quality
        cases_a = [
            _mk_case(1, "DLSS-SR", "NVIDIA", "310.9.16.0", "Quality", 67.0, "Preset C", "CNN"),
            _mk_case(2, "DLSS-SR", "NVIDIA", "310.9.16.0", "Quality", 67.0, "Preset M", "Transformer"),
            _mk_case(3, "DLSS-RR", "NVIDIA", "310.9.16.0", "Quality", 67.0, "Preset F", "Transformer", denoises=1),
            _mk_case(4, "AMD FSR", "AMD", "4.0.2", "Quality", 67.0, None, None, instruction="INT8"),
            _mk_case(5, "Intel XeSS", "Intel", "2.0.2", "Quality", 67.0, None, None),
        ]
        inv_a = analyze_case_invariants(cases_a)
        rec_inv_a = inv_a["reconstruction_invariants"]
        self.assertIsNotNone(rec_inv_a)
        assert rec_inv_a is not None
        self.assertTrue(rec_inv_a["const_scaling"])
        self.assertEqual(rec_inv_a["header_summary"], "Quality (67%)")

        labels_a = [
            format_upscaling_stage_label(c["tech_stack"][0], invariants=inv_a)
            for c in cases_a
        ]
        self.assertEqual(
            labels_a,
            [
                "DLSS-SR Preset C (CNN)",
                "DLSS-SR Preset M (Transformer)",
                "DLSS-RR Preset F (Transformer)",
                "FSR 4.0.2 (INT8)",
                "XeSS 2.0.2",
            ],
        )

        # Deterministic HSL shift across DLSS-SR Preset C (CNN) vs Preset M (Transformer)
        sr_inv = inv_a["tech_invariants"]["DLSS-SR"]
        self.assertTrue(sr_inv["has_multiple_versions"])
        vk_c = stage_version_key(cases_a[0]["tech_stack"][0])
        vk_m = stage_version_key(cases_a[1]["tech_stack"][0])
        self.assertNotEqual(vk_c, vk_m)
        clr_c = resolve_tech_pill_colors(
            "DLSS-SR",
            "upscaling",
            vendor="NVIDIA",
            version_key=vk_c,
            distinct_versions=sr_inv["distinct_versions"],
        )["accent"]
        clr_m = resolve_tech_pill_colors(
            "DLSS-SR",
            "upscaling",
            vendor="NVIDIA",
            version_key=vk_m,
            distinct_versions=sr_inv["distinct_versions"],
        )["accent"]
        self.assertNotEqual(clr_c, clr_m)

        # Scenario B: Sweep across scaling tiers on fixed DLSS-SR 310.9.16.0 · Preset M (Transformer)
        cases_b = [
            _mk_case(10, "DLSS-SR", "NVIDIA", "310.9.16.0", "Native", 100.0, "Preset M", "Transformer"),
            _mk_case(11, "DLSS-SR", "NVIDIA", "310.9.16.0", "Quality", 67.0, "Preset M", "Transformer"),
            _mk_case(12, "DLSS-SR", "NVIDIA", "310.9.16.0", "Performance", 50.0, "Preset M", "Transformer"),
        ]
        inv_b = analyze_case_invariants(cases_b)
        rec_inv_b = inv_b["reconstruction_invariants"]
        self.assertIsNotNone(rec_inv_b)
        assert rec_inv_b is not None
        self.assertEqual(rec_inv_b["header_summary"], "DLSS-SR 310.9.16.0 Preset M (Transformer)")

        labels_b = [
            format_upscaling_stage_label(c["tech_stack"][0], invariants=inv_b)
            for c in cases_b
        ]
        self.assertEqual(labels_b, ["Native (100%)", "Quality (67%)", "Performance (50%)"])
        # Legacy "DLAA / Native" rows also normalize cleanly to "Native (100%)"
        legacy_case = _mk_case(13, "CIG TSR", "Generic", None, "DLAA / Native", 100.0, None, None)
        self.assertEqual(format_upscaling_stage_label(legacy_case["tech_stack"][0]), "CIG TSR Native (100%)")

    def test_short_name_consolidation_idempotency_and_fk_integrity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_short_names_") as td:
            db_path = Path(td) / "short_names.db"
            db.init_db(db_path)

            # Revert seeded names to legacy verbose names and attach real configs + test_case links
            with db.get_connection(db_path) as conn:
                conn.execute("UPDATE pipeline_technology SET name = 'DLSS Super Resolution' WHERE name = 'DLSS-SR';")
                conn.execute("UPDATE pipeline_technology SET name = 'DLSS Ray Reconstruction' WHERE name = 'DLSS-RR';")
                sr_id = conn.execute("SELECT id FROM pipeline_technology WHERE name = 'DLSS Super Resolution';").fetchone()["id"]
                rr_id = conn.execute("SELECT id FROM pipeline_technology WHERE name = 'DLSS Ray Reconstruction';").fetchone()["id"]

                cur_cfg_sr = conn.execute(
                    """
                    INSERT INTO pipeline_tech_config
                        (technology_id, model_version, scaling_mode, render_scale_pct, model_preset, model_variant, mode)
                    VALUES (?, '310.9.16.0', 'Quality', 67.0, 'Preset K', 'Transformer', 'ON');
                    """,
                    (sr_id,),
                )
                cfg_sr_id = int(cur_cfg_sr.lastrowid)
                cur_cfg_rr = conn.execute(
                    """
                    INSERT INTO pipeline_tech_config
                        (technology_id, model_version, scaling_mode, render_scale_pct, model_preset, model_variant, mode)
                    VALUES (?, '310.9.16.0', 'Quality', 67.0, 'Preset F', 'Transformer', 'ON');
                    """,
                    (rr_id,),
                )
                cfg_rr_id = int(cur_cfg_rr.lastrowid)

                pid = int(
                    conn.execute(
                        "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('Short Name Migration', datetime('now'), datetime('now'));"
                    ).lastrowid
                )
                aid = int(conn.execute("INSERT INTO application (title, executable_name) VALUES ('Cyberpunk 2077', 'Cyberpunk2077.exe');").lastrowid)
                did = int(
                    conn.execute(
                        "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) VALUES ('LG OLED', 'OLED', 240, 3840, 2160, 'G-sync-compatible/Freesync');"
                    ).lastrowid
                )
                tc1 = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition) VALUES (?, ?, ?, 240, 'OFF', 1);",
                        (pid, aid, did),
                    ).lastrowid
                )
                tc2 = int(
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition) VALUES (?, ?, ?, 240, 'OFF', 1);",
                        (pid, aid, did),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order) VALUES (?, ?, 1);",
                    (tc1, cfg_sr_id),
                )
                conn.execute(
                    "INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order) VALUES (?, ?, 1);",
                    (tc2, cfg_rr_id),
                )
                conn.execute(
                    "INSERT INTO lnk_app_supported_tech (application_id, technology_id) VALUES (?, ?);",
                    (aid, sr_id),
                )
                conn.commit()

            # First migration pass consolidates verbose names without breaking any FK
            db.init_db(db_path)
            with db.get_connection(db_path) as conn:
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])
                names = {r["name"] for r in conn.execute("SELECT name FROM pipeline_technology;").fetchall()}
                self.assertIn("DLSS-SR", names)
                self.assertIn("DLSS-RR", names)
                self.assertIn("DLSS-FG", names)
                self.assertNotIn("DLSS Super Resolution", names)
                self.assertNotIn("DLSS Ray Reconstruction", names)

                linked = {
                    (int(r["test_case_id"]), r["name"])
                    for r in conn.execute(
                        """
                        SELECT l.test_case_id, t.name
                        FROM lnk_case_tech_config l
                        JOIN pipeline_tech_config c ON c.id = l.tech_config_id
                        JOIN pipeline_technology t ON t.id = c.technology_id;
                        """
                    ).fetchall()
                }
                self.assertEqual(linked, {(tc1, "DLSS-SR"), (tc2, "DLSS-RR")})

            # Second pass must be strictly idempotent (no-op and zero FK errors)
            db.init_db(db_path)
            with db.get_connection(db_path) as conn:
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])
                self.assertFalse(db.ensure_pipeline_upscaling_schema(conn))
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM lnk_case_tech_config;").fetchone()[0],
                    2,
                )

    def test_app_tech_compatibility_tristate_and_matrix_filtering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_app_compat_") as td:
            db_path = Path(td) / "compat.db"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                ref0 = services.get_reference_data()
                techs_by_name = {t["name"]: t for t in ref0["pipeline_technologies"]}

                # Verify shared picker grouping includes only IN_GAME techs across 3 rows
                grouped = group_in_game_technologies(ref0["pipeline_technologies"])
                group_titles = [g[0] for g in grouped]
                self.assertIn("Reconstruction / Upscaling", group_titles)
                self.assertIn("Frame Generation (In-Game)", group_titles)
                self.assertIn("Latency Reduction (In-Game)", group_titles)
                all_grouped_names = {t["name"] for _, _, ts in grouped for t in ts}
                self.assertIn("DLSS-SR", all_grouped_names)
                self.assertIn("DLSS-RR", all_grouped_names)
                self.assertIn("DLSS-FG", all_grouped_names)
                self.assertIn("Reflex", all_grouped_names)
                self.assertNotIn("LSFG", all_grouped_names)

                # Seed representative configs across IN_GAME + EXTERNAL_APP
                cfg_sr = services.save_tech_config(
                    {
                        "technology_id": int(techs_by_name["DLSS-SR"]["id"]),
                        "model_version": "310.9.16.0",
                        "scaling_mode": "Quality",
                        "render_scale_pct": 67.0,
                        "mode": "ON",
                    }
                )
                cfg_rr = services.save_tech_config(
                    {
                        "technology_id": int(techs_by_name["DLSS-RR"]["id"]),
                        "model_version": "310.9.16.0",
                        "scaling_mode": "Quality",
                        "render_scale_pct": 67.0,
                        "mode": "ON",
                    }
                )
                cfg_fg = services.save_tech_config(
                    {
                        "technology_id": int(techs_by_name["DLSS-FG"]["id"]),
                        "model_version": "310.9.16.0",
                        "model_preset": "Preset B",
                        "mode": "FIXED",
                        "multiplier": 2.0,
                    }
                )
                cfg_reflex = services.save_tech_config(
                    {
                        "technology_id": int(techs_by_name["Reflex"]["id"]),
                        "mode": "ON",
                    }
                )
                cfg_lsfg = services.save_tech_config(
                    {
                        "technology_id": int(techs_by_name["LSFG"]["id"]),
                        "app_version": "3.1",
                        "mode": "FIXED",
                        "multiplier": 2.0,
                    }
                )

                # Create 3 apps covering all 3 compatibility states
                app_unconf = services.save_application({"title": "Unconfigured Game", "executable_name": "unconf.exe"})
                app_empty = services.save_application({"title": "Aperture Grille BtW", "executable_name": "ag_btw.exe"})
                app_sel = services.save_application({"title": "Selective Shooter", "executable_name": "shooter.exe"})

                # State 1: Unconfigured (tech_compat_configured = 0) -> everything compatible
                c_unconf = services.get_app_tech_compatibility(app_unconf)
                self.assertFalse(c_unconf["configured"])
                for name in ("DLSS-SR", "DLSS-RR", "DLSS-FG", "Reflex", "LSFG"):
                    self.assertTrue(services.is_tech_compatible_for_app(techs_by_name[name], c_unconf))

                # State 2: Configured empty (tech_compat_configured = 1, 0 rows) -> IN_GAME hidden, EXTERNAL_APP visible
                c_empty = services.set_app_tech_compatibility(app_empty, [], configured=True)
                self.assertTrue(c_empty["configured"])
                self.assertEqual(c_empty["supported_tech_ids"], set())
                for name in ("DLSS-SR", "DLSS-RR", "DLSS-FG", "Reflex"):
                    self.assertFalse(services.is_tech_compatible_for_app(techs_by_name[name], c_empty))
                self.assertTrue(services.is_tech_compatible_for_app(techs_by_name["LSFG"], c_empty))

                # State 3: Configured selective (DLSS-SR + Reflex only)
                c_sel = services.set_app_tech_compatibility(
                    app_sel,
                    [int(techs_by_name["DLSS-SR"]["id"]), int(techs_by_name["Reflex"]["id"])],
                    configured=True,
                )
                self.assertTrue(c_sel["configured"])
                self.assertTrue(services.is_tech_compatible_for_app(techs_by_name["DLSS-SR"], c_sel))
                self.assertTrue(services.is_tech_compatible_for_app(techs_by_name["Reflex"], c_sel))
                self.assertTrue(services.is_tech_compatible_for_app(techs_by_name["LSFG"], c_sel))
                self.assertFalse(services.is_tech_compatible_for_app(techs_by_name["DLSS-RR"], c_sel))
                self.assertFalse(services.is_tech_compatible_for_app(techs_by_name["DLSS-FG"], c_sel))

                # Verify matrix planner tree filtering + Show unsupported (N) toggle
                ref = services.get_reference_data()
                m_state = build_matrix_planner_state(ref, project_id=None)
                m_state["modes"]["application_id"] = "const"

                # Unconfigured app -> all 5 configs visible, 0 unsupported
                m_state["const_vals"]["application_id"] = app_unconf
                vis_unconf, hid_unconf = visible_tech_configs_for_state(m_state)
                self.assertEqual(len(vis_unconf), 5)
                self.assertEqual(hid_unconf, 0)

                # Configured empty app -> only LSFG visible, 4 unsupported hidden
                m_state["const_vals"]["application_id"] = app_empty
                vis_empty, hid_empty = visible_tech_configs_for_state(m_state)
                self.assertEqual({int(c["id"]) for c in vis_empty}, {cfg_lsfg})
                self.assertEqual(hid_empty, 4)

                # Configured selective app -> DLSS-SR, Reflex, LSFG visible; DLSS-RR & DLSS-FG hidden (2 unsupported)
                m_state["const_vals"]["application_id"] = app_sel
                vis_sel, hid_sel = visible_tech_configs_for_state(m_state)
                self.assertEqual({int(c["id"]) for c in vis_sel}, {cfg_sr, cfg_reflex, cfg_lsfg})
                self.assertEqual(hid_sel, 2)

                # Toggling Show unsupported reveals all 5 configs while preserving unsupported count & DB state
                m_state["show_unsupported_techs"] = True
                vis_all, hid_all = visible_tech_configs_for_state(m_state)
                self.assertEqual(len(vis_all), 5)
                self.assertEqual(hid_all, 2)
                self.assertEqual(
                    services.get_app_tech_compatibility(app_sel)["supported_tech_ids"],
                    {int(techs_by_name["DLSS-SR"]["id"]), int(techs_by_name["Reflex"]["id"])},
                )

                # Resetting (Show All) restores configured=False and clears linked rows
                c_reset = services.set_app_tech_compatibility(app_sel, [], configured=False)
                self.assertFalse(c_reset["configured"])
                self.assertEqual(c_reset["supported_tech_ids"], set())
                self.assertTrue(services.is_tech_compatible_for_app(techs_by_name["DLSS-FG"], c_reset))

    def test_multi_game_wizard_persistence_flow(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_multigame_wiz_") as td:
            db_path = Path(td) / "multigame.db"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                disp_id = services.save_display(
                    {
                        "model": "LG OLED 240",
                        "display_panel_type": "OLED",
                        "max_refresh_rate": 240,
                        "max_resolution_w": 3840,
                        "max_resolution_h": 2160,
                        "vrr_type": "G-sync-compatible/Freesync",
                    }
                )
                ref0 = services.get_reference_data()
                t_map = {t["name"]: int(t["id"]) for t in ref0["pipeline_technologies"]}

                # Game A: Cyberpunk 2077 v2.5.1 + RT Overdrive preset + DLSS-SR (Quality vs Performance)
                app_a = services.save_application({"title": "Cyberpunk 2077", "executable_name": "Cyberpunk2077.exe"})
                ver_a = services.save_application_version({"application_id": app_a, "version_label": "2.5.1"})
                services.bulk_add_common_setting_defs(app_a, ["textures"])
                preset_a = services.save_application_preset(
                    {"application_id": app_a, "name": "RT Overdrive", "settings_json": {"textures": "Ultra"}}
                )
                services.set_app_tech_compatibility(app_a, [t_map["DLSS-SR"], t_map["Reflex"]], configured=True)
                cfg_sr_q = services.save_tech_config(
                    {
                        "technology_id": t_map["DLSS-SR"],
                        "model_version": "310.9.16.0",
                        "scaling_mode": "Quality",
                        "render_scale_pct": 67.0,
                        "mode": "ON",
                    }
                )
                cfg_sr_p = services.save_tech_config(
                    {
                        "technology_id": t_map["DLSS-SR"],
                        "model_version": "310.9.16.0",
                        "scaling_mode": "Performance",
                        "render_scale_pct": 50.0,
                        "mode": "ON",
                    }
                )

                # Game B: Aperture Grille BtW v1.0 (no in-game techs) + LSFG X2
                app_b = services.save_application({"title": "Aperture Grille BtW", "executable_name": "ag_btw.exe"})
                ver_b = services.save_application_version({"application_id": app_b, "version_label": "1.0"})
                services.set_app_tech_compatibility(app_b, [], configured=True)
                cfg_lsfg = services.save_tech_config(
                    {
                        "technology_id": t_map["LSFG"],
                        "app_version": "3.1",
                        "mode": "FIXED",
                        "multiplier": 2.0,
                    }
                )

                ref = services.get_reference_data()

                # Step 3 pass #1 (Game A): Save & Add Another Game creates project once + commits Game A cases
                m_a = build_matrix_planner_state(ref, project_id=None)
                m_a["const_vals"]["application_id"] = app_a
                m_a["const_vals"]["application_version_id"] = ver_a
                m_a["const_vals"]["application_preset_id"] = preset_a
                m_a["const_vals"]["display_id"] = disp_id
                m_a["vary_axes"] = [make_vary_axis(0, config_ids=[cfg_sr_q, cfg_sr_p], include_none=False)]
                plan_a = compute_matrix_plan(m_a)
                self.assertEqual(len(plan_a["selected_rows"]), 2)

                created_proj = services.create_project_with_matrix(
                    name="Multi-Game Study",
                    description="Cyberpunk + Aperture Grille",
                    target_runs_per_case=5,
                    min_valid_shots_per_run=50,
                    ci_target_mode="relative",
                    ci_target_pct=2.5,
                    planned_rows=plan_a["selected_rows"],
                )
                pid = int(created_proj["project_id"])
                self.assertEqual(created_proj["created_count"], 2)

                # Step 3 pass #2 (Game B): Finish & Add N Cases appends to SAME project_id without duplicate project
                m_b = build_matrix_planner_state(ref, project_id=pid)
                m_b["const_vals"]["application_id"] = app_b
                m_b["const_vals"]["application_version_id"] = ver_b
                m_b["const_vals"]["application_preset_id"] = None
                m_b["const_vals"]["display_id"] = disp_id
                m_b["vary_axes"] = [make_vary_axis(0, config_ids=[cfg_lsfg], include_none=True)]
                plan_b = compute_matrix_plan(m_b)
                self.assertEqual(len(plan_b["selected_rows"]), 2)

                res_b = services.create_planned_cases_batch(pid, plan_b["selected_rows"])
                self.assertEqual(res_b["created_count"], 2)
                self.assertEqual(res_b["skipped_existing"], 0)

                # Exactly 1 project exists, with 4 cleanly isolated cases (2 Game A + 2 Game B)
                projects = services.list_projects()
                self.assertEqual(len(projects), 1)
                self.assertEqual(int(projects[0]["id"]), pid)

                cases_loaded, _ = services.list_test_cases_with_stats(pid)
                self.assertEqual(len(cases_loaded), 4)
                cases_a = [c for c in cases_loaded if int(c["application_id"]) == app_a]
                cases_b = [c for c in cases_loaded if int(c["application_id"]) == app_b]
                self.assertEqual(len(cases_a), 2)
                self.assertEqual(len(cases_b), 2)
                for c in cases_a:
                    self.assertEqual(int(c["application_version_id"]), ver_a)
                    self.assertEqual(int(c["application_preset_id"]), preset_a)
                    self.assertEqual(c["upscaling_technology"], "DLSS-SR")
                for c in cases_b:
                    self.assertEqual(int(c["application_version_id"]), ver_b)
                    self.assertIsNone(c["application_preset_id"])
                    self.assertIsNone(c["upscaling_technology"])
                self.assertEqual(
                    sorted(len(c["tech_config_ids"]) for c in cases_b),
                    [0, 1],
                )

                # Re-submitting Game A's batch on the same project detects duplicates cleanly
                dup_a = services.create_planned_cases_batch(pid, plan_a["selected_rows"])
                self.assertEqual(dup_a["created_count"], 0)
                self.assertEqual(dup_a["skipped_existing"], 2)


if __name__ == "__main__":
    unittest.main()
