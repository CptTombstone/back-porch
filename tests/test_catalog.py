from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from catalog_sync import (
    DEFAULT_CATALOG_DIR,
    compute_catalog_hash,
    export_all_to_catalog,
    export_app_to_catalog,
    get_catalog_status,
    sync_catalog,
    sync_catalog_db,
)
from db import ensure_catalog_schema, get_connection, init_db
import services


def _seed_rich_reference_db(db_path: Path) -> dict[str, int]:
    """Create a fresh DB with custom technologies, pipeline configs, and a rich application."""
    init_db(db_path)
    with patch.object(services, "get_connection", side_effect=lambda: get_connection(db_path)):
        tech_id = services.save_pipeline_technology(
            {
                "name": "Custom TSR",
                "vendor": "Custom Studio",
                "integration_layer": "IN_GAME",
                "mechanism": "OTHER",
                "stage_category": "reconstruction",
                "upscales_frames": True,
            }
        )
        cfg_id = services.save_tech_config(
            {
                "technology_id": tech_id,
                "mode": "ON",
                "scaling_mode": "Quality",
                "render_scale_pct": 67.0,
                "model_version": "1.2.0",
            }
        )
        app_id = services.save_application(
            {
                "title": "Test Game Alpha",
                "executable_name": "TestGameAlpha.exe",
            }
        )
        ver_id = services.save_application_version(
            {
                "application_id": app_id,
                "version_label": "1.4.2",
                "release_notes": "Patch 1.4.2 balance pass",
            }
        )
        sc_id = services.create_application_scene(
            app_id,
            name="City Center Benchmark",
            load_profile="CPU-Heavy",
            route_notes="Run from fountain to north gate",
        )
        # Supported technologies: Custom TSR + DLSS-SR + Reflex
        with get_connection(db_path) as conn:
            dlss_sr_id = int(
                conn.execute("SELECT id FROM pipeline_technology WHERE name = 'DLSS-SR';").fetchone()["id"]
            )
            reflex_id = int(
                conn.execute("SELECT id FROM pipeline_technology WHERE name = 'Reflex';").fetchone()["id"]
            )
        services.set_app_tech_compatibility(
            app_id,
            [tech_id, dlss_sr_id, reflex_id],
            configured=True,
        )
        # Ordered tracked settings (non-alphabetical choice order must round-trip verbatim!)
        s1_id = services.save_application_setting_def(
            {
                "application_id": app_id,
                "setting_key": "volumetric_clouds",
                "display_label": "Volumetric Clouds",
                "value_type": "choice",
                "allowed_values": ["Off", "Medium", "High", "Very High", "Photo Mode (Slow)"],
            }
        )
        s2_id = services.save_application_setting_def(
            {
                "application_id": app_id,
                "setting_key": "ray_tracing",
                "display_label": "Ray Tracing",
                "value_type": "boolean",
            }
        )
        s3_id = services.save_application_setting_def(
            {
                "application_id": app_id,
                "setting_key": "fov",
                "display_label": "FOV",
                "value_type": "number",
            }
        )
        preset_id = services.save_application_preset(
            {
                "application_id": app_id,
                "name": "Ultra Benchmark",
                "settings_json": {
                    "volumetric_clouds": "Very High",
                    "ray_tracing": True,
                    "fov": 95,
                },
            }
        )
    return {
        "tech_id": tech_id,
        "cfg_id": cfg_id,
        "app_id": app_id,
        "ver_id": ver_id,
        "sc_id": sc_id,
        "s1_id": s1_id,
        "s2_id": s2_id,
        "s3_id": s3_id,
        "preset_id": preset_id,
    }


class TestReferenceCatalogSync(unittest.TestCase):
    def test_round_trip_export_and_sync_into_fresh_db(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_cat_rt_") as td:
            root = Path(td)
            src_db = root / "src.db"
            dst_db = root / "dst.db"
            cat_dir = root / "catalog"

            _seed_rich_reference_db(src_db)

            with get_connection(src_db) as conn:
                exp = export_all_to_catalog(conn, catalog_dir=cat_dir)

            self.assertGreaterEqual(exp["technologies_count"], 22)
            self.assertEqual(exp["pipeline_configs_count"], 1)
            self.assertEqual(exp["apps_count"], 1)

            app_json_path = cat_dir / "apps" / "test_game_alpha.json"
            self.assertTrue(app_json_path.is_file())
            app_doc = json.loads(app_json_path.read_text(encoding="utf-8"))
            self.assertEqual(app_doc["schema_version"], 1)
            self.assertNotIn("id", app_doc)
            self.assertEqual(app_doc["slug"], "test_game_alpha")
            self.assertEqual(app_doc["supported_technologies"], ["custom_tsr", "dlss_sr", "reflex"])
            self.assertEqual(
                app_doc["settings"][0]["allowed_values"],
                ["Off", "Medium", "High", "Very High", "Photo Mode (Slow)"],
            )

            # Sync into a completely fresh, empty Back Porch DB
            init_db(dst_db)
            with get_connection(dst_db) as conn:
                sync_res = sync_catalog(conn, catalog_dir=cat_dir, force=False)

            self.assertFalse(sync_res["skipped"])
            self.assertGreater(sync_res["added"], 0)

            with get_connection(dst_db) as conn:
                app = dict(
                    conn.execute("SELECT * FROM application WHERE slug = 'test_game_alpha';").fetchone()
                )
                self.assertEqual(app["title"], "Test Game Alpha")
                self.assertEqual(app["executable_name"], "TestGameAlpha.exe")
                self.assertEqual(int(app["tech_compat_configured"]), 1)
                self.assertEqual(app["origin"], "catalog")
                aid = int(app["id"])

                vers = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT version_label, release_notes FROM application_version WHERE application_id = ?;",
                        (aid,),
                    ).fetchall()
                ]
                self.assertEqual(
                    vers,
                    [{"version_label": "1.4.2", "release_notes": "Patch 1.4.2 balance pass"}],
                )

                scenes = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT slug, name, load_profile, route_notes FROM application_scene WHERE application_id = ?;",
                        (aid,),
                    ).fetchall()
                ]
                self.assertEqual(
                    scenes,
                    [
                        {
                            "slug": "city_center_benchmark",
                            "name": "City Center Benchmark",
                            "load_profile": "CPU-Heavy",
                            "route_notes": "Run from fountain to north gate",
                        }
                    ],
                )

                compat_slugs = [
                    str(r["slug"])
                    for r in conn.execute(
                        """
                        SELECT t.slug
                        FROM lnk_app_supported_tech l
                        JOIN pipeline_technology t ON t.id = l.technology_id
                        WHERE l.application_id = ?
                        ORDER BY t.slug ASC;
                        """,
                        (aid,),
                    ).fetchall()
                ]
                self.assertEqual(compat_slugs, ["custom_tsr", "dlss_sr", "reflex"])

                sdefs = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT setting_key, display_label, value_type, allowed_values_json, sort_order
                        FROM application_setting_def
                        WHERE application_id = ?
                        ORDER BY sort_order ASC;
                        """,
                        (aid,),
                    ).fetchall()
                ]
                self.assertEqual([d["setting_key"] for d in sdefs], ["volumetric_clouds", "ray_tracing", "fov"])
                self.assertEqual(
                    json.loads(sdefs[0]["allowed_values_json"]),
                    ["Off", "Medium", "High", "Very High", "Photo Mode (Slow)"],
                )
                self.assertEqual(sdefs[1]["value_type"], "boolean")
                self.assertEqual(sdefs[2]["value_type"], "number")

                presets = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT slug, name, settings_json FROM application_presets WHERE application_id = ?;",
                        (aid,),
                    ).fetchall()
                ]
                self.assertEqual(len(presets), 1)
                self.assertEqual(presets[0]["slug"], "ultra_benchmark")
                self.assertEqual(
                    json.loads(presets[0]["settings_json"]),
                    {"fov": 95, "ray_tracing": True, "volumetric_clouds": "Very High"},
                )

                cfgs = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT cfg.*, t.slug AS tech_slug
                        FROM pipeline_tech_config cfg
                        JOIN pipeline_technology t ON t.id = cfg.technology_id;
                        """
                    ).fetchall()
                ]
                self.assertEqual(len(cfgs), 1)
                self.assertEqual(cfgs[0]["tech_slug"], "custom_tsr")
                self.assertEqual(cfgs[0]["scaling_mode"], "Quality")
                self.assertEqual(float(cfgs[0]["render_scale_pct"]), 67.0)

    def test_idempotency_hash_skip_and_preserved_ids(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_cat_idem_") as td:
            root = Path(td)
            src_db = root / "src.db"
            dst_db = root / "dst.db"
            cat_dir = root / "catalog"

            _seed_rich_reference_db(src_db)
            with get_connection(src_db) as conn:
                export_all_to_catalog(conn, catalog_dir=cat_dir)

            init_db(dst_db)
            r1 = sync_catalog_db(dst_db, catalog_dir=cat_dir, force=False)
            self.assertFalse(r1["skipped"])

            # Hash-gated startup call skips immediately when catalog is unchanged
            r2 = sync_catalog_db(dst_db, catalog_dir=cat_dir, force=False)
            self.assertTrue(r2["skipped"])
            self.assertEqual(r2["reason"], "hash_unchanged")
            self.assertEqual(r2["added"], 0)
            self.assertEqual(r2["updated"], 0)

            def _snapshot_ids(path: Path) -> dict[str, list[tuple[Any, ...]]]:
                with get_connection(path) as c:
                    return {
                        "apps": [tuple(r) for r in c.execute("SELECT id, slug FROM application ORDER BY id;").fetchall()],
                        "vers": [tuple(r) for r in c.execute("SELECT id, version_label FROM application_version ORDER BY id;").fetchall()],
                        "scenes": [tuple(r) for r in c.execute("SELECT id, slug FROM application_scene ORDER BY id;").fetchall()],
                        "sdefs": [tuple(r) for r in c.execute("SELECT id, setting_key FROM application_setting_def ORDER BY id;").fetchall()],
                        "presets": [tuple(r) for r in c.execute("SELECT id, slug FROM application_presets ORDER BY id;").fetchall()],
                        "techs": [tuple(r) for r in c.execute("SELECT id, slug FROM pipeline_technology ORDER BY id;").fetchall()],
                        "cfgs": [tuple(r) for r in c.execute("SELECT id, slug FROM pipeline_tech_config ORDER BY id;").fetchall()],
                    }

            ids_before = _snapshot_ids(dst_db)

            # Forced re-sync twice -> 0 added, 0 updated, exact same integer PKs, zero duplicates
            r3 = sync_catalog_db(dst_db, catalog_dir=cat_dir, force=True)
            r4 = sync_catalog_db(dst_db, catalog_dir=cat_dir, force=True)
            for res in (r3, r4):
                self.assertFalse(res["skipped"])
                self.assertEqual(res["added"], 0)
                self.assertEqual(res["updated"], 0)
                self.assertGreater(res["unchanged"], 0)

            self.assertEqual(_snapshot_ids(dst_db), ids_before)

            st = get_catalog_status(db_path=dst_db, catalog_dir=cat_dir)
            self.assertTrue(st["in_sync"])
            self.assertEqual(st["current_hash"], compute_catalog_hash(cat_dir))

    def test_local_wip_preservation_and_fk_safety_on_update(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_cat_fk_") as td:
            root = Path(td)
            src_db = root / "src.db"
            dst_db = root / "dst.db"
            cat_dir = root / "catalog"

            _seed_rich_reference_db(src_db)
            with get_connection(src_db) as conn:
                export_all_to_catalog(conn, catalog_dir=cat_dir)

            init_db(dst_db)
            sync_catalog_db(dst_db, catalog_dir=cat_dir, force=False)

            # Add local-only WIP items AND real projects / test cases / runs referencing catalog entities
            with get_connection(dst_db) as conn:
                app_id = int(conn.execute("SELECT id FROM application WHERE slug = 'test_game_alpha';").fetchone()["id"])
                ver_id = int(
                    conn.execute("SELECT id FROM application_version WHERE application_id = ?;", (app_id,)).fetchone()["id"]
                )
                sc_id = int(
                    conn.execute("SELECT id FROM application_scene WHERE application_id = ?;", (app_id,)).fetchone()["id"]
                )
                pr_id = int(
                    conn.execute("SELECT id FROM application_presets WHERE application_id = ?;", (app_id,)).fetchone()["id"]
                )
                cfg_id = int(conn.execute("SELECT id FROM pipeline_tech_config LIMIT 1;").fetchone()["id"])

                # Local-only app + local-only scene on the catalog app
                conn.execute(
                    "INSERT INTO application (slug, title, executable_name, origin) VALUES ('local_wip_game', 'Local WIP Game', 'wip.exe', 'local');"
                )
                conn.execute(
                    "INSERT INTO application_scene (application_id, slug, name, origin) VALUES (?, 'local_secret_route', 'Local Secret Route', 'local');",
                    (app_id,),
                )

                # Create local hardware, project, test case, pipeline link, and test run
                now = "2026-12-25T18:00:00+00:00"
                pid = int(
                    conn.execute(
                        "INSERT INTO project (name, ts_created, ts_last_modified) VALUES ('FK Safety Study', ?, ?);",
                        (now, now),
                    ).lastrowid
                )
                os_id = int(conn.execute("INSERT INTO operating_system (type, version) VALUES ('Windows', '11');").lastrowid)
                sys_id = int(conn.execute("INSERT INTO system_profile (cpu, gpu) VALUES ('9800X3D', 'RTX 5090');").lastrowid)
                disp_id = int(
                    conn.execute(
                        "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                        "VALUES ('OLED', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');"
                    ).lastrowid
                )
                tc_id = int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            project_id, application_id, application_version_id, application_preset_id, scene_id,
                            operating_system_id, system_profile_id, display_id,
                            tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 240, 'OFF', 1, 'COMPLETED');
                        """,
                        (pid, app_id, ver_id, pr_id, sc_id, os_id, sys_id, disp_id),
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order) VALUES (?, ?, 1);",
                    (tc_id, cfg_id),
                )
                run_id = int(
                    conn.execute(
                        "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Run 1', ?);",
                        (tc_id, now),
                    ).lastrowid
                )

            # Mutate the catalog JSON (update scene notes + add a new choice value to a setting)
            app_json = cat_dir / "apps" / "test_game_alpha.json"
            doc = json.loads(app_json.read_text(encoding="utf-8"))
            doc["scenes"][0]["route_notes"] = "Updated benchmark route notes v2"
            doc["settings"][0]["allowed_values"].append("Extreme")
            app_json.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

            # Hash changed -> startup sync (force=False) MUST pick up the updates automatically
            upd_res = sync_catalog_db(dst_db, catalog_dir=cat_dir, force=False)
            self.assertFalse(upd_res["skipped"])
            self.assertGreaterEqual(upd_res["updated"], 2)

            with get_connection(dst_db) as conn:
                # 1. FK integrity check passes with zero violations
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

                # 2. Existing test case & run still point to the exact same IDs
                tc = dict(conn.execute("SELECT * FROM test_case WHERE id = ?;", (tc_id,)).fetchone())
                self.assertEqual(int(tc["application_id"]), app_id)
                self.assertEqual(int(tc["application_version_id"]), ver_id)
                self.assertEqual(int(tc["application_preset_id"]), pr_id)
                self.assertEqual(int(tc["scene_id"]), sc_id)
                self.assertIsNotNone(conn.execute("SELECT id FROM test_run WHERE id = ?;", (run_id,)).fetchone())
                self.assertEqual(
                    int(conn.execute("SELECT tech_config_id FROM lnk_case_tech_config WHERE test_case_id = ?;", (tc_id,)).fetchone()["tech_config_id"]),
                    cfg_id,
                )

                # 3. Updated fields took effect in-place
                sc_row = dict(conn.execute("SELECT route_notes FROM application_scene WHERE id = ?;", (sc_id,)).fetchone())
                self.assertEqual(sc_row["route_notes"], "Updated benchmark route notes v2")
                sd_row = dict(
                    conn.execute(
                        "SELECT allowed_values_json FROM application_setting_def WHERE application_id = ? AND setting_key = 'volumetric_clouds';",
                        (app_id,),
                    ).fetchone()
                )
                self.assertIn("Extreme", json.loads(sd_row["allowed_values_json"]))

                # 4. Local-only WIP app and local-only scene survived completely untouched
                local_app = conn.execute("SELECT title, origin FROM application WHERE slug = 'local_wip_game';").fetchone()
                self.assertIsNotNone(local_app)
                self.assertEqual(local_app["origin"], "local")
                local_sc = conn.execute(
                    "SELECT name, origin FROM application_scene WHERE application_id = ? AND slug = 'local_secret_route';",
                    (app_id,),
                ).fetchone()
                self.assertIsNotNone(local_sc)
                self.assertEqual(local_sc["origin"], "local")

    def test_single_app_export_ensures_referenced_technologies_and_legacy_backfill(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_cat_single_") as td:
            root = Path(td)
            db_path = root / "legacy.db"
            cat_dir = root / "catalog"

            ids = _seed_rich_reference_db(db_path)

            # Simulate pre-migration rows with NULL slugs -> ensure_catalog_schema backfills cleanly
            with closing(sqlite3.connect(db_path)) as raw:
                raw.execute("UPDATE application SET slug = NULL;")
                raw.execute("UPDATE application_scene SET slug = NULL;")
                raw.execute("UPDATE application_presets SET slug = NULL;")
                raw.execute("UPDATE pipeline_technology SET slug = NULL;")
                raw.execute("UPDATE pipeline_tech_config SET slug = NULL;")
                raw.commit()

            with get_connection(db_path) as conn:
                self.assertTrue(ensure_catalog_schema(conn))
                app_slug = conn.execute("SELECT slug FROM application WHERE id = ?;", (ids["app_id"],)).fetchone()["slug"]
                self.assertEqual(app_slug, "test_game_alpha")

                # Single-app export writes app JSON and creates technologies.json with all referenced techs
                exp = export_app_to_catalog(conn, ids["app_id"], catalog_dir=cat_dir)
                self.assertEqual(exp["app_slug"], "test_game_alpha")
                self.assertIsNotNone(exp["technologies_file"])

            tech_doc = json.loads((cat_dir / "technologies.json").read_text(encoding="utf-8"))
            tech_slugs = [t["slug"] for t in tech_doc["technologies"]]
            self.assertEqual(tech_slugs, ["custom_tsr", "dlss_sr", "reflex"])

    def test_repo_catalog_files_are_valid_clean_and_sync_into_fresh_db(self) -> None:
        self.assertTrue((DEFAULT_CATALOG_DIR / "technologies.json").is_file())
        self.assertTrue((DEFAULT_CATALOG_DIR / "pipeline_configs.json").is_file())
        app_files = sorted((DEFAULT_CATALOG_DIR / "apps").glob("*.json"))
        self.assertGreaterEqual(len(app_files), 3)

        # Verify zero integer primary keys or local timestamps leaked into catalog JSON
        for jf in sorted(DEFAULT_CATALOG_DIR.rglob("*.json")):
            raw_text = jf.read_text(encoding="utf-8")
            self.assertTrue(raw_text.endswith("\n"), f"{jf} missing trailing newline")
            doc = json.loads(raw_text)
            self.assertEqual(doc.get("schema_version"), 1, f"{jf} missing schema_version=1")
            self.assertNotIn("created_at", raw_text, f"{jf} leaked created_at")

        # Sync the real repository catalog/ into an isolated fresh DB
        with tempfile.TemporaryDirectory(prefix="bp_cat_repo_") as td:
            fresh_db = Path(td) / "fresh.db"
            init_db(fresh_db)
            res = sync_catalog_db(fresh_db, catalog_dir=DEFAULT_CATALOG_DIR, force=False)
            self.assertFalse(res["skipped"])
            self.assertGreater(res["added"], 0)

            with get_connection(fresh_db) as conn:
                slugs = {
                    str(r["slug"])
                    for r in conn.execute("SELECT slug FROM application;").fetchall()
                }
                self.assertTrue({"cyberpunk_2077", "star_citizen", "aperture_grille_btw"}.issubset(slugs))
                # Second call skips via hash match
                res2 = sync_catalog(conn, catalog_dir=DEFAULT_CATALOG_DIR, force=False)
                self.assertTrue(res2["skipped"])
                self.assertEqual(res2["reason"], "hash_unchanged")


if __name__ == "__main__":
    unittest.main()
