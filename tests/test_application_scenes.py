from __future__ import annotations

from pathlib import Path
import random
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from analysis.case_matrix import (
    case_condition_signature,
    generate_matrix_permutations,
)
from analysis.invariants import analyze_case_invariants
import db
import services
from ui.chart_renderers import ChartConfig, build_grouped_subtitle_pills, case_facets, case_label_lines
from ui.matrix_planner import build_matrix_planner_state, compute_matrix_plan


def _seed_base_env(db_path: Path) -> dict[str, int]:
    """Initialize a fresh v2 DB with one project, one app, one display, and one DLSS-SR Quality Preset M config."""
    db.init_db(db_path)
    services.invalidate_summary_cache()
    now = "2026-12-23 12:00:00"
    with db.get_connection(db_path) as conn:
        pid = int(
            conn.execute(
                """
                INSERT INTO project (name, target_runs_per_case, ts_created, ts_last_modified)
                VALUES ('Scene Test Project', 2, ?, ?);
                """,
                (now, now),
            ).lastrowid
        )
        app_id = int(
            conn.execute(
                "INSERT INTO application (title, executable_name) VALUES ('Star Citizen', 'StarCitizen.exe');"
            ).lastrowid
        )
        other_app_id = int(
            conn.execute(
                "INSERT INTO application (title, executable_name) VALUES ('S.T.A.L.K.E.R. 2', 'Stalker2.exe');"
            ).lastrowid
        )
        disp_id = int(
            conn.execute(
                """
                INSERT INTO display (
                    model, display_panel_type, max_refresh_rate,
                    max_resolution_w, max_resolution_h, vrr_type
                ) VALUES ('LG OLED', 'OLED', 240, 3840, 2160, 'G-sync-compatible/Freesync');
                """
            ).lastrowid
        )
        dlss_row = conn.execute(
            "SELECT id FROM pipeline_technology WHERE name = 'DLSS-SR';"
        ).fetchone()
        dlss_tid = int(dlss_row["id"])
        dlss_cfg_id = int(
            conn.execute(
                """
                INSERT INTO pipeline_tech_config (
                    technology_id, mode, scaling_mode, render_scale_pct, model_preset, model_variant
                ) VALUES (?, 'ON', 'Quality', 67.0, 'Preset M', 'Transformer');
                """,
                (dlss_tid,),
            ).lastrowid
        )
    return {
        "project_id": pid,
        "app_id": app_id,
        "other_app_id": other_app_id,
        "display_id": disp_id,
        "dlss_cfg_id": dlss_cfg_id,
    }


def _count_scene_transitions(scene_seq: list[int | None]) -> int:
    if len(scene_seq) <= 1:
        return 0
    return sum(1 for a, b in zip(scene_seq, scene_seq[1:]) if a != b)


class TestApplicationSceneMigrationAndCrud(unittest.TestCase):
    def test_migration_is_idempotent_and_preserves_legacy_cases(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_scene_mig_") as td:
            db_path = Path(td) / "legacy.db"
            ids = _seed_base_env(db_path)

            # Simulate an existing DB without application_scene / test_case.scene_id / project.block_queue_by_scene
            # by inserting a legacy test case with scene_id=NULL and running migrate_db repeatedly.
            with db.get_connection(db_path) as conn:
                tc_id = int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            project_id, application_id, display_id,
                            tested_refresh_rate_hz, tested_v_sync_condition,
                            tested_vrr_condition, tech_stack_key, status
                        ) VALUES (?, ?, ?, 240, 'OFF', 1, '', 'PLANNED');
                        """,
                        (ids["project_id"], ids["app_id"], ids["display_id"]),
                    ).lastrowid
                )

            # Calling migrate_db multiple times must be strictly idempotent
            db.migrate_db(db_path)
            db.migrate_db(db_path)

            with db.get_connection(db_path) as conn:
                tables = {
                    r["name"]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';")
                }
                self.assertIn("application_scene", tables)
                tc_cols = {r["name"] for r in conn.execute("PRAGMA table_info(test_case);")}
                self.assertIn("scene_id", tc_cols)
                row = conn.execute("SELECT id, scene_id FROM test_case WHERE id = ?;", (tc_id,)).fetchone()
                self.assertIsNotNone(row)
                self.assertIsNone(row["scene_id"])

    def test_scene_crud_and_delete_detaches_without_losing_cases_or_runs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_scene_crud_") as td:
            db_path = Path(td) / "scenes.db"
            ids = _seed_base_env(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                sc_lor = services.create_application_scene(
                    ids["app_id"],
                    "Lorville",
                    load_profile="CPU-Heavy",
                    route_notes="Teasa Spaceport tram loop -> Central Business District",
                )
                sc_ds = services.create_application_scene(
                    ids["app_id"],
                    "Deep Space",
                    load_profile="GPU-Heavy",
                    route_notes="Orbit above Hurston, static quantum camera",
                )

                # Duplicate name within same application fails UNIQUE(application_id, name)
                with self.assertRaises(sqlite3.IntegrityError):
                    services.create_application_scene(ids["app_id"], "Lorville")

                scenes = services.list_application_scenes(ids["app_id"])
                self.assertEqual([s["name"] for s in scenes], ["Deep Space", "Lorville"])

                services.update_application_scene(
                    sc_lor,
                    name="Lorville CBD",
                    load_profile="CPU-Heavy",
                    route_notes="Updated walk route",
                )
                updated_map = {s["id"]: s for s in services.list_application_scenes(ids["app_id"])}
                self.assertEqual(updated_map[sc_lor]["name"], "Lorville CBD")
                self.assertEqual(updated_map[sc_lor]["route_notes"], "Updated walk route")

                # Attach scene to a test case + add a test run
                tc_id = services.save_test_case(
                    {
                        "project_id": ids["project_id"],
                        "application_id": ids["app_id"],
                        "scene_id": sc_lor,
                        "display_id": ids["display_id"],
                        "tested_refresh_rate_hz": 240,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "tech_config_ids": [ids["dlss_cfg_id"]],
                    }
                )

                # Reject assigning a scene belonging to another application
                other_sc = services.create_application_scene(ids["other_app_id"], "Rostok", load_profile="CPU-Heavy")
                with self.assertRaises(ValueError):
                    services.save_test_case(
                        {
                            "project_id": ids["project_id"],
                            "application_id": ids["app_id"],
                            "scene_id": other_sc,
                            "display_id": ids["display_id"],
                            "tested_refresh_rate_hz": 240,
                            "tested_v_sync_condition": "OFF",
                            "tested_vrr_condition": True,
                            "tech_config_ids": [],
                        }
                    )

                with db.get_connection(db_path) as conn:
                    run_id = int(
                        conn.execute(
                            "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Run 1', '2026-12-23 12:10:00');",
                            (tc_id,),
                        ).lastrowid
                    )

                # Hot-path list_test_cases_with_stats & get_test_case_brief expose scene metadata
                cases, _ = services.list_test_cases_with_stats(ids["project_id"])
                self.assertEqual(len(cases), 1)
                self.assertEqual(cases[0]["scene_id"], sc_lor)
                self.assertEqual(cases[0]["scene_name"], "Lorville CBD")
                self.assertEqual(cases[0]["scene_load_profile"], "CPU-Heavy")
                self.assertEqual(cases[0]["scene_route_notes"], "Updated walk route")

                brief = services.get_test_case_brief(tc_id)
                self.assertIsNotNone(brief)
                self.assertEqual(brief["scene_name"], "Lorville CBD")

                # Deleting scene detaches test_case.scene_id -> NULL while keeping case & run intact
                res = services.delete_application_scene(sc_lor)
                self.assertEqual(res["deleted_id"], sc_lor)
                self.assertEqual(res["detached_case_count"], 1)

                cases_after, _ = services.list_test_cases_with_stats(ids["project_id"])
                self.assertEqual(len(cases_after), 1)
                self.assertEqual(cases_after[0]["id"], tc_id)
                self.assertIsNone(cases_after[0]["scene_id"])
                self.assertIsNone(cases_after[0]["scene_name"])
                self.assertEqual(cases_after[0]["run_count"], 1)

                with db.get_connection(db_path) as conn:
                    r_check = conn.execute("SELECT id FROM test_run WHERE id = ?;", (run_id,)).fetchone()
                    self.assertIsNotNone(r_check)
                self.assertIsNotNone(sc_ds)


class TestSceneDeduplicationAndMatrix(unittest.TestCase):
    def test_identical_tech_stack_across_two_scenes_coexists_and_deduplicates_on_rerun(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_scene_dedup_") as td:
            db_path = Path(td) / "dedup.db"
            ids = _seed_base_env(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                sc_lor = services.create_application_scene(ids["app_id"], "Lorville", load_profile="CPU-Heavy")
                sc_ds = services.create_application_scene(ids["app_id"], "Deep Space", load_profile="GPU-Heavy")

                rd = services.get_reference_data()
                m_state = build_matrix_planner_state(rd, project_id=ids["project_id"])
                m_state["modes"]["application_id"] = "const"
                m_state["const_vals"]["application_id"] = ids["app_id"]
                m_state["modes"]["scene_id"] = "var"
                m_state["var_vals"]["scene_id"] = [sc_lor, sc_ds]
                m_state["pinned_tech_ids"] = [ids["dlss_cfg_id"]]
                m_state["vary_axes"][0]["include_none"] = True
                m_state["vary_axes"][0]["config_ids"] = []

                plan1 = compute_matrix_plan(m_state)
                self.assertEqual(len(plan1["rows"]), 2)
                self.assertEqual(len(plan1["new_rows"]), 2)
                self.assertEqual(len(plan1["exist_rows"]), 0)
                self.assertIn("scene_id", plan1["active_var_keys"])

                # Distinct signatures for Lorville vs Deep Space
                sigs = [case_condition_signature(r) for r in plan1["rows"]]
                self.assertEqual(len(set(sigs)), 2)

                res1 = services.create_planned_cases_batch(ids["project_id"], plan1["selected_rows"])
                self.assertEqual(res1["created_count"], 2)
                self.assertEqual(res1["skipped_existing"], 0)

                # Re-running the identical matrix recognizes BOTH as existing duplicates
                rd2 = services.get_reference_data()
                m_state2 = build_matrix_planner_state(rd2, project_id=ids["project_id"])
                m_state2["modes"]["application_id"] = "const"
                m_state2["const_vals"]["application_id"] = ids["app_id"]
                m_state2["modes"]["scene_id"] = "var"
                m_state2["var_vals"]["scene_id"] = [sc_lor, sc_ds]
                m_state2["pinned_tech_ids"] = [ids["dlss_cfg_id"]]
                m_state2["vary_axes"][0]["include_none"] = True
                m_state2["vary_axes"][0]["config_ids"] = []

                plan2 = compute_matrix_plan(m_state2)
                self.assertEqual(len(plan2["rows"]), 2)
                self.assertEqual(len(plan2["new_rows"]), 0)
                self.assertEqual(len(plan2["exist_rows"]), 2)
                self.assertTrue(all(r["exists"] for r in plan2["rows"]))

                # Batch re-insert also skips both cleanly
                res2 = services.create_planned_cases_batch(ids["project_id"], plan1["selected_rows"])
                self.assertEqual(res2["created_count"], 0)
                self.assertEqual(res2["skipped_existing"], 2)

                # Direct save_test_case rejects exact duplicate within same scene
                with self.assertRaises(ValueError):
                    services.save_test_case(plan1["selected_rows"][0] | {"project_id": ids["project_id"]})

    def test_generate_matrix_permutations_filters_scenes_to_owning_app(self) -> None:
        rows = generate_matrix_permutations(
            constants={
                "application_id": 1,
                "display_id": 10,
                "tested_refresh_rate_hz": 240.0,
                "tested_v_sync_condition": "OFF",
                "tested_vrr_condition": True,
                "tech_config_ids": (),
            },
            variables={"scene_id": [101, 202]},
            presets_by_app={1: []},
            scenes_by_app={1: [101], 2: [202]},
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["scene_id"], 101)


class TestSceneInvariantCollapsing(unittest.TestCase):
    def _make_case(self, cid: int, scene_name: str | None) -> dict[str, object]:
        return {
            "id": cid,
            "tested_app": "Star Citizen (Ultra)",
            "display_model": "LG OLED",
            "tested_resolution_w": 3840,
            "tested_resolution_h": 2160,
            "tested_refresh_rate_hz": 240,
            "tested_vrr_condition": 1,
            "tested_v_sync_condition": "OFF",
            "tested_framerate_cap": None,
            "input_stimulus": "CLICK",
            "scene_id": cid if scene_name else None,
            "scene_name": scene_name,
            "tech_stack": [
                {
                    "technology_name": "DLSS-SR",
                    "vendor": "NVIDIA",
                    "stage_category": "reconstruction",
                    "upscales_frames": 1,
                    "scaling_mode": "Quality",
                    "render_scale_pct": 67.0,
                    "model_preset": "Preset M",
                    "mode": "ON",
                }
            ],
        }

    def test_all_same_scene_collapses_into_invariant_and_subtitle(self) -> None:
        cases = [self._make_case(1, "Lorville"), self._make_case(2, "Lorville")]
        inv = analyze_case_invariants(cases)
        self.assertEqual(inv["common_scene"], "Lorville")
        self.assertFalse(inv["scene_varies"])
        self.assertIn("scene_name", inv["project_common_set"])
        self.assertIn("Scene: Lorville", inv["project_labels"])
        self.assertIn("Scene: Lorville", inv["group_header"]["header_bits"])

        # Chart Studio subtitle includes collapsed Scene, bar label omits it
        common_set, pills = build_grouped_subtitle_pills(cases, {}, ChartConfig())
        pill_texts = [p if isinstance(p, str) else str(p[0]) for p in pills]
        self.assertTrue(any("Scene: Lorville" in t for t in pill_texts), pill_texts)
        lines = case_label_lines(cases[0], common_set, invariants=inv)
        self.assertFalse(any("Lorville" in ln for ln in lines), lines)

    def test_mixed_scenes_emit_per_case_labels_without_collapsing(self) -> None:
        cases = [self._make_case(1, "Lorville"), self._make_case(2, "Deep Space")]
        inv = analyze_case_invariants(cases)
        self.assertIsNone(inv["common_scene"])
        self.assertTrue(inv["scene_varies"])
        self.assertNotIn("scene_name", inv["project_common_set"])
        self.assertFalse(any("Scene:" in b for b in inv["group_header"]["header_bits"]))

        common_set, pills = build_grouped_subtitle_pills(cases, {}, ChartConfig())
        pill_texts = [p if isinstance(p, str) else str(p[0]) for p in pills]
        self.assertFalse(any("Scene:" in t for t in pill_texts), pill_texts)
        self.assertIn("Lorville", case_label_lines(cases[0], common_set, invariants=inv))
        self.assertIn("Deep Space", case_label_lines(cases[1], common_set, invariants=inv))

        # Mixing named scene with None: named case emits scene, null case never emits "None"
        mixed_null = [self._make_case(1, "Lorville"), self._make_case(2, None)]
        inv_mn = analyze_case_invariants(mixed_null)
        self.assertIsNone(inv_mn["common_scene"])
        self.assertTrue(inv_mn["scene_varies"])
        lines_named = case_label_lines(mixed_null[0], inv_mn["common_set"], invariants=inv_mn)
        lines_null = case_label_lines(mixed_null[1], inv_mn["common_set"], invariants=inv_mn)
        self.assertIn("Lorville", lines_named)
        self.assertFalse(any("None" in ln for ln in lines_null), lines_null)

    def test_all_null_scenes_emit_nothing_and_never_leak_none(self) -> None:
        cases = [self._make_case(1, None), self._make_case(2, None)]
        inv = analyze_case_invariants(cases)
        self.assertIsNone(inv["common_scene"])
        self.assertFalse(inv["scene_varies"])
        self.assertNotIn("scene_name", inv["project_common_set"])
        self.assertFalse(any("Scene" in b or "None" in b for b in inv["group_header"]["header_bits"]))
        self.assertFalse(any("Scene" in lbl for lbl in inv["project_labels"]))
        self.assertNotIn("scene", case_facets(cases[0]))

        common_set, pills = build_grouped_subtitle_pills(cases, {}, ChartConfig())
        pill_texts = [p if isinstance(p, str) else str(p[0]) for p in pills]
        self.assertFalse(any("Scene" in t or "None" in t for t in pill_texts), pill_texts)
        lines = case_label_lines(cases[0], common_set, invariants=inv)
        self.assertFalse(any("None" in ln for ln in lines), lines)


class TestSceneBlockedRunQueue(unittest.TestCase):
    def _seed_two_scene_cases(self, db_path: Path) -> dict[str, object]:
        ids = _seed_base_env(db_path)
        with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
            sc_lor = services.create_application_scene(ids["app_id"], "Lorville", load_profile="CPU-Heavy")
            sc_ds = services.create_application_scene(ids["app_id"], "Deep Space", load_profile="GPU-Heavy")

            case_scene: dict[int, int] = {}
            for sc_id in (sc_lor, sc_ds):
                for cap in (60, 120):
                    cid = services.save_test_case(
                        {
                            "project_id": ids["project_id"],
                            "application_id": ids["app_id"],
                            "scene_id": sc_id,
                            "display_id": ids["display_id"],
                            "tested_refresh_rate_hz": 240,
                            "tested_v_sync_condition": "OFF",
                            "tested_vrr_condition": True,
                            "tested_framerate_cap": cap,
                            "tested_framerate_cap_provider": "DRIVER",
                            "tech_config_ids": [],
                        }
                    )
                    case_scene[cid] = sc_id
        return {
            "project_id": ids["project_id"],
            "sc_lor": sc_lor,
            "sc_ds": sc_ds,
            "case_scene": case_scene,
        }

    def _insert_dummy_run(self, db_path: Path, case_id: int, title: str) -> int:
        with db.get_connection(db_path) as conn:
            return int(
                conn.execute(
                    "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, ?, '2026-12-23 12:30:00');",
                    (int(case_id), title),
                ).lastrowid
            )

    def test_block_by_scene_keeps_runs_contiguous_across_two_blocks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_scene_queue_on_") as td:
            db_path = Path(td) / "queue_blocked.db"
            ctx = self._seed_two_scene_cases(db_path)
            pid = int(ctx["project_id"])  # type: ignore[arg-type]
            case_scene: dict[int, int] = ctx["case_scene"]  # type: ignore[assignment]

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                rng = random.Random(2026)
                q1 = services.get_or_init_project_queue(pid, block_by_scene=True, rng=rng)
                self.assertEqual(q1["block_index"], 1)
                self.assertEqual(q1["total_count"], 4)
                self.assertTrue(q1["block_queue_by_scene"])
                self.assertTrue(q1["has_multiple_scenes"])
                self.assertEqual(q1["distinct_scene_count"], 2)

                b1_cases = [int(it["test_case_id"]) for it in q1["items"]]
                b1_scenes = [case_scene[cid] for cid in b1_cases]
                # 2 scenes contiguous -> strictly 1 transition (e.g. [A, A, B, B] or [B, B, A, A])
                self.assertEqual(_count_scene_transitions(b1_scenes), 1, b1_scenes)

                scheduled_all: list[int] = list(b1_cases)
                for idx, cid in enumerate(b1_cases):
                    rid = self._insert_dummy_run(db_path, cid, f"B1_{idx}")
                    self.assertTrue(
                        services.complete_queue_step_for_run(pid, cid, rid, block_by_scene=True, rng=rng)
                    )

                # Block 2 auto-generated with contiguous scenes and boundary anti-repeat
                q2 = services.get_or_init_project_queue(pid, block_by_scene=True, rng=rng)
                self.assertEqual(q2["block_index"], 2)
                self.assertEqual(q2["total_count"], 4)
                b2_cases = [int(it["test_case_id"]) for it in q2["items"]]
                b2_scenes = [case_scene[cid] for cid in b2_cases]
                self.assertEqual(_count_scene_transitions(b2_scenes), 1, b2_scenes)
                self.assertNotEqual(b2_cases[0], b1_cases[-1])

                scheduled_all.extend(b2_cases)
                self.assertEqual(len(scheduled_all), 8)
                for cid in case_scene:
                    self.assertEqual(scheduled_all.count(cid), 2)

                # Reshuffle pending block keeps scenes contiguous across 10 seeds
                for seed in range(10):
                    q_sh = services.reshuffle_pending_block(pid, block_by_scene=True, rng=random.Random(seed))
                    sh_scenes = [case_scene[int(it["test_case_id"])] for it in q_sh["items"]]
                    self.assertEqual(_count_scene_transitions(sh_scenes), 1, sh_scenes)

    def test_block_by_scene_disabled_and_single_or_null_scene_preserve_existing_behavior(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_scene_queue_off_") as td:
            db_path = Path(td) / "queue_unblocked.db"
            ctx = self._seed_two_scene_cases(db_path)
            pid = int(ctx["project_id"])  # type: ignore[arg-type]
            case_scene: dict[int, int] = ctx["case_scene"]  # type: ignore[assignment]

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                services.update_project_protocol_settings(pid, block_queue_by_scene=False)
                rng = random.Random(7)
                q1 = services.get_or_init_project_queue(pid, block_by_scene=False, rng=rng)
                self.assertFalse(q1["block_queue_by_scene"])
                self.assertEqual(q1["total_count"], 4)

                # Verify unblocked reshuffles CAN interleave scenes (not constrained to 1 transition)
                saw_interleaved = False
                for seed in range(30):
                    q_sh = services.reshuffle_pending_block(pid, block_by_scene=False, rng=random.Random(seed))
                    sh_scenes = [case_scene[int(it["test_case_id"])] for it in q_sh["items"]]
                    if _count_scene_transitions(sh_scenes) > 1:
                        saw_interleaved = True
                        break
                self.assertTrue(saw_interleaved, "Expected unblocked randomization to allow cross-scene interleaving")

                # Complete 2 blocks -> 8 total scheduled steps
                b1_cases = [int(it["test_case_id"]) for it in q1["items"]]
                for idx, cid in enumerate(b1_cases):
                    rid = self._insert_dummy_run(db_path, cid, f"U1_{idx}")
                    services.complete_queue_step_for_run(pid, cid, rid, block_by_scene=False, rng=rng)
                q2 = services.get_or_init_project_queue(pid, block_by_scene=False, rng=rng)
                self.assertEqual(q2["block_index"], 2)
                self.assertEqual(q2["total_count"], 4)
                self.assertEqual(sorted(int(it["test_case_id"]) for it in q2["items"]), sorted(case_scene.keys()))

        # Single / NULL scene project preserves standard randomized queue cleanly
        with tempfile.TemporaryDirectory(prefix="llab_scene_queue_null_") as td2:
            db_path2 = Path(td2) / "queue_null.db"
            ids2 = _seed_base_env(db_path2)
            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path2)):
                cids_null = []
                for cap in (60, 120, 180):
                    cids_null.append(
                        services.save_test_case(
                            {
                                "project_id": ids2["project_id"],
                                "application_id": ids2["app_id"],
                                "scene_id": None,
                                "display_id": ids2["display_id"],
                                "tested_refresh_rate_hz": 240,
                                "tested_v_sync_condition": "OFF",
                                "tested_vrr_condition": True,
                                "tested_framerate_cap": cap,
                                "tech_config_ids": [],
                            }
                        )
                    )
                qn = services.get_or_init_project_queue(ids2["project_id"], rng=random.Random(13))
                self.assertFalse(qn["has_multiple_scenes"])
                self.assertEqual(qn["distinct_scene_count"], 0)
                self.assertEqual(sorted(int(it["test_case_id"]) for it in qn["items"]), sorted(cids_null))
                self.assertTrue(all(it["scene_id"] is None and it["scene_name"] is None for it in qn["items"]))
                self.assertTrue(all("None" not in it["case_label"] for it in qn["items"]))


if __name__ == "__main__":
    unittest.main()
