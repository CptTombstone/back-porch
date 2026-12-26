from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from analysis.protocol import (
    compute_step_transition,
    discover_varying_queue_factors,
    extract_case_factor_value,
    format_queue_step_label,
    generate_split_plot_order,
)
from capture.overlay_client import build_overlay_state_payload, build_setup_change_warning_banner
from capture.process_identity import CaptureProcessSnapshot, ProcessIdentity
import db
import db_merge
import services


def _make_case(
    cid: int,
    *,
    scene: str | None = "City",
    fg_mode: str | None = None,
    fg_mult: float | None = None,
    fg_preset: str | None = None,
    fg_variant: str | None = None,
    fg_ver: str | None = None,
    recon_tech: str | None = "DLSS-SR",
    recon_mode: str | None = "Quality",
    recon_preset: str | None = "J",
    reflex: bool = True,
    cap: int | None = None,
    vrr: int = 1,
    vsync: str = "OFF",
    driver: str | None = "572.16",
    app_ver: str | None = "2.21",
    display: str | None = "PG32UCDM",
    settings: dict | None = None,
) -> dict:
    stages: list[dict] = []
    if recon_tech:
        stages.append(
            {
                "technology_name": recon_tech,
                "stage_category": "reconstruction",
                "upscales_frames": 1,
                "generates_frames": 0,
                "reduces_latency": 0,
                "scaling_mode": recon_mode,
                "model_preset": recon_preset,
                "mode": "ON",
            }
        )
    if fg_mode:
        stages.append(
            {
                "technology_name": fg_mode,
                "stage_category": "frame_gen",
                "generates_frames": 1,
                "upscales_frames": 0,
                "reduces_latency": 0,
                "mode": "FIXED",
                "multiplier": fg_mult,
                "model_preset": fg_preset,
                "model_variant": fg_variant,
                "model_version": fg_ver,
            }
        )
    if reflex:
        stages.append(
            {
                "technology_name": "Reflex",
                "stage_category": "latency",
                "generates_frames": 0,
                "upscales_frames": 0,
                "reduces_latency": 1,
                "mode": "ON",
            }
        )
    return {
        "id": cid,
        "test_case_id": cid,
        "app_title": "Cyberpunk 2077",
        "scene_name": scene,
        "app_version_label": app_ver,
        "display_model": display,
        "gpu_driver_version": driver,
        "tested_vrr_condition": vrr,
        "tested_v_sync_condition": vsync,
        "tested_framerate_cap": cap,
        "effective_settings": dict(settings or {}),
        "tech_stack": stages,
    }


def _count_transitions(seq: list) -> int:
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


class TestSplitPlotPureEngine(unittest.TestCase):
    def test_discover_varying_queue_factors_only_returns_varying_dimensions(self) -> None:
        cases = [
            _make_case(1, scene="City", fg_mode=None, fg_preset=None, recon_preset="J", settings={"ray_tracing": "Ultra", "textures": "High"}),
            _make_case(2, scene="City", fg_mode="DLSS-FG", fg_mult=2, fg_preset="B", recon_preset="J", settings={"ray_tracing": "Ultra", "textures": "High"}),
            _make_case(3, scene="City", fg_mode="DLSS-FG", fg_mult=4, fg_preset="B", recon_preset="K", settings={"ray_tracing": "Overdrive", "textures": "High"}),
            _make_case(4, scene="Badlands", fg_mode="DLSS-FG", fg_mult=4, fg_preset="C", recon_preset="K", settings={"ray_tracing": "Overdrive", "textures": "High"}),
        ]
        opts = discover_varying_queue_factors(
            cases,
            setting_labels={"ray_tracing": "Ray Tracing", "textures": "Textures"},
        )
        by_key = {o.key: o for o in opts}

        # Varying factors MUST be present
        self.assertIn("scene", by_key)
        self.assertEqual(by_key["scene"].distinct_values, ("Badlands", "City"))
        self.assertIn("fg_preset", by_key)
        self.assertEqual(by_key["fg_preset"].distinct_values, ("None", "Preset B", "Preset C"))
        self.assertIn("fg_mode", by_key)
        self.assertIn("recon_preset", by_key)
        self.assertEqual(by_key["recon_preset"].distinct_values, ("Preset J", "Preset K"))
        self.assertIn("setting:ray_tracing", by_key)
        self.assertEqual(by_key["setting:ray_tracing"].label, "Ray Tracing")
        self.assertEqual(by_key["setting:ray_tracing"].distinct_values, ("Overdrive", "Ultra"))

        # Constant factors MUST be excluded
        self.assertNotIn("display", by_key)
        self.assertNotIn("driver_version", by_key)
        self.assertNotIn("app_version", by_key)
        self.assertNotIn("sync_mode", by_key)
        self.assertNotIn("frame_cap", by_key)
        self.assertNotIn("setting:textures", by_key)

    def test_within_block_single_and_nested_hierarchy_contiguity_and_randomization(self) -> None:
        cases = [
            _make_case(101, scene="City", fg_mode=None, fg_preset=None),
            _make_case(102, scene="City", fg_mode="DLSS-FG", fg_mult=2, fg_preset="B"),
            _make_case(103, scene="City", fg_mode="DLSS-FG", fg_mult=4, fg_preset="B"),
            _make_case(104, scene="City", fg_mode="DLSS-FG", fg_mult=2, fg_preset="C"),
            _make_case(105, scene="City", fg_mode="DLSS-FG", fg_mult=4, fg_preset="C"),
            _make_case(201, scene="Badlands", fg_mode=None, fg_preset=None),
            _make_case(202, scene="Badlands", fg_mode="DLSS-FG", fg_mult=2, fg_preset="B"),
            _make_case(203, scene="Badlands", fg_mode="DLSS-FG", fg_mult=4, fg_preset="B"),
            _make_case(204, scene="Badlands", fg_mode="DLSS-FG", fg_mult=2, fg_preset="C"),
            _make_case(205, scene="Badlands", fg_mode="DLSS-FG", fg_mult=4, fg_preset="C"),
        ]
        by_id = {c["id"]: c for c in cases}

        # 1. Single factor: fg_preset within_block across 3 blocks
        steps = generate_split_plot_order(
            cases,
            blocks=3,
            group_by_factors=["fg_preset"],
            group_scope="within_block",
            rng=42,
        )
        self.assertEqual(len(steps), 30)
        whole_plot_orders: set[tuple[str, ...]] = set()
        for b in (1, 2, 3):
            b_steps = [s for s in steps if s.block_index == b]
            self.assertEqual(len(b_steps), 10)
            presets = [extract_case_factor_value(by_id[s.test_case_id], "fg_preset") for s in b_steps]
            # Exactly 3 distinct groups -> exactly 2 transitions per block (strictly contiguous!)
            self.assertEqual(_count_transitions(presets), 2, presets)
            dedup = []
            for p in presets:
                if not dedup or dedup[-1] != p:
                    dedup.append(p)
            whole_plot_orders.add(tuple(dedup))

        # 2. Nested multi-factor: ["scene", "fg_preset"] outer -> inner
        seen_scene_orders: set[tuple[str, ...]] = set()
        seen_subplot_orders: set[tuple[int, ...]] = set()
        for seed in range(15):
            n_steps = generate_split_plot_order(
                cases,
                blocks=1,
                group_by_factors=["scene", "fg_preset"],
                group_scope="within_block",
                rng=seed,
            )
            scenes = [extract_case_factor_value(by_id[s.test_case_id], "scene") for s in n_steps]
            self.assertEqual(_count_transitions(scenes), 1, scenes)
            seen_scene_orders.add((scenes[0], scenes[-1]))

            # Inside each scene half (5 cases), fg_preset must also be strictly contiguous (2 transitions)
            for half in (n_steps[:5], n_steps[5:]):
                hp = [extract_case_factor_value(by_id[s.test_case_id], "fg_preset") for s in half]
                self.assertEqual(_count_transitions(hp), 2, hp)
            seen_subplot_orders.add(tuple(s.test_case_id for s in n_steps))

        self.assertEqual(len(seen_scene_orders), 2, "Outer whole-plot scene order should randomize across seeds")
        self.assertGreater(len(seen_subplot_orders), 5, "Sub-plot ordering should randomize across seeds")

        # 3. Backward-compat: block_by_scene=True with empty group_by_factors -> ["scene"]
        leg_steps = generate_split_plot_order(cases, blocks=1, group_by_factors=[], block_by_scene=True, rng=9)
        leg_scenes = [extract_case_factor_value(by_id[s.test_case_id], "scene") for s in leg_steps]
        self.assertEqual(_count_transitions(leg_scenes), 1)

    def test_across_blocks_completes_all_replicates_per_group_contiguously(self) -> None:
        cases = [
            _make_case(1, fg_mode="DLSS-FG", fg_mult=2, fg_preset="B"),
            _make_case(2, fg_mode="DLSS-FG", fg_mult=4, fg_preset="B"),
            _make_case(3, fg_mode="DLSS-FG", fg_mult=2, fg_preset="C"),
            _make_case(4, fg_mode="DLSS-FG", fg_mult=4, fg_preset="C"),
        ]
        by_id = {c["id"]: c for c in cases}

        steps = generate_split_plot_order(
            cases,
            blocks=3,
            group_by_factors=["fg_preset"],
            group_scope="across_blocks",
            rng=123,
        )
        self.assertEqual(len(steps), 12)
        presets = [extract_case_factor_value(by_id[s.test_case_id], "fg_preset") for s in steps]
        # Only 1 transition across the ENTIRE 12-run experiment (6 of one preset, then 6 of the other)
        self.assertEqual(_count_transitions(presets), 1, presets)
        self.assertEqual(len(set(presets[:6])), 1)
        self.assertEqual(len(set(presets[6:])), 1)

        # Within each 6-run whole-plot group, block indices progress 1,1 -> 2,2 -> 3,3
        for half in (steps[:6], steps[6:]):
            self.assertEqual([s.block_index for s in half], [1, 1, 2, 2, 3, 3])
            for b in (1, 2, 3):
                b_cids = {s.test_case_id for s in half if s.block_index == b}
                self.assertEqual(len(b_cids), 2)

        # Sub-plot ordering within block replicates randomizes across seeds
        sub_orders = set()
        for seed in range(20):
            s_run = generate_split_plot_order(
                cases, blocks=3, group_by_factors=["fg_preset"], group_scope="across_blocks", rng=seed
            )
            sub_orders.add(tuple(st.test_case_id for st in s_run[:6]))
        self.assertGreater(len(sub_orders), 1)

    def test_compute_step_transition_boundary_vs_same_group(self) -> None:
        c_b2 = _make_case(161, scene="City", fg_mode="DLSS-FG", fg_mult=2, fg_preset="B")
        c_b4 = _make_case(163, scene="City", fg_mode="DLSS-FG", fg_mult=4, fg_preset="B")
        c_c4 = _make_case(164, scene="City", fg_mode="DLSS-FG", fg_mult=4, fg_preset="C")
        c_bad_c4 = _make_case(165, scene="Badlands", fg_mode="DLSS-FG", fg_mult=4, fg_preset="C")

        same = compute_step_transition(c_b2, c_b4, ["fg_preset"])
        self.assertFalse(same.is_group_boundary)
        self.assertEqual(same.changes, ())
        self.assertEqual(same.label, "")

        diff = compute_step_transition(c_b4, c_c4, ["fg_preset"])
        self.assertTrue(diff.is_group_boundary)
        self.assertEqual(diff.changes, (("FG Preset", "Preset B", "Preset C"),))
        self.assertEqual(diff.label, "FG Preset: Preset B -> Preset C")

        multi = compute_step_transition(c_b4, c_bad_c4, ["scene", "fg_preset"])
        self.assertTrue(multi.is_group_boundary)
        self.assertEqual(len(multi.changes), 2)
        self.assertIn("Scene: City -> Badlands", multi.label)
        self.assertIn("FG Preset: Preset B -> Preset C", multi.label)

        # Overlay warning cue helper uses valid overlay-v1 warning schema
        banner = build_setup_change_warning_banner(diff.label)
        self.assertIsNotNone(banner)
        assert banner is not None
        self.assertIn("SETUP CHANGE", banner["text"])
        self.assertIn("Preset B", banner["text"])
        self.assertIn("Preset C", banner["text"])
        payload = build_overlay_state_payload(status="ARMED", visible=True, warning=banner)
        self.assertEqual(payload["warning"]["text"], banner["text"])

    def test_format_queue_step_label_disambiguates_colliding_presets(self) -> None:
        c_base = _make_case(160, scene="City", fg_mode=None, fg_preset=None)
        c_b = _make_case(163, scene="City", fg_mode="DLSS-FG", fg_mult=4, fg_preset="B")
        c_c = _make_case(164, scene="City", fg_mode="DLSS-FG", fg_mult=4, fg_preset="C")
        queue_cases = [c_base, c_b, c_c]

        lbl_base = format_queue_step_label(c_base, queue_cases, group_by_factors=["fg_preset"])
        lbl_b = format_queue_step_label(c_b, queue_cases, group_by_factors=["fg_preset"])
        lbl_c = format_queue_step_label(c_c, queue_cases, group_by_factors=["fg_preset"])

        self.assertIn("Preset B", lbl_b)
        self.assertIn("Preset C", lbl_c)
        self.assertNotEqual(lbl_b.replace("#163", ""), lbl_c.replace("#164", ""))
        self.assertNotIn("None", lbl_base)


class TestSplitPlotPersistenceAndGuardrails(unittest.TestCase):
    def _seed_preset_study(self, db_path: Path) -> dict:
        db.init_db(db_path)
        with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
            os_id = services.save_operating_system({"type": "Windows", "version": "11 24H2"})
            sys_id = services.save_system_profile({"cpu": "9800X3D", "gpu": "RTX 5090"})
            disp_id = services.save_display(
                {
                    "model": "PG32UCDM",
                    "display_panel_type": "OLED",
                    "max_refresh_rate": 240,
                    "max_resolution_w": 3840,
                    "max_resolution_h": 2160,
                    "vrr_type": "G-sync-compatible/Freesync",
                }
            )
            app_id = services.save_application({"title": "Cyberpunk 2077", "executable_name": "Cyberpunk2077.exe"})
            pid = services.create_project("DLSS-FG Preset Study", target_runs_per_case=3)

            techs = {t["name"]: int(t["id"]) for t in services.get_reference_data()["pipeline_technologies"]}
            fg_tid = techs["DLSS-FG"]
            rfx_tid = techs["Reflex"]

            rfx_cfg = services.save_tech_config({"technology_id": rfx_tid, "mode": "ON"})
            b2_cfg = services.save_tech_config(
                {"technology_id": fg_tid, "mode": "FIXED", "multiplier": 2, "model_preset": "B"}
            )
            b4_cfg = services.save_tech_config(
                {"technology_id": fg_tid, "mode": "FIXED", "multiplier": 4, "model_preset": "B"}
            )
            c2_cfg = services.save_tech_config(
                {"technology_id": fg_tid, "mode": "FIXED", "multiplier": 2, "model_preset": "C"}
            )
            c4_cfg = services.save_tech_config(
                {"technology_id": fg_tid, "mode": "FIXED", "multiplier": 4, "model_preset": "C"}
            )

            common = {
                "project_id": pid,
                "application_id": app_id,
                "operating_system_id": os_id,
                "system_profile_id": sys_id,
                "display_id": disp_id,
                "tested_refresh_rate_hz": 240,
                "tested_v_sync_condition": "OFF",
                "tested_vrr_condition": True,
            }
            cid_base = services.save_test_case({**common, "tech_config_ids": [rfx_cfg]})
            cid_b2 = services.save_test_case({**common, "tech_config_ids": [b2_cfg, rfx_cfg]})
            cid_b4 = services.save_test_case({**common, "tech_config_ids": [b4_cfg, rfx_cfg]})
            cid_c2 = services.save_test_case({**common, "tech_config_ids": [c2_cfg, rfx_cfg]})
            cid_c4 = services.save_test_case({**common, "tech_config_ids": [c4_cfg, rfx_cfg]})

        return {
            "project_id": pid,
            "cids": {"base": cid_base, "b2": cid_b2, "b4": cid_b4, "c2": cid_c2, "c4": cid_c4},
        }

    def test_db_persistence_rebuild_across_blocks_and_group_change_restart_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_split_plot_") as td:
            db_path = Path(td) / "study.db"
            ctx = self._seed_preset_study(db_path)
            pid = ctx["project_id"]
            cids = ctx["cids"]

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                # Configure split-plot grouping by fg_preset (within_block) + restart_warn_mode=group_change
                res = services.update_project_protocol_settings(
                    pid,
                    group_by_factors=["fg_preset"],
                    group_scope="within_block",
                    restart_warn_mode="group_change",
                )
                self.assertEqual(res["group_by_factors"], ["fg_preset"])
                self.assertEqual(res["group_scope"], "within_block")
                self.assertEqual(res["restart_warn_mode"], "group_change")

                q = services.get_or_init_project_queue(pid, rng=random.Random(11))
                self.assertEqual(q["total_count"], 5)
                self.assertEqual(q["effective_group_by_factors"], ["fg_preset"])
                avail_keys = {f["key"] for f in q["available_factors"]}
                self.assertIn("fg_preset", avail_keys)
                self.assertIn("fg_mode", avail_keys)

                # Verify disambiguated labels include Preset B / Preset C on colliding X4/X2 steps
                lbl_by_cid = {int(it["test_case_id"]): it["short_label"] for it in q["items"]}
                self.assertIn("Preset B", lbl_by_cid[cids["b4"]])
                self.assertIn("Preset C", lbl_by_cid[cids["c4"]])

                # Verify strict contiguity of fg_preset within Block 1
                grp_badges = [it["group_badge"] for it in q["items"]]
                self.assertEqual(_count_transitions(grp_badges), 2, grp_badges)

                # Complete 1 run in b2 with a known live game session key
                game_proc = ProcessIdentity(
                    exe="Cyberpunk2077.exe",
                    pid=4242,
                    start_time_ms=1700000000000,
                    session_key="cyberpunk2077.exe:4242:1700000000000",
                )
                snap = CaptureProcessSnapshot(game=game_proc, scaler=None)
                with db.get_connection(db_path) as conn:
                    cur = conn.execute(
                        """
                        INSERT INTO test_run (test_case_id, title, run_timestamp, game_exe, game_pid, game_start_time_ms, game_session_key)
                        VALUES (?, 'Run 1', '2026-12-26T18:00:00Z', ?, ?, ?, ?);
                        """,
                        (cids["b2"], game_proc.exe, game_proc.pid, game_proc.start_time_ms, game_proc.session_key),
                    )
                    rid_b2 = int(cur.lastrowid)
                services.complete_queue_step_for_run(pid, cids["b2"], rid_b2, rng=random.Random(11))

                # Restart guard in 'group_change' mode:
                # 1. Same group (b2 -> b4, both Preset B): NO cross-case conflict!
                c_same_grp = services.check_live_session_conflict(pid, cids["b4"], resolver=lambda **kw: snap)
                self.assertIsNone(c_same_grp)

                # 2. Different group (b2 Preset B -> c4 Preset C): MUST warn with setup delta!
                c_diff_grp = services.check_live_session_conflict(pid, cids["c4"], resolver=lambda **kw: snap)
                self.assertIsNotNone(c_diff_grp)
                assert c_diff_grp is not None
                self.assertEqual(c_diff_grp.kind, "cross_case")
                self.assertIn("Preset B -> Preset C", c_diff_grp.summary)

                # 3. Same case (b2 -> b2): ALWAYS warns!
                c_same_case = services.check_live_session_conflict(pid, cids["b2"], resolver=lambda **kw: snap)
                self.assertIsNotNone(c_same_case)
                assert c_same_case is not None
                self.assertEqual(c_same_case.kind, "same_case")

                # Switch scope to across_blocks and rebuild pending queue -> completed b2 preserved!
                services.update_project_protocol_settings(pid, group_scope="across_blocks")
                q_across = services.rebuild_pending_queue(pid, rng=random.Random(5))
                completed_items = [it for it in q_across["items"] if it["status"] == "completed"]
                pending_items = [it for it in q_across["items"] if it["status"] == "pending"]
                self.assertEqual(len(completed_items), 1)
                self.assertEqual(completed_items[0]["completed_run_id"], rid_b2)
                # target_runs=3 for 5 cases minus 1 already done on b2 => 14 pending slots
                self.assertEqual(len(pending_items), 14)
                # Pending items grouped contiguously by fg_preset (at most 2 transitions across all 14 pending runs)
                pend_badges = [it["group_badge"] for it in pending_items]
                self.assertEqual(_count_transitions(pend_badges), 2, pend_badges)

    def test_legacy_migration_and_db_merge_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_proto_mig_") as td:
            legacy_db = Path(td) / "legacy.db"
            db.init_db(legacy_db)

            # Simulate an older v2 DB lacking queue_group_by_json, queue_group_scope, restart_warn_mode
            with closing(sqlite3.connect(legacy_db)) as conn:
                conn.execute("PRAGMA foreign_keys = OFF;")
                conn.execute("ALTER TABLE project DROP COLUMN queue_group_by_json;")
                conn.execute("ALTER TABLE project DROP COLUMN queue_group_scope;")
                conn.execute("ALTER TABLE project DROP COLUMN restart_warn_mode;")
                conn.execute(
                    """
                    INSERT INTO project (
                        uid, name, primary_domain, target_runs_per_case, min_valid_shots_per_run,
                        target_ci_moe_ms, ts_created, ts_last_modified, is_published,
                        require_restart_between_cases, block_queue_by_scene
                    ) VALUES
                        ('01950000-0000-7000-8000-000000000001', 'Legacy Blocked', 'latency', 3, 30, 2.0,
                         '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 0, 1, 1),
                        ('01950000-0000-7000-8000-000000000002', 'Legacy Unblocked', 'latency', 3, 30, 2.0,
                         '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 0, 0, 0);
                    """
                )
                conn.commit()

            # Run migration
            db.init_db(legacy_db)
            with db.get_connection(legacy_db) as conn:
                rows = {
                    r["name"]: dict(r)
                    for r in conn.execute(
                        "SELECT name, queue_group_by_json, queue_group_scope, restart_warn_mode FROM project;"
                    ).fetchall()
                }
            self.assertEqual(json.loads(rows["Legacy Blocked"]["queue_group_by_json"]), ["scene"])
            self.assertEqual(rows["Legacy Blocked"]["queue_group_scope"], "within_block")
            self.assertEqual(rows["Legacy Blocked"]["restart_warn_mode"], "every_case")
            self.assertEqual(json.loads(rows["Legacy Unblocked"]["queue_group_by_json"]), [])
            self.assertEqual(rows["Legacy Unblocked"]["restart_warn_mode"], "off")

            # Verify db_merge export + merge round-trip preserves new protocol columns
            src_db = Path(td) / "src.db"
            bundle_db = Path(td) / "bundle.db"
            dst_db = Path(td) / "dst.db"
            ctx = self._seed_preset_study(src_db)
            pid = ctx["project_id"]
            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(src_db)):
                services.update_project_protocol_settings(
                    pid,
                    group_by_factors=["scene", "fg_preset"],
                    group_scope="across_blocks",
                    restart_warn_mode="group_change",
                )
            with db.get_connection(src_db) as conn:
                proj_uid = str(conn.execute("SELECT uid FROM project WHERE id = ?;", (pid,)).fetchone()["uid"])

            db_merge.export_project_bundle(src_db, bundle_db, [proj_uid])
            db.init_db(dst_db)
            rep = db_merge.merge_database(dst_db, bundle_db)
            self.assertEqual(rep.projects_added, 1)

            with db.get_connection(dst_db) as conn:
                merged = dict(
                    conn.execute(
                        "SELECT queue_group_by_json, queue_group_scope, restart_warn_mode FROM project WHERE uid = ?;",
                        (proj_uid,),
                    ).fetchone()
                )
            self.assertEqual(json.loads(merged["queue_group_by_json"]), ["scene", "fg_preset"])
            self.assertEqual(merged["queue_group_scope"], "across_blocks")
            self.assertEqual(merged["restart_warn_mode"], "group_change")


if __name__ == "__main__":
    unittest.main()
