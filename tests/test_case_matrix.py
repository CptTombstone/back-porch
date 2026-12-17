from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis.case_matrix import (
    CASE_FIELD_REGISTRY,
    FACET_NONE_TOKEN,
    MIXED_SENTINEL,
    apply_bulk_patch,
    build_bulk_patch,
    build_tech_config_tree,
    case_condition_signature,
    collect_branch_leaf_ids,
    compose_tech_stacks,
    create_planned_cases,
    decompose_tech_stacks,
    detect_vendor_casing_duplicates,
    extract_config_attributes,
    extract_scoped_facets,
    extract_tech_extra_facets,
    filter_configs_by_facets,
    filter_tech_config_tree,
    format_extra_facet_chip_label,
    format_tech_stack_label,
    generate_matrix_permutations,
    load_project_case_signatures,
    seed_matrix_from_cases,
    summarize_group_fields,
)
import db
import services


class TestCaseMatrixEngine(unittest.TestCase):
    def test_generate_matrix_multi_app_relational_validity_and_duplicate_detection(self) -> None:
        # Cyberpunk 2077 (app_id=1) has 2 presets (101, 102); Aperture Grille BtW (app_id=2) has 0 presets
        presets_by_app = {1: [101, 102], 2: []}

        constants = {
            "display_id": 10,
            "tested_refresh_rate_hz": 165.0,
            "resolution": (5120, 2160),
            "tested_v_sync_condition": "OFF",
            "tested_v_sync_provider": None,
            "tested_vrr_condition": True,
            "framerate_cap_pair": (158, "DRIVER"),
            "input_stimulus": "MOUSE_MOVE",
            "input_action": "(L) Small Move",
            "system_profile_id": 1,
            "operating_system_id": 1,
            "peripheral_id": None,
            "status": "PLANNED",
        }
        variables = {
            "application_id": [1, 2],
            "application_preset_id": [101, 102],
            "tech_config_ids": [(), (84, 86)],
        }

        # Pre-mark one existing case: Cyberpunk (1) + Preset 101 + tech (86, 84) [order-insensitive sorted check]
        existing_row = {
            "application_id": 1,
            "application_preset_id": 101,
            "display_id": 10,
            "tested_refresh_rate_hz": 165.0,
            "tested_resolution_w": 5120,
            "tested_resolution_h": 2160,
            "tested_v_sync_condition": "OFF",
            "tested_v_sync_provider": None,
            "tested_vrr_condition": True,
            "tested_framerate_cap": 158,
            "tested_framerate_cap_provider": "DRIVER",
            "input_stimulus": "MOUSE_MOVE",
            "input_action": "(L) Small Move",
            "tech_config_ids": [86, 84],
        }
        existing_sigs = {case_condition_signature(existing_row)}

        rows = generate_matrix_permutations(constants, variables, presets_by_app, existing_sigs)

        # Expected valid (app, preset) pairs: (1, 101), (1, 102), (2, None) -> 3 pairs x 2 tech stacks = 6 rows!
        # NEVER (2, 101) or (2, 102)!
        self.assertEqual(len(rows), 6)
        ap_pairs = {(r["application_id"], r["application_preset_id"]) for r in rows}
        self.assertEqual(ap_pairs, {(1, 101), (1, 102), (2, None)})

        # Exact duplicate detection
        existing_rows = [r for r in rows if r["exists"]]
        self.assertEqual(len(existing_rows), 1)
        self.assertEqual(existing_rows[0]["application_id"], 1)
        self.assertEqual(existing_rows[0]["application_preset_id"], 101)
        self.assertEqual(existing_rows[0]["tech_config_ids"], [84, 86])
        self.assertFalse(existing_rows[0]["selected"])
        self.assertEqual(sum(1 for r in rows if r["selected"]), 5)

    def test_dynamic_const_var_sweep_vsync_vrr_and_custom_cap(self) -> None:
        constants = {
            "application_id": 1,
            "application_preset_id": None,
            "display_id": 10,
            "tested_refresh_rate_hz": 240.0,
            "resolution": (2560, 1440),
            "tested_v_sync_provider": "DRIVER",
            "input_stimulus": "CLICK",
            "input_action": "Left Click",
            "tech_config_ids": (),
            "status": "PLANNED",
        }
        variables = {
            "tested_v_sync_condition": ["OFF", "TRIPLE_BUFFER"],
            "tested_vrr_condition": [True, False],
            "framerate_cap_pair": [(None, None), (141, "RTSS"), (235, "DRIVER")],
        }
        rows = generate_matrix_permutations(constants, variables, {1: []})
        # 2 V-Sync x 2 VRR x 3 Caps = 12 rows
        self.assertEqual(len(rows), 12)
        for r in rows:
            if r["tested_v_sync_condition"] == "OFF":
                self.assertIsNone(r["tested_v_sync_provider"])
            else:
                self.assertEqual(r["tested_v_sync_provider"], "DRIVER")
        caps_seen = {(r["tested_framerate_cap"], r["tested_framerate_cap_provider"]) for r in rows}
        self.assertEqual(caps_seen, {(None, None), (141, "RTSS"), (235, "DRIVER")})

    def test_summarize_group_fields_and_explicit_bulk_patch_semantics(self) -> None:
        c1 = {
            "id": 1,
            "application_id": 1,
            "application_preset_id": 101,
            "display_id": 10,
            "tested_refresh_rate_hz": 165.0,
            "tested_resolution_w": 5120,
            "tested_resolution_h": 2160,
            "tested_v_sync_condition": "OFF",
            "tested_v_sync_provider": None,
            "tested_vrr_condition": 1,
            "tested_framerate_cap": 158,
            "tested_framerate_cap_provider": "DRIVER",
            "input_stimulus": "MOUSE_MOVE",
            "input_action": "(L) Small Move",
            "system_profile_id": 1,
            "operating_system_id": 1,
            "peripheral_id": None,
            "tech_config_ids": [12],
            "status": "PLANNED",
        }
        c2 = {
            **c1,
            "id": 2,
            "tested_framerate_cap": 120,
            "tech_config_ids": [12, 15],
            "status": "IN-PROGRESS",
        }

        summary = summarize_group_fields([c1, c2])
        self.assertEqual(summary["application_id"], 1)
        self.assertEqual(summary["application_preset_id"], 101)
        self.assertEqual(summary["display_id"], 10)
        self.assertIs(summary["framerate_cap_pair"], MIXED_SENTINEL)
        self.assertIs(summary["tech_config_ids"], MIXED_SENTINEL)
        self.assertIs(summary["status"], MIXED_SENTINEL)

        presets_by_id = {
            101: {"id": 101, "application_id": 1, "name": "RT Overdrive"},
            102: {"id": 102, "application_id": 1, "name": "Ultra Raster"},
            201: {"id": 201, "application_id": 2, "name": "Other App Preset"},
        }

        # 1. Edit only preset_id -> untouched mixed fields MUST be omitted from patch
        edited = {**summary, "application_preset_id": 102}
        patch_res = build_bulk_patch(summary, edited, presets_by_id=presets_by_id)
        self.assertEqual(patch_res["fields"], {"application_preset_id": 102})
        self.assertIsNone(patch_res["tech_config_ids"])
        self.assertEqual(patch_res["changed_keys"], ["application_preset_id"])

        # 2. Changing application_id without specifying a new valid preset clears application_preset_id to None
        edited_app = {**summary, "application_id": 2}
        patch_app = build_bulk_patch(summary, edited_app, presets_by_id=presets_by_id)
        self.assertEqual(patch_app["fields"]["application_id"], 2)
        self.assertIsNone(patch_app["fields"]["application_preset_id"])

        # 3. Explicitly passing another app's preset raises ValueError
        with self.assertRaises(ValueError):
            build_bulk_patch(summary, {**summary, "application_preset_id": 201}, presets_by_id=presets_by_id)

        # 4. Assigning a single preset across mixed applications raises ValueError
        mixed_app_summary = {**summary, "application_id": MIXED_SENTINEL, "application_preset_id": MIXED_SENTINEL}
        with self.assertRaises(ValueError):
            build_bulk_patch(mixed_app_summary, {**mixed_app_summary, "application_preset_id": 101}, presets_by_id=presets_by_id)

        # Verify seed_matrix_from_cases extracts shared constants and varying axes
        consts, vars_out = seed_matrix_from_cases([c1, c2])
        self.assertEqual(consts["application_id"], 1)
        self.assertEqual(consts["status"], "PLANNED")
        self.assertIn("framerate_cap_pair", vars_out)
        self.assertIn("tech_config_ids", vars_out)
        self.assertEqual(vars_out["framerate_cap_pair"], [(158, "DRIVER"), (120, "DRIVER")])

    def test_transactional_create_planned_cases_and_apply_bulk_patch_sqlite(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_matrix_sql_") as td:
            db_path = Path(td) / "matrix.db"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                pid = services.create_project("Matrix E2E")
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
                app_cp = services.save_application({"title": "Cyberpunk 2077", "executable_name": "Cyberpunk2077.exe"})
                app_ag = services.save_application({"title": "Aperture Grille BtW", "executable_name": "AGBlackToWhite.exe"})
                pr_rt = services.save_application_preset(
                    {"application_id": app_cp, "name": "RT Overdrive", "settings_json": {"path_tracing": True}}
                )
                pr_ultra = services.save_application_preset(
                    {"application_id": app_cp, "name": "Ultra Raster", "settings_json": {"path_tracing": False}}
                )

                ref = services.get_reference_data()
                techs = {t["name"]: int(t["id"]) for t in ref["pipeline_technologies"]}
                cfg_reflex = services.save_tech_config({"technology_id": techs["Reflex"], "mode": "ON"})
                cfg_dlss = services.save_tech_config({"technology_id": techs["DLSS-FG"], "mode": "FIXED", "multiplier": 2})

                # Create 4 planned cases atomically (2 presets x 2 tech stacks)
                planned = generate_matrix_permutations(
                    constants={
                        "display_id": disp_id,
                        "tested_refresh_rate_hz": 165.0,
                        "resolution": (5120, 2160),
                        "tested_v_sync_condition": "OFF",
                        "tested_v_sync_provider": None,
                        "tested_vrr_condition": True,
                        "framerate_cap_pair": (158, "DRIVER"),
                        "input_stimulus": "MOUSE_MOVE",
                        "input_action": "(L) Small Move",
                        "status": "PLANNED",
                    },
                    variables={
                        "application_id": [app_cp, app_ag],
                        "application_preset_id": [pr_rt, pr_ultra],
                        "tech_config_ids": [(), (cfg_reflex, cfg_dlss)],
                    },
                    presets_by_app={app_cp: [pr_rt, pr_ultra], app_ag: []},
                )
                # (app_cp, pr_rt), (app_cp, pr_ultra), (app_ag, None) x 2 tech stacks = 6 rows
                self.assertEqual(len(planned), 6)

                with db.get_connection(db_path) as conn:
                    res1 = create_planned_cases(conn, pid, planned)
                    self.assertEqual(res1["created_count"], 6)
                    self.assertEqual(res1["skipped_existing"], 0)

                    # Re-submitting identical batch skips all 6 cleanly
                    res2 = create_planned_cases(conn, pid, planned)
                    self.assertEqual(res2["created_count"], 0)
                    self.assertEqual(res2["skipped_existing"], 6)

                    sigs = load_project_case_signatures(conn, pid)
                    self.assertEqual(len(sigs), 6)

                # Bulk patch ONLY framerate_cap_pair on the 4 Cyberpunk cases; leave their distinct presets & tech stacks intact!
                cases_before, _ = services.list_test_cases_with_stats(pid)
                cp_cases = [c for c in cases_before if int(c["application_id"]) == app_cp]
                self.assertEqual(len(cp_cases), 4)

                cp_summary = summarize_group_fields(cp_cases)
                self.assertIs(cp_summary["application_preset_id"], MIXED_SENTINEL)
                self.assertIs(cp_summary["tech_config_ids"], MIXED_SENTINEL)

                patch_cap = build_bulk_patch(
                    cp_summary,
                    {**cp_summary, "framerate_cap_pair": (141, "RTSS")},
                    ref_data=services.get_reference_data(),
                )
                with db.get_connection(db_path) as conn:
                    n_upd = apply_bulk_patch(conn, [int(c["id"]) for c in cp_cases], patch_cap)
                    self.assertEqual(n_upd, 4)

                cases_after, _ = services.list_test_cases_with_stats(pid)
                cp_after = {int(c["id"]): c for c in cases_after if int(c["application_id"]) == app_cp}
                cp_before_by_id = {int(c["id"]): c for c in cp_cases}
                for cid, c_now in cp_after.items():
                    # Patched columns updated
                    self.assertEqual(c_now["tested_framerate_cap"], 141)
                    self.assertEqual(c_now["tested_framerate_cap_provider"], "RTSS")
                    # Untouched mixed columns preserved!
                    self.assertEqual(c_now["application_preset_id"], cp_before_by_id[cid]["application_preset_id"])
                    self.assertEqual(c_now["tech_config_ids"], cp_before_by_id[cid]["tech_config_ids"])

                # Registry sanity check: all fields present and DB options loaders run cleanly
                ref_now = services.get_reference_data()
                for spec in CASE_FIELD_REGISTRY:
                    if spec.options_loader is not None:
                        opts = spec.options_loader(ref_now, app_cp)
                        self.assertIsInstance(opts, list)

    def test_build_tech_config_tree_hierarchy_empty_level_collapse_and_sorting(self) -> None:
        configs = [
            # Scrambled order to test deterministic alphabetical + natural/version + multiplier sorting
            {
                "id": 104,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 8.0,
                "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
                "generates_frames": 1,
            },
            {
                "id": 102,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 4.0,
                "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
                "generates_frames": 1,
            },
            {
                "id": 103,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 4.0,
                "extra_params_json": '{"capture_api": "DXGI", "queue_target": 1, "flow_scale": 75}',
                "generates_frames": 1,
            },
            {
                "id": 101,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 2.0,
                "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
                "generates_frames": 1,
            },
            {
                "id": 105,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.10.0",
                "model_version": "4.1",
                "mode": "FIXED",
                "multiplier": 2.0,
                "generates_frames": 1,
            },
            {
                "id": 100,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.2.2",
                "model_version": "3.1",
                "mode": "FIXED",
                "multiplier": 2.0,
                "generates_frames": 1,
            },
            # Nvidia Reflex: no app_version, no model_version -> leaf directly under Tech
            {
                "id": 201,
                "vendor": "Nvidia",
                "technology_name": "Reflex",
                "app_version": None,
                "model_version": "",
                "mode": "ON",
                "reduces_latency": 1,
                "generates_frames": 0,
            },
            # Nvidia Reflex 2: has app_version, no model_version -> skips model_version level
            {
                "id": 202,
                "vendor": "Nvidia",
                "technology_name": "Reflex 2",
                "app_version": "310.0.7.0",
                "model_version": None,
                "mode": "WARP_ONLY",
                "reduces_latency": 1,
                "generates_frames": 1,
            },
            # Missing vendor -> fallback "Other"
            {
                "id": 301,
                "vendor": None,
                "technology_name": "CustomSync",
                "mode": "ON",
            },
        ]

        tree = build_tech_config_tree(configs)
        self.assertEqual([v["label"] for v in tree], ["Lossless Scaling", "Nvidia", "Other"])

        # 1. Lossless Scaling -> LSFG -> natural version order 3.2.2, 3.3.0, 3.10.0 -> model -> leaves
        ls_vendor = tree[0]
        self.assertEqual(ls_vendor["kind"], "vendor")
        self.assertEqual(ls_vendor["leaf_count"], 6)
        lsfg_tech = ls_vendor["children"][0]
        self.assertEqual(lsfg_tech["kind"], "tech")
        self.assertEqual(lsfg_tech["label"], "LSFG")
        self.assertEqual([a["kind"] for a in lsfg_tech["children"]], ["app_version", "app_version", "app_version"])
        self.assertEqual([a["label"] for a in lsfg_tech["children"]], ["3.2.2", "3.3.0", "3.10.0"])

        v330 = lsfg_tech["children"][1]
        self.assertEqual(len(v330["children"]), 1)
        m40 = v330["children"][0]
        self.assertEqual(m40["kind"], "model_version")
        self.assertEqual(m40["label"], "4.0")

        leaves_40 = m40["children"]
        self.assertEqual([l["kind"] for l in leaves_40], ["leaf", "leaf", "leaf", "leaf"])
        self.assertEqual([l["short_label"] for l in leaves_40], ["X2", "X4", "X4", "X8"])
        # Verify extra_params_json differences surface clearly on identical-multiplier leaves
        x4_extras = {l["config_id"]: l["extra_summary"] for l in leaves_40 if l["short_label"] == "X4"}
        self.assertEqual(x4_extras[102], "WGC · QT=0 · FS=100%")
        self.assertEqual(x4_extras[103], "DXGI · QT=1 · FS=75%")
        self.assertNotEqual(leaves_40[1]["display_label"], leaves_40[2]["display_label"])

        # 2. Nvidia -> Reflex (leaf directly under tech) and Reflex 2 (skips model_version)
        nv_vendor = tree[1]
        self.assertEqual([t["label"] for t in nv_vendor["children"]], ["Reflex", "Reflex 2"])

        reflex_node = nv_vendor["children"][0]
        self.assertEqual(len(reflex_node["children"]), 1)
        self.assertEqual(reflex_node["children"][0]["kind"], "leaf")
        self.assertEqual(reflex_node["children"][0]["config_id"], 201)
        self.assertEqual(reflex_node["children"][0]["short_label"], "ON")

        reflex2_node = nv_vendor["children"][1]
        self.assertEqual(len(reflex2_node["children"]), 1)
        r2_app = reflex2_node["children"][0]
        self.assertEqual(r2_app["kind"], "app_version")
        self.assertEqual(r2_app["label"], "310.0.7.0")
        self.assertEqual(len(r2_app["children"]), 1)
        self.assertEqual(r2_app["children"][0]["kind"], "leaf")
        self.assertEqual(r2_app["children"][0]["config_id"], 202)

        # Verify every vendor node in the tree resolves safely to a canonical VENDOR_COLORS hex
        from ui.colors import VENDOR_COLORS, vendor_family_for_tech

        for v_node in tree:
            fam = vendor_family_for_tech(v_node["label"], v_node["label"])
            self.assertIn(fam, VENDOR_COLORS)
            self.assertTrue(VENDOR_COLORS.get(fam, VENDOR_COLORS["OTHER"]).startswith("#"))

    def test_composable_tech_stack_permutations_and_duplicate_detection(self) -> None:
        constants = {
            "application_id": 1,
            "application_preset_id": None,
            "display_id": 10,
            "tested_refresh_rate_hz": 330.0,
            "resolution": (2560, 1440),
            "tested_v_sync_condition": "OFF",
            "tested_v_sync_provider": None,
            "tested_vrr_condition": True,
            "framerate_cap_pair": (50, "APP"),
            "input_stimulus": "CLICK",
            "input_action": "Left Click",
            "status": "PLANNED",
        }
        # Existing case has [LSFG X2 (21), Reflex (10)] in reversed order
        existing_row = {
            "application_id": 1,
            "application_preset_id": None,
            "display_id": 10,
            "tested_refresh_rate_hz": 330.0,
            "tested_resolution_w": 2560,
            "tested_resolution_h": 1440,
            "tested_v_sync_condition": "OFF",
            "tested_v_sync_provider": None,
            "tested_vrr_condition": True,
            "tested_framerate_cap": 50,
            "tested_framerate_cap_provider": "APP",
            "input_stimulus": "CLICK",
            "input_action": "Left Click",
            "tech_config_ids": [21, 10],
        }
        existing_sigs = {case_condition_signature(existing_row)}

        # Pin Reflex (10) + Vary [Baseline ([]), LSFG X2 ([21]), LSFG X4 ([22]), redundant [10, 21]]
        rows = generate_matrix_permutations(
            constants=constants,
            variables={},
            presets_by_app={1: []},
            existing_signatures=existing_sigs,
            pinned_tech_ids=[10],
            varied_tech_stacks=[[], [21], [22], [10, 21]],
        )
        # Deduplicated to 3 unique stacks: [10], [10, 21], [10, 22]
        self.assertEqual([r["tech_config_ids"] for r in rows], [[10], [10, 21], [10, 22]])
        # Exact duplicate detection on [10, 21]
        self.assertFalse(rows[0]["exists"])
        self.assertTrue(rows[1]["exists"])
        self.assertFalse(rows[1]["selected"])
        self.assertFalse(rows[2]["exists"])
        self.assertTrue(rows[2]["selected"])

        # Pure constant pinned stack (varied_tech_stacks=[]) generates 1 combination equal to pinned_tech_ids
        const_rows = generate_matrix_permutations(
            constants=constants,
            variables={},
            presets_by_app={1: []},
            pinned_tech_ids=[10],
            varied_tech_stacks=[],
        )
        self.assertEqual(len(const_rows), 1)
        self.assertEqual(const_rows[0]["tech_config_ids"], [10])

        # Helper round-trip: compose & decompose
        self.assertEqual(compose_tech_stacks([10], [[], [21], [22]]), [(10,), (10, 21), (10, 22)])
        self.assertEqual(compose_tech_stacks([10], []), [(10,)])
        self.assertEqual(decompose_tech_stacks([[10], [10, 21], [10, 22]]), ([10], [[], [21], [22]]))
        self.assertEqual(decompose_tech_stacks([[10], [10]]), ([10], []))

        # Label formatting for composed preview cells
        ref_stub = {
            "pipeline_tech_configs": [
                {"id": 10, "technology_name": "Reflex", "mode": "ON", "generates_frames": 0, "reduces_latency": 1},
                {
                    "id": 21,
                    "technology_name": "LSFG",
                    "app_version": "3.3.0",
                    "model_version": "4.0",
                    "mode": "FIXED",
                    "multiplier": 2.0,
                    "generates_frames": 1,
                },
            ]
        }
        self.assertEqual(format_tech_stack_label([10], ref_stub), "Reflex")
        self.assertEqual(format_tech_stack_label([10, 21], ref_stub), "LSFG X2 (3.3.0/4.0) + Reflex")

    def test_vendor_casing_duplicate_detection_and_atomic_merge(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llab_vendor_merge_") as td:
            db_path = Path(td) / "vendors.db"
            db.init_db(db_path)

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                ref0 = services.get_reference_data()
                tech_by_name = {t["name"]: int(t["id"]) for t in ref0["pipeline_technologies"]}

                # Add a technology with casing duplicate vendor 'Nvidia' alongside seeded 'NVIDIA'
                dup_tid = services.save_pipeline_technology(
                    {
                        "name": "Reflex 2 Lab Fork",
                        "vendor": "Nvidia",
                        "integration_layer": "INJECTOR_MOD",
                        "mechanism": "REPROJECTION_WARP",
                        "reduces_latency": True,
                        "generates_frames": True,
                    }
                )
                cfg_reflex = services.save_tech_config({"technology_id": tech_by_name["Reflex"], "mode": "ON"})
                cfg_fork = services.save_tech_config(
                    {"technology_id": dup_tid, "app_version": "310.7.0.0", "mode": "WARP_ONLY"}
                )

                ref_before = services.get_reference_data()
                dups_before = detect_vendor_casing_duplicates(ref_before["pipeline_technologies"])
                self.assertEqual(len(dups_before), 1)
                self.assertEqual(dups_before[0]["canonical_suggestion"], "NVIDIA")
                self.assertEqual({v["vendor"] for v in dups_before[0]["variants"]}, {"NVIDIA", "Nvidia"})

                tree_before = build_tech_config_tree(ref_before["pipeline_tech_configs"])
                nv_vendors_before = [v["label"] for v in tree_before if v["label"].lower() == "nvidia"]
                self.assertEqual(set(nv_vendors_before), {"NVIDIA", "Nvidia"})

                # Atomically merge 'Nvidia' -> 'NVIDIA'
                n_updated = services.merge_technology_vendor("Nvidia", "NVIDIA")
                self.assertEqual(n_updated, 1)

                ref_after = services.get_reference_data()
                self.assertEqual(detect_vendor_casing_duplicates(ref_after["pipeline_technologies"]), [])

                tree_after = build_tech_config_tree(ref_after["pipeline_tech_configs"])
                nv_vendors_after = [v for v in tree_after if v["label"].lower() == "nvidia"]
                self.assertEqual(len(nv_vendors_after), 1)
                self.assertEqual(nv_vendors_after[0]["label"], "NVIDIA")
                self.assertEqual(set(nv_vendors_after[0]["config_ids"]), {cfg_reflex, cfg_fork})

                # Inline technology edit updates name, vendor, and integration_layer cleanly
                services.save_pipeline_technology(
                    {
                        "name": "Reflex 2 Custom Mod",
                        "vendor": "NVIDIA",
                        "integration_layer": "DRIVER",
                        "mechanism": "REPROJECTION_WARP",
                        "reduces_latency": True,
                        "generates_frames": True,
                    },
                    item_id=dup_tid,
                )
                ref_edited = services.get_reference_data()
                edited_row = next(t for t in ref_edited["pipeline_technologies"] if int(t["id"]) == dup_tid)
                self.assertEqual(edited_row["name"], "Reflex 2 Custom Mod")
                self.assertEqual(edited_row["integration_layer"], "DRIVER")
                self.assertEqual(int(edited_row["config_count"]), 1)

    def test_extra_params_facet_filtering_and_branch_leaf_collection(self) -> None:
        configs: list[dict[str, object]] = []
        cid = 1
        # 12 target configs: (3.2.2/3.1, 3.3.0/3.1, 3.3.0/4.0) x (X2, X4, X6, X8) with WGC + QT=0 + FS=100
        expected_wgc_qt0_fs100_ids: list[int] = []
        for av, mv in (("3.2.2", "3.1"), ("3.3.0", "3.1"), ("3.3.0", "4.0")):
            for mult in (2.0, 4.0, 6.0, 8.0):
                configs.append(
                    {
                        "id": cid,
                        "vendor": "Lossless Scaling",
                        "technology_name": "LSFG",
                        "app_version": av,
                        "model_version": mv,
                        "mode": "FIXED",
                        "multiplier": mult,
                        "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
                        "generates_frames": 1,
                    }
                )
                expected_wgc_qt0_fs100_ids.append(cid)
                cid += 1

        # Add distractor configs: DXGI, QT=1, QT=2, FS=75
        wgc_qt1_id = cid
        configs.append(
            {
                "id": cid,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 4.0,
                "extra_params": '{"capture_api": "WGC", "queue_target": 1, "flow_scale": 100}',
                "generates_frames": 1,
            }
        )
        cid += 1
        wgc_qt2_id = cid
        configs.append(
            {
                "id": cid,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 4.0,
                "extra_params": '{"capture_api": "WGC", "queue_target": 2, "flow_scale": 100}',
                "generates_frames": 1,
            }
        )
        cid += 1
        dxgi_qt0_id = cid
        configs.append(
            {
                "id": cid,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 4.0,
                "extra_params": '{"capture_api": "DXGI", "queue_target": 0, "flow_scale": 100}',
                "generates_frames": 1,
            }
        )
        cid += 1
        wgc_fs75_id = cid
        configs.append(
            {
                "id": cid,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 4.0,
                "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 75}',
                "generates_frames": 1,
            }
        )

        # 1. Dynamic DB-driven facet chip extraction
        facets = extract_tech_extra_facets(configs)
        facet_labels = [f["label"] for f in facets]
        self.assertEqual(facet_labels, ["DXGI", "WGC", "QT=0", "QT=1", "QT=2", "FS=75%", "FS=100%"])

        raw_tree = build_tech_config_tree(configs)

        # 2. Cross-key AND: WGC AND QT=0 AND FS=100 -> exact 12 configs, excluding DXGI / QT=1 / QT=2 / FS=75
        filtered_12 = filter_tech_config_tree(
            raw_tree,
            extra_filters={"capture_api": {"WGC"}, "queue_target": {"0"}, "flow_scale": {"100"}},
        )
        self.assertEqual(len(filtered_12), 1)
        lsfg_node = filtered_12[0]["children"][0]
        self.assertEqual(lsfg_node["leaf_count"], 12)
        lsfg_ids = collect_branch_leaf_ids(lsfg_node)
        self.assertEqual(lsfg_ids, expected_wgc_qt0_fs100_ids)
        self.assertNotIn(dxgi_qt0_id, lsfg_ids)
        self.assertNotIn(wgc_qt1_id, lsfg_ids)
        self.assertNotIn(wgc_qt2_id, lsfg_ids)
        self.assertNotIn(wgc_fs75_id, lsfg_ids)

        # Verify filtered branch counts on v3.2.2 (4) and v3.3.0 (8: Model 3.1=4, Model 4.0=4)
        v322, v330 = lsfg_node["children"]
        self.assertEqual(v322["label"], "3.2.2")
        self.assertEqual(v322["leaf_count"], 4)
        self.assertEqual(v330["label"], "3.3.0")
        self.assertEqual(v330["leaf_count"], 8)
        self.assertEqual([m["leaf_count"] for m in v330["children"]], [4, 4])

        # 3. Same-key OR (QT=0 OR QT=1) + Cross-key AND (WGC AND FS=100) -> 12 + 1 = 13 configs
        filtered_or = filter_tech_config_tree(
            raw_tree,
            extra_filters={"capture_api": {"WGC"}, "queue_target": {"0", "1"}, "flow_scale": {"100"}},
        )
        or_ids = collect_branch_leaf_ids(filtered_or[0]["children"][0])
        self.assertEqual(len(or_ids), 13)
        self.assertIn(wgc_qt1_id, or_ids)
        self.assertNotIn(wgc_qt2_id, or_ids)
        self.assertNotIn(dxgi_qt0_id, or_ids)
        self.assertNotIn(wgc_fs75_id, or_ids)

    def test_scoped_procedural_facets_and_cross_tech_applicable_key_filtering(self) -> None:
        dlss_cfgs: list[dict[str, object]] = [
            {
                "id": 1,
                "vendor": "NVIDIA",
                "technology_name": "DLSS-FG",
                "app_version": "310.9.16.0",
                "mode": "FIXED",
                "multiplier": 2.0,
                "quality_preset": "B",
                "generates_frames": 1,
            },
            {
                "id": 2,
                "vendor": "NVIDIA",
                "technology_name": "DLSS-FG",
                "app_version": "310.9.16.0",
                "mode": "FIXED",
                "multiplier": 2.0,
                "quality_preset": "C",
                "generates_frames": 1,
            },
            {
                "id": 3,
                "vendor": "NVIDIA",
                "technology_name": "DLSS-FG",
                "app_version": "310.9.16.0",
                "mode": "FIXED",
                "multiplier": 3.0,
                "quality_preset": "C",
                "generates_frames": 1,
            },
            {
                "id": 4,
                "vendor": "NVIDIA",
                "technology_name": "DLSS-FG",
                "app_version": "310.9.16.0",
                "mode": "FIXED",
                "multiplier": 4.0,
                "quality_preset": "B",
                "generates_frames": 1,
            },
            {
                "id": 5,
                "vendor": "NVIDIA",
                "technology_name": "DLSS-FG",
                "app_version": "310.9.16.0",
                "mode": "FIXED",
                "multiplier": 4.0,
                "quality_preset": "C",
                "generates_frames": 1,
            },
        ]
        lsfg_cfgs: list[dict[str, object]] = [
            {
                "id": 11,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 2.0,
                "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
                "generates_frames": 1,
            },
            {
                "id": 12,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 4.0,
                "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
                "generates_frames": 1,
            },
            {
                "id": 13,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 6.0,
                "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
                "generates_frames": 1,
            },
            {
                "id": 14,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 2.0,
                "extra_params": '{"capture_api": "DXGI", "queue_target": 0, "flow_scale": 100}',
                "generates_frames": 1,
            },
            {
                "id": 15,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "model_version": "4.0",
                "mode": "FIXED",
                "multiplier": 4.0,
                "extra_params": '{"capture_api": "WGC", "queue_target": 1, "flow_scale": 100}',
                "generates_frames": 1,
            },
        ]
        all_cfgs = dlss_cfgs + lsfg_cfgs

        # Procedural attribute extraction sanity check
        self.assertEqual(
            extract_config_attributes(dlss_cfgs[1]),
            {"multiplier": "X2", "quality_preset": "Preset C", "mode": "FIXED"},
        )
        self.assertEqual(
            extract_config_attributes(lsfg_cfgs[0]),
            {"multiplier": "X2", "mode": "FIXED", "capture_api": "WGC", "queue_target": "0", "flow_scale": "100"},
        )

        # 1. Scoped to DLSS-FG only -> surfaces multiplier + quality_preset; NO LSFG keys, NO single-value mode
        dlss_facets = extract_scoped_facets(all_cfgs, [int(c["id"]) for c in dlss_cfgs])
        self.assertEqual(dlss_facets, {"multiplier": ["X2", "X3", "X4"], "quality_preset": ["Preset B", "Preset C"]})
        self.assertNotIn("capture_api", dlss_facets)
        self.assertNotIn("queue_target", dlss_facets)
        self.assertNotIn("mode", dlss_facets)

        # 2. Scoped to LSFG only -> surfaces multiplier, capture_api, queue_target, flow_scale; NO quality_preset
        lsfg_facets = extract_scoped_facets(all_cfgs, [int(c["id"]) for c in lsfg_cfgs])
        self.assertEqual(
            lsfg_facets,
            {
                "multiplier": ["X2", "X4", "X6"],
                "capture_api": ["DXGI", "WGC"],
                "queue_target": ["0", "1"],
                "flow_scale": ["100"],
            },
        )
        self.assertNotIn("quality_preset", lsfg_facets)
        self.assertNotIn("mode", lsfg_facets)

        # Mode IS surfaced when 2+ distinct modes exist in the active scope
        mixed_mode_cfgs = lsfg_cfgs + [
            {
                "id": 16,
                "vendor": "Lossless Scaling",
                "technology_name": "LSFG",
                "app_version": "3.3.0",
                "mode": "ADAPTIVE",
                "target_fps": 144,
                "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
            }
        ]
        mixed_mode_facets = extract_scoped_facets(mixed_mode_cfgs, [int(c["id"]) for c in mixed_mode_cfgs])
        self.assertEqual(mixed_mode_facets["mode"], ["ADAPTIVE", "FIXED"])
        self.assertEqual(mixed_mode_facets["target_fps"], ["144 FPS"])

        # 3. Cross-tech applicable-key filtering when BOTH LSFG and DLSS-FG are scoped
        matched = filter_configs_by_facets(
            all_cfgs,
            {
                "quality_preset": {"Preset C"},
                "capture_api": {"WGC"},
                "queue_target": {"0"},
                "multiplier": {"X2", "X4"},
            },
        )
        # Expected: DLSS-FG X2 Preset C (#2), DLSS-FG X4 Preset C (#5), LSFG X2 WGC QT=0 (#11), LSFG X4 WGC QT=0 (#12)
        self.assertEqual([int(c["id"]) for c in matched], [2, 5, 11, 12])

    def test_explicit_none_for_partially_populated_attributes_per_technology(self) -> None:
        lsfg_std_x2 = {
            "id": 101,
            "technology_id": 7,
            "vendor": "Lossless Scaling",
            "technology_name": "LSFG",
            "app_version": "3.3.0",
            "model_version": "4.0",
            "mode": "FIXED",
            "multiplier": 2.0,
            "quality_preset": None,
            "extra_params": '{"capture_api": "WGC", "queue_target": 0, "flow_scale": 100}',
        }
        lsfg_std_x4 = {
            **lsfg_std_x2,
            "id": 102,
            "multiplier": 4.0,
        }
        lsfg_perf_x2 = {
            **lsfg_std_x2,
            "id": 103,
            "quality_preset": "Performance",
        }
        lsfg_perf_x4 = {
            **lsfg_std_x4,
            "id": 104,
            "quality_preset": "Performance",
        }
        reflex_cfg = {
            "id": 201,
            "technology_id": 1,
            "vendor": "NVIDIA",
            "technology_name": "Reflex",
            "mode": "ON",
            "quality_preset": None,
        }

        lsfg_all = [lsfg_std_x2, lsfg_std_x4, lsfg_perf_x2, lsfg_perf_x4]
        combined = lsfg_all + [reflex_cfg]

        # 1. Partially-populated quality_preset on LSFG surfaces '__NONE__' FIRST, then 'Performance'
        facets = extract_scoped_facets(combined, [int(c["id"]) for c in lsfg_all])
        self.assertEqual(facets["quality_preset"], [FACET_NONE_TOKEN, "Performance"])
        self.assertEqual(format_extra_facet_chip_label("quality_preset", FACET_NONE_TOKEN), "None")

        # 2. Filtering quality_preset={'__NONE__'} keeps only non-Performance LSFG configs
        only_std_lsfg = filter_configs_by_facets(lsfg_all, {"quality_preset": {FACET_NONE_TOKEN}})
        self.assertEqual([int(c["id"]) for c in only_std_lsfg], [101, 102])

        # 3. Cross-tech check: Reflex has NO quality_preset on any row -> NOT disqualified by {'__NONE__'} OR {'Performance'}
        std_plus_reflex = filter_configs_by_facets(combined, {"quality_preset": {FACET_NONE_TOKEN}})
        self.assertEqual([int(c["id"]) for c in std_plus_reflex], [101, 102, 201])

        perf_plus_reflex = filter_configs_by_facets(combined, {"quality_preset": {"Performance"}})
        self.assertEqual([int(c["id"]) for c in perf_plus_reflex], [103, 104, 201])

        # 4. When scoped to Reflex alone, quality_preset is NOT injected at all
        reflex_facets = extract_scoped_facets(combined, [201])
        self.assertNotIn("quality_preset", reflex_facets)


if __name__ == "__main__":
    unittest.main()
