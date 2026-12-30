from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from analysis.protocol import format_queue_step_label
import db
from db_merge import merge_database
import services
from ui.colors import build_case_pill_specs
from ui.workbench_helpers import (
    compute_varying_hw_profile_pills,
    format_case_short_label,
    is_empty_pipeline_case,
    resolve_group_baseline,
)


def _case_stub(
    cid: int,
    *,
    is_baseline: bool = False,
    tech_stack: list[dict] | None = None,
    ram: str = "",
    mb: str = "",
    cpu_prof: str = "",
    gpu_prof: str = "",
    scene: str | None = None,
    app: str = "Death Stranding 2",
) -> dict:
    stack = list(tech_stack or ())
    badges = {
        k: v
        for k, v in (
            ("motherboard", mb),
            ("ram", ram),
            ("cpu", cpu_prof),
            ("gpu", gpu_prof),
        )
        if v
    }
    summary = " · ".join(badges[k] for k in ("motherboard", "ram", "cpu", "gpu") if k in badges)
    return {
        "id": cid,
        "tested_app": app,
        "app_title": app,
        "scene_name": scene,
        "is_baseline": is_baseline,
        "tech_stack": stack,
        "tech_config_ids": [int(s.get("config_id") or idx + 1) for idx, s in enumerate(stack)],
        "tech_stack_key": ">".join(str(int(s.get("config_id") or idx + 1)) for idx, s in enumerate(stack)),
        "has_frame_gen": any(bool(s.get("generates_frames")) for s in stack),
        "component_profile_badges": badges,
        "component_profiles_summary": summary,
        "resolved_profiles": {"domain_badges": badges, "summary_badge": summary, "interactions": []},
        "input_stimulus": "CLICK",
    }


def _seed_project_with_cases(db_path: Path) -> dict:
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
        app_id = services.save_application({"title": "Death Stranding 2", "executable_name": "ds2.exe"})
        scene_a = services.create_application_scene(app_id, "Scene A")
        scene_b = services.create_application_scene(app_id, "Scene B")
        ram_4800 = services.save_component_profile(
            {"domain": "ram", "name": "DDR5-4800 JEDEC", "hardware_id": sys_id, "ram_mts": 4800}
        )
        ram_6200 = services.save_component_profile(
            {"domain": "ram", "name": "DDR5-6200 1:1 CL28", "hardware_id": sys_id, "ram_mts": 6200, "fclk_mhz": 2200}
        )
        pid = services.create_project("RAM Tuning Study", primary_domain="framerate")

        def _mk(scene_id: int, ram_id: int, is_baseline: bool = False) -> int:
            return services.save_test_case(
                {
                    "project_id": pid,
                    "application_id": app_id,
                    "scene_id": scene_id,
                    "display_id": disp_id,
                    "operating_system_id": os_id,
                    "system_profile_id": sys_id,
                    "ram_profile_id": ram_id,
                    "tested_resolution_w": 3840,
                    "tested_resolution_h": 2160,
                    "tested_refresh_rate_hz": 240,
                    "tested_v_sync_condition": "OFF",
                    "tested_vrr_condition": True,
                    "tech_config_ids": [],
                    "is_baseline": is_baseline,
                }
            )

        c_a1 = _mk(scene_a, ram_4800, is_baseline=False)
        c_a2 = _mk(scene_a, ram_6200, is_baseline=False)
        c_b1 = _mk(scene_b, ram_4800, is_baseline=True)
        c_b2 = _mk(scene_b, ram_6200, is_baseline=False)
        return {
            "project_id": pid,
            "c_a1": c_a1,
            "c_a2": c_a2,
            "c_b1": c_b1,
            "c_b2": c_b2,
        }


class TestResolveGroupBaseline(unittest.TestCase):
    def test_explicit_baseline_always_wins_even_with_pipeline_techs(self) -> None:
        dlss_fg = {
            "config_id": 10,
            "technology_name": "DLSS-FG",
            "vendor": "NVIDIA",
            "generates_frames": 1,
            "mode": "FIXED",
            "multiplier": 2,
        }
        cases = [
            _case_stub(1, tech_stack=[], is_baseline=False),
            _case_stub(2, tech_stack=[dlss_fg], is_baseline=True),
        ]
        res = resolve_group_baseline(cases)
        self.assertEqual(res["baseline_case_id"], 2)
        self.assertEqual(res["source"], "explicit")
        self.assertEqual(res["all_explicit_ids"], [2])

    def test_multiple_explicit_baselines_picks_earliest_and_reports_all(self) -> None:
        cases = [
            _case_stub(20, is_baseline=True),
            _case_stub(12, is_baseline=True),
            _case_stub(15, is_baseline=False),
        ]
        res = resolve_group_baseline(cases)
        self.assertEqual(res["baseline_case_id"], 12)
        self.assertEqual(res["source"], "explicit")
        self.assertEqual(res["all_explicit_ids"], [12, 20])
        self.assertEqual(res["reason"], "multiple_explicit")

    def test_self_evident_auto_baseline_sole_empty_pipeline(self) -> None:
        dlss_sr = {
            "config_id": 5,
            "technology_name": "DLSS-SR",
            "vendor": "NVIDIA",
            "stage_category": "reconstruction",
            "upscales_frames": 1,
            "scaling_mode": "Quality",
        }
        dlss_fg = {
            "config_id": 10,
            "technology_name": "DLSS-FG",
            "vendor": "NVIDIA",
            "generates_frames": 1,
            "mode": "FIXED",
            "multiplier": 2,
        }
        cases = [
            _case_stub(101, tech_stack=[dlss_sr]),
            _case_stub(102, tech_stack=[]),
            _case_stub(103, tech_stack=[dlss_sr, dlss_fg]),
        ]
        res = resolve_group_baseline(cases)
        self.assertEqual(res["baseline_case_id"], 102)
        self.assertEqual(res["source"], "auto")
        self.assertEqual(res["all_explicit_ids"], [])
        self.assertEqual(res["reason"], "sole_empty_pipeline")

    def test_ambiguous_empty_pipelines_returns_none(self) -> None:
        cases = [
            _case_stub(174, mb="X870E Hero", ram="DDR5-4800 JEDEC", tech_stack=[]),
            _case_stub(175, mb="X870E Hero", ram="DDR5-6200 1:1 CL28 · FCLK 2200", tech_stack=[]),
        ]
        res = resolve_group_baseline(cases)
        self.assertIsNone(res["baseline_case_id"])
        self.assertEqual(res["source"], "none")
        self.assertEqual(res["reason"], "ambiguous_empty_pipelines")
        self.assertEqual(res["all_explicit_ids"], [])

    def test_zero_empty_pipelines_returns_none(self) -> None:
        dlss_sr = {"config_id": 5, "technology_name": "DLSS-SR", "upscales_frames": 1, "stage_category": "reconstruction"}
        fsr_sr = {"config_id": 6, "technology_name": "FSR-SR", "upscales_frames": 1, "stage_category": "reconstruction"}
        cases = [
            _case_stub(201, tech_stack=[dlss_sr]),
            _case_stub(202, tech_stack=[fsr_sr]),
        ]
        res = resolve_group_baseline(cases)
        self.assertIsNone(res["baseline_case_id"])
        self.assertEqual(res["source"], "none")
        self.assertEqual(res["reason"], "no_empty_pipeline")

    def test_single_case_without_explicit_flag_returns_none(self) -> None:
        res = resolve_group_baseline([_case_stub(301, tech_stack=[], is_baseline=False)])
        self.assertIsNone(res["baseline_case_id"])
        self.assertEqual(res["source"], "none")
        self.assertEqual(res["reason"], "single_case")

        res_exp = resolve_group_baseline([_case_stub(301, tech_stack=[], is_baseline=True)])
        self.assertEqual(res_exp["baseline_case_id"], 301)
        self.assertEqual(res_exp["source"], "explicit")

    def test_real_native_pipeline_stage_is_not_empty_pipeline(self) -> None:
        native_st = {
            "config_id": 1,
            "technology_name": "Native",
            "vendor": "Generic",
            "stage_category": "reconstruction",
            "upscales_frames": 1,
            "scaling_mode": "Native",
        }
        c_native = _case_stub(401, tech_stack=[native_st])
        c_empty = _case_stub(402, tech_stack=[])
        self.assertFalse(is_empty_pipeline_case(c_native))
        self.assertTrue(is_empty_pipeline_case(c_empty))
        res = resolve_group_baseline([c_native, c_empty])
        self.assertEqual(res["baseline_case_id"], 402)
        self.assertEqual(res["source"], "auto")


class TestEmptyPipelineNoSyntheticBaselinePills(unittest.TestCase):
    def test_empty_pipeline_emits_no_baseline_or_native_pill(self) -> None:
        c174 = _case_stub(174, mb="X870E Hero", ram="DDR5-4800 JEDEC", tech_stack=[])
        c175 = _case_stub(175, mb="X870E Hero", ram="DDR5-6200 1:1 CL28 · FCLK 2200", tech_stack=[])
        varying = compute_varying_hw_profile_pills([c174, c175])
        self.assertEqual([p["text"] for p in varying[174]], ["RAM: DDR5-4800 JEDEC"])
        self.assertEqual([p["text"] for p in varying[175]], ["RAM: DDR5-6200 1:1 CL28 · FCLK 2200"])

        pills_174 = build_case_pill_specs(c174, varying_hw_profile_pills=varying[174], dark_mode=True)
        texts_174 = [p["text"] for p in pills_174]
        self.assertEqual(texts_174, ["RAM: DDR5-4800 JEDEC"])
        self.assertNotIn("Baseline", texts_174)
        self.assertNotIn("Native", texts_174)

        # Completely bare case (no HW profile, no pipeline, no scene) emits zero pills
        bare = _case_stub(999, tech_stack=[])
        self.assertEqual(build_case_pill_specs(bare, dark_mode=True), [])
        self.assertEqual(format_case_short_label(bare), "")

        # Queue labels never synthesize "Baseline" for empty-pipeline cases
        q_lbl_174 = format_queue_step_label(c174, [c174, c175])
        q_lbl_175 = format_queue_step_label(c175, [c174, c175])
        self.assertNotIn("Baseline", q_lbl_174)
        self.assertNotIn("Baseline", q_lbl_175)
        self.assertNotEqual(q_lbl_174.replace("#174", ""), q_lbl_175.replace("#175", ""))


class TestBaselinePersistenceAndMerge(unittest.TestCase):
    def test_set_and_clear_case_baseline_scoped_to_siblings_and_bumps_updated_at(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_base_svc_") as td:
            db_path = Path(td) / "lab.db"
            ids = _seed_project_with_cases(db_path)

            with db.get_connection(db_path) as conn:
                # Initially only c_b1 is explicit baseline
                rows0 = {
                    int(r["id"]): (int(r["is_baseline"]), r["updated_at"])
                    for r in conn.execute("SELECT id, is_baseline, updated_at FROM test_case;").fetchall()
                }
                self.assertEqual(rows0[ids["c_a1"]][0], 0)
                self.assertEqual(rows0[ids["c_a2"]][0], 0)
                self.assertEqual(rows0[ids["c_b1"]][0], 1)
                self.assertEqual(rows0[ids["c_b2"]][0], 0)

                # Set c_a1 as baseline scoped to Scene A siblings -> Scene B baseline untouched
                r1 = db.set_case_baseline(
                    conn,
                    ids["c_a1"],
                    sibling_case_ids=[ids["c_a1"], ids["c_a2"]],
                    updated_at="2026-12-30T10:00:00+00:00",
                )
                self.assertEqual(r1["baseline_case_id"], ids["c_a1"])
                self.assertEqual(r1["cleared_case_ids"], [])

                # Switch baseline in Scene A from c_a1 -> c_a2; c_a1 cleared, c_b1 STILL baseline!
                r2 = db.set_case_baseline(
                    conn,
                    ids["c_a2"],
                    sibling_case_ids=[ids["c_a1"], ids["c_a2"]],
                    updated_at="2026-12-30T10:05:00+00:00",
                )
                self.assertEqual(r2["baseline_case_id"], ids["c_a2"])
                self.assertEqual(r2["cleared_case_ids"], [ids["c_a1"]])

                rows2 = {
                    int(r["id"]): (int(r["is_baseline"]), r["updated_at"])
                    for r in conn.execute("SELECT id, is_baseline, updated_at FROM test_case;").fetchall()
                }
                self.assertEqual(rows2[ids["c_a1"]], (0, "2026-12-30T10:05:00+00:00"))
                self.assertEqual(rows2[ids["c_a2"]], (1, "2026-12-30T10:05:00+00:00"))
                self.assertEqual(rows2[ids["c_b1"]][0], 1)
                self.assertEqual(rows2[ids["c_b1"]][1], rows0[ids["c_b1"]][1])

                # Clear c_a2 baseline
                r3 = db.clear_case_baseline(
                    conn,
                    ids["c_a2"],
                    updated_at="2026-12-30T10:10:00+00:00",
                )
                self.assertIsNone(r3["baseline_case_id"])
                self.assertEqual(r3["cleared_case_ids"], [ids["c_a2"]])
                row_a2 = conn.execute(
                    "SELECT is_baseline, updated_at FROM test_case WHERE id = ?;", (ids["c_a2"],)
                ).fetchone()
                self.assertEqual(int(row_a2["is_baseline"]), 0)
                self.assertEqual(row_a2["updated_at"], "2026-12-30T10:10:00+00:00")

    def test_db_merge_propagates_is_baseline_via_lww_updated_at(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_base_merge_") as td:
            db_a = Path(td) / "author_a.db"
            db_b = Path(td) / "author_b.db"
            ids_a = _seed_project_with_cases(db_a)

            # Clone db_a to db_b via SQLite online backup so UIDs match
            with closing(sqlite3.connect(db_a)) as src_c, closing(sqlite3.connect(db_b)) as dst_c:
                src_c.backup(dst_c)

            # On db_b (remote), mark c_a1 as explicit baseline at a newer timestamp
            with db.get_connection(db_b) as conn_b:
                db.set_case_baseline(
                    conn_b,
                    ids_a["c_a1"],
                    sibling_case_ids=[ids_a["c_a1"], ids_a["c_a2"]],
                    updated_at="2026-12-31T12:00:00+00:00",
                )

            # Merge db_b -> db_a: newer is_baseline=1 MUST propagate
            merge_database(db_a, db_b)
            with db.get_connection(db_a) as conn_a:
                row_a1 = conn_a.execute(
                    "SELECT is_baseline, updated_at FROM test_case WHERE id = ?;", (ids_a["c_a1"],)
                ).fetchone()
                self.assertEqual(int(row_a1["is_baseline"]), 1)
                self.assertEqual(row_a1["updated_at"], "2026-12-31T12:00:00+00:00")

                # Now clear c_a1 on db_a at an EVEN NEWER timestamp
                db.clear_case_baseline(
                    conn_a,
                    ids_a["c_a1"],
                    updated_at="2026-12-31T15:00:00+00:00",
                )

            # Re-merging older db_b into db_a must NOT revert c_a1 back to 1
            merge_database(db_a, db_b)
            with db.get_connection(db_a) as conn_a:
                row_a1 = conn_a.execute(
                    "SELECT is_baseline, updated_at FROM test_case WHERE id = ?;", (ids_a["c_a1"],)
                ).fetchone()
                self.assertEqual(int(row_a1["is_baseline"]), 0)
                self.assertEqual(row_a1["updated_at"], "2026-12-31T15:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
