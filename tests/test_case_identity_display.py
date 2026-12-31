from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import db
import services
from capture.overlay_client import (
    build_overlay_case_pills,
    build_overlay_case_title,
    build_overlay_state_payload,
)
from ui.workbench_helpers import (
    build_case_identity_display,
    format_case_short_label,
)


def _dlss_fg_reflex_versioned_stack(
    multiplier: int = 6,
    *,
    app_ver: str | None = "310.9.16.0",
    preset: str | None = "B",
) -> list[dict[str, Any]]:
    fg_stage: dict[str, Any] = {
        "technology_name": "DLSS-FG",
        "vendor": "NVIDIA",
        "generates_frames": 1,
        "mode": "FIXED",
        "multiplier": multiplier,
    }
    if app_ver:
        fg_stage["app_version"] = app_ver
    if preset:
        fg_stage["quality_preset"] = preset
    return [
        fg_stage,
        {
            "technology_name": "Reflex",
            "vendor": "NVIDIA",
            "reduces_latency": 1,
            "generates_frames": 0,
            "mode": "ON",
        },
    ]


def _make_case(
    cid: int,
    *,
    application_id: int = 42,
    app_title: str = "Death Stranding 2",
    preset: str | None = "Very High",
    app_version: str | None = "1.10",
    app_settings: dict[str, Any] | None = None,
    setting_overrides: dict[str, Any] | None = None,
    scene: str | None = None,
    vsync: str | None = "OFF",
    vsync_prov: str | None = None,
    vrr: bool | None = True,
    cap: int | None = None,
    cap_prov: str | None = None,
    hz: float = 540.0,
    mb: str | None = "X870E Hero",
    ram: str | None = "DDR5-6200 CL28",
    cpu_prof: str | None = None,
    gpu_prof: str | None = None,
    tech_stack: list[dict[str, Any]] | None = None,
    run_count: int = 1,
    target_runs: int = 3,
) -> dict[str, Any]:
    badges: dict[str, str] = {}
    if mb:
        badges["motherboard"] = mb
    if ram:
        badges["ram"] = ram
    if cpu_prof:
        badges["cpu"] = cpu_prof
    if gpu_prof:
        badges["gpu"] = gpu_prof
    summary = " · ".join(badges[k] for k in ("motherboard", "ram", "cpu", "gpu") if k in badges)
    tested_app = f"{app_title} ({preset})" if preset else app_title
    out: dict[str, Any] = {
        "id": cid,
        "application_id": application_id,
        "app_title": app_title,
        "tested_app": tested_app,
        "tested_refresh_rate_hz": hz,
        "tested_framerate_cap": cap,
        "tested_framerate_cap_provider": cap_prov,
        "component_profile_badges": badges,
        "component_profiles_summary": summary,
        "resolved_profiles": {"domain_badges": badges, "summary_badge": summary, "interactions": []},
        "tech_stack": list(tech_stack) if tech_stack is not None else [],
        "input_stimulus": "CLICK",
        "run_count": run_count,
        "target_runs_per_case": target_runs,
    }
    if preset is not None:
        out["app_preset_name"] = preset
    if app_version is not None:
        out["app_version_label"] = app_version
        out["app_version"] = app_version
    if app_settings is not None:
        out["app_settings_json"] = dict(app_settings)
    if setting_overrides is not None:
        out["setting_overrides_json"] = dict(setting_overrides)
    if scene is not None:
        out["scene_name"] = scene
    if vsync is not None:
        out["tested_v_sync_condition"] = vsync
    if vsync_prov is not None:
        out["tested_v_sync_provider"] = vsync_prov
    if vrr is not None:
        out["tested_vrr_condition"] = vrr
    return out


def _ds2_six_case_matrix() -> list[dict[str, Any]]:
    stack = _dlss_fg_reflex_versioned_stack(6, app_ver="310.9.16.0", preset="B")
    specs = [
        (176, "Max Settings", {"ambient_occlusion": "Ray Tracing", "shadows": "Max"}, "OFF", None),
        (177, "Max Settings", {"ambient_occlusion": "Ray Tracing", "shadows": "Max"}, "TRIPLE_BUFFER", "DRIVER"),
        (178, "Max Settings", {"ambient_occlusion": "Ray Tracing", "shadows": "Max"}, "MAILBOX", "DRIVER"),
        (179, "Very High", {"ambient_occlusion": "Very High", "shadows": "Max"}, "MAILBOX", "DRIVER"),
        (180, "Very High", {"ambient_occlusion": "Very High", "shadows": "Max"}, "TRIPLE_BUFFER", "DRIVER"),
        (181, "Very High", {"ambient_occlusion": "Very High", "shadows": "Max"}, "OFF", None),
    ]
    return [
        _make_case(
            cid,
            preset=preset,
            app_settings=settings,
            vsync=vsync,
            vsync_prov=vprov,
            tech_stack=stack,
            run_count=2,
            target_runs=3,
        )
        for cid, preset, settings, vsync, vprov in specs
    ]


class TestBuildCaseIdentityDisplay(unittest.TestCase):
    def test_vsync_multi_preset_project_titles_and_ordered_self_contained_pills(self) -> None:
        cases = _ds2_six_case_matrix()
        c179 = next(c for c in cases if c["id"] == 179)
        c180 = next(c for c in cases if c["id"] == 180)
        c181 = next(c for c in cases if c["id"] == 181)

        id179 = build_case_identity_display(c179, cases)
        self.assertEqual(id179["base_title"], "#179 Death Stranding 2 (Very High)")
        self.assertEqual(id179["preset"], "Very High")
        self.assertEqual(id179["distinguisher"], "V-Sync Mailbox (Driver)")
        self.assertEqual(
            id179["full_title"],
            "#179 Death Stranding 2 (Very High) — V-Sync Mailbox (Driver)",
        )
        self.assertNotIn("FIXED", id179["full_title"])
        self.assertEqual(id179["varying_categories"], ["sync"])

        pills179 = id179["pills"]
        # Varying V-Sync pill leads at index 0
        self.assertEqual(pills179[0]["text"], "V-Sync Mailbox (Driver)")
        self.assertEqual(pills179[0]["category"], "sync")
        self.assertEqual(pills179[0]["tone"], "ll-tag-sync")
        self.assertTrue(pills179[0]["is_varying"])
        self.assertEqual(pills179[0]["priority"], 0)

        # Constant factual pills are retained right after varying pill(s)
        const_pills = [p for p in pills179 if not p["is_varying"]]
        const_texts = [p["text"] for p in const_pills]
        self.assertTrue(any("DLSS-FG X6" in t and "310.9.16.0" in t and "Preset B" in t for t in const_texts))
        self.assertIn("Reflex", const_texts)
        self.assertIn("MB: X870E Hero", const_texts)
        self.assertIn("RAM: DDR5-6200 CL28", const_texts)
        self.assertIn("v1.10", const_texts)
        # Preset-bound ambient_occlusion does not clutter the pill bar when identical within preset
        self.assertFalse(any("Ambient Occlusion" in t for t in const_texts))

        # #180 and #181 produce clearly distinct titles
        id180 = build_case_identity_display(c180, cases)
        id181 = build_case_identity_display(c181, cases)
        self.assertEqual(id180["full_title"], "#180 Death Stranding 2 (Very High) — V-Sync Triple (Driver)")
        self.assertEqual(id181["full_title"], "#181 Death Stranding 2 (Very High) — V-Sync OFF")
        self.assertEqual(id181["pills"][0]["text"], "V-Sync OFF")
        self.assertTrue(id181["pills"][0]["is_varying"])

    def test_pipeline_tech_study_varying_pipeline_leads_and_constant_vsync_retained(self) -> None:
        c_base = _make_case(
            10,
            application_id=7,
            app_title="Cyberpunk 2077",
            preset="Ultra",
            vsync="OFF",
            tech_stack=[],
            mb=None,
            ram=None,
        )
        c_fg2 = _make_case(
            11,
            application_id=7,
            app_title="Cyberpunk 2077",
            preset="Ultra",
            vsync="OFF",
            tech_stack=_dlss_fg_reflex_versioned_stack(2, app_ver=None, preset=None),
            mb=None,
            ram=None,
        )
        c_sm = _make_case(
            12,
            application_id=7,
            app_title="Cyberpunk 2077",
            preset="Ultra",
            vsync="OFF",
            tech_stack=[
                {"technology_name": "Smooth Motion", "vendor": "NVIDIA", "generates_frames": 1, "mode": "ON"}
            ],
            mb=None,
            ram=None,
        )
        siblings = [c_base, c_fg2, c_sm]

        id_fg2 = build_case_identity_display(c_fg2, siblings)
        self.assertEqual(id_fg2["distinguisher"], "DLSS-FG X2 · Reflex")
        self.assertEqual(id_fg2["full_title"], "#11 Cyberpunk 2077 (Ultra) — DLSS-FG X2 · Reflex")
        self.assertEqual(id_fg2["pills"][0]["text"], "DLSS-FG X2")
        self.assertTrue(id_fg2["pills"][0]["is_varying"])
        # Constant V-Sync OFF is retained as a factual constant pill
        vs_pills = [p for p in id_fg2["pills"] if p["category"] == "sync"]
        self.assertEqual(len(vs_pills), 1)
        self.assertEqual(vs_pills[0]["text"], "V-Sync OFF")
        self.assertFalse(vs_pills[0]["is_varying"])

        id_sm = build_case_identity_display(c_sm, siblings)
        self.assertEqual(id_sm["distinguisher"], "Smooth Motion")
        self.assertEqual(id_sm["pills"][0]["text"], "Smooth Motion")
        self.assertTrue(id_sm["pills"][0]["is_varying"])

        # Empty-pipeline baseline case omits "—" cleanly and never invents "Baseline" / "Native"
        id_base = build_case_identity_display(c_base, siblings)
        self.assertEqual(id_base["distinguisher"], "")
        self.assertEqual(id_base["full_title"], "#10 Cyberpunk 2077 (Ultra)")
        self.assertNotIn("Baseline", id_base["full_title"])
        self.assertNotIn("Native", id_base["full_title"])
        self.assertFalse(any(p["text"] in ("Baseline", "Native") for p in id_base["pills"]))

    def test_hw_profile_study_empty_pipeline_varying_ram_leads_without_synthetic_baseline(self) -> None:
        c174 = _make_case(
            174,
            preset=None,
            app_version=None,
            vsync="OFF",
            mb="X870E Hero",
            ram="DDR5-4800 JEDEC",
            cpu_prof="Stock",
            gpu_prof="Stock",
            tech_stack=[],
        )
        c175 = _make_case(
            175,
            preset=None,
            app_version=None,
            vsync="OFF",
            mb="X870E Hero",
            ram="DDR5-6200 1:1 CL28",
            cpu_prof="Stock",
            gpu_prof="Stock",
            tech_stack=[],
        )
        id174 = build_case_identity_display(c174, [c174, c175])
        self.assertEqual(id174["distinguisher"], "RAM: DDR5-4800 JEDEC")
        self.assertEqual(id174["full_title"], "#174 Death Stranding 2 — RAM: DDR5-4800 JEDEC")
        self.assertEqual(id174["pills"][0]["text"], "RAM: DDR5-4800 JEDEC")
        self.assertEqual(id174["pills"][0]["category"], "hw_profile")
        self.assertTrue(id174["pills"][0]["is_varying"])
        # Constant domains retained after varying RAM pill
        const_texts = [p["text"] for p in id174["pills"] if not p["is_varying"]]
        self.assertIn("MB: X870E Hero", const_texts)
        self.assertIn("CPU: Stock", const_texts)
        self.assertIn("GPU: Stock", const_texts)
        self.assertNotIn("Baseline", id174["full_title"])
        self.assertNotIn("Native", id174["full_title"])
        self.assertFalse(any(p["text"] in ("Baseline", "Native") for p in id174["pills"]))

    def test_single_case_project_clean_fallbacks_and_no_trailing_separator(self) -> None:
        # 1. Pipeline fallback uses canonical multiplier (DLSS-FG X6, never DLSS-FG FIXED)
        lone_fg = _make_case(
            301,
            preset="Max Settings",
            vsync="OFF",
            tech_stack=_dlss_fg_reflex_versioned_stack(6),
        )
        id_fg = build_case_identity_display(lone_fg, None)
        self.assertEqual(id_fg["distinguisher"], "DLSS-FG X6")
        self.assertEqual(id_fg["full_title"], "#301 Death Stranding 2 (Max Settings) — DLSS-FG X6")
        self.assertNotIn("FIXED", format_case_short_label(lone_fg))
        self.assertIn("DLSS-FG X6", format_case_short_label(lone_fg))

        # 2. Empty pipeline with V-Sync falls back to canonical V-Sync label
        lone_vs = _make_case(
            302,
            preset=None,
            app_version=None,
            vsync="MAILBOX",
            vsync_prov="DRIVER",
            mb=None,
            ram=None,
            tech_stack=[],
        )
        id_vs = build_case_identity_display(lone_vs, [])
        self.assertEqual(id_vs["full_title"], "#302 Death Stranding 2 — V-Sync Mailbox (Driver)")

        # 3. Completely bare single case omits "—" cleanly
        bare = _make_case(
            303,
            preset=None,
            app_version=None,
            vsync=None,
            vrr=None,
            mb=None,
            ram=None,
            tech_stack=[],
        )
        id_bare = build_case_identity_display(bare, [bare])
        self.assertEqual(id_bare["distinguisher"], "")
        self.assertEqual(id_bare["full_title"], "#303 Death Stranding 2")
        self.assertFalse(id_bare["full_title"].endswith("—"))
        self.assertNotIn("Baseline", id_bare["full_title"])

    def test_within_preset_settings_and_scene_surface_as_varying(self) -> None:
        stack = _dlss_fg_reflex_versioned_stack(6, app_ver=None, preset=None)
        c1 = _make_case(
            401,
            preset="Max Settings",
            scene="Port Knot City",
            app_settings={"ambient_occlusion": "Ray Tracing", "shadows": "Max"},
            vsync="OFF",
            tech_stack=stack,
            mb=None,
            ram=None,
        )
        c2 = _make_case(
            402,
            preset="Max Settings",
            scene="Capital Knot City",
            app_settings={"ambient_occlusion": "Ray Tracing", "shadows": "Max"},
            setting_overrides={"ambient_occlusion": "High"},
            vsync="OFF",
            tech_stack=stack,
            mb=None,
            ram=None,
        )
        id2 = build_case_identity_display(c2, [c1, c2])
        self.assertEqual(id2["distinguisher"], "Capital Knot City · Ambient Occlusion: High")
        self.assertEqual(id2["pills"][0]["text"], "Capital Knot City")
        self.assertEqual(id2["pills"][0]["category"], "scene")
        self.assertTrue(id2["pills"][0]["is_varying"])
        self.assertEqual(id2["pills"][1]["text"], "Ambient Occlusion: High")
        self.assertEqual(id2["pills"][1]["category"], "app_settings")
        self.assertTrue(id2["pills"][1]["is_varying"])


class TestOverlayIdentityIntegration(unittest.TestCase):
    def test_overlay_payload_emits_unified_title_preset_and_structured_pills(self) -> None:
        cases = _ds2_six_case_matrix()
        c181 = next(c for c in cases if c["id"] == 181)

        title = build_overlay_case_title(c181, sibling_cases=cases)
        self.assertEqual(title, "#181 Death Stranding 2 (Very High) — V-Sync OFF")

        payload = build_overlay_state_payload(
            status="ARMED",
            visible=True,
            armed_tc=c181,
            sibling_cases=cases,
            run_count=2,
            target_runs=3,
        )
        self.assertEqual(payload["header"]["title"], "#181 Death Stranding 2 (Very High) — V-Sync OFF")
        pills = payload["pills"]
        self.assertGreaterEqual(len(pills), 6)

        # Varying sync pill leads at index 0
        self.assertEqual(pills[0]["text"], "V-Sync OFF")
        self.assertEqual(pills[0]["category"], "sync")
        self.assertEqual(pills[0]["tone"], "ll-tag-sync")
        self.assertTrue(pills[0]["is_varying"])
        self.assertTrue(pills[0]["bg"].startswith("#"))
        self.assertTrue(pills[0]["border"].startswith("#"))
        self.assertTrue(pills[0]["fg"].startswith("#"))

        # Constant factual pills retained, and Run X/Y appended last
        pill_texts = [p["text"] for p in pills]
        self.assertTrue(any("DLSS-FG X6" in t for t in pill_texts))
        self.assertIn("Reflex", pill_texts)
        self.assertIn("MB: X870E Hero", pill_texts)
        self.assertIn("RAM: DDR5-6200 CL28", pill_texts)
        self.assertIn("v1.10", pill_texts)
        self.assertEqual(pills[-1]["text"], "Run 2/3")
        self.assertEqual(pills[-1]["category"], "run_counter")

    def test_overlay_payload_graceful_fallback_for_minimal_legacy_case(self) -> None:
        minimal = {"id": 99, "app_title": "Legacy Game"}
        payload = build_overlay_state_payload(status="ARMED", visible=True, armed_tc=minimal)
        self.assertEqual(payload["header"]["title"], "#99 Legacy Game")
        self.assertEqual(payload["pills"], [])
        self.assertEqual(build_overlay_case_pills(None), [])

    def test_services_get_test_case_brief_with_siblings_feeds_overlay_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_ident_ov_") as td:
            db_path = Path(td) / "lab.db"
            prev_db = db.DB_PATH
            db.DB_PATH = db_path
            try:
                db.init_db(db_path)
                with db.get_connection(db_path) as conn:
                    proj_id = conn.execute(
                        "INSERT INTO project (name, ts_created, ts_last_modified) VALUES (?, datetime('now'), datetime('now'));",
                        ("DS2 Sync Study",),
                    ).lastrowid
                    app_id = conn.execute(
                        "INSERT INTO application (title, executable_name) VALUES (?, ?);",
                        ("Death Stranding 2", "ds2.exe"),
                    ).lastrowid
                    other_app_id = conn.execute(
                        "INSERT INTO application (title, executable_name) VALUES (?, ?);",
                        ("Other Game", "other.exe"),
                    ).lastrowid
                    preset_vh = conn.execute(
                        "INSERT INTO application_presets (application_id, name, settings_json) VALUES (?, ?, ?);",
                        (app_id, "Very High", '{"ambient_occlusion":"Very High"}'),
                    ).lastrowid
                    disp_id = conn.execute(
                        "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                        "VALUES ('OLED 540', 'OLED', 540, 2560, 1440, 'G-sync-compatible/Freesync');"
                    ).lastrowid
                    existing_fg = conn.execute(
                        "SELECT id FROM pipeline_technology WHERE name = 'DLSS-FG';"
                    ).fetchone()
                    if existing_fg is not None:
                        fg_tech_id = int(existing_fg["id"])
                    else:
                        fg_tech_id = conn.execute(
                            "INSERT INTO pipeline_technology (name, vendor, integration_layer, mechanism, stage_category, generates_frames) "
                            "VALUES ('DLSS-FG', 'NVIDIA', 'IN_GAME', 'AI_INTERP', 'frame_gen', 1);"
                        ).lastrowid
                    fg_cfg_id = conn.execute(
                        "INSERT INTO pipeline_tech_config (technology_id, mode, multiplier) VALUES (?, 'FIXED', 6);",
                        (fg_tech_id,),
                    ).lastrowid

                    c_off = conn.execute(
                        "INSERT INTO test_case (project_id, application_id, application_preset_id, display_id, "
                        "tested_refresh_rate_hz, tested_v_sync_condition, tested_v_sync_provider, tested_vrr_condition, tech_stack_key) "
                        "VALUES (?, ?, ?, ?, 540, 'OFF', NULL, 1, ?);",
                        (proj_id, app_id, preset_vh, disp_id, str(fg_cfg_id)),
                    ).lastrowid
                    c_mbx = conn.execute(
                        "INSERT INTO test_case (project_id, application_id, application_preset_id, display_id, "
                        "tested_refresh_rate_hz, tested_v_sync_condition, tested_v_sync_provider, tested_vrr_condition, tech_stack_key) "
                        "VALUES (?, ?, ?, ?, 540, 'MAILBOX', 'DRIVER', 1, ?);",
                        (proj_id, app_id, preset_vh, disp_id, str(fg_cfg_id)),
                    ).lastrowid
                    # Unrelated app in same project must NOT leak into siblings
                    conn.execute(
                        "INSERT INTO test_case (project_id, application_id, display_id, "
                        "tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition) "
                        "VALUES (?, ?, ?, 240, 'OFF', 1);",
                        (proj_id, other_app_id, disp_id),
                    )
                    for cid in (c_off, c_mbx):
                        conn.execute(
                            "INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order) VALUES (?, ?, 1);",
                            (cid, fg_cfg_id),
                        )
                    conn.commit()

                brief, siblings = services.get_test_case_brief_with_siblings(int(c_mbx))
                self.assertIsNotNone(brief)
                self.assertEqual([int(s["id"]) for s in siblings], [int(c_off), int(c_mbx)])

                payload = build_overlay_state_payload(
                    status="ARMED",
                    visible=True,
                    armed_tc=brief,
                    sibling_cases=siblings,
                )
                self.assertEqual(
                    payload["header"]["title"],
                    f"#{int(c_mbx)} Death Stranding 2 (Very High) — V-Sync Mailbox (Driver)",
                )
                self.assertEqual(payload["pills"][0]["text"], "V-Sync Mailbox (Driver)")
                self.assertTrue(payload["pills"][0]["is_varying"])
                self.assertTrue(any(p["text"] == "DLSS-FG X6" and not p["is_varying"] for p in payload["pills"]))
            finally:
                db.DB_PATH = prev_db


if __name__ == "__main__":
    unittest.main()
