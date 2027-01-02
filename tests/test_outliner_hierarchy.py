from __future__ import annotations

import unittest

from capture.watcher import CaptureSettings
from ui.colors import build_case_pill_specs
from ui.workbench_helpers import (
    DEFAULT_AUTO_LEVELS,
    OUTLINER_GROUP_DIMENSIONS,
    SUPPORTED_DIMENSIONS,
    build_outliner_tree,
    compute_outliner_min_width,
    compute_sibling_pill_plan,
    normalize_outliner_grouping,
    resolve_group_baseline,
)


def _make_case(
    cid: int,
    *,
    app: str = "Star Citizen (Ultra)",
    app_title: str | None = None,
    application_id: int | None = None,
    preset: str | None = None,
    app_settings: dict | None = None,
    setting_overrides: dict | None = None,
    cap: int | None = 158,
    cap_prov: str | None = "DRIVER",
    hz: float = 165.0,
    vrr: bool = True,
    vsync: str | None = None,
    vsync_prov: str | None = None,
    scene: str | None = "Nyx I Surface",
    cpu: str = "9800X3D",
    gpu: str = "RTX 5090",
    display: str = "LG OLED 240Hz",
    os_ver: str = "11",
    mb: str = "X870E Hero",
    ram: str = "DDR5-6200 CL28",
    cpu_prof: str = "PBO -20",
    gpu_prof: str = "Stock",
    no_profile: bool = False,
    tech: str = "DLSS-SR Quality",
    tech_stack: list[dict] | None = None,
    is_baseline: bool = False,
) -> dict:
    badges = (
        {}
        if no_profile
        else {
            "motherboard": mb,
            "ram": ram,
            "cpu": cpu_prof,
            "gpu": gpu_prof,
        }
    )
    summary = " · ".join(v for v in (mb, ram, cpu_prof, gpu_prof) if v) if not no_profile else ""
    if tech_stack is not None:
        eff_stack = list(tech_stack)
    elif tech and tech.strip().lower() not in ("", "none", "baseline"):
        eff_stack = [{"technology_name": tech, "generates_frames": 1, "mode": "ON"}]
    else:
        eff_stack = []
    tested_app = f"{app_title} ({preset})" if (app_title and preset) else (app_title or app)
    out: dict = {
        "id": cid,
        "tested_app": tested_app,
        "tested_framerate_cap": cap,
        "tested_framerate_cap_provider": cap_prov,
        "tested_refresh_rate_hz": hz,
        "tested_vrr_condition": vrr,
        "scene_name": scene,
        "system_cpu": cpu,
        "system_gpu": gpu,
        "display_model": display,
        "os_type": "Windows",
        "os_version": os_ver,
        "component_profile_badges": badges,
        "component_profiles_summary": summary,
        "resolved_profiles": {"domain_badges": badges, "summary_badge": summary, "interactions": []},
        "tech_stack": eff_stack,
        "tech_label": tech,
        "tested_frame_generation_tech": tech,
        "input_stimulus": "CLICK",
        "is_baseline": is_baseline,
    }
    if app_title is not None:
        out["app_title"] = app_title
    if application_id is not None:
        out["application_id"] = application_id
    if preset is not None:
        out["app_preset_name"] = preset
    if app_settings is not None:
        out["app_settings_json"] = dict(app_settings)
    if setting_overrides is not None:
        out["setting_overrides_json"] = dict(setting_overrides)
    if vsync is not None:
        out["tested_v_sync_condition"] = vsync
    if vsync_prov is not None:
        out["tested_v_sync_provider"] = vsync_prov
    return out


class TestOutlinerHierarchyAutoAndCustom(unittest.TestCase):
    def test_auto_mode_single_rig_single_profile_single_scene_stays_flat(self) -> None:
        cases = [
            _make_case(1, tech="Baseline"),
            _make_case(2, tech="DLSS-SR Quality"),
            _make_case(3, tech="DLSS-SR Performance"),
        ]
        tree = build_outliner_tree(cases, mode="auto")
        self.assertEqual(tree["max_group_depth"], 1)
        self.assertEqual(len(tree["roots"]), 1)
        root = tree["roots"][0]
        self.assertEqual(root["level_type"], "app_cap")
        self.assertEqual(root["depth"], 0)
        self.assertEqual(root["children"], [])
        self.assertEqual(root["case_ids"], [1, 2, 3])
        self.assertEqual(root["hoisted_dimensions"], frozenset({"app_cap"}))

    def test_auto_mode_single_rig_single_profile_multi_scene_materializes_app_then_scene(self) -> None:
        cases = [
            _make_case(10, scene="Nyx I Surface", tech="Baseline"),
            _make_case(11, scene="Nyx I Surface", tech="Smooth Motion"),
            _make_case(12, scene="Arena Commander - Free Flight", tech="Baseline"),
            _make_case(13, scene="Arena Commander - Free Flight", tech="Smooth Motion"),
        ]
        tree = build_outliner_tree(cases, mode="auto")
        self.assertEqual(tree["max_group_depth"], 2)
        self.assertEqual(len(tree["roots"]), 1)
        root = tree["roots"][0]
        self.assertEqual(root["level_type"], "app_cap")
        self.assertEqual(root["case_ids"], [10, 11, 12, 13])
        self.assertEqual(len(root["children"]), 2)
        sc0, sc1 = root["children"]
        self.assertEqual(sc0["level_type"], "scene")
        self.assertEqual(sc0["depth"], 1)
        self.assertEqual(sc0["label"], "Nyx I Surface")
        self.assertEqual(sc0["case_ids"], [10, 11])
        self.assertEqual(sc0["hoisted_dimensions"], frozenset({"app_cap", "scene"}))
        self.assertEqual(sc0["breadcrumb"], [root["label"], "Nyx I Surface"])
        self.assertEqual(sc0["breadcrumb_ids"], [root["node_id"], sc0["node_id"]])
        self.assertEqual(sc1["label"], "Arena Commander - Free Flight")
        self.assertEqual(sc1["case_ids"], [12, 13])

    def test_auto_mode_multi_rig_multi_scene_multi_profile_materializes_all_four_levels(self) -> None:
        cases = [
            _make_case(1, cpu="9800X3D", gpu="RTX 5090", scene="Hurston", ram="DDR5-6200 CL28", tech=""),
            _make_case(5, cpu="9800X3D", gpu="RTX 5090", scene="Hurston", ram="DDR5-6200 CL28", tech="Smooth Motion"),
            _make_case(2, cpu="9800X3D", gpu="RTX 5090", scene="Hurston", ram="DDR5-6400 CL30", tech=""),
            _make_case(3, cpu="9800X3D", gpu="RTX 5090", scene="Orison", ram="DDR5-6200 CL28", tech=""),
            _make_case(4, cpu="9950X3D", gpu="RTX 5090", scene="Hurston", ram="DDR5-6200 CL28", tech=""),
        ]
        tree = build_outliner_tree(cases, mode="auto")
        self.assertEqual(tree["max_group_depth"], 4)
        self.assertEqual([r["level_type"] for r in tree["roots"]], ["hw_config", "hw_config"])
        self.assertEqual(tree["roots"][0]["case_ids"], [1, 5, 2, 3])
        self.assertEqual(tree["roots"][1]["case_ids"], [4])

        # Depth 0 (hw_config) -> Depth 1 (app_cap) -> Depth 2 (scene) -> Depth 3 (hw_profile)
        app_node = tree["roots"][0]["children"][0]
        self.assertEqual(app_node["level_type"], "app_cap")
        self.assertEqual(app_node["depth"], 1)
        hurston_node = app_node["children"][0]
        self.assertEqual(hurston_node["level_type"], "scene")
        self.assertEqual(hurston_node["depth"], 2)
        self.assertEqual(len(hurston_node["children"]), 2)

        # Varying-domain HW profile diffing: MB/CPU/GPU are identical -> only RAM pill shown
        prof_a, prof_b = hurston_node["children"]
        self.assertEqual(prof_a["level_type"], "hw_profile")
        self.assertEqual(prof_a["depth"], 3)
        self.assertEqual(prof_a["label"], "RAM: DDR5-6200 CL28")
        self.assertEqual(prof_b["label"], "RAM: DDR5-6400 CL30")
        self.assertEqual([p["domain"] for p in prof_a["pills"]], ["ram"])
        # Full 4-domain summary retained in tooltip
        self.assertIn("MB: X870E Hero", prof_a["tooltip"])
        self.assertIn("CPU: PBO -20", prof_a["tooltip"])
        self.assertIn("GPU: Stock", prof_a["tooltip"])
        self.assertIn("RAM: DDR5-6200 CL28", prof_a["tooltip"])
        self.assertEqual(
            prof_a["hoisted_dimensions"],
            frozenset({"hw_config", "app_cap", "scene", "hw_profile"}),
        )

        # Second branch (Orison) has only 1 profile -> smart-collapses hw_profile cleanly
        orison_node = app_node["children"][1]
        self.assertEqual(orison_node["children"], [])
        self.assertEqual(orison_node["case_ids"], [3])

    def test_custom_mode_arbitrary_ordering_and_smart_collapse_toggle(self) -> None:
        cases = [
            _make_case(21, scene="Hurston", ram="DDR5-6200 CL28", tech=""),
            _make_case(24, scene="Hurston", ram="DDR5-6200 CL28", tech="Smooth Motion"),
            _make_case(22, scene="Orison", ram="DDR5-6200 CL28", tech=""),
            _make_case(23, scene="Hurston", ram="DDR5-6400 CL30", tech=""),
        ]

        # Custom order: hw_profile -> scene (Hurston has 2 cases so scene tier materializes)
        t_custom = build_outliner_tree(cases, mode="custom", custom_levels=["hw_profile", "scene"], smart_collapse=True)
        self.assertEqual(t_custom["max_group_depth"], 2)
        self.assertEqual([r["level_type"] for r in t_custom["roots"]], ["hw_profile", "hw_profile"])
        self.assertEqual(t_custom["roots"][0]["label"], "RAM: DDR5-6200 CL28")
        self.assertEqual([ch["label"] for ch in t_custom["roots"][0]["children"]], ["Hurston", "Orison"])
        # Second profile has only 1 scene -> collapsed when smart_collapse=True
        self.assertEqual(t_custom["roots"][1]["children"], [])
        self.assertEqual(t_custom["roots"][1]["case_ids"], [23])

        # With smart_collapse=False, single-value scene tier is explicitly preserved
        t_no_collapse = build_outliner_tree(
            cases, mode="custom", custom_levels=["hw_profile", "scene"], smart_collapse=False
        )
        self.assertEqual(len(t_no_collapse["roots"][1]["children"]), 1)
        self.assertEqual(t_no_collapse["roots"][1]["children"][0]["label"], "Hurston")

        # Single-value custom level with smart_collapse=True still guarantees at least one root group
        single_cases = [_make_case(30, scene="Hurston"), _make_case(31, scene="Hurston")]
        t_one = build_outliner_tree(single_cases, mode="custom", custom_levels=["scene"], smart_collapse=True)
        self.assertEqual(t_one["max_group_depth"], 1)
        self.assertEqual(len(t_one["roots"]), 1)
        self.assertEqual(t_one["roots"][0]["label"], "Hurston")
        self.assertEqual(t_one["roots"][0]["case_ids"], [30, 31])

        # Empty custom_levels falls back to ["app_cap"]
        cfg = normalize_outliner_grouping("custom", [], False)
        self.assertEqual(cfg["custom_levels"], ["app_cap"])
        self.assertFalse(cfg["smart_collapse"])

    def test_deterministic_node_ids_and_unassigned_defaults(self) -> None:
        cases = [
            _make_case(41, scene=None, no_profile=True),
            _make_case(42, scene="Hurston", ram="DDR5-6000", tech=""),
            _make_case(43, scene="Hurston", ram="DDR5-6000", tech="Smooth Motion"),
        ]
        t1 = build_outliner_tree(cases, mode="auto")
        t2 = build_outliner_tree(cases, mode="auto")
        self.assertEqual(list(t1["nodes_by_id"].keys()), list(t2["nodes_by_id"].keys()))
        scene_labels = [ch["label"] for ch in t1["roots"][0]["children"]]
        self.assertEqual(scene_labels, ["Unassigned Scene", "Hurston"])

    def test_singleton_split_guard_keeps_two_case_ram_comparison_flat_with_varying_pills(self) -> None:
        cases = [
            _make_case(
                174,
                app="Death Stranding 2",
                cap=None,
                scene=None,
                mb="X870E Hero",
                ram="DDR5-4800 JEDEC",
                cpu_prof="Stock",
                gpu_prof="Stock",
                tech="",
            ),
            _make_case(
                175,
                app="Death Stranding 2",
                cap=None,
                scene=None,
                mb="X870E Hero",
                ram="DDR5-6200 1:1 CL28 · FCLK 2200",
                cpu_prof="Stock",
                gpu_prof="Stock",
                tech="",
            ),
        ]
        tree = build_outliner_tree(cases, mode="auto")
        self.assertEqual(tree["max_group_depth"], 1)
        self.assertEqual(len(tree["roots"]), 1)
        root = tree["roots"][0]
        self.assertEqual(root["level_type"], "app_cap")
        self.assertEqual(root["children"], [])
        self.assertEqual(root["case_ids"], [174, 175])
        self.assertNotIn("hw_profile", root["hoisted_dimensions"])

        # Varying HW profile pills expose ONLY the differing RAM domain on each card
        vp = root["varying_hw_profile_pills"]
        self.assertEqual([p["text"] for p in vp[174]], ["RAM: DDR5-4800 JEDEC"])
        self.assertEqual([p["domain"] for p in vp[174]], ["ram"])
        self.assertEqual([p["text"] for p in vp[175]], ["RAM: DDR5-6200 1:1 CL28 · FCLK 2200"])
        self.assertEqual([p["domain"] for p in vp[175]], ["ram"])

        # Adding a 3rd case sharing DDR5-6200 (bucket sizes 1 & 2, max == 2) promotes hw_profile into sub-groups
        cases_3 = cases + [
            _make_case(
                176,
                app="Death Stranding 2",
                cap=None,
                scene=None,
                mb="X870E Hero",
                ram="DDR5-6200 1:1 CL28 · FCLK 2200",
                cpu_prof="Stock",
                gpu_prof="Stock",
                tech="DLSS-FG X2",
            )
        ]
        tree_3 = build_outliner_tree(cases_3, mode="auto")
        self.assertEqual(tree_3["max_group_depth"], 2)
        root_3 = tree_3["roots"][0]
        self.assertEqual([ch["level_type"] for ch in root_3["children"]], ["hw_profile", "hw_profile"])
        self.assertEqual([ch["label"] for ch in root_3["children"]], [
            "RAM: DDR5-4800 JEDEC",
            "RAM: DDR5-6200 1:1 CL28 · FCLK 2200",
        ])
        for ch in root_3["children"]:
            self.assertIn("hw_profile", ch["hoisted_dimensions"])
            self.assertEqual(ch["varying_hw_profile_pills"], {})

    def test_singleton_split_guard_preserves_mixed_scene_groups_and_custom_non_collapse(self) -> None:
        # Multi-scene Star Citizen mix: Nyx has 2 cases, Orison has 1 case -> max == 2 -> Scene sub-groups materialize
        sc_cases = [
            _make_case(61, scene="Nyx I Surface", tech=""),
            _make_case(62, scene="Nyx I Surface", tech="Smooth Motion"),
            _make_case(63, scene="Orison Rooftop", tech=""),
        ]
        tree_sc = build_outliner_tree(sc_cases, mode="auto")
        self.assertEqual(tree_sc["max_group_depth"], 2)
        self.assertEqual([ch["label"] for ch in tree_sc["roots"][0]["children"]], ["Nyx I Surface", "Orison Rooftop"])

        # Custom mode with smart_collapse=False explicitly allows 1-case sub-folders
        two_ram = [
            _make_case(174, app="Death Stranding 2", ram="DDR5-4800 JEDEC", tech=""),
            _make_case(175, app="Death Stranding 2", ram="DDR5-6200 1:1 CL28", tech=""),
        ]
        tree_custom_off = build_outliner_tree(
            two_ram,
            mode="custom",
            custom_levels=["app_cap", "hw_profile"],
            smart_collapse=False,
        )
        self.assertEqual(tree_custom_off["max_group_depth"], 2)
        self.assertEqual(len(tree_custom_off["roots"][0]["children"]), 2)

    def test_pill_hoisting_strips_scene_and_hw_profile_from_case_pills(self) -> None:
        tc = _make_case(50, scene="Nyx I Surface", ram="DDR5-6200 CL28", tech="Smooth Motion")
        pills_full = build_case_pill_specs(tc, dark_mode=True)
        texts_full = [p["text"] for p in pills_full]
        self.assertIn("Nyx I Surface", texts_full)
        self.assertIn("RAM: DDR5-6200 CL28", texts_full)

        pills_hoisted = build_case_pill_specs(
            tc,
            dark_mode=True,
            hoisted_dimensions=frozenset({"scene", "hw_profile"}),
        )
        texts_hoisted = [p["text"] for p in pills_hoisted]
        self.assertNotIn("Nyx I Surface", texts_hoisted)
        self.assertNotIn("RAM: DDR5-6200 CL28", texts_hoisted)
        self.assertFalse(any(p.get("group") == "hardware" for p in pills_hoisted))
        self.assertTrue(len(texts_hoisted) >= 1)


class TestOutlinerDepthWidthAndSettings(unittest.TestCase):
    def test_compute_outliner_min_width_monotonic_and_viewport_capped(self) -> None:
        w1 = compute_outliner_min_width(1, viewport_width=1920)
        w2 = compute_outliner_min_width(2, viewport_width=1920)
        w3 = compute_outliner_min_width(3, viewport_width=1920)
        w4 = compute_outliner_min_width(4, viewport_width=1920)

        self.assertEqual(w1["min_width_px"], 310)
        self.assertEqual(w2["min_width_px"], 326)
        self.assertEqual(w3["min_width_px"], 342)
        self.assertEqual(w4["min_width_px"], 358)
        self.assertTrue(w1["min_width_px"] < w2["min_width_px"] < w3["min_width_px"] < w4["min_width_px"])
        self.assertEqual(w3["auto_fit_px"], 342 + 48)

        # Narrow laptop (1366px * 0.38 = 519px -> still accommodates 358px comfortably)
        w4_laptop = compute_outliner_min_width(4, viewport_width=1366)
        self.assertEqual(w4_laptop["min_width_px"], 358)

        # Very narrow window (800px * 0.38 = 304px) -> capped below raw_floor (358) but >= hard_min_px (260)
        w4_narrow = compute_outliner_min_width(4, viewport_width=800)
        self.assertEqual(w4_narrow["min_width_px"], 304)
        self.assertGreaterEqual(w4_narrow["min_width_px"], 260)

        # Ultra-tiny window (500px * 0.38 = 190px) -> clamped cleanly at hard_min_px (260)
        w4_tiny = compute_outliner_min_width(4, viewport_width=500)
        self.assertEqual(w4_tiny["min_width_px"], 260)

    def test_capture_settings_persists_and_normalizes_outliner_grouping(self) -> None:
        s = CaptureSettings(
            outliner_group_mode="CUSTOM",
            outliner_custom_levels=["scene", "hw_profile", "scene", "invalid_dim"],
            outliner_smart_collapse=False,
        )
        self.assertEqual(s.outliner_group_mode, "custom")
        self.assertEqual(s.outliner_custom_levels, ["scene", "hw_profile"])
        self.assertFalse(s.outliner_smart_collapse)

        s_empty = CaptureSettings(outliner_group_mode="bogus", outliner_custom_levels=[])
        self.assertEqual(s_empty.outliner_group_mode, "auto")
        self.assertEqual(s_empty.outliner_custom_levels, ["app_cap"])
        self.assertEqual(DEFAULT_AUTO_LEVELS, ("hw_config", "app_cap", "preset", "scene", "hw_profile"))
        self.assertEqual(
            OUTLINER_GROUP_DIMENSIONS,
            ("hw_config", "app_cap", "preset", "sync", "scene", "hw_profile", "tech"),
        )
        self.assertEqual(SUPPORTED_DIMENSIONS, OUTLINER_GROUP_DIMENSIONS)

        s_preset_sync = CaptureSettings(
            outliner_group_mode="custom",
            outliner_custom_levels=["app_cap", "sync", "preset"],
        )
        self.assertEqual(s_preset_sync.outliner_custom_levels, ["app_cap", "sync", "preset"])

        # Legacy custom_levels (without preset/sync) continue to normalize cleanly
        s_legacy = CaptureSettings(
            outliner_group_mode="custom",
            outliner_custom_levels=["hw_config", "app_cap", "scene", "hw_profile"],
        )
        self.assertEqual(s_legacy.outliner_custom_levels, ["hw_config", "app_cap", "scene", "hw_profile"])


class TestMultiPresetAndGeneralizedVariancePills(unittest.TestCase):
    @staticmethod
    def _dlss_fg_reflex_stack(multiplier: int = 6) -> list[dict]:
        return [
            {
                "technology_name": "DLSS-FG",
                "vendor": "NVIDIA",
                "generates_frames": 1,
                "mode": "FIXED",
                "multiplier": multiplier,
            },
            {
                "technology_name": "Reflex",
                "vendor": "NVIDIA",
                "reduces_latency": 1,
                "generates_frames": 0,
                "mode": "ON",
            },
        ]

    def _death_stranding_2_cases(self) -> list[dict]:
        stack = self._dlss_fg_reflex_stack(6)
        specs = [
            (176, "Max Settings", {"ambient_occlusion": "Ray Tracing", "shadows": "Max"}, "OFF", None),
            (177, "Max Settings", {"ambient_occlusion": "Ray Tracing", "shadows": "Max"}, "TRIPLE_BUFFER", "DRIVER"),
            (178, "Max Settings", {"ambient_occlusion": "Ray Tracing", "shadows": "Max"}, "MAILBOX", "DRIVER"),
            (179, "Very High", {"ambient_occlusion": "Very High", "shadows": "Max"}, "OFF", None),
            (180, "Very High", {"ambient_occlusion": "Very High", "shadows": "Max"}, "TRIPLE_BUFFER", "DRIVER"),
            (181, "Very High", {"ambient_occlusion": "Very High", "shadows": "Max"}, "MAILBOX", "DRIVER"),
        ]
        return [
            _make_case(
                cid,
                application_id=42,
                app_title="Death Stranding 2",
                preset=preset,
                app_settings=settings,
                cap=0,
                cap_prov=None,
                hz=540.0,
                vrr=True,
                vsync=vsync,
                vsync_prov=vprov,
                scene=None,
                no_profile=True,
                tech="",
                tech_stack=stack,
            )
            for cid, preset, settings, vsync, vprov in specs
        ]

    def test_auto_mode_multi_preset_groups_under_one_app_with_preset_subgroups(self) -> None:
        cases = self._death_stranding_2_cases()
        tree = build_outliner_tree(cases, mode="auto")

        self.assertEqual(tree["max_group_depth"], 2)
        self.assertEqual(len(tree["roots"]), 1)
        root = tree["roots"][0]
        self.assertEqual(root["level_type"], "app_cap")
        self.assertEqual(root["label"], "Death Stranding 2 · Uncapped · 540Hz VRR ON")
        self.assertNotIn("(Max Settings)", root["label"])
        self.assertEqual(root["case_ids"], [176, 177, 178, 179, 180, 181])

        # Root shared_constants hoists DLSS-FG X6 + Reflex; root card_pills show Preset + V-Sync
        root_const_texts = [p["text"] for p in root["shared_constants"] if p["category"] == "pipeline"]
        self.assertEqual(root_const_texts, ["DLSS-FG X6", "Reflex"])
        self.assertEqual([p["text"] for p in root["card_pills"][176]], ["Max Settings", "V-Sync OFF"])
        self.assertEqual(
            [p["text"] for p in root["card_pills"][181]],
            ["Very High", "V-Sync Mailbox (Driver)"],
        )

        # Two preset sub-groups under Death Stranding 2
        self.assertEqual(len(root["children"]), 2)
        p_max, p_vh = root["children"]
        self.assertEqual(p_max["level_type"], "preset")
        self.assertEqual(p_max["label"], "Max Settings")
        self.assertEqual(p_max["case_ids"], [176, 177, 178])
        self.assertEqual(p_max["breadcrumb"], ["Death Stranding 2 · Uncapped · 540Hz VRR ON", "Max Settings"])
        self.assertIn("Ambient Occlusion: Ray Tracing", p_max["tooltip"])

        self.assertEqual(p_vh["level_type"], "preset")
        self.assertEqual(p_vh["label"], "Very High")
        self.assertEqual(p_vh["case_ids"], [179, 180, 181])
        self.assertIn("Ambient Occlusion: Very High", p_vh["tooltip"])

        # Inside Max Settings sub-group: V-Sync varies, DLSS-FG X6 & Reflex hoisted off child cards
        self.assertEqual([p["text"] for p in p_max["card_pills"][176]], ["V-Sync OFF"])
        self.assertEqual([p["text"] for p in p_max["card_pills"][177]], ["V-Sync Triple (Driver)"])
        self.assertEqual([p["text"] for p in p_max["card_pills"][178]], ["V-Sync Mailbox (Driver)"])
        self.assertEqual(
            [p["text"] for p in p_max["shared_constants"] if p["category"] == "pipeline"],
            ["DLSS-FG X6", "Reflex"],
        )

    def test_auto_mode_single_preset_collapses_and_keeps_inline_app_header(self) -> None:
        cases = [
            _make_case(
                1,
                application_id=10,
                app_title="Star Citizen",
                preset="Ultra",
                cap=158,
                cap_prov="DRIVER",
                hz=165.0,
                vrr=True,
                vsync="OFF",
                tech="",
                tech_stack=[],
            ),
            _make_case(
                2,
                application_id=10,
                app_title="Star Citizen",
                preset="Ultra",
                cap=158,
                cap_prov="DRIVER",
                hz=165.0,
                vrr=True,
                vsync="OFF",
                tech="DLSS-SR Quality",
            ),
        ]
        tree = build_outliner_tree(cases, mode="auto")
        self.assertEqual(tree["max_group_depth"], 1)
        self.assertEqual(len(tree["roots"]), 1)
        root = tree["roots"][0]
        self.assertEqual(root["label"], "Star Citizen (Ultra) · Cap 158 (DRIVER) · 165Hz VRR ON")
        self.assertEqual(root["children"], [])
        self.assertEqual(root["inline_preset"], "Ultra")
        # Preset is already inline on the app_cap header, so cards never repeat "Ultra"
        self.assertNotIn("Ultra", [p["text"] for p in root["card_pills"][2]])

    def test_auto_mode_two_presets_singleton_split_guard_places_preset_pills_on_cards(self) -> None:
        stack = self._dlss_fg_reflex_stack(6)
        cases = [
            _make_case(
                201,
                application_id=42,
                app_title="Death Stranding 2",
                preset="Max Settings",
                app_settings={"ambient_occlusion": "Ray Tracing"},
                cap=0,
                cap_prov=None,
                hz=540.0,
                vrr=True,
                vsync="OFF",
                scene=None,
                no_profile=True,
                tech="",
                tech_stack=stack,
            ),
            _make_case(
                202,
                application_id=42,
                app_title="Death Stranding 2",
                preset="Very High",
                app_settings={"ambient_occlusion": "Very High"},
                cap=0,
                cap_prov=None,
                hz=540.0,
                vrr=True,
                vsync="OFF",
                scene=None,
                no_profile=True,
                tech="",
                tech_stack=stack,
            ),
        ]
        tree = build_outliner_tree(cases, mode="auto")
        self.assertEqual(tree["max_group_depth"], 1)
        root = tree["roots"][0]
        self.assertEqual(root["children"], [])
        self.assertEqual(root["label"], "Death Stranding 2 · Uncapped · 540Hz VRR ON")
        self.assertEqual([p["text"] for p in root["card_pills"][201]], ["Max Settings"])
        self.assertEqual([p["category"] for p in root["card_pills"][201]], ["preset"])
        self.assertEqual([p["text"] for p in root["card_pills"][202]], ["Very High"])
        self.assertEqual(
            [p["text"] for p in root["shared_constants"] if p["category"] == "pipeline"],
            ["DLSS-FG X6", "Reflex"],
        )

    def test_custom_mode_sync_then_preset_reordering(self) -> None:
        cases = self._death_stranding_2_cases()
        tree = build_outliner_tree(
            cases,
            mode="custom",
            custom_levels=["app_cap", "sync", "preset"],
            smart_collapse=True,
        )
        self.assertEqual(tree["max_group_depth"], 3)
        root = tree["roots"][0]
        self.assertEqual(root["level_type"], "app_cap")
        sync_nodes = root["children"]
        self.assertEqual([n["level_type"] for n in sync_nodes], ["sync", "sync", "sync"])
        self.assertEqual(
            [n["label"] for n in sync_nodes],
            ["V-Sync OFF", "V-Sync Triple (Driver)", "V-Sync Mailbox (Driver)"],
        )
        for s_node in sync_nodes:
            self.assertEqual([ch["level_type"] for ch in s_node["children"]], ["preset", "preset"])
            self.assertEqual([ch["label"] for ch in s_node["children"]], ["Max Settings", "Very High"])

    def test_compute_sibling_pill_plan_vsync_hoists_constant_pipeline(self) -> None:
        cases = self._death_stranding_2_cases()[:3]  # 3 Max Settings cases varying on V-Sync
        plan = compute_sibling_pill_plan(cases, hoisted_dimensions=frozenset({"app_cap", "preset"}))
        self.assertEqual([p["text"] for p in plan["case_pills"][176]], ["V-Sync OFF"])
        self.assertEqual([p["text"] for p in plan["case_pills"][177]], ["V-Sync Triple (Driver)"])
        self.assertEqual([p["text"] for p in plan["case_pills"][178]], ["V-Sync Mailbox (Driver)"])
        for cid in (176, 177, 178):
            self.assertEqual([p["category"] for p in plan["case_pills"][cid]], ["sync"])
            texts = [p["text"] for p in plan["case_pills"][cid]]
            self.assertNotIn("DLSS-FG X6", texts)
            self.assertNotIn("Reflex", texts)
            self.assertNotIn("Ambient Occlusion: Ray Tracing", texts)

        const_texts = [p["text"] for p in plan["shared_constants"]]
        self.assertIn("DLSS-FG X6", const_texts)
        self.assertIn("Reflex", const_texts)

    def test_compute_sibling_pill_plan_partial_pipeline_variance_splits_by_slot(self) -> None:
        c1 = _make_case(
            301,
            app_title="Cyberpunk 2077",
            preset="Ultra",
            vsync="OFF",
            scene=None,
            no_profile=True,
            tech="",
            tech_stack=self._dlss_fg_reflex_stack(2),
        )
        c2 = _make_case(
            302,
            app_title="Cyberpunk 2077",
            preset="Ultra",
            vsync="OFF",
            scene=None,
            no_profile=True,
            tech="",
            tech_stack=self._dlss_fg_reflex_stack(4),
        )
        plan = compute_sibling_pill_plan([c1, c2], hoisted_dimensions=frozenset({"app_cap", "preset"}))
        self.assertEqual([p["text"] for p in plan["case_pills"][301]], ["DLSS-FG X2"])
        self.assertEqual([p["text"] for p in plan["case_pills"][302]], ["DLSS-FG X4"])
        pipe_consts = [p["text"] for p in plan["shared_constants"] if p["category"] == "pipeline"]
        self.assertEqual(pipe_consts, ["Reflex"])

    def test_compute_sibling_pill_plan_single_case_retains_factual_pills(self) -> None:
        lone = _make_case(
            401,
            app_title="Death Stranding 2",
            preset="Max Settings",
            vsync="MAILBOX",
            vsync_prov="DRIVER",
            scene=None,
            no_profile=True,
            tech="",
            tech_stack=self._dlss_fg_reflex_stack(6),
        )
        plan = compute_sibling_pill_plan([lone], hoisted_dimensions=frozenset({"app_cap", "preset"}))
        texts = [p["text"] for p in plan["case_pills"][401]]
        self.assertEqual(texts, ["DLSS-FG X6", "Reflex", "V-Sync Mailbox (Driver)"])
        self.assertEqual(plan["shared_constants"], [])

    def test_compute_sibling_pill_plan_app_settings_diff_within_same_preset_only(self) -> None:
        stack = self._dlss_fg_reflex_stack(6)
        c1 = _make_case(
            501,
            app_title="Death Stranding 2",
            preset="Max Settings",
            app_settings={"ambient_occlusion": "Ray Tracing", "shadows": "Max"},
            vsync="OFF",
            scene=None,
            no_profile=True,
            tech="",
            tech_stack=stack,
        )
        c2 = _make_case(
            502,
            app_title="Death Stranding 2",
            preset="Max Settings",
            app_settings={"ambient_occlusion": "Ray Tracing", "shadows": "Max"},
            setting_overrides={"ambient_occlusion": "High"},
            vsync="OFF",
            scene=None,
            no_profile=True,
            tech="",
            tech_stack=stack,
        )
        plan = compute_sibling_pill_plan([c1, c2], hoisted_dimensions=frozenset({"app_cap", "preset"}))
        self.assertEqual([p["text"] for p in plan["case_pills"][501]], ["Ambient Occlusion: Ray Tracing"])
        self.assertEqual([p["text"] for p in plan["case_pills"][502]], ["Ambient Occlusion: High"])
        self.assertEqual([p["category"] for p in plan["case_pills"][501]], ["app_settings"])
        # Constant setting (shadows: Max) is not emitted on cards
        self.assertNotIn("Shadows: Max", [p["text"] for p in plan["case_pills"][501]])

    def test_baseline_resolution_unaffected_by_constant_pill_hoisting(self) -> None:
        # 1) All 3 V-Sync siblings have non-empty pipeline (hoisted to shared_constants) -> no auto baseline
        vsync_cases = self._death_stranding_2_cases()[:3]
        plan = compute_sibling_pill_plan(vsync_cases, hoisted_dimensions=frozenset({"app_cap", "preset"}))
        self.assertEqual(
            [p["text"] for p in plan["shared_constants"] if p["category"] == "pipeline"],
            ["DLSS-FG X6", "Reflex"],
        )
        res_none = resolve_group_baseline(vsync_cases)
        self.assertIsNone(res_none["baseline_case_id"])
        self.assertEqual(res_none["source"], "none")
        self.assertEqual(res_none["reason"], "no_empty_pipeline")

        # 2) Explicit baseline on #176 resolves cleanly even when pipeline is hoisted
        vsync_cases[0]["is_baseline"] = True
        res_exp = resolve_group_baseline(vsync_cases)
        self.assertEqual(res_exp["baseline_case_id"], 176)
        self.assertEqual(res_exp["source"], "explicit")

        # 3) Sole empty-pipeline case still auto-resolves as baseline and emits no synthetic "Baseline" pill
        base_case = _make_case(
            601,
            app_title="Cyberpunk 2077",
            preset="Ultra",
            vsync="OFF",
            scene=None,
            no_profile=True,
            tech="",
            tech_stack=[],
        )
        fg_case = _make_case(
            602,
            app_title="Cyberpunk 2077",
            preset="Ultra",
            vsync="OFF",
            scene=None,
            no_profile=True,
            tech="",
            tech_stack=self._dlss_fg_reflex_stack(2),
        )
        res_auto = resolve_group_baseline([base_case, fg_case])
        self.assertEqual(res_auto["baseline_case_id"], 601)
        self.assertEqual(res_auto["source"], "auto")
        plan_auto = compute_sibling_pill_plan([base_case, fg_case], hoisted_dimensions=frozenset({"app_cap", "preset"}))
        self.assertEqual(plan_auto["case_pills"][601], [])
        self.assertEqual([p["text"] for p in plan_auto["case_pills"][602]], ["DLSS-FG X2", "Reflex"])

    def test_fps_cap_three_state_none_vs_zero_vs_numeric(self) -> None:
        # 1. Quick-captured / unspecified case (cap=None, vrr=None) omits "Uncapped" from app_cap header
        c_unspec = _make_case(
            701,
            application_id=99,
            app_title="Half-Life 2",
            cap=None,
            cap_prov=None,
            hz=165.0,
            vrr=None,  # type: ignore[arg-type]
            vsync=None,
            scene=None,
            no_profile=True,
            tech="",
            tech_stack=[],
        )
        c_unspec["tested_vrr_condition"] = None
        tree_unspec = build_outliner_tree([c_unspec], mode="auto")
        self.assertEqual(tree_unspec["roots"][0]["label"], "Half-Life 2 · 165Hz")
        self.assertNotIn("Uncapped", tree_unspec["roots"][0]["label"])

        # 2. Explicitly uncapped case (cap=0) renders "Uncapped"
        c_zero = _make_case(
            702,
            application_id=99,
            app_title="Half-Life 2",
            cap=0,
            cap_prov=None,
            hz=165.0,
            vrr=None,  # type: ignore[arg-type]
            vsync=None,
            scene=None,
            no_profile=True,
            tech="",
            tech_stack=[],
        )
        c_zero["tested_vrr_condition"] = None
        tree_zero = build_outliner_tree([c_zero], mode="auto")
        self.assertEqual(tree_zero["roots"][0]["label"], "Half-Life 2 · Uncapped · 165Hz")

        # 3. Numeric cap (cap=158) renders "Cap 158"
        c_num = _make_case(
            703,
            application_id=99,
            app_title="Half-Life 2",
            cap=158,
            cap_prov=None,
            hz=165.0,
            vrr=None,  # type: ignore[arg-type]
            vsync=None,
            scene=None,
            no_profile=True,
            tech="",
            tech_stack=[],
        )
        c_num["tested_vrr_condition"] = None
        tree_num = build_outliner_tree([c_num], mode="auto")
        self.assertEqual(tree_num["roots"][0]["label"], "Half-Life 2 · Cap 158 · 165Hz")

        # 4. Sibling pill diffing: None never emits "Uncapped"; 0 vs 158 diffs cleanly
        plan_none_vs_num = compute_sibling_pill_plan([c_unspec, c_num], hoisted_dimensions=frozenset())
        self.assertNotIn("Uncapped", [p["text"] for p in plan_none_vs_num["case_pills"][701]])
        self.assertIn("Cap 158", [p["text"] for p in plan_none_vs_num["case_pills"][703]])

        plan_zero_vs_num = compute_sibling_pill_plan([c_zero, c_num], hoisted_dimensions=frozenset())
        self.assertIn("Uncapped", [p["text"] for p in plan_zero_vs_num["case_pills"][702]])
        self.assertIn("Cap 158", [p["text"] for p in plan_zero_vs_num["case_pills"][703]])


if __name__ == "__main__":
    unittest.main()
