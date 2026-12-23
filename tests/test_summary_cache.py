from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import db
import services
from ui.chart_renderers import ChartConfig
from ui.chart_studio import (
    _preview_cache_key,
    _render_chart_svg_sync,
    restore_or_init_studio_session,
)


def _seed_cache_db(db_path: Path) -> dict[str, int]:
    db.init_db(db_path)
    with db.get_connection(db_path) as conn:
        proj_a = int(
            conn.execute(
                "INSERT INTO project (name, target_runs_per_case, min_valid_shots_per_run, ts_created, ts_last_modified) "
                "VALUES ('Proj A', 3, 5, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');"
            ).lastrowid
        )
        proj_b = int(
            conn.execute(
                "INSERT INTO project (name, target_runs_per_case, min_valid_shots_per_run, ts_created, ts_last_modified) "
                "VALUES ('Proj B', 3, 5, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');"
            ).lastrowid
        )
        app_id = int(
            conn.execute(
                "INSERT INTO application (title, executable_name, version) VALUES ('DemoApp', 'demo.exe', '1.0');"
            ).lastrowid
        )
        disp_id = int(
            conn.execute(
                "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                "VALUES ('OLED240', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');"
            ).lastrowid
        )
        case_a = int(
            conn.execute(
                "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, tested_v_sync_condition, "
                "tested_vrr_condition, input_stimulus, status) VALUES (?, ?, ?, 240, 'OFF', 1, 'CLICK', 'IN-PROGRESS');",
                (proj_a, app_id, disp_id),
            ).lastrowid
        )
        case_b = int(
            conn.execute(
                "INSERT INTO test_case (project_id, application_id, display_id, tested_refresh_rate_hz, tested_v_sync_condition, "
                "tested_vrr_condition, input_stimulus, status) VALUES (?, ?, ?, 240, 'OFF', 1, 'CLICK', 'IN-PROGRESS');",
                (proj_b, app_id, disp_id),
            ).lastrowid
        )
        run_a = int(
            conn.execute(
                "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Run 1', '2026-01-01T10:00:00Z');",
                (case_a,),
            ).lastrowid
        )
        run_b = int(
            conn.execute(
                "INSERT INTO test_run (test_case_id, title, run_timestamp) VALUES (?, 'Run 1', '2026-01-01T10:05:00Z');",
                (case_b,),
            ).lastrowid
        )
        cap_a = int(
            conn.execute(
                "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                "VALUES ('OSLTT', 'hash_a', 'run_a.csv', 'FILE_IMPORT', '2026-01-01T10:00:00Z');"
            ).lastrowid
        )
        cap_b = int(
            conn.execute(
                "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                "VALUES ('OSLTT', 'hash_b', 'run_b.csv', 'FILE_IMPORT', '2026-01-01T10:05:00Z');"
            ).lastrowid
        )
        conn.execute(
            "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T10:00:00Z');",
            (run_a, cap_a),
        )
        conn.execute(
            "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T10:05:00Z');",
            (run_b, cap_b),
        )
        sample_ids_a: list[int] = []
        for idx, ms in enumerate((15.0, 16.0, 17.0, 18.0, 40.0), start=1):
            sid = int(
                conn.execute(
                    "INSERT INTO sat_osltt_latency (capture_id, shot_number, click_time_ms, processing_latency_ms, "
                    "display_latency_ms, total_system_input_lag_ms, is_excluded) VALUES (?, ?, 1.0, 10.0, 4.0, ?, 0);",
                    (cap_a, idx, ms),
                ).lastrowid
            )
            sample_ids_a.append(sid)
        for idx, ms in enumerate((20.0, 21.0, 22.0), start=1):
            conn.execute(
                "INSERT INTO sat_osltt_latency (capture_id, shot_number, click_time_ms, processing_latency_ms, "
                "display_latency_ms, total_system_input_lag_ms, is_excluded) VALUES (?, ?, 1.0, 12.0, 5.0, ?, 0);",
                (cap_b, idx, ms),
            )
    return {
        "proj_a": proj_a,
        "proj_b": proj_b,
        "case_a": case_a,
        "case_b": case_b,
        "run_a": run_a,
        "cap_a": cap_a,
        "outlier_sample_id": sample_ids_a[-1],
    }


class TestSummaryCacheAndFastQueries(unittest.TestCase):
    def test_cache_hit_multi_project_coexistence_and_mutation_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "cache_test.db"
            ids = _seed_cache_db(db_path)
            services.invalidate_summary_cache()

            with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
                self.assertFalse(services.is_project_summary_cached(ids["proj_a"]))

                before_stats = services.get_summary_cache_stats()
                cases_1, om_1 = services.list_test_cases_with_stats(ids["proj_a"])
                after_cold = services.get_summary_cache_stats()
                self.assertEqual(after_cold["misses"], before_stats["misses"] + 1)
                self.assertEqual(after_cold["hits"], before_stats["hits"])
                self.assertTrue(services.is_project_summary_cached(ids["proj_a"]))
                self.assertEqual(cases_1[0]["stats"]["count"], 5)

                # Mutating caller's returned list/dict must not corrupt the cached copy
                cases_1[0]["tested_app"] = "MUTATED_BY_CALLER"
                cases_1.clear()

                # Second call must be a cache hit and skip sample loading completely
                with patch.object(services, "_load_project_latency_samples_fast", side_effect=AssertionError("Should hit cache")):
                    cases_2, om_2 = services.list_test_cases_with_stats(ids["proj_a"])

                after_warm = services.get_summary_cache_stats()
                self.assertEqual(after_warm["hits"], after_cold["hits"] + 1)
                self.assertEqual(cases_2[0]["stats"]["count"], 5)
                self.assertEqual(cases_2[0]["tested_app"], "DemoApp")
                self.assertEqual(om_2["cases_with_data"], om_1["cases_with_data"])

                # Loading sibling project B must NOT evict project A
                services.list_test_cases_with_stats(ids["proj_b"])
                self.assertTrue(services.is_project_summary_cached(ids["proj_a"]))
                self.assertTrue(services.is_project_summary_cached(ids["proj_b"]))

                # Excluding a sample via services must invalidate the cache automatically
                services.set_sample_excluded("OSLTT", ids["outlier_sample_id"], True)
                self.assertFalse(services.is_project_summary_cached(ids["proj_a"]))

                cases_3, _ = services.list_test_cases_with_stats(ids["proj_a"])
                self.assertEqual(cases_3[0]["stats"]["count"], 4)
                self.assertLess(cases_3[0]["stats"]["geomean"], cases_2[0]["stats"]["geomean"])
                self.assertTrue(services.is_project_summary_cached(ids["proj_a"]))

                # Adding a new sample via direct DB write must also invalidate the cache
                with db.get_connection(db_path) as conn:
                    conn.execute(
                        "INSERT INTO sat_osltt_latency (capture_id, shot_number, total_system_input_lag_ms, is_excluded) "
                        "VALUES (?, 6, 14.0, 0);",
                        (ids["cap_a"],),
                    )
                self.assertFalse(services.is_project_summary_cached(ids["proj_a"]))
                cases_4, _ = services.list_test_cases_with_stats(ids["proj_a"])
                self.assertEqual(cases_4[0]["stats"]["count"], 5)

                # Reference data & projects list caches invalidate on writes too
                projs_1 = services.list_projects()
                self.assertEqual(len(projs_1), 2)
                refs_1 = services.get_reference_data()
                self.assertEqual(len(refs_1["applications"]), 1)
                services.save_application({"title": "SecondGame", "executable_name": "game2.exe", "version": "2.0"})
                refs_2 = services.get_reference_data()
                self.assertEqual(len(refs_2["applications"]), 2)

                # Off-thread SVG renderer works cleanly on cached summaries
                svg_str, elapsed_ms = _render_chart_svg_sync(
                    ChartConfig(chart_type="bars", title="Cache Render Test", dark_mode=True),
                    cases_4,
                    cases_4,
                    refs_2,
                    len(cases_4),
                    3,
                    om_2,
                )
                self.assertIn("<svg", svg_str)
                self.assertGreater(elapsed_ms, 0.0)

    def test_fast_sample_loader_matches_view_exact_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "parity.db"
            ids = _seed_cache_db(db_path)
            with db.get_connection(db_path) as conn:
                # Also seed PM and CFX latency rows on run_a
                pm_cap = int(
                    conn.execute(
                        "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                        "VALUES ('PRESENTMON', 'pm_h', 'pm.csv', 'FILE_IMPORT', '2026-01-01T10:00:00Z');"
                    ).lastrowid
                )
                cfx_cap = int(
                    conn.execute(
                        "INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at) "
                        "VALUES ('CAPFRAMEX', 'cfx_h', 'cfx.json', 'FILE_IMPORT', '2026-01-01T10:00:00Z');"
                    ).lastrowid
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                    (ids["run_a"], pm_cap),
                )
                conn.execute(
                    "INSERT INTO lnk_run_capture (test_run_id, capture_id, linked_at) VALUES (?, ?, '2026-01-01T10:00:00Z');",
                    (ids["run_a"], cfx_cap),
                )
                db.write_pm_frame_series(
                    conn,
                    pm_cap,
                    {
                        "frame_idx": [1, 2],
                        "pc_latency_ms": [11.5, 99.0],
                        "click_to_photon_ms": [12.0, None],
                        "all_input_to_photon_ms": [None, None],
                        "instrumented_latency_ms": [9.5, None],
                        "is_excluded": [0, 1],
                    },
                )
                db.write_cfx_frame_series(
                    conn,
                    cfx_cap,
                    {
                        "frame_idx": [1],
                        "pc_latency_ms": [11.8],
                        "is_excluded": [0],
                    },
                )

                fast = services._load_project_latency_samples_fast(conn, ids["proj_a"])

                # Verify OSLTT relational view parity + exact compressed PM & CFX sample parity
                view_map: dict[int, dict[str, dict[int, list[float]]]] = {}
                for row in conn.execute(
                    """
                    SELECT tr.test_case_id, s.test_run_id, s.source_metric, s.latency_ms
                    FROM vw_run_latency_samples s
                    JOIN test_run tr ON tr.id = s.test_run_id
                    JOIN test_case tc ON tc.id = tr.test_case_id
                    WHERE tc.project_id = ?
                      AND s.is_excluded = 0
                      AND s.latency_stage IN ('END_TO_END', 'PC_LATENCY', 'GAME_RENDER_LATENCY')
                    ORDER BY tr.test_case_id ASC, s.test_run_id ASC, s.sample_index ASC;
                    """,
                    (ids["proj_a"],),
                ):
                    view_map.setdefault(int(row["test_case_id"]), {}).setdefault(
                        str(row["source_metric"]), {}
                    ).setdefault(int(row["test_run_id"]), []).append(float(row["latency_ms"]))

                # Add expected valid compressed PM & CFX samples (frame 2 excluded)
                case_a_map = view_map.setdefault(ids["case_a"], {})
                case_a_map["PM_PC_LATENCY"] = {ids["run_a"]: [11.5]}
                case_a_map["PM_CLICK_TO_PHOTON"] = {ids["run_a"]: [12.0]}
                case_a_map["PM_INSTRUMENTED"] = {ids["run_a"]: [9.5]}
                case_a_map["CFX_PC_LATENCY"] = {ids["run_a"]: [11.8]}

                fast_plain = {
                    cid: {m: dict(rmap) for m, rmap in mmap.items()}
                    for cid, mmap in fast.items()
                }
                self.assertEqual(set(fast_plain.keys()), set(view_map.keys()))
                for cid in view_map:
                    self.assertEqual(set(fast_plain[cid].keys()), set(view_map[cid].keys()))
                    for m_k in view_map[cid]:
                        self.assertEqual(set(fast_plain[cid][m_k].keys()), set(view_map[cid][m_k].keys()))
                        for rid in view_map[cid][m_k]:
                            np.testing.assert_allclose(
                                fast_plain[cid][m_k][rid], view_map[cid][m_k][rid], rtol=1e-5, atol=1e-5
                            )

            # Verify external raw sqlite3 write also changes file/WAL stat token
            with closing(sqlite3.connect(db_path)) as ext_conn:
                ext_conn.execute("UPDATE project SET name = 'ExtRenamed' WHERE id = ?;", (ids["proj_a"],))
                ext_conn.commit()
            with db.get_connection(db_path) as conn:
                self.assertEqual(
                    conn.execute("SELECT name FROM project WHERE id = ?;", (ids["proj_a"],)).fetchone()["name"],
                    "ExtRenamed",
                )

    def test_chart_studio_session_persistence_and_svg_cache_key(self) -> None:
        proj = {"id": 6, "name": "LS 3.3.0 Release"}
        measured = [
            {
                "id": 10,
                "tested_app": "Aperture Grille BtW",
                "fg_technology": None,
                "stats": {"count": 30, "geomean": 11.36},
                "avg_disp_ms": 16.66,
                "avg_gpu_power_w": 95.0,
            },
            {
                "id": 11,
                "tested_app": "Aperture Grille BtW",
                "fg_technology": "LSFG",
                "fg_app_version": "3.3.0",
                "fg_model_version": "4.0",
                "fg_mode": "FIXED",
                "fg_multiplier": 4.0,
                "stats": {"count": 30, "geomean": 21.40},
                "avg_disp_ms": 4.16,
                "avg_gpu_power_w": 128.0,
            },
        ]
        avail_facets = {"app": ["Aperture Grille BtW"], "fg_tech": ["LSFG"]}
        session_store: dict = {}

        # 1. Initial visit
        cfg1, ui1 = restore_or_init_studio_session(
            session_store, proj, measured, {}, avail_facets, dark_mode=True, ui_density="comfortable"
        )
        cfg1.chart_type = "scaling"
        cfg1.y_min = 1.0
        cfg1.y_max = 65.0
        cfg1.title = "Custom Scaling Title"
        cfg1.dark_mode = False
        cfg1.pill_groups.discard("app_settings")
        ui1["filters"]["app"].add("Aperture Grille BtW")
        ui1["excluded_ids"].add(10)
        key_before = _preview_cache_key(cfg1, measured)

        # 2. Switch away to Workbench and come back -> exact state & SVG key preserved
        cfg2, ui2 = restore_or_init_studio_session(
            session_store, proj, measured, {}, avail_facets, dark_mode=True, ui_density="comfortable"
        )
        self.assertIs(cfg2, cfg1)
        self.assertEqual(cfg2.chart_type, "scaling")
        self.assertEqual((cfg2.y_min, cfg2.y_max), (1.0, 65.0))
        self.assertEqual(cfg2.title, "Custom Scaling Title")
        self.assertFalse(cfg2.dark_mode)  # Preserves user's chosen Chart Theme
        self.assertNotIn("app_settings", cfg2.pill_groups)
        self.assertEqual(ui2["filters"]["app"], {"Aperture Grille BtW"})
        self.assertEqual(ui2["excluded_ids"], {10})
        self.assertEqual(_preview_cache_key(cfg2, measured), key_before)

        # 3. If a sample changes while in Workbench, SVG key invalidates while settings remain intact
        updated_measured = [dict(measured[0]), {**measured[1], "stats": {"count": 31, "geomean": 20.95}}]
        self.assertNotEqual(_preview_cache_key(cfg2, updated_measured), key_before)

        # 4. Explicit "Send to Chart Studio" handoff overrides focus & clears conflicting filters, keeping template
        cfg3, ui3 = restore_or_init_studio_session(
            session_store,
            proj,
            updated_measured,
            {},
            avail_facets,
            initial_excluded_ids={11},
        )
        self.assertEqual(cfg3.chart_type, "scaling")
        self.assertEqual(ui3["excluded_ids"], {11})
        self.assertEqual(ui3["filters"]["app"], set())

    def test_auto_chart_title_updates_with_metrics_and_respects_custom_title(self) -> None:
        from ui.chart_renderers import ChartConfig
        from ui.chart_studio import build_default_chart_title, restore_or_init_studio_session

        proj_name = "Lossless Scaling 3.3.0 Release"
        self.assertEqual(
            build_default_chart_title(proj_name, ChartConfig(chart_type="bars", metric="geomean")),
            "Lossless Scaling 3.3.0 Release — Latency Comparison",
        )
        self.assertEqual(
            build_default_chart_title(
                proj_name, ChartConfig(chart_type="bars", metric="geomean", latency_stage="PC_LATENCY")
            ),
            "Lossless Scaling 3.3.0 Release — PC Latency Comparison",
        )
        self.assertEqual(
            build_default_chart_title(
                proj_name, ChartConfig(chart_type="vbars", metric="geomean", overlay_metric="gpu_clock_mhz")
            ),
            "Lossless Scaling 3.3.0 Release — Latency & GPU Clock",
        )
        self.assertEqual(
            build_default_chart_title(proj_name, ChartConfig(chart_type="scaling", metric="gpu_work_index_pct")),
            "Lossless Scaling 3.3.0 Release — GPU Work Index Scaling",
        )
        self.assertEqual(
            build_default_chart_title(proj_name, ChartConfig(chart_type="scaling_bands", metric="gpu_load_pct")),
            "Lossless Scaling 3.3.0 Release — GPU Load Scaling (95% CI Bands)",
        )
        self.assertEqual(
            build_default_chart_title(proj_name, ChartConfig(chart_type="range", metric="geomean")),
            "Lossless Scaling 3.3.0 Release — Latency Distribution",
        )
        self.assertEqual(
            build_default_chart_title(
                proj_name, ChartConfig(chart_type="waterfall", waterfall_layout="stepped")
            ),
            "Lossless Scaling 3.3.0 Release — Pipeline Waterfall",
        )
        self.assertEqual(
            build_default_chart_title(
                proj_name,
                ChartConfig(
                    chart_type="pareto",
                    pareto_x_metric="effective_fps",
                    pareto_y_metric="gpu_work_index_pct",
                ),
            ),
            "Lossless Scaling 3.3.0 Release — GPU Work Index vs. Effective FPS Pareto Frontier",
        )

        # Handoff to a different chart type updates the title when not customized,
        # and preserves it when title_is_custom is True.
        proj = {"id": 9, "name": proj_name}
        measured = [
            {"id": 1, "tested_app": "AppA", "stats": {"count": 10, "geomean": 15.0}},
        ]
        store: dict = {}
        cfg, ui_st = restore_or_init_studio_session(store, proj, measured, {}, {})
        self.assertFalse(ui_st["title_is_custom"])
        self.assertEqual(cfg.title, "Lossless Scaling 3.3.0 Release — Latency Comparison")

        cfg, ui_st = restore_or_init_studio_session(store, proj, measured, {}, {}, initial_chart_type="pareto")
        self.assertEqual(cfg.title, "Lossless Scaling 3.3.0 Release — Latency vs. Effective FPS Pareto Frontier")

        cfg.title = "My Custom Headline"
        ui_st["title_is_custom"] = True
        cfg, ui_st = restore_or_init_studio_session(store, proj, measured, {}, {}, initial_chart_type="scaling")
        self.assertEqual(cfg.title, "My Custom Headline")


if __name__ == "__main__":
    unittest.main()
