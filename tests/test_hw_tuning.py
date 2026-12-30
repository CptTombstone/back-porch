from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from analysis.case_matrix import (
    apply_bulk_patch,
    build_bulk_patch,
    generate_matrix_permutations,
    summarize_group_fields,
)
from analysis.invariants import analyze_case_invariants
from analysis.protocol import (
    compute_step_transition,
    discover_varying_queue_factors,
    extract_case_factor_value,
    format_queue_step_label,
    generate_split_plot_order,
)
from capture.hw_snapshot import (
    build_component_profiles_from_snapshot,
    build_hardware_snapshot,
    format_component_profile_badge,
    resolve_effective_profiles,
    verify_profiles_against_snapshot,
)
from capture.overlay_client import build_hw_tuning_mismatch_banner
from capture.watcher import CaptureManager
import db
from db_merge import export_project_bundle, merge_database
import services


def _make_snapshot(
    *,
    ram_mts: int = 6200,
    mclk: float | None = 3100.0,
    uclk: float | None = 3100.0,
    fclk: float | None = 2200.0,
    bclk: float | None = 104.0,
    bios: str | None = "3205",
    timings: tuple[int, int, int, int] | None = (28, 36, 30, 48),
    trc: int | None = 78,
    trfc: int | None = 372,
    cr: int | None = 1,
    ppt_w: float | None = None,
) -> dict:
    sm = {
        "available": True,
        "cpu_version": "AMD Ryzen 7 9800X3D",
        "board_manufacturer": "ASUSTeK COMPUTER INC.",
        "board_product": "ROG CROSSHAIR X870E HERO",
        "bios_version": bios,
        "memory_type": "DDR5",
        "dimm_count": 2,
        "total_ram_gb": 64,
        "configured_ram_mts": ram_mts,
        "dimms": [
            {
                "device_locator": "DIMM_A2",
                "manufacturer": "G.Skill",
                "part_number": "F5-6000J2836G32G",
                "capacity_gb": 32,
                "rated_mts": 4800,
                "configured_mts": ram_mts,
                "memory_type": "DDR5",
            },
            {
                "device_locator": "DIMM_B2",
                "manufacturer": "G.Skill",
                "part_number": "F5-6000J2836G32G",
                "capacity_gb": 32,
                "rated_mts": 4800,
                "configured_mts": ram_mts,
                "memory_type": "DDR5",
            },
        ],
    }
    tn: dict | None = None
    if any(v is not None for v in (mclk, uclk, fclk, bclk, timings, ppt_w)):
        ratio = None
        if mclk and uclk:
            if abs(uclk - mclk) <= 25.0:
                ratio = "1:1"
            elif abs(uclk - mclk / 2.0) <= 25.0:
                ratio = "1:2"
        tn = {
            "available": True,
            "mclk_mhz": mclk,
            "uclk_mhz": uclk,
            "fclk_mhz": fclk,
            "bclk_mhz": bclk,
            "uclk_mclk_ratio": ratio,
            "tcl": timings[0] if timings else None,
            "trcd": timings[1] if timings else None,
            "trp": timings[2] if timings else None,
            "tras": timings[3] if timings else None,
            "trc": trc,
            "trfc": trfc,
            "command_rate": cr,
            "cpu_ppt_limit_w": ppt_w,
        }
    return build_hardware_snapshot(sm, tn, created_at="2026-12-29T18:00:00+00:00")


def _seed_minimal_env(db_path: Path) -> dict[str, int]:
    db.init_db(db_path)
    now = "2026-12-29T18:00:00+00:00"
    with db.get_connection(db_path) as conn:
        pid = int(
            conn.execute(
                "INSERT INTO project (name, primary_domain, ts_created, ts_last_modified) VALUES ('4-Domain Vault Test', 'framerate', ?, ?);",
                (now, now),
            ).lastrowid
        )
        app_id = int(
            conn.execute(
                "INSERT INTO application (title, executable_name) VALUES ('Cyberpunk 2077', 'Cyberpunk2077.exe');"
            ).lastrowid
        )
        disp_id = int(
            conn.execute(
                "INSERT INTO display (model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                "VALUES ('OLED 240', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');"
            ).lastrowid
        )
        sp_id = int(
            conn.execute(
                "INSERT INTO system_profile (cpu, gpu, ram) VALUES ('Ryzen 7 9800X3D', 'RTX 5090', '64GB DDR5');"
            ).lastrowid
        )
        os_id = int(
            conn.execute(
                "INSERT INTO operating_system (type, version) VALUES ('Windows', '11 24H2');"
            ).lastrowid
        )
    return {
        "project_id": pid,
        "app_id": app_id,
        "display_id": disp_id,
        "system_profile_id": sp_id,
        "os_id": os_id,
    }


class TestBusinessVaultPhysicsAndSnapshotSeeding(unittest.TestCase):
    def test_bclk_hashing_stability_and_summary_label(self) -> None:
        s1 = _make_snapshot(bclk=104.01)
        s2 = _make_snapshot(bclk=103.98)
        s_stock = _make_snapshot(bclk=100.0)
        self.assertEqual(s1["snapshot_hash"], s2["snapshot_hash"])
        self.assertNotEqual(s1["snapshot_hash"], s_stock["snapshot_hash"])
        self.assertIn("BCLK 104", s1["summary_label"])
        self.assertNotIn("BCLK", s_stock["summary_label"])

    def test_resolve_effective_profiles_async_eclk_vs_sync_bclk_vs_stock(self) -> None:
        # 1. Async eCLK 104 MHz + DDR5-6200 (MCLK 3100, 1:1, FCLK 2200) -> RAM/IMC unscaled, CPU scaled 1.04
        mb_async = {
            "id": 1,
            "domain": "motherboard",
            "name": "BIOS 3205 · eCLK 104",
            "satellite": {"bios_version": "3205", "bclk_mhz": 104.0, "bclk_mode": "async_eclk"},
        }
        ram_6200 = {
            "id": 2,
            "domain": "ram",
            "name": "DDR5-6200 CL28",
            "satellite": {
                "ram_mts": 6200,
                "mclk_mhz": 3100.0,
                "uclk_mclk_ratio": "1:1",
                "fclk_mhz": 2200.0,
                "primary_timings": "28-36-30-48",
            },
        }
        res_async = resolve_effective_profiles({"motherboard": mb_async, "ram": ram_6200})
        self.assertEqual(res_async["effective"]["ram_mts"], 6200)
        self.assertEqual(res_async["effective"]["mclk_mhz"], 3100.0)
        self.assertEqual(res_async["effective"]["uclk_mhz"], 3100.0)
        self.assertEqual(res_async["effective"]["fclk_mhz"], 2200.0)
        self.assertAlmostEqual(res_async["cpu_clock_scale"], 1.04, places=4)
        self.assertTrue(any("Async eCLK" in s and "unscaled" in s for s in res_async["interactions"]))

        # 2. Sync BCLK 102 MHz + DDR5-6000 (MCLK 3000, 1:1, FCLK 2000) -> scaled +2%
        mb_sync = {
            "id": 3,
            "domain": "motherboard",
            "name": "BIOS 3205 · Sync BCLK 102",
            "satellite": {"bios_version": "3205", "bclk_mhz": 102.0, "bclk_mode": "sync"},
        }
        ram_6000 = {
            "id": 4,
            "domain": "ram",
            "name": "DDR5-6000 1:1",
            "satellite": {
                "ram_mts": 6000,
                "mclk_mhz": 3000.0,
                "uclk_mclk_ratio": "1:1",
                "fclk_mhz": 2000.0,
            },
        }
        res_sync = resolve_effective_profiles({"motherboard": mb_sync, "ram": ram_6000})
        self.assertEqual(res_sync["effective"]["ram_mts"], 6120)
        self.assertEqual(res_sync["effective"]["mclk_mhz"], 3060.0)
        self.assertEqual(res_sync["effective"]["uclk_mhz"], 3060.0)
        self.assertEqual(res_sync["effective"]["fclk_mhz"], 2040.0)
        self.assertAlmostEqual(res_sync["cpu_clock_scale"], 1.02, places=4)
        self.assertTrue(any("Sync BCLK" in s and "6120" in s and "2040" in s for s in res_sync["interactions"]))

        # 3. Explicit Stock / JEDEC baseline vs untracked (empty dict)
        res_stock = resolve_effective_profiles(
            {
                "ram": {"id": 5, "domain": "ram", "name": "JEDEC 4800", "satellite": {"ram_mts": 4800}},
                "cpu": {"id": 6, "domain": "cpu", "name": "Stock", "satellite": {"pbo_mode": "Stock"}},
            }
        )
        self.assertEqual(res_stock["domain_badges"]["ram"], "JEDEC 4800")
        self.assertEqual(res_stock["domain_badges"]["cpu"], "Stock")
        self.assertEqual(res_stock["cpu_clock_scale"], 1.0)
        self.assertEqual(res_stock["interactions"], [])

        res_empty = resolve_effective_profiles({})
        self.assertEqual(res_empty["domain_badges"], {})
        self.assertEqual(res_empty["summary_badge"], "")

    def test_build_component_profiles_from_snapshot_autodetects_async_and_sync_bclk(self) -> None:
        # Case A: HW #d8baf45a-style Async eCLK (BCLK 104, SMBIOS 6200, MCLK 3100, FCLK 2200)
        snap_async = _make_snapshot(ram_mts=6200, mclk=3100.0, uclk=3100.0, fclk=2200.0, bclk=104.0, bios="3205")
        extracted_a = build_component_profiles_from_snapshot(snap_async)
        self.assertIn("motherboard", extracted_a)
        self.assertIn("ram", extracted_a)
        self.assertEqual(extracted_a["motherboard"]["satellite"]["bios_version"], "3205")
        self.assertEqual(extracted_a["motherboard"]["satellite"]["bclk_mhz"], 104.0)
        self.assertEqual(extracted_a["motherboard"]["satellite"]["bclk_mode"], "async_eclk")
        self.assertEqual(extracted_a["ram"]["satellite"]["ram_mts"], 6200)
        self.assertEqual(extracted_a["ram"]["satellite"]["mclk_mhz"], 3100.0)
        self.assertEqual(extracted_a["ram"]["satellite"]["fclk_mhz"], 2200.0)
        self.assertEqual(extracted_a["ram"]["satellite"]["primary_timings"], "28-36-30-48")
        self.assertEqual(extracted_a["ram"]["satellite"]["secondary_timings"], "tRC 78 · tRFC 372 · 1T")

        # Case B: Sync BCLK (BCLK 102, SMBIOS 6000, observed MCLK 3060, observed FCLK 2040 -> recovers nominal 3000 / 2000)
        snap_sync = _make_snapshot(ram_mts=6000, mclk=3060.0, uclk=3060.0, fclk=2040.0, bclk=102.0, bios="3205")
        extracted_s = build_component_profiles_from_snapshot(snap_sync)
        self.assertEqual(extracted_s["motherboard"]["satellite"]["bclk_mode"], "sync")
        self.assertEqual(extracted_s["ram"]["satellite"]["ram_mts"], 6000)
        self.assertEqual(extracted_s["ram"]["satellite"]["mclk_mhz"], 3000.0)
        self.assertEqual(extracted_s["ram"]["satellite"]["fclk_mhz"], 2000.0)


class TestPerDomainSnapshotVerification(unittest.TestCase):
    def test_zero_false_positives_on_async_eclk_and_sync_bclk(self) -> None:
        # 1. Async eCLK 104 + DDR5-6200 -> exact match
        linked_async = {
            "motherboard": {
                "id": 1,
                "name": "BIOS 3205 · eCLK 104",
                "satellite": {"bios_version": "3205", "bclk_mhz": 104.0, "bclk_mode": "async_eclk"},
            },
            "ram": {
                "id": 2,
                "name": "DDR5-6200 CL28",
                "satellite": {
                    "ram_mts": 6200,
                    "mclk_mhz": 3100.0,
                    "uclk_mclk_ratio": "1:1",
                    "fclk_mhz": 2200.0,
                    "primary_timings": "CL28-36-30-48",
                },
            },
        }
        obs_async = _make_snapshot(ram_mts=6200, mclk=3100.0, uclk=3100.0, fclk=2200.0, bclk=104.02, bios="3205")
        res_a = verify_profiles_against_snapshot(linked_async, obs_async)
        self.assertEqual(res_a["status"], "match")
        self.assertEqual(res_a["mismatches"], [])
        self.assertEqual(res_a["per_domain"]["motherboard"]["status"], "match")
        self.assertEqual(res_a["per_domain"]["ram"]["status"], "match")
        self.assertIn("MB \u2713", res_a["domain_chips"])
        self.assertIn("RAM \u2713", res_a["domain_chips"])

        # 2. Sync BCLK 102 + DDR5-6000 -> expects SMBIOS 6000 & HWiNFO MCLK 3060 / FCLK 2040 -> ZERO false mismatches!
        linked_sync = {
            "motherboard": {
                "id": 3,
                "name": "BIOS 3205 · Sync 102",
                "satellite": {"bios_version": "3205", "bclk_mhz": 102.0, "bclk_mode": "sync"},
            },
            "ram": {
                "id": 4,
                "name": "DDR5-6000 1:1",
                "satellite": {
                    "ram_mts": 6000,
                    "mclk_mhz": 3000.0,
                    "uclk_mclk_ratio": "1:1",
                    "fclk_mhz": 2000.0,
                },
            },
        }
        obs_sync = _make_snapshot(ram_mts=6000, mclk=3060.0, uclk=3060.0, fclk=2040.0, bclk=102.0, bios="3205")
        res_s = verify_profiles_against_snapshot(linked_sync, obs_sync)
        self.assertEqual(res_s["status"], "match")
        self.assertEqual(res_s["mismatches"], [])

    def test_mismatches_and_honest_manual_cpu_gpu_unverifiable(self) -> None:
        linked = {
            "motherboard": {
                "id": 1,
                "name": "BIOS 3205 · eCLK 104",
                "satellite": {"bios_version": "3205", "bclk_mhz": 104.0, "bclk_mode": "async_eclk"},
            },
            "ram": {
                "id": 2,
                "name": "DDR5-6200 1:1",
                "satellite": {"ram_mts": 6200, "uclk_mclk_ratio": "1:1", "fclk_mhz": 2200.0},
            },
            "cpu": {
                "id": 3,
                "name": "PBO +200 CO -25",
                "satellite": {"pbo_mode": "Enabled", "co_summary": "All-Core -25"},
            },
            "gpu": {
                "id": 4,
                "name": "+180 Core / +1500 Mem",
                "satellite": {"core_offset_mhz": 180, "mem_offset_mhz": 1500},
            },
        }
        # JEDEC fallback + wrong BCLK + wrong BIOS
        obs_bad = _make_snapshot(ram_mts=4800, mclk=2400.0, uclk=1200.0, fclk=2000.0, bclk=100.0, bios="2403")
        res = verify_profiles_against_snapshot(linked, obs_bad)
        self.assertEqual(res["status"], "mismatch")
        self.assertEqual(res["per_domain"]["motherboard"]["status"], "mismatch")
        self.assertEqual(res["per_domain"]["ram"]["status"], "mismatch")
        # Manual CPU/GPU fields MUST stay honestly unverifiable (never faked as matched!)
        self.assertEqual(res["per_domain"]["cpu"]["status"], "unverifiable")
        self.assertEqual(res["per_domain"]["gpu"]["status"], "unverifiable")
        fields = {m["field"] for m in res["mismatches"]}
        self.assertEqual(fields, {"bios_version", "bclk_mhz", "ram_mts", "mclk_mhz", "uclk_mclk_ratio", "fclk_mhz"})
        self.assertIsNotNone(build_hw_tuning_mismatch_banner(res))

        # CPU/GPU only -> overall unverifiable, never mismatch or fake match
        res_manual_only = verify_profiles_against_snapshot(
            {"cpu": linked["cpu"], "gpu": linked["gpu"]},
            obs_bad,
        )
        self.assertEqual(res_manual_only["status"], "unverifiable")
        self.assertEqual(res_manual_only["matched"], [])


class TestFourDomainVaultMigrationBulkMatrixQueueAndMerge(unittest.TestCase):
    def test_hub_satellite_crud_domain_guard_and_per_domain_bulk_patch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_cp_crud_") as td:
            db_path = Path(td) / "vault.db"
            ids = _seed_minimal_env(db_path)

            with (
                patch.object(db, "DB_PATH", db_path),
                patch.object(services, "get_connection", lambda: db.get_connection(db_path)),
            ):
                services.invalidate_summary_cache()
                mb_id = services.save_component_profile(
                    {
                        "domain": "motherboard",
                        "name": "BIOS 3205 · eCLK 104",
                        "hardware_id": ids["system_profile_id"],
                        "satellite": {"bios_version": "3205", "bclk_mhz": 104.0, "bclk_mode": "async_eclk", "rebar_enabled": 1},
                    }
                )
                ram_6200_id = services.save_component_profile(
                    {
                        "domain": "ram",
                        "name": "DDR5-6200 1:1 CL28",
                        "satellite": {"ram_mts": 6200, "mclk_mhz": 3100.0, "uclk_mclk_ratio": "1:1", "fclk_mhz": 2200.0, "primary_timings": "28-36-30-48"},
                    }
                )
                ram_4800_id = services.save_component_profile(
                    {
                        "domain": "ram",
                        "name": "DDR5-4800 JEDEC",
                        "satellite": {"ram_mts": 4800, "mclk_mhz": 2400.0, "uclk_mclk_ratio": "1:1"},
                    }
                )
                cpu_stock_id = services.save_component_profile(
                    {"domain": "cpu", "name": "Stock", "satellite": {"pbo_mode": "Stock"}}
                )
                gpu_oc_id = services.save_component_profile(
                    {"domain": "gpu", "name": "+180 / +1500", "satellite": {"core_offset_mhz": 180, "mem_offset_mhz": 1500}}
                )

                # Domain mismatch guard must reject linking a RAM profile into the CPU slot
                with db.get_connection(db_path) as conn:
                    tc_tmp = services.save_test_case(
                        {
                            "project_id": ids["project_id"],
                            "application_id": ids["app_id"],
                            "display_id": ids["display_id"],
                            "system_profile_id": ids["system_profile_id"],
                            "operating_system_id": ids["os_id"],
                            "tested_refresh_rate_hz": 240.0,
                            "tested_v_sync_condition": "OFF",
                            "tested_vrr_condition": True,
                            "input_stimulus": "CLICK",
                            "input_action": "Weapon Fire",
                            "mb_profile_id": mb_id,
                            "ram_profile_id": ram_6200_id,
                            "cpu_profile_id": cpu_stock_id,
                            "gpu_profile_id": gpu_oc_id,
                            "tech_config_ids": [],
                        }
                    )
                    with self.assertRaises(ValueError):
                        db.set_test_case_profiles(conn, tc_tmp, {"cpu": ram_6200_id})

                # Capture rig profiles deduplicates on config_hash (second call matches existing MB + RAM)
                snap = _make_snapshot(ram_mts=6200, mclk=3100.0, uclk=3100.0, fclk=2200.0, bclk=104.0, bios="3205")
                cap_res1 = services.capture_rig_profiles_from_snapshot(snap)
                cap_res2 = services.capture_rig_profiles_from_snapshot(snap)
                self.assertEqual(cap_res1["motherboard"]["id"], cap_res2["motherboard"]["id"])
                self.assertEqual(cap_res1["ram"]["id"], cap_res2["ram"]["id"])
                self.assertFalse(cap_res2["motherboard"]["created"])
                self.assertFalse(cap_res2["ram"]["created"])

                # Bulk patch ONLY ram_profile_id -> leaves motherboard, cpu, gpu untouched!
                cases, _ = services.list_test_cases_with_stats(ids["project_id"])
                init_sum = summarize_group_fields(cases)
                patch_dict = build_bulk_patch(
                    init_sum,
                    {**init_sum, "ram_profile_id": ram_4800_id},
                    ref_data=services.get_reference_data(),
                )
                self.assertEqual(patch_dict["component_profile_updates"], {"ram": ram_4800_id})
                updated = services.apply_bulk_case_patch([tc_tmp], patch_dict)
                self.assertEqual(updated, 1)

                cases_after, _ = services.list_test_cases_with_stats(ids["project_id"])
                c0 = cases_after[0]
                self.assertEqual(c0["ram_profile_id"], ram_4800_id)
                self.assertEqual(c0["mb_profile_id"], mb_id)
                self.assertEqual(c0["cpu_profile_id"], cpu_stock_id)
                self.assertEqual(c0["gpu_profile_id"], gpu_oc_id)

                # Plan Matrix independent combinatorial sweep: 2 RAM x 2 CPU -> 4 distinct cases
                cpu_pbo_id = services.save_component_profile(
                    {"domain": "cpu", "name": "PBO +200", "satellite": {"pbo_mode": "Enabled", "boost_override_mhz": 200}}
                )
                perms = generate_matrix_permutations(
                    constants={
                        "application_id": ids["app_id"],
                        "display_id": ids["display_id"],
                        "system_profile_id": ids["system_profile_id"],
                        "operating_system_id": ids["os_id"],
                        "mb_profile_id": mb_id,
                        "gpu_profile_id": gpu_oc_id,
                        "tested_refresh_rate_hz": 240.0,
                        "tested_v_sync_condition": "OFF",
                        "tested_vrr_condition": True,
                        "input_stimulus": "CLICK",
                        "input_action": "Weapon Fire",
                    },
                    variables={
                        "ram_profile_id": [ram_4800_id, ram_6200_id],
                        "cpu_profile_id": [cpu_stock_id, cpu_pbo_id],
                        "tech_config_ids": [()],
                    },
                    presets_by_app={},
                    existing_signatures=services.list_project_case_signatures(ids["project_id"]),
                )
                self.assertEqual(len(perms), 4)
                # One permutation already exists (ram_4800 + cpu_stock), 3 are new
                self.assertEqual(sum(1 for p in perms if p["exists"]), 1)
                batch_res = services.create_planned_cases_batch(ids["project_id"], perms)
                self.assertEqual(batch_res["created_count"], 3)

                # Split-plot queue: outer RAM + CPU, randomized inner GPU; check discovery, transitions & invariants
                all_cases, _ = services.list_test_cases_with_stats(ids["project_id"])
                inv = analyze_case_invariants(all_cases, services.get_reference_data())
                self.assertEqual(inv["common_component_profiles"].get("motherboard"), "BIOS 3205 · eCLK 104")
                self.assertEqual(inv["common_component_profiles"].get("gpu"), "+180 / +1500")
                self.assertIn("ram", inv["varying_component_domains"])
                self.assertIn("cpu", inv["varying_component_domains"])

                factors = {f.key: f for f in discover_varying_queue_factors(all_cases)}
                self.assertIn("ram_profile", factors)
                self.assertIn("cpu_profile", factors)
                self.assertIn("ram_mts", factors)
                self.assertNotIn("mb_profile", factors)

                steps = generate_split_plot_order(
                    all_cases,
                    blocks=1,
                    group_by_factors=["ram_profile", "cpu_profile"],
                    rng=7,
                )
                self.assertEqual(len(steps), 4)
                c_by_id = {int(c["id"]): c for c in all_cases}
                transitions = [
                    compute_step_transition(c_by_id[steps[i - 1].test_case_id], c_by_id[steps[i].test_case_id], ["ram_profile", "cpu_profile"])
                    for i in range(1, len(steps))
                ]
                self.assertTrue(all(t.is_group_boundary for t in transitions))
                labels = [format_queue_step_label(c, all_cases, group_by_factors=["ram_profile", "cpu_profile"]) for c in all_cases]
                self.assertEqual(len(set(labels)), len(all_cases))

                # CaptureManager live arm verification against 4-domain linked profiles
                mgr = CaptureManager(settings_path=Path(td) / "lab_settings.json")
                with patch.object(mgr, "_collect_hardware_snapshot_safe", return_value=snap):
                    mgr.arm_case(tc_tmp)
                    tv = mgr.armed_tuning_verification()
                    self.assertIsNotNone(tv)
                    assert tv is not None
                    # Case tc_tmp has ram_4800_id while snap has 6200 MT/s -> RAM MISMATCH, MB match!
                    self.assertEqual(tv["status"], "mismatch")
                    self.assertEqual(tv["per_domain"]["motherboard"]["status"], "match")
                    self.assertEqual(tv["per_domain"]["ram"]["status"], "mismatch")

    def test_legacy_hardware_tuning_profiles_migration_and_db_merge_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bp_cp_mig_") as td:
            legacy_db = Path(td) / "legacy.db"
            # Build a legacy DB containing hardware_tuning_profiles + test_case.hw_tuning_id
            db.init_db(legacy_db)
            now = "2026-12-29T18:00:00+00:00"
            with db.get_connection(legacy_db) as conn:
                # Re-introduce legacy table & column to simulate an existing pre-refactor DB
                conn.execute("DROP TABLE IF EXISTS lnk_test_case_profile;")
                conn.execute("DROP TABLE IF EXISTS sat_motherboard_profile;")
                conn.execute("DROP TABLE IF EXISTS sat_ram_profile;")
                conn.execute("DROP TABLE IF EXISTS sat_cpu_profile;")
                conn.execute("DROP TABLE IF EXISTS sat_gpu_profile;")
                conn.execute("DROP TABLE IF EXISTS component_profiles;")
                conn.execute(
                    """
                    CREATE TABLE hardware_tuning_profiles (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        uid TEXT, author_id TEXT, origin_instance_id TEXT,
                        name TEXT NOT NULL, hardware_id INTEGER,
                        ram_mts INTEGER, mclk_mhz REAL, uclk_mclk_ratio TEXT, fclk_mhz REAL,
                        bclk_mhz REAL, primary_timings TEXT, secondary_timings TEXT,
                        cpu_tuning TEXT, gpu_tuning TEXT, bios_version TEXT,
                        extra_json TEXT, notes TEXT,
                        created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute("ALTER TABLE test_case ADD COLUMN hw_tuning_id INTEGER;")
                pid = int(
                    conn.execute(
                        "INSERT INTO project (uid, name, ts_created, ts_last_modified) VALUES ('proj-legacy-1', 'Legacy Project', ?, ?);",
                        (now, now),
                    ).lastrowid
                )
                app_id = int(
                    conn.execute("INSERT INTO application (title, slug) VALUES ('Cyberpunk 2077', 'cyberpunk-2077');").lastrowid
                )
                disp_id = int(
                    conn.execute(
                        "INSERT INTO display (uid, model, display_panel_type, max_refresh_rate, max_resolution_w, max_resolution_h, vrr_type) "
                        "VALUES ('disp-1', 'OLED', 'OLED', 240, 2560, 1440, 'G-sync-compatible/Freesync');"
                    ).lastrowid
                )
                ht_id = int(
                    conn.execute(
                        """
                        INSERT INTO hardware_tuning_profiles (
                            name, ram_mts, mclk_mhz, uclk_mclk_ratio, fclk_mhz, bclk_mhz,
                            primary_timings, cpu_tuning, gpu_tuning, bios_version, extra_json, created_at, updated_at
                        ) VALUES ('DDR5-6200 1:1 · eCLK 104', 6200, 3100.0, '1:1', 2200.0, 104.0,
                                  '28-36-30-48', 'PBO +200 CO -25', '+180 Core / +1500 Mem', '3205', '{"VSOC":"1.25V"}', ?, ?);
                        """,
                        (now, now),
                    ).lastrowid
                )
                tc_id = int(
                    conn.execute(
                        """
                        INSERT INTO test_case (
                            uid, project_id, application_id, display_id, hw_tuning_id,
                            tested_refresh_rate_hz, tested_v_sync_condition, tested_vrr_condition, status
                        ) VALUES ('tc-legacy-1', ?, ?, ?, ?, 240.0, 'OFF', 1, 'PLANNED');
                        """,
                        (pid, app_id, disp_id, ht_id),
                    ).lastrowid
                )

            # 1. Merge legacy DB directly into a fresh target DB (without mutating legacy_db!)
            target_db = Path(td) / "target.db"
            db.init_db(target_db)
            rep = merge_database(target_db, legacy_db)
            self.assertEqual(rep.cases_added, 1)
            self.assertEqual(rep.component_profiles_added, 4)

            # Verify legacy_db was NOT mutated
            with db.get_connection(legacy_db) as lconn:
                self.assertIn("hardware_tuning_profiles", db.table_names(lconn))

            # Verify target_db now has 4 migrated domain profiles linked to the case
            with db.get_connection(target_db) as tconn:
                t_tc_id = int(tconn.execute("SELECT id FROM test_case WHERE uid = 'tc-legacy-1';").fetchone()[0])
                profs = db.get_test_case_profiles(tconn, t_tc_id)
                self.assertEqual(set(profs.keys()), {"motherboard", "ram", "cpu", "gpu"})
                self.assertEqual(profs["motherboard"]["satellite"]["bclk_mode"], "async_eclk")
                self.assertEqual(profs["motherboard"]["satellite"]["bios_version"], "3205")
                self.assertEqual(profs["ram"]["satellite"]["ram_mts"], 6200)
                self.assertEqual(profs["gpu"]["satellite"]["core_offset_mhz"], 180)
                self.assertEqual(profs["gpu"]["satellite"]["mem_offset_mhz"], 1500)

            # 2. Direct in-place migration of legacy_db retires hardware_tuning_profiles and test_case.hw_tuning_id
            db.init_db(legacy_db)
            with db.get_connection(legacy_db) as lconn:
                self.assertNotIn("hardware_tuning_profiles", db.table_names(lconn))
                self.assertNotIn("hw_tuning_id", db.table_columns(lconn, "test_case"))
                profs_l = db.get_test_case_profiles(lconn, tc_id)
                self.assertEqual(set(profs_l.keys()), {"motherboard", "ram", "cpu", "gpu"})

            # 3. Export Project Bundle & re-merge into target_db -> 100% idempotent (0 new profiles)
            bundle_db = Path(td) / "bundle.db"
            exp = export_project_bundle(target_db, bundle_db, ["proj-legacy-1"])
            self.assertEqual(exp.component_profiles_exported, 4)

            rep_idemp = merge_database(target_db, bundle_db)
            self.assertEqual(rep_idemp.component_profiles_added, 0)

            # 4. Name collision with different config_hash -> disambiguates cleanly!
            other_db = Path(td) / "other.db"
            db.init_db(other_db)
            with db.get_connection(target_db) as tconn:
                ram_name = db.list_component_profiles(tconn, domain="ram")[0]["name"]
            with db.get_connection(other_db) as oconn:
                db.create_component_profile(
                    oconn,
                    "ram",
                    ram_name,
                    {"ram_mts": 6000, "mclk_mhz": 3000.0, "uclk_mclk_ratio": "1:1"},
                )
            rep_col = merge_database(target_db, other_db)
            self.assertEqual(rep_col.component_profiles_added, 1)
            self.assertTrue(any("(imported)" in w for w in rep_col.warnings))
            with db.get_connection(target_db) as tconn:
                ram_names = [p["name"] for p in db.list_component_profiles(tconn, domain="ram")]
                self.assertTrue(any("(imported)" in n for n in ram_names))


if __name__ == "__main__":
    unittest.main()
