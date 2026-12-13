from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
from typing import Any

import numpy as np
from scipy.stats import gmean


_TECH_DEFAULTS: dict[str, tuple[str, str, str, int, int]] = {
    # name_upper: (vendor, integration_layer, mechanism, reduces_latency, generates_frames)
    "REFLEX": ("NVIDIA", "IN_GAME", "CPU_GPU_SYNC", 1, 0),
    "REFLEX 2 FRAME WARP": ("NVIDIA", "IN_GAME", "REPROJECTION_WARP", 1, 1),
    "REFLEX 2 FRAME WARP (MOD)": ("NVIDIA/Community", "INJECTOR_MOD", "REPROJECTION_WARP", 1, 1),
    "ULLM": ("NVIDIA", "DRIVER", "QUEUE_LIMIT", 1, 0),
    "LLM": ("NVIDIA", "DRIVER", "QUEUE_LIMIT", 1, 0),
    "ANTI-LAG1": ("AMD", "DRIVER", "QUEUE_LIMIT", 1, 0),
    "ANTI-LAG2": ("AMD", "IN_GAME", "CPU_GPU_SYNC", 1, 0),
    "XELL": ("Intel", "IN_GAME", "CPU_GPU_SYNC", 1, 0),
    "DLSS-FG": ("NVIDIA", "IN_GAME", "AI_INTERP", 0, 1),
    "DLSS-MFG": ("NVIDIA", "IN_GAME", "AI_INTERP", 0, 1),
    "DLSS": ("NVIDIA", "IN_GAME", "AI_INTERP", 0, 1),
    "SMOOTH MOTION": ("NVIDIA", "DRIVER", "AI_INTERP", 0, 1),
    "FSR-FG": ("AMD", "IN_GAME", "OPTICAL_FLOW", 0, 1),
    "FSR": ("AMD", "IN_GAME", "OPTICAL_FLOW", 0, 1),
    "AFMF": ("AMD", "DRIVER", "OPTICAL_FLOW", 0, 1),
    "XEFG": ("Intel", "IN_GAME", "AI_INTERP", 0, 1),
    "LSFG": ("Lossless Scaling", "EXTERNAL_APP", "OPTICAL_FLOW", 0, 1),
}

_INTEGRATION_MAP = {
    "in-game": "IN_GAME",
    "in_game": "IN_GAME",
    "in-game-3rd-party": "INJECTOR_MOD",
    "injector_mod": "INJECTOR_MOD",
    "driver": "DRIVER",
    "external-app": "EXTERNAL_APP",
    "external_app": "EXTERNAL_APP",
}

_SEED_TECHS = [
    ("Reflex", "NVIDIA", "IN_GAME", "CPU_GPU_SYNC", 1, 0),
    ("Reflex 2 Frame Warp", "NVIDIA", "IN_GAME", "REPROJECTION_WARP", 1, 1),
    ("Reflex 2 Frame Warp (Mod)", "NVIDIA/Community", "INJECTOR_MOD", "REPROJECTION_WARP", 1, 1),
    ("ULLM", "NVIDIA", "DRIVER", "QUEUE_LIMIT", 1, 0),
    ("LLM", "NVIDIA", "DRIVER", "QUEUE_LIMIT", 1, 0),
    ("ANTI-LAG1", "AMD", "DRIVER", "QUEUE_LIMIT", 1, 0),
    ("ANTI-LAG2", "AMD", "IN_GAME", "CPU_GPU_SYNC", 1, 0),
    ("XELL", "Intel", "IN_GAME", "CPU_GPU_SYNC", 1, 0),
    ("DLSS-FG", "NVIDIA", "IN_GAME", "AI_INTERP", 0, 1),
    ("DLSS-MFG", "NVIDIA", "IN_GAME", "AI_INTERP", 0, 1),
    ("Smooth Motion", "NVIDIA", "DRIVER", "AI_INTERP", 0, 1),
    ("FSR-FG", "AMD", "IN_GAME", "OPTICAL_FLOW", 0, 1),
    ("AFMF", "AMD", "DRIVER", "OPTICAL_FLOW", 0, 1),
    ("XeFG", "Intel", "IN_GAME", "AI_INTERP", 0, 1),
    ("LSFG", "Lossless Scaling", "EXTERNAL_APP", "OPTICAL_FLOW", 0, 1),
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table});")}


def _canonical_json(raw: Any) -> str | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, dict):
        return json.dumps(raw, sort_keys=True) if raw else None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return json.dumps(parsed, sort_keys=True) if parsed else None
    except (TypeError, json.JSONDecodeError):
        pass
    return str(raw).strip() or None


def _classify_v1_tech(row: sqlite3.Row, has_integration_type: bool) -> tuple[str, str, str, int, int]:
    name = str(row["name"]).strip()
    upper = name.upper()
    if upper in _TECH_DEFAULTS:
        vendor, layer, mech, red, gen = _TECH_DEFAULTS[upper]
        if row["vendor"]:
            vendor = str(row["vendor"])
        return vendor, layer, mech, red, gen

    vendor = str(row["vendor"]) if row["vendor"] else "Unknown"
    layer = "IN_GAME"
    if has_integration_type and row["integration_type"]:
        layer = _INTEGRATION_MAP.get(str(row["integration_type"]).strip().lower(), "IN_GAME")
    elif "LSFG" in upper:
        layer = "EXTERNAL_APP"
    elif "AFMF" in upper or "SMOOTH" in upper:
        layer = "DRIVER"

    mech = "AI_INTERP" if any(k in upper for k in ("DLSS", "XE", "SMOOTH")) else "OPTICAL_FLOW"
    return vendor, layer, mech, 0, 1


def _copy_table_1to1(
    v1: sqlite3.Connection,
    v2: sqlite3.Connection,
    table: str,
    columns: list[str],
) -> int:
    v1_cols = _table_columns(v1, table)
    use_cols = [c for c in columns if c in v1_cols]
    col_sql = ", ".join(use_cols)
    ph_sql = ", ".join("?" for _ in use_cols)
    rows = v1.execute(f"SELECT {col_sql} FROM {table} ORDER BY id ASC;").fetchall()
    if rows:
        v2.executemany(
            f"INSERT INTO {table} ({col_sql}) VALUES ({ph_sql});",
            [tuple(r[c] for c in use_cols) for r in rows],
        )
    return len(rows)


def _float_close(a: float | None, b: float | None, tol: float = 1e-9) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def _geomean(vals: list[float]) -> float | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=float)
    pos = arr[arr > 0]
    return float(gmean(pos)) if pos.size > 0 else float(np.mean(arr))


def migrate(v1_path: Path, v2_path: Path, schema_path: Path) -> dict[str, Any]:
    """Build a fresh v2 SQLite DB from read-only v1_path and return a migration report."""
    if not v1_path.exists():
        raise FileNotFoundError(f"Source v1 database not found: {v1_path}")
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")
    if v2_path.exists():
        v2_path.unlink()

    report: dict[str, Any] = {
        "counts": {},
        "dedup": {
            "osltt_runs": 0,
            "osltt_unique_captures": 0,
            "osltt_divergent_mask_splits": 0,
            "cfx_rows": 0,
            "cfx_unique_captures": 0,
            "cfx_divergent_splits": 0,
        },
        "warnings": [],
    }

    # Open v1 strictly read-only so source data can never be mutated
    v1_uri = f"file:{v1_path.resolve().as_posix()}?mode=ro"
    v1 = sqlite3.connect(v1_uri, uri=True)
    v1.row_factory = sqlite3.Row

    v2 = sqlite3.connect(v2_path)
    v2.row_factory = sqlite3.Row
    v2.execute("PRAGMA foreign_keys = ON;")

    try:
        v2.executescript(schema_path.read_text(encoding="utf-8"))
        # Clear default seed rows first so v1 frame_gen_technology IDs can be preserved verbatim
        v2.execute("DELETE FROM pipeline_technology;")

        # 1. Direct 1:1 Reference Tables & Projects
        report["counts"]["project"] = _copy_table_1to1(
            v1, v2, "project",
            ["id", "name", "description", "target_runs_per_case", "min_valid_shots_per_run", "ts_created", "ts_last_modified"],
        )
        report["counts"]["operating_system"] = _copy_table_1to1(
            v1, v2, "operating_system", ["id", "type", "distro", "version"]
        )
        report["counts"]["system_profile"] = _copy_table_1to1(
            v1, v2, "system_profile", ["id", "cpu", "gpu", "gpu_driver"]
        )
        report["counts"]["display"] = _copy_table_1to1(
            v1, v2, "display",
            ["id", "model", "display_panel_type", "max_refresh_rate", "max_resolution_w", "max_resolution_h", "vrr_type", "vrr_min_hz"],
        )
        report["counts"]["peripheral"] = _copy_table_1to1(
            v1, v2, "peripheral", ["id", "model", "type", "polling_rate_hz", "connection_method"]
        )

        # 2. Pipeline Technologies (preserve v1 IDs, then seed any missing v2 canonical techs)
        fgt_cols = _table_columns(v1, "frame_gen_technology")
        has_int_type = "integration_type" in fgt_cols
        v1_techs = v1.execute("SELECT * FROM frame_gen_technology ORDER BY id ASC;").fetchall()
        for t in v1_techs:
            vendor, layer, mech, red, gen = _classify_v1_tech(t, has_int_type)
            v2.execute(
                """
                INSERT INTO pipeline_technology
                    (id, name, vendor, integration_layer, mechanism, reduces_latency, generates_frames)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (int(t["id"]), str(t["name"]).strip(), vendor, layer, mech, red, gen),
            )
        for name, vendor, layer, mech, red, gen in _SEED_TECHS:
            v2.execute(
                """
                INSERT OR IGNORE INTO pipeline_technology
                    (name, vendor, integration_layer, mechanism, reduces_latency, generates_frames)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (name, vendor, layer, mech, red, gen),
            )
        tech_id_by_upper = {
            str(r["name"]).strip().upper(): int(r["id"])
            for r in v2.execute("SELECT id, name FROM pipeline_technology;")
        }
        report["counts"]["pipeline_technology"] = len(tech_id_by_upper)

        # 3. Pipeline Tech Configs (preserve v1 frame_gen_config IDs verbatim)
        v1_fgcs = v1.execute("SELECT * FROM frame_gen_config ORDER BY id ASC;").fetchall()
        for c in v1_fgcs:
            mode = str(c["mode"] or "FIXED").strip().upper()
            v2.execute(
                """
                INSERT INTO pipeline_tech_config
                    (id, technology_id, app_version, model_version, quality_preset, mode, multiplier, target_fps, extra_params)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    int(c["id"]),
                    int(c["technology_id"]),
                    c["app_version"],
                    c["model_version"],
                    c["quality_preset"],
                    mode,
                    c["multiplier"],
                    c["target_fps"],
                    _canonical_json(c["extra_params"]),
                ),
            )

        # 4. Applications (distinct trimmed tested_app from v1 test_case)
        v1_cases = v1.execute("SELECT * FROM test_case ORDER BY id ASC;").fetchall()
        app_id_by_norm: dict[str, int] = {}
        for tc in v1_cases:
            raw_title = str(tc["tested_app"] or "Unknown").strip() or "Unknown"
            key = raw_title.lower()
            if key not in app_id_by_norm:
                cur = v2.execute(
                    "INSERT INTO application (title) VALUES (?);",
                    (raw_title,),
                )
                app_id_by_norm[key] = int(cur.lastrowid)
        report["counts"]["application"] = len(app_id_by_norm)

        # 5. Synthesize reusable pipeline_tech_config rows for legacy tested_latency_reduction_tech values
        lat_cfg_by_upper: dict[str, int] = {}
        for tc in v1_cases:
            raw_lat = tc["tested_latency_reduction_tech"]
            if not raw_lat or not str(raw_lat).strip():
                continue
            lat_name = str(raw_lat).strip()
            lat_upper = lat_name.upper()
            if lat_upper in lat_cfg_by_upper:
                continue
            tech_id = tech_id_by_upper.get(lat_upper)
            if tech_id is None:
                cur = v2.execute(
                    """
                    INSERT INTO pipeline_technology
                        (name, vendor, integration_layer, mechanism, reduces_latency, generates_frames)
                    VALUES (?, 'Unknown', 'IN_GAME', 'OTHER', 1, 0);
                    """,
                    (lat_name,),
                )
                tech_id = int(cur.lastrowid)
                tech_id_by_upper[lat_upper] = tech_id
            cur = v2.execute(
                "INSERT INTO pipeline_tech_config (technology_id, mode) VALUES (?, 'ON');",
                (tech_id,),
            )
            lat_cfg_by_upper[lat_upper] = int(cur.lastrowid)

        report["counts"]["pipeline_tech_config"] = v2.execute(
            "SELECT COUNT(*) FROM pipeline_tech_config;"
        ).fetchone()[0]

        # 6. Test Cases + Composable Tech Stack Links
        for tc in v1_cases:
            app_key = (str(tc["tested_app"] or "Unknown").strip() or "Unknown").lower()
            app_id = app_id_by_norm[app_key]

            stack_cfg_ids: list[int] = []
            raw_lat = tc["tested_latency_reduction_tech"]
            if raw_lat and str(raw_lat).strip():
                stack_cfg_ids.append(lat_cfg_by_upper[str(raw_lat).strip().upper()])
            if tc["frame_gen_config_id"] is not None:
                fg_cid = int(tc["frame_gen_config_id"])
                if fg_cid not in stack_cfg_ids:
                    stack_cfg_ids.append(fg_cid)

            tech_stack_key = ">".join(str(cid) for cid in stack_cfg_ids)
            cap = tc["tested_framerate_cap"]
            cap_clean = int(cap) if cap is not None and int(cap) > 0 else None
            cap_prov = tc["tested_framerate_cap_provider"] if cap_clean is not None else None
            vsync_cond = str(tc["tested_v_sync_condition"])
            vsync_prov = None if vsync_cond == "OFF" else tc["tested_v_sync_provider"]

            v2.execute(
                """
                INSERT INTO test_case (
                    id, project_id, application_id, operating_system_id, system_profile_id,
                    display_id, peripheral_id, tested_resolution_w, tested_resolution_h,
                    tested_refresh_rate_hz, tested_v_sync_condition, tested_v_sync_provider,
                    tested_vrr_condition, tested_framerate_cap, tested_framerate_cap_provider,
                    input_stimulus, input_action, tech_stack_key, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CLICK', 'Left Click', ?, ?);
                """,
                (
                    int(tc["id"]),
                    int(tc["project_id"]),
                    app_id,
                    tc["operating_system_id"],
                    tc["system_profile_id"],
                    int(tc["display_id"]),
                    tc["peripheral_id"],
                    tc["tested_resolution_w"],
                    tc["tested_resolution_h"],
                    float(tc["tested_refresh_rate_hz"]),
                    vsync_cond,
                    vsync_prov,
                    int(bool(tc["tested_vrr_condition"])),
                    cap_clean,
                    cap_prov,
                    tech_stack_key,
                    str(tc["status"]),
                ),
            )
            for order_idx, cfg_id in enumerate(stack_cfg_ids, start=1):
                v2.execute(
                    """
                    INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order)
                    VALUES (?, ?, ?);
                    """,
                    (int(tc["id"]), cfg_id, order_idx),
                )
        report["counts"]["test_case"] = len(v1_cases)

        # 7. Test Runs + OSLTT Hub/Satellites/Links (with safe hash+mask deduplication)
        v1_runs = v1.execute("SELECT * FROM test_run ORDER BY id ASC;").fetchall()
        now_ts = _now_iso()

        # Map (base_hash, shot_signature) -> capture_id; track base_hash usage to detect mask divergence
        osltt_cap_by_key: dict[tuple[str, str], int] = {}
        osltt_base_hashes_seen: dict[str, set[str]] = defaultdict(set)

        for r in v1_runs:
            run_id = int(r["id"])
            run_ts = str(r["run_timestamp"] or now_ts)
            v2.execute(
                """
                INSERT INTO test_run (id, test_case_id, title, run_timestamp, note)
                VALUES (?, ?, ?, ?, ?);
                """,
                (run_id, int(r["test_case_id"]), str(r["title"]), run_ts, r["note"]),
            )

            shots = v1.execute(
                """
                SELECT shot_number, click_time_ms, processing_latency_ms,
                       display_latency_ms, total_system_input_lag_ms, is_excluded
                FROM latency_measurement
                WHERE test_run_id = ?
                ORDER BY shot_number ASC, id ASC;
                """,
                (run_id,),
            ).fetchall()

            if not shots and not r["file_name"] and not r["file_hash"]:
                continue

            report["dedup"]["osltt_runs"] += 1
            base_hash = str(r["file_hash"]).strip() if r["file_hash"] else f"legacy_osltt_run_{run_id}"
            sig_payload = json.dumps(
                [
                    (
                        int(s["shot_number"]),
                        s["click_time_ms"],
                        s["processing_latency_ms"],
                        s["display_latency_ms"],
                        float(s["total_system_input_lag_ms"]),
                        int(s["is_excluded"]),
                    )
                    for s in shots
                ],
                separators=(",", ":"),
            )
            shot_sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()
            dedup_key = (base_hash, shot_sig)

            capture_id = osltt_cap_by_key.get(dedup_key)
            if capture_id is None:
                # If same file_hash already exists with a different exclusion mask, preserve both cleanly
                if osltt_base_hashes_seen[base_hash]:
                    stored_hash = f"{base_hash}#run-{run_id}"
                    report["dedup"]["osltt_divergent_mask_splits"] += 1
                    report["warnings"].append(
                        f"OSLTT run #{run_id} shares file_hash with another run but has a different "
                        f"shot/exclusion mask; preserved separately as '{stored_hash}'."
                    )
                else:
                    stored_hash = base_hash
                osltt_base_hashes_seen[base_hash].add(shot_sig)

                cur = v2.execute(
                    """
                    INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at)
                    VALUES ('OSLTT', ?, ?, 'LEGACY_MIGRATION', ?);
                    """,
                    (stored_hash, str(r["file_name"] or f"{r['title']}.csv"), run_ts),
                )
                capture_id = int(cur.lastrowid)
                osltt_cap_by_key[dedup_key] = capture_id
                report["dedup"]["osltt_unique_captures"] += 1

                v2.execute(
                    """
                    INSERT INTO sat_osltt_meta (capture_id, trigger_mode, osltt_version)
                    VALUES (?, ?, ?);
                    """,
                    (capture_id, r["trigger_mode"], r["osltt_version"]),
                )

                if shots:
                    # Guard against duplicate shot numbers in dirty legacy captures
                    seen_shots: set[int] = set()
                    shot_tuples = []
                    for s in shots:
                        sn = int(s["shot_number"])
                        while sn in seen_shots:
                            sn += 100000
                        seen_shots.add(sn)
                        shot_tuples.append(
                            (
                                capture_id,
                                sn,
                                s["click_time_ms"],
                                s["processing_latency_ms"],
                                s["display_latency_ms"],
                                float(s["total_system_input_lag_ms"]),
                                int(s["is_excluded"]),
                            )
                        )
                    v2.executemany(
                        """
                        INSERT INTO sat_osltt_latency (
                            capture_id, shot_number, click_time_ms, processing_latency_ms,
                            display_latency_ms, total_system_input_lag_ms, is_excluded
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        shot_tuples,
                    )

            v2.execute(
                """
                INSERT OR IGNORE INTO lnk_run_capture (test_run_id, capture_id, linked_at)
                VALUES (?, ?, ?);
                """,
                (run_id, capture_id, run_ts),
            )
        report["counts"]["test_run"] = len(v1_runs)

        # 8. CapFrameX Performance Captures -> Hub + HW/FrameTime Satellites + Links
        pc_cols = _table_columns(v1, "performance_capture")
        cfx_hw_cols = [
            "avg_gpu_core_load_pct",
            "avg_gpu_core_clock_mhz",
            "avg_gpu_power_limit_pct",
            "avg_gpu_power_w",
            "avg_gpu_temp_c",
            "avg_cpu_core_clock_mhz",
            "avg_cpu_core_max_load_pct",
            "avg_cpu_total_load_pct",
            "avg_cpu_power_w",
            "avg_cpu_temp_c",
        ]
        cfx_ft_cols = [
            "avg_gpu_active_ms",
            "avg_ms_between_presents",
            "p99_ms_between_presents",
            "avg_ms_between_display_change",
            "p99_ms_between_display_change",
            "avg_pc_latency_ms",
        ]

        v1_perfs = v1.execute("SELECT * FROM performance_capture ORDER BY id ASC;").fetchall()
        cfx_cap_by_key: dict[tuple[str, str], int] = {}
        cfx_base_hashes_seen: dict[str, set[str]] = defaultdict(set)

        for p in v1_perfs:
            report["dedup"]["cfx_rows"] += 1
            run_id = int(p["test_run_id"])
            base_hash = str(p["capture_hash"]).strip() if p["capture_hash"] else f"legacy_cfx_run_{run_id}"
            hw_vals = [p[c] if c in pc_cols else None for c in cfx_hw_cols]
            ft_vals = [p[c] if c in pc_cols else None for c in cfx_ft_cols]
            metrics_sig = hashlib.sha256(
                json.dumps([hw_vals, ft_vals], separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            dedup_key = (base_hash, metrics_sig)

            capture_id = cfx_cap_by_key.get(dedup_key)
            if capture_id is None:
                if cfx_base_hashes_seen[base_hash]:
                    stored_hash = f"{base_hash}#run-{run_id}"
                    report["dedup"]["cfx_divergent_splits"] += 1
                    report["warnings"].append(
                        f"CapFrameX capture for run #{run_id} shares capture_hash with another run "
                        f"but has different aggregated values; preserved separately as '{stored_hash}'."
                    )
                else:
                    stored_hash = base_hash
                cfx_base_hashes_seen[base_hash].add(metrics_sig)

                run_ts_row = v2.execute("SELECT run_timestamp FROM test_run WHERE id = ?;", (run_id,)).fetchone()
                cap_ts = str(run_ts_row["run_timestamp"]) if run_ts_row else now_ts

                cur = v2.execute(
                    """
                    INSERT INTO hub_capture (source_system, file_hash, file_name, ingest_method, captured_at)
                    VALUES ('CAPFRAMEX', ?, ?, 'LEGACY_MIGRATION', ?);
                    """,
                    (stored_hash, str(p["file_name"] or f"cfx_run_{run_id}.json"), cap_ts),
                )
                capture_id = int(cur.lastrowid)
                cfx_cap_by_key[dedup_key] = capture_id
                report["dedup"]["cfx_unique_captures"] += 1

                v2.execute(
                    f"""
                    INSERT INTO sat_cfx_hw_telemetry (capture_id, {', '.join(cfx_hw_cols)})
                    VALUES (?, {', '.join('?' for _ in cfx_hw_cols)});
                    """,
                    [capture_id, *hw_vals],
                )
                v2.execute(
                    f"""
                    INSERT INTO sat_cfx_frametime (capture_id, {', '.join(cfx_ft_cols)})
                    VALUES (?, {', '.join('?' for _ in cfx_ft_cols)});
                    """,
                    [capture_id, *ft_vals],
                )

            v2.execute(
                """
                INSERT OR IGNORE INTO lnk_run_capture (test_run_id, capture_id, linked_at)
                VALUES (?, ?, ?);
                """,
                (run_id, capture_id, now_ts),
            )

        v2.commit()

        # 9. Full Automated Reconciliation Suite
        reconcile(v1, v2, report)
        return report
    except Exception:
        v2.rollback()
        raise
    finally:
        v1.close()
        v2.close()


def reconcile(v1: sqlite3.Connection, v2: sqlite3.Connection, report: dict[str, Any]) -> None:
    """Assert structural integrity and exact numerical parity between v1 and v2."""
    fk_errors = v2.execute("PRAGMA foreign_key_check;").fetchall()
    if fk_errors:
        raise AssertionError(f"Foreign key violations in v2 DB: {[dict(r) for r in fk_errors[:5]]}")

    integrity = v2.execute("PRAGMA integrity_check;").fetchone()[0]
    if integrity != "ok":
        raise AssertionError(f"SQLite integrity_check failed: {integrity}")

    for table in ("project", "operating_system", "system_profile", "display", "peripheral", "test_case", "test_run"):
        c1 = v1.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
        c2 = v2.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
        if c1 != c2:
            raise AssertionError(f"Row count mismatch for '{table}': v1={c1}, v2={c2}")

    # Per-test-case latency & telemetry parity checks
    case_ids = [r["id"] for r in v1.execute("SELECT id FROM test_case ORDER BY id ASC;")]
    checked_cases = 0
    for cid in case_ids:
        v1_shots = [
            float(r[0])
            for r in v1.execute(
                """
                SELECT lm.total_system_input_lag_ms
                FROM latency_measurement lm
                JOIN test_run tr ON tr.id = lm.test_run_id
                WHERE tr.test_case_id = ? AND lm.is_excluded = 0;
                """,
                (cid,),
            )
        ]
        v2_shots = [
            float(r[0])
            for r in v2.execute(
                """
                SELECT s.latency_ms
                FROM vw_run_latency_samples s
                JOIN test_run tr ON tr.id = s.test_run_id
                WHERE tr.test_case_id = ?
                  AND s.latency_stage = 'END_TO_END'
                  AND s.is_excluded = 0;
                """,
                (cid,),
            )
        ]
        if len(v1_shots) != len(v2_shots):
            raise AssertionError(f"Case #{cid}: valid shot count mismatch (v1={len(v1_shots)}, v2={len(v2_shots)})")
        if not _float_close(_geomean(v1_shots), _geomean(v2_shots)):
            raise AssertionError(
                f"Case #{cid}: latency geomean mismatch (v1={_geomean(v1_shots)}, v2={_geomean(v2_shots)})"
            )
        if v1_shots:
            if not _float_close(float(np.median(v1_shots)), float(np.median(v2_shots))):
                raise AssertionError(f"Case #{cid}: latency median mismatch")

        # Compare CapFrameX aggregates via v2 curated views
        v1_perf = v1.execute(
            """
            SELECT AVG(CASE WHEN pc.avg_gpu_power_w > 0 THEN pc.avg_gpu_power_w END) AS pwr,
                   AVG(pc.avg_gpu_core_load_pct) AS load_pct,
                   AVG(CASE WHEN pc.avg_ms_between_presents > 0 THEN pc.avg_ms_between_presents END) AS pres,
                   AVG(CASE WHEN pc.avg_ms_between_display_change > 0 THEN pc.avg_ms_between_display_change END) AS disp,
                   AVG(CASE WHEN pc.avg_gpu_active_ms > 0 AND pc.avg_ms_between_presents > 0
                            THEN (pc.avg_gpu_active_ms / pc.avg_ms_between_presents) * 100.0 END) AS busy_pct
            FROM performance_capture pc
            JOIN test_run tr ON tr.id = pc.test_run_id
            WHERE tr.test_case_id = ?;
            """,
            (cid,),
        ).fetchone()

        v2_hw = v2.execute(
            """
            SELECT AVG(CASE WHEN hw.avg_gpu_power_w > 0 THEN hw.avg_gpu_power_w END) AS pwr,
                   AVG(hw.avg_gpu_load_pct) AS load_pct
            FROM vw_run_hw_telemetry_coalesced hw
            JOIN test_run tr ON tr.id = hw.test_run_id
            WHERE tr.test_case_id = ?;
            """,
            (cid,),
        ).fetchone()

        v2_ft = v2.execute(
            """
            SELECT AVG(CASE WHEN ft.avg_ms_between_presents > 0 THEN ft.avg_ms_between_presents END) AS pres,
                   AVG(CASE WHEN ft.avg_ms_between_display_change > 0 THEN ft.avg_ms_between_display_change END) AS disp,
                   AVG(ft.avg_gpu_busy_pct) AS busy_pct
            FROM vw_run_frame_time ft
            JOIN test_run tr ON tr.id = ft.test_run_id
            WHERE tr.test_case_id = ?;
            """,
            (cid,),
        ).fetchone()

        for label, a, b in (
            ("avg_gpu_power_w", v1_perf["pwr"], v2_hw["pwr"]),
            ("avg_gpu_load_pct", v1_perf["load_pct"], v2_hw["load_pct"]),
            ("avg_ms_between_presents", v1_perf["pres"], v2_ft["pres"]),
            ("avg_ms_between_display_change", v1_perf["disp"], v2_ft["disp"]),
            ("avg_gpu_busy_pct", v1_perf["busy_pct"], v2_ft["busy_pct"]),
        ):
            if not _float_close(a, b):
                raise AssertionError(f"Case #{cid}: {label} mismatch (v1={a}, v2={b})")

        checked_cases += 1

    report["reconciled_cases"] = checked_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Non-destructive Latency Lab v1 -> v2 SQLite migration.")
    parser.add_argument("--source", type=Path, default=Path("latency_lab.db"), help="Path to existing v1 DB")
    parser.add_argument("--target", type=Path, default=Path("latency_lab_v2.db"), help="Path to new v2 DB")
    parser.add_argument("--schema", type=Path, default=Path("schema_v2.sql"), help="Path to v2 schema SQL")
    parser.add_argument(
        "--swap",
        action="store_true",
        help="After passing reconciliation, back up source DB and atomically replace it with target DB.",
    )
    args = parser.parse_args()

    report = migrate(args.source, args.target, args.schema)

    print("=== Latency Lab v1 -> v2 Migration Report ===")
    print("Entity counts:")
    for k, v in report["counts"].items():
        print(f"  {k:<24} {v}")
    d = report["dedup"]
    print("\nCapture deduplication:")
    print(f"  OSLTT runs -> unique hub_capture rows:     {d['osltt_runs']} -> {d['osltt_unique_captures']}")
    if d["osltt_divergent_mask_splits"]:
        print(f"  OSLTT divergent mask splits preserved:     {d['osltt_divergent_mask_splits']}")
    print(f"  CapFrameX rows -> unique hub_capture rows: {d['cfx_rows']} -> {d['cfx_unique_captures']}")
    if d["cfx_divergent_splits"]:
        print(f"  CapFrameX divergent splits preserved:      {d['cfx_divergent_splits']}")
    print(f"\nReconciliation: PASSED across all {report['reconciled_cases']} test cases (FK + integrity + exact stats parity).")

    if report["warnings"]:
        print("\nWarnings:")
        for w in report["warnings"]:
            print(f"  - {w}")

    if args.swap:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = args.source.with_name(f"{args.source.stem}_v1_backup_{stamp}{args.source.suffix}")
        shutil.copy2(args.source, backup_path)
        args.target.replace(args.source)
        print(f"\nAtomic swap complete:")
        print(f"  v1 backup saved to: {backup_path}")
        print(f"  v2 DB active at:    {args.source}")
    else:
        print(f"\nDry build complete. Source '{args.source}' was untouched; inspect '{args.target}' or re-run with --swap.")


if __name__ == "__main__":
    main()
