from __future__ import annotations

import argparse
from contextlib import closing
import csv
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any
import zipfile

import numpy as np

from analysis.case_matrix import format_tech_config_chip_label, utc_now_iso
from db import (
    BASE_DIR,
    ensure_project_published_column,
    get_connection,
    init_db,
    make_frame_sample_id,
    read_cfx_frame_series_bulk,
    read_pm_frame_series_bulk,
    resolve_db_path,
    table_names,
)
from identity import read_settings_file, resolve_settings_path
from services import _load_hw_and_ft_for_runs, aggregate_case_run_metrics


_DEFAULT_SETTINGS_PATH = resolve_settings_path()
_SHA256_HEX_RX = re.compile(r"^[0-9a-f]{64}$")


def set_project_published(project_id: int, published: bool = True, db_path: Path | None = None) -> str:
    resolved_db = db_path if db_path is not None else resolve_db_path()
    init_db(resolved_db)
    with get_connection(resolved_db) as conn:
        ensure_project_published_column(conn)
        row = conn.execute("SELECT id, name FROM project WHERE id = ?;", (int(project_id),)).fetchone()
        if not row:
            raise ValueError(f"Project #{project_id} not found.")
        val = 1 if published else 0
        conn.execute(
            "UPDATE project SET is_published = ?, ts_last_modified = ? WHERE id = ?;",
            (val, utc_now_iso(), int(project_id)),
        )
        return str(row["name"])


def list_projects_summary(db_path: Path | None = None) -> list[dict[str, Any]]:
    resolved_db = db_path if db_path is not None else resolve_db_path()
    init_db(resolved_db)
    with get_connection(resolved_db) as conn:
        ensure_project_published_column(conn)
        rows = conn.execute(
            """
            SELECT p.id,
                   p.name,
                   p.is_published,
                   COUNT(DISTINCT CASE WHEN tc.status != 'COMPLETED-PRIVATE' THEN tc.id END) AS case_count,
                   COUNT(DISTINCT CASE WHEN tc.status = 'COMPLETED-PRIVATE' THEN tc.id END) AS private_case_count,
                   COUNT(DISTINCT CASE WHEN tc.status != 'COMPLETED-PRIVATE' THEN tr.id END) AS run_count
            FROM project p
            LEFT JOIN test_case tc ON tc.project_id = p.id
            LEFT JOIN test_run tr ON tr.test_case_id = tc.id
            GROUP BY p.id
            ORDER BY p.id ASC;
            """
        ).fetchall()
    return [dict(r) for r in rows]


def _load_watch_settings(settings_path: Path) -> dict[str, Any]:
    return read_settings_file(settings_path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _pick_matching_raw_file(
    matches: list[Path],
    expected_hash: str,
    hash_cache: dict[Path, str],
) -> Path | None:
    """Resolve the watch-folder file matching `expected_hash` when a SHA-256 digest is recorded."""
    if not matches:
        return None
    norm_hash = str(expected_hash or "").strip().lower()
    is_sha256 = bool(_SHA256_HEX_RX.match(norm_hash))
    if not is_sha256:
        return matches[0]
    for cand in matches:
        digest = hash_cache.get(cand)
        if digest is None:
            try:
                digest = _sha256_file(cand)
            except OSError:
                continue
            hash_cache[cand] = digest
        if digest == norm_hash:
            return cand
    return None


def _index_watch_files(watch_dirs: list[tuple[str, Path]]) -> dict[tuple[str, str], list[Path]]:
    """Index available raw capture files by (SOURCE_SYSTEM, lowercase_filename)."""
    found: dict[tuple[str, str], list[Path]] = {}
    for source_system, root in watch_dirs:
        if not root.exists() or not root.is_dir():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            key = (source_system, p.name.lower())
            found.setdefault(key, []).append(p)
    return found


def _build_snapshot_db(src_db: Path, snap_db: Path, project_ids: list[int] | None) -> list[int]:
    """Create a clean, WAL-checkpointed SQLite snapshot containing only published projects."""
    if snap_db.exists():
        snap_db.unlink()

    with get_connection(src_db) as src_conn:
        ensure_project_published_column(src_conn)
        src_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        if project_ids:
            placeholders = ", ".join("?" for _ in project_ids)
            pub_rows = src_conn.execute(
                f"SELECT id FROM project WHERE id IN ({placeholders}) ORDER BY id ASC;",
                [int(i) for i in project_ids],
            ).fetchall()
        else:
            pub_rows = src_conn.execute(
                "SELECT id FROM project WHERE is_published = 1 ORDER BY id ASC;"
            ).fetchall()

        published_ids = [int(r["id"]) for r in pub_rows]
        if not published_ids:
            raise ValueError(
                "No projects are marked is_published = 1. Mark at least one project published first."
            )

        with closing(sqlite3.connect(snap_db)) as dst_conn:
            src_conn.backup(dst_conn)

    with closing(sqlite3.connect(snap_db)) as c:
        c.execute("PRAGMA foreign_keys = ON;")
        placeholders = ", ".join("?" for _ in published_ids)
        c.execute(f"DELETE FROM project WHERE id NOT IN ({placeholders});", published_ids)
        # Strip private completed cases (cascades their test_runs, tech-stack links, and run-capture links)
        c.execute("DELETE FROM test_case WHERE status = 'COMPLETED-PRIVATE';")
        c.execute(
            "DELETE FROM hub_capture WHERE id NOT IN (SELECT DISTINCT capture_id FROM lnk_run_capture);"
        )
        # Prune unreferenced Tier 2 hardware, component profiles, snapshots & hub_author rows
        snap_tables = table_names(c)
        if "component_profiles" in snap_tables and "lnk_test_case_profile" in snap_tables:
            c.execute(
                "DELETE FROM component_profiles WHERE id NOT IN (SELECT DISTINCT component_profile_id FROM lnk_test_case_profile);"
            )
        if "hardware_snapshots" in snap_tables:
            c.execute(
                "DELETE FROM hardware_snapshots WHERE snapshot_hash NOT IN (SELECT DISTINCT hw_snapshot_hash FROM test_run WHERE hw_snapshot_hash IS NOT NULL);"
            )
        if "system_profile" in snap_tables:
            c.execute(
                """
                DELETE FROM system_profile
                WHERE id NOT IN (
                    SELECT DISTINCT system_profile_id FROM test_case WHERE system_profile_id IS NOT NULL
                    UNION
                    SELECT DISTINCT hardware_id FROM component_profiles WHERE hardware_id IS NOT NULL
                );
                """
                if "component_profiles" in snap_tables
                else "DELETE FROM system_profile WHERE id NOT IN (SELECT DISTINCT system_profile_id FROM test_case WHERE system_profile_id IS NOT NULL);"
            )
        if "operating_system" in snap_tables:
            c.execute(
                "DELETE FROM operating_system WHERE id NOT IN (SELECT DISTINCT operating_system_id FROM test_case WHERE operating_system_id IS NOT NULL);"
            )
        if "display" in snap_tables:
            c.execute(
                "DELETE FROM display WHERE id NOT IN (SELECT DISTINCT display_id FROM test_case WHERE display_id IS NOT NULL);"
            )
        if "peripheral" in snap_tables:
            c.execute(
                "DELETE FROM peripheral WHERE id NOT IN (SELECT DISTINCT peripheral_id FROM test_case WHERE peripheral_id IS NOT NULL);"
            )
        if "hub_author" in snap_tables:
            cp_auth_union = (
                "UNION SELECT author_id FROM component_profiles WHERE author_id IS NOT NULL"
                if "component_profiles" in snap_tables
                else ""
            )
            c.execute(
                f"""
                DELETE FROM hub_author
                WHERE author_id NOT IN (
                    SELECT author_id FROM project WHERE author_id IS NOT NULL
                    UNION SELECT author_id FROM test_case WHERE author_id IS NOT NULL
                    UNION SELECT author_id FROM test_run WHERE author_id IS NOT NULL
                    UNION SELECT author_id FROM hub_capture WHERE author_id IS NOT NULL
                    UNION SELECT author_id FROM operating_system WHERE author_id IS NOT NULL
                    UNION SELECT author_id FROM system_profile WHERE author_id IS NOT NULL
                    UNION SELECT author_id FROM display WHERE author_id IS NOT NULL
                    UNION SELECT author_id FROM peripheral WHERE author_id IS NOT NULL
                    {cp_auth_union}
                );
                """
            )
        if "db_meta" in snap_tables:
            c.execute(
                "DELETE FROM db_meta WHERE key = 'local_author_id' AND value NOT IN (SELECT author_id FROM hub_author);"
            )
        fk_issues = c.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_issues:
            raise RuntimeError(
                f"Release snapshot failed PRAGMA foreign_key_check: {[tuple(r) for r in fk_issues[:5]]}"
            )
        c.commit()
        c.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        c.execute("PRAGMA journal_mode = DELETE;")
        c.execute("VACUUM;")
        c.commit()

    return published_ids


def _format_csv_bytes(headers: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _collect_exports(
    snap_db: Path,
) -> tuple[bytes, bytes, bytes, list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Build test_cases.csv, test_runs.csv, and latency_samples.csv from the filtered snapshot DB."""
    with get_connection(snap_db) as conn:

        stack_map: dict[int, str] = {}
        for r in conn.execute(
            """
            SELECT l.test_case_id,
                   t.name AS technology_name,
                   t.stage_category,
                   t.upscales_frames,
                   t.denoises_frames,
                   cfg.mode,
                   cfg.multiplier,
                   cfg.target_fps,
                   cfg.app_version,
                   cfg.model_version,
                   cfg.quality_preset,
                   cfg.scaling_mode,
                   cfg.render_scale_pct,
                   cfg.model_preset,
                   cfg.model_variant,
                   cfg.instruction,
                   cfg.extra_params
            FROM lnk_case_tech_config l
            JOIN pipeline_tech_config cfg ON cfg.id = l.tech_config_id
            JOIN pipeline_technology t ON t.id = cfg.technology_id
            ORDER BY l.test_case_id ASC, l.pipeline_order ASC;
            """
        ):
            piece = format_tech_config_chip_label(dict(r))
            cid = int(r["test_case_id"])
            stack_map[cid] = f"{stack_map[cid]} + {piece}" if cid in stack_map else piece

        run_samples: dict[int, list[dict[str, Any]]] = {}
        # 1. Relational OSLTT samples from vw_run_latency_samples
        for s in conn.execute(
            """
            SELECT test_run_id, sample_row_id, sample_index, timestamp_s,
                   source_system, source_metric, latency_stage, latency_ms
            FROM vw_run_latency_samples
            WHERE is_excluded = 0
              AND latency_stage = 'END_TO_END'
            ORDER BY test_run_id ASC, sample_index ASC;
            """
        ):
            run_samples.setdefault(int(s["test_run_id"]), []).append(dict(s))

        # 2. Compressed PresentMon & CapFrameX frame series via series_store
        sw_run_caps = conn.execute(
            """
            SELECT lrc.test_run_id, lrc.capture_id, hc.source_system
            FROM lnk_run_capture lrc
            JOIN hub_capture hc ON hc.id = lrc.capture_id
            WHERE hc.source_system IN ('PRESENTMON', 'CAPFRAMEX')
            ORDER BY lrc.test_run_id ASC, lrc.capture_id ASC;
            """
        ).fetchall()
        pm_cap_ids = sorted({int(r["capture_id"]) for r in sw_run_caps if str(r["source_system"]).upper() == "PRESENTMON"})
        cfx_cap_ids = sorted({int(r["capture_id"]) for r in sw_run_caps if str(r["source_system"]).upper() == "CAPFRAMEX"})
        pm_series = read_pm_frame_series_bulk(
            conn,
            pm_cap_ids,
            columns=(
                "frame_idx",
                "time_in_seconds",
                "pc_latency_ms",
                "click_to_photon_ms",
                "all_input_to_photon_ms",
                "instrumented_latency_ms",
                "is_excluded",
            ),
        )
        cfx_series = read_cfx_frame_series_bulk(
            conn,
            cfx_cap_ids,
            columns=("frame_idx", "pc_latency_ms", "is_excluded"),
        )
        for r in sw_run_caps:
            rid = int(r["test_run_id"])
            cid = int(r["capture_id"])
            src_sys = str(r["source_system"]).upper()
            if src_sys == "PRESENTMON":
                sc = pm_series.get(cid)
                if not sc or "frame_idx" not in sc:
                    continue
                fi_arr = sc["frame_idx"]
                ex_arr = sc.get("is_excluded")
                valid = (ex_arr == 0) if ex_arr is not None else np.ones(fi_arr.shape[0], dtype=bool)
                ts_arr = sc.get("time_in_seconds")
                for col_n, m_name, stage_n in (
                    ("pc_latency_ms", "PM_PC_LATENCY", "PC_LATENCY"),
                    ("click_to_photon_ms", "PM_CLICK_TO_PHOTON", "PC_LATENCY"),
                    ("all_input_to_photon_ms", "PM_ALL_INPUT_TO_PHOTON", "PC_LATENCY"),
                    ("instrumented_latency_ms", "PM_INSTRUMENTED", "GAME_RENDER_LATENCY"),
                ):
                    arr = sc.get(col_n)
                    if arr is None:
                        continue
                    keep = valid & np.isfinite(arr)
                    for pos in np.flatnonzero(keep).tolist():
                        fidx = int(fi_arr[pos])
                        ts_v = (
                            float(ts_arr[pos])
                            if (ts_arr is not None and np.isfinite(ts_arr[pos]))
                            else None
                        )
                        run_samples.setdefault(rid, []).append(
                            {
                                "test_run_id": rid,
                                "sample_row_id": make_frame_sample_id(cid, fidx),
                                "sample_index": fidx,
                                "timestamp_s": ts_v,
                                "source_system": "PRESENTMON",
                                "source_metric": m_name,
                                "latency_stage": stage_n,
                                "latency_ms": float(arr[pos]),
                            }
                        )
            else:
                sc = cfx_series.get(cid)
                if not sc or "frame_idx" not in sc or "pc_latency_ms" not in sc:
                    continue
                fi_arr = sc["frame_idx"]
                pc_arr = sc["pc_latency_ms"]
                ex_arr = sc.get("is_excluded")
                valid = ((ex_arr == 0) if ex_arr is not None else np.ones(fi_arr.shape[0], dtype=bool)) & np.isfinite(pc_arr)
                for pos in np.flatnonzero(valid).tolist():
                    fidx = int(fi_arr[pos])
                    run_samples.setdefault(rid, []).append(
                        {
                            "test_run_id": rid,
                            "sample_row_id": make_frame_sample_id(cid, fidx),
                            "sample_index": fidx,
                            "timestamp_s": None,
                            "source_system": "CAPFRAMEX",
                            "source_metric": "CFX_PC_LATENCY",
                            "latency_stage": "PC_LATENCY",
                            "latency_ms": float(pc_arr[pos]),
                        }
                    )
        for rid in run_samples:
            run_samples[rid].sort(key=lambda item: (item["source_system"], item["source_metric"], item["sample_index"]))

        run_captures: dict[int, list[dict[str, Any]]] = {}
        for cap in conn.execute(
            """
            SELECT lrc.test_run_id, hc.source_system, hc.file_name, hc.file_hash, hc.ingest_method
            FROM lnk_run_capture lrc
            JOIN hub_capture hc ON hc.id = lrc.capture_id
            ORDER BY lrc.test_run_id ASC, hc.id ASC;
            """
        ):
            run_captures.setdefault(int(cap["test_run_id"]), []).append(dict(cap))

        case_rows_db = conn.execute(
            """
            SELECT tc.*,
                   p.name AS project_name,
                   a.title AS app_title,
                   ap.name AS app_preset_name,
                   d.model AS display_model
            FROM test_case tc
            JOIN project p ON p.id = tc.project_id
            JOIN application a ON a.id = tc.application_id
            LEFT JOIN application_presets ap ON ap.id = tc.application_preset_id
            LEFT JOIN display d ON d.id = tc.display_id
            ORDER BY tc.project_id ASC, tc.id ASC;
            """
        ).fetchall()

        run_rows_raw = conn.execute(
            """
            SELECT tr.*,
                   tc.project_id,
                   p.name AS project_name,
                   tc.input_stimulus
            FROM test_run tr
            JOIN test_case tc ON tc.id = tr.test_case_id
            JOIN project p ON p.id = tc.project_id
            ORDER BY tc.project_id ASC, tc.id ASC, tr.id ASC;
            """
        ).fetchall()
        all_run_ids = [int(rr["id"]) for rr in run_rows_raw]
        hw_by_run, _hw_src, ft_by_run, _pm_ft = _load_hw_and_ft_for_runs(conn, all_run_ids)

    run_rows_db: list[dict[str, Any]] = []
    for rr in run_rows_raw:
        d = dict(rr)
        rid = int(d["id"])
        hw = hw_by_run.get(rid) or {}
        ft = ft_by_run.get(rid) or {}
        d["avg_gpu_load_pct"] = hw.get("avg_gpu_load_pct")
        d["avg_gpu_power_w"] = hw.get("avg_gpu_power_w")
        d["avg_gpu_temp_c"] = hw.get("avg_gpu_temp_c")
        d["avg_ms_between_presents"] = ft.get("avg_ms_between_presents")
        d["avg_ms_between_display_change"] = ft.get("avg_ms_between_display_change")
        d["present_mode"] = ft.get("present_mode")
        run_rows_db.append(d)

    runs_by_case: dict[int, list[dict[str, Any]]] = {}
    for rr in run_rows_db:
        runs_by_case.setdefault(int(rr["test_case_id"]), []).append(rr)

    def _run_metrics_dict(rid: int) -> dict[str, list[float]]:
        by_metric: dict[str, list[float]] = {}
        for x in run_samples.get(rid, []):
            by_metric.setdefault(str(x["source_metric"]), []).append(float(x["latency_ms"]))
        return by_metric

    cases_csv_rows: list[list[Any]] = []
    case_summaries: list[dict[str, Any]] = []
    run_agg_by_id: dict[int, dict[str, Any]] = {}

    for c in case_rows_db:
        cid = int(c["id"])
        c_runs = runs_by_case.get(cid, [])
        metrics_by_run = {int(rr["id"]): _run_metrics_dict(int(rr["id"])) for rr in c_runs}
        case_agg = aggregate_case_run_metrics(metrics_by_run, str(c["input_stimulus"] or "CLICK"))
        run_agg_by_id.update(case_agg["runs"])

        chosen_metric = case_agg["case_primary_metric"] or ""
        st = case_agg["aggregate_stats"]
        # Harmonic FPS invariant: 1000.0 / mean(frametime_ms) (never arithmetic mean of per-run FPS)
        ft_ms_vals: list[float] = []
        for rr in c_runs:
            disp_ms = rr.get("avg_ms_between_display_change")
            pres_ms = rr.get("avg_ms_between_presents")
            ms_val = (
                float(disp_ms)
                if disp_ms is not None and float(disp_ms) > 0
                else (float(pres_ms) if pres_ms is not None and float(pres_ms) > 0 else None)
            )
            if ms_val is not None:
                ft_ms_vals.append(ms_val)
        pwr_vals = [float(rr["avg_gpu_power_w"]) for rr in c_runs if rr["avg_gpu_power_w"] is not None and float(rr["avg_gpu_power_w"]) > 0]
        avg_fps = round(1000.0 / float(np.mean(ft_ms_vals)), 1) if ft_ms_vals else None
        avg_pwr = round(float(np.mean(pwr_vals)), 1) if pwr_vals else None
        stack_str = stack_map.get(cid) or "Baseline"
        res_str = f"{c['tested_resolution_w']}x{c['tested_resolution_h']}" if c["tested_resolution_w"] and c["tested_resolution_h"] else ""

        cases_csv_rows.append([
            cid,
            c["project_id"],
            c["project_name"],
            c["app_title"],
            c["app_preset_name"] or "",
            c["display_model"] or "",
            res_str,
            c["tested_refresh_rate_hz"] if c["tested_refresh_rate_hz"] is not None else "",
            c["tested_v_sync_condition"] or "",
            ("ON" if c["tested_vrr_condition"] else "OFF") if c["tested_vrr_condition"] is not None else "",
            c["tested_framerate_cap"] or "",
            c["tested_framerate_cap_provider"] or "",
            c["input_stimulus"],
            c["input_action"] or "",
            stack_str,
            c["status"],
            len(c_runs),
            chosen_metric,
            st["count"],
            round(st["geomean"], 3) if st["geomean"] is not None else "",
            round(st["median"], 3) if st["median"] is not None else "",
            round(st["stddev"], 3) if st["stddev"] is not None else "",
            round(st["p95"], 3) if st["p95"] is not None else "",
            avg_fps if avg_fps is not None else "",
            avg_pwr if avg_pwr is not None else "",
        ])
        case_summaries.append({
            "id": cid,
            "project_name": c["project_name"],
            "app_title": c["app_title"],
            "stack": stack_str,
            "runs": len(c_runs),
            "geomean": st["geomean"],
            "median": st["median"],
            "fps": avg_fps,
        })

    runs_csv_rows: list[list[Any]] = []
    sample_csv_rows: list[list[Any]] = []
    linked_capture_items: list[dict[str, Any]] = []

    for rr in run_rows_db:
        rid = int(rr["id"])
        cid = int(rr["test_case_id"])
        r_info = run_agg_by_id.get(rid) or {}
        m = r_info.get("metric_source") or ""
        included = bool(r_info.get("included_in_aggregate", False))
        st = r_info.get("stats") or {"count": 0, "geomean": None, "median": None, "stddev": None, "p95": None}
        cap_names = "; ".join(cp["file_name"] for cp in run_captures.get(rid, []))
        runs_csv_rows.append([
            rid,
            cid,
            rr["project_id"],
            rr["project_name"],
            rr["title"],
            rr["run_timestamp"],
            rr["note"] or "",
            m,
            1 if included else 0,
            st["count"],
            round(st["geomean"], 3) if st["geomean"] is not None else "",
            round(st["median"], 3) if st["median"] is not None else "",
            round(st["stddev"], 3) if st["stddev"] is not None else "",
            round(st["p95"], 3) if st["p95"] is not None else "",
            round(float(rr["avg_ms_between_presents"]), 3) if rr["avg_ms_between_presents"] is not None else "",
            round(float(rr["avg_ms_between_display_change"]), 3) if rr["avg_ms_between_display_change"] is not None else "",
            round(float(rr["avg_gpu_load_pct"]), 1) if rr["avg_gpu_load_pct"] is not None else "",
            round(float(rr["avg_gpu_power_w"]), 1) if rr["avg_gpu_power_w"] is not None else "",
            round(float(rr["avg_gpu_temp_c"]), 1) if rr["avg_gpu_temp_c"] is not None else "",
            rr["present_mode"] or "",
            cap_names,
        ])

        for s in run_samples.get(rid, []):
            sample_csv_rows.append([
                rr["project_id"],
                cid,
                rid,
                s["source_system"],
                s["source_metric"],
                s["latency_stage"],
                s["sample_index"],
                s["timestamp_s"] if s["timestamp_s"] is not None else "",
                s["latency_ms"],
            ])

        for cp in run_captures.get(rid, []):
            linked_capture_items.append({
                "project_id": rr["project_id"],
                "project_name": rr["project_name"],
                "test_case_id": cid,
                "test_run_id": rid,
                **cp,
            })

    cases_bytes = _format_csv_bytes(
        [
            "case_id", "project_id", "project_name", "app_title", "app_preset", "display_model",
            "resolution", "refresh_rate_hz", "v_sync", "vrr", "framerate_cap", "cap_provider",
            "input_stimulus", "input_action", "tech_stack", "status", "run_count",
            "primary_metric", "valid_samples", "geomean_ms", "median_ms", "stddev_ms", "p95_ms",
            "avg_displayed_fps", "avg_gpu_power_w",
        ],
        cases_csv_rows,
    )
    runs_bytes = _format_csv_bytes(
        [
            "run_id", "case_id", "project_id", "project_name", "run_title", "run_timestamp", "note",
            "metric_source", "included_in_aggregate", "valid_samples", "geomean_ms", "median_ms",
            "stddev_ms", "p95_ms", "avg_ms_between_presents", "avg_ms_between_display_change",
            "avg_gpu_load_pct", "avg_gpu_power_w", "avg_gpu_temp_c", "present_mode", "capture_files",
        ],
        runs_csv_rows,
    )
    samples_bytes = _format_csv_bytes(
        [
            "project_id", "case_id", "run_id", "source_system", "source_metric",
            "latency_stage", "sample_index", "timestamp_s", "latency_ms",
        ],
        sample_csv_rows,
    )
    return cases_bytes, runs_bytes, samples_bytes, case_summaries, linked_capture_items, len(runs_csv_rows), len(sample_csv_rows)


def publish_release(
    tag: str,
    *,
    db_path: Path | None = None,
    settings_path: Path = _DEFAULT_SETTINGS_PATH,
    out_zip: Path | None = None,
    project_ids: list[int] | None = None,
    include_raw_captures: bool = True,
    notes: str = "",
) -> Path:
    """Build a cumulative release ZIP with SQLite snapshot, CSV exports, README, and optional watch-folder captures."""
    clean_tag = tag.strip()
    if not clean_tag:
        raise ValueError("Release tag is required (e.g. dataset-v1).")

    resolved_db = db_path if db_path is not None else resolve_db_path()
    init_db(resolved_db)
    out_path = out_zip or (BASE_DIR / "dist" / f"back_porch_{clean_tag}.zip")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    settings = _load_watch_settings(settings_path)
    watch_dirs: list[tuple[str, Path]] = []
    for src_sys, field_name in (("PRESENTMON", "presentmon_dir"), ("CAPFRAMEX", "capframex_dir")):
        raw_dir = str(settings.get(field_name) or "").strip()
        if raw_dir:
            watch_dirs.append((src_sys, Path(raw_dir).expanduser()))
    file_index = _index_watch_files(watch_dirs) if include_raw_captures else {}

    with tempfile.TemporaryDirectory(prefix="back_porch_release_") as tmp_s:
        snap_db = Path(tmp_s) / "back_porch.db"
        published_ids = _build_snapshot_db(resolved_db, snap_db, project_ids)
        cases_csv, runs_csv, samples_csv, case_summaries, cap_items, total_runs_exported, total_samples_exported = _collect_exports(snap_db)

        arc_to_src: dict[str, Path] = {}
        missing_raw: list[tuple[str, str]] = []

        if include_raw_captures:
            hash_cache: dict[Path, str] = {}
            for cp in cap_items:
                src_sys = str(cp["source_system"] or "").upper()
                if src_sys not in ("PRESENTMON", "CAPFRAMEX"):
                    continue
                fname = str(cp.get("file_name") or "").strip()
                if not fname:
                    continue
                matches = file_index.get((src_sys, fname.lower()), [])
                chosen = _pick_matching_raw_file(matches, str(cp.get("file_hash") or ""), hash_cache)
                if chosen is None:
                    missing_raw.append((src_sys, fname))
                    continue
                sub = "presentmon" if src_sys == "PRESENTMON" else "capframex"
                arc_to_src.setdefault(f"raw/{sub}/{fname}", chosen)

        overlay_exe = BASE_DIR / "native" / "overlay" / "build" / "backporch-overlay.exe"
        has_overlay_exe = overlay_exe.is_file()

        bridge_dir = BASE_DIR / "native" / "presentmon-bridge"
        has_bridge_bundle = (
            (bridge_dir / "presentmon-bridge.exe").is_file()
            and (bridge_dir / "PresentMonAPI2Loader.dll").is_file()
        )
        bridge_bundle_files: list[tuple[str, Path]] = []
        if has_bridge_bundle:
            for fname in (
                "presentmon-bridge.exe",
                "PresentMonAPI2Loader.dll",
                "THIRD_PARTY_NOTICES.txt",
                "release.json",
            ):
                cand = bridge_dir / fname
                if cand.is_file():
                    bridge_bundle_files.append((f"native/presentmon-bridge/{fname}", cand))

        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        pub_names = sorted({c["project_name"] for c in case_summaries})
        md_lines = [
            f"# Back Porch Dataset Release — `{clean_tag}`",
            "",
            f"- **Generated:** {now_str}",
            f"- **Published Projects ({len(published_ids)}):** {', '.join(pub_names) if pub_names else 'None'}",
            f"- **Test Cases:** {len(case_summaries)} | **Runs:** {total_runs_exported} | **Samples:** {total_samples_exported}",
            f"- **Bundled Watch-Folder Captures:** {len(arc_to_src)} file(s)",
            "",
        ]
        if notes.strip():
            md_lines += ["## Release Notes", "", notes.strip(), ""]

        md_lines += [
            "## Archive Contents",
            "",
            "- `back_porch.db` — Cumulative SQLite snapshot containing all currently published (`is_published = 1`) projects.",
            "- `csv/test_cases.csv` — Aggregated test case metrics, rig/display/cap metadata, and pipeline stacks.",
            "- `csv/test_runs.csv` — Per-run latency stats, frame times, and GPU/CPU telemetry.",
            "- `csv/latency_samples.csv` — Individual non-excluded latency samples across OSLTT, PresentMon, and CapFrameX.",
            "- `raw/presentmon/` & `raw/capframex/` — Matching watch-folder capture files found on disk at publish time (when available).",
        ]
        if has_overlay_exe:
            md_lines.append(
                "- `native/overlay/build/backporch-overlay.exe` — Standalone MPO-safe DirectComposition HUD overlay binary."
            )
        if has_bridge_bundle:
            md_lines.append(
                "- `native/presentmon-bridge/` — Bundled PresentMon Bridge SDK executable, loader DLL, and third-party notices."
            )
        md_lines += [
            "",
            "## Summary by Test Case",
            "",
            "| Case | Project | App | Pipeline Stack | Runs | Geomean (ms) | Avg FPS |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
        ]
        for cs in case_summaries:
            gm = f"{cs['geomean']:.2f}" if cs["geomean"] is not None else "—"
            fps = f"{cs['fps']:.1f}" if cs["fps"] is not None else "—"
            md_lines.append(
                f"| #{cs['id']} | {cs['project_name']} | {cs['app_title']} | {cs['stack']} | {cs['runs']} | {gm} | {fps} |"
            )

        if missing_raw:
            uniq_missing = sorted(set(missing_raw))
            md_lines += ["", "## Watch-Folder Files Not Found on Disk at Publish Time", ""]
            for src_sys, fname in uniq_missing[:50]:
                md_lines.append(f"- `{src_sys}`: `{fname}`")

        readme_bytes = ("\n".join(md_lines) + "\n").encode("utf-8")

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(snap_db, arcname="back_porch.db")
            zf.writestr("README.md", readme_bytes)
            zf.writestr("csv/test_cases.csv", cases_csv)
            zf.writestr("csv/test_runs.csv", runs_csv)
            zf.writestr("csv/latency_samples.csv", samples_csv)
            for arc, src_file in sorted(arc_to_src.items()):
                zf.write(src_file, arcname=arc)
            if has_overlay_exe:
                zf.write(overlay_exe, arcname="native/overlay/build/backporch-overlay.exe")
            for arc, src_file in bridge_bundle_files:
                zf.write(src_file, arcname=arc)

    return out_path


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Publish a cumulative Back Porch release ZIP (SQLite snapshot + CSVs + optional watch-folder captures)."
    )
    parser.add_argument("--list", action="store_true", help="List projects and their is_published status.")
    parser.add_argument("--publish-project", type=int, metavar="ID", help="Mark project ID as is_published = 1.")
    parser.add_argument("--unpublish-project", type=int, metavar="ID", help="Mark project ID as is_published = 0.")
    parser.add_argument("--tag", type=str, default="", help="Release tag (e.g. dataset-v1).")
    parser.add_argument("--project-ids", type=str, default="", help="Optional comma-separated override of project IDs.")
    parser.add_argument("--no-raw", action="store_true", help="Skip copying PresentMon / CapFrameX files from watch dirs.")
    parser.add_argument("--notes", type=str, default="", help="Optional release notes included in archive README.md.")
    parser.add_argument("--out-zip", type=str, default="", help="Optional custom output .zip path.")
    parser.add_argument("--db", type=str, default=str(resolve_db_path()), help="Path to source SQLite DB.")
    parser.add_argument("--settings", type=str, default=str(_DEFAULT_SETTINGS_PATH), help="Path to lab_settings.json.")
    args = parser.parse_args()

    db_p = Path(args.db)
    set_p = Path(args.settings)

    if args.publish_project is not None:
        name = set_project_published(args.publish_project, True, db_path=db_p)
        print(f"Marked project #{args.publish_project} ('{name}') as is_published = 1.")

    if args.unpublish_project is not None:
        name = set_project_published(args.unpublish_project, False, db_path=db_p)
        print(f"Marked project #{args.unpublish_project} ('{name}') as is_published = 0.")

    if args.list or (args.publish_project is not None and not args.tag):
        for p in list_projects_summary(db_path=db_p):
            flag = "PUBLISHED" if p["is_published"] else "draft    "
            print(f"  #{p['id']:<3} [{flag}] {p['name']} ({p['case_count']} cases, {p['run_count']} runs)")
        return

    if not args.tag:
        parser.error("--tag is required when creating a release archive (e.g. --tag dataset-v1).")

    override_ids = (
        [int(x.strip()) for x in args.project_ids.split(",") if x.strip()]
        if args.project_ids.strip()
        else None
    )
    out_p = Path(args.out_zip) if args.out_zip.strip() else None
    zip_file = publish_release(
        args.tag,
        db_path=db_p,
        settings_path=set_p,
        out_zip=out_p,
        project_ids=override_ids,
        include_raw_captures=not args.no_raw,
        notes=args.notes,
    )
    print(f"Created release bundle: {zip_file}")


if __name__ == "__main__":
    _cli()
