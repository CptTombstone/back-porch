"""Atomic, idempotent SQLite database merge & slim project-bundle export engine.

Merges Back Porch SQLite databases across independent authors/instances while keeping
all local `INTEGER PRIMARY KEY` columns and hot query paths intact:
- Authors (`hub_author`): upserted by `author_id` without overwriting local user's display name.
- Tier 1 (Catalog): conformed by canonical `slug` / natural key (matching `catalog_sync.py`).
- Tier 2 (Personal Hardware Inventory): conformed strictly by `uid` (UUIDv7).
- Tier 3 (Projects, Test Cases, Captures/Runs, Links, Satellites): conformed by `uid`,
  remapping all integer foreign keys and `test_case.tech_stack_key`, and copying all
  satellite payloads (including compressed binary BLOBs) verbatim.

CLI usage:
    python -m db_merge merge --source incoming.db [--target back_porch.db] [--project-uid <uid> ...] [--dry-run]
    python -m db_merge export --source back_porch.db --output bundle.db --project-uid <uid> [<uid> ...]
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any

from analysis.settings import canonical_json_str
from catalog_sync import _cfg_identity_tuple
from db import (
    COMPONENT_SATELLITE_FIELDS,
    COMPONENT_SATELLITE_TABLES,
    EXPECTED_SCHEMA_VERSION,
    PROVENANCE_TABLES,
    SCHEMA_PATH,
    backup_sqlite_db,
    build_pipeline_config_slug,
    bump_db_mutation_version,
    compute_component_profile_hash,
    deduplicate_catalog_slug,
    get_db_instance_id,
    get_db_local_author_id,
    init_db,
    iter_id_chunks,
    normalize_component_satellite,
    resolve_db_path,
    set_db_meta,
    slugify_catalog_key,
    table_columns as _table_columns,
    table_names as _table_names,
)
from identity import generate_uuid4, parse_timestamp_utc, utc_now_iso


class MergeCompatibilityError(RuntimeError):
    """Raised when an incoming SQLite database cannot be safely inspected or merged."""


class MergeIntegrityError(RuntimeError):
    """Raised when `PRAGMA foreign_key_check` detects any integrity violation during merge/export."""


TIER2_TABLES: tuple[str, ...] = (
    "operating_system",
    "system_profile",
    "display",
    "peripheral",
)

# All 15 capture-keyed satellite tables; `sat_osltt_latency` omits auto-increment `id` on copy.
SATELLITE_TABLES: tuple[str, ...] = (
    "sat_osltt_meta",
    "sat_osltt_latency",
    "sat_osltt_waveform",
    "sat_pm_hw_telemetry",
    "sat_pm_frametime",
    "sat_pm_frame_series",
    "sat_pm_pso_series",
    "sat_cfx_hw_telemetry",
    "sat_cfx_frametime",
    "sat_cfx_frame_series",
    "sat_frametime_series",
    "sat_sc_telemetry_meta",
    "sat_sc_telemetry_series",
    "sat_hwinfo_series",
    "sat_run_environment",
)

_SATELLITES_WITH_AUTOINCREMENT_ID: frozenset[str] = frozenset({"sat_osltt_latency"})

_REQUIRED_CORE_TABLES: frozenset[str] = frozenset(
    {
        "project",
        "test_case",
        "test_run",
        "hub_capture",
        "lnk_run_capture",
        "application",
        "display",
        "pipeline_technology",
        "pipeline_tech_config",
    }
)

_CATALOG_SLUG_TABLES: tuple[str, ...] = (
    "pipeline_technology",
    "pipeline_tech_config",
    "application",
    "application_scene",
    "application_presets",
)


@dataclass
class MergeReport:
    source_db: str
    target_db: str
    dry_run: bool
    authors_added: int = 0
    catalog_added: int = 0
    hardware_added: int = 0
    hardware_reused: int = 0
    projects_added: int = 0
    projects_matched: int = 0
    cases_added: int = 0
    cases_skipped: int = 0
    runs_added: int = 0
    runs_skipped: int = 0
    captures_added: int = 0
    captures_skipped: int = 0
    satellites_copied: int = 0
    hw_snapshots_added: int = 0
    component_profiles_added: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExportReport:
    source_db: str
    output_db: str
    project_uids: list[str]
    authors_exported: int = 0
    catalog_exported: int = 0
    hardware_exported: int = 0
    projects_exported: int = 0
    cases_exported: int = 0
    runs_exported: int = 0
    captures_exported: int = 0
    satellites_exported: int = 0
    hw_snapshots_exported: int = 0
    component_profiles_exported: int = 0
    output_bytes: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sqlite_ro_uri(path: Path) -> str:
    return f"{path.resolve().as_uri()}?mode=ro"


def _sqlite_rw_uri(path: Path) -> str:
    return path.resolve().as_uri()


def _schema_needs_migration(conn: sqlite3.Connection) -> tuple[bool, str]:
    """Inspect an open DB connection and return `(needs_migration, reason)`."""
    tables = _table_names(conn, "main")
    if not tables:
        raise MergeCompatibilityError("Database contains no tables.")
    user_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0] or 0)
    if user_ver > EXPECTED_SCHEMA_VERSION:
        raise MergeCompatibilityError(
            f"Unsupported newer schema version (user_version={user_ver} > {EXPECTED_SCHEMA_VERSION}). "
            "Please update Back Porch before importing this database."
        )
    if "hub_capture" not in tables and "latency_measurement" in tables:
        raise MergeCompatibilityError(
            f"Unsupported legacy Latency Lab v1 schema (user_version={user_ver})."
        )
    missing_core = sorted(_REQUIRED_CORE_TABLES - tables)
    if missing_core:
        raise MergeCompatibilityError(
            f"Incompatible SQLite schema: missing required tables {', '.join(missing_core)}."
        )

    if "db_meta" not in tables or "hub_author" not in tables:
        return True, "missing db_meta/hub_author provenance tables"

    if "sat_pm_latency" in tables or "sat_cfx_latency" in tables:
        return True, "legacy uncompressed frame latency tables present"

    if "hardware_tuning_profiles" in tables:
        return True, "legacy hardware_tuning_profiles table present"

    for tbl in _CATALOG_SLUG_TABLES:
        if tbl in tables:
            cols = set(_table_columns(conn, tbl, "main"))
            if "slug" not in cols:
                return True, f"table '{tbl}' lacks canonical 'slug' column"

    for tbl in PROVENANCE_TABLES:
        if tbl not in tables:
            return True, f"missing provenance table '{tbl}'"
        cols = set(_table_columns(conn, tbl, "main"))
        if not {"uid", "author_id", "origin_instance_id"}.issubset(cols):
            return True, f"table '{tbl}' lacks provenance columns (uid/author_id/origin_instance_id)"
        has_null = conn.execute(
            f"SELECT 1 FROM {tbl} WHERE uid IS NULL OR TRIM(uid) = '' LIMIT 1;"
        ).fetchone()
        if has_null is not None:
            return True, f"table '{tbl}' has rows with NULL/empty uid"

    return False, ""


def _prepare_source_db(
    source_path: Path,
    warnings: list[str],
) -> tuple[Path, tempfile.TemporaryDirectory[str] | None, str | None]:
    """Open `source_path` strictly read-only (`mode=ro`) to check compatibility.

    If `source_path` uses an older v2 schema lacking `uid`/`slug`/provenance tables,
    backs it up into a temporary directory via SQLite's online backup API and migrates
    the temporary copy so the user's original `source_path` is NEVER mutated.

    Returns `(attachable_path, temp_dir_or_none, source_instance_id)`.
    """
    if not source_path.is_file():
        raise FileNotFoundError(f"Source database not found: {source_path}")

    ro_uri = _sqlite_ro_uri(source_path)
    try:
        ro_conn = sqlite3.connect(ro_uri, uri=True, timeout=30.0)
    except sqlite3.Error as exc:
        raise MergeCompatibilityError(f"Unable to open source database read-only: {exc}") from exc

    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    attach_path = source_path.resolve()
    src_instance_id: str | None = None

    with closing(ro_conn):
        ro_conn.row_factory = sqlite3.Row
        try:
            needs_mig, reason = _schema_needs_migration(ro_conn)
        except sqlite3.DatabaseError as exc:
            raise MergeCompatibilityError(f"Source file is not a valid Back Porch SQLite DB: {exc}") from exc

        if not needs_mig:
            src_instance_id = get_db_instance_id(ro_conn)
            return attach_path, None, src_instance_id

        # Non-destructive migration of a temporary copy (original source_path is untouched)
        tmp_dir = tempfile.TemporaryDirectory(prefix="bp_merge_src_")
        try:
            tmp_copy = Path(tmp_dir.name) / "source_migrated.db"
            with closing(sqlite3.connect(tmp_copy, timeout=30.0)) as dst_conn:
                ro_conn.backup(dst_conn)
        except Exception:
            tmp_dir.cleanup()
            raise

    try:
        init_db(tmp_copy)
        with closing(sqlite3.connect(_sqlite_ro_uri(tmp_copy), uri=True, timeout=30.0)) as chk_conn:
            chk_conn.row_factory = sqlite3.Row
            src_instance_id = get_db_instance_id(chk_conn)
        warnings.append(
            f"Source DB '{source_path.name}' had older schema ({reason}); "
            "migrated an isolated temporary copy without modifying the source file."
        )
        return tmp_copy, tmp_dir, src_instance_id
    except Exception:
        tmp_dir.cleanup()
        raise


def _target_needs_init(target_path: Path) -> bool:
    if not target_path.is_file():
        return True
    try:
        with closing(sqlite3.connect(_sqlite_ro_uri(target_path), uri=True, timeout=30.0)) as conn:
            conn.row_factory = sqlite3.Row
            needs, _ = _schema_needs_migration(conn)
            if needs:
                return True
            tables = _table_names(conn, "main")
            if (
                "hardware_snapshots" not in tables
                or "component_profiles" not in tables
                or "lnk_test_case_profile" not in tables
                or "hardware_tuning_profiles" in tables
            ):
                return True
            if "hw_snapshot_hash" not in set(_table_columns(conn, "test_run", "main")):
                return True
            tc_cols = set(_table_columns(conn, "test_case", "main"))
            if "hw_tuning_id" in tc_cols or "is_baseline" not in tc_cols:
                return True
            return False
    except Exception:
        return True


def _fetch_chunked_rows(
    conn: sqlite3.Connection,
    sql_template: str,
    values: Iterable[Any],
    *,
    chunk_size: int = 500,
) -> list[sqlite3.Row]:
    """Execute ``sql_template.format(ph=...)`` in safe chunks to stay well under SQLite's bind limit."""
    out: list[sqlite3.Row] = []
    for chunk in iter_id_chunks(values, chunk_size=chunk_size):
        ph = ", ".join("?" for _ in chunk)
        out.extend(conn.execute(sql_template.format(ph=ph), chunk).fetchall())
    return out


def _compute_selected_scope(
    conn: sqlite3.Connection,
    project_uids: Sequence[str] | None,
    warnings: list[str],
) -> dict[str, set[int] | set[str] | None]:
    """Compute the exact transitive set of `src` IDs needed when filtering by `project_uids`.

    When `project_uids is None`, returns `{"filtered": False}` meaning merge everything.
    """
    if project_uids is None:
        return {"filtered": None}

    wanted_uids = list(dict.fromkeys(str(u).strip() for u in project_uids if str(u).strip()))
    if not wanted_uids:
        return {
            "filtered": set(),
            "project_ids": set(),
            "case_ids": set(),
            "run_ids": set(),
            "capture_ids": set(),
            "os_ids": set(),
            "sys_ids": set(),
            "disp_ids": set(),
            "periph_ids": set(),
            "app_ids": set(),
            "app_ver_ids": set(),
            "app_preset_ids": set(),
            "app_scene_ids": set(),
            "tech_cfg_ids": set(),
            "tech_ids": set(),
            "author_ids": set(),
            "hw_snapshot_hashes": set(),
            "component_profile_ids": set(),
        }

    proj_rows = _fetch_chunked_rows(
        conn,
        "SELECT id, uid, author_id FROM src.project WHERE uid IN ({ph});",
        wanted_uids,
    )
    found_uids = {str(r["uid"]) for r in proj_rows}
    for u in wanted_uids:
        if u not in found_uids:
            warnings.append(f"Requested project UID '{u}' was not found in source database.")

    project_ids = {int(r["id"]) for r in proj_rows}
    author_ids: set[str] = {str(r["author_id"]) for r in proj_rows if r["author_id"]}

    if not project_ids:
        return {
            "filtered": set(),
            "project_ids": set(),
            "case_ids": set(),
            "run_ids": set(),
            "capture_ids": set(),
            "os_ids": set(),
            "sys_ids": set(),
            "disp_ids": set(),
            "periph_ids": set(),
            "app_ids": set(),
            "app_ver_ids": set(),
            "app_preset_ids": set(),
            "app_scene_ids": set(),
            "tech_cfg_ids": set(),
            "tech_ids": set(),
            "author_ids": author_ids,
            "hw_snapshot_hashes": set(),
            "component_profile_ids": set(),
        }

    tc_rows = _fetch_chunked_rows(
        conn,
        """
        SELECT id, author_id, application_id, application_version_id, application_preset_id,
               scene_id, operating_system_id, system_profile_id, display_id, peripheral_id
        FROM src.test_case
        WHERE project_id IN ({ph});
        """,
        sorted(project_ids),
    )

    case_ids = {int(r["id"]) for r in tc_rows}
    app_ids: set[int] = set()
    app_ver_ids: set[int] = set()
    app_preset_ids: set[int] = set()
    app_scene_ids: set[int] = set()
    os_ids: set[int] = set()
    sys_ids: set[int] = set()
    disp_ids: set[int] = set()
    periph_ids: set[int] = set()
    component_profile_ids: set[int] = set()

    for r in tc_rows:
        if r["author_id"]:
            author_ids.add(str(r["author_id"]))
        if r["application_id"] is not None:
            app_ids.add(int(r["application_id"]))
        if r["application_version_id"] is not None:
            app_ver_ids.add(int(r["application_version_id"]))
        if r["application_preset_id"] is not None:
            app_preset_ids.add(int(r["application_preset_id"]))
        if r["scene_id"] is not None:
            app_scene_ids.add(int(r["scene_id"]))
        if r["operating_system_id"] is not None:
            os_ids.add(int(r["operating_system_id"]))
        if r["system_profile_id"] is not None:
            sys_ids.add(int(r["system_profile_id"]))
        if r["display_id"] is not None:
            disp_ids.add(int(r["display_id"]))
        if r["peripheral_id"] is not None:
            periph_ids.add(int(r["peripheral_id"]))

    tech_cfg_ids: set[int] = set()
    tech_ids: set[int] = set()
    run_ids: set[int] = set()
    capture_ids: set[int] = set()
    hw_snapshot_hashes: set[str] = set()

    src_tables = _table_names(conn, "src")
    if case_ids:
        sorted_case_ids = sorted(case_ids)
        for r in _fetch_chunked_rows(
            conn,
            "SELECT tech_config_id FROM src.lnk_case_tech_config WHERE test_case_id IN ({ph});",
            sorted_case_ids,
        ):
            tech_cfg_ids.add(int(r["tech_config_id"]))

        if "lnk_test_case_profile" in src_tables:
            for r in _fetch_chunked_rows(
                conn,
                "SELECT component_profile_id FROM src.lnk_test_case_profile WHERE test_case_id IN ({ph});",
                sorted_case_ids,
            ):
                component_profile_ids.add(int(r["component_profile_id"]))

        src_run_cols = set(_table_columns(conn, "test_run", "src"))
        has_hw_snap_col = "hw_snapshot_hash" in src_run_cols
        run_select = (
            "SELECT id, author_id, hw_snapshot_hash FROM src.test_run WHERE test_case_id IN ({ph});"
            if has_hw_snap_col
            else "SELECT id, author_id FROM src.test_run WHERE test_case_id IN ({ph});"
        )
        for r in _fetch_chunked_rows(conn, run_select, sorted_case_ids):
            run_ids.add(int(r["id"]))
            if r["author_id"]:
                author_ids.add(str(r["author_id"]))
            if has_hw_snap_col and r["hw_snapshot_hash"]:
                hw_snapshot_hashes.add(str(r["hw_snapshot_hash"]).strip())

    if run_ids:
        for r in _fetch_chunked_rows(
            conn,
            "SELECT capture_id FROM src.lnk_run_capture WHERE test_run_id IN ({ph});",
            sorted(run_ids),
        ):
            capture_ids.add(int(r["capture_id"]))

    if capture_ids:
        for r in _fetch_chunked_rows(
            conn,
            "SELECT author_id FROM src.hub_capture WHERE id IN ({ph});",
            sorted(capture_ids),
        ):
            if r["author_id"]:
                author_ids.add(str(r["author_id"]))

    if tech_cfg_ids:
        for r in _fetch_chunked_rows(
            conn,
            "SELECT technology_id FROM src.pipeline_tech_config WHERE id IN ({ph});",
            sorted(tech_cfg_ids),
        ):
            tech_ids.add(int(r["technology_id"]))

    if app_ids:
        for r in _fetch_chunked_rows(
            conn,
            "SELECT technology_id FROM src.lnk_app_supported_tech WHERE application_id IN ({ph});",
            sorted(app_ids),
        ):
            tech_ids.add(int(r["technology_id"]))

    # Collect system_profiles and authors referenced by selected component_profiles
    if component_profile_ids and "component_profiles" in src_tables:
        for r in _fetch_chunked_rows(
            conn,
            "SELECT hardware_id, author_id FROM src.component_profiles WHERE id IN ({ph});",
            sorted(component_profile_ids),
        ):
            if r["hardware_id"] is not None:
                sys_ids.add(int(r["hardware_id"]))
            if r["author_id"]:
                author_ids.add(str(r["author_id"]))

    # Collect authors referenced by selected Tier 2 hardware rows
    for tbl, id_set in (
        ("operating_system", os_ids),
        ("system_profile", sys_ids),
        ("display", disp_ids),
        ("peripheral", periph_ids),
    ):
        if id_set:
            for r in _fetch_chunked_rows(
                conn,
                f"SELECT author_id FROM src.{tbl} WHERE id IN ({{ph}});",
                sorted(id_set),
            ):
                if r["author_id"]:
                    author_ids.add(str(r["author_id"]))

    return {
        "filtered": {1},
        "project_ids": project_ids,
        "case_ids": case_ids,
        "run_ids": run_ids,
        "capture_ids": capture_ids,
        "os_ids": os_ids,
        "sys_ids": sys_ids,
        "disp_ids": disp_ids,
        "periph_ids": periph_ids,
        "app_ids": app_ids,
        "app_ver_ids": app_ver_ids,
        "app_preset_ids": app_preset_ids,
        "app_scene_ids": app_scene_ids,
        "tech_cfg_ids": tech_cfg_ids,
        "tech_ids": tech_ids,
        "author_ids": author_ids,
        "hw_snapshot_hashes": hw_snapshot_hashes,
        "component_profile_ids": component_profile_ids,
    }


def _select_src_rows(
    conn: sqlite3.Connection,
    table: str,
    id_filter: set[int] | None,
    *,
    order_by: str = "id ASC",
) -> list[dict[str, Any]]:
    if id_filter is None:
        return [dict(r) for r in conn.execute(f"SELECT * FROM src.{table} ORDER BY {order_by};").fetchall()]
    if not id_filter:
        return []
    rows = [
        dict(r)
        for r in _fetch_chunked_rows(
            conn,
            f"SELECT * FROM src.{table} WHERE id IN ({{ph}});",
            sorted(int(x) for x in id_filter),
        )
    ]
    rows.sort(key=lambda r: int(r["id"]))
    return rows


def _ensure_author_present(
    conn: sqlite3.Connection,
    author_id: str | None,
    known_authors: set[str],
    report: MergeReport,
) -> str | None:
    """Guarantee a non-null `author_id` exists in `main.hub_author` before inserting referencing rows."""
    clean = str(author_id or "").strip()
    if not clean:
        return None
    if clean in known_authors:
        return clean
    now = utc_now_iso()
    conn.execute(
        """
        INSERT OR IGNORE INTO main.hub_author (author_id, display_name, created_at, updated_at)
        VALUES (?, ?, ?, ?);
        """,
        (clean, "Unknown Author", now, now),
    )
    known_authors.add(clean)
    report.authors_added += 1
    return clean


def _insert_row_returning_id(
    conn: sqlite3.Connection,
    table: str,
    row_dict: dict[str, Any],
) -> int:
    cols = list(row_dict.keys())
    vals = [row_dict[c] for c in cols]
    col_sql = ", ".join(cols)
    ph_sql = ", ".join("?" for _ in cols)
    cur = conn.execute(f"INSERT INTO main.{table} ({col_sql}) VALUES ({ph_sql});", vals)
    return int(cur.lastrowid)


def _merge_authors(
    conn: sqlite3.Connection,
    scope: dict[str, Any],
    report: MergeReport,
) -> set[str]:
    """Phase A: Upsert incoming `hub_author` rows without overwriting local user's own display name."""
    local_author_id = get_db_local_author_id(conn)
    existing = {
        str(r["author_id"]): dict(r)
        for r in conn.execute("SELECT author_id, display_name, updated_at FROM main.hub_author;").fetchall()
    }
    known_authors = set(existing.keys())

    if scope.get("filtered") is None:
        src_authors = [dict(r) for r in conn.execute("SELECT * FROM src.hub_author ORDER BY author_id ASC;").fetchall()]
    else:
        wanted: set[str] = set(scope.get("author_ids") or set())
        if not wanted:
            return known_authors
        src_authors = [
            dict(r)
            for r in _fetch_chunked_rows(
                conn,
                "SELECT * FROM src.hub_author WHERE author_id IN ({ph});",
                sorted(wanted),
            )
        ]
        src_authors.sort(key=lambda r: str(r["author_id"]))

    for row in src_authors:
        aid = str(row["author_id"]).strip()
        if not aid:
            continue
        disp = str(row.get("display_name") or "").strip() or "Unknown Author"
        c_at = str(row.get("created_at") or utc_now_iso())
        u_at = str(row.get("updated_at") or c_at)
        ex = existing.get(aid)
        if ex is None:
            conn.execute(
                """
                INSERT INTO main.hub_author (author_id, display_name, created_at, updated_at)
                VALUES (?, ?, ?, ?);
                """,
                (aid, disp, c_at, u_at),
            )
            known_authors.add(aid)
            existing[aid] = {"author_id": aid, "display_name": disp, "updated_at": u_at}
            report.authors_added += 1
        elif aid != local_author_id:
            # Never overwrite local user's own display name; for remote authors compare UTC timestamps
            in_ts = parse_timestamp_utc(u_at)
            ex_ts = parse_timestamp_utc(ex.get("updated_at"))
            is_newer = (in_ts is not None and (ex_ts is None or in_ts > ex_ts)) or (
                in_ts is None and ex_ts is None and u_at > str(ex.get("updated_at") or "")
            )
            if is_newer and disp != str(ex.get("display_name") or ""):
                conn.execute(
                    "UPDATE main.hub_author SET display_name = ?, updated_at = ? WHERE author_id = ?;",
                    (disp, u_at, aid),
                )
    return known_authors


def _merge_tier1_catalog(
    conn: sqlite3.Connection,
    scope: dict[str, Any],
    report: MergeReport,
) -> dict[str, dict[int, int]]:
    """Phase B: Conform Tier 1 catalog tables by canonical slug / natural key in strict FK order."""
    is_filtered = scope.get("filtered") is not None
    maps: dict[str, dict[int, int]] = {
        "pipeline_technology": {},
        "pipeline_tech_config": {},
        "application": {},
        "application_version": {},
        "application_scene": {},
        "application_setting_def": {},
        "application_presets": {},
    }

    # 1. pipeline_technology (match by slug, fallback LOWER(TRIM(name)))
    ex_techs = [dict(r) for r in conn.execute("SELECT * FROM main.pipeline_technology;").fetchall()]
    tech_by_slug = {str(r["slug"]).strip(): int(r["id"]) for r in ex_techs if str(r.get("slug") or "").strip()}
    tech_by_name = {str(r["name"]).strip().lower(): int(r["id"]) for r in ex_techs}
    used_tech_slugs = set(tech_by_slug.keys())

    src_techs = _select_src_rows(
        conn,
        "pipeline_technology",
        scope["tech_ids"] if is_filtered else None,
    )
    for row in src_techs:
        src_id = int(row["id"])
        slug = str(row.get("slug") or "").strip()
        name = str(row["name"]).strip()
        local_id = tech_by_slug.get(slug) if slug else None
        if local_id is None:
            local_id = tech_by_name.get(name.lower())
        if local_id is None:
            ins_slug = deduplicate_catalog_slug(slug or slugify_catalog_key(name, fallback="tech"), used_tech_slugs)
            local_id = _insert_row_returning_id(
                conn,
                "pipeline_technology",
                {
                    "slug": ins_slug,
                    "name": name,
                    "vendor": row["vendor"],
                    "integration_layer": row["integration_layer"],
                    "mechanism": row["mechanism"],
                    "stage_category": row.get("stage_category") or "other",
                    "reduces_latency": int(row.get("reduces_latency") or 0),
                    "generates_frames": int(row.get("generates_frames") or 0),
                    "upscales_frames": int(row.get("upscales_frames") or 0),
                    "denoises_frames": int(row.get("denoises_frames") or 0),
                    "origin": row.get("origin") or "local",
                },
            )
            tech_by_slug[ins_slug] = local_id
            tech_by_name[name.lower()] = local_id
            report.catalog_added += 1
        maps["pipeline_technology"][src_id] = local_id

    # Lookup target tech slug by local_id for deterministic fallback config slugs
    local_tech_slug_by_id = {
        int(r["id"]): str(r["slug"] or slugify_catalog_key(r["name"], fallback="tech"))
        for r in conn.execute("SELECT id, slug, name FROM main.pipeline_technology;").fetchall()
    }

    # 2. pipeline_tech_config (match by canonical parameter tuple first to avoid slug collisions mis-mapping configs)
    ex_cfgs = [dict(r) for r in conn.execute("SELECT * FROM main.pipeline_tech_config;").fetchall()]
    cfg_by_slug = {str(r["slug"]).strip(): int(r["id"]) for r in ex_cfgs if str(r.get("slug") or "").strip()}
    cfg_by_tup = {_cfg_identity_tuple(r): int(r["id"]) for r in ex_cfgs}
    used_cfg_slugs = set(cfg_by_slug.keys())

    src_cfgs = _select_src_rows(
        conn,
        "pipeline_tech_config",
        scope["tech_cfg_ids"] if is_filtered else None,
    )
    for row in src_cfgs:
        src_id = int(row["id"])
        local_tech_id = maps["pipeline_technology"][int(row["technology_id"])]
        remapped = {
            "technology_id": local_tech_id,
            "app_version": row.get("app_version"),
            "model_version": row.get("model_version"),
            "quality_preset": row.get("quality_preset"),
            "scaling_mode": row.get("scaling_mode"),
            "render_scale_pct": row.get("render_scale_pct"),
            "model_preset": row.get("model_preset"),
            "model_variant": row.get("model_variant"),
            "instruction": row.get("instruction"),
            "mode": row.get("mode") or "ON",
            "multiplier": row.get("multiplier"),
            "target_fps": row.get("target_fps"),
            "extra_params": canonical_json_str(row.get("extra_params")),
        }
        slug = str(row.get("slug") or "").strip()
        cand_tup = _cfg_identity_tuple(remapped)

        local_id = cfg_by_tup.get(cand_tup)
        if local_id is None:
            t_slug = local_tech_slug_by_id.get(local_tech_id, f"tech_{local_tech_id}")
            base_slug = slug or build_pipeline_config_slug(t_slug, remapped)
            if base_slug in used_cfg_slugs:
                report.warnings.append(
                    f"Pipeline config slug '{base_slug}' collided with a different local config; "
                    "inserted with a disambiguated slug to preserve exact pipeline parameters."
                )
            ins_slug = deduplicate_catalog_slug(base_slug, used_cfg_slugs)
            local_id = _insert_row_returning_id(
                conn,
                "pipeline_tech_config",
                {
                    "slug": ins_slug,
                    **remapped,
                    "origin": row.get("origin") or "local",
                },
            )
            cfg_by_slug[ins_slug] = local_id
            cfg_by_tup[cand_tup] = local_id
            report.catalog_added += 1
        maps["pipeline_tech_config"][src_id] = local_id

    # 3. application (match by slug, fallback LOWER(TRIM(title)))
    ex_apps = [dict(r) for r in conn.execute("SELECT * FROM main.application;").fetchall()]
    app_by_slug = {str(r["slug"]).strip(): int(r["id"]) for r in ex_apps if str(r.get("slug") or "").strip()}
    app_by_title = {str(r["title"]).strip().lower(): int(r["id"]) for r in ex_apps}
    used_app_slugs = set(app_by_slug.keys())

    src_apps = _select_src_rows(
        conn,
        "application",
        scope["app_ids"] if is_filtered else None,
    )
    for row in src_apps:
        src_id = int(row["id"])
        slug = str(row.get("slug") or "").strip()
        title = str(row["title"]).strip()
        local_id = app_by_slug.get(slug) if slug else None
        if local_id is None:
            local_id = app_by_title.get(title.lower())
        if local_id is None:
            ins_slug = deduplicate_catalog_slug(slug or slugify_catalog_key(title, fallback="app"), used_app_slugs)
            local_id = _insert_row_returning_id(
                conn,
                "application",
                {
                    "slug": ins_slug,
                    "title": title,
                    "executable_name": row.get("executable_name"),
                    "version": row.get("version"),
                    "tech_compat_configured": int(row.get("tech_compat_configured") or 0),
                    "origin": row.get("origin") or "local",
                },
            )
            app_by_slug[ins_slug] = local_id
            app_by_title[title.lower()] = local_id
            report.catalog_added += 1
        maps["application"][src_id] = local_id

    # 4. application_version (match by (application_id, LOWER(TRIM(version_label))))
    ex_vers = {
        (int(r["application_id"]), str(r["version_label"]).strip().lower()): int(r["id"])
        for r in conn.execute("SELECT id, application_id, version_label FROM main.application_version;").fetchall()
    }
    src_vers = _select_src_rows(
        conn,
        "application_version",
        scope["app_ver_ids"] if is_filtered else None,
    )
    for row in src_vers:
        src_id = int(row["id"])
        src_app_id = int(row["application_id"])
        if src_app_id not in maps["application"]:
            continue
        local_app_id = maps["application"][src_app_id]
        v_label = str(row["version_label"]).strip()
        key = (local_app_id, v_label.lower())
        local_id = ex_vers.get(key)
        if local_id is None:
            local_id = _insert_row_returning_id(
                conn,
                "application_version",
                {
                    "application_id": local_app_id,
                    "version_label": v_label,
                    "release_notes": row.get("release_notes"),
                    "created_at": row.get("created_at") or utc_now_iso(),
                    "origin": row.get("origin") or "local",
                },
            )
            ex_vers[key] = local_id
            report.catalog_added += 1
        maps["application_version"][src_id] = local_id

    # 5. application_scene (match by (application_id, slug), fallback (application_id, LOWER(TRIM(name))))
    ex_scenes = [dict(r) for r in conn.execute("SELECT id, application_id, slug, name FROM main.application_scene;").fetchall()]
    sc_by_slug = {
        (int(r["application_id"]), str(r["slug"]).strip()): int(r["id"])
        for r in ex_scenes
        if str(r.get("slug") or "").strip()
    }
    sc_by_name = {
        (int(r["application_id"]), str(r["name"]).strip().lower()): int(r["id"])
        for r in ex_scenes
    }
    used_sc_slugs_by_app: dict[int, set[str]] = {}
    for aid, sl in sc_by_slug:
        used_sc_slugs_by_app.setdefault(aid, set()).add(sl)

    src_scenes = _select_src_rows(
        conn,
        "application_scene",
        scope["app_scene_ids"] if is_filtered else None,
    )
    for row in src_scenes:
        src_id = int(row["id"])
        src_app_id = int(row["application_id"])
        if src_app_id not in maps["application"]:
            continue
        local_app_id = maps["application"][src_app_id]
        slug = str(row.get("slug") or "").strip()
        name = str(row["name"]).strip()
        local_id = sc_by_slug.get((local_app_id, slug)) if slug else None
        if local_id is None:
            local_id = sc_by_name.get((local_app_id, name.lower()))
        if local_id is None:
            used_set = used_sc_slugs_by_app.setdefault(local_app_id, set())
            ins_slug = deduplicate_catalog_slug(slug or slugify_catalog_key(name, fallback="scene"), used_set)
            local_id = _insert_row_returning_id(
                conn,
                "application_scene",
                {
                    "application_id": local_app_id,
                    "slug": ins_slug,
                    "name": name,
                    "load_profile": row.get("load_profile"),
                    "route_notes": row.get("route_notes"),
                    "created_at": row.get("created_at") or utc_now_iso(),
                    "origin": row.get("origin") or "local",
                },
            )
            sc_by_slug[(local_app_id, ins_slug)] = local_id
            sc_by_name[(local_app_id, name.lower())] = local_id
            report.catalog_added += 1
        maps["application_scene"][src_id] = local_id

    # 6. application_setting_def (all setting defs for mapped applications; match by (application_id, setting_key))
    ex_defs = {
        (int(r["application_id"]), str(r["setting_key"]).strip()): int(r["id"])
        for r in conn.execute("SELECT id, application_id, setting_key FROM main.application_setting_def;").fetchall()
    }
    if not is_filtered:
        src_defs = [dict(r) for r in conn.execute("SELECT * FROM src.application_setting_def ORDER BY id ASC;").fetchall()]
    elif maps["application"]:
        src_defs = [
            dict(r)
            for r in _fetch_chunked_rows(
                conn,
                "SELECT * FROM src.application_setting_def WHERE application_id IN ({ph});",
                sorted(maps["application"].keys()),
            )
        ]
        src_defs.sort(key=lambda r: (int(r.get("sort_order") or 0), int(r["id"])))
    else:
        src_defs = []

    for row in src_defs:
        src_id = int(row["id"])
        local_app_id = maps["application"][int(row["application_id"])]
        skey = str(row["setting_key"]).strip()
        local_id = ex_defs.get((local_app_id, skey))
        if local_id is None:
            local_id = _insert_row_returning_id(
                conn,
                "application_setting_def",
                {
                    "application_id": local_app_id,
                    "setting_key": skey,
                    "display_label": row["display_label"],
                    "value_type": row.get("value_type") or "choice",
                    "allowed_values_json": row.get("allowed_values_json") or "[]",
                    "sort_order": int(row.get("sort_order") or 0),
                    "origin": row.get("origin") or "local",
                },
            )
            ex_defs[(local_app_id, skey)] = local_id
            report.catalog_added += 1
        maps["application_setting_def"][src_id] = local_id

    # 7. application_presets (match by (application_id, slug/name) when settings are compatible; disambiguate conflicting local presets)
    ex_presets = [
        dict(r)
        for r in conn.execute("SELECT id, application_id, slug, name, settings_json FROM main.application_presets;").fetchall()
    ]
    pr_by_slug: dict[tuple[int, str], dict[str, Any]] = {
        (int(r["application_id"]), str(r["slug"]).strip()): r
        for r in ex_presets
        if str(r.get("slug") or "").strip()
    }
    pr_by_name: dict[tuple[int, str], dict[str, Any]] = {
        (int(r["application_id"]), str(r["name"]).strip().lower()): r
        for r in ex_presets
    }
    pr_by_app_settings: dict[tuple[int, str], int] = {}
    used_pr_slugs_by_app: dict[int, set[str]] = {}
    used_pr_names_by_app: dict[int, set[str]] = {}
    for r in ex_presets:
        aid = int(r["application_id"])
        sl = str(r.get("slug") or "").strip()
        if sl:
            used_pr_slugs_by_app.setdefault(aid, set()).add(sl)
        nm_low = str(r.get("name") or "").strip().lower()
        if nm_low:
            used_pr_names_by_app.setdefault(aid, set()).add(nm_low)
        c_json = canonical_json_str(r.get("settings_json"))
        if c_json is not None:
            pr_by_app_settings.setdefault((aid, c_json), int(r["id"]))

    src_presets = _select_src_rows(
        conn,
        "application_presets",
        scope["app_preset_ids"] if is_filtered else None,
    )
    for row in src_presets:
        src_id = int(row["id"])
        src_app_id = int(row["application_id"])
        if src_app_id not in maps["application"]:
            continue
        local_app_id = maps["application"][src_app_id]
        slug = str(row.get("slug") or "").strip()
        name = str(row["name"]).strip()
        src_settings = canonical_json_str(row.get("settings_json"))

        matched_row = pr_by_slug.get((local_app_id, slug)) if slug else None
        if matched_row is None:
            matched_row = pr_by_name.get((local_app_id, name.lower()))

        local_id: int | None = None
        ins_name = name
        if matched_row is not None:
            ex_settings = canonical_json_str(matched_row.get("settings_json"))
            if src_settings == ex_settings or src_settings is None or ex_settings is None:
                local_id = int(matched_row["id"])
            else:
                # Re-use an already-imported preset with identical settings if present (preserves idempotency!)
                existing_same = pr_by_app_settings.get((local_app_id, src_settings))
                if existing_same is not None:
                    local_id = existing_same
                else:
                    used_names = used_pr_names_by_app.setdefault(local_app_id, set())
                    cand_name = f"{name} (imported)"
                    n_idx = 2
                    while cand_name.lower() in used_names:
                        cand_name = f"{name} (imported {n_idx})"
                        n_idx += 1
                    ins_name = cand_name
                    report.warnings.append(
                        f"Preset '{name}' had different settings_json than the local preset; "
                        f"saved as '{ins_name}' to avoid conflating baseline settings."
                    )

        if local_id is None:
            used_set = used_pr_slugs_by_app.setdefault(local_app_id, set())
            ins_slug = deduplicate_catalog_slug(slug or slugify_catalog_key(ins_name, fallback="preset"), used_set)
            local_id = _insert_row_returning_id(
                conn,
                "application_presets",
                {
                    "application_id": local_app_id,
                    "slug": ins_slug,
                    "name": ins_name,
                    "settings_json": src_settings,
                    "origin": row.get("origin") or "local",
                },
            )
            inserted_row = {
                "id": local_id,
                "application_id": local_app_id,
                "slug": ins_slug,
                "name": ins_name,
                "settings_json": src_settings,
            }
            pr_by_slug[(local_app_id, ins_slug)] = inserted_row
            pr_by_name[(local_app_id, ins_name.lower())] = inserted_row
            used_pr_names_by_app.setdefault(local_app_id, set()).add(ins_name.lower())
            if src_settings is not None:
                pr_by_app_settings.setdefault((local_app_id, src_settings), local_id)
            report.catalog_added += 1
        maps["application_presets"][src_id] = local_id

    # 8. lnk_app_supported_tech (additive)
    if not is_filtered:
        src_links = conn.execute(
            "SELECT application_id, technology_id FROM src.lnk_app_supported_tech;"
        ).fetchall()
    elif maps["application"]:
        src_links = _fetch_chunked_rows(
            conn,
            "SELECT application_id, technology_id FROM src.lnk_app_supported_tech WHERE application_id IN ({ph});",
            sorted(maps["application"].keys()),
        )
    else:
        src_links = []

    for r in src_links:
        src_aid = int(r["application_id"])
        src_tid = int(r["technology_id"])
        if src_aid in maps["application"] and src_tid in maps["pipeline_technology"]:
            cur = conn.execute(
                "INSERT OR IGNORE INTO main.lnk_app_supported_tech (application_id, technology_id) VALUES (?, ?);",
                (maps["application"][src_aid], maps["pipeline_technology"][src_tid]),
            )
            if cur.rowcount and cur.rowcount > 0:
                report.catalog_added += 1

    return maps


def _merge_tier2_hardware(
    conn: sqlite3.Connection,
    scope: dict[str, Any],
    known_authors: set[str],
    report: MergeReport,
) -> dict[str, dict[int, int]]:
    """Phase C: Conform Tier 2 hardware inventory strictly by `uid`."""
    is_filtered = scope.get("filtered") is not None
    scope_key_map = {
        "operating_system": "os_ids",
        "system_profile": "sys_ids",
        "display": "disp_ids",
        "peripheral": "periph_ids",
    }
    hw_maps: dict[str, dict[int, int]] = {tbl: {} for tbl in TIER2_TABLES}

    for tbl in TIER2_TABLES:
        main_cols = [c for c in _table_columns(conn, tbl, "main") if c != "id"]
        src_cols = set(_table_columns(conn, tbl, "src"))
        copy_cols = [c for c in main_cols if c in src_cols]

        existing_by_uid = {
            str(r["uid"]): int(r["id"])
            for r in conn.execute(f"SELECT id, uid FROM main.{tbl} WHERE uid IS NOT NULL;").fetchall()
        }
        src_rows = _select_src_rows(
            conn,
            tbl,
            scope[scope_key_map[tbl]] if is_filtered else None,
        )
        for row in src_rows:
            src_id = int(row["id"])
            uid = str(row["uid"]).strip()
            local_id = existing_by_uid.get(uid)
            if local_id is not None:
                hw_maps[tbl][src_id] = local_id
                report.hardware_reused += 1
                continue

            payload = {c: row.get(c) for c in copy_cols}
            if "author_id" in payload:
                payload["author_id"] = _ensure_author_present(
                    conn, payload.get("author_id"), known_authors, report
                )
            new_id = _insert_row_returning_id(conn, tbl, payload)
            existing_by_uid[uid] = new_id
            hw_maps[tbl][src_id] = new_id
            report.hardware_added += 1

    return hw_maps


def _copy_capture_satellites(
    conn: sqlite3.Connection,
    src_capture_id: int,
    new_capture_id: int,
    sat_copy_specs: list[tuple[str, list[str]]],
) -> int:
    """Copy all satellite rows (including compressed binary BLOBs) verbatim from `src` to `main`."""
    copied = 0
    for sat_tbl, non_cap_cols in sat_copy_specs:
        if non_cap_cols:
            col_list = ", ".join(non_cap_cols)
            cur = conn.execute(
                f"""
                INSERT INTO main.{sat_tbl} (capture_id, {col_list})
                SELECT ?, {col_list}
                FROM src.{sat_tbl}
                WHERE capture_id = ?;
                """,
                (new_capture_id, src_capture_id),
            )
        else:
            cur = conn.execute(
                f"INSERT INTO main.{sat_tbl} (capture_id) SELECT ? FROM src.{sat_tbl} WHERE capture_id = ?;",
                (new_capture_id, src_capture_id),
            )
        if cur.rowcount and cur.rowcount > 0:
            copied += int(cur.rowcount)
    return copied


def _merge_component_profiles(
    conn: sqlite3.Connection,
    scope: dict[str, Any],
    hw_maps: dict[str, dict[int, int]],
    known_authors: set[str],
    report: MergeReport,
) -> dict[int, int]:
    """Conform 4-domain ``component_profiles`` + ``sat_*_profile`` satellites by ``(domain, config_hash)``,
    disambiguating colliding names cleanly."""
    main_tables = _table_names(conn, "main")
    src_tables = _table_names(conn, "src")
    if "component_profiles" not in main_tables or "component_profiles" not in src_tables:
        return {}

    is_filtered = scope.get("filtered") is not None
    src_rows = _select_src_rows(
        conn,
        "component_profiles",
        scope.get("component_profile_ids") if is_filtered else None,
    )
    if not src_rows:
        return {}

    # Batch-load all incoming domain satellites
    src_sat_by_id: dict[int, dict[str, Any]] = {}
    src_ids_by_domain: dict[str, list[int]] = {}
    for r in src_rows:
        src_ids_by_domain.setdefault(str(r["domain"]), []).append(int(r["id"]))
    for dom, pids in src_ids_by_domain.items():
        sat_tbl = COMPONENT_SATELLITE_TABLES.get(dom)
        if not sat_tbl or sat_tbl not in src_tables:
            continue
        fields = COMPONENT_SATELLITE_FIELDS[dom]
        for srow in _fetch_chunked_rows(
            conn,
            f"SELECT * FROM src.{sat_tbl} WHERE component_profile_id IN ({{ph}});",
            pids,
        ):
            sd = dict(srow)
            pid = int(sd["component_profile_id"])
            src_sat_by_id[pid] = {f: sd.get(f) for f in fields}

    main_cols = [c for c in _table_columns(conn, "component_profiles", "main") if c != "id"]
    src_cols = set(_table_columns(conn, "component_profiles", "src"))
    copy_cols = [c for c in main_cols if c in src_cols]

    ex_rows = [dict(r) for r in conn.execute("SELECT * FROM main.component_profiles;").fetchall()]
    by_domain_hash: dict[tuple[str, str], int] = {
        (str(r["domain"]), str(r["config_hash"])): int(r["id"]) for r in ex_rows
    }
    used_names_by_domain: dict[str, set[str]] = {}
    used_uids: set[str] = set()
    for r in ex_rows:
        dom = str(r["domain"])
        used_names_by_domain.setdefault(dom, set()).add(str(r.get("name") or "").strip().lower())
        if str(r.get("uid") or "").strip():
            used_uids.add(str(r["uid"]).strip())

    profile_map: dict[int, int] = {}
    for row in src_rows:
        src_id = int(row["id"])
        dom = str(row["domain"]).strip().lower()
        if dom not in COMPONENT_SATELLITE_TABLES:
            continue
        sat_dict = normalize_component_satellite(dom, src_sat_by_id.get(src_id, {}))
        cfg_hash = compute_component_profile_hash(dom, sat_dict, row.get("extra_json"))

        # 1. Exact (domain, config_hash) deduplication -> idempotent match
        local_id = by_domain_hash.get((dom, cfg_hash))
        if local_id is not None:
            profile_map[src_id] = local_id
            continue

        # 2. Disambiguate colliding names within the same domain when config differs
        dom_names = used_names_by_domain.setdefault(dom, set())
        ins_name = str(row.get("name") or "").strip() or f"{dom.upper()} #{src_id}"
        if ins_name.lower() in dom_names:
            cand_name = f"{ins_name} (imported)"
            n_idx = 2
            while cand_name.lower() in dom_names:
                cand_name = f"{ins_name} (imported {n_idx})"
                n_idx += 1
            report.warnings.append(
                f"{dom.capitalize()} profile '{ins_name}' had different parameters than the local profile; "
                f"saved as '{cand_name}' to avoid conflating profile specs."
            )
            ins_name = cand_name

        remapped_hw_id = (
            hw_maps["system_profile"].get(int(row["hardware_id"]))
            if row.get("hardware_id") is not None
            else None
        )
        src_uid = str(row.get("uid") or "").strip()
        payload = {c: row.get(c) for c in copy_cols}
        payload["domain"] = dom
        payload["name"] = ins_name
        payload["config_hash"] = cfg_hash
        if "hardware_id" in payload:
            payload["hardware_id"] = remapped_hw_id
        if "uid" in payload:
            if not src_uid or src_uid in used_uids:
                payload["uid"] = generate_uuid4()
            used_uids.add(str(payload["uid"]))
        if "author_id" in payload:
            payload["author_id"] = _ensure_author_present(
                conn, payload.get("author_id"), known_authors, report
            )
        if "created_at" in payload and not payload.get("created_at"):
            payload["created_at"] = utc_now_iso()
        if "updated_at" in payload and not payload.get("updated_at"):
            payload["updated_at"] = payload.get("created_at") or utc_now_iso()

        new_id = _insert_row_returning_id(conn, "component_profiles", payload)

        sat_tbl = COMPONENT_SATELLITE_TABLES[dom]
        sat_fields = COMPONENT_SATELLITE_FIELDS[dom]
        all_sat_cols = ("component_profile_id",) + sat_fields
        ph = ", ".join("?" for _ in all_sat_cols)
        conn.execute(
            f"INSERT INTO main.{sat_tbl} ({', '.join(all_sat_cols)}) VALUES ({ph});",
            [new_id] + [sat_dict[f] for f in sat_fields],
        )

        by_domain_hash[(dom, cfg_hash)] = new_id
        dom_names.add(ins_name.lower())
        profile_map[src_id] = new_id
        report.component_profiles_added += 1

    return profile_map


def _merge_tier3_observational(
    conn: sqlite3.Connection,
    scope: dict[str, Any],
    cat_maps: dict[str, dict[int, int]],
    hw_maps: dict[str, dict[int, int]],
    profile_map: dict[int, int],
    known_authors: set[str],
    report: MergeReport,
) -> None:
    """Phase D: Conform Projects -> Test Cases -> Captures+Satellites -> Test Runs -> Links & Queue."""
    is_filtered = scope.get("filtered") is not None

    # --- 1. Projects (match by uid) ---
    proj_main_cols = [c for c in _table_columns(conn, "project", "main") if c != "id"]
    proj_src_cols = set(_table_columns(conn, "project", "src"))
    proj_copy_cols = [c for c in proj_main_cols if c in proj_src_cols]

    existing_proj_by_uid = {
        str(r["uid"]): int(r["id"])
        for r in conn.execute("SELECT id, uid FROM main.project WHERE uid IS NOT NULL;").fetchall()
    }
    proj_map: dict[int, int] = {}
    src_projects = _select_src_rows(
        conn,
        "project",
        scope["project_ids"] if is_filtered else None,
    )
    for row in src_projects:
        src_id = int(row["id"])
        uid = str(row["uid"]).strip()
        local_id = existing_proj_by_uid.get(uid)
        if local_id is not None:
            proj_map[src_id] = local_id
            report.projects_matched += 1
            continue
        payload = {c: row.get(c) for c in proj_copy_cols}
        if "queue_group_by_json" in proj_main_cols and "queue_group_by_json" not in proj_src_cols:
            legacy_bbs = row.get("block_queue_by_scene")
            payload["queue_group_by_json"] = '["scene"]' if (legacy_bbs is None or bool(int(legacy_bbs))) else "[]"
        if "queue_group_scope" in proj_main_cols and "queue_group_scope" not in proj_src_cols:
            payload["queue_group_scope"] = "within_block"
        if "restart_warn_mode" in proj_main_cols and "restart_warn_mode" not in proj_src_cols:
            legacy_rr = row.get("require_restart_between_cases")
            payload["restart_warn_mode"] = "every_case" if (legacy_rr is None or bool(int(legacy_rr))) else "off"
        if "author_id" in payload:
            payload["author_id"] = _ensure_author_present(
                conn, payload.get("author_id"), known_authors, report
            )
        new_id = _insert_row_returning_id(conn, "project", payload)
        existing_proj_by_uid[uid] = new_id
        proj_map[src_id] = new_id
        report.projects_added += 1

    # --- 2. Test Cases + lnk_case_tech_config (match test_case strictly by uid) ---
    tc_main_cols = [c for c in _table_columns(conn, "test_case", "main") if c != "id"]
    tc_src_cols = set(_table_columns(conn, "test_case", "src"))
    tc_copy_cols = [c for c in tc_main_cols if c in tc_src_cols]

    has_tc_baseline_main = "is_baseline" in tc_main_cols
    has_tc_baseline_src = "is_baseline" in tc_src_cols
    has_tc_updated_main = "updated_at" in tc_main_cols
    has_tc_updated_src = "updated_at" in tc_src_cols

    tc_base_sel = ", is_baseline" if has_tc_baseline_main else ", 0 AS is_baseline"
    tc_upd_sel = ", updated_at" if has_tc_updated_main else ", NULL AS updated_at"
    existing_tc_by_uid: dict[str, tuple[int, int, str | None]] = {
        str(r["uid"]): (int(r["id"]), int(r["is_baseline"] or 0), r["updated_at"])
        for r in conn.execute(
            f"SELECT id, uid{tc_base_sel}{tc_upd_sel} FROM main.test_case WHERE uid IS NOT NULL;"
        ).fetchall()
    }
    case_map: dict[int, int] = {}
    src_cases = _select_src_rows(
        conn,
        "test_case",
        scope["case_ids"] if is_filtered else None,
    )

    # Pre-fetch src.lnk_case_tech_config grouped by src test_case_id
    src_case_links: dict[int, list[tuple[int, int]]] = {}
    if src_cases:
        if is_filtered:
            link_rows = _fetch_chunked_rows(
                conn,
                """
                SELECT test_case_id, tech_config_id, pipeline_order
                FROM src.lnk_case_tech_config
                WHERE test_case_id IN ({ph});
                """,
                [int(r["id"]) for r in src_cases],
            )
        else:
            link_rows = conn.execute(
                """
                SELECT test_case_id, tech_config_id, pipeline_order
                FROM src.lnk_case_tech_config
                ORDER BY test_case_id ASC, pipeline_order ASC;
                """
            ).fetchall()
        for lr in link_rows:
            src_case_links.setdefault(int(lr["test_case_id"]), []).append(
                (int(lr["pipeline_order"]), int(lr["tech_config_id"]))
            )
        for links in src_case_links.values():
            links.sort(key=lambda pair: pair[0])

    # Pre-fetch src.lnk_test_case_profile grouped by src test_case_id
    src_tables_chk = _table_names(conn, "src")
    main_tables_chk = _table_names(conn, "main")
    src_case_profile_links: dict[int, list[tuple[str, int]]] = {}
    if src_cases and "lnk_test_case_profile" in src_tables_chk and "lnk_test_case_profile" in main_tables_chk:
        if is_filtered:
            p_link_rows = _fetch_chunked_rows(
                conn,
                """
                SELECT test_case_id, domain, component_profile_id
                FROM src.lnk_test_case_profile
                WHERE test_case_id IN ({ph});
                """,
                [int(r["id"]) for r in src_cases],
            )
        else:
            p_link_rows = conn.execute(
                """
                SELECT test_case_id, domain, component_profile_id
                FROM src.lnk_test_case_profile
                ORDER BY test_case_id ASC, domain ASC;
                """
            ).fetchall()
        for plr in p_link_rows:
            src_case_profile_links.setdefault(int(plr["test_case_id"]), []).append(
                (str(plr["domain"]), int(plr["component_profile_id"]))
            )

    def _remap_opt(mapping: dict[int, int], raw_val: Any) -> int | None:
        if raw_val is None:
            return None
        return mapping[int(raw_val)]

    for row in src_cases:
        src_id = int(row["id"])
        uid = str(row["uid"]).strip()
        existing_tc_entry = existing_tc_by_uid.get(uid)
        if existing_tc_entry is not None:
            local_id, local_is_base, local_upd = existing_tc_entry
            case_map[src_id] = local_id
            if has_tc_baseline_main and has_tc_baseline_src and has_tc_updated_main and has_tc_updated_src:
                src_is_base = 1 if int(row.get("is_baseline") or 0) else 0
                src_upd = row.get("updated_at")
                if src_upd and src_is_base != local_is_base:
                    in_ts = parse_timestamp_utc(str(src_upd))
                    ex_ts = parse_timestamp_utc(str(local_upd)) if local_upd else None
                    is_newer = (
                        (in_ts is not None and (ex_ts is None or in_ts > ex_ts))
                        or (in_ts is None and ex_ts is None and str(src_upd) > str(local_upd or ""))
                    )
                    if is_newer:
                        conn.execute(
                            "UPDATE main.test_case SET is_baseline = ?, updated_at = ? WHERE id = ?;",
                            (src_is_base, str(src_upd), local_id),
                        )
                        existing_tc_by_uid[uid] = (local_id, src_is_base, str(src_upd))
            report.cases_skipped += 1
            continue

        payload = {c: row.get(c) for c in tc_copy_cols}
        payload["project_id"] = proj_map[int(row["project_id"])]
        payload["application_id"] = cat_maps["application"][int(row["application_id"])]
        if "application_version_id" in payload:
            payload["application_version_id"] = _remap_opt(
                cat_maps["application_version"], row.get("application_version_id")
            )
        if "application_preset_id" in payload:
            payload["application_preset_id"] = _remap_opt(
                cat_maps["application_presets"], row.get("application_preset_id")
            )
        if "scene_id" in payload:
            payload["scene_id"] = _remap_opt(cat_maps["application_scene"], row.get("scene_id"))
        if "operating_system_id" in payload:
            payload["operating_system_id"] = _remap_opt(
                hw_maps["operating_system"], row.get("operating_system_id")
            )
        if "system_profile_id" in payload:
            payload["system_profile_id"] = _remap_opt(
                hw_maps["system_profile"], row.get("system_profile_id")
            )
        if "display_id" in payload:
            payload["display_id"] = _remap_opt(hw_maps["display"], row.get("display_id"))
        if "peripheral_id" in payload:
            payload["peripheral_id"] = _remap_opt(hw_maps["peripheral"], row.get("peripheral_id"))
        if "author_id" in payload:
            payload["author_id"] = _ensure_author_present(
                conn, payload.get("author_id"), known_authors, report
            )

        # Remap pipeline tech stack and recompute canonical tech_stack_key using target IDs
        remapped_links = [
            (order_idx, cat_maps["pipeline_tech_config"][src_cfg_id])
            for order_idx, src_cfg_id in src_case_links.get(src_id, ())
        ]
        if "tech_stack_key" in payload:
            payload["tech_stack_key"] = ">".join(str(cfg_id) for _, cfg_id in remapped_links)

        new_case_id = _insert_row_returning_id(conn, "test_case", payload)
        if remapped_links:
            conn.executemany(
                """
                INSERT INTO main.lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order)
                VALUES (?, ?, ?);
                """,
                [(new_case_id, cfg_id, order_idx) for order_idx, cfg_id in remapped_links],
            )
        remapped_prof_links = [
            (new_case_id, dom, profile_map[src_pid])
            for dom, src_pid in src_case_profile_links.get(src_id, ())
            if src_pid in profile_map
        ]
        if remapped_prof_links:
            conn.executemany(
                """
                INSERT OR REPLACE INTO main.lnk_test_case_profile (test_case_id, domain, component_profile_id)
                VALUES (?, ?, ?);
                """,
                remapped_prof_links,
            )
        existing_tc_by_uid[uid] = (
            new_case_id,
            1 if int(payload.get("is_baseline") or 0) else 0,
            payload.get("updated_at"),
        )
        case_map[src_id] = new_case_id
        report.cases_added += 1

    # --- 3. Captures (hub_capture) + All 14 Satellites ---
    cap_main_cols = [c for c in _table_columns(conn, "hub_capture", "main") if c != "id"]
    cap_src_cols = set(_table_columns(conn, "hub_capture", "src"))
    cap_copy_cols = [c for c in cap_main_cols if c in cap_src_cols]

    main_tables = _table_names(conn, "main")
    src_tables = _table_names(conn, "src")
    sat_copy_specs: list[tuple[str, list[str]]] = []
    for sat_tbl in SATELLITE_TABLES:
        if sat_tbl not in main_tables or sat_tbl not in src_tables:
            continue
        m_cols = _table_columns(conn, sat_tbl, "main")
        s_cols = set(_table_columns(conn, sat_tbl, "src"))
        omit = {"capture_id"}
        if sat_tbl in _SATELLITES_WITH_AUTOINCREMENT_ID:
            omit.add("id")
        common = [c for c in m_cols if c in s_cols and c not in omit]
        sat_copy_specs.append((sat_tbl, common))

    existing_cap_by_uid = {
        str(r["uid"]): int(r["id"])
        for r in conn.execute("SELECT id, uid FROM main.hub_capture WHERE uid IS NOT NULL;").fetchall()
    }
    existing_cap_by_hash = {
        (str(r["source_system"]), str(r["file_hash"])): int(r["id"])
        for r in conn.execute("SELECT id, source_system, file_hash FROM main.hub_capture;").fetchall()
    }
    cap_map: dict[int, int] = {}
    src_caps = _select_src_rows(
        conn,
        "hub_capture",
        scope["capture_ids"] if is_filtered else None,
    )
    for row in src_caps:
        src_id = int(row["id"])
        uid = str(row["uid"]).strip()
        src_sys = str(row["source_system"])
        f_hash = str(row["file_hash"])

        local_id = existing_cap_by_uid.get(uid)
        if local_id is not None:
            cap_map[src_id] = local_id
            report.captures_skipped += 1
            continue

        hash_match = existing_cap_by_hash.get((src_sys, f_hash))
        if hash_match is not None:
            cap_map[src_id] = hash_match
            report.captures_skipped += 1
            report.warnings.append(
                f"Capture '{row.get('file_name')}' ({src_sys}) matched existing content hash; reused local capture #{hash_match}."
            )
            continue

        payload = {c: row.get(c) for c in cap_copy_cols}
        if "author_id" in payload:
            payload["author_id"] = _ensure_author_present(
                conn, payload.get("author_id"), known_authors, report
            )
        new_cap_id = _insert_row_returning_id(conn, "hub_capture", payload)
        report.satellites_copied += _copy_capture_satellites(conn, src_id, new_cap_id, sat_copy_specs)

        existing_cap_by_uid[uid] = new_cap_id
        existing_cap_by_hash[(src_sys, f_hash)] = new_cap_id
        cap_map[src_id] = new_cap_id
        report.captures_added += 1

    # --- 3B. Hardware Snapshots (content-addressed by snapshot_hash; must precede test_run FK) ---
    if "hardware_snapshots" in main_tables and "hardware_snapshots" in src_tables:
        if not is_filtered:
            src_snaps = conn.execute(
                """
                SELECT snapshot_hash, schema_version, created_at, summary_label, config_json, raw_sources_json
                FROM src.hardware_snapshots
                ORDER BY snapshot_hash ASC;
                """
            ).fetchall()
        else:
            wanted_hashes = sorted(
                h for h in (scope.get("hw_snapshot_hashes") or set()) if str(h).strip()
            )
            src_snaps = (
                _fetch_chunked_rows(
                    conn,
                    """
                    SELECT snapshot_hash, schema_version, created_at, summary_label, config_json, raw_sources_json
                    FROM src.hardware_snapshots
                    WHERE snapshot_hash IN ({ph});
                    """,
                    wanted_hashes,
                )
                if wanted_hashes
                else []
            )
        for s_row in src_snaps:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO main.hardware_snapshots (
                    snapshot_hash, schema_version, created_at, summary_label, config_json, raw_sources_json
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    s_row["snapshot_hash"],
                    int(s_row["schema_version"] or 1),
                    s_row["created_at"],
                    s_row["summary_label"],
                    s_row["config_json"],
                    s_row["raw_sources_json"],
                ),
            )
            if cur.rowcount and cur.rowcount > 0:
                report.hw_snapshots_added += 1

    # --- 4. Test Runs (match by uid) + lnk_run_capture ---
    run_main_cols = [c for c in _table_columns(conn, "test_run", "main") if c != "id"]
    run_src_cols = set(_table_columns(conn, "test_run", "src"))
    run_copy_cols = [c for c in run_main_cols if c in run_src_cols]
    # Guard against older target DBs (e.g. dry-run) lacking hardware_snapshots table
    if "hw_snapshot_hash" in run_copy_cols and "hardware_snapshots" not in main_tables:
        run_copy_cols = [c for c in run_copy_cols if c != "hw_snapshot_hash"]

    has_run_updated_main = "updated_at" in run_main_cols
    has_run_updated_src = "updated_at" in run_src_cols
    has_run_note_main = "note" in run_main_cols
    has_run_note_src = "note" in run_src_cols
    existing_run_by_uid: dict[str, tuple[int, int, str | None, str | None]] = {}
    if has_run_updated_main:
        note_sel = ", note" if has_run_note_main else ", NULL AS note"
        for r in conn.execute(
            f"SELECT id, uid, test_case_id, updated_at{note_sel} FROM main.test_run WHERE uid IS NOT NULL;"
        ).fetchall():
            existing_run_by_uid[str(r["uid"])] = (int(r["id"]), int(r["test_case_id"]), r["updated_at"], r["note"])
    else:
        note_sel = ", note" if has_run_note_main else ", NULL AS note"
        for r in conn.execute(
            f"SELECT id, uid, test_case_id{note_sel} FROM main.test_run WHERE uid IS NOT NULL;"
        ).fetchall():
            existing_run_by_uid[str(r["uid"])] = (int(r["id"]), int(r["test_case_id"]), None, r["note"])
    run_map: dict[int, int] = {}
    src_runs = _select_src_rows(
        conn,
        "test_run",
        scope["run_ids"] if is_filtered else None,
    )
    for row in src_runs:
        src_id = int(row["id"])
        uid = str(row["uid"]).strip()
        existing_entry = existing_run_by_uid.get(uid)
        if existing_entry is not None:
            local_id, local_tc_id, local_upd, local_note = existing_entry
            run_map[src_id] = local_id
            src_tc_id = int(row["test_case_id"])
            src_upd = row.get("updated_at") if has_run_updated_src else None
            src_note = row.get("note") if has_run_note_src else local_note
            # Sync reassigned test_case_id and/or updated note when incoming updated_at is strictly newer
            mapped_tc_id = case_map.get(src_tc_id, local_tc_id)
            case_changed = (src_tc_id in case_map) and (mapped_tc_id != local_tc_id)
            note_changed = has_run_note_main and has_run_note_src and (src_note != local_note)
            if has_run_updated_main and src_upd and (case_changed or note_changed):
                in_ts = parse_timestamp_utc(str(src_upd))
                ex_ts = parse_timestamp_utc(str(local_upd)) if local_upd else None
                is_newer = (
                    (in_ts is not None and (ex_ts is None or in_ts > ex_ts))
                    or (in_ts is None and ex_ts is None and str(src_upd) > str(local_upd or ""))
                )
                if is_newer:
                    new_tc_id = mapped_tc_id if case_changed else local_tc_id
                    new_note = src_note if note_changed else local_note
                    if has_run_note_main:
                        conn.execute(
                            "UPDATE main.test_run SET test_case_id = ?, note = ?, updated_at = ? WHERE id = ?;",
                            (new_tc_id, new_note, str(src_upd), local_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE main.test_run SET test_case_id = ?, updated_at = ? WHERE id = ?;",
                            (new_tc_id, str(src_upd), local_id),
                        )
                    existing_run_by_uid[uid] = (local_id, new_tc_id, str(src_upd), new_note)
            report.runs_skipped += 1
            continue

        src_tc_id = int(row["test_case_id"])
        if src_tc_id not in case_map:
            continue
        payload = {c: row.get(c) for c in run_copy_cols}
        payload["test_case_id"] = case_map[src_tc_id]
        if "author_id" in payload:
            payload["author_id"] = _ensure_author_present(
                conn, payload.get("author_id"), known_authors, report
            )
        new_run_id = _insert_row_returning_id(conn, "test_run", payload)
        existing_run_by_uid[uid] = (
            new_run_id,
            int(payload["test_case_id"]),
            payload.get("updated_at"),
            payload.get("note"),
        )
        run_map[src_id] = new_run_id
        report.runs_added += 1

    # Link runs <-> captures
    if run_map:
        if is_filtered:
            lrc_rows = _fetch_chunked_rows(
                conn,
                "SELECT test_run_id, capture_id, linked_at FROM src.lnk_run_capture WHERE test_run_id IN ({ph});",
                sorted(run_map.keys()),
            )
        else:
            lrc_rows = conn.execute(
                "SELECT test_run_id, capture_id, linked_at FROM src.lnk_run_capture;"
            ).fetchall()
        for r in lrc_rows:
            s_rid = int(r["test_run_id"])
            s_cid = int(r["capture_id"])
            if s_rid in run_map and s_cid in cap_map:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO main.lnk_run_capture (test_run_id, capture_id, linked_at)
                    VALUES (?, ?, ?);
                    """,
                    (run_map[s_rid], cap_map[s_cid], r["linked_at"]),
                )

    # --- 5. Project Run Queue (idempotent, remapped) ---
    if "project_run_queue" in main_tables and "project_run_queue" in src_tables and proj_map:
        if is_filtered:
            q_rows = _fetch_chunked_rows(
                conn,
                """
                SELECT id, project_id, block_index, position, test_case_id, status, completed_run_id, created_at
                FROM src.project_run_queue
                WHERE project_id IN ({ph});
                """,
                sorted(proj_map.keys()),
            )
            q_rows.sort(
                key=lambda r: (
                    int(r["project_id"]),
                    int(r["block_index"]),
                    int(r["position"]),
                    int(r["id"]),
                )
            )
        else:
            q_rows = conn.execute(
                """
                SELECT project_id, block_index, position, test_case_id, status, completed_run_id, created_at
                FROM src.project_run_queue
                ORDER BY project_id ASC, block_index ASC, position ASC, id ASC;
                """
            ).fetchall()

        existing_q = {
            (int(r["project_id"]), int(r["block_index"]), int(r["position"]), int(r["test_case_id"]))
            for r in conn.execute(
                "SELECT project_id, block_index, position, test_case_id FROM main.project_run_queue;"
            ).fetchall()
        }
        for qr in q_rows:
            s_pid = int(qr["project_id"])
            s_tcid = int(qr["test_case_id"])
            if s_pid not in proj_map or s_tcid not in case_map:
                continue
            l_pid = proj_map[s_pid]
            l_tcid = case_map[s_tcid]
            key = (l_pid, int(qr["block_index"]), int(qr["position"]), l_tcid)
            if key in existing_q:
                continue
            s_comp = qr["completed_run_id"]
            l_comp = run_map.get(int(s_comp)) if s_comp is not None else None
            conn.execute(
                """
                INSERT INTO main.project_run_queue (
                    project_id, block_index, position, test_case_id, status, completed_run_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    l_pid,
                    int(qr["block_index"]),
                    int(qr["position"]),
                    l_tcid,
                    qr["status"],
                    l_comp,
                    qr["created_at"] or utc_now_iso(),
                ),
            )
            existing_q.add(key)

    # --- 6. Project × Author Warning Preferences (LWW on updated_at, strictly author-isolated) ---
    if (
        "project_author_warning_prefs" in main_tables
        and "project_author_warning_prefs" in src_tables
        and proj_map
    ):
        if is_filtered:
            wp_rows = _fetch_chunked_rows(
                conn,
                """
                SELECT project_id, author_id, warning_code, suppressed, updated_at
                FROM src.project_author_warning_prefs
                WHERE project_id IN ({ph});
                """,
                sorted(proj_map.keys()),
            )
        else:
            wp_rows = conn.execute(
                """
                SELECT project_id, author_id, warning_code, suppressed, updated_at
                FROM src.project_author_warning_prefs;
                """
            ).fetchall()

        existing_wp: dict[tuple[int, str, str], tuple[int, str]] = {
            (int(r["project_id"]), str(r["author_id"]), str(r["warning_code"])): (
                int(r["suppressed"] or 0),
                str(r["updated_at"] or ""),
            )
            for r in conn.execute(
                "SELECT project_id, author_id, warning_code, suppressed, updated_at FROM main.project_author_warning_prefs;"
            ).fetchall()
        }
        for wr in wp_rows:
            s_pid = int(wr["project_id"])
            if s_pid not in proj_map:
                continue
            l_pid = proj_map[s_pid]
            w_aid = str(wr["author_id"] or "").strip()
            w_code = str(wr["warning_code"] or "").strip()
            if not w_aid or not w_code:
                continue
            w_sup = 1 if int(wr["suppressed"] or 0) else 0
            w_upd = str(wr["updated_at"] or "").strip()
            key = (l_pid, w_aid, w_code)
            ex = existing_wp.get(key)
            if ex is None:
                conn.execute(
                    """
                    INSERT INTO main.project_author_warning_prefs (
                        project_id, author_id, warning_code, suppressed, updated_at
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    (l_pid, w_aid, w_code, w_sup, w_upd),
                )
                existing_wp[key] = (w_sup, w_upd)
            else:
                _ex_sup, ex_upd = ex
                in_ts = parse_timestamp_utc(w_upd)
                ex_ts = parse_timestamp_utc(ex_upd)
                is_newer = (
                    (in_ts is not None and (ex_ts is None or in_ts > ex_ts))
                    or (in_ts is None and ex_ts is None and w_upd > ex_upd)
                )
                if is_newer:
                    conn.execute(
                        """
                        UPDATE main.project_author_warning_prefs
                        SET suppressed = ?, updated_at = ?
                        WHERE project_id = ? AND author_id = ? AND warning_code = ?;
                        """,
                        (w_sup, w_upd, l_pid, w_aid, w_code),
                    )
                    existing_wp[key] = (w_sup, w_upd)


def _merge_prepared_source(
    target_path: Path,
    attach_path: Path,
    report: MergeReport,
    uid_list: list[str] | None,
    *,
    dry_run: bool,
    skip_target_init: bool = False,
) -> MergeReport:
    """Execute the atomic ATTACH merge against an already-prepared `attach_path`."""
    if not skip_target_init:
        if not dry_run:
            if _target_needs_init(target_path):
                init_db(target_path)
        else:
            if not target_path.is_file():
                raise FileNotFoundError(f"Target database does not exist for dry-run: {target_path}")
            if _target_needs_init(target_path):
                raise MergeCompatibilityError(
                    f"Target database '{target_path.name}' requires schema migration before dry-run merge."
                )

    src_attach_uri = _sqlite_ro_uri(attach_path)

    conn = sqlite3.connect(_sqlite_rw_uri(target_path), uri=True, timeout=30.0, isolation_level=None)
    attached = False
    in_tx = False
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("ATTACH DATABASE ? AS src;", (src_attach_uri,))
        attached = True

        conn.execute("BEGIN IMMEDIATE;")
        in_tx = True

        scope = _compute_selected_scope(conn, uid_list, report.warnings)
        known_authors = _merge_authors(conn, scope, report)
        cat_maps = _merge_tier1_catalog(conn, scope, report)
        hw_maps = _merge_tier2_hardware(conn, scope, known_authors, report)
        profile_map = _merge_component_profiles(conn, scope, hw_maps, known_authors, report)
        _merge_tier3_observational(conn, scope, cat_maps, hw_maps, profile_map, known_authors, report)

        fk_issues = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_issues:
            sample = [tuple(r) for r in fk_issues[:5]]
            raise MergeIntegrityError(
                f"PRAGMA foreign_key_check failed with {len(fk_issues)} violation(s): {sample}"
            )

        if dry_run:
            conn.execute("ROLLBACK;")
            in_tx = False
        else:
            conn.execute("COMMIT;")
            in_tx = False
    except Exception:
        if in_tx:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
        raise
    finally:
        if attached:
            try:
                conn.execute("DETACH DATABASE src;")
            except sqlite3.Error:
                pass
        conn.close()

    if not dry_run:
        bump_db_mutation_version(target_path)
    return report


def merge_database(
    target_db: Path | str,
    source_db: Path | str,
    project_uids: Iterable[str] | None = None,
    dry_run: bool = False,
) -> MergeReport:
    """Atomically and idempotently merge `source_db` into `target_db` using `ATTACH DATABASE`.

    - Never mutates `source_db` (preflight opens `mode=ro`; older schemas are migrated in a temp copy).
    - Never overwrites `target_db`'s `db_meta.instance_id` or local author's display name.
    - Runs `PRAGMA foreign_key_check` before committing; rolls back completely on error or `dry_run=True`.
    """
    target_path = Path(target_db)
    source_path = Path(source_db)
    if target_path.exists() and source_path.exists() and target_path.resolve() == source_path.resolve():
        raise ValueError("target_db and source_db must be distinct SQLite files.")

    report = MergeReport(
        source_db=str(source_path),
        target_db=str(target_path),
        dry_run=bool(dry_run),
    )

    attach_path, tmp_dir, _src_inst = _prepare_source_db(source_path, report.warnings)
    try:
        uid_list = list(project_uids) if project_uids is not None else None
        return _merge_prepared_source(
            target_path,
            attach_path,
            report,
            uid_list,
            dry_run=bool(dry_run),
        )
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def _init_empty_bundle_db(output_path: Path, source_instance_id: str | None) -> None:
    """Create a fresh, empty schema-compliant SQLite bundle (with zero unreferenced seed rows)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for p in (output_path, Path(f"{output_path}-wal"), Path(f"{output_path}-shm")):
        if p.exists():
            p.unlink()

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with closing(sqlite3.connect(output_path, timeout=30.0)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(schema_sql)
        # Strip default seed technologies so the slim bundle contains ONLY referenced catalog entities
        conn.execute("DELETE FROM pipeline_technology;")
        set_db_meta(conn, "instance_id", generate_uuid4())
        set_db_meta(conn, "bundle_type", "project_bundle")
        set_db_meta(conn, "exported_at", utc_now_iso())
        if source_instance_id:
            set_db_meta(conn, "source_instance_id", source_instance_id)
        conn.commit()


def export_project_bundle(
    source_db: Path | str,
    output_db: Path | str,
    project_uids: Iterable[str],
    *,
    overwrite: bool = True,
) -> ExportReport:
    """Export a compact, self-contained SQLite bundle containing only the selected `project_uids`.

    Includes only selected projects, their test cases, runs, captures, links, satellites,
    referenced Tier 2 hardware profiles, referenced Tier 1 catalog entities, and referenced
    `hub_author` rows. Runs `PRAGMA foreign_key_check` and `VACUUM` on the exported bundle,
    and writes atomically via a temporary sibling file.
    """
    source_path = Path(source_db)
    output_path = Path(output_db)

    clean_uids = list(dict.fromkeys(str(u).strip() for u in project_uids if str(u).strip()))
    if not clean_uids:
        raise ValueError("export_project_bundle requires at least one project UID.")
    if output_path.exists():
        if source_path.exists() and output_path.resolve() == source_path.resolve():
            raise ValueError("output_db must not overwrite source_db.")
        if not overwrite:
            raise FileExistsError(f"Output bundle already exists: {output_path}")

    warnings: list[str] = []
    attach_path, tmp_dir, src_instance_id = _prepare_source_db(source_path, warnings)
    tmp_out = output_path.with_name(f".{output_path.name}.tmp_{os.getpid()}_{generate_uuid4()[:8]}")
    try:
        # Verify at least one requested project UID exists before creating output_db
        with closing(sqlite3.connect(_sqlite_ro_uri(attach_path), uri=True, timeout=30.0)) as chk:
            chk.row_factory = sqlite3.Row
            found = {
                str(r["uid"])
                for r in _fetch_chunked_rows(
                    chk,
                    "SELECT uid FROM project WHERE uid IN ({ph});",
                    clean_uids,
                )
            }
        if not found:
            raise ValueError(f"None of the requested project UIDs were found in '{source_path.name}': {clean_uids}")

        _init_empty_bundle_db(tmp_out, src_instance_id)
        merge_res = MergeReport(source_db=str(source_path), target_db=str(output_path), dry_run=False)
        _merge_prepared_source(
            tmp_out,
            attach_path,
            merge_res,
            clean_uids,
            dry_run=False,
            skip_target_init=True,
        )
        warnings.extend(merge_res.warnings)

        # Final integrity verification, switch to single-file journal mode, and VACUUM
        with closing(sqlite3.connect(tmp_out, timeout=30.0, isolation_level=None)) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            fk_issues = conn.execute("PRAGMA foreign_key_check;").fetchall()
            if fk_issues:
                raise MergeIntegrityError(
                    f"Exported bundle failed PRAGMA foreign_key_check: {[tuple(r) for r in fk_issues[:5]]}"
                )
            conn.execute("PRAGMA journal_mode = DELETE;")
            conn.execute("VACUUM;")

        for sidecar in (Path(f"{output_path}-wal"), Path(f"{output_path}-shm")):
            try:
                if sidecar.exists():
                    sidecar.unlink()
            except OSError:
                pass
        os.replace(tmp_out, output_path)

        out_bytes = int(output_path.stat().st_size) if output_path.exists() else 0
        return ExportReport(
            source_db=str(source_path),
            output_db=str(output_path),
            project_uids=clean_uids,
            authors_exported=merge_res.authors_added,
            catalog_exported=merge_res.catalog_added,
            hardware_exported=merge_res.hardware_added,
            projects_exported=merge_res.projects_added,
            cases_exported=merge_res.cases_added,
            runs_exported=merge_res.runs_added,
            captures_exported=merge_res.captures_added,
            satellites_exported=merge_res.satellites_copied,
            hw_snapshots_exported=merge_res.hw_snapshots_added,
            component_profiles_exported=merge_res.component_profiles_added,
            output_bytes=out_bytes,
            warnings=warnings,
        )
    except Exception:
        for leftover in (tmp_out, Path(f"{tmp_out}-wal"), Path(f"{tmp_out}-shm")):
            try:
                if leftover.exists():
                    leftover.unlink()
            except OSError:
                pass
        raise
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def build_bundle_filename(
    project_names: Sequence[str],
    *,
    now: datetime | None = None,
) -> str:
    """Build a deterministic, timestamped `.db` filename for an exported project bundle."""
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%d")
    clean_names = [str(n or "").strip() for n in project_names if str(n or "").strip()]
    if not clean_names:
        base_slug = "projects"
    elif len(clean_names) == 1:
        base_slug = slugify_catalog_key(clean_names[0], fallback="project")[:48]
    else:
        first = slugify_catalog_key(clean_names[0], fallback="project")[:32]
        base_slug = f"{first}_plus_{len(clean_names) - 1}"
    return f"back_porch_bundle_{base_slug}_{ts}.db"


def create_pre_merge_backup(
    target_db: Path | str,
    *,
    now: datetime | None = None,
) -> Path:
    """Create a timestamped, self-contained SQLite backup alongside `target_db` before merging."""
    resolved = Path(target_db)
    if not resolved.is_file():
        raise FileNotFoundError(f"Cannot back up missing target DB: {resolved}")
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%d_%H%M%S")
    backup_path = resolved.with_name(f"{resolved.name}.pre_merge_{ts}.bak")
    suffix = 2
    while backup_path.exists():
        backup_path = resolved.with_name(f"{resolved.name}.pre_merge_{ts}_{suffix}.bak")
        suffix += 1
    return backup_sqlite_db(resolved, backup_path)


def format_merge_report_lines(report: MergeReport) -> list[str]:
    """Format a `MergeReport` into concise human-readable summary lines for UI previews and logs."""
    lines = [
        f"Authors: +{report.authors_added} new",
        f"Projects: +{report.projects_added} new, {report.projects_matched} matched",
        f"Test Cases: +{report.cases_added} new, {report.cases_skipped} skipped",
        f"Runs: +{report.runs_added} new, {report.runs_skipped} skipped",
        f"Captures: +{report.captures_added} new, {report.captures_skipped} skipped ({report.satellites_copied} satellite rows)",
        f"Hardware Profiles: +{report.hardware_added} new, {report.hardware_reused} reused",
    ]
    if report.catalog_added > 0:
        lines.append(f"Reference Catalog: +{report.catalog_added} new entries")
    return lines


def inspect_source_database(source_db: Path | str) -> dict[str, Any]:
    """Read-only inspection of an incoming SQLite DB for UI preview & project selection.

    Never mutates `source_db` (uses `_prepare_source_db` with `mode=ro`; older v2 schemas
    are inspected via an isolated temporary copy).
    """
    source_path = Path(source_db)
    warnings: list[str] = []
    attach_path, tmp_dir, src_instance_id = _prepare_source_db(source_path, warnings)
    try:
        file_bytes = int(source_path.stat().st_size) if source_path.exists() else 0
        with closing(sqlite3.connect(_sqlite_ro_uri(attach_path), uri=True, timeout=30.0)) as conn:
            conn.row_factory = sqlite3.Row
            authors = [
                {
                    "author_id": str(r["author_id"]),
                    "display_name": str(r["display_name"] or "Unknown Author"),
                }
                for r in conn.execute(
                    "SELECT author_id, display_name FROM hub_author ORDER BY LOWER(display_name) ASC;"
                ).fetchall()
            ]
            proj_rows = conn.execute(
                """
                SELECT p.id,
                       p.uid,
                       p.name,
                       p.description,
                       p.author_id,
                       COALESCE(ha.display_name, 'Unknown Author') AS author_name,
                       p.ts_last_modified,
                       (SELECT COUNT(*) FROM test_case tc WHERE tc.project_id = p.id) AS case_count,
                       (
                           SELECT COUNT(*)
                           FROM test_run tr
                           JOIN test_case tc ON tc.id = tr.test_case_id
                           WHERE tc.project_id = p.id
                       ) AS run_count,
                       (
                           SELECT COUNT(DISTINCT lrc.capture_id)
                           FROM lnk_run_capture lrc
                           JOIN test_run tr ON tr.id = lrc.test_run_id
                           JOIN test_case tc ON tc.id = tr.test_case_id
                           WHERE tc.project_id = p.id
                       ) AS capture_count
                FROM project p
                LEFT JOIN hub_author ha ON ha.author_id = p.author_id
                ORDER BY p.ts_last_modified DESC, p.id DESC;
                """
            ).fetchall()
            projects = [
                {
                    "id": int(r["id"]),
                    "uid": str(r["uid"]),
                    "name": str(r["name"]),
                    "description": r["description"],
                    "author_id": str(r["author_id"]) if r["author_id"] else None,
                    "author_name": str(r["author_name"]),
                    "ts_last_modified": r["ts_last_modified"],
                    "case_count": int(r["case_count"] or 0),
                    "run_count": int(r["run_count"] or 0),
                    "capture_count": int(r["capture_count"] or 0),
                }
                for r in proj_rows
            ]
            total_cases = int(conn.execute("SELECT COUNT(*) FROM test_case;").fetchone()[0] or 0)
            total_runs = int(conn.execute("SELECT COUNT(*) FROM test_run;").fetchone()[0] or 0)
            total_captures = int(conn.execute("SELECT COUNT(*) FROM hub_capture;").fetchone()[0] or 0)

        return {
            "source_db": str(source_path),
            "file_name": source_path.name,
            "file_bytes": file_bytes,
            "instance_id": src_instance_id,
            "authors": authors,
            "projects": projects,
            "total_projects": len(projects),
            "total_cases": total_cases,
            "total_runs": total_runs,
            "total_captures": total_captures,
            "warnings": warnings,
        }
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def _cli() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m db_merge",
        description="Atomic SQLite database merge & slim project-bundle export engine for Back Porch.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_merge = sub.add_parser("merge", help="Idempotently merge a source Back Porch DB into a target DB.")
    p_merge.add_argument("--source", required=True, help="Path to incoming source SQLite database.")
    p_merge.add_argument("--target", default="", help="Path to target SQLite database (default: active DB).")
    p_merge.add_argument(
        "--project-uid",
        action="append",
        dest="project_uids",
        default=None,
        help="Optional project UID filter (repeatable).",
    )
    p_merge.add_argument("--dry-run", action="store_true", help="Compute exact merge counts and roll back.")
    p_merge.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")

    p_exp = sub.add_parser("export", help="Export a compact, self-contained SQLite bundle for selected projects.")
    p_exp.add_argument("--source", default="", help="Path to source SQLite database (default: active DB).")
    p_exp.add_argument("--output", required=True, help="Output path for exported SQLite bundle.")
    p_exp.add_argument(
        "--project-uid",
        action="append",
        dest="project_uids",
        required=True,
        help="Project UID to include in bundle (repeatable).",
    )
    p_exp.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")

    args = parser.parse_args()

    if args.command == "merge":
        target = Path(args.target) if args.target else resolve_db_path()
        res = merge_database(
            target,
            Path(args.source),
            project_uids=args.project_uids,
            dry_run=bool(args.dry_run),
        )
        if args.as_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            mode = "DRY-RUN" if res.dry_run else "MERGED"
            print(
                f"[{mode}] {Path(res.source_db).name} -> {Path(res.target_db).name}: "
                f"authors+{res.authors_added}, catalog+{res.catalog_added}, "
                f"hw+{res.hardware_added} (reused {res.hardware_reused}), "
                f"projects+{res.projects_added} (matched {res.projects_matched}), "
                f"cases+{res.cases_added} (skipped {res.cases_skipped}), "
                f"runs+{res.runs_added} (skipped {res.runs_skipped}), "
                f"captures+{res.captures_added} (skipped {res.captures_skipped}), "
                f"satellites+{res.satellites_copied}."
            )
            for w in res.warnings:
                print(f"  [WARN] {w}")
        return

    if args.command == "export":
        source = Path(args.source) if args.source else resolve_db_path()
        res = export_project_bundle(source, Path(args.output), args.project_uids)
        if args.as_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(
                f"[EXPORTED] {Path(res.output_db).name} ({res.output_bytes / 1024:.1f} KiB): "
                f"{res.projects_exported} project(s), {res.cases_exported} case(s), "
                f"{res.runs_exported} run(s), {res.captures_exported} capture(s), "
                f"{res.satellites_exported} satellite row(s)."
            )
            for w in res.warnings:
                print(f"  [WARN] {w}")


if __name__ == "__main__":
    _cli()
