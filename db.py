from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing, contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Iterator

from analysis.environment import extract_trailing_driver_suffix
from analysis.settings import (
    default_render_scale_for_mode,
    format_model_preset,
    infer_setting_def_from_values,
    is_instruction_token,
    is_scaling_mode_token,
    normalize_legacy_model_variant,
    parse_allowed_values,
    parse_json_dict,
)
from identity import (
    DEFAULT_SETTINGS_PATH,
    canonicalize_uuid,
    default_author_name,
    format_hardware_owner_label,
    generate_uuid4,
    generate_uuid7,
    is_valid_uuid,
    load_or_create_local_author,
    parse_timestamp_utc,
    read_settings_file,
    resolve_settings_path,
    save_local_author,
    sort_hardware_local_first,
    update_settings_file,
    utc_now_iso as _identity_utc_now_iso,
)
from series_store import (
    CFX_FRAME_SERIES_DTYPE_HINTS,
    PM_FRAME_SERIES_DTYPE_HINTS,
    PM_PSO_SERIES_DTYPE_HINTS,
    get_cfx_frame_count,
    get_compressed_storage_summary,
    get_hwinfo_storage_stats,
    get_pm_frame_count,
    load_pm_pso_series,
    load_pm_pso_series_bulk,
    make_frame_sample_id,
    read_cfx_frame_series,
    read_cfx_frame_series_bulk,
    read_hwinfo_series,
    read_hwinfo_series_bulk,
    read_hwinfo_summaries,
    read_pm_frame_series,
    read_pm_frame_series_bulk,
    read_pm_frame_series_columns_meta,
    read_pm_pso_summaries,
    save_pm_pso_series,
    split_frame_sample_id,
    update_cfx_frame_exclusions,
    update_pm_frame_exclusions,
    write_cfx_frame_series,
    write_cfx_latency_rows,
    write_hwinfo_series,
    write_pm_frame_series,
    write_pm_latency_rows,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_FILENAME = "back_porch.db"
LEGACY_DB_FILENAME = "latency_lab.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"
EXPECTED_SCHEMA_VERSION = 2

_LOGGER = logging.getLogger("back_porch.db")
_LEGACY_LOG_LOCK = threading.Lock()
_LOGGED_LEGACY_DB_PATHS: set[str] = set()

_DB_VERSION_LOCK = threading.Lock()
_DB_MUTATION_VERSIONS: dict[str, int] = defaultdict(int)


def get_env_var(suffix: str, default: str = "") -> str:
    """Resolve ``BACK_PORCH_<SUFFIX>`` with non-empty fallback to legacy ``LATENCY_LAB_<SUFFIX>``."""
    key = suffix.strip().upper()
    if key.startswith("BACK_PORCH_"):
        key = key[len("BACK_PORCH_") :]
    elif key.startswith("LATENCY_LAB_"):
        key = key[len("LATENCY_LAB_") :]
    for prefix in ("BACK_PORCH_", "LATENCY_LAB_"):
        val = os.environ.get(f"{prefix}{key}")
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def get_env_bool(suffix: str, default: bool = False) -> bool:
    """Resolve a boolean flag from ``BACK_PORCH_<SUFFIX>`` with fallback to ``LATENCY_LAB_<SUFFIX>``."""
    raw = get_env_var(suffix)
    if not raw:
        return default
    return raw.lower() in ("1", "true", "yes")


def _norm_db_key(db_path: Path | str) -> str:
    raw = str(db_path)
    if not raw or raw == ":memory:":
        return ":memory:"
    try:
        return str(Path(raw).resolve())
    except OSError:
        return raw


def resolve_db_path(data_dir: Path | str | None = None) -> Path:
    """Resolve the active SQLite database path with non-destructive legacy fallback.

    Precedence:
    1. Explicit ``BACK_PORCH_DB`` env var (if set and non-empty), else legacy ``LATENCY_LAB_DB``.
    2. ``back_porch.db`` in ``data_dir`` (default ``BASE_DIR``) if it already exists.
    3. ``latency_lab.db`` in ``data_dir`` if it already exists (logs a concise info note;
       never auto-renames or creates a competing empty ``back_porch.db``).
    4. ``back_porch.db`` in ``data_dir`` for fresh installs where neither file exists.
    """
    env_override = get_env_var("DB")
    if env_override:
        return Path(env_override).expanduser()

    root = Path(data_dir) if data_dir is not None else BASE_DIR
    primary = root / DEFAULT_DB_FILENAME
    if primary.exists():
        return primary

    legacy = root / LEGACY_DB_FILENAME
    if legacy.exists():
        resolved_key = _norm_db_key(legacy)
        with _LEGACY_LOG_LOCK:
            should_log = resolved_key not in _LOGGED_LEGACY_DB_PATHS
            if should_log:
                _LOGGED_LEGACY_DB_PATHS.add(resolved_key)
        if should_log:
            _LOGGER.info(
                "Legacy DB fallback active: using existing '%s' (leaving '%s' uncreated).",
                legacy.name,
                DEFAULT_DB_FILENAME,
            )
        return legacy

    return primary


DB_PATH = resolve_db_path()
_INITIAL_DB_PATH = DB_PATH


def _active_db_path(db_path: Path | str | None) -> Path:
    if db_path is not None:
        return Path(db_path)
    if DB_PATH != _INITIAL_DB_PATH:
        return Path(DB_PATH)
    return resolve_db_path()


def bump_db_mutation_version(db_path: Path | str | None = None) -> int:
    """Increment and return the in-process mutation counter for ``db_path``."""
    key = _norm_db_key(_active_db_path(db_path))
    with _DB_VERSION_LOCK:
        _DB_MUTATION_VERSIONS[key] += 1
        return _DB_MUTATION_VERSIONS[key]


def get_db_mutation_version(db_path: Path | str | None = None) -> int:
    """Return the current in-process mutation counter for ``db_path``."""
    key = _norm_db_key(_active_db_path(db_path))
    with _DB_VERSION_LOCK:
        return _DB_MUTATION_VERSIONS[key]


def _file_stat_sig(path: str) -> tuple[int, int]:
    try:
        st = os.stat(path)
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def get_db_cache_token(conn: sqlite3.Connection) -> tuple[str, int, tuple[int, int], tuple[int, int]] | None:
    """Return a fast cache-validation token for ``conn`` combining path, write version, and file/WAL stats."""
    cur = conn.cursor()
    cur.row_factory = None
    row = cur.execute("PRAGMA database_list;").fetchone()
    raw_file = str(row[2]) if row and len(row) >= 3 else ""
    if not raw_file or raw_file == ":memory:":
        return None
    key = _norm_db_key(raw_file)
    mut_ver = get_db_mutation_version(key)
    db_stat = _file_stat_sig(key)
    wal_stat = _file_stat_sig(f"{key}-wal")
    if wal_stat[1] == 0:
        wal_stat = (0, 0)
    return (key, mut_ver, db_stat, wal_stat)


_KV_META_TABLES: frozenset[str] = frozenset({"db_meta", "catalog_meta"})
_SQL_IDENT_RX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _check_sql_ident(name: str, label: str = "identifier") -> str:
    clean = str(name or "").strip()
    if not _SQL_IDENT_RX.match(clean):
        raise ValueError(f"Invalid SQL {label}: {name!r}")
    return clean


def table_names(conn: sqlite3.Connection, schema: str = "main") -> set[str]:
    """Return all user table names in ``schema`` (excluding internal ``sqlite_*`` tables)."""
    sch = _check_sql_ident(schema, "schema")
    return {
        str(r[0])
        for r in conn.execute(
            f"SELECT name FROM {sch}.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
    }


def table_columns(conn: sqlite3.Connection, table: str, schema: str = "main") -> list[str]:
    """Return ordered column names for ``schema.table`` (empty list if table is missing)."""
    sch = _check_sql_ident(schema, "schema")
    tbl = _check_sql_ident(table, "table")
    return [str(r[1]) for r in conn.execute(f"PRAGMA {sch}.table_info({tbl});").fetchall()]


def schema_has_author_provenance(conn: sqlite3.Connection, table: str = "project") -> bool:
    """Return True if ``hub_author`` exists and ``table`` carries an ``author_id`` column."""
    tables = table_names(conn)
    if "hub_author" not in tables or table not in tables:
        return False
    return "author_id" in table_columns(conn, table)


def iter_id_chunks(ids: Iterable[Any], chunk_size: int = 500) -> Iterator[list[Any]]:
    """Yield deduplicated chunks of at most ``chunk_size`` items (safe for SQLite's bind parameter limit)."""
    size = max(1, int(chunk_size))
    items = list(dict.fromkeys(ids))
    for i in range(0, len(items), size):
        yield items[i : i + size]


def get_kv_meta(conn: sqlite3.Connection, table: str) -> dict[str, str]:
    """Read all key/value rows from an allowlisted metadata table (``db_meta`` or ``catalog_meta``)."""
    if table not in _KV_META_TABLES:
        raise ValueError(f"Unsupported metadata table: {table!r}")
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?;",
        (table,),
    ).fetchone()
    if row is None:
        return {}
    return {
        str(r["key"]): str(r["value"])
        for r in conn.execute(f"SELECT key, value FROM {table};").fetchall()
    }


def set_kv_meta(conn: sqlite3.Connection, table: str, key: str, value: str) -> None:
    """Upsert a key/value entry into an allowlisted metadata table (``db_meta`` or ``catalog_meta``)."""
    if table not in _KV_META_TABLES:
        raise ValueError(f"Unsupported metadata table: {table!r}")
    conn.execute(
        f"INSERT INTO {table} (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
        (str(key), str(value)),
    )


def backup_sqlite_db(src_path: Path | str, dst_path: Path | str) -> Path:
    """Atomically back up ``src_path`` to ``dst_path`` using SQLite's online backup API.

    Writes to a sibling temporary file, closes all handles cleanly (Windows-safe), and
    atomically swaps via ``os.replace`` so an interrupted backup never leaves a corrupt file.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise FileNotFoundError(f"Cannot back up missing SQLite database: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f".{dst.name}.tmp_{os.getpid()}_{generate_uuid4()[:8]}")
    try:
        with closing(sqlite3.connect(src, timeout=30.0)) as src_conn:
            with closing(sqlite3.connect(tmp_path, timeout=30.0)) as dst_conn:
                src_conn.backup(dst_conn)
        os.replace(tmp_path, dst)
    except Exception:
        for leftover in (tmp_path, Path(f"{tmp_path}-wal"), Path(f"{tmp_path}-shm")):
            try:
                if leftover.exists():
                    leftover.unlink()
            except OSError:
                pass
        raise
    return dst


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    resolved = _active_db_path(db_path)
    conn = sqlite3.connect(resolved, timeout=30.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -64000;")
        yield conn
        mutated = conn.total_changes > 0
        conn.commit()
        if mutated:
            bump_db_mutation_version(resolved)
    except Exception:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()



def ensure_project_published_column(conn: sqlite3.Connection) -> None:
    """Idempotently add `is_published` to `project` if missing."""
    cols = set(table_columns(conn, "project"))
    if not cols:
        return
    if "is_published" not in cols:
        conn.execute("ALTER TABLE project ADD COLUMN is_published INTEGER NOT NULL DEFAULT 0;")


def ensure_project_primary_domain_column(conn: sqlite3.Connection) -> bool:
    """Idempotently add `primary_domain` to `project` (defaults safely to 'latency' for legacy projects)."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
    if not cols:
        return False
    changed = False
    if "primary_domain" not in cols:
        conn.execute("ALTER TABLE project ADD COLUMN primary_domain TEXT NOT NULL DEFAULT 'latency';")
        changed = True
    cur = conn.execute(
        """
        UPDATE project
        SET primary_domain = 'latency'
        WHERE primary_domain IS NULL
           OR LOWER(TRIM(primary_domain)) NOT IN ('framerate', 'frametime', 'latency', 'efficiency');
        """
    )
    if cur.rowcount and cur.rowcount > 0:
        changed = True
    return changed


def ensure_run_environment_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently create the observed runtime host environment satellite (`sat_run_environment`)."""
    tables = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
    }
    if "hub_capture" not in tables or "sat_run_environment" in tables:
        return False
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sat_run_environment (
            capture_id         INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
            gpu_name           TEXT,
            gpu_driver_version TEXT,
            cpu_name           TEXT,
            os_version         TEXT,
            display_name       TEXT,
            display_resolution TEXT,
            display_refresh_hz REAL,
            capture_source     TEXT,
            captured_at        TEXT NOT NULL DEFAULT (datetime('now'))
        );
        """
    )
    return True


def ensure_hardware_snapshots_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently add ``hardware_snapshots`` table and ``test_run.hw_snapshot_hash`` FK column."""
    tables = table_names(conn)
    if "test_run" not in tables:
        return False
    changed = False
    if "hardware_snapshots" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hardware_snapshots (
                snapshot_hash    TEXT PRIMARY KEY,
                schema_version   INTEGER NOT NULL DEFAULT 1,
                created_at       TEXT NOT NULL,
                summary_label    TEXT,
                config_json      TEXT NOT NULL,
                raw_sources_json TEXT NOT NULL
            );
            """
        )
        changed = True
    run_cols = set(table_columns(conn, "test_run"))
    if "hw_snapshot_hash" not in run_cols:
        conn.execute(
            "ALTER TABLE test_run ADD COLUMN hw_snapshot_hash TEXT REFERENCES hardware_snapshots(snapshot_hash);"
        )
        changed = True
    conn.execute("CREATE INDEX IF NOT EXISTS idx_test_run_hw_snapshot ON test_run(hw_snapshot_hash);")
    return changed


def ensure_reassignment_timestamps_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently add nullable ``updated_at`` columns to ``test_case`` and ``test_run`` for merge sync."""
    tables = table_names(conn)
    changed = False
    for tbl in ("test_case", "test_run"):
        if tbl not in tables:
            continue
        cols = set(table_columns(conn, tbl))
        if "updated_at" not in cols:
            conn.execute(f"ALTER TABLE {tbl} ADD COLUMN updated_at TEXT;")
            changed = True
    return changed


def ensure_test_case_baseline_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently add ``is_baseline`` flag to ``test_case`` for explicit experimental baselines."""
    tables = table_names(conn)
    if "test_case" not in tables:
        return False
    cols = set(table_columns(conn, "test_case"))
    if "is_baseline" not in cols:
        conn.execute(
            "ALTER TABLE test_case ADD COLUMN is_baseline INTEGER NOT NULL DEFAULT 0 CHECK (is_baseline IN (0, 1));"
        )
        return True
    return False


def set_case_baseline(
    conn: sqlite3.Connection,
    case_id: int,
    sibling_case_ids: Sequence[int] | None = None,
    *,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Atomically mark ``case_id`` as explicit baseline and clear any prior baseline among ``sibling_case_ids``.

    Bumps ``updated_at`` on every modified ``test_case`` row so ``db_merge.py`` propagates
    baseline changes cleanly via LWW.
    """
    cid = int(case_id)
    now = str(updated_at or "").strip() or _identity_utc_now_iso()
    ensure_test_case_baseline_schema(conn)
    ensure_reassignment_timestamps_schema(conn)

    conn.execute("SAVEPOINT bp_set_case_baseline;")
    try:
        row = conn.execute(
            "SELECT id, project_id, is_baseline FROM test_case WHERE id = ?;",
            (cid,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Test case #{cid} not found.")
        proj_id = int(row["project_id"])

        other_sibs = sorted({int(s) for s in (sibling_case_ids or ()) if int(s) != cid})
        cleared_ids: list[int] = []
        if other_sibs:
            for chunk in iter_id_chunks(other_sibs):
                ph = ", ".join("?" for _ in chunk)
                to_clear = [
                    int(r["id"])
                    for r in conn.execute(
                        f"SELECT id FROM test_case WHERE id IN ({ph}) AND COALESCE(is_baseline, 0) != 0 ORDER BY id ASC;",
                        chunk,
                    ).fetchall()
                ]
                if to_clear:
                    c_ph = ", ".join("?" for _ in to_clear)
                    conn.execute(
                        f"UPDATE test_case SET is_baseline = 0, updated_at = ? WHERE id IN ({c_ph});",
                        [now, *to_clear],
                    )
                    cleared_ids.extend(to_clear)
            cleared_ids.sort()

        conn.execute(
            "UPDATE test_case SET is_baseline = 1, updated_at = ? WHERE id = ?;",
            (now, cid),
        )
        conn.execute("UPDATE project SET ts_last_modified = ? WHERE id = ?;", (now, proj_id))
        conn.execute("RELEASE SAVEPOINT bp_set_case_baseline;")
        return {
            "baseline_case_id": cid,
            "cleared_case_ids": cleared_ids,
            "project_id": proj_id,
            "updated_at": now,
        }
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT bp_set_case_baseline;")
        conn.execute("RELEASE SAVEPOINT bp_set_case_baseline;")
        raise


def clear_case_baseline(
    conn: sqlite3.Connection,
    case_id: int,
    *,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Atomically clear ``is_baseline`` on ``case_id`` and bump ``updated_at``."""
    cid = int(case_id)
    now = str(updated_at or "").strip() or _identity_utc_now_iso()
    ensure_test_case_baseline_schema(conn)
    ensure_reassignment_timestamps_schema(conn)

    conn.execute("SAVEPOINT bp_clear_case_baseline;")
    try:
        row = conn.execute(
            "SELECT id, project_id, is_baseline FROM test_case WHERE id = ?;",
            (cid,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Test case #{cid} not found.")
        proj_id = int(row["project_id"])
        was_base = bool(int(row["is_baseline"] or 0))

        conn.execute(
            "UPDATE test_case SET is_baseline = 0, updated_at = ? WHERE id = ?;",
            (now, cid),
        )
        conn.execute("UPDATE project SET ts_last_modified = ? WHERE id = ?;", (now, proj_id))
        conn.execute("RELEASE SAVEPOINT bp_clear_case_baseline;")
        return {
            "baseline_case_id": None,
            "cleared_case_ids": [cid] if was_base else [],
            "case_id": cid,
            "project_id": proj_id,
            "updated_at": now,
        }
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT bp_clear_case_baseline;")
        conn.execute("RELEASE SAVEPOINT bp_clear_case_baseline;")
        raise


def ensure_warning_prefs_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently create ``project_author_warning_prefs`` for per-(project, author) warning suppression."""
    tables = table_names(conn)
    if "project" not in tables:
        return False
    changed = False
    if "project_author_warning_prefs" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS project_author_warning_prefs (
                project_id   INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
                author_id    TEXT NOT NULL,
                warning_code TEXT NOT NULL,
                suppressed   INTEGER NOT NULL DEFAULT 0 CHECK (suppressed IN (0, 1)),
                updated_at   TEXT NOT NULL,
                PRIMARY KEY (project_id, author_id, warning_code)
            );
            """
        )
        changed = True
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_proj_author_warn_prefs_lookup ON project_author_warning_prefs(project_id, author_id);"
    )
    return changed


def _norm_warning_author_id(conn: sqlite3.Connection, author_id: str | None) -> str:
    raw = str(author_id or "").strip()
    if raw:
        canon = canonicalize_uuid(raw)
        return canon if canon is not None else raw
    local_aid = get_db_local_author_id(conn)
    if local_aid:
        return str(local_aid).strip()
    return "local"


def get_suppressed_warnings(
    conn: sqlite3.Connection,
    project_id: int,
    author_id: str | None,
) -> set[str]:
    """Return all ``warning_code`` values currently suppressed for ``(project_id, author_id)``."""
    if "project_author_warning_prefs" not in table_names(conn):
        return set()
    aid = _norm_warning_author_id(conn, author_id)
    rows = conn.execute(
        """
        SELECT warning_code
        FROM project_author_warning_prefs
        WHERE project_id = ? AND author_id = ? AND suppressed = 1;
        """,
        (int(project_id), aid),
    ).fetchall()
    return {str(r["warning_code"]).strip() for r in rows if str(r["warning_code"] or "").strip()}


def set_warning_suppressed(
    conn: sqlite3.Connection,
    project_id: int,
    author_id: str | None,
    warning_code: str,
    suppressed: bool,
    *,
    updated_at: str | None = None,
) -> None:
    """Upsert a per-(project, author) warning suppression flag with explicit ``updated_at`` for LWW merge."""
    code = str(warning_code or "").strip()
    if not code:
        raise ValueError("warning_code must be non-empty.")
    ensure_warning_prefs_schema(conn)
    aid = _norm_warning_author_id(conn, author_id)
    now = str(updated_at or _identity_utc_now_iso()).strip() or _identity_utc_now_iso()
    conn.execute(
        """
        INSERT INTO project_author_warning_prefs (project_id, author_id, warning_code, suppressed, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(project_id, author_id, warning_code)
        DO UPDATE SET suppressed = excluded.suppressed, updated_at = excluded.updated_at;
        """,
        (int(project_id), aid, code, 1 if suppressed else 0, now),
    )


def reset_suppressed_warnings(
    conn: sqlite3.Connection,
    project_id: int,
    author_id: str | None,
    *,
    updated_at: str | None = None,
) -> int:
    """Set ``suppressed = 0`` and bump ``updated_at`` for all warning prefs of ``(project_id, author_id)``."""
    if "project_author_warning_prefs" not in table_names(conn):
        return 0
    aid = _norm_warning_author_id(conn, author_id)
    now = str(updated_at or _identity_utc_now_iso()).strip() or _identity_utc_now_iso()
    cur = conn.execute(
        """
        UPDATE project_author_warning_prefs
        SET suppressed = 0, updated_at = ?
        WHERE project_id = ? AND author_id = ? AND suppressed = 1;
        """,
        (now, int(project_id), aid),
    )
    return int(cur.rowcount or 0)


def _format_case_brief_label(conn: sqlite3.Connection, case_id: int) -> str:
    row = conn.execute(
        """
        SELECT tc.id, a.title AS app_title, sc.name AS scene_name
        FROM test_case tc
        LEFT JOIN application a ON a.id = tc.application_id
        LEFT JOIN application_scene sc ON sc.id = tc.scene_id
        WHERE tc.id = ?;
        """,
        (int(case_id),),
    ).fetchone()
    if row is None:
        return f"#{int(case_id)}"
    bits = [f"#{int(row['id'])}"]
    if row["scene_name"]:
        bits.append(str(row["scene_name"]).strip())
    elif row["app_title"]:
        bits.append(str(row["app_title"]).strip())
    return " · ".join(bits)


def _update_case_status_and_ts(
    conn: sqlite3.Connection,
    case_id: int,
    *,
    new_status: str | None,
    now_iso: str,
    has_case_updated_at: bool,
) -> None:
    if new_status is not None and has_case_updated_at:
        conn.execute(
            "UPDATE test_case SET status = ?, updated_at = ? WHERE id = ?;",
            (new_status, now_iso, int(case_id)),
        )
    elif new_status is not None:
        conn.execute(
            "UPDATE test_case SET status = ? WHERE id = ?;",
            (new_status, int(case_id)),
        )
    elif has_case_updated_at:
        conn.execute(
            "UPDATE test_case SET updated_at = ? WHERE id = ?;",
            (now_iso, int(case_id)),
        )


def _resolve_logical_run_captures(
    conn: sqlite3.Connection,
    run_id: int,
) -> tuple[list[int], list[str]]:
    """Return ``(linked_capture_ids, linked_sources)`` for a logical ``test_run`` via ``lnk_run_capture``."""
    cap_rows = conn.execute(
        """
        SELECT lrc.capture_id, hc.source_system
        FROM lnk_run_capture lrc
        JOIN hub_capture hc ON hc.id = lrc.capture_id
        WHERE lrc.test_run_id = ?
        ORDER BY lrc.capture_id ASC;
        """,
        (int(run_id),),
    ).fetchall()
    return [int(r["capture_id"]) for r in cap_rows], [str(r["source_system"]) for r in cap_rows]


def update_run_note(
    conn: sqlite3.Connection,
    capture_id: int,
    note: str | None,
    *,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Atomically update ``test_run.note`` (and ``updated_at``) for a logical run and its companion captures.

    Outer whitespace is trimmed while preserving intentional internal line breaks; empty or
    whitespace-only strings are stored as ``NULL`` matching ``_finalize_run_capture()``.
    """
    run_id = int(capture_id)
    now = str(updated_at or "").strip() or _identity_utc_now_iso()
    if note is None:
        normalized_note: str | None = None
    else:
        cleaned = str(note).replace("\r\n", "\n").replace("\r", "\n").strip()
        normalized_note = cleaned if cleaned else None

    conn.execute("SAVEPOINT bp_update_run_note;")
    try:
        run_row = conn.execute(
            """
            SELECT tr.id, tr.test_case_id, tc.project_id
            FROM test_run tr
            JOIN test_case tc ON tc.id = tr.test_case_id
            WHERE tr.id = ?;
            """,
            (run_id,),
        ).fetchone()
        if run_row is None:
            raise ValueError(f"Test run #{run_id} not found.")

        case_id = int(run_row["test_case_id"])
        proj_id = int(run_row["project_id"])
        linked_capture_ids, linked_sources = _resolve_logical_run_captures(conn, run_id)

        has_run_updated = "updated_at" in set(table_columns(conn, "test_run"))
        if has_run_updated:
            conn.execute(
                "UPDATE test_run SET note = ?, updated_at = ? WHERE id = ?;",
                (normalized_note, now, run_id),
            )
        else:
            conn.execute(
                "UPDATE test_run SET note = ? WHERE id = ?;",
                (normalized_note, run_id),
            )

        conn.execute("UPDATE project SET ts_last_modified = ? WHERE id = ?;", (now, proj_id))
        conn.execute("RELEASE SAVEPOINT bp_update_run_note;")
        return {
            "run_id": run_id,
            "test_case_id": case_id,
            "project_id": proj_id,
            "updated_capture_ids": linked_capture_ids if linked_capture_ids else [run_id],
            "linked_capture_ids": linked_capture_ids,
            "linked_sources": linked_sources,
            "note": normalized_note,
            "has_note": bool(normalized_note),
            "updated_at": now,
        }
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT bp_update_run_note;")
        conn.execute("RELEASE SAVEPOINT bp_update_run_note;")
        raise


def reassign_run_to_case(
    conn: sqlite3.Connection,
    capture_id: int,
    target_case_id: int,
) -> dict[str, Any]:
    """Atomically reassign a logical ``test_run`` (and all linked companion ``hub_capture`` rows) to another case.

    Preserves all raw samples, waveforms, telemetry satellites, timestamps, and ``hw_snapshot_hash``.
    Updates ``test_case_id``, refreshes ``updated_at`` on moved run and affected cases, applies case
    status lifecycle rules, updates split-plot queue references, and returns a deterministic Undo receipt.
    """
    run_id = int(capture_id)
    tgt_cid = int(target_case_id)
    now = _identity_utc_now_iso()

    conn.execute("SAVEPOINT bp_reassign_run;")
    try:
        run_row = conn.execute(
            "SELECT id, test_case_id, title FROM test_run WHERE id = ?;",
            (run_id,),
        ).fetchone()
        if run_row is None:
            raise ValueError(f"Test run #{run_id} not found.")

        src_cid = int(run_row["test_case_id"])
        tgt_row = conn.execute(
            "SELECT id, project_id, status FROM test_case WHERE id = ?;",
            (tgt_cid,),
        ).fetchone()
        if tgt_row is None:
            raise ValueError(f"Target test case #{tgt_cid} not found.")

        if src_cid == tgt_cid:
            conn.execute("RELEASE SAVEPOINT bp_reassign_run;")
            return {
                "noop": True,
                "run_id": run_id,
                "moved_run_ids": [],
                "moved_capture_ids": [],
                "source_case_id": src_cid,
                "target_case_id": tgt_cid,
            }

        src_row = conn.execute(
            "SELECT id, project_id, status FROM test_case WHERE id = ?;",
            (src_cid,),
        ).fetchone()
        if src_row is None:
            raise ValueError(f"Source test case #{src_cid} not found.")

        src_proj_id = int(src_row["project_id"])
        tgt_proj_id = int(tgt_row["project_id"])
        prev_src_status = str(src_row["status"] or "PLANNED")
        prev_tgt_status = str(tgt_row["status"] or "PLANNED")

        # Determine 1-based Run index inside source case before moving
        sib_ids = [
            int(r["id"])
            for r in conn.execute(
                "SELECT id FROM test_run WHERE test_case_id = ? ORDER BY id ASC;",
                (src_cid,),
            ).fetchall()
        ]
        try:
            run_index = sib_ids.index(run_id) + 1
        except ValueError:
            run_index = 1
        run_label = f"Run {run_index}"

        # All companion hub_capture rows linked to this logical run move atomically with test_run
        linked_capture_ids, linked_sources = _resolve_logical_run_captures(conn, run_id)
        companion_count = max(0, len(linked_capture_ids) - 1)

        src_case_label = _format_case_brief_label(conn, src_cid)
        tgt_case_label = _format_case_brief_label(conn, tgt_cid)

        has_run_updated = "updated_at" in set(table_columns(conn, "test_run"))
        has_case_updated = "updated_at" in set(table_columns(conn, "test_case"))

        if has_run_updated:
            conn.execute(
                "UPDATE test_run SET test_case_id = ?, updated_at = ? WHERE id = ?;",
                (tgt_cid, now, run_id),
            )
        else:
            conn.execute(
                "UPDATE test_run SET test_case_id = ? WHERE id = ?;",
                (tgt_cid, run_id),
            )

        # Target case lifecycle: promote PLANNED -> IN-PROGRESS on receiving a run
        new_tgt_status = "IN-PROGRESS" if prev_tgt_status == "PLANNED" else prev_tgt_status
        _update_case_status_and_ts(
            conn,
            tgt_cid,
            new_status=(new_tgt_status if new_tgt_status != prev_tgt_status else None),
            now_iso=now,
            has_case_updated_at=has_case_updated,
        )

        # Source case lifecycle: demote IN-PROGRESS -> PLANNED if no runs remain
        remaining_src = int(
            conn.execute("SELECT COUNT(*) FROM test_run WHERE test_case_id = ?;", (src_cid,)).fetchone()[0]
        )
        new_src_status = "PLANNED" if (remaining_src == 0 and prev_src_status == "IN-PROGRESS") else prev_src_status
        _update_case_status_and_ts(
            conn,
            src_cid,
            new_status=(new_src_status if new_src_status != prev_src_status else None),
            now_iso=now,
            has_case_updated_at=has_case_updated,
        )

        # Keep split-plot project_run_queue completion pointers consistent & reversible
        queue_changes: list[dict[str, Any]] = []
        if "project_run_queue" in table_names(conn):
            linked_q_rows = conn.execute(
                "SELECT id, status, completed_run_id FROM project_run_queue WHERE completed_run_id = ?;",
                (run_id,),
            ).fetchall()
            for qr in linked_q_rows:
                queue_changes.append(
                    {
                        "id": int(qr["id"]),
                        "prev_status": str(qr["status"]),
                        "prev_completed_run_id": int(qr["completed_run_id"]) if qr["completed_run_id"] is not None else None,
                    }
                )
                conn.execute(
                    "UPDATE project_run_queue SET status = 'pending', completed_run_id = NULL WHERE id = ?;",
                    (int(qr["id"]),),
                )
            if src_proj_id == tgt_proj_id:
                tgt_pending = conn.execute(
                    """
                    SELECT id, status, completed_run_id
                    FROM project_run_queue
                    WHERE project_id = ? AND test_case_id = ? AND status = 'pending'
                    ORDER BY block_index ASC, position ASC, id ASC
                    LIMIT 1;
                    """,
                    (tgt_proj_id, tgt_cid),
                ).fetchone()
                if tgt_pending is not None:
                    queue_changes.append(
                        {
                            "id": int(tgt_pending["id"]),
                            "prev_status": str(tgt_pending["status"]),
                            "prev_completed_run_id": None,
                        }
                    )
                    conn.execute(
                        "UPDATE project_run_queue SET status = 'completed', completed_run_id = ? WHERE id = ?;",
                        (run_id, int(tgt_pending["id"])),
                    )

        for pid in sorted({src_proj_id, tgt_proj_id}):
            conn.execute("UPDATE project SET ts_last_modified = ? WHERE id = ?;", (now, pid))

        conn.execute("RELEASE SAVEPOINT bp_reassign_run;")
        return {
            "noop": False,
            "run_id": run_id,
            "moved_run_ids": [run_id],
            "moved_capture_ids": linked_capture_ids if linked_capture_ids else [run_id],
            "linked_capture_ids": linked_capture_ids,
            "linked_sources": linked_sources,
            "companion_count": companion_count,
            "source_case_id": src_cid,
            "target_case_id": tgt_cid,
            "source_project_id": src_proj_id,
            "target_project_id": tgt_proj_id,
            "prev_source_status": prev_src_status,
            "prev_target_status": prev_tgt_status,
            "new_source_status": new_src_status,
            "new_target_status": new_tgt_status,
            "run_label": run_label,
            "source_case_label": src_case_label,
            "target_case_label": tgt_case_label,
            "queue_changes": queue_changes,
        }
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT bp_reassign_run;")
        conn.execute("RELEASE SAVEPOINT bp_reassign_run;")
        raise


def undo_run_reassignment(
    conn: sqlite3.Connection,
    receipt: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Atomically revert a previous ``reassign_run_to_case()`` receipt. Fails soft if records were deleted."""
    if not isinstance(receipt, Mapping) or receipt.get("noop"):
        return {"undone": False, "reason": "noop"}

    raw_src = receipt.get("source_case_id")
    raw_tgt = receipt.get("target_case_id")
    if raw_src is None:
        return {"undone": False, "reason": "invalid_receipt"}
    src_cid = int(raw_src)
    tgt_cid = int(raw_tgt) if raw_tgt is not None else None

    raw_run_ids = receipt.get("moved_run_ids")
    if isinstance(raw_run_ids, Sequence) and not isinstance(raw_run_ids, (str, bytes)) and raw_run_ids:
        run_ids = [int(x) for x in raw_run_ids if x is not None]
    elif receipt.get("run_id") is not None:
        run_ids = [int(receipt["run_id"])]
    elif isinstance(receipt.get("moved_capture_ids"), Sequence) and not isinstance(receipt.get("moved_capture_ids"), (str, bytes)):
        run_ids = [int(x) for x in receipt["moved_capture_ids"] if x is not None]
    else:
        run_ids = []

    if not run_ids:
        return {"undone": False, "reason": "invalid_receipt"}

    now = _identity_utc_now_iso()
    conn.execute("SAVEPOINT bp_undo_reassign_run;")
    try:
        src_row = conn.execute("SELECT id, project_id FROM test_case WHERE id = ?;", (src_cid,)).fetchone()
        if src_row is None:
            conn.execute("RELEASE SAVEPOINT bp_undo_reassign_run;")
            return {"undone": False, "reason": "source_case_deleted"}

        ph = ", ".join("?" for _ in run_ids)
        existing_runs = [
            int(r["id"])
            for r in conn.execute(f"SELECT id FROM test_run WHERE id IN ({ph});", run_ids).fetchall()
        ]
        if not existing_runs:
            conn.execute("RELEASE SAVEPOINT bp_undo_reassign_run;")
            return {"undone": False, "reason": "run_deleted"}

        has_run_updated = "updated_at" in set(table_columns(conn, "test_run"))
        has_case_updated = "updated_at" in set(table_columns(conn, "test_case"))

        eph = ", ".join("?" for _ in existing_runs)
        if has_run_updated:
            conn.execute(
                f"UPDATE test_run SET test_case_id = ?, updated_at = ? WHERE id IN ({eph});",
                [src_cid, now, *existing_runs],
            )
        else:
            conn.execute(
                f"UPDATE test_run SET test_case_id = ? WHERE id IN ({eph});",
                [src_cid, *existing_runs],
            )

        prev_src_status = str(receipt.get("prev_source_status") or "").strip() or None
        _update_case_status_and_ts(
            conn,
            src_cid,
            new_status=prev_src_status,
            now_iso=now,
            has_case_updated_at=has_case_updated,
        )

        touched_projects = {int(src_row["project_id"])}
        if tgt_cid is not None:
            tgt_row = conn.execute("SELECT id, project_id FROM test_case WHERE id = ?;", (tgt_cid,)).fetchone()
            if tgt_row is not None:
                prev_tgt_status = str(receipt.get("prev_target_status") or "").strip() or None
                _update_case_status_and_ts(
                    conn,
                    tgt_cid,
                    new_status=prev_tgt_status,
                    now_iso=now,
                    has_case_updated_at=has_case_updated,
                )
                touched_projects.add(int(tgt_row["project_id"]))

        if "project_run_queue" in table_names(conn):
            for qc in reversed(list(receipt.get("queue_changes") or [])):
                if not isinstance(qc, Mapping) or qc.get("id") is None:
                    continue
                qid = int(qc["id"])
                q_exists = conn.execute("SELECT 1 FROM project_run_queue WHERE id = ?;", (qid,)).fetchone()
                if q_exists is None:
                    continue
                prev_q_status = str(qc.get("prev_status") or "pending")
                prev_q_rid = qc.get("prev_completed_run_id")
                conn.execute(
                    "UPDATE project_run_queue SET status = ?, completed_run_id = ? WHERE id = ?;",
                    (prev_q_status, int(prev_q_rid) if prev_q_rid is not None else None, qid),
                )

        for pid in sorted(touched_projects):
            conn.execute("UPDATE project SET ts_last_modified = ? WHERE id = ?;", (now, pid))

        conn.execute("RELEASE SAVEPOINT bp_undo_reassign_run;")
        return {
            "undone": True,
            "run_id": existing_runs[0],
            "moved_run_ids": existing_runs,
            "moved_capture_ids": list(receipt.get("moved_capture_ids") or existing_runs),
            "source_case_id": src_cid,
            "target_case_id": tgt_cid,
            "affected_project_ids": sorted(touched_projects),
        }
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT bp_undo_reassign_run;")
        conn.execute("RELEASE SAVEPOINT bp_undo_reassign_run;")
        raise


COMPONENT_PROFILE_DOMAINS: tuple[str, ...] = ("motherboard", "ram", "cpu", "gpu")

COMPONENT_SATELLITE_TABLES: dict[str, str] = {
    "motherboard": "sat_motherboard_profile",
    "ram": "sat_ram_profile",
    "cpu": "sat_cpu_profile",
    "gpu": "sat_gpu_profile",
}

COMPONENT_SATELLITE_FIELDS: dict[str, tuple[str, ...]] = {
    "motherboard": ("bios_version", "agesa_version", "bclk_mhz", "bclk_mode", "rebar_enabled", "spread_spectrum"),
    "ram": ("ram_mts", "mclk_mhz", "uclk_mclk_ratio", "fclk_mhz", "primary_timings", "secondary_timings"),
    "cpu": ("pbo_mode", "boost_override_mhz", "co_summary", "ppt_w", "tdc_a", "edc_a", "smt_enabled"),
    "gpu": ("core_offset_mhz", "core_vf_cap_mhz", "mem_offset_mhz", "power_limit_pct", "voltage_mv"),
}


def _norm_domain(domain: Any) -> str:
    d = str(domain or "").strip().lower()
    if d not in COMPONENT_SATELLITE_TABLES:
        raise ValueError(f"Invalid component profile domain: {domain!r}")
    return d


def _norm_opt_text(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def _norm_opt_int(val: Any) -> int | None:
    if val in (None, "") or isinstance(val, bool):
        return None
    iv = int(round(float(val)))
    return iv if iv > 0 else None


def _norm_opt_signed_int(val: Any) -> int | None:
    if val in (None, "") or isinstance(val, bool):
        return None
    return int(round(float(val)))


def _norm_opt_float(val: Any) -> float | None:
    if val in (None, "") or isinstance(val, bool):
        return None
    fv = float(val)
    return round(fv, 3) if fv > 0.0 else None


def _norm_opt_flag(val: Any) -> int | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        iv = int(val)
        if iv in (0, 1):
            return iv
        raise ValueError(f"Boolean flag must be 0 or 1, got {val!r}")
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on", "enabled"):
        return 1
    if s in ("0", "false", "no", "off", "disabled"):
        return 0
    raise ValueError(f"Invalid boolean flag value: {val!r}")


def _norm_extra_json(raw: Any) -> str | None:
    if raw in (None, ""):
        return None
    if isinstance(raw, Mapping):
        clean = {str(k).strip(): v for k, v in raw.items() if str(k).strip() and v not in (None, "")}
        return json.dumps(clean, sort_keys=True, separators=(",", ":")) if clean else None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        parsed = json.loads(s)
        if not isinstance(parsed, dict):
            raise ValueError("extra_json must be a JSON object.")
        clean = {str(k).strip(): v for k, v in parsed.items() if str(k).strip() and v not in (None, "")}
        return json.dumps(clean, sort_keys=True, separators=(",", ":")) if clean else None
    raise ValueError("extra_json must be a JSON object or JSON string.")


def normalize_component_satellite(domain: str, raw_fields: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize domain-specific satellite fields, preserving explicit ``None`` for absent values."""
    d = _norm_domain(domain)
    src = dict(raw_fields) if isinstance(raw_fields, Mapping) else {}
    if d == "motherboard":
        bclk_mode = _norm_opt_text(src.get("bclk_mode"))
        if bclk_mode is not None:
            bclk_mode = bclk_mode.lower()
            if bclk_mode not in ("sync", "async_eclk"):
                raise ValueError(f"Invalid bclk_mode: {bclk_mode!r}")
        return {
            "bios_version": _norm_opt_text(src.get("bios_version")),
            "agesa_version": _norm_opt_text(src.get("agesa_version")),
            "bclk_mhz": _norm_opt_float(src.get("bclk_mhz")),
            "bclk_mode": bclk_mode,
            "rebar_enabled": _norm_opt_flag(src.get("rebar_enabled")),
            "spread_spectrum": _norm_opt_flag(src.get("spread_spectrum")),
        }
    if d == "ram":
        return {
            "ram_mts": _norm_opt_int(src.get("ram_mts")),
            "mclk_mhz": _norm_opt_float(src.get("mclk_mhz")),
            "uclk_mclk_ratio": _norm_opt_text(src.get("uclk_mclk_ratio")),
            "fclk_mhz": _norm_opt_float(src.get("fclk_mhz")),
            "primary_timings": _norm_opt_text(src.get("primary_timings")),
            "secondary_timings": _norm_opt_text(src.get("secondary_timings")),
        }
    if d == "cpu":
        return {
            "pbo_mode": _norm_opt_text(src.get("pbo_mode")),
            "boost_override_mhz": _norm_opt_signed_int(src.get("boost_override_mhz")),
            "co_summary": _norm_opt_text(src.get("co_summary")),
            "ppt_w": _norm_opt_float(src.get("ppt_w")),
            "tdc_a": _norm_opt_float(src.get("tdc_a")),
            "edc_a": _norm_opt_float(src.get("edc_a")),
            "smt_enabled": _norm_opt_flag(src.get("smt_enabled")),
        }
    return {
        "core_offset_mhz": _norm_opt_signed_int(src.get("core_offset_mhz")),
        "core_vf_cap_mhz": _norm_opt_int(src.get("core_vf_cap_mhz")),
        "mem_offset_mhz": _norm_opt_signed_int(src.get("mem_offset_mhz")),
        "power_limit_pct": _norm_opt_float(src.get("power_limit_pct")),
        "voltage_mv": _norm_opt_float(src.get("voltage_mv")),
    }


def compute_component_profile_hash(
    domain: str,
    satellite_fields: Mapping[str, Any] | None,
    extra_json: Any = None,
) -> str:
    """Canonical SHA-256 hash over ``(domain, satellite_fields, extra_json)`` for idempotent deduplication."""
    d = _norm_domain(domain)
    sat = normalize_component_satellite(d, satellite_fields)
    canon_sat: dict[str, Any] = {}
    for k, v in sat.items():
        if isinstance(v, str):
            canon_sat[k] = v.strip().lower()
        elif isinstance(v, float):
            canon_sat[k] = round(v, 2)
        else:
            canon_sat[k] = v
    ex_str = _norm_extra_json(extra_json)
    ex_obj = json.loads(ex_str) if ex_str else None
    payload = {"domain": d, "satellite": canon_sat, "extra": ex_obj}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_legacy_hw_tuning_row(row: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Split a legacy monolithic ``hardware_tuning_profiles`` row into 4-domain component profile specs."""
    out: dict[str, dict[str, Any]] = {}
    base_name = _norm_opt_text(row.get("name")) or "Legacy Profile"
    hw_id = int(row["hardware_id"]) if row.get("hardware_id") not in (None, "") else None
    notes = _norm_opt_text(row.get("notes"))
    try:
        extra_str = _norm_extra_json(row.get("extra_json"))
    except ValueError:
        extra_str = None
    extra_claimed = False

    ram_mts = _norm_opt_int(row.get("ram_mts"))
    mclk_mhz = _norm_opt_float(row.get("mclk_mhz"))
    uclk_ratio = _norm_opt_text(row.get("uclk_mclk_ratio"))
    fclk_mhz = _norm_opt_float(row.get("fclk_mhz"))
    primary_timings = _norm_opt_text(row.get("primary_timings"))
    secondary_timings = _norm_opt_text(row.get("secondary_timings"))
    bios_version = _norm_opt_text(row.get("bios_version"))
    bclk_mhz = _norm_opt_float(row.get("bclk_mhz"))
    cpu_tuning = _norm_opt_text(row.get("cpu_tuning"))
    gpu_tuning = _norm_opt_text(row.get("gpu_tuning"))

    if any(v is not None for v in (ram_mts, mclk_mhz, uclk_ratio, fclk_mhz, primary_timings, secondary_timings)):
        ram_sat = normalize_component_satellite(
            "ram",
            {
                "ram_mts": ram_mts,
                "mclk_mhz": mclk_mhz,
                "uclk_mclk_ratio": uclk_ratio,
                "fclk_mhz": fclk_mhz,
                "primary_timings": primary_timings,
                "secondary_timings": secondary_timings,
            },
        )
        ram_name_bits: list[str] = []
        if ram_mts:
            ram_name_bits.append(f"DDR5-{ram_mts}" if ram_mts >= 4400 else f"RAM-{ram_mts}")
        if uclk_ratio:
            ram_name_bits.append(uclk_ratio)
        if primary_timings:
            digits = re.findall(r"\d+", primary_timings)
            if digits:
                ram_name_bits.append(f"CL{digits[0]}")
        ram_name = base_name if not any(v is not None for v in (bios_version, bclk_mhz, cpu_tuning, gpu_tuning)) else (
            " ".join(ram_name_bits) or f"{base_name} (RAM)"
        )
        out["ram"] = {
            "domain": "ram",
            "name": ram_name,
            "hardware_id": hw_id,
            "satellite": ram_sat,
            "extra_json": extra_str,
            "notes": notes,
        }
        extra_claimed = True

    if bios_version is not None or bclk_mhz is not None:
        bclk_mode: str | None = None
        if bclk_mhz is not None:
            if abs(bclk_mhz - 100.0) >= 0.5:
                if ram_mts is not None and mclk_mhz is not None:
                    nom_mclk = ram_mts / 2.0
                    if abs(mclk_mhz - nom_mclk) <= 15.0:
                        bclk_mode = "async_eclk"
                    elif abs(mclk_mhz - nom_mclk * (bclk_mhz / 100.0)) <= 20.0:
                        bclk_mode = "sync"
                elif mclk_mhz is None and ram_mts is None:
                    bclk_mode = "sync"
            else:
                bclk_mode = "sync"
        mb_sat = normalize_component_satellite(
            "motherboard",
            {
                "bios_version": bios_version,
                "bclk_mhz": bclk_mhz,
                "bclk_mode": bclk_mode,
            },
        )
        mb_bits: list[str] = []
        if bios_version:
            mb_bits.append(f"BIOS {bios_version}")
        if bclk_mhz is not None and abs(bclk_mhz - 100.0) >= 0.5:
            lbl = "eCLK" if bclk_mode == "async_eclk" else "BCLK"
            mb_bits.append(f"{lbl} {bclk_mhz:g}")
        mb_name = base_name if (not out and cpu_tuning is None and gpu_tuning is None) else (
            " · ".join(mb_bits) or f"{base_name} (Motherboard)"
        )
        out["motherboard"] = {
            "domain": "motherboard",
            "name": mb_name,
            "hardware_id": hw_id,
            "satellite": mb_sat,
            "extra_json": None if extra_claimed else extra_str,
            "notes": None if out else notes,
        }
        extra_claimed = True

    if cpu_tuning is not None:
        is_stock = cpu_tuning.lower() == "stock"
        cpu_sat = normalize_component_satellite(
            "cpu",
            {
                "pbo_mode": "Stock" if is_stock else None,
                "co_summary": None if is_stock else cpu_tuning,
            },
        )
        out["cpu"] = {
            "domain": "cpu",
            "name": cpu_tuning,
            "hardware_id": hw_id,
            "satellite": cpu_sat,
            "extra_json": None if extra_claimed else extra_str,
            "notes": cpu_tuning if not is_stock else None,
        }
        extra_claimed = True

    if gpu_tuning is not None:
        core_off: int | None = None
        mem_off: int | None = None
        cm = re.search(r"([+-]?\d+)\s*(?:mhz\s*)?core", gpu_tuning, re.IGNORECASE)
        mm = re.search(r"([+-]?\d+)\s*(?:mhz\s*)?mem", gpu_tuning, re.IGNORECASE)
        if cm:
            core_off = int(cm.group(1))
        if mm:
            mem_off = int(mm.group(1))
        gpu_sat = normalize_component_satellite(
            "gpu",
            {
                "core_offset_mhz": core_off,
                "mem_offset_mhz": mem_off,
            },
        )
        out["gpu"] = {
            "domain": "gpu",
            "name": gpu_tuning,
            "hardware_id": hw_id,
            "satellite": gpu_sat,
            "extra_json": None if extra_claimed else extra_str,
            "notes": gpu_tuning if (core_off is None and mem_off is None) else None,
        }
        extra_claimed = True

    if not out:
        # Preserve name-only / extra_json-only legacy records without data loss
        out["motherboard"] = {
            "domain": "motherboard",
            "name": base_name,
            "hardware_id": hw_id,
            "satellite": normalize_component_satellite("motherboard", {}),
            "extra_json": extra_str,
            "notes": notes,
        }
    return out


def _populate_profile_provenance(conn: sqlite3.Connection, fields: dict[str, Any]) -> dict[str, Any]:
    out = dict(fields)
    if not str(out.get("uid") or "").strip():
        out["uid"] = generate_uuid7()
    meta = get_db_meta(conn)
    tables = table_names(conn)
    if not str(out.get("origin_instance_id") or "").strip():
        inst_id = str(meta.get("instance_id") or "").strip() or generate_uuid4()
        if "db_meta" in tables and not meta.get("instance_id"):
            set_db_meta(conn, "instance_id", inst_id)
        out["origin_instance_id"] = inst_id
    if not str(out.get("author_id") or "").strip():
        auth_id = str(meta.get("local_author_id") or "").strip()
        if not auth_id:
            auth_id, auth_name = load_or_create_local_author()
            if "hub_author" in tables:
                upsert_author(conn, auth_id, auth_name)
            if "db_meta" in tables:
                set_db_meta(conn, "local_author_id", auth_id)
        elif "hub_author" in tables:
            if conn.execute("SELECT 1 FROM hub_author WHERE author_id = ?;", (auth_id,)).fetchone() is None:
                s_id, s_name = load_or_create_local_author(persist=False)
                upsert_author(conn, auth_id, s_name if s_id == auth_id else default_author_name())
        out["author_id"] = auth_id
    return out


def _write_component_satellite(
    conn: sqlite3.Connection,
    profile_id: int,
    domain: str,
    sat_fields: Mapping[str, Any],
) -> None:
    d = _norm_domain(domain)
    sat_tbl = COMPONENT_SATELLITE_TABLES[d]
    cols = COMPONENT_SATELLITE_FIELDS[d]
    norm_sat = normalize_component_satellite(d, sat_fields)
    all_cols = ("component_profile_id",) + cols
    ph = ", ".join("?" for _ in all_cols)
    upd_sql = ", ".join(f"{c} = excluded.{c}" for c in cols)
    conn.execute(
        f"""
        INSERT INTO {sat_tbl} ({', '.join(all_cols)})
        VALUES ({ph})
        ON CONFLICT(component_profile_id) DO UPDATE SET {upd_sql};
        """,
        [int(profile_id)] + [norm_sat[c] for c in cols],
    )


def create_component_profile(
    conn: sqlite3.Connection,
    domain: str,
    name: str,
    satellite_fields: Mapping[str, Any] | None = None,
    *,
    hardware_id: int | None = None,
    extra_json: Any = None,
    notes: str | None = None,
    uid: str | None = None,
    author_id: str | None = None,
    origin_instance_id: str | None = None,
    created_at: str | None = None,
) -> int:
    """Insert a new Hub + Domain Satellite component profile row."""
    d = _norm_domain(domain)
    clean_name = _norm_opt_text(name)
    if not clean_name:
        raise ValueError("Component Profile name is required.")
    hw_id = int(hardware_id) if hardware_id not in (None, "") else None
    ex_str = _norm_extra_json(extra_json)
    norm_sat = normalize_component_satellite(d, satellite_fields)
    cfg_hash = compute_component_profile_hash(d, norm_sat, ex_str)
    now = _identity_utc_now_iso()

    fields: dict[str, Any] = {
        "domain": d,
        "name": clean_name,
        "hardware_id": hw_id,
        "config_hash": cfg_hash,
        "extra_json": ex_str,
        "notes": _norm_opt_text(notes),
        "created_at": str(created_at or "").strip() or now,
        "updated_at": now,
    }
    if uid:
        fields["uid"] = uid
    if author_id:
        fields["author_id"] = author_id
    if origin_instance_id:
        fields["origin_instance_id"] = origin_instance_id
    fields = _populate_profile_provenance(conn, fields)

    cols = list(fields.keys())
    ph = ", ".join("?" for _ in cols)
    cur = conn.execute(
        f"INSERT INTO component_profiles ({', '.join(cols)}) VALUES ({ph});",
        [fields[c] for c in cols],
    )
    pid = int(cur.lastrowid)
    _write_component_satellite(conn, pid, d, norm_sat)
    return pid


def update_component_profile(
    conn: sqlite3.Connection,
    profile_id: int,
    *,
    name: str | None = None,
    satellite_fields: Mapping[str, Any] | None = None,
    hardware_id: Any = ...,
    extra_json: Any = ...,
    notes: Any = ...,
) -> int:
    """Update an existing component profile Hub + Satellite row and recompute ``config_hash``."""
    cur_prof = get_component_profile(conn, int(profile_id))
    if cur_prof is None:
        raise ValueError(f"Component Profile #{profile_id} does not exist.")
    d = str(cur_prof["domain"])
    new_name = _norm_opt_text(name) if name is not None else str(cur_prof["name"])
    if not new_name:
        raise ValueError("Component Profile name is required.")
    new_hw = cur_prof.get("hardware_id") if hardware_id is ... else (
        int(hardware_id) if hardware_id not in (None, "") else None
    )
    new_ex = cur_prof.get("extra_json") if extra_json is ... else _norm_extra_json(extra_json)
    new_notes = cur_prof.get("notes") if notes is ... else _norm_opt_text(notes)
    new_sat = normalize_component_satellite(
        d,
        cur_prof.get("satellite") if satellite_fields is None else satellite_fields,
    )
    cfg_hash = compute_component_profile_hash(d, new_sat, new_ex)
    now = _identity_utc_now_iso()

    conn.execute(
        """
        UPDATE component_profiles
        SET name = ?, hardware_id = ?, config_hash = ?, extra_json = ?, notes = ?, updated_at = ?
        WHERE id = ?;
        """,
        (new_name, new_hw, cfg_hash, new_ex, new_notes, now, int(profile_id)),
    )
    _write_component_satellite(conn, int(profile_id), d, new_sat)
    return int(profile_id)


def upsert_component_profile(
    conn: sqlite3.Connection,
    data: Mapping[str, Any],
    profile_id: int | None = None,
) -> int:
    """Create or update a component profile from a dict containing hub fields and either a
    ``satellite`` sub-dict or flat domain columns."""
    domain = _norm_domain(data.get("domain"))
    sat_in = data.get("satellite") if isinstance(data.get("satellite"), Mapping) else data
    if profile_id is not None:
        existing = get_component_profile(conn, int(profile_id))
        if existing is None:
            raise ValueError(f"Component Profile #{profile_id} does not exist.")
        if str(existing["domain"]) != domain:
            raise ValueError(
                f"Cannot change Component Profile #{profile_id} domain from {existing['domain']!r} to {domain!r}."
            )
        return update_component_profile(
            conn,
            int(profile_id),
            name=str(data.get("name") or ""),
            satellite_fields=sat_in,
            hardware_id=data.get("hardware_id"),
            extra_json=data.get("extra_json"),
            notes=data.get("notes"),
        )
    return create_component_profile(
        conn,
        domain,
        str(data.get("name") or ""),
        sat_in,
        hardware_id=data.get("hardware_id"),
        extra_json=data.get("extra_json"),
        notes=data.get("notes"),
        uid=data.get("uid"),
        author_id=data.get("author_id"),
        origin_instance_id=data.get("origin_instance_id"),
        created_at=data.get("created_at"),
    )


def find_or_create_component_profile(
    conn: sqlite3.Connection,
    domain: str,
    name: str,
    satellite_fields: Mapping[str, Any] | None = None,
    *,
    hardware_id: int | None = None,
    extra_json: Any = None,
    notes: str | None = None,
) -> tuple[int, bool]:
    """Return ``(profile_id, created)``, matching an existing profile on ``(domain, config_hash)`` first."""
    d = _norm_domain(domain)
    ex_str = _norm_extra_json(extra_json)
    norm_sat = normalize_component_satellite(d, satellite_fields)
    cfg_hash = compute_component_profile_hash(d, norm_sat, ex_str)
    hit = conn.execute(
        "SELECT id FROM component_profiles WHERE domain = ? AND config_hash = ? ORDER BY id ASC LIMIT 1;",
        (d, cfg_hash),
    ).fetchone()
    if hit is not None:
        return int(hit["id"]), False
    pid = create_component_profile(
        conn,
        d,
        name,
        norm_sat,
        hardware_id=hardware_id,
        extra_json=ex_str,
        notes=notes,
    )
    return pid, True


def delete_component_profile(conn: sqlite3.Connection, profile_id: int) -> None:
    conn.execute("DELETE FROM component_profiles WHERE id = ?;", (int(profile_id),))


def _attach_satellites_bulk(
    conn: sqlite3.Connection,
    hub_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not hub_rows:
        return []
    ids_by_domain: dict[str, list[int]] = defaultdict(list)
    for row in hub_rows:
        ids_by_domain[str(row["domain"])].append(int(row["id"]))

    sat_by_id: dict[int, dict[str, Any]] = {}
    for d, pids in ids_by_domain.items():
        sat_tbl = COMPONENT_SATELLITE_TABLES.get(d)
        if not sat_tbl:
            continue
        fields = COMPONENT_SATELLITE_FIELDS[d]
        for i in range(0, len(pids), 500):
            chunk = pids[i : i + 500]
            ph = ", ".join("?" for _ in chunk)
            for srow in conn.execute(
                f"SELECT * FROM {sat_tbl} WHERE component_profile_id IN ({ph});",
                chunk,
            ):
                sd = dict(srow)
                cid = int(sd.pop("component_profile_id"))
                sat_by_id[cid] = {f: sd.get(f) for f in fields}

    out: list[dict[str, Any]] = []
    for row in hub_rows:
        d = str(row["domain"])
        pid = int(row["id"])
        fields = COMPONENT_SATELLITE_FIELDS.get(d, ())
        sat = sat_by_id.get(pid) or {f: None for f in fields}
        enriched = dict(row)
        enriched["satellite"] = sat
        out.append(enriched)
    return out


def get_component_profile(
    conn: sqlite3.Connection,
    profile_id: int | None,
) -> dict[str, Any] | None:
    if profile_id is None or "component_profiles" not in table_names(conn):
        return None
    row = conn.execute(
        """
        SELECT cp.*,
               sp.cpu AS hardware_cpu,
               sp.gpu AS hardware_gpu,
               (SELECT COUNT(*) FROM lnk_test_case_profile l WHERE l.component_profile_id = cp.id) AS case_count
        FROM component_profiles cp
        LEFT JOIN system_profile sp ON sp.id = cp.hardware_id
        WHERE cp.id = ?;
        """,
        (int(profile_id),),
    ).fetchone()
    if row is None:
        return None
    return _attach_satellites_bulk(conn, [dict(row)])[0]


def list_component_profiles(
    conn: sqlite3.Connection,
    *,
    domain: str | None = None,
    hardware_id: int | None = None,
) -> list[dict[str, Any]]:
    if "component_profiles" not in table_names(conn):
        return []
    where: list[str] = []
    params: list[Any] = []
    if domain is not None:
        where.append("cp.domain = ?")
        params.append(_norm_domain(domain))
    if hardware_id is not None:
        where.append("(cp.hardware_id IS NULL OR cp.hardware_id = ?)")
        params.append(int(hardware_id))
    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    has_auth = schema_has_author_provenance(conn, "component_profiles")
    auth_sel = "ha.display_name AS author_name," if has_auth else "NULL AS author_name,"
    auth_join = "LEFT JOIN hub_author ha ON ha.author_id = cp.author_id" if has_auth else ""
    rows = conn.execute(
        f"""
        SELECT cp.*,
               {auth_sel}
               sp.cpu AS hardware_cpu,
               sp.gpu AS hardware_gpu,
               (SELECT COUNT(*) FROM lnk_test_case_profile l WHERE l.component_profile_id = cp.id) AS case_count
        FROM component_profiles cp
        {auth_join}
        LEFT JOIN system_profile sp ON sp.id = cp.hardware_id
        {where_sql}
        ORDER BY CASE cp.domain
                     WHEN 'motherboard' THEN 0
                     WHEN 'ram' THEN 1
                     WHEN 'cpu' THEN 2
                     WHEN 'gpu' THEN 3
                     ELSE 4
                 END ASC,
                 LOWER(cp.name) ASC,
                 cp.id ASC;
        """,
        params,
    ).fetchall()
    return _attach_satellites_bulk(conn, [dict(r) for r in rows])


def set_test_case_profiles(
    conn: sqlite3.Connection,
    test_case_id: int,
    domain_to_profile_id: Mapping[str, int | None],
    *,
    replace_all: bool = False,
) -> None:
    """Set or clear linked component profiles for ``test_case_id`` with strict domain integrity checks.

    When ``replace_all=False`` (default), only domains present as keys in ``domain_to_profile_id``
    are updated or cleared (leaving omitted domains untouched, ideal for bulk patching).
    """
    tc_id = int(test_case_id)
    target_map: dict[str, int | None] = {}
    if replace_all:
        for d in COMPONENT_PROFILE_DOMAINS:
            target_map[d] = None
    for k, v in domain_to_profile_id.items():
        d = _norm_domain(k)
        target_map[d] = int(v) if v not in (None, "") else None

    for d, pid in target_map.items():
        if pid is None:
            conn.execute(
                "DELETE FROM lnk_test_case_profile WHERE test_case_id = ? AND domain = ?;",
                (tc_id, d),
            )
            continue
        hit = conn.execute(
            "SELECT id, domain FROM component_profiles WHERE id = ?;",
            (pid,),
        ).fetchone()
        if hit is None:
            raise ValueError(f"Component Profile #{pid} does not exist.")
        actual_domain = str(hit["domain"])
        if actual_domain != d:
            raise ValueError(
                f"Domain mismatch: cannot link {actual_domain!r} profile #{pid} into {d!r} slot."
            )
        conn.execute(
            """
            INSERT INTO lnk_test_case_profile (test_case_id, domain, component_profile_id)
            VALUES (?, ?, ?)
            ON CONFLICT(test_case_id, domain) DO UPDATE SET component_profile_id = excluded.component_profile_id;
            """,
            (tc_id, d, pid),
        )


def get_profiles_for_cases(
    conn: sqlite3.Connection,
    case_ids: Sequence[int],
) -> dict[int, dict[str, dict[str, Any]]]:
    """Batch-load linked component profiles (with satellites) for many test cases (zero N+1)."""
    uniq_ids = sorted({int(cid) for cid in case_ids if cid is not None})
    out: dict[int, dict[str, dict[str, Any]]] = {cid: {} for cid in uniq_ids}
    if not uniq_ids or "lnk_test_case_profile" not in table_names(conn):
        return out

    links: list[tuple[int, str, int]] = []
    prof_ids: set[int] = set()
    for i in range(0, len(uniq_ids), 500):
        chunk = uniq_ids[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for r in conn.execute(
            f"""
            SELECT test_case_id, domain, component_profile_id
            FROM lnk_test_case_profile
            WHERE test_case_id IN ({ph});
            """,
            chunk,
        ):
            cid = int(r["test_case_id"])
            dom = str(r["domain"])
            pid = int(r["component_profile_id"])
            links.append((cid, dom, pid))
            prof_ids.add(pid)

    if not prof_ids:
        return out

    hub_rows: list[dict[str, Any]] = []
    sorted_pids = sorted(prof_ids)
    for i in range(0, len(sorted_pids), 500):
        chunk = sorted_pids[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for r in conn.execute(
            f"""
            SELECT cp.*,
                   sp.cpu AS hardware_cpu,
                   sp.gpu AS hardware_gpu
            FROM component_profiles cp
            LEFT JOIN system_profile sp ON sp.id = cp.hardware_id
            WHERE cp.id IN ({ph});
            """,
            chunk,
        ):
            hub_rows.append(dict(r))

    prof_by_id = {int(p["id"]): p for p in _attach_satellites_bulk(conn, hub_rows)}
    for cid, dom, pid in links:
        prof = prof_by_id.get(pid)
        if prof is not None:
            out[cid][dom] = prof
    return out


def get_test_case_profiles(
    conn: sqlite3.Connection,
    test_case_id: int,
) -> dict[str, dict[str, Any]]:
    return get_profiles_for_cases(conn, [int(test_case_id)]).get(int(test_case_id), {})


def ensure_component_profiles_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently create the 4-domain Component Profiles vault (Hub + 4 Satellites + Link)
    and non-destructively migrate any legacy ``hardware_tuning_profiles`` rows & ``test_case.hw_tuning_id`` links."""
    tables = table_names(conn)
    if "test_case" not in tables:
        return False
    changed = False

    if "component_profiles" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS component_profiles (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                uid                TEXT,
                author_id          TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
                origin_instance_id TEXT,
                domain             TEXT NOT NULL CHECK (domain IN ('motherboard', 'ram', 'cpu', 'gpu')),
                name               TEXT NOT NULL,
                hardware_id        INTEGER REFERENCES system_profile(id) ON DELETE SET NULL,
                config_hash        TEXT NOT NULL,
                extra_json         TEXT,
                notes              TEXT,
                created_at         TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at         TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )
        changed = True

    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_component_profiles_uid ON component_profiles(uid);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_component_profiles_author ON component_profiles(author_id);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_component_profiles_hw ON component_profiles(hardware_id);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_component_profiles_domain_hash ON component_profiles(domain, config_hash);"
    )

    sat_ddls: tuple[tuple[str, str], ...] = (
        (
            "sat_motherboard_profile",
            """
            CREATE TABLE IF NOT EXISTS sat_motherboard_profile (
                component_profile_id INTEGER PRIMARY KEY REFERENCES component_profiles(id) ON DELETE CASCADE,
                bios_version         TEXT,
                agesa_version        TEXT,
                bclk_mhz             REAL CHECK (bclk_mhz IS NULL OR bclk_mhz > 0),
                bclk_mode            TEXT CHECK (bclk_mode IS NULL OR bclk_mode IN ('sync', 'async_eclk')),
                rebar_enabled        INTEGER CHECK (rebar_enabled IS NULL OR rebar_enabled IN (0, 1)),
                spread_spectrum      INTEGER CHECK (spread_spectrum IS NULL OR spread_spectrum IN (0, 1))
            );
            """,
        ),
        (
            "sat_ram_profile",
            """
            CREATE TABLE IF NOT EXISTS sat_ram_profile (
                component_profile_id INTEGER PRIMARY KEY REFERENCES component_profiles(id) ON DELETE CASCADE,
                ram_mts              INTEGER CHECK (ram_mts IS NULL OR ram_mts > 0),
                mclk_mhz             REAL CHECK (mclk_mhz IS NULL OR mclk_mhz > 0),
                uclk_mclk_ratio      TEXT,
                fclk_mhz             REAL CHECK (fclk_mhz IS NULL OR fclk_mhz > 0),
                primary_timings      TEXT,
                secondary_timings    TEXT
            );
            """,
        ),
        (
            "sat_cpu_profile",
            """
            CREATE TABLE IF NOT EXISTS sat_cpu_profile (
                component_profile_id INTEGER PRIMARY KEY REFERENCES component_profiles(id) ON DELETE CASCADE,
                pbo_mode             TEXT,
                boost_override_mhz   INTEGER,
                co_summary           TEXT,
                ppt_w                REAL CHECK (ppt_w IS NULL OR ppt_w > 0),
                tdc_a                REAL CHECK (tdc_a IS NULL OR tdc_a > 0),
                edc_a                REAL CHECK (edc_a IS NULL OR edc_a > 0),
                smt_enabled          INTEGER CHECK (smt_enabled IS NULL OR smt_enabled IN (0, 1))
            );
            """,
        ),
        (
            "sat_gpu_profile",
            """
            CREATE TABLE IF NOT EXISTS sat_gpu_profile (
                component_profile_id INTEGER PRIMARY KEY REFERENCES component_profiles(id) ON DELETE CASCADE,
                core_offset_mhz      INTEGER,
                core_vf_cap_mhz      INTEGER CHECK (core_vf_cap_mhz IS NULL OR core_vf_cap_mhz > 0),
                mem_offset_mhz       INTEGER,
                power_limit_pct      REAL CHECK (power_limit_pct IS NULL OR power_limit_pct > 0),
                voltage_mv           REAL CHECK (voltage_mv IS NULL OR voltage_mv > 0)
            );
            """,
        ),
    )
    for tbl_n, ddl in sat_ddls:
        if tbl_n not in tables:
            conn.execute(ddl)
            changed = True

    if "lnk_test_case_profile" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS lnk_test_case_profile (
                test_case_id         INTEGER NOT NULL REFERENCES test_case(id) ON DELETE CASCADE,
                domain               TEXT NOT NULL CHECK (domain IN ('motherboard', 'ram', 'cpu', 'gpu')),
                component_profile_id INTEGER NOT NULL REFERENCES component_profiles(id) ON DELETE CASCADE,
                PRIMARY KEY (test_case_id, domain)
            );
            """
        )
        changed = True
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_lnk_test_case_profile_prof ON lnk_test_case_profile(component_profile_id);"
    )

    # Non-destructive migration from legacy monolithic hardware_tuning_profiles -> 4-domain vault
    tables_now = table_names(conn)
    tc_cols = set(table_columns(conn, "test_case"))
    if "hardware_tuning_profiles" in tables_now:
        legacy_rows = [
            dict(r)
            for r in conn.execute("SELECT * FROM hardware_tuning_profiles ORDER BY id ASC;").fetchall()
        ]
        legacy_id_to_domains: dict[int, dict[str, int]] = {}
        for lrow in legacy_rows:
            lid = int(lrow["id"])
            split_specs = split_legacy_hw_tuning_row(lrow)
            dom_ids: dict[str, int] = {}
            for dom, spec in split_specs.items():
                pid, _ = find_or_create_component_profile(
                    conn,
                    dom,
                    spec["name"],
                    spec["satellite"],
                    hardware_id=spec.get("hardware_id"),
                    extra_json=spec.get("extra_json"),
                    notes=spec.get("notes"),
                )
                dom_ids[dom] = pid
            legacy_id_to_domains[lid] = dom_ids

        if "hw_tuning_id" in tc_cols:
            for tc_r in conn.execute(
                "SELECT id, hw_tuning_id FROM test_case WHERE hw_tuning_id IS NOT NULL;"
            ).fetchall():
                tc_id = int(tc_r["id"])
                lid = int(tc_r["hw_tuning_id"])
                dom_map = legacy_id_to_domains.get(lid)
                if dom_map:
                    set_test_case_profiles(conn, tc_id, dom_map, replace_all=False)

        changed = True

    if "hw_tuning_id" in tc_cols:
        conn.execute("DROP INDEX IF EXISTS idx_test_case_hw_tuning;")
        _rebuild_table_preserve_data(
            conn,
            "test_case",
            "test_case__new",
            _TEST_CASE_NEW_DDL,
            post_indexes=(
                "CREATE INDEX IF NOT EXISTS idx_test_case_project ON test_case(project_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_app ON test_case(application_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_app_version ON test_case(application_version_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_app_preset ON test_case(application_preset_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_scene ON test_case(scene_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_os ON test_case(operating_system_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_sys_profile ON test_case(system_profile_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_display ON test_case(display_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_peripheral ON test_case(peripheral_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_stack ON test_case(tech_stack_key);",
            ),
        )
        changed = True

    if "hardware_tuning_profiles" in table_names(conn):
        conn.execute("DROP TABLE IF EXISTS hardware_tuning_profiles;")
        changed = True

    return changed


def upsert_hardware_snapshot(
    conn: sqlite3.Connection,
    snapshot: Mapping[str, Any],
) -> str:
    """Content-addressed idempotent insert into ``hardware_snapshots`` (``INSERT OR IGNORE``).

    Accepts the dictionary returned by ``capture.hw_snapshot.build_hardware_snapshot()``
    and returns its ``snapshot_hash``.
    """
    snap_hash = str(snapshot.get("snapshot_hash") or "").strip()
    if not snap_hash:
        raise ValueError("hardware snapshot requires a non-empty 'snapshot_hash'.")
    schema_ver = int(snapshot.get("schema_version") or 1)
    created_at = str(snapshot.get("created_at") or "").strip() or _identity_utc_now_iso()
    summary_raw = snapshot.get("summary_label")
    summary_label = str(summary_raw).strip() if summary_raw not in (None, "") else None

    config_json = snapshot.get("config_json")
    if not isinstance(config_json, str):
        config_obj = snapshot.get("config")
        if config_obj is None:
            raise ValueError("hardware snapshot requires 'config_json' or 'config'.")
        config_json = json.dumps(config_obj, sort_keys=True, separators=(",", ":"))

    raw_sources_json = snapshot.get("raw_sources_json")
    if not isinstance(raw_sources_json, str):
        raw_obj = snapshot.get("raw_sources")
        if raw_obj is None:
            raw_obj = {}
        raw_sources_json = json.dumps(raw_obj, sort_keys=True, separators=(",", ":"))

    conn.execute(
        """
        INSERT OR IGNORE INTO hardware_snapshots (
            snapshot_hash, schema_version, created_at, summary_label, config_json, raw_sources_json
        ) VALUES (?, ?, ?, ?, ?, ?);
        """,
        (snap_hash, schema_ver, created_at, summary_label, config_json, raw_sources_json),
    )
    return snap_hash


def _hydrate_hardware_snapshot_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    try:
        d["config"] = json.loads(d["config_json"]) if d.get("config_json") else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        d["config"] = {}
    try:
        d["raw_sources"] = json.loads(d["raw_sources_json"]) if d.get("raw_sources_json") else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        d["raw_sources"] = {}
    return d


def get_hardware_snapshot(
    conn: sqlite3.Connection,
    snapshot_hash: str | None,
) -> dict[str, Any] | None:
    """Fetch a single ``hardware_snapshots`` row (with decoded ``config`` and ``raw_sources``)."""
    clean = str(snapshot_hash or "").strip()
    if not clean or "hardware_snapshots" not in table_names(conn):
        return None
    row = conn.execute(
        """
        SELECT snapshot_hash, schema_version, created_at, summary_label, config_json, raw_sources_json
        FROM hardware_snapshots
        WHERE snapshot_hash = ?;
        """,
        (clean,),
    ).fetchone()
    return _hydrate_hardware_snapshot_row(row) if row is not None else None


def get_hardware_snapshots_bulk(
    conn: sqlite3.Connection,
    snapshot_hashes: Iterable[str],
) -> dict[str, dict[str, Any]]:
    """Batch-fetch ``hardware_snapshots`` rows keyed by ``snapshot_hash``."""
    clean_hashes = [str(h).strip() for h in snapshot_hashes if str(h or "").strip()]
    if not clean_hashes or "hardware_snapshots" not in table_names(conn):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for chunk in iter_id_chunks(clean_hashes, chunk_size=500):
        ph = ", ".join("?" for _ in chunk)
        for row in conn.execute(
            f"""
            SELECT snapshot_hash, schema_version, created_at, summary_label, config_json, raw_sources_json
            FROM hardware_snapshots
            WHERE snapshot_hash IN ({ph});
            """,
            chunk,
        ).fetchall():
            out[str(row["snapshot_hash"])] = _hydrate_hardware_snapshot_row(row)
    return out


def ensure_project_target_ci_column(conn: sqlite3.Connection) -> bool:
    """Idempotently add project CI precision columns (`target_ci_moe_ms`, `ci_target_mode`, `ci_target_pct`)."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
    if not cols:
        return False
    changed = False
    if "target_ci_moe_ms" not in cols:
        conn.execute("ALTER TABLE project ADD COLUMN target_ci_moe_ms REAL NOT NULL DEFAULT 2.0;")
        cols.add("target_ci_moe_ms")
        changed = True
    if "ci_target_mode" not in cols:
        conn.execute("ALTER TABLE project ADD COLUMN ci_target_mode TEXT NOT NULL DEFAULT 'relative';")
        cols.add("ci_target_mode")
        changed = True
    if "ci_target_pct" not in cols:
        conn.execute("ALTER TABLE project ADD COLUMN ci_target_pct REAL NOT NULL DEFAULT 2.5;")
        cols.add("ci_target_pct")
        changed = True

    cur = conn.execute(
        "UPDATE project SET target_ci_moe_ms = 2.0 WHERE target_ci_moe_ms IS NULL OR target_ci_moe_ms <= 0;"
    )
    if cur.rowcount and cur.rowcount > 0:
        changed = True
    cur_m = conn.execute(
        "UPDATE project SET ci_target_mode = 'relative' WHERE ci_target_mode IS NULL OR ci_target_mode NOT IN ('relative', 'absolute');"
    )
    if cur_m.rowcount and cur_m.rowcount > 0:
        changed = True
    cur_p = conn.execute(
        "UPDATE project SET ci_target_pct = 2.5 WHERE ci_target_pct IS NULL OR ci_target_pct <= 0;"
    )
    if cur_p.rowcount and cur_p.rowcount > 0:
        changed = True
    return changed


_CFX_V192_COLUMN_MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    ("sat_cfx_hw_telemetry", "avg_vram_used_mb", "REAL"),
    ("sat_cfx_frametime", "present_mode", "TEXT"),
    ("sat_cfx_frametime", "generated_frame_pct", "REAL"),
    ("sat_cfx_frametime", "avg_ms_cpu_busy", "REAL"),
    ("sat_cfx_frametime", "avg_ms_until_displayed", "REAL"),
    ("sat_cfx_frametime", "avg_ms_in_present_api", "REAL"),
    ("sat_cfx_frametime", "avg_ms_until_render_complete", "REAL"),
    ("sat_cfx_frametime", "avg_abs_animation_error_ms", "REAL"),
    ("sat_cfx_frametime", "p999_ms_between_presents", "REAL"),
    ("sat_cfx_frametime", "p999_ms_between_display_change", "REAL"),
    ("sat_pm_frametime", "p999_ms_between_presents", "REAL"),
    ("sat_pm_frametime", "p999_ms_between_display_change", "REAL"),
    ("sat_cfx_latency", "until_displayed_ms", "REAL"),
    ("sat_cfx_latency", "until_render_complete_ms", "REAL"),
)


def _refresh_curated_views(conn: sqlite3.Connection) -> None:
    """Drop and recreate the curated concept views from schema.sql inside the caller's transaction."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    marker = "-- 5. CURATED CONCEPT VIEWS"
    end_marker = "-- 6. SEED DATA"
    start_idx = schema_sql.find(marker)
    end_idx = schema_sql.find(end_marker)
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        raise RuntimeError(
            f"Unable to locate curated view markers ({marker!r} .. {end_marker!r}) in {SCHEMA_PATH.name}."
        )

    # Split into individual statements so we never invoke conn.executescript() (which implicitly COMMITs).
    statements: list[str] = []
    buf: list[str] = []
    for line in schema_sql[start_idx:end_idx].splitlines():
        buf.append(line)
        candidate = "\n".join(buf).strip()
        if candidate and sqlite3.complete_statement(candidate):
            statements.append(candidate)
            buf = []
    if not statements:
        raise RuntimeError(f"No curated view SQL statements parsed from {SCHEMA_PATH.name}.")

    for view_name in (
        "vw_run_hw_telemetry_coalesced",
        "vw_run_hw_telemetry",
        "vw_run_frame_time",
        "vw_run_latency_samples",
    ):
        conn.execute(f"DROP VIEW IF EXISTS {view_name};")
    for stmt in statements:
        conn.execute(stmt)


def ensure_capframex_v192_schema(conn: sqlite3.Connection) -> None:
    """Idempotently add CapFrameX 1.9.2 telemetry columns and refresh curated views if outdated."""
    changed = False
    cols_cache: dict[str, set[str]] = {}
    for table, col_name, col_type in _CFX_V192_COLUMN_MIGRATIONS:
        if table not in cols_cache:
            cols_cache[table] = set(table_columns(conn, table))
        if cols_cache[table] and col_name not in cols_cache[table]:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type};")
            cols_cache[table].add(col_name)
            changed = True

    ft_view_cols = set(table_columns(conn, "vw_run_frame_time"))
    if changed or (
        ft_view_cols
        and (
            "avg_ms_until_displayed" not in ft_view_cols
            or "avg_ms_cpu_busy" not in ft_view_cols
            or "p999_ms_between_display_change" not in ft_view_cols
        )
    ):
        _refresh_curated_views(conn)


def _create_pre_presets_backup(db_path: Path) -> Path | None:
    """Create a one-time self-contained SQLite backup alongside db_path before presets migration."""
    if not db_path.exists():
        return None
    backup_path = db_path.with_name(f"{db_path.name}.pre_presets.bak")
    if backup_path.exists():
        return backup_path
    return backup_sqlite_db(db_path, backup_path)


def _needs_application_presets_migration(conn: sqlite3.Connection) -> bool:
    """Return True if application_presets / test_case.application_preset_id are missing or legacy app rows remain."""
    tables = table_names(conn)
    if "application" not in tables or "test_case" not in tables:
        return False
    if "application_presets" not in tables:
        return True
    tc_cols = set(table_columns(conn, "test_case"))
    if "application_preset_id" not in tc_cols:
        return True

    app_cols = set(table_columns(conn, "application"))
    has_legacy_preset = "preset_name" in app_cols
    has_legacy_settings = "settings_json" in app_cols
    if not (has_legacy_preset or has_legacy_settings):
        # Modern v3.0+ schema without legacy application preset columns:
        # never trigger legacy preset deduplication (ensure_app_settings_model_schema handles child-safe merges).
        return False

    conds: list[str] = []
    if has_legacy_preset:
        conds.append("TRIM(COALESCE(preset_name, '')) != ''")
    if has_legacy_settings:
        conds.append("TRIM(COALESCE(settings_json, '')) != ''")
    row = conn.execute(f"SELECT 1 FROM application WHERE {' OR '.join(conds)} LIMIT 1;").fetchone()
    if row is not None:
        return True

    # Also catch remaining duplicate legacy (title, executable_name, version) rows
    dup_row = conn.execute(
        """
        SELECT 1
        FROM application
        GROUP BY LOWER(TRIM(COALESCE(title, ''))),
                 LOWER(TRIM(COALESCE(executable_name, ''))),
                 LOWER(TRIM(COALESCE(version, '')))
        HAVING COUNT(*) > 1
        LIMIT 1;
        """
    ).fetchone()
    return dup_row is not None


def migrate_application_presets(db_path: Path | None = None) -> dict[str, Any]:
    """
    Idempotently normalize legacy application(preset_name, settings_json) into application_presets
    and test_case.application_preset_id, deduplicating application rows by (title, executable_name, version).
    Creates a one-time `<db>.pre_presets.bak` backup before modifying an older DB.
    """
    resolved = _active_db_path(db_path)
    with get_connection(resolved) as probe_conn:
        needs = _needs_application_presets_migration(probe_conn)
    if not needs:
        return {
            "migrated": False,
            "backup_path": None,
            "presets_created": 0,
            "apps_deduplicated": 0,
            "cases_updated": 0,
        }

    backup_path = _create_pre_presets_backup(resolved)
    presets_created = 0
    apps_deduplicated = 0
    cases_updated = 0

    with get_connection(resolved) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS application_presets (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id INTEGER NOT NULL REFERENCES application(id) ON DELETE CASCADE,
                name           TEXT NOT NULL,
                settings_json  TEXT
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_application_presets_app ON application_presets(application_id);"
        )

        tc_cols = {r["name"] for r in conn.execute("PRAGMA table_info(test_case);")}
        if "application_preset_id" not in tc_cols:
            conn.execute(
                "ALTER TABLE test_case ADD COLUMN application_preset_id INTEGER REFERENCES application_presets(id) ON DELETE SET NULL;"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_test_case_app_preset ON test_case(application_preset_id);"
        )

        app_cols = {r["name"] for r in conn.execute("PRAGMA table_info(application);")}
        has_legacy_preset = "preset_name" in app_cols
        has_legacy_settings = "settings_json" in app_cols

        apps = [dict(r) for r in conn.execute("SELECT * FROM application ORDER BY id ASC;")]
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in apps:
            key = (
                str(row.get("title") or "").strip().lower(),
                str(row.get("executable_name") or "").strip().lower(),
                str(row.get("version") or "").strip().lower(),
            )
            groups[key].append(row)

        old_to_canonical: dict[int, int] = {}
        old_to_preset_id: dict[int, int] = {}

        for grp_rows in groups.values():
            canonical_id = int(grp_rows[0]["id"])
            existing_presets = {
                str(r["name"]).strip().lower(): int(r["id"])
                for r in conn.execute(
                    "SELECT id, name FROM application_presets WHERE application_id = ?;",
                    (canonical_id,),
                )
            }

            rows_with_preset: list[tuple[dict[str, Any], str, str | None]] = []
            base_name_counts: dict[str, int] = defaultdict(int)
            for row in grp_rows:
                old_id = int(row["id"])
                old_to_canonical[old_id] = canonical_id
                p_name = str(row.get("preset_name") or "").strip() if has_legacy_preset else ""
                s_json_raw = str(row.get("settings_json") or "").strip() if has_legacy_settings else ""
                s_json = s_json_raw or None
                if p_name or s_json:
                    base_name = p_name or "Default"
                    rows_with_preset.append((row, base_name, s_json))
                    base_name_counts[base_name.lower()] += 1

            used_names = set(existing_presets.keys())
            for row, base_name, s_json in rows_with_preset:
                old_id = int(row["id"])
                if base_name_counts[base_name.lower()] > 1 or base_name.lower() in used_names:
                    cand_name = f"{base_name} (#{old_id})"
                    suffix = 2
                    while cand_name.lower() in used_names:
                        cand_name = f"{base_name} (#{old_id}-{suffix})"
                        suffix += 1
                else:
                    cand_name = base_name
                used_names.add(cand_name.lower())
                cur = conn.execute(
                    "INSERT INTO application_presets (application_id, name, settings_json) VALUES (?, ?, ?);",
                    (canonical_id, cand_name, s_json),
                )
                old_to_preset_id[old_id] = int(cur.lastrowid)
                presets_created += 1

        # Re-point test_case rows to canonical application_id + newly created application_preset_id
        for old_id, canonical_id in old_to_canonical.items():
            preset_id = old_to_preset_id.get(old_id)
            if preset_id is not None:
                cur = conn.execute(
                    """
                    UPDATE test_case
                    SET application_id = ?,
                        application_preset_id = COALESCE(application_preset_id, ?)
                    WHERE application_id = ?;
                    """,
                    (canonical_id, preset_id, old_id),
                )
                cases_updated += max(0, int(cur.rowcount or 0))
            elif old_id != canonical_id:
                cur = conn.execute(
                    "UPDATE test_case SET application_id = ? WHERE application_id = ?;",
                    (canonical_id, old_id),
                )
                cases_updated += max(0, int(cur.rowcount or 0))

        # Clear legacy columns on application rows so re-running migration is a guaranteed no-op
        if has_legacy_preset or has_legacy_settings:
            set_bits: list[str] = []
            if has_legacy_preset:
                set_bits.append("preset_name = NULL")
            if has_legacy_settings:
                set_bits.append("settings_json = NULL")
            conn.execute(f"UPDATE application SET {', '.join(set_bits)};")

        # Delete now-unreferenced duplicate application rows
        for old_id, canonical_id in old_to_canonical.items():
            if old_id != canonical_id:
                cur = conn.execute(
                    """
                    DELETE FROM application
                    WHERE id = ?
                      AND NOT EXISTS (SELECT 1 FROM test_case WHERE application_id = application.id);
                    """,
                    (old_id,),
                )
                apps_deduplicated += max(0, int(cur.rowcount or 0))

    return {
        "migrated": True,
        "backup_path": str(backup_path) if backup_path else None,
        "presets_created": presets_created,
        "apps_deduplicated": apps_deduplicated,
        "cases_updated": cases_updated,
    }


_SYSTEM_PROFILE_GPU_REF_COLUMNS: tuple[tuple[str, str], ...] = (
    ("gpu_ref_clock_mhz", "REAL"),
    ("gpu_idle_power_w", "REAL"),
    ("gpu_tdp_w", "REAL"),
)


def ensure_system_profile_gpu_ref_columns(conn: sqlite3.Connection) -> bool:
    """Idempotently add optional GPU reference constants to system_profile."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(system_profile);")}
    if not cols:
        return False
    changed = False
    for col_name, col_type in _SYSTEM_PROFILE_GPU_REF_COLUMNS:
        if col_name not in cols:
            conn.execute(f"ALTER TABLE system_profile ADD COLUMN {col_name} {col_type};")
            cols.add(col_name)
            changed = True
    return changed


def ensure_gpu_clock_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently ensure GPU clock columns exist on PM/CFX telemetry tables and coalesced views."""
    changed = False
    pm_cols = {r["name"] for r in conn.execute("PRAGMA table_info(sat_pm_hw_telemetry);")}
    if pm_cols and "avg_gpu_clock_mhz" not in pm_cols:
        conn.execute("ALTER TABLE sat_pm_hw_telemetry ADD COLUMN avg_gpu_clock_mhz INTEGER;")
        changed = True
    cfx_cols = {r["name"] for r in conn.execute("PRAGMA table_info(sat_cfx_hw_telemetry);")}
    if cfx_cols and "avg_gpu_core_clock_mhz" not in cfx_cols:
        conn.execute("ALTER TABLE sat_cfx_hw_telemetry ADD COLUMN avg_gpu_core_clock_mhz INTEGER;")
        changed = True
    hw_view_cols = {r["name"] for r in conn.execute("PRAGMA table_info(vw_run_hw_telemetry_coalesced);")}
    if changed or (hw_view_cols and "avg_gpu_clock_mhz" not in hw_view_cols):
        _refresh_curated_views(conn)
    return changed


def ensure_performance_indexes(conn: sqlite3.Connection) -> None:
    """Idempotently ensure all foreign-key and latency-filter indexes exist on existing DBs."""
    index_stmts = (
        "CREATE INDEX IF NOT EXISTS idx_test_case_project ON test_case(project_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_app ON test_case(application_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_app_version ON test_case(application_version_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_app_preset ON test_case(application_preset_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_scene ON test_case(scene_id);",
        "CREATE INDEX IF NOT EXISTS idx_application_version_app ON application_version(application_id);",
        "CREATE INDEX IF NOT EXISTS idx_application_scene_app ON application_scene(application_id);",
        "CREATE INDEX IF NOT EXISTS idx_application_setting_def_app ON application_setting_def(application_id, sort_order);",
        "CREATE INDEX IF NOT EXISTS idx_lnk_app_supported_tech_app ON lnk_app_supported_tech(application_id);",
        "CREATE INDEX IF NOT EXISTS idx_lnk_app_supported_tech_tech ON lnk_app_supported_tech(technology_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_os ON test_case(operating_system_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_sys_profile ON test_case(system_profile_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_display ON test_case(display_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_peripheral ON test_case(peripheral_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_stack ON test_case(tech_stack_key);",
        "CREATE INDEX IF NOT EXISTS idx_test_run_case ON test_run(test_case_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_run_game_session ON test_run(game_session_key);",
        "CREATE INDEX IF NOT EXISTS idx_test_run_hw_snapshot ON test_run(hw_snapshot_hash);",
        "CREATE INDEX IF NOT EXISTS idx_project_run_queue_proj_block_pos ON project_run_queue(project_id, block_index, position);",
        "CREATE INDEX IF NOT EXISTS idx_project_run_queue_case ON project_run_queue(test_case_id);",
        "CREATE INDEX IF NOT EXISTS idx_project_run_queue_completed_run ON project_run_queue(completed_run_id);",
        "CREATE INDEX IF NOT EXISTS idx_lnk_run_capture_cap ON lnk_run_capture(capture_id);",
        "CREATE INDEX IF NOT EXISTS idx_sat_osltt_lat_cap ON sat_osltt_latency(capture_id, is_excluded);",
    )
    for stmt in index_stmts:
        conn.execute(stmt)
    for tbl in PROVENANCE_TABLES:
        cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({tbl});")}
        if "uid" in cols:
            conn.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{tbl}_uid ON {tbl}(uid);")
        if "author_id" in cols:
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{tbl}_author ON {tbl}(author_id);")
    conn.execute("PRAGMA optimize;")


_TEST_CASE_NEW_DDL = """
CREATE TABLE test_case__new (
    id                            INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                           TEXT,
    author_id                     TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id            TEXT,
    project_id                    INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    application_id                INTEGER NOT NULL REFERENCES application(id) ON DELETE RESTRICT,
    application_version_id        INTEGER REFERENCES application_version(id) ON DELETE SET NULL,
    application_preset_id         INTEGER REFERENCES application_presets(id) ON DELETE SET NULL,
    scene_id                      INTEGER REFERENCES application_scene(id) ON DELETE SET NULL,
    setting_overrides_json        TEXT NOT NULL DEFAULT '{}',
    operating_system_id           INTEGER REFERENCES operating_system(id) ON DELETE RESTRICT,
    system_profile_id             INTEGER REFERENCES system_profile(id) ON DELETE RESTRICT,
    gpu_driver_version            TEXT,
    display_id                    INTEGER REFERENCES display(id) ON DELETE RESTRICT,
    peripheral_id                 INTEGER REFERENCES peripheral(id) ON DELETE RESTRICT,
    tested_resolution_w           INTEGER CHECK (tested_resolution_w IS NULL OR tested_resolution_w > 0),
    tested_resolution_h           INTEGER CHECK (tested_resolution_h IS NULL OR tested_resolution_h > 0),
    tested_refresh_rate_hz        REAL CHECK (tested_refresh_rate_hz IS NULL OR tested_refresh_rate_hz > 0),
    tested_v_sync_condition       TEXT CHECK (
        tested_v_sync_condition IS NULL
        OR tested_v_sync_condition IN ('OFF', 'DOUBLE_BUFFER', 'TRIPLE_BUFFER', 'MAILBOX')
    ),
    tested_v_sync_provider        TEXT CHECK (
        tested_v_sync_provider IS NULL OR tested_v_sync_provider IN ('APP', 'DRIVER')
    ),
    tested_vrr_condition          INTEGER CHECK (tested_vrr_condition IS NULL OR tested_vrr_condition IN (0, 1)),
    tested_framerate_cap          INTEGER CHECK (tested_framerate_cap IS NULL OR tested_framerate_cap >= 0),
    tested_framerate_cap_provider TEXT CHECK (
        tested_framerate_cap_provider IS NULL OR tested_framerate_cap_provider IN ('APP', 'DRIVER', 'RTSS', 'SPECIALK')
    ),
    input_stimulus                TEXT CHECK (
        input_stimulus IS NULL OR input_stimulus IN ('CLICK', 'MOUSE_MOVE', 'HOLD_CLICK', 'KEY_PRESS', 'GAMEPAD', 'AUDIO')
    ),
    input_action                  TEXT,
    tech_stack_key                TEXT NOT NULL DEFAULT '',
    status                        TEXT NOT NULL DEFAULT 'PLANNED' CHECK (
        status IN ('PLANNED', 'IN-PROGRESS', 'COMPLETED', 'COMPLETED-PRIVATE')
    ),
    is_baseline                   INTEGER NOT NULL DEFAULT 0 CHECK (is_baseline IN (0, 1)),
    created_via                   TEXT DEFAULT NULL,
    updated_at                    TEXT
);
"""


def ensure_test_case_status_schema(db_path: Path | None = None) -> bool:
    """Idempotently widen test_case.status CHECK constraint to allow 'COMPLETED-PRIVATE'."""
    resolved = _active_db_path(db_path)
    with get_connection(resolved) as conn:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='test_case';"
        ).fetchone()
        if not row or not row["sql"]:
            return False
        if "COMPLETED-PRIVATE" in str(row["sql"]):
            return False

        _rebuild_table_preserve_data(
            conn,
            "test_case",
            "test_case__new",
            _TEST_CASE_NEW_DDL,
            post_indexes=(
                "CREATE INDEX IF NOT EXISTS idx_test_case_project ON test_case(project_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_app ON test_case(application_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_app_version ON test_case(application_version_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_app_preset ON test_case(application_preset_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_scene ON test_case(scene_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_os ON test_case(operating_system_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_sys_profile ON test_case(system_profile_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_display ON test_case(display_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_peripheral ON test_case(peripheral_id);",
                "CREATE INDEX IF NOT EXISTS idx_test_case_stack ON test_case(tech_stack_key);",
            ),
        )
    bump_db_mutation_version(resolved)
    return True


def ensure_quick_capture_case_schema(db_path: Path | None = None) -> bool:
    """Idempotently add nullable `test_case.created_via` and relax unobservable sync/display columns to nullable."""
    resolved = _active_db_path(db_path)
    mutated = False
    with get_connection(resolved) as conn:
        tables = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            )
        }
        if "test_case" not in tables:
            return False

        tc_info = {str(r["name"]): dict(r) for r in conn.execute("PRAGMA table_info(test_case);")}
        needs_nullable_rebuild = any(
            bool(tc_info.get(col, {}).get("notnull"))
            for col in (
                "display_id",
                "tested_refresh_rate_hz",
                "tested_v_sync_condition",
                "tested_vrr_condition",
            )
        )
        missing_created_via = "created_via" not in tc_info

        if needs_nullable_rebuild:
            _rebuild_table_preserve_data(
                conn,
                "test_case",
                "test_case__new",
                _TEST_CASE_NEW_DDL,
                post_indexes=(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_test_case_uid ON test_case(uid);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_author ON test_case(author_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_project ON test_case(project_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_app ON test_case(application_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_app_version ON test_case(application_version_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_app_preset ON test_case(application_preset_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_scene ON test_case(scene_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_os ON test_case(operating_system_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_sys_profile ON test_case(system_profile_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_display ON test_case(display_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_peripheral ON test_case(peripheral_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_stack ON test_case(tech_stack_key);",
                ),
            )
            mutated = True
        elif missing_created_via:
            conn.execute("ALTER TABLE test_case ADD COLUMN created_via TEXT DEFAULT NULL;")
            mutated = True
    if mutated:
        bump_db_mutation_version(resolved)
    return mutated


def ensure_framerate_cap_zero_schema(db_path: Path | None = None) -> bool:
    """Idempotently allow `tested_framerate_cap = 0` (explicit Uncapped) and migrate legacy manual NULLs once.

    - Relaxes `test_case.tested_framerate_cap` CHECK constraint from `> 0` to `>= 0`.
    - Guarded by `db_meta['fps_cap_zero_migration_v1'] = '1'` so legacy non-quick-capture rows with
      `tested_framerate_cap IS NULL` are converted to `0` (`Uncapped`) exactly once, while
      `created_via = 'quick_capture'` rows remain `NULL` (`Unspecified`) and subsequent user edits
      to `NULL` are never overwritten.
    """
    resolved = _active_db_path(db_path)
    mutated = False
    with get_connection(resolved) as conn:
        tables = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            )
        }
        if "test_case" not in tables:
            return False

        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='test_case';"
        ).fetchone()
        ddl_sql = str(row["sql"] or "") if row else ""
        if "tested_framerate_cap > 0" in ddl_sql and "tested_framerate_cap >= 0" not in ddl_sql:
            _rebuild_table_preserve_data(
                conn,
                "test_case",
                "test_case__new",
                _TEST_CASE_NEW_DDL,
                post_indexes=(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_test_case_uid ON test_case(uid);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_author ON test_case(author_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_project ON test_case(project_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_app ON test_case(application_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_app_version ON test_case(application_version_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_app_preset ON test_case(application_preset_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_scene ON test_case(scene_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_os ON test_case(operating_system_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_sys_profile ON test_case(system_profile_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_display ON test_case(display_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_peripheral ON test_case(peripheral_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_stack ON test_case(tech_stack_key);",
                ),
            )
            mutated = True

        conn.execute(
            "CREATE TABLE IF NOT EXISTS db_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        )
        marker = conn.execute(
            "SELECT value FROM db_meta WHERE key = 'fps_cap_zero_migration_v1';"
        ).fetchone()
        if marker is None:
            tc_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(test_case);")}
            if "created_via" in tc_cols:
                cur = conn.execute(
                    """
                    UPDATE test_case
                    SET tested_framerate_cap = 0,
                        tested_framerate_cap_provider = NULL
                    WHERE (created_via IS NULL OR created_via != 'quick_capture')
                      AND tested_framerate_cap IS NULL;
                    """
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE test_case
                    SET tested_framerate_cap = 0,
                        tested_framerate_cap_provider = NULL
                    WHERE tested_framerate_cap IS NULL;
                    """
                )
            conn.execute(
                "INSERT OR REPLACE INTO db_meta (key, value) VALUES ('fps_cap_zero_migration_v1', '1');"
            )
            if cur.rowcount and cur.rowcount > 0:
                mutated = True
    if mutated:
        bump_db_mutation_version(resolved)
    return mutated


def ensure_observability_columns_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently add nullable `graphics_api` / `display_friendly_name` and PresentMon sync/dropped pct columns."""
    changed = False
    tables = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
    }
    if "sat_run_environment" in tables:
        env_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sat_run_environment);")}
        if "display_friendly_name" not in env_cols:
            conn.execute("ALTER TABLE sat_run_environment ADD COLUMN display_friendly_name TEXT;")
            changed = True
        if "graphics_api" not in env_cols:
            conn.execute("ALTER TABLE sat_run_environment ADD COLUMN graphics_api TEXT;")
            changed = True
    if "sat_pm_frametime" in tables:
        ft_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sat_pm_frametime);")}
        if "allows_tearing_pct" not in ft_cols:
            conn.execute("ALTER TABLE sat_pm_frametime ADD COLUMN allows_tearing_pct REAL;")
            changed = True
        if "dropped_pct" not in ft_cols:
            conn.execute("ALTER TABLE sat_pm_frametime ADD COLUMN dropped_pct REAL;")
            changed = True
        if "p999_ms_between_presents" not in ft_cols:
            conn.execute("ALTER TABLE sat_pm_frametime ADD COLUMN p999_ms_between_presents REAL;")
            changed = True
        if "p999_ms_between_display_change" not in ft_cols:
            conn.execute("ALTER TABLE sat_pm_frametime ADD COLUMN p999_ms_between_display_change REAL;")
            changed = True
    if "sat_cfx_frametime" in tables:
        cfx_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sat_cfx_frametime);")}
        if "p999_ms_between_presents" not in cfx_cols:
            conn.execute("ALTER TABLE sat_cfx_frametime ADD COLUMN p999_ms_between_presents REAL;")
            changed = True
        if "p999_ms_between_display_change" not in cfx_cols:
            conn.execute("ALTER TABLE sat_cfx_frametime ADD COLUMN p999_ms_between_display_change REAL;")
            changed = True
    return changed


_OSLTT_WAVEFORM_LATENCY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("t10_ms", "REAL"),
    ("t50_ms", "REAL"),
    ("t90_ms", "REAL"),
    ("t_centroid_ms", "REAL"),
    ("rise_time_ms", "REAL"),
    ("interp_step_count", "INTEGER"),
    ("contrast_adc", "REAL"),
    ("waveform_flags", "TEXT"),
)


def ensure_osltt_waveform_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently create sat_osltt_waveform and add derived waveform columns to sat_osltt_latency."""
    changed = False
    tables = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
    }
    if "hub_capture" in tables and "sat_osltt_waveform" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sat_osltt_waveform (
                capture_id         INTEGER NOT NULL REFERENCES hub_capture(id) ON DELETE CASCADE,
                shot_index         INTEGER NOT NULL,
                sample_count       INTEGER NOT NULL,
                sample_interval_us REAL NOT NULL,
                baseline_adc       REAL,
                plateau_adc        REAL,
                adc_min            INTEGER,
                adc_max            INTEGER,
                encoding           TEXT NOT NULL DEFAULT 'delta_i16_zlib',
                adc_blob           BLOB NOT NULL,
                PRIMARY KEY (capture_id, shot_index)
            );
            """
        )
        changed = True

    lat_cols = {r["name"] for r in conn.execute("PRAGMA table_info(sat_osltt_latency);")}
    if lat_cols:
        for col_name, col_type in _OSLTT_WAVEFORM_LATENCY_COLUMNS:
            if col_name not in lat_cols:
                conn.execute(f"ALTER TABLE sat_osltt_latency ADD COLUMN {col_name} {col_type};")
                lat_cols.add(col_name)
                changed = True
    return changed


_PROJECT_PROTOCOL_COLUMNS: tuple[tuple[str, str], ...] = (
    ("require_restart_between_cases", "INTEGER NOT NULL DEFAULT 1"),
    ("block_queue_by_scene", "INTEGER NOT NULL DEFAULT 1"),
    ("target_game_exe", "TEXT"),
)

_TEST_RUN_SESSION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("game_exe", "TEXT"),
    ("game_pid", "INTEGER"),
    ("game_start_time_ms", "INTEGER"),
    ("game_session_key", "TEXT"),
    ("scaler_exe", "TEXT"),
    ("scaler_pid", "INTEGER"),
    ("scaler_start_time_ms", "INTEGER"),
    ("scaler_session_key", "TEXT"),
)


def ensure_protocol_and_session_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently add RCBD queue table, project protocol settings, and process session columns on test_run."""
    changed = False
    proj_cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
    if proj_cols:
        for col_name, col_def in _PROJECT_PROTOCOL_COLUMNS:
            if col_name not in proj_cols:
                conn.execute(f"ALTER TABLE project ADD COLUMN {col_name} {col_def};")
                proj_cols.add(col_name)
                changed = True
        if "queue_group_by_json" not in proj_cols:
            conn.execute("ALTER TABLE project ADD COLUMN queue_group_by_json TEXT;")
            conn.execute(
                "UPDATE project SET queue_group_by_json = "
                "CASE WHEN COALESCE(block_queue_by_scene, 1) = 1 THEN '[\"scene\"]' ELSE '[]' END;"
            )
            proj_cols.add("queue_group_by_json")
            changed = True
        if "queue_group_scope" not in proj_cols:
            conn.execute(
                "ALTER TABLE project ADD COLUMN queue_group_scope TEXT NOT NULL DEFAULT 'within_block';"
            )
            proj_cols.add("queue_group_scope")
            changed = True
        if "restart_warn_mode" not in proj_cols:
            conn.execute("ALTER TABLE project ADD COLUMN restart_warn_mode TEXT;")
            conn.execute(
                "UPDATE project SET restart_warn_mode = "
                "CASE WHEN COALESCE(require_restart_between_cases, 1) = 1 THEN 'every_case' ELSE 'off' END;"
            )
            proj_cols.add("restart_warn_mode")
            changed = True

    run_cols = {r["name"] for r in conn.execute("PRAGMA table_info(test_run);")}
    if run_cols:
        for col_name, col_def in _TEST_RUN_SESSION_COLUMNS:
            if col_name not in run_cols:
                conn.execute(f"ALTER TABLE test_run ADD COLUMN {col_name} {col_def};")
                run_cols.add(col_name)
                changed = True
        conn.execute("CREATE INDEX IF NOT EXISTS idx_test_run_game_session ON test_run(game_session_key);")

    tables = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
    }
    if "project" in tables and "test_case" in tables and "project_run_queue" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS project_run_queue (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id       INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
                block_index      INTEGER NOT NULL CHECK (block_index >= 1),
                position         INTEGER NOT NULL CHECK (position >= 0),
                test_case_id     INTEGER NOT NULL REFERENCES test_case(id) ON DELETE CASCADE,
                status           TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed', 'skipped')),
                completed_run_id INTEGER REFERENCES test_run(id) ON DELETE SET NULL,
                created_at       TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )
        changed = True
    if "project_run_queue" in tables or changed:
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_project_run_queue_proj_block_pos ON project_run_queue(project_id, block_index, position);"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_project_run_queue_case ON project_run_queue(test_case_id);")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_project_run_queue_completed_run ON project_run_queue(completed_run_id);"
        )
    return changed


def ensure_sc_telemetry_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently create Star Citizen telemetry satellites (sat_sc_telemetry_meta & sat_sc_telemetry_series)."""
    changed = False
    tables = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
    }
    if "hub_capture" not in tables:
        return False
    if "sat_sc_telemetry_meta" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sat_sc_telemetry_meta (
                capture_id               INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
                sdk_version              TEXT NOT NULL DEFAULT 'sc-5.0.4',
                debug_info_enabled       INTEGER NOT NULL DEFAULT 0 CHECK (debug_info_enabled IN (0, 1)),
                sample_count             INTEGER NOT NULL DEFAULT 0,
                shard_id                 TEXT,
                shard_name               TEXT,
                game_mode                TEXT,
                location_hierarchy       TEXT,
                jurisdiction             TEXT,
                armistice_zone           INTEGER,
                locomotion_state         TEXT,
                vehicle_name             TEXT,
                vehicle_class            TEXT,
                master_mode              TEXT,
                menu_open_pct            REAL,
                server_fps_avg           REAL,
                server_fps_min           REAL,
                server_fps_p05           REAL,
                server_min_frame_ms_avg  REAL,
                server_max_frame_ms_max  REAL,
                server_hitch_count_total INTEGER,
                ping_ms_avg              REAL,
                ping_ms_max              REAL,
                packet_loss_pct_avg      REAL,
                packet_loss_pct_max      REAL,
                bps_in_avg               REAL,
                bps_out_avg              REAL,
                sc_client_fps_avg        REAL,
                sc_frame_time_ms_avg     REAL,
                sc_main_thread_ms_avg    REAL,
                sc_render_thread_ms_avg  REAL,
                sc_gpu_ms_avg            REAL,
                vram_used_mb_avg         REAL,
                vram_budget_mb           REAL,
                raw_extra_json           TEXT
            );
            """
        )
        changed = True
    if "sat_sc_telemetry_series" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sat_sc_telemetry_series (
                capture_id  INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
                encoding    TEXT NOT NULL DEFAULT 'json_zlib',
                tick_count  INTEGER NOT NULL,
                series_blob BLOB NOT NULL
            );
            """
        )
        changed = True
    return changed


def ensure_hwinfo_series_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently create compressed HWiNFO64 REST telemetry satellite (`sat_hwinfo_series`)."""
    tables = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
    }
    if "hub_capture" not in tables or "sat_hwinfo_series" in tables:
        return False
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sat_hwinfo_series (
            capture_id     INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
            sample_count   INTEGER NOT NULL,
            format_version INTEGER NOT NULL DEFAULT 1,
            columns_json   TEXT NOT NULL,
            summary_json   TEXT NOT NULL,
            payload        BLOB NOT NULL
        );
        """
    )
    return True


def ensure_frametime_series_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently create compressed per-frame frametime series satellite (sat_frametime_series)."""
    tables = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
    }
    if "hub_capture" not in tables or "sat_frametime_series" in tables:
        return False
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sat_frametime_series (
            capture_id    INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
            frame_count   INTEGER NOT NULL,
            encoding      TEXT NOT NULL DEFAULT 'f32_zlib_v1',
            presents_blob BLOB,
            display_blob  BLOB
        );
        """
    )
    return True


_UPSCALING_SEED_ROWS: tuple[tuple[Any, ...], ...] = (
    ("DLSS-SR",    "NVIDIA",     "IN_GAME", "AI_INTERP", "reconstruction", 0, 0, 1, 0),
    ("DLSS-RR",    "NVIDIA",     "IN_GAME", "AI_INTERP", "reconstruction", 0, 0, 1, 1),
    ("AMD FSR",    "AMD",        "IN_GAME", "AI_INTERP", "reconstruction", 0, 0, 1, 0),
    ("Intel XeSS", "Intel",      "IN_GAME", "AI_INTERP", "reconstruction", 0, 0, 1, 0),
    ("Unreal TSR", "Epic Games", "IN_GAME", "OTHER",     "reconstruction", 0, 0, 1, 0),
    ("Native",     "Generic",    "IN_GAME", "OTHER",     "reconstruction", 0, 0, 1, 0),
)

_TECH_NAME_CONSOLIDATIONS: tuple[tuple[str, str], ...] = (
    ("DLSS Super Resolution", "DLSS-SR"),
    ("DLSS Ray Reconstruction", "DLSS-RR"),
)

_RECON_CONFIG_COLUMNS: tuple[tuple[str, str], ...] = (
    ("scaling_mode", "TEXT"),
    ("render_scale_pct", "REAL"),
    ("model_preset", "TEXT"),
    ("model_variant", "TEXT"),
    ("instruction", "TEXT"),
)

_ARCH_TOKENS_LOWER: frozenset[str] = frozenset({"transformer", "cnn", "trn", "trnv2", "trn v2", "transformer v2"})


def ensure_pipeline_upscaling_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently normalize pipeline_technology `stage_category` and decoupled `pipeline_tech_config` columns + backfill."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(pipeline_technology);")}
    if not cols:
        return False
    changed = False
    if "upscales_frames" not in cols:
        conn.execute("ALTER TABLE pipeline_technology ADD COLUMN upscales_frames INTEGER NOT NULL DEFAULT 0;")
        changed = True
    if "denoises_frames" not in cols:
        conn.execute("ALTER TABLE pipeline_technology ADD COLUMN denoises_frames INTEGER NOT NULL DEFAULT 0;")
        changed = True
    if "stage_category" not in cols:
        conn.execute("ALTER TABLE pipeline_technology ADD COLUMN stage_category TEXT NOT NULL DEFAULT 'other';")
        changed = True

    # Consolidate legacy verbose DLSS reconstruction names into DLSS-SR / DLSS-RR without losing configs
    for old_name, new_name in _TECH_NAME_CONSOLIDATIONS:
        old_row = conn.execute(
            "SELECT id FROM pipeline_technology WHERE name = ?;", (old_name,)
        ).fetchone()
        if not old_row:
            continue
        old_id = int(old_row["id"])
        new_row = conn.execute(
            "SELECT id FROM pipeline_technology WHERE name = ?;", (new_name,)
        ).fetchone()
        if new_row:
            new_id = int(new_row["id"])
            conn.execute(
                "UPDATE pipeline_tech_config SET technology_id = ? WHERE technology_id = ?;",
                (new_id, old_id),
            )
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lnk_app_supported_tech';"
            ).fetchone():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO lnk_app_supported_tech (application_id, technology_id)
                    SELECT application_id, ? FROM lnk_app_supported_tech WHERE technology_id = ?;
                    """,
                    (new_id, old_id),
                )
                conn.execute("DELETE FROM lnk_app_supported_tech WHERE technology_id = ?;", (old_id,))
            conn.execute("DELETE FROM pipeline_technology WHERE id = ?;", (old_id,))
        else:
            conn.execute(
                "UPDATE pipeline_technology SET name = ? WHERE id = ?;",
                (new_name, old_id),
            )
        changed = True

    for row in _UPSCALING_SEED_ROWS:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO pipeline_technology (
                name, vendor, integration_layer, mechanism, stage_category,
                reduces_latency, generates_frames, upscales_frames, denoises_frames
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            row,
        )
        if cur.rowcount and cur.rowcount > 0:
            changed = True

    # Idempotently migrate any legacy upscaling/denoiser/other stage_category values cleanly
    cur_r = conn.execute(
        """
        UPDATE pipeline_technology
        SET stage_category = 'reconstruction', upscales_frames = 1
        WHERE (upscales_frames = 1 OR denoises_frames = 1 OR LOWER(stage_category) IN ('upscaling', 'denoiser'))
          AND (stage_category != 'reconstruction' OR upscales_frames != 1);
        """
    )
    if cur_r.rowcount and cur_r.rowcount > 0:
        changed = True
    cur_l = conn.execute(
        """
        UPDATE pipeline_technology
        SET stage_category = 'latency'
        WHERE reduces_latency = 1 AND stage_category = 'other';
        """
    )
    if cur_l.rowcount and cur_l.rowcount > 0:
        changed = True
    cur_f = conn.execute(
        """
        UPDATE pipeline_technology
        SET stage_category = 'frame_gen'
        WHERE generates_frames = 1 AND reduces_latency = 0 AND stage_category = 'other';
        """
    )
    if cur_f.rowcount and cur_f.rowcount > 0:
        changed = True

    # Ensure decoupled columns on pipeline_tech_config
    cfg_cols = {r["name"] for r in conn.execute("PRAGMA table_info(pipeline_tech_config);")}
    if cfg_cols:
        for col_name, col_type in _RECON_CONFIG_COLUMNS:
            if col_name not in cfg_cols:
                conn.execute(f"ALTER TABLE pipeline_tech_config ADD COLUMN {col_name} {col_type};")
                cfg_cols.add(col_name)
                changed = True

        # Non-destructive backfill of legacy reconstruction and frame_gen configs
        rows = conn.execute(
            """
            SELECT cfg.id, cfg.quality_preset, cfg.scaling_mode, cfg.render_scale_pct,
                   cfg.model_preset, cfg.model_variant, cfg.instruction, cfg.extra_params,
                   t.name AS tech_name, t.stage_category, t.upscales_frames, t.denoises_frames, t.generates_frames
            FROM pipeline_tech_config cfg
            JOIN pipeline_technology t ON t.id = cfg.technology_id;
            """
        ).fetchall()

        for r in rows:
            cid = int(r["id"])
            is_recon = (
                str(r["stage_category"] or "").lower() == "reconstruction"
                or bool(r["upscales_frames"])
                or bool(r["denoises_frames"])
            )
            qp = str(r["quality_preset"] or "").strip() or None
            sm = str(r["scaling_mode"] or "").strip() or None
            rs = r["render_scale_pct"]
            mp = str(r["model_preset"] or "").strip() or None
            mv = str(r["model_variant"] or "").strip() or None
            instr = str(r["instruction"] or "").strip() or None
            extra = parse_json_dict(r["extra_params"])
            extra_dirty = False

            new_qp, new_sm, new_rs, new_mp, new_mv, new_instr = qp, sm, rs, mp, mv, instr

            if is_recon:
                # 1. Legacy quality_preset holding a scaling tier -> scaling_mode + default render_scale_pct
                if not new_sm and qp and is_scaling_mode_token(qp):
                    new_sm = qp
                    new_qp = None
                # 2. Migrate any prior INT8/FP8 stored in model_variant -> instruction, and TRN/TRNv2 -> Transformer
                if new_mv:
                    if is_instruction_token(new_mv):
                        if not new_instr:
                            new_instr = new_mv.upper()
                        new_mv = None
                    else:
                        new_mv = normalize_legacy_model_variant(new_mv)
                # 3. Extract duplicated extra_params keys into first-class columns
                if "scaling_mode" in extra:
                    if not new_sm and str(extra["scaling_mode"] or "").strip():
                        new_sm = str(extra["scaling_mode"]).strip()
                    extra.pop("scaling_mode", None)
                    extra_dirty = True
                if "render_scale_pct" in extra:
                    if new_rs is None and extra["render_scale_pct"] not in (None, ""):
                        try:
                            new_rs = float(extra["render_scale_pct"])
                        except (TypeError, ValueError):
                            pass
                    extra.pop("render_scale_pct", None)
                    extra_dirty = True
                if "instruction" in extra:
                    raw_ins = str(extra["instruction"] or "").strip()
                    if raw_ins and not new_instr:
                        new_instr = raw_ins
                    extra.pop("instruction", None)
                    extra_dirty = True
                for arch_key in ("model_architecture", "model_variant"):
                    if arch_key in extra:
                        raw_arch = str(extra[arch_key] or "").strip()
                        if raw_arch:
                            if is_instruction_token(raw_arch):
                                if not new_instr:
                                    new_instr = raw_arch.upper()
                            elif not new_mv:
                                new_mv = normalize_legacy_model_variant(raw_arch)
                        extra.pop(arch_key, None)
                        extra_dirty = True
                if "model_preset" in extra:
                    raw_ep_mp = str(extra["model_preset"] or "").strip()
                    if raw_ep_mp:
                        if is_instruction_token(raw_ep_mp):
                            if not new_instr:
                                new_instr = raw_ep_mp.upper()
                        elif raw_ep_mp.lower() in _ARCH_TOKENS_LOWER:
                            if not new_mv:
                                new_mv = normalize_legacy_model_variant(raw_ep_mp)
                        elif not new_mp:
                            new_mp = format_model_preset(raw_ep_mp)
                    extra.pop("model_preset", None)
                    extra_dirty = True

                # Normalize legacy combined "DLAA / Native" label into generic "Native"
                if new_sm and new_sm.lower() == "dlaa / native":
                    new_sm = "Native"

                # Populate default render_scale_pct if scaling_mode is known and render_scale_pct is blank
                if new_sm and new_rs is None:
                    def_pct = default_render_scale_for_mode(new_sm)
                    if def_pct is not None:
                        new_rs = def_pct
            elif bool(r["generates_frames"]):
                # Frame Gen backfill: DLSS-FG / DLSS-MFG preset letter/label -> model_preset (keep LSFG Performance intact)
                t_up = str(r["tech_name"] or "").upper()
                if not new_mp and qp:
                    is_letter_preset = (
                        (len(qp) == 1 and qp.isalpha())
                        or qp.lower().startswith("preset ")
                        or "DLSS" in t_up
                    )
                    if is_letter_preset and qp.lower() != "performance":
                        new_mp = format_model_preset(qp)

            new_extra_json = (
                json.dumps(extra, sort_keys=True, separators=(",", ":")) if extra else None
            )
            if (
                new_qp != qp
                or new_sm != sm
                or new_rs != rs
                or new_mp != mp
                or new_mv != mv
                or new_instr != instr
                or extra_dirty
            ):
                conn.execute(
                    """
                    UPDATE pipeline_tech_config
                    SET quality_preset = ?,
                        scaling_mode = ?,
                        render_scale_pct = ?,
                        model_preset = ?,
                        model_variant = ?,
                        instruction = ?,
                        extra_params = ?
                    WHERE id = ?;
                    """,
                    (new_qp, new_sm, new_rs, new_mp, new_mv, new_instr, new_extra_json, cid),
                )
                changed = True

    return changed


def ensure_app_settings_model_schema(db_path: Path | None = None) -> dict[str, int]:
    """Idempotently normalize application_version, application_setting_def, and test_case overrides.

    - Creates `application_version` and `application_setting_def` tables.
    - Adds `application_version_id` and `setting_overrides_json` to `test_case`.
    - Deduplicates `application` rows sharing `(lower(trim(title)), lower(trim(executable_name)))`
      into one `application` row + distinct `application_version` rows, repointing presets,
      setting defs, and test cases inside a single transaction without deleting any user presets.
    - Auto-harvests existing `application_presets.settings_json` keys into `application_setting_def`.
    """
    resolved = _active_db_path(db_path)
    summary = {
        "versions_created": 0,
        "apps_deduplicated": 0,
        "cases_version_linked": 0,
        "setting_defs_harvested": 0,
    }
    mutated = False
    with get_connection(resolved) as conn:
        tables = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            )
        }
        if "application" not in tables or "test_case" not in tables:
            return summary

        app_cols = {r["name"] for r in conn.execute("PRAGMA table_info(application);")}
        if "tech_compat_configured" not in app_cols:
            conn.execute(
                "ALTER TABLE application ADD COLUMN tech_compat_configured INTEGER NOT NULL DEFAULT 0;"
            )
            mutated = True

        if "lnk_app_supported_tech" not in tables and "pipeline_technology" in tables:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lnk_app_supported_tech (
                    application_id INTEGER NOT NULL REFERENCES application(id) ON DELETE CASCADE,
                    technology_id  INTEGER NOT NULL REFERENCES pipeline_technology(id) ON DELETE CASCADE,
                    PRIMARY KEY (application_id, technology_id)
                );
                """
            )
            mutated = True

        if "application_version" not in tables:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS application_version (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    application_id  INTEGER NOT NULL REFERENCES application(id) ON DELETE CASCADE,
                    version_label   TEXT NOT NULL,
                    release_notes   TEXT,
                    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
                    UNIQUE(application_id, version_label)
                );
                """
            )
            mutated = True

        if "application_setting_def" not in tables:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS application_setting_def (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    application_id      INTEGER NOT NULL REFERENCES application(id) ON DELETE CASCADE,
                    setting_key         TEXT NOT NULL,
                    display_label       TEXT NOT NULL,
                    value_type          TEXT NOT NULL DEFAULT 'choice' CHECK (value_type IN ('choice', 'boolean', 'number', 'text')),
                    allowed_values_json TEXT NOT NULL DEFAULT '[]',
                    sort_order          INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(application_id, setting_key)
                );
                """
            )
            mutated = True

        tc_cols = {r["name"] for r in conn.execute("PRAGMA table_info(test_case);")}
        if "application_version_id" not in tc_cols:
            conn.execute(
                "ALTER TABLE test_case ADD COLUMN application_version_id INTEGER REFERENCES application_version(id) ON DELETE SET NULL;"
            )
            mutated = True
        if "setting_overrides_json" not in tc_cols:
            conn.execute("ALTER TABLE test_case ADD COLUMN setting_overrides_json TEXT NOT NULL DEFAULT '{}';")
            mutated = True

        # --- Step 1: Extract application.version -> application_version & deduplicate applications ---
        app_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, title, executable_name, version FROM application ORDER BY id ASC;"
            ).fetchall()
        ]
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in app_rows:
            g_key = (
                str(row.get("title") or "").strip().lower(),
                str(row.get("executable_name") or "").strip().lower(),
            )
            groups[g_key].append(row)

        def _get_or_create_version(app_id: int, v_label: str, release_notes: str | None = None) -> int:
            nonlocal mutated
            existing = conn.execute(
                "SELECT id, release_notes FROM application_version WHERE application_id = ? AND version_label = ?;",
                (app_id, v_label),
            ).fetchone()
            if existing:
                if release_notes and not str(existing["release_notes"] or "").strip():
                    conn.execute(
                        "UPDATE application_version SET release_notes = ? WHERE id = ?;",
                        (release_notes, int(existing["id"])),
                    )
                    mutated = True
                return int(existing["id"])
            cur = conn.execute(
                "INSERT INTO application_version (application_id, version_label, release_notes) VALUES (?, ?, ?);",
                (app_id, v_label, release_notes),
            )
            summary["versions_created"] += 1
            mutated = True
            return int(cur.lastrowid)

        preset_cols = set(table_columns(conn, "application_presets"))
        has_preset_slug = "slug" in preset_cols
        scene_cols = set(table_columns(conn, "application_scene")) if "application_scene" in tables else set()
        has_scene_slug = "slug" in scene_cols

        for grp in groups.values():
            canon_id = int(grp[0]["id"])
            # Track existing preset names & slugs on canon_id to avoid collisions without deleting presets
            canon_preset_rows = conn.execute(
                f"SELECT name{', slug' if has_preset_slug else ''} FROM application_presets WHERE application_id = ?;",
                (canon_id,),
            ).fetchall()
            existing_preset_names = {
                str(r["name"] or "").strip().lower() for r in canon_preset_rows
            }
            existing_preset_slugs = (
                {str(r["slug"]).strip() for r in canon_preset_rows if str(r["slug"] or "").strip()}
                if has_preset_slug
                else set()
            )
            existing_scene_slugs = (
                {
                    str(r["slug"]).strip()
                    for r in conn.execute(
                        "SELECT slug FROM application_scene WHERE application_id = ? AND slug IS NOT NULL;",
                        (canon_id,),
                    ).fetchall()
                    if str(r["slug"] or "").strip()
                }
                if has_scene_slug
                else set()
            )

            for row in grp:
                rid = int(row["id"])
                v_label = str(row.get("version") or "").strip()

                if v_label:
                    ver_id = _get_or_create_version(canon_id, v_label)
                    cur_tc = conn.execute(
                        """
                        UPDATE test_case
                        SET application_version_id = ?
                        WHERE application_id = ? AND application_version_id IS NULL;
                        """,
                        (ver_id, rid),
                    )
                    if cur_tc.rowcount and cur_tc.rowcount > 0:
                        summary["cases_version_linked"] += int(cur_tc.rowcount)
                        mutated = True
                    # Clear legacy application.version on canonical row so subsequent migrations stay strictly no-op
                    if rid == canon_id:
                        conn.execute("UPDATE application SET version = NULL WHERE id = ?;", (canon_id,))
                        mutated = True

                if rid == canon_id:
                    continue

                # Repoint any existing application_version rows on dup app -> canon_id
                dup_vers = conn.execute(
                    "SELECT id, version_label, release_notes FROM application_version WHERE application_id = ? ORDER BY id ASC;",
                    (rid,),
                ).fetchall()
                for dv in dup_vers:
                    dv_id = int(dv["id"])
                    dv_lbl = str(dv["version_label"]).strip()
                    target_vid = _get_or_create_version(canon_id, dv_lbl, dv["release_notes"])
                    conn.execute(
                        "UPDATE test_case SET application_version_id = ? WHERE application_version_id = ?;",
                        (target_vid, dv_id),
                    )
                    conn.execute("DELETE FROM application_version WHERE id = ?;", (dv_id,))

                # Repoint application_presets without deleting any user presets or violating UNIQUE(application_id, slug)
                dup_presets = conn.execute(
                    f"SELECT id, name{', slug' if has_preset_slug else ''} FROM application_presets WHERE application_id = ? ORDER BY id ASC;",
                    (rid,),
                ).fetchall()
                for dp in dup_presets:
                    dp_id = int(dp["id"])
                    dp_name = str(dp["name"] or "").strip()
                    new_name = dp_name
                    if new_name.lower() in existing_preset_names:
                        suffix = f" ({v_label})" if v_label else f" (#{dp_id})"
                        candidate = f"{dp_name}{suffix}"
                        if candidate.lower() in existing_preset_names:
                            candidate = f"{dp_name} (#{dp_id})"
                        new_name = candidate
                    existing_preset_names.add(new_name.lower())
                    if has_preset_slug:
                        cur_slug = str(dp["slug"] or "").strip()
                        base_slug = cur_slug or slugify_catalog_key(new_name, fallback="preset")
                        new_slug = deduplicate_catalog_slug(base_slug, existing_preset_slugs)
                        conn.execute(
                            "UPDATE application_presets SET application_id = ?, name = ?, slug = ? WHERE id = ?;",
                            (canon_id, new_name, new_slug, dp_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE application_presets SET application_id = ?, name = ? WHERE id = ?;",
                            (canon_id, new_name, dp_id),
                        )

                # Repoint / merge application_scene rows if any exist on dup app
                if "application_scene" in tables:
                    dup_scenes = conn.execute(
                        f"SELECT id, name{', slug' if has_scene_slug else ''}, load_profile, route_notes "
                        "FROM application_scene WHERE application_id = ? ORDER BY id ASC;",
                        (rid,),
                    ).fetchall()
                    for dsc in dup_scenes:
                        dsc_id = int(dsc["id"])
                        dsc_name = str(dsc["name"] or "").strip()
                        dsc_slug = str(dsc["slug"] or "").strip() if has_scene_slug else ""
                        ex_sc = None
                        if dsc_slug:
                            ex_sc = conn.execute(
                                "SELECT id FROM application_scene WHERE application_id = ? AND slug = ?;",
                                (canon_id, dsc_slug),
                            ).fetchone()
                        if ex_sc is None:
                            ex_sc = conn.execute(
                                "SELECT id FROM application_scene WHERE application_id = ? AND LOWER(TRIM(name)) = LOWER(TRIM(?));",
                                (canon_id, dsc_name),
                            ).fetchone()
                        if ex_sc:
                            if "scene_id" in tc_cols:
                                conn.execute(
                                    "UPDATE test_case SET scene_id = ? WHERE scene_id = ?;",
                                    (int(ex_sc["id"]), dsc_id),
                                )
                            conn.execute("DELETE FROM application_scene WHERE id = ?;", (dsc_id,))
                        elif has_scene_slug:
                            base_sc_slug = dsc_slug or slugify_catalog_key(dsc_name, fallback="scene")
                            new_sc_slug = deduplicate_catalog_slug(base_sc_slug, existing_scene_slugs)
                            conn.execute(
                                "UPDATE application_scene SET application_id = ?, slug = ? WHERE id = ?;",
                                (canon_id, new_sc_slug, dsc_id),
                            )
                        else:
                            conn.execute(
                                "UPDATE application_scene SET application_id = ? WHERE id = ?;",
                                (canon_id, dsc_id),
                            )

                # Repoint / merge application_setting_def rows if any exist on dup app
                dup_defs = conn.execute(
                    "SELECT * FROM application_setting_def WHERE application_id = ? ORDER BY sort_order ASC, id ASC;",
                    (rid,),
                ).fetchall()
                for dd in dup_defs:
                    ex_def = conn.execute(
                        "SELECT id, allowed_values_json FROM application_setting_def WHERE application_id = ? AND setting_key = ?;",
                        (canon_id, dd["setting_key"]),
                    ).fetchone()
                    if ex_def:
                        merged_vals = parse_allowed_values(ex_def["allowed_values_json"])
                        for v in parse_allowed_values(dd["allowed_values_json"]):
                            if v not in merged_vals:
                                merged_vals.append(v)
                        conn.execute(
                            "UPDATE application_setting_def SET allowed_values_json = ? WHERE id = ?;",
                            (json.dumps(merged_vals), int(ex_def["id"])),
                        )
                        conn.execute("DELETE FROM application_setting_def WHERE id = ?;", (int(dd["id"]),))
                    else:
                        conn.execute(
                            "UPDATE application_setting_def SET application_id = ? WHERE id = ?;",
                            (canon_id, int(dd["id"])),
                        )

                # Merge any lnk_app_supported_tech rows onto canon_id before deleting dup app
                if "lnk_app_supported_tech" in tables or conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lnk_app_supported_tech';"
                ).fetchone():
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO lnk_app_supported_tech (application_id, technology_id)
                        SELECT ?, technology_id FROM lnk_app_supported_tech WHERE application_id = ?;
                        """,
                        (canon_id, rid),
                    )

                # Repoint all test cases to canonical application_id
                conn.execute(
                    "UPDATE test_case SET application_id = ? WHERE application_id = ?;",
                    (canon_id, rid),
                )
                conn.execute("DELETE FROM application WHERE id = ?;", (rid,))
                summary["apps_deduplicated"] += 1
                mutated = True

        # --- Step 2: Auto-harvest existing application_presets.settings_json -> application_setting_def ---
        if "application_presets" in tables:
            preset_rows = conn.execute(
                "SELECT application_id, settings_json FROM application_presets WHERE settings_json IS NOT NULL ORDER BY application_id ASC, id ASC;"
            ).fetchall()
            vals_by_app_key: dict[int, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
            for pr in preset_rows:
                parsed = parse_json_dict(pr["settings_json"])
                if not parsed:
                    continue
                aid = int(pr["application_id"])
                for raw_k, raw_v in parsed.items():
                    k_clean = str(raw_k).strip()
                    if not k_clean:
                        continue
                    vals_by_app_key[aid][k_clean].append(raw_v)

            for aid, key_map in vals_by_app_key.items():
                existing_keys = {
                    str(r["setting_key"])
                    for r in conn.execute(
                        "SELECT setting_key FROM application_setting_def WHERE application_id = ?;",
                        (aid,),
                    ).fetchall()
                }
                max_order_row = conn.execute(
                    "SELECT COALESCE(MAX(sort_order), -1) AS m FROM application_setting_def WHERE application_id = ?;",
                    (aid,),
                ).fetchone()
                next_order = int(max_order_row["m"]) + 1 if max_order_row else 0

                for skey, observed_vals in key_map.items():
                    inferred = infer_setting_def_from_values(skey, observed_vals)
                    norm_key = str(inferred["setting_key"])
                    if norm_key in existing_keys:
                        continue
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO application_setting_def (
                            application_id, setting_key, display_label, value_type, allowed_values_json, sort_order
                        ) VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        (
                            aid,
                            norm_key,
                            inferred["display_label"],
                            inferred["value_type"],
                            json.dumps(inferred["allowed_values"]),
                            next_order,
                        ),
                    )
                    existing_keys.add(norm_key)
                    next_order += 1
                    summary["setting_defs_harvested"] += 1
                    mutated = True

        fk_issues = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_issues:
            raise RuntimeError(f"Foreign key check failed during app settings model migration: {fk_issues[:3]}")

    if mutated:
        bump_db_mutation_version(resolved)
    return summary


_PIPELINE_TECH_CONFIG_NEW_DDL = """
CREATE TABLE pipeline_tech_config__new (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    slug             TEXT,
    technology_id    INTEGER NOT NULL REFERENCES pipeline_technology(id) ON DELETE RESTRICT,
    app_version      TEXT,
    model_version    TEXT,
    quality_preset   TEXT,
    scaling_mode     TEXT,
    render_scale_pct REAL CHECK (render_scale_pct IS NULL OR (render_scale_pct > 0 AND render_scale_pct <= 200)),
    model_preset     TEXT,
    model_variant    TEXT,
    instruction      TEXT,
    mode             TEXT NOT NULL DEFAULT 'ON' CHECK (
        mode IN ('ON', 'OFF', 'BOOST', 'FIXED', 'ADAPTIVE', 'DYNAMIC', 'WARP_ONLY', 'WARP_EXTRA_FRAMES', 'CUSTOM')
    ),
    multiplier       REAL CHECK (multiplier IS NULL OR multiplier > 0),
    target_fps       INTEGER CHECK (target_fps IS NULL OR target_fps > 0),
    extra_params     TEXT,
    origin           TEXT NOT NULL DEFAULT 'local' CHECK (origin IN ('catalog', 'local'))
);
"""


def ensure_pipeline_tech_config_mode_schema(db_path: Path | None = None) -> bool:
    """Idempotently widen pipeline_tech_config.mode CHECK constraint to allow 'OFF' on legacy DBs."""
    resolved = _active_db_path(db_path)
    with get_connection(resolved) as conn:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='pipeline_tech_config';"
        ).fetchone()
        if not row or not row["sql"]:
            return False
        if "'OFF'" in str(row["sql"]):
            return False

        _rebuild_table_preserve_data(
            conn,
            "pipeline_tech_config",
            "pipeline_tech_config__new",
            _PIPELINE_TECH_CONFIG_NEW_DDL,
            post_indexes=(
                "CREATE INDEX IF NOT EXISTS idx_pipeline_tech_config_tech ON pipeline_tech_config(technology_id);",
            ),
        )
    bump_db_mutation_version(resolved)
    return True


_SYSTEM_PROFILE_NEW_DDL = """
CREATE TABLE system_profile__new (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    uid                TEXT,
    author_id          TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL,
    origin_instance_id TEXT,
    cpu                TEXT NOT NULL,
    gpu                TEXT NOT NULL,
    ram                TEXT,
    tuning_notes       TEXT,
    gpu_driver         TEXT,
    gpu_ref_clock_mhz  REAL CHECK (gpu_ref_clock_mhz IS NULL OR gpu_ref_clock_mhz > 0),
    gpu_idle_power_w   REAL CHECK (gpu_idle_power_w IS NULL OR gpu_idle_power_w >= 0),
    gpu_tdp_w          REAL CHECK (gpu_tdp_w IS NULL OR gpu_tdp_w > 0)
);
"""


def _rebuild_table_preserve_data(
    conn: sqlite3.Connection,
    table_name: str,
    new_table_name: str,
    new_ddl: str,
    post_indexes: tuple[str, ...] = (),
) -> None:
    """Safely rebuild a SQLite table to relax/update constraints while preserving all existing columns & FK integrity."""
    existing_cols = [str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table_name});")]
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF;")
    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(f"DROP TABLE IF EXISTS {new_table_name};")
        conn.execute(new_ddl)
        target_cols = [str(r["name"]) for r in conn.execute(f"PRAGMA table_info({new_table_name});")]
        copy_cols = [c for c in target_cols if c in existing_cols]
        col_list = ", ".join(copy_cols)
        conn.execute(f"INSERT INTO {new_table_name} ({col_list}) SELECT {col_list} FROM {table_name};")
        conn.execute(f"DROP TABLE {table_name};")
        conn.execute(f"ALTER TABLE {new_table_name} RENAME TO {table_name};")
        for idx_stmt in post_indexes:
            conn.execute(idx_stmt)
        fk_issues = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_issues:
            raise RuntimeError(f"Foreign key check failed during {table_name} migration: {fk_issues[:3]}")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON;")


def ensure_system_profile_and_case_env_schema(db_path: Path | None = None) -> dict[str, int]:
    """Idempotently decouple gpu_driver_version from system_profile and relax test_case.input_stimulus to nullable.

    - Rebuilds `system_profile` if legacy `gpu_driver` is NOT NULL and ensures `ram` + `tuning_notes` columns exist.
    - Rebuilds `test_case` if `input_stimulus` is NOT NULL and ensures `gpu_driver_version` column exists.
    - Preserves any driver version on existing `system_profile` rows (either in `gpu_driver` or as a trailing
      parenthetical numeric driver suffix like ` (621.47)` on `gpu`/`cpu`/`name`) onto referencing
      `test_case.gpu_driver_version` rows BEFORE deduplicating hardware-identical profiles onto the lowest `id`.
    - Strictly idempotent and never merges profiles with distinct tuning/power/clock specs.
    """
    resolved = _active_db_path(db_path)
    summary = {
        "cases_driver_backfilled": 0,
        "profiles_deduplicated": 0,
        "profiles_cleaned": 0,
    }
    mutated = False
    with get_connection(resolved) as conn:
        tables = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            )
        }
        if "system_profile" not in tables or "test_case" not in tables:
            return summary

        # 1. Ensure system_profile allows NULL gpu_driver and has ram / tuning_notes
        sp_info = {str(r["name"]): dict(r) for r in conn.execute("PRAGMA table_info(system_profile);")}
        if sp_info.get("gpu_driver", {}).get("notnull"):
            _rebuild_table_preserve_data(conn, "system_profile", "system_profile__new", _SYSTEM_PROFILE_NEW_DDL)
            sp_info = {str(r["name"]): dict(r) for r in conn.execute("PRAGMA table_info(system_profile);")}
            mutated = True
        if "ram" not in sp_info:
            conn.execute("ALTER TABLE system_profile ADD COLUMN ram TEXT;")
            sp_info["ram"] = {"name": "ram"}
            mutated = True
        if "tuning_notes" not in sp_info:
            conn.execute("ALTER TABLE system_profile ADD COLUMN tuning_notes TEXT;")
            sp_info["tuning_notes"] = {"name": "tuning_notes"}
            mutated = True

        # 2. Ensure test_case has gpu_driver_version and nullable input_stimulus
        tc_info = {str(r["name"]): dict(r) for r in conn.execute("PRAGMA table_info(test_case);")}
        if "gpu_driver_version" not in tc_info:
            conn.execute("ALTER TABLE test_case ADD COLUMN gpu_driver_version TEXT;")
            tc_info["gpu_driver_version"] = {"name": "gpu_driver_version"}
            mutated = True
        if tc_info.get("input_stimulus", {}).get("notnull"):
            _rebuild_table_preserve_data(
                conn,
                "test_case",
                "test_case__new",
                _TEST_CASE_NEW_DDL,
                post_indexes=(
                    "CREATE INDEX IF NOT EXISTS idx_test_case_project ON test_case(project_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_app ON test_case(application_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_app_version ON test_case(application_version_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_app_preset ON test_case(application_preset_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_os ON test_case(operating_system_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_sys_profile ON test_case(system_profile_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_display ON test_case(display_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_peripheral ON test_case(peripheral_id);",
                    "CREATE INDEX IF NOT EXISTS idx_test_case_stack ON test_case(tech_stack_key);",
                ),
            )
            mutated = True

        # 3. Extract driver versions onto test_case.gpu_driver_version & deduplicate hardware-identical profiles
        sp_rows = [dict(r) for r in conn.execute("SELECT * FROM system_profile ORDER BY id ASC;").fetchall()]
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)

        for row in sp_rows:
            raw_cpu = str(row.get("cpu") or "").strip()
            raw_gpu = str(row.get("gpu") or "").strip()
            raw_drv = str(row.get("gpu_driver") or "").strip() or None

            norm_gpu, gpu_suf_drv = extract_trailing_driver_suffix(raw_gpu)
            norm_cpu, cpu_suf_drv = extract_trailing_driver_suffix(raw_cpu)
            extracted_drv = raw_drv or gpu_suf_drv or cpu_suf_drv

            row["_norm_cpu"] = norm_cpu or raw_cpu
            row["_norm_gpu"] = norm_gpu or raw_gpu
            row["_extracted_drv"] = extracted_drv
            row["_needs_clean"] = (
                raw_drv is not None
                or row["_norm_cpu"] != raw_cpu
                or row["_norm_gpu"] != raw_gpu
            )

            # Hardware + tuning identity key (never merges distinct tuning_notes, RAM, ref clock, idle/TDP)
            g_key = (
                row["_norm_cpu"].lower(),
                row["_norm_gpu"].lower(),
                str(row.get("ram") or "").strip().lower(),
                str(row.get("tuning_notes") or "").strip().lower(),
                round(float(row["gpu_ref_clock_mhz"]), 3) if row.get("gpu_ref_clock_mhz") is not None else None,
                round(float(row["gpu_idle_power_w"]), 3) if row.get("gpu_idle_power_w") is not None else None,
                round(float(row["gpu_tdp_w"]), 3) if row.get("gpu_tdp_w") is not None else None,
            )
            groups[g_key].append(row)

        for grp in groups.values():
            canon = grp[0]
            canon_id = int(canon["id"])

            # Preserve driver versions on all referencing test cases BEFORE repointing/clearing
            for row in grp:
                rid = int(row["id"])
                drv = row["_extracted_drv"]
                if drv:
                    cur_tc = conn.execute(
                        """
                        UPDATE test_case
                        SET gpu_driver_version = ?
                        WHERE system_profile_id = ?
                          AND (gpu_driver_version IS NULL OR TRIM(gpu_driver_version) = '');
                        """,
                        (drv, rid),
                    )
                    if cur_tc.rowcount and cur_tc.rowcount > 0:
                        summary["cases_driver_backfilled"] += int(cur_tc.rowcount)
                        mutated = True

            # Clean canonical profile (strip trailing numeric driver suffix and clear legacy gpu_driver)
            if canon["_needs_clean"]:
                conn.execute(
                    """
                    UPDATE system_profile
                    SET cpu = ?, gpu = ?, gpu_driver = NULL
                    WHERE id = ?;
                    """,
                    (canon["_norm_cpu"], canon["_norm_gpu"], canon_id),
                )
                summary["profiles_cleaned"] += 1
                mutated = True

            # Repoint and remove duplicate hardware-identical rows
            for dup in grp[1:]:
                dup_id = int(dup["id"])
                conn.execute(
                    "UPDATE test_case SET system_profile_id = ? WHERE system_profile_id = ?;",
                    (canon_id, dup_id),
                )
                conn.execute("DELETE FROM system_profile WHERE id = ?;", (dup_id,))
                summary["profiles_deduplicated"] += 1
                mutated = True

        fk_issues = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_issues:
            raise RuntimeError(f"Foreign key check failed during system_profile migration: {fk_issues[:3]}")

    if mutated:
        bump_db_mutation_version(resolved)
    return summary


def ensure_application_scene_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently create `application_scene`, add nullable `test_case.scene_id`, and `project.block_queue_by_scene`."""
    changed = False
    tables = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
    }
    if "application" not in tables or "test_case" not in tables:
        return False

    if "application_scene" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS application_scene (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id INTEGER NOT NULL REFERENCES application(id) ON DELETE CASCADE,
                name           TEXT NOT NULL,
                load_profile   TEXT,
                route_notes    TEXT,
                created_at     TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(application_id, name)
            );
            """
        )
        changed = True
    conn.execute("CREATE INDEX IF NOT EXISTS idx_application_scene_app ON application_scene(application_id);")

    tc_cols = {r["name"] for r in conn.execute("PRAGMA table_info(test_case);")}
    if "scene_id" not in tc_cols:
        conn.execute(
            "ALTER TABLE test_case ADD COLUMN scene_id INTEGER REFERENCES application_scene(id) ON DELETE SET NULL;"
        )
        changed = True
    conn.execute("CREATE INDEX IF NOT EXISTS idx_test_case_scene ON test_case(scene_id);")

    proj_cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
    if proj_cols and "block_queue_by_scene" not in proj_cols:
        conn.execute("ALTER TABLE project ADD COLUMN block_queue_by_scene INTEGER NOT NULL DEFAULT 1;")
        changed = True

    return changed


_SAT_PM_FRAME_SERIES_DDL = """
CREATE TABLE IF NOT EXISTS sat_pm_frame_series (
    capture_id     INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    frame_count    INTEGER NOT NULL,
    valid_count    INTEGER NOT NULL DEFAULT 0,
    format_version INTEGER NOT NULL DEFAULT 1,
    columns_json   TEXT NOT NULL,
    payload        BLOB NOT NULL
);
"""

_SAT_PM_PSO_SERIES_DDL = """
CREATE TABLE IF NOT EXISTS sat_pm_pso_series (
    capture_id     INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    event_count    INTEGER NOT NULL,
    format_version INTEGER NOT NULL DEFAULT 1,
    columns_json   TEXT NOT NULL,
    summary_json   TEXT,
    payload        BLOB NOT NULL
);
"""

_SAT_CFX_FRAME_SERIES_DDL = """
CREATE TABLE IF NOT EXISTS sat_cfx_frame_series (
    capture_id     INTEGER PRIMARY KEY REFERENCES hub_capture(id) ON DELETE CASCADE,
    frame_count    INTEGER NOT NULL,
    valid_count    INTEGER NOT NULL DEFAULT 0,
    format_version INTEGER NOT NULL DEFAULT 1,
    columns_json   TEXT NOT NULL,
    payload        BLOB NOT NULL
);
"""


def _db_disk_footprint_bytes(db_path: Path) -> tuple[int, int, int]:
    """Return `(main_db_bytes, wal_bytes, shm_bytes)` for `db_path`."""
    def _sz(p: Path) -> int:
        try:
            return int(p.stat().st_size) if p.exists() else 0
        except OSError:
            return 0

    main_b = _sz(db_path)
    wal_b = _sz(Path(f"{db_path}-wal"))
    shm_b = _sz(Path(f"{db_path}-shm"))
    return main_b, wal_b, shm_b


def compact_database_file(db_path: Path | None = None) -> dict[str, Any]:
    """Run `PRAGMA wal_checkpoint(TRUNCATE)` + `VACUUM` safely on a dedicated autocommit connection."""
    resolved = _active_db_path(db_path)
    main_before, wal_before, shm_before = _db_disk_footprint_bytes(resolved)
    total_before = main_before + wal_before + shm_before

    with closing(sqlite3.connect(resolved, timeout=30.0, isolation_level=None)) as conn:
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("VACUUM;")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    bump_db_mutation_version(resolved)
    main_after, wal_after, shm_after = _db_disk_footprint_bytes(resolved)
    total_after = main_after + wal_after + shm_after
    reclaimed = max(0, total_before - total_after)
    _LOGGER.info(
        "Compacted %s: %.2f MB -> %.2f MB (reclaimed %.2f MB).",
        resolved.name,
        total_before / (1024 * 1024),
        total_after / (1024 * 1024),
        reclaimed / (1024 * 1024),
    )
    return {
        "db_path": str(resolved),
        "db_name": resolved.name,
        "bytes_before": total_before,
        "bytes_after": total_after,
        "bytes_reclaimed": reclaimed,
    }


def get_database_storage_stats(db_path: Path | None = None) -> dict[str, Any]:
    """Collect active DB file size, reclaimable freelist space, and compressed series counts."""
    resolved = _active_db_path(db_path)
    main_b, wal_b, shm_b = _db_disk_footprint_bytes(resolved)
    with get_connection(resolved) as conn:
        page_size = int(conn.execute("PRAGMA page_size;").fetchone()[0] or 0)
        page_count = int(conn.execute("PRAGMA page_count;").fetchone()[0] or 0)
        freelist_count = int(conn.execute("PRAGMA freelist_count;").fetchone()[0] or 0)
        journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0] or "").upper()
        series_summary = get_compressed_storage_summary(conn)

    reclaimable_bytes = freelist_count * page_size
    return {
        "db_path": str(resolved),
        "db_name": resolved.name,
        "file_bytes": main_b,
        "wal_bytes": wal_b,
        "shm_bytes": shm_b,
        "total_disk_bytes": main_b + wal_b + shm_b,
        "page_size": page_size,
        "page_count": page_count,
        "freelist_count": freelist_count,
        "reclaimable_bytes": reclaimable_bytes,
        "journal_mode": journal_mode,
        **series_summary,
    }


def ensure_compressed_frame_series_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently ensure `sat_pm_frame_series` and `sat_cfx_frame_series` tables exist."""
    tables = {
        str(r[0])
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
    }
    if "hub_capture" not in tables:
        return False
    changed = False
    if "sat_pm_frame_series" not in tables:
        conn.execute(_SAT_PM_FRAME_SERIES_DDL)
        changed = True
    else:
        pm_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sat_pm_frame_series);")}
        if "valid_count" not in pm_cols:
            conn.execute("ALTER TABLE sat_pm_frame_series ADD COLUMN valid_count INTEGER NOT NULL DEFAULT 0;")
            conn.execute("UPDATE sat_pm_frame_series SET valid_count = frame_count WHERE valid_count = 0;")
            changed = True
    if "sat_cfx_frame_series" not in tables:
        conn.execute(_SAT_CFX_FRAME_SERIES_DDL)
        changed = True
    else:
        cfx_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sat_cfx_frame_series);")}
        if "valid_count" not in cfx_cols:
            conn.execute("ALTER TABLE sat_cfx_frame_series ADD COLUMN valid_count INTEGER NOT NULL DEFAULT 0;")
            conn.execute("UPDATE sat_cfx_frame_series SET valid_count = frame_count WHERE valid_count = 0;")
            changed = True
    if "sat_pm_pso_series" not in tables:
        conn.execute(_SAT_PM_PSO_SERIES_DDL)
        changed = True
    else:
        pso_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sat_pm_pso_series);")}
        if "summary_json" not in pso_cols:
            conn.execute("ALTER TABLE sat_pm_pso_series ADD COLUMN summary_json TEXT;")
            changed = True
    return changed


def migrate_cold_series_storage(db_path: Path | None = None) -> dict[str, Any]:
    """Stream-migrate legacy row-per-frame `sat_pm_latency` / `sat_cfx_latency` into compressed BLOB tables.

    Verifies exact capture counts, total frame counts, and valid (non-excluded) counts before
    dropping legacy tables, refreshes curated views, and runs a one-time `VACUUM` + WAL truncate
    ONLY when at least one legacy table was migrated and dropped.
    """
    resolved = _active_db_path(db_path)
    summary: dict[str, Any] = {
        "migrated": False,
        "pm_captures_migrated": 0,
        "pm_frames_migrated": 0,
        "cfx_captures_migrated": 0,
        "cfx_frames_migrated": 0,
        "vacuumed": False,
        "bytes_before": 0,
        "bytes_after": 0,
    }

    did_drop_legacy = False
    with get_connection(resolved) as conn:
        tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        }
        if "hub_capture" not in tables:
            return summary

        ensure_compressed_frame_series_schema(conn)

        # 1. Migrate legacy sat_pm_latency -> sat_pm_frame_series (streaming capture-by-capture)
        if "sat_pm_latency" in tables:
            cur = conn.cursor()
            cur.row_factory = None
            pm_cap_ids = [
                int(r[0])
                for r in cur.execute(
                    "SELECT DISTINCT capture_id FROM sat_pm_latency ORDER BY capture_id ASC;"
                ).fetchall()
            ]
            expected_pm_caps = len(pm_cap_ids)
            expected_pm_frames, expected_pm_valid = cur.execute(
                "SELECT COUNT(*), COALESCE(SUM(CASE WHEN COALESCE(is_excluded, 0) = 0 THEN 1 ELSE 0 END), 0) "
                "FROM sat_pm_latency;"
            ).fetchone()
            expected_pm_frames = int(expected_pm_frames or 0)
            expected_pm_valid = int(expected_pm_valid or 0)

            for cap_id in pm_cap_ids:
                rows = cur.execute(
                    """
                    SELECT frame_idx, time_in_seconds, click_to_photon_ms,
                           all_input_to_photon_ms, pc_latency_ms, instrumented_latency_ms,
                           render_present_latency_ms, until_displayed_ms, gpu_latency_ms,
                           is_excluded
                    FROM sat_pm_latency
                    WHERE capture_id = ?
                    ORDER BY frame_idx ASC, id ASC;
                    """,
                    (cap_id,),
                ).fetchall()
                cols = {
                    "frame_idx": [int(r[0]) for r in rows],
                    "time_in_seconds": [r[1] for r in rows],
                    "click_to_photon_ms": [r[2] for r in rows],
                    "all_input_to_photon_ms": [r[3] for r in rows],
                    "pc_latency_ms": [r[4] for r in rows],
                    "instrumented_latency_ms": [r[5] for r in rows],
                    "render_present_latency_ms": [r[6] for r in rows],
                    "until_displayed_ms": [r[7] for r in rows],
                    "gpu_latency_ms": [r[8] for r in rows],
                    "is_excluded": [int(r[9] or 0) for r in rows],
                }
                write_pm_frame_series(conn, cap_id, cols)

            # Parity check before dropping sat_pm_latency
            if expected_pm_caps > 0:
                ph_caps = 0
                migrated_frames = 0
                migrated_valid = 0
                for i in range(0, len(pm_cap_ids), 500):
                    chunk = pm_cap_ids[i : i + 500]
                    ph = ", ".join("?" for _ in chunk)
                    c_n, f_n, v_n = cur.execute(
                        f"SELECT COUNT(*), COALESCE(SUM(frame_count), 0), COALESCE(SUM(valid_count), 0) "
                        f"FROM sat_pm_frame_series WHERE capture_id IN ({ph});",
                        chunk,
                    ).fetchone()
                    ph_caps += int(c_n or 0)
                    migrated_frames += int(f_n or 0)
                    migrated_valid += int(v_n or 0)
            else:
                ph_caps = 0
                migrated_frames = 0
                migrated_valid = 0

            if (
                ph_caps != expected_pm_caps
                or migrated_frames != expected_pm_frames
                or migrated_valid != expected_pm_valid
            ):
                raise RuntimeError(
                    "Parity mismatch migrating sat_pm_latency -> sat_pm_frame_series: "
                    f"expected ({expected_pm_caps} caps, {expected_pm_frames} frames, {expected_pm_valid} valid), "
                    f"got ({ph_caps} caps, {migrated_frames} frames, {migrated_valid} valid). Aborting."
                )

            conn.execute("DROP VIEW IF EXISTS vw_run_latency_samples;")
            conn.execute("DROP INDEX IF EXISTS idx_sat_pm_lat_cap;")
            conn.execute("DROP TABLE sat_pm_latency;")
            summary["pm_captures_migrated"] = expected_pm_caps
            summary["pm_frames_migrated"] = expected_pm_frames
            did_drop_legacy = True

        # 2. Migrate legacy sat_cfx_latency -> sat_cfx_frame_series (streaming capture-by-capture)
        if "sat_cfx_latency" in tables:
            cur = conn.cursor()
            cur.row_factory = None
            cfx_cols_existing = {
                str(r[1]) for r in cur.execute("PRAGMA table_info(sat_cfx_latency);").fetchall()
            }
            has_ud = "until_displayed_ms" in cfx_cols_existing
            has_urc = "until_render_complete_ms" in cfx_cols_existing
            ud_expr = "until_displayed_ms" if has_ud else "NULL"
            urc_expr = "until_render_complete_ms" if has_urc else "NULL"

            cfx_cap_ids = [
                int(r[0])
                for r in cur.execute(
                    "SELECT DISTINCT capture_id FROM sat_cfx_latency ORDER BY capture_id ASC;"
                ).fetchall()
            ]
            expected_cfx_caps = len(cfx_cap_ids)
            expected_cfx_frames, expected_cfx_valid = cur.execute(
                "SELECT COUNT(*), COALESCE(SUM(CASE WHEN COALESCE(is_excluded, 0) = 0 THEN 1 ELSE 0 END), 0) "
                "FROM sat_cfx_latency;"
            ).fetchone()
            expected_cfx_frames = int(expected_cfx_frames or 0)
            expected_cfx_valid = int(expected_cfx_valid or 0)

            for cap_id in cfx_cap_ids:
                rows = cur.execute(
                    f"""
                    SELECT frame_idx, pc_latency_ms, {ud_expr}, {urc_expr}, is_excluded
                    FROM sat_cfx_latency
                    WHERE capture_id = ?
                    ORDER BY frame_idx ASC, id ASC;
                    """,
                    (cap_id,),
                ).fetchall()
                cols = {
                    "frame_idx": [int(r[0]) for r in rows],
                    "pc_latency_ms": [r[1] for r in rows],
                    "until_displayed_ms": [r[2] for r in rows],
                    "until_render_complete_ms": [r[3] for r in rows],
                    "is_excluded": [int(r[4] or 0) for r in rows],
                }
                write_cfx_frame_series(conn, cap_id, cols)

            if expected_cfx_caps > 0:
                ph_caps = 0
                migrated_frames = 0
                migrated_valid = 0
                for i in range(0, len(cfx_cap_ids), 500):
                    chunk = cfx_cap_ids[i : i + 500]
                    ph = ", ".join("?" for _ in chunk)
                    c_n, f_n, v_n = cur.execute(
                        f"SELECT COUNT(*), COALESCE(SUM(frame_count), 0), COALESCE(SUM(valid_count), 0) "
                        f"FROM sat_cfx_frame_series WHERE capture_id IN ({ph});",
                        chunk,
                    ).fetchone()
                    ph_caps += int(c_n or 0)
                    migrated_frames += int(f_n or 0)
                    migrated_valid += int(v_n or 0)
            else:
                ph_caps = 0
                migrated_frames = 0
                migrated_valid = 0

            if (
                ph_caps != expected_cfx_caps
                or migrated_frames != expected_cfx_frames
                or migrated_valid != expected_cfx_valid
            ):
                raise RuntimeError(
                    "Parity mismatch migrating sat_cfx_latency -> sat_cfx_frame_series: "
                    f"expected ({expected_cfx_caps} caps, {expected_cfx_frames} frames, {expected_cfx_valid} valid), "
                    f"got ({ph_caps} caps, {migrated_frames} frames, {migrated_valid} valid). Aborting."
                )

            conn.execute("DROP VIEW IF EXISTS vw_run_latency_samples;")
            conn.execute("DROP INDEX IF EXISTS idx_sat_cfx_lat_cap;")
            conn.execute("DROP TABLE sat_cfx_latency;")
            summary["cfx_captures_migrated"] = expected_cfx_caps
            summary["cfx_frames_migrated"] = expected_cfx_frames
            did_drop_legacy = True

    if did_drop_legacy:
        with get_connection(resolved) as conn:
            _refresh_curated_views(conn)
        compact_res = compact_database_file(resolved)
        summary["migrated"] = True
        summary["vacuumed"] = True
        summary["bytes_before"] = compact_res["bytes_before"]
        summary["bytes_after"] = compact_res["bytes_after"]
        _LOGGER.info(
            "Migrated legacy frame series (PM: %d caps / %d frames, CFX: %d caps / %d frames).",
            summary["pm_captures_migrated"],
            summary["pm_frames_migrated"],
            summary["cfx_captures_migrated"],
            summary["cfx_frames_migrated"],
        )

    return summary


_CATALOG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def slugify_catalog_key(value: str | None, *, fallback: str = "item") -> str:
    """Convert a display title/name into a deterministic lowercase `snake_case` natural key."""
    raw = str(value or "").strip().lower()
    if not raw:
        return fallback
    slug = _CATALOG_NON_ALNUM_RE.sub("_", raw).strip("_")
    return slug or fallback


def deduplicate_catalog_slug(base_slug: str, used: set[str]) -> str:
    """Return `base_slug` if unused, else append `_2`, `_3`, ... deterministically (and record in `used`)."""
    clean = slugify_catalog_key(base_slug)
    if clean not in used:
        used.add(clean)
        return clean
    idx = 2
    while f"{clean}_{idx}" in used:
        idx += 1
    out = f"{clean}_{idx}"
    used.add(out)
    return out


def _fmt_cfg_num(value: float | int) -> str:
    f = float(value)
    return str(int(f)) if f.is_integer() else f"{f:g}".replace(".", "_")


def build_pipeline_config_slug(tech_slug: str, row: dict[str, Any]) -> str:
    """Build a deterministic, human-readable `snake_case` slug for a `pipeline_tech_config` row."""
    parts: list[str] = [slugify_catalog_key(tech_slug, fallback="tech")]
    app_v = str(row.get("app_version") or "").strip()
    if app_v:
        parts.append(f"app_{slugify_catalog_key(app_v)}")
    mod_v = str(row.get("model_version") or "").strip()
    if mod_v:
        parts.append(f"v{slugify_catalog_key(mod_v)}")
    mode = str(row.get("mode") or "ON").strip().upper()
    parts.append(slugify_catalog_key(mode, fallback="on"))
    if row.get("multiplier") is not None:
        parts.append(f"{_fmt_cfg_num(row['multiplier'])}x")
    if row.get("target_fps") is not None:
        parts.append(f"{int(row['target_fps'])}fps")
    sm = str(row.get("scaling_mode") or "").strip()
    if sm:
        parts.append(slugify_catalog_key(sm))
    if row.get("render_scale_pct") is not None:
        parts.append(f"{_fmt_cfg_num(row['render_scale_pct'])}pct")
    mp = str(row.get("model_preset") or "").strip()
    if mp:
        parts.append(slugify_catalog_key(mp))
    mv = str(row.get("model_variant") or "").strip()
    if mv:
        parts.append(slugify_catalog_key(mv))
    ins = str(row.get("instruction") or "").strip()
    if ins:
        parts.append(slugify_catalog_key(ins))
    qp = str(row.get("quality_preset") or "").strip()
    qp_norm = format_model_preset(qp) if qp else None
    if (
        qp
        and slugify_catalog_key(qp) != slugify_catalog_key(mp)
        and slugify_catalog_key(qp_norm) != slugify_catalog_key(mp)
    ):
        parts.append(slugify_catalog_key(qp))
    extra = parse_json_dict(row.get("extra_params"))
    if extra:
        for k in sorted(extra.keys()):
            v = extra[k]
            v_str = "true" if v is True else ("false" if v is False else str(v))
            parts.append(f"{slugify_catalog_key(k)}_{slugify_catalog_key(v_str)}")
    return "_".join(p for p in parts if p)


def ensure_catalog_schema(conn: sqlite3.Connection) -> bool:
    """Idempotently add canonical `slug` + `origin` columns, `catalog_meta`, and backfill slugs.

    Non-destructive: never alters existing integer primary keys or foreign keys.
    """
    tables = {
        str(r[0])
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
    }
    if "application" not in tables:
        return False

    changed = False

    if "catalog_meta" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS catalog_meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        changed = True

    col_specs: tuple[tuple[str, str, str], ...] = (
        ("pipeline_technology", "slug", "TEXT"),
        ("pipeline_technology", "origin", "TEXT NOT NULL DEFAULT 'local'"),
        ("pipeline_tech_config", "slug", "TEXT"),
        ("pipeline_tech_config", "origin", "TEXT NOT NULL DEFAULT 'local'"),
        ("application", "slug", "TEXT"),
        ("application", "origin", "TEXT NOT NULL DEFAULT 'local'"),
        ("application_version", "origin", "TEXT NOT NULL DEFAULT 'local'"),
        ("application_scene", "slug", "TEXT"),
        ("application_scene", "origin", "TEXT NOT NULL DEFAULT 'local'"),
        ("application_setting_def", "origin", "TEXT NOT NULL DEFAULT 'local'"),
        ("application_presets", "slug", "TEXT"),
        ("application_presets", "origin", "TEXT NOT NULL DEFAULT 'local'"),
    )
    cols_cache: dict[str, set[str]] = {}
    for tbl, col_name, col_def in col_specs:
        if tbl not in tables:
            continue
        if tbl not in cols_cache:
            cols_cache[tbl] = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({tbl});")}
        if col_name not in cols_cache[tbl]:
            conn.execute(f"ALTER TABLE {tbl} ADD COLUMN {col_name} {col_def};")
            cols_cache[tbl].add(col_name)
            changed = True

    # Backfill slugs deterministically (global scope: pipeline_technology, pipeline_tech_config, application)
    if "pipeline_technology" in tables:
        tech_rows = [
            dict(r)
            for r in conn.execute("SELECT id, name, slug FROM pipeline_technology ORDER BY id ASC;").fetchall()
        ]
        used_tech: set[str] = {
            str(r["slug"]).strip() for r in tech_rows if str(r.get("slug") or "").strip()
        }
        tech_slug_by_id: dict[int, str] = {}
        for r in tech_rows:
            cur_s = str(r.get("slug") or "").strip()
            if not cur_s:
                cur_s = deduplicate_catalog_slug(slugify_catalog_key(r["name"], fallback="tech"), used_tech)
                conn.execute("UPDATE pipeline_technology SET slug = ? WHERE id = ?;", (cur_s, int(r["id"])))
                changed = True
            tech_slug_by_id[int(r["id"])] = cur_s
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_pipeline_technology_slug ON pipeline_technology(slug);"
        )
    else:
        tech_slug_by_id = {}

    if "pipeline_tech_config" in tables:
        cfg_rows = [
            dict(r)
            for r in conn.execute("SELECT * FROM pipeline_tech_config ORDER BY id ASC;").fetchall()
        ]
        used_cfg: set[str] = {
            str(r["slug"]).strip() for r in cfg_rows if str(r.get("slug") or "").strip()
        }
        for r in cfg_rows:
            if not str(r.get("slug") or "").strip():
                t_slug = tech_slug_by_id.get(int(r["technology_id"]), f"tech_{int(r['technology_id'])}")
                new_s = deduplicate_catalog_slug(build_pipeline_config_slug(t_slug, r), used_cfg)
                conn.execute("UPDATE pipeline_tech_config SET slug = ? WHERE id = ?;", (new_s, int(r["id"])))
                changed = True
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_pipeline_tech_config_slug ON pipeline_tech_config(slug);"
        )

    app_rows = [
        dict(r) for r in conn.execute("SELECT id, title, slug FROM application ORDER BY id ASC;").fetchall()
    ]
    used_app: set[str] = {str(r["slug"]).strip() for r in app_rows if str(r.get("slug") or "").strip()}
    for r in app_rows:
        if not str(r.get("slug") or "").strip():
            new_s = deduplicate_catalog_slug(slugify_catalog_key(r["title"], fallback="app"), used_app)
            conn.execute("UPDATE application SET slug = ? WHERE id = ?;", (new_s, int(r["id"])))
            changed = True
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_application_slug ON application(slug);")

    if "application_scene" in tables:
        sc_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, application_id, name, slug FROM application_scene ORDER BY application_id ASC, id ASC;"
            ).fetchall()
        ]
        used_sc_by_app: dict[int, set[str]] = defaultdict(set)
        for r in sc_rows:
            cur_s = str(r.get("slug") or "").strip()
            if cur_s:
                used_sc_by_app[int(r["application_id"])].add(cur_s)
        for r in sc_rows:
            if not str(r.get("slug") or "").strip():
                aid = int(r["application_id"])
                new_s = deduplicate_catalog_slug(
                    slugify_catalog_key(r["name"], fallback="scene"),
                    used_sc_by_app[aid],
                )
                conn.execute("UPDATE application_scene SET slug = ? WHERE id = ?;", (new_s, int(r["id"])))
                changed = True
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_application_scene_app_slug ON application_scene(application_id, slug);"
        )

    if "application_presets" in tables:
        pr_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, application_id, name, slug FROM application_presets ORDER BY application_id ASC, id ASC;"
            ).fetchall()
        ]
        used_pr_by_app: dict[int, set[str]] = defaultdict(set)
        for r in pr_rows:
            cur_s = str(r.get("slug") or "").strip()
            if cur_s:
                used_pr_by_app[int(r["application_id"])].add(cur_s)
        for r in pr_rows:
            if not str(r.get("slug") or "").strip():
                aid = int(r["application_id"])
                new_s = deduplicate_catalog_slug(
                    slugify_catalog_key(r["name"], fallback="preset"),
                    used_pr_by_app[aid],
                )
                conn.execute("UPDATE application_presets SET slug = ? WHERE id = ?;", (new_s, int(r["id"])))
                changed = True
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_application_presets_app_slug ON application_presets(application_id, slug);"
        )

    return changed


# Tier 2 (Personal Hardware Inventory) + Tier 3 (Observational Core Hubs) tables carrying global provenance
PROVENANCE_TABLES: tuple[str, ...] = (
    "operating_system",
    "system_profile",
    "display",
    "peripheral",
    "project",
    "test_case",
    "test_run",
    "hub_capture",
)


def get_db_meta(conn: sqlite3.Connection) -> dict[str, str]:
    """Read all key/value entries from `db_meta` (empty dict if table does not exist)."""
    return get_kv_meta(conn, "db_meta")


def set_db_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    """Upsert a single key/value entry into `db_meta`."""
    set_kv_meta(conn, "db_meta", key, value)


def get_db_instance_id(conn: sqlite3.Connection) -> str | None:
    """Return this SQLite database's persistent `instance_id` UUIDv4, or None if unset."""
    meta = get_db_meta(conn)
    val = str(meta.get("instance_id") or "").strip()
    return val or None


def get_db_local_author_id(conn: sqlite3.Connection) -> str | None:
    """Return this SQLite database's `local_author_id`, or None if unset."""
    meta = get_db_meta(conn)
    val = str(meta.get("local_author_id") or "").strip()
    return val or None


def upsert_author(
    conn: sqlite3.Connection,
    author_id: str,
    display_name: str,
    *,
    created_at: str | None = None,
    updated_at: str | None = None,
    protect_existing_name: bool = False,
) -> bool:
    """Insert or update a `hub_author` row. Returns True if a new row was inserted."""
    clean_id = canonicalize_uuid(author_id) or str(author_id or "").strip()
    clean_name = str(display_name or "").strip() or default_author_name()
    now = _identity_utc_now_iso()
    c_at = str(created_at or now).strip() or now
    u_at = str(updated_at or now).strip() or now

    existing = conn.execute(
        "SELECT author_id, display_name, updated_at FROM hub_author WHERE author_id = ?;",
        (clean_id,),
    ).fetchone()
    if existing is None:
        conn.execute(
            """
            INSERT INTO hub_author (author_id, display_name, created_at, updated_at)
            VALUES (?, ?, ?, ?);
            """,
            (clean_id, clean_name, c_at, u_at),
        )
        return True
    if not protect_existing_name and str(existing["display_name"] or "") != clean_name:
        conn.execute(
            "UPDATE hub_author SET display_name = ?, updated_at = ? WHERE author_id = ?;",
            (clean_name, u_at, clean_id),
        )
    return False


def ensure_provenance_schema(
    conn: sqlite3.Connection,
    *,
    author_id: str | None = None,
    author_name: str | None = None,
    settings_path: Path | str | None = None,
) -> dict[str, Any]:
    """Idempotently create `db_meta`, `hub_author`, and provenance columns + deterministic backfill.

    Non-destructive: keeps all local integer PKs and FKs intact, never overwrites an existing
    `db_meta.instance_id`, and backfills any NULL `uid` / `author_id` / `origin_instance_id`
    on Tier 2 and Tier 3 core hub tables.
    """
    tables = table_names(conn)
    if "project" not in tables and "hub_capture" not in tables:
        return {"changed": False, "instance_id": None, "author_id": None, "backfilled_rows": 0}

    changed = False
    if "db_meta" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS db_meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        tables.add("db_meta")
        changed = True

    if "hub_author" not in tables:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hub_author (
                author_id    TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                created_at   TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at   TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )
        tables.add("hub_author")
        changed = True

    meta = get_db_meta(conn)

    # 1. Persistent database instance_id (UUIDv4, generated once per DB file, never overwritten)
    raw_instance_id = str(meta.get("instance_id") or "").strip()
    instance_id = canonicalize_uuid(raw_instance_id) or ""
    if not instance_id:
        instance_id = generate_uuid4()
        set_db_meta(conn, "instance_id", instance_id)
        changed = True
    elif instance_id != raw_instance_id:
        set_db_meta(conn, "instance_id", instance_id)
        changed = True

    # 2. Resolve persona (author_id + display_name) and mirror into hub_author
    existing_local_author = canonicalize_uuid(meta.get("local_author_id")) or ""
    if author_id is not None:
        eff_author_id = canonicalize_uuid(author_id) or ""
        if not eff_author_id:
            raise ValueError(f"Invalid author_id UUID: {author_id!r}")
        eff_author_name = str(author_name or "").strip() or default_author_name()
        prev_row = conn.execute(
            "SELECT display_name FROM hub_author WHERE author_id = ?;",
            (eff_author_id,),
        ).fetchone()
        if upsert_author(conn, eff_author_id, eff_author_name, protect_existing_name=False) or (
            prev_row is not None and str(prev_row["display_name"] or "") != eff_author_name
        ):
            changed = True
        if str(meta.get("local_author_id") or "").strip() != eff_author_id:
            set_db_meta(conn, "local_author_id", eff_author_id)
            changed = True
    elif settings_path is not None:
        eff_author_id, resolved_name = load_or_create_local_author(settings_path)
        eff_author_name = str(author_name or "").strip() or resolved_name
        prev_row = conn.execute(
            "SELECT display_name FROM hub_author WHERE author_id = ?;",
            (eff_author_id,),
        ).fetchone()
        if upsert_author(conn, eff_author_id, eff_author_name, protect_existing_name=False) or (
            prev_row is not None and str(prev_row["display_name"] or "") != eff_author_name
        ):
            changed = True
        if str(meta.get("local_author_id") or "").strip() != eff_author_id:
            set_db_meta(conn, "local_author_id", eff_author_id)
            changed = True
    elif existing_local_author:
        eff_author_id = existing_local_author
        if str(meta.get("local_author_id") or "").strip() != eff_author_id:
            set_db_meta(conn, "local_author_id", eff_author_id)
            changed = True
        # Ensure mirrored row exists; sync display_name if local settings share the same author_id
        s_id, s_name = load_or_create_local_author(persist=False)
        existing_row = conn.execute(
            "SELECT display_name FROM hub_author WHERE author_id = ?;",
            (eff_author_id,),
        ).fetchone()
        if existing_row is None:
            eff_author_name = str(author_name or "").strip() or (s_name if s_id == eff_author_id else default_author_name())
            upsert_author(conn, eff_author_id, eff_author_name, protect_existing_name=False)
            changed = True
        elif author_name is not None and str(author_name).strip():
            eff_author_name = str(author_name).strip()
            if str(existing_row["display_name"] or "") != eff_author_name:
                upsert_author(conn, eff_author_id, eff_author_name, protect_existing_name=False)
                changed = True
        elif s_id == eff_author_id and str(existing_row["display_name"] or "") != s_name:
            eff_author_name = s_name
            upsert_author(conn, eff_author_id, eff_author_name, protect_existing_name=False)
            changed = True
        else:
            eff_author_name = str(existing_row["display_name"] or default_author_name())
    else:
        eff_author_id, resolved_name = load_or_create_local_author()
        eff_author_name = str(author_name or "").strip() or resolved_name
        upsert_author(conn, eff_author_id, eff_author_name, protect_existing_name=False)
        set_db_meta(conn, "local_author_id", eff_author_id)
        changed = True

    known_authors = {
        str(r[0]) for r in conn.execute("SELECT author_id FROM hub_author;").fetchall()
    }

    # 3. Add provenance columns & indexes + deterministically backfill NULLs on Tier 2 & Tier 3 hubs
    backfilled_rows = 0
    for tbl in PROVENANCE_TABLES:
        if tbl not in tables:
            continue
        cols = set(table_columns(conn, tbl))
        if "uid" not in cols:
            conn.execute(f"ALTER TABLE {tbl} ADD COLUMN uid TEXT;")
            cols.add("uid")
            changed = True
        if "author_id" not in cols:
            conn.execute(
                f"ALTER TABLE {tbl} ADD COLUMN author_id TEXT REFERENCES hub_author(author_id) ON DELETE SET NULL;"
            )
            cols.add("author_id")
            changed = True
        if "origin_instance_id" not in cols:
            conn.execute(f"ALTER TABLE {tbl} ADD COLUMN origin_instance_id TEXT;")
            cols.add("origin_instance_id")
            changed = True

        conn.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{tbl}_uid ON {tbl}(uid);")
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{tbl}_author ON {tbl}(author_id);")

        missing_rows = conn.execute(
            f"""
            SELECT id, uid, author_id, origin_instance_id
            FROM {tbl}
            WHERE uid IS NULL OR TRIM(uid) = ''
               OR author_id IS NULL OR TRIM(author_id) = ''
               OR origin_instance_id IS NULL OR TRIM(origin_instance_id) = ''
            ORDER BY id ASC;
            """
        ).fetchall()
        for row in missing_rows:
            cur_uid = str(row["uid"] or "").strip() or generate_uuid7()
            cur_auth = str(row["author_id"] or "").strip() or eff_author_id
            if cur_auth not in known_authors:
                upsert_author(conn, cur_auth, default_author_name())
                known_authors.add(cur_auth)
            cur_inst = str(row["origin_instance_id"] or "").strip() or instance_id
            conn.execute(
                f"UPDATE {tbl} SET uid = ?, author_id = ?, origin_instance_id = ? WHERE id = ?;",
                (cur_uid, cur_auth, cur_inst, int(row["id"])),
            )
            backfilled_rows += 1
            changed = True

    return {
        "changed": changed,
        "instance_id": instance_id,
        "author_id": eff_author_id,
        "author_name": eff_author_name,
        "backfilled_rows": backfilled_rows,
    }


def populate_provenance_fields(
    conn: sqlite3.Connection,
    table: str,
    fields: dict[str, Any],
) -> dict[str, Any]:
    """Ensure `uid`, `author_id`, and `origin_instance_id` are populated on INSERT for Tier 2/3 hubs."""
    if table not in PROVENANCE_TABLES:
        return fields
    cols = set(table_columns(conn, table))
    if "uid" not in cols:
        return fields

    out = dict(fields)
    if not str(out.get("uid") or "").strip():
        out["uid"] = generate_uuid7()

    meta = get_db_meta(conn)
    tables = table_names(conn)
    has_db_meta = "db_meta" in tables
    has_hub_author = "hub_author" in tables

    if "origin_instance_id" in cols and not str(out.get("origin_instance_id") or "").strip():
        inst_id = str(meta.get("instance_id") or "").strip()
        if not inst_id:
            inst_id = generate_uuid4()
            if has_db_meta:
                set_db_meta(conn, "instance_id", inst_id)
        out["origin_instance_id"] = inst_id

    if "author_id" in cols:
        explicit_auth = str(out.get("author_id") or "").strip()
        if explicit_auth:
            if has_hub_author:
                if conn.execute("SELECT 1 FROM hub_author WHERE author_id = ?;", (explicit_auth,)).fetchone() is None:
                    upsert_author(conn, explicit_auth, default_author_name())
        else:
            auth_id = str(meta.get("local_author_id") or "").strip()
            if not auth_id:
                auth_id, auth_name = load_or_create_local_author()
                if has_hub_author:
                    upsert_author(conn, auth_id, auth_name)
                if has_db_meta:
                    set_db_meta(conn, "local_author_id", auth_id)
            elif has_hub_author:
                if conn.execute("SELECT 1 FROM hub_author WHERE author_id = ?;", (auth_id,)).fetchone() is None:
                    s_id, s_name = load_or_create_local_author(persist=False)
                    upsert_author(conn, auth_id, s_name if s_id == auth_id else default_author_name())
            out["author_id"] = auth_id

    return out


def migrate_db(
    db_path: Path | None = None,
    *,
    author_id: str | None = None,
    author_name: str | None = None,
    settings_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run all idempotent schema migrations against an existing Back Porch SQLite database."""
    resolved = _active_db_path(db_path)
    with get_connection(resolved) as conn:
        ensure_project_published_column(conn)
        ensure_project_primary_domain_column(conn)
        ensure_project_target_ci_column(conn)
        ensure_capframex_v192_schema(conn)
        ensure_system_profile_gpu_ref_columns(conn)
        ensure_gpu_clock_schema(conn)
        ensure_osltt_waveform_schema(conn)
        ensure_protocol_and_session_schema(conn)
        ensure_sc_telemetry_schema(conn)
        ensure_hwinfo_series_schema(conn)
        ensure_frametime_series_schema(conn)
        ensure_compressed_frame_series_schema(conn)
        ensure_run_environment_schema(conn)
        ensure_observability_columns_schema(conn)
        ensure_hardware_snapshots_schema(conn)
        ensure_reassignment_timestamps_schema(conn)
        ensure_test_case_baseline_schema(conn)
        ensure_warning_prefs_schema(conn)
        ensure_component_profiles_schema(conn)
        ensure_pipeline_upscaling_schema(conn)
        ensure_application_scene_schema(conn)
    ensure_pipeline_tech_config_mode_schema(resolved)
    res = migrate_application_presets(resolved)
    ensure_test_case_status_schema(resolved)
    ensure_app_settings_model_schema(resolved)
    ensure_system_profile_and_case_env_schema(resolved)
    ensure_quick_capture_case_schema(resolved)
    ensure_framerate_cap_zero_schema(resolved)
    series_res = migrate_cold_series_storage(resolved)
    with get_connection(resolved) as conn:
        ensure_catalog_schema(conn)
        prov_res = ensure_provenance_schema(
            conn,
            author_id=author_id,
            author_name=author_name,
            settings_path=settings_path,
        )
        ensure_performance_indexes(conn)
    res["series_migration"] = series_res
    res["provenance_migration"] = prov_res
    return res


def init_db(
    db_path: Path | None = None,
    *,
    author_id: str | None = None,
    author_name: str | None = None,
    settings_path: Path | str | None = None,
) -> dict[str, Any]:
    """Initialize a fresh Back Porch database (with WAL enabled) or migrate an existing DB cleanly."""
    resolved = _active_db_path(db_path)
    with get_connection(resolved) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        user_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0])
        tables = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            )
        }
        if tables and "hub_capture" not in tables and "latency_measurement" in tables:
            raise RuntimeError(
                f"Database '{resolved.name}' uses the legacy Latency Lab v1 schema (user_version={user_ver}). "
                f"Back up or move '{resolved.name}' before launching to initialize a fresh Back Porch database."
            )
        if not tables or user_ver < EXPECTED_SCHEMA_VERSION:
            schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
            conn.executescript(schema_sql)
    return migrate_db(
        resolved,
        author_id=author_id,
        author_name=author_name,
        settings_path=settings_path,
    )


if __name__ == "__main__":
    active_db = resolve_db_path()
    init_db(active_db)
    with get_connection(active_db) as conn:
        ver = conn.execute("PRAGMA user_version;").fetchone()[0]
        tables = [
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            )
        ]
        views = [
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='view' ORDER BY name;"
            )
        ]
    print(f"Initialized {active_db.name} (schema v{ver}) with {len(tables)} tables and {len(views)} views.")
