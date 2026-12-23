from __future__ import annotations

from collections import defaultdict
from contextlib import closing, contextmanager
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "latency_lab.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"
EXPECTED_SCHEMA_VERSION = 2

_DB_VERSION_LOCK = threading.Lock()
_DB_MUTATION_VERSIONS: dict[str, int] = defaultdict(int)


def _norm_db_key(db_path: Path | str) -> str:
    raw = str(db_path)
    if not raw or raw == ":memory:":
        return ":memory:"
    try:
        return str(Path(raw).resolve())
    except OSError:
        return raw


def bump_db_mutation_version(db_path: Path | str = DB_PATH) -> int:
    """Increment and return the in-process mutation counter for ``db_path``."""
    key = _norm_db_key(db_path)
    with _DB_VERSION_LOCK:
        _DB_MUTATION_VERSIONS[key] += 1
        return _DB_MUTATION_VERSIONS[key]


def get_db_mutation_version(db_path: Path | str = DB_PATH) -> int:
    """Return the current in-process mutation counter for ``db_path``."""
    key = _norm_db_key(db_path)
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


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -64000;")
    try:
        yield conn
        mutated = conn.total_changes > 0
        conn.commit()
        if mutated:
            bump_db_mutation_version(db_path)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()



def ensure_project_published_column(conn: sqlite3.Connection) -> None:
    """Idempotently add `is_published` to `project` if missing."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
    if "is_published" not in cols:
        conn.execute("ALTER TABLE project ADD COLUMN is_published INTEGER NOT NULL DEFAULT 0;")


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
    ("sat_cfx_latency", "until_displayed_ms", "REAL"),
    ("sat_cfx_latency", "until_render_complete_ms", "REAL"),
)


def _refresh_curated_views(conn: sqlite3.Connection) -> None:
    """Drop and recreate the curated concept views from schema.sql."""
    for view_name in (
        "vw_run_hw_telemetry_coalesced",
        "vw_run_hw_telemetry",
        "vw_run_frame_time",
        "vw_run_latency_samples",
    ):
        conn.execute(f"DROP VIEW IF EXISTS {view_name};")
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    marker = "-- 5. CURATED CONCEPT VIEWS"
    end_marker = "-- 6. SEED DATA"
    start_idx = schema_sql.find(marker)
    end_idx = schema_sql.find(end_marker)
    if start_idx != -1 and end_idx != -1:
        conn.executescript(schema_sql[start_idx:end_idx])


def ensure_capframex_v192_schema(conn: sqlite3.Connection) -> None:
    """Idempotently add CapFrameX 1.9.2 telemetry columns and refresh curated views if outdated."""
    changed = False
    cols_cache: dict[str, set[str]] = {}
    for table, col_name, col_type in _CFX_V192_COLUMN_MIGRATIONS:
        if table not in cols_cache:
            cols_cache[table] = {r["name"] for r in conn.execute(f"PRAGMA table_info({table});")}
        if cols_cache[table] and col_name not in cols_cache[table]:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type};")
            cols_cache[table].add(col_name)
            changed = True

    ft_view_cols = {r["name"] for r in conn.execute("PRAGMA table_info(vw_run_frame_time);")}
    if changed or "avg_ms_until_displayed" not in ft_view_cols or "avg_ms_cpu_busy" not in ft_view_cols:
        _refresh_curated_views(conn)


def _create_pre_presets_backup(db_path: Path) -> Path | None:
    """Create a one-time self-contained SQLite backup alongside db_path before presets migration."""
    if not db_path.exists():
        return None
    backup_path = db_path.with_name(f"{db_path.name}.pre_presets.bak")
    if backup_path.exists():
        return backup_path
    with closing(sqlite3.connect(db_path, timeout=30.0)) as src_conn:
        with closing(sqlite3.connect(backup_path)) as dst_conn:
            src_conn.backup(dst_conn)
    return backup_path


def _needs_application_presets_migration(conn: sqlite3.Connection) -> bool:
    """Return True if application_presets / test_case.application_preset_id are missing or legacy app rows remain."""
    tables = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
    }
    if "application" not in tables or "test_case" not in tables:
        return False
    if "application_presets" not in tables:
        return True
    tc_cols = {r["name"] for r in conn.execute("PRAGMA table_info(test_case);")}
    if "application_preset_id" not in tc_cols:
        return True

    app_cols = {r["name"] for r in conn.execute("PRAGMA table_info(application);")}
    has_legacy_preset = "preset_name" in app_cols
    has_legacy_settings = "settings_json" in app_cols
    if has_legacy_preset or has_legacy_settings:
        conds: list[str] = []
        if has_legacy_preset:
            conds.append("TRIM(COALESCE(preset_name, '')) != ''")
        if has_legacy_settings:
            conds.append("TRIM(COALESCE(settings_json, '')) != ''")
        row = conn.execute(f"SELECT 1 FROM application WHERE {' OR '.join(conds)} LIMIT 1;").fetchone()
        if row is not None:
            return True

    # Also catch remaining duplicate (title, executable_name, version) rows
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


def migrate_application_presets(db_path: Path = DB_PATH) -> dict[str, Any]:
    """
    Idempotently normalize legacy application(preset_name, settings_json) into application_presets
    and test_case.application_preset_id, deduplicating application rows by (title, executable_name, version).
    Creates a one-time `<db>.pre_presets.bak` backup before modifying an older DB.
    """
    with get_connection(db_path) as probe_conn:
        needs = _needs_application_presets_migration(probe_conn)
    if not needs:
        return {
            "migrated": False,
            "backup_path": None,
            "presets_created": 0,
            "apps_deduplicated": 0,
            "cases_updated": 0,
        }

    backup_path = _create_pre_presets_backup(db_path)
    presets_created = 0
    apps_deduplicated = 0
    cases_updated = 0

    with get_connection(db_path) as conn:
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
        "CREATE INDEX IF NOT EXISTS idx_test_case_app_preset ON test_case(application_preset_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_os ON test_case(operating_system_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_sys_profile ON test_case(system_profile_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_display ON test_case(display_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_peripheral ON test_case(peripheral_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_case_stack ON test_case(tech_stack_key);",
        "CREATE INDEX IF NOT EXISTS idx_test_run_case ON test_run(test_case_id);",
        "CREATE INDEX IF NOT EXISTS idx_test_run_game_session ON test_run(game_session_key);",
        "CREATE INDEX IF NOT EXISTS idx_project_run_queue_proj_block_pos ON project_run_queue(project_id, block_index, position);",
        "CREATE INDEX IF NOT EXISTS idx_project_run_queue_case ON project_run_queue(test_case_id);",
        "CREATE INDEX IF NOT EXISTS idx_project_run_queue_completed_run ON project_run_queue(completed_run_id);",
        "CREATE INDEX IF NOT EXISTS idx_lnk_run_capture_cap ON lnk_run_capture(capture_id);",
        "CREATE INDEX IF NOT EXISTS idx_sat_osltt_lat_cap ON sat_osltt_latency(capture_id, is_excluded);",
        "CREATE INDEX IF NOT EXISTS idx_sat_pm_lat_cap ON sat_pm_latency(capture_id, is_excluded);",
        "CREATE INDEX IF NOT EXISTS idx_sat_cfx_lat_cap ON sat_cfx_latency(capture_id, is_excluded);",
    )
    for stmt in index_stmts:
        conn.execute(stmt)
    conn.execute("PRAGMA optimize;")


_TEST_CASE_NEW_DDL = """
CREATE TABLE test_case__new (
    id                            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id                    INTEGER NOT NULL REFERENCES project(id) ON DELETE CASCADE,
    application_id                INTEGER NOT NULL REFERENCES application(id) ON DELETE RESTRICT,
    application_preset_id         INTEGER REFERENCES application_presets(id) ON DELETE SET NULL,
    operating_system_id           INTEGER REFERENCES operating_system(id) ON DELETE RESTRICT,
    system_profile_id             INTEGER REFERENCES system_profile(id) ON DELETE RESTRICT,
    display_id                    INTEGER NOT NULL REFERENCES display(id) ON DELETE RESTRICT,
    peripheral_id                 INTEGER REFERENCES peripheral(id) ON DELETE RESTRICT,
    tested_resolution_w           INTEGER CHECK (tested_resolution_w IS NULL OR tested_resolution_w > 0),
    tested_resolution_h           INTEGER CHECK (tested_resolution_h IS NULL OR tested_resolution_h > 0),
    tested_refresh_rate_hz        REAL NOT NULL CHECK (tested_refresh_rate_hz > 0),
    tested_v_sync_condition       TEXT NOT NULL CHECK (
        tested_v_sync_condition IN ('OFF', 'DOUBLE_BUFFER', 'TRIPLE_BUFFER', 'MAILBOX')
    ),
    tested_v_sync_provider        TEXT CHECK (
        tested_v_sync_provider IS NULL OR tested_v_sync_provider IN ('APP', 'DRIVER')
    ),
    tested_vrr_condition          INTEGER NOT NULL DEFAULT 1 CHECK (tested_vrr_condition IN (0, 1)),
    tested_framerate_cap          INTEGER CHECK (tested_framerate_cap IS NULL OR tested_framerate_cap > 0),
    tested_framerate_cap_provider TEXT CHECK (
        tested_framerate_cap_provider IS NULL OR tested_framerate_cap_provider IN ('APP', 'DRIVER', 'RTSS', 'SPECIALK')
    ),
    input_stimulus                TEXT NOT NULL DEFAULT 'CLICK' CHECK (
        input_stimulus IN ('CLICK', 'MOUSE_MOVE', 'HOLD_CLICK', 'KEY_PRESS', 'GAMEPAD', 'AUDIO')
    ),
    input_action                  TEXT,
    tech_stack_key                TEXT NOT NULL DEFAULT '',
    status                        TEXT NOT NULL DEFAULT 'PLANNED' CHECK (
        status IN ('PLANNED', 'IN-PROGRESS', 'COMPLETED', 'COMPLETED-PRIVATE')
    )
);
"""


def ensure_test_case_status_schema(db_path: Path = DB_PATH) -> bool:
    """Idempotently widen test_case.status CHECK constraint to allow 'COMPLETED-PRIVATE'."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='test_case';"
        ).fetchone()
        if not row or not row["sql"]:
            return False
        if "COMPLETED-PRIVATE" in str(row["sql"]):
            return False

        existing_cols = [str(r["name"]) for r in conn.execute("PRAGMA table_info(test_case);")]
        # Commit any implicit read state so PRAGMA foreign_keys = OFF takes effect cleanly
        conn.commit()
        conn.execute("PRAGMA foreign_keys = OFF;")
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute("DROP TABLE IF EXISTS test_case__new;")
            conn.execute(_TEST_CASE_NEW_DDL)
            target_cols = [str(r["name"]) for r in conn.execute("PRAGMA table_info(test_case__new);")]
            copy_cols = [c for c in target_cols if c in existing_cols]
            col_list = ", ".join(copy_cols)
            conn.execute(f"INSERT INTO test_case__new ({col_list}) SELECT {col_list} FROM test_case;")
            conn.execute("DROP TABLE test_case;")
            conn.execute("ALTER TABLE test_case__new RENAME TO test_case;")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_test_case_project ON test_case(project_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_test_case_app ON test_case(application_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_test_case_app_preset ON test_case(application_preset_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_test_case_os ON test_case(operating_system_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_test_case_sys_profile ON test_case(system_profile_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_test_case_display ON test_case(display_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_test_case_peripheral ON test_case(peripheral_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_test_case_stack ON test_case(tech_stack_key);")
            fk_issues = conn.execute("PRAGMA foreign_key_check;").fetchall()
            if fk_issues:
                raise RuntimeError(f"Foreign key check failed during test_case status migration: {fk_issues[:3]}")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON;")
    bump_db_mutation_version(db_path)
    return True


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


def migrate_db(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Run all idempotent schema migrations against an existing v2 SQLite database."""
    with get_connection(db_path) as conn:
        ensure_project_published_column(conn)
        ensure_project_target_ci_column(conn)
        ensure_capframex_v192_schema(conn)
        ensure_system_profile_gpu_ref_columns(conn)
        ensure_gpu_clock_schema(conn)
        ensure_osltt_waveform_schema(conn)
        ensure_protocol_and_session_schema(conn)
        ensure_sc_telemetry_schema(conn)
        ensure_frametime_series_schema(conn)
    res = migrate_application_presets(db_path)
    ensure_test_case_status_schema(db_path)
    with get_connection(db_path) as conn:
        ensure_performance_indexes(conn)
    return res


def init_db(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Initialize a fresh v2 database (with WAL enabled) or migrate an existing v2 DB cleanly."""
    with get_connection(db_path) as conn:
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
                f"Database '{db_path.name}' uses the legacy Latency Lab v1 schema (user_version={user_ver}). "
                f"Back up or move '{db_path.name}' before launching to initialize a fresh v2 database."
            )
        if not tables or user_ver < EXPECTED_SCHEMA_VERSION:
            schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
            conn.executescript(schema_sql)
    return migrate_db(db_path)


if __name__ == "__main__":
    init_db()
    with get_connection() as conn:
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
    print(f"Initialized {DB_PATH.name} (schema v{ver}) with {len(tables)} tables and {len(views)} views.")
