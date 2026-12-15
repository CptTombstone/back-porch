from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "latency_lab.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"
EXPECTED_SCHEMA_VERSION = 2


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 30000;")
    try:
        yield conn
        conn.commit()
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


def ensure_capframex_v192_schema(conn: sqlite3.Connection) -> None:
    """Idempotently add CapFrameX 1.9.2 telemetry columns and refresh curated views if outdated."""
    changed = False
    cols_cache: dict[str, set[str]] = {}
    for table, col_name, col_type in _CFX_V192_COLUMN_MIGRATIONS:
        if table not in cols_cache:
            cols_cache[table] = {r["name"] for r in conn.execute(f"PRAGMA table_info({table});")}
        if col_name not in cols_cache[table]:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type};")
            cols_cache[table].add(col_name)
            changed = True

    ft_view_cols = {r["name"] for r in conn.execute("PRAGMA table_info(vw_run_frame_time);")}
    if changed or "avg_ms_until_displayed" not in ft_view_cols or "avg_ms_cpu_busy" not in ft_view_cols:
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


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize a fresh v2 database (with WAL enabled) or verify an existing DB is already on v2."""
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
        ensure_project_published_column(conn)
        ensure_capframex_v192_schema(conn)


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
