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
