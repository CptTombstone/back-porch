from __future__ import annotations

from contextlib import contextmanager
import sqlite3
from pathlib import Path
from typing import Iterator
from collections.abc import Generator

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "latency_lab.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)


if __name__ == "__main__":
    init_db()
    with get_connection() as conn:
        tables = [
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            )
        ]
        fg_techs = [
            row["name"]
            for row in conn.execute("SELECT name FROM frame_gen_technology ORDER BY id;")
        ]
    print(f"Initialized {DB_PATH.name} with {len(tables)} tables: {', '.join(tables)}")
    print(f"Seeded FG technologies: {', '.join(fg_techs)}")
