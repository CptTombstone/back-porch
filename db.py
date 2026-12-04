import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "latency_lab.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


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