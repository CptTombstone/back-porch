"""Local author persona, instance identity, and RFC 9562 UUIDv7 generation helpers."""
from __future__ import annotations

from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import threading
import time
import uuid

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SETTINGS_PATH = BASE_DIR / "lab_settings.json"

_UUID7_LOCK = threading.Lock()
_LAST_TS_MS: int = -1
_LAST_RAND_A: int = 0


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format (second precision)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def generate_uuid7() -> str:
    """Generate a dependency-free, thread-safe, monotonically ordered RFC 9562 UUIDv7.

    Layout (128 bits):
    - 48-bit big-endian Unix epoch timestamp in milliseconds (`time.time_ns() // 1_000_000`)
    - 4-bit version (`0b0111` = 7)
    - 12-bit monotonic counter/random sub-millisecond tie-breaker (`rand_a`)
    - 2-bit RFC 9562 variant (`0b10`)
    - 62-bit cryptographic random payload (`rand_b`, from `os.urandom(10)`)
    """
    global _LAST_TS_MS, _LAST_RAND_A

    rand_bytes = os.urandom(10)
    # Seed fresh milliseconds with an 11-bit random offset (0..2047) so >=2048 calls
    # within the same millisecond remain strictly monotonic without advancing ts_ms.
    rand_a_seed = ((rand_bytes[0] & 0x07) << 8) | rand_bytes[1]

    with _UUID7_LOCK:
        ts_ms = time.time_ns() // 1_000_000
        if ts_ms <= _LAST_TS_MS:
            ts_ms = _LAST_TS_MS
            rand_a = _LAST_RAND_A + 1
            if rand_a > 0x0FFF:
                ts_ms += 1
                rand_a = rand_a_seed
        else:
            rand_a = rand_a_seed
        _LAST_TS_MS = ts_ms
        _LAST_RAND_A = rand_a

    buf = bytearray(16)
    buf[0:6] = (ts_ms & 0xFFFFFFFFFFFF).to_bytes(6, "big")
    ver_rand_a = (0x7 << 12) | (rand_a & 0x0FFF)
    buf[6:8] = ver_rand_a.to_bytes(2, "big")
    buf[8:16] = rand_bytes[2:10]
    buf[8] = (buf[8] & 0x3F) | 0x80  # RFC 9562 variant 10xx
    return str(uuid.UUID(bytes=bytes(buf)))


def generate_uuid4() -> str:
    """Generate a canonical lowercase RFC 4122 UUIDv4 string."""
    return str(uuid.uuid4())


def is_valid_uuid(value: str | None) -> bool:
    """Return True if `value` parses as a valid UUID string."""
    raw = str(value or "").strip()
    if not raw:
        return False
    try:
        uuid.UUID(raw)
        return True
    except (ValueError, AttributeError, TypeError):
        return False


def default_author_name() -> str:
    """Return a safe default display name from the OS user or `'Local User'`."""
    for candidate in (
        _safe_getuser(),
        os.environ.get("USERNAME"),
        os.environ.get("USER"),
    ):
        clean = str(candidate or "").strip()
        if clean:
            return clean
    return "Local User"


def _safe_getuser() -> str:
    try:
        return str(getpass.getuser() or "").strip()
    except Exception:
        return ""


def resolve_settings_path(settings_path: Path | str | None = None) -> Path:
    """Resolve `lab_settings.json` path from explicit arg, env var, or workspace default."""
    if settings_path is not None:
        return Path(settings_path)
    for env_key in ("BACK_PORCH_SETTINGS", "LATENCY_LAB_SETTINGS"):
        raw = os.environ.get(env_key)
        if raw and raw.strip():
            return Path(raw.strip()).expanduser()
    return DEFAULT_SETTINGS_PATH


def _read_settings_dict(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return dict(parsed) if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _write_settings_dict(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")


def load_or_create_local_author(
    settings_path: Path | str | None = None,
    *,
    persist: bool = True,
) -> tuple[str, str]:
    """Load `(author_id, author_name)` from `lab_settings.json`, generating defaults once if missing.

    Non-destructive: preserves all existing keys in `lab_settings.json`.
    """
    path = resolve_settings_path(settings_path)
    data = _read_settings_dict(path)
    dirty = False

    raw_id = str(data.get("author_id") or "").strip()
    if not is_valid_uuid(raw_id):
        raw_id = generate_uuid4()
        data["author_id"] = raw_id
        dirty = True

    raw_name = str(data.get("author_name") or "").strip()
    if not raw_name:
        raw_name = default_author_name()
        data["author_name"] = raw_name
        dirty = True

    if dirty and persist:
        try:
            _write_settings_dict(path, data)
        except OSError:
            pass

    return raw_id, raw_name


def save_local_author(
    author_name: str,
    *,
    author_id: str | None = None,
    settings_path: Path | str | None = None,
) -> tuple[str, str]:
    """Persist updated `author_name` (and existing or explicit `author_id`) to `lab_settings.json`."""
    path = resolve_settings_path(settings_path)
    data = _read_settings_dict(path)

    if author_id is not None:
        clean_id = str(author_id).strip()
        if not is_valid_uuid(clean_id):
            raise ValueError(f"Invalid author_id UUID: {author_id!r}")
    else:
        existing_id = str(data.get("author_id") or "").strip()
        clean_id = existing_id if is_valid_uuid(existing_id) else generate_uuid4()

    clean_name = str(author_name or "").strip() or default_author_name()
    data["author_id"] = clean_id
    data["author_name"] = clean_name
    _write_settings_dict(path, data)
    return clean_id, clean_name
