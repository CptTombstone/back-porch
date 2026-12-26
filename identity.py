"""Local author persona, instance identity, and RFC 9562 UUIDv7 generation helpers."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
import uuid

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SETTINGS_PATH = BASE_DIR / "lab_settings.json"

_UUID7_LOCK = threading.Lock()
_SETTINGS_LOCK = threading.Lock()
_LAST_TS_MS: int = -1
_LAST_RAND_A: int = 0


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format (second precision)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_timestamp_utc(value: str | None) -> datetime | None:
    """Parse ISO-8601 or SQLite `YYYY-MM-DD HH:MM:SS` timestamps into timezone-aware UTC datetime."""
    raw = str(value or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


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


def canonicalize_uuid(value: str | None) -> str | None:
    """Parse and return a canonical lowercase hyphenated UUID string, or None if invalid."""
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return str(uuid.UUID(raw))
    except (ValueError, AttributeError, TypeError):
        return None


def is_valid_uuid(value: str | None) -> bool:
    """Return True if `value` parses as a valid UUID string."""
    return canonicalize_uuid(value) is not None


def sort_hardware_local_first(
    items: Sequence[Mapping[str, Any]],
    local_author_id: str | None,
) -> list[dict[str, Any]]:
    """Sort Tier 2 hardware rows with local-owner rows first (preserving descending ID within each group)."""
    local_id = str(local_author_id or "").strip()

    def _key(row: Mapping[str, Any]) -> tuple[int, int]:
        aid = str(row.get("author_id") or "").strip()
        is_remote = 1 if (local_id and aid and aid != local_id) else 0
        return (is_remote, -int(row.get("id") or 0))

    return sorted([dict(r) for r in items], key=_key)


def format_hardware_owner_label(
    base_label: str,
    item: Mapping[str, Any],
    local_author_id: str | None,
) -> str:
    """Append `(<Author Name>)` to hardware dropdown labels when owned by a remote author."""
    local_id = str(local_author_id or "").strip()
    aid = str(item.get("author_id") or "").strip()
    if local_id and aid and aid != local_id:
        owner = str(item.get("author_name") or "").strip() or "Imported"
        return f"{base_label} ({owner})"
    return base_label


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


def _read_settings_dict_strict(path: Path) -> tuple[dict[str, Any], bool]:
    """Read settings JSON dict; returns `(data, parse_ok)` so corrupt non-empty files are never wiped."""
    if not path.is_file():
        return {}, True
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError:
        return {}, False
    if not raw_text.strip():
        return {}, True
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            return dict(parsed), True
        return {}, False
    except Exception:
        return {}, False


def read_settings_file(settings_path: Path | str | None = None) -> dict[str, Any]:
    """Safely read `lab_settings.json` as a dict (empty dict if missing or unreadable)."""
    path = resolve_settings_path(settings_path)
    with _SETTINGS_LOCK:
        data, _ok = _read_settings_dict_strict(path)
        return data


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Write JSON atomically via temp file in `path.parent` + `os.replace()`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(data), indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def update_settings_file(
    updates: Mapping[str, Any] | Callable[[dict[str, Any]], Mapping[str, Any]],
    settings_path: Path | str | None = None,
) -> dict[str, Any]:
    """Thread-safe atomic read-merge-write update to `lab_settings.json`, preserving unknown keys."""
    path = resolve_settings_path(settings_path)
    with _SETTINGS_LOCK:
        existing, parse_ok = _read_settings_dict_strict(path)
        if not parse_ok:
            raise ValueError(f"Refusing to overwrite unreadable/corrupt settings file: {path}")
        if callable(updates):
            merged = dict(updates(dict(existing)))
        else:
            merged = {**existing, **dict(updates)}
        _atomic_write_json(path, merged)
        return merged


def load_or_create_local_author(
    settings_path: Path | str | None = None,
    *,
    persist: bool = True,
) -> tuple[str, str]:
    """Load `(author_id, author_name)` from `lab_settings.json`, generating defaults once if missing.

    Non-destructive: preserves all existing keys in `lab_settings.json` and refuses to overwrite
    a corrupt non-empty settings file.
    """
    path = resolve_settings_path(settings_path)
    with _SETTINGS_LOCK:
        data, parse_ok = _read_settings_dict_strict(path)
        dirty = False

        raw_id_orig = str(data.get("author_id") or "").strip()
        canon_id = canonicalize_uuid(raw_id_orig)
        if canon_id is None:
            canon_id = generate_uuid4()
            data["author_id"] = canon_id
            dirty = True
        elif canon_id != raw_id_orig:
            data["author_id"] = canon_id
            dirty = True

        raw_name = str(data.get("author_name") or "").strip()
        if not raw_name:
            raw_name = default_author_name()
            data["author_name"] = raw_name
            dirty = True

        if dirty and persist and parse_ok:
            try:
                _atomic_write_json(path, data)
            except OSError:
                pass

        return canon_id, raw_name


def save_local_author(
    author_name: str,
    *,
    author_id: str | None = None,
    settings_path: Path | str | None = None,
) -> tuple[str, str]:
    """Persist updated `author_name` (and existing or explicit `author_id`) to `lab_settings.json`."""
    path = resolve_settings_path(settings_path)
    with _SETTINGS_LOCK:
        data, parse_ok = _read_settings_dict_strict(path)
        if not parse_ok:
            raise ValueError(f"Refusing to overwrite unreadable/corrupt settings file: {path}")

        if author_id is not None:
            clean_id = canonicalize_uuid(author_id)
            if clean_id is None:
                raise ValueError(f"Invalid author_id UUID: {author_id!r}")
        else:
            existing_id = canonicalize_uuid(str(data.get("author_id") or ""))
            clean_id = existing_id if existing_id is not None else generate_uuid4()

        clean_name = str(author_name or "").strip() or default_author_name()
        data["author_id"] = clean_id
        data["author_name"] = clean_name
        _atomic_write_json(path, data)
        return clean_id, clean_name
