"""Shared manifest loading, cached ``--version`` probing, and version comparison for native binaries.

Used by both ``capture/presentmon_bridge.py`` and ``capture/overlay_client.py`` to avoid
duplicating release manifest parsing, subprocess version probing, and status comparison logic.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any, Callable


CREATE_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if sys.platform == "win32" else 0

_VERSION_CACHE_LOCK = threading.Lock()
_VERSION_CACHE: dict[tuple[str, int, int, str], str | None] = {}

_SEMVER_TAIL_RX = re.compile(r"(?:^|\s)(v?\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)$")


def load_release_manifest(manifest_path: Path) -> dict[str, Any] | None:
    """Read a JSON release manifest dict, returning ``None`` if absent or unreadable."""
    path = Path(manifest_path)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def normalize_version_token(raw: str | None, *, parse_json_and_semver: bool = False) -> str | None:
    """Normalize a raw ``--version`` stdout string or manifest tag into a clean version token."""
    text = str(raw or "").strip()
    if not text:
        return None
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if not first_line:
        return None
    if parse_json_and_semver:
        if first_line.startswith("{"):
            try:
                obj = json.loads(first_line)
                if isinstance(obj, dict) and obj.get("version"):
                    first_line = str(obj["version"]).strip()
            except json.JSONDecodeError:
                pass
        if first_line.lower() == "dev":
            return "dev"
        m = _SEMVER_TAIL_RX.search(first_line)
        if m:
            tok = m.group(1)
            return tok if tok.lower().startswith("v") else f"v{tok}"
    return first_line


def query_binary_version(
    exe_path: Path,
    *,
    timeout_s: float = 1.5,
    normalizer: Callable[[str | None], str | None] | None = None,
    cache_namespace: str = "default",
) -> str | None:
    """Run ``<exe_path> --version`` and cache the normalized result by ``(path, mtime_ns, size)``."""
    try:
        resolved = Path(exe_path).resolve()
        st = resolved.stat()
    except OSError:
        return None
    if st.st_size < 1024:
        return None

    cache_key = (str(resolved), int(st.st_mtime_ns), int(st.st_size), cache_namespace)
    with _VERSION_CACHE_LOCK:
        if cache_key in _VERSION_CACHE:
            return _VERSION_CACHE[cache_key]

    ver: str | None = None
    try:
        proc = subprocess.run(
            [str(resolved), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode == 0:
            norm_fn = normalizer or normalize_version_token
            ver = norm_fn(proc.stdout)
    except Exception:
        ver = None

    with _VERSION_CACHE_LOCK:
        if len(_VERSION_CACHE) > 64:
            _VERSION_CACHE.clear()
        _VERSION_CACHE[cache_key] = ver
    return ver


def compare_binary_version(
    installed: str | None,
    expected: str | None,
    *,
    exists: bool,
    normalizer: Callable[[str | None], str | None] | None = None,
) -> dict[str, Any]:
    """Compare an installed binary version against its expected manifest tag."""
    norm_fn = normalizer or normalize_version_token
    exp = norm_fn(expected)
    if not exists:
        return {
            "status": "missing",
            "installed_version": None,
            "expected_version": exp,
            "summary": "Not installed — run install.ps1",
        }
    inst = norm_fn(installed)
    if inst is None:
        return {
            "status": "unknown",
            "installed_version": None,
            "expected_version": exp,
            "summary": "Ready",
        }
    if inst.lower() == "dev":
        return {
            "status": "dev",
            "installed_version": inst,
            "expected_version": exp,
            "summary": f"Ready (dev; release {exp})" if exp else "Ready (dev)",
        }
    if exp and inst != exp:
        return {
            "status": "outdated",
            "installed_version": inst,
            "expected_version": exp,
            "summary": f"Outdated ({inst} -> {exp}) — re-run install.ps1",
        }
    return {
        "status": "matching",
        "installed_version": inst,
        "expected_version": exp,
        "summary": f"Ready ({inst})",
    }
