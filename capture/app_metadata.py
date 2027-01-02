"""Win32 executable display-name and version metadata extractor (zero external dependencies).

Uses Windows `version.dll` (`GetFileVersionInfoSizeW`, `GetFileVersionInfoW`, `VerQueryValueW`)
via `ctypes` to extract friendly application display names (`ProductName` -> `FileDescription`
-> humanized filename stem) and version strings (`ProductVersion` / `FileVersion`).
Degrades gracefully to the filename stem when the path is missing, inaccessible, non-Windows,
or lacks embedded version resources.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import ctypes
from ctypes import wintypes
from pathlib import Path
import re
import sys
from typing import Any


# Generic/placeholder values that should never override a real description or exe stem
_GENERIC_APP_NAMES: frozenset[str] = frozenset(
    {
        "application",
        "app",
        "default",
        "executable",
        "game",
        "main",
        "none",
        "n/a",
        "product",
        "productname",
        "todo",
        "unknown",
        "unrealengine",
        "unreal engine",
        "unityplayer",
        "unity player",
        "bootstrap",
        "launcher",
        "microsoft® windows® operating system",
        "microsoft windows operating system",
    }
)

_UNREAL_SUFFIX_RE = re.compile(r"([_-]win(?:64|32))?[_-](shipping|development|test)$", re.IGNORECASE)
_VERSION_ZERO_RE = re.compile(r"^[0.,\s]+$")
_DEFAULT_CODEPAGES: tuple[str, ...] = ("040904B0", "040904E4", "000004B0")


def _clean_text(raw: Any) -> str:
    if raw is None:
        return ""
    # Strip embedded NULs and normalize whitespace
    s = str(raw).replace("\x00", " ").strip()
    return re.sub(r"\s+", " ", s)


def _is_usable_display_name(value: str, exe_name: str) -> bool:
    clean = _clean_text(value)
    if not clean:
        return False
    if clean.startswith("<") and clean.endswith(">"):
        return False
    low = clean.lower()
    if low in _GENERIC_APP_NAMES:
        return False
    # Reject raw placeholder tokens like "TODO: <Product name>"
    if low.startswith("todo:") or low.startswith("todo "):
        return False
    # Reject bare ".exe" copies so we fall through to a better field if one exists
    if exe_name and low == Path(exe_name).name.lower():
        return False
    return True


def _clean_version(raw: Any) -> str | None:
    s = _clean_text(raw)
    if not s:
        return None
    # Normalize comma-separated Win32 versions like "1, 0, 2, 0" -> "1.0.2.0"
    if "," in s and "." not in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if parts and all(p.isdigit() for p in parts):
            s = ".".join(parts)
    if _VERSION_ZERO_RE.match(s):
        return None
    return s


def humanize_exe_stem(exe_name: str) -> str:
    """Convert an executable filename into a clean display stem without mangling acronyms/short names.

    Examples:
    - ``hl2.exe`` -> ``"hl2"``
    - ``DS2.exe`` -> ``"DS2"``
    - ``NewGame.exe`` -> ``"NewGame"``
    - ``cyberpunk_2077.exe`` -> ``"Cyberpunk 2077"``
    - ``StarWarsOutlaws-Win64-Shipping.exe`` -> ``"StarWarsOutlaws"``
    """
    clean_name = Path(str(exe_name or "").strip()).name
    if not clean_name:
        return "Unknown App"
    stem = Path(clean_name).stem or clean_name
    stripped = _UNREAL_SUFFIX_RE.sub("", stem).strip(" _-")
    if stripped:
        stem = stripped
    if "_" in stem or "-" in stem:
        words = [w for w in re.split(r"[_-]+", stem) if w]
        if words:
            joined = " ".join(words)
            # Title-case only if the stem was entirely lowercase (preserves acronyms like "DX12" / "SC")
            if joined == joined.lower():
                return " ".join(w.capitalize() if not w.isdigit() else w for w in words)
            return joined
    return stem


def _read_win32_version_strings(exe_path: str) -> dict[str, str]:
    """Read `ProductName`, `FileDescription`, `ProductVersion`, `FileVersion` via Win32 `version.dll`."""
    if sys.platform != "win32" or not exe_path:
        return {}
    path_obj = Path(exe_path)
    if not path_obj.is_file():
        return {}

    try:
        version_dll = ctypes.WinDLL("version", use_last_error=False)
        version_dll.GetFileVersionInfoSizeW.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD))
        version_dll.GetFileVersionInfoSizeW.restype = wintypes.DWORD
        version_dll.GetFileVersionInfoW.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
        )
        version_dll.GetFileVersionInfoW.restype = wintypes.BOOL
        version_dll.VerQueryValueW.argtypes = (
            wintypes.LPCVOID,
            wintypes.LPCWSTR,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(wintypes.UINT),
        )
        version_dll.VerQueryValueW.restype = wintypes.BOOL

        dummy = wintypes.DWORD(0)
        size = int(version_dll.GetFileVersionInfoSizeW(str(path_obj), ctypes.byref(dummy)))
        if size <= 0:
            return {}

        buf = ctypes.create_string_buffer(size)
        if not version_dll.GetFileVersionInfoW(str(path_obj), 0, size, buf):
            return {}

        # Discover declared language/codepage translation pairs first
        codepages: list[str] = []
        trans_ptr = ctypes.c_void_p()
        trans_len = wintypes.UINT(0)
        if (
            version_dll.VerQueryValueW(buf, r"\VarFileInfo\Translation", ctypes.byref(trans_ptr), ctypes.byref(trans_len))
            and trans_ptr.value
            and trans_len.value >= 4
        ):
            n_pairs = min(int(trans_len.value) // 4, 8)
            raw_words = (wintypes.WORD * (n_pairs * 2)).from_address(trans_ptr.value)
            for idx in range(n_pairs):
                lang = int(raw_words[idx * 2])
                cp = int(raw_words[idx * 2 + 1])
                codepages.append(f"{lang:04X}{cp:04X}")

        for fallback_cp in _DEFAULT_CODEPAGES:
            if fallback_cp not in codepages:
                codepages.append(fallback_cp)

        result: dict[str, str] = {}
        fields = ("ProductName", "FileDescription", "ProductVersion", "FileVersion")
        for field_name in fields:
            for cp in codepages:
                sub_block = f"\\StringFileInfo\\{cp}\\{field_name}"
                val_ptr = ctypes.c_void_p()
                val_len = wintypes.UINT(0)
                ok = version_dll.VerQueryValueW(buf, sub_block, ctypes.byref(val_ptr), ctypes.byref(val_len))
                if ok and val_ptr.value and val_len.value > 0:
                    text = _clean_text(ctypes.wstring_at(val_ptr.value, int(val_len.value)))
                    if text:
                        result[field_name] = text
                        break
        return result
    except Exception:
        return {}


def extract_exe_metadata(
    exe_path: str | None,
    exe_name: str,
    *,
    version_reader: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract canonical executable lookup key, friendly display name, and optional version string.

    Priority order for ``display_name``:
    1. Clean, non-generic Win32 ``ProductName``
    2. Clean, non-generic Win32 ``FileDescription``
    3. Humanized stem of ``exe_name`` (e.g. ``hl2.exe`` -> ``"Half-Life 2"`` if present in
       version info, else ``"hl2"``)

    Returns ``{"exe_name": str, "display_name": str, "app_version": str | None}``.
    Never raises.
    """
    clean_exe = Path(str(exe_name or "").strip()).name
    if not clean_exe and exe_path:
        clean_exe = Path(str(exe_path).strip()).name

    raw_info: Mapping[str, Any] = {}
    if exe_path and str(exe_path).strip():
        reader = version_reader or _read_win32_version_strings
        try:
            loaded = reader(str(exe_path).strip())
            if isinstance(loaded, Mapping):
                raw_info = loaded
        except Exception:
            raw_info = {}

    prod_name = _clean_text(raw_info.get("ProductName"))
    file_desc = _clean_text(raw_info.get("FileDescription"))
    if _is_usable_display_name(prod_name, clean_exe):
        display_name = prod_name
    elif _is_usable_display_name(file_desc, clean_exe):
        display_name = file_desc
    else:
        display_name = humanize_exe_stem(clean_exe)

    app_version = _clean_version(raw_info.get("ProductVersion")) or _clean_version(raw_info.get("FileVersion"))
    return {
        "exe_name": clean_exe,
        "display_name": display_name,
        "app_version": app_version,
    }
