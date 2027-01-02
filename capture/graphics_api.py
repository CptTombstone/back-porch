"""Zero-injection Graphics API & translation-layer detector (`DXVK`, `VKD3D-Proton`, `D3D12`, `D3D11`, `D3D9`, `Vulkan`, `OpenGL`).

Design invariants:
- Strictly read-only: uses Win32 `CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid)`
  with zero DLL injection, zero process memory reads, and zero handle leaks.
- `classify_graphics_api()` is 100% pure and unit-testable with zero OS coupling.
- Reads Win32 file version metadata ONLY for local (non-System32 / non-SysWOW64) graphics wrapper DLLs
  so live probing completes in < 5 ms.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes
from ctypes import wintypes
from pathlib import Path
import sys
from typing import Any

from capture.app_metadata import _read_win32_version_strings


_LOCAL_WRAPPER_DLLS: frozenset[str] = frozenset(
    {
        "d3d8.dll",
        "d3d9.dll",
        "d3d10.dll",
        "d3d10core.dll",
        "d3d11.dll",
        "d3d12.dll",
        "d3d12core.dll",
        "dxgi.dll",
        "opengl32.dll",
    }
)

_DXVK_API_BY_DLL: tuple[tuple[str, str], ...] = (
    ("d3d11.dll", "D3D11"),
    ("d3d10core.dll", "D3D10"),
    ("d3d10.dll", "D3D10"),
    ("d3d9.dll", "D3D9"),
    ("d3d8.dll", "D3D8"),
    ("dxgi.dll", "DXGI"),
)

_SYSTEM_DIR_MARKERS: tuple[str, ...] = (
    "\\windows\\system32\\",
    "\\windows\\syswow64\\",
    "/windows/system32/",
    "/windows/syswow64/",
)


def _is_system_dll_path(path: str | None) -> bool:
    norm = str(path or "").strip().lower().replace("/", "\\")
    if not norm:
        return True
    return any(marker in norm for marker in ("\\windows\\system32\\", "\\windows\\syswow64\\"))


def _normalize_pm_runtime(pm_runtime: str | None) -> str | None:
    raw = str(pm_runtime or "").strip()
    if not raw:
        return None
    low = raw.lower()
    if low in ("other", "unknown", "na", "n/a"):
        return None
    if "d3d12" in low or "dx12" in low:
        return "D3D12"
    if "d3d11" in low or "dx11" in low:
        return "D3D11"
    if "d3d10" in low or "dx10" in low:
        return "D3D10"
    if "d3d9" in low or "dx9" in low:
        return "D3D9"
    if "vulkan" in low:
        return "Vulkan"
    if "opengl" in low or low == "gl":
        return "OpenGL"
    if "dxgi" in low:
        return "DXGI"
    return raw


def _meta_blob(mod: Mapping[str, Any]) -> str:
    parts = [
        str(mod.get("product_name") or ""),
        str(mod.get("file_description") or ""),
        str(mod.get("name") or ""),
    ]
    return " ".join(parts).lower()


def classify_graphics_api(
    loaded_modules: Sequence[Mapping[str, Any]],
    *,
    pm_runtime: str | None = None,
) -> dict[str, Any]:
    """Classify effective Graphics API and translation layers from a process's loaded module list.

    Each module entry may contain:
    ``{"name": str, "path": str, "product_name": str | None, "file_description": str | None}``.

    Returns:
    ``{"graphics_api": str | None, "underlying_runtime": str | None,
       "translation_layer": str | None, "wrappers": list[str]}``.
    """
    norm_pm = _normalize_pm_runtime(pm_runtime)
    by_name: dict[str, list[dict[str, Any]]] = {}
    all_mods: list[dict[str, Any]] = []
    for raw in loaded_modules or ():
        if not isinstance(raw, Mapping):
            continue
        raw_name = str(raw.get("name") or "").strip()
        raw_path = str(raw.get("path") or "").strip()
        if not raw_name and raw_path:
            raw_name = Path(raw_path).name
        low_name = Path(raw_name).name.lower()
        if not low_name:
            continue
        entry = {
            "name": low_name,
            "path": raw_path,
            "is_local": not _is_system_dll_path(raw_path),
            "product_name": str(raw.get("product_name") or "").strip() or None,
            "file_description": str(raw.get("file_description") or "").strip() or None,
        }
        by_name.setdefault(low_name, []).append(entry)
        all_mods.append(entry)

    has_vulkan = "vulkan-1.dll" in by_name
    wrappers: list[str] = []

    def _add_wrapper(label: str) -> None:
        if label not in wrappers:
            wrappers.append(label)

    # Scan for recognized wrappers & translation layers across local modules
    dxvk_local_dlls: set[str] = set()
    vkd3d_local = False
    for m in all_mods:
        name = m["name"]
        blob = _meta_blob(m)
        if m["is_local"] and name in _LOCAL_WRAPPER_DLLS:
            if "dxvk" in blob:
                dxvk_local_dlls.add(name)
                _add_wrapper("DXVK")
            if "vkd3d" in blob:
                vkd3d_local = True
                _add_wrapper("VKD3D-Proton")
        if "special k" in blob or "specialk" in name:
            _add_wrapper("Special K")
        if "optiscaler" in blob or "optiscaler" in name:
            _add_wrapper("OptiScaler")

    # 1. DXVK translation layer (local d3d9/d3d10/d3d11/d3d8/dxgi wrapper + Vulkan)
    if dxvk_local_dlls and has_vulkan:
        source_api = None
        for dll_key, api_lbl in _DXVK_API_BY_DLL:
            if dll_key in dxvk_local_dlls:
                if dll_key == "dxgi.dll":
                    # If only dxgi.dll carried DXVK metadata, infer frontend from loaded D3D DLL
                    if "d3d11.dll" in by_name:
                        source_api = "D3D11"
                    elif "d3d10core.dll" in by_name or "d3d10.dll" in by_name:
                        source_api = "D3D10"
                    else:
                        source_api = "DXGI"
                else:
                    source_api = api_lbl
                break
        if source_api:
            return {
                "graphics_api": f"DXVK ({source_api} → Vulkan)",
                "underlying_runtime": "Vulkan",
                "translation_layer": "DXVK",
                "wrappers": wrappers,
            }

    # 2. VKD3D-Proton translation layer (local d3d12/d3d12core + Vulkan)
    if vkd3d_local and has_vulkan:
        return {
            "graphics_api": "VKD3D-Proton (D3D12 → Vulkan)",
            "underlying_runtime": "Vulkan",
            "translation_layer": "VKD3D-Proton",
            "wrappers": wrappers,
        }

    # 3. Native Graphics API priority (cross-referenced with PresentMon runtime)
    has_d3d12 = "d3d12core.dll" in by_name or "d3d12.dll" in by_name
    has_d3d11 = "d3d11.dll" in by_name
    has_d3d10 = "d3d10core.dll" in by_name or "d3d10.dll" in by_name
    has_d3d9 = "d3d9.dll" in by_name
    has_opengl = "opengl32.dll" in by_name

    if norm_pm == "Vulkan" and has_vulkan:
        api = "Vulkan"
    elif norm_pm == "OpenGL" and has_opengl:
        api = "OpenGL"
    elif has_d3d12 and norm_pm in (None, "DXGI", "D3D12"):
        api = "D3D12"
    elif has_vulkan and not has_d3d12 and not has_d3d11:
        api = "Vulkan"
    elif has_d3d11 and norm_pm in (None, "DXGI", "D3D11"):
        api = "D3D11"
    elif has_d3d10 and norm_pm in (None, "DXGI", "D3D10"):
        api = "D3D10"
    elif has_d3d9 and norm_pm in (None, "DXGI", "D3D9"):
        api = "D3D9"
    elif has_opengl and not (has_d3d12 or has_d3d11 or has_d3d9 or has_vulkan):
        api = "OpenGL"
    elif norm_pm:
        api = norm_pm
    elif has_d3d12:
        api = "D3D12"
    elif has_vulkan:
        api = "Vulkan"
    elif has_d3d11:
        api = "D3D11"
    elif has_d3d9:
        api = "D3D9"
    elif has_opengl:
        api = "OpenGL"
    else:
        api = None

    return {
        "graphics_api": api,
        "underlying_runtime": api or norm_pm,
        "translation_layer": None,
        "wrappers": wrappers,
    }


def _snapshot_process_modules_win32(pid: int) -> list[dict[str, Any]]:
    """Read-only `CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid)` module enumeration."""
    if sys.platform != "win32" or pid <= 0:
        return []

    TH32CS_SNAPMODULE = 0x00000008
    TH32CS_SNAPMODULE32 = 0x00000010
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    ERROR_BAD_LENGTH = 24
    MAX_MODULE_NAME32 = 255
    MAX_PATH = 260

    class _MODULEENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("th32ModuleID", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("GlblcntUsage", wintypes.DWORD),
            ("ProccntUsage", wintypes.DWORD),
            ("modBaseAddr", ctypes.POINTER(ctypes.c_byte)),
            ("modBaseSize", wintypes.DWORD),
            ("hModule", wintypes.HMODULE),
            ("szModule", wintypes.WCHAR * (MAX_MODULE_NAME32 + 1)),
            ("szExePath", wintypes.WCHAR * MAX_PATH),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Module32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_MODULEENTRY32W))
        kernel32.Module32FirstW.restype = wintypes.BOOL
        kernel32.Module32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_MODULEENTRY32W))
        kernel32.Module32NextW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL

        snap = None
        for _ in range(3):
            snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, int(pid))
            if snap and snap != INVALID_HANDLE_VALUE:
                break
            err = ctypes.get_last_error()
            snap = None
            if err != ERROR_BAD_LENGTH:
                return []
        if not snap:
            return []

        modules: list[dict[str, Any]] = []
        try:
            me = _MODULEENTRY32W()
            me.dwSize = ctypes.sizeof(_MODULEENTRY32W)
            ok = kernel32.Module32FirstW(snap, ctypes.byref(me))
            while ok:
                mod_name = str(me.szModule or "").strip()
                mod_path = str(me.szExePath or "").strip()
                if mod_name:
                    low_name = mod_name.lower()
                    prod_name: str | None = None
                    file_desc: str | None = None
                    # Only inspect Win32 version strings on local non-System32 wrapper/graphics DLLs (< 5 ms total)
                    is_candidate_meta = (
                        (not _is_system_dll_path(mod_path))
                        and (
                            low_name in _LOCAL_WRAPPER_DLLS
                            or "specialk" in low_name
                            or "optiscaler" in low_name
                        )
                    )
                    if is_candidate_meta and mod_path:
                        ver_info = _read_win32_version_strings(mod_path)
                        prod_name = ver_info.get("ProductName") or None
                        file_desc = ver_info.get("FileDescription") or None
                    modules.append(
                        {
                            "name": mod_name,
                            "path": mod_path,
                            "product_name": prod_name,
                            "file_description": file_desc,
                        }
                    )
                ok = kernel32.Module32NextW(snap, ctypes.byref(me))
        finally:
            kernel32.CloseHandle(snap)
        return modules
    except Exception:
        return []


def detect_process_graphics_api(
    pid: int | None,
    *,
    pm_runtime: str | None = None,
) -> dict[str, Any]:
    """One-shot read-only graphics API & translation-layer probe for a live target PID.

    Fail-soft: never raises and never blocks capture arming/start.
    """
    modules: list[dict[str, Any]] = []
    if pid is not None and int(pid) > 0:
        modules = _snapshot_process_modules_win32(int(pid))
    return classify_graphics_api(modules, pm_runtime=pm_runtime)
