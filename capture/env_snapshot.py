"""Fail-soft, non-blocking local host environment sniffer for sat_run_environment.

Captures observed runtime metadata (GPU name, GPU driver version, CPU name, OS build,
active display resolution & refresh rate) during live captures without delaying or
blocking PresentMon Bridge triggering or OSLTT bursts.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import platform
import subprocess
import sys
import threading
import time
from typing import Any

from capture.display_matcher import query_window_display_info


_STATIC_CACHE_TTL_S: float = 60.0
_CACHE_LOCK = threading.Lock()
_STATIC_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


def clear_host_environment_cache() -> None:
    """Clear the cached static hardware/OS snapshot (useful for tests or after driver changes)."""
    with _CACHE_LOCK:
        _STATIC_CACHE["ts"] = 0.0
        _STATIC_CACHE["data"] = None


def _subprocess_no_window_kwargs() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _probe_os_version() -> str | None:
    """Detect OS version + exact Windows build/UBR quickly via stdlib/registry."""
    try:
        if sys.platform == "win32":
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Windows NT\CurrentVersion",
            ) as key:
                def _reg(name: str) -> Any:
                    try:
                        val, _ = winreg.QueryValueEx(key, name)
                        return val
                    except OSError:
                        return None

                prod = str(_reg("ProductName") or "Windows").strip()
                build_raw = _reg("CurrentBuildNumber") or _reg("CurrentBuild")
                ubr_raw = _reg("UBR")
                disp_ver = str(_reg("DisplayVersion") or "").strip()

                build_num: int | None = None
                if build_raw not in (None, ""):
                    try:
                        build_num = int(str(build_raw).strip())
                    except ValueError:
                        build_num = None
                if build_num is not None and build_num >= 22000 and "Windows 10" in prod:
                    prod = prod.replace("Windows 10", "Windows 11")

                build_str = ""
                if build_num is not None:
                    ubr_num: int | None = None
                    if ubr_raw not in (None, ""):
                        try:
                            ubr_num = int(str(ubr_raw).strip())
                        except (TypeError, ValueError):
                            ubr_num = None
                    build_str = f"{build_num}.{ubr_num}" if ubr_num is not None else str(build_num)

                bits = [prod]
                if disp_ver:
                    bits.append(disp_ver)
                if build_str:
                    bits.append(build_str)
                return " ".join(bits).strip() or None
    except Exception:
        pass

    try:
        if sys.platform == "win32" and hasattr(sys, "getwindowsversion"):
            wv = sys.getwindowsversion()
            win_gen = "Windows 11" if wv.build >= 22000 else f"Windows {wv.major}"
            return f"{win_gen} {wv.build}"
    except Exception:
        pass

    try:
        txt = platform.platform(terse=True).strip()
        return txt or None
    except Exception:
        return None


def _probe_cpu_name() -> str | None:
    """Detect CPU marketing name quickly via Windows registry with platform fallback."""
    try:
        if sys.platform == "win32":
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                cleaned = " ".join(str(val or "").split())
                if cleaned:
                    return cleaned
    except Exception:
        pass

    try:
        proc = " ".join(str(platform.processor() or "").split())
        return proc or None
    except Exception:
        return None


def _probe_gpu_nvidia_smi(timeout_s: float = 1.5) -> tuple[str | None, str | None]:
    """Fast GPU name & driver version probe via nvidia-smi (zero console flash on Windows)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            **_subprocess_no_window_kwargs(),
        )
        if proc.returncode != 0 or not proc.stdout:
            return None, None
        first_line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
        if not first_line:
            return None, None
        parts = [p.strip() for p in first_line.split(",", 1)]
        gpu_name = parts[0] if parts and parts[0] else None
        drv_ver = parts[1] if len(parts) > 1 and parts[1] else None
        return gpu_name, drv_ver
    except Exception:
        return None, None


def _probe_gpu_windows_registry() -> tuple[str | None, str | None]:
    """Fail-soft fallback for non-NVIDIA GPUs via Windows display class registry (zero subprocess)."""
    if sys.platform != "win32":
        return None, None
    try:
        import winreg  # type: ignore[import-not-found]

        base_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base_path) as root:
            idx = 0
            best: tuple[str | None, str | None] = (None, None)
            while idx < 16:
                try:
                    sub_name = winreg.EnumKey(root, idx)
                except OSError:
                    break
                idx += 1
                if not sub_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub_name) as sub:
                        desc, _ = winreg.QueryValueEx(sub, "DriverDesc")
                        drv, _ = winreg.QueryValueEx(sub, "DriverVersion")
                        desc_s = str(desc or "").strip()
                        drv_s = str(drv or "").strip()
                        if not desc_s:
                            continue
                        low = desc_s.lower()
                        # Prefer discrete/main GPU over basic/virtual adapters
                        if any(skip in low for skip in ("microsoft basic", "virtual", "parsec", "idd")):
                            if best == (None, None):
                                best = (desc_s, drv_s or None)
                            continue
                        return desc_s, drv_s or None
                except OSError:
                    continue
            return best
    except Exception:
        return None, None


def _probe_gpu_info() -> tuple[str | None, str | None]:
    name, drv = _probe_gpu_nvidia_smi()
    if name or drv:
        return name, drv
    return _probe_gpu_windows_registry()


def _probe_active_display() -> tuple[str | None, str | None, float | None]:
    """Instant active primary display (name, resolution 'WxH', refresh_hz) via Windows EnumDisplaySettingsW."""
    if sys.platform != "win32":
        return None, None, None
    try:
        ENUM_CURRENT_SETTINGS = -1
        CCHDEVICENAME = 32
        CCHFORMNAME = 32

        class _DEVMODEW(ctypes.Structure):
            _fields_ = [
                ("dmDeviceName", wintypes.WCHAR * CCHDEVICENAME),
                ("dmSpecVersion", wintypes.WORD),
                ("dmDriverVersion", wintypes.WORD),
                ("dmSize", wintypes.WORD),
                ("dmDriverExtra", wintypes.WORD),
                ("dmFields", wintypes.DWORD),
                ("dmPositionX", wintypes.LONG),
                ("dmPositionY", wintypes.LONG),
                ("dmDisplayOrientation", wintypes.DWORD),
                ("dmDisplayFixedOutput", wintypes.DWORD),
                ("dmColor", wintypes.SHORT),
                ("dmDuplex", wintypes.SHORT),
                ("dmYResolution", wintypes.SHORT),
                ("dmTTOption", wintypes.SHORT),
                ("dmCollate", wintypes.SHORT),
                ("dmFormName", wintypes.WCHAR * CCHFORMNAME),
                ("dmLogPixels", wintypes.WORD),
                ("dmBitsPerPel", wintypes.DWORD),
                ("dmPelsWidth", wintypes.DWORD),
                ("dmPelsHeight", wintypes.DWORD),
                ("dmDisplayFlags", wintypes.DWORD),
                ("dmDisplayFrequency", wintypes.DWORD),
                ("dmICMMethod", wintypes.DWORD),
                ("dmICMIntent", wintypes.DWORD),
                ("dmMediaType", wintypes.DWORD),
                ("dmDitherType", wintypes.DWORD),
                ("dmReserved1", wintypes.DWORD),
                ("dmReserved2", wintypes.DWORD),
                ("dmPanningWidth", wintypes.DWORD),
                ("dmPanningHeight", wintypes.DWORD),
            ]

        dm = _DEVMODEW()
        dm.dmSize = ctypes.sizeof(_DEVMODEW)
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.EnumDisplaySettingsW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(_DEVMODEW))
        user32.EnumDisplaySettingsW.restype = wintypes.BOOL
        ok = user32.EnumDisplaySettingsW(None, ENUM_CURRENT_SETTINGS, ctypes.byref(dm))
        if not ok:
            return None, None, None
        w = int(dm.dmPelsWidth or 0)
        h = int(dm.dmPelsHeight or 0)
        hz = float(dm.dmDisplayFrequency or 0)
        res_str = f"{w}x{h}" if (w > 0 and h > 0) else None
        hz_val = hz if hz > 0 else None
        disp_name = str(dm.dmDeviceName or "").strip() or None
        return disp_name, res_str, hz_val
    except Exception:
        return None, None, None


def _get_static_host_info(*, use_cache: bool = True) -> dict[str, str | None]:
    now = time.monotonic()
    if use_cache:
        with _CACHE_LOCK:
            cached = _STATIC_CACHE.get("data")
            if isinstance(cached, dict) and (now - float(_STATIC_CACHE.get("ts") or 0.0)) < _STATIC_CACHE_TTL_S:
                return dict(cached)

    gpu_name, gpu_driver = _probe_gpu_info()
    data: dict[str, str | None] = {
        "gpu_name": gpu_name,
        "gpu_driver_version": gpu_driver,
        "cpu_name": _probe_cpu_name(),
        "os_version": _probe_os_version(),
    }
    with _CACHE_LOCK:
        _STATIC_CACHE["ts"] = time.monotonic()
        _STATIC_CACHE["data"] = dict(data)
    return data


def _probe_active_display_full(
    *,
    hwnd: int | None = None,
    window_display_info: dict[str, Any] | None = None,
) -> tuple[str | None, str | None, str | None, float | None]:
    """Probe `(display_name, display_friendly_name, resolution, refresh_hz)` via target window EDID or primary display."""
    disp_name: str | None = None
    disp_friendly: str | None = None
    disp_res: str | None = None
    disp_hz: float | None = None

    wdi = (
        window_display_info
        if isinstance(window_display_info, dict) and window_display_info
        else query_window_display_info(hwnd)
    )
    if isinstance(wdi, dict) and wdi:
        disp_friendly = str(wdi.get("friendly_device_name") or "").strip() or None
        disp_name = disp_friendly or (str(wdi.get("gdi_device_name") or "").strip() or None)
        disp_res = str(wdi.get("resolution") or "").strip() or None
        raw_hz = wdi.get("refresh_hz")
        if raw_hz is not None and float(raw_hz) > 0:
            disp_hz = float(raw_hz)
    return disp_name, disp_friendly, disp_res, disp_hz


def capture_host_environment(
    *,
    capture_source: str | None = None,
    use_cache: bool = True,
    hwnd: int | None = None,
    window_display_info: dict[str, Any] | None = None,
    graphics_api: str | None = None,
) -> dict[str, Any]:
    """Capture a fail-soft snapshot of the local host runtime environment for ``sat_run_environment``.

    Static host details (CPU/GPU/driver/OS) are cached briefly so live capture triggers are never
    delayed, while active display resolution, refresh rate, and EDID friendly monitor name are
    probed from the target window's monitor (`MonitorFromWindow` -> `QueryDisplayConfig`).
    Never raises.
    """
    try:
        static_info = _get_static_host_info(use_cache=use_cache)
    except Exception:
        static_info = {"gpu_name": None, "gpu_driver_version": None, "cpu_name": None, "os_version": None}

    disp_name: str | None = None
    disp_friendly: str | None = None
    disp_res: str | None = None
    disp_hz: float | None = None

    # Use explicit pre-captured window_display_info when supplied; otherwise probe via active display stack
    if isinstance(window_display_info, dict) and window_display_info:
        try:
            disp_name, disp_friendly, disp_res, disp_hz = _probe_active_display_full(
                hwnd=hwnd,
                window_display_info=window_display_info,
            )
        except Exception:
            pass
    else:
        try:
            fb_name, fb_res, fb_hz = _probe_active_display()
            disp_name, disp_res, disp_hz = fb_name, fb_res, fb_hz
            # Enrich with target window EDID friendly monitor & exact mode when display probing succeeds
            w_name, w_friendly, w_res, w_hz = _probe_active_display_full(hwnd=hwnd)
            if w_friendly:
                disp_friendly = w_friendly
            if w_name:
                disp_name = w_name
            if w_res:
                disp_res = w_res
            if w_hz is not None:
                disp_hz = w_hz
        except Exception:
            disp_name, disp_friendly, disp_res, disp_hz = None, None, None, None

    return {
        "gpu_name": static_info.get("gpu_name"),
        "gpu_driver_version": static_info.get("gpu_driver_version"),
        "cpu_name": static_info.get("cpu_name"),
        "os_version": static_info.get("os_version"),
        "display_name": disp_name,
        "display_friendly_name": disp_friendly,
        "display_resolution": disp_res,
        "display_refresh_hz": disp_hz,
        "graphics_api": (str(graphics_api).strip() or None) if graphics_api else None,
        "capture_source": (str(capture_source).strip() or None) if capture_source else None,
    }
