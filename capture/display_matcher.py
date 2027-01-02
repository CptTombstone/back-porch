"""Win32 active-monitor EDID/path probe and deterministic two-tier physical display catalog matcher.

Design invariants:
- Zero external dependencies (pure stdlib + ctypes Win32 APIs).
- `match_registered_display()` is 100% pure, deterministic, and unit-testable with zero Win32 coupling.
- Never assigns a physically incompatible monitor (`max_width < obs_w`, `max_height < obs_h`, or
  `max_hz < obs_hz - 2.0`). Returns `None` cleanly when no registered display can physically support
  the observed mode or when multiple identical displays are genuinely ambiguous.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes
from ctypes import wintypes
import math
import re
import sys
from typing import Any


_GENERIC_FRIENDLY_NAMES: frozenset[str] = frozenset(
    {
        "",
        "generic pnp monitor",
        "generic non-pnp monitor",
        "generic monitor",
        "default monitor",
        "pnp monitor",
        "display",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _positive_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        iv = int(round(float(val)))
        return iv if iv > 0 else None
    except (TypeError, ValueError):
        return None


def _positive_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if (math.isfinite(fv) and fv > 0.0) else None
    except (TypeError, ValueError):
        return None


def _normalize_tokens(text: str | None) -> list[str]:
    raw = str(text or "").strip().lower()
    if not raw:
        return []
    return _TOKEN_RE.findall(raw)


def _is_generic_friendly_name(name: str | None) -> bool:
    clean = " ".join(str(name or "").strip().lower().split())
    if clean in _GENERIC_FRIENDLY_NAMES:
        return True
    if "generic" in clean and "monitor" in clean:
        return True
    return False


def _friendly_name_match_score(model: str | None, friendly_device_name: str | None) -> float:
    """Return a non-negative similarity score between catalog `model` and EDID `friendly_device_name`.

    Prioritizes exact alphanumeric model-code overlap (e.g. ``"45gx950"`` inside
    ``"LG ULTRAGEAR 45GX950"`` or ``"45GX950A-B"``), then exact/substring containment,
    then shared informative tokens. Returns `0.0` when `friendly_device_name` is generic or unrelated.
    """
    if _is_generic_friendly_name(friendly_device_name):
        return 0.0
    m_raw = " ".join(str(model or "").strip().lower().split())
    f_raw = " ".join(str(friendly_device_name or "").strip().lower().split())
    if not m_raw or not f_raw:
        return 0.0

    if m_raw == f_raw:
        return 100.0
    if f_raw in m_raw or m_raw in f_raw:
        return 80.0

    m_toks = _normalize_tokens(m_raw)
    f_toks = _normalize_tokens(f_raw)
    if not m_toks or not f_toks:
        return 0.0

    m_set = set(m_toks)
    f_set = set(f_toks)

    # Strong match on alphanumeric model-code tokens (contain both letters and digits, len >= 4, e.g. '45gx950', 'pg32ucdm')
    def _is_model_code(tok: str) -> bool:
        return len(tok) >= 4 and any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok)

    m_codes = [t for t in m_toks if _is_model_code(t)]
    f_codes = [t for t in f_toks if _is_model_code(t)]
    for mc in m_codes:
        for fc in f_codes:
            if mc == fc:
                return 90.0
            if len(mc) >= 5 and len(fc) >= 5 and (mc in fc or fc in mc):
                return 75.0
        # Also catch model code embedded inside friendly name without spaces
        if len(mc) >= 5 and mc in f_raw.replace(" ", "").replace("-", ""):
            return 72.0
    for fc in f_codes:
        if len(fc) >= 5 and fc in m_raw.replace(" ", "").replace("-", ""):
            return 72.0

    # General token overlap (ignoring tiny 1-char noise)
    shared = {t for t in (m_set & f_set) if len(t) >= 2}
    if not shared:
        return 0.0
    # Require either >= 2 shared tokens or a specific non-brand token (len >= 4)
    if len(shared) >= 2:
        return 30.0 + 10.0 * float(len(shared))
    only = next(iter(shared))
    if len(only) >= 5:
        return 20.0
    return 0.0


def match_registered_display(
    displays: Sequence[Mapping[str, Any]],
    *,
    obs_width: int | None,
    obs_height: int | None,
    obs_hz: float | None,
    friendly_device_name: str | None = None,
    hz_tolerance: float = 2.0,
) -> int | None:
    """Deterministically match an observed capture display mode against the registered `display` catalog.

    Two-tier resolution:
    1. **Hard Physical Capability Filter (mandatory first pass):**
       Excludes any display where:
       - `obs_width` is known and `max_width < obs_width`, OR
       - `obs_height` is known and `max_height < obs_height`, OR
       - `obs_hz` is known and `max_hz < (obs_hz - hz_tolerance)`.
       If zero displays survive -> returns `None` (never assigns a physically impossible monitor).
    2. **Deterministic Ranking Among Physically Capable Candidates:**
       - Tier 1: Strong EDID / `friendly_device_name` match against `model` (skipping generic PnP names).
       - Tier 2: Exact native resolution match (`max_width == obs_width and max_height == obs_height`).
       - Tie-breaker: Closest refresh capability + smallest pixel overshoot. If top candidates remain
         genuinely tied (identical physical specs and no EDID disambiguation), returns `None` rather
         than guessing arbitrarily.
    """
    ow = _positive_int(obs_width)
    oh = _positive_int(obs_height)
    ohz = _positive_float(obs_hz)
    tol = max(0.0, float(hz_tolerance))

    capable: list[dict[str, Any]] = []
    for raw in displays or ():
        if not isinstance(raw, Mapping):
            continue
        did = _positive_int(raw.get("id"))
        if did is None:
            continue
        max_w = _positive_int(raw.get("max_resolution_w") if "max_resolution_w" in raw else raw.get("max_width"))
        max_h = _positive_int(raw.get("max_resolution_h") if "max_resolution_h" in raw else raw.get("max_height"))
        max_hz = _positive_float(raw.get("max_refresh_rate") if "max_refresh_rate" in raw else raw.get("max_hz"))

        # Hard physical capability filter
        if ow is not None and max_w is not None and max_w < ow:
            continue
        if oh is not None and max_h is not None and max_h < oh:
            continue
        if ohz is not None and max_hz is not None and max_hz < (ohz - tol):
            continue

        model = str(raw.get("model") or "").strip()
        capable.append(
            {
                "id": did,
                "model": model,
                "max_w": max_w,
                "max_h": max_h,
                "max_hz": max_hz,
                "edid_score": _friendly_name_match_score(model, friendly_device_name),
            }
        )

    if not capable:
        return None

    # If no observed dimensions/refresh AND no usable friendly name, only match unambiguously if 1 display exists
    if ow is None and oh is None and ohz is None and _is_generic_friendly_name(friendly_device_name):
        return capable[0]["id"] if len(capable) == 1 else None

    # Tier 1: EDID / Friendly device name match among physically capable candidates
    max_edid = max(c["edid_score"] for c in capable)
    if max_edid > 0.0:
        edid_top = [c for c in capable if c["edid_score"] == max_edid]
        if len(edid_top) == 1:
            return int(edid_top[0]["id"])
        # Narrow pool to EDID-matched candidates for exact-res / tightest-fit tie-breaking
        capable = edid_top

    # Tier 2: Exact native resolution match
    if ow is not None and oh is not None:
        exact_res = [c for c in capable if c["max_w"] == ow and c["max_h"] == oh]
        if len(exact_res) == 1:
            return int(exact_res[0]["id"])
        if exact_res:
            capable = exact_res

    if len(capable) == 1:
        return int(capable[0]["id"])

    # Tier 3: Tightest physical fit tie-breaker (smallest pixel overshoot, then closest refresh capability)
    def _fit_key(c: dict[str, Any]) -> tuple[int, float]:
        if ow is not None and oh is not None and c["max_w"] is not None and c["max_h"] is not None:
            px_over = max(0, (c["max_w"] * c["max_h"]) - (ow * oh))
        else:
            px_over = 10**12
        if ohz is not None and c["max_hz"] is not None:
            hz_over = round(abs(c["max_hz"] - ohz), 3)
        else:
            hz_over = 1e9
        return (px_over, hz_over)

    scored = sorted(capable, key=_fit_key)
    best_key = _fit_key(scored[0])
    tied = [c for c in scored if _fit_key(c) == best_key]
    if len(tied) == 1:
        return int(tied[0]["id"])

    # Genuinely ambiguous (identical physical specs and no EDID disambiguation) -> return None
    return None


# ---------------------------------------------------------------------------
# Win32 Active Window Monitor + QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS) Probe
# ---------------------------------------------------------------------------


def _query_display_config_friendly_map() -> dict[str, dict[str, Any]]:
    """Map GDI device names (e.g. ``\\\\.\\DISPLAY1``) to EDID friendly name & IDs via QueryDisplayConfig."""
    if sys.platform != "win32":
        return {}
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=False)

        QDC_ONLY_ACTIVE_PATHS = 0x00000002
        DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME = 1
        DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME = 2
        ERROR_INSUFFICIENT_BUFFER = 122

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class _DISPLAYCONFIG_PATH_SOURCE_INFO(ctypes.Structure):
            _fields_ = [
                ("adapterId", _LUID),
                ("id", ctypes.c_uint32),
                ("modeInfoIdx", ctypes.c_uint32),
                ("statusFlags", ctypes.c_uint32),
            ]

        class _DISPLAYCONFIG_RATIONAL(ctypes.Structure):
            _fields_ = [("Numerator", ctypes.c_uint32), ("Denominator", ctypes.c_uint32)]

        class _DISPLAYCONFIG_PATH_TARGET_INFO(ctypes.Structure):
            _fields_ = [
                ("adapterId", _LUID),
                ("id", ctypes.c_uint32),
                ("modeInfoIdx", ctypes.c_uint32),
                ("outputTechnology", ctypes.c_uint32),
                ("rotation", ctypes.c_uint32),
                ("scaling", ctypes.c_uint32),
                ("refreshRate", _DISPLAYCONFIG_RATIONAL),
                ("scanLineOrdering", ctypes.c_uint32),
                ("targetAvailable", wintypes.BOOL),
                ("statusFlags", ctypes.c_uint32),
            ]

        class _DISPLAYCONFIG_PATH_INFO(ctypes.Structure):
            _fields_ = [
                ("sourceInfo", _DISPLAYCONFIG_PATH_SOURCE_INFO),
                ("targetInfo", _DISPLAYCONFIG_PATH_TARGET_INFO),
                ("flags", ctypes.c_uint32),
            ]

        class _DISPLAYCONFIG_MODE_INFO(ctypes.Structure):
            _fields_ = [
                ("infoType", ctypes.c_uint32),
                ("id", ctypes.c_uint32),
                ("adapterId", _LUID),
                ("payload", ctypes.c_byte * 48),
            ]

        class _DISPLAYCONFIG_DEVICE_INFO_HEADER(ctypes.Structure):
            _fields_ = [
                ("type", ctypes.c_uint32),
                ("size", ctypes.c_uint32),
                ("adapterId", _LUID),
                ("id", ctypes.c_uint32),
            ]

        class _DISPLAYCONFIG_SOURCE_DEVICE_NAME(ctypes.Structure):
            _fields_ = [
                ("header", _DISPLAYCONFIG_DEVICE_INFO_HEADER),
                ("viewGdiDeviceName", wintypes.WCHAR * 32),
            ]

        class _DISPLAYCONFIG_TARGET_DEVICE_NAME(ctypes.Structure):
            _fields_ = [
                ("header", _DISPLAYCONFIG_DEVICE_INFO_HEADER),
                ("flags", ctypes.c_uint32),
                ("outputTechnology", ctypes.c_uint32),
                ("edidManufactureId", ctypes.c_uint16),
                ("edidProductCodeId", ctypes.c_uint16),
                ("connectorInstance", ctypes.c_uint32),
                ("monitorFriendlyDeviceName", wintypes.WCHAR * 64),
                ("monitorDevicePath", wintypes.WCHAR * 128),
            ]

        user32.GetDisplayConfigBufferSizes.argtypes = (
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        )
        user32.GetDisplayConfigBufferSizes.restype = ctypes.c_long
        user32.QueryDisplayConfig.argtypes = (
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_DISPLAYCONFIG_PATH_INFO),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_DISPLAYCONFIG_MODE_INFO),
            ctypes.c_void_p,
        )
        user32.QueryDisplayConfig.restype = ctypes.c_long
        user32.DisplayConfigGetDeviceInfo.argtypes = (ctypes.POINTER(_DISPLAYCONFIG_DEVICE_INFO_HEADER),)
        user32.DisplayConfigGetDeviceInfo.restype = ctypes.c_long

        paths = None
        num_paths = ctypes.c_uint32(0)
        num_modes = ctypes.c_uint32(0)
        for _ in range(3):
            rc = int(
                user32.GetDisplayConfigBufferSizes(
                    QDC_ONLY_ACTIVE_PATHS,
                    ctypes.byref(num_paths),
                    ctypes.byref(num_modes),
                )
            )
            if rc != 0 or num_paths.value == 0:
                return {}
            paths = (_DISPLAYCONFIG_PATH_INFO * num_paths.value)()
            modes = (_DISPLAYCONFIG_MODE_INFO * max(1, num_modes.value))()
            rc = int(
                user32.QueryDisplayConfig(
                    QDC_ONLY_ACTIVE_PATHS,
                    ctypes.byref(num_paths),
                    paths,
                    ctypes.byref(num_modes),
                    modes,
                    None,
                )
            )
            if rc == 0:
                break
            if rc != ERROR_INSUFFICIENT_BUFFER:
                return {}
        else:
            return {}

        assert paths is not None
        out: dict[str, dict[str, Any]] = {}
        for idx in range(int(num_paths.value)):
            path = paths[idx]
            src_name = _DISPLAYCONFIG_SOURCE_DEVICE_NAME()
            src_name.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME
            src_name.header.size = ctypes.sizeof(_DISPLAYCONFIG_SOURCE_DEVICE_NAME)
            src_name.header.adapterId = path.sourceInfo.adapterId
            src_name.header.id = path.sourceInfo.id
            if int(user32.DisplayConfigGetDeviceInfo(ctypes.byref(src_name.header))) != 0:
                continue
            gdi_dev = str(src_name.viewGdiDeviceName or "").strip()
            if not gdi_dev:
                continue

            tgt_name = _DISPLAYCONFIG_TARGET_DEVICE_NAME()
            tgt_name.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME
            tgt_name.header.size = ctypes.sizeof(_DISPLAYCONFIG_TARGET_DEVICE_NAME)
            tgt_name.header.adapterId = path.targetInfo.adapterId
            tgt_name.header.id = path.targetInfo.id
            if int(user32.DisplayConfigGetDeviceInfo(ctypes.byref(tgt_name.header))) != 0:
                continue

            friendly = str(tgt_name.monitorFriendlyDeviceName or "").strip()
            num = int(path.targetInfo.refreshRate.Numerator or 0)
            den = int(path.targetInfo.refreshRate.Denominator or 0)
            exact_hz = (float(num) / float(den)) if (num > 0 and den > 0) else None
            out[gdi_dev.upper()] = {
                "gdi_device_name": gdi_dev,
                "friendly_device_name": friendly or None,
                "edid_manufacturer_id": int(tgt_name.edidManufactureId) if tgt_name.edidManufactureId else None,
                "edid_product_code_id": int(tgt_name.edidProductCodeId) if tgt_name.edidProductCodeId else None,
                "path_refresh_hz": round(exact_hz, 3) if exact_hz is not None else None,
            }
        return out
    except Exception:
        return {}


def _probe_display_mode_for_device(gdi_device_name: str | None) -> tuple[int | None, int | None, float | None]:
    """Query active `(width, height, refresh_hz)` for a specific GDI display device via EnumDisplaySettingsExW."""
    if sys.platform != "win32":
        return None, None, None
    try:
        ENUM_CURRENT_SETTINGS = 0xFFFFFFFF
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
        user32 = ctypes.WinDLL("user32", use_last_error=False)
        user32.EnumDisplaySettingsExW.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.POINTER(_DEVMODEW),
            wintypes.DWORD,
        )
        user32.EnumDisplaySettingsExW.restype = wintypes.BOOL
        ok = user32.EnumDisplaySettingsExW(gdi_device_name or None, ENUM_CURRENT_SETTINGS, ctypes.byref(dm), 0)
        if not ok:
            return None, None, None
        w = int(dm.dmPelsWidth or 0) or None
        h = int(dm.dmPelsHeight or 0) or None
        hz = float(dm.dmDisplayFrequency or 0) or None
        return w, h, hz
    except Exception:
        return None, None, None


def query_window_display_info(hwnd: int | None = None) -> dict[str, Any]:
    """Query active monitor EDID friendly name and display mode for the target window `hwnd`.

    Resolves:
    1. `hMonitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)` (using `GetForegroundWindow()` if `hwnd` is None)
    2. `GetMonitorInfoW(hMonitor, MONITORINFOEXW)` -> `szDevice` (e.g. `\\\\.\\DISPLAY1`)
    3. `QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS)` -> `monitorFriendlyDeviceName` + EDID IDs
    4. `EnumDisplaySettingsExW(szDevice, ENUM_CURRENT_SETTINGS)` -> active `width`, `height`, `refresh_hz`

    Degrades cleanly to `{}` on non-Windows platforms or any Win32 API error.
    """
    if sys.platform != "win32":
        return {}
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=False)
        MONITOR_DEFAULTTONEAREST = 0x00000002
        MONITOR_DEFAULTTOPRIMARY = 0x00000001

        target_hwnd = int(hwnd) if (hwnd is not None and int(hwnd) != 0) else 0
        if target_hwnd == 0:
            target_hwnd = int(user32.GetForegroundWindow() or 0)

        user32.MonitorFromWindow.argtypes = (wintypes.HWND, wintypes.DWORD)
        user32.MonitorFromWindow.restype = wintypes.HMONITOR
        hmon = user32.MonitorFromWindow(
            wintypes.HWND(target_hwnd),
            MONITOR_DEFAULTTONEAREST if target_hwnd else MONITOR_DEFAULTTOPRIMARY,
        )
        if not hmon:
            return {}

        class _MONITORINFOEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32),
            ]

        mi = _MONITORINFOEXW()
        mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        user32.GetMonitorInfoW.argtypes = (wintypes.HMONITOR, ctypes.POINTER(_MONITORINFOEXW))
        user32.GetMonitorInfoW.restype = wintypes.BOOL
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return {}

        gdi_dev = str(mi.szDevice or "").strip()
        if not gdi_dev:
            return {}

        w, h, hz = _probe_display_mode_for_device(gdi_dev)
        cfg_map = _query_display_config_friendly_map()
        cfg = cfg_map.get(gdi_dev.upper()) or {}

        eff_hz = hz
        if eff_hz is None and cfg.get("path_refresh_hz") is not None:
            eff_hz = float(cfg["path_refresh_hz"])

        friendly = cfg.get("friendly_device_name")
        res_str = f"{w}x{h}" if (w and h) else None
        return {
            "gdi_device_name": gdi_dev,
            "friendly_device_name": friendly,
            "edid_manufacturer_id": cfg.get("edid_manufacturer_id"),
            "edid_product_code_id": cfg.get("edid_product_code_id"),
            "width": w,
            "height": h,
            "resolution": res_str,
            "refresh_hz": eff_hz,
        }
    except Exception:
        return {}
