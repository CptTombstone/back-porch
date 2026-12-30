"""Immutable, content-addressed hardware configuration snapshot collector.

Captures boot-time SMBIOS firmware tables (CPU, motherboard, BIOS, DIMM topology & speed)
plus point-in-time HWiNFO64 memory/IMC/CPU tuning telemetry once per run, normalizing only
stable configuration state into a deterministic SHA-256 ``snapshot_hash`` while preserving
full unrounded readings in ``raw_sources_json``.

Zero external dependencies (Python stdlib only).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import threading
from typing import Any


SNAPSHOT_SCHEMA_VERSION = 1

# Windows GetSystemFirmwareTable provider signature for Raw SMBIOS ('RSMB')
_RSMB_PROVIDER_SIGNATURE = 0x52534D42

# DMTF SMBIOS Type 17 Memory Type enumeration (offset 0x12)
SMBIOS_MEMORY_TYPE_MAP: dict[int, str] = {
    0x12: "DDR",
    0x13: "DDR2",
    0x14: "DDR2 FB-DIMM",
    0x18: "DDR3",
    0x1A: "DDR4",
    0x1B: "LPDDR",
    0x1C: "LPDDR2",
    0x1D: "LPDDR3",
    0x1E: "LPDDR4",
    0x1F: "Logical NVDIMM",
    0x20: "HBM",
    0x21: "HBM2",
    0x22: "DDR5",
    0x23: "LPDDR5",
    0x24: "HBM3",
}

_SMBIOS_CACHE_LOCK = threading.Lock()
_SMBIOS_CACHE: dict[str, Any] | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean_smbios_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = " ".join(raw.replace("\x00", "").split()).strip()
    return cleaned or None


def _get_smbios_string(strings: list[str], index: int) -> str | None:
    if index <= 0 or index > len(strings):
        return None
    return _clean_smbios_str(strings[index - 1])


def _format_capacity_gb(size_mb: float) -> int | float:
    gb = size_mb / 1024.0
    nearest = round(gb)
    if abs(gb - nearest) < 1e-6:
        return int(nearest)
    return round(gb, 2)


def _quantize_clock_5mhz(val: float | int | None) -> int | None:
    """Quantize a clock in MHz to the nearest 5 MHz (half-up) to absorb spread-spectrum jitter."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv) or fv <= 0.0:
        return None
    return int(math.floor((fv / 5.0) + 0.5)) * 5


def _quantize_clock_half_mhz(val: float | int | None) -> float | None:
    """Quantize BCLK/eCLK in MHz to the nearest 0.5 MHz (absorbs ±0.05 MHz jitter while preserving 100 vs 104 MHz)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv) or fv <= 0.0:
        return None
    return round(math.floor((fv * 2.0) + 0.5) / 2.0, 1)


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    txt = str(val).strip().replace(",", "")
    if not txt:
        return None
    try:
        fv = float(txt)
        return fv if math.isfinite(fv) else None
    except ValueError:
        return None


def _parse_timing_int(val: Any, raw_value: str | None = None) -> int | None:
    """Parse an integer memory timing or command rate (e.g. ``30``, ``30.0``, ``'1T'``, ``'2N'``)."""
    fv = _opt_finite_float(val)
    if fv is not None and fv > 0.0:
        return int(round(fv))
    if raw_value:
        m = re.search(r"(\d+)", str(raw_value).strip())
        if m:
            iv = int(m.group(1))
            return iv if iv > 0 else None
    return None


def _iter_smbios_structures(raw_bytes: bytes) -> list[tuple[int, int, bytes, list[str]]]:
    """Iterate DMTF SMBIOS structures as ``(struct_type, handle, formatted_bytes, strings)``."""
    out: list[tuple[int, int, bytes, list[str]]] = []
    n = len(raw_bytes)
    offset = 0

    while offset + 4 <= n:
        s_type = raw_bytes[offset]
        s_len = raw_bytes[offset + 1]
        handle = struct.unpack_from("<H", raw_bytes, offset + 2)[0]
        if s_len < 4 or offset + s_len > n:
            break
        formatted = raw_bytes[offset : offset + s_len]
        pos = offset + s_len

        # Unformatted string-set section terminated by double NUL (\x00\x00)
        strings: list[str] = []
        if pos + 2 <= n and raw_bytes[pos] == 0 and raw_bytes[pos + 1] == 0:
            next_offset = pos + 2
        else:
            cur = pos
            next_offset = n
            while cur < n:
                nul = raw_bytes.find(b"\x00", cur)
                if nul == -1:
                    chunk = raw_bytes[cur:n]
                    if chunk:
                        strings.append(chunk.decode("latin-1", errors="replace"))
                    next_offset = n
                    break
                if nul == cur:
                    # Empty string immediately terminates the string table
                    next_offset = nul + 1
                    break
                strings.append(raw_bytes[cur:nul].decode("latin-1", errors="replace"))
                cur = nul + 1
                if cur < n and raw_bytes[cur] == 0:
                    next_offset = cur + 1
                    break

        out.append((s_type, handle, formatted, strings))
        if s_type == 127:  # End-of-Table structure
            break
        if next_offset <= offset:
            break
        offset = next_offset

    return out


def parse_smbios_table(raw_bytes: bytes) -> dict[str, Any]:
    """Parse raw DMTF SMBIOS structure table bytes into a normalized dictionary.

    Extracts Type 0 (BIOS), Type 2 (Baseboard), Type 4 (Processor), and Type 17 (Memory Device).
    Missing or unavailable fields are always explicit ``None`` (never ``0`` or ``"Unknown"``).
    """
    bios_vendor: str | None = None
    bios_version: str | None = None
    bios_release_date: str | None = None

    board_manufacturer: str | None = None
    board_product: str | None = None
    board_version: str | None = None

    cpu_candidates: list[tuple[int, dict[str, Any]]] = []
    dimms: list[dict[str, Any]] = []

    if isinstance(raw_bytes, (bytes, bytearray, memoryview)) and len(raw_bytes) >= 4:
        buf = bytes(raw_bytes)
        for s_type, _handle, fmt, strings in _iter_smbios_structures(buf):
            flen = len(fmt)

            if s_type == 0:
                if bios_vendor is None and flen > 0x04:
                    bios_vendor = _get_smbios_string(strings, fmt[0x04])
                if bios_version is None and flen > 0x05:
                    bios_version = _get_smbios_string(strings, fmt[0x05])
                if bios_release_date is None and flen > 0x08:
                    bios_release_date = _get_smbios_string(strings, fmt[0x08])

            elif s_type == 2:
                if board_manufacturer is None and flen > 0x04:
                    board_manufacturer = _get_smbios_string(strings, fmt[0x04])
                if board_product is None and flen > 0x05:
                    board_product = _get_smbios_string(strings, fmt[0x05])
                if board_version is None and flen > 0x06:
                    board_version = _get_smbios_string(strings, fmt[0x06])

            elif s_type == 4:
                socket = _get_smbios_string(strings, fmt[0x04]) if flen > 0x04 else None
                proc_type = fmt[0x05] if flen > 0x05 else 0
                manuf = _get_smbios_string(strings, fmt[0x07]) if flen > 0x07 else None
                version = _get_smbios_string(strings, fmt[0x10]) if flen > 0x10 else None

                max_speed: int | None = None
                if flen >= 0x16:
                    raw_max = struct.unpack_from("<H", fmt, 0x14)[0]
                    if 0 < raw_max < 0xFFFF:
                        max_speed = int(raw_max)

                status_byte = fmt[0x18] if flen > 0x18 else 0
                populated_flag = bool(status_byte & 0x40)

                core_count: int | None = None
                if flen > 0x23:
                    cc1 = fmt[0x23]
                    if cc1 == 0xFF and flen >= 0x2C:
                        cc2 = struct.unpack_from("<H", fmt, 0x2A)[0]
                        if cc2 > 0:
                            core_count = int(cc2)
                    elif cc1 > 0:
                        core_count = int(cc1)

                thread_count: int | None = None
                if flen > 0x25:
                    tc1 = fmt[0x25]
                    if tc1 == 0xFF and flen >= 0x30:
                        tc2 = struct.unpack_from("<H", fmt, 0x2E)[0]
                        if tc2 > 0:
                            thread_count = int(tc2)
                    elif tc1 > 0:
                        thread_count = int(tc1)

                score = 0
                if version:
                    score += 4
                if proc_type == 3:
                    score += 2
                if populated_flag:
                    score += 1
                if manuf or socket or core_count:
                    score += 1
                cpu_candidates.append(
                    (
                        score,
                        {
                            "cpu_socket": socket,
                            "cpu_manufacturer": manuf,
                            "cpu_version": version,
                            "cpu_max_speed_mhz": max_speed,
                            "cpu_core_count": core_count,
                            "cpu_thread_count": thread_count,
                        },
                    )
                )

            elif s_type == 17:
                if flen < 0x0E:
                    continue
                raw_size = struct.unpack_from("<H", fmt, 0x0C)[0]
                size_mb: float = 0.0
                if raw_size == 0x0000 or raw_size == 0xFFFF:
                    size_mb = 0.0
                elif raw_size == 0x7FFF:
                    if flen >= 0x20:
                        ext_size = struct.unpack_from("<I", fmt, 0x1C)[0] & 0x7FFFFFFF
                        size_mb = float(ext_size)
                elif raw_size & 0x8000:
                    size_mb = float(raw_size & 0x7FFF) / 1024.0
                else:
                    size_mb = float(raw_size & 0x7FFF)

                # Ignore unpopulated slots (size_mb <= 0)
                if size_mb <= 0.0:
                    continue

                device_locator = _get_smbios_string(strings, fmt[0x10]) if flen > 0x10 else None
                bank_locator = _get_smbios_string(strings, fmt[0x11]) if flen > 0x11 else None
                mem_type_code = fmt[0x12] if flen > 0x12 else 0
                memory_type = SMBIOS_MEMORY_TYPE_MAP.get(mem_type_code)

                rated_mts: int | None = None
                if flen >= 0x17:
                    raw_spd = struct.unpack_from("<H", fmt, 0x15)[0]
                    if raw_spd == 0xFFFF:
                        if flen >= 0x58:
                            ext_spd = struct.unpack_from("<I", fmt, 0x54)[0]
                            if 0 < ext_spd < 0xFFFFFFFF:
                                rated_mts = int(ext_spd)
                    elif raw_spd > 0:
                        rated_mts = int(raw_spd)

                manufacturer = _get_smbios_string(strings, fmt[0x17]) if flen > 0x17 else None
                part_number = _get_smbios_string(strings, fmt[0x1A]) if flen > 0x1A else None

                configured_mts: int | None = None
                if flen >= 0x22:
                    raw_cfg = struct.unpack_from("<H", fmt, 0x20)[0]
                    if raw_cfg == 0xFFFF:
                        if flen >= 0x5C:
                            ext_cfg = struct.unpack_from("<I", fmt, 0x58)[0]
                            if 0 < ext_cfg < 0xFFFFFFFF:
                                configured_mts = int(ext_cfg)
                    elif raw_cfg > 0:
                        configured_mts = int(raw_cfg)

                dimms.append(
                    {
                        "device_locator": device_locator,
                        "bank_locator": bank_locator,
                        "manufacturer": manufacturer,
                        "part_number": part_number,
                        "capacity_gb": _format_capacity_gb(size_mb),
                        "rated_mts": rated_mts,
                        "configured_mts": configured_mts,
                        "memory_type": memory_type,
                    }
                )

    best_cpu: dict[str, Any] = {
        "cpu_socket": None,
        "cpu_manufacturer": None,
        "cpu_version": None,
        "cpu_max_speed_mhz": None,
        "cpu_core_count": None,
        "cpu_thread_count": None,
    }
    if cpu_candidates:
        cpu_candidates.sort(key=lambda pair: pair[0], reverse=True)
        best_cpu = cpu_candidates[0][1]

    dimm_count: int | None = len(dimms) if dimms else None
    total_ram_gb: int | float | None = None
    if dimms:
        total_f = sum(float(d["capacity_gb"]) for d in dimms if d.get("capacity_gb") is not None)
        if total_f > 0.0:
            nearest_t = round(total_f)
            total_ram_gb = int(nearest_t) if abs(total_f - nearest_t) < 1e-6 else round(total_f, 2)

    cfg_speeds = sorted({int(d["configured_mts"]) for d in dimms if d.get("configured_mts") is not None})
    configured_ram_mts: int | dict[str, Any] | None
    if not cfg_speeds:
        configured_ram_mts = None
    elif len(cfg_speeds) == 1:
        configured_ram_mts = cfg_speeds[0]
    else:
        configured_ram_mts = {
            "min": cfg_speeds[0],
            "max": cfg_speeds[-1],
            "values": cfg_speeds,
        }

    mem_types = sorted({str(d["memory_type"]) for d in dimms if d.get("memory_type")})
    memory_type_summary: str | None = (
        mem_types[0] if len(mem_types) == 1 else ("/".join(mem_types) if mem_types else None)
    )

    return {
        "bios_vendor": bios_vendor,
        "bios_version": bios_version,
        "bios_release_date": bios_release_date,
        "board_manufacturer": board_manufacturer,
        "board_product": board_product,
        "board_version": board_version,
        "cpu_socket": best_cpu["cpu_socket"],
        "cpu_manufacturer": best_cpu["cpu_manufacturer"],
        "cpu_version": best_cpu["cpu_version"],
        "cpu_max_speed_mhz": best_cpu["cpu_max_speed_mhz"],
        "cpu_core_count": best_cpu["cpu_core_count"],
        "cpu_thread_count": best_cpu["cpu_thread_count"],
        "memory_type": memory_type_summary,
        "dimms": dimms,
        "dimm_count": dimm_count,
        "total_ram_gb": total_ram_gb,
        "configured_ram_mts": configured_ram_mts,
    }


def _empty_smbios_fields() -> dict[str, Any]:
    return parse_smbios_table(b"")


def _collect_windows_smbios() -> dict[str, Any]:
    """Read raw SMBIOS firmware table on Windows via kernel32.GetSystemFirmwareTable('RSMB')."""
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_fw = kernel32.GetSystemFirmwareTable
        get_fw.argtypes = (ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32)
        get_fw.restype = ctypes.c_uint32

        req_size = int(get_fw(_RSMB_PROVIDER_SIGNATURE, 0, None, 0))
        if req_size <= 8:
            err_code = ctypes.get_last_error()
            return {
                **_empty_smbios_fields(),
                "available": False,
                "source": "windows_rsmb",
                "error": f"GetSystemFirmwareTable('RSMB') returned size={req_size} (winerr={err_code})",
            }

        buf = ctypes.create_string_buffer(req_size)
        written = int(get_fw(_RSMB_PROVIDER_SIGNATURE, 0, buf, req_size))
        if written <= 8:
            err_code = ctypes.get_last_error()
            return {
                **_empty_smbios_fields(),
                "available": False,
                "source": "windows_rsmb",
                "error": f"GetSystemFirmwareTable('RSMB') read failed (written={written}, winerr={err_code})",
            }

        raw = buf.raw[:written]
        # RawSMBIOSData header: Used20CallingMethod(1), Major(1), Minor(1), DmiRevision(1), Length(4)
        major = raw[1]
        minor = raw[2]
        table_len = struct.unpack_from("<I", raw, 4)[0]
        table_bytes = raw[8 : min(len(raw), 8 + table_len)] if table_len > 0 else raw[8:]

        parsed = parse_smbios_table(table_bytes)
        parsed["available"] = True
        parsed["source"] = "windows_rsmb"
        parsed["smbios_version"] = f"{major}.{minor}"
        return parsed
    except Exception as exc:
        return {
            **_empty_smbios_fields(),
            "available": False,
            "source": "windows_rsmb",
            "error": str(exc),
        }


def _read_text_opt(path: Path) -> str | None:
    try:
        return _clean_smbios_str(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None


def _collect_linux_smbios() -> dict[str, Any]:
    """Read SMBIOS on Linux from /sys/firmware/dmi/tables/DMI, falling back to /sys/class/dmi/id/*."""
    dmi_table_path = Path("/sys/firmware/dmi/tables/DMI")
    try:
        raw = dmi_table_path.read_bytes()
        if len(raw) >= 4:
            parsed = parse_smbios_table(raw)
            parsed["available"] = True
            parsed["source"] = "linux_dmi_table"
            return parsed
    except PermissionError:
        pass
    except OSError:
        pass

    # Fallback: unprivileged /sys/class/dmi/id/* + /proc/cpuinfo
    dmi_id_dir = Path("/sys/class/dmi/id")
    bios_vendor = _read_text_opt(dmi_id_dir / "bios_vendor")
    bios_version = _read_text_opt(dmi_id_dir / "bios_version")
    bios_release_date = _read_text_opt(dmi_id_dir / "bios_date")
    board_manufacturer = _read_text_opt(dmi_id_dir / "board_vendor")
    board_product = _read_text_opt(dmi_id_dir / "board_name")
    board_version = _read_text_opt(dmi_id_dir / "board_version")

    cpu_version: str | None = None
    cpu_manufacturer: str | None = None
    cpu_core_count: int | None = None
    cpu_thread_count: int | None = None
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        logical_count = 0
        core_ids: set[tuple[str, str]] = set()
        cur_phys = "0"
        for line in cpuinfo.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            kl = k.strip().lower()
            val = _clean_smbios_str(v)
            if kl == "processor":
                logical_count += 1
            elif kl == "model name" and cpu_version is None and val:
                cpu_version = val
            elif kl == "vendor_id" and cpu_manufacturer is None and val:
                cpu_manufacturer = val
            elif kl == "physical id" and val is not None:
                cur_phys = val
            elif kl == "core id" and val is not None:
                core_ids.add((cur_phys, val))
        if logical_count > 0:
            cpu_thread_count = logical_count
        if core_ids:
            cpu_core_count = len(core_ids)
    except OSError:
        pass

    any_found = any(
        v is not None
        for v in (bios_vendor, bios_version, bios_release_date, board_manufacturer, board_product, cpu_version)
    )
    out = _empty_smbios_fields()
    out.update(
        {
            "bios_vendor": bios_vendor,
            "bios_version": bios_version,
            "bios_release_date": bios_release_date,
            "board_manufacturer": board_manufacturer,
            "board_product": board_product,
            "board_version": board_version,
            "cpu_manufacturer": cpu_manufacturer,
            "cpu_version": cpu_version,
            "cpu_core_count": cpu_core_count,
            "cpu_thread_count": cpu_thread_count,
            "available": any_found,
            "source": "linux_sysfs_fallback",
            "smbios_permission_limited": True,
        }
    )
    return out


def clear_smbios_cache() -> None:
    """Clear the process-level SMBIOS cache (intended for unit tests)."""
    global _SMBIOS_CACHE
    with _SMBIOS_CACHE_LOCK:
        _SMBIOS_CACHE = None


def collect_smbios_snapshot(*, force_refresh: bool = False) -> dict[str, Any]:
    """Collect SMBIOS hardware configuration once per process (fail-soft, cross-platform)."""
    global _SMBIOS_CACHE
    if not force_refresh:
        with _SMBIOS_CACHE_LOCK:
            if _SMBIOS_CACHE is not None:
                return json.loads(json.dumps(_SMBIOS_CACHE))

    if sys.platform == "win32":
        result = _collect_windows_smbios()
    elif sys.platform.startswith("linux"):
        result = _collect_linux_smbios()
    else:
        result = {
            **_empty_smbios_fields(),
            "available": False,
            "source": "unsupported",
            "error": f"SMBIOS collection not supported on platform '{sys.platform}'",
        }

    with _SMBIOS_CACHE_LOCK:
        _SMBIOS_CACHE = json.loads(json.dumps(result))
    return result


# ============================================================================
# HWiNFO64 Memory, IMC & CPU Tuning Sensor Extraction
# ============================================================================

_GPU_CONTEXT_TOKENS: tuple[str, ...] = (
    "gpu",
    "geforce",
    "radeon",
    "nvidia",
    "intel arc",
    "dgpu",
    "igpu",
    "vram",
    "gddr",
    "video",
    "graphics",
)


def _is_gpu_context(sensor: str, group: str, label: str) -> bool:
    ctx = f"{sensor} {group} {label}".lower()
    return any(tok in ctx for tok in _GPU_CONTEXT_TOKENS)


def _compile_patterns(patterns: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


# Explicit matcher table: canonical_key -> (label_patterns, exclude_patterns, allowed_units, allowed_types, kind)
# kind: "clock_mhz" | "timing_int" | "rail_float"
_HWINFO_TUNING_MATCHERS: tuple[
    tuple[str, tuple[re.Pattern[str], ...], tuple[re.Pattern[str], ...], tuple[str, ...] | None, tuple[str, ...] | None, str],
    ...,
] = (
    (
        "mclk_mhz",
        _compile_patterns(
            (
                r"^Memory\s*Clock$",
                r"^Memory\s*Clock\s*\(MCLK\)$",
                r"^DRAM\s*Clock$",
                r"^MCLK(?:\s*Clock)?$",
                r"^Memory\s*Bus\s*Clock$",
            )
        ),
        _compile_patterns((r"GPU", r"Video", r"VRAM", r"Effective", r"Ratio", r"Controller", r"Limit")),
        ("mhz", ""),
        ("6", "8", ""),
        "clock_mhz",
    ),
    (
        "uclk_mhz",
        _compile_patterns(
            (
                r"^Memory\s*Controller\s*Clock$",
                r"^Memory\s*Controller\s*Clock\s*\(UCLK\)$",
                r"^UCLK(?:\s*Clock)?$",
                r"^Uncore\s*Clock$",
                r"^Ring/LLC\s*Clock$",
            )
        ),
        _compile_patterns((r"GPU", r"Ratio", r"Limit", r"Voltage")),
        ("mhz", ""),
        ("6", "8", ""),
        "clock_mhz",
    ),
    (
        "fclk_mhz",
        _compile_patterns(
            (
                r"^Infinity\s*Fabric\s*Clock$",
                r"^Infinity\s*Fabric\s*Clock\s*\(FCLK\)$",
                r"^FCLK(?:\s*Clock)?$",
            )
        ),
        _compile_patterns((r"GPU", r"Ratio", r"Limit", r"Voltage")),
        ("mhz", ""),
        ("6", "8", ""),
        "clock_mhz",
    ),
    (
        "bclk_mhz",
        _compile_patterns(
            (
                r"^Bus\s*Clock$",
                r"^BCLK(?:\s*Clock)?$",
                r"^Base\s*Clock$",
                r"^Reference\s*Clock$",
            )
        ),
        _compile_patterns((r"GPU", r"PCIe", r"Ratio", r"Limit")),
        ("mhz", ""),
        ("6", "8", ""),
        "clock_mhz",
    ),
    (
        "tcl",
        _compile_patterns(
            (
                r"^Tcas$",
                r"^tCL$",
                r"^CAS\s*Latency(?:\s*\(tCL\))?$",
                r"^Memory\s*CAS\s*Latency$",
            )
        ),
        _compile_patterns((r"Write", r"CWL", r"GPU")),
        ("t", "clocks", "clk", ""),
        ("8", ""),
        "timing_int",
    ),
    (
        "trcd",
        _compile_patterns(
            (
                r"^Trcd$",
                r"^Trcd\s*RD$",
                r"^tRCD(?:RD)?$",
                r"^RAS\s*to\s*CAS\s*Delay(?:\s*\(tRCD\))?$",
            )
        ),
        _compile_patterns((r"WR", r"GPU")),
        ("t", "clocks", "clk", ""),
        ("8", ""),
        "timing_int",
    ),
    (
        "trp",
        _compile_patterns(
            (
                r"^Trp$",
                r"^tRP$",
                r"^RAS\s*Precharge(?:\s*\(tRP\))?$",
            )
        ),
        _compile_patterns((r"GPU", r"tRPab", r"tRPpb")),
        ("t", "clocks", "clk", ""),
        ("8", ""),
        "timing_int",
    ),
    (
        "tras",
        _compile_patterns(
            (
                r"^Tras$",
                r"^tRAS$",
                r"^Active\s*to\s*Precharge(?:\s*\(tRAS\))?$",
            )
        ),
        _compile_patterns((r"GPU",)),
        ("t", "clocks", "clk", ""),
        ("8", ""),
        "timing_int",
    ),
    (
        "trc",
        _compile_patterns(
            (
                r"^Trc$",
                r"^tRC$",
                r"^Row\s*Cycle\s*Time(?:\s*\(tRC\))?$",
            )
        ),
        _compile_patterns((r"GPU", r"tRCD", r"tRFC")),
        ("t", "clocks", "clk", ""),
        ("8", ""),
        "timing_int",
    ),
    (
        "trfc",
        _compile_patterns(
            (
                r"^Trfc$",
                r"^tRFC1?$",
                r"^Refresh\s*Cycle\s*Time(?:\s*\(tRFC\))?$",
            )
        ),
        _compile_patterns((r"GPU", r"tRFC2", r"tRFC4", r"tRFCsb", r"ns")),
        ("t", "clocks", "clk", ""),
        ("8", ""),
        "timing_int",
    ),
    (
        "command_rate",
        _compile_patterns(
            (
                r"^Command\s*Rate(?:\s*\(CR\))?$",
                r"^CR$",
                r"^Tcr$",
            )
        ),
        _compile_patterns((r"GPU",)),
        ("t", "n", ""),
        ("8", ""),
        "timing_int",
    ),
    # --- Raw audit rails & limits (excluded from config_json hash) ---
    (
        "vsoc_v",
        _compile_patterns(
            (
                r"^CPU\s*NB/SoC\s*Voltage$",
                r"^CPU\s*SoC\s*Voltage(?:\s*\(SVI\d+\s*TFN\))?$",
                r"^CPU\s*VDDCR_SOC\s*Voltage$",
                r"^VDDCR_SOC(?:\s*Voltage)?$",
                r"^SoC\s*Voltage$",
                r"^VSOC$",
                r"^VCCSA$",
                r"^System\s*Agent\s*Voltage$",
            )
        ),
        _compile_patterns((r"GPU", r"Current", r"Power", r"Limit")),
        ("v", ""),
        ("2", "8", ""),
        "rail_float",
    ),
    (
        "dram_vdd_v",
        _compile_patterns(
            (
                r"^DRAM\s*VDD$",
                r"^DRAM\s*VDD\s*Voltage$",
                r"^DRAM\s*Voltage$",
                r"^Memory\s*VDD$",
                r"^VDD\s*\(DRAM\)$",
                r"^DIMM.*VDD$",
            )
        ),
        _compile_patterns((r"VDDQ", r"VPP", r"VDDIO", r"GPU", r"Current", r"Power")),
        ("v", ""),
        ("2", "8", ""),
        "rail_float",
    ),
    (
        "dram_vddq_v",
        _compile_patterns(
            (
                r"^DRAM\s*VDDQ$",
                r"^DRAM\s*VDDQ\s*Voltage$",
                r"^Memory\s*VDDQ$",
                r"^VDDQ\s*\(DRAM\)$",
                r"^DIMM.*VDDQ$",
            )
        ),
        _compile_patterns((r"GPU", r"Current", r"Power")),
        ("v", ""),
        ("2", "8", ""),
        "rail_float",
    ),
    (
        "cpu_ppt_limit_w",
        _compile_patterns(
            (
                r"^PPT\s*Limit$",
                r"^CPU\s*PPT\s*Limit$",
                r"^Package\s*Power\s*Limit\s*\(PL1\)$",
                r"^PL1\s*Power\s*Limit$",
            )
        ),
        _compile_patterns((r"GPU", r"%")),
        ("w", ""),
        ("5", "8", ""),
        "rail_float",
    ),
    (
        "cpu_tdc_limit_a",
        _compile_patterns(
            (
                r"^TDC\s*Limit$",
                r"^CPU\s*TDC\s*Limit$",
            )
        ),
        _compile_patterns((r"GPU", r"%")),
        ("a", ""),
        ("4", "8", ""),
        "rail_float",
    ),
    (
        "cpu_edc_limit_a",
        _compile_patterns(
            (
                r"^EDC\s*Limit$",
                r"^CPU\s*EDC\s*Limit$",
            )
        ),
        _compile_patterns((r"GPU", r"%")),
        ("a", ""),
        ("4", "8", ""),
        "rail_float",
    ),
    (
        "cpu_boost_override_mhz",
        _compile_patterns(
            (
                r"^Max\s*CPU\s*Boost\s*Clock\s*Override$",
                r"^CPU\s*Boost\s*Clock\s*Override$",
                r"^Fmax\s*Override$",
            )
        ),
        _compile_patterns((r"GPU",)),
        ("mhz", ""),
        ("6", "8", ""),
        "rail_float",
    ),
)

_ALL_TUNING_KEYS: tuple[str, ...] = tuple(entry[0] for entry in _HWINFO_TUNING_MATCHERS)


def _normalize_hwinfo_entries(
    raw_sensors: Any,
    sdb_by_id: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Convert any supported HWiNFO sensor input into uniform dicts for matcher evaluation.

    Accepts:
    - ``hwinfo_client.ReadSnapshot`` (paired with optional ``sdb_by_id``)
    - Raw HWiNFO ``GET /api/sensors/read`` JSON dict (containing root ``Version``)
    - Sequence of sensor dicts (e.g. ``{"label": ..., "value": ..., "unit": ..., "group": ...}``)
    - Dict with a ``"sensors"`` list (e.g. ``sat_hwinfo_series.summary_json``)
    """
    if raw_sensors is None:
        return []

    entries: list[dict[str, Any]] = []
    sdb_map = sdb_by_id if isinstance(sdb_by_id, Mapping) else {}

    # 1. ReadSnapshot-like object (.readings mapping)
    if hasattr(raw_sensors, "readings") and isinstance(getattr(raw_sensors, "readings"), Mapping):
        for rid, rv in getattr(raw_sensors, "readings").items():
            sdb_rec = sdb_map.get(rid)
            sensor = str(
                getattr(sdb_rec, "sensor_label", None)
                or getattr(rv, "raw_sensor", "")
            ).strip()
            group = str(
                getattr(sdb_rec, "group_label", None)
                or getattr(rv, "group_path", "")
            ).strip()
            label = str(
                getattr(sdb_rec, "reading_label", None)
                or getattr(rv, "raw_reading", "")
            ).strip()
            unit = str(getattr(sdb_rec, "unit", "") or "").strip()
            type_key = str(getattr(rv, "type_key", "") or "").strip()
            raw_val = str(getattr(rv, "raw_value", "") or "")
            val = getattr(rv, "value", None)
            entries.append(
                {
                    "sensor": sensor,
                    "group": group,
                    "label": label,
                    "unit": unit,
                    "type_key": type_key,
                    "value": val,
                    "raw_value": raw_val,
                }
            )
        return entries

    # 2. Dict: either summary dict with "sensors" list, or raw /api/sensors/read JSON payload
    if isinstance(raw_sensors, Mapping):
        if isinstance(raw_sensors.get("sensors"), Sequence) and not isinstance(raw_sensors.get("sensors"), (str, bytes)):
            return _normalize_hwinfo_entries(raw_sensors["sensors"], sdb_by_id=sdb_by_id)
        if "Version" in raw_sensors:
            # Parse raw /api/sensors/read JSON tree directly without requiring hwinfo_client import
            skip_keys = {
                "Version",
                "Timestamp RS",
                "Timestamp",
                "Timestamp RE",
                "Timestamp RS ms",
                "Timestamp ms",
                "Timestamp RE ms",
            }

            def _walk(raw_sensor: str, node: Mapping[str, Any], path_parts: list[str]) -> None:
                for k, v in node.items():
                    if not isinstance(v, Mapping):
                        continue
                    if str(k).isdigit() and "Value" in v and path_parts:
                        raw_reading = path_parts[-1]
                        group_path = " / ".join(path_parts[:-1])
                        rid = f"{raw_sensor}||{group_path}||{raw_reading}||{k}"
                        sdb_rec = sdb_map.get(rid)
                        unit = str(getattr(sdb_rec, "unit", "") or v.get("Unit") or "").strip()
                        raw_v = "" if v.get("Value") is None else str(v.get("Value"))
                        entries.append(
                            {
                                "sensor": raw_sensor.strip(),
                                "group": group_path.strip(),
                                "label": raw_reading.strip(),
                                "unit": unit,
                                "type_key": str(k),
                                "value": _opt_finite_float(v.get("Value")),
                                "raw_value": raw_v,
                            }
                        )
                    else:
                        _walk(raw_sensor, v, [*path_parts, str(k)])

            for top_k, top_v in raw_sensors.items():
                if top_k in skip_keys or not isinstance(top_v, Mapping):
                    continue
                _walk(str(top_k), top_v, [])
            return entries
        return []

    # 3. Sequence of sensor dicts
    if isinstance(raw_sensors, Sequence) and not isinstance(raw_sensors, (str, bytes)):
        for item in raw_sensors:
            if not isinstance(item, Mapping):
                continue
            label = str(item.get("label") or item.get("reading_label") or item.get("name") or "").strip()
            if not label:
                continue
            sensor = str(item.get("sensor") or item.get("sensor_label") or item.get("group") or "").strip()
            group = str(item.get("sub_group") or item.get("group_label") or item.get("group") or "").strip()
            unit = str(item.get("unit") or "").strip()
            type_key = str(item.get("type_key") or "").strip()
            val = item.get("value")
            if val is None and "avg" in item:
                val = item.get("avg")
            raw_val = str(item.get("raw_value") if item.get("raw_value") is not None else ("" if val is None else val))
            entries.append(
                {
                    "sensor": sensor,
                    "group": group,
                    "label": label,
                    "unit": unit,
                    "type_key": type_key,
                    "value": val,
                    "raw_value": raw_val,
                }
            )
    return entries


def _compute_uclk_mclk_ratio(mclk_mhz: float | None, uclk_mhz: float | None) -> str | None:
    if mclk_mhz is None or uclk_mhz is None:
        return None
    if mclk_mhz <= 0.0 or uclk_mhz <= 0.0:
        return None
    if abs(uclk_mhz - mclk_mhz) <= 25.0:
        return "1:1"
    if abs(uclk_mhz - (mclk_mhz / 2.0)) <= 25.0:
        return "1:2"
    if uclk_mhz < mclk_mhz:
        return f"1:{mclk_mhz / uclk_mhz:.2f}"
    return f"{uclk_mhz / mclk_mhz:.2f}:1"


def extract_hwinfo_tuning_snapshot(
    raw_sensors: Any,
    *,
    sdb_by_id: Mapping[str, Any] | None = None,
    is_ddr: bool = True,
) -> dict[str, Any]:
    """Extract normalized memory, IMC, and CPU tuning telemetry from an HWiNFO64 payload.

    Preserves both normalized values and exact unrounded ``matched_raw_sensors``.
    Missing sensors remain explicit ``None``.
    """
    entries = _normalize_hwinfo_entries(raw_sensors, sdb_by_id=sdb_by_id)
    out: dict[str, Any] = {k: None for k in _ALL_TUNING_KEYS}
    out["effective_ram_mts"] = None
    out["uclk_mclk_ratio"] = None
    matched_raw: dict[str, dict[str, Any]] = {}

    for key, label_rxs, excl_rxs, allowed_units, allowed_types, kind in _HWINFO_TUNING_MATCHERS:
        found: dict[str, Any] | None = None
        parsed_val: Any = None

        for rx in label_rxs:
            for ent in entries:
                lbl = ent["label"]
                if not lbl:
                    continue
                if _is_gpu_context(ent["sensor"], ent["group"], lbl):
                    continue
                if any(ex.search(lbl) for ex in excl_rxs):
                    continue
                if allowed_types is not None and ent["type_key"] and ent["type_key"] not in allowed_types:
                    continue
                unit_low = ent["unit"].strip().lower()
                if allowed_units is not None and unit_low and unit_low not in allowed_units:
                    continue
                if not rx.search(lbl):
                    continue

                if kind == "timing_int":
                    cand = _parse_timing_int(ent["value"], ent.get("raw_value"))
                else:
                    cand = _opt_finite_float(ent["value"])
                    if cand is None and ent.get("raw_value"):
                        cand = _opt_finite_float(ent["raw_value"])
                    if cand is not None and cand <= 0.0 and kind == "clock_mhz":
                        cand = None

                if cand is None:
                    continue
                found = ent
                parsed_val = cand
                break
            if found is not None:
                break

        if found is not None:
            out[key] = parsed_val
            raw_num = _opt_finite_float(found["value"])
            matched_raw[key] = {
                "label": found["label"],
                "sensor": found["sensor"] or None,
                "value": raw_num if raw_num is not None else parsed_val,
                "raw_value": found["raw_value"] or None,
                "unit": found["unit"] or None,
            }

    mclk = out["mclk_mhz"]
    uclk = out["uclk_mhz"]
    if is_ddr and isinstance(mclk, (int, float)) and mclk > 0.0:
        out["effective_ram_mts"] = round(float(mclk) * 2.0, 2)
    out["uclk_mclk_ratio"] = _compute_uclk_mclk_ratio(mclk, uclk)
    out["available"] = bool(matched_raw)
    out["matched_raw_sensors"] = matched_raw
    return out


# ============================================================================
# Canonical Normalization, Content-Addressed Hashing & Summary Formatting
# ============================================================================


def _canonical_dimm_list(dimms: Any) -> list[dict[str, Any]]:
    if not isinstance(dimms, Sequence) or isinstance(dimms, (str, bytes)):
        return []
    norm: list[dict[str, Any]] = []
    for d in dimms:
        if not isinstance(d, Mapping):
            continue
        norm.append(
            {
                "manufacturer": d.get("manufacturer"),
                "part_number": d.get("part_number"),
                "capacity_gb": d.get("capacity_gb"),
                "memory_type": d.get("memory_type"),
                "rated_mts": d.get("rated_mts"),
                "configured_mts": d.get("configured_mts"),
                "device_locator": d.get("device_locator"),
                "bank_locator": d.get("bank_locator"),
            }
        )
    norm.sort(
        key=lambda d: (
            str(d.get("part_number") or ""),
            float(d.get("capacity_gb") or 0.0),
            int(d.get("configured_mts") or 0),
            int(d.get("rated_mts") or 0),
            str(d.get("memory_type") or ""),
            str(d.get("device_locator") or ""),
            str(d.get("bank_locator") or ""),
        )
    )
    return norm


def _format_num(val: int | float) -> str:
    fv = float(val)
    if abs(fv - round(fv)) < 1e-6:
        return str(int(round(fv)))
    return f"{fv:g}"


def _build_summary_label(config_obj: Mapping[str, Any]) -> str | None:
    """Build a concise human-readable hardware config summary, omitting absent segments cleanly."""
    sm = config_obj.get("smbios") if isinstance(config_obj.get("smbios"), Mapping) else {}
    tn = config_obj.get("tuning_config") if isinstance(config_obj.get("tuning_config"), Mapping) else {}

    parts: list[str] = []

    # 1. Memory summary: e.g. "DDR5-6000 (2x16GB)"
    mem_type = sm.get("memory_type")
    cfg_mts = sm.get("configured_ram_mts")
    mclk_q = tn.get("mclk_mhz")
    speed_str: str | None = None
    if isinstance(cfg_mts, int):
        speed_str = str(cfg_mts)
    elif isinstance(cfg_mts, Mapping) and cfg_mts.get("min") and cfg_mts.get("max"):
        speed_str = f"{cfg_mts['min']}/{cfg_mts['max']}"
    elif isinstance(mclk_q, int) and mclk_q > 0:
        speed_str = str(mclk_q * 2)

    mem_head = ""
    if mem_type and speed_str:
        mem_head = f"{mem_type}-{speed_str}"
    elif speed_str:
        mem_head = f"RAM-{speed_str}"
    elif mem_type:
        mem_head = str(mem_type)

    dimms = sm.get("dimms") if isinstance(sm.get("dimms"), Sequence) else []
    dimm_count = sm.get("dimm_count")
    total_gb = sm.get("total_ram_gb")
    kit_str = ""
    if dimm_count and total_gb:
        caps = [d.get("capacity_gb") for d in dimms if isinstance(d, Mapping) and d.get("capacity_gb") is not None]
        if len(caps) == dimm_count and len({float(c) for c in caps}) == 1:
            kit_str = f"({dimm_count}x{_format_num(caps[0])}GB)"
        else:
            kit_str = f"({_format_num(total_gb)}GB)"
    elif total_gb:
        kit_str = f"({_format_num(total_gb)}GB)"

    if mem_head and kit_str:
        parts.append(f"{mem_head} {kit_str}")
    elif mem_head:
        parts.append(mem_head)
    elif kit_str:
        parts.append(f"RAM {kit_str}")

    # 2. MCLK / UCLK + ratio: e.g. "3000/3000 (1:1)"
    uclk_q = tn.get("uclk_mhz")
    ratio = tn.get("uclk_mclk_ratio")
    if isinstance(mclk_q, int) and isinstance(uclk_q, int):
        seg = f"{mclk_q}/{uclk_q}"
        if ratio:
            seg = f"{seg} ({ratio})"
        parts.append(seg)
    elif isinstance(mclk_q, int):
        parts.append(f"MCLK {mclk_q}")
    elif isinstance(uclk_q, int):
        parts.append(f"UCLK {uclk_q}")

    # 3. FCLK: e.g. "FCLK 2000"
    fclk_q = tn.get("fclk_mhz")
    if isinstance(fclk_q, int):
        parts.append(f"FCLK {fclk_q}")

    # 3B. Non-default BCLK: e.g. "BCLK 104" whenever |bclk - 100.0| >= 0.5
    bclk_q = tn.get("bclk_mhz")
    if isinstance(bclk_q, (int, float)) and not isinstance(bclk_q, bool):
        if abs(float(bclk_q) - 100.0) >= 0.5:
            parts.append(f"BCLK {_format_num(bclk_q)}")

    # 4. Primary timings if present: e.g. "CL30-36-36-76" or "CL30"
    tcl = tn.get("tcl")
    trcd = tn.get("trcd")
    trp = tn.get("trp")
    tras = tn.get("tras")
    if isinstance(tcl, int):
        if all(isinstance(v, int) for v in (trcd, trp, tras)):
            parts.append(f"CL{tcl}-{trcd}-{trp}-{tras}")
        else:
            parts.append(f"CL{tcl}")

    # 5. BIOS version: e.g. "BIOS 2403"
    bios_ver = sm.get("bios_version")
    if bios_ver:
        parts.append(f"BIOS {bios_ver}")

    if parts:
        return " · ".join(parts)

    # Graceful fallback if neither RAM nor BIOS was readable
    fallback_bits = [str(v) for v in (sm.get("cpu_version"), sm.get("board_product")) if v]
    return " · ".join(fallback_bits) if fallback_bits else None


def build_hardware_snapshot(
    smbios: Mapping[str, Any] | None,
    hwinfo_tuning: Mapping[str, Any] | None = None,
    *,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Normalize SMBIOS + HWiNFO tuning state and compute deterministic SHA-256 ``snapshot_hash``.

    Only stable configuration state enters ``config_json`` (and therefore ``snapshot_hash``):
    - SMBIOS CPU/board/BIOS/DIMM topology & configured RAM speed.
    - Quantized (5 MHz) MCLK/UCLK/FCLK, UCLK:MCLK ratio, and exact integer primary timings.

    Instantaneous rails/voltages, power limits, unrounded clocks, and timestamps are stored
    strictly in ``raw_sources_json`` for auditability without fragmenting the config hash.
    """
    sm = dict(smbios) if isinstance(smbios, Mapping) else {}
    tn = dict(hwinfo_tuning) if isinstance(hwinfo_tuning, Mapping) else {}

    mclk_q = _quantize_clock_5mhz(tn.get("mclk_mhz"))
    uclk_q = _quantize_clock_5mhz(tn.get("uclk_mhz"))
    fclk_q = _quantize_clock_5mhz(tn.get("fclk_mhz"))
    bclk_q = _quantize_clock_half_mhz(tn.get("bclk_mhz"))
    ratio = tn.get("uclk_mclk_ratio")
    if ratio is None and mclk_q is not None and uclk_q is not None:
        ratio = _compute_uclk_mclk_ratio(float(mclk_q), float(uclk_q))

    config_obj: dict[str, Any] = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "smbios": {
            "cpu_version": sm.get("cpu_version"),
            "cpu_manufacturer": sm.get("cpu_manufacturer"),
            "cpu_socket": sm.get("cpu_socket"),
            "cpu_core_count": sm.get("cpu_core_count"),
            "cpu_thread_count": sm.get("cpu_thread_count"),
            "board_manufacturer": sm.get("board_manufacturer"),
            "board_product": sm.get("board_product"),
            "board_version": sm.get("board_version"),
            "bios_vendor": sm.get("bios_vendor"),
            "bios_version": sm.get("bios_version"),
            "bios_release_date": sm.get("bios_release_date"),
            "memory_type": sm.get("memory_type"),
            "dimm_count": sm.get("dimm_count"),
            "total_ram_gb": sm.get("total_ram_gb"),
            "configured_ram_mts": sm.get("configured_ram_mts"),
            "dimms": _canonical_dimm_list(sm.get("dimms")),
        },
        "tuning_config": {
            "mclk_mhz": mclk_q,
            "uclk_mhz": uclk_q,
            "fclk_mhz": fclk_q,
            "bclk_mhz": bclk_q,
            "uclk_mclk_ratio": ratio,
            "tcl": _parse_timing_int(tn.get("tcl")),
            "trcd": _parse_timing_int(tn.get("trcd")),
            "trp": _parse_timing_int(tn.get("trp")),
            "tras": _parse_timing_int(tn.get("tras")),
            "trc": _parse_timing_int(tn.get("trc")),
            "trfc": _parse_timing_int(tn.get("trfc")),
            "command_rate": _parse_timing_int(tn.get("command_rate")),
        },
    }

    canonical_config_json = json.dumps(config_obj, sort_keys=True, separators=(",", ":"))
    snapshot_hash = hashlib.sha256(canonical_config_json.encode("utf-8")).hexdigest()
    summary_label = _build_summary_label(config_obj)
    ts = str(created_at).strip() if created_at else _utc_now_iso()

    raw_sources_obj: dict[str, Any] = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "captured_at": ts,
        "smbios": sm,
        "hwinfo_tuning": tn,
    }
    raw_sources_json = json.dumps(raw_sources_obj, sort_keys=True, separators=(",", ":"))

    return {
        "snapshot_hash": snapshot_hash,
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "created_at": ts,
        "summary_label": summary_label,
        "config": config_obj,
        "config_json": canonical_config_json,
        "raw_sources": raw_sources_obj,
        "raw_sources_json": raw_sources_json,
    }


def collect_hardware_snapshot(
    *,
    hwinfo_sensors: Any = None,
    hwinfo_sdb_by_id: Mapping[str, Any] | None = None,
    force_smbios_refresh: bool = False,
) -> dict[str, Any] | None:
    """Collect SMBIOS (cached once per process) + optional HWiNFO tuning snapshot.

    Returns ``None`` only if neither SMBIOS nor HWiNFO yielded any usable hardware data.
    Never raises.
    """
    try:
        smbios = collect_smbios_snapshot(force_refresh=force_smbios_refresh)
    except Exception as exc:
        smbios = {**_empty_smbios_fields(), "available": False, "error": str(exc)}

    mem_type = str(smbios.get("memory_type") or "").upper()
    is_ddr = (not mem_type) or ("DDR" in mem_type)

    try:
        hwinfo_tuning = (
            extract_hwinfo_tuning_snapshot(
                hwinfo_sensors,
                sdb_by_id=hwinfo_sdb_by_id,
                is_ddr=is_ddr,
            )
            if hwinfo_sensors is not None
            else None
        )
    except Exception:
        hwinfo_tuning = None

    has_smbios = bool(smbios.get("available"))
    has_hwinfo = bool(hwinfo_tuning and hwinfo_tuning.get("available"))
    if not has_smbios and not has_hwinfo:
        return None

    return build_hardware_snapshot(smbios, hwinfo_tuning)


# ============================================================================
# 4-Domain Component Profile Business Vault Resolver & Snapshot Verification
# ============================================================================

COMPONENT_DOMAIN_ORDER: tuple[str, ...] = ("motherboard", "ram", "cpu", "gpu")
COMPONENT_DOMAIN_LABELS: dict[str, str] = {
    "motherboard": "Motherboard",
    "ram": "RAM",
    "cpu": "CPU",
    "gpu": "GPU",
}
COMPONENT_DOMAIN_SHORT: dict[str, str] = {
    "motherboard": "MB",
    "ram": "RAM",
    "cpu": "CPU",
    "gpu": "GPU",
}


def _unwrap_snapshot_parts(snapshot: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Extract ``(smbios_cfg, tuning_cfg, raw_hwinfo)`` from any Step 1 snapshot dict or DB row."""
    if not isinstance(snapshot, Mapping):
        return {}, {}, {}
    cfg = snapshot.get("config")
    if not isinstance(cfg, Mapping) and isinstance(snapshot.get("config_json"), str):
        try:
            cfg = json.loads(snapshot["config_json"])
        except (TypeError, ValueError, json.JSONDecodeError):
            cfg = {}
    if not isinstance(cfg, Mapping):
        cfg = {}

    raw = snapshot.get("raw_sources")
    if not isinstance(raw, Mapping) and isinstance(snapshot.get("raw_sources_json"), str):
        try:
            raw = json.loads(snapshot["raw_sources_json"])
        except (TypeError, ValueError, json.JSONDecodeError):
            raw = {}
    if not isinstance(raw, Mapping):
        raw = {}

    sm = cfg.get("smbios") if isinstance(cfg.get("smbios"), Mapping) else raw.get("smbios")
    tn_cfg = cfg.get("tuning_config") if isinstance(cfg.get("tuning_config"), Mapping) else {}
    tn_raw = raw.get("hwinfo_tuning") if isinstance(raw.get("hwinfo_tuning"), Mapping) else {}
    return (
        dict(sm) if isinstance(sm, Mapping) else {},
        dict(tn_cfg),
        dict(tn_raw),
    )


def _profile_satellite(profile: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the satellite dict for a component profile (accepting either nested ``satellite`` or flat dict)."""
    if not isinstance(profile, Mapping):
        return {}
    sat = profile.get("satellite")
    if isinstance(sat, Mapping):
        return dict(sat)
    return dict(profile)


def format_component_profile_badge(profile: Mapping[str, Any] | None, *, domain: str | None = None) -> str:
    """Format a concise single-line pill badge for a component profile in any of the 4 domains."""
    if not isinstance(profile, Mapping):
        return ""
    name = str(profile.get("name") or "").strip()
    if name:
        return name

    dom = str(domain or profile.get("domain") or "").strip().lower()
    sat = _profile_satellite(profile)
    segs: list[str] = []

    if dom == "motherboard":
        bios = _clean_smbios_str(sat.get("bios_version"))
        if bios:
            segs.append(f"BIOS {bios}")
        bclk = _opt_finite_float(sat.get("bclk_mhz"))
        mode = str(sat.get("bclk_mode") or "").strip().lower()
        if bclk is not None and bclk > 0 and abs(bclk - 100.0) >= 0.5:
            lbl = "eCLK" if mode == "async_eclk" else "BCLK"
            segs.append(f"{lbl} {_format_num(bclk)}")
        elif mode == "async_eclk":
            segs.append("Async eCLK")
        if sat.get("rebar_enabled") is not None:
            segs.append("ReBAR On" if int(sat["rebar_enabled"]) else "ReBAR Off")
    elif dom == "ram":
        head: list[str] = []
        ram_mts = _opt_finite_float(sat.get("ram_mts"))
        if ram_mts is not None and ram_mts > 0:
            mts_i = int(round(ram_mts))
            head.append(f"DDR5-{mts_i}" if mts_i >= 4400 else f"{mts_i} MT/s")
        ratio = str(sat.get("uclk_mclk_ratio") or "").strip()
        if ratio:
            head.append(ratio)
        pt = str(sat.get("primary_timings") or "").strip()
        if pt:
            nums = re.findall(r"\d+", pt)
            if nums:
                head.append(f"CL{nums[0]}")
        if head:
            segs.append(" ".join(head))
        fclk = _opt_finite_float(sat.get("fclk_mhz"))
        if fclk is not None and fclk > 0:
            segs.append(f"FCLK {_format_num(fclk)}")
    elif dom == "cpu":
        pbo = str(sat.get("pbo_mode") or "").strip()
        bo = sat.get("boost_override_mhz")
        if pbo:
            if bo is not None and int(bo) != 0:
                segs.append(f"PBO {pbo} {int(bo):+d}" if pbo.lower() != "stock" else pbo)
            else:
                segs.append(pbo if pbo.lower() == "stock" else f"PBO {pbo}")
        elif bo is not None and int(bo) != 0:
            segs.append(f"Boost {int(bo):+d} MHz")
        co = str(sat.get("co_summary") or "").strip()
        if co:
            segs.append(co)
        if sat.get("smt_enabled") is not None and int(sat["smt_enabled"]) == 0:
            segs.append("SMT Off")
    elif dom == "gpu":
        c_off = sat.get("core_offset_mhz")
        m_off = sat.get("mem_offset_mhz")
        vf_cap = sat.get("core_vf_cap_mhz")
        if c_off is not None and int(c_off) != 0:
            segs.append(f"{int(c_off):+d} Core")
        if m_off is not None and int(m_off) != 0:
            segs.append(f"{int(m_off):+d} Mem")
        if vf_cap is not None and int(vf_cap) > 0:
            segs.append(f"Cap {int(vf_cap)} MHz")
        pl = _opt_finite_float(sat.get("power_limit_pct"))
        if pl is not None and pl > 0 and abs(pl - 100.0) >= 0.5:
            segs.append(f"PL {_format_num(pl)}%")
    return " · ".join(segs)


def resolve_effective_profiles(
    linked_profiles: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Business Vault resolver: compute deterministic effective clocks and cross-domain
    interactions across linked ``motherboard``, ``ram``, ``cpu``, and ``gpu`` profiles."""
    lp = linked_profiles if isinstance(linked_profiles, Mapping) else {}
    mb_prof = lp.get("motherboard") if isinstance(lp.get("motherboard"), Mapping) else None
    ram_prof = lp.get("ram") if isinstance(lp.get("ram"), Mapping) else None
    cpu_prof = lp.get("cpu") if isinstance(lp.get("cpu"), Mapping) else None
    gpu_prof = lp.get("gpu") if isinstance(lp.get("gpu"), Mapping) else None

    mb_sat = _profile_satellite(mb_prof)
    ram_sat = _profile_satellite(ram_prof)
    cpu_sat = _profile_satellite(cpu_prof)
    gpu_sat = _profile_satellite(gpu_prof)

    bios_version = _clean_smbios_str(mb_sat.get("bios_version"))
    bclk_mhz = _opt_finite_float(mb_sat.get("bclk_mhz"))
    if bclk_mhz is not None and bclk_mhz <= 0.0:
        bclk_mhz = None
    bclk_mode_raw = str(mb_sat.get("bclk_mode") or "").strip().lower()
    bclk_mode = bclk_mode_raw if bclk_mode_raw in ("sync", "async_eclk") else None

    ram_mts_raw = _opt_finite_float(ram_sat.get("ram_mts"))
    ram_mts = int(round(ram_mts_raw)) if (ram_mts_raw is not None and ram_mts_raw > 0) else None
    mclk_mhz = _opt_finite_float(ram_sat.get("mclk_mhz"))
    if mclk_mhz is not None and mclk_mhz <= 0.0:
        mclk_mhz = None
    uclk_ratio = _clean_smbios_str(ram_sat.get("uclk_mclk_ratio"))
    fclk_mhz = _opt_finite_float(ram_sat.get("fclk_mhz"))
    if fclk_mhz is not None and fclk_mhz <= 0.0:
        fclk_mhz = None
    primary_timings = _clean_smbios_str(ram_sat.get("primary_timings"))
    secondary_timings = _clean_smbios_str(ram_sat.get("secondary_timings"))

    nom_mclk_calc = mclk_mhz if mclk_mhz is not None else ((ram_mts / 2.0) if ram_mts is not None else None)
    bclk_ratio = (bclk_mhz / 100.0) if (bclk_mhz is not None and bclk_mhz > 0.0) else 1.0

    def _uclk_from_mclk(m_val: float | None, ratio_str: str | None) -> float | None:
        if m_val is None or not ratio_str:
            return None
        r_low = ratio_str.strip().lower()
        if r_low == "1:1":
            return round(m_val, 2)
        if r_low == "1:2":
            return round(m_val / 2.0, 2)
        return None

    interactions: list[str] = []
    delta_pct = (bclk_ratio - 1.0) * 100.0

    if bclk_mode == "sync" and bclk_mhz is not None and abs(bclk_ratio - 1.0) >= 0.002:
        eff_ram_mts = int(round(ram_mts * bclk_ratio)) if ram_mts is not None else None
        eff_mclk_mhz = round(nom_mclk_calc * bclk_ratio, 2) if nom_mclk_calc is not None else None
        eff_uclk_mhz = _uclk_from_mclk(eff_mclk_mhz, uclk_ratio)
        eff_fclk_mhz = round(fclk_mhz * bclk_ratio, 2) if fclk_mhz is not None else None
        cpu_clock_scale = round(bclk_ratio, 6)
        eff_bits: list[str] = []
        if eff_ram_mts is not None:
            eff_bits.append(f"DDR5-{eff_ram_mts}" if eff_ram_mts >= 4400 else f"{eff_ram_mts} MT/s")
        if eff_mclk_mhz is not None and eff_ram_mts is None:
            eff_bits.append(f"MCLK {_format_num(eff_mclk_mhz)}")
        if eff_fclk_mhz is not None:
            eff_bits.append(f"FCLK {_format_num(eff_fclk_mhz)}")
        tail = f" -> effective {' / '.join(eff_bits)}" if eff_bits else ""
        interactions.append(
            f"Sync BCLK {_format_num(bclk_mhz)} MHz scales RAM/UCLK/FCLK ({delta_pct:+.1f}%){tail}"
        )
    elif bclk_mode == "async_eclk" and bclk_mhz is not None and abs(bclk_ratio - 1.0) >= 0.002:
        eff_ram_mts = ram_mts
        eff_mclk_mhz = round(nom_mclk_calc, 2) if nom_mclk_calc is not None else None
        eff_uclk_mhz = _uclk_from_mclk(eff_mclk_mhz, uclk_ratio)
        eff_fclk_mhz = round(fclk_mhz, 2) if fclk_mhz is not None else None
        cpu_clock_scale = round(bclk_ratio, 6)
        interactions.append(
            f"Async eCLK {_format_num(bclk_mhz)} MHz scales CPU only ({delta_pct:+.1f}%); RAM/IMC unscaled"
        )
    else:
        eff_ram_mts = ram_mts
        eff_mclk_mhz = round(nom_mclk_calc, 2) if nom_mclk_calc is not None else None
        eff_uclk_mhz = _uclk_from_mclk(eff_mclk_mhz, uclk_ratio)
        eff_fclk_mhz = round(fclk_mhz, 2) if fclk_mhz is not None else None
        cpu_clock_scale = 1.0

    domain_badges: dict[str, str] = {}
    for dom in COMPONENT_DOMAIN_ORDER:
        prof = lp.get(dom)
        if isinstance(prof, Mapping):
            b = format_component_profile_badge(prof, domain=dom)
            if b:
                domain_badges[dom] = b

    summary_badge = " · ".join(domain_badges[d] for d in COMPONENT_DOMAIN_ORDER if d in domain_badges)

    return {
        "nominal": {
            "bios_version": bios_version,
            "agesa_version": _clean_smbios_str(mb_sat.get("agesa_version")),
            "bclk_mhz": bclk_mhz,
            "bclk_mode": bclk_mode,
            "rebar_enabled": mb_sat.get("rebar_enabled"),
            "spread_spectrum": mb_sat.get("spread_spectrum"),
            "ram_mts": ram_mts,
            "mclk_mhz": mclk_mhz,
            "uclk_mclk_ratio": uclk_ratio,
            "fclk_mhz": fclk_mhz,
            "primary_timings": primary_timings,
            "secondary_timings": secondary_timings,
            "pbo_mode": _clean_smbios_str(cpu_sat.get("pbo_mode")),
            "boost_override_mhz": cpu_sat.get("boost_override_mhz"),
            "co_summary": _clean_smbios_str(cpu_sat.get("co_summary")),
            "ppt_w": _opt_finite_float(cpu_sat.get("ppt_w")),
            "tdc_a": _opt_finite_float(cpu_sat.get("tdc_a")),
            "edc_a": _opt_finite_float(cpu_sat.get("edc_a")),
            "smt_enabled": cpu_sat.get("smt_enabled"),
            "core_offset_mhz": gpu_sat.get("core_offset_mhz"),
            "core_vf_cap_mhz": gpu_sat.get("core_vf_cap_mhz"),
            "mem_offset_mhz": gpu_sat.get("mem_offset_mhz"),
            "power_limit_pct": _opt_finite_float(gpu_sat.get("power_limit_pct")),
            "voltage_mv": _opt_finite_float(gpu_sat.get("voltage_mv")),
        },
        "effective": {
            "bios_version": bios_version,
            "bclk_mhz": bclk_mhz,
            "bclk_mode": bclk_mode,
            "ram_mts": eff_ram_mts,
            "mclk_mhz": eff_mclk_mhz,
            "uclk_mhz": eff_uclk_mhz,
            "uclk_mclk_ratio": uclk_ratio,
            "fclk_mhz": eff_fclk_mhz,
            "primary_timings": primary_timings,
            "secondary_timings": secondary_timings,
        },
        "cpu_clock_scale": cpu_clock_scale,
        "interactions": interactions,
        "domain_badges": domain_badges,
        "summary_badge": summary_badge,
    }


def build_component_profiles_from_snapshot(
    snapshot: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Extract pre-filled ``motherboard`` and ``ram`` component profile dicts from a Step 1 snapshot,
    automatically detecting ``sync`` vs. ``async_eclk`` BCLK scaling when non-100 MHz BCLK is observed."""
    sm, tn_cfg, tn_raw = _unwrap_snapshot_parts(snapshot)

    obs_mclk_val = tn_cfg.get("mclk_mhz")
    if obs_mclk_val is None:
        obs_mclk_val = _quantize_clock_5mhz(tn_raw.get("mclk_mhz"))
    obs_mclk = float(obs_mclk_val) if obs_mclk_val is not None else None

    obs_fclk_val = tn_cfg.get("fclk_mhz")
    if obs_fclk_val is None:
        obs_fclk_val = _quantize_clock_5mhz(tn_raw.get("fclk_mhz"))
    obs_fclk = float(obs_fclk_val) if obs_fclk_val is not None else None

    obs_bclk_val = tn_cfg.get("bclk_mhz")
    if obs_bclk_val is None:
        obs_bclk_val = _quantize_clock_half_mhz(tn_raw.get("bclk_mhz"))
    obs_bclk = float(obs_bclk_val) if obs_bclk_val is not None else None

    uclk_ratio = tn_cfg.get("uclk_mclk_ratio") or tn_raw.get("uclk_mclk_ratio")
    uclk_mclk_ratio = str(uclk_ratio).strip() if uclk_ratio not in (None, "") else None

    cfg_mts = sm.get("configured_ram_mts")
    smbios_ram_mts: int | None = None
    if isinstance(cfg_mts, int) and cfg_mts > 0:
        smbios_ram_mts = cfg_mts
    elif isinstance(cfg_mts, Mapping) and isinstance(cfg_mts.get("max"), int) and cfg_mts["max"] > 0:
        smbios_ram_mts = int(cfg_mts["max"])

    # Auto-detect sync BCLK vs async eCLK and recover nominal unscaled RAM/IMC clocks
    bclk_mode: str | None = None
    nom_mclk = obs_mclk
    nom_fclk = obs_fclk

    if obs_bclk is not None and abs(obs_bclk - 100.0) >= 0.5:
        scale = obs_bclk / 100.0
        if smbios_ram_mts is not None and obs_mclk is not None:
            sm_half = smbios_ram_mts / 2.0
            if abs(obs_mclk - sm_half) <= 15.0:
                bclk_mode = "async_eclk"
                nom_mclk = float(round(obs_mclk))
            elif abs(obs_mclk - sm_half * scale) <= 20.0:
                bclk_mode = "sync"
                nom_mclk = float(round(obs_mclk / scale))
                if obs_fclk is not None:
                    nom_fclk = float(round(obs_fclk / scale))
            else:
                bclk_mode = None
    elif obs_bclk is not None:
        bclk_mode = "sync"

    ram_mts = smbios_ram_mts
    if ram_mts is None and nom_mclk is not None and nom_mclk > 0:
        ram_mts = int(round(nom_mclk * 2.0))

    tcl = _parse_timing_int(tn_cfg.get("tcl") if tn_cfg.get("tcl") is not None else tn_raw.get("tcl"))
    trcd = _parse_timing_int(tn_cfg.get("trcd") if tn_cfg.get("trcd") is not None else tn_raw.get("trcd"))
    trp = _parse_timing_int(tn_cfg.get("trp") if tn_cfg.get("trp") is not None else tn_raw.get("trp"))
    tras = _parse_timing_int(tn_cfg.get("tras") if tn_cfg.get("tras") is not None else tn_raw.get("tras"))
    trc = _parse_timing_int(tn_cfg.get("trc") if tn_cfg.get("trc") is not None else tn_raw.get("trc"))
    trfc = _parse_timing_int(tn_cfg.get("trfc") if tn_cfg.get("trfc") is not None else tn_raw.get("trfc"))
    cr = _parse_timing_int(
        tn_cfg.get("command_rate") if tn_cfg.get("command_rate") is not None else tn_raw.get("command_rate")
    )

    primary_timings: str | None = None
    if all(v is not None for v in (tcl, trcd, trp, tras)):
        primary_timings = f"{tcl}-{trcd}-{trp}-{tras}"
    elif tcl is not None:
        primary_timings = f"CL{tcl}"

    sec_parts: list[str] = []
    if trc is not None:
        sec_parts.append(f"tRC {trc}")
    if trfc is not None:
        sec_parts.append(f"tRFC {trfc}")
    if cr is not None:
        sec_parts.append(f"{cr}T")
    secondary_timings: str | None = " · ".join(sec_parts) if sec_parts else None

    bios_version = _clean_smbios_str(sm.get("bios_version"))
    mem_type = _clean_smbios_str(sm.get("memory_type")) or ("DDR5" if (ram_mts and ram_mts >= 4400) else None)

    result: dict[str, dict[str, Any]] = {}

    # Motherboard domain profile
    if bios_version is not None or obs_bclk is not None:
        mb_bits: list[str] = []
        if bios_version:
            mb_bits.append(f"BIOS {bios_version}")
        if obs_bclk is not None and abs(obs_bclk - 100.0) >= 0.5:
            lbl = "eCLK" if bclk_mode == "async_eclk" else "BCLK"
            mb_bits.append(f"{lbl} {_format_num(obs_bclk)}")
        elif obs_bclk is not None:
            mb_bits.append("Stock BCLK")
        result["motherboard"] = {
            "domain": "motherboard",
            "name": " · ".join(mb_bits) or "Motherboard Profile",
            "satellite": {
                "bios_version": bios_version,
                "agesa_version": None,
                "bclk_mhz": obs_bclk,
                "bclk_mode": bclk_mode,
                "rebar_enabled": None,
                "spread_spectrum": None,
            },
            "extra_json": None,
            "notes": None,
        }

    # RAM domain profile
    if any(v is not None for v in (ram_mts, nom_mclk, uclk_mclk_ratio, nom_fclk, primary_timings, secondary_timings)):
        head_bits: list[str] = []
        if mem_type and ram_mts:
            head_bits.append(f"{mem_type}-{ram_mts}")
        elif ram_mts:
            head_bits.append(f"RAM-{ram_mts}")
        if uclk_mclk_ratio:
            head_bits.append(uclk_mclk_ratio)
        if tcl is not None:
            head_bits.append(f"CL{tcl}")
        ram_segs: list[str] = []
        if head_bits:
            ram_segs.append(" ".join(head_bits))
        if nom_fclk is not None:
            ram_segs.append(f"FCLK {_format_num(nom_fclk)}")
        result["ram"] = {
            "domain": "ram",
            "name": " · ".join(ram_segs) or "RAM Profile",
            "satellite": {
                "ram_mts": ram_mts,
                "mclk_mhz": nom_mclk,
                "uclk_mclk_ratio": uclk_mclk_ratio,
                "fclk_mhz": nom_fclk,
                "primary_timings": primary_timings,
                "secondary_timings": secondary_timings,
            },
            "extra_json": None,
            "notes": None,
        }

    return result


def _normalize_timing_digits(val: Any) -> tuple[int, ...]:
    if val in (None, ""):
        return ()
    return tuple(int(m) for m in re.findall(r"\d+", str(val)))


def verify_profiles_against_snapshot(
    linked_profiles: Mapping[str, Mapping[str, Any]] | None,
    observed_snapshot: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Audit each linked component profile domain against an observed SMBIOS + HWiNFO snapshot,
    respecting Sync BCLK vs. Async eCLK effective-clock physics. Strictly advisory (never blocks capture)."""
    lp = {
        str(k).strip().lower(): v
        for k, v in (linked_profiles.items() if isinstance(linked_profiles, Mapping) else ())
        if isinstance(v, Mapping)
    }
    if not lp:
        return {
            "status": "unverifiable",
            "matched": [],
            "mismatches": [],
            "unverifiable": [],
            "per_domain": {},
            "domain_chips": [],
            "resolved": resolve_effective_profiles({}),
            "summary": "No component profiles attached",
        }

    resolved = resolve_effective_profiles(lp)
    nom = resolved["nominal"]
    eff = resolved["effective"]
    sm, tn_cfg, tn_raw = _unwrap_snapshot_parts(observed_snapshot)

    all_matched: list[dict[str, Any]] = []
    all_mismatches: list[dict[str, Any]] = []
    all_unverifiable: list[dict[str, Any]] = []
    per_domain: dict[str, dict[str, Any]] = {}
    domain_chips: list[str] = []
    total_machine_unverifiable = 0

    def _finalize_domain(
        dom: str,
        d_matched: list[dict[str, Any]],
        d_mismatches: list[dict[str, Any]],
        d_unverifiable: list[dict[str, Any]],
        d_machine_unv: int,
    ) -> None:
        nonlocal total_machine_unverifiable
        total_machine_unverifiable += d_machine_unv
        if d_mismatches:
            d_status = "mismatch"
        elif not d_matched:
            d_status = "unverifiable"
        elif d_machine_unv > 0:
            d_status = "partial"
        else:
            d_status = "match"
        per_domain[dom] = {
            "domain": dom,
            "profile_id": lp[dom].get("id"),
            "profile_name": lp[dom].get("name"),
            "status": d_status,
            "matched": d_matched,
            "mismatches": d_mismatches,
            "unverifiable": d_unverifiable,
        }
        all_matched.extend(d_matched)
        all_mismatches.extend(d_mismatches)
        all_unverifiable.extend(d_unverifiable)
        short = COMPONENT_DOMAIN_SHORT[dom]
        if d_status == "mismatch":
            domain_chips.append(f"{short} MISMATCH")
        elif d_status == "match":
            domain_chips.append(f"{short} \u2713")
        elif d_status == "partial":
            domain_chips.append(f"{short} ~")
        else:
            domain_chips.append(f"{short} ?")

    # 1. Motherboard Domain
    if "motherboard" in lp:
        d_m: list[dict[str, Any]] = []
        d_x: list[dict[str, Any]] = []
        d_u: list[dict[str, Any]] = []
        d_mu = 0
        mb_sat = _profile_satellite(lp["motherboard"])

        exp_bios = _clean_smbios_str(mb_sat.get("bios_version"))
        if exp_bios:
            obs_bios = _clean_smbios_str(sm.get("bios_version"))
            if not obs_bios:
                d_mu += 1
                d_u.append({"domain": "motherboard", "field": "bios_version", "label": "BIOS", "expected": exp_bios, "reason": "not_observed"})
            elif obs_bios.lower() == exp_bios.lower():
                d_m.append({"domain": "motherboard", "field": "bios_version", "label": "BIOS", "expected": exp_bios, "observed": obs_bios})
            else:
                d_x.append({"domain": "motherboard", "field": "bios_version", "label": "BIOS", "expected": exp_bios, "observed": obs_bios})

        exp_bclk = _opt_finite_float(mb_sat.get("bclk_mhz"))
        if exp_bclk is not None and exp_bclk > 0:
            obs_bclk = _opt_finite_float(tn_raw.get("bclk_mhz"))
            if obs_bclk is None:
                obs_bclk = _opt_finite_float(tn_cfg.get("bclk_mhz"))
            exp_s = f"{_format_num(exp_bclk)} MHz"
            if obs_bclk is None:
                d_mu += 1
                d_u.append({"domain": "motherboard", "field": "bclk_mhz", "label": "BCLK", "expected": exp_s, "reason": "hwinfo_unavailable"})
            elif abs(obs_bclk - exp_bclk) <= 0.5:
                d_m.append({"domain": "motherboard", "field": "bclk_mhz", "label": "BCLK", "expected": exp_s, "observed": f"{obs_bclk:.2f} MHz"})
            else:
                d_x.append({"domain": "motherboard", "field": "bclk_mhz", "label": "BCLK", "expected": exp_s, "observed": f"{obs_bclk:.2f} MHz"})

        for mk, ml in (("agesa_version", "AGESA"), ("rebar_enabled", "ReBAR"), ("spread_spectrum", "Spread Spectrum")):
            mv = mb_sat.get(mk)
            if mv not in (None, ""):
                d_u.append({"domain": "motherboard", "field": mk, "label": ml, "expected": str(mv), "reason": "manual_only"})

        _finalize_domain("motherboard", d_m, d_x, d_u, d_mu)

    # 2. RAM Domain (SMBIOS nominal strap + HWiNFO resolved effective MCLK/UCLK/FCLK + Timings)
    if "ram" in lp:
        d_m = []
        d_x = []
        d_u = []
        d_mu = 0
        ram_sat = _profile_satellite(lp["ram"])

        exp_ram_nom = _opt_finite_float(ram_sat.get("ram_mts"))
        if exp_ram_nom is not None and exp_ram_nom > 0:
            sm_mts = sm.get("configured_ram_mts")
            obs_sm_ram: float | None = None
            if isinstance(sm_mts, (int, float)) and not isinstance(sm_mts, bool) and sm_mts > 0:
                obs_sm_ram = float(sm_mts)
            elif isinstance(sm_mts, Mapping) and isinstance(sm_mts.get("max"), (int, float)):
                obs_sm_ram = float(sm_mts["max"])

            if obs_sm_ram is not None:
                exp_s = f"{int(round(exp_ram_nom))} MT/s"
                if abs(obs_sm_ram - exp_ram_nom) <= 20.0:
                    d_m.append({"domain": "ram", "field": "ram_mts", "label": "RAM Speed", "expected": exp_s, "observed": f"{int(round(obs_sm_ram))} MT/s"})
                else:
                    d_x.append({"domain": "ram", "field": "ram_mts", "label": "RAM Speed", "expected": exp_s, "observed": f"{int(round(obs_sm_ram))} MT/s"})
            else:
                obs_mclk_fb = _opt_finite_float(tn_raw.get("mclk_mhz")) or _opt_finite_float(tn_cfg.get("mclk_mhz"))
                eff_ram_target = _opt_finite_float(eff.get("ram_mts")) or exp_ram_nom
                exp_s = f"{int(round(eff_ram_target))} MT/s"
                if obs_mclk_fb is None:
                    d_mu += 1
                    d_u.append({"domain": "ram", "field": "ram_mts", "label": "RAM Speed", "expected": exp_s, "reason": "not_observed"})
                elif abs(obs_mclk_fb * 2.0 - eff_ram_target) <= 25.0:
                    d_m.append({"domain": "ram", "field": "ram_mts", "label": "RAM Speed", "expected": exp_s, "observed": f"{int(round(obs_mclk_fb * 2.0))} MT/s"})
                else:
                    d_x.append({"domain": "ram", "field": "ram_mts", "label": "RAM Speed", "expected": exp_s, "observed": f"{int(round(obs_mclk_fb * 2.0))} MT/s"})

        exp_mclk_eff = _opt_finite_float(eff.get("mclk_mhz"))
        declared_mclk = _opt_finite_float(ram_sat.get("mclk_mhz"))
        if exp_mclk_eff is not None and exp_mclk_eff > 0 and (declared_mclk is not None or exp_ram_nom is not None):
            obs_mclk = _opt_finite_float(tn_raw.get("mclk_mhz"))
            if obs_mclk is None:
                obs_mclk = _opt_finite_float(tn_cfg.get("mclk_mhz"))
            exp_s = f"{_format_num(exp_mclk_eff)} MHz"
            if obs_mclk is None:
                if declared_mclk is not None:
                    d_mu += 1
                    d_u.append({"domain": "ram", "field": "mclk_mhz", "label": "MCLK", "expected": exp_s, "reason": "hwinfo_unavailable"})
            elif abs(obs_mclk - exp_mclk_eff) <= 15.0:
                d_m.append({"domain": "ram", "field": "mclk_mhz", "label": "MCLK", "expected": exp_s, "observed": f"{obs_mclk:.1f} MHz"})
            else:
                d_x.append({"domain": "ram", "field": "mclk_mhz", "label": "MCLK", "expected": exp_s, "observed": f"{obs_mclk:.1f} MHz"})

        exp_ratio = _clean_smbios_str(ram_sat.get("uclk_mclk_ratio"))
        if exp_ratio:
            obs_ratio_raw = tn_raw.get("uclk_mclk_ratio") or tn_cfg.get("uclk_mclk_ratio")
            obs_ratio = str(obs_ratio_raw).strip() if obs_ratio_raw not in (None, "") else ""
            if not obs_ratio:
                d_mu += 1
                d_u.append({"domain": "ram", "field": "uclk_mclk_ratio", "label": "UCLK:MCLK", "expected": exp_ratio, "reason": "hwinfo_unavailable"})
            elif obs_ratio.lower() == exp_ratio.lower():
                d_m.append({"domain": "ram", "field": "uclk_mclk_ratio", "label": "UCLK:MCLK", "expected": exp_ratio, "observed": obs_ratio})
            else:
                d_x.append({"domain": "ram", "field": "uclk_mclk_ratio", "label": "UCLK:MCLK", "expected": exp_ratio, "observed": obs_ratio})

        exp_fclk_eff = _opt_finite_float(eff.get("fclk_mhz"))
        if exp_fclk_eff is not None and exp_fclk_eff > 0:
            obs_fclk = _opt_finite_float(tn_raw.get("fclk_mhz"))
            if obs_fclk is None:
                obs_fclk = _opt_finite_float(tn_cfg.get("fclk_mhz"))
            exp_s = f"{_format_num(exp_fclk_eff)} MHz"
            if obs_fclk is None:
                d_mu += 1
                d_u.append({"domain": "ram", "field": "fclk_mhz", "label": "FCLK", "expected": exp_s, "reason": "hwinfo_unavailable"})
            elif abs(obs_fclk - exp_fclk_eff) <= 10.0:
                d_m.append({"domain": "ram", "field": "fclk_mhz", "label": "FCLK", "expected": exp_s, "observed": f"{obs_fclk:.1f} MHz"})
            else:
                d_x.append({"domain": "ram", "field": "fclk_mhz", "label": "FCLK", "expected": exp_s, "observed": f"{obs_fclk:.1f} MHz"})

        exp_pt_raw = _clean_smbios_str(ram_sat.get("primary_timings"))
        if exp_pt_raw:
            exp_digits = _normalize_timing_digits(exp_pt_raw)
            obs_t_vals = [
                _parse_timing_int(tn_raw.get(k) if tn_raw.get(k) is not None else tn_cfg.get(k))
                for k in ("tcl", "trcd", "trp", "tras")
            ]
            if not exp_digits:
                d_u.append({"domain": "ram", "field": "primary_timings", "label": "Timings", "expected": exp_pt_raw, "reason": "manual_only"})
            else:
                n_cmp = min(len(exp_digits), len(obs_t_vals))
                obs_prefix = [obs_t_vals[i] for i in range(n_cmp)]
                if any(v is None for v in obs_prefix):
                    d_mu += 1
                    d_u.append({"domain": "ram", "field": "primary_timings", "label": "Timings", "expected": exp_pt_raw, "reason": "hwinfo_unavailable"})
                else:
                    obs_tuple = tuple(int(v) for v in obs_prefix if v is not None)
                    obs_fmt = "-".join(str(v) for v in obs_tuple)
                    if exp_digits[:n_cmp] == obs_tuple:
                        d_m.append({"domain": "ram", "field": "primary_timings", "label": "Timings", "expected": "-".join(str(v) for v in exp_digits), "observed": obs_fmt})
                    else:
                        d_x.append({"domain": "ram", "field": "primary_timings", "label": "Timings", "expected": "-".join(str(v) for v in exp_digits), "observed": obs_fmt})

        sec_t = _clean_smbios_str(ram_sat.get("secondary_timings"))
        if sec_t:
            d_u.append({"domain": "ram", "field": "secondary_timings", "label": "Secondary Timings", "expected": sec_t, "reason": "manual_only"})

        _finalize_domain("ram", d_m, d_x, d_u, d_mu)

    # 3. CPU Domain (check sensor-readable PBO limits when available; manual fields honestly unverifiable)
    if "cpu" in lp:
        d_m = []
        d_x = []
        d_u = []
        d_mu = 0
        cpu_sat = _profile_satellite(lp["cpu"])
        for sat_k, raw_k, lbl, unit, tol in (
            ("ppt_w", "cpu_ppt_limit_w", "PPT", "W", 5.0),
            ("tdc_a", "cpu_tdc_limit_a", "TDC", "A", 5.0),
            ("edc_a", "cpu_edc_limit_a", "EDC", "A", 5.0),
            ("boost_override_mhz", "cpu_boost_override_mhz", "Boost Override", "MHz", 10.0),
        ):
            exp_v = _opt_finite_float(cpu_sat.get(sat_k))
            if exp_v is None:
                continue
            obs_v = _opt_finite_float(tn_raw.get(raw_k))
            exp_s = f"{_format_num(exp_v)} {unit}"
            if obs_v is None:
                d_mu += 1
                d_u.append({"domain": "cpu", "field": sat_k, "label": lbl, "expected": exp_s, "reason": "hwinfo_unavailable"})
            elif abs(obs_v - exp_v) <= tol:
                d_m.append({"domain": "cpu", "field": sat_k, "label": lbl, "expected": exp_s, "observed": f"{_format_num(obs_v)} {unit}"})
            else:
                d_x.append({"domain": "cpu", "field": sat_k, "label": lbl, "expected": exp_s, "observed": f"{_format_num(obs_v)} {unit}"})

        for mk, ml in (("pbo_mode", "PBO Mode"), ("co_summary", "Curve Optimizer"), ("smt_enabled", "SMT")):
            mv = cpu_sat.get(mk)
            if mv not in (None, ""):
                d_u.append({"domain": "cpu", "field": mk, "label": ml, "expected": str(mv), "reason": "manual_only"})

        _finalize_domain("cpu", d_m, d_x, d_u, d_mu)

    # 4. GPU Domain (manual/driver-side OC settings honestly reported as unverifiable)
    if "gpu" in lp:
        d_u = []
        gpu_sat = _profile_satellite(lp["gpu"])
        for mk, ml, unit in (
            ("core_offset_mhz", "GPU Core Offset", "MHz"),
            ("core_vf_cap_mhz", "GPU V/F Cap", "MHz"),
            ("mem_offset_mhz", "GPU Mem Offset", "MHz"),
            ("power_limit_pct", "GPU Power Limit", "%"),
            ("voltage_mv", "GPU Voltage", "mV"),
        ):
            mv = gpu_sat.get(mk)
            if mv not in (None, ""):
                d_u.append({"domain": "gpu", "field": mk, "label": ml, "expected": f"{mv} {unit}", "reason": "manual_only"})
        _finalize_domain("gpu", [], [], d_u, 0)

    if all_mismatches:
        status = "mismatch"
        exp_bits = [f"{m['label']} {m['expected']}" for m in all_mismatches]
        obs_bits = [f"{m['label']} {m['observed']}" for m in all_mismatches]
        summary = f"Expected {', '.join(exp_bits)} · observed {', '.join(obs_bits)}"
    elif not all_matched:
        status = "unverifiable"
        summary = "Unverifiable (manual-only profiles or live SMBIOS/HWiNFO sensors unavailable)"
    elif total_machine_unverifiable > 0:
        status = "partial"
        ok_bits = [f"{m['label']} {m['observed']}" for m in all_matched]
        miss_bits = [u["label"] for u in all_unverifiable if u.get("reason") != "manual_only"]
        summary = f"Partial check ({', '.join(ok_bits)} verified; {', '.join(miss_bits)} unavailable)"
    else:
        status = "match"
        ok_bits = [f"{m['label']} {m['observed']}" for m in all_matched]
        summary = f"Profiles verified ({' · '.join(ok_bits)})"

    return {
        "status": status,
        "matched": all_matched,
        "mismatches": all_mismatches,
        "unverifiable": all_unverifiable,
        "per_domain": per_domain,
        "domain_chips": domain_chips,
        "resolved": resolved,
        "summary": summary,
    }
