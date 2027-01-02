"""Single source of truth for System Profile normalization and observed sat_run_environment confound detection."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import math
import re
from typing import Any


# Matches a trailing parenthetical numeric GPU driver version, e.g. " (621.47)", " (572.83)", " (25.3.1)".
# Intentionally does NOT match tuning annotations like "(Undervolt 0.890V)" or "(Stock)".
_TRAILING_DRIVER_SUFFIX_RX = re.compile(r"\s*\(\s*(\d{2,4}(?:\.\d+)+)\s*\)\s*$")


def extract_trailing_driver_suffix(text: str | None) -> tuple[str, str | None]:
    """Split a trailing parenthetical numeric driver version off a hardware label.

    Example:
        "RTX 5090 / Ryzen 7 9800X3D (621.47)" -> ("RTX 5090 / Ryzen 7 9800X3D", "621.47")
        "RTX 5090 Undervolt (0.890V)"         -> ("RTX 5090 Undervolt (0.890V)", None)
    """
    raw = str(text or "").strip()
    if not raw:
        return "", None
    m = _TRAILING_DRIVER_SUFFIX_RX.search(raw)
    if not m:
        return raw, None
    driver = m.group(1).strip()
    cleaned = raw[: m.start()].strip()
    return cleaned, (driver or None)


def format_system_profile_label(profile: dict[str, Any] | None) -> str:
    """Format a hardware+tuning System Profile cleanly without baking in GPU driver versions."""
    if not isinstance(profile, dict):
        return ""
    gpu = str(profile.get("gpu") or "").strip()
    cpu = str(profile.get("cpu") or "").strip()
    ram = str(profile.get("ram") or "").strip()
    tuning = str(profile.get("tuning_notes") or "").strip()

    base = " / ".join(p for p in (gpu, cpu) if p)
    extras: list[str] = []
    if ram:
        extras.append(ram)
    if tuning:
        extras.append(tuning)
    if extras:
        return f"{base} ({', '.join(extras)})" if base else ", ".join(extras)
    return base


def safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def dominant_str(values: Sequence[str | None]) -> str | None:
    cleaned = [str(v).strip() for v in values if v and str(v).strip()]
    if not cleaned:
        return None
    counts = Counter(cleaned)
    best = max(counts.values())
    for item in cleaned:
        if counts[item] == best:
            return item
    return cleaned[0]


_safe_float = safe_float
_dominant_str = dominant_str


def _fmt_hz(val: float) -> str:
    rounded = round(float(val))
    if abs(float(val) - rounded) < 0.15:
        return f"{int(rounded)} Hz"
    return f"{float(val):.1f} Hz"


def compute_environment_confounds(runs_or_envs: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Analyze observed sat_run_environment snapshots across runs of a Test Case and flag confounds.

    Accepts either a list of run dicts (carrying an optional ``run_environment`` dict) or raw
    ``sat_run_environment`` dicts. Returns ``None`` if no runs carry observed environment snapshots.
    """
    envs: list[dict[str, Any]] = []
    for item in runs_or_envs or ():
        if not isinstance(item, dict):
            continue
        env = item.get("run_environment") if "run_environment" in item else item
        if isinstance(env, dict) and any(
            env.get(k) not in (None, "")
            for k in (
                "gpu_driver_version",
                "gpu_name",
                "os_version",
                "display_resolution",
                "display_refresh_hz",
                "cpu_name",
                "graphics_api",
            )
        ):
            envs.append(env)

    if not envs:
        return None

    def _distinct_ordered(key: str) -> list[str]:
        seen_low: set[str] = set()
        out: list[str] = []
        for e in envs:
            s = str(e.get(key) or "").strip()
            if not s:
                continue
            low = s.lower()
            if low not in seen_low:
                seen_low.add(low)
                out.append(s)
        return out

    unique_drivers = _distinct_ordered("gpu_driver_version")
    unique_os = _distinct_ordered("os_version")
    unique_res = _distinct_ordered("display_resolution")
    unique_gpus = _distinct_ordered("gpu_name")
    unique_apis = _distinct_ordered("graphics_api")

    hz_vals = [v for v in (_safe_float(e.get("display_refresh_hz")) for e in envs) if v is not None and v > 0]
    distinct_hz_labels: list[str] = []
    if hz_vals:
        for v in hz_vals:
            lbl = _fmt_hz(v)
            if lbl not in distinct_hz_labels:
                distinct_hz_labels.append(lbl)

    warnings: list[dict[str, Any]] = []
    if len(envs) >= 2:
        if len(unique_drivers) > 1:
            joined = " vs. ".join(unique_drivers[:4])
            if len(unique_drivers) > 4:
                joined += f" (+{len(unique_drivers) - 4})"
            warnings.append(
                {
                    "kind": "mixed_gpu_drivers",
                    "severity": "warn",
                    "badge": f"Mixed GPU Drivers ({joined})",
                    "detail": (
                        f"Runs in this case were captured on {len(unique_drivers)} different GPU driver versions "
                        f"({joined}). Consider splitting into separate driver-pinned test cases."
                    ),
                }
            )

        if len(unique_os) > 1:
            joined = " vs. ".join(unique_os[:3])
            if len(unique_os) > 3:
                joined += f" (+{len(unique_os) - 3})"
            warnings.append(
                {
                    "kind": "os_build_drift",
                    "severity": "warn",
                    "badge": f"OS Build Drift ({len(unique_os)})",
                    "detail": f"Observed OS version changed across runs: {joined}.",
                }
            )

        if len(hz_vals) >= 2 and (max(hz_vals) - min(hz_vals)) > 1.0:
            hz_joined = " vs. ".join(distinct_hz_labels[:4])
            warnings.append(
                {
                    "kind": "refresh_rate_mismatch",
                    "severity": "warn",
                    "badge": f"Refresh Rate Mismatch ({hz_joined})",
                    "detail": (
                        f"Observed active display refresh rate varied across runs ({hz_joined}). "
                        "Verify display mode / VRR configuration between runs."
                    ),
                }
            )

        if len(unique_res) > 1:
            res_joined = " vs. ".join(unique_res[:3])
            warnings.append(
                {
                    "kind": "resolution_mismatch",
                    "severity": "warn",
                    "badge": f"Resolution Mismatch ({res_joined})",
                    "detail": f"Observed active display resolution varied across runs ({res_joined}).",
                }
            )

    dom_hz: float | None = None
    if hz_vals:
        dom_hz_lbl = _dominant_str([_fmt_hz(v) for v in hz_vals])
        dom_hz = next((v for v in hz_vals if _fmt_hz(v) == dom_hz_lbl), hz_vals[0])

    return {
        "observed_run_count": len(envs),
        "unique_gpu_drivers": unique_drivers,
        "unique_gpu_names": unique_gpus,
        "unique_os_versions": unique_os,
        "unique_resolutions": unique_res,
        "unique_refresh_rates": distinct_hz_labels,
        "unique_graphics_apis": unique_apis,
        "dominant_gpu_driver": _dominant_str([e.get("gpu_driver_version") for e in envs]),
        "dominant_gpu_name": _dominant_str([e.get("gpu_name") for e in envs]),
        "dominant_os_version": _dominant_str([e.get("os_version") for e in envs]),
        "dominant_display_resolution": _dominant_str([e.get("display_resolution") for e in envs]),
        "dominant_display_refresh_hz": dom_hz,
        "dominant_graphics_api": _dominant_str([e.get("graphics_api") for e in envs]),
        "warnings": warnings,
        "has_warnings": bool(warnings),
    }


def format_run_environment_tooltip(env: dict[str, Any] | None) -> str:
    """Format a multi-line tooltip summarizing one observed sat_run_environment record."""
    if not isinstance(env, dict):
        return ""
    lines = ["Observed Host Environment"]
    if env.get("gpu_name") or env.get("gpu_driver_version"):
        g_bits = [str(env["gpu_name"]).strip()] if env.get("gpu_name") else []
        if env.get("gpu_driver_version"):
            g_bits.append(f"Driver {str(env['gpu_driver_version']).strip()}")
        lines.append("GPU: " + " · ".join(g_bits))
    if env.get("cpu_name"):
        lines.append(f"CPU: {str(env['cpu_name']).strip()}")
    if env.get("os_version"):
        lines.append(f"OS: {str(env['os_version']).strip()}")
    if env.get("display_resolution") or env.get("display_refresh_hz") or env.get("display_name"):
        d_bits: list[str] = []
        if env.get("display_name"):
            d_bits.append(str(env["display_name"]).strip())
        if env.get("display_resolution"):
            d_bits.append(str(env["display_resolution"]).strip())
        hz = _safe_float(env.get("display_refresh_hz"))
        if hz is not None and hz > 0:
            d_bits.append(_fmt_hz(hz))
        lines.append("Display: " + " · ".join(d_bits))
    if env.get("graphics_api"):
        lines.append(f"Graphics API: {str(env['graphics_api']).strip()}")
    if env.get("capture_source"):
        lines.append(f"Capture Source: {str(env['capture_source']).strip()}")
    return "\n".join(lines)
