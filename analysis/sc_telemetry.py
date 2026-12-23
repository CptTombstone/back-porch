"""Single source of truth for Star Citizen telemetry codecs, formatting, confound checks, and Chart Studio pills."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json
import math
from typing import Any
import zlib


SC_SDK_VERSION = "sc-5.0.4"
SC_SERIES_ENCODING = "json_zlib"

# Confound thresholds (Case-level consistency checks across >= 2 runs)
SC_SFPS_SPREAD_WARN_THRESHOLD = 8.0
SC_SFPS_LOW_WARN_THRESHOLD = 15.0
SC_MENU_OPEN_WARN_PCT = 5.0


def encode_sc_series(ticks: Sequence[dict[str, Any]]) -> bytes:
    """Serialize 1 Hz Star Citizen telemetry ticks into compact zlib-compressed JSON bytes."""
    payload = json.dumps(list(ticks), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return zlib.compress(payload, level=6)


def decode_sc_series(blob: bytes | memoryview, encoding: str = SC_SERIES_ENCODING) -> list[dict[str, Any]]:
    """Decode compressed Star Citizen 1 Hz telemetry series BLOB back into a list of tick dicts."""
    if not blob:
        return []
    raw = bytes(blob)
    if encoding == "json_zlib":
        raw = zlib.decompress(raw)
    elif encoding != "json":
        raise ValueError(f"Unsupported SC telemetry series encoding: {encoding}")
    parsed = json.loads(raw.decode("utf-8"))
    return parsed if isinstance(parsed, list) else []


def short_shard_id(shard_id: str | None, shard_name: str | None = None, *, max_len: int = 18) -> str:
    """Return a compact, scannable shard identifier (full ID belongs in tooltip)."""
    name = str(shard_name or "").strip()
    sid = str(shard_id or "").strip()
    if name:
        return name if len(name) <= max_len else (name[: max_len - 1] + "…")
    if not sid:
        return "—"
    if len(sid) <= max_len:
        return sid
    # Preserve meaningful tail/prefix of CIG shard IDs (e.g. pub_use1b_..._042 or UUIDs)
    parts = [p for p in sid.replace("-", "_").split("_") if p]
    if len(parts) >= 3:
        compact = f"{parts[0]}_{parts[1]}…{parts[-1]}"
        if len(compact) <= max_len + 4:
            return compact
    return f"{sid[:8]}…{sid[-6:]}"


def leaf_location(hierarchy: str | None) -> str:
    """Return the innermost display location from a 'System > Planet > City' hierarchy."""
    raw = str(hierarchy or "").strip()
    if not raw:
        return ""
    parts = [p.strip() for p in raw.split(">") if p.strip()]
    return parts[-1] if parts else raw


def format_sc_location_compact(hierarchy: str | None) -> str:
    """Return a compact 'Root › Leaf' location string suitable for Chart Studio metadata pills."""
    raw = str(hierarchy or "").strip()
    if not raw:
        return ""
    parts = [p.strip() for p in raw.split(">") if p.strip()]
    if not parts:
        return raw
    if len(parts) == 1:
        return parts[0]
    return f"{parts[0]} › {parts[-1]}"


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _dominant_str(values: Sequence[str | None]) -> str | None:
    cleaned = [str(v).strip() for v in values if v and str(v).strip()]
    if not cleaned:
        return None
    counts = Counter(cleaned)
    # Break ties deterministically by first occurrence
    best_count = max(counts.values())
    for item in cleaned:
        if counts[item] == best_count:
            return item
    return cleaned[0]


def compute_sc_case_confounds(runs_or_metas: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Analyze Star Citizen telemetry across runs in a Test Case and flag experimental confounds.

    Accepts either a list of run dicts (with optional ``sc_telemetry`` key) or raw
    ``sat_sc_telemetry_meta`` dicts. Returns ``None`` if no runs carry SC telemetry.
    """
    metas: list[dict[str, Any]] = []
    for item in runs_or_metas or ():
        if not isinstance(item, dict):
            continue
        m = item.get("sc_telemetry") if "sc_telemetry" in item else item
        if isinstance(m, dict) and (m.get("capture_id") is not None or m.get("sample_count") is not None):
            metas.append(m)

    if not metas:
        return None

    unique_shards: list[str] = list(
        dict.fromkeys(str(m["shard_id"]).strip() for m in metas if m.get("shard_id") and str(m["shard_id"]).strip())
    )
    unique_locations: list[str] = list(
        dict.fromkeys(
            str(m["location_hierarchy"]).strip()
            for m in metas
            if m.get("location_hierarchy") and str(m["location_hierarchy"]).strip()
        )
    )
    unique_modes: list[str] = list(
        dict.fromkeys(
            str(m["game_mode"]).strip() for m in metas if m.get("game_mode") and str(m["game_mode"]).strip()
        )
    )

    sfps_avgs = [v for v in (_safe_float(m.get("server_fps_avg")) for m in metas) if v is not None]
    ping_avgs = [v for v in (_safe_float(m.get("ping_ms_avg")) for m in metas) if v is not None]
    loss_avgs = [v for v in (_safe_float(m.get("packet_loss_pct_avg")) for m in metas) if v is not None]
    menu_pcts = [v for v in (_safe_float(m.get("menu_open_pct")) for m in metas) if v is not None]
    debug_enabled_count = sum(1 for m in metas if int(m.get("debug_info_enabled") or 0) > 0)

    sfps_min_avg = min(sfps_avgs) if sfps_avgs else None
    sfps_max_avg = max(sfps_avgs) if sfps_avgs else None
    sfps_mean_avg = (sum(sfps_avgs) / len(sfps_avgs)) if sfps_avgs else None
    ping_mean_avg = (sum(ping_avgs) / len(ping_avgs)) if ping_avgs else None
    loss_mean_avg = (sum(loss_avgs) / len(loss_avgs)) if loss_avgs else None
    menu_max_pct = max(menu_pcts) if menu_pcts else None

    warnings: list[dict[str, Any]] = []
    if len(metas) >= 2:
        if len(unique_shards) > 1:
            shard_list = ", ".join(short_shard_id(s) for s in unique_shards[:4])
            if len(unique_shards) > 4:
                shard_list += f" (+{len(unique_shards) - 4})"
            warnings.append(
                {
                    "kind": "mixed_shards",
                    "severity": "warn",
                    "badge": f"Mixed Shards ({len(unique_shards)})",
                    "detail": f"Runs spanned {len(unique_shards)} different Star Citizen shards: {shard_list}.",
                }
            )

        if sfps_min_avg is not None and sfps_max_avg is not None:
            spread = sfps_max_avg - sfps_min_avg
            if spread > SC_SFPS_SPREAD_WARN_THRESHOLD:
                warnings.append(
                    {
                        "kind": "server_fps_divergence",
                        "severity": "warn",
                        "badge": f"sFPS Spread Δ{spread:.1f}",
                        "detail": (
                            f"Server FPS diverged across runs ({sfps_min_avg:.1f}–{sfps_max_avg:.1f} sFPS, "
                            f"spread {spread:.1f} > {SC_SFPS_SPREAD_WARN_THRESHOLD:.0f} sFPS)."
                        ),
                    }
                )

        if sfps_min_avg is not None and sfps_min_avg < SC_SFPS_LOW_WARN_THRESHOLD:
            low_n = sum(1 for v in sfps_avgs if v < SC_SFPS_LOW_WARN_THRESHOLD)
            warnings.append(
                {
                    "kind": "low_server_fps",
                    "severity": "danger" if sfps_min_avg < 10.0 else "warn",
                    "badge": f"Low sFPS ({sfps_min_avg:.1f})",
                    "detail": (
                        f"{low_n} of {len(sfps_avgs)} run(s) had degraded server tickrate "
                        f"(< {SC_SFPS_LOW_WARN_THRESHOLD:.0f} sFPS avg; min {sfps_min_avg:.1f} sFPS)."
                    ),
                }
            )

        if len(unique_locations) > 1:
            loc_list = ", ".join(leaf_location(loc) for loc in unique_locations[:4])
            if len(unique_locations) > 4:
                loc_list += f" (+{len(unique_locations) - 4})"
            warnings.append(
                {
                    "kind": "location_mismatch",
                    "severity": "warn",
                    "badge": f"Mixed Locations ({len(unique_locations)})",
                    "detail": f"Runs were captured in different Star Citizen locations: {loc_list}.",
                }
            )

        if menu_max_pct is not None and menu_max_pct > SC_MENU_OPEN_WARN_PCT:
            menu_runs = sum(1 for v in menu_pcts if v > SC_MENU_OPEN_WARN_PCT)
            warnings.append(
                {
                    "kind": "menu_open",
                    "severity": "warn",
                    "badge": f"Menu Open ({menu_max_pct:.0f}%)",
                    "detail": (
                        f"{menu_runs} run(s) had the Star Citizen pause menu open for > "
                        f"{SC_MENU_OPEN_WARN_PCT:.0f}% of ticks (peak {menu_max_pct:.1f}%)."
                    ),
                }
            )

    dom_shard_id = _dominant_str([m.get("shard_id") for m in metas])
    dom_shard_name = _dominant_str(
        [m.get("shard_name") for m in metas if not dom_shard_id or m.get("shard_id") == dom_shard_id]
    )

    return {
        "run_count": len(metas),
        "debug_enabled_count": debug_enabled_count,
        "has_warnings": bool(warnings),
        "warnings": warnings,
        "unique_shards": unique_shards,
        "unique_locations": unique_locations,
        "unique_game_modes": unique_modes,
        "consistent_shard": len(unique_shards) == 1,
        "consistent_location": len(unique_locations) == 1,
        "consistent_game_mode": len(unique_modes) == 1,
        "dominant_shard_id": dom_shard_id,
        "dominant_shard_name": dom_shard_name,
        "dominant_location": _dominant_str([m.get("location_hierarchy") for m in metas]),
        "dominant_game_mode": _dominant_str([m.get("game_mode") for m in metas]),
        "dominant_vehicle": _dominant_str([m.get("vehicle_name") for m in metas]),
        "server_fps_min_avg": round(sfps_min_avg, 2) if sfps_min_avg is not None else None,
        "server_fps_max_avg": round(sfps_max_avg, 2) if sfps_max_avg is not None else None,
        "server_fps_mean_avg": round(sfps_mean_avg, 2) if sfps_mean_avg is not None else None,
        "ping_ms_mean_avg": round(ping_mean_avg, 2) if ping_mean_avg is not None else None,
        "packet_loss_pct_mean_avg": round(loss_mean_avg, 3) if loss_mean_avg is not None else None,
        "menu_open_max_pct": round(menu_max_pct, 2) if menu_max_pct is not None else None,
    }


def build_sc_chart_studio_pill(cases: Sequence[dict[str, Any]]) -> str | None:
    """Build a compact Chart Studio metadata pill when included cases share consistent SC context.

    Example: ``SC: Stanton › Orison · sFPS 29.4 · Ping 28 ms``
    Returns ``None`` if no cases have SC telemetry or if any included case lacks consistent context.
    """
    if not cases:
        return None
    summaries = [tc.get("sc_telemetry_summary") for tc in cases]
    if not all(isinstance(s, dict) and int(s.get("run_count") or 0) > 0 for s in summaries):
        return None

    all_locs: set[str] = set()
    all_shards: set[str] = set()
    all_modes: set[str] = set()
    sfps_vals: list[float] = []
    ping_vals: list[float] = []
    shard_names: list[str] = []

    for s in summaries:
        assert isinstance(s, dict)
        all_locs.update(str(x).strip() for x in (s.get("unique_locations") or ()) if str(x).strip())
        all_shards.update(str(x).strip() for x in (s.get("unique_shards") or ()) if str(x).strip())
        all_modes.update(str(x).strip() for x in (s.get("unique_game_modes") or ()) if str(x).strip())
        if s.get("dominant_shard_name"):
            shard_names.append(str(s["dominant_shard_name"]).strip())
        if s.get("server_fps_mean_avg") is not None:
            sfps_vals.append(float(s["server_fps_mean_avg"]))
        if s.get("ping_ms_mean_avg") is not None:
            ping_vals.append(float(s["ping_ms_mean_avg"]))

    parts: list[str] = []
    if len(all_locs) == 1:
        parts.append(format_sc_location_compact(next(iter(all_locs))))
    elif len(all_modes) == 1:
        parts.append(next(iter(all_modes)))

    if len(all_shards) == 1 and not parts:
        parts.append(f"Shard {short_shard_id(next(iter(all_shards)), _dominant_str(shard_names))}")

    if not parts:
        # Require at least one consistent location, mode, or shard across all included cases
        return None

    if sfps_vals:
        parts.append(f"sFPS {sum(sfps_vals) / len(sfps_vals):.1f}")
    if ping_vals:
        parts.append(f"Ping {sum(ping_vals) / len(ping_vals):.0f} ms")
    if len(all_shards) == 1 and len(parts) <= 3:
        sn = short_shard_id(next(iter(all_shards)), _dominant_str(shard_names), max_len=14)
        if not any(sn in p for p in parts):
            parts.append(f"Shard {sn}")

    return "SC: " + " · ".join(parts)
