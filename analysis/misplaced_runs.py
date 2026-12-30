"""Two-tier Misplaced-Run Detector (pure, batch-friendly, zero DB I/O).

Tier 1 (Deterministic Context Signals — High Confidence):
  1. Hardware snapshot vs. linked component profiles (via ``verify_profiles_against_snapshot``)
  2. Executable / application identity (``game_exe`` / ``app_exe`` vs. ``app_executable``)
  3. Observed display resolution, refresh rate, and pinned GPU driver (``sat_run_environment``)
  4. Game context / telemetry location (Star Citizen ``location_hierarchy`` vs. case ``scene_name`` / majority)
  5. Frame Generation multiplier consistency (``display_fps / present_fps`` vs. declared FG multiplier)

Tier 2 (Outcome / Performance Signals — Strictly Corroborating / Advisory):
  - Robust median + MAD / IQR deviation for primary FPS and latency.
  - Hard scientific guardrail: NEVER emits ``"misplaced_likely"`` or a ``suggested_case_id``
    without at least one Tier 1 context mismatch and a strictly better-fitting Tier 1 candidate.
    Pure performance outliers with clean Tier 1 context are capped at ``"metric_outlier"``
    with ``suggested_case_id = None``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import re
from typing import Any

from analysis.environment import safe_float as _safe_float
from analysis.sc_telemetry import leaf_location
from capture.hw_snapshot import verify_profiles_against_snapshot


# Tolerances & statistical guardrails
REFRESH_RATE_TOLERANCE_HZ = 2.0
FG_MULTIPLIER_TOLERANCE = 0.35
FG_UNOBSERVABLE_RATIO_TOLERANCE = 0.15
TIER2_OUTLIER_MIN_RUNS = 4
TIER2_OUTLIER_MAD_MULT = 4.5
TIER2_OUTLIER_REL_DELTA = 0.15
TIER2_ZERO_MAD_REL_DELTA = 0.25
TIER2_PROXIMITY_SIGMA = 3.0
TIER2_PROXIMITY_REL = 0.15

_RES_RX = re.compile(r"(\d{3,5})\s*[xX×]\s*(\d{3,5})")


def _norm_exe(raw: Any) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return ""
    name = Path(txt.replace("\\", "/")).name.strip().lower()
    if name.endswith(".exe"):
        name = name[:-4]
    return name


def _norm_text(raw: Any) -> str:
    txt = str(raw or "").strip().lower()
    return re.sub(r"\s+", " ", txt)


def _norm_alnum(raw: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(raw or "").strip().lower()).strip()


def _parse_resolution(raw: Any) -> tuple[int, int] | None:
    if isinstance(raw, (tuple, list)) and len(raw) == 2:
        w = _safe_float(raw[0])
        h = _safe_float(raw[1])
        if w and h and w > 0 and h > 0:
            return int(round(w)), int(round(h))
        return None
    m = _RES_RX.search(str(raw or ""))
    if not m:
        return None
    w_i, h_i = int(m.group(1)), int(m.group(2))
    return (w_i, h_i) if (w_i > 0 and h_i > 0) else None


def _capture_id(cap: Mapping[str, Any]) -> int | None:
    for key in ("id", "run_id", "capture_id"):
        val = cap.get(key)
        if val is not None and not isinstance(val, bool):
            try:
                return int(val)
            except (TypeError, ValueError):
                continue
    return None


def _extract_run_exe(cap: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(normalized_exe_stem, raw_display_exe)`` from a capture/run dict."""
    for key in ("game_exe", "app_exe", "observed_exe"):
        raw = str(cap.get(key) or "").strip()
        if raw:
            norm = _norm_exe(raw)
            if norm:
                return norm, Path(raw.replace("\\", "/")).name
    pm_ft = cap.get("pm_frametime")
    if isinstance(pm_ft, Mapping):
        raw = str(pm_ft.get("app_exe") or "").strip()
        if raw:
            norm = _norm_exe(raw)
            if norm:
                return norm, Path(raw.replace("\\", "/")).name
    return "", ""


def _extract_run_env(cap: Mapping[str, Any]) -> dict[str, Any]:
    env = cap.get("run_environment")
    out: dict[str, Any] = dict(env) if isinstance(env, Mapping) else {}
    for key in ("display_resolution", "display_refresh_hz", "gpu_driver_version"):
        if out.get(key) in (None, "") and cap.get(key) not in (None, ""):
            out[key] = cap.get(key)
    return out


def _extract_run_sc_location(cap: Mapping[str, Any]) -> str:
    sc = cap.get("sc_telemetry")
    if isinstance(sc, Mapping):
        loc = str(sc.get("location_hierarchy") or "").strip()
        if loc:
            return loc
    return str(cap.get("location_hierarchy") or "").strip()


def _extract_run_fps_pair(cap: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """Return ``(display_fps, present_fps)`` from explicit FPS fields or frametime ms columns."""
    disp_fps = _safe_float(cap.get("display_fps"))
    pres_fps = _safe_float(cap.get("present_fps"))
    if disp_fps is not None and disp_fps <= 0:
        disp_fps = None
    if pres_fps is not None and pres_fps <= 0:
        pres_fps = None

    ft_sources: list[Mapping[str, Any]] = [cap]
    for nested_k in ("frame_time", "pm_frametime"):
        nested = cap.get(nested_k)
        if isinstance(nested, Mapping):
            ft_sources.append(nested)

    if disp_fps is None:
        for src in ft_sources:
            ms = _safe_float(src.get("avg_ms_between_display_change"))
            if ms is None:
                ms = _safe_float(src.get("avg_disp_ms"))
            if ms is not None and ms > 0:
                disp_fps = 1000.0 / ms
                break

    if pres_fps is None:
        for src in ft_sources:
            ms = _safe_float(src.get("avg_ms_between_presents"))
            if ms is None:
                ms = _safe_float(src.get("avg_present_ms"))
            if ms is not None and ms > 0:
                pres_fps = 1000.0 / ms
                break

    return disp_fps, pres_fps


def _extract_run_primary_metrics(cap: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """Return ``(primary_fps, primary_latency_ms)`` for Tier 2 distribution checks."""
    disp_fps, pres_fps = _extract_run_fps_pair(cap)
    fps = _safe_float(cap.get("avg_fps"))
    if fps is None or fps <= 0:
        fps = _safe_float(cap.get("fps"))
    if fps is None or fps <= 0:
        fps = disp_fps if disp_fps is not None else pres_fps

    lat = _safe_float(cap.get("latency_ms"))
    if lat is None or lat <= 0:
        lat = _safe_float(cap.get("geomean"))
    if (lat is None or lat <= 0) and isinstance(cap.get("stats"), Mapping):
        lat = _safe_float(cap["stats"].get("geomean"))
    if lat is not None and lat <= 0:
        lat = None

    return fps, lat


def _case_declared_fg_info(tc: Mapping[str, Any]) -> tuple[float | None, str, str]:
    """Return ``(expected_multiplier_or_None, label, stack_signature)`` for a case's Frame Gen config.

    Returns ``(None, ..., ...)`` when FG ratio is not deterministically observable (e.g., adaptive FG
    or external-app Frame Gen like LSFG whose generated frames bypass in-game PresentMon hooks).
    """
    stack = tc.get("tech_stack") or []
    fg_stages: list[Mapping[str, Any]] = []
    for st in stack:
        if not isinstance(st, Mapping):
            continue
        is_fg = bool(st.get("generates_frames")) or str(st.get("stage_category") or "").lower() == "frame_gen"
        if not is_fg:
            continue
        mode = str(st.get("mode") or "ON").strip().upper()
        if mode == "OFF":
            continue
        fg_stages.append(st)

    if not fg_stages:
        return 1.0, "Baseline (1x)", "baseline"

    # If any active FG stage is adaptive/dynamic or external app (e.g. LSFG), skip ratio check
    for st in fg_stages:
        mode = str(st.get("mode") or "ON").strip().upper()
        layer = str(st.get("integration_layer") or "").strip().upper()
        name = str(st.get("technology_name") or st.get("name") or "").strip()
        if mode in ("ADAPTIVE", "DYNAMIC") or layer == "EXTERNAL_APP" or name.upper() == "LSFG":
            return None, name or "External/Adaptive FG", f"skip:{name.lower()}"

    st0 = fg_stages[-1]
    name = str(st0.get("technology_name") or st0.get("name") or "FG").strip()
    mult = _safe_float(st0.get("multiplier"))
    if mult is None or mult <= 0:
        mult = 2.0
    mult_lbl = f"{name} X{int(round(mult))}" if abs(mult - round(mult)) < 1e-6 else f"{name} {mult:g}x"
    sig = f"{name.lower()}:{round(mult, 2)}"
    return float(mult), mult_lbl, sig


def _format_case_label(tc: Mapping[str, Any], profiles: Mapping[str, Mapping[str, Any]] | None = None) -> str:
    """Build a compact, scannable case label for misplaced-run suggestions."""
    cid = int(tc["id"])
    parts: list[str] = []

    scene = str(tc.get("scene_name") or "").strip()
    if scene:
        parts.append(scene)

    # Active pipeline tech summary (FG / upscaler)
    tech_bits: list[str] = []
    for st in tc.get("tech_stack") or ():
        if not isinstance(st, Mapping):
            continue
        mode = str(st.get("mode") or "ON").strip().upper()
        if mode == "OFF":
            continue
        name = str(st.get("technology_name") or st.get("name") or "").strip()
        if not name or name.lower() == "native":
            continue
        mult = _safe_float(st.get("multiplier"))
        if bool(st.get("generates_frames")) and mult and mult > 1.0:
            m_txt = f"X{int(round(mult))}" if abs(mult - round(mult)) < 1e-6 else f"{mult:g}x"
            tech_bits.append(f"{name} {m_txt}")
        else:
            tech_bits.append(name)
    if tech_bits:
        parts.append(" + ".join(tech_bits[:2]))

    # Linked component profile names (e.g. DDR5-4800, BIOS)
    if profiles:
        for dom in ("ram", "motherboard", "cpu", "gpu"):
            p = profiles.get(dom)
            if isinstance(p, Mapping) and str(p.get("name") or "").strip():
                parts.append(str(p["name"]).strip())
                break

    if not parts:
        preset = str(tc.get("app_preset_name") or "").strip()
        app_t = str(tc.get("app_title") or "").strip()
        if preset:
            parts.append(preset)
        elif app_t:
            parts.append(app_t)
        else:
            parts.append("Baseline")

    return f"#{cid} · {' · '.join(parts[:3])}"


def _location_matches(observed_hierarchy: str, target_location: str) -> bool:
    """Return True when ``observed_hierarchy`` (e.g. 'Stanton > Hurston > Lorville') aligns with ``target_location``."""
    obs_raw = str(observed_hierarchy or "").strip()
    tgt_raw = str(target_location or "").strip()
    if not obs_raw or not tgt_raw:
        return False

    obs_norm = _norm_alnum(obs_raw)
    tgt_norm = _norm_alnum(tgt_raw)
    if not obs_norm or not tgt_norm:
        return False
    if obs_norm == tgt_norm:
        return True

    obs_parts = [_norm_alnum(p) for p in obs_raw.split(">") if _norm_alnum(p)]
    tgt_parts = [_norm_alnum(p) for p in tgt_raw.split(">") if _norm_alnum(p)]

    # If target itself is a hierarchy ('System > Planet > Leaf'), require leaf alignment
    if len(tgt_parts) >= 2 and obs_parts:
        return obs_parts[-1] == tgt_parts[-1]

    # Target is a single scene/location label (e.g. 'Hurston', 'Security Post Kareah', 'Lorville')
    if tgt_norm in obs_parts:
        return True

    # Phrase containment (guarded to >= 3 chars to avoid stray 1-2 char matches)
    if len(tgt_norm) >= 3 and re.search(rf"(?:^|\s){re.escape(tgt_norm)}(?:$|\s)", obs_norm):
        return True
    obs_leaf = obs_parts[-1] if obs_parts else obs_norm
    if len(obs_leaf) >= 3 and re.search(rf"(?:^|\s){re.escape(obs_leaf)}(?:$|\s)", tgt_norm):
        return True
    return False


def _median(vals: Sequence[float]) -> float:
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def _mad(vals: Sequence[float], med: float) -> float:
    if not vals:
        return 0.0
    return _median([abs(v - med) for v in vals])


def _iqr(vals: Sequence[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n < 4:
        return 0.0
    q1 = _median(s[: n // 2])
    q3 = _median(s[(n + 1) // 2 :])
    return max(0.0, q3 - q1)


def _robust_scale(vals: Sequence[float], med: float) -> float:
    if len(vals) < 3:
        spread = (max(vals) - min(vals)) if len(vals) == 2 else 0.0
        return max(spread * 0.5, abs(med) * 0.05, 1e-6)
    mad_sigma = 1.4826 * _mad(vals, med)
    iqr_sigma = _iqr(vals) / 1.349
    return max(mad_sigma, iqr_sigma, abs(med) * 0.02, 1e-6)


def _tier2_distance_to_peers(
    fps: float | None,
    lat: float | None,
    peer_fps: Sequence[float],
    peer_lat: Sequence[float],
) -> tuple[float | None, bool]:
    """Return ``(normalized_distance, within_proximity)`` against a case's peer metric values."""
    dists: list[float] = []
    close_any = False
    for val, peers in ((fps, peer_fps), (lat, peer_lat)):
        if val is None or not peers:
            continue
        med = _median(peers)
        if med <= 0:
            continue
        rel = abs(val - med) / abs(med)
        scale = _robust_scale(peers, med)
        z = abs(val - med) / scale
        # Combine robust z-score with relative % so zero-variance peer clusters stay well-behaved
        dists.append(min(z, rel / 0.03))
        if rel <= TIER2_PROXIMITY_REL or (len(peers) >= 3 and z <= TIER2_PROXIMITY_SIGMA):
            close_any = True
    if not dists:
        return None, False
    return sum(dists) / len(dists), close_any


def detect_misplaced_runs(
    cases: Sequence[Mapping[str, Any]],
    captures: Sequence[Mapping[str, Any]],
    *,
    profiles_by_case: Mapping[int, Mapping[str, Mapping[str, Any]]] | None = None,
    snapshots_by_hash: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Detect misplaced runs (Tier 1 context mismatch + better candidate) and metric outliers (Tier 2 advisory).

    All inputs are pre-loaded in memory; zero database I/O is performed.
    Returns ``{capture_or_run_id: finding_dict}`` containing only flagged items.
    """
    if not cases or not captures:
        return {}

    cases_by_id: dict[int, Mapping[str, Any]] = {}
    case_ids_ordered: list[int] = []
    for tc in cases:
        if not isinstance(tc, Mapping) or tc.get("id") is None:
            continue
        cid = int(tc["id"])
        cases_by_id[cid] = tc
        case_ids_ordered.append(cid)

    if not cases_by_id:
        return {}

    prof_map: dict[int, Mapping[str, Mapping[str, Any]]] = {}
    for cid, tc in cases_by_id.items():
        if profiles_by_case and cid in profiles_by_case:
            prof_map[cid] = profiles_by_case[cid] or {}
        elif isinstance(tc.get("component_profiles"), Mapping):
            prof_map[cid] = tc["component_profiles"]
        else:
            prof_map[cid] = {}

    snap_lookup = snapshots_by_hash or {}

    # Pre-extract per-capture features once (O(C))
    parsed_caps: list[dict[str, Any]] = []
    caps_by_case: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for cap in captures:
        if not isinstance(cap, Mapping):
            continue
        rid = _capture_id(cap)
        raw_cid = cap.get("test_case_id")
        if rid is None or raw_cid is None:
            continue
        cid = int(raw_cid)
        if cid not in cases_by_id:
            continue

        snap_hash = str(cap.get("hw_snapshot_hash") or "").strip()
        snap_obj: Mapping[str, Any] | None = None
        if isinstance(cap.get("hw_snapshot"), Mapping):
            snap_obj = cap["hw_snapshot"]
        elif snap_hash and snap_hash in snap_lookup:
            snap_obj = snap_lookup[snap_hash]

        obs_exe_norm, obs_exe_raw = _extract_run_exe(cap)
        env = _extract_run_env(cap)
        obs_res = _parse_resolution(env.get("display_resolution"))
        obs_hz = _safe_float(env.get("display_refresh_hz"))
        if obs_hz is not None and obs_hz <= 0:
            obs_hz = None
        obs_driver = str(env.get("gpu_driver_version") or "").strip()
        obs_sc_loc = _extract_run_sc_location(cap)
        disp_fps, pres_fps = _extract_run_fps_pair(cap)
        fg_ratio = (disp_fps / pres_fps) if (disp_fps is not None and pres_fps is not None and pres_fps > 0) else None
        prim_fps, prim_lat = _extract_run_primary_metrics(cap)

        entry = {
            "id": rid,
            "case_id": cid,
            "snap_hash": snap_hash,
            "snap_obj": snap_obj,
            "exe_norm": obs_exe_norm,
            "exe_raw": obs_exe_raw,
            "res": obs_res,
            "hz": obs_hz,
            "driver": obs_driver,
            "sc_loc": obs_sc_loc,
            "disp_fps": disp_fps,
            "pres_fps": pres_fps,
            "fg_ratio": fg_ratio,
            "fps": prim_fps,
            "lat": prim_lat,
        }
        parsed_caps.append(entry)
        caps_by_case[cid].append(entry)

    if not parsed_caps:
        return {}

    # Pre-extract per-case context constraints & majority statistics once (O(K + C))
    case_meta: dict[int, dict[str, Any]] = {}
    unobservable_fg_sigs: set[str] = set()

    for cid in case_ids_ordered:
        tc = cases_by_id[cid]
        c_caps = caps_by_case.get(cid, [])

        exp_exe_raw = str(tc.get("app_executable") or "").strip()
        exp_exe_norm = _norm_exe(exp_exe_raw)

        res_w = _safe_float(tc.get("tested_resolution_w"))
        res_h = _safe_float(tc.get("tested_resolution_h"))
        exp_res = (int(round(res_w)), int(round(res_h))) if (res_w and res_h and res_w > 0 and res_h > 0) else None

        exp_hz = _safe_float(tc.get("tested_refresh_rate_hz"))
        if exp_hz is not None and exp_hz <= 0:
            exp_hz = None

        exp_driver = str(tc.get("gpu_driver_version") or "").strip()

        # Scene / location target: declared scene_name first, else clean majority (n >= 3, >= 2/3)
        scene_name = str(tc.get("scene_name") or "").strip()
        majority_loc = ""
        if not scene_name:
            sc_locs = [c["sc_loc"] for c in c_caps if c["sc_loc"]]
            if len(sc_locs) >= 3:
                top_loc, top_cnt = Counter(sc_locs).most_common(1)[0]
                if top_cnt >= math.ceil((2.0 * len(sc_locs)) / 3.0):
                    majority_loc = top_loc

        fg_mult, fg_label, fg_sig = _case_declared_fg_info(tc)
        if fg_mult is not None and fg_mult >= 1.5:
            fg_ratios = [c["fg_ratio"] for c in c_caps if c["fg_ratio"] is not None]
            if len(fg_ratios) >= 2:
                one_x_cnt = sum(1 for r in fg_ratios if abs(r - 1.0) <= FG_UNOBSERVABLE_RATIO_TOLERANCE)
                if one_x_cnt > (len(fg_ratios) / 2.0):
                    unobservable_fg_sigs.add(fg_sig)

        case_meta[cid] = {
            "id": cid,
            "label": _format_case_label(tc, prof_map.get(cid)),
            "profiles": prof_map.get(cid) or {},
            "exe_norm": exp_exe_norm,
            "exe_raw": Path(exp_exe_raw.replace("\\", "/")).name if exp_exe_raw else "",
            "res": exp_res,
            "hz": exp_hz,
            "driver": exp_driver,
            "loc_target": scene_name or majority_loc,
            "loc_is_declared": bool(scene_name),
            "fg_mult": fg_mult,
            "fg_label": fg_label,
            "fg_sig": fg_sig,
        }

    # Memoize verify_profiles_against_snapshot by (case_id, snap_hash) to avoid repeated checks
    hw_verify_cache: dict[tuple[int, str], dict[str, Any]] = {}

    def _check_hw(cid: int, cap_entry: dict[str, Any]) -> dict[str, Any] | None:
        profs = case_meta[cid]["profiles"]
        snap = cap_entry["snap_obj"]
        if not profs or not snap:
            return None
        s_key = cap_entry["snap_hash"] or f"obj:{id(snap)}"
        ck = (cid, s_key)
        cached = hw_verify_cache.get(ck)
        if cached is None:
            cached = verify_profiles_against_snapshot(profs, snap)
            hw_verify_cache[ck] = cached
        return cached

    def _eval_tier1(cap_entry: dict[str, Any], cid: int) -> tuple[list[str], list[str]]:
        """Evaluate all Tier 1 deterministic context signals for ``cap_entry`` against ``cid``."""
        cm = case_meta[cid]
        mismatches: list[str] = []
        matches: list[str] = []

        # 1. Hardware Snapshot vs. Component Profiles
        hw_res = _check_hw(cid, cap_entry)
        if hw_res is not None:
            if hw_res.get("mismatches"):
                for m in hw_res["mismatches"]:
                    mismatches.append(f"Hardware: {m['label']} {m['observed']} ≠ {m['expected']}")
            elif hw_res.get("matched"):
                ok_bits = [f"{m['label']} {m['observed']}" for m in hw_res["matched"][:2]]
                matches.append(f"Hardware: {', '.join(ok_bits)}")

        # 2. Executable / App Identity
        if cap_entry["exe_norm"] and cm["exe_norm"]:
            if cap_entry["exe_norm"] == cm["exe_norm"]:
                matches.append(f"App ({cap_entry['exe_raw']})")
            else:
                mismatches.append(f"App {cap_entry['exe_raw']} ≠ {cm['exe_raw']}")

        # 3. Observed Display Resolution / Refresh Rate / Pinned GPU Driver
        if cap_entry["res"] is not None and cm["res"] is not None:
            obs_r = f"{cap_entry['res'][0]}x{cap_entry['res'][1]}"
            exp_r = f"{cm['res'][0]}x{cm['res'][1]}"
            if cap_entry["res"] == cm["res"]:
                matches.append(f"Resolution ({obs_r})")
            else:
                mismatches.append(f"Resolution {obs_r} ≠ {exp_r}")

        if cap_entry["hz"] is not None and cm["hz"] is not None:
            if abs(cap_entry["hz"] - cm["hz"]) <= REFRESH_RATE_TOLERANCE_HZ:
                matches.append(f"Refresh ({cap_entry['hz']:.0f} Hz)")
            else:
                mismatches.append(f"Refresh {cap_entry['hz']:.0f} Hz ≠ {cm['hz']:.0f} Hz")

        if cap_entry["driver"] and cm["driver"]:
            if _norm_text(cap_entry["driver"]) == _norm_text(cm["driver"]):
                matches.append(f"Driver ({cap_entry['driver']})")
            else:
                mismatches.append(f"Driver {cap_entry['driver']} ≠ {cm['driver']}")

        # 4. Game Context / Telemetry Location (e.g., Star Citizen)
        if cap_entry["sc_loc"] and cm["loc_target"]:
            obs_leaf = leaf_location(cap_entry["sc_loc"]) or cap_entry["sc_loc"]
            tgt_leaf = leaf_location(cm["loc_target"]) or cm["loc_target"]
            if _location_matches(cap_entry["sc_loc"], cm["loc_target"]):
                matches.append(f"Location ({obs_leaf})")
            else:
                mismatches.append(f"Location {obs_leaf} ≠ {tgt_leaf}")

        # 5. Frame Generation Multiplier Consistency (Display FPS / Present FPS)
        fg_mult = cm["fg_mult"]
        obs_ratio = cap_entry["fg_ratio"]
        if (
            obs_ratio is not None
            and fg_mult is not None
            and cm["fg_sig"] not in unobservable_fg_sigs
        ):
            if abs(obs_ratio - fg_mult) <= FG_MULTIPLIER_TOLERANCE:
                matches.append(f"FG ratio ({obs_ratio:.2f}x ≈ {cm['fg_label']})")
            else:
                mismatches.append(f"FG ratio {obs_ratio:.2f}x ≠ {cm['fg_label']}")

        return mismatches, matches

    findings: dict[int, dict[str, Any]] = {}

    for cap_entry in parsed_caps:
        rid = cap_entry["id"]
        cur_cid = cap_entry["case_id"]
        cur_mismatches, cur_matches = _eval_tier1(cap_entry, cur_cid)

        cur_peers = [c for c in caps_by_case.get(cur_cid, []) if c["id"] != rid]
        cur_peer_fps = [c["fps"] for c in cur_peers if c["fps"] is not None]
        cur_peer_lat = [c["lat"] for c in cur_peers if c["lat"] is not None]
        cur_t2_dist, _ = _tier2_distance_to_peers(
            cap_entry["fps"], cap_entry["lat"], cur_peer_fps, cur_peer_lat
        )

        # --- TIER 1 PATH: >= 1 deterministic context mismatch against current case ---
        if cur_mismatches:
            scored_cands: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
            for cand_cid in case_ids_ordered:
                if cand_cid == cur_cid:
                    continue
                cand_mismatches, cand_matches = _eval_tier1(cap_entry, cand_cid)
                # Candidate must have strictly fewer Tier 1 conflicts AND at least one positive Tier 1 match
                if len(cand_mismatches) >= len(cur_mismatches) or not cand_matches:
                    continue

                cand_caps = caps_by_case.get(cand_cid, [])
                cand_fps = [c["fps"] for c in cand_caps if c["fps"] is not None]
                cand_lat = [c["lat"] for c in cand_caps if c["lat"] is not None]
                cand_t2_dist, cand_t2_close = _tier2_distance_to_peers(
                    cap_entry["fps"], cap_entry["lat"], cand_fps, cand_lat
                )
                tier2_corroborated = bool(
                    cand_t2_close
                    and cand_t2_dist is not None
                    and (cur_t2_dist is None or cand_t2_dist + 0.5 < cur_t2_dist)
                )

                cand_dict = {
                    "case_id": cand_cid,
                    "case_label": case_meta[cand_cid]["label"],
                    "matched_signals": cand_matches,
                    "tier2_corroborated": tier2_corroborated,
                }
                sort_key = (
                    len(cand_mismatches),
                    -len(cand_matches),
                    0 if tier2_corroborated else 1,
                    cand_t2_dist if cand_t2_dist is not None else 1e9,
                    cand_cid,
                )
                scored_cands.append((sort_key, cand_dict))

            if scored_cands:
                scored_cands.sort(key=lambda item: item[0])
                top_key, top_cand = scored_cands[0]
                top_mismatches_n = int(top_key[0])
                top_matches_n = -int(top_key[1])
                top_corrob = bool(top_cand["tier2_corroborated"])

                # Unique top winner vs. tie check
                is_unique_winner = len(scored_cands) == 1 or (
                    scored_cands[0][0][:3] < scored_cands[1][0][:3]
                )
                confidence = (
                    "high"
                    if (top_mismatches_n == 0 and (top_matches_n >= 2 or top_corrob or is_unique_winner))
                    else "medium"
                )

                reasons = list(cur_mismatches)
                match_summary = ", ".join(top_cand["matched_signals"][:3])
                reasons.append(f"Matches #{top_cand['case_id']}: {match_summary}")
                if top_corrob:
                    reasons.append(f"Performance aligns with #{top_cand['case_id']}")

                findings[rid] = {
                    "severity": "misplaced_likely",
                    "confidence": confidence,
                    "reasons": reasons,
                    "suggested_case_id": int(top_cand["case_id"]),
                    "suggested_case_label": str(top_cand["case_label"]),
                    "candidates": [cd for _, cd in scored_cands[:5]],
                }
            continue

        # --- TIER 2 GUARDRAIL PATH: 0 Tier 1 mismatches -> advisory metric_outlier ONLY ---
        # Never emit suggested_case_id or misplaced_likely on performance metrics alone.
        outlier_reasons: list[str] = []
        for metric_lbl, unit, val, peers in (
            ("FPS", "FPS", cap_entry["fps"], cur_peer_fps),
            ("Latency", "ms", cap_entry["lat"], cur_peer_lat),
        ):
            # Require >= TIER2_OUTLIER_MIN_RUNS total runs in case (i.e. >= 3 peers)
            if val is None or (len(peers) + 1) < TIER2_OUTLIER_MIN_RUNS:
                continue
            med = _median(peers)
            if med <= 0:
                continue
            delta = abs(val - med)
            rel_delta = delta / abs(med)
            mad_val = _mad(peers, med)
            is_extreme = (
                (mad_val > 0 and delta > (TIER2_OUTLIER_MAD_MULT * mad_val) and rel_delta > TIER2_OUTLIER_REL_DELTA)
                or (mad_val == 0 and rel_delta > TIER2_ZERO_MAD_REL_DELTA)
            )
            if is_extreme:
                pct_signed = ((val - med) / med) * 100.0
                outlier_reasons.append(
                    f"{metric_lbl} {val:.1f} {unit} ({pct_signed:+.1f}% vs. case median {med:.1f} {unit})"
                )

        if outlier_reasons:
            outlier_reasons.append("Environment & hardware match current case — inspect for regression/confound")
            findings[rid] = {
                "severity": "metric_outlier",
                "confidence": "advisory",
                "reasons": outlier_reasons,
                "suggested_case_id": None,
                "suggested_case_label": None,
                "candidates": [],
            }

    return findings
