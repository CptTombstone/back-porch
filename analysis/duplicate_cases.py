"""Pure, deterministic experiment-signature, duplicate-cluster detection, and triage hint engine.

Zero NiceGUI or SQLite coupling — shared by Workbench Outliner banners, Triage Wizard
Step 1–3 previews, and unit tests.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import hashlib
import json
import math
import re
from typing import Any

from analysis.settings import parse_json_dict

_NOTE_CAP_RX = re.compile(r"\b(\d{2,4})\s*fps\b", re.IGNORECASE)
_VALID_DB_VSYNC_CONDITIONS = frozenset({"OFF", "DOUBLE_BUFFER", "TRIPLE_BUFFER", "MAILBOX"})
DUP_CLUSTER_DISMISS_PREFIX = "dup_cluster:"


def _norm_str(val: Any, *, upper: bool = False) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if not s:
        return None
    return s.upper() if upper else s.lower()


def _norm_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        fv = float(val)
        if not math.isfinite(fv):
            return None
        return int(round(fv))
    except (TypeError, ValueError):
        return None


def _norm_bool(val: Any) -> bool | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(int(val))
    s = str(val).strip().lower()
    if s in ("1", "true", "on", "yes"):
        return True
    if s in ("0", "false", "off", "no"):
        return False
    return None


def _norm_refresh_hz(val: Any) -> int | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        fv = float(val)
        if not math.isfinite(fv) or fv <= 0.0:
            return None
        return int(round(fv))
    except (TypeError, ValueError):
        return None


def _norm_fps_cap_state(val: Any) -> tuple[Any, ...]:
    """Strictly preserve 3-state framerate cap semantics:
    None/"" -> ('unspecified',), 0 -> ('uncapped',), int > 0 -> ('cap', int(v)).
    """
    if val is None or isinstance(val, bool) or val == "":
        return ("unspecified",)
    try:
        iv = int(round(float(val)))
    except (TypeError, ValueError):
        return ("unspecified",)
    if iv <= 0:
        return ("uncapped",)
    return ("cap", iv)


def _norm_scalar(val: Any) -> Any:
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return int(val) if val.is_integer() else round(val, 6)
    if isinstance(val, str):
        s = val.strip()
        return s.lower() if s else None
    if isinstance(val, Mapping):
        return tuple(sorted((str(k).strip().lower(), _norm_scalar(v)) for k, v in val.items()))
    if isinstance(val, Sequence):
        return tuple(_norm_scalar(v) for v in val)
    return str(val).strip().lower() or None


def _norm_pipeline_stages(case: Mapping[str, Any]) -> tuple[Any, ...]:
    """Normalize pipeline tech stages into a canonical order-insensitive tuple."""
    raw_stages = case.get("pipeline_stages")
    if isinstance(raw_stages, Sequence) and not isinstance(raw_stages, (str, bytes)):
        norm_items: list[tuple[Any, ...]] = []
        for item in raw_stages:
            if isinstance(item, Mapping):
                sid = (
                    _norm_int(item.get("stage_id"))
                    or _norm_int(item.get("config_id"))
                    or _norm_int(item.get("id"))
                    or _norm_str(item.get("technology_name") or item.get("name"))
                )
                params = item.get("params") if "params" in item else item.get("extra_params")
                if isinstance(params, str):
                    params_key = json.dumps(parse_json_dict(params), sort_keys=True, separators=(",", ":"))
                elif isinstance(params, Mapping):
                    params_key = json.dumps(
                        {str(k).strip().lower(): _norm_scalar(v) for k, v in params.items()},
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                else:
                    params_key = ""
                norm_items.append((str(sid or ""), params_key))
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                sid_s = str(item[0]).strip().lower()
                p_raw = item[1]
                if isinstance(p_raw, Mapping):
                    p_s = json.dumps(
                        {str(k).strip().lower(): _norm_scalar(v) for k, v in p_raw.items()},
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                else:
                    p_s = str(p_raw or "").strip().lower()
                norm_items.append((sid_s, p_s))
            else:
                norm_items.append((str(item).strip().lower(), ""))
        return tuple(sorted(norm_items))

    cfg_ids = case.get("tech_config_ids")
    if isinstance(cfg_ids, Sequence) and not isinstance(cfg_ids, (str, bytes)) and len(cfg_ids) > 0:
        ids = sorted({int(x) for x in cfg_ids if _norm_int(x) is not None})
        return tuple(("cfg", cid) for cid in ids)

    tech_stack = case.get("tech_stack")
    if isinstance(tech_stack, Sequence) and not isinstance(tech_stack, (str, bytes)) and len(tech_stack) > 0:
        stack_items: list[tuple[Any, ...]] = []
        for st in tech_stack:
            if not isinstance(st, Mapping):
                continue
            cid = _norm_int(st.get("config_id") or st.get("id"))
            if cid is not None:
                stack_items.append(("cfg", cid))
            else:
                ex = parse_json_dict(st.get("extra_params") or st.get("extra_params_json"))
                stack_items.append(
                    (
                        "tech",
                        _norm_str(st.get("technology_name")) or "",
                        _norm_str(st.get("mode"), upper=True) or "",
                        _norm_scalar(st.get("multiplier")),
                        _norm_scalar(st.get("target_fps")),
                        _norm_str(st.get("quality_preset")) or "",
                        json.dumps(ex, sort_keys=True, separators=(",", ":")),
                    )
                )
        return tuple(sorted(stack_items))

    return ()


def _norm_setting_overrides(case: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    raw = case.get("setting_overrides")
    if raw is None:
        raw = case.get("setting_overrides_json")
    parsed = parse_json_dict(raw)
    if not parsed:
        return ()
    items: list[tuple[str, Any]] = []
    for k, v in parsed.items():
        nk = str(k or "").strip().lower()
        if not nk:
            continue
        items.append((nk, _norm_scalar(v)))
    return tuple(sorted(items))


def _norm_component_profiles(case: Mapping[str, Any]) -> tuple[int | None, int | None, int | None, int | None]:
    cp_map = case.get("component_profile_ids") if isinstance(case.get("component_profile_ids"), Mapping) else {}
    cp_objs = case.get("component_profiles") if isinstance(case.get("component_profiles"), Mapping) else {}

    def _pick(domain: str, *fallback_keys: str) -> int | None:
        v = cp_map.get(domain)
        if v is None:
            for fk in fallback_keys:
                if case.get(fk) is not None:
                    v = case.get(fk)
                    break
        if v is None and isinstance(cp_objs.get(domain), Mapping):
            v = cp_objs[domain].get("id")
        return _norm_int(v)

    return (
        _pick("motherboard", "mb_profile_id", "motherboard_id"),
        _pick("ram", "ram_profile_id", "ram_id"),
        _pick("cpu", "cpu_profile_id", "cpu_id"),
        _pick("gpu", "gpu_profile_id", "gpu_id"),
    )


def compute_case_experiment_signature(case: Mapping[str, Any]) -> tuple[Any, ...]:
    """Compute a canonical, deterministic signature across structured experiment fields only.

    Explicitly ignores `id`/`case_id`, timestamps, `created_via`, `status`, `is_baseline`,
    run counts, run timestamps, run notes, and fallback `Quick · HH:MM` labels.
    Strictly preserves 3-state `fps_cap` (`None` vs `0` vs `int > 0`).
    """
    app_id = _norm_int(case.get("application_id") if "application_id" in case else case.get("app_id"))
    app_ver_id = _norm_int(case.get("application_version_id"))
    app_ver = (
        ("id", app_ver_id)
        if app_ver_id is not None
        else ("label", _norm_str(case.get("app_version_label") or case.get("app_version")))
    )

    preset_id = _norm_int(case.get("application_preset_id") if "application_preset_id" in case else case.get("preset_id"))
    preset = (
        ("id", preset_id)
        if preset_id is not None
        else ("name", _norm_str(case.get("app_preset_name") or case.get("preset_name") or case.get("preset")))
    )

    scene_id = _norm_int(case.get("scene_id"))
    scene = (
        ("id", scene_id)
        if scene_id is not None
        else ("name", _norm_str(case.get("scene_name") or case.get("scene")))
    )

    display_id = _norm_int(case.get("display_id"))
    res_w = _norm_int(case.get("tested_resolution_w") if "tested_resolution_w" in case else case.get("res_w"))
    res_h = _norm_int(case.get("tested_resolution_h") if "tested_resolution_h" in case else case.get("res_h"))
    refresh_hz = _norm_refresh_hz(
        case.get("tested_refresh_rate_hz") if "tested_refresh_rate_hz" in case else case.get("refresh_hz")
    )
    vrr = _norm_bool(
        case.get("tested_vrr_condition") if "tested_vrr_condition" in case else case.get("vrr")
    )

    vsync_cond = _norm_str(
        case.get("tested_v_sync_condition") if "tested_v_sync_condition" in case else case.get("v_sync_condition"),
        upper=True,
    )
    vsync_prov = (
        None
        if vsync_cond in (None, "OFF")
        else _norm_str(
            case.get("tested_v_sync_provider") if "tested_v_sync_provider" in case else case.get("v_sync_provider"),
            upper=True,
        )
    )

    raw_cap = case.get("tested_framerate_cap") if "tested_framerate_cap" in case else case.get("fps_cap")
    fps_cap_state = _norm_fps_cap_state(raw_cap)
    cap_prov = (
        None
        if fps_cap_state[0] != "cap"
        else _norm_str(
            case.get("tested_framerate_cap_provider")
            if "tested_framerate_cap_provider" in case
            else case.get("cap_provider"),
            upper=True,
        )
    )

    sys_profile_id = _norm_int(
        case.get("system_profile_id") if "system_profile_id" in case else case.get("hw_config_id")
    )
    os_id = _norm_int(case.get("operating_system_id"))
    os_part = (
        ("id", os_id)
        if os_id is not None
        else ("ver", _norm_str(case.get("os_version")))
    )
    gpu_drv = _norm_str(case.get("gpu_driver_version"))
    comp_profiles = _norm_component_profiles(case)
    pipeline = _norm_pipeline_stages(case)
    overrides = _norm_setting_overrides(case)

    return (
        app_id,
        app_ver,
        preset,
        scene,
        display_id,
        res_w,
        res_h,
        refresh_hz,
        vrr,
        vsync_cond,
        vsync_prov,
        fps_cap_state,
        cap_prov,
        sys_profile_id,
        os_part,
        gpu_drv,
        comp_profiles,
        pipeline,
        overrides,
    )


def signature_digest(signature: tuple[Any, ...]) -> str:
    """Stable 16-character SHA-256 hex prefix for a canonical case experiment signature."""
    payload = json.dumps(signature, separators=(",", ":"), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _case_id_of(case: Mapping[str, Any]) -> int:
    raw = case.get("id") if "id" in case else case.get("case_id")
    cid = _norm_int(raw)
    return cid if cid is not None else 0


def _app_name_of(case: Mapping[str, Any]) -> str:
    for k in ("app_title", "tested_app", "app_name", "application"):
        val = str(case.get(k) or "").strip()
        if val:
            return val
    return "Unknown Application"


def find_duplicate_case_clusters(
    cases: Sequence[Mapping[str, Any]],
    *,
    dismissed_keys: Collection[str] = (),
    require_quick_capture: bool = True,
) -> list[dict[str, Any]]:
    """Group cases with identical structured experiment signatures into actionable clusters.

    - Only returns clusters with `len(group) >= 2`.
    - When `require_quick_capture=True`, requires at least one case in the cluster to have
      `created_via == 'quick_capture'` (so intentional manual Plan Matrix templates are ignored).
    - `cluster_key` embeds exact sorted member IDs (`<sig_digest>:<id1,id2,...>`) so a dismissal
      automatically clears if a new colliding case is later captured into the same signature.
    """
    dismissed_norm = {
        str(k).strip().removeprefix(DUP_CLUSTER_DISMISS_PREFIX)
        for k in (dismissed_keys or ())
        if str(k).strip()
    }
    buckets: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for tc in (cases or ()):
        if not isinstance(tc, Mapping):
            continue
        sig = compute_case_experiment_signature(tc)
        buckets.setdefault(sig, []).append(tc)

    clusters: list[dict[str, Any]] = []
    for sig, grp in buckets.items():
        if len(grp) < 2:
            continue
        has_qc = any(str(c.get("created_via") or "").strip().lower() == "quick_capture" for c in grp)
        if require_quick_capture and not has_qc:
            continue

        sorted_cases = sorted(grp, key=_case_id_of)
        case_ids = [_case_id_of(c) for c in sorted_cases]
        ckey = f"{signature_digest(sig)}:{','.join(str(cid) for cid in case_ids)}"
        if ckey in dismissed_norm:
            continue

        first = sorted_cases[0]
        app_id = _norm_int(first.get("application_id") if "application_id" in first else first.get("app_id"))
        clusters.append(
            {
                "cluster_key": ckey,
                "signature": sig,
                "app_id": app_id,
                "app_name": _app_name_of(first),
                "cases": [dict(c) for c in sorted_cases],
                "case_ids": case_ids,
                "has_quick_capture": has_qc,
            }
        )

    clusters.sort(key=lambda cl: (cl["case_ids"][0] if cl["case_ids"] else 0, cl["cluster_key"]))
    return clusters


def _regimes_conflict(rows: Sequence[Mapping[str, Any]]) -> bool:
    """Return True if detected sync/cap regimes or suggested cap targets disagree across rows."""
    regimes: set[str] = set()
    cap_targets: list[float] = []
    for r in rows:
        reg = str(r.get("detected_regime") or "").strip().lower()
        if reg and reg != "uncapped_or_vrr":
            regimes.add(reg)
        if reg == "fps_cap":
            sug_cap = r.get("suggested_cap_fps")
            if sug_cap is not None:
                try:
                    fv = float(sug_cap)
                    if math.isfinite(fv) and fv > 0.0:
                        cap_targets.append(fv)
                except (TypeError, ValueError):
                    pass
    if len(regimes) >= 2:
        return True
    if len(cap_targets) >= 2:
        lo, hi = min(cap_targets), max(cap_targets)
        if lo > 0.0 and ((hi - lo) / lo) > 0.05:
            return True
    return False


def compute_cluster_similarity_hint(selected_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pure read-only similarity heuristic over checked Step 1 rows. Never auto-applied."""
    rows = [r for r in (selected_rows or ()) if isinstance(r, Mapping)]
    if len(rows) < 2:
        return {
            "kind": "insufficient",
            "message": "Select at least 2 cases to merge, or 1+ cases to differentiate.",
            "suggested_action": None,
        }

    disp_vals: list[float] = []
    pres_vals: list[float] = []
    for r in rows:
        for key, target in (("display_fps", disp_vals), ("present_fps", pres_vals)):
            raw = r.get(key)
            if raw is None or isinstance(raw, bool):
                continue
            try:
                fv = float(raw)
                if math.isfinite(fv) and fv > 0.0:
                    target.append(fv)
            except (TypeError, ValueError):
                pass

    regimes_differ = _regimes_conflict(rows)
    if len(disp_vals) < 2:
        if regimes_differ:
            return {
                "kind": "likely_distinct",
                "message": "Detected sync/cap regimes differ across selected cases — likely separate settings to differentiate.",
                "suggested_action": "differentiate",
            }
        return {
            "kind": "ambiguous",
            "message": "Insufficient framerate telemetry across selected cases — review notes before merging or differentiating.",
            "suggested_action": None,
        }

    min_fps = min(disp_vals)
    max_fps = max(disp_vals)
    disp_spread = (max_fps - min_fps) / min_fps if min_fps > 0.0 else 0.0
    spread_pct = disp_spread * 100.0

    pres_spread = 0.0
    if len(pres_vals) >= 2:
        p_min, p_max = min(pres_vals), max(pres_vals)
        if p_min > 0.0:
            pres_spread = (p_max - p_min) / p_min

    if disp_spread <= 0.025 and pres_spread <= 0.05 and not regimes_differ:
        return {
            "kind": "likely_repeat",
            "message": (
                f"Display FPS within {spread_pct:.1f}% across selected runs with matching regime — "
                f"likely repeat runs to merge."
            ),
            "suggested_action": "merge",
        }

    if disp_spread > 0.05 or regimes_differ:
        regime_clause = " across distinct regimes" if regimes_differ else ""
        return {
            "kind": "likely_distinct",
            "message": (
                f"Display FPS spans {min_fps:.1f}–{max_fps:.1f} FPS ({spread_pct:.1f}% spread)"
                f"{regime_clause} — likely separate settings to differentiate."
            ),
            "suggested_action": "differentiate",
        }

    return {
        "kind": "ambiguous",
        "message": (
            f"Moderate variance ({spread_pct:.1f}% spread) — review run notes and telemetry "
            f"before merging or differentiating."
        ),
        "suggested_action": None,
    }


def extract_note_cap_hint(note_text: str | None) -> int | None:
    """Extract an optional numeric FPS cap hint (e.g. '158 fps engine-cap' -> 158) from a run note."""
    if not note_text:
        return None
    m = _NOTE_CAP_RX.search(str(note_text))
    if not m:
        return None
    try:
        val = int(m.group(1))
    except (TypeError, ValueError):
        return None
    return val if 20 <= val <= 2000 else None


def normalize_vsync_suggestion_to_db(suggested_vsync: str | None) -> str | None:
    """Map read-only `classify_sync_and_cap()['suggested_vsync']` to a DB-valid `tested_v_sync_condition`."""
    raw = str(suggested_vsync or "").strip().upper()
    if not raw:
        return None
    if raw in _VALID_DB_VSYNC_CONDITIONS:
        return raw
    if raw in ("ON", "FIFO"):
        return "DOUBLE_BUFFER"
    return None
