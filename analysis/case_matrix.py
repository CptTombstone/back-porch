from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
import re
import sqlite3
from typing import Any

from analysis.environment import format_system_profile_label
from analysis.invariants import (
    fg_factor_label,
    format_extra_param_token,
    format_quality_preset,
    scalar_extra_params,
    short_tech_pill_name,
)
from analysis.settings import (
    canonical_overrides_json,
    compute_sparse_overrides,
    format_model_preset,
    format_preset_variant_clause,
    format_scaling_clause,
    is_reconstruction_tech,
    parse_json_dict,
)
from capture.hw_snapshot import format_component_profile_badge
from db import (
    COMPONENT_PROFILE_DOMAINS,
    get_profiles_for_cases,
    iter_id_chunks,
    populate_provenance_fields,
    set_test_case_profiles,
)
from identity import format_hardware_owner_label


class _MixedSentinel:
    """Singleton sentinel representing differing values across a group of test cases."""

    def __repr__(self) -> str:
        return "<MIXED>"

    def __str__(self) -> str:
        return "Mixed — keep existing"


MIXED_SENTINEL = _MixedSentinel()

VSYNC_CONDITIONS: tuple[str, ...] = ("OFF", "DOUBLE_BUFFER", "TRIPLE_BUFFER", "MAILBOX")
VSYNC_PROVIDERS: tuple[str | None, ...] = (None, "APP", "DRIVER")
CAP_PROVIDERS: tuple[str | None, ...] = (None, "APP", "DRIVER", "RTSS", "SPECIALK")
INPUT_STIMULI: tuple[str, ...] = ("CLICK", "MOUSE_MOVE", "HOLD_CLICK", "KEY_PRESS", "GAMEPAD", "AUDIO")
SCENE_LOAD_PROFILES: tuple[str, ...] = ("CPU-Heavy", "GPU-Heavy", "Mixed", "Traversal", "Built-in")
CASE_STATUSES: tuple[str, ...] = ("PLANNED", "IN-PROGRESS", "COMPLETED", "COMPLETED-PRIVATE")
COMPLETED_STATUSES: frozenset[str] = frozenset({"COMPLETED", "COMPLETED-PRIVATE"})
EXCLUDED_FROM_PUBLISH_STATUSES: frozenset[str] = frozenset({"COMPLETED-PRIVATE"})
CASE_STATUS_LABELS: dict[str, str] = {
    "PLANNED": "PLANNED",
    "IN-PROGRESS": "IN-PROGRESS",
    "COMPLETED": "COMPLETED",
    "COMPLETED-PRIVATE": "COMPLETED (PRIVATE)",
}

DEFAULT_ACTION_BY_STIMULUS: dict[str, str] = {
    "CLICK": "Left Click",
    "MOUSE_MOVE": "(L) Small Move",
    "HOLD_CLICK": "Hold Left Click",
    "KEY_PRESS": "Key Press",
    "GAMEPAD": "Button Press",
    "AUDIO": "Audio Cue",
}

QUICK_FPS_CAPS: tuple[tuple[int | None, str | None], ...] = (
    (None, None),
    (50, "APP"),
    (60, "DRIVER"),
    (120, "DRIVER"),
    (158, "DRIVER"),
    (235, "DRIVER"),
)

QUICK_REFRESH_RATES: tuple[float, ...] = (60.0, 120.0, 144.0, 165.0, 240.0, 330.0, 360.0)

QUICK_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (1920, 1080),
    (2560, 1080),
    (2560, 1440),
    (3440, 1440),
    (3840, 2160),
    (5120, 2160),
)


TECH_MODES: tuple[str, ...] = (
    "ON",
    "OFF",
    "BOOST",
    "FIXED",
    "ADAPTIVE",
    "DYNAMIC",
    "WARP_ONLY",
    "WARP_EXTRA_FRAMES",
    "CUSTOM",
)
CAP_PROVIDER_OPTIONS: dict[str | None, str] = {p: (p if p is not None else "None") for p in CAP_PROVIDERS}


def utc_now_iso() -> str:
    """Canonical UTC SQLite-compatible timestamp ('YYYY-MM-DD HH:MM:SS')."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


_now_iso = utc_now_iso


def normalize_tech_stack(raw_ids: Any) -> tuple[int, ...]:
    """Normalize a pipeline tech config ID list/tuple into deduplicated ordered ints."""
    if raw_ids is None:
        return ()
    if isinstance(raw_ids, int):
        return (int(raw_ids),)
    seen: set[int] = set()
    out: list[int] = []
    for item in raw_ids:
        if item in (None, ""):
            continue
        cid = int(item)
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return tuple(out)


def tech_stack_key(raw_ids: Any) -> str:
    """Canonical serialized key for a pipeline tech stack."""
    return ">".join(str(x) for x in normalize_tech_stack(raw_ids))


def normalize_cap_pair(cap: Any, provider: Any) -> tuple[int | None, str | None]:
    """Normalize (framerate_cap, cap_provider): None=Unspecified, 0=Uncapped (provider=None), >0=Cap."""
    if cap in (None, ""):
        return (None, None)
    cap_int = int(float(cap))
    if cap_int <= 0:
        return (0, None)
    prov = str(provider).strip().upper() if provider not in (None, "") else None
    return (cap_int, prov if prov in ("APP", "DRIVER", "RTSS", "SPECIALK") else None)


def normalize_resolution(res_w: Any, res_h: Any) -> tuple[int | None, int | None]:
    if res_w in (None, "") or res_h in (None, ""):
        return (None, None)
    w, h = int(float(res_w)), int(float(res_h))
    return (w, h) if (w > 0 and h > 0) else (None, None)


def format_cap_pair(pair: tuple[int | None, str | None] | None) -> str:
    if not pair or pair[0] is None:
        return "Unspecified"
    cap, prov = pair
    if int(cap) <= 0:
        return "Uncapped"
    return f"{int(cap)} FPS ({prov})" if prov else f"{int(cap)} FPS"


def format_resolution(pair: tuple[int | None, int | None] | None) -> str:
    if not pair or pair[0] is None or pair[1] is None:
        return "Native / Default"
    return f"{int(pair[0])}×{int(pair[1])}"


def _format_entity(val: Any, items: Sequence[dict[str, Any]], fmt_item: Callable[[dict[str, Any]], str], none_txt: str = "None") -> str:
    if val is MIXED_SENTINEL:
        return "Mixed"
    if val is None:
        return none_txt
    target = int(val)
    for it in items:
        if int(it["id"]) == target:
            return fmt_item(it)
    return f"#{target}"


_NATURAL_SPLIT_RX = re.compile(r"(\d+)")


def _natural_sort_key(text: str | None) -> tuple[tuple[int, Any], ...]:
    """Natural/version sort key so '3.10.0' > '3.3.0' and 'X10' > 'X2'."""
    raw = str(text or "").strip()
    if not raw:
        return ()
    out: list[tuple[int, Any]] = []
    for part in _NATURAL_SPLIT_RX.split(raw):
        if not part:
            continue
        if part.isdigit():
            out.append((0, int(part)))
        else:
            out.append((1, part.lower()))
    return tuple(out)


def _config_extra_facet_map(cfg: dict[str, Any]) -> dict[str, str]:
    """Extract canonical normalized extra_params key->value strings for a pipeline_tech_config."""
    raw_extra = cfg.get("extra_params")
    if raw_extra is None:
        raw_extra = cfg.get("extra_params_json")
    ex = scalar_extra_params(raw_extra)
    out: dict[str, str] = {}
    for k, v in ex.items():
        if k == "capture_api":
            out[k] = str(v).strip().upper()
        elif k == "flow_scale":
            out[k] = str(v).strip().rstrip("%")
        else:
            out[k] = str(v).strip()
    return out


FACET_NONE_TOKEN = "__NONE__"

_SCOPED_FACET_KEY_ORDER: tuple[str, ...] = (
    "scaling_mode",
    "model_variant",
    "instruction",
    "multiplier",
    "quality_preset",
    "target_fps",
    "mode",
    "capture_api",
    "queue_target",
    "flow_scale",
    "draw_ahead",
    "input_delay",
    "warp_generated_frames",
)

FACET_GROUP_LABELS: dict[str, str] = {
    "scaling_mode": "Scaling",
    "model_variant": "Arch",
    "instruction": "Instruction",
    "multiplier": "Multiplier",
    "quality_preset": "Preset",
    "target_fps": "Target",
    "mode": "Mode",
    "capture_api": "Capture",
    "queue_target": "QT",
    "flow_scale": "FS",
    "draw_ahead": "Draw Ahead",
    "input_delay": "Input Delay",
    "warp_generated_frames": "Warp FG",
}


def facet_group_label(key: str) -> str:
    """Human-friendly short group heading for a procedural facet attribute key."""
    return FACET_GROUP_LABELS.get(key) or key.replace("_", " ").strip().title()


def _normalize_facet_value(key: str, val: Any) -> str:
    """Normalize a raw or formatted attribute value into its canonical facet representation."""
    raw = str(val if val is not None else "").strip()
    if not raw:
        return ""
    if raw == FACET_NONE_TOKEN:
        return FACET_NONE_TOKEN
    if key == "multiplier":
        s = raw.upper()
        if s.startswith("X"):
            s = s[1:]
        try:
            num = float(s)
            return f"X{int(num)}" if num.is_integer() else f"X{num:g}"
        except ValueError:
            return raw.upper()
    if key == "quality_preset":
        return format_quality_preset(raw) or raw
    if key == "target_fps":
        s = raw.upper().replace("FPS", "").strip()
        try:
            return f"{int(float(s))} FPS"
        except ValueError:
            return raw
    if key in ("mode", "capture_api"):
        return raw.upper()
    if key == "flow_scale":
        return raw.rstrip("%").strip()
    return raw


def format_extra_facet_chip_label(key: str, value: str) -> str:
    """Format a single attribute/extra_params (key, value) pair as a compact filter chip label."""
    if value == FACET_NONE_TOKEN:
        return "None"
    if key in ("scaling_mode", "model_variant", "instruction", "multiplier", "quality_preset", "target_fps", "mode"):
        return str(value)
    return format_extra_param_token(key, value, max_len=20) or f"{key}={value}"


def _facet_key_rank(k: str) -> tuple[int, str]:
    try:
        return (_SCOPED_FACET_KEY_ORDER.index(k), k)
    except ValueError:
        return (len(_SCOPED_FACET_KEY_ORDER), k.lower())


def _normalize_active_facets(
    active_facets: dict[str, set[str] | Sequence[str]] | None,
) -> dict[str, set[str]]:
    norm_active: dict[str, set[str]] = {}
    for k, vals in (active_facets or {}).items():
        norm_set = {_normalize_facet_value(k, v) for v in (vals or ()) if str(v if v is not None else "").strip()}
        norm_set.discard("")
        if norm_set:
            norm_active[k] = norm_set
    return norm_active


def _tech_identity_key(config: dict[str, Any]) -> tuple[str, Any]:
    """Stable per-technology grouping key (prefers technology_id, falls back to technology_name)."""
    tid = config.get("technology_id")
    if tid not in (None, ""):
        return ("id", int(tid))
    return ("name", str(config.get("technology_name") or config.get("name") or "").strip().lower())


_NON_NULLABLE_FACET_KEYS: frozenset[str] = frozenset({"multiplier", "target_fps"})


def _enrich_attrs_with_tech_nulls(
    configs: Sequence[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, str]]]:
    """
    Extract attributes per config and inject ``FACET_NONE_TOKEN`` ('__NONE__') ONLY for
    optional/nullable keys (``quality_preset``, ``mode``, and ``extra_params`` keys) that
    appear on at least one config of the SAME technology (never across unrelated technologies,
    and never on mutually-exclusive factor keys like ``multiplier`` / ``target_fps``).
    """
    raw_pairs: list[tuple[dict[str, Any], dict[str, str]]] = [
        (cfg, extract_config_attributes(cfg)) for cfg in (configs or ())
    ]
    keys_by_tech: dict[tuple[str, Any], set[str]] = {}
    for cfg, attrs in raw_pairs:
        nullable_present = set(attrs.keys()) - _NON_NULLABLE_FACET_KEYS
        keys_by_tech.setdefault(_tech_identity_key(cfg), set()).update(nullable_present)

    enriched_pairs: list[tuple[dict[str, Any], dict[str, str]]] = []
    for cfg, attrs in raw_pairs:
        tech_keys = keys_by_tech.get(_tech_identity_key(cfg)) or set()
        missing = tech_keys - attrs.keys()
        if not missing:
            enriched_pairs.append((cfg, attrs))
        else:
            full = dict(attrs)
            for k in missing:
                full[k] = FACET_NONE_TOKEN
            enriched_pairs.append((cfg, full))
    return enriched_pairs


def extract_config_attributes(config: dict[str, Any]) -> dict[str, str]:
    """
    Procedurally extract all non-empty leaf attributes from a pipeline_tech_configs row:
      - scaling_mode (e.g. 'Native', 'Quality', 'Balanced', 'Performance')
      - model_variant (e.g. 'CNN', 'TRN', 'TRNv2', 'INT8', 'FP8')
      - multiplier (e.g. 'X2', 'X3', 'X4', 'X6', 'X8')
      - quality_preset (unified preset facet: `model_preset` if present, else `quality_preset`)
      - target_fps (e.g. '144 FPS')
      - mode (e.g. 'FIXED', 'ADAPTIVE', 'ON', 'OFF')
      - every scalar (key, value) inside extra_params / extra_params_json
    """
    attrs: dict[str, str] = {}
    sm = str(config.get("scaling_mode") or "").strip()
    if sm:
        attrs["scaling_mode"] = sm

    mv = str(config.get("model_variant") or "").strip()
    if mv:
        attrs["model_variant"] = mv

    instr = str(config.get("instruction") or "").strip()
    if instr:
        attrs["instruction"] = instr

    mult = config.get("multiplier")
    if mult not in (None, ""):
        norm_m = _normalize_facet_value("multiplier", mult)
        if norm_m:
            attrs["multiplier"] = norm_m

    preset = format_model_preset(config.get("model_preset")) or format_quality_preset(config.get("quality_preset"))
    if preset:
        attrs["quality_preset"] = preset

    tfps = config.get("target_fps")
    if tfps not in (None, ""):
        norm_t = _normalize_facet_value("target_fps", tfps)
        if norm_t:
            attrs["target_fps"] = norm_t

    mode = str(config.get("mode") or "").strip().upper()
    if mode:
        attrs["mode"] = mode

    for k, v in _config_extra_facet_map(config).items():
        if v and k not in attrs:
            attrs[k] = v

    return attrs


def extract_scoped_facets(
    configs: Sequence[dict[str, Any]],
    scoped_config_ids: Sequence[int] | set[int] | None = None,
) -> dict[str, list[str]]:
    """
    Procedurally compute available facet keys and naturally sorted distinct values
    from the scoped configs (falling back to all configs when scoped_config_ids is empty).
    Includes ``mode`` only when 2+ distinct modes exist in the active scope.
    """
    scoped_set = {int(cid) for cid in scoped_config_ids} if scoped_config_ids else None
    target_cfgs = (
        [c for c in (configs or ()) if int(c["id"]) in scoped_set]
        if scoped_set
        else list(configs or ())
    )
    if not target_cfgs:
        return {}

    values_by_key: dict[str, set[str]] = {}
    for _cfg, attrs in _enrich_attrs_with_tech_nulls(target_cfgs):
        for k, v in attrs.items():
            if v:
                values_by_key.setdefault(k, set()).add(v)

    # Only surface 'mode' when more than one distinct mode exists in the active scope
    if "mode" in values_by_key and len(values_by_key["mode"]) <= 1:
        values_by_key.pop("mode", None)

    def _val_sort_key(v: str) -> tuple[int, tuple[tuple[int, Any], ...]]:
        if v == FACET_NONE_TOKEN:
            return (0, ())
        return (1, _natural_sort_key(v))

    return {
        k: sorted(vals, key=_val_sort_key)
        for k, vals in sorted(values_by_key.items(), key=lambda kv: _facet_key_rank(kv[0]))
        if vals
    }


def filter_configs_by_facets(
    configs: Sequence[dict[str, Any]],
    active_facets: dict[str, set[str] | Sequence[str]] | None,
) -> list[dict[str, Any]]:
    """
    Applicable-key facet filtering across heterogeneous technologies:
      - For each active facet key ``k`` with selected values ``V``:
        * If a config HAS attribute ``k`` (including ``'__NONE__'`` when partially populated on its
          own technology), it must satisfy ``attrs[k] in V`` (OR within key, AND across keys).
        * If a config's technology DOES NOT use attribute ``k`` at all (e.g. Reflex has no
          quality_preset on any row; DLSS-FG has no capture_api), it is NOT disqualified on key ``k``.
    """
    norm_active = _normalize_active_facets(active_facets)
    if not norm_active:
        return list(configs or ())

    matched: list[dict[str, Any]] = []
    for cfg, attrs in _enrich_attrs_with_tech_nulls(configs):
        ok = True
        for fkey, allowed in norm_active.items():
            if fkey in attrs and attrs[fkey] not in allowed:
                ok = False
                break
        if ok:
            matched.append(cfg)
    return matched


def extract_tech_extra_facets(tech_configs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Extract distinct (key, value) filter chips from extra_params across all pipeline_tech_configs.
    Returns ordered list of {'key', 'value', 'label', 'count'}.
    """
    counts: dict[tuple[str, str], int] = {}
    for cfg in tech_configs or ():
        for k, v in _config_extra_facet_map(cfg).items():
            if not v:
                continue
            counts[(k, v)] = counts.get((k, v), 0) + 1

    if not counts:
        return []

    ordered = sorted(
        counts.items(),
        key=lambda kv: (_facet_key_rank(kv[0][0]), _natural_sort_key(kv[0][1])),
    )
    return [
        {
            "key": k,
            "value": v,
            "label": format_extra_facet_chip_label(k, v),
            "count": cnt,
        }
        for (k, v), cnt in ordered
    ]


def filter_tech_config_tree(
    nodes: Sequence[dict[str, Any]],
    *,
    query: str = "",
    extra_filters: dict[str, set[str] | Sequence[str]] | None = None,
    applicable_only: bool = False,
) -> list[dict[str, Any]]:
    """
    Filter a tech config tree by search tokens and/or procedural attribute facets:
      - AND across different keys (e.g. capture_api=WGC AND queue_target=0)
      - OR within the same key (e.g. queue_target=0 OR queue_target=1)
      - When ``applicable_only=True``, leaves lacking an attribute key are not disqualified on that key.
    Recomputes ``leaf_count`` and ``config_ids`` on every surviving branch node.
    """
    tokens = [tok for tok in (query or "").strip().lower().split() if tok]
    active_facets = _normalize_active_facets(extra_filters)

    if not tokens and not active_facets:
        return list(nodes)

    # Pre-scan leaves so partially-populated per-technology optional keys get explicit FACET_NONE_TOKEN
    keys_by_tech: dict[tuple[str, Any], set[str]] = {}
    if active_facets:
        def _scan_leaves(n: dict[str, Any]) -> None:
            if n["kind"] == "leaf":
                c = n.get("config") or {}
                nullable_present = set(extract_config_attributes(c).keys()) - _NON_NULLABLE_FACET_KEYS
                keys_by_tech.setdefault(_tech_identity_key(c), set()).update(nullable_present)
                return
            for ch in n.get("children") or ():
                _scan_leaves(ch)

        for root in nodes:
            _scan_leaves(root)

    def _leaf_matches(leaf: dict[str, Any]) -> bool:
        if tokens:
            blob = leaf.get("search_text") or ""
            if not all(t in blob for t in tokens):
                return False
        if active_facets:
            cfg = leaf.get("config") or {}
            attrs = extract_config_attributes(cfg)
            t_keys = keys_by_tech.get(_tech_identity_key(cfg)) or set()
            for fkey, allowed in active_facets.items():
                if fkey in attrs:
                    if attrs[fkey] not in allowed:
                        return False
                elif fkey in t_keys:
                    if FACET_NONE_TOKEN not in allowed:
                        return False
                elif not applicable_only:
                    return False
        return True

    def _walk(node: dict[str, Any]) -> dict[str, Any] | None:
        if node["kind"] == "leaf":
            return node if _leaf_matches(node) else None
        kept = [ch for ch in (_walk(c) for c in (node.get("children") or ())) if ch is not None]
        if not kept:
            return None
        cids = tuple(cid for ch in kept for cid in (ch.get("config_ids") or ()))
        return {**node, "children": kept, "leaf_count": len(cids), "config_ids": cids}

    return [n for n in (_walk(root) for root in nodes) if n is not None]


def collect_branch_leaf_ids(node: dict[str, Any]) -> list[int]:
    """Return ordered visible leaf config IDs under a tech tree branch node."""
    return [int(cid) for cid in (node.get("config_ids") or ())]


def detect_vendor_casing_duplicates(
    technologies: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Detect case-insensitive vendor string duplicates across pipeline_technology rows
    (e.g., 'NVIDIA' vs 'Nvidia') and recommend a canonical target spelling.
    """
    by_lower: dict[str, dict[str, dict[str, int]]] = {}
    for tech in technologies or ():
        raw_v = str(tech.get("vendor") or "").strip()
        if not raw_v:
            continue
        low = raw_v.lower()
        bucket = by_lower.setdefault(low, {}).setdefault(raw_v, {"tech_count": 0, "config_count": 0})
        bucket["tech_count"] += 1
        bucket["config_count"] += int(tech.get("config_count") or 0)

    duplicates: list[dict[str, Any]] = []
    for low_key in sorted(by_lower):
        variants_map = by_lower[low_key]
        if len(variants_map) < 2:
            continue
        variants = [
            {
                "vendor": v_name,
                "tech_count": counts["tech_count"],
                "config_count": counts["config_count"],
            }
            for v_name, counts in sorted(
                variants_map.items(),
                key=lambda item: (
                    -item[1]["tech_count"],
                    -item[1]["config_count"],
                    -sum(1 for ch in item[0] if ch.isupper()),
                    item[0],
                ),
            )
        ]
        duplicates.append(
            {
                "normalized": low_key,
                "canonical_suggestion": variants[0]["vendor"],
                "variants": variants,
            }
        )
    return duplicates


def format_tech_config_extra_summary(cfg: dict[str, Any]) -> str:
    """Build a compact summary of preset/variant + extra_params for a pipeline_tech_config."""
    parts: list[str] = []
    if is_reconstruction_tech(cfg):
        pv = format_preset_variant_clause(
            cfg.get("model_preset"), cfg.get("model_variant"), cfg.get("instruction")
        )
        if pv:
            parts.append(pv)
    else:
        preset = format_model_preset(cfg.get("model_preset")) or format_quality_preset(cfg.get("quality_preset"))
        if preset:
            parts.append(preset)

    raw_extra = cfg.get("extra_params")
    if raw_extra is None:
        raw_extra = cfg.get("extra_params_json")
    ex = scalar_extra_params(raw_extra)

    ordered_keys = (
        "capture_api",
        "queue_target",
        "flow_scale",
        "draw_ahead",
        "input_delay",
        "warp_generated_frames",
    )
    for k in ordered_keys:
        tok = format_extra_param_token(k, ex.get(k), max_len=24)
        if tok:
            parts.append(tok)

    handled = set(ordered_keys)
    for k in sorted(ex):
        if k in handled:
            continue
        tok = format_extra_param_token(k, ex[k], max_len=24)
        if tok:
            parts.append(tok)

    return " · ".join(parts)


def format_tech_config_leaf_label(cfg: dict[str, Any]) -> tuple[str, str]:
    """Return (short_label, extra_summary) for a pipeline_tech_config leaf node."""
    if is_reconstruction_tech(cfg):
        mode = str(cfg.get("mode") or "ON").strip().upper()
        sc = format_scaling_clause(cfg.get("scaling_mode"), cfg.get("render_scale_pct"))
        if mode == "OFF":
            short = f"OFF · {sc}" if sc else "OFF"
        else:
            short = sc or mode or "ON"
        extra = format_tech_config_extra_summary(cfg)
        return short, extra

    factor = fg_factor_label(cfg.get("mode"), cfg.get("multiplier"), cfg.get("target_fps"))
    if factor:
        short = factor
    else:
        mode = str(cfg.get("mode") or "ON").strip().upper()
        short = mode or "ON"
    extra = format_tech_config_extra_summary(cfg)
    return short, extra


def format_tech_config_chip_label(cfg: dict[str, Any]) -> str:
    """Compact human-readable label for a single pipeline_tech_config record."""
    raw_name = str(cfg.get("technology_name") or cfg.get("name") or f"#{cfg.get('id')}")
    if is_reconstruction_tech(cfg):
        short_name = short_tech_pill_name(raw_name)
        mv = str(cfg.get("model_version") or "").strip()
        head = f"{short_name} {mv}".strip() if mv else short_name
        sc = format_scaling_clause(cfg.get("scaling_mode"), cfg.get("render_scale_pct"))
        pv = format_preset_variant_clause(
            cfg.get("model_preset"), cfg.get("model_variant"), cfg.get("instruction")
        )
        bits = [head]
        if str(cfg.get("mode") or "ON").strip().upper() == "OFF":
            bits.append("OFF")
        if sc:
            bits.append(sc)
        if pv:
            bits.append(pv)
        return " · ".join(bits)

    factor = fg_factor_label(cfg.get("mode"), cfg.get("multiplier"), cfg.get("target_fps"))
    mode = str(cfg.get("mode") or "ON").strip().upper()
    if factor:
        bit = f"{raw_name} {factor}"
    elif mode not in ("ON", "WARP_ONLY", ""):
        bit = f"{raw_name} {mode}"
    else:
        bit = raw_name

    detail_bits: list[str] = []
    ver_bits = [str(v).strip() for v in (cfg.get("app_version"), cfg.get("model_version")) if str(v or "").strip()]
    if ver_bits:
        detail_bits.append("/".join(ver_bits))
    extra_sum = format_tech_config_extra_summary(cfg)
    if extra_sum:
        detail_bits.append(extra_sum)
    if detail_bits:
        bit += f" ({' · '.join(detail_bits)})"
    return bit


def build_tech_config_tree(tech_configs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Build a deterministic hierarchical tree from pipeline_tech_configs rows:
      Vendor -> Technology -> [App Version] -> [Model Version] -> Config Leaf

    Empty app_version / model_version levels are automatically omitted so configs
    without versions sit directly under their Technology (or App Version).
    """
    by_vendor: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for raw in tech_configs or ():
        cfg = dict(raw)
        vendor = str(cfg.get("vendor") or "").strip() or "Other"
        tech_name = str(cfg.get("technology_name") or cfg.get("name") or f"Tech #{cfg.get('technology_id') or cfg.get('id')}").strip()
        by_vendor.setdefault(vendor, {}).setdefault(tech_name, []).append(cfg)

    def _make_leaf(cfg: dict[str, Any], vendor: str, tech_name: str, parent_key: str) -> dict[str, Any]:
        cid = int(cfg["id"])
        short_lbl, extra_sum = format_tech_config_leaf_label(cfg)
        display_lbl = f"{short_lbl} · {extra_sum}" if extra_sum else short_lbl
        chip_lbl = format_tech_config_chip_label(cfg)
        app_ver = str(cfg.get("app_version") or "").strip() or None
        model_ver = str(cfg.get("model_version") or "").strip() or None
        preset = format_quality_preset(cfg.get("quality_preset"))
        search_blob = " ".join(
            p for p in (vendor, tech_name, app_ver, model_ver, short_lbl, preset, extra_sum, f"#{cid}") if p
        ).lower()
        return {
            "kind": "leaf",
            "key": f"{parent_key}|cfg:{cid}",
            "label": short_lbl,
            "vendor": vendor,
            "technology_name": tech_name,
            "config_id": cid,
            "config": cfg,
            "short_label": short_lbl,
            "extra_summary": extra_sum,
            "quality_preset": preset,
            "display_label": display_lbl,
            "chip_label": chip_lbl,
            "search_text": search_blob,
            "leaf_count": 1,
            "config_ids": (cid,),
            "children": [],
        }

    def _leaf_sort_key(leaf: dict[str, Any]) -> tuple[Any, ...]:
        cfg = leaf["config"]
        mult = cfg.get("multiplier")
        tfps = cfg.get("target_fps")
        return (
            (0, float(mult)) if mult not in (None, "") else (1, 0.0),
            (0, int(tfps)) if tfps not in (None, "") else (1, 0),
            _natural_sort_key(leaf["short_label"]),
            _natural_sort_key(leaf["quality_preset"] or ""),
            _natural_sort_key(leaf["extra_summary"]),
            int(leaf["config_id"]),
        )

    def _build_model_children(
        cfgs: list[dict[str, Any]],
        vendor: str,
        tech_name: str,
        parent_key: str,
    ) -> list[dict[str, Any]]:
        direct_leaves: list[dict[str, Any]] = []
        by_model: dict[str, list[dict[str, Any]]] = {}
        for cfg in cfgs:
            mv = str(cfg.get("model_version") or "").strip()
            if mv:
                by_model.setdefault(mv, []).append(cfg)
            else:
                direct_leaves.append(_make_leaf(cfg, vendor, tech_name, parent_key))

        direct_leaves.sort(key=_leaf_sort_key)
        nodes: list[dict[str, Any]] = list(direct_leaves)

        for mv in sorted(by_model, key=_natural_sort_key):
            m_key = f"{parent_key}|model:{mv}"
            leaves = [_make_leaf(c, vendor, tech_name, m_key) for c in by_model[mv]]
            leaves.sort(key=_leaf_sort_key)
            nodes.append(
                {
                    "kind": "model_version",
                    "key": m_key,
                    "label": mv,
                    "vendor": vendor,
                    "technology_name": tech_name,
                    "children": leaves,
                    "leaf_count": len(leaves),
                    "config_ids": tuple(l["config_id"] for l in leaves),
                }
            )
        return nodes

    tree: list[dict[str, Any]] = []
    for vendor in sorted(by_vendor, key=lambda s: s.lower()):
        v_key = f"vendor:{vendor}"
        tech_nodes: list[dict[str, Any]] = []
        v_cids: list[int] = []

        for tech_name in sorted(by_vendor[vendor], key=lambda s: s.lower()):
            t_key = f"{v_key}|tech:{tech_name}"
            cfgs = by_vendor[vendor][tech_name]

            no_app_cfgs: list[dict[str, Any]] = []
            by_app: dict[str, list[dict[str, Any]]] = {}
            for cfg in cfgs:
                av = str(cfg.get("app_version") or "").strip()
                if av:
                    by_app.setdefault(av, []).append(cfg)
                else:
                    no_app_cfgs.append(cfg)

            t_children: list[dict[str, Any]] = []
            if no_app_cfgs:
                t_children.extend(_build_model_children(no_app_cfgs, vendor, tech_name, t_key))

            for av in sorted(by_app, key=_natural_sort_key):
                a_key = f"{t_key}|app:{av}"
                a_children = _build_model_children(by_app[av], vendor, tech_name, a_key)
                a_cids = tuple(cid for ch in a_children for cid in ch["config_ids"])
                t_children.append(
                    {
                        "kind": "app_version",
                        "key": a_key,
                        "label": av,
                        "vendor": vendor,
                        "technology_name": tech_name,
                        "children": a_children,
                        "leaf_count": len(a_cids),
                        "config_ids": a_cids,
                    }
                )

            t_cids = tuple(cid for ch in t_children for cid in ch["config_ids"])
            v_cids.extend(t_cids)
            tech_nodes.append(
                {
                    "kind": "tech",
                    "key": t_key,
                    "label": tech_name,
                    "vendor": vendor,
                    "technology_name": tech_name,
                    "children": t_children,
                    "leaf_count": len(t_cids),
                    "config_ids": t_cids,
                }
            )

        tree.append(
            {
                "kind": "vendor",
                "key": v_key,
                "label": vendor,
                "vendor": vendor,
                "technology_name": None,
                "children": tech_nodes,
                "leaf_count": len(v_cids),
                "config_ids": tuple(v_cids),
            }
        )

    return tree


def _recon_ids_in(ids: Sequence[int], configs_by_id: dict[int, dict[str, Any]] | None) -> list[int]:
    if not configs_by_id:
        return []
    return [int(cid) for cid in ids if is_reconstruction_tech(configs_by_id.get(int(cid)))]


def compose_tech_stacks(
    pinned_tech_ids: Sequence[int] | None,
    varied_tech_stacks: Sequence[Sequence[int]] | None,
    *,
    configs_by_id: dict[int, dict[str, Any]] | None = None,
) -> list[tuple[int, ...]]:
    """
    Combine constant pinned tech IDs with variable tech stack layers.

    Enforces mutual exclusivity for the `reconstruction` stage when `configs_by_id` is supplied:
    a varied reconstruction config replaces any pinned reconstruction config, and invalid stacks
    containing 2+ reconstruction configs are never emitted.
    """
    pinned = set(normalize_tech_stack(pinned_tech_ids))
    pinned_recon = set(_recon_ids_in(sorted(pinned), configs_by_id))
    var_list = list(varied_tech_stacks) if varied_tech_stacks is not None else []
    if not var_list:
        if configs_by_id and len(pinned_recon) > 1:
            return []
        return [tuple(sorted(pinned))] if pinned else []

    out: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for vs in var_list:
        var_ids = set(normalize_tech_stack(vs))
        var_recon = _recon_ids_in(sorted(var_ids), configs_by_id)
        if configs_by_id and len(var_recon) > 1:
            continue
        base_pinned = (pinned - pinned_recon) if var_recon else pinned
        if configs_by_id and len(_recon_ids_in(sorted(base_pinned | var_ids), configs_by_id)) > 1:
            continue
        combined = tuple(sorted(base_pinned | var_ids))
        if combined not in seen:
            seen.add(combined)
            out.append(combined)
    return out


def axis_option_lists_from_vary_axes(
    vary_axes: Sequence[dict[str, Any]] | None,
) -> list[list[list[int]]]:
    """Build per-axis option lists from ``vary_axes`` specs (skipping completely empty axes)."""
    if not vary_axes:
        return []
    option_lists: list[list[list[int]]] = []
    for axis in vary_axes:
        include_none = bool(axis.get("include_none", False))
        raw_ids = axis.get("config_ids") or ()
        extra_stacks = axis.get("extra_stacks") or ()

        opts: list[list[int]] = []
        seen_opt: set[tuple[int, ...]] = set()
        if include_none:
            opts.append([])
            seen_opt.add(())
        for raw_cid in raw_ids:
            if raw_cid is None:
                continue
            cid = int(raw_cid)
            key = (cid,)
            if key not in seen_opt:
                seen_opt.add(key)
                opts.append([cid])
        for raw_st in extra_stacks:
            norm_st = normalize_tech_stack(raw_st)
            if norm_st and norm_st not in seen_opt:
                seen_opt.add(norm_st)
                opts.append(list(norm_st))
        if opts:
            option_lists.append(opts)
    return option_lists


def compose_tech_stack_axes(
    pinned_tech_ids: Sequence[int] | None,
    vary_axes: Sequence[dict[str, Any]] | None,
    *,
    configs_by_id: dict[int, dict[str, Any]] | None = None,
) -> list[list[int]]:
    """
    Cross-multiply orthogonal variable tech axes and union with global ``pinned_tech_ids``.

    Enforces `reconstruction` stage mutual exclusivity when ``configs_by_id`` is provided:
    multiple reconstruction configs never stack together in the same permutation (e.g. never
    emitting `DLSS-SR + DLSS-RR` or `DLSS-SR + FSR`), while crossing cleanly with `frame_gen`
    and `latency` stages.
    """
    pinned = set(normalize_tech_stack(pinned_tech_ids))
    pinned_recon = set(_recon_ids_in(sorted(pinned), configs_by_id))
    axis_option_lists = axis_option_lists_from_vary_axes(vary_axes)
    if not axis_option_lists:
        if configs_by_id and len(pinned_recon) > 1:
            return []
        return [sorted(pinned)] if pinned else []

    out: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for combo in product(*axis_option_lists):
        varied_ids: set[int] = set()
        for layer in combo:
            varied_ids.update(layer)
        var_recon = _recon_ids_in(sorted(varied_ids), configs_by_id)
        if configs_by_id and len(var_recon) > 1:
            continue
        base_pinned = (pinned - pinned_recon) if var_recon else pinned
        union_ids = base_pinned | varied_ids
        if configs_by_id and len(_recon_ids_in(sorted(union_ids), configs_by_id)) > 1:
            continue
        stack = sorted(union_ids)
        key = tuple(stack)
        if key not in seen:
            seen.add(key)
            out.append(stack)
    return out


def decompose_tech_stacks(
    stacks: Sequence[Sequence[int]],
) -> tuple[list[int], list[list[int]]]:
    """
    Decompose a group's existing tech stacks into ``(pinned_tech_ids, varied_tech_stacks)``
    by pulling the common intersection across all cases into ``pinned_tech_ids``.
    """
    norm_sets = [set(normalize_tech_stack(st)) for st in stacks]
    if not norm_sets:
        return [], [[]]
    common = set.intersection(*norm_sets)
    pinned = sorted(common)
    remainders: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for s in norm_sets:
        rem = tuple(sorted(s - common))
        if rem not in seen:
            seen.add(rem)
            remainders.append(list(rem))
    # All cases shared the exact same non-empty stack -> pure Constant pinned
    if pinned and remainders == [[]]:
        return pinned, []
    return pinned, remainders


def format_tech_stack_label(stack_ids: Sequence[int] | None, ref_data: dict[str, Any] | None) -> str:
    ids = normalize_tech_stack(stack_ids)
    if not ids:
        return "None"
    cfgs = {int(c["id"]): c for c in ((ref_data or {}).get("pipeline_tech_configs") or [])}

    def _stage_rank(cid: int) -> int:
        c = cfgs.get(cid) or {}
        if is_reconstruction_tech(c):
            return 0
        if c.get("generates_frames"):
            return 1
        return 2

    ordered_ids = sorted(
        ids,
        key=lambda cid: (
            _stage_rank(cid),
            str((cfgs.get(cid) or {}).get("technology_name") or "").lower(),
            int(cid),
        ),
    )
    parts: list[str] = []
    for cid in ordered_ids:
        c = cfgs.get(cid)
        if not c:
            parts.append(f"#{cid}")
            continue
        parts.append(format_tech_config_chip_label(c))
    return " + ".join(parts)


@dataclass(frozen=True)
class CaseFieldSpec:
    """Single source of truth metadata for a configurable test-case dimension."""

    key: str
    label: str
    kind: str  # 'entity' | 'coupled_entity' | 'enum' | 'coupled_enum' | 'bool' | 'numeric' | 'resolution' | 'numeric_with_provider' | 'multi_tech' | 'text'
    default_mode: str = "const"  # 'const' | 'var'
    parent_key: str | None = None
    nullable: bool = False
    options_loader: Callable[[dict[str, Any], Any], list[tuple[Any, str]]] | None = None
    formatter: Callable[[Any, dict[str, Any] | None], str] | None = None


def _load_apps(ref_data: dict[str, Any], _parent: Any = None) -> list[tuple[Any, str]]:
    out: list[tuple[Any, str]] = []
    for a in ref_data.get("applications") or []:
        bits = [str(a["title"])]
        if a.get("version"):
            bits.append(f"v{a['version']}")
        out.append((int(a["id"]), " · ".join(bits)))
    return out


def _load_versions(ref_data: dict[str, Any], parent_app_ids: Any = None) -> list[tuple[Any, str]]:
    out: list[tuple[Any, str]] = [(None, "None (Unspecified)")]
    allowed: set[int] | None = None
    if isinstance(parent_app_ids, (list, tuple, set)):
        allowed = {int(x) for x in parent_app_ids if x is not None}
    elif parent_app_ids is not None:
        allowed = {int(parent_app_ids)}
    multi_app = allowed is None or len(allowed) > 1
    for v in ref_data.get("application_versions") or []:
        aid = int(v["application_id"])
        if allowed is not None and aid not in allowed:
            continue
        lbl = f"{v.get('app_title', f'App #{aid}')}: v{v['version_label']}" if multi_app else f"v{v['version_label']}"
        out.append((int(v["id"]), lbl))
    return out


def _load_presets(ref_data: dict[str, Any], parent_app_ids: Any = None) -> list[tuple[Any, str]]:
    out: list[tuple[Any, str]] = [(None, "None (No Preset)")]
    allowed: set[int] | None = None
    if isinstance(parent_app_ids, (list, tuple, set)):
        allowed = {int(x) for x in parent_app_ids if x is not None}
    elif parent_app_ids is not None:
        allowed = {int(parent_app_ids)}
    multi_app = allowed is None or len(allowed) > 1
    for p in ref_data.get("application_presets") or []:
        aid = int(p["application_id"])
        if allowed is not None and aid not in allowed:
            continue
        lbl = f"{p.get('app_title', f'App #{aid}')}: {p['name']}" if multi_app else str(p["name"])
        out.append((int(p["id"]), lbl))
    return out


def _load_scenes(ref_data: dict[str, Any], parent_app_ids: Any = None) -> list[tuple[Any, str]]:
    out: list[tuple[Any, str]] = [(None, "None (No Scene)")]
    allowed: set[int] | None = None
    if isinstance(parent_app_ids, (list, tuple, set)):
        allowed = {int(x) for x in parent_app_ids if x is not None}
    elif parent_app_ids is not None:
        allowed = {int(parent_app_ids)}
    multi_app = allowed is None or len(allowed) > 1
    for sc in ref_data.get("application_scenes") or []:
        aid = int(sc["application_id"])
        if allowed is not None and aid not in allowed:
            continue
        lp = str(sc.get("load_profile") or "").strip()
        sc_name = f"{sc['name']} ({lp})" if lp else str(sc["name"])
        lbl = f"{sc.get('app_title', f'App #{aid}')}: {sc_name}" if multi_app else sc_name
        out.append((int(sc["id"]), lbl))
    return out


def _load_displays(ref_data: dict[str, Any], _parent: Any = None) -> list[tuple[Any, str]]:
    local_id = ref_data.get("local_author_id")
    return [
        (
            int(d["id"]),
            format_hardware_owner_label(
                f"{d['model']} ({d['display_panel_type']}, {d['max_refresh_rate']:g}Hz)",
                d,
                local_id,
            ),
        )
        for d in (ref_data.get("displays") or [])
    ]


def _load_systems(ref_data: dict[str, Any], _parent: Any = None) -> list[tuple[Any, str]]:
    local_id = ref_data.get("local_author_id")
    return [(None, "None")] + [
        (
            int(s["id"]),
            format_hardware_owner_label(format_system_profile_label(s) or f"Profile #{s['id']}", s, local_id),
        )
        for s in (ref_data.get("system_profiles") or [])
    ]


def _load_gpu_drivers(ref_data: dict[str, Any], _parent: Any = None) -> list[tuple[Any, str]]:
    return [(None, "Auto (Observed)")] + [
        (str(v), str(v))
        for v in (ref_data.get("gpu_driver_versions") or [])
        if str(v).strip()
    ]


def _load_os(ref_data: dict[str, Any], _parent: Any = None) -> list[tuple[Any, str]]:
    local_id = ref_data.get("local_author_id")
    return [(None, "None")] + [
        (
            int(o["id"]),
            format_hardware_owner_label(
                " ".join(p for p in (o.get("type"), o.get("distro"), o.get("version")) if p),
                o,
                local_id,
            ),
        )
        for o in (ref_data.get("operating_systems") or [])
    ]


def _load_peripherals(ref_data: dict[str, Any], _parent: Any = None) -> list[tuple[Any, str]]:
    local_id = ref_data.get("local_author_id")
    return [(None, "None")] + [
        (int(p["id"]), format_hardware_owner_label(f"{p['model']} ({p['type']})", p, local_id))
        for p in (ref_data.get("peripherals") or [])
    ]


PROFILE_FIELD_TO_DOMAIN: dict[str, str] = {
    "mb_profile_id": "motherboard",
    "ram_profile_id": "ram",
    "cpu_profile_id": "cpu",
    "gpu_profile_id": "gpu",
}
DOMAIN_TO_PROFILE_FIELD: dict[str, str] = {v: k for k, v in PROFILE_FIELD_TO_DOMAIN.items()}


def _make_domain_profile_loader(domain: str) -> Callable[[dict[str, Any], Any], list[tuple[Any, str]]]:
    def _loader(ref_data: dict[str, Any], _parent: Any = None) -> list[tuple[Any, str]]:
        profs = [
            p
            for p in (ref_data.get("component_profiles") or [])
            if str(p.get("domain") or "").lower() == domain
        ]
        return [(None, "Untracked (None)")] + [
            (int(p["id"]), format_component_profile_badge(p, domain=domain) or f"Profile #{p['id']}")
            for p in profs
        ]

    return _loader


def _format_domain_profile_entity(val: Any, ref_data: dict[str, Any] | None, domain: str) -> str:
    profs = [
        p
        for p in ((ref_data or {}).get("component_profiles") or [])
        if str(p.get("domain") or "").lower() == domain
    ]
    return _format_entity(
        val,
        profs,
        lambda p: format_component_profile_badge(p, domain=domain) or f"Profile #{p['id']}",
        none_txt="Untracked",
    )


def _load_tech_configs(ref_data: dict[str, Any], _parent: Any = None) -> list[tuple[Any, str]]:
    out: list[tuple[Any, str]] = [((), "None (Empty Pipeline)")]
    for c in ref_data.get("pipeline_tech_configs") or []:
        cid = int(c["id"])
        out.append(((cid,), format_tech_stack_label((cid,), ref_data)))
    return out


CASE_FIELD_REGISTRY: tuple[CaseFieldSpec, ...] = (
    CaseFieldSpec(
        key="application_id",
        label="Application",
        kind="entity",
        default_mode="const",
        options_loader=_load_apps,
        formatter=lambda v, rd: _format_entity(v, (rd or {}).get("applications") or [], lambda a: str(a["title"])),
    ),
    CaseFieldSpec(
        key="application_version_id",
        label="App Version",
        kind="coupled_entity",
        default_mode="const",
        parent_key="application_id",
        nullable=True,
        options_loader=_load_versions,
        formatter=lambda v, rd: _format_entity(
            v, (rd or {}).get("application_versions") or [], lambda av: f"v{av['version_label']}", none_txt="None"
        ),
    ),
    CaseFieldSpec(
        key="application_preset_id",
        label="Settings Preset",
        kind="coupled_entity",
        default_mode="const",
        parent_key="application_id",
        nullable=True,
        options_loader=_load_presets,
        formatter=lambda v, rd: _format_entity(v, (rd or {}).get("application_presets") or [], lambda p: str(p["name"]), none_txt="None"),
    ),
    CaseFieldSpec(
        key="scene_id",
        label="Scene",
        kind="coupled_entity",
        default_mode="const",
        parent_key="application_id",
        nullable=True,
        options_loader=_load_scenes,
        formatter=lambda v, rd: _format_entity(v, (rd or {}).get("application_scenes") or [], lambda sc: str(sc["name"]), none_txt="None"),
    ),
    CaseFieldSpec(
        key="display_id",
        label="Display",
        kind="entity",
        default_mode="const",
        options_loader=_load_displays,
        formatter=lambda v, rd: _format_entity(v, (rd or {}).get("displays") or [], lambda d: str(d["model"])),
    ),
    CaseFieldSpec(
        key="tested_refresh_rate_hz",
        label="Refresh Rate (Hz)",
        kind="numeric",
        default_mode="const",
        options_loader=lambda _rd, _p=None: [(hz, f"{hz:g} Hz") for hz in QUICK_REFRESH_RATES],
        formatter=lambda v, _rd: f"{float(v):g} Hz" if v not in (None, MIXED_SENTINEL) else str(v),
    ),
    CaseFieldSpec(
        key="resolution",
        label="Resolution",
        kind="resolution",
        default_mode="const",
        nullable=True,
        options_loader=lambda _rd, _p=None: [(r, format_resolution(r)) for r in QUICK_RESOLUTIONS],
        formatter=lambda v, _rd: format_resolution(v) if v is not MIXED_SENTINEL else "Mixed",
    ),
    CaseFieldSpec(
        key="tested_v_sync_condition",
        label="V-Sync",
        kind="enum",
        default_mode="const",
        options_loader=lambda _rd, _p=None: [(v, v) for v in VSYNC_CONDITIONS],
        formatter=lambda v, _rd: str(v),
    ),
    CaseFieldSpec(
        key="tested_v_sync_provider",
        label="V-Sync Provider",
        kind="coupled_enum",
        default_mode="const",
        parent_key="tested_v_sync_condition",
        nullable=True,
        options_loader=lambda _rd, _p=None: [(v, v or "None") for v in VSYNC_PROVIDERS],
        formatter=lambda v, _rd: "None" if v is None else str(v),
    ),
    CaseFieldSpec(
        key="tested_vrr_condition",
        label="VRR",
        kind="bool",
        default_mode="const",
        options_loader=lambda _rd, _p=None: [(True, "ON"), (False, "OFF")],
        formatter=lambda v, _rd: ("ON" if v else "OFF") if isinstance(v, bool) else str(v),
    ),
    CaseFieldSpec(
        key="framerate_cap_pair",
        label="Framerate Cap",
        kind="numeric_with_provider",
        default_mode="const",
        nullable=True,
        options_loader=lambda _rd, _p=None: [(p, format_cap_pair(p)) for p in QUICK_FPS_CAPS],
        formatter=lambda v, _rd: format_cap_pair(v) if v is not MIXED_SENTINEL else "Mixed",
    ),
    CaseFieldSpec(
        key="tech_config_ids",
        label="Pipeline Tech Stack",
        kind="multi_tech",
        default_mode="var",
        options_loader=_load_tech_configs,
        formatter=lambda v, rd: format_tech_stack_label(v, rd) if v is not MIXED_SENTINEL else "Mixed",
    ),
    CaseFieldSpec(
        key="input_stimulus",
        label="Input Stimulus",
        kind="enum",
        default_mode="const",
        nullable=True,
        options_loader=lambda _rd, _p=None: [(None, "None")] + [(s, s) for s in INPUT_STIMULI],
        formatter=lambda v, _rd: "—" if v in (None, "") else str(v),
    ),
    CaseFieldSpec(
        key="input_action",
        label="Input Action",
        kind="text",
        default_mode="const",
        nullable=True,
        formatter=lambda v, _rd: "—" if v in (None, "") else str(v),
    ),
    CaseFieldSpec(
        key="system_profile_id",
        label="System Profile",
        kind="entity",
        default_mode="const",
        nullable=True,
        options_loader=_load_systems,
        formatter=lambda v, rd: _format_entity(
            v,
            (rd or {}).get("system_profiles") or [],
            lambda s: format_system_profile_label(s) or f"Profile #{s['id']}",
            none_txt="None",
        ),
    ),
    CaseFieldSpec(
        key="mb_profile_id",
        label="Motherboard Profile",
        kind="entity",
        default_mode="const",
        nullable=True,
        options_loader=_make_domain_profile_loader("motherboard"),
        formatter=lambda v, rd: _format_domain_profile_entity(v, rd, "motherboard"),
    ),
    CaseFieldSpec(
        key="ram_profile_id",
        label="RAM Profile",
        kind="entity",
        default_mode="const",
        nullable=True,
        options_loader=_make_domain_profile_loader("ram"),
        formatter=lambda v, rd: _format_domain_profile_entity(v, rd, "ram"),
    ),
    CaseFieldSpec(
        key="cpu_profile_id",
        label="CPU Profile",
        kind="entity",
        default_mode="const",
        nullable=True,
        options_loader=_make_domain_profile_loader("cpu"),
        formatter=lambda v, rd: _format_domain_profile_entity(v, rd, "cpu"),
    ),
    CaseFieldSpec(
        key="gpu_profile_id",
        label="GPU Profile",
        kind="entity",
        default_mode="const",
        nullable=True,
        options_loader=_make_domain_profile_loader("gpu"),
        formatter=lambda v, rd: _format_domain_profile_entity(v, rd, "gpu"),
    ),
    CaseFieldSpec(
        key="gpu_driver_version",
        label="GPU Driver Version",
        kind="text",
        default_mode="const",
        nullable=True,
        options_loader=_load_gpu_drivers,
        formatter=lambda v, _rd: "Auto" if v in (None, "") else str(v),
    ),
    CaseFieldSpec(
        key="operating_system_id",
        label="Operating System",
        kind="entity",
        default_mode="const",
        nullable=True,
        options_loader=_load_os,
        formatter=lambda v, rd: _format_entity(
            v,
            (rd or {}).get("operating_systems") or [],
            lambda o: " ".join(p for p in (o.get("type"), o.get("distro"), o.get("version")) if p),
            none_txt="None",
        ),
    ),
    CaseFieldSpec(
        key="peripheral_id",
        label="Peripheral",
        kind="entity",
        default_mode="const",
        nullable=True,
        options_loader=_load_peripherals,
        formatter=lambda v, rd: _format_entity(v, (rd or {}).get("peripherals") or [], lambda p: str(p["model"]), none_txt="None"),
    ),
    CaseFieldSpec(
        key="status",
        label="Status",
        kind="enum",
        default_mode="const",
        options_loader=lambda _rd, _p=None: [(s, CASE_STATUS_LABELS.get(s, s)) for s in CASE_STATUSES],
        formatter=lambda v, _rd: CASE_STATUS_LABELS.get(str(v), str(v)),
    ),
)

CASE_FIELD_BY_KEY: dict[str, CaseFieldSpec] = {spec.key: spec for spec in CASE_FIELD_REGISTRY}


def _extract_case_field_value(tc: dict[str, Any], key: str) -> Any:
    if key == "framerate_cap_pair":
        return normalize_cap_pair(tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"))
    if key == "resolution":
        return normalize_resolution(tc.get("tested_resolution_w"), tc.get("tested_resolution_h"))
    if key == "tech_config_ids":
        raw = tc.get("tech_config_ids")
        if raw is None and tc.get("tech_stack"):
            raw = [
                (s.get("config_id") if s.get("config_id") is not None else s.get("tech_config_id"))
                for s in tc["tech_stack"]
                if (s.get("config_id") is not None or s.get("tech_config_id") is not None)
            ]
        return normalize_tech_stack(raw)
    if key == "tested_vrr_condition":
        return bool(tc.get("tested_vrr_condition", True))
    if key == "tested_refresh_rate_hz":
        val = tc.get("tested_refresh_rate_hz")
        return float(val) if val is not None else None
    if key == "tested_v_sync_provider":
        if str(tc.get("tested_v_sync_condition") or "OFF") == "OFF":
            return None
        v = tc.get("tested_v_sync_provider")
        return str(v) if v not in (None, "") else None
    if key == "input_action":
        v = tc.get("input_action")
        s = str(v).strip() if v is not None else ""
        return s or None
    if key == "input_stimulus":
        v = tc.get("input_stimulus")
        s = str(v).strip().upper() if v not in (None, "") else ""
        return s or None
    if key == "gpu_driver_version":
        v = tc.get("gpu_driver_version")
        s = str(v).strip() if v is not None else ""
        return s or None
    if key in PROFILE_FIELD_TO_DOMAIN:
        dom = PROFILE_FIELD_TO_DOMAIN[key]
        v = tc.get(key)
        if v is None:
            cp_ids = tc.get("component_profile_ids")
            if isinstance(cp_ids, dict):
                v = cp_ids.get(dom)
            elif isinstance(tc.get("component_profiles"), dict):
                prof = tc["component_profiles"].get(dom)
                v = prof.get("id") if isinstance(prof, dict) else None
        return int(v) if v not in (None, "") else None
    if key in (
        "application_id",
        "application_version_id",
        "application_preset_id",
        "scene_id",
        "display_id",
        "system_profile_id",
        "operating_system_id",
        "peripheral_id",
    ):
        v = tc.get(key)
        return int(v) if v not in (None, "") else None
    return tc.get(key)


def case_condition_signature(row: dict[str, Any]) -> tuple[Any, ...]:
    """Canonical full-condition signature for duplicate detection in the Matrix Planner."""
    vsync = str(row.get("tested_v_sync_condition") or "OFF")
    vsync_prov = str(row.get("tested_v_sync_provider")) if (vsync != "OFF" and row.get("tested_v_sync_provider")) else None
    cap, cap_prov = normalize_cap_pair(row.get("tested_framerate_cap"), row.get("tested_framerate_cap_provider"))
    res_w, res_h = normalize_resolution(row.get("tested_resolution_w"), row.get("tested_resolution_h"))
    ver_raw = row.get("application_version_id")
    ver_id = int(ver_raw) if ver_raw not in (None, "") else None
    preset_raw = row.get("application_preset_id")
    preset_id = int(preset_raw) if preset_raw not in (None, "") else None
    scene_raw = row.get("scene_id")
    scene_id = int(scene_raw) if scene_raw not in (None, "") else None
    overrides_str = canonical_overrides_json(row.get("setting_overrides_json"))
    os_raw = row.get("operating_system_id")
    os_id = int(os_raw) if os_raw not in (None, "") else None
    sys_raw = row.get("system_profile_id")
    sys_id = int(sys_raw) if sys_raw not in (None, "") else None
    prof_sig = tuple(_extract_case_field_value(row, DOMAIN_TO_PROFILE_FIELD[d]) for d in COMPONENT_PROFILE_DOMAINS)
    drv_raw = row.get("gpu_driver_version")
    drv_norm = (str(drv_raw).strip() or None) if drv_raw is not None else None
    periph_raw = row.get("peripheral_id")
    periph_id = int(periph_raw) if periph_raw not in (None, "") else None
    stim_raw = row.get("input_stimulus")
    if "input_stimulus" in row:
        stim_norm = (str(stim_raw).strip().upper() or None) if stim_raw not in (None, "") else None
    else:
        stim_norm = "CLICK"
    action_raw = row.get("input_action")
    action_norm = (str(action_raw).strip() or None) if action_raw is not None else None
    tech_sorted = tuple(sorted(normalize_tech_stack(row.get("tech_config_ids"))))

    return (
        int(row["application_id"]),
        ver_id,
        preset_id,
        scene_id,
        overrides_str,
        os_id,
        sys_id,
        prof_sig,
        drv_norm,
        int(row["display_id"]),
        periph_id,
        round(float(row["tested_refresh_rate_hz"]), 4),
        res_w,
        res_h,
        vsync,
        vsync_prov,
        bool(row.get("tested_vrr_condition", True)),
        cap,
        cap_prov,
        stim_norm,
        action_norm,
        tech_sorted,
    )


def summarize_group_fields(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return {field_key: shared_value | MIXED_SENTINEL} across a group of test cases."""
    if not cases:
        return {spec.key: None for spec in CASE_FIELD_REGISTRY}
    summary: dict[str, Any] = {}
    for spec in CASE_FIELD_REGISTRY:
        vals = [_extract_case_field_value(tc, spec.key) for tc in cases]
        first = vals[0]
        if all(v == first for v in vals[1:]):
            summary[spec.key] = first
        else:
            summary[spec.key] = MIXED_SENTINEL
    return summary


def seed_matrix_from_cases(
    cases: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Derive (constants, variables) from an existing group of cases for 'Clone into Matrix...'."""
    summary = summarize_group_fields(cases)
    constants: dict[str, Any] = {}
    variables: dict[str, list[Any]] = {}
    for spec in CASE_FIELD_REGISTRY:
        if spec.key == "status":
            constants["status"] = "PLANNED"
            continue
        val = summary[spec.key]
        if val is MIXED_SENTINEL:
            uniq: list[Any] = []
            for tc in cases:
                v = _extract_case_field_value(tc, spec.key)
                if v not in uniq:
                    uniq.append(v)
            variables[spec.key] = uniq
        else:
            constants[spec.key] = val
    # If everything in a 1-case group was constant, default tech_config_ids to Var so the planner has an active axis
    if not variables and "tech_config_ids" in constants:
        variables["tech_config_ids"] = [constants.pop("tech_config_ids")]
    return constants, variables


def build_bulk_patch(
    initial_summary: dict[str, Any],
    edited_values: dict[str, Any],
    *,
    presets_by_id: dict[int, dict[str, Any]] | None = None,
    ref_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compare edited values against initial_summary and produce an explicit minimal SQL patch.
    Untouched fields (including MIXED_SENTINEL) are omitted.
    Enforces relational coupling between application_id and application_preset_id.
    """
    if presets_by_id is None and ref_data is not None:
        presets_by_id = {int(p["id"]): p for p in (ref_data.get("application_presets") or [])}

    changed_keys: list[str] = []
    normalized_changes: dict[str, Any] = {}

    for spec in CASE_FIELD_REGISTRY:
        k = spec.key
        if k not in edited_values:
            continue
        new_val = edited_values[k]
        if new_val is MIXED_SENTINEL:
            continue

        # Normalize incoming value by field kind
        if k == "framerate_cap_pair":
            if isinstance(new_val, (tuple, list)) and len(new_val) == 2:
                new_val = normalize_cap_pair(new_val[0], new_val[1])
            else:
                new_val = normalize_cap_pair(new_val, None)
        elif k == "resolution":
            if isinstance(new_val, (tuple, list)) and len(new_val) == 2:
                new_val = normalize_resolution(new_val[0], new_val[1])
            else:
                new_val = (None, None)
        elif k == "tech_config_ids":
            new_val = normalize_tech_stack(new_val)
        elif k == "tested_vrr_condition":
            new_val = bool(new_val)
        elif k == "tested_refresh_rate_hz":
            new_val = float(new_val) if new_val not in (None, "") else None
        elif k in ("input_action", "gpu_driver_version"):
            s = str(new_val).strip() if new_val is not None else ""
            new_val = s or None
        elif k == "input_stimulus":
            s = str(new_val).strip().upper() if new_val not in (None, "") else ""
            new_val = s or None
        elif k in (
            "application_id",
            "application_version_id",
            "application_preset_id",
            "scene_id",
            "display_id",
            "system_profile_id",
            "mb_profile_id",
            "ram_profile_id",
            "cpu_profile_id",
            "gpu_profile_id",
            "operating_system_id",
            "peripheral_id",
        ):
            new_val = int(new_val) if new_val not in (None, "") else None

        init_val = initial_summary.get(k, MIXED_SENTINEL)
        if init_val is not MIXED_SENTINEL and new_val == init_val:
            continue
        changed_keys.append(k)
        normalized_changes[k] = new_val

    # --- Coupled Field Enforcement ---
    # 1. application_id <-> application_preset_id
    if "application_id" in normalized_changes:
        new_app_id = normalized_changes["application_id"]
        if new_app_id is None:
            raise ValueError("Application cannot be cleared to None.")
        if "application_preset_id" in normalized_changes:
            pid = normalized_changes["application_preset_id"]
            if pid is not None and presets_by_id is not None:
                pr = presets_by_id.get(int(pid))
                if pr is None or int(pr["application_id"]) != int(new_app_id):
                    raise ValueError("Selected Settings Preset does not belong to the chosen Application.")
        else:
            # Application changed without choosing a matching preset -> clear preset to None so no invalid pair survives
            normalized_changes["application_preset_id"] = None
            if "application_preset_id" not in changed_keys:
                changed_keys.append("application_preset_id")
    elif "application_preset_id" in normalized_changes:
        pid = normalized_changes["application_preset_id"]
        if pid is not None:
            init_app = initial_summary.get("application_id", MIXED_SENTINEL)
            if init_app is MIXED_SENTINEL:
                raise ValueError("Cannot assign a Settings Preset across cases with mixed Applications.")
            if presets_by_id is not None:
                pr = presets_by_id.get(int(pid))
                if pr is None or int(pr["application_id"]) != int(init_app):
                    raise ValueError("Selected Settings Preset belongs to a different Application.")

    # 1A. application_id <-> application_version_id
    versions_by_id = (
        {int(v["id"]): v for v in (ref_data.get("application_versions") or [])}
        if ref_data is not None
        else None
    )
    if "application_id" in normalized_changes:
        new_app_id = normalized_changes["application_id"]
        if "application_version_id" in normalized_changes:
            vid = normalized_changes["application_version_id"]
            if vid is not None and versions_by_id is not None:
                ver = versions_by_id.get(int(vid))
                if ver is None or int(ver["application_id"]) != int(new_app_id):
                    raise ValueError("Selected Application Version does not belong to the chosen Application.")
        else:
            normalized_changes["application_version_id"] = None
            if "application_version_id" not in changed_keys:
                changed_keys.append("application_version_id")
    elif "application_version_id" in normalized_changes:
        vid = normalized_changes["application_version_id"]
        if vid is not None:
            init_app = initial_summary.get("application_id", MIXED_SENTINEL)
            if init_app is MIXED_SENTINEL:
                raise ValueError("Cannot assign an Application Version across cases with mixed Applications.")
            if versions_by_id is not None:
                ver = versions_by_id.get(int(vid))
                if ver is None or int(ver["application_id"]) != int(init_app):
                    raise ValueError("Selected Application Version belongs to a different Application.")

    # 1B. application_id <-> scene_id
    scenes_by_id = (
        {int(sc["id"]): sc for sc in (ref_data.get("application_scenes") or [])}
        if ref_data is not None
        else None
    )
    if "application_id" in normalized_changes:
        new_app_id = normalized_changes["application_id"]
        if "scene_id" in normalized_changes:
            sid = normalized_changes["scene_id"]
            if sid is not None and scenes_by_id is not None:
                sc = scenes_by_id.get(int(sid))
                if sc is None or int(sc["application_id"]) != int(new_app_id):
                    raise ValueError("Selected Benchmark Scene does not belong to the chosen Application.")
        else:
            normalized_changes["scene_id"] = None
            if "scene_id" not in changed_keys:
                changed_keys.append("scene_id")
    elif "scene_id" in normalized_changes:
        sid = normalized_changes["scene_id"]
        if sid is not None:
            init_app = initial_summary.get("application_id", MIXED_SENTINEL)
            if init_app is MIXED_SENTINEL:
                raise ValueError("Cannot assign a Benchmark Scene across cases with mixed Applications.")
            if scenes_by_id is not None:
                sc = scenes_by_id.get(int(sid))
                if sc is None or int(sc["application_id"]) != int(init_app):
                    raise ValueError("Selected Benchmark Scene belongs to a different Application.")

    # 2. tested_v_sync_condition == 'OFF' clears tested_v_sync_provider
    if normalized_changes.get("tested_v_sync_condition") == "OFF":
        normalized_changes["tested_v_sync_provider"] = None
        if "tested_v_sync_provider" not in changed_keys and initial_summary.get("tested_v_sync_provider") is not None:
            changed_keys.append("tested_v_sync_provider")

    # --- Translate to SQL columns + link-table patches + human-readable patch summary ---
    db_fields: dict[str, Any] = {}
    component_profile_updates: dict[str, int | None] = {}
    tech_config_ids: tuple[int, ...] | None = None
    summary_lines: list[str] = []

    for k in changed_keys:
        val = normalized_changes[k]
        spec = CASE_FIELD_BY_KEY[k]
        if k == "framerate_cap_pair":
            cap, prov = val
            db_fields["tested_framerate_cap"] = cap
            db_fields["tested_framerate_cap_provider"] = prov
        elif k == "resolution":
            w, h = val
            db_fields["tested_resolution_w"] = w
            db_fields["tested_resolution_h"] = h
        elif k == "tech_config_ids":
            tech_config_ids = val
        elif k == "tested_vrr_condition":
            db_fields["tested_vrr_condition"] = 1 if val else 0
        elif k in PROFILE_FIELD_TO_DOMAIN:
            component_profile_updates[PROFILE_FIELD_TO_DOMAIN[k]] = val
        else:
            db_fields[k] = val

        val_txt = spec.formatter(val, ref_data) if spec.formatter else str(val)
        summary_lines.append(f"{spec.label} → {val_txt}")

    return {
        "fields": db_fields,
        "component_profile_updates": component_profile_updates,
        "tech_config_ids": tech_config_ids,
        "changed_keys": changed_keys,
        "summary_lines": summary_lines,
    }


def generate_matrix_permutations(
    constants: dict[str, Any],
    variables: dict[str, Sequence[Any]],
    presets_by_app: dict[int, Sequence[int]],
    existing_signatures: set[tuple[Any, ...]] | None = None,
    *,
    pinned_tech_ids: Sequence[int] | None = None,
    varied_tech_stacks: Sequence[Sequence[int]] | None = None,
    tech_vary_axes: Sequence[dict[str, Any]] | None = None,
    tech_configs_by_id: dict[int, dict[str, Any]] | None = None,
    versions_by_app: dict[int, Sequence[int]] | None = None,
    scenes_by_app: dict[int, Sequence[int]] | None = None,
    setting_sweeps: dict[str, Sequence[Any]] | None = None,
    preset_settings_by_id: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Generate relationally valid test-case permutations from Constants and Variation Axes.

    Supports composable Pipeline Tech Stacks via ``pinned_tech_ids`` (constant layers
    applied to every permutation) combined with either ``tech_vary_axes`` (multi-axis
    orthogonal cross-sweep ``Pinned ∪ Axis 1 × Axis 2 [× ...]``) or legacy flat
    ``varied_tech_stacks`` (where ``[]`` represents Baseline / Pinned-only). Each final
    stack is sorted and deduplicated in order-preserving fashion.

    Enforces relational coupling:
      - `application_version_id` and `application_preset_id` are paired ONLY with their owning
        `application_id` (falling back to `None` when an app has no selected/available item).
      - `setting_sweeps` sweeps tracked application settings in their explicit provided order,
        computing sparse `setting_overrides_json` against `preset_settings_by_id` when supplied.
      - `tested_v_sync_condition == 'OFF'` forces `tested_v_sync_provider = None`.
      - `framerate_cap_pair` unpacks `(cap, provider)` with `Uncapped -> (None, None)`.
    Tags each emitted row with `exists: bool` against `existing_signatures`.
    """
    existing = existing_signatures or set()

    # 1. Build valid (application_id, application_version_id, application_preset_id) tuples
    raw_apps = list(variables["application_id"]) if "application_id" in variables else [constants.get("application_id")]
    app_ids = [int(a) for a in raw_apps if a not in (None, "")]
    if not app_ids:
        return []

    if "application_version_id" in variables:
        raw_versions = list(variables["application_version_id"])
    else:
        raw_versions = [constants.get("application_version_id")]
    selected_versions = [int(v) if v not in (None, "") else None for v in raw_versions]

    if "application_preset_id" in variables:
        raw_presets = list(variables["application_preset_id"])
    else:
        raw_presets = [constants.get("application_preset_id")]
    selected_presets = [int(p) if p not in (None, "") else None for p in raw_presets]

    if "scene_id" in variables:
        raw_scenes = list(variables["scene_id"])
    else:
        raw_scenes = [constants.get("scene_id")]
    selected_scenes = [int(s) if s not in (None, "") else None for s in raw_scenes]

    app_ver_preset_tuples: list[tuple[int, int | None, int | None, int | None]] = []
    seen_avp: set[tuple[int, int | None, int | None, int | None]] = set()
    for aid in app_ids:
        if versions_by_app is not None:
            valid_vers = {int(vid) for vid in (versions_by_app.get(aid) or ())}
            matching_vers = [vid for vid in selected_versions if vid is None or vid in valid_vers]
        else:
            matching_vers = list(selected_versions)
        if not matching_vers:
            matching_vers = [None]

        valid_for_app = {int(pid) for pid in (presets_by_app.get(aid) or ())}
        matching_presets = [pid for pid in selected_presets if pid is None or pid in valid_for_app]
        if not matching_presets:
            matching_presets = [None]

        if scenes_by_app is not None:
            valid_scenes = {int(sid) for sid in (scenes_by_app.get(aid) or ())}
            matching_scenes = [sid for sid in selected_scenes if sid is None or sid in valid_scenes]
        else:
            matching_scenes = list(selected_scenes)
        if not matching_scenes:
            matching_scenes = [None]

        for vid in matching_vers:
            for pid in matching_presets:
                for sid in matching_scenes:
                    tup = (aid, vid, pid, sid)
                    if tup not in seen_avp:
                        seen_avp.add(tup)
                        app_ver_preset_tuples.append(tup)

    # 2. Collect all other axes (excluding coupled app/version/preset/scene keys)
    use_composable_tech = (
        pinned_tech_ids is not None
        or varied_tech_stacks is not None
        or tech_vary_axes is not None
    )
    other_keys = [
        spec.key
        for spec in CASE_FIELD_REGISTRY
        if spec.key not in ("application_id", "application_version_id", "application_preset_id", "scene_id")
    ]
    axis_keys: list[str] = []
    axis_values: list[list[Any]] = []
    fixed_other: dict[str, Any] = {}

    for k in other_keys:
        if k == "tech_config_ids" and use_composable_tech:
            if tech_vary_axes is not None:
                composed_stacks = [
                    tuple(s)
                    for s in compose_tech_stack_axes(
                        pinned_tech_ids, tech_vary_axes, configs_by_id=tech_configs_by_id
                    )
                ]
            else:
                composed_stacks = compose_tech_stacks(
                    pinned_tech_ids, varied_tech_stacks, configs_by_id=tech_configs_by_id
                )
            if not composed_stacks:
                return []
            if len(composed_stacks) == 1:
                fixed_other[k] = composed_stacks[0]
            else:
                axis_keys.append(k)
                axis_values.append(composed_stacks)
            continue

        if k in variables:
            vals = list(variables[k])
            if not vals:
                return []
            axis_keys.append(k)
            axis_values.append(vals)
        else:
            fixed_other[k] = constants.get(k)

    # 2B. Optional tracked setting sweep axes (order-preserving)
    sweep_keys: list[str] = []
    sweep_value_lists: list[list[Any]] = []
    for skey, svals in (setting_sweeps or {}).items():
        clean_skey = str(skey or "").strip()
        vals_list = list(svals or ())
        if not clean_skey or not vals_list:
            continue
        sweep_keys.append(clean_skey)
        sweep_value_lists.append(vals_list)

    base_overrides = parse_json_dict(constants.get("setting_overrides_json"))

    # 3. Expand Cartesian product over (app_ver_preset_tuples x other variable axes x setting_sweeps)
    results: list[dict[str, Any]] = []
    seen_sigs: set[tuple[Any, ...]] = set()

    all_product_axes = [app_ver_preset_tuples, *axis_values, *sweep_value_lists]
    n_field_axes = len(axis_keys)

    for combo in product(*all_product_axes):
        aid, vid, pid, sid = combo[0]
        merged: dict[str, Any] = dict(fixed_other)
        for idx, k in enumerate(axis_keys):
            merged[k] = combo[idx + 1]

        # Build sparse setting_overrides_json for this permutation
        desired_ov = dict(base_overrides)
        sweep_map: dict[str, Any] = {}
        for s_idx, skey in enumerate(sweep_keys):
            sval = combo[1 + n_field_axes + s_idx]
            desired_ov[skey] = sval
            sweep_map[skey] = sval

        if preset_settings_by_id is not None and pid is not None and pid in preset_settings_by_id:
            sparse_ov = compute_sparse_overrides(preset_settings_by_id[pid], desired_ov)
        else:
            sparse_ov = desired_ov
        overrides_json = canonical_overrides_json(sparse_ov)

        vsync = str(merged.get("tested_v_sync_condition") or "OFF")
        vsync_prov = None if vsync == "OFF" else (merged.get("tested_v_sync_provider") or None)

        cap_raw = merged.get("framerate_cap_pair")
        if isinstance(cap_raw, (tuple, list)) and len(cap_raw) == 2:
            cap_val, cap_prov = normalize_cap_pair(cap_raw[0], cap_raw[1])
        else:
            cap_val, cap_prov = normalize_cap_pair(
                merged.get("tested_framerate_cap"),
                merged.get("tested_framerate_cap_provider"),
            )

        res_raw = merged.get("resolution")
        if isinstance(res_raw, (tuple, list)) and len(res_raw) == 2:
            res_w, res_h = normalize_resolution(res_raw[0], res_raw[1])
        else:
            res_w, res_h = normalize_resolution(
                merged.get("tested_resolution_w"),
                merged.get("tested_resolution_h"),
            )

        if "input_stimulus" in merged:
            raw_stim = merged.get("input_stimulus")
            stim = (str(raw_stim).strip().upper() or None) if raw_stim not in (None, "") else None
        else:
            stim = "CLICK"
        raw_action = merged.get("input_action")
        if raw_action not in (None, ""):
            action_val = str(raw_action).strip() or None
        else:
            action_val = DEFAULT_ACTION_BY_STIMULUS.get(stim) if stim else None

        drv_raw = merged.get("gpu_driver_version")
        drv_val = (str(drv_raw).strip() or None) if drv_raw not in (None, "") else None

        tech_ids = list(normalize_tech_stack(merged.get("tech_config_ids")))
        disp_raw = merged.get("display_id")
        if disp_raw in (None, ""):
            continue
        hz_raw = merged.get("tested_refresh_rate_hz")
        hz_val = float(hz_raw) if hz_raw not in (None, "") else 240.0

        row: dict[str, Any] = {
            "application_id": int(aid),
            "application_version_id": vid,
            "application_preset_id": pid,
            "scene_id": sid,
            "setting_overrides_json": overrides_json,
            "setting_sweep_values": sweep_map,
            "display_id": int(disp_raw),
            "operating_system_id": int(merged["operating_system_id"]) if merged.get("operating_system_id") not in (None, "") else None,
            "system_profile_id": int(merged["system_profile_id"]) if merged.get("system_profile_id") not in (None, "") else None,
            "mb_profile_id": int(merged["mb_profile_id"]) if merged.get("mb_profile_id") not in (None, "") else None,
            "ram_profile_id": int(merged["ram_profile_id"]) if merged.get("ram_profile_id") not in (None, "") else None,
            "cpu_profile_id": int(merged["cpu_profile_id"]) if merged.get("cpu_profile_id") not in (None, "") else None,
            "gpu_profile_id": int(merged["gpu_profile_id"]) if merged.get("gpu_profile_id") not in (None, "") else None,
            "gpu_driver_version": drv_val,
            "peripheral_id": int(merged["peripheral_id"]) if merged.get("peripheral_id") not in (None, "") else None,
            "tested_resolution_w": res_w,
            "tested_resolution_h": res_h,
            "tested_refresh_rate_hz": hz_val,
            "tested_v_sync_condition": vsync,
            "tested_v_sync_provider": vsync_prov,
            "tested_vrr_condition": bool(merged.get("tested_vrr_condition", True)),
            "tested_framerate_cap": cap_val,
            "tested_framerate_cap_provider": cap_prov,
            "input_stimulus": stim,
            "input_action": action_val,
            "tech_config_ids": tech_ids,
            "status": str(merged.get("status") or "PLANNED"),
        }

        sig = case_condition_signature(row)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        exists = sig in existing
        row["signature"] = sig
        row["exists"] = exists
        row["selected"] = not exists
        results.append(row)

    return results


def load_project_case_signatures(conn: sqlite3.Connection, project_id: int) -> set[tuple[Any, ...]]:
    """Query existing test_case condition signatures for a project directly from SQLite."""
    rows = conn.execute(
        "SELECT * FROM test_case WHERE project_id = ?;",
        (int(project_id),),
    ).fetchall()
    if not rows:
        return set()
    cids = [int(r["id"]) for r in rows]
    stack_by_case: dict[int, list[int]] = {cid: [] for cid in cids}
    for chunk in iter_id_chunks(cids):
        placeholders = ", ".join("?" for _ in chunk)
        for lnk in conn.execute(
            f"""
            SELECT test_case_id, tech_config_id
            FROM lnk_case_tech_config
            WHERE test_case_id IN ({placeholders})
            ORDER BY test_case_id ASC, pipeline_order ASC;
            """,
            chunk,
        ):
            stack_by_case[int(lnk["test_case_id"])].append(int(lnk["tech_config_id"]))

    profs_by_case = get_profiles_for_cases(conn, cids)
    sigs: set[tuple[Any, ...]] = set()
    for r in rows:
        d = dict(r)
        cid = int(d["id"])
        d["tech_config_ids"] = stack_by_case.get(cid, [])
        c_profs = profs_by_case.get(cid, {})
        for dom, fkey in DOMAIN_TO_PROFILE_FIELD.items():
            d[fkey] = int(c_profs[dom]["id"]) if dom in c_profs else None
        sigs.add(case_condition_signature(d))
    return sigs


def apply_bulk_patch(
    conn: sqlite3.Connection,
    case_ids: Sequence[int],
    patch: dict[str, Any],
) -> int:
    """
    Atomically apply an explicit bulk patch to `case_ids` on an open SQLite connection.
    Only columns present in `patch['fields']`, optional `tech_config_ids`, and optional
    per-domain `component_profile_updates` are modified (untouched domains are never clobbered).
    """
    unique_ids = sorted({int(cid) for cid in case_ids})
    fields = dict(patch.get("fields") or {})
    tech_ids = patch.get("tech_config_ids")
    profile_updates: dict[str, int | None] = dict(patch.get("component_profile_updates") or {})
    for p_fkey, dom in PROFILE_FIELD_TO_DOMAIN.items():
        if p_fkey in fields:
            raw_v = fields.pop(p_fkey)
            profile_updates[dom] = int(raw_v) if raw_v not in (None, "") else None
    if not unique_ids or (not fields and tech_ids is None and not profile_updates):
        return 0

    rows: list[sqlite3.Row] = []
    for chunk in iter_id_chunks(unique_ids):
        ph = ", ".join("?" for _ in chunk)
        rows.extend(
            conn.execute(
                f"SELECT id, project_id, application_id, application_preset_id FROM test_case WHERE id IN ({ph});",
                chunk,
            ).fetchall()
        )
    if not rows:
        return 0

    # Coupled relational safety check at the SQL boundary
    if "application_version_id" in fields and fields["application_version_id"] is not None:
        vid = int(fields["application_version_id"])
        v_row = conn.execute(
            "SELECT application_id FROM application_version WHERE id = ?;",
            (vid,),
        ).fetchone()
        if not v_row:
            raise ValueError(f"Application version #{vid} does not exist.")
        ver_app_id = int(v_row["application_id"])
        target_app_override = int(fields["application_id"]) if "application_id" in fields else None
        for r in rows:
            eff_app = target_app_override if target_app_override is not None else int(r["application_id"])
            if eff_app != ver_app_id:
                raise ValueError(
                    f"Cannot assign Application Version #{vid} to Case #{r['id']} (different Application)."
                )
    elif "application_id" in fields and "application_version_id" not in fields:
        fields["application_version_id"] = None

    if "application_preset_id" in fields and fields["application_preset_id"] is not None:
        pid = int(fields["application_preset_id"])
        p_row = conn.execute(
            "SELECT application_id FROM application_presets WHERE id = ?;",
            (pid,),
        ).fetchone()
        if not p_row:
            raise ValueError(f"Settings preset #{pid} does not exist.")
        preset_app_id = int(p_row["application_id"])
        target_app_override = int(fields["application_id"]) if "application_id" in fields else None
        for r in rows:
            eff_app = target_app_override if target_app_override is not None else int(r["application_id"])
            if eff_app != preset_app_id:
                raise ValueError(
                    f"Cannot assign Settings Preset #{pid} to Case #{r['id']} (different Application)."
                )
    elif "application_id" in fields and "application_preset_id" not in fields:
        # Changing application_id without an explicit preset clears incompatible presets automatically
        fields["application_preset_id"] = None

    if "scene_id" in fields and fields["scene_id"] is not None:
        sid = int(fields["scene_id"])
        sc_row = conn.execute(
            "SELECT application_id FROM application_scene WHERE id = ?;",
            (sid,),
        ).fetchone()
        if not sc_row:
            raise ValueError(f"Benchmark Scene #{sid} does not exist.")
        scene_app_id = int(sc_row["application_id"])
        target_app_override = int(fields["application_id"]) if "application_id" in fields else None
        for r in rows:
            eff_app = target_app_override if target_app_override is not None else int(r["application_id"])
            if eff_app != scene_app_id:
                raise ValueError(
                    f"Cannot assign Benchmark Scene #{sid} to Case #{r['id']} (different Application)."
                )
    elif "application_id" in fields and "scene_id" not in fields:
        fields["scene_id"] = None

    if tech_ids is not None:
        norm_tech = list(normalize_tech_stack(tech_ids))
        if len(norm_tech) >= 2:
            recon_names: list[str] = []
            for t_chunk in iter_id_chunks(norm_tech):
                tph = ", ".join("?" for _ in t_chunk)
                for trow in conn.execute(
                    f"""
                    SELECT t.name, t.stage_category, t.upscales_frames, t.denoises_frames
                    FROM pipeline_tech_config cfg
                    JOIN pipeline_technology t ON t.id = cfg.technology_id
                    WHERE cfg.id IN ({tph});
                    """,
                    t_chunk,
                ).fetchall():
                    if is_reconstruction_tech(dict(trow)):
                        recon_names.append(str(trow["name"]))
            if len(recon_names) > 1:
                raise ValueError(
                    "Pipeline tech stack cannot combine multiple mutually-exclusive reconstruction stages "
                    f"({', '.join(recon_names)})."
                )
        fields["tech_stack_key"] = tech_stack_key(norm_tech)
    else:
        norm_tech = None

    updated = len(rows)
    if fields:
        set_clause = ", ".join(f"{col} = ?" for col in fields)
        field_vals = list(fields.values())
        updated = 0
        for chunk in iter_id_chunks(unique_ids):
            ph = ", ".join("?" for _ in chunk)
            cur = conn.execute(
                f"UPDATE test_case SET {set_clause} WHERE id IN ({ph});",
                [*field_vals, *chunk],
            )
            updated += max(0, int(cur.rowcount or 0))

    if norm_tech is not None:
        for chunk in iter_id_chunks(unique_ids):
            ph = ", ".join("?" for _ in chunk)
            conn.execute(
                f"DELETE FROM lnk_case_tech_config WHERE test_case_id IN ({ph});",
                chunk,
            )
        if norm_tech:
            link_rows = [
                (cid, cfg_id, order_idx)
                for cid in unique_ids
                for order_idx, cfg_id in enumerate(norm_tech, start=1)
            ]
            conn.executemany(
                "INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order) VALUES (?, ?, ?);",
                link_rows,
            )

    if profile_updates:
        for cid in unique_ids:
            set_test_case_profiles(conn, cid, profile_updates, replace_all=False)

    now = _now_iso()
    for pid_proj in {int(r["project_id"]) for r in rows}:
        conn.execute("UPDATE project SET ts_last_modified = ? WHERE id = ?;", (now, pid_proj))

    return updated


def create_planned_cases(
    conn: sqlite3.Connection,
    project_id: int,
    planned_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """
    Atomically insert planned matrix cases into `test_case` + `lnk_case_tech_config`.
    Re-checks project signatures inside the transaction to guarantee zero duplicate creation.
    """
    pid_int = int(project_id)
    existing_sigs = load_project_case_signatures(conn, pid_int)
    created_ids: list[int] = []
    skipped_existing = 0

    for row in planned_rows:
        sig = case_condition_signature(row)
        if sig in existing_sigs:
            skipped_existing += 1
            continue

        ver_raw = row.get("application_version_id")
        ver_id = int(ver_raw) if ver_raw not in (None, "") else None
        preset_raw = row.get("application_preset_id")
        preset_id = int(preset_raw) if preset_raw not in (None, "") else None
        scene_raw = row.get("scene_id")
        scene_id = int(scene_raw) if scene_raw not in (None, "") else None
        overrides_str = canonical_overrides_json(row.get("setting_overrides_json"))
        app_id = int(row["application_id"])
        if ver_id is not None:
            v_row = conn.execute(
                "SELECT application_id FROM application_version WHERE id = ?;",
                (ver_id,),
            ).fetchone()
            if not v_row or int(v_row["application_id"]) != app_id:
                raise ValueError(
                    f"Invalid permutation: version #{ver_id} does not belong to application #{app_id}."
                )
        if preset_id is not None:
            p_row = conn.execute(
                "SELECT application_id FROM application_presets WHERE id = ?;",
                (preset_id,),
            ).fetchone()
            if not p_row or int(p_row["application_id"]) != app_id:
                raise ValueError(
                    f"Invalid permutation: preset #{preset_id} does not belong to application #{app_id}."
                )
        if scene_id is not None:
            sc_row = conn.execute(
                "SELECT application_id FROM application_scene WHERE id = ?;",
                (scene_id,),
            ).fetchone()
            if not sc_row or int(sc_row["application_id"]) != app_id:
                raise ValueError(
                    f"Invalid permutation: scene #{scene_id} does not belong to application #{app_id}."
                )

        tech_ids = list(normalize_tech_stack(row.get("tech_config_ids")))
        if tech_ids:
            ph_t = ", ".join("?" for _ in tech_ids)
            rec_rows = conn.execute(
                f"""
                SELECT cfg.id, t.name, t.stage_category, t.upscales_frames, t.denoises_frames
                FROM pipeline_tech_config cfg
                JOIN pipeline_technology t ON t.id = cfg.technology_id
                WHERE cfg.id IN ({ph_t});
                """,
                tech_ids,
            ).fetchall()
            recon_hits = [dict(r) for r in rec_rows if is_reconstruction_tech(dict(r))]
            if len(recon_hits) > 1:
                names = ", ".join(str(r["name"]) for r in recon_hits)
                raise ValueError(
                    f"Invalid permutation: cannot combine multiple Reconstruction stages ({names})."
                )
        stack_key = tech_stack_key(tech_ids)
        vsync = str(row.get("tested_v_sync_condition") or "OFF")
        vsync_prov = None if vsync == "OFF" else (row.get("tested_v_sync_provider") or None)
        cap_val, cap_prov = normalize_cap_pair(row.get("tested_framerate_cap"), row.get("tested_framerate_cap_provider"))
        res_w, res_h = normalize_resolution(row.get("tested_resolution_w"), row.get("tested_resolution_h"))

        raw_stim = row.get("input_stimulus")
        if "input_stimulus" in row:
            stim_db = (str(raw_stim).strip().upper() or None) if raw_stim not in (None, "") else None
        else:
            stim_db = "CLICK"
        drv_raw = row.get("gpu_driver_version")
        drv_db = (str(drv_raw).strip() or None) if drv_raw not in (None, "") else None

        tc_fields: dict[str, Any] = {
            "project_id": pid_int,
            "application_id": app_id,
            "application_version_id": ver_id,
            "application_preset_id": preset_id,
            "scene_id": scene_id,
            "setting_overrides_json": overrides_str,
            "operating_system_id": row.get("operating_system_id"),
            "system_profile_id": row.get("system_profile_id"),
            "gpu_driver_version": drv_db,
            "display_id": int(row["display_id"]),
            "peripheral_id": row.get("peripheral_id"),
            "tested_resolution_w": res_w,
            "tested_resolution_h": res_h,
            "tested_refresh_rate_hz": float(row["tested_refresh_rate_hz"]),
            "tested_v_sync_condition": vsync,
            "tested_v_sync_provider": vsync_prov,
            "tested_vrr_condition": 1 if bool(row.get("tested_vrr_condition", True)) else 0,
            "tested_framerate_cap": cap_val,
            "tested_framerate_cap_provider": cap_prov,
            "input_stimulus": stim_db,
            "input_action": (str(row.get("input_action")).strip() or None) if row.get("input_action") is not None else None,
            "tech_stack_key": stack_key,
            "status": str(row.get("status") or "PLANNED"),
        }
        for prov_key in ("uid", "author_id", "origin_instance_id"):
            if row.get(prov_key):
                tc_fields[prov_key] = row[prov_key]
        tc_fields = populate_provenance_fields(conn, "test_case", tc_fields)
        tc_cols = list(tc_fields.keys())
        tc_vals = [tc_fields[c] for c in tc_cols]
        cur = conn.execute(
            f"INSERT INTO test_case ({', '.join(tc_cols)}) VALUES ({', '.join('?' for _ in tc_cols)});",
            tc_vals,
        )
        new_id = int(cur.lastrowid)
        if tech_ids:
            conn.executemany(
                "INSERT INTO lnk_case_tech_config (test_case_id, tech_config_id, pipeline_order) VALUES (?, ?, ?);",
                [(new_id, cfg_id, idx) for idx, cfg_id in enumerate(tech_ids, start=1)],
            )
        prof_map_row = {
            dom: _extract_case_field_value(row, fkey)
            for dom, fkey in DOMAIN_TO_PROFILE_FIELD.items()
        }
        if any(v is not None for v in prof_map_row.values()):
            set_test_case_profiles(conn, new_id, prof_map_row, replace_all=True)
        existing_sigs.add(sig)
        created_ids.append(new_id)

    if created_ids:
        conn.execute("UPDATE project SET ts_last_modified = ? WHERE id = ?;", (_now_iso(), pid_int))

    return {
        "created_ids": created_ids,
        "created_count": len(created_ids),
        "skipped_existing": skipped_existing,
    }
