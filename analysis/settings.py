from __future__ import annotations

from collections.abc import Sequence
import json
import re
from typing import Any


_KEY_SANITIZE_RX = re.compile(r"[^a-z0-9]+")

_ACRONYM_TOKENS: dict[str, str] = {
    "ao": "AO",
    "api": "API",
    "cpu": "CPU",
    "dlss": "DLSS",
    "dof": "DoF",
    "fov": "FOV",
    "fps": "FPS",
    "fsr": "FSR",
    "fxaa": "FXAA",
    "gi": "GI",
    "gpu": "GPU",
    "hdr": "HDR",
    "ingame": "In-Game",
    "lod": "LOD",
    "lsfg": "LSFG",
    "msaa": "MSAA",
    "os": "OS",
    "pt": "PT",
    "ram": "RAM",
    "rt": "RT",
    "rtao": "RTAO",
    "rtgi": "RTGI",
    "rtx": "RTX",
    "smaa": "SMAA",
    "ssao": "SSAO",
    "ssr": "SSR",
    "taa": "TAA",
    "tsr": "TSR",
    "vram": "VRAM",
    "vrr": "VRR",
    "vsync": "V-Sync",
    "xess": "XeSS",
}

# Standard quality progression used ONLY as a gentle default ordering when auto-harvesting legacy JSON
_STANDARD_TIER_ORDER: dict[str, int] = {
    "off": 0,
    "disabled": 1,
    "none": 2,
    "lowest": 10,
    "very low": 15,
    "low": 20,
    "medium": 30,
    "med": 30,
    "normal": 35,
    "high": 40,
    "very high": 45,
    "ultra": 50,
    "epic": 55,
    "cinematic": 60,
    "psycho": 65,
    "overdrive": 70,
    "extreme": 75,
    "max": 80,
    "on": 90,
    "enabled": 91,
    # Upscaler quality presets (highest render res -> lowest render res)
    "native": 100,
    "dlaa": 101,
    "ultra quality": 105,
    "quality": 110,
    "balanced": 120,
    "performance": 130,
    "ultra performance": 140,
}

# Quick-add common PC graphics knobs for the Applications -> Tracked Settings UI
COMMON_SETTING_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "setting_key": "textures",
        "display_label": "Textures",
        "value_type": "choice",
        "allowed_values": ["Low", "Medium", "High", "Ultra", "Cinematic"],
    },
    {
        "setting_key": "shadows",
        "display_label": "Shadows",
        "value_type": "choice",
        "allowed_values": ["Off", "Low", "Medium", "High", "Ultra"],
    },
    {
        "setting_key": "volumetric_fog",
        "display_label": "Volumetric Fog",
        "value_type": "choice",
        "allowed_values": ["Off", "Low", "Medium", "High", "Ultra"],
    },
    {
        "setting_key": "reflections",
        "display_label": "Reflections",
        "value_type": "choice",
        "allowed_values": ["Off", "Low", "Medium", "High", "Ultra", "Psycho"],
    },
    {
        "setting_key": "global_illumination",
        "display_label": "Global Illumination",
        "value_type": "choice",
        "allowed_values": ["Off", "Low", "Medium", "High", "Ultra"],
    },
    {
        "setting_key": "ray_tracing",
        "display_label": "Ray Tracing",
        "value_type": "choice",
        "allowed_values": ["Off", "Low", "Medium", "High", "Ultra", "Overdrive"],
    },
    {
        "setting_key": "path_tracing",
        "display_label": "Path Tracing",
        "value_type": "boolean",
        "allowed_values": [],
    },
    {
        "setting_key": "crowd_density",
        "display_label": "Crowd Density",
        "value_type": "choice",
        "allowed_values": ["Low", "Medium", "High"],
    },
    {
        "setting_key": "draw_distance",
        "display_label": "Draw Distance",
        "value_type": "choice",
        "allowed_values": ["Low", "Medium", "High", "Ultra"],
    },
    {
        "setting_key": "fov",
        "display_label": "FOV",
        "value_type": "number",
        "allowed_values": [],
    },
    {
        "setting_key": "hdr",
        "display_label": "HDR",
        "value_type": "boolean",
        "allowed_values": [],
    },
)

SETTING_VALUE_TYPES: tuple[str, ...] = ("choice", "boolean", "number", "text")

PIPELINE_STAGE_CATEGORIES: tuple[str, ...] = ("reconstruction", "frame_gen", "latency", "other")

SCALING_MODE_OPTIONS: tuple[str, ...] = (
    "Native",
    "Quality",
    "Balanced",
    "Performance",
    "Ultra Performance",
    "Custom",
)

SCALING_MODE_DEFAULT_PCT: dict[str, float] = {
    "Native": 100.0,
    "DLAA / Native": 100.0,
    "DLAA": 100.0,
    "Ultra Quality": 77.0,
    "Quality": 67.0,
    "Balanced": 58.0,
    "Performance": 50.0,
    "Ultra Performance": 33.0,
}

_SCALING_MODE_BY_LOWER: dict[str, str] = {
    "native": "Native",
    "dlaa / native": "Native",
    "dlaa": "Native",
    "ultra quality": "Ultra Quality",
    "quality": "Quality",
    "balanced": "Balanced",
    "performance": "Performance",
    "ultra performance": "Ultra Performance",
    "custom": "Custom",
}

MODEL_PRESET_SUGGESTIONS_BY_TECH: dict[str, tuple[str, ...]] = {
    "DLSS-SR": ("Preset C", "Preset E", "Preset F", "Preset J", "Preset K", "Preset L", "Preset M"),
    "DLSS SUPER RESOLUTION": ("Preset C", "Preset E", "Preset F", "Preset J", "Preset K", "Preset L", "Preset M"),
    "DLSS-RR": ("Preset D", "Preset E", "Preset F"),
    "DLSS RAY RECONSTRUCTION": ("Preset D", "Preset E", "Preset F"),
    "DLSS-FG": ("Preset B", "Preset C"),
    "DLSS-MFG": ("Preset B", "Preset C"),
}

MODEL_VARIANT_SUGGESTIONS: tuple[str, ...] = ("CNN", "Transformer")
INSTRUCTION_SUGGESTIONS: tuple[str, ...] = ("INT8", "FP8")

# Backward-compat aliases
UPSCALING_QUALITY_PRESETS: tuple[str, ...] = SCALING_MODE_OPTIONS
UPSCALING_MODEL_PRESETS: tuple[str, ...] = MODEL_VARIANT_SUGGESTIONS

_DLSS_SR_PRESET_VARIANTS: dict[str, str] = {
    "C": "CNN",
    "E": "CNN",
    "F": "CNN",
    "J": "Transformer",
    "K": "Transformer",
    "L": "Transformer",
    "M": "Transformer",
}

_DLSS_RR_PRESET_VARIANTS: dict[str, str] = {
    "D": "Transformer",
    "E": "Transformer",
    "F": "Transformer",
}

_LEGACY_VARIANT_MAP: dict[str, str] = {
    "transformer": "Transformer",
    "trn": "Transformer",
    "trnv2": "Transformer",
    "trn v2": "Transformer",
    "transformer v2": "Transformer",
    "cnn": "CNN",
}

_INSTRUCTION_TOKENS_LOWER: frozenset[str] = frozenset({"int8", "fp8", "fp16", "bf16", "dp4a", "xmx"})


def is_reconstruction_tech(obj: dict[str, Any] | None) -> bool:
    """Return True if a technology or tech config belongs to the mutually-exclusive `reconstruction` stage."""
    if not obj:
        return False
    cat = str(obj.get("stage_category") or "").strip().lower()
    if cat in ("reconstruction", "upscaling", "denoiser"):
        return True
    return bool(obj.get("upscales_frames") or obj.get("denoises_frames"))


def is_scaling_mode_token(raw: str | None) -> bool:
    s = str(raw or "").strip().lower()
    return bool(s) and s in _SCALING_MODE_BY_LOWER


def default_render_scale_for_mode(scaling_mode: str | None) -> float | None:
    """Return standard default render scale percentage for a scaling mode (or None for Custom/unknown)."""
    s = str(scaling_mode or "").strip()
    if not s:
        return None
    if s in SCALING_MODE_DEFAULT_PCT:
        return SCALING_MODE_DEFAULT_PCT[s]
    canonical = _SCALING_MODE_BY_LOWER.get(s.lower())
    return SCALING_MODE_DEFAULT_PCT.get(canonical) if canonical else None


def format_model_preset(raw: str | None) -> str | None:
    """Normalize a model preset token (e.g. 'k' -> 'Preset K', 'Preset M' -> 'Preset M')."""
    s = str(raw or "").strip()
    if not s:
        return None
    if len(s) == 1 and s.isalpha():
        return f"Preset {s.upper()}"
    if s.lower().startswith("preset ") and len(s) == 8 and s[-1].isalpha():
        return f"Preset {s[-1].upper()}"
    return s


def _extract_preset_letter(model_preset: str | None) -> str:
    s = str(model_preset or "").strip()
    if not s:
        return ""
    if len(s) == 1 and s.isalpha():
        return s.upper()
    if s.lower().startswith("preset "):
        tail = s[7:].strip()
        if len(tail) == 1 and tail.isalpha():
            return tail.upper()
    return ""


def model_preset_suggestions_for_tech(tech_name: str | None) -> tuple[str, ...]:
    up = str(tech_name or "").strip().upper()
    return MODEL_PRESET_SUGGESTIONS_BY_TECH.get(up, ())


def suggest_model_variant_for_preset(tech_name: str | None, model_preset: str | None) -> str | None:
    """Smart non-blocking model variant auto-fill for DLSS-SR and DLSS-RR model presets."""
    letter = _extract_preset_letter(model_preset)
    if not letter:
        return None
    up = str(tech_name or "").strip().upper()
    if up == "DLSS SUPER RESOLUTION" or up == "DLSS-SR":
        return _DLSS_SR_PRESET_VARIANTS.get(letter)
    if up == "DLSS RAY RECONSTRUCTION" or up == "DLSS-RR":
        return _DLSS_RR_PRESET_VARIANTS.get(letter)
    return None


def is_instruction_token(raw: str | None) -> bool:
    s = str(raw or "").strip().lower()
    return bool(s) and s in _INSTRUCTION_TOKENS_LOWER


def normalize_legacy_model_variant(raw: str | None) -> str | None:
    """Normalize legacy architecture names ('TRN'/'TRNv2' -> 'Transformer') while preserving custom architectures."""
    s = str(raw or "").strip()
    if not s:
        return None
    return _LEGACY_VARIANT_MAP.get(s.lower(), s)


def format_render_scale_pct(val: Any) -> str | None:
    if val in (None, ""):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        s = str(val).strip().rstrip("%").strip()
        return f"{s}%" if s else None
    if f <= 0:
        return None
    return f"{int(round(f))}%" if abs(f - round(f)) < 1e-6 else f"{f:g}%"


def format_scaling_clause(scaling_mode: str | None, render_scale_pct: Any) -> str | None:
    """Format scaling mode + render scale % compactly (e.g. 'Quality (67%)', 'Native (100%)', '77%')."""
    mode = str(scaling_mode or "").strip()
    if mode.lower() == "dlaa / native":
        mode = "Native"
    pct = format_render_scale_pct(render_scale_pct)
    if mode and mode.lower() == "custom":
        return f"Custom ({pct})" if pct else "Custom"
    if mode and pct:
        return f"{mode} ({pct})"
    if mode:
        return mode
    return pct


def format_preset_variant_clause(
    model_preset: str | None,
    model_variant: str | None,
    instruction: str | None = None,
) -> str | None:
    """Format model preset + arch + optional instruction compactly (e.g. 'Preset M (Transformer)', 'INT8')."""
    pr = format_model_preset(model_preset)
    var = str(model_variant or "").strip() or None
    instr = str(instruction or "").strip() or None
    meta = " · ".join(p for p in (var, instr) if p)
    if pr and meta:
        return f"{pr} ({meta})"
    if pr:
        return pr
    return meta or None


def normalize_setting_key(raw: str) -> str:
    """Normalize a display label or key into clean snake_case."""
    cleaned = _KEY_SANITIZE_RX.sub("_", str(raw or "").strip().lower()).strip("_")
    return cleaned


def format_setting_label(key: str) -> str:
    """Convert a snake_case setting key into a human-friendly display label."""
    parts = [p for p in str(key or "").strip().replace("-", "_").split("_") if p]
    if not parts:
        return ""
    return " ".join(_ACRONYM_TOKENS.get(p.lower(), p.capitalize()) for p in parts)


def parse_json_dict(raw: Any) -> dict[str, Any]:
    """Parse a dict or JSON-object string safely into a shallow dict."""
    if not raw:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            return dict(parsed) if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            return {}
    return {}


def canonical_json_str(value: Any) -> str | None:
    """Serialize a dict/JSON string/value to a deterministic sorted-key JSON string, or None if empty."""
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            parsed = json.loads(s)
        except json.JSONDecodeError:
            return s
        if isinstance(parsed, dict) and not parsed:
            return None
        return json.dumps(parsed, sort_keys=True, ensure_ascii=False)
    if isinstance(value, dict):
        if not value:
            return None
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def parse_allowed_values(raw: Any) -> list[str]:
    """Parse an ordered list (or JSON array string) of allowed choice values, preserving exact order."""
    items: list[Any]
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            items = parsed if isinstance(parsed, list) else []
        except (ValueError, TypeError):
            return []
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return []

    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        txt = str(item).strip()
        if txt and txt not in seen:
            seen.add(txt)
            out.append(txt)
    return out


def canonical_overrides_json(overrides: Any) -> str:
    """Serialize sparse setting overrides to a deterministic canonical JSON string ('{}' when empty)."""
    raw = parse_json_dict(overrides)
    clean: dict[str, Any] = {}
    for k, v in raw.items():
        ks = str(k).strip()
        if not ks or v is None:
            continue
        if isinstance(v, str):
            vs = v.strip()
            if not vs:
                continue
            clean[ks] = vs
        else:
            clean[ks] = v
    if not clean:
        return "{}"
    return json.dumps(clean, sort_keys=True, separators=(",", ":"))


def coerce_setting_value(value: Any, value_type: str) -> Any:
    """Coerce a raw form/override value according to its setting definition value_type."""
    vt = str(value_type or "choice").strip().lower()
    if value is None:
        return None
    if vt == "boolean":
        if isinstance(value, bool):
            return value
        s = str(value).strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
        return bool(value)
    if vt == "number":
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float)):
            return int(value) if isinstance(value, float) and value.is_integer() else value
        s = str(value).strip()
        if not s:
            return None
        try:
            f = float(s)
            return int(f) if f.is_integer() else f
        except ValueError:
            return s
    s = str(value).strip()
    return s if s else None


def resolve_effective_settings(preset_settings: Any, overrides: Any) -> dict[str, Any]:
    """Single source of truth: compute effective case settings via `preset.settings | case.overrides`."""
    base = parse_json_dict(preset_settings)
    ov = parse_json_dict(overrides)
    eff = dict(base)
    for k, v in ov.items():
        ks = str(k).strip()
        if not ks or v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        eff[ks] = v
    return eff


def compute_sparse_overrides(preset_settings: Any, desired_overrides: Any) -> dict[str, Any]:
    """Keep only overrides that differ from the preset baseline (or are absent from preset)."""
    base = parse_json_dict(preset_settings)
    ov = parse_json_dict(desired_overrides)
    sparse: dict[str, Any] = {}
    for k, v in ov.items():
        ks = str(k).strip()
        if not ks or v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        if ks in base and _values_equal(base[ks], v):
            continue
        sparse[ks] = v
    return sparse


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return str(a).strip() == str(b).strip()


def format_setting_value(value: Any, *, value_type: str | None = None) -> str:
    """Format a setting value cleanly for UI chips, labels, and tooltips."""
    if isinstance(value, bool):
        return "On" if value else "Off"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (int, float)):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    if value is None:
        return "—"
    return str(value).strip()


def format_setting_token(
    setting_key: str,
    value: Any,
    *,
    setting_def: dict[str, Any] | None = None,
) -> str:
    """Format a single setting entry into a compact pill/caption token."""
    label = (
        str(setting_def.get("display_label") or "").strip()
        if setting_def
        else ""
    ) or format_setting_label(setting_key)
    if isinstance(value, bool):
        return f"{label} ON" if value else f"{label} OFF"
    return f"{label}: {format_setting_value(value)}"


def infer_setting_def_from_values(setting_key: str, values: Sequence[Any]) -> dict[str, Any]:
    """Infer a setting definition (value_type, allowed_values, display_label) from observed JSON values."""
    non_null = [v for v in values if v is not None and not (isinstance(v, str) and not v.strip())]
    label = format_setting_label(setting_key) or str(setting_key)

    if non_null and all(isinstance(v, bool) for v in non_null):
        return {
            "setting_key": str(setting_key),
            "display_label": label,
            "value_type": "boolean",
            "allowed_values": [],
        }
    if non_null and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return {
            "setting_key": str(setting_key),
            "display_label": label,
            "value_type": "number",
            "allowed_values": [],
        }

    # Choice (string or mixed values)
    seen: set[str] = set()
    str_vals: list[str] = []
    for v in non_null:
        s = format_setting_value(v)
        if s and s not in seen:
            seen.add(s)
            str_vals.append(s)

    # Gently order recognized standard quality tiers on initial auto-harvest (never overrides saved order later)
    if len(str_vals) > 1 and all(s.lower() in _STANDARD_TIER_ORDER for s in str_vals):
        str_vals.sort(key=lambda s: _STANDARD_TIER_ORDER[s.lower()])

    return {
        "setting_key": str(setting_key),
        "display_label": label,
        "value_type": "choice",
        "allowed_values": str_vals,
    }


def setting_value_sort_key(setting_def: dict[str, Any] | None, value: Any) -> tuple[int, Any]:
    """Return a deterministic sort key respecting `allowed_values_json` order (NEVER alphabetical for choices)."""
    if value is None:
        return (9, "")

    if setting_def is not None:
        vt = str(setting_def.get("value_type") or "choice").strip().lower()
        if vt == "choice":
            allowed = parse_allowed_values(
                setting_def.get("allowed_values")
                if "allowed_values" in setting_def
                else setting_def.get("allowed_values_json")
            )
            if allowed:
                val_s = str(value).strip()
                if val_s in allowed:
                    return (0, allowed.index(val_s))
                low_map = {a.lower(): idx for idx, a in enumerate(allowed)}
                if val_s.lower() in low_map:
                    return (0, low_map[val_s.lower()])
                return (1, val_s.lower())
        elif vt == "number":
            try:
                return (0, float(value))
            except (TypeError, ValueError):
                return (1, str(value).lower())
        elif vt == "boolean":
            return (0, 1 if bool(value) else 0)

    if isinstance(value, bool):
        return (0, 1 if value else 0)
    if isinstance(value, (int, float)):
        return (0, float(value))
    s = str(value).strip().lower()
    if s in _STANDARD_TIER_ORDER:
        return (0, _STANDARD_TIER_ORDER[s])
    return (1, s)


def diff_case_settings(
    cases: Sequence[dict[str, Any]],
    setting_defs: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare effective settings across a group of test cases.

    Resolves `effective = preset_settings | setting_overrides` for every case, separates
    constant (shared) keys from varying keys, and preserves `application_setting_def`
    `sort_order` and `allowed_values_json` ordering.
    """
    if not cases:
        return {
            "effective_by_case": {},
            "common_settings": {},
            "common_tokens": [],
            "varying_keys": [],
            "per_case_diff": {},
            "ordered_values_by_key": {},
            "defs_by_key": {},
        }

    # Build key -> setting_def lookup (preferring defs matching the cases' application_id(s))
    case_app_ids = {int(c["application_id"]) for c in cases if c.get("application_id") not in (None, "")}
    defs_by_key: dict[str, dict[str, Any]] = {}
    ordered_defs: list[dict[str, Any]] = []
    for sd in setting_defs or ():
        aid = sd.get("application_id")
        if case_app_ids and aid not in (None, "") and int(aid) not in case_app_ids:
            continue
        item = dict(sd)
        item["allowed_values"] = parse_allowed_values(
            sd.get("allowed_values") if "allowed_values" in sd else sd.get("allowed_values_json")
        )
        ordered_defs.append(item)
    ordered_defs.sort(key=lambda d: (int(d.get("sort_order") or 0), int(d.get("id") or 0)))
    for d in ordered_defs:
        k = str(d.get("setting_key") or "").strip()
        if k and k not in defs_by_key:
            defs_by_key[k] = d

    effective_by_case: dict[int, dict[str, Any]] = {}
    all_keys_seen: set[str] = set()
    for idx, tc in enumerate(cases):
        cid = int(tc["id"]) if tc.get("id") not in (None, "") else idx
        eff = tc.get("effective_settings")
        if not isinstance(eff, dict):
            eff = resolve_effective_settings(
                tc.get("app_settings_json"),
                tc.get("setting_overrides_json"),
            )
        effective_by_case[cid] = dict(eff)
        all_keys_seen.update(eff.keys())

    # Order keys: tracked setting_defs order first, then any extra keys alphabetically
    ordered_keys: list[str] = [str(d["setting_key"]) for d in ordered_defs if str(d["setting_key"]) in all_keys_seen]
    extra_keys = sorted(k for k in all_keys_seen if k not in set(ordered_keys))
    ordered_keys.extend(extra_keys)

    common_settings: dict[str, Any] = {}
    common_tokens: list[str] = []
    varying_keys: list[str] = []
    ordered_values_by_key: dict[str, list[Any]] = {}

    case_ids = [int(tc["id"]) if tc.get("id") not in (None, "") else idx for idx, tc in enumerate(cases)]

    for k in ordered_keys:
        vals_in_cases = [effective_by_case[cid].get(k, _MISSING) for cid in case_ids]
        first = vals_in_cases[0]
        all_same = first is not _MISSING and all(
            (v is not _MISSING and _values_equal(v, first)) for v in vals_in_cases[1:]
        )
        if all_same:
            common_settings[k] = first
            common_tokens.append(format_setting_token(k, first, setting_def=defs_by_key.get(k)))
        else:
            varying_keys.append(k)
            unique_vals: list[Any] = []
            for v in vals_in_cases:
                if v is _MISSING:
                    continue
                if not any(_values_equal(v, existing) for existing in unique_vals):
                    unique_vals.append(v)
            sd = defs_by_key.get(k)
            unique_vals.sort(key=lambda val: setting_value_sort_key(sd, val))
            ordered_values_by_key[k] = unique_vals

    per_case_diff: dict[int, list[dict[str, Any]]] = {}
    for cid in case_ids:
        eff = effective_by_case[cid]
        entries: list[dict[str, Any]] = []
        for k in varying_keys:
            if k not in eff:
                continue
            sd = defs_by_key.get(k)
            lbl = (str(sd.get("display_label") or "").strip() if sd else "") or format_setting_label(k)
            val = eff[k]
            entries.append(
                {
                    "key": k,
                    "label": lbl,
                    "value": val,
                    "formatted_value": format_setting_value(val),
                    "token": format_setting_token(k, val, setting_def=sd),
                }
            )
        per_case_diff[cid] = entries

    return {
        "effective_by_case": effective_by_case,
        "common_settings": common_settings,
        "common_tokens": common_tokens,
        "varying_keys": varying_keys,
        "per_case_diff": per_case_diff,
        "ordered_values_by_key": ordered_values_by_key,
        "defs_by_key": defs_by_key,
    }


def sort_cases_by_setting_order(
    cases: Sequence[dict[str, Any]],
    setting_defs: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Sort cases along any varying tracked setting(s) using `allowed_values_json` order (never alphabetical)."""
    if len(cases) <= 1:
        return list(cases)
    diff = diff_case_settings(cases, setting_defs)
    varying_keys: list[str] = diff["varying_keys"]
    if not varying_keys:
        return list(cases)
    defs_by_key = diff["defs_by_key"]
    eff_by_case = diff["effective_by_case"]

    def _key(tc: dict[str, Any]) -> tuple[Any, ...]:
        cid = int(tc["id"]) if tc.get("id") not in (None, "") else 0
        eff = eff_by_case.get(cid) or {}
        parts = [
            setting_value_sort_key(defs_by_key.get(k), eff.get(k))
            for k in varying_keys
        ]
        parts.append((0, cid))
        return tuple(parts)

    return sorted(cases, key=_key)


class _MissingSentinel:
    pass


_MISSING = _MissingSentinel()
