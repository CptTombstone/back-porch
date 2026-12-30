from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import json
import random
import sqlite3
from typing import Any, Callable, Literal

from analysis.case_matrix import EXCLUDED_FROM_PUBLISH_STATUSES
from analysis.invariants import (
    denoiser_stages_for_case,
    fg_factor_label,
    fg_stages_for_case,
    format_upscaling_stage_label,
    lat_stages_for_case,
    reconstruction_stages_for_case,
    stimulus_label,
)
from analysis.settings import (
    format_model_preset,
    format_render_scale_pct,
    format_setting_label,
    format_setting_value,
    is_scaling_mode_token,
    normalize_legacy_model_variant,
    resolve_effective_settings,
)
from capture.hw_snapshot import (
    COMPONENT_DOMAIN_ORDER,
    COMPONENT_DOMAIN_SHORT,
    format_component_profile_badge,
    resolve_effective_profiles,
)
from db import get_profiles_for_cases
from capture.process_identity import (
    CaptureProcessSnapshot,
    ProcessIdentity,
    format_start_time_local,
    is_scaler_wrapper_exe,
    resolve_capture_processes,
)


QueueGroupScope = Literal["within_block", "across_blocks"]
RestartWarnMode = Literal["off", "group_change", "every_case"]

QUEUE_GROUP_SCOPES: tuple[QueueGroupScope, ...] = ("within_block", "across_blocks")
RESTART_WARN_MODES: tuple[RestartWarnMode, ...] = ("off", "group_change", "every_case")

# Ordered canonical factor registry: (factor_key, display_label, category)
CANONICAL_QUEUE_FACTORS: tuple[tuple[str, str, str], ...] = (
    # Environment / Core
    ("scene", "Scene", "environment"),
    ("app_version", "App Version", "environment"),
    ("display", "Display", "environment"),
    ("sync_mode", "Sync Mode", "environment"),
    ("frame_cap", "Frame Cap", "environment"),
    ("driver_version", "GPU Driver", "environment"),
    ("input_method", "Input Method", "environment"),
    # Component Profiles & Resolved Clocks
    ("mb_profile", "Motherboard Profile", "hardware"),
    ("ram_profile", "RAM Profile", "hardware"),
    ("cpu_profile", "CPU Profile", "hardware"),
    ("gpu_profile", "GPU Profile", "hardware"),
    ("ram_mts", "RAM Speed", "hardware"),
    ("effective_ram_mts", "Effective RAM Speed", "hardware"),
    ("uclk_mode", "UCLK:MCLK", "hardware"),
    ("fclk_mhz", "FCLK", "hardware"),
    ("bclk_mhz", "BCLK", "hardware"),
    ("bclk_mode", "BCLK Mode", "hardware"),
    ("bios_version", "BIOS Version", "hardware"),
    # Pipeline / Tech Stack
    ("fg_preset", "FG Preset", "pipeline"),
    ("fg_model", "FG Model", "pipeline"),
    ("fg_mode", "FG Mode", "pipeline"),
    ("recon_preset", "Recon Preset", "pipeline"),
    ("recon_mode", "Recon Mode", "pipeline"),
    ("tech_stack", "Full Tech Stack", "pipeline"),
)

_CANONICAL_FACTOR_META: dict[str, tuple[str, str]] = {
    key: (label, cat) for key, label, cat in CANONICAL_QUEUE_FACTORS
}

_DISAMBIGUATION_PRIORITY: tuple[str, ...] = (
    "ram_profile",
    "cpu_profile",
    "gpu_profile",
    "mb_profile",
    "effective_ram_mts",
    "ram_mts",
    "uclk_mode",
    "fclk_mhz",
    "bclk_mhz",
    "bclk_mode",
    "bios_version",
    "fg_preset",
    "fg_model",
    "recon_preset",
    "recon_mode",
    "fg_mode",
    "scene",
    "app_version",
    "driver_version",
    "sync_mode",
    "frame_cap",
    "display",
    "input_method",
)

_VSYNC_LABELS: dict[str, str] = {
    "OFF": "V-Sync OFF",
    "DOUBLE_BUFFER": "V-Sync Double",
    "TRIPLE_BUFFER": "V-Sync Triple",
    "MAILBOX": "V-Sync Mailbox",
}

_PROVIDER_LABELS: dict[str, str] = {
    "APP": "In-Game",
    "DRIVER": "Driver",
    "RTSS": "RTSS",
    "SPECIALK": "SpecialK",
}


@dataclass(frozen=True)
class QueueFactorOption:
    key: str
    label: str
    category: str  # 'environment' | 'pipeline' | 'setting'
    distinct_values: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "category": self.category,
            "distinct_values": list(self.distinct_values),
        }


@dataclass(frozen=True)
class SplitPlotStep:
    block_index: int
    position: int
    test_case_id: int
    group_tuple: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class StepTransition:
    is_group_boundary: bool
    changes: tuple[tuple[str, str, str], ...]  # (factor_label, prev_val, next_val)
    label: str  # e.g. "FG Preset: Preset B -> Preset C"

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_group_boundary": self.is_group_boundary,
            "changes": [
                {"factor": f_lbl, "from": prev_v, "to": next_v}
                for f_lbl, prev_v, next_v in self.changes
            ],
            "label": self.label,
        }


@dataclass(frozen=True)
class SessionConflict:
    kind: str  # 'same_case' | 'cross_case'
    project_id: int
    test_case_id: int
    process: ProcessIdentity
    scaler: ProcessIdentity | None
    colliding_runs: tuple[dict[str, Any], ...]
    colliding_case_names: tuple[str, ...]
    summary: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "project_id": self.project_id,
            "test_case_id": self.test_case_id,
            "process": self.process.to_dict(),
            "scaler": self.scaler.to_dict() if self.scaler else None,
            "colliding_runs": [dict(r) for r in self.colliding_runs],
            "colliding_case_names": list(self.colliding_case_names),
            "summary": self.summary,
            "detail": self.detail,
        }


# ---------------------------------------------------------------------------
# Normalization Helpers
# ---------------------------------------------------------------------------


def normalize_group_scope(raw: Any) -> QueueGroupScope:
    val = str(raw or "").strip().lower()
    if val == "across_blocks":
        return "across_blocks"
    return "within_block"


def normalize_restart_warn_mode(
    raw: Any,
    *,
    fallback_require_restart: bool = True,
) -> RestartWarnMode:
    val = str(raw or "").strip().lower()
    if val in ("off", "group_change", "every_case"):
        return val  # type: ignore[return-value]
    return "every_case" if fallback_require_restart else "off"


def normalize_group_by_factors(raw: Any) -> list[str]:
    """Parse & deduplicate an ordered list of canonical queue grouping factor keys."""
    if raw is None:
        return []
    items: Any = raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
            items = parsed if isinstance(parsed, list) else [stripped]
        except Exception:
            items = [p.strip() for p in stripped.split(",") if p.strip()]
    elif not isinstance(raw, (list, tuple)):
        return []

    seen: set[str] = set()
    out: list[str] = []
    for entry in items:
        key = str(entry or "").strip()
        if not key or key in seen:
            continue
        if (
            key in _CANONICAL_FACTOR_META
            or (key.startswith("setting:") and len(key) > len("setting:"))
            or (key.startswith("profile:") and key.count(":") >= 2)
        ):
            seen.add(key)
            out.append(key)
    return out


def factor_display_label(
    factor_key: str,
    *,
    setting_labels: dict[str, str] | None = None,
) -> str:
    key = str(factor_key or "").strip()
    if key in _CANONICAL_FACTOR_META:
        return _CANONICAL_FACTOR_META[key][0]
    if key.startswith("setting:"):
        skey = key[len("setting:") :]
        if setting_labels and skey in setting_labels and setting_labels[skey].strip():
            return setting_labels[skey].strip()
        return format_setting_label(skey)
    if key.startswith("profile:"):
        parts = key.split(":", 2)
        if len(parts) == 3 and parts[1] and parts[2]:
            d_short = COMPONENT_DOMAIN_SHORT.get(parts[1].lower(), parts[1].upper())
            return f"{d_short} {format_setting_label(parts[2])}"
    return key


# ---------------------------------------------------------------------------
# Factor Auto-Discovery & Extraction (Pure Logic)
# ---------------------------------------------------------------------------


def _case_component_profiles(case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cp = case.get("component_profiles")
    return cp if isinstance(cp, dict) else {}


def _case_resolved_profiles(case: dict[str, Any]) -> dict[str, Any]:
    pre = case.get("resolved_profiles")
    if isinstance(pre, dict) and "nominal" in pre and "effective" in pre:
        return pre
    return resolve_effective_profiles(_case_component_profiles(case))


def _case_profile_extras(case: dict[str, Any]) -> dict[tuple[str, str], Any]:
    out: dict[tuple[str, str], Any] = {}
    for dom in COMPONENT_DOMAIN_ORDER:
        prof = _case_component_profiles(case).get(dom)
        if not isinstance(prof, dict):
            continue
        raw = prof.get("extra_json")
        parsed: dict[str, Any] = {}
        if isinstance(raw, dict):
            parsed = raw
        elif isinstance(raw, str) and raw.strip():
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:
                parsed = {}
        for k, v in parsed.items():
            if str(k).strip() and v not in (None, ""):
                out[(dom, str(k).strip())] = v
    return out


def _fmt_mhz_val(raw: Any) -> str:
    if raw in (None, "") or isinstance(raw, bool):
        return "None"
    try:
        fv = float(raw)
    except (TypeError, ValueError):
        return "None"
    if fv <= 0:
        return "None"
    num = str(int(round(fv))) if abs(fv - round(fv)) < 1e-6 else f"{fv:g}"
    return f"{num} MHz"


def _case_effective_settings(case: dict[str, Any]) -> dict[str, Any]:
    pre = case.get("effective_settings")
    if isinstance(pre, dict):
        return pre
    preset_src = case.get("preset_settings")
    if preset_src is None:
        preset_src = case.get("preset_settings_json")
    ov_src = case.get("setting_overrides")
    if ov_src is None:
        ov_src = case.get("setting_overrides_json")
    return resolve_effective_settings(preset_src, ov_src)


def _format_stage_full_token(stage: dict[str, Any]) -> str:
    t_name = str(stage.get("technology_name") or stage.get("name") or "").strip()
    if not t_name:
        return ""
    bits: list[str] = [t_name]
    if stage.get("generates_frames"):
        fac = fg_factor_label(stage.get("mode"), stage.get("multiplier"), stage.get("target_fps"))
        if fac:
            bits.append(fac)
    else:
        sc = str(stage.get("scaling_mode") or "").strip()
        if not sc:
            qp = str(stage.get("quality_preset") or "").strip()
            if qp and is_scaling_mode_token(qp):
                sc = qp
        if sc:
            bits.append(sc)
        else:
            pct = format_render_scale_pct(stage.get("render_scale_pct"))
            if pct:
                bits.append(pct)
    qual: list[str] = []
    preset = format_model_preset(stage.get("model_preset"))
    if preset:
        qual.append(preset)
    variant = normalize_legacy_model_variant(stage.get("model_variant"))
    if variant:
        qual.append(variant)
    ver = str(stage.get("model_version") or stage.get("app_version") or "").strip()
    if ver:
        qual.append(ver)
    head = " ".join(bits)
    return f"{head} ({' '.join(qual)})" if qual else head


def extract_case_factor_value(case: dict[str, Any], factor_key: str) -> str:
    """Deterministically extract a case's display value for `factor_key` (missing/absent -> 'None')."""
    key = str(factor_key or "").strip()
    if not key or not isinstance(case, dict):
        return "None"

    if key == "scene":
        val = str(case.get("scene_name") or "").strip()
        return val or "None"

    if key == "app_version":
        val = str(
            case.get("app_version_label")
            or case.get("application_version_label")
            or case.get("app_version")
            or ""
        ).strip()
        return val or "None"

    if key == "display":
        val = str(case.get("display_model") or case.get("display_name") or "").strip()
        return val or "None"

    if key == "sync_mode":
        vrr_raw = case.get("tested_vrr_condition")
        vs_raw = str(case.get("tested_v_sync_condition") or "").strip().upper()
        if vrr_raw is None and not vs_raw:
            return "None"
        parts: list[str] = []
        if vrr_raw is not None:
            parts.append("VRR ON" if bool(int(vrr_raw)) else "VRR OFF")
        if vs_raw:
            vs_lbl = _VSYNC_LABELS.get(vs_raw, f"V-Sync {vs_raw}")
            prov = str(case.get("tested_v_sync_provider") or "").strip().upper()
            if vs_raw != "OFF" and prov:
                vs_lbl = f"{vs_lbl} ({_PROVIDER_LABELS.get(prov, prov)})"
            parts.append(vs_lbl)
        return " + ".join(parts) if parts else "None"

    if key == "frame_cap":
        cap = case.get("tested_framerate_cap")
        if cap is None or cap == "":
            return "None"
        try:
            cap_i = int(cap)
        except (TypeError, ValueError):
            return "None"
        prov = str(case.get("tested_framerate_cap_provider") or "").strip().upper()
        if prov:
            return f"{cap_i} FPS ({_PROVIDER_LABELS.get(prov, prov)})"
        return f"{cap_i} FPS"

    if key == "driver_version":
        val = str(case.get("gpu_driver_version") or "").strip()
        return val or "None"

    if key == "input_method":
        val = stimulus_label(case.get("input_stimulus"), case.get("input_action")).strip()
        return val or "None"

    _dom_key_map = {
        "mb_profile": "motherboard",
        "ram_profile": "ram",
        "cpu_profile": "cpu",
        "gpu_profile": "gpu",
    }
    if key in _dom_key_map:
        dom = _dom_key_map[key]
        prof = _case_component_profiles(case).get(dom)
        if not isinstance(prof, dict):
            return "None"
        badge = format_component_profile_badge(prof, domain=dom).strip()
        return badge or "None"

    if key == "ram_mts":
        rm = (_case_resolved_profiles(case).get("nominal") or {}).get("ram_mts")
        if rm in (None, "") or isinstance(rm, bool):
            return "None"
        try:
            ri = int(round(float(rm)))
            return f"{ri} MT/s" if ri > 0 else "None"
        except (TypeError, ValueError):
            return "None"

    if key == "effective_ram_mts":
        rm = (_case_resolved_profiles(case).get("effective") or {}).get("ram_mts")
        if rm in (None, "") or isinstance(rm, bool):
            return "None"
        try:
            ri = int(round(float(rm)))
            return f"{ri} MT/s" if ri > 0 else "None"
        except (TypeError, ValueError):
            return "None"

    if key == "uclk_mode":
        val = str((_case_resolved_profiles(case).get("nominal") or {}).get("uclk_mclk_ratio") or "").strip()
        return val or "None"

    if key == "fclk_mhz":
        return _fmt_mhz_val((_case_resolved_profiles(case).get("effective") or {}).get("fclk_mhz"))

    if key == "bclk_mhz":
        return _fmt_mhz_val((_case_resolved_profiles(case).get("nominal") or {}).get("bclk_mhz"))

    if key == "bclk_mode":
        bm = str((_case_resolved_profiles(case).get("nominal") or {}).get("bclk_mode") or "").strip().lower()
        if bm == "async_eclk":
            return "Async eCLK"
        if bm == "sync":
            return "Sync BCLK"
        return "None"

    if key == "bios_version":
        val = str((_case_resolved_profiles(case).get("nominal") or {}).get("bios_version") or "").strip()
        return val or "None"

    if key.startswith("profile:"):
        parts = key.split(":", 2)
        if len(parts) != 3:
            return "None"
        dom, pkey = parts[1].strip().lower(), parts[2].strip()
        ex = _case_profile_extras(case)
        if (dom, pkey) not in ex:
            return "None"
        val_txt = format_setting_value(ex[(dom, pkey)]).strip()
        return val_txt or "None"

    if key == "fg_preset":
        vals: list[str] = []
        for s in fg_stages_for_case(case):
            p = format_model_preset(s.get("model_preset"))
            if p and p not in vals:
                vals.append(p)
        return " + ".join(vals) if vals else "None"

    if key == "fg_model":
        vals = []
        for s in fg_stages_for_case(case):
            bits: list[str] = []
            ver = str(s.get("model_version") or s.get("app_version") or "").strip()
            var = normalize_legacy_model_variant(s.get("model_variant"))
            if ver:
                bits.append(ver)
            if var:
                bits.append(var)
            tok = " ".join(bits)
            if tok and tok not in vals:
                vals.append(tok)
        return " + ".join(vals) if vals else "None"

    if key == "fg_mode":
        vals = []
        for s in fg_stages_for_case(case):
            t_name = str(s.get("technology_name") or s.get("name") or "").strip()
            fac = fg_factor_label(s.get("mode"), s.get("multiplier"), s.get("target_fps"))
            tok = f"{t_name} {fac}".strip() if fac else t_name
            if tok and tok not in vals:
                vals.append(tok)
        return " + ".join(vals) if vals else "None"

    if key == "recon_preset":
        vals = []
        for s in reconstruction_stages_for_case(case):
            p = format_model_preset(s.get("model_preset"))
            if not p:
                qp = str(s.get("quality_preset") or "").strip()
                if qp and not is_scaling_mode_token(qp):
                    p = qp
            if p and p not in vals:
                vals.append(p)
        return " + ".join(vals) if vals else "None"

    if key == "recon_mode":
        vals = []
        for s in reconstruction_stages_for_case(case):
            t_name = str(s.get("technology_name") or s.get("name") or "").strip()
            sc = str(s.get("scaling_mode") or "").strip()
            if not sc:
                qp = str(s.get("quality_preset") or "").strip()
                if qp and is_scaling_mode_token(qp):
                    sc = qp
            if not sc:
                sc = format_render_scale_pct(s.get("render_scale_pct")) or ""
            tok = f"{t_name} {sc}".strip() if sc else t_name
            if tok and tok not in vals:
                vals.append(tok)
        return " + ".join(vals) if vals else "None"

    if key == "tech_stack":
        stages = case.get("tech_stack") or case.get("stages") or []
        if not stages:
            return "None"
        toks = [_format_stage_full_token(s) for s in stages if isinstance(s, dict)]
        toks = [t for t in toks if t]
        return " + ".join(toks) if toks else "None"

    if key.startswith("setting:"):
        skey = key[len("setting:") :]
        eff = _case_effective_settings(case)
        if skey not in eff or eff[skey] is None or eff[skey] == "":
            return "None"
        val_txt = format_setting_value(eff[skey]).strip()
        return val_txt or "None"

    return "None"


def _sort_distinct_factor_values(values: set[str]) -> tuple[str, ...]:
    return tuple(sorted(values, key=lambda v: (0 if v == "None" else 1, v.lower())))


def discover_varying_queue_factors(
    cases: Sequence[dict[str, Any]],
    *,
    setting_labels: dict[str, str] | None = None,
    setting_order: Sequence[str] | None = None,
) -> list[QueueFactorOption]:
    """Return ONLY queue factors that have > 1 distinct value across `cases`."""
    if len(cases) < 2:
        return []

    found: list[QueueFactorOption] = []
    for key, label, category in CANONICAL_QUEUE_FACTORS:
        vals = {extract_case_factor_value(c, key) for c in cases}
        if len(vals) > 1:
            found.append(
                QueueFactorOption(
                    key=key,
                    label=label,
                    category=category,
                    distinct_values=_sort_distinct_factor_values(vals),
                )
            )

    all_setting_keys: set[str] = set()
    for c in cases:
        all_setting_keys.update(_case_effective_settings(c).keys())

    order_idx = {k: i for i, k in enumerate(setting_order or ())}
    ordered_skeys = sorted(
        all_setting_keys,
        key=lambda k: (order_idx.get(k, 10_000), factor_display_label(f"setting:{k}", setting_labels=setting_labels).lower()),
    )
    for skey in ordered_skeys:
        fkey = f"setting:{skey}"
        vals = {extract_case_factor_value(c, fkey) for c in cases}
        if len(vals) > 1:
            found.append(
                QueueFactorOption(
                    key=fkey,
                    label=factor_display_label(fkey, setting_labels=setting_labels),
                    category="setting",
                    distinct_values=_sort_distinct_factor_values(vals),
                )
            )

    all_prof_extras: set[tuple[str, str]] = set()
    for c in cases:
        all_prof_extras.update(_case_profile_extras(c).keys())
    for dom, pkey in sorted(all_prof_extras, key=lambda pair: (COMPONENT_DOMAIN_ORDER.index(pair[0]) if pair[0] in COMPONENT_DOMAIN_ORDER else 9, pair[1].lower())):
        fkey = f"profile:{dom}:{pkey}"
        vals = {extract_case_factor_value(c, fkey) for c in cases}
        if len(vals) > 1:
            found.append(
                QueueFactorOption(
                    key=fkey,
                    label=factor_display_label(fkey),
                    category="hardware",
                    distinct_values=_sort_distinct_factor_values(vals),
                )
            )
    return found


def compute_step_transition(
    prev_case: dict[str, Any] | None,
    next_case: dict[str, Any] | None,
    group_by_factors: Sequence[str],
    *,
    setting_labels: dict[str, str] | None = None,
) -> StepTransition:
    """Compare `prev_case` and `next_case` across `group_by_factors` and describe any setup delta."""
    factors = normalize_group_by_factors(list(group_by_factors))
    if prev_case is None or next_case is None or not factors:
        return StepTransition(is_group_boundary=False, changes=(), label="")

    changes: list[tuple[str, str, str]] = []
    for fk in factors:
        prev_v = extract_case_factor_value(prev_case, fk)
        next_v = extract_case_factor_value(next_case, fk)
        if prev_v != next_v:
            changes.append((factor_display_label(fk, setting_labels=setting_labels), prev_v, next_v))

    if not changes:
        return StepTransition(is_group_boundary=False, changes=(), label="")

    label = " · ".join(f"{lbl}: {p} -> {n}" for lbl, p, n in changes)
    return StepTransition(is_group_boundary=True, changes=tuple(changes), label=label)


def _base_tech_label_for_case(case: dict[str, Any]) -> str:
    pre = str(case.get("tech_label") or "").strip()
    if pre and pre.lower() not in ("baseline", "pure baseline", "no pipeline tech"):
        return pre
    parts: list[str] = []
    for s in reconstruction_stages_for_case(case):
        lbl = format_upscaling_stage_label(s)
        if lbl:
            parts.append(lbl)
    for s in denoiser_stages_for_case(case):
        lbl = format_upscaling_stage_label(s)
        if lbl and lbl not in parts:
            parts.append(lbl)
    for s in fg_stages_for_case(case):
        t_name = str(s.get("technology_name") or s.get("name") or "").strip()
        fac = fg_factor_label(s.get("mode"), s.get("multiplier"), s.get("target_fps"))
        fg_lbl = f"{t_name} {fac}".strip() if fac else t_name
        if fg_lbl:
            parts.append(fg_lbl)
    for s in lat_stages_for_case(case):
        lat_lbl = str(s.get("technology_name") or s.get("name") or "").strip()
        if lat_lbl:
            parts.append(lat_lbl)
    return " + ".join(parts)


def _format_disambiguation_token(
    factor_key: str,
    value: str,
    *,
    setting_labels: dict[str, str] | None = None,
) -> str:
    lbl = factor_display_label(factor_key, setting_labels=setting_labels)
    if value == "None":
        return f"No {lbl}"
    if factor_key in (
        "fg_preset",
        "recon_preset",
        "scene",
        "fg_model",
        "recon_mode",
        "fg_mode",
        "sync_mode",
        "frame_cap",
        "mb_profile",
        "ram_profile",
        "cpu_profile",
        "gpu_profile",
        "ram_mts",
        "effective_ram_mts",
        "bclk_mode",
    ):
        return value
    if factor_key == "uclk_mode":
        return f"UCLK {value}"
    if factor_key == "fclk_mhz":
        return f"FCLK {value}"
    if factor_key == "bclk_mhz":
        return f"BCLK {value}"
    if factor_key == "bios_version":
        return f"BIOS {value}"
    if factor_key == "driver_version":
        return f"Driver {value}"
    if factor_key == "app_version":
        return f"v{value}" if not value.lower().startswith("v") else value
    return f"{lbl}: {value}"


def format_queue_step_label(
    case: dict[str, Any],
    cases_in_queue: Sequence[dict[str, Any]],
    *,
    group_by_factors: Sequence[str] = (),
    setting_labels: dict[str, str] | None = None,
    include_case_id: bool = True,
    include_app_if_multi: bool = False,
) -> str:
    """Format an unambiguous queue step label, automatically adding distinguishing tokens on collisions."""
    cid = int(case.get("id") if case.get("id") is not None else case.get("test_case_id", 0))
    all_cases = list(cases_in_queue) or [case]

    distinct_apps = {
        str(c.get("app_title") or "").strip()
        for c in all_cases
        if str(c.get("app_title") or "").strip()
    }
    multi_app = include_app_if_multi and len(distinct_apps) > 1
    distinct_scenes = {
        str(c.get("scene_name") or "").strip()
        for c in all_cases
        if str(c.get("scene_name") or "").strip()
    }
    multi_scene = len(distinct_scenes) >= 2

    def _base_key(c: dict[str, Any]) -> str:
        tech_txt = _base_tech_label_for_case(c)
        cap = c.get("tested_framerate_cap")
        cap_bit = f"{int(cap)}cap" if cap else ""
        sc_name = str(c.get("scene_name") or "").strip()
        sc_bit = sc_name if (sc_name and (multi_scene or include_app_if_multi)) else ""
        app_bit = str(c.get("app_title") or "").strip() if multi_app else ""
        return " · ".join(p for p in (app_bit, sc_bit, tech_txt, cap_bit) if p)

    my_base = _base_key(case)
    peers = [c for c in all_cases if _base_key(c) == my_base]
    # Deduplicate peers by case id
    peer_by_id: dict[int, dict[str, Any]] = {}
    for p in peers:
        pid_c = int(p.get("id") if p.get("id") is not None else p.get("test_case_id", 0))
        peer_by_id[pid_c] = p
    unique_peers = list(peer_by_id.values())

    extra_tokens: list[str] = []
    if len(unique_peers) > 1:
        # Build candidate factor priority: grouped factors first, then canonical disambiguators, then varying settings
        cand_keys: list[str] = []
        for fk in normalize_group_by_factors(list(group_by_factors)):
            if fk != "tech_stack" and fk not in cand_keys:
                cand_keys.append(fk)
        for fk in _DISAMBIGUATION_PRIORITY:
            if fk not in cand_keys:
                cand_keys.append(fk)
        peer_skeys: set[str] = set()
        peer_pkeys: set[tuple[str, str]] = set()
        for p in unique_peers:
            peer_skeys.update(_case_effective_settings(p).keys())
            peer_pkeys.update(_case_profile_extras(p).keys())
        for sk in sorted(peer_skeys):
            fkey = f"setting:{sk}"
            if fkey not in cand_keys:
                cand_keys.append(fkey)
        for dom, pk in sorted(peer_pkeys):
            fkey = f"profile:{dom}:{pk}"
            if fkey not in cand_keys:
                cand_keys.append(fkey)

        remaining_peers = [
            p
            for p in unique_peers
            if int(p.get("id") if p.get("id") is not None else p.get("test_case_id", 0)) != cid
        ]
        for fk in cand_keys:
            if not remaining_peers:
                break
            my_val = extract_case_factor_value(case, fk)
            peer_vals = {extract_case_factor_value(p, fk) for p in unique_peers}
            if len(peer_vals) <= 1:
                continue
            # Avoid duplicating a scene or frame_cap already shown in the base label
            if fk == "scene" and my_val != "None" and my_val in my_base:
                continue
            if fk == "frame_cap" and case.get("tested_framerate_cap") and f"{int(case['tested_framerate_cap'])}cap" in my_base:
                continue
            tok = _format_disambiguation_token(fk, my_val, setting_labels=setting_labels)
            if tok and tok not in extra_tokens and tok not in my_base:
                extra_tokens.append(tok)
            remaining_peers = [p for p in remaining_peers if extract_case_factor_value(p, fk) == my_val]
    else:
        # Even without a collision, surface non-"None" grouped preset tokens if grouped by preset
        for fk in normalize_group_by_factors(list(group_by_factors)):
            if fk in ("fg_preset", "recon_preset"):
                val = extract_case_factor_value(case, fk)
                if val != "None" and val not in my_base and val not in extra_tokens:
                    extra_tokens.append(val)

    body_parts = [p for p in (my_base, *extra_tokens) if p]
    if not body_parts:
        for fb_key in ("component_profiles_summary", "scene_name", "app_preset_name", "app_title"):
            fb_val = str(case.get(fb_key) or "").strip()
            if fb_val:
                body_parts.append(fb_val)
                break
    body = " · ".join(body_parts)
    if include_case_id and cid:
        return f"#{cid} {body}" if body else f"#{cid}"
    return body or (f"#{cid}" if cid else "")


# ---------------------------------------------------------------------------
# Hierarchical Split-Plot Order Generator (Pure Logic)
# ---------------------------------------------------------------------------


def _case_id_of(case: dict[str, Any]) -> int:
    val = case.get("id") if case.get("id") is not None else case.get("test_case_id")
    return int(val)


def _case_group_values(case: dict[str, Any], factors: Sequence[str]) -> tuple[str, ...]:
    return tuple(extract_case_factor_value(case, fk) for fk in factors)


def _case_group_tuple(case: dict[str, Any], factors: Sequence[str]) -> tuple[tuple[str, str], ...]:
    return tuple((fk, extract_case_factor_value(case, fk)) for fk in factors)


def _order_partition_recursive(
    items: list[dict[str, Any]],
    factors: Sequence[str],
    rand: random.Random,
    *,
    avoid_first_group: tuple[str, ...] | None = None,
    avoid_first_case_id: int | None = None,
    pin_first_group: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    if len(items) <= 1:
        return list(items)

    if not factors:
        shuffled = list(items)
        rand.shuffle(shuffled)
        if avoid_first_case_id is not None and _case_id_of(shuffled[0]) == int(avoid_first_case_id):
            alt = [i for i in range(1, len(shuffled)) if _case_id_of(shuffled[i]) != int(avoid_first_case_id)]
            if alt:
                swap_i = rand.choice(alt)
                shuffled[0], shuffled[swap_i] = shuffled[swap_i], shuffled[0]
        return shuffled

    outer = factors[0]
    inner = factors[1:]
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in items:
        buckets[extract_case_factor_value(c, outer)].append(c)

    if len(buckets) <= 1:
        next_avoid = avoid_first_group[1:] if (avoid_first_group and len(avoid_first_group) > 1) else None
        next_pin = pin_first_group[1:] if (pin_first_group and len(pin_first_group) > 1) else None
        return _order_partition_recursive(
            items,
            inner,
            rand,
            avoid_first_group=next_avoid,
            avoid_first_case_id=avoid_first_case_id,
            pin_first_group=next_pin,
        )

    keys = list(buckets.keys())
    pinned_key = pin_first_group[0] if (pin_first_group and pin_first_group[0] in buckets) else None
    if pinned_key is not None:
        rest = [k for k in keys if k != pinned_key]
        rand.shuffle(rest)
        keys = [pinned_key, *rest]
    else:
        rand.shuffle(keys)
        if avoid_first_group and keys[0] == avoid_first_group[0] and len(keys) >= 2:
            swap_i = rand.randint(1, len(keys) - 1)
            keys[0], keys[swap_i] = keys[swap_i], keys[0]

    ordered: list[dict[str, Any]] = []
    for idx, k in enumerate(keys):
        sub_avoid_grp = (
            avoid_first_group[1:]
            if (idx == 0 and avoid_first_group and k == avoid_first_group[0] and len(avoid_first_group) > 1)
            else None
        )
        sub_avoid_cid = avoid_first_case_id if idx == 0 else None
        sub_pin = (
            pin_first_group[1:]
            if (idx == 0 and pinned_key is not None and pin_first_group and len(pin_first_group) > 1)
            else None
        )
        ordered.extend(
            _order_partition_recursive(
                buckets[k],
                inner,
                rand,
                avoid_first_group=sub_avoid_grp,
                avoid_first_case_id=sub_avoid_cid,
                pin_first_group=sub_pin,
            )
        )
    return ordered


def _collect_leaf_groups_recursive(
    items: list[dict[str, Any]],
    factors: Sequence[str],
    rand: random.Random,
    *,
    pin_first_group: tuple[str, ...] | None = None,
) -> list[list[dict[str, Any]]]:
    if not items:
        return []
    if not factors:
        return [list(items)]

    outer = factors[0]
    inner = factors[1:]
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in items:
        buckets[extract_case_factor_value(c, outer)].append(c)

    keys = list(buckets.keys())
    pinned_key = pin_first_group[0] if (pin_first_group and pin_first_group[0] in buckets) else None
    if pinned_key is not None:
        rest = [k for k in keys if k != pinned_key]
        rand.shuffle(rest)
        keys = [pinned_key, *rest]
    else:
        rand.shuffle(keys)

    leaves: list[list[dict[str, Any]]] = []
    for idx, k in enumerate(keys):
        sub_pin = (
            pin_first_group[1:]
            if (idx == 0 and pinned_key is not None and pin_first_group and len(pin_first_group) > 1)
            else None
        )
        leaves.extend(_collect_leaf_groups_recursive(buckets[k], inner, rand, pin_first_group=sub_pin))
    return leaves


def generate_split_plot_order(
    cases: Sequence[dict[str, Any]],
    *,
    blocks: int | dict[int, int] = 1,
    group_by_factors: Sequence[str] = (),
    group_scope: QueueGroupScope = "within_block",
    block_by_scene: bool | None = None,
    rng: random.Random | int | None = None,
    prev_last_case: dict[str, Any] | None = None,
    pinned_first_group: tuple[str, ...] | None = None,
) -> list[SplitPlotStep]:
    """
    Generate a split-plot randomized execution order over `cases`.

    - `within_block` (default): For each block independently, recursively groups cases by
      `group_by_factors` (outer -> inner), randomizing whole-plot group order at each level and
      sub-plot case order inside each leaf group.
    - `across_blocks`: Partitions across all blocks once, randomizes whole-plot hierarchy once,
      and finishes all planned block replicates of each whole-plot group contiguously while
      randomizing sub-plot case order within each block replicate.
    - Backward compatibility: `group_by_factors=[]` with `block_by_scene=True` maps to `["scene"]`.
    """
    case_list = list(cases)
    if not case_list:
        return []

    eff_factors = normalize_group_by_factors(list(group_by_factors))
    if not eff_factors and block_by_scene is True:
        eff_factors = ["scene"]
    scope = normalize_group_scope(group_scope)

    if isinstance(rng, random.Random):
        rand = rng
    elif isinstance(rng, int):
        rand = random.Random(rng)
    else:
        rand = random.Random()

    if isinstance(blocks, dict):
        replicates = {_case_id_of(c): max(0, int(blocks.get(_case_id_of(c), 0))) for c in case_list}
    else:
        n_blocks = max(0, int(blocks))
        replicates = {_case_id_of(c): n_blocks for c in case_list}

    max_blocks = max(replicates.values(), default=0)
    if max_blocks <= 0:
        return []

    steps: list[SplitPlotStep] = []

    if scope == "across_blocks" and eff_factors:
        active_cases = [c for c in case_list if replicates.get(_case_id_of(c), 0) > 0]
        leaf_groups = _collect_leaf_groups_recursive(
            active_cases,
            eff_factors,
            rand,
            pin_first_group=pinned_first_group,
        )
        pos = 0
        prev_cid: int | None = _case_id_of(prev_last_case) if prev_last_case is not None else None
        for grp in leaf_groups:
            grp_max_b = max(replicates.get(_case_id_of(c), 0) for c in grp)
            for b_idx in range(1, grp_max_b + 1):
                sub = [c for c in grp if replicates.get(_case_id_of(c), 0) >= b_idx]
                ordered_sub = _order_partition_recursive(
                    sub,
                    (),
                    rand,
                    avoid_first_case_id=prev_cid,
                )
                for c in ordered_sub:
                    cid = _case_id_of(c)
                    steps.append(
                        SplitPlotStep(
                            block_index=b_idx,
                            position=pos,
                            test_case_id=cid,
                            group_tuple=_case_group_tuple(c, eff_factors),
                        )
                    )
                    pos += 1
                    prev_cid = cid
        return steps

    # Default: within_block (also used when across_blocks has 0 grouping factors -> standard RCBD)
    prev_grp = _case_group_values(prev_last_case, eff_factors) if (prev_last_case and eff_factors) else None
    prev_cid = _case_id_of(prev_last_case) if prev_last_case is not None else None
    for b_idx in range(1, max_blocks + 1):
        b_cases = [c for c in case_list if replicates.get(_case_id_of(c), 0) >= b_idx]
        if not b_cases:
            continue
        ordered = _order_partition_recursive(
            b_cases,
            eff_factors,
            rand,
            avoid_first_group=prev_grp,
            avoid_first_case_id=prev_cid,
            pin_first_group=pinned_first_group if b_idx == 1 else None,
        )
        for pos, c in enumerate(ordered):
            cid = _case_id_of(c)
            steps.append(
                SplitPlotStep(
                    block_index=b_idx,
                    position=pos,
                    test_case_id=cid,
                    group_tuple=_case_group_tuple(c, eff_factors),
                )
            )
        last_c = ordered[-1]
        prev_cid = _case_id_of(last_c)
        prev_grp = _case_group_values(last_c, eff_factors) if eff_factors else None

    return steps


# ---------------------------------------------------------------------------
# Batch Case Metadata Loader & Project Protocol Resolution (SQLite)
# ---------------------------------------------------------------------------


def _load_project_case_meta_conn(
    conn: sqlite3.Connection,
    project_id: int,
) -> tuple[dict[int, dict[str, Any]], dict[str, str], list[str]]:
    """
    Batch-load full queue/factor metadata for every test_case in `project_id` (no N+1, no cold BLOBs).
    Returns `(cases_by_id, setting_labels, setting_order)`.
    """
    tc_rows = conn.execute(
        """
        SELECT tc.id,
               tc.project_id,
               tc.application_id,
               tc.status,
               tc.scene_id,
               tc.application_version_id,
               tc.application_preset_id,
               tc.setting_overrides_json,
               tc.gpu_driver_version,
               tc.display_id,
               tc.tested_refresh_rate_hz,
               tc.tested_v_sync_condition,
               tc.tested_v_sync_provider,
               tc.tested_vrr_condition,
               tc.tested_framerate_cap,
               tc.tested_framerate_cap_provider,
               tc.input_stimulus,
               tc.input_action,
               a.title AS app_title,
               a.executable_name AS app_executable,
               av.version_label AS app_version_label,
               ap.settings_json AS preset_settings_json,
               sc.name AS scene_name,
               sc.load_profile AS scene_load_profile,
               d.model AS display_model,
               (SELECT COUNT(*) FROM test_run tr WHERE tr.test_case_id = tc.id) AS run_count
        FROM test_case tc
        JOIN application a ON a.id = tc.application_id
        LEFT JOIN application_version av ON av.id = tc.application_version_id
        LEFT JOIN application_presets ap ON ap.id = tc.application_preset_id
        LEFT JOIN application_scene sc ON sc.id = tc.scene_id
        LEFT JOIN display d ON d.id = tc.display_id
        WHERE tc.project_id = ?
        ORDER BY tc.id ASC;
        """,
        (int(project_id),),
    ).fetchall()
    if not tc_rows:
        return {}, {}, []

    case_ids = [int(r["id"]) for r in tc_rows]
    app_ids = sorted({int(r["application_id"]) for r in tc_rows})
    profiles_by_case = get_profiles_for_cases(conn, case_ids)

    stacks: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i in range(0, len(case_ids), 500):
        chunk = case_ids[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for sr in conn.execute(
            f"""
            SELECT l.test_case_id,
                   l.pipeline_order,
                   cfg.id AS tech_config_id,
                   cfg.app_version,
                   cfg.model_version,
                   cfg.quality_preset,
                   cfg.scaling_mode,
                   cfg.render_scale_pct,
                   cfg.model_preset,
                   cfg.model_variant,
                   cfg.instruction,
                   cfg.mode,
                   cfg.multiplier,
                   cfg.target_fps,
                   cfg.extra_params,
                   t.name AS technology_name,
                   t.vendor,
                   t.stage_category,
                   t.reduces_latency,
                   t.generates_frames,
                   t.upscales_frames,
                   t.denoises_frames
            FROM lnk_case_tech_config l
            JOIN pipeline_tech_config cfg ON cfg.id = l.tech_config_id
            JOIN pipeline_technology t ON t.id = cfg.technology_id
            WHERE l.test_case_id IN ({ph})
            ORDER BY l.test_case_id ASC, l.pipeline_order ASC;
            """,
            chunk,
        ):
            stacks[int(sr["test_case_id"])].append(dict(sr))

    setting_labels: dict[str, str] = {}
    setting_order: list[str] = []
    if app_ids:
        ph_a = ", ".join("?" for _ in app_ids)
        try:
            for dr in conn.execute(
                f"""
                SELECT setting_key, display_label
                FROM application_setting_def
                WHERE application_id IN ({ph_a})
                ORDER BY sort_order ASC, id ASC;
                """,
                app_ids,
            ):
                skey = str(dr["setting_key"] or "").strip()
                dlbl = str(dr["display_label"] or "").strip()
                if skey and skey not in setting_labels:
                    setting_labels[skey] = dlbl or format_setting_label(skey)
                    setting_order.append(skey)
        except sqlite3.OperationalError:
            pass

    cases_by_id: dict[int, dict[str, Any]] = {}
    for r in tc_rows:
        cid = int(r["id"])
        st = stacks.get(cid, [])
        eff_settings = resolve_effective_settings(r["preset_settings_json"], r["setting_overrides_json"])
        case_dict: dict[str, Any] = {
            "id": cid,
            "test_case_id": cid,
            "project_id": int(r["project_id"]),
            "application_id": int(r["application_id"]),
            "status": str(r["status"] or "PLANNED"),
            "app_title": str(r["app_title"] or "Unknown"),
            "app_executable": r["app_executable"],
            "app_version_label": str(r["app_version_label"] or "").strip() or None,
            "scene_id": int(r["scene_id"]) if r["scene_id"] is not None else None,
            "scene_name": str(r["scene_name"] or "").strip() or None,
            "scene_load_profile": str(r["scene_load_profile"] or "").strip() or None,
            "display_model": str(r["display_model"] or "").strip() or None,
            "gpu_driver_version": str(r["gpu_driver_version"] or "").strip() or None,
            "tested_refresh_rate_hz": r["tested_refresh_rate_hz"],
            "tested_v_sync_condition": r["tested_v_sync_condition"],
            "tested_v_sync_provider": r["tested_v_sync_provider"],
            "tested_vrr_condition": r["tested_vrr_condition"],
            "tested_framerate_cap": r["tested_framerate_cap"],
            "tested_framerate_cap_provider": r["tested_framerate_cap_provider"],
            "input_stimulus": r["input_stimulus"],
            "input_action": r["input_action"],
            "effective_settings": eff_settings,
            "component_profiles": profiles_by_case.get(cid, {}),
            "resolved_profiles": resolve_effective_profiles(profiles_by_case.get(cid, {})),
            "tech_stack": st,
            "run_count": int(r["run_count"] or 0),
        }
        case_dict["tech_label"] = _base_tech_label_for_case(case_dict)
        cases_by_id[cid] = case_dict

    return cases_by_id, setting_labels, setting_order


def _load_case_labels_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    group_by_factors: Sequence[str] = (),
) -> dict[int, dict[str, Any]]:
    """Batch-load display labels and metadata for all test cases in a project."""
    cases_by_id, setting_labels, _ = _load_project_case_meta_conn(conn, project_id)
    if not cases_by_id:
        return {}
    all_cases = list(cases_by_id.values())
    for cid, c in cases_by_id.items():
        c["short_label"] = format_queue_step_label(
            c,
            all_cases,
            group_by_factors=group_by_factors,
            setting_labels=setting_labels,
            include_case_id=True,
            include_app_if_multi=False,
        )
        c["case_label"] = format_queue_step_label(
            c,
            all_cases,
            group_by_factors=group_by_factors,
            setting_labels=setting_labels,
            include_case_id=True,
            include_app_if_multi=True,
        )
    return cases_by_id


def _active_cases_from_meta(cases_by_id: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    excl = EXCLUDED_FROM_PUBLISH_STATUSES
    return [
        c
        for _cid, c in sorted(cases_by_id.items())
        if str(c.get("status") or "PLANNED").strip().upper() not in excl
    ]


def _read_project_protocol_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
) -> dict[str, Any]:
    """Read project protocol settings with clean backward-compatible fallbacks."""
    pid = int(project_id)
    proj_cols = {r["name"] for r in conn.execute("PRAGMA table_info(project);")}
    sel_cols = ["id", "target_runs_per_case"]
    for opt_c in (
        "require_restart_between_cases",
        "block_queue_by_scene",
        "target_game_exe",
        "queue_group_by_json",
        "queue_group_scope",
        "restart_warn_mode",
    ):
        if opt_c in proj_cols:
            sel_cols.append(opt_c)

    row = conn.execute(
        f"SELECT {', '.join(sel_cols)} FROM project WHERE id = ?;",
        (pid,),
    ).fetchone()
    row_d = dict(row) if row is not None else {}

    legacy_req_restart = (
        bool(int(row_d["require_restart_between_cases"]))
        if row_d.get("require_restart_between_cases") is not None
        else True
    )
    legacy_block_scene = (
        bool(int(row_d["block_queue_by_scene"]))
        if row_d.get("block_queue_by_scene") is not None
        else True
    )
    restart_mode = normalize_restart_warn_mode(
        row_d.get("restart_warn_mode"),
        fallback_require_restart=legacy_req_restart,
    )
    eff_req_restart = restart_mode != "off"

    if row_d.get("queue_group_by_json") is not None:
        saved_factors = normalize_group_by_factors(row_d.get("queue_group_by_json"))
    else:
        saved_factors = ["scene"] if legacy_block_scene else []

    if group_by_factors is not None:
        eff_factors = normalize_group_by_factors(list(group_by_factors))
    elif block_by_scene is not None:
        if block_by_scene:
            eff_factors = ["scene", *[f for f in saved_factors if f != "scene"]]
        else:
            eff_factors = [f for f in saved_factors if f != "scene"]
    else:
        eff_factors = saved_factors

    eff_scope = (
        normalize_group_scope(group_scope)
        if group_scope is not None
        else normalize_group_scope(row_d.get("queue_group_scope"))
    )

    return {
        "project_id": pid,
        "target_runs_per_case": max(1, int(row_d.get("target_runs_per_case") or 3)),
        "require_restart_between_cases": eff_req_restart,
        "restart_warn_mode": restart_mode,
        "block_queue_by_scene": "scene" in eff_factors,
        "group_by_factors": eff_factors,
        "group_scope": eff_scope,
        "target_game_exe": str(row_d.get("target_game_exe") or "").strip() or None,
    }


def _last_case_of_block_conn(conn: sqlite3.Connection, project_id: int, block_index: int) -> int | None:
    """Return the last completed test_case_id of `block_index` (falling back to final slot if none completed)."""
    if block_index <= 0:
        return None
    row = conn.execute(
        """
        SELECT test_case_id
        FROM project_run_queue
        WHERE project_id = ? AND block_index = ? AND status = 'completed'
        ORDER BY COALESCE(completed_run_id, 0) DESC, position DESC, id DESC
        LIMIT 1;
        """,
        (int(project_id), int(block_index)),
    ).fetchone()
    if row is not None:
        return int(row["test_case_id"])
    fallback = conn.execute(
        """
        SELECT test_case_id
        FROM project_run_queue
        WHERE project_id = ? AND block_index = ?
        ORDER BY position DESC, id DESC
        LIMIT 1;
        """,
        (int(project_id), int(block_index)),
    ).fetchone()
    return int(fallback["test_case_id"]) if fallback is not None else None


def _remaining_replicates_for_across_blocks(
    active_cases: Sequence[dict[str, Any]],
    target_runs: int,
) -> dict[int, int]:
    rem = {
        _case_id_of(c): max(0, int(target_runs) - int(c.get("run_count") or 0))
        for c in active_cases
    }
    if any(v > 0 for v in rem.values()):
        return rem
    return {_case_id_of(c): 1 for c in active_cases}


def _generate_next_block_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    last_completed_case_id: int | None = None,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: random.Random | None = None,
) -> int | None:
    """Create `block_index + 1` ordered via the split-plot generator."""
    pid = int(project_id)
    cases_by_id, _, _ = _load_project_case_meta_conn(conn, pid)
    active_cases = _active_cases_from_meta(cases_by_id)
    if not active_cases:
        return None

    rand = rng if rng is not None else random.Random()
    proto = _read_project_protocol_conn(
        conn,
        pid,
        block_by_scene=block_by_scene,
        group_by_factors=group_by_factors,
        group_scope=group_scope,
    )
    row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    max_block = int(row["max_b"]) if row else 0

    prev_last = last_completed_case_id
    if prev_last is None and max_block > 0:
        prev_last = _last_case_of_block_conn(conn, pid, max_block)
    prev_case = cases_by_id.get(int(prev_last)) if prev_last is not None else None

    if proto["group_scope"] == "across_blocks" and proto["group_by_factors"]:
        blocks_arg: int | dict[int, int] = _remaining_replicates_for_across_blocks(
            active_cases,
            proto["target_runs_per_case"],
        )
    else:
        blocks_arg = 1

    steps = generate_split_plot_order(
        active_cases,
        blocks=blocks_arg,
        group_by_factors=proto["group_by_factors"],
        group_scope=proto["group_scope"],
        rng=rand,
        prev_last_case=prev_case,
    )
    if not steps:
        return None

    next_block = max_block + 1
    conn.executemany(
        """
        INSERT INTO project_run_queue (project_id, block_index, position, test_case_id, status)
        VALUES (?, ?, ?, ?, 'pending');
        """,
        [(pid, next_block, pos, st.test_case_id) for pos, st in enumerate(steps)],
    )
    return next_block


def sync_queue_with_project_cases_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: random.Random | None = None,
) -> bool:
    """
    Reconcile the active queue block with the project's current active test cases:
      - Removes pending rows for archived/excluded/deleted cases (never altering completed/skipped history).
      - Inserts newly added active cases into matching grouped (or random) pending positions.
      - Generates Block 1 (or Block N+1) if no pending slots remain and active cases exist.
    """
    pid = int(project_id)
    rand = rng if rng is not None else random.Random()
    cases_by_id, _, _ = _load_project_case_meta_conn(conn, pid)
    active_cases = _active_cases_from_meta(cases_by_id)
    active_ids = [_case_id_of(c) for c in active_cases]
    active_set = set(active_ids)

    proto = _read_project_protocol_conn(
        conn,
        pid,
        block_by_scene=block_by_scene,
        group_by_factors=group_by_factors,
        group_scope=group_scope,
    )
    eff_factors = proto["group_by_factors"]
    mutated = False

    max_row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    max_block = int(max_row["max_b"]) if max_row else 0

    if max_block == 0:
        if active_ids:
            _generate_next_block_conn(
                conn,
                pid,
                block_by_scene=block_by_scene,
                group_by_factors=eff_factors,
                group_scope=proto["group_scope"],
                rng=rand,
            )
            return True
        return False

    rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT id, position, test_case_id, status
            FROM project_run_queue
            WHERE project_id = ? AND block_index = ?
            ORDER BY position ASC, id ASC;
            """,
            (pid, max_block),
        ).fetchall()
    ]

    stale_pending_ids = [
        int(r["id"]) for r in rows if r["status"] == "pending" and int(r["test_case_id"]) not in active_set
    ]
    if stale_pending_ids:
        ph = ", ".join("?" for _ in stale_pending_ids)
        conn.execute(f"DELETE FROM project_run_queue WHERE id IN ({ph});", stale_pending_ids)
        rows = [r for r in rows if int(r["id"]) not in set(stale_pending_ids)]
        mutated = True

    if not active_ids:
        return mutated

    pending_rows = [r for r in rows if r["status"] == "pending"]
    existing_case_ids = {int(r["test_case_id"]) for r in rows}
    missing_ids = [cid for cid in active_ids if cid not in existing_case_ids]

    if pending_rows and missing_ids:
        max_pos = max((int(r["position"]) for r in rows), default=-1)
        new_slot_cids: list[int] = []
        if proto["group_scope"] == "across_blocks" and eff_factors:
            for cid in missing_ids:
                c = cases_by_id[cid]
                rem_n = max(1, proto["target_runs_per_case"] - int(c.get("run_count") or 0))
                new_slot_cids.extend([cid] * rem_n)
        else:
            new_slot_cids = list(missing_ids)

        avail_positions = sorted(int(r["position"]) for r in pending_rows) + [
            max_pos + 1 + i for i in range(len(new_slot_cids))
        ]
        combined: list[tuple[str, int, tuple[str, ...]]] = [
            (
                "existing",
                int(r["id"]),
                _case_group_values(cases_by_id[int(r["test_case_id"])], eff_factors)
                if (eff_factors and int(r["test_case_id"]) in cases_by_id)
                else (),
            )
            for r in pending_rows
        ]
        use_group_insert = bool(eff_factors) and len({_case_group_values(c, eff_factors) for c in active_cases}) >= 2
        for cid in new_slot_cids:
            gvals = _case_group_values(cases_by_id[cid], eff_factors) if eff_factors else ()
            if use_group_insert:
                same_indices = [i for i, item in enumerate(combined) if item[2] == gvals]
                if same_indices:
                    ins_at = rand.randint(same_indices[0], same_indices[-1] + 1)
                else:
                    ins_at = len(combined)
            else:
                ins_at = rand.randint(0, len(combined))
            combined.insert(ins_at, ("new", cid, gvals))

        for pos, (kind, val, _gv) in zip(avail_positions, combined):
            if kind == "existing":
                conn.execute("UPDATE project_run_queue SET position = ? WHERE id = ?;", (pos, val))
            else:
                conn.execute(
                    """
                    INSERT INTO project_run_queue (project_id, block_index, position, test_case_id, status)
                    VALUES (?, ?, ?, ?, 'pending');
                    """,
                    (pid, max_block, pos, val),
                )
        mutated = True
        return mutated

    if not pending_rows:
        _generate_next_block_conn(
            conn,
            pid,
            block_by_scene=block_by_scene,
            group_by_factors=eff_factors,
            group_scope=proto["group_scope"],
            rng=rand,
        )
        mutated = True

    return mutated


def rebuild_pending_queue_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: random.Random | None = None,
) -> tuple[dict[str, Any], bool]:
    """
    Regenerate ONLY the pending rows in the active block using the project's current
    `group_by_factors` and `group_scope` without altering any completed or skipped history.
    """
    pid = int(project_id)
    rand = rng if rng is not None else random.Random()
    cases_by_id, _, _ = _load_project_case_meta_conn(conn, pid)
    active_cases = _active_cases_from_meta(cases_by_id)
    proto = _read_project_protocol_conn(
        conn,
        pid,
        block_by_scene=block_by_scene,
        group_by_factors=group_by_factors,
        group_scope=group_scope,
    )
    eff_factors = proto["group_by_factors"]
    eff_scope = proto["group_scope"]

    if not active_cases:
        return _read_queue_snapshot_conn(conn, pid), False

    max_row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    max_block = int(max_row["max_b"]) if max_row else 0
    if max_block <= 0:
        _generate_next_block_conn(
            conn,
            pid,
            group_by_factors=eff_factors,
            group_scope=eff_scope,
            rng=rand,
        )
        return _read_queue_snapshot_conn(conn, pid), True

    done_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT id, position, test_case_id, status
            FROM project_run_queue
            WHERE project_id = ? AND block_index = ? AND status != 'pending'
            ORDER BY position ASC, id ASC;
            """,
            (pid, max_block),
        ).fetchall()
    ]
    conn.execute(
        "DELETE FROM project_run_queue WHERE project_id = ? AND block_index = ? AND status = 'pending';",
        (pid, max_block),
    )

    pinned_group: tuple[str, ...] | None = None
    prev_case: dict[str, Any] | None = None
    if done_rows:
        last_done_cid = int(done_rows[-1]["test_case_id"])
        prev_case = cases_by_id.get(last_done_cid)
        if prev_case is not None and eff_factors:
            pinned_group = _case_group_values(prev_case, eff_factors)
    elif max_block > 1:
        prev_cid = _last_case_of_block_conn(conn, pid, max_block - 1)
        prev_case = cases_by_id.get(prev_cid) if prev_cid is not None else None

    if eff_scope == "across_blocks" and eff_factors:
        rem_by_case = _remaining_replicates_for_across_blocks(
            active_cases,
            proto["target_runs_per_case"],
        )
        steps = generate_split_plot_order(
            active_cases,
            blocks=rem_by_case,
            group_by_factors=eff_factors,
            group_scope="across_blocks",
            rng=rand,
            prev_last_case=prev_case,
            pinned_first_group=pinned_group,
        )
    else:
        done_case_ids = {int(r["test_case_id"]) for r in done_rows}
        remaining_cases = [c for c in active_cases if _case_id_of(c) not in done_case_ids]
        if not remaining_cases:
            _generate_next_block_conn(
                conn,
                pid,
                last_completed_case_id=_case_id_of(prev_case) if prev_case else None,
                group_by_factors=eff_factors,
                group_scope=eff_scope,
                rng=rand,
            )
            return _read_queue_snapshot_conn(conn, pid), True
        steps = generate_split_plot_order(
            remaining_cases,
            blocks=1,
            group_by_factors=eff_factors,
            group_scope="within_block",
            rng=rand,
            prev_last_case=prev_case if not done_rows else None,
            pinned_first_group=pinned_group,
        )

    start_pos = (max((int(r["position"]) for r in done_rows), default=-1) + 1) if done_rows else 0
    conn.executemany(
        """
        INSERT INTO project_run_queue (project_id, block_index, position, test_case_id, status)
        VALUES (?, ?, ?, ?, 'pending');
        """,
        [(pid, max_block, start_pos + idx, st.test_case_id) for idx, st in enumerate(steps)],
    )
    return _read_queue_snapshot_conn(conn, pid), True


def _read_queue_snapshot_conn(conn: sqlite3.Connection, project_id: int) -> dict[str, Any]:
    pid = int(project_id)
    proto = _read_project_protocol_conn(conn, pid)
    saved_factors = proto["group_by_factors"]
    group_scope = proto["group_scope"]

    max_row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    block_index = int(max_row["max_b"]) if max_row else 0

    cases_by_id, setting_labels, setting_order = _load_project_case_meta_conn(conn, pid)
    active_cases = _active_cases_from_meta(cases_by_id)
    available_factors = discover_varying_queue_factors(
        active_cases,
        setting_labels=setting_labels,
        setting_order=setting_order,
    )
    varying_keys = {f.key for f in available_factors}
    effective_factors = [fk for fk in saved_factors if fk in varying_keys]

    # Build disambiguated labels across all cases in the project
    all_cases = list(cases_by_id.values())
    for c in all_cases:
        c["short_label"] = format_queue_step_label(
            c,
            all_cases,
            group_by_factors=saved_factors,
            setting_labels=setting_labels,
            include_case_id=True,
            include_app_if_multi=False,
        )
        c["case_label"] = format_queue_step_label(
            c,
            all_cases,
            group_by_factors=saved_factors,
            setting_labels=setting_labels,
            include_case_id=True,
            include_app_if_multi=True,
        )

    factor_labels: dict[str, str] = {f.key: f.label for f in available_factors}
    for fk in saved_factors:
        factor_labels.setdefault(fk, factor_display_label(fk, setting_labels=setting_labels))

    distinct_named_scenes = {c["scene_id"] for c in active_cases if c.get("scene_id") is not None}
    distinct_scene_groups = {c.get("scene_id") for c in active_cases}

    items: list[dict[str, Any]] = []
    if block_index > 0:
        q_rows = conn.execute(
            """
            SELECT id, project_id, block_index, position, test_case_id, status, completed_run_id, created_at
            FROM project_run_queue
            WHERE project_id = ? AND block_index = ?
            ORDER BY position ASC, id ASC;
            """,
            (pid, block_index),
        ).fetchall()
        prev_meta: dict[str, Any] | None = None
        for qr in q_rows:
            cid = int(qr["test_case_id"])
            meta = cases_by_id.get(cid)
            g_pairs = [
                [fk, extract_case_factor_value(meta, fk)]
                for fk in effective_factors
            ] if (meta is not None and effective_factors) else []
            g_badge = " · ".join(
                f"{factor_labels.get(fk, factor_display_label(fk, setting_labels=setting_labels))}: {val}"
                for fk, val in g_pairs
            )
            trans = compute_step_transition(
                prev_meta,
                meta,
                effective_factors,
                setting_labels=setting_labels,
            )
            items.append(
                {
                    "id": int(qr["id"]),
                    "project_id": int(qr["project_id"]),
                    "block_index": int(qr["block_index"]),
                    "position": int(qr["position"]),
                    "test_case_id": cid,
                    "status": str(qr["status"]),
                    "completed_run_id": int(qr["completed_run_id"]) if qr["completed_run_id"] is not None else None,
                    "created_at": str(qr["created_at"] or ""),
                    "case_label": (meta.get("case_label") if meta else None) or f"Case #{cid}",
                    "short_label": (meta.get("short_label") if meta else None) or f"Case #{cid}",
                    "tech_label": (meta.get("tech_label") if meta else None) or "",
                    "app_title": (meta.get("app_title") if meta else None) or "",
                    "scene_id": meta.get("scene_id") if meta else None,
                    "scene_name": meta.get("scene_name") if meta else None,
                    "scene_load_profile": meta.get("scene_load_profile") if meta else None,
                    "run_count": int(meta.get("run_count") or 0) if meta else 0,
                    "group_key": g_pairs,
                    "group_badge": g_badge,
                    "transition_from_prev": trans.to_dict(),
                }
            )
            prev_meta = meta

    completed_count = sum(1 for it in items if it["status"] == "completed")
    skipped_count = sum(1 for it in items if it["status"] == "skipped")
    pending_items = [it for it in items if it["status"] == "pending"]
    done_count = completed_count + skipped_count
    next_item = dict(pending_items[0]) if pending_items else None

    # Compute transition into next_item relative to the most recently completed case (current or prior block)
    last_completed_cid: int | None = None
    completed_items = [it for it in items if it["status"] == "completed"]
    if completed_items:
        last_completed_cid = int(completed_items[-1]["test_case_id"])
    elif block_index > 1:
        last_completed_cid = _last_case_of_block_conn(conn, pid, block_index - 1)

    next_trans = compute_step_transition(
        cases_by_id.get(last_completed_cid) if last_completed_cid is not None else None,
        cases_by_id.get(int(next_item["test_case_id"])) if next_item is not None else None,
        effective_factors,
        setting_labels=setting_labels,
    )

    return {
        "project_id": pid,
        "block_index": block_index,
        "items": items,
        "next_item": next_item,
        "next_transition": next_trans.to_dict(),
        "last_completed_case_id": last_completed_cid,
        "completed_count": completed_count,
        "skipped_count": skipped_count,
        "done_count": done_count,
        "pending_count": len(pending_items),
        "total_count": len(items),
        "require_restart_between_cases": proto["require_restart_between_cases"],
        "restart_warn_mode": proto["restart_warn_mode"],
        "block_queue_by_scene": proto["block_queue_by_scene"],
        "group_by_factors": list(saved_factors),
        "effective_group_by_factors": list(effective_factors),
        "group_scope": group_scope,
        "available_factors": [f.to_dict() for f in available_factors],
        "factor_labels": factor_labels,
        "setting_labels": setting_labels,
        "distinct_scene_count": len(distinct_named_scenes),
        "has_multiple_scenes": len(distinct_scene_groups) >= 2,
        "target_game_exe": proto["target_game_exe"],
    }


def get_or_init_project_queue_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: random.Random | None = None,
) -> tuple[dict[str, Any], bool]:
    """Ensure the active queue block exists and is synced, returning (queue_dict, mutated)."""
    mutated = sync_queue_with_project_cases_conn(
        conn,
        int(project_id),
        block_by_scene=block_by_scene,
        group_by_factors=group_by_factors,
        group_scope=group_scope,
        rng=rng,
    )
    return _read_queue_snapshot_conn(conn, int(project_id)), mutated


def complete_queue_step_for_run_conn(
    conn: sqlite3.Connection,
    project_id: int,
    test_case_id: int,
    run_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: random.Random | None = None,
) -> bool:
    """
    Mark the earliest pending queue slot for `test_case_id` in the active block as 'completed',
    auto-generating Block N+1 when the current block finishes.
    """
    pid = int(project_id)
    cid = int(test_case_id)
    rid = int(run_id)
    rand = rng if rng is not None else random.Random()

    sync_queue_with_project_cases_conn(
        conn,
        pid,
        block_by_scene=block_by_scene,
        group_by_factors=group_by_factors,
        group_scope=group_scope,
        rng=rand,
    )

    max_row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    max_block = int(max_row["max_b"]) if max_row else 0
    if max_block <= 0:
        return False

    slot = conn.execute(
        """
        SELECT id
        FROM project_run_queue
        WHERE project_id = ? AND block_index = ? AND test_case_id = ? AND status = 'pending'
        ORDER BY position ASC, id ASC
        LIMIT 1;
        """,
        (pid, max_block, cid),
    ).fetchone()
    if slot is None:
        return False

    conn.execute(
        "UPDATE project_run_queue SET status = 'completed', completed_run_id = ? WHERE id = ?;",
        (rid, int(slot["id"])),
    )

    rem = conn.execute(
        "SELECT COUNT(*) FROM project_run_queue WHERE project_id = ? AND block_index = ? AND status = 'pending';",
        (pid, max_block),
    ).fetchone()
    if rem and int(rem[0]) == 0:
        _generate_next_block_conn(
            conn,
            pid,
            last_completed_case_id=cid,
            block_by_scene=block_by_scene,
            group_by_factors=group_by_factors,
            group_scope=group_scope,
            rng=rand,
        )
    return True


def skip_queue_step_conn(
    conn: sqlite3.Connection,
    queue_item_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: random.Random | None = None,
) -> tuple[int, dict[str, Any]]:
    """Mark a pending queue step as 'skipped' and roll over to Block N+1 if none remain."""
    row = conn.execute(
        "SELECT id, project_id, block_index, status FROM project_run_queue WHERE id = ?;",
        (int(queue_item_id),),
    ).fetchone()
    if row is None:
        raise ValueError(f"Queue item #{queue_item_id} not found.")
    pid = int(row["project_id"])
    b_idx = int(row["block_index"])
    if str(row["status"]) == "pending":
        conn.execute("UPDATE project_run_queue SET status = 'skipped' WHERE id = ?;", (int(queue_item_id),))
        rem = conn.execute(
            "SELECT COUNT(*) FROM project_run_queue WHERE project_id = ? AND block_index = ? AND status = 'pending';",
            (pid, b_idx),
        ).fetchone()
        if rem and int(rem[0]) == 0:
            _generate_next_block_conn(
                conn,
                pid,
                block_by_scene=block_by_scene,
                group_by_factors=group_by_factors,
                group_scope=group_scope,
                rng=rng,
            )
    return pid, _read_queue_snapshot_conn(conn, pid)


def reshuffle_pending_block_conn(
    conn: sqlite3.Connection,
    project_id: int,
    *,
    block_by_scene: bool | None = None,
    group_by_factors: Sequence[str] | None = None,
    group_scope: QueueGroupScope | None = None,
    rng: random.Random | None = None,
) -> tuple[dict[str, Any], bool]:
    """Randomly reorder ONLY 'pending' rows in the active block, never touching 'completed' or 'skipped' rows."""
    pid = int(project_id)
    rand = rng if rng is not None else random.Random()
    proto = _read_project_protocol_conn(
        conn,
        pid,
        block_by_scene=block_by_scene,
        group_by_factors=group_by_factors,
        group_scope=group_scope,
    )
    eff_factors = proto["group_by_factors"]
    eff_scope = proto["group_scope"]
    mutated = sync_queue_with_project_cases_conn(
        conn,
        pid,
        block_by_scene=block_by_scene,
        group_by_factors=eff_factors,
        group_scope=eff_scope,
        rng=rand,
    )

    max_row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS max_b FROM project_run_queue WHERE project_id = ?;",
        (pid,),
    ).fetchone()
    max_block = int(max_row["max_b"]) if max_row else 0
    if max_block <= 0:
        return _read_queue_snapshot_conn(conn, pid), mutated

    pending = [
        dict(r)
        for r in conn.execute(
            """
            SELECT id, position, test_case_id
            FROM project_run_queue
            WHERE project_id = ? AND block_index = ? AND status = 'pending'
            ORDER BY position ASC, id ASC;
            """,
            (pid, max_block),
        ).fetchall()
    ]
    if len(pending) < 2:
        return _read_queue_snapshot_conn(conn, pid), mutated

    cases_by_id, _, _ = _load_project_case_meta_conn(conn, pid)
    done_in_block = int(
        conn.execute(
            """
            SELECT COUNT(*)
            FROM project_run_queue
            WHERE project_id = ? AND block_index = ? AND status != 'pending';
            """,
            (pid, max_block),
        ).fetchone()[0]
    )

    prev_case: dict[str, Any] | None = None
    pinned_group: tuple[str, ...] | None = None
    if done_in_block > 0:
        last_done = _last_case_of_block_conn(conn, pid, max_block)
        if last_done is not None and last_done in cases_by_id:
            prev_case = cases_by_id[last_done]
            if eff_factors:
                pinned_group = _case_group_values(prev_case, eff_factors)
    elif max_block > 1:
        prev_cid = _last_case_of_block_conn(conn, pid, max_block - 1)
        prev_case = cases_by_id.get(prev_cid) if prev_cid is not None else None

    positions = [int(r["position"]) for r in pending]
    orig_ids = [int(r["id"]) for r in pending]

    # Build lightweight row-backed items so duplicate test_case_id slots (across_blocks) stay 1:1 with row IDs
    pending_items: list[dict[str, Any]] = []
    for r in pending:
        cid = int(r["test_case_id"])
        base = dict(cases_by_id.get(cid) or {"id": cid, "test_case_id": cid})
        base["_queue_row_id"] = int(r["id"])
        pending_items.append(base)

    new_ids = list(orig_ids)
    # Count pending occurrences per case to respect across_blocks replicate grouping
    counts_by_cid: dict[int, list[int]] = defaultdict(list)
    for r in pending:
        counts_by_cid[int(r["test_case_id"])].append(int(r["id"]))
    has_replicates = any(len(v) > 1 for v in counts_by_cid.values())

    for _ in range(8):
        if eff_scope == "across_blocks" and eff_factors and has_replicates:
            uniq_cases = [cases_by_id[cid] for cid in counts_by_cid if cid in cases_by_id]
            rep_map = {cid: len(rids) for cid, rids in counts_by_cid.items()}
            steps = generate_split_plot_order(
                uniq_cases,
                blocks=rep_map,
                group_by_factors=eff_factors,
                group_scope="across_blocks",
                rng=rand,
                prev_last_case=prev_case if done_in_block == 0 else None,
                pinned_first_group=pinned_group,
            )
            pools = {cid: list(rids) for cid, rids in counts_by_cid.items()}
            cand_ids = [pools[st.test_case_id].pop(0) for st in steps if pools.get(st.test_case_id)]
        else:
            avoid_grp = (
                _case_group_values(prev_case, eff_factors)
                if (done_in_block == 0 and prev_case is not None and eff_factors)
                else None
            )
            avoid_cid = _case_id_of(prev_case) if (done_in_block == 0 and prev_case is not None) else None
            ordered_items = _order_partition_recursive(
                pending_items,
                eff_factors,
                rand,
                avoid_first_group=avoid_grp,
                avoid_first_case_id=avoid_cid,
                pin_first_group=pinned_group,
            )
            cand_ids = [int(it["_queue_row_id"]) for it in ordered_items]
        new_ids = cand_ids
        if new_ids != orig_ids:
            break

    for pos, row_id in zip(positions, new_ids):
        conn.execute("UPDATE project_run_queue SET position = ? WHERE id = ?;", (pos, row_id))
    mutated = True
    return _read_queue_snapshot_conn(conn, pid), mutated


def compute_case_setup_transition_conn(
    conn: sqlite3.Connection,
    prev_case_id: int | None,
    next_case_id: int | None,
) -> StepTransition:
    """Compute setup-change transition between two test cases in the same project using its saved grouping."""
    if prev_case_id is None or next_case_id is None or int(prev_case_id) == int(next_case_id):
        return StepTransition(is_group_boundary=False, changes=(), label="")
    row = conn.execute(
        "SELECT project_id FROM test_case WHERE id = ?;",
        (int(next_case_id),),
    ).fetchone()
    if row is None:
        return StepTransition(is_group_boundary=False, changes=(), label="")
    pid = int(row["project_id"])
    proto = _read_project_protocol_conn(conn, pid)
    factors = proto["group_by_factors"]
    if not factors:
        return StepTransition(is_group_boundary=False, changes=(), label="")
    cases_by_id, setting_labels, _ = _load_project_case_meta_conn(conn, pid)
    prev_c = cases_by_id.get(int(prev_case_id))
    next_c = cases_by_id.get(int(next_case_id))
    if prev_c is None or next_c is None:
        return StepTransition(is_group_boundary=False, changes=(), label="")
    return compute_step_transition(prev_c, next_c, factors, setting_labels=setting_labels)


# ---------------------------------------------------------------------------
# Process Session Integrity & Pre-Arm Restart Guard
# ---------------------------------------------------------------------------


def get_project_session_warnings_conn(conn: sqlite3.Connection, project_id: int) -> dict[str, Any]:
    """
    Detect same-case and (optionally) cross-case game session collisions across all active runs
    in a project using a single indexed batch query.

    Invariants enforced:
      - NULL / empty game_session_key rows (legacy imports) are NEVER grouped or flagged.
      - Collisions key strictly on composite `game_session_key` (`exe:pid:start_time_ms`),
        so recycled Windows PIDs with different start_time_ms never collide.
      - Scaler/wrapper keys (`scaler_session_key`) are stored separately and never trigger
        game-session duplicate warnings.
      - Respects `restart_warn_mode`:
          * 'off': no cross-case warnings.
          * 'group_change': warns across cases ONLY when grouped factors differ.
          * 'every_case': warns across any two distinct cases sharing a game launch.
    """
    pid = int(project_id)
    proto = _read_project_protocol_conn(conn, pid)
    restart_mode: RestartWarnMode = proto["restart_warn_mode"]
    req_restart = restart_mode != "off"
    group_factors = proto["group_by_factors"]

    run_rows = conn.execute(
        """
        SELECT tr.id AS run_id,
               tr.test_case_id,
               tr.title AS run_title,
               tr.run_timestamp,
               tr.game_exe,
               tr.game_pid,
               tr.game_start_time_ms,
               tr.game_session_key,
               tr.scaler_exe,
               tr.scaler_pid,
               tr.scaler_start_time_ms,
               tr.scaler_session_key
        FROM test_run tr
        JOIN test_case tc ON tc.id = tr.test_case_id
        WHERE tc.project_id = ?
        ORDER BY tr.test_case_id ASC, tr.id ASC;
        """,
        (pid,),
    ).fetchall()

    run_num_by_id: dict[int, int] = {}
    per_case_counter: dict[int, int] = defaultdict(int)
    by_case_session: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    by_project_session: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rr in run_rows:
        rid = int(rr["run_id"])
        cid = int(rr["test_case_id"])
        per_case_counter[cid] += 1
        r_num = per_case_counter[cid]
        run_num_by_id[rid] = r_num

        g_key = str(rr["game_session_key"] or "").strip()
        if not g_key:
            continue
        item = {
            "run_id": rid,
            "run_number": r_num,
            "test_case_id": cid,
            "run_title": str(rr["run_title"] or f"Run {r_num}"),
            "game_exe": rr["game_exe"],
            "game_pid": int(rr["game_pid"]) if rr["game_pid"] is not None else None,
            "game_start_time_ms": int(rr["game_start_time_ms"]) if rr["game_start_time_ms"] is not None else None,
            "start_time_str": format_start_time_local(rr["game_start_time_ms"]),
            "game_session_key": g_key,
        }
        by_case_session[(cid, g_key)].append(item)
        by_project_session[g_key].append(item)

    by_run: dict[int, dict[str, Any]] = {}
    same_case_runs_by_case: dict[int, set[int]] = defaultdict(set)
    same_case_groups_by_case: dict[int, int] = defaultdict(int)
    same_case_details_by_case: dict[int, list[str]] = defaultdict(list)
    cross_case_runs_by_case: dict[int, set[int]] = defaultdict(set)

    # 1. Same-case duplicate game sessions
    for (cid, g_key), grp in by_case_session.items():
        if len(grp) < 2:
            continue
        same_case_groups_by_case[cid] += 1
        r_nums_all = [x["run_number"] for x in grp]
        first = grp[0]
        exe_lbl = first["game_exe"] or "Game"
        pid_txt = f"PID {first['game_pid']}" if first["game_pid"] is not None else "same launch"
        same_case_details_by_case[cid].append(
            f"Runs {', '.join(f'#{n}' for n in r_nums_all)} share {exe_lbl} ({pid_txt}, started {first['start_time_str']})"
        )
        for cur in grp:
            rid = int(cur["run_id"])
            same_case_runs_by_case[cid].add(rid)
            others = [x for x in grp if x["run_id"] != rid]
            entry = by_run.setdefault(rid, {"same_case_duplicate": None, "cross_case_duplicate": None})
            other_nums_str = ", ".join(f"#{o['run_number']}" for o in others)
            entry["same_case_duplicate"] = {
                "game_exe": cur["game_exe"],
                "game_pid": cur["game_pid"],
                "game_start_time_ms": cur["game_start_time_ms"],
                "start_time_str": cur["start_time_str"],
                "game_session_key": g_key,
                "group_size": len(grp),
                "colliding_run_ids": [int(o["run_id"]) for o in others],
                "colliding_run_numbers": [int(o["run_number"]) for o in others],
                "tooltip": (
                    f"Same game launch as Run {other_nums_str} "
                    f"({exe_lbl} · {pid_txt} · started {cur['start_time_str']})"
                ),
            }

    # 2. Cross-case shared game sessions (respecting 'every_case' vs 'group_change')
    if req_restart:
        has_cross = any(
            len({x["test_case_id"] for x in grp}) >= 2 for grp in by_project_session.values()
        )
        case_labels = (
            _load_case_labels_conn(conn, pid, group_by_factors=group_factors)
            if has_cross
            else {}
        )
        for g_key, grp in by_project_session.items():
            distinct_cases = {x["test_case_id"] for x in grp}
            if len(distinct_cases) < 2:
                continue
            by_cid_in_grp: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for item in grp:
                by_cid_in_grp[int(item["test_case_id"])].append(item)

            for cur in grp:
                rid = int(cur["run_id"])
                cid = int(cur["test_case_id"])
                cur_meta = case_labels.get(cid)
                colliding_cases: list[dict[str, Any]] = []
                tip_parts: list[str] = []
                for other_cid, other_runs in sorted(by_cid_in_grp.items()):
                    if other_cid == cid:
                        continue
                    if restart_mode == "group_change":
                        if not group_factors:
                            continue
                        tr = compute_step_transition(case_labels.get(other_cid), cur_meta, group_factors)
                        if not tr.is_group_boundary:
                            continue
                    c_lbl = (case_labels.get(other_cid) or {}).get("case_label") or f"Case #{other_cid}"
                    r_nums = [int(o["run_number"]) for o in other_runs]
                    colliding_cases.append(
                        {
                            "test_case_id": other_cid,
                            "case_label": c_lbl,
                            "run_ids": [int(o["run_id"]) for o in other_runs],
                            "run_numbers": r_nums,
                        }
                    )
                    runs_str = ", ".join(f"Run #{n}" for n in r_nums)
                    tip_parts.append(f"{c_lbl} ({runs_str})")

                if not colliding_cases:
                    continue

                cross_case_runs_by_case[cid].add(rid)
                exe_lbl = cur["game_exe"] or "Game"
                pid_txt = f"PID {cur['game_pid']}" if cur["game_pid"] is not None else "same launch"
                entry = by_run.setdefault(rid, {"same_case_duplicate": None, "cross_case_duplicate": None})
                entry["cross_case_duplicate"] = {
                    "game_exe": cur["game_exe"],
                    "game_pid": cur["game_pid"],
                    "game_start_time_ms": cur["game_start_time_ms"],
                    "start_time_str": cur["start_time_str"],
                    "game_session_key": g_key,
                    "colliding_cases": colliding_cases,
                    "colliding_case_names": [c["case_label"] for c in colliding_cases],
                    "tooltip": (
                        f"Shared game launch ({exe_lbl} · {pid_txt} · started {cur['start_time_str']}) "
                        f"with {'; '.join(tip_parts)}"
                    ),
                }

    by_case: dict[int, dict[str, Any]] = {}
    all_flagged_cases = set(same_case_runs_by_case.keys()) | set(cross_case_runs_by_case.keys())
    for cid in all_flagged_cases:
        sc_n = len(same_case_runs_by_case.get(cid, set()))
        cc_n = len(cross_case_runs_by_case.get(cid, set()))
        by_case[cid] = {
            "same_case_duplicate_run_count": sc_n,
            "same_case_group_count": int(same_case_groups_by_case.get(cid, 0)),
            "cross_case_duplicate_run_count": cc_n,
            "summary_label": f"{sc_n} runs same launch" if sc_n > 0 else "",
            "tooltip": "\n".join(same_case_details_by_case.get(cid, [])),
        }

    same_case_count = sum(1 for v in by_run.values() if v.get("same_case_duplicate"))
    cross_case_count = sum(1 for v in by_run.values() if v.get("cross_case_duplicate"))
    return {
        "project_id": pid,
        "require_restart_between_cases": req_restart,
        "restart_warn_mode": restart_mode,
        "by_run": by_run,
        "by_case": by_case,
        "same_case_count": same_case_count,
        "cross_case_count": cross_case_count,
    }


def check_live_session_conflict_conn(
    conn: sqlite3.Connection,
    project_id: int,
    test_case_id: int,
    *,
    resolver: Callable[..., CaptureProcessSnapshot] | None = None,
) -> SessionConflict | None:
    """
    Inspect the live OS game process and check whether its exact session fingerprint already exists
    on an active run in `test_case_id` ('same_case') or another case in `project_id` ('cross_case',
    honoring `restart_warn_mode`: 'off' | 'group_change' | 'every_case').
    """
    pid = int(project_id)
    cid = int(test_case_id)

    row = conn.execute(
        """
        SELECT a.title AS app_title,
               a.executable_name AS app_executable
        FROM test_case tc
        JOIN application a ON a.id = tc.application_id
        WHERE tc.id = ? AND tc.project_id = ?;
        """,
        (cid, pid),
    ).fetchone()
    if row is None:
        return None

    proto = _read_project_protocol_conn(conn, pid)
    restart_mode: RestartWarnMode = proto["restart_warn_mode"]
    group_factors = proto["group_by_factors"]
    proj_target_exe = proto["target_game_exe"] or ""
    app_exe = str(row["app_executable"] or "").strip()
    eff_target_exe = proj_target_exe or (app_exe if (app_exe and not is_scaler_wrapper_exe(app_exe)) else "")
    app_hint = str(row["app_title"] or "").strip()

    resolve_fn = resolver if resolver is not None else resolve_capture_processes
    snap = resolve_fn(
        presentmon_pid=None,
        target_game_exe=eff_target_exe or None,
        app_hint=app_hint or None,
    )
    if snap is None or snap.game is None:
        return None

    game = snap.game
    matching_rows = conn.execute(
        """
        SELECT tr.id AS run_id,
               tr.test_case_id,
               tr.title AS run_title,
               tr.run_timestamp,
               (
                   SELECT COUNT(*)
                   FROM test_run tr2
                   WHERE tr2.test_case_id = tr.test_case_id AND tr2.id <= tr.id
               ) AS run_number
        FROM test_run tr
        JOIN test_case tc ON tc.id = tr.test_case_id
        WHERE tc.project_id = ? AND tr.game_session_key = ?
        ORDER BY tr.test_case_id ASC, tr.id ASC;
        """,
        (pid, game.session_key),
    ).fetchall()
    if not matching_rows:
        return None

    same_case_hits = [dict(r) for r in matching_rows if int(r["test_case_id"]) == cid]
    cross_case_hits = [dict(r) for r in matching_rows if int(r["test_case_id"]) != cid]

    cases_by_id, setting_labels, _ = _load_project_case_meta_conn(conn, pid)
    all_cases = list(cases_by_id.values())
    for c in all_cases:
        c["case_label"] = format_queue_step_label(
            c,
            all_cases,
            group_by_factors=group_factors,
            setting_labels=setting_labels,
            include_case_id=True,
            include_app_if_multi=True,
        )

    proc_desc = f"{game.exe} · PID {game.pid} · started {game.start_time_str}"

    if same_case_hits:
        r_nums = ", ".join(f"Run #{int(h['run_number'])}" for h in same_case_hits)
        c_lbl = (cases_by_id.get(cid) or {}).get("case_label") or f"Case #{cid}"
        return SessionConflict(
            kind="same_case",
            project_id=pid,
            test_case_id=cid,
            process=game,
            scaler=snap.scaler,
            colliding_runs=tuple(same_case_hits),
            colliding_case_names=(c_lbl,),
            summary=f"Game launch already captured in {c_lbl} ({r_nums})",
            detail=(
                f"Detected running process {proc_desc}, which already recorded {r_nums} in {c_lbl}. "
                "Restart the game before capturing to ensure independent runs."
            ),
        )

    if restart_mode != "off" and cross_case_hits:
        target_meta = cases_by_id.get(cid)
        filtered_hits: list[dict[str, Any]] = []
        boundary_notes: list[str] = []
        if restart_mode == "group_change":
            if not group_factors:
                return None
            for h in cross_case_hits:
                other_cid = int(h["test_case_id"])
                tr = compute_step_transition(
                    cases_by_id.get(other_cid),
                    target_meta,
                    group_factors,
                    setting_labels=setting_labels,
                )
                if tr.is_group_boundary:
                    filtered_hits.append(h)
                    if tr.label and tr.label not in boundary_notes:
                        boundary_notes.append(tr.label)
        else:
            filtered_hits = cross_case_hits

        if not filtered_hits:
            return None

        by_other: dict[int, list[int]] = defaultdict(list)
        for h in filtered_hits:
            by_other[int(h["test_case_id"])].append(int(h["run_number"]))
        other_names = tuple(
            (cases_by_id.get(ocid) or {}).get("case_label") or f"Case #{ocid}"
            for ocid in sorted(by_other)
        )
        parts = [
            f"{(cases_by_id.get(ocid) or {}).get('case_label') or f'Case #{ocid}'} "
            f"({', '.join(f'Run #{n}' for n in nums)})"
            for ocid, nums in sorted(by_other.items())
        ]
        if boundary_notes:
            delta_txt = "; ".join(boundary_notes)
            summary = f"Group boundary crossed ({delta_txt}) — game launch shared with {', '.join(other_names)}"
            detail = (
                f"Detected running process {proc_desc}, which was already used for {'; '.join(parts)}. "
                f"Setup change required ({delta_txt}). Restart the game before switching groups."
            )
        else:
            summary = f"Game launch already used by {', '.join(other_names)}"
            detail = (
                f"Detected running process {proc_desc}, which was already used for {'; '.join(parts)}. "
                "Restart the game before switching test cases to avoid sticky in-menu or frame-gen state."
            )
        return SessionConflict(
            kind="cross_case",
            project_id=pid,
            test_case_id=cid,
            process=game,
            scaler=snap.scaler,
            colliding_runs=tuple(filtered_hits),
            colliding_case_names=other_names,
            summary=summary,
            detail=detail,
        )

    return None
