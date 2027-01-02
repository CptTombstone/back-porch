from __future__ import annotations

import json
from typing import Any, Callable

from analysis.environment import format_system_profile_label
from capture.hw_snapshot import (
    COMPONENT_DOMAIN_LABELS,
    COMPONENT_DOMAIN_ORDER,
    COMPONENT_DOMAIN_SHORT,
    format_component_profile_badge,
)
from analysis.settings import (
    _ACRONYM_TOKENS as _SHARED_SETTING_ACRONYMS,
    diff_case_settings,
    format_model_preset,
    format_preset_variant_clause,
    format_render_scale_pct,
    format_scaling_clause,
    format_setting_token,
    is_reconstruction_tech,
    parse_json_dict,
    resolve_effective_settings,
)


_STIMULUS_LABELS: dict[str, str] = {
    "CLICK": "Click",
    "MOUSE_MOVE": "Mouse Move",
    "HOLD_CLICK": "Hold Click",
    "KEY_PRESS": "Key Press",
    "GAMEPAD": "Gamepad",
    "AUDIO": "Audio",
}

VSYNC_LABELS: dict[str, str] = {
    "OFF": "V-Sync OFF",
    "DOUBLE_BUFFER": "V-Sync Double",
    "TRIPLE_BUFFER": "V-Sync Triple",
    "MAILBOX": "V-Sync Mailbox",
}

VSYNC_PROVIDER_LABELS: dict[str, str] = {
    "APP": "In-Game",
    "DRIVER": "Driver",
    "RTSS": "RTSS",
    "SPECIALK": "SpecialK",
}


def format_vsync_label(condition: Any, provider: Any = None) -> str:
    """Canonical human-readable V-Sync label shared by Queue/Protocol and Workbench."""
    vs_raw = str(condition or "").strip().upper()
    if not vs_raw:
        return ""
    vs_lbl = VSYNC_LABELS.get(vs_raw, f"V-Sync {vs_raw}")
    prov = str(provider or "").strip().upper()
    if vs_raw != "OFF" and prov:
        vs_lbl = f"{vs_lbl} ({VSYNC_PROVIDER_LABELS.get(prov, prov)})"
    return vs_lbl

_SETTING_ACRONYMS: dict[str, str] = {
    **_SHARED_SETTING_ACRONYMS,
    "dof": "DOF",
}

_COMPACT_SETTING_VALUES: dict[str, str] = {
    "borderlesswindowed": "Borderless",
    "borderless windowed": "Borderless",
    "borderless_windowed": "Borderless",
    "windowedfullscreen": "Borderless",
    "windowed fullscreen": "Borderless",
    "fullscreenwindowed": "Borderless",
    "fullscreen windowed": "Borderless",
    "exclusivefullscreen": "Fullscreen",
    "exclusive fullscreen": "Fullscreen",
    "enabled": "On",
    "disabled": "Off",
}


def parse_extra(raw: Any) -> dict[str, Any]:
    return parse_json_dict(raw)


def is_lsfg_tech(tech: str | None) -> bool:
    return str(tech or "").strip().upper() == "LSFG"


def stimulus_label(stimulus: str | None, action: str | None = None) -> str:
    if action and str(action).strip():
        return str(action).strip()
    if stimulus is None or not str(stimulus).strip():
        return ""
    return _STIMULUS_LABELS.get(str(stimulus).strip().upper(), str(stimulus).strip())


def fg_factor_label(
    mode: str | None,
    multiplier: Any = None,
    target_fps: Any = None,
    *,
    adaptive_prefix: str = "Adaptive ",
) -> str:
    m = str(mode or "").upper()
    if m == "FIXED" and multiplier:
        return f"X{float(multiplier):g}"
    if m == "ADAPTIVE" and target_fps:
        return f"{adaptive_prefix}{target_fps}"
    if m == "WARP_ONLY":
        return "Warp"
    if m == "WARP_EXTRA_FRAMES":
        return f"Warp X{float(multiplier):g}" if multiplier else "Warp+FG"
    if m == "BOOST":
        return "On+Boost"
    if m == "ON":
        return ""
    return str(mode or "")


def fg_version_parts(
    tech: str | None,
    app_ver: str | None,
    model_ver: str | None,
    *,
    sep: str = " ",
) -> tuple[str | None, str | None]:
    lsfg = is_lsfg_tech(tech)
    app_lbl = (f"LS{sep}{str(app_ver).strip()}" if lsfg else str(app_ver).strip()) if app_ver else None
    model_lbl = (f"LSFG{sep}{str(model_ver).strip()}" if lsfg else str(model_ver).strip()) if model_ver else None
    return app_lbl, model_lbl


def format_cap(
    cap: Any,
    provider: str | None = None,
    *,
    prefix: str = "Cap ",
    suffix: str = "",
    parens: bool = True,
) -> str:
    if cap in (None, ""):
        return ""
    try:
        cap_int = int(float(cap))
    except (TypeError, ValueError):
        return ""
    if cap_int <= 0:
        return "Uncapped"
    prov_txt = (f" ({provider})" if parens else f" {provider}") if provider else ""
    return f"{prefix}{cap_int}{suffix}{prov_txt}"


def format_quality_preset(raw: str | None) -> str | None:
    """Format a stage quality_preset for display (e.g. single-letter DLSS preset 'C' -> 'Preset C')."""
    return format_model_preset(raw)


def short_present_mode(mode: str | None) -> str:
    """Return a concise PresentMon present-mode label shared by Workbench and Native Overlay."""
    s = str(mode or "").strip()
    if not s:
        return ""
    low = s.lower()
    if "independent flip" in low:
        return "HW Indep. Flip"
    if "composed: flip" in low:
        return "Composed Flip"
    if "legacy flip" in low:
        return "HW Legacy Flip"
    if "copy with gpu gdi" in low:
        return "Copy GPU GDI"
    return s[:16]


def classify_present_mode(mode: str | None) -> dict[str, str]:
    """Classify a PresentMon PresentMode string into ``'ok'``, ``'warn'``, or ``'neutral'``.

    Returns ``{"status": "ok"|"warn"|"neutral", "short_label": str, "raw_mode": str}``.
    - ``ok``: hardware flip / MPO intact (Independent Flip, Legacy Flip).
    - ``warn``: DWM software composition or copy fallback (Composed: Flip, Composed: Copy*, Legacy Copy, etc.).
    - ``neutral``: None, empty, or Unknown.
    """
    raw = str(mode or "").strip()
    if not raw or raw.lower() == "unknown":
        return {"status": "neutral", "short_label": "Unknown" if raw else "", "raw_mode": raw}

    low = raw.lower()
    # Check copy fallbacks BEFORE hardware checks so "Hardware: Legacy Copy to Front Buffer" is flagged as warn
    if "copy" in low:
        if "composed" in low:
            return {"status": "warn", "short_label": "Composed: Copy", "raw_mode": raw}
        if "legacy" in low:
            return {"status": "warn", "short_label": "Legacy Copy", "raw_mode": raw}
        return {"status": "warn", "short_label": raw[:20], "raw_mode": raw}

    if "hardware" in low and "independent flip" in low:
        return {"status": "ok", "short_label": "HW Indep. Flip", "raw_mode": raw}
    if "hardware" in low and "legacy flip" in low:
        return {"status": "ok", "short_label": "HW Legacy Flip", "raw_mode": raw}
    if "hardware" in low and "flip" in low:
        return {"status": "ok", "short_label": "HW Flip", "raw_mode": raw}

    if "composed" in low:
        if "flip" in low:
            return {"status": "warn", "short_label": "Composed: Flip", "raw_mode": raw}
        if "atlas" in low:
            return {"status": "warn", "short_label": "Composed: Atlas", "raw_mode": raw}
        return {"status": "warn", "short_label": raw[:20], "raw_mode": raw}

    return {"status": "neutral", "short_label": raw[:16], "raw_mode": raw}


def evaluate_run_present_mode(
    dominant_mode: str | None,
    present_mode_counts: dict[str, int] | None = None,
    *,
    mixed_warn_threshold: float = 0.05,
) -> dict[str, Any]:
    """Evaluate dominant + per-frame PresentMode counts for hardware-flip vs. MPO fallback.

    Flags ``status = 'warn'`` if either the dominant mode is ``'warn'`` OR more than
    ``mixed_warn_threshold`` (default 5%) of valid frames fell back out of hardware flip.
    """
    dom_cls = classify_present_mode(dominant_mode)
    counts = present_mode_counts or {}

    valid_frames = 0
    non_hw_frames = 0
    top_warn_mode: str | None = None
    top_warn_cnt = 0

    for raw_m, raw_cnt in counts.items():
        try:
            cnt = int(raw_cnt)
        except (TypeError, ValueError):
            continue
        if cnt <= 0:
            continue
        c = classify_present_mode(raw_m)
        if c["status"] == "ok":
            valid_frames += cnt
        elif c["status"] == "warn":
            valid_frames += cnt
            non_hw_frames += cnt
            if cnt > top_warn_cnt:
                top_warn_cnt = cnt
                top_warn_mode = raw_m

    fallback_ratio = (non_hw_frames / float(valid_frames)) if valid_frames > 0 else 0.0
    is_mixed_fallback = (valid_frames > 0) and (fallback_ratio > float(mixed_warn_threshold))

    if dom_cls["status"] == "warn":
        lbl = dom_cls["short_label"] or "Composed"
        return {
            "status": "warn",
            "short_label": lbl,
            "fallback_ratio": fallback_ratio,
            "warning_text": f"MPO FALLBACK: {lbl} — check bpc / background apps",
        }

    if is_mixed_fallback:
        pct = max(1, int(round(fallback_ratio * 100.0)))
        warn_cls = classify_present_mode(top_warn_mode) if top_warn_mode else {"short_label": "Composed"}
        warn_tag = "Copy" if "Copy" in warn_cls["short_label"] else "Composed"
        return {
            "status": "warn",
            "short_label": f"Mixed ({pct}%)",
            "fallback_ratio": fallback_ratio,
            "warning_text": f"MPO FALLBACK: Mixed MPO ({pct}% {warn_tag}) — check bpc / background apps",
        }

    return {
        "status": dom_cls["status"],
        "short_label": dom_cls["short_label"],
        "fallback_ratio": fallback_ratio,
        "warning_text": None,
    }


def format_setting_key(key: str) -> str:
    """Convert snake_case setting keys into clean human-readable labels."""
    words = [w for w in str(key).strip().replace("-", "_").split("_") if w]
    out: list[str] = []
    for w in words:
        lw = w.lower()
        out.append(_SETTING_ACRONYMS.get(lw, w.capitalize()))
    return " ".join(out)


def format_app_setting_entry(key: str, raw_val: Any) -> str | None:
    """Format one shared Application.settings_json scalar entry into a concise display token."""
    if isinstance(raw_val, (dict, list)) or raw_val is None:
        return None
    if isinstance(raw_val, bool):
        return format_setting_key(key) if raw_val else None

    v_str = str(raw_val).strip()
    if not v_str or v_str[0] in ("{", "["):
        return None
    low = v_str.lower()
    if low == "true":
        return format_setting_key(key)
    if low == "false":
        return None
    v_str = _COMPACT_SETTING_VALUES.get(low, v_str)
    if len(v_str) > 36:
        v_str = v_str[:33] + "..."
    return f"{format_setting_key(key)}: {v_str}"


def is_warp_tech(tech: dict[str, Any] | None) -> bool:
    """Return True if a technology or pipeline stage uses reprojection / Frame Warp."""
    if not tech:
        return False
    mech = str(tech.get("mechanism") or "").upper()
    name = str(tech.get("technology_name") or tech.get("name") or "").upper()
    return mech == "REPROJECTION_WARP" or "WARP" in name or "REFLEX 2" in name


def fg_stages_for_case(tc: dict[str, Any]) -> list[dict[str, Any]]:
    """Return frame-generating / warp pipeline stages for a test case."""
    return [s for s in (tc.get("tech_stack") or []) if s.get("generates_frames")]


def reconstruction_stages_for_case(tc: dict[str, Any]) -> list[dict[str, Any]]:
    """Return reconstruction (super-resolution / ray-reconstruction) pipeline stages for a test case."""
    return [s for s in (tc.get("tech_stack") or []) if is_reconstruction_tech(s)]


def upscaling_stages_for_case(tc: dict[str, Any]) -> list[dict[str, Any]]:
    """Backward-compatible alias returning unified `reconstruction` pipeline stages."""
    return reconstruction_stages_for_case(tc)


def denoiser_stages_for_case(tc: dict[str, Any]) -> list[dict[str, Any]]:
    """Return non-reconstruction denoiser stages (empty for unified reconstruction stages like DLSS-RR)."""
    return [
        s
        for s in (tc.get("tech_stack") or [])
        if s.get("denoises_frames") and not is_reconstruction_tech(s)
    ]


def lat_stages_for_case(tc: dict[str, Any]) -> list[dict[str, Any]]:
    """Return latency-reduction (non-frame-generating, non-reconstruction) pipeline stages for a test case."""
    return [
        s
        for s in (tc.get("tech_stack") or [])
        if s.get("reduces_latency")
        and not s.get("generates_frames")
        and not is_reconstruction_tech(s)
    ]


def format_extra_param_token(key: str, value: Any, *, max_len: int = 24) -> str | None:
    """Format a single extra_params `(key, value)` pair as a compact canonical display token."""
    if value in (None, ""):
        return None
    if key == "capture_api":
        s = str(value).strip().upper()
        return s or None
    if key == "queue_target":
        return f"QT={value}"
    if key == "flow_scale":
        fs = str(value).strip().rstrip("%").strip()
        return f"FS={fs}%" if fs else None
    if key == "render_scale_pct":
        rs = str(value).strip().rstrip("%").strip()
        return f"{rs}%" if rs else None
    if key == "model_preset":
        mp = str(value).strip()
        return mp or None
    if key == "draw_ahead":
        return f"DA={value}"
    if key == "input_delay":
        return f"ID={value}ms"
    if key == "warp_generated_frames":
        return f"WarpFG={value}"
    v_txt = str(value)
    if max_len > 3 and len(v_txt) > max_len:
        v_txt = v_txt[: max_len - 3] + "..."
    return f"{key}={v_txt}"


def fg_stages_or_fallback(tc: dict[str, Any]) -> list[dict[str, Any]]:
    """Return FG/warp stages from tech_stack, falling back to flat fg_* fields when absent."""
    stages = fg_stages_for_case(tc)
    if stages:
        return stages
    if tc.get("fg_technology"):
        return [
            {
                "technology_name": tc.get("fg_technology"),
                "mode": tc.get("fg_mode"),
                "multiplier": tc.get("fg_multiplier"),
                "target_fps": tc.get("fg_target_fps"),
                "app_version": tc.get("fg_app_version"),
                "model_version": tc.get("fg_model_version"),
                "quality_preset": tc.get("fg_quality_preset"),
                "extra_params": tc.get("fg_extra_params"),
                "generates_frames": 1,
            }
        ]
    return []


def all_stages_for_case(tc: dict[str, Any]) -> list[dict[str, Any]]:
    """Return all active Upscaling, Denoiser, FG/warp, and Latency-reduction stages for a test case."""
    ups = upscaling_stages_for_case(tc)
    den = denoiser_stages_for_case(tc)
    fg = fg_stages_or_fallback(tc)
    lat = lat_stages_for_case(tc)
    stages = [*ups, *den, *fg, *lat]
    if not lat and tc.get("tested_latency_reduction_tech"):
        for part in str(tc["tested_latency_reduction_tech"]).split(" + "):
            tok = part.strip()
            if tok:
                stages.append({"technology_name": tok, "mode": "ON", "reduces_latency": 1, "generates_frames": 0})
    return stages


def tech_role_for_stage(stage: dict[str, Any] | None) -> str:
    """Return canonical pipeline role: 'baseline', 'warp', 'fg', 'upscaling', 'denoiser', or 'latency'."""
    if not stage:
        return "baseline"
    if is_warp_tech(stage):
        return "warp"
    if stage.get("generates_frames"):
        return "fg"
    if is_reconstruction_tech(stage):
        return "denoiser" if stage.get("denoises_frames") else "upscaling"
    if stage.get("reduces_latency"):
        return "latency"
    return "fg"


def stage_version_key(stage: dict[str, Any]) -> str:
    """Return a canonical, deterministic version/preset/arch/instruction identifier for HSL shading (never row index)."""
    app_v = str(stage.get("app_version") or "").strip()
    model_v = str(stage.get("model_version") or "").strip()
    m_preset = format_model_preset(stage.get("model_preset")) or ""
    m_variant = str(stage.get("model_variant") or "").strip()
    instr = str(stage.get("instruction") or "").strip()

    ver_part = f"{app_v}/{model_v}" if (app_v and model_v) else (app_v or model_v)
    if m_preset or m_variant or instr:
        parts = [p for p in (ver_part, m_preset, m_variant, instr) if p]
        return "|".join(parts)
    return ver_part


def short_tech_pill_name(tech_name: str | None) -> str:
    """Return a concise technology prefix for pills (e.g. 'Reflex 2', 'DLSS-SR', 'DLSS-RR', 'FSR', 'XeSS')."""
    raw = str(tech_name or "").strip()
    if not raw:
        return "Tech"
    up = raw.upper()
    if "REFLEX 2" in up:
        return "Reflex 2"
    if up == "LSFG":
        return "LSFG"
    if up == "DLSS SUPER RESOLUTION":
        return "DLSS-SR"
    if up == "DLSS RAY RECONSTRUCTION":
        return "DLSS-RR"
    if up == "AMD FSR":
        return "FSR"
    if up == "INTEL XESS":
        return "XeSS"
    if up == "UNREAL TSR":
        return "TSR"
    return raw


def _stage_scaling_parts(stage: dict[str, Any]) -> tuple[str | None, float | None]:
    sm = str(stage.get("scaling_mode") or "").strip() or None
    if not sm:
        qp = str(stage.get("quality_preset") or "").strip()
        if qp:
            sm = qp
    rs_raw = stage.get("render_scale_pct")
    rs: float | None = None
    if rs_raw not in (None, ""):
        try:
            rs = float(rs_raw)
        except (TypeError, ValueError):
            rs = None
    if rs is None:
        ex = scalar_extra_params(stage.get("extra_params"))
        if ex.get("render_scale_pct"):
            try:
                rs = float(str(ex["render_scale_pct"]).rstrip("%").strip())
            except (TypeError, ValueError):
                rs = None
    return sm, rs


def _stage_preset_variant_parts(stage: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    mp = format_model_preset(stage.get("model_preset"))
    mv = str(stage.get("model_variant") or "").strip() or None
    instr = str(stage.get("instruction") or "").strip() or None
    if not mv or not instr:
        ex = scalar_extra_params(stage.get("extra_params"))
        if not mv and ex.get("model_variant"):
            mv = str(ex["model_variant"]).strip()
        elif not mv and ex.get("model_preset") and not mp:
            mv = str(ex["model_preset"]).strip()
        if not instr and ex.get("instruction"):
            instr = str(ex["instruction"]).strip()
    return mp, mv, instr


def format_upscaling_stage_label(
    stage: dict[str, Any],
    *,
    invariants: dict[str, Any] | None = None,
    common_set: set[str] | None = None,
) -> str:
    """Format a reconstruction stage label, collapsing any shared sub-attributes in `invariants` or `common_set`."""
    short = short_tech_pill_name(stage.get("technology_name"))
    mod_ver = str(stage.get("model_version") or "").strip() or None
    sm, rs = _stage_scaling_parts(stage)
    mp, mv, instr = _stage_preset_variant_parts(stage)
    sc_txt = format_scaling_clause(sm, rs)
    pv_txt = format_preset_variant_clause(mp, mv, instr)

    rec_inv = (invariants or {}).get("reconstruction_invariants") if invariants is not None else None
    cset = common_set or set()
    has_cset_recon = bool(
        cset
        & {
            "recon_tech",
            "recon_model_version",
            "recon_scaling",
            "recon_model_preset",
            "recon_model_variant",
            "recon_instruction",
        }
    )
    if not rec_inv and not has_cset_recon:
        head = f"{short} {mod_ver}".strip() if mod_ver else short
        bits = [head]
        if sc_txt and sc_txt.lower() != short.lower():
            bits.append(sc_txt)
        if pv_txt:
            bits.append(pv_txt)
        return " ".join(bits)

    const_tech = bool(rec_inv.get("const_tech")) if rec_inv else ("recon_tech" in cset)
    const_ver = bool(rec_inv.get("const_model_version")) if rec_inv else ("recon_model_version" in cset)
    const_scaling = bool(rec_inv.get("const_scaling")) if rec_inv else ("recon_scaling" in cset)
    const_preset = bool(rec_inv.get("const_model_preset")) if rec_inv else ("recon_model_preset" in cset)
    const_variant = bool(rec_inv.get("const_model_variant")) if rec_inv else ("recon_model_variant" in cset)
    const_instr = bool(rec_inv.get("const_instruction")) if rec_inv else ("recon_instruction" in cset)

    # Case 1: All cases share the SAME reconstruction technology (e.g. scaling sweep or preset sweep on DLSS-SR)
    if const_tech:
        parts: list[str] = []
        if mod_ver and not const_ver:
            parts.append(f"Model {mod_ver}")
        if sc_txt and not const_scaling:
            parts.append(sc_txt)
        if not (const_preset and const_variant and const_instr):
            show_mp = mp if not const_preset else None
            show_mv = mv if (not const_variant or show_mp) else None
            show_ins = instr if not const_instr else None
            rem_pv = format_preset_variant_clause(show_mp, show_mv, show_ins)
            if rem_pv:
                parts.append(rem_pv)
        return " ".join(parts) if parts else (sc_txt or short)

    # Case 2: Multiple reconstruction technologies in the group (e.g. DLSS-SR vs DLSS-RR vs FSR vs XeSS)
    t_key = str(stage.get("technology_name") or "").strip().upper()
    t_inv = (invariants or {}).get("tech_invariants", {}).get(t_key, {}) if invariants is not None else {}
    t_multi_ver = len({
        str(v).split("|")[0]
        for v in (t_inv.get("distinct_versions") or [])
        if str(v).split("|")[0]
    }) > 1

    show_ver = bool(mod_ver) and (not const_ver) and ((not mp) or t_multi_ver)
    head = f"{short} {mod_ver}".strip() if show_ver else short

    show_mv = mv if not const_variant else None
    show_ins = instr if not const_instr else None
    meta_no_preset = " ".join(p for p in (show_mv, show_ins) if p)

    if not mp and meta_no_preset:
        head = f"{head} ({meta_no_preset})"
        pv_rem = None
    elif mp:
        pv_rem = format_preset_variant_clause(
            mp if not const_preset else None,
            mv if (not const_variant or not const_preset) else None,
            instr if not const_instr else None,
        )
    else:
        pv_rem = None

    bits = [head]
    if sc_txt and not const_scaling:
        bits.append(sc_txt)
    if pv_rem:
        bits.append(pv_rem)
    return " ".join(bits)


def scalar_extra_params(raw_extra: Any) -> dict[str, str]:
    """Extract flat scalar extra_params strings (omitting nested JSON blobs and nulls)."""
    ex = parse_extra(raw_extra)
    out: dict[str, str] = {}
    for k, v in ex.items():
        if v in (None, "") or isinstance(v, (dict, list)):
            continue
        v_str = str(v).strip()
        if not v_str or v_str[0] in ("{", "["):
            continue
        out[k] = v_str.upper() if k == "capture_api" else v_str
    return out


def collect_common_props(
    cases: list[dict[str, Any]],
    specs: list[tuple[str, str | None, Callable[[dict[str, Any]], str | None]]],
) -> tuple[set[str], list[str]]:
    if not cases:
        return set(), []
    common_set: set[str] = set()
    labels: list[str] = []
    for key, label, getter in specs:
        vals = [getter(tc) for tc in cases]
        non_null = [v for v in vals if v is not None]
        if len(non_null) == len(cases) and len(set(non_null)) == 1:
            val = non_null[0]
            common_set.add(key)
            labels.append(f"{label}: {val}" if label else val)
    return common_set, labels


def analyze_case_invariants(
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]] | None = None,
    *,
    group_by: str = "app-cap-tech",
    setting_defs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Single source of truth for case-invariant analysis across Workbench and Chart Studio.

    Detects constant vs. varying attributes across ``cases``:
    - Project / workload invariants (App, Application Version, Upscaling/Denoiser, Display/Res/Hz,
      V-Sync, VRR, Cap, Lat-Tech, Input Stimulus, System Profile, OS, and effective settings
      resolved via ``preset.settings | case.setting_overrides``).
    - Per-technology invariants (``app_version``, ``model_version``, ``quality_preset``,
      scalar ``extra_params``, and ``distinct_versions`` for version-keyed shading).
    """
    if not cases:
        return {
            "common_set": set(),
            "project_common_set": set(),
            "project_labels": [],
            "fg_common_set": set(),
            "fg_pills": [],
            "tech_invariants": {},
            "common_stimulus": None,
            "common_stimulus_code": None,
            "common_gpu_driver": None,
            "gpu_driver_varies": False,
            "common_hw_tuning": None,
            "hw_tuning_varies": False,
            "common_app_version": None,
            "app_version_varies": False,
            "common_scene": None,
            "scene_varies": False,
            "common_upscaling": None,
            "upscaling_varies": False,
            "common_denoiser": None,
            "denoiser_varies": False,
            "reconstruction_invariants": None,
            "settings_diff": {
                "effective_by_case": {},
                "common_settings": {},
                "common_tokens": [],
                "varying_keys": [],
                "per_case_diff": {},
                "ordered_values_by_key": {},
                "defs_by_key": {},
            },
            "varying_setting_keys": [],
            "case_setting_diffs": {},
            "summary_items": [],
            "group_header": {
                "header_bits": [],
                "core_constants": [],
                "system": None,
                "os": None,
                "app_settings": [],
            },
        }

    refs = ref_data or {}
    eff_setting_defs = setting_defs if setting_defs is not None else refs.get("application_setting_defs")
    sys_by_id = {s["id"]: s for s in refs.get("system_profiles", [])}
    os_by_id = {o["id"]: o for o in refs.get("operating_systems", [])}

    def _shared(getter: Callable[[dict[str, Any]], str | None]) -> str | None:
        vals = [getter(tc) for tc in cases]
        non_null = [v for v in vals if v is not None]
        if len(non_null) == len(cases) and len(set(non_null)) == 1:
            return non_null[0]
        return None

    def _display_hz(tc: dict[str, Any]) -> str:
        res = (
            f"{tc['tested_resolution_w']}x{tc['tested_resolution_h']} "
            if tc.get("tested_resolution_w") and tc.get("tested_resolution_h")
            else ""
        )
        hz = f"{tc['tested_refresh_rate_hz']:g}Hz" if tc.get("tested_refresh_rate_hz") is not None else ""
        return f"{tc.get('display_model') or ''} · {res}{hz}".strip(" ·")

    def _vsync(tc: dict[str, Any]) -> str | None:
        cond = tc.get("tested_v_sync_condition")
        if not cond:
            return None
        prov = tc.get("tested_v_sync_provider")
        return f"{cond} ({prov})" if (prov and cond != "OFF") else str(cond)

    def _sys(tc: dict[str, Any]) -> str | None:
        s = sys_by_id.get(tc.get("system_profile_id"))
        return format_system_profile_label(s) or None if s else None

    def _gpu_drv(tc: dict[str, Any]) -> str | None:
        v = str(tc.get("gpu_driver_version") or "").strip()
        return v or None

    def _domain_profile_badge(tc: dict[str, Any], dom: str) -> str | None:
        badges = tc.get("component_profile_badges")
        if isinstance(badges, dict) and str(badges.get(dom) or "").strip():
            return str(badges[dom]).strip()
        cps = tc.get("component_profiles")
        if isinstance(cps, dict) and isinstance(cps.get(dom), dict):
            return format_component_profile_badge(cps[dom], domain=dom) or None
        return None

    def _os(tc: dict[str, Any]) -> str | None:
        o = os_by_id.get(tc.get("operating_system_id"))
        return " ".join(p for p in (o.get("type"), o.get("distro"), o.get("version")) if p) if o else None

    def _app_ver(tc: dict[str, Any]) -> str | None:
        v = str(tc.get("app_version_label") or tc.get("app_version") or "").strip()
        return v or None

    def _app_preset(tc: dict[str, Any]) -> str | None:
        v = str(tc.get("app_preset_name") or tc.get("preset_name") or "").strip()
        return v or None

    def _base_app(tc: dict[str, Any]) -> str | None:
        title = str(tc.get("app_title") or "").strip()
        if title:
            return title
        tested = str(tc.get("tested_app") or "").strip()
        preset = _app_preset(tc)
        if tested and preset and tested.endswith(f" ({preset})"):
            return tested[: -(len(preset) + 3)].strip() or tested
        return tested or None

    def _scene_name(tc: dict[str, Any]) -> str | None:
        v = str(tc.get("scene_name") or "").strip()
        return v or None

    def _upscaling_summary(tc: dict[str, Any]) -> str | None:
        ups = upscaling_stages_for_case(tc)
        if not ups:
            return None
        return " + ".join(format_upscaling_stage_label(s) for s in ups)

    def _denoiser_summary(tc: dict[str, Any]) -> str | None:
        dens = denoiser_stages_for_case(tc)
        if not dens:
            return None
        return " + ".join(format_upscaling_stage_label(s) for s in dens)

    proj_specs: list[tuple[str, str | None, Callable[[dict[str, Any]], str | None]]] = [
        ("tested_app", "App", lambda tc: str(tc["tested_app"]) if tc.get("tested_app") else None),
        ("app_version", "Version", lambda tc: f"v{v}" if (v := _app_ver(tc)) else None),
        ("scene_name", "Scene", _scene_name),
        ("display_hz", "Display", lambda tc: _display_hz(tc) or None),
        ("vsync", "V-Sync", _vsync),
        ("vrr", "VRR", lambda tc: ("ON" if tc.get("tested_vrr_condition") else "OFF") if "tested_vrr_condition" in tc else None),
        (
            "cap",
            "Cap",
            lambda tc: format_cap(
                tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"), prefix="", suffix=" FPS"
            )
            if "tested_framerate_cap" in tc
            else None,
        ),
        ("upscaling", "Upscaling", _upscaling_summary),
        ("denoiser", "Denoiser", _denoiser_summary),
        ("lat_tech", "Lat-Tech", lambda tc: tc.get("tested_latency_reduction_tech") or "None"),
        ("input_stimulus", "Input", lambda tc: stimulus_label(tc.get("input_stimulus"), tc.get("input_action")) or None),
        ("sys_profile", "System", _sys),
        ("mb_profile", "MB", lambda tc: _domain_profile_badge(tc, "motherboard")),
        ("ram_profile", "RAM", lambda tc: _domain_profile_badge(tc, "ram")),
        ("cpu_profile", "CPU", lambda tc: _domain_profile_badge(tc, "cpu")),
        ("gpu_profile", "GPU", lambda tc: _domain_profile_badge(tc, "gpu")),
        ("gpu_driver", "Driver", _gpu_drv),
        ("os", "OS", _os),
    ]
    project_common_set, project_labels = collect_common_props(cases, proj_specs)

    app_ver_vals = [_app_ver(tc) for tc in cases]
    common_app_version = app_ver_vals[0] if (all(app_ver_vals) and len(set(app_ver_vals)) == 1) else None
    app_version_varies = len(set(app_ver_vals)) > 1

    preset_vals = [_app_preset(tc) for tc in cases]
    common_preset = preset_vals[0] if (all(preset_vals) and len(set(preset_vals)) == 1) else None
    preset_varies = len({v or "" for v in preset_vals}) > 1

    scene_vals = [_scene_name(tc) for tc in cases]
    common_scene = scene_vals[0] if (all(scene_vals) and len(set(scene_vals)) == 1) else None
    scene_varies = len(set(scene_vals)) > 1

    ups_vals = [_upscaling_summary(tc) for tc in cases]
    common_upscaling = ups_vals[0] if (all(ups_vals) and len(set(ups_vals)) == 1) else None
    upscaling_varies = len(set(ups_vals)) > 1

    # Granular Reconstruction sub-attribute invariant analysis
    rec_stages_per_case = [reconstruction_stages_for_case(tc) for tc in cases]
    reconstruction_invariants: dict[str, Any] | None = None
    if all(len(st_list) == 1 for st_list in rec_stages_per_case):
        recs = [st_list[0] for st_list in rec_stages_per_case]
        r_techs = [str(s.get("technology_name") or "").strip() for s in recs]
        r_vers = [str(s.get("model_version") or "").strip() or None for s in recs]
        r_scalings = [_stage_scaling_parts(s) for s in recs]
        r_pvs = [_stage_preset_variant_parts(s) for s in recs]

        const_tech_val = r_techs[0] if (all(r_techs) and len(set(r_techs)) == 1) else None
        const_ver_val = r_vers[0] if (all(r_vers) and len(set(r_vers)) == 1) else None
        r_sm_vals = [sm for sm, _ in r_scalings]
        r_rs_vals = [round(rs, 3) if rs is not None else None for _, rs in r_scalings]
        const_sm_val = r_sm_vals[0] if (all(r_sm_vals) and len(set(r_sm_vals)) == 1) else None
        const_rs_val = r_rs_vals[0] if (all(v is not None for v in r_rs_vals) and len(set(r_rs_vals)) == 1) else None
        const_scaling_txt = format_scaling_clause(const_sm_val, const_rs_val) if (const_sm_val or const_rs_val is not None) else None
        const_scaling = bool(const_scaling_txt) and (len({format_scaling_clause(sm, rs) for sm, rs in r_scalings}) == 1)

        r_mp_vals = [mp for mp, _, _ in r_pvs]
        r_mv_vals = [mv for _, mv, _ in r_pvs]
        r_ins_vals = [ins for _, _, ins in r_pvs]
        const_mp_val = r_mp_vals[0] if (all(r_mp_vals) and len(set(r_mp_vals)) == 1) else None
        const_mv_val = r_mv_vals[0] if (all(r_mv_vals) and len(set(r_mv_vals)) == 1) else None
        const_ins_val = r_ins_vals[0] if (all(r_ins_vals) and len(set(r_ins_vals)) == 1) else None

        # Build concise group header summary of ONLY shared reconstruction sub-attributes
        rec_hdr_bits: list[str] = []
        if const_tech_val:
            st_short = short_tech_pill_name(const_tech_val)
            rec_hdr_bits.append(f"{st_short} {const_ver_val}".strip() if const_ver_val else st_short)
        elif const_ver_val:
            rec_hdr_bits.append(f"Model {const_ver_val}")
        if const_scaling and const_scaling_txt:
            rec_hdr_bits.append(const_scaling_txt)
        const_pv_txt = format_preset_variant_clause(const_mp_val, const_mv_val, const_ins_val)
        if const_pv_txt:
            rec_hdr_bits.append(const_pv_txt)

        reconstruction_invariants = {
            "all_identical": bool(common_upscaling),
            "const_tech": const_tech_val,
            "const_model_version": const_ver_val,
            "const_scaling_mode": const_sm_val,
            "const_render_scale_pct": const_rs_val,
            "const_scaling": const_scaling,
            "const_scaling_label": const_scaling_txt if const_scaling else None,
            "const_model_preset": const_mp_val,
            "const_model_variant": const_mv_val,
            "const_instruction": const_ins_val,
            "header_summary": " ".join(rec_hdr_bits) if rec_hdr_bits else None,
        }
        if const_scaling:
            project_common_set.add("recon_scaling")
        if const_tech_val:
            project_common_set.add("recon_tech")
        if const_ver_val:
            project_common_set.add("recon_model_version")
        if const_mp_val:
            project_common_set.add("recon_model_preset")
        if const_mv_val:
            project_common_set.add("recon_model_variant")
        if const_ins_val:
            project_common_set.add("recon_instruction")

    den_vals = [_denoiser_summary(tc) for tc in cases]
    common_denoiser = den_vals[0] if (all(den_vals) and len(set(den_vals)) == 1) else None
    denoiser_varies = len(set(den_vals)) > 1

    # Shared & varying effective settings (resolved via preset.settings | case.setting_overrides)
    settings_diff = diff_case_settings(cases, setting_defs=eff_setting_defs)
    app_settings_formatted: list[str] = []
    defs_by_key = settings_diff["defs_by_key"]
    for k, raw_val in settings_diff["common_settings"].items():
        if isinstance(raw_val, (dict, list)) or raw_val is None:
            continue
        v_str = str(raw_val).strip()
        if not v_str or v_str[0] in ("{", "["):
            continue
        v_disp = v_str[:33] + "..." if len(v_str) > 36 else v_str
        project_common_set.add(f"app_setting:{k}")
        project_labels.append(f"{k}: {v_disp}")
        if k in defs_by_key:
            app_settings_formatted.append(format_setting_token(k, raw_val, setting_def=defs_by_key[k]))
        else:
            fmt_tok = format_app_setting_entry(k, raw_val)
            if fmt_tok:
                app_settings_formatted.append(fmt_tok)

    # Input stimulus invariant (exact (code, label) match; omitted cleanly when NULL/empty)
    stim_pairs = [
        (
            str(tc.get("input_stimulus")).strip().upper() if tc.get("input_stimulus") not in (None, "") else None,
            stimulus_label(tc.get("input_stimulus"), tc.get("input_action")) or None,
        )
        for tc in cases
    ]
    if all(p[1] for p in stim_pairs) and len(set(stim_pairs)) == 1:
        common_stim_code: str | None = stim_pairs[0][0]
        common_stim_lbl: str | None = stim_pairs[0][1]
    else:
        common_stim_code = None
        common_stim_lbl = None

    drv_vals = [_gpu_drv(tc) for tc in cases]
    common_gpu_driver = drv_vals[0] if (all(drv_vals) and len(set(drv_vals)) == 1) else None
    gpu_driver_varies = len({v or "" for v in drv_vals}) > 1

    common_component_profiles: dict[str, str] = {}
    varying_component_domains: set[str] = set()
    for dom in COMPONENT_DOMAIN_ORDER:
        d_vals = [_domain_profile_badge(tc, dom) for tc in cases]
        if all(d_vals) and len(set(d_vals)) == 1 and d_vals[0]:
            common_component_profiles[dom] = d_vals[0]
        elif len({v or "" for v in d_vals}) > 1:
            varying_component_domains.add(dom)

    # Per-technology invariants across all active stages (FG + Warp + Latency)
    stages_by_tech: dict[str, list[dict[str, Any]]] = {}
    fg_stages_by_tech: dict[str, list[dict[str, Any]]] = {}
    for tc in cases:
        for st in all_stages_for_case(tc):
            t_name = str(st.get("technology_name") or "").strip()
            if not t_name:
                continue
            t_key = t_name.upper()
            stages_by_tech.setdefault(t_key, []).append(st)
            if st.get("generates_frames"):
                fg_stages_by_tech.setdefault(t_name, []).append(st)

    tech_invariants: dict[str, dict[str, Any]] = {}
    summary_items: list[dict[str, str]] = []

    for t_key, st_list in stages_by_tech.items():
        first = st_list[0]
        disp_name = str(first.get("technology_name") or t_key).strip()
        vendor = first.get("vendor")
        role = tech_role_for_stage(first)

        app_vals = [str(st.get("app_version") or "").strip() for st in st_list]
        const_app = app_vals[0] if (all(app_vals) and len(set(app_vals)) == 1) else None

        model_vals = [str(st.get("model_version") or "").strip() for st in st_list]
        const_model = model_vals[0] if (all(model_vals) and len(set(model_vals)) == 1) else None

        preset_vals = [format_quality_preset(st.get("quality_preset")) for st in st_list]
        const_preset = preset_vals[0] if (all(preset_vals) and len(set(preset_vals)) == 1) else None

        ex_dicts = [scalar_extra_params(st.get("extra_params")) for st in st_list]
        const_extra: dict[str, str] = {}
        if ex_dicts and all(ex_dicts):
            shared_ex_keys = sorted(set.intersection(*(set(d.keys()) for d in ex_dicts)))
            for k in shared_ex_keys:
                vals = {d[k] for d in ex_dicts}
                if len(vals) == 1:
                    const_extra[k] = next(iter(vals))

        # Distinct non-empty version keys (sorted deterministically, never by row index)
        distinct_versions = sorted({vk for st in st_list if (vk := stage_version_key(st))})

        tech_invariants[t_key] = {
            "display_name": disp_name,
            "vendor": vendor,
            "role": role,
            "app_version": const_app,
            "model_version": const_model,
            "quality_preset": const_preset,
            "extra_params": const_extra,
            "distinct_versions": distinct_versions,
            "has_multiple_versions": len(distinct_versions) >= 2,
        }

        summary_bits: list[str] = []
        app_lbl, model_lbl = fg_version_parts(disp_name, const_app, const_model, sep=" ")
        if app_lbl:
            summary_bits.append(app_lbl)
        if model_lbl:
            summary_bits.append(model_lbl)
        if const_preset:
            if summary_bits:
                summary_bits[-1] = f"{summary_bits[-1]} ({const_preset})"
            else:
                summary_bits.append(const_preset)
        for ex_k in ("capture_api", "queue_target", "flow_scale", "draw_ahead", "input_delay", "warp_generated_frames"):
            tok = format_extra_param_token(ex_k, const_extra.get(ex_k))
            if tok:
                summary_bits.append(tok)

        if summary_bits:
            summary_items.append(
                {
                    "tech_name": disp_name,
                    "role": role,
                    "vendor": str(vendor or ""),
                    "label": f"{short_tech_pill_name(disp_name)}: {' '.join(summary_bits)}",
                }
            )

    # Chart Studio FG common set & pills derived from the exact same tech_invariants
    fg_cases = [c for c in cases if fg_stages_or_fallback(c)]
    fg_common_set: set[str] = set()
    fg_pills: list[str] = []

    if fg_cases:
        hoisted_app_vals: set[str] = set()
        hoisted_model_vals: set[str] = set()
        hoisted_preset_vals: set[str] = set()
        all_have_app = True
        all_have_model = True
        all_have_preset = True

        for t_name in fg_stages_by_tech:
            inv = tech_invariants.get(t_name.upper(), {})
            short_name = short_tech_pill_name(t_name)
            lsfg = is_lsfg_tech(t_name)
            tech_pill_start = len(fg_pills)

            const_app = inv.get("app_version")
            if const_app:
                fg_common_set.add(f"tech_app_ver:{t_name}")
                hoisted_app_vals.add(const_app)
                fg_pills.append(f"LS: {const_app}" if lsfg else f"{short_name}: {const_app}")
            else:
                all_have_app = False

            const_model = inv.get("model_version")
            if const_model:
                fg_common_set.add(f"tech_model_ver:{t_name}")
                hoisted_model_vals.add(const_model)
                if lsfg:
                    fg_pills.append(f"LSFG: {const_model}")
                elif const_app:
                    fg_pills.append(f"{short_name} Model: {const_model}")
                else:
                    fg_pills.append(f"{short_name}: {const_model}")
            else:
                all_have_model = False

            const_preset = inv.get("quality_preset")
            if const_preset:
                fg_common_set.add(f"tech_preset:{t_name}")
                hoisted_preset_vals.add(const_preset)
                if len(fg_pills) > tech_pill_start:
                    fg_pills[-1] = f"{fg_pills[-1]} ({const_preset})"
                else:
                    fg_pills.append(f"{short_name}: {const_preset}")
            else:
                all_have_preset = False

        if fg_stages_by_tech and all_have_app and len(hoisted_app_vals) == 1:
            fg_common_set.add("fg_app_version")
        if fg_stages_by_tech and all_have_model and len(hoisted_model_vals) == 1:
            fg_common_set.add("fg_model_version")
        if fg_stages_by_tech and all_have_preset and len(hoisted_preset_vals) == 1:
            fg_common_set.add("fg_quality_preset")

        def _fg_ex(tc: dict[str, Any], key: str) -> Any:
            return parse_extra(tc.get("fg_extra_params")).get(key)

        ex_specs = [
            ("fg_capture_api", "Capture", lambda tc: format_extra_param_token("capture_api", _fg_ex(tc, "capture_api"))),
            ("fg_queue_target", None, lambda tc: format_extra_param_token("queue_target", _fg_ex(tc, "queue_target"))),
            ("fg_flow_scale", None, lambda tc: format_extra_param_token("flow_scale", _fg_ex(tc, "flow_scale"))),
            ("fg_draw_ahead", None, lambda tc: format_extra_param_token("draw_ahead", _fg_ex(tc, "draw_ahead"))),
            ("fg_input_delay", None, lambda tc: format_extra_param_token("input_delay", _fg_ex(tc, "input_delay"))),
            (
                "fg_warp_generated_frames",
                None,
                lambda tc: format_extra_param_token("warp_generated_frames", _fg_ex(tc, "warp_generated_frames")),
            ),
        ]
        ex_set, ex_pills = collect_common_props(fg_cases, ex_specs)
        fg_common_set |= ex_set
        fg_pills.extend(ex_pills)

    # Workbench Level 1 non-redundant header & diagnostics metadata
    base_app_val = _shared(_base_app)
    app_val = _shared(lambda tc: str(tc.get("tested_app") or "").strip() or None)
    disp_model = _shared(lambda tc: str(tc.get("display_model") or "").strip() or None)
    disp_res = _shared(
        lambda tc: (
            f"{tc['tested_resolution_w']}x{tc['tested_resolution_h']}"
            if tc.get("tested_resolution_w") and tc.get("tested_resolution_h")
            else None
        )
    )
    disp_hz = _shared(
        lambda tc: f"{tc['tested_refresh_rate_hz']:g}Hz" if tc.get("tested_refresh_rate_hz") is not None else None
    )
    vsync_val = _shared(_vsync)
    vrr_val = _shared(lambda tc: ("ON" if tc.get("tested_vrr_condition") else "OFF") if "tested_vrr_condition" in tc else None)
    cap_val = _shared(
        lambda tc: format_cap(
            tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"), prefix="", suffix=" FPS"
        )
        if "tested_framerate_cap" in tc
        else None
    )
    sys_val = _shared(_sys)
    os_val = _shared(_os)

    title_has_app_cap_hz_vrr = group_by == "app-cap-tech"
    title_has_scene = group_by == "app-scene-tech"
    header_bits: list[str] = []
    if app_val and not title_has_app_cap_hz_vrr and not title_has_scene:
        header_bits.append(f"App: {app_val}")
    if common_app_version:
        header_bits.append(f"v{common_app_version}")
    if common_scene and not title_has_scene:
        header_bits.append(f"Scene: {common_scene}")
    if common_upscaling:
        header_bits.append(f"Reconstruction: {common_upscaling}")
    elif reconstruction_invariants and reconstruction_invariants.get("header_summary"):
        header_bits.append(f"Reconstruction: {reconstruction_invariants['header_summary']}")
    if common_denoiser:
        header_bits.append(f"Denoiser: {common_denoiser}")
    if disp_model or disp_res:
        disp_parts = [p for p in (disp_model, disp_res) if p]
        if disp_hz and not title_has_app_cap_hz_vrr:
            disp_parts.append(disp_hz)
        header_bits.append(f"Display: {' · '.join(disp_parts)}")
    elif disp_hz and not title_has_app_cap_hz_vrr:
        header_bits.append(f"Refresh: {disp_hz}")
    if vrr_val and not title_has_app_cap_hz_vrr:
        header_bits.append(f"VRR {vrr_val}")
    if vsync_val:
        header_bits.append(f"V-Sync: {vsync_val}")
    if cap_val and not title_has_app_cap_hz_vrr:
        header_bits.append(f"Cap: {cap_val}")
    if common_stim_lbl:
        header_bits.append(f"Input: {common_stim_lbl}")
    for dom in COMPONENT_DOMAIN_ORDER:
        if dom in common_component_profiles:
            header_bits.append(f"{COMPONENT_DOMAIN_SHORT[dom]}: {common_component_profiles[dom]}")
    if common_gpu_driver:
        header_bits.append(f"Driver: {common_gpu_driver}")

    core_constants: list[str] = []
    if base_app_val and common_preset:
        core_constants.append(f"App: {base_app_val}")
        core_constants.append(f"Preset: {common_preset}")
    elif app_val:
        core_constants.append(f"App: {app_val}")
    elif base_app_val:
        core_constants.append(f"App: {base_app_val}")
    if common_app_version:
        core_constants.append(f"Version: v{common_app_version}")
    if common_scene:
        core_constants.append(f"Scene: {common_scene}")
    if common_upscaling:
        core_constants.append(f"Reconstruction: {common_upscaling}")
    elif reconstruction_invariants and reconstruction_invariants.get("header_summary"):
        core_constants.append(f"Reconstruction: {reconstruction_invariants['header_summary']}")
    if common_denoiser:
        core_constants.append(f"Denoiser: {common_denoiser}")
    if disp_model or disp_res or disp_hz:
        d_parts = [p for p in (disp_model, disp_res, disp_hz) if p]
        core_constants.append(f"Display: {' · '.join(d_parts)}")
    if vrr_val:
        core_constants.append(f"VRR: {vrr_val}")
    if vsync_val:
        core_constants.append(f"V-Sync: {vsync_val}")
    if cap_val:
        core_constants.append(f"Cap: {cap_val}")
    if common_stim_lbl:
        core_constants.append(f"Input: {common_stim_lbl}")
    if sys_val:
        core_constants.append(f"System: {sys_val}")
    for dom in COMPONENT_DOMAIN_ORDER:
        if dom in common_component_profiles:
            core_constants.append(f"{COMPONENT_DOMAIN_LABELS[dom]}: {common_component_profiles[dom]}")
    if common_gpu_driver:
        core_constants.append(f"Driver: {common_gpu_driver}")
    if os_val:
        core_constants.append(f"OS: {os_val}")

    distinct_authors = {
        str(tc.get("author_id") or tc.get("author_name") or "").strip()
        for tc in cases
        if str(tc.get("author_id") or tc.get("author_name") or "").strip()
    }
    author_common_set = {"author"} if len(distinct_authors) <= 1 else set()

    return {
        "common_set": project_common_set | fg_common_set | author_common_set,
        "project_common_set": project_common_set,
        "project_labels": project_labels,
        "fg_common_set": fg_common_set,
        "fg_pills": fg_pills,
        "tech_invariants": tech_invariants,
        "common_stimulus": common_stim_lbl,
        "common_stimulus_code": common_stim_code,
        "common_gpu_driver": common_gpu_driver,
        "gpu_driver_varies": gpu_driver_varies,
        "common_component_profiles": common_component_profiles,
        "varying_component_domains": sorted(varying_component_domains),
        "common_app_version": common_app_version,
        "app_version_varies": app_version_varies,
        "common_preset": common_preset,
        "preset_varies": preset_varies,
        "common_scene": common_scene,
        "scene_varies": scene_varies,
        "common_upscaling": common_upscaling,
        "upscaling_varies": upscaling_varies,
        "common_denoiser": common_denoiser,
        "denoiser_varies": denoiser_varies,
        "reconstruction_invariants": reconstruction_invariants,
        "settings_diff": settings_diff,
        "varying_setting_keys": settings_diff["varying_keys"],
        "case_setting_diffs": settings_diff["per_case_diff"],
        "summary_items": summary_items,
        "group_header": {
            "header_bits": header_bits,
            "core_constants": core_constants,
            "system": sys_val,
            "os": os_val,
            "app_settings": app_settings_formatted,
        },
    }
