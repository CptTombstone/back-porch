from __future__ import annotations

import json
from typing import Any, Callable


_STIMULUS_LABELS: dict[str, str] = {
    "CLICK": "Click",
    "MOUSE_MOVE": "Mouse Move",
    "HOLD_CLICK": "Hold Click",
    "KEY_PRESS": "Key Press",
    "GAMEPAD": "Gamepad",
    "AUDIO": "Audio",
}

_SETTING_ACRONYMS: dict[str, str] = {
    "ao": "AO",
    "api": "API",
    "cpu": "CPU",
    "dlss": "DLSS",
    "dof": "DOF",
    "fov": "FOV",
    "fps": "FPS",
    "fsr": "FSR",
    "fxaa": "FXAA",
    "gpu": "GPU",
    "hdr": "HDR",
    "ingame": "In-Game",
    "lod": "LOD",
    "lsfg": "LSFG",
    "msaa": "MSAA",
    "os": "OS",
    "ram": "RAM",
    "rt": "RT",
    "rtx": "RTX",
    "smaa": "SMAA",
    "ssao": "SSAO",
    "ssr": "SSR",
    "taa": "TAA",
    "vram": "VRAM",
    "vrr": "VRR",
    "vsync": "V-Sync",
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
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def is_lsfg_tech(tech: str | None) -> bool:
    return str(tech or "").strip().upper() == "LSFG"


def stimulus_label(stimulus: str | None, action: str | None = None) -> str:
    if action and str(action).strip():
        return str(action).strip()
    return _STIMULUS_LABELS.get(str(stimulus or "CLICK").upper(), str(stimulus or "Click"))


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
    if not cap or int(cap) <= 0:
        return "Uncapped"
    prov_txt = (f" ({provider})" if parens else f" {provider}") if provider else ""
    return f"{prefix}{int(cap)}{suffix}{prov_txt}"


def format_quality_preset(raw: str | None) -> str | None:
    """Format a stage quality_preset for display (e.g. single-letter DLSS preset 'C' -> 'Preset C')."""
    s = str(raw or "").strip()
    if not s:
        return None
    if len(s) == 1 and s.isalpha():
        return f"Preset {s.upper()}"
    return s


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


def lat_stages_for_case(tc: dict[str, Any]) -> list[dict[str, Any]]:
    """Return latency-reduction (non-frame-generating) pipeline stages for a test case."""
    return [
        s for s in (tc.get("tech_stack") or [])
        if s.get("reduces_latency") and not s.get("generates_frames")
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
    """Return all active FG/warp and latency-reduction stages for a test case."""
    fg = fg_stages_or_fallback(tc)
    lat = lat_stages_for_case(tc)
    stages = [*fg, *lat]
    if not lat and tc.get("tested_latency_reduction_tech"):
        for part in str(tc["tested_latency_reduction_tech"]).split(" + "):
            tok = part.strip()
            if tok:
                stages.append({"technology_name": tok, "mode": "ON", "reduces_latency": 1, "generates_frames": 0})
    return stages


def tech_role_for_stage(stage: dict[str, Any] | None) -> str:
    """Return canonical pipeline role: 'baseline', 'warp', 'fg', or 'latency'."""
    if not stage:
        return "baseline"
    if is_warp_tech(stage):
        return "warp"
    if stage.get("generates_frames"):
        return "fg"
    if stage.get("reduces_latency"):
        return "latency"
    return "fg"


def stage_version_key(stage: dict[str, Any]) -> str:
    """Return a canonical, deterministic version identifier for a pipeline stage (independent of row index)."""
    app_v = str(stage.get("app_version") or "").strip()
    model_v = str(stage.get("model_version") or "").strip()
    if app_v and model_v:
        return f"{app_v}/{model_v}"
    return app_v or model_v


def short_tech_pill_name(tech_name: str | None) -> str:
    """Return a concise technology prefix for version pills (e.g. 'Reflex 2', 'DLSS-FG', 'LSFG')."""
    raw = str(tech_name or "").strip()
    if not raw:
        return "Tech"
    up = raw.upper()
    if "REFLEX 2" in up:
        return "Reflex 2"
    if up == "LSFG":
        return "LSFG"
    return raw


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
) -> dict[str, Any]:
    """Single source of truth for case-invariant analysis across Workbench and Chart Studio.

    Detects constant vs. varying attributes across ``cases``:
    - Project / workload invariants (App, Display/Res/Hz, V-Sync, VRR, Cap, Lat-Tech,
      Input Stimulus, System Profile, OS, and ``Application.settings_json``).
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
        return f"{s['gpu']} / {s['cpu']}" if s else None

    def _os(tc: dict[str, Any]) -> str | None:
        o = os_by_id.get(tc.get("operating_system_id"))
        return " ".join(p for p in (o.get("type"), o.get("distro"), o.get("version")) if p) if o else None

    proj_specs: list[tuple[str, str | None, Callable[[dict[str, Any]], str | None]]] = [
        ("tested_app", "App", lambda tc: str(tc["tested_app"]) if tc.get("tested_app") else None),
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
        ("lat_tech", "Lat-Tech", lambda tc: tc.get("tested_latency_reduction_tech") or "None"),
        ("input_stimulus", "Input", lambda tc: stimulus_label(tc.get("input_stimulus"), tc.get("input_action"))),
        ("sys_profile", "System", _sys),
        ("os", "OS", _os),
    ]
    project_common_set, project_labels = collect_common_props(cases, proj_specs)

    # Shared Application.settings_json scalar entries
    app_settings_formatted: list[str] = []
    app_settings_list = [parse_extra(tc.get("app_settings_json")) for tc in cases]
    if app_settings_list and all(app_settings_list):
        shared_keys = sorted(set.intersection(*(set(d.keys()) for d in app_settings_list)))
        for k in shared_keys:
            raw_vals = [d[k] for d in app_settings_list]
            if any(isinstance(v, (dict, list)) for v in raw_vals):
                continue
            vals = {str(v).strip() for v in raw_vals}
            if len(vals) == 1:
                v_str = next(iter(vals))
                if not v_str or v_str[0] in ("{", "["):
                    continue
                v_disp = v_str[:33] + "..." if len(v_str) > 36 else v_str
                project_common_set.add(f"app_setting:{k}")
                project_labels.append(f"{k}: {v_disp}")
                fmt_tok = format_app_setting_entry(k, raw_vals[0])
                if fmt_tok:
                    app_settings_formatted.append(fmt_tok)

    # Input stimulus invariant (exact (code, label) match)
    stim_pairs = [
        (
            str(tc.get("input_stimulus") or "CLICK").upper(),
            stimulus_label(tc.get("input_stimulus"), tc.get("input_action")),
        )
        for tc in cases
    ]
    if len(set(stim_pairs)) == 1:
        common_stim_code: str | None = stim_pairs[0][0]
        common_stim_lbl: str | None = stim_pairs[0][1]
    else:
        common_stim_code = None
        common_stim_lbl = None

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
                    "label": f"{short_tech_pill_name(disp_name)}: {' · '.join(summary_bits)}",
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
    header_bits: list[str] = []
    if app_val and not title_has_app_cap_hz_vrr:
        header_bits.append(f"App: {app_val}")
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

    core_constants: list[str] = []
    if app_val:
        core_constants.append(f"App: {app_val}")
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
    if os_val:
        core_constants.append(f"OS: {os_val}")

    return {
        "common_set": project_common_set | fg_common_set,
        "project_common_set": project_common_set,
        "project_labels": project_labels,
        "fg_common_set": fg_common_set,
        "fg_pills": fg_pills,
        "tech_invariants": tech_invariants,
        "common_stimulus": common_stim_lbl,
        "common_stimulus_code": common_stim_code,
        "summary_items": summary_items,
        "group_header": {
            "header_bits": header_bits,
            "core_constants": core_constants,
            "system": sys_val,
            "os": os_val,
            "app_settings": app_settings_formatted,
        },
    }
