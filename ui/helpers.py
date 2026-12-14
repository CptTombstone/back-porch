from __future__ import annotations

import json
import re
from typing import Any, Callable

from nicegui import ui

import services


_LAYER_ORDER = {
    "IN_GAME": 1,
    "INJECTOR_MOD": 2,
    "DRIVER": 3,
    "EXTERNAL_APP": 4,
}

_STIMULUS_LABELS = {
    "CLICK": "Click",
    "MOUSE_MOVE": "Mouse Move",
    "HOLD_CLICK": "Hold Click",
    "KEY_PRESS": "Key Press",
    "GAMEPAD": "Gamepad",
    "AUDIO": "Audio",
}

_STIMULUS_SLUGS = {
    "CLICK": "",
    "MOUSE_MOVE": "MOVE",
    "HOLD_CLICK": "HOLD",
    "KEY_PRESS": "KEY",
    "GAMEPAD": "PAD",
    "AUDIO": "AUDIO",
}


def fmt(val: float | None, digits: int = 2) -> str:
    return "—" if val is None else f"{float(val):.{digits}f}"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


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


def layer_rank(layer: str | None) -> int:
    return _LAYER_ORDER.get(str(layer or "").upper(), 99)


def short_run_label(run: dict[str, Any], index: int) -> str:
    title = (run.get("title") or "").strip()
    matches = re.findall(
        r"(?<![A-Z0-9])(?:LIGHT|AUDIO|CLICK|ELECTRICAL|GPIO)[-_]?\d+",
        title,
        re.IGNORECASE,
    )
    if matches:
        return matches[-1].upper()
    return title if 0 < len(title) <= 20 else f"Run {index + 1}"


def _slug(val: Any) -> str:
    raw = "" if val is None else str(val)
    return re.sub(r"[^A-Z0-9.]+", "-", raw.strip().upper()).strip("-")


def _is_lsfg(tech: str | None) -> bool:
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
    lsfg = _is_lsfg(tech)
    app_lbl = (f"LS{sep}{str(app_ver).strip()}" if lsfg else str(app_ver).strip()) if app_ver else None
    model_lbl = (f"LSFG{sep}{str(model_ver).strip()}" if lsfg else str(model_ver).strip()) if model_ver else None
    return app_lbl, model_lbl


def format_fg_version_tag(
    tech: str | None,
    app_ver: str | None,
    model_ver: str | None,
) -> str | None:
    parts = [p for p in fg_version_parts(tech, app_ver, model_ver, sep="-") if p]
    return "-".join(parts) if parts else None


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


def app_option(app: dict[str, Any]) -> str:
    bits = [f"#{app['id']}", app["title"]]
    if app.get("preset_name"):
        bits.append(f"[{app['preset_name']}]")
    if app.get("version"):
        bits.append(f"v{app['version']}")
    if app.get("executable_name"):
        bits.append(f"({app['executable_name']})")
    return " · ".join(bits)


def tech_stage_short(stage: dict[str, Any]) -> str:
    name = str(stage.get("technology_name") or "")
    factor = fg_factor_label(stage.get("mode"), stage.get("multiplier"), stage.get("target_fps"))
    return f"{name} {factor}".strip()


def fg_stages_for_case(tc: dict[str, Any]) -> list[dict[str, Any]]:
    """Return frame-generating / warp pipeline stages for a test case."""
    return [s for s in (tc.get("tech_stack") or []) if s.get("generates_frames")]


def is_warp_tech(tech: dict[str, Any] | None) -> bool:
    """Return True if a technology or pipeline stage uses reprojection / Frame Warp."""
    if not tech:
        return False
    mech = str(tech.get("mechanism") or "").upper()
    name = str(tech.get("technology_name") or tech.get("name") or "").upper()
    return mech == "REPROJECTION_WARP" or "WARP" in name or "REFLEX 2" in name


def has_reprojection_warp(tc: dict[str, Any]) -> bool:
    return any(is_warp_tech(s) for s in (tc.get("tech_stack") or []))


def fg_title(tc: dict[str, Any]) -> str:
    """Summarize the test case's active frame-gen/warp pipeline (or Baseline)."""
    fg_stages = fg_stages_for_case(tc)
    if fg_stages:
        return " + ".join(tech_stage_short(s) for s in fg_stages)
    if tc.get("fg_technology"):
        factor = fg_factor_label(tc.get("fg_mode"), tc.get("fg_multiplier"), tc.get("fg_target_fps"))
        return f"{tc['fg_technology']} {factor}".strip()
    return "Baseline"


def tech_config_option(cfg: dict[str, Any]) -> str:
    factor = fg_factor_label(cfg.get("mode"), cfg.get("multiplier"), cfg.get("target_fps"))
    ver = format_fg_version_tag(
        cfg.get("technology_name"), cfg.get("app_version"), cfg.get("model_version")
    )
    extra = parse_extra(cfg.get("extra_params"))
    extra_str = ", ".join(f"{k}={v}" for k, v in extra.items()) if extra else None
    role = (
        "Warp/FG" if (cfg.get("reduces_latency") and cfg.get("generates_frames"))
        else "FG" if cfg.get("generates_frames")
        else "Lat"
    )
    parts = [
        f"#{cfg['id']}",
        f"[{role}]",
        cfg.get("technology_name"),
        factor or (cfg.get("mode") if cfg.get("mode") not in ("ON", None) else None),
        ver,
        cfg.get("quality_preset"),
        f"({extra_str})" if extra_str else None,
    ]
    return " · ".join(p for p in parts if p)



def build_osltt_label(tc: dict[str, Any]) -> str:
    prefix = f"TC{int(tc['id']):03d}"
    app_part = _slug(tc.get("app_title") or tc.get("tested_app")) or "APP"
    stim_slug = _STIMULUS_SLUGS.get(str(tc.get("input_stimulus") or "CLICK").upper(), "")
    stim_suffix = f"_{stim_slug}" if stim_slug else ""

    fg_stages = fg_stages_for_case(tc)

    if not fg_stages:
        if not tc.get("fg_technology"):
            return f"{prefix}_{app_part}_BASELINE{stim_suffix}"
        fg_stages = [
            {
                "technology_name": tc.get("fg_technology"),
                "mode": tc.get("fg_mode"),
                "multiplier": tc.get("fg_multiplier"),
                "target_fps": tc.get("fg_target_fps"),
                "app_version": tc.get("fg_app_version"),
                "model_version": tc.get("fg_model_version"),
                "quality_preset": tc.get("fg_quality_preset"),
                "extra_params": tc.get("fg_extra_params"),
            }
        ]

    stage_tokens: list[str] = []
    for st in fg_stages:
        factor = fg_factor_label(
            st.get("mode"), st.get("multiplier"), st.get("target_fps"), adaptive_prefix="FPS"
        )
        ver_tag = _slug(
            format_fg_version_tag(st.get("technology_name"), st.get("app_version"), st.get("model_version"))
        )
        preset = _slug(st.get("quality_preset"))
        ex = parse_extra(st.get("extra_params"))
        ex_toks: list[str] = []
        if ex.get("capture_api"):
            ex_toks.append(_slug(ex["capture_api"]))
        if ex.get("queue_target") not in (None, ""):
            ex_toks.append(f"QT{_slug(ex['queue_target'])}")
        if ex.get("flow_scale") not in (None, ""):
            ex_toks.append(f"FS{_slug(ex['flow_scale'])}")
        if ex.get("draw_ahead") not in (None, ""):
            ex_toks.append(f"DA{_slug(ex['draw_ahead'])}")

        parts = [_slug(st.get("technology_name")), _slug(factor), ver_tag or None, preset or None, *ex_toks]
        stage_tokens.append("-".join(p for p in parts if p))

    return f"{prefix}_{app_part}_{'+'.join(stage_tokens)}{stim_suffix}"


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


def get_common_project_props(
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
) -> tuple[set[str], list[str]]:
    """Identify properties shared across all measured cases to hoist into chart headers."""
    sys_by_id = {s["id"]: s for s in ref_data.get("system_profiles", [])}
    os_by_id = {o["id"]: o for o in ref_data.get("operating_systems", [])}

    def _display_hz(tc: dict[str, Any]) -> str:
        res = (
            f"{tc['tested_resolution_w']}x{tc['tested_resolution_h']} "
            if tc.get("tested_resolution_w") and tc.get("tested_resolution_h")
            else ""
        )
        return f"{tc['display_model']} · {res}{tc['tested_refresh_rate_hz']:g}Hz"

    def _vsync(tc: dict[str, Any]) -> str:
        cond = tc["tested_v_sync_condition"]
        prov = tc.get("tested_v_sync_provider")
        return f"{cond} ({prov})" if (prov and cond != "OFF") else cond

    def _sys(tc: dict[str, Any]) -> str | None:
        s = sys_by_id.get(tc.get("system_profile_id"))
        return f"{s['gpu']} / {s['cpu']}" if s else None

    def _os(tc: dict[str, Any]) -> str | None:
        o = os_by_id.get(tc.get("operating_system_id"))
        return " ".join(p for p in (o.get("type"), o.get("distro"), o.get("version")) if p) if o else None

    specs: list[tuple[str, str | None, Callable[[dict[str, Any]], str | None]]] = [
        ("tested_app", "App", lambda tc: tc.get("tested_app")),
        ("display_hz", "Display", _display_hz),
        ("vsync", "V-Sync", _vsync),
        ("vrr", "VRR", lambda tc: "ON" if tc.get("tested_vrr_condition") else "OFF"),
        (
            "cap",
            "Cap",
            lambda tc: format_cap(
                tc.get("tested_framerate_cap"), tc.get("tested_framerate_cap_provider"), prefix="", suffix=" FPS"
            ),
        ),
        ("lat_tech", "Lat-Tech", lambda tc: tc.get("tested_latency_reduction_tech") or "None"),
        ("input_stimulus", "Input", lambda tc: stimulus_label(tc.get("input_stimulus"), tc.get("input_action"))),
        ("sys_profile", "System", _sys),
        ("os", "OS", _os),
    ]
    common_set, header_labels = collect_common_props(cases, specs)

    app_settings_list = [parse_extra(tc.get("app_settings_json")) for tc in cases]
    if app_settings_list and all(app_settings_list):
        shared_keys = sorted(set.intersection(*(set(d.keys()) for d in app_settings_list)))
        for k in shared_keys:
            raw_vals = [d[k] for d in app_settings_list]
            # Skip nested JSON blobs (lists/dicts like Cyberpunk UserSettings 'data') that would overflow header pills
            if any(isinstance(v, (dict, list)) for v in raw_vals):
                continue
            vals = {str(v).strip() for v in raw_vals}
            if len(vals) == 1:
                v_str = next(iter(vals))
                if not v_str or v_str[0] in ("{", "["):
                    continue
                if len(v_str) > 36:
                    v_str = v_str[:33] + "..."
                common_set.add(f"app_setting:{k}")
                header_labels.append(f"{k}: {v_str}")

    return common_set, header_labels


def format_quality_preset(raw: str | None) -> str | None:
    """Format a stage quality_preset for display (e.g. single-letter DLSS preset 'C' -> 'Preset C')."""
    s = str(raw or "").strip()
    if not s:
        return None
    if len(s) == 1 and s.isalpha():
        return f"Preset {s.upper()}"
    return s


def extract_stage_facet_tokens(stage: dict[str, Any]) -> dict[str, str]:
    """Extract normalized version/preset/extra facet tokens from a single pipeline stage."""
    tokens: dict[str, str] = {}
    tech = stage.get("technology_name")
    app_lbl, model_lbl = fg_version_parts(tech, stage.get("app_version"), stage.get("model_version"), sep=" ")
    if app_lbl:
        tokens["app_version"] = app_lbl
    if model_lbl:
        tokens["model_version"] = model_lbl
    if preset := format_quality_preset(stage.get("quality_preset")):
        tokens["quality_preset"] = preset
    ex = parse_extra(stage.get("extra_params"))
    if ex.get("capture_api"):
        tokens["capture_api"] = str(ex["capture_api"]).upper()
    if ex.get("queue_target") not in (None, ""):
        tokens["queue_target"] = f"QT={ex['queue_target']}"
    return tokens


VENDOR_COLORS: dict[str, str] = {
    "NVIDIA": "#76B900",  # Official NVIDIA Green RGB(118, 185, 0)
    "AMD": "#ED1C24",     # Official AMD Red
    "INTEL": "#0071C5",   # Official Intel Blue
    "LSFG": "#FFFF00",    # Lossless Scaling Yellow
    "OTHER": "#20C997",
}


def vendor_family_for_tech(name: str | None, vendor: str | None = None) -> str:
    """Resolve canonical vendor family ('NVIDIA', 'AMD', 'INTEL', 'LSFG', 'OTHER') from vendor/tech name."""
    v_up = str(vendor or "").upper()
    if "NVIDIA" in v_up:
        return "NVIDIA"
    if "AMD" in v_up:
        return "AMD"
    if "INTEL" in v_up:
        return "INTEL"
    if "LOSSLESS" in v_up:
        return "LSFG"

    n_up = str(name or "").upper()
    if any(tok in n_up for tok in ("REFLEX", "DLSS", "SMOOTH", "WARP", "NVIDIA", "LLM", "ULLM")):
        return "NVIDIA"
    if "LSFG" in n_up or n_up == "LS" or n_up.startswith("LS:") or n_up.startswith("LS "):
        return "LSFG"
    if any(tok in n_up for tok in ("FSR", "AFMF", "ANTI-LAG", "AMD")):
        return "AMD"
    if any(tok in n_up for tok in ("XEFG", "XESS", "XELL", "INTEL")):
        return "INTEL"
    return "OTHER"


def contrast_vendor_color(hex_color: str, *, dark_mode: bool = True) -> str:
    """Keep vivid yellow tones (e.g., LSFG #FFFF00 or shifted variants) legible on light backgrounds."""
    if dark_mode:
        return hex_color
    h = str(hex_color or "").strip().lstrip("#")
    if len(h) != 6:
        return hex_color
    try:
        r, g, b = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0
    except ValueError:
        return hex_color
    if r > 0.85 and g > 0.80 and b < 0.25:
        if h.upper() == "FFFF00":
            return "#B5A400"
        return f"#{int(r * 181):02X}{int(g * 164):02X}{int(b * 164):02X}"
    return hex_color


def bar_color_for_case(tc: dict[str, Any]) -> str:
    fg_stages = fg_stages_for_case(tc)
    fg_tech = tc.get("fg_technology")
    if not fg_tech and not fg_stages:
        return "#90A4AE" if tc.get("tested_latency_reduction_tech") else "#78909C"

    vendor = None
    if fg_stages:
        # Prefer the last active FG/warp stage's DB vendor field when available
        vendor = fg_stages[-1].get("vendor")
        fg_tech = fg_tech or fg_stages[-1].get("technology_name")
    family = vendor_family_for_tech(fg_tech, vendor=vendor)
    return VENDOR_COLORS.get(family, VENDOR_COLORS["OTHER"])


# --- Shared UI Widgets & Metadata Renderers ---


def copy_to_clipboard(text: str) -> None:
    ui.clipboard.write(text)
    ui.notify(f"Copied {text}", type="positive")


def confirm_dialog(
    message: str,
    on_confirm: Callable[[], None],
    *,
    confirm_label: str = "Delete",
    confirm_cls: str = "ll-btn-danger",
) -> None:
    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-5 gap-4 max-w-md"):
        ui.label(message).classes("text-sm ll-text")

        def _confirm() -> None:
            dlg.close()
            on_confirm()

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            ui.button(confirm_label, color=None, on_click=_confirm).props("dense no-caps").classes(f"{confirm_cls} px-3")
    dlg.open()


def segmented_toggle(
    options: list[tuple[str, str, str | None]],
    value: str,
    on_change: Callable[[str], None],
) -> None:
    """Render a flat CapFrameX-style segmented button group with seamless joined borders."""
    last_idx = len(options) - 1
    with ui.row().classes("items-center gap-0 flex-nowrap"):
        for idx, (opt_key, opt_label, opt_icon) in enumerate(options):
            is_active = value == opt_key
            styles: list[str] = []
            if idx > 0:
                styles.append("border-top-left-radius: 0 !important; border-bottom-left-radius: 0 !important; border-left: none !important;")
            if idx < last_idx:
                styles.append("border-top-right-radius: 0 !important; border-bottom-right-radius: 0 !important;")

            kwargs: dict[str, Any] = {
                "color": None,
                "on_click": lambda k=opt_key: on_change(k),
            }
            if opt_icon:
                kwargs["icon"] = opt_icon

            btn = ui.button(opt_label, **kwargs).props("dense no-caps").classes(
                ("ll-btn-primary" if is_active else "ll-btn-secondary") + " text-xs px-2"
            )
            if styles:
                btn.style(" ".join(styles))


def latency_source_pill(source_info: dict[str, Any] | None) -> None:
    if not source_info:
        return
    is_hw = source_info.get("measurement_class") == "HARDWARE_MEASUREMENT"
    if is_hw:
        ui.label("HW E2E").classes("ll-badge ll-badge-ok ll-num").tooltip(
            source_info.get("label") or "Hardware End-to-End Measurement"
        )
    else:
        ui.label("SW PC").classes("ll-badge ll-badge-info ll-num").tooltip(
            source_info.get("label") or "Software PC Latency Estimate"
        )


def _version_tag_cls(seed: str) -> str:
    h = 0
    for ch in seed:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return f"ll-tag-v{h % 5}"


def _tech_tag_cls(stage: dict[str, Any] | None, tc: dict[str, Any]) -> str:
    if not stage:
        tech = str(tc.get("fg_technology") or "").upper()
        if not tech:
            return "ll-tag-baseline"
        mode = str(tc.get("fg_mode") or "").upper()
        mult = tc.get("fg_multiplier")
    else:
        if is_warp_tech(stage):
            return "ll-tag-warp"
        tech = str(stage.get("technology_name") or "").upper()
        mode = str(stage.get("mode") or "").upper()
        mult = stage.get("multiplier")

    if "REFLEX 2" in tech or "WARP" in tech:
        return "ll-tag-warp"
    if "LSFG" in tech:
        try:
            m_val = float(mult) if mult is not None else 0.0
        except (TypeError, ValueError):
            m_val = 0.0
        if mode == "FIXED" and m_val <= 2.0 and m_val > 0.0:
            return "ll-tag-lsfg-x2"
        return "ll-tag-lsfg-high"
    if "DLSS" in tech or "SMOOTH" in tech:
        return "ll-tag-dlss"
    if "FSR" in tech or "AFMF" in tech:
        return "ll-tag-amd"
    if "XEFG" in tech:
        return "ll-tag-intel"
    return "ll-tag-other"


def _render_stage_param_tags(stage: dict[str, Any]) -> None:
    tech = stage.get("technology_name")
    if not tech:
        return

    app_lbl, model_lbl = fg_version_parts(tech, stage.get("app_version"), stage.get("model_version"), sep=" ")
    if app_lbl:
        app_seed = f"{tech}:app:{stage.get('app_version')}"
        ui.label(app_lbl).classes(f"ll-tag ll-tag-mono {_version_tag_cls(app_seed)}")
    if model_lbl:
        model_seed = f"{tech}:model:{stage.get('model_version')}"
        ui.label(model_lbl).classes(f"ll-tag ll-tag-mono {_version_tag_cls(model_seed)}")

    if preset := format_quality_preset(stage.get("quality_preset")):
        p_cls = "ll-tag-perf" if "perf" in preset.lower() else "ll-tag-neutral"
        ui.label(preset).classes(f"ll-tag {p_cls}")

    ex = parse_extra(stage.get("extra_params"))
    if ex.get("capture_api"):
        api_val = str(ex["capture_api"]).upper()
        api_cls = {"DXGI": "ll-tag-dxgi", "WGC": "ll-tag-wgc"}.get(api_val, "ll-tag-neutral")
        ui.label(api_val).classes(f"ll-tag ll-tag-mono {api_cls}")

    if ex.get("queue_target") not in (None, ""):
        try:
            qt = int(float(ex["queue_target"]))
            qt_cls = "ll-tag-qt0" if qt <= 0 else ("ll-tag-qt1" if qt == 1 else "ll-tag-qt2")
        except (TypeError, ValueError):
            qt_cls = "ll-tag-neutral"
        ui.label(f"QT={ex['queue_target']}").classes(f"ll-tag ll-tag-mono {qt_cls}")

    if ex.get("flow_scale") not in (None, ""):
        ui.label(f"FS={ex['flow_scale']}%").classes("ll-tag ll-tag-mono ll-tag-neutral")

    for k, v in ex.items():
        if k not in {"capture_api", "queue_target", "flow_scale"} and v not in (None, "") and not isinstance(v, (dict, list)):
            v_str = str(v).strip()
            if v_str and v_str[0] not in ("{", "["):
                if len(v_str) > 24:
                    v_str = v_str[:21] + "..."
                ui.label(f"{k}={v_str}").classes("ll-tag ll-tag-mono ll-tag-neutral")


def render_pipeline_tech_tags(tc: dict[str, Any]) -> None:
    """Render compact, flat color-coded tags for the PIPELINE TECH column for rapid matrix scannability."""
    fg_stages = fg_stages_for_case(tc)
    stim = str(tc.get("input_stimulus") or "CLICK").upper()
    show_stim = stim != "CLICK"

    with ui.row().classes("gap-1 flex-wrap items-center"):
        if not fg_stages:
            primary_cls = _tech_tag_cls(None, tc)
            ui.label(fg_title(tc)).classes(f"ll-tag {primary_cls}")
        else:
            for st in fg_stages:
                ui.label(tech_stage_short(st)).classes(f"ll-tag {_tech_tag_cls(st, tc)}")
                _render_stage_param_tags(st)

        if show_stim:
            ui.label(stimulus_label(stim, tc.get("input_action"))).classes("ll-tag ll-tag-stim")


async def _read_upload_bytes(e: Any) -> tuple[bytes, str]:
    """Read uploaded bytes compatibly across NiceGUI 2.x, 3.x, and 4.x."""
    if hasattr(e, "content"):
        return e.content.read(), e.name
    return await e.file.read(), e.file.name


def create_hidden_uploader(
    *,
    accept: str,
    on_bytes: Callable[[bytes, str], None],
    error_prefix: str,
) -> Callable[[], None]:
    """Create a hidden ui.upload element and return a callback that opens its file picker."""
    uploader_ref: list[Any] = []

    async def _on_upload(e: Any) -> None:
        try:
            raw_bytes, filename = await _read_upload_bytes(e)
            on_bytes(raw_bytes, filename)
        except Exception as exc:
            ui.notify(f"{error_prefix}: {exc}", type="negative")
        finally:
            if uploader_ref:
                try:
                    uploader_ref[0].reset()
                except Exception:
                    pass

    uploader = ui.upload(auto_upload=True, on_upload=_on_upload).props(f'accept="{accept}"').classes("hidden")
    uploader_ref.append(uploader)
    return lambda: uploader.run_method("pickFiles")


def _format_date_span(first_ts: str | None, last_ts: str | None) -> str:
    d1, d2 = (str(first_ts)[:10] if first_ts else ""), (str(last_ts)[:10] if last_ts else "")
    return f"{d1} to {d2}" if (d1 and d2 and d1 != d2) else (d2 or d1)


def render_matching_sources_banner(
    tc: dict[str, Any],
    matching_sources: list[dict[str, Any]],
    on_data_changed: Callable[[], None],
) -> None:
    """Render a zero-copy link banner for matching runs found in other projects."""
    if not matching_sources:
        return
    with ui.column().classes("w-full ll-callout ll-callout-info gap-2"):
        with ui.row().classes("items-center gap-1.5"):
            ui.icon("link", size="15px").classes("ll-text-info")
            ui.label("Matching Runs in Other Projects (Zero-Copy Link)").classes("ll-section-label ll-text-info")

        for src in matching_sources:
            span = _format_date_span(src.get("first_run_ts"), src.get("last_run_ts"))
            extras = [
                f"{src[k]} {lbl}"
                for k, lbl in (("new_pm_count", "PresentMon"), ("new_cfx_count", "CapFrameX"))
                if src.get(k)
            ]
            extra_txt = f" · {' + '.join(extras)}" if extras else ""
            date_txt = f" · {span}" if span else ""
            count_txt = (
                f"{src['new_runs']} new of {src['total_runs']} runs"
                if src["new_runs"] < src["total_runs"]
                else f"{src['new_runs']} {'run' if src['new_runs'] == 1 else 'runs'}"
            )

            def handle_link(src_id: int = src["test_case_id"], src_proj: str = src["project_name"]) -> None:
                try:
                    res = services.link_runs_from_case(src_id, tc["id"])
                    if res["linked"] > 0:
                        skip_note = f" ({res['skipped']} already linked)" if res["skipped"] else ""
                        ui.notify(
                            f"Linked {res['linked']} run(s) from '{src_proj}' (#{src_id}){skip_note}",
                            type="positive",
                        )
                        if tc.get("status") == "PLANNED":
                            tc["status"] = "IN-PROGRESS"
                        on_data_changed()
                    else:
                        ui.notify("All matching captures are already linked to this test case.", type="info")
                except Exception as exc:
                    ui.notify(f"Link failed: {exc}", type="negative")

            with ui.row().classes("w-full items-center justify-between gap-3 flex-wrap"):
                with ui.row().classes("items-center gap-2 text-xs flex-wrap"):
                    ui.label(src["project_name"]).classes("font-semibold ll-text")
                    ui.label(f"Case #{src['test_case_id']}").classes("ll-num ll-text-info")
                    ui.label(f"{count_txt}{extra_txt}{date_txt}").classes("ll-text-muted")

                ui.button(
                    f"Link {src['new_runs']} {'Run' if src['new_runs'] == 1 else 'Runs'}",
                    icon="link",
                    color=None,
                    on_click=handle_link,
                ).props("dense no-caps").classes("ll-btn-secondary text-xs px-2.5")
