from __future__ import annotations

import json
import re
from typing import Any, Callable

from nicegui import ui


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


def bar_color_for_case(tc: dict[str, Any]) -> str:
    fg_tech = tc.get("fg_technology")
    if not fg_tech:
        return "#e2e8f0" if tc.get("tested_latency_reduction_tech") else "#cbd5e1"
    tech = str(fg_tech).upper()
    for token, color in (
        ("REFLEX 2", "#22d3ee"),
        ("DLSS", "#a3e635"),
        ("SMOOTH", "#84cc16"),
        ("FSR", "#ef4444"),
        ("LSFG", "#facc15"),
        ("AFMF", "#fb923c"),
        ("XEFG", "#38bdf8"),
    ):
        if token in tech:
            return color
    return "#34d399"


# --- Shared UI Widgets & Pill Renderers ---


def copy_to_clipboard(text: str) -> None:
    ui.clipboard.write(text)
    ui.notify(f"Copied {text}", type="positive")


def confirm_dialog(
    message: str,
    on_confirm: Callable[[], None],
    *,
    confirm_label: str = "Delete",
    confirm_cls: str = "bg-rose-700 text-white",
) -> None:
    with ui.dialog() as dlg, ui.card().classes("bg-slate-900 border border-slate-700 p-5 gap-4"):
        ui.label(message).classes("text-sm text-slate-200")

        def _confirm() -> None:
            dlg.close()
            on_confirm()

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dlg.close).props("flat no-caps").classes("text-slate-400")
            ui.button(confirm_label, on_click=_confirm).props("no-caps").classes(confirm_cls)
    dlg.open()


def _heat_style(t: float) -> str:
    clamped = max(0.0, min(1.0, t))
    if clamped < 0.5:
        k = clamped / 0.5
        r, g, b = round(37 + k * 208), round(130 + k * 28), round(246 - k * 235)
    else:
        k = (clamped - 0.5) / 0.5
        r, g, b = round(245 - k * 6), round(158 - k * 90), round(11 + k * 57)
    return (
        f"background-color: rgba({r},{g},{b},0.18); "
        f"border-color: rgba({r},{g},{b},0.55); "
        f"color: rgb({min(255, r + 55)},{min(255, g + 55)},{min(255, b + 55)});"
    )


def _version_style(seed: str, offset: int = 0) -> str:
    h = 0
    for ch in seed:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    hue = (abs(h) * 73 + offset) % 360
    return (
        f"background-color: hsla({hue},78%,52%,0.16); "
        f"border-color: hsla({hue},82%,62%,0.52); "
        f"color: hsl({hue},90%,74%);"
    )


def neutral_pill(text: str) -> None:
    ui.label(text).classes(
        "px-1.5 py-0.5 rounded border font-mono text-[10px] bg-slate-800/80 border-slate-700 text-slate-300"
    )


def status_pill(status: str) -> None:
    styles = {
        "PLANNED": "bg-slate-800 text-slate-300 border-slate-700",
        "IN-PROGRESS": "bg-amber-950 text-amber-300 border-amber-800",
        "COMPLETED": "bg-emerald-950 text-emerald-300 border-emerald-800",
    }
    ui.label(status).classes(
        f"text-xs px-2 py-0.5 rounded border {styles.get(status, styles['PLANNED'])}"
    )


def latency_source_pill(source_info: dict[str, Any] | None) -> None:
    if not source_info:
        return
    is_hw = source_info.get("measurement_class") == "HARDWARE_MEASUREMENT"
    if is_hw:
        ui.label("HW E2E").classes(
            "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold bg-emerald-950/80 border-emerald-700/70 text-emerald-300"
        ).tooltip(source_info.get("label") or "Hardware End-to-End Measurement")
    else:
        ui.label("SW PC").classes(
            "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold bg-sky-950/80 border-sky-700/70 text-sky-300"
        ).tooltip(source_info.get("label") or "Software PC Latency Estimate")


def _render_single_stage_pills(stage: dict[str, Any], show_name: bool = False) -> None:
    tech = stage.get("technology_name")
    if not tech:
        return

    if show_name:
        cls = (
            "bg-cyan-500/15 border-cyan-400/50 text-cyan-300"
            if (stage.get("reduces_latency") and stage.get("generates_frames"))
            else "bg-indigo-500/15 border-indigo-400/50 text-indigo-300"
            if stage.get("reduces_latency")
            else "bg-amber-500/15 border-amber-400/50 text-amber-300"
        )
        ui.label(tech_stage_short(stage)).classes(
            f"px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold {cls}"
        )

    app_lbl, model_lbl = fg_version_parts(tech, stage.get("app_version"), stage.get("model_version"), sep=" ")
    if app_lbl:
        ui.label(app_lbl).classes(
            "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold"
        ).style(_version_style(f"{tech}:app:{stage['app_version']}", 0))

    if model_lbl:
        ui.label(model_lbl).classes(
            "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold"
        ).style(_version_style(f"{tech}:model:{stage['model_version']}", 140))

    if stage.get("quality_preset"):
        neutral_pill(str(stage["quality_preset"]))

    ex = parse_extra(stage.get("extra_params"))
    if ex.get("capture_api"):
        api_val = str(ex["capture_api"]).upper()
        api_cls = {
            "DXGI": "bg-emerald-500/15 border-emerald-400/50 text-emerald-300",
            "WGC": "bg-fuchsia-500/15 border-fuchsia-400/50 text-fuchsia-300",
        }.get(api_val)
        if api_cls:
            ui.label(api_val).classes(
                f"px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold {api_cls}"
            )
        else:
            neutral_pill(api_val)

    if ex.get("queue_target") not in (None, ""):
        try:
            qt = float(ex["queue_target"])
            ui.label(f"QT={ex['queue_target']}").classes(
                "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold"
            ).style(_heat_style(qt / 2.0))
        except (TypeError, ValueError):
            neutral_pill(f"QT={ex['queue_target']}")

    if ex.get("flow_scale") not in (None, ""):
        try:
            fs = float(ex["flow_scale"])
            ui.label(f"FS={ex['flow_scale']}%").classes(
                "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold"
            ).style(_heat_style(1.0 - fs / 100.0))
        except (TypeError, ValueError):
            neutral_pill(f"FS={ex['flow_scale']}%")

    for k, v in ex.items():
        if k not in {"capture_api", "queue_target", "flow_scale"} and v not in (None, ""):
            neutral_pill(f"{k}={v}")


def render_fg_pills(tc: dict[str, Any]) -> None:
    """Render badges for all active frame-gen / warp stages (plus non-default input stimulus)."""
    fg_stages = fg_stages_for_case(tc)
    stim = str(tc.get("input_stimulus") or "CLICK").upper()
    show_stim = stim != "CLICK"

    if not fg_stages and not show_stim:
        return

    with ui.row().classes("gap-1 flex-wrap items-center"):
        if show_stim:
            ui.label(stimulus_label(stim, tc.get("input_action"))).classes(
                "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold bg-violet-500/15 border-violet-400/50 text-violet-300"
            )
        multi_fg = len(fg_stages) > 1
        for st in fg_stages:
            _render_single_stage_pills(st, show_name=multi_fg)
