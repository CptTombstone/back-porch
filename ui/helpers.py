from __future__ import annotations

import json
import re
from typing import Any

from nicegui import ui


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


def short_run_label(run: dict[str, Any], index: int) -> str:
    title = (run.get("title") or "").strip()
    matches = re.findall(
        r"(?<![A-Z0-9])(?:LIGHT|AUDIO|ELECTRICAL|GPIO)[-_]?\d+",
        title,
        re.IGNORECASE,
    )
    if matches:
        return matches[-1].upper()
    return title if 0 < len(title) <= 20 else f"Run {index + 1}"


def _slug(val: Any) -> str:
    raw = "" if val is None else str(val)
    s = re.sub(r"[^A-Z0-9.]+", "-", raw.strip().upper())
    return s.strip("-")


def _is_lsfg(tech: str | None) -> bool:
    return str(tech or "").strip().upper() == "LSFG"


def format_fg_version_tag(
    tech: str | None,
    app_ver: str | None,
    model_ver: str | None,
) -> str | None:
    parts = []
    if _is_lsfg(tech):
        if app_ver:
            parts.append(f"LS-{str(app_ver).strip()}")
        if model_ver:
            parts.append(f"LSFG-{str(model_ver).strip()}")
    else:
        if app_ver:
            parts.append(str(app_ver).strip())
        if model_ver:
            parts.append(str(model_ver).strip())
    return "-".join(parts) if parts else None


def fg_title(tc: dict[str, Any]) -> str:
    if not tc.get("fg_technology"):
        return "Baseline"
    mode = tc.get("fg_mode")
    if mode == "FIXED" and tc.get("fg_multiplier"):
        factor = f"X{float(tc['fg_multiplier']):g}"
    elif mode == "ADAPTIVE" and tc.get("fg_target_fps"):
        factor = f"Adaptive {tc['fg_target_fps']}"
    else:
        factor = mode or ""
    return f"{tc['fg_technology']} {factor}".strip()


def fg_config_option(cfg: dict[str, Any]) -> str:
    mode = cfg.get("mode")
    if mode == "FIXED" and cfg.get("multiplier"):
        factor = f"X{float(cfg['multiplier']):g}"
    elif mode == "ADAPTIVE" and cfg.get("target_fps"):
        factor = f"Adaptive {cfg['target_fps']}"
    else:
        factor = mode or ""
    ver = format_fg_version_tag(
        cfg.get("technology_name"), cfg.get("app_version"), cfg.get("model_version")
    )
    extra = parse_extra(cfg.get("extra_params"))
    extra_str = ", ".join(f"{k}={v}" for k, v in extra.items()) if extra else None
    parts = [
        f"#{cfg['id']}",
        cfg.get("technology_name"),
        factor,
        ver,
        cfg.get("quality_preset"),
        f"[{extra_str}]" if extra_str else None,
    ]
    return " · ".join(p for p in parts if p)


def build_osltt_label(tc: dict[str, Any]) -> str:
    prefix = f"TC{int(tc['id']):03d}"
    app_part = _slug(tc.get("tested_app")) or "APP"
    if not tc.get("fg_technology"):
        return f"{prefix}_{app_part}_BASELINE"

    mode = tc.get("fg_mode")
    if mode == "FIXED" and tc.get("fg_multiplier"):
        factor = f"X{float(tc['fg_multiplier']):g}"
    elif mode == "ADAPTIVE" and tc.get("fg_target_fps"):
        factor = f"FPS{tc['fg_target_fps']}"
    else:
        factor = mode or ""

    ver_tag = _slug(
        format_fg_version_tag(
            tc.get("fg_technology"),
            tc.get("fg_app_version"),
            tc.get("fg_model_version"),
        )
    )
    preset = _slug(tc.get("fg_quality_preset"))
    ex = parse_extra(tc.get("fg_extra_params"))

    extra_tokens: list[str] = []
    if ex.get("capture_api"):
        extra_tokens.append(_slug(ex["capture_api"]))
    if ex.get("queue_target") not in (None, ""):
        extra_tokens.append(f"QT{_slug(ex['queue_target'])}")
    if ex.get("flow_scale") not in (None, ""):
        extra_tokens.append(f"FS{_slug(ex['flow_scale'])}")

    fg_parts = [
        _slug(tc["fg_technology"]),
        _slug(factor),
        ver_tag or None,
        preset or None,
        *extra_tokens,
    ]
    return f"{prefix}_{app_part}_{'-'.join(p for p in fg_parts if p)}"


def bar_color_for_case(tc: dict[str, Any]) -> str:
    if not tc.get("fg_technology"):
        return "#e2e8f0" if tc.get("tested_latency_reduction_tech") else "#cbd5e1"
    tech = str(tc["fg_technology"]).upper()
    if "DLSS" in tech:
        return "#a3e635"
    if "FSR" in tech:
        return "#ef4444"
    if "LSFG" in tech:
        return "#facc15"
    if "AFMF" in tech:
        return "#fb923c"
    if "XEFG" in tech:
        return "#38bdf8"
    return "#34d399"


# --- Pill Badge Renderers ---


def _heat_style(t: float) -> str:
    clamped = max(0.0, min(1.0, t))
    if clamped < 0.5:
        k = clamped / 0.5
        r = round(37 + k * (245 - 37))
        g = round(130 + k * (158 - 130))
        b = round(246 + k * (11 - 246))
    else:
        k = (clamped - 0.5) / 0.5
        r = round(245 + k * (239 - 245))
        g = round(158 + k * (68 - 158))
        b = round(11 + k * (68 - 11))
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
        f"text-xs px-2 py-0.5 rounded border {styles.get(status, 'bg-slate-800 text-slate-300 border-slate-700')}"
    )


def render_fg_pills(tc: dict[str, Any]) -> None:
    if not tc.get("fg_technology"):
        return

    is_lsfg = _is_lsfg(tc.get("fg_technology"))

    with ui.row().classes("gap-1 flex-wrap items-center"):
        if tc.get("fg_app_version"):
            v = str(tc["fg_app_version"]).strip()
            label = f"LS {v}" if is_lsfg else v
            ui.label(label).classes(
                "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold"
            ).style(_version_style(f"{tc['fg_technology']}:app:{v}", 0))

        if tc.get("fg_model_version"):
            v = str(tc["fg_model_version"]).strip()
            label = f"LSFG {v}" if is_lsfg else v
            ui.label(label).classes(
                "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold"
            ).style(_version_style(f"{tc['fg_technology']}:model:{v}", 140))

        if tc.get("fg_quality_preset"):
            neutral_pill(str(tc["fg_quality_preset"]))

        ex = parse_extra(tc.get("fg_extra_params"))
        if ex.get("capture_api"):
            api_val = str(ex["capture_api"]).upper()
            if api_val == "DXGI":
                ui.label("DXGI").classes(
                    "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold bg-emerald-500/15 border-emerald-400/50 text-emerald-300"
                )
            elif api_val == "WGC":
                ui.label("WGC").classes(
                    "px-1.5 py-0.5 rounded border font-mono text-[10px] font-semibold bg-fuchsia-500/15 border-fuchsia-400/50 text-fuchsia-300"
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
