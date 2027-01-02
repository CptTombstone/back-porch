from __future__ import annotations

import colorsys
import hashlib
import re
from typing import Any

from analysis.invariants import (
    denoiser_stages_for_case,
    fg_factor_label,
    fg_stages_for_case,
    fg_stages_or_fallback,
    fg_version_parts,
    format_quality_preset,
    format_upscaling_stage_label,
    lat_stages_for_case,
    scalar_extra_params,
    stage_version_key,
    stimulus_label,
    tech_role_for_stage,
    upscaling_stages_for_case,
)
from analysis.settings import (
    format_model_preset,
    format_setting_token,
    is_reconstruction_tech,
    parse_json_dict,
)


# --- Official Brand & Semantic Palettes (Single Source of Truth) ---

VENDOR_COLORS: dict[str, str] = {
    "NVIDIA": "#76B900",  # Official NVIDIA Green RGB(118, 185, 0)
    "AMD": "#ED1C24",     # Official AMD Red
    "INTEL": "#0071C5",   # Official Intel Blue
    "LSFG": "#FFFF00",    # Lossless Scaling Yellow
    "OTHER": "#20C997",
}

BASELINE_COLORS: dict[str, str] = {
    "plain": "#78909C",
    "with_lat_tech": "#90A4AE",
}

# Swatch presets for the Compare tab color picker (vendor brand anchors + color-blind-friendly accents)
COMPARE_SWATCH_PRESETS: tuple[str, ...] = (
    VENDOR_COLORS["NVIDIA"],
    VENDOR_COLORS["AMD"],
    VENDOR_COLORS["INTEL"],
    "#F97316",
    "#FACC15",
    "#38BDF8",
    "#20C997",
    "#A78BFA",
    "#F43F5E",
    BASELINE_COLORS["with_lat_tech"],
)

INK_ON_DARK = "#FFFFFF"
INK_ON_LIGHT = "#111827"
INK_ON_WARN = "#1A1A1C"

APP_BAND_TINTS: dict[bool, str] = {
    True: "#242429",   # Dark mode alternating app band
    False: "#EFEFF4",  # Light mode alternating app band
}

HEADER_STATUS_DOT_COLORS: dict[str, str] = {
    "ok": "#69F0AE",
    "error": "#FF8A80",
    "armed": "#FFD54F",
    "idle": "rgba(255,255,255,0.45)",
}

PIPELINE_STAGE_COLORS: dict[str, str] = {
    "hid": "#94a3b8",
    "os_sampling": "#0ea5e9",
    "game_cpu": "#38bdf8",
    "render": "#a3e635",
    "flip_wait": "#facc15",
    "display": "#fb923c",
    "warp_savings": "#22d3ee",
    "osltt_unsplit": "#64748b",
    "e2e_total": "#34d399",
    "pc_total": "#38bdf8",
}

# Color-blind-friendly pipeline overlay traces (PresentMon + extensible Engine Telemetry channels)
PIPELINE_OVERLAY_COLORS: dict[str, str] = {
    "pm.gpu_busy": "#F59E0B",      # Amber
    "pm.cpu_busy": "#38BDF8",      # Sky Blue
    "pm.cpu_wait": "#94A3B8",      # Slate
    "pm.gpu_wait": "#A78BFA",      # Violet
    "sc.main_thread": "#FB7185",   # Coral / Rose
    "sc.render_thread": "#C084FC", # Orchid / Purple
    "sc.gpu": "#2DD4BF",           # Teal
    "hwinfo.flag": "#EF4444",      # Red highlight for throttle flags
    "pso.stall": "#F59E0B",        # High-contrast Amber for PSO stall chart markers
}

# Distinct color-blind-friendly palette for opt-in HWiNFO hardware telemetry strip series
HWINFO_STRIP_COLORS: tuple[str, ...] = (
    "#FB923C",  # Orange (Temps)
    "#22D3EE",  # Cyan (Clocks / Power)
    "#F472B6",  # Pink
    "#4ADE80",  # Emerald
    "#E879F9",  # Fuchsia
    "#FACC15",  # Gold
    "#60A5FA",  # Sky Blue
    "#F87171",  # Coral Red
)


def hwinfo_strip_color(channel_key: str, *, is_flag: bool = False, index: int | None = None) -> str:
    """Return a deterministic centralized color for an HWiNFO telemetry strip channel."""
    if is_flag:
        return PIPELINE_OVERLAY_COLORS["hwinfo.flag"]
    if index is not None:
        return HWINFO_STRIP_COLORS[int(index) % len(HWINFO_STRIP_COLORS)]
    digest = hashlib.sha256(str(channel_key or "").encode("utf-8")).digest()
    return HWINFO_STRIP_COLORS[digest[0] % len(HWINFO_STRIP_COLORS)]


# WireView-style 12V-2x6 / 12VHPWR per-pin current severity palette (<8.0A cool, 8.0-9.1A warn, >=9.2A danger)
PIN_CURRENT_COLORS: dict[bool, dict[str, str]] = {
    True: {
        "cool": "#22D3EE",    # Cyan
        "warn": "#F59E0B",    # Amber
        "danger": "#EF4444",  # Red
        "limit": "#EF4444",   # 9.2 A limit line
        "peak_tick": "#F8FAFC",
        "track": "rgba(148, 163, 184, 0.14)",
    },
    False: {
        "cool": "#0284C7",    # Ocean Blue
        "warn": "#D97706",    # Amber
        "danger": "#DC2626",  # Red
        "limit": "#DC2626",   # 9.2 A limit line
        "peak_tick": "#0F172A",
        "track": "rgba(15, 23, 42, 0.08)",
    },
}


def pin_current_palette(*, dark_mode: bool = True) -> dict[str, str]:
    """Return centralized palette for the 12V-2x6 / 12VHPWR 6-pin current widget."""
    return dict(PIN_CURRENT_COLORS[bool(dark_mode)])


# High-visibility live OSLTT streaming overlay palette (distinct from persisted run traces)
LIVE_OSLTT_PLOT_COLORS: dict[bool, dict[str, str]] = {
    True: {
        "valid": "#22D3EE",    # Bright Cyan
        "invalid": "#F59E0B",  # Amber warning X marker
        "median": "#38BDF8",   # Sky Blue dashed reference line
    },
    False: {
        "valid": "#0284C7",    # Ocean Blue
        "invalid": "#D97706",  # Amber warning X marker
        "median": "#0369A1",   # Deep Sky dashed reference line
    },
}


def live_osltt_plot_palette(*, dark_mode: bool = True) -> dict[str, str]:
    """Return centralized palette for live OSLTT shot streaming on Shots Over Time."""
    return dict(LIVE_OSLTT_PLOT_COLORS[bool(dark_mode)])

WAVEFORM_TRACE_COLORS: dict[bool, dict[str, Any]] = {
    True: {
        "normal": "#38BDF8",
        "flagged": "#FB923C",
        "excluded": "#EF5350",
        "selected": "#FFFFFF",
        "composite": "#FFFFFF",
        "composite_ref": "#FDE68A",
        "t50_line": "#20C997",
        "stock_line": "#F5A623",
        "t10_line": "#7DD3FC",
        "t90_line": "#A78BFA",
        "threshold_guide": "rgba(160, 160, 168, 0.35)",
        "run_palette": ("#38BDF8", "#20C997", "#A78BFA", "#FACC15", "#F472B6", "#60A5FA"),
    },
    False: {
        "normal": "#0284C7",
        "flagged": "#EA580C",
        "excluded": "#D32F2F",
        "selected": "#111827",
        "composite": "#111827",
        "composite_ref": "#B45309",
        "t50_line": "#0D946E",
        "stock_line": "#C87A0A",
        "t10_line": "#0369A1",
        "t90_line": "#7C3AED",
        "threshold_guide": "rgba(85, 85, 94, 0.30)",
        "run_palette": ("#0284C7", "#0D946E", "#7C3AED", "#CA8A04", "#DB2777", "#2563EB"),
    },
}


def waveform_trace_palette(*, dark_mode: bool = True) -> dict[str, Any]:
    """Return centralized trace colors for the Workbench Waveform Inspector."""
    return dict(WAVEFORM_TRACE_COLORS[bool(dark_mode)])


# CapFrameX-inspired semantic severity buckets for Consecutive Variances (<2, <4, <8, <12, >12 ms)
VARIANCE_BUCKET_COLORS: tuple[str, ...] = (
    "#2196F3",  # < 2 ms (tight / smooth)
    "#0D9488",  # < 4 ms (good)
    "#FACC15",  # < 8 ms (noticeable)
    "#F97316",  # < 12 ms (stutter)
    "#EF5350",  # > 12 ms (severe spike)
)


def assign_compare_tray_colors(
    tray_items: list[dict[str, Any]],
    *,
    dark_mode: bool = True,
) -> list[str]:
    """Assign cohesive vendor colors with procedural hue shifts across same-vendor tray items."""
    if not tray_items:
        return []
    base_hexes: list[str] = []
    for item in tray_items:
        tc_meta = item.get("case_meta")
        if isinstance(tc_meta, dict):
            base_hexes.append(bar_color_for_case(tc_meta))
        else:
            base_hexes.append(BASELINE_COLORS["plain"])

    idxs_by_hex: dict[str, list[int]] = {}
    for idx, bhex in enumerate(base_hexes):
        idxs_by_hex.setdefault(bhex.upper(), []).append(idx)

    resolved: list[str] = list(base_hexes)
    for idxs in idxs_by_hex.values():
        cnt = len(idxs)
        if cnt <= 1:
            continue
        for pos, item_idx in enumerate(idxs):
            resolved[item_idx] = shift_hex_color(
                base_hexes[item_idx],
                variant_idx=pos,
                variant_count=cnt,
                mode="hue",
                magnitude=0.48,
                direction=0,
            )

    out: list[str] = []
    for item, auto_hex in zip(tray_items, resolved):
        custom = str(item.get("custom_color") or "").strip()
        chosen = custom if (custom.startswith("#") and len(custom) in (4, 7)) else auto_hex
        out.append(contrast_vendor_color(chosen, dark_mode=dark_mode))
    return out

SCALING_PALETTE_DARK: tuple[str, ...] = (
    "#F97316",  # Vivid Orange (e.g. LSFG 3.1)
    "#FACC15",  # Warm Gold (e.g. LSFG 4.0)
    "#38BDF8",  # Sky Blue
    "#20C997",  # Teal
    "#A78BFA",  # Violet
    "#F43F5E",  # Rose
    "#34D399",  # Emerald
    "#FB7185",  # Coral
)

SCALING_PALETTE_LIGHT: tuple[str, ...] = (
    "#EA580C",  # Deep Orange
    "#CA8A04",  # Rich Gold-Ochre
    "#0284C7",  # Ocean Blue
    "#0D9488",  # Deep Teal
    "#7C3AED",  # Violet
    "#E11D48",  # Crimson
    "#16A34A",  # Green
    "#DB2777",  # Magenta
)

_VENDOR_PILL_STYLES_DARK: dict[str, dict[str, str]] = {
    "NVIDIA": {"fc": "#1B2908", "ec": VENDOR_COLORS["NVIDIA"], "color": "#A3E635"},
    "AMD": {"fc": "#331215", "ec": VENDOR_COLORS["AMD"], "color": "#FCA5A5"},
    "INTEL": {"fc": "#0B2238", "ec": VENDOR_COLORS["INTEL"], "color": "#7CC4FA"},
    "LSFG": {"fc": "#2E2E08", "ec": VENDOR_COLORS["LSFG"], "color": "#FFFF66"},
    "OTHER": {"fc": "#12322A", "ec": VENDOR_COLORS["OTHER"], "color": "#5EEAD4"},
}

_VENDOR_PILL_STYLES_LIGHT: dict[str, dict[str, str]] = {
    "NVIDIA": {"fc": "#F1F8E6", "ec": VENDOR_COLORS["NVIDIA"], "color": "#3F6212"},
    "AMD": {"fc": "#FDECEC", "ec": VENDOR_COLORS["AMD"], "color": "#991B1B"},
    "INTEL": {"fc": "#E6F2FA", "ec": VENDOR_COLORS["INTEL"], "color": "#004B87"},
    "LSFG": {"fc": "#FEFCE8", "ec": "#C9B800", "color": "#713F12"},
    "OTHER": {"fc": "#E0F2F1", "ec": "#0D9488", "color": "#115E59"},
}


# --- Low-Level Hex / RGB / Contrast Utilities ---


def hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = str(hex_color or "").strip().lstrip("#")
    if len(h) != 6:
        return (0.5, 0.5, 0.5)
    try:
        return int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0
    except ValueError:
        return (0.5, 0.5, 0.5)


def rgb01_to_hex(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r * 255.0))))
    gi = max(0, min(255, int(round(g * 255.0))))
    bi = max(0, min(255, int(round(b * 255.0))))
    return f"#{ri:02X}{gi:02X}{bi:02X}"


def is_dark_hex(hex_color: str) -> bool:
    h = str(hex_color or "").strip().lstrip("#")
    if len(h) != 6:
        return False
    r, g, b = hex_to_rgb01(hex_color)
    return (0.299 * r + 0.587 * g + 0.114 * b) < (140.0 / 255.0)


def contrasting_ink(hex_color: str) -> str:
    """Return high-contrast text hex (#FFFFFF or #111827) for a given background hex."""
    return INK_ON_DARK if is_dark_hex(hex_color) else INK_ON_LIGHT


def contrast_vendor_color(hex_color: str, *, dark_mode: bool = True) -> str:
    """Keep vivid yellow tones (e.g., LSFG #FFFF00 or shifted variants) legible on light backgrounds."""
    if dark_mode:
        return hex_color
    h = str(hex_color or "").strip().lstrip("#")
    if len(h) != 6:
        return hex_color
    r, g, b = hex_to_rgb01(hex_color)
    if r > 0.85 and g > 0.80 and b < 0.25:
        if h.upper() == "FFFF00":
            return "#B5A400"
        return f"#{int(r * 181):02X}{int(g * 164):02X}{int(b * 164):02X}"
    return hex_color


# --- Vendor Family Resolution ---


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


def bar_color_for_case(tc: dict[str, Any]) -> str:
    """Return the canonical base vendor hex color for a test case (or slate for Baseline)."""
    fg_stages = fg_stages_for_case(tc)
    fg_tech = tc.get("fg_technology")
    if not fg_tech and not fg_stages:
        # If there is a non-Native reconstruction stage, use its vendor color; otherwise neutral Baseline
        stack = tc.get("tech_stack") or []
        ups_stages = [
            s
            for s in stack
            if is_reconstruction_tech(s)
            and str(s.get("technology_name") or "").strip().lower() != "native"
        ]
        if ups_stages:
            primary_ups = ups_stages[0]
            family = vendor_family_for_tech(primary_ups.get("technology_name"), vendor=primary_ups.get("vendor"))
            return VENDOR_COLORS.get(family, VENDOR_COLORS["OTHER"])
        return BASELINE_COLORS["with_lat_tech"] if tc.get("tested_latency_reduction_tech") else BASELINE_COLORS["plain"]

    vendor = None
    if fg_stages:
        vendor = fg_stages[-1].get("vendor")
        fg_tech = fg_tech or fg_stages[-1].get("technology_name")
    family = vendor_family_for_tech(fg_tech, vendor=vendor)
    return VENDOR_COLORS.get(family, VENDOR_COLORS["OTHER"])


def vendor_pill_style(family: str, *, dark_mode: bool = True) -> dict[str, str]:
    """Return Chart Studio Matplotlib pill colors (fc, ec, color) for a vendor family."""
    table = _VENDOR_PILL_STYLES_DARK if dark_mode else _VENDOR_PILL_STYLES_LIGHT
    return dict(table.get(family, table["OTHER"]))


def scaling_palette(*, dark_mode: bool = True) -> tuple[str, ...]:
    return SCALING_PALETTE_DARK if dark_mode else SCALING_PALETTE_LIGHT


# --- Deterministic Outliner / Workbench Role + (Tech, Version) Shading ---


def _deterministic_version_hue_offset(
    tech_name: str,
    version_key: str,
    distinct_versions: list[str] | None,
) -> float:
    """Compute a deterministic hue offset (in [0, 1) turns) keyed strictly by (tech, version), never row index."""
    v_clean = str(version_key or "").strip()
    if not v_clean:
        return 0.0

    if distinct_versions is not None:
        ordered = sorted({str(v).strip() for v in distinct_versions if str(v).strip()})
        if len(ordered) < 2 or v_clean not in ordered:
            return 0.0
        idx = ordered.index(v_clean)
        frac = idx / float(len(ordered) - 1)  # 0.0 .. 1.0
        # Spread ±22.5° (total 45° span) around the role hue so distinct versions pop at a glance
        return (frac - 0.5) * (45.0 / 360.0)

    # Standalone (tech, version) call without explicit group list: deterministic hash into distinct slots
    digest = hashlib.sha256(f"{tech_name.strip().upper()}::{v_clean}".encode("utf-8")).digest()
    slots_deg = (-22.0, -11.0, 11.0, 22.0)
    return slots_deg[digest[0] % len(slots_deg)] / 360.0


def resolve_tech_pill_colors(
    tech_name: str | None,
    role: str,
    *,
    vendor: str | None = None,
    version_key: str | None = None,
    distinct_versions: list[str] | None = None,
    dark_mode: bool = True,
) -> dict[str, str]:
    """Derive deterministic pill colors from VENDOR_COLORS with fixed role and optional (tech, version) shifts.

    - ``fg`` (Frame Generation): base vendor color.
    - ``warp`` (Frame Warp / Reprojection): fixed +20° hue shift from vendor base.
    - ``upscaling`` (Super Resolution): fixed -28° hue shift (crisp distinct tint; neutral slate for Native).
    - ``denoiser`` (Ray Reconstruction / Denoiser): fixed +42° hue shift with moderated saturation.
    - ``latency`` (Latency Tech): muted / desaturated tint of vendor base.
    - ``baseline``: neutral slate.
    - When ``version_key`` is supplied (with 2+ ``distinct_versions`` in the group, or standalone),
      applies a deterministic HSL hue shift keyed by ``(tech, version)`` — never by row index.
    """
    r_norm = str(role or "fg").strip().lower()
    if (
        r_norm == "baseline"
        or not str(tech_name or "").strip()
        or (r_norm == "upscaling" and str(tech_name or "").strip().lower() == "native")
    ):
        if dark_mode:
            return {
                "accent": BASELINE_COLORS["plain"],
                "bg": "rgba(144, 164, 174, 0.14)",
                "border": "rgba(144, 164, 174, 0.36)",
                "text": "#CFD8DC",
            }
        return {
            "accent": BASELINE_COLORS["plain"],
            "bg": "#ECEFF1",
            "border": "#B0BEC5",
            "text": "#37474F",
        }

    family = vendor_family_for_tech(tech_name, vendor=vendor)
    base_hex = VENDOR_COLORS.get(family, VENDOR_COLORS["OTHER"])
    r0, g0, b0 = hex_to_rgb01(base_hex)
    h, l, s = colorsys.rgb_to_hls(r0, g0, b0)

    if r_norm == "warp":
        role_h = (h + 20.0 / 360.0) % 1.0
        role_l, role_s = l, s
    elif r_norm == "upscaling":
        role_h = (h - 28.0 / 360.0) % 1.0
        role_s = max(0.32, min(0.88, s * 0.85))
        role_l = max(0.38, min(0.54, l))
    elif r_norm == "denoiser":
        role_h = (h + 42.0 / 360.0) % 1.0
        role_s = max(0.28, min(0.75, s * 0.72))
        role_l = max(0.40, min(0.56, l))
    elif r_norm == "latency":
        role_h = h
        role_s = max(0.20, min(0.45, s * 0.42))
        role_l = max(0.36, min(0.54, l))
    else:
        role_h, role_l, role_s = h, l, s

    if version_key:
        dh = _deterministic_version_hue_offset(str(tech_name), version_key, distinct_versions)
        role_h = (role_h + dh) % 1.0

    accent_hex = rgb01_to_hex(*colorsys.hls_to_rgb(role_h, role_l, role_s))
    if dark_mode:
        ar_f, ag_f, ab_f = colorsys.hls_to_rgb(role_h, max(0.42, min(0.62, role_l)), role_s)
        ar, ag, ab = int(round(ar_f * 255)), int(round(ag_f * 255)), int(round(ab_f * 255))
        bg_alpha = 0.12 if r_norm == "latency" else 0.17
        bd_alpha = 0.34 if r_norm == "latency" else 0.48
        txt_l = 0.66 if r_norm == "latency" else 0.72
        txt_s = min(role_s, 0.42 if r_norm == "latency" else 0.88)
        txt_hex = rgb01_to_hex(*colorsys.hls_to_rgb(role_h, txt_l, txt_s))
        return {
            "accent": accent_hex,
            "bg": f"rgba({ar}, {ag}, {ab}, {bg_alpha})",
            "border": f"rgba({ar}, {ag}, {ab}, {bd_alpha})",
            "text": txt_hex,
        }

    bg_s = min(role_s, 0.28 if r_norm == "latency" else 0.56)
    bg_hex = rgb01_to_hex(*colorsys.hls_to_rgb(role_h, 0.94, bg_s))
    bd_l = 0.62 if r_norm == "latency" else 0.46
    bd_s = min(role_s, 0.36 if r_norm == "latency" else 0.75)
    bd_hex = rgb01_to_hex(*colorsys.hls_to_rgb(role_h, bd_l, bd_s))
    txt_l = 0.34 if r_norm == "latency" else 0.25
    txt_s = min(role_s, 0.40 if r_norm == "latency" else 0.88)
    txt_hex = rgb01_to_hex(*colorsys.hls_to_rgb(role_h, txt_l, txt_s))
    return {
        "accent": contrast_vendor_color(accent_hex, dark_mode=False),
        "bg": bg_hex,
        "border": bd_hex,
        "text": txt_hex,
    }


def pill_style_css(colors: dict[str, str]) -> str:
    return f"background: {colors['bg']}; border-color: {colors['border']}; color: {colors['text']};"


# --- Centralized Overlay & Shared Tag/Status Palettes (Single Source of Truth) ---

_RGBA_RE = re.compile(
    r"^\s*rgba?\(\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)"
    r"(?:\s*,\s*([0-9]+(?:\.[0-9]+)?))?\s*\)\s*$",
    re.IGNORECASE,
)


def css_color_to_hex(color: str, *, fallback: str = "#D4D4D8") -> str:
    """Convert CSS `#RGB`/`#RRGGBB`/`#RRGGBBAA` or `rgba(r,g,b,a)` to canonical `#RRGGBB` or `#RRGGBBAA` hex."""
    raw = str(color or "").strip()
    if not raw:
        return fallback
    if raw.startswith("#"):
        h = raw[1:]
        if len(h) == 3:
            return "#" + "".join(c * 2 for c in h).upper()
        if len(h) in (6, 8):
            return "#" + h.upper()
        return fallback
    m = _RGBA_RE.match(raw)
    if m:
        r = max(0, min(255, int(round(float(m.group(1))))))
        g = max(0, min(255, int(round(float(m.group(2))))))
        b = max(0, min(255, int(round(float(m.group(3))))))
        if m.group(4) is None:
            return f"#{r:02X}{g:02X}{b:02X}"
        a = max(0, min(255, int(round(float(m.group(4)) * 255.0))))
        return f"#{r:02X}{g:02X}{b:02X}{a:02X}"
    return fallback


OVERLAY_TAG_TONES_DARK: dict[str, dict[str, str]] = {
    "ll-tag-dxgi":    {"bg": "rgba(32, 201, 151, 0.13)",  "border": "rgba(32, 201, 151, 0.38)",  "fg": "#63E6BE"},
    "ll-tag-wgc":     {"bg": "rgba(186, 104, 200, 0.15)", "border": "rgba(186, 104, 200, 0.42)", "fg": "#CE93D8"},
    "ll-tag-qt0":     {"bg": "rgba(41, 182, 246, 0.13)",  "border": "rgba(41, 182, 246, 0.38)",  "fg": "#81D4FA"},
    "ll-tag-qt1":     {"bg": "rgba(245, 166, 35, 0.13)",  "border": "rgba(245, 166, 35, 0.38)",  "fg": "#FFD54F"},
    "ll-tag-qt2":     {"bg": "rgba(239, 83, 80, 0.15)",   "border": "rgba(239, 83, 80, 0.42)",   "fg": "#EF9A9A"},
    "ll-tag-stim":    {"bg": "rgba(121, 134, 203, 0.16)", "border": "rgba(121, 134, 203, 0.44)", "fg": "#9FA8DA"},
    "ll-tag-sync":    {"bg": "rgba(20, 184, 166, 0.15)",  "border": "rgba(45, 212, 191, 0.44)",  "fg": "#5EEAD4"},
    "ll-tag-preset":  {"bg": "rgba(192, 132, 252, 0.15)", "border": "rgba(192, 132, 252, 0.42)", "fg": "#D8B4FE"},
    "ll-tag-setting": {"bg": "rgba(251, 146, 60, 0.14)",  "border": "rgba(251, 146, 60, 0.42)",  "fg": "#FDBA74"},
    "ll-tag-neutral": {"bg": "#2D2D30",                   "border": "#45454A",                   "fg": "#D4D4D8"},
    "ll-badge-info":  {"bg": "rgba(41, 182, 246, 0.13)",  "border": "rgba(41, 182, 246, 0.40)",  "fg": "#7DD3FC"},
    "ll-badge-ok":    {"bg": "rgba(32, 201, 151, 0.14)",  "border": "rgba(32, 201, 151, 0.42)",  "fg": "#5EEAD4"},
}

OVERLAY_STATUS_STYLES: dict[str, dict[str, str]] = {
    "IDLE":      {"bg": "#2D2D30EB", "border": "#45454AF2", "fg": "#A0A0A8", "dot": "#76767F"},
    "LIVE":      {"bg": "#20C99724", "border": "#20C99770", "fg": "#5EEAD4", "dot": "#69F0AE"},
    "ARMED":     {"bg": "#F5A62326", "border": "#F5A6237A", "fg": "#FCD34D", "dot": "#FFD54F"},
    "QUICK ARM": {"bg": "#06B6D429", "border": "#22D3EE88", "fg": "#67E8F9", "dot": "#22D3EE"},
    "CAPTURING": {"bg": "#EF535029", "border": "#EF535080", "fg": "#FF8A80", "dot": "#EF5350"},
    "COOLDOWN":  {"bg": "#29B6F624", "border": "#29B6F670", "fg": "#7DD3FC", "dot": "#29B6F6"},
    "SAVED":     {"bg": "#20C99724", "border": "#20C99770", "fg": "#5EEAD4", "dot": "#69F0AE"},
}

OVERLAY_GRAPH_COLORS: dict[str, str] = {
    "present":      "#2E86DE",  # Back Porch blue (Present Frametime — drawn behind)
    "display":      "#FFFFFF",  # Crisp white (Display Frametime — drawn in front)
    "bg":           "#141417F0",
    "border":       "#323238",
    "grid":         "#6E6E7873",
    "axis_text":    "#8E8E98",
    "frozen_fg":    "#FCD34D",
    "clip_display": "#EF4444",  # Bright red-orange clip pip & badge (real display hitch)
    "clip_present": "#F59E0B",  # Warm amber clip pip & badge (present-only spike)
}

OVERLAY_SOURCE_COLORS: dict[str, str] = {
    "ok":     "#69F0AE",
    "active": "#2196F3",
    "warn":   "#FFD54F",
    "error":  "#FF8A80",
    "muted":  "#76767F",
}

OVERLAY_STAT_COLORS: dict[str, str] = {
    "primary":  "#E8E8EA",
    "muted":    "#A0A0A8",
    "positive": "#5EEAD4",
    "e2e":      PIPELINE_STAGE_COLORS["e2e_total"],
    "pc":       PIPELINE_STAGE_COLORS["pc_total"],
    "warn":     "#FCD34D",
}

OVERLAY_WARNING_BANNER_STYLE: dict[str, str] = {
    "bg":     "#362812EB",  # Dark Workbench warn_bg @ ~92% alpha
    "border": "#F5A62380",  # --ll-warning-border
    "fg":     "#FCD34D",    # warn_text
}

OVERLAY_INFO_BANNER_STYLE: dict[str, str] = {
    "bg":     "#12263BEB",  # Calm translucent blue info fill @ ~92% alpha
    "border": "#3B82F6CC",  # Crisp sky/blue border
    "fg":     "#93C5FD",    # Light-blue readable text
}

OVERLAY_STALL_BANNER_STYLE: dict[str, str] = {
    "bg":     "#3B1814EB",  # High-contrast amber-red alert fill @ ~92% alpha
    "border": "#EF4444CC",  # Crisp red-amber border
    "fg":     "#FCA5A5",    # High-contrast alert text
}


def format_stage_pill_spec(
    stage: dict[str, Any],
    invariants: dict[str, Any] | None = None,
) -> tuple[str, str, list[tuple[str, str]]]:
    """Pure single-source-of-truth formatter for one pipeline stage pill + varying extra tags.

    Returns ``(pill_label, tooltip_text, varying_extra_tags)`` where each extra tag is
    ``(label_text, tone_class)`` (e.g. ``'ll-tag-dxgi'``, ``'ll-tag-qt0'``, ``'ll-tag-neutral'``).
    """
    tech = str(stage.get("technology_name") or "").strip()
    factor = fg_factor_label(stage.get("mode"), stage.get("multiplier"), stage.get("target_fps"))
    base = f"{tech} {factor}".strip()
    t_key = tech.upper()
    inv = (invariants or {}).get("tech_invariants", {}).get(t_key, {}) if invariants is not None else {}

    app_ver = str(stage.get("app_version") or "").strip() or None
    model_ver = str(stage.get("model_version") or "").strip() or None
    preset = format_quality_preset(stage.get("quality_preset"))
    ex = scalar_extra_params(stage.get("extra_params"))

    tip_parts: list[str] = [base]
    app_lbl, model_lbl = fg_version_parts(tech, app_ver, model_ver, sep=" ")
    if app_lbl:
        tip_parts.append(app_lbl)
    if model_lbl:
        tip_parts.append(model_lbl)
    if preset:
        tip_parts.append(preset)
    if ex.get("capture_api"):
        tip_parts.append(ex["capture_api"])
    if ex.get("queue_target") is not None:
        tip_parts.append(f"QT={ex['queue_target']}")
    if ex.get("flow_scale") is not None:
        tip_parts.append(f"FS={ex['flow_scale']}%")
    for k, v in ex.items():
        if k not in {"capture_api", "queue_target", "flow_scale"}:
            v_short = v[:21] + "..." if len(v) > 24 else v
            tip_parts.append(f"{k}={v_short}")
    tooltip = " · ".join(tip_parts)

    show_app = bool(app_ver) and inv.get("app_version") is None
    show_model = bool(model_ver) and inv.get("model_version") is None
    show_preset = bool(preset) and inv.get("quality_preset") is None

    inline_bits: list[str] = []
    if show_app and show_model:
        inline_bits.append(f"{app_ver} / {model_ver}")
    elif show_app and app_ver:
        inline_bits.append(app_ver)
    elif show_model and model_ver:
        inline_bits.append(model_ver)
    if show_preset and preset:
        inline_bits.append(preset)

    pill_label = f"{base} {' '.join(inline_bits)}" if inline_bits else base

    inv_ex = inv.get("extra_params") or {}
    extra_tags: list[tuple[str, str]] = []
    if ex.get("capture_api") and "capture_api" not in inv_ex:
        api_val = ex["capture_api"]
        api_cls = {"DXGI": "ll-tag-dxgi", "WGC": "ll-tag-wgc"}.get(api_val, "ll-tag-neutral")
        extra_tags.append((api_val, api_cls))
    if ex.get("queue_target") is not None and "queue_target" not in inv_ex:
        try:
            qt = int(float(ex["queue_target"]))
            qt_cls = "ll-tag-qt0" if qt <= 0 else ("ll-tag-qt1" if qt == 1 else "ll-tag-qt2")
        except (TypeError, ValueError):
            qt_cls = "ll-tag-neutral"
        extra_tags.append((f"QT={ex['queue_target']}", qt_cls))
    if ex.get("flow_scale") is not None and "flow_scale" not in inv_ex:
        extra_tags.append((f"FS={ex['flow_scale']}%", "ll-tag-neutral"))
    for k, v in ex.items():
        if k not in {"capture_api", "queue_target", "flow_scale"} and k not in inv_ex:
            v_short = v[:21] + "..." if len(v) > 24 else v
            extra_tags.append((f"{k}={v_short}", "ll-tag-neutral"))

    return pill_label, tooltip, extra_tags


def _stage_pill_colors_for_group(
    stage: dict[str, Any],
    role: str,
    invariants: dict[str, Any] | None,
    *,
    dark_mode: bool,
) -> dict[str, str]:
    tech_name = stage.get("technology_name")
    t_key = str(tech_name or "").strip().upper()
    t_inv = (invariants or {}).get("tech_invariants", {}).get(t_key, {}) if invariants is not None else {}
    distinct_vers = t_inv.get("distinct_versions") if t_inv.get("has_multiple_versions") else None
    ver_key = stage_version_key(stage) if distinct_vers else None
    return resolve_tech_pill_colors(
        tech_name,
        role,
        vendor=stage.get("vendor"),
        version_key=ver_key,
        distinct_versions=distinct_vers,
        dark_mode=dark_mode,
    )


def build_case_pill_specs(
    tc: dict[str, Any],
    *,
    invariants: dict[str, Any] | None = None,
    dark_mode: bool = True,
    show_scene_tag: bool = True,
    hoisted_dimensions: set[str] | frozenset[str] | None = None,
    varying_hw_profile_pills: Sequence[Mapping[str, Any]] | None = None,
    include_run_counter: bool = False,
    run_count: int | None = None,
    target_runs: int | None = None,
) -> list[dict[str, Any]]:
    """Build canonical Workbench case pill descriptors (text, colors, CSS classes, tooltips).

    Shared single source of truth used by both Workbench (`ui/helpers.py:render_pipeline_tech_tags`)
    and the Native DirectComposition Overlay (`capture/overlay_client.py`).
    """
    ups_stages = upscaling_stages_for_case(tc)
    den_stages = denoiser_stages_for_case(tc)
    fg_stages = fg_stages_or_fallback(tc)
    lat_stages = lat_stages_for_case(tc)
    stim = str(tc.get("input_stimulus") or "CLICK").upper()
    stim_lbl = stimulus_label(stim, tc.get("input_action"))
    common_stim = (invariants or {}).get("common_stimulus")
    show_stim = (stim != "CLICK") and (common_stim is None or common_stim != stim_lbl)

    app_ver = str(tc.get("app_version_label") or tc.get("app_version") or "").strip()
    show_app_ver = bool(app_ver) and (invariants is None or bool(invariants.get("app_version_varies")))

    hoisted = frozenset(hoisted_dimensions or ())
    scene_name = str(tc.get("scene_name") or "").strip()
    show_scene = (
        show_scene_tag
        and ("scene" not in hoisted)
        and bool(scene_name)
        and (invariants is None or bool(invariants.get("scene_varies")))
    )

    comp_badges = tc.get("component_profile_badges") if isinstance(tc.get("component_profile_badges"), dict) else {}
    varying_doms = (
        set(invariants.get("varying_component_domains") or ())
        if invariants is not None
        else {"motherboard", "ram", "cpu", "gpu"}
    )
    visible_comp_domains = (
        []
        if "hw_profile" in hoisted
        else [
            dom for dom in ("motherboard", "ram", "cpu", "gpu")
            if str(comp_badges.get(dom) or "").strip() and (invariants is None or dom in varying_doms)
        ]
    )

    show_ups = bool(ups_stages) and (invariants is None or bool(invariants.get("upscaling_varies")))
    show_den = bool(den_stages) and (invariants is None or bool(invariants.get("denoiser_varies")))

    setting_diff_tokens: list[str] = []
    if invariants is not None:
        cid = int(tc["id"]) if tc.get("id") not in (None, "") else -1
        for entry in (invariants.get("case_setting_diffs") or {}).get(cid) or []:
            tok = str(entry.get("token") or "").strip()
            if tok:
                setting_diff_tokens.append(tok)
    else:
        ov_dict = parse_json_dict(tc.get("setting_overrides_json"))
        for k, v in sorted(ov_dict.items()):
            tok = format_setting_token(k, v)
            if tok:
                setting_diff_tokens.append(tok)

    pills: list[dict[str, Any]] = []

    def _add_tone_pill(
        text: str,
        tone_key: str,
        *,
        extra_cls: str = "",
        tooltip: str | None = None,
        group: str = "pipeline",
    ) -> None:
        tone = OVERLAY_TAG_TONES_DARK.get(tone_key, OVERLAY_TAG_TONES_DARK["ll-tag-neutral"])
        cls_parts = ["ll-tag"]
        if extra_cls:
            cls_parts.append(extra_cls)
        cls_parts.append(tone_key)
        pills.append(
            {
                "text": text,
                "bg": css_color_to_hex(tone["bg"]),
                "border": css_color_to_hex(tone["border"]),
                "fg": css_color_to_hex(tone["fg"]),
                "css_class": " ".join(cls_parts),
                "css_style": None,
                "tooltip": tooltip,
                "group": group,
            }
        )

    def _add_color_pill(
        text: str,
        clrs: dict[str, str],
        *,
        tooltip: str | None = None,
        group: str = "pipeline",
    ) -> None:
        pills.append(
            {
                "text": text,
                "bg": css_color_to_hex(clrs["bg"]),
                "border": css_color_to_hex(clrs["border"]),
                "fg": css_color_to_hex(clrs["text"]),
                "css_class": "ll-tag",
                "css_style": pill_style_css(clrs),
                "tooltip": tooltip,
                "group": group,
            }
        )

    if show_app_ver:
        _add_tone_pill(f"v{app_ver}", "ll-tag-neutral", extra_cls="ll-num")

    if show_scene:
        sc_tip = str(tc.get("scene_load_profile") or "").strip()
        sc_notes = str(tc.get("scene_route_notes") or "").strip()
        full_sc_tip = " · ".join(p for p in (scene_name, sc_tip) if p)
        if sc_notes:
            full_sc_tip = f"{full_sc_tip}\n{sc_notes}"
        _add_tone_pill(scene_name, "ll-badge-info", tooltip=full_sc_tip if (sc_tip or sc_notes) else None)

    dom_tones = {
        "motherboard": "ll-tag-neutral",
        "ram": "ll-tag-qt1",
        "cpu": "ll-tag-qt2",
        "gpu": "ll-tag-qt0",
        "default": "ll-tag-neutral",
    }
    if varying_hw_profile_pills and "hw_profile" not in hoisted:
        for vp in varying_hw_profile_pills:
            p_txt = str(vp.get("text") or "").strip()
            if not p_txt:
                continue
            p_dom = str(vp.get("domain") or "default").strip().lower()
            p_tip = str(vp.get("tooltip") or "").strip() or None
            _add_tone_pill(
                p_txt,
                dom_tones.get(p_dom, "ll-tag-neutral"),
                extra_cls="ll-tag-mono",
                tooltip=p_tip,
                group="hardware",
            )
    elif visible_comp_domains:
        dom_short = {"motherboard": "MB", "ram": "RAM", "cpu": "CPU", "gpu": "GPU"}
        interactions = tc.get("profile_interactions") if isinstance(tc.get("profile_interactions"), list) else []
        comp_profs = tc.get("component_profiles") if isinstance(tc.get("component_profiles"), dict) else {}
        for dom in visible_comp_domains:
            badge_txt = str(comp_badges.get(dom) or "").strip()
            p_obj = comp_profs.get(dom) if isinstance(comp_profs.get(dom), dict) else {}
            sat_d = p_obj.get("satellite") if isinstance(p_obj.get("satellite"), dict) else {}
            tip_bits: list[str] = [f"{dom_short[dom]}: {badge_txt}"]
            if dom == "ram" and sat_d.get("primary_timings"):
                tip_bits.append(f"Timings: {sat_d['primary_timings']}")
            if dom == "motherboard" and sat_d.get("bclk_mhz"):
                tip_bits.append(f"BCLK: {sat_d['bclk_mhz']} MHz ({sat_d.get('bclk_mode') or 'unspecified'})")
            if interactions and dom in ("motherboard", "ram"):
                tip_bits.extend(str(ix) for ix in interactions)
            _add_tone_pill(
                f"{dom_short[dom]}: {badge_txt}" if len(visible_comp_domains) > 1 else badge_txt,
                dom_tones.get(dom, "ll-tag-qt1"),
                extra_cls="ll-tag-mono",
                tooltip="\n".join(tip_bits) if len(tip_bits) > 1 else None,
                group="hardware",
            )

    if show_ups:
        for st in ups_stages:
            role = tech_role_for_stage(st)
            clrs = _stage_pill_colors_for_group(st, role, invariants, dark_mode=dark_mode)
            pill_txt = format_upscaling_stage_label(st, invariants=invariants)
            full_tip = format_upscaling_stage_label(st, invariants=None)
            _add_color_pill(pill_txt, clrs, tooltip=full_tip or None)

    if show_den:
        for st in den_stages:
            clrs = _stage_pill_colors_for_group(st, "denoiser", invariants, dark_mode=dark_mode)
            pill_txt = format_upscaling_stage_label(st, invariants=invariants)
            full_tip = format_upscaling_stage_label(st, invariants=None)
            _add_color_pill(pill_txt, clrs, tooltip=full_tip or None)

    for st in fg_stages:
        role = tech_role_for_stage(st)
        clrs = _stage_pill_colors_for_group(st, role, invariants, dark_mode=dark_mode)
        pill_txt, tip_txt, extra_tags = format_stage_pill_spec(st, invariants=invariants)
        _add_color_pill(pill_txt, clrs, tooltip=tip_txt or None)
        for tag_txt, tone_cls in extra_tags:
            _add_tone_pill(tag_txt, tone_cls, extra_cls="ll-tag-mono")

    if lat_stages:
        for st in lat_stages:
            clrs = _stage_pill_colors_for_group(st, "latency", invariants, dark_mode=dark_mode)
            pill_txt, tip_txt, extra_tags = format_stage_pill_spec(st, invariants=invariants)
            _add_color_pill(pill_txt, clrs, tooltip=tip_txt or None)
            for tag_txt, tone_cls in extra_tags:
                _add_tone_pill(tag_txt, tone_cls, extra_cls="ll-tag-mono")
    elif tc.get("tested_latency_reduction_tech"):
        for part in str(tc["tested_latency_reduction_tech"]).split(" + "):
            tok = part.strip()
            if tok:
                clrs = resolve_tech_pill_colors(tok, "latency", dark_mode=dark_mode)
                _add_color_pill(tok, clrs)

    for s_tok in setting_diff_tokens:
        _add_tone_pill(s_tok, "ll-tag-stim")

    if show_stim:
        _add_tone_pill(stim_lbl, "ll-tag-stim")

    if include_run_counter:
        rc = run_count if run_count is not None else tc.get("run_count")
        tr = target_runs if target_runs is not None else tc.get("target_runs_per_case")
        if rc is not None:
            rc_i = max(0, int(rc))
            tr_i = max(0, int(tr)) if tr not in (None, "") else 0
            if tr_i > 0:
                tone = "ll-badge-ok" if rc_i >= tr_i else "ll-tag-neutral"
                _add_tone_pill(f"Run {rc_i}/{tr_i}", tone, extra_cls="ll-num")
            else:
                _add_tone_pill(f"{rc_i} runs", "ll-tag-neutral", extra_cls="ll-num")

    return pills


# --- Procedural HSL Shifts (Chart Studio Bars / Range) ---


def case_vendor_variant_key(tc: dict[str, Any]) -> tuple[tuple[str, ...], ...]:
    """Semantic variant key per FG/warp/reconstruction case: distinguishes stacked techs, versions, presets & variants."""
    stages = fg_stages_or_fallback(tc)
    if not stages:
        stages = [
            s
            for s in (tc.get("tech_stack") or [])
            if is_reconstruction_tech(s)
            and str(s.get("technology_name") or "").strip().lower() != "native"
        ]
    return tuple(
        (
            str(st.get("technology_name") or "").strip().upper(),
            str(st.get("app_version") or "").strip(),
            str(st.get("model_version") or "").strip(),
            str(format_model_preset(st.get("model_preset")) or format_quality_preset(st.get("quality_preset")) or "").strip(),
            str(st.get("model_variant") or "").strip(),
            str(st.get("instruction") or "").strip(),
        )
        for st in stages
    )


def shift_hex_color(
    base_hex: str,
    *,
    variant_idx: int,
    variant_count: int,
    mode: str,
    magnitude: float,
    direction: int = 1,
) -> str:
    """Apply a procedural Hue / Saturation / Luminosity shift across variants of a vendor base color."""
    if variant_count <= 1 or magnitude <= 0.0:
        return base_hex

    r, g, b = hex_to_rgb01(base_hex)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    mag = max(0.0, min(1.0, float(magnitude)))
    frac = variant_idx / float(variant_count - 1)
    dir_sign = -1 if int(direction) < 0 else (1 if int(direction) > 0 else 0)

    if mode == "saturation":
        span = 0.72 * mag
        if dir_sign < 0:
            lo_s = max(0.12, s - span)
            new_s = s - frac * (s - lo_s)
        elif dir_sign > 0:
            hi_s = min(1.0, s + span)
            lo_s = max(0.12, hi_s - span)
            new_s = lo_s + frac * (hi_s - lo_s)
        else:
            half = 0.5 * span
            hi_s = min(1.0, s + half)
            lo_s = max(0.12, hi_s - span)
            hi_s = min(1.0, lo_s + span)
            new_s = lo_s + frac * (hi_s - lo_s)
        nr, ng, nb = colorsys.hls_to_rgb(h, l, max(0.08, min(1.0, new_s)))
        return rgb01_to_hex(nr, ng, nb)

    if mode == "luminosity":
        span = 0.32 * mag
        if dir_sign < 0:
            lo_l = max(0.18, l - span)
            new_l = l - frac * (l - lo_l)
        elif dir_sign > 0:
            hi_l = min(0.80, l + span)
            new_l = l + frac * (hi_l - l)
        else:
            half = 0.5 * span
            hi_l = min(0.80, l + half)
            lo_l = max(0.18, hi_l - span)
            hi_l = min(0.80, lo_l + span)
            new_l = lo_l + frac * (hi_l - lo_l)
        nr, ng, nb = colorsys.hls_to_rgb(h, max(0.18, min(0.80, new_l)), s)
        return rgb01_to_hex(nr, ng, nb)

    max_dh = 0.18 * mag
    if dir_sign == 0:
        new_h = (h + (frac - 0.5) * max_dh) % 1.0
    else:
        new_h = (h + dir_sign * max_dh * frac) % 1.0
    nr, ng, nb = colorsys.hls_to_rgb(new_h, l, s)
    return rgb01_to_hex(nr, ng, nb)


def resolve_vendor_colors(
    cases: list[dict[str, Any]],
    *,
    enabled: bool = False,
    mode: str = "hue",
    magnitude: float = 0.35,
    direction: int = 1,
) -> list[str]:
    """Return per-case vendor colors for Chart Studio, optionally applying procedural HSL shifts."""
    base_colors = [bar_color_for_case(tc) for tc in cases]
    if not enabled or magnitude <= 0.0:
        return base_colors

    variants_by_hex: dict[str, list[tuple[tuple[str, str, str, str], ...]]] = {}
    case_vkeys: list[tuple[tuple[str, str, str, str], ...] | None] = []
    for tc, bhex in zip(cases, base_colors):
        vkey = case_vendor_variant_key(tc)
        if not vkey:
            case_vkeys.append(None)
            continue
        case_vkeys.append(vkey)
        bucket = variants_by_hex.setdefault(bhex.upper(), [])
        if vkey not in bucket:
            bucket.append(vkey)

    rank_by_hex: dict[str, dict[tuple[tuple[str, str, str, str], ...], int]] = {}
    for hx, vlist in variants_by_hex.items():
        ordered = sorted(vlist, key=lambda vk: (len(vk), vk))
        rank_by_hex[hx] = {vk: i for i, vk in enumerate(ordered)}

    out: list[str] = []
    for bhex, vkey in zip(base_colors, case_vkeys):
        if vkey is None:
            out.append(bhex)
            continue
        ranks = rank_by_hex.get(bhex.upper(), {})
        if len(ranks) <= 1:
            out.append(bhex)
            continue
        out.append(
            shift_hex_color(
                bhex,
                variant_idx=ranks[vkey],
                variant_count=len(ranks),
                mode=mode,
                magnitude=magnitude,
                direction=direction,
            )
        )
    return out


def resolve_scaling_series_colors(
    series_list: list[tuple[str, str, list[dict[str, Any]]]],
    *,
    color_style: str = "vendor",
    dark_mode: bool = True,
    shift_enabled: bool = False,
    shift_mode: str = "hue",
    shift_magnitude: float = 0.45,
    shift_direction: int = 1,
    custom_series_colors: dict[str, str] | None = None,
) -> list[str]:
    """Resolve per-series hex colors for Scaling / Scaling CI Bands charts.

    - ``vendor``: canonical vendor color per series (with optional procedural HSL shift
      across same-vendor series, identical to Horizontal Bars).
    - ``palette``: high-contrast categorical scaling palette (legacy/distinct mode).
    - ``custom``: per-series custom hex overrides falling back to vendor colors.
    """
    style = str(color_style or "vendor").strip().lower()

    if style == "palette":
        palette = list(scaling_palette(dark_mode=dark_mode))
        techs = {str(grp[2][0].get("fg_technology") or "").upper() for grp in series_list if grp[2]}
        single_vendor = len(techs) <= 1
        colors: list[str] = []
        used: set[str] = set()
        pal_idx = 0
        for _, _, grp_cases in series_list:
            if not single_vendor and grp_cases:
                vendor_clr = contrast_vendor_color(bar_color_for_case(grp_cases[0]), dark_mode=dark_mode)
                if vendor_clr not in used:
                    colors.append(vendor_clr)
                    used.add(vendor_clr)
                    continue
            while pal_idx < len(palette) and palette[pal_idx] in used:
                pal_idx += 1
            clr = palette[pal_idx % len(palette)]
            pal_idx += 1
            colors.append(clr)
            used.add(clr)
        return colors

    # Base vendor colors (with optional procedural HSL shift across same-vendor series)
    base_hexes: list[str] = [
        bar_color_for_case(grp_cases[0]) if grp_cases else VENDOR_COLORS["OTHER"]
        for _, _, grp_cases in series_list
    ]
    vendor_resolved: list[str] = list(base_hexes)
    if shift_enabled and float(shift_magnitude) > 0.0:
        indices_by_hex: dict[str, list[int]] = {}
        for idx, bhex in enumerate(base_hexes):
            indices_by_hex.setdefault(bhex.upper(), []).append(idx)
        for idxs in indices_by_hex.values():
            count = len(idxs)
            if count <= 1:
                continue
            for v_pos, s_idx in enumerate(idxs):
                vendor_resolved[s_idx] = shift_hex_color(
                    base_hexes[s_idx],
                    variant_idx=v_pos,
                    variant_count=count,
                    mode=shift_mode,
                    magnitude=shift_magnitude,
                    direction=shift_direction,
                )

    vendor_resolved = [contrast_vendor_color(c, dark_mode=dark_mode) for c in vendor_resolved]

    if style == "custom":
        overrides = custom_series_colors or {}
        out: list[str] = []
        for (s_key, _lbl, _grp_cases), fallback_clr in zip(series_list, vendor_resolved):
            raw = str(overrides.get(s_key) or "").strip()
            out.append(raw if raw.startswith("#") and len(raw) in (4, 7) else fallback_clr)
        return out

    return vendor_resolved
