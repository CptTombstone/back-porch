from __future__ import annotations

import colorsys
import hashlib
from typing import Any

from analysis.invariants import fg_stages_for_case, fg_stages_or_fallback, format_quality_preset
from analysis.settings import format_model_preset, is_reconstruction_tech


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

WAVEFORM_TRACE_COLORS: dict[bool, dict[str, Any]] = {
    True: {
        "normal": "#38BDF8",
        "flagged": "#FB923C",
        "excluded": "#EF5350",
        "selected": "#FFFFFF",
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
