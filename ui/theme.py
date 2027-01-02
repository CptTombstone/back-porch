from __future__ import annotations

from pathlib import Path
from typing import Any

from nicegui import app as nicegui_app, ui

# Centralized Typography & Density Tokens (Self-hosted Roboto Condensed + tabular monospace)
FONT_FAMILY_NAME = "Roboto Condensed"
FONT_SANS = "'Roboto Condensed', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'Cascadia Code', 'Consolas', 'Courier New', monospace"
BUNDLED_FONTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"

UI_DENSITY_VALUES: tuple[str, ...] = ("comfortable", "compact")
DEFAULT_UI_DENSITY: str = "comfortable"


def normalize_ui_density(value: Any) -> str:
    """Return canonical UI density ('comfortable' | 'compact'), defaulting to 'comfortable'."""
    raw = str(value or "").strip().lower()
    return raw if raw in UI_DENSITY_VALUES else DEFAULT_UI_DENSITY


def chart_font_sizes(density: str = DEFAULT_UI_DENSITY) -> dict[str, int]:
    """Return density-scaled ECharts font sizes (~2px larger in Comfortable vs Compact)."""
    d = normalize_ui_density(density)
    if d == "compact":
        return {
            "axis_label": 11,
            "axis_name": 11,
            "data_label": 11,
            "legend": 11,
            "tooltip": 11,
            "mark_label": 10,
            "annotation": 10,
        }
    return {
        "axis_label": 13,
        "axis_name": 13,
        "data_label": 13,
        "legend": 13,
        "tooltip": 13,
        "mark_label": 12,
        "annotation": 12,
    }


def apply_density_js(density: str = DEFAULT_UI_DENSITY) -> str:
    """Build client-side JS to apply html.density-* class and resize mounted ECharts."""
    d = normalize_ui_density(density)
    return (
        "(function () {"
        "  var r = document.documentElement;"
        "  r.classList.remove('density-comfortable', 'density-compact');"
        f"  r.classList.add('density-{d}');"
        "  requestAnimationFrame(function () {"
        "    document.querySelectorAll('[_echarts_instance_]').forEach(function (el) {"
        "      try {"
        "        var chart = (window.__llGetEChart && window.__llGetEChart(el))"
        "          || (typeof getElement === 'function' && getElement(el) && getElement(el).chart)"
        "          || (el.__vueParentComponent && el.__vueParentComponent.proxy && el.__vueParentComponent.proxy.chart);"
        "        if (chart) chart.resize();"
        "      } catch (_) {}"
        "    });"
        "  });"
        "})();"
    )

_STATIC_FONT_FACES: tuple[tuple[str, int, str], ...] = (
    ("RobotoCondensed-Regular.ttf", 400, "normal"),
    ("RobotoCondensed-Medium.ttf", 500, "normal"),
    ("RobotoCondensed-SemiBold.ttf", 600, "normal"),
    ("RobotoCondensed-Bold.ttf", 700, "normal"),
    ("RobotoCondensed-Italic.ttf", 400, "italic"),
)
_PRELOAD_FONTS: tuple[str, ...] = (
    "RobotoCondensed-Regular.ttf",
    "RobotoCondensed-SemiBold.ttf",
)
_MOUNTED_FONT_APPS: set[int] = set()
_FONT_HEAD_MARKER = "<!-- ll-bundled-fonts -->"
_FONT_HEAD_INJECTED = False

# CapFrameX-inspired desktop telemetry palette (Dark & Light)
BRAND_BLUE = "#1976D2"
BRAND_BLUE_DARK = "#1565C0"
BRAND_BLUE_LIGHT = "#2196F3"

_DARK_CHART_PALETTE: dict[str, Any] = {
    "bg": "#1E1E1E",
    "surface": "#252526",
    "ax_bg": "#252526",
    "grid": "#38383C",
    "spine": "#58585F",
    "text": "#E8E8EA",
    "text_muted": "#A0A0A8",
    "text_subtle": "#76767F",
    "accent": "#2196F3",
    "positive": "#20C997",
    "warning": "#F5A623",
    "danger": "#EF5350",
    "info": "#29B6F6",
    "chip_bg": "#2D2D30",
    "chip_ec": "#45454A",
    "chip_text": "#D4D4D8",
    "ok_bg": "#12322A",
    "ok_ec": "#20C997",
    "ok_text": "#5EEAD4",
    "warn_bg": "#362812",
    "warn_ec": "#D98A16",
    "warn_text": "#FCD34D",
    "info_bg": "#122B3F",
    "info_ec": "#2196F3",
    "info_text": "#7DD3FC",
    "bar_edge": "#1E1E1E",
    "baseline_bar": "#78909C",
    "baseline_lat_bar": "#90A4AE",
    "overlay": "#F5A623",
    "overlay_text": "#FFF8EB",
    "err_bar": "#EF5350",
    "ci_bar": "#38BDF8",
    "ci_bar_edge": "#0F172A",
    "box_hw_bg": "rgba(32, 201, 151, 0.22)",
    "box_sw_bg": "rgba(33, 150, 243, 0.22)",
    "display_trace": "#FFFFFF",
    "display_box_bg": "rgba(255, 255, 255, 0.20)",
    "mark_label_bg": "rgba(18, 18, 22, 0.92)",
    "iqr_band_bg": "rgba(33, 150, 243, 0.08)",
    "datazoom_fill": "rgba(33, 150, 243, 0.16)",
    "warn_band_bg": "rgba(245, 166, 35, 0.14)",
    "is_dark": True,
}

_LIGHT_CHART_PALETTE: dict[str, Any] = {
    "bg": "#FFFFFF",
    "surface": "#FAFAFA",
    "ax_bg": "#F7F7F9",
    "grid": "#DCDCE0",
    "spine": "#B4B4BC",
    "text": "#1E1E22",
    "text_muted": "#55555E",
    "text_subtle": "#7A7A85",
    "accent": "#1976D2",
    "positive": "#0D946E",
    "warning": "#C87A0A",
    "danger": "#D32F2F",
    "info": "#1976D2",
    "chip_bg": "#EFEFF2",
    "chip_ec": "#D0D0D6",
    "chip_text": "#33333A",
    "ok_bg": "#E6F6F0",
    "ok_ec": "#0D946E",
    "ok_text": "#0B6E52",
    "warn_bg": "#FEF4E4",
    "warn_ec": "#D98A16",
    "warn_text": "#9A5B06",
    "info_bg": "#E7F2FC",
    "info_ec": "#1976D2",
    "info_text": "#125699",
    "bar_edge": "#FFFFFF",
    "baseline_bar": "#607D8B",
    "baseline_lat_bar": "#78909C",
    "overlay": "#D97706",
    "overlay_text": "#1E1E22",
    "err_bar": "#D32F2F",
    "ci_bar": "#0284C7",
    "ci_bar_edge": "#FFFFFF",
    "box_hw_bg": "rgba(13, 148, 110, 0.18)",
    "box_sw_bg": "rgba(25, 118, 210, 0.18)",
    "display_trace": "#1E1E22",
    "display_box_bg": "rgba(30, 30, 34, 0.14)",
    "mark_label_bg": "rgba(255, 255, 255, 0.94)",
    "iqr_band_bg": "rgba(25, 118, 210, 0.08)",
    "datazoom_fill": "rgba(25, 118, 210, 0.16)",
    "warn_band_bg": "rgba(217, 119, 6, 0.14)",
    "is_dark": False,
    "is_transparent": False,
    "theme_id": "light",
}

CHART_THEME_DARK = "dark"
CHART_THEME_LIGHT = "light"
CHART_THEME_VIDEO_OVERLAY = "video_overlay"

CHART_THEME_LABELS: dict[str, str] = {
    CHART_THEME_DARK: "Dark",
    CHART_THEME_LIGHT: "Light",
    CHART_THEME_VIDEO_OVERLAY: "Transparent",
}

_VIDEO_OVERLAY_CHART_PALETTE: dict[str, Any] = {
    **_DARK_CHART_PALETTE,
    "bg": "none",
    "surface": (11 / 255.0, 16 / 255.0, 26 / 255.0, 0.82),
    "ax_bg": "none",
    "grid": "#FFFFFF",
    "grid_alpha": 0.18,
    "grid_linestyle": "--",
    "spine": "#E2E8F0",
    "text": "#F8FAFC",
    "text_muted": "#E2E8F0",
    "text_subtle": "#CBD5E1",
    "chip_bg": (11 / 255.0, 16 / 255.0, 26 / 255.0, 0.82),
    "chip_ec": (148 / 255.0, 163 / 255.0, 184 / 255.0, 0.85),
    "chip_text": "#F8FAFC",
    "ok_bg": (12 / 255.0, 38 / 255.0, 32 / 255.0, 0.84),
    "ok_ec": (32 / 255.0, 201 / 255.0, 151 / 255.0, 0.85),
    "ok_text": "#5EEAD4",
    "warn_bg": (46 / 255.0, 32 / 255.0, 12 / 255.0, 0.84),
    "warn_ec": (245 / 255.0, 166 / 255.0, 35 / 255.0, 0.85),
    "warn_text": "#FDE047",
    "info_bg": (12 / 255.0, 34 / 255.0, 52 / 255.0, 0.84),
    "info_ec": (56 / 255.0, 189 / 255.0, 248 / 255.0, 0.85),
    "info_text": "#7DD3FC",
    "bar_edge": "#090D16",
    "bar_edge_lw": 0.85,
    "bar_alpha": 0.96,
    "err_bar": "#F87171",
    "ci_bar": "#38BDF8",
    "text_stroke_color": "#000000",
    "text_stroke_alpha": 0.88,
    "text_stroke_lw": 2.6,
    "title_stroke_lw": 3.2,
    "is_dark": True,
    "is_transparent": True,
    "theme_id": CHART_THEME_VIDEO_OVERLAY,
}


def normalize_chart_theme(theme: str | None, *, dark_mode: bool = True) -> str:
    """Normalize chart theme token to 'dark', 'light', or 'video_overlay'."""
    raw = str(theme or "").strip().lower()
    if raw in ("video_overlay", "video overlay (transparent)", "transparent", "overlay"):
        return CHART_THEME_VIDEO_OVERLAY
    if raw == "light":
        return CHART_THEME_LIGHT
    if raw == "dark":
        return CHART_THEME_DARK
    return CHART_THEME_DARK if dark_mode else CHART_THEME_LIGHT


def get_chart_palette(
    dark: bool = True,
    density: str = DEFAULT_UI_DENSITY,
    *,
    theme: str | None = None,
) -> dict[str, Any]:
    """Return surface, grid, text, semantic colors, and density-scaled font sizes for ECharts & Matplotlib."""
    d = normalize_ui_density(density)
    eff_theme = normalize_chart_theme(theme, dark_mode=bool(dark))
    if eff_theme == CHART_THEME_VIDEO_OVERLAY:
        pal = dict(_VIDEO_OVERLAY_CHART_PALETTE)
    elif eff_theme == CHART_THEME_LIGHT:
        pal = dict(_LIGHT_CHART_PALETTE)
    else:
        pal = dict(_DARK_CHART_PALETTE)
        pal["is_transparent"] = False
        pal["theme_id"] = CHART_THEME_DARK
    pal["density"] = d
    pal["fonts"] = chart_font_sizes(d)
    return pal


_THEME_CSS = f"""
<style>
:root {{
    --ll-font-sans: {FONT_SANS};
    --ll-font-mono: {FONT_MONO};
    --ll-header-bg: #1976D2;
    --ll-header-border: #1565C0;
    --ll-header-text: #FFFFFF;
    --ll-header-hover: rgba(255, 255, 255, 0.14);
    --ll-header-active: rgba(255, 255, 255, 0.22);
}}
""" + """

body.body--dark {
    --ll-bg: #1E1E1E;
    --ll-surface: #252526;
    --ll-surface-alt: #222224;
    --ll-surface-inset: #1A1A1C;
    --ll-hover: #2E2E32;
    --ll-selected: #2A3542;
    --ll-border: #38383C;
    --ll-border-subtle: #2D2D31;
    --ll-text: #E8E8EA;
    --ll-text-muted: #A0A0A8;
    --ll-text-subtle: #76767F;
    --ll-accent: #2196F3;
    --ll-accent-hover: #42A5F5;
    --ll-accent-bg: rgba(33, 150, 243, 0.14);
    --ll-accent-border: rgba(33, 150, 243, 0.45);
    --ll-positive: #20C997;
    --ll-on-positive: #0D1A15;
    --ll-positive-bg: rgba(32, 201, 151, 0.12);
    --ll-positive-border: rgba(32, 201, 151, 0.40);
    --ll-warning: #F5A623;
    --ll-warning-bg: rgba(245, 166, 35, 0.13);
    --ll-warning-border: rgba(245, 166, 35, 0.42);
    --ll-danger: #EF5350;
    --ll-danger-bg: rgba(239, 83, 80, 0.13);
    --ll-danger-border: rgba(239, 83, 80, 0.42);
    --ll-info: #29B6F6;
    --ll-info-bg: rgba(41, 182, 246, 0.13);
    --ll-info-border: rgba(41, 182, 246, 0.40);
    --ll-bar-track: #1B1B1D;
    --ll-shadow: 0 8px 28px rgba(0, 0, 0, 0.45);
    /* Recessed Outliner Depth Tokens */
    --ll-ol-well: #121214;
    --ll-ol-l1-bg: #2B2D33;
    --ll-ol-l1-border: #4A4E59;
    --ll-ol-l1-accent: #5C9CE6;
    --ll-ol-sub-bg: #262930;
    --ll-ol-sub-border: #3F4450;
    --ll-ol-sub-accent: #4B89CC;
    --ll-ol-sub-scene-accent: #29B6F6;
    --ll-ol-sub-profile-accent: #AB7AE0;
    --ll-ol-sub-preset-accent: #C084FC;
    --ll-ol-sub-sync-accent: #2DD4BF;
    --ll-ol-l2-bg: #222429;
    --ll-ol-l2-border: #383D47;
    --ll-ol-l2-accent: #3A6EA5;
    --ll-ol-l3-bg: #1A1C20;
    --ll-ol-l3-border: #2D323B;
    --ll-ol-l3-accent: #5A6475;
    --ll-ol-rail: #434854;
}

body.body--light {
    --ll-bg: #F3F3F5;
    --ll-surface: #FFFFFF;
    --ll-surface-alt: #FAFAFB;
    --ll-surface-inset: #F4F4F6;
    --ll-hover: #ECEEF2;
    --ll-selected: #E4F0FB;
    --ll-border: #D8D8DF;
    --ll-border-subtle: #E7E7EC;
    --ll-text: #1E1E22;
    --ll-text-muted: #55555E;
    --ll-text-subtle: #787884;
    --ll-accent: #1976D2;
    --ll-accent-hover: #1565C0;
    --ll-accent-bg: rgba(25, 118, 210, 0.10);
    --ll-accent-border: rgba(25, 118, 210, 0.35);
    --ll-positive: #0D946E;
    --ll-on-positive: #FFFFFF;
    --ll-positive-bg: rgba(13, 148, 110, 0.10);
    --ll-positive-border: rgba(13, 148, 110, 0.35);
    --ll-warning: #B86E05;
    --ll-warning-bg: rgba(217, 138, 22, 0.12);
    --ll-warning-border: rgba(217, 138, 22, 0.38);
    --ll-danger: #D32F2F;
    --ll-danger-bg: rgba(211, 47, 47, 0.10);
    --ll-danger-border: rgba(211, 47, 47, 0.35);
    --ll-info: #1565C0;
    --ll-info-bg: rgba(25, 118, 210, 0.10);
    --ll-info-border: rgba(25, 118, 210, 0.32);
    --ll-bar-track: #EAEAEF;
    --ll-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
    /* Recessed Outliner Depth Tokens */
    --ll-ol-well: #D9DCE2;
    --ll-ol-l1-bg: #FFFFFF;
    --ll-ol-l1-border: #B4BCC8;
    --ll-ol-l1-accent: #1976D2;
    --ll-ol-sub-bg: #FCFDFE;
    --ll-ol-sub-border: #BCC4D0;
    --ll-ol-sub-accent: #2B79C2;
    --ll-ol-sub-scene-accent: #0288D1;
    --ll-ol-sub-profile-accent: #7E57C2;
    --ll-ol-sub-preset-accent: #7C3AED;
    --ll-ol-sub-sync-accent: #0D9488;
    --ll-ol-l2-bg: #F9FAFC;
    --ll-ol-l2-border: #C5CCD6;
    --ll-ol-l2-accent: #3A6EA5;
    --ll-ol-l3-bg: #EEF1F6;
    --ll-ol-l3-border: #CFD5DF;
    --ll-ol-l3-accent: #7A8699;
    --ll-ol-rail: #A8B1BF;
}

html {
    font-size: 19px;
}
html.density-comfortable {
    font-size: 19px;
}
html.density-compact {
    font-size: 16px;
}
html, body {
    font-family: var(--ll-font-sans) !important;
    background-color: var(--ll-bg) !important;
    color: var(--ll-text) !important;
    line-height: 1.45;
}
body {
    font-size: 0.875rem;
}
.q-btn, .q-field, .q-menu, .q-dialog, .q-tooltip, .q-card, input, textarea, button, select {
    font-family: var(--ll-font-sans);
}

/* Protect Monospace / Code elements from sans-serif inheritance; Material Icons / .q-icon keep Quasar's exact icon fonts */
.font-mono, code, pre {
    font-family: var(--ll-font-mono) !important;
}

/* Remove NiceGUI/Quasar default page padding & heavy shadows */
.q-page-container {
    background-color: var(--ll-bg);
}
.nicegui-content {
    padding: 0 !important;
    gap: 0 !important;
}
.q-drawer--right {
    background-color: var(--ll-surface-alt) !important;
    color: var(--ll-text) !important;
    border-left: 1px solid var(--ll-border) !important;
}
.q-header, .q-footer {
    box-shadow: none !important;
}
.q-card {
    box-shadow: none !important;
    border-radius: 3px !important;
}
.q-menu {
    background-color: var(--ll-surface) !important;
    color: var(--ll-text) !important;
    border: 1px solid var(--ll-border) !important;
    box-shadow: var(--ll-shadow) !important;
    border-radius: 3px !important;
}
.q-item {
    min-height: 32px;
}

/* Crisp Quasar outlined inputs */
.q-field--outlined .q-field__control:before {
    border-color: var(--ll-border) !important;
}
.q-field--outlined .q-field__control:hover:before {
    border-color: var(--ll-text-subtle) !important;
}
.q-field--outlined.q-field--focused .q-field__control:after {
    border-color: var(--ll-accent) !important;
    border-width: 1.5px !important;
}
.q-field__native, .q-field__prefix, .q-field__suffix, .q-field__input {
    color: var(--ll-text) !important;
}
.q-field__label {
    color: var(--ll-text-muted) !important;
}

/* Layout & Surface Tokens */
.ll-header {
    background-color: var(--ll-header-bg) !important;
    border-bottom: 1px solid var(--ll-header-border);
    color: var(--ll-header-text) !important;
    height: 2.75rem;
    min-height: 2.75rem;
    padding: 0 0.625rem !important;
}
.ll-header .q-btn,
.ll-header .q-icon {
    color: #FFFFFF !important;
}
.ll-brand-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    color: #FFFFFF;
    flex-shrink: 0;
    line-height: 1;
    transform: translateY(-0.5px);
}
.ll-brand-icon svg {
    width: 24px;
    height: 24px;
    display: block;
}
.ll-header .q-btn:hover {
    background-color: var(--ll-header-hover) !important;
}
.ll-header-tab {
    height: 2.75rem !important;
    border-radius: 0 !important;
    padding: 0 0.75rem !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: rgba(255, 255, 255, 0.86) !important;
    border-bottom: 2px solid transparent !important;
}
.ll-header-tab--active {
    background-color: rgba(255, 255, 255, 0.16) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-bottom: 2px solid #FFFFFF !important;
}
.ll-header-select {
    padding-bottom: 0 !important;
}
.ll-header-select .q-field__inner,
.ll-header-select .q-field__control {
    min-height: 1.75rem !important;
    height: 1.75rem !important;
    background: rgba(0, 0, 0, 0.16) !important;
    border-radius: 2px !important;
    padding: 0 0.5rem !important;
    align-items: center !important;
}
.ll-header-select .q-field__inner {
    background: transparent !important;
    padding: 0 !important;
}
.ll-header-select .q-field__control:before {
    border-color: rgba(255, 255, 255, 0.30) !important;
}
.ll-header-select .q-field__control:hover:before {
    border-color: rgba(255, 255, 255, 0.65) !important;
}
.ll-header-select .q-field__control-container {
    height: 1.75rem !important;
    min-height: 1.75rem !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
}
.ll-header-select .q-field__native {
    min-height: 1.75rem !important;
    height: 1.75rem !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    color: #FFFFFF !important;
    font-size: 0.78rem !important;
}
.ll-header-select .q-field__native span {
    color: #FFFFFF !important;
    line-height: 1.2 !important;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.ll-header-select .q-field__marginal,
.ll-header-select .q-icon {
    color: #FFFFFF !important;
    height: 1.75rem !important;
    min-height: 1.75rem !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
}

/* Persistent Bottom Status Bar */
.ll-statusbar {
    height: 1.625rem !important;
    min-height: 1.625rem !important;
    max-height: 1.625rem !important;
    background-color: var(--ll-surface-inset) !important;
    border-top: 1px solid var(--ll-border) !important;
    color: var(--ll-text-muted) !important;
    font-size: 0.75rem !important;
    line-height: 1 !important;
    padding: 0 0.625rem !important;
}
.ll-status-btn {
    height: 1.375rem !important;
    min-height: 1.375rem !important;
    padding: 0 0.375rem !important;
    border-radius: 2px !important;
    font-size: 0.75rem !important;
    color: var(--ll-text-muted) !important;
}
.ll-status-btn:hover {
    background-color: var(--ll-hover) !important;
    color: var(--ll-text) !important;
}
.ll-status-sep {
    width: 1px;
    height: 12px;
    background-color: var(--ll-border);
    flex-shrink: 0;
}

/* Global Right Drawer (Live Capture) */
.ll-right-drawer {
    background-color: var(--ll-surface-alt) !important;
}
.ll-panel {
    background-color: var(--ll-surface);
    border: 1px solid var(--ll-border);
    border-radius: 3px;
}
.ll-surface {
    background-color: var(--ll-surface);
}
.ll-surface-alt {
    background-color: var(--ll-surface-alt);
}
.ll-surface-inset {
    background-color: var(--ll-surface-inset);
}
.ll-dialog {
    background-color: var(--ll-surface) !important;
    border: 1px solid var(--ll-border) !important;
    color: var(--ll-text) !important;
    box-shadow: var(--ll-shadow) !important;
    border-radius: 4px !important;
}
.ll-wizard-stepper {
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    width: 100% !important;
    min-height: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}
.ll-wizard-stepper > .q-stepper__header {
    flex: 0 0 auto !important;
    width: 100% !important;
    border-bottom: 1px solid var(--ll-border-subtle);
}
.ll-wizard-stepper .q-stepper__tab {
    min-height: 40px !important;
    padding: 6px 14px !important;
}
.ll-wizard-stepper > .q-stepper__content,
.ll-wizard-stepper .q-stepper__content > .q-panel,
.ll-wizard-stepper .q-stepper__step:has(.q-stepper__step-content),
.ll-wizard-stepper .q-stepper__step-content,
.ll-wizard-stepper .q-stepper__step-inner {
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    width: 100% !important;
    min-height: 0 !important;
}
.ll-wizard-stepper .q-stepper__step:not(:has(.q-stepper__step-content)) {
    display: none !important;
    flex: 0 0 0 !important;
}
.ll-wizard-stepper > .q-stepper__content,
.ll-wizard-stepper .q-stepper__content > .q-panel {
    overflow: hidden !important;
}
.ll-wizard-stepper .q-stepper__step-inner {
    padding: 12px 2px 2px 2px !important;
}
.ll-divider-b {
    border-bottom: 1px solid var(--ll-border-subtle);
}
.ll-divider-t {
    border-top: 1px solid var(--ll-border-subtle);
}
.ll-border-t {
    border-top: 1px solid var(--ll-border);
}
.ll-border-b {
    border-bottom: 1px solid var(--ll-border);
}
.ll-border-r {
    border-right: 1px solid var(--ll-border);
}
.ll-border-l {
    border-left: 1px solid var(--ll-border);
}
.ll-border {
    border: 1px solid var(--ll-border);
}

/* Typography Tokens */
.ll-text { color: var(--ll-text); }
.ll-text-muted { color: var(--ll-text-muted); }
.ll-text-subtle { color: var(--ll-text-subtle); }
.ll-text-accent { color: var(--ll-accent); }
.ll-text-positive { color: var(--ll-positive); }
.ll-text-warning { color: var(--ll-warning); }
.ll-text-danger { color: var(--ll-danger); }
.ll-text-info { color: var(--ll-info); }

.ll-section-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--ll-text-muted);
}
.ll-num {
    font-family: var(--ll-font-mono) !important;
    font-variant-numeric: tabular-nums;
}
.ll-code-inline {
    font-family: var(--ll-font-mono);
    font-size: 0.75rem;
    color: var(--ll-text-muted);
    background-color: var(--ll-surface-inset);
    border: 1px solid var(--ll-border-subtle);
    border-radius: 2px;
    padding: 0.0625rem 0.375rem;
}

/* Table Header & Rows */
.ll-table-head {
    background-color: var(--ll-surface-alt);
    border-bottom: 1px solid var(--ll-border);
    color: var(--ll-text-muted);
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.ll-row-hover {
    transition: background-color 0.08s ease;
}
.ll-row-hover:hover {
    background-color: var(--ll-hover);
}

/* Flat Buttons (higher specificity than Quasar .bg-primary) */
.q-btn.ll-btn-primary {
    background-color: var(--ll-accent) !important;
    color: #FFFFFF !important;
    border-radius: 3px !important;
    font-weight: 500;
    box-shadow: none !important;
}
.q-btn.ll-btn-primary:hover {
    background-color: var(--ll-accent-hover) !important;
}
.q-btn.ll-btn-secondary {
    background-color: transparent !important;
    color: var(--ll-text) !important;
    border: 1px solid var(--ll-border) !important;
    border-radius: 3px !important;
    font-weight: 500;
    box-shadow: none !important;
}
.q-btn.ll-btn-secondary:hover {
    background-color: var(--ll-hover) !important;
}
.q-btn.ll-btn-ghost {
    background-color: transparent !important;
    color: var(--ll-text-muted) !important;
    border-radius: 3px !important;
    box-shadow: none !important;
}
.q-btn.ll-btn-ghost:hover {
    background-color: var(--ll-hover) !important;
    color: var(--ll-text) !important;
}
.q-btn.ll-btn-danger {
    background-color: var(--ll-danger) !important;
    color: #FFFFFF !important;
    border-radius: 3px !important;
    box-shadow: none !important;
}
.q-btn.ll-btn-danger-ghost {
    background-color: transparent !important;
    color: var(--ll-danger) !important;
    border-radius: 3px !important;
    box-shadow: none !important;
}
.q-btn.ll-btn-danger-ghost:hover {
    background-color: var(--ll-danger-bg) !important;
}
.q-btn.ll-btn-danger-soft {
    background-color: var(--ll-danger-bg) !important;
    border: 1px solid var(--ll-danger-border) !important;
    color: var(--ll-danger) !important;
    border-radius: 2px !important;
    font-weight: 600;
    box-shadow: none !important;
}
.q-btn.ll-btn-danger-soft:hover {
    background-color: var(--ll-danger) !important;
    border-color: var(--ll-danger) !important;
    color: #FFFFFF !important;
}
.q-btn.ll-btn-warn {
    background-color: var(--ll-warning-bg) !important;
    border: 1px solid var(--ll-warning-border) !important;
    color: var(--ll-warning) !important;
    border-radius: 2px !important;
    font-weight: 600;
    box-shadow: none !important;
}
.q-btn.ll-btn-warn:hover {
    background-color: var(--ll-warning) !important;
    border-color: var(--ll-warning) !important;
    color: #1A1A1C !important;
}
.q-btn.ll-btn-positive {
    background-color: var(--ll-positive) !important;
    color: var(--ll-on-positive) !important;
    border-radius: 3px !important;
    font-weight: 600;
    box-shadow: none !important;
}
.q-btn.ll-btn-header {
    background-color: transparent !important;
    color: rgba(255, 255, 255, 0.92) !important;
    border-radius: 3px !important;
    font-weight: 500;
    box-shadow: none !important;
}
.q-btn.ll-btn-header:hover {
    background-color: var(--ll-header-hover) !important;
    color: #FFFFFF !important;
}
.q-btn.ll-btn-header-active {
    background-color: var(--ll-header-active) !important;
    color: #FFFFFF !important;
    border-radius: 3px !important;
    font-weight: 600;
    box-shadow: none !important;
}

/* Flat Projects Progress Bar */
.ll-progress-track {
    width: 82px;
    height: 6px;
    background-color: var(--ll-bar-track);
    border: 1px solid var(--ll-border-subtle);
    border-radius: 1px;
    overflow: hidden;
    flex-shrink: 0;
}
.ll-progress-fill {
    height: 100%;
    background-color: var(--ll-positive);
}

/* Restrained State Badges (dynamic state & anomalies only) */
.ll-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0.0625rem 0.375rem;
    border-radius: 2px;
    font-size: 0.75rem;
    font-weight: 600;
    line-height: 1.45;
    border: 1px solid transparent;
    white-space: nowrap;
}
.ll-badge-ok {
    background-color: var(--ll-positive-bg);
    border-color: var(--ll-positive-border);
    color: var(--ll-positive);
}
.ll-badge-warn {
    background-color: var(--ll-warning-bg);
    border-color: var(--ll-warning-border);
    color: var(--ll-warning);
}
.ll-badge-danger {
    background-color: var(--ll-danger-bg);
    border-color: var(--ll-danger-border);
    color: var(--ll-danger);
}
.ll-badge-info {
    background-color: var(--ll-info-bg);
    border-color: var(--ll-info-border);
    color: var(--ll-info);
}
.ll-badge-neutral {
    background-color: var(--ll-surface-alt);
    border-color: var(--ll-border);
    color: var(--ll-text-muted);
}
.ll-badge-slate {
    background-color: rgba(100, 116, 139, 0.16);
    border-color: rgba(148, 163, 184, 0.42);
    color: #94a3b8;
}
body.body--light .ll-badge-slate {
    background-color: rgba(71, 85, 105, 0.10);
    border-color: rgba(71, 85, 105, 0.34);
    color: #475569;
}
.ll-badge-misplaced {
    background-color: var(--ll-warning-bg);
    border-color: var(--ll-warning-border);
    color: var(--ll-warning);
}

/* Compact flat color-coded tags for Pipeline Tech matrix scannability */
.ll-tag {
    display: inline-flex;
    align-items: center;
    padding: 0.0625rem 0.3125rem;
    border-radius: 2px;
    font-size: 0.72rem;
    font-weight: 600;
    line-height: 1.35;
    border: 1px solid transparent;
    white-space: nowrap;
    max-width: 100%;
    min-width: 0;
    box-sizing: border-box;
}
.ll-tag-mono {
    font-family: var(--ll-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.72rem;
    font-weight: 500;
}
.ll-tag-varying {
    font-weight: 700;
    box-shadow: 0 0 0 1px currentColor inset;
}
.ll-tag-constant {
    opacity: 0.84;
}

/* Dark mode tag tones (parameter & stimulus badges; vendor tech pills use ui/colors.py) */
body.body--dark .ll-tag-dxgi      { background: rgba(32, 201, 151, 0.13);  border-color: rgba(32, 201, 151, 0.38);  color: #63E6BE; }
body.body--dark .ll-tag-wgc       { background: rgba(186, 104, 200, 0.15); border-color: rgba(186, 104, 200, 0.42); color: #CE93D8; }
body.body--dark .ll-tag-qt0       { background: rgba(41, 182, 246, 0.13);  border-color: rgba(41, 182, 246, 0.38);  color: #81D4FA; }
body.body--dark .ll-tag-qt1       { background: rgba(245, 166, 35, 0.13);  border-color: rgba(245, 166, 35, 0.38);  color: #FFD54F; }
body.body--dark .ll-tag-qt2       { background: rgba(239, 83, 80, 0.15);   border-color: rgba(239, 83, 80, 0.42);   color: #EF9A9A; }
body.body--dark .ll-tag-stim      { background: rgba(121, 134, 203, 0.16); border-color: rgba(121, 134, 203, 0.44); color: #9FA8DA; }
body.body--dark .ll-tag-sync      { background: rgba(20, 184, 166, 0.15);  border-color: rgba(45, 212, 191, 0.44);  color: #5EEAD4; }
body.body--dark .ll-tag-preset    { background: rgba(192, 132, 252, 0.15); border-color: rgba(192, 132, 252, 0.42); color: #D8B4FE; }
body.body--dark .ll-tag-setting   { background: rgba(251, 146, 60, 0.14);  border-color: rgba(251, 146, 60, 0.42);  color: #FDBA74; }
body.body--dark .ll-tag-neutral   { background: var(--ll-surface-alt);     border-color: var(--ll-border);         color: var(--ll-text-muted); }

/* Light mode tag tones (high-contrast text on subtle tinted fills) */
body.body--light .ll-tag-dxgi      { background: #E0F2F1; border-color: #80CBC4; color: #00695C; }
body.body--light .ll-tag-wgc       { background: #F3E5F5; border-color: #CE93D8; color: #6A1B9A; }
body.body--light .ll-tag-qt0       { background: #E1F5FE; border-color: #81D4FA; color: #01579B; }
body.body--light .ll-tag-qt1       { background: #FFF8E1; border-color: #FFE082; color: #8D5500; }
body.body--light .ll-tag-qt2       { background: #FFEBEE; border-color: #EF9A9A; color: #B71C1C; }
body.body--light .ll-tag-stim      { background: #E8EAF6; border-color: #9FA8DA; color: #283593; }
body.body--light .ll-tag-sync      { background: #E0F2F1; border-color: #4DB6AC; color: #00695C; }
body.body--light .ll-tag-preset    { background: #F3E8FF; border-color: #C084FC; color: #6B21A8; }
body.body--light .ll-tag-setting   { background: #FFF7ED; border-color: #FDBA74; color: #9A3412; }
body.body--light .ll-tag-neutral   { background: var(--ll-surface-alt); border-color: var(--ll-border); color: var(--ll-text-muted); }

/* Callouts (left-bordered flat strips instead of nested cards) */
.ll-callout {
    border-left: 3px solid var(--ll-border);
    background-color: var(--ll-surface-alt);
    padding: 6px 10px;
}
.ll-callout-info {
    border-left-color: var(--ll-info);
    background-color: var(--ll-info-bg);
}
.ll-callout-warn {
    border-left-color: var(--ll-warning);
    background-color: var(--ll-warning-bg);
}
.ll-callout-ok {
    border-left-color: var(--ll-positive);
    background-color: var(--ll-positive-bg);
}
.ll-callout-err {
    border-left-color: var(--ll-danger);
    background-color: var(--ll-danger-bg);
}

/* Seamless joined segmented button group (replaces per-button inline styles) */
.ll-seg-group > .q-btn:not(:first-child) {
    border-top-left-radius: 0 !important;
    border-bottom-left-radius: 0 !important;
    border-left: none !important;
}
.ll-seg-group > .q-btn:not(:last-child) {
    border-top-right-radius: 0 !important;
    border-bottom-right-radius: 0 !important;
}

/* Filter toggle buttons (Chart Studio) */
.ll-chip-on {
    background-color: var(--ll-accent-bg) !important;
    border: 1px solid var(--ll-accent-border) !important;
    color: var(--ll-accent) !important;
    border-radius: 2px !important;
    font-size: 0.6875rem !important;
    padding: 0.0625rem 0.4375rem !important;
}
.ll-chip-off {
    background-color: transparent !important;
    border: 1px solid var(--ll-border) !important;
    color: var(--ll-text-muted) !important;
    border-radius: 2px !important;
    font-size: 0.6875rem !important;
    padding: 0.0625rem 0.4375rem !important;
}
.ll-chip-off:hover {
    background-color: var(--ll-hover) !important;
    color: var(--ll-text) !important;
}

/* Tabs (CapFrameX crisp underline tabs) */
.ll-tab {
    color: var(--ll-text-muted) !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 0.25rem 0.625rem !important;
    font-size: 0.75rem !important;
    font-weight: 500;
}
.ll-tab:hover {
    color: var(--ll-text) !important;
    background-color: var(--ll-hover) !important;
}
.ll-tab--active {
    color: var(--ll-accent) !important;
    border-bottom: 2px solid var(--ll-accent) !important;
    font-weight: 600;
}

/* Compact status dot */
.ll-dot {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    display: inline-block;
    flex-shrink: 0;
}

/* Honest Experimental Baseline Badges & 1-Click Anchor Toggle */
.ll-base-badge {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 0 4px;
    height: 16px;
    border-radius: 2px;
    font-size: 0.58rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    line-height: 1;
    text-transform: uppercase;
    flex-shrink: 0;
    white-space: nowrap;
}
.ll-base-badge--explicit {
    border: 1px solid var(--ll-accent);
    color: var(--ll-accent);
    background-color: transparent;
}
.ll-base-badge--auto {
    border: 1px dashed var(--ll-border-strong);
    color: var(--ll-text-muted);
    background-color: transparent;
}
.ll-base-anchor-btn {
    color: var(--ll-text-subtle) !important;
    opacity: 0.45;
    transition: opacity 0.12s ease, color 0.12s ease;
}
.ll-flat-row:hover .ll-base-anchor-btn,
.ll-base-anchor-btn:hover {
    opacity: 1;
    color: var(--ll-text) !important;
}
.ll-base-anchor-btn--explicit {
    opacity: 1 !important;
    color: var(--ll-accent) !important;
}
.ll-base-anchor-btn--auto {
    opacity: 0.85 !important;
    color: var(--ll-text-muted) !important;
}

/* ==========================================================================
   TAB 2: MASTER-DETAIL WORKBENCH (Outliner + Context-Sensitive ECharts Pane)
   ========================================================================== */
.ll-wb-split {
    display: flex;
    width: 100%;
    height: calc(100vh - 4.375rem);
    min-height: 0;
    overflow: hidden;
}
.ll-ol-pane {
    width: 22.5rem;
    min-width: 21rem;
    max-width: 25rem;
    background-color: var(--ll-surface-alt);
    border-right: 1px solid var(--ll-border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
    flex-shrink: 0;
}
.ll-ol-pane--resizable {
    width: var(--ll-ol-width, 22.5rem);
    min-width: 17.5rem;
    max-width: 55vw;
}
.ll-split-resizer {
    position: relative;
    width: 6px;
    margin-left: -3px;
    margin-right: -3px;
    flex-shrink: 0;
    cursor: col-resize;
    z-index: 20;
    background: transparent;
    touch-action: none;
}
.ll-split-resizer::after {
    content: '';
    position: absolute;
    top: 0;
    bottom: 0;
    left: 2px;
    width: 2px;
    background-color: transparent;
    transition: background-color 0.12s ease;
}
.ll-split-resizer:hover::after,
.ll-split-resizer--dragging::after {
    background-color: var(--ll-accent);
}
body.ll-resizing-col,
body.ll-resizing-col * {
    cursor: col-resize !important;
    user-select: none !important;
}
.ll-ol-controls {
    padding: 0.5rem 0.625rem;
    border-bottom: 1px solid var(--ll-border);
    display: flex;
    flex-direction: column;
    gap: 0.375rem;
    background-color: var(--ll-surface-alt);
    flex-shrink: 0;
}
.ll-facets-panel {
    background-color: var(--ll-surface-inset);
    border-bottom: 1px solid var(--ll-border);
    padding: 0.5rem 0.625rem;
    display: flex;
    flex-direction: column;
    gap: 0.4375rem;
    max-height: 14rem;
    overflow-y: auto;
    flex-shrink: 0;
}
.ll-facet-label {
    font-size: 0.65rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ll-text-subtle);
    margin-bottom: 0.125rem;
}

/* Recessed Outliner Well */
.ll-ol-tree {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    user-select: none;
    background-color: var(--ll-ol-well);
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
}
.ll-chevron-btn {
    width: 20px;
    height: 20px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    color: var(--ll-text-muted);
    border-radius: 2px;
    cursor: pointer;
}
.ll-chevron-btn:hover {
    background-color: var(--ll-hover);
    color: var(--ll-text);
}

/* Level 0: Project Root Node (always pinned at top of Outliner for Quick-Capture & Overview) */
.ll-ol-project-root {
    display: flex;
    flex-direction: column;
    gap: 3px;
    padding: 0.42rem 0.55rem;
    background-color: var(--ll-surface-2);
    border: 1px solid var(--ll-border);
    border-left: 3px solid var(--ll-text-subtle);
    border-radius: 3px;
    cursor: pointer;
    width: 100%;
    transition: border-color 0.12s ease, background-color 0.12s ease;
}
.ll-ol-project-root:hover {
    background-color: var(--ll-hover);
}
.ll-ol-project-root--selected {
    background-color: var(--ll-selected) !important;
    border-color: var(--ll-accent) !important;
    border-left: 3px solid var(--ll-accent) !important;
}
.ll-ol-project-root--quick-armed {
    border-left: 3px solid #22D3EE !important;
    box-shadow: inset -2px 0 0 rgba(34, 211, 238, 0.72);
}
.ll-btn-quick-arm {
    background: rgba(6, 182, 212, 0.18) !important;
    border: 1px solid rgba(34, 211, 238, 0.58) !important;
    color: #22D3EE !important;
    font-weight: 600 !important;
}
body.body--light .ll-btn-quick-arm {
    background: rgba(6, 182, 212, 0.12) !important;
    border: 1px solid rgba(8, 145, 178, 0.50) !important;
    color: #0E7490 !important;
}
.ll-badge-quick-arm {
    background: rgba(6, 182, 212, 0.16);
    border: 1px solid rgba(34, 211, 238, 0.52);
    color: #67E8F9;
}
body.body--light .ll-badge-quick-arm {
    background: rgba(6, 182, 212, 0.12);
    border: 1px solid rgba(8, 145, 178, 0.45);
    color: #0E7490;
}

/* Level 1: Condition Group */
.ll-ol-group-block {
    display: flex;
    flex-direction: column;
    gap: 4px;
    width: 100%;
}
.ll-ol-group {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.375rem;
    padding: 0.3125rem 0.5rem;
    background-color: var(--ll-ol-l1-bg);
    border: 1px solid var(--ll-ol-l1-border);
    border-left: 3px solid var(--ll-ol-l1-accent);
    border-radius: 2px;
    cursor: pointer;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--ll-text);
    width: 100%;
}
.ll-ol-group:hover {
    filter: brightness(1.06);
}
.ll-ol-group--selected {
    background-color: var(--ll-selected) !important;
    border-color: var(--ll-accent) !important;
    border-left: 3px solid var(--ll-accent) !important;
}

/* Nested Sub-Group Card (Depth >= 1: Scene, HW Profile, HW Config, Tech) */
.ll-ol-subgroup {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.375rem;
    padding: 0.28rem 0.5rem;
    background-color: var(--ll-ol-sub-bg);
    border: 1px solid var(--ll-ol-sub-border);
    border-left: 3px solid var(--ll-ol-sub-accent);
    border-radius: 2px;
    cursor: pointer;
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--ll-text);
    width: 100%;
    min-width: 0;
    box-sizing: border-box;
    transition: background-color 0.1s ease, border-color 0.1s ease, color 0.1s ease;
}
.ll-ol-subgroup--scene {
    border-left-color: var(--ll-ol-sub-scene-accent);
}
.ll-ol-subgroup--hw_profile {
    border-left-color: var(--ll-ol-sub-profile-accent);
}
.ll-ol-subgroup--preset {
    border-left-color: var(--ll-ol-sub-preset-accent);
}
.ll-ol-subgroup--sync {
    border-left-color: var(--ll-ol-sub-sync-accent);
}
.ll-ol-const-chip {
    display: inline-flex;
    align-items: center;
    padding: 0 0.25rem;
    border-radius: 2px;
    font-size: 0.61rem;
    font-weight: 500;
    line-height: 1.35;
    border: 1px solid var(--ll-border);
    background-color: var(--ll-surface-alt);
    color: var(--ll-text-muted);
    white-space: nowrap;
    max-width: 100%;
    opacity: 0.88;
}
.ll-ol-subgroup::before {
    content: '';
    position: absolute;
    left: -15px;
    top: 50%;
    width: 12px;
    height: 1px;
    background-color: var(--ll-ol-rail);
}
.ll-ol-subgroup:hover {
    background-color: var(--ll-hover);
    color: var(--ll-text);
}
.ll-ol-subgroup--selected {
    background-color: var(--ll-selected) !important;
    border-color: var(--ll-accent) !important;
    border-left: 3px solid var(--ll-accent) !important;
    color: var(--ll-text) !important;
}
.ll-ol-subgroup--drag-hover {
    background-color: var(--ll-accent-bg) !important;
    border-color: var(--ll-accent) !important;
    border-left: 3px solid var(--ll-accent) !important;
    color: var(--ll-text) !important;
}
.ll-ol-subchildren {
    position: relative;
    margin-left: 8px;
    padding-left: 10px;
    border-left: 1px solid var(--ll-ol-rail);
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
    box-sizing: border-box;
}
.ll-ol-subchildren > .ll-ol-case-block > .ll-ol-case::before,
.ll-ol-subchildren > .ll-ol-group-block > .ll-ol-subgroup::before {
    left: -13px;
    width: 10px;
}
.ll-breadcrumb-btn {
    cursor: pointer;
    color: var(--ll-text-muted);
    transition: color 0.1s ease;
}
.ll-breadcrumb-btn:hover {
    color: var(--ll-accent);
    text-decoration: underline;
}

/* Level 2: Test Case (indented 22px with vertical rail + horizontal elbow) */
.ll-ol-children {
    position: relative;
    margin-left: 10px;
    padding-left: 12px;
    border-left: 1px solid var(--ll-ol-rail);
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
    box-sizing: border-box;
}
.ll-ol-case-block {
    display: flex;
    flex-direction: column;
    gap: 3px;
    width: 100%;
    min-width: 0;
    box-sizing: border-box;
}
.ll-ol-case {
    position: relative;
    padding: 6px 8px;
    background-color: var(--ll-ol-l2-bg);
    border: 1px solid var(--ll-ol-l2-border);
    border-left: 3px solid var(--ll-ol-l2-accent);
    border-radius: 2px;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 4px;
    width: 100%;
    min-width: 0;
    box-sizing: border-box;
}
.ll-ol-case .ll-tag {
    display: inline-block;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    vertical-align: middle;
}
.ll-ol-case::before {
    content: '';
    position: absolute;
    left: -15px;
    top: 15px;
    width: 12px;
    height: 1px;
    background-color: var(--ll-ol-rail);
}
.ll-ol-case:hover {
    background-color: var(--ll-hover);
}
.ll-ol-case--armed {
    border-left-color: var(--ll-positive) !important;
    box-shadow: inset -2px 0 0 var(--ll-positive);
}
.ll-ol-case--selected {
    background-color: var(--ll-selected) !important;
    border-color: var(--ll-accent) !important;
    border-left: 3px solid var(--ll-accent) !important;
}
.ll-ol-case--drop-valid {
    outline: 2px solid var(--ll-accent) !important;
    outline-offset: -1px;
    background-color: var(--ll-accent-bg) !important;
    border-color: var(--ll-accent) !important;
}
.ll-ol-case--drop-valid::after {
    content: attr(data-drop-badge);
    position: absolute;
    top: 3px;
    right: 6px;
    padding: 1px 6px;
    border-radius: 2px;
    font-size: 0.65rem;
    font-weight: 600;
    line-height: 1.4;
    background-color: var(--ll-accent);
    color: #FFFFFF;
    pointer-events: none;
    z-index: 6;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.28);
}
.ll-ol-case--drop-invalid {
    outline: 1.5px dashed var(--ll-danger) !important;
    outline-offset: -1px;
    opacity: 0.78;
}
.ll-ol-case--drop-invalid::after {
    content: attr(data-drop-badge);
    position: absolute;
    top: 3px;
    right: 6px;
    padding: 1px 6px;
    border-radius: 2px;
    font-size: 0.65rem;
    font-weight: 600;
    line-height: 1.4;
    background-color: var(--ll-danger-bg);
    border: 1px solid var(--ll-danger-border);
    color: var(--ll-danger);
    pointer-events: none;
    z-index: 6;
}
.ll-ol-case-arm {
    opacity: 0.72;
    transition: opacity 0.1s ease;
}
.ll-ol-case:hover .ll-ol-case-arm,
.ll-ol-case--armed .ll-ol-case-arm {
    opacity: 1;
}

/* Level 3: Individual Run (indented 44px with nested rail + horizontal elbow) */
.ll-ol-runs {
    position: relative;
    margin-left: 10px;
    padding-left: 12px;
    border-left: 1px solid var(--ll-ol-rail);
    display: flex;
    flex-direction: column;
    gap: 3px;
}
.ll-ol-run {
    position: relative;
    display: flex;
    flex-direction: column;
    gap: 0;
    padding: 0.25rem 0.5rem;
    background-color: var(--ll-ol-l3-bg);
    border: 1px solid var(--ll-ol-l3-border);
    border-left: 2px solid var(--ll-ol-l3-accent);
    border-radius: 2px;
    cursor: pointer;
    font-size: 0.75rem;
    color: var(--ll-text-muted);
    width: 100%;
}
.ll-ol-run-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.375rem;
    width: 100%;
    min-width: 0;
}
.ll-ol-run-note {
    display: flex;
    align-items: flex-start;
    gap: 0.3rem;
    margin-top: 0.25rem;
    padding-top: 0.25rem;
    padding-left: 1.05rem;
    border-top: 1px solid var(--ll-ol-l3-border);
    font-size: 0.6875rem;
    line-height: 1.35;
    color: var(--ll-text-muted);
    width: 100%;
    min-width: 0;
}
.ll-ol-run-note-text {
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    word-break: break-word;
    white-space: pre-line;
    flex: 1;
    min-width: 0;
    opacity: 0.88;
}
.ll-run-note-callout {
    display: flex;
    align-items: flex-start;
    gap: 0.375rem;
    margin-top: 0.35rem;
    padding: 0.3rem 0.5rem;
    background-color: var(--ll-surface-alt);
    border: 1px solid var(--ll-border-subtle, var(--ll-border));
    border-left: 2px solid var(--ll-accent);
    border-radius: 3px;
    font-size: 0.72rem;
    line-height: 1.4;
    color: var(--ll-text-muted);
}
.ll-ol-run::before {
    content: '';
    position: absolute;
    left: -14px;
    top: 14px;
    width: 12px;
    height: 1px;
    background-color: var(--ll-ol-rail);
}
.ll-ol-run:hover {
    background-color: var(--ll-hover);
    color: var(--ll-text);
}
.ll-ol-run--outlier {
    border-left-color: var(--ll-warning) !important;
}
.ll-ol-run--hard-outlier {
    border-left-color: var(--ll-danger) !important;
}
.ll-ol-run--misplaced {
    border-left-color: var(--ll-warning) !important;
}
.ll-ol-run--dragging {
    opacity: 0.42 !important;
    outline: 1px dashed var(--ll-accent);
}
.ll-ol-run-grip {
    display: inline-flex;
    align-items: center;
    font-size: 13px;
    line-height: 1;
    opacity: 0.3;
    cursor: grab;
    color: var(--ll-text-subtle);
    transition: opacity 0.1s ease, color 0.1s ease;
    flex-shrink: 0;
    user-select: none;
    margin-left: -3px;
    padding: 1px 0;
}
.ll-ol-run:hover .ll-ol-run-grip {
    opacity: 0.85;
    color: var(--ll-text-muted);
}
.ll-ol-run-grip:active {
    cursor: grabbing;
}
.ll-ol-icon-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 20px;
    height: 20px;
    padding: 0;
    border: none;
    border-radius: 50%;
    background: transparent;
    color: var(--ll-text-muted);
    font-size: 14px;
    line-height: 1;
    cursor: pointer;
    flex-shrink: 0;
    overflow: hidden;
    transition: opacity 0.1s ease, background-color 0.1s ease, color 0.1s ease;
}
button.material-icons,
.ll-ol-icon-btn.material-icons {
    font-family: 'Material Icons' !important;
    font-weight: normal;
    font-style: normal;
    letter-spacing: normal;
    text-transform: none;
    white-space: nowrap;
    -webkit-font-feature-settings: 'liga';
    font-feature-settings: 'liga';
    -webkit-font-smoothing: antialiased;
}
.ll-ol-icon-btn:hover {
    background-color: var(--ll-hover-strong, rgba(128, 128, 128, 0.16));
    color: var(--ll-text);
}
.ll-ol-icon-btn--danger:hover {
    color: var(--ll-danger);
    background-color: var(--ll-danger-bg);
}
.ll-ol-run--selected {
    background-color: var(--ll-selected) !important;
    border-color: var(--ll-accent) !important;
    border-left: 2px solid var(--ll-accent) !important;
    color: var(--ll-text) !important;
}
.ll-ol-run-menu-btn {
    opacity: 0.48;
    transition: opacity 0.1s ease, background-color 0.1s ease, color 0.1s ease;
}
.ll-ol-run:hover .ll-ol-run-menu-btn,
.ll-ol-run--selected .ll-ol-run-menu-btn {
    opacity: 1;
}

/* Right Context-Sensitive Analytics Detail Workspace */
.ll-detail-shell {
    flex: 1;
    min-width: 0;
    min-height: 0;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background-color: var(--ll-surface);
}
.ll-protocol-strip {
    padding: 5px 14px;
    background-color: var(--ll-surface-inset);
    border-bottom: 1px solid var(--ll-border);
    flex-shrink: 0;
}
.ll-protocol-drawer {
    padding: 10px 14px;
    background-color: var(--ll-surface-alt);
    border-bottom: 1px solid var(--ll-border);
    max-height: 22rem;
    overflow-y: auto;
    flex-shrink: 0;
}
.ll-protocol-group {
    border: 1px solid var(--ll-border);
    border-radius: 5px;
    background-color: var(--ll-surface);
    padding: 4px 7px;
}
.ll-protocol-group-hdr {
    font-size: 0.68rem;
    font-weight: 600;
    color: var(--ll-text-muted);
    letter-spacing: 0.02em;
}
.ll-detail-pane {
    flex: 1;
    min-width: 0;
    min-height: 0;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background-color: var(--ll-surface);
}
.ll-detail-header {
    padding: 8px 14px;
    background-color: var(--ll-surface-alt);
    border-bottom: 1px solid var(--ll-border);
    flex-shrink: 0;
}
.ll-case-identity-band {
    padding: 8px 14px;
    background-color: var(--ll-surface-alt);
    border-bottom: 1px solid var(--ll-border);
    flex-shrink: 0;
}
.ll-case-toolbar-band {
    padding: 6px 14px;
    background-color: var(--ll-surface);
    border-bottom: 1px solid var(--ll-border);
    flex-shrink: 0;
}
.ll-pill-sep {
    display: inline-block;
    width: 1px;
    height: 14px;
    background-color: var(--ll-border);
    margin: 0 3px;
    flex-shrink: 0;
}
.ll-toolbar-sep {
    display: inline-block;
    width: 1px;
    height: 18px;
    background-color: var(--ll-border);
    margin: 0 4px;
    flex-shrink: 0;
}
.ll-upper-chart {
    flex: 0 0 47%;
    min-height: 220px;
    border-bottom: 1px solid var(--ll-border);
    background-color: var(--ll-surface);
    position: relative;
    width: 100%;
    overflow: hidden;
}
.ll-case-chart-workspace {
    display: flex;
    flex-direction: row;
    align-items: stretch;
    min-height: 270px;
}
.ll-kpi-rail {
    width: 212px;
    min-width: 212px;
    flex-shrink: 0;
    border-right: 1px solid var(--ll-border);
    background-color: var(--ll-surface);
    display: flex;
    flex-direction: column;
    padding: 8px 10px;
    gap: 6px;
    overflow-y: auto;
}
.ll-kpi-rail-collapsed {
    width: 34px;
    min-width: 34px;
    flex-shrink: 0;
    border-right: 1px solid var(--ll-border);
    background-color: var(--ll-surface);
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 8px 2px;
    gap: 8px;
    cursor: pointer;
    transition: background-color 120ms ease;
}
.ll-kpi-rail-collapsed:hover {
    background-color: var(--ll-surface-alt);
}
.ll-kpi-rail-vert-label {
    writing-mode: vertical-rl;
    transform: rotate(180deg);
    font-size: 0.625rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ll-text-subtle);
    user-select: none;
}
.ll-kpi-card {
    width: 100%;
    padding: 7px 9px;
    border-radius: 6px;
    border: 1px solid var(--ll-border);
    background-color: var(--ll-surface-alt);
    display: flex;
    flex-direction: column;
    gap: 2px;
    transition: border-color 120ms ease, background-color 120ms ease;
}
.ll-kpi-card-clickable {
    cursor: pointer;
}
.ll-kpi-card-clickable:hover {
    border-color: var(--ll-accent);
}
body.body--dark .ll-kpi-card-active {
    border-color: rgba(56, 152, 255, 0.35);
    border-left: 3px solid var(--ll-accent);
    padding-left: 7px;
    background-color: rgba(56, 152, 255, 0.09);
}
body.body--light .ll-kpi-card-active {
    border-color: rgba(25, 118, 210, 0.35);
    border-left: 3px solid var(--ll-accent);
    padding-left: 7px;
    background-color: rgba(25, 118, 210, 0.07);
}
.ll-kpi-card-empty {
    opacity: 0.56;
}
.ll-laft-preset-btn {
    padding: 0 5px !important;
    min-height: 17px !important;
    height: 17px !important;
    font-size: 0.625rem !important;
    font-weight: 600;
    line-height: 1 !important;
    border-radius: 3px !important;
    border: 1px solid var(--ll-border-strong) !important;
    color: var(--ll-text-muted) !important;
    background-color: var(--ll-surface) !important;
}
.ll-laft-preset-btn:hover {
    border-color: var(--ll-accent) !important;
    color: var(--ll-text) !important;
}
.ll-kpi-tooltip {
    padding: 8px 12px !important;
    border-radius: 6px !important;
    max-width: 360px !important;
    min-width: 220px;
    font-size: 0.75rem !important;
    line-height: 1.35 !important;
    pointer-events: none;
}
body.body--dark .ll-kpi-tooltip {
    background-color: #16181D !important;
    color: #E8E8EA !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55) !important;
}
body.body--light .ll-kpi-tooltip {
    background-color: #FFFFFF !important;
    color: #1E1E22 !important;
    border: 1px solid var(--ll-border) !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16) !important;
}
.ll-kpi-tip-grid {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
    column-gap: 16px;
    row-gap: 5px;
    align-items: baseline;
}
.ll-kpi-tip-label {
    font-size: 0.72rem;
    white-space: nowrap;
    color: var(--ll-text-muted);
}
.ll-kpi-tip-val-col {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    text-align: right;
    min-width: 0;
}
.ll-kpi-tip-val {
    font-family: var(--ll-font-mono) !important;
    font-variant-numeric: tabular-nums;
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--ll-text);
    white-space: nowrap;
}
.ll-kpi-tip-detail {
    font-size: 11px;
    font-weight: 400;
    font-variant-numeric: tabular-nums;
    color: var(--ll-text-subtle);
    white-space: nowrap;
    line-height: 1.25;
}
.ll-kpi-tip-footer {
    margin-top: 6px;
    padding-top: 6px;
    border-top: 1px solid var(--ll-border-subtle);
    font-size: 11px;
    color: var(--ll-text-subtle);
    line-height: 1.3;
}
body.body--dark .ll-kpi-tip-footer {
    border-top-color: rgba(255, 255, 255, 0.10);
}
.ll-kpi-tip-footer-only {
    font-size: 11px;
    color: var(--ll-text-muted);
    line-height: 1.35;
}
.ll-chart-footer {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 6px;
    padding: 3px 12px 6px 12px;
    flex-shrink: 0;
}
.ll-echart-box {
    width: 100% !important;
    height: 100% !important;
}
.ll-lower-split {
    flex: 1;
    min-height: 0;
    display: flex;
    width: 100%;
    overflow: hidden;
}
.ll-lower-split-l2 {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: minmax(0, 1.45fr) minmax(360px, 1fr);
    width: 100%;
    overflow: hidden;
}
.ll-lower-split-l2 > * {
    min-width: 0;
}
.ll-summary-strip {
    padding: 5px 10px;
    background-color: var(--ll-surface);
    border-bottom: 1px solid var(--ll-border);
    flex-shrink: 0;
}
.ll-summary-drawer {
    padding: 7px 12px;
    background-color: var(--ll-surface-alt);
    border-bottom: 1px solid var(--ll-border);
    flex-shrink: 0;
}
.ll-pw-table {
    border-collapse: separate;
    border-spacing: 3px;
    font-variant-numeric: tabular-nums;
}
.ll-pw-hdr {
    padding: 3px 6px;
    font-size: 0.6875rem;
    font-weight: 600;
    color: var(--ll-text-muted);
    text-align: center;
    white-space: nowrap;
    cursor: default;
    transition: background-color 80ms ease, color 80ms ease;
}
.ll-pw-hdr-empty {
    padding: 0;
    min-width: 48px;
}
.ll-pw-diag-hdr {
    vertical-align: bottom;
    padding-bottom: 4px;
}
.ll-pw-row-hdr {
    padding: 3px 8px 3px 4px;
    font-size: 0.6875rem;
    font-weight: 600;
    color: var(--ll-text-muted);
    text-align: right;
    white-space: nowrap;
    position: sticky;
    left: 0;
    background-color: var(--ll-surface);
    z-index: 2;
    cursor: default;
    transition: background-color 80ms ease, color 80ms ease;
}
.ll-pw-cell {
    min-width: 48px;
    height: 26px;
    padding: 2px 5px;
    border-radius: 4px;
    text-align: center;
    font-size: 0.6875rem;
    font-weight: 600;
    white-space: nowrap;
    cursor: default;
    transition: filter 70ms ease, background-color 70ms ease, border-color 70ms ease;
}
.ll-pw-cell-empty {
    min-width: 48px;
    height: 26px;
}
.ll-pw-cell-diag {
    min-width: 48px;
    height: 26px;
    text-align: center;
    font-size: 0.65rem;
    color: var(--ll-text-subtle);
    opacity: 0.42;
}
.ll-pw-cell-ns {
    border: 1px solid var(--ll-border);
    background-color: var(--ll-surface-alt);
    color: var(--ll-text-subtle);
    font-weight: 400;
}
/* Neutral diverging palette: warm amber (+Δ) vs. cool cyan/sky-blue (−Δ) */
body.body--dark .ll-pw-cell-sig-pos  { background-color: rgba(245, 166, 35, 0.16); border: 1px solid rgba(245, 166, 35, 0.48); color: #FFD54F; }
body.body--dark .ll-pw-cell-sig-neg  { background-color: rgba(56, 189, 248, 0.15); border: 1px solid rgba(56, 189, 248, 0.46); color: #7DD3FC; }
body.body--dark .ll-pw-cell-sig-zero { background-color: rgba(167, 139, 250, 0.15); border: 1px solid rgba(167, 139, 250, 0.42); color: #C4B5FD; }
body.body--light .ll-pw-cell-sig-pos  { background-color: #FFF8E1; border: 1px solid #FFB74D; color: #8D5500; }
body.body--light .ll-pw-cell-sig-neg  { background-color: #E0F2FE; border: 1px solid #38BDF8; color: #0369A1; }
body.body--light .ll-pw-cell-sig-zero { background-color: #F3E8FF; border: 1px solid #A78BFA; color: #6D28D9; }
body.body--dark .ll-pw-delta-pos  { color: #FFD54F; }
body.body--dark .ll-pw-delta-neg  { color: #7DD3FC; }
body.body--light .ll-pw-delta-pos { color: #B45309; }
body.body--light .ll-pw-delta-neg { color: #0369A1; }
/* Client-side crosshair highlight states */
body.body--dark .ll-pw-table .ll-pw-cell-ns.is-xhair,
body.body--dark .ll-pw-table .ll-pw-cell-diag.is-xhair {
    background-color: rgba(148, 163, 184, 0.16);
    border-color: rgba(148, 163, 184, 0.42);
    color: var(--ll-text);
    opacity: 1;
}
body.body--dark .ll-pw-table .ll-pw-cell.is-xhair {
    outline: 1px solid rgba(226, 232, 240, 0.45);
    outline-offset: -1px;
    filter: brightness(1.16);
}
body.body--dark .ll-pw-table .is-xhair-hdr {
    color: var(--ll-text) !important;
    background-color: rgba(56, 189, 248, 0.16) !important;
    border-radius: 3px;
}
body.body--light .ll-pw-table .ll-pw-cell-ns.is-xhair,
body.body--light .ll-pw-table .ll-pw-cell-diag.is-xhair {
    background-color: rgba(15, 23, 42, 0.08);
    border-color: rgba(15, 23, 42, 0.25);
    color: var(--ll-text);
    opacity: 1;
}
body.body--light .ll-pw-table .ll-pw-cell.is-xhair {
    outline: 1px solid rgba(15, 23, 42, 0.32);
    outline-offset: -1px;
    filter: brightness(0.96);
}
body.body--light .ll-pw-table .is-xhair-hdr {
    color: var(--ll-accent) !important;
    background-color: rgba(25, 118, 210, 0.12) !important;
    border-radius: 3px;
}
.ll-pw-swatch {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    vertical-align: middle;
}
.ll-pw-legend {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    padding-top: 6px;
    font-size: 0.6875rem;
    color: var(--ll-text-subtle);
}
.ll-pw-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 4px;
}
.ll-pw-mirror-note {
    color: var(--ll-text-muted);
    font-weight: 500;
}

/* AdaptiveSplit Custom Vue Component (Intrinsic-Width Flow-Out / Flow-Back) */
.bp-adaptive-split {
    display: flex;
    flex-direction: column;
    flex: 1;
    min-height: 0;
    min-width: 0;
    width: 100%;
    overflow: hidden;
}
.bp-adaptive-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    width: 100%;
}
.bp-adaptive-header-left,
.bp-adaptive-header-right {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    min-width: 0;
}
.bp-adaptive-header-right {
    flex-shrink: 0;
}
.bp-adaptive-tabs {
    display: inline-flex;
    align-items: center;
}
.bp-adaptive-body {
    position: relative;
    flex: 1;
    min-height: 0;
    min-width: 0;
    overflow-y: auto;
    overflow-x: hidden;
}
.bp-adaptive-pane {
    display: flex;
    flex-direction: column;
    min-width: 0;
    width: 100%;
}
.bp-adaptive-measure {
    display: flex;
    flex-direction: column;
    min-width: 0;
    width: 100%;
}
.bp-split-pane-header {
    display: none;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 6px 10px 4px 0;
    border-bottom: 1px solid var(--ll-border);
    margin-bottom: 4px;
}
.bp-adaptive-split.split-disabled .bp-adaptive-secondary {
    display: none;
}
.bp-adaptive-split:not(.is-split)[data-active-tab="primary"] .bp-adaptive-secondary,
.bp-adaptive-split:not(.is-split)[data-active-tab="secondary"] .bp-adaptive-primary {
    position: absolute;
    top: 0;
    left: 0;
    visibility: hidden;
    height: 0;
    overflow: hidden;
    pointer-events: none;
    width: max-content;
}
.bp-adaptive-split.is-split .bp-adaptive-body {
    display: grid;
    grid-template-columns: minmax(min(100%, var(--bp-primary-min)), 1.25fr) minmax(min(100%, var(--bp-secondary-min)), 1fr);
    gap: 16px;
    align-items: start;
    padding-right: 10px;
}
.bp-adaptive-split.is-split .bp-adaptive-primary,
.bp-adaptive-split.is-split .bp-adaptive-secondary {
    position: static;
    visibility: visible;
    height: auto;
    overflow: visible;
    pointer-events: auto;
    display: flex;
    flex-direction: column;
    min-width: 0;
    width: 100%;
}
.bp-adaptive-split.is-split .bp-adaptive-secondary {
    border-left: 1px solid var(--ll-border);
    padding-left: 16px;
}
.bp-adaptive-split.is-split .bp-split-pane-header {
    display: flex;
}
@keyframes bp-pane-flash {
    0%   { box-shadow: inset 0 0 0 1px var(--ll-accent); background-color: var(--ll-accent-bg); }
    100% { box-shadow: inset 0 0 0 1px transparent; background-color: transparent; }
}
.bp-adaptive-secondary.bp-pulse {
    animation: bp-pane-flash 650ms ease-out;
}
.ll-lower-col {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
}
.ll-lower-col-left {
    border-right: 1px solid var(--ll-border);
}
.ll-col-head {
    padding: 6px 10px;
    background-color: var(--ll-surface-alt);
    border-bottom: 1px solid var(--ll-border);
    flex-shrink: 0;
}
.ll-col-scroll {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    overflow-x: auto;
}
.ll-tele-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(95px, 1fr));
    background-color: var(--ll-surface);
    width: 100%;
}
.ll-tele-cell {
    padding: 6px 9px;
    border-right: 1px solid var(--ll-border-subtle);
    border-bottom: 1px solid var(--ll-border-subtle);
    min-width: 0;
}
.ll-tele-label {
    font-size: 0.6875rem;
    color: var(--ll-text-subtle);
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.ll-tele-val {
    font-family: var(--ll-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--ll-text);
    margin-top: 0.125rem;
}
.ll-pipe-bar {
    height: 1.25rem;
    display: flex;
    width: 100%;
    border: 1px solid var(--ll-border);
    border-radius: 2px;
    overflow: hidden;
    font-family: var(--ll-font-mono);
    font-size: 0.66rem;
    font-weight: 600;
}
.ll-flat-row {
    width: 100%;
    border-bottom: 1px solid var(--ll-border-subtle);
    background-color: var(--ll-surface);
}
.ll-flat-row:hover {
    background-color: var(--ll-hover);
}
.ll-flat-row--outlier {
    background-color: var(--ll-warning-bg);
}
.ll-flat-row--hard-outlier {
    background-color: var(--ll-danger-bg);
}
.ll-flat-row--excluded {
    opacity: 0.45;
    text-decoration: line-through;
}

/* Hierarchical Pipeline Tech Tree (Matrix Planner & Bulk Edit) */
.ll-tech-tree {
    border: 1px solid var(--ll-border);
    border-radius: 2px;
    background-color: var(--ll-surface-inset);
    max-height: 16.5rem;
    overflow-y: auto;
    padding: 0.25rem;
    display: flex;
    flex-direction: column;
    gap: 0.125rem;
}
.ll-tech-tree--fill {
    flex: 1 1 0%;
    min-height: 0;
    max-height: none;
}
.ll-tech-node {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.375rem;
    padding: 0.1875rem 0.375rem;
    border-radius: 2px;
    cursor: pointer;
    user-select: none;
    width: 100%;
}
.ll-tech-node:hover {
    background-color: var(--ll-hover);
}
.ll-tech-rail {
    margin-left: 0.5625rem;
    padding-left: 0.4375rem;
    border-left: 1px solid var(--ll-border-subtle);
    display: flex;
    flex-direction: column;
    gap: 0.0625rem;
}
.ll-tech-leaf {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.375rem;
    padding: 0.1875rem 0.375rem;
    border-radius: 2px;
    width: 100%;
}
.ll-tech-leaf:hover {
    background-color: var(--ll-hover);
}
.q-btn.ll-btn-pin-off,
.q-btn.ll-btn-vary-off,
.q-btn.ll-btn-scope-off {
    background-color: transparent !important;
    border: 1px solid var(--ll-border) !important;
    color: var(--ll-text-muted) !important;
    border-radius: 2px !important;
    font-size: 0.6875rem !important;
    font-weight: 600 !important;
    padding: 0.0625rem 0.375rem !important;
    min-height: 1.375rem !important;
    box-shadow: none !important;
}
.q-btn.ll-btn-pin-off:hover,
.q-btn.ll-btn-vary-off:hover,
.q-btn.ll-btn-scope-off:hover {
    background-color: var(--ll-hover) !important;
    color: var(--ll-text) !important;
}
.q-btn.ll-btn-pin-on {
    background-color: var(--ll-warning-bg) !important;
    border: 1px solid var(--ll-warning-border) !important;
    color: var(--ll-warning) !important;
    border-radius: 2px !important;
    font-size: 0.6875rem !important;
    font-weight: 600 !important;
    padding: 0.0625rem 0.375rem !important;
    min-height: 1.375rem !important;
    box-shadow: none !important;
}
.q-btn.ll-btn-vary-on {
    background-color: var(--ll-accent-bg) !important;
    border: 1px solid var(--ll-accent-border) !important;
    color: var(--ll-accent) !important;
    border-radius: 2px !important;
    font-size: 0.6875rem !important;
    font-weight: 600 !important;
    padding: 0.0625rem 0.375rem !important;
    min-height: 1.375rem !important;
    box-shadow: none !important;
}
.q-btn.ll-btn-scope-on {
    background-color: var(--ll-positive-bg) !important;
    border: 1px solid var(--ll-positive-border) !important;
    color: var(--ll-positive) !important;
    border-radius: 2px !important;
    font-size: 0.6875rem !important;
    font-weight: 600 !important;
    padding: 0.0625rem 0.375rem !important;
    min-height: 1.375rem !important;
    box-shadow: none !important;
}

.ll-chart-preview {
    width: 100%;
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
}
.ll-chart-preview--checkerboard {
    border-radius: 4px;
    padding: 0.75rem;
    background-color: #16181d;
    background-image:
        linear-gradient(45deg, #22262f 25%, transparent 25%),
        linear-gradient(-45deg, #22262f 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #22262f 75%),
        linear-gradient(-45deg, transparent 75%, #22262f 75%);
    background-size: 16px 16px;
    background-position: 0 0, 0 8px, 8px -8px, -8px 0;
    border: 1px solid var(--ll-border);
}
.ll-chart-preview > svg {
    width: 100% !important;
    height: auto !important;
    max-width: 100%;
    max-height: calc(100vh - 6.5rem);
    display: block;
    margin: 0 auto;
}

/* CapFrameX-style Collapsible System & Sensors Docked Push Sidebar */
.ll-sys-edge-tab {
    flex: 0 0 24px;
    width: 24px;
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    writing-mode: vertical-rl;
    text-orientation: mixed;
    font-size: 0.625rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ll-text-muted);
    background-color: var(--ll-surface-alt);
    border-left: 1px solid var(--ll-border);
    cursor: pointer;
    user-select: none;
    transition: background-color 120ms ease, color 120ms ease;
}
.ll-sys-edge-tab:hover {
    background-color: var(--ll-hover);
    color: var(--ll-text);
}
.ll-sys-slot {
    display: flex;
    flex: 0 0 auto;
    height: 100%;
    min-height: 0;
}
.ll-sys-slot > div {
    display: flex;
    height: 100%;
    min-height: 0;
}
.ll-sys-sidebar {
    flex: 0 0 400px;
    width: 400px;
    max-width: 38vw;
    height: 100%;
    min-height: 0;
    background-color: var(--ll-surface-alt);
    border-left: 1px solid var(--ll-border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
}
.ll-tele-cell--compact {
    padding: 4px 8px;
}

@media (max-width: 1340px) {
    .ll-lower-split-l2 {
        grid-template-columns: minmax(0, 1fr);
        overflow-y: auto;
    }
    .ll-lower-split-l2 > .ll-lower-col {
        overflow: visible;
        min-height: auto;
    }
    .ll-lower-split-l2 > .ll-lower-col > .ll-col-scroll,
    .ll-lower-split-l2 > .ll-lower-col > .bp-adaptive-split,
    .ll-lower-split-l2 > .ll-lower-col > .bp-adaptive-split > .bp-adaptive-body {
        overflow-y: visible;
    }
    .ll-lower-split-l2 > .ll-lower-col-left {
        border-right: none;
        border-bottom: 1px solid var(--ll-border);
    }
}

@media (max-width: 1020px) {
    .ll-lower-split {
        flex-direction: column;
        overflow-y: auto;
    }
    .ll-lower-col-left {
        border-right: none;
        border-bottom: 1px solid var(--ll-border);
    }
}

/* Subtle native-feeling scrollbars */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: transparent;
}
/* Multi-Axis Cross-Sweep Cards & Accent Badges (Blue Ax1, Purple Ax2, Teal Ax3) */
.ll-axis-card {
    border: 1px solid var(--ll-border);
    border-left: 3px solid var(--ll-text-subtle);
    border-radius: 2px;
    background-color: var(--ll-surface);
    padding: 5px 7px;
    cursor: pointer;
    transition: border-color 120ms ease, background-color 120ms ease;
}
.ll-axis-card:hover {
    background-color: var(--ll-hover);
}
body.body--dark .ll-axis-card-active-0  { border-color: rgba(41, 182, 246, 0.55); border-left-color: #29B6F6; background-color: rgba(41, 182, 246, 0.08); }
body.body--dark .ll-axis-card-active-1  { border-color: rgba(186, 104, 200, 0.58); border-left-color: #BA68C8; background-color: rgba(186, 104, 200, 0.09); }
body.body--dark .ll-axis-card-active-2  { border-color: rgba(32, 201, 151, 0.55); border-left-color: #20C997; background-color: rgba(32, 201, 151, 0.08); }
body.body--light .ll-axis-card-active-0 { border-color: #64B5F6; border-left-color: #1565C0; background-color: #EBF5FE; }
body.body--light .ll-axis-card-active-1 { border-color: #CE93D8; border-left-color: #7B1FA2; background-color: #F7ECF9; }
body.body--light .ll-axis-card-active-2 { border-color: #80CBC4; border-left-color: #00796B; background-color: #E6F6F4; }

body.body--dark .ll-axis-badge-0  { background: rgba(41, 182, 246, 0.16); border-color: rgba(41, 182, 246, 0.45); color: #81D4FA; }
body.body--dark .ll-axis-badge-1  { background: rgba(186, 104, 200, 0.18); border-color: rgba(186, 104, 200, 0.48); color: #CE93D8; }
body.body--dark .ll-axis-badge-2  { background: rgba(32, 201, 151, 0.16); border-color: rgba(32, 201, 151, 0.45); color: #63E6BE; }
body.body--light .ll-axis-badge-0 { background: #E1F5FE; border-color: #81D4FA; color: #01579B; }
body.body--light .ll-axis-badge-1 { background: #F3E5F5; border-color: #CE93D8; color: #6A1B9A; }
body.body--light .ll-axis-badge-2 { background: #E0F2F1; border-color: #80CBC4; color: #00695C; }

::-webkit-scrollbar-thumb {
    background: var(--ll-border);
    border-radius: 2px;
}
::-webkit-scrollbar-thumb:hover {
    background: var(--ll-text-subtle);
}
</style>
"""


def _build_font_head_html() -> str:
    """Build preload hints, @font-face declarations, and ECharts font-ready repaint hook."""
    preload_links = [
        f'<link rel="preload" as="font" type="font/ttf" href="/fonts/{fname}" crossorigin>'
        for fname in _PRELOAD_FONTS
    ]
    face_rules = [
        (
            f"@font-face {{\n"
            f"    font-family: '{FONT_FAMILY_NAME}';\n"
            f"    src: url('/fonts/{fname}') format('truetype');\n"
            f"    font-weight: {weight};\n"
            f"    font-style: {style};\n"
            f"    font-display: swap;\n"
            f"}}"
        )
        for fname, weight, style in _STATIC_FONT_FACES
    ]
    repaint_script = (
        "<script>\n"
        "(function () {\n"
        "  if (window.__llFontsReadyHooked || !document.fonts || !document.fonts.ready) return;\n"
        "  window.__llFontsReadyHooked = true;\n"
        "  document.fonts.ready.then(function () {\n"
        "    document.querySelectorAll('[_echarts_instance_]').forEach(function (el) {\n"
        "      try {\n"
        "        var comp = (typeof getElement === 'function' && getElement(el))\n"
        "          || (el.__vueParentComponent && el.__vueParentComponent.proxy);\n"
        "        if (comp && comp.chart) {\n"
        "          if (comp.update_chart) comp.update_chart();\n"
        "          comp.chart.resize();\n"
        "        }\n"
        "      } catch (_) {}\n"
        "    });\n"
        "  });\n"
        "})();\n"
        "</script>"
    )
    return (
        f"{_FONT_HEAD_MARKER}\n"
        + "\n".join(preload_links)
        + "\n<style>\n"
        + "\n".join(face_rules)
        + "\n</style>\n"
        + repaint_script
    )


def register_static_fonts(target_app: Any = None) -> bool:
    """Mount assets/fonts at /fonts and inject @font-face + preload rules once (idempotent)."""
    global _FONT_HEAD_INJECTED
    app_obj = nicegui_app if target_app is None else target_app
    mounted = False

    if BUNDLED_FONTS_DIR.is_dir() and app_obj is not None:
        app_key = id(app_obj)
        if app_key not in _MOUNTED_FONT_APPS:
            existing_paths = {getattr(r, "path", None) for r in getattr(app_obj, "routes", [])}
            if "/fonts" not in existing_paths:
                app_obj.add_static_files("/fonts", BUNDLED_FONTS_DIR)
            _MOUNTED_FONT_APPS.add(app_key)
            mounted = True

    if not _FONT_HEAD_INJECTED:
        ui.add_head_html(_build_font_head_html(), shared=True)
        _FONT_HEAD_INJECTED = True

    return mounted


_NEAREST_TOOLTIP_JS: str = (
    "<script>\n"
    "(function () {\n"
    "  if (window.__llNearestTooltipReady) return;\n"
    "  window.__llNearestTooltipReady = true;\n"
    "  var st = (window.__llPtr = { x: 0, y: 0, chartEl: null });\n"
    "  function _onMove(e) {\n"
    "    st.x = e.clientX;\n"
    "    st.y = e.clientY;\n"
    "    var t = e.target;\n"
    "    var elNode = (t && t.nodeType === 1) ? t : (t && t.parentElement);\n"
    "    var found = (elNode && typeof elNode.closest === 'function') ? elNode.closest('[_echarts_instance_]') : null;\n"
    "    if (found) st.chartEl = found;\n"
    "  }\n"
    "  document.addEventListener('pointermove', _onMove, { capture: true, passive: true });\n"
    "  document.addEventListener('mousemove', _onMove, { capture: true, passive: true });\n"
    "  window.__llGetEChart = function (node) {\n"
    "    if (!node) return null;\n"
    "    var el = (typeof node.closest === 'function') ? (node.hasAttribute && node.hasAttribute('_echarts_instance_') ? node : node.closest('[_echarts_instance_]')) : null;\n"
    "    if (!el) return null;\n"
    "    if (typeof getElement === 'function') {\n"
    "      try {\n"
    "        var comp = getElement(el);\n"
    "        if (comp && comp.chart) return comp.chart;\n"
    "      } catch (_) {}\n"
    "    }\n"
    "    var proxy = el.__vueParentComponent && el.__vueParentComponent.proxy;\n"
    "    if (proxy && proxy.chart) return proxy.chart;\n"
    "    return null;\n"
    "  };\n"
    "  function _findActiveChartEl(dom) {\n"
    "    if (dom && typeof dom.closest === 'function') {\n"
    "      var fromDom = dom.closest('[_echarts_instance_]');\n"
    "      if (fromDom) return fromDom;\n"
    "    }\n"
    "    if (st.chartEl && (st.chartEl.isConnected || document.contains(st.chartEl))) {\n"
    "      return st.chartEl;\n"
    "    }\n"
    "    var all = document.querySelectorAll('[_echarts_instance_]');\n"
    "    for (var i = 0; i < all.length; i++) {\n"
    "      var r = all[i].getBoundingClientRect();\n"
    "      if (st.x >= r.left && st.x <= r.right && st.y >= r.top && st.y <= r.bottom) return all[i];\n"
    "    }\n"
    "    return st.chartEl;\n"
    "  }\n"
    "  window.__llPickNearestParam = function (params, point, dom) {\n"
    "    var raw = Array.isArray(params) ? params : (params ? [params] : []);\n"
    "    var arr = [];\n"
    "    for (var k = 0; k < raw.length; k++) {\n"
    "      var it = raw[k];\n"
    "      if (!it) continue;\n"
    "      var sName = String(it.seriesName || '');\n"
    "      if (sName.charAt(0) === '_') continue;\n"
    "      arr.push(it);\n"
    "    }\n"
    "    if (arr.length <= 1) return arr[0] || null;\n"
    "    var el = _findActiveChartEl(dom);\n"
    "    var chart = window.__llGetEChart(el);\n"
    "    if (!chart || typeof chart.convertToPixel !== 'function') return arr[0];\n"
    "    var mx, my;\n"
    "    if (Array.isArray(point) && point.length >= 2 && Number.isFinite(point[0]) && Number.isFinite(point[1])) {\n"
    "      mx = point[0];\n"
    "      my = point[1];\n"
    "    } else {\n"
    "      var rect = el.getBoundingClientRect();\n"
    "      mx = st.x - rect.left;\n"
    "      my = st.y - rect.top;\n"
    "    }\n"
    "    var best = arr[0];\n"
    "    var bestDist = Infinity;\n"
    "    for (var i = 0; i < arr.length; i++) {\n"
    "      var p = arr[i];\n"
    "      var pt = null;\n"
    "      var v = p.value;\n"
    "      var coord = null;\n"
    "      if (Array.isArray(v) && v.length >= 2) {\n"
    "        var vx = Number(v[0]);\n"
    "        var vy = Number(v[1]);\n"
    "        if (Number.isFinite(vx) && Number.isFinite(vy)) coord = [vx, vy];\n"
    "      } else {\n"
    "        var rawY = (p.data && p.data.value !== undefined) ? p.data.value : v;\n"
    "        var yNum = Number(rawY);\n"
    "        if (rawY !== null && rawY !== undefined && Number.isFinite(yNum)) coord = [p.dataIndex, yNum];\n"
    "      }\n"
    "      if (!coord) continue;\n"
    "      try {\n"
    "        pt = chart.convertToPixel({ seriesIndex: p.seriesIndex }, coord);\n"
    "      } catch (_) { pt = null; }\n"
    "      if (!pt || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {\n"
    "        try {\n"
    "          pt = chart.convertToPixel({ gridIndex: 0 }, coord);\n"
    "        } catch (_) { pt = null; }\n"
    "      }\n"
    "      if (!pt || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) continue;\n"
    "      var dx = pt[0] - mx;\n"
    "      var dy = pt[1] - my;\n"
    "      var dist = dx * dx + dy * dy;\n"
    "      if (dist < bestDist) {\n"
    "        bestDist = dist;\n"
    "        best = p;\n"
    "      }\n"
    "    }\n"
    "    return best;\n"
    "  };\n"
    "  window.__llNearestTooltipPosition = function (point, params, dom, rect, size, renderOneFn) {\n"
    "    var pick = window.__llPickNearestParam(params, point, dom);\n"
    "    if (pick && dom && typeof renderOneFn === 'function') {\n"
    "      var html = renderOneFn(pick);\n"
    "      if (html && dom.innerHTML !== html) dom.innerHTML = html;\n"
    "    }\n"
    "    var vw = (size && size.viewSize && size.viewSize[0]) || 600;\n"
    "    var vh = (size && size.viewSize && size.viewSize[1]) || 400;\n"
    "    var cw = (dom && dom.offsetWidth) || (size && size.contentSize && size.contentSize[0]) || 180;\n"
    "    var ch = (dom && dom.offsetHeight) || (size && size.contentSize && size.contentSize[1]) || 48;\n"
    "    var tx = point[0] + 14;\n"
    "    if (tx + cw > vw - 8) tx = point[0] - cw - 14;\n"
    "    if (tx < 8) tx = 8;\n"
    "    var ty = point[1] - ch - 10;\n"
    "    if (ty < 8) ty = point[1] + 14;\n"
    "    if (ty + ch > vh - 8) ty = Math.max(8, vh - ch - 8);\n"
    "    return [tx, ty];\n"
    "  };\n"
    "  var _segCache = (typeof WeakMap === 'function') ? new WeakMap() : null;\n"
    "  function _ptPair(pt) {\n"
    "    if (pt == null) return null;\n"
    "    return Array.isArray(pt) ? pt : (pt && Array.isArray(pt.value) ? pt.value : null);\n"
    "  }\n"
    "  function _ptValid(v) {\n"
    "    if (!v || v.length < 2 || v[0] == null || v[1] == null) return false;\n"
    "    return Number.isFinite(Number(v[0])) && Number.isFinite(Number(v[1]));\n"
    "  }\n"
    "  function _getSegments(data) {\n"
    "    if (_segCache && _segCache.has(data)) return _segCache.get(data);\n"
    "    var segs = [];\n"
    "    var i = 0;\n"
    "    var n = data.length;\n"
    "    while (i < n) {\n"
    "      while (i < n && !_ptValid(_ptPair(data[i]))) i++;\n"
    "      if (i >= n) break;\n"
    "      var s0 = i;\n"
    "      while (i < n && _ptValid(_ptPair(data[i]))) i++;\n"
    "      var s1 = i - 1;\n"
    "      var v0 = _ptPair(data[s0]);\n"
    "      var v1 = _ptPair(data[s1]);\n"
    "      segs.push({ s: s0, e: s1, x0: Number(v0[0]), y0: Number(v0[1]), x1: Number(v1[0]), y1: Number(v1[1]) });\n"
    "    }\n"
    "    if (_segCache) _segCache.set(data, segs);\n"
    "    return segs;\n"
    "  }\n"
    "  function _sampleSeriesAtX(data, xTarget, isStep, endSnap) {\n"
    "    if (!Array.isArray(data) || !data.length || !Number.isFinite(xTarget)) return null;\n"
    "    var segs = _getSegments(data);\n"
    "    var bestY = null;\n"
    "    var bestSnapDist = Infinity;\n"
    "    for (var si = 0; si < segs.length; si++) {\n"
    "      var seg = segs[si];\n"
    "      if (xTarget < seg.x0) {\n"
    "        var d0 = seg.x0 - xTarget;\n"
    "        if (d0 <= endSnap && d0 < bestSnapDist) { bestSnapDist = d0; bestY = seg.y0; }\n"
    "        continue;\n"
    "      }\n"
    "      if (xTarget > seg.x1) {\n"
    "        var d1 = xTarget - seg.x1;\n"
    "        if (d1 <= endSnap && d1 < bestSnapDist) { bestSnapDist = d1; bestY = seg.y1; }\n"
    "        continue;\n"
    "      }\n"
    "      if (seg.s === seg.e) return seg.y0;\n"
    "      var lo = seg.s;\n"
    "      var hi = seg.e;\n"
    "      while (lo + 1 < hi) {\n"
    "        var mid = (lo + hi) >> 1;\n"
    "        var mv = _ptPair(data[mid]);\n"
    "        if (mv && Number(mv[0]) <= xTarget) lo = mid; else hi = mid;\n"
    "      }\n"
    "      var p0 = _ptPair(data[lo]);\n"
    "      var p1 = _ptPair(data[hi]);\n"
    "      if (!p0 || !p1) continue;\n"
    "      var y0 = Number(p0[1]);\n"
    "      if (isStep) return y0;\n"
    "      var x0 = Number(p0[0]);\n"
    "      var span = Number(p1[0]) - x0;\n"
    "      if (Math.abs(span) <= 1e-12) return y0;\n"
    "      var t = (xTarget - x0) / span;\n"
    "      return y0 + (Number(p1[1]) - y0) * t;\n"
    "    }\n"
    "    return bestY;\n"
    "  }\n"
    "  window.__llBuildAxisTooltipItems = function (params, xVal, endSnap) {\n"
    "    var raw = Array.isArray(params) ? params : (params ? [params] : []);\n"
    "    var xTarget = Number(xVal);\n"
    "    var snapTol = Number.isFinite(Number(endSnap)) ? Number(endSnap) : 0.06;\n"
    "    var byName = Object.create(null);\n"
    "    var paramOrder = [];\n"
    "    for (var k = 0; k < raw.length; k++) {\n"
    "      var it = raw[k];\n"
    "      if (!it || it.value == null) continue;\n"
    "      var sName = String(it.seriesName || '');\n"
    "      if (!sName || sName.charAt(0) === '_') continue;\n"
    "      var y = Array.isArray(it.value) ? Number(it.value[1]) : Number(it.value);\n"
    "      if (!Number.isFinite(y)) continue;\n"
    "      var ix = Array.isArray(it.value) ? Number(it.value[0]) : xTarget;\n"
    "      var dist = (Number.isFinite(ix) && Number.isFinite(xTarget)) ? Math.abs(ix - xTarget) : 0;\n"
    "      if (!byName[sName]) {\n"
    "        byName[sName] = { item: it, dist: dist };\n"
    "        paramOrder.push(sName);\n"
    "      } else if (dist < byName[sName].dist) {\n"
    "        byName[sName] = { item: it, dist: dist };\n"
    "      }\n"
    "    }\n"
    "    var el = _findActiveChartEl(null);\n"
    "    var chart = window.__llGetEChart(el);\n"
    "    if (!chart || !Number.isFinite(xTarget)) {\n"
    "      var deduped = [];\n"
    "      for (var d = 0; d < paramOrder.length; d++) deduped.push(byName[paramOrder[d]].item);\n"
    "      return deduped;\n"
    "    }\n"
    "    var model = (typeof chart.getModel === 'function') ? chart.getModel() : null;\n"
    "    var opt = (model && model.option) ? model.option : null;\n"
    "    if (!opt && typeof chart.getOption === 'function') {\n"
    "      try { opt = chart.getOption(); } catch (_) { opt = null; }\n"
    "    }\n"
    "    var seriesArr = (opt && Array.isArray(opt.series)) ? opt.series : [];\n"
    "    if (!seriesArr.length) {\n"
    "      var fallback = [];\n"
    "      for (var f = 0; f < paramOrder.length; f++) fallback.push(byName[paramOrder[f]].item);\n"
    "      return fallback;\n"
    "    }\n"
    "    var legModel = (model && typeof model.getComponent === 'function') ? model.getComponent('legend', 0) : null;\n"
    "    var legSel = (!legModel && opt.legend && opt.legend[0] && opt.legend[0].selected) ? opt.legend[0].selected : null;\n"
    "    var out = [];\n"
    "    var emitted = Object.create(null);\n"
    "    for (var sIdx = 0; sIdx < seriesArr.length; sIdx++) {\n"
    "      var s = seriesArr[sIdx];\n"
    "      if (!s || !s.name) continue;\n"
    "      var name = String(s.name);\n"
    "      if (name.charAt(0) === '_' || emitted[name]) continue;\n"
    "      if (legModel && typeof legModel.isSelected === 'function' && !legModel.isSelected(name)) continue;\n"
    "      if (legSel && legSel[name] === false) continue;\n"
    "      if (byName[name]) {\n"
    "        out.push(byName[name].item);\n"
    "        emitted[name] = true;\n"
    "        continue;\n"
    "      }\n"
    "      if (s.type !== 'line' && s.type !== 'scatter') continue;\n"
    "      var yVal = _sampleSeriesAtX(s.data, xTarget, Boolean(s.step), snapTol);\n"
    "      if (yVal === null || !Number.isFinite(yVal)) continue;\n"
    "      var clr = (s.itemStyle && s.itemStyle.color) || (s.lineStyle && s.lineStyle.color) || '#94A3B8';\n"
    "      var marker = '<span style=\"display:inline-block;margin-right:4px;border-radius:10px;width:10px;height:10px;background-color:' + clr + ';\"></span>';\n"
    "      out.push({ seriesName: name, value: [xTarget, yVal], marker: marker });\n"
    "      emitted[name] = true;\n"
    "    }\n"
    "    for (var r = 0; r < paramOrder.length; r++) {\n"
    "      var pn = paramOrder[r];\n"
    "      if (!emitted[pn]) {\n"
    "        out.push(byName[pn].item);\n"
    "        emitted[pn] = true;\n"
    "      }\n"
    "    }\n"
    "    return out;\n"
    "  };\n"
    "  if (typeof ResizeObserver === 'function' && !window.__llEChartResizeObserver) {\n"
    "    var _observedCharts = new WeakSet();\n"
    "    var _pendingResize = new Set();\n"
    "    var _rafId = 0;\n"
    "    function _flushResizes() {\n"
    "      _rafId = 0;\n"
    "      _pendingResize.forEach(function (el) {\n"
    "        if (!document.contains(el)) return;\n"
    "        try {\n"
    "          var chart = window.__llGetEChart(el);\n"
    "          if (chart && (!chart.isDisposed || !chart.isDisposed())) chart.resize();\n"
    "        } catch (_) {}\n"
    "      });\n"
    "      _pendingResize.clear();\n"
    "    }\n"
    "    var _ro = new ResizeObserver(function (entries) {\n"
    "      for (var i = 0; i < entries.length; i++) {\n"
    "        var tgt = entries[i] && entries[i].target;\n"
    "        if (tgt) _pendingResize.add(tgt);\n"
    "      }\n"
    "      if (!_rafId && _pendingResize.size) _rafId = requestAnimationFrame(_flushResizes);\n"
    "    });\n"
    "    window.__llEChartResizeObserver = _ro;\n"
    "    function _watchChartNode(el) {\n"
    "      if (!el || el.nodeType !== 1 || _observedCharts.has(el)) return;\n"
    "      _observedCharts.add(el);\n"
    "      _ro.observe(el);\n"
    "    }\n"
    "    function _scanCharts(root) {\n"
    "      if (!root || root.nodeType !== 1) return;\n"
    "      if (root.hasAttribute && root.hasAttribute('_echarts_instance_')) _watchChartNode(root);\n"
    "      if (typeof root.querySelectorAll === 'function') {\n"
    "        var found = root.querySelectorAll('[_echarts_instance_]');\n"
    "        for (var j = 0; j < found.length; j++) _watchChartNode(found[j]);\n"
    "      }\n"
    "    }\n"
    "    function _startChartObservers() {\n"
    "      var target = document.body || document.documentElement;\n"
    "      if (!target) return;\n"
    "      _scanCharts(target);\n"
    "      if (typeof MutationObserver === 'function') {\n"
    "        var _mo = new MutationObserver(function (mutations) {\n"
    "          for (var m = 0; m < mutations.length; m++) {\n"
    "            var mut = mutations[m];\n"
    "            if (mut.type === 'attributes') {\n"
    "              if (mut.target && mut.target.hasAttribute && mut.target.hasAttribute('_echarts_instance_')) {\n"
    "                _watchChartNode(mut.target);\n"
    "              }\n"
    "              continue;\n"
    "            }\n"
    "            var added = mut.addedNodes;\n"
    "            if (added) {\n"
    "              for (var a = 0; a < added.length; a++) _scanCharts(added[a]);\n"
    "            }\n"
    "            var removed = mut.removedNodes;\n"
    "            if (removed) {\n"
    "              for (var r = 0; r < removed.length; r++) {\n"
    "                var rn = removed[r];\n"
    "                if (!rn || rn.nodeType !== 1) continue;\n"
    "                if (_observedCharts.has(rn)) { _ro.unobserve(rn); _observedCharts.delete(rn); }\n"
    "                if (typeof rn.querySelectorAll === 'function') {\n"
    "                  var sub = rn.querySelectorAll('[_echarts_instance_]');\n"
    "                  for (var s = 0; s < sub.length; s++) {\n"
    "                    if (_observedCharts.has(sub[s])) { _ro.unobserve(sub[s]); _observedCharts.delete(sub[s]); }\n"
    "                  }\n"
    "                }\n"
    "              }\n"
    "            }\n"
    "          }\n"
    "        });\n"
    "        _mo.observe(target, { childList: true, subtree: true, attributes: true, attributeFilter: ['_echarts_instance_'] });\n"
    "      }\n"
    "    }\n"
    "    if (document.readyState === 'loading') {\n"
    "      document.addEventListener('DOMContentLoaded', _startChartObservers, { once: true });\n"
    "    } else {\n"
    "      _startChartObservers();\n"
    "    }\n"
    "  }\n"
    "})();\n"
    "</script>"
)


def install_theme(*, dark: bool = True, density: str = DEFAULT_UI_DENSITY) -> Any:
    """Apply Quasar brand colors, register bundled fonts, inject theme CSS & initial density, and return DarkMode."""
    d = normalize_ui_density(density)
    register_static_fonts(nicegui_app)
    ui.colors(
        primary=BRAND_BLUE,
        secondary="#455A64",
        accent=BRAND_BLUE_LIGHT,
        positive=_DARK_CHART_PALETTE["positive"],
        warning=_DARK_CHART_PALETTE["warning"],
        negative=_DARK_CHART_PALETTE["danger"],
        info=_DARK_CHART_PALETTE["info"],
        dark=_DARK_CHART_PALETTE["surface"],
        dark_page=_DARK_CHART_PALETTE["bg"],
    )
    ui.add_head_html(
        _THEME_CSS
        + f"\n<script>(function(){{var r=document.documentElement;r.classList.remove('density-comfortable','density-compact');r.classList.add('density-{d}');}})();</script>\n"
        + _NEAREST_TOOLTIP_JS
    )
    return ui.dark_mode(dark)
