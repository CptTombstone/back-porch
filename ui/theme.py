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
    "iqr_band_bg": "rgba(25, 118, 210, 0.08)",
    "datazoom_fill": "rgba(25, 118, 210, 0.16)",
    "warn_band_bg": "rgba(217, 119, 6, 0.14)",
    "is_dark": False,
}


def get_chart_palette(dark: bool = True, density: str = DEFAULT_UI_DENSITY) -> dict[str, Any]:
    """Return surface, grid, text, semantic colors, and density-scaled font sizes for ECharts & Matplotlib."""
    d = normalize_ui_density(density)
    pal = dict(_DARK_CHART_PALETTE if dark else _LIGHT_CHART_PALETTE)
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

/* Dark mode tag tones (parameter & stimulus badges; vendor tech pills use ui/colors.py) */
body.body--dark .ll-tag-dxgi      { background: rgba(32, 201, 151, 0.13);  border-color: rgba(32, 201, 151, 0.38);  color: #63E6BE; }
body.body--dark .ll-tag-wgc       { background: rgba(186, 104, 200, 0.15); border-color: rgba(186, 104, 200, 0.42); color: #CE93D8; }
body.body--dark .ll-tag-qt0       { background: rgba(41, 182, 246, 0.13);  border-color: rgba(41, 182, 246, 0.38);  color: #81D4FA; }
body.body--dark .ll-tag-qt1       { background: rgba(245, 166, 35, 0.13);  border-color: rgba(245, 166, 35, 0.38);  color: #FFD54F; }
body.body--dark .ll-tag-qt2       { background: rgba(239, 83, 80, 0.15);   border-color: rgba(239, 83, 80, 0.42);   color: #EF9A9A; }
body.body--dark .ll-tag-stim      { background: rgba(121, 134, 203, 0.16); border-color: rgba(121, 134, 203, 0.44); color: #9FA8DA; }
body.body--dark .ll-tag-neutral   { background: var(--ll-surface-alt);     border-color: var(--ll-border);         color: var(--ll-text-muted); }

/* Light mode tag tones (high-contrast text on subtle tinted fills) */
body.body--light .ll-tag-dxgi      { background: #E0F2F1; border-color: #80CBC4; color: #00695C; }
body.body--light .ll-tag-wgc       { background: #F3E5F5; border-color: #CE93D8; color: #6A1B9A; }
body.body--light .ll-tag-qt0       { background: #E1F5FE; border-color: #81D4FA; color: #01579B; }
body.body--light .ll-tag-qt1       { background: #FFF8E1; border-color: #FFE082; color: #8D5500; }
body.body--light .ll-tag-qt2       { background: #FFEBEE; border-color: #EF9A9A; color: #B71C1C; }
body.body--light .ll-tag-stim      { background: #E8EAF6; border-color: #9FA8DA; color: #283593; }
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
    align-items: center;
    justify-content: space-between;
    gap: 0.375rem;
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
.ll-ol-run::before {
    content: '';
    position: absolute;
    left: -14px;
    top: 50%;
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
.ll-ol-run--selected {
    background-color: var(--ll-selected) !important;
    border-color: var(--ll-accent) !important;
    border-left: 2px solid var(--ll-accent) !important;
    color: var(--ll-text) !important;
}
.ll-ol-run-trash {
    opacity: 0;
    transition: opacity 0.1s ease;
}
.ll-ol-run:hover .ll-ol-run-trash {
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
.ll-upper-chart {
    flex: 0 0 47%;
    min-height: 220px;
    border-bottom: 1px solid var(--ll-border);
    background-color: var(--ll-surface);
    position: relative;
    width: 100%;
    overflow: hidden;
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
    "    if (st.chartEl && document.contains(st.chartEl)) {\n"
    "      var r0 = st.chartEl.getBoundingClientRect();\n"
    "      if (st.x >= r0.left && st.x <= r0.right && st.y >= r0.top && st.y <= r0.bottom) return st.chartEl;\n"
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
    "  function _extractXY(pt) {\n"
    "    if (pt == null) return null;\n"
    "    var v = (Array.isArray(pt) ? pt : (pt && Array.isArray(pt.value) ? pt.value : null));\n"
    "    if (!v || v.length < 2 || v[0] == null || v[1] == null) return null;\n"
    "    var x = Number(v[0]);\n"
    "    var y = Number(v[1]);\n"
    "    return (Number.isFinite(x) && Number.isFinite(y)) ? [x, y] : null;\n"
    "  }\n"
    "  function _sampleSeriesAtX(data, xTarget, isStep, endSnap) {\n"
    "    if (!Array.isArray(data) || !data.length || !Number.isFinite(xTarget)) return null;\n"
    "    var bestY = null;\n"
    "    var bestSnapDist = Infinity;\n"
    "    var i = 0;\n"
    "    var n = data.length;\n"
    "    while (i < n) {\n"
    "      while (i < n && _extractXY(data[i]) === null) i++;\n"
    "      if (i >= n) break;\n"
    "      var segStart = i;\n"
    "      while (i < n && _extractXY(data[i]) !== null) i++;\n"
    "      var segEnd = i - 1;\n"
    "      var first = _extractXY(data[segStart]);\n"
    "      var last = _extractXY(data[segEnd]);\n"
    "      if (!first || !last) continue;\n"
    "      if (xTarget < first[0]) {\n"
    "        var d0 = first[0] - xTarget;\n"
    "        if (d0 <= endSnap && d0 < bestSnapDist) { bestSnapDist = d0; bestY = first[1]; }\n"
    "        continue;\n"
    "      }\n"
    "      if (xTarget > last[0]) {\n"
    "        var d1 = xTarget - last[0];\n"
    "        if (d1 <= endSnap && d1 < bestSnapDist) { bestSnapDist = d1; bestY = last[1]; }\n"
    "        continue;\n"
    "      }\n"
    "      if (segStart === segEnd) return first[1];\n"
    "      var lo = segStart;\n"
    "      var hi = segEnd;\n"
    "      while (lo + 1 < hi) {\n"
    "        var mid = (lo + hi) >> 1;\n"
    "        var mp = _extractXY(data[mid]);\n"
    "        if (mp && mp[0] <= xTarget) lo = mid; else hi = mid;\n"
    "      }\n"
    "      var p0 = _extractXY(data[lo]);\n"
    "      var p1 = _extractXY(data[hi]);\n"
    "      if (!p0 || !p1) continue;\n"
    "      if (isStep) return p0[1];\n"
    "      var span = p1[0] - p0[0];\n"
    "      if (Math.abs(span) <= 1e-12) return p0[1];\n"
    "      var t = (xTarget - p0[0]) / span;\n"
    "      return p0[1] + (p1[1] - p0[1]) * t;\n"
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
    "    if (!chart || typeof chart.getOption !== 'function' || !Number.isFinite(xTarget)) {\n"
    "      var deduped = [];\n"
    "      for (var d = 0; d < paramOrder.length; d++) deduped.push(byName[paramOrder[d]].item);\n"
    "      return deduped;\n"
    "    }\n"
    "    var opt = null;\n"
    "    try { opt = chart.getOption(); } catch (_) { opt = null; }\n"
    "    var seriesArr = (opt && Array.isArray(opt.series)) ? opt.series : [];\n"
    "    if (!seriesArr.length) {\n"
    "      var fallback = [];\n"
    "      for (var f = 0; f < paramOrder.length; f++) fallback.push(byName[paramOrder[f]].item);\n"
    "      return fallback;\n"
    "    }\n"
    "    var legSel = (opt.legend && opt.legend[0] && opt.legend[0].selected) ? opt.legend[0].selected : null;\n"
    "    var out = [];\n"
    "    var emitted = Object.create(null);\n"
    "    for (var sIdx = 0; sIdx < seriesArr.length; sIdx++) {\n"
    "      var s = seriesArr[sIdx];\n"
    "      if (!s || !s.name) continue;\n"
    "      var name = String(s.name);\n"
    "      if (name.charAt(0) === '_' || emitted[name]) continue;\n"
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
