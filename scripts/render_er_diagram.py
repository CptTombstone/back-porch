"""Generate Photoshop-safe pure-attribute SVG (zero CSS/<style>/<foreignObject>) and high-DPI PNG
ER diagrams directly from Back Porch's schema.sql.

Usage:
    python scripts/render_er_diagram.py
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = REPO_ROOT / "assets" / "fonts"
OUT_DIR = REPO_ROOT / "docs"


@dataclass(frozen=True)
class ColSpec:
    name: str
    dtype: str
    key: str = ""  # "PK", "FK", "PK,FK", "UK"


@dataclass(frozen=True)
class TableSpec:
    name: str
    group: str
    header_color: str
    cols: tuple[ColSpec, ...]
    badge: str = ""  # e.g. "COLD BLOB", "HUB", "LINK"


@dataclass(frozen=True)
class RelSpec:
    src: str
    dst: str
    src_card: str  # "1" | "01"
    dst_card: str  # "01" | "0N"
    label: str = ""
    color: str = "#64748B"


# ---------------------------------------------------------------------------
# Authoritative Back Porch v3.0 Schema Specification (all 29 tables)
# ---------------------------------------------------------------------------

BANNER_TITLE = "Back Porch v3.0 — Database Entity-Relationship Diagram"
BANNER_SUBTITLE = (
    "Data Vault Architecture · 29 Tables "
    "(11 Reference Dimensions · 4 Design/Execution · 2 Capture Hub · 12 Grain-Adjusted Satellites) "
    "· 4 Curated Views"
)

TABLES: dict[str, TableSpec] = {
    # Band 1: Reference Dimensions
    "project": TableSpec(
        "project", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("name", "TEXT"),
            ColSpec("target_runs_per_case", "INTEGER"),
            ColSpec("min_valid_shots_per_run", "INTEGER"),
            ColSpec("target_ci_moe / mode / pct", "REAL"),
            ColSpec("is_published", "INTEGER"),
            ColSpec("require_restart_between_cases", "INTEGER"),
            ColSpec("target_game_exe", "TEXT"),
        ),
    ),
    "application": TableSpec(
        "application", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("title", "TEXT"),
            ColSpec("executable_name", "TEXT"),
            ColSpec("version", "TEXT"),
        ),
    ),
    "application_version": TableSpec(
        "application_version", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("application_id", "INTEGER", "FK"),
            ColSpec("version_label", "TEXT", "UK"),
            ColSpec("release_notes", "TEXT"),
            ColSpec("created_at", "TEXT"),
        ),
    ),
    "application_setting_def": TableSpec(
        "application_setting_def", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("application_id", "INTEGER", "FK"),
            ColSpec("setting_key", "TEXT", "UK"),
            ColSpec("display_label", "TEXT"),
            ColSpec("value_type / sort_order", "TEXT"),
            ColSpec("allowed_values_json", "TEXT"),
        ),
    ),
    "application_presets": TableSpec(
        "application_presets", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("application_id", "INTEGER", "FK"),
            ColSpec("name", "TEXT"),
            ColSpec("settings_json", "TEXT"),
        ),
    ),
    "operating_system": TableSpec(
        "operating_system", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("type", "TEXT"),
            ColSpec("distro", "TEXT"),
            ColSpec("version", "TEXT"),
        ),
    ),
    "system_profile": TableSpec(
        "system_profile", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("cpu", "TEXT"),
            ColSpec("gpu", "TEXT"),
            ColSpec("gpu_driver", "TEXT"),
            ColSpec("gpu_ref_clock_mhz", "REAL"),
            ColSpec("gpu_idle_power_w / tdp_w", "REAL"),
        ),
    ),
    "display": TableSpec(
        "display", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("model", "TEXT"),
            ColSpec("display_panel_type", "TEXT"),
            ColSpec("max_refresh_rate", "REAL"),
            ColSpec("max_resolution_w / h", "INTEGER"),
            ColSpec("vrr_type / vrr_min_hz", "TEXT"),
        ),
    ),
    "peripheral": TableSpec(
        "peripheral", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("model", "TEXT"),
            ColSpec("type", "TEXT"),
            ColSpec("polling_rate_hz", "INTEGER"),
            ColSpec("connection_method", "TEXT"),
        ),
    ),
    "pipeline_technology": TableSpec(
        "pipeline_technology", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("name", "TEXT", "UK"),
            ColSpec("vendor", "TEXT"),
            ColSpec("integration_layer", "TEXT"),
            ColSpec("mechanism", "TEXT"),
            ColSpec("reduces_lat / gen_frames", "INTEGER"),
            ColSpec("upscales / denoises_frames", "INTEGER"),
        ),
    ),
    "pipeline_tech_config": TableSpec(
        "pipeline_tech_config", "ref", "#1D4ED8",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("technology_id", "INTEGER", "FK"),
            ColSpec("app_version", "TEXT"),
            ColSpec("model_version", "TEXT"),
            ColSpec("quality_preset", "TEXT"),
            ColSpec("mode", "TEXT"),
            ColSpec("multiplier / target_fps", "REAL"),
            ColSpec("extra_params", "TEXT"),
        ),
    ),

    # Band 2: Experimental Design & Execution
    "test_case": TableSpec(
        "test_case", "exec", "#4338CA",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("project_id", "INTEGER", "FK"),
            ColSpec("application_id", "INTEGER", "FK"),
            ColSpec("application_version_id", "INTEGER", "FK"),
            ColSpec("application_preset_id", "INTEGER", "FK"),
            ColSpec("setting_overrides_json", "TEXT"),
            ColSpec("operating_system_id", "INTEGER", "FK"),
            ColSpec("system_profile_id", "INTEGER", "FK"),
            ColSpec("display_id", "INTEGER", "FK"),
            ColSpec("peripheral_id", "INTEGER", "FK"),
            ColSpec("tested_resolution_w / h", "INTEGER"),
            ColSpec("tested_refresh_rate_hz", "REAL"),
            ColSpec("tested_v_sync_cond / provider", "TEXT"),
            ColSpec("tested_vrr_condition", "INTEGER"),
            ColSpec("tested_fps_cap / provider", "INTEGER"),
            ColSpec("input_stimulus / action", "TEXT"),
            ColSpec("tech_stack_key", "TEXT"),
            ColSpec("status", "TEXT"),
        ),
    ),
    "lnk_case_tech_config": TableSpec(
        "lnk_case_tech_config", "exec", "#4338CA",
        (
            ColSpec("test_case_id", "INTEGER", "PK,FK"),
            ColSpec("tech_config_id", "INTEGER", "PK,FK"),
            ColSpec("pipeline_order", "INTEGER", "UK"),
        ),
        badge="LINK",
    ),
    "project_run_queue": TableSpec(
        "project_run_queue", "exec", "#4338CA",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("project_id", "INTEGER", "FK"),
            ColSpec("block_index", "INTEGER"),
            ColSpec("position", "INTEGER"),
            ColSpec("test_case_id", "INTEGER", "FK"),
            ColSpec("status", "TEXT"),
            ColSpec("completed_run_id", "INTEGER", "FK"),
            ColSpec("created_at", "TEXT"),
        ),
        badge="RCBD",
    ),
    "test_run": TableSpec(
        "test_run", "exec", "#4338CA",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("test_case_id", "INTEGER", "FK"),
            ColSpec("title", "TEXT"),
            ColSpec("run_timestamp", "TEXT"),
            ColSpec("note", "TEXT"),
            ColSpec("game_exe / pid", "TEXT"),
            ColSpec("game_session_key", "TEXT"),
            ColSpec("scaler_exe / pid", "TEXT"),
            ColSpec("scaler_session_key", "TEXT"),
        ),
    ),

    # Band 3: Raw Truth Capture Hub
    "lnk_run_capture": TableSpec(
        "lnk_run_capture", "hub", "#B45309",
        (
            ColSpec("test_run_id", "INTEGER", "PK,FK"),
            ColSpec("capture_id", "INTEGER", "PK,FK"),
            ColSpec("linked_at", "TEXT"),
        ),
        badge="LINK",
    ),
    "hub_capture": TableSpec(
        "hub_capture", "hub", "#B45309",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("source_system", "TEXT", "UK"),
            ColSpec("file_hash", "TEXT", "UK"),
            ColSpec("file_name", "TEXT"),
            ColSpec("ingest_method", "TEXT"),
            ColSpec("captured_at", "TEXT"),
        ),
        badge="HUB",
    ),

    # Band 4A: OSLTT & PresentMon Satellites
    "sat_osltt_meta": TableSpec(
        "sat_osltt_meta", "sat_osltt", "#047857",
        (
            ColSpec("capture_id", "INTEGER", "PK,FK"),
            ColSpec("trigger_mode", "TEXT"),
            ColSpec("sensor_type", "TEXT"),
            ColSpec("mouse_action", "TEXT"),
            ColSpec("osltt_version", "TEXT"),
            ColSpec("firmware_version", "TEXT"),
            ColSpec("board_name", "TEXT"),
        ),
    ),
    "sat_osltt_latency": TableSpec(
        "sat_osltt_latency", "sat_osltt", "#047857",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("capture_id", "INTEGER", "FK"),
            ColSpec("shot_number", "INTEGER", "UK"),
            ColSpec("click / proc / disp_ms", "REAL"),
            ColSpec("total_system_input_lag_ms", "REAL"),
            ColSpec("t10 / t50 / t90 / centroid_ms", "REAL"),
            ColSpec("rise_time / interp_steps", "REAL"),
            ColSpec("waveform_flags", "TEXT"),
            ColSpec("is_excluded", "INTEGER"),
        ),
    ),
    "sat_osltt_waveform": TableSpec(
        "sat_osltt_waveform", "sat_osltt", "#047857",
        (
            ColSpec("capture_id", "INTEGER", "PK,FK"),
            ColSpec("shot_index", "INTEGER", "PK"),
            ColSpec("sample_count", "INTEGER"),
            ColSpec("sample_interval_us", "REAL"),
            ColSpec("baseline / plateau_adc", "REAL"),
            ColSpec("encoding", "TEXT"),
            ColSpec("adc_blob", "BLOB"),
        ),
        badge="COLD BLOB",
    ),
    "sat_pm_hw_telemetry": TableSpec(
        "sat_pm_hw_telemetry", "sat_pm", "#0369A1",
        (
            ColSpec("capture_id", "INTEGER", "PK,FK"),
            ColSpec("avg_gpu_power_w", "REAL"),
            ColSpec("avg_gpu_load_pct / temp_c", "REAL"),
            ColSpec("avg_gpu_clock_mhz", "INTEGER"),
            ColSpec("avg_vram_used_mb", "REAL"),
            ColSpec("avg_cpu_load / clock / pwr", "REAL"),
        ),
    ),
    "sat_pm_frametime": TableSpec(
        "sat_pm_frametime", "sat_pm", "#0369A1",
        (
            ColSpec("capture_id", "INTEGER", "PK,FK"),
            ColSpec("app_exe / runtime / mode", "TEXT"),
            ColSpec("duration_s / total_frames", "REAL"),
            ColSpec("generated_frame_pct", "REAL"),
            ColSpec("avg / p99_ms_between_presents", "REAL"),
            ColSpec("avg / p99_ms_between_disp_chg", "REAL"),
            ColSpec("avg_ms_until_displayed", "REAL"),
            ColSpec("avg_ms_gpu_busy / cpu_busy", "REAL"),
            ColSpec("avg_abs_animation_error_ms", "REAL"),
        ),
    ),
    "sat_pm_latency": TableSpec(
        "sat_pm_latency", "sat_pm", "#0369A1",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("capture_id", "INTEGER", "FK"),
            ColSpec("frame_idx", "INTEGER", "UK"),
            ColSpec("time_in_seconds", "REAL"),
            ColSpec("pc_latency_ms", "REAL"),
            ColSpec("click / all_input_to_photon", "REAL"),
            ColSpec("render_present / until_disp", "REAL"),
            ColSpec("gpu_latency_ms", "REAL"),
            ColSpec("is_excluded", "INTEGER"),
        ),
    ),

    # Band 4B: CapFrameX, Shared Per-Frame & Star Citizen Satellites
    "sat_cfx_hw_telemetry": TableSpec(
        "sat_cfx_hw_telemetry", "sat_cfx", "#6D28D9",
        (
            ColSpec("capture_id", "INTEGER", "PK,FK"),
            ColSpec("avg_gpu_core_load / clock", "REAL"),
            ColSpec("avg_gpu_power_w / limit_pct", "REAL"),
            ColSpec("avg_gpu_temp_c / vram_mb", "REAL"),
            ColSpec("avg_cpu_total / max_load", "REAL"),
            ColSpec("avg_cpu_clock / power / temp", "REAL"),
        ),
    ),
    "sat_cfx_frametime": TableSpec(
        "sat_cfx_frametime", "sat_cfx", "#6D28D9",
        (
            ColSpec("capture_id", "INTEGER", "PK,FK"),
            ColSpec("present_mode", "TEXT"),
            ColSpec("generated_frame_pct", "REAL"),
            ColSpec("avg_gpu_active / cpu_busy_ms", "REAL"),
            ColSpec("avg_ms_until_displayed", "REAL"),
            ColSpec("avg / p99_ms_between_presents", "REAL"),
            ColSpec("avg / p99_ms_between_disp_chg", "REAL"),
            ColSpec("avg_abs_animation_error_ms", "REAL"),
            ColSpec("avg_pc_latency_ms", "REAL"),
        ),
    ),
    "sat_cfx_latency": TableSpec(
        "sat_cfx_latency", "sat_cfx", "#6D28D9",
        (
            ColSpec("id", "INTEGER", "PK"),
            ColSpec("capture_id", "INTEGER", "FK"),
            ColSpec("frame_idx", "INTEGER", "UK"),
            ColSpec("pc_latency_ms", "REAL"),
            ColSpec("until_displayed_ms", "REAL"),
            ColSpec("until_render_complete_ms", "REAL"),
            ColSpec("is_excluded", "INTEGER"),
        ),
    ),
    "sat_frametime_series": TableSpec(
        "sat_frametime_series", "sat_shared", "#0E7490",
        (
            ColSpec("capture_id", "INTEGER", "PK,FK"),
            ColSpec("frame_count", "INTEGER"),
            ColSpec("encoding", "TEXT"),
            ColSpec("presents_blob", "BLOB"),
            ColSpec("display_blob", "BLOB"),
        ),
        badge="COLD BLOB",
    ),
    "sat_sc_telemetry_meta": TableSpec(
        "sat_sc_telemetry_meta", "sat_sc", "#0F766E",
        (
            ColSpec("capture_id", "INTEGER", "PK,FK"),
            ColSpec("sdk_version / debug_enabled", "TEXT"),
            ColSpec("sample_count", "INTEGER"),
            ColSpec("shard_id / shard_name", "TEXT"),
            ColSpec("game_mode / location_hierarchy", "TEXT"),
            ColSpec("vehicle_name / master_mode", "TEXT"),
            ColSpec("server_fps_avg / min / p05", "REAL"),
            ColSpec("ping_ms_avg / packet_loss_pct", "REAL"),
            ColSpec("sc_main / render / gpu_ms_avg", "REAL"),
            ColSpec("vram_used_mb_avg / budget_mb", "REAL"),
            ColSpec("menu_open_pct / raw_extra_json", "REAL"),
        ),
        badge="SC-5.0.4",
    ),
    "sat_sc_telemetry_series": TableSpec(
        "sat_sc_telemetry_series", "sat_sc", "#0F766E",
        (
            ColSpec("capture_id", "INTEGER", "PK,FK"),
            ColSpec("encoding", "TEXT"),
            ColSpec("tick_count", "INTEGER"),
            ColSpec("series_blob", "BLOB"),
        ),
        badge="COLD BLOB",
    ),
}

BAND1_X, BAND1_W = 64, 342
BAND2_X, BAND2_W = 524, 344
BAND3_X, BAND3_W = 964, 310
BAND4A_X, BAND4A_W = 1384, 360
BAND4B_X, BAND4B_W = 1848, 374

COLUMNS_LAYOUT: list[tuple[str, int, int, list[str]]] = [
    # (section_title, x, width, table_names)
    (
        "1. REFERENCE DIMENSIONS",
        BAND1_X,
        BAND1_W,
        [
            "project",
            "application",
            "application_version",
            "application_setting_def",
            "application_presets",
            "operating_system",
            "system_profile",
            "display",
            "peripheral",
            "pipeline_technology",
            "pipeline_tech_config",
        ],
    ),
    (
        "2. EXPERIMENTAL DESIGN & EXECUTION",
        BAND2_X,
        BAND2_W,
        [
            "test_case",
            "lnk_case_tech_config",
            "project_run_queue",
            "test_run",
        ],
    ),
    (
        "3. RAW CAPTURE HUB",
        BAND3_X,
        BAND3_W,
        [
            "lnk_run_capture",
            "hub_capture",
        ],
    ),
    (
        "4A. OSLTT & PRESENTMON SATELLITES",
        BAND4A_X,
        BAND4A_W,
        [
            "sat_osltt_meta",
            "sat_osltt_latency",
            "sat_osltt_waveform",
            "sat_pm_hw_telemetry",
            "sat_pm_frametime",
            "sat_pm_latency",
        ],
    ),
    (
        "4B. CAPFRAMEX, PER-FRAME & STAR CITIZEN",
        BAND4B_X,
        BAND4B_W,
        [
            "sat_cfx_hw_telemetry",
            "sat_cfx_frametime",
            "sat_cfx_latency",
            "sat_frametime_series",
            "sat_sc_telemetry_meta",
            "sat_sc_telemetry_series",
        ],
    ),
]

RELATIONSHIPS: list[RelSpec] = [
    # Col 1 -> Col 1 (intra-dimension)
    RelSpec("application", "application_version", "1", "0N", "", "#3B82F6"),
    RelSpec("application", "application_setting_def", "1", "0N", "", "#3B82F6"),
    RelSpec("application", "application_presets", "1", "0N", "", "#3B82F6"),
    RelSpec("pipeline_technology", "pipeline_tech_config", "1", "0N", "", "#3B82F6"),
    # Col 1 -> Col 2 (ordered top-to-bottom for zero-crossing waterfall into test_case & link)
    RelSpec("project", "test_case", "1", "0N", "", "#60A5FA"),
    RelSpec("application", "test_case", "1", "0N", "", "#60A5FA"),
    RelSpec("application_version", "test_case", "01", "0N", "", "#60A5FA"),
    RelSpec("application_presets", "test_case", "01", "0N", "", "#60A5FA"),
    RelSpec("operating_system", "test_case", "01", "0N", "", "#60A5FA"),
    RelSpec("system_profile", "test_case", "01", "0N", "", "#60A5FA"),
    RelSpec("display", "test_case", "1", "0N", "", "#60A5FA"),
    RelSpec("peripheral", "test_case", "01", "0N", "", "#60A5FA"),
    RelSpec("pipeline_tech_config", "lnk_case_tech_config", "1", "0N", "", "#60A5FA"),
    RelSpec("project", "project_run_queue", "1", "0N", "", "#60A5FA"),
    # Col 2 internal
    RelSpec("test_case", "lnk_case_tech_config", "1", "0N", "", "#818CF8"),
    RelSpec("test_case", "project_run_queue", "1", "0N", "", "#818CF8"),
    RelSpec("test_case", "test_run", "1", "0N", "", "#818CF8"),
    RelSpec("test_run", "project_run_queue", "01", "0N", "", "#818CF8"),
    # Col 2 -> Col 3
    RelSpec("test_run", "lnk_run_capture", "1", "0N", "", "#F59E0B"),
    RelSpec("hub_capture", "lnk_run_capture", "1", "0N", "", "#F59E0B"),
    # Col 3 -> Col 4A
    RelSpec("hub_capture", "sat_osltt_meta", "1", "01", "", "#10B981"),
    RelSpec("hub_capture", "sat_osltt_latency", "1", "0N", "", "#10B981"),
    RelSpec("hub_capture", "sat_osltt_waveform", "1", "0N", "", "#10B981"),
    RelSpec("hub_capture", "sat_pm_hw_telemetry", "1", "01", "", "#38BDF8"),
    RelSpec("hub_capture", "sat_pm_frametime", "1", "01", "", "#38BDF8"),
    RelSpec("hub_capture", "sat_pm_latency", "1", "0N", "", "#38BDF8"),
    # Col 3 -> Col 4B
    RelSpec("hub_capture", "sat_cfx_hw_telemetry", "1", "01", "", "#A78BFA"),
    RelSpec("hub_capture", "sat_cfx_frametime", "1", "01", "", "#A78BFA"),
    RelSpec("hub_capture", "sat_cfx_latency", "1", "0N", "", "#A78BFA"),
    RelSpec("hub_capture", "sat_frametime_series", "1", "01", "", "#22D3EE"),
    RelSpec("hub_capture", "sat_sc_telemetry_meta", "1", "01", "", "#2DD4BF"),
    RelSpec("hub_capture", "sat_sc_telemetry_series", "1", "01", "", "#2DD4BF"),
]

# Layout geometry constants
HEADER_H = 26
ROW_H = 18
CARD_PAD_B = 6
CARD_GAP = 12
TOP_BANNER_H = 74
SECTION_Y = 92
CARDS_START_Y = 138

BG_COLOR = "#0B1120"
CARD_BG = "#131C2E"
CARD_BORDER = "#2B3A55"
ROW_DIVIDER = "#1E293B"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
TEXT_TYPE = "#64748B"


def compute_layout() -> tuple[int, int, dict[str, tuple[int, int, int, int]]]:
    """Compute exact (x, y, w, h) bounding boxes for every table card."""
    boxes: dict[str, tuple[int, int, int, int]] = {}
    max_y = 0

    for col_idx, (_title, x, w, tnames) in enumerate(COLUMNS_LAYOUT):
        y = CARDS_START_Y
        if col_idx == 1:
            # Spread Band 2 cleanly across vertical height so connectors breathe
            gaps = [36, 44, 52]
            for i, name in enumerate(tnames):
                spec = TABLES[name]
                h = HEADER_H + len(spec.cols) * ROW_H + CARD_PAD_B
                boxes[name] = (x, y, w, h)
                y += h + (gaps[i] if i < len(gaps) else CARD_GAP)
        elif col_idx == 2:
            # Position lnk_run_capture & hub_capture vertically near the center-upper region
            y = 480
            for name in tnames:
                spec = TABLES[name]
                h = HEADER_H + len(spec.cols) * ROW_H + CARD_PAD_B
                boxes[name] = (x, y, w, h)
                y += h + 42
        else:
            for name in tnames:
                spec = TABLES[name]
                h = HEADER_H + len(spec.cols) * ROW_H + CARD_PAD_B
                boxes[name] = (x, y, w, h)
                # Leave breathing room for vertical 1:0..N crow's-foot notation between parent & child
                gap = 34 if name in ("application", "pipeline_technology") else CARD_GAP
                y += h + gap
        max_y = max(max_y, y)

    canvas_w = BAND4B_X + BAND4B_W + 36
    canvas_h = max(max_y + 40, 1520)
    return canvas_w, canvas_h, boxes


def route_relationships(
    boxes: dict[str, tuple[int, int, int, int]],
) -> list[tuple[RelSpec, list[tuple[float, float]], str, str]]:
    """Compute clean non-overlapping orthogonal polylines and endpoint directions for all relationships.

    Returns list of ``(rel, points, src_dir, dst_dir)`` where dir is ``'L' | 'R' | 'T' | 'B'``.
    """
    routed: list[tuple[RelSpec, list[tuple[float, float]], str, str]] = []

    # Separate counters to stagger gutter x-channels cleanly
    c1_to_c2_idx = 0
    c3_to_c4a_idx = 0
    c3_to_c4b_idx = 0

    for rel in RELATIONSHIPS:
        sx, sy, sw, sh = boxes[rel.src]
        dx, dy, dw, dh = boxes[rel.dst]
        scx, scy = sx + sw / 2.0, sy + sh / 2.0
        dcx, dcy = dx + dw / 2.0, dy + dh / 2.0

        # Case 1: Same column adjacent / vertical / left-gutter link
        if abs(sx - dx) < 20:
            if rel.src == "hub_capture" and rel.dst == "lnk_run_capture":
                pts = [(scx, sy), (dcx, dy + dh)]
                routed.append((rel, pts, "T", "B"))
            elif rel.src == "application" and rel.dst == "application_setting_def":
                gx = BAND1_X - 28  # inner left gutter channel (x=36)
                pts = [(sx, sy + sh - 18), (gx, sy + sh - 18), (gx, dy + HEADER_H + 10), (dx, dy + HEADER_H + 10)]
                routed.append((rel, pts, "L", "L"))
            elif rel.src == "application" and rel.dst == "application_presets":
                gx = BAND1_X - 40  # outer left gutter channel (x=24)
                pts = [(sx, sy + sh - 34), (gx, sy + sh - 34), (gx, dy + HEADER_H + 10), (dx, dy + HEADER_H + 10)]
                routed.append((rel, pts, "L", "L"))
            elif rel.src == "test_case" and rel.dst == "lnk_case_tech_config":
                pts = [(sx + sw * 0.35, sy + sh), (dx + dw * 0.35, dy)]
                routed.append((rel, pts, "B", "T"))
            elif rel.src == "test_case" and rel.dst == "project_run_queue":
                gx = sx + sw + 22
                pts = [(sx + sw, sy + sh - 22), (gx, sy + sh - 22), (gx, dy + 24), (dx + dw, dy + 24)]
                routed.append((rel, pts, "R", "R"))
            elif rel.src == "test_case" and rel.dst == "test_run":
                gx = sx + sw + 38
                pts = [(sx + sw, sy + sh - 42), (gx, sy + sh - 42), (gx, dy + 28), (dx + dw, dy + 28)]
                routed.append((rel, pts, "R", "R"))
            elif rel.src == "test_run" and rel.dst == "project_run_queue":
                pts = [(sx + sw * 0.35, sy), (dx + dw * 0.35, dy + dh)]
                routed.append((rel, pts, "T", "B"))
            else:
                # application -> application_version, pipeline_technology -> pipeline_tech_config
                pts = [(scx, sy + sh), (dcx, dy)]
                routed.append((rel, pts, "B", "T"))
            continue

        # Case 2: Col 1 -> Col 2
        if sx < BAND2_X and dx < BAND3_X:
            gx = (BAND1_X + BAND1_W) + 20 + (c1_to_c2_idx * 8.0)
            c1_to_c2_idx += 1
            src_y = sy + HEADER_H + 14 if rel.src == "project" and rel.dst == "test_case" else (
                sy + sh - 16 if rel.src == "project" else scy
            )
            if rel.dst == "test_case":
                # Align entry ports directly to exact FK rows on test_case
                port_map = {
                    "project": 1,
                    "application": 2,
                    "application_version": 3,
                    "application_presets": 4,
                    "operating_system": 6,
                    "system_profile": 7,
                    "display": 8,
                    "peripheral": 9,
                }
                row_i = port_map.get(rel.src, 1)
                dst_y = dy + HEADER_H + row_i * ROW_H + ROW_H * 0.5
            else:
                dst_y = dcy
            pts = [(sx + sw, src_y), (gx, src_y), (gx, dst_y), (dx, dst_y)]
            routed.append((rel, pts, "R", "L"))
            continue

        # Case 3: Col 2 -> Col 3 (test_run -> lnk_run_capture)
        if sx < BAND3_X and dx >= BAND3_X:
            gx = BAND2_X + BAND2_W + 58
            pts = [(sx + sw, scy), (gx, scy), (gx, dcy), (dx, dcy)]
            routed.append((rel, pts, "R", "L"))
            continue

        # Case 4: Hub (Col 3) -> Col 4A satellites
        if rel.src == "hub_capture" and dx < BAND4B_X:
            bus_x = (BAND3_X + BAND3_W) + 20 + c3_to_c4a_idx * 7.5
            # Evenly space 6 exit ports across the middle-upper right edge of hub_capture
            src_y = sy + HEADER_H + 8 + c3_to_c4a_idx * 10
            c3_to_c4a_idx += 1
            dst_y = dy + HEADER_H + 10
            pts = [(sx + sw, src_y), (bus_x, src_y), (bus_x, dst_y), (dx, dst_y)]
            routed.append((rel, pts, "R", "L"))
            continue

        # Case 5: Hub (Col 3) -> Col 4B satellites (route cleanly via top/bottom bridges into Col 4A/4B gutter)
        if rel.src == "hub_capture" and dx >= BAND4B_X:
            gutter_x = (BAND4A_X + BAND4A_W) + 24 + c3_to_c4b_idx * 8.5
            if c3_to_c4b_idx < 3:
                # Top bridge cleanly BELOW the section heading (y=92) and ABOVE sat_osltt_meta (y=138)
                bridge_y = 112 + c3_to_c4b_idx * 7
                hub_bus_x = (BAND3_X + BAND3_W) + 68 + c3_to_c4b_idx * 7
                exit_y = sy + 6 + c3_to_c4b_idx * 6
                dst_y = dy + HEADER_H + 10
                pts = [
                    (sx + sw, exit_y),
                    (hub_bus_x, exit_y),
                    (hub_bus_x, bridge_y),
                    (gutter_x, bridge_y),
                    (gutter_x, dst_y),
                    (dx, dst_y),
                ]
            else:
                # Bottom bridge below Col 4A
                pm_lat = boxes["sat_pm_latency"]
                bridge_y = pm_lat[1] + pm_lat[3] + 18 + (c3_to_c4b_idx - 3) * 7
                hub_bus_x = (BAND3_X + BAND3_W) + 54 + (c3_to_c4b_idx - 3) * 7
                exit_y = sy + sh - 24 + (c3_to_c4b_idx - 3) * 8
                dst_y = dy + HEADER_H + 10
                pts = [
                    (sx + sw, exit_y),
                    (hub_bus_x, exit_y),
                    (hub_bus_x, bridge_y),
                    (gutter_x, bridge_y),
                    (gutter_x, dst_y),
                    (dx, dst_y),
                ]
            c3_to_c4b_idx += 1
            routed.append((rel, pts, "R", "L"))
            continue

    return routed


def _crows_foot_segments(
    x: float,
    y: float,
    direction: str,
    card: str,
) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], tuple[float, float, float] | None]:
    """Return line segments and optional circle `(cx, cy, r)` for ER crow's-foot notation.

    ``direction`` is the side of the table box where the line attaches ('L', 'R', 'T', 'B').
    The unit vector `(ux, uy)` points AWAY from the box into the connector.
    """
    ux, uy = {"L": (-1.0, 0.0), "R": (1.0, 0.0), "T": (0.0, -1.0), "B": (0.0, 1.0)}[direction]
    px, py = -uy, ux  # perpendicular

    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    circle: tuple[float, float, float] | None = None

    def _bar(dist: float, half: float = 5.0) -> tuple[tuple[float, float], tuple[float, float]]:
        bx, by = x + ux * dist, y + uy * dist
        return ((bx - px * half, by - py * half), (bx + px * half, by + py * half))

    if card == "1":
        segs.append(_bar(5.0, 5.0))
        segs.append(_bar(9.0, 5.0))
    elif card == "01":
        segs.append(_bar(5.0, 5.0))
        circle = (x + ux * 11.5, y + uy * 11.5, 3.2)
    elif card == "0N":
        # Crow's foot prongs fanning onto the box edge + optional zero circle behind
        tip_x, tip_y = x + ux * 9.5, y + uy * 9.5
        segs.append(((tip_x, tip_y), (x + px * 5.5, y + py * 5.5)))
        segs.append(((tip_x, tip_y), (x - px * 5.5, y - py * 5.5)))
        circle = (x + ux * 13.5, y + uy * 13.5, 3.2)
    return segs, circle


# ---------------------------------------------------------------------------
# 1. Pure-Attribute Photoshop-Safe SVG Writer (ZERO <style> / <foreignObject>)
# ---------------------------------------------------------------------------


def write_pure_svg(
    out_path: Path,
    canvas_w: int,
    canvas_h: int,
    boxes: dict[str, tuple[int, int, int, int]],
    routed: list[tuple[RelSpec, list[tuple[float, float]], str, str]],
) -> None:
    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_w}" height="{canvas_h}" viewBox="0 0 {canvas_w} {canvas_h}">',
        f'  <rect x="0" y="0" width="{canvas_w}" height="{canvas_h}" fill="{BG_COLOR}"/>',
        # Top title banner
        f'  <rect x="0" y="0" width="{canvas_w}" height="{TOP_BANNER_H}" fill="#111A2E"/>',
        f'  <line x1="0" y1="{TOP_BANNER_H}" x2="{canvas_w}" y2="{TOP_BANNER_H}" stroke="#1E293B" stroke-width="1.5"/>',
        f'  <text x="{BAND1_X}" y="34" fill="#F8FAFC" font-family="Segoe UI, Arial, sans-serif" font-size="22" font-weight="bold">{escape(BANNER_TITLE)}</text>',
        f'  <text x="{BAND1_X}" y="56" fill="#94A3B8" font-family="Segoe UI, Arial, sans-serif" font-size="13">{escape(BANNER_SUBTITLE)}</text>',
    ]

    # Column section headings
    for title, x, w, _tnames in COLUMNS_LAYOUT:
        lines.append(
            f'  <text x="{x}" y="{SECTION_Y + 8}" fill="#94A3B8" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="11.5" font-weight="bold" letter-spacing="0.8">{escape(title)}</text>'
        )

    # Relationships layer (behind cards)
    lines.append('  <g id="relationships">')
    for rel, pts, sdir, ddir in routed:
        d_str = " ".join(f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py) in enumerate(pts))
        lines.append(
            f'    <path d="{d_str}" fill="none" stroke="{rel.color}" stroke-width="1.4" stroke-opacity="0.72" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for (ex, ey), ed, card in ((pts[0], sdir, rel.src_card), (pts[-1], ddir, rel.dst_card)):
            segs, circ = _crows_foot_segments(ex, ey, ed, card)
            for (x1, y1), (x2, y2) in segs:
                lines.append(
                    f'    <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                    f'stroke="{rel.color}" stroke-width="1.5" stroke-linecap="round"/>'
                )
            if circ is not None:
                cx, cy, cr = circ
                lines.append(
                    f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{cr:.1f}" fill="{BG_COLOR}" '
                    f'stroke="{rel.color}" stroke-width="1.4"/>'
                )
    lines.append("  </g>")

    # Table cards layer
    lines.append('  <g id="tables">')
    for name, (x, y, w, h) in boxes.items():
        spec = TABLES[name]
        lines.append(
            f'    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" ry="4" '
            f'fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1.2"/>'
        )
        lines.append(
            f'    <rect x="{x}" y="{y}" width="{w}" height="{HEADER_H}" rx="4" ry="4" fill="{spec.header_color}"/>'
        )
        # Square off bottom corners of header bar
        lines.append(
            f'    <rect x="{x}" y="{y + HEADER_H - 4}" width="{w}" height="4" fill="{spec.header_color}"/>'
        )
        lines.append(
            f'    <text x="{x + 10}" y="{y + 17.5}" fill="#FFFFFF" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="12.5" font-weight="bold">{escape(spec.name)}</text>'
        )
        if spec.badge:
            bw = max(44, len(spec.badge) * 6.5 + 10)
            bx = x + w - bw - 6
            lines.append(
                f'    <rect x="{bx:.1f}" y="{y + 5}" width="{bw:.1f}" height="16" rx="2" ry="2" '
                f'fill="#0B1120" fill-opacity="0.45"/>'
            )
            lines.append(
                f'    <text x="{bx + bw / 2.0:.1f}" y="{y + 16.5}" text-anchor="middle" fill="#F8FAFC" '
                f'font-family="Consolas, monospace" font-size="9" font-weight="bold">{escape(spec.badge)}</text>'
            )

        for idx, col in enumerate(spec.cols):
            ry = y + HEADER_H + idx * ROW_H
            if idx > 0:
                lines.append(
                    f'    <line x1="{x + 1}" y1="{ry}" x2="{x + w - 1}" y2="{ry}" '
                    f'stroke="{ROW_DIVIDER}" stroke-width="1"/>'
                )
            text_y = ry + 13
            if col.key:
                k_color = "#F59E0B" if "PK" in col.key else ("#38BDF8" if "FK" in col.key else "#A78BFA")
                lines.append(
                    f'    <text x="{x + 9}" y="{text_y}" fill="{k_color}" font-family="Consolas, monospace" '
                    f'font-size="9.5" font-weight="bold">{escape(col.key)}</text>'
                )
            col_x = x + 48
            name_clr = "#F8FAFC" if "PK" in col.key else "#CBD5E1"
            lines.append(
                f'    <text x="{col_x}" y="{text_y}" fill="{name_clr}" font-family="Segoe UI, Arial, sans-serif" '
                f'font-size="11">{escape(col.name)}</text>'
            )
            lines.append(
                f'    <text x="{x + w - 9}" y="{text_y}" text-anchor="end" fill="{TEXT_TYPE}" '
                f'font-family="Consolas, monospace" font-size="9.5">{escape(col.dtype)}</text>'
            )
    lines.append("  </g>")

    # Curated Views & Legend panel under Band 3
    vx, vy, vw, vh = BAND3_X, 900, BAND3_W, 150
    lines.extend(
        [
            f'  <rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" rx="4" ry="4" fill="#111A2E" stroke="#334155" stroke-width="1.2" stroke-dasharray="5,3"/>',
            f'  <text x="{vx + 12}" y="{vy + 22}" fill="#E2E8F0" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="bold">CURATED ANALYTICAL VIEWS (4)</text>',
            f'  <text x="{vx + 12}" y="{vy + 46}" fill="#38BDF8" font-family="Consolas, monospace" font-size="11">vw_run_hw_telemetry</text>',
            f'  <text x="{vx + 12}" y="{vy + 68}" fill="#38BDF8" font-family="Consolas, monospace" font-size="11">vw_run_hw_telemetry_coalesced</text>',
            f'  <text x="{vx + 12}" y="{vy + 90}" fill="#38BDF8" font-family="Consolas, monospace" font-size="11">vw_run_frame_time</text>',
            f'  <text x="{vx + 12}" y="{vy + 112}" fill="#38BDF8" font-family="Consolas, monospace" font-size="11">vw_run_latency_samples</text>',
            f'  <text x="{vx + 12}" y="{vy + 136}" fill="#64748B" font-family="Segoe UI, Arial, sans-serif" font-size="10">Cold BLOBs excluded from all hot views</text>',
        ]
    )

    lx, ly, lw, lh = BAND3_X, 1074, BAND3_W, 184
    lines.extend(
        [
            f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="4" ry="4" fill="#111A2E" stroke="#334155" stroke-width="1.2"/>',
            f'  <text x="{lx + 12}" y="{ly + 22}" fill="#E2E8F0" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="bold">NOTATION &amp; LEGEND</text>',
            f'  <text x="{lx + 12}" y="{ly + 46}" fill="#F59E0B" font-family="Consolas, monospace" font-size="10.5" font-weight="bold">PK</text>',
            f'  <text x="{lx + 52}" y="{ly + 46}" fill="#CBD5E1" font-family="Segoe UI, Arial, sans-serif" font-size="11">Primary Key</text>',
            f'  <text x="{lx + 12}" y="{ly + 66}" fill="#38BDF8" font-family="Consolas, monospace" font-size="10.5" font-weight="bold">FK</text>',
            f'  <text x="{lx + 52}" y="{ly + 66}" fill="#CBD5E1" font-family="Segoe UI, Arial, sans-serif" font-size="11">Foreign Key</text>',
            f'  <text x="{lx + 12}" y="{ly + 86}" fill="#A78BFA" font-family="Consolas, monospace" font-size="10.5" font-weight="bold">UK</text>',
            f'  <text x="{lx + 52}" y="{ly + 86}" fill="#CBD5E1" font-family="Segoe UI, Arial, sans-serif" font-size="11">Unique Constraint</text>',
            f'  <rect x="{lx + 12}" y="{ly + 98}" width="64" height="16" rx="2" ry="2" fill="#0F766E"/>',
            f'  <text x="{lx + 44}" y="{ly + 110}" text-anchor="middle" fill="#FFFFFF" font-family="Consolas, monospace" font-size="9" font-weight="bold">COLD BLOB</text>',
            f'  <text x="{lx + 84}" y="{ly + 110}" fill="#CBD5E1" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">Decoded lazily off hot paths</text>',
            f'  <line x1="{lx + 12}" y1="{ly + 136}" x2="{lx + 52}" y2="{ly + 136}" stroke="#94A3B8" stroke-width="1.5"/>',
            f'  <line x1="{lx + 17}" y1="{ly + 131}" x2="{lx + 17}" y2="{ly + 141}" stroke="#94A3B8" stroke-width="1.5"/>',
            f'  <line x1="{lx + 21}" y1="{ly + 131}" x2="{lx + 21}" y2="{ly + 141}" stroke="#94A3B8" stroke-width="1.5"/>',
            f'  <circle cx="{lx + 39}" cy="{ly + 136}" r="3.2" fill="#111A2E" stroke="#94A3B8" stroke-width="1.4"/>',
            f'  <line x1="{lx + 43}" y1="{ly + 136}" x2="{lx + 52}" y2="{ly + 131}" stroke="#94A3B8" stroke-width="1.5"/>',
            f'  <line x1="{lx + 43}" y1="{ly + 136}" x2="{lx + 52}" y2="{ly + 141}" stroke="#94A3B8" stroke-width="1.5"/>',
            f'  <text x="{lx + 62}" y="{ly + 140}" fill="#CBD5E1" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">One to Zero-or-Many (1 : 0..N)</text>',
            f'  <line x1="{lx + 12}" y1="{ly + 162}" x2="{lx + 52}" y2="{ly + 162}" stroke="#94A3B8" stroke-width="1.5"/>',
            f'  <line x1="{lx + 17}" y1="{ly + 157}" x2="{lx + 17}" y2="{ly + 167}" stroke="#94A3B8" stroke-width="1.5"/>',
            f'  <line x1="{lx + 21}" y1="{ly + 157}" x2="{lx + 21}" y2="{ly + 167}" stroke="#94A3B8" stroke-width="1.5"/>',
            f'  <circle cx="{lx + 40}" cy="{ly + 162}" r="3.2" fill="#111A2E" stroke="#94A3B8" stroke-width="1.4"/>',
            f'  <line x1="{lx + 47}" y1="{ly + 157}" x2="{lx + 47}" y2="{ly + 167}" stroke="#94A3B8" stroke-width="1.5"/>',
            f'  <text x="{lx + 62}" y="{ly + 166}" fill="#CBD5E1" font-family="Segoe UI, Arial, sans-serif" font-size="10.5">One to Zero-or-One (1 : 0..1)</text>',
        ]
    )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Crisp High-DPI PNG Renderer via Pillow (2x Supersampled)
# ---------------------------------------------------------------------------


def _load_font(candidates: Sequence[Path | str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in candidates:
        path = Path(p)
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def write_high_dpi_png(
    out_path: Path,
    canvas_w: int,
    canvas_h: int,
    boxes: dict[str, tuple[int, int, int, int]],
    routed: list[tuple[RelSpec, list[tuple[float, float]], str, str]],
    *,
    scale: int = 2,
) -> None:
    S = scale
    img = Image.new("RGB", (canvas_w * S, canvas_h * S), BG_COLOR)
    draw = ImageDraw.Draw(img)

    f_title = _load_font([FONT_DIR / "RobotoCondensed-Bold.ttf", r"C:\Windows\Fonts\segoeuib.ttf"], 22 * S)
    f_sub = _load_font([FONT_DIR / "RobotoCondensed-Regular.ttf", r"C:\Windows\Fonts\segoeui.ttf"], 13 * S)
    f_sec = _load_font([FONT_DIR / "RobotoCondensed-Bold.ttf", r"C:\Windows\Fonts\segoeuib.ttf"], 12 * S)
    f_hdr = _load_font([FONT_DIR / "RobotoCondensed-Bold.ttf", r"C:\Windows\Fonts\segoeuib.ttf"], 13 * S)
    f_col = _load_font([FONT_DIR / "RobotoCondensed-Regular.ttf", r"C:\Windows\Fonts\segoeui.ttf"], 11 * S)
    f_mono = _load_font([r"C:\Windows\Fonts\consola.ttf", FONT_DIR / "RobotoCondensed-Regular.ttf"], 10 * S)
    f_mono_b = _load_font([r"C:\Windows\Fonts\consolab.ttf", FONT_DIR / "RobotoCondensed-Bold.ttf"], 9 * S)

    # Top banner
    draw.rectangle([0, 0, canvas_w * S, TOP_BANNER_H * S], fill="#111A2E")
    draw.line([0, TOP_BANNER_H * S, canvas_w * S, TOP_BANNER_H * S], fill="#1E293B", width=2 * S)
    draw.text((BAND1_X * S, 14 * S), BANNER_TITLE, fill="#F8FAFC", font=f_title)
    draw.text(
        (BAND1_X * S, 44 * S),
        BANNER_SUBTITLE,
        fill="#94A3B8",
        font=f_sub,
    )

    for title, x, _w, _tnames in COLUMNS_LAYOUT:
        draw.text((x * S, (SECTION_Y - 4) * S), title, fill="#94A3B8", font=f_sec)

    # Connectors
    for rel, pts, sdir, ddir in routed:
        spts = [(p[0] * S, p[1] * S) for p in pts]
        draw.line(spts, fill=rel.color, width=max(2, int(1.5 * S)), joint="curve")
        for (ex, ey), ed, card in ((pts[0], sdir, rel.src_card), (pts[-1], ddir, rel.dst_card)):
            segs, circ = _crows_foot_segments(ex, ey, ed, card)
            for (x1, y1), (x2, y2) in segs:
                draw.line([(x1 * S, y1 * S), (x2 * S, y2 * S)], fill=rel.color, width=max(2, int(1.5 * S)))
            if circ is not None:
                cx, cy, cr = circ
                draw.ellipse(
                    [(cx - cr) * S, (cy - cr) * S, (cx + cr) * S, (cy + cr) * S],
                    fill=BG_COLOR,
                    outline=rel.color,
                    width=max(2, int(1.4 * S)),
                )

    # Table cards
    for name, (x, y, w, h) in boxes.items():
        spec = TABLES[name]
        draw.rounded_rectangle(
            [x * S, y * S, (x + w) * S, (y + h) * S],
            radius=4 * S,
            fill=CARD_BG,
            outline=CARD_BORDER,
            width=max(2, int(1.2 * S)),
        )
        draw.rounded_rectangle(
            [x * S, y * S, (x + w) * S, (y + HEADER_H) * S],
            radius=4 * S,
            fill=spec.header_color,
        )
        draw.rectangle(
            [x * S, (y + HEADER_H - 4) * S, (x + w) * S, (y + HEADER_H) * S],
            fill=spec.header_color,
        )
        draw.text(((x + 10) * S, (y + 5) * S), spec.name, fill="#FFFFFF", font=f_hdr)

        if spec.badge:
            bbox = draw.textbbox((0, 0), spec.badge, font=f_mono_b)
            tw = (bbox[2] - bbox[0]) / S
            bw = max(44.0, tw + 12.0)
            bx = x + w - bw - 6
            draw.rounded_rectangle(
                [bx * S, (y + 5) * S, (bx + bw) * S, (y + 21) * S],
                radius=2 * S,
                fill="#0B1120",
            )
            draw.text(((bx + 6) * S, (y + 8) * S), spec.badge, fill="#F8FAFC", font=f_mono_b)

        for idx, col in enumerate(spec.cols):
            ry = y + HEADER_H + idx * ROW_H
            if idx > 0:
                draw.line([(x + 1) * S, ry * S, (x + w - 1) * S, ry * S], fill=ROW_DIVIDER, width=S)
            if col.key:
                k_color = "#F59E0B" if "PK" in col.key else ("#38BDF8" if "FK" in col.key else "#A78BFA")
                draw.text(((x + 9) * S, (ry + 4) * S), col.key, fill=k_color, font=f_mono_b)
            name_clr = "#F8FAFC" if "PK" in col.key else "#CBD5E1"
            draw.text(((x + 48) * S, (ry + 3) * S), col.name, fill=name_clr, font=f_col)
            tb = draw.textbbox((0, 0), col.dtype, font=f_mono)
            tw_px = tb[2] - tb[0]
            draw.text(((x + w - 9) * S - tw_px, (ry + 4) * S), col.dtype, fill=TEXT_TYPE, font=f_mono)

    # Views panel
    vx, vy, vw, vh = BAND3_X, 900, BAND3_W, 150
    draw.rounded_rectangle([vx * S, vy * S, (vx + vw) * S, (vy + vh) * S], radius=4 * S, fill="#111A2E", outline="#334155", width=2)
    draw.text(((vx + 12) * S, (vy + 10) * S), "CURATED ANALYTICAL VIEWS (4)", fill="#E2E8F0", font=f_hdr)
    for i, vname in enumerate(("vw_run_hw_telemetry", "vw_run_hw_telemetry_coalesced", "vw_run_frame_time", "vw_run_latency_samples")):
        draw.text(((vx + 12) * S, (vy + 35 + i * 22) * S), vname, fill="#38BDF8", font=f_mono)
    draw.text(((vx + 12) * S, (vy + 126) * S), "Cold BLOBs excluded from all hot views", fill="#64748B", font=f_col)

    # Legend panel
    lx, ly, lw, lh = BAND3_X, 1074, BAND3_W, 184
    draw.rounded_rectangle([lx * S, ly * S, (lx + lw) * S, (ly + lh) * S], radius=4 * S, fill="#111A2E", outline="#334155", width=2)
    draw.text(((lx + 12) * S, (ly + 10) * S), "NOTATION & LEGEND", fill="#E2E8F0", font=f_hdr)
    for i, (tag, clr, desc) in enumerate((("PK", "#F59E0B", "Primary Key"), ("FK", "#38BDF8", "Foreign Key"), ("UK", "#A78BFA", "Unique Constraint"))):
        yy = ly + 36 + i * 20
        draw.text(((lx + 12) * S, yy * S), tag, fill=clr, font=f_mono_b)
        draw.text(((lx + 52) * S, (yy - 1) * S), desc, fill="#CBD5E1", font=f_col)
    draw.rounded_rectangle([(lx + 12) * S, (ly + 98) * S, (lx + 76) * S, (ly + 114) * S], radius=2 * S, fill="#0F766E")
    draw.text(((lx + 18) * S, (ly + 101) * S), "COLD BLOB", fill="#FFFFFF", font=f_mono_b)
    draw.text(((lx + 84) * S, (ly + 99) * S), "Decoded lazily off hot paths", fill="#CBD5E1", font=f_col)

    # Crow's-foot legend items
    for row_y, card, text in ((ly + 136, "0N", "One to Zero-or-Many (1 : 0..N)"), (ly + 162, "01", "One to Zero-or-One (1 : 0..1)")):
        draw.line([(lx + 12) * S, row_y * S, (lx + 52) * S, row_y * S], fill="#94A3B8", width=2 * S)
        for ex, ed, c_kind in ((lx + 12, "R", "1"), (lx + 52, "L", card)):
            segs, circ = _crows_foot_segments(ex, row_y, ed, c_kind)
            for (x1, y1), (x2, y2) in segs:
                draw.line([(x1 * S, y1 * S), (x2 * S, y2 * S)], fill="#94A3B8", width=2 * S)
            if circ is not None:
                cx, cy, cr = circ
                draw.ellipse([(cx - cr) * S, (cy - cr) * S, (cx + cr) * S, (cy + cr) * S], fill="#111A2E", outline="#94A3B8", width=2 * S)
        draw.text(((lx + 62) * S, (row_y - 6) * S), text, fill="#CBD5E1", font=f_col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)


def main() -> None:
    cw, ch, boxes = compute_layout()
    routed = route_relationships(boxes)
    svg_path = OUT_DIR / "schema_er_diagram.svg"
    png_path = OUT_DIR / "schema_er_diagram.png"
    write_pure_svg(svg_path, cw, ch, boxes, routed)
    write_high_dpi_png(png_path, cw, ch, boxes, routed, scale=2)
    print(f"Wrote {svg_path.relative_to(REPO_ROOT)} ({svg_path.stat().st_size:,} bytes)")
    print(f"Wrote {png_path.relative_to(REPO_ROOT)} ({png_path.stat().st_size:,} bytes, {cw * 2}x{ch * 2}px)")


if __name__ == "__main__":
    main()
