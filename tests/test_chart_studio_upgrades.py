from __future__ import annotations

import io
import re

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.image as mpimg
import matplotlib.patheffects as pe
import numpy as np

from ui.chart_renderers import (
    ChartConfig,
    build_grouped_subtitle_pills,
    draw_chart,
    figure_size,
    get_compatible_grouped_metrics,
    get_quick_grouped_combos,
    resolve_additional_bar_metrics,
    resolve_subbar_textures,
)
from ui.chart_studio import _export_chart_bytes_sync


def _make_studio_case(
    cid: int,
    *,
    preset: str | None = "Very High",
    base_settings: dict | None = None,
    overrides: dict | None = None,
    avg_disp_ms: float = 6.0,
    p99_disp_ms: float = 7.8,
    p999_disp_ms: float = 9.5,
    lat_geomean: float = 18.0,
    lat_p95: float = 23.0,
    lat_ci_moe: float = 0.65,
    fg_tech: str | None = None,
    fg_mult: float | None = None,
) -> dict:
    eff_base = (
        dict(base_settings)
        if base_settings is not None
        else {
            "ambient_occlusion": "Very High",
            "shadows": "Very High",
            "volumetric_clouds": "Very High",
            "textures": "Ultra",
            "lighting": "High",
            "reflections": "High",
            "foliage": "High",
            "post_processing": "High",
            "tessellation": "On",
            "anisotropic_filtering": "16x",
            "volumetric_fog": "High",
            "water_quality": "High",
        }
    )
    eff_ov = dict(overrides or {})
    tech_stack = []
    if fg_tech:
        tech_stack.append(
            {
                "config_id": 100 + cid,
                "technology_name": fg_tech,
                "vendor": "NVIDIA",
                "generates_frames": 1,
                "mode": "FIXED",
                "multiplier": fg_mult or 2.0,
            }
        )
    tested_app = f"Death Stranding 2 ({preset})" if preset else "Death Stranding 2"
    return {
        "id": cid,
        "application_id": 42,
        "app_title": "Death Stranding 2",
        "tested_app": tested_app,
        "app_version": "1.10",
        "app_version_label": "1.10",
        "app_preset_name": preset,
        "app_settings_json": eff_base,
        "setting_overrides_json": eff_ov,
        "display_id": 1,
        "display_model": "LG 45GX950",
        "tested_resolution_w": 5120,
        "tested_resolution_h": 2160,
        "tested_refresh_rate_hz": 165.0,
        "tested_vrr_condition": True,
        "tested_v_sync_condition": "OFF",
        "tested_framerate_cap": 0,
        "system_profile_id": 1,
        "operating_system_id": 1,
        "input_stimulus": "CLICK",
        "fg_technology": fg_tech,
        "fg_mode": "FIXED" if fg_tech else None,
        "fg_multiplier": fg_mult if fg_tech else None,
        "tech_stack": tech_stack,
        "avg_disp_ms": avg_disp_ms,
        "avg_ft_ms": avg_disp_ms,
        "avg_present_ms": avg_disp_ms,
        "p99_disp_ms": p99_disp_ms,
        "p99_ft_ms": p99_disp_ms,
        "p999_disp_ms": p999_disp_ms,
        "avg_fps": 1000.0 / avg_disp_ms,
        "p1_low_fps": 1000.0 / p99_disp_ms,
        "p01_low_fps": 1000.0 / p999_disp_ms,
        "avg_gpu_power_w": 320.0,
        "fps_per_watt": (1000.0 / avg_disp_ms) / 320.0,
        "run_count": 3,
        "stats": {
            "count": 90,
            "geomean": lat_geomean,
            "mean": lat_geomean + 0.3,
            "median": lat_geomean - 0.1,
            "p95": lat_p95,
            "stddev": 1.2,
            "ci_95_moe_ms": lat_ci_moe,
            "geomean_ci_low": lat_geomean - lat_ci_moe,
            "geomean_ci_high": lat_geomean + lat_ci_moe,
        },
        "telemetry_stats": {
            "displayed_fps": {"count": 3, "mean": 1000.0 / avg_disp_ms, "stddev": 1.1},
        },
        "telemetry_run_values": {
            "displayed_fps": [1000.0 / avg_disp_ms - 1.0, 1000.0 / avg_disp_ms, 1000.0 / avg_disp_ms + 1.0],
        },
        "telemetry_sources": {"displayed_fps": ["PRESENTMON"]},
    }


def _ref_data() -> dict:
    return {
        "system_profiles": [{"id": 1, "gpu": "RTX 5090", "cpu": "9800X3D"}],
        "operating_systems": [{"id": 1, "type": "Windows", "version": "11 24H2"}],
        "application_setting_defs": [],
    }


def _pill_texts(pills: list) -> list[str]:
    return [p[0] if isinstance(p, tuple) else str(p) for p in pills]


# ---------------------------------------------------------------------------
# 1. Preset-Aware Settings Pills & Guaranteed Bounded Wrapping
# ---------------------------------------------------------------------------


def test_preset_aware_settings_pills_all_three_modes_and_bounded_wrapping() -> None:
    ref = _ref_data()

    # A. Single preset ("Very High"), 0 overrides, mode="preset_overrides"
    cases_single = [
        _make_studio_case(1, preset="Very High", overrides={}, fg_tech=None),
        _make_studio_case(2, preset="Very High", overrides={}, fg_tech="DLSS-FG", fg_mult=2),
    ]
    cfg_po = ChartConfig(settings_display="preset_overrides", metric="displayed_fps")
    _, pills_po = build_grouped_subtitle_pills(cases_single, ref, cfg_po)
    txts_po = _pill_texts(pills_po)
    assert any(t == "Preset: Very High" for t in txts_po)
    assert not any("Anisotropic" in t or "Volumetric" in t for t in txts_po)
    # App pill avoids duplicating "(Very High)" when Preset pill is displayed
    app_pill = next(t for t in txts_po if t.startswith("App:"))
    assert "(Very High)" not in app_pill
    assert "Death Stranding 2 (v1.10)" in app_pill

    # B. Single preset ("Very High") + 1 shared override ("rt_reflections": "Ultra")
    cases_ov = [
        _make_studio_case(1, preset="Very High", overrides={"rt_reflections": "Ultra"}),
        _make_studio_case(2, preset="Very High", overrides={"rt_reflections": "Ultra"}, fg_tech="DLSS-FG", fg_mult=2),
    ]
    _, pills_ov = build_grouped_subtitle_pills(cases_ov, ref, cfg_po)
    txts_ov = _pill_texts(pills_ov)
    preset_pill = next(t for t in txts_ov if t.startswith("Preset: Very High"))
    assert "+RT Reflections: Ultra" in preset_pill
    assert "Volumetric" not in preset_pill

    # C. Mixed presets ("Max Settings" + "Very High") -> suppresses inherited baseline settings wall
    cases_mixed = [
        _make_studio_case(1, preset="Max Settings"),
        _make_studio_case(2, preset="Very High"),
    ]
    _, pills_mixed = build_grouped_subtitle_pills(cases_mixed, ref, cfg_po)
    txts_mixed = _pill_texts(pills_mixed)
    assert not any(t.startswith("Settings:") for t in txts_mixed)

    # D. Preset Only mode -> emits only Preset name, never raw setting dumps
    cfg_only = ChartConfig(settings_display="preset_only", metric="displayed_fps")
    _, pills_only = build_grouped_subtitle_pills(cases_ov, ref, cfg_only)
    txts_only = _pill_texts(pills_only)
    assert any(t == "Preset: Very High" for t in txts_only)
    assert not any("RT Reflections" in t for t in txts_only)

    # E. All Settings mode with 12+ long settings -> wraps cleanly within figure width (zero right-edge clipping)
    cfg_all = ChartConfig(settings_display="all_settings", metric="displayed_fps", title="All Settings Wrap Test")
    c_set, pills_all = build_grouped_subtitle_pills(cases_single, ref, cfg_all)
    assert any(t.startswith("Settings:") for t in _pill_texts(pills_all))

    fig = Figure(figsize=figure_size("bars", len(cases_single)), dpi=100)
    FigureCanvasAgg(fig)
    draw_chart(fig, cases_single, c_set, pills_all, cfg_all)
    renderer = fig.canvas.get_renderer()
    fig_w_px = fig.get_size_inches()[0] * fig.dpi
    for txt_artist in fig.texts:
        bb = txt_artist.get_window_extent(renderer=renderer)
        assert bb.x1 <= fig_w_px - 8.0, f"Header pill clipped right edge: x1={bb.x1} vs fig_w_px={fig_w_px}"


# ---------------------------------------------------------------------------
# 2. Transparent Video Overlay Theme & True Transparent PNG / SVG Exports
# ---------------------------------------------------------------------------


def test_video_overlay_transparent_theme_alpha_png_svg_and_text_halos() -> None:
    ref = _ref_data()
    cases = [
        _make_studio_case(1, avg_disp_ms=6.0, fg_tech=None),
        _make_studio_case(2, avg_disp_ms=4.2, fg_tech="DLSS-FG", fg_mult=2),
        _make_studio_case(3, avg_disp_ms=3.1, fg_tech="DLSS-FG", fg_mult=4),
    ]
    cfg = ChartConfig(
        chart_type="bars",
        metric="displayed_fps",
        chart_theme="Video Overlay (Transparent)",
        title="Video Overlay Test",
    )
    c_set, pills = build_grouped_subtitle_pills(cases, ref, cfg)
    fig = Figure(figsize=figure_size("bars", len(cases)), dpi=120)
    FigureCanvasAgg(fig)
    draw_chart(fig, cases, c_set, pills, cfg)

    assert fig.patch.get_alpha() == 0.0
    assert fig.axes[0].patch.get_alpha() == 0.0

    # Title and axis tick labels carry Stroke path effects for video legibility
    assert fig._suptitle is not None
    sup_fx = fig._suptitle.get_path_effects() or []
    assert any(isinstance(fx, pe.Stroke) for fx in sup_fx)
    y_lbls = fig.axes[0].get_yticklabels()
    assert y_lbls and any(isinstance(fx, pe.Stroke) for fx in (y_lbls[0].get_path_effects() or []))

    # Exported PNG has RGBA alpha == 0 at corners and opaque bars (> 200/255) in plot interior
    png_bytes = _export_chart_bytes_sync("png", cfg, cases, cases, ref, len(cases), 3, None)
    img = mpimg.imread(io.BytesIO(png_bytes), format="png")
    assert img.ndim == 3 and img.shape[2] == 4
    alpha = img[:, :, 3]
    assert float(alpha[2, 2]) == 0.0
    assert float(alpha[2, -3]) == 0.0
    assert float(alpha[-3, 2]) == 0.0
    assert float(alpha[-3, -3]) == 0.0
    assert float(np.max(alpha)) > (200.0 / 255.0)

    # Exported SVG contains NO opaque full-canvas background rectangle
    svg_bytes = _export_chart_bytes_sync("svg", cfg, cases, cases, ref, len(cases), 3, None)
    svg_text = svg_bytes.decode("utf-8")
    assert "<svg" in svg_text
    assert not re.search(r'<g id="patch_1">\s*<path[^>]*fill:\s*#(?!none)[0-9a-fA-F]{3,6}', svg_text)


# ---------------------------------------------------------------------------
# 3. Grouped Multi-Metric Horizontal Bars
# ---------------------------------------------------------------------------


def test_grouped_bar_unit_compatibility_and_pruning() -> None:
    fps_compat = {m["key"] for m in get_compatible_grouped_metrics("displayed_fps")}
    assert "p1_low_fps" in fps_compat
    assert "p01_low_fps" in fps_compat
    assert "displayed_fps" not in fps_compat
    assert "avg_frametime_ms" not in fps_compat
    assert "gpu_power_w" not in fps_compat

    ft_compat = {m["key"] for m in get_compatible_grouped_metrics("avg_frametime_ms")}
    assert "p99_frametime_ms" in ft_compat
    assert "laft_ms" in ft_compat
    assert "displayed_fps" not in ft_compat

    # Pruning strips incompatible metrics and caps at 3 additional bars
    pruned = resolve_additional_bar_metrics(
        "displayed_fps",
        ["p1_low_fps", "avg_frametime_ms", "p01_low_fps", "presented_fps", "p1_low_fps"],
    )
    assert pruned == ["p1_low_fps", "p01_low_fps", "presented_fps"]

    assert len(get_quick_grouped_combos("displayed_fps")) >= 2
    assert len(get_quick_grouped_combos("avg_frametime_ms")) >= 2


def test_grouped_horizontal_bars_fps_and_frametime_laft_with_ci_and_transparent_export() -> None:
    ref = _ref_data()
    cases = [
        _make_studio_case(1, avg_disp_ms=6.0, p99_disp_ms=7.8, lat_geomean=18.5, fg_tech=None),
        _make_studio_case(2, avg_disp_ms=4.2, p99_disp_ms=5.6, lat_geomean=22.4, fg_tech="DLSS-FG", fg_mult=2),
        _make_studio_case(3, avg_disp_ms=3.1, p99_disp_ms=4.4, lat_geomean=26.1, fg_tech="DLSS-FG", fg_mult=4),
        _make_studio_case(4, avg_disp_ms=2.2, p99_disp_ms=3.8, lat_geomean=30.8, fg_tech="DLSS-FG", fg_mult=6),
    ]

    # 1. Avg FPS + 1% Low FPS across 4 cases -> 2 * 4 = 8 bars, distinct Y offsets, legend, taller figure
    h_single = figure_size("bars", len(cases), n_bars_per_case=1)[1]
    h_grouped = figure_size("bars", len(cases), n_bars_per_case=2)[1]
    assert h_grouped > h_single

    cfg_fps = ChartConfig(
        chart_type="bars",
        metric="displayed_fps",
        additional_bar_metrics=["p1_low_fps"],
        bar_error_bars="ci95",
        title="Grouped FPS",
    )
    c_set, pills = build_grouped_subtitle_pills(cases, ref, cfg_fps)
    fig_fps = Figure(figsize=figure_size("bars", len(cases), n_bars_per_case=2), dpi=100)
    FigureCanvasAgg(fig_fps)
    draw_chart(fig_fps, cases, c_set, pills, cfg_fps)
    ax_fps = fig_fps.axes[0]
    base_bars = [
        p
        for p in ax_fps.patches
        if p.get_width() > 0.0 and p.get_gid() not in ("subbar_hatch_overlay", "subbar_border_overlay")
    ]
    assert len(base_bars) == 2 * len(cases)
    y_positions = sorted(round(p.get_y(), 3) for p in base_bars)
    assert len(set(y_positions)) == 2 * len(cases)
    leg = ax_fps.get_legend()
    assert leg is not None
    leg_labels = [t.get_text() for t in leg.get_texts()]
    assert "Avg FPS" in leg_labels
    assert "1% Low FPS" in leg_labels

    # 2. Avg FT + P99 FT + LAFT with 95% CI enabled + Video Overlay (Transparent) theme
    #    Verifies zero crash when sub-metrics (P99 / LAFT) lack CI, short-bar outside label placement, & transparent PNG/SVG
    cfg_ft = ChartConfig(
        chart_type="bars",
        metric="avg_frametime_ms",
        additional_bar_metrics=["p99_frametime_ms", "laft_ms"],
        bar_error_bars="ci95",
        chart_theme="video_overlay",
        title="Grouped Frametime + LAFT",
    )
    c_set_ft, pills_ft = build_grouped_subtitle_pills(cases, ref, cfg_ft)
    fig_ft = Figure(figsize=figure_size("bars", len(cases), n_bars_per_case=3), dpi=100)
    FigureCanvasAgg(fig_ft)
    draw_chart(fig_ft, cases, c_set_ft, pills_ft, cfg_ft)
    ax_ft = fig_ft.axes[0]
    ft_patches = [
        p
        for p in ax_ft.patches
        if p.get_width() > 0.0 and p.get_gid() not in ("subbar_hatch_overlay", "subbar_border_overlay")
    ]
    assert len(ft_patches) == 3 * len(cases)

    # Short Avg FT bar (2.2 ms vs LAFT ~20-30 ms) places its label cleanly outside (ha="left")
    short_bar_texts = [t for t in ax_ft.texts if t.get_text().startswith("2.20")]
    assert short_bar_texts and short_bar_texts[0].get_ha() == "left"

    # Transparent PNG & SVG export succeed cleanly with grouped bars
    png_bytes = _export_chart_bytes_sync("png", cfg_ft, cases, cases, ref, len(cases), 3, None)
    svg_bytes = _export_chart_bytes_sync("svg", cfg_ft, cases, cases, ref, len(cases), 3, None)
    img_ft = mpimg.imread(io.BytesIO(png_bytes), format="png")
    assert float(img_ft[2, 2, 3]) == 0.0
    assert b"<svg" in svg_bytes


def test_p01_low_fps_persistence_and_lazy_backfill_for_legacy_captures(tmp_path) -> None:
    """Verify PresentMon ingest persists P99.9 (0.1% Low FPS) and legacy NULL rows lazily hydrate & backfill."""
    from unittest.mock import patch
    import pytest
    import db
    import services
    from parsers.presentmon import parse_presentmon_csv

    db_path = tmp_path / "p01_low.db"
    db.init_db(db_path)

    # Build a synthetic 200-frame PresentMon CSV with 2 clear 0.1%-tail spikes (20.0 ms = 50 FPS)
    rows_csv = [
        "Application,TimeInSeconds,MsBetweenPresents,MsBetweenDisplayChange,MsUntilDisplayed,MsGPUBusy,PresentMode,AllowsTearing,SyncInterval,Dropped"
    ]
    t = 0.0
    for idx in range(200):
        ft = 20.0 if idx in (50, 150) else (8.0 if idx % 20 == 0 else 4.0)
        t += ft / 1000.0
        rows_csv.append(f"DS2.exe,{t:.6f},{ft:.3f},{ft:.3f},2.0,3.5,Hardware: Independent Flip,1,0,0")
    csv_bytes = ("\n".join(rows_csv) + "\n").encode("utf-8")

    parsed = parse_presentmon_csv(csv_bytes, "pm_test.csv")
    assert parsed["frametime"]["p999_ms_between_display_change"] is not None
    assert parsed["frametime"]["p999_ms_between_display_change"] == pytest.approx(20.0, rel=0.05)

    with patch.object(services, "get_connection", side_effect=lambda: db.get_connection(db_path)):
        app_id = services.save_application({"title": "Death Stranding 2", "executable_name": "DS2.exe"})
        disp_id = services.save_display(
            {
                "model": "LG 27GX790B",
                "display_panel_type": "OLED",
                "max_refresh_rate": 540.0,
                "max_resolution_w": 2560,
                "max_resolution_h": 1440,
                "vrr_type": "G-sync-compatible/Freesync",
            }
        )
        sp_id = services.save_system_profile({"gpu": "RTX 5090", "cpu": "9800X3D"})
        proj_id = services.create_project("P01 Test")
        case_id = services.save_test_case(
            {
                "project_id": proj_id,
                "application_id": app_id,
                "display_id": disp_id,
                "system_profile_id": sp_id,
                "tested_refresh_rate_hz": 540.0,
            }
        )
        services.import_presentmon_bytes(case_id, csv_bytes, "pm_test.csv")
        ref = services.get_reference_data()

        # 1. Freshly ingested capture exposes p01_low_fps immediately on the hot path
        listed, _ = services.list_test_cases_with_stats(proj_id)
        assert len(listed) == 1
        assert listed[0]["p01_low_fps"] == pytest.approx(50.0, rel=0.05)

        # 2. Simulate a legacy pre-upgrade capture where p999_ms_between_* is NULL
        with db.get_connection(db_path) as conn:
            conn.execute(
                "UPDATE sat_pm_frametime SET p999_ms_between_presents = NULL, p999_ms_between_display_change = NULL;"
            )
        legacy_cases, _ = services.list_test_cases_with_stats(proj_id)
        assert legacy_cases[0]["p01_low_fps"] is None

        # 3. Chart Studio worker path lazily hydrates AND backfills SQLite
        assert services.hydrate_cases_p01_low_fps(legacy_cases) is True
        assert legacy_cases[0]["p01_low_fps"] == pytest.approx(50.0, rel=0.05)

        # 4. Subsequent hot-path load now has p01_low_fps populated without BLOB decoding
        reloaded, _ = services.list_test_cases_with_stats(proj_id)
        assert reloaded[0]["p01_low_fps"] == pytest.approx(50.0, rel=0.05)

        # 5. Grouped horizontal bars render all 3 bars (Avg FPS, 1% Low FPS, 0.1% Low FPS)
        cfg = ChartConfig(
            chart_type="bars",
            metric="displayed_fps",
            additional_bar_metrics=["p1_low_fps", "p01_low_fps"],
        )
        c_set, pills = build_grouped_subtitle_pills(reloaded, ref, cfg)
        fig = Figure(figsize=figure_size("bars", 1, n_bars_per_case=3), dpi=100)
        FigureCanvasAgg(fig)
        draw_chart(fig, reloaded, c_set, pills, cfg)
        bar_patches = [
            p
            for p in fig.axes[0].patches
            if p.get_width() > 0.0 and p.get_gid() not in ("subbar_hatch_overlay", "subbar_border_overlay")
        ]
        assert len(bar_patches) == 3


# ---------------------------------------------------------------------------
# 4. Bar Texture Controls, Hatch Knockout Legibility & Value Label Placement
# ---------------------------------------------------------------------------


def test_resolve_subbar_textures_modes_opacity_and_custom_bounds() -> None:
    solid = resolve_subbar_textures(3, "solid", 0.5)
    assert [t["pattern"] for t in solid] == ["", "", ""]
    assert all(t["opacity"] == 0.0 for t in solid)

    subtle = resolve_subbar_textures(4, "subtle")
    assert [t["pattern"] for t in subtle] == ["", "//", "xx", ".."]
    assert subtle[0]["opacity"] == 0.0
    assert subtle[1]["opacity"] == 0.35
    assert subtle[1]["linewidth"] == 0.65

    bold = resolve_subbar_textures(4, "bold")
    assert [t["pattern"] for t in bold] == ["", "///", "xxx", "..."]
    assert bold[1]["opacity"] == 0.75
    assert bold[1]["linewidth"] == 0.95

    # Custom patterns respect overrides, clamp opacity, and stay bounds-safe when series count changes
    custom = resolve_subbar_textures(4, "custom", 0.60, ["vert", "rdiag"])
    assert [t["pattern"] for t in custom] == ["||", "\\\\", "xx", ".."]
    assert all(t["opacity"] == 0.60 for t in custom)
    custom_shrunk = resolve_subbar_textures(1, "custom", 0.02, ["diag", "cross", "dots"])
    assert len(custom_shrunk) == 1
    assert custom_shrunk[0]["pattern"] == "//"
    assert custom_shrunk[0]["opacity"] == 0.10


def test_hatch_knockout_bbox_zorder_and_solid_cleanliness() -> None:
    from matplotlib.colors import to_rgba

    ref = _ref_data()
    # Bright NVIDIA lime/green fills where black hatching used to obscure inside digits
    cases = [
        _make_studio_case(1, avg_disp_ms=2.3, p99_disp_ms=5.2, fg_tech="DLSS-FG", fg_mult=6),
        _make_studio_case(2, avg_disp_ms=2.2, p99_disp_ms=4.8, fg_tech="DLSS-FG", fg_mult=6),
    ]
    for c in cases:
        c["p01_low_fps"] = 135.0

    # 1. Subtle hatch mode: hatched bars get overlay patches + inside-bar solid knockout bbox above hatch zorder
    cfg_hatched = ChartConfig(
        chart_type="bars",
        metric="displayed_fps",
        additional_bar_metrics=["p1_low_fps", "p01_low_fps"],
        subbar_texture_mode="subtle",
        subbar_texture_opacity=0.35,
        bar_label_placement="auto",
        chart_theme="video_overlay",
    )
    c_set, pills = build_grouped_subtitle_pills(cases, ref, cfg_hatched)
    fig_h = Figure(figsize=figure_size("bars", len(cases), n_bars_per_case=3), dpi=100)
    FigureCanvasAgg(fig_h)
    draw_chart(fig_h, cases, c_set, pills, cfg_hatched)
    ax_h = fig_h.axes[0]

    base_bars = [
        p
        for p in ax_h.patches
        if p.get_width() > 0.0 and p.get_gid() not in ("subbar_hatch_overlay", "subbar_border_overlay")
    ]
    hatch_overlays = [p for p in ax_h.patches if p.get_gid() == "subbar_hatch_overlay"]
    fade_veils = [im for im in ax_h.images if im.get_gid() == "subbar_hatch_fade_veil"]
    assert len(base_bars) == 6
    # Series 0 is solid, series 1 & 2 are hatched -> 2 * 2 = 4 hatch overlays + 4 smooth gradient fade veils
    assert len(hatch_overlays) == 4
    assert len(fade_veils) == 4
    max_hatch_z = max(p.get_zorder() for p in hatch_overlays)
    for ho in hatch_overlays:
        assert ho.get_edgecolor()[3] <= 0.36
        assert ho.get_facecolor()[3] == 0.0

    # Smooth fade veils ramp alpha monotonically from 0.0 (left) to bar_alpha (right) using exact bar RGB
    base_rgbs = {tuple(round(c, 2) for c in to_rgba(b.get_facecolor())[:3]) for b in base_bars}
    for veil in fade_veils:
        assert veil.get_zorder() > max_hatch_z
        arr = np.asarray(veil.get_array(), dtype=float)
        assert arr.ndim == 3 and arr.shape[2] == 4
        alphas = arr[0, :, 3]
        assert float(alphas[0]) == 0.0
        assert float(alphas[-1]) >= 0.90
        assert np.all(np.diff(alphas) >= -1e-9)
        veil_rgb = tuple(round(float(arr[0, -1, ch]), 2) for ch in range(3))
        assert veil_rgb in base_rgbs

    # Labels sit cleanly above both hatch overlays and fade veils with no hard rectangular bbox
    max_veil_z = max(im.get_zorder() for im in fade_veils)
    assert all(t.get_zorder() > max_veil_z for t in ax_h.texts)
    assert all(t.get_bbox_patch() is None for t in ax_h.texts)

    # 2. Solid mode: zero hatch overlays and zero gradient fade veils
    cfg_solid = ChartConfig(
        chart_type="bars",
        metric="displayed_fps",
        additional_bar_metrics=["p1_low_fps", "p01_low_fps"],
        subbar_texture_mode="solid",
        bar_label_placement="auto",
    )
    fig_s = Figure(figsize=figure_size("bars", len(cases), n_bars_per_case=3), dpi=100)
    FigureCanvasAgg(fig_s)
    draw_chart(fig_s, cases, c_set, pills, cfg_solid)
    ax_s = fig_s.axes[0]
    assert [p for p in ax_s.patches if p.get_gid() == "subbar_hatch_overlay"] == []
    assert [im for im in ax_s.images if im.get_gid() == "subbar_hatch_fade_veil"] == []


def test_value_label_placement_outside_right_across_all_themes_and_exports() -> None:
    ref = _ref_data()
    cases = [
        _make_studio_case(1, avg_disp_ms=6.0, p99_disp_ms=7.5, lat_geomean=20.0, fg_tech=None),
        _make_studio_case(2, avg_disp_ms=3.0, p99_disp_ms=4.5, lat_geomean=25.0, fg_tech="DLSS-FG", fg_mult=4),
    ]

    for theme_id in ("dark", "light", "video_overlay"):
        cfg = ChartConfig(
            chart_type="bars",
            metric="geomean",
            additional_bar_metrics=["latency_p95_ms"],
            bar_error_bars="ci95",
            show_bar_ci_text=True,
            subbar_texture_mode="bold",
            subbar_texture_opacity=0.70,
            bar_label_placement="outside",
            chart_theme=theme_id,
            dark_mode=(theme_id != "light"),
        )
        c_set, pills = build_grouped_subtitle_pills(cases, ref, cfg)
        fig = Figure(figsize=figure_size("bars", len(cases), n_bars_per_case=2), dpi=100)
        FigureCanvasAgg(fig)
        draw_chart(fig, cases, c_set, pills, cfg)
        ax = fig.axes[0]
        x_lo, x_hi = ax.get_xlim()
        base_bars = [
            p
            for p in ax.patches
            if p.get_width() > 0.0 and p.get_gid() not in ("subbar_hatch_overlay", "subbar_border_overlay")
        ]
        assert len(base_bars) == 4
        assert len(ax.texts) == 4

        # Every bar's outside label sits strictly past its bar tip (and CI upper cap!) and inside xlim
        for t in ax.texts:
            assert t.get_ha() == "left"
            tx, ty = t.get_position()
            matching_bar = min(base_bars, key=lambda b: abs((b.get_y() + b.get_height() / 2.0) - ty))
            assert tx > matching_bar.get_width()
            assert tx < x_hi
            if theme_id == "video_overlay":
                assert any(isinstance(fx, pe.Stroke) for fx in (t.get_path_effects() or []))

        png_bytes = _export_chart_bytes_sync("png", cfg, cases, cases, ref, len(cases), 3, None)
        svg_bytes = _export_chart_bytes_sync("svg", cfg, cases, cases, ref, len(cases), 3, None)
        assert b"<svg" in svg_bytes
        if theme_id == "video_overlay":
            img = mpimg.imread(io.BytesIO(png_bytes), format="png")
            assert float(img[2, 2, 3]) == 0.0


def test_custom_colors_legend_shows_texture_only_not_case_colors() -> None:
    from matplotlib.colors import to_rgba

    ref = _ref_data()
    cases = [
        _make_studio_case(1, avg_disp_ms=1000.0 / 119.3, p99_disp_ms=1000.0 / 110.7, fg_tech=None),
        _make_studio_case(2, avg_disp_ms=1000.0 / 156.8, p99_disp_ms=1000.0 / 139.1, fg_tech=None),
        _make_studio_case(3, avg_disp_ms=1000.0 / 165.1, p99_disp_ms=1000.0 / 161.9, fg_tech=None),
    ]
    for c in cases:
        c["p01_low_fps"] = 105.0

    cfg = ChartConfig(
        chart_type="bars",
        metric="displayed_fps",
        additional_bar_metrics=["p1_low_fps", "p01_low_fps"],
        bar_style="custom",
        custom_colors={1: "#FB923C", 2: "#EAB308", 3: "#10B981"},
        subbar_texture_mode="subtle",
        subbar_texture_opacity=0.60,
        chart_theme="dark",
    )
    c_set, pills = build_grouped_subtitle_pills(cases, ref, cfg)
    fig = Figure(figsize=figure_size("bars", len(cases), n_bars_per_case=3), dpi=100)
    FigureCanvasAgg(fig)
    draw_chart(fig, cases, c_set, pills, cfg)

    from matplotlib.patches import Rectangle

    leg = fig.axes[0].get_legend()
    assert leg is not None
    orange_rgb = tuple(round(v, 2) for v in to_rgba("#FB923C")[:3])
    leg_patches = [p for p in leg.findobj(Rectangle) if p is not leg.legendPatch]
    assert len(leg_patches) >= 3
    for p in leg_patches:
        fc = to_rgba(p.get_facecolor())
        # Texture-only swatches must never carry Case #1's custom orange fill
        assert tuple(round(v, 2) for v in fc[:3]) != orange_rgb
        assert fc[3] == 0.0
    assert any(p.get_hatch() for p in leg_patches)
