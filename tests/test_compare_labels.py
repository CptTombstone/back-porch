from __future__ import annotations

from ui.chart_renderers import case_label_lines
from ui.echart_helpers import build_compare_distribution_option, echart_palette
from ui.workbench_helpers import build_compare_case_labels, format_compare_run_label


def _make_hl2_case(
    cid: int,
    *,
    cap: int | None,
    cap_prov: str | None = None,
    vsync: str | None = "DOUBLE_BUFFER",
    vsync_prov: str | None = None,
    vrr: bool | None = None,
    hz: float = 165.0,
    preset: str | None = None,
    ram_prof: str | None = None,
    tech_stack: list[dict] | None = None,
    created_via: str | None = "quick_capture",
    note: str | None = None,
    time_str: str = "12:36",
    is_baseline: bool = False,
) -> dict:
    badges = {"ram": ram_prof} if ram_prof else {}
    return {
        "id": cid,
        "application_id": 9,
        "app_title": "Half-Life 2",
        "tested_app": f"Half-Life 2 ({preset})" if preset else "Half-Life 2",
        "app_preset_name": preset,
        "display_id": 1,
        "display_model": "LG 45GX950",
        "tested_resolution_w": 5120,
        "tested_resolution_h": 2160,
        "tested_refresh_rate_hz": hz,
        "tested_vrr_condition": vrr,
        "tested_v_sync_condition": vsync,
        "tested_v_sync_provider": vsync_prov,
        "tested_framerate_cap": cap,
        "tested_framerate_cap_provider": cap_prov,
        "component_profile_badges": badges,
        "component_profiles_summary": ram_prof or "",
        "resolved_profiles": {"domain_badges": badges},
        "tech_stack": list(tech_stack or ()),
        "tech_config_ids": [int(s["config_id"]) for s in (tech_stack or ()) if s.get("config_id")],
        "created_via": created_via,
        "is_baseline": is_baseline,
        "runs": [
            {
                "id": 700 + cid,
                "index": 1,
                "title": f"pmbridge_hl2_{cid}",
                "note": note,
                "time_str": time_str,
                "run_timestamp": f"2027-01-02 {time_str}:00",
            }
        ],
    }


def test_compare_labels_cap_varying_hl2_set_never_shows_baseline() -> None:
    cases = [
        _make_hl2_case(185, cap=500, note="500 fps cap"),
        _make_hl2_case(188, cap=158, note="158 fps engine-cap"),
        _make_hl2_case(190, cap=120, note="120 fps engine-cap"),
    ]

    full = build_compare_case_labels(cases, include_case_id=True, include_app_name=True)
    assert full[185]["short_label"] == "#185 Half-Life 2 · Cap 500"
    assert full[188]["short_label"] == "#188 Half-Life 2 · Cap 158"
    assert full[190]["short_label"] == "#190 Half-Life 2 · Cap 120"
    for cid in (185, 188, 190):
        assert "Baseline" not in full[cid]["short_label"]
        assert full[cid]["pills"] == [f"Cap {cases[[185, 188, 190].index(cid)]['tested_framerate_cap']}"]

    assert "cap 500" in full[185]["search_text"]
    assert "158 fps engine-cap" in full[188]["search_text"]
    assert "half-life 2" in full[190]["search_text"]

    # Compact mode (include_app_name=False)
    compact = build_compare_case_labels(cases, include_case_id=True, include_app_name=False)
    assert compact[185]["short_label"] == "#185 · Cap 500"
    assert compact[188]["short_label"] == "#188 · Cap 158"
    assert compact[190]["short_label"] == "#190 · Cap 120"

    # Run label preserves resolved case identity + Run N + run note snippet
    run_lbl = format_compare_run_label(full[188], 1, case_id=188, run_note="158 fps engine-cap")
    assert run_lbl == "#188 Half-Life 2 · Cap 158 · Run 1 (158 fps engine-cap)"


def test_compare_labels_three_state_fps_cap_honesty() -> None:
    cases = [
        _make_hl2_case(1, cap=None, note="unspecified quick run", time_str="12:30"),
        _make_hl2_case(2, cap=0, created_via=None),
        _make_hl2_case(3, cap=120, created_via=None),
    ]
    res = build_compare_case_labels(cases, include_case_id=True, include_app_name=True)

    # None MUST NOT fabricate "Uncapped"
    assert "Uncapped" not in res[1]["short_label"]
    assert "Uncapped" not in res[1]["pills"]
    assert res[1]["fallback_tag"] == "unspecified quick run"
    assert res[1]["short_label"] == "#1 Half-Life 2 · unspecified quick run"

    # Explicit 0 renders "Uncapped"
    assert res[2]["pills"] == ["Uncapped"]
    assert res[2]["short_label"] == "#2 Half-Life 2 · Uncapped"

    # Positive integer renders "Cap 120"
    assert res[3]["pills"] == ["Cap 120"]
    assert res[3]["short_label"] == "#3 Half-Life 2 · Cap 120"


def test_compare_labels_unresolved_identical_quick_captures_use_note_or_quick_time() -> None:
    cases = [
        _make_hl2_case(185, cap=None, vsync=None, note=None, time_str="12:36"),
        _make_hl2_case(188, cap=None, vsync=None, note="158 fps engine-cap", time_str="12:48"),
        _make_hl2_case(189, cap=None, vsync=None, note="120 fps engine-cap", time_str="12:51"),
    ]
    res = build_compare_case_labels(cases, include_case_id=True, include_app_name=True)
    assert res[185]["short_label"] == "#185 Half-Life 2 · Quick · 12:36"
    assert res[188]["short_label"] == "#188 Half-Life 2 · 158 fps engine-cap"
    assert res[189]["short_label"] == "#189 Half-Life 2 · 120 fps engine-cap"
    for cid in (185, 188, 189):
        assert "Baseline" not in res[cid]["short_label"]


def test_compare_labels_single_case_uses_context_or_structured_descriptor() -> None:
    c185 = _make_hl2_case(185, cap=500)
    c188 = _make_hl2_case(188, cap=158)
    c190 = _make_hl2_case(190, cap=120)

    # Single selected case with project context -> inherits distinguishing Cap 500
    with_ctx = build_compare_case_labels([c185], context_cases=[c185, c188, c190])
    assert with_ctx[185]["short_label"] == "#185 Half-Life 2 · Cap 500"
    assert "Baseline" not in with_ctx[185]["short_label"]

    # Single selected case with NO context -> still uses Cap 500 factual pill / descriptor (never Baseline)
    no_ctx = build_compare_case_labels([c185])
    assert "Cap 500" in no_ctx[185]["short_label"]
    assert "Baseline" not in no_ctx[185]["short_label"]


def test_compare_labels_mixed_factors_surface_only_varying_dimensions() -> None:
    cases = [
        _make_hl2_case(
            301,
            cap=0,
            vsync="OFF",
            preset="Max Settings",
            ram_prof="DDR5-4800 JEDEC",
            created_via=None,
        ),
        _make_hl2_case(
            302,
            cap=0,
            vsync="MAILBOX",
            vsync_prov="DRIVER",
            preset="Very High",
            ram_prof="DDR5-6200 CL28",
            created_via=None,
        ),
    ]
    res = build_compare_case_labels(cases, include_case_id=True, include_app_name=True)
    # Identical cap=0 ("Uncapped") is hoisted/constant, so only varying preset, V-Sync, and RAM appear
    assert "Uncapped" not in res[301]["pills"]
    assert "Uncapped" not in res[302]["pills"]
    assert "Max Settings" in res[301]["pills"]
    assert "V-Sync OFF" in res[301]["pills"]
    assert "RAM: DDR5-4800 JEDEC" in res[301]["pills"]
    assert "Very High" in res[302]["pills"]
    assert "V-Sync Mailbox (Driver)" in res[302]["pills"]
    assert "RAM: DDR5-6200 CL28" in res[302]["pills"]


def test_distribution_chart_excludes_guides_from_legend_while_rendering_marklines() -> None:
    pal = echart_palette(True)
    dist_data = {
        "x_label": "Display Time (ms)",
        "x_min": 4.0,
        "x_max": 12.0,
        "series": [
            {
                "label": "#185 Half-Life 2 · Cap 500",
                "color": "#38BDF8",
                "has_data": True,
                "points": [[6.0, 22.5], [6.1, 41.0], [6.2, 18.0]],
            },
            {
                "label": "#188 Half-Life 2 · Cap 158",
                "color": "#F59E0B",
                "has_data": True,
                "points": [[6.3, 19.0], [6.4, 38.0], [6.5, 16.0]],
            },
        ],
        "guides": [
            {"x": 6.94, "label": "144 Hz (6.9 ms)"},
            {"x": 8.33, "label": "120 Hz (8.3 ms)"},
        ],
    }
    opt = build_compare_distribution_option(dist_data, pal, show_slider=True)

    # Legend explicitly lists ONLY real comparison series — never "_guides"
    legend_data = opt["legend"]["data"]
    assert legend_data == ["#185 Half-Life 2 · Cap 500", "#188 Half-Life 2 · Cap 158"]
    assert "_guides" not in legend_data

    # The silent _guides series still carries vertical markLines for refresh-rate guides
    guide_series = [s for s in opt["series"] if s.get("name") == "_guides"]
    assert len(guide_series) == 1
    mark_labels = [m["label"]["formatter"] for m in guide_series[0]["markLine"]["data"]]
    assert "144 Hz (6.9 ms)" in mark_labels
    assert "120 Hz (8.3 ms)" in mark_labels


def test_chart_studio_case_label_lines_omits_baseline_when_cap_varies() -> None:
    tc_500 = _make_hl2_case(185, cap=500, vsync="DOUBLE_BUFFER")
    tc_158 = _make_hl2_case(188, cap=158, vsync="DOUBLE_BUFFER")
    # common_set has vsync common, cap varying
    lines_500 = case_label_lines(tc_500, common_set={"vsync", "tested_app", "input_stimulus"})
    lines_158 = case_label_lines(tc_158, common_set={"vsync", "tested_app", "input_stimulus"})
    assert "Cap 500" in lines_500
    assert "Baseline" not in lines_500
    assert "Cap 158" in lines_158
    assert "Baseline" not in lines_158
