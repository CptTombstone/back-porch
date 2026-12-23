from __future__ import annotations

import inspect
import re
from typing import Any, Callable

from nicegui import ui

from analysis.invariants import (
    all_stages_for_case,
    analyze_case_invariants,
    collect_common_props,
    denoiser_stages_for_case,
    fg_factor_label,
    fg_stages_for_case,
    fg_stages_or_fallback,
    fg_version_parts,
    format_app_setting_entry,
    format_cap,
    format_quality_preset,
    format_setting_key,
    format_upscaling_stage_label,
    is_warp_tech,
    lat_stages_for_case,
    parse_extra,
    scalar_extra_params,
    stage_version_key,
    stimulus_label,
    tech_role_for_stage,
    upscaling_stages_for_case,
)
from analysis.settings import (
    format_model_preset,
    format_preset_variant_clause,
    format_scaling_clause,
    format_setting_token,
    is_reconstruction_tech,
    parse_json_dict,
)
import services
from ui.colors import (
    VENDOR_COLORS,
    bar_color_for_case,
    contrast_vendor_color,
    hex_to_rgb01,
    pill_style_css,
    resolve_tech_pill_colors,
    vendor_family_for_tech,
)


_LAYER_ORDER = {
    "IN_GAME": 1,
    "INJECTOR_MOD": 2,
    "DRIVER": 3,
    "EXTERNAL_APP": 4,
}

_STIMULUS_SLUGS = {
    "CLICK": "",
    "MOUSE_MOVE": "MOVE",
    "HOLD_CLICK": "HOLD",
    "KEY_PRESS": "KEY",
    "GAMEPAD": "PAD",
    "AUDIO": "AUDIO",
}


def current_client() -> Any:
    """Safely capture the active NiceGUI client before an `await` so callbacks survive slot rebuilds."""
    try:
        return ui.context.client
    except RuntimeError:
        return None


def safe_notify(
    message: Any,
    *,
    client: Any = None,
    **kwargs: Any,
) -> bool:
    """Show a NiceGUI notification even if the originating widget/slot was deleted during an `await`.

    Pass ``client=current_client()`` captured *before* an ``await`` in async handlers living inside
    ``@ui.refreshable`` containers or dialogs. Falls back to the current slot context when omitted.
    Returns ``True`` if queued, ``False`` if the client/slot is no longer alive.
    """
    target = client
    if target is None:
        try:
            ui.notify(message, **kwargs)
            return True
        except RuntimeError:
            return False
    if getattr(target, "is_deleted", False):
        return False
    try:
        with target:
            ui.notify(message, **kwargs)
        return True
    except RuntimeError:
        return False


def fmt(val: float | None, digits: int = 2) -> str:
    return "—" if val is None else f"{float(val):.{digits}f}"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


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


def format_fg_version_tag(
    tech: str | None,
    app_ver: str | None,
    model_ver: str | None,
) -> str | None:
    parts = [p for p in fg_version_parts(tech, app_ver, model_ver, sep="-") if p]
    return "-".join(parts) if parts else None


def app_option(app: dict[str, Any]) -> str:
    bits = [f"#{app['id']}", app["title"]]
    if app.get("version"):
        bits.append(f"v{app['version']}")
    if app.get("executable_name"):
        bits.append(f"({app['executable_name']})")
    return " · ".join(bits)


def tech_stage_short(stage: dict[str, Any]) -> str:
    name = str(stage.get("technology_name") or "")
    factor = fg_factor_label(stage.get("mode"), stage.get("multiplier"), stage.get("target_fps"))
    return f"{name} {factor}".strip()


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
    extra = parse_extra(cfg.get("extra_params"))
    extra_str = ", ".join(f"{k}={v}" for k, v in extra.items()) if extra else None
    if is_reconstruction_tech(cfg):
        sc = format_scaling_clause(cfg.get("scaling_mode"), cfg.get("render_scale_pct"))
        pv = format_preset_variant_clause(
            cfg.get("model_preset"), cfg.get("model_variant"), cfg.get("instruction")
        )
        ver = format_fg_version_tag(
            cfg.get("technology_name"), cfg.get("app_version"), cfg.get("model_version")
        )
        parts = [
            f"#{cfg['id']}",
            "[Recon]",
            cfg.get("technology_name"),
            ver,
            sc,
            pv,
            cfg.get("mode") if cfg.get("mode") == "OFF" else None,
            f"({extra_str})" if extra_str else None,
        ]
        return " · ".join(p for p in parts if p)

    factor = fg_factor_label(cfg.get("mode"), cfg.get("multiplier"), cfg.get("target_fps"))
    ver = format_fg_version_tag(
        cfg.get("technology_name"), cfg.get("app_version"), cfg.get("model_version")
    )
    if cfg.get("reduces_latency") and cfg.get("generates_frames"):
        role = "Warp/FG"
    elif cfg.get("generates_frames"):
        role = "FG"
    else:
        role = "Lat"
    preset_txt = format_model_preset(cfg.get("model_preset")) or cfg.get("quality_preset")
    parts = [
        f"#{cfg['id']}",
        f"[{role}]",
        cfg.get("technology_name"),
        factor or (cfg.get("mode") if cfg.get("mode") not in ("ON", None) else None),
        ver,
        preset_txt,
        f"({extra_str})" if extra_str else None,
    ]
    return " · ".join(p for p in parts if p)


def build_osltt_label(tc: dict[str, Any]) -> str:
    prefix = f"TC{int(tc['id']):03d}"
    app_part = _slug(tc.get("app_title") or tc.get("tested_app")) or "APP"
    stim_slug = _STIMULUS_SLUGS.get(str(tc.get("input_stimulus") or "CLICK").upper(), "")
    stim_suffix = f"_{stim_slug}" if stim_slug else ""

    fg_stages = fg_stages_or_fallback(tc)
    if not fg_stages:
        return f"{prefix}_{app_part}_BASELINE{stim_suffix}"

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


# --- Thin Compatibility Wrappers Over analysis.invariants ---


def get_common_project_props(
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
) -> tuple[set[str], list[str]]:
    inv = analyze_case_invariants(cases, ref_data)
    return inv["project_common_set"], inv["project_labels"]


def extract_group_shared_constants(
    cases: list[dict[str, Any]],
    ref_data: dict[str, list[dict[str, Any]]],
    *,
    group_by: str = "app-cap-tech",
) -> dict[str, Any]:
    return analyze_case_invariants(cases, ref_data, group_by=group_by)["group_header"]


def compute_group_tech_invariants(cases: list[dict[str, Any]]) -> dict[str, Any]:
    return analyze_case_invariants(cases)


def format_stage_pill(
    stage: dict[str, Any],
    invariants: dict[str, Any] | None = None,
) -> tuple[str, str, list[tuple[str, str]]]:
    """Format a single pipeline stage for pill rendering.

    Returns ``(pill_label, tooltip_text, varying_extra_tags)``.
    """
    base = tech_stage_short(stage)
    tech = str(stage.get("technology_name") or "").strip()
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

    pill_label = f"{base} · {' · '.join(inline_bits)}" if inline_bits else base

    inv_ex = inv.get("extra_params") or {}
    extra_tags: list[tuple[str, str]] = []
    if ex.get("capture_api") and "capture_api" not in inv_ex:
        api_val = ex["capture_api"]
        api_cls = {"DXGI": "ll-tag-dxgi", "WGC": "ll-tag-wgc"}.get(api_val, "ll-tag-neutral")
        extra_tags.append((api_val, f"ll-tag ll-tag-mono {api_cls}"))
    if ex.get("queue_target") is not None and "queue_target" not in inv_ex:
        try:
            qt = int(float(ex["queue_target"]))
            qt_cls = "ll-tag-qt0" if qt <= 0 else ("ll-tag-qt1" if qt == 1 else "ll-tag-qt2")
        except (TypeError, ValueError):
            qt_cls = "ll-tag-neutral"
        extra_tags.append((f"QT={ex['queue_target']}", f"ll-tag ll-tag-mono {qt_cls}"))
    if ex.get("flow_scale") is not None and "flow_scale" not in inv_ex:
        extra_tags.append((f"FS={ex['flow_scale']}%", "ll-tag ll-tag-mono ll-tag-neutral"))
    for k, v in ex.items():
        if k not in {"capture_api", "queue_target", "flow_scale"} and k not in inv_ex:
            v_short = v[:21] + "..." if len(v) > 24 else v
            extra_tags.append((f"{k}={v_short}", "ll-tag ll-tag-mono ll-tag-neutral"))

    return pill_label, tooltip, extra_tags


# --- Shared UI Widgets & Metadata Renderers ---


def copy_to_clipboard(text: str) -> None:
    ui.clipboard.write(text)
    ui.notify(f"Copied {text}", type="positive")


def confirm_dialog(
    message: str,
    on_confirm: Callable[[], Any],
    *,
    confirm_label: str = "Delete",
    confirm_cls: str = "ll-btn-danger",
) -> None:
    with ui.dialog() as dlg, ui.card().classes("ll-dialog p-5 gap-4 max-w-md"):
        ui.label(message).classes("text-sm ll-text")
        busy = {"flag": False}

        with ui.row().classes("w-full justify-end gap-2 pt-2 ll-divider-t"):
            cancel_btn = ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps").classes("ll-btn-ghost px-3")
            confirm_btn = ui.button(confirm_label, color=None).props("dense no-caps").classes(f"{confirm_cls} px-3")

        async def _confirm() -> None:
            if busy["flag"]:
                return
            busy["flag"] = True
            client = current_client()
            confirm_btn.props("loading")
            confirm_btn.disable()
            cancel_btn.disable()
            try:
                res = on_confirm()
                if inspect.isawaitable(res):
                    await res
                if not dlg.is_deleted:
                    dlg.close()
            except Exception as exc:
                busy["flag"] = False
                if not confirm_btn.is_deleted:
                    confirm_btn.props(remove="loading")
                    confirm_btn.enable()
                if not cancel_btn.is_deleted:
                    cancel_btn.enable()
                safe_notify(f"Action failed: {exc}", client=client, type="negative")

        confirm_btn.on_click(_confirm)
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


def render_pipeline_tech_tags(
    tc: dict[str, Any],
    *,
    invariants: dict[str, Any] | None = None,
    dark_mode: bool = True,
    show_scene_tag: bool = True,
) -> None:
    """Render compact, flat vendor-colored tags with group invariant collapsing and version shading."""
    ups_stages = upscaling_stages_for_case(tc)
    den_stages = denoiser_stages_for_case(tc)
    fg_stages = fg_stages_or_fallback(tc)
    lat_stages = lat_stages_for_case(tc)
    stim = str(tc.get("input_stimulus") or "CLICK").upper()
    stim_lbl = stimulus_label(stim, tc.get("input_action"))
    common_stim = (invariants or {}).get("common_stimulus")
    show_stim = (stim != "CLICK") and (common_stim is None or common_stim != stim_lbl)

    # Determine whether app_version, scene, upscaling, denoiser, and setting overrides should show on this case
    app_ver = str(tc.get("app_version_label") or tc.get("app_version") or "").strip()
    show_app_ver = bool(app_ver) and (
        invariants is None or bool(invariants.get("app_version_varies"))
    )

    scene_name = str(tc.get("scene_name") or "").strip()
    show_scene = (
        show_scene_tag
        and bool(scene_name)
        and (invariants is None or bool(invariants.get("scene_varies")))
    )

    show_ups = bool(ups_stages) and (
        invariants is None or bool(invariants.get("upscaling_varies"))
    )
    show_den = bool(den_stages) and (
        invariants is None or bool(invariants.get("denoiser_varies"))
    )

    # Varying tracked setting diffs (collapsed invariant keys omitted)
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

    with ui.row().classes("w-full min-w-0 gap-1 flex-wrap items-center"):
        if show_app_ver:
            ui.label(f"v{app_ver}").classes("ll-tag ll-tag-neutral ll-num")

        if show_scene:
            sc_tip = str(tc.get("scene_load_profile") or "").strip()
            sc_notes = str(tc.get("scene_route_notes") or "").strip()
            full_sc_tip = " · ".join(p for p in (scene_name, sc_tip) if p)
            if sc_notes:
                full_sc_tip = f"{full_sc_tip}\n{sc_notes}"
            sc_lbl = ui.label(scene_name).classes("ll-tag ll-badge-info")
            if sc_tip or sc_notes:
                sc_lbl.tooltip(full_sc_tip)

        if show_ups:
            for st in ups_stages:
                role = tech_role_for_stage(st)
                clrs = _stage_pill_colors_for_group(st, role, invariants, dark_mode=dark_mode)
                pill_txt = format_upscaling_stage_label(st, invariants=invariants)
                full_tip = format_upscaling_stage_label(st, invariants=None)
                lbl = ui.label(pill_txt).classes("ll-tag").style(pill_style_css(clrs))
                if full_tip:
                    lbl.tooltip(full_tip)

        if show_den:
            for st in den_stages:
                clrs = _stage_pill_colors_for_group(st, "denoiser", invariants, dark_mode=dark_mode)
                pill_txt = format_upscaling_stage_label(st, invariants=invariants)
                full_tip = format_upscaling_stage_label(st, invariants=None)
                lbl = ui.label(pill_txt).classes("ll-tag").style(pill_style_css(clrs))
                if full_tip:
                    lbl.tooltip(full_tip)

        if not fg_stages and not show_ups and not setting_diff_tokens:
            b_clrs = resolve_tech_pill_colors(None, "baseline", dark_mode=dark_mode)
            ui.label("Baseline").classes("ll-tag").style(pill_style_css(b_clrs))

        for st in fg_stages:
            role = tech_role_for_stage(st)
            clrs = _stage_pill_colors_for_group(st, role, invariants, dark_mode=dark_mode)
            pill_txt, tip_txt, extra_tags = format_stage_pill(st, invariants=invariants)
            lbl = ui.label(pill_txt).classes("ll-tag").style(pill_style_css(clrs))
            if tip_txt:
                lbl.tooltip(tip_txt)
            for tag_txt, tag_cls in extra_tags:
                ui.label(tag_txt).classes(tag_cls)

        if lat_stages:
            for st in lat_stages:
                clrs = _stage_pill_colors_for_group(st, "latency", invariants, dark_mode=dark_mode)
                pill_txt, tip_txt, extra_tags = format_stage_pill(st, invariants=invariants)
                lbl = ui.label(pill_txt).classes("ll-tag").style(pill_style_css(clrs))
                if tip_txt:
                    lbl.tooltip(tip_txt)
                for tag_txt, tag_cls in extra_tags:
                    ui.label(tag_txt).classes(tag_cls)
        elif tc.get("tested_latency_reduction_tech"):
            for part in str(tc["tested_latency_reduction_tech"]).split(" + "):
                tok = part.strip()
                if tok:
                    clrs = resolve_tech_pill_colors(tok, "latency", dark_mode=dark_mode)
                    ui.label(tok).classes("ll-tag").style(pill_style_css(clrs))

        for s_tok in setting_diff_tokens:
            ui.label(s_tok).classes("ll-tag ll-tag-stim")

        if show_stim:
            ui.label(stim_lbl).classes("ll-tag ll-tag-stim")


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
        client = current_client()
        try:
            raw_bytes, filename = await _read_upload_bytes(e)
            on_bytes(raw_bytes, filename)
        except Exception as exc:
            safe_notify(f"{error_prefix}: {exc}", client=client, type="negative")
        finally:
            if uploader_ref and not getattr(uploader_ref[0], "is_deleted", False):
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


__all__ = [
    "VENDOR_COLORS",
    "all_stages_for_case",
    "analyze_case_invariants",
    "app_option",
    "bar_color_for_case",
    "build_osltt_label",
    "collect_common_props",
    "compute_group_tech_invariants",
    "confirm_dialog",
    "contrast_vendor_color",
    "copy_to_clipboard",
    "create_hidden_uploader",
    "extract_group_shared_constants",
    "extract_stage_facet_tokens",
    "fg_factor_label",
    "fg_stages_for_case",
    "fg_stages_or_fallback",
    "fg_title",
    "fg_version_parts",
    "fmt",
    "fmt_p",
    "format_app_setting_entry",
    "format_cap",
    "format_fg_version_tag",
    "format_quality_preset",
    "format_setting_key",
    "format_stage_pill",
    "get_common_project_props",
    "has_reprojection_warp",
    "hex_to_rgb01",
    "is_warp_tech",
    "lat_stages_for_case",
    "latency_source_pill",
    "layer_rank",
    "parse_extra",
    "pill_style_css",
    "render_matching_sources_banner",
    "render_pipeline_tech_tags",
    "resolve_tech_pill_colors",
    "segmented_toggle",
    "short_run_label",
    "stage_version_key",
    "stimulus_label",
    "tech_config_option",
    "tech_role_for_stage",
    "tech_stage_short",
    "vendor_family_for_tech",
]
