from __future__ import annotations

from typing import Any, Callable

from nicegui import ui

from analysis.invariants import tech_role_for_stage
from analysis.settings import is_reconstruction_tech
import services
from ui.colors import pill_style_css, resolve_tech_pill_colors


_RECON_ORDER: dict[str, int] = {
    "DLSS-SR": 0,
    "DLSS-RR": 1,
    "AMD FSR": 2,
    "INTEL XESS": 3,
    "UNREAL TSR": 4,
    "NATIVE": 5,
}

_FG_ORDER: dict[str, int] = {
    "DLSS-FG": 0,
    "DLSS-MFG": 1,
    "FSR-FG": 2,
    "XEFG": 3,
}

_LAT_ORDER: dict[str, int] = {
    "REFLEX": 0,
    "REFLEX 2 FRAME WARP": 1,
    "ANTI-LAG2": 2,
    "XELL": 3,
}


def group_in_game_technologies(
    pipeline_technologies: list[dict[str, Any]],
) -> list[tuple[str, str | None, list[dict[str, Any]]]]:
    """Group IN_GAME pipeline technologies into 3 clean horizontal rows for compatibility selection."""
    in_game = [
        t
        for t in (pipeline_technologies or [])
        if str(t.get("integration_layer") or "").strip().upper() == "IN_GAME"
    ]

    recon: list[dict[str, Any]] = []
    fg: list[dict[str, Any]] = []
    lat: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []

    for t in in_game:
        cat = str(t.get("stage_category") or "").strip().lower()
        if is_reconstruction_tech(t) or cat == "reconstruction":
            recon.append(t)
        elif cat == "frame_gen" or (bool(t.get("generates_frames")) and not bool(t.get("reduces_latency"))):
            fg.append(t)
        elif cat == "latency" or bool(t.get("reduces_latency")):
            lat.append(t)
        else:
            other.append(t)

    recon.sort(key=lambda t: (_RECON_ORDER.get(str(t.get("name") or "").upper(), 99), str(t.get("name") or "").lower()))
    fg.sort(key=lambda t: (_FG_ORDER.get(str(t.get("name") or "").upper(), 99), str(t.get("name") or "").lower()))
    lat.sort(key=lambda t: (_LAT_ORDER.get(str(t.get("name") or "").upper(), 99), str(t.get("name") or "").lower()))
    other.sort(key=lambda t: str(t.get("name") or "").lower())

    rows: list[tuple[str, str | None, list[dict[str, Any]]]] = []
    if recon:
        rows.append(("Reconstruction / Upscaling", None, recon))
    if fg:
        rows.append(("Frame Generation (In-Game)", "External/driver tools like LSFG are always available", fg))
    if lat:
        rows.append(("Latency Reduction (In-Game)", None, lat))
    if other:
        rows.append(("Other (In-Game)", None, other))
    return rows


def render_app_tech_compat_picker(
    application_id: int,
    pipeline_technologies: list[dict[str, Any]],
    *,
    initial_compat: dict[str, Any] | None = None,
    dark_mode: bool = True,
    title: str = "Supported In-Game Technologies",
    on_changed: Callable[[dict[str, Any]], None] | None = None,
) -> Callable[[], None]:
    """Render the reusable tri-state In-Game Technology Compatibility chip picker.

    Persists changes immediately via `services.set_app_tech_compatibility` and calls `on_changed(compat)`.
    """
    compat_state: dict[str, Any] = dict(
        initial_compat if initial_compat is not None else services.get_app_tech_compatibility(int(application_id))
    )
    compat_state["supported_tech_ids"] = {int(x) for x in (compat_state.get("supported_tech_ids") or ())}
    compat_state["configured"] = bool(compat_state.get("configured", False))

    groups = group_in_game_technologies(pipeline_technologies)

    def _commit(new_ids: set[int], configured: bool) -> None:
        try:
            saved = services.set_app_tech_compatibility(int(application_id), new_ids, configured=configured)
            compat_state["configured"] = bool(saved["configured"])
            compat_state["supported_tech_ids"] = set(saved["supported_tech_ids"])
            picker_body.refresh()
            if on_changed is not None:
                on_changed(dict(compat_state))
        except Exception as exc:
            ui.notify(f"Failed saving compatibility: {exc}", type="negative")

    def _toggle_tech(tid: int) -> None:
        cur = set(compat_state["supported_tech_ids"])
        if tid in cur:
            cur.discard(tid)
        else:
            cur.add(tid)
        _commit(cur, configured=True)

    @ui.refreshable
    def picker_body() -> None:
        is_conf = bool(compat_state["configured"])
        sel_ids: set[int] = compat_state["supported_tech_ids"]

        with ui.column().classes("w-full ll-panel p-3 gap-2 shrink-0"):
            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                with ui.row().classes("items-center gap-2 flex-wrap"):
                    ui.label(title).classes("ll-section-label")
                    if not is_conf:
                        ui.label("Showing All (Unconfigured)").classes("ll-badge ll-badge-neutral")
                    elif not sel_ids:
                        ui.label("No In-Game Techs").classes("ll-badge ll-badge-warn")
                    else:
                        ui.label(f"{len(sel_ids)} Supported").classes("ll-badge ll-badge-ok ll-num")

                with ui.row().classes("items-center gap-1.5 shrink-0 flex-nowrap"):
                    ui.button(
                        "No In-Game Techs",
                        color=None,
                        on_click=lambda: _commit(set(), configured=True),
                    ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.6875rem] px-1.5").tooltip(
                        "Mark this application as having no built-in DLSS/FSR/Reflex (external tools like LSFG remain available)"
                    )
                    ui.button(
                        "Reset (Show All)",
                        color=None,
                        on_click=lambda: _commit(set(), configured=False),
                    ).props("flat dense no-caps").classes("ll-btn-ghost text-[0.6875rem] px-1.5").tooltip(
                        "Clear compatibility filter and show all in-game technologies"
                    )

            if not groups:
                ui.label("No IN_GAME pipeline technologies defined.").classes("text-xs ll-text-subtle")
                return

            with ui.column().classes("w-full gap-2"):
                for grp_label, grp_hint, tech_rows in groups:
                    with ui.column().classes("w-full gap-1"):
                        with ui.row().classes("w-full items-baseline gap-2 flex-wrap"):
                            ui.label(grp_label).classes("text-[0.6875rem] font-semibold ll-text-muted")
                            if grp_hint:
                                ui.label(grp_hint).classes("text-[0.65rem] ll-text-subtle")
                        with ui.row().classes("w-full items-center gap-1.5 flex-wrap"):
                            for tech in tech_rows:
                                tid = int(tech["id"])
                                is_on = is_conf and (tid in sel_ids)
                                role = tech_role_for_stage(tech)
                                btn = ui.button(
                                    str(tech["name"]),
                                    color=None,
                                    on_click=lambda x=tid: _toggle_tech(x),
                                ).props("flat dense no-caps").classes(
                                    "ll-tag cursor-pointer px-2 py-0.5 text-xs"
                                    if is_on
                                    else "ll-chip-off cursor-pointer text-xs"
                                )
                                if is_on:
                                    clrs = resolve_tech_pill_colors(
                                        tech.get("name"),
                                        role,
                                        vendor=tech.get("vendor"),
                                        dark_mode=dark_mode,
                                    )
                                    btn.style(
                                        pill_style_css(clrs)
                                        + " border: 1px solid "
                                        + clrs["border"]
                                        + "; border-radius: 2px; font-weight: 600;"
                                    )

    picker_body()
    return picker_body.refresh
