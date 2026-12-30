"""Reusable NiceGUI custom Vue 3 component for intrinsic-width adaptive split/tab layouts.

Measures the true rendered widths of both ``primary`` and ``secondary`` slots
entirely client-side (zero WebSocket resize chatter) with proportional breathing
slack and hysteresis deadband. Flows out into a side-by-side grid when both panes
fit comfortably and flows back into a tabbed switcher when space is constrained.
"""
from __future__ import annotations

from typing import Any

from nicegui.element import Element


def compute_adaptive_split_decision(
    container_w: float,
    raw_primary_w: float,
    raw_secondary_w: float,
    *,
    is_currently_split: bool = False,
    split_enabled: bool = True,
    gap_px: int = 33,
    breathing_px: int = 96,
    breathing_ratio: float = 0.08,
    hysteresis_px: int = 24,
    min_primary_px: int = 420,
    min_secondary_px: int = 300,
    max_secondary_px: int = 680,
) -> dict[str, Any]:
    """Pure mathematical twin of ``adaptive_split.js``'s threshold + hysteresis logic.

    Returns a dict with ``is_split``, ``primary_w``, ``secondary_w``, ``breathing_px``,
    ``threshold_px``, ``enter_px``, and ``exit_px`` so unit tests can exhaustively
    verify split behavior across table/matrix sizes and hysteresis transitions.
    """
    primary_w = max(float(min_primary_px), float(raw_primary_w or 0.0))
    secondary_w = min(
        float(max_secondary_px),
        max(float(min_secondary_px), float(raw_secondary_w or 0.0)),
    )
    content_sum = primary_w + secondary_w
    breathing = max(float(breathing_px), float(round(content_sum * float(breathing_ratio))))
    threshold = content_sum + float(gap_px) + breathing
    enter_px = threshold + float(hysteresis_px)
    exit_px = threshold - float(hysteresis_px)

    cw = float(container_w or 0.0)
    if not split_enabled or cw <= 0.0:
        next_split = False
    elif not is_currently_split:
        next_split = cw >= enter_px
    else:
        next_split = cw >= exit_px

    return {
        "is_split": next_split,
        "primary_w": primary_w,
        "secondary_w": secondary_w,
        "breathing_px": breathing,
        "threshold_px": threshold,
        "enter_px": enter_px,
        "exit_px": exit_px,
    }


class AdaptiveSplit(Element, component="adaptive_split.js"):
    """Single-mount adaptive split/tab container backed by a Vue 3 ``ResizeObserver``.

    Named slots:
      - ``header_left``: panel title & inline left controls
      - ``header_tabs``: tab switcher buttons (auto-hidden by Vue when ``isSplit`` is true)
      - ``header_right``: right-side status pills & hints
      - ``summary``: optional full-width strip rendered above the split body
      - ``primary``: primary pane (always visible in split mode; active when ``active_tab="primary"``)
      - ``secondary``: secondary pane (flows out beside primary in split mode; active when ``active_tab="secondary"``)
    """

    def __init__(
        self,
        *,
        split_enabled: bool = True,
        active_tab: str = "primary",
        gap_px: int = 33,
        breathing_px: int = 96,
        breathing_ratio: float = 0.08,
        hysteresis_px: int = 24,
        min_primary_px: int = 420,
        min_secondary_px: int = 300,
        max_secondary_px: int = 680,
    ) -> None:
        super().__init__()
        norm_tab = "secondary" if (split_enabled and str(active_tab).strip().lower() == "secondary") else "primary"
        self._props["splitEnabled"] = bool(split_enabled)
        self._props["activeTab"] = norm_tab
        self._props["gapPx"] = int(gap_px)
        self._props["breathingPx"] = int(breathing_px)
        self._props["breathingRatio"] = float(breathing_ratio)
        self._props["hysteresisPx"] = int(hysteresis_px)
        self._props["minPrimaryPx"] = int(min_primary_px)
        self._props["minSecondaryPx"] = int(min_secondary_px)
        self._props["maxSecondaryPx"] = int(max_secondary_px)

    def set_active_tab(self, tab: str) -> None:
        """Switch active tab in tabbed mode (and remember it in split mode) without destroying children."""
        norm = "secondary" if (bool(self._props.get("splitEnabled", True)) and str(tab).strip().lower() == "secondary") else "primary"
        if self._props.get("activeTab") != norm:
            self._props["activeTab"] = norm
            self.update()

    def set_split_enabled(self, enabled: bool) -> None:
        """Enable or disable side-by-side splitting (forces ``activeTab="primary"`` when disabled)."""
        flag = bool(enabled)
        changed = False
        if self._props.get("splitEnabled") != flag:
            self._props["splitEnabled"] = flag
            changed = True
        if not flag and self._props.get("activeTab") != "primary":
            self._props["activeTab"] = "primary"
            changed = True
        if changed:
            self.update()

    def pulse_secondary(self) -> None:
        """Trigger a brief subtle highlight pulse on the secondary pane (useful in split mode)."""
        self.run_method("pulseSecondary")

    def remeasure(self) -> None:
        """Trigger an immediate client-side intrinsic width re-measurement."""
        self.run_method("remeasure")
