from __future__ import annotations

from collections.abc import Sequence
import math
from typing import NamedTuple


class ParetoResult(NamedTuple):
    """Result of 2D Pareto frontier analysis (minimize Y latency; maximize or minimize X)."""

    frontier_ids: list[int]
    dominated_by: dict[int, int]


def compute_pareto_frontier(
    points: Sequence[tuple[int, float, float]],
    maximize_x: bool = True,
) -> ParetoResult:
    """Compute the 2D Pareto frontier for ``(case_id, x_val, y_val)`` points.

    ``y_val`` is E2E Latency Geomean (lower is always better).
    - When ``maximize_x=True`` (e.g., Effective FPS): a point ``p`` is Pareto-optimal
      if no other point ``q`` has ``qx >= px`` and ``qy <= py`` with at least one strict
      inequality.
    - When ``maximize_x=False`` (e.g., GPU Power W): a point ``p`` is Pareto-optimal
      if no other point ``q`` has ``qx <= px`` and ``qy <= py`` with at least one strict
      inequality.

    Returns ``ParetoResult(frontier_ids, dominated_by)`` where:
    - ``frontier_ids`` are the Pareto-optimal ``case_id``s sorted ascending by ``x_val``
      (tie-broken by ``y_val``, then ``case_id``).
    - ``dominated_by`` maps each dominated ``case_id`` to the ``case_id`` of the closest
      dominating frontier point (in normalized Euclidean ``(x, y)`` space).
    """
    valid: list[tuple[int, float, float]] = [
        (int(cid), float(x), float(y))
        for cid, x, y in points
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    if not valid:
        return ParetoResult(frontier_ids=[], dominated_by={})

    def _dominates(q: tuple[int, float, float], p: tuple[int, float, float]) -> bool:
        _, qx, qy = q
        _, px, py = p
        if qy > py:
            return False
        if maximize_x:
            return qx >= px and (qx > px or qy < py)
        return qx <= px and (qx < px or qy < py)

    frontier_pts: list[tuple[int, float, float]] = []
    dominated_pts: list[tuple[int, float, float]] = []

    for p in valid:
        if any(_dominates(q, p) for q in valid if q[0] != p[0]):
            dominated_pts.append(p)
        else:
            frontier_pts.append(p)

    # Sort frontier ascending by x_val (then y_val, then case_id for determinism)
    frontier_pts.sort(key=lambda pt: (pt[1], pt[2], pt[0]))
    frontier_ids = [pt[0] for pt in frontier_pts]

    if not dominated_pts:
        return ParetoResult(frontier_ids=frontier_ids, dominated_by={})

    xs = [pt[1] for pt in valid]
    ys = [pt[2] for pt in valid]
    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)
    x_scale = x_span if x_span > 0 else 1.0
    y_scale = y_span if y_span > 0 else 1.0

    dominated_by: dict[int, int] = {}
    for p in dominated_pts:
        pid, px, py = p
        # Prefer Pareto-optimal dominators (guaranteed non-empty on finite sets by transitivity)
        dominators = [q for q in frontier_pts if _dominates(q, p)]
        if not dominators:
            dominators = [q for q in valid if q[0] != pid and _dominates(q, p)]

        closest = min(
            dominators,
            key=lambda q: (
                ((q[1] - px) / x_scale) ** 2 + ((q[2] - py) / y_scale) ** 2,
                q[0],
            ),
        )
        dominated_by[pid] = closest[0]

    return ParetoResult(frontier_ids=frontier_ids, dominated_by=dominated_by)
