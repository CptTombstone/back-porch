"""Single source of truth for all analyzable benchmark metrics across Back Porch.

Defines ``MetricSpec`` metadata (domain, source, unit, optimization polarity,
statistical estimator, decimal precision, default CI precision targets, and axis
labels), the canonical ``METRIC_REGISTRY``, formatting/delta-polarity helpers,
and mathematically rigorous framerate / energy estimators.

HW vs. SW Separation Invariant:
  - OSLTT hardware end-to-end metrics live strictly in ``source="osltt"``,
    ``domain="latency_hw"``.
  - PresentMon software metrics live strictly in ``source="presentmon"`` across
    ``latency_sw``, ``frametime``, ``framerate``, ``pacing``, and ``efficiency``.
  - Callers must never silently mix metrics across distinct sources/domains.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np


MetricDomain = Literal[
    "latency_hw",
    "latency_sw",
    "frametime",
    "framerate",
    "efficiency",
    "pacing",
]
MetricSource = Literal["osltt", "presentmon"]
MetricEstimator = Literal[
    "geomean",
    "harmonic_fps",
    "p99_fps",
    "p999_fps",
    "mean",
    "median",
]
DeltaPolarity = Literal["improved", "regressed", "neutral"]


# Default per-domain 95% CI half-width targets (native units)
DEFAULT_CI_TARGET_LATENCY_MS: float = 2.0
DEFAULT_CI_TARGET_FRAMETIME_MS: float = 0.5
DEFAULT_CI_TARGET_FPS: float = 3.0
DEFAULT_CI_TARGET_EFFICIENCY_MJ: float = 50.0
DEFAULT_CI_TARGET_POWER_W: float = 10.0

# Practical measurement noise floors (native units) so relative % targets stay physically achievable
FLOOR_CI_LATENCY_MS: float = 1.0
FLOOR_CI_FRAMETIME_MS: float = 0.2
FLOOR_CI_FPS: float = 1.0
FLOOR_CI_POWER_W: float = 5.0
FLOOR_CI_EFFICIENCY_MJ: float = 20.0

# Standard project-level Primary Benchmark Domains
ProjectDomain = Literal["framerate", "frametime", "latency", "efficiency"]
DEFAULT_PROJECT_DOMAIN: ProjectDomain = "latency"

PROJECT_DOMAINS: dict[ProjectDomain, dict[str, Any]] = {
    "framerate": {
        "key": "framerate",
        "label": "Framerate",
        "short_label": "FPS",
        "icon": "speed",
        "sample_target_label": "Min Valid Frames / Run",
        "default_sample_target": 100,
        "recommended_capture_source": "PRESENTMON_BRIDGE",
        "requires_latency_inputs": False,
        "hint": "Defaults Workbench to Avg FPS / 1% Lows, suggests PresentMon Bridge, and hides latency-only input fields.",
    },
    "frametime": {
        "key": "frametime",
        "label": "Frametime",
        "short_label": "Frametime",
        "icon": "timeline",
        "sample_target_label": "Min Valid Frames / Run",
        "default_sample_target": 100,
        "recommended_capture_source": "PRESENTMON_BRIDGE",
        "requires_latency_inputs": False,
        "hint": "Defaults Workbench to Frametime pacing (ms), suggests PresentMon Bridge, and hides latency-only input fields.",
    },
    "latency": {
        "key": "latency",
        "label": "Latency",
        "short_label": "Latency",
        "icon": "timer",
        "sample_target_label": "Min Valid Shots / Run",
        "default_sample_target": 30,
        "recommended_capture_source": "OSLTT_COMPANION",
        "requires_latency_inputs": True,
        "hint": "Defaults Workbench to Hardware/Software Latency (ms), suggests OSLTT + Companion, and exposes Input Stimulus / Peripheral fields.",
    },
    "efficiency": {
        "key": "efficiency",
        "label": "Efficiency",
        "short_label": "Efficiency",
        "icon": "bolt",
        "sample_target_label": "Min Valid Frames / Run",
        "default_sample_target": 100,
        "recommended_capture_source": "PRESENTMON_BRIDGE",
        "requires_latency_inputs": False,
        "hint": "Defaults Workbench to Energy per Frame (mJ/frame) & GPU Power (W), suggests PresentMon Bridge, and hides latency-only input fields.",
    },
}

PROJECT_DOMAIN_ORDER: tuple[ProjectDomain, ...] = (
    "framerate",
    "frametime",
    "latency",
    "efficiency",
)


def normalize_project_domain(raw: Any) -> ProjectDomain:
    """Normalize any project primary_domain string safely to one of the 4 canonical domains."""
    val = str(raw or "").strip().lower()
    if val in PROJECT_DOMAINS:
        return val  # type: ignore[return-value]
    return DEFAULT_PROJECT_DOMAIN


def project_domain_meta(raw: Any) -> dict[str, Any]:
    """Return metadata dict for a project's primary_domain."""
    return PROJECT_DOMAINS[normalize_project_domain(raw)]


def default_capture_source_for_domain(raw: Any) -> str:
    """Map a project's primary_domain to its recommended default Live Capture source."""
    return str(project_domain_meta(raw)["recommended_capture_source"])


# Standard project-level relative CI precision tiers
CITargetMode = Literal["relative", "absolute"]
DEFAULT_CI_TARGET_MODE: CITargetMode = "relative"
DEFAULT_CI_TARGET_PCT: float = 2.5

PRECISION_TIERS: dict[str, dict[str, Any]] = {
    "screening": {
        "key": "screening",
        "label": "Screening (±5.0%)",
        "short_label": "Screening",
        "pct": 5.0,
        "resolvable_delta_pct": round(math.sqrt(2.0) * 5.0, 1),
    },
    "standard": {
        "key": "standard",
        "label": "Standard (±2.5%)",
        "short_label": "Standard",
        "pct": 2.5,
        "resolvable_delta_pct": round(math.sqrt(2.0) * 2.5, 1),
    },
    "strict": {
        "key": "strict",
        "label": "Strict (±1.0%)",
        "short_label": "Strict",
        "pct": 1.0,
        "resolvable_delta_pct": round(math.sqrt(2.0) * 1.0, 1),
    },
}


@dataclass(frozen=True)
class ResolvedCITarget:
    """Resolved 95% CI half-width precision target in the active metric's native unit."""

    effective_target: float
    mode: CITargetMode
    target_pct: float | None
    floor_applied: bool
    unit: str
    target_resolvable_delta_pct: float | None
    target_resolvable_delta: float
    tier_key: str


@dataclass(frozen=True)
class MetricSpec:
    """Immutable specification for one analyzable metric."""

    id: str
    domain: MetricDomain
    source: MetricSource
    label: str
    short_label: str
    unit: str
    higher_is_better: bool
    estimator: MetricEstimator
    decimals: int
    default_ci_target: float
    min_practical_ci_floor: float
    direction_hint: str = ""

    def __post_init__(self) -> None:
        if not self.direction_hint:
            hint = "higher is better" if self.higher_is_better else "lower is better"
            object.__setattr__(self, "direction_hint", hint)

    @property
    def direction(self) -> Literal["higher", "lower"]:
        return "higher" if self.higher_is_better else "lower"

    @property
    def is_latency(self) -> bool:
        return self.domain in ("latency_hw", "latency_sw")

    @property
    def is_fps(self) -> bool:
        return self.domain == "framerate"

    @property
    def fmt_str(self) -> str:
        return f"{{:.{self.decimals}f}}"

    def axis_title(self, *, multiline: bool = False, include_direction: bool = True) -> str:
        """Build a consistent axis title like ``'Avg FPS (Present) (FPS) — higher is better'``."""
        lbl = self.label
        if self.unit and f"({self.unit})" not in lbl and self.unit not in lbl.split():
            base = f"{lbl} ({self.unit})"
        else:
            base = lbl
        if not include_direction:
            return base
        sep = "\n" if multiline else " — "
        return f"{base}{sep}{self.direction_hint}"


METRIC_REGISTRY: dict[str, MetricSpec] = {
    # --- HW Latency (OSLTT) ---
    "osltt_stock_ms": MetricSpec(
        id="osltt_stock_ms",
        domain="latency_hw",
        source="osltt",
        label="Hardware E2E · Stock",
        short_label="Stock",
        unit="ms",
        higher_is_better=False,
        estimator="geomean",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_LATENCY_MS,
        min_practical_ci_floor=FLOOR_CI_LATENCY_MS,
    ),
    "osltt_centroid_ms": MetricSpec(
        id="osltt_centroid_ms",
        domain="latency_hw",
        source="osltt",
        label="Hardware E2E · Centroid",
        short_label="Centroid",
        unit="ms",
        higher_is_better=False,
        estimator="geomean",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_LATENCY_MS,
        min_practical_ci_floor=FLOOR_CI_LATENCY_MS,
    ),
    "osltt_t50_ms": MetricSpec(
        id="osltt_t50_ms",
        domain="latency_hw",
        source="osltt",
        label="Hardware E2E · 50% Rise (t50)",
        short_label="t50",
        unit="ms",
        higher_is_better=False,
        estimator="geomean",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_LATENCY_MS,
        min_practical_ci_floor=FLOOR_CI_LATENCY_MS,
    ),
    "osltt_t90_ms": MetricSpec(
        id="osltt_t90_ms",
        domain="latency_hw",
        source="osltt",
        label="Hardware E2E · 90% Complete (t90)",
        short_label="t90",
        unit="ms",
        higher_is_better=False,
        estimator="geomean",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_LATENCY_MS,
        min_practical_ci_floor=FLOOR_CI_LATENCY_MS,
    ),
    # --- SW Latency (PresentMon) ---
    "pm_pc_latency_ms": MetricSpec(
        id="pm_pc_latency_ms",
        domain="latency_sw",
        source="presentmon",
        label="PC Latency (SW)",
        short_label="PC Lat",
        unit="ms",
        higher_is_better=False,
        estimator="geomean",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_LATENCY_MS,
        min_practical_ci_floor=FLOOR_CI_LATENCY_MS,
    ),
    "pm_until_displayed_ms": MetricSpec(
        id="pm_until_displayed_ms",
        domain="latency_sw",
        source="presentmon",
        label="Until Displayed",
        short_label="Until Disp",
        unit="ms",
        higher_is_better=False,
        estimator="mean",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_LATENCY_MS,
        min_practical_ci_floor=FLOOR_CI_LATENCY_MS,
    ),
    "pm_gpu_busy_ms": MetricSpec(
        id="pm_gpu_busy_ms",
        domain="latency_sw",
        source="presentmon",
        label="GPU Busy",
        short_label="GPU Busy",
        unit="ms",
        higher_is_better=False,
        estimator="mean",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_LATENCY_MS,
        min_practical_ci_floor=FLOOR_CI_LATENCY_MS,
    ),
    # --- Frametime (PresentMon) ---
    "pm_frametime_present_ms": MetricSpec(
        id="pm_frametime_present_ms",
        domain="frametime",
        source="presentmon",
        label="Frametime (Present)",
        short_label="FT Present",
        unit="ms",
        higher_is_better=False,
        estimator="mean",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_FRAMETIME_MS,
        min_practical_ci_floor=FLOOR_CI_FRAMETIME_MS,
    ),
    "pm_frametime_display_ms": MetricSpec(
        id="pm_frametime_display_ms",
        domain="frametime",
        source="presentmon",
        label="Frametime (Display)",
        short_label="FT Display",
        unit="ms",
        higher_is_better=False,
        estimator="mean",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_FRAMETIME_MS,
        min_practical_ci_floor=FLOOR_CI_FRAMETIME_MS,
    ),
    # --- Framerate (PresentMon) ---
    "pm_fps_present": MetricSpec(
        id="pm_fps_present",
        domain="framerate",
        source="presentmon",
        label="Avg FPS (Present)",
        short_label="AVG FPS",
        unit="FPS",
        higher_is_better=True,
        estimator="harmonic_fps",
        decimals=1,
        default_ci_target=DEFAULT_CI_TARGET_FPS,
        min_practical_ci_floor=FLOOR_CI_FPS,
    ),
    "pm_fps_display": MetricSpec(
        id="pm_fps_display",
        domain="framerate",
        source="presentmon",
        label="Avg FPS (Display)",
        short_label="AVG FPS",
        unit="FPS",
        higher_is_better=True,
        estimator="harmonic_fps",
        decimals=1,
        default_ci_target=DEFAULT_CI_TARGET_FPS,
        min_practical_ci_floor=FLOOR_CI_FPS,
    ),
    "pm_fps_1pct_low_present": MetricSpec(
        id="pm_fps_1pct_low_present",
        domain="framerate",
        source="presentmon",
        label="1% Low FPS (Present)",
        short_label="1% Low",
        unit="FPS",
        higher_is_better=True,
        estimator="p99_fps",
        decimals=1,
        default_ci_target=DEFAULT_CI_TARGET_FPS,
        min_practical_ci_floor=FLOOR_CI_FPS,
    ),
    "pm_fps_01pct_low_present": MetricSpec(
        id="pm_fps_01pct_low_present",
        domain="framerate",
        source="presentmon",
        label="0.1% Low FPS (Present)",
        short_label="0.1% Low",
        unit="FPS",
        higher_is_better=True,
        estimator="p999_fps",
        decimals=1,
        default_ci_target=DEFAULT_CI_TARGET_FPS,
        min_practical_ci_floor=FLOOR_CI_FPS,
    ),
    "pm_fps_1pct_low_display": MetricSpec(
        id="pm_fps_1pct_low_display",
        domain="framerate",
        source="presentmon",
        label="1% Low FPS (Display)",
        short_label="1% Low",
        unit="FPS",
        higher_is_better=True,
        estimator="p99_fps",
        decimals=1,
        default_ci_target=DEFAULT_CI_TARGET_FPS,
        min_practical_ci_floor=FLOOR_CI_FPS,
    ),
    "pm_fps_01pct_low_display": MetricSpec(
        id="pm_fps_01pct_low_display",
        domain="framerate",
        source="presentmon",
        label="0.1% Low FPS (Display)",
        short_label="0.1% Low",
        unit="FPS",
        higher_is_better=True,
        estimator="p999_fps",
        decimals=1,
        default_ci_target=DEFAULT_CI_TARGET_FPS,
        min_practical_ci_floor=FLOOR_CI_FPS,
    ),
    # --- Pacing (PresentMon) ---
    "pm_anim_error_ms": MetricSpec(
        id="pm_anim_error_ms",
        domain="pacing",
        source="presentmon",
        label="Animation Error",
        short_label="Anim Err",
        unit="ms",
        higher_is_better=False,
        estimator="mean",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_FRAMETIME_MS,
        min_practical_ci_floor=FLOOR_CI_FRAMETIME_MS,
    ),
    # --- Efficiency (PresentMon) ---
    "pm_gpu_power_w": MetricSpec(
        id="pm_gpu_power_w",
        domain="efficiency",
        source="presentmon",
        label="GPU Power",
        short_label="GPU W",
        unit="W",
        higher_is_better=False,
        estimator="mean",
        decimals=0,
        default_ci_target=DEFAULT_CI_TARGET_POWER_W,
        min_practical_ci_floor=FLOOR_CI_POWER_W,
    ),
    "pm_energy_per_frame_mj": MetricSpec(
        id="pm_energy_per_frame_mj",
        domain="efficiency",
        source="presentmon",
        label="Energy per Frame",
        short_label="mJ/frame",
        unit="mJ/frame",
        higher_is_better=False,
        estimator="mean",
        decimals=0,
        default_ci_target=DEFAULT_CI_TARGET_EFFICIENCY_MJ,
        min_practical_ci_floor=FLOOR_CI_EFFICIENCY_MJ,
    ),
    "pm_fps_per_watt": MetricSpec(
        id="pm_fps_per_watt",
        domain="efficiency",
        source="presentmon",
        label="FPS per Watt",
        short_label="FPS/W",
        unit="FPS/W",
        higher_is_better=True,
        estimator="mean",
        decimals=2,
        default_ci_target=0.05,
        min_practical_ci_floor=0.01,
    ),
    # --- Effective Display Frametime (PresentMon) ---
    "pm_effective_display_ft_ms": MetricSpec(
        id="pm_effective_display_ft_ms",
        domain="frametime",
        source="presentmon",
        label="Effective Display FT",
        short_label="FT_eff",
        unit="ms",
        higher_is_better=False,
        estimator="median",
        decimals=2,
        default_ci_target=DEFAULT_CI_TARGET_FRAMETIME_MS,
        min_practical_ci_floor=FLOOR_CI_FRAMETIME_MS,
    ),
}


def get_metric_spec(metric_id: str) -> MetricSpec:
    """Return the registered ``MetricSpec`` for ``metric_id`` (raises ``KeyError`` if unknown)."""
    try:
        return METRIC_REGISTRY[metric_id]
    except KeyError as exc:
        raise KeyError(f"Unknown metric_id: {metric_id!r}") from exc


def list_metrics(
    domain: MetricDomain | str | None = None,
    source: MetricSource | str | None = None,
) -> list[MetricSpec]:
    """Return registered ``MetricSpec`` entries filtered optionally by ``domain`` and/or ``source``."""
    out: list[MetricSpec] = []
    for spec in METRIC_REGISTRY.values():
        if domain is not None and spec.domain != domain:
            continue
        if source is not None and spec.source != source:
            continue
        out.append(spec)
    return out


def format_metric_value(
    metric_id: str,
    value: float | None,
    include_unit: bool = True,
) -> str:
    """Format a metric scalar using its registered precision and optional unit."""
    if value is None:
        return "—"
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(fv):
        return "—"
    spec = get_metric_spec(metric_id)
    num_txt = f"{fv:.{spec.decimals}f}"
    if not include_unit or not spec.unit:
        return num_txt
    return f"{num_txt} {spec.unit}"


def classify_delta(
    metric_id: str,
    delta: float,
    tolerance: float = 0.0,
) -> DeltaPolarity:
    """Classify a change ``delta = candidate - baseline`` respecting ``higher_is_better``."""
    spec = get_metric_spec(metric_id)
    try:
        dv = float(delta)
    except (TypeError, ValueError):
        return "neutral"
    if not math.isfinite(dv):
        return "neutral"
    tol = max(0.0, float(tolerance))
    if abs(dv) <= tol:
        return "neutral"
    if spec.higher_is_better:
        return "improved" if dv > tol else "regressed"
    return "improved" if dv < -tol else "regressed"


def format_metric_delta(
    metric_id: str,
    delta: float,
    baseline: float | None = None,
    include_pct: bool = False,
) -> str:
    """Format a signed metric delta (e.g. ``'+6.4 FPS'``, ``'-1.25 ms (-4.2%)'``)."""
    spec = get_metric_spec(metric_id)
    try:
        dv = float(delta)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(dv):
        return "—"
    # Avoid rendering "-0.0" or "-0.00" when rounding tiny negative zeros
    if abs(dv) < (0.5 * (10.0 ** (-spec.decimals))):
        dv = 0.0
    base_txt = f"{dv:+.{spec.decimals}f}"
    if spec.unit:
        base_txt = f"{base_txt} {spec.unit}"
    if include_pct and baseline is not None:
        try:
            bv = float(baseline)
        except (TypeError, ValueError):
            bv = math.nan
        if math.isfinite(bv) and abs(bv) > 1e-12:
            pct = (dv / abs(bv)) * 100.0
            base_txt = f"{base_txt} ({pct:+.1f}%)"
    return base_txt


def compute_metric_from_frametimes(
    frametimes_ms: np.ndarray | Sequence[float],
    metric_id: str,
) -> float:
    """Compute a framerate or frametime metric directly from positive per-frame ms durations.

    Mathematical invariants:
      - ``harmonic_fps`` (``pm_fps_present``, ``pm_fps_display``): ``1000.0 / mean(ft_ms)``
        (harmonic mean = total frames / total duration; NEVER arithmetic mean of ``1000 / ft_ms``).
      - ``p99_fps`` (``1% Low FPS``): ``1000.0 / percentile(ft_ms, 99.0)``.
      - ``p999_fps`` (``0.1% Low FPS``): ``1000.0 / percentile(ft_ms, 99.9)``.
      - Frametime metrics: arithmetic ``mean(ft_ms)`` (or ``median`` / ``geomean`` per estimator).
    """
    spec = get_metric_spec(metric_id)
    arr = np.asarray(frametimes_ms, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    if arr.size == 0:
        return math.nan

    if spec.estimator == "harmonic_fps":
        mean_ft = float(np.mean(arr))
        return (1000.0 / mean_ft) if mean_ft > 0.0 else math.nan
    if spec.estimator == "p99_fps":
        p99_ft = float(np.percentile(arr, 99.0))
        return (1000.0 / p99_ft) if p99_ft > 0.0 else math.nan
    if spec.estimator == "p999_fps":
        p999_ft = float(np.percentile(arr, 99.9))
        return (1000.0 / p999_ft) if p999_ft > 0.0 else math.nan
    if spec.estimator == "median":
        return float(np.median(arr))
    if spec.estimator == "geomean":
        return float(math.exp(float(np.mean(np.log(arr)))))
    return float(np.mean(arr))


def compute_energy_per_frame_mj(
    avg_gpu_power_w: float | None,
    avg_frametime_ms: float | None,
) -> float | None:
    """Compute Energy per Frame in mJ/frame via ``avg_gpu_power_w * avg_frametime_ms`` (1 W × 1 ms = 1 mJ)."""
    if avg_gpu_power_w is None or avg_frametime_ms is None:
        return None
    try:
        pw = float(avg_gpu_power_w)
        ft = float(avg_frametime_ms)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(pw) and math.isfinite(ft)) or pw < 0.0 or ft <= 0.0:
        return None
    return pw * ft


def delta_method_fps_se(avg_fps: float, se_ft_ms: float) -> float:
    """Propagate within-run frametime SE (ms) into FPS units via delta method: ``(avg_fps^2 / 1000) * se_ft_ms``."""
    if not (math.isfinite(avg_fps) and math.isfinite(se_ft_ms)) or avg_fps <= 0.0 or se_ft_ms < 0.0:
        return 0.0
    return ((avg_fps ** 2) / 1000.0) * se_ft_ms


def normalize_ci_target_mode(mode: Any) -> CITargetMode:
    """Normalize a project CI precision mode into ``'relative'`` or ``'absolute'``."""
    raw = str(mode or "").strip().lower()
    return "absolute" if raw == "absolute" else "relative"


def precision_tier_for_config(mode: str, target_pct: float | None = None) -> str:
    """Return UI preset key ('screening' | 'standard' | 'strict' | 'custom_pct' | 'absolute')."""
    if normalize_ci_target_mode(mode) == "absolute":
        return "absolute"
    try:
        pct = float(target_pct if target_pct is not None else DEFAULT_CI_TARGET_PCT)
    except (TypeError, ValueError):
        pct = DEFAULT_CI_TARGET_PCT
    for key, info in PRECISION_TIERS.items():
        if abs(pct - float(info["pct"])) <= 1e-6:
            return key
    return "custom_pct"


def format_project_precision_summary(
    mode: str = DEFAULT_CI_TARGET_MODE,
    target_pct: float = DEFAULT_CI_TARGET_PCT,
    target_abs: float = DEFAULT_CI_TARGET_LATENCY_MS,
) -> str:
    """Return a concise human-readable precision target label for Projects table & modals."""
    norm_mode = normalize_ci_target_mode(mode)
    if norm_mode == "absolute":
        val = max(0.05, float(target_abs or DEFAULT_CI_TARGET_LATENCY_MS))
        return f"Fixed ±{val:g} (native)"
    pct = max(0.1, float(target_pct or DEFAULT_CI_TARGET_PCT))
    tier_k = precision_tier_for_config("relative", pct)
    if tier_k in PRECISION_TIERS:
        return str(PRECISION_TIERS[tier_k]["label"])
    return f"Custom (±{pct:g}%)"


def resolve_effective_ci_target(
    metric_spec: str | MetricSpec,
    pooled_estimate: float | None,
    mode: str = DEFAULT_CI_TARGET_MODE,
    target_pct: float = DEFAULT_CI_TARGET_PCT,
    target_abs: float | None = None,
) -> ResolvedCITarget:
    """Resolve the effective 95% CI half-width target in the active metric's native unit.

    - In ``"relative"`` mode: computes ``abs(pooled_estimate) * (target_pct / 100.0)`` and clamps
      at ``metric_spec.min_practical_ci_floor`` so targets never dip below hardware/measurement
      noise floors.
    - In ``"absolute"`` mode: uses ``target_abs`` directly in the active metric's native unit
      (falling back to ``metric_spec.default_ci_target`` when unset).
    - Computes ``target_resolvable_delta_pct = sqrt(2) * (effective_target / abs(pooled_estimate)) * 100``
      representing the minimum two-case relative difference distinguishable at 95% confidence.
    """
    spec = metric_spec if isinstance(metric_spec, MetricSpec) else get_metric_spec(metric_spec)
    norm_mode = normalize_ci_target_mode(mode)
    est: float | None = None
    if pooled_estimate is not None:
        try:
            fv = float(pooled_estimate)
            if math.isfinite(fv) and abs(fv) > 0.0:
                est = abs(fv)
        except (TypeError, ValueError):
            est = None

    if norm_mode == "absolute":
        abs_val: float | None = None
        if target_abs is not None:
            try:
                av = float(target_abs)
                if math.isfinite(av) and av > 0.0:
                    abs_val = max(0.05, av)
            except (TypeError, ValueError):
                abs_val = None
        eff = abs_val if abs_val is not None else spec.default_ci_target
        res_delta = math.sqrt(2.0) * eff
        res_delta_pct = (res_delta / est * 100.0) if est is not None else None
        return ResolvedCITarget(
            effective_target=eff,
            mode="absolute",
            target_pct=None,
            floor_applied=False,
            unit=spec.unit,
            target_resolvable_delta_pct=res_delta_pct,
            target_resolvable_delta=res_delta,
            tier_key="absolute",
        )

    try:
        pct = float(target_pct)
        if not math.isfinite(pct) or pct <= 0.0:
            pct = DEFAULT_CI_TARGET_PCT
    except (TypeError, ValueError):
        pct = DEFAULT_CI_TARGET_PCT
    pct = max(0.1, min(50.0, pct))
    tier_k = precision_tier_for_config("relative", pct)

    if est is not None:
        raw = est * (pct / 100.0)
        floor_v = float(spec.min_practical_ci_floor)
        floor_applied = raw < floor_v
        eff = max(raw, floor_v)
        res_delta = math.sqrt(2.0) * eff
        res_delta_pct = (res_delta / est) * 100.0
    else:
        eff = spec.default_ci_target
        floor_applied = False
        res_delta = math.sqrt(2.0) * eff
        res_delta_pct = math.sqrt(2.0) * pct

    return ResolvedCITarget(
        effective_target=eff,
        mode="relative",
        target_pct=pct,
        floor_applied=floor_applied,
        unit=spec.unit,
        target_resolvable_delta_pct=res_delta_pct,
        target_resolvable_delta=res_delta,
        tier_key=tier_k,
    )


def resolve_ci_target_for_metric(
    metric_or_spec: str | MetricSpec,
    settings: Any = None,
    *,
    project_latency_override_ms: float | None = None,
) -> float:
    """Resolve the active 95% CI precision target (in native units) for a metric from settings/defaults."""
    spec = metric_or_spec if isinstance(metric_or_spec, MetricSpec) else get_metric_spec(metric_or_spec)

    def _pos(val: Any) -> float | None:
        if val is None or val == "":
            return None
        try:
            fv = float(val)
            return fv if math.isfinite(fv) and fv > 0.0 else None
        except (TypeError, ValueError):
            return None

    def _get(attr: str) -> Any:
        if settings is None:
            return None
        if isinstance(settings, dict):
            return settings.get(attr)
        return getattr(settings, attr, None)

    if spec.domain in ("latency_hw", "latency_sw"):
        ov = _pos(project_latency_override_ms)
        if ov is not None:
            return max(0.05, ov)
        val = (
            _pos(_get("ci_target_latency_ms"))
            or _pos(_get("target_precision_ms"))
            or _pos(_get("target_ci_ms"))
            or _pos(_get("precision_target_ms"))
        )
        return max(0.05, val if val is not None else spec.default_ci_target)

    if spec.domain in ("frametime", "pacing"):
        val = _pos(_get("ci_target_frametime_ms"))
        return max(0.05, val if val is not None else spec.default_ci_target)

    if spec.domain == "framerate":
        val = _pos(_get("ci_target_fps"))
        return max(0.05, val if val is not None else spec.default_ci_target)

    if spec.domain == "efficiency":
        if spec.unit == "W":
            val = _pos(_get("ci_target_power_w"))
            return max(0.1, val if val is not None else spec.default_ci_target)
        val = _pos(_get("ci_target_efficiency_mj"))
        return max(0.5, val if val is not None else spec.default_ci_target)

    return spec.default_ci_target


def resolve_workbench_metric_id(
    display_metric: str,
    *,
    fps_source: str = "display",
    case_primary_metric: str | None = None,
    has_energy_per_frame: bool = True,
) -> str:
    """Map Workbench Level 2 toggle state to a canonical registered ``MetricSpec`` ID."""
    mode = str(display_metric or "latency").strip().lower()
    src = "present" if str(fps_source or "").strip().lower() == "present" else "display"
    if mode == "framerate":
        return "pm_fps_present" if src == "present" else "pm_fps_display"
    if mode == "frametime":
        return "pm_frametime_present_ms" if src == "present" else "pm_frametime_display_ms"
    if mode == "efficiency":
        return "pm_energy_per_frame_mj" if has_energy_per_frame else "pm_gpu_power_w"
    # Latency mode: preserve strict HW vs. SW separation
    pm_str = str(case_primary_metric or "").upper()
    if pm_str == "OSLTT_CENTROID":
        return "osltt_centroid_ms"
    if pm_str == "OSLTT_T50":
        return "osltt_t50_ms"
    if pm_str == "OSLTT_T90":
        return "osltt_t90_ms"
    if pm_str.startswith("PM_") or pm_str.startswith("CFX_"):
        return "pm_pc_latency_ms"
    return "osltt_stock_ms"
