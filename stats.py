from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from scipy.stats import gmean, kruskal, mannwhitneyu, spearmanr, t as student_t

from analysis.pso import classify_legacy_pso_summary, format_saved_pso_badge
from analysis.metrics import (
    DEFAULT_CI_TARGET_LATENCY_MS,
    DEFAULT_CI_TARGET_MODE,
    DEFAULT_CI_TARGET_PCT,
    MetricSpec,
    ResolvedCITarget,
    classify_delta,
    compute_energy_per_frame_mj,
    compute_metric_from_frametimes,
    delta_method_fps_se,
    format_metric_delta,
    get_metric_spec,
    resolve_effective_ci_target,
)


def _safe_kruskal(arrays: list[np.ndarray]) -> tuple[float | None, float | None]:
    if len(arrays) < 2:
        return None, None
    combined = np.concatenate(arrays)
    if combined.size < 2 or float(np.ptp(combined)) == 0.0:
        return None, None
    try:
        h_stat, p_val = kruskal(*arrays)
        if np.isfinite(p_val):
            return float(h_stat), float(p_val)
    except ValueError:
        pass
    return None, None


def compute_latency_stats(values: list[float]) -> dict[str, Any]:
    """Compute count, geomean, mean, median, min, max, stddev, p5, and p95 for finite latency values."""
    arr = np.asarray(values, dtype=float) if values else np.array([], dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "geomean": None,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "stddev": None,
            "p5": None,
            "p95": None,
        }

    pos = arr[arr > 0]
    return {
        "count": int(arr.size),
        "geomean": float(gmean(pos)) if pos.size > 0 else float(np.mean(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "stddev": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "p5": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
    }


def _extract_pattern_info(case_pattern: Any) -> tuple[str, str, dict[str, Any]]:
    """Extract (code, short_metric, details) from a PatternResult dataclass or serialized dict."""
    if case_pattern is None:
        return "", "", {}
    if isinstance(case_pattern, dict):
        return (
            str(case_pattern.get("code") or ""),
            str(case_pattern.get("short_metric") or ""),
            dict(case_pattern.get("details") or {}),
        )
    return (
        str(getattr(case_pattern, "code", "") or ""),
        str(getattr(case_pattern, "short_metric", "") or ""),
        dict(getattr(case_pattern, "details", None) or {}),
    )


def build_consistency_banner(
    kw_p: float | None,
    n_runs: int,
    median_span_ms: float,
    case_pattern: Any = None,
    *,
    is_consistent: bool | None = None,
    metric_spec: MetricSpec | None = None,
    ci_target: float | None = None,
) -> dict[str, Any] | None:
    """Build a generic, pattern-aware Run-to-Run Consistency diagnostic banner for Level 2.

    Returns a dict with keys (kind, severity, badge, summary, advice), or None when runs
    are consistent, stable, and tightly grouped.
    """
    if n_runs < 2:
        return None

    spec = metric_spec or get_metric_spec("osltt_stock_ms")
    unit = spec.unit or "ms"
    is_latency_domain = spec.domain in ("latency_hw", "latency_sw")
    consistent = (kw_p is None or kw_p >= 0.05) if is_consistent is None else bool(is_consistent)
    span = max(0.0, float(median_span_ms))
    span_fmt = f"{span:.1f} {unit}"

    # 1. Significant run-to-run variance
    if not consistent:
        return {
            "kind": "inconsistent",
            "severity": "warning",
            "badge": "Run-to-Run Drift",
            "summary": f"Run medians span {span_fmt} and differ significantly.",
            "advice": "Check for background load, thermal/power shifts, or state changes between runs.",
        }

    code, short_metric, details = _extract_pattern_info(case_pattern)

    # 2. Consistent aggregate runs, but periodic intra-run phase drift
    if code == "sawtooth_drift":
        wrap_ms = details.get("wrap_amplitude_ms")
        wrap_txt = (
            f"~{float(wrap_ms):.1f} ms wrap"
            if wrap_ms is not None
            else (short_metric or "periodic oscillation")
        )
        return {
            "kind": "sawtooth_drift",
            "severity": "warning",
            "badge": "Phase Drift Detected",
            "summary": (
                f"Aggregate runs agree, but individual runs exhibit periodic phase drift "
                f"({wrap_txt}), so per-shot latency oscillates even though run medians align."
            ),
            "advice": "",
        }

    # 3. Consistent aggregate runs, but bimodal two-band clustering
    if code == "bimodal":
        return {
            "kind": "bimodal",
            "severity": "info",
            "badge": "Bimodal Clustering",
            "summary": "Aggregate runs agree, but samples cluster into two distinct latency bands.",
            "advice": "Add 1–2 runs (re-initializing the test pipeline between runs) to confirm the split.",
        }

    # 4. Consistent aggregate runs, but intra-run spikes or step regime shift
    if code in ("spikes", "regime_shift"):
        badge = "Intra-Run Spikes" if code == "spikes" else "Intra-Run Regime Shift"
        return {
            "kind": code,
            "severity": "warning",
            "badge": badge,
            "summary": "Aggregate runs agree, but intra-run anomalies were detected.",
            "advice": "Inspect individual runs to review affected samples or telemetry.",
        }

    # 5. Consistent & stable (or insufficient waveform samples), low run count with borderline spread
    if is_latency_domain:
        hi_thresh, lo_thresh = 2.5, 1.0
    else:
        tgt = float(ci_target) if (ci_target is not None and float(ci_target) > 0) else spec.default_ci_target
        hi_thresh = max(0.25, tgt * 1.25)
        lo_thresh = max(0.1, tgt * 0.5)
    borderline = span >= hi_thresh or (kw_p is not None and kw_p < 0.20 and span >= lo_thresh)
    if n_runs < 4 and borderline:
        p_txt = f"{kw_p:.4f}" if kw_p is not None else "n/a"
        return {
            "kind": "low_sample_borderline",
            "severity": "info",
            "badge": f"Low Sample · Borderline Spread (n={n_runs})",
            "summary": f"Runs pass KW (p = {p_txt}), but medians span {span_fmt} across only {n_runs} runs.",
            "advice": "Add 1–2 more runs to tighten confidence.",
        }

    # 6. Consistent, stable, and tight spread -> omit banner
    return None


def mad_raw(arr: np.ndarray) -> float:
    """Compute unscaled median absolute deviation (MAD) of a 1-D array."""
    if arr.size < 2:
        return 0.0
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))


def mad_sigma(arr: np.ndarray) -> float:
    """Compute robust standard-deviation estimate via MAD (falling back to sample SD)."""
    if arr.size < 2:
        return 0.0
    raw = mad_raw(arr)
    return 1.4826 * raw if raw > 0 else float(np.std(arr, ddof=1))


HARD_MIN_LATENCY_MS: float = 3.0


def detect_total_latency_outliers(
    values: Sequence[float] | np.ndarray,
    *,
    reference_fences: dict[str, Any] | None = None,
    min_valid_ms: float | None = HARD_MIN_LATENCY_MS,
) -> dict[str, Any]:
    """
    Evaluate two-tier Tukey outlier fences on total latency values:
      - hard_outlier: value < min_valid_ms (default 3.0 ms sensor false trigger) OR outside 3.0× IQR fences.
      - soft_tail:    outside 1.5× IQR fences but inside 3.0× IQR fences (and >= min_valid_ms).

    When `reference_fences` (from a pooled case) is supplied, `values` are classified against
    those pooled fences instead of recomputing quartiles on the subset.
    """
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    empty = np.zeros(n, dtype=bool)
    finite_mask = np.isfinite(arr)
    finite_arr = arr[finite_mask]
    n_finite = int(finite_arr.size)
    low_trigger = (finite_mask & (arr < float(min_valid_ms))) if (n > 0 and min_valid_ms is not None) else empty.copy()

    if reference_fences is not None:
        med = reference_fences.get("median")
        q1 = reference_fences.get("q1")
        q3 = reference_fences.get("q3")
        iqr = reference_fences.get("iqr")
        upper_fence = reference_fences.get("upper_fence")
        lower_fence = reference_fences.get("lower_fence")
        hard_upper_fence = reference_fences.get("hard_upper_fence")
        hard_lower_fence = reference_fences.get("hard_lower_fence")
        sigma = reference_fences.get("mad_sigma")
        has_fences = upper_fence is not None and lower_fence is not None
    elif n_finite < 4:
        med = float(np.median(finite_arr)) if n_finite > 0 else None
        q1 = q3 = iqr = upper_fence = lower_fence = hard_upper_fence = hard_lower_fence = sigma = None
        has_fences = False
    else:
        q1_f, med_f, q3_f = np.percentile(finite_arr, [25, 50, 75])
        q1 = float(q1_f)
        med = float(med_f)
        q3 = float(q3_f)
        iqr = float(q3 - q1)
        eff_iqr = max(iqr, 1.5)
        upper_fence = float(q3 + 1.5 * eff_iqr)
        lower_fence = float(q1 - 1.5 * eff_iqr)
        hard_upper_fence = float(q3 + 3.0 * eff_iqr)
        hard_lower_fence = float(q1 - 3.0 * eff_iqr)
        sigma = mad_sigma(finite_arr)
        has_fences = True

    if has_fences and n > 0:
        assert upper_fence is not None and lower_fence is not None
        eff_hard_hi = float(hard_upper_fence) if hard_upper_fence is not None else float(upper_fence)
        eff_hard_lo = float(hard_lower_fence) if hard_lower_fence is not None else float(lower_fence)
        high_hard = finite_mask & (arr > eff_hard_hi)
        low_hard = finite_mask & (arr < eff_hard_lo)
        hard_mask = low_trigger | high_hard | low_hard
        high_iqr = finite_mask & (arr > float(upper_fence))
        low_iqr = finite_mask & (arr < float(lower_fence))
        soft_mask = (~hard_mask) & (high_iqr | low_iqr)
    else:
        high_hard = empty.copy()
        low_hard = empty.copy()
        high_iqr = empty.copy()
        low_iqr = empty.copy()
        hard_mask = low_trigger
        soft_mask = empty.copy()

    combined = hard_mask | soft_mask
    hard_count = int(np.sum(hard_mask))
    soft_count = int(np.sum(soft_mask))
    return {
        "median": float(med) if med is not None else None,
        "q1": float(q1) if q1 is not None else None,
        "q3": float(q3) if q3 is not None else None,
        "iqr": float(iqr) if iqr is not None else None,
        "upper_fence": float(upper_fence) if upper_fence is not None else None,
        "lower_fence": float(lower_fence) if lower_fence is not None else None,
        "hard_upper_fence": float(hard_upper_fence) if hard_upper_fence is not None else None,
        "hard_lower_fence": float(hard_lower_fence) if hard_lower_fence is not None else None,
        "min_valid_ms": float(min_valid_ms) if min_valid_ms is not None else None,
        "mad_sigma": float(sigma) if sigma is not None else None,
        "low_trigger_mask": low_trigger,
        "high_hard_mask": high_hard,
        "low_hard_mask": low_hard,
        "hard_mask": hard_mask,
        "high_iqr_mask": high_iqr,
        "low_iqr_mask": low_iqr,
        "soft_mask": soft_mask,
        "outlier_mask": combined,
        "hard_count": hard_count,
        "soft_count": soft_count,
        "count": hard_count + soft_count,
    }


def count_total_latency_outliers(
    values: Sequence[float] | np.ndarray,
    *,
    reference_fences: dict[str, Any] | None = None,
    min_valid_ms: float | None = HARD_MIN_LATENCY_MS,
    tier: str = "all",
) -> int:
    """Count total-latency outliers using the shared two-tier Tukey fences ('all' | 'hard' | 'soft')."""
    info = detect_total_latency_outliers(values, reference_fences=reference_fences, min_valid_ms=min_valid_ms)
    if tier == "hard":
        return int(info["hard_count"])
    if tier == "soft":
        return int(info["soft_count"])
    return int(info["count"])


def _hardware_sample_anomalies(
    active: list[dict[str, Any]],
    totals: np.ndarray,
    is_hardware: bool,
) -> tuple[list[bool], list[bool], float, np.ndarray | None, np.ndarray | None]:
    """Compute per-sample (click_stall, bad_component) flags plus click median and component arrays."""
    n = len(active)
    click_flags = [False] * n
    bad_flags = [bool(totals[i] <= 0.0) for i in range(n)]
    if not is_hardware or n == 0:
        return click_flags, bad_flags, 0.0, None, None

    clicks = np.asarray([float(m.get("click_time_ms") or 0.0) for m in active], dtype=float)
    procs = np.asarray([float(m.get("processing_latency_ms") or 0.0) for m in active], dtype=float)
    raw_disps = [m.get("display_latency_ms") for m in active]
    disps = np.asarray(
        [float(d) if d is not None else np.nan for d in raw_disps],
        dtype=float,
    )
    click_med = float(np.median(clicks))
    click_sigma = mad_sigma(clicks)
    for i in range(n):
        clk, prc, val = float(clicks[i]), float(procs[i]), float(totals[i])
        dsp_raw = raw_disps[i]
        dsp = float(dsp_raw) if dsp_raw is not None else None
        click_flags[i] = clk < 0 or abs(clk - click_med) > max(2.0, 5.0 * click_sigma)
        bad_flags[i] = bad_flags[i] or (
            (dsp is not None and dsp <= 0.0)
            or prc < 0.0
            or (clk > 0.0 and prc > 0.0 and dsp is not None and dsp > 0.0 and val < max(clk, prc, dsp) * 0.9)
        )
    return click_flags, bad_flags, click_med, clicks, disps


def _sample_hard_reasons(
    idx: int,
    val: float,
    out_info: dict[str, Any],
    click_flags: list[bool],
    bad_flags: list[bool],
    click_med: float,
    clicks: np.ndarray | None,
    disps: np.ndarray | None,
    *,
    fence_label_prefix: str = "",
) -> list[str]:
    """Build per-sample hard-anomaly reason strings shared across pooled and per-run classifiers."""
    hard_reasons: list[str] = []
    if bool(out_info["low_trigger_mask"][idx]):
        hard_reasons.append(f"Total {val:.2f} ms < {HARD_MIN_LATENCY_MS:.1f} ms (sensor false trigger)")
    hard_upper_f = out_info.get("hard_upper_fence")
    hard_lower_f = out_info.get("hard_lower_fence")
    if bool(out_info["high_hard_mask"][idx]) and hard_upper_f is not None:
        hard_reasons.append(f"Total {val:.2f} ms > {fence_label_prefix}3× IQR upper fence ({float(hard_upper_f):.2f} ms)")
    elif bool(out_info["low_hard_mask"][idx]) and hard_lower_f is not None:
        hard_reasons.append(f"Total {val:.2f} ms < {fence_label_prefix}3× IQR lower fence ({float(hard_lower_f):.2f} ms)")
    if click_flags[idx] and clicks is not None:
        hard_reasons.append(f"HID click stall ({float(clicks[idx]):.2f} ms vs median {click_med:.2f} ms)")
    if bad_flags[idx]:
        if disps is not None:
            dsp = float(disps[idx]) if np.isfinite(disps[idx]) else 0.0
            hard_reasons.append(f"Invalid latency component (total={val:.2f} ms, display={dsp:.2f} ms)")
        else:
            hard_reasons.append(f"Invalid latency value (total={val:.2f} ms)")
    return hard_reasons


def classify_run_pooled_anomalies(
    measurements: list[dict[str, Any]],
    pooled_fences: dict[str, Any] | None,
    *,
    is_hardware: bool = True,
) -> dict[str, Any]:
    """Classify a run's active samples against pooled case Tukey fences for Level 2 consistency."""
    active = [m for m in sorted(measurements, key=_sample_idx) if not m.get("is_excluded")]
    if not active:
        return {
            "hard_outlier_shot_ids": [],
            "soft_tail_shot_ids": [],
            "outlier_shot_ids": [],
            "outlier_tiers": {},
            "outlier_reasons": {},
            "hard_count": 0,
            "soft_count": 0,
            "count": 0,
        }

    totals = np.asarray([_sample_latency(m) for m in active], dtype=float)
    min_ms = HARD_MIN_LATENCY_MS if is_hardware else None
    out_info = detect_total_latency_outliers(totals, reference_fences=pooled_fences, min_valid_ms=min_ms)
    click_flags, bad_flags, click_med, clicks, disps = _hardware_sample_anomalies(active, totals, is_hardware)

    upper_f = out_info["upper_fence"]
    lower_f = out_info["lower_fence"]

    hard_ids: list[int] = []
    soft_ids: list[int] = []
    tiers: dict[int, str] = {}
    reasons_map: dict[int, str] = {}

    for idx, m in enumerate(active):
        val = float(totals[idx])
        row_id = m.get("sample_row_id") if m.get("sample_row_id") is not None else m.get("id")
        if row_id is None:
            continue
        rid_int = int(row_id)
        hard_reasons = _sample_hard_reasons(
            idx, val, out_info, click_flags, bad_flags, click_med, clicks, disps, fence_label_prefix="pooled "
        )
        if hard_reasons:
            hard_ids.append(rid_int)
            tiers[rid_int] = "hard_outlier"
            reasons_map[rid_int] = "; ".join(hard_reasons)
            continue

        if bool(out_info["soft_mask"][idx]):
            if bool(out_info["high_iqr_mask"][idx]) and upper_f is not None:
                reasons_map[rid_int] = f"Soft tail: {val:.2f} ms > pooled 1.5× IQR ({upper_f:.2f} ms)"
            elif bool(out_info["low_iqr_mask"][idx]) and lower_f is not None:
                reasons_map[rid_int] = f"Soft tail: {val:.2f} ms < pooled 1.5× IQR ({lower_f:.2f} ms)"
            else:
                reasons_map[rid_int] = "Soft tail: outside pooled 1.5× IQR"
            soft_ids.append(rid_int)
            tiers[rid_int] = "soft_tail"

    return {
        "hard_outlier_shot_ids": hard_ids,
        "soft_tail_shot_ids": soft_ids,
        "outlier_shot_ids": hard_ids + soft_ids,
        "outlier_tiers": tiers,
        "outlier_reasons": reasons_map,
        "hard_count": len(hard_ids),
        "soft_count": len(soft_ids),
        "count": len(hard_ids) + len(soft_ids),
    }


def _sample_latency(m: dict[str, Any]) -> float:
    val = m.get("latency_ms")
    if val is None:
        val = m.get("total_system_input_lag_ms", 0.0)
    return float(val)


def _sample_idx(m: dict[str, Any]) -> int:
    val = m.get("sample_index")
    if val is None:
        val = m.get("shot_number", 0)
    return int(val)


def analyze_run_shots(
    measurements: list[dict[str, Any]],
    frame_time: dict[str, Any] | None = None,
    test_case: dict[str, Any] | None = None,
    hw_telemetry: dict[str, Any] | None = None,
    *,
    is_hardware: bool = True,
    pooled_fences: dict[str, Any] | None = None,
    pooled_run_count: int = 1,
    pso_analysis: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run capture-level diagnostics over latency samples (OSLTT or PresentMon) and frame-time telemetry."""
    raw_shot_numbers = [_sample_idx(m) for m in measurements] if is_hardware else []
    all_shots = sorted(measurements, key=_sample_idx)
    active = [m for m in all_shots if not m.get("is_excluded")]

    flags: list[str] = []
    hard_outlier_shot_ids: list[int] = []
    soft_tail_shot_ids: list[int] = []
    within_pooled_iqr_shot_ids: list[int] = []
    outlier_tiers: dict[int, str] = {}
    outlier_reasons: dict[int, str] = {}

    if is_hardware:
        if len(raw_shot_numbers) != len(set(raw_shot_numbers)):
            flags.append("Duplicate shot numbers in capture")
        elif any(raw_shot_numbers[i] <= raw_shot_numbers[i - 1] for i in range(1, len(raw_shot_numbers))):
            flags.append("Non-monotonic shot numbering")

    # PresentMon composition & 3-tier shader stutter checks (even if sample count is small)
    resolved_pso: dict[str, Any] | None = dict(pso_analysis) if isinstance(pso_analysis, Mapping) else None
    if frame_time:
        pmode = str(frame_time.get("present_mode") or "")
        if pmode and "composed" in pmode.lower() and "independent" not in pmode.lower() and "hardware" not in pmode.lower():
            flags.append(f"DWM Composition active ({pmode})")
        if resolved_pso is None:
            pso_cnt = frame_time.get("pso_compile_count")
            if pso_cnt is not None and int(pso_cnt) > 0:
                resolved_pso = classify_legacy_pso_summary(
                    pso_cnt,
                    frame_time.get("total_pso_compile_ms"),
                    frame_time.get("duration_s"),
                )
    if resolved_pso is not None and str(resolved_pso.get("severity") or "") == "stall":
        pso_badge = format_saved_pso_badge(resolved_pso)
        if pso_badge and pso_badge.get("label"):
            flags.append(str(pso_badge["label"]))

    pooled_lo = (
        float(pooled_fences["lower_fence"])
        if pooled_run_count >= 2 and pooled_fences and pooled_fences.get("lower_fence") is not None
        else None
    )
    pooled_hi = (
        float(pooled_fences["upper_fence"])
        if pooled_run_count >= 2 and pooled_fences and pooled_fences.get("upper_fence") is not None
        else None
    )

    if len(active) < 4:
        totals_small = np.asarray([_sample_latency(m) for m in active], dtype=float)
        min_ms = HARD_MIN_LATENCY_MS if is_hardware else None
        out_small = detect_total_latency_outliers(totals_small, min_valid_ms=min_ms)
        click_flags, bad_flags, click_med, clicks, disps = _hardware_sample_anomalies(active, totals_small, is_hardware)
        for idx, m in enumerate(active):
            val = float(totals_small[idx])
            row_id = m.get("sample_row_id") if m.get("sample_row_id") is not None else m.get("id")
            if row_id is None:
                continue
            rid_int = int(row_id)
            h_reasons = _sample_hard_reasons(
                idx, val, out_small, click_flags, bad_flags, click_med, clicks, disps
            )
            if h_reasons:
                hard_outlier_shot_ids.append(rid_int)
                outlier_tiers[rid_int] = "hard_outlier"
                outlier_reasons[rid_int] = "; ".join(h_reasons)
        if hard_outlier_shot_ids:
            noun = "hard anomaly" if len(hard_outlier_shot_ids) == 1 else "hard anomalies"
            flags.append(f"{len(hard_outlier_shot_ids)} {noun}")
        return {
            "flags": flags,
            "hard_outlier_shot_ids": hard_outlier_shot_ids,
            "soft_tail_shot_ids": soft_tail_shot_ids,
            "within_pooled_iqr_shot_ids": within_pooled_iqr_shot_ids,
            "outlier_shot_ids": list(hard_outlier_shot_ids),
            "outlier_tiers": outlier_tiers,
            "outlier_reasons": outlier_reasons,
            "upper_fence_ms": None,
            "lower_fence_ms": None,
            "hard_upper_fence_ms": None,
            "hard_lower_fence_ms": None,
            "pooled_upper_fence_ms": pooled_hi,
            "pooled_lower_fence_ms": pooled_lo,
            "median_ms": float(np.median(totals_small)) if active else None,
            "mad_sigma_ms": None,
            "skew_gap_pct": None,
        }

    totals = np.asarray([_sample_latency(m) for m in active], dtype=float)
    min_ms = HARD_MIN_LATENCY_MS if is_hardware else None
    out_info = detect_total_latency_outliers(totals, min_valid_ms=min_ms)
    if (
        out_info["median"] is None
        or out_info["upper_fence"] is None
        or out_info["lower_fence"] is None
    ):
        click_flags, bad_flags, click_med, clicks, disps = _hardware_sample_anomalies(active, totals, is_hardware)
        for idx, m in enumerate(active):
            val = float(totals[idx])
            row_id = m.get("sample_row_id") if m.get("sample_row_id") is not None else m.get("id")
            if row_id is None:
                continue
            rid_int = int(row_id)
            h_reasons = _sample_hard_reasons(
                idx, val, out_info, click_flags, bad_flags, click_med, clicks, disps
            )
            if h_reasons:
                hard_outlier_shot_ids.append(rid_int)
                outlier_tiers[rid_int] = "hard_outlier"
                outlier_reasons[rid_int] = "; ".join(h_reasons)
        if hard_outlier_shot_ids:
            noun = "hard anomaly" if len(hard_outlier_shot_ids) == 1 else "hard anomalies"
            flags.append(f"{len(hard_outlier_shot_ids)} {noun}")
        fin_totals = totals[np.isfinite(totals)]
        return {
            "flags": flags,
            "hard_outlier_shot_ids": hard_outlier_shot_ids,
            "soft_tail_shot_ids": soft_tail_shot_ids,
            "within_pooled_iqr_shot_ids": within_pooled_iqr_shot_ids,
            "outlier_shot_ids": list(hard_outlier_shot_ids),
            "outlier_tiers": outlier_tiers,
            "outlier_reasons": outlier_reasons,
            "upper_fence_ms": None,
            "lower_fence_ms": None,
            "hard_upper_fence_ms": None,
            "hard_lower_fence_ms": None,
            "pooled_upper_fence_ms": pooled_hi,
            "pooled_lower_fence_ms": pooled_lo,
            "median_ms": float(np.median(fin_totals)) if fin_totals.size > 0 else None,
            "mad_sigma_ms": None,
            "skew_gap_pct": None,
        }

    median = float(out_info["median"])
    iqr = float(out_info["iqr"])
    upper_fence = float(out_info["upper_fence"])
    lower_fence = float(out_info["lower_fence"])
    hard_upper_fence = float(out_info["hard_upper_fence"])
    hard_lower_fence = float(out_info["hard_lower_fence"])
    sigma = float(out_info["mad_sigma"])

    pos_totals = totals[totals > 0]
    geom = float(gmean(pos_totals)) if pos_totals.size > 0 else float(np.mean(totals))
    skew_gap_pct = float((geom - median) / median * 100.0) if median > 0 else 0.0

    click_flags, bad_flags, click_med, clicks, disps = _hardware_sample_anomalies(active, totals, is_hardware)

    for idx, m in enumerate(active):
        val = float(totals[idx])
        row_id = m.get("sample_row_id") if m.get("sample_row_id") is not None else m.get("id")
        if row_id is None:
            continue
        rid_int = int(row_id)

        hard_reasons = _sample_hard_reasons(
            idx, val, out_info, click_flags, bad_flags, click_med, clicks, disps
        )
        if hard_reasons:
            hard_outlier_shot_ids.append(rid_int)
            outlier_tiers[rid_int] = "hard_outlier"
            outlier_reasons[rid_int] = "; ".join(hard_reasons)
            continue

        if bool(out_info["soft_mask"][idx]):
            if bool(out_info["high_iqr_mask"][idx]):
                soft_reason = f"Total {val:.2f} ms > 1.5× IQR upper fence ({upper_fence:.2f} ms)"
            else:
                soft_reason = f"Total {val:.2f} ms < 1.5× IQR lower fence ({lower_fence:.2f} ms)"

            # In multi-run cases, downgrade single-run soft tails that sit inside the pooled case's 1.5× IQR
            if pooled_lo is not None and pooled_hi is not None and pooled_lo <= val <= pooled_hi:
                within_pooled_iqr_shot_ids.append(rid_int)
                outlier_tiers[rid_int] = "within_pooled_iqr"
                outlier_reasons[rid_int] = (
                    f"Within pooled case IQR ({max(0.0, pooled_lo):.2f}–{pooled_hi:.2f} ms); "
                    f"run-only 1.5× tail ({soft_reason})"
                )
            else:
                soft_tail_shot_ids.append(rid_int)
                outlier_tiers[rid_int] = "soft_tail"
                if pooled_lo is not None and pooled_hi is not None:
                    outlier_reasons[rid_int] = (
                        f"{soft_reason} (pooled case 1.5× IQR: {max(0.0, pooled_lo):.2f}–{pooled_hi:.2f} ms)"
                    )
                else:
                    outlier_reasons[rid_int] = soft_reason

    outlier_shot_ids = hard_outlier_shot_ids + soft_tail_shot_ids
    if hard_outlier_shot_ids:
        noun = "hard anomaly" if len(hard_outlier_shot_ids) == 1 else "hard anomalies"
        flags.append(f"{len(hard_outlier_shot_ids)} {noun}")
    if soft_tail_shot_ids:
        noun = "soft tail" if len(soft_tail_shot_ids) == 1 else "soft tails"
        flags.append(f"{len(soft_tail_shot_ids)} {noun} (1.5× IQR)")

    if is_hardware and disps is not None:
        finite_disps = disps[np.isfinite(disps)]
        if (finite_disps.size > 0 and np.any(finite_disps <= 0)) or np.any(totals <= 0):
            flags.append("Zero/negative display or total latency detected")

    if skew_gap_pct > 5.0:
        flags.append(f"Right-skewed (+{skew_gap_pct:.1f}% geomean vs median)")

    if len(totals) <= 250:
        step_diffs = np.abs(np.diff(totals))
        large_steps = int(np.sum(step_diffs > max(8.0, 2.0 * iqr))) if step_diffs.size > 0 else 0
        if large_steps >= 2:
            flags.append(f"{large_steps} large sample-to-sample jumps")

    low_vals, high_vals = totals[totals < median], totals[totals > median]
    if low_vals.size >= 3 and high_vals.size >= 3:
        sep = float(np.median(high_vals) - np.median(low_vals))
        band_width = max(3.0, 0.25 * sep)
        mid_count = int(np.sum(np.abs(totals - median) <= band_width))
        if sep >= 10.0 and mid_count <= max(2, int(0.15 * len(totals))):
            flags.append(
                f"Bimodal distribution (~{float(np.median(low_vals)):.1f} ms vs ~{float(np.median(high_vals)):.1f} ms)"
            )

    n = len(totals)
    if n >= 6:
        k = max(2, n // 3)
        first_mean, last_mean = float(np.mean(totals[:k])), float(np.mean(totals[-k:]))
        drift_diff = last_mean - first_mean
        if abs(drift_diff) > max(6.0, 0.20 * median):
            direction = "upward" if drift_diff > 0 else "downward"
            flags.append(f"Sequence drift ({direction} {drift_diff:+.1f} ms: {first_mean:.1f} -> {last_mean:.1f} ms)")

    # Frame-time FPS vs. Cap/Stacked-FG sanity check
    if frame_time:
        disp_ms = frame_time.get("avg_ms_between_display_change") or frame_time.get("avg_ms_between_presents")
        if disp_ms and float(disp_ms) > 0:
            obs_fps = 1000.0 / float(disp_ms)
            cap_fps = test_case.get("tested_framerate_cap") if test_case else None
            cap_provider = str((test_case.get("tested_framerate_cap_provider") or "") if test_case else "").upper()
            stack = (test_case.get("tech_stack") or []) if test_case else []
            has_external_fg = any(
                c.get("generates_frames") and c.get("integration_layer") in ("EXTERNAL_APP", "DRIVER")
                for c in stack
            )
            eff_mult = float(test_case.get("effective_fg_multiplier") or 1.0) if test_case else 1.0

            gpu_load = hw_telemetry.get("avg_gpu_load_pct") if hw_telemetry else None
            gpu_busy_pct = frame_time.get("avg_gpu_busy_pct")
            is_gpu_bound = (
                (gpu_load is not None and float(gpu_load) >= 85.0)
                or (gpu_busy_pct is not None and float(gpu_busy_pct) >= 85.0)
            )

            if cap_fps and float(cap_fps) > 0:
                cap_val = float(cap_fps)
                # External/Driver FG (LSFG, Smooth Motion, AFMF) multiplies an upstream base cap.
                # In-game FG (DLSS-FG/MFG, FSR-FG, XeFG) with DRIVER/RTSS/SPECIALK caps final output FPS;
                # only an in-game (APP) limiter may cap pre-FG base FPS (engine-dependent, e.g. Cyberpunk 2077).
                can_multiply_cap = eff_mult > 1.0 and (has_external_fg or cap_provider == "APP")
                max_expected_fps = cap_val * eff_mult if can_multiply_cap else cap_val

                if obs_fps > max_expected_fps * 1.12:
                    if can_multiply_cap:
                        flags.append(
                            f"Telemetry FPS ({obs_fps:.0f}) exceeds expected ceiling ({max_expected_fps:.0f})"
                        )
                    else:
                        flags.append(f"Telemetry FPS ({obs_fps:.0f}) exceeds cap ({cap_val:.0f})")
                elif not is_gpu_bound:
                    # Only flag under-cap FPS when clearly NOT GPU-limited
                    if can_multiply_cap:
                        candidates = (cap_val, cap_val * eff_mult)
                        if all(abs(obs_fps - t) / max(t, 1.0) > 0.25 for t in candidates):
                            flags.append(
                                f"Telemetry FPS ({obs_fps:.0f}) vs expected ({cap_val:.0f} base / {cap_val * eff_mult:.0f} FG)"
                            )
                    else:
                        if (cap_val - obs_fps) / max(cap_val, 1.0) > 0.25:
                            flags.append(f"Telemetry FPS ({obs_fps:.0f}) well below cap ({cap_val:.0f})")

        pc_lat = frame_time.get("legacy_avg_pc_latency_ms")
        if is_hardware and pc_lat and float(pc_lat) > 0 and float(pc_lat) > median * 1.15:
            flags.append(f"Software PC latency ({float(pc_lat):.1f} ms) exceeds OSLTT median ({median:.1f} ms)")

    return {
        "flags": flags,
        "hard_outlier_shot_ids": hard_outlier_shot_ids,
        "soft_tail_shot_ids": soft_tail_shot_ids,
        "within_pooled_iqr_shot_ids": within_pooled_iqr_shot_ids,
        "outlier_shot_ids": outlier_shot_ids,
        "outlier_tiers": outlier_tiers,
        "outlier_reasons": outlier_reasons,
        "upper_fence_ms": upper_fence,
        "lower_fence_ms": lower_fence,
        "hard_upper_fence_ms": hard_upper_fence,
        "hard_lower_fence_ms": hard_lower_fence,
        "pooled_upper_fence_ms": pooled_hi,
        "pooled_lower_fence_ms": pooled_lo,
        "median_ms": float(median),
        "mad_sigma_ms": float(sigma),
        "skew_gap_pct": skew_gap_pct,
    }


def summarize_run_counts(run_counts: Sequence[int]) -> dict[str, int]:
    """Summarize independent run counts across cases that contributed valid data."""
    active = [int(rc) for rc in run_counts if rc is not None and int(rc) > 0]
    if not active:
        return {
            "total_runs": 0,
            "cases_with_runs": 0,
            "min_runs_per_case": 0,
            "max_runs_per_case": 0,
        }
    return {
        "total_runs": int(sum(active)),
        "cases_with_runs": len(active),
        "min_runs_per_case": int(min(active)),
        "max_runs_per_case": int(max(active)),
    }


def summarize_ci_moe(moe_values: Sequence[float | None]) -> dict[str, Any]:
    """Summarize per-case 95% CI half-widths (MoE) across plotted cases."""
    valid = [
        float(v)
        for v in moe_values
        if v is not None and math.isfinite(float(v)) and float(v) >= 0.0
    ]
    if not valid:
        return {"count": 0, "min_moe": None, "max_moe": None}
    return {
        "count": len(valid),
        "min_moe": float(min(valid)),
        "max_moe": float(max(valid)),
    }


def compute_pooled_ci95(stddev: float | None, count: int | None) -> float | None:
    """Fallback pooled 95% CI half-width from summary (stddev, count) when per-run arrays are absent."""
    if stddev is None or count is None or int(count) < 2:
        return None
    sd = float(stddev)
    n = int(count)
    if not math.isfinite(sd) or sd < 0.0:
        return None
    return float(student_t.ppf(0.975, df=n - 1) * (sd / math.sqrt(float(n))))


def compute_series_ci95(
    values: Sequence[float] | None = None,
    *,
    stddev: float | None = None,
    count: int | None = None,
) -> float | None:
    """Compute a Student-t 95% CI half-width across independent run values (or summary stddev/count)."""
    if values is not None:
        arr = np.asarray(list(values), dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size >= 2:
            sd = float(np.std(arr, ddof=1))
            return compute_pooled_ci95(sd, int(arr.size))
    return compute_pooled_ci95(stddev, count)


def _oneway_random_effects_anova(arrays: list[np.ndarray]) -> dict[str, float]:
    """Unbalanced-safe Satterthwaite / Searle one-way random-effects ANOVA over R >= 2 run arrays."""
    r_cnt = len(arrays)
    total_n = int(sum(a.size for a in arrays))
    ns = np.array([float(a.size) for a in arrays], dtype=float)
    means = np.array([float(np.mean(a)) for a in arrays], dtype=float)
    grand_mean = float(np.sum(ns * means) / float(total_n))

    n0 = float((float(total_n) - float(np.sum(ns * ns)) / float(total_n)) / float(r_cnt - 1))
    ss_between = float(np.sum(ns * (means - grand_mean) ** 2))
    ss_within = float(sum(float(np.sum((a - float(means[i])) ** 2)) for i, a in enumerate(arrays)))

    ms_between = ss_between / float(r_cnt - 1)
    ms_within = (ss_within / float(total_n - r_cnt)) if total_n > r_cnt else 0.0

    sigma2_within = max(0.0, ms_within)
    sigma2_between = max(0.0, (ms_between - ms_within) / n0) if n0 > 0.0 else 0.0

    var_between = sigma2_between / float(r_cnt)
    var_within = (sigma2_within / (float(r_cnt) * n0)) if n0 > 0.0 else 0.0
    var_mean = var_between + var_within
    return {
        "grand_mean": grand_mean,
        "n0": n0,
        "ms_between": ms_between,
        "ms_within": ms_within,
        "sigma2_within": sigma2_within,
        "sigma2_between": sigma2_between,
        "var_between": var_between,
        "var_within": var_within,
        "var_mean": var_mean,
        "se": math.sqrt(max(0.0, var_mean)),
    }


def compute_cluster_ci95(
    runs_samples: Sequence[Sequence[float] | np.ndarray],
) -> dict[str, Any]:
    """
    Compute two-level random-effects ANOVA cluster-aware 95% confidence intervals
    across independent test runs (unbalanced-safe Satterthwaite / Searle).

    Returns linear-scale (`moe_95_ms`, `mean_ci_low`, `mean_ci_high`), log-scale
    geometric-mean (`geomean_ms`, `geomean_ci_low`, `geomean_ci_high`,
    `geomean_half_ms`, `geomean_moe_pct`), and ANOVA variance components.
    """
    arrays: list[np.ndarray] = []
    for raw in runs_samples:
        arr = np.asarray(raw, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size >= 1:
            arrays.append(arr)

    r_cnt = len(arrays)
    total_n = int(sum(a.size for a in arrays))

    if r_cnt == 0:
        return {
            "run_count": 0,
            "total_samples": 0,
            "n0": None,
            "ms_within": None,
            "ms_between": None,
            "sigma2_within": None,
            "sigma2_between": None,
            "icc": None,
            "n_eff": None,
            "between_error_share": None,
            "se_cluster_ms": None,
            "moe_95_ms": None,
            "mean_ms": None,
            "mean_ci_low": None,
            "mean_ci_high": None,
            "geomean_ms": None,
            "geomean_ci_low": None,
            "geomean_ci_high": None,
            "geomean_half_ms": None,
            "geomean_moe_pct": None,
        }

    if r_cnt == 1:
        a0 = arrays[0]
        n0 = float(a0.size)
        mean_val = float(np.mean(a0))
        s2_w = float(np.var(a0, ddof=1)) if a0.size > 1 else 0.0
        se_pooled = math.sqrt(s2_w / n0) if a0.size > 1 else 0.0
        moe_95 = float(student_t.ppf(0.975, df=a0.size - 1) * se_pooled) if a0.size > 1 else None
        mean_lo = (mean_val - moe_95) if moe_95 is not None else None
        mean_hi = (mean_val + moe_95) if moe_95 is not None else None

        pos = a0[a0 > 0]
        gm_val = float(gmean(pos)) if pos.size > 0 else None
        gm_lo = gm_hi = gm_half = gm_pct = None
        if pos.size > 1 and gm_val is not None:
            log_s2 = float(np.var(np.log(pos), ddof=1))
            half_log = float(student_t.ppf(0.975, df=pos.size - 1) * math.sqrt(log_s2 / pos.size))
            if math.isfinite(half_log) and half_log <= 700.0:
                gm_lo = float(gm_val * math.exp(-half_log))
                gm_hi = float(gm_val * math.exp(half_log))
                gm_half = 0.5 * (gm_hi - gm_lo)
                gm_pct = float((math.exp(half_log) - 1.0) * 100.0)

        return {
            "run_count": 1,
            "total_samples": total_n,
            "n0": n0,
            "ms_within": s2_w,
            "ms_between": None,
            "sigma2_within": s2_w,
            "sigma2_between": 0.0,
            "icc": 0.0,
            "n_eff": n0,
            "between_error_share": 0.0,
            "se_cluster_ms": se_pooled,
            "moe_95_ms": moe_95,
            "mean_ms": mean_val,
            "mean_ci_low": mean_lo,
            "mean_ci_high": mean_hi,
            "geomean_ms": gm_val,
            "geomean_ci_low": gm_lo,
            "geomean_ci_high": gm_hi,
            "geomean_half_ms": gm_half,
            "geomean_moe_pct": gm_pct,
        }

    # --- R >= 2: One-Way Random-Effects ANOVA (unbalanced-safe Satterthwaite / Searle) ---
    lin_anova = _oneway_random_effects_anova(arrays)
    grand_mean = lin_anova["grand_mean"]
    n0 = lin_anova["n0"]
    ms_between = lin_anova["ms_between"]
    ms_within = lin_anova["ms_within"]
    sigma2_within = lin_anova["sigma2_within"]
    sigma2_between = lin_anova["sigma2_between"]
    se_cluster = lin_anova["se"]

    denom_icc = sigma2_between + sigma2_within
    icc = (sigma2_between / denom_icc) if denom_icc > 0.0 else 0.0
    design_effect = 1.0 + max(0.0, n0 - 1.0) * icc
    n_eff = float(total_n) / design_effect if design_effect > 0.0 else float(total_n)

    var_mean = lin_anova["var_mean"]
    between_error_share = (lin_anova["var_between"] / var_mean) if var_mean > 0.0 else 0.0

    t_crit = float(student_t.ppf(0.975, df=r_cnt - 1))
    moe_95_ms = float(t_crit * se_cluster)
    mean_lo = grand_mean - moe_95_ms
    mean_hi = grand_mean + moe_95_ms

    # Log-space geomean cluster-aware 95% CI (for strictly positive samples)
    gm_val = gm_lo = gm_hi = gm_half = gm_pct = None
    pos_arrays = [a[a > 0] for a in arrays]
    if all(pa.size >= 1 for pa in pos_arrays):
        all_pos = np.concatenate(pos_arrays)
        gm_val = float(gmean(all_pos))
        log_anova = _oneway_random_effects_anova([np.log(pa) for pa in pos_arrays])
        half_log = float(t_crit * log_anova["se"])
        if math.isfinite(half_log) and half_log <= 700.0:
            gm_lo = float(gm_val * math.exp(-half_log))
            gm_hi = float(gm_val * math.exp(half_log))
            gm_half = 0.5 * (gm_hi - gm_lo)
            gm_pct = float((math.exp(half_log) - 1.0) * 100.0)

    return {
        "run_count": r_cnt,
        "total_samples": total_n,
        "n0": n0,
        "ms_within": ms_within,
        "ms_between": ms_between,
        "sigma2_within": sigma2_within,
        "sigma2_between": sigma2_between,
        "icc": icc,
        "n_eff": n_eff,
        "between_error_share": between_error_share,
        "se_cluster_ms": se_cluster,
        "moe_95_ms": moe_95_ms,
        "mean_ms": grand_mean,
        "mean_ci_low": mean_lo,
        "mean_ci_high": mean_hi,
        "geomean_ms": gm_val,
        "geomean_ci_low": gm_lo,
        "geomean_ci_high": gm_hi,
        "geomean_half_ms": gm_half,
        "geomean_moe_pct": gm_pct,
    }


def compute_project_omnibus(
    case_groups: list[dict[str, Any]],
    target_runs_per_case: int = 3,
) -> dict[str, Any]:
    shot_arrays: list[np.ndarray] = []
    run_median_arrays: list[np.ndarray] = []
    run_counts: list[int] = []
    below_target = 0
    for g in case_groups:
        s_arr = np.asarray(g.get("shots") or (), dtype=float)
        s_arr = s_arr[np.isfinite(s_arr)]
        if s_arr.size >= 2:
            shot_arrays.append(s_arr)
        r_arr = np.asarray(g.get("run_medians") or (), dtype=float)
        r_arr = r_arr[np.isfinite(r_arr)]
        if r_arr.size >= 2:
            run_median_arrays.append(r_arr)
        rc = int(g["run_count"]) if g.get("run_count") is not None else int(r_arr.size)
        if s_arr.size >= 1:
            run_counts.append(rc)
            if rc < target_runs_per_case:
                below_target += 1
    run_summary = summarize_run_counts(run_counts)

    shot_h, shot_p = _safe_kruskal(shot_arrays)
    run_h, run_p = _safe_kruskal(run_median_arrays)
    advisory: str | None = None
    if shot_p is not None and shot_p < 0.05 and (run_p is None or run_p >= 0.05):
        if below_target > 0:
            advisory = (
                f"{below_target} case(s) below target ({target_runs_per_case} runs) — "
                f"run-level KW is underpowered; collect remaining runs to confirm."
            )
        else:
            advisory = (
                "Sample-level p < 0.05, but run-level medians are not significant (p >= 0.05) — "
                "run-to-run variance is high; check individual run consistency."
            )
    elif below_target > 0:
        advisory = f"{below_target} measured case(s) still below target ({target_runs_per_case} runs)."

    return {
        "cases_with_data": len(shot_arrays),
        "cases_with_multi_runs": len(run_median_arrays),
        "total_runs": run_summary["total_runs"],
        "cases_with_runs": run_summary["cases_with_runs"],
        "min_runs_per_case": run_summary["min_runs_per_case"],
        "max_runs_per_case": run_summary["max_runs_per_case"],
        "shot_level": {"h_stat": shot_h, "p_value": shot_p},
        "run_level": {"h_stat": run_h, "p_value": run_p},
        "advisory": advisory,
    }


def compute_metric_omnibus(
    groups_values: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Run an omnibus Kruskal-Wallis test across 2+ per-case run-level value series for any numeric metric."""
    nonempty: list[np.ndarray] = []
    multi_run: list[np.ndarray] = []
    for seq in groups_values:
        if not seq:
            continue
        arr = np.asarray(seq, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size >= 1:
            nonempty.append(arr)
        if arr.size >= 2:
            multi_run.append(arr)

    total_runs = int(sum(a.size for a in nonempty))
    h_stat, p_val = _safe_kruskal(multi_run)
    return {
        "cases_with_data": len(nonempty),
        "cases_with_multi_runs": len(multi_run),
        "total_runs": total_runs,
        "h_stat": h_stat,
        "p_value": p_val,
        "significant": bool(p_val is not None and p_val < 0.05),
    }


DEFAULT_TARGET_MOE_MS: float = DEFAULT_CI_TARGET_LATENCY_MS
_MAX_ADDITIONAL_RUNS_CAP: int = 25


def _projected_cluster_moe_ms(
    r_runs: int,
    n_per_run: float,
    sigma2_between: float,
    sigma2_within: float,
) -> float:
    """Project cluster-aware 95% MoE for `r_runs` independent runs of `n_per_run` samples."""
    if r_runs < 2 or n_per_run <= 0.0:
        return float("inf")
    var_mean = (sigma2_between / float(r_runs)) + (sigma2_within / (float(r_runs) * float(n_per_run)))
    se = math.sqrt(max(0.0, var_mean))
    return float(student_t.ppf(0.975, df=r_runs - 1) * se)


def compute_fps_cluster_ci95(
    runs_frametimes_ms: Sequence[Sequence[float] | np.ndarray],
) -> dict[str, Any]:
    """Compute hierarchical run-to-run 95% CI & variance decomposition in FPS units via the delta method.

    Each element of ``runs_frametimes_ms`` is a run's positive per-frame duration array in ms
    (or a 1-element array ``[avg_frametime_ms]`` when only a run-level summary exists):
      - Per-run harmonic Avg FPS: ``avg_fps_i = 1000.0 / mean(ft_i)``
      - Within-run frametime SE:  ``se_ft_i = sqrt(var(ft_i, ddof=1) / n_i)``
      - Delta-method FPS SE:      ``se_fps_i = (avg_fps_i ** 2 / 1000.0) * se_ft_i``
      - Between-run variance:     ``sigma2_between = max(0, var(avg_fps_i, ddof=1) - mean(se_fps_i ** 2))``
    """
    arrays: list[np.ndarray] = []
    for raw in runs_frametimes_ms:
        arr = np.asarray(raw, dtype=float)
        arr = arr[np.isfinite(arr) & (arr > 0.0)]
        if arr.size >= 1:
            arrays.append(arr)

    r_cnt = len(arrays)
    total_n = int(sum(a.size for a in arrays))

    if r_cnt == 0:
        return {
            "run_count": 0,
            "total_samples": 0,
            "n0": None,
            "ms_within": None,
            "ms_between": None,
            "sigma2_within": None,
            "sigma2_between": None,
            "icc": None,
            "n_eff": None,
            "between_error_share": None,
            "se_cluster": None,
            "ci_half_width": None,
            "estimate": None,
            "ci_low": None,
            "ci_high": None,
            "run_estimates": [],
            "run_within_se": [],
        }

    run_fps: list[float] = []
    run_se_fps: list[float] = []
    run_s2_within_fps: list[float] = []
    ns = np.array([float(a.size) for a in arrays], dtype=float)

    for a in arrays:
        n_i = int(a.size)
        mean_ft = float(np.mean(a))
        avg_fps_i = 1000.0 / mean_ft
        if n_i > 1:
            s2_ft = float(np.var(a, ddof=1))
            se_ft = math.sqrt(max(0.0, s2_ft / float(n_i)))
            se_fps = delta_method_fps_se(avg_fps_i, se_ft)
            s2_w_fps = float(n_i) * (se_fps ** 2)
        else:
            se_fps = 0.0
            s2_w_fps = 0.0
        run_fps.append(avg_fps_i)
        run_se_fps.append(se_fps)
        run_s2_within_fps.append(s2_w_fps)

    if r_cnt == 1:
        a0 = arrays[0]
        n0 = float(a0.size)
        est = run_fps[0]
        se0 = run_se_fps[0]
        s2_w0 = run_s2_within_fps[0]
        ci_hw = float(student_t.ppf(0.975, df=a0.size - 1) * se0) if a0.size > 1 else None
        return {
            "run_count": 1,
            "total_samples": total_n,
            "n0": n0,
            "ms_within": s2_w0,
            "ms_between": None,
            "sigma2_within": s2_w0,
            "sigma2_between": 0.0,
            "icc": 0.0,
            "n_eff": n0,
            "between_error_share": 0.0,
            "se_cluster": se0,
            "ci_half_width": ci_hw,
            "estimate": est,
            "ci_low": (est - ci_hw) if ci_hw is not None else None,
            "ci_high": (est + ci_hw) if ci_hw is not None else None,
            "run_estimates": run_fps,
            "run_within_se": run_se_fps,
        }

    # R >= 2: hierarchical decomposition in FPS units
    n0 = float((float(total_n) - float(np.sum(ns * ns)) / float(total_n)) / float(r_cnt - 1))
    run_fps_arr = np.asarray(run_fps, dtype=float)
    var_runs = float(np.var(run_fps_arr, ddof=1))
    bar_v_within = float(np.mean([se ** 2 for se in run_se_fps]))

    # Pooled per-frame within-run FPS variance (exact delta-method propagation)
    dof_within = sum(max(0, int(a.size) - 1) for a in arrays)
    if dof_within > 0:
        sigma2_within_pooled = (
            sum(max(0, int(a.size) - 1) * s2 for a, s2 in zip(arrays, run_s2_within_fps))
            / float(dof_within)
        )
    else:
        sigma2_within_pooled = 0.0

    # Effective within-run per-frame variance matching bar_v_within = sigma2_within_eff / n0
    sigma2_within_eff = bar_v_within * n0 if n0 > 0.0 else sigma2_within_pooled
    sigma2_between = max(0.0, var_runs - bar_v_within)

    var_between = sigma2_between / float(r_cnt)
    var_within = bar_v_within / float(r_cnt)
    var_mean = var_between + var_within
    se_cluster = math.sqrt(max(0.0, var_mean))

    denom_icc = sigma2_between + sigma2_within_pooled
    icc = (sigma2_between / denom_icc) if denom_icc > 0.0 else (1.0 if sigma2_between > 0.0 else 0.0)
    design_effect = 1.0 + max(0.0, n0 - 1.0) * icc
    n_eff = float(total_n) / design_effect if design_effect > 0.0 else float(total_n)

    between_error_share = (var_between / var_mean) if var_mean > 0.0 else 0.0
    t_crit = float(student_t.ppf(0.975, df=r_cnt - 1))
    ci_hw = float(t_crit * se_cluster)

    all_ft = np.concatenate(arrays)
    grand_est = (1000.0 / float(np.mean(all_ft))) if all_ft.size > 0 else float(np.mean(run_fps_arr))
    return {
        "run_count": r_cnt,
        "total_samples": total_n,
        "n0": n0,
        "ms_within": sigma2_within_eff,
        "ms_between": var_runs * n0,
        "sigma2_within": sigma2_within_eff,
        "sigma2_between": sigma2_between,
        "icc": icc,
        "n_eff": n_eff,
        "between_error_share": between_error_share,
        "se_cluster": se_cluster,
        "ci_half_width": ci_hw,
        "estimate": grand_est,
        "ci_low": grand_est - ci_hw,
        "ci_high": grand_est + ci_hw,
        "run_estimates": run_fps,
        "run_within_se": run_se_fps,
    }


def _ci_fmt_decimals(spec: MetricSpec, target: float) -> tuple[int, int, int]:
    """Return ``(ci_dec, target_dec, proj_dec)`` for crisp guidance formatting in any native unit."""
    if spec.domain in ("latency_hw", "latency_sw"):
        return (2, 1, 1)
    if spec.domain == "framerate":
        return (2, 1, 1)
    if spec.domain in ("frametime", "pacing"):
        return (2, 2 if target < 1.0 else 1, 2 if target < 1.0 else 1)
    # efficiency (W, mJ/frame)
    return (1, 0 if target >= 10.0 and float(target).is_integer() else 1, 1)


def analyze_sampling_sufficiency(
    runs_samples: Sequence[Sequence[float] | np.ndarray],
    target_moe_ms: float = DEFAULT_TARGET_MOE_MS,
    *,
    case_pattern: Any = None,
    metric_spec: MetricSpec | None = None,
    ci_target: float | None = None,
    ci_target_mode: str | None = None,
    ci_target_pct: float | None = None,
    ci_target_abs: float | None = None,
) -> dict[str, Any]:
    """
    Metric-aware two-level random-effects ANOVA sampling sufficiency & precision advisor.

    Decomposes variance into within-run (`sigma2_within`) and between-run (`sigma2_between`)
    components in the active metric's native unit, computes cluster-aware 95% Margin of Error,
    tests for chronological monotonic drift via Spearman rank correlation, and forecasts how
    many additional independent runs are needed to reach the resolved CI precision target.

    Supports both project-level relative `%` targets with practical floors (``ci_target_mode="relative"``)
    and fixed absolute targets (``ci_target_mode="absolute"`` or explicit ``ci_target`` / ``target_moe_ms``).

    When ``metric_spec.estimator == "harmonic_fps"``, ``runs_samples`` are per-run frametime
    arrays (in ms) and within-run SE is propagated into FPS units via the delta method.
    """
    spec = metric_spec or get_metric_spec("osltt_stock_ms")
    is_harmonic_fps = spec.estimator == "harmonic_fps"
    unit = spec.unit or "ms"

    arrays: list[np.ndarray] = []
    for raw in runs_samples:
        arr = np.asarray(raw, dtype=float)
        if is_harmonic_fps:
            arr = arr[np.isfinite(arr) & (arr > 0.0)]
        else:
            arr = arr[np.isfinite(arr)]
        if arr.size >= 1:
            arrays.append(arr)

    if is_harmonic_fps:
        fps_ci = compute_fps_cluster_ci95(arrays)
        r_cnt = int(fps_ci["run_count"])
        total_n = int(fps_ci["total_samples"])
        ci_hw = fps_ci["ci_half_width"]
        se_cluster = fps_ci["se_cluster"]
        est_val = fps_ci["estimate"]
        run_summaries = list(fps_ci["run_estimates"])
        gm_val = gm_lo = gm_hi = gm_pct = None
        n0_v = fps_ci["n0"]
        ms_within_v = fps_ci["ms_within"]
        ms_between_v = fps_ci["ms_between"]
        s2_w_v = fps_ci["sigma2_within"]
        s2_b_v = fps_ci["sigma2_between"]
        icc_v = fps_ci["icc"]
        n_eff_v = fps_ci["n_eff"]
        share_v = fps_ci["between_error_share"]
    else:
        ci = compute_cluster_ci95(arrays)
        r_cnt = int(ci["run_count"])
        total_n = int(ci["total_samples"])
        ci_hw = ci["moe_95_ms"]
        se_cluster = ci["se_cluster_ms"]
        est_val = ci["geomean_ms"] if spec.estimator == "geomean" else ci["mean_ms"]
        run_summaries = [float(np.median(a)) for a in arrays]
        gm_val = ci["geomean_ms"] if spec.estimator == "geomean" else None
        gm_lo = ci["geomean_ci_low"] if spec.estimator == "geomean" else None
        gm_hi = ci["geomean_ci_high"] if spec.estimator == "geomean" else None
        gm_pct = ci["geomean_moe_pct"] if spec.estimator == "geomean" else None
        n0_v = ci["n0"]
        ms_within_v = ci["ms_within"]
        ms_between_v = ci["ms_between"]
        s2_w_v = ci["sigma2_within"]
        s2_b_v = ci["sigma2_between"]
        icc_v = ci["icc"]
        n_eff_v = ci["n_eff"]
        share_v = ci["between_error_share"]

    # Resolve precision target (relative % with floor vs. fixed absolute)
    if ci_target_mode is not None:
        resolved_tgt: ResolvedCITarget = resolve_effective_ci_target(
            spec,
            est_val,
            mode=ci_target_mode,
            target_pct=float(ci_target_pct) if ci_target_pct is not None else DEFAULT_CI_TARGET_PCT,
            target_abs=(
                ci_target_abs
                if ci_target_abs is not None
                else (ci_target if ci_target is not None else target_moe_ms)
            ),
        )
    else:
        raw_abs = ci_target if ci_target is not None else (
            target_moe_ms if metric_spec is None else spec.default_ci_target
        )
        resolved_tgt = resolve_effective_ci_target(
            spec,
            est_val,
            mode="absolute",
            target_abs=max(0.05, float(raw_abs)),
        )

    target = max(0.05, float(resolved_tgt.effective_target))
    ci_dec, tgt_dec, proj_dec = _ci_fmt_decimals(spec, target)

    # Current resolvable two-case delta (sqrt(2) * CI half-width)
    cur_res_delta = (math.sqrt(2.0) * float(ci_hw)) if (ci_hw is not None and math.isfinite(float(ci_hw))) else None
    cur_res_delta_pct = (
        (cur_res_delta / abs(float(est_val))) * 100.0
        if (cur_res_delta is not None and est_val is not None and math.isfinite(float(est_val)) and abs(float(est_val)) > 0.0)
        else None
    )

    def _base_result(
        *,
        status: str,
        verdict_label: str,
        severity: str,
        additional_runs_needed: int | None,
        capped: bool,
        projections: list[dict[str, Any]],
        guidance: str,
        median_span: float,
        drift_rho: float | None = None,
        drift_p: float | None = None,
        drift_dir: str | None = None,
        is_monotonic_drift: bool = False,
    ) -> dict[str, Any]:
        between_pct = round(float(share_v) * 100.0, 1) if share_v is not None else None
        within_pct = round((1.0 - float(share_v)) * 100.0, 1) if share_v is not None else None
        return {
            "metric_id": spec.id,
            "domain": spec.domain,
            "unit": unit,
            "higher_is_better": spec.higher_is_better,
            "status": status,
            "verdict_label": verdict_label,
            "severity": severity,
            "run_count": r_cnt,
            "total_samples": total_n,
            "ci_target": target,
            "ci_target_mode": resolved_tgt.mode,
            "ci_target_pct": resolved_tgt.target_pct,
            "ci_floor_applied": resolved_tgt.floor_applied,
            "ci_tier_key": resolved_tgt.tier_key,
            "target_resolvable_delta": resolved_tgt.target_resolvable_delta,
            "target_resolvable_delta_pct": resolved_tgt.target_resolvable_delta_pct,
            "current_resolvable_delta": cur_res_delta,
            "current_resolvable_delta_pct": cur_res_delta_pct,
            "target_moe_ms": target,
            "ci_half_width": ci_hw,
            "target_met": bool(status == "converged"),
            "estimate": est_val,
            "n0": n0_v,
            "ms_within": ms_within_v,
            "ms_between": ms_between_v,
            "sigma2_within": s2_w_v,
            "sigma2_between": s2_b_v,
            "icc": icc_v,
            "n_eff": n_eff_v,
            "between_error_share": share_v,
            "between_run_pct": between_pct,
            "within_run_pct": within_pct,
            "se_cluster_ms": se_cluster,
            "moe_95_ms": ci_hw,
            "geomean_ms": gm_val,
            "geomean_ci_low_ms": gm_lo,
            "geomean_ci_high_ms": gm_hi,
            "geomean_moe_pct": gm_pct,
            "drift_rho": drift_rho,
            "drift_p_value": drift_p,
            "drift_direction": drift_dir,
            "median_span": median_span,
            "median_span_ms": median_span,
            "is_monotonic_drift": is_monotonic_drift,
            "additional_runs_needed": additional_runs_needed,
            "capped": capped,
            "projections": projections,
            "forecast_steps": projections,
            "guidance": guidance,
        }

    if r_cnt == 0:
        return _base_result(
            status="insufficient_runs",
            verdict_label="Need Baseline Runs",
            severity="info",
            additional_runs_needed=3,
            capped=False,
            projections=[],
            guidance="Record at least 3 independent runs to assess between-run variance and convergence.",
            median_span=0.0,
        )

    median_span = float(max(run_summaries) - min(run_summaries)) if len(run_summaries) >= 2 else 0.0

    if r_cnt == 1:
        return _base_result(
            status="insufficient_runs",
            verdict_label="Need Baseline Runs",
            severity="info",
            additional_runs_needed=2,
            capped=False,
            projections=[],
            guidance="Only 1 run recorded — collect 2 more independent runs (target ≥ 3) to measure between-run variance.",
            median_span=0.0,
        )

    n0 = float(n0_v)
    sigma2_within = float(s2_w_v)
    sigma2_between = float(s2_b_v)
    icc = float(icc_v)
    n_eff = float(n_eff_v)
    between_error_share = float(share_v)
    moe_95 = float(ci_hw)

    # --- Monotonic Chronological Drift Test (R >= 4) ---
    drift_rho: float | None = None
    drift_p: float | None = None
    drift_dir: str | None = None
    is_monotonic_drift = False
    min_drift_span = 1.5 if spec.domain in ("latency_hw", "latency_sw") else max(0.1, 0.75 * target)
    if r_cnt >= 4 and median_span > 0.0:
        run_idx = np.arange(1, r_cnt + 1, dtype=float)
        sp = spearmanr(run_idx, np.asarray(run_summaries, dtype=float))
        rho_raw = float(sp.statistic) if hasattr(sp, "statistic") else float(sp[0])
        p_raw = float(sp.pvalue) if hasattr(sp, "pvalue") else float(sp[1])
        if np.isfinite(rho_raw) and np.isfinite(p_raw):
            drift_rho = rho_raw
            drift_p = p_raw
            is_monotonic_drift = bool(abs(drift_rho) >= 0.85 and drift_p <= 0.05 and median_span >= min_drift_span)
            if is_monotonic_drift:
                drift_dir = "upward" if drift_rho > 0 else "downward"

    # --- Projections (+2 and +4 independent runs) ---
    proj_p2 = _projected_cluster_moe_ms(r_cnt + 2, n0, sigma2_between, sigma2_within)
    proj_p4 = _projected_cluster_moe_ms(r_cnt + 4, n0, sigma2_between, sigma2_within)
    projections = [
        {
            "add_runs": 2,
            "total_runs": r_cnt + 2,
            "projected_ci": round(proj_p2, 2),
            "projected_moe_ms": round(proj_p2, 2),
            "label": f"+2 runs → ±{proj_p2:.{proj_dec}f} {unit}",
        },
        {
            "add_runs": 4,
            "total_runs": r_cnt + 4,
            "projected_ci": round(proj_p4, 2),
            "projected_moe_ms": round(proj_p4, 2),
            "label": f"+4 runs → ±{proj_p4:.{proj_dec}f} {unit}",
        },
    ]

    # --- Verdict & Additional Runs Forecast ---
    additional_runs_needed: int | None = 0
    capped = False
    if r_cnt < 3:
        status = "insufficient_runs"
        verdict_label = "Need Baseline Runs"
        severity = "info"
        additional_runs_needed = 3 - r_cnt
    elif is_monotonic_drift:
        status = "systemic_drift"
        verdict_label = "Systemic Drift"
        severity = "danger"
        additional_runs_needed = None
    elif moe_95 <= target:
        status = "converged"
        verdict_label = "Converged"
        severity = "ok"
        additional_runs_needed = 0
    else:
        status = "add_runs" if between_error_share >= 0.5 else "add_samples"
        verdict_label = "Add Independent Runs" if status == "add_runs" else "Add Samples / Runs"
        severity = "warn"
        found = None
        for add in range(1, _MAX_ADDITIONAL_RUNS_CAP + 1):
            if _projected_cluster_moe_ms(r_cnt + add, n0, sigma2_between, sigma2_within) <= target:
                found = add
                break
        if found is not None:
            additional_runs_needed = found
            capped = False
        else:
            additional_runs_needed = _MAX_ADDITIONAL_RUNS_CAP
            capped = True

    # --- Concrete Actionable Guidance ---
    pat_code, pat_short, pat_details = _extract_pattern_info(case_pattern)
    pat_note = ""
    if pat_code == "sawtooth_drift":
        wrap_ms = pat_details.get("wrap_amplitude_ms")
        wrap_txt = f"~{float(wrap_ms):.1f} ms wrap" if wrap_ms is not None else (pat_short or "periodic wrap")
        pat_note = f" Note: intra-run periodic phase drift detected ({wrap_txt})."
    elif pat_code == "bimodal":
        pat_note = " Note: intra-run bimodal clustering detected."
    elif pat_code in ("spikes", "regime_shift"):
        pat_note = " Note: intra-run anomalies detected — inspect individual runs."

    sample_noun = "frames" if spec.domain in ("framerate", "frametime", "pacing") else "shots"
    tgt_str = f"±{target:.{tgt_dec}f} {unit}"
    ci_str = f"±{moe_95:.{ci_dec}f} {unit}"
    p2_str = f"±{proj_p2:.{proj_dec}f} {unit}"
    p4_str = f"±{proj_p4:.{proj_dec}f} {unit}"

    if status == "insufficient_runs":
        need_base = 3 - r_cnt
        guidance = (
            f"Only {r_cnt} runs recorded (95% CI {ci_str} with df={r_cnt - 1}) — "
            f"add {need_base} more independent run{'s' if need_base != 1 else ''} to establish baseline convergence."
        )
    elif status == "systemic_drift":
        dir_txt = f" {drift_dir}" if drift_dir else ""
        guidance = (
            f"Monotonic{dir_txt} drift detected across {r_cnt} runs "
            f"(Spearman ρ = {drift_rho:+.2f}, p = {drift_p:.3f}, span {median_span:.1f} {unit}) — "
            f"check thermals, clocks, or background load before adding runs."
        )
    elif status == "converged":
        guidance = (
            f"95% CI ({ci_str}) is within your {tgt_str} target across {r_cnt} runs "
            f"(N_eff = {n_eff:.0f} / {total_n} samples).{pat_note}"
        )
    elif status == "add_runs":
        share_pct = round(between_error_share * 100.0)
        need_txt = (
            f">{_MAX_ADDITIONAL_RUNS_CAP} more runs"
            if capped
            else f"~{additional_runs_needed} more run{'s' if additional_runs_needed != 1 else ''}"
        )
        guidance = (
            f"{share_pct:.0f}% of uncertainty is between runs — more {sample_noun} per run won't help. "
            f"+2 runs → ~{p2_str}, +4 runs → ~{p4_str}; {need_txt} for {tgt_str}.{pat_note}"
        )
    else:  # add_samples
        within_pct = round((1.0 - between_error_share) * 100.0)
        need_txt = (
            f">{_MAX_ADDITIONAL_RUNS_CAP} more runs"
            if capped
            else f"~{additional_runs_needed} more run{'s' if additional_runs_needed != 1 else ''}"
        )
        guidance = (
            f"Within-run variance accounts for {within_pct:.0f}% of uncertainty (ICC = {icc:.2f}). "
            f"Increase {sample_noun} per run or add {need_txt} (+2 runs → ~{p2_str}) for {tgt_str}.{pat_note}"
        )

    return _base_result(
        status=status,
        verdict_label=verdict_label,
        severity=severity,
        additional_runs_needed=additional_runs_needed,
        capped=capped,
        projections=projections,
        guidance=guidance,
        median_span=median_span,
        drift_rho=drift_rho,
        drift_p=drift_p,
        drift_dir=drift_dir,
        is_monotonic_drift=is_monotonic_drift,
    )


def compute_run_consistency(
    runs: list[dict[str, Any]],
    case_pattern: Any = None,
    *,
    target_moe_ms: float = DEFAULT_TARGET_MOE_MS,
    metric_spec: MetricSpec | None = None,
    ci_target: float | None = None,
    ci_target_mode: str | None = None,
    ci_target_pct: float | None = None,
    ci_target_abs: float | None = None,
    run_series: Sequence[tuple[dict[str, Any], Sequence[float] | np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Compute metric-aware run-to-run consistency, sufficiency, and polarity-annotated pairwise tests.

    Backward compatible with legacy calls ``compute_run_consistency(runs, case_pattern, target_moe_ms=...)``.
    When ``metric_spec`` and ``run_series`` are provided, operates in ``metric_spec.unit`` and evaluates
    convergence against the project precision config (relative `%` with practical floor, or fixed absolute).
    """
    spec = metric_spec or get_metric_spec("osltt_stock_ms")
    is_harmonic_fps = spec.estimator == "harmonic_fps"
    eff_target_abs = (
        float(ci_target_abs)
        if ci_target_abs is not None
        else (
            float(ci_target)
            if ci_target is not None
            else (float(target_moe_ms) if metric_spec is None else spec.default_ci_target)
        )
    )

    valid_runs: list[tuple[dict[str, Any], np.ndarray]] = []
    if run_series is not None:
        for r, raw_vals in run_series:
            arr = np.asarray(raw_vals, dtype=float)
            arr = arr[np.isfinite(arr) & (arr > 0.0)] if is_harmonic_fps else arr[np.isfinite(arr)]
            if arr.size >= 1:
                valid_runs.append((r, arr))
    else:
        for r in runs:
            vals = [
                _sample_latency(m)
                for m in r.get("measurements", [])
                if not m.get("is_excluded")
            ]
            if len(vals) >= 2:
                valid_runs.append((r, np.asarray(vals, dtype=float)))

    eff_pattern = case_pattern if spec.domain in ("latency_hw", "latency_sw") else None
    sufficiency = analyze_sampling_sufficiency(
        [arr for _, arr in valid_runs],
        target_moe_ms=eff_target_abs,
        case_pattern=eff_pattern,
        metric_spec=spec,
        ci_target=ci_target,
        ci_target_mode=ci_target_mode,
        ci_target_pct=ci_target_pct,
        ci_target_abs=ci_target_abs,
    )
    eff_target = float(sufficiency.get("ci_target") or eff_target_abs)

    def _pack(
        *,
        omnibus_p: float | None,
        is_consistent: bool,
        median_span: float,
        pairwise: list[dict[str, Any]],
        banner: dict[str, Any] | None,
    ) -> dict[str, Any]:
        return {
            "metric_id": spec.id,
            "domain": spec.domain,
            "unit": spec.unit,
            "higher_is_better": spec.higher_is_better,
            "run_count": len(valid_runs),
            "omnibus_p": omnibus_p,
            "is_consistent": is_consistent,
            "median_span": median_span,
            "median_span_ms": median_span,
            "ci_half_width": sufficiency.get("ci_half_width"),
            "ci_target": sufficiency.get("ci_target"),
            "ci_target_mode": sufficiency.get("ci_target_mode"),
            "ci_target_pct": sufficiency.get("ci_target_pct"),
            "ci_floor_applied": bool(sufficiency.get("ci_floor_applied")),
            "target_resolvable_delta": sufficiency.get("target_resolvable_delta"),
            "target_resolvable_delta_pct": sufficiency.get("target_resolvable_delta_pct"),
            "current_resolvable_delta": sufficiency.get("current_resolvable_delta"),
            "current_resolvable_delta_pct": sufficiency.get("current_resolvable_delta_pct"),
            "target_met": bool(sufficiency.get("target_met")),
            "icc": sufficiency.get("icc"),
            "between_run_pct": sufficiency.get("between_run_pct"),
            "within_run_pct": sufficiency.get("within_run_pct"),
            "forecast_steps": list(sufficiency.get("forecast_steps") or ()),
            "pairwise": pairwise,
            "pairwise_tests": pairwise,
            "pattern": banner,
            "sufficiency": sufficiency,
        }

    if len(valid_runs) < 2:
        return _pack(
            omnibus_p=None,
            is_consistent=True,
            median_span=0.0,
            pairwise=[],
            banner=None,
        )

    # For rank tests (Kruskal-Wallis & Mann-Whitney U), require >= 2 samples per run
    rank_runs: list[tuple[dict[str, Any], np.ndarray, float]] = []
    run_summaries: list[float] = []
    for r, arr in valid_runs:
        if is_harmonic_fps:
            summ = compute_metric_from_frametimes(arr, spec.id)
            rank_arr = 1000.0 / arr
        else:
            summ = float(np.median(arr)) if arr.size >= 2 else float(arr[0])
            rank_arr = arr
        run_summaries.append(summ)
        if rank_arr.size >= 2:
            rank_runs.append((r, rank_arr, summ))

    median_span = float(max(run_summaries) - min(run_summaries)) if len(run_summaries) >= 2 else 0.0

    if len(rank_runs) < 2:
        return _pack(
            omnibus_p=None,
            is_consistent=True,
            median_span=median_span,
            pairwise=[],
            banner=None,
        )

    _, omnibus_p = _safe_kruskal([arr for _, arr, _ in rank_runs])

    raw_pairs: list[dict[str, Any]] = []
    for i, (r_a, arr_a, summ_a) in enumerate(rank_runs):
        for r_b, arr_b, summ_b in rank_runs[i + 1 :]:
            try:
                _, p_raw = mannwhitneyu(arr_a, arr_b, alternative="two-sided")
                p_raw_val = float(p_raw) if np.isfinite(p_raw) else 1.0
            except ValueError:
                p_raw_val = 1.0
            diff_val = float(summ_b - summ_a)
            raw_pairs.append(
                {
                    "run_a_id": r_a["id"],
                    "run_b_id": r_b["id"],
                    "run_a_title": r_a["title"],
                    "run_b_title": r_b["title"],
                    "metric_id": spec.id,
                    "unit": spec.unit,
                    "diff": diff_val,
                    "median_diff_ms": diff_val,
                    "formatted_diff": format_metric_delta(spec.id, diff_val),
                    "polarity": classify_delta(spec.id, diff_val),
                    "p_raw": p_raw_val,
                }
            )

    m = len(raw_pairs)
    running_max = 0.0
    for rank, idx in enumerate(sorted(range(m), key=lambda k: raw_pairs[k]["p_raw"])):
        running_max = max(running_max, min(1.0, raw_pairs[idx]["p_raw"] * (m - rank)))
        raw_pairs[idx]["p_adj"] = running_max
        raw_pairs[idx]["significant"] = running_max < 0.05

    is_consistent = (omnibus_p is None or omnibus_p >= 0.05) and not any(
        p["significant"] for p in raw_pairs
    )

    banner = build_consistency_banner(
        omnibus_p,
        len(rank_runs),
        median_span,
        case_pattern=eff_pattern,
        is_consistent=is_consistent,
        metric_spec=spec,
        ci_target=eff_target,
    )

    return _pack(
        omnibus_p=omnibus_p,
        is_consistent=is_consistent,
        median_span=median_span,
        pairwise=raw_pairs,
        banner=banner,
    )


def compute_gpu_work_metrics(
    gpu_load_pct: float | None,
    gpu_clock_mhz: float | None,
    gpu_power_w: float | None,
    effective_fps: float | None,
    *,
    ref_clock_mhz: float | None = None,
    idle_power_w: float | None = None,
    tdp_w: float | None = None,
    fallback_max_clock: float | None = None,
    fallback_max_power: float | None = None,
) -> dict[str, Any]:
    """
    Compute normalized GPU workload & energy efficiency metrics:
      - clock_norm_load_pct: gpu_load_pct * (gpu_clock_mhz / clock_ref)
      - net_power_frac:      clamp((gpu_power_w - p_idle) / (p_tdp - p_idle), 0, 1)
      - gpu_work_index_pct:  100 * sqrt(max(0, clock_norm_load_pct / 100) * net_power_frac)
      - mj_per_frame:        (1000 * gpu_power_w) / effective_fps
    """

    def _finite(val: float | None, *, positive: bool = False, nonneg: bool = False) -> float | None:
        if val is None:
            return None
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv):
            return None
        if positive and fv <= 0.0:
            return None
        if nonneg and fv < 0.0:
            return None
        return fv

    load_v = _finite(gpu_load_pct, nonneg=True)
    clk_v = _finite(gpu_clock_mhz, positive=True)
    pwr_v = _finite(gpu_power_w, nonneg=True)
    fps_v = _finite(effective_fps, positive=True)

    prof_clk = _finite(ref_clock_mhz, positive=True)
    fb_clk = _finite(fallback_max_clock, positive=True)
    clock_ref = prof_clk if prof_clk is not None else fb_clk

    p_idle_raw = _finite(idle_power_w, nonneg=True)
    p_idle = p_idle_raw if p_idle_raw is not None else 0.0

    prof_tdp = _finite(tdp_w, positive=True)
    fb_pwr = _finite(fallback_max_power, positive=True)
    p_tdp = prof_tdp if prof_tdp is not None else fb_pwr

    clock_norm_load_pct: float | None = None
    if load_v is not None and clk_v is not None and clock_ref is not None and clock_ref > 0.0:
        clock_norm_load_pct = load_v * (clk_v / clock_ref)

    net_power_frac: float | None = None
    if pwr_v is not None and p_tdp is not None and p_tdp > p_idle:
        net_power_frac = min(1.0, max(0.0, (pwr_v - p_idle) / (p_tdp - p_idle)))

    gpu_work_index_pct: float | None = None
    if clock_norm_load_pct is not None and net_power_frac is not None:
        clock_norm_frac = max(0.0, clock_norm_load_pct / 100.0)
        gpu_work_index_pct = 100.0 * math.sqrt(clock_norm_frac * net_power_frac)

    mj_per_frame: float | None = None
    if pwr_v is not None and fps_v is not None and fps_v > 0.0:
        mj_per_frame = compute_energy_per_frame_mj(pwr_v, 1000.0 / fps_v)

    return {
        "clock_norm_load_pct": clock_norm_load_pct,
        "net_power_frac": net_power_frac,
        "net_power_pct": (net_power_frac * 100.0) if net_power_frac is not None else None,
        "gpu_work_index_pct": gpu_work_index_pct,
        "mj_per_frame": mj_per_frame,
        "clock_ref_mhz": clock_ref,
        "idle_power_w": p_idle if p_tdp is not None else None,
        "tdp_w": p_tdp,
        "used_clock_fallback": (prof_clk is None and clock_ref is not None),
        "used_power_fallback": (prof_tdp is None and p_tdp is not None),
    }
