from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.stats import kurtosis, mannwhitneyu, skew

from stats import mad_raw, mad_sigma


@dataclass(frozen=True)
class PatternResult:
    code: str  # 'sawtooth_drift' | 'bimodal' | 'spikes' | 'regime_shift' | 'stable' | 'insufficient_data'
    label: str
    severity: str  # 'ok' | 'info' | 'warn'
    short_metric: str = ""
    tooltip: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _lag1_autocorr(y: np.ndarray) -> float:
    if y.size < 3:
        return 0.0
    y0, y1 = y[:-1], y[1:]
    s0, s1 = float(np.std(y0)), float(np.std(y1))
    if s0 <= 1e-9 or s1 <= 1e-9:
        return 0.0
    r = float(np.corrcoef(y0, y1)[0, 1])
    return r if np.isfinite(r) else 0.0


def _sarle_bc(y: np.ndarray) -> float:
    """Compute finite-sample Sarle's Bimodality Coefficient."""
    n = int(y.size)
    if n < 4 or float(np.std(y)) <= 1e-9:
        return 0.0
    g1 = float(skew(y, bias=False))
    g2 = float(kurtosis(y, fisher=True, bias=False))
    denom = g2 + (3.0 * (n - 1) ** 2) / ((n - 2) * (n - 3))
    if denom <= 1e-9 or not np.isfinite(denom):
        return 0.0
    bc = (g1 * g1 + 1.0) / denom
    return float(bc) if np.isfinite(bc) else 0.0


def _detect_sawtooth_drift(y: np.ndarray, r1: float) -> PatternResult | None:
    dy = np.diff(y)
    if dy.size < 6 or r1 <= 0.30:
        return None

    pos_mask = dy > 0
    neg_mask = dy < 0
    pos_cnt = int(np.sum(pos_mask))
    neg_cnt = int(np.sum(neg_mask))
    dom_sign = 1.0 if pos_cnt >= neg_cnt else -1.0
    ramp_cnt = pos_cnt if dom_sign > 0 else neg_cnt
    ramp_frac = ramp_cnt / float(dy.size)
    if ramp_frac < 0.68:
        return None

    dy_mad = mad_raw(dy)
    opp_indices = np.where(dy * dom_sign < 0)[0]
    if opp_indices.size < 2:
        return None

    opp_mags = np.abs(dy[opp_indices])
    # Wrap jumps exceed 3 * MAD(dy) (with a 4 ms noise floor) or >= 8 ms absolute
    wrap_thresh = min(max(3.0 * dy_mad, 4.0), 8.0)
    ramp_steps = np.abs(dy[dy * dom_sign > 0])
    med_ramp = float(np.median(ramp_steps)) if ramp_steps.size else 0.0
    wrap_mask = (opp_mags >= wrap_thresh) | (opp_mags >= 8.0)
    wrap_idx = opp_indices[wrap_mask]
    if wrap_idx.size < 2:
        return None

    wrap_amps = np.abs(dy[wrap_idx])
    wrap_amp_ms = float(np.median(wrap_amps))
    if wrap_amp_ms < max(4.0, 2.2 * med_ramp):
        return None

    beat_period = float(np.mean(np.diff(wrap_idx)))
    direction = "upward" if dom_sign > 0 else "downward"
    tooltip = (
        f"Phase Drift (sawtooth): {ramp_frac * 100:.0f}% {direction} ramp steps "
        f"(median step {med_ramp:.2f} ms), {int(wrap_idx.size)} wrap jumps "
        f"(median ~{wrap_amp_ms:.1f} ms, beat period ~{beat_period:.1f} shots), "
        f"lag-1 r1 = {r1:+.2f}, MAD(dy) = {dy_mad:.2f} ms."
    )
    return PatternResult(
        code="sawtooth_drift",
        label="Phase Drift",
        severity="warn",
        short_metric=f"~{wrap_amp_ms:.1f} ms wrap",
        tooltip=tooltip,
        details={
            "ramp_pct": round(ramp_frac * 100.0, 1),
            "direction": direction,
            "wrap_count": int(wrap_idx.size),
            "wrap_amplitude_ms": round(wrap_amp_ms, 2),
            "beat_period_shots": round(beat_period, 1),
            "r1": round(r1, 3),
            "dy_mad_ms": round(dy_mad, 3),
        },
    )


def _detect_regime_shift(y: np.ndarray, r1: float, bc: float) -> PatternResult | None:
    n = int(y.size)
    if n < 12:
        return None

    y_mean = float(np.mean(y))
    total_ss = float(np.sum((y - y_mean) ** 2))
    if total_ss <= 1e-9:
        return None

    # Exact O(n) vectorized R^2 across all valid split points k in [6, n - 5).
    # If no split achieves R^2 >= 0.45, the best split cannot pass the gate below -> exact early exit.
    cs = np.cumsum(y, dtype=float)
    total_sum = float(cs[-1])
    total_sq = float(np.dot(y, y))
    ks = np.arange(6, n - 5, dtype=float)
    left_sums = cs[5 : n - 6]
    right_sums = total_sum - left_sums
    within_all = total_sq - (left_sums * left_sums) / ks - (right_sums * right_sums) / (n - ks)
    r_sq_all = 1.0 - (within_all / total_ss)
    if float(np.max(r_sq_all)) < 0.45:
        return None

    best: tuple[float, int, float, float, float, float] | None = None
    for idx, k in enumerate(range(6, n - 5)):
        r_sq = float(r_sq_all[idx])
        if r_sq < 0.45:
            continue
        left, right = y[:k], y[k:]
        med_l, med_r = float(np.median(left)), float(np.median(right))
        diff = med_r - med_l
        abs_diff = abs(diff)
        pooled_mad = max(0.5 * (mad_sigma(left) + mad_sigma(right)), 0.5)
        score = abs_diff / pooled_mad
        if best is None or score > best[0]:
            best = (score, k, diff, pooled_mad, r_sq, 0.0)

    if best is None:
        return None

    _, best_k, diff, pooled_mad, r_sq, _ = best
    left, right = y[:best_k], y[best_k:]
    abs_diff = abs(diff)
    if abs_diff < max(2.5 * pooled_mad, 4.0) or r_sq < 0.45:
        return None

    try:
        _, p_val = mannwhitneyu(left, right, alternative="two-sided")
        p_val_f = float(p_val) if np.isfinite(p_val) else 1.0
    except ValueError:
        p_val_f = 1.0

    if p_val_f >= 0.01:
        return None

    med_l, med_r = float(np.median(left)), float(np.median(right))
    tooltip = (
        f"Regime Shift at shot #{best_k + 1}: median shifted {med_l:.2f} -> {med_r:.2f} ms "
        f"({diff:+.2f} ms, {abs_diff / pooled_mad:.1f}× pooled MAD, R² = {r_sq:.2f}, "
        f"Mann-Whitney p = {p_val_f:.4g}, r1 = {r1:+.2f}, BC = {bc:.3f})."
    )
    return PatternResult(
        code="regime_shift",
        label="Regime Shift",
        severity="warn",
        short_metric=f"{diff:+.1f} ms @ #{best_k + 1}",
        tooltip=tooltip,
        details={
            "split_index": int(best_k),
            "median_left_ms": round(med_l, 2),
            "median_right_ms": round(med_r, 2),
            "shift_ms": round(diff, 2),
            "p_value": p_val_f,
            "r_squared": round(r_sq, 3),
            "r1": round(r1, 3),
            "bc": round(bc, 3),
        },
    )


def _detect_bimodal(y: np.ndarray, r1: float, bc: float) -> PatternResult | None:
    n = int(y.size)
    if n < 15 or bc <= 0.555:
        return None

    ys = np.sort(y)
    total_ss = float(np.sum((ys - np.mean(ys)) ** 2))
    if total_ss <= 1e-9:
        return None

    min_cluster = max(3, int(round(0.18 * n)))
    if min_cluster > n - min_cluster:
        return None
    # Exact O(n) vectorized within-cluster SSE across all valid splits k in [min_cluster, n - min_cluster]
    cs = np.cumsum(ys, dtype=float)
    total_sum = float(cs[-1])
    total_sq = float(np.dot(ys, ys))
    ks = np.arange(min_cluster, n - min_cluster + 1, dtype=float)
    left_sums = cs[min_cluster - 1 : n - min_cluster]
    right_sums = total_sum - left_sums
    within_all = np.maximum(
        0.0,
        total_sq - (left_sums * left_sums) / ks - (right_sums * right_sums) / (n - ks),
    )
    best_pos = int(np.argmin(within_all))
    best_k = int(min_cluster + best_pos)
    best_within = float(within_all[best_pos])

    lo, hi = ys[:best_k], ys[best_k:]
    med_lo, med_hi = float(np.median(lo)), float(np.median(hi))
    gap = med_hi - med_lo
    iqr_lo = float(np.percentile(lo, 75) - np.percentile(lo, 25))
    iqr_hi = float(np.percentile(hi, 75) - np.percentile(hi, 25))
    pooled_iqr = 0.5 * (iqr_lo + iqr_hi)
    r_sq = 1.0 - (best_within / total_ss)

    if gap < max(6.0, 1.5 * pooled_iqr) or r_sq < 0.65:
        return None

    tooltip = (
        f"Bimodal / Phase-Locked: Sarle BC = {bc:.3f} (> 0.555), "
        f"two clusters at ~{med_lo:.1f} ms ({len(lo)}n) and ~{med_hi:.1f} ms ({len(hi)}n), "
        f"gap = {gap:.1f} ms (pooled IQR = {pooled_iqr:.2f} ms, R² = {r_sq:.2f}, r1 = {r1:+.2f})."
    )
    return PatternResult(
        code="bimodal",
        label="Bimodal / Phase-Locked",
        severity="info",
        short_metric=f"Δ {gap:.1f} ms split",
        tooltip=tooltip,
        details={
            "bc": round(bc, 3),
            "low_median_ms": round(med_lo, 2),
            "high_median_ms": round(med_hi, 2),
            "gap_ms": round(gap, 2),
            "pooled_iqr_ms": round(pooled_iqr, 2),
            "r_squared": round(r_sq, 3),
            "r1": round(r1, 3),
        },
    )


def _detect_spikes(y: np.ndarray, r1: float, bc: float) -> PatternResult | None:
    if abs(r1) >= 0.35:
        return None

    n = int(y.size)
    med = float(np.median(y))
    mad_sig = mad_sigma(y)
    if mad_sig <= 1e-9:
        return None

    thresh = med + max(3.5 * mad_sig, 4.0)
    high_idx = np.where(y > thresh)[0]
    if high_idx.size == 0:
        return None

    # Require isolated spikes that return to baseline on the immediately following shot
    isolated: list[int] = []
    for idx in high_idx:
        i = int(idx)
        prev_ok = (i == 0) or (float(y[i - 1]) <= thresh)
        next_ok = (i == n - 1) or (float(y[i + 1]) <= thresh)
        if prev_ok and next_ok:
            isolated.append(i)

    if not isolated or len(isolated) > max(4, int(0.25 * n)):
        return None

    peak_excess = float(np.max(y[isolated]) - med)
    cnt = len(isolated)
    tooltip = (
        f"Spikes / Stutter: {cnt} isolated spike{'s' if cnt != 1 else ''} > {thresh:.1f} ms "
        f"(median {med:.1f} ms + 3.5σ MAD; max +{peak_excess:.1f} ms above median), "
        f"lag-1 r1 = {r1:+.2f}, BC = {bc:.3f}."
    )
    return PatternResult(
        code="spikes",
        label="Spikes / Stutter",
        severity="warn",
        short_metric=f"{cnt} spike{'s' if cnt != 1 else ''}",
        tooltip=tooltip,
        details={
            "spike_count": cnt,
            "spike_indices": [i + 1 for i in isolated],
            "threshold_ms": round(thresh, 2),
            "max_excess_ms": round(peak_excess, 2),
            "r1": round(r1, 3),
            "bc": round(bc, 3),
        },
    )


def classify_run_pattern(values: Sequence[float] | np.ndarray) -> PatternResult:
    """Classify a single run's ordered non-excluded total_ms latency sequence."""
    arr = np.asarray(values, dtype=float) if values is not None else np.array([], dtype=float)
    y = arr[np.isfinite(arr)]
    n = int(y.size)
    if n < 10:
        return PatternResult(
            code="insufficient_data",
            label="Insufficient Data",
            severity="info",
            short_metric=f"n={n}",
            tooltip=f"Need at least 10 valid samples for waveform pattern analysis (currently n={n}).",
            details={"n": n},
        )

    r1 = _lag1_autocorr(y)
    bc = _sarle_bc(y)

    # 1. Sawtooth phase drift (periodic ramp + wrap-around)
    if res := _detect_sawtooth_drift(y, r1):
        return res

    # 2. Sustained mid-run regime shift (single chronological step, evaluated before bimodal
    #    because a 50/50 step shift also has high Sarle BC)
    if res := _detect_regime_shift(y, r1, bc):
        return res

    # 3. Bimodal / phase-locked switching (high BC + distinct 2-cluster gap without step/wrap)
    if res := _detect_bimodal(y, r1, bc):
        return res

    # 4. Isolated stutter spikes returning to baseline on the next shot
    if res := _detect_spikes(y, r1, bc):
        return res

    # 5. Default: Stable
    med = float(np.median(y))
    mad_sig = mad_sigma(y)
    iqr = float(np.percentile(y, 75) - np.percentile(y, 25))
    return PatternResult(
        code="stable",
        label="Stable",
        severity="ok",
        short_metric="",
        tooltip=(
            f"Stable waveform (n={n}): median {med:.2f} ms, MAD σ = {mad_sig:.2f} ms, "
            f"IQR = {iqr:.2f} ms, lag-1 r1 = {r1:+.2f}, Sarle BC = {bc:.3f}."
        ),
        details={
            "n": n,
            "median_ms": round(med, 2),
            "mad_sigma_ms": round(mad_sig, 2),
            "iqr_ms": round(iqr, 2),
            "r1": round(r1, 3),
            "bc": round(bc, 3),
        },
    )


def aggregate_case_patterns(run_results: Sequence[PatternResult]) -> PatternResult:
    """
    Aggregate per-run PatternResults into a test-case summary without concatenating across run boundaries.
    """
    valid = [r for r in run_results if r.code != "insufficient_data"]
    if not valid:
        return PatternResult(
            code="insufficient_data",
            label="Insufficient Data",
            severity="info",
            short_metric="",
            tooltip="Need at least one run with ≥ 10 valid samples for waveform pattern classification.",
            details={"evaluated_runs": 0},
        )

    m = len(valid)
    by_code: dict[str, list[PatternResult]] = {}
    for res in valid:
        by_code.setdefault(res.code, []).append(res)

    def _is_majority(code: str) -> bool:
        cnt = len(by_code.get(code, []))
        return cnt >= 2 or cnt >= (0.5 * m)

    breakdown = ", ".join(
        f"{len(items)}/{m} {items[0].label}"
        for _, items in sorted(by_code.items(), key=lambda kv: -len(kv[1]))
    )

    if _is_majority("sawtooth_drift"):
        hits = by_code["sawtooth_drift"]
        amps = [float(h.details["wrap_amplitude_ms"]) for h in hits if "wrap_amplitude_ms" in h.details]
        periods = [float(h.details["beat_period_shots"]) for h in hits if "beat_period_shots" in h.details]
        med_amp = float(np.median(amps)) if amps else 0.0
        med_per = float(np.median(periods)) if periods else 0.0
        return PatternResult(
            code="sawtooth_drift",
            label="Phase Drift",
            severity="warn",
            short_metric=f"~{med_amp:.1f} ms wrap" if med_amp > 0 else f"{len(hits)}/{m} runs",
            tooltip=(
                f"Phase Drift detected in {len(hits)}/{m} runs "
                f"(median wrap ~{med_amp:.1f} ms, beat period ~{med_per:.1f} shots). "
                f"Per-run breakdown: {breakdown}."
            ),
            details={
                "matching_runs": len(hits),
                "evaluated_runs": m,
                "wrap_amplitude_ms": round(med_amp, 2),
                "beat_period_shots": round(med_per, 1),
            },
        )

    if _is_majority("bimodal"):
        hits = by_code["bimodal"]
        gaps = [float(h.details["gap_ms"]) for h in hits if "gap_ms" in h.details]
        med_gap = float(np.median(gaps)) if gaps else 0.0
        return PatternResult(
            code="bimodal",
            label="Bimodal / Phase-Locked",
            severity="info",
            short_metric=f"Δ {med_gap:.1f} ms" if med_gap > 0 else f"{len(hits)}/{m} runs",
            tooltip=(
                f"Bimodal / Phase-Locked detected in {len(hits)}/{m} runs "
                f"(median cluster gap ~{med_gap:.1f} ms). Per-run breakdown: {breakdown}."
            ),
            details={"matching_runs": len(hits), "evaluated_runs": m, "gap_ms": round(med_gap, 2)},
        )

    if _is_majority("regime_shift"):
        hits = by_code["regime_shift"]
        shifts = [float(h.details["shift_ms"]) for h in hits if "shift_ms" in h.details]
        med_shift = float(np.median(shifts)) if shifts else 0.0
        return PatternResult(
            code="regime_shift",
            label="Regime Shift",
            severity="warn",
            short_metric=f"{med_shift:+.1f} ms shift" if shifts else f"{len(hits)}/{m} runs",
            tooltip=(
                f"Regime Shift detected in {len(hits)}/{m} runs "
                f"(median step {med_shift:+.1f} ms). Per-run breakdown: {breakdown}."
            ),
            details={"matching_runs": len(hits), "evaluated_runs": m, "shift_ms": round(med_shift, 2)},
        )

    if _is_majority("spikes"):
        hits = by_code["spikes"]
        total_spikes = sum(int(h.details.get("spike_count", 1)) for h in hits)
        return PatternResult(
            code="spikes",
            label="Spikes / Stutter",
            severity="warn",
            short_metric=f"{total_spikes} spike{'s' if total_spikes != 1 else ''}",
            tooltip=(
                f"Spikes / Stutter detected in {len(hits)}/{m} runs ({total_spikes} total isolated spikes). "
                f"Per-run breakdown: {breakdown}."
            ),
            details={"matching_runs": len(hits), "evaluated_runs": m, "spike_count": total_spikes},
        )

    stable_cnt = len(by_code.get("stable", []))
    return PatternResult(
        code="stable",
        label="Stable",
        severity="ok",
        short_metric="",
        tooltip=f"Case waveform is Stable ({stable_cnt}/{m} runs stable). Per-run breakdown: {breakdown}.",
        details={"stable_runs": stable_cnt, "evaluated_runs": m},
    )
