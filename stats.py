from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import gmean


def compute_latency_stats(values: list[float]) -> dict[str, Any]:
    """Compute count, geomean, median, stddev, and p95 for non-empty latency values."""
    if not values:
        return {
            "count": 0,
            "geomean": None,
            "median": None,
            "stddev": None,
            "p95": None,
        }

    arr = np.asarray(values, dtype=float)
    pos = arr[arr > 0]
    geomean_val = float(gmean(pos)) if pos.size > 0 else float(np.mean(arr))
    median_val = float(np.median(arr))
    stddev_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    p95_val = float(np.percentile(arr, 95))

    return {
        "count": int(arr.size),
        "geomean": geomean_val,
        "median": median_val,
        "stddev": stddev_val,
        "p95": p95_val,
    }


def _mad_sigma(arr: np.ndarray) -> float:
    if arr.size < 2:
        return 0.0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad > 0:
        return 1.4826 * mad
    return float(np.std(arr, ddof=1))


def analyze_run_shots(
    measurements: list[dict[str, Any]],
    perf_capture: dict[str, Any] | None = None,
    test_case: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run capture-level diagnostics over OSLTT shots and optional CapFrameX telemetry."""
    all_shots = sorted(measurements, key=lambda x: x.get("shot_number", 0))
    active = [m for m in all_shots if not m.get("is_excluded")]

    flags: list[str] = []
    outlier_shot_ids: list[int] = []
    upper_fence: float | None = None
    skew_gap_pct: float | None = None

    # 1. Shot numbering / sequence check across all imported rows
    shot_numbers = [int(m["shot_number"]) for m in all_shots if m.get("shot_number") is not None]
    if len(shot_numbers) != len(set(shot_numbers)):
        flags.append("Duplicate shot numbers in capture")
    elif any(shot_numbers[i] <= shot_numbers[i - 1] for i in range(1, len(shot_numbers))):
        flags.append("Non-monotonic shot numbering")

    if len(active) < 4:
        return {
            "flags": flags,
            "outlier_shot_ids": outlier_shot_ids,
            "upper_fence_ms": upper_fence,
            "skew_gap_pct": skew_gap_pct,
        }

    totals = np.asarray([float(m["total_system_input_lag_ms"]) for m in active], dtype=float)
    clicks = np.asarray([float(m.get("click_time_ms", 0.0)) for m in active], dtype=float)
    procs = np.asarray([float(m.get("processing_latency_ms", 0.0)) for m in active], dtype=float)
    disps = np.asarray([float(m.get("display_latency_ms", 0.0)) for m in active], dtype=float)

    q1, median, q3 = np.percentile(totals, [25, 50, 75])
    iqr = float(q3 - q1)
    upper_fence = float(q3 + 1.5 * iqr)

    pos_totals = totals[totals > 0]
    geom = float(gmean(pos_totals)) if pos_totals.size > 0 else float(np.mean(totals))
    skew_gap_pct = float((geom - median) / median * 100.0) if median > 0 else 0.0

    sigma = _mad_sigma(totals)
    click_med = float(np.median(clicks))
    click_sigma = _mad_sigma(clicks)

    # 2. Per-shot outliers & component anomalies
    for idx, m in enumerate(active):
        val = float(totals[idx])
        clk = float(clicks[idx])
        prc = float(procs[idx])
        dsp = float(disps[idx])

        is_fence_outlier = iqr > 0 and val > upper_fence
        is_robust_outlier = sigma > 0 and abs(val - median) > 3.0 * sigma
        is_click_outlier = (
            clk < 0
            or (click_sigma > 0 and abs(clk - click_med) > 3.5 * click_sigma)
        )
        bad_component = (
            dsp <= 0
            or prc < 0
            or val <= 0
            or (clk > 0 and prc > 0 and dsp > 0 and val < max(clk, prc, dsp) * 0.9)
        )

        if is_fence_outlier or is_robust_outlier or is_click_outlier or bad_component:
            if "id" in m:
                outlier_shot_ids.append(m["id"])

    if len(outlier_shot_ids) >= 2:
        flags.append(f"{len(outlier_shot_ids)} outlier/anomalous shots (>{upper_fence:.1f} ms)")
    elif len(outlier_shot_ids) == 1:
        flags.append(f"1 outlier/anomalous shot (>{upper_fence:.1f} ms)")

    if any(float(m.get("display_latency_ms", 1.0)) <= 0 or float(m.get("total_system_input_lag_ms", 1.0)) <= 0 for m in active):
        flags.append("Zero/negative display or total latency detected")

    # 3. Right-skew check
    if skew_gap_pct > 5.0:
        flags.append(f"Right-skewed (+{skew_gap_pct:.1f}% geomean vs median)")

    # 4. Shot-to-shot step jumps
    step_diffs = np.abs(np.diff(totals))
    large_steps = int(np.sum(step_diffs > max(8.0, 2.0 * iqr))) if step_diffs.size > 0 else 0
    if large_steps >= 2:
        flags.append(f"{large_steps} large shot-to-shot jumps")

    # 5. Bimodal / two-cluster regime check
    low_vals = totals[totals < median]
    high_vals = totals[totals > median]
    if low_vals.size >= 3 and high_vals.size >= 3:
        sep = float(np.median(high_vals) - np.median(low_vals))
        band_width = max(3.0, 0.25 * sep)
        mid_count = int(np.sum(np.abs(totals - median) <= band_width))
        if sep >= 10.0 and mid_count <= max(2, int(0.15 * len(totals))):
            flags.append(
                f"Bimodal distribution (~{float(np.median(low_vals)):.1f} ms vs ~{float(np.median(high_vals)):.1f} ms)"
            )

    # 6. Drift over shot sequence (last third vs first third)
    n = len(totals)
    k = max(2, n // 3)
    if n >= 6:
        first_mean = float(np.mean(totals[:k]))
        last_mean = float(np.mean(totals[-k:]))
        drift_diff = last_mean - first_mean
        if abs(drift_diff) > max(6.0, 0.20 * median):
            direction = "upward" if drift_diff > 0 else "downward"
            flags.append(f"Sequence drift ({direction} {drift_diff:+.1f} ms: {first_mean:.1f} -> {last_mean:.1f} ms)")

    # 7. CapFrameX vs. OSLTT sanity check (noting external FG tools like LSFG may not be captured on screen)
    if perf_capture:
        disp_ms = perf_capture.get("avg_ms_between_display_change") or perf_capture.get("avg_ms_between_presents")
        pc_lat = perf_capture.get("avg_pc_latency_ms")

        if disp_ms and float(disp_ms) > 0:
            cfx_fps = 1000.0 / float(disp_ms)
            cap_fps = test_case.get("tested_framerate_cap") if test_case else None
            fg_tech = (test_case.get("fg_technology") or "").upper() if test_case else ""

            if cap_fps and float(cap_fps) > 0:
                # Account for fixed multiplier when present
                mult = float(test_case.get("fg_multiplier") or 1.0) if test_case else 1.0
                expected_fps = float(cap_fps) * (mult if "LSFG" not in fg_tech else 1.0)
                if abs(cfx_fps - expected_fps) / max(expected_fps, 1.0) > 0.25:
                    note = " (external FG may bypass CapFrameX)" if fg_tech else ""
                    flags.append(
                        f"CapFrameX FPS ({cfx_fps:.0f}) vs cap ({expected_fps:.0f}){note}"
                    )

        if pc_lat and float(pc_lat) > 0 and float(pc_lat) > median * 1.15:
            flags.append(f"CapFrameX PC latency ({float(pc_lat):.1f} ms) exceeds OSLTT median ({median:.1f} ms)")

    return {
        "flags": flags,
        "outlier_shot_ids": outlier_shot_ids,
        "upper_fence_ms": upper_fence,
        "skew_gap_pct": skew_gap_pct,
    }