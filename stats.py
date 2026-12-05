from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import gmean
from scipy.stats import gmean, kruskal, mannwhitneyu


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

def compute_project_omnibus(
    case_groups: list[dict[str, Any]],
    target_runs_per_case: int = 3,
) -> dict[str, Any]:
    """
    Compute project-wide Kruskal-Wallis p-values:
      - shot_level: across all valid shots per test case
      - run_level: across per-run medians per test case (accounts for run-to-run variance)
    """
    shot_arrays = [
        np.asarray(g["shots"], dtype=float)
        for g in case_groups
        if len(g.get("shots", [])) >= 2
    ]
    run_median_arrays = [
        np.asarray(g["run_medians"], dtype=float)
        for g in case_groups
        if len(g.get("run_medians", [])) >= 2
    ]

    shot_p: float | None = None
    shot_h: float | None = None
    if len(shot_arrays) >= 2:
        try:
            h_stat, p_val = kruskal(*shot_arrays)
            if np.isfinite(p_val):
                shot_h = float(h_stat)
                shot_p = float(p_val)
        except ValueError:
            pass

    run_p: float | None = None
    run_h: float | None = None
    if len(run_median_arrays) >= 2:
        try:
            h_stat, p_val = kruskal(*run_median_arrays)
            if np.isfinite(p_val):
                run_h = float(h_stat)
                run_p = float(p_val)
        except ValueError:
            pass

    under_target = sum(1 for g in case_groups if g.get("run_count", 0) < target_runs_per_case)
    advisory: str | None = None
    if len(shot_arrays) < 2:
        advisory = "Need at least 2 test cases with data to compute project-wide significance."
    elif run_p is not None and run_p >= 0.05 and shot_p is not None and shot_p < 0.05:
        advisory = (
            "Shot-level p < 0.05, but run-level medians are not yet significant (p >= 0.05) — "
            "run-to-run variance is high; consider collecting additional runs."
        )
    elif shot_p is not None and shot_p >= 0.05:
        if under_target > 0:
            advisory = (
                f"Not yet significant at α = 0.05 ({under_target} case(s) still below "
                f"{target_runs_per_case} runs). Collect more runs before concluding."
            )
        else:
            advisory = (
                "Not significant at α = 0.05 — configurations are very close relative to noise; "
                "more runs per case are needed to resolve small differences."
            )
    elif under_target > 0:
        advisory = f"{under_target} measured case(s) still below target ({target_runs_per_case} runs)."

    return {
        "cases_with_data": len(shot_arrays),
        "cases_with_multi_runs": len(run_median_arrays),
        "shot_level": {"h_stat": shot_h, "p_value": shot_p},
        "run_level": {"h_stat": run_h, "p_value": run_p},
        "advisory": advisory,
    }


def compute_run_consistency(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Evaluate run-to-run consistency within a single test case:
      - Omnibus Kruskal-Wallis across runs
      - Pairwise Mann-Whitney U (two-sided) with Holm-Bonferroni adjustment
    """
    valid_runs: list[tuple[dict[str, Any], np.ndarray]] = []
    for r in runs:
        vals = [
            float(m["total_system_input_lag_ms"])
            for m in r.get("measurements", [])
            if not m.get("is_excluded")
        ]
        if len(vals) >= 2:
            valid_runs.append((r, np.asarray(vals, dtype=float)))

    if len(valid_runs) < 2:
        return {
            "run_count": len(valid_runs),
            "omnibus_p": None,
            "is_consistent": True,
            "pairwise": [],
        }

    omnibus_p: float | None = None
    try:
        _, p_val = kruskal(*(arr for _, arr in valid_runs))
        if np.isfinite(p_val):
            omnibus_p = float(p_val)
    except ValueError:
        pass

    raw_pairs: list[dict[str, Any]] = []
    for i in range(len(valid_runs)):
        r_a, arr_a = valid_runs[i]
        med_a = float(np.median(arr_a))
        for j in range(i + 1, len(valid_runs)):
            r_b, arr_b = valid_runs[j]
            med_b = float(np.median(arr_b))
            try:
                _, p_raw = mannwhitneyu(arr_a, arr_b, alternative="two-sided")
                p_raw_val = float(p_raw) if np.isfinite(p_raw) else 1.0
            except ValueError:
                p_raw_val = 1.0

            raw_pairs.append(
                {
                    "run_a_id": r_a["id"],
                    "run_b_id": r_b["id"],
                    "run_a_title": r_a["title"],
                    "run_b_title": r_b["title"],
                    "median_diff_ms": med_b - med_a,
                    "p_raw": p_raw_val,
                }
            )

    # Holm-Bonferroni step-down adjustment
    m = len(raw_pairs)
    order = sorted(range(m), key=lambda k: raw_pairs[k]["p_raw"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, raw_pairs[idx]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        raw_pairs[idx]["p_adj"] = running_max
        raw_pairs[idx]["significant"] = running_max < 0.05

    is_consistent = (omnibus_p is None or omnibus_p >= 0.05) and not any(
        p["significant"] for p in raw_pairs
    )

    return {
        "run_count": len(valid_runs),
        "omnibus_p": omnibus_p,
        "is_consistent": is_consistent,
        "pairwise": raw_pairs,
    }