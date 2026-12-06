from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import gmean, kruskal, mannwhitneyu, spearmanr


def compute_latency_stats(values: list[float]) -> dict[str, Any]:
    """Compute count, geomean, mean, median, min, max, stddev, and p95 for finite latency values."""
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
            "p95": None,
        }

    pos = arr[arr > 0]
    geomean_val = float(gmean(pos)) if pos.size > 0 else float(np.mean(arr))
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    stddev_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    p95_val = float(np.percentile(arr, 95))

    return {
        "count": int(arr.size),
        "geomean": geomean_val,
        "mean": mean_val,
        "median": median_val,
        "min": min_val,
        "max": max_val,
        "stddev": stddev_val,
        "p95": p95_val,
    }


def _check_low_sample_guardrail(
    run_medians: list[dict[str, Any]],
    omnibus_p: float | None,
) -> dict[str, Any] | None:
    """Warn when runs appear consistent but n is too small to rule out bimodal phase-locking."""
    n = len(run_medians)
    if n < 2 or n >= 4:
        return None

    meds = [r["median"] for r in run_medians]
    spread = float(max(meds) - min(meds))
    miss_pct = (0.5 ** (n - 1)) * 100.0
    borderline = spread >= 2.5 or (omnibus_p is not None and omnibus_p < 0.20)

    if borderline:
        p_txt = f"{omnibus_p:.4f}" if omnibus_p is not None else "n/a"
        return {
            "kind": "low_sample_borderline",
            "severity": "info",
            "badge": f"Low Sample · Borderline Spread (n={n})",
            "summary": (
                f"Runs pass KW (p = {p_txt}), but medians span {spread:.1f} ms and "
                f"n={n} still has a {miss_pct:.0f}% chance of missing a 50/50 bimodal split."
            ),
            "advice": (
                "Add 2–3 more runs (toggling capture/scaling off and on between runs) "
                "to confirm this isn't a lucky phase streak."
            ),
        }

    return {
        "kind": "low_sample",
        "severity": "info",
        "badge": f"Low Sample Size (n={n})",
        "summary": (
            f"Runs agree so far, but n={n} has a {miss_pct:.0f}% chance of "
            f"missing an intermittent 50/50 phase-locked state."
        ),
        "advice": "For capture/FG tests, 5–6 runs provide much stronger confidence.",
    }


def _classify_run_variance(
    run_medians: list[dict[str, Any]],
    pairwise: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Classify why runs disagree when omnibus KW p < 0.05.

    run_medians: list of {"id": int, "title": str, "median": float} in chronological order.
    """
    n = len(run_medians)
    if n < 3:
        return None

    sig_pairs = [p for p in pairwise if p.get("significant")]
    if not sig_pairs:
        return None

    # 1. Check for a Single Outlier Run:
    #    The candidate must account for ALL significant pairs AND differ significantly
    #    from at least half of the other runs (minimum 2, so 3-run gradients aren't mislabeled).
    min_outlier_links = max(2, math.ceil((n - 1) / 2))
    for candidate in run_medians:
        cid = candidate["id"]
        cand_sig = [
            p for p in sig_pairs if p["run_a_id"] == cid or p["run_b_id"] == cid
        ]
        other_sig = [
            p for p in sig_pairs if p["run_a_id"] != cid and p["run_b_id"] != cid
        ]
        if not other_sig and len(cand_sig) >= min_outlier_links:
            others_med = float(
                np.median([r["median"] for r in run_medians if r["id"] != cid])
            )
            diff = candidate["median"] - others_med
            return {
                "kind": "single_outlier",
                "badge": "Single Outlier Run",
                "summary": (
                    f"Only '{candidate['title']}' ({candidate['median']:.2f} ms, "
                    f"{diff:+.2f} ms vs others) differs significantly — remaining {n - 1} runs are consistent."
                ),
                "advice": "Inspect sensor placement or CapFrameX telemetry for this run, or replace it.",
            }

    # 2. Check for Chronological Drift (n >= 4)
    ordered_meds = np.array([r["median"] for r in run_medians], dtype=float)
    spread = float(np.max(ordered_meds) - np.min(ordered_meds))
    if n >= 4 and spread >= 3.0:
        rho, _ = spearmanr(np.arange(n), ordered_meds)
        if not np.isnan(rho) and abs(rho) >= 0.85:
            direction = "upward" if rho > 0 else "downward"
            delta = float(ordered_meds[-1] - ordered_meds[0])
            return {
                "kind": "chronological_drift",
                "badge": "Chronological Drift",
                "summary": (
                    f"Latency drifted {direction} across runs ({delta:+.2f} ms from first to last, "
                    f"Spearman ρ = {rho:+.2f})."
                ),
                "advice": "Check GPU/CPU temperatures, clocks, or background processes between runs.",
            }

    # 3. Check for Multi-State / Phase-Locking (exact 1D 2-cluster split)
    if n >= 4:
        sorted_runs = sorted(run_medians, key=lambda r: r["median"])
        vals = np.array([r["median"] for r in sorted_runs], dtype=float)
        total_ss = float(np.sum((vals - np.mean(vals)) ** 2))

        if total_ss > 0:
            best_split = None
            best_within = float("inf")
            for i in range(2, n - 1):  # require >= 2 runs in each state
                low, high = vals[:i], vals[i:]
                within = float(
                    np.sum((low - np.mean(low)) ** 2)
                    + np.sum((high - np.mean(high)) ** 2)
                )
                if within < best_within:
                    best_within = within
                    best_split = i

            if best_split is not None:
                r_squared = 1.0 - (best_within / total_ss)
                low_vals = vals[:best_split]
                high_vals = vals[best_split:]
                low_mean = float(np.mean(low_vals))
                high_mean = float(np.mean(high_vals))
                separation = high_mean - low_mean

                # Verify runs within each cluster don't significantly disagree
                low_ids = {r["id"] for r in sorted_runs[:best_split]}
                high_ids = {r["id"] for r in sorted_runs[best_split:]}
                within_cluster_sig = any(
                    (p["run_a_id"] in low_ids and p["run_b_id"] in low_ids)
                    or (p["run_a_id"] in high_ids and p["run_b_id"] in high_ids)
                    for p in sig_pairs
                )

                if r_squared >= 0.88 and separation >= 4.0 and not within_cluster_sig:
                    return {
                        "kind": "multi_state",
                        "badge": "Possible Bimodal / Multi-State Split",
                        "summary": (
                            f"Runs separate into 2 internally consistent tiers: "
                            f"~{low_mean:.1f} ms ({len(low_vals)} runs) vs "
                            f"~{high_mean:.1f} ms ({len(high_vals)} runs) · "
                            f"Δ {separation:.1f} ms (R² = {r_squared:.2f})."
                        ),
                        "advice": (
                            "Could indicate phase-locking, queue-depth shifts, or an uncontrolled variable — "
                            "verify with CapFrameX telemetry before assuming it's noise."
                        ),
                    }

    return {
        "kind": "general_variance",
        "badge": "Unstructured Variance",
        "summary": f"Run medians span {spread:.2f} ms without a single outlier or clean two-state split.",
        "advice": "Check CapFrameX telemetry for unstable frametimes or background interference.",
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
    all_high_fence = True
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
            if not is_fence_outlier:
                all_high_fence = False
            if "id" in m:
                outlier_shot_ids.append(m["id"])

    if outlier_shot_ids:
        noun = "outlier/anomalous shot" if len(outlier_shot_ids) == 1 else "outlier/anomalous shots"
        if all_high_fence:
            flags.append(f"{len(outlier_shot_ids)} {noun} (>{upper_fence:.1f} ms)")
        else:
            flags.append(f"{len(outlier_shot_ids)} {noun}")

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

    # 7. CapFrameX vs. OSLTT sanity check
    if perf_capture:
        disp_ms = perf_capture.get("avg_ms_between_display_change") or perf_capture.get("avg_ms_between_presents")
        pc_lat = perf_capture.get("avg_pc_latency_ms")

        if disp_ms and float(disp_ms) > 0:
            cfx_fps = 1000.0 / float(disp_ms)
            cap_fps = test_case.get("tested_framerate_cap") if test_case else None
            fg_tech = (test_case.get("fg_technology") or "").upper() if test_case else ""

            if cap_fps and float(cap_fps) > 0:
                base_fps = float(cap_fps)
                mult = float(test_case.get("fg_multiplier") or 1.0) if test_case else 1.0
                if "LSFG" in fg_tech and mult > 1.0:
                    # CapFrameX may capture either the base game or Lossless Scaling's output swapchain
                    candidates = [base_fps, base_fps * mult]
                    if all(abs(cfx_fps - target) / max(target, 1.0) > 0.25 for target in candidates):
                        flags.append(
                            f"CapFrameX FPS ({cfx_fps:.0f}) vs expected ({base_fps:.0f} base / {base_fps * mult:.0f} FG)"
                        )
                else:
                    expected_fps = base_fps * mult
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

    below_target = sum(1 for g in case_groups if g["run_count"] < target_runs_per_case)
    advisory: str | None = None

    if shot_p is not None and shot_p < 0.05 and (run_p is None or run_p >= 0.05):
        if below_target > 0:
            advisory = (
                f"{below_target} case(s) below target ({target_runs_per_case} runs) — "
                f"run-level KW is underpowered; collect remaining runs to confirm."
            )
        else:
            advisory = (
                "Shot-level p < 0.05, but run-level medians are not significant (p >= 0.05) — "
                "run-to-run variance is high; check individual run consistency."
            )
    elif below_target > 0:
        advisory = f"{below_target} measured case(s) still below target ({target_runs_per_case} runs)."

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
            "pattern": None,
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

    pattern = None
    run_medians = [
        {"id": r["id"], "title": r["title"], "median": float(np.median(arr))}
        for r, arr in valid_runs
    ]

    if not is_consistent:
        pattern = _classify_run_variance(run_medians, raw_pairs)
        if pattern:
            pattern["severity"] = "warning"
    else:
        pattern = _check_low_sample_guardrail(run_medians, omnibus_p)

    return {
        "run_count": len(valid_runs),
        "omnibus_p": omnibus_p,
        "is_consistent": is_consistent,
        "pairwise": raw_pairs,
        "pattern": pattern,
    }
