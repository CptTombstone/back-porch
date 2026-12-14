from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
from scipy.stats import gmean, kruskal, mannwhitneyu, spearmanr


def _safe_kruskal(arrays: list[np.ndarray]) -> tuple[float | None, float | None]:
    if len(arrays) < 2:
        return None, None
    try:
        h_stat, p_val = kruskal(*arrays)
        if np.isfinite(p_val):
            return float(h_stat), float(p_val)
    except ValueError:
        pass
    return None, None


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
    return {
        "count": int(arr.size),
        "geomean": float(gmean(pos)) if pos.size > 0 else float(np.mean(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "stddev": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "p95": float(np.percentile(arr, 95)),
    }


def _check_low_sample_guardrail(
    run_medians: list[dict[str, Any]],
    omnibus_p: float | None,
) -> dict[str, Any] | None:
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
    n = len(run_medians)
    if n < 3:
        return None

    sig_pairs = [p for p in pairwise if p.get("significant")]
    if not sig_pairs:
        return None

    min_outlier_links = max(2, math.ceil((n - 1) / 2))
    for candidate in run_medians:
        cid = candidate["id"]
        cand_sig = [p for p in sig_pairs if p["run_a_id"] == cid or p["run_b_id"] == cid]
        other_sig = [p for p in sig_pairs if p["run_a_id"] != cid and p["run_b_id"] != cid]
        if not other_sig and len(cand_sig) >= min_outlier_links:
            others_med = float(np.median([r["median"] for r in run_medians if r["id"] != cid]))
            diff = candidate["median"] - others_med
            return {
                "kind": "single_outlier",
                "badge": "Single Outlier Run",
                "summary": (
                    f"Only '{candidate['title']}' ({candidate['median']:.2f} ms, "
                    f"{diff:+.2f} ms vs others) differs significantly — remaining {n - 1} runs are consistent."
                ),
                "advice": "Inspect sensor placement or frame-time telemetry for this run, or replace it.",
            }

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

    if n >= 4:
        sorted_runs = sorted(run_medians, key=lambda r: r["median"])
        vals = np.array([r["median"] for r in sorted_runs], dtype=float)
        total_ss = float(np.sum((vals - np.mean(vals)) ** 2))

        if total_ss > 0:
            best_split = min(
                range(2, n - 1),
                key=lambda i: float(
                    np.sum((vals[:i] - np.mean(vals[:i])) ** 2)
                    + np.sum((vals[i:] - np.mean(vals[i:])) ** 2)
                ),
                default=None,
            )
            if best_split is not None:
                low_vals, high_vals = vals[:best_split], vals[best_split:]
                within = float(
                    np.sum((low_vals - np.mean(low_vals)) ** 2)
                    + np.sum((high_vals - np.mean(high_vals)) ** 2)
                )
                r_squared = 1.0 - (within / total_ss)
                low_mean, high_mean = float(np.mean(low_vals)), float(np.mean(high_vals))
                separation = high_mean - low_mean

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
                            "verify with frame-time telemetry before assuming it's noise."
                        ),
                    }

    return {
        "kind": "general_variance",
        "badge": "Unstructured Variance",
        "summary": f"Run medians span {spread:.2f} ms without a single outlier or clean two-state split.",
        "advice": "Check frame-time telemetry for unstable pacing or background interference.",
    }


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


def detect_total_latency_outliers(values: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Evaluate IQR + 3σ MAD outlier fences on total latency values."""
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n < 4:
        empty = np.zeros(n, dtype=bool)
        med = float(np.median(arr)) if n > 0 else None
        return {
            "median": med,
            "q1": None,
            "q3": None,
            "iqr": None,
            "upper_fence": None,
            "lower_fence": None,
            "mad_sigma": None,
            "mad_thresh": None,
            "high_iqr_mask": empty,
            "low_iqr_mask": empty,
            "robust_mask": empty,
            "outlier_mask": empty,
            "count": 0,
        }

    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    iqr = float(q3 - q1)
    eff_iqr = max(iqr, 1.5)
    upper_fence = float(q3 + 1.5 * eff_iqr)
    lower_fence = float(q1 - 1.5 * eff_iqr)
    sigma = mad_sigma(arr)
    mad_thresh = max(3.0 * sigma, 3.0) if sigma > 0 else float("inf")

    high_iqr = arr > upper_fence
    low_iqr = arr < lower_fence
    robust = (np.abs(arr - float(med)) > mad_thresh) if sigma > 0 else np.zeros(n, dtype=bool)
    combined = high_iqr | low_iqr | robust
    return {
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": iqr,
        "upper_fence": upper_fence,
        "lower_fence": lower_fence,
        "mad_sigma": sigma,
        "mad_thresh": mad_thresh,
        "high_iqr_mask": high_iqr,
        "low_iqr_mask": low_iqr,
        "robust_mask": robust,
        "outlier_mask": combined,
        "count": int(np.sum(combined)),
    }


def count_total_latency_outliers(values: Sequence[float] | np.ndarray) -> int:
    """Count total-latency outliers using the shared IQR + 3σ MAD criteria."""
    return int(detect_total_latency_outliers(values)["count"])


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
) -> dict[str, Any]:
    """Run capture-level diagnostics over latency samples (OSLTT or PresentMon) and frame-time telemetry."""
    all_shots = sorted(measurements, key=_sample_idx)
    active = [m for m in all_shots if not m.get("is_excluded")]

    flags: list[str] = []
    outlier_shot_ids: list[int] = []

    if is_hardware:
        shot_numbers = [_sample_idx(m) for m in all_shots]
        if len(shot_numbers) != len(set(shot_numbers)):
            flags.append("Duplicate shot numbers in capture")
        elif any(shot_numbers[i] <= shot_numbers[i - 1] for i in range(1, len(shot_numbers))):
            flags.append("Non-monotonic shot numbering")

    # PresentMon composition & shader stutter checks (even if sample count is small)
    if frame_time:
        pmode = str(frame_time.get("present_mode") or "")
        if pmode and "composed" in pmode.lower() and "independent" not in pmode.lower() and "hardware" not in pmode.lower():
            flags.append(f"DWM Composition active ({pmode})")
        pso_cnt = frame_time.get("pso_compile_count")
        if pso_cnt and int(pso_cnt) > 0:
            flags.append(f"{int(pso_cnt)} shader PSO compile(s) during capture")

    if len(active) < 4:
        return {
            "flags": flags,
            "outlier_shot_ids": outlier_shot_ids,
            "outlier_reasons": {},
            "upper_fence_ms": None,
            "lower_fence_ms": None,
            "median_ms": float(np.median([_sample_latency(m) for m in active])) if active else None,
            "mad_sigma_ms": None,
            "skew_gap_pct": None,
        }

    totals = np.asarray([_sample_latency(m) for m in active], dtype=float)
    out_info = detect_total_latency_outliers(totals)
    median = float(out_info["median"])
    iqr = float(out_info["iqr"])
    upper_fence = float(out_info["upper_fence"])
    lower_fence = float(out_info["lower_fence"])
    sigma = float(out_info["mad_sigma"])
    mad_thresh = float(out_info["mad_thresh"])
    high_iqr_mask = out_info["high_iqr_mask"]
    low_iqr_mask = out_info["low_iqr_mask"]
    robust_mask = out_info["robust_mask"]

    pos_totals = totals[totals > 0]
    geom = float(gmean(pos_totals)) if pos_totals.size > 0 else float(np.mean(totals))
    skew_gap_pct = float((geom - median) / median * 100.0) if median > 0 else 0.0

    clicks = np.asarray([float(m.get("click_time_ms") or 0.0) for m in active], dtype=float) if is_hardware else None
    procs = np.asarray([float(m.get("processing_latency_ms") or 0.0) for m in active], dtype=float) if is_hardware else None
    disps = np.asarray([float(m.get("display_latency_ms") or 0.0) for m in active], dtype=float) if is_hardware else None
    click_med = float(np.median(clicks)) if clicks is not None else 0.0
    click_sigma = mad_sigma(clicks) if clicks is not None else 0.0

    outlier_reasons: dict[int, str] = {}
    all_high_fence = True
    for idx, m in enumerate(active):
        val = float(totals[idx])
        is_high_iqr = bool(high_iqr_mask[idx])
        is_low_iqr = bool(low_iqr_mask[idx])
        is_robust_outlier = bool(robust_mask[idx])
        is_click_outlier = False
        bad_component = val <= 0
        clk = prc = dsp = 0.0

        if is_hardware and clicks is not None and procs is not None and disps is not None:
            clk, prc, dsp = float(clicks[idx]), float(procs[idx]), float(disps[idx])
            # Only flag genuine HID stalls (>= 2.0 ms deviation), never sub-millisecond USB microframe jitter
            is_click_outlier = clk < 0 or abs(clk - click_med) > max(2.0, 5.0 * click_sigma)
            bad_component = bad_component or (
                dsp <= 0
                or prc < 0
                or (clk > 0 and prc > 0 and dsp > 0 and val < max(clk, prc, dsp) * 0.9)
            )

        reasons: list[str] = []
        if is_high_iqr:
            reasons.append(f"Total {val:.2f} ms > IQR upper fence ({upper_fence:.2f} ms)")
        elif is_low_iqr:
            reasons.append(f"Total {val:.2f} ms < IQR lower fence ({lower_fence:.2f} ms)")
        if is_robust_outlier:
            reasons.append(
                f"Total {val:.2f} ms deviates > 3σ MAD from median {median:.2f} ms (|Δ|={abs(val - median):.2f} > {mad_thresh:.2f} ms)"
            )
        if is_click_outlier:
            reasons.append(f"HID click stall ({clk:.2f} ms vs median {click_med:.2f} ms)")
        if bad_component:
            reasons.append(f"Invalid latency component (total={val:.2f} ms, display={dsp:.2f} ms)")

        if reasons:
            if not is_high_iqr:
                all_high_fence = False
            row_id = m.get("sample_row_id") if m.get("sample_row_id") is not None else m.get("id")
            if row_id is not None:
                rid_int = int(row_id)
                outlier_shot_ids.append(rid_int)
                outlier_reasons[rid_int] = "; ".join(reasons)

    if outlier_shot_ids:
        noun = "outlier/anomalous sample" if len(outlier_shot_ids) == 1 else "outlier/anomalous samples"
        suffix = f" (>{upper_fence:.1f} ms)" if all_high_fence else ""
        flags.append(f"{len(outlier_shot_ids)} {noun}{suffix}")

    if is_hardware and disps is not None and (np.any(disps <= 0) or np.any(totals <= 0)):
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
        "outlier_shot_ids": outlier_shot_ids,
        "outlier_reasons": outlier_reasons,
        "upper_fence_ms": upper_fence,
        "lower_fence_ms": lower_fence,
        "median_ms": float(median),
        "mad_sigma_ms": float(sigma),
        "skew_gap_pct": skew_gap_pct,
    }


def compute_project_omnibus(
    case_groups: list[dict[str, Any]],
    target_runs_per_case: int = 3,
) -> dict[str, Any]:
    shot_arrays = [np.asarray(g["shots"], dtype=float) for g in case_groups if len(g.get("shots", [])) >= 2]
    run_median_arrays = [
        np.asarray(g["run_medians"], dtype=float) for g in case_groups if len(g.get("run_medians", [])) >= 2
    ]

    shot_h, shot_p = _safe_kruskal(shot_arrays)
    run_h, run_p = _safe_kruskal(run_median_arrays)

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
                "Sample-level p < 0.05, but run-level medians are not significant (p >= 0.05) — "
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
    valid_runs: list[tuple[dict[str, Any], np.ndarray]] = []
    for r in runs:
        vals = [
            _sample_latency(m)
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

    _, omnibus_p = _safe_kruskal([arr for _, arr in valid_runs])

    raw_pairs: list[dict[str, Any]] = []
    for i, (r_a, arr_a) in enumerate(valid_runs):
        med_a = float(np.median(arr_a))
        for r_b, arr_b in valid_runs[i + 1 :]:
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

    m = len(raw_pairs)
    running_max = 0.0
    for rank, idx in enumerate(sorted(range(m), key=lambda k: raw_pairs[k]["p_raw"])):
        running_max = max(running_max, min(1.0, raw_pairs[idx]["p_raw"] * (m - rank)))
        raw_pairs[idx]["p_adj"] = running_max
        raw_pairs[idx]["significant"] = running_max < 0.05

    is_consistent = (omnibus_p is None or omnibus_p >= 0.05) and not any(
        p["significant"] for p in raw_pairs
    )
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
