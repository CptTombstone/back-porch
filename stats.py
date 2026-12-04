from typing import Any

import numpy as np
from scipy.stats import gmean


def compute_latency_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "geomean": None,
            "mean": None,
            "median": None,
            "stddev": None,
            "variance": None,
            "min": None,
            "max": None,
            "p95": None,
        }

    arr = np.asarray(values, dtype=float)
    positive = arr[arr > 0]
    ddof = 1 if arr.size > 1 else 0

    return {
        "count": int(arr.size),
        "geomean": float(gmean(positive)) if positive.size > 0 else None,
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "stddev": float(np.std(arr, ddof=ddof)),
        "variance": float(np.var(arr, ddof=ddof)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def detect_run_anomalies(
    run_geomeans: dict[int, float | None], threshold_pct: float = 5.0
) -> dict[int, bool]:
    """Flag runs whose geomean deviates by more than `threshold_pct` from the median run."""
    valid = {rid: val for rid, val in run_geomeans.items() if val is not None}
    if len(valid) < 2:
        return {rid: False for rid in run_geomeans}

    median_val = float(np.median(list(valid.values())))
    flags: dict[int, bool] = {}
    for rid, val in run_geomeans.items():
        if val is None or median_val == 0:
            flags[rid] = False
        else:
            pct_diff = abs(val - median_val) / median_val * 100.0
            flags[rid] = pct_diff > threshold_pct
    return flags