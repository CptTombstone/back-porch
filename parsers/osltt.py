import csv
import hashlib
import io
import re
from pathlib import Path
from typing import Any


def _normalize_header(name: str) -> str:
    return re.sub(r"\s+", "", name.strip().lower())


def _infer_trigger_mode(filename: str) -> str | None:
    upper = filename.upper()
    for mode in ("LIGHT", "AUDIO", "ELECTRICAL", "GPIO"):
        if mode in upper:
            return mode
    return None


def parse_osltt_csv(content: bytes, filename: str) -> dict[str, Any]:
    file_hash = hashlib.sha256(content).hexdigest()
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))

    if not reader.fieldnames:
        raise ValueError("CSV file is empty or missing headers.")

    col_map = {_normalize_header(h): h for h in reader.fieldnames}

    required = {
        "shot": "shotnumber",
        "click": "clicktime(ms)",
        "proc": "processinglatency(ms)",
        "disp": "displaylatency(ms)",
        "total": "totalsysteminputlag(ms)",
    }
    missing = [key for key, norm in required.items() if norm not in col_map]
    if missing:
        raise ValueError(f"Missing expected OSLTT columns: {missing}. Found: {reader.fieldnames}")

    measurements = []
    for row in reader:
        shot_raw = row[col_map[required["shot"]]]
        if not shot_raw:
            continue
        shot_str = shot_raw.strip()
        if not shot_str:
            continue
        try:
            shot_number = int(shot_str)
        except ValueError:
            # Skip OSLTT footer/summary rows like AVERAGE, MINIMUM, MAXIMUM
            continue

        measurements.append(
            {
                "shot_number": shot_number,
                "click_time_ms": float(row[col_map[required["click"]]]),
                "processing_latency_ms": float(row[col_map[required["proc"]]]),
                "display_latency_ms": float(row[col_map[required["disp"]]]),
                "total_system_input_lag_ms": float(row[col_map[required["total"]]]),
                "is_excluded": 0,
            }
        )

    if not measurements:
        raise ValueError("No measurement rows found in CSV.")

    return {
        "file_name": filename,
        "file_hash": file_hash,
        "trigger_mode": _infer_trigger_mode(filename),
        "measurements": measurements,
    }


if __name__ == "__main__":
    import sys
    from scipy.stats import gmean
    import numpy as np

    if len(sys.argv) < 2:
        print("Usage: python parsers/osltt.py <path_to_osltt.csv>")
        sys.exit(1)

    path = Path(sys.argv[1])
    parsed = parse_osltt_csv(path.read_bytes(), path.name)
    totals = [m["total_system_input_lag_ms"] for m in parsed["measurements"]]
    print(f"File: {parsed['file_name']} | Shots: {len(totals)} | Trigger: {parsed['trigger_mode']}")
    print(f"Geomean: {gmean(totals):.3f} ms | StdDev: {np.std(totals, ddof=1):.3f} ms")