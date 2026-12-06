from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {
    "shot": "shotnumber",
    "click": "clicktime(ms)",
    "proc": "processinglatency(ms)",
    "disp": "displaylatency(ms)",
    "total": "totalsysteminputlag(ms)",
}


def _normalize_header(name: str) -> str:
    return re.sub(r"\s+", "", name.strip().lower())


def _infer_trigger_mode(filename: str) -> str | None:
    stem = Path(filename).stem.upper()
    # Prefer an explicit run-numbered trigger token (e.g. LIGHT-001) closest to the end
    numbered = re.findall(r"(?<![A-Z0-9])(LIGHT|AUDIO|ELECTRICAL|GPIO)[-_]?\d+", stem)
    if numbered:
        return numbered[-1]
    # Fallback: standalone trigger mode token (avoids matching substrings like FLIGHT/DYINGLIGHT)
    tokens = re.findall(r"(?<![A-Z0-9])(LIGHT|AUDIO|ELECTRICAL|GPIO)(?![A-Z0-9])", stem)
    if tokens:
        return tokens[-1]
    return None


def _decode_csv_bytes(content: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode OSLTT CSV file as text.")


def _parse_finite_float(raw: Any, field_label: str, shot_number: int, comma_decimal: bool) -> float:
    if raw is None:
        raise ValueError(f"Shot #{shot_number}: missing value for '{field_label}'.")
    s = str(raw).strip()
    if comma_decimal:
        s = s.replace(",", ".")
    try:
        val = float(s)
    except ValueError as exc:
        raise ValueError(f"Shot #{shot_number}: invalid number '{raw}' for '{field_label}'.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Shot #{shot_number}: non-finite value '{raw}' for '{field_label}'.")
    return val


def _extract_version_from_preamble(preamble_lines: list[str]) -> str | None:
    for line in preamble_lines:
        m = re.search(r"osltt\s*version\s*[,;:=\s]+([^,;\r\n]+)", line, re.IGNORECASE)
        if m:
            ver = m.group(1).strip().strip('"')
            if ver:
                return ver
    return None


def _locate_header_and_delimiter(lines: list[str]) -> tuple[int, str, dict[str, str]]:
    req_norms = set(REQUIRED_COLUMNS.values())
    scan_limit = min(len(lines), 25)
    for delimiter in (",", ";"):
        for idx in range(scan_limit):
            row = next(csv.reader([lines[idx]], delimiter=delimiter), [])
            col_map = {
                _normalize_header(h): h
                for h in row
                if h is not None and h.strip()
            }
            if req_norms.issubset(col_map.keys()):
                return idx, delimiter, col_map

    # No full match found — produce diagnostic error against first non-empty line
    first_non_empty = next((ln for ln in lines if ln.strip()), "")
    found = next(csv.reader([first_non_empty]), []) if first_non_empty else []
    found_norms = {_normalize_header(h) for h in found if h is not None and h.strip()}
    missing = [key for key, norm in REQUIRED_COLUMNS.items() if norm not in found_norms]
    raise ValueError(f"Missing expected OSLTT columns: {missing}. Found: {found}")


def parse_osltt_csv(content: bytes, filename: str) -> dict[str, Any]:
    file_hash = hashlib.sha256(content).hexdigest()
    text = _decode_csv_bytes(content)
    lines = text.splitlines()
    if not any(ln.strip() for ln in lines):
        raise ValueError("CSV file is empty or missing headers.")

    header_idx, delimiter, col_map = _locate_header_and_delimiter(lines)
    osltt_version = _extract_version_from_preamble(lines[:header_idx])
    comma_decimal = delimiter == ";"

    body_text = "\n".join(lines[header_idx:])
    reader = csv.DictReader(io.StringIO(body_text), delimiter=delimiter)

    measurements: list[dict[str, Any]] = []
    for row in reader:
        shot_raw = row.get(col_map[REQUIRED_COLUMNS["shot"]])
        if not shot_raw:
            continue
        shot_str = str(shot_raw).strip()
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
                "click_time_ms": _parse_finite_float(
                    row.get(col_map[REQUIRED_COLUMNS["click"]]), "Click Time (ms)", shot_number, comma_decimal
                ),
                "processing_latency_ms": _parse_finite_float(
                    row.get(col_map[REQUIRED_COLUMNS["proc"]]), "Processing Latency (ms)", shot_number, comma_decimal
                ),
                "display_latency_ms": _parse_finite_float(
                    row.get(col_map[REQUIRED_COLUMNS["disp"]]), "Display Latency (ms)", shot_number, comma_decimal
                ),
                "total_system_input_lag_ms": _parse_finite_float(
                    row.get(col_map[REQUIRED_COLUMNS["total"]]), "Total System Input Lag (ms)", shot_number, comma_decimal
                ),
                "is_excluded": 0,
            }
        )

    if not measurements:
        raise ValueError("No measurement rows found in CSV.")

    return {
        "file_name": filename,
        "file_hash": file_hash,
        "trigger_mode": _infer_trigger_mode(filename),
        "osltt_version": osltt_version,
        "measurements": measurements,
    }


if __name__ == "__main__":
    import sys
    import numpy as np
    from scipy.stats import gmean

    if len(sys.argv) < 2:
        print("Usage: python parsers/osltt.py <path_to_osltt.csv>")
        sys.exit(1)

    path = Path(sys.argv[1])
    parsed = parse_osltt_csv(path.read_bytes(), path.name)
    totals = np.asarray([m["total_system_input_lag_ms"] for m in parsed["measurements"]], dtype=float)
    pos = totals[totals > 0]
    geom_val = float(gmean(pos)) if pos.size > 0 else float(np.mean(totals))
    sd_val = float(np.std(totals, ddof=1)) if totals.size > 1 else 0.0
    print(f"File: {parsed['file_name']} | Shots: {len(totals)} | Trigger: {parsed['trigger_mode']}")
    print(f"Geomean: {geom_val:.3f} ms | StdDev: {sd_val:.3f} ms")
