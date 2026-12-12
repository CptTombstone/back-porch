from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
import re
from typing import Any


_SHOT_COL_NORM = "shotnumber"
_MEASUREMENT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("click_time_ms", "clicktime(ms)", "Click Time (ms)"),
    ("processing_latency_ms", "processinglatency(ms)", "Processing Latency (ms)"),
    ("display_latency_ms", "displaylatency(ms)", "Display Latency (ms)"),
    ("total_system_input_lag_ms", "totalsysteminputlag(ms)", "Total System Input Lag (ms)"),
)
_REQUIRED_NORMS = {_SHOT_COL_NORM, *(norm for _, norm, _ in _MEASUREMENT_FIELDS)}

_TRIGGER_MODES = r"LIGHT|AUDIO|ELECTRICAL|GPIO"
_TRIGGER_NUMBERED_RE = re.compile(rf"(?<![A-Z0-9])({_TRIGGER_MODES})[-_]?\d+")
_TRIGGER_TOKEN_RE = re.compile(rf"(?<![A-Z0-9])({_TRIGGER_MODES})(?![A-Z0-9])")
_VERSION_RE = re.compile(r"osltt\s*version\s*[,;:=\s]+([^,;\r\n]+)", re.IGNORECASE)


def _normalize_header(name: str) -> str:
    return re.sub(r"\s+", "", name.strip().lower())


def _infer_trigger_mode(filename: str) -> str | None:
    stem = Path(filename).stem.upper()
    for pattern in (_TRIGGER_NUMBERED_RE, _TRIGGER_TOKEN_RE):
        matches = pattern.findall(stem)
        if matches:
            return matches[-1]
    return None


def _decode_csv_bytes(content: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")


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
        if m := _VERSION_RE.search(line):
            ver = m.group(1).strip().strip('"')
            if ver:
                return ver
    return None


def _locate_header_and_delimiter(lines: list[str]) -> tuple[int, str, dict[str, str]]:
    scan_limit = min(len(lines), 25)
    for delimiter in (",", ";"):
        for idx in range(scan_limit):
            row = next(csv.reader([lines[idx]], delimiter=delimiter), [])
            col_map = {_normalize_header(h): h for h in row if h is not None and h.strip()}
            if _REQUIRED_NORMS.issubset(col_map):
                return idx, delimiter, col_map

    first_non_empty = next((ln for ln in lines if ln.strip()), "")
    found = next(csv.reader([first_non_empty]), []) if first_non_empty else []
    found_norms = {_normalize_header(h) for h in found if h is not None and h.strip()}
    missing = sorted(_REQUIRED_NORMS - found_norms)
    raise ValueError(f"Missing expected OSLTT columns: {missing}. Found: {found}")


def parse_osltt_csv(content: bytes, filename: str) -> dict[str, Any]:
    file_hash = hashlib.sha256(content).hexdigest()
    lines = _decode_csv_bytes(content).splitlines()
    if not any(ln.strip() for ln in lines):
        raise ValueError("CSV file is empty or missing headers.")

    header_idx, delimiter, col_map = _locate_header_and_delimiter(lines)
    osltt_version = _extract_version_from_preamble(lines[:header_idx])
    comma_decimal = delimiter == ";"
    shot_col = col_map[_SHOT_COL_NORM]

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])), delimiter=delimiter)
    measurements: list[dict[str, Any]] = []

    for row in reader:
        shot_str = str(row.get(shot_col) or "").strip()
        if not shot_str:
            continue
        try:
            shot_number = int(shot_str)
        except ValueError:
            # Skip OSLTT footer/summary rows like AVERAGE, MINIMUM, MAXIMUM
            continue

        entry: dict[str, Any] = {"shot_number": shot_number, "is_excluded": 0}
        for key, norm, label in _MEASUREMENT_FIELDS:
            entry[key] = _parse_finite_float(row.get(col_map[norm]), label, shot_number, comma_decimal)
        measurements.append(entry)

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
