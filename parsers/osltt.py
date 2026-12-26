from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
import re
from typing import Any

from drivers.osltt_processor import RawOslttShot, process_raw_shot
from parsers._common import decode_text_bytes, parse_finite_float


_SHOT_COL_NORM = "shotnumber"
_MEASUREMENT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("click_time_ms", "clicktime(ms)", "Click Time (ms)"),
    ("processing_latency_ms", "processinglatency(ms)", "Processing Latency (ms)"),
    ("display_latency_ms", "displaylatency(ms)", "Display Latency (ms)"),
    ("total_system_input_lag_ms", "totalsysteminputlag(ms)", "Total System Input Lag (ms)"),
)
_REQUIRED_NORMS = {_SHOT_COL_NORM, *(norm for _, norm, _ in _MEASUREMENT_FIELDS)}

_TRIGGER_MODES = r"LIGHT|AUDIO|CLICK|ELECTRICAL|GPIO"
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


def _require_float(raw: Any, field_label: str, shot_number: int, comma_decimal: bool) -> float:
    if raw is None:
        raise ValueError(f"Shot #{shot_number}: missing value for '{field_label}'.")
    val = parse_finite_float(raw, comma_decimal=comma_decimal)
    if val is None:
        raise ValueError(f"Shot #{shot_number}: invalid or non-finite value '{raw}' for '{field_label}'.")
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


def parse_osltt_raw_csv(content: bytes, filename: str = "") -> list[dict[str, Any]]:
    """Parse an official OSLTT `*-RAW-OSLTT.csv` file into per-shot raw ADC waveform dicts.

    Format per line (no header):
        <click_time_us>,<frame_time_ms>,<time_taken_us>,<sample_count>,<s0>,<s1>,...
    """
    lines = decode_text_bytes(content).splitlines()
    raw_shots: list[dict[str, Any]] = []
    for raw_line in lines:
        text = raw_line.strip()
        if not text:
            continue
        tokens = [tok.strip() for tok in text.split(",") if tok.strip()]
        if len(tokens) < 64:
            continue
        try:
            click_f = parse_finite_float(tokens[0], non_negative=True)
            frame_time_ms = parse_finite_float(tokens[1])
            time_taken_f = parse_finite_float(tokens[2], positive_only=True)
            sample_cnt_f = parse_finite_float(tokens[3], positive_only=True)
            if click_f is None or frame_time_ms is None or time_taken_f is None or sample_cnt_f is None:
                continue
            click_us = int(click_f)
            time_taken_us = int(time_taken_f)
            sample_count = int(sample_cnt_f)
        except (ValueError, OverflowError):
            continue
        if click_us < 0 or time_taken_us <= 0 or sample_count <= 0:
            continue
        samples: list[int] = []
        for tok in tokens[4:]:
            try:
                samples.append(int(tok))
            except ValueError:
                continue
        if len(samples) < 60:
            continue
        raw_shots.append(
            {
                "shot_index": len(raw_shots) + 1,
                "click_time_us": click_us,
                "frame_time_ms": frame_time_ms,
                "time_taken_us": time_taken_us,
                "sample_count": sample_count,
                "sample_interval_us": float(time_taken_us) / float(sample_count),
                "samples": samples,
            }
        )
    if not raw_shots:
        raise ValueError(f"No raw OSLTT ADC waveform rows found in '{filename or 'file'}'.")
    return raw_shots


def _looks_like_raw_osltt_csv(lines: list[str]) -> bool:
    first = next((ln.strip() for ln in lines if ln.strip()), "")
    if not first:
        return False
    tokens = [tok.strip() for tok in first.split(",") if tok.strip()]
    if len(tokens) < 64:
        return False
    try:
        if (
            parse_finite_float(tokens[0], non_negative=True) is None
            or parse_finite_float(tokens[1]) is None
            or parse_finite_float(tokens[2], positive_only=True) is None
            or parse_finite_float(tokens[3], positive_only=True) is None
        ):
            return False
        int(tokens[4])
        return True
    except (ValueError, OverflowError):
        return False


def parse_osltt_csv(content: bytes, filename: str) -> dict[str, Any]:
    file_hash = hashlib.sha256(content).hexdigest()
    raw_text = decode_text_bytes(content)
    if "\x00" in raw_text:
        raise ValueError("CSV file contains NUL bytes and cannot be parsed.")
    lines = raw_text.splitlines()
    if not any(ln.strip() for ln in lines):
        raise ValueError("CSV file is empty or missing headers.")

    if _looks_like_raw_osltt_csv(lines):
        raw_shots = parse_osltt_raw_csv(content, filename=filename)
        measurements: list[dict[str, Any]] = []
        waveforms: list[dict[str, Any]] = []
        for rs in raw_shots:
            next_num = len(measurements) + 1
            raw_obj = RawOslttShot(
                click_time_us=int(rs["click_time_us"]),
                time_taken_us=int(rs["time_taken_us"]),
                sample_count=int(rs["sample_count"]),
                samples=list(rs["samples"]),
                result_type="AUDIO" if "AUDIO" in filename.upper() else "LIGHT",
                frame_time_ms=float(rs["frame_time_ms"]),
            )
            proc = process_raw_shot(raw_obj, shot_number=next_num)
            if not proc.valid:
                continue
            measurements.append(
                {
                    "shot_number": proc.shot_number,
                    "click_time_ms": proc.click_time_ms,
                    "processing_latency_ms": proc.processing_latency_ms,
                    "display_latency_ms": proc.display_latency_ms,
                    "total_system_input_lag_ms": proc.total_system_input_lag_ms,
                    "is_excluded": 0,
                }
            )
            waveforms.append(
                {
                    "shot_index": proc.shot_number,
                    "sample_interval_us": float(rs["sample_interval_us"]),
                    "samples": list(rs["samples"]),
                }
            )
        if not measurements:
            raise ValueError("No valid latency transitions detected in raw OSLTT CSV.")
        trigger = _infer_trigger_mode(filename)
        return {
            "file_name": filename,
            "file_hash": file_hash,
            "trigger_mode": trigger,
            "sensor_type": trigger if trigger in ("LIGHT", "AUDIO", "CLICK") else None,
            "osltt_version": None,
            "measurements": measurements,
            "waveforms": waveforms,
        }

    try:
        header_idx, delimiter, col_map = _locate_header_and_delimiter(lines)
        osltt_version = _extract_version_from_preamble(lines[:header_idx])
        comma_decimal = delimiter == ";"
        shot_col = col_map[_SHOT_COL_NORM]

        reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])), delimiter=delimiter)
        measurements = []

        for row in reader:
            shot_str = str(row.get(shot_col) or "").strip()
            if not shot_str:
                continue
            try:
                shot_number = int(shot_str)
            except ValueError:
                continue

            entry: dict[str, Any] = {"shot_number": shot_number, "is_excluded": 0}
            for key, norm, label in _MEASUREMENT_FIELDS:
                entry[key] = _require_float(row.get(col_map[norm]), label, shot_number, comma_decimal)
            measurements.append(entry)
    except csv.Error as exc:
        raise ValueError(f"Malformed OSLTT CSV '{filename}': {exc}") from exc

    if not measurements:
        raise ValueError("No measurement rows found in CSV.")

    trigger = _infer_trigger_mode(filename)
    return {
        "file_name": filename,
        "file_hash": file_hash,
        "trigger_mode": trigger,
        "sensor_type": trigger if trigger in ("LIGHT", "AUDIO", "CLICK") else None,
        "osltt_version": osltt_version,
        "measurements": measurements,
    }
