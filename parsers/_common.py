from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np


_NA_TOKENS = {"", "na", "nan", "n/a", "null", "none", "-nan(ind)", "inf", "-inf", "+inf", "infinity"}

# Canonical PresentMon 2.x PresentMode integer enum -> normalized label
PRESENT_MODE_MAP: dict[int, str] = {
    0: "Unknown",
    1: "Hardware: Legacy Flip",
    2: "Hardware: Legacy Copy to Front Buffer",
    3: "Hardware: Independent Flip",
    4: "Composed: Flip",
    5: "Composed: Copy with GPU GDI",
    6: "Composed: Copy with CPU GDI",
    7: "Composed: Composition Atlas",
    8: "Hardware Composed: Independent Flip",
}

_PRESENT_MODE_BY_CANON: dict[str, str] = {
    "".join(ch for ch in lbl.lower() if ch.isalnum()): lbl for lbl in PRESENT_MODE_MAP.values()
}

_NON_GENERATED_FRAME_TYPES = {"application", "notset", "na", "0", "1"}


def decode_text_bytes(content: bytes) -> str:
    """Decode CSV/text bytes preferring UTF-8 (with BOM), then Windows-1252, then Latin-1."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")


def parse_finite_float(
    raw: Any,
    *,
    positive_only: bool = False,
    non_negative: bool = False,
    comma_decimal: bool = False,
) -> float | None:
    """Parse raw scalar/string into a finite float, or None if missing/NA/invalid."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() in _NA_TOKENS:
            return None
        if comma_decimal:
            s = s.replace(",", ".")
        raw = s
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    if positive_only and val <= 0.0:
        return None
    if non_negative and val < 0.0:
        return None
    return val


def parse_int(raw: Any) -> int | None:
    val = parse_finite_float(raw)
    return int(round(val)) if val is not None else None


def filter_finite_floats(
    values: Iterable[Any] | None,
    *,
    positive_only: bool = False,
    non_negative: bool = False,
) -> list[float]:
    """Filter an iterable (which may contain None, NaN/inf, or JSON 'NaN' strings) to valid finite floats."""
    if not values:
        return []
    out: list[float] = []
    for v in values:
        f = parse_finite_float(v, positive_only=positive_only, non_negative=non_negative)
        if f is not None:
            out.append(f)
    return out


def to_finite_array(
    values: Iterable[Any] | None,
    *,
    positive_only: bool = False,
    non_negative: bool = False,
) -> np.ndarray:
    cleaned = filter_finite_floats(values, positive_only=positive_only, non_negative=non_negative)
    return np.asarray(cleaned, dtype=float)


def safe_mean(
    values: Iterable[Any] | None,
    *,
    positive_only: bool = False,
    non_negative: bool = False,
) -> float | None:
    arr = to_finite_array(values, positive_only=positive_only, non_negative=non_negative)
    return float(np.mean(arr)) if arr.size > 0 else None


def mean_and_p99(
    values: Iterable[Any] | None,
    *,
    positive_only: bool = False,
) -> tuple[float | None, float | None]:
    arr = to_finite_array(values, positive_only=positive_only)
    if arr.size == 0:
        return None, None
    return float(np.mean(arr)), float(np.percentile(arr, 99))


def mean_p99_and_p999(
    values: Iterable[Any] | None,
    *,
    positive_only: bool = False,
) -> tuple[float | None, float | None, float | None]:
    arr = to_finite_array(values, positive_only=positive_only)
    if arr.size == 0:
        return None, None, None
    return float(np.mean(arr)), float(np.percentile(arr, 99)), float(np.percentile(arr, 99.9))


def normalize_present_mode(raw: Any) -> str | None:
    """Normalize a PresentMon integer enum or string PresentMode into Back Porch's canonical label."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        if not math.isfinite(float(raw)):
            return None
        return PRESENT_MODE_MAP.get(int(round(float(raw))))
    s = str(raw).strip()
    if not s or s.lower() in _NA_TOKENS:
        return None
    if s.lstrip("+-").isdigit():
        try:
            return PRESENT_MODE_MAP.get(int(s))
        except ValueError:
            pass
    canon_key = "".join(ch for ch in s.lower() if ch.isalnum())
    if canon_key in _PRESENT_MODE_BY_CANON:
        return _PRESENT_MODE_BY_CANON[canon_key]
    return s


def aggregate_animation_error_ms(values: Iterable[Any] | None) -> float | None:
    """Aggregate signed AnimationError samples using mean absolute error (MAE), ignoring NaN/null."""
    cleaned = filter_finite_floats(values)
    if not cleaned:
        return None
    arr = np.asarray(cleaned, dtype=float)
    return float(np.mean(np.abs(arr)))


def is_generated_frame_type(raw: Any) -> bool | None:
    """Classify a PresentMon/CapFrameX FrameType entry: True if generated, False if application/unset, None if missing."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        fval = float(raw)
        if not math.isfinite(fval):
            return None
        s = str(int(round(fval)))
    else:
        s = str(raw).strip()
        if not s or s.lower() in _NA_TOKENS:
            return None
    return s.lower() not in _NON_GENERATED_FRAME_TYPES


def compute_generated_frame_pct(values: Iterable[Any] | None) -> float | None:
    """Compute percentage of generated frames across a FrameType sequence, or None if unavailable."""
    if not values:
        return None
    seen = 0
    generated = 0
    for v in values:
        cls = is_generated_frame_type(v)
        if cls is None:
            continue
        seen += 1
        if cls:
            generated += 1
    return (generated / seen * 100.0) if seen > 0 else None
