from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np


_NA_TOKENS = {"", "na", "nan", "n/a", "null", "none", "-nan(ind)"}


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


def to_finite_array(values: Iterable[Any] | None, *, positive_only: bool = False) -> np.ndarray:
    if not values:
        return np.array([], dtype=float)
    cleaned = [f for v in values if (f := parse_finite_float(v, positive_only=positive_only)) is not None]
    return np.asarray(cleaned, dtype=float)


def safe_mean(values: Iterable[Any] | None, *, positive_only: bool = False) -> float | None:
    arr = to_finite_array(values, positive_only=positive_only)
    return float(np.mean(arr)) if arr.size > 0 else None


def mean_and_p99(values: Iterable[Any] | None, *, positive_only: bool = False) -> tuple[float | None, float | None]:
    arr = to_finite_array(values, positive_only=positive_only)
    if arr.size == 0:
        return None, None
    return float(np.mean(arr)), float(np.percentile(arr, 99))
