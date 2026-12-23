"""Single source of truth for compressed per-frame frametime/display-time series (sat_frametime_series).

Stores exact PresentMon / CapFrameX per-frame MsBetweenPresents and MsBetweenDisplayChange
arrays as zlib-compressed little-endian float32 BLOBs (~6-10 KB per 20 s @ 160 FPS run),
strictly isolated from hot read paths and decoded on demand in Workbench Level 2/3 and Compare.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import zlib

import numpy as np


FRAMETIME_SERIES_ENCODING = "f32_zlib_v1"


def encode_float32_series(values: Sequence[float] | np.ndarray | None) -> bytes | None:
    """Encode finite positive millisecond frametimes into a compact zlib-compressed float32 BLOB."""
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    mask = np.isfinite(arr) & (arr > 0.0)
    clean = arr[mask].astype("<f4", copy=False)
    if clean.size == 0:
        return None
    return zlib.compress(clean.tobytes(), level=6)


def decode_float32_series(
    blob: bytes | memoryview | None,
    encoding: str = FRAMETIME_SERIES_ENCODING,
) -> np.ndarray:
    """Decode a compressed float32 frametime BLOB back into a 1-D float64 numpy array."""
    if not blob:
        return np.empty(0, dtype=np.float64)
    if encoding != FRAMETIME_SERIES_ENCODING:
        raise ValueError(f"Unsupported frametime series encoding: {encoding}")
    raw = zlib.decompress(bytes(blob))
    if not raw or (len(raw) % 4) != 0:
        return np.empty(0, dtype=np.float64)
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def cumulative_seconds(ms_values: np.ndarray) -> np.ndarray:
    """Return cumulative elapsed recording time in seconds for a 1-D array of frametimes (ms)."""
    if ms_values.size == 0:
        return np.empty(0, dtype=np.float64)
    return np.cumsum(ms_values, dtype=np.float64) / 1000.0


def build_per_frame_fps_samples(
    ms_values: np.ndarray,
    *,
    max_points: int = 2000,
) -> list[dict[str, Any]]:
    """Build per-frame instantaneous FPS sample dicts from a full per-frame ms array.

    When the array exceeds ``max_points``, applies spike-preserving min/max envelope bucketing
    so every frame drop / hitch is faithfully preserved without flooding the browser UI.
    """
    arr = np.asarray(ms_values, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > 0.0) & (arr < 10_000.0)
    if not np.any(valid):
        return []
    clean_ms = arr[valid]
    cum_s = cumulative_seconds(clean_ms)
    fps_arr = np.clip(1000.0 / clean_ms, 0.1, 2000.0)
    n = int(clean_ms.size)

    if n <= max_points:
        indices = range(n)
    else:
        n_buckets = max(1, int(max_points) // 2)
        edges = np.linspace(0, n, n_buckets + 1, dtype=np.int64)
        picked: list[int] = []
        for b in range(n_buckets):
            a = int(edges[b])
            c = int(edges[b + 1])
            if c <= a:
                continue
            chunk = fps_arr[a:c]
            i_min = a + int(np.argmin(chunk))
            i_max = a + int(np.argmax(chunk))
            if i_min == i_max:
                picked.append(i_min)
            elif i_min < i_max:
                picked.append(i_min)
                picked.append(i_max)
            else:
                picked.append(i_max)
                picked.append(i_min)
        indices = picked

    return [
        {
            "sample_index": int(i + 1),
            "timestamp_s": round(float(cum_s[i]), 3),
            "fps": round(float(fps_arr[i]), 2),
            "frametime_ms": round(float(clean_ms[i]), 3),
        }
        for i in indices
    ]
