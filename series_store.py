"""Centralized SQLite repository helpers for compressed cold time-series satellites.

All reads, writes, sample-count rollups, exclusion updates, and storage metrics for
`sat_pm_frame_series` and `sat_cfx_frame_series` flow through this module so no
other module executes raw SQL directly against compressed series tables.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import sqlite3
from typing import Any

import numpy as np

from series_codec import FORMAT_VERSION, decode_series, encode_series


PM_FRAME_SERIES_DTYPE_HINTS: dict[str, str] = {
    "frame_idx": "<i4",
    "time_in_seconds": "<f8",
    "ms_between_presents": "<f4",
    "ms_between_display_change": "<f4",
    "ms_gpu_busy": "<f4",
    "ms_gpu_wait": "<f4",
    "ms_cpu_busy": "<f4",
    "ms_cpu_wait": "<f4",
    "click_to_photon_ms": "<f4",
    "all_input_to_photon_ms": "<f4",
    "pc_latency_ms": "<f4",
    "instrumented_latency_ms": "<f4",
    "render_present_latency_ms": "<f4",
    "until_displayed_ms": "<f4",
    "gpu_latency_ms": "<f4",
    "is_excluded": "<i1",
}

_PM_PIPELINE_STAGE_COLS: tuple[str, ...] = (
    "ms_between_presents",
    "ms_between_display_change",
    "ms_gpu_busy",
    "ms_gpu_wait",
    "ms_cpu_busy",
    "ms_cpu_wait",
)
_PM_PRIMARY_LATENCY_COLS: tuple[str, ...] = (
    "pc_latency_ms",
    "click_to_photon_ms",
    "all_input_to_photon_ms",
    "instrumented_latency_ms",
)

CFX_FRAME_SERIES_DTYPE_HINTS: dict[str, str] = {
    "frame_idx": "<i4",
    "pc_latency_ms": "<f4",
    "until_displayed_ms": "<f4",
    "until_render_complete_ms": "<f4",
    "is_excluded": "<i1",
}

_FRAME_ID_SHIFT = 24
_FRAME_ID_MASK = (1 << _FRAME_ID_SHIFT) - 1  # Up to 16,777,215 frames/capture (JS-safe int)


def make_frame_sample_id(capture_id: int, frame_idx: int) -> int:
    """Encode `(capture_id, frame_idx)` into a positive JS-safe integer sample ID."""
    cid = int(capture_id)
    fidx = int(frame_idx)
    if cid < 0 or fidx < 0 or fidx > _FRAME_ID_MASK:
        raise ValueError(f"Frame sample ID out of supported bounds: capture_id={cid}, frame_idx={fidx}")
    return (cid << _FRAME_ID_SHIFT) | fidx


def split_frame_sample_id(sample_row_id: int) -> tuple[int, int]:
    """Decode a synthetic frame sample ID back into `(capture_id, frame_idx)`."""
    val = int(sample_row_id)
    if val < 0:
        raise ValueError(f"Invalid negative frame sample ID: {val}")
    return (val >> _FRAME_ID_SHIFT), (val & _FRAME_ID_MASK)


def _compute_valid_count(columns: Mapping[str, np.ndarray | Sequence[Any]], frame_count: int) -> int:
    if frame_count <= 0:
        return 0
    excl = columns.get("is_excluded")
    not_excl = (np.asarray(excl, dtype=np.int8) == 0) if excl is not None else np.ones(frame_count, dtype=bool)
    has_pipeline_cols = any(col in columns for col in ("ms_gpu_busy", "ms_gpu_wait", "ms_cpu_busy", "ms_cpu_wait"))
    if has_pipeline_cols:
        # When full-frame pipeline timings are stored alongside sparse latency columns,
        # keep valid_count scoped to valid latency-bearing frames so status counters stay accurate.
        has_lat = np.zeros(frame_count, dtype=bool)
        for col_name in _PM_PRIMARY_LATENCY_COLS:
            raw = columns.get(col_name)
            if raw is None:
                continue
            arr = np.asarray(
                [np.nan if v is None else float(v) for v in raw] if not isinstance(raw, np.ndarray) else raw,
                dtype=np.float64,
            )
            has_lat |= np.isfinite(arr)
        return int(np.count_nonzero(not_excl & has_lat))
    return int(np.count_nonzero(not_excl))


def _write_frame_series(
    conn: sqlite3.Connection,
    table: str,
    default_hints: Mapping[str, str],
    capture_id: int,
    columns_dict: Mapping[str, np.ndarray | Sequence[Any]],
    *,
    dtype_hints: Mapping[str, str] | None = None,
    level: int = 6,
) -> int:
    merged_hints = dict(default_hints)
    if dtype_hints:
        merged_hints.update(dtype_hints)

    cols = dict(columns_dict)
    frame_count, columns_json, payload = encode_series(cols, dtype_hints=merged_hints, level=level)
    valid_count = _compute_valid_count(cols, frame_count)
    conn.execute(
        f"""
        INSERT OR REPLACE INTO {table} (
            capture_id, frame_count, valid_count, format_version, columns_json, payload
        ) VALUES (?, ?, ?, ?, ?, ?);
        """,
        (
            int(capture_id),
            int(frame_count),
            int(valid_count),
            int(FORMAT_VERSION),
            columns_json,
            sqlite3.Binary(payload),
        ),
    )
    return int(frame_count)


def _read_frame_series(
    conn: sqlite3.Connection,
    table: str,
    capture_id: int,
    columns: Sequence[str] | None = None,
) -> dict[str, np.ndarray] | None:
    row = conn.execute(
        f"""
        SELECT frame_count, columns_json, payload
        FROM {table}
        WHERE capture_id = ?;
        """,
        (int(capture_id),),
    ).fetchone()
    if row is None:
        return None
    return decode_series(
        str(row[1]),
        row[2],
        int(row[0]),
        select_columns=columns,
    )


def _read_frame_series_bulk(
    conn: sqlite3.Connection,
    table: str,
    capture_ids: Sequence[int],
    columns: Sequence[str] | None = None,
) -> dict[int, dict[str, np.ndarray]]:
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq:
        return {}
    out: dict[int, dict[str, np.ndarray]] = {}
    cur = conn.cursor()
    cur.row_factory = None
    for i in range(0, len(uniq), 500):
        chunk = uniq[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for cap_id, frame_count, columns_json, payload in cur.execute(
            f"""
            SELECT capture_id, frame_count, columns_json, payload
            FROM {table}
            WHERE capture_id IN ({ph})
            ORDER BY capture_id ASC;
            """,
            chunk,
        ):
            out[int(cap_id)] = decode_series(
                str(columns_json),
                payload,
                int(frame_count),
                select_columns=columns,
            )
    return out


def _get_frame_count(
    conn: sqlite3.Connection,
    table: str,
    capture_ids: Sequence[int] | None = None,
    *,
    valid_only: bool = False,
) -> int:
    col = "valid_count" if valid_only else "frame_count"
    if capture_ids is None:
        row = conn.execute(f"SELECT COALESCE(SUM({col}), 0) FROM {table};").fetchone()
        return int(row[0] or 0) if row else 0
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq:
        return 0
    total = 0
    for i in range(0, len(uniq), 500):
        chunk = uniq[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        row = conn.execute(
            f"SELECT COALESCE(SUM({col}), 0) FROM {table} WHERE capture_id IN ({ph});",
            chunk,
        ).fetchone()
        if row and row[0] is not None:
            total += int(row[0])
    return total


def _update_frame_exclusions(
    conn: sqlite3.Connection,
    table: str,
    default_hints: Mapping[str, str],
    capture_id: int,
    frame_indices: Sequence[int],
    is_excluded: bool,
) -> int:
    targets = {int(fi) for fi in frame_indices}
    if not targets:
        return 0
    series = _read_frame_series(conn, table, int(capture_id))
    if not series or "frame_idx" not in series:
        return 0

    fidx_arr = series["frame_idx"]
    n = int(fidx_arr.shape[0])
    if n == 0:
        return 0

    excl_arr = (
        np.array(series["is_excluded"], dtype="<i1", copy=True)
        if "is_excluded" in series
        else np.zeros(n, dtype="<i1")
    )
    new_val = np.int8(1 if is_excluded else 0)
    matched = np.isin(fidx_arr, np.fromiter(targets, dtype=fidx_arr.dtype))
    updated = int(np.count_nonzero(matched))
    if updated == 0:
        return 0

    excl_arr[matched] = new_val
    series["is_excluded"] = excl_arr
    _write_frame_series(conn, table, default_hints, int(capture_id), series)
    return updated


# ---------------------------------------------------------------------------
# PresentMon Frame Series (`sat_pm_frame_series`)
# ---------------------------------------------------------------------------


def write_pm_frame_series(
    conn: sqlite3.Connection,
    capture_id: int,
    columns_dict: Mapping[str, np.ndarray | Sequence[Any]],
    *,
    dtype_hints: Mapping[str, str] | None = None,
    level: int = 6,
) -> int:
    """Encode and upsert a PresentMon capture's per-frame latency series."""
    return _write_frame_series(
        conn,
        "sat_pm_frame_series",
        PM_FRAME_SERIES_DTYPE_HINTS,
        capture_id,
        columns_dict,
        dtype_hints=dtype_hints,
        level=level,
    )


def write_pm_latency_rows(
    conn: sqlite3.Connection,
    capture_id: int,
    rows: Sequence[Mapping[str, Any]],
) -> int:
    """Pack parser-emitted PresentMon per-frame dicts into `sat_pm_frame_series`."""
    if not rows:
        return 0
    cols: dict[str, list[Any]] = {
        "frame_idx": [],
        "time_in_seconds": [],
        "click_to_photon_ms": [],
        "all_input_to_photon_ms": [],
        "pc_latency_ms": [],
        "instrumented_latency_ms": [],
        "render_present_latency_ms": [],
        "until_displayed_ms": [],
        "gpu_latency_ms": [],
        "is_excluded": [],
    }
    active_pipe_cols = [
        c for c in _PM_PIPELINE_STAGE_COLS if any(s.get(c) is not None for s in rows)
    ]
    for c in active_pipe_cols:
        cols[c] = []

    for s in rows:
        cols["frame_idx"].append(int(s["frame_idx"]))
        cols["time_in_seconds"].append(s.get("time_in_seconds"))
        cols["click_to_photon_ms"].append(s.get("click_to_photon_ms"))
        cols["all_input_to_photon_ms"].append(s.get("all_input_to_photon_ms"))
        cols["pc_latency_ms"].append(s.get("pc_latency_ms"))
        cols["instrumented_latency_ms"].append(s.get("instrumented_latency_ms"))
        cols["render_present_latency_ms"].append(s.get("render_present_latency_ms"))
        cols["until_displayed_ms"].append(s.get("until_displayed_ms"))
        cols["gpu_latency_ms"].append(s.get("gpu_latency_ms"))
        cols["is_excluded"].append(int(s.get("is_excluded") or 0))
        for c in active_pipe_cols:
            cols[c].append(s.get(c))
    return write_pm_frame_series(conn, capture_id, cols)


def read_pm_frame_series(
    conn: sqlite3.Connection,
    capture_id: int,
    columns: Sequence[str] | None = None,
) -> dict[str, np.ndarray] | None:
    """Decode one PresentMon capture's compressed frame series (or None if absent)."""
    return _read_frame_series(conn, "sat_pm_frame_series", capture_id, columns=columns)


def read_pm_frame_series_bulk(
    conn: sqlite3.Connection,
    capture_ids: Sequence[int],
    columns: Sequence[str] | None = None,
) -> dict[int, dict[str, np.ndarray]]:
    """Decode multiple PresentMon captures' compressed frame series in chunked batches."""
    return _read_frame_series_bulk(conn, "sat_pm_frame_series", capture_ids, columns=columns)


def get_pm_frame_count(
    conn: sqlite3.Connection,
    capture_ids: Sequence[int] | None = None,
    *,
    valid_only: bool = False,
) -> int:
    """Return total PresentMon frame count using SQL metadata only (never touches payload BLOB)."""
    return _get_frame_count(conn, "sat_pm_frame_series", capture_ids, valid_only=valid_only)


def update_pm_frame_exclusions(
    conn: sqlite3.Connection,
    capture_id: int,
    frame_indices: Sequence[int],
    is_excluded: bool,
) -> int:
    """Toggle `is_excluded` flags on specific frames inside a compressed PresentMon series."""
    return _update_frame_exclusions(
        conn,
        "sat_pm_frame_series",
        PM_FRAME_SERIES_DTYPE_HINTS,
        capture_id,
        frame_indices,
        is_excluded,
    )


# ---------------------------------------------------------------------------
# CapFrameX Frame Series (`sat_cfx_frame_series`)
# ---------------------------------------------------------------------------


def write_cfx_frame_series(
    conn: sqlite3.Connection,
    capture_id: int,
    columns_dict: Mapping[str, np.ndarray | Sequence[Any]],
    *,
    dtype_hints: Mapping[str, str] | None = None,
    level: int = 6,
) -> int:
    """Encode and upsert a CapFrameX capture's per-frame latency series."""
    return _write_frame_series(
        conn,
        "sat_cfx_frame_series",
        CFX_FRAME_SERIES_DTYPE_HINTS,
        capture_id,
        columns_dict,
        dtype_hints=dtype_hints,
        level=level,
    )


def write_cfx_latency_rows(
    conn: sqlite3.Connection,
    capture_id: int,
    rows: Sequence[Mapping[str, Any]],
) -> int:
    """Pack parser-emitted CapFrameX per-frame dicts into `sat_cfx_frame_series`."""
    if not rows:
        return 0
    cols: dict[str, list[Any]] = {
        "frame_idx": [],
        "pc_latency_ms": [],
        "until_displayed_ms": [],
        "until_render_complete_ms": [],
        "is_excluded": [],
    }
    for s in rows:
        cols["frame_idx"].append(int(s["frame_idx"]))
        cols["pc_latency_ms"].append(s.get("pc_latency_ms"))
        cols["until_displayed_ms"].append(s.get("until_displayed_ms"))
        cols["until_render_complete_ms"].append(s.get("until_render_complete_ms"))
        cols["is_excluded"].append(int(s.get("is_excluded") or 0))
    return write_cfx_frame_series(conn, capture_id, cols)


def read_cfx_frame_series(
    conn: sqlite3.Connection,
    capture_id: int,
    columns: Sequence[str] | None = None,
) -> dict[str, np.ndarray] | None:
    """Decode one CapFrameX capture's compressed frame series (or None if absent)."""
    return _read_frame_series(conn, "sat_cfx_frame_series", capture_id, columns=columns)


def read_cfx_frame_series_bulk(
    conn: sqlite3.Connection,
    capture_ids: Sequence[int],
    columns: Sequence[str] | None = None,
) -> dict[int, dict[str, np.ndarray]]:
    """Decode multiple CapFrameX captures' compressed frame series in chunked batches."""
    return _read_frame_series_bulk(conn, "sat_cfx_frame_series", capture_ids, columns=columns)


def get_cfx_frame_count(
    conn: sqlite3.Connection,
    capture_ids: Sequence[int] | None = None,
    *,
    valid_only: bool = False,
) -> int:
    """Return total CapFrameX frame count using SQL metadata only (never touches payload BLOB)."""
    return _get_frame_count(conn, "sat_cfx_frame_series", capture_ids, valid_only=valid_only)


def update_cfx_frame_exclusions(
    conn: sqlite3.Connection,
    capture_id: int,
    frame_indices: Sequence[int],
    is_excluded: bool,
) -> int:
    """Toggle `is_excluded` flags on specific frames inside a compressed CapFrameX series."""
    return _update_frame_exclusions(
        conn,
        "sat_cfx_frame_series",
        CFX_FRAME_SERIES_DTYPE_HINTS,
        capture_id,
        frame_indices,
        is_excluded,
    )


# ---------------------------------------------------------------------------
# Compressed Storage Summary (Metadata-Only SQL — Zero BLOB Decompression)
# ---------------------------------------------------------------------------


def get_compressed_storage_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    """Summarize compressed series/waveform storage counts and payload bytes without decoding BLOBs."""
    tables = {
        str(r[0])
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
    }

    def _agg(sql: str) -> tuple[int, int, int]:
        row = conn.execute(sql).fetchone()
        if not row:
            return 0, 0, 0
        return int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)

    pm_caps, pm_frames, pm_bytes = (
        _agg(
            "SELECT COUNT(*), COALESCE(SUM(frame_count), 0), COALESCE(SUM(LENGTH(payload)), 0) "
            "FROM sat_pm_frame_series;"
        )
        if "sat_pm_frame_series" in tables
        else (0, 0, 0)
    )
    cfx_caps, cfx_frames, cfx_bytes = (
        _agg(
            "SELECT COUNT(*), COALESCE(SUM(frame_count), 0), COALESCE(SUM(LENGTH(payload)), 0) "
            "FROM sat_cfx_frame_series;"
        )
        if "sat_cfx_frame_series" in tables
        else (0, 0, 0)
    )
    ft_caps, ft_frames, ft_bytes = (
        _agg(
            "SELECT COUNT(*), COALESCE(SUM(frame_count), 0), "
            "COALESCE(SUM(COALESCE(LENGTH(presents_blob), 0) + COALESCE(LENGTH(display_blob), 0)), 0) "
            "FROM sat_frametime_series;"
        )
        if "sat_frametime_series" in tables
        else (0, 0, 0)
    )
    wf_caps, wf_samples, wf_bytes = (
        _agg(
            "SELECT COUNT(DISTINCT capture_id), COALESCE(SUM(sample_count), 0), "
            "COALESCE(SUM(LENGTH(adc_blob)), 0) FROM sat_osltt_waveform;"
        )
        if "sat_osltt_waveform" in tables
        else (0, 0, 0)
    )
    wf_shots = (
        int(conn.execute("SELECT COUNT(*) FROM sat_osltt_waveform;").fetchone()[0] or 0)
        if "sat_osltt_waveform" in tables
        else 0
    )
    sc_caps, sc_ticks, sc_bytes = (
        _agg(
            "SELECT COUNT(*), COALESCE(SUM(tick_count), 0), COALESCE(SUM(LENGTH(series_blob)), 0) "
            "FROM sat_sc_telemetry_series;"
        )
        if "sat_sc_telemetry_series" in tables
        else (0, 0, 0)
    )

    total_bytes = pm_bytes + cfx_bytes + ft_bytes + wf_bytes + sc_bytes
    total_samples = pm_frames + cfx_frames + ft_frames + wf_samples + sc_ticks
    return {
        "pm_captures": pm_caps,
        "pm_frames": pm_frames,
        "pm_bytes": pm_bytes,
        "cfx_captures": cfx_caps,
        "cfx_frames": cfx_frames,
        "cfx_bytes": cfx_bytes,
        "frametime_captures": ft_caps,
        "frametime_frames": ft_frames,
        "frametime_bytes": ft_bytes,
        "waveform_captures": wf_caps,
        "waveform_shots": wf_shots,
        "waveform_samples": wf_samples,
        "waveform_bytes": wf_bytes,
        "sc_captures": sc_caps,
        "sc_ticks": sc_ticks,
        "sc_bytes": sc_bytes,
        "total_compressed_bytes": total_bytes,
        "total_compressed_samples": total_samples,
    }
