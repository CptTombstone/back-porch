"""Centralized SQLite repository helpers for compressed cold time-series satellites.

All reads, writes, sample-count rollups, exclusion updates, and storage metrics for
`sat_pm_frame_series` and `sat_cfx_frame_series` flow through this module so no
other module executes raw SQL directly against compressed series tables.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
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

PM_PSO_SERIES_DTYPE_HINTS: dict[str, str] = {
    "frame_idx": "<u4",
    "time_s": "<f8",
    "pso_count": "<u4",
    "pso_ms": "<f8",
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
    if excl is None:
        not_excl = np.ones(frame_count, dtype=bool)
    elif isinstance(excl, np.ndarray) and excl.dtype != object:
        not_excl = excl.astype(np.int8, copy=False) == 0
    else:
        not_excl = np.asarray([0 if v is None else int(v) for v in excl], dtype=np.int8) == 0
    has_pipeline_cols = any(col in columns for col in _PM_PIPELINE_STAGE_COLS)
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
    matched = np.isin(fidx_arr.astype(np.int64, copy=False), np.fromiter(targets, dtype=np.int64))
    updated = int(np.count_nonzero(matched))
    if updated == 0:
        return 0

    # Skip re-encoding/recompressing the BLOB when all matched rows already hold new_val
    if np.all(excl_arr[matched] == new_val):
        return updated

    excl_arr[matched] = new_val
    series["is_excluded"] = excl_arr
    _write_frame_series(conn, table, default_hints, int(capture_id), series)
    return updated


def read_pm_frame_series_columns_meta(
    conn: sqlite3.Connection,
    capture_ids: Sequence[int],
) -> dict[int, list[str]]:
    """Read available column names from `sat_pm_frame_series.columns_json` without decoding BLOBs."""
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq:
        return {}
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sat_pm_frame_series';"
    ).fetchone()
    if exists is None:
        return {}
    out: dict[int, list[str]] = {}
    cur = conn.cursor()
    cur.row_factory = None
    for i in range(0, len(uniq), 500):
        chunk = uniq[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for cap_id, cols_json in cur.execute(
            f"SELECT capture_id, columns_json FROM sat_pm_frame_series WHERE capture_id IN ({ph});",
            chunk,
        ):
            try:
                parsed = json.loads(str(cols_json or "[]"))
                names = [str(item["name"]) for item in parsed if isinstance(item, dict) and item.get("name")]
            except Exception:
                names = []
            out[int(cap_id)] = names
    return out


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


# ---------------------------------------------------------------------------
# Sparse PresentMon PSO Compilation Series (`sat_pm_pso_series`)
# ---------------------------------------------------------------------------


def _has_pm_pso_table(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = 'sat_pm_pso_series';"
        ).fetchone()
        is not None
    )


def save_pm_pso_series(
    conn: sqlite3.Connection,
    capture_id: int,
    pso_rows: Sequence[Mapping[str, Any]],
    *,
    summary: Mapping[str, Any] | None = None,
    level: int = 6,
) -> bool:
    """Persist sparse non-zero per-frame PSO compilation events into `sat_pm_pso_series`.

    Filters strictly to rows with `pso_count > 0`. Deletes any stale row and returns
    `False` when no non-zero events exist (zero rows stored on clean/DX9 runs).
    """
    if not _has_pm_pso_table(conn):
        return False

    fidxs: list[int] = []
    times: list[float] = []
    counts: list[int] = []
    ms_vals: list[float] = []

    for row in pso_rows or ():
        raw_cnt = row.get("pso_count", row.get("pso_compile_count"))
        try:
            cnt = int(raw_cnt or 0)
        except (TypeError, ValueError):
            cnt = 0
        if cnt <= 0:
            continue
        try:
            fidx = max(0, int(row.get("frame_idx", 0)))
        except (TypeError, ValueError):
            fidx = 0
        raw_t = row.get("time_s", row.get("time_in_seconds"))
        try:
            t_val = float(raw_t) if raw_t is not None else 0.0
            if not np.isfinite(t_val):
                t_val = 0.0
        except (TypeError, ValueError):
            t_val = 0.0
        raw_ms = row.get("pso_ms", row.get("pso_compile_ms"))
        try:
            ms_val = float(raw_ms) if raw_ms is not None else 0.0
            if not np.isfinite(ms_val) or ms_val < 0.0:
                ms_val = 0.0
        except (TypeError, ValueError):
            ms_val = 0.0

        fidxs.append(fidx)
        times.append(t_val)
        counts.append(cnt)
        ms_vals.append(ms_val)

    if not fidxs:
        conn.execute("DELETE FROM sat_pm_pso_series WHERE capture_id = ?;", (int(capture_id),))
        return False

    cols = {
        "frame_idx": np.asarray(fidxs, dtype="<u4"),
        "time_s": np.asarray(times, dtype="<f8"),
        "pso_count": np.asarray(counts, dtype="<u4"),
        "pso_ms": np.asarray(ms_vals, dtype="<f8"),
    }
    event_count, columns_json, payload = encode_series(
        cols,
        dtype_hints=PM_PSO_SERIES_DTYPE_HINTS,
        level=level,
    )
    summary_txt = json.dumps(dict(summary), separators=(",", ":")) if isinstance(summary, Mapping) else None
    conn.execute(
        """
        INSERT OR REPLACE INTO sat_pm_pso_series (
            capture_id, event_count, format_version, columns_json, summary_json, payload
        ) VALUES (?, ?, ?, ?, ?, ?);
        """,
        (
            int(capture_id),
            int(event_count),
            int(FORMAT_VERSION),
            columns_json,
            summary_txt,
            sqlite3.Binary(payload),
        ),
    )
    return True


def _unpack_pm_pso_arrays(arrays: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    fidxs = arrays.get("frame_idx")
    times = arrays.get("time_s")
    counts = arrays.get("pso_count")
    ms_vals = arrays.get("pso_ms")
    if fidxs is None or counts is None:
        return []
    n = int(fidxs.shape[0])
    out: list[dict[str, Any]] = []
    for i in range(n):
        out.append(
            {
                "frame_idx": int(fidxs[i]),
                "time_s": float(times[i]) if times is not None and i < times.shape[0] else 0.0,
                "pso_count": int(counts[i]),
                "pso_ms": float(ms_vals[i]) if ms_vals is not None and i < ms_vals.shape[0] else 0.0,
            }
        )
    return out


def load_pm_pso_series(
    conn: sqlite3.Connection,
    capture_id: int,
) -> list[dict[str, Any]] | None:
    """Decode one capture's sparse PSO event list, or return None if no row exists."""
    if not _has_pm_pso_table(conn):
        return None
    row = conn.execute(
        """
        SELECT event_count, columns_json, payload
        FROM sat_pm_pso_series
        WHERE capture_id = ?;
        """,
        (int(capture_id),),
    ).fetchone()
    if row is None:
        return None
    arrays = decode_series(str(row[1]), row[2], int(row[0]))
    return _unpack_pm_pso_arrays(arrays)


def load_pm_pso_series_bulk(
    conn: sqlite3.Connection,
    capture_ids: Sequence[int],
) -> dict[int, list[dict[str, Any]]]:
    """Decode sparse PSO event lists for multiple captures in chunked batches."""
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq or not _has_pm_pso_table(conn):
        return {}
    out: dict[int, list[dict[str, Any]]] = {}
    cur = conn.cursor()
    cur.row_factory = None
    for i in range(0, len(uniq), 500):
        chunk = uniq[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for cap_id, event_count, columns_json, payload in cur.execute(
            f"""
            SELECT capture_id, event_count, columns_json, payload
            FROM sat_pm_pso_series
            WHERE capture_id IN ({ph})
            ORDER BY capture_id ASC;
            """,
            chunk,
        ):
            arrays = decode_series(str(columns_json), payload, int(event_count))
            out[int(cap_id)] = _unpack_pm_pso_arrays(arrays)
    return out


def read_pm_pso_summaries(
    conn: sqlite3.Connection,
    capture_ids: Sequence[int],
) -> dict[int, dict[str, Any]]:
    """Read precomputed `summary_json` from `sat_pm_pso_series` without touching payload BLOBs."""
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq or not _has_pm_pso_table(conn):
        return {}
    out: dict[int, dict[str, Any]] = {}
    cur = conn.cursor()
    cur.row_factory = None
    for i in range(0, len(uniq), 500):
        chunk = uniq[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for cap_id, summary_json in cur.execute(
            f"""
            SELECT capture_id, summary_json
            FROM sat_pm_pso_series
            WHERE capture_id IN ({ph});
            """,
            chunk,
        ):
            if not summary_json:
                continue
            try:
                parsed = json.loads(str(summary_json))
                if isinstance(parsed, dict):
                    out[int(cap_id)] = parsed
            except Exception:
                continue
    return out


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
# HWiNFO64 REST Telemetry Series (`sat_hwinfo_series`)
# ---------------------------------------------------------------------------


def _enrich_hwinfo_columns_json(
    columns_json: str,
    sensor_meta: Sequence[Mapping[str, Any]] | None,
) -> str:
    """Attach per-sensor metadata onto `columns_json` descriptors while keeping `decode_series()` compatible."""
    if not sensor_meta:
        return columns_json
    meta_by_col = {str(m.get("col") or m.get("name") or ""): dict(m) for m in sensor_meta}
    schema = json.loads(columns_json)
    for entry in schema:
        cname = str(entry.get("name") or "")
        meta = meta_by_col.get(cname)
        if not meta:
            continue
        for k in ("id", "label", "group", "sub_group", "unit", "type_key", "is_flag"):
            if k in meta:
                entry[k] = meta[k]
    return json.dumps(schema, separators=(",", ":"), ensure_ascii=False)


def _build_default_hwinfo_summary(
    columns_dict: Mapping[str, np.ndarray | Sequence[Any]],
    sensor_meta: Sequence[Mapping[str, Any]] | None,
    sample_count: int,
) -> dict[str, Any]:
    meta_by_col = {
        str(m.get("col") or m.get("name") or ""): dict(m)
        for m in (sensor_meta or ())
    }
    sensors_out: list[dict[str, Any]] = []
    any_tripped = False
    tripped_labels: list[str] = []

    elapsed = columns_dict.get("elapsed_s")
    dur_s = 0.0
    if elapsed is not None and len(elapsed) >= 2:
        el_arr = np.asarray(elapsed, dtype=np.float64)
        fin = el_arr[np.isfinite(el_arr)]
        if fin.size >= 2:
            dur_s = round(float(fin[-1] - fin[0]), 3)

    for col_name, vals in columns_dict.items():
        if col_name == "elapsed_s":
            continue
        arr = np.asarray(
            [np.nan if v is None else float(v) for v in vals] if not isinstance(vals, np.ndarray) else vals,
            dtype=np.float64,
        )
        fin = arr[np.isfinite(arr)]
        avg_v = round(float(np.mean(fin)), 3) if fin.size > 0 else None
        min_v = round(float(np.min(fin)), 3) if fin.size > 0 else None
        max_v = round(float(np.max(fin)), 3) if fin.size > 0 else None
        meta = meta_by_col.get(col_name, {})
        is_flag = bool(meta.get("is_flag", False))
        tripped = bool(is_flag and max_v is not None and max_v >= 0.5)
        label = str(meta.get("label") or col_name)
        if tripped:
            any_tripped = True
            tripped_labels.append(label)
        sensors_out.append(
            {
                "col": col_name,
                "id": str(meta.get("id") or col_name),
                "label": label,
                "group": str(meta.get("group") or ""),
                "sub_group": str(meta.get("sub_group") or ""),
                "unit": str(meta.get("unit") or ""),
                "type_key": str(meta.get("type_key") or "8"),
                "is_flag": is_flag,
                "avg": avg_v,
                "min": min_v,
                "max": max_v,
                "tripped": tripped,
            }
        )

    return {
        "version": 1,
        "sample_count": int(sample_count),
        "duration_s": dur_s,
        "any_tripped": any_tripped,
        "tripped_labels": tripped_labels,
        "sensors": sensors_out,
    }


def write_hwinfo_series(
    conn: sqlite3.Connection,
    capture_id: int,
    columns_dict: Mapping[str, np.ndarray | Sequence[Any]],
    *,
    sensor_meta: Sequence[Mapping[str, Any]] | None = None,
    summary: Mapping[str, Any] | None = None,
    dtype_hints: Mapping[str, str] | None = None,
    level: int = 6,
) -> int:
    """Encode and upsert an HWiNFO64 REST telemetry series into `sat_hwinfo_series`."""
    hints: dict[str, str] = {"elapsed_s": "<f8"}
    for col_name in columns_dict:
        if col_name != "elapsed_s":
            hints[col_name] = "<f4"
    if dtype_hints:
        hints.update(dtype_hints)

    sample_count, columns_json, payload = encode_series(columns_dict, dtype_hints=hints, level=level)
    enriched_cols_json = _enrich_hwinfo_columns_json(columns_json, sensor_meta)
    eff_summary = (
        dict(summary)
        if summary is not None
        else _build_default_hwinfo_summary(columns_dict, sensor_meta, sample_count)
    )
    summary_json = json.dumps(eff_summary, separators=(",", ":"), ensure_ascii=False)

    conn.execute(
        """
        INSERT OR REPLACE INTO sat_hwinfo_series (
            capture_id, sample_count, format_version, columns_json, summary_json, payload
        ) VALUES (?, ?, ?, ?, ?, ?);
        """,
        (
            int(capture_id),
            int(sample_count),
            int(FORMAT_VERSION),
            enriched_cols_json,
            summary_json,
            sqlite3.Binary(payload),
        ),
    )
    return int(sample_count)


def _decode_hwinfo_row(
    capture_id: int,
    sample_count: int,
    columns_json: str,
    summary_json: str,
    payload: bytes | memoryview,
    columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    schema = json.loads(columns_json)
    sensor_meta: list[dict[str, Any]] = []
    id_to_col: dict[str, str] = {}
    for entry in schema:
        cname = str(entry.get("name") or "")
        if cname == "elapsed_s":
            continue
        meta = {
            "col": cname,
            "id": str(entry.get("id") or cname),
            "label": str(entry.get("label") or cname),
            "group": str(entry.get("group") or ""),
            "sub_group": str(entry.get("sub_group") or ""),
            "unit": str(entry.get("unit") or ""),
            "type_key": str(entry.get("type_key") or "8"),
            "is_flag": bool(entry.get("is_flag", False)),
        }
        sensor_meta.append(meta)
        id_to_col[meta["id"]] = cname

    select_cols: list[str] | None = None
    if columns is not None:
        resolved: list[str] = []
        for c in columns:
            c_str = str(c)
            mapped = id_to_col.get(c_str, c_str)
            if mapped not in resolved:
                resolved.append(mapped)
        select_cols = resolved

    arrays = decode_series(columns_json, payload, int(sample_count), select_columns=select_cols)
    try:
        summary = json.loads(summary_json) if summary_json else {}
    except Exception:
        summary = {}
    return {
        "capture_id": int(capture_id),
        "sample_count": int(sample_count),
        "columns": arrays,
        "sensor_meta": sensor_meta,
        "summary": summary if isinstance(summary, dict) else {},
    }


def _has_hwinfo_table(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = 'sat_hwinfo_series';"
        ).fetchone()
        is not None
    )


def read_hwinfo_series(
    conn: sqlite3.Connection,
    capture_id: int,
    columns: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """Decode one capture's compressed HWiNFO telemetry series (or None if absent)."""
    if not _has_hwinfo_table(conn):
        return None
    row = conn.execute(
        """
        SELECT sample_count, columns_json, summary_json, payload
        FROM sat_hwinfo_series
        WHERE capture_id = ?;
        """,
        (int(capture_id),),
    ).fetchone()
    if row is None:
        return None
    return _decode_hwinfo_row(
        int(capture_id),
        int(row[0]),
        str(row[1]),
        str(row[2]),
        row[3],
        columns=columns,
    )


def read_hwinfo_series_bulk(
    conn: sqlite3.Connection,
    capture_ids: Sequence[int],
    columns: Sequence[str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Decode multiple captures' compressed HWiNFO series in chunked batches."""
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq or not _has_hwinfo_table(conn):
        return {}
    out: dict[int, dict[str, Any]] = {}
    cur = conn.cursor()
    cur.row_factory = None
    for i in range(0, len(uniq), 500):
        chunk = uniq[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for cap_id, sample_count, columns_json, summary_json, payload in cur.execute(
            f"""
            SELECT capture_id, sample_count, columns_json, summary_json, payload
            FROM sat_hwinfo_series
            WHERE capture_id IN ({ph})
            ORDER BY capture_id ASC;
            """,
            chunk,
        ):
            out[int(cap_id)] = _decode_hwinfo_row(
                int(cap_id),
                int(sample_count),
                str(columns_json),
                str(summary_json),
                payload,
                columns=columns,
            )
    return out


def read_hwinfo_summaries(
    conn: sqlite3.Connection,
    capture_ids: Sequence[int],
) -> dict[int, dict[str, Any]]:
    """Read compact `summary_json` metadata for `capture_ids` without touching `payload` BLOBs."""
    uniq = sorted({int(c) for c in capture_ids if c is not None})
    if not uniq:
        return {}
    tables = {
        str(r[0])
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name = 'sat_hwinfo_series';"
        ).fetchall()
    }
    if "sat_hwinfo_series" not in tables:
        return {}
    out: dict[int, dict[str, Any]] = {}
    cur = conn.cursor()
    cur.row_factory = None
    for i in range(0, len(uniq), 500):
        chunk = uniq[i : i + 500]
        ph = ", ".join("?" for _ in chunk)
        for cap_id, sample_count, summary_json in cur.execute(
            f"""
            SELECT capture_id, sample_count, summary_json
            FROM sat_hwinfo_series
            WHERE capture_id IN ({ph})
            ORDER BY capture_id ASC;
            """,
            chunk,
        ):
            try:
                parsed = json.loads(str(summary_json)) if summary_json else {}
            except Exception:
                parsed = {}
            if not isinstance(parsed, dict):
                parsed = {}
            parsed.setdefault("sample_count", int(sample_count or 0))
            out[int(cap_id)] = parsed
    return out


def get_hwinfo_storage_stats(conn: sqlite3.Connection) -> dict[str, int]:
    """Return HWiNFO capture count, tick count, and compressed payload bytes (metadata-only SQL)."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name = 'sat_hwinfo_series';"
    ).fetchone()
    if not row:
        return {"hwinfo_captures": 0, "hwinfo_ticks": 0, "hwinfo_bytes": 0}
    agg = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(sample_count), 0), COALESCE(SUM(LENGTH(payload)), 0) "
        "FROM sat_hwinfo_series;"
    ).fetchone()
    if not agg:
        return {"hwinfo_captures": 0, "hwinfo_ticks": 0, "hwinfo_bytes": 0}
    return {
        "hwinfo_captures": int(agg[0] or 0),
        "hwinfo_ticks": int(agg[1] or 0),
        "hwinfo_bytes": int(agg[2] or 0),
    }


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
    if "sat_osltt_waveform" in tables:
        wf_row = conn.execute(
            "SELECT COUNT(DISTINCT capture_id), COUNT(*), COALESCE(SUM(sample_count), 0), "
            "COALESCE(SUM(LENGTH(adc_blob)), 0) FROM sat_osltt_waveform;"
        ).fetchone()
        wf_caps = int(wf_row[0] or 0) if wf_row else 0
        wf_shots = int(wf_row[1] or 0) if wf_row else 0
        wf_samples = int(wf_row[2] or 0) if wf_row else 0
        wf_bytes = int(wf_row[3] or 0) if wf_row else 0
    else:
        wf_caps = wf_shots = wf_samples = wf_bytes = 0
    sc_caps, sc_ticks, sc_bytes = (
        _agg(
            "SELECT COUNT(*), COALESCE(SUM(tick_count), 0), COALESCE(SUM(LENGTH(series_blob)), 0) "
            "FROM sat_sc_telemetry_series;"
        )
        if "sat_sc_telemetry_series" in tables
        else (0, 0, 0)
    )
    hw_caps, hw_ticks, hw_bytes = (
        _agg(
            "SELECT COUNT(*), COALESCE(SUM(sample_count), 0), COALESCE(SUM(LENGTH(payload)), 0) "
            "FROM sat_hwinfo_series;"
        )
        if "sat_hwinfo_series" in tables
        else (0, 0, 0)
    )
    pso_caps, pso_events, pso_bytes = (
        _agg(
            "SELECT COUNT(*), COALESCE(SUM(event_count), 0), COALESCE(SUM(LENGTH(payload)), 0) "
            "FROM sat_pm_pso_series;"
        )
        if "sat_pm_pso_series" in tables
        else (0, 0, 0)
    )

    total_bytes = pm_bytes + cfx_bytes + ft_bytes + wf_bytes + sc_bytes + hw_bytes + pso_bytes
    total_samples = pm_frames + cfx_frames + ft_frames + wf_samples + sc_ticks + hw_ticks + pso_events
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
        "hwinfo_captures": hw_caps,
        "hwinfo_ticks": hw_ticks,
        "hwinfo_bytes": hw_bytes,
        "pso_captures": pso_caps,
        "pso_events": pso_events,
        "pso_bytes": pso_bytes,
        "total_compressed_bytes": total_bytes,
        "total_compressed_samples": total_samples,
    }
