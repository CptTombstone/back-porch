"""Unified self-describing columnar binary + zlib codec for cold time-series storage.

Stores homogeneous per-frame / per-tick columns as contiguous little-endian NumPy byte
blocks concatenated and compressed with zlib (level 6), accompanied by a compact JSON
column schema (`columns_json`). Only stdlib (`json`, `zlib`) + `numpy` are used.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any
import zlib

import numpy as np


FORMAT_VERSION = 1

_CANONICAL_DTYPES: dict[str, str] = {
    "f4": "<f4",
    "<f4": "<f4",
    "float32": "<f4",
    "f8": "<f8",
    "<f8": "<f8",
    "float64": "<f8",
    "i1": "<i1",
    "|i1": "<i1",
    "<i1": "<i1",
    "int8": "<i1",
    "bool": "<i1",
    "u1": "<u1",
    "|u1": "<u1",
    "<u1": "<u1",
    "uint8": "<u1",
    "i2": "<i2",
    "<i2": "<i2",
    "int16": "<i2",
    "u2": "<u2",
    "<u2": "<u2",
    "uint16": "<u2",
    "i4": "<i4",
    "<i4": "<i4",
    "int32": "<i4",
    "u4": "<u4",
    "<u4": "<u4",
    "uint32": "<u4",
    "i8": "<i8",
    "<i8": "<i8",
    "int64": "<i8",
    "u8": "<u8",
    "<u8": "<u8",
    "uint64": "<u8",
}

_CATEGORY_HINTS: frozenset[str] = frozenset({"category", "categorical", "str", "string"})


def _normalize_dtype_token(token: str) -> str:
    raw = str(token or "").strip().lower()
    if raw in _CATEGORY_HINTS:
        return "category"
    if raw in _CANONICAL_DTYPES:
        return _CANONICAL_DTYPES[raw]
    raise ValueError(f"Unsupported series_codec dtype: {token!r}")


def _is_categorical_input(values: np.ndarray | Sequence[Any], hint: str | None) -> bool:
    if hint is not None:
        return _normalize_dtype_token(hint) == "category"
    if isinstance(values, np.ndarray):
        if values.dtype.kind in ("U", "S"):
            return True
        if values.dtype == object:
            return any(isinstance(v, str) for v in values.tolist())
        return False
    return any(isinstance(v, str) for v in values)


def _infer_numeric_dtype(values: np.ndarray | Sequence[Any]) -> str:
    if isinstance(values, np.ndarray):
        k = values.dtype.kind
        sz = values.dtype.itemsize
        if k == "b":
            return "<i1"
        if k == "f":
            return "<f4" if sz <= 4 else "<f8"
        if k == "i":
            return {1: "<i1", 2: "<i2", 4: "<i4", 8: "<i8"}.get(sz, "<i4")
        if k == "u":
            return {1: "<u1", 2: "<u2", 4: "<u4", 8: "<u8"}.get(sz, "<u4")
        # object array without strings (e.g., floats with None)
        return "<f4"

    if len(values) == 0:
        return "<f4"
    has_none = False
    has_float = False
    has_non_bool_int = False
    min_int = 0
    max_int = 0
    for v in values:
        if v is None:
            has_none = True
        elif isinstance(v, bool):
            continue
        elif isinstance(v, (int, np.integer)):
            iv = int(v)
            if not has_non_bool_int:
                min_int = max_int = iv
                has_non_bool_int = True
            else:
                if iv < min_int:
                    min_int = iv
                if iv > max_int:
                    max_int = iv
        elif isinstance(v, (float, np.floating)):
            has_float = True
        else:
            has_float = True

    if has_float or has_none:
        return "<f4"
    if not has_non_bool_int:
        return "<i1"
    if -2147483648 <= min_int and max_int <= 2147483647:
        return "<i4"
    return "<i8"


def _encode_categorical_column(values: np.ndarray | Sequence[Any]) -> tuple[list[str], np.ndarray]:
    items = values.tolist() if isinstance(values, np.ndarray) else list(values)
    cat_to_idx: dict[str, int] = {}
    categories: list[str] = []
    codes = np.empty(len(items), dtype="<i2")
    for i, item in enumerate(items):
        if item is None:
            codes[i] = -1
            continue
        s = str(item)
        idx = cat_to_idx.get(s)
        if idx is None:
            idx = len(categories)
            if idx > 32767:
                raise ValueError(
                    f"Categorical column exceeded int16 limit (32768 distinct values) at {s!r}."
                )
            cat_to_idx[s] = idx
            categories.append(s)
        codes[i] = idx
    return categories, codes


def _encode_numeric_column(values: np.ndarray | Sequence[Any], dtype_str: str) -> np.ndarray:
    np_dtype = np.dtype(dtype_str)
    if isinstance(values, np.ndarray) and values.dtype != object:
        if np_dtype.kind in ("i", "u") and values.dtype.kind == "f":
            # Guard NaN/Inf in float ndarrays before integer cast (avoids undefined -2^31 sentinel)
            clean_f = np.where(np.isfinite(values), values, 0.0)
            arr = np.ascontiguousarray(clean_f, dtype=np_dtype)
        else:
            arr = np.ascontiguousarray(values, dtype=np_dtype)
    elif np_dtype.kind == "f":
        seq = values.tolist() if isinstance(values, np.ndarray) else values
        cleaned = [np.nan if v is None else float(v) for v in seq]
        arr = np.ascontiguousarray(cleaned, dtype=np_dtype)
    else:
        seq = values.tolist() if isinstance(values, np.ndarray) else values
        cleaned_i: list[int] = []
        for v in seq:
            if v is None:
                cleaned_i.append(0)
            elif isinstance(v, (float, np.floating)):
                fv = float(v)
                cleaned_i.append(0 if not np.isfinite(fv) else int(fv))
            else:
                cleaned_i.append(int(v))
        arr = np.ascontiguousarray(cleaned_i, dtype=np_dtype)
    if arr.ndim != 1:
        raise ValueError(f"Column array must be 1-D, got shape {arr.shape}.")
    return arr


def encode_series(
    columns: Mapping[str, np.ndarray | Sequence[Any]],
    dtype_hints: Mapping[str, str] | None = None,
    level: int = 6,
) -> tuple[int, str, bytes]:
    """Encode columnar time-series arrays into `(sample_count, columns_json, zlib_payload)`.

    Each column is packed contiguously in little-endian byte order so zlib compresses
    repeated values, smooth frametimes, and NaN pads effectively.
    """
    if not isinstance(columns, Mapping):
        raise TypeError("columns must be a mapping of column_name -> 1-D sequence or ndarray.")

    hints = dict(dtype_hints or {})
    sample_count: int | None = None
    schema: list[dict[str, Any]] = []
    raw_chunks: list[bytes] = []

    for col_name, col_vals in columns.items():
        if not isinstance(col_name, str) or not col_name:
            raise ValueError(f"Invalid column name: {col_name!r}")
        if isinstance(col_vals, np.ndarray):
            if col_vals.ndim != 1:
                raise ValueError(f"Column {col_name!r} must be 1-D, got shape {col_vals.shape}.")
            col_len = int(col_vals.shape[0])
        else:
            col_len = len(col_vals)

        if sample_count is None:
            sample_count = col_len
        elif col_len != sample_count:
            raise ValueError(
                f"Column {col_name!r} has length {col_len}, expected {sample_count}."
            )

        hint = hints.get(col_name)
        if _is_categorical_input(col_vals, hint):
            categories, codes = _encode_categorical_column(col_vals)
            schema.append({"name": col_name, "dtype": "<i2", "categories": categories})
            raw_chunks.append(codes.tobytes())
        else:
            dtype_str = (
                _normalize_dtype_token(hint)
                if hint is not None
                else _infer_numeric_dtype(col_vals)
            )
            arr = _encode_numeric_column(col_vals, dtype_str)
            schema.append({"name": col_name, "dtype": dtype_str})
            raw_chunks.append(arr.tobytes())

    final_count = 0 if sample_count is None else int(sample_count)
    columns_json = json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    raw = b"".join(raw_chunks) if final_count > 0 else b""
    payload = zlib.compress(raw, level=int(level))
    return final_count, columns_json, payload


def decode_series(
    columns_json: str,
    payload: bytes | memoryview,
    sample_count: int,
    select_columns: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Decode a compressed columnar series BLOB into a dict of 1-D NumPy arrays.

    - Validates decompressed byte length against `sum(itemsize * sample_count)`.
    - Supports `select_columns` to slice only requested columns out of the buffer.
    - Handles `sample_count == 0` gracefully.
    """
    n = int(sample_count)
    if n < 0:
        raise ValueError(f"Invalid negative sample_count: {n}")

    try:
        schema = json.loads(columns_json)
    except Exception as exc:
        raise ValueError(f"Corrupted columns_json metadata: {exc}") from exc
    if not isinstance(schema, list):
        raise ValueError("columns_json must decode to a JSON list of column descriptors.")

    col_specs: list[tuple[str, np.dtype[Any], list[str] | None, int]] = []
    seen_names: set[str] = set()
    offset = 0
    for entry in schema:
        if not isinstance(entry, dict) or "name" not in entry or "dtype" not in entry:
            raise ValueError(f"Invalid column descriptor in columns_json: {entry!r}")
        name = str(entry["name"])
        if name in seen_names:
            raise ValueError(f"Duplicate column name {name!r} in columns_json.")
        seen_names.add(name)
        dtype_tok = _normalize_dtype_token(str(entry["dtype"]))
        if dtype_tok == "category":
            raise ValueError(f"Column {name!r} schema must store explicit index dtype '<i2', not 'category'.")
        np_dtype = np.dtype(dtype_tok)
        cats_raw = entry.get("categories")
        cats: list[str] | None = None
        if cats_raw is not None:
            if not isinstance(cats_raw, list):
                raise ValueError(f"Column {name!r} categories must be a list.")
            if np_dtype.kind not in ("i", "u"):
                raise ValueError(f"Column {name!r} with categories must use integer index dtype, got {dtype_tok!r}.")
            cats = [str(c) for c in cats_raw]
        col_specs.append((name, np_dtype, cats, offset))
        offset += int(np_dtype.itemsize) * n

    expected_bytes = offset

    try:
        raw = zlib.decompress(bytes(payload))
    except Exception as exc:
        raise ValueError(f"Corrupted compressed series payload: {exc}") from exc

    if len(raw) != expected_bytes:
        raise ValueError(
            f"Decompressed series byte length {len(raw)} does not match expected "
            f"{expected_bytes} bytes for sample_count={n}."
        )

    wanted = set(select_columns) if select_columns is not None else None
    result: dict[str, np.ndarray] = {}

    for name, np_dtype, cats, col_offset in col_specs:
        if wanted is not None and name not in wanted:
            continue
        if n == 0:
            if cats is not None:
                result[name] = np.empty(0, dtype=object)
            else:
                result[name] = np.empty(0, dtype=np_dtype)
            continue

        sliced = np.frombuffer(raw, dtype=np_dtype, count=n, offset=col_offset)
        if cats is not None:
            n_cats = len(cats)
            codes = sliced.astype(np.int64, copy=False)
            bad = (codes < -1) | (codes >= n_cats)
            if np.any(bad):
                bad_code = int(codes[np.flatnonzero(bad)[0]])
                raise ValueError(
                    f"Category index {bad_code} out of range for column {name!r} (len={n_cats})."
                )
            lut = np.empty(n_cats + 1, dtype=object)
            lut[0] = None
            for ci, label in enumerate(cats, start=1):
                lut[ci] = label
            result[name] = lut[codes + 1]
        else:
            result[name] = np.array(sliced, dtype=np_dtype, copy=True)

    return result
