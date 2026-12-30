"""Read-only HWiNFO64 REST API client (v8.70+) and capture-synchronized background poller.

Strictly read-only against HWiNFO64: ONLY issues ``GET /api/ping``, ``GET /api/sensors/sdb``,
and ``GET /api/sensors/read``. Never calls ``/api/sensors/filter/*`` or ``/api/sensors/logging/*``
so Back Porch never mutates the user's HWiNFO desktop Sensor Status window.

Uses Python stdlib (``http.client``, ``ssl``, ``json``, ``urllib.parse``) + ``numpy``.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import http.client
import json
import logging
import math
import socket
import ssl
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit

import numpy as np


logger = logging.getLogger(__name__)

DEFAULT_HWINFO_BASE_URL = "http://127.0.0.1:8085"
DEFAULT_HWINFO_POLL_MS = 1000
DEFAULT_HWINFO_TIMEOUT_S = 1.0

# Per-endpoint supported `"Version"` ranges (min, max) inclusive per HWiNFO_REST_API_SKILL.md
SDB_SUPPORTED_VERSION_RANGE: tuple[int, int] = (1, 1)
READ_SUPPORTED_VERSION_RANGE: tuple[int, int] = (1, 1)

# HWiNFO SENSOR_ENTRY_TYPE mapping
HWINFO_TYPE_NAMES: dict[str, str] = {
    "0": "NONE",
    "1": "TEMP",
    "2": "VOLT",
    "3": "FAN",
    "4": "CURRENT",
    "5": "POWER",
    "6": "CLOCK",
    "7": "USAGE",
    "8": "OTHER",
}

_READ_TIMING_KEYS: frozenset[str] = frozenset(
    {
        "Version",
        "Timestamp RS",
        "Timestamp",
        "Timestamp RE",
        "Timestamp RS ms",
        "Timestamp ms",
        "Timestamp RE ms",
    }
)

_SDB_LEAF_META_KEYS: frozenset[str] = frozenset(
    {
        "hide",
        "monitoring",
        "logging",
        "Unit",
        "Tooltip",
        "tSensorLocation",
        "tReadingLocation",
        "tReadingType",
    }
)


class HWiNFOError(RuntimeError):
    """Base error for HWiNFO64 REST API operations."""


class HWiNFOConnectionError(HWiNFOError):
    """Raised when the HWiNFO64 REST API server cannot be reached or times out."""


class HWiNFOAPIError(HWiNFOError):
    """Raised when HWiNFO64 returns a non-200 HTTP status or malformed response."""

    def __init__(self, status: int, message: str) -> None:
        self.status = int(status)
        self.api_message = str(message)
        super().__init__(f"HWiNFO API HTTP {self.status}: {self.api_message}")


class HWiNFOVersionError(HWiNFOError):
    """Raised when root 'Version' is missing, not an integer, or outside supported range."""


@dataclass(frozen=True)
class PingResult:
    pong: bool
    server_t_ms: float
    rtt_ms: float
    offset_ms: float


@dataclass(frozen=True)
class ClockSyncResult:
    offset_ms: float
    rtt_ms: float
    server_t_ms: float
    samples: int


@dataclass(frozen=True)
class SDBReading:
    reading_id: str
    raw_sensor: str
    sensor_label: str
    group_path: str
    group_label: str
    raw_reading: str
    reading_label: str
    type_key: str
    unit: str
    tooltip: str
    hide: int
    monitoring: int
    logging_flag: int
    active: bool


@dataclass(frozen=True)
class ReadValue:
    reading_id: str
    raw_sensor: str
    group_path: str
    raw_reading: str
    type_key: str
    raw_value: str
    value: float
    is_flag: bool


@dataclass(frozen=True)
class ReadSnapshot:
    version: int
    timestamp_rs_ms: float | None
    timestamp_ms: float | None
    timestamp_re_ms: float | None
    readings: dict[str, ReadValue]


@dataclass
class HWiNFOConnectionStatus:
    connected: bool
    base_url: str
    rtt_ms: float | None = None
    offset_ms: float | None = None
    active_sensor_count: int = 0
    total_sensor_count: int = 0
    message: str = ""
    error_code: str = ""


@dataclass
class HWiNFOCaptureResult:
    sample_count: int
    columns: dict[str, np.ndarray]
    sensor_meta: list[dict[str, Any]]
    summary: dict[str, Any]
    clock_offset_ms: float = 0.0
    clock_rtt_ms: float | None = None


def make_reading_id(
    raw_sensor: str,
    group_path: str,
    raw_reading: str,
    type_key: str,
) -> str:
    """Build stable canonical reading ID preserving exact raw HWiNFO JSON keys."""
    return f"{raw_sensor}||{group_path}||{raw_reading}||{type_key}"


def parse_reading_value(raw_val: Any) -> tuple[float, bool]:
    """Parse an HWiNFO formatted ``Value`` string into ``(float_value, is_flag)``.

    - Strips thousands commas (``"19,324"`` -> ``19324.0``).
    - Maps ``"Yes"`` -> ``(1.0, True)`` and ``"No"`` -> ``(0.0, True)``.
    - Falls back to ``(nan, False)`` for unparseable or missing values.
    """
    if raw_val is None:
        return float("nan"), False
    if isinstance(raw_val, bool):
        return (1.0 if raw_val else 0.0), True
    if isinstance(raw_val, (int, float)):
        fv = float(raw_val)
        return (fv if math.isfinite(fv) else float("nan")), False
    txt = str(raw_val).strip()
    if not txt:
        return float("nan"), False
    low = txt.lower()
    if low == "yes":
        return 1.0, True
    if low == "no":
        return 0.0, True
    cleaned = txt.replace(",", "")
    try:
        fv = float(cleaned)
        return (fv if math.isfinite(fv) else float("nan")), False
    except ValueError:
        return float("nan"), False


def validate_payload_version(
    payload: Any,
    *,
    endpoint_name: str,
    supported_range: tuple[int, int],
) -> int:
    """Strictly validate root ``Version`` integer against ``supported_range`` (inclusive)."""
    if not isinstance(payload, Mapping):
        raise HWiNFOVersionError(f"{endpoint_name}: expected JSON object payload.")
    if "Version" not in payload:
        raise HWiNFOVersionError(f"{endpoint_name}: required root 'Version' is missing.")
    ver = payload["Version"]
    if not isinstance(ver, int) or isinstance(ver, bool):
        raise HWiNFOVersionError(f"{endpoint_name}: root 'Version' must be an integer, got {ver!r}.")
    min_v, max_v = supported_range
    if ver < min_v or ver > max_v:
        raise HWiNFOVersionError(
            f"{endpoint_name}: unsupported 'Version' {ver} (supported: {min_v}..{max_v})."
        )
    return int(ver)


def _is_numeric_type_key(key: str) -> bool:
    return bool(key) and key.isdigit()


def parse_sdb(payload: Mapping[str, Any]) -> list[SDBReading]:
    """Validate and recursively flatten a ``GET /api/sensors/sdb`` JSON payload."""
    validate_payload_version(
        payload,
        endpoint_name="GET /api/sensors/sdb",
        supported_range=SDB_SUPPORTED_VERSION_RANGE,
    )
    out: list[SDBReading] = []

    def _walk(
        raw_sensor: str,
        sensor_label: str,
        node: Mapping[str, Any],
        path_parts: list[str],
        parent_active: bool,
    ) -> None:
        # Respect direct group-level flags if present on an intermediate object
        node_active = parent_active
        if "hide" in node:
            try:
                node_hide = int(node.get("hide", 0))
            except (TypeError, ValueError):
                node_hide = 0
            try:
                node_mon = int(node.get("monitoring", 1))
            except (TypeError, ValueError):
                node_mon = 1
            if node_hide == 1 or node_mon == 0:
                node_active = False

        for key, val in node.items():
            if key in _SDB_LEAF_META_KEYS or not isinstance(val, Mapping):
                continue
            if _is_numeric_type_key(key) and "hide" in val and path_parts:
                raw_reading = path_parts[-1]
                group_parts = path_parts[:-1]
                group_path = " / ".join(group_parts)
                group_label = " / ".join(p.strip() for p in group_parts if p.strip())
                try:
                    hide_i = int(val.get("hide", 0))
                except (TypeError, ValueError):
                    hide_i = 0
                try:
                    mon_i = int(val.get("monitoring", 1))
                except (TypeError, ValueError):
                    mon_i = 1
                try:
                    log_i = int(val.get("logging", 0))
                except (TypeError, ValueError):
                    log_i = 0
                # Spec rule: hide == 1 forces monitoring == 0 and omits from /read
                if hide_i == 1:
                    mon_i = 0
                active = bool(node_active and hide_i == 0 and mon_i == 1)
                unit = str(val.get("Unit") or "").strip()
                tooltip = str(val.get("Tooltip") or "").strip()
                rid = make_reading_id(raw_sensor, group_path, raw_reading, key)
                out.append(
                    SDBReading(
                        reading_id=rid,
                        raw_sensor=raw_sensor,
                        sensor_label=sensor_label,
                        group_path=group_path,
                        group_label=group_label,
                        raw_reading=raw_reading,
                        reading_label=raw_reading.strip(),
                        type_key=key,
                        unit=unit,
                        tooltip=tooltip,
                        hide=hide_i,
                        monitoring=mon_i,
                        logging_flag=log_i,
                        active=active,
                    )
                )
            else:
                _walk(raw_sensor, sensor_label, val, [*path_parts, key], node_active)

    for top_key, top_val in payload.items():
        if top_key == "Version" or not isinstance(top_val, Mapping):
            continue
        raw_sensor = str(top_key)
        _walk(raw_sensor, raw_sensor.strip(), top_val, [], True)

    return out


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def parse_read(payload: Mapping[str, Any]) -> ReadSnapshot:
    """Validate and recursively flatten a ``GET /api/sensors/read`` JSON payload."""
    ver = validate_payload_version(
        payload,
        endpoint_name="GET /api/sensors/read",
        supported_range=READ_SUPPORTED_VERSION_RANGE,
    )
    ts_rs_ms = _opt_float(payload.get("Timestamp RS ms"))
    ts_ms = _opt_float(payload.get("Timestamp ms"))
    ts_re_ms = _opt_float(payload.get("Timestamp RE ms"))
    readings: dict[str, ReadValue] = {}

    def _walk(raw_sensor: str, node: Mapping[str, Any], path_parts: list[str]) -> None:
        for key, val in node.items():
            if not isinstance(val, Mapping):
                continue
            if _is_numeric_type_key(key) and "Value" in val and path_parts:
                raw_reading = path_parts[-1]
                group_path = " / ".join(path_parts[:-1])
                raw_str = "" if val.get("Value") is None else str(val.get("Value"))
                num_val, is_flag = parse_reading_value(val.get("Value"))
                rid = make_reading_id(raw_sensor, group_path, raw_reading, key)
                readings[rid] = ReadValue(
                    reading_id=rid,
                    raw_sensor=raw_sensor,
                    group_path=group_path,
                    raw_reading=raw_reading,
                    type_key=key,
                    raw_value=raw_str,
                    value=num_val,
                    is_flag=is_flag,
                )
            else:
                _walk(raw_sensor, val, [*path_parts, key])

    for top_key, top_val in payload.items():
        if top_key in _READ_TIMING_KEYS or not isinstance(top_val, Mapping):
            continue
        _walk(str(top_key), top_val, [])

    return ReadSnapshot(
        version=ver,
        timestamp_rs_ms=ts_rs_ms,
        timestamp_ms=ts_ms,
        timestamp_re_ms=ts_re_ms,
        readings=readings,
    )


def normalize_base_url(base_url: str | None) -> str:
    raw = str(base_url or "").strip().rstrip("/")
    if not raw:
        return DEFAULT_HWINFO_BASE_URL
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlsplit(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Unsupported HWiNFO URL scheme: {parsed.scheme!r} (expected http or https).")
    if not parsed.hostname:
        raise ValueError(f"Invalid HWiNFO base URL: {base_url!r}")
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    port_part = f":{parsed.port}" if parsed.port is not None else ""
    base_path = parsed.path.rstrip("/")
    return f"{parsed.scheme.lower()}://{host}{port_part}{base_path}"


class HWiNFOClient:
    """Persistent keep-alive read-only HTTP(S) client for HWiNFO64 REST API.

    ONLY supports ``GET /api/ping``, ``GET /api/sensors/sdb``, and ``GET /api/sensors/read``.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_HWINFO_BASE_URL,
        *,
        verify_tls: bool = False,
        timeout_s: float = DEFAULT_HWINFO_TIMEOUT_S,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.base_url = normalize_base_url(base_url)
        self.verify_tls = bool(verify_tls)
        self.timeout_s = max(0.2, float(timeout_s))
        self._clock_fn = clock_fn or time.time

        parsed = urlsplit(self.base_url)
        self._scheme = parsed.scheme.lower()
        self._host = str(parsed.hostname)
        self._port = int(parsed.port or (443 if self._scheme == "https" else 80))
        self._path_prefix = parsed.path.rstrip("/")

        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def _build_connection(self) -> http.client.HTTPConnection:
        if self._scheme == "https":
            ctx = ssl.create_default_context() if self.verify_tls else ssl._create_unverified_context()
            return http.client.HTTPSConnection(
                self._host,
                self._port,
                timeout=self.timeout_s,
                context=ctx,
            )
        return http.client.HTTPConnection(
            self._host,
            self._port,
            timeout=self.timeout_s,
        )

    def _close_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def __enter__(self) -> HWiNFOClient:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _get_json(self, api_path: str) -> dict[str, Any]:
        full_path = f"{self._path_prefix}{api_path}"
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    if self._conn is None:
                        self._conn = self._build_connection()
                    self._conn.request(
                        "GET",
                        full_path,
                        headers={
                            "Connection": "keep-alive",
                            "Accept": "application/json",
                            "User-Agent": "BackPorch-HWiNFO-Client/1.0",
                        },
                    )
                    resp = self._conn.getresponse()
                    status = int(resp.status)
                    body_bytes = resp.read()
                    if resp.will_close:
                        self._close_locked()
                    break
                except (
                    http.client.RemoteDisconnected,
                    http.client.BadStatusLine,
                    http.client.CannotSendRequest,
                    ConnectionResetError,
                    BrokenPipeError,
                ) as exc:
                    self._close_locked()
                    last_exc = exc
                    if attempt == 0:
                        continue
                    raise HWiNFOConnectionError(
                        f"Connection to HWiNFO at {self.base_url} dropped: {exc}"
                    ) from exc
                except ssl.SSLError as exc:
                    self._close_locked()
                    raise HWiNFOConnectionError(
                        f"TLS error connecting to HWiNFO at {self.base_url} "
                        f"(disable TLS verification for HWiNFO's self-signed cert): {exc}"
                    ) from exc
                except (ConnectionRefusedError, TimeoutError, socket.timeout, OSError) as exc:
                    self._close_locked()
                    raise HWiNFOConnectionError(
                        f"HWiNFO REST API unreachable at {self.base_url} ({exc}). "
                        "Verify HWiNFO64 Sensor Status + REST API server is running "
                        "(note: HWiNFO's free-tier REST server stops after 12 hours)."
                    ) from exc
                except http.client.HTTPException as exc:
                    self._close_locked()
                    raise HWiNFOConnectionError(
                        f"HWiNFO HTTP protocol error at {self.base_url}: {exc}"
                    ) from exc
            else:
                raise HWiNFOConnectionError(
                    f"Failed reaching HWiNFO at {self.base_url}: {last_exc}"
                )

        body_text = body_bytes.decode("utf-8", errors="replace").strip()

        # Check HTTP status BEFORE calling json.loads() (spec notes plain-text 404 & 503 bodies exist)
        if status != 200:
            err_msg = body_text or f"HTTP {status}"
            if body_text.startswith("{"):
                try:
                    err_obj = json.loads(body_text)
                    if isinstance(err_obj, dict) and err_obj.get("error"):
                        err_msg = str(err_obj["error"])
                except json.JSONDecodeError:
                    pass
            raise HWiNFOAPIError(status=status, message=err_msg)

        try:
            parsed = json.loads(body_text)
        except json.JSONDecodeError as exc:
            raise HWiNFOAPIError(status=status, message=f"Malformed JSON response: {exc}") from exc
        if not isinstance(parsed, dict):
            raise HWiNFOAPIError(status=status, message="Expected JSON object root.")
        return parsed

    def ping(self) -> PingResult:
        t0_ms = float(self._clock_fn()) * 1000.0
        data = self._get_json("/api/ping")
        t3_ms = float(self._clock_fn()) * 1000.0
        if not data.get("pong"):
            raise HWiNFOAPIError(status=200, message="Unexpected /api/ping response (missing pong=true).")
        server_t = _opt_float(data.get("t"))
        if server_t is None:
            raise HWiNFOAPIError(status=200, message="Unexpected /api/ping response (missing numeric 't').")
        rtt_ms = max(0.0, t3_ms - t0_ms)
        offset_ms = server_t - (t0_ms + t3_ms) / 2.0
        return PingResult(
            pong=True,
            server_t_ms=server_t,
            rtt_ms=rtt_ms,
            offset_ms=offset_ms,
        )

    def measure_clock_offset(self, samples: int = 3) -> ClockSyncResult:
        """Call ``GET /api/ping`` ``samples`` times and pick the minimum-RTT offset."""
        n = max(1, int(samples))
        best: PingResult | None = None
        for _ in range(n):
            res = self.ping()
            if best is None or res.rtt_ms < best.rtt_ms:
                best = res
        assert best is not None
        return ClockSyncResult(
            offset_ms=best.offset_ms,
            rtt_ms=best.rtt_ms,
            server_t_ms=best.server_t_ms,
            samples=n,
        )

    def get_sdb(self) -> list[SDBReading]:
        raw = self._get_json("/api/sensors/sdb")
        return parse_sdb(raw)

    def get_read(self) -> ReadSnapshot:
        raw = self._get_json("/api/sensors/read")
        return parse_read(raw)

    def test_connection(self) -> HWiNFOConnectionStatus:
        """Non-destructive health check: ``/api/ping`` (clock sync) + ``/api/sensors/sdb``."""
        try:
            sync = self.measure_clock_offset(samples=3)
            sdb = self.get_sdb()
            active_cnt = sum(1 for r in sdb if r.active)
            return HWiNFOConnectionStatus(
                connected=True,
                base_url=self.base_url,
                rtt_ms=round(sync.rtt_ms, 2),
                offset_ms=round(sync.offset_ms, 2),
                active_sensor_count=active_cnt,
                total_sensor_count=len(sdb),
                message=f"Connected · RTT {sync.rtt_ms:.1f} ms · {active_cnt} active sensors",
            )
        except HWiNFOVersionError as exc:
            return HWiNFOConnectionStatus(
                connected=False,
                base_url=self.base_url,
                message=str(exc),
                error_code="VERSION_ERROR",
            )
        except HWiNFOAPIError as exc:
            return HWiNFOConnectionStatus(
                connected=False,
                base_url=self.base_url,
                message=str(exc),
                error_code=f"HTTP_{exc.status}",
            )
        except HWiNFOConnectionError as exc:
            return HWiNFOConnectionStatus(
                connected=False,
                base_url=self.base_url,
                message=str(exc),
                error_code="UNREACHABLE",
            )
        except Exception as exc:
            return HWiNFOConnectionStatus(
                connected=False,
                base_url=self.base_url,
                message=f"Unexpected error: {exc}",
                error_code="ERROR",
            )


def build_hwinfo_capture_result(
    ticks: Sequence[tuple[float, dict[str, tuple[float, bool]]]],
    *,
    selected_sensor_ids: Sequence[str],
    sdb_by_id: Mapping[str, SDBReading],
    anchor_epoch_s: float,
    clock_offset_ms: float = 0.0,
    clock_rtt_ms: float | None = None,
) -> HWiNFOCaptureResult | None:
    """Aggregate deduplicated HWiNFO ticks into columnar arrays + compact ``summary_json``.

    Each tick is ``(tick_timestamp_ms, {reading_id: (float_val, is_flag)})``.
    Computes ``elapsed_s = (tick_timestamp_ms - clock_offset_ms) / 1000.0 - anchor_epoch_s``.
    Pre-roll ticks earlier than ``-0.5 s`` are dropped unless dropping them would leave 0 ticks.
    """
    if not ticks or not selected_sensor_ids:
        return None

    ordered_ids = list(dict.fromkeys(str(sid) for sid in selected_sensor_ids if sid))
    if not ordered_ids:
        return None

    # Convert timestamps to elapsed_s and discard early pre-roll ticks (while waiting for lock)
    rows: list[tuple[float, dict[str, tuple[float, bool]]]] = []
    all_rows: list[tuple[float, dict[str, tuple[float, bool]]]] = []
    for ts_ms, vals in ticks:
        el_s = ((float(ts_ms) - float(clock_offset_ms)) / 1000.0) - float(anchor_epoch_s)
        all_rows.append((el_s, vals))
        if el_s >= -0.5:
            rows.append((max(0.0, el_s), vals))

    if not rows:
        # Keep fallback anchored to first tick if all ticks occurred slightly before anchor
        first_el = all_rows[0][0]
        rows = [(max(0.0, el - first_el), vals) for el, vals in all_rows]

    rows.sort(key=lambda item: item[0])
    n = len(rows)
    if n == 0:
        return None

    elapsed_arr = np.asarray([r[0] for r in rows], dtype="<f8")
    columns: dict[str, np.ndarray] = {"elapsed_s": elapsed_arr}
    sensor_meta: list[dict[str, Any]] = []
    summary_sensors: list[dict[str, Any]] = []
    any_throttle_tripped = False
    tripped_labels: list[str] = []

    for col_idx, sid in enumerate(ordered_ids):
        col_name = f"s{col_idx}"
        vals_arr = np.full(n, np.nan, dtype="<f4")
        seen_flag = False
        has_any_finite = False
        for row_i, (_el, r_map) in enumerate(rows):
            entry = r_map.get(sid)
            if entry is None:
                continue
            fv, is_fl = entry
            if is_fl:
                seen_flag = True
            if math.isfinite(fv):
                vals_arr[row_i] = np.float32(fv)
                has_any_finite = True

        if not has_any_finite:
            continue

        sdb_rec = sdb_by_id.get(sid)
        if sdb_rec is not None:
            label = sdb_rec.reading_label or sid
            group = sdb_rec.sensor_label
            sub_group = sdb_rec.group_label
            unit = sdb_rec.unit
            type_key = sdb_rec.type_key
        else:
            parts = sid.split("||")
            group = parts[0].strip() if len(parts) > 0 else ""
            sub_group = parts[1].strip() if len(parts) > 1 else ""
            label = parts[2].strip() if len(parts) > 2 else sid
            type_key = parts[3] if len(parts) > 3 else "8"
            unit = ""

        finite_vals = vals_arr[np.isfinite(vals_arr)].astype(np.float64)
        avg_v = round(float(np.mean(finite_vals)), 3) if finite_vals.size > 0 else None
        min_v = round(float(np.min(finite_vals)), 3) if finite_vals.size > 0 else None
        max_v = round(float(np.max(finite_vals)), 3) if finite_vals.size > 0 else None
        tripped = bool(seen_flag and max_v is not None and max_v >= 0.5)

        if tripped:
            any_throttle_tripped = True
            tripped_labels.append(label)

        columns[col_name] = vals_arr
        meta_entry = {
            "col": col_name,
            "id": sid,
            "label": label,
            "group": group,
            "sub_group": sub_group,
            "unit": unit,
            "type_key": type_key,
            "is_flag": bool(seen_flag),
        }
        sensor_meta.append(meta_entry)
        summary_sensors.append(
            {
                **meta_entry,
                "avg": avg_v,
                "min": min_v,
                "max": max_v,
                "tripped": tripped,
            }
        )

    if not sensor_meta:
        return None

    summary: dict[str, Any] = {
        "version": 1,
        "sample_count": n,
        "duration_s": round(float(elapsed_arr[-1] - elapsed_arr[0]), 3) if n >= 2 else 0.0,
        "clock_offset_ms": round(float(clock_offset_ms), 2),
        "clock_rtt_ms": round(float(clock_rtt_ms), 2) if clock_rtt_ms is not None else None,
        "any_tripped": any_throttle_tripped,
        "tripped_labels": tripped_labels,
        "sensors": summary_sensors,
    }
    return HWiNFOCaptureResult(
        sample_count=n,
        columns=columns,
        sensor_meta=sensor_meta,
        summary=summary,
        clock_offset_ms=float(clock_offset_ms),
        clock_rtt_ms=clock_rtt_ms,
    )


class HWiNFOTelemetryCollector:
    """Capture-synchronized, fail-soft background poller for HWiNFO64 REST API.

    - Fetches ``/api/sensors/sdb`` once at capture start (falling back to cached SDB).
    - Measures clock offset via 3x ``/api/ping`` (minimum RTT).
    - Deduplicates consecutive ``/api/sensors/read`` ticks carrying the same ``Timestamp ms``.
    - Anchors ``elapsed_s`` to PresentMon's wall-clock ``t = 0`` epoch via ``rebase_t0(epoch_s)``.
    - Never raises into Live Capture; disconnects mid-run log a warning and preserve collected ticks.
    """

    def __init__(
        self,
        *,
        client_factory: Callable[[str, bool, float], HWiNFOClient] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._client_factory = client_factory
        self._clock_fn = clock_fn or time.time
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_client: HWiNFOClient | None = None
        self._recording = False
        self._last_status: str = "IDLE"
        self._last_error: str | None = None
        self._cached_sdb: dict[str, SDBReading] = {}
        self._cached_sdb_url: str = ""
        self._selected_ids: list[str] = []
        self._ticks: deque[tuple[float, dict[str, tuple[float, bool]]]] = deque(maxlen=7200)
        self._anchor_epoch_s: float | None = None
        self._start_epoch_s: float = 0.0
        self._clock_offset_ms: float = 0.0
        self._clock_rtt_ms: float | None = None
        self._last_health: HWiNFOConnectionStatus | None = None
        self._latest_full_snapshot: ReadSnapshot | None = None
        self._latest_full_snapshot_ts: float = 0.0
        self._latest_full_snapshot_url: str = ""

    def _make_client(self, base_url: str, verify_tls: bool, timeout_s: float = DEFAULT_HWINFO_TIMEOUT_S) -> HWiNFOClient:
        if self._client_factory is not None:
            return self._client_factory(base_url, verify_tls, timeout_s)
        return HWiNFOClient(base_url, verify_tls=verify_tls, timeout_s=timeout_s, clock_fn=self._clock_fn)

    def ping(
        self,
        base_url: str = DEFAULT_HWINFO_BASE_URL,
        *,
        verify_tls: bool = False,
        timeout_s: float = 0.8,
    ) -> PingResult:
        """Lightweight strictly read-only ``GET /api/ping`` reachability probe."""
        norm_url = normalize_base_url(base_url)
        client = self._make_client(norm_url, verify_tls, timeout_s)
        try:
            return client.ping()
        finally:
            client.close()

    def test_connection(
        self,
        base_url: str = DEFAULT_HWINFO_BASE_URL,
        *,
        verify_tls: bool = False,
        timeout_s: float = DEFAULT_HWINFO_TIMEOUT_S,
    ) -> HWiNFOConnectionStatus:
        norm_url = normalize_base_url(base_url)
        client = self._make_client(norm_url, verify_tls, timeout_s)
        try:
            st = client.test_connection()
        finally:
            client.close()
        with self._lock:
            self._last_health = st
        return st

    def fetch_sdb_and_read(
        self,
        base_url: str = DEFAULT_HWINFO_BASE_URL,
        *,
        verify_tls: bool = False,
        timeout_s: float = DEFAULT_HWINFO_TIMEOUT_S,
    ) -> tuple[list[SDBReading], ReadSnapshot | None]:
        """Fetch SDB (and best-effort live values for UI preview) using read-only GETs."""
        client = self._make_client(base_url, verify_tls, timeout_s)
        try:
            sdb = client.get_sdb()
            snap: ReadSnapshot | None = None
            try:
                snap = client.get_read()
            except Exception:
                snap = None
        finally:
            client.close()
        with self._lock:
            self._cached_sdb = {r.reading_id: r for r in sdb}
            self._cached_sdb_url = normalize_base_url(base_url)
            if snap is not None:
                self._latest_full_snapshot = snap
                self._latest_full_snapshot_ts = time.monotonic()
                self._latest_full_snapshot_url = self._cached_sdb_url
        return sdb, snap

    def latest_full_snapshot(self) -> tuple[ReadSnapshot | None, dict[str, SDBReading]]:
        """Return the most recent full ``ReadSnapshot`` and cached SDB without network I/O."""
        with self._lock:
            return self._latest_full_snapshot, dict(self._cached_sdb)

    def snapshot_full_once(
        self,
        *,
        base_url: str = DEFAULT_HWINFO_BASE_URL,
        verify_tls: bool = False,
        timeout_s: float = 0.6,
        max_cache_age_s: float = 15.0,
    ) -> tuple[ReadSnapshot | None, dict[str, SDBReading]]:
        """Return a fresh full ``ReadSnapshot`` + SDB using cache first, else one read-only GET.

        Strictly read-only (``GET /api/sensors/sdb`` if uncached + ``GET /api/sensors/read``).
        Never raises; returns ``(None, cached_sdb)`` if HWiNFO64 is unreachable.
        """
        try:
            norm_url = normalize_base_url(base_url)
        except ValueError:
            norm_url = DEFAULT_HWINFO_BASE_URL

        with self._lock:
            cached_snap = self._latest_full_snapshot
            cached_ts = self._latest_full_snapshot_ts
            cached_url = self._latest_full_snapshot_url
            cached_sdb = dict(self._cached_sdb)
            sdb_url = self._cached_sdb_url

        if (
            cached_snap is not None
            and cached_url == norm_url
            and (time.monotonic() - cached_ts) <= max(0.0, float(max_cache_age_s))
        ):
            return cached_snap, cached_sdb

        client = self._make_client(norm_url, bool(verify_tls), max(0.2, float(timeout_s)))
        try:
            if not cached_sdb or sdb_url != norm_url:
                try:
                    sdb_list = client.get_sdb()
                    cached_sdb = {r.reading_id: r for r in sdb_list}
                    with self._lock:
                        self._cached_sdb = dict(cached_sdb)
                        self._cached_sdb_url = norm_url
                except Exception:
                    pass
            snap = client.get_read()
            with self._lock:
                self._latest_full_snapshot = snap
                self._latest_full_snapshot_ts = time.monotonic()
                self._latest_full_snapshot_url = norm_url
            return snap, cached_sdb
        except Exception:
            return cached_snap if cached_url == norm_url else None, cached_sdb
        finally:
            client.close()

    def last_health(self) -> HWiNFOConnectionStatus | None:
        with self._lock:
            return self._last_health

    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def snapshot_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "recording": self._recording,
                "status": self._last_status,
                "tick_count": len(self._ticks),
                "last_error": self._last_error,
                "clock_offset_ms": self._clock_offset_ms,
            }

    def rebase_t0(self, anchor_epoch_s: float) -> None:
        """Anchor ``elapsed_s = 0.0`` to PresentMon Bridge's wall-clock UTC start epoch."""
        with self._lock:
            self._anchor_epoch_s = float(anchor_epoch_s)

    def start(
        self,
        *,
        base_url: str = DEFAULT_HWINFO_BASE_URL,
        selected_sensor_ids: Sequence[str],
        poll_interval_ms: int = DEFAULT_HWINFO_POLL_MS,
        verify_tls: bool = False,
        on_status: Callable[[str, str], None] | None = None,
        on_health: Callable[[str, str], None] | None = None,
    ) -> bool:
        """Start background polling of HWiNFO64 REST API (fail-soft; never raises)."""
        sel = list(dict.fromkeys(str(s) for s in selected_sensor_ids if s))
        if not sel:
            return False
        if self.is_recording():
            self.stop(timeout_s=1.0, discard=True)

        norm_url = normalize_base_url(base_url)
        interval_s = max(0.2, min(10.0, float(poll_interval_ms or DEFAULT_HWINFO_POLL_MS) / 1000.0))

        stop_ev = threading.Event()
        with self._lock:
            self._stop_event = stop_ev
            self._ticks.clear()
            self._selected_ids = sel
            self._recording = True
            self._last_status = "CONNECTING"
            self._last_error = None
            self._start_epoch_s = float(self._clock_fn())
            self._anchor_epoch_s = None
            self._clock_offset_ms = 0.0
            self._clock_rtt_ms = None

        t = threading.Thread(
            target=self._poll_worker,
            args=(norm_url, sel, interval_s, bool(verify_tls), on_status, on_health, stop_ev),
            name="hwinfo-rest-poller",
            daemon=True,
        )
        with self._lock:
            self._thread = t
        t.start()
        return True

    def _notify_health(
        self,
        on_health: Callable[[str, str], None] | None,
        state: str,
        detail: str = "",
    ) -> None:
        if on_health is not None:
            try:
                on_health(state, detail)
            except Exception:
                pass

    def _emit_warn(
        self,
        msg: str,
        on_status: Callable[[str, str], None] | None,
        on_health: Callable[[str, str], None] | None = None,
        health_detail: str = "",
    ) -> None:
        with self._lock:
            self._last_error = msg
            self._last_status = "ERROR"
        logger.warning("HWiNFO telemetry: %s", msg)
        self._notify_health(on_health, "offline", health_detail or msg)
        if on_status is not None:
            try:
                on_status("WARNING", f"HWiNFO telemetry: {msg}")
            except Exception:
                pass

    def _poll_worker(
        self,
        base_url: str,
        selected_ids: list[str],
        interval_s: float,
        verify_tls: bool,
        on_status: Callable[[str, str], None] | None,
        on_health: Callable[[str, str], None] | None,
        stop_ev: threading.Event,
    ) -> None:
        client = self._make_client(base_url, verify_tls, DEFAULT_HWINFO_TIMEOUT_S)
        sel_set = set(selected_ids)
        last_ts_ms: float | None = None
        consecutive_errors = 0
        warned_disconnect = False
        had_terminal_error = False
        me = threading.current_thread()
        with self._lock:
            if self._thread is me:
                self._active_client = client

        try:
            # 1. Clock sync via 3x /api/ping
            try:
                sync = client.measure_clock_offset(samples=3)
                with self._lock:
                    if self._thread is me:
                        self._clock_offset_ms = float(sync.offset_ms)
                        self._clock_rtt_ms = float(sync.rtt_ms)
            except Exception as exc:
                if not stop_ev.is_set():
                    had_terminal_error = True
                    self._emit_warn(f"unreachable at start ({exc})", on_status, on_health, "Unreachable")
                return

            if stop_ev.is_set():
                return

            # 2. Fetch SDB once at capture start (falling back to cached SDB if unchanged/transient error)
            try:
                sdb_list = client.get_sdb()
                with self._lock:
                    self._cached_sdb = {r.reading_id: r for r in sdb_list}
                    self._cached_sdb_url = base_url
            except Exception as exc:
                with self._lock:
                    has_cache = bool(self._cached_sdb) and self._cached_sdb_url == base_url
                if not has_cache:
                    if not stop_ev.is_set():
                        had_terminal_error = True
                        self._emit_warn(f"failed loading SDB ({exc})", on_status, on_health, "SDB error")
                    return
                logger.warning("HWiNFO SDB refresh failed; reusing cached SDB: %s", exc)

            with self._lock:
                if self._thread is me:
                    self._last_status = "POLLING"
            self._notify_health(on_health, "recording", "")

            # 3. Poll /api/sensors/read until stopped
            while not stop_ev.is_set():
                loop_start = time.monotonic()
                try:
                    snap = client.get_read()
                    with self._lock:
                        self._latest_full_snapshot = snap
                        self._latest_full_snapshot_ts = time.monotonic()
                        self._latest_full_snapshot_url = base_url
                    if consecutive_errors > 0 or warned_disconnect:
                        warned_disconnect = False
                        with self._lock:
                            if self._thread is me:
                                self._last_status = "POLLING"
                                self._last_error = None
                        self._notify_health(on_health, "recording", "")
                    consecutive_errors = 0
                    ts_ms = snap.timestamp_ms
                    if ts_ms is None:
                        ts_ms = (float(self._clock_fn()) * 1000.0) + self._clock_offset_ms
                    # Deduplicate consecutive ticks carrying the exact same Timestamp ms
                    if last_ts_ms is None or abs(ts_ms - last_ts_ms) > 1e-6:
                        last_ts_ms = ts_ms
                        filtered: dict[str, tuple[float, bool]] = {}
                        for rid in sel_set:
                            rv = snap.readings.get(rid)
                            if rv is not None:
                                filtered[rid] = (rv.value, rv.is_flag)
                        if filtered:
                            with self._lock:
                                if self._thread is me:
                                    self._ticks.append((ts_ms, filtered))
                except Exception as exc:
                    if stop_ev.is_set():
                        break
                    consecutive_errors += 1
                    if not warned_disconnect:
                        warned_disconnect = True
                        self._emit_warn(f"disconnected mid-run ({exc})", on_status, on_health, "Disconnected")
                    if consecutive_errors >= 5:
                        had_terminal_error = True
                        break

                elapsed = time.monotonic() - loop_start
                wait_s = max(0.05, interval_s - elapsed)
                stop_ev.wait(wait_s)
        finally:
            client.close()
            ended_cleanly = False
            with self._lock:
                if self._active_client is client:
                    self._active_client = None
                if self._thread is me:
                    self._recording = False
                    if self._last_status == "POLLING":
                        self._last_status = "IDLE"
                        ended_cleanly = not had_terminal_error and not warned_disconnect
                    elif self._last_status == "CONNECTING":
                        self._last_status = "IDLE"
            if ended_cleanly:
                self._notify_health(on_health, "ready", "")

    def stop(
        self,
        *,
        timeout_s: float = 1.5,
        discard: bool = False,
        anchor_epoch_s: float | None = None,
    ) -> HWiNFOCaptureResult | None:
        """Stop background polling and return aggregated capture result (or None)."""
        with self._lock:
            self._stop_event.set()
            thread = self._thread
            client = self._active_client
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.1, float(timeout_s)))

        with self._lock:
            self._thread = None
            self._active_client = None
            self._recording = False
            ticks = [] if discard else list(self._ticks)
            sel_ids = list(self._selected_ids)
            sdb_map = dict(self._cached_sdb)
            eff_anchor = (
                float(anchor_epoch_s)
                if anchor_epoch_s is not None
                else (self._anchor_epoch_s if self._anchor_epoch_s is not None else self._start_epoch_s)
            )
            offset_ms = float(self._clock_offset_ms)
            rtt_ms = self._clock_rtt_ms
            self._ticks.clear()
            self._anchor_epoch_s = None
            if self._last_status in ("CONNECTING", "POLLING"):
                self._last_status = "IDLE"

        if discard or not ticks:
            return None

        try:
            return build_hwinfo_capture_result(
                ticks,
                selected_sensor_ids=sel_ids,
                sdb_by_id=sdb_map,
                anchor_epoch_s=eff_anchor,
                clock_offset_ms=offset_ms,
                clock_rtt_ms=rtt_ms,
            )
        except Exception as exc:
            logger.warning("HWiNFO telemetry aggregation failed (ignored): %s", exc)
            return None
