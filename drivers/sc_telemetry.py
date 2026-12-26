"""Optional, fail-soft Star Citizen Local Telemetry gRPC client (sc.game.telemetry.v1, SDK sc-5.0.4).

Connects to Star Citizen's local gRPC telemetry stream (default 127.0.0.1:2942) with
``authorization: Bearer <passphrase>`` metadata, downsamples the ~20-30 Hz stream to ~1 Hz
snapshots + context-change ticks, and aggregates them into Data Vault satellite payloads
(``sat_sc_telemetry_meta`` and ``sat_sc_telemetry_series``).

Security: never logs or returns the user's telemetry passphrase in plaintext.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
import json
import logging
import math
import threading
import time
from typing import Any, Callable

import numpy as np

from analysis.sc_telemetry import SC_SDK_VERSION, SC_SERIES_ENCODING, encode_sc_series
from parsers._common import parse_finite_float as _finite_float

logger = logging.getLogger(__name__)

DEFAULT_SC_ENDPOINT = "127.0.0.1:2942"

try:
    import grpc
    from drivers.sc_proto.v5_0_4.sc.game.telemetry.v1 import api_pb2, api_pb2_grpc, types_pb2

    HAS_SC_TELEMETRY = True
except Exception:  # pragma: no cover - optional runtime dependency fallback
    grpc = None  # type: ignore[assignment]
    api_pb2 = None  # type: ignore[assignment]
    api_pb2_grpc = None  # type: ignore[assignment]
    types_pb2 = None  # type: ignore[assignment]
    HAS_SC_TELEMETRY = False


@dataclass
class SCConnectionStatus:
    connected: bool
    debug_info_enabled: bool
    endpoint: str
    status_code: str = "UNKNOWN"
    message: str = ""
    shard_id: str | None = None
    shard_name: str | None = None
    game_mode: str | None = None
    game_state: str | None = None
    location_hierarchy: str | None = None
    vehicle_name: str | None = None
    server_fps: float | None = None
    ping_ms: float | None = None
    client_fps: float | None = None


@dataclass
class SCTelemetryCaptureResult:
    meta: dict[str, Any]
    series_ticks: list[dict[str, Any]]
    series_blob: bytes
    encoding: str = SC_SERIES_ENCODING
    tick_count: int = 0


def is_star_citizen_target(
    *,
    target_exe: str | None = None,
    app_title: str | None = None,
    running_exe: str | None = None,
) -> bool:
    """Return True if the active target process or application title appears to be Star Citizen."""
    for exe in (running_exe, target_exe):
        norm = str(exe or "").strip().lower()
        if norm in ("starcitizen.exe", "starcitizen") or norm.endswith("\\starcitizen.exe") or norm.endswith("/starcitizen.exe"):
            return True
    title = str(app_title or "").strip().lower()
    return "star citizen" in title


def _auth_metadata(passphrase: str) -> list[tuple[str, str]]:
    # Case-sensitive "Bearer " prefix per sc.game.telemetry.v1 api.proto
    token = str(passphrase or "").strip()
    return [("authorization", f"Bearer {token}")]


def _enum_name(enum_cls: Any, value: int, prefix: str) -> str | None:
    if not value or enum_cls is None:
        return None
    try:
        name = str(enum_cls.Name(int(value)))
    except Exception:
        return None
    if not name or name.endswith("_UNSPECIFIED"):
        return None
    if prefix and name.startswith(prefix):
        return name[len(prefix) :]
    return name


def _has_field(msg: Any, field_name: str) -> bool:
    if msg is None:
        return False
    try:
        return bool(msg.HasField(field_name))
    except (ValueError, AttributeError):
        return getattr(msg, field_name, None) is not None


def extract_tick_from_response(resp: Any, *, t_rel_s: float = 0.0) -> dict[str, Any]:
    """Safely extract a normalized flat tick dict from a ``TelemetryStreamResponse`` protobuf.

    Guards all optional sub-messages with ``HasField`` / ``getattr`` so partial frames
    (main menu, loading, on-foot without vehicle, debug info disabled) never raise.
    """
    tick: dict[str, Any] = {
        "t_rel_s": round(float(t_rel_s), 3),
        "sequence": None,
        "game_time_unix_ms": None,
        "debug_present": False,
        "game_state": None,
        "menu_open": False,
        "game_mode": None,
        "shard_id": None,
        "shard_name": None,
        "location_hierarchy": None,
        "jurisdiction": None,
        "armistice_zone": None,
        "locomotion_state": None,
        "crew_role": None,
        "vehicle_name": None,
        "vehicle_class": None,
        "vehicle_manufacturer": None,
        "vehicle_type": None,
        "master_mode": None,
        "server_fps": None,
        "server_min_frame_ms": None,
        "server_max_frame_ms": None,
        "server_hitch_count": None,
        "ping_ms": None,
        "packet_loss_percent": None,
        "bits_per_second_in": None,
        "bits_per_second_out": None,
        "sc_client_fps": None,
        "sc_frame_time_ms": None,
        "sc_main_thread_ms": None,
        "sc_render_thread_ms": None,
        "sc_gpu_ms": None,
        "vram_used_mb": None,
        "vram_budget_mb": None,
    }

    if resp is None:
        return tick

    if _has_field(resp, "header"):
        hdr = resp.header
        seq = getattr(hdr, "sequence", None)
        if seq is not None:
            tick["sequence"] = int(seq)
        gt = getattr(hdr, "game_time_unix_ms", None)
        if gt:
            tick["game_time_unix_ms"] = int(gt)

    if _has_field(resp, "game"):
        game = resp.game
        tick["game_state"] = _enum_name(
            getattr(types_pb2, "GameState", None),
            int(getattr(game, "state", 0) or 0),
            "GAME_STATE_",
        )
        tick["menu_open"] = bool(getattr(game, "menu_open", False))
        gm = str(getattr(game, "game_mode", "") or "").strip()
        if gm:
            tick["game_mode"] = gm

        if _has_field(game, "debug"):
            dbg = game.debug
            tick["debug_present"] = True
            fps_v = _finite_float(getattr(dbg, "fps", None))
            if fps_v is not None and fps_v > 0.0:
                tick["sc_client_fps"] = round(fps_v, 2)
            ft_v = _finite_float(getattr(dbg, "frame_time_ms", None))
            if ft_v is not None and ft_v > 0.0:
                tick["sc_frame_time_ms"] = round(ft_v, 3)
            mt_v = _finite_float(getattr(dbg, "main_thread_ms", None))
            if mt_v is not None and mt_v >= 0.0:
                tick["sc_main_thread_ms"] = round(mt_v, 3)
            rt_v = _finite_float(getattr(dbg, "render_thread_ms", None))
            if rt_v is not None and rt_v >= 0.0:
                tick["sc_render_thread_ms"] = round(rt_v, 3)
            if _has_field(dbg, "gpu_ms"):
                gpu_v = _finite_float(getattr(dbg, "gpu_ms", None))
                if gpu_v is not None and gpu_v >= 0.0:
                    tick["sc_gpu_ms"] = round(gpu_v, 3)

            if _has_field(dbg, "vram"):
                vram = dbg.vram
                used = getattr(vram, "used_mb", None)
                budget = getattr(vram, "budget_mb", None)
                if used is not None and int(used) > 0:
                    tick["vram_used_mb"] = int(used)
                if budget is not None and int(budget) > 0:
                    tick["vram_budget_mb"] = int(budget)

            if _has_field(dbg, "network"):
                net = dbg.network
                ping_v = _finite_float(getattr(net, "ping_ms", None))
                if ping_v is not None and ping_v >= 0.0:
                    tick["ping_ms"] = round(ping_v, 2)
                loss_v = _finite_float(getattr(net, "packet_loss_percent", None))
                if loss_v is not None and loss_v >= 0.0:
                    tick["packet_loss_percent"] = round(loss_v, 3)
                bps_in = getattr(net, "bits_per_second_in", None)
                bps_out = getattr(net, "bits_per_second_out", None)
                if bps_in is not None:
                    tick["bits_per_second_in"] = int(bps_in)
                if bps_out is not None:
                    tick["bits_per_second_out"] = int(bps_out)

            if _has_field(dbg, "server"):
                srv = dbg.server
                sfps = _finite_float(getattr(srv, "fps", None))
                if sfps is not None and sfps >= 0.0:
                    tick["server_fps"] = round(sfps, 2)
                smin = _finite_float(getattr(srv, "min_frame_time_ms", None))
                if smin is not None and smin >= 0.0:
                    tick["server_min_frame_ms"] = round(smin, 3)
                smax = _finite_float(getattr(srv, "max_frame_time_ms", None))
                if smax is not None and smax >= 0.0:
                    tick["server_max_frame_ms"] = round(smax, 3)
                hitch = getattr(srv, "hitch_count", None)
                if hitch is not None:
                    tick["server_hitch_count"] = int(hitch)

            if _has_field(dbg, "shard_id"):
                sid = str(getattr(dbg, "shard_id", "") or "").strip()
                if sid:
                    tick["shard_id"] = sid
            if _has_field(dbg, "shard_name"):
                sname = str(getattr(dbg, "shard_name", "") or "").strip()
                if sname:
                    tick["shard_name"] = sname

    if _has_field(resp, "actor"):
        actor = resp.actor
        if _has_field(actor, "state"):
            ast = actor.state
            tick["locomotion_state"] = _enum_name(
                getattr(types_pb2, "ActorLocomotionState", None),
                int(getattr(ast, "locomotion", 0) or 0),
                "ACTOR_LOCOMOTION_STATE_",
            )
            tick["crew_role"] = _enum_name(
                getattr(types_pb2, "ActorCrewRole", None),
                int(getattr(ast, "crew_role", 0) or 0),
                "ACTOR_CREW_ROLE_",
            )
            if _has_field(ast, "location"):
                loc = ast.location
                names: list[str] = []
                for ln in getattr(loc, "hierarchy", ()) or ():
                    disp = str(getattr(ln, "display_name", "") or "").strip()
                    lid = str(getattr(ln, "id", "") or "").strip()
                    val = disp or lid
                    if val:
                        names.append(val)
                if names:
                    tick["location_hierarchy"] = " > ".join(names)
                if _has_field(loc, "jurisdiction"):
                    jur = loc.jurisdiction
                    j_disp = str(getattr(jur, "display_name", "") or "").strip()
                    j_id = str(getattr(jur, "id", "") or "").strip()
                    if j_disp or j_id:
                        tick["jurisdiction"] = j_disp or j_id
                tick["armistice_zone"] = bool(getattr(loc, "armistice_zone", False))

    if _has_field(resp, "vehicle"):
        veh = resp.vehicle
        if _has_field(veh, "state"):
            vst = veh.state
            v_name = str(getattr(vst, "name", "") or "").strip()
            v_cls = str(getattr(vst, "class_name", "") or "").strip()
            v_mfg = str(getattr(vst, "manufacturer", "") or "").strip()
            if v_name:
                tick["vehicle_name"] = v_name
            if v_cls:
                tick["vehicle_class"] = v_cls
            if v_mfg:
                tick["vehicle_manufacturer"] = v_mfg
            tick["vehicle_type"] = _enum_name(
                getattr(types_pb2, "VehicleType", None),
                int(getattr(vst, "type", 0) or 0),
                "VEHICLE_TYPE_",
            )
            if _has_field(vst, "master_mode"):
                mm = vst.master_mode
                tick["master_mode"] = _enum_name(
                    getattr(types_pb2, "VehicleMasterMode", None),
                    int(getattr(mm, "mode", 0) or 0),
                    "VEHICLE_MASTER_MODE_",
                )

    return tick


def _context_signature(tick: dict[str, Any]) -> tuple[Any, ...]:
    return (
        tick.get("shard_id"),
        tick.get("location_hierarchy"),
        tick.get("vehicle_name"),
        tick.get("game_mode"),
        tick.get("locomotion_state"),
        tick.get("menu_open"),
        tick.get("debug_present"),
    )


def _mode_value(values: Sequence[Any]) -> Any:
    filtered = [v for v in values if v is not None and v != ""]
    if not filtered:
        return None
    counts = Counter(filtered)
    best = max(counts.values())
    for item in filtered:
        if counts[item] == best:
            return item
    return filtered[0]


def _mean_opt(values: Sequence[float | int | None], digits: int = 3) -> float | None:
    arr = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not arr:
        return None
    return round(float(sum(arr) / len(arr)), digits)


def _min_opt(values: Sequence[float | int | None], digits: int = 3) -> float | None:
    arr = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not arr:
        return None
    return round(float(min(arr)), digits)


def _max_opt(values: Sequence[float | int | None], digits: int = 3) -> float | None:
    arr = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not arr:
        return None
    return round(float(max(arr)), digits)


def _pct_opt(values: Sequence[float | int | None], q: float, digits: int = 3) -> float | None:
    arr = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not arr:
        return None
    return round(float(np.percentile(arr, q)), digits)


def _compact_series_tick(tick: dict[str, Any]) -> dict[str, Any]:
    """Keep only compact timeline fields for ``sat_sc_telemetry_series`` storage."""
    keys = (
        "t_rel_s",
        "game_time_unix_ms",
        "shard_id",
        "server_fps",
        "server_min_frame_ms",
        "server_max_frame_ms",
        "server_hitch_count",
        "ping_ms",
        "packet_loss_percent",
        "bits_per_second_in",
        "bits_per_second_out",
        "sc_client_fps",
        "sc_frame_time_ms",
        "sc_main_thread_ms",
        "sc_render_thread_ms",
        "sc_gpu_ms",
        "vram_used_mb",
        "vram_budget_mb",
        "menu_open",
        "location_hierarchy",
        "vehicle_name",
    )
    return {k: tick[k] for k in keys if tick.get(k) is not None or k in ("t_rel_s", "menu_open")}


def aggregate_sc_ticks(
    ticks: Sequence[dict[str, Any]],
    *,
    sdk_version: str = SC_SDK_VERSION,
) -> SCTelemetryCaptureResult | None:
    """Aggregate recorded ~1 Hz Star Citizen ticks into Data Vault meta + compressed series payloads."""
    if not ticks:
        return None

    tick_list = list(ticks)
    n = len(tick_list)
    debug_enabled = 1 if any(bool(t.get("debug_present")) for t in tick_list) else 0

    unique_shards = list(dict.fromkeys(str(t["shard_id"]) for t in tick_list if t.get("shard_id")))
    unique_locs = list(dict.fromkeys(str(t["location_hierarchy"]) for t in tick_list if t.get("location_hierarchy")))
    unique_vehicles = list(dict.fromkeys(str(t["vehicle_name"]) for t in tick_list if t.get("vehicle_name")))
    unique_modes = list(dict.fromkeys(str(t["game_mode"]) for t in tick_list if t.get("game_mode")))

    armistice_vals = [1 if t["armistice_zone"] else 0 for t in tick_list if t.get("armistice_zone") is not None]
    armistice_mode = int(_mode_value(armistice_vals)) if armistice_vals else None

    menu_open_pct = round(100.0 * sum(1 for t in tick_list if t.get("menu_open")) / n, 2)

    hitch_vals = [int(t["server_hitch_count"]) for t in tick_list if t.get("server_hitch_count") is not None]
    hitch_total = int(sum(hitch_vals)) if hitch_vals else None

    vram_budgets = [float(t["vram_budget_mb"]) for t in tick_list if t.get("vram_budget_mb") is not None]
    vram_budget_val = round(float(np.median(vram_budgets)), 1) if vram_budgets else None

    extra: dict[str, Any] = {
        "changed_flags": {
            "shard_changed": len(unique_shards) > 1,
            "location_changed": len(unique_locs) > 1,
            "vehicle_changed": len(unique_vehicles) > 1,
            "game_mode_changed": len(unique_modes) > 1,
        },
        "game_state": _mode_value([t.get("game_state") for t in tick_list]),
        "vehicle_manufacturer": _mode_value([t.get("vehicle_manufacturer") for t in tick_list]),
        "vehicle_type": _mode_value([t.get("vehicle_type") for t in tick_list]),
        "crew_role": _mode_value([t.get("crew_role") for t in tick_list]),
    }
    if len(unique_shards) > 1:
        extra["unique_shards"] = unique_shards
    if len(unique_locs) > 1:
        extra["unique_locations"] = unique_locs
    extra_clean = {k: v for k, v in extra.items() if v is not None}

    meta: dict[str, Any] = {
        "sdk_version": sdk_version,
        "debug_info_enabled": debug_enabled,
        "sample_count": n,
        "shard_id": _mode_value([t.get("shard_id") for t in tick_list]),
        "shard_name": _mode_value([t.get("shard_name") for t in tick_list]),
        "game_mode": _mode_value([t.get("game_mode") for t in tick_list]),
        "location_hierarchy": _mode_value([t.get("location_hierarchy") for t in tick_list]),
        "jurisdiction": _mode_value([t.get("jurisdiction") for t in tick_list]),
        "armistice_zone": armistice_mode,
        "locomotion_state": _mode_value([t.get("locomotion_state") for t in tick_list]),
        "vehicle_name": _mode_value([t.get("vehicle_name") for t in tick_list]),
        "vehicle_class": _mode_value([t.get("vehicle_class") for t in tick_list]),
        "master_mode": _mode_value([t.get("master_mode") for t in tick_list]),
        "menu_open_pct": menu_open_pct,
        "server_fps_avg": _mean_opt([t.get("server_fps") for t in tick_list], 2),
        "server_fps_min": _min_opt([t.get("server_fps") for t in tick_list], 2),
        "server_fps_p05": _pct_opt([t.get("server_fps") for t in tick_list], 5.0, 2),
        "server_min_frame_ms_avg": _mean_opt([t.get("server_min_frame_ms") for t in tick_list], 3),
        "server_max_frame_ms_max": _max_opt([t.get("server_max_frame_ms") for t in tick_list], 3),
        "server_hitch_count_total": hitch_total,
        "ping_ms_avg": _mean_opt([t.get("ping_ms") for t in tick_list], 2),
        "ping_ms_max": _max_opt([t.get("ping_ms") for t in tick_list], 2),
        "packet_loss_pct_avg": _mean_opt([t.get("packet_loss_percent") for t in tick_list], 3),
        "packet_loss_pct_max": _max_opt([t.get("packet_loss_percent") for t in tick_list], 3),
        "bps_in_avg": _mean_opt([t.get("bits_per_second_in") for t in tick_list], 1),
        "bps_out_avg": _mean_opt([t.get("bits_per_second_out") for t in tick_list], 1),
        "sc_client_fps_avg": _mean_opt([t.get("sc_client_fps") for t in tick_list], 2),
        "sc_frame_time_ms_avg": _mean_opt([t.get("sc_frame_time_ms") for t in tick_list], 3),
        "sc_main_thread_ms_avg": _mean_opt([t.get("sc_main_thread_ms") for t in tick_list], 3),
        "sc_render_thread_ms_avg": _mean_opt([t.get("sc_render_thread_ms") for t in tick_list], 3),
        "sc_gpu_ms_avg": _mean_opt([t.get("sc_gpu_ms") for t in tick_list], 3),
        "vram_used_mb_avg": _mean_opt([t.get("vram_used_mb") for t in tick_list], 1),
        "vram_budget_mb": vram_budget_val,
        "raw_extra_json": json.dumps(extra_clean, separators=(",", ":"), sort_keys=True),
    }

    compact_ticks = [_compact_series_tick(t) for t in tick_list]
    blob = encode_sc_series(compact_ticks)
    return SCTelemetryCaptureResult(
        meta=meta,
        series_ticks=compact_ticks,
        series_blob=blob,
        encoding=SC_SERIES_ENCODING,
        tick_count=len(compact_ticks),
    )


def _describe_grpc_error(exc: Exception, endpoint: str) -> tuple[str, str]:
    """Map a gRPC exception into (status_code_name, sanitized_user_message)."""
    code_name = "ERROR"
    if hasattr(exc, "code") and callable(exc.code):
        try:
            code_obj = exc.code()
            code_name = str(getattr(code_obj, "name", code_obj) or "ERROR")
        except Exception:
            code_name = "ERROR"

    if code_name == "UNAVAILABLE":
        return (
            code_name,
            f"Star Citizen telemetry unavailable on {endpoint} (is Star Citizen running with Local Telemetry enabled?).",
        )
    if code_name == "UNAUTHENTICATED":
        return (
            code_name,
            "Authentication failed (check your Star Citizen Comms Telemetry passphrase).",
        )
    if code_name == "RESOURCE_EXHAUSTED":
        return (
            code_name,
            "Rate-limited by Star Citizen telemetry server — wait 1–2s and verify passphrase.",
        )
    if code_name == "DEADLINE_EXCEEDED":
        return (
            code_name,
            f"Timed out waiting for telemetry frames from {endpoint}.",
        )
    return (code_name, f"Star Citizen telemetry error ({code_name}) on {endpoint}.")


class StarCitizenTelemetryCollector:
    """Capture-synchronized, fail-soft Star Citizen gRPC telemetry collector.

    All gRPC streaming runs on a dedicated daemon background thread with bounded tick memory
    and clean cancellation on ``stop()``. Errors never propagate into OSLTT / PresentMon captures.
    """

    def __init__(
        self,
        *,
        stub_factory: Callable[[Any], Any] | None = None,
        channel_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._stub_factory = stub_factory
        self._channel_factory = channel_factory
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_call: Any = None
        self._active_channel: Any = None
        self._recording = False
        self._ticks: deque[dict[str, Any]] = deque(maxlen=3600)
        self._last_error: str | None = None
        self._last_status: str = "IDLE"
        self._t0: float = 0.0
        self._t0_anchor_mono: float | None = None

    def _open_channel_and_stub(self, endpoint: str) -> tuple[Any, Any]:
        if not HAS_SC_TELEMETRY and self._channel_factory is None and self._stub_factory is None:
            raise RuntimeError("grpcio / Star Citizen protobuf stubs are not available.")
        if self._channel_factory is not None:
            channel = self._channel_factory(endpoint)
        else:
            channel = grpc.insecure_channel(
                endpoint,
                options=[
                    ("grpc.enable_retries", 0),
                    ("grpc.keepalive_permit_without_calls", 0),
                ],
            )
        if self._stub_factory is not None:
            stub = self._stub_factory(channel)
        else:
            stub = api_pb2_grpc.GameTelemetryServiceStub(channel)
        return channel, stub

    def test_connection(
        self,
        endpoint: str = DEFAULT_SC_ENDPOINT,
        passphrase: str = "",
        timeout_s: float = 2.5,
    ) -> SCConnectionStatus:
        """Probe Star Citizen Local Telemetry, reading 1–2 frames to report live context & debug status."""
        ep = str(endpoint or DEFAULT_SC_ENDPOINT).strip() or DEFAULT_SC_ENDPOINT
        if not HAS_SC_TELEMETRY and self._stub_factory is None:
            return SCConnectionStatus(
                connected=False,
                debug_info_enabled=False,
                endpoint=ep,
                status_code="UNAVAILABLE",
                message="grpcio or Star Citizen proto stubs are not installed.",
            )

        channel = None
        call = None
        try:
            channel, stub = self._open_channel_and_stub(ep)
            req = api_pb2.TelemetryStreamRequest() if api_pb2 is not None else None
            call = stub.TelemetryStream(
                req,
                metadata=_auth_metadata(passphrase),
                timeout=max(0.5, float(timeout_s)),
            )
            best_tick: dict[str, Any] | None = None
            frames_read = 0
            for resp in call:
                tick = extract_tick_from_response(resp, t_rel_s=0.0)
                best_tick = tick
                frames_read += 1
                if tick.get("debug_present") or frames_read >= 2:
                    break

            if best_tick is None:
                return SCConnectionStatus(
                    connected=False,
                    debug_info_enabled=False,
                    endpoint=ep,
                    status_code="EMPTY",
                    message=f"Stream on {ep} closed without sending a frame.",
                )

            dbg_on = bool(best_tick.get("debug_present"))
            if dbg_on:
                msg = "Connected"
            else:
                msg = (
                    "Connected (Debug Info OFF — enable Game Telemetry Debug Info / "
                    "server.game.telemetry.debug.displayinfo = 1)"
                )
            return SCConnectionStatus(
                connected=True,
                debug_info_enabled=dbg_on,
                endpoint=ep,
                status_code="OK",
                message=msg,
                shard_id=best_tick.get("shard_id"),
                shard_name=best_tick.get("shard_name"),
                game_mode=best_tick.get("game_mode"),
                game_state=best_tick.get("game_state"),
                location_hierarchy=best_tick.get("location_hierarchy"),
                vehicle_name=best_tick.get("vehicle_name"),
                server_fps=best_tick.get("server_fps"),
                ping_ms=best_tick.get("ping_ms"),
                client_fps=best_tick.get("sc_client_fps"),
            )
        except Exception as exc:
            code_name, msg = _describe_grpc_error(exc, ep)
            return SCConnectionStatus(
                connected=False,
                debug_info_enabled=False,
                endpoint=ep,
                status_code=code_name,
                message=msg,
            )
        finally:
            if call is not None and hasattr(call, "cancel"):
                try:
                    call.cancel()
                except Exception:
                    pass
            if channel is not None and hasattr(channel, "close"):
                try:
                    channel.close()
                except Exception:
                    pass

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
            }

    def start(
        self,
        endpoint: str = DEFAULT_SC_ENDPOINT,
        passphrase: str = "",
        *,
        sample_interval_s: float = 1.0,
        max_ticks: int = 3600,
        on_status: Callable[[str, str], None] | None = None,
        on_health: Callable[[str, str], None] | None = None,
    ) -> bool:
        """Start background recording of Star Citizen telemetry (fail-soft; never raises)."""
        if not HAS_SC_TELEMETRY and self._stub_factory is None:
            self._set_error("UNAVAILABLE", "Star Citizen gRPC telemetry dependencies unavailable.", on_status, on_health)
            return False

        # Ensure any previous stream is cancelled cleanly before starting a new one
        if self.is_recording():
            self.stop(timeout_s=1.0, discard=True)

        ep = str(endpoint or DEFAULT_SC_ENDPOINT).strip() or DEFAULT_SC_ENDPOINT
        interval = max(0.1, float(sample_interval_s))
        cap_ticks = max(10, int(max_ticks))

        stop_ev = threading.Event()
        with self._lock:
            self._stop_event = stop_ev
            self._ticks = deque(maxlen=cap_ticks)
            self._last_error = None
            self._last_status = "CONNECTING"
            self._recording = True
            self._t0 = time.monotonic()
            self._t0_anchor_mono = None

        t = threading.Thread(
            target=self._stream_worker,
            args=(ep, passphrase, interval, on_status, on_health, stop_ev),
            name="sc-telemetry-stream",
            daemon=True,
        )
        with self._lock:
            self._thread = t
        t.start()
        return True

    def rebase_t0(self, anchor_mono: float) -> None:
        """Anchor ``t_rel_s = 0.0`` to an external monotonic clock (e.g. PresentMon recording start).

        Does not bake any engine EMA lag compensation; purely removes startup clock skew
        between the gRPC poller and PresentMon's first recorded frame.
        """
        t0 = float(anchor_mono)
        with self._lock:
            self._t0 = t0
            self._t0_anchor_mono = t0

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

    def _set_error(
        self,
        code_name: str,
        msg: str,
        on_status: Callable[[str, str], None] | None,
        on_health: Callable[[str, str], None] | None = None,
    ) -> None:
        with self._lock:
            self._last_status = code_name
            self._last_error = msg
        logger.warning("Star Citizen telemetry (%s): %s", code_name, msg)
        self._notify_health(on_health, "offline" if code_name == "UNAVAILABLE" else "error", code_name)
        if on_status is not None:
            try:
                on_status("WARNING", msg)
            except Exception:
                pass

    def _stream_worker(
        self,
        endpoint: str,
        passphrase: str,
        sample_interval_s: float,
        on_status: Callable[[str, str], None] | None,
        on_health: Callable[[str, str], None] | None,
        stop_ev: threading.Event,
    ) -> None:
        channel = None
        call = None
        last_recorded_mono = -1e9
        last_seq: int | None = None
        last_ctx: tuple[Any, ...] | None = None
        warned_debug_off = False
        had_error = False
        me = threading.current_thread()
        try:
            channel, stub = self._open_channel_and_stub(endpoint)
            req = api_pb2.TelemetryStreamRequest() if api_pb2 is not None else None
            call = stub.TelemetryStream(req, metadata=_auth_metadata(passphrase))
            with self._lock:
                if stop_ev.is_set() or self._thread is not me:
                    if hasattr(call, "cancel"):
                        call.cancel()
                    return
                self._active_channel = channel
                self._active_call = call
                self._last_status = "STREAMING"
            self._notify_health(on_health, "recording", "")

            for resp in call:
                if stop_ev.is_set():
                    break
                now = time.monotonic()
                with self._lock:
                    t0_ref = self._t0
                t_rel = max(0.0, now - t0_ref)
                try:
                    tick = extract_tick_from_response(resp, t_rel_s=t_rel)
                except Exception as parse_exc:
                    logger.warning("Star Citizen telemetry frame parse warning: %s", parse_exc)
                    continue
                tick["_t_mono"] = now

                seq = tick.get("sequence")
                if seq is not None and seq == last_seq:
                    continue
                last_seq = seq

                ctx = _context_signature(tick)
                should_record = (
                    last_ctx is None
                    or ctx != last_ctx
                    or (now - last_recorded_mono) >= sample_interval_s
                )
                if should_record:
                    with self._lock:
                        if self._thread is me:
                            self._ticks.append(tick)
                    last_recorded_mono = now
                    last_ctx = ctx
                    if not tick.get("debug_present") and not warned_debug_off:
                        warned_debug_off = True
                        if on_status is not None:
                            try:
                                on_status(
                                    "INFO",
                                    "SC Telemetry connected (Debug Info OFF — enable server.game.telemetry.debug.displayinfo = 1 for sFPS/ping).",
                                )
                            except Exception:
                                pass
        except Exception as exc:
            if not stop_ev.is_set():
                had_error = True
                code_name, msg = _describe_grpc_error(exc, endpoint)
                self._set_error(code_name, msg, on_status, on_health)
        finally:
            if call is not None and hasattr(call, "cancel"):
                try:
                    call.cancel()
                except Exception:
                    pass
            if channel is not None and hasattr(channel, "close"):
                try:
                    channel.close()
                except Exception:
                    pass
            ended_cleanly = False
            with self._lock:
                if self._active_call is call:
                    self._active_call = None
                if self._active_channel is channel:
                    self._active_channel = None
                if self._thread is me:
                    self._recording = False
                    if self._last_status == "STREAMING":
                        self._last_status = "IDLE"
                        ended_cleanly = not had_error
            if ended_cleanly:
                self._notify_health(on_health, "standby", "")

    def stop(
        self,
        *,
        timeout_s: float = 1.5,
        discard: bool = False,
        anchor_mono: float | None = None,
    ) -> SCTelemetryCaptureResult | None:
        """Cancel the gRPC stream cleanly and return aggregated meta + compressed series (or None).

        If ``anchor_mono`` is supplied (or ``rebase_t0`` was called during recording), each tick's
        ``t_rel_s`` is rebased to ``tick_mono - anchor_mono`` and pre-roll ticks occurring before
        capture start (``t_rel_s < -0.05``) are discarded cleanly before aggregation.
        """
        with self._lock:
            self._stop_event.set()
            call = self._active_call
            channel = self._active_channel
            thread = self._thread
        if call is not None and hasattr(call, "cancel"):
            try:
                call.cancel()
            except Exception:
                pass
        if channel is not None and hasattr(channel, "close"):
            try:
                channel.close()
            except Exception:
                pass
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.1, float(timeout_s)))

        with self._lock:
            self._thread = None
            self._active_call = None
            self._active_channel = None
            self._recording = False
            ticks = [] if discard else list(self._ticks)
            eff_anchor = float(anchor_mono) if anchor_mono is not None else self._t0_anchor_mono
            self._ticks.clear()
            self._t0_anchor_mono = None
            if self._last_status in ("CONNECTING", "STREAMING"):
                self._last_status = "IDLE"

        if discard or not ticks:
            return None

        if eff_anchor is not None:
            rebased: list[dict[str, Any]] = []
            for tick in ticks:
                t_mono = tick.get("_t_mono")
                if t_mono is None:
                    rebased.append(tick)
                    continue
                delta_s = float(t_mono) - eff_anchor
                if delta_s < -0.05:
                    # Pre-roll tick recorded while waiting for PresentMon swapchain lock
                    continue
                t_copy = dict(tick)
                t_copy["t_rel_s"] = round(max(0.0, delta_s), 3)
                rebased.append(t_copy)
            rebased.sort(key=lambda item: float(item.get("t_rel_s") or 0.0))
            ticks = rebased
            if not ticks:
                return None

        try:
            return aggregate_sc_ticks(ticks)
        except Exception as exc:
            logger.warning("Star Citizen telemetry aggregation failed (ignored): %s", exc)
            return None
