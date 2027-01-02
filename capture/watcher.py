from __future__ import annotations

from collections import deque
import atexit
import ctypes
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable

from analysis.metrics import (
    DEFAULT_CI_TARGET_EFFICIENCY_MJ,
    DEFAULT_CI_TARGET_FPS,
    DEFAULT_CI_TARGET_FRAMETIME_MS,
    DEFAULT_CI_TARGET_LATENCY_MS,
    MetricSpec,
    default_capture_source_for_domain,
    resolve_ci_target_for_metric,
)
from capture.app_metadata import extract_exe_metadata
from capture.auto_converge import AutoConvergeConfig, AutoConvergeController, AutoConvergeSnapshot
from capture.display_matcher import query_window_display_info
from capture.env_snapshot import capture_host_environment
from capture.graphics_api import _snapshot_process_modules_win32, classify_graphics_api, detect_process_graphics_api
from capture.hw_snapshot import collect_hardware_snapshot, verify_profiles_against_snapshot
from capture.hotkey import HotkeySender, parse_hotkey, send_hotkey
from capture.hotkey_listener import GlobalHotkeyListener, HotkeyListenerStatus, parse_hotkey_spec
from capture.overlay_client import (
    NativeOverlayClient,
    OverlayConfig,
    OverlayStatus,
    build_hw_tuning_mismatch_banner,
    build_overlay_live_stats,
    build_overlay_sources,
    build_overlay_state_payload,
    build_overlay_stats_and_warning_from_run,
    build_overlay_stats_from_run,
    build_pso_warning_banner,
    build_setup_change_warning_banner,
    clamp_overlay_graph_hz,
    clamp_overlay_scale,
    migrate_overlay_settings,
    normalize_overlay_capture_behavior,
    normalize_overlay_corner,
    normalize_overlay_visibility_mode,
    resolve_overlay_runtime_state,
)
from capture.overlay_live import (
    DEFAULT_CAPTURE_BEHAVIOR,
    DEFAULT_GRAPH_REFRESH_HZ,
    DEFAULT_VISIBILITY_MODE,
    SAVED_GRACE_WINDOW_S,
    Foreground3DState,
    PassivePresentMonLiveStream,
    query_exe_path_for_pid,
    query_foreground_pid_exe_and_path,
)
from capture.quick_capture import (
    ARM_KIND_CASE,
    ARM_KIND_PROJECT_ROOT,
    build_quick_arm_overlay_header_and_pills,
    make_case_arm_target,
    make_project_root_arm_target,
)
from parsers.presentmon import (
    extract_present_mode_counts_from_csv,
    gate_presentmon_csv_by_start_timestamp,
)
from capture.presentmon_bridge import (
    BridgeSnapshot,
    PresentMonBridgeController,
    check_bridge_availability,
    infer_target_process_from_case,
    is_lossless_scaling_process,
    play_audio_cue,
    resolve_bridge_exe_path,
)
from capture.process_identity import (
    CaptureProcessSnapshot,
    is_scaler_wrapper_exe,
    resolve_capture_processes,
)
from db import BASE_DIR
from drivers.osltt_serial import OslttController
from drivers.sc_telemetry import (
    DEFAULT_SC_ENDPOINT,
    SCConnectionStatus,
    SCTelemetryCaptureResult,
    StarCitizenTelemetryCollector,
    is_star_citizen_target,
)
from hwinfo_client import (
    DEFAULT_HWINFO_BASE_URL,
    DEFAULT_HWINFO_POLL_MS,
    HWiNFOAPIError,
    HWiNFOCaptureResult,
    HWiNFOConnectionStatus,
    HWiNFOTelemetryCollector,
    HWiNFOVersionError,
    ReadSnapshot,
    SDBReading,
    normalize_base_url,
)
from identity import read_settings_file, resolve_settings_path, update_settings_file
import services

try:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    HAS_WATCHDOG = True
except ImportError:  # pragma: no cover - graceful pure-Python polling fallback
    FileSystemEventHandler = object  # type: ignore[assignment,misc]
    Observer = None  # type: ignore[assignment]
    HAS_WATCHDOG = False


SETTINGS_PATH = resolve_settings_path()

HOTKEY_MODE_OPTIONS: dict[str, str] = {
    "START_ONLY": "Start Only (Timed Capture in PM / CFX)",
    "TOGGLE": "Toggle (Start on Shot #1, Stop on Finish)",
}

CAPTURE_SOURCE_OPTIONS: dict[str, str] = {
    "PRESENTMON_BRIDGE": "PresentMon Bridge (Managed SDK)",
    "OSLTT_COMPANION": "OSLTT + Companion (HW E2E + PM)",
    "WATCH_FOLDERS": "Watch Folders (PM GUI / CFX)",
}

CAPTURE_SOURCE_DESCRIPTIONS: dict[str, tuple[str, str, str]] = {
    "PRESENTMON_BRIDGE": ("PresentMon Bridge", "speed", "Managed SDK · Framerate, Frametime, Efficiency, SW Latency"),
    "OSLTT_COMPANION": ("OSLTT + Companion", "sensors", "Hardware Photodiode E2E Latency + optional PresentMon pairing"),
    "WATCH_FOLDERS": ("Watch Folders", "folder_open", "Passive auto-ingest for OSLTT / PresentMon / CapFrameX exports"),
}


def resolve_capture_source_for_project(
    primary_domain: str | None,
    *,
    current_source: str | None = None,
    manual_override: str | None = None,
    capture_active: bool = False,
) -> str:
    """Resolve the active Live Capture source for a project's primary_domain.

    - Preserves ``current_source`` if a live capture (OSLTT burst or Bridge recording) is active.
    - Preserves an explicit ``manual_override`` chosen by the user.
    - Otherwise maps ``framerate`` / ``frametime`` / ``efficiency`` -> ``PRESENTMON_BRIDGE``
      and ``latency`` -> ``OSLTT_COMPANION``.
    """
    valid = set(CAPTURE_SOURCE_OPTIONS.keys())
    cur = str(current_source or "").strip().upper()
    if capture_active and cur in valid:
        return cur
    ov = str(manual_override or "").strip().upper()
    if ov in valid:
        return ov
    return default_capture_source_for_domain(primary_domain)


class EventBus:
    """Thread-safe non-destructive broadcast ring buffer so multiple UI tabs never steal events."""

    def __init__(self, maxlen: int = 250) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._items: deque[tuple[int, dict[str, Any]]] = deque(maxlen=maxlen)
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

    def add_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def put(self, event: dict[str, Any]) -> int:
        ev_copy = dict(event)
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._items.append((seq, ev_copy))
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(ev_copy)
            except Exception:
                pass
        return seq

    def latest_seq(self) -> int:
        with self._lock:
            return self._seq

    def since(self, last_seq: int) -> tuple[int, list[dict[str, Any]]]:
        with self._lock:
            if last_seq >= self._seq:
                return self._seq, []
            events = [dict(ev) for seq, ev in self._items if seq > last_seq]
            return self._seq, events


@dataclass
class CaptureSettings:
    osltt_dir: str = ""
    presentmon_dir: str = ""
    capframex_dir: str = ""
    direct_csv_backup_dir: str = ""
    pair_window_s: int = 90
    auto_watch_on_arm: bool = True
    hotkey_enabled: bool = True
    hotkey_combo: str = "Shift+PageDown"
    hotkey_mode: str = "START_ONLY"  # 'START_ONLY' | 'TOGGLE'
    capture_source: str = "WATCH_FOLDERS"  # 'WATCH_FOLDERS' | 'PRESENTMON_BRIDGE'
    presentmon_bridge_path: str = ""  # blank -> bundled native/presentmon-bridge/presentmon-bridge.exe
    bridge_audio_cues: bool = True
    bridge_poll_ms: int = 250
    bridge_auto_stop_idle_ms: int = 2000
    bridge_hotkey_enabled: bool = True
    bridge_hotkey_combo: str = ""  # blank -> sync/reuse hotkey_combo (e.g. Shift+PageDown)
    bridge_capture_duration_s: int = 20  # 0 = Manual Toggle
    bridge_hotkey_delay_s: int = 0  # 0-5s optional lead-in countdown
    bridge_block_duplicate_pid: bool = False
    target_precision_ms: float = DEFAULT_CI_TARGET_LATENCY_MS
    ci_target_latency_ms: float = DEFAULT_CI_TARGET_LATENCY_MS
    ci_target_frametime_ms: float = DEFAULT_CI_TARGET_FRAMETIME_MS
    ci_target_fps: float = DEFAULT_CI_TARGET_FPS
    ci_target_efficiency_mj: float = DEFAULT_CI_TARGET_EFFICIENCY_MJ
    ui_density: str = "comfortable"  # 'comfortable' | 'compact'
    auto_converge_max_runs: int = 10
    auto_converge_ls_hotkey: str = "Ctrl+Alt+S"
    auto_converge_cooldown_s: float = 2.0
    sc_telemetry_enabled: bool = False
    sc_telemetry_auto_star_citizen_only: bool = True
    sc_telemetry_endpoint: str = DEFAULT_SC_ENDPOINT
    sc_telemetry_passphrase: str = ""
    hwinfo_enabled: bool = False
    hwinfo_base_url: str = DEFAULT_HWINFO_BASE_URL
    hwinfo_poll_interval_ms: int = DEFAULT_HWINFO_POLL_MS
    hwinfo_verify_tls: bool = False
    hwinfo_selected_sensor_ids: list[str] = field(default_factory=list)
    overlay_enabled: bool = False
    overlay_monitor_index: int = 0
    overlay_corner: str = "tl"
    overlay_scale: float = 1.15
    overlay_visibility_mode: str = DEFAULT_VISIBILITY_MODE  # 'auto' | 'always_on'
    overlay_capture_behavior: str = ""  # 'auto_cloak' | 'freeze_graph' | 'keep_live' (migrated in __post_init__)
    overlay_graph_hz: int = DEFAULT_GRAPH_REFRESH_HZ  # 20..60 Hz live frametime graph refresh rate
    overlay_toggle_hotkey: str = ""
    overlay_hidden: bool = False
    outliner_group_mode: str = "auto"  # 'auto' | 'custom'
    outliner_custom_levels: list[str] = field(default_factory=lambda: ["hw_config", "app_cap", "preset", "scene", "hw_profile"])
    outliner_smart_collapse: bool = True
    laft_preset: str = "balanced"  # 'latency_first' | 'balanced' | 'smoothness_first'
    author_id: str = ""
    author_name: str = ""

    def __post_init__(self) -> None:
        raw_density = str(self.ui_density or "").strip().lower()
        self.ui_density = raw_density if raw_density in ("comfortable", "compact") else "comfortable"
        try:
            self.auto_converge_max_runs = max(3, min(50, int(self.auto_converge_max_runs)))
        except (TypeError, ValueError):
            self.auto_converge_max_runs = 10
        hk = str(self.auto_converge_ls_hotkey or "").strip()
        self.auto_converge_ls_hotkey = hk or "Ctrl+Alt+S"
        try:
            self.auto_converge_cooldown_s = max(0.0, min(30.0, float(self.auto_converge_cooldown_s)))
        except (TypeError, ValueError):
            self.auto_converge_cooldown_s = 2.0
        self.bridge_hotkey_enabled = bool(self.bridge_hotkey_enabled)
        self.bridge_hotkey_combo = str(self.bridge_hotkey_combo or "").strip()
        try:
            self.bridge_capture_duration_s = max(0, min(600, int(self.bridge_capture_duration_s)))
        except (TypeError, ValueError):
            self.bridge_capture_duration_s = 20
        try:
            self.bridge_hotkey_delay_s = max(0, min(15, int(self.bridge_hotkey_delay_s)))
        except (TypeError, ValueError):
            self.bridge_hotkey_delay_s = 0
        self.bridge_block_duplicate_pid = bool(self.bridge_block_duplicate_pid)
        self.sc_telemetry_enabled = bool(self.sc_telemetry_enabled)
        self.sc_telemetry_auto_star_citizen_only = bool(self.sc_telemetry_auto_star_citizen_only)
        ep = str(self.sc_telemetry_endpoint or "").strip()
        self.sc_telemetry_endpoint = ep or DEFAULT_SC_ENDPOINT
        self.sc_telemetry_passphrase = str(self.sc_telemetry_passphrase or "")
        self.hwinfo_enabled = bool(self.hwinfo_enabled)
        try:
            self.hwinfo_base_url = normalize_base_url(self.hwinfo_base_url)
        except ValueError:
            self.hwinfo_base_url = DEFAULT_HWINFO_BASE_URL
        try:
            self.hwinfo_poll_interval_ms = max(200, min(5000, int(self.hwinfo_poll_interval_ms)))
        except (TypeError, ValueError):
            self.hwinfo_poll_interval_ms = DEFAULT_HWINFO_POLL_MS
        self.hwinfo_verify_tls = bool(self.hwinfo_verify_tls)
        raw_sel = self.hwinfo_selected_sensor_ids if isinstance(self.hwinfo_selected_sensor_ids, list) else []
        self.hwinfo_selected_sensor_ids = list(dict.fromkeys(str(x) for x in raw_sel if str(x).strip()))
        self.overlay_enabled = bool(self.overlay_enabled)
        try:
            self.overlay_monitor_index = max(0, int(self.overlay_monitor_index))
        except (TypeError, ValueError):
            self.overlay_monitor_index = 0
        self.overlay_corner = normalize_overlay_corner(self.overlay_corner)
        self.overlay_scale = clamp_overlay_scale(self.overlay_scale)
        vis_m, cap_b = migrate_overlay_settings(
            {
                "overlay_visibility_mode": self.overlay_visibility_mode,
                "overlay_capture_behavior": self.overlay_capture_behavior,
            }
        )
        self.overlay_visibility_mode = vis_m
        self.overlay_capture_behavior = cap_b
        self.overlay_graph_hz = clamp_overlay_graph_hz(self.overlay_graph_hz)
        self.overlay_toggle_hotkey = str(self.overlay_toggle_hotkey or "").strip()
        self.overlay_hidden = bool(self.overlay_hidden)
        raw_gm = str(self.outliner_group_mode or "auto").strip().lower()
        self.outliner_group_mode = raw_gm if raw_gm in ("auto", "custom") else "auto"
        valid_dims = ("hw_config", "app_cap", "preset", "sync", "scene", "hw_profile", "tech")
        raw_cl = self.outliner_custom_levels if isinstance(self.outliner_custom_levels, list) else []
        clean_cl = [str(x).strip().lower() for x in raw_cl if str(x).strip().lower() in valid_dims]
        self.outliner_custom_levels = list(dict.fromkeys(clean_cl)) or ["app_cap"]
        self.outliner_smart_collapse = bool(self.outliner_smart_collapse)
        raw_laft = str(self.laft_preset or "balanced").strip().lower()
        self.laft_preset = (
            raw_laft
            if raw_laft in ("latency_first", "balanced", "smoothness_first")
            else "balanced"
        )

        # Keep legacy target_precision_ms and ci_target_latency_ms synchronized & clamped
        try:
            raw_leg = float(self.target_precision_ms)
        except (TypeError, ValueError):
            raw_leg = DEFAULT_CI_TARGET_LATENCY_MS
        try:
            raw_lat = float(self.ci_target_latency_ms)
        except (TypeError, ValueError):
            raw_lat = raw_leg
        if (
            abs(raw_leg - DEFAULT_CI_TARGET_LATENCY_MS) > 1e-9
            and abs(raw_lat - DEFAULT_CI_TARGET_LATENCY_MS) <= 1e-9
        ):
            eff_lat = raw_leg
        else:
            eff_lat = raw_lat
        eff_lat = max(0.1, min(25.0, eff_lat))
        self.ci_target_latency_ms = eff_lat
        self.target_precision_ms = eff_lat

        try:
            self.ci_target_frametime_ms = max(0.05, min(25.0, float(self.ci_target_frametime_ms)))
        except (TypeError, ValueError):
            self.ci_target_frametime_ms = DEFAULT_CI_TARGET_FRAMETIME_MS
        try:
            self.ci_target_fps = max(0.1, min(100.0, float(self.ci_target_fps)))
        except (TypeError, ValueError):
            self.ci_target_fps = DEFAULT_CI_TARGET_FPS
        try:
            self.ci_target_efficiency_mj = max(1.0, min(5000.0, float(self.ci_target_efficiency_mj)))
        except (TypeError, ValueError):
            self.ci_target_efficiency_mj = DEFAULT_CI_TARGET_EFFICIENCY_MJ

    def ci_target_for_metric(
        self,
        metric_or_spec: str | MetricSpec,
        *,
        project_latency_override_ms: float | None = None,
    ) -> float:
        """Return configured 95% CI precision target in the active metric's native unit."""
        return resolve_ci_target_for_metric(
            metric_or_spec,
            self,
            project_latency_override_ms=project_latency_override_ms,
        )

    def effective_bridge_hotkey_combo(self) -> str:
        """Return active Bridge listener hotkey combo (falls back to shared Capture Hotkey)."""
        return (self.bridge_hotkey_combo or self.hotkey_combo or "Shift+PageDown").strip()

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> CaptureSettings:
        raw = read_settings_file(path)
        if raw:
            try:
                merged = dict(raw)
                # Backward-compatible migration from legacy latency CI target keys
                if "ci_target_latency_ms" not in merged:
                    for legacy_key in ("target_precision_ms", "target_ci_ms", "precision_target_ms"):
                        if merged.get(legacy_key) not in (None, ""):
                            merged["ci_target_latency_ms"] = merged[legacy_key]
                            merged["target_precision_ms"] = merged[legacy_key]
                            break
                elif "target_precision_ms" not in merged:
                    merged["target_precision_ms"] = merged["ci_target_latency_ms"]
                # Backward-compatible migration from legacy single overlay_visibility_mode dropdown
                vis_m, cap_b = migrate_overlay_settings(merged)
                merged["overlay_visibility_mode"] = vis_m
                merged["overlay_capture_behavior"] = cap_b
                valid_fields = set(cls.__dataclass_fields__)
                return cls(**{k: v for k, v in merged.items() if k in valid_fields})
            except Exception:
                pass
        return cls()

    def save(self, path: Path = SETTINGS_PATH) -> None:
        payload = asdict(self)

        def _merge_save(existing: dict[str, Any]) -> dict[str, Any]:
            merged = dict(existing)
            if not str(payload.get("author_id") or "").strip() and existing.get("author_id"):
                payload["author_id"] = str(existing["author_id"])
                self.author_id = payload["author_id"]
            if not str(payload.get("author_name") or "").strip() and existing.get("author_name"):
                payload["author_name"] = str(existing["author_name"])
                self.author_name = payload["author_name"]
            merged.update(payload)
            return merged

        update_settings_file(_merge_save, settings_path=path)


_SOURCE_GLOB = {"OSLTT": "*.csv", "PRESENTMON": "*.csv", "CAPFRAMEX": "*.json"}


def _matches_source(path: Path, source: str) -> bool:
    name_up = path.name.upper()
    suffix = path.suffix.lower()
    if source == "OSLTT":
        return suffix == ".csv" and "PROCESSED" in name_up and "OSLTT" in name_up
    if source == "PRESENTMON":
        return suffix == ".csv" and "OSLTT" not in name_up
    if source == "CAPFRAMEX":
        return suffix == ".json"
    return False


def _iter_matching_files(root: Path, source: str) -> list[Path]:
    if not root.exists() or not root.is_dir():
        return []
    pattern = _SOURCE_GLOB.get(source)
    return [p for p in root.rglob(pattern) if _matches_source(p, source)] if pattern else []


def _is_file_closed_for_reading(path: Path) -> bool:
    """On Windows, verify no writer still holds an open handle using exclusive CreateFileW (dwShareMode=0)."""
    if sys.platform != "win32":
        return True
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        GENERIC_READ = 0x80000000
        OPEN_EXISTING = 3
        FILE_ATTRIBUTE_NORMAL = 0x80
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

        kernel32.CreateFileW.argtypes = (
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        )
        kernel32.CreateFileW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.restype = ctypes.c_int

        handle = kernel32.CreateFileW(
            str(path), GENERIC_READ, 0, None, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None
        )
        if handle == INVALID_HANDLE_VALUE or handle is None:
            return False
        kernel32.CloseHandle(handle)
        return True
    except Exception:
        return True


def _wait_until_file_stable(
    path: Path,
    timeout_s: float = 180.0,
    interval_s: float = 0.5,
    stop_event: threading.Event | None = None,
) -> bytes | None:
    """Wait until the writer closes the file handle and the file size stabilizes before reading."""
    deadline = time.monotonic() + timeout_s
    prev_size = -1
    stable_ticks = 0

    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            return None
        try:
            if not path.exists():
                return None
            size = path.stat().st_size
            if size > 0 and _is_file_closed_for_reading(path):
                if size == prev_size:
                    stable_ticks += 1
                    if stable_ticks >= 2:
                        return path.read_bytes()
                else:
                    prev_size = size
                    stable_ticks = 1
            else:
                prev_size = size
                stable_ticks = 0
        except OSError:
            stable_ticks = 0
        time.sleep(interval_s)

    return None


class _WatchdogBridge(FileSystemEventHandler):  # type: ignore[misc]
    def __init__(self, source: str, callback: Callable[[Path, str], None]) -> None:
        super().__init__()
        self._source = source
        self._callback = callback

    def on_created(self, event: Any) -> None:
        if not getattr(event, "is_directory", False):
            self._callback(Path(event.src_path), self._source)

    def on_moved(self, event: Any) -> None:
        if not getattr(event, "is_directory", False) and hasattr(event, "dest_path"):
            self._callback(Path(event.dest_path), self._source)


SOURCE_HEALTH_KEYS: tuple[str, ...] = ("pm_bridge", "osltt", "hwinfo", "sc_telemetry")


@dataclass(frozen=True)
class SourceHealth:
    source: str
    state: str
    detail: str = ""
    checked_at: float = 0.0


def _concise_hwinfo_error(exc: Exception) -> str:
    if isinstance(exc, HWiNFOAPIError):
        return f"HTTP {exc.status}"
    if isinstance(exc, HWiNFOVersionError):
        return "Unsupported API version"
    cause = getattr(exc, "__cause__", None)
    low = str(exc).lower()
    if isinstance(exc, ConnectionRefusedError) or isinstance(cause, ConnectionRefusedError) or "refused" in low:
        return "Connection refused"
    if isinstance(exc, TimeoutError) or isinstance(cause, TimeoutError) or "timed out" in low or "timeout" in low:
        return "Timed out"
    if "tls" in low or "ssl" in low:
        return "TLS error"
    return "Unreachable"


@dataclass(frozen=True)
class StandaloneBridgeSnapshot:
    active: bool = False
    phase: str = "IDLE"  # "IDLE" | "COUNTDOWN" | "WAITING" | "RECORDING"
    case_id: int | None = None
    triggered_by: str = ""  # "hotkey" | "button" | ""
    duration_s: float = 0.0  # 0 = Manual Toggle
    delay_s: float = 0.0
    countdown_remaining_s: float = 0.0
    elapsed_s: float = 0.0
    remaining_s: float | None = None


class CaptureManager:
    """Coordinates Tier 1 (Folder Watcher + Pairing) and Tier 2 (Direct OSLTT Serial + Companion/Bridge Hotkey)."""

    def __init__(
        self,
        settings_path: Path = SETTINGS_PATH,
        serial_factory: Callable[..., Any] | None = None,
        hotkey_sender: HotkeySender | None = None,
        sc_collector: StarCitizenTelemetryCollector | None = None,
        hwinfo_collector: HWiNFOTelemetryCollector | None = None,
        hotkey_listener: GlobalHotkeyListener | None = None,
        bridge_controller: PresentMonBridgeController | None = None,
        beep_fn: Callable[[int, int], Any] | None = None,
        overlay_client: NativeOverlayClient | None = None,
        overlay_hotkey_listener: GlobalHotkeyListener | None = None,
        overlay_live_stream: PassivePresentMonLiveStream | None = None,
        start_overlay_live_stream: bool = True,
        foreground_query: Callable[[], tuple[Any, ...]] | None = None,
        health_probe_interval_s: float = 5.0,
        hwinfo_probe_timeout_s: float = 0.8,
        start_health_monitor: bool = True,
    ) -> None:
        self._settings_path = settings_path
        self.settings = CaptureSettings.load(settings_path)
        self.events = EventBus()
        self._hotkey_sender: HotkeySender = hotkey_sender or send_hotkey
        self._beep_fn = beep_fn
        self._foreground_query: Callable[[], tuple[Any, ...]] = foreground_query or query_foreground_pid_exe_and_path

        self._lock = threading.Lock()
        self._watch_lock = threading.Lock()
        self._ingest_lock = threading.Lock()
        self._standalone_lock = threading.Lock()
        self._health_lock = threading.Lock()
        self._health_stop = threading.Event()
        self._health_wake = threading.Event()
        self._health_force_requested = False
        self._health_probe_interval_s = max(0.05, float(health_probe_interval_s))
        self._hwinfo_probe_timeout_s = max(0.1, float(hwinfo_probe_timeout_s))
        self._health_thread: threading.Thread | None = None

        now_ts = time.time()
        pm_enabled_init = self.settings.capture_source in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION")
        self._source_health: dict[str, SourceHealth] = {
            "pm_bridge": SourceHealth(
                source="pm_bridge",
                state="checking" if pm_enabled_init else "disabled",
                detail="",
                checked_at=now_ts,
            ),
            "osltt": SourceHealth(
                source="osltt",
                state="standby",
                detail="",
                checked_at=now_ts,
            ),
            "hwinfo": SourceHealth(
                source="hwinfo",
                state="checking" if self.settings.hwinfo_enabled else "disabled",
                detail="",
                checked_at=now_ts,
            ),
            "sc_telemetry": SourceHealth(
                source="sc_telemetry",
                state="standby" if self.settings.sc_telemetry_enabled else "disabled",
                detail="",
                checked_at=now_ts,
            ),
        }
        self._arm_target: dict[str, Any] | None = None
        self._pending_quick_capture: dict[str, Any] | None = None
        self._exe_display_cache: dict[tuple[str, str], str] = {}
        self._watching = False
        self._backend_name = "watchdog" if HAS_WATCHDOG else "polling"
        self._observer: Any = None
        self._poll_thread: threading.Thread | None = None
        self._stop_poll = threading.Event()
        self._seen_files: dict[str, tuple[int, int]] = {}
        self._inflight: set[str] = set()

        self._latest_run_by_case: dict[int, dict[str, Any]] = {}
        self._case_process_snapshots: dict[int, CaptureProcessSnapshot] = {}
        self._capture_start_probes: dict[int, dict[str, Any]] = {}
        self._activity_log: deque[dict[str, str]] = deque(maxlen=25)
        self._bridge_target_process: str = ""
        self._bridge_require_fullscreen: bool | None = None

        # Standalone PresentMon Bridge (hotkey or manual button) timer & countdown state
        self._standalone_session_seq: int = 0
        self._standalone_phase: str = "IDLE"
        self._standalone_case_id: int | None = None
        self._standalone_triggered_by: str = ""
        self._standalone_duration_s: float = 0.0
        self._standalone_delay_s: float = 0.0
        self._standalone_countdown_end: float = 0.0
        self._standalone_rec_started: float | None = None
        self._standalone_cancel_ev = threading.Event()
        self._standalone_timer: threading.Timer | None = None

        self.osltt = OslttController(
            event_queue=self.events,
            on_run_complete=self._handle_osltt_direct_run,
            on_run_started=self._handle_osltt_burst_started,
            on_run_finished=self._handle_osltt_burst_finished,
            serial_factory=serial_factory,
        )
        self.bridge = bridge_controller or PresentMonBridgeController(
            event_bus=self.events,
            on_session_complete=self._handle_bridge_session_complete,
            on_recording_started=self._handle_bridge_recording_started,
            beep_fn=beep_fn,
        )
        if bridge_controller is not None:
            # Wire callbacks if caller provided a custom PresentMonBridgeController without them
            if getattr(self.bridge, "_on_session_complete", None) is None:
                self.bridge._on_session_complete = self._handle_bridge_session_complete
            if getattr(self.bridge, "_on_recording_started", None) is None:
                self.bridge._on_recording_started = self._handle_bridge_recording_started
        self.sc_telemetry = sc_collector or StarCitizenTelemetryCollector()
        self.hwinfo = hwinfo_collector or HWiNFOTelemetryCollector()
        self.hotkey_listener = hotkey_listener or GlobalHotkeyListener(self.handle_bridge_hotkey_press)
        self.overlay = overlay_client or NativeOverlayClient(on_log=self._log)
        self.overlay_hotkey_listener = overlay_hotkey_listener or GlobalHotkeyListener(
            self.handle_overlay_toggle_hotkey
        )
        self._start_overlay_live_stream = bool(start_overlay_live_stream)
        self.overlay_live_stream = overlay_live_stream or PassivePresentMonLiveStream(
            dll_path_resolver=self._resolve_pm_api_dll_path,
            on_update=self._on_overlay_live_stream_update,
            update_hz=clamp_overlay_graph_hz(self.settings.overlay_graph_hz),
        )
        self._overlay_cache_lock = threading.Lock()
        self._overlay_brief_cache: tuple[int | None, dict[str, Any] | None] = (None, None)
        self._overlay_siblings_cache: tuple[int | None, list[dict[str, Any]]] = (None, [])
        self._overlay_bridge_avail_cache: tuple[float, str, dict[str, Any]] = (0.0, "", {})
        self._overlay_saved_case_id: int | None = None
        self._overlay_saved_pm_summary: dict[str, Any] | None = None
        self._overlay_saved_pm_mode_counts: dict[str, int] | None = None
        self._overlay_saved_osltt_summary: dict[str, Any] | None = None
        self._overlay_saved_active: bool = False
        self._overlay_saved_at: float = 0.0
        self._overlay_saved_grace_timer: threading.Timer | None = None
        self._overlay_frozen_sent: bool = False
        self._overlay_last_status_sig: tuple[str, str] = ("", "")
        self._live_hwinfo_gpu_cache: tuple[float, dict[str, float]] = (0.0, {})
        self._overlay_setup_cue: dict[str, str] | None = None
        self._overlay_tuning_cue: dict[str, str] | None = None
        self._tuning_verification_lock = threading.Lock()
        self._armed_tuning_verification: dict[str, Any] | None = None
        self._overlay_sync_stop = threading.Event()
        self._overlay_sync_ev = threading.Event()
        self._overlay_sync_req_lock = threading.Lock()
        self._overlay_sync_pending: dict[str, Any] | None = None
        self._overlay_sync_thread: threading.Thread | None = None

        # Thread-safe in-memory live OSLTT shot buffer for real-time Workbench plotting
        self._live_osltt_lock = threading.Lock()
        self._live_osltt_active: bool = False
        self._live_osltt_case_id: int | None = None
        self._live_osltt_target_shots: int = 30
        self._live_osltt_shots: list[dict[str, Any]] = []
        self.auto_converge = AutoConvergeController(
            evaluate_precision=self._evaluate_case_precision,
            arm_osltt=self.osltt.arm_run,
            stop_osltt=self.osltt.stop_run,
            get_osltt_snapshot=self.osltt.snapshot,
            start_bridge=self.start_bridge,
            stop_bridge=self.stop_bridge,
            get_bridge_snapshot=self.bridge.snapshot,
            is_bridge_active=self.bridge.is_active,
            send_hotkey=self._hotkey_sender,
            event_bus=self.events,
            on_log=self._log,
        )
        self.events.add_listener(self._on_bus_event_for_health)
        self.events.add_listener(self._on_bus_event_for_live_osltt)
        self.events.add_listener(self._on_bus_event_for_overlay)
        self._sync_bridge_hotkey_listener()
        self._sync_overlay_config_and_hotkey()
        if start_health_monitor:
            self._start_health_monitor()
            self.probe_enabled_sources(force=True)

    def _evaluate_case_precision(self, case_id: int, target_moe_ms: float) -> dict[str, Any]:
        run_data = services.list_test_runs(int(case_id), target_moe_ms=float(target_moe_ms))
        rc = run_data.get("run_consistency") or {}
        return dict(rc.get("sufficiency") or {})

    def effective_target_precision_ms(
        self,
        tc_brief: dict[str, Any] | None = None,
        *,
        override: float | None = None,
    ) -> float:
        """Resolve effective 95% CI target precision for latency: explicit override > project target > global setting."""
        if override is not None and float(override) > 0:
            return max(0.1, float(override))
        if (
            tc_brief
            and tc_brief.get("project_target_ci_moe_ms") is not None
            and float(tc_brief["project_target_ci_moe_ms"]) > 0
        ):
            return max(0.1, float(tc_brief["project_target_ci_moe_ms"]))
        return max(0.1, float(self.settings.ci_target_latency_ms or self.settings.target_precision_ms or DEFAULT_CI_TARGET_LATENCY_MS))

    def effective_ci_target(
        self,
        metric_or_spec: str | MetricSpec,
        tc_brief: dict[str, Any] | None = None,
        *,
        override: float | None = None,
    ) -> float:
        """Resolve effective 95% CI precision target in the active metric's native unit."""
        if override is not None and float(override) > 0:
            return max(0.05, float(override))
        proj_lat_ov = (
            tc_brief.get("project_target_ci_moe_ms")
            if isinstance(tc_brief, dict)
            else None
        )
        return self.settings.ci_target_for_metric(
            metric_or_spec,
            project_latency_override_ms=proj_lat_ov,
        )

    def _resolve_bridge_target(
        self,
        case_id: int,
        *,
        bridge_process: str | None = None,
        bridge_require_fullscreen: bool | None = None,
        tc_brief: dict[str, Any] | None = None,
    ) -> tuple[str, bool]:
        proc_cfg, fs_cfg = self.bridge_target_config()
        eff_proc = (bridge_process if bridge_process is not None else proc_cfg).strip()
        if not eff_proc:
            brief = tc_brief if tc_brief is not None else services.get_test_case_brief(case_id)
            if brief:
                eff_proc = infer_target_process_from_case(brief)
        eff_fs = (
            bool(bridge_require_fullscreen)
            if bridge_require_fullscreen is not None
            else (bool(fs_cfg) if fs_cfg is not None else is_lossless_scaling_process(eff_proc))
        )
        return eff_proc, eff_fs

    def start_auto_converge(
        self,
        *,
        osltt_config: Any,
        case_id: int | None = None,
        label_prefix: str = "",
        max_runs: int | None = None,
        target_precision_ms: float | None = None,
        reset_ls_between_runs: bool = False,
        ls_hotkey: str | None = None,
        cooldown_s: float | None = None,
        bridge_process: str | None = None,
        bridge_require_fullscreen: bool | None = None,
        lock_timeout_s: float = 15.0,
    ) -> AutoConvergeSnapshot:
        target_case = int(case_id) if case_id is not None else self.armed_case_id
        if target_case is None:
            raise ValueError("Arm a Test Case before starting Auto-Converge.")
        use_bridge = self.settings.capture_source in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION")
        tc_brief = services.get_test_case_brief(target_case)
        if use_bridge:
            eff_proc, eff_fs = self._resolve_bridge_target(
                target_case,
                bridge_process=bridge_process,
                bridge_require_fullscreen=bridge_require_fullscreen,
                tc_brief=tc_brief,
            )
        else:
            eff_proc, eff_fs = "", False
        eff_target_ci = self.effective_target_precision_ms(tc_brief, override=target_precision_ms)
        cfg = AutoConvergeConfig(
            case_id=target_case,
            osltt_config=osltt_config,
            label_prefix=label_prefix,
            save_csv_dir=(self.settings.direct_csv_backup_dir or "").strip() or None,
            max_runs=max(1, int(max_runs if max_runs is not None else self.settings.auto_converge_max_runs)),
            target_precision_ms=eff_target_ci,
            use_bridge=use_bridge,
            bridge_process=eff_proc,
            bridge_require_fullscreen=eff_fs,
            reset_ls_between_runs=bool(reset_ls_between_runs),
            ls_hotkey=(ls_hotkey if ls_hotkey is not None else self.settings.auto_converge_ls_hotkey).strip() or "Ctrl+Alt+S",
            cooldown_s=max(0.0, float(cooldown_s if cooldown_s is not None else self.settings.auto_converge_cooldown_s)),
            lock_timeout_s=max(1.0, float(lock_timeout_s)),
            audio_cues=bool(self.settings.bridge_audio_cues),
        )
        return self.auto_converge.start(cfg)

    def stop_auto_converge(self, *, wait: bool = False) -> AutoConvergeSnapshot:
        return self.auto_converge.stop(wait=wait)

    def shutdown(self) -> None:
        """Stop auto-converge loop, background watcher, OSLTT hardware, and PresentMon Bridge cleanly."""
        try:
            self.auto_converge.stop(wait=True, timeout_s=2.0)
        except Exception:
            pass
        try:
            self.stop_watching()
        except Exception:
            pass
        try:
            self.osltt.disconnect()
        except Exception:
            pass
        try:
            self._cancel_standalone_timer_and_reset()
        except Exception:
            pass
        try:
            self.hotkey_listener.stop()
        except Exception:
            pass
        try:
            self.overlay_hotkey_listener.stop()
        except Exception:
            pass
        try:
            with self._overlay_cache_lock:
                gt = self._overlay_saved_grace_timer
                self._overlay_saved_grace_timer = None
            if gt is not None:
                gt.cancel()
        except Exception:
            pass
        try:
            self.overlay_live_stream.stop()
        except Exception:
            pass
        try:
            self._health_stop.set()
            self._health_wake.set()
            ht = self._health_thread
            if ht is not None and ht.is_alive() and ht is not threading.current_thread():
                ht.join(timeout=1.5)
            self._health_thread = None
        except Exception:
            pass
        try:
            self._overlay_sync_stop.set()
            self._overlay_sync_ev.set()
            ot = self._overlay_sync_thread
            if ot is not None and ot.is_alive() and ot is not threading.current_thread():
                ot.join(timeout=1.0)
            self._overlay_sync_thread = None
        except Exception:
            pass
        try:
            self.overlay.shutdown()
        except Exception:
            pass
        try:
            self.bridge.shutdown()
        except Exception:
            pass
        try:
            self.sc_telemetry.stop(timeout_s=1.0, discard=True)
        except Exception:
            pass
        try:
            self.hwinfo.stop(timeout_s=1.0, discard=True)
        except Exception:
            pass

    # --- Event Bus Accessors (Multi-Tab Safe) ---

    def latest_event_seq(self) -> int:
        return self.events.latest_seq()

    def events_since(self, last_seq: int) -> tuple[int, list[dict[str, Any]]]:
        return self.events.since(last_seq)

    # --- Centralized Source Health Registry & Lightweight Idle Prober ---

    def source_health(self, source: str) -> SourceHealth:
        key = str(source).strip().lower()
        with self._health_lock:
            cur = self._source_health.get(key)
            if cur is not None:
                return cur
        return SourceHealth(source=key, state="disabled", detail="", checked_at=0.0)

    def all_source_health(self) -> dict[str, SourceHealth]:
        with self._health_lock:
            return dict(self._source_health)

    def _update_source_health(self, source: str, state: str, detail: str = "") -> bool:
        """Edge-triggered health state update: publishes ``source_status_changed`` only when (state, detail) changes."""
        src = str(source).strip().lower()
        st = str(state).strip().lower()
        det = str(detail or "").strip()
        now_ts = time.time()
        with self._health_lock:
            prev = self._source_health.get(src)
            prev_state = prev.state if prev is not None else ""
            prev_detail = prev.detail if prev is not None else ""
            if prev is not None and prev_state == st and prev_detail == det:
                return False
            self._source_health[src] = SourceHealth(source=src, state=st, detail=det, checked_at=now_ts)
        self.events.put(
            {
                "type": "source_status_changed",
                "source": src,
                "state": st,
                "prev_state": prev_state,
                "detail": det,
                "ts": now_ts,
            }
        )
        return True

    def _start_health_monitor(self) -> None:
        with self._health_lock:
            if self._health_stop.is_set():
                return
            if self._health_thread is not None and self._health_thread.is_alive():
                return
            t = threading.Thread(
                target=self._health_monitor_loop,
                name="source-health-monitor",
                daemon=True,
            )
            self._health_thread = t
            t.start()

    def probe_enabled_sources(self, force: bool = False) -> None:
        """Non-blocking trigger for the background source health monitor."""
        if self._health_stop.is_set():
            return
        with self._health_lock:
            if force:
                self._health_force_requested = True
            has_thread = self._health_thread is not None and self._health_thread.is_alive()
        if not has_thread:
            self._start_health_monitor()
        self._health_wake.set()

    def _refresh_idle_pm_bridge_health(self) -> None:
        if self.bridge.is_active():
            return
        s = self.settings
        if s.capture_source not in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION"):
            self._update_source_health("pm_bridge", "disabled", "")
            return
        avail = check_bridge_availability(s.presentmon_bridge_path, query_version=False)
        if avail["available"]:
            self._update_source_health("pm_bridge", "ready", "")
        else:
            self._update_source_health("pm_bridge", "offline", str(avail.get("reason") or "Unavailable"))

    def _probe_hwinfo_once(self) -> None:
        s = self.settings
        if not s.hwinfo_enabled:
            self._update_source_health("hwinfo", "disabled", "")
            return
        if self.hwinfo.is_recording():
            return
        try:
            probed_url = normalize_base_url(s.hwinfo_base_url)
        except ValueError:
            probed_url = DEFAULT_HWINFO_BASE_URL
        probed_tls = bool(s.hwinfo_verify_tls)
        try:
            self.hwinfo.ping(
                base_url=probed_url,
                verify_tls=probed_tls,
                timeout_s=self._hwinfo_probe_timeout_s,
            )
            new_state, new_detail = "ready", ""
        except Exception as exc:
            new_state, new_detail = "offline", _concise_hwinfo_error(exc)

        # Guard against settings change or recording start while ping was in flight
        cur_s = self.settings
        if not cur_s.hwinfo_enabled or self.hwinfo.is_recording():
            return
        try:
            cur_url = normalize_base_url(cur_s.hwinfo_base_url)
        except ValueError:
            cur_url = DEFAULT_HWINFO_BASE_URL
        if cur_url != probed_url or bool(cur_s.hwinfo_verify_tls) != probed_tls:
            return
        self._update_source_health("hwinfo", new_state, new_detail)

    def _run_health_probe_cycle(self, *, force: bool = False) -> None:
        try:
            self._probe_hwinfo_once()
        except Exception:
            pass
        try:
            self._refresh_idle_pm_bridge_health()
        except Exception:
            pass
        if force:
            try:
                o_snap = self.osltt.snapshot()
                cur_o = self.source_health("osltt")
                if o_snap.connected:
                    if o_snap.state == "RUNNING":
                        self._update_source_health("osltt", "recording", "")
                    elif o_snap.state == "ARMED":
                        self._update_source_health("osltt", "armed", f"Case #{o_snap.target_case_id}" if o_snap.target_case_id is not None else "")
                    elif o_snap.state == "FINALIZING":
                        self._update_source_health("osltt", "finalizing", "")
                    else:
                        self._update_source_health("osltt", "ready", str(o_snap.port or ""))
                elif cur_o.state != "error":
                    self._update_source_health("osltt", "standby", "")
            except Exception:
                pass
            try:
                if not self.settings.sc_telemetry_enabled:
                    self._update_source_health("sc_telemetry", "disabled", "")
                elif self.sc_telemetry.is_recording():
                    self._update_source_health("sc_telemetry", "recording", "")
                else:
                    cur_sc = self.source_health("sc_telemetry")
                    if cur_sc.state == "disabled":
                        self._update_source_health("sc_telemetry", "standby", "")
            except Exception:
                pass

    def _health_monitor_loop(self) -> None:
        while not self._health_stop.is_set():
            self._health_wake.wait(timeout=self._health_probe_interval_s)
            self._health_wake.clear()
            if self._health_stop.is_set():
                break
            with self._health_lock:
                forced = self._health_force_requested
                self._health_force_requested = False
            self._run_health_probe_cycle(force=forced)

    def _on_hwinfo_collector_health(self, state: str, detail: str = "") -> None:
        if not self.settings.hwinfo_enabled:
            self._update_source_health("hwinfo", "disabled", "")
            return
        self._update_source_health("hwinfo", state, detail)

    def _on_sc_collector_health(self, state: str, detail: str = "") -> None:
        if not self.settings.sc_telemetry_enabled:
            self._update_source_health("sc_telemetry", "disabled", "")
            return
        self._update_source_health("sc_telemetry", state, detail)

    def _on_bus_event_for_health(self, ev: dict[str, Any]) -> None:
        if ev.get("type") == "source_status_changed":
            return
        src = str(ev.get("source") or "")
        kind = str(ev.get("kind") or "")
        if src == "OSLTT_SERIAL":
            if kind == "connected":
                self._update_source_health("osltt", "ready", str(ev.get("port") or ""))
            elif kind == "disconnected":
                self._update_source_health("osltt", "standby", "")
            elif kind == "armed":
                cid = ev.get("test_case_id")
                self._update_source_health("osltt", "armed", f"Case #{cid}" if cid is not None else "")
            elif kind in ("running", "shot"):
                self._update_source_health("osltt", "recording", "")
            elif kind == "finalizing":
                self._update_source_health("osltt", "finalizing", "")
            elif kind in ("run_saved", "run_empty", "aborted"):
                snap = self.osltt.snapshot()
                self._update_source_health(
                    "osltt",
                    "ready" if snap.connected else "standby",
                    str(snap.port or "") if snap.connected else "",
                )
            elif kind == "error":
                self._update_source_health("osltt", "error", str(ev.get("message") or "OSLTT error"))
        elif src == "PM_BRIDGE":
            if kind in ("started", "waiting_for_process", "waiting_for_frames"):
                self._update_source_health("pm_bridge", "armed", str(ev.get("process") or ""))
            elif kind == "locked":
                self._update_source_health(
                    "pm_bridge",
                    "locked" if ev.get("wait_for_start") else "recording",
                    "",
                )
            elif kind in ("recording_started", "recording"):
                self._update_source_health("pm_bridge", "recording", "")
            elif kind == "stopped_event":
                self._update_source_health("pm_bridge", "finalizing", "")
            elif kind == "error":
                self._update_source_health("pm_bridge", "error", str(ev.get("message") or "Bridge error"))
            elif kind == "finished":
                b_snap = self.bridge.snapshot()
                if b_snap.state == "ERROR":
                    self._update_source_health("pm_bridge", "error", str(b_snap.last_error or "Bridge error"))
                else:
                    self._refresh_idle_pm_bridge_health()

    def _sync_source_health_for_settings(self, old_s: CaptureSettings, new_s: CaptureSettings) -> None:
        # HWiNFO64
        if not new_s.hwinfo_enabled:
            self._update_source_health("hwinfo", "disabled", "")
        elif not self.hwinfo.is_recording():
            if (
                not old_s.hwinfo_enabled
                or old_s.hwinfo_base_url != new_s.hwinfo_base_url
                or old_s.hwinfo_verify_tls != new_s.hwinfo_verify_tls
            ):
                self._update_source_health("hwinfo", "checking", "")

        # PresentMon Bridge
        if not self.bridge.is_active():
            was_pm = old_s.capture_source in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION")
            now_pm = new_s.capture_source in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION")
            if not now_pm:
                self._update_source_health("pm_bridge", "disabled", "")
            elif (not was_pm) or (old_s.presentmon_bridge_path != new_s.presentmon_bridge_path):
                self._update_source_health("pm_bridge", "checking", "")

        # Star Citizen Telemetry
        if not new_s.sc_telemetry_enabled:
            self._update_source_health("sc_telemetry", "disabled", "")
        elif not self.sc_telemetry.is_recording():
            if (
                not old_s.sc_telemetry_enabled
                or old_s.sc_telemetry_endpoint != new_s.sc_telemetry_endpoint
                or old_s.sc_telemetry_passphrase != new_s.sc_telemetry_passphrase
            ):
                self._update_source_health("sc_telemetry", "standby", "")

    # --- Settings & Armed State ---

    def update_settings(self, new_settings: CaptureSettings) -> None:
        old_s = self.settings
        old_dirs = (old_s.osltt_dir, old_s.presentmon_dir, old_s.capframex_dir)
        new_dirs = (new_settings.osltt_dir, new_settings.presentmon_dir, new_settings.capframex_dir)
        dirs_changed = old_dirs != new_dirs
        was_watching = self.is_watching()
        if was_watching and dirs_changed:
            self.stop_watching()
        self.settings = new_settings
        self.settings.save(self._settings_path)
        if was_watching and dirs_changed and self.has_watch_folders():
            self.start_watching()
        self._sync_bridge_hotkey_listener()
        self._sync_source_health_for_settings(old_s, new_settings)
        self._sync_overlay_config_and_hotkey()
        self.probe_enabled_sources(force=True)

    def patch_settings(self, **changes: Any) -> CaptureSettings:
        """Atomically patch selected fields on current settings and persist."""
        if "ci_target_latency_ms" in changes and "target_precision_ms" not in changes:
            changes["target_precision_ms"] = changes["ci_target_latency_ms"]
        elif "target_precision_ms" in changes and "ci_target_latency_ms" not in changes:
            changes["ci_target_latency_ms"] = changes["target_precision_ms"]
        updated = replace(self.settings, **changes)
        self.update_settings(updated)
        return updated

    def has_watch_folders(self) -> bool:
        return any(
            bool((d or "").strip())
            for d in (self.settings.osltt_dir, self.settings.presentmon_dir, self.settings.capframex_dir)
        )

    def apply_project_domain_source(
        self,
        primary_domain: str | None,
        *,
        manual_override: str | None = None,
    ) -> str:
        """Suggest/apply the domain-matched capture source when switching projects without disrupting active captures."""
        osltt_snap = self.osltt.snapshot()
        capture_active = (
            osltt_snap.state in ("ARMED", "RUNNING")
            or self.bridge.is_active()
            or self.auto_converge.snapshot().running
            or self.standalone_bridge_snapshot().active
        )
        target = resolve_capture_source_for_project(
            primary_domain,
            current_source=self.settings.capture_source,
            manual_override=manual_override,
            capture_active=capture_active,
        )
        if target != self.settings.capture_source:
            self.patch_settings(capture_source=target)
        return target

    @property
    def arm_target(self) -> dict[str, Any] | None:
        """Return a copy of the unified mutually-exclusive arm target (`case`, `project_root`, or `None`)."""
        with self._lock:
            return dict(self._arm_target) if isinstance(self._arm_target, dict) else None

    @property
    def armed_case_id(self) -> int | None:
        with self._lock:
            if isinstance(self._arm_target, dict) and self._arm_target.get("kind") == ARM_KIND_CASE:
                return int(self._arm_target["case_id"])
            return None

    @property
    def armed_project_id(self) -> int | None:
        with self._lock:
            if isinstance(self._arm_target, dict) and self._arm_target.get("kind") == ARM_KIND_PROJECT_ROOT:
                return int(self._arm_target["project_id"])
            return None

    def is_project_root_armed(self, project_id: int | None = None) -> bool:
        with self._lock:
            if not (isinstance(self._arm_target, dict) and self._arm_target.get("kind") == ARM_KIND_PROJECT_ROOT):
                return False
            if project_id is not None:
                return int(self._arm_target["project_id"]) == int(project_id)
            return True

    def pending_quick_capture(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._pending_quick_capture) if isinstance(self._pending_quick_capture, dict) else None

    def _clear_pending_quick_capture(self) -> dict[str, Any] | None:
        with self._lock:
            cur = self._pending_quick_capture
            self._pending_quick_capture = None
            return dict(cur) if isinstance(cur, dict) else None

    def _resolve_display_name_cached(self, exe_path: str, exe_name: str) -> str:
        clean_exe = Path(str(exe_name or "").strip()).name
        clean_path = str(exe_path or "").strip()
        if not clean_exe:
            return ""
        cache_key = (clean_path.lower(), clean_exe.lower())
        with self._lock:
            cached = self._exe_display_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            meta = extract_exe_metadata(clean_path or None, clean_exe)
            disp = str(meta.get("display_name") or clean_exe).strip() or clean_exe
        except Exception:
            disp = clean_exe
        with self._lock:
            if len(self._exe_display_cache) > 128:
                self._exe_display_cache.clear()
            self._exe_display_cache[cache_key] = disp
        return disp

    def resolve_focused_3d_target(self) -> dict[str, Any] | None:
        """Query `Foreground3DTracker` for an active focused 3D process (`pid`, `exe_name`, `exe_path`).

        Refuses cleanly (returns `None`) on desktop, denylisted browsers/IDEs, or Back Porch itself.
        When the passive overlay stream is running (or tracker already observed a foreground window),
        strictly enforces `Foreground3DTracker.is_3d_app_focused`; when the passive stream is stopped
        (e.g. overlay disabled), falls back to querying the foreground window and validating against
        `Foreground3DTracker.is_denylisted()`.
        """
        fg_state = self.overlay_live_stream.current_state()
        if fg_state.is_3d_app_focused and fg_state.active_pid and fg_state.active_exe:
            if not self.overlay_live_stream.tracker.is_denylisted(fg_state.active_pid, fg_state.active_exe):
                exe_path = fg_state.active_exe_path or query_exe_path_for_pid(fg_state.active_pid)
                return {
                    "pid": int(fg_state.active_pid),
                    "exe_name": Path(str(fg_state.active_exe)).name,
                    "exe_path": str(exe_path or ""),
                }
            return None

        # If live stream is running and tracker says no 3D app is focused, respect that gate strictly.
        if self.overlay_live_stream.is_running() or fg_state.foreground_pid is not None:
            return None

        # Fallback when overlay passive stream is stopped: inspect current foreground window + denylist.
        try:
            raw = self._foreground_query()
            if isinstance(raw, tuple) and len(raw) >= 3:
                fg_pid, fg_exe, fg_path = raw[0], str(raw[1] or ""), str(raw[2] or "")
            elif isinstance(raw, tuple) and len(raw) >= 2:
                fg_pid, fg_exe, fg_path = raw[0], str(raw[1] or ""), ""
            else:
                return None
        except Exception:
            return None

        if fg_pid is None or int(fg_pid) <= 0:
            return None
        clean_exe = Path(fg_exe or fg_path).name
        if not clean_exe:
            return None
        if self.overlay_live_stream.tracker.is_denylisted(int(fg_pid), clean_exe):
            return None
        if not fg_path:
            fg_path = query_exe_path_for_pid(int(fg_pid))
        return {
            "pid": int(fg_pid),
            "exe_name": clean_exe,
            "exe_path": str(fg_path or ""),
        }

    def _resolve_process_snapshot_for_case(
        self,
        case_id: int,
        *,
        presentmon_pid: int | None = None,
        merge_cached: bool = True,
    ) -> CaptureProcessSnapshot:
        """Resolve live game + scaler process fingerprints safely without blocking UI callers."""
        target_exe: str | None = None
        app_hint: str | None = None
        try:
            brief = services.get_test_case_brief(int(case_id))
            if brief:
                proj_exe = str(brief.get("target_game_exe") or "").strip()
                app_exe = str(brief.get("app_executable") or "").strip()
                target_exe = proj_exe or (app_exe if (app_exe and not is_scaler_wrapper_exe(app_exe)) else None)
                app_hint = str(brief.get("app_title") or "").strip() or None
        except Exception:
            pass
        try:
            live = resolve_capture_processes(
                presentmon_pid=presentmon_pid,
                target_game_exe=target_exe,
                app_hint=app_hint,
            )
        except Exception:
            live = CaptureProcessSnapshot()

        with self._lock:
            cached = self._case_process_snapshots.get(int(case_id)) if merge_cached else None
            merged = cached.merge_with(live) if cached is not None else live
            if not merged.is_empty():
                self._case_process_snapshots[int(case_id)] = merged
            return merged

    def armed_tuning_verification(self) -> dict[str, Any] | None:
        """Return the latest advisory Pre-Arm Hardware Tuning verification result (or None)."""
        with self._tuning_verification_lock:
            return dict(self._armed_tuning_verification) if isinstance(self._armed_tuning_verification, dict) else None

    def verify_armed_tuning(self, case_id: int | None = None) -> dict[str, Any] | None:
        """Verify the armed case's linked component profiles against live SMBIOS + HWiNFO64 once (fail-soft)."""
        target_id = int(case_id) if case_id is not None else self.armed_case_id
        if target_id is None:
            with self._tuning_verification_lock:
                self._armed_tuning_verification = None
            with self._overlay_cache_lock:
                self._overlay_tuning_cue = None
            return None
        try:
            tc_brief = services.get_test_case_brief(target_id)
            comp_profiles = tc_brief.get("component_profiles") if isinstance(tc_brief, dict) else None
            if not isinstance(comp_profiles, dict) or not comp_profiles:
                with self._tuning_verification_lock:
                    self._armed_tuning_verification = None
                with self._overlay_cache_lock:
                    self._overlay_tuning_cue = None
                return None

            observed = self._collect_hardware_snapshot_safe()
            res = verify_profiles_against_snapshot(comp_profiles, observed)
            prof_summary = str((res.get("resolved") or {}).get("summary_badge") or "").strip()
            full_res: dict[str, Any] = {
                **res,
                "case_id": target_id,
                "profile_name": prof_summary or None,
                "observed_summary": observed.get("summary_label") if isinstance(observed, dict) else None,
                "observed_hash": observed.get("snapshot_hash") if isinstance(observed, dict) else None,
            }
            with self._tuning_verification_lock:
                self._armed_tuning_verification = full_res
            tuning_banner = build_hw_tuning_mismatch_banner(full_res)
            with self._overlay_cache_lock:
                self._overlay_tuning_cue = tuning_banner
            if full_res["status"] == "mismatch":
                self._log(
                    "WARNING",
                    f"Component Profile Mismatch on Case #{target_id} ({prof_summary}): {full_res['summary']}",
                )
            self.events.put(
                {
                    "source": "UI",
                    "kind": "tuning_verification",
                    "case_id": target_id,
                    "verification": dict(full_res),
                }
            )
            return full_res
        except Exception as exc:
            self._log("WARNING", f"Pre-arm profile check skipped (capture unaffected): {exc}")
            return None

    def arm_case(self, test_case_id: int | None) -> None:
        norm_id = int(test_case_id) if test_case_id is not None else None
        if self.auto_converge.is_running() and norm_id != self.auto_converge.snapshot().case_id:
            self.auto_converge.stop()
        with self._lock:
            prev_armed = (
                int(self._arm_target["case_id"])
                if (isinstance(self._arm_target, dict) and self._arm_target.get("kind") == ARM_KIND_CASE)
                else None
            )
            self._arm_target = make_case_arm_target(norm_id) if norm_id is not None else None
            if norm_id is not None:
                self._case_process_snapshots.pop(norm_id, None)
        setup_cue: dict[str, str] | None = None
        if norm_id is not None and prev_armed is not None and prev_armed != norm_id:
            try:
                tr = services.compute_case_setup_transition(prev_armed, norm_id)
                if tr.is_group_boundary and tr.label:
                    setup_cue = build_setup_change_warning_banner(tr.label)
            except Exception:
                setup_cue = None
        with self._overlay_cache_lock:
            self._overlay_brief_cache = (None, None)
            self._overlay_siblings_cache = (None, [])
            self._overlay_setup_cue = setup_cue
            self._overlay_tuning_cue = None
            if norm_id != self._overlay_saved_case_id:
                self._overlay_saved_case_id = None
                self._overlay_saved_pm_summary = None
                self._overlay_saved_pm_mode_counts = None
                self._overlay_saved_osltt_summary = None
            self._overlay_saved_active = False
        if norm_id is None:
            with self._tuning_verification_lock:
                self._armed_tuning_verification = None
            self.events.put({"source": "UI", "kind": "tuning_verification", "case_id": None, "verification": None})
        else:
            self.verify_armed_tuning(norm_id)
        if test_case_id is not None and self.settings.auto_watch_on_arm and self.has_watch_folders() and not self.is_watching():
            self.start_watching()
        self._log("INFO", f"Armed Test Case #{test_case_id}" if test_case_id is not None else "Disarmed target test case")
        if norm_id is not None:
            self.probe_enabled_sources(force=True)
        self.sync_overlay_state(refresh_case=True)

    def arm_project_root(self, project_id: int, project_name: str = "") -> None:
        """Arm the active Project Root Node for Stage 1 Quick-Capture (mutually exclusive with case arming)."""
        pid = int(project_id)
        pname = str(project_name or "").strip() or f"Project #{pid}"
        if self.auto_converge.is_running():
            self.auto_converge.stop()
        with self._lock:
            self._arm_target = make_project_root_arm_target(pid, pname)
        with self._overlay_cache_lock:
            self._overlay_brief_cache = (None, None)
            self._overlay_siblings_cache = (None, [])
            self._overlay_setup_cue = None
            self._overlay_tuning_cue = None
            self._overlay_saved_active = False
        with self._tuning_verification_lock:
            self._armed_tuning_verification = None
        self.events.put({"source": "UI", "kind": "tuning_verification", "case_id": None, "verification": None})
        self._log("INFO", f"Quick-Armed Project Root '{pname}' (#{pid})")
        self.probe_enabled_sources(force=True)
        self.sync_overlay_state(refresh_case=True)

    def disarm(self) -> None:
        """Clear any armed Test Case or armed Project Root."""
        self.arm_case(None)

    def forget_run(self, run_id: int) -> None:
        """Evict a deleted run_id from the pairing cache immediately."""
        target = int(run_id)
        with self._lock:
            stale_cases = [cid for cid, info in self._latest_run_by_case.items() if info["run_id"] == target]
            for cid in stale_cases:
                del self._latest_run_by_case[cid]
        with self._overlay_cache_lock:
            self._overlay_brief_cache = (None, None)
            self._overlay_siblings_cache = (None, [])
        self.sync_overlay_state(refresh_case=True)

    def is_watching(self) -> bool:
        with self._lock:
            return self._watching

    @property
    def watcher_backend(self) -> str:
        return self._backend_name

    def activity_log(self) -> list[dict[str, str]]:
        with self._lock:
            return list(self._activity_log)

    def _log(self, level: str, message: str) -> None:
        entry = {"ts": datetime.now().strftime("%H:%M:%S"), "level": level, "message": message}
        with self._lock:
            self._activity_log.appendleft(entry)

    def _emit_ui(
        self,
        kind: str,
        message: str,
        *,
        refresh: bool = False,
        level: str = "info",
        **extra: Any,
    ) -> None:
        self._log(level.upper(), message)
        self.events.put(
            {"source": "WATCHER", "kind": kind, "message": message, "refresh": refresh, "level": level, **extra}
        )

    # --- Star Citizen Local Telemetry (Fail-Soft Optional Enrichment) ---

    def test_sc_telemetry_connection(
        self,
        endpoint: str | None = None,
        passphrase: str | None = None,
        timeout_s: float = 2.5,
    ) -> SCConnectionStatus:
        ep = (endpoint if endpoint is not None else self.settings.sc_telemetry_endpoint).strip() or DEFAULT_SC_ENDPOINT
        pw = passphrase if passphrase is not None else self.settings.sc_telemetry_passphrase
        st = self.sc_telemetry.test_connection(endpoint=ep, passphrase=pw, timeout_s=timeout_s)
        if self.settings.sc_telemetry_enabled and ep == (self.settings.sc_telemetry_endpoint or DEFAULT_SC_ENDPOINT):
            if st.connected:
                self._update_source_health("sc_telemetry", "ready", "" if st.debug_info_enabled else "Debug Info OFF")
            else:
                self._update_source_health("sc_telemetry", "offline", st.status_code or "Unavailable")
        return st

    def _should_record_sc_telemetry(
        self,
        case_id: int | None,
        *,
        process_name: str | None = None,
    ) -> bool:
        if not self.settings.sc_telemetry_enabled:
            return False
        if not self.settings.sc_telemetry_auto_star_citizen_only:
            return True
        target_exe: str | None = None
        app_title: str | None = None
        cached_exe: str | None = None
        if case_id is not None:
            try:
                brief = services.get_test_case_brief(int(case_id))
                if brief:
                    target_exe = str(brief.get("target_game_exe") or brief.get("app_executable") or "").strip() or None
                    app_title = str(brief.get("app_title") or "").strip() or None
            except Exception:
                pass
            with self._lock:
                snap = self._case_process_snapshots.get(int(case_id))
                if snap is not None and snap.game is not None and snap.game.exe:
                    cached_exe = str(snap.game.exe)
        return is_star_citizen_target(
            target_exe=target_exe,
            app_title=app_title,
            running_exe=process_name or cached_exe,
        )

    def _start_sc_telemetry_if_applicable(
        self,
        case_id: int | None,
        *,
        process_name: str | None = None,
    ) -> None:
        try:
            if self.sc_telemetry.is_recording():
                return
            if not self._should_record_sc_telemetry(case_id, process_name=process_name):
                return
            self.sc_telemetry.start(
                endpoint=self.settings.sc_telemetry_endpoint,
                passphrase=self.settings.sc_telemetry_passphrase,
                on_status=self._log,
                on_health=self._on_sc_collector_health,
            )
        except Exception as exc:
            self._log("WARNING", f"Star Citizen telemetry start skipped: {exc}")

    def _stop_sc_telemetry_safe(
        self,
        *,
        discard: bool = False,
        anchor_mono: float | None = None,
    ) -> SCTelemetryCaptureResult | None:
        try:
            if not self.sc_telemetry.is_recording():
                return None
            return self.sc_telemetry.stop(timeout_s=1.5, discard=discard, anchor_mono=anchor_mono)
        except Exception as exc:
            self._log("WARNING", f"Star Citizen telemetry stop warning (capture unaffected): {exc}")
            return None

    # --- HWiNFO64 REST API Telemetry (Read-Only Fail-Soft Background Poller) ---

    def test_hwinfo_connection(
        self,
        base_url: str | None = None,
        verify_tls: bool | None = None,
        timeout_s: float = 1.0,
    ) -> HWiNFOConnectionStatus:
        url = (base_url if base_url is not None else self.settings.hwinfo_base_url).strip() or DEFAULT_HWINFO_BASE_URL
        vtls = bool(self.settings.hwinfo_verify_tls if verify_tls is None else verify_tls)
        st = self.hwinfo.test_connection(base_url=url, verify_tls=vtls, timeout_s=timeout_s)
        if self.settings.hwinfo_enabled and not self.hwinfo.is_recording():
            try:
                norm_tested = normalize_base_url(url)
                norm_cfg = normalize_base_url(self.settings.hwinfo_base_url)
            except ValueError:
                norm_tested, norm_cfg = url, self.settings.hwinfo_base_url
            if norm_tested == norm_cfg:
                if st.connected:
                    self._update_source_health("hwinfo", "ready", "")
                else:
                    detail = st.error_code or "Unreachable"
                    if detail == "UNREACHABLE":
                        detail = "Unreachable"
                    self._update_source_health("hwinfo", "offline", detail)
        return st

    def fetch_hwinfo_sdb_and_read(
        self,
        base_url: str | None = None,
        verify_tls: bool | None = None,
        timeout_s: float = 1.5,
    ) -> tuple[list[SDBReading], ReadSnapshot | None]:
        url = (base_url if base_url is not None else self.settings.hwinfo_base_url).strip() or DEFAULT_HWINFO_BASE_URL
        vtls = bool(self.settings.hwinfo_verify_tls if verify_tls is None else verify_tls)
        return self.hwinfo.fetch_sdb_and_read(base_url=url, verify_tls=vtls, timeout_s=timeout_s)

    def _start_hwinfo_if_applicable(self) -> None:
        try:
            if not self.settings.hwinfo_enabled:
                return
            if self.hwinfo.is_recording():
                return
            sel = list(self.settings.hwinfo_selected_sensor_ids or ())
            if not sel:
                self._log("INFO", "HWiNFO enabled with 0 selected sensors — configure sensors to capture.")
                return
            self.hwinfo.start(
                base_url=self.settings.hwinfo_base_url,
                selected_sensor_ids=sel,
                poll_interval_ms=int(self.settings.hwinfo_poll_interval_ms or DEFAULT_HWINFO_POLL_MS),
                verify_tls=bool(self.settings.hwinfo_verify_tls),
                on_status=self._log,
                on_health=self._on_hwinfo_collector_health,
            )
        except Exception as exc:
            self._log("WARNING", f"HWiNFO telemetry start skipped: {exc}")

    def _stop_hwinfo_safe(
        self,
        *,
        discard: bool = False,
        anchor_epoch_s: float | None = None,
    ) -> HWiNFOCaptureResult | None:
        try:
            if not self.hwinfo.is_recording():
                return None
            return self.hwinfo.stop(timeout_s=1.5, discard=discard, anchor_epoch_s=anchor_epoch_s)
        except Exception as exc:
            self._log("WARNING", f"HWiNFO telemetry stop warning (capture unaffected): {exc}")
            return None

    def _collect_hardware_snapshot_safe(self) -> dict[str, Any] | None:
        """Collect cached SMBIOS + latest HWiNFO64 tuning snapshot once per run (fail-soft)."""
        try:
            hwinfo_snap: Any = None
            hwinfo_sdb: dict[str, SDBReading] | None = None
            if self.settings.hwinfo_enabled:
                try:
                    hwinfo_snap, hwinfo_sdb = self.hwinfo.snapshot_full_once(
                        base_url=self.settings.hwinfo_base_url,
                        verify_tls=bool(self.settings.hwinfo_verify_tls),
                        timeout_s=0.6,
                        max_cache_age_s=30.0,
                    )
                except Exception as exc:
                    self._log("WARNING", f"HWiNFO snapshot read skipped (capture unaffected): {exc}")
                    hwinfo_snap, hwinfo_sdb = self.hwinfo.latest_full_snapshot()
            return collect_hardware_snapshot(
                hwinfo_sensors=hwinfo_snap,
                hwinfo_sdb_by_id=hwinfo_sdb,
            )
        except Exception as exc:
            self._log("WARNING", f"Hardware snapshot collection failed (capture unaffected): {exc}")
            return None

    # --- Global Hotkey Listener & Standalone PresentMon Bridge Controller ---

    def _play_cue_safe(self, kind: str) -> None:
        if not self.settings.bridge_audio_cues:
            return
        play_audio_cue(kind, beep_fn=self._beep_fn, async_play=self._beep_fn is None)

    def bridge_hotkey_status(self) -> HotkeyListenerStatus:
        return self.hotkey_listener.status()

    def pause_bridge_hotkey(self, reason: str = "ui_edit") -> None:
        self.hotkey_listener.pause(reason)
        self.overlay_hotkey_listener.pause(reason)

    def resume_bridge_hotkey(self, reason: str = "ui_edit") -> None:
        self.hotkey_listener.resume(reason)
        self.overlay_hotkey_listener.resume(reason)

    # --- Native DirectComposition Overlay Integration ---

    def _resolve_pm_api_dll_path(self) -> Path | None:
        exe = resolve_bridge_exe_path(self.settings.presentmon_bridge_path)
        if exe is not None:
            cand = exe.parent / "PresentMonAPI2Loader.dll"
            if cand.is_file():
                return cand
        fallback = Path(BASE_DIR).resolve() / "native" / "presentmon-bridge" / "PresentMonAPI2Loader.dll"
        return fallback if fallback.is_file() else None

    def _on_overlay_live_stream_update(self, _fg_state: Foreground3DState, is_transition: bool) -> None:
        if not self.settings.overlay_enabled:
            return
        if is_transition:
            self._enqueue_overlay_sync()
        else:
            hz = clamp_overlay_graph_hz(self.settings.overlay_graph_hz)
            min_iv = max(0.012, (1.0 / float(hz)) * 0.9)
            self._enqueue_overlay_sync(throttle_key="pm_live_graph", min_interval_s=min_iv)

    def _sample_live_hwinfo_gpu_telemetry(self) -> dict[str, float]:
        """Lazily extract GPU power (W) and temp (C) from HWiNFO cache when ready (fail-soft, max ~1 Hz)."""
        if not self.settings.hwinfo_enabled:
            return {}
        if self.source_health("hwinfo").state not in ("ready", "recording"):
            return {}
        now = time.monotonic()
        with self._overlay_cache_lock:
            ts_cached, cached_val = self._live_hwinfo_gpu_cache
            if (now - ts_cached) < 1.5:
                return dict(cached_val)
        out: dict[str, float] = {}
        try:
            snap, sdb = self.hwinfo.latest_full_snapshot()
            if snap is None or not sdb:
                snap, sdb = self.hwinfo.snapshot_full_once(
                    base_url=self.settings.hwinfo_base_url,
                    verify_tls=bool(self.settings.hwinfo_verify_tls),
                    timeout_s=0.35,
                    max_cache_age_s=2.0,
                )
            if snap is not None and sdb:
                readings = getattr(snap, "values", None) or {}
                for sid, meta in sdb.items():
                    val = readings.get(sid)
                    if val is None or not math.isfinite(float(val)):
                        continue
                    s_name = str(getattr(meta, "sensor_name", "") or "").lower()
                    r_name = str(getattr(meta, "reading_name", "") or "").lower()
                    if "gpu" not in s_name and "gpu" not in r_name:
                        continue
                    if "power_w" not in out and r_name in ("gpu power", "total board power", "gpu core power", "gpu chip power"):
                        out["power_w"] = float(val)
                    elif "temp_c" not in out and r_name in ("gpu temperature", "gpu temp"):
                        out["temp_c"] = float(val)
                    if "power_w" in out and "temp_c" in out:
                        break
        except Exception:
            out = {}
        with self._overlay_cache_lock:
            self._live_hwinfo_gpu_cache = (now, dict(out))
        return out

    def overlay_status(self) -> OverlayStatus:
        return self.overlay.status()

    def overlay_hotkey_status(self) -> HotkeyListenerStatus:
        return self.overlay_hotkey_listener.status()

    def toggle_overlay_module(self) -> bool:
        """Start or stop the entire Native Overlay module (process + passive PM live feed).

        Preserves Visibility Mode, During Capture, Monitor, Corner, UI Scale, and Hotkey untouched.
        Returns the new `overlay_enabled` boolean state.
        """
        new_enabled = not bool(self.settings.overlay_enabled)
        self.patch_settings(overlay_enabled=new_enabled)
        self.events.put({"source": "OVERLAY", "kind": "module_toggled", "enabled": new_enabled})
        return new_enabled

    def toggle_overlay_visibility(self) -> bool:
        """Toggle the Native Overlay module on/off (unified with master toggle & status bar click)."""
        return self.toggle_overlay_module()

    def handle_overlay_toggle_hotkey(self) -> bool:
        """Host-side global hotkey (`Ctrl+Shift+O`) starts/stops the entire overlay module."""
        return self.toggle_overlay_module()

    def _overlay_config_from_settings(self) -> OverlayConfig:
        s = self.settings
        return OverlayConfig(
            enabled=bool(s.overlay_enabled),
            monitor_index=int(s.overlay_monitor_index),
            corner=str(s.overlay_corner or "tl"),
            scale=float(s.overlay_scale),
            visibility_mode=str(s.overlay_visibility_mode or DEFAULT_VISIBILITY_MODE),
            capture_behavior=str(s.overlay_capture_behavior or DEFAULT_CAPTURE_BEHAVIOR),
            graph_hz=clamp_overlay_graph_hz(s.overlay_graph_hz),
            toggle_hotkey=str(s.overlay_toggle_hotkey or "").strip(),
        )

    def _sync_overlay_config_and_hotkey(self) -> None:
        cfg = self._overlay_config_from_settings().normalized()
        try:
            # Always keep manual_hidden cleared; master on/off + orthogonal modes govern visibility
            self.overlay.set_manual_hidden(False)
            self.overlay.configure(cfg)
        except Exception as exc:
            self._log("WARNING", f"Overlay configuration skipped: {exc}")

        if hasattr(self.overlay_live_stream, "set_update_hz"):
            self.overlay_live_stream.set_update_hz(cfg.graph_hz)

        if cfg.enabled:
            excluded: list[int] = []
            if self.overlay.child_pid:
                excluded.append(self.overlay.child_pid)
            self.overlay_live_stream.set_excluded_pids(excluded)
            if self._start_overlay_live_stream:
                self.overlay_live_stream.start()
        else:
            with self._overlay_cache_lock:
                self._overlay_frozen_sent = False
            self.overlay_live_stream.stop()

        # Host-side master hotkey stays registered whenever configured, even when overlay is OFF!
        should_listen = bool(cfg.toggle_hotkey)
        if not should_listen:
            self.overlay_hotkey_listener.stop()
        else:
            try:
                parse_hotkey_spec(cfg.toggle_hotkey)
                cur = self.overlay_hotkey_listener.status()
                if not (cur.active and cur.combo == cfg.toggle_hotkey):
                    st = self.overlay_hotkey_listener.rebind(cfg.toggle_hotkey)
                    if st.backend_mode == "error":
                        self._log("WARNING", f"Overlay hotkey '{cfg.toggle_hotkey}' could not bind: {st.last_error}")
            except ValueError as exc:
                self._log("WARNING", f"Overlay hotkey '{cfg.toggle_hotkey}' invalid: {exc}")
                self.overlay_hotkey_listener.stop()
            except Exception as exc:
                self._log("WARNING", f"Overlay hotkey listener start failed: {exc}")

        if cfg.enabled:
            self.sync_overlay_state(refresh_case=True)

    def _get_overlay_case_and_siblings(
        self,
        case_id: int | None,
        *,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        if case_id is None:
            with self._overlay_cache_lock:
                self._overlay_brief_cache = (None, None)
                self._overlay_siblings_cache = (None, [])
            return None, []
        with self._overlay_cache_lock:
            cached_cid, cached_brief = self._overlay_brief_cache
            sib_cid, cached_sibs = self._overlay_siblings_cache
            if not force_refresh and cached_cid == case_id and cached_brief is not None and sib_cid == case_id:
                return cached_brief, cached_sibs
        brief: dict[str, Any] | None = None
        sibs: list[dict[str, Any]] = []
        try:
            brief, sibs = services.get_test_case_brief_with_siblings(int(case_id))
        except Exception:
            try:
                brief = services.get_test_case_brief(int(case_id))
                sibs = [brief] if brief is not None else []
            except Exception:
                brief = None
                sibs = []
        with self._overlay_cache_lock:
            self._overlay_brief_cache = (case_id, brief)
            self._overlay_siblings_cache = (case_id, sibs)
        return brief, sibs

    def _get_overlay_case_brief(self, case_id: int | None, *, force_refresh: bool = False) -> dict[str, Any] | None:
        brief, _sibs = self._get_overlay_case_and_siblings(case_id, force_refresh=force_refresh)
        return brief

    def _record_saved_run_for_overlay(
        self,
        case_id: int,
        run_id: int | None,
        *,
        osltt_payload: dict[str, Any] | None = None,
        present_mode_counts: dict[str, int] | None = None,
    ) -> None:
        pm_summary: dict[str, Any] | None = None
        osltt_summary: dict[str, Any] | None = None

        if osltt_payload is not None:
            meas = osltt_payload.get("measurements") or []
            vals = [
                float(m["total_system_input_lag_ms"])
                for m in meas
                if isinstance(m, dict)
                and m.get("total_system_input_lag_ms") is not None
                and not m.get("is_excluded")
            ]
            failed = int(osltt_payload.get("failed_shots") or 0)
            if vals:
                osltt_summary = {
                    "e2e_avg_ms": sum(vals) / float(len(vals)),
                    "e2e_min_ms": min(vals),
                    "e2e_max_ms": max(vals),
                    "valid_shots": len(vals),
                    "total_shots": len(vals) + failed,
                }

        if run_id is not None:
            try:
                run_data = services.list_test_runs(int(case_id))
                target_run = next(
                    (r for r in (run_data.get("runs") or []) if int(r["id"]) == int(run_id)),
                    None,
                )
                if target_run is not None:
                    pm_summary = target_run
            except Exception:
                pm_summary = None

        with self._overlay_cache_lock:
            self._overlay_brief_cache = (None, None)
            self._overlay_siblings_cache = (None, [])
            if self._overlay_saved_case_id != int(case_id):
                self._overlay_saved_pm_summary = None
                self._overlay_saved_pm_mode_counts = None
                self._overlay_saved_osltt_summary = None
            self._overlay_saved_case_id = int(case_id)
            if pm_summary is not None:
                self._overlay_saved_pm_summary = pm_summary
            if present_mode_counts is not None:
                self._overlay_saved_pm_mode_counts = dict(present_mode_counts)
            if osltt_summary is not None:
                self._overlay_saved_osltt_summary = osltt_summary
            self._overlay_saved_active = True
            self._overlay_saved_at = time.monotonic()
            old_t = self._overlay_saved_grace_timer
            if old_t is not None:
                try:
                    old_t.cancel()
                except Exception:
                    pass
            gt = threading.Timer(SAVED_GRACE_WINDOW_S + 0.1, self._on_overlay_saved_grace_expired)
            gt.daemon = True
            gt.name = "overlay-saved-grace"
            self._overlay_saved_grace_timer = gt
            gt.start()

        self.sync_overlay_state(refresh_case=True)

    def _on_overlay_saved_grace_expired(self) -> None:
        with self._overlay_cache_lock:
            self._overlay_saved_grace_timer = None
            if (time.monotonic() - self._overlay_saved_at) >= SAVED_GRACE_WINDOW_S:
                self._overlay_saved_active = False
        self._enqueue_overlay_sync()

    def _enqueue_overlay_sync(
        self,
        *,
        refresh_case: bool = False,
        throttle_key: str | None = None,
        min_interval_s: float = 0.0,
    ) -> None:
        """Schedule a coalesced overlay sync on a background daemon thread so capture threads never block."""
        if not self.settings.overlay_enabled or self._overlay_sync_stop.is_set():
            return
        with self._overlay_sync_req_lock:
            cur = self._overlay_sync_pending
            if cur is None:
                self._overlay_sync_pending = {
                    "refresh_case": bool(refresh_case),
                    "throttle_key": throttle_key,
                    "min_interval_s": float(min_interval_s),
                }
            else:
                # Non-throttled urgent events override a pending throttled tick
                cur["refresh_case"] = bool(cur["refresh_case"] or refresh_case)
                if not throttle_key or float(min_interval_s) <= 0.0:
                    cur["throttle_key"] = None
                    cur["min_interval_s"] = 0.0
            if self._overlay_sync_thread is None or not self._overlay_sync_thread.is_alive():
                t = threading.Thread(
                    target=self._overlay_sync_worker,
                    name="overlay-sync-worker",
                    daemon=True,
                )
                self._overlay_sync_thread = t
                t.start()
            self._overlay_sync_ev.set()

    def _overlay_sync_worker(self) -> None:
        while not self._overlay_sync_stop.is_set():
            self._overlay_sync_ev.wait(timeout=1.0)
            self._overlay_sync_ev.clear()
            if self._overlay_sync_stop.is_set():
                break
            with self._overlay_sync_req_lock:
                req = self._overlay_sync_pending
                self._overlay_sync_pending = None
            if req is None:
                continue
            self.sync_overlay_state(
                refresh_case=bool(req["refresh_case"]),
                throttle_key=req["throttle_key"],
                min_interval_s=float(req["min_interval_s"]),
            )

    def _on_bus_event_for_live_osltt(self, ev: dict[str, Any]) -> None:
        """Maintain the thread-safe in-memory OSLTT live shot buffer from EventBus events."""
        if ev.get("source") != "OSLTT_SERIAL":
            return
        kind = str(ev.get("kind") or "")
        raw_cid = ev.get("case_id") if ev.get("case_id") is not None else ev.get("test_case_id")
        cid: int | None = None
        if raw_cid is not None:
            try:
                cid = int(raw_cid)
            except (TypeError, ValueError):
                cid = None

        raw_tgt = ev.get("target_shots")
        tgt: int | None = None
        if raw_tgt is not None:
            try:
                tgt = max(1, int(raw_tgt))
            except (TypeError, ValueError):
                tgt = None

        if kind == "armed":
            with self._live_osltt_lock:
                self._live_osltt_active = True
                self._live_osltt_case_id = cid if cid is not None else self.armed_case_id
                if tgt is not None:
                    self._live_osltt_target_shots = tgt
                self._live_osltt_shots = []
            return

        if kind == "running":
            with self._live_osltt_lock:
                eff_cid = cid if cid is not None else self._live_osltt_case_id
                if (not self._live_osltt_active) or (eff_cid is not None and self._live_osltt_case_id != eff_cid):
                    self._live_osltt_shots = []
                self._live_osltt_active = True
                self._live_osltt_case_id = eff_cid if eff_cid is not None else self.armed_case_id
                if tgt is not None:
                    self._live_osltt_target_shots = tgt
            return

        if kind == "shot":
            is_valid = bool(ev.get("valid", False))
            raw_val = ev.get("e2e_ms") if "e2e_ms" in ev else ev.get("latency_ms")
            e2e_val: float | None = None
            if is_valid:
                try:
                    cand = float(raw_val)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    return
                if not math.isfinite(cand):
                    return
                e2e_val = cand

            with self._live_osltt_lock:
                eff_cid = cid if cid is not None else (
                    self._live_osltt_case_id if self._live_osltt_case_id is not None else self.armed_case_id
                )
                if not self._live_osltt_active or (
                    eff_cid is not None and self._live_osltt_case_id is not None and self._live_osltt_case_id != eff_cid
                ):
                    self._live_osltt_shots = []
                    self._live_osltt_active = True
                    self._live_osltt_case_id = eff_cid
                elif self._live_osltt_case_id is None and eff_cid is not None:
                    self._live_osltt_case_id = eff_cid
                if tgt is not None:
                    self._live_osltt_target_shots = tgt

                raw_idx = ev.get("shot_idx")
                if raw_idx is None:
                    raw_idx = len(self._live_osltt_shots) + 1
                try:
                    shot_idx = int(raw_idx)
                except (TypeError, ValueError):
                    shot_idx = len(self._live_osltt_shots) + 1

                self._live_osltt_shots.append(
                    {
                        "shot_idx": shot_idx,
                        "e2e_ms": e2e_val,
                        "valid": is_valid,
                    }
                )
            return

        if kind in ("aborted", "disconnected", "run_empty", "run_saved"):
            with self._live_osltt_lock:
                self._live_osltt_active = False
                self._live_osltt_case_id = None
                self._live_osltt_shots = []

    def get_live_osltt_state(self, case_id: int | None = None) -> dict[str, Any]:
        """Return a thread-safe read-only snapshot of the active OSLTT shot buffer (isolated by case_id if given)."""
        with self._live_osltt_lock:
            active = bool(self._live_osltt_active)
            buf_cid = self._live_osltt_case_id
            target = int(self._live_osltt_target_shots)
            if case_id is not None and buf_cid != int(case_id):
                return {
                    "active": False,
                    "case_id": buf_cid,
                    "target_shots": target,
                    "shots": [],
                }
            return {
                "active": active,
                "case_id": buf_cid,
                "target_shots": target,
                "shots": [dict(s) for s in self._live_osltt_shots],
            }

    def _on_bus_event_for_overlay(self, ev: dict[str, Any]) -> None:
        if not self.settings.overlay_enabled:
            return
        if ev.get("type") == "source_status_changed":
            self._enqueue_overlay_sync()
            return
        src = str(ev.get("source") or "")
        kind = str(ev.get("kind") or "")
        if src == "OVERLAY":
            return
        if src == "PM_BRIDGE" and kind in ("recording", "standalone_tick"):
            self._enqueue_overlay_sync(throttle_key="pm_tick", min_interval_s=1.0)
            return
        if src == "OSLTT_SERIAL" and kind == "shot":
            with self._overlay_cache_lock:
                self._overlay_saved_active = False
            self._enqueue_overlay_sync()
            return
        if src == "PM_BRIDGE" and kind in ("started", "recording_started", "locked"):
            with self._overlay_cache_lock:
                self._overlay_saved_active = False
            self._enqueue_overlay_sync()
            return
        if src in ("OSLTT_SERIAL", "PM_BRIDGE", "AUTO_CONVERGE"):
            if kind in (
                "connected",
                "disconnected",
                "armed",
                "aborted",
                "run_empty",
                "waiting_for_process",
                "waiting_for_frames",
                "stopped_event",
                "finished",
                "error",
                "started",
                "tick",
            ):
                self._enqueue_overlay_sync()

    def sync_overlay_state(
        self,
        *,
        refresh_case: bool = False,
        throttle_key: str | None = None,
        min_interval_s: float = 0.0,
    ) -> None:
        """Compute current live capture state and push a deduplicated JSON frame to the native overlay."""
        if not self.settings.overlay_enabled:
            return
        try:
            arm_t = self.arm_target
            is_quick_armed = bool(arm_t is not None and arm_t.get("kind") == ARM_KIND_PROJECT_ROOT)
            armed_cid = int(arm_t["case_id"]) if (arm_t is not None and arm_t.get("kind") == ARM_KIND_CASE) else None
            armed_tc, sibling_tcs = self._get_overlay_case_and_siblings(armed_cid, force_refresh=refresh_case)
            o_snap = self.osltt.snapshot()
            b_snap = self.bridge.snapshot()
            st_snap = self.standalone_bridge_snapshot()
            ac_snap = self.auto_converge.snapshot()
            pending_qc = self.pending_quick_capture()
            now_mono = time.monotonic()
            b_path_key = str(self.settings.presentmon_bridge_path or "")
            with self._overlay_cache_lock:
                ba_ts, ba_key, ba_cached = self._overlay_bridge_avail_cache
            if ba_cached and ba_key == b_path_key and (now_mono - ba_ts) < 2.0:
                b_avail = ba_cached
            else:
                b_avail = check_bridge_availability(b_path_key, query_version=False)
                with self._overlay_cache_lock:
                    self._overlay_bridge_avail_cache = (now_mono, b_path_key, b_avail)
            hw_st = self.hwinfo.snapshot_status()
            pm_health = self.source_health("pm_bridge")
            osltt_health = self.source_health("osltt")
            hw_health_reg = self.source_health("hwinfo")
            s = self.settings

            with self._overlay_cache_lock:
                saved_cid = self._overlay_saved_case_id
                saved_matches = (
                    (armed_cid is not None and saved_cid == armed_cid)
                    or (is_quick_armed and saved_cid is not None)
                )
                saved_active = self._overlay_saved_active and saved_matches
                saved_grace_active = (
                    saved_active and (time.monotonic() - self._overlay_saved_at) < SAVED_GRACE_WINDOW_S
                )
                saved_pm = self._overlay_saved_pm_summary if saved_active else None
                saved_pm_counts = self._overlay_saved_pm_mode_counts if saved_active else None
                saved_osltt = self._overlay_saved_osltt_summary if saved_active else None

            osltt_capturing = o_snap.state == "RUNNING"
            pm_capturing = b_snap.state == "RECORDING"
            is_capturing = osltt_capturing or pm_capturing
            is_cooldown = (
                (st_snap.active and st_snap.phase == "COUNTDOWN")
                or (ac_snap.running and ac_snap.state == "COOLDOWN")
            )

            if is_capturing:
                session_state = "capturing"
            elif is_cooldown:
                session_state = "cooldown"
            elif saved_active and saved_grace_active and (saved_pm is not None or saved_osltt is not None):
                session_state = "saved"
            elif armed_tc is not None or is_quick_armed:
                session_state = "armed"
            else:
                session_state = "idle"

            fg_state = self.overlay_live_stream.current_state()
            rt = resolve_overlay_runtime_state(
                module_enabled=bool(s.overlay_enabled),
                visibility_mode=s.overlay_visibility_mode,
                capture_behavior=s.overlay_capture_behavior,
                is_3d_app_focused=fg_state.is_3d_app_focused,
                session_state=session_state,
                saved_grace_active=saved_grace_active,
            )

            visible = not bool(rt["cloaked"])
            draw_graph = bool(rt["draw_graph"])
            hud_mode = str(rt["hud_mode"])
            active_app = fg_state.active_exe if fg_state.is_3d_app_focused else ""

            # Pause high-frequency passive pushes whenever cloaked or graph drawing is disabled
            self.overlay_live_stream.set_push_paused((not visible) or (not draw_graph))

            # Under `During Capture == "freeze_graph"`, send ONE static CAPTURING frame and then
            # halt all redraws/commits until capture completes.
            if hud_mode == "capturing_frozen":
                with self._overlay_cache_lock:
                    already_frozen = self._overlay_frozen_sent
                if already_frozen:
                    return
            else:
                with self._overlay_cache_lock:
                    self._overlay_frozen_sent = False

            live_summary: dict[str, Any] = {}
            graph_payload: dict[str, Any] | None = None
            hw_gpu: dict[str, float] = {}
            if draw_graph and visible:
                live_summary, graph_payload = self.overlay_live_stream.snapshot_live_metrics_and_graph(frozen=False)
                hw_gpu = self._sample_live_hwinfo_gpu_telemetry()
            elif hud_mode == "capturing_frozen":
                live_summary, graph_payload = self.overlay_live_stream.snapshot_live_metrics_and_graph(frozen=True)

            title_override: str | None = None
            pills_override: list[dict[str, Any]] | None = None
            effective_armed_tc = armed_tc
            effective_siblings = sibling_tcs

            if session_state == "capturing":
                status = "CAPTURING"
                if is_quick_armed or pending_qc is not None:
                    qc_proj_name = (
                        str((pending_qc or {}).get("project_name") or (arm_t or {}).get("project_name") or "Project")
                    )
                    qc_exe = str((pending_qc or {}).get("exe_name") or active_app or b_snap.process_name or "")
                    qc_path = str((pending_qc or {}).get("exe_path") or fg_state.active_exe_path or "")
                    qc_disp = self._resolve_display_name_cached(qc_path, qc_exe) if qc_exe else ""
                    title_override, pills_override = build_quick_arm_overlay_header_and_pills(
                        project_name=qc_proj_name,
                        focused_exe=qc_exe,
                        focused_display_name=qc_disp or qc_exe,
                        is_3d_app_focused=bool(qc_exe),
                    )
                    effective_armed_tc = None
                    effective_siblings = []
            elif session_state == "cooldown":
                status = "COOLDOWN"
                if is_quick_armed or pending_qc is not None:
                    qc_proj_name = str((pending_qc or {}).get("project_name") or (arm_t or {}).get("project_name") or "Project")
                    qc_exe = str((pending_qc or {}).get("exe_name") or active_app or "")
                    qc_path = str((pending_qc or {}).get("exe_path") or fg_state.active_exe_path or "")
                    qc_disp = self._resolve_display_name_cached(qc_path, qc_exe) if qc_exe else ""
                    title_override, pills_override = build_quick_arm_overlay_header_and_pills(
                        project_name=qc_proj_name,
                        focused_exe=qc_exe,
                        focused_display_name=qc_disp or qc_exe,
                        is_3d_app_focused=bool(qc_exe),
                    )
                    effective_armed_tc = None
                    effective_siblings = []
            elif session_state == "saved":
                status = "SAVED"
                if is_quick_armed and saved_cid is not None:
                    saved_tc, saved_sibs = self._get_overlay_case_and_siblings(saved_cid, force_refresh=refresh_case)
                    effective_armed_tc = saved_tc
                    effective_siblings = saved_sibs
            elif session_state == "armed":
                if is_quick_armed:
                    status = "QUICK ARM"
                    qc_proj_name = str((arm_t or {}).get("project_name") or "Project")
                    qc_exe = active_app
                    qc_disp = (
                        self._resolve_display_name_cached(fg_state.active_exe_path, qc_exe)
                        if (fg_state.is_3d_app_focused and qc_exe)
                        else ""
                    )
                    title_override, pills_override = build_quick_arm_overlay_header_and_pills(
                        project_name=qc_proj_name,
                        focused_exe=qc_exe,
                        focused_display_name=qc_disp or qc_exe,
                        is_3d_app_focused=fg_state.is_3d_app_focused,
                    )
                    effective_armed_tc = None
                    effective_siblings = []
                else:
                    status = "ARMED"
            elif hud_mode == "live":
                status = "LIVE"
                title_override = active_app or str(live_summary.get("exe") or "3D Application")
            else:
                status = "IDLE"

            progress: dict[str, Any] = {"mode": "none"}
            stats: list[dict[str, str]] = []
            warning_banner: dict[str, str] | None = None

            if osltt_capturing or (o_snap.state == "ARMED" and o_snap.connected):
                n_valid = len(o_snap.shots)
                total_shots = max(1, int(o_snap.target_shots or 1))
                frac = min(1.0, float(n_valid) / float(total_shots))
                vals = [sh.total_system_input_lag_ms for sh in o_snap.shots]
                if osltt_capturing:
                    last_part = f"Last E2E: {vals[-1]:.1f} ms" if vals else "Waiting for trigger"
                    sub_lbl = f"{last_part} ({int(o_snap.failed_shots)} rejected)"
                    lbl = f"{n_valid} / {total_shots} shots"
                else:
                    lbl = f"0 / {total_shots} shots"
                    sub_lbl = "Press OSLTT button to start"
                progress = {
                    "mode": "osltt",
                    "current": n_valid,
                    "total": total_shots,
                    "fraction": round(frac, 4),
                    "label": lbl,
                    "sublabel": sub_lbl,
                }
                if vals:
                    live_osltt = {
                        "e2e_avg_ms": sum(vals) / float(len(vals)),
                        "e2e_min_ms": min(vals),
                        "e2e_max_ms": max(vals),
                        "valid_shots": len(vals),
                        "total_shots": len(vals) + int(o_snap.failed_shots),
                    }
                    stats = build_overlay_stats_from_run(None, osltt_summary=live_osltt)
            elif pm_capturing:
                frames = int(b_snap.frames or 0)
                if st_snap.active and st_snap.phase == "RECORDING":
                    elapsed = max(0.0, float(st_snap.elapsed_s))
                    dur = max(0.0, float(st_snap.duration_s))
                else:
                    rec_mono = self.bridge.recording_started_mono
                    elapsed = max(0.0, time.monotonic() - rec_mono) if rec_mono is not None else 0.0
                    dur = 0.0
                if hud_mode == "capturing_frozen":
                    lbl = f"Capturing ({int(round(dur))}s) · Graph paused" if dur > 0.0 else "Capturing · Graph paused"
                    progress = {
                        "mode": "presentmon",
                        "current": 0,
                        "total": int(round(dur)),
                        "fraction": 0.0,
                        "label": lbl,
                        "sublabel": "Zero redraws active",
                    }
                else:
                    if dur > 0.0:
                        frac = min(1.0, elapsed / dur)
                        lbl = f"Capturing {int(round(elapsed))}/{int(round(dur))}s {frames:,} frames"
                    else:
                        frac = 1.0 if frames > 0 else 0.0
                        lbl = f"Capturing {int(round(elapsed))}s {frames:,} frames"
                    sub_bits: list[str] = []
                    if b_snap.lock_fps and float(b_snap.lock_fps) > 0:
                        sub_bits.append(f"{float(b_snap.lock_fps):.0f} FPS")
                    if b_snap.gpu_power_w is not None:
                        sub_bits.append(f"{float(b_snap.gpu_power_w):.0f} W")
                    progress = {
                        "mode": "presentmon",
                        "current": int(round(elapsed)),
                        "total": int(round(dur)),
                        "fraction": round(frac, 4),
                        "label": lbl,
                        "sublabel": " ".join(sub_bits),
                    }
                if draw_graph and live_summary.get("sample_count", 0) > 0:
                    stats = build_overlay_live_stats(live_summary, hwinfo_gpu=hw_gpu)
            elif is_cooldown:
                if st_snap.active and st_snap.phase == "COUNTDOWN":
                    rem = max(0.0, float(st_snap.countdown_remaining_s))
                    tot = max(0.1, float(st_snap.delay_s or rem or 1.0))
                    progress = {
                        "mode": "presentmon",
                        "current": int(round(tot - rem)),
                        "total": int(round(tot)),
                        "fraction": round(min(1.0, max(0.0, (tot - rem) / tot)), 4),
                        "label": f"Lead-in countdown {rem:.1f}s",
                        "sublabel": "Press hotkey to cancel",
                    }
                else:
                    progress = {
                        "mode": "presentmon",
                        "current": 0,
                        "total": 0,
                        "fraction": 0.5,
                        "label": "Auto-Converge Cooldown",
                        "sublabel": str(ac_snap.message or "Phase reset"),
                    }
            elif status == "SAVED":
                stats, warning_banner = build_overlay_stats_and_warning_from_run(
                    saved_pm,
                    osltt_summary=saved_osltt,
                    present_mode_counts=saved_pm_counts,
                )
            elif status in ("ARMED", "QUICK ARM"):
                if status == "ARMED":
                    with self._overlay_cache_lock:
                        tuning_cue_now = self._overlay_tuning_cue
                        setup_cue_now = self._overlay_setup_cue
                    if tuning_cue_now is not None:
                        warning_banner = dict(tuning_cue_now)
                    elif setup_cue_now is not None:
                        warning_banner = dict(setup_cue_now)
                if draw_graph and live_summary.get("sample_count", 0) > 0:
                    stats = build_overlay_live_stats(live_summary, hwinfo_gpu=hw_gpu)
            elif status == "LIVE":
                stats = build_overlay_live_stats(live_summary, hwinfo_gpu=hw_gpu)

            # Live PSO indicators are rendered inline (status-row blue PSO WARMUP pill + graph ▲ · PSO badge)
            # via `pso_live` & `graph` payload fields without expanding HUD height with a full-width warning row.

            if is_capturing:
                with self._overlay_cache_lock:
                    self._overlay_setup_cue = None

            sources = build_overlay_sources(
                capture_source=s.capture_source,
                bridge_available=bool(b_avail.get("available")),
                bridge_state=b_snap.state,
                osltt_connected=bool(o_snap.connected),
                osltt_state=o_snap.state,
                hwinfo_enabled=bool(s.hwinfo_enabled),
                hwinfo_recording=bool(hw_st.get("recording")),
                hwinfo_offline=hw_health_reg.state in ("offline", "error"),
                hwinfo_sensor_count=len(s.hwinfo_selected_sensor_ids or ()),
                bridge_health_state=pm_health.state,
                osltt_health_state=osltt_health.state,
                hwinfo_health_state=hw_health_reg.state,
            )
            if hw_gpu and not any(st.get("label") == "GPU" for st in stats):
                gpu_bits: list[str] = []
                if hw_gpu.get("power_w") is not None:
                    gpu_bits.append(f"{float(hw_gpu['power_w']):.0f}W")
                if hw_gpu.get("temp_c") is not None:
                    gpu_bits.append(f"{float(hw_gpu['temp_c']):.0f}°C")
                if gpu_bits:
                    sources.append({"label": "GPU", "state": " · ".join(gpu_bits), "color": "#FB923C"})

            payload = build_overlay_state_payload(
                status=status,
                visible=visible,
                armed_tc=effective_armed_tc if status != "LIVE" else None,
                sibling_cases=effective_siblings if status != "LIVE" else None,
                title_override=title_override,
                pills_override=pills_override,
                run_count=effective_armed_tc.get("run_count") if (effective_armed_tc and status != "LIVE") else None,
                target_runs=effective_armed_tc.get("target_runs_per_case") if (effective_armed_tc and status != "LIVE") else None,
                sources=sources,
                progress=progress,
                stats=stats,
                warning=warning_banner,
                graph=graph_payload,
                pso_live=live_summary if status in ("LIVE", "ARMED", "QUICK ARM", "CAPTURING") else None,
            )
            self.overlay.send_state(
                payload,
                is_capturing=is_capturing,
                visible_override=visible,
                hud_mode=hud_mode,
                active_app=active_app,
                draw_graph=draw_graph,
                passive_stream_active=bool(rt["passive_stream_active"]) and self.overlay_live_stream.is_running(),
                throttle_key=throttle_key,
                min_interval_s=min_interval_s,
            )
            if hud_mode == "capturing_frozen":
                with self._overlay_cache_lock:
                    self._overlay_frozen_sent = True

            # Edge-triggered UI status bar refresh when HUD mode or focused 3D app changes
            status_sig = (hud_mode, active_app)
            emit_status_ev = False
            with self._overlay_cache_lock:
                if status_sig != self._overlay_last_status_sig:
                    self._overlay_last_status_sig = status_sig
                    emit_status_ev = True
            if emit_status_ev:
                self.events.put({"source": "OVERLAY", "kind": "state_changed", "hud_mode": hud_mode, "active_app": active_app})
        except Exception:
            # Strictly fail-soft: overlay errors must never impact capture
            pass

    def _sync_bridge_hotkey_listener(self) -> HotkeyListenerStatus:
        """Keep global hotkey listener active ONLY when PresentMon Bridge + bridge_hotkey_enabled."""
        should_listen = (
            self.settings.capture_source == "PRESENTMON_BRIDGE"
            and bool(self.settings.bridge_hotkey_enabled)
        )
        if not should_listen:
            return self.hotkey_listener.stop()

        combo = self.settings.effective_bridge_hotkey_combo()
        try:
            parse_hotkey_spec(combo)
        except ValueError as exc:
            self._log("WARNING", f"Bridge hotkey '{combo}' invalid: {exc}")
            return self.hotkey_listener.stop()

        cur = self.hotkey_listener.status()
        if cur.active and cur.combo == combo:
            return cur
        try:
            st = self.hotkey_listener.rebind(combo)
            if st.backend_mode == "raw_input_fallback":
                self._log("INFO", f"Bridge hotkey '{combo}' listening via Raw Input fallback (combo claimed by another app)")
            elif st.backend_mode == "error":
                self._log("WARNING", f"Bridge hotkey '{combo}' could not bind: {st.last_error}")
            return st
        except Exception as exc:
            self._log("WARNING", f"Bridge hotkey listener start failed: {exc}")
            return self.hotkey_listener.status()

    def standalone_bridge_snapshot(self) -> StandaloneBridgeSnapshot:
        now = time.monotonic()
        with self._standalone_lock:
            phase = self._standalone_phase
            if phase == "IDLE":
                return StandaloneBridgeSnapshot()
            dur = float(self._standalone_duration_s)
            cd_rem = max(0.0, self._standalone_countdown_end - now) if phase == "COUNTDOWN" else 0.0
            elapsed = (
                max(0.0, now - self._standalone_rec_started)
                if (phase == "RECORDING" and self._standalone_rec_started is not None)
                else 0.0
            )
            rem = max(0.0, dur - elapsed) if (phase == "RECORDING" and dur > 0.0) else None
            return StandaloneBridgeSnapshot(
                active=True,
                phase=phase,
                case_id=self._standalone_case_id,
                triggered_by=self._standalone_triggered_by,
                duration_s=dur,
                delay_s=float(self._standalone_delay_s),
                countdown_remaining_s=cd_rem,
                elapsed_s=elapsed,
                remaining_s=rem,
            )

    def cancel_standalone_countdown(self) -> None:
        """Cancel any active standalone Bridge lead-in countdown or auto-stop timer cleanly."""
        self._cancel_standalone_timer_and_reset()

    def _cancel_standalone_timer_and_reset(self) -> None:
        with self._standalone_lock:
            self._standalone_cancel_ev.set()
            tmr = self._standalone_timer
            self._standalone_timer = None
            self._standalone_phase = "IDLE"
            self._standalone_case_id = None
            self._standalone_triggered_by = ""
            self._standalone_rec_started = None
            self._standalone_countdown_end = 0.0
            self._standalone_session_seq += 1
        if tmr is not None:
            try:
                tmr.cancel()
            except Exception:
                pass

    def _arm_standalone_auto_stop_locked(self, session_seq: int, duration_s: float) -> None:
        if duration_s <= 0.0:
            return
        old_tmr = self._standalone_timer
        if old_tmr is not None:
            try:
                old_tmr.cancel()
            except Exception:
                pass
        tmr = threading.Timer(
            duration_s,
            self._on_standalone_auto_stop_fired,
            args=(session_seq,),
        )
        tmr.daemon = True
        tmr.name = f"pm-bridge-autostop-{session_seq}"
        self._standalone_timer = tmr
        tmr.start()

    def _on_standalone_auto_stop_fired(self, session_seq: int) -> None:
        with self._standalone_lock:
            if session_seq != self._standalone_session_seq or self._standalone_phase == "IDLE":
                return
            self._standalone_timer = None
            dur = self._standalone_duration_s
            cid = self._standalone_case_id
        self._log("INFO", f"Bridge auto-stop timer ({dur:g}s) elapsed for Case #{cid} — flushing & ingesting...")
        try:
            self.stop_bridge(ingest=True)
        except Exception as exc:
            self._emit_ui("error", f"Bridge auto-stop failed: {exc}", level="negative")

    def _probe_capture_start_context(self, case_id: int, *, pid: int | None = None) -> dict[str, Any]:
        """One-shot fail-soft probe of target window's monitor (EDID) and loaded graphics API modules at capture start."""
        hwnd: int | None = None
        if sys.platform == "win32":
            try:
                user32 = ctypes.WinDLL("user32", use_last_error=False)
                raw_hwnd = int(user32.GetForegroundWindow() or 0)
                hwnd = raw_hwnd if raw_hwnd != 0 else None
            except Exception:
                hwnd = None

        wdi: dict[str, Any] = {}
        try:
            wdi = query_window_display_info(hwnd)
        except Exception:
            wdi = {}

        eff_pid = int(pid) if (pid is not None and int(pid) > 0) else None
        if eff_pid is None:
            try:
                fg_st = self.overlay_live_stream.current_state()
                if fg_st.is_3d_app_focused and fg_st.active_pid:
                    eff_pid = int(fg_st.active_pid)
            except Exception:
                pass

        loaded_mods: list[dict[str, Any]] = []
        api_info: dict[str, Any] = {}
        if eff_pid is not None and eff_pid > 0:
            try:
                loaded_mods = _snapshot_process_modules_win32(eff_pid)
                api_info = classify_graphics_api(loaded_mods)
            except Exception:
                loaded_mods = []
                api_info = {}

        probe = {
            "hwnd": hwnd,
            "pid": eff_pid,
            "window_display_info": wdi,
            "loaded_modules": loaded_mods,
            "graphics_api_info": api_info,
        }
        with self._lock:
            self._capture_start_probes[int(case_id)] = probe
        return probe

    def _resolve_graphics_api_from_probe(
        self,
        probe: dict[str, Any] | None,
        *,
        fallback_pid: int | None = None,
        pm_runtime: str | None = None,
    ) -> str | None:
        try:
            mods = (probe or {}).get("loaded_modules") or []
            if not mods and fallback_pid is not None and int(fallback_pid) > 0:
                res = detect_process_graphics_api(int(fallback_pid), pm_runtime=pm_runtime)
                return str(res.get("graphics_api") or "").strip() or None
            if mods or pm_runtime:
                res = classify_graphics_api(mods, pm_runtime=pm_runtime)
                return str(res.get("graphics_api") or "").strip() or None
            g_api = ((probe or {}).get("graphics_api_info") or {}).get("graphics_api")
            return str(g_api).strip() or None if g_api else None
        except Exception:
            return None

    def _extract_pm_runtime_from_csv_head(self, raw_csv: bytes) -> str | None:
        try:
            lines = raw_csv[:4096].decode("utf-8", errors="ignore").splitlines()
            if len(lines) < 2:
                return None
            headers = [h.strip().lower() for h in lines[0].split(",")]
            if "presentruntime" not in headers:
                return None
            idx = headers.index("presentruntime")
            for ln in lines[1:12]:
                parts = ln.split(",")
                if idx < len(parts):
                    val = parts[idx].strip()
                    if val and val.lower() not in ("na", "n/a", "other", "unknown"):
                        return val
        except Exception:
            pass
        return None

    def _handle_bridge_recording_started(self, case_id: int) -> None:
        """Called by PresentMonBridgeController the instant frames begin recording."""
        rec_mono = self.bridge.recording_started_mono
        if rec_mono is not None and self.sc_telemetry.is_recording():
            try:
                self.sc_telemetry.rebase_t0(rec_mono)
            except Exception:
                pass
        rec_epoch = self.bridge.recording_started_epoch_s
        if rec_epoch is not None and self.hwinfo.is_recording():
            try:
                self.hwinfo.rebase_t0(rec_epoch)
            except Exception:
                pass
        # Probe loaded modules / monitor once lock-on PID is known if not already captured
        try:
            b_snap = self.bridge.snapshot()
            b_pid = int(b_snap.pid) if (b_snap.pid is not None and int(b_snap.pid) > 0) else None
            with self._lock:
                existing_probe = self._capture_start_probes.get(int(case_id))
            if existing_probe is None or (not existing_probe.get("loaded_modules") and b_pid is not None):
                self._probe_capture_start_context(int(case_id), pid=b_pid)
        except Exception:
            pass
        with self._standalone_lock:
            if self._standalone_phase not in ("WAITING", "RECORDING") or self._standalone_case_id != int(case_id):
                return
            if self._standalone_rec_started is not None:
                return
            self._standalone_phase = "RECORDING"
            self._standalone_rec_started = time.monotonic()
            dur = float(self._standalone_duration_s)
            seq = self._standalone_session_seq
            if dur > 0.0:
                self._arm_standalone_auto_stop_locked(seq, dur)
        self.events.put({"source": "PM_BRIDGE", "kind": "standalone_tick", "case_id": int(case_id)})

    def start_standalone_bridge(
        self,
        case_id: int | None = None,
        *,
        process_name: str | None = None,
        require_fullscreen: bool | None = None,
        duration_s: float | None = None,
        delay_s: float | None = None,
        triggered_by: str = "button",
    ) -> BridgeSnapshot:
        """Start a standalone (non-OSLTT) PresentMon Bridge capture with optional lead-in delay & auto-stop timer."""
        target_case = int(case_id) if case_id is not None else self.armed_case_id
        if target_case is None:
            raise ValueError("Arm a Test Case in Workbench first.")

        eff_proc, eff_fs = self._resolve_bridge_target(
            target_case,
            bridge_process=process_name,
            bridge_require_fullscreen=require_fullscreen,
        )
        if not eff_proc:
            raise ValueError("Enter or pick a Target Process (.exe) first.")

        avail = self.bridge_availability()
        if not avail["available"]:
            raise RuntimeError(avail["reason"])

        eff_dur = (
            max(0.0, float(self.settings.bridge_capture_duration_s))
            if duration_s is None
            else max(0.0, float(duration_s))
        )
        eff_delay = (
            max(0.0, float(self.settings.bridge_hotkey_delay_s))
            if delay_s is None
            else max(0.0, float(delay_s))
        )

        # Optional lead-in countdown (cancellable by pressing hotkey again or Stop)
        old_tmr: threading.Timer | None = None
        with self._standalone_lock:
            self._standalone_cancel_ev.set()
            old_tmr = self._standalone_timer
            self._standalone_timer = None
            self._standalone_session_seq += 1
            my_seq = self._standalone_session_seq
            self._standalone_cancel_ev = threading.Event()
            cancel_ev = self._standalone_cancel_ev
            self._standalone_case_id = target_case
            self._standalone_triggered_by = triggered_by
            self._standalone_duration_s = eff_dur
            self._standalone_delay_s = eff_delay
            self._standalone_rec_started = None
            if eff_delay > 0.0:
                self._standalone_phase = "COUNTDOWN"
                self._standalone_countdown_end = time.monotonic() + eff_delay
            else:
                self._standalone_phase = "WAITING"
                self._standalone_countdown_end = 0.0
        if old_tmr is not None:
            try:
                old_tmr.cancel()
            except Exception:
                pass

        if eff_delay > 0.0:
            self._emit_ui(
                "bridge_countdown",
                f"Bridge capture starting in {eff_delay:g}s ({eff_proc}, Case #{target_case})...",
                level="info",
            )
            while True:
                if cancel_ev.is_set():
                    with self._standalone_lock:
                        if self._standalone_session_seq == my_seq:
                            self._standalone_phase = "IDLE"
                    return self.bridge.snapshot()
                rem = self._standalone_countdown_end - time.monotonic()
                if rem <= 0.0:
                    break
                cancel_ev.wait(min(0.1, rem))
                self.events.put({"source": "PM_BRIDGE", "kind": "standalone_tick", "case_id": target_case})

            with self._standalone_lock:
                if cancel_ev.is_set() or self._standalone_session_seq != my_seq:
                    return self.bridge.snapshot()
                self._standalone_phase = "WAITING"
                self._standalone_countdown_end = 0.0

        # Snapshot live game/scaler processes & target monitor / graphics API right as capture begins
        proc_snap_start = self._resolve_process_snapshot_for_case(target_case, presentmon_pid=None, merge_cached=False)
        start_pid = proc_snap_start.game.pid if (proc_snap_start and proc_snap_start.game is not None) else None
        self._probe_capture_start_context(target_case, pid=start_pid)

        try:
            snap = self.start_bridge(
                target_case,
                eff_proc,
                require_fullscreen=eff_fs,
                wait_for_start=False,
            )
        except Exception:
            self._cancel_standalone_timer_and_reset()
            raise

        # If a fast/mock bridge already entered RECORDING before start_bridge returned, ensure timer is armed
        if snap.state == "RECORDING":
            self._handle_bridge_recording_started(target_case)
        return snap

    def start_quick_capture_bridge(
        self,
        *,
        project_id: int,
        project_name: str,
        exe_name: str,
        exe_path: str = "",
        pid: int | None = None,
        duration_s: float | None = None,
        delay_s: float | None = None,
        triggered_by: str = "hotkey",
    ) -> BridgeSnapshot:
        """Start a pending Quick-Capture PresentMon Bridge session (writes NOTHING to SQLite until completion)."""
        avail = self.bridge_availability()
        if not avail["available"]:
            raise RuntimeError(avail["reason"])

        eff_proc = Path(str(exe_name or "").strip()).name
        if not eff_proc:
            raise ValueError("Focused 3D application executable is required for quick capture.")
        eff_fs = is_lossless_scaling_process(eff_proc)
        eff_dur = (
            max(0.0, float(self.settings.bridge_capture_duration_s))
            if duration_s is None
            else max(0.0, float(duration_s))
        )
        eff_delay = (
            max(0.0, float(self.settings.bridge_hotkey_delay_s))
            if delay_s is None
            else max(0.0, float(delay_s))
        )

        sentinel_case_id = 0
        pending = {
            "project_id": int(project_id),
            "project_name": str(project_name or "").strip() or f"Project #{int(project_id)}",
            "exe_name": eff_proc,
            "exe_path": str(exe_path or ""),
            "pid": int(pid) if (pid is not None and int(pid) > 0) else None,
        }
        with self._lock:
            self._pending_quick_capture = dict(pending)

        old_tmr: threading.Timer | None = None
        with self._standalone_lock:
            self._standalone_cancel_ev.set()
            old_tmr = self._standalone_timer
            self._standalone_timer = None
            self._standalone_session_seq += 1
            my_seq = self._standalone_session_seq
            self._standalone_cancel_ev = threading.Event()
            cancel_ev = self._standalone_cancel_ev
            self._standalone_case_id = sentinel_case_id
            self._standalone_triggered_by = triggered_by
            self._standalone_duration_s = eff_dur
            self._standalone_delay_s = eff_delay
            self._standalone_rec_started = None
            if eff_delay > 0.0:
                self._standalone_phase = "COUNTDOWN"
                self._standalone_countdown_end = time.monotonic() + eff_delay
            else:
                self._standalone_phase = "WAITING"
                self._standalone_countdown_end = 0.0
        if old_tmr is not None:
            try:
                old_tmr.cancel()
            except Exception:
                pass

        if eff_delay > 0.0:
            self._emit_ui(
                "bridge_countdown",
                f"Quick-capture starting in {eff_delay:g}s ({eff_proc})...",
                level="info",
            )
            while True:
                if cancel_ev.is_set():
                    self._clear_pending_quick_capture()
                    with self._standalone_lock:
                        if self._standalone_session_seq == my_seq:
                            self._standalone_phase = "IDLE"
                    return self.bridge.snapshot()
                rem = self._standalone_countdown_end - time.monotonic()
                if rem <= 0.0:
                    break
                cancel_ev.wait(min(0.1, rem))
                self.events.put({"source": "PM_BRIDGE", "kind": "standalone_tick", "case_id": sentinel_case_id})

            with self._standalone_lock:
                if cancel_ev.is_set() or self._standalone_session_seq != my_seq:
                    self._clear_pending_quick_capture()
                    return self.bridge.snapshot()
                self._standalone_phase = "WAITING"
                self._standalone_countdown_end = 0.0

        self._probe_capture_start_context(sentinel_case_id, pid=pending.get("pid"))
        try:
            snap = self.start_bridge(
                sentinel_case_id,
                eff_proc,
                require_fullscreen=eff_fs,
                wait_for_start=False,
            )
        except Exception:
            self._clear_pending_quick_capture()
            self._cancel_standalone_timer_and_reset()
            raise

        if snap.state == "RECORDING":
            self._handle_bridge_recording_started(sentinel_case_id)
        return snap

    def handle_bridge_hotkey_press(self) -> str:
        """Global hotkey state machine for standalone PresentMon Bridge & Stage 1 Quick-Capture.

        Returns an action code for diagnostics & testing:
        ``'ignored_osltt_active' | 'cancelled_countdown' | 'stopped_early' | 'no_armed_case' |
          'no_focused_3d_app' | 'blocked_duplicate_pid' | 'no_target_process' |
          'bridge_unavailable' | 'started' | 'started_quick_capture' | 'error'``
        """
        # 1. Never collide with an active OSLTT burst or Auto-Converge loop
        o_snap = self.osltt.snapshot()
        if o_snap.state in ("ARMED", "RUNNING") or self.auto_converge.is_running():
            self._log("INFO", "Bridge hotkey ignored — OSLTT capture is currently active")
            return "ignored_osltt_active"

        # 2. Cancel lead-in countdown if currently counting down
        st_snap = self.standalone_bridge_snapshot()
        if st_snap.phase == "COUNTDOWN":
            self._clear_pending_quick_capture()
            self._cancel_standalone_timer_and_reset()
            self._play_cue_safe("stopped")
            self._emit_ui("bridge_aborted", "Bridge capture countdown cancelled by hotkey", level="info")
            return "cancelled_countdown"

        # 3. If Bridge is already recording/waiting, second press stops early & ingests cleanly
        if self.bridge.is_active():
            self._cancel_standalone_timer_and_reset()
            self._log("INFO", "Bridge hotkey pressed — stopping capture & ingesting...")
            self.stop_bridge(ingest=True)
            return "stopped_early"

        # 4. Project-Root Armed -> Stage 1 Quick-Capture (gated on active 3D application)
        arm_t = self.arm_target
        if arm_t is not None and arm_t.get("kind") == ARM_KIND_PROJECT_ROOT:
            focused = self.resolve_focused_3d_target()
            if focused is None:
                self._play_cue_safe("warn")
                self._emit_ui(
                    "quick_capture_no_3d_app",
                    "Focus a 3D application to quick-capture",
                    level="warning",
                )
                return "no_focused_3d_app"

            avail = self.bridge_availability()
            if not avail["available"]:
                self._play_cue_safe("warn")
                self._emit_ui("bridge_error", f"PresentMon Bridge unavailable: {avail['reason']}", level="warning")
                return "bridge_unavailable"

            try:
                self.start_quick_capture_bridge(
                    project_id=int(arm_t["project_id"]),
                    project_name=str(arm_t.get("project_name") or ""),
                    exe_name=str(focused["exe_name"]),
                    exe_path=str(focused.get("exe_path") or ""),
                    pid=focused.get("pid"),
                    triggered_by="hotkey",
                )
                return "started_quick_capture"
            except Exception as exc:
                self._clear_pending_quick_capture()
                self._play_cue_safe("warn")
                self._emit_ui("bridge_error", f"Failed starting quick-capture via hotkey: {exc}", level="negative")
                return "error"

        # 5. Idle + No Armed Test Case -> warning chime + log + toast
        case_id = self.armed_case_id
        if case_id is None:
            self._play_cue_safe("warn")
            self._emit_ui(
                "hotkey_no_case",
                "Hotkey pressed — arm a Test Case or Project Root in Workbench first",
                level="warning",
            )
            return "no_armed_case"

        # 6. Non-blocking live session conflict check (duplicate PID warning / optional block)
        tc_brief = None
        try:
            tc_brief = services.get_test_case_brief(case_id)
            if tc_brief and tc_brief.get("project_id") is not None:
                conflict = services.check_live_session_conflict(int(tc_brief["project_id"]), case_id)
                if conflict is not None:
                    self._play_cue_safe("warn")
                    proc = conflict.process
                    if self.settings.bridge_block_duplicate_pid:
                        self._emit_ui(
                            "hotkey_dup_blocked",
                            f"Hotkey capture blocked — duplicate game session ({proc.exe} PID {proc.pid}). Restart game first.",
                            level="warning",
                        )
                        return "blocked_duplicate_pid"
                    self._emit_ui(
                        "hotkey_dup_warn",
                        f"Duplicate game session ({proc.exe} PID {proc.pid}) — proceeding (run will be flagged)",
                        level="warning",
                    )
        except Exception as exc:
            self._log("WARNING", f"Live session check skipped: {exc}")

        # 7. Resolve target process & bridge availability
        eff_proc, eff_fs = self._resolve_bridge_target(case_id, tc_brief=tc_brief)
        if not eff_proc:
            self._play_cue_safe("warn")
            self._emit_ui(
                "hotkey_no_process",
                f"Hotkey pressed for Case #{case_id} — set a Target Process (.exe) in Live Capture first",
                level="warning",
            )
            return "no_target_process"

        avail = self.bridge_availability()
        if not avail["available"]:
            self._play_cue_safe("warn")
            self._emit_ui("bridge_error", f"PresentMon Bridge unavailable: {avail['reason']}", level="warning")
            return "bridge_unavailable"

        # 8. Start standalone Bridge capture (optional delay + optional duration auto-stop)
        try:
            self.start_standalone_bridge(
                case_id,
                process_name=eff_proc,
                require_fullscreen=eff_fs,
                triggered_by="hotkey",
            )
            return "started"
        except Exception as exc:
            self._play_cue_safe("warn")
            self._emit_ui("bridge_error", f"Failed starting Bridge via hotkey: {exc}", level="negative")
            return "error"

    # --- Companion Capture Hotkey (PresentMon 2.6 / CapFrameX) ---

    def _fire_hotkey(self, combo: str, context: str) -> None:
        self.hotkey_listener.pause("send_input")
        try:
            self._hotkey_sender(combo)
            self._emit_ui("hotkey_sent", f"Sent hotkey '{combo}' ({context})", level="info")
        except Exception as exc:
            self._emit_ui("error", f"Failed sending hotkey '{combo}': {exc}", level="negative")
        finally:
            self.hotkey_listener.resume("send_input")

    def trigger_test_hotkey(self, combo: str | None = None, delay_s: float = 0.0) -> None:
        """Validate and send a test hotkey (optionally after a short delay) on a background thread."""
        target = (combo if combo is not None else self.settings.hotkey_combo).strip()
        parse_hotkey(target)

        def _worker() -> None:
            self.hotkey_listener.pause("test_hotkey")
            try:
                if delay_s > 0:
                    time.sleep(delay_s)
                self._fire_hotkey(target, "manual test")
            finally:
                self.hotkey_listener.resume("test_hotkey")

        threading.Thread(target=_worker, name="hotkey-test", daemon=True).start()

    def _handle_osltt_burst_started(self, case_id: int, trigger_reason: str) -> None:
        b_snap = self.bridge.snapshot()
        b_pid = b_snap.pid if (self.bridge.is_active() and b_snap.case_id == int(case_id)) else None
        proc_snap = self._resolve_process_snapshot_for_case(case_id, presentmon_pid=b_pid, merge_cached=False)
        live_game_exe = proc_snap.game.exe if proc_snap.game is not None else None
        live_game_pid = proc_snap.game.pid if proc_snap.game is not None else b_pid
        self._probe_capture_start_context(int(case_id), pid=live_game_pid)
        self._start_sc_telemetry_if_applicable(case_id, process_name=live_game_exe)
        self._start_hwinfo_if_applicable()
        if self.settings.capture_source in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION"):
            if self.bridge.is_active():
                if self.bridge.begin_recording():
                    self._emit_ui(
                        "bridge_started",
                        f"PresentMon Bridge recording triggered on Shot #1 (Case #{case_id}, {trigger_reason})",
                        level="info",
                    )
                return
            # Fallback: if bridge wasn't pre-armed in standby, start it now in immediate-record mode.
            proc_name, req_fs = self._resolve_bridge_target(case_id)
            if proc_name:
                try:
                    self.start_bridge(
                        case_id,
                        proc_name,
                        require_fullscreen=req_fs,
                        wait_for_start=False,
                    )
                except Exception as exc:
                    self._emit_ui("error", f"Failed starting PresentMon Bridge on Shot #1: {exc}", level="negative")
            return
        if not self.settings.hotkey_enabled:
            return
        if combo := (self.settings.hotkey_combo or "").strip():
            self._fire_hotkey(combo, f"OSLTT Case #{case_id} burst start via {trigger_reason}")

    def _handle_osltt_burst_finished(self, case_id: int, reason: str) -> None:
        if reason in ("aborted", "run_empty"):
            self._stop_sc_telemetry_safe(discard=True)
            self._stop_hwinfo_safe(discard=True)
            if self.bridge.is_active():
                threading.Thread(
                    target=lambda: self.bridge.stop(ingest=False),
                    name="pm-bridge-abort",
                    daemon=True,
                ).start()
            return
        if self.settings.capture_source in ("PRESENTMON_BRIDGE", "OSLTT_COMPANION"):
            # Normal OSLTT completion stops & pairs the bridge deterministically in _handle_osltt_direct_run.
            return
        if not self.settings.hotkey_enabled or self.settings.hotkey_mode != "TOGGLE":
            return
        if combo := (self.settings.hotkey_combo or "").strip():
            self._fire_hotkey(combo, f"OSLTT Case #{case_id} toggle stop ({reason})")

    # --- Managed PresentMon Bridge Backend ---

    def bridge_availability(self, *, query_version: bool = True) -> dict[str, Any]:
        return check_bridge_availability(self.settings.presentmon_bridge_path, query_version=query_version)

    def configure_bridge_target(self, process_name: str, *, require_fullscreen: bool | None = None) -> None:
        with self._lock:
            self._bridge_target_process = (process_name or "").strip()
            self._bridge_require_fullscreen = require_fullscreen

    def bridge_target_config(self) -> tuple[str, bool | None]:
        with self._lock:
            return self._bridge_target_process, self._bridge_require_fullscreen

    def start_bridge(
        self,
        case_id: int | None,
        process_name: str,
        *,
        require_fullscreen: bool | None = None,
        auto_stop_idle_ms: int | None = None,
        wait_for_start: bool = False,
    ) -> BridgeSnapshot:
        target_case = int(case_id) if case_id is not None else self.armed_case_id
        if target_case is None:
            raise ValueError("Arm a Test Case before starting PresentMon Bridge.")
        avail = self.bridge_availability()
        if not avail["available"]:
            raise RuntimeError(avail["reason"])
        is_ls = is_lossless_scaling_process(process_name)
        eff_fs = is_ls if require_fullscreen is None else bool(require_fullscreen)
        eff_idle = (
            (max(0, int(self.settings.bridge_auto_stop_idle_ms)) if is_ls else 0)
            if auto_stop_idle_ms is None
            else max(0, int(auto_stop_idle_ms))
        )
        snap = self.bridge.start(
            target_case,
            exe_path=avail["exe_path"],
            process_name=process_name,
            require_fullscreen=eff_fs,
            auto_stop_idle_ms=eff_idle,
            poll_ms=int(self.settings.bridge_poll_ms or 250),
            audio_enabled=bool(self.settings.bridge_audio_cues),
            wait_for_start=bool(wait_for_start),
        )
        flags: list[str] = []
        if eff_fs:
            flags.append("fullscreen-gated")
        if wait_for_start:
            flags.append("waiting for OSLTT start")
        flag_suffix = f", {', '.join(flags)}" if flags else ""
        self._log(
            "INFO",
            f"PresentMon Bridge armed for '{process_name}' (Case #{target_case}{flag_suffix})",
        )
        if not wait_for_start:
            self._start_sc_telemetry_if_applicable(
                target_case if target_case > 0 else None,
                process_name=process_name,
            )
            self._start_hwinfo_if_applicable()
        return snap

    def stop_bridge(self, *, ingest: bool = True) -> BridgeSnapshot:
        self._cancel_standalone_timer_and_reset()
        if not ingest:
            self._clear_pending_quick_capture()
        return self.bridge.stop(ingest=ingest)

    def _handle_bridge_session_complete(self, result: dict[str, Any]) -> None:
        self._cancel_standalone_timer_and_reset()
        case_id = int(result["case_id"])
        with self._lock:
            start_probe = self._capture_start_probes.pop(case_id, None)
        pending_qc = self._clear_pending_quick_capture() if case_id <= 0 else None
        is_quick_capture = pending_qc is not None
        proc_name = str((pending_qc or {}).get("exe_name") or result.get("process_name") or "target")
        frames = int(result.get("frames") or 0)
        dur_raw = result.get("duration_s")
        dur_txt = f" · {float(dur_raw):.1f}s" if (dur_raw is not None and float(dur_raw) > 0.0) else ""
        stop_reason = str(result.get("stop_reason") or "stdin")
        early_stop = bool(result.get("early_stop"))
        discarded = bool(result.get("discarded"))
        had_error = bool(result.get("had_error"))

        if discarded:
            self._stop_sc_telemetry_safe(discard=True)
            self._stop_hwinfo_safe(discard=True)
            self._emit_ui("bridge_aborted", f"PresentMon Bridge stopped ({proc_name}, discarded)", level="info")
            if is_quick_capture:
                self.sync_overlay_state(refresh_case=False)
            return

        csv_path = result.get("output_csv")
        if frames <= 0 or not isinstance(csv_path, Path) or not csv_path.is_file():
            self._stop_sc_telemetry_safe(discard=True)
            self._stop_hwinfo_safe(discard=True)
            if had_error:
                self._emit_ui(
                    "bridge_error",
                    f"PresentMon Bridge error: {result.get('last_error') or 'unknown error'}",
                    level="negative",
                )
            else:
                self._emit_ui(
                    "bridge_empty",
                    f"PresentMon Bridge captured 0 frames for '{proc_name}' ({stop_reason}) — nothing ingested.",
                    level="warning",
                )
            if is_quick_capture:
                self.sync_overlay_state(refresh_case=False)
            return

        try:
            raw_csv = csv_path.read_bytes()
            raw_csv, gate_info = gate_presentmon_csv_by_start_timestamp(
                raw_csv,
                result.get("capture_start_qpc_s"),
                rezero_time=True,
            )
            if gate_info.get("dropped_pre_start", 0) > 0:
                self._log(
                    "INFO",
                    f"Dropped {int(gate_info['dropped_pre_start'])} pre-trigger ETW frame(s) prior to capture start",
                )
            if gate_info.get("gated") and int(gate_info.get("kept") or 0) <= 0:
                self._stop_sc_telemetry_safe(discard=True)
                self._stop_hwinfo_safe(discard=True)
                self._emit_ui(
                    "bridge_empty",
                    f"PresentMon Bridge captured 0 post-trigger frames for '{proc_name}' — nothing ingested.",
                    level="warning",
                )
                if is_quick_capture:
                    self.sync_overlay_state(refresh_case=False)
                return
            if gate_info.get("gated"):
                frames = int(gate_info["kept"])
            safe_proc = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(proc_name).stem).strip("_") or "bridge"
            fname = f"pmbridge_{safe_proc}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            pm_pid_raw = result.get("pid")
            pm_pid = int(pm_pid_raw) if pm_pid_raw is not None else ((pending_qc or {}).get("pid"))
            rec_mono_raw = result.get("recording_started_mono")
            anchor_mono = float(rec_mono_raw) if rec_mono_raw is not None else None
            rec_epoch_raw = result.get("recording_started_epoch_s")
            anchor_epoch = float(rec_epoch_raw) if rec_epoch_raw is not None else None
            sc_result = self._stop_sc_telemetry_safe(discard=False, anchor_mono=anchor_mono)
            hwinfo_result = self._stop_hwinfo_safe(discard=False, anchor_epoch_s=anchor_epoch)
            pm_rt_hint = self._extract_pm_runtime_from_csv_head(raw_csv)
            det_graphics_api = self._resolve_graphics_api_from_probe(
                start_probe,
                fallback_pid=pm_pid,
                pm_runtime=pm_rt_hint,
            )
            run_env = capture_host_environment(
                capture_source="presentmon_bridge",
                window_display_info=(start_probe or {}).get("window_display_info"),
                graphics_api=det_graphics_api,
            )
            hw_snap = self._collect_hardware_snapshot_safe()

            if is_quick_capture and pending_qc is not None:
                try:
                    proc_snap = resolve_capture_processes(
                        presentmon_pid=int(pm_pid) if pm_pid is not None else None,
                        target_game_exe=proc_name,
                    )
                except Exception:
                    proc_snap = CaptureProcessSnapshot()
                with self._ingest_lock:
                    qc_res = services.finalize_quick_capture_run(
                        project_id=int(pending_qc["project_id"]),
                        exe_name=str(pending_qc["exe_name"]),
                        exe_path=str(pending_qc.get("exe_path") or "") or None,
                        raw_bytes=raw_csv,
                        filename=fname,
                        ingest_method="FOLDER_WATCH",
                        process_snapshot=proc_snap,
                        sc_telemetry=sc_result,
                        hwinfo_telemetry=hwinfo_result,
                        run_environment=run_env,
                        hardware_snapshot=hw_snap,
                    )
                if qc_res is None:
                    self._emit_ui(
                        "bridge_empty",
                        f"Quick Capture yielded 0 valid frames for '{proc_name}' — nothing written.",
                        level="warning",
                    )
                    self.sync_overlay_state(refresh_case=False)
                    return

                new_case_id = int(qc_res["case_id"])
                new_run_id = int(qc_res["run_id"])
                app_title = str(qc_res.get("app_title") or proc_name)
                pm_mode_counts = extract_present_mode_counts_from_csv(raw_csv)
                self._record_saved_run_for_overlay(new_case_id, new_run_id, present_mode_counts=pm_mode_counts)
                self._emit_ui(
                    "ingested",
                    f"Quick Capture · {frames:,} frames{dur_txt} ({app_title}) → New Case #{new_case_id} (Run #{new_run_id})",
                    refresh=True,
                    level="positive",
                    case_id=new_case_id,
                    run_id=new_run_id,
                    project_id=int(pending_qc["project_id"]),
                    ingest_source="PRESENTMON_BRIDGE",
                    quick_capture=True,
                    structural=True,
                    paired=False,
                )
                return

            proc_snap = self._resolve_process_snapshot_for_case(case_id, presentmon_pid=pm_pid, merge_cached=True)
            with self._ingest_lock:
                pair_run_id = self._resolve_pair_run_id(case_id, "PRESENTMON")
                run_id = services.import_presentmon_bytes(
                    case_id,
                    raw_csv,
                    filename=fname,
                    run_id=pair_run_id,
                    ingest_method="FOLDER_WATCH",
                    process_snapshot=proc_snap,
                    sc_telemetry=sc_result,
                    hwinfo_telemetry=hwinfo_result,
                    run_environment=run_env,
                    hardware_snapshot=hw_snap,
                )
                self._record_run_activity(case_id, run_id, "PRESENTMON")
            pm_mode_counts = extract_present_mode_counts_from_csv(raw_csv)
            self._record_saved_run_for_overlay(case_id, run_id, present_mode_counts=pm_mode_counts)
            tag = f"paired with Run #{run_id}" if pair_run_id else f"new Run #{run_id}"
            if early_stop:
                self._emit_ui(
                    "ingested",
                    f"PresentMon Bridge stopped early ({stop_reason}) after {frames} frames → Case #{case_id} ({tag}). "
                    f"Check if scaling dropped mid-run.",
                    refresh=True,
                    level="warning",
                    case_id=case_id,
                    run_id=run_id,
                    ingest_source="PRESENTMON_BRIDGE",
                    paired=bool(pair_run_id),
                )
            else:
                self._emit_ui(
                    "ingested",
                    f"Bridge Capture · {frames:,} frames{dur_txt} ({proc_name}) → Case #{case_id} ({tag})",
                    refresh=True,
                    level="positive",
                    case_id=case_id,
                    run_id=run_id,
                    ingest_source="PRESENTMON_BRIDGE",
                    paired=bool(pair_run_id),
                )
        except Exception as exc:
            self._emit_ui("error", f"PresentMon Bridge CSV ingest failed: {exc}", level="negative")

    # --- Pairing Logic (Serialized under _ingest_lock across Tier 1 & Tier 2) ---

    def _resolve_pair_run_id(self, case_id: int, incoming_source: str) -> int | None:
        """Return latest still-existing test_run_id if within pair_window_s and missing incoming_source."""
        window = max(0, int(self.settings.pair_window_s))
        if window == 0:
            return None
        with self._lock:
            info = self._latest_run_by_case.get(case_id)
            if not info or (time.monotonic() - info["ts"]) > window or incoming_source in info["sources"]:
                return None
            cand_id = int(info["run_id"])

        if not services.run_exists(cand_id):
            self.forget_run(cand_id)
            return None
        return cand_id

    def _record_run_activity(self, case_id: int, run_id: int, source: str) -> None:
        now = time.monotonic()
        with self._lock:
            cur = self._latest_run_by_case.get(case_id)
            if cur and cur["run_id"] == run_id:
                cur["ts"] = now
                cur["sources"].add(source)
            else:
                self._latest_run_by_case[case_id] = {"run_id": int(run_id), "ts": now, "sources": {source}}

    # --- Tier 2 Direct OSLTT Save Callback ---

    def _handle_osltt_direct_run(self, payload: dict[str, Any]) -> None:
        case_id = int(payload["test_case_id"])
        saved_ok = False
        pair_run_id: int | None = None
        run_id: int | None = None
        b_snap_pre = self.bridge.snapshot()
        bridge_active_for_case = self.bridge.is_active() and b_snap_pre.case_id == case_id
        b_pid = b_snap_pre.pid if bridge_active_for_case else None
        proc_snap = self._resolve_process_snapshot_for_case(case_id, presentmon_pid=b_pid, merge_cached=True)
        sc_result = self._stop_sc_telemetry_safe(discard=False)
        hwinfo_result = None if bridge_active_for_case else self._stop_hwinfo_safe(discard=False)
        with self._lock:
            osltt_probe = self._capture_start_probes.pop(case_id, None)
        osltt_game_pid = proc_snap.game.pid if (proc_snap and proc_snap.game is not None) else b_pid
        det_osltt_api = self._resolve_graphics_api_from_probe(osltt_probe, fallback_pid=osltt_game_pid)
        run_env = capture_host_environment(
            capture_source="osltt_direct",
            window_display_info=(osltt_probe or {}).get("window_display_info"),
            graphics_api=det_osltt_api,
        )
        hw_snap = self._collect_hardware_snapshot_safe()
        try:
            with self._ingest_lock:
                pair_run_id = self._resolve_pair_run_id(case_id, "OSLTT")
                run_id = services.import_osltt_direct(
                    case_id,
                    file_name=payload["file_name"],
                    file_hash=payload["file_hash"],
                    measurements=payload["measurements"],
                    waveforms=payload.get("waveforms"),
                    title=payload["title"],
                    note=payload["note"],
                    trigger_mode=payload["trigger_mode"],
                    sensor_type=payload["sensor_type"],
                    mouse_action=payload["mouse_action"],
                    osltt_version=payload["osltt_version"],
                    firmware_version=payload["firmware_version"],
                    board_name=payload["board_name"],
                    run_id=pair_run_id,
                    process_snapshot=proc_snap,
                    sc_telemetry=sc_result,
                    hwinfo_telemetry=hwinfo_result,
                    run_environment=run_env,
                    hardware_snapshot=hw_snap,
                )
                self._record_run_activity(case_id, run_id, "OSLTT")
            saved_ok = True
        finally:
            bridge_snap = self.bridge.snapshot()
            bridge_matches = self.bridge.is_active() and bridge_snap.case_id == case_id
            if not saved_ok and bridge_matches:
                threading.Thread(
                    target=lambda: self.bridge.stop(ingest=False),
                    name=f"pm-bridge-abort-on-err-{case_id}",
                    daemon=True,
                ).start()

        # Synchronized stop: once OSLTT run is saved & recorded, cleanly stop active PresentMon Bridge so it flushes & pairs!
        bridge_will_pair = bridge_matches

        paired_txt = f" (paired with Run #{run_id})" if pair_run_id else f" (Run #{run_id})"
        self._emit_ui(
            "ingested",
            f"OSLTT Direct saved {len(payload['measurements'])} shots → Case #{case_id}{paired_txt}",
            refresh=True,
            level="positive",
            case_id=case_id,
            run_id=run_id,
            ingest_source="OSLTT_DIRECT",
            awaiting_bridge=bridge_will_pair,
        )

        if bridge_will_pair:
            threading.Thread(
                target=lambda: self.bridge.stop(ingest=True),
                name=f"pm-bridge-sync-stop-{case_id}",
                daemon=True,
            ).start()
        self._record_saved_run_for_overlay(case_id, run_id, osltt_payload=payload)

    # --- Tier 1 Folder Watcher ---

    def _configured_dirs(self) -> list[tuple[str, Path]]:
        dirs: list[tuple[str, Path]] = []
        for source, raw in (
            ("OSLTT", self.settings.osltt_dir),
            ("PRESENTMON", self.settings.presentmon_dir),
            ("CAPFRAMEX", self.settings.capframex_dir),
        ):
            if s := (raw or "").strip():
                p = Path(s).expanduser()
                if p.exists() and p.is_dir():
                    dirs.append((source, p))
        return dirs

    def _seed_existing_files(self, dirs: list[tuple[str, Path]]) -> None:
        seen: dict[str, tuple[int, int]] = {}
        for source, root in dirs:
            for f in _iter_matching_files(root, source):
                try:
                    st = f.stat()
                    seen[str(f.resolve())] = (st.st_mtime_ns, st.st_size)
                except OSError:
                    continue
        with self._lock:
            self._seen_files = seen

    def start_watching(self) -> tuple[bool, str]:
        with self._watch_lock:
            if self.is_watching():
                return True, "Already watching"
            dirs = self._configured_dirs()
            if not dirs:
                return False, "Configure at least one existing watch folder first."

            self._seed_existing_files(dirs)
            self._stop_poll.clear()

            if HAS_WATCHDOG and Observer is not None:
                try:
                    obs = Observer()
                    for source, root in dirs:
                        obs.schedule(_WatchdogBridge(source, self._on_candidate_file), str(root), recursive=True)
                    obs.start()
                    with self._lock:
                        self._observer = obs
                        self._watching = True
                        self._backend_name = "watchdog"
                    names = ", ".join(s for s, _ in dirs)
                    self._emit_ui("watch_started", f"Folder Watcher active ({names} via watchdog)", level="info")
                    return True, f"Watching {names}"
                except Exception as exc:
                    self._log("WARNING", f"watchdog failed ({exc}); falling back to polling")

            t = threading.Thread(target=self._poll_loop, args=(dirs,), name="capture-folder-poller", daemon=True)
            with self._lock:
                self._poll_thread = t
                self._watching = True
                self._backend_name = "polling"
            t.start()
            names = ", ".join(s for s, _ in dirs)
            self._emit_ui("watch_started", f"Folder Watcher active ({names} via polling)", level="info")
            return True, f"Watching {names}"

    def stop_watching(self) -> None:
        with self._watch_lock:
            self._stop_poll.set()
            with self._lock:
                obs = self._observer
                self._observer = None
                poll_t = self._poll_thread
                self._poll_thread = None
                was = self._watching
                self._watching = False
            if obs is not None:
                try:
                    obs.stop()
                    obs.join(timeout=2.0)
                except Exception:
                    pass
            if poll_t is not None and poll_t.is_alive() and poll_t is not threading.current_thread():
                poll_t.join(timeout=2.0)
        if was:
            self._emit_ui("watch_stopped", "Folder Watcher paused", level="info")

    def _poll_loop(self, dirs: list[tuple[str, Path]]) -> None:
        while not self._stop_poll.is_set():
            for source, root in dirs:
                if self._stop_poll.is_set():
                    break
                for f in _iter_matching_files(root, source):
                    try:
                        key = str(f.resolve())
                        st = f.stat()
                        sig = (st.st_mtime_ns, st.st_size)
                    except OSError:
                        continue
                    with self._lock:
                        prev = self._seen_files.get(key)
                    if prev != sig:
                        self._on_candidate_file(f, source)
            self._stop_poll.wait(1.0)

    def _on_candidate_file(self, path: Path, source: str) -> None:
        if not _matches_source(path, source):
            return
        try:
            key = str(path.resolve())
            st = path.stat()
            cur_sig: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
        except OSError:
            key = str(path)
            cur_sig = None

        with self._lock:
            if cur_sig is not None and self._seen_files.get(key) == cur_sig:
                return
            if key in self._inflight:
                return
            self._inflight.add(key)

        threading.Thread(
            target=self._ingest_file_worker,
            args=(path, key, source),
            name=f"ingest-{source.lower()}",
            daemon=True,
        ).start()

    def _ingest_file_worker(self, path: Path, key: str, source: str) -> None:
        try:
            raw = _wait_until_file_stable(path, stop_event=self._stop_poll)
            if not raw:
                if path.exists() and not self._stop_poll.is_set():
                    self._emit_ui(
                        "file_still_open",
                        f"Timed out waiting for {source} to finish writing '{path.name}' (file still open).",
                        level="warning",
                    )
                return
            try:
                st = path.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                sig = (0, len(raw))
            with self._lock:
                self._seen_files[key] = sig
                case_id = (
                    int(self._arm_target["case_id"])
                    if (isinstance(self._arm_target, dict) and self._arm_target.get("kind") == ARM_KIND_CASE)
                    else None
                )

            if case_id is None:
                self._emit_ui(
                    "unarmed_file",
                    f"Detected {source} '{path.name}', but no Test Case is armed — ignored.",
                    level="warning",
                )
                return

            # Wait for any optional OSLTT RAW sibling file BEFORE acquiring _ingest_lock
            raw_sibling_bytes: bytes | None = None
            if source == "OSLTT":
                raw_sib_name = re.sub(r"-PROCESSED-", "-RAW-", path.name, flags=re.IGNORECASE)
                if raw_sib_name != path.name:
                    raw_sib_path = path.with_name(raw_sib_name)
                    if raw_sib_path.is_file():
                        try:
                            raw_sibling_bytes = _wait_until_file_stable(
                                raw_sib_path, timeout_s=10.0, interval_s=0.25, stop_event=self._stop_poll
                            )
                        except Exception:
                            raw_sibling_bytes = None

            proc_snap = self._resolve_process_snapshot_for_case(case_id, presentmon_pid=None, merge_cached=True)
            with self._ingest_lock:
                pair_run_id = self._resolve_pair_run_id(case_id, source)
                if source == "OSLTT":
                    run_id = services.import_osltt_bytes(
                        case_id,
                        raw,
                        filename=path.name,
                        run_id=pair_run_id,
                        ingest_method="FOLDER_WATCH",
                        raw_waveform_bytes=raw_sibling_bytes,
                        process_snapshot=proc_snap,
                    )
                    self._record_run_activity(case_id, run_id, source)
                    self._record_saved_run_for_overlay(case_id, run_id)
                    tag = f"paired with Run #{run_id}" if pair_run_id else f"new Run #{run_id}"
                    self._emit_ui(
                        "ingested",
                        f"Auto-imported OSLTT '{path.name}' → Case #{case_id} ({tag})",
                        refresh=True,
                        level="positive",
                        case_id=case_id,
                        run_id=run_id,
                        ingest_source=source,
                        paired=bool(pair_run_id),
                    )
                elif source == "PRESENTMON":
                    run_id = services.import_presentmon_bytes(
                        case_id,
                        raw,
                        filename=path.name,
                        run_id=pair_run_id,
                        ingest_method="FOLDER_WATCH",
                        process_snapshot=proc_snap,
                    )
                    self._record_run_activity(case_id, run_id, source)
                    pm_mode_counts = extract_present_mode_counts_from_csv(raw)
                    self._record_saved_run_for_overlay(case_id, run_id, present_mode_counts=pm_mode_counts)
                    tag = f"paired with Run #{run_id}" if pair_run_id else f"new Run #{run_id}"
                    self._emit_ui(
                        "ingested",
                        f"Auto-imported PresentMon '{path.name}' → Case #{case_id} ({tag})",
                        refresh=True,
                        level="positive",
                        case_id=case_id,
                        run_id=run_id,
                        ingest_source=source,
                        paired=bool(pair_run_id),
                    )
                elif source == "CAPFRAMEX":
                    if pair_run_id is None:
                        self._emit_ui(
                            "cfx_no_run",
                            f"Detected CapFrameX '{path.name}' for Case #{case_id}, but no recent run within "
                            f"{self.settings.pair_window_s}s to attach it to.",
                            level="warning",
                        )
                        return
                    services.import_capframex_bytes(pair_run_id, raw, filename=path.name, ingest_method="FOLDER_WATCH")
                    self._record_run_activity(case_id, pair_run_id, "CAPFRAMEX")
                    self._emit_ui(
                        "ingested",
                        f"Auto-attached CapFrameX '{path.name}' → Run #{pair_run_id} (Case #{case_id})",
                        refresh=True,
                        level="positive",
                        case_id=case_id,
                        run_id=pair_run_id,
                        ingest_source="CAPFRAMEX",
                        paired=True,
                    )
        except Exception as exc:
            self._emit_ui("error", f"Auto-ingest failed for '{path.name}': {exc}", level="negative")
        finally:
            with self._lock:
                self._inflight.discard(key)


_MANAGER_LOCK = threading.Lock()
_MANAGER: CaptureManager | None = None


def get_capture_manager() -> CaptureManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = CaptureManager()
            atexit.register(_MANAGER.shutdown)
        return _MANAGER


def shutdown_capture_manager() -> None:
    """Shut down the singleton CaptureManager if initialized (idempotent no-op if never created)."""
    with _MANAGER_LOCK:
        mgr = _MANAGER
    if mgr is not None:
        mgr.shutdown()
