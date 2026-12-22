from __future__ import annotations

from collections import deque
import atexit
import ctypes
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable

from capture.auto_converge import AutoConvergeConfig, AutoConvergeController, AutoConvergeSnapshot
from capture.hotkey import HotkeySender, parse_hotkey, send_hotkey
from capture.presentmon_bridge import (
    BridgeSnapshot,
    PresentMonBridgeController,
    check_bridge_availability,
    default_bridge_exe_path,
    infer_target_process_from_case,
    is_lossless_scaling_process,
)
from capture.process_identity import (
    CaptureProcessSnapshot,
    is_scaler_wrapper_exe,
    resolve_capture_processes,
)
from db import BASE_DIR
from drivers.osltt_serial import OslttController
import services

try:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    HAS_WATCHDOG = True
except ImportError:  # pragma: no cover - graceful pure-Python polling fallback
    FileSystemEventHandler = object  # type: ignore[assignment,misc]
    Observer = None  # type: ignore[assignment]
    HAS_WATCHDOG = False


SETTINGS_PATH = BASE_DIR / "lab_settings.json"

HOTKEY_MODE_OPTIONS: dict[str, str] = {
    "START_ONLY": "Start Only (Timed Capture in PM / CFX)",
    "TOGGLE": "Toggle (Start on Shot #1, Stop on Finish)",
}

CAPTURE_SOURCE_OPTIONS: dict[str, str] = {
    "WATCH_FOLDERS": "Watch Folders (PM GUI / CFX)",
    "PRESENTMON_BRIDGE": "PresentMon Bridge (Managed SDK)",
}


class EventBus:
    """Thread-safe non-destructive broadcast ring buffer so multiple UI tabs never steal events."""

    def __init__(self, maxlen: int = 250) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._items: deque[tuple[int, dict[str, Any]]] = deque(maxlen=maxlen)

    def put(self, event: dict[str, Any]) -> int:
        with self._lock:
            self._seq += 1
            self._items.append((self._seq, dict(event)))
            return self._seq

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
    presentmon_bridge_path: str = ""  # blank -> auto-detect ../presentmon-bridge/build/Release/presentmon-bridge.exe
    bridge_audio_cues: bool = True
    bridge_poll_ms: int = 250
    bridge_auto_stop_idle_ms: int = 2000
    target_precision_ms: float = 2.0
    ui_density: str = "comfortable"  # 'comfortable' | 'compact'
    auto_converge_max_runs: int = 10
    auto_converge_ls_hotkey: str = "Ctrl+Alt+S"
    auto_converge_cooldown_s: float = 2.0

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

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> CaptureSettings:
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    valid_fields = set(cls.__dataclass_fields__)
                    loaded = cls(**{k: v for k, v in raw.items() if k in valid_fields})
                    if not (loaded.presentmon_bridge_path or "").strip():
                        loaded.presentmon_bridge_path = default_bridge_exe_path()
                    return loaded
            except Exception:
                pass
        return cls(presentmon_bridge_path=default_bridge_exe_path())

    def save(self, path: Path = SETTINGS_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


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


class CaptureManager:
    """Coordinates Tier 1 (Folder Watcher + Pairing) and Tier 2 (Direct OSLTT Serial + Companion Hotkey)."""

    def __init__(
        self,
        settings_path: Path = SETTINGS_PATH,
        serial_factory: Callable[..., Any] | None = None,
        hotkey_sender: HotkeySender | None = None,
    ) -> None:
        self._settings_path = settings_path
        self.settings = CaptureSettings.load(settings_path)
        self.events = EventBus()
        self._hotkey_sender: HotkeySender = hotkey_sender or send_hotkey

        self._lock = threading.Lock()
        self._watch_lock = threading.Lock()
        self._ingest_lock = threading.Lock()
        self._armed_case_id: int | None = None
        self._watching = False
        self._backend_name = "watchdog" if HAS_WATCHDOG else "polling"
        self._observer: Any = None
        self._poll_thread: threading.Thread | None = None
        self._stop_poll = threading.Event()
        self._seen_files: dict[str, tuple[int, int]] = {}
        self._inflight: set[str] = set()

        self._latest_run_by_case: dict[int, dict[str, Any]] = {}
        self._case_process_snapshots: dict[int, CaptureProcessSnapshot] = {}
        self._activity_log: deque[dict[str, str]] = deque(maxlen=25)
        self._bridge_target_process: str = ""
        self._bridge_require_fullscreen: bool | None = None

        self.osltt = OslttController(
            event_queue=self.events,
            on_run_complete=self._handle_osltt_direct_run,
            on_run_started=self._handle_osltt_burst_started,
            on_run_finished=self._handle_osltt_burst_finished,
            serial_factory=serial_factory,
        )
        self.bridge = PresentMonBridgeController(
            event_bus=self.events,
            on_session_complete=self._handle_bridge_session_complete,
        )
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
        atexit.register(self.shutdown)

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
        """Resolve effective 95% CI target precision: explicit override > project target > global setting."""
        if override is not None and float(override) > 0:
            return max(0.1, float(override))
        if (
            tc_brief
            and tc_brief.get("project_target_ci_moe_ms") is not None
            and float(tc_brief["project_target_ci_moe_ms"]) > 0
        ):
            return max(0.1, float(tc_brief["project_target_ci_moe_ms"]))
        return max(0.1, float(self.settings.target_precision_ms or 2.0))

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
        use_bridge = self.settings.capture_source == "PRESENTMON_BRIDGE"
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
            self.bridge.shutdown()
        except Exception:
            pass

    # --- Event Bus Accessors (Multi-Tab Safe) ---

    def latest_event_seq(self) -> int:
        return self.events.latest_seq()

    def events_since(self, last_seq: int) -> tuple[int, list[dict[str, Any]]]:
        return self.events.since(last_seq)

    # --- Settings & Armed State ---

    def update_settings(self, new_settings: CaptureSettings) -> None:
        old_dirs = (self.settings.osltt_dir, self.settings.presentmon_dir, self.settings.capframex_dir)
        new_dirs = (new_settings.osltt_dir, new_settings.presentmon_dir, new_settings.capframex_dir)
        dirs_changed = old_dirs != new_dirs
        was_watching = self.is_watching()
        if was_watching and dirs_changed:
            self.stop_watching()
        self.settings = new_settings
        self.settings.save(self._settings_path)
        if was_watching and dirs_changed and self.has_watch_folders():
            self.start_watching()

    def patch_settings(self, **changes: Any) -> CaptureSettings:
        """Atomically patch selected fields on current settings and persist."""
        updated = replace(self.settings, **changes)
        self.update_settings(updated)
        return updated

    def has_watch_folders(self) -> bool:
        return any(
            bool((d or "").strip())
            for d in (self.settings.osltt_dir, self.settings.presentmon_dir, self.settings.capframex_dir)
        )

    @property
    def armed_case_id(self) -> int | None:
        with self._lock:
            return self._armed_case_id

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

    def arm_case(self, test_case_id: int | None) -> None:
        norm_id = int(test_case_id) if test_case_id is not None else None
        if self.auto_converge.is_running() and norm_id != self.auto_converge.snapshot().case_id:
            self.auto_converge.stop()
        with self._lock:
            self._armed_case_id = norm_id
            if norm_id is not None:
                self._case_process_snapshots.pop(norm_id, None)
        if test_case_id is not None and self.settings.auto_watch_on_arm and self.has_watch_folders() and not self.is_watching():
            self.start_watching()
        self._log("INFO", f"Armed Test Case #{test_case_id}" if test_case_id is not None else "Disarmed target test case")

    def forget_run(self, run_id: int) -> None:
        """Evict a deleted run_id from the pairing cache immediately."""
        target = int(run_id)
        with self._lock:
            stale_cases = [cid for cid, info in self._latest_run_by_case.items() if info["run_id"] == target]
            for cid in stale_cases:
                del self._latest_run_by_case[cid]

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

    # --- Companion Capture Hotkey (PresentMon 2.6 / CapFrameX) ---

    def _fire_hotkey(self, combo: str, context: str) -> None:
        try:
            self._hotkey_sender(combo)
            self._emit_ui("hotkey_sent", f"Sent hotkey '{combo}' ({context})", level="info")
        except Exception as exc:
            self._emit_ui("error", f"Failed sending hotkey '{combo}': {exc}", level="negative")

    def trigger_test_hotkey(self, combo: str | None = None, delay_s: float = 0.0) -> None:
        """Validate and send a test hotkey (optionally after a short delay) on a background thread."""
        target = (combo if combo is not None else self.settings.hotkey_combo).strip()
        parse_hotkey(target)

        def _worker() -> None:
            if delay_s > 0:
                time.sleep(delay_s)
            self._fire_hotkey(target, "manual test")

        threading.Thread(target=_worker, name="hotkey-test", daemon=True).start()

    def _handle_osltt_burst_started(self, case_id: int, trigger_reason: str) -> None:
        b_snap = self.bridge.snapshot()
        b_pid = b_snap.pid if (self.bridge.is_active() and b_snap.case_id == int(case_id)) else None
        self._resolve_process_snapshot_for_case(case_id, presentmon_pid=b_pid, merge_cached=False)
        if self.settings.capture_source == "PRESENTMON_BRIDGE":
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
        if reason in ("aborted", "run_empty") and self.bridge.is_active():
            threading.Thread(
                target=lambda: self.bridge.stop(ingest=False),
                name="pm-bridge-abort",
                daemon=True,
            ).start()
            return
        if self.settings.capture_source == "PRESENTMON_BRIDGE":
            # Normal OSLTT completion stops & pairs the bridge deterministically in _handle_osltt_direct_run.
            return
        if not self.settings.hotkey_enabled or self.settings.hotkey_mode != "TOGGLE":
            return
        if combo := (self.settings.hotkey_combo or "").strip():
            self._fire_hotkey(combo, f"OSLTT Case #{case_id} toggle stop ({reason})")

    # --- Managed PresentMon Bridge Backend ---

    def bridge_availability(self) -> dict[str, Any]:
        return check_bridge_availability(self.settings.presentmon_bridge_path)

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
        return snap

    def stop_bridge(self, *, ingest: bool = True) -> BridgeSnapshot:
        return self.bridge.stop(ingest=ingest)

    def _handle_bridge_session_complete(self, result: dict[str, Any]) -> None:
        case_id = int(result["case_id"])
        proc_name = str(result.get("process_name") or "target")
        frames = int(result.get("frames") or 0)
        stop_reason = str(result.get("stop_reason") or "stdin")
        early_stop = bool(result.get("early_stop"))
        discarded = bool(result.get("discarded"))
        had_error = bool(result.get("had_error"))

        if discarded:
            self._emit_ui("bridge_aborted", f"PresentMon Bridge stopped ({proc_name}, discarded)", level="info")
            return

        csv_path = result.get("output_csv")
        if frames <= 0 or not isinstance(csv_path, Path) or not csv_path.is_file():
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
            return

        try:
            raw_csv = csv_path.read_bytes()
            safe_proc = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(proc_name).stem).strip("_") or "bridge"
            fname = f"pmbridge_{safe_proc}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            pm_pid_raw = result.get("pid")
            pm_pid = int(pm_pid_raw) if pm_pid_raw is not None else None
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
                )
                self._record_run_activity(case_id, run_id, "PRESENTMON")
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
                    f"PresentMon Bridge saved {frames} frames ({proc_name}) → Case #{case_id} ({tag})",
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
        b_pid = b_snap_pre.pid if (self.bridge.is_active() and b_snap_pre.case_id == case_id) else None
        proc_snap = self._resolve_process_snapshot_for_case(case_id, presentmon_pid=b_pid, merge_cached=True)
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
        except OSError:
            key = str(path)

        with self._lock:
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
                case_id = self._armed_case_id

            if case_id is None:
                self._emit_ui(
                    "unarmed_file",
                    f"Detected {source} '{path.name}', but no Test Case is armed — ignored.",
                    level="warning",
                )
                return

            proc_snap = self._resolve_process_snapshot_for_case(case_id, presentmon_pid=None, merge_cached=True)
            with self._ingest_lock:
                pair_run_id = self._resolve_pair_run_id(case_id, source)
                if source == "OSLTT":
                    raw_sibling_bytes: bytes | None = None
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


_MANAGER: CaptureManager | None = None


def get_capture_manager() -> CaptureManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = CaptureManager()
    return _MANAGER
