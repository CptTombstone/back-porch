from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

from capture.hotkey import HotkeySender, parse_hotkey, send_hotkey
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
            events = [ev for seq, ev in self._items if seq > last_seq]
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

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> CaptureSettings:
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return cls()
            valid_fields = set(cls.__dataclass_fields__)
            return cls(**{k: v for k, v in raw.items() if k in valid_fields})
        except Exception:
            return cls()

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
        self._activity_log: deque[dict[str, str]] = deque(maxlen=25)

        self.osltt = OslttController(
            event_queue=self.events,
            on_run_complete=self._handle_osltt_direct_run,
            on_run_started=self._handle_osltt_burst_started,
            on_run_finished=self._handle_osltt_burst_finished,
            serial_factory=serial_factory,
        )

    # --- Event Bus Accessors (Multi-Tab Safe) ---

    def latest_event_seq(self) -> int:
        return self.events.latest_seq()

    def events_since(self, last_seq: int) -> tuple[int, list[dict[str, Any]]]:
        return self.events.since(last_seq)

    # --- Settings & Armed State ---

    def update_settings(self, new_settings: CaptureSettings) -> None:
        was_watching = self.is_watching()
        if was_watching:
            self.stop_watching()
        self.settings = new_settings
        self.settings.save(self._settings_path)
        if was_watching and self.has_watch_folders():
            self.start_watching()

    def has_watch_folders(self) -> bool:
        return any(
            bool((d or "").strip())
            for d in (self.settings.osltt_dir, self.settings.presentmon_dir, self.settings.capframex_dir)
        )

    @property
    def armed_case_id(self) -> int | None:
        with self._lock:
            return self._armed_case_id

    def arm_case(self, test_case_id: int | None) -> None:
        with self._lock:
            self._armed_case_id = int(test_case_id) if test_case_id is not None else None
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

    def _emit_ui(self, kind: str, message: str, *, refresh: bool = False, level: str = "info") -> None:
        self._log(level.upper(), message)
        self.events.put({"source": "WATCHER", "kind": kind, "message": message, "refresh": refresh, "level": level})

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
        if not self.settings.hotkey_enabled:
            return
        if combo := (self.settings.hotkey_combo or "").strip():
            self._fire_hotkey(combo, f"OSLTT Case #{case_id} burst start via {trigger_reason}")

    def _handle_osltt_burst_finished(self, case_id: int, reason: str) -> None:
        if not self.settings.hotkey_enabled or self.settings.hotkey_mode != "TOGGLE":
            return
        if combo := (self.settings.hotkey_combo or "").strip():
            self._fire_hotkey(combo, f"OSLTT Case #{case_id} toggle stop ({reason})")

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
        with self._ingest_lock:
            pair_run_id = self._resolve_pair_run_id(case_id, "OSLTT")
            run_id = services.import_osltt_direct(
                case_id,
                file_name=payload["file_name"],
                file_hash=payload["file_hash"],
                measurements=payload["measurements"],
                title=payload["title"],
                note=payload["note"],
                trigger_mode=payload["trigger_mode"],
                sensor_type=payload["sensor_type"],
                mouse_action=payload["mouse_action"],
                osltt_version=payload["osltt_version"],
                firmware_version=payload["firmware_version"],
                board_name=payload["board_name"],
                run_id=pair_run_id,
            )
            self._record_run_activity(case_id, run_id, "OSLTT")

        paired_txt = f" (paired with Run #{run_id})" if pair_run_id else f" (Run #{run_id})"
        self._emit_ui(
            "ingested",
            f"OSLTT Direct saved {len(payload['measurements'])} shots → Case #{case_id}{paired_txt}",
            refresh=True,
            level="positive",
        )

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

            with self._ingest_lock:
                pair_run_id = self._resolve_pair_run_id(case_id, source)
                if source in ("OSLTT", "PRESENTMON"):
                    importer, label = (
                        (services.import_osltt_bytes, "OSLTT")
                        if source == "OSLTT"
                        else (services.import_presentmon_bytes, "PresentMon")
                    )
                    run_id = importer(
                        case_id, raw, filename=path.name, run_id=pair_run_id, ingest_method="FOLDER_WATCH"
                    )
                    self._record_run_activity(case_id, run_id, source)
                    tag = f"paired with Run #{run_id}" if pair_run_id else f"new Run #{run_id}"
                    self._emit_ui(
                        "ingested",
                        f"Auto-imported {label} '{path.name}' → Case #{case_id} ({tag})",
                        refresh=True,
                        level="positive",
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
