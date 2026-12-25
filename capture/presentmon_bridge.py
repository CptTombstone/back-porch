from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

from db import BASE_DIR

try:
    import winsound as _winsound  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-Windows platforms
    _winsound = None

_CREATE_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if sys.platform == "win32" else 0
EARLY_STOP_REASONS = frozenset({"idle_timeout", "fullscreen_lost"})
_EARLY_STOP_REASONS = EARLY_STOP_REASONS
_LOSSLESS_EXE = "LosslessScaling.exe"
_DEFAULT_BRIDGE_EXE = "presentmon-bridge.exe"
_DEFAULT_BRIDGE_REQUIRED_FILES = ("presentmon-bridge.exe", "PresentMonAPI2Loader.dll")

_BRIDGE_VERSION_CACHE_LOCK = threading.Lock()
_BRIDGE_VERSION_CACHE: dict[tuple[str, int, int], str | None] = {}


def bundled_bridge_dir(repo_root: Path = BASE_DIR) -> Path:
    """Return the repository directory for bundled PresentMon Bridge binaries."""
    return Path(repo_root).resolve() / "native" / "presentmon-bridge"


def load_bridge_release_manifest(repo_root: Path = BASE_DIR) -> dict[str, Any] | None:
    """Read pinned PresentMon Bridge release metadata from `native/presentmon-bridge/release.json`."""
    manifest_path = bundled_bridge_dir(repo_root) / "release.json"
    if not manifest_path.is_file():
        return None
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        exe_name = str(raw.get("exe_name") or _DEFAULT_BRIDGE_EXE).strip() or _DEFAULT_BRIDGE_EXE
        raw_req = raw.get("required_files")
        if isinstance(raw_req, list):
            req_files = [str(x).strip() for x in raw_req if str(x).strip()]
        else:
            req_files = []
        if not req_files:
            req_files = [exe_name, "PresentMonAPI2Loader.dll"]
        return {
            "repo": str(raw.get("repo") or "").strip(),
            "tag": str(raw.get("tag") or "").strip(),
            "asset": str(raw.get("asset") or "").strip(),
            "checksum_asset": str(raw.get("checksum_asset") or "").strip(),
            "exe_name": exe_name,
            "required_files": req_files,
        }
    except Exception:
        return None


def expected_bridge_version(repo_root: Path = BASE_DIR) -> str | None:
    """Return expected release tag pinned in `native/presentmon-bridge/release.json`, or None."""
    manifest = load_bridge_release_manifest(repo_root)
    if not manifest:
        return None
    tag = str(manifest.get("tag") or "").strip()
    return tag or None


def _normalize_bridge_version_token(raw: str | None) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if not first_line:
        return None
    if first_line.startswith("{"):
        try:
            obj = json.loads(first_line)
            if isinstance(obj, dict) and obj.get("version"):
                first_line = str(obj["version"]).strip()
        except json.JSONDecodeError:
            pass
    if first_line.lower() == "dev":
        return "dev"
    m = re.search(r"(?:^|\s)(v?\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)$", first_line)
    if m:
        tok = m.group(1)
        return tok if tok.lower().startswith("v") else f"v{tok}"
    return first_line


def query_bridge_version(exe_path: Path, *, timeout_s: float = 1.5) -> str | None:
    """Query `presentmon-bridge.exe --version`, cached by `(path, mtime_ns, size)`."""
    try:
        resolved = Path(exe_path).resolve()
        st = resolved.stat()
    except OSError:
        return None
    if st.st_size < 1024:
        return None

    cache_key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    with _BRIDGE_VERSION_CACHE_LOCK:
        if cache_key in _BRIDGE_VERSION_CACHE:
            return _BRIDGE_VERSION_CACHE[cache_key]

    ver: str | None = None
    try:
        proc = subprocess.run(
            [str(resolved), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            creationflags=_CREATE_NO_WINDOW,
        )
        if proc.returncode == 0:
            ver = _normalize_bridge_version_token(proc.stdout)
    except Exception:
        ver = None

    with _BRIDGE_VERSION_CACHE_LOCK:
        if len(_BRIDGE_VERSION_CACHE) > 32:
            _BRIDGE_VERSION_CACHE.clear()
        _BRIDGE_VERSION_CACHE[cache_key] = ver
    return ver


def compare_bridge_version(
    installed: str | None,
    expected: str | None,
    *,
    exists: bool,
) -> dict[str, Any]:
    """Compare installed PresentMon Bridge version against expected manifest tag."""
    exp = _normalize_bridge_version_token(expected)
    if not exists:
        return {
            "status": "missing",
            "installed_version": None,
            "expected_version": exp,
            "summary": "Not installed — run install.ps1",
        }
    inst = _normalize_bridge_version_token(installed)
    if inst is None:
        return {
            "status": "unknown",
            "installed_version": None,
            "expected_version": exp,
            "summary": "Ready",
        }
    if inst.lower() == "dev":
        return {
            "status": "dev",
            "installed_version": inst,
            "expected_version": exp,
            "summary": f"Ready (dev; release {exp})" if exp else "Ready (dev)",
        }
    if exp and inst != exp:
        return {
            "status": "outdated",
            "installed_version": inst,
            "expected_version": exp,
            "summary": f"Outdated ({inst} -> {exp}) — re-run install.ps1",
        }
    return {
        "status": "matching",
        "installed_version": inst,
        "expected_version": exp,
        "summary": f"Ready ({inst})",
    }


def default_bridge_exe_path(repo_root: Path = BASE_DIR) -> str:
    """Return bundled `native/presentmon-bridge/presentmon-bridge.exe` when all required files exist."""
    manifest = load_bridge_release_manifest(repo_root)
    exe_name = (manifest or {}).get("exe_name") or _DEFAULT_BRIDGE_EXE
    req_files = (manifest or {}).get("required_files") or list(_DEFAULT_BRIDGE_REQUIRED_FILES)
    b_dir = bundled_bridge_dir(repo_root)
    candidate = b_dir / exe_name
    if not candidate.is_file():
        return ""
    for req in req_files:
        if not (b_dir / req).is_file():
            return ""
    return str(candidate)


def resolve_bridge_exe_path(configured_path: str | None = None, repo_root: Path = BASE_DIR) -> Path | None:
    """Resolve bridge executable with precedence: explicit custom path > bundled `native/presentmon-bridge/`."""
    raw = (configured_path or "").strip()
    if raw:
        return Path(raw).expanduser()
    detected = default_bridge_exe_path(repo_root)
    return Path(detected) if detected else None


def check_bridge_availability(
    configured_path: str | None = None,
    repo_root: Path = BASE_DIR,
    *,
    query_version: bool = True,
) -> dict[str, Any]:
    """Verify presentmon-bridge.exe, PresentMonAPI2Loader.dll, and release version status."""
    raw = (configured_path or "").strip()
    expected = expected_bridge_version(repo_root)
    exe = resolve_bridge_exe_path(raw, repo_root=repo_root)
    source = "custom" if raw else ("bundled" if exe is not None else "none")
    if exe is None:
        cmp_res = compare_bridge_version(None, expected, exists=False)
        return {
            "available": False,
            "exe_path": "",
            "dll_present": False,
            "reason": cmp_res["summary"],
            "installed_version": None,
            "expected_version": cmp_res["expected_version"],
            "version_status": cmp_res["status"],
            "source": "none",
        }
    if not exe.is_file():
        return {
            "available": False,
            "exe_path": str(exe),
            "dll_present": False,
            "reason": f"Executable not found: {exe}",
            "installed_version": None,
            "expected_version": expected,
            "version_status": "missing",
            "source": source,
        }
    dll = exe.parent / "PresentMonAPI2Loader.dll"
    if not dll.is_file():
        return {
            "available": False,
            "exe_path": str(exe),
            "dll_present": False,
            "reason": f"Missing PresentMonAPI2Loader.dll beside {exe.name}",
            "installed_version": None,
            "expected_version": expected,
            "version_status": "missing",
            "source": source,
        }
    installed = query_bridge_version(exe) if query_version else None
    cmp_res = compare_bridge_version(installed, expected, exists=True)
    return {
        "available": True,
        "exe_path": str(exe),
        "dll_present": True,
        "reason": cmp_res["summary"],
        "installed_version": cmp_res["installed_version"],
        "expected_version": cmp_res["expected_version"],
        "version_status": cmp_res["status"],
        "source": source,
    }


def inspect_bridge(
    configured_path: str | None = None,
    *,
    repo_root: Path = BASE_DIR,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Run `presentmon-bridge.exe --inspect` and return detected GPU + PresentMon Service info."""
    avail = check_bridge_availability(configured_path, repo_root=repo_root)
    if not avail["available"]:
        raise RuntimeError(avail["reason"])
    proc = subprocess.run(
        [avail["exe_path"], "--inspect"],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        creationflags=_CREATE_NO_WINDOW,
    )
    for ln in (proc.stdout or "").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if obj.get("event") == "inspect":
            return obj
        if obj.get("event") == "error":
            raise RuntimeError(obj.get("message") or obj.get("code") or "Bridge inspect error")
    raise RuntimeError(f"presentmon-bridge --inspect exited with code {proc.returncode}: {(proc.stderr or '').strip()}")


def is_lossless_scaling_process(process_name: str | None) -> bool:
    return "losslessscaling" in str(process_name or "").strip().lower()


def is_lossless_scaling_case(tc: dict[str, Any] | None) -> bool:
    if not tc:
        return False
    for st in tc.get("tech_stack") or []:
        t_name = str(st.get("technology_name") or "").strip().lower()
        vendor = str(st.get("vendor") or "").strip().lower()
        if t_name == "lsfg" or "lossless" in t_name or "lossless" in vendor:
            return True
    fg = str(tc.get("fg_technology") or "").strip().lower()
    if fg == "lsfg" or "lossless" in fg:
        return True
    app_exe = str(tc.get("app_executable") or "").strip().lower()
    return "losslessscaling" in app_exe


def infer_target_process_from_case(tc: dict[str, Any] | None) -> str:
    """Default to LosslessScaling.exe for LSFG test cases, else the case's application/project executable."""
    if not tc:
        return ""
    if is_lossless_scaling_case(tc):
        return _LOSSLESS_EXE
    return str(tc.get("app_executable") or tc.get("target_game_exe") or "").strip()


def play_audio_cue(
    kind: str,
    *,
    beep_fn: Callable[[int, int], Any] | None = None,
    async_play: bool = True,
) -> None:
    """
    Play subtle single-monitor audio feedback via winsound.Beep:
      - 'locked':            mid-low ascending chime (fullscreen swapchain ready / standby)
      - 'ready_button':      crisp double chime (Auto-Converge locked & waiting for OSLTT button)
      - 'recording_started': high ascending chime (OSLTT button triggered recording)
      - 'stopped':           lower descending chime (capture finished cleanly)
      - 'converged':         ascending 3-tone major triad (Auto-Converge target precision reached)
      - 'warn':              low long warning tone (error, 0 frames, early unscale, or drift halt)
    """
    fn = beep_fn if beep_fn is not None else (_winsound.Beep if _winsound is not None else None)
    if fn is None:
        return

    sequences: dict[str, tuple[tuple[int, int], ...]] = {
        "locked": ((880, 90), (0, 55), (1047, 100)),
        "ready_button": ((1047, 70), (0, 45), (1319, 95)),
        "recording_started": ((1320, 85), (0, 50), (1760, 110)),
        "stopped": ((660, 90), (0, 55), (523, 130)),
        "converged": ((523, 95), (0, 45), (659, 95), (0, 45), (784, 150)),
        "warn": ((440, 160), (0, 70), (330, 220)),
    }
    sequence = sequences.get(kind, sequences["warn"])

    def _play() -> None:
        for freq, dur_ms in sequence:
            try:
                if freq <= 0:
                    time.sleep(dur_ms / 1000.0)
                else:
                    fn(freq, dur_ms)
            except Exception:
                return

    if async_play:
        threading.Thread(target=_play, name=f"audio-cue-{kind}", daemon=True).start()
    else:
        _play()


@dataclass
class BridgeSnapshot:
    state: str = "IDLE"  # IDLE | STARTING | WAITING_PROCESS | WAITING_FRAMES | LOCKED | RECORDING | STOPPING | ERROR
    case_id: int | None = None
    process_name: str = ""
    pid: int | None = None
    swapchain: str | None = None
    lock_fps: float | None = None
    fullscreen_window: dict[str, int] | None = None
    frames: int = 0
    gpu_power_w: float | None = None
    gpu_load_pct: float | None = None
    gpu_temp_c: float | None = None
    gpu_clock_mhz: float | None = None
    vram_used_mb: float | None = None
    cpu_load_pct: float | None = None
    api_version: str | None = None
    gpu_name: str | None = None
    stop_reason: str | None = None
    last_error: str | None = None
    output_csv: str | None = None
    telemetry_json: str | None = None
    telemetry_summary: dict[str, Any] | None = None
    require_fullscreen: bool = False
    wait_for_start: bool = False
    auto_stop_idle_ms: int = 0


class PresentMonBridgeController:
    """Manages per-run presentmon-bridge.exe lifecycle, JSON-lines stdout stream, and graceful stdin stop."""

    def __init__(
        self,
        *,
        event_bus: Any = None,
        on_session_complete: Callable[[dict[str, Any]], None] | None = None,
        on_recording_started: Callable[[int], None] | None = None,
        popen_factory: Callable[..., Any] | None = None,
        beep_fn: Callable[[int, int], Any] | None = None,
        staging_dir: Path | None = None,
        async_audio: bool = True,
    ) -> None:
        self._events = event_bus
        self._on_session_complete = on_session_complete
        self._on_recording_started = on_recording_started
        self._popen_factory = popen_factory or subprocess.Popen
        self._beep_fn = beep_fn
        self._async_audio = async_audio
        self._staging_dir = staging_dir or (Path(tempfile.gettempdir()) / "back_porch_bridge")

        self._lock = threading.Lock()
        self._stdin_lock = threading.Lock()
        self._snap = BridgeSnapshot()
        self._proc: Any = None
        self._reader_thread: threading.Thread | None = None
        self._discard_on_exit = False
        self._ingesting = False
        self._audio_enabled = True
        self._had_error = False
        self._warned_this_run = False
        self._recording_started_notified = False
        self._recording_started_mono: float | None = None
        self._recording_started_epoch_s: float | None = None

    def _copy_snap_locked(self) -> BridgeSnapshot:
        return replace(
            self._snap,
            fullscreen_window=dict(self._snap.fullscreen_window) if self._snap.fullscreen_window else None,
            telemetry_summary=dict(self._snap.telemetry_summary) if self._snap.telemetry_summary else None,
        )

    def snapshot(self) -> BridgeSnapshot:
        with self._lock:
            return self._copy_snap_locked()

    @property
    def recording_started_mono(self) -> float | None:
        """Monotonic timestamp when PresentMon Bridge transitioned into RECORDING."""
        with self._lock:
            return self._recording_started_mono

    @property
    def recording_started_epoch_s(self) -> float | None:
        """Wall-clock UTC epoch timestamp (seconds) when PresentMon Bridge entered RECORDING."""
        with self._lock:
            return self._recording_started_epoch_s

    def is_active(self) -> bool:
        with self._lock:
            return self._ingesting or (self._proc is not None and self._snap.state not in ("IDLE", "ERROR"))

    def _emit(self, kind: str, **extra: Any) -> None:
        if self._events is not None:
            self._events.put({"source": "PM_BRIDGE", "kind": kind, **extra})

    def _play_cue(self, kind: str) -> None:
        if not self._audio_enabled:
            return
        play_audio_cue(kind, beep_fn=self._beep_fn, async_play=self._async_audio)

    def build_command(
        self,
        exe_path: Path,
        *,
        process_name: str,
        output_csv: Path,
        telemetry_json: Path,
        require_fullscreen: bool,
        wait_for_start: bool,
        auto_stop_idle_ms: int,
        poll_ms: int,
        lock_min_fps: float,
        lock_window_ms: int,
        wait_timeout_sec: int,
    ) -> list[str]:
        cmd = [
            str(exe_path),
            "--process",
            process_name,
            "--output",
            str(output_csv),
            "--telemetry-output",
            str(telemetry_json),
            "--poll-ms",
            str(max(50, min(5000, int(poll_ms)))),
            "--lock-min-fps",
            f"{max(0.0, float(lock_min_fps)):g}",
            "--lock-window-ms",
            str(max(50, int(lock_window_ms))),
        ]
        if wait_timeout_sec > 0:
            cmd.extend(["--wait-timeout-sec", str(int(wait_timeout_sec))])
        if require_fullscreen:
            cmd.append("--require-fullscreen")
        if wait_for_start:
            cmd.append("--wait-for-start")
        if auto_stop_idle_ms > 0:
            cmd.extend(["--auto-stop-idle-ms", str(int(auto_stop_idle_ms))])
        return cmd

    def start(
        self,
        case_id: int,
        *,
        exe_path: str | Path,
        process_name: str,
        require_fullscreen: bool | None = None,
        wait_for_start: bool = False,
        auto_stop_idle_ms: int | None = None,
        poll_ms: int = 250,
        lock_min_fps: float = 20.0,
        lock_window_ms: int = 1000,
        wait_timeout_sec: int = 0,
        audio_enabled: bool = True,
    ) -> BridgeSnapshot:
        proc_clean = (process_name or "").strip()
        if not proc_clean:
            raise ValueError("Target process name is required (e.g. LosslessScaling.exe).")

        exe = Path(exe_path)
        if self._popen_factory is subprocess.Popen:
            avail = check_bridge_availability(str(exe), query_version=False)
            if not avail["available"]:
                raise RuntimeError(avail["reason"])

        if self.is_active():
            self.stop(ingest=False, timeout_s=2.0)

        is_ls = is_lossless_scaling_process(proc_clean)
        req_fs = is_ls if require_fullscreen is None else bool(require_fullscreen)
        idle_ms = (2000 if is_ls else 0) if auto_stop_idle_ms is None else max(0, int(auto_stop_idle_ms))

        self._staging_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_csv = self._staging_dir / f"pmbridge_tc{int(case_id)}_{stamp}.csv"
        out_json = self._staging_dir / f"pmbridge_tc{int(case_id)}_{stamp}.json"

        cmd = self.build_command(
            exe,
            process_name=proc_clean,
            output_csv=out_csv,
            telemetry_json=out_json,
            require_fullscreen=req_fs,
            wait_for_start=bool(wait_for_start),
            auto_stop_idle_ms=idle_ms,
            poll_ms=poll_ms,
            lock_min_fps=lock_min_fps,
            lock_window_ms=lock_window_ms,
            wait_timeout_sec=wait_timeout_sec,
        )

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "bufsize": 1,
        }
        if _CREATE_NO_WINDOW:
            popen_kwargs["creationflags"] = _CREATE_NO_WINDOW

        proc = self._popen_factory(cmd, **popen_kwargs)

        with self._lock:
            self._proc = proc
            self._discard_on_exit = False
            self._audio_enabled = bool(audio_enabled)
            self._had_error = False
            self._warned_this_run = False
            self._recording_started_notified = False
            self._recording_started_mono = None
            self._recording_started_epoch_s = None
            self._snap = BridgeSnapshot(
                state="STARTING",
                case_id=int(case_id),
                process_name=proc_clean,
                output_csv=str(out_csv),
                telemetry_json=str(out_json),
                require_fullscreen=req_fs,
                wait_for_start=bool(wait_for_start),
                auto_stop_idle_ms=idle_ms,
            )

        t = threading.Thread(
            target=self._reader_loop,
            args=(proc, int(case_id), out_csv, out_json),
            name=f"pm-bridge-reader-{case_id}",
            daemon=True,
        )
        with self._lock:
            self._reader_thread = t
        t.start()
        self._emit("started", case_id=int(case_id), process=proc_clean)
        return self.snapshot()

    def begin_recording(self) -> bool:
        """Send 'start\\n' to an active --wait-for-start bridge so it starts recording CSV/telemetry."""
        with self._lock:
            proc = self._proc
        if proc is None:
            return False
        with self._stdin_lock:
            try:
                if proc.stdin is not None and not getattr(proc.stdin, "closed", False):
                    proc.stdin.write("start\n")
                    proc.stdin.flush()
                    return True
            except Exception:
                return False
        return False

    def stop(self, *, ingest: bool = True, timeout_s: float = 5.0) -> BridgeSnapshot:
        with self._lock:
            proc = self._proc
            reader = self._reader_thread
            if proc is None:
                if not self._ingesting:
                    return self._copy_snap_locked()
            if not ingest:
                self._discard_on_exit = True
            if self._snap.state not in ("IDLE", "ERROR"):
                self._snap.state = "STOPPING"

        if proc is not None:
            # Send clean stdin "stop\n" so pmFlushFrames() drains every buffered frame
            with self._stdin_lock:
                try:
                    if proc.stdin is not None and not getattr(proc.stdin, "closed", False):
                        proc.stdin.write("stop\n")
                        proc.stdin.flush()
                        proc.stdin.close()
                except Exception:
                    pass

            try:
                proc.wait(timeout=timeout_s)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass

        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=2.0)

        return self.snapshot()

    def shutdown(self) -> None:
        """Guarantee no orphaned presentmon-bridge.exe remains on app exit or cancel."""
        try:
            self.stop(ingest=False, timeout_s=2.0)
        except Exception:
            with self._lock:
                proc = self._proc
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _handle_event_obj(self, obj: dict[str, Any]) -> None:
        ev = str(obj.get("event") or "").strip().lower()
        if not ev:
            return

        play_kind: str | None = None
        emit_kind: str | None = None
        emit_extra: dict[str, Any] = {}
        notify_rec_case_id: int | None = None

        with self._lock:
            if ev == "session_open":
                self._snap.api_version = obj.get("api_version")
                self._snap.gpu_name = obj.get("gpu")
                emit_kind = "session_open"
            elif ev == "waiting_for_process":
                self._snap.state = "WAITING_PROCESS"
                self._snap.pid = None
                emit_kind = "waiting_for_process"
                emit_extra["process"] = obj.get("process") or self._snap.process_name
            elif ev == "waiting_for_frames":
                self._snap.state = "WAITING_FRAMES"
                if obj.get("pid") is not None:
                    self._snap.pid = int(obj["pid"])
                emit_kind = "waiting_for_frames"
                emit_extra["pid"] = self._snap.pid
            elif ev == "locked":
                self._snap.state = "LOCKED" if self._snap.wait_for_start else "RECORDING"
                if obj.get("pid") is not None:
                    self._snap.pid = int(obj["pid"])
                self._snap.swapchain = obj.get("swapchain")
                self._snap.lock_fps = float(obj["lock_fps"]) if obj.get("lock_fps") is not None else None
                fs_win = obj.get("fullscreen_window")
                self._snap.fullscreen_window = dict(fs_win) if isinstance(fs_win, dict) else None
                self._snap.frames = int(obj.get("frames") or 0)
                play_kind = "locked" if self._snap.wait_for_start else "recording_started"
                if not self._snap.wait_for_start and not self._recording_started_notified:
                    self._recording_started_notified = True
                    self._recording_started_mono = time.monotonic()
                    self._recording_started_epoch_s = time.time()
                    notify_rec_case_id = self._snap.case_id
                emit_kind = "locked"
                emit_extra.update(
                    {
                        "pid": self._snap.pid,
                        "swapchain": self._snap.swapchain,
                        "lock_fps": self._snap.lock_fps,
                        "fullscreen_window": self._snap.fullscreen_window,
                        "wait_for_start": self._snap.wait_for_start,
                    }
                )
            elif ev == "recording_started":
                self._snap.state = "RECORDING"
                play_kind = "recording_started"
                if not self._recording_started_notified:
                    self._recording_started_notified = True
                    self._recording_started_mono = time.monotonic()
                    self._recording_started_epoch_s = time.time()
                    notify_rec_case_id = self._snap.case_id
                emit_kind = "recording_started"
            elif ev == "recording":
                self._snap.state = "RECORDING"
                if not self._recording_started_notified:
                    self._recording_started_notified = True
                    self._recording_started_mono = time.monotonic()
                    self._recording_started_epoch_s = time.time()
                    notify_rec_case_id = self._snap.case_id
                self._snap.frames = int(obj.get("frames") or self._snap.frames)
                for key in ("gpu_power_w", "gpu_load_pct", "gpu_temp_c", "gpu_clock_mhz", "vram_used_mb", "cpu_load_pct"):
                    if obj.get(key) is not None:
                        setattr(self._snap, key, float(obj[key]))
                emit_kind = "recording"
                emit_extra["frames"] = self._snap.frames
            elif ev == "stopped":
                self._snap.frames = int(obj.get("frames") or self._snap.frames)
                self._snap.stop_reason = str(obj.get("stop_reason") or "stdin")
                if isinstance(obj.get("telemetry_summary"), dict):
                    self._snap.telemetry_summary = dict(obj["telemetry_summary"])
                    if obj["telemetry_summary"].get("avg_gpu_clock_mhz") is not None:
                        self._snap.gpu_clock_mhz = float(obj["telemetry_summary"]["avg_gpu_clock_mhz"])
                if obj.get("output"):
                    self._snap.output_csv = str(obj["output"])
                emit_kind = "stopped_event"
                emit_extra["stop_reason"] = self._snap.stop_reason
                emit_extra["frames"] = self._snap.frames
            elif ev == "error":
                msg = str(obj.get("message") or obj.get("code") or "Unknown bridge error")
                self._snap.last_error = msg
                self._snap.state = "ERROR"
                self._had_error = True
                self._warned_this_run = True
                play_kind = "warn"
                emit_kind = "error"
                emit_extra["code"] = obj.get("code")
                emit_extra["message"] = msg

        if play_kind:
            self._play_cue(play_kind)
        if notify_rec_case_id is not None and self._on_recording_started is not None:
            try:
                self._on_recording_started(int(notify_rec_case_id))
            except Exception:
                pass
        if emit_kind:
            self._emit(emit_kind, **emit_extra)

    def _reader_loop(self, proc: Any, case_id: int, out_csv: Path, out_json: Path) -> None:
        # Continuously drain stderr on a small daemon thread so Windows' 4KB pipe buffer never deadlocks
        stderr_chunks: list[str] = []
        stderr_thread: threading.Thread | None = None
        if getattr(proc, "stderr", None) is not None:
            def _drain_stderr() -> None:
                total = 0
                try:
                    while True:
                        chunk = proc.stderr.read(2048)
                        if not chunk:
                            break
                        s = str(chunk)
                        if total < 8192:
                            stderr_chunks.append(s)
                            total += len(s)
                except Exception:
                    pass

            stderr_thread = threading.Thread(
                target=_drain_stderr,
                name=f"pm-bridge-stderr-{case_id}",
                daemon=True,
            )
            stderr_thread.start()

        try:
            stdout = proc.stdout
            if stdout is not None:
                for raw_line in stdout:
                    line = str(raw_line).strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        self._handle_event_obj(obj)
        except Exception as exc:
            with self._lock:
                self._snap.last_error = f"Bridge stdout reader error: {exc}"
                self._snap.state = "ERROR"
                self._had_error = True
                self._warned_this_run = True
            self._play_cue("warn")
            self._emit("error", message=f"Bridge stdout reader error: {exc}")
        finally:
            try:
                rc = proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                rc = -1

            if stderr_thread is not None and stderr_thread.is_alive():
                stderr_thread.join(timeout=1.0)
            stderr_txt = "".join(stderr_chunks).strip()

            for pipe in (getattr(proc, "stdin", None), getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
                if pipe is not None:
                    try:
                        if not getattr(pipe, "closed", False):
                            pipe.close()
                    except Exception:
                        pass

            with self._lock:
                discard = self._discard_on_exit
                had_error = self._had_error
                already_warned = self._warned_this_run
                if rc not in (0, None) and not had_error and not discard:
                    self._snap.last_error = stderr_txt or f"presentmon-bridge exited with code {rc}"
                    had_error = True
                # Keep state as STOPPING and _ingesting=True while _on_session_complete ingests CSV
                self._ingesting = True
                if self._snap.state not in ("ERROR",):
                    self._snap.state = "STOPPING"
                final_snap = self._copy_snap_locked()

            stop_reason = final_snap.stop_reason or ("aborted" if discard else "unknown")
            early_stop = stop_reason in EARLY_STOP_REASONS
            zero_frames = (final_snap.frames <= 0) and (not discard)
            if (not discard) and (had_error or early_stop or zero_frames):
                if not already_warned:
                    self._play_cue("warn")
            elif (not discard) and (final_snap.frames > 0):
                self._play_cue("stopped")

            elapsed_s = (
                max(0.0, time.monotonic() - self._recording_started_mono)
                if self._recording_started_mono is not None
                else None
            )
            result = {
                "case_id": case_id,
                "process_name": final_snap.process_name,
                "pid": final_snap.pid,
                "swapchain": final_snap.swapchain,
                "frames": final_snap.frames,
                "duration_s": elapsed_s,
                "recording_started_mono": self._recording_started_mono,
                "recording_started_epoch_s": self._recording_started_epoch_s,
                "stop_reason": stop_reason,
                "early_stop": early_stop,
                "returncode": rc,
                "discarded": discard,
                "had_error": had_error,
                "last_error": final_snap.last_error,
                "output_csv": Path(final_snap.output_csv) if final_snap.output_csv else out_csv,
                "telemetry_json": Path(final_snap.telemetry_json) if final_snap.telemetry_json else out_json,
                "telemetry_summary": final_snap.telemetry_summary,
            }

            try:
                if self._on_session_complete is not None:
                    self._on_session_complete(result)
            finally:
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                        self._snap.state = "ERROR" if had_error else "IDLE"
                    self._ingesting = False
                self._emit(
                    "finished",
                    case_id=case_id,
                    frames=final_snap.frames,
                    stop_reason=stop_reason,
                    early_stop=early_stop,
                    discarded=discard,
                )
                for p in (result["output_csv"], result["telemetry_json"]):
                    try:
                        if isinstance(p, Path) and p.exists():
                            p.unlink()
                    except OSError:
                        pass
