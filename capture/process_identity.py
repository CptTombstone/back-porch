from __future__ import annotations

import ctypes
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import sys
from typing import Any

try:
    import psutil as _psutil  # type: ignore[import-not-found]
except ImportError:
    _psutil = None


KNOWN_SCALER_EXES: frozenset[str] = frozenset(
    {
        "losslessscaling.exe",
        "lsfg.exe",
    }
)

# Non-game shell, browser, capture, and utility executables ignored during automatic fallback game detection
_IGNORED_AUTO_GAME_EXES: frozenset[str] = frozenset(
    {
        "applicationframehost.exe",
        "capframex.exe",
        "chrome.exe",
        "cmd.exe",
        "code.exe",
        "conhost.exe",
        "csrss.exe",
        "discord.exe",
        "dwm.exe",
        "explorer.exe",
        "firefox.exe",
        "idle",
        "lockapp.exe",
        "losslessscaling.exe",
        "lsfg.exe",
        "msedge.exe",
        "msedgewebview2.exe",
        "notepad.exe",
        "nvcontainer.exe",
        "nvidia overlay.exe",
        "nvidia share.exe",
        "obs64.exe",
        "openconsole.exe",
        "osltt.exe",
        "powershell.exe",
        "presentmon.exe",
        "presentmon-bridge.exe",
        "presentmonservice.exe",
        "pwsh.exe",
        "python.exe",
        "pythonw.exe",
        "rtss.exe",
        "rtsshooksloader64.exe",
        "searchhost.exe",
        "shellexperiencehost.exe",
        "startmenuexperiencehost.exe",
        "steam.exe",
        "steamwebhelper.exe",
        "system",
        "systemsettings.exe",
        "taskmgr.exe",
        "textinputhost.exe",
        "windowsterminal.exe",
    }
)

_WINDOWS_EPOCH_DIFF_100NS = 116_444_736_000_000_000
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TH32CS_SNAPPROCESS = 0x00000002


def build_session_key(exe: str, pid: int, start_time_ms: int) -> str:
    """Build deterministic composite process session fingerprint: '{exe_lower}:{pid}:{start_time_ms}'."""
    exe_clean = Path(str(exe).strip()).name.lower()
    return f"{exe_clean}:{int(pid)}:{int(start_time_ms)}"


def format_start_time_local(start_time_ms: int | None) -> str:
    """Format UTC epoch milliseconds as local HH:MM:SS for UI tooltips and dialogs."""
    if start_time_ms is None:
        return "unknown"
    try:
        return datetime.fromtimestamp(float(start_time_ms) / 1000.0).strftime("%H:%M:%S")
    except (OSError, OverflowError, ValueError):
        return "unknown"


def is_scaler_wrapper_exe(exe_name: str | None) -> bool:
    """Return True if exe_name corresponds to a known external scaler/frame-gen wrapper (e.g. LosslessScaling.exe)."""
    clean = Path(str(exe_name or "").strip()).name.lower()
    if not clean:
        return False
    return clean in KNOWN_SCALER_EXES or "losslessscaling" in clean


def normalize_exe_name(exe_name: str | None) -> str:
    """Normalize an executable input ('Cyberpunk2077' or 'C:\\...\\Cyberpunk2077.exe') to lowercase basename."""
    raw = str(exe_name or "").strip()
    if not raw:
        return ""
    name = Path(raw).name.strip().lower()
    if name and not name.endswith(".exe"):
        name = f"{name}.exe"
    return name


def _alnum_compact(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _alnum_tokens(text: str | None) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) >= 2]


@dataclass(frozen=True)
class ProcessIdentity:
    exe: str
    pid: int
    start_time_ms: int
    session_key: str

    @classmethod
    def create(cls, exe: str, pid: int, start_time_ms: int) -> ProcessIdentity:
        exe_clean = Path(str(exe).strip()).name
        pid_i = int(pid)
        start_i = int(start_time_ms)
        return cls(
            exe=exe_clean,
            pid=pid_i,
            start_time_ms=start_i,
            session_key=build_session_key(exe_clean, pid_i, start_i),
        )

    @property
    def start_time_str(self) -> str:
        return format_start_time_local(self.start_time_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "exe": self.exe,
            "pid": self.pid,
            "start_time_ms": self.start_time_ms,
            "session_key": self.session_key,
            "start_time_str": self.start_time_str,
        }


@dataclass(frozen=True)
class CaptureProcessSnapshot:
    game: ProcessIdentity | None = None
    scaler: ProcessIdentity | None = None

    def is_empty(self) -> bool:
        return self.game is None and self.scaler is None

    def to_db_fields(self) -> dict[str, Any]:
        return {
            "game_exe": self.game.exe if self.game else None,
            "game_pid": self.game.pid if self.game else None,
            "game_start_time_ms": self.game.start_time_ms if self.game else None,
            "game_session_key": self.game.session_key if self.game else None,
            "scaler_exe": self.scaler.exe if self.scaler else None,
            "scaler_pid": self.scaler.pid if self.scaler else None,
            "scaler_start_time_ms": self.scaler.start_time_ms if self.scaler else None,
            "scaler_session_key": self.scaler.session_key if self.scaler else None,
        }

    def merge_with(self, newer: CaptureProcessSnapshot | None) -> CaptureProcessSnapshot:
        """Merge a newer snapshot onto this one, preferring newer non-None identities."""
        if newer is None:
            return self
        return CaptureProcessSnapshot(
            game=newer.game if newer.game is not None else self.game,
            scaler=newer.scaler if newer.scaler is not None else self.scaler,
        )


# ---------------------------------------------------------------------------
# Win32 ctypes helpers (zero external dependency fallback when psutil absent)
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    from ctypes import wintypes

    class _FILETIME(ctypes.Structure):
        _fields_ = [
            ("dwLowDateTime", wintypes.DWORD),
            ("dwHighDateTime", wintypes.DWORD),
        ]

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _user32 = ctypes.WinDLL("user32", use_last_error=True)

    _kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _kernel32.OpenProcess.restype = wintypes.HANDLE

    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel32.CloseHandle.restype = wintypes.BOOL

    _kernel32.QueryFullProcessImageNameW.argtypes = (
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    )
    _kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL

    _kernel32.GetProcessTimes.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
    )
    _kernel32.GetProcessTimes.restype = wintypes.BOOL

    _kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE

    _kernel32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
    _kernel32.Process32FirstW.restype = wintypes.BOOL

    _kernel32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
    _kernel32.Process32NextW.restype = wintypes.BOOL

    _user32.GetForegroundWindow.argtypes = ()
    _user32.GetForegroundWindow.restype = wintypes.HWND

    _user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    _user32.IsWindowVisible.argtypes = (wintypes.HWND,)
    _user32.IsWindowVisible.restype = wintypes.BOOL

    _user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(_RECT))
    _user32.GetWindowRect.restype = wintypes.BOOL

    _WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _user32.EnumWindows.argtypes = (_WNDENUMPROC, wintypes.LPARAM)
    _user32.EnumWindows.restype = wintypes.BOOL

    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
else:  # pragma: no cover - non-Windows stub
    _kernel32 = None
    _user32 = None
    _INVALID_HANDLE_VALUE = -1


def _win32_get_process_identity(pid: int) -> ProcessIdentity | None:
    if sys.platform != "win32" or _kernel32 is None or pid <= 0:
        return None
    handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle or handle == _INVALID_HANDLE_VALUE:
        return None
    try:
        buf_size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(buf_size.value)
        if not _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_size)):
            return None
        full_path = buf.value
        exe_name = Path(full_path).name if full_path else ""
        if not exe_name:
            return None

        creation = _FILETIME()
        exit_t = _FILETIME()
        kernel_t = _FILETIME()
        user_t = _FILETIME()
        if not _kernel32.GetProcessTimes(
            handle,
            ctypes.byref(creation),
            ctypes.byref(exit_t),
            ctypes.byref(kernel_t),
            ctypes.byref(user_t),
        ):
            return None
        ft_100ns = (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
        if ft_100ns <= _WINDOWS_EPOCH_DIFF_100NS:
            return None
        start_time_ms = (ft_100ns - _WINDOWS_EPOCH_DIFF_100NS) // 10_000
        return ProcessIdentity.create(exe_name, int(pid), int(start_time_ms))
    except Exception:
        return None
    finally:
        try:
            _kernel32.CloseHandle(handle)
        except Exception:
            pass


def _win32_enumerate_pid_exe_pairs() -> list[tuple[int, str]]:
    if sys.platform != "win32" or _kernel32 is None:
        return []
    snap = _kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snap or snap == _INVALID_HANDLE_VALUE:
        return []
    results: list[tuple[int, str]] = []
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = _kernel32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            pid = int(entry.th32ProcessID)
            exe = str(entry.szExeFile or "").strip()
            if pid > 0 and exe:
                results.append((pid, exe))
            ok = _kernel32.Process32NextW(snap, ctypes.byref(entry))
    except Exception:
        pass
    finally:
        try:
            _kernel32.CloseHandle(snap)
        except Exception:
            pass
    return results


def _win32_visible_window_areas_by_pid() -> tuple[int | None, dict[int, int]]:
    """Return (foreground_pid, {pid: max_visible_window_area_px}) on Windows."""
    if sys.platform != "win32" or _user32 is None:
        return None, {}
    fg_pid: int | None = None
    try:
        fg_hwnd = _user32.GetForegroundWindow()
        if fg_hwnd:
            pid_val = wintypes.DWORD(0)
            _user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(pid_val))
            if pid_val.value > 0:
                fg_pid = int(pid_val.value)
    except Exception:
        fg_pid = None

    areas: dict[int, int] = {}
    try:
        def _cb(hwnd: Any, _lparam: Any) -> bool:
            try:
                if not _user32.IsWindowVisible(hwnd):
                    return True
                rect = _RECT()
                if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                    return True
                w = int(rect.right) - int(rect.left)
                h = int(rect.bottom) - int(rect.top)
                if w < 200 or h < 150:
                    return True
                pid_val = wintypes.DWORD(0)
                _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
                p = int(pid_val.value)
                if p > 0:
                    area = w * h
                    if area > areas.get(p, 0):
                        areas[p] = area
            except Exception:
                pass
            return True

        _user32.EnumWindows(_WNDENUMPROC(_cb), 0)
    except Exception:
        pass
    return fg_pid, areas


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_process_identity(pid: int) -> ProcessIdentity | None:
    """Resolve composite (exe, pid, start_time_ms, session_key) for a live PID without raising on AccessDenied/exit."""
    try:
        pid_i = int(pid)
    except (TypeError, ValueError):
        return None
    if pid_i <= 0:
        return None

    if _psutil is not None:
        try:
            proc = _psutil.Process(pid_i)
            exe_name = proc.name()
            create_s = proc.create_time()
            if exe_name and create_s and create_s > 0:
                return ProcessIdentity.create(exe_name, pid_i, int(round(float(create_s) * 1000.0)))
        except Exception:
            pass

    return _win32_get_process_identity(pid_i)


def list_running_processes(*, exe_filter_lower: set[str] | None = None) -> list[ProcessIdentity]:
    """List live OS processes with composite fingerprints, optionally filtered to specific lowercase exe names."""
    out: list[ProcessIdentity] = []
    if _psutil is not None:
        try:
            for proc in _psutil.process_iter(["pid", "name", "create_time"]):
                try:
                    info = proc.info
                    pid_i = int(info.get("pid") or 0)
                    exe_name = str(info.get("name") or "").strip()
                    create_s = info.get("create_time")
                    if pid_i <= 0 or not exe_name or not create_s or float(create_s) <= 0:
                        continue
                    if exe_filter_lower is not None and exe_name.lower() not in exe_filter_lower:
                        continue
                    out.append(ProcessIdentity.create(exe_name, pid_i, int(round(float(create_s) * 1000.0))))
                except Exception:
                    continue
            return out
        except Exception:
            pass

    for pid_i, exe_name in _win32_enumerate_pid_exe_pairs():
        if exe_filter_lower is not None and exe_name.lower() not in exe_filter_lower:
            continue
        ident = _win32_get_process_identity(pid_i)
        if ident is not None:
            out.append(ident)
    return out


def _score_hint_match(exe_name: str, app_hint: str) -> int:
    """Return a positive fuzzy-match score between an executable name and an app title/hint, or 0 if no match."""
    stem = Path(exe_name).stem.lower()
    if not stem:
        return 0
    stem_compact = _alnum_compact(stem)
    hint_compact = _alnum_compact(app_hint)
    if not stem_compact or not hint_compact:
        return 0
    if stem_compact == hint_compact:
        return 100
    if len(hint_compact) >= 4 and (hint_compact in stem_compact or stem_compact in hint_compact):
        return 80

    hint_tokens = _alnum_tokens(app_hint)
    if not hint_tokens:
        return 0
    matched = [tok for tok in hint_tokens if tok in stem_compact]
    if not matched:
        return 0
    if len(matched) == len(hint_tokens):
        return 75
    # Require at least one substantial token (>= 4 chars) to avoid noisy short matches like "2" or "hd"
    if any(len(tok) >= 4 for tok in matched):
        return 40 + 10 * len(matched)
    return 0


def _pick_best_process(
    candidates: list[ProcessIdentity],
    fg_pid: int | None,
    win_areas: dict[int, int],
) -> ProcessIdentity | None:
    if not candidates:
        return None

    def _rank(p: ProcessIdentity) -> tuple[int, int, int]:
        return (
            1 if (fg_pid is not None and p.pid == fg_pid) else 0,
            win_areas.get(p.pid, 0),
            p.start_time_ms,
        )

    return max(candidates, key=_rank)


def list_candidate_game_processes() -> list[ProcessIdentity]:
    """Return currently running windowed non-system/non-wrapper processes for UI auto-detect pickers."""
    fg_pid, win_areas = _win32_visible_window_areas_by_pid()
    windowed_pids = set(win_areas.keys())
    if fg_pid is not None:
        windowed_pids.add(fg_pid)

    seen_exes: dict[str, tuple[tuple[int, int, int], ProcessIdentity]] = {}
    if windowed_pids:
        for pid_i in windowed_pids:
            ident = get_process_identity(pid_i)
            if ident is None:
                continue
            low = ident.exe.lower()
            if is_scaler_wrapper_exe(low) or low in _IGNORED_AUTO_GAME_EXES:
                continue
            rank = (
                1 if (fg_pid is not None and ident.pid == fg_pid) else 0,
                win_areas.get(ident.pid, 0),
                ident.start_time_ms,
            )
            prev = seen_exes.get(low)
            if prev is None or rank > prev[0]:
                seen_exes[low] = (rank, ident)
    else:
        for ident in list_running_processes():
            low = ident.exe.lower()
            if is_scaler_wrapper_exe(low) or low in _IGNORED_AUTO_GAME_EXES:
                continue
            rank = (0, 0, ident.start_time_ms)
            prev = seen_exes.get(low)
            if prev is None or rank > prev[0]:
                seen_exes[low] = (rank, ident)

    ordered = sorted(seen_exes.values(), key=lambda x: x[0], reverse=True)
    return [ident for _, ident in ordered]


def _find_running_scaler(
    fg_pid: int | None,
    win_areas: dict[int, int],
    all_procs: list[ProcessIdentity] | None = None,
) -> ProcessIdentity | None:
    procs = all_procs if all_procs is not None else list_running_processes(exe_filter_lower=set(KNOWN_SCALER_EXES))
    scalers = [p for p in procs if is_scaler_wrapper_exe(p.exe)]
    return _pick_best_process(scalers, fg_pid, win_areas)


def resolve_capture_processes(
    presentmon_pid: int | None = None,
    target_game_exe: str | None = None,
    app_hint: str | None = None,
) -> CaptureProcessSnapshot:
    """
    Resolve active game and scaler/wrapper process identities cleanly without false positives.

    - Recognizes known wrapper/scaler executables (e.g. LosslessScaling.exe) and stores them under `scaler`.
    - When `presentmon_pid` points to a scaler wrapper (or is absent), searches active processes for the
      underlying game: exact `target_game_exe` match -> fuzzy `app_hint` match -> active fullscreen/windowed
      non-wrapper non-browser process (only when `target_game_exe` was not explicitly constrained).
    - When `presentmon_pid` points directly to the game, records it under `game` and also detects any running
      scaler wrapper under `scaler` for diagnostics.
    """
    fg_pid, win_areas = _win32_visible_window_areas_by_pid()
    pm_ident = get_process_identity(presentmon_pid) if presentmon_pid is not None else None

    game_ident: ProcessIdentity | None = None
    scaler_ident: ProcessIdentity | None = None

    if pm_ident is not None:
        if is_scaler_wrapper_exe(pm_ident.exe):
            scaler_ident = pm_ident
        else:
            game_ident = pm_ident

    norm_target = normalize_exe_name(target_game_exe)
    if norm_target and is_scaler_wrapper_exe(norm_target):
        norm_target = ""

    # If game is already known directly from PresentMon, just check for a running scaler wrapper.
    if game_ident is not None:
        if scaler_ident is None:
            scaler_ident = _find_running_scaler(fg_pid, win_areas)
        return CaptureProcessSnapshot(game=game_ident, scaler=scaler_ident)

    # Otherwise search live processes for the game (and scaler if not yet found)
    all_procs: list[ProcessIdentity] | None = None

    # 1. Exact match on target_game_exe (fast filtered lookup first)
    if norm_target:
        exact_matches = [
            p for p in list_running_processes(exe_filter_lower={norm_target})
            if p.exe.lower() == norm_target and not is_scaler_wrapper_exe(p.exe)
        ]
        game_ident = _pick_best_process(exact_matches, fg_pid, win_areas)
        if scaler_ident is None:
            scaler_ident = _find_running_scaler(fg_pid, win_areas)
        # When user explicitly pinned target_game_exe, do NOT misidentify an unrelated desktop window if game is closed.
        return CaptureProcessSnapshot(game=game_ident, scaler=scaler_ident)

    all_procs = list_running_processes()
    if scaler_ident is None:
        scaler_ident = _find_running_scaler(fg_pid, win_areas, all_procs=all_procs)

    non_wrapper_procs = [
        p for p in all_procs
        if not is_scaler_wrapper_exe(p.exe) and p.exe.lower() not in _IGNORED_AUTO_GAME_EXES
    ]

    # 2. Fuzzy match on app_hint (e.g. 'Cyberpunk 2077' -> 'Cyberpunk2077.exe')
    clean_hint = str(app_hint or "").strip()
    if clean_hint:
        scored: list[tuple[int, ProcessIdentity]] = []
        for proc in non_wrapper_procs:
            sc = _score_hint_match(proc.exe, clean_hint)
            if sc > 0:
                scored.append((sc, proc))
        if scored:
            max_sc = max(sc for sc, _ in scored)
            top = [p for sc, p in scored if sc == max_sc]
            game_ident = _pick_best_process(top, fg_pid, win_areas)

    # 3. Fallback: active foreground non-wrapper process or largest visible/fullscreen non-wrapper window
    if game_ident is None:
        windowed = [
            p for p in non_wrapper_procs
            if (fg_pid is not None and p.pid == fg_pid) or win_areas.get(p.pid, 0) >= 640 * 400
        ]
        game_ident = _pick_best_process(windowed, fg_pid, win_areas)

    return CaptureProcessSnapshot(game=game_ident, scaler=scaler_ident)
