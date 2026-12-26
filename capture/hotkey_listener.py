"""Zero-overhead Win32 global hotkey listener (RegisterHotKey + RIDEV_INPUTSINK Raw Input fallback).

Design invariants:
- Never uses WH_KEYBOARD_LL (zero synchronous per-keystroke hook latency during gameplay).
- Primary backend: Win32 ``RegisterHotKey`` with ``MOD_NOREPEAT`` on a dedicated daemon message-loop thread.
- Automatic fallback: If ``RegisterHotKey`` fails (e.g. ``ERROR_HOTKEY_ALREADY_REGISTERED`` because
  PresentMon / CapFrameX already claimed the combo), creates a hidden ``HWND_MESSAGE`` window and
  listens via Raw Input (``RIDEV_INPUTSINK``), strictly dropping software-injected events where
  ``raw.header.hDevice == 0``.
- Built-in debounce (default 400 ms) and pause/resume guards prevent self-trigger loops when
  Back Porch itself invokes ``SendInput`` or while editing hotkey settings.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import logging
import sys
import threading
import time
from typing import Any, Callable

from capture.hotkey import parse_hotkey

logger = logging.getLogger(__name__)

# Win32 Hotkey modifier flags
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

# Win32 Message & Raw Input constants
WM_QUIT = 0x0012
WM_INPUT = 0x00FF
WM_HOTKEY = 0x0312

ERROR_HOTKEY_ALREADY_REGISTERED = 1409
HWND_MESSAGE = ctypes.c_void_p(-3)
HID_USAGE_PAGE_GENERIC = 0x01
HID_USAGE_GENERIC_KEYBOARD = 0x06
RIDEV_INPUTSINK = 0x00000100
RIDEV_REMOVE = 0x00000001
RID_INPUT = 0x10000003
RIM_TYPEKEYBOARD = 1
RI_KEY_BREAK = 0x0001
RI_KEY_E0 = 0x0002
PM_NOREMOVE = 0x0000

_HOTKEY_ID = 0x4C4C  # 'LL'
_DEFAULT_DEBOUNCE_MS = 400

_VK_TO_MOD_BIT: dict[int, int] = {
    0x10: MOD_SHIFT,    # VK_SHIFT
    0xA0: MOD_SHIFT,    # VK_LSHIFT
    0xA1: MOD_SHIFT,    # VK_RSHIFT
    0x11: MOD_CONTROL,  # VK_CONTROL
    0xA2: MOD_CONTROL,  # VK_LCONTROL
    0xA3: MOD_CONTROL,  # VK_RCONTROL
    0x12: MOD_ALT,      # VK_MENU
    0xA4: MOD_ALT,      # VK_LMENU
    0xA5: MOD_ALT,      # VK_RMENU
    0x5B: MOD_WIN,      # VK_LWIN
    0x5C: MOD_WIN,      # VK_RWIN
}

_UIPI_NOTE = "Note: if a game runs elevated as Administrator while Back Porch is non-elevated, Windows UIPI may block global hotkeys."


@dataclass(frozen=True)
class HotkeySpec:
    combo: str
    modifiers: int
    register_modifiers: int
    vk: int
    modifier_vks: tuple[int, ...]


@dataclass(frozen=True)
class HotkeyListenerStatus:
    active: bool = False
    paused: bool = False
    combo: str = ""
    backend_mode: str = "inactive"  # "register_hotkey" | "raw_input_fallback" | "inactive" | "error"
    status_detail: str = "Inactive"
    last_error: str | None = None


def parse_hotkey_spec(combo: str) -> HotkeySpec:
    """Parse a human-readable hotkey combo (e.g. 'Shift+PageDown', 'F10') into Win32 flags + VK."""
    mod_vks, main_vk = parse_hotkey(combo)
    mod_bits = 0
    for mv in mod_vks:
        bit = _VK_TO_MOD_BIT.get(int(mv), 0)
        mod_bits |= bit
    clean_combo = (combo or "").strip()
    return HotkeySpec(
        combo=clean_combo,
        modifiers=mod_bits,
        register_modifiers=mod_bits | MOD_NOREPEAT,
        vk=int(main_vk),
        modifier_vks=tuple(int(m) for m in mod_vks),
    )


# ---------------------------------------------------------------------------
# Win32 ctypes structures for Raw Input & message-only window
# ---------------------------------------------------------------------------

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32
_LONG_PTR = ctypes.c_int64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_int32
_WNDPROC = ctypes.WINFUNCTYPE(_LONG_PTR, ctypes.c_void_p, ctypes.c_uint, _ULONG_PTR, _LONG_PTR) if sys.platform == "win32" else None


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint),
        ("style", ctypes.c_uint),
        ("lpfnWndProc", ctypes.c_void_p),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", ctypes.c_void_p),
        ("hIcon", ctypes.c_void_p),
        ("hCursor", ctypes.c_void_p),
        ("hbrBackground", ctypes.c_void_p),
        ("lpszMenuName", ctypes.c_wchar_p),
        ("lpszClassName", ctypes.c_wchar_p),
        ("hIconSm", ctypes.c_void_p),
    ]


class _RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [
        ("usUsagePage", ctypes.c_uint16),
        ("usUsage", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("hwndTarget", ctypes.c_void_p),
    ]


class _RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [
        ("dwType", ctypes.c_uint32),
        ("dwSize", ctypes.c_uint32),
        ("hDevice", ctypes.c_void_p),
        ("wParam", _ULONG_PTR),
    ]


class _RAWKEYBOARD(ctypes.Structure):
    _fields_ = [
        ("MakeCode", ctypes.c_uint16),
        ("Flags", ctypes.c_uint16),
        ("Reserved", ctypes.c_uint16),
        ("VKey", ctypes.c_uint16),
        ("Message", ctypes.c_uint32),
        ("ExtraInformation", ctypes.c_uint32),
    ]


class _RAWINPUT_KB(ctypes.Structure):
    _fields_ = [
        ("header", _RAWINPUTHEADER),
        ("keyboard", _RAWKEYBOARD),
    ]


class _Win32Api:
    """Thin Win32 wrapper over user32/kernel32 so unit tests can inject deterministic fakes."""

    def __init__(self) -> None:
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._configure_signatures()

    def _configure_signatures(self) -> None:
        u = self.user32
        k = self.kernel32
        k.GetCurrentThreadId.argtypes = ()
        k.GetCurrentThreadId.restype = ctypes.c_uint32
        k.GetModuleHandleW.argtypes = (ctypes.c_wchar_p,)
        k.GetModuleHandleW.restype = ctypes.c_void_p

        u.RegisterHotKey.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint)
        u.RegisterHotKey.restype = ctypes.c_int
        u.UnregisterHotKey.argtypes = (ctypes.c_void_p, ctypes.c_int)
        u.UnregisterHotKey.restype = ctypes.c_int
        u.PeekMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)
        u.PeekMessageW.restype = ctypes.c_int
        u.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint)
        u.GetMessageW.restype = ctypes.c_int
        u.TranslateMessage.argtypes = (ctypes.POINTER(wintypes.MSG),)
        u.TranslateMessage.restype = ctypes.c_int
        u.DispatchMessageW.argtypes = (ctypes.POINTER(wintypes.MSG),)
        u.DispatchMessageW.restype = _LONG_PTR
        u.PostThreadMessageW.argtypes = (ctypes.c_uint32, ctypes.c_uint, _ULONG_PTR, _LONG_PTR)
        u.PostThreadMessageW.restype = ctypes.c_int
        u.DefWindowProcW.argtypes = (ctypes.c_void_p, ctypes.c_uint, _ULONG_PTR, _LONG_PTR)
        u.DefWindowProcW.restype = _LONG_PTR
        u.RegisterClassExW.argtypes = (ctypes.POINTER(_WNDCLASSEXW),)
        u.RegisterClassExW.restype = ctypes.c_uint16
        u.UnregisterClassW.argtypes = (ctypes.c_wchar_p, ctypes.c_void_p)
        u.UnregisterClassW.restype = ctypes.c_int
        u.CreateWindowExW.argtypes = (
            ctypes.c_uint32,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        u.CreateWindowExW.restype = ctypes.c_void_p
        u.DestroyWindow.argtypes = (ctypes.c_void_p,)
        u.DestroyWindow.restype = ctypes.c_int
        u.RegisterRawInputDevices.argtypes = (ctypes.POINTER(_RAWINPUTDEVICE), ctypes.c_uint, ctypes.c_uint)
        u.RegisterRawInputDevices.restype = ctypes.c_int
        u.GetRawInputData.argtypes = (
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.c_uint,
        )
        u.GetRawInputData.restype = ctypes.c_uint
        u.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        u.GetAsyncKeyState.restype = ctypes.c_short

    def get_last_error(self) -> int:
        return int(ctypes.get_last_error())

    def get_current_thread_id(self) -> int:
        return int(self.kernel32.GetCurrentThreadId())

    def ensure_message_queue(self) -> None:
        msg = wintypes.MSG()
        self.user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_NOREMOVE)

    def register_hotkey(self, hwnd: Any, hotkey_id: int, modifiers: int, vk: int) -> tuple[bool, int]:
        ctypes.set_last_error(0)
        ok = bool(self.user32.RegisterHotKey(hwnd, hotkey_id, modifiers, vk))
        return ok, (0 if ok else self.get_last_error())

    def unregister_hotkey(self, hwnd: Any, hotkey_id: int) -> None:
        try:
            self.user32.UnregisterHotKey(hwnd, hotkey_id)
        except Exception:
            pass

    def create_raw_input_window(self, wnd_proc: Any, class_name: str) -> tuple[Any, Any, int]:
        hinst = self.kernel32.GetModuleHandleW(None)
        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.lpfnWndProc = ctypes.cast(wnd_proc, ctypes.c_void_p).value
        wc.hInstance = hinst
        wc.lpszClassName = class_name
        ctypes.set_last_error(0)
        atom = self.user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            err = self.get_last_error()
            return None, hinst, err
        ctypes.set_last_error(0)
        hwnd = self.user32.CreateWindowExW(
            0,
            class_name,
            "LatencyLabRawHotkey",
            0,
            0,
            0,
            0,
            0,
            HWND_MESSAGE,
            None,
            hinst,
            None,
        )
        if not hwnd:
            err = self.get_last_error()
            try:
                self.user32.UnregisterClassW(class_name, hinst)
            except Exception:
                pass
            return None, hinst, err
        return hwnd, hinst, 0

    def register_raw_keyboard(self, hwnd: Any) -> tuple[bool, int]:
        rid = _RAWINPUTDEVICE(
            usUsagePage=HID_USAGE_PAGE_GENERIC,
            usUsage=HID_USAGE_GENERIC_KEYBOARD,
            dwFlags=RIDEV_INPUTSINK,
            hwndTarget=hwnd,
        )
        ctypes.set_last_error(0)
        ok = bool(self.user32.RegisterRawInputDevices(ctypes.byref(rid), 1, ctypes.sizeof(_RAWINPUTDEVICE)))
        return ok, (0 if ok else self.get_last_error())

    def unregister_raw_keyboard(self) -> None:
        try:
            rid = _RAWINPUTDEVICE(
                usUsagePage=HID_USAGE_PAGE_GENERIC,
                usUsage=HID_USAGE_GENERIC_KEYBOARD,
                dwFlags=RIDEV_REMOVE,
                hwndTarget=None,
            )
            self.user32.RegisterRawInputDevices(ctypes.byref(rid), 1, ctypes.sizeof(_RAWINPUTDEVICE))
        except Exception:
            pass

    def destroy_window(self, hwnd: Any, class_name: str, hinst: Any) -> None:
        if hwnd:
            try:
                self.user32.DestroyWindow(hwnd)
            except Exception:
                pass
        if class_name:
            try:
                self.user32.UnregisterClassW(class_name, hinst)
            except Exception:
                pass

    def read_raw_keyboard(self, lparam: int) -> tuple[int, int, int, int] | None:
        """Read ``(h_device, vkey, flags, make_code)`` from a ``WM_INPUT`` ``lParam`` handle, or ``None``."""
        size = ctypes.c_uint(0)
        hdr_size = ctypes.sizeof(_RAWINPUTHEADER)
        if self.user32.GetRawInputData(ctypes.c_void_p(lparam), RID_INPUT, None, ctypes.byref(size), hdr_size) != 0:
            return None
        if size.value < ctypes.sizeof(_RAWINPUT_KB):
            return None
        buf = ctypes.create_string_buffer(size.value)
        got = self.user32.GetRawInputData(ctypes.c_void_p(lparam), RID_INPUT, buf, ctypes.byref(size), hdr_size)
        if got == 0 or got == 0xFFFFFFFF:
            return None
        raw = _RAWINPUT_KB.from_buffer_copy(buf)
        if raw.header.dwType != RIM_TYPEKEYBOARD:
            return None
        h_dev = int(raw.header.hDevice or 0)
        return h_dev, int(raw.keyboard.VKey), int(raw.keyboard.Flags), int(raw.keyboard.MakeCode)

    def get_async_modifiers(self) -> int:
        """Query live Windows async key state for Shift/Ctrl/Alt/Win modifier bitmask."""
        mods = 0
        if self.user32.GetAsyncKeyState(0x10) & 0x8000:  # VK_SHIFT
            mods |= MOD_SHIFT
        if self.user32.GetAsyncKeyState(0x11) & 0x8000:  # VK_CONTROL
            mods |= MOD_CONTROL
        if self.user32.GetAsyncKeyState(0x12) & 0x8000:  # VK_MENU
            mods |= MOD_ALT
        if (self.user32.GetAsyncKeyState(0x5B) & 0x8000) or (self.user32.GetAsyncKeyState(0x5C) & 0x8000):
            mods |= MOD_WIN
        return mods

    def def_window_proc(self, hwnd: Any, msg: int, wparam: int, lparam: int) -> int:
        return int(self.user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def get_message(self) -> tuple[int, int, int, int]:
        msg = wintypes.MSG()
        ret = int(self.user32.GetMessageW(ctypes.byref(msg), None, 0, 0))
        if ret <= 0:
            return ret, WM_QUIT, 0, 0
        self.user32.TranslateMessage(ctypes.byref(msg))
        self.user32.DispatchMessageW(ctypes.byref(msg))
        return ret, int(msg.message), int(msg.wParam), int(msg.lParam)

    def post_quit(self, thread_id: int) -> bool:
        if not thread_id:
            return False
        try:
            return bool(self.user32.PostThreadMessageW(int(thread_id), WM_QUIT, 0, 0))
        except Exception:
            return False


class _SharedWin32RawInputHub:
    """Process-wide ref-counted Raw Input keyboard dispatcher for real Win32 listeners.

    Windows permits only a single Raw Input sink per process for Generic Desktop / Keyboard,
    and ``RIDEV_REMOVE`` clears it process-wide. Sharing one hidden ``HWND_MESSAGE`` window
    allows multiple ``GlobalHotkeyListener`` instances (e.g., Bridge hotkey + Overlay toggle
    hotkey) to coexist cleanly inside RIDEV_NOLEGACY games without clobbering each other.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[int, Callable[[int, int, int, int, int | None], Any]] = {}
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._stop_requested = False
        self._registered = False
        self._last_error = 0

    def subscribe(
        self,
        sub_id: int,
        callback: Callable[[int, int, int, int, int | None], Any],
        *,
        ready_timeout_s: float = 2.0,
    ) -> tuple[bool, int]:
        ready_ev: threading.Event | None = None
        with self._lock:
            self._subscribers[sub_id] = callback
            if self._thread is not None and self._thread.is_alive():
                return self._registered, self._last_error
            self._stop_requested = False
            self._registered = False
            self._last_error = 0
            ready_ev = threading.Event()
            t = threading.Thread(
                target=self._run_loop,
                args=(ready_ev,),
                name="win32-shared-raw-input",
                daemon=True,
            )
            self._thread = t
            t.start()
        if ready_ev is not None:
            ready_ev.wait(timeout=max(0.2, float(ready_timeout_s)))
        with self._lock:
            return self._registered, self._last_error

    def unsubscribe(self, sub_id: int, *, timeout_s: float = 2.0) -> None:
        thread: threading.Thread | None = None
        tid = 0
        with self._lock:
            self._subscribers.pop(sub_id, None)
            if self._subscribers:
                return
            self._stop_requested = True
            tid = self._thread_id
            thread = self._thread
        if tid:
            try:
                _Win32Api().post_quit(tid)
            except Exception:
                pass
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.2, float(timeout_s)))
        with self._lock:
            if not self._subscribers:
                self._thread = None
                self._thread_id = 0
                self._registered = False

    def _run_loop(self, ready_ev: threading.Event) -> None:
        api = _Win32Api()
        hwnd: Any = None
        hinst: Any = None
        class_name = ""
        registered_raw = False
        wnd_proc_ref: Any = None
        try:
            tid = int(api.get_current_thread_id())
            api.ensure_message_queue()
            with self._lock:
                self._thread_id = tid
                if self._stop_requested or not self._subscribers:
                    ready_ev.set()
                    return

            def _py_wnd_proc(w_hwnd: Any, msg: int, wparam: int, lparam: int) -> int:
                try:
                    if msg == WM_INPUT:
                        rec = api.read_raw_keyboard(lparam)
                        if rec is not None:
                            h_dev, vk_val, flg, mc = rec[0], rec[1], rec[2], rec[3]
                            async_mods = api.get_async_modifiers() if h_dev else None
                            with self._lock:
                                callbacks = list(self._subscribers.values())
                            for cb in callbacks:
                                try:
                                    cb(h_dev, vk_val, flg, mc, async_mods)
                                except Exception:
                                    pass
                except Exception:
                    pass
                return int(api.def_window_proc(w_hwnd, msg, wparam, lparam))

            wnd_proc_ref = _WNDPROC(_py_wnd_proc) if _WNDPROC is not None else _py_wnd_proc
            class_name = f"BackPorchSharedRawInput_{tid}_{int(time.monotonic() * 1000) & 0xFFFF}"
            hwnd, hinst, win_err = api.create_raw_input_window(wnd_proc_ref, class_name)
            raw_err = win_err
            if hwnd:
                raw_ok, raw_err = api.register_raw_keyboard(hwnd)
                if raw_ok:
                    registered_raw = True
                else:
                    api.destroy_window(hwnd, class_name, hinst)
                    hwnd = None
                    class_name = ""
            with self._lock:
                self._registered = registered_raw
                self._last_error = 0 if registered_raw else raw_err
            ready_ev.set()
            if not registered_raw:
                return

            while True:
                with self._lock:
                    if self._stop_requested or not self._subscribers:
                        break
                ret, msg_id, _wparam, _lparam = api.get_message()
                if ret <= 0 or msg_id == WM_QUIT:
                    break
        except Exception as exc:
            logger.warning("Shared Win32 Raw Input loop stopped: %s", exc)
            with self._lock:
                self._registered = False
            ready_ev.set()
        finally:
            if registered_raw:
                api.unregister_raw_keyboard()
            if hwnd or class_name:
                api.destroy_window(hwnd, class_name, hinst)
            with self._lock:
                self._thread_id = 0
                self._registered = False


_SHARED_WIN32_RAW_HUB = _SharedWin32RawInputHub()


class GlobalHotkeyListener:
    """Dedicated daemon-thread Win32 global hotkey listener with Raw Input fallback and debounce."""

    def __init__(
        self,
        on_trigger: Callable[[], None],
        *,
        debounce_ms: int = _DEFAULT_DEBOUNCE_MS,
        resume_grace_ms: int = 150,
        win32_api: Any | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._on_trigger = on_trigger
        self._debounce_s = max(0.0, float(debounce_ms) / 1000.0)
        self._resume_grace_s = max(0.0, float(resume_grace_ms) / 1000.0)
        self._api = win32_api
        self._clock = clock or time.monotonic

        self._lock = threading.Lock()
        self._spec: HotkeySpec | None = None
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._stop_requested = False
        self._backend_mode: str = "inactive"
        self._status_detail: str = "Inactive"
        self._last_error: str | None = None
        self._pause_reasons: set[str] = set()
        self._suppress_until: float = 0.0
        self._last_fire_ts: float = -1e9

        # Raw Input physical modifier tracking: (mod_bit, make_code, is_e0) -> press timestamp
        self._held_raw_mods: dict[tuple[int, int, bool], float] = {}
        self._target_key_held: bool = False
        self._target_key_down_ts: float = -1e9

    def status(self) -> HotkeyListenerStatus:
        with self._lock:
            is_paused = bool(self._pause_reasons)
            active = self._backend_mode in ("register_hotkey", "raw_input_fallback")
            combo = self._spec.combo if self._spec is not None else ""
            detail = self._status_detail
            if active and is_paused:
                detail = f"Paused ({', '.join(sorted(self._pause_reasons))})"
            return HotkeyListenerStatus(
                active=active,
                paused=is_paused,
                combo=combo,
                backend_mode=self._backend_mode,
                status_detail=detail,
                last_error=self._last_error,
            )

    @property
    def backend_mode(self) -> str:
        with self._lock:
            return self._backend_mode

    @property
    def status_detail(self) -> str:
        with self._lock:
            return self._status_detail

    def pause(self, reason: str = "manual") -> None:
        with self._lock:
            self._pause_reasons.add(str(reason or "manual"))

    def resume(self, reason: str = "manual", *, grace_ms: int | None = None) -> None:
        grace_s = self._resume_grace_s if grace_ms is None else max(0.0, float(grace_ms) / 1000.0)
        now = self._clock()
        with self._lock:
            self._pause_reasons.discard(str(reason or "manual"))
            if not self._pause_reasons and grace_s > 0.0:
                self._suppress_until = max(self._suppress_until, now + grace_s)
            self._held_raw_mods.clear()
            self._target_key_held = False

    def start(self, combo: str, *, ready_timeout_s: float = 2.0) -> HotkeyListenerStatus:
        """Start listening for ``combo`` on a dedicated Win32 message-loop daemon thread."""
        spec = parse_hotkey_spec(combo)
        self.stop()

        if self._api is None and sys.platform != "win32":
            with self._lock:
                self._spec = spec
                self._backend_mode = "error"
                self._last_error = f"Global hotkey listener requires Windows (platform: {sys.platform})."
                self._status_detail = self._last_error
            return self.status()

        api = self._api if self._api is not None else _Win32Api()
        ready_ev = threading.Event()
        with self._lock:
            self._spec = spec
            self._stop_requested = False
            self._thread_id = 0
            self._last_error = None
            self._held_raw_mods.clear()
            self._target_key_held = False

        t = threading.Thread(
            target=self._run_loop,
            args=(api, spec, ready_ev),
            name="global-hotkey-listener",
            daemon=True,
        )
        with self._lock:
            self._thread = t
        t.start()
        ready_ev.wait(timeout=max(0.2, float(ready_timeout_s)))
        return self.status()

    def rebind(self, combo: str, *, ready_timeout_s: float = 2.0) -> HotkeyListenerStatus:
        """Cleanly unregister the previous hotkey and bind ``combo`` live."""
        return self.start(combo, ready_timeout_s=ready_timeout_s)

    def stop(self, *, timeout_s: float = 2.0) -> HotkeyListenerStatus:
        """Stop the Win32 message loop and unregister any hotkey / raw input sink."""
        with self._lock:
            self._stop_requested = True
            tid = self._thread_id
            thread = self._thread
            api = self._api

        if tid:
            try:
                post_api = api if api is not None else (_Win32Api() if sys.platform == "win32" else None)
                if post_api is not None:
                    post_api.post_quit(tid)
            except Exception:
                pass

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.2, float(timeout_s)))

        with self._lock:
            self._thread = None
            self._thread_id = 0
            self._backend_mode = "inactive"
            self._status_detail = "Inactive"
            self._held_raw_mods.clear()
            self._target_key_held = False
        return self.status()

    def _should_fire_now(self) -> bool:
        now = self._clock()
        with self._lock:
            if self._stop_requested or self._pause_reasons:
                return False
            if now < self._suppress_until:
                return False
            if (now - self._last_fire_ts) < self._debounce_s:
                return False
            self._last_fire_ts = now
            return True

    def _dispatch_trigger(self) -> bool:
        if not self._should_fire_now():
            return False
        try:
            # Dispatch asynchronously so Win32 GetMessageW loop never blocks on bridge/DB work
            threading.Thread(target=self._safe_invoke_callback, name="hotkey-dispatch", daemon=True).start()
        except Exception as exc:
            logger.warning("Global hotkey dispatch thread failed: %s", exc)
        return True

    def _safe_invoke_callback(self) -> None:
        try:
            self._on_trigger()
        except Exception as exc:
            logger.warning("Global hotkey callback error (ignored): %s", exc)

    def process_raw_keyboard_event(
        self,
        h_device: int,
        vkey: int,
        flags: int,
        make_code: int = 0,
        *,
        async_modifiers: int | None = None,
    ) -> bool:
        """Process one Raw Input keyboard record. Strictly ignores injected events (``h_device == 0``).

        Also ignores Windows' synthetic fake-shift packets (``VKey == 0xFF`` or ``E0 + 0x2A/0x36``)
        emitted around extended navigation keys like ``PageDown`` / ``Home`` / ``End`` when Shift is held.

        Returns True if the configured hotkey fired.
        """
        # Drop software-injected input (SendInput / keybd_event) to eliminate self-trigger loops
        if not h_device:
            return False

        vk_i = int(vkey)
        mc_i = int(make_code)
        is_key_up = bool(flags & RI_KEY_BREAK)
        is_e0 = bool(flags & RI_KEY_E0)

        # Ignore Windows fake-shift / extended-prefix packets (e.g. Shift + dedicated PageDown emits E0 2A)
        if vk_i == 0xFF or (is_e0 and mc_i in (0x2A, 0x36)):
            return False

        now = self._clock()
        with self._lock:
            spec = self._spec
            if spec is None:
                return False

            mod_bit = _VK_TO_MOD_BIT.get(vk_i)
            if mod_bit:
                key_id = (mod_bit, mc_i, is_e0)
                if is_key_up:
                    self._held_raw_mods.pop(key_id, None)
                    # Also clear any fallback entry without make_code for the same modifier bit
                    if mc_i == 0:
                        for k in [k for k in self._held_raw_mods if k[0] == mod_bit and k[2] == is_e0]:
                            del self._held_raw_mods[k]
                else:
                    self._held_raw_mods[key_id] = now
                return False

            if vk_i != spec.vk:
                return False

            if is_key_up:
                self._target_key_held = False
                return False

            # Guard against OS key-repeat while held, but never jam permanently if a key-up was lost
            if self._target_key_held and (now - self._target_key_down_ts) < 1.5:
                return False

            # Combine Raw Input tracked modifiers with live GetAsyncKeyState:
            # Prunes stale modifiers whose key-up was lost across UAC/Alt-Tab while allowing
            # a brief Shift grace window on extended navigation keys (Windows fake-shift blip).
            if async_modifiers is not None:
                self._held_raw_mods = {
                    k: ts
                    for k, ts in self._held_raw_mods.items()
                    if (k[0] & async_modifiers)
                    or (k[0] == MOD_SHIFT and is_e0 and (spec.modifiers & MOD_SHIFT) and (now - ts) <= 3.0)
                }
            raw_mods = 0
            for mbit, _, _ in self._held_raw_mods:
                raw_mods |= mbit
            effective_mods = raw_mods | (int(async_modifiers) if async_modifiers is not None else 0)
            if effective_mods != spec.modifiers:
                return False

            self._target_key_held = True
            self._target_key_down_ts = now

        return self._dispatch_trigger()

    def _run_loop(self, api: Any, spec: HotkeySpec, ready_ev: threading.Event) -> None:
        hwnd: Any = None
        hinst: Any = None
        class_name = ""
        registered_hotkey = False
        registered_raw = False
        used_shared_raw = False
        wnd_proc_ref: Any = None  # Keep ctypes callback alive for window lifetime

        try:
            tid = int(api.get_current_thread_id())
            api.ensure_message_queue()
            with self._lock:
                self._thread_id = tid
                if self._stop_requested:
                    ready_ev.set()
                    return

            # 1. Attach passive Raw Input (RIDEV_INPUTSINK) so hotkeys still fire inside
            #    RIDEV_NOLEGACY / DirectInput games (e.g. Star Citizen). Real Win32 listeners
            #    share one process-wide Raw Input hub so multiple listeners never clobber each other.
            raw_err = 0
            if isinstance(api, _Win32Api):
                registered_raw, raw_err = _SHARED_WIN32_RAW_HUB.subscribe(
                    id(self),
                    lambda h_dev, vk_val, flg, mc, async_mods: self.process_raw_keyboard_event(
                        h_dev, vk_val, flg, mc, async_modifiers=async_mods
                    ),
                )
                used_shared_raw = True
            else:
                def _py_wnd_proc(w_hwnd: Any, msg: int, wparam: int, lparam: int) -> int:
                    try:
                        if msg == WM_INPUT:
                            rec = api.read_raw_keyboard(lparam)
                            if rec is not None:
                                if len(rec) >= 4:
                                    h_dev, vk_val, flg, mc = rec[0], rec[1], rec[2], rec[3]
                                else:
                                    h_dev, vk_val, flg, mc = rec[0], rec[1], rec[2], 0
                                async_mods = (
                                    api.get_async_modifiers()
                                    if hasattr(api, "get_async_modifiers") and h_dev
                                    else None
                                )
                                self.process_raw_keyboard_event(
                                    h_dev, vk_val, flg, mc, async_modifiers=async_mods
                                )
                            return int(api.def_window_proc(w_hwnd, msg, wparam, lparam))
                    except Exception:
                        pass
                    return int(api.def_window_proc(w_hwnd, msg, wparam, lparam))

                wnd_proc_ref = _py_wnd_proc
                class_name = f"LatencyLabRawHotkey_{tid}_{int(time.monotonic() * 1000) & 0xFFFF}"
                hwnd, hinst, win_err = api.create_raw_input_window(wnd_proc_ref, class_name)
                raw_err = win_err
                if hwnd:
                    raw_ok, raw_err = api.register_raw_keyboard(hwnd)
                    if raw_ok:
                        registered_raw = True
                    else:
                        api.destroy_window(hwnd, class_name, hinst)
                        hwnd = None
                        class_name = ""

            # 2. Primary Win32 RegisterHotKey (MOD_NOREPEAT) — complements Raw Input on desktop and
            #    non-RIDEV_NOLEGACY apps; falls back seamlessly to Raw Input alone if already claimed.
            ok, err = api.register_hotkey(None, _HOTKEY_ID, spec.register_modifiers, spec.vk)
            if ok:
                registered_hotkey = True
                with self._lock:
                    self._backend_mode = "register_hotkey"
                    raw_note = " + Raw Input (in-game)" if registered_raw else ""
                    self._status_detail = f"Listening ({spec.combo} via RegisterHotKey{raw_note}). {_UIPI_NOTE}"
                    self._last_error = None
            elif registered_raw:
                reason_txt = (
                    "combo already claimed by another app"
                    if err == ERROR_HOTKEY_ALREADY_REGISTERED
                    else f"WinError {err}"
                )
                logger.info(
                    "RegisterHotKey failed for '%s' (WinError %s); using Raw Input (RIDEV_INPUTSINK).",
                    spec.combo,
                    err,
                )
                with self._lock:
                    self._backend_mode = "raw_input_fallback"
                    self._status_detail = (
                        f"Listening ({spec.combo} via Raw Input fallback — {reason_txt}). {_UIPI_NOTE}"
                    )
                    self._last_error = None
            else:
                with self._lock:
                    self._backend_mode = "error"
                    self._last_error = (
                        f"RegisterHotKey failed (WinError {err}) and Raw Input failed (WinError {raw_err})."
                    )
                    self._status_detail = self._last_error
                ready_ev.set()
                return

            ready_ev.set()

            # Win32 message loop (exits cleanly when WM_QUIT is posted)
            while True:
                with self._lock:
                    if self._stop_requested:
                        break
                ret, msg_id, wparam, _lparam = api.get_message()
                if ret <= 0 or msg_id == WM_QUIT:
                    break
                if registered_hotkey and msg_id == WM_HOTKEY and wparam == _HOTKEY_ID:
                    self._dispatch_trigger()
        except Exception as exc:
            logger.warning("Global hotkey listener loop stopped with error: %s", exc)
            with self._lock:
                self._backend_mode = "error"
                self._last_error = str(exc)
                self._status_detail = f"Hotkey error: {exc}"
            ready_ev.set()
        finally:
            if registered_hotkey:
                api.unregister_hotkey(None, _HOTKEY_ID)
            if used_shared_raw:
                _SHARED_WIN32_RAW_HUB.unsubscribe(id(self))
            elif registered_raw:
                api.unregister_raw_keyboard()
            if hwnd or class_name:
                api.destroy_window(hwnd, class_name, hinst)
            with self._lock:
                self._thread_id = 0
                if self._stop_requested:
                    self._backend_mode = "inactive"
                    self._status_detail = "Inactive"
            ready_ev.set()
