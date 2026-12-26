from __future__ import annotations

import ctypes
import sys
import threading
import time
from typing import Callable


# Windows SendInput constants
_INPUT_KEYBOARD = 1
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_MAPVK_VK_TO_VSC = 0

_MODIFIER_VK: dict[str, int] = {
    "SHIFT": 0xA0,    # VK_LSHIFT
    "LSHIFT": 0xA0,
    "RSHIFT": 0xA1,
    "CTRL": 0xA2,     # VK_LCONTROL
    "CONTROL": 0xA2,
    "LCTRL": 0xA2,
    "RCTRL": 0xA3,
    "ALT": 0xA4,      # VK_LMENU
    "MENU": 0xA4,
    "LALT": 0xA4,
    "RALT": 0xA5,
    "WIN": 0x5B,      # VK_LWIN
    "LWIN": 0x5B,
    "RWIN": 0x5C,
}

_SPECIAL_VK: dict[str, int] = {
    "PAGEDOWN": 0x22,
    "PGDN": 0x22,
    "NEXT": 0x22,
    "PAGEUP": 0x21,
    "PGUP": 0x21,
    "PRIOR": 0x21,
    "HOME": 0x24,
    "END": 0x23,
    "INSERT": 0x2D,
    "INS": 0x2D,
    "DELETE": 0x2E,
    "DEL": 0x2E,
    "UP": 0x26,
    "DOWN": 0x28,
    "LEFT": 0x25,
    "RIGHT": 0x27,
    "SPACE": 0x20,
    "ENTER": 0x0D,
    "RETURN": 0x0D,
    "TAB": 0x09,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "BACKSPACE": 0x08,
    "PAUSE": 0x13,
    "SCROLLLOCK": 0x91,
    "PRINTSCREEN": 0x2C,
    "NUMLOCK": 0x90,
    "NUM0": 0x60,
    "NUM1": 0x61,
    "NUM2": 0x62,
    "NUM3": 0x63,
    "NUM4": 0x64,
    "NUM5": 0x65,
    "NUM6": 0x66,
    "NUM7": 0x67,
    "NUM8": 0x68,
    "NUM9": 0x69,
    "NUMMULTIPLY": 0x6A,
    "NUMADD": 0x6B,
    "NUMSUBTRACT": 0x6D,
    "NUMDECIMAL": 0x6E,
    "NUMDIVIDE": 0x6F,
}
for _i in range(1, 25):
    _SPECIAL_VK[f"F{_i}"] = 0x6F + _i

# Keys that require KEYEVENTF_EXTENDEDKEY so Windows distinguishes them from Numpad equivalents
_EXTENDED_VKS: set[int] = {
    0x21,  # PageUp
    0x22,  # PageDown
    0x23,  # End
    0x24,  # Home
    0x25,  # Left
    0x26,  # Up
    0x27,  # Right
    0x28,  # Down
    0x2C,  # PrintScreen
    0x2D,  # Insert
    0x2E,  # Delete
    0x5B,  # LWin
    0x5C,  # RWin
    0x6F,  # NumDivide
    0x90,  # NumLock
    0xA3,  # RControl
    0xA5,  # RAlt
}


# Physical KeyboardEvent.code values for modifier-only keys (ignored while recording hotkeys)
JS_MODIFIER_CODES: frozenset[str] = frozenset(
    {
        "ShiftLeft",
        "ShiftRight",
        "ControlLeft",
        "ControlRight",
        "AltLeft",
        "AltRight",
        "MetaLeft",
        "MetaRight",
        "OSLeft",
        "OSRight",
    }
)

# Physical KeyboardEvent.code -> canonical capture/hotkey.py token mapping
# Using physical e.code guarantees Shift or non-US keyboard layouts (e.g. Hungarian) never mangle keys.
JS_CODE_TO_TOKEN: dict[str, str] = {
    "PageDown": "PageDown",
    "PageUp": "PageUp",
    "Home": "Home",
    "End": "End",
    "Insert": "Insert",
    "Delete": "Delete",
    "ArrowUp": "Up",
    "ArrowDown": "Down",
    "ArrowLeft": "Left",
    "ArrowRight": "Right",
    "Space": "Space",
    "Enter": "Enter",
    "NumpadEnter": "Enter",
    "Tab": "Tab",
    "Escape": "Escape",
    "Backspace": "Backspace",
    "Pause": "Pause",
    "ScrollLock": "ScrollLock",
    "PrintScreen": "PrintScreen",
    "NumLock": "NumLock",
    "NumpadMultiply": "NumMultiply",
    "NumpadAdd": "NumAdd",
    "NumpadSubtract": "NumSubtract",
    "NumpadDecimal": "NumDecimal",
    "NumpadDivide": "NumDivide",
}
for _ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    JS_CODE_TO_TOKEN[f"Key{_ch}"] = _ch
for _d in range(10):
    JS_CODE_TO_TOKEN[f"Digit{_d}"] = str(_d)
    JS_CODE_TO_TOKEN[f"Numpad{_d}"] = f"Num{_d}"
for _fn in range(1, 25):
    JS_CODE_TO_TOKEN[f"F{_fn}"] = f"F{_fn}"


def is_js_modifier_code(code: str | None) -> bool:
    """Return True if a browser KeyboardEvent.code represents a standalone modifier key."""
    return str(code or "").strip() in JS_MODIFIER_CODES


def js_code_to_hotkey(
    code: str,
    *,
    ctrl: bool = False,
    shift: bool = False,
    alt: bool = False,
    meta: bool = False,
) -> str | None:
    """Map browser KeyboardEvent ``code`` + modifier flags to a canonical ``capture/hotkey.py`` string.

    - Returns ``None`` for lone modifier key presses (``ShiftLeft``, ``ControlRight``, etc.).
    - Raises ``ValueError`` for unmapped or invalid key codes.
    - Always validates the resulting string with :func:`parse_hotkey`.
    """
    raw = str(code or "").strip()
    if not raw:
        raise ValueError("Empty key code.")
    if raw in JS_MODIFIER_CODES:
        return None
    token = JS_CODE_TO_TOKEN.get(raw)
    if token is None:
        raise ValueError(
            f"Unsupported key '{raw}'. Use A–Z, 0–9, F1–F24, Numpad0–9, Insert, Home, End, PageUp/PageDown, Pause, or Arrows."
        )
    parts: list[str] = []
    if ctrl:
        parts.append("Ctrl")
    if shift:
        parts.append("Shift")
    if alt:
        parts.append("Alt")
    if meta:
        parts.append("Win")
    parts.append(token)
    combo = "+".join(parts)
    parse_hotkey(combo)
    return combo


def parse_hotkey(combo: str) -> tuple[list[int], int]:
    """
    Parse a human-readable hotkey string (e.g. 'Shift+PageDown', 'Ctrl+Shift+F11')
    into (modifier_vks, main_vk). Raises ValueError on invalid syntax or unknown key.
    """
    raw = (combo or "").strip()
    if not raw:
        raise ValueError("Hotkey cannot be empty.")

    tokens = [tok.strip() for tok in raw.split("+") if tok.strip()]
    if not tokens:
        raise ValueError(f"Invalid hotkey: '{combo}'")

    modifiers: list[int] = []
    main_vk: int | None = None

    for idx, tok in enumerate(tokens):
        key = tok.upper().replace(" ", "").replace("_", "").replace("-", "")
        is_last = idx == len(tokens) - 1

        if not is_last:
            vk = _MODIFIER_VK.get(key)
            if vk is None:
                raise ValueError(f"Unknown modifier '{tok}' in hotkey '{combo}'. Use Ctrl, Shift, Alt, or Win.")
            if vk not in modifiers:
                modifiers.append(vk)
        else:
            if key in _SPECIAL_VK:
                main_vk = _SPECIAL_VK[key]
            elif len(key) == 1 and ("A" <= key <= "Z" or "0" <= key <= "9"):
                main_vk = ord(key)
            elif key in _MODIFIER_VK:
                raise ValueError(f"Hotkey '{combo}' must end with a non-modifier key (e.g. Shift+PageDown).")
            else:
                raise ValueError(f"Unsupported key '{tok}' in hotkey '{combo}'.")

    assert main_vk is not None
    return modifiers, main_vk


# Full Win32 INPUT union (MOUSEINPUT included so sizeof(INPUT) == 40 on x64 and 28 on x86)
_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_int32),
        ("dy", ctypes.c_int32),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("_union", _INPUT_UNION),
    ]


def _send_vk_win32(user32: object, vk: int, *, key_up: bool = False) -> None:
    scan = int(user32.MapVirtualKeyW(vk, _MAPVK_VK_TO_VSC))  # type: ignore[attr-defined]
    flags = _KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
    if key_up:
        flags |= _KEYEVENTF_KEYUP

    inp = _INPUT()
    inp.type = _INPUT_KEYBOARD
    inp.ki = _KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)

    ctypes.set_last_error(0)
    sent = int(user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))  # type: ignore[attr-defined]
    if sent != 1:
        err = ctypes.get_last_error()
        raise OSError(f"Windows SendInput failed for VK 0x{vk:02X} (WinError {err}).")


_SEND_LOCK = threading.Lock()


def send_hotkey(
    combo: str,
    *,
    hold_s: float = 0.055,
    mod_gap_s: float = 0.025,
) -> None:
    """Synthesize a global Windows hotkey press via SendInput (e.g. 'Shift+PageDown')."""
    modifiers, main_vk = parse_hotkey(combo)
    if sys.platform != "win32":
        raise RuntimeError(f"Global hotkey '{combo}' requires Windows (current platform: {sys.platform}).")

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendInput.argtypes = (ctypes.c_uint, ctypes.POINTER(_INPUT), ctypes.c_int)
    user32.SendInput.restype = ctypes.c_uint
    user32.MapVirtualKeyW.argtypes = (ctypes.c_uint, ctypes.c_uint)
    user32.MapVirtualKeyW.restype = ctypes.c_uint

    with _SEND_LOCK:
        pressed_mods: list[int] = []
        main_pressed = False
        try:
            for mod_vk in modifiers:
                _send_vk_win32(user32, mod_vk, key_up=False)
                pressed_mods.append(mod_vk)
            if pressed_mods:
                time.sleep(mod_gap_s)

            _send_vk_win32(user32, main_vk, key_up=False)
            main_pressed = True
            time.sleep(hold_s)
            _send_vk_win32(user32, main_vk, key_up=True)
            main_pressed = False

            if pressed_mods:
                time.sleep(mod_gap_s)
        finally:
            if main_pressed:
                try:
                    _send_vk_win32(user32, main_vk, key_up=True)
                except Exception:
                    pass
            for mod_vk in reversed(pressed_mods):
                try:
                    _send_vk_win32(user32, mod_vk, key_up=True)
                except Exception:
                    pass


HotkeySender = Callable[[str], None]
