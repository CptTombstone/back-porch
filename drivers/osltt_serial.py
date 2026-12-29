from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable

import numpy as np

from drivers.osltt_processor import (
    ProcessedOslttShot,
    compute_capture_hash,
    format_processed_csv,
    parse_res_line,
    process_raw_shot,
)

logger = logging.getLogger(__name__)

try:
    import serial
    from serial.tools import list_ports

    HAS_PYSERIAL = True
except ImportError:  # pragma: no cover - optional dependency
    serial = None  # type: ignore[assignment]
    list_ports = None  # type: ignore[assignment]
    HAS_PYSERIAL = False


# USB Vendor IDs for official OSLTT boards (Seeed XIAO M0 & Adafruit Feather M0)
_KNOWN_OSLTT_VIDS = {0x2886, 0x239A}

TRIGGER_OPTIONS: dict[str, str] = {
    "BUTTON": "OSLTT Button",
    "MIC": "Audio Jack (Mic)",
    "MIC_HIGH": "Audio Jack (High-Gain Mic)",
    "TWO_PIN_RISING": "2-Pin Trigger (Rising)",
    "TWO_PIN_FALLING": "2-Pin Trigger (Falling)",
    "TAP": "Tap Input (3-Pin)",
}

_TRIGGER_PACKET_DIGIT: dict[str, str] = {
    "BUTTON": "1",
    "MIC": "2",
    "TWO_PIN_RISING": "3",
    "TWO_PIN_FALLING": "4",
    "TAP": "5",
    "MIC_HIGH": "6",
}

MOUSE_ACTION_OPTIONS: dict[int, str] = {
    0: "Left Click",
    1: "(L) Small Move",
    2: "(R) Small Move",
    3: "Hold Left Click",
}

INTERVAL_OPTIONS: dict[float, str] = {
    0.5: "0.5 s",
    1.0: "1.0 s",
    2.0: "2.0 s",
    3.0: "3.0 s",
    4.0: "4.0 s",
    5.0: "5.0 s",
}


@dataclass
class OslttConfig:
    sensor_type: int = 1          # 1=Light, 2=Audio, 3=Clicks
    trigger_mode: str = "BUTTON"  # key from TRIGGER_OPTIONS
    auto_click: bool = True
    test_source: int = 3          # 3=Game (uses MouseAction)
    shot_count: int = 30          # 10..990 in multiples of 10
    time_between_s: float = 0.5   # 0.5, 1.0, 2.0, 3.0, 4.0, 5.0
    mouse_action: int = 3         # 0=Left Click, 1=(L) Move, 2=(R) Move, 3=Hold Left Click


def infer_mouse_action_from_case(tc: dict[str, Any] | None) -> int:
    """Map a v2 test_case's input_stimulus / input_action to the OSLTT MouseAction code."""
    if not tc:
        return 3
    action = str(tc.get("input_action") or "").strip().lower()
    stim = str(tc.get("input_stimulus") or "CLICK").strip().upper()
    if "hold" in action or stim == "HOLD_CLICK":
        return 3
    if "(r)" in action or "right" in action:
        return 2
    if "(l)" in action or "move" in action or stim == "MOUSE_MOVE":
        return 1
    if "left click" in action:
        return 0
    return 0


def encode_settings_packet(cfg: OslttConfig) -> str:
    """Encode OslttConfig into OSLTT 2.0 firmware's exact 9-byte 'I' serial packet."""
    sensor_digit = str(max(1, min(3, int(cfg.sensor_type))))
    trigger_digit = _TRIGGER_PACKET_DIGIT.get(cfg.trigger_mode, "1")
    auto_digit = "1" if cfg.auto_click else "0"
    source_digit = str(max(1, min(8, int(cfg.test_source))))

    clamped_shots = max(10, min(990, int(round(cfg.shot_count / 10.0) * 10)))
    shots_two_digit = f"{clamped_shots // 10:02d}"

    t = float(cfg.time_between_s)
    if t <= 0.75:
        tbw_digit = "1"
    else:
        tbw_digit = str(max(2, min(9, int(round(t)) + 1)))

    mouse_digit = str(max(0, min(3, int(cfg.mouse_action))))
    packet = f"I{sensor_digit}{trigger_digit}{auto_digit}{source_digit}{shots_two_digit}{tbw_digit}{mouse_digit}"
    assert len(packet) == 9, f"Invalid OSLTT packet length: {packet}"
    return packet


def list_serial_ports() -> list[dict[str, Any]]:
    """Return available serial ports with likely OSLTT boards sorted first."""
    if not HAS_PYSERIAL or list_ports is None:
        return []
    ports: list[dict[str, Any]] = []
    for p in list_ports.comports():
        desc = str(p.description or "")
        mfr = str(p.manufacturer or "")
        vid = p.vid
        is_likely = (
            (vid in _KNOWN_OSLTT_VIDS)
            or any(k in (desc + " " + mfr).lower() for k in ("seeed", "xiao", "feather", "adafruit", "osltt"))
        )
        ports.append(
            {
                "device": p.device,
                "description": desc,
                "manufacturer": mfr,
                "vid": vid,
                "pid": p.pid,
                "likely_osltt": is_likely,
                "label": f"{p.device} — {desc}" + (" ★ OSLTT" if is_likely else ""),
            }
        )
    ports.sort(key=lambda item: (not item["likely_osltt"], item["device"]))
    return ports


@dataclass
class LiveSessionSnapshot:
    connected: bool = False
    port: str | None = None
    board_name: str | None = None
    firmware_version: str | None = None
    state: str = "DISCONNECTED"  # DISCONNECTED | IDLE | ARMED | RUNNING
    target_case_id: int | None = None
    target_shots: int = 30
    mouse_action_label: str = "Hold Left Click"
    shots: list[ProcessedOslttShot] = field(default_factory=list)
    failed_shots: int = 0
    last_message: str = ""
    last_error: str = ""


class OslttController:
    """Thread-safe direct serial controller for OSLTT 2.0 hardware (Tier 2)."""

    def __init__(
        self,
        event_queue: Any,
        on_run_complete: Callable[[dict[str, Any]], None] | None = None,
        on_run_started: Callable[[int, str], None] | None = None,
        on_run_finished: Callable[[int, str], None] | None = None,
        serial_factory: Callable[..., Any] | None = None,
        auto_finish_grace_s: float | None = None,
    ) -> None:
        self._events = event_queue
        self._on_run_complete = on_run_complete
        self._on_run_started = on_run_started
        self._on_run_finished = on_run_finished
        self._serial_factory = serial_factory
        self._auto_finish_grace_override_s = auto_finish_grace_s

        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._port: Any = None
        self._reader_thread: threading.Thread | None = None
        self._stop_reader = threading.Event()
        self._sync_event = threading.Event()
        self._run_epoch = 0

        self._connected = False
        self._port_name: str | None = None
        self._board_name: str | None = None
        self._firmware_version: str | None = None
        self._state = "DISCONNECTED"

        self._active_case_id: int | None = None
        self._active_label_prefix: str = ""
        self._active_run_title: str = ""
        self._active_run_note: str = ""
        self._active_cfg: OslttConfig = OslttConfig()
        self._save_csv_dir: str | None = None
        self._capture_triggered: bool = False
        self._shots: list[ProcessedOslttShot] = []
        self._failed_shots = 0
        self._shots_received = 0
        self._last_shot_mono: float | None = None
        self._last_message = ""
        self._last_error = ""

    def _emit(self, kind: str, **payload: Any) -> None:
        self._events.put({"source": "OSLTT_SERIAL", "kind": kind, **payload})

    def _fire_async(self, fn: Callable[..., None] | None, *args: Any) -> None:
        if fn is None:
            return

        def _runner() -> None:
            try:
                fn(*args)
            except Exception as exc:
                logger.warning("OSLTT async callback failed: %s", exc)

        threading.Thread(target=_runner, name="osltt-callback", daemon=True).start()

    def _open_port(self, port_name: str) -> Any:
        if self._serial_factory is not None:
            return self._serial_factory(port_name)
        if not HAS_PYSERIAL or serial is None:
            raise RuntimeError("pyserial is not installed. Run: pip install pyserial")
        ser = serial.Serial()
        ser.port = port_name
        ser.baudrate = 115200
        ser.timeout = 0.25
        ser.write_timeout = 2.0
        ser.dtr = True
        ser.rts = True
        ser.open()
        try:
            # Larger Windows receive buffer for 12,000-sample ADC bursts
            ser.set_buffer_size(rx_size=262144, tx_size=16384)
        except Exception:
            pass
        return ser

    def _reset_run_state_locked(self) -> None:
        self._capture_triggered = False
        self._shots = []
        self._failed_shots = 0
        self._shots_received = 0
        self._last_shot_mono = None
        self._run_epoch += 1

    def _write_raw(self, text: str) -> None:
        with self._io_lock:
            with self._lock:
                port = self._port
            if port is None or not getattr(port, "is_open", True):
                raise RuntimeError("OSLTT serial port is not open.")
            port.write(text.encode("ascii"))
            if hasattr(port, "flush"):
                port.flush()

    def connect(self, port_name: str, probe_timeout_s: float = 3.0) -> dict[str, Any]:
        """Open COM port, verify OSLTT firmware handshake, and start background reader."""
        self.disconnect()

        ser = self._open_port(port_name)
        with self._lock:
            self._port = ser
            self._port_name = port_name
            self._board_name = None
            self._firmware_version = None
            self._connected = False
            self._state = "DISCONNECTED"
            self._reset_run_state_locked()
            self._last_error = ""
            self._last_message = f"Probing {port_name}..."
            self._stop_reader.clear()
            self._sync_event.clear()

        self._reader_thread = threading.Thread(
            target=self._reader_loop, name=f"osltt-serial-{port_name}", daemon=True
        )
        self._reader_thread.start()

        time.sleep(0.15)
        try:
            self._write_raw(encode_settings_packet(self._active_cfg))
        except Exception as exc:
            self.disconnect()
            raise RuntimeError(f"Failed writing handshake to {port_name}: {exc}") from exc

        synced = self._sync_event.wait(timeout=probe_timeout_s)
        with self._lock:
            fw = self._firmware_version
            board = self._board_name

        if not synced and fw is None:
            self.disconnect()
            raise RuntimeError(
                f"No OSLTT handshake ('FW:' / 'Settings Synced') received from {port_name}. "
                f"Close the official OSLTT app if it is currently open and verify the COM port."
            )

        with self._lock:
            if self._port is not ser:
                raise RuntimeError(f"OSLTT serial connection on {port_name} closed during handshake.")
            self._connected = True
            self._state = "IDLE"
            self._last_message = f"Connected to {port_name}"

        info = {"port": port_name, "board_name": board or "OSLTT", "firmware_version": fw or "2.x"}
        self._emit("connected", **info)
        return info

    def auto_connect(self) -> dict[str, Any]:
        """Probe available serial ports (prioritizing Seeed XIAO / Adafruit Feather) and connect."""
        ports = list_serial_ports()
        if not ports:
            raise RuntimeError("No serial COM ports detected. Check the OSLTT USB cable.")
        errors: list[str] = []
        for p in ports:
            try:
                return self.connect(p["device"], probe_timeout_s=2.2)
            except Exception as exc:
                errors.append(f"{p['device']}: {exc}")
        raise RuntimeError("Could not find an OSLTT board on any port. " + " | ".join(errors[:3]))

    def disconnect(self) -> None:
        self._stop_reader.set()
        with self._lock:
            was_connected = self._connected
            port = self._port
            self._port = None
            self._connected = False
            self._state = "DISCONNECTED"
            self._reset_run_state_locked()
        if port is not None:
            with self._io_lock:
                try:
                    port.write(b"X")
                except Exception:
                    pass
                try:
                    port.close()
                except Exception:
                    pass
        t = self._reader_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._reader_thread = None
        if was_connected:
            self._emit("disconnected")

    def sync_settings(self, cfg: OslttConfig, timeout_s: float = 2.5) -> str:
        with self._lock:
            if not self._connected:
                raise RuntimeError("OSLTT device is not connected.")
            self._active_cfg = cfg
            self._sync_event.clear()
            port = self._port
        if port is not None and hasattr(port, "reset_input_buffer"):
            with self._io_lock:
                try:
                    port.reset_input_buffer()
                except Exception:
                    pass
        packet = encode_settings_packet(cfg)
        self._write_raw(packet)
        if not self._sync_event.wait(timeout=timeout_s):
            raise RuntimeError("Timed out waiting for OSLTT 'Settings Synced' acknowledgment.")
        with self._lock:
            self._last_message = f"Synced {packet}"
        self._emit("synced", packet=packet)
        return packet

    def arm_run(
        self,
        test_case_id: int,
        cfg: OslttConfig,
        *,
        title: str = "",
        note: str = "",
        label_prefix: str = "",
        save_csv_dir: str | None = None,
    ) -> None:
        """Sync settings to hardware and send 'T' to arm the OSLTT for a new run."""
        with self._lock:
            if not self._connected:
                raise RuntimeError("OSLTT device is not connected.")
            if self._state in ("ARMED", "RUNNING", "FINALIZING"):
                raise RuntimeError(f"OSLTT is already {self._state.lower()}; stop the active run first.")
        self.sync_settings(cfg)
        clean_prefix = re.sub(r'[<>:"/\\|?*]+', "-", (label_prefix or "").strip()).strip("-")
        with self._lock:
            if not self._connected:
                raise RuntimeError("OSLTT device disconnected during settings sync.")
            self._active_case_id = int(test_case_id)
            self._active_label_prefix = clean_prefix
            self._active_run_title = title.strip()
            self._active_run_note = note.strip()
            self._save_csv_dir = save_csv_dir
            self._reset_run_state_locked()
            self._state = "ARMED"
            self._last_error = ""
            self._last_message = "Armed — press the OSLTT button (or trigger) to begin"

        # Single-byte 'T' matches official OSLTT 2.0 Main.cs verbatim (no trailing spaces in RX FIFO)
        try:
            self._write_raw("T")
        except Exception:
            with self._lock:
                if self._state == "ARMED":
                    self._state = "IDLE" if self._connected else "DISCONNECTED"
                    self._last_message = "Failed to arm OSLTT"
            raise
        self._emit(
            "armed",
            case_id=int(test_case_id),
            test_case_id=int(test_case_id),
            target_shots=int(cfg.shot_count),
        )

    def stop_run(self, *, save: bool = True) -> dict[str, Any] | None:
        """Send 'X' to stop the board; optionally finalize and save any collected shots."""
        try:
            self._write_raw("X")
        except Exception:
            pass
        if save:
            return self._finalize_run(reason="manual_stop")

        with self._lock:
            if self._state == "FINALIZING":
                return None
            was_triggered = self._capture_triggered
            case_id = self._active_case_id
            self._reset_run_state_locked()
            if self._connected:
                self._state = "IDLE"
            self._last_message = "Run aborted (discarded)"
        if was_triggered and case_id is not None:
            self._fire_async(self._on_run_finished, case_id, "aborted")
        self._emit("aborted", case_id=case_id, test_case_id=case_id)
        return None

    def snapshot(self) -> LiveSessionSnapshot:
        with self._lock:
            return LiveSessionSnapshot(
                connected=self._connected,
                port=self._port_name,
                board_name=self._board_name,
                firmware_version=self._firmware_version,
                state=self._state,
                target_case_id=self._active_case_id,
                target_shots=self._active_cfg.shot_count,
                mouse_action_label=MOUSE_ACTION_OPTIONS.get(self._active_cfg.mouse_action, "Custom"),
                shots=list(self._shots),
                failed_shots=self._failed_shots,
                last_message=self._last_message,
                last_error=self._last_error,
            )

    def _finalize_run(self, reason: str) -> dict[str, Any] | None:
        with self._lock:
            if self._state not in ("ARMED", "RUNNING"):
                return None
            shots = list(self._shots)
            failed = self._failed_shots
            case_id = self._active_case_id
            label_prefix = self._active_label_prefix
            cfg = self._active_cfg
            title = self._active_run_title
            note = self._active_run_note
            fw = self._firmware_version
            board = self._board_name
            csv_dir = self._save_csv_dir
            was_triggered = self._capture_triggered

            self._reset_run_state_locked()
            self._state = "FINALIZING"
            self._last_message = f"Finalizing run ({len(shots)} valid shots)…"

        self._emit("finalizing", test_case_id=case_id, shot_count=len(shots))

        try:
            if not shots or case_id is None:
                if was_triggered and case_id is not None:
                    self._fire_async(self._on_run_finished, case_id, "run_empty")
                self._emit(
                    "run_empty",
                    case_id=case_id,
                    test_case_id=case_id,
                    reason=reason,
                    failed_shots=failed,
                )
                return None

            if was_triggered:
                self._fire_async(self._on_run_finished, case_id, reason)

            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            file_hash = compute_capture_hash(shots, stamp)
            base_name = label_prefix or f"OSLTT_DIRECT_TC{case_id:03d}"
            file_name = f"{base_name}_DIRECT_{stamp}.csv"

            if csv_dir:
                try:
                    out_dir = Path(csv_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / file_name).write_text(format_processed_csv(shots), encoding="utf-8")
                except Exception as exc:
                    self._emit("warning", message=f"Could not write backup CSV: {exc}")

            payload = {
                "test_case_id": case_id,
                "file_name": file_name,
                "file_hash": file_hash,
                "title": title or f"OSLTT Direct {stamp[-6:]}",
                "note": note,
                "trigger_mode": cfg.trigger_mode,
                "sensor_type": {1: "LIGHT", 2: "AUDIO", 3: "CLICK"}.get(cfg.sensor_type, "LIGHT"),
                "mouse_action": MOUSE_ACTION_OPTIONS.get(cfg.mouse_action, str(cfg.mouse_action)),
                "osltt_version": "BackPorch-Direct",
                "firmware_version": fw,
                "board_name": board,
                "measurements": [
                    {
                        "shot_number": s.shot_number,
                        "click_time_ms": s.click_time_ms,
                        "processing_latency_ms": s.processing_latency_ms,
                        "display_latency_ms": s.display_latency_ms,
                        "total_system_input_lag_ms": s.total_system_input_lag_ms,
                        "is_excluded": 0,
                    }
                    for s in shots
                ],
                "waveforms": [
                    {
                        "shot_index": s.shot_number,
                        "sample_interval_us": float(s.sample_interval_us),
                        "samples": s.raw_samples,
                    }
                    for s in shots
                    if s.raw_samples and s.sample_interval_us and s.sample_interval_us > 0
                ],
                "failed_shots": failed,
                "reason": reason,
            }
            if self._on_run_complete is not None:
                try:
                    self._on_run_complete(payload)
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)
                    self._emit("error", message=f"Failed saving OSLTT run: {exc}")
                    return None

            self._emit(
                "run_saved",
                case_id=case_id,
                test_case_id=case_id,
                shot_count=len(shots),
                failed_shots=failed,
            )
            return payload
        finally:
            with self._lock:
                if self._state == "FINALIZING":
                    self._state = "IDLE" if self._connected else "DISCONNECTED"
                    self._last_message = f"Run finished ({len(shots)} valid shots)"

    def _trigger_burst_start_if_needed(self, trigger_reason: str) -> None:
        fire_case_id: int | None = None
        target_shots = 30
        with self._lock:
            if self._state in ("ARMED", "RUNNING") and not self._capture_triggered and self._active_case_id is not None:
                self._capture_triggered = True
                self._state = "RUNNING"
                fire_case_id = self._active_case_id
                target_shots = int(self._active_cfg.shot_count)
        if fire_case_id is not None:
            self._emit(
                "running",
                case_id=fire_case_id,
                test_case_id=fire_case_id,
                target_shots=target_shots,
                trigger_reason=trigger_reason,
            )
            self._fire_async(self._on_run_started, fire_case_id, trigger_reason)

    def _handle_line(self, line: str) -> None:
        text = line.strip()
        if not text:
            return

        if text in ("Seeed", "Feather"):
            notify_info = False
            with self._lock:
                if self._connected and self._board_name != text:
                    notify_info = True
                self._board_name = text
            if notify_info:
                self._emit("device_info", board_name=text)
            return

        if text.startswith("FW:"):
            fw = text.split(":", 1)[1].strip()
            notify_info = False
            with self._lock:
                if self._connected and self._firmware_version != fw:
                    notify_info = True
                self._firmware_version = fw
            if notify_info:
                self._emit("device_info", firmware_version=fw)
            return

        if "Settings Synced" in text:
            self._sync_event.set()
            return

        if text == "START":
            self._trigger_burst_start_if_needed("firmware_start")
            return

        if "RES:" in text:
            raw = parse_res_line(text)
            if raw is None:
                return
            with self._lock:
                if self._state not in ("ARMED", "RUNNING"):
                    return
                next_num = len(self._shots) + 1
                shot_epoch = self._run_epoch
            # Fire companion capture hotkey on the very first shot of the burst
            self._trigger_burst_start_if_needed("shot_1")

            processed = process_raw_shot(raw, shot_number=next_num)
            with self._lock:
                if self._run_epoch != shot_epoch or self._state not in ("ARMED", "RUNNING"):
                    return
                self._shots_received += 1
                shot_idx = int(self._shots_received)
                active_cid = self._active_case_id
                target_shots = int(self._active_cfg.shot_count)
                self._last_shot_mono = time.monotonic()
                if processed.valid:
                    self._shots.append(processed)
                    vals = [s.total_system_input_lag_ms for s in self._shots]
                    med = float(np.median(vals))
                    self._last_message = (
                        f"Shot {len(self._shots)}/{self._active_cfg.shot_count}: "
                        f"{processed.total_system_input_lag_ms:.2f} ms (med {med:.2f} ms)"
                    )
                else:
                    self._failed_shots += 1
                    self._last_message = (
                        f"Shot missed edge detection ({self._failed_shots} missed; "
                        f"{len(self._shots)}/{self._active_cfg.shot_count} valid)"
                    )
            raw_lat = float(processed.total_system_input_lag_ms)
            e2e_ms = raw_lat if (processed.valid and math.isfinite(raw_lat)) else None
            self._emit(
                "shot",
                case_id=active_cid,
                test_case_id=active_cid,
                shot_idx=shot_idx,
                shot_number=processed.shot_number,
                e2e_ms=e2e_ms,
                latency_ms=processed.total_system_input_lag_ms,
                valid=bool(processed.valid),
                target_shots=target_shots,
                transition_type=processed.transition_type,
            )
            return

        if any(tok in text for tok in ("Clicks Finished", "FINISHED")):
            try:
                self._write_raw("X")
            except Exception:
                pass
            self._finalize_run(reason=text)
            return

    def _check_shot_count_auto_finish(self) -> None:
        """Safety net: if all auto-click shots arrived but 'AUTO FINISHED' was missed, finalize cleanly."""
        should_finish = False
        with self._lock:
            if (
                self._state == "RUNNING"
                and self._active_cfg.auto_click
                and self._shots_received >= self._active_cfg.shot_count
                and self._last_shot_mono is not None
            ):
                grace = (
                    self._auto_finish_grace_override_s
                    if self._auto_finish_grace_override_s is not None
                    else max(2.0, float(self._active_cfg.time_between_s) + 1.5)
                )
                if (time.monotonic() - self._last_shot_mono) >= grace:
                    should_finish = True
        if should_finish:
            try:
                self._write_raw("X")
            except Exception:
                pass
            self._finalize_run(reason="shot_count_reached")

    def _reader_loop(self) -> None:
        line_buf = bytearray()
        while not self._stop_reader.is_set():
            port = self._port
            if port is None:
                break
            try:
                raw_bytes = port.readline()
            except Exception as exc:
                if not self._stop_reader.is_set():
                    dead_port = None
                    was_triggered = False
                    case_id: int | None = None
                    with self._lock:
                        dead_port = self._port
                        self._port = None
                        was_triggered = self._capture_triggered
                        case_id = self._active_case_id
                        self._connected = False
                        self._state = "DISCONNECTED"
                        self._reset_run_state_locked()
                        self._last_error = f"Serial disconnected: {exc}"
                    if dead_port is not None:
                        with self._io_lock:
                            try:
                                dead_port.close()
                            except Exception:
                                pass
                    if was_triggered and case_id is not None:
                        self._fire_async(self._on_run_finished, case_id, "aborted")
                    self._emit("error", message=f"OSLTT serial connection lost: {exc}")
                break

            if not raw_bytes:
                try:
                    self._check_shot_count_auto_finish()
                except Exception as exc:
                    logger.warning("OSLTT auto-finish check error: %s", exc)
                continue

            # Accumulate bytes until a full newline arrives so 60KB RES: lines
            # or 'AUTO FINISHED' are never torn in half by the 0.25s read timeout.
            line_buf.extend(raw_bytes)
            while b"\n" in line_buf:
                nl_idx = line_buf.index(b"\n")
                complete = bytes(line_buf[: nl_idx + 1])
                del line_buf[: nl_idx + 1]
                try:
                    line = complete.decode("ascii", errors="ignore")
                    self._handle_line(line)
                except Exception as exc:
                    logger.warning("OSLTT serial line handler error: %s", exc)
                    continue

            # Guard against unbounded growth if garbage arrives with no newline
            if len(line_buf) > 512_000:
                line_buf.clear()

            try:
                self._check_shot_count_auto_finish()
            except Exception as exc:
                logger.warning("OSLTT auto-finish check error: %s", exc)
