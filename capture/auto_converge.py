from __future__ import annotations

from dataclasses import dataclass, replace
import threading
import time
from typing import Any, Callable

from capture.hotkey import parse_hotkey
from capture.presentmon_bridge import EARLY_STOP_REASONS, play_audio_cue
from drivers.osltt_serial import OslttConfig


@dataclass
class AutoConvergeConfig:
    case_id: int
    osltt_config: OslttConfig
    label_prefix: str = ""
    save_csv_dir: str | None = None
    max_runs: int = 10
    target_precision_ms: float = 2.0
    use_bridge: bool = True
    bridge_process: str = ""
    bridge_require_fullscreen: bool = False
    reset_ls_between_runs: bool = False
    ls_hotkey: str = "Ctrl+Alt+S"
    cooldown_s: float = 2.0
    lock_timeout_s: float = 15.0
    lock_probe_s: float = 1.8
    ingest_timeout_s: float = 15.0
    audio_cues: bool = True
    poll_interval_s: float = 0.05


@dataclass
class AutoConvergeSnapshot:
    state: str = "IDLE"
    running: bool = False
    case_id: int | None = None
    completed_runs: int = 0
    session_runs: int = 0
    max_runs: int = 10
    current_moe_ms: float | None = None
    target_precision_ms: float = 2.0
    sufficiency_status: str | None = None
    halt_reason: str | None = None
    assisted_mode: bool = True
    message: str = ""


class AutoConvergeController:
    """
    Thread-safe background state machine for Tier 1 Auto-Converge Capture Loop:
      IDLE -> CHECKING_PRECISION -> ARMING_BRIDGE -> TOGGLING_LS_ON -> WAITING_LOCK
           -> TRIGGERING_OSLTT -> RECORDING -> INGESTING -> CHECKING_PRECISION -> COOLDOWN -> (loop | FINISHED)

    Runs in Assisted Mode on OSLTT FW 2.10 (arms hardware + PresentMon Bridge, chimes when locked
    and ready for the physical OSLTT button press, ingests & evaluates Precision Advisor after each run,
    and optionally resets Lossless Scaling phase via hotkey + cooldown between runs).
    """

    def __init__(
        self,
        *,
        evaluate_precision: Callable[[int, float], dict[str, Any]],
        arm_osltt: Callable[..., None],
        stop_osltt: Callable[..., Any],
        get_osltt_snapshot: Callable[[], Any],
        start_bridge: Callable[..., Any],
        stop_bridge: Callable[..., Any],
        get_bridge_snapshot: Callable[[], Any],
        is_bridge_active: Callable[[], bool],
        send_hotkey: Callable[[str], None],
        event_bus: Any = None,
        software_trigger_osltt: Callable[[], None] | None = None,
        beep_fn: Callable[[int, int], Any] | None = None,
        async_audio: bool = True,
        on_log: Callable[[str, str], None] | None = None,
    ) -> None:
        self._evaluate_precision = evaluate_precision
        self._arm_osltt = arm_osltt
        self._stop_osltt = stop_osltt
        self._get_osltt_snapshot = get_osltt_snapshot
        self._start_bridge = start_bridge
        self._stop_bridge = stop_bridge
        self._get_bridge_snapshot = get_bridge_snapshot
        self._is_bridge_active = is_bridge_active
        self._send_hotkey = send_hotkey
        self._events = event_bus
        self._software_trigger_osltt = software_trigger_osltt
        self._beep_fn = beep_fn
        self._async_audio = async_audio
        self._on_log = on_log

        self._lock = threading.Lock()
        self._snap = AutoConvergeSnapshot(assisted_mode=(software_trigger_osltt is None))
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._active_cfg: AutoConvergeConfig | None = None

    def snapshot(self) -> AutoConvergeSnapshot:
        with self._lock:
            return replace(self._snap)

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._snap.running)

    def _log(self, level: str, message: str) -> None:
        if self._on_log is not None:
            try:
                self._on_log(level, message)
            except Exception:
                pass

    def _emit(self, kind: str, *, level: str = "info", notify: bool = False, refresh: bool = False, **extra: Any) -> None:
        if self._events is not None:
            snap = self.snapshot()
            self._events.put(
                {
                    "source": "AUTO_CONVERGE",
                    "kind": kind,
                    "state": snap.state,
                    "running": snap.running,
                    "case_id": snap.case_id,
                    "completed_runs": snap.completed_runs,
                    "max_runs": snap.max_runs,
                    "current_moe_ms": snap.current_moe_ms,
                    "target_precision_ms": snap.target_precision_ms,
                    "halt_reason": snap.halt_reason,
                    "message": snap.message,
                    "level": level,
                    "notify": notify,
                    "refresh": refresh,
                    **extra,
                }
            )

    def _play_cue(self, kind: str) -> None:
        cfg = self._active_cfg
        if cfg is not None and not cfg.audio_cues:
            return
        play_audio_cue(kind, beep_fn=self._beep_fn, async_play=self._async_audio)

    def _set_state(
        self,
        state: str,
        *,
        message: str | None = None,
        running: bool | None = None,
        halt_reason: str | None = None,
        completed_runs: int | None = None,
        session_runs: int | None = None,
        current_moe_ms: float | None = None,
        clear_moe: bool = False,
        sufficiency_status: str | None = None,
    ) -> None:
        with self._lock:
            self._snap.state = state
            if message is not None:
                self._snap.message = message
            if running is not None:
                self._snap.running = running
            if halt_reason is not None:
                self._snap.halt_reason = halt_reason
            if completed_runs is not None:
                self._snap.completed_runs = int(completed_runs)
            if session_runs is not None:
                self._snap.session_runs = int(session_runs)
            if clear_moe:
                self._snap.current_moe_ms = None
            elif current_moe_ms is not None:
                self._snap.current_moe_ms = float(current_moe_ms)
            if sufficiency_status is not None:
                self._snap.sufficiency_status = sufficiency_status
        self._emit("state_changed")

    def start(self, cfg: AutoConvergeConfig) -> AutoConvergeSnapshot:
        """Start the Auto-Converge capture loop on a background worker thread."""
        if cfg.reset_ls_between_runs:
            parse_hotkey(cfg.ls_hotkey)

        osltt_snap = self._get_osltt_snapshot()
        if not getattr(osltt_snap, "connected", False):
            raise RuntimeError("Connect OSLTT hardware before starting Auto-Converge.")
        if getattr(osltt_snap, "state", "") in ("ARMED", "RUNNING", "FINALIZING"):
            raise RuntimeError("Finish or abort the active OSLTT run before starting Auto-Converge.")

        if cfg.use_bridge and not (cfg.bridge_process or "").strip():
            raise RuntimeError("Specify a PresentMon Bridge Target Process (.exe) first.")

        with self._lock:
            if self._snap.running:
                raise RuntimeError("Auto-Converge loop is already running.")
            self._stop_event.clear()
            self._active_cfg = cfg
            self._snap = AutoConvergeSnapshot(
                state="CHECKING_PRECISION",
                running=True,
                case_id=int(cfg.case_id),
                completed_runs=0,
                session_runs=0,
                max_runs=max(1, int(cfg.max_runs)),
                current_moe_ms=None,
                target_precision_ms=max(0.1, float(cfg.target_precision_ms)),
                sufficiency_status=None,
                halt_reason=None,
                assisted_mode=(self._software_trigger_osltt is None),
                message="Starting Auto-Converge loop...",
            )
            t = threading.Thread(
                target=self._run_loop,
                args=(cfg,),
                name=f"auto-converge-tc{cfg.case_id}",
                daemon=True,
            )
            self._worker = t

        self._log("INFO", f"Auto-Converge started for Case #{cfg.case_id} (max {cfg.max_runs} runs, target ±{cfg.target_precision_ms:g} ms)")
        self._emit("started", level="info", notify=True)
        t.start()
        return self.snapshot()

    def stop(self, *, wait: bool = False, timeout_s: float = 5.0) -> AutoConvergeSnapshot:
        """Signal the Auto-Converge loop to abort cleanly (never discards already-ingested runs)."""
        self._stop_event.set()
        with self._lock:
            t = self._worker
        if wait and t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout_s)
        return self.snapshot()

    def join(self, timeout_s: float = 10.0) -> None:
        with self._lock:
            t = self._worker
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout_s)

    def _finish(
        self,
        reason: str,
        message: str,
        *,
        cue: str | None = None,
        level: str = "info",
    ) -> None:
        self._set_state(
            "FINISHED",
            running=False,
            halt_reason=reason,
            message=message,
        )
        self._log(level.upper(), f"Auto-Converge finished ({reason}): {message}")
        if cue:
            self._play_cue(cue)
        self._emit("finished", level=level, notify=True, refresh=True)

    def _abort_inflight_capture(self) -> None:
        """Abort any un-finished OSLTT or Bridge capture without touching previously ingested runs."""
        try:
            osnap = self._get_osltt_snapshot()
            if getattr(osnap, "state", "") in ("ARMED", "RUNNING"):
                self._stop_osltt(save=False)
        except Exception:
            pass
        try:
            if self._is_bridge_active():
                self._stop_bridge(ingest=False)
        except Exception:
            pass

    def _check_precision_and_decide(self, cfg: AutoConvergeConfig) -> tuple[bool, str | None, str]:
        """
        Evaluate Precision Advisor for cfg.case_id and update snapshot.
        Returns (should_stop, halt_reason, human_message).
        """
        self._set_state("CHECKING_PRECISION", message="Evaluating Precision Advisor...")
        suff = self._evaluate_precision(cfg.case_id, cfg.target_precision_ms) or {}
        status = str(suff.get("status") or "insufficient_runs")
        run_count = int(suff.get("run_count") or 0)
        moe = suff.get("moe_95_ms")
        moe_f = float(moe) if moe is not None else None

        self._set_state(
            "CHECKING_PRECISION",
            completed_runs=run_count,
            current_moe_ms=moe_f,
            clear_moe=(moe_f is None),
            sufficiency_status=status,
        )

        if status == "converged" and run_count >= 3:
            ci_txt = f"±{moe_f:.2f} ms" if moe_f is not None else "target met"
            return True, "converged", f"Converged after {run_count} runs (95% CI {ci_txt} ≤ ±{cfg.target_precision_ms:g} ms)"

        if status == "systemic_drift":
            guidance = str(suff.get("guidance") or "Monotonic drift detected — check thermals/clocks.")
            return True, "systemic_drift", f"Halted on systemic drift after {run_count} runs: {guidance}"

        if run_count >= cfg.max_runs:
            ci_txt = f"±{moe_f:.2f} ms" if moe_f is not None else "n/a"
            return True, "max_runs_reached", f"Reached max run cap ({run_count}/{cfg.max_runs}, 95% CI {ci_txt})"

        return False, None, ""

    def _sleep_interruptible(self, seconds: float) -> bool:
        """Sleep up to `seconds`, returning True immediately if stop_event was triggered."""
        if seconds <= 0:
            return self._stop_event.is_set()
        return self._stop_event.wait(timeout=seconds)

    def _finish_from_precision(self, halt_reason: str, halt_msg: str) -> None:
        cue = "converged" if halt_reason == "converged" else ("warn" if halt_reason == "systemic_drift" else "stopped")
        lvl = "positive" if halt_reason == "converged" else ("warning" if halt_reason == "systemic_drift" else "info")
        self._finish(halt_reason, halt_msg, cue=cue, level=lvl)

    def _bridge_failure_reason(self, default_msg: str) -> str | None:
        bsnap = self._get_bridge_snapshot()
        bstate = getattr(bsnap, "state", "IDLE")
        if bstate == "ERROR" or (not self._is_bridge_active() and bstate == "IDLE"):
            return str(getattr(bsnap, "last_error", None) or getattr(bsnap, "stop_reason", None) or default_msg)
        return None

    def _poll_osltt_terminal_event(self, ev_seq: int) -> tuple[int, str | None]:
        ev_seq, evs = self._events_after(ev_seq)
        outcome: str | None = None
        for ev in evs:
            if ev.get("source") == "OSLTT_SERIAL" and ev.get("kind") in ("run_saved", "run_empty", "aborted", "error"):
                outcome = str(ev.get("kind"))
        return ev_seq, outcome

    def _events_after(self, seq: int) -> tuple[int, list[dict[str, Any]]]:
        if self._events is None or not hasattr(self._events, "since"):
            return seq, []
        return self._events.since(seq)

    def _latest_seq(self) -> int:
        if self._events is None or not hasattr(self._events, "latest_seq"):
            return 0
        return int(self._events.latest_seq())

    def _run_loop(self, cfg: AutoConvergeConfig) -> None:
        poll_s = max(0.005, float(cfg.poll_interval_s))
        try:
            # Initial precision check before arming any hardware
            should_stop, halt_reason, halt_msg = self._check_precision_and_decide(cfg)
            if should_stop and halt_reason is not None:
                self._finish_from_precision(halt_reason, halt_msg)
                return

            while not self._stop_event.is_set():
                next_run_num = self.snapshot().completed_runs + 1

                # 1. ARMING_BRIDGE + TOGGLING_LS_ON + WAITING_LOCK
                if cfg.use_bridge:
                    self._set_state("ARMING_BRIDGE", message=f"Run {next_run_num}/{cfg.max_runs}: Arming PresentMon Bridge...")
                    try:
                        bsnap = self._get_bridge_snapshot()
                        already_locked = (
                            self._is_bridge_active()
                            and getattr(bsnap, "case_id", None) == cfg.case_id
                            and getattr(bsnap, "state", None) == "LOCKED"
                        )
                        if not already_locked:
                            if self._is_bridge_active():
                                self._stop_bridge(ingest=False)
                            self._start_bridge(
                                cfg.case_id,
                                cfg.bridge_process,
                                require_fullscreen=cfg.bridge_require_fullscreen,
                                wait_for_start=True,
                            )
                    except Exception as exc:
                        self._finish("bridge_error", f"Failed arming PresentMon Bridge: {exc}", cue="warn", level="negative")
                        return

                    # Brief probe to see if the target swapchain is already presenting/locked before sending LS hotkey
                    if cfg.reset_ls_between_runs:
                        probe_deadline = time.monotonic() + max(0.0, float(cfg.lock_probe_s))
                        while time.monotonic() < probe_deadline:
                            if self._stop_event.is_set():
                                self._abort_inflight_capture()
                                self._finish("user_aborted", "Stopped by user (existing runs preserved)")
                                return
                            if getattr(self._get_bridge_snapshot(), "state", None) == "LOCKED":
                                break
                            self._stop_event.wait(min(poll_s, max(0.005, probe_deadline - time.monotonic())))

                        if getattr(self._get_bridge_snapshot(), "state", None) != "LOCKED":
                            self._set_state(
                                "TOGGLING_LS_ON",
                                message=f"Run {next_run_num}/{cfg.max_runs}: Sending LS hotkey ({cfg.ls_hotkey})...",
                            )
                            try:
                                self._send_hotkey(cfg.ls_hotkey)
                                self._log("INFO", f"Auto-Converge sent LS start hotkey '{cfg.ls_hotkey}'")
                            except Exception as exc:
                                self._abort_inflight_capture()
                                self._finish("bridge_error", f"Failed sending LS hotkey '{cfg.ls_hotkey}': {exc}", cue="warn", level="negative")
                                return

                    # Wait for PresentMon Bridge lock-on
                    self._set_state(
                        "WAITING_LOCK",
                        message=f"Run {next_run_num}/{cfg.max_runs}: Waiting for Bridge lock ({cfg.bridge_process})...",
                    )
                    lock_deadline = time.monotonic() + max(0.1, float(cfg.lock_timeout_s))
                    locked_ok = False
                    while time.monotonic() < lock_deadline:
                        if self._stop_event.is_set():
                            self._abort_inflight_capture()
                            self._finish("user_aborted", "Stopped by user (existing runs preserved)")
                            return
                        bsnap = self._get_bridge_snapshot()
                        bstate = getattr(bsnap, "state", "IDLE")
                        if bstate in ("LOCKED", "RECORDING"):
                            locked_ok = True
                            break
                        err_txt = self._bridge_failure_reason("Bridge exited before lock")
                        if err_txt is not None:
                            self._abort_inflight_capture()
                            self._finish("bridge_error", f"PresentMon Bridge error before lock: {err_txt}", cue="warn", level="negative")
                            return
                        self._stop_event.wait(poll_s)

                    if not locked_ok:
                        self._abort_inflight_capture()
                        self._finish(
                            "lock_timeout",
                            f"Timed out waiting for '{cfg.bridge_process}' swapchain lock ({cfg.lock_timeout_s:g}s)",
                            cue="warn",
                            level="warning",
                        )
                        return

                # 2. TRIGGERING_OSLTT (Arm OSLTT + Assisted chime or optional software trigger)
                ev_seq = self._latest_seq()
                self._set_state(
                    "TRIGGERING_OSLTT",
                    message=(
                        f"Run {next_run_num}/{cfg.max_runs}: Triggering OSLTT burst..."
                        if self._software_trigger_osltt is not None
                        else f"Run {next_run_num}/{cfg.max_runs}: Waiting for OSLTT button..."
                    ),
                )
                try:
                    self._arm_osltt(
                        cfg.case_id,
                        cfg.osltt_config,
                        title=f"Auto-Converge Run {next_run_num}",
                        note="Auto-Converge",
                        label_prefix=cfg.label_prefix,
                        save_csv_dir=cfg.save_csv_dir,
                    )
                except Exception as exc:
                    self._abort_inflight_capture()
                    self._finish("osltt_error", f"Failed arming OSLTT: {exc}", cue="warn", level="negative")
                    return

                if self._software_trigger_osltt is not None:
                    try:
                        self._software_trigger_osltt()
                    except Exception as exc:
                        self._abort_inflight_capture()
                        self._finish("osltt_error", f"Software OSLTT trigger failed: {exc}", cue="warn", level="negative")
                        return
                else:
                    # Assisted mode: chime clearly that both Bridge and OSLTT are ready for the physical button
                    self._play_cue("ready_button")

                # Wait for Shot #1 / RUNNING (or immediate completion on fast mocks)
                osltt_outcome: str | None = None
                while True:
                    if self._stop_event.is_set():
                        self._abort_inflight_capture()
                        self._finish("user_aborted", "Stopped by user (existing runs preserved)")
                        return

                    ev_seq, osltt_outcome = self._poll_osltt_terminal_event(ev_seq)
                    if osltt_outcome is not None:
                        break

                    osnap = self._get_osltt_snapshot()
                    ostate = getattr(osnap, "state", "DISCONNECTED")
                    if ostate == "RUNNING":
                        break
                    if ostate == "DISCONNECTED":
                        self._abort_inflight_capture()
                        self._finish("osltt_error", "OSLTT disconnected while armed", cue="warn", level="negative")
                        return
                    if ostate == "IDLE":
                        # Run already transitioned back to IDLE without an EventBus event
                        osltt_outcome = "idle_done"
                        break

                    if cfg.use_bridge:
                        err_txt = self._bridge_failure_reason("Bridge stopped while waiting")
                        if err_txt is not None:
                            self._abort_inflight_capture()
                            self._finish("bridge_error", f"PresentMon Bridge stopped before OSLTT trigger ({err_txt})", cue="warn", level="warning")
                            return

                    self._stop_event.wait(poll_s)

                # 3. RECORDING (wait for OSLTT burst to finish)
                if osltt_outcome is None:
                    self._set_state("RECORDING", message=f"Run {next_run_num}/{cfg.max_runs}: Capturing OSLTT burst...")
                    while True:
                        if self._stop_event.is_set():
                            self._abort_inflight_capture()
                            self._finish("user_aborted", "Stopped by user (existing runs preserved)")
                            return

                        ev_seq, osltt_outcome = self._poll_osltt_terminal_event(ev_seq)
                        if osltt_outcome is not None:
                            break

                        osnap = self._get_osltt_snapshot()
                        ostate = getattr(osnap, "state", "DISCONNECTED")
                        if ostate == "DISCONNECTED":
                            self._abort_inflight_capture()
                            self._finish("osltt_error", "OSLTT disconnected during capture", cue="warn", level="negative")
                            return
                        if ostate == "IDLE":
                            osltt_outcome = "idle_done"
                            break

                        self._stop_event.wait(poll_s)

                if osltt_outcome in ("run_empty", "aborted", "error"):
                    self._abort_inflight_capture()
                    self._finish(
                        "osltt_error",
                        f"OSLTT run ended without valid shots ({osltt_outcome})",
                        cue="warn",
                        level="warning",
                    )
                    return

                # 4. INGESTING (wait for PresentMon Bridge flush & SQLite ingest to finish)
                self._set_state("INGESTING", message=f"Run {next_run_num}/{cfg.max_runs}: Flushing & ingesting run...")
                if cfg.use_bridge:
                    ingest_deadline = time.monotonic() + max(0.5, float(cfg.ingest_timeout_s))
                    while self._is_bridge_active() and time.monotonic() < ingest_deadline:
                        if self._stop_event.is_set():
                            self._finish("user_aborted", "Stopped by user (existing runs preserved)")
                            return
                        self._stop_event.wait(poll_s)

                    if self._is_bridge_active():
                        try:
                            self._stop_bridge(ingest=True)
                        except Exception:
                            pass
                        # Give stop a short window to finish flushing
                        extra_deadline = time.monotonic() + 2.0
                        while self._is_bridge_active() and time.monotonic() < extra_deadline:
                            self._stop_event.wait(poll_s)

                    bsnap = self._get_bridge_snapshot()
                    bstate = getattr(bsnap, "state", "IDLE")
                    bstop = str(getattr(bsnap, "stop_reason", "") or "")
                    bframes = int(getattr(bsnap, "frames", 0) or 0)
                    berr = getattr(bsnap, "last_error", None)

                    if bstate == "ERROR" or berr:
                        self._finish("bridge_error", f"PresentMon Bridge error: {berr or 'unknown'}", cue="warn", level="negative")
                        return
                    if bstop in EARLY_STOP_REASONS:
                        self._finish(
                            "bridge_error",
                            f"PresentMon Bridge stopped early ({bstop}) — scaling may have dropped mid-run.",
                            cue="warn",
                            level="warning",
                        )
                        return
                    if bframes <= 0:
                        self._finish(
                            "bridge_error",
                            f"PresentMon Bridge captured 0 frames ({bstop or 'empty'}) — halting loop.",
                            cue="warn",
                            level="warning",
                        )
                        return

                self._set_state("INGESTING", session_runs=self.snapshot().session_runs + 1)

                if self._stop_event.is_set():
                    self._finish("user_aborted", "Stopped by user (completed run saved)")
                    return

                # 5. Post-run Precision Check BEFORE cooldown/reset so we don't toggle LS after the final run
                should_stop, halt_reason, halt_msg = self._check_precision_and_decide(cfg)
                if should_stop and halt_reason is not None:
                    self._finish_from_precision(halt_reason, halt_msg)
                    return

                # 6. COOLDOWN (+ optional Lossless Scaling phase-reset unscale hotkey)
                if cfg.reset_ls_between_runs:
                    self._set_state(
                        "COOLDOWN",
                        message=f"Resetting LS ({cfg.ls_hotkey}) & cooling down ({cfg.cooldown_s:g}s)...",
                    )
                    try:
                        self._send_hotkey(cfg.ls_hotkey)
                        self._log("INFO", f"Auto-Converge sent LS reset hotkey '{cfg.ls_hotkey}' (phase reset)")
                    except Exception as exc:
                        self._finish("bridge_error", f"Failed sending LS reset hotkey '{cfg.ls_hotkey}': {exc}", cue="warn", level="negative")
                        return
                else:
                    self._set_state("COOLDOWN", message=f"Cooldown ({cfg.cooldown_s:g}s) before next run...")

                if self._sleep_interruptible(max(0.0, float(cfg.cooldown_s))):
                    self._finish("user_aborted", "Stopped by user during cooldown (existing runs preserved)")
                    return

                # In watch-folder mode (no bridge TOGGLING_LS_ON stage), toggle LS back ON after cooldown
                if cfg.reset_ls_between_runs and not cfg.use_bridge:
                    self._set_state(
                        "TOGGLING_LS_ON",
                        message=f"Re-enabling LS ({cfg.ls_hotkey}) before next run...",
                    )
                    try:
                        self._send_hotkey(cfg.ls_hotkey)
                        self._log("INFO", f"Auto-Converge re-enabled LS via '{cfg.ls_hotkey}' (watch-folder mode)")
                    except Exception as exc:
                        self._finish("bridge_error", f"Failed re-enabling LS hotkey '{cfg.ls_hotkey}': {exc}", cue="warn", level="negative")
                        return

            self._finish("user_aborted", "Stopped by user (existing runs preserved)")
        except Exception as exc:
            self._abort_inflight_capture()
            self._finish("bridge_error", f"Auto-Converge unexpected error: {exc}", cue="warn", level="negative")
