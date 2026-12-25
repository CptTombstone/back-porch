from __future__ import annotations

import asyncio
from dataclasses import dataclass
import inspect
import logging
import time
from typing import Any, Callable


_log = logging.getLogger("latency_lab.refresh")


@dataclass(frozen=True)
class RefreshBatch:
    """Coalesced batch of pending UI data refreshes."""

    case_ids: frozenset[int]
    structural: bool = False
    deck_refresh: bool = False
    focus_case: bool = False
    trigger_count: int = 1


class CoalescedRefreshable:
    """
    Per-refreshable re-entrancy & concurrency guard.

    Ensures no two callbacks/coroutines can invoke `.refresh()` concurrently on
    the same NiceGUI `@ui.refreshable` container:
      - Multiple calls arriving before the scheduled refresh starts collapse into 1 pass.
      - Any call arriving while a refresh is actively executing queues at most 1 follow-up pass
        once the active refresh completes, preventing overlapping/out-of-order WebSocket updates.
    """

    def __init__(
        self,
        refresh_fn: Callable[[], Any],
        *,
        use_event_loop: bool = True,
        on_complete: Callable[[], None] | None = None,
        is_alive: Callable[[], bool] | None = None,
    ) -> None:
        self._refresh_fn = refresh_fn
        self._use_event_loop = bool(use_event_loop)
        self._on_complete = on_complete
        self._is_alive = is_alive
        self._in_flight = False
        self._executing = False
        self._rerun_requested = False
        self._task: asyncio.Task[None] | None = None
        self.call_count = 0

    def _targets_alive(self) -> bool:
        if self._is_alive is None:
            return True
        try:
            return bool(self._is_alive())
        except Exception:
            return True

    @property
    def in_flight(self) -> bool:
        return self._in_flight

    async def wait_idle(self) -> None:
        """Await any currently scheduled async refresh task (useful in tests)."""
        while self._task is not None and not self._task.done():
            await self._task

    def _run_on_complete(self) -> None:
        if self._on_complete is None:
            return
        try:
            self._on_complete()
        except Exception:
            _log.debug("CoalescedRefreshable on_complete hook failed", exc_info=True)

    async def _run_async_loop(self) -> None:
        try:
            while True:
                if not self._targets_alive():
                    break
                self._rerun_requested = False
                self._executing = True
                self.call_count += 1
                try:
                    res = self._refresh_fn()
                    if inspect.isawaitable(res):
                        await res
                except RuntimeError as exc:
                    if "deleted" in str(exc).lower():
                        break
                    _log.warning("CoalescedRefreshable refresh error: %s", exc, exc_info=True)
                    break
                except Exception:
                    _log.warning("CoalescedRefreshable refresh failed", exc_info=True)
                    break
                self._executing = False
                if not self._rerun_requested:
                    self._run_on_complete()
                    break
        finally:
            self._executing = False
            self._in_flight = False
            self._rerun_requested = False
            self._task = None

    def __call__(self) -> None:
        if self._in_flight:
            if self._executing:
                self._rerun_requested = True
            return

        loop: asyncio.AbstractEventLoop | None = None
        if self._use_event_loop:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

        if loop is not None and loop.is_running():
            self._in_flight = True
            self._executing = False
            self._rerun_requested = False
            self._task = loop.create_task(self._run_async_loop())
            return

        self._in_flight = True
        try:
            while True:
                if not self._targets_alive():
                    break
                self._rerun_requested = False
                self._executing = True
                self.call_count += 1
                self._refresh_fn()
                self._executing = False
                if not self._rerun_requested:
                    self._run_on_complete()
                    break
        finally:
            self._executing = False
            self._in_flight = False
            self._rerun_requested = False


def _refreshable_has_live_targets(refreshable_fn: Any) -> bool:
    """Return False when a NiceGUI `@ui.refreshable` only holds deleted target containers."""
    targets = getattr(refreshable_fn, "targets", None)
    if targets is None:
        return True
    if not targets:
        return False
    return any(
        not getattr(getattr(t, "container", None), "is_deleted", False)
        for t in targets
    )


def guard_refreshable(
    refreshable_fn: Any,
    *,
    on_complete: Callable[[], None] | None = None,
) -> CoalescedRefreshable:
    """Wrap a NiceGUI `@ui.refreshable` function's `.refresh` method with a re-entrancy & liveness guard."""
    target = getattr(refreshable_fn, "refresh", refreshable_fn)
    is_alive = (
        (lambda fn=refreshable_fn: _refreshable_has_live_targets(fn))
        if hasattr(refreshable_fn, "targets")
        else None
    )
    return CoalescedRefreshable(target, on_complete=on_complete, is_alive=is_alive)


class PostRunRefreshCoalescer:
    """
    Coalesces rapid post-capture UI refresh triggers (e.g. OSLTT completion followed
    ~200 ms later by PresentMon Bridge pairing and/or Auto-Converge state transition)
    into a single scoped UI refresh invocation.

    Timing policy:
      - Normal ingest trigger: debounced by `default_delay_s` (default 0.28s).
      - OSLTT finish while PresentMon Bridge is actively stopping/pairing (`awaiting_pair=True`):
        holds up to `pair_wait_s` (default 0.65s) so the paired bridge write merges into one flush.
      - Paired bridge completion (`pair_completed=True`): clears the hold and pulls the deadline
        in to `paired_settle_s` (default 0.06s) so both OSLTT + PresentMon (plus any trailing
        Auto-Converge event) render together in ONE single refresh.
      - Explicit immediate trigger (`immediate=True`): flushes synchronously (still guarded
        against re-entrancy).
    """

    def __init__(
        self,
        on_flush: Callable[[RefreshBatch], Any],
        *,
        default_delay_s: float = 0.28,
        pair_wait_s: float = 0.65,
        paired_settle_s: float = 0.06,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._on_flush = on_flush
        self._default_delay_s = max(0.0, float(default_delay_s))
        self._pair_wait_s = max(self._default_delay_s, float(pair_wait_s))
        self._paired_settle_s = max(0.0, float(paired_settle_s))
        self._clock = clock

        self._pending = False
        self._pending_case_ids: set[int] = set()
        self._pending_structural = False
        self._pending_deck = False
        self._pending_focus = False
        self._pending_triggers = 0
        self._waiting_for_pair = False
        self._deadline: float | None = None

        self._in_flight = False
        self.flush_count = 0

    @property
    def has_pending(self) -> bool:
        return self._pending

    @property
    def waiting_for_pair(self) -> bool:
        return self._waiting_for_pair

    @property
    def deadline(self) -> float | None:
        return self._deadline

    def request(
        self,
        *,
        case_id: int | None = None,
        case_ids: set[int] | list[int] | tuple[int, ...] | None = None,
        structural: bool = False,
        deck_refresh: bool = False,
        focus_case: bool = False,
        awaiting_pair: bool = False,
        pair_completed: bool = False,
        immediate: bool = False,
        delay_s: float | None = None,
    ) -> bool:
        """
        Queue a scoped refresh request. Returns True if a flush executed immediately.
        """
        now = float(self._clock())
        self._pending = True
        self._pending_triggers += 1
        if case_id is not None:
            self._pending_case_ids.add(int(case_id))
        if case_ids:
            for cid in case_ids:
                if cid is not None:
                    self._pending_case_ids.add(int(cid))
        if structural:
            self._pending_structural = True
        if deck_refresh:
            self._pending_deck = True
        if focus_case:
            self._pending_focus = True

        if immediate:
            self._waiting_for_pair = False
            self._deadline = now
            return self._execute_flush()

        if awaiting_pair:
            self._waiting_for_pair = True
            target = now + (float(delay_s) if delay_s is not None else self._pair_wait_s)
            self._deadline = target if self._deadline is None else max(self._deadline, target)
            return False

        if pair_completed:
            self._waiting_for_pair = False
            target = now + (float(delay_s) if delay_s is not None else self._paired_settle_s)
            self._deadline = target if self._deadline is None else min(self._deadline, target)
            return False

        if self._waiting_for_pair:
            # Stay within the active pair-wait hold; extend only if an explicit longer delay was requested.
            if delay_s is not None:
                target = now + float(delay_s)
                self._deadline = target if self._deadline is None else max(self._deadline, target)
            return False

        eff_delay = self._default_delay_s if delay_s is None else max(0.0, float(delay_s))
        target = now + eff_delay
        self._deadline = target if self._deadline is None else min(self._deadline, target)
        return False

    def notify_pair_ended(self) -> None:
        """
        Called when a background pairing source (e.g. PresentMon Bridge) exits without
        ingesting frames (empty/error/aborted), releasing any active pair-wait hold early.
        """
        if not self._pending or not self._waiting_for_pair:
            return
        now = float(self._clock())
        self._waiting_for_pair = False
        target = now + self._paired_settle_s
        self._deadline = target if self._deadline is None else min(self._deadline, target)

    def tick(self, now: float | None = None) -> bool:
        """Flush pending work if the coalescing deadline has elapsed. Returns True if flushed."""
        if not self._pending or self._in_flight:
            return False
        cur = float(self._clock()) if now is None else float(now)
        if self._deadline is None or cur >= self._deadline:
            return self._execute_flush()
        return False

    def flush_now(self) -> bool:
        """Force an immediate flush of any pending batch (respecting re-entrancy guard)."""
        if not self._pending:
            return False
        return self._execute_flush()

    def clear(self) -> None:
        """Discard any pending refresh state."""
        self._pending = False
        self._pending_case_ids.clear()
        self._pending_structural = False
        self._pending_deck = False
        self._pending_focus = False
        self._pending_triggers = 0
        self._waiting_for_pair = False
        self._deadline = None

    def _take_batch(self) -> RefreshBatch:
        batch = RefreshBatch(
            case_ids=frozenset(self._pending_case_ids),
            structural=self._pending_structural,
            deck_refresh=self._pending_deck,
            focus_case=self._pending_focus,
            trigger_count=self._pending_triggers,
        )
        self.clear()
        return batch

    def _execute_flush(self) -> bool:
        if self._in_flight or not self._pending:
            return False
        self._in_flight = True
        flushed_any = False
        try:
            while self._pending:
                # If a follow-up request arrived during flush with a future deadline, defer it to tick().
                if flushed_any and self._deadline is not None and self._deadline > float(self._clock()):
                    break
                batch = self._take_batch()
                self.flush_count += 1
                flushed_any = True
                self._on_flush(batch)
        finally:
            self._in_flight = False
        return flushed_any
