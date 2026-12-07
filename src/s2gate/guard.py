"""Live mid-run budget guard for System 1 execution (tokens, time, steps, loops)."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from s2gate.backends.decision import ProgressScore
    from s2gate.orchestrator import AgentAttempt

AbortReason = Literal[
    "token_cap", "time_cap", "step_cap", "loop_detected", "semantic_abort", "manual"
]


@runtime_checkable
class ProgressScorer(Protocol):
    """Decision client interface capable of scoring mid-run trajectory progress."""

    async def score_progress(self, goal: str, snapshot: str) -> ProgressScore: ...


class System1AbortError(RuntimeError):
    """Raised when `System1Guard` aborts an active local attempt before completion."""

    def __init__(
        self,
        decided_by: AbortReason,
        reason: str,
        *,
        tokens_out: int = 0,
        steps: int = 0,
        seconds: float = 0.0,
        partial_diff: str = "",
    ) -> None:
        super().__init__(reason)
        self.decided_by = decided_by
        self.reason = reason
        self.tokens_out = tokens_out
        self.steps = steps
        self.seconds = seconds
        self.partial_diff = partial_diff


class System1Guard:
    """Thread-safe budget monitor for terminating runaway local attempts mid-run."""

    def __init__(
        self,
        *,
        max_output_tokens: int = 0,
        max_seconds: float = 0.0,
        max_steps: int = 0,
        max_repeated_actions: int = 0,
        on_abort: Callable[[System1AbortError], None] | None = None,
    ) -> None:
        self.max_output_tokens = max(0, int(max_output_tokens))
        self.max_seconds = max(0.0, float(max_seconds))
        self.max_steps = max(0, int(max_steps))
        self.max_repeated_actions = max(0, int(max_repeated_actions))

        self._lock = threading.Lock()
        self._started = time.monotonic()
        self.tokens_out = 0
        self.steps = 0
        self._last_action = ""
        self._repeat_streak = 0
        self.aborted = False
        self.abort_error: System1AbortError | None = None
        self.progress_checks: list[ProgressScore] = []
        self.progress_input_tokens: int = 0
        self.cancel_thread_event = threading.Event()
        self._async_events: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self._abort_callbacks: list[Callable[[System1AbortError], None]] = []
        if on_abort is not None:
            self._abort_callbacks.append(on_abort)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._started)

    def get_async_cancel_event(self) -> asyncio.Event:
        """Return an `asyncio.Event` bound to the current loop that sets upon abort."""
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        with self._lock:
            if self.aborted:
                ev.set()
            else:
                self._async_events.append((loop, ev))
        return ev

    def add_abort_callback(self, cb: Callable[[System1AbortError], None]) -> None:
        """Register a callback fired once on abort (or immediately if already aborted)."""
        existing: System1AbortError | None = None
        with self._lock:
            if self.aborted:
                existing = self.abort_error
            else:
                self._abort_callbacks.append(cb)
        if existing is not None:
            try:
                cb(existing)
            except Exception:
                pass

    def _trip_locked(
        self,
        decided_by: AbortReason,
        reason: str,
        *,
        partial_diff: str = "",
    ) -> tuple[
        System1AbortError,
        list[tuple[asyncio.AbstractEventLoop, asyncio.Event]],
        list[Callable[[System1AbortError], None]],
    ]:
        if self.aborted and self.abort_error is not None:
            return self.abort_error, [], []
        err = System1AbortError(
            decided_by,
            reason,
            tokens_out=self.tokens_out,
            steps=self.steps,
            seconds=round(self.elapsed_seconds, 3),
            partial_diff=partial_diff,
        )
        self.aborted = True
        self.abort_error = err
        self.cancel_thread_event.set()
        async_events = list(self._async_events)
        self._async_events.clear()
        callbacks = list(self._abort_callbacks)
        return err, async_events, callbacks

    @staticmethod
    def _notify_abort(
        err: System1AbortError,
        async_events: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]],
        callbacks: list[Callable[[System1AbortError], None]],
    ) -> None:
        for loop, ev in async_events:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass
        for cb in callbacks:
            try:
                cb(err)
            except Exception:
                pass

    def record(
        self,
        *,
        tokens_out: int = 0,
        steps: int = 0,
        action: str | None = None,
        raise_on_abort: bool = True,
    ) -> bool:
        """Update counters/action streak and trigger abort if any budget cap is exceeded."""
        tripped: tuple[AbortReason, str] | None = None
        err_to_notify: System1AbortError | None = None
        async_events: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        callbacks: list[Callable[[System1AbortError], None]] = []
        existing_err: System1AbortError | None = None

        with self._lock:
            self.tokens_out += max(0, int(tokens_out))
            self.steps += max(0, int(steps))
            if action is not None:
                cleaned = action.strip()
                if cleaned:
                    if cleaned == self._last_action:
                        self._repeat_streak += 1
                    else:
                        self._last_action = cleaned
                        self._repeat_streak = 1

            if self.aborted and self.abort_error is not None:
                existing_err = self.abort_error
            else:
                elapsed = self.elapsed_seconds
                if self.max_output_tokens > 0 and self.tokens_out > self.max_output_tokens:
                    tripped = (
                        "token_cap",
                        f"output tokens ({self.tokens_out}) exceeded cap of {self.max_output_tokens}",
                    )
                elif self.max_steps > 0 and self.steps > self.max_steps:
                    tripped = (
                        "step_cap",
                        f"steps ({self.steps}) exceeded cap of {self.max_steps}",
                    )
                elif self.max_seconds > 0 and elapsed > self.max_seconds:
                    tripped = (
                        "time_cap",
                        f"elapsed time ({elapsed:.1f}s) exceeded cap of {self.max_seconds:.1f}s",
                    )
                elif self.max_repeated_actions > 0 and self._repeat_streak >= self.max_repeated_actions:
                    tripped = (
                        "loop_detected",
                        f"repeated identical action {self._repeat_streak} times "
                        f"(cap {self.max_repeated_actions})",
                    )

                if tripped is not None:
                    err_to_notify, async_events, callbacks = self._trip_locked(
                        tripped[0], tripped[1]
                    )
                    existing_err = err_to_notify

        if err_to_notify is not None:
            self._notify_abort(err_to_notify, async_events, callbacks)

        if existing_err is not None:
            if raise_on_abort:
                raise existing_err
            return False
        return True

    def check(self) -> None:
        """Raise `System1AbortError` immediately if already aborted or past `max_seconds`."""
        err_to_notify: System1AbortError | None = None
        async_events: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        callbacks: list[Callable[[System1AbortError], None]] = []
        existing_err: System1AbortError | None = None

        with self._lock:
            if self.aborted and self.abort_error is not None:
                existing_err = self.abort_error
            else:
                elapsed = self.elapsed_seconds
                if self.max_seconds > 0 and elapsed > self.max_seconds:
                    err_to_notify, async_events, callbacks = self._trip_locked(
                        "time_cap",
                        f"elapsed time ({elapsed:.1f}s) exceeded cap of {self.max_seconds:.1f}s",
                    )
                    existing_err = err_to_notify

        if err_to_notify is not None:
            self._notify_abort(err_to_notify, async_events, callbacks)

        if existing_err is not None:
            raise existing_err

    def abort(
        self,
        decided_by: AbortReason = "manual",
        reason: str = "aborted by guard",
        *,
        partial_diff: str = "",
    ) -> System1AbortError:
        """Trip the guard manually and notify any waiters/callbacks idempotently."""
        newly_tripped = False
        with self._lock:
            was_aborted = self.aborted
            err, async_events, callbacks = self._trip_locked(
                decided_by, reason, partial_diff=partial_diff
            )
            newly_tripped = not was_aborted
        if newly_tripped:
            self._notify_abort(err, async_events, callbacks)
        return err

    def to_aborted_attempt(self, *, diff: str = "") -> AgentAttempt:
        """Build an unfinished `AgentAttempt` snapshot from the guard's counters."""
        from s2gate.orchestrator import AgentAttempt

        with self._lock:
            err = self.abort_error
            decided_by = err.decided_by if err is not None else "manual"
            final_diff = diff or (err.partial_diff if err is not None else "")
            return AgentAttempt(
                diff=final_diff,
                completed=False,
                exit_status=f"Aborted:{decided_by}",
                steps=self.steps,
                tokens_out=self.tokens_out,
                seconds=round(self.elapsed_seconds, 3),
                error=err.reason if err is not None else "",
            )

    async def check_progress(
        self,
        scorer: ProgressScorer,
        *,
        goal: str,
        snapshot: str,
        max_risk: float = 0.70,
        metric: Literal["progress", "will_fail", "combined"] = "progress",
        raise_on_abort: bool = True,
    ) -> ProgressScore:
        """Score an in-flight trajectory snapshot and abort if semantic risk >= `max_risk`."""
        self.check()
        result = await scorer.score_progress(goal, snapshot)
        if metric == "will_fail":
            risk = result.will_fail
        elif metric == "combined":
            risk = result.combined_risk
        else:
            risk = result.progress_risk

        usage = result.usage if isinstance(result.usage, dict) else {}
        in_tok = usage.get("input_tokens")
        err_to_notify: System1AbortError | None = None
        async_events: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        callbacks: list[Callable[[System1AbortError], None]] = []
        existing_err: System1AbortError | None = None

        with self._lock:
            self.progress_checks.append(result)
            if isinstance(in_tok, (int, float)) and not isinstance(in_tok, bool) and in_tok > 0:
                self.progress_input_tokens += int(in_tok)
            if self.aborted and self.abort_error is not None:
                existing_err = self.abort_error
            elif risk >= max_risk:
                reason = (
                    f"semantic progress {metric} risk {risk:.2f} >= {max_risk:.2f} "
                    f"(progress={result.progress_score:.2f}/4, will_fail={result.will_fail:.2f})"
                )
                err_to_notify, async_events, callbacks = self._trip_locked("semantic_abort", reason)
                existing_err = err_to_notify

        if err_to_notify is not None:
            self._notify_abort(err_to_notify, async_events, callbacks)

        if existing_err is not None and raise_on_abort:
            raise existing_err
        return result
