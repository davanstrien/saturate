"""The adaptive middle, transport-agnostic first.

AdaptiveLimiter — window + controller behind slot()/observe(): a drop-in for a
fixed asyncio.Semaphore in someone else's stack (datatrove's InferenceRunner, a
DataDesigner-style admission seam). It never touches HTTP.

AdaptiveClient — AdaptiveLimiter + the HTTP transport (retry ladder, breaker):
`await client.send(request)` with everything handled (`post()` remains a compat wrapper).

through() — the pipeline itself — lives in saturate/pipeline.py (docs/pipeline.md).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import math
import random
import statistics
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Generator, Mapping
from decimal import Decimal
from fractions import Fraction
from typing import Any, Literal

import anyio

from saturate import settings, transport
from saturate.controller import TICK_S, Auto, Fixed, Obs, TokenMetric
from saturate.controller_v2 import AttemptEvent, EventController
from saturate.http import HttpClient, Timeouts
from saturate.telemetry import Tick, tick_record
from saturate.transport import (
    Attempt,
    Breaker,
    Failure,
    FatalTransportError,
    Request,
    Response,
    call_endpoint,
    coerce_request,
)

log = logging.getLogger(__name__)


@dataclasses.dataclass(slots=True)
class _TickCounts:
    """What the attempts reported since the last tick."""

    successes: int = 0
    clean_successes: int = 0  # first-attempt completions (never retried)
    completion_tokens: int = 0
    prompt_tokens: int = 0
    comp_token_successes: int = 0  # successes reporting positive completion tokens
    prompt_token_successes: int = 0  # successes reporting positive prompt tokens
    explicit_zero_token_successes: int = 0  # successes explicitly reporting 0 tokens
    token_successes: int = 0  # successes that reported any token count (even 0)
    backpressure: int = 0  # rows, not attempts: each row reports its pressure once
    retries: int = 0
    failed: int = 0  # permanent row failures committed during this tick
    err_429: int = 0
    err_5xx: int = 0
    err_4xx: int = 0
    err_timeout: int = 0
    latencies: list[float] = dataclasses.field(default_factory=list)


_RUN_LATENCY_RESERVOIR = 4096


def _new_run_id() -> str:
    return f"{int(time.time())}-{uuid.uuid4().hex[:8]}"


def _is_timeout_kind(error_kind: str | None) -> bool:
    if error_kind is None:
        return False
    low = error_kind.lower()
    return low == "http 408" or "timeout" in low or "timedout" in low


def _percentile(ordered: list[float], q: float) -> float:
    idx = min(len(ordered) - 1, max(0, int(q * len(ordered) + 0.999999) - 1))
    return ordered[idx]


@dataclasses.dataclass(slots=True)
class Done:
    """One completed row: out is the parse result on success, None on error."""

    id: str
    row: dict[str, Any]
    out: dict[str, Any] | None
    error: str | None
    usage: dict[str, Any] = dataclasses.field(default_factory=dict)
    finish_reasons: tuple[str, ...] = ()
    error_kind: str | None = None


_ACTIVE_EVENT_CONTROLLERS: set[int] = set()
_ACTIVE_CTRL_LOCK = threading.Lock()


def _is_event_controller(window: object) -> bool:
    """Single validator for the event-driven `EventController` protocol."""
    return not isinstance(window, type) and isinstance(window, EventController)


class _LimiterWireEvents:
    """Bridges per-wire-attempt transport events to an `EventController` and `AdaptiveLimiter`.

    Owns wire-attempt admission (`_live_wire < limit` and `now >= paused_until`) so retries
    cannot bypass a shrunk concurrency limit, pause waits happen before multipart open and
    retry-budget accounting, and custom controller exceptions fail the run fatally."""

    __slots__ = ("_ctrl", "_limiter", "_live_wire", "_notified_breaker_opens", "_wake")

    def __init__(self, limiter: AdaptiveLimiter, ctrl: EventController) -> None:
        self._limiter = limiter
        self._ctrl = ctrl
        self._live_wire = 0
        self._notified_breaker_opens = 0
        self._wake = asyncio.Event()

    def reset_wire_state(self, breaker_opens: int = 0) -> None:
        self._live_wire = 0
        self._notified_breaker_opens = breaker_opens
        self._pulse()

    def _pulse(self) -> None:
        self._wake.set()
        self._wake = asyncio.Event()

    def _call_ctrl(self, name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except FatalTransportError:
            raise
        except Exception as exc:
            raise FatalTransportError(f"controller.{name} failed: {exc!r}") from exc

    def _validate_limit(self, val: Any, source: str) -> int:
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise FatalTransportError(f"controller.{source} must be an int >= 1, got {val!r}")
        return val

    def _read_limit(self) -> int:
        val = self._call_ctrl("limit", lambda: self._ctrl.limit)
        return self._validate_limit(val, "limit")

    def _read_paused_until(self) -> float:
        val = self._call_ctrl("paused_until", lambda: self._ctrl.paused_until)
        bad = (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or math.isnan(val)
            or (math.isinf(val) and val > 0)
        )
        if bad:
            raise FatalTransportError(f"controller.paused_until must be <= finite float, got {val!r}")
        return float(val)

    def _start_checked(self, now: float | None = None) -> object:
        t = time.monotonic() if now is None else now
        ep = self._call_ctrl("on_start", self._ctrl.on_start, t)
        self._live_wire += 1
        return ep

    def _record_reason(self, reason: str) -> None:
        prev = self._limiter._tick_event_reason
        if reason.startswith("cut:") or prev is None or (not prev.startswith("cut:") and reason != "hold"):
            self._limiter._tick_event_reason = reason

    async def _sleep_wake(self, ev: asyncio.Event, wait_s: float | None) -> None:
        if ev.is_set():
            return
        if wait_s is None:
            await ev.wait()
        else:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(ev.wait(), max(0.0, wait_s))

    async def acquire_wire(
        self,
        *,
        is_retry: bool,
        remaining: float,
        breaker: Breaker,
        is_trial: bool,
        slot_epoch: int,
    ) -> tuple[object, float]:
        if is_trial:
            self._limiter._check_loop_alive()
            return self._start_checked(), 0.0
        t0 = time.monotonic()
        while True:
            self._limiter._check_loop_alive()
            breaker.check_alive()
            if breaker.is_open or breaker.opens != slot_epoch:
                raise transport._Reacquire
            ev = self._wake
            now = time.monotonic()
            if is_retry and math.isfinite(remaining):
                rem_left = remaining - (now - t0)
                if rem_left <= 0.0:
                    raise transport._BudgetExpired
            lim = self._read_limit()
            paused_until = self._read_paused_until()
            pause_wait = paused_until - now
            if pause_wait <= 0.0 and self._live_wire < lim:
                ep = self._start_checked(now)
                return ep, max(0.0, now - t0)
            if is_retry and math.isfinite(remaining):
                rem_left = remaining - (now - t0)
                if rem_left <= 0.0 or (pause_wait > 0.0 and pause_wait >= rem_left):
                    raise transport._BudgetExpired
                wait_s: float | None = min(pause_wait, rem_left) if pause_wait > 0.0 else rem_left
            else:
                wait_s = pause_wait if pause_wait > 0.0 else None
            await self._sleep_wake(ev, wait_s)

    async def acquire_direct(self) -> object:
        while True:
            self._limiter._check_loop_alive()
            ev = self._wake
            now = time.monotonic()
            lim = self._read_limit()
            paused_until = self._read_paused_until()
            pause_wait = paused_until - now
            if pause_wait <= 0.0 and self._live_wire < lim:
                return self._start_checked(now)
            await self._sleep_wake(ev, pause_wait if pause_wait > 0.0 else None)

    def complete(
        self,
        epoch: object,
        latency_s: float,
        outcome: Literal["success", "rate_limited", "server_error", "client_error"],
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        retry_after_s: float | None = None,
        is_retry: bool = False,
    ) -> None:
        if self._live_wire > 0:
            self._live_wire -= 1
        prev_limit = self._limiter.limit
        new_limit = prev_limit
        try:
            ev = AttemptEvent(
                now=time.monotonic(),
                epoch=epoch,
                latency_s=latency_s,
                outcome=outcome,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                retry_after_s=retry_after_s,
                is_retry=is_retry,
            )
            new_limit = self._validate_limit(
                self._call_ctrl("on_complete", self._ctrl.on_complete, ev),
                "on_complete",
            )
            prop_limit = self._read_limit()
            if new_limit != prop_limit:
                raise FatalTransportError(
                    f"controller.on_complete returned {new_limit} but controller.limit is {prop_limit}"
                )
            self._limiter._capacity.total_tokens = new_limit
            if new_limit != prev_limit:
                raw_r = self._call_ctrl("last_reason", lambda: getattr(self._ctrl, "last_reason", "hold"))
                self._record_reason(str(raw_r))
        finally:
            if self._live_wire < new_limit or new_limit > prev_limit:
                self._pulse()

    def cancel(self, epoch: object) -> None:
        if self._live_wire > 0:
            self._live_wire -= 1
        if self._live_wire < self._limiter.limit:
            self._pulse()
        self._call_ctrl("on_cancel", self._ctrl.on_cancel, time.monotonic(), epoch)

    def on_breaker_open(self, opens_epoch: int) -> None:
        if opens_epoch <= self._notified_breaker_opens:
            return
        self._notified_breaker_opens = opens_epoch
        note_pause = getattr(self._ctrl, "note_pause", None)
        try:
            if callable(note_pause):
                res = self._call_ctrl("note_pause", note_pause, time.monotonic())
                if res is not None:
                    new_limit = self._validate_limit(res, "note_pause")
                    prop_limit = self._read_limit()
                    if new_limit != prop_limit:
                        raise FatalTransportError(
                            f"controller.note_pause returned {new_limit} but controller.limit is {prop_limit}"
                        )
                    self._limiter._capacity.total_tokens = new_limit
                else:
                    self._limiter._capacity.total_tokens = self._read_limit()
            self._record_reason("hold:breaker")
        finally:
            self._pulse()


class _Slot:
    def __init__(self, limiter: AdaptiveLimiter):
        self._l = limiter
        self._entered = False  # a slot is entered once: the limiter keys its waiters by slot
        self._direct_epoch: object = None
        self._has_direct_epoch = False

    def _check(self):
        self._l._check_loop_alive()

    async def __aenter__(self) -> _Slot:
        await self.acquire()
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.release()

    async def acquire(self) -> None:
        """Wait for a free slot. `async with limiter.slot() as slot:` calls this and release()
        for you; call them directly to hand a slot from the task that acquired it to another task."""
        if self._entered:
            raise RuntimeError("a limiter slot is entered once; take a new one with limiter.slot()")
        self._check()  # before queueing on the window...
        self._entered = True
        t = time.monotonic()
        capacity = self._l._capacity
        # the slot itself is the borrower, not the task: one task may hold several slots
        try:
            await capacity.acquire_on_behalf_of(self)
        except BaseException:
            self._entered = False
            raise
        admitted = time.monotonic()
        self._l._wait["acquire"] += admitted - t
        try:
            self._check()  # ...and after: the controller may have died while we were queued
            if self._l._wire_events is not None and not self._l._track_active:
                self._direct_epoch = await self._l._wire_events.acquire_direct()
                self._has_direct_epoch = True
        except BaseException:
            self._give_back()
            raise
        self._l._admitted[self] = time.monotonic()

    def complete(self, attempt: Attempt) -> None:
        """Report the exact outcome for this slot (required for direct `EventController` embedders
        so concurrent/retrying slots never mispair outcomes) and update tick telemetry."""
        if self._l._wire_events is not None and not self._l._track_active and not self._has_direct_epoch:
            raise RuntimeError("slot.complete() must be called exactly once while holding an acquired slot")
        if attempt.outcome is not None:
            ev_out: Literal["success", "rate_limited", "server_error", "client_error"] = attempt.outcome
        elif attempt.ok:
            ev_out = "success"
        elif attempt.pressure:
            ev_out = "rate_limited"
        else:
            ev_out = "client_error"
        obs_att = (
            attempt
            if attempt.outcome is not None or attempt.ok or not attempt.pressure
            else dataclasses.replace(attempt, outcome=ev_out)
        )
        self._l._direct_complete_calls += 1
        self._l._observe_internal(obs_att, from_slot_complete=True)
        if self._has_direct_epoch and self._l._wire_events is not None:
            ep = self._direct_epoch
            self._direct_epoch = None
            self._has_direct_epoch = False
            comp = attempt.completion_tokens
            prompt = attempt.prompt_tokens
            if comp == 0 and prompt == 0 and attempt.tokens > 0:
                comp = attempt.tokens
            reported = (
                attempt.tokens_reported
                if attempt.tokens_reported is not None
                else (attempt.tokens > 0 or comp > 0 or prompt > 0)
            )
            self._l._wire_events.complete(
                ep,
                attempt.latency_s or 0.0,
                ev_out,
                prompt_tokens=prompt if (ev_out == "success" and reported) else None,
                completion_tokens=comp if (ev_out == "success" and reported) else None,
                retry_after_s=attempt.retry_after_s,
                is_retry=attempt.retried,
            )

    def release(self) -> None:
        """Give the slot back; any task may call it. Synchronous: no cancellation can interrupt it."""
        self._l._admitted.pop(self, None)  # never in the way of the release: a leaked count wedges admission
        has_ep = self._has_direct_epoch
        ep = self._direct_epoch
        self._direct_epoch = None
        self._has_direct_epoch = False
        try:
            if has_ep and self._l._wire_events is not None:
                self._l._wire_events.cancel(ep)
        finally:
            self._give_back()

    def _give_back(self) -> None:
        self._l._capacity.release_on_behalf_of(self)
        self._entered = False


async def _wait_for_loop(task: asyncio.Task) -> asyncio.CancelledError | None:
    """Wait for a stopping controller loop to finish. A cancel of the caller is held until the
    loop has finished and then returned, to be raised; a second cancel stops the waiting."""
    caller_cancel = None
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.wait({task})  # never raises the loop's own cancellation
            except asyncio.CancelledError as e:
                if caller_cancel is not None:
                    raise
                caller_cancel = e
    return caller_cancel


def _retrieve(task: asyncio.Task) -> None:
    if not task.cancelled():
        task.exception()  # marks it retrieved: no "exception was never retrieved" warning


class AdaptiveLimiter:
    """Adaptive admission: `async with limiter.slot() as slot: ...; slot.complete(attempt)`.

    For tick-driven controllers (`Auto`, `Fixed`), calling `limiter.observe(attempt)` after
    `async with limiter.slot():` continues to work. For `EventController` implementations
    (including `EventAuto`), call `slot.complete(attempt)` inside the `slot()` block so
    concurrent outcomes map to their exact admission epoch.

    The tick loop runs while the limiter's context is open and drives telemetry and
    (for tick controllers) window updates.
    """

    def __init__(
        self,
        window: Fixed | Auto | EventController | None = None,
        *,
        on_tick: Callable[[Tick], None] | None = None,
        on_attempt: Callable[[Attempt], None] | None = None,
        _breaker: Breaker | None = None,
        _track_active: bool = False,
    ):
        self.controller: Fixed | Auto | EventController = window if window is not None else Auto()
        _check_window(self.controller, owner="AdaptiveLimiter")
        self._is_event = _is_event_controller(self.controller)
        self._wire_events: _LimiterWireEvents | None = (
            _LimiterWireEvents(self, self.controller)
            if isinstance(self.controller, EventController)
            else None
        )
        self._tick_event_reason: str | None = None
        self._owns_event_ctrl = False
        self._direct_complete_calls = 0
        self._direct_observe_without_complete = 0
        self._track_active = _track_active
        self._active: dict[object, tuple[float, bool]] = {}  # attempt token -> (start monotonic, is_retry)
        self._peak_active = 0
        if on_tick is not None and not callable(on_tick):
            raise ValueError(f"on_tick must be callable or None, got {on_tick!r}")
        if on_attempt is not None and not callable(on_attempt):
            raise ValueError(f"on_attempt must be callable or None, got {on_attempt!r}")
        self.on_attempt = on_attempt
        self.on_tick = on_tick
        self._breaker = _breaker
        if _breaker is not None and self._wire_events is not None:
            _breaker._state_listeners.append(self._wire_events._pulse)
        self._last_breaker_opens = _breaker.opens if _breaker is not None else 0
        self._breaker_was_open = _breaker.is_open if _breaker is not None else False
        # Avoid eagerly reading `.limit` if `.initial` is present (a custom controller may
        # initialize `.limit` inside `reset()`).
        raw_init = getattr(self.controller, "initial", None)
        if raw_init is None:
            raw_init = getattr(self.controller, "limit", 16)
        init_lim = int(raw_init)
        self._capacity = anyio.CapacityLimiter(init_lim)
        self._prev_tick_limit = init_lim
        self._counts = _TickCounts()
        self._reset_attempt_totals()
        self.ticks: list[Tick] = []
        self.tokens_total = 0
        self._wait = {
            "source": 0.0,
            "acquire": 0.0,
            "prep": 0.0,
            "sink": 0.0,
            "parse": 0.0,
        }  # seconds since the last tick
        self._source_n = 0  # source rows yielded since the last tick
        self._prep_n = 0  # to_request calls measured since the last tick
        self.prep_workers = 0  # threads running to_request; 0 = on the event loop itself
        self._admitted: dict[_Slot, float] = {}  # admission time of every request in flight
        self._latencies: deque[float] = deque(maxlen=128)  # successful attempts only; recent is what matters
        self._run_latencies: list[float] = []  # bounded run-wide reservoir (exact <= 4096 successes)
        self._run_lat_seen: int = 0
        self._run_lat_rng = random.Random(0)
        self.run_id: str = ""
        self._task: asyncio.Task | None = None
        self._closing = False  # __aexit__ has begun: the controller loop is being stopped
        self._t0 = self._t_last = time.monotonic()
        self._last_tokens = 0
        self._token_metric: TokenMetric = "rows"  # updated per tick with completions
        self._event_metric: str = "rows"  # active EventController metric for quiet ticks

    def _check_loop_alive(self) -> None:
        """A controller loop that has ended while the limiter is open fails admissions for the
        whole run (never as row errors): crashed, or cancelled by someone other than __aexit__."""
        task = self._task
        if task is None or not task.done() or self._closing:
            return
        if task.cancelled():
            raise FatalTransportError("controller loop was cancelled while the run was going")
        if task.exception() is not None:
            raise FatalTransportError(f"controller loop died: {task.exception()!r}")

    def slot(self) -> _Slot:
        return _Slot(self)

    @property
    def running(self) -> bool:
        """Whether the tick loop is on: the limiter is inside its `async with`."""
        return self._task is not None and not self._task.done()

    @property
    def limit(self) -> int:
        """The admission window: requests that may be in flight at once."""
        return int(self._capacity.total_tokens)

    def set_limit(self, limit: int) -> None:
        """Resize the admission window (before the run: a start the engine reported)."""
        self._capacity.total_tokens = int(limit)
        if self._wire_events is not None:
            self._wire_events._pulse()

    def push_signal(self, signals: Mapping[str, float]) -> int:
        """Deliver external telemetry signals (e.g. from a user-supplied `/metrics` poller) to
        an `EventController` implementing optional `on_signal(now, signals) -> int | None`.
        No-op if the controller does not implement `on_signal`; returns the active limit."""
        if not self._is_event or self._wire_events is None:
            return self.limit
        hook = getattr(self.controller, "on_signal", None)
        if not callable(hook):
            return self.limit
        prev_limit = self.limit
        res = self._wire_events._call_ctrl("on_signal", hook, time.monotonic(), signals)
        try:
            if res is not None:
                new_limit = self._wire_events._validate_limit(res, "on_signal")
                prop_limit = self._wire_events._read_limit()
                if new_limit != prop_limit:
                    raise FatalTransportError(
                        f"controller.on_signal returned {new_limit} but controller.limit is {prop_limit}"
                    )
                self._capacity.total_tokens = new_limit
                if new_limit != prev_limit:
                    raw_r = self._wire_events._call_ctrl(
                        "last_reason", lambda: getattr(self.controller, "last_reason", "hold")
                    )
                    self._wire_events._record_reason(str(raw_r))
                return new_limit
            return self.limit
        finally:
            # Always pulse so pause-only signals (clearing paused_until while returning None) wake waiters.
            self._wire_events._pulse()

    @property
    def inflight(self) -> int:
        """Requests holding a slot now."""
        return self._capacity.borrowed_tokens

    @property
    def active(self) -> int:
        """Requests currently on the wire (tracked by AdaptiveClient's transport)."""
        return len(self._active)

    @property
    def active_retries(self) -> int:
        """Currently active on-wire requests that are retry attempts."""
        return sum(1 for _, is_retry in self._active.values() if is_retry)

    @property
    def oldest_active_s(self) -> float | None:
        """Age of the oldest request on the wire (None when none is active)."""
        return time.monotonic() - min(t for t, _ in self._active.values()) if self._active else None

    @contextlib.contextmanager
    def _active_attempt(self, retry: bool = False) -> Generator[None, None, None]:
        """Mark one wire POST as active. Synchronous enter/exit: no await point can leak a token."""
        token = object()
        self._active[token] = (time.monotonic(), retry)
        if len(self._active) > self._peak_active:
            self._peak_active = len(self._active)
        try:
            yield
        finally:
            self._active.pop(token, None)

    def _reset_attempt_totals(self) -> None:
        # Auto and Fixed can finish between ticks, so tick sums miss trailing attempts.
        self.retries_total = 0
        self.errors_429_total = 0
        self.errors_5xx_total = 0
        self.errors_4xx_total = 0
        self.errors_timeout_total = 0

    def observe(self, attempt: Attempt) -> None:
        """The one way outcomes reach tick-driven controllers: AdaptiveClient's transport calls it
        after every attempt, and an embedder driving its own transport does the same. For
        `EventController` embedders, prefer `slot.complete(attempt)` inside `async with
        limiter.slot() as slot:` so each outcome pairs with its exact admission epoch."""
        self._observe_internal(attempt, from_slot_complete=False)

    def _observe_internal(self, attempt: Attempt, *, from_slot_complete: bool) -> None:
        if self._is_event and not self._track_active and not from_slot_complete:
            self._direct_observe_without_complete += 1
        counts = self._counts
        if attempt.ok:
            counts.successes += 1
            if not attempt.retried:
                counts.clean_successes += 1
            comp = attempt.completion_tokens
            prompt = attempt.prompt_tokens
            if comp == 0 and prompt == 0 and attempt.tokens > 0:
                comp = attempt.tokens
            total_tok = attempt.tokens if attempt.tokens > 0 else (prompt + comp)
            self.tokens_total += total_tok
            reported = attempt.tokens_reported if attempt.tokens_reported is not None else (total_tok > 0)
            if reported:
                counts.token_successes += 1
            if comp > 0:
                counts.completion_tokens += comp
                counts.comp_token_successes += 1
            if prompt > 0:
                counts.prompt_tokens += prompt
                counts.prompt_token_successes += 1
            if reported and comp == 0 and prompt == 0:
                counts.explicit_zero_token_successes += 1
            if (
                attempt.latency_s is not None
                and math.isfinite(attempt.latency_s)
                and attempt.latency_s >= 0.0
            ):
                counts.latencies.append(attempt.latency_s)
                self._record_run_latency(attempt.latency_s)
        if attempt.pressure:
            counts.backpressure += 1
        if attempt.retry:
            counts.retries += 1
            self.retries_total += 1
        if attempt.outcome == "rate_limited":
            counts.err_429 += 1
            self.errors_429_total += 1
        elif attempt.outcome == "server_error":
            if _is_timeout_kind(attempt.error_kind):
                counts.err_timeout += 1
                self.errors_timeout_total += 1
            else:
                counts.err_5xx += 1
                self.errors_5xx_total += 1
        elif attempt.outcome == "client_error":
            counts.err_4xx += 1
            self.errors_4xx_total += 1

        if self.on_attempt is not None:
            try:
                self.on_attempt(attempt)
            except Exception as exc:
                log.warning(f"on_attempt observer failed (non-fatal): {exc}")

    def _record_run_latency(self, latency_s: float) -> None:
        self._run_lat_seen += 1
        if len(self._run_latencies) < _RUN_LATENCY_RESERVOIR:
            self._run_latencies.append(latency_s)
        else:
            j = self._run_lat_rng.randrange(self._run_lat_seen)
            if j < _RUN_LATENCY_RESERVOIR:
                self._run_latencies[j] = latency_s

    def note_failed(self) -> None:
        """Record one permanent row failure in this tick's telemetry."""
        self._counts.failed += 1

    def note_source_wait(self, seconds: float) -> None:
        """Time the source iterator took to yield a row."""
        self._wait["source"] += seconds
        self._source_n += 1

    def note_sink_wait(self, seconds: float) -> None:
        """Time a new row waited for room in the backlog: the output, not the engine, was behind."""
        self._wait["sink"] += seconds

    def note_prep(self, seconds: float) -> None:
        """Wall time one `to_request` call took (where it ran: the loop, or a prepare thread)."""
        self._wait["prep"] += seconds
        self._prep_n += 1

    def note_parse(self, seconds: float) -> None:
        """Wall time one on-loop `parse` call blocked the event loop."""
        self._wait["parse"] += seconds

    def _bound_by(
        self, dt: float, loop_lag_s: float, limit_ref: int | None = None
    ) -> tuple[str | None, bool]:
        """(verdict, input_bound) for this tick. `source` or `prep` when that stage ate at least
        a quarter of the tick (prep per worker) and the window sat under half used, and `sink`
        when new rows waited that long for the output — the only verdicts that are input-bound,
        i.e. evidence the controller must not read as the engine's. `prep` also when on-loop
        `to_request` ate half the tick outright, and `loop` when the loop was blocked that long
        by something else (parse): a blocked
        loop holds slots without serving them, so the window count says nothing — but the
        window IS full, so these are not input-bound. `engine` when the window was full or
        admission waits dominated; None when nothing is conclusive (idle).

        Per-worker occupancy is an average over the prepare threads: one saturated lane (a
        single huge video row) can read under the threshold while the others idle. A
        per-lane maximum would catch that; it is a possible refinement, not done here."""
        if dt <= 0:
            return None, False
        lim = self.limit if limit_ref is None else limit_ref
        w = self._wait
        prep = w["prep"] / max(1, self.prep_workers)  # per-worker occupancy of the prepare stage
        # the stages outside the engine that can starve admission: the input, building requests,
        # and the output (new rows wait for room in the backlog when writing falls behind)
        outside = {"source": w["source"], "prep": prep, "sink": w["sink"]}
        stage = max(outside, key=outside.__getitem__)  # ties go to the first: source, prep, sink
        if self.inflight < 0.5 * lim and outside[stage] >= 0.25 * dt:
            return stage, True
        if self.prep_workers == 0 and w["prep"] >= 0.5 * dt:
            return "prep", False
        if loop_lag_s >= 0.5 * dt:
            return "loop", False
        if self.inflight >= lim or w["acquire"] > w["source"] + w["prep"]:
            return "engine", False
        return None, False

    @property
    def latency_s(self) -> float | None:
        """p50 duration of recent successful attempts (None before the first)."""
        return statistics.median(self._latencies) if self._latencies else None

    @property
    def latency_p90_s(self) -> float | None:
        """p90 duration of recent successful attempts (None before the first)."""
        if not self._latencies:
            return None
        return _percentile(sorted(self._latencies), 0.9)

    @property
    def latency_p99_s(self) -> float | None:
        """p99 duration of recent successful attempts (None before the first)."""
        if not self._latencies:
            return None
        return _percentile(sorted(self._latencies), 0.99)

    def run_latency_percentiles(self) -> tuple[float | None, float | None, float | None]:
        """Run-wide (p50, p90, p99) over the bounded 4096-success reservoir (exact for <= 4096)."""
        samples = self._run_latencies if self._run_latencies else list(self._latencies)
        if not samples:
            return None, None, None
        ordered = sorted(samples)
        return (
            statistics.median(ordered),
            _percentile(ordered, 0.9),
            _percentile(ordered, 0.99),
        )

    @property
    def oldest_s(self) -> float | None:
        """Age of the oldest request in flight (None when nothing is in flight)."""
        return time.monotonic() - min(self._admitted.values()) if self._admitted else None

    async def __aenter__(self) -> AdaptiveLimiter:
        if self.running:
            raise RuntimeError("AdaptiveLimiter is already running; enter it sequentially, not concurrently")
        if self._is_event:
            we = self._wire_events
            assert we is not None
            ctrl_id = id(self.controller)
            with _ACTIVE_CTRL_LOCK:
                if ctrl_id in _ACTIVE_EVENT_CONTROLLERS:
                    raise RuntimeError(
                        "EventController instance is already active in another AdaptiveLimiter; "
                        "create a separate controller per concurrent run"
                    )
                _ACTIVE_EVENT_CONTROLLERS.add(ctrl_id)
                self._owns_event_ctrl = True
            try:
                we._call_ctrl("reset", we._ctrl.reset)
                init_lim = we._read_limit()
                self._capacity.total_tokens = init_lim
                we.reset_wire_state(breaker_opens=self._breaker.opens if self._breaker is not None else 0)
            except BaseException:
                with _ACTIVE_CTRL_LOCK:
                    _ACTIVE_EVENT_CONTROLLERS.discard(ctrl_id)
                    self._owns_event_ctrl = False
                raise
        self._t0 = self._t_last = time.monotonic()
        self.run_id = _new_run_id()
        self._closing = False  # entered again after an earlier exit: supervise the new loop
        self._counts = _TickCounts()  # fresh run: discard any unticked counts from a prior exit
        self.ticks = []
        self._reset_attempt_totals()
        self._direct_complete_calls = 0
        self._direct_observe_without_complete = 0
        self._wait = dict.fromkeys(self._wait, 0.0)
        self._prep_n = 0
        self._source_n = 0
        self._latencies.clear()
        self._run_latencies.clear()
        self._run_lat_seen = 0
        self._run_lat_rng = random.Random(0)
        self._last_tokens = self.tokens_total
        self._token_metric = "rows"  # fresh run: don't carry token-reporting state across runs
        self._event_metric = "rows"
        self._peak_active = len(self._active)
        self._tick_event_reason = None
        self._prev_tick_limit = self.limit
        self._last_breaker_opens = self._breaker.opens if self._breaker is not None else 0
        self._breaker_was_open = self._breaker.is_open if self._breaker is not None else False
        self._task = asyncio.create_task(self._loop())
        if self._wire_events is not None:
            we_ref = self._wire_events
            self._task.add_done_callback(lambda _t, _we=we_ref: _we._pulse())
        return self

    def _has_unflushed_tail(self) -> bool:
        c = self._counts
        if (
            c.successes
            or c.failed
            or c.backpressure
            or c.retries
            or c.err_429
            or c.err_5xx
            or c.err_4xx
            or c.err_timeout
            or c.latencies
        ):
            return True
        if self._tick_event_reason is not None:
            return True
        if self._is_event:
            decs = getattr(self.controller, "_decisions", None)
            if isinstance(decs, list) and decs:
                return True
        return False

    async def __aexit__(self, *exc: object) -> None:
        try:
            if self._task is None:
                return
            self._closing = True
            task = self._task
            task.add_done_callback(_retrieve)  # however exit ends, the loop's outcome is collected
            task.cancel()
            caller_cancel = await _wait_for_loop(task)
            failure = None if task.cancelled() else task.exception()
            if caller_cancel is not None:
                if failure is not None:
                    log.warning(f"controller loop also failed: {failure!r}")
                raise caller_cancel
            if failure is not None:
                if not exc or exc[0] is None:
                    raise failure  # a crashed tick loop surfaces here, never dies silently
                log.warning(
                    "controller loop also failed (primary exception wins)"
                )  # never mask the body's exception
                return
            # On clean exit, flush tail telemetry: for EventController emit an observation-only
            # partial tick (retaining <2s decisions, cuts, paused_s, and latencies without another
            # policy step); for legacy tick controllers flush tail latencies only so tick-count
            # and per-tick reason contracts remain unchanged.
            if not exc or exc[0] is None:
                if self._is_event and self._has_unflushed_tail():
                    await self._tick(observe_only=True)
                elif self._counts.latencies:
                    self._latencies.extend(self._counts.latencies)
                    self._counts.latencies.clear()
            if (
                self._is_event
                and not self._track_active
                and self._direct_observe_without_complete > 0
                and self._direct_complete_calls == 0
            ):
                log.warning(
                    "AdaptiveLimiter with EventController saw %d observe() calls and 0 slot.complete() "
                    "calls; direct EventController embedders must call slot.complete(attempt) inside "
                    "`async with limiter.slot() as slot:` so concurrency can adapt.",
                    self._direct_observe_without_complete,
                )
        finally:
            if self._owns_event_ctrl:
                with _ACTIVE_CTRL_LOCK:
                    _ACTIVE_EVENT_CONTROLLERS.discard(id(self.controller))
                    self._owns_event_ctrl = False

    async def _loop(self):
        while True:
            await asyncio.sleep(TICK_S)
            await self._tick()

    async def _tick(self, *, observe_only: bool = False):
        counts, self._counts = self._counts, _TickCounts()
        peak_active = max(len(self._active), self._peak_active)
        self._peak_active = len(self._active)
        self._latencies.extend(counts.latencies)
        now = time.monotonic()
        dt = max(1e-6, now - self._t_last)
        tick_tokens = self.tokens_total - self._last_tokens
        total_tok_s = tick_tokens / dt
        self._last_tokens, self._t_last = self.tokens_total, now
        loop_lag_s = max(0.0, (0.0 if observe_only else dt - TICK_S), self._wait["parse"])
        # Always compare end-of-tick inflight against current limit; observation-only shutdown
        # tail ticks do not invent a bottleneck verdict from an empty drain interval.
        if observe_only:
            bound_by, input_bound = None, False
        else:
            bound_by, input_bound = self._bound_by(dt, loop_lag_s, limit_ref=self.limit)
        if counts.successes > 0:
            if counts.comp_token_successes == counts.successes:
                self._token_metric = "completion"
                obs_tok_s: float | None = counts.completion_tokens / dt
            elif counts.prompt_token_successes == counts.successes:
                self._token_metric = "prompt"
                obs_tok_s = counts.prompt_tokens / dt
            elif counts.explicit_zero_token_successes == counts.successes:
                self._token_metric = "rows"
                obs_tok_s = 0.0
            else:
                self._token_metric = "rows"
                obs_tok_s = None
        elif (self.active > 0 if self._track_active else self.inflight > 0) and self._token_metric != "rows":
            obs_tok_s = 0.0
        else:
            obs_tok_s = None
        latency_s = self.latency_s
        latency_p90_s = self.latency_p90_s
        latency_p99_s = self.latency_p99_s
        oldest_active_s = self.oldest_active_s if self._track_active else None
        obs = Obs(
            inflight=self.inflight,
            backpressure=counts.backpressure,
            successes=counts.successes,
            clean_successes=counts.clean_successes,
            retries=counts.retries,
            input_bound=input_bound,
            tok_s=obs_tok_s,
            tok_metric=self._token_metric if obs_tok_s is not None else "rows",
            latency_s=latency_s,
            latency_p90_s=latency_p90_s,
            oldest_s=self.oldest_s,
            tick_s=dt,
            active=self.active if self._track_active else None,
            peak_active=peak_active if self._track_active else None,
            oldest_active_s=oldest_active_s,
            active_retries=self.active_retries if self._track_active else 0,
        )
        breaker = self._breaker
        breaker_paused = False
        new_breaker_open = False
        if breaker is not None:
            is_open = breaker.is_open
            if breaker.opens != self._last_breaker_opens:
                new_breaker_open = True
            if is_open or new_breaker_open or self._breaker_was_open:
                breaker_paused = True
            self._last_breaker_opens = breaker.opens
            self._breaker_was_open = is_open

        tick_decisions: list[dict[str, Any]] = []
        tick_paused_s = 0.0
        tick_phase: str | None = None
        tick_ceiling: int | None = None

        if self._is_event:
            event_ctrl = self.controller
            assert isinstance(event_ctrl, EventController)
            we = self._wire_events
            assert we is not None
            tick_limit = self._prev_tick_limit
            if not observe_only:
                # Invoke note_pause() ONLY once per closed -> open transition (never spam every
                # open tick or wipe the freshly recovered epoch after close).
                if new_breaker_open and breaker is not None:
                    we.on_breaker_open(breaker.opens)
                elif not breaker_paused and input_bound:
                    note_ib = getattr(event_ctrl, "note_input_bound", None)
                    if callable(note_ib):
                        prev_lim_ib = self.limit
                        res_ib = we._call_ctrl("note_input_bound", note_ib, now)
                        if res_ib is not None:
                            ib_lim = we._validate_limit(res_ib, "note_input_bound")
                            prop_ib = we._read_limit()
                            if ib_lim != prop_ib:
                                raise FatalTransportError(
                                    f"controller.note_input_bound returned {ib_lim} "
                                    f"but controller.limit is {prop_ib}"
                                )
                        else:
                            ib_lim = we._read_limit()
                        self._capacity.total_tokens = ib_lim
                        if ib_lim != prev_lim_ib:
                            raw_r = we._call_ctrl(
                                "last_reason", lambda: getattr(event_ctrl, "last_reason", "hold")
                            )
                            we._record_reason(str(raw_r))
                        if we._live_wire < ib_lim or ib_lim > prev_lim_ib:
                            we._pulse()
            new_limit = we._read_limit()
            drain_p = getattr(event_ctrl, "drain_paused_s", None)
            if callable(drain_p):
                try:
                    raw_p = float(drain_p(now))
                except TypeError:
                    raw_p = float(drain_p())
                tick_paused_s = raw_p if (math.isfinite(raw_p) and raw_p >= 0.0) else 0.0
            drain_d = getattr(event_ctrl, "drain_decisions", None)
            if callable(drain_d):
                for d in drain_d():
                    d_copy = dict(d)
                    if "t" in d_copy and isinstance(d_copy["t"], (int, float)) and math.isfinite(d_copy["t"]):
                        d_copy["t"] = round(max(0.0, float(d_copy["t"]) - self._t0), 2)
                    tick_decisions.append(d_copy)
                if tick_decisions:
                    try:
                        json.dumps(tick_decisions, allow_nan=False)
                    except (TypeError, ValueError) as exc:
                        log.warning(
                            f"telemetry serialization dropped invalid custom decisions (non-fatal): {exc}"
                        )
                        tick_decisions.clear()
            raw_phase = getattr(event_ctrl, "phase", None)
            tick_phase = str(raw_phase) if raw_phase is not None else None
            raw_ceil = getattr(event_ctrl, "ceiling", None)
            tick_ceiling = (
                int(raw_ceil) if isinstance(raw_ceil, int) and not isinstance(raw_ceil, bool) else None
            )
            dec_reasons = [str(d["reason"]) for d in tick_decisions if d.get("reason")]
            cut_in_decs = [r for r in dec_reasons if r.startswith("cut:")]
            if cut_in_decs:
                reason = cut_in_decs[-1]
            elif breaker_paused and not dec_reasons:
                reason = "hold:breaker"
            elif dec_reasons:
                reason = dec_reasons[-1]
            else:
                reason = self._tick_event_reason or "hold"
            self._tick_event_reason = None
            self._prev_tick_limit = new_limit
            ctrl_metric = getattr(event_ctrl, "active_metric", None)
            if isinstance(ctrl_metric, str) and ctrl_metric:
                self._event_metric = ctrl_metric
            elif counts.comp_token_successes > 0 or counts.prompt_token_successes > 0:
                self._event_metric = "weighted_tokens"
            elif counts.successes > 0:
                self._event_metric = "rows"
            tick_ctrl_metric = self._event_metric
        else:
            tick_limit = self.limit
            if observe_only:
                new_limit = self.limit
                reason = "hold:breaker" if breaker_paused else "hold"
            elif breaker_paused:
                if isinstance(self.controller, Auto):
                    reverted = self.controller.note_pause(self.limit)
                    new_limit = self.limit if reverted is None else reverted
                else:
                    new_limit = self.limit
                reason = "hold:breaker"
            else:
                assert not isinstance(self.controller, EventController)
                new_limit = self.controller.decide(obs, self.limit)
                reason = getattr(self.controller, "last_reason", "hold")
            if isinstance(self.controller, Auto):
                tick_phase = type(self.controller.state.phase).__name__.lower()
                c_obj = self.controller.state.ceiling
                tick_ceiling = c_obj.limit if c_obj is not None else None
            tick_ctrl_metric = self._token_metric if obs_tok_s is not None else "rows"

        has_tok = counts.token_successes > 0 or self._token_metric != "rows"
        tick_tok_s: float | None = total_tok_s if has_tok else None
        prompt_tok_s: float | None = (counts.prompt_tokens / dt) if has_tok else None
        comp_tok_s: float | None = (counts.completion_tokens / dt) if has_tok else None
        rec = tick_record(
            now - self._t0,
            tick_limit,
            self.inflight,
            counts.backpressure,
            counts.successes,
            input_bound,
            tick_tok_s,
            reason,
            latency_s,
            bound_by=bound_by,
            source_s=self._wait["source"],
            prep_s=self._wait["prep"],
            sink_s=self._wait["sink"],
            prep_n=self._prep_n,
            prep_workers=self.prep_workers,
            loop_lag_s=loop_lag_s,
            retries=counts.retries,
            run_id=self.run_id,
            ts=time.time(),
            next_limit=int(new_limit),
            dt_s=dt,
            active=self.active if self._track_active else None,
            breaker_open=breaker_paused,
            failed=counts.failed,
            source_n=self._source_n,
            latency_p90_s=latency_p90_s,
            latency_p99_s=latency_p99_s,
            oldest_active_s=oldest_active_s,
            prompt_tok_s=prompt_tok_s,
            completion_tok_s=comp_tok_s,
            controller_metric=tick_ctrl_metric,
            phase=tick_phase,
            ceiling=tick_ceiling,
            paused_s=tick_paused_s,
            errors_429=counts.err_429,
            errors_5xx=counts.err_5xx,
            errors_4xx=counts.err_4xx,
            errors_timeout=counts.err_timeout,
            decisions=tick_decisions,
        )
        self.ticks.append(rec)
        if self.on_tick:
            self.on_tick(rec)
        self._wait = dict.fromkeys(self._wait, 0.0)
        self._source_n = 0
        self._prep_n = 0
        if not self._is_event and not observe_only:
            self._capacity.total_tokens = int(new_limit)  # the setter takes an int, never a float


def _check_window(window: object, owner: str = "AdaptiveClient") -> None:
    """Refuse a non-controller window at construction; tick controllers (`decide`) and
    event controllers (`EventController`) both pass."""
    if window is None or (
        not isinstance(window, type)
        and (callable(getattr(window, "decide", None)) or _is_event_controller(window))
    ):
        return
    raise ValueError(
        f"{owner} requires window to be Fixed, Auto, EventAuto, or a controller with decide() "
        f"or EventController methods (or None), not {window!r}"
    )


class AdaptiveClient:
    """AdaptiveLimiter + HTTP transport. `await client.send(request)` acquires a
    slot, runs the retry ladder + breaker, feeds the controller, and returns
    `(Response | None, Failure | None)`. `post()` remains a body-only compatibility
    wrapper. Use as an async context manager."""

    def __init__(
        self,
        endpoint: str,
        window: Fixed | Auto | EventController | None = None,
        headers: Mapping[str, str] | None = None,
        read_timeout: float | Decimal | Fraction | None = 1800.0,
        *,
        on_tick: Callable[[Tick], None] | None = None,
        on_attempt: Callable[[Attempt], None] | None = None,
        retry_budget_s: float | Decimal | Fraction | None = None,
        timeouts: Mapping[str, float | Decimal | Fraction | None] | None = None,
        proxy: str | bool | None = None,
    ):
        self.base = endpoint.rstrip("/")
        _check_window(window)
        read_timeout, retry_budget_s = settings.check_durations(
            "AdaptiveClient", read_timeout, retry_budget_s
        )
        clean_timeouts = settings.check_timeouts("AdaptiveClient", timeouts)
        if on_tick is not None and not callable(on_tick):
            raise ValueError(f"AdaptiveClient requires on_tick to be callable or None, got {on_tick!r}")
        if on_attempt is not None and not callable(on_attempt):
            raise ValueError(f"AdaptiveClient requires on_attempt to be callable or None, got {on_attempt!r}")
        # a row's attempts share one wall-clock budget; it must hold a retry of a long request,
        # so by default it grows with the read timeout (300 s floor: 3600 s at the default 1800)
        if retry_budget_s is not None:
            self.retry_budget_s = retry_budget_s
        else:
            assert read_timeout is not None  # check_durations refused None/None
            self.retry_budget_s = max(transport.RETRY_BUDGET_S, 2 * read_timeout)
        self._timeouts = Timeouts(read=read_timeout, **(clean_timeouts or {}))
        self._headers, self._proxy = headers or {}, proxy
        self._window, self._on_tick = window, on_tick
        self._on_attempt = on_attempt
        self._client, self.limiter, self.breaker = self._build()

    def _build(self) -> tuple[HttpClient, AdaptiveLimiter, Breaker]:
        """A fresh HTTP client, limiter and breaker: the objects a run uses and leaves spent.
        Built at construction, so none is ever None; the client opens no connection and the
        limiter starts no tick loop until `async with`."""
        client = HttpClient(headers=self._headers, timeouts=self._timeouts, proxy=self._proxy)
        breaker = Breaker()
        limiter = AdaptiveLimiter(
            self._window,
            on_tick=self._on_tick,
            on_attempt=self._on_attempt,
            _breaker=breaker,
            _track_active=True,
        )
        return client, limiter, breaker

    async def __aenter__(self) -> AdaptiveClient:
        if self.limiter.running:
            raise RuntimeError("AdaptiveClient is already entered; enter it sequentially, not concurrently")
        if self._client.closed:  # entered again after an earlier `async with`: start fresh
            self._client, self.limiter, self.breaker = self._build()
        try:
            if isinstance(self.limiter.controller, Auto):
                self.limiter.controller.reset()
                self.limiter.set_limit(self.limiter.controller.initial)
            await self.limiter.__aenter__()
        except BaseException:  # cancelled or failed before the run began: nothing else will close it
            await self._client.aclose()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        try:
            await self.limiter.__aexit__(*exc)  # may re-raise a crashed tick loop
        finally:
            await self._client.aclose()  # ... which must never leak the HTTP client

    async def send(
        self,
        request: Request | Mapping[str, Any],
        route: str = "/chat/completions",
        on_admit: Callable[[], None] | None = None,
    ) -> tuple[Response | None, Failure | None]:
        """Send one request and return `(Response, None)` on 2xx or `(None, Failure)` on failure.

        `on_admit` fires right before the first wire send (once the request holds its window
        slot and breaker permission — keeping `through()`'s prepared-body bound intact while
        paused on an open breaker)."""
        limiter = self.limiter
        http_client = self._client
        breaker = self.breaker
        req = coerce_request(request, route)
        breaker.check_alive()
        async with limiter.slot():
            return await call_endpoint(
                http_client,
                self.base,
                req,
                breaker,
                limiter.observe,
                self.retry_budget_s,
                on_admit=on_admit,
                on_attempt=limiter._active_attempt,
                wire_events=limiter._wire_events,
            )

    async def post(
        self,
        request: Request | Mapping[str, Any],
        route: str = "/chat/completions",
        on_admit: Callable[[], None] | None = None,
    ) -> tuple[Any, str | None]:
        """Body-only compatibility wrapper over `send()`: returns `(body, error_message)`.

        Prefer `send()` when you need status codes, headers, structured `Failure.kind`, or to
        distinguish JSON `null` / `204 No Content` from failures (check `error is not None`)."""
        resp, failure = await self.send(request, route=route, on_admit=on_admit)
        if failure is not None:
            return None, failure.message
        assert resp is not None
        return resp.body, None
