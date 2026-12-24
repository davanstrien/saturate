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
import logging
import math
import statistics
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Generator, Mapping
from decimal import Decimal
from fractions import Fraction
from typing import Any, Literal

import anyio

from saturate import settings, transport
from saturate.controller import TICK_S, Auto, Fixed, Obs, TokenMetric
from saturate.controller_v2 import EventController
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
    err_429: int = 0
    err_5xx: int = 0
    latencies: list[float] = dataclasses.field(default_factory=list)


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


_ACTIVE_EVENT_CONTROLLERS: weakref.WeakSet[object] = weakref.WeakSet()
_ACTIVE_CTRL_LOCK = threading.Lock()


def _is_event_controller(window: object) -> bool:
    """Single validator for the event-driven `EventController` protocol."""
    return not isinstance(window, type) and isinstance(window, EventController)


async def _wait_events(
    ev1: asyncio.Event,
    ev2: asyncio.Event | None,
    wait_s: float | None,
) -> None:
    """Wait until `ev1` or `ev2` is set or `wait_s` elapses, cleaning up child waiters on cancel."""
    if ev1.is_set() or (ev2 is not None and ev2.is_set()):
        return
    if ev2 is None:
        if wait_s is None:
            await ev1.wait()
        else:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(ev1.wait(), max(0.0, wait_s))
        return
    t1 = asyncio.create_task(ev1.wait())
    t2 = asyncio.create_task(ev2.wait())
    try:
        _, pending = await asyncio.wait(
            {t1, t2},
            timeout=None if wait_s is None else max(0.0, wait_s),
            return_when=asyncio.FIRST_COMPLETED,
        )
        for p in pending:
            p.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    except BaseException:
        for t in (t1, t2):
            if not t.done():
                t.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(t1, t2, return_exceptions=True)
        raise


class _LimiterWireEvents:
    """Bridges per-wire-attempt transport events to an `EventController` and `AdaptiveLimiter`.

    Owns wire-attempt admission (`_live_wire < limit` and `now >= paused_until`) so retries
    cannot bypass a shrunk concurrency limit, pause waits happen before multipart open and
    retry-budget accounting, and custom controller exceptions fail the run fatally."""

    __slots__ = ("_ctrl", "_limiter", "_live_wire", "_wake")

    def __init__(self, limiter: AdaptiveLimiter, ctrl: EventController) -> None:
        self._limiter = limiter
        self._ctrl = ctrl
        self._live_wire = 0
        self._wake = asyncio.Event()

    def reset_wire_state(self) -> None:
        self._live_wire = 0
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

    def _start_checked(self, now: float | None = None) -> int:
        t = time.monotonic() if now is None else now
        ep = self._call_ctrl("on_start", self._ctrl.on_start, t)
        if isinstance(ep, bool) or not isinstance(ep, int):
            raise FatalTransportError(f"controller.on_start must return int epoch, got {ep!r}")
        self._live_wire += 1
        return ep

    def _record_reason(self, reason: str) -> None:
        prev = self._limiter._tick_event_reason
        if reason.startswith("cut:") or prev is None or (not prev.startswith("cut:") and reason != "hold"):
            self._limiter._tick_event_reason = reason

    async def acquire_wire(
        self,
        *,
        is_retry: bool,
        remaining: float,
        breaker: Breaker,
        is_trial: bool,
    ) -> tuple[int, float]:
        if is_trial:
            self._limiter._check_loop_alive()
            return self._start_checked(), 0.0
        t0 = time.monotonic()
        while True:
            self._limiter._check_loop_alive()
            breaker.check_alive()
            if breaker.is_open:
                raise transport._Reacquire
            ev = self._wake
            b_ev = breaker._state_ev
            now = time.monotonic()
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
                timeout: float | None = min(pause_wait, rem_left) if pause_wait > 0.0 else rem_left
            else:
                timeout = pause_wait if pause_wait > 0.0 else None
            await _wait_events(ev, b_ev, timeout)

    async def acquire_direct(self) -> int:
        while True:
            self._limiter._check_loop_alive()
            ev = self._wake
            now = time.monotonic()
            lim = self._read_limit()
            paused_until = self._read_paused_until()
            pause_wait = paused_until - now
            if pause_wait <= 0.0 and self._live_wire < lim:
                return self._start_checked(now)
            await _wait_events(ev, None, pause_wait if pause_wait > 0.0 else None)

    def complete(
        self,
        epoch: int,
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
        try:
            prev_limit = self._limiter.limit
            dec_buf = getattr(self._ctrl, "_decisions", None)
            prev_decs = len(dec_buf) if isinstance(dec_buf, list) else None
            new_limit = self._validate_limit(
                self._call_ctrl(
                    "on_complete",
                    self._ctrl.on_complete,
                    time.monotonic(),
                    epoch,
                    latency_s,
                    outcome,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    retry_after_s=retry_after_s,
                    is_retry=is_retry,
                ),
                "on_complete",
            )
            self._limiter._capacity.total_tokens = new_limit
            decided = (
                (len(dec_buf) > prev_decs)
                if (isinstance(dec_buf, list) and prev_decs is not None)
                else (new_limit != prev_limit or outcome in ("rate_limited", "server_error"))
            )
            if decided:
                reason = str(self._call_ctrl("last_reason", lambda: self._ctrl.last_reason))
                self._record_reason(reason)
        finally:
            self._pulse()

    def cancel(self, epoch: int) -> None:
        if self._live_wire > 0:
            self._live_wire -= 1
        self._pulse()
        self._call_ctrl("on_cancel", self._ctrl.on_cancel, time.monotonic(), epoch)

    def on_breaker_open(self) -> None:
        try:
            new_limit = self._validate_limit(
                self._call_ctrl("note_pause", self._ctrl.note_pause, time.monotonic()),
                "note_pause",
            )
            self._limiter._capacity.total_tokens = new_limit
            self._record_reason("hold:breaker")
        finally:
            self._pulse()


class _Slot:
    def __init__(self, limiter: AdaptiveLimiter):
        self._l = limiter
        self._entered = False  # a slot is entered once: the limiter keys its waiters by slot
        self._direct_epoch: int | None = None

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
        except BaseException:
            self._give_back()
            raise
        self._l._admitted[self] = time.monotonic()

    def complete(self, attempt: Attempt) -> None:
        """Report the exact outcome for this slot (required for direct `EventController` embedders
        so concurrent/retrying slots never mispair outcomes) and update tick telemetry."""
        self._l.observe(attempt)
        if self._direct_epoch is not None and self._l._wire_events is not None:
            ep = self._direct_epoch
            self._direct_epoch = None
            if attempt.outcome is not None:
                ev_out: Literal["success", "rate_limited", "server_error", "client_error"] = attempt.outcome
            elif attempt.ok:
                ev_out = "success"
            elif attempt.pressure:
                ev_out = "rate_limited"
            else:
                ev_out = "client_error"
            reported = attempt.tokens_reported if attempt.tokens_reported is not None else attempt.tokens > 0
            comp = attempt.completion_tokens
            prompt = attempt.prompt_tokens
            if comp == 0 and prompt == 0 and attempt.tokens > 0:
                comp = attempt.tokens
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
        ep = self._direct_epoch
        self._direct_epoch = None
        try:
            if ep is not None and self._l._wire_events is not None:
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
    """Adaptive admission: `async with limiter.slot(): ...; limiter.observe(...)`.

    The tick loop runs while the limiter's context is open and drives the controller
    from observed outcomes and delivered throughput.
    """

    def __init__(
        self,
        window: Fixed | Auto | EventController | None = None,
        *,
        on_tick: Callable[[Tick], None] | None = None,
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
        self._track_active = _track_active
        self._active: dict[object, tuple[float, bool]] = {}  # attempt token -> (start monotonic, is_retry)
        self._peak_active = 0
        self.on_tick = on_tick
        self._breaker = _breaker
        self._last_breaker_opens = _breaker.opens if _breaker is not None else 0
        self._breaker_was_open = _breaker.is_open if _breaker is not None else False
        # the admission window: the controller resizes it each tick. Shrinking never evicts a
        # holder; it holds new admissions until fewer than the new limit are in flight
        init_lim = int(getattr(self.controller, "initial", getattr(self.controller, "limit", 16)))
        self._capacity = anyio.CapacityLimiter(init_lim)
        self._prev_tick_limit = init_lim
        self._counts = _TickCounts()
        self.retries_total = 0  # retry attempts over the run (backpressure counts rows, not attempts)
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
        self._task: asyncio.Task | None = None
        self._closing = False  # __aexit__ has begun: the controller loop is being stopped
        self._t0 = self._t_last = time.monotonic()
        self._last_tokens = 0
        self._token_metric: TokenMetric = "rows"  # updated per tick with completions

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

    def observe(self, attempt: Attempt) -> None:
        """The one way outcomes reach the controller: AdaptiveClient's transport calls it after
        every attempt, and an embedder driving its own transport does the same. Report each
        attempt as it ends, not when the row is done, and set `pressure` at most once per row,
        even across its retries: the controller cuts on the share of rows under pressure, and
        per-attempt pressure would let one row that always fails cut the window on every retry."""
        counts = self._counts
        if attempt.ok:
            counts.successes += 1
            if not attempt.retried:
                counts.clean_successes += 1
            self.tokens_total += attempt.tokens
            reported = attempt.tokens_reported if attempt.tokens_reported is not None else attempt.tokens > 0
            if reported:
                counts.token_successes += 1
            comp = attempt.completion_tokens
            prompt = attempt.prompt_tokens
            # Direct embedders passing legacy `tokens=N` without separate prompt/completion counts.
            if comp == 0 and prompt == 0 and attempt.tokens > 0:
                comp = attempt.tokens
            if comp > 0:
                counts.completion_tokens += comp
                counts.comp_token_successes += 1
            if prompt > 0:
                counts.prompt_tokens += prompt
                counts.prompt_token_successes += 1
            if reported and comp == 0 and prompt == 0:
                counts.explicit_zero_token_successes += 1
            if attempt.latency_s is not None:
                counts.latencies.append(attempt.latency_s)
        if attempt.pressure:
            counts.backpressure += 1
        if attempt.retry:
            counts.retries += 1
            self.retries_total += 1
        if attempt.outcome == "rate_limited":
            counts.err_429 += 1
        elif attempt.outcome == "server_error":
            counts.err_5xx += 1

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
        ordered = sorted(self._latencies)
        idx = min(len(ordered) - 1, max(0, int(0.9 * len(ordered) + 0.999999) - 1))
        return ordered[idx]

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
            with _ACTIVE_CTRL_LOCK:
                if self.controller in _ACTIVE_EVENT_CONTROLLERS:
                    raise RuntimeError(
                        "EventController instance is already active in another AdaptiveLimiter; "
                        "create a separate controller per concurrent run"
                    )
                _ACTIVE_EVENT_CONTROLLERS.add(self.controller)
                self._owns_event_ctrl = True
            try:
                we._call_ctrl("reset", we._ctrl.reset)
                init_lim = we._validate_limit(
                    we._call_ctrl("initial", lambda: we._ctrl.initial),
                    "initial",
                )
                self._capacity.total_tokens = init_lim
                we.reset_wire_state()
            except BaseException:
                with _ACTIVE_CTRL_LOCK:
                    _ACTIVE_EVENT_CONTROLLERS.discard(self.controller)
                    self._owns_event_ctrl = False
                raise
        self._t0 = self._t_last = time.monotonic()
        self._closing = False  # entered again after an earlier exit: supervise the new loop
        self._counts = _TickCounts()  # fresh run: discard any unticked counts from a prior exit
        self.ticks = []
        self.retries_total = 0
        self._wait = dict.fromkeys(self._wait, 0.0)
        self._prep_n = 0
        self._source_n = 0
        self._latencies.clear()
        self._last_tokens = self.tokens_total
        self._token_metric = "rows"  # fresh run: don't carry token-reporting state across runs
        self._peak_active = len(self._active)
        self._tick_event_reason = None
        self._prev_tick_limit = self.limit
        self._last_breaker_opens = self._breaker.opens if self._breaker is not None else 0
        self._breaker_was_open = self._breaker.is_open if self._breaker is not None else False
        self._task = asyncio.create_task(self._loop())
        return self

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
            if failure is None:
                return
            if not exc or exc[0] is None:
                raise failure  # a crashed tick loop surfaces here, never dies silently
            log.warning(
                "controller loop also failed (primary exception wins)"
            )  # never mask the body's exception
        finally:
            if self._owns_event_ctrl:
                with _ACTIVE_CTRL_LOCK:
                    _ACTIVE_EVENT_CONTROLLERS.discard(self.controller)
                    self._owns_event_ctrl = False

    async def _loop(self):
        while True:
            await asyncio.sleep(TICK_S)
            await self._tick()

    async def _tick(self):
        counts, self._counts = self._counts, _TickCounts()
        peak_active = max(len(self._active), self._peak_active)
        self._peak_active = len(self._active)
        self._latencies.extend(counts.latencies)
        now = time.monotonic()
        dt = now - self._t_last
        tick_tokens = self.tokens_total - self._last_tokens
        total_tok_s = tick_tokens / dt if dt > 0 else 0.0
        self._last_tokens, self._t_last = self.tokens_total, now
        loop_lag_s = max(0.0, dt - TICK_S, self._wait["parse"])
        snap_limit = self._prev_tick_limit if self._is_event else self.limit
        bound_by, input_bound = self._bound_by(dt, loop_lag_s, limit_ref=snap_limit)
        # 3-tier token metric identity: uniform completion_tokens (chat/responses) -> uniform
        # prompt_tokens (/v1/embeddings, /v1/decisions) -> rows (audio/images/mixed/explicit-0).
        # Heterogeneous ticks (e.g. mixing prompt-only and completion-only) fall back to "rows"
        # instead of fabricating 0.0 completion throughput; all-explicit-zero ticks preserve
        # obs_tok_s=0.0 with metric="rows" so positive completion evidence is never diluted.
        if counts.successes > 0:
            if counts.comp_token_successes == counts.successes:
                self._token_metric = "completion"
                obs_tok_s: float | None = counts.completion_tokens / dt if dt > 0 else 0.0
            elif counts.prompt_token_successes == counts.successes:
                self._token_metric = "prompt"
                obs_tok_s = counts.prompt_tokens / dt if dt > 0 else 0.0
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
            tick_s=dt if dt > 0 else None,
            active=self.active if self._track_active else None,
            peak_active=peak_active if self._track_active else None,
            oldest_active_s=self.oldest_active_s if self._track_active else None,
            active_retries=self.active_retries if self._track_active else 0,
        )
        breaker = self._breaker
        breaker_paused = False
        if breaker is not None:
            is_open = breaker.is_open
            if is_open or breaker.opens != self._last_breaker_opens or self._breaker_was_open:
                breaker_paused = True
            self._last_breaker_opens = breaker.opens
            self._breaker_was_open = is_open
        if self._is_event:
            event_ctrl = self.controller
            assert isinstance(event_ctrl, EventController)
            assert self._wire_events is not None
            prev_limit = snap_limit
            if breaker_paused:
                new_limit = self._wire_events._validate_limit(
                    self._wire_events._call_ctrl("note_pause", event_ctrl.note_pause, now),
                    "note_pause",
                )
                self._capacity.total_tokens = new_limit
                self._wire_events._pulse()
                reason = "hold:breaker"
                tick_limit = prev_limit
            else:
                if input_bound:
                    note_ib = getattr(event_ctrl, "note_input_bound", None)
                    if callable(note_ib):
                        ib_lim = self._wire_events._validate_limit(
                            self._wire_events._call_ctrl("note_input_bound", note_ib, now),
                            "note_input_bound",
                        )
                        self._capacity.total_tokens = ib_lim
                        self._wire_events._pulse()
                        ib_reason = str(
                            self._wire_events._call_ctrl("last_reason", lambda: event_ctrl.last_reason)
                        )
                        if ib_reason != "hold":
                            self._wire_events._record_reason(ib_reason)
                new_limit = self._wire_events._read_limit()
                reason = self._tick_event_reason or "hold"
                tick_limit = prev_limit
            self._tick_event_reason = None
            self._prev_tick_limit = new_limit
        else:
            tick_limit = self.limit
            if breaker_paused:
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
        tick_tok_s: float | None = (
            total_tok_s if (counts.token_successes > 0 or self._token_metric != "rows") else None
        )
        has_tok = counts.token_successes > 0 or self._token_metric != "rows"
        prompt_tok_s: float | None = (counts.prompt_tokens / dt if dt > 0 else 0.0) if has_tok else None
        comp_tok_s: float | None = (counts.completion_tokens / dt if dt > 0 else 0.0) if has_tok else None
        tick_decisions: list[dict[str, Any]] = []
        tick_paused_s = 0.0
        tick_phase: str | None = None
        tick_ceiling: int | None = None
        if self._is_event:
            raw_phase = getattr(self.controller, "phase", None)
            tick_phase = str(raw_phase) if raw_phase is not None else None
            raw_ceil = getattr(self.controller, "ceiling", None)
            tick_ceiling = int(raw_ceil) if isinstance(raw_ceil, int) else None
            drain_p = getattr(self.controller, "drain_paused_s", None)
            if callable(drain_p):
                tick_paused_s = float(drain_p())
            drain_d = getattr(self.controller, "drain_decisions", None)
            if callable(drain_d):
                raw_decs = drain_d()
                for d in raw_decs:
                    d_copy = dict(d)
                    if "t" in d_copy and isinstance(d_copy["t"], (int, float)):
                        d_copy["t"] = round(max(0.0, float(d_copy["t"]) - self._t0), 2)
                    tick_decisions.append(d_copy)
            tick_tok_metric = (
                "tokens"
                if (counts.comp_token_successes > 0 or counts.prompt_token_successes > 0)
                else ("rows" if counts.successes > 0 else self._token_metric)
            )
        else:
            if isinstance(self.controller, Auto):
                tick_phase = type(self.controller.state.phase).__name__.lower()
                c_obj = self.controller.state.ceiling
                tick_ceiling = c_obj.limit if c_obj is not None else None
            tick_tok_metric = self._token_metric if obs_tok_s is not None else "rows"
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
            next_limit=int(new_limit),
            dt_s=dt,
            active=self.active if self._track_active else None,
            breaker_open=breaker_paused,
            source_n=self._source_n,
            latency_p90_s=latency_p90_s,
            prompt_tok_s=prompt_tok_s,
            completion_tok_s=comp_tok_s,
            throughput_metric=tick_tok_metric,
            phase=tick_phase,
            ceiling=tick_ceiling,
            paused_s=tick_paused_s,
            errors_429=counts.err_429,
            errors_5xx=counts.err_5xx,
            decisions=tick_decisions,
        )
        self.ticks.append(rec)
        if self.on_tick:
            self.on_tick(rec)
        self._wait = dict.fromkeys(self._wait, 0.0)
        self._source_n = 0
        self._prep_n = 0
        if not self._is_event:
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
