"""The adaptive middle, transport-agnostic first.

AdaptiveLimiter — window + controller + signals behind slot()/observe(): a
drop-in for a fixed asyncio.Semaphore in someone else's stack (datatrove's
InferenceRunner, a DataDesigner-style admission seam). It never touches HTTP.

AdaptiveClient — AdaptiveLimiter + the HTTP transport (retry ladder, breaker):
`await client.send(request)` with everything handled (`post()` remains a compat wrapper).

through() — the pipeline itself — lives in saturate/pipeline.py (docs/pipeline.md).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import statistics
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
from decimal import Decimal
from fractions import Fraction
from typing import Any, Literal

import anyio

from saturate import settings, transport
from saturate.controller import TICK_S, Auto, Fixed, Obs
from saturate.http import HttpClient, Timeouts
from saturate.signals import REQUEST_UNITS, Capacity, Gauges, HttpScrape, Null, SignalSource, probe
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
    token_successes: int = 0  # successes that reported a token count (even 0)
    backpressure: int = 0  # rows, not attempts: each row reports its pressure once
    retries: int = 0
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


class _Slot:
    def __init__(self, limiter: AdaptiveLimiter):
        self._l = limiter
        self._entered = False  # a slot is entered once: the limiter keys its waiters by slot

    def _check(self):
        """A controller loop that has ended while the limiter is open fails admissions for the
        whole run (never as row errors): crashed, or cancelled by someone other than __aexit__."""
        task = self._l._task
        if task is None or not task.done() or self._l._closing:
            return
        if task.cancelled():
            raise FatalTransportError("controller loop was cancelled while the run was going")
        if task.exception() is not None:
            raise FatalTransportError(f"controller loop died: {task.exception()!r}")

    async def __aenter__(self) -> None:
        await self.acquire()

    async def __aexit__(self, *exc: object) -> None:
        self.release()

    async def acquire(self) -> None:
        """Wait for a free slot. `async with limiter.slot():` calls this and release() for you;
        call them directly to hand a slot from the task that acquired it to another task."""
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
        except BaseException:
            self._give_back()
            raise
        self._l._admitted[self] = admitted

    def release(self) -> None:
        """Give the slot back; any task may call it. Synchronous: no cancellation can interrupt it."""
        self._l._admitted.pop(self, None)  # never in the way of the release: a leaked count wedges admission
        self._give_back()

    def _give_back(self) -> None:
        self._l._capacity.release_on_behalf_of(self)
        self._entered = False


async def _wait_for_loop(task: asyncio.Task) -> asyncio.CancelledError | None:
    """Wait for a stopping controller loop to finish. A cancel of the caller is held until the
    loop has finished and then returned, to be raised; a second cancel stops the waiting."""
    caller_cancel = None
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

    Signals are optional (an HttpScrape, or None for blind mode). The tick loop
    runs while the limiter's context is open and drives the controller from
    observed outcomes + delivered tokens + gauges.
    """

    def __init__(
        self,
        window: Fixed | Auto | None = None,
        signals: SignalSource | None = None,
        on_tick: Callable[[Tick], None] | None = None,
        _breaker: Breaker | None = None,
        _track_active: bool = False,
    ):
        self.controller = window or Auto()
        self._track_active = _track_active
        self._active: dict[object, tuple[float, bool]] = {}  # attempt token -> (start monotonic, is_retry)
        self.signals: SignalSource = signals or Null()
        self.on_tick = on_tick
        self._breaker = _breaker
        self._last_breaker_opens = _breaker.opens if _breaker is not None else 0
        self._breaker_was_open = _breaker.is_open if _breaker is not None else False
        # the admission window: the controller resizes it each tick. Shrinking never evicts a
        # holder; it holds new admissions until fewer than the new limit are in flight
        self._capacity = anyio.CapacityLimiter(int(getattr(self.controller, "initial", 16)))
        self._counts = _TickCounts()
        self.retries_total = 0  # retry attempts over the run (backpressure counts rows, not attempts)
        self.ticks: list[Tick] = []
        self.tokens_total = 0
        self._wait = {"source": 0.0, "acquire": 0.0, "prep": 0.0, "sink": 0.0}  # seconds since the last tick
        self._prep_n = 0  # to_request calls measured since the last tick
        self.prep_workers = 0  # threads running to_request; 0 = on the event loop itself
        self._admitted: dict[_Slot, float] = {}  # admission time of every request in flight
        self._latencies: deque[float] = deque(maxlen=128)  # successful attempts only; recent is what matters
        self._task: asyncio.Task | None = None
        self._closing = False  # __aexit__ has begun: the controller loop is being stopped
        self._signals_failing = False  # the signal source's last read raised
        self._t0 = self._t_last = time.monotonic()
        self._last_tokens = 0
        self._reports_tokens = False  # updated per tick with completions (never sticks across tokenless runs)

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
            self.tokens_total += attempt.tokens
            reported = attempt.tokens_reported if attempt.tokens_reported is not None else attempt.tokens > 0
            if reported:
                counts.token_successes += 1
            if attempt.latency_s is not None:
                counts.latencies.append(attempt.latency_s)
        if attempt.pressure:
            counts.backpressure += 1
        if attempt.retry:
            counts.retries += 1
            self.retries_total += 1

    def note_source_wait(self, seconds: float) -> None:
        """Time the source iterator took to yield a row."""
        self._wait["source"] += seconds

    def note_sink_wait(self, seconds: float) -> None:
        """Time a new row waited for room in the backlog: the output, not the engine, was behind."""
        self._wait["sink"] += seconds

    def note_prep(self, seconds: float) -> None:
        """Wall time one `to_request` call took (where it ran: the loop, or a prepare thread)."""
        self._wait["prep"] += seconds
        self._prep_n += 1

    def _bound_by(self, dt: float, loop_lag_s: float) -> tuple[str | None, bool]:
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
        w = self._wait
        prep = w["prep"] / max(1, self.prep_workers)  # per-worker occupancy of the prepare stage
        # the stages outside the engine that can starve admission: the input, building requests,
        # and the output (new rows wait for room in the backlog when writing falls behind)
        outside = {"source": w["source"], "prep": prep, "sink": w["sink"]}
        stage = max(outside, key=outside.__getitem__)  # ties go to the first: source, prep, sink
        if self.inflight < 0.5 * self.limit and outside[stage] >= 0.25 * dt:
            return stage, True
        if self.prep_workers == 0 and w["prep"] >= 0.5 * dt:
            return "prep", False
        if loop_lag_s >= 0.5 * dt:
            return "loop", False
        if self.inflight >= self.limit or w["acquire"] > w["source"] + w["prep"]:
            return "engine", False
        return None, False

    @property
    def latency_s(self) -> float | None:
        """p50 duration of recent successful attempts (None before the first)."""
        return statistics.median(self._latencies) if self._latencies else None

    @property
    def oldest_s(self) -> float | None:
        """Age of the oldest request in flight (None when nothing is in flight)."""
        return time.monotonic() - min(self._admitted.values()) if self._admitted else None

    async def __aenter__(self) -> AdaptiveLimiter:
        self._t0 = self._t_last = time.monotonic()
        self._closing = False  # entered again after an earlier exit: supervise the new loop
        self._signals_failing = False  # and warn again if the source still fails
        self._counts = _TickCounts()  # fresh run: discard any unticked counts from a prior exit
        self._last_tokens = self.tokens_total
        self._reports_tokens = False  # fresh run: don't carry token-reporting state across runs
        self._last_breaker_opens = self._breaker.opens if self._breaker is not None else 0
        self._breaker_was_open = self._breaker.is_open if self._breaker is not None else False
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *exc: object) -> None:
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
        log.warning("controller loop also failed (primary exception wins)")  # never mask the body's exception

    async def _loop(self):
        while True:
            await asyncio.sleep(TICK_S)
            await self._tick()

    async def _read_gauges(self) -> Gauges | None:
        """The signal source's gauges for this tick; None when it has none, or when it raised.
        Gauges are advice to the controller: a source that fails costs the tick its gauges
        (blind mode, as for an endpoint without metrics), never the run. A run of failures is
        logged once, when it starts, and once more when the source reads again."""
        try:
            gauges = await self.signals.read()
        except Exception as e:
            if not self._signals_failing:
                log.warning(f"signal source failed: {e!r}; running without gauges until it recovers")
            self._signals_failing = True
            return None
        if self._signals_failing:
            log.info("signal source reads again")
        self._signals_failing = False
        return gauges

    async def _tick(self):
        t_scrape = time.monotonic()
        gauges = await self._read_gauges()
        # everything since the last tick, read together with no await in between: reports that
        # arrived during the scrape count in this decision, and a cancelled scrape loses none
        counts, self._counts = self._counts, _TickCounts()
        self._latencies.extend(counts.latencies)
        now = time.monotonic()  # actual elapsed, not TICK_S: scrape latency skews the rate
        dt = now - self._t_last
        tok_s = (self.tokens_total - self._last_tokens) / dt if dt > 0 else 0.0
        self._last_tokens, self._t_last = self.tokens_total, now
        # the tick slept TICK_S and scraped; anything beyond that is time the loop was blocked
        loop_lag_s = max(0.0, dt - TICK_S - (now - t_scrape))
        bound_by, input_bound = self._bound_by(dt, loop_lag_s)
        g: Gauges = gauges or {}
        # A tick whose completions reported tokens sets _reports_tokens=True and feeds tok_s
        # (including explicit 0-token reports); a tick whose completions were all tokenless
        # clears _reports_tokens so mixed workloads fall back cleanly to rows/s instead of
        # freezing at tok_s=0.0. Zero completions while requests sit on the wire on a
        # token-reporting endpoint reads 0.0 (stall signal); when tracked, rows parked off the
        # wire in retry/quota sleeps read None.
        if counts.successes > 0:
            self._reports_tokens = counts.token_successes > 0
            obs_tok_s: float | None = tok_s if self._reports_tokens else None
        elif (self.active > 0 if self._track_active else self.inflight > 0) and self._reports_tokens:
            obs_tok_s = 0.0
        else:
            obs_tok_s = None
        latency_s = self.latency_s
        obs = Obs(
            waiting=g.get("waiting"),
            running=g.get("running"),
            inflight=self.inflight,
            backpressure=counts.backpressure,
            successes=counts.successes,
            input_bound=input_bound,
            kv=g.get("kv"),
            hits=g.get("hits"),
            tok_s=obs_tok_s,
            preempts=g.get("preempts"),
            latency_s=latency_s,
            oldest_s=self.oldest_s,
            tick_s=dt if dt > 0 else None,
            active=self.active if self._track_active else None,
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
        if breaker_paused:
            if isinstance(self.controller, Auto):
                self.controller.note_pause()
            new_limit = self.limit
            reason = "hold"
        else:
            new_limit = self.controller.decide(obs, self.limit)
            reason = self.controller.last_reason
        rec = tick_record(
            now - self._t0,
            self.limit,
            self.inflight,
            gauges,
            counts.backpressure,
            counts.successes,
            input_bound,
            tok_s,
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
        )
        self.ticks.append(rec)
        if self.on_tick:
            self.on_tick(rec)
        self._wait = dict.fromkeys(self._wait, 0.0)
        self._prep_n = 0
        self._capacity.total_tokens = int(new_limit)  # the setter takes an int, never a float


class _EngineBudget:
    """The client's own copy of an engine's admission count, for an engine that rejects past
    its capacity and counts something smaller than a request (TEI: one permit per input, so 512
    permits admit eight requests of 64 texts, and reject the ninth). A request holds as many
    units as the engine takes for it, for the whole row (its retries included), so this client
    alone does not ask the engine for more than it admits. One exception: after a client-side
    timeout the engine may still be working on the abandoned request, and can reject the retry.
    The window still counts requests.

    Units are taken all or none, in arrival order: a large request is not overtaken for ever by
    small ones. Another client of the same server is not counted, so its requests can still
    cause rejections here."""

    def __init__(self, capacity: Capacity):
        self.engine, self.total = capacity.engine, capacity.requests
        self.free = self.total
        self.units_of = REQUEST_UNITS[capacity.engine]
        self._waiters: deque[tuple[int, asyncio.Future[None]]] = deque()

    def units(self, req: Request) -> int:
        """How many units the engine takes for `req`."""
        return self.units_of(req.route, req.json)

    @contextlib.asynccontextmanager
    async def hold(self, units: int) -> AsyncGenerator[None]:
        """Hold `units` while a request is with the engine."""
        await self._take(units)
        try:
            yield
        finally:
            self._give(units)

    async def _take(self, units: int) -> None:
        if not self._waiters and units <= self.free:
            self.free -= units
            return
        entry = (units, asyncio.get_running_loop().create_future())
        self._waiters.append(entry)
        try:
            await entry[1]
        except BaseException:
            if entry in self._waiters:  # cancelled while waiting: those behind may now fit
                self._waiters.remove(entry)
                self._wake()
            elif entry[1].done() and not entry[1].cancelled():  # granted, then cancelled
                self._give(units)
            raise

    def _give(self, units: int) -> None:
        self.free += units
        self._wake()

    def _wake(self) -> None:
        while self._waiters and self._waiters[0][0] <= self.free:
            units, waiter = self._waiters.popleft()
            if waiter.done():  # cancelled: its task removes nothing more and takes nothing
                continue
            self.free -= units
            waiter.set_result(None)


def _check_window(window: object, owner: str = "AdaptiveClient") -> None:
    """Refuse a non-controller window at construction; duck-typed controllers with decide() pass."""
    if window is None or (not isinstance(window, type) and callable(getattr(window, "decide", None))):
        return
    raise ValueError(
        f"{owner} requires window to be Fixed, Auto, or a controller with decide() (or None), not {window!r}"
    )


class AdaptiveClient:
    """AdaptiveLimiter + HTTP transport. `await client.send(request)` acquires a
    slot, runs the retry ladder + breaker, feeds the controller, and returns
    `(Response | None, Failure | None)`. `post()` remains a body-only compatibility
    wrapper. Use as an async context manager."""

    def __init__(
        self,
        endpoint: str,
        window: Fixed | Auto | None = None,
        headers: Mapping[str, str] | None = None,
        read_timeout: float | Decimal | Fraction | None = 1800.0,
        signal_source: Literal["auto", "none"] = "auto",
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
        settings.check_signal_source("AdaptiveClient", signal_source)
        # a row's attempts share one wall-clock budget; it must hold a retry of a long request,
        # so by default it grows with the read timeout (300 s floor: 3600 s at the default 1800)
        if retry_budget_s is not None:
            self.retry_budget_s = retry_budget_s
        else:
            assert read_timeout is not None  # check_durations refused None/None
            self.retry_budget_s = max(transport.RETRY_BUDGET_S, 2 * read_timeout)
        self._timeouts = Timeouts(read=read_timeout, **(clean_timeouts or {}))
        self._headers, self._proxy = headers or {}, proxy
        self._signal_source, self._window, self._on_tick = signal_source, window, on_tick
        self._client, self.limiter, self.breaker = self._build()
        self._budget: _EngineBudget | None = None  # set by the probe, for an engine that needs one

    def _build(self) -> tuple[HttpClient, AdaptiveLimiter, Breaker]:
        """A fresh HTTP client, limiter and breaker: the objects a run uses and leaves spent.
        Built at construction, so none is ever None; the client opens no connection and the
        limiter starts no tick loop until `async with`."""
        client = HttpClient(headers=self._headers, timeouts=self._timeouts, proxy=self._proxy)
        signals = Null() if self._signal_source == "none" else HttpScrape(client, self.base)
        breaker = Breaker()
        limiter = AdaptiveLimiter(
            self._window,
            signals=signals,
            on_tick=self._on_tick,
            _breaker=breaker,
            _track_active=True,
        )
        return client, limiter, breaker

    async def __aenter__(self) -> AdaptiveClient:
        if self._client.closed:  # entered again after an earlier `async with`: start fresh
            self._client, self.limiter, self.breaker = self._build()
        try:
            await self._begin()
            await self.limiter.__aenter__()
        except BaseException:  # cancelled or failed before the run began: nothing else will close it
            await self._client.aclose()
            raise
        return self

    async def _begin(self) -> None:
        """Before the first request: probe the engine once (unless signals are off), so the
        scrape reads its metrics path and Auto starts its run from its capacity (Auto.begin)."""
        found = None if self._signal_source == "none" else await probe(self._client, self.base)
        if found is not None and isinstance(self.limiter.signals, HttpScrape):
            self.limiter.signals.identify(found)
        capacity = found.capacity if found is not None else None
        # an engine that rejects past a capacity it does not count in requests: any window,
        # Fixed or Auto, must keep this client's requests within what the engine admits
        counted = capacity is not None and not capacity.queues and capacity.engine in REQUEST_UNITS
        self._budget = None
        if capacity is not None and counted:
            self._budget = _EngineBudget(capacity)
        controller = self.limiter.controller
        if not isinstance(controller, Auto):
            return
        controller.begin(capacity)
        self.limiter.set_limit(controller.initial)
        if capacity is not None:
            what = "inputs (a request takes one per input)" if counted else "requests"
            log.info(
                f"{capacity.engine} reports {capacity.requests} {what} at once"
                f"{'' if capacity.queues else ' (and rejects the rest)'}: "
                f"starting at {controller.initial}"
            )

    async def __aexit__(self, *exc: object) -> None:
        try:
            await self.limiter.__aexit__(*exc)  # may re-raise a crashed tick loop
        finally:
            await self._client.aclose()  # ... which must never leak the HTTP client

    @property
    def dialect(self) -> str | None:
        return getattr(self.limiter.signals, "dialect", None)

    async def send(
        self,
        request: Request | Mapping[str, Any],
        route: str = "/chat/completions",
        on_admit: Callable[[], None] | None = None,
    ) -> tuple[Response | None, Failure | None]:
        """Send one request and return `(Response, None)` on 2xx or `(None, Failure)` on failure.

        `on_admit` fires right before the first wire send (once the request holds its window
        slot, engine units, and breaker permission — keeping `through()`'s prepared-body bound
        intact while paused on an open breaker)."""
        limiter = self.limiter
        http_client = self._client
        breaker = self.breaker
        budget = self._budget
        req = coerce_request(request, route)
        breaker.check_alive()
        units = budget.units(req) if budget is not None else 0
        if budget is not None and units > budget.total:  # the engine can never admit it: not sent
            return None, Failure(
                "engine limit",
                f"request has {units} inputs, more than {budget.engine} admits at once "
                f"({budget.total}): send fewer inputs per row, or raise the engine's limit",
            )
        async with limiter.slot():
            if budget is None:
                return await call_endpoint(
                    http_client,
                    self.base,
                    req,
                    breaker,
                    limiter.observe,
                    self.retry_budget_s,
                    on_admit=on_admit,
                    on_attempt=limiter._active_attempt,
                )
            async with budget.hold(units):  # for the whole row, its retries and their backoff included
                return await call_endpoint(
                    http_client,
                    self.base,
                    req,
                    breaker,
                    limiter.observe,
                    self.retry_budget_s,
                    on_admit=on_admit,
                    on_attempt=limiter._active_attempt,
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
