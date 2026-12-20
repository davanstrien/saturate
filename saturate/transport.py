"""Transport: typed Request union, retry ladder, circuit breaker.

Transport is a protocol seam (decision 15): this module is the HTTP
implementation; an in-process engine transport (vLLM AsyncLLM, sgl.Engine)
slots in post-v1 behind the same call shape.

Retry discipline (patterns per hynek/stamina; implementation ours because
429/timeout events must feed the controller live): explicit allowlist only,
exponential backoff with full jitter, capped by attempts AND total time,
Retry-After honored on 429/408/5xx. 3xx and other 4xx = poison row, never
retried, never a breaker event; 408 = transient timeout (retry + pressure +
breaker fail); 429 with Retry-After = a paced quota, not saturation: wait,
don't cut.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import dataclasses
import logging
import math
import random
import re
import time
from collections import deque
from collections.abc import Callable, Mapping
from datetime import timezone
from email.message import Message
from typing import Any, Literal

from multidict import CIMultiDict, CIMultiDictProxy

from saturate.http import HttpClient, Reply, TransportError, multipart, resendable

log = logging.getLogger(__name__)

RETRY_ACTIVE = True  # kill-switch: flip off in tests for determinism
RETRY_BUDGET_S = 300.0  # the floor of a row's retry wall-clock; AdaptiveClient scales it with read_timeout
MAX_RETRY_WAIT_S = 86400.0  # 429 Retry-After header limit when budget_s is inf (24 h, before jitter)
BACKOFF_BASE_S = 1.0  # first jittered backoff ceiling; doubles per retry up to 60 s


ResponseMode = Literal["json", "text", "bytes"]
_RESPONSE_MODES: tuple[str, ...] = ("json", "text", "bytes")
_HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
# CPython codecs with _is_text_encoding=True that transform escapes/IDNA or have no real charset.
_NON_CHARSET_CODECS = frozenset(
    {"unicode-escape", "raw-unicode-escape", "idna", "punycode", "undefined", "charmap"}
)
_NON_NEG_INT = re.compile(r"\d+", re.ASCII)
_MAX_TOKEN_COUNT = 10**15  # bounds per-response accounting against int-str limits and float overflow


class FatalTransportError(RuntimeError):
    """Run-level failure: aborts the run — never a durable row error. Raised when the circuit
    breaker gives up (the shared outage outlives `max_open_s`), when a breaker-failing half-open
    trial cannot resend a one-shot multipart request (its files are not held in memory as
    bytes, e.g. an open file), and by `through()`/`pump()` when `fail_fast` trips or a
    controller tick loop dies."""


class _BudgetExpired(Exception):
    """Internal control signal: finite row retry budget elapsed before a scheduled resend ran."""


@dataclasses.dataclass(init=False)
class Request:
    """Typed request union: json XOR multipart, discriminated by `kind`, with `response`
    selecting how a 2xx reply body is decoded (`"json"`, `"text"`, or `"bytes"`)."""

    kind: Literal["json", "multipart"]
    route: str
    json: dict[str, Any] | None = None
    data: dict[str, Any] | None = None
    files: dict[str, Any] | None = None
    response: ResponseMode = "json"

    def __init__(
        self,
        kind: Literal["json", "multipart"],
        route: str,
        json: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        files: Mapping[str, Any] | None = None,
        response: ResponseMode = "json",
    ) -> None:
        if kind not in ("json", "multipart"):
            raise ValueError(f"Request.kind must be 'json' or 'multipart', got {kind!r}")
        if response not in _RESPONSE_MODES:
            raise ValueError(f"Request.response must be one of {_RESPONSE_MODES}, got {response!r}")
        if kind == "json":
            if data is not None or files is not None:
                raise ValueError("Request(kind='json') cannot set data or files")
            if json is None:
                raise ValueError("Request(kind='json') requires json")
            if not isinstance(json, Mapping):
                raise TypeError(f"Request.json must be a mapping, got {type(json).__name__}")
            self.json = json if isinstance(json, dict) else dict(json)
            self.data = None
            self.files = None
        else:
            if json is not None:
                raise ValueError("Request(kind='multipart') cannot set json")
            if data is not None and not isinstance(data, Mapping):
                raise TypeError(f"Request.data must be a mapping or None, got {type(data).__name__}")
            if files is None:
                raise ValueError("Request(kind='multipart') requires files")
            if not isinstance(files, Mapping):
                raise TypeError(f"Request.files must be a mapping, got {type(files).__name__}")
            if not files:
                raise ValueError("Request(kind='multipart') requires a non-empty files mapping")
            self.json = None
            self.data = None if data is None else (data if isinstance(data, dict) else dict(data))
            self.files = files if isinstance(files, dict) else dict(files)
        self.kind = kind
        self.route = route
        self.response = response


@dataclasses.dataclass(frozen=True, slots=True)
class Response:
    """Decoded 2xx HTTP response: parsed body, case-insensitive headers, and status code."""

    body: Any
    headers: Mapping[str, str]
    status_code: int

    def __post_init__(self) -> None:
        if not isinstance(self.headers, CIMultiDictProxy):
            object.__setattr__(self, "headers", CIMultiDictProxy(CIMultiDict(self.headers)))


@dataclasses.dataclass(frozen=True, slots=True)
class Failure:
    """Structured row failure: stable `kind` for `Stats.error_counts` and diagnostic `message`."""

    kind: str
    message: str

    def __str__(self) -> str:
        return self.message


def make_json_request(route: str, json: Mapping[str, Any], *, response: ResponseMode = "json") -> Request:
    """Build a JSON POST request to `route`."""
    if not isinstance(json, Mapping):
        raise TypeError(f"make_json_request requires a mapping json body, got {type(json).__name__}")
    body = dict(json) if not isinstance(json, dict) else json
    return Request(kind="json", route=route, json=body, response=response)


def make_multipart_request(
    route: str,
    data: Mapping[str, Any] | None,
    files: Mapping[str, Any],
    *,
    response: ResponseMode = "json",
) -> Request:
    """Build a multipart POST request to `route`."""
    if data is not None and not isinstance(data, Mapping):
        raise TypeError(
            f"make_multipart_request requires a mapping or None for data, got {type(data).__name__}"
        )
    if not isinstance(files, Mapping):
        raise TypeError(f"make_multipart_request requires a mapping for files, got {type(files).__name__}")
    form_data = dict(data) if data is not None and not isinstance(data, dict) else data
    form_files = dict(files) if not isinstance(files, dict) else files
    return Request(kind="multipart", route=route, data=form_data, files=form_files, response=response)


def coerce_request(payload: Request | Mapping[str, Any], route: str) -> Request:
    """Accept a plain dict from to_request (POC recipes) as a json request."""
    if isinstance(payload, Request):
        return payload
    body = dict(payload) if isinstance(payload, Mapping) and not isinstance(payload, dict) else payload
    return Request(kind="json", route=route, json=body)


@dataclasses.dataclass(slots=True)
class _Outage:
    """State that exists IF AND ONLY IF the breaker is OPEN.

    Closed -> `_outage is None and not dead`; Dead -> `dead and _outage is None`."""

    deadline: float
    next_trial_at: float
    owner: object | None = None  # unique lease token when a half-open trial is active


async def _wait_event(ev: asyncio.Event, wait_s: float) -> bool:
    """Wait until `ev` is set or `wait_s` seconds elapse (True iff `ev` fired).

    Never cancels the host task or catches `CancelledError`: a `loop.call_later` timer resolves
    a plain waiter `Future`, so external `Task.cancel()` propagates cleanly on Python 3.10–3.14
    even on simultaneous event-set/timeout + cancel interleavings."""
    if ev.is_set():
        return True
    if wait_s <= 0:
        return False
    if not math.isfinite(wait_s):
        await ev.wait()
        return True
    loop = asyncio.get_running_loop()
    done: asyncio.Future[bool] = loop.create_future()
    ev_task = loop.create_task(ev.wait())
    ev_task.add_done_callback(lambda t: None if (t.cancelled() or done.done()) else done.set_result(True))
    handle = loop.call_later(wait_s, lambda: None if done.done() else done.set_result(False))
    try:
        return (await done) or ev.is_set()
    finally:
        handle.cancel()
        if not ev_task.done():
            ev_task.cancel()
            ev_task.add_done_callback(lambda t: None if t.cancelled() else t.exception())


class _BreakerAttempt:
    """Scoped attempt lease returned by `Breaker.attempt()`.

    Entering acquires permission (closed pass or exclusive half-open trial lease). Call
    `succeeded()` on a decoded 2xx (or non-breaker 3xx/4xx on a trial) or `failed(retry_after=...)`
    on a breaker-failing attempt. Exiting without settling an active trial automatically releases
    its lease without resetting the shared outage deadline or `opens` count."""

    __slots__ = ("_breaker", "epoch", "owner", "deadline")

    def __init__(self, breaker: Breaker) -> None:
        self._breaker = breaker
        self.epoch = 0
        self.owner: object | None = None
        self.deadline: float | None = None

    @property
    def is_trial(self) -> bool:
        return self.deadline is not None

    async def __aenter__(self) -> _BreakerAttempt:
        self.epoch, self.owner, self.deadline = await self._breaker._acquire()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self.owner is not None:
            self._breaker._cancel_trial(self.epoch, self.owner)

    def trial_timeout_s(self) -> float | None:
        """Remaining seconds before the shared outage deadline, or None if not a trial.
        Marks the breaker dead and raises FatalTransportError if already expired."""
        if self.owner is None or self.deadline is None:
            return None
        left = self.deadline - time.monotonic()
        if left <= 0:
            self._breaker._expire_trial(self.epoch, self.owner)
            self._breaker.check_alive()
        return left

    def succeeded(self) -> None:
        """Settle a successful/recovering attempt. Raises FatalTransportError if dead/expired."""
        self._breaker._record_success(self.epoch, self.owner)

    def failed(self, retry_after: float | None = None) -> None:
        """Settle a breaker-failing attempt. Raises FatalTransportError if a trial expires/dies."""
        self._breaker._record_failure(self.epoch, self.owner, retry_after=retry_after)


class Breaker:
    """Sustained all-failure means the server is down, not busy — stop feeding
    rows into the dead zone. Counts consecutive breaker-failing *attempts*
    (5xx, 408, transport errors, unreadable 2xx; poison 3xx/4xx never count);
    opens at `threshold` and recovers via route-agnostic half-open single-trial
    gating using real caller requests (zero synthetic probes), paced by
    `probe_interval` (and any server `Retry-After`) and bounded by one shared
    `max_open_s` deadline per outage."""

    def __init__(self, threshold: int = 8, probe_interval: float = 1.0, max_open_s: float = 600.0):
        if isinstance(threshold, bool) or threshold < 1:
            raise ValueError(f"Breaker.threshold must be >= 1, got {threshold!r}")
        if isinstance(probe_interval, bool) or not math.isfinite(probe_interval) or probe_interval < 0:
            raise ValueError(f"Breaker.probe_interval must be finite and >= 0, got {probe_interval!r}")
        if isinstance(max_open_s, bool) or math.isnan(max_open_s) or max_open_s < 0:
            raise ValueError(f"Breaker.max_open_s must be >= 0, got {max_open_s!r}")
        self.threshold, self.probe_interval, self.max_open_s = threshold, probe_interval, max_open_s
        self.consecutive = 0
        self.opens = 0  # merged epoch + open count: increments by 1 solely on closed -> open
        self.dead = False  # sticky: once max_open_s expires, every check/attempt/sleep raises
        self._outage: _Outage | None = None
        self._changed = asyncio.Event()
        self._queue: deque[object] = deque()

    @property
    def is_open(self) -> bool:
        return self._outage is not None

    def _notify(self) -> None:
        old = self._changed
        self._changed = asyncio.Event()
        old.set()

    def _die(self) -> None:
        if self.dead:
            return
        self.dead = True
        self._outage = None
        self._notify()

    def _expire_if_due(self, now: float) -> None:
        if self._outage is not None and now >= self._outage.deadline:
            self._die()

    def check_alive(self) -> None:
        if self._outage is not None:
            self._expire_if_due(time.monotonic())
        if self.dead:
            raise FatalTransportError(
                f"circuit breaker gave up after {self.max_open_s}s — server is not coming back"
            )

    def _bounded_delay(self, base: float, retry_after: float | None) -> float:
        if retry_after is None or not math.isfinite(retry_after) or retry_after <= 0:
            return base
        capped_ra = min(retry_after, MAX_RETRY_WAIT_S) if not math.isfinite(self.max_open_s) else retry_after
        return max(base, capped_ra)

    def _trip(self, now: float, retry_after: float | None = None) -> None:
        self.opens += 1
        first_delay = self._bounded_delay(0.0, retry_after)
        self._outage = _Outage(deadline=now + self.max_open_s, next_trial_at=now + first_delay)
        self._expire_if_due(now)  # max_open_s == 0 transitions immediately to dead
        if self._outage is not None:
            self._notify()
            log.warning(
                f"circuit OPEN after {self.consecutive} consecutive 5xx/transport "
                "failures — pausing admission, trialing recovery"
            )

    def _record_failure(self, epoch: int, owner: object | None, *, retry_after: float | None = None) -> None:
        now = time.monotonic()
        self._expire_if_due(now)
        if owner is not None:
            self.check_alive()
        if self.dead or epoch != self.opens:
            return  # stale pre-outage completion is inert
        outage = self._outage
        if outage is not None:
            if owner is not None and outage.owner is owner:
                outage.owner = None
                outage.next_trial_at = now + self._bounded_delay(self.probe_interval, retry_after)
                self._notify()
            return
        self.consecutive += 1
        if self.consecutive >= self.threshold:
            self._trip(now, retry_after=retry_after)

    def _record_success(self, epoch: int, owner: object | None) -> None:
        now = time.monotonic()
        self._expire_if_due(now)
        self.check_alive()  # sticky death dominates all returns (trial and stale closed alike)
        if epoch != self.opens:
            return  # stale pre-outage completion never mutates newer epoch state
        outage = self._outage
        if outage is not None:
            if owner is not None and outage.owner is owner:
                self._outage = None
                self.consecutive = 0
                self._notify()
                log.info("circuit CLOSED — server responding again, resuming admission")
            return
        self.consecutive = 0

    def _cancel_trial(self, epoch: int, owner: object) -> None:
        now = time.monotonic()
        self._expire_if_due(now)
        outage = self._outage
        if outage is not None and outage.owner is owner and epoch == self.opens:
            outage.owner = None
            self._notify()

    def _expire_trial(self, epoch: int, owner: object) -> None:
        outage = self._outage
        if outage is not None and outage.owner is owner and epoch == self.opens:
            self._die()

    def fail(self, retry_after: float | None = None) -> None:
        """Record a closed-circuit failure (convenience helper for direct callers and tests)."""
        self._record_failure(self.opens, None, retry_after=retry_after)

    def ok(self) -> None:
        """Reset consecutive closed-circuit failures (convenience helper for direct callers/tests)."""
        if self._outage is not None:
            self._expire_if_due(time.monotonic())
        if not self.dead and self._outage is None:
            self.consecutive = 0

    def attempt(self) -> _BreakerAttempt:
        """Scoped attempt lease: `async with breaker.attempt() as slot:`."""
        return _BreakerAttempt(self)

    async def _acquire(self) -> tuple[int, object | None, float | None]:
        """Acquire `(epoch, owner, deadline)` for one attempt.

        Closed: `(opens, None, None)` immediately without awaiting.
        Dead: raises `FatalTransportError`.
        Open: waits in FIFO order until closed, dead, or elected sole trial `(opens, owner, deadline)`."""
        token: object | None = None
        claimed = False
        try:
            while True:
                self.check_alive()
                outage = self._outage
                if outage is None:
                    return self.opens, None, None
                now = time.monotonic()
                left = outage.deadline - now
                if left <= 0:
                    self._die()
                    self.check_alive()
                is_front = not self._queue or (token is not None and self._queue[0] is token)
                if is_front and outage.owner is None and now >= outage.next_trial_at:
                    owner = object()
                    outage.owner = owner
                    claimed = True
                    return self.opens, owner, outage.deadline
                if token is None:
                    token = object()
                    self._queue.append(token)
                ev = self._changed
                if self._queue[0] is token and outage.owner is None:
                    wait_s = min(max(0.0, outage.next_trial_at - now), left)
                else:
                    wait_s = left
                await _wait_event(ev, wait_s)
        finally:
            if token is not None:
                was_front = bool(self._queue) and self._queue[0] is token
                try:
                    self._queue.remove(token)
                except ValueError:
                    pass
                # Notify only when abandoning the front while unleased (never redundant broadcast on claim).
                if was_front and not claimed and self._outage is not None and self._outage.owner is None:
                    self._notify()

    async def sleep(self, seconds: float) -> None:
        """Interruptible retry backoff: wakes immediately when the breaker trips, closes, or dies,
        and bounds waiting to any active outage deadline so a lone sleeping row never outlives
        `max_open_s`."""
        if seconds <= 0:
            self.check_alive()
            return
        target = time.monotonic() + seconds
        while True:
            self.check_alive()
            now = time.monotonic()
            rem = target - now
            if rem <= 0:
                return
            outage = self._outage
            left_open = None if outage is None else max(0.0, outage.deadline - now)
            wait_s = rem if left_open is None else min(rem, left_open)
            if wait_s <= 0:
                self._expire_if_due(now)
                self.check_alive()
                return
            woke = await _wait_event(self._changed, wait_s)
            if not woke:
                if outage is not None and left_open is not None and wait_s >= left_open:
                    # Revalidate current outage & deadline: recovery may have raced with our timer,
                    # or the timer may have fired slightly early — continue rather than truncating.
                    if self._outage is outage and time.monotonic() >= outage.deadline:
                        self._die()
                    self.check_alive()
                    continue
                return


@dataclasses.dataclass(frozen=True, slots=True)
class Attempt:
    """What one HTTP attempt tells the controller, reported as soon as the attempt ends, not when
    its row is done: a row backing off for minutes must not hide an overload meanwhile.

    When `tokens_reported` is `None` (default), `tokens > 0` marks a token-reporting completion;
    pass `tokens_reported=True` for an explicit 0-token completion or `False` for a tokenless one."""

    ok: bool = False
    retry: bool = False  # a retry is starting: reported before it is sent, so one cancelled
    # mid-flight still counts, in the tick it started; its outcome is a separate report
    pressure: bool = False  # the row's first saturation-shaped failure (reported once per row)
    latency_s: float | None = None  # a success: the attempt alone, no backoff or breaker wait
    tokens: int = 0  # a success: prompt + completion tokens from the response's usage
    tokens_reported: bool | None = None  # None: infer from tokens > 0; explicit True/False overrides


@dataclasses.dataclass(frozen=True, slots=True)
class Outcome:
    """What one failed attempt means for its row. Pure data: `classify` decides it,
    `call_endpoint` acts on it."""

    retry: bool  # worth another attempt (budget, attempt count and request kind permitting)
    pressure: bool  # saturation-shaped: the controller should hear it (once per row)
    breaker_fail: bool  # evidence the server may be down: the breaker counts it
    error: str  # the row's error if this attempt is the last one
    retry_after: float | None = None  # a server-given wait, seconds
    kind: str = "other"  # structured category for Stats.error_counts


def classify(status: int, retry_after: str | None = None, text: str = "") -> Outcome:
    """Classify a non-2xx response per RFC 9110. 3xx/4xx (except 408/429) are poison: no retry,
    no breaker event. 408 is a transient request timeout (retry + pressure + breaker fail). 429
    is pressure unless it carries `Retry-After` (a paced quota). 5xx is intermittent server
    pressure (retry + pressure + breaker fail), honoring `Retry-After` when provided."""
    kind = f"http {status}"
    if 300 <= status < 400:  # redirects are not followed: a config error, not pressure
        return Outcome(
            False, False, False, f"http {status}: endpoint redirects — use the final URL", kind=kind
        )
    if status == 408:
        return Outcome(
            True,
            True,
            True,
            f"http 408 after retries: {text[:300]}",
            _parse_retry_after(retry_after),
            kind=kind,
        )
    if status == 429:  # any Retry-After header marks a paced quota, even one we cannot parse
        return Outcome(
            True,
            retry_after is None,
            False,
            f"http 429 after retries: {text[:300]}",
            _parse_retry_after(retry_after),
            kind=kind,
        )
    if 400 <= status < 500:
        return Outcome(False, False, False, f"http {status}: {text[:300]}", kind=kind)
    return Outcome(
        True,
        True,
        True,
        f"http {status} after retries: {text[:300]}",
        _parse_retry_after(retry_after),
        kind=kind,
    )


def unreadable_body(status: int, text: str, expected: ResponseMode = "json") -> Outcome:
    """A 2xx whose body is unreadable for the expected mode (e.g. proxy HTML maintenance page,
    empty 200 JSON/bytes, truncated JSON): retry and tell the breaker; not saturation."""
    label = "valid JSON" if expected == "json" else expected
    return Outcome(
        True,
        False,
        True,
        f"http {status}: response is not {label}: {text[:300]}",
        kind=f"http {status} (not {expected})",
    )


def response_mode_mismatch(status: int, content_type: str, expected: ResponseMode) -> Outcome:
    """A 2xx whose Content-Type disagrees with `Request.response`: caller misconfiguration, not a
    down server — fail cleanly without retrying or opening the breaker."""
    if content_type == "text/event-stream":
        hint = "streaming SSE response; set stream=false for batch requests"
    else:
        hint = f"pass Request(..., response='bytes') or response='text' (expected {expected})"
    return Outcome(
        False,
        False,
        False,
        f"http {status}: server returned Content-Type {content_type!r}; {hint}",
        kind=f"http {status} (content-type)",
    )


def transport_failure(exc: BaseException) -> Outcome:
    """A timeout, reset or refused connection: pressure, and evidence the server may be down."""
    name = type(exc).__name__
    return Outcome(True, True, True, f"transport: {name}: {exc}", kind=f"transport: {name}")


def next_wait(delay: float, retry_after: float | None = None, uniform=random.uniform) -> tuple[float, float]:
    """(seconds to wait now, the next attempt's delay ceiling). Full jitter up to `delay`, which
    doubles per retry up to 60 s. A server-given Retry-After is jittered upwards too: rows told
    the same wait would otherwise all wake at the same instant and hit the server together."""
    wait = retry_after * uniform(1.0, 1.2) if retry_after is not None else uniform(0, delay)
    return wait, min(delay * 2, 60.0)


async def call_endpoint(
    client: HttpClient,
    base: str,
    req: Request,
    breaker: Breaker,
    observe: Callable[[Attempt], None],
    budget_s: float | None = None,
    on_admit: Callable[[], None] | None = None,
    *,
    on_attempt: Callable[[bool], contextlib.AbstractContextManager[None]] | None = None,
) -> tuple[Response | None, Failure | None]:
    """Returns `(Response, None)` on 2xx or `(None, Failure)` on row failure, handing `observe`
    an `Attempt` as each attempt ends. `classify` decides what a failed attempt means and
    `next_wait` how long to back off; this loop owns the I/O and the budget. When a row's
    attempts fail in different ways, its error names the first failure too (the root cause is
    often the first).

    Poison rows (3xx/4xx except 408/429) never retry; neither does a multipart request that holds
    an open file (the first send reads and closes it: pass bytes for a request that can be
    retried). Budget semantics: a closed FIRST attempt gets the client's full read window (long
    generations are legitimate); retries get their timeout capped to the remaining budget, and
    half-open recovery trials are also capped to the remaining outage deadline (`max_open_s`).
    Time spent waiting on an open breaker or running a failed half-open trial deliberately does
    NOT consume row budgets — a paused pump that recovers must resume its rows, not fail them
    all. Backpressure counts once per row, however many of its attempts fail: a row that always
    fails (a 500 on one bad image) would otherwise cut the window on every retry and hold it at
    the floor. Many rows failing still counts many times; the breaker sees every attempt.
    `budget_s` is the row's total wall-clock for its attempts (RETRY_BUDGET_S when None; `0`
    means first wire send only). Under a finite `budget_s`, any retry wait (backoff or
    `Retry-After`) that meets or exceeds the remaining budget fails the row immediately instead
    of sleeping out the budget. When `budget_s` is infinite, a `Retry-After` header value that
    is non-finite or exceeds MAX_RETRY_WAIT_S (24 h, before 1.0–1.2x upward jitter) fails the
    row immediately with an explicit error instead of hanging indefinitely."""
    url = f"{base.rstrip('/')}{req.route}"
    budget = RETRY_BUDGET_S if budget_s is None else budget_s
    delay, t0 = BACKOFF_BASE_S, time.monotonic()
    pressured = False
    sent_once = False
    first_error: str | None = None
    last_trial_error: str | None = None
    errors: list[str] = []
    last_kind = "retry budget exhausted"

    def left() -> float:
        return budget - (time.monotonic() - t0)

    def fail_out() -> tuple[None, Failure]:
        breaker.check_alive()  # terminal breaker death dominates every row-failure exit
        chain = list(errors)
        if first_error is not None and (not chain or chain[0] != first_error):
            chain.insert(0, first_error)
        if last_trial_error is not None and (not chain or chain[-1] != last_trial_error):
            chain.append(last_trial_error)
        return None, Failure(last_kind if chain else "retry budget exhausted", _row_error(chain))

    def excessive_retry_after(result: Outcome, *, is_trial: bool = False) -> str | None:
        ra = result.retry_after
        if ra is None:
            return None
        if not math.isfinite(budget) and ra > MAX_RETRY_WAIT_S:
            wait_str = f"{ra:g}s" if math.isfinite(ra) else str(ra)
            reason = f"Retry-After {wait_str} exceeds {MAX_RETRY_WAIT_S:g}s limit"
            return result.error.replace(" after retries:", f" ({reason}):", 1)
        if is_trial and not math.isfinite(ra):
            reason = f"Retry-After {ra} exceeds remaining budget"
            return result.error.replace(" after retries:", f" ({reason}):", 1)
        return None

    attempt = 0
    while attempt < 5:
        if sent_once and (not RETRY_ACTIVE or left() <= 0):
            return fail_out()  # hard wall-clock deadline: no wire retry starts past it
        g0 = time.monotonic()
        async with breaker.attempt() as slot:
            t0 += time.monotonic() - g0  # breaker-open wait never consumes the row budget
            rem = left()
            if sent_once and (not RETRY_ACTIVE or rem <= 0):
                return fail_out()  # __aexit__ auto-releases unsettled trial lease

            cap_s: float | None = None
            if slot.is_trial:
                trial_left = slot.trial_timeout_s()  # atomic check: dies & raises if <= 0
                assert trial_left is not None
                cap_s = (
                    min(rem, trial_left)
                    if (sent_once and RETRY_ACTIVE and not math.isinf(rem))
                    else trial_left
                )
            elif sent_once and RETRY_ACTIVE and not math.isinf(rem):
                cap_s = rem

            if not sent_once and on_admit is not None:
                on_admit()  # outside transport try/except: callback errors always propagate directly
                on_admit = None
                if slot.is_trial:
                    trial_left = slot.trial_timeout_s()  # revalidate if on_admit advanced the clock
                    assert trial_left is not None
                    cap_s = (
                        min(rem, trial_left)
                        if (sent_once and RETRY_ACTIVE and not math.isinf(rem))
                        else trial_left
                    )
                else:
                    breaker.check_alive()

            a0 = time.monotonic()

            def _before_post() -> float | None:
                nonlocal sent_once, a0
                trial_left: float | None = None
                if slot.is_trial:
                    trial_left = slot.trial_timeout_s()  # dies & raises FatalTransportError if expired
                    assert trial_left is not None
                else:
                    breaker.check_alive()
                if sent_once:
                    rem_now = left()
                    if not RETRY_ACTIVE or rem_now <= 0:
                        raise _BudgetExpired
                    observe(Attempt(retry=True))  # CONTRACT §6: every wire resend, in the tick it starts
                    a0 = time.monotonic()
                    if trial_left is not None:
                        return min(rem_now, trial_left) if not math.isinf(rem_now) else trial_left
                    return rem_now if not math.isinf(rem_now) else None
                sent_once = True
                a0 = time.monotonic()
                return trial_left

            attempt_is_retry = sent_once
            attempt_cm = (
                (lambda _r=attempt_is_retry, _fn=on_attempt: _fn(_r)) if on_attempt is not None else None
            )
            try:
                result = _read(
                    await _send(
                        client, url, req, cap_s=cap_s, before_send=_before_post, on_attempt=attempt_cm
                    ),
                    req.response,
                )
            except _BudgetExpired:
                return fail_out()  # __aexit__ auto-releases unsettled trial lease without failing breaker
            except (TransportError, TimeoutError, asyncio.TimeoutError) as e:
                result = transport_failure(e)

            if isinstance(result, Response):
                slot.succeeded()  # checks deadline + sticky death before returning any response
                # the latency of the successful attempt alone: retries, backoff and breaker waits are
                # not what a request costs the engine, and the controller's waits are scaled to that
                prompt_tok, comp_tok, reported = response_usage(result)
                observe(
                    Attempt(
                        ok=True,
                        latency_s=time.monotonic() - a0,
                        tokens=prompt_tok + comp_tok,
                        tokens_reported=reported,
                    )
                )
                return result, None

            observe(Attempt(pressure=result.pressure and not pressured))
            pressured = pressured or result.pressure

            if result.breaker_fail:
                bad_ra = excessive_retry_after(result, is_trial=slot.is_trial)
                # Under infinite/non-finite Retry-After, release the trial with default pacing
                # and reject this row explicitly rather than poisoning next_trial_at.
                trial_ra = None if bad_ra is not None else result.retry_after
                slot.failed(retry_after=trial_ra)
                if slot.is_trial:
                    t0 += time.monotonic() - a0  # outage trial time does not consume row budget
                    if not _resendable(req):
                        raise FatalTransportError(
                            "circuit breaker is open and one-shot multipart request cannot be retried "
                            "— pass bytes for retryable uploads"
                        )
                    if bad_ra is not None:
                        errors.append(bad_ra)
                        last_trial_error = None
                        last_kind = result.kind
                        return fail_out()
                    if not RETRY_ACTIVE or budget <= 0:
                        errors.append(result.error)
                        last_trial_error = None
                        last_kind = result.kind
                        return fail_out()
                    if first_error is None and not errors:
                        first_error = result.error
                    last_trial_error = result.error
                    last_kind = result.kind
                    if breaker.probe_interval == 0:
                        await asyncio.sleep(0)  # yield point so synchronous stubs cannot starve others
                    continue
            elif slot.is_trial:
                slot.succeeded()  # non-breaker 3xx/4xx/429 confirms server is alive -> closes circuit

        errors.append(result.error)
        last_trial_error = None
        last_kind = result.kind
        attempt += 1
        if not result.retry or attempt == 5 or not _resendable(req) or not RETRY_ACTIVE:
            return fail_out()
        bad_ra = excessive_retry_after(result)
        if bad_ra is not None:
            errors[-1] = bad_ra
            return fail_out()
        ra = result.retry_after
        wait, delay = next_wait(delay, ra)
        if wait >= left():  # waiting out the remaining budget buys no retry: fail immediately
            if ra is not None and wait > 0:
                wait_str = f"{ra:g}s" if math.isfinite(ra) else str(ra)
                reason = f"Retry-After {wait_str} exceeds remaining budget"
                errors[-1] = result.error.replace(" after retries:", f" ({reason}):", 1)
            return fail_out()
        await breaker.sleep(wait)
    return fail_out()


def _resendable(req: Request) -> bool:
    """Whether the request can be sent again after a failed attempt: a JSON body always, a
    multipart one when its files are held in memory (`saturate.http.resendable`)."""
    return req.kind != "multipart" or resendable(req.files or {})


async def _send(
    client: HttpClient,
    url: str,
    req: Request,
    cap_s: float | None = None,
    before_send: Callable[[], float | None] | None = None,
    on_attempt: Callable[[], contextlib.AbstractContextManager[None]] | None = None,
) -> Reply:
    """One attempt on the wire. A multipart body is built anew for each attempt; when `cap_s`
    is finite (retries and half-open trials), phase timeouts and wall-clock are capped to it
    without cancelling the host task (avoiding Python 3.10/3.11 timeout+cancel races) and
    draining any cancelled child POST before returning so a cancelled trial never overlaps its
    successor; a closed first attempt gets the client's full windows (long generations are
    legitimate)."""
    form = multipart(req.data, req.files or {}) if req.kind == "multipart" else None
    if cap_s is not None and math.isfinite(cap_s):
        loop = asyncio.get_running_loop()
        effective_cap = cap_s
        done: asyncio.Future[bool] = loop.create_future()
        handle: asyncio.TimerHandle | None = None

        async def _post() -> Reply:
            nonlocal effective_cap, handle
            if before_send is not None:
                live_cap = before_send()
                if live_cap is not None and math.isfinite(live_cap) and live_cap < effective_cap:
                    effective_cap = live_cap
                    if handle is not None:
                        handle.cancel()
                    handle = loop.call_later(
                        effective_cap, lambda: None if done.done() else done.set_result(False)
                    )
            capped = client.timeouts.capped(effective_cap)
            with on_attempt() if on_attempt is not None else contextlib.nullcontext():
                return await client.post(url, json=req.json, form=form, timeouts=capped)

        task = loop.create_task(_post())
        task.add_done_callback(lambda _t: None if done.done() else done.set_result(True))
        if handle is None and not task.done():
            handle = loop.call_later(cap_s, lambda: None if done.done() else done.set_result(False))
        cancel_sent = False

        async def _cancel_and_drain() -> asyncio.CancelledError | None:
            nonlocal cancel_sent
            if not task.done() and not cancel_sent:
                cancel_sent = True
                task.cancel()
            caller_cancel: asyncio.CancelledError | None = None
            while not task.done():
                try:
                    await asyncio.wait({task})
                except asyncio.CancelledError as e:
                    caller_cancel = caller_cancel or e
            return caller_cancel

        try:
            finished = await done
            if not finished:
                caller_cancel = await _cancel_and_drain()
                if caller_cancel is not None:
                    raise caller_cancel
                if not task.cancelled():
                    exc = task.exception()
                    if exc is None:
                        return task.result()
                    if isinstance(exc, (FatalTransportError, _BudgetExpired)):
                        raise exc
                raise TimeoutError(f"attempt timed out after {effective_cap:g}s")
            return task.result()
        finally:
            if handle is not None:
                handle.cancel()
            caller_cancel = await _cancel_and_drain() if not task.done() else None
            if task.done() and not task.cancelled():
                task.exception()  # mark retrieved on every exit (incl. simultaneous finish + outer cancel)
            if caller_cancel is not None:
                raise caller_cancel
    if before_send is not None:
        before_send()
    with on_attempt() if on_attempt is not None else contextlib.nullcontext():
        return await client.post(url, json=req.json, form=form)


def _header(headers: Mapping[str, str], name: str) -> str | None:
    """Case-insensitive header lookup, including on plain-dict test doubles."""
    if isinstance(headers, (CIMultiDict, CIMultiDictProxy)):
        return headers.get(name)
    val = headers.get(name)
    if val is not None:
        return val
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return None


def _content_type(headers: Mapping[str, str]) -> tuple[str, str | None, bool]:
    """Return `(lowercase maintype/subtype or '', declared charset or None, charset_malformed)`.

    Validates `maintype/subtype` strictly so malformed headers never fall back to `email`'s
    default `text/plain`, and contains malformed RFC 2231 parameter failures instead of raising."""
    raw = _header(headers, "content-type")
    if raw is None or not raw.strip():
        return "", None, False
    media = raw.split(";", 1)[0].strip().lower()
    if media.count("/") == 1:
        maintype, subtype = media.split("/", 1)
        ct = media if maintype.strip() and subtype.strip() else ""
    else:
        ct = ""
    if ";" not in raw:
        return ct, None, False
    try:
        msg = Message()
        msg["content-type"] = raw
        param = msg.get_param("charset")
    except Exception:
        return ct, None, True
    if isinstance(param, tuple):
        param = param[2]
    charset = param.strip() if isinstance(param, str) and param.strip() else None
    return ct, charset, False


def _is_json_ct(ct: str) -> bool:
    return ct == "application/json" or ct.endswith("+json")


def _is_html(ct: str, body: bytes) -> bool:
    if ct in _HTML_TYPES:
        return True
    head = body[:64].lstrip().lower()
    return head.startswith((b"<!doctype html", b"<html"))


def _decode_text(status: int, body: bytes, charset: str | None) -> str | Outcome:
    """Strictly decode `body` using `charset` (default UTF-8), rejecting transform/escape codecs."""
    enc = charset or "utf-8"
    kind = f"http {status} (not text)"
    try:
        info = codecs.lookup(enc)
    except (LookupError, ValueError):
        return Outcome(False, False, False, f"http {status}: unsupported text charset {enc!r}", kind=kind)
    if not getattr(info, "_is_text_encoding", True) or info.name in _NON_CHARSET_CODECS:
        return Outcome(False, False, False, f"http {status}: unsupported text charset {enc!r}", kind=kind)
    try:
        return body.decode(info.name, errors="strict")
    except UnicodeError as e:
        return Outcome(
            False,
            False,
            False,
            f"http {status}: response body is not valid {enc} text ({e}); "
            "pass Request(..., response='bytes')",
            kind=kind,
        )


def _read_json(r: Reply, ct: str, raw_body: bytes) -> Response | Outcome:
    if r.status_code == 204:
        return Response(None, r.headers, 204)
    if ct == "text/event-stream":
        return response_mode_mismatch(r.status_code, ct, "json")
    try:
        return Response(r.json(), r.headers, r.status_code)
    except ValueError:
        pass
    if not raw_body or _is_html(ct, raw_body) or ct == "" or _is_json_ct(ct):
        return unreadable_body(r.status_code, r.text, expected="json")
    return response_mode_mismatch(r.status_code, ct, "json")


def _read_text(
    r: Reply, ct: str, charset: str | None, charset_malformed: bool, raw_body: bytes
) -> Response | Outcome:
    if r.status_code == 204:
        return Response("", r.headers, 204)
    if ct == "text/event-stream":
        return response_mode_mismatch(r.status_code, ct, "text")
    if ct in _HTML_TYPES:
        return unreadable_body(r.status_code, r.text, expected="text")
    if charset_malformed:
        return Outcome(
            False,
            False,
            False,
            f"http {r.status_code}: malformed Content-Type charset parameter",
            kind=f"http {r.status_code} (not text)",
        )
    decoded = _decode_text(r.status_code, raw_body, charset)
    if isinstance(decoded, Outcome):
        return decoded
    return Response(decoded, r.headers, r.status_code)


def _read_bytes(r: Reply, ct: str, raw_body: bytes) -> Response | Outcome:
    if r.status_code == 204:
        return Response(b"", r.headers, 204)
    if ct == "text/event-stream":
        return response_mode_mismatch(r.status_code, ct, "bytes")
    if not raw_body or ct in _HTML_TYPES:
        return unreadable_body(r.status_code, r.text, expected="bytes")
    return Response(raw_body, r.headers, r.status_code)


def _read(r: Reply, response: ResponseMode = "json") -> Response | Outcome:
    """Decode a 2xx reply according to `response`, or classify a non-2xx failure."""
    if not 200 <= r.status_code < 300:
        return classify(r.status_code, _header(r.headers, "retry-after"), r.text)
    ct, charset, charset_malformed = _content_type(r.headers)
    raw_body = getattr(r, "body", b"")
    if response == "json":
        return _read_json(r, ct, raw_body)
    if response == "text":
        return _read_text(r, ct, charset, charset_malformed, raw_body)
    return _read_bytes(r, ct, raw_body)


def _row_error(errors: list[str]) -> str:
    """A failed row's error: the last attempt's, naming the first attempt's too when it differs
    (the first failure is often the root cause)."""
    if not errors:
        return "retry budget exhausted"
    first, last = errors[0], errors[-1]
    return last if first == last else f"{last} (first attempt: {first})"


def _opt_count(primary: Any, fallback: Any) -> int | None:
    """Non-negative bounded int from `primary` or `fallback`, or None if absent/malformed."""
    val = primary if primary is not None else fallback
    if isinstance(val, bool) or not isinstance(val, int | float):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    if val < 0 or val > _MAX_TOKEN_COUNT:
        return None
    return int(val)


def _header_token(value: str | None) -> int | None:
    if value is None:
        return None
    s = value.strip()
    if not s or len(s) > 16 or not _NON_NEG_INT.fullmatch(s):
        return None
    n = int(s)
    return n if n <= _MAX_TOKEN_COUNT else None


def usage_tokens(body: Any) -> tuple[int, int]:
    """(prompt, completion) tokens a JSON dict response reports. Reads
    `prompt_tokens`/`completion_tokens` (OpenAI chat/completions, embeddings) and falls back to
    `input_tokens`/`output_tokens` (OpenAI `/v1/responses`, Anthropic `/v1/messages`, Flide
    `/v1/systemone`). A count that is missing or not a finite non-negative number is 0."""
    if not isinstance(body, dict):
        return 0, 0
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return 0, 0
    return (
        _opt_count(usage.get("prompt_tokens"), usage.get("input_tokens")) or 0,
        _opt_count(usage.get("completion_tokens"), usage.get("output_tokens")) or 0,
    )


def response_usage(resp: Response) -> tuple[int, int, bool]:
    """Extract `(prompt_tokens, completion_tokens, reported)` from `resp`: body `usage` dict
    first, falling back to generic `x-prompt-tokens` / `x-completion-tokens` headers."""
    if isinstance(resp.body, dict):
        raw = resp.body.get("usage")
        if isinstance(raw, dict):
            p = _opt_count(raw.get("prompt_tokens"), raw.get("input_tokens"))
            c = _opt_count(raw.get("completion_tokens"), raw.get("output_tokens"))
            if p is not None or c is not None:
                return p or 0, c or 0, True
    hp = _header_token(_header(resp.headers, "x-prompt-tokens"))
    hc = _header_token(_header(resp.headers, "x-completion-tokens"))
    if hp is not None or hc is not None:
        return hp or 0, hc or 0, True
    return 0, 0, False


def finish_reasons(body: Any) -> tuple[str, ...]:
    """Non-empty `finish_reason` strings reported on `choices` (chat/completions routes)."""
    if not isinstance(body, dict):
        return ()
    choices = body.get("choices")
    if not isinstance(choices, list):
        return ()
    return tuple(
        reason
        for choice in choices
        if isinstance(choice, dict) and isinstance((reason := choice.get("finish_reason")), str) and reason
    )


def response_finish_reasons(resp: Response) -> tuple[str, ...]:
    """Finish reasons from `resp.body["choices"]`, falling back to `x-finish-reason` header."""
    reasons = finish_reasons(resp.body)
    if reasons:
        return reasons
    hdr = _header(resp.headers, "x-finish-reason")
    if isinstance(hdr, str) and (clean := hdr.strip()):
        return (clean,)
    return ()


_DELTA_SECONDS = re.compile(r"\d+(?:\.\d+)?", re.ASCII)


def _parse_retry_after(value: str | None) -> float | None:
    """Retry-After is either delta-seconds or an HTTP-date (RFC 9110)."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    if _DELTA_SECONDS.fullmatch(value):
        return float(value)
    try:
        from email.utils import parsedate_to_datetime

        dt = parsedate_to_datetime(value)
        if dt.tzinfo is None:  # RFC 9110 §5.6.7 obsolete asctime dates are always GMT/UTC
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError, OverflowError, OSError, IndexError):
        return None  # anything unparseable: fall back to jittered backoff, never crash the row
