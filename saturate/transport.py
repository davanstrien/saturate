"""HTTP transport: typed Request union, retry ladder, and half-open circuit breaker.

Retry discipline: explicit allowlist only, exponential backoff with full jitter, capped by
attempts and active row budget (`remaining_s`), with `Retry-After` honored on 429/408/5xx.
3xx, 4xx (except 408/429), and 501/505 are poison rows (never retried, never breaker failures).
429 with a positive `Retry-After` is treated as a paced quota (wait, no pressure); 429 without
a valid positive `Retry-After` (missing, 0, past date, or unparsable) triggers pressure and
jittered exponential backoff.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import dataclasses
import errno
import logging
import math
import random
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC
from email.message import Message
from typing import Any, Literal, Protocol

import anyio
from multidict import CIMultiDict, CIMultiDictProxy

from saturate.http import HttpClient, Reply, TransportError, open_multipart, resendable

log = logging.getLogger(__name__)

RETRY_ACTIVE = True  # kill-switch: flip off in tests for determinism
RETRY_BUDGET_S = 300.0  # floor of a row's active retry budget; AdaptiveClient scales with read_timeout
MAX_RETRY_WAIT_S = 86400.0  # Retry-After cap when budget_s is inf (24 h, before jitter)
BACKOFF_BASE_S = 1.0  # first jittered backoff ceiling; doubles per retry up to 60 s


ResponseMode = Literal["json", "text", "bytes"]
_RESPONSE_MODES: tuple[str, ...] = ("json", "text", "bytes")
_HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
# CPython codecs with _is_text_encoding=True that transform escapes/IDNA or have no real charset.
_NON_CHARSET_CODECS = frozenset(
    {"unicode-escape", "raw-unicode-escape", "idna", "punycode", "undefined", "charmap"}
)
_NON_NEG_INT = re.compile(r"\d+", re.ASCII)
_DELTA_SECONDS = re.compile(r"\d+(?:\.\d+)?", re.ASCII)
_MAX_TOKEN_COUNT = 10**15  # bounds per-response accounting against int-str limits and float overflow


class FatalTransportError(RuntimeError):
    """Run-level failure: aborts the run — never a durable row error. Raised when the circuit
    breaker gives up (the shared outage outlives `max_open_s`), when a breaker-failing half-open
    trial cannot resend a one-shot multipart request (its files are neither bytes in memory nor
    a local `Path`, e.g. an open file handle), when a controller tick loop dies, or by
    `drain()`/`pump()` when `fail_fast` trips."""


class _Reacquire(Exception):
    """Internal control signal: a closed lease went stale before POST; re-enter breaker.attempt()."""


class _BudgetExpired(Exception):
    """Internal control signal: finite active row budget elapsed before a resend dispatched."""


@dataclasses.dataclass(init=False)
class Request:
    """Typed request union: json XOR multipart, discriminated by `kind` (inferred from
    `json` vs `files` when omitted), with `response` selecting how a 2xx reply body is
    decoded (`"json"`, `"text"`, or `"bytes"`)."""

    kind: Literal["json", "multipart"]
    route: str
    json: dict[str, Any] | None = None
    data: dict[str, Any] | None = None
    files: dict[str, Any] | None = None
    response: ResponseMode = "json"

    def __init__(
        self,
        kind: Literal["json", "multipart"] | None = None,
        route: str = "/chat/completions",
        json: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        files: Mapping[str, Any] | None = None,
        response: ResponseMode = "json",
    ) -> None:
        if kind is None:
            if json is not None and (data is not None or files is not None):
                raise ValueError("Request cannot set both json and data/files")
            if json is not None:
                kind = "json"
            elif files is not None:
                kind = "multipart"
            else:
                raise ValueError("Request requires json or files (or an explicit kind)")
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
    return Request(kind="json", route=route, json=json, response=response)


def make_multipart_request(
    route: str,
    data: Mapping[str, Any] | None,
    files: Mapping[str, Any],
    *,
    response: ResponseMode = "json",
) -> Request:
    """Build a multipart POST request to `route`.

    Each entry in `files` is `(filename, content[, content_type])` or a bare `Path` / bytes /
    file object. `bytes`, `bytearray`, `BytesIO`, and local `Path` entries are replayable across
    retries and breaker recovery trials (a `Path` is opened and closed per attempt)."""
    if data is not None and not isinstance(data, Mapping):
        raise TypeError(
            f"make_multipart_request requires a mapping or None for data, got {type(data).__name__}"
        )
    if not isinstance(files, Mapping):
        raise TypeError(f"make_multipart_request requires a mapping for files, got {type(files).__name__}")
    return Request(kind="multipart", route=route, data=data, files=files, response=response)


def coerce_request(payload: Request | Mapping[str, Any], route: str) -> Request:
    """Accept a plain dict from to_request as a json request."""
    if isinstance(payload, Request):
        return payload
    return Request(kind="json", route=route, json=payload)


async def _wait_event(ev: asyncio.Event, wait_s: float) -> bool:
    """Wait until `ev` is set or `wait_s` elapses (True iff `ev` fired). Python >=3.11
    `asyncio.timeout` propagates simultaneous external cancellation cleanly."""
    if ev.is_set():
        return True
    if wait_s <= 0:
        return False
    try:
        async with asyncio.timeout(None if math.isinf(wait_s) else wait_s):
            await ev.wait()
        return True
    except TimeoutError:
        return ev.is_set()


async def _acquire_lock(lock: asyncio.Lock, wait_s: float) -> bool:
    """Acquire `lock` within `wait_s` seconds (True = acquired, False = timed out).

    Always wraps `lock.acquire()` in `asyncio.timeout`: after a release with queued FIFO
    waiters, `lock.locked()` is transiently False while the awakened head still has priority,
    so skipping the timeout on `not lock.locked()` could block past `wait_s`."""
    if wait_s <= 0:
        return False
    try:
        async with asyncio.timeout(None if math.isinf(wait_s) else wait_s):
            await lock.acquire()
        return True
    except TimeoutError:
        return False


class _BreakerAttempt:
    """Single-use scoped attempt lease returned by `Breaker.attempt()`.

    Closed pass: holds no lock, `is_trial=False`.
    Half-open probe: holds `Breaker._probe_lock` exclusively until settled (`succeeded()` /
    `failed()`) or `__aexit__` (FIFO, cancel-safe via stdlib `asyncio.Lock`). Exiting without
    settling releases the probe lock without resetting the shared outage deadline or `opens`."""

    __slots__ = (
        "_breaker",
        "epoch",
        "is_trial",
        "deadline",
        "_can_probe",
        "_entered",
        "_acquired",
        "_settled",
    )

    def __init__(self, breaker: Breaker, *, can_probe: bool = True) -> None:
        self._breaker = breaker
        self._can_probe = can_probe
        self.epoch = 0
        self.is_trial = False
        self.deadline: float | None = None
        self._entered = False
        self._acquired = False
        self._settled = False

    async def __aenter__(self) -> _BreakerAttempt:
        if self._entered:
            raise RuntimeError("a breaker attempt lease is single-use; call breaker.attempt() again")
        self._entered = True
        try:
            if self._can_probe:
                self.epoch, self.is_trial, self.deadline = await self._breaker._acquire()
            else:
                self.epoch, self.is_trial, self.deadline = await self._breaker._acquire_passive()
        except BaseException:
            self._entered = False
            raise
        self._acquired = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        if not self._acquired or self._settled:
            return
        self._settled = True
        if self.is_trial:
            self._breaker._release_trial()

    def trial_timeout_s(self) -> float | None:
        """Remaining seconds before the shared outage deadline, or None if not an active trial.
        Marks the breaker dead and raises FatalTransportError if already expired."""
        if not self._acquired or not self.is_trial or self._settled or self.deadline is None:
            return None
        left = self.deadline - time.monotonic()
        if left <= 0:
            self._breaker._die()
            self._breaker.check_alive()
        return left

    def succeeded(self) -> None:
        """Settle a successful/recovering attempt. Raises FatalTransportError if dead/expired."""
        if not self._acquired or self._settled:
            return
        self._settled = True
        if self.is_trial:
            try:
                self._breaker._record_success(self.epoch, True)
            finally:
                self._breaker._release_trial()
        else:
            self._breaker._record_success(self.epoch, False)

    def failed(self, retry_after: float | None = None) -> None:
        """Settle a breaker-failing attempt. Raises FatalTransportError if a trial expires/dies."""
        if not self._acquired or self._settled:
            return
        self._settled = True
        if self.is_trial:
            try:
                self._breaker._record_failure(self.epoch, True, retry_after=retry_after)
            finally:
                self._breaker._release_trial()
        else:
            self._breaker._record_failure(self.epoch, False, retry_after=retry_after)


class Breaker:
    """Sustained all-failure means the server is down, not busy — pause admission and
    recover via route-agnostic half-open single-probe gating using real caller requests.

    Uses stdlib `asyncio.Lock` for strict FIFO single-probe exclusion and Python >=3.11
    `asyncio.timeout` for cancel-safe deadline bounds. Counts consecutive breaker-failing
    attempts (5xx except 501/505, 408, transport errors, unreadable 2xx); poison 3xx/4xx/501/505
    never count. Bounded by one shared `max_open_s` deadline per outage."""

    def __init__(self, threshold: int = 8, probe_interval: float = 1.0, max_open_s: float = 600.0):
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
            raise ValueError(f"Breaker.threshold must be an int >= 1, got {threshold!r}")
        if isinstance(probe_interval, bool) or not math.isfinite(probe_interval) or probe_interval < 0:
            raise ValueError(f"Breaker.probe_interval must be finite and >= 0, got {probe_interval!r}")
        if isinstance(max_open_s, bool) or math.isnan(max_open_s) or max_open_s < 0:
            raise ValueError(f"Breaker.max_open_s must be >= 0, got {max_open_s!r}")
        self.threshold, self.probe_interval, self.max_open_s = threshold, probe_interval, max_open_s
        self.consecutive = 0
        self.opens = 0  # epoch: increments by 1 solely on closed -> open
        self.dead = False  # sticky once max_open_s elapses
        self._deadline: float | None = None  # None = closed; float = open until deadline
        self._next_probe_at = 0.0
        self._probe_lock = asyncio.Lock()
        self._probe_waiters = 0  # resendable tasks currently queued on _probe_lock
        self._state_ev = asyncio.Event()  # replaced & set on trip / close / die / trial release
        self._state_listeners: list[Callable[[], None]] = []

    @property
    def is_open(self) -> bool:
        return self._deadline is not None

    def _notify_state(self) -> None:
        old = self._state_ev
        self._state_ev = asyncio.Event()
        old.set()
        for cb in self._state_listeners:
            cb()

    def _die(self) -> None:
        if self.dead:
            return
        self.dead = True
        self._deadline = None
        self._notify_state()

    def _expire_if_due(self, now: float) -> None:
        if self._deadline is not None and now >= self._deadline:
            self._die()

    def check_alive(self) -> None:
        if self._deadline is not None:
            self._expire_if_due(time.monotonic())
        if self.dead:
            raise FatalTransportError(
                f"circuit breaker gave up after {self.max_open_s}s — server is not coming back"
            )

    def _bounded_delay(self, base: float, retry_after: float | None) -> float:
        if retry_after is None or not math.isfinite(retry_after) or retry_after <= 0:
            return base
        # A single header must not schedule the first recovery opportunity at or past death.
        if math.isfinite(self.max_open_s) and retry_after >= self.max_open_s:
            return max(base, self.probe_interval) if self.probe_interval < self.max_open_s else base
        capped_ra = min(retry_after, MAX_RETRY_WAIT_S) if not math.isfinite(self.max_open_s) else retry_after
        return max(base, capped_ra)

    def _trip(self, now: float, retry_after: float | None = None) -> None:
        self.opens += 1
        self._deadline = now + self.max_open_s
        self._next_probe_at = now + self._bounded_delay(0.0, retry_after)
        self._expire_if_due(now)  # max_open_s == 0 transitions immediately to dead
        if self._deadline is not None:
            self._notify_state()
            log.warning(
                f"circuit OPEN after {self.consecutive} consecutive 5xx/transport "
                "failures — pausing admission, trialing recovery"
            )

    def _record_failure(self, epoch: int, is_trial: bool, *, retry_after: float | None = None) -> None:
        now = time.monotonic()
        self._expire_if_due(now)
        if is_trial:
            self.check_alive()
        if self.dead or epoch != self.opens:
            return  # stale pre-outage completion is inert
        if self._deadline is not None:
            if is_trial:
                self._next_probe_at = now + self._bounded_delay(self.probe_interval, retry_after)
            return
        self.consecutive += 1
        if self.consecutive >= self.threshold:
            self._trip(now, retry_after=retry_after)

    def _record_success(self, epoch: int, is_trial: bool) -> None:
        now = time.monotonic()
        self._expire_if_due(now)
        self.check_alive()  # sticky death dominates all returns
        if epoch != self.opens:
            return  # stale pre-outage completion never mutates newer epoch state
        if self._deadline is not None:
            if is_trial:
                self._deadline = None
                self.consecutive = 0
                self._notify_state()
                log.info("circuit CLOSED — server responding again, resuming admission")
            return
        self.consecutive = 0

    def _release_trial(self) -> None:
        self._expire_if_due(time.monotonic())
        if self._probe_lock.locked():
            self._probe_lock.release()
        # Wake passive non-resendable waiters so they re-check whether a resendable probe remains.
        self._notify_state()

    def fail(self, retry_after: float | None = None) -> None:
        """Record a closed-circuit failure (convenience helper for direct callers and tests)."""
        self._record_failure(self.opens, False, retry_after=retry_after)

    def ok(self) -> None:
        """Reset consecutive closed-circuit failures (convenience helper for direct callers/tests)."""
        if self._deadline is not None:
            self._expire_if_due(time.monotonic())
        if not self.dead and self._deadline is None:
            self.consecutive = 0

    def attempt(self, *, can_probe: bool = True) -> _BreakerAttempt:
        """Scoped attempt lease: `async with breaker.attempt() as slot:`."""
        return _BreakerAttempt(self, can_probe=can_probe)

    async def _acquire_passive(self) -> tuple[int, bool, float | None]:
        """Acquire for a non-resendable row: wait while any resendable row holds or is queued
        for the probe lock, waking on close, death, or probe relinquishment; fall back to
        `_acquire()` only when no resendable row is available to probe."""
        while True:
            self.check_alive()
            deadline = self._deadline
            if deadline is None:
                return self.opens, False, None
            if not self._probe_lock.locked() and self._probe_waiters == 0:
                return await self._acquire()
            rem = deadline - time.monotonic()
            if rem <= 0:
                self._die()
                self.check_alive()
            ev = self._state_ev
            if not await _wait_event(ev, rem):
                self._expire_if_due(time.monotonic())

    async def _acquire(self) -> tuple[int, bool, float | None]:
        """Acquire `(epoch, is_trial, deadline)` for one attempt.

        Closed: `(opens, False, None)` immediately without awaiting.
        Dead: raises `FatalTransportError`.
        Open: queue FIFO on `_probe_lock` and run one probe per `probe_interval`."""
        while True:
            self.check_alive()
            deadline = self._deadline
            if deadline is None:
                return self.opens, False, None
            rem = deadline - time.monotonic()
            if rem <= 0:
                self._die()
                self.check_alive()
            self._probe_waiters += 1
            try:
                got = await _acquire_lock(self._probe_lock, rem)
            finally:
                self._probe_waiters -= 1
                if self._probe_waiters == 0 and not self._probe_lock.locked():
                    self._notify_state()
            if not got:
                self._expire_if_due(time.monotonic())
                continue
            try:
                self.check_alive()
                if self._deadline is None:
                    self._probe_lock.release()
                    return self.opens, False, None
                while True:
                    now = time.monotonic()
                    left = self._deadline - now
                    if left <= 0:
                        self._die()
                        self.check_alive()
                    wait_s = self._next_probe_at - now
                    if wait_s <= 0:
                        return self.opens, True, self._deadline
                    ev = self._state_ev
                    await _wait_event(ev, min(wait_s, left))
                    self.check_alive()
                    if self._deadline is None:
                        self._probe_lock.release()
                        return self.opens, False, None
            except BaseException:
                self._release_trial()
                raise

    async def sleep(self, seconds: float) -> None:
        """Interruptible retry backoff: wakes immediately when the breaker trips, closes, or
        dies, and never outlives an active outage deadline."""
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
            dl = self._deadline
            wait_s = rem if dl is None else min(rem, max(0.0, dl - now))
            if wait_s <= 0:
                self._expire_if_due(now)
                self.check_alive()
                return
            await _wait_event(self._state_ev, wait_s)


@dataclasses.dataclass(frozen=True, slots=True)
class Attempt:
    """What one HTTP attempt tells the controller, reported as soon as the attempt ends.

    When `tokens_reported` is `None` (default), `tokens > 0` marks a token-reporting completion;
    pass `tokens_reported=True` for an explicit 0-token completion or `False` for a tokenless one."""

    ok: bool = False
    retry: bool = False
    pressure: bool = False  # row's first saturation-shaped failure (reported once per row)
    latency_s: float | None = None  # successful attempt duration alone (no backoff/breaker wait)
    tokens: int = 0  # prompt + completion tokens (compat)
    tokens_reported: bool | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retried: bool = False  # True when this completion followed at least one retry/probe attempt
    outcome: Literal["success", "rate_limited", "server_error", "client_error"] | None = None
    retry_after_s: float | None = None
    error_kind: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class Outcome:
    """What one failed attempt means for its row. Pure data: `classify` decides it,
    `call_endpoint` acts on it."""

    retry: bool
    pressure: bool
    breaker_fail: bool
    error: str
    retry_after: float | None = None
    kind: str = "other"


def classify(status: int, retry_after: str | None = None, text: str = "") -> Outcome:
    """Classify a non-2xx response per RFC 9110. 3xx, 4xx (except 408/429), and 501/505 are
    poison: no retry, no breaker event. 408 is a transient request timeout (retry + pressure +
    breaker fail). 429 with a positive Retry-After is a paced quota (wait, no pressure);
    429 without one (missing, 0, past date, or unparsable) is saturation pressure + backoff.
    Other 5xx are intermittent server pressure (retry + pressure + breaker fail), honoring a
    positive `Retry-After` when provided (missing, 0, past date, or unparsable falls back to
    exponential backoff)."""
    kind = f"http {status}"
    if 300 <= status < 400:
        return Outcome(
            False, False, False, f"http {status}: endpoint redirects — use the final URL", kind=kind
        )
    if status == 408:
        ra = _parse_retry_after(retry_after)
        return Outcome(
            True,
            True,
            True,
            f"http 408 after retries: {text[:300]}",
            ra if (ra is not None and ra > 0) else None,
            kind=kind,
        )
    if status == 429:
        ra = _parse_retry_after(retry_after)
        paced = ra is not None and ra > 0  # positive Retry-After (incl. overflow caught later) = quota
        return Outcome(
            True,
            not paced,
            False,
            f"http 429 after retries: {text[:300]}",
            ra if paced else None,
            kind=kind,
        )
    if (400 <= status < 500) or status in (501, 505):
        return Outcome(False, False, False, f"http {status}: {text[:300]}", kind=kind)
    ra = _parse_retry_after(retry_after)
    return Outcome(
        True,
        True,
        True,
        f"http {status} after retries: {text[:300]}",
        ra if (ra is not None and ra > 0) else None,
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
    doubles per retry up to 60 s. A positive server Retry-After is jittered upwards 1.0–1.2x."""
    wait = retry_after * uniform(1.0, 1.2) if retry_after is not None else uniform(0, delay)
    return wait, min(delay * 2, 60.0)


class _WireEvents(Protocol):
    """Internal per-wire-attempt bridge between `call_endpoint()` and an `EventController`."""

    async def acquire_wire(
        self,
        *,
        is_retry: bool,
        remaining: float,
        breaker: Breaker,
        is_trial: bool,
        slot_epoch: int,
    ) -> tuple[object, float]: ...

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
    ) -> None: ...

    def cancel(self, epoch: object) -> None: ...

    def on_breaker_open(self, opens_epoch: int) -> None: ...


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
    wire_events: _WireEvents | None = None,
) -> tuple[Response | None, Failure | None]:
    """Send `req` with retries and circuit-breaker coordination; returns `(Response, None)` on
    2xx or `(None, Failure)` on terminal row failure.

    Active row budget (`remaining`): starts at `budget_s` (`RETRY_BUDGET_S` when None; `0` means
    first wire send only). Closed first attempts get the client's full timeouts; retries cap to
    `remaining`; half-open probes cap to `min(remaining, outage_left)` on retries without blaming
    the server if the shorter local row budget expires first. Breaker waits and failed half-open
    probes never consume `remaining`."""
    url = f"{base.rstrip('/')}{req.route}"
    budget = RETRY_BUDGET_S if budget_s is None else budget_s
    remaining = budget
    delay = BACKOFF_BASE_S
    pressured = False
    sent_once = False
    first_error: str | None = None
    last_trial_error: str | None = None
    errors: list[str] = []
    last_kind = "retry budget exhausted"
    can_retry_req = _resendable(req)

    def fail_out() -> tuple[None, Failure]:
        breaker.check_alive()  # sticky breaker death dominates every row-failure exit
        chain = list(errors)
        if first_error is not None and (not chain or chain[0] != first_error):
            chain.insert(0, first_error)
        if last_trial_error is not None and (not chain or chain[-1] != last_trial_error):
            chain.append(last_trial_error)
        return None, Failure(last_kind if chain else "retry budget exhausted", _row_error(chain))

    def excessive_retry_after(result: Outcome) -> str | None:
        ra = result.retry_after
        if ra is None:
            return None
        if not math.isfinite(budget) and ra > MAX_RETRY_WAIT_S:
            wait_str = f"{ra:g}s" if math.isfinite(ra) else str(ra)
            reason = f"Retry-After {wait_str} exceeds {MAX_RETRY_WAIT_S:g}s limit"
            return result.error.replace(" after retries:", f" ({reason}):", 1)
        if ra > MAX_RETRY_WAIT_S and ra >= remaining:
            wait_str = f"{ra:g}s" if math.isfinite(ra) else str(ra)
            reason = f"Retry-After {wait_str} exceeds remaining budget"
            return result.error.replace(" after retries:", f" ({reason}):", 1)
        return None

    attempt = 0
    while attempt < 5:
        if sent_once and (not RETRY_ACTIVE or remaining <= 0):
            return fail_out()
        async with breaker.attempt(can_probe=can_retry_req) as slot:
            if not slot.is_trial:
                breaker.check_alive()
                if breaker.is_open or slot.epoch != breaker.opens:
                    continue  # closed lease went stale before admission: reacquire cleanly
            else:
                slot.trial_timeout_s()

            attempt_is_retry = sent_once
            wire_epoch: object = None
            has_wire_epoch = False
            if wire_events is not None:
                w_t0 = time.monotonic()
                try:
                    wire_epoch, waited_s = await wire_events.acquire_wire(
                        is_retry=attempt_is_retry,
                        remaining=remaining,
                        breaker=breaker,
                        is_trial=slot.is_trial,
                        slot_epoch=slot.epoch,
                    )
                    has_wire_epoch = True
                except _Reacquire:
                    # Charge elapsed closed-circuit wait before outage interrupted acquisition.
                    if attempt_is_retry and math.isfinite(remaining):
                        remaining -= max(0.0, time.monotonic() - w_t0)
                    continue
                except _BudgetExpired:
                    return fail_out()
                if attempt_is_retry and math.isfinite(remaining) and waited_s > 0.0:
                    remaining -= waited_s
                if not slot.is_trial:
                    try:
                        breaker.check_alive()
                    except BaseException:
                        has_wire_epoch = False
                        wire_events.cancel(wire_epoch)
                        raise
                    if breaker.is_open or slot.epoch != breaker.opens:
                        has_wire_epoch = False
                        wire_events.cancel(wire_epoch)
                        continue

            local_trial_cap = False
            local_timeout = False
            try:
                if not sent_once and on_admit is not None:
                    on_admit()  # caller errors propagate directly outside transport try/except
                    on_admit = None

                a0 = time.monotonic()

                def _before_post() -> float | None:
                    nonlocal sent_once, a0, local_trial_cap, remaining
                    prep_elapsed = time.monotonic() - a0
                    trial_left: float | None = None
                    if slot.is_trial:
                        trial_left = slot.trial_timeout_s()
                        assert trial_left is not None
                    else:
                        breaker.check_alive()
                        if breaker.is_open or slot.epoch != breaker.opens:
                            raise _Reacquire
                    if (sent_once or not slot.is_trial) and math.isfinite(remaining) and prep_elapsed > 0:
                        remaining -= prep_elapsed  # account for multipart prep / scheduling gap
                    if sent_once:
                        if not RETRY_ACTIVE or remaining <= 0:
                            raise _BudgetExpired
                        observe(Attempt(retry=True))  # CONTRACT §6: emitted only once dispatch starts
                        a0 = time.monotonic()
                        if trial_left is not None:
                            if not math.isinf(remaining) and remaining < trial_left:
                                local_trial_cap = True
                                return remaining
                            return trial_left
                        return remaining if not math.isinf(remaining) else None
                    sent_once = True
                    a0 = time.monotonic()
                    return trial_left

                attempt_cm = (
                    (lambda _r=attempt_is_retry, _fn=on_attempt: _fn(_r)) if on_attempt is not None else None
                )
                try:
                    reply = await _send(
                        client,
                        url,
                        req,
                        before_send=_before_post,
                        on_attempt=attempt_cm,
                    )
                    result = _read(reply, req.response)
                except _Reacquire:
                    continue
                except _BudgetExpired:
                    return fail_out()
                except TimeoutError as e:
                    result = transport_failure(e)
                    local_timeout = local_trial_cap
                except TransportError as e:
                    result = transport_failure(e)
                elapsed = time.monotonic() - a0

                if isinstance(result, Response):
                    slot.succeeded()
                    prompt_tok, comp_tok, reported = response_usage(result)
                    observe(
                        Attempt(
                            ok=True,
                            latency_s=elapsed,
                            tokens=prompt_tok + comp_tok,
                            tokens_reported=reported,
                            prompt_tokens=prompt_tok,
                            completion_tokens=comp_tok,
                            retried=attempt_is_retry,
                            outcome="success",
                        )
                    )
                    stale = (not slot.is_trial) and (slot.epoch != breaker.opens)
                    if wire_events is not None and has_wire_epoch and not stale:
                        has_wire_epoch = False
                        wire_events.complete(
                            wire_epoch,
                            elapsed,
                            "success",
                            prompt_tokens=prompt_tok if reported else None,
                            completion_tokens=comp_tok if reported else None,
                            is_retry=attempt_is_retry,
                        )
                    return result, None

                # A retrying row whose own shorter `remaining` budget timed out during a half-open
                # probe must NOT blame the server (or push back next_probe_at): fail the row cleanly
                # and release the probe lock so a fresh row can test recovery immediately.
                if local_timeout:
                    observe(Attempt(pressure=False, outcome="server_error", error_kind=result.kind))
                    errors.append(result.error)
                    last_trial_error = None
                    last_kind = result.kind
                    return fail_out()

                if result.kind == "http 429":
                    fail_outcome: Literal["rate_limited", "server_error", "client_error"] = "rate_limited"
                elif result.breaker_fail and result.pressure:
                    fail_outcome = "server_error"
                else:
                    fail_outcome = "client_error"

                observe(
                    Attempt(
                        pressure=result.pressure and not pressured,
                        outcome=fail_outcome,
                        error_kind=result.kind,
                        retry_after_s=result.retry_after,
                    )
                )
                pressured = pressured or result.pressure

                bad_ra_trial = excessive_retry_after(result)
                rogue_ra = result.retry_after is not None and (
                    not math.isfinite(result.retry_after) or result.retry_after > MAX_RETRY_WAIT_S
                )
                breaker_tripped = False
                if result.breaker_fail:
                    opens_before = breaker.opens
                    trial_ra = None if bad_ra_trial is not None else result.retry_after
                    slot.failed(retry_after=trial_ra)
                    breaker_tripped = breaker.opens > opens_before
                elif slot.is_trial:
                    slot.succeeded()  # non-breaker 3xx/4xx/501/505 proves server alive -> close circuit

                if wire_events is not None and has_wire_epoch:
                    stale = (not slot.is_trial) and (slot.epoch != breaker.opens)
                    failed_trial = slot.is_trial and result.breaker_fail
                    if breaker_tripped:
                        has_wire_epoch = False
                        wire_events.cancel(wire_epoch)
                        wire_events.on_breaker_open(breaker.opens)
                    elif not stale and not failed_trial and not rogue_ra:
                        has_wire_epoch = False
                        wire_events.complete(
                            wire_epoch,
                            elapsed,
                            fail_outcome,
                            retry_after_s=result.retry_after,
                            is_retry=attempt_is_retry,
                        )
            finally:
                if wire_events is not None and has_wire_epoch:
                    has_wire_epoch = False
                    wire_events.cancel(wire_epoch)

            if result.breaker_fail and slot.is_trial:
                if not can_retry_req:
                    raise FatalTransportError(
                        "circuit breaker is open and one-shot multipart request cannot be retried "
                        "— pass bytes for retryable uploads"
                    )
                if bad_ra_trial is not None:
                    errors.append(bad_ra_trial)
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
                    await asyncio.sleep(0)
                continue

            # Normal (non-failed-trial) attempt consumes the row's active budget.
            if math.isfinite(remaining):
                remaining -= elapsed

        errors.append(result.error)
        last_trial_error = None
        last_kind = result.kind
        attempt += 1
        if not result.retry or attempt == 5 or not can_retry_req or not RETRY_ACTIVE:
            return fail_out()
        bad_ra = excessive_retry_after(result)
        if bad_ra is not None:
            errors[-1] = bad_ra
            return fail_out()
        ra = result.retry_after
        wait, delay = next_wait(delay, ra)
        if wait >= remaining:
            if ra is not None and wait > 0:
                wait_str = f"{ra:g}s" if math.isfinite(ra) else str(ra)
                reason = f"Retry-After {wait_str} exceeds remaining budget"
                errors[-1] = result.error.replace(" after retries:", f" ({reason}):", 1)
            return fail_out()
        s0 = time.monotonic()
        await breaker.sleep(wait)
        if math.isfinite(remaining):
            remaining -= time.monotonic() - s0
    return fail_out()


def _resendable(req: Request) -> bool:
    """Whether the request can be sent again after a failed attempt."""
    return req.kind != "multipart" or resendable(req.files or {})


async def _send(
    client: HttpClient,
    url: str,
    req: Request,
    cap_s: float | None = None,
    before_send: Callable[[], float | None] | None = None,
    on_attempt: Callable[[], contextlib.AbstractContextManager[None]] | None = None,
) -> Reply:
    """One attempt on the wire. Reconstructs multipart bodies (opening any local `Path` files
    fresh for this attempt and closing them on exit), then inside an isolated child task
    revalidates `before_send` right before dispatch (so breaker/deadline/budget changes during
    multipart prep or task scheduling are caught before posting) and arms `asyncio.timeout` via
    `reschedule()`. Async cleanup is drained under a single cancel even on repeated cancellation."""
    with contextlib.ExitStack() as stack:
        if req.kind == "multipart":
            try:
                form = stack.enter_context(open_multipart(req.data, req.files or {}))
            except OSError as e:
                if e.errno in (errno.EMFILE, errno.ENFILE):
                    raise FatalTransportError(f"out of file descriptors opening multipart upload: {e}") from e
                raise
        else:
            form = None
        loop = asyncio.get_running_loop()
        eff_cap: float | None = cap_s
        cm = asyncio.timeout(None)

        async def _run_post() -> Reply:
            nonlocal eff_cap
            if before_send is not None:
                live_cap = before_send()
                if live_cap is not None and math.isfinite(live_cap):
                    eff_cap = live_cap if eff_cap is None else min(eff_cap, live_cap)
            finite = eff_cap is not None and math.isfinite(eff_cap)
            if finite:
                assert eff_cap is not None
                cm.reschedule(loop.time() + max(0.0, eff_cap))
            timeouts = client.timeouts.capped(eff_cap) if finite else None
            with on_attempt() if on_attempt is not None else contextlib.nullcontext():
                if finite:
                    return await client.post(url, json=req.json, form=form, timeouts=timeouts)
                return await client.post(url, json=req.json, form=form)

        task: asyncio.Task[Reply] | None = None
        cancel_sent = False

        async def _drain() -> asyncio.CancelledError | None:
            nonlocal cancel_sent
            if task is None:
                return None
            if not task.done() and not cancel_sent:
                cancel_sent = True
                task.cancel()  # single cancel only: never interrupt async finally cleanup!
            caller_cancel: asyncio.CancelledError | None = None
            with anyio.CancelScope(shield=True):
                while not task.done():
                    try:
                        await asyncio.wait({task})
                    except asyncio.CancelledError as e:
                        caller_cancel = caller_cancel or e
            return caller_cancel

        try:
            try:
                async with cm:
                    task = asyncio.create_task(_run_post())
                    return await asyncio.shield(task)
            except TimeoutError:
                if not cm.expired():
                    raise
                caller_cancel = await _drain()
                if caller_cancel is not None:
                    raise caller_cancel from None
                assert task is not None
                if not task.cancelled():
                    exc = task.exception()
                    if exc is None:
                        return task.result()
                    if isinstance(exc, (FatalTransportError, _BudgetExpired, _Reacquire)):
                        raise exc from None
                assert eff_cap is not None
                raise TimeoutError(f"attempt timed out after {eff_cap:g}s") from None
        finally:
            caller_cancel = await _drain() if task is not None and not task.done() else None
            if task is not None and task.done() and not task.cancelled():
                task.exception()  # mark retrieved on every exit (incl. simultaneous finish + cancel)
            if caller_cancel is not None:
                raise caller_cancel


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
    """Return `(lowercase maintype/subtype or '', declared charset or None, charset_malformed)`."""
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
    """A failed row's error: the last attempt's, naming the first attempt's too when it differs."""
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


def _body_usage(body: Any) -> tuple[int, int, bool]:
    if not isinstance(body, dict):
        return 0, 0, False
    raw = body.get("usage")
    if not isinstance(raw, dict):
        return 0, 0, False
    p = _opt_count(raw.get("prompt_tokens"), raw.get("input_tokens"))
    c = _opt_count(raw.get("completion_tokens"), raw.get("output_tokens"))
    if p is not None or c is not None:
        return p or 0, c or 0, True
    return 0, 0, False


def usage_tokens(body: Any) -> tuple[int, int]:
    """(prompt, completion) tokens a JSON dict response reports."""
    p, c, _ = _body_usage(body)
    return p, c


def response_usage(resp: Response) -> tuple[int, int, bool]:
    """Extract `(prompt_tokens, completion_tokens, reported)` from `resp`: body `usage` dict
    first, falling back to generic `x-prompt-tokens` / `x-completion-tokens` headers."""
    p, c, reported = _body_usage(resp.body)
    if reported:
        return p, c, True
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
            dt = dt.replace(tzinfo=UTC)
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError, OverflowError, OSError, IndexError):
        return None
