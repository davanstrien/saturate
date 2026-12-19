"""Transport: typed Request union, retry ladder, circuit breaker.

Transport is a protocol seam (decision 15): this module is the HTTP
implementation; an in-process engine transport (vLLM AsyncLLM, sgl.Engine)
slots in post-v1 behind the same call shape.

Retry discipline (patterns per hynek/stamina; implementation ours because
429/timeout events must feed the controller live): explicit allowlist only,
exponential backoff with full jitter, capped by attempts AND total time,
Retry-After honored. 3xx/4xx = poison row, never retried, never a breaker event.
429 with Retry-After = a paced quota, not saturation: wait, don't cut.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import random
import re
import time
from collections.abc import Callable, Mapping
from typing import Any, Literal

from saturate.http import HttpClient, Reply, TransportError, multipart, resendable

log = logging.getLogger(__name__)

RETRY_ACTIVE = True  # kill-switch: flip off in tests for determinism
RETRY_BUDGET_S = 300.0  # the floor of a row's retry wall-clock; AdaptiveClient scales it with read_timeout
MAX_RETRY_WAIT_S = 86400.0  # 429 Retry-After header limit when budget_s is inf (24 h, before jitter)
BACKOFF_BASE_S = 1.0  # first jittered backoff ceiling; doubles per retry up to 60 s
PROBE_HEADERS = {"x-saturate-probe": "breaker"}  # lets a server (or a stub) tell probes from rows
PROBE_TIMEOUT_S = 30.0


def probe_body(model: str | None) -> dict:
    """A tiny request for any OpenAI-style route: a chat server answers it in milliseconds,
    an embeddings or other route rejects the extra fields with a 4xx — alive either way under
    the 2xx–4xx rule. It carries the caller's model so a multi-model server resolves the same
    backend. Never a caller's own body: a long generation cannot answer inside the probe
    timeout, and a poison body would hold the circuit open on a healthy server."""
    return {
        "model": model or "readiness-probe",
        "messages": [{"role": "user", "content": "hi"}],
        "input": "hi",
        "max_tokens": 1,
    }


class FatalTransportError(RuntimeError):
    """Run-level failure (breaker gave up): aborts the run — never a durable row error."""


@dataclasses.dataclass
class Request:
    """Typed request union: json XOR multipart, discriminated by `kind`."""

    kind: Literal["json", "multipart"]
    route: str
    json: dict[str, Any] | None = None
    data: dict[str, Any] | None = None
    files: dict[str, Any] | None = None


def make_json_request(route: str, json: Mapping[str, Any]) -> Request:
    """Build a JSON POST request to `route`."""
    body = dict(json) if isinstance(json, Mapping) and not isinstance(json, dict) else json
    return Request(kind="json", route=route, json=body)


def make_multipart_request(route: str, data: dict[str, Any], files: dict[str, Any]) -> Request:
    """Build a multipart POST request to `route`."""
    return Request(kind="multipart", route=route, data=data, files=files)


def coerce_request(payload: Request | Mapping[str, Any], route: str) -> Request:
    """Accept a plain dict from to_request (POC recipes) as a json request."""
    if isinstance(payload, Request):
        return payload
    body = dict(payload) if isinstance(payload, Mapping) and not isinstance(payload, dict) else payload
    return Request(kind="json", route=route, json=body)


class Breaker:
    """Sustained all-failure means the server is down, not busy — stop feeding
    rows into the dead zone. Counts consecutive 5xx/transport *attempts*
    (poison 4xx never count); opens at `threshold`, probes until any
    server-generated 2xx–4xx response, and gives up after `max_open_s` so a
    dead server exits instead of burning Job money forever."""

    def __init__(self, threshold: int = 8, probe_interval: float = 1.0, max_open_s: float = 600.0):
        self.threshold, self.probe_interval, self.max_open_s = threshold, probe_interval, max_open_s
        self.consecutive = 0
        self.opens = 0
        self.dead = False  # set when max_open_s expires: every gate raises, run ends
        self._open = False
        self._closed = asyncio.Event()
        self._closed.set()

    def fail(self) -> None:
        self.consecutive += 1

    def ok(self) -> None:
        self.consecutive = 0

    async def gate(self, client: HttpClient, probe_url: str, model: str | None = None) -> None:
        """Called at admission AND before every retry attempt — an open breaker
        pauses the whole pump, not just new rows. One caller probes; the rest
        wait on the close event (no double-counted opens). The probe is
        `probe_body(model)` posted to the caller's own route: any 2xx–4xx
        response, a 4xx included, proves the server is up — except a 2xx that is
        not a JSON object, which is something answering in the server's place."""
        while True:
            if self.dead:
                raise FatalTransportError(
                    f"circuit breaker gave up after {self.max_open_s}s — server is not coming back"
                )
            if self._open:
                await self._closed.wait()
                continue  # re-check: the breaker may have re-opened (or died)
            if self.consecutive < self.threshold:
                return
            break  # we are the opener (no await between check and set: atomic)
        self._open = True
        self._closed.clear()
        self.opens += 1
        log.warning(
            f"circuit OPEN after {self.consecutive} consecutive 5xx/transport "
            "failures — pausing admission, probing"
        )
        deadline = time.monotonic() + self.max_open_s  # probes and sleeps never run past it
        try:
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    self.dead = True  # waiters released below; they raise on re-check
                    raise FatalTransportError(
                        f"circuit breaker open for {self.max_open_s}s — server is not coming back"
                    )
                if await self._probe(client, probe_url, model, min(PROBE_TIMEOUT_S, left)):
                    break
                await asyncio.sleep(min(self.probe_interval, max(0.0, deadline - time.monotonic())))
            self.consecutive = 0
        finally:
            self._open = False
            self._closed.set()  # NEVER strand waiters — even when the opener raises
        log.info("circuit CLOSED — server responding again, resuming admission")

    @staticmethod
    async def _probe(client: HttpClient, url: str, model: str | None, limit: float) -> bool:
        """Whether the inference server answered a probe within `limit` seconds. The capped phase
        timeouts keep each phase short; wait_for bounds their sum, which could reach 3x `limit`."""
        try:
            r = await asyncio.wait_for(
                client.post(
                    url, json=probe_body(model), timeouts=client.timeouts.capped(limit), headers=PROBE_HEADERS
                ),
                limit,
            )
        except (TransportError, asyncio.TimeoutError):
            return False
        return _server_answered(r)


@dataclasses.dataclass(frozen=True, slots=True)
class Attempt:
    """What one HTTP attempt tells the controller, reported as soon as the attempt ends, not when
    its row is done: a row backing off for minutes must not hide an overload meanwhile."""

    ok: bool = False
    retry: bool = False  # a retry is starting: reported before it is sent, so one cancelled
    # mid-flight still counts, in the tick it started; its outcome is a separate report
    pressure: bool = False  # the row's first saturation-shaped failure (reported once per row)
    latency_s: float | None = None  # a success: the attempt alone, no backoff or breaker wait
    tokens: int = 0  # a success: prompt + completion tokens from the response's usage


@dataclasses.dataclass(frozen=True, slots=True)
class Outcome:
    """What one failed attempt means for its row. Pure data: `classify` decides it,
    `call_endpoint` acts on it."""

    retry: bool  # worth another attempt (budget, attempt count and request kind permitting)
    pressure: bool  # saturation-shaped: the controller should hear it (once per row)
    breaker_fail: bool  # evidence the server may be down: the breaker counts it
    error: str  # the row's error if this attempt is the last one
    retry_after: float | None = None  # a server-given wait, seconds


def classify(status: int, retry_after: str | None = None, text: str = "") -> Outcome:
    """Classify a non-2xx response. 3xx/4xx are poison: this row, not the server, is wrong,
    so no retry and no breaker event. 429 is pressure unless it names its own wait (a paced
    quota, not saturation). 5xx is intermittent server pressure: retry and tell the breaker."""
    if 300 <= status < 400:  # redirects are not followed: a config error, not pressure
        return Outcome(False, False, False, f"http {status}: endpoint redirects — use the final URL")
    if status == 429:  # any Retry-After header marks a paced quota, even one we cannot parse
        return Outcome(
            True,
            retry_after is None,
            False,
            f"http 429 after retries: {text[:300]}",
            _parse_retry_after(retry_after),
        )
    if 400 <= status < 500:
        return Outcome(False, False, False, f"http {status}: {text[:300]}")
    return Outcome(True, True, True, f"http {status} after retries: {text[:300]}")


def unreadable_body(status: int, text: str) -> Outcome:
    """A 2xx whose body is not a JSON object: a proxy or a maintenance page answering for the
    server, not a result. Retry it and tell the breaker; it is not saturation."""
    return Outcome(True, False, True, f"http {status}: response is not a JSON object: {text[:300]}")


def transport_failure(exc: BaseException) -> Outcome:
    """A timeout, reset or refused connection: pressure, and evidence the server may be down."""
    return Outcome(True, True, True, f"transport: {type(exc).__name__}: {exc}")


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
) -> tuple[dict | None, str | None]:
    """Returns (response_json, error), and hands `observe` an Attempt as each attempt ends.
    `classify` decides what a failed attempt means and `next_wait` how long to back off; this
    loop owns the I/O and the budget. When a row's attempts fail in different ways, its error
    names the first failure too (the root cause is often the first).

    Poison rows (3xx/4xx) never retry; neither does a multipart request that holds an open file (the
    first send reads and closes it: pass bytes for a request that can be retried). Budget semantics:
    the FIRST attempt gets the client's full read window (long generations are legitimate); retries
    get their timeout capped to the remaining budget. Time spent waiting on an open breaker
    deliberately does NOT consume row budgets — a paused pump that recovers must resume its rows,
    not fail them all. Backpressure counts once per row, however many of its attempts fail: a row
    that always fails (a 500 on one bad image) would otherwise cut the window on every retry and
    hold it at the floor. Many rows failing still counts many times; the breaker sees every attempt.
    `budget_s` is the row's total wall-clock for its attempts (RETRY_BUDGET_S when None): a retry of
    a request that legitimately takes minutes needs a budget of several of them. Under a finite
    `budget_s`, any retry wait (backoff or `Retry-After`) that meets or exceeds the remaining
    budget fails the row immediately instead of sleeping out the budget. When `budget_s` is
    infinite, a 429 Retry-After header value that is non-finite or exceeds MAX_RETRY_WAIT_S (24 h,
    before 1.0–1.2x upward jitter) fails the row immediately with an explicit error instead of
    hanging indefinitely."""
    url = f"{base.rstrip('/')}{req.route}"
    budget = RETRY_BUDGET_S if budget_s is None else budget_s
    delay, t0 = BACKOFF_BASE_S, time.monotonic()
    pressured = False
    errors: list[str] = []

    def left() -> float:
        return budget - (time.monotonic() - t0)

    for attempt in range(5):
        if attempt and (not RETRY_ACTIVE or left() <= 0):
            return None, _row_error(errors)  # hard wall-clock deadline: no attempt starts past it
        g0 = time.monotonic()
        await breaker.gate(client, url, (req.json or {}).get("model"))  # an open breaker pauses retries too
        t0 += time.monotonic() - g0  # breaker-open time never consumes the row budget
        rem = left()
        if attempt and (not RETRY_ACTIVE or rem <= 0):
            return None, _row_error(errors)  # clock ticked past the deadline before send: never cap at <= 0
        if attempt:
            observe(Attempt(retry=True))
        a0 = time.monotonic()
        try:
            result = _read(await _send(client, url, req, retry=attempt > 0, left=rem))
        except (TransportError, asyncio.TimeoutError) as e:  # TimeoutError: a retry's wall-clock cap
            result = transport_failure(e)
        if isinstance(result, dict):  # a success: there is a result to hand on
            # the latency of the successful attempt alone: retries, backoff and breaker waits are
            # not what a request costs the engine, and the controller's waits are scaled to that
            observe(Attempt(ok=True, latency_s=time.monotonic() - a0, tokens=sum(usage_tokens(result))))
            breaker.ok()
            return result, None
        observe(Attempt(pressure=result.pressure and not pressured))
        pressured = pressured or result.pressure
        if result.breaker_fail:
            breaker.fail()
        errors.append(result.error)
        if not result.retry or attempt == 4 or not _resendable(req) or not RETRY_ACTIVE:
            return None, _row_error(errors)
        ra = result.retry_after
        if not math.isfinite(budget) and ra is not None and ra > MAX_RETRY_WAIT_S:
            wait_str = f"{ra:g}s" if math.isfinite(ra) else str(ra)
            reason = f"Retry-After {wait_str} exceeds {MAX_RETRY_WAIT_S:g}s limit"
            errors[-1] = result.error.replace(" after retries:", f" ({reason}):", 1)
            return None, _row_error(errors)
        wait, delay = next_wait(delay, result.retry_after)
        if wait >= left():  # waiting out the remaining budget buys no retry: fail immediately
            if ra is not None and wait > 0:
                wait_str = f"{ra:g}s" if math.isfinite(ra) else str(ra)
                reason = f"Retry-After {wait_str} exceeds remaining budget"
                errors[-1] = result.error.replace(" after retries:", f" ({reason}):", 1)
            return None, _row_error(errors)
        await asyncio.sleep(wait)
    return None, _row_error(errors)


def _resendable(req: Request) -> bool:
    """Whether the request can be sent again after a failed attempt: a JSON body always, a
    multipart one when its files are held in memory (`saturate.http.resendable`)."""
    return req.kind != "multipart" or resendable(req.files or {})


async def _send(client: HttpClient, url: str, req: Request, retry: bool, left: float) -> Reply:
    """One attempt on the wire. A multipart body is built anew for each attempt; a retry's phase
    timeouts and wall-clock are capped to what is left of the row's budget; a first attempt
    gets the client's full windows (long generations are legitimate)."""
    form = multipart(req.data, req.files or {}) if req.kind == "multipart" else None
    if retry and RETRY_ACTIVE and not math.isinf(left):
        capped = client.timeouts.capped(left)
        return await asyncio.wait_for(client.post(url, json=req.json, form=form, timeouts=capped), left)
    return await client.post(url, json=req.json, form=form)


def _read(r: Reply) -> dict | Outcome:
    """A response's result (a 2xx with a JSON object body), or what its failure means."""
    if 200 <= r.status_code < 300:
        body = _json_object(r)
        return body if body is not None else unreadable_body(r.status_code, r.text)
    return classify(r.status_code, r.headers.get("retry-after"), r.text)


def _row_error(errors: list[str]) -> str:
    """A failed row's error: the last attempt's, naming the first attempt's too when it differs
    (the first failure is often the root cause)."""
    if not errors:
        return "retry budget exhausted"
    first, last = errors[0], errors[-1]
    return last if first == last else f"{last} (first attempt: {first})"


def usage_tokens(body: dict) -> tuple[int, int]:
    """(prompt, completion) tokens a response reports. Reads `prompt_tokens`/`completion_tokens`
    (OpenAI chat/completions, embeddings) and falls back to `input_tokens`/`output_tokens`
    (OpenAI `/v1/responses`, Anthropic `/v1/messages`, Flide `/v1/systemone`). A count that is
    missing or not a finite non-negative number (a server that sends null) is 0: usage is
    accounting, and a malformed count must not fail a row whose result is fine, or skip the
    success and breaker reset that come with it."""
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return 0, 0
    return (
        _token_field(usage, "prompt_tokens", "input_tokens"),
        _token_field(usage, "completion_tokens", "output_tokens"),
    )


def _token_field(usage: dict, primary: str, fallback: str) -> int:
    value = usage.get(primary)
    if value is None:
        value = usage.get(fallback)
    return _count(value)


def finish_reasons(body: dict) -> tuple[str, ...]:
    """Non-empty `finish_reason` strings reported on `choices` (chat/completions routes)."""
    choices = body.get("choices")
    if not isinstance(choices, list):
        return ()
    return tuple(
        reason
        for choice in choices
        if isinstance(choice, dict) and isinstance((reason := choice.get("finish_reason")), str) and reason
    )


def _count(value) -> int:
    """A token count as a non-negative int; a float (3.0) counts, anything else is 0."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    if isinstance(value, float) and not math.isfinite(value):
        return 0
    return max(0, int(value))


def _server_answered(r: Reply) -> bool:
    """Whether a probe's response came from the inference server: any 2xx–4xx status, except
    a 2xx without a JSON object (a proxy or maintenance page answering in the server's place,
    which would close the circuit only for it to open again on the next rows)."""
    if 200 <= r.status_code < 300:
        return _json_object(r) is not None
    return 300 <= r.status_code < 500


def _json_object(r: Reply) -> dict | None:
    """The response body as a dict, or None when it is not a JSON object."""
    try:
        body = r.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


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
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError, OverflowError, OSError, IndexError):
        return None  # anything unparseable: fall back to jittered backoff, never crash the row
