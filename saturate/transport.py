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
import dataclasses
import logging
import math
import random
import re
import time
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
    """Run-level failure (breaker gave up): aborts the run — never a durable row error."""


@dataclasses.dataclass
class Request:
    """Typed request union: json XOR multipart, discriminated by `kind`, with `response`
    selecting how a 2xx reply body is decoded (`"json"`, `"text"`, or `"bytes"`)."""

    kind: Literal["json", "multipart"]
    route: str
    json: dict[str, Any] | None = None
    data: dict[str, Any] | None = None
    files: dict[str, Any] | None = None
    response: ResponseMode = "json"

    def __post_init__(self) -> None:
        if self.kind not in ("json", "multipart"):
            raise ValueError(f"Request.kind must be 'json' or 'multipart', got {self.kind!r}")
        if self.response not in _RESPONSE_MODES:
            raise ValueError(f"Request.response must be one of {_RESPONSE_MODES}, got {self.response!r}")
        if self.kind == "json":
            if self.data is not None or self.files is not None:
                raise ValueError("Request(kind='json') cannot set data or files")
            if self.json is None:
                raise ValueError("Request(kind='json') requires json")
            if not isinstance(self.json, Mapping):
                raise TypeError(f"Request.json must be a mapping, got {type(self.json).__name__}")
        else:
            if self.json is not None:
                raise ValueError("Request(kind='multipart') cannot set json")
            if self.data is not None and not isinstance(self.data, Mapping):
                raise TypeError(f"Request.data must be a mapping or None, got {type(self.data).__name__}")
            if self.files is None:
                raise ValueError("Request(kind='multipart') requires files")
            if not isinstance(self.files, Mapping):
                raise TypeError(f"Request.files must be a mapping, got {type(self.files).__name__}")
            if not self.files:
                raise ValueError("Request(kind='multipart') requires a non-empty files mapping")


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


def request_model(req: Request) -> str | None:
    """Extract optional `model` string from a JSON or multipart Request for breaker probes."""
    raw = (req.json or req.data or {}).get("model")
    return raw if isinstance(raw, str) and raw else None


class Breaker:
    """Sustained all-failure means the server is down, not busy — stop feeding
    rows into the dead zone. Counts consecutive breaker-failing *attempts*
    (5xx, 408, transport errors, unreadable 2xx; poison 3xx/4xx never count);
    opens at `threshold`, probes until a non-breaker-failing server answer, and
    gives up after `max_open_s` so a dead server exits instead of burning Job
    money forever."""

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
        `probe_body(model)` posted to the caller's own route: any answer that
        would not count as a breaker failure closes the circuit."""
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
) -> tuple[Response | None, Failure | None]:
    """Returns `(Response, None)` on 2xx or `(None, Failure)` on row failure, handing `observe`
    an `Attempt` as each attempt ends. `classify` decides what a failed attempt means and
    `next_wait` how long to back off; this loop owns the I/O and the budget. When a row's
    attempts fail in different ways, its error names the first failure too (the root cause is
    often the first).

    Poison rows (3xx/4xx except 408/429) never retry; neither does a multipart request that holds
    an open file (the first send reads and closes it: pass bytes for a request that can be
    retried). Budget semantics: the FIRST attempt gets the client's full read window (long
    generations are legitimate); retries get their timeout capped to the remaining budget. Time
    spent waiting on an open breaker deliberately does NOT consume row budgets — a paused pump
    that recovers must resume its rows, not fail them all. Backpressure counts once per row,
    however many of its attempts fail: a row that always fails (a 500 on one bad image) would
    otherwise cut the window on every retry and hold it at the floor. Many rows failing still
    counts many times; the breaker sees every attempt. `budget_s` is the row's total wall-clock
    for its attempts (RETRY_BUDGET_S when None). Under a finite `budget_s`, any retry wait
    (backoff or `Retry-After`) that meets or exceeds the remaining budget fails the row
    immediately instead of sleeping out the budget. When `budget_s` is infinite, a `Retry-After`
    header value that is non-finite or exceeds MAX_RETRY_WAIT_S (24 h, before 1.0–1.2x upward
    jitter) fails the row immediately with an explicit error instead of hanging indefinitely."""
    url = f"{base.rstrip('/')}{req.route}"
    budget = RETRY_BUDGET_S if budget_s is None else budget_s
    delay, t0 = BACKOFF_BASE_S, time.monotonic()
    pressured = False
    errors: list[str] = []
    last_kind = "retry budget exhausted"
    model = request_model(req)

    def left() -> float:
        return budget - (time.monotonic() - t0)

    def fail_out() -> tuple[None, Failure]:
        return None, Failure(last_kind if errors else "retry budget exhausted", _row_error(errors))

    for attempt in range(5):
        if attempt and (not RETRY_ACTIVE or left() <= 0):
            return fail_out()  # hard wall-clock deadline: no attempt starts past it
        g0 = time.monotonic()
        await breaker.gate(client, url, model)  # an open breaker pauses retries too
        t0 += time.monotonic() - g0  # breaker-open time never consumes the row budget
        rem = left()
        if attempt and (not RETRY_ACTIVE or rem <= 0):
            return fail_out()  # clock ticked past the deadline before send: never cap at <= 0
        if attempt:
            observe(Attempt(retry=True))
        a0 = time.monotonic()
        try:
            result = _read(await _send(client, url, req, retry=attempt > 0, left=rem), req.response)
        except (TransportError, asyncio.TimeoutError) as e:  # TimeoutError: a retry's wall-clock cap
            result = transport_failure(e)
        if isinstance(result, Response):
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
            breaker.ok()
            return result, None
        observe(Attempt(pressure=result.pressure and not pressured))
        pressured = pressured or result.pressure
        if result.breaker_fail:
            breaker.fail()
        errors.append(result.error)
        last_kind = result.kind
        if not result.retry or attempt == 4 or not _resendable(req) or not RETRY_ACTIVE:
            return fail_out()
        ra = result.retry_after
        if not math.isfinite(budget) and ra is not None and ra > MAX_RETRY_WAIT_S:
            wait_str = f"{ra:g}s" if math.isfinite(ra) else str(ra)
            reason = f"Retry-After {wait_str} exceeds {MAX_RETRY_WAIT_S:g}s limit"
            errors[-1] = result.error.replace(" after retries:", f" ({reason}):", 1)
            return fail_out()
        wait, delay = next_wait(delay, result.retry_after)
        if wait >= left():  # waiting out the remaining budget buys no retry: fail immediately
            if ra is not None and wait > 0:
                wait_str = f"{ra:g}s" if math.isfinite(ra) else str(ra)
                reason = f"Retry-After {wait_str} exceeds remaining budget"
                errors[-1] = result.error.replace(" after retries:", f" ({reason}):", 1)
            return fail_out()
        await asyncio.sleep(wait)
    return fail_out()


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


def _server_answered(r: Reply) -> bool:
    """Whether a probe's response came from the inference server: consistent with `_read`."""
    res = _read(r, "json")
    return isinstance(res, Response) or not res.breaker_fail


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
