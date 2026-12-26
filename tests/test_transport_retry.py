"""Retry-After sleeps are capped by the retry
budget (a 3600s header must not overrun RETRY_BUDGET_S); a multipart request
is retried when its files are held in memory, and sent once when it holds an open file."""

import asyncio
import io
import math
import time
from typing import cast

import pytest

import saturate.transport as transport
from saturate.http import HttpClient, Timeouts
from saturate.transport import Breaker, call_endpoint, make_json_request, make_multipart_request
from saturate.writer import error_class


class _Resp:
    def __init__(self, status_code: int, headers: dict | None = None):
        self.status_code = status_code
        self.headers = headers or {}
        self.text = "nope"
        self.body = b"nope"


class _Observed(list):
    """The Attempts call_endpoint reported, in order."""

    def __call__(self, attempt) -> None:
        self.append(attempt)

    @property
    def pressure(self) -> int:
        return sum(a.pressure for a in self)

    @property
    def latencies(self) -> list[float]:
        return [a.latency_s for a in self if a.latency_s is not None]


class _Client:
    """Stands in for HttpClient: it has only the `post` and `timeouts` that call_endpoint uses,
    and answers with a _Resp, so the tests cast it to HttpClient where they pass it."""

    def __init__(self, resp: _Resp, timeouts: Timeouts | None = None):
        self.resp = resp
        self.posts = 0
        self.sent: list = []  # each attempt's timeouts argument
        self.timeouts = timeouts or Timeouts()  # what AdaptiveClient configures

    async def post(self, url, form=None, json=None, timeouts="absent", headers=None):
        self.posts += 1
        self.sent.append(timeouts)
        return self.resp


class _Ok(_Resp):
    def json(self):
        return {"ok": True}


class _SeqClient:
    timeouts = Timeouts()

    def __init__(self, resps: list[_Resp]):
        self.resps = list(resps)
        self.posts = 0

    async def post(self, url, form=None, json=None, timeouts="absent", headers=None):
        self.posts += 1
        return self.resps.pop(0)


@pytest.mark.internals
def test_retry_after_capped_by_budget(monkeypatch):
    monkeypatch.setattr(transport, "RETRY_BUDGET_S", 0.2)
    client = _Client(_Resp(429, {"retry-after": "3600"}))
    t0 = time.monotonic()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
        )
    )
    assert resp is None and fail is not None and "429" in fail.message
    assert time.monotonic() - t0 < 2.0  # not the header's 3600s
    assert client.posts == 1  # fails fast instead of sleeping out the budget


@pytest.mark.internals
@pytest.mark.parametrize(
    "header",
    ["86401", "3601", "3600", "9" * 400],
    ids=["over-24h", "over-budget", "at-budget", "overflow"],
)
def test_finite_budget_fails_fast_when_retry_after_exceeds_budget(monkeypatch, header):
    """Under a finite budget (such as the default 3600 s), a Retry-After that already meets or
    exceeds the remaining budget fails immediately without sleeping out the whole budget."""
    waits: list[float] = []

    async def record(self, seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(Breaker, "sleep", record)
    client = _Client(_Resp(429, {"retry-after": header}))
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
            budget_s=3600.0,
        )
    )
    assert resp is None and fail is not None
    assert "exceeds remaining budget" in fail.message and "after retries" not in fail.message
    assert fail.kind == "http 429" and error_class(fail.message) == "http 429"
    assert client.posts == 1
    assert waits == []


@pytest.mark.internals
def test_finite_budget_fails_fast_real_sleep():
    """With real asyncio.sleep, a 429 Retry-After longer than a 10 s finite budget returns
    immediately instead of sleeping for 10 seconds."""
    client = _Client(_Resp(429, {"retry-after": "86401"}))
    t0 = time.monotonic()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
            budget_s=10.0,
        )
    )
    assert resp is None and fail is not None
    assert "Retry-After 86401s exceeds remaining budget" in fail.message
    assert fail.kind == "http 429" and error_class(fail.message) == "http 429"
    assert client.posts == 1
    assert time.monotonic() - t0 < 5.0  # did not sleep out the 10 s budget


@pytest.mark.internals
@pytest.mark.parametrize(
    "header",
    [
        "9" * 400,  # overflows float() to inf
        "86401",  # just above MAX_RETRY_WAIT_S (24 h)
        "Wed, 21 Oct 2099 07:28:00 GMT",  # far-future HTTP-date
    ],
    ids=["overflow", "over-24h", "far-future-date"],
)
def test_inf_budget_fails_fast_on_excessive_retry_after(monkeypatch, header):
    """With retry_budget_s=inf, a Retry-After header that is non-finite or exceeds MAX_RETRY_WAIT_S
    fails the row immediately with an explicit error instead of hanging indefinitely."""
    waits: list[float] = []

    async def record(self, seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(Breaker, "sleep", record)
    client = _Client(_Resp(429, {"retry-after": header}))
    breaker = Breaker()
    observed = _Observed()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            breaker,
            observed,
            budget_s=math.inf,
        )
    )
    assert resp is None and fail is not None
    assert "86400s limit" in fail.message and "after retries" not in fail.message
    assert fail.kind == "http 429" and error_class(fail.message) == "http 429"
    assert client.posts == 1
    assert waits == []
    assert observed.pressure == 0
    assert sum(a.retry for a in observed) == 0
    assert breaker.consecutive == 0


@pytest.mark.internals
def test_inf_budget_retry_after_boundary_keeps_jitter(monkeypatch):
    """Under retry_budget_s=inf, finite Retry-After waits up to MAX_RETRY_WAIT_S (including hourly
    and 24 h quotas) are honoured with upward jitter intact; just above MAX_RETRY_WAIT_S fails fast."""
    waits: list[float] = []

    async def record(self, seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(Breaker, "sleep", record)

    hourly = _SeqClient([_Resp(429, {"retry-after": "3600"}), _Ok(200)])
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, hourly),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
            budget_s=math.inf,
        )
    )
    assert fail is None and resp is not None and resp.body == {"ok": True}
    assert hourly.posts == 2 and len(waits) == 1 and 3600.0 <= waits[0] <= 4320.0

    waits.clear()
    cap = transport.MAX_RETRY_WAIT_S
    at_cap = _Client(_Resp(429, {"retry-after": str(cap)}))
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, at_cap),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
            budget_s=math.inf,
        )
    )
    assert resp is None and fail is not None and "429" in fail.message
    assert at_cap.posts == 5 and len(waits) == 4
    assert all(cap <= w <= cap * 1.2 for w in waits)
    assert len(set(waits)) > 1  # upward jitter is preserved at the boundary

    waits.clear()
    over_cap = _Client(_Resp(429, {"retry-after": str(cap + 0.1)}))
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, over_cap),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
            budget_s=math.inf,
        )
    )
    assert resp is None and fail is not None and "86400s limit" in fail.message
    assert fail.kind == "http 429" and error_class(fail.message) == "http 429"
    assert over_cap.posts == 1 and waits == []


@pytest.mark.internals
def test_inf_budget_excessive_retry_after_on_later_attempt_preserves_first_error(monkeypatch):
    """An excessive Retry-After on a retry attempt still fails fast without sleeping again and
    preserves the earlier attempt's error, pressure, retry count, and breaker state."""
    waits: list[float] = []

    async def record(self, seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(Breaker, "sleep", record)

    client = _SeqClient([_Resp(500), _Resp(429, {"retry-after": "172800"})])
    breaker = Breaker()
    observed = _Observed()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            breaker,
            observed,
            budget_s=math.inf,
        )
    )
    assert resp is None and fail is not None
    assert "86400s limit" in fail.message and "(first attempt: http 500" in fail.message
    assert fail.kind == "http 429" and error_class(fail.message) == "http 429"
    assert client.posts == 2 and len(waits) == 1
    assert sum(a.retry for a in observed) == 1
    assert observed.pressure == 1
    assert breaker.consecutive == 1


@pytest.mark.internals
def test_finite_large_budget_is_not_capped_by_max_retry_wait(monkeypatch):
    """MAX_RETRY_WAIT_S applies only when budget_s is infinite: an explicit finite budget above
    MAX_RETRY_WAIT_S still honours Retry-After up to its own budget."""
    waits: list[float] = []

    async def record(self, seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(Breaker, "sleep", record)

    client = _SeqClient([_Resp(429, {"retry-after": "100000"}), _Ok(200)])
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
            budget_s=200000.0,
        )
    )
    assert fail is None and resp is not None and resp.body == {"ok": True}
    assert client.posts == 2
    assert len(waits) == 1 and 100000.0 <= waits[0] <= 120000.0


@pytest.mark.internals
def test_inf_budget_overflowing_retry_after_does_not_hang_real_sleep():
    """End-to-end guard with real asyncio.sleep: an overflowing Retry-After under an infinite
    budget returns promptly rather than awaiting asyncio.sleep(inf)."""
    client = _Client(_Resp(429, {"retry-after": "9" * 400}))

    async def go():
        return await asyncio.wait_for(
            call_endpoint(
                cast(HttpClient, client),
                "http://x",
                make_json_request("/chat/completions", {}),
                Breaker(),
                _Observed(),
                budget_s=math.inf,
            ),
            timeout=1.0,
        )

    resp, fail = asyncio.run(go())
    assert resp is None and fail is not None and "Retry-After inf exceeds 86400s limit" in fail.message
    assert fail.kind == "http 429" and error_class(fail.message) == "http 429"
    assert client.posts == 1


@pytest.mark.internals
def test_inf_budget_still_retries_reasonable_retry_after_and_backoff(monkeypatch):
    """An infinite budget still waits and retries on moderate Retry-After headers and normal backoff."""
    waits: list[float] = []

    async def record(self, seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(Breaker, "sleep", record)
    client = _SeqClient([_Resp(429, {"retry-after": "10"}), _Resp(500), _Ok(200)])
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
            budget_s=math.inf,
        )
    )
    assert fail is None and resp is not None and resp.body == {"ok": True}
    assert client.posts == 3
    assert len(waits) == 2
    assert 10.0 <= waits[0] <= 12.0
    assert 0.0 <= waits[1] <= 2.0


@pytest.mark.internals
def test_retry_attempts_get_budget_capped_timeouts(monkeypatch):
    """A retry starting with little budget left does not
    inherit the client's full 1800s read window — its timeout is capped to the
    remaining budget. The first attempt keeps the full window (long generations
    are legitimate, the budget governs retrying)."""
    monkeypatch.setattr(transport, "RETRY_BUDGET_S", 1.0)
    # backoff draws up to BACKOFF_BASE_S; at the default 1 s a single draw could spend the whole
    # 1 s budget and leave no retry to inspect (a slow runner can take that long)
    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.01)
    client = _Client(_Resp(500))
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
        )
    )
    assert resp is None and fail is not None and "500" in fail.message
    assert client.sent[0] == "absent"  # first attempt: client default window
    assert all(max(t.connect, t.read, t.write, t.pool) <= 1.0 for t in client.sent[1:])
    assert len(client.sent) >= 2  # it did retry, with capped windows


@pytest.mark.internals
def test_a_retry_keeps_the_configured_phase_timeouts_under_its_budget(monkeypatch):
    """A retry's timeout caps each phase at the remaining budget; it does not replace a short
    connect or pool timeout with the whole budget (up to an hour by default)."""
    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.01)
    configured = Timeouts(read=1800.0, connect=1.5, pool=7.0, write=2.0)
    client = _Client(_Resp(500), timeouts=configured)
    asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
            budget_s=1000.0,
        )
    )
    retry = client.sent[1]
    assert (retry.connect, retry.write, retry.pool) == (1.5, 2.0, 7.0)
    assert 990.0 < retry.read <= 1000.0  # the 1800 s read window, capped to what is left


@pytest.mark.internals
def test_no_timeout_floor_below_budget(monkeypatch):
    """Retry phase timeouts are capped at the remaining budget, with no floor (shorter
    configured limits stay in effect): a 1 s minimum would grant a full second when only
    milliseconds remain."""
    monkeypatch.setattr(transport, "RETRY_BUDGET_S", 0.05)
    client = _Client(_Resp(429, {"retry-after": "0.001"}))  # tiny positive Retry-After forces retries
    body, err = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
        )
    )
    assert body is None
    assert len(client.sent) >= 2  # non-vacuous: retries actually dispatched
    assert all(max(t.connect, t.read, t.write, t.pool) <= 0.05 for t in client.sent[1:])


@pytest.mark.internals
def test_budget_expiry_between_deadline_check_and_send_does_not_fake_timeout(monkeypatch):
    """If the monotonic clock ticks past the deadline between the pre-gate check and `_send`,
    the row exits cleanly on its prior error instead of calling `wait_for(..., left <= 0)` and
    manufacturing a phantom TimeoutError, breaker failure, and backpressure signal."""
    import types

    now = 0.0
    observed = _Observed()

    class _CountingBreaker(Breaker):
        def __init__(self) -> None:
            super().__init__()
            self.gates = 0

        async def _acquire(self):
            self.gates += 1
            return await super()._acquire()

        async def sleep(self, seconds: float) -> None:
            nonlocal now
            now += seconds

    breaker = _CountingBreaker()

    def ticking_monotonic() -> float:
        nonlocal now
        # Once gate #2 admits the retry, each monotonic read ticks 4 ms so remaining (3 ms)
        # crosses 0 between admission and _send()'s post-gate dispatch check.
        if breaker.gates >= 2:
            now += 0.004
        return now

    class _PacedClient:
        timeouts = Timeouts()
        posts = 0

        async def post(self, url, form=None, json=None, timeouts="absent", headers=None):
            nonlocal now
            self.posts += 1
            now += 0.996  # leaves 4 ms of the 1.0 s budget; 1 ms Retry-After leaves 3 ms so gate #2 runs!
            return _Resp(429, {"retry-after": "0.001"})

    client = _PacedClient()
    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=ticking_monotonic, time=time.time))
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            breaker,
            observed,
            budget_s=1.0,
        )
    )
    assert resp is None and fail is not None
    assert breaker.gates == 2  # proves attempt 1 crossed pre-gate check and reached post-gate guard
    assert fail.kind == "http 429" and error_class(fail.message) == "http 429"
    assert client.posts == 1
    assert breaker.consecutive == 0  # no phantom breaker failure
    assert observed.pressure == 0  # paced 429 did not turn into backpressure
    assert sum(a.retry for a in observed) == 0


@pytest.mark.internals
def test_retry_send_always_receives_positive_timeout_under_clock_jitter():
    """Property: regardless of clock ticks between the pre-gate deadline check, `breaker.gate`,
    and `_send`, every retry reaches `_send` with strictly positive phase timeouts and never
    manufactures a phantom TimeoutError / breaker failure on a paced 429 sequence."""
    import types

    from hypothesis import given
    from hypothesis import strategies as st

    tight_or_wide_budget = st.one_of(
        st.integers(min_value=0, max_value=80).map(lambda ms: ms / 1000.0),
        st.integers(min_value=0, max_value=50_000).map(lambda ms: ms / 1000.0),
    )

    @given(
        budget=tight_or_wide_budget,
        ticks=st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=15).map(lambda ms: ms / 1000.0),  # tick per monotonic read
                st.integers(min_value=0, max_value=20_000).map(lambda ms: ms / 1000.0),  # gate pause
                st.integers(min_value=0, max_value=50).map(lambda ms: ms / 1000.0),  # send duration
            ),
            min_size=5,
            max_size=5,
        ),
    )
    def check(budget: float, ticks: list[tuple[float, float, float]]) -> None:
        now = 0.0
        idx = 0
        observed = _Observed()

        def monotonic() -> float:
            nonlocal now
            now += ticks[min(idx, 4)][0]
            return now

        async def fake_sleep(seconds: float) -> None:
            nonlocal now, idx
            now += seconds
            idx += 1

        class _SlowGate(Breaker):
            async def _acquire(self):
                nonlocal now
                now += ticks[min(idx, 4)][1]
                return await super()._acquire()

            async def sleep(self, seconds: float) -> None:
                await fake_sleep(seconds)

        class _Paced429Client:
            timeouts = Timeouts()

            def __init__(self) -> None:
                self.posts = 0
                self.retry_timeouts: list[Timeouts] = []

            async def post(self, url, form=None, json=None, timeouts="absent", headers=None):
                nonlocal now
                self.posts += 1
                if isinstance(timeouts, Timeouts):
                    self.retry_timeouts.append(timeouts)
                now += ticks[min(idx, 4)][2]
                return _Resp(429, {"retry-after": "0.0001"})

        client = _Paced429Client()
        breaker = _SlowGate()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(transport, "time", types.SimpleNamespace(monotonic=monotonic, time=time.time))
            resp, fail = asyncio.run(
                call_endpoint(
                    cast(HttpClient, client),
                    "http://x",
                    make_json_request("/chat/completions", {}),
                    breaker,
                    observed,
                    budget_s=budget,
                )
            )
        assert resp is None and fail is not None
        assert fail.kind == "http 429" and error_class(fail.message) == "http 429"
        assert breaker.consecutive == 0
        assert observed.pressure == 0
        assert sum(a.retry for a in observed) == client.posts - 1
        assert all(
            t.read is not None
            and t.read > 0
            and t.connect is not None
            and t.connect > 0
            and t.pool is not None
            and t.pool > 0
            and t.write is not None
            and t.write > 0
            for t in client.retry_timeouts
        )

    check()


@pytest.mark.internals
def test_breaker_open_time_credited_back_to_budget(monkeypatch):
    """Breaker-open waits do not consume row budgets: the wait is credited back to t0, so a
    retry survives two breaker waits that are each longer than the whole budget."""
    monkeypatch.setattr(transport, "RETRY_BUDGET_S", 0.05)

    class SlowGate(Breaker):
        async def _acquire(self):
            await asyncio.sleep(0.1)  # longer than the entire budget
            return await super()._acquire()

    class _OkJson(_Resp):
        def json(self):
            return {"ok": True}

    class _SeqClient:
        timeouts = Timeouts()

        def __init__(self):
            self.resps = [_OkJson(429, {"retry-after": "0.001"}), _OkJson(200)]

        async def post(self, url, form=None, json=None, timeouts="absent", headers=None):
            return self.resps.pop(0)

    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, _SeqClient()),
            "http://x",
            make_json_request("/chat/completions", {}),
            SlowGate(),
            _Observed(),
        )
    )
    assert (
        fail is None and resp is not None and resp.body == {"ok": True}
    )  # the retry survived two 0.1s breaker waits


@pytest.mark.internals
def test_a_multipart_request_with_an_open_file_is_sent_once(monkeypatch, tmp_path):
    """The first send reads and closes an open file, so there is nothing to send again."""
    (tmp_path / "a.wav").write_bytes(b"x")
    stream = (tmp_path / "a.wav").open("rb")
    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.001)
    client = _Client(_Resp(500))
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_multipart_request("/upload", {"a": "1"}, {"file": ("a.wav", stream)}),
            Breaker(),
            _Observed(),
        )
    )
    stream.close()
    assert resp is None and fail is not None and fail.message == "http 500 after retries: nope"
    assert client.posts == 1


@pytest.mark.internals
@pytest.mark.parametrize(
    "files",
    [
        {"file": b"x"},
        {"file": ("a.wav", bytearray(b"x"), "audio/wav")},
        {"file": ("a.wav", io.BytesIO(b"x"))},
    ],
)
def test_a_multipart_request_with_bytes_is_retried(monkeypatch, files):
    """Bytes can go on the wire again, so the request has the same retries as a JSON one, each
    retry with its timeouts capped to what is left of the row's budget."""
    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.001)
    client = _Client(_Resp(500))
    observed = _Observed()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_multipart_request("/upload", {"a": "1"}, files),
            Breaker(),
            observed,
        )
    )
    assert resp is None and fail is not None and fail.message == "http 500 after retries: nope"
    assert client.posts == 5 and sum(a.retry for a in observed) == 4
    assert client.sent[0] == "absent"  # the first attempt: the client's own timeouts
    budget = transport.RETRY_BUDGET_S
    assert all(t.read <= budget and t.write <= budget and t.pool <= budget for t in client.sent[1:])


@pytest.mark.internals
def test_latency_is_the_successful_attempt_alone():
    """A slow failed attempt, its backoff and a fast success: the controller's
    latency signal is the fast success, not the row's whole retry ladder."""

    class _Ok(_Resp):
        def json(self):
            return {"ok": True}

    class _SlowThenFast:
        timeouts = Timeouts()

        def __init__(self):
            self.posts = 0

        async def post(self, url, form=None, json=None, timeouts="absent", headers=None):
            self.posts += 1
            if self.posts == 1:
                await asyncio.sleep(0.05)  # a slow attempt that fails...
                return _Resp(429, {"retry-after": "0.05"})  # ...then a backoff
            return _Ok(200)  # a fast success

    observed = _Observed()
    t = time.monotonic()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, _SlowThenFast()),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            observed,
        )
    )
    assert resp is not None and resp.body == {"ok": True} and fail is None
    assert time.monotonic() - t >= 0.1  # the row took the slow attempt plus the backoff...
    assert len(observed.latencies) == 1 and observed.latencies[0] < 0.05  # ...the sample did not


def test_parse_retry_after_never_raises():
    """Retry-After parses delta-seconds and RFC 9110 HTTP-dates, rejects non-standard numbers,
    and never raises on malformed headers."""
    from email.utils import formatdate

    from saturate.transport import _parse_retry_after

    assert _parse_retry_after("12") == 12.0
    assert _parse_retry_after("1.5") == 1.5
    assert _parse_retry_after(" 5 ") == 5.0
    assert _parse_retry_after("0") == 0.0
    assert _parse_retry_after("1.5.3") is None
    assert _parse_retry_after("") is None
    assert _parse_retry_after("   ") is None
    assert _parse_retry_after("abc") is None
    assert _parse_retry_after("²") is None
    assert _parse_retry_after("٥") is None
    assert _parse_retry_after("inf") is None
    assert _parse_retry_after("nan") is None
    assert _parse_retry_after("-1") is None
    assert _parse_retry_after("-0.0") is None
    assert _parse_retry_after("+5") is None
    assert _parse_retry_after("1_000") is None
    assert _parse_retry_after("1e2") is None
    assert _parse_retry_after("9" * 400) == float("inf")
    assert _parse_retry_after(None) is None
    future = _parse_retry_after(formatdate(time.time() + 60, usegmt=True))
    assert future is not None and 0.0 < future <= 65.0


def test_parse_retry_after_fuzz_never_raises():
    """Any arbitrary Retry-After header value either parses to a non-negative non-NaN float or None."""
    from hypothesis import example, given
    from hypothesis import strategies as st

    from saturate.transport import _parse_retry_after

    @given(st.one_of(st.none(), st.text()))
    @example("²")
    @example("٥")
    @example(" 5 ")
    @example("1.5.3")
    @example("nan")
    @example("inf")
    @example("-3")
    @example("-0.0")
    @example("+5")
    @example("1_000")
    @example("1e308")
    @example("9" * 400)
    @example("1 jan , 1:2:3 GMT")
    def check(value):
        got = _parse_retry_after(value)
        assert got is None or (
            isinstance(got, float) and not math.isnan(got) and got >= 0.0 and math.copysign(1.0, got) > 0
        )

    check()


@pytest.mark.internals
def test_redirect_is_poison_not_pressure():
    """A 3xx means the endpoint URL is wrong (redirects are not followed): fail the row
    once, without retrying, counting backpressure, or feeding the breaker."""
    client = _Client(_Resp(302, {"location": "https://x/v1/chat/completions"}))
    observed = _Observed()
    breaker = Breaker()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            breaker,
            observed,
        )
    )
    assert resp is None and fail is not None and "302" in fail.message and "redirect" in fail.message
    assert client.posts == 1
    assert observed.pressure == 0
    assert breaker.consecutive == 0


@pytest.mark.internals
def test_a_row_that_always_fails_counts_as_backpressure_once(monkeypatch):
    """A row that always returns 500 (an image the model's processor rejects) reports
    backpressure once, not once per attempt, so its retries do not multiply the controller's
    backpressure signal. The breaker sees every attempt."""
    monkeypatch.setattr(transport, "RETRY_BUDGET_S", 30.0)

    async def no_sleep(self, _seconds):
        return None

    monkeypatch.setattr(Breaker, "sleep", no_sleep)
    fails = []
    breaker = Breaker()
    orig_fail = breaker._record_failure

    def count_fail(epoch, owner, *, retry_after=None):
        fails.append(1)
        orig_fail(epoch, owner, retry_after=retry_after)

    monkeypatch.setattr(breaker, "_record_failure", count_fail)
    observed = _Observed()
    client = _Client(_Resp(500))
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            breaker,
            observed,
        )
    )
    assert resp is None and fail is not None and "500" in fail.message
    assert client.posts == 5  # it retried...
    assert observed.pressure == 1  # ...but pressured the controller once
    assert len(fails) == 5  # a dead server still trips the breaker attempt by attempt


@pytest.mark.internals
def test_retry_after_is_jittered_so_rows_do_not_wake_together(monkeypatch):
    """Rows told the same Retry-After wait the header's value times uniform(1, 1.2), so they
    do not all wake at once and hit the server in one burst."""
    monkeypatch.setattr(transport, "RETRY_BUDGET_S", 30.0)
    waits = []

    async def record(self, seconds):
        waits.append(seconds)

    monkeypatch.setattr(Breaker, "sleep", record)
    client = _Client(_Resp(429, {"retry-after": "10"}))
    asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
        )
    )
    assert len(waits) == 4 and all(10.0 <= w <= 12.0 for w in waits), waits
    assert len(set(waits)) > 1  # jittered, not identical


@pytest.mark.internals
def test_a_5xx_error_row_keeps_the_server_message(monkeypatch):
    client = _Client(_Resp(500))
    client.resp.text = "CUDA out of memory"
    monkeypatch.setattr(transport, "RETRY_ACTIVE", False)
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
        )
    )
    assert resp is None and fail is not None and fail.message == "http 500 after retries: CUDA out of memory"


# --- the pure units: what a failed attempt means, and how long to wait --------------------

import pytest  # noqa: E402

from saturate.transport import Outcome, classify, next_wait, transport_failure, unreadable_body  # noqa: E402


@pytest.mark.internals
def test_a_2xx_without_valid_json_retries_and_tells_the_breaker_but_is_not_pressure():
    outcome = unreadable_body(200, "<html>maintenance</html>")
    assert (outcome.retry, outcome.pressure, outcome.breaker_fail) == (True, False, True)
    assert outcome.error.startswith("http 200: response is not valid JSON: <html>")
    assert outcome.kind == "http 200 (not json)"
    assert isinstance(outcome, Outcome)


@pytest.mark.parametrize(
    "status, retry_after, retry, pressure, breaker_fail",
    [
        (300, None, False, False, False),  # redirect: a config error
        (301, None, False, False, False),
        (399, None, False, False, False),
        (400, None, False, False, False),  # poison row
        (404, None, False, False, False),  # e.g. unknown model: poison, fail_fast catches a run of them
        (408, None, True, True, True),  # RFC 9110 Request Timeout: transient pressure + breaker fail
        (429, None, True, True, False),  # saturation-shaped
        (429, "5", True, False, False),  # a paced quota: wait, don't cut
        (429, "0.5", True, False, False),
        (499, None, False, False, False),
        (500, None, True, True, True),
        (503, "2", True, True, True),  # 5xx is pressure even with a Retry-After
    ],
)
def test_classify(status, retry_after, retry, pressure, breaker_fail):
    out = classify(status, retry_after, "the server said why")
    assert (out.retry, out.pressure, out.breaker_fail) == (retry, pressure, breaker_fail)
    assert str(status) in out.error
    assert out.kind == f"http {status}"


@pytest.mark.parametrize("status", [408, 429, 503])
def test_classify_caps_retry_diagnostics_at_300_characters(status):
    out = classify(status, "0.5", "x" * 300 + "!")
    assert out.error == f"http {status} after retries: " + "x" * 300
    assert out.retry_after == 0.5


def test_parse_retry_after_honors_date_offset_and_clamps_past_dates(monkeypatch):
    monkeypatch.setattr(transport.time, "time", lambda: 3600.0)  # 01:00 UTC
    assert transport._parse_retry_after("Thu, 01 Jan 1970 02:01:00 +0100") == 60.0
    assert transport._parse_retry_after("Thu, 01 Jan 1970 00:59:00 GMT") == 0.0


def test_breaker_bounded_delay_respects_probe_floor_and_caps_only_unbounded_outages():
    breaker = Breaker(max_open_s=math.inf)
    assert breaker._bounded_delay(0.25, None) == 0.25
    assert breaker._bounded_delay(0.25, math.inf) == 0.25
    assert breaker._bounded_delay(0.25, 0.5) == 0.5
    assert breaker._bounded_delay(1.0, 0.5) == 1.0
    long_wait = transport.MAX_RETRY_WAIT_S + 1
    assert breaker._bounded_delay(1.0, long_wait) == transport.MAX_RETRY_WAIT_S
    assert Breaker(max_open_s=2 * long_wait)._bounded_delay(1.0, long_wait) == long_wait


def test_classify_keeps_the_server_message_and_parses_retry_after():
    assert classify(503, None, "CUDA out of memory").error == "http 503 after retries: CUDA out of memory"
    assert classify(400, None, "x" * 1000).error == "http 400: " + "x" * 300
    assert classify(429, "7").retry_after == 7.0
    garbled = classify(429, "not a date")
    assert garbled.retry_after is None
    assert garbled.pressure  # unparseable Retry-After falls back to saturation pressure + backoff
    zero_ra = classify(429, "0")
    assert zero_ra.retry_after is None and zero_ra.pressure  # Retry-After: 0 does not spin unpressured
    for code in (501, 505):
        out = classify(code, None, "unsupported")
        assert (out.retry, out.pressure, out.breaker_fail) == (False, False, False)


@pytest.mark.parametrize(
    "header",
    ["0", "not a date", "", "Wed, 21 Oct 2015 07:28:00 GMT"],
    ids=["zero", "malformed", "empty", "past-date"],
)
def test_429_non_positive_or_invalid_retry_after_triggers_pressure_and_backoff(monkeypatch, header):
    """End-to-end: 429 with zero, malformed, empty, or past-date Retry-After uses jittered
    exponential backoff (not zero-delay spinning) and emits one pressure signal per row."""
    waits: list[float] = []

    async def record_sleep(self, seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(Breaker, "sleep", record_sleep)
    monkeypatch.setattr(
        transport, "next_wait", lambda delay, ra=None: (0.25 if ra is None else ra, delay * 2)
    )
    client = _Client(_Resp(429, {"retry-after": header}))
    observed = _Observed()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            observed,
            budget_s=10.0,
        )
    )
    assert resp is None and fail is not None and fail.kind == "http 429"
    assert client.posts == 5
    assert waits == [0.25, 0.25, 0.25, 0.25]  # exponential backoff path, never 0s spin
    assert observed.pressure == 1  # deduplicated once per row
    assert sum(a.retry for a in observed) == 4


@pytest.mark.parametrize("status", [408, 500, 502, 503, 504])
@pytest.mark.parametrize(
    "header",
    ["0", "0.0", "-1", "Wed, 21 Oct 2015 07:28:00 GMT"],
    ids=["zero", "zero-float", "negative", "past-date"],
)
def test_408_and_5xx_non_positive_retry_after_falls_back_to_backoff(monkeypatch, status, header):
    """Non-positive Retry-After on 408/5xx falls back to None (jittered exponential backoff)
    instead of spinning with 0.0 s sleeps, while positive Retry-After is still honored."""
    assert classify(status, header).retry_after is None
    assert classify(status, "5").retry_after == 5.0

    waits: list[float] = []

    async def record_sleep(self, seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(Breaker, "sleep", record_sleep)
    monkeypatch.setattr(
        transport, "next_wait", lambda delay, ra=None: (0.25 if ra is None else ra, delay * 2)
    )
    client = _Client(_Resp(status, {"retry-after": header}))
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            _Observed(),
            budget_s=10.0,
        )
    )
    assert resp is None and fail is not None and fail.kind == f"http {status}"
    assert waits == [0.25, 0.25, 0.25, 0.25]


def test_backoff_oversleep_exhausting_budget_exits_cleanly_without_phantom_retry(monkeypatch):
    """If actual backoff sleep overshoots `remaining`, the row exits on the prior error with
    zero extra POSTs, zero phantom retry telemetry, and zero extra breaker failures."""
    import types

    now = 0.0

    class _OversleepBreaker(Breaker):
        async def sleep(self, seconds: float) -> None:
            nonlocal now
            now += 2.0  # oversleeps past 1.0 s budget!

    class _Client503:
        timeouts = Timeouts()
        posts = 0

        async def post(self, *a, **kw):
            self.posts += 1
            return _Resp(503)

    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))
    monkeypatch.setattr(transport, "next_wait", lambda delay, ra=None: (0.1, delay * 2))
    breaker = _OversleepBreaker(threshold=8)
    client = _Client503()
    observed = _Observed()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, client),
            "http://x",
            make_json_request("/chat/completions", {}),
            breaker,
            observed,
            budget_s=1.0,
        )
    )
    assert resp is None and fail is not None and fail.kind == "http 503"
    assert client.posts == 1 and sum(a.retry for a in observed) == 0 and breaker.consecutive == 1


def test_transport_failure_is_pressure_and_a_breaker_event():
    out = transport_failure(TimeoutError("read timed out"))
    assert (out.retry, out.pressure, out.breaker_fail) == (True, True, True)
    assert out.error == "transport: TimeoutError: read timed out"


def test_next_wait_is_full_jitter_up_to_a_doubling_ceiling():
    top = lambda a, b: b  # noqa: E731 (the largest draw uniform could make)
    delays = [1.0]
    for _ in range(8):
        wait, nxt = next_wait(delays[-1], uniform=top)
        assert wait == delays[-1]
        delays.append(nxt)
    assert delays == [1, 2, 4, 8, 16, 32, 60, 60, 60]


def test_next_wait_jitters_a_server_given_wait_upwards_only():
    assert next_wait(1.0, retry_after=10.0, uniform=lambda a, b: a)[0] == 10.0
    assert next_wait(1.0, retry_after=10.0, uniform=lambda a, b: b)[0] == 12.0


# --- properties: must hold for every input, not just the listed cases ---------------------

from hypothesis import given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

delays = st.floats(min_value=0.0, max_value=60.0, allow_nan=False)
draws = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)  # where uniform lands in its range


def at(fraction):
    """A deterministic stand-in for random.uniform: the point `fraction` of the way from a to b."""
    return lambda a, b: a + (b - a) * fraction


@given(delays, draws)
def test_next_wait_stays_within_the_jitter_ceiling(delay, fraction):
    wait, nxt = next_wait(delay, uniform=at(fraction))
    assert 0.0 <= wait <= delay
    assert nxt == min(delay * 2, 60.0) and nxt <= 60.0


@given(delays, st.floats(min_value=0.0, max_value=3600.0, allow_nan=False), draws)
def test_next_wait_never_undercuts_a_server_given_wait(delay, retry_after, fraction):
    wait, _ = next_wait(delay, retry_after, uniform=at(fraction))
    assert retry_after <= wait <= retry_after * 1.2 + 1e-9


@pytest.mark.internals
@given(
    budget=st.one_of(
        st.integers(min_value=0, max_value=100_000_000).map(lambda ms: ms / 1000.0),
        st.just(math.inf),
    ),
    steps=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=50_000).map(lambda ms: ms / 1000.0),  # send_dt
            st.integers(min_value=0, max_value=500_000).map(lambda ms: ms / 1000.0),  # gate_dt
            st.sampled_from(["ok", "500", "400", "429_none", "429_ra", "429_inf"]),
            st.integers(min_value=0, max_value=200_000_000).map(lambda ms: ms / 1000.0),  # ra_s
            st.integers(min_value=0, max_value=1000).map(lambda k: k / 1000.0),  # uniform fraction
        ),
        min_size=5,
        max_size=5,
    ),
)
def test_call_endpoint_never_sleeps_without_buying_a_retry(budget, steps):
    """Under any finite or infinite budget, every backoff sleep must be strictly shorter than the
    remaining budget (no dead sleeps that burn out the budget only to exit without retrying),
    and no sleep is ever negative or infinite."""
    import types

    now = 10.0
    t0_est = now
    sleeps: list[tuple[float, float]] = []  # (sleep_s, remaining_budget_before_sleep)
    idx = 0
    orig_next_wait = transport.next_wait

    async def fake_sleep(seconds: float) -> None:
        nonlocal now, idx
        sleeps.append((seconds, budget - (now - t0_est)))
        now += seconds
        idx += 1

    def fake_next_wait(delay: float, retry_after: float | None = None, uniform=None):
        frac = steps[idx][4]
        return orig_next_wait(delay, retry_after, uniform=at(frac))

    class _FakeBreaker(Breaker):
        async def _acquire(self):
            nonlocal now, t0_est
            g0 = now
            now += steps[idx][1]
            t0_est += now - g0
            return await super()._acquire()

        async def sleep(self, seconds: float) -> None:
            await fake_sleep(seconds)

    class _FakeClient:
        timeouts = Timeouts()
        posts = 0

        async def post(self, url, form=None, json=None, timeouts="absent", headers=None):
            nonlocal now
            self.posts += 1
            send_dt, _, kind, ra_s, _ = steps[idx]
            now += send_dt
            if kind == "ok":
                return _Ok(200)
            if kind == "500":
                return _Resp(500)
            if kind == "400":
                return _Resp(400)
            if kind == "429_none":
                return _Resp(429)
            if kind == "429_inf":
                return _Resp(429, {"retry-after": "9" * 400})
            return _Resp(429, {"retry-after": f"{ra_s:.6f}"})

    client = _FakeClient()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))
        mp.setattr(transport, "next_wait", fake_next_wait)
        asyncio.run(
            call_endpoint(
                cast(HttpClient, client),
                "http://x",
                make_json_request("/chat/completions", {}),
                _FakeBreaker(),
                _Observed(),
                budget_s=budget,
            )
        )

    assert 1 <= client.posts <= 5
    assert all(math.isfinite(s) and 0.0 <= s < rem for s, rem in sleeps)
    # Every sleep buys another attempt, except at exact float64 ULP non-associativity boundaries.
    if len(sleeps) > client.posts - 1:
        last_s, last_rem = sleeps[-1]
        assert len(sleeps) == client.posts and (last_rem - last_s) <= 64 * math.ulp(max(1.0, now))


@given(
    st.integers(min_value=300, max_value=599),
    st.one_of(st.none(), st.text(max_size=8)),
    st.text(max_size=2000),
)
def test_classify_rules_hold_for_every_status(status, retry_after, text):
    out = classify(status, retry_after, text)
    poison = (status < 500 and status not in (408, 429)) or status in (501, 505)
    assert out.retry is not poison  # 3xx/4xx (except 408/429) and 501/505 never retry
    assert out.breaker_fail is ((status >= 500 and status not in (501, 505)) or status == 408)
    if (status >= 500 and status not in (501, 505)) or status == 408:
        assert out.pressure
    assert str(status) in out.error and len(out.error) <= 400  # the server's text is capped


@pytest.mark.internals
def test_a_retry_cancelled_mid_flight_still_counts():
    """A retry is reported as it starts: cancelled during its POST, it still counts, in the tick
    it started."""
    import saturate.transport as t

    class FailThenHang:
        timeouts = Timeouts()

        def __init__(self):
            self.posts = 0
            self.second_started = asyncio.Event()

        async def post(self, url, **kwargs):
            self.posts += 1
            if self.posts == 1:
                return _Resp(503)
            self.second_started.set()
            await asyncio.Event().wait()  # never answers

    async def go():
        client, observed = FailThenHang(), _Observed()
        request = make_json_request("/chat/completions", {})
        task = asyncio.ensure_future(
            call_endpoint(cast(HttpClient, client), "http://x", request, Breaker(), observed, budget_s=30.0)
        )
        await asyncio.wait_for(client.second_started.wait(), 5.0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return observed

    t_backoff = t.BACKOFF_BASE_S
    t.BACKOFF_BASE_S = 0.01
    try:
        observed = asyncio.run(go())
    finally:
        t.BACKOFF_BASE_S = t_backoff
    assert sum(a.retry for a in observed) == 1


@pytest.mark.internals
def test_a_success_with_malformed_usage_still_counts_and_resets_the_breaker():
    """A 200 whose usage holds null counts: the row's result is fine, the attempt is a success
    and the breaker resets; the malformed count is taken as 0."""

    class MalformedUsage(_Resp):
        def json(self):
            return {"choices": [], "usage": {"prompt_tokens": None, "completion_tokens": 1}}

    breaker = Breaker()
    for _ in range(3):
        breaker.fail()
    observed = _Observed()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, _Client(MalformedUsage(200))),
            "http://x",
            make_json_request("/chat/completions", {}),
            breaker,
            observed,
        )
    )
    assert fail is None and resp is not None and resp.body["usage"]["prompt_tokens"] is None
    assert breaker.consecutive == 0
    assert [(a.ok, a.tokens) for a in observed] == [(True, 1)]


@pytest.mark.internals
@pytest.mark.parametrize(
    "value, expected",
    [
        (7, 7),
        (3.0, 3),
        (2.6, 2),
        (-5, 0),
        (None, 0),
        (True, 0),
        ("7", 0),
        (float("nan"), 0),
        (float("inf"), 0),
    ],
)
def test_a_token_count_is_a_non_negative_int_or_zero(value, expected):
    assert transport.usage_tokens({"usage": {"prompt_tokens": value}}) == (expected, 0)
    assert transport.usage_tokens({"usage": {"input_tokens": value}}) == (expected, 0)


@pytest.mark.internals
@pytest.mark.parametrize(
    "usage, expected",
    [
        ({"input_tokens": 120, "output_tokens": 8}, (120, 8)),
        ({"input_tokens": 120}, (120, 0)),
        ({"output_tokens": 8}, (0, 8)),
        # prompt/completion take precedence over input/output, including an explicit 0
        ({"prompt_tokens": 50, "completion_tokens": 10, "input_tokens": 999, "output_tokens": 999}, (50, 10)),
        ({"prompt_tokens": 0, "completion_tokens": 0, "input_tokens": 999, "output_tokens": 999}, (0, 0)),
        # null primary fields fall back to input/output
        ({"prompt_tokens": None, "completion_tokens": None, "input_tokens": 42, "output_tokens": 7}, (42, 7)),
        # malformed primary values stay 0 instead of silently pulling from fallback
        ({"prompt_tokens": "bad", "input_tokens": 42}, (0, 0)),
    ],
)
def test_usage_tokens_accepts_input_and_output_tokens(usage, expected):
    assert transport.usage_tokens({"usage": usage}) == expected


@pytest.mark.parametrize("fail_status", [500, 429])
def test_path_multipart_replays_full_bytes_on_retry_and_closes_fds(tmp_path, monkeypatch, fail_status):
    """A Path upload replays full bytes cleanly after HTTP 500/429 and closes its FD after
    every attempt (including failed attempts and task cancellation)."""
    import builtins
    import io

    from saturate.http import HttpClient
    from saturate.transport import make_multipart_request

    payload = b"WAVE-FULL-CONTENT-" * 200
    clip = tmp_path / "audio.wav"
    clip.write_bytes(payload)

    opened: list[io.BufferedReader] = []
    real_open = builtins.open

    def tracking_open(file, mode="r", *a, **kw):
        f = real_open(file, mode, *a, **kw)
        if str(file) == str(clip):
            opened.append(f)
        return f

    monkeypatch.setattr(builtins, "open", tracking_open)
    monkeypatch.setattr(transport, "next_wait", lambda delay, ra=None: (0.0, delay * 2))

    received: list[bytes] = []
    attempt_num = 0

    async def handle(reader, writer):
        nonlocal attempt_num
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next(
                (
                    int(line.split(b":")[1])
                    for line in head.split(b"\r\n")
                    if line.lower().startswith(b"content-length:")
                ),
                0,
            )
            body = await reader.readexactly(length)
            received.append(body)
            attempt_num += 1
            if attempt_num == 1:
                hdr = f"HTTP/1.1 {fail_status} Fail\r\nContent-Length: 4\r\n\r\nfail".encode()
                writer.write(hdr)
            else:
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b'Content-Length: 14\r\n\r\n{"text": "ok"}'
                )
            await writer.drain()
        finally:
            writer.close()

    async def run_retry():
        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server, HttpClient() as client:
            req = make_multipart_request(
                "/audio/transcriptions",
                {"model": "whisper"},
                {"file": ("audio.wav", clip, "audio/wav")},
            )
            return await call_endpoint(
                client,
                f"http://127.0.0.1:{port}",
                req,
                Breaker(),
                lambda _a: None,
            )

    resp, fail = asyncio.run(run_retry())
    assert fail is None and resp is not None and resp.body == {"text": "ok"}
    assert len(received) == 2
    assert all(payload in body for body in received)
    assert len(opened) == 2 and all(f.closed for f in opened)

    # Task cancellation mid-request also closes the opened file handle deterministically.
    opened.clear()
    started = asyncio.Event()

    async def hang_handle(reader, writer):
        started.set()
        try:
            await asyncio.sleep(10)
        finally:
            writer.close()

    async def run_cancel():
        server = await asyncio.start_server(hang_handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server, HttpClient() as client:
            req = make_multipart_request("/audio/transcriptions", None, {"file": clip})
            task = asyncio.create_task(transport._send(client, f"http://127.0.0.1:{port}/upload", req))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run_cancel())
    assert len(opened) == 1 and opened[0].closed


def test_missing_path_multipart_fails_as_row_error_without_tripping_breaker(tmp_path):
    """Missing local Paths (even > Breaker.threshold) fail cleanly as non-retryable
    client: FileNotFoundError row errors in pump() without retrying or tripping the breaker."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from saturate import Fixed, ParquetSink, make_multipart_request, pump, read_errors

    class _MultipartHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MultipartHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        good = tmp_path / "good.wav"
        good.write_bytes(b"RIFF")
        out = tmp_path / "out"
        rows = [{"id": "ok", "path": good}] + [
            {"id": f"gone-{i}", "path": tmp_path / f"missing-{i}.wav"} for i in range(10)
        ]

        stats = pump(
            rows,
            lambda r: make_multipart_request(
                "/audio/transcriptions", {"model": "m"}, {"file": ("a.wav", r["path"], "audio/wav")}
            ),
            lambda r, body: {"ok": bool(body["ok"])},
            endpoint=f"http://127.0.0.1:{port}/v1",
            output=ParquetSink(out, {"ok": bool}),
            window=Fixed(2),
            id_key="id",
            fail_fast=0,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert (stats.rows_processed, stats.rows_failed) == (1, 10)
    assert stats.breaker_opens == 0
    assert stats.retries == 0
    assert stats.error_counts == {"client: FileNotFoundError": 10}
    errs = dict(read_errors(out))
    assert len(errs) == 10 and all("client: FileNotFoundError" in msg for msg in errs.values())


@pytest.mark.parametrize("err_no", ["EMFILE", "ENFILE"])
def test_local_path_multipart_emfile_enfile_aborts_fatal_with_zero_persisted_errors(
    tmp_path, monkeypatch, err_no
):
    """P1 #4: OSError(EMFILE/ENFILE) opening a local Path multipart upload aborts the run with
    FatalTransportError and persists 0 error for that ID so an ordinary resume retries it."""
    import builtins
    import errno
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from saturate import (
        FatalTransportError,
        Fixed,
        ParquetSink,
        make_multipart_request,
        pump,
        read_errors,
        read_output,
    )

    class _MultipartHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MultipartHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        p1 = tmp_path / "p1.wav"
        p2 = tmp_path / "p2.wav"
        p1.write_bytes(b"RIFF1")
        p2.write_bytes(b"RIFF2")
        out = tmp_path / "out"
        rows = [{"id": "r1", "path": p1}, {"id": "r2", "path": p2}]

        real_open = builtins.open
        fail_r2 = {"on": True}
        code = getattr(errno, err_no)

        def flaky_open(file, *args, **kwargs):
            if fail_r2["on"] and str(file) == str(p2):
                raise OSError(code, "Too many open files", str(file))
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", flaky_open)
        with pytest.raises(FatalTransportError, match="out of file descriptors"):
            pump(
                rows,
                lambda r: make_multipart_request(
                    "/audio/transcriptions", {"model": "m"}, {"file": ("a.wav", r["path"], "audio/wav")}
                ),
                lambda r, body: {"ok": bool(body["ok"])},
                endpoint=f"http://127.0.0.1:{port}/v1",
                output=ParquetSink(out, {"ok": bool}, flush_every=1),
                window=Fixed(1),
                id_key="id",
                fail_fast=0,
            )

        assert dict(read_output(out)) == {"r1": {"ok": True}}
        assert list(read_errors(out, unresolved_only=False)) == []

        # Ordinary resume (without retry_errors=True) retries r2 cleanly!
        fail_r2["on"] = False
        stats = pump(
            rows,
            lambda r: make_multipart_request(
                "/audio/transcriptions", {"model": "m"}, {"file": ("a.wav", r["path"], "audio/wav")}
            ),
            lambda r, body: {"ok": bool(body["ok"])},
            endpoint=f"http://127.0.0.1:{port}/v1",
            output=ParquetSink(out, {"ok": bool}, flush_every=1),
            window=Fixed(1),
            id_key="id",
        )
        assert (stats.rows_done_prior, stats.rows_processed, stats.rows_failed) == (1, 1, 0)
        assert dict(read_output(out)) == {"r1": {"ok": True}, "r2": {"ok": True}}
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.internals
def test_closed_circuit_local_retry_budget_expiry_does_not_fire_pressure_or_breaker(monkeypatch):
    """When a paced 429 Retry-After consumes most of a row's local retry_budget_s and the resend
    hits our own remaining local budget cap (shorter than client.timeouts), the timeout must fail
    the row cleanly as TimeoutError without emitting server pressure or incrementing the breaker."""
    from saturate.http import TimedOut

    monkeypatch.setattr(transport, "next_wait", lambda delay, ra=None, uniform=None: (ra or 0.0, delay * 2))

    class PacedThenSlow:
        timeouts = Timeouts(read=30.0, connect=30.0, pool=30.0, write=30.0)

        def __init__(self, mode: str) -> None:
            self.calls = 0
            self.mode = mode

        async def post(self, url, form=None, json=None, timeouts=None, headers=None):
            self.calls += 1
            if self.calls == 1:
                return _Resp(429, {"retry-after": "0.18"})
            if self.mode == "outer_cap":
                await asyncio.sleep(2.0)  # tripped by _send()'s outer asyncio.timeout (~0.02s)
                return _Ok(200)
            # aiohttp capped TimedOut firing at remaining < min_phase
            raise TimedOut("POST timed out (TimeoutError)")

    for mode in ("outer_cap", "aiohttp_capped_timedout"):
        breaker = Breaker()
        observed = _Observed()
        resp, fail = asyncio.run(
            call_endpoint(
                cast(HttpClient, PacedThenSlow(mode)),
                "http://x",
                make_json_request("/chat/completions", {}),
                breaker,
                observed,
                budget_s=0.22,
            )
        )
        assert resp is None and fail is not None
        assert fail.kind == ("transport: TimeoutError" if mode == "outer_cap" else "transport: TimedOut")
        assert observed.pressure == 0, (mode, observed)
        assert breaker.consecutive == 0, (mode, breaker.consecutive)


@pytest.mark.internals
def test_closed_circuit_genuine_short_phase_timeout_still_fires_pressure_and_breaker(monkeypatch):
    """Negative test: when a genuine connect/pool TimedOut (30 s) fires while remaining budget
    (30.5 s) is still >= min_phase (30 s), it is NOT a local budget cap and MUST still report
    pressure and increment the circuit breaker."""
    from saturate.http import TimedOut

    monkeypatch.setattr(transport, "next_wait", lambda delay, ra=None, uniform=None: (0.0, delay * 2))

    class PacedThenPoolTimeout:
        timeouts = Timeouts(read=1800.0, connect=30.0, pool=30.0, write=30.0)

        def __init__(self) -> None:
            self.calls = 0

        async def post(self, url, form=None, json=None, timeouts=None, headers=None):
            self.calls += 1
            if self.calls == 1:
                return _Resp(429, {"retry-after": "0.01"})
            raise TimedOut("POST timed out (ConnectionTimeoutError)")

    breaker = Breaker()
    observed = _Observed()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, PacedThenPoolTimeout()),
            "http://x",
            make_json_request("/chat/completions", {}),
            breaker,
            observed,
            budget_s=30.5,
        )
    )
    assert resp is None and fail is not None and fail.kind == "transport: TimedOut"
    assert observed.pressure == 1
    assert breaker.consecutive >= 1


@pytest.mark.internals
def test_half_open_retry_capped_timedout_does_not_blame_server(monkeypatch):
    """Closed attempt 1 gets a paced 429 eating most of budget; breaker opens before attempt 2;
    attempt 2 runs as a half-open probe capped to remaining < min_phase and raises aiohttp
    TimedOut -> exits cleanly without calling slot.failed() or pushing back next_probe_at."""
    from saturate.http import TimedOut

    monkeypatch.setattr(transport, "next_wait", lambda delay, ra=None, uniform=None: (0.05, delay * 2))
    breaker = Breaker(threshold=1, probe_interval=60.0, max_open_s=600.0)

    class TripBetweenAttempts:
        timeouts = Timeouts(read=30.0, connect=30.0, pool=30.0, write=30.0)

        def __init__(self) -> None:
            self.calls = 0

        async def post(self, url, form=None, json=None, timeouts=None, headers=None):
            self.calls += 1
            if self.calls == 1:
                return _Resp(429, {"retry-after": "0.05"})
            raise TimedOut("POST timed out (TimeoutError)")

    orig_sleep = breaker.sleep

    async def sleep_and_trip(seconds: float) -> None:
        await orig_sleep(seconds)
        breaker.probe_interval = 0.0
        breaker.fail()
        breaker.probe_interval = 60.0

    monkeypatch.setattr(breaker, "sleep", sleep_and_trip)
    observed = _Observed()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, TripBetweenAttempts()),
            "http://x",
            make_json_request("/chat/completions", {}),
            breaker,
            observed,
            budget_s=0.10,
        )
    )
    assert resp is None and fail is not None and fail.kind == "transport: TimedOut"
    assert breaker.is_open
    # If slot.failed() had been wrongly called, _next_probe_at would be ~now + 60s.
    assert breaker._next_probe_at <= time.monotonic() + 1.0
    assert observed.pressure == 0


@pytest.mark.internals
def test_real_httpclient_mid_budget_capped_read_timeout_is_local(monkeypatch):
    """Real HttpClient (aiohttp) loopback check: when remaining (0.25 s) sits strictly between
    min_phase (connect/pool/write=0.1 s) and read (10 s), a slow server reply hitting our own
    remaining cap — whether aiohttp's capped sock_read (TimedOut) or _send()'s outer cm
    (_LocalCapExpired) fires first — must NOT report server pressure, increment breaker, or
    spin-loop on a half-open probe."""
    import socket

    import aiohttp.web

    monkeypatch.setattr(transport, "next_wait", lambda delay, ra=None, uniform=None: (ra or 0.01, delay * 2))

    async def run_case(half_open: bool) -> None:
        calls = 0

        async def handler(request: aiohttp.web.Request) -> aiohttp.web.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                if half_open:
                    return aiohttp.web.Response(status=503, text="down")
                return aiohttp.web.Response(status=429, headers={"Retry-After": "0.02"}, text="quota")
            await asyncio.sleep(2.0)  # exceeds remaining (~0.25s) while well under read (10s)
            return aiohttp.web.json_response({"ok": True})

        app = aiohttp.web.Application()
        app.router.add_post("/v1/chat", handler)
        runner = aiohttp.web.AppRunner(app)
        await runner.setup()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(64)
        port = sock.getsockname()[1]
        site = aiohttp.web.SockSite(runner, sock)
        await site.start()
        try:
            breaker = Breaker(threshold=1 if half_open else 8, probe_interval=60.0, max_open_s=600.0)
            if half_open:
                orig_sleep = breaker.sleep

                async def allow_immediate_probe(seconds: float) -> None:
                    await orig_sleep(seconds)
                    breaker._next_probe_at = 0.0

                monkeypatch.setattr(breaker, "sleep", allow_immediate_probe)
            observed = _Observed()
            async with HttpClient(
                timeouts=Timeouts(read=10.0, connect=0.1, pool=0.1, write=0.1), proxy=False
            ) as client:
                resp, fail = await call_endpoint(
                    client,
                    f"http://127.0.0.1:{port}",
                    make_json_request("/v1/chat", {"x": 1}),
                    breaker,
                    observed,
                    budget_s=0.28,
                )
            assert resp is None and fail is not None
            assert fail.kind in ("transport: TimeoutError", "transport: TimedOut"), fail
            assert calls == 2, f"expected 2 wire calls (no spin-loop), got {calls}"
            if half_open:
                assert breaker.is_open
                assert not breaker._probe_lock.locked()
                assert breaker._next_probe_at <= time.monotonic() + 1.0
                assert observed.pressure == 1  # only the initial 503, never the local-cap probe timeout
            else:
                assert observed.pressure == 0
                assert breaker.consecutive == 0
        finally:
            await runner.cleanup()

    asyncio.run(run_case(half_open=False))
    asyncio.run(run_case(half_open=True))


@pytest.mark.internals
def test_mid_budget_timedout_at_elapsed_cap_vs_early_connect_timeout(monkeypatch):
    """Deterministic check for remaining between min_phase (30 s) and read (1800 s):
    TimedOut after elapsed >= local_cap_s (when aiohttp's capped sock_read races ahead of cm)
    is a local cap (0 pressure / 0 breaker), while TimedOut at elapsed < local_cap_s (e.g.
    connect=30 s) still reports pressure & breaker."""
    from types import SimpleNamespace

    from saturate.http import TimedOut

    monkeypatch.setattr(transport, "next_wait", lambda delay, ra=None, uniform=None: (0.01, delay * 2))
    now = 100.0
    monkeypatch.setattr(transport, "time", SimpleNamespace(monotonic=lambda: now, time=time.time))

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    class MidBudgetClient:
        timeouts = Timeouts(read=1800.0, connect=30.0, pool=30.0, write=30.0)

        def __init__(self, advance_s: float) -> None:
            self.calls = 0
            self.advance_s = advance_s

        async def post(self, url, form=None, json=None, timeouts=None, headers=None):
            nonlocal now
            self.calls += 1
            if self.calls == 1:
                return _Resp(429, {"retry-after": "0.01"})
            now += self.advance_s
            raise TimedOut("POST timed out (SocketTimeoutError)")

    # Hit capped sock_read after 100s elapsed >= remaining (99.99s): local cap -> no blame.
    b_local = Breaker()
    monkeypatch.setattr(b_local, "sleep", fake_sleep)
    obs_local = _Observed()
    c_local = MidBudgetClient(advance_s=100.0)
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, c_local),
            "http://x",
            make_json_request("/chat/completions", {}),
            b_local,
            obs_local,
            budget_s=100.0,
        )
    )
    assert resp is None and fail is not None and fail.kind == "transport: TimedOut"
    assert c_local.calls == 2 and obs_local.pressure == 0 and b_local.consecutive == 0

    # Hit connect/pool timeout after 30s elapsed < remaining (99.99s): genuine timeout -> blame.
    b_real = Breaker()
    monkeypatch.setattr(b_real, "sleep", fake_sleep)
    obs_real = _Observed()
    c_real = MidBudgetClient(advance_s=30.0)
    resp2, fail2 = asyncio.run(
        call_endpoint(
            cast(HttpClient, c_real),
            "http://x",
            make_json_request("/chat/completions", {}),
            b_real,
            obs_real,
            budget_s=100.0,
        )
    )
    assert resp2 is None and fail2 is not None and fail2.kind == "transport: TimedOut"
    assert c_real.calls >= 2 and obs_real.pressure == 1 and b_real.consecutive >= 1
