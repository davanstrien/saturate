"""Route-agnostic half-open circuit breaker invariants, deterministic race-condition
regressions, non-chat/binary/one-shot-multipart recovery, and virtual-clock Hypothesis
stateful verification."""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

import saturate.core
import saturate.engine as engine
import saturate.transport as transport
from saturate import (
    AdaptiveClient,
    FatalTransportError,
    FileSink,
    Fixed,
    Response,
    ResponseParser,
    make_json_request,
    make_multipart_request,
    pump,
)
from saturate.http import HttpClient, Reply, Timeouts
from saturate.transport import Breaker, Permit, ResponseMode, _read, call_endpoint

# --- Boundary, constructor, and status-classification invariants ------------------------------


def test_breaker_constructor_validation_and_transport_has_no_openai_probe():
    with pytest.raises(ValueError, match="threshold"):
        Breaker(threshold=0)
    with pytest.raises(ValueError, match="threshold"):
        Breaker(threshold=cast(Any, True))
    with pytest.raises(ValueError, match="probe_interval"):
        Breaker(probe_interval=-0.1)
    with pytest.raises(ValueError, match="probe_interval"):
        Breaker(probe_interval=float("nan"))
    with pytest.raises(ValueError, match="max_open_s"):
        Breaker(max_open_s=-1.0)
    with pytest.raises(ValueError, match="max_open_s"):
        Breaker(max_open_s=float("nan"))

    # Infinite max_open_s and zero probe_interval are accepted.
    b = Breaker(threshold=1, probe_interval=0.0, max_open_s=math.inf)
    assert not b.is_open and not b.dead

    # probe_body & PROBE_HEADERS now live exclusively in engine.py; transport.py has zero chat probes.
    assert engine.PROBE_HEADERS == {"x-saturate-probe": "breaker"}
    assert engine.probe_body("m")["max_tokens"] == 1
    src = Path(transport.__file__).read_text(encoding="utf-8")
    for forbidden in ("probe_body", "PROBE_HEADERS", "PROBE_TIMEOUT_S", "readiness-probe", "max_tokens"):
        assert forbidden not in src


@pytest.mark.internals
@example(status=101, body=b'{"ok": true}', ra=None, mode="json")
@example(status=204, body=b"", ra=None, mode="bytes")
@example(status=408, body=b"timeout", ra=None, mode="json")
@example(status=422, body=b"bad", ra=None, mode="text")
@example(status=600, body=b'{"ok": true}', ra=None, mode="json")
@given(
    status=st.integers(min_value=0, max_value=999),
    body=st.sampled_from([b'{"ok": true}', b"[1, 2]", b"null", b"", b"<html>proxy</html>", b"RIFF"]),
    ra=st.one_of(st.none(), st.just("5"), st.just("bad")),
    mode=st.sampled_from(["json", "text", "bytes"]),
)
def test_half_open_recovery_rule_consistent_across_all_statuses_and_modes(
    status: int, body: bytes, ra: str | None, mode: ResponseMode
):
    """A half-open trial closes the circuit iff `_read(reply, mode)` produces a Response or a
    non-breaker-failing Outcome (so 4xx/429/content-type mismatch closes; 408/5xx/unreadable 2xx
    keeps the circuit open)."""
    headers = {} if ra is None else {"retry-after": ra}
    res = _read(Reply(status, headers, body), mode)
    recovers = isinstance(res, Response) or not res.breaker_fail
    if 300 <= status < 500 and status != 408:
        assert recovers is True
    elif status >= 500 or status == 408:
        assert recovers is False


# --- 12 Deterministic Race-Condition Regression Tests -----------------------------------------


async def _settle(turns: int = 12) -> None:
    for _ in range(turns):
        await asyncio.sleep(0)


@pytest.mark.internals
def test_race_01_rapid_close_then_reopen_before_waiters_resume_never_strands(monkeypatch):
    """Race 1: W1 & W2 are woken when epoch 1 closes; BEFORE either resumes on the event loop,
    new failures trip epoch 2. Neither waiter may be stranded outside `_waiters`."""
    now = 0.0
    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))

    async def go():
        b = Breaker(threshold=1, probe_interval=10.0, max_open_s=30.0)
        b.fail()  # epoch 1 open
        t1 = await b.acquire()
        assert t1.is_trial and t1.epoch == 1

        w1 = asyncio.create_task(b.acquire())
        w2 = asyncio.create_task(b.acquire())
        await _settle()
        assert len(b._waiters) == 2

        # Close epoch 1 (wakes w1 & w2) and IMMEDIATELY trip epoch 2 before w1/w2 resume.
        b.record_success(t1)
        assert not b.is_open
        b.fail()
        assert b.is_open and b._epoch == 2 and b.opens == 2

        # Let w1 & w2 resume: w1 must claim epoch 2 trial; w2 must stay queued in _waiters.
        await _settle()
        assert w1.done() and not w2.done()
        t2 = await w1
        assert t2.is_trial and t2.epoch == 2
        assert len(b._waiters) == 1

        # Close epoch 2: w2 must wake cleanly and NOT be stranded.
        b.record_success(t2)
        p2 = await asyncio.wait_for(w2, timeout=1.0)
        assert not p2.is_trial and p2.epoch == 2
        assert len(b._waiters) == 0

    asyncio.run(go())


@pytest.mark.internals
def test_race_02_woken_head_cancelled_before_resuming_hands_off_to_next_waiter(monkeypatch):
    """Race 2: active trial fails/cancels -> wakes head W1; ON THE SAME TICK before W1 resumes,
    W1 is cancelled. W1's finally MUST wake W2 so W2 claims the trial without deadlocking."""
    now = 0.0
    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))

    async def go():
        b = Breaker(threshold=1, probe_interval=0.0, max_open_s=30.0)
        b.fail()
        t1 = await b.acquire()
        w1 = asyncio.create_task(b.acquire())
        w2 = asyncio.create_task(b.acquire())
        await _settle()
        assert len(b._waiters) == 2

        # Cancel active trial -> wakes w1; cancel w1 BEFORE w1 gets a turn to run.
        b.cancel_trial(t1)
        w1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await w1

        # w2 must be handed the trial lease immediately.
        t2 = await asyncio.wait_for(w2, timeout=1.0)
        assert t2.is_trial and t2.epoch == 1
        assert b.opens == 1
        b.record_success(t2)

    asyncio.run(go())


@pytest.mark.internals
def test_race_03_failed_trial_reentering_before_woken_head_preserves_fifo_order(monkeypatch):
    """Race 3: W1 fails its trial (waking head W2) and immediately re-enters acquire() BEFORE W2
    resumes. W1 must queue behind W2 & W3, preserving strict FIFO trial order W2 -> W3 -> W1."""
    now = 0.0
    orig_sleep = asyncio.sleep
    sleeps: list[tuple[float, asyncio.Future[None]]] = []

    async def fake_sleep(seconds: float) -> None:
        if seconds <= 0:
            await orig_sleep(0)
            return
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        sleeps.append((seconds, fut))
        await fut

    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))
    monkeypatch.setattr(transport.asyncio, "sleep", fake_sleep)

    async def go():
        nonlocal now
        b = Breaker(threshold=1, probe_interval=5.0, max_open_s=60.0)
        b.fail()
        order: list[str] = []

        t1 = await b.acquire()
        order.append("w1")
        w2 = asyncio.create_task(b.acquire())
        w3 = asyncio.create_task(b.acquire())
        for _ in range(10):
            await orig_sleep(0)

        # w1 fails trial (wakes w2) and IMMEDIATELY re-enters acquire() before w2 runs!
        b.record_failure(t1)
        w1_again = asyncio.create_task(b.acquire())
        for _ in range(10):
            await orig_sleep(0)
        assert not w2.done() and not w3.done() and not w1_again.done()

        # Advance 5s -> w2 (NOT w1!) must claim trial #2.
        now += 5.0
        for _, f in sleeps:
            if not f.done():
                f.set_result(None)
        sleeps.clear()
        for _ in range(10):
            await orig_sleep(0)
        assert w2.done() and not w3.done() and not w1_again.done()
        t2 = await w2
        order.append("w2")

        # w2 fails -> advance 5s -> w3 must claim trial #3.
        b.record_failure(t2)
        for _ in range(10):
            await orig_sleep(0)
        now += 5.0
        for _, f in sleeps:
            if not f.done():
                f.set_result(None)
        sleeps.clear()
        for _ in range(10):
            await orig_sleep(0)
        assert w3.done() and not w1_again.done()
        t3 = await w3
        order.append("w3")

        # w3 fails -> advance 5s -> w1_again finally claims trial #4.
        b.record_failure(t3)
        for _ in range(10):
            await orig_sleep(0)
        now += 5.0
        for _, f in sleeps:
            if not f.done():
                f.set_result(None)
        sleeps.clear()
        for _ in range(10):
            await orig_sleep(0)
        assert w1_again.done()
        t4 = await w1_again
        order.append("w1_again")
        assert order == ["w1", "w2", "w3", "w1_again"]
        b.record_success(t4)

    asyncio.run(go())


@pytest.mark.internals
def test_race_04_cancelling_head_waiter_during_active_trial_transfers_deadline_timer(monkeypatch):
    """Race 4: while a trial is active, cancelling head waiter W2 wakes W3 so W3 installs its
    own deadline timer and expires the breaker on time even if the trial itself never returns."""
    now = 0.0
    orig_sleep = asyncio.sleep
    sleeps: list[tuple[float, asyncio.Future[None]]] = []

    async def fake_sleep(seconds: float) -> None:
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        sleeps.append((seconds, fut))
        await fut

    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))
    monkeypatch.setattr(transport.asyncio, "sleep", fake_sleep)

    async def go():
        nonlocal now
        b = Breaker(threshold=1, probe_interval=10.0, max_open_s=20.0)
        b.fail()
        _hanging_trial = await b.acquire()
        w2 = asyncio.create_task(b.acquire())
        w3 = asyncio.create_task(b.acquire())
        for _ in range(10):
            await orig_sleep(0)
        assert len(sleeps) == 1  # w2 holds the sole deadline timer

        # Advance 5s and cancel head w2: w3 MUST wake and install a 15s deadline timer.
        now = 5.0
        w2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await w2
        for _ in range(10):
            await orig_sleep(0)
        active = [(s, f) for s, f in sleeps if not f.done()]
        assert len(active) == 1 and active[0][0] == pytest.approx(15.0)

        # Fire w3's timer at deadline -> breaker dies and w3 raises FatalTransportError.
        now = 20.0
        active[0][1].set_result(None)
        with pytest.raises(FatalTransportError):
            await w3
        assert b.dead and not b.is_open

    asyncio.run(go())


@pytest.mark.internals
def test_race_05_stale_pre_outage_permits_ignored_while_open_and_after_recovery():
    """Race 5: permits issued in epoch 0 before an outage are ignored both while epoch 1 is open
    AND after epoch 1 recovers into a closed circuit."""

    async def go():
        b = Breaker(threshold=2, probe_interval=0.01, max_open_s=10.0)
        stale_a = await b.acquire()
        stale_b = await b.acquire()
        stale_c = await b.acquire()
        stale_d = await b.acquire()
        assert stale_a.epoch == 0 and not stale_a.is_trial

        # Trip into epoch 1.
        b.record_failure(await b.acquire())
        b.record_failure(await b.acquire())
        assert b.is_open and b._epoch == 1 and b.opens == 1

        trial = await b.acquire()
        assert trial.is_trial and trial.epoch == 1

        # Stale epoch-0 success & failure during OPEN epoch 1 are completely ignored.
        b.record_success(stale_a)
        assert b.is_open and b._trial_active
        b.record_failure(stale_b)
        assert b.is_open and b._trial_active and b.opens == 1

        # Close epoch 1 via the real trial, then record 1 fresh epoch-1 failure.
        b.record_success(trial)
        assert not b.is_open and b.consecutive == 0
        b.record_failure(await b.acquire())
        assert b.consecutive == 1 and not b.is_open

        # Stale epoch-0 success MUST NOT wipe epoch-1's consecutive=1;
        # stale epoch-0 failure MUST NOT trip epoch 2!
        b.record_success(stale_c)
        assert b.consecutive == 1 and not b.is_open
        b.record_failure(stale_d)
        assert b.consecutive == 1 and not b.is_open and b.opens == 1

    asyncio.run(go())


@pytest.mark.internals
def test_race_06_trial_cancel_preserves_shared_deadline_and_opens_count(monkeypatch):
    """Race 6: cancelling a trial at t=6s hands off to waiter 2 under the SAME epoch, SAME
    opens=1, and SAME deadline=10s (expires after 4s more, never resetting to 16s)."""
    now = 0.0
    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))

    async def go():
        nonlocal now
        b = Breaker(threshold=1, probe_interval=0.0, max_open_s=10.0)
        b.fail()  # deadline = 10.0
        t1 = await b.acquire()
        assert t1.deadline == 10.0 and b.opens == 1

        w2 = asyncio.create_task(b.acquire())
        await _settle()

        now = 6.0
        b.cancel_trial(t1)
        t2 = await asyncio.wait_for(w2, timeout=1.0)
        assert t2.is_trial and t2.epoch == 1 and t2.deadline == 10.0 and b.opens == 1

        # At t=10.0, failing t2 hits the original deadline and marks breaker dead.
        now = 10.0
        b.record_failure(t2)
        assert b.dead and not b.is_open and b.opens == 1

    asyncio.run(go())


@pytest.mark.internals
def test_race_07_trial_expired_before_send_aborts_without_sending_or_nonpositive_timeout(monkeypatch):
    """Race 7: clock ticks past permit.deadline between acquire() and _send(). call_endpoint()
    must NOT call client.post() or pass <=0 to timeouts.capped(), and must wake waiters dead."""
    now = 0.0

    def ticking() -> float:
        nonlocal now
        val = now
        # Once the breaker is open, jump past deadline right after acquire() returns the permit.
        if breaker._trial_active:
            now = 2.0
        return val

    class _NeverCalledClient:
        timeouts = Timeouts()
        posts = 0

        async def post(self, *args, **kwargs):
            self.posts += 1
            return Reply(200, {}, b"{}")

    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=ticking, time=time.time))
    breaker = Breaker(threshold=1, probe_interval=0.1, max_open_s=1.0)
    breaker.fail()
    client = _NeverCalledClient()

    async def go():
        with pytest.raises(FatalTransportError):
            await call_endpoint(
                cast(HttpClient, client),
                "http://x",
                make_json_request("/r", {}),
                breaker,
                lambda _: None,
            )

    asyncio.run(go())
    assert client.posts == 0
    assert breaker.dead and not breaker.is_open


@pytest.mark.internals
def test_race_08_sticky_death_ignores_late_trial_success(monkeypatch):
    """Race 8: once deadline marks breaker dead, a late 200 from an in-flight trial never revives it."""
    now = 0.0
    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))

    async def go():
        nonlocal now
        b = Breaker(threshold=1, probe_interval=0.1, max_open_s=5.0)
        b.fail()
        trial = await b.acquire()
        now = 6.0
        # Deadline expires externally (e.g. waiter timer fired).
        b._die()
        assert b.dead and not b.is_open

        # Late trial success must NOT revive dead breaker.
        b.record_success(trial)
        assert b.dead and not b.is_open
        with pytest.raises(FatalTransportError):
            await b.acquire()

    asyncio.run(go())


@pytest.mark.internals
def test_race_09_retry_budget_expiry_after_trial_acquire_releases_trial_lease(monkeypatch):
    """Race 9: if a retrying row's own budget expires right after acquire() grants it a trial
    lease, call_endpoint() must release the lease via cancel_trial() so a waiter takes over."""
    now = 0.0
    posts = 0

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    class _Client:
        timeouts = Timeouts()

        async def post(self, url, **kwargs):
            nonlocal posts, now
            posts += 1
            if posts == 1:
                now += 0.99
                return Reply(503, {}, b"down")
            return Reply(200, {}, b'{"ok": true}')

    monkeypatch.setattr(transport.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.001)

    async def go():
        nonlocal now, posts
        b2 = Breaker(threshold=1, probe_interval=0.0, max_open_s=60.0)
        client = cast(HttpClient, _Client())
        trial_reads = [0]

        def monotonic2() -> float:
            nonlocal now
            if b2._trial_active:
                trial_reads[0] += 1
                # Read 1 is `t0 += time.monotonic() - g0`; Read 2 is `rem = left()`.
                # Jump on read 2 so rem <= 0 fires right after acquire() granted the trial lease!
                if trial_reads[0] == 2:
                    now += 10.0
            return now

        monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=monotonic2, time=time.time))
        posts = 0
        resp2, fail2 = await call_endpoint(
            client, "http://x", make_json_request("/r", {}), b2, lambda _: None, budget_s=5.0
        )
        assert resp2 is None and fail2 is not None
        assert trial_reads[0] >= 2
        assert b2.is_open and not b2._trial_active  # lease WAS released, never leaked!

        # A second caller can immediately claim the trial and close b2.
        resp3, fail3 = await call_endpoint(
            client, "http://x", make_json_request("/r", {}), b2, lambda _: None, budget_s=5.0
        )
        assert fail3 is None and resp3 is not None and not b2.is_open

    asyncio.run(go())


@pytest.mark.internals
def test_race_10_one_shot_multipart_trial_recovers_on_200_and_aborts_resumably_on_503(tmp_path):
    """Race 10: a fresh one-shot multipart file handle trials once when open — succeeds on 200
    without double-sending; if it hits 503, releases the trial lease and raises FatalTransportError
    instead of persisting an outage-caused durable error row."""
    f_ok = tmp_path / "ok.wav"
    f_ok.write_bytes(b"RIFF1")
    f_down = tmp_path / "down.wav"
    f_down.write_bytes(b"RIFF2")

    class _Client:
        timeouts = Timeouts()

        def __init__(self, status: int) -> None:
            self.status = status
            self.posts = 0

        async def post(self, url, **kwargs):
            self.posts += 1
            return Reply(self.status, {"content-type": "application/json"}, b'{"text": "hello"}')

    # Subcase A: server is back -> fresh one-shot multipart succeeds in 1 attempt and closes circuit.
    b1 = Breaker(threshold=1, probe_interval=0.01, max_open_s=10.0)
    b1.fail()
    c1 = _Client(200)
    with f_ok.open("rb") as fh:
        req1 = make_multipart_request("/audio/transcriptions", {"model": "w"}, {"file": fh})
        resp, fail = asyncio.run(call_endpoint(cast(HttpClient, c1), "http://x", req1, b1, lambda _: None))
    assert fail is None and resp is not None and resp.body == {"text": "hello"}
    assert c1.posts == 1 and not b1.is_open

    # Subcase B: server still down -> stream consumed, cannot replay -> FatalTransportError & lease freed.
    b2 = Breaker(threshold=1, probe_interval=0.01, max_open_s=10.0)
    b2.fail()
    c2 = _Client(503)
    with f_down.open("rb") as fh:
        req2 = make_multipart_request("/audio/transcriptions", {"model": "w"}, {"file": fh})
        with pytest.raises(FatalTransportError, match="one-shot multipart"):
            asyncio.run(call_endpoint(cast(HttpClient, c2), "http://x", req2, b2, lambda _: None))
    assert c2.posts == 1
    assert b2.is_open and not b2._trial_active and not b2.dead


@pytest.mark.internals
def test_race_11_poison_500_trial_rotates_fifo_to_healthy_waiter(monkeypatch):
    """Race 11: a poison-500 row looping in an open breaker re-queues at the back of `_waiters`
    so a healthy waiting row gets the next trial and closes the circuit instead of starving."""
    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.005)
    sent: list[str] = []

    class _Client:
        timeouts = Timeouts()

        async def post(self, url, json=None, **kwargs):
            tag = (json or {}).get("tag", "")
            sent.append(tag)
            await asyncio.sleep(0)  # yield like real network I/O so waiters queue behind the trial
            if tag == "poison":
                return Reply(500, {}, b"boom")
            return Reply(200, {}, b'{"ok": true}')

    async def go():
        # threshold=6 (> 5 row attempts, like the default threshold=8) so once the healthy row
        # closes the circuit, the single poison row exhausts its 5 retries without re-opening it.
        b = Breaker(threshold=6, probe_interval=0.01, max_open_s=5.0)
        for _ in range(6):
            b.fail()
        assert b.is_open
        client = cast(HttpClient, _Client())
        # Launch poison first (gets trial #1), then healthy (queues behind it).
        t_poison = asyncio.create_task(
            call_endpoint(client, "http://x", make_json_request("/r", {"tag": "poison"}), b, lambda _: None)
        )
        t_ok = asyncio.create_task(
            call_endpoint(client, "http://x", make_json_request("/r", {"tag": "ok"}), b, lambda _: None)
        )
        res_ok = await asyncio.wait_for(t_ok, timeout=2.0)
        res_poison = await asyncio.wait_for(t_poison, timeout=2.0)
        assert res_ok[1] is None and res_ok[0] is not None
        assert res_poison[0] is None and res_poison[1] is not None and res_poison[1].kind == "http 500"
        assert not b.is_open and sent[0] == "poison" and sent[1] == "ok"

    asyncio.run(go())


@pytest.mark.internals
def test_race_12_open_breaker_with_zero_inflight_admits_next_row_as_trial(monkeypatch):
    """Race 12: when all previous rows exited `limiter.slot()` while the breaker is open
    (inflight == 0), AdaptiveClient.send() must still admit the next row into call_endpoint()
    to run the half-open trial instead of deadlocking before limiter.slot()."""
    monkeypatch.setattr(transport, "RETRY_ACTIVE", False)
    calls = 0

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            nonlocal calls
            calls += 1
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            if calls <= 2:
                self.send_response(503)
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(b"down")
                return
            out = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    class _Quick(Breaker):
        def __init__(self) -> None:
            super().__init__(threshold=2, probe_interval=0.01, max_open_s=5.0)

    monkeypatch.setattr(saturate.core, "Breaker", _Quick)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        endpoint = f"http://127.0.0.1:{srv.server_address[1]}"

        async def go():
            async with AdaptiveClient(endpoint, window=Fixed(2), signal_source="none") as client:
                # Two sequential failures open the breaker and leave inflight == 0.
                _, f1 = await client.send(make_json_request("/r", {}))
                _, f2 = await client.send(make_json_request("/r", {}))
                assert f1 is not None and f2 is not None
                assert client.breaker.is_open and client.limiter.inflight == 0
                # Third request MUST enter and recover (not deadlock!).
                resp3, f3 = await asyncio.wait_for(client.send(make_json_request("/r", {})), timeout=2.0)
                assert f3 is None and resp3 is not None and resp3.body == {"ok": True}
                assert not client.breaker.is_open and client.breaker.opens == 1

        asyncio.run(go())
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(5)


# --- Real HTTP Non-Chat / Binary Route Recovery Integration Test ------------------------------


def test_strict_binary_tts_route_recovers_with_zero_chat_probes(tmp_path, monkeypatch):
    """A strict binary audio endpoint that rejects any chat-shaped JSON with 500 recovers cleanly
    through a 503 outage via half-open real-request trials, writing every WAV file via FileSink."""
    seen_payloads: list[dict[str, Any]] = []
    calls = 0

    class _StrictAudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            nonlocal calls
            calls += 1
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = json.loads(raw)
            seen_payloads.append(body)
            # Reject any synthetic chat probe outright (proving none is ever sent).
            if "messages" in body or "x-saturate-probe" in self.headers:
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if calls <= 4:
                self.send_response(503)
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(b"busy")
                return
            wav = b"RIFF" + body["text"].encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("X-Sample-Rate", "24000")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)

    class _Quick(Breaker):
        def __init__(self) -> None:
            super().__init__(threshold=2, probe_interval=0.02, max_open_s=5.0)

    monkeypatch.setattr(saturate.core, "Breaker", _Quick)
    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.02)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StrictAudioHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        endpoint = f"http://127.0.0.1:{srv.server_address[1]}"
        out_dir = tmp_path / "wavs"
        stats = pump(
            [{"id": f"clip_{i}", "text": f"hello {i}"} for i in range(6)],
            lambda r: make_json_request("/tts", {"text": r["text"]}, response="bytes"),
            ResponseParser(lambda row, resp: {"audio": resp.body, "sr": int(resp.headers["x-sample-rate"])}),
            endpoint=endpoint,
            output=FileSink(out_dir, ext=".wav", key="audio"),
            window=Fixed(3),
            id_key="id",
            signal_source="none",
        )
        assert stats.breaker_opens >= 1
        assert (stats.rows_processed, stats.rows_failed) == (6, 0)
        assert all("messages" not in p and "text" in p for p in seen_payloads)
        assert (out_dir / "clip_0.wav").read_bytes() == b"RIFFhello 0"
        assert (out_dir / "clip_5.wav").read_bytes() == b"RIFFhello 5"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(5)


# --- Virtual-Clock Hypothesis Stateful Machine for Half-Open Breaker --------------------------


class _BreakerStateMachine(RuleBasedStateMachine):
    """Stateful property test driving real `Breaker.acquire` tasks, trial completions, trial &
    waiter cancellations, stale pre-outage permits, and virtual-clock timer advancement."""

    _runs: ClassVar[int] = 0
    _opened_count: ClassVar[int] = 0
    _recovered_count: ClassVar[int] = 0
    _trial_cancel_handoff_count: ClassVar[int] = 0
    _stale_ignored_count: ClassVar[int] = 0
    _died_count: ClassVar[int] = 0

    def __init__(self) -> None:
        super().__init__()
        type(self)._runs += 1
        self.loop = asyncio.new_event_loop()
        self.orig_sleep = asyncio.sleep
        self.now = 0.0
        self.threshold = 1
        self.probe_interval = 10.0
        self.max_open_s = 25.0
        self.breaker = Breaker(
            threshold=self.threshold, probe_interval=self.probe_interval, max_open_s=self.max_open_s
        )

        self.mp = pytest.MonkeyPatch()
        self.mp.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: self.now, time=time.time))
        self.mp.setattr(transport.asyncio, "sleep", self._fake_sleep)

        self.sleeps: list[tuple[float, float, asyncio.Future[None]]] = []  # (fire_at, req, fut)
        self.tasks: list[asyncio.Task[None]] = []
        self.outcomes: dict[asyncio.Task[None], str] = {}
        self.active_trial: Permit | None = None
        self.stale_permits: list[Permit] = []
        self.open_deadline: float | None = None
        self.model_consecutive = 0
        self.model_opens = 0
        self.model_epoch = 0
        self.ever_dead = False

    async def _fake_sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await self.orig_sleep(0)
            return
        fut: asyncio.Future[None] = self.loop.create_future()
        self.sleeps.append((self.now + seconds, seconds, fut))
        await fut

    def _settle(self) -> None:
        async def _spin() -> None:
            for _ in range(16):
                await self.orig_sleep(0)

        self.loop.run_until_complete(_spin())
        self.sleeps = [(t, s, f) for t, s, f in self.sleeps if not f.done()]
        if self.breaker.dead and not self.ever_dead:
            self.ever_dead = True
            self.active_trial = None
            self.open_deadline = None
            type(self)._died_count += 1

    def _fire_due_sleeps(self) -> None:
        for fire_at, _, fut in list(self.sleeps):
            if fire_at <= self.now and not fut.done():
                fut.set_result(None)

    def _drain_cancelled(self, task: asyncio.Task[None]) -> None:
        async def _drain() -> None:
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except asyncio.CancelledError:
                pass

        self.loop.run_until_complete(_drain())

    @precondition(lambda self: not self.breaker.dead and not self.breaker.is_open)
    @rule()
    def fail_closed(self) -> None:
        b = self.breaker
        b.record_failure(Permit(self.model_epoch, is_trial=False))
        self.model_consecutive += 1
        if self.model_consecutive >= self.threshold:
            self.model_epoch += 1
            self.model_opens += 1
            self.open_deadline = self.now + self.max_open_s
            type(self)._opened_count += 1
        self._settle()

    @precondition(
        lambda self: not self.breaker.dead and not self.breaker.is_open and self.model_consecutive > 0
    )
    @rule()
    def ok_closed(self) -> None:
        self.breaker.record_success(Permit(self.model_epoch, is_trial=False))
        self.model_consecutive = 0
        self._settle()

    @precondition(lambda self: sum(1 for t in self.tasks if not t.done()) < 4)
    @rule()
    def enter_acquire(self) -> None:
        b = self.breaker
        was_dead = b.dead

        async def _run() -> None:
            current = asyncio.current_task()
            assert current is not None
            try:
                permit = await b.acquire()
                if permit.is_trial:
                    assert self.active_trial is None, "overlapping trial leases!"
                    self.active_trial = permit
                    self.outcomes[current] = "trial"
                else:
                    if len(self.stale_permits) < 6:
                        self.stale_permits.append(permit)
                    self.outcomes[current] = "passed"
            except FatalTransportError:
                self.outcomes[current] = "fatal"
            except asyncio.CancelledError:
                self.outcomes[current] = "cancelled"
                raise

        task = self.loop.create_task(_run())
        self.tasks.append(task)
        self._settle()
        if was_dead:
            assert task.done() and self.outcomes.get(task) == "fatal"

    @precondition(lambda self: self.active_trial is not None)
    @rule(outcome=st.sampled_from(["ok", "fail"]), dt=st.sampled_from([0.0, 10.0, 20.0]))
    def finish_trial(self, outcome: str, dt: float) -> None:
        permit = self.active_trial
        assert permit is not None
        self.active_trial = None
        self.now += dt
        b = self.breaker
        if outcome == "ok":
            was_open = b.is_open
            b.record_success(permit)
            if was_open and not b.dead:
                self.model_consecutive = 0
                self.open_deadline = None
                type(self)._recovered_count += 1
        else:
            b.record_failure(permit)
        self._fire_due_sleeps()
        self._settle()

    @precondition(lambda self: self.active_trial is not None)
    @rule(dt=st.sampled_from([0.0, 5.0, 15.0]))
    def cancel_active_trial(self, dt: float) -> None:
        permit = self.active_trial
        assert permit is not None
        had_waiters = bool(self.breaker._waiters)
        self.active_trial = None
        self.now += dt
        self.breaker.cancel_trial(permit)
        self._fire_due_sleeps()
        self._settle()
        if had_waiters and not self.breaker.dead and (self.active_trial is not None or bool(self.sleeps)):
            type(self)._trial_cancel_handoff_count += 1
        # Cancelling a trial NEVER increments opens!
        assert self.breaker.opens == self.model_opens

    @precondition(lambda self: any(not t.done() for t in self.tasks))
    @rule()
    def cancel_waiter(self) -> None:
        victim = next(t for t in self.tasks if not t.done())
        victim.cancel()
        self._drain_cancelled(victim)
        self._settle()
        assert victim.cancelled()

    @precondition(lambda self: any(p.epoch < self.model_epoch for p in self.stale_permits))
    @rule(kind=st.sampled_from(["ok", "fail"]))
    def stale_pre_outage_completion(self, kind: str) -> None:
        stale = next(p for p in self.stale_permits if p.epoch < self.model_epoch)
        snap = (self.breaker.is_open, self.breaker.dead, self.breaker.consecutive, self.breaker.opens)
        if kind == "ok":
            self.breaker.record_success(stale)
        else:
            self.breaker.record_failure(stale)
        assert (self.breaker.is_open, self.breaker.dead, self.breaker.consecutive, self.breaker.opens) == snap
        type(self)._stale_ignored_count += 1

    @precondition(lambda self: bool(self.sleeps))
    @rule(extra=st.sampled_from([0.0, 5.0, 15.0]))
    def advance_to_next_timer(self, extra: float) -> None:
        next_fire = min(fire_at for fire_at, _, _ in self.sleeps)
        self.now = max(self.now, next_fire) + extra
        self._fire_due_sleeps()
        self._settle()

    @invariant()
    def breaker_invariants(self) -> None:
        b = self.breaker
        for t in self.tasks:
            if t.done() and not t.cancelled():
                assert t.exception() is None, f"unexpected task exception: {t.exception()!r}"
        assert b.opens == self.model_opens
        assert b._epoch == self.model_epoch
        if not b.is_open and not b.dead:
            assert b.consecutive == self.model_consecutive < self.threshold
            assert not b._trial_active and self.active_trial is None
            assert [t for t in self.tasks if not t.done()] == []
            assert len(b._waiters) == 0
        if b.is_open:
            assert not b.dead
            assert b._deadline == self.open_deadline
            assert b._trial_active is (self.active_trial is not None)
            pending = [t for t in self.tasks if not t.done()]
            assert len(b._waiters) == len(pending)
            # If any waiter is parked while open, the head MUST have an armed timer.
            if pending:
                assert len(self.sleeps) >= 1, "waiters parked in open breaker with no active timer!"
        if self.ever_dead:
            assert b.dead and not b.is_open and not b._trial_active
            assert [t for t in self.tasks if not t.done()] == []
            assert len(b._waiters) == 0

    def teardown(self) -> None:
        try:

            async def _cleanup() -> None:
                for t in self.tasks:
                    if not t.done():
                        t.cancel()
                if self.tasks:
                    await asyncio.wait_for(asyncio.gather(*self.tasks, return_exceptions=True), timeout=5.0)

            self.loop.run_until_complete(_cleanup())
        finally:
            self.mp.undo()
            self.loop.close()


_BreakerStateMachine.TestCase.settings = settings(stateful_step_count=30)
TestBreakerStateMachine = pytest.mark.internals(pytest.mark.timeout(240)(_BreakerStateMachine.TestCase))


@pytest.mark.internals
def test_breaker_state_machine_exercises_all_transitions() -> None:
    """Guard against vacuous green: the stateful run must exercise opening, recovery,
    trial-cancel handoff, stale-epoch immunity, and deadline death."""
    if _BreakerStateMachine._runs == 0:
        run_state_machine_as_test(_BreakerStateMachine, settings=_BreakerStateMachine.TestCase.settings)
    assert _BreakerStateMachine._opened_count > 0, "state machine never opened the breaker"
    assert _BreakerStateMachine._recovered_count > 0, "state machine never closed/recovered the breaker"
    assert _BreakerStateMachine._trial_cancel_handoff_count > 0, (
        "state machine never handed off cancelled trial"
    )
    assert _BreakerStateMachine._stale_ignored_count > 0, (
        "state machine never tested stale pre-outage permits"
    )
    assert _BreakerStateMachine._died_count > 0, "state machine never reached breaker death"
