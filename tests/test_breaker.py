"""Route-agnostic half-open circuit breaker: independent-oracle Hypothesis state machine and
seven focused seam-test families covering cancellation, deadlines, trial outcomes, pacing,
interruptible backoff, admission/Auto pause integration, and non-chat/one-shot modalities."""

from __future__ import annotations

import asyncio
import gc
import json
import math
import os
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar, cast

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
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
    Auto,
    FatalTransportError,
    FileSink,
    Fixed,
    ResponseParser,
    make_json_request,
    make_multipart_request,
    pump,
)
from saturate.http import HttpClient, Reply, Timeouts, TransportError
from saturate.transport import Attempt, Breaker, Request, _BreakerAttempt, call_endpoint

# --- Constructor & ownership boundary ---------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"threshold": 0}, "threshold"),
        ({"threshold": True}, "threshold"),
        ({"probe_interval": -0.1}, "probe_interval"),
        ({"probe_interval": float("nan")}, "probe_interval"),
        ({"probe_interval": math.inf}, "probe_interval"),
        ({"probe_interval": True}, "probe_interval"),
        ({"max_open_s": -1.0}, "max_open_s"),
        ({"max_open_s": float("nan")}, "max_open_s"),
        ({"max_open_s": True}, "max_open_s"),
    ],
)
def test_breaker_constructor_validation_and_engine_probe_ownership(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Breaker(**kwargs)
    b = Breaker(threshold=1, probe_interval=0.0, max_open_s=math.inf)
    assert not b.is_open and not b.dead
    # Boot-time readiness helpers live exclusively in engine.py, not transport.py.
    assert engine.PROBE_HEADERS == {"x-saturate-probe": "breaker"}
    assert engine.probe_body("m")["max_tokens"] == 1
    assert not hasattr(transport, "probe_body") and not hasattr(transport, "PROBE_HEADERS")


# --- Seam 1: FIFO & cancellation interleavings (incl. M18) ------------------------------------


@pytest.mark.internals
def test_seam_1_cancel_during_wait_and_mid_send_trial_handoff(monkeypatch):
    """1) Simultaneous Event.set() + outer task.cancel() preserves CancelledError (never sends).
    2) Cancelling an active trial mid-_send() inside call_endpoint() releases the lease via
    __aexit__ and hands off to a waiting caller (kills M18).
    3) Immediate failed-trial re-entry cannot barge ahead of a queued healthy waiter."""
    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.005)

    async def go():
        # Subcase A: deterministic simultaneous event-set + cancel, timeout-fire + cancel,
        # and POST-complete / POST-error + cancel on Python >=3.11 _wait_event, _acquire_lock, _send.
        loop = asyncio.get_running_loop()

        ev = asyncio.Event()
        t_wait = asyncio.create_task(transport._wait_event(ev, 10.0))
        await asyncio.sleep(0)
        ev.set()
        t_wait.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_wait

        # Intercept call_at (used by Python >=3.11 asyncio.timeout) to fire timeout + outer cancel
        # in the exact same turn on _wait_event, _acquire_lock, and _send.
        real_call_at = loop.call_at
        captured: list[Any] = []

        def intercept_call_at(when, callback, *args, **kwargs):
            captured.append(lambda: callback(*args))
            return real_call_at(loop.time() + 60.0, lambda: None)

        monkeypatch.setattr(loop, "call_at", intercept_call_at)
        try:
            # 1) _wait_event: timeout + outer cancel in same turn -> CancelledError.
            ev_to = asyncio.Event()
            t_to = asyncio.create_task(transport._wait_event(ev_to, 5.0))
            await asyncio.sleep(0)
            assert len(captured) == 1
            captured.pop()()
            t_to.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_to

            # 2) _acquire_lock: timeout + outer cancel in same turn -> CancelledError, lock intact.
            held_lock = asyncio.Lock()
            await held_lock.acquire()
            t_lock = asyncio.create_task(transport._acquire_lock(held_lock, 5.0))
            await asyncio.sleep(0)
            assert len(captured) == 1
            captured.pop()()
            t_lock.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_lock
            assert held_lock.locked()
            held_lock.release()

            # 3) _send: timeout + outer cancel in same turn -> CancelledError.
            hang_ev = asyncio.Event()

            class _HangPost:
                timeouts = Timeouts()

                async def post(self, *a, **kw):
                    await hang_ev.wait()
                    return Reply(200, {}, b"{}")

            t_send_to = asyncio.create_task(
                transport._send(
                    cast(HttpClient, _HangPost()), "http://x/r", make_json_request("/r", {}), cap_s=5.0
                )
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)  # let child _run_post arm cm.reschedule()
            assert len(captured) == 1
            captured.pop()()
            t_send_to.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_send_to

            # 4) _send: POST completion + outer cancel in same turn -> CancelledError.
            post_gate = asyncio.Event()

            class _GatedPost:
                timeouts = Timeouts()

                async def post(self, *a, **kw):
                    await post_gate.wait()
                    return Reply(200, {}, b"{}")

            t_send_ok = asyncio.create_task(
                transport._send(
                    cast(HttpClient, _GatedPost()), "http://x/r", make_json_request("/r", {}), cap_s=5.0
                )
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            post_gate.set()
            await asyncio.sleep(0)  # child post completes before outer resumes
            t_send_ok.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_send_ok

            # 5) _send: child POST raises TransportError + outer cancel in same turn ->
            # CancelledError propagates with zero unretrieved task exceptions.
            err_gate = asyncio.Event()
            loop_errors: list[dict[str, Any]] = []
            prev_handler = loop.get_exception_handler()
            loop.set_exception_handler(lambda _l, ctx: loop_errors.append(ctx))
            try:

                class _FailPost:
                    timeouts = Timeouts()

                    async def post(self, *a, **kw):
                        await err_gate.wait()
                        raise TransportError("boom")

                t_send_err = asyncio.create_task(
                    transport._send(
                        cast(HttpClient, _FailPost()), "http://x/r", make_json_request("/r", {}), cap_s=5.0
                    )
                )
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                err_gate.set()
                await asyncio.sleep(0)
                t_send_err.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t_send_err
                del t_send_err
                gc.collect()
                await asyncio.sleep(0)
                gc.collect()
                assert loop_errors == []
            finally:
                loop.set_exception_handler(prev_handler)
        finally:
            monkeypatch.setattr(loop, "call_at", real_call_at)

        # Subcase B0: attempt timeout initiates child async cleanup, then outer caller cancels
        # _send() during the cleanup wait -> child must NOT be cancelled a second time; outer
        # cancellation propagates only after cleanup finishes.
        to_cleanup_started = asyncio.Event()
        to_cleanup_release = asyncio.Event()
        to_cleanup_interrupted = False
        to_cleanup_finished = False

        class _TimeoutCleanupPost:
            timeouts = Timeouts()

            async def post(self, *a, **kw):
                nonlocal to_cleanup_interrupted, to_cleanup_finished
                try:
                    await asyncio.sleep(60.0)
                    return Reply(200, {}, b"{}")
                finally:
                    to_cleanup_started.set()
                    try:
                        await to_cleanup_release.wait()
                        to_cleanup_finished = True
                    except asyncio.CancelledError:
                        to_cleanup_interrupted = True
                        raise

        t_to_cleanup = asyncio.create_task(
            transport._send(
                cast(HttpClient, _TimeoutCleanupPost()),
                "http://x/r",
                make_json_request("/r", {}),
                cap_s=0.01,
            )
        )
        await asyncio.wait_for(to_cleanup_started.wait(), timeout=2.0)
        t_to_cleanup.cancel()
        for _ in range(8):
            await asyncio.sleep(0)
        assert not t_to_cleanup.done() and not to_cleanup_interrupted and not to_cleanup_finished
        to_cleanup_release.set()
        with pytest.raises(asyncio.CancelledError):
            await t_to_cleanup
        assert to_cleanup_finished and not to_cleanup_interrupted

        # Subcase B: active trial cancelled mid-_send() with async cleanup MUST finish cleanup
        # BEFORE __aexit__ releases the lease to its successor (zero overlap, kills M18).
        in_send = asyncio.Event()
        cleanup_started = asyncio.Event()
        cleanup_release = asyncio.Event()
        cleanup_done = False
        sent_tags: list[str] = []

        class _Client:
            timeouts = Timeouts()

            async def post(self, url, json=None, **kwargs):
                nonlocal cleanup_done
                tag = (json or {}).get("tag", "")
                sent_tags.append(tag)
                if tag == "first":
                    in_send.set()
                    try:
                        await asyncio.sleep(60.0)
                    finally:
                        cleanup_started.set()
                        await cleanup_release.wait()
                        cleanup_done = True
                else:
                    assert cleanup_done, "successor trial started before cancelled trial cleanup finished!"
                return Reply(200, {}, b'{"ok": true}')

        b = Breaker(threshold=1, probe_interval=0.0, max_open_s=10.0)
        b.fail()
        client = cast(HttpClient, _Client())
        t1 = asyncio.create_task(
            call_endpoint(client, "http://x", make_json_request("/r", {"tag": "first"}), b, lambda _: None)
        )
        await in_send.wait()
        t2 = asyncio.create_task(
            call_endpoint(client, "http://x", make_json_request("/r", {"tag": "second"}), b, lambda _: None)
        )
        for _ in range(4):
            await asyncio.sleep(0)
        assert not t2.done() and b.is_open and b._probe_lock.locked()
        t1.cancel()
        await cleanup_started.wait()
        # Repeated external cancellations during cleanup must STILL drain trial 1 before releasing lease.
        t1.cancel()
        for _ in range(4):
            await asyncio.sleep(0)
        t1.cancel()
        for _ in range(4):
            await asyncio.sleep(0)
        assert sent_tags == ["first"] and not t2.done()
        cleanup_release.set()
        with pytest.raises(asyncio.CancelledError):
            await t1
        resp2, fail2 = await asyncio.wait_for(t2, timeout=2.0)
        assert fail2 is None and resp2 is not None and not b.is_open and b.opens == 1
        assert sent_tags == ["first", "second"]

        # Subcase C: failed trial re-entering cannot barge ahead of queued healthy waiter (FIFO).
        fifo_tags: list[str] = []

        class _PoisonThenOk:
            timeouts = Timeouts()

            async def post(self, url, json=None, **kwargs):
                tag = (json or {}).get("tag", "")
                fifo_tags.append(tag)
                await asyncio.sleep(0)
                return Reply(500, {}, b"err") if tag == "poison" else Reply(200, {}, b'{"ok": true}')

        b2 = Breaker(threshold=6, probe_interval=0.01, max_open_s=5.0)
        for _ in range(6):
            b2.fail()
        c2 = cast(HttpClient, _PoisonThenOk())
        tp = asyncio.create_task(
            call_endpoint(c2, "http://x", make_json_request("/r", {"tag": "poison"}), b2, lambda _: None)
        )
        tok = asyncio.create_task(
            call_endpoint(c2, "http://x", make_json_request("/r", {"tag": "ok"}), b2, lambda _: None)
        )
        r_ok, f_ok = await asyncio.wait_for(tok, timeout=2.0)
        r_p, f_p = await asyncio.wait_for(tp, timeout=2.0)
        assert f_ok is None and r_ok is not None
        assert r_p is None and f_p is not None and f_p.kind == "http 500"
        assert fifo_tags[:2] == ["poison", "ok"] and not b2.is_open

    asyncio.run(go())


# --- Seam 2: Deadline dominance & sticky death ------------------------------------------------


@pytest.mark.internals
def test_seam_2_deadline_dominance_sticky_death_and_budget_release(monkeypatch):
    """1) Before-send expiry sends 0 requests.
    2) Late trial success past deadline raises FatalTransportError whether or not a waiter timer ran.
    3) Stale closed 200 and closed 5th-attempt failure completing after death both raise FatalTransportError.
    4) Retry-budget expiry after acquiring a trial releases the trial lease via __aexit__."""
    now = 0.0
    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))

    async def go():
        nonlocal now
        # A: max_open_s == 0 dies immediately on trip; before-send expiry sends nothing.
        b0 = Breaker(threshold=1, probe_interval=0.1, max_open_s=0.0)
        b0.fail()
        assert b0.dead and not b0.is_open

        b1 = Breaker(threshold=1, probe_interval=0.1, max_open_s=5.0)
        b1.fail()
        posts = 0

        class _NeverSend:
            timeouts = Timeouts()

            async def post(self, *a, **kw):
                nonlocal posts
                posts += 1
                return Reply(200, {}, b"{}")

        def jump_once() -> float:
            nonlocal now
            val = now
            if b1.is_open and b1._probe_lock.locked():
                now = 6.0
            return val

        monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=jump_once, time=time.time))
        with pytest.raises(FatalTransportError):
            await call_endpoint(
                cast(HttpClient, _NeverSend()), "http://x", make_json_request("/r", {}), b1, lambda _: None
            )
        assert posts == 0 and b1.dead

        # A2: Deadline expires in the create_task scheduling gap on an ACTUAL RESEND (attempt 2)
        # -> 0 extra posts and 0 phantom retry telemetry events!
        now = 0.0
        b_gap = Breaker(threshold=1, probe_interval=0.0, max_open_s=5.0)
        b_gap.fail()
        gap_posts = 0

        class _GapFailOnceThenNever:
            timeouts = Timeouts()

            async def post(self, *a, **kw):
                nonlocal gap_posts
                gap_posts += 1
                if gap_posts == 1:
                    return Reply(503, {}, b"down")
                return Reply(200, {}, b"{}")

        monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))
        gap_attempts: list[Attempt] = []
        t_gap = asyncio.create_task(
            call_endpoint(
                cast(HttpClient, _GapFailOnceThenNever()),
                "http://x",
                make_json_request("/r", {}),
                b_gap,
                gap_attempts.append,
            )
        )
        # Let trial 1 complete (503), release _probe_lock, yield past probe_interval==0, and wait
        # until resend #2 re-acquires _probe_lock and schedules _run_post() (before _run_post runs).
        gap_unlocked = False
        for _ in range(20):
            await asyncio.sleep(0)
            if gap_posts == 1 and not b_gap._probe_lock.locked():
                gap_unlocked = True
            elif gap_unlocked and b_gap._probe_lock.locked():
                break
        assert gap_posts == 1 and gap_unlocked and b_gap._probe_lock.locked()
        now = 6.0  # expires deadline inside _send()'s create_task gap BEFORE resend #2 runs!
        with pytest.raises(FatalTransportError):
            await t_gap
        assert gap_posts == 1 and sum(a.retry for a in gap_attempts) == 0 and b_gap.dead

        # A2b: Finite row budget_s expires inside _send()'s create_task scheduling gap on a retry
        # -> 0 extra posts, 0 phantom retry telemetry, 0 extra breaker failure, returns existing error;
        # and partial clock advance shrinks the retry's wire timeout to remaining budget.
        monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.0)
        loop = asyncio.get_running_loop()

        def _set_now(v: float) -> None:
            nonlocal now
            now = v

        class _GapAdvancingBreaker(Breaker):
            def __init__(self, target_now: float, **kw: Any) -> None:
                super().__init__(**kw)
                self._target_now = target_now
                self.gates = 0

            async def _acquire(self):
                self.gates += 1
                res = await super()._acquire()
                if self.gates == 2:
                    # Fires strictly inside _send()'s create_task scheduling gap (after gate #2
                    # admits and a0 is captured, BEFORE _run_post invokes _before_post)!
                    loop.call_soon(lambda: _set_now(self._target_now))
                return res

        now = 0.0
        rb_posts: list[tuple[float, Any]] = []
        rb_attempts: list[Attempt] = []

        class _RowBudgetExpiredGap:
            timeouts = Timeouts()

            async def post(self, url, json=None, **kw):
                rb_posts.append((now, kw.get("timeouts")))
                if len(rb_posts) == 1:
                    return Reply(503, {}, b"busy")
                return Reply(200, {}, b'{"ok": true}')

        b_rb = _GapAdvancingBreaker(5.0, threshold=2, probe_interval=0.0, max_open_s=10.0)
        resp_rb, fail_rb = await call_endpoint(
            cast(HttpClient, _RowBudgetExpiredGap()),
            "http://x",
            make_json_request("/r", {}),
            b_rb,
            rb_attempts.append,
            budget_s=1.0,
        )
        assert b_rb.gates == 2
        assert resp_rb is None and fail_rb is not None and fail_rb.kind == "http 503"
        assert len(rb_posts) == 1 and sum(a.retry for a in rb_attempts) == 0
        assert not b_rb.is_open and b_rb.opens == 0  # threshold=2: phantom 2nd fail would trip breaker

        # Partial advance in scheduling gap: retry still runs, with timeout shrunk to remaining 0.3s.
        now = 0.0
        shrink_posts: list[tuple[float, Any]] = []

        class _RowBudgetShrinkGap:
            timeouts = Timeouts()

            async def post(self, url, json=None, **kw):
                shrink_posts.append((now, kw.get("timeouts")))
                if len(shrink_posts) == 1:
                    return Reply(503, {}, b"busy")
                return Reply(200, {}, b'{"ok": true}')

        b_sh = _GapAdvancingBreaker(0.7, threshold=10, probe_interval=0.0, max_open_s=10.0)
        resp_sh, fail_sh = await call_endpoint(
            cast(HttpClient, _RowBudgetShrinkGap()),
            "http://x",
            make_json_request("/r", {}),
            b_sh,
            lambda _: None,
            budget_s=1.0,
        )
        assert b_sh.gates == 2
        assert fail_sh is None and resp_sh is not None and len(shrink_posts) == 2
        assert shrink_posts[1][1] is not None and shrink_posts[1][1].read == pytest.approx(0.3)

        # A2c: Half-open scheduling-gap row-budget expiry after a failed first trial must preserve
        # the trial's failure kind ("http 503", not "retry budget exhausted") and release the lock.
        now = 0.0
        ho_posts = 0
        ho_attempts: list[Attempt] = []

        class _HalfOpenBudgetGap:
            timeouts = Timeouts()

            async def post(self, url, json=None, **kw):
                nonlocal ho_posts
                ho_posts += 1
                if ho_posts == 1:
                    return Reply(503, {}, b"down")
                return Reply(200, {}, b'{"ok": true}')

        b_ho = Breaker(threshold=1, probe_interval=0.0, max_open_s=10.0)
        b_ho.fail()
        t_ho = asyncio.create_task(
            call_endpoint(
                cast(HttpClient, _HalfOpenBudgetGap()),
                "http://x",
                make_json_request("/r", {}),
                b_ho,
                ho_attempts.append,
                budget_s=1.0,
            )
        )
        ho_unlocked = False
        for _ in range(20):
            await asyncio.sleep(0)
            if ho_posts == 1 and not b_ho._probe_lock.locked():
                ho_unlocked = True
            elif ho_unlocked and b_ho._probe_lock.locked():
                break
        assert ho_posts == 1 and ho_unlocked and b_ho._probe_lock.locked()
        now = 5.0  # past finite row budget_s=1.0, still before outage max_open_s=10.0
        resp_ho, fail_ho = await t_ho
        assert resp_ho is None and fail_ho is not None
        assert fail_ho.kind == "http 503" and "503" in fail_ho.message
        assert ho_posts == 1 and sum(a.retry for a in ho_attempts) == 0
        assert b_ho.is_open and not b_ho._probe_lock.locked()

        # A2c2: Closed HTTP 500 (trips threshold=1) -> half-open trial HTTP 503 -> scheduling-gap
        # row-budget expiry must return kind "http 503" AND a 503 diagnostic naming the initial 500.
        now = 0.0
        mix_posts = 0
        mix_attempts: list[Attempt] = []

        class _Closed500ThenTrial503:
            timeouts = Timeouts()

            async def post(self, url, json=None, **kw):
                nonlocal mix_posts
                mix_posts += 1
                if mix_posts == 1:
                    return Reply(500, {}, b"boom500")
                if mix_posts == 2:
                    return Reply(503, {}, b"down503")
                return Reply(200, {}, b'{"ok": true}')

        b_mix = Breaker(threshold=1, probe_interval=0.0, max_open_s=10.0)
        t_mix = asyncio.create_task(
            call_endpoint(
                cast(HttpClient, _Closed500ThenTrial503()),
                "http://x",
                make_json_request("/r", {}),
                b_mix,
                mix_attempts.append,
                budget_s=1.0,
            )
        )
        mix_unlocked = False
        for _ in range(30):
            await asyncio.sleep(0)
            if mix_posts == 2 and not b_mix._probe_lock.locked():
                mix_unlocked = True
            elif mix_unlocked and b_mix._probe_lock.locked():
                break
        assert mix_posts == 2 and mix_unlocked and b_mix._probe_lock.locked()
        now = 5.0  # past row budget_s=1.0, still before outage max_open_s=10.0
        resp_mix, fail_mix = await t_mix
        assert resp_mix is None and fail_mix is not None
        assert fail_mix.kind == "http 503"
        assert fail_mix.message.startswith("http 503") and "first attempt: http 500" in fail_mix.message
        assert mix_posts == 2 and sum(a.retry for a in mix_attempts) == 1
        assert b_mix.is_open and not b_mix._probe_lock.locked()

        # A2d: Under Python 3.12+ eager_task_factory, shrinking cap inside before_send must not
        # leave an abandoned retry timer scheduled after _send() returns.
        if hasattr(asyncio, "eager_task_factory"):
            created_handles: list[asyncio.TimerHandle] = []
            real_ca = loop.call_at
            real_cl = loop.call_later

            def track_call_at(when, cb, *args):
                h = real_ca(when, cb, *args)
                created_handles.append(h)
                return h

            def track_call_later(delay, cb, *args):
                h = real_cl(delay, cb, *args)
                created_handles.append(h)
                return h

            class _SlowReplyClient:
                timeouts = Timeouts()

                async def post(self, *a, **kw):
                    await asyncio.sleep(0)
                    return Reply(200, {}, b"{}")

            prev_factory = loop.get_task_factory()
            loop.set_task_factory(asyncio.eager_task_factory)
            monkeypatch.setattr(loop, "call_at", track_call_at)
            monkeypatch.setattr(loop, "call_later", track_call_later)
            try:
                reply = await transport._send(
                    cast(HttpClient, _SlowReplyClient()),
                    "http://x/r",
                    make_json_request("/r", {}),
                    cap_s=5.0,
                    before_send=lambda: 0.5,
                )
                assert reply.status_code == 200
                assert len(created_handles) == 1 and created_handles[0].cancelled()
            finally:
                monkeypatch.setattr(loop, "call_at", real_ca)
                monkeypatch.setattr(loop, "call_later", real_cl)
                loop.set_task_factory(prev_factory)

        # A2e: Slow multipart reconstruction advancing clock past finite row budget_s aborts cleanly
        # BEFORE dispatching POST and emits 0 phantom retry events.
        now = 0.0
        mp_posts = 0
        mp_attempts: list[Attempt] = []

        class _SlowField:
            def __init__(self, dt: float) -> None:
                self._dt = dt
                self._n = 0

            def __str__(self) -> str:
                nonlocal now
                self._n += 1
                if self._n == 2:
                    now += self._dt
                return "val"

        class _MpClient:
            timeouts = Timeouts()

            async def post(self, *a, **kw):
                nonlocal mp_posts
                mp_posts += 1
                if mp_posts == 1:
                    return Reply(503, {}, b"busy")
                return Reply(200, {}, b'{"ok": true}')

        b_mp = Breaker(threshold=8, probe_interval=0.0, max_open_s=10.0)
        r_mp, f_mp = await call_endpoint(
            cast(HttpClient, _MpClient()),
            "http://x",
            make_multipart_request("/upload", {"k": _SlowField(5.0)}, {"file": ("a.bin", b"hi")}),
            b_mp,
            mp_attempts.append,
            budget_s=1.0,
        )
        assert r_mp is None and f_mp is not None and f_mp.kind == "http 503"
        assert mp_posts == 1 and sum(a.retry for a in mp_attempts) == 0 and b_mp.consecutive == 1

        # A3: on_admit() raising TimeoutError propagates directly (never caught as transport failure),
        # and on_admit() advancing the clock past the outage deadline aborts before posting.
        now = 0.0
        b_cb = Breaker(threshold=1, probe_interval=0.1, max_open_s=5.0)
        b_cb.fail()
        cb_attempts: list[Attempt] = []
        with pytest.raises(TimeoutError, match="from-callback"):
            await call_endpoint(
                cast(HttpClient, _NeverSend()),
                "http://x",
                make_json_request("/r", {}),
                b_cb,
                cb_attempts.append,
                on_admit=lambda: (_ for _ in ()).throw(TimeoutError("from-callback")),
            )
        assert posts == 0 and cb_attempts == [] and b_cb.is_open and not b_cb._probe_lock.locked()

        def advance_past_deadline() -> None:
            nonlocal now
            now = 6.0

        with pytest.raises(FatalTransportError):
            await call_endpoint(
                cast(HttpClient, _NeverSend()),
                "http://x",
                make_json_request("/r", {}),
                b_cb,
                lambda _: None,
                on_admit=advance_past_deadline,
            )
        assert posts == 0 and b_cb.dead

        # B: Late trial 200 past deadline raises FatalTransportError (both without AND with prior _die).
        monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))

        class _LateOk:
            timeouts = Timeouts()

            def __init__(self, target_breaker: Breaker, die_first: bool) -> None:
                self._b, self._die_first = target_breaker, die_first

            async def post(self, *a, **kw):
                nonlocal now
                now = 6.0
                if self._die_first:
                    self._b._die()
                return Reply(200, {}, b'{"ok": true}')

        for pre_die in (False, True):
            now = 0.0
            b = Breaker(threshold=1, probe_interval=0.1, max_open_s=5.0)
            b.fail()
            with pytest.raises(FatalTransportError):
                await call_endpoint(
                    cast(HttpClient, _LateOk(b, pre_die)),
                    "http://x",
                    make_json_request("/r", {}),
                    b,
                    lambda _: None,
                )
            assert b.dead and not b.is_open

        # C: Stale closed 200 AND a real closed 5th-attempt failure after death raise FatalTransportError.
        class _DiesOnAttempt:
            timeouts = Timeouts()

            def __init__(self, target_breaker: Breaker, rep: Reply, die_at: int) -> None:
                self._b, self._rep, self._die_at, self.posts = target_breaker, rep, die_at, 0

            async def post(self, *a, **kw):
                self.posts += 1
                if self.posts == self._die_at:
                    self._b._die()
                return self._rep

        async def fast_sleep_c(self, seconds: float) -> None:
            nonlocal now
            now += seconds

        monkeypatch.setattr(Breaker, "sleep", fast_sleep_c)
        monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.001)
        for rep, die_at in ((Reply(200, {}, b'{"ok": true}'), 1), (Reply(500, {}, b"err"), 5)):
            now = 0.0
            b = Breaker(threshold=8, probe_interval=0.1, max_open_s=5.0)
            c = _DiesOnAttempt(b, rep, die_at)
            with pytest.raises(FatalTransportError):
                await call_endpoint(
                    cast(HttpClient, c), "http://x", make_json_request("/r", {}), b, lambda _: None
                )
            assert c.posts == die_at

        # D: Real asyncio.timeout on a retrying row's short local budget (0.04s < outage 60s)
        # cancels & drains the hanging POST, fails the row cleanly WITHOUT pushing back
        # next_probe_at, and lets a fresh row immediately probe and close the breaker.
        monkeypatch.undo()
        monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.001)
        b2 = Breaker(threshold=1, probe_interval=10.0, max_open_s=60.0)
        seen_reads_d: list[float | None] = []
        cleanup_done_d = False
        calls = 0

        class _RealLocalTimeoutClient:
            timeouts = Timeouts()

            async def post(self, *a, timeouts=None, **kw):
                nonlocal calls, cleanup_done_d
                calls += 1
                seen_reads_d.append(timeouts.read if isinstance(timeouts, Timeouts) else None)
                if calls == 1:
                    await asyncio.sleep(0.06)  # consumes 0.06s of 0.10s budget, trips breaker
                    return Reply(503, {}, b"down")
                if calls == 2:
                    try:
                        await asyncio.sleep(5.0)  # hangs -> cancelled by real ~0.04s asyncio.timeout!
                    finally:
                        await asyncio.sleep(0.01)  # async cleanup must finish before lock releases
                        cleanup_done_d = True
                return Reply(200, {}, b'{"ok": true}')

        limiter = saturate.core.AdaptiveLimiter(Fixed(1))
        r_exp, f_exp = await call_endpoint(
            cast(HttpClient, _RealLocalTimeoutClient()),
            "http://x",
            make_json_request("/r", {}),
            b2,
            limiter.observe,
            budget_s=0.10,
        )
        assert limiter.errors_5xx_total == limiter.errors_timeout_total == 1
        assert r_exp is None and f_exp is not None and cleanup_done_d
        assert seen_reads_d[1] is not None and seen_reads_d[1] <= 0.05
        assert b2.is_open and not b2._probe_lock.locked()
        assert b2._next_probe_at <= time.monotonic()  # local timeout did NOT push back by 10s!
        r_rec, f_rec = await call_endpoint(
            cast(HttpClient, _RealLocalTimeoutClient()),
            "http://x",
            make_json_request("/r", {}),
            b2,
            lambda _: None,
            budget_s=5.0,
        )
        assert f_rec is None and r_rec is not None and not b2.is_open

    asyncio.run(go())


# --- Seam 3: Real call_endpoint trial outcome matrix (kills M19) ------------------------------


@pytest.mark.internals
@pytest.mark.parametrize(
    "reply, mode, closes, ok_row",
    [
        (Reply(200, {"content-type": "application/json"}, b'{"ok": 1}'), "json", True, True),
        (Reply(204, {}, b""), "bytes", True, True),
        (Reply(302, {"location": "https://other"}, b""), "json", True, False),
        (Reply(422, {}, b"bad schema"), "json", True, False),
        (Reply(429, {"retry-after": "0"}, b"rate"), "json", True, False),
        (Reply(501, {}, b"not implemented"), "json", True, False),
        (Reply(505, {}, b"version unsupported"), "json", True, False),
        (Reply(200, {"content-type": "text/event-stream"}, b"data: x\n\n"), "json", True, False),
        (Reply(408, {}, b"timeout"), "json", False, False),
        (Reply(503, {}, b"down"), "json", False, False),
        (Reply(200, {"content-type": "text/html"}, b"<html>maint</html>"), "json", False, False),
    ],
)
def test_seam_3_real_trial_outcome_matrix_closes_or_keeps_open(monkeypatch, reply, mode, closes, ok_row):
    """Drives real call_endpoint() on an already-open breaker across all outcome classes (kills M19)."""
    monkeypatch.setattr(transport, "RETRY_ACTIVE", False)
    b = Breaker(threshold=1, probe_interval=0.01, max_open_s=10.0)
    b.fail()
    assert b.is_open

    class _OneReply:
        timeouts = Timeouts()

        async def post(self, *a, **kw):
            return reply

    req = make_json_request("/r", {}, response=mode)
    resp, fail = asyncio.run(call_endpoint(cast(HttpClient, _OneReply()), "http://x", req, b, lambda _: None))
    assert b.is_open is (not closes)
    assert (resp is not None and fail is None) is ok_row


# --- Seam 4: Retry accounting, >5 trials, Retry-After pacing, budget=0 (kills M21) ------------


@pytest.mark.internals
def test_seam_4_seven_failed_trials_telemetry_retry_after_and_zero_budget(monkeypatch):
    """1) 7 failed trials + success on trial #8 succeeds without burning the 5-attempt ladder (kills M21);
       retries == sends - 1, pressure == 1, row budget credited.
    2) Threshold-reaching and failed-trial Retry-After sets next_trial_at without shortening valid
       server delays; infinite budget rejects > MAX_RETRY_WAIT_S and non-finite headers explicitly.
    3) budget_s=0 sends first wire attempt only even during an outage."""
    now = 0.0
    waits_seen: list[float] = []

    async def fake_wait(ev: asyncio.Event, wait_s: float) -> bool:
        nonlocal now
        waits_seen.append(wait_s)
        now += wait_s
        return False

    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))
    monkeypatch.setattr(transport, "_wait_event", fake_wait)

    # A: 7 failed trials (with 503 Retry-After: 4 on trial #2) then 200 on trial #8; also verify
    # wire retries after trial #1 are capped by row budget_s (2.0s), NOT full max_open_s (100.0s).
    b = Breaker(threshold=1, probe_interval=1.0, max_open_s=100.0)
    b.fail()
    attempts: list[Attempt] = []
    posts = 0
    seen_reads: list[float | None] = []

    class _SevenFailsThenOk:
        timeouts = Timeouts()

        async def post(self, *a, timeouts=None, **kw):
            nonlocal posts, now
            posts += 1
            seen_reads.append(timeouts.read if isinstance(timeouts, Timeouts) else None)
            now += 0.5  # trial duration must be credited back to row budget (budget_s=2.0)
            if posts == 2:
                return Reply(503, {"retry-after": "4"}, b"overloaded")
            if posts <= 7:
                return Reply(503, {}, b"down")
            return Reply(200, {}, b'{"ok": true}')

    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, _SevenFailsThenOk()),
            "http://x",
            make_json_request("/r", {}),
            b,
            attempts.append,
            budget_s=2.0,
        )
    )
    assert fail is None and resp is not None and not b.is_open
    assert posts == 8
    assert seen_reads[0] == pytest.approx(100.0)  # 1st wire send uses remaining outage deadline
    assert all(r is not None and r <= 2.0 for r in seen_reads[1:])  # wire retries respect budget_s=2.0
    assert sum(a.retry for a in attempts) == 7  # CONTRACT §6: every wire resend counted
    assert sum(a.pressure for a in attempts) == 1  # deduplicated once per row
    assert 4.0 in waits_seen  # honored Retry-After: 4 on trial #2

    # A2: First failure diagnostic is preserved across a failed trial (503) -> poison reply (422).
    now = 0.0
    b_diag = Breaker(threshold=1, probe_interval=1.0, max_open_s=100.0)
    b_diag.fail()
    diag_replies = [Reply(503, {}, b"server down"), Reply(422, {}, b"bad schema")]

    class _DiagSeq:
        timeouts = Timeouts()

        async def post(self, *a, **kw):
            return diag_replies.pop(0)

    r_diag, f_diag = asyncio.run(
        call_endpoint(
            cast(HttpClient, _DiagSeq()), "http://x", make_json_request("/r", {}), b_diag, lambda _: None
        )
    )
    assert r_diag is None and f_diag is not None and not b_diag.is_open
    assert f_diag.kind == "http 422" and "first attempt: http 503" in f_diag.message

    # B: Finite max_open_s keeps valid Retry-After; infinite clamps header only (not probe_interval).
    now = 0.0
    b_ra = Breaker(threshold=1, probe_interval=1.0, max_open_s=200000.0)
    b_ra.fail(retry_after=100000.0)
    assert b_ra.is_open and b_ra._next_probe_at == 100000.0
    b_ra_inf = Breaker(threshold=1, probe_interval=1.0, max_open_s=math.inf)
    b_ra_inf.fail(retry_after=10**10)
    assert b_ra_inf.is_open and b_ra_inf._next_probe_at == transport.MAX_RETRY_WAIT_S
    b_big_probe = Breaker(threshold=1, probe_interval=90000.0, max_open_s=math.inf)
    b_big_probe.fail()
    slot_big = b_big_probe.attempt()
    asyncio.run(slot_big.__aenter__())
    slot_big.failed(retry_after=None)
    assert b_big_probe.is_open and b_big_probe._next_probe_at == 90000.0

    # C: Infinite budget rejects excessive/non-finite Retry-After on a trial explicitly.
    class _HugeRa:
        timeouts = Timeouts()

        def __init__(self, header_val: str) -> None:
            self._hdr = header_val

        async def post(self, *a, **kw):
            return Reply(503, {"retry-after": self._hdr}, b"busy")

    for hdr in ("86401", "9" * 400):
        now = 0.0
        b_inf = Breaker(threshold=1, probe_interval=1.0, max_open_s=100.0)
        b_inf.fail()
        r_inf, f_inf = asyncio.run(
            call_endpoint(
                cast(HttpClient, _HugeRa(hdr)),
                "http://x",
                make_json_request("/r", {}),
                b_inf,
                lambda _: None,
                budget_s=math.inf,
            )
        )
        assert r_inf is None and f_inf is not None and "86400s limit" in f_inf.message
        assert b_inf.is_open and not b_inf._probe_lock.locked()
        assert b_inf._next_probe_at == pytest.approx(1.0)  # default pacing, not poisoned

    # D: budget_s=0 sends first wire attempt only, even when elected as an outage trial.
    now = 0.0
    b_zero = Breaker(threshold=1, probe_interval=0.0, max_open_s=10.0)
    b_zero.fail()
    zero_posts = 0

    class _Always503:
        timeouts = Timeouts()

        async def post(self, *a, **kw):
            nonlocal zero_posts
            zero_posts += 1
            return Reply(503, {}, b"down")

    r_z, f_z = asyncio.run(
        call_endpoint(
            cast(HttpClient, _Always503()),
            "http://x",
            make_json_request("/r", {}),
            b_zero,
            lambda _: None,
            budget_s=0.0,
        )
    )
    assert r_z is None and f_z is not None and zero_posts == 1


@pytest.mark.internals
@pytest.mark.parametrize("trial", [False, True])
@pytest.mark.parametrize("status, header", [(503, "600"), (503, "3600"), (408, "86401"), (503, "86401")])
def test_rogue_retry_after_allows_next_row_to_probe(monkeypatch, trial, status, header):
    now = 0.0

    async def wait(ev, seconds):
        nonlocal now
        now += seconds
        return False

    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))
    monkeypatch.setattr(transport, "_wait_event", wait)
    breaker = Breaker(threshold=1, probe_interval=1.0, max_open_s=600.0)
    if trial:
        breaker.fail()
    replies = [Reply(status, {"retry-after": header}, b"busy"), Reply(200, {}, b"{}")]

    class Client:
        timeouts = Timeouts()

        async def post(self, *args, **kwargs):
            return replies.pop(0)

    async def run():
        args = (cast(HttpClient, Client()), "http://x", make_json_request("/r", {}), breaker, lambda _: None)
        _, failure = await call_endpoint(*args, budget_s=0)
        assert failure is not None and breaker.is_open and not breaker._probe_lock.locked()
        # Over-day delays impossible for this row are rejected before slot.failed.
        if header == "86401":
            assert "exceeds remaining budget" in failure.message
        expected = 0.0 if header == "86401" and not trial else 1.0
        assert breaker._next_probe_at == expected and breaker._deadline == 600.0
        response, failure = await call_endpoint(*args, budget_s=0)
        assert response is not None and failure is None and now == expected
        assert not breaker.is_open and not breaker.dead and not replies

    asyncio.run(run())


# --- Seam 5: Interruptible backoff across closed -> open -> die & close -> reopen (kills M03) -


@pytest.mark.internals
def test_seam_5_interruptible_backoff_discovers_outage_deadline(monkeypatch):
    """1) Closed sleeper (30s backoff) woken when sibling trips max_open_s=0.12s -> aborts on time (M03).
    2) Single admitted row receiving 503 Retry-After: 30 with max_open_s=0.12s aborts at ~0.12s.
    3) Open -> close -> reopen during a single backoff still honors the second outage's deadline."""

    async def go():
        # A: Closed sleeper interrupted by sibling trip, then discovers deadline when tripper is gone.
        b = Breaker(threshold=1, probe_interval=10.0, max_open_s=0.12)
        t0 = time.monotonic()
        sleeper = asyncio.create_task(b.sleep(30.0))
        await asyncio.sleep(0.02)
        b.fail()  # sibling trips and exits — nobody enters _acquire()!
        with pytest.raises(FatalTransportError):
            await asyncio.wait_for(sleeper, timeout=1.5)
        assert time.monotonic() - t0 < 1.0 and b.dead

        # B: Single admitted row with 503 Retry-After: 30 and large budget aborts at max_open_s=0.12s.
        b_single = Breaker(threshold=1, probe_interval=10.0, max_open_s=0.12)

        class _LongRa503:
            timeouts = Timeouts()

            async def post(self, *a, **kw):
                return Reply(503, {"retry-after": "30"}, b"overloaded")

        t1_start = time.monotonic()
        with pytest.raises(FatalTransportError):
            await asyncio.wait_for(
                call_endpoint(
                    cast(HttpClient, _LongRa503()),
                    "http://x",
                    make_json_request("/r", {}),
                    b_single,
                    lambda _: None,
                    budget_s=120.0,
                ),
                timeout=1.5,
            )
        assert time.monotonic() - t1_start < 1.0 and b_single.dead

        # C: Open -> close -> reopen during a single backoff still honors the second outage's deadline.
        b2 = Breaker(threshold=1, probe_interval=10.0, max_open_s=0.12)
        b2.fail()
        async with b2.attempt() as t1:
            sleeper2 = asyncio.create_task(b2.sleep(30.0))
            await asyncio.sleep(0.02)
            t1.succeeded()  # closes epoch 1
            b2.fail()  # immediately opens epoch 2 (deadline = now + 0.12s)
        with pytest.raises(FatalTransportError):
            await asyncio.wait_for(sleeper2, timeout=1.5)
        assert b2.dead and b2.opens == 2

        # D: Stale timer firing right after recovery OR firing early before deadline must neither
        # kill a recovered breaker nor truncate remaining backoff.
        b_stale = Breaker(threshold=1, probe_interval=1.0, max_open_s=5.0)
        b_stale.fail()

        async def race_recover_wait(ev: asyncio.Event, wait_s: float) -> bool:
            if b_stale.is_open:
                b_stale._deadline = None
                b_stale.consecutive = 0
                b_stale._notify_state()
            return False

        with monkeypatch.context() as mp:
            mp.setattr(transport, "_wait_event", race_recover_wait)
            await b_stale.sleep(10.0)
        assert not b_stale.dead and not b_stale.is_open

        # Early timer fire while outage is still open and unexpired continues sleeping until deadline.
        vnow = 0.0
        early_waits: list[float] = []

        async def early_wait(ev: asyncio.Event, wait_s: float) -> bool:
            nonlocal vnow
            early_waits.append(wait_s)
            vnow += wait_s - 0.5 if len(early_waits) == 1 else wait_s
            return False

        with monkeypatch.context() as mp:
            mp.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: vnow, time=time.time))
            mp.setattr(transport, "_wait_event", early_wait)
            b_early = Breaker(threshold=1, probe_interval=1.0, max_open_s=5.0)
            b_early.fail()
            with pytest.raises(FatalTransportError):
                await b_early.sleep(20.0)
        assert (
            len(early_waits) == 2
            and early_waits[0] == pytest.approx(5.0)
            and early_waits[1] == pytest.approx(0.5)
        )

    asyncio.run(go())


# --- Seam 6: Admission, delayed on_admit, zero-inflight, Auto pause/resume (kills M23) --------


@pytest.mark.internals
def test_seam_6_admission_dead_full_window_zero_inflight_and_auto_pause(monkeypatch):
    """1) Dead breaker raises before acquiring a full Fixed(1) window slot (kills M23).
    2) Zero-inflight open breaker admits next row and recovers cleanly.
    3) Auto holds limit & resets silence/samples/Trial across an open breaker and boundary tick."""
    calls = 0

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            nonlocal calls
            calls += 1
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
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
    monkeypatch.setattr(transport, "RETRY_ACTIVE", False)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        endpoint = f"http://127.0.0.1:{srv.server_address[1]}"

        async def go():
            from dataclasses import replace

            from saturate.controller import Reading, Sample, Steady, Trial

            # A: Zero-inflight recovery + parked on_admit + Auto pause collapsing Trial/samples/silent_s.
            auto = Auto(initial=4, min_limit=2, max_limit=16, stall_ticks=2)
            async with AdaptiveClient(endpoint, window=auto) as client:
                # Seed an active UPWARD Trial (origin=4, limit=8) + samples + silent_s:
                # note_pause(limit) must revert limit back to 4 (never bless unconfirmed 8!),
                # collapse Trial -> Steady, clear samples/silent_s, and report hold:breaker.
                client.limiter.set_limit(8)
                auto.state = replace(
                    auto.state,
                    phase=Trial(origin=4, ref=Reading(50.0, 5.0), opened=0.0, widen=2.0, move=0, backoff=1),
                    samples=(Sample(1.0, 50.0, 5.0, 5),),
                    silent_s=4.0,
                    stall_armed=True,
                )
                # Two failures open breaker and leave inflight == 0.
                _, f1 = await client.send(make_json_request("/r", {}))
                _, f2 = await client.send(make_json_request("/r", {}))
                assert f1 is not None and f2 is not None
                assert client.breaker.is_open and client.limiter.inflight == 0

                # Hold the FULL 8-slot window while open and tick 4 times:
                # first paused tick must revert 8 -> 4 with reason='hold:breaker' and breaker_open=True,
                # collapse Trial -> Steady, and clear samples/silent_s.
                slots = [client.limiter.slot() for _ in range(8)]
                for s in slots:
                    await s.__aenter__()
                try:
                    assert client.limiter.inflight == 8
                    for _ in range(4):
                        await client.limiter._tick()
                finally:
                    for s in slots:
                        await s.__aexit__(None, None, None)
                first_paused = client.limiter.ticks[0]
                assert (first_paused["limit"], first_paused["next_limit"]) == (8, 4)
                assert first_paused["reason"] == "hold:breaker" and first_paused["breaker_open"] is True
                assert client.limiter.limit == 4
                assert client.limiter.ticks[-1]["reason"] == "hold:breaker"
                assert client.limiter.ticks[-1]["breaker_open"] is True
                assert isinstance(auto.state.phase, Steady)
                assert auto.state.samples == () and auto.state.silent_s == 0.0

                # While a trial lease is held, a parked caller's on_admit MUST NOT fire until recovery.
                admitted_parked: list[int] = []
                async with client.breaker.attempt() as held_trial:
                    assert held_trial.is_trial
                    parked = asyncio.create_task(
                        client.send(make_json_request("/r", {}), on_admit=lambda: admitted_parked.append(1))
                    )
                    for _ in range(6):
                        await asyncio.sleep(0)
                    assert admitted_parked == [] and not parked.done()
                    # Release lease -> parked row becomes the sole trial, fires on_admit, and closes breaker!
                resp3, f3 = await asyncio.wait_for(parked, timeout=2.0)
                assert f3 is None and resp3 is not None and admitted_parked == [1]
                assert not client.breaker.is_open and client.breaker.opens == 1
                await client.limiter._tick()
                assert client.limiter.ticks[-1]["reason"] == "hold:breaker" and client.limiter.limit == 4

            # B: Dead breaker with a full Fixed(1) window fails before slot acquisition (kills M23).
            async with AdaptiveClient(endpoint, window=Fixed(1)) as client2:
                client2.breaker._die()
                admit2: list[int] = []
                async with client2.limiter.slot():  # occupies the sole window slot!
                    with pytest.raises(FatalTransportError):
                        await asyncio.wait_for(
                            client2.send(make_json_request("/r", {}), on_admit=lambda: admit2.append(1)),
                            timeout=1.0,
                        )
                assert admit2 == []

        asyncio.run(go())
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(5)


# --- Seam 7: One-shot multipart & strict binary TTS real-HTTP integration ---------------------


def test_seam_7_one_shot_multipart_and_strict_binary_tts_recovery(tmp_path, monkeypatch):
    """1) Fresh one-shot multipart recovers in 1 attempt on 200; aborts resumably on 503 & frees lease.
    2) Strict binary audio/wav route rejecting any chat JSON recovers through 503 with zero probes."""
    f_ok = tmp_path / "ok.wav"
    f_ok.write_bytes(b"RIFF1")
    f_down = tmp_path / "down.wav"
    f_down.write_bytes(b"RIFF2")

    class _MockClient:
        timeouts = Timeouts()

        def __init__(self, status: int, headers: dict[str, str] | None = None) -> None:
            self.status, self.headers, self.posts = status, headers or {"content-type": "application/json"}, 0

        async def post(self, *a, **kw):
            self.posts += 1
            return Reply(self.status, self.headers, b'{"text": "hi"}')

    b1 = Breaker(threshold=1, probe_interval=0.01, max_open_s=10.0)
    b1.fail()
    c1 = _MockClient(200)
    with f_ok.open("rb") as fh:
        r1, e1 = asyncio.run(
            call_endpoint(
                cast(HttpClient, c1),
                "http://x",
                make_multipart_request("/asr", {}, {"file": fh}),
                b1,
                lambda _: None,
            )
        )
    assert e1 is None and r1 is not None and c1.posts == 1 and not b1.is_open

    # Both ordinary 503 AND 503 with excessive Retry-After under budget_s=inf MUST raise FatalTransportError
    # for a consumed one-shot multipart trial (never persist a durable error row).
    for hdrs, bgt in (({}, 30.0), ({"retry-after": "86401"}, math.inf)):
        b2 = Breaker(threshold=1, probe_interval=0.01, max_open_s=10.0)
        b2.fail()
        c2 = _MockClient(503, hdrs)
        with f_down.open("rb") as fh:
            with pytest.raises(FatalTransportError, match="one-shot multipart"):
                asyncio.run(
                    call_endpoint(
                        cast(HttpClient, c2),
                        "http://x",
                        make_multipart_request("/asr", {}, {"file": fh}),
                        b2,
                        lambda _: None,
                        budget_s=bgt,
                    )
                )
        assert c2.posts == 1 and b2.is_open and not b2._probe_lock.locked()

    # Real HTTP binary TTS endpoint that returns 500 on any synthetic chat probe.
    seen_payloads: list[dict[str, Any]] = []
    calls = 0

    class _StrictAudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            nonlocal calls
            calls += 1
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            seen_payloads.append(body)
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
        out_dir = tmp_path / "wavs"
        stats = pump(
            [{"id": f"clip_{i}", "text": f"hello {i}"} for i in range(6)],
            lambda r: make_json_request("/tts", {"text": r["text"]}, response="bytes"),
            ResponseParser(lambda row, resp: {"audio": resp.body, "sr": int(resp.headers["x-sample-rate"])}),
            endpoint=f"http://127.0.0.1:{srv.server_address[1]}",
            output=FileSink(out_dir, ext=".wav", key="audio"),
            window=Fixed(3),
            id_key="id",
        )
        assert stats.breaker_opens >= 1 and (stats.rows_processed, stats.rows_failed) == (6, 0)
        assert all("messages" not in p and "text" in p for p in seen_payloads)
        assert (out_dir / "clip_0.wav").read_bytes() == b"RIFFhello 0"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(5)


# --- Independent-Oracle Virtual-Clock Hypothesis State Machine --------------------------------


# Named precondition predicates for `_BreakerStateMachine` (avoids inline lambdas inside
# `@precondition(...)`, which trigger O(N^2) `extract_lambda_source` parsing on hypothesis 6.100
# under Python 3.10).
def _can_fail_closed(m: _BreakerStateMachine) -> bool:
    return m.model_phase == "closed"


def _can_ok_closed(m: _BreakerStateMachine) -> bool:
    return m.model_phase == "closed" and m.model_consecutive > 0


def _can_enter(m: _BreakerStateMachine) -> bool:
    return len(m.task_queue) < 3


def _has_trial(m: _BreakerStateMachine) -> bool:
    return m.active_trial is not None


def _has_trial_and_waiter(m: _BreakerStateMachine) -> bool:
    return m.active_trial is not None and bool(m.task_queue)


def _has_waiter(m: _BreakerStateMachine) -> bool:
    return bool(m.task_queue)


def _has_stale(m: _BreakerStateMachine) -> bool:
    return any(ep < m.model_opens for ep in m.stale_epochs)


def _has_timer(m: _BreakerStateMachine) -> bool:
    return bool(m.timers)


class _BreakerStateMachine(RuleBasedStateMachine):
    """Drives real `Breaker.attempt()` tasks over a virtual clock with an independent model:
    thresholds 1-2, zero & positive pacing, FIFO queue tracking, composite same-tick
    close+reopen and cancel-after-notify interleavings, stale permits, and strict deadline death."""

    _runs: ClassVar[int] = 0
    _opened_count: ClassVar[int] = 0
    _recovered_count: ClassVar[int] = 0
    _trial_cancel_handoff_count: ClassVar[int] = 0
    _stale_ignored_count: ClassVar[int] = 0
    _died_count: ClassVar[int] = 0
    _same_tick_reopen_count: ClassVar[int] = 0

    def __init__(self) -> None:
        super().__init__()
        type(self)._runs += 1
        self.loop = asyncio.new_event_loop()
        self.now = 0.0
        self.threshold = 1
        self.probe_interval = 10.0
        self.max_open_s = 25.0
        self.breaker = Breaker(1, 10.0, 25.0)
        self.mp = pytest.MonkeyPatch()
        self.mp.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: self.now, time=time.time))
        self.mp.setattr(transport, "_wait_event", self._fake_wait_event)
        self.mp.setattr(transport, "_acquire_lock", self._fake_acquire_lock)

        self.timers: list[tuple[float, asyncio.Future[bool]]] = []
        self.tasks: list[asyncio.Task[None]] = []
        self.task_queue: list[asyncio.Task[None]] = []  # independent FIFO waiter oracle
        self.outcomes: dict[asyncio.Task[None], str] = {}
        self.active_trial: _BreakerAttempt | None = None
        self.stale_epochs: list[int] = []

        # Strictly independent model (never reads implementation to decide death/recovery).
        self.model_phase: str = "closed"  # "closed" | "open" | "dead"
        self.model_opens = 0
        self.model_consecutive = 0
        self.model_deadline: float | None = None
        self.model_next_trial_at = 0.0
        self.model_leased = False

    @initialize(
        threshold=st.sampled_from([1, 2]),
        probe_interval=st.sampled_from([0.0, 10.0]),
    )
    def setup_breaker(self, threshold: int, probe_interval: float) -> None:
        self.threshold = threshold
        self.probe_interval = probe_interval
        self.max_open_s = 25.0
        self.breaker = Breaker(threshold=threshold, probe_interval=probe_interval, max_open_s=self.max_open_s)

    async def _fake_wait_event(self, ev: asyncio.Event, wait_s: float) -> bool:
        if ev.is_set():
            return True
        if wait_s <= 0:
            return False
        fut: asyncio.Future[bool] = self.loop.create_future()
        self.timers.append((self.now + wait_s, fut))
        ev_task = asyncio.create_task(ev.wait())
        try:
            done, pending = await asyncio.wait((ev_task, fut), return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.wait(pending)
            if ev_task in done and not ev_task.cancelled():
                return True
            return fut.result() if fut in done and not fut.cancelled() else False
        finally:
            if not ev_task.done():
                ev_task.cancel()
                await asyncio.wait({ev_task})
            if not fut.done():
                fut.cancel()

    async def _fake_acquire_lock(self, lock: asyncio.Lock, wait_s: float) -> bool:
        if wait_s <= 0:
            return False
        fut: asyncio.Future[bool] = self.loop.create_future()
        self.timers.append((self.now + wait_s, fut))
        acq_task = asyncio.create_task(lock.acquire())
        acquired = False
        try:
            done, pending = await asyncio.wait((acq_task, fut), return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.wait(pending)
            if acq_task in done and not acq_task.cancelled():
                acquired = True
                return True
            return False
        finally:
            if not acq_task.done():
                acq_task.cancel()
                await asyncio.wait({acq_task})
            if not acquired and acq_task.done() and not acq_task.cancelled():
                lock.release()
            if not fut.done():
                fut.cancel()

    def _model_expire(self) -> None:
        if self.model_phase == "open" and self.model_deadline is not None and self.now >= self.model_deadline:
            self.model_phase = "dead"
            self.model_deadline = None
            self.model_leased = False
            self.active_trial = None
            self.task_queue.clear()
            type(self)._died_count += 1

    def _model_promote_head(self) -> None:
        if (
            self.model_phase == "open"
            and not self.model_leased
            and self.task_queue
            and self.now >= self.model_next_trial_at
        ):
            self.task_queue.pop(0)
            self.model_leased = True

    def _settle(self) -> None:
        async def _spin() -> None:
            for _ in range(16):
                await asyncio.sleep(0)

        self.loop.run_until_complete(_spin())
        self.timers = [(t, f) for t, f in self.timers if not f.done()]

    def _fire_due_timers(self) -> None:
        for fire_at, fut in list(self.timers):
            if fire_at <= self.now and not fut.done():
                fut.set_result(False)

    def _drain_cancelled(self, task: asyncio.Task[None]) -> None:
        async def _drain() -> None:
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except asyncio.CancelledError:
                pass

        self.loop.run_until_complete(_drain())

    @precondition(_can_fail_closed)
    @rule()
    def fail_closed(self) -> None:
        self.breaker.fail()
        self.model_consecutive += 1
        if self.model_consecutive >= self.threshold:
            self.model_phase = "open"
            self.model_opens += 1
            self.model_deadline = self.now + self.max_open_s
            self.model_next_trial_at = self.now
            self.model_leased = False
            type(self)._opened_count += 1
        self._settle()

    @precondition(_can_ok_closed)
    @rule()
    def ok_closed(self) -> None:
        self.breaker.ok()
        self.model_consecutive = 0
        self._settle()

    @precondition(_can_enter)
    @rule()
    def enter_attempt(self) -> None:
        b = self.breaker
        self._model_expire()

        async def _run() -> None:
            current = asyncio.current_task()
            assert current is not None
            try:
                slot = b.attempt()
                await slot.__aenter__()
                if slot.is_trial:
                    assert self.active_trial is None, "overlapping trial leases!"
                    self.active_trial = slot
                    self.outcomes[current] = "trial"
                else:
                    if len(self.stale_epochs) < 6:
                        self.stale_epochs.append(slot.epoch)
                    await slot.__aexit__(None, None, None)
                    self.outcomes[current] = "passed"
            except FatalTransportError:
                self.outcomes[current] = "fatal"
            except asyncio.CancelledError:
                self.outcomes[current] = "cancelled"
                raise

        task = self.loop.create_task(_run())
        self.tasks.append(task)
        if self.model_phase == "open":
            if not self.task_queue and not self.model_leased and self.now >= self.model_next_trial_at:
                self.model_leased = True
            else:
                self.task_queue.append(task)
        self._settle()
        if self.model_phase == "dead":
            assert task.done() and self.outcomes.get(task) == "fatal"
        elif self.model_phase == "closed":
            assert task.done() and self.outcomes.get(task) == "passed"

    @precondition(_has_trial)
    @rule(dt=st.sampled_from([0.0, 10.0, 25.0]))
    def succeed_trial(self, dt: float) -> None:
        slot = self.active_trial
        assert slot is not None
        self.active_trial = None
        self.now += dt
        self._model_expire()
        if self.model_phase == "dead":
            with pytest.raises(FatalTransportError):
                slot.succeeded()
        else:
            slot.succeeded()
            self.model_phase = "closed"
            self.model_consecutive = 0
            self.model_deadline = None
            self.model_leased = False
            self.task_queue.clear()
            type(self)._recovered_count += 1
        self._fire_due_timers()
        self._settle()

    @precondition(_has_trial)
    @rule(
        dt=st.sampled_from([0.0, 10.0]),
        ra=st.sampled_from([None, 0.0, 15.0]),
    )
    def fail_trial(self, dt: float, ra: float | None) -> None:
        slot = self.active_trial
        assert slot is not None
        self.active_trial = None
        self.now += dt
        self._model_expire()
        if self.model_phase == "dead":
            with pytest.raises(FatalTransportError):
                slot.failed(retry_after=ra)
        else:
            slot.failed(retry_after=ra)
            self.model_leased = False
            delay = max(self.probe_interval, ra or 0.0)
            self.model_next_trial_at = self.now + delay
            self._model_promote_head()
        self._fire_due_timers()
        self._settle()

    @precondition(_has_trial_and_waiter)
    @rule()
    def close_and_reopen_same_tick(self) -> None:
        """Composite same-tick interleaving: close epoch N and trip epoch N+1 before waiters resume."""
        slot = self.active_trial
        assert slot is not None
        self._model_expire()
        if self.model_phase != "open":
            return
        self.active_trial = None
        slot.succeeded()
        self.model_phase = "closed"
        self.model_consecutive = 0
        self.model_deadline = None
        self.model_leased = False
        # Immediately trip again BEFORE settling!
        for _ in range(self.threshold):
            self.breaker.fail()
            self.model_consecutive += 1
        self.model_phase = "open"
        self.model_opens += 1
        self.model_deadline = self.now + self.max_open_s
        self.model_next_trial_at = self.now
        self._model_promote_head()  # front waiter claims the new epoch's trial
        type(self)._same_tick_reopen_count += 1
        self._settle()

    @precondition(_has_trial_and_waiter)
    @rule(cancel_head_same_tick=st.booleans())
    def cancel_trial_with_waiter(self, cancel_head_same_tick: bool) -> None:
        self.cancel_active_trial(0.0, cancel_head_same_tick)

    @precondition(_has_trial)
    @rule(dt=st.sampled_from([0.0, 5.0]), cancel_head_same_tick=st.booleans())
    def cancel_active_trial(self, dt: float, cancel_head_same_tick: bool) -> None:
        slot = self.active_trial
        assert slot is not None
        had_waiters = bool(self.task_queue)
        self.active_trial = None
        self.now += dt
        self._model_expire()
        self.loop.run_until_complete(slot.__aexit__(None, None, None))
        if self.model_phase == "open":
            self.model_leased = False
            if cancel_head_same_tick and self.task_queue:
                head = self.task_queue.pop(0)
                head.cancel()
                self._drain_cancelled(head)
            self._model_promote_head()
        self._fire_due_timers()
        self._settle()
        if had_waiters and self.model_phase == "open":
            type(self)._trial_cancel_handoff_count += 1

    @precondition(_has_waiter)
    @rule()
    def cancel_waiter(self) -> None:
        victim = self.task_queue.pop(0)
        victim.cancel()
        self._drain_cancelled(victim)
        if self.model_phase == "open":
            self._model_promote_head()
        self._settle()
        assert victim.cancelled()

    @precondition(_has_stale)
    @rule(kind=st.sampled_from(["ok", "fail"]))
    def stale_pre_outage_completion(self, kind: str) -> None:
        stale_ep = next(ep for ep in self.stale_epochs if ep < self.model_opens)
        self._model_expire()
        snap = (self.breaker.is_open, self.breaker.dead, self.breaker.consecutive, self.breaker.opens)
        if kind == "ok":
            if self.model_phase == "dead":
                with pytest.raises(FatalTransportError):
                    self.breaker._record_success(stale_ep, False)
            else:
                self.breaker._record_success(stale_ep, False)
        else:
            self.breaker._record_failure(stale_ep, False)
        assert (self.breaker.is_open, self.breaker.dead, self.breaker.consecutive, self.breaker.opens) == snap
        type(self)._stale_ignored_count += 1

    @precondition(_has_timer)
    @rule(extra=st.sampled_from([0.0, 5.0, 15.0]))
    def advance_to_next_timer(self, extra: float) -> None:
        next_fire = min(fire_at for fire_at, _ in self.timers)
        self.now = max(self.now, next_fire) + extra
        self._model_expire()
        self._model_promote_head()
        self._fire_due_timers()
        self._settle()

    @invariant()
    def breaker_invariants(self) -> None:
        b = self.breaker
        for t in self.tasks:
            if t.done() and not t.cancelled():
                assert t.exception() is None, f"unexpected task exception: {t.exception()!r}"
        assert b.opens == self.model_opens
        pending = [t for t in self.tasks if not t.done()]
        if self.model_phase == "closed":
            assert not b.is_open and not b.dead and not b._probe_lock.locked()
            assert b.consecutive == self.model_consecutive < self.threshold
            assert self.active_trial is None and pending == []
        elif self.model_phase == "open":
            assert b.is_open and not b.dead and b._deadline == self.model_deadline
            # Lock is held iff either an active trial is running OR the head waiter is pacing
            pacing_head = (
                (not self.model_leased) and bool(self.task_queue) and self.now < self.model_next_trial_at
            )
            assert b._probe_lock.locked() is (self.model_leased or pacing_head)
            assert (self.active_trial is not None) is self.model_leased
            assert pending == self.task_queue
        else:
            assert b.dead and not b.is_open and b._deadline is None
            assert self.active_trial is None and pending == []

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


# deep Hypothesis budget in CI's SATURATE_DEEP slow tier; the default stays fast for every PR
_DEEP = os.environ.get("SATURATE_DEEP", "") != ""
_BreakerStateMachine.TestCase.settings = settings(max_examples=300 if _DEEP else 80, stateful_step_count=30)
TestBreakerStateMachine = pytest.mark.internals(
    pytest.mark.timeout(1800 if _DEEP else 240)(_BreakerStateMachine.TestCase)
)


@pytest.mark.internals
def test_breaker_state_machine_exercises_all_transitions() -> None:
    if _BreakerStateMachine._runs == 0:
        run_state_machine_as_test(_BreakerStateMachine, settings=_BreakerStateMachine.TestCase.settings)
    assert _BreakerStateMachine._opened_count > 0
    assert _BreakerStateMachine._recovered_count > 0
    assert _BreakerStateMachine._died_count > 0

    # Deterministically drive the rare composite interleavings through the exact state-machine
    # oracle + invariants so zero-flake coverage is guaranteed across every CI seed.
    m = _BreakerStateMachine()
    try:
        m.setup_breaker(threshold=1, probe_interval=0.0)
        m.enter_attempt()  # records stale epoch 0
        m.fail_closed()
        m.enter_attempt()  # claims trial
        m.enter_attempt()  # queues waiter 1
        m.enter_attempt()  # queues waiter 2
        m.breaker_invariants()
        m.stale_pre_outage_completion("ok")
        m.stale_pre_outage_completion("fail")
        m.breaker_invariants()
        m.close_and_reopen_same_tick()
        m.breaker_invariants()
        m.cancel_trial_with_waiter(cancel_head_same_tick=True)
        m.breaker_invariants()
    finally:
        m.teardown()


def test_real_acquire_lock_fifo_handoff_timeout_and_head_cancel():
    """Tests production `_acquire_lock` (not the virtual-clock fake) under FIFO handoff races:
    1) After release with a queued waiter, a fresh caller cannot bypass timeout via `not locked()`.
    2) Same-turn release + head cancel cleanly wakes the next FIFO waiter without leaking the lock."""

    async def go():
        lock = asyncio.Lock()
        await lock.acquire()
        hold_a = asyncio.Event()
        a_got = asyncio.Event()

        async def waiter_a():
            assert await transport._acquire_lock(lock, 5.0)
            a_got.set()
            await hold_a.wait()
            lock.release()

        ta = asyncio.create_task(waiter_a())
        await asyncio.sleep(0)
        # Release lock: `lock.locked()` is transiently False, but waiter_a has FIFO priority!
        # Directly await `_acquire_lock` inside asyncio.timeout BEFORE yielding (unlike wait_for on
        # Python 3.11, which wraps the coroutine in a new task) so entry sees `not lock.locked()`.
        lock.release()
        assert not lock.locked()
        async with asyncio.timeout(1.0):
            assert await transport._acquire_lock(lock, 0.01) is False
        assert a_got.is_set()
        hold_a.set()
        await ta

        # Same-turn release + cancel head waiter wakes second waiter cleanly.
        await lock.acquire()
        t1 = asyncio.create_task(transport._acquire_lock(lock, 5.0))
        t2 = asyncio.create_task(transport._acquire_lock(lock, 5.0))
        await asyncio.sleep(0)
        lock.release()
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        assert await asyncio.wait_for(t2, timeout=1.0) is True
        lock.release()
        assert not lock.locked()

    asyncio.run(go())


def test_stale_closed_lease_reacquires_on_open_or_epoch_change(monkeypatch):
    """If the breaker opens OR trips-and-recovers (epoch changes) before POST, a closed lease
    reacquires cleanly instead of sending under an obsolete epoch."""

    async def go():
        # Case 1: Breaker opens during on_admit -> reacquires as sole half-open probe
        b1 = Breaker(threshold=1, probe_interval=0.0, max_open_s=5.0)
        posts1 = 0

        class _Ok1:
            timeouts = Timeouts()

            async def post(self, *a, **kw):
                nonlocal posts1
                posts1 += 1
                assert b1._probe_lock.locked()
                return Reply(200, {}, b'{"ok": true}')

        r1, f1 = await call_endpoint(
            cast(HttpClient, _Ok1()),
            "http://x",
            Request(route="/r", json={"a": 1}),
            b1,
            lambda _: None,
            on_admit=lambda: b1.fail(),
        )
        assert f1 is None and r1 is not None and posts1 == 1 and not b1.is_open

        # Case 2: Breaker trips AND recovers during on_admit (closed again, epoch 0 -> 1) ->
        # reacquires under epoch 1 so a subsequent 503 counts against epoch 1 instead of being ignored!
        b2 = Breaker(threshold=2, probe_interval=0.0, max_open_s=5.0)

        def trip_and_close() -> None:
            b2.fail()
            b2.fail()
            assert b2.is_open and b2.opens == 1
            b2._record_success(b2.opens, True)
            assert not b2.is_open and b2.opens == 1

        class _Fail503Once:
            timeouts = Timeouts()

            async def post(self, *a, **kw):
                return Reply(503, {}, b"err")

        monkeypatch.setattr(transport, "RETRY_ACTIVE", False)
        r2, f2 = await call_endpoint(
            cast(HttpClient, _Fail503Once()),
            "http://x",
            Request(route="/r", json={"a": 1}),
            b2,
            lambda _: None,
            on_admit=trip_and_close,
        )
        assert r2 is None and f2 is not None and b2.consecutive == 1  # counted in epoch 1!

        # Case 3: Breaker opens via loop.call_soon() during _send()'s create_task scheduling gap
        # (after on_admit returns, BEFORE _run_post executes): must NOT dispatch under stale closed
        # lease — must reacquire and hold _probe_lock as sole half-open probe!
        b3 = Breaker(threshold=1, probe_interval=0.0, max_open_s=5.0)
        posts3 = 0
        loop = asyncio.get_running_loop()

        class _Ok3:
            timeouts = Timeouts()

            async def post(self, *a, **kw):
                nonlocal posts3
                posts3 += 1
                assert b3._probe_lock.locked()  # proves reacquired as half-open probe!
                return Reply(200, {}, b'{"ok": true}')

        def _schedule_fail() -> None:
            loop.call_soon(b3.fail)

        r3, f3 = await call_endpoint(
            cast(HttpClient, _Ok3()),
            "http://x",
            Request(route="/r", json={"a": 1}),
            b3,
            lambda _: None,
            on_admit=_schedule_fail,
        )
        assert f3 is None and r3 is not None and posts3 == 1 and not b3.is_open

    asyncio.run(go())


def test_one_shot_multipart_passive_wait_and_fallback_on_probe_cancel(tmp_path):
    """1) While a resendable row probes, a one-shot multipart row waits passively and succeeds on recovery.
    2) If the sole active probe is cancelled without closing, the passive row wakes immediately
       and steps up to recover instead of stranding until max_open_s."""
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFFdata")

    async def go():
        # Subcase 1: probe recovers -> passive multipart succeeds cleanly
        probe_started = asyncio.Event()
        release_probe = asyncio.Event()
        seen: list[str] = []

        class _Client1:
            timeouts = Timeouts()

            async def post(self, url, json=None, form=None, **kw):
                if form is None:
                    seen.append("json")
                    probe_started.set()
                    await release_probe.wait()
                    return Reply(200, {}, b'{"ok": true}')
                seen.append("multipart")
                return Reply(200, {}, b'{"text": "clean"}')

        b1 = Breaker(threshold=1, probe_interval=0.0, max_open_s=5.0)
        b1.fail()
        c1 = cast(HttpClient, _Client1())
        t_probe = asyncio.create_task(
            call_endpoint(c1, "http://x", Request(route="/r", json={"k": 1}), b1, lambda _: None)
        )
        await probe_started.wait()
        with wav.open("rb") as fh:
            t_mp = asyncio.create_task(
                call_endpoint(c1, "http://x", Request(route="/asr", files={"file": fh}), b1, lambda _: None)
            )
            await asyncio.sleep(0.02)
            assert seen == ["json"] and not t_mp.done()
            release_probe.set()
            r_p, f_p = await t_probe
            r_m, f_m = await t_mp
        assert f_p is None and r_p is not None and f_m is None and r_m is not None
        assert seen == ["json", "multipart"] and not b1.is_open

        # Subcase 2: active probe is cancelled -> passive multipart wakes immediately (no stranding!)
        probe2_started = asyncio.Event()

        class _Client2:
            timeouts = Timeouts()

            async def post(self, url, json=None, form=None, **kw):
                if form is None:
                    probe2_started.set()
                    await asyncio.sleep(60.0)
                return Reply(200, {}, b'{"text": "rescued"}')

        b2 = Breaker(threshold=1, probe_interval=0.0, max_open_s=60.0)
        b2.fail()
        c2 = cast(HttpClient, _Client2())
        t_p2 = asyncio.create_task(
            call_endpoint(c2, "http://x", Request(route="/r", json={"k": 1}), b2, lambda _: None)
        )
        await probe2_started.wait()
        with wav.open("rb") as fh:
            t_m2 = asyncio.create_task(
                call_endpoint(c2, "http://x", Request(route="/asr", files={"file": fh}), b2, lambda _: None)
            )
            await asyncio.sleep(0.01)
            assert not t_m2.done()
            t_p2.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_p2
            r_m2, f_m2 = await asyncio.wait_for(t_m2, timeout=1.0)
        assert f_m2 is None and r_m2 is not None and r_m2.body == {"text": "rescued"} and not b2.is_open

        # Subcase 3: active probe fails & unlocks while a queued resendable contender is cancelled
        # in the same turn (after passive waiter saw `_probe_waiters == 1` and slept on _state_ev):
        # cancelling the last contender MUST wake the passive waiter instead of stranding forever!
        b3 = Breaker(threshold=1, probe_interval=0.0, max_open_s=math.inf)
        b3.fail()
        slot_active = b3.attempt(can_probe=True)
        await slot_active.__aenter__()
        assert slot_active.is_trial

        t_contender = asyncio.create_task(b3.attempt(can_probe=True).__aenter__())
        t_passive = asyncio.create_task(b3.attempt(can_probe=False).__aenter__())
        await asyncio.sleep(0)
        assert b3._probe_waiters == 1 and not t_contender.done() and not t_passive.done()

        # Wake passive waiter BEFORE unlocking/cancelling contender so passive resumes first,
        # observes `_probe_waiters == 1`, and sleeps on the fresh _state_ev before contender cancels!
        b3._notify_state()
        slot_active.failed()
        await slot_active.__aexit__(None, None, None)
        t_contender.cancel()

        with pytest.raises(asyncio.CancelledError):
            await t_contender
        passive_slot = await asyncio.wait_for(t_passive, timeout=1.0)
        assert passive_slot.is_trial and b3._probe_lock.locked()
        passive_slot.succeeded()
        await passive_slot.__aexit__(None, None, None)
        assert not b3.is_open and not b3._probe_lock.locked()

    asyncio.run(go())


def test_breaker_attempt_is_single_use_and_inert_after_settle(monkeypatch):
    async def go():
        # Un-entered lease on a closed epoch-0 breaker cannot mutate consecutive count or mark
        # itself settled before acquisition.
        b0 = Breaker(threshold=3, probe_interval=0.0, max_open_s=5.0)
        fresh = b0.attempt()
        fresh.failed()
        assert b0.consecutive == 0
        b0.fail()
        assert b0.consecutive == 1
        fresh.succeeded()
        assert b0.consecutive == 1  # un-entered succeeded() must NOT clear failure
        await fresh.__aexit__(None, None, None)
        async with fresh:
            fresh.failed()  # still usable once actually acquired!
        assert b0.consecutive == 2

        # Queued trial lease: calling failed()/succeeded()/__aexit__() BEFORE acquisition completes
        # must NOT mark it settled prematurely or leak _probe_lock once it acquires.
        b_q = Breaker(threshold=1, probe_interval=0.0, max_open_s=5.0)
        b_q.fail()
        holder = b_q.attempt()
        await holder.__aenter__()
        queued = b_q.attempt()
        t_q = asyncio.create_task(queued.__aenter__())
        await asyncio.sleep(0)
        assert not t_q.done()
        queued.failed()
        queued.succeeded()
        await queued.__aexit__(None, None, None)
        holder.failed()
        await holder.__aexit__(None, None, None)
        await asyncio.wait_for(t_q, timeout=1.0)
        assert queued.is_trial and b_q._probe_lock.locked()
        await queued.__aexit__(None, None, None)
        assert not b_q._probe_lock.locked()  # trial lock released cleanly!

        b = Breaker(threshold=2, probe_interval=0.0, max_open_s=5.0)
        b.fail()
        b.fail()
        assert b.is_open

        # Settled trial lease: repeated failed() cannot reopen, repeated succeeded() cannot erase
        # another caller's failure.
        slot = b.attempt()
        async with slot:
            assert slot.is_trial and slot.trial_timeout_s() is not None
            slot.succeeded()
            assert not b.is_open and slot.trial_timeout_s() is None
            slot.failed()  # inert!
            assert not b.is_open and b.consecutive == 0
            b.fail()  # another request records 1 failure
            assert b.consecutive == 1
            slot.succeeded()  # inert: must NOT clear other request's failure!
            assert b.consecutive == 1
        with pytest.raises(RuntimeError, match="single-use"):
            async with slot:
                pass

        # Closed lease: repeated failed() counts only once, and post-__aexit__ calls are inert.
        b2 = Breaker(threshold=3, probe_interval=0.0, max_open_s=5.0)
        async with b2.attempt() as closed_slot:
            closed_slot.failed()
            closed_slot.failed()
            closed_slot.succeeded()
            assert b2.consecutive == 1
        exited = b2.attempt()
        async with exited:
            pass
        exited.failed()
        exited.succeeded()
        assert b2.consecutive == 1

        # First closed attempt with slow multipart preparation (advancing clock ONLY on first
        # conversion) charges prep to `remaining` while still letting attempt #1 run uncapped
        # (no retry if attempt #1 fails after prep already exceeded budget).
        now = 0.0
        seen_timeouts: list[Any] = []
        attempts: list[Attempt] = []
        field_calls = 0

        class _SlowFirstField:
            def __str__(self) -> str:
                nonlocal now, field_calls
                field_calls += 1
                if field_calls == 1:
                    now += 2.0  # slow ONLY on first attempt!
                return "val"

        class _FailFirstClient:
            timeouts = Timeouts()

            async def post(self, *a, timeouts=None, **kw):
                seen_timeouts.append(timeouts)
                return Reply(503, {}, b"busy")

        monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))
        monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.0)
        b3 = Breaker(threshold=8, probe_interval=0.0, max_open_s=10.0)
        resp, fail = await call_endpoint(
            cast(HttpClient, _FailFirstClient()),
            "http://x",
            make_multipart_request("/upload", {"k": _SlowFirstField()}, {"file": ("a.bin", b"hi")}),
            b3,
            attempts.append,
            budget_s=1.0,
        )
        assert resp is None and fail is not None and fail.kind == "http 503"
        assert field_calls == 1  # second attempt never even reconstructed form
        assert len(seen_timeouts) == 1 and seen_timeouts[0] is None  # first POST ran uncapped
        assert sum(a.retry for a in attempts) == 0  # budget exhausted by first-attempt prep -> no retry!

    asyncio.run(go())


@pytest.mark.internals
def test_trip_rogue_ra_when_probe_interval_exceeds_max_open(monkeypatch):
    """When probe_interval >= max_open_s, a rogue Retry-After >= max_open_s on trip falls back
    to base (0.0), matching retry_after=None rather than scheduling past _deadline."""
    now = 0.0
    monkeypatch.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: now, time=time.time))
    b = Breaker(threshold=1, probe_interval=1.0, max_open_s=0.5)
    b.fail(retry_after=10.0)
    assert b.is_open and b._next_probe_at == 0.0
