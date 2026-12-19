"""Circuit breaker invariants: probe-vs-row status consistency, single-prober lock,
waiter release, cancelled-prober handover, deadline death, and sticky death."""

from __future__ import annotations

import asyncio
import contextvars
import time
import types
from typing import ClassVar, Literal, cast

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

import saturate.transport as transport
from saturate.http import HttpClient, Reply, Timeouts, TransportError
from saturate.transport import Breaker, FatalTransportError, Response, _read, _server_answered


@pytest.mark.internals
@example(status=101, body=b'{"ok": true}', ra=None)
@example(status=408, body=b"timeout", ra=None)
@example(status=600, body=b'{"ok": true}', ra=None)
@given(
    status=st.integers(min_value=0, max_value=999),
    body=st.sampled_from([b'{"ok": true}', b"[1, 2]", b"null", b"", b"<html>proxy</html>"]),
    ra=st.one_of(st.none(), st.just("5"), st.just("bad")),
)
def test_server_answered_matches_read_breaker_fail_for_all_statuses(status: int, body: bytes, ra: str | None):
    """A probe response closes the breaker iff the same response on a row does NOT count as a
    breaker failure — otherwise a proxy status would close the circuit only to reopen it."""
    headers = {} if ra is None else {"retry-after": ra}
    reply = Reply(status, headers, body)
    res = _read(reply)
    breaker_fail = not isinstance(res, Response) and res.breaker_fail
    assert _server_answered(reply) is (not breaker_fail)


class _BreakerStateMachine(RuleBasedStateMachine):
    """Stateful property test driving real `Breaker.gate` tasks over a controlled asyncio loop."""

    _runs: ClassVar[int] = 0
    _opened_count: ClassVar[int] = 0
    _died_count: ClassVar[int] = 0

    def __init__(self) -> None:
        super().__init__()
        type(self)._runs += 1
        self.loop = asyncio.new_event_loop()
        self.orig_sleep = asyncio.sleep
        self.now = 0.0
        self.threshold = 1
        # Virtual durations are multiples of 5 s so real-clock `asyncio.wait_for` limits (>= 5 s)
        # stay well above step execution time (no CI flakes), `max_open_s = 25 s` reaches
        # deadline death in 2–3 steps, and `deadline - now` can land below `probe_interval` (5 s)
        # to exercise the remaining-time sleep cap.
        self.probe_interval = 10.0
        self.max_open_s = 25.0
        self.breaker = Breaker(
            threshold=self.threshold, probe_interval=self.probe_interval, max_open_s=self.max_open_s
        )
        assert self.breaker._closed.is_set()

        orig_sleep = self.orig_sleep

        class _GuardedEvent(asyncio.Event):
            """Event wrapper matching `asyncio.Event` on occasional set-waits, but failing fast
            instead of spinning forever if a buggy breaker leaves `_open=True` while `_closed`
            stays set."""

            def __init__(self) -> None:
                super().__init__()
                self.set_waits = 0

            def clear(self) -> None:
                self.set_waits = 0
                super().clear()

            async def wait(self) -> Literal[True]:
                if self.is_set():
                    self.set_waits += 1
                    await orig_sleep(0)
                    if self.set_waits > 12:
                        raise AssertionError("waiter spun in _closed.wait() while _closed stayed set")
                    return True
                return await super().wait()

        guarded_closed = _GuardedEvent()
        guarded_closed.set()
        self._guarded_closed = guarded_closed
        self.breaker._closed = guarded_closed

        self.mp = pytest.MonkeyPatch()
        self.mp.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: self.now, time=time.time))
        self.mp.setattr(transport.asyncio, "sleep", self._fake_sleep)

        self.probe_fut: asyncio.Future[Reply] | None = None
        self.sleep_fut: asyncio.Future[None] | None = None
        self.sleep_req = 0.0
        self.open_deadline: float | None = None
        self.tasks: list[asyncio.Task[None]] = []
        self.opener_task: asyncio.Task[None] | None = None
        # ContextVar propagates across Python 3.10/3.11's `asyncio.wait_for` child tasks so
        # `opener_task` always names the outer `_run()` task in `self.tasks`.
        self._gate_task: contextvars.ContextVar[asyncio.Task[None] | None] = contextvars.ContextVar(
            "gate_task", default=None
        )
        self.outcomes: dict[asyncio.Task[None], str] = {}
        self.active_probes = 0
        self.probe_overlap = False
        self.probe_calls = 0
        self.model_consecutive = 0
        self.model_opens = 0
        self.closed_passes = 0
        self.opener_cancels = 0
        self.ever_dead = False

        machine = self

        class _Client:
            timeouts = Timeouts()

            async def post(self, url, **kwargs) -> Reply:
                machine.probe_calls += 1
                machine.active_probes += 1
                if machine.active_probes > 1:
                    machine.probe_overlap = True
                try:
                    machine.opener_task = machine._gate_task.get()
                    fut: asyncio.Future[Reply] = machine.loop.create_future()
                    machine.probe_fut = fut
                    return await fut
                finally:
                    machine.active_probes -= 1

        self.client = cast(HttpClient, _Client())

    async def _fake_sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await self.orig_sleep(0)
            return
        self.opener_task = self._gate_task.get()
        self.sleep_req = seconds
        fut: asyncio.Future[None] = self.loop.create_future()
        self.sleep_fut = fut
        await fut

    def _settle(self) -> None:
        self._guarded_closed.set_waits = 0

        async def _spin() -> None:
            for _ in range(20):
                await self.orig_sleep(0)

        self.loop.run_until_complete(_spin())
        if not self.breaker._open:
            self.opener_task = None
        if self.breaker.dead and not self.ever_dead:
            self.ever_dead = True
            type(self)._died_count += 1

    def _assert_died(self, pending_before: list[asyncio.Task[None]]) -> None:
        assert self.breaker.dead is True
        assert not self.breaker._open
        assert all(t.done() and self.outcomes.get(t) == "fatal" for t in pending_before)
        self.open_deadline = None

    def _drain_cancelled(self, task: asyncio.Task[None]) -> None:
        async def _drain() -> None:
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except asyncio.CancelledError:
                pass

        self.loop.run_until_complete(_drain())

    @precondition(lambda self: not self.breaker.dead and self.model_consecutive < self.threshold)
    @rule()
    def fail(self) -> None:
        self.breaker.fail()
        self.model_consecutive += 1

    @precondition(lambda self: self.model_consecutive > 0)
    @rule()
    def ok(self) -> None:
        self.breaker.ok()
        self.model_consecutive = 0
        assert self.breaker.consecutive == 0

    @precondition(
        lambda self: (
            sum(1 for t in self.tasks if not t.done()) < 3
            and (
                self.breaker.dead
                or self.breaker._open
                or self.model_consecutive >= self.threshold
                or self.closed_passes == 0
            )
        )
    )
    @rule()
    def enter_gate(self) -> None:
        b = self.breaker
        was_dead = b.dead
        was_open = b._open
        probes_before = self.probe_calls
        should_open = not was_dead and not was_open and self.model_consecutive >= self.threshold
        should_pass = not was_dead and not was_open and self.model_consecutive < self.threshold

        async def _run() -> None:
            current = asyncio.current_task()
            assert current is not None
            self._gate_task.set(current)
            try:
                await b.gate(self.client, "http://x/v1/chat/completions", "m")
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
            assert not b._open
            assert b.opens == self.model_opens
            assert self.probe_calls == probes_before
        elif should_open:
            self.model_opens += 1
            assert b._open
            assert b.opens == self.model_opens
            assert self.opener_task is task
            assert not task.done()
            assert self.probe_fut is not None and not self.probe_fut.done()
            self.open_deadline = self.now + self.max_open_s
            type(self)._opened_count += 1
        elif was_open:
            assert b._open
            assert b.opens == self.model_opens
            assert self.probe_calls == probes_before
            assert not task.done()
        elif should_pass:
            assert task.done() and self.outcomes.get(task) == "passed"
            assert not b._open
            assert b.opens == self.model_opens
            assert self.probe_calls == probes_before
            self.closed_passes += 1

    @precondition(lambda self: self.probe_fut is not None and not self.probe_fut.done())
    @rule(
        outcome=st.sampled_from(["ok", "503", "timeout", "transport_err"]),
        dt=st.sampled_from([10.0, 20.0]),
    )
    def finish_probe(self, outcome: str, dt: float) -> None:
        fut = self.probe_fut
        deadline = self.open_deadline
        assert fut is not None and deadline is not None
        pending_before = [t for t in self.tasks if not t.done()]

        self.now += dt
        self.probe_fut = None
        if outcome == "ok":
            fut.set_result(Reply(200, {}, b'{"ok": 1}'))
        elif outcome == "503":
            fut.set_result(Reply(503, {}, b"down"))
        elif outcome == "timeout":
            fut.set_exception(asyncio.TimeoutError())
        else:
            fut.set_exception(TransportError("reset"))
        self._settle()

        b = self.breaker
        if outcome == "ok":
            self.model_consecutive = 0
            assert not b._open
            assert not b.dead
            assert b.consecutive == 0
            assert all(t.done() and self.outcomes.get(t) == "passed" for t in pending_before)
            self.open_deadline = None
        elif self.now >= deadline:
            self._assert_died(pending_before)
        else:
            assert b._open
            assert not b.dead
            assert self.sleep_fut is not None and not self.sleep_fut.done()
            assert self.sleep_req == min(self.probe_interval, deadline - self.now)

    @precondition(lambda self: self.sleep_fut is not None and not self.sleep_fut.done())
    @rule(extra=st.sampled_from([0.0, 10.0, 20.0]))
    def finish_sleep(self, extra: float) -> None:
        fut = self.sleep_fut
        deadline = self.open_deadline
        assert fut is not None and deadline is not None
        pending_before = [t for t in self.tasks if not t.done()]

        self.now += self.sleep_req + extra
        self.sleep_fut = None
        fut.set_result(None)
        self._settle()

        b = self.breaker
        if self.now >= deadline:
            self._assert_died(pending_before)
        else:
            assert b._open
            assert not b.dead
            assert self.probe_fut is not None and not self.probe_fut.done()

    @precondition(
        lambda self: self.opener_task is not None and not self.opener_task.done() and self.opener_cancels < 2
    )
    @rule()
    def cancel_opener(self) -> None:
        self.opener_cancels += 1
        old = self.opener_task
        assert old is not None
        b = self.breaker
        waiters = [t for t in self.tasks if not t.done() and t is not old]
        should_handover = bool(waiters) and not b.dead and self.model_consecutive >= self.threshold
        should_release = bool(waiters) and not b.dead and self.model_consecutive < self.threshold

        self.probe_fut = None
        self.sleep_fut = None
        self.opener_task = None
        old.cancel()
        self._drain_cancelled(old)
        self._settle()

        assert old.cancelled()
        if should_handover:
            self.model_opens += 1
            assert b._open
            assert self.opener_task is not None and self.opener_task is not old
            assert b.opens == self.model_opens
            assert self.probe_fut is not None and not self.probe_fut.done()
            self.open_deadline = self.now + self.max_open_s
            type(self)._opened_count += 1
        elif should_release:
            assert not b._open and b._closed.is_set()
            assert self.opener_task is None
            assert b.opens == self.model_opens
            assert all(t.done() and self.outcomes.get(t) == "passed" for t in waiters)
            self.open_deadline = None
        else:
            assert not b._open and b._closed.is_set()
            assert self.opener_task is None
            assert b.opens == self.model_opens
            self.open_deadline = None

    @precondition(lambda self: any(not t.done() and t is not self.opener_task for t in self.tasks))
    @rule()
    def cancel_waiter(self) -> None:
        waiters = [t for t in self.tasks if not t.done() and t is not self.opener_task]
        victim = waiters[0]
        victim.cancel()
        self._drain_cancelled(victim)
        self._settle()
        assert victim.cancelled()
        assert self.breaker._open

    @precondition(lambda self: self.open_deadline is not None and self.now < self.open_deadline)
    @rule(dt=st.sampled_from([10.0, 20.0]))
    def advance_clock(self, dt: float) -> None:
        self.now += dt

    @invariant()
    def breaker_invariants(self) -> None:
        b = self.breaker
        # Never swallow unexpected exceptions from background gate tasks
        for t in self.tasks:
            if t.done() and not t.cancelled():
                assert t.exception() is None, f"unexpected task exception: {t.exception()!r}"
        # Counters match model (no silent reset on open, no missed reset on recovery, no double-counted opens)
        assert b.consecutive == self.model_consecutive
        assert b.opens == self.model_opens
        # Single-prober mutual exclusion
        assert not self.probe_overlap
        assert self.active_probes <= 1
        # Event coherence: _closed is cleared iff _open is True
        assert b._closed.is_set() is (not b._open)
        # No stranded waiters: whenever closed, zero gate tasks remain pending
        pending = [t for t in self.tasks if not t.done()]
        if not b._open:
            assert pending == []
            assert self.opener_task is None
        else:
            assert self.opener_task is not None and not self.opener_task.done()
            assert not b.dead
        # Sticky death: once dead, stays dead and closed
        if self.ever_dead:
            assert b.dead and not b._open

    def teardown(self) -> None:
        try:

            async def _cleanup() -> None:
                for t in self.tasks:
                    if not t.done():
                        t.cancel()
                if self.tasks:
                    await asyncio.wait_for(
                        asyncio.gather(*self.tasks, return_exceptions=True),
                        timeout=5.0,
                    )

            self.loop.run_until_complete(_cleanup())
        finally:
            self.mp.undo()
            self.loop.close()


_BreakerStateMachine.TestCase.settings = settings(stateful_step_count=25)
TestBreakerStateMachine = pytest.mark.internals(pytest.mark.timeout(240)(_BreakerStateMachine.TestCase))


@pytest.mark.internals
def test_breaker_state_machine_exercises_open_and_death() -> None:
    """Guard against vacuous green: the stateful run must exercise both circuit-open and
    deadline-death transitions under the active Hypothesis profile."""
    if _BreakerStateMachine._runs == 0:
        run_state_machine_as_test(_BreakerStateMachine, settings=_BreakerStateMachine.TestCase.settings)
    assert _BreakerStateMachine._opened_count > 0, "state machine never opened the breaker"
    assert _BreakerStateMachine._died_count > 0, "state machine never reached breaker death"
