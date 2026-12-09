"""Circuit breaker invariants: probe-vs-row status consistency, single-prober lock,
waiter release, cancelled-prober handover, and sticky death."""

from __future__ import annotations

import asyncio
import contextvars
import time
import types
from typing import cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

import saturate.transport as transport
from saturate.http import HttpClient, Reply, Timeouts
from saturate.transport import Breaker, FatalTransportError, _read, _server_answered


@pytest.mark.internals
@given(
    status=st.integers(min_value=100, max_value=599),
    body=st.sampled_from([b'{"ok": true}', b"[1, 2]", b"null", b"<html>proxy</html>"]),
    ra=st.one_of(st.none(), st.just("5"), st.just("bad")),
)
def test_server_answered_matches_read_breaker_fail_for_all_statuses(status: int, body: bytes, ra: str | None):
    """A probe response closes the breaker iff the same response on a row does NOT count as a
    breaker failure — otherwise a proxy status would close the circuit only to reopen it."""
    headers = {} if ra is None else {"retry-after": ra}
    reply = Reply(status, headers, body)
    res = _read(reply)
    breaker_fail = not isinstance(res, dict) and res.breaker_fail
    assert _server_answered(reply) is (not breaker_fail)


class _BreakerStateMachine(RuleBasedStateMachine):
    """Stateful property test driving real `Breaker.gate` tasks over a controlled asyncio loop."""

    def __init__(self) -> None:
        super().__init__()
        self.loop = asyncio.new_event_loop()
        self.orig_sleep = asyncio.sleep
        self.now = 0.0
        self.threshold = 2
        # Large virtual durations keep real-clock `asyncio.wait_for` limits (>= 10 s) well above
        # step execution time so CI pauses never trigger spurious wall-clock timeouts.
        self.probe_interval = 10.0
        self.max_open_s = 100.0
        self.breaker = Breaker(
            threshold=self.threshold, probe_interval=self.probe_interval, max_open_s=self.max_open_s
        )
        self.mp = pytest.MonkeyPatch()
        self.mp.setattr(transport, "time", types.SimpleNamespace(monotonic=lambda: self.now, time=time.time))
        self.mp.setattr(transport.asyncio, "sleep", self._fake_sleep)

        self.probe_fut: asyncio.Future[Reply] | None = None
        self.sleep_fut: asyncio.Future[None] | None = None
        self.sleep_req = 0.0
        self.tasks: list[asyncio.Task[None]] = []
        self.opener_task: asyncio.Task[None] | None = None
        # ContextVar propagates across Python 3.10/3.11's `asyncio.wait_for` child tasks so
        # `opener_task` always names the outer `_run()` task in `self.tasks`.
        self._gate_task: contextvars.ContextVar[asyncio.Task[None] | None] = contextvars.ContextVar(
            "gate_task", default=None
        )
        self.results: list[str] = []
        self.ever_dead = False

        machine = self

        class _Client:
            timeouts = Timeouts()

            async def post(self, url, **kwargs) -> Reply:
                # Single-prober mutual exclusion: never two overlapping probes in flight
                assert machine.probe_fut is None or machine.probe_fut.done()
                machine.opener_task = machine._gate_task.get()
                fut: asyncio.Future[Reply] = machine.loop.create_future()
                machine.probe_fut = fut
                return await fut

        self.client = cast(HttpClient, _Client())

    async def _fake_sleep(self, seconds: float) -> None:
        self.opener_task = self._gate_task.get()
        self.sleep_req = seconds
        fut: asyncio.Future[None] = self.loop.create_future()
        self.sleep_fut = fut
        await fut

    def _settle(self) -> None:
        async def _spin() -> None:
            for _ in range(6):
                await self.orig_sleep(0)

        self.loop.run_until_complete(_spin())
        if not self.breaker._open:
            self.opener_task = None
        if self.breaker.dead:
            self.ever_dead = True

    @rule()
    def fail(self) -> None:
        self.breaker.fail()

    @rule()
    def ok(self) -> None:
        self.breaker.ok()

    @rule()
    def enter_gate(self) -> None:
        was_dead = self.breaker.dead

        async def _run() -> None:
            self._gate_task.set(asyncio.current_task())
            try:
                await self.breaker.gate(self.client, "http://x/v1/chat/completions", "m")
                self.results.append("passed")
            except FatalTransportError:
                self.results.append("fatal")
            except asyncio.CancelledError:
                self.results.append("cancelled")
                raise

        before = len(self.results)
        self.tasks.append(self.loop.create_task(_run()))
        self._settle()
        if was_dead:
            assert self.results[before:] == ["fatal"]

    @rule(answered=st.booleans(), dt=st.integers(0, 6).map(lambda k: k * 10.0))
    def finish_probe(self, answered: bool, dt: float) -> None:
        if self.probe_fut is not None and not self.probe_fut.done():
            self.now += dt
            fut = self.probe_fut
            self.probe_fut = None
            fut.set_result(Reply(200, {}, b'{"ok": 1}') if answered else Reply(503, {}, b"down"))
            self._settle()

    @rule(extra=st.integers(0, 4).map(lambda k: k * 10.0))
    def finish_sleep(self, extra: float) -> None:
        if self.sleep_fut is not None and not self.sleep_fut.done():
            self.now += self.sleep_req + extra
            fut = self.sleep_fut
            self.sleep_fut = None
            fut.set_result(None)
            self._settle()

    @rule()
    def cancel_opener(self) -> None:
        if self.opener_task is not None and not self.opener_task.done():
            old = self.opener_task
            self.probe_fut = None
            self.sleep_fut = None
            self.opener_task = None
            old.cancel()

            async def _drain() -> None:
                try:
                    await old
                except asyncio.CancelledError:
                    pass

            self.loop.run_until_complete(_drain())
            self._settle()

    @rule()
    def cancel_waiter(self) -> None:
        waiters = [t for t in self.tasks if not t.done() and t is not self.opener_task]
        if waiters:
            victim = waiters[0]
            victim.cancel()

            async def _drain() -> None:
                try:
                    await victim
                except asyncio.CancelledError:
                    pass

            self.loop.run_until_complete(_drain())
            self._settle()

    @rule(dt=st.integers(0, 5).map(lambda k: k * 10.0))
    def advance_clock(self, dt: float) -> None:
        self.now += dt

    @invariant()
    def breaker_invariants(self) -> None:
        b = self.breaker
        # Event coherence: _closed is cleared iff _open is True
        assert b._closed.is_set() is (not b._open)
        # No stranded waiters: whenever closed, zero gate tasks remain pending
        pending = [t for t in self.tasks if not t.done()]
        if not b._open:
            assert pending == []
        # Sticky death: once dead, stays dead and closed
        if self.ever_dead:
            assert b.dead and not b._open

    def teardown(self) -> None:
        try:

            async def _cleanup() -> None:
                for t in self.tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*self.tasks, return_exceptions=True)

            self.loop.run_until_complete(_cleanup())
        finally:
            self.mp.undo()
            self.loop.close()


_BreakerStateMachine.TestCase.settings = settings(max_examples=75, stateful_step_count=20, deadline=None)
TestBreakerStateMachine = pytest.mark.internals(_BreakerStateMachine.TestCase)
