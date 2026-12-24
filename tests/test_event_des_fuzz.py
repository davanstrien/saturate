"""Real-stack Hypothesis / HypoFuzz + Metamorphic verification for `saturate.controller_v2.EventAuto`.

Unlike offline mock drivers, Layer A & Layer B drive the ACTUAL shipped stack:
`AdaptiveClient -> AdaptiveLimiter -> _LimiterWireEvents -> Breaker -> call_endpoint -> EventAuto`
over `tests/des_sim.py`'s `VirtualClockLoop` + `SimulatedServer`, wrapped in an independent
`LedgerEventAuto` that checks attempt conservation, wire-admission bounds (including retries after
shrink), finite state, and `CONTRACT.md` §6 tick invariants after every single event.

Layer C fuzzes `EventAuto` directly as a deep stateful machine (including `NaN`/`inf`/extreme
clocks, out-of-order completions, cancels, outages, and `note_input_bound`).
Layer D verifies 4 metamorphic properties: cancel-neutrality, token-scale invariance,
timestamp-translation invariance, and overload fault monotonicity.
"""

from __future__ import annotations

import asyncio
import math
import os
import random
import types
from collections.abc import Callable
from typing import Any

from des_sim import (
    ServerSpec,
    SimulatedServer,
    TraceItem,
    VirtualClock,
    VirtualClockLoop,
    run_trace,
)
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)

import saturate.core as core_mod
import saturate.transport as transport_mod
from saturate.controller_v2 import (
    AttemptEvent,
    EventAuto,
    EventOutcome,
    _EpochWindow,
    _OverloadState,
    _safe_deadline,
)
from saturate.core import AdaptiveClient
from saturate.http import Timeouts
from saturate.transport import FatalTransportError, Request

_DEEP = bool(os.environ.get("SATURATE_DEEP"))
_EXAMPLES = 80 if _DEEP else 20


class LedgerEventAuto(EventAuto):
    """Independent attempt-ID conservation & invariant ledger wrapping shipped `EventAuto`."""

    def __init__(self, *, check_admission: bool = False, **kwargs: Any) -> None:
        self.live_starts = 0
        self.total_starts = 0
        self.total_completes = 0
        self.total_cancels = 0
        self.note_pause_calls = 0
        self._check_admission = check_admission
        self._breaker_ref: Any = None
        super().__init__(**kwargs)

    def reset(self) -> None:
        super().reset()
        self.live_starts = 0
        self.total_starts = 0
        self.total_completes = 0
        self.total_cancels = 0
        self.note_pause_calls = 0

    def _assert_invariants(self) -> None:
        self.check_invariants()
        assert self._in_flight == self.live_starts >= 0, (self._in_flight, self.live_starts)
        assert self.total_starts == self.total_completes + self.total_cancels + self.live_starts

    def on_start(self, now: float) -> int:
        if self._check_admission and (self._breaker_ref is None or not self._breaker_ref.is_open):
            assert self.live_starts < self._limit, (
                f"wire dispatch bypassed shrunk limit: live={self.live_starts} >= limit={self._limit}"
            )
            assert now + 1e-6 >= self.paused_until, (
                f"wire dispatch bypassed paused_until: now={now} < paused_until={self.paused_until}"
            )
        ep = super().on_start(now)
        self.live_starts += 1
        self.total_starts += 1
        self._assert_invariants()
        return ep

    def on_cancel(self, now: float, epoch: int) -> None:
        assert self.live_starts > 0, "cancel without live start"
        self.live_starts -= 1
        self.total_cancels += 1
        super().on_cancel(now, epoch)
        self._assert_invariants()

    def on_complete(
        self,
        now_or_event: float | AttemptEvent,
        epoch: object = -1,
        latency_s: float = 0.0,
        outcome: EventOutcome = "success",
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        retry_after_s: float | None = None,
        is_retry: bool = False,
    ) -> int:
        assert self.live_starts > 0, "complete without live start"
        self.live_starts -= 1
        self.total_completes += 1
        if isinstance(now_or_event, AttemptEvent):
            lim = super().on_complete(now_or_event)
        else:
            lim = super().on_complete(
                now_or_event,
                epoch,
                latency_s,
                outcome,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                retry_after_s=retry_after_s,
                is_retry=is_retry,
            )
        self._assert_invariants()
        return lim

    def note_pause(self, now: float) -> int:
        before = self._limit
        self.note_pause_calls += 1
        after = super().note_pause(now)
        assert after <= before, f"note_pause raised limit during outage: {before} -> {after}"
        self._assert_invariants()
        return after


def _concave_speed(max_seqs: int, peak_speed: float, knee: float) -> Callable[[int], float]:
    denom = 1.0 - math.exp(-max_seqs / knee)

    def speed(n: int) -> float:
        m = min(n, max_seqs)
        return peak_speed * (1.0 - math.exp(-m / knee)) / denom

    return speed


# --- Layer A: generative real-stack DES


@st.composite
def _event_des_cases(draw: st.DrawFn) -> dict[str, Any]:
    seed = draw(st.integers(min_value=0, max_value=10_000))
    rng = random.Random(seed)
    max_seqs = draw(st.sampled_from([2, 4, 8, 16, 32]))
    peak_speed = draw(st.floats(min_value=2.0, max_value=20.0))
    knee = draw(st.floats(min_value=1.0, max_value=float(max_seqs)))
    rl = draw(st.sampled_from([None, None, max(1, max_seqs // 2), max_seqs]))
    ra = draw(st.sampled_from([None, 0.25, 1.0, 3.0])) if rl is not None else None
    has_outage = draw(st.booleans())
    outages = ((rng.uniform(1.0, 5.0), rng.uniform(6.0, 9.0)),) if has_outage else ()
    poison_p = draw(st.sampled_from([0.0, 0.0, 0.08]))
    n_rows = draw(st.integers(min_value=12, max_value=45))
    min_lim = draw(st.sampled_from([1, 2]))
    max_lim = draw(st.sampled_from([8, 16, 32, 64]))
    init_lim = draw(st.integers(min_value=min_lim, max_value=min(16, max_lim)))
    token_mode = draw(st.sampled_from(["completion", "prompt", "tokenless", "mixed"]))

    trace: list[TraceItem] = []
    for i in range(n_rows):
        poison = 400 if rng.random() < poison_p else None
        if token_mode == "completion":
            pt, ct, rep = rng.randint(10, 200), rng.randint(20, 400), True
        elif token_mode == "prompt":
            pt, ct, rep = rng.randint(50, 1000), 0, True
        elif token_mode == "tokenless":
            pt, ct, rep = 0, 0, False
        else:
            rep = rng.random() < 0.7
            pt = rng.randint(0, 300) if rep else 0
            ct = rng.randint(0, 300) if rep else 0
        trace.append(
            TraceItem(
                idx=i,
                work=rng.uniform(0.15, 1.2),
                prompt_tokens=pt,
                completion_tokens=ct,
                tokens_reported=rep,
                status_override=poison,
            )
        )
    spec = ServerSpec(
        name=f"ev_fuzz_{seed}",
        max_seqs=max_seqs,
        speed_fn=_concave_speed(max_seqs, peak_speed, knee),
        rate_limit=rl,
        retry_after_s=ra,
        outages=outages,
    )
    return {
        "spec": spec,
        "trace": trace,
        "ctrl": LedgerEventAuto(min_limit=min_lim, max_limit=max_lim, initial=init_lim, seed=seed),
        "seed": seed,
    }


@settings(max_examples=_EXAMPLES, deadline=None)
@given(case=_event_des_cases())
def test_event_auto_real_stack_des_invariants(case: dict[str, Any]) -> None:
    ctrl: LedgerEventAuto = case["ctrl"]
    res = run_trace(
        case["spec"],
        case["trace"],
        window=ctrl,
        arm="event",
        read_timeout=30.0,
        seed=case["seed"],
    )
    assert res.ok + res.failed == len(case["trace"])
    assert ctrl.in_flight == 0
    assert ctrl.live_starts == 0
    assert ctrl.min_limit <= ctrl.limit <= ctrl.max_limit
    for i, t in enumerate(res.ticks):
        assert ctrl.min_limit <= t["limit"] <= ctrl.max_limit
        assert ctrl.min_limit <= t["next_limit"] <= ctrl.max_limit
        assert t["dt_s"] > 0
        if i + 1 < len(res.ticks):
            assert t["next_limit"] == res.ticks[i + 1]["limit"], (t, res.ticks[i + 1])
            if t["breaker_open"] and res.ticks[i + 1]["breaker_open"]:
                assert res.ticks[i + 1]["next_limit"] <= res.ticks[i + 1]["limit"]


# --- Layer B: stateful real-stack AdaptiveClient + EventAuto


class RealStackEventAutoMachine(RuleBasedStateMachine):
    """Drives real `AdaptiveClient(EventAuto)` + `Breaker` + `SimulatedServer` under
    `VirtualClockLoop`, mutating capacity, 429 walls, outages, speed, sink waits, and cancels."""

    def __init__(self) -> None:
        super().__init__()
        self._active_env = False

    def _patch_clocks(self, clock: VirtualClock) -> None:
        self._orig_core = core_mod.time
        self._orig_tr = transport_mod.time
        fake_time = types.SimpleNamespace(monotonic=clock.monotonic, time=clock.time)
        core_mod.time = fake_time  # type: ignore[assignment]
        transport_mod.time = fake_time  # type: ignore[assignment]

    def _unpatch_clocks(self) -> None:
        if hasattr(self, "_orig_core"):
            core_mod.time = self._orig_core
            transport_mod.time = self._orig_tr

    @initialize(
        seed=st.integers(min_value=0, max_value=9999),
        max_seqs=st.sampled_from([2, 4, 8, 16]),
        init_lim=st.sampled_from([2, 4, 8]),
        rl=st.sampled_from([None, 2, 4, 8]),
    )
    def setup_stack(self, seed: int, max_seqs: int, init_lim: int, rl: int | None) -> None:
        self.rng = random.Random(seed)
        self.clock = VirtualClock()
        self.loop = VirtualClockLoop(self.clock)
        asyncio.set_event_loop(self.loop)
        self._patch_clocks(self.clock)
        self._active_env = True

        self.trace: list[TraceItem] = []
        self.spec = ServerSpec(
            name=f"stateful_{seed}",
            max_seqs=max_seqs,
            speed_fn=_concave_speed(max_seqs, 10.0, max(1.0, max_seqs / 2.0)),
            rate_limit=rl,
            retry_after_s=0.5 if rl is not None else None,
        )
        self.server = SimulatedServer(self.spec, self.trace, self.clock)
        self.server.timeouts = Timeouts(read=15.0)
        self.ctrl = LedgerEventAuto(
            check_admission=True, min_limit=1, max_limit=32, initial=init_lim, seed=seed
        )
        self.client = AdaptiveClient(
            "http://sim.local",
            window=self.ctrl,
            read_timeout=15.0,
            retry_budget_s=20.0,
        )
        self.ctrl._breaker_ref = self.client.breaker
        self.client._client = self.server  # type: ignore[assignment]
        self.client.breaker.threshold = 4
        self.client.breaker.probe_interval = 1.0
        self.client.breaker.outage_timeout = 30.0
        self.loop.run_until_complete(self.client.__aenter__())

        self.submitted = 0
        self.completed_ok = 0
        self.completed_fail = 0
        self.cancelled = 0
        self.fatal = 0
        self.inflight_tasks: set[asyncio.Task[None]] = set()
        self.all_tasks: list[asyncio.Task[None]] = []
        self._spin()

    def _spin(self, turns: int = 32) -> None:
        async def _go() -> None:
            for _ in range(turns):
                await asyncio.sleep(0)

        self.loop.run_until_complete(_go())

    def _advance(self, dt: float) -> None:
        async def _go() -> None:
            await asyncio.sleep(dt)
            for _ in range(32):
                await asyncio.sleep(0)

        self.loop.run_until_complete(_go())

    async def _run_row(self, item: TraceItem) -> None:
        task = asyncio.current_task()
        try:
            resp, err = await self.client.send(Request(route=self.spec.route, json={"idx": item.idx}))
            if err is None and resp is not None:
                self.completed_ok += 1
            else:
                self.completed_fail += 1
        except asyncio.CancelledError:
            self.cancelled += 1
        except FatalTransportError:
            self.fatal += 1
        finally:
            if task is not None:
                self.inflight_tasks.discard(task)

    @rule(count=st.integers(min_value=1, max_value=6))
    def submit_rows(self, count: int) -> None:
        if self.client.breaker.dead:
            return
        for _ in range(count):
            idx = self.submitted
            item = TraceItem(
                idx=idx,
                work=self.rng.uniform(0.1, 1.0),
                prompt_tokens=self.rng.randint(10, 120),
                completion_tokens=self.rng.randint(20, 200),
                tokens_reported=True,
                status_override=400 if self.rng.random() < 0.08 else None,
            )
            self.trace.append(item)
            self.submitted += 1
            t = self.loop.create_task(self._run_row(item))
            self.inflight_tasks.add(t)
            self.all_tasks.append(t)
        self._spin()

    @rule(dt=st.sampled_from([0.2, 0.5, 1.0, 2.0, 4.0]))
    def advance_clock(self, dt: float) -> None:
        self._advance(dt)

    @rule(dur=st.sampled_from([0.5, 2.0, 5.0]))
    def outage(self, dur: float) -> None:
        el = self.clock.now - self.server.t0
        self.server.inject_outage(el, el + dur)

    @rule(
        cap=st.sampled_from([None, 1, 2, 4, 8]),
        ra=st.sampled_from([None, 0.2, 1.0]),
    )
    def shift_rl(self, cap: int | None, ra: float | None) -> None:
        self.server.set_capacity(self.spec.max_seqs, cap, ra if cap is not None else None)
        self._spin()

    @rule(max_seqs=st.sampled_from([1, 2, 4, 8, 16]))
    def shift_cap(self, max_seqs: int) -> None:
        self.server.set_capacity(max_seqs, self.spec.rate_limit, self.spec.retry_after_s)
        self._spin()

    @precondition(lambda self: len(self.inflight_tasks) > 0)
    @rule()
    def cancel_one(self) -> None:
        t = self.rng.choice(list(self.inflight_tasks))
        t.cancel()
        self._spin(64)

    @invariant()
    def check_all(self) -> None:
        lim = self.client.limiter
        we = lim._wire_events
        assert we is not None
        assert self.ctrl.in_flight == self.ctrl.live_starts == we._live_wire >= 0, (
            self.ctrl.in_flight,
            self.ctrl.live_starts,
            we._live_wire,
        )
        assert 0 <= lim.active <= we._live_wire, (lim.active, we._live_wire)
        assert lim.inflight <= len(self.inflight_tasks), (lim.inflight, len(self.inflight_tasks))
        assert (
            self.completed_ok
            + self.completed_fail
            + self.cancelled
            + self.fatal
            + len(self.inflight_tasks)
            == self.submitted
        )
        ticks = lim.ticks
        for i, tk in enumerate(ticks):
            assert self.ctrl.min_limit <= tk["limit"] <= self.ctrl.max_limit
            assert self.ctrl.min_limit <= tk["next_limit"] <= self.ctrl.max_limit
            assert 0.0 <= tk["paused_s"] <= tk["dt_s"] + 0.05, tk
            for d in tk["decisions"]:
                assert d["t"] <= tk["t"] + 0.02, (d, tk)
            if i + 1 < len(ticks):
                assert tk["next_limit"] == ticks[i + 1]["limit"], (tk, ticks[i + 1])

    def teardown(self) -> None:
        if not self._active_env:
            return
        try:
            for t in list(self.inflight_tasks):
                t.cancel()
            for _ in range(120):
                if all(t.done() for t in self.all_tasks):
                    break
                self._advance(1.0)
            self.loop.run_until_complete(self.client.__aexit__(None, None, None))
            assert self.ctrl.in_flight == 0
            assert self.ctrl.live_starts == 0
            assert self.client.limiter.inflight == 0
            assert self.client.limiter._wire_events is not None
            assert self.client.limiter._wire_events._live_wire == 0
        finally:
            self._unpatch_clocks()
            self.loop.close()
            self._active_env = False


TestRealStackEventAuto = RealStackEventAutoMachine.TestCase
TestRealStackEventAuto.settings = settings(
    max_examples=30 if _DEEP else 12,
    stateful_step_count=35 if _DEEP else 20,
    deadline=None,
)


# --- Layer C: direct deep EventAuto state machine


class DirectEventAutoMachine(RuleBasedStateMachine):
    """Deep fuzzing of shipped `EventAuto` including NaN/inf/extreme clocks & edge inputs."""

    def __init__(self) -> None:
        super().__init__()
        self.ctrl = EventAuto(min_limit=1, max_limit=64, initial=8, seed=0)
        self.live: list[int] = []
        self.t = 0.0

    @initialize(
        lo=st.integers(min_value=1, max_value=4),
        span=st.integers(min_value=0, max_value=128),
        init=st.integers(min_value=1, max_value=132),
        seed=st.integers(min_value=0, max_value=100),
    )
    def init_ctrl(self, lo: int, span: int, init: int, seed: int) -> None:
        self.ctrl = EventAuto(min_limit=lo, max_limit=lo + span, initial=init, seed=seed)
        self.live = []
        self.t = 0.0

    @rule(dt=st.sampled_from([0.0, 0.01, 0.25, 1.0, 5.0, 20.0, -1.0, float("nan"), float("inf")]))
    def start_req(self, dt: float) -> None:
        now = self.t + dt if math.isfinite(dt) else dt
        if math.isfinite(now) and now > self.t:
            self.t = now
        ep = self.ctrl.on_start(now)
        self.live.append(ep)

    @precondition(lambda self: len(self.live) > 0)
    @rule(
        dt=st.floats(min_value=0.0, max_value=8.0, allow_nan=False, allow_infinity=False),
        lat=st.sampled_from([0.0, 0.05, 0.5, 2.0, -1.0, float("nan"), float("inf")]),
        outcome=st.sampled_from(["success", "rate_limited", "server_error", "client_error"]),
        pt=st.sampled_from([None, 0, 50, 5000]),
        ct=st.sampled_from([None, 0, 100, 10000]),
        ra=st.sampled_from([None, 0.0, 0.5, 10.0, 99999.0, -5.0, float("nan"), float("inf")]),
        is_retry=st.booleans(),
        from_front=st.booleans(),
    )
    def complete_req(
        self,
        dt: float,
        lat: float,
        outcome: EventOutcome,
        pt: int | None,
        ct: int | None,
        ra: float | None,
        is_retry: bool,
        from_front: bool,
    ) -> None:
        self.t += dt
        ep = self.live.pop(0 if from_front else -1)
        self.ctrl.on_complete(
            self.t,
            ep,
            lat,
            outcome,
            prompt_tokens=pt,
            completion_tokens=ct,
            retry_after_s=ra,
            is_retry=is_retry,
        )

    @precondition(lambda self: len(self.live) > 0)
    @rule(dt=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False))
    def cancel_req(self, dt: float) -> None:
        self.t += dt
        ep = self.live.pop()
        self.ctrl.on_cancel(self.t, ep)

    @rule(dt=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False))
    def pause_or_input_bound(self, dt: float) -> None:
        self.t += dt
        before = self.ctrl.limit
        after = self.ctrl.note_pause(self.t)
        assert after <= before
        self.ctrl.note_input_bound(self.t)

    @invariant()
    def direct_invariants(self) -> None:
        c = self.ctrl
        c.check_invariants()
        assert c.in_flight == len(self.live)


TestDirectEventAuto = DirectEventAutoMachine.TestCase
TestDirectEventAuto.settings = settings(
    max_examples=100 if _DEEP else 35,
    stateful_step_count=60 if _DEEP else 30,
    deadline=None,
)


# --- Layer D: 4 Metamorphic properties


def _drive_waves(
    *,
    scale_k: int = 1,
    t_offset: float = 0.0,
    inject_cancels: bool = False,
    inject_429_at: int | None = None,
    seed: int = 7,
) -> list[tuple[int, str, str]]:
    c = EventAuto(min_limit=1, max_limit=64, initial=8, seed=seed)
    t = t_offset
    traj: list[tuple[int, str, str]] = []
    for wave in range(18):
        n = c.limit
        eps = [c.on_start(t) for _ in range(n)]
        if inject_cancels:
            # Instantaneous start+cancel at same timestamp must be neutral to busy_s, area & cohort
            for _ in range(2):
                ce = c.on_start(t)
                c.on_cancel(t, ce)
        lat = 0.27 if n <= 16 else 0.27 * (n / 16.0)
        t += lat
        for j, ep in enumerate(eps):
            if inject_429_at is not None and wave == inject_429_at and j == 0:
                c.on_complete(t, ep, lat, "rate_limited")
            else:
                c.on_complete(
                    t,
                    ep,
                    lat,
                    "success",
                    prompt_tokens=20 * scale_k,
                    completion_tokens=80 * scale_k,
                )
        traj.append((c.limit, c.phase, c.last_reason))
        if c.paused_until > t:
            t = c.paused_until + 0.01
    return traj


@given(scale_k=st.integers(min_value=1, max_value=100), seed=st.integers(min_value=0, max_value=20))
def test_metamorphic_token_scale_invariance(scale_k: int, seed: int) -> None:
    """Multiplying prompt & completion tokens by any positive k produces IDENTICAL decisions."""
    base = _drive_waves(scale_k=1, seed=seed)
    scaled = _drive_waves(scale_k=scale_k, seed=seed)
    assert scaled == base


@given(
    offset=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=20),
)
def test_metamorphic_timestamp_translation_invariance(offset: float, seed: int) -> None:
    """Shifting all monotonic timestamps by +offset produces IDENTICAL decisions."""
    base = _drive_waves(t_offset=0.0, seed=seed)
    shifted = _drive_waves(t_offset=offset, seed=seed)
    assert shifted == base


@given(seed=st.integers(min_value=0, max_value=20))
def test_metamorphic_cancel_neutrality(seed: int) -> None:
    """Zero-duration cancelled attempts do not alter throughput evaluation or limits."""
    base = _drive_waves(inject_cancels=False, seed=seed)
    with_cancels = _drive_waves(inject_cancels=True, seed=seed)
    assert with_cancels == base


@given(wave_idx=st.integers(min_value=0, max_value=15), seed=st.integers(min_value=0, max_value=20))
def test_metamorphic_fault_monotonicity(wave_idx: int, seed: int) -> None:
    """Injecting a bare 429 never yields a strictly higher limit at that wave."""
    clean = _drive_waves(inject_429_at=None, seed=seed)
    faulted = _drive_waves(inject_429_at=wave_idx, seed=seed)
    assert faulted[wave_idx][0] <= clean[wave_idx][0]


# --- Layer E: Encapsulated Component State Machines (_EpochWindow & _OverloadState)


class EpochWindowMachine(RuleBasedStateMachine):
    """Fuzzes `_EpochWindow` directly under extreme floats, NaN/inf, overflow, and mixed tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.win = _EpochWindow()

    @rule(
        dt=st.sampled_from([0.0, 1e-9, 0.25, 2.0, 1e308, -1.0, float("nan"), float("inf")]),
        in_flight=st.integers(min_value=0, max_value=512),
    )
    def accumulate(self, dt: float, in_flight: int) -> None:
        self.win.accumulate_time(dt, in_flight)

    @rule(
        is_cohort=st.booleans(),
        lat=st.sampled_from([0.0, 1e-6, 0.2, 5.0, 1e308, -1.0, float("nan"), float("inf")]),
        pt=st.sampled_from([None, 0, -5, 100, 10**9]),
        ct=st.sampled_from([None, 0, -5, 200, 10**9]),
    )
    def record(self, is_cohort: bool, lat: float, pt: int | None, ct: int | None) -> None:
        self.win.record_success(
            is_cohort=is_cohort,
            latency_s=lat,
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    @rule(in_flight=st.integers(min_value=0, max_value=64))
    def reset_win(self, in_flight: int) -> None:
        prev_ep = self.win.epoch
        self.win.reset(in_flight=in_flight)
        assert self.win.epoch == prev_ep + 1
        assert self.win.had_old_inflight is (in_flight > 0)

    @invariant()
    def window_invariants(self) -> None:
        w = self.win
        assert 0 <= w.work_n <= w.cohort_ok <= w.all_ok
        assert math.isfinite(w.busy_s) and w.busy_s >= 0.0
        assert math.isfinite(w.area) and w.area >= 0.0
        assert math.isfinite(w.work_tok) and w.work_tok >= 0.0
        assert math.isfinite(w.work_lat) and w.work_lat >= 0.0
        r = w.reading()
        if r is not None:
            assert math.isfinite(r.rate) and r.rate > 0.0
            assert r.metric in ("weighted_tokens", "rows")
            assert math.isfinite(r.avg_inflight) and r.avg_inflight >= 0.0
            assert r.cohort_completions == w.cohort_ok > 0
            assert r.window_busy_s == w.busy_s > 0.0
            if r.metric == "weighted_tokens":
                assert r.mean_latency_s is not None and r.mean_latency_s > 0.0
                assert r.mean_work_tokens is not None and r.mean_work_tokens > 0.0
                expected = r.avg_inflight * r.mean_work_tokens / r.mean_latency_s
                if math.isfinite(expected):
                    assert math.isclose(r.rate, expected, rel_tol=1e-9)


TestEpochWindow = EpochWindowMachine.TestCase
TestEpochWindow.settings = settings(
    max_examples=100 if _DEEP else 35,
    stateful_step_count=50 if _DEEP else 25,
    deadline=None,
)


class OverloadStateMachine(RuleBasedStateMachine):
    """Fuzzes `_OverloadState` directly: pacing isolation, drain-pause accumulation bounds,
    ceiling expiry, and breaker-pause clearing."""

    def __init__(self) -> None:
        super().__init__()
        self.ov = _OverloadState()
        self.lo = 1
        self.hi = 64
        self.t = 0.0
        self.t0 = 0.0

    @initialize(
        lo=st.integers(min_value=1, max_value=8),
        span=st.integers(min_value=0, max_value=128),
        t0=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    )
    def init_ov(self, lo: int, span: int, t0: float) -> None:
        self.ov = _OverloadState()
        self.lo = lo
        self.hi = lo + span
        self.t = t0
        self.t0 = t0

    @rule(
        dt=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        limit=st.integers(min_value=1, max_value=128),
    )
    def advance_and_pace(self, dt: float, limit: int) -> None:
        prev = self.t
        self.t += dt
        self.ov.record_drain_pause_dt(prev, self.t)
        acc_before = self.ov.paused_acc_s
        self.ov.consume_pace_on_start(self.t, limit)
        # Pacing NEVER adds to drain-pause accumulator!
        assert self.ov.paused_acc_s == acc_before

    @rule(
        pause_dur=st.floats(min_value=0.0, max_value=60.0, allow_nan=False, allow_infinity=False),
        pace_n=st.integers(min_value=0, max_value=32),
        ceil_val=st.integers(min_value=1, max_value=200),
        ceil_dur=st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False),
        from_5xx=st.booleans(),
    )
    def inject_overload(
        self, pause_dur: float, pace_n: int, ceil_val: int, ceil_dur: float, from_5xx: bool
    ) -> None:
        dl = _safe_deadline(self.t, pause_dur)
        if dl is not None:
            self.ov.drain_pause_until = max(self.ov.drain_pause_until, dl)
        self.ov.pace_tokens = pace_n
        self.ov.ceiling = ceil_val
        cdl = _safe_deadline(self.t, ceil_dur)
        if cdl is not None:
            self.ov.ceiling_until = cdl
        self.ov.ceiling_from_5xx = from_5xx
        bdl = _safe_deadline(self.t, max(2.0, pause_dur))
        if bdl is not None:
            self.ov.backoff_until = bdl

    @rule(dt=st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False))
    def breaker_pause(self, dt: float) -> None:
        prev = self.t
        self.t += dt
        self.ov.record_drain_pause_dt(prev, self.t)
        was_5xx = self.ov.ceiling_from_5xx
        in_bo = self.t < self.ov.backoff_until
        self.ov.clear_on_breaker_pause(self.t)
        assert self.ov.drain_pause_until == float("-inf")
        assert self.ov.pace_until == float("-inf")
        assert self.ov.pace_tokens == 0
        assert self.ov.consec_fresh_5xx == 0
        if was_5xx or in_bo:
            assert self.ov.ceiling is None

    @invariant()
    def overload_invariants(self) -> None:
        ov = self.ov
        assert ov.pace_tokens >= 0
        assert ov.consec_fresh_5xx >= 0
        assert not math.isnan(ov.paused_until)
        assert not (math.isinf(ov.paused_until) and ov.paused_until > 0.0)
        assert ov.paused_until == max(ov.drain_pause_until, ov.pace_until)
        assert 0.0 <= ov.paused_acc_s <= (self.t - self.t0) + 1e-6
        cap = ov.cap(self.t, self.lo, self.hi)
        assert self.lo <= cap <= self.hi


TestOverloadState = OverloadStateMachine.TestCase
TestOverloadState.settings = settings(
    max_examples=100 if _DEEP else 35,
    stateful_step_count=50 if _DEEP else 25,
    deadline=None,
)
