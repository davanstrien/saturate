"""Hypothesis generative + stateful verification on the virtual-clock DES stack.

Layer A draws realistic and adversarial end-to-end server regimes (capacity curves, latency
profiles, token wire shapes, poison rows, transport drops, 429 walls, outages, timeouts, and
input-bound backlog/sink waits) and drives the REAL `AdaptiveClient -> AdaptiveLimiter ->
Breaker -> call_endpoint -> Auto` stack through `tests/des_sim.py`.

Layer B runs a live `AdaptiveClient` + `SimulatedServer` under a Hypothesis state machine,
interleaving submissions, virtual-clock advances, outages, rate-limit/speed/sink/capacity
mutations, and mid-flight cancellations while checking conservation, occupancy, and tick
contract invariants after every step.
"""

from __future__ import annotations

import asyncio
import math
import os
import random
import types
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import pytest
from des_sim import (
    ServerSpec,
    SimResult,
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
from saturate.controller import Auto, Trial
from saturate.core import AdaptiveClient
from saturate.http import Timeouts
from saturate.telemetry import Tick
from saturate.transport import Request

_DEEP = bool(os.environ.get("SATURATE_DEEP"))
_EXAMPLES = 200 if _DEEP else 20


@dataclass(frozen=True, slots=True)
class Regime:
    spec: ServerSpec
    trace: list[TraceItem]
    auto: Auto
    seed: int
    read_timeout: float
    backlog: int | None
    sink_wait_s: float

    def __repr__(self) -> str:
        return (
            f"Regime(name={self.spec.name!r}, n={len(self.trace)}, max_seqs={self.spec.max_seqs}, "
            f"rl={self.spec.rate_limit}, ra={self.spec.retry_after_s}, init={self.auto.initial}, "
            f"backlog={self.backlog}, sink={self.sink_wait_s}, seed={self.seed})"
        )


def _concave_speed(max_seqs: int, peak_speed: float, knee: float) -> Callable[[int], float]:
    denom = 1.0 - math.exp(-max_seqs / knee)

    def speed(n: int) -> float:
        m = min(n, max_seqs)
        return peak_speed * (1.0 - math.exp(-m / knee)) / denom

    return speed


def _token_profile(shape: str, i: int, n_rows: int, rng: random.Random) -> tuple[int, int, bool]:
    """(prompt_tokens, completion_tokens, tokens_reported) for one trace row."""
    prompt = rng.randint(20, 400)
    completion = rng.randint(10, 160)
    if shape == "completion":
        return prompt, completion, True
    if shape == "prompt_only":
        return prompt, 0, True
    if shape == "tokenless":
        return prompt, completion, False
    if shape == "explicit_zero":
        return 0, 0, True
    if shape == "switch_completion_to_prompt":
        return (prompt, completion, True) if i < n_rows // 2 else (prompt, 0, True)
    return (prompt, completion, True) if i < n_rows // 2 else (prompt, completion, False)


@st.composite
def server_regimes(draw: Any) -> Regime:
    """A realistic or adversarial end-to-end serving regime."""
    max_seqs = draw(st.integers(1, 128))
    shape = draw(st.sampled_from(["concave", "linear", "flat_knee", "falling_preemption"]))
    unit = draw(st.sampled_from([0.5, 1.0, 2.0]))
    speed_fn: Callable[[int], float]
    if shape == "linear":

        def speed_fn(n: int) -> float:
            return min(n, max_seqs) * unit

    elif shape == "concave":
        peak = max_seqs * unit * draw(st.sampled_from([0.75, 1.0, 1.25]))
        knee = draw(st.integers(1, max_seqs))
        speed_fn = _concave_speed(max_seqs, peak, knee)
    elif shape == "flat_knee":
        flat_knee = draw(st.integers(1, max_seqs))

        def speed_fn(n: int) -> float:
            return min(n, flat_knee) * unit

    else:
        preempt_knee = draw(st.integers(max(1, max_seqs // 8), max(1, max_seqs // 2)))
        penalty = draw(st.sampled_from([0.02, 0.05, 0.1]))

        def speed_fn(n: int) -> float:
            m = min(n, max_seqs)
            base = min(m, preempt_knee) * unit
            return base / (1.0 + penalty * max(0, m - preempt_knee))

    kv_budget = None if draw(st.booleans()) else draw(st.integers(1, max(1, max_seqs)))

    token_shape = draw(
        st.sampled_from(
            [
                "completion",
                "prompt_only",
                "tokenless",
                "explicit_zero",
                "switch_completion_to_prompt",
                "switch_completion_to_tokenless",
            ]
        )
    )
    route = (
        "/chat/completions"
        if token_shape in ("completion", "switch_completion_to_prompt", "switch_completion_to_tokenless")
        else draw(st.sampled_from(["/embeddings", "/v1/decisions"]))
        if token_shape == "prompt_only"
        else draw(st.sampled_from(["/chat/completions", "/embeddings"]))
    )

    n_rows = draw(st.integers(4, 24))
    trace_seed = draw(st.integers(0, 2**16))
    rng = random.Random(trace_seed)
    latency_profile = draw(st.sampled_from(["uniform", "bimodal", "slow_wave"]))
    if latency_profile == "uniform":
        lo = draw(st.sampled_from([0.05, 0.2, 0.5, 1.0]))
        hi = lo * draw(st.sampled_from([1.5, 3.0, 6.0]))
        works = [rng.uniform(lo, hi) for _ in range(n_rows)]
    elif latency_profile == "bimodal":
        p_slow = draw(st.sampled_from([0.15, 0.3, 0.5]))
        fast_s = draw(st.sampled_from([0.05, 0.2, 0.4]))
        slow_s = draw(st.sampled_from([1.0, 2.5, 5.0]))
        works = [
            slow_s * rng.uniform(0.8, 1.2) if rng.random() < p_slow else fast_s * rng.uniform(0.8, 1.2)
            for _ in range(n_rows)
        ]
    else:
        fast_s = draw(st.sampled_from([0.05, 0.2, 0.5]))
        slow_s = draw(st.sampled_from([1.0, 3.0, 6.0]))
        works = [slow_s if n_rows // 3 <= i < (2 * n_rows) // 3 else fast_s for i in range(n_rows)]

    poison_status = draw(st.sampled_from([None, None, 400, 422]))
    poison_every = draw(st.sampled_from([3, 4, 5]))
    poisoned = {i for i in range(n_rows) if (i + 1) % poison_every == 0} if poison_status else set()
    drop_mode = draw(st.sampled_from(["none", "none", "once", "twice", "always"]))
    drop_idx = (n_rows - 1) if (n_rows - 1) not in poisoned else max(0, n_rows - 2)
    drop_times = {"none": 0, "once": 1, "twice": 2, "always": 5}[drop_mode]

    trace: list[TraceItem] = []
    for i in range(n_rows):
        prompt, completion, reported = _token_profile(token_shape, i, n_rows, rng)
        trace.append(
            TraceItem(
                idx=i,
                work=max(0.02, works[i]),
                prompt_tokens=prompt,
                completion_tokens=completion,
                kv_blocks=1,
                tokens_reported=reported,
                status_override=poison_status if i in poisoned else None,
                drop_connection=(drop_idx == i and drop_times > 0),
                drop_times=drop_times if drop_idx == i else 1,
            )
        )

    rate_mode = draw(st.sampled_from(["none", "bare_429", "retry_after_429"]))
    rate_limit: int | None = None
    retry_after_s: float | None = None
    if rate_mode == "bare_429":
        rate_limit = draw(st.integers(1, max(1, min(max_seqs, 32))))
    elif rate_mode == "retry_after_429":
        rate_limit = draw(st.integers(1, max(1, min(max_seqs, 32))))
        retry_after_s = draw(st.sampled_from([0.25, 0.5, 1.0, 2.0, 4.0]))
    rate_limit_schedule: tuple[tuple[float, int], ...] = ()
    if draw(st.booleans()):
        at_s = draw(st.sampled_from([1.0, 3.0, 5.0, 10.0]))
        new_rl = draw(st.integers(1, max(1, min(max_seqs, 32))))
        rate_limit_schedule = ((at_s, new_rl),)

    outages: tuple[tuple[float, float], ...] = ()
    if draw(st.booleans()):
        start = draw(st.sampled_from([0.5, 2.0, 5.0, 10.0]))
        duration = draw(st.sampled_from([1.0, 3.0, 8.0, 20.0]))
        outages = ((start, start + duration),)

    read_timeout = draw(st.sampled_from([0.05, 0.2, 0.5, 1.0, 2.0])) if draw(st.booleans()) else 300.0

    backlog: int | None = None
    sink_wait_s = 0.0
    if draw(st.booleans()):
        backlog = draw(st.sampled_from([2, 4, 8, 16, 32]))
        sink_wait_s = draw(st.sampled_from([0.0, 0.0, 0.1, 0.3, 0.8]))

    min_limit = draw(st.sampled_from([1, 1, 2, 4, 8]))
    max_limit = draw(st.sampled_from([16, 32, 64, 128, 256]))
    initial = draw(st.sampled_from([1, 2, 4, 8, 16, 32, 64, 128]))
    auto = Auto(
        initial=initial,
        min_limit=min_limit,
        max_limit=max_limit,
        seed=draw(st.integers(0, 1000)),
    )
    spec = ServerSpec(
        name=f"fuzz_{shape}_{latency_profile}_{token_shape}",
        max_seqs=max_seqs,
        speed_fn=speed_fn,
        kv_budget=kv_budget,
        rate_limit=rate_limit,
        rate_limit_schedule=rate_limit_schedule,
        retry_after_s=retry_after_s,
        outages=outages,
        route=route,
    )
    return Regime(
        spec=spec,
        trace=trace,
        auto=auto,
        seed=draw(st.integers(0, 2**16)),
        read_timeout=read_timeout,
        backlog=backlog,
        sink_wait_s=sink_wait_s,
    )


def _assert_ticks_contract(ticks: tuple[Tick, ...] | list[Tick], auto: Auto) -> None:
    for i, t in enumerate(ticks):
        assert auto.min <= t["limit"] <= auto.max, (auto.min, t, auto.max)
        assert auto.min <= t["next_limit"] <= auto.max, (auto.min, t, auto.max)
        assert t["dt_s"] > 0, t
        assert t["active"] is not None, t
        assert 0 <= t["active"] <= t["inflight"], t
        if t["breaker_open"]:
            assert t["reason"] == "hold:breaker", t
            assert t["next_limit"] <= t["limit"], t
        if t["bound_by"] in ("source", "prep", "sink") and t["reason"] == "hold:input_bound":
            assert t["next_limit"] == t["limit"], t
        if i + 1 < len(ticks):
            assert t["next_limit"] == ticks[i + 1]["limit"], (t, ticks[i + 1])


def _independent_above(ceiling: int) -> int:
    """Independent reference formula for the permitted probe cap past a met ceiling (+1/8, min +1)."""
    return max(ceiling + 1, ceiling * 9 // 8)


def _assert_no_leaks(res: SimResult) -> None:
    assert res.ok + res.failed == res.rows, res
    assert res.final_inflight == 0, res
    assert res.final_active == 0, res
    assert res.server_active == 0, res
    assert res.server_waiting == 0, res
    assert not res.server_timer_pending, res


@settings(max_examples=_EXAMPLES, deadline=None)
@given(server_regimes())
def test_des_fuzz_generated_regimes_universal_invariants(regime: Regime) -> None:
    open_trial_at: float | None = None
    open_trial_bound: float = 0.0

    def track_trials(rec: Tick, server: SimulatedServer, clock: VirtualClock) -> None:
        nonlocal open_trial_at, open_trial_bound
        phase = regime.auto.state.phase
        if isinstance(phase, Trial):
            if open_trial_at is None:
                open_trial_at = float(rec["t"])
                settle_span = max(
                    6.0, 2.0 * max(phase.latency_s, phase.inconclusive_latency_s) * max(1.0, phase.widen)
                )
                open_trial_bound = max(60.0, 4.0 * settle_span + 40.0 + regime.sink_wait_s * 10.0)
            else:
                elapsed = float(rec["t"]) - open_trial_at
                assert elapsed <= open_trial_bound, (
                    f"Trial stayed open for {elapsed:.1f}s (> {open_trial_bound:.1f}s): "
                    f"tick={rec}, phase={phase}"
                )
        else:
            open_trial_at = None

    res = run_trace(
        regime.spec,
        regime.trace,
        regime.auto,
        arm="auto_fuzz",
        seed=regime.seed,
        read_timeout=regime.read_timeout,
        backlog=regime.backlog,
        sink_wait_s=regime.sink_wait_s,
        on_tick_hook=track_trials,
    )
    _assert_no_leaks(res)
    _assert_ticks_contract(res.ticks, regime.auto)


# --- Dedicated generative properties -------------------------------------------------------


@st.composite
def sustained_trial_regimes(draw: Any) -> Regime:
    """Sustained workloads guaranteed to open AND complete at least one Trial (verifying true
    phase entry & exit liveness under concave/flat/backlog/sink-wait conditions)."""
    max_seqs = draw(st.sampled_from([8, 16, 32]))
    initial = draw(st.sampled_from([4, 8, 16]))
    work_s = draw(st.sampled_from([0.5, 1.0, 1.5]))
    mode = draw(st.sampled_from(["normal", "backlog_capped", "sink_wait"]))
    backlog = initial if mode == "backlog_capped" else None
    sink_wait_s = 0.4 if mode == "sink_wait" else 0.0
    n_rows = max(320, max_seqs * 24)
    rng = random.Random(draw(st.integers(0, 2**16)))
    trace = [
        TraceItem(
            idx=i,
            work=work_s * rng.uniform(0.85, 1.15),
            prompt_tokens=150,
            completion_tokens=80,
            tokens_reported=True,
        )
        for i in range(n_rows)
    ]
    spec = ServerSpec(
        name=f"fuzz_trial_liveness_{mode}",
        max_seqs=max_seqs,
        speed_fn=lambda n, ms=max_seqs: float(min(n, ms)),
    )
    auto = Auto(initial=initial, min_limit=1, max_limit=max(64, initial * 4), seed=draw(st.integers(0, 1000)))
    return Regime(
        spec=spec,
        trace=trace,
        auto=auto,
        seed=draw(st.integers(0, 2**16)),
        read_timeout=300.0,
        backlog=backlog,
        sink_wait_s=sink_wait_s,
    )


@settings(max_examples=120 if _DEEP else 15, deadline=None)
@given(sustained_trial_regimes())
def test_des_fuzz_sustained_trials_always_open_and_terminate(regime: Regime) -> None:
    """Non-vacuous Trial liveness: every sustained regime actually opens at least one Trial
    and exits it via a real phase transition within a tight parameter-scaled bound."""
    in_trial = False
    trial_opened_at = 0.0
    trial_bound = 0.0
    trials_opened = 0
    trials_exited = 0

    def check_trial_phase(rec: Tick, server: SimulatedServer, clock: VirtualClock) -> None:
        nonlocal in_trial, trial_opened_at, trial_bound, trials_opened, trials_exited
        phase = regime.auto.state.phase
        now_in_trial = isinstance(phase, Trial)
        if now_in_trial and not in_trial:
            in_trial = True
            trials_opened += 1
            trial_opened_at = float(rec["t"])
            settle_span = max(
                6.0, 2.0 * max(phase.latency_s, phase.inconclusive_latency_s) * max(1.0, phase.widen)
            )
            trial_bound = max(30.0, 3.0 * settle_span + 20.0)
        elif now_in_trial and in_trial:
            elapsed = float(rec["t"]) - trial_opened_at
            assert elapsed <= trial_bound, (
                f"Trial wedged for {elapsed:.1f}s (> {trial_bound:.1f}s): tick={rec}, phase={phase}"
            )
        elif not now_in_trial and in_trial:
            in_trial = False
            trials_exited += 1

    res = run_trace(
        regime.spec,
        regime.trace,
        regime.auto,
        arm="auto_liveness",
        seed=regime.seed,
        read_timeout=regime.read_timeout,
        backlog=regime.backlog,
        sink_wait_s=regime.sink_wait_s,
        on_tick_hook=check_trial_phase,
    )
    _assert_no_leaks(res)
    _assert_ticks_contract(res.ticks, regime.auto)
    assert trials_opened >= 1 and trials_exited >= 1, (trials_opened, trials_exited, res.reason_counts)


@dataclass(frozen=True, slots=True)
class _RetryAfterRegime:
    spec: ServerSpec
    trace: list[TraceItem]
    auto: Auto
    seed: int
    retry_after_s: float

    def __repr__(self) -> str:
        return (
            f"_RetryAfterRegime(n={len(self.trace)}, init={self.auto.initial}, "
            f"ra={self.retry_after_s}, seed={self.seed})"
        )


@st.composite
def retry_after_regimes(draw: Any) -> _RetryAfterRegime:
    """Armed full-window workload hitting long 429 Retry-After sleeps (>= 8 s > 6 s stall
    horizon), guaranteeing >= 3 consecutive parked ticks spanning past the stall threshold."""
    initial = draw(st.sampled_from([4, 8, 12]))
    retry_after_s = draw(st.sampled_from([8.0, 10.0, 12.0]))
    n_rows = initial * 20
    rng = random.Random(draw(st.integers(0, 2**16)))
    trace = [
        TraceItem(
            idx=i,
            work=rng.uniform(0.5, 0.7),
            prompt_tokens=100,
            completion_tokens=40,
            tokens_reported=True,
        )
        for i in range(n_rows)
    ]
    auto = Auto(initial=initial, min_limit=1, max_limit=max(32, initial * 4), seed=draw(st.integers(0, 1000)))
    spec = ServerSpec(
        name="fuzz_retry_after_parked",
        max_seqs=initial * 2,
        speed_fn=lambda n, cap=initial * 2: float(min(n, cap)),
        rate_limit=None,  # starts open to arm stall_armed on tick 1, then quota wall engages
        retry_after_s=retry_after_s,
    )
    return _RetryAfterRegime(
        spec=spec, trace=trace, auto=auto, seed=draw(st.integers(0, 2**16)), retry_after_s=retry_after_s
    )


@settings(max_examples=120 if _DEEP else 15, deadline=None)
@given(retry_after_regimes())
def test_des_fuzz_retry_after_parked_sleeps_never_false_stall(regime: _RetryAfterRegime) -> None:
    """Non-vacuous parked-stall check: once stall_armed is True and Retry-After >= 8 s parks the
    full window past the 6 s stall horizon, >= 3 consecutive hold:parked ticks fire and cut:stall == 0."""
    wall_set_at: float | None = None
    wall_cleared = False
    parked_armed_ticks = 0

    def hook(rec: Tick, server: SimulatedServer, clock: VirtualClock) -> None:
        nonlocal wall_set_at, wall_cleared, parked_armed_ticks
        elapsed = clock.now - server.t0
        if wall_set_at is None and regime.auto.state.stall_armed:
            # Hard quota window (rate_limit=0): all concurrent requests receive 429 Retry-After
            # and sleep parked off-wire for >= 8 s (> 6 s stall horizon).
            server.set_capacity(server.spec.max_seqs, rate_limit=0, retry_after_s=regime.retry_after_s)
            wall_set_at = elapsed
        elif wall_set_at is not None and not wall_cleared and elapsed >= wall_set_at + regime.retry_after_s:
            server.set_capacity(server.spec.max_seqs, rate_limit=None, retry_after_s=None)
            wall_cleared = True
        if regime.auto.state.stall_armed and rec["reason"] == "hold:parked":
            parked_armed_ticks += 1

    res = run_trace(
        regime.spec,
        regime.trace,
        regime.auto,
        arm="auto_retry_after",
        seed=regime.seed,
        read_timeout=300.0,
        on_tick_hook=hook,
    )
    _assert_no_leaks(res)
    _assert_ticks_contract(res.ticks, regime.auto)
    assert wall_set_at is not None and res.status_429 > 0, (wall_set_at, res.status_429)
    assert parked_armed_ticks >= 3, (parked_armed_ticks, res.reason_counts)
    assert res.cut_reasons.get("cut:stall", 0) == 0, res.cut_reasons


@dataclass(frozen=True, slots=True)
class _HardWallRegime:
    spec: ServerSpec
    trace: list[TraceItem]
    auto: Auto
    seed: int


@st.composite
def hard_wall_regimes(draw: Any) -> _HardWallRegime:
    """A hard bare-429 concurrency wall (never raised mid-run)."""
    wall = draw(st.sampled_from([1, 2, 4, 8, 16, 32, 64]))
    unit = draw(st.sampled_from([0.2, 0.5, 1.0]))
    max_seqs = wall + draw(st.sampled_from([0, 8, 32]))
    n_rows = max(16, min(160, wall * draw(st.sampled_from([4, 6]))))
    base_work = draw(st.sampled_from([5.0, 10.0, 15.0]))
    rng = random.Random(draw(st.integers(0, 2**16)))
    trace = [
        TraceItem(
            idx=i,
            work=base_work * rng.uniform(0.8, 1.2),
            prompt_tokens=rng.randint(50, 300),
            completion_tokens=rng.randint(20, 120),
            tokens_reported=True,
        )
        for i in range(n_rows)
    ]
    initial = wall + draw(st.sampled_from([1, 2, 4, 8, 16]))
    min_limit = draw(st.sampled_from([1, 1, max(1, wall // 2), wall]))
    max_limit = max(initial, draw(st.sampled_from([128, 256, 512])))
    auto = Auto(
        initial=initial,
        min_limit=min_limit,
        max_limit=max_limit,
        seed=draw(st.integers(0, 1000)),
    )
    spec = ServerSpec(
        name="fuzz_hard_429_wall",
        max_seqs=max_seqs,
        speed_fn=lambda n, cap=max_seqs, u=unit: min(n, cap) * u,
        rate_limit=wall,
        retry_after_s=None,
    )
    return _HardWallRegime(spec=spec, trace=trace, auto=auto, seed=draw(st.integers(0, 2**16)))


@settings(max_examples=200 if _DEEP else 15, deadline=None)
@given(hard_wall_regimes())
def test_des_fuzz_hard_429_wall_ceiling_safety(regime: _HardWallRegime) -> None:
    """Independent hard-wall ceiling oracle: once a cut:bp ceiling is observed, never skip
    checks even if internal ceilings later clear, and compute the permitted +1/8 bound
    independently of saturate.controller._above."""
    observed_ceiling: int | None = None

    def check_tick(rec: Tick, server: SimulatedServer, clock: VirtualClock) -> None:
        nonlocal observed_ceiling
        if rec["reason"] == "cut:bp":
            observed_ceiling = (
                int(rec["limit"]) if observed_ceiling is None else min(observed_ceiling, int(rec["limit"]))
            )
        if observed_ceiling is not None:
            bound = _independent_above(observed_ceiling)
            assert int(rec["next_limit"]) <= bound, (rec, observed_ceiling, bound)

    res = run_trace(
        regime.spec,
        regime.trace,
        regime.auto,
        arm="auto_hard_wall",
        seed=regime.seed,
        read_timeout=300.0,
        on_tick_hook=check_tick,
    )
    _assert_no_leaks(res)
    _assert_ticks_contract(res.ticks, regime.auto)
    assert observed_ceiling is not None, "generated hard-wall regime should trigger at least one cut:bp"
    assert res.status_429 > 0


# --- Layer B: interactive stateful adversary -------------------------------------------------


_READ_TIMEOUT_S = 12.0
_MAX_IN_FLIGHT = 16
_WORK_KINDS: dict[str, float] = {"fast": 0.1, "medium": 0.6, "slow": 4.0}


def _linear_speed(n: int) -> float:
    return float(n)


def _has_in_flight(m: _AdaptiveStackMachine) -> bool:
    return bool(m.inflight_tasks)


def _can_submit(m: _AdaptiveStackMachine) -> bool:
    return len(m.inflight_tasks) < _MAX_IN_FLIGHT


class _AdaptiveStackMachine(RuleBasedStateMachine):
    """Live AdaptiveClient + SimulatedServer driven step by step on one VirtualClockLoop."""

    _runs: ClassVar[int] = 0
    _submitted_total: ClassVar[int] = 0
    _cancelled_total: ClassVar[int] = 0
    _outages_total: ClassVar[int] = 0
    _rate_shifts_total: ClassVar[int] = 0
    _speed_shifts_total: ClassVar[int] = 0
    _sink_waits_total: ClassVar[int] = 0
    _capacity_shifts_total: ClassVar[int] = 0

    def __init__(self) -> None:
        super().__init__()
        type(self)._runs += 1
        self.clock = VirtualClock()
        self.loop = VirtualClockLoop(self.clock)
        self.rng = random.Random(0)
        self._orig_next_wait = transport_mod.next_wait
        self.mp = pytest.MonkeyPatch()
        fake_time = types.SimpleNamespace(monotonic=self.clock.monotonic, time=self.clock.time)
        self.mp.setattr(core_mod, "time", fake_time)
        self.mp.setattr(transport_mod, "time", fake_time)
        self.mp.setattr(transport_mod, "next_wait", self._seeded_next_wait)

        self.spec = ServerSpec("stateful", max_seqs=16, speed_fn=_linear_speed)
        self.trace: list[TraceItem] = []
        self.server = SimulatedServer(self.spec, self.trace, self.clock)
        self.server.timeouts = Timeouts(read=_READ_TIMEOUT_S)
        self.auto = Auto(initial=8, min_limit=1, max_limit=64, seed=0)
        self.client = AdaptiveClient("http://sim.local/v1", window=self.auto, read_timeout=_READ_TIMEOUT_S)
        self.client._client = self.server

        self.submitted = 0
        self.completed_ok = 0
        self.completed_fail = 0
        self.cancelled = 0
        self.inflight_tasks: dict[asyncio.Task[None], int] = {}
        self.all_tasks: list[asyncio.Task[None]] = []
        self.task_seq = 0
        self.sink_wait_s = 0.0
        self._last_active = 0
        self._cap_shrunk = False
        self._entered = False

    def _seeded_next_wait(
        self,
        delay: float,
        retry_after: float | None = None,
        uniform: Callable[[float, float], float] | None = None,
    ) -> tuple[float, float]:
        return self._orig_next_wait(
            delay, retry_after, uniform=self.rng.uniform if uniform is None else uniform
        )

    async def _enter_client(self) -> None:
        await self.client.__aenter__()

    async def _exit_client(self) -> None:
        await self.client.__aexit__(None, None, None)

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

    @initialize(
        max_seqs=st.sampled_from([4, 8, 16, 32]),
        min_limit=st.sampled_from([1, 1, 2, 4]),
        max_limit=st.sampled_from([16, 32, 64]),
        initial=st.sampled_from([1, 2, 4, 8, 16, 32]),
        seed=st.integers(0, 10_000),
    )
    def setup_stack(self, max_seqs: int, min_limit: int, max_limit: int, initial: int, seed: int) -> None:
        self.rng = random.Random(seed)
        self.spec.max_seqs = max_seqs
        self.spec.speed_fn = _linear_speed
        self.spec.kv_budget = None
        self.spec.rate_limit = None
        self.spec.rate_limit_schedule = ()
        self.spec.retry_after_s = None
        self.spec.outages = ()
        self.spec.route = "/chat/completions"
        self.trace = []
        self.server = SimulatedServer(self.spec, self.trace, self.clock)
        self.server.timeouts = Timeouts(read=_READ_TIMEOUT_S)
        self.auto = Auto(initial=initial, min_limit=min_limit, max_limit=max_limit, seed=seed)
        self.client = AdaptiveClient("http://sim.local/v1", window=self.auto, read_timeout=_READ_TIMEOUT_S)
        self.client._client = self.server
        self.loop.run_until_complete(self._enter_client())
        self._entered = True

    async def _row(self, idx: int, item: TraceItem) -> None:
        task = asyncio.current_task()
        req = Request(route=self.spec.route, json={"idx": idx})
        try:
            try:
                resp, _failure = await self.client.send(req)
            except asyncio.CancelledError:
                self.cancelled += 1
                type(self)._cancelled_total += 1
                raise
            else:
                if resp is not None:
                    self.completed_ok += 1
                else:
                    self.completed_fail += 1
        finally:
            if task is not None:
                self.inflight_tasks.pop(task, None)
        if self.sink_wait_s > 0.0:
            wait_s = self.sink_wait_s
            t0 = self.clock.now
            await asyncio.sleep(wait_s)
            self.client.limiter.note_sink_wait(self.clock.now - t0)

    @precondition(_can_submit)
    @rule(
        n=st.integers(1, 4),
        work_kind=st.sampled_from(["fast", "medium", "slow"]),
        token_kind=st.sampled_from(["completion", "prompt_only", "tokenless", "explicit_zero"]),
        poison=st.sampled_from([None, None, 400, 422, 501]),
    )
    def submit_rows(self, n: int, work_kind: str, token_kind: str, poison: int | None) -> None:
        slots = min(n, _MAX_IN_FLIGHT - len(self.inflight_tasks))
        if slots <= 0:
            return
        base_work = _WORK_KINDS[work_kind]
        for _ in range(slots):
            idx = len(self.trace)
            prompt = self.rng.randint(50, 300)
            completion = self.rng.randint(20, 120)
            if token_kind == "completion":
                prompt_tokens, completion_tokens, reported = prompt, completion, True
            elif token_kind == "prompt_only":
                prompt_tokens, completion_tokens, reported = prompt, 0, True
            elif token_kind == "tokenless":
                prompt_tokens, completion_tokens, reported = prompt, completion, False
            else:
                prompt_tokens, completion_tokens, reported = 0, 0, True
            item = TraceItem(
                idx=idx,
                work=max(0.02, base_work * self.rng.uniform(0.8, 1.2)),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tokens_reported=reported,
                status_override=poison,
            )
            self.trace.append(item)
            self.submitted += 1
            type(self)._submitted_total += 1
            self.task_seq += 1
            task: asyncio.Task[None] = self.loop.create_task(self._row(idx, item))
            self.inflight_tasks[task] = self.task_seq
            self.all_tasks.append(task)
        self._spin()

    @rule(dt=st.sampled_from([0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]))
    def advance_time(self, dt: float) -> None:
        self._advance(dt)

    @rule(duration=st.sampled_from([0.5, 1.0, 2.0, 5.0, 10.0]))
    def inject_outage(self, duration: float) -> None:
        elapsed = self.clock.now - self.server.t0
        self.server.inject_outage(elapsed, elapsed + duration)
        type(self)._outages_total += 1

    @rule(
        cap=st.sampled_from([1, 2, 4, 8, 16, 32]),
        retry_after=st.sampled_from([None, None, 0.25, 1.0, 2.0]),
    )
    def shift_rate_limit(self, cap: int, retry_after: float | None) -> None:
        self.server.set_capacity(self.spec.max_seqs, cap, retry_after)
        type(self)._rate_shifts_total += 1
        self._spin()

    @rule(scale=st.sampled_from([0.25, 0.5, 1.0, 2.0, 3.0]))
    def shift_speed(self, scale: float) -> None:
        self.server.set_speed_scale(scale)
        type(self)._speed_shifts_total += 1
        self._spin()

    @rule(wait_s=st.sampled_from([0.0, 0.1, 0.25, 0.5, 1.0]))
    def inject_sink_wait(self, wait_s: float) -> None:
        self.sink_wait_s = wait_s
        type(self)._sink_waits_total += 1

    @rule(max_seqs=st.sampled_from([1, 2, 4, 8, 16, 32]))
    def shift_capacity(self, max_seqs: int) -> None:
        self.server.set_capacity(max_seqs, self.spec.rate_limit, self.spec.retry_after_s)
        if self.server.active_count > max_seqs:
            self._cap_shrunk = True
        type(self)._capacity_shifts_total += 1
        self._spin()

    @precondition(_has_in_flight)
    @rule()
    def cancel_random_in_flight(self) -> None:
        candidates = list(self.inflight_tasks)
        if not candidates:
            return
        task = self.rng.choice(candidates)
        task.cancel()
        self._spin(64)

    @invariant()
    def stack_invariants(self) -> None:
        limiter = self.client.limiter
        auto = self.auto
        assert 0 <= limiter.active <= limiter.inflight, (limiter.active, limiter.inflight)
        assert auto.min <= limiter.limit <= auto.max, (auto.min, limiter.limit, auto.max)
        assert limiter.inflight <= len(self.inflight_tasks), (
            limiter.inflight,
            len(self.inflight_tasks),
        )

        active = self.server.active_count
        if active > self.spec.max_seqs:
            assert self._cap_shrunk, (active, self.spec.max_seqs)
            assert active <= self._last_active, (active, self._last_active, self.spec.max_seqs)
        else:
            self._cap_shrunk = False
        self._last_active = active

        still_running = len(self.inflight_tasks)
        assert self.completed_ok + self.completed_fail + self.cancelled + still_running == self.submitted, (
            self.completed_ok,
            self.completed_fail,
            self.cancelled,
            still_running,
            self.submitted,
        )

        for task in self.all_tasks:
            if task.done() and not task.cancelled():
                assert task.exception() is None, task.exception()

        ticks = limiter.ticks
        for i, t in enumerate(ticks):
            assert auto.min <= t["limit"] <= auto.max, (auto.min, t, auto.max)
            assert auto.min <= t["next_limit"] <= auto.max, (auto.min, t, auto.max)
            assert t["dt_s"] > 0, t
            if i + 1 < len(ticks):
                assert t["next_limit"] == ticks[i + 1]["limit"], (t, ticks[i + 1])

    def _drain_tasks(self) -> None:
        self._spin(64)
        for _ in range(600):
            if all(t.done() for t in self.all_tasks):
                break
            self._advance(2.0)
        assert all(t.done() for t in self.all_tasks), "stateful teardown left tasks running"

    def teardown(self) -> None:
        try:
            if self._entered:
                try:
                    self._drain_tasks()
                    assert not self.inflight_tasks, self.inflight_tasks
                    assert self.client.limiter.inflight == 0, self.client.limiter.inflight
                    assert self.client.limiter.active == 0, self.client.limiter.active
                    assert self.server.active_count == 0, self.server.active_count
                    assert self.server.waiting_count == 0, self.server.waiting_count
                    assert not self.server.timer_pending, "server timer leaked after drain"
                    assert self.completed_ok + self.completed_fail + self.cancelled == self.submitted, (
                        self.completed_ok,
                        self.completed_fail,
                        self.cancelled,
                        self.submitted,
                    )
                    for task in self.all_tasks:
                        if task.done() and not task.cancelled():
                            assert task.exception() is None, task.exception()
                    ticks = self.client.limiter.ticks
                    for i, t in enumerate(ticks):
                        assert self.auto.min <= t["limit"] <= self.auto.max
                        assert self.auto.min <= t["next_limit"] <= self.auto.max
                        if i + 1 < len(ticks):
                            assert t["next_limit"] == ticks[i + 1]["limit"]
                finally:
                    self.loop.run_until_complete(self._exit_client())
                    self._entered = False
        finally:
            pending = [t for t in self.all_tasks if not t.done()]
            if pending:
                for t in pending:
                    t.cancel()
                try:
                    self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                except Exception:
                    pass
            self.mp.undo()
            self.loop.close()


_AdaptiveStackMachine.TestCase.settings = settings(
    max_examples=60 if _DEEP else 12,
    stateful_step_count=35 if _DEEP else 15,
    deadline=None,
)
TestAdaptiveStackMachine = pytest.mark.internals(
    pytest.mark.timeout(1800 if _DEEP else 180)(_AdaptiveStackMachine.TestCase)
)


@pytest.mark.internals
def test_des_fuzz_deterministic_witnesses_for_faults_metric_switches_and_stateful_effects() -> None:
    """Deterministic witnesses proving every fault mode, metric switch, live rate-limit
    precedence, and on-wire stateful cancellation actually triggers real server/stack effects
    (zero reliance on probabilistic coverage counters)."""
    # 1. End-to-end fault & metric-switch witness: poison 422, connection drop retry, 503 outage,
    #    read timeout, and mid-run metric switch (completion -> prompt -> tokenless rows).
    trace: list[TraceItem] = []
    for i in range(40):
        trace.append(TraceItem(i, 0.3, 100, 40, tokens_reported=True, drop_connection=(i % 10 == 0)))
    trace.append(TraceItem(40, 0.3, 100, 40, status_override=422))
    trace.append(TraceItem(41, 0.3, 100, 40, status_override=400))
    trace.append(TraceItem(42, 20.0, 100, 40))  # exceeds read_timeout=3.0 -> retries & fails
    for i in range(43, 83):
        trace.append(TraceItem(i, 0.3, 200, 0, tokens_reported=True))  # prompt-only
    for i in range(83, 123):
        trace.append(TraceItem(i, 0.3, 0, 0, tokens_reported=False))  # tokenless rows

    spec = ServerSpec(
        "fault_and_metric_witness",
        max_seqs=16,
        speed_fn=lambda n: float(min(n, 16)),
        outages=((1.5, 4.0),),
        route="/embeddings",  # allows completion=0 items to omit completion_tokens -> prompt metric
    )
    res = run_trace(
        spec, trace, Auto(initial=8, max_limit=32, seed=0), arm="witness", seed=0, read_timeout=3.0
    )
    _assert_no_leaks(res)
    _assert_ticks_contract(res.ticks, Auto(initial=8, max_limit=32, seed=0))
    assert res.status_poison == 2, res
    assert res.dropped >= 4 and res.retries >= 4, res
    assert res.status_503 > 0 and res.timed_out >= 1, res
    assert res.failed >= 3 and res.ok >= 115, res  # 2 poison + 1 timeout fail; rest succeed!
    assert "completion" in res.metrics_seen and "prompt" in res.metrics_seen and "rows" in res.metrics_seen, (
        res.metrics_seen
    )

    # 2. Live set_capacity precedence over past scheduled rate-limit changes (and future schedule
    #    still fires cleanly).
    sched_spec = ServerSpec(
        "live_vs_sched_rate_limit",
        max_seqs=16,
        speed_fn=lambda n: float(min(n, 16)),
        rate_limit=16,
        rate_limit_schedule=((2.0, 4), (10.0, 2)),
    )
    sched_trace = [TraceItem(i, 0.5, 50, 20) for i in range(4)]
    clock = VirtualClock()
    srv = SimulatedServer(sched_spec, sched_trace, clock)
    assert srv._current_rate_limit() == 16
    clock.now += 3.0
    assert srv._current_rate_limit() == 4  # scheduled change at t=2.0 active
    srv.set_capacity(16, rate_limit=None, retry_after_s=None)  # explicit live clear at t=3.0
    assert srv._current_rate_limit() is None  # past t=2.0 entry must NOT override live clear!
    clock.now += 8.0  # t=11.0 > future scheduled entry at t=10.0
    assert srv._current_rate_limit() == 2

    # 3. Deterministic stateful witness exercising real on-wire cancellation, 503 outage/breaker,
    #    429 wall, speed shift, capacity shrink, and sink backpressure (bound_by == "sink").
    m = _AdaptiveStackMachine()
    try:
        m.setup_stack(max_seqs=8, min_limit=1, max_limit=32, initial=8, seed=0)
        # Submit slow rows so they are genuinely active ON THE WIRE, then cancel one mid-flight!
        m.submit_rows(n=4, work_kind="slow", token_kind="completion", poison=None)
        m.advance_time(dt=0.5)
        assert m.server.active_count >= 2
        m.cancel_random_in_flight()
        assert m.server.cancelled >= 1 and m.cancelled >= 1
        m.stack_invariants()

        # Trigger a real 503 outage opening the breaker (need >= 8 consecutive 503s).
        m.inject_outage(duration=8.0)
        m.submit_rows(n=4, work_kind="fast", token_kind="completion", poison=None)
        m.submit_rows(n=4, work_kind="fast", token_kind="completion", poison=None)
        m.advance_time(dt=4.0)
        assert m.server.status_503 > 0 and m.client.breaker.opens >= 1
        m.advance_time(dt=10.0)
        m.stack_invariants()

        # Trigger real 429s via live rate-limit + speed/capacity shifts + sink wait + poison row.
        m.shift_rate_limit(cap=1, retry_after=0.5)
        m.shift_speed(scale=0.5)
        m.shift_capacity(max_seqs=2)
        m.inject_sink_wait(wait_s=0.6)
        m.submit_rows(n=4, work_kind="medium", token_kind="prompt_only", poison=None)
        m.advance_time(dt=6.0)
        m.shift_rate_limit(cap=32, retry_after=None)
        m.submit_rows(n=1, work_kind="fast", token_kind="completion", poison=422)
        m.advance_time(dt=6.0)
        assert m.server.status_429 > 0 and m.server.status_poison >= 1
        assert any(t["bound_by"] == "sink" for t in m.client.limiter.ticks), m.client.limiter.ticks
        m.stack_invariants()
    finally:
        m.teardown()
