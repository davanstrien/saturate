"""Properties of Auto that hold for any stream of observations, any configuration and any trial
schedule (seed). Hypothesis builds the streams, including ones no engine sends (gauges that
come and go, zero ticks, latencies that jump); each rule must still keep these promises."""

import dataclasses
import random
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_controller import REASONS

from saturate.controller import (
    MAX_EVIDENCE_TICKS,
    Auto,
    Ceiling,
    Reading,
    Sample,
    Settling,
    State,
    Steady,
    Trial,
    _below,
)

maybe_seconds = st.one_of(st.none(), st.floats(0.0, 600.0, allow_nan=False))


@st.composite
def observations(draw, limit: int):
    """One tick's observation for a window of `limit`, including post-shrink over-capacity
    draining (`inflight > limit`), tracked wire occupancy, clean/retried completions, metric
    identities, and p90 latency."""
    inflight = draw(st.integers(0, 2 * limit))
    successes = draw(st.integers(0, 4 * limit + 4))
    tracked = draw(st.booleans())
    active = draw(st.integers(0, inflight)) if tracked else None
    peak_hi = max(active, inflight, limit) if active is not None else limit
    peak_active = draw(st.integers(active, peak_hi)) if active is not None else None
    active_retries = draw(st.integers(0, active)) if active is not None else 0
    clean_successes = draw(st.one_of(st.none(), st.integers(0, successes)))
    lat50 = draw(maybe_seconds)
    lat90 = (
        draw(st.one_of(st.none(), st.floats(lat50, 600.0, allow_nan=False)))
        if lat50 is not None
        else draw(maybe_seconds)
    )
    tok_s = draw(st.one_of(st.none(), st.just(0.0), st.floats(0.0, 1e6, allow_nan=False)))
    tok_metric = (
        draw(st.sampled_from(["completion", "prompt", "rows"]))
        if tok_s is not None
        else draw(st.one_of(st.none(), st.just("rows")))
    )
    return dict(
        inflight=inflight,
        backpressure=draw(st.integers(0, limit + 4)),
        successes=successes,
        clean_successes=clean_successes,
        input_bound=draw(st.booleans()),
        tok_s=tok_s,
        tok_metric=tok_metric,
        latency_s=lat50,
        latency_p90_s=lat90,
        oldest_s=draw(maybe_seconds),
        tick_s=draw(st.one_of(st.none(), st.floats(0.1, 10.0))),
        active=active,
        peak_active=peak_active,
        oldest_active_s=draw(maybe_seconds) if active else None,
        active_retries=active_retries,
    )


@st.composite
def autos(draw):
    min_limit = draw(st.integers(1, 64))
    max_limit = draw(st.integers(min_limit, 1024))
    return Auto(
        initial=draw(st.one_of(st.none(), st.integers(1, 2048))),
        min_limit=min_limit,
        max_limit=max_limit,
        bp_frac=draw(st.floats(0.0, 1.0)),
        seed=draw(st.integers(0, 2**32)),
    )


def check_invariants(auto: Auto, state: State, limit: int) -> None:
    """Inductive state invariants that every Auto transition must preserve."""
    assert auto.min <= limit <= auto.max, (limit, auto.min, auto.max)
    if state.ceiling is not None:
        assert auto.min <= state.ceiling.limit, (auto.min, state.ceiling)
        assert limit <= max(auto.min, _below(state.ceiling.limit)), (limit, auto.min, state.ceiling)
    phase = state.phase
    if isinstance(phase, Trial):
        assert phase.origin != limit, (phase, limit)
        assert (limit > phase.origin) == (auto.MOVES[phase.move % len(auto.MOVES)] > 1), (phase, limit)
        assert 1 <= phase.backoff <= auto.MAX_BACKOFF, phase
        assert auto.min <= phase.origin <= auto.max, (phase, auto.min, auto.max)
        assert state.stall_armed, state
    elif isinstance(phase, Steady):
        assert 1 <= phase.backoff <= auto.MAX_BACKOFF, phase
        if phase.backoff == 1:
            assert phase.jitter is None, phase
        if phase.jitter is not None:
            assert phase.backoff > 1 and phase.waits + 1 >= phase.backoff, phase
        if phase.anchor is not None:
            assert auto.MOVES[phase.move % len(auto.MOVES)] < 1, phase
    elif isinstance(phase, Settling):
        assert 1 <= phase.then.backoff <= auto.MAX_BACKOFF, phase
        assert 0 <= phase.then.waits < phase.then.backoff, phase
        assert phase.then.jitter is None and phase.then.anchor is None, phase
        assert not state.samples, state
    assert len(state.samples) <= MAX_EVIDENCE_TICKS, len(state.samples)
    if sum(s.completions for s in state.samples) > 0:
        assert state.stall_armed, state


@st.composite
def valid_states(draw, auto: Auto) -> tuple[State, int]:
    """An arbitrary invariant-valid (State, limit) triple covering all phases, moves, and small limits."""
    clock = draw(st.floats(0.0, 2000.0, allow_nan=False))
    has_ceiling = draw(st.integers(0, 2)) == 0
    ceiling = (
        Ceiling(
            limit=draw(st.integers(auto.min, auto.max)),
            met=draw(st.floats(0.0, clock, allow_nan=False)),
            stepped=draw(st.booleans()),
        )
        if has_ceiling
        else None
    )
    seen_ceiling = (
        Ceiling(
            limit=draw(st.integers(auto.min, auto.max)),
            met=draw(st.floats(0.0, clock, allow_nan=False)),
            stepped=False,
        )
        if draw(st.booleans())
        else None
    )
    hi_limit = max(auto.min, min(auto.max, _below(ceiling.limit))) if ceiling is not None else auto.max
    # Bias half the draws toward small windows (1..5) where rounding boundaries live
    if draw(st.booleans()) and auto.min <= min(hi_limit, 5):
        limit = draw(st.integers(auto.min, min(hi_limit, 5)))
    else:
        limit = draw(st.integers(auto.min, hi_limit))

    phase_kind = draw(st.sampled_from(["steady", "trial", "settling"]))
    if phase_kind == "trial" and auto.min == auto.max:
        phase_kind = "steady"

    backoffs = [1, 2, 4, 8, 16, 32]
    if phase_kind == "trial":
        origin = draw(st.integers(auto.min, auto.max).filter(lambda o: o != limit))
        widen = limit / origin
        trial_lat = draw(st.floats(0.0, 10.0, allow_nan=False))
        # Half the time build an already-settled trial so verdicts (keep/revert) fire immediately
        if draw(st.booleans()):
            opened = max(0.0, clock - 2 * trial_lat * max(1.0, widen) - 1.0)
            ticks = draw(st.integers(3, 10))
        else:
            opened = draw(st.floats(0.0, clock, allow_nan=False))
            ticks = draw(st.integers(0, 10))
        valid_moves = [i for i in range(10) if (auto.MOVES[i % len(auto.MOVES)] > 1) == (limit > origin)]
        phase: Steady | Trial | Settling = Trial(
            origin=origin,
            ref=Reading(tok_s=1000.0, rows_s=10.0, metric="completion"),
            opened=opened,
            widen=widen,
            move=draw(st.sampled_from(valid_moves)),
            backoff=draw(st.sampled_from(backoffs)),
            latency_s=trial_lat,
            inconclusive_latency_s=draw(st.floats(trial_lat, max(trial_lat, 30.0), allow_nan=False)),
            ticks=ticks,
            underused_s=draw(st.floats(0.0, 30.0, allow_nan=False)),
        )
        stall_armed = True
    elif phase_kind == "settling":
        then = Steady(
            waits=0,
            backoff=draw(st.sampled_from(backoffs)),
            move=draw(st.integers(0, 9)),
        )
        since = draw(st.floats(0.0, clock, allow_nan=False))
        phase = Settling(since=since, until=since + draw(st.floats(0.0, 30.0, allow_nan=False)), then=then)
        stall_armed = draw(st.booleans())
    else:
        move = draw(st.integers(0, 9))
        backoff = draw(st.sampled_from(backoffs))
        # Half the time build a due steady state (jitter=0) so open_trial runs immediately
        if draw(st.booleans()):
            waits = backoff - 1
            jitter = 0 if backoff > 1 else None
        else:
            waits = draw(st.integers(0, backoff - 1))
            can_jitter = backoff > 1 and waits + 1 >= backoff
            jitter = draw(st.one_of(st.none(), st.integers(0, auto.JITTER_TICKS))) if can_jitter else None
        is_down = auto.MOVES[move % len(auto.MOVES)] < 1
        anchor = (
            Reading(tok_s=1000.0, rows_s=10.0, metric="completion")
            if (is_down and draw(st.booleans()))
            else None
        )
        phase = Steady(waits=waits, backoff=backoff, move=move, anchor=anchor, jitter=jitter)
        stall_armed = draw(st.booleans())

    if phase_kind != "settling" and draw(st.integers(0, 3)) > 0:
        completions = draw(st.integers(limit, limit + 4))
        metric1 = draw(st.sampled_from(["completion", "prompt", "rows"]))
        # Usually uniform metrics, sometimes mixed across samples to fuzz evidence() fallback.
        metric2 = (
            metric1
            if draw(st.integers(0, 3)) > 0
            else draw(st.sampled_from(["completion", "prompt", "rows"]))
        )
        tok1 = None if metric1 == "rows" else 1000.0
        tok2 = None if metric2 == "rows" else 1000.0
        clean = 0 if draw(st.integers(0, 4)) == 0 else completions
        # Two samples satisfy evidence()'s len >= 2 requirement on the very first tick
        samples: tuple[Sample, ...] = (
            Sample(
                clock=max(0.0, clock - 2.0),
                tok_s=tok1,
                rows_s=float(completions) / 2.0,
                completions=completions,
                dt_s=2.0,
                metric=metric1,
                clean_completions=clean,
            ),
            Sample(
                clock=clock,
                tok_s=tok2,
                rows_s=float(completions) / 2.0,
                completions=completions,
                dt_s=2.0,
                metric=metric2,
                clean_completions=clean,
            ),
        )
        stall_armed = True
    else:
        samples = ()

    lat50_s = draw(st.one_of(st.none(), st.floats(0.1, 60.0, allow_nan=False)))
    lat90_s = (
        draw(st.one_of(st.none(), st.floats(lat50_s, 120.0, allow_nan=False)))
        if lat50_s is not None
        else None
    )
    state = State(
        clock=clock,
        phase=phase,
        ceiling=ceiling,
        seen_ceiling=seen_ceiling,
        samples=samples,
        latency_s=lat50_s,
        latency_p90_s=lat90_s,
        silent_s=0.0 if samples else draw(st.floats(0.0, 20.0, allow_nan=False)),
        stall_armed=stall_armed,
    )
    return state, limit


def check_transition(auto: Auto, before: State, limit: int, new: int) -> None:
    """Assert post-decision invariants and reason contracts for one tick."""
    reason = auto.last_reason
    assert reason in REASONS, reason
    check_invariants(auto, auto.state, new)
    if reason.startswith("hold"):
        assert new == limit, (reason, limit, new)
    if reason.startswith("cut"):
        assert new < limit, (reason, limit, new)
    if reason in ("revert", "trial:inconclusive"):
        assert isinstance(before.phase, Trial), before.phase
        expected = auto.clamp(auto.state, before.phase.origin)
        assert new == expected, (reason, limit, new, expected, before.phase, auto.state.ceiling)
    if reason == "trial:up":
        assert new > limit
    if reason == "trial:down":
        assert new < limit
    if reason == "hold:floor":
        assert limit == auto.min, (limit, auto.min, before)
    if reason == "hold:ceiling":
        at_bp = auto.state.ceiling is not None and limit >= _below(auto.state.ceiling.limit)
        assert limit == auto.max or at_bp, (limit, auto.max, auto.state.ceiling, before)
    slow_start = isinstance(before.phase, Steady) and before.phase.backoff == 1
    if slow_start and before.phase.jitter is None:
        assert reason != "hold:jitter", before.phase


@given(st.data())
def test_every_decision_keeps_the_window_in_bounds_and_names_a_known_reason(data):
    """For any observations: the window stays within [min_limit, max_limit] and preserves
    invariants; a hold keeps it, a cut lowers it, a revert moves back toward trial.origin,
    a trial moves it the way its name says; any rise stays under an active backpressure
    ceiling; a due trial in slow-start (backoff 1) is never delayed by jitter."""
    auto = data.draw(autos())
    limit = auto.initial
    for _ in range(data.draw(st.integers(1, 120))):
        before = auto.state
        new = auto.decide(data.draw(observations(limit)), limit)
        check_transition(auto, before, limit, new)
        limit = new


@st.composite
def mixed_observations(draw, limit: int):
    """Mostly clean evidence ticks plus chaotic ticks so trials, skips, and verdicts are hit often."""
    if draw(st.integers(0, 2)) > 0:
        return dict(
            inflight=limit,
            backpressure=0,
            successes=draw(st.integers(limit, limit + 4)),
            input_bound=False,
            tok_s=draw(st.floats(100.0, 2000.0, allow_nan=False)),
            latency_s=draw(st.floats(0.1, 5.0, allow_nan=False)),
            oldest_s=0.0,
            tick_s=2.0,
        )
    return draw(observations(limit))


@settings(max_examples=max(400, settings().max_examples))
@given(st.data())
def test_any_valid_state_transition_preserves_invariants_and_reason_contracts(data):
    """Starting from any invariant-valid state (including deep moves, down-trials, small limits,
    and active/released ceilings), every transition preserves invariants and reason contracts."""
    if data.draw(st.booleans()):
        min_limit = data.draw(st.integers(1, 2))
        max_limit = data.draw(st.integers(min_limit, 64))
        auto = Auto(min_limit=min_limit, max_limit=max_limit, seed=data.draw(st.integers(0, 2**16)))
    else:
        auto = data.draw(autos())
    state, limit = data.draw(valid_states(auto))
    check_invariants(auto, state, limit)
    auto.state = state
    for _ in range(data.draw(st.integers(1, 5))):
        before = auto.state
        new = auto.decide(data.draw(mixed_observations(limit)), limit)
        check_transition(auto, before, limit, new)
        limit = new


@given(st.data())
def test_the_same_seed_makes_the_same_decisions(data):
    """Auto is a pure function of its configuration, its seed and the observations: two Autos
    built alike and fed the same stream decide alike, tick by tick."""
    seed = data.draw(st.integers(0, 2**32))
    first, second = Auto(seed=seed), Auto(seed=seed)
    limit = first.initial
    for _ in range(data.draw(st.integers(1, 120))):
        obs = data.draw(observations(limit))
        a, b = first.decide(obs, limit), second.decide(obs, limit)
        assert (a, first.last_reason) == (b, second.last_reason)
        assert first.state == second.state
        limit = a


@given(st.data())
def test_decide_never_changes_a_state_it_was_given(data):
    """The state is frozen dataclasses: decide() replaces it, so a state held from an earlier
    tick still reads the same afterwards (rules can be replayed from any tick)."""
    auto = data.draw(autos())
    limit = auto.initial
    for _ in range(data.draw(st.integers(1, 60))):
        before = auto.state
        snapshot = dataclasses.astuple(before)
        limit = auto.decide(data.draw(observations(limit)), limit)
        assert dataclasses.astuple(before) == snapshot


class _RecordingRandom(random.Random):
    """Wraps an Auto's own Random (keeping its seed) and records the jitter draws made from it."""

    def __init__(self, inner: random.Random):
        super().__init__()
        self.inner = inner
        self.drawn: list[int] = []

    def randint(self, a: int, b: int) -> int:
        self.drawn.append(self.inner.randint(a, b))
        return self.drawn[-1]


def check_jitter(auto: Auto, steps) -> None:
    """Drive `auto` through `steps` (a callable: limit -> observation, or None to stop) and check
    that every trial opened after a failure waited exactly the jitter drawn for it, in
    hold:jitter ticks since the previous trial or skipped move: a fresh draw each time, never
    more than JITTER_TICKS, and not spent by any other hold."""
    rng = _RecordingRandom(auto.rng)
    auto.rng = rng
    limit, draws_seen, jitter_holds = auto.initial, 0, 0
    while (obs := steps(limit)) is not None:
        before = auto.state.phase
        limit = auto.decide(obs, limit)
        reason = auto.last_reason
        if reason == "hold:jitter":
            jitter_holds += 1
        if reason.startswith("trial") and isinstance(before, Steady) and before.backoff > 1:
            assert len(rng.drawn) == draws_seen + 1, (rng.drawn, draws_seen)
            assert jitter_holds == rng.drawn[-1] <= auto.JITTER_TICKS, (jitter_holds, rng.drawn)
        if reason.startswith(("trial", "cut", "revert")) or reason in ("hold:ceiling", "hold:floor"):
            draws_seen, jitter_holds = len(rng.drawn), 0


@given(st.data())
def test_every_trial_after_a_failure_waits_its_own_jitter(data):
    """For any observations: see check_jitter."""
    auto = data.draw(autos())
    ticks_left = [data.draw(st.integers(1, 150))]

    def anything(limit):
        if ticks_left[0] == 0:
            return None
        ticks_left[0] -= 1
        return data.draw(observations(limit))

    check_jitter(auto, anything)


@given(cap=st.integers(8, 300), seed=st.integers(0, 2**16))
def test_trials_at_a_backpressure_wall_each_wait_their_own_jitter(cap, seed):
    """At a 429 wall most moves up are skipped (hold:ceiling) and most trials follow a failure:
    the case where a carried-over draw would show."""
    hist = [16]

    def wall(limit):
        if len(hist) > 1500:
            return None
        hist.append(limit)
        seen = hist[max(0, len(hist) - 3)]
        served = min(seen, cap)
        return dict(
            inflight=limit,
            backpressure=max(1, served // 12) if seen > cap else 0,
            successes=served,
            tok_s=served * 100.0,
        )

    check_jitter(Auto(initial=16, max_limit=512, seed=seed), wall)


def test_a_hold_every_client_sees_does_not_spend_the_jitter():
    """An input-bound or underused hold must not spend the jitter counter while a trial is due."""

    class Longest(random.Random):
        """Always draws the longest jitter, JITTER_TICKS."""

        def randint(self, a: int, b: int) -> int:
            return b

    auto = Auto(initial=64)
    auto.rng = Longest()
    limit = auto.initial
    for _ in range(200):  # until a trial fails and the next one is due
        limit = auto.decide(dict(inflight=limit, successes=limit, tok_s=100.0 * 64), limit)
        if auto.last_reason == "hold:jitter":
            break
    assert auto.last_reason == "hold:jitter", auto.last_reason
    assert isinstance(auto.state.phase, Steady), auto.state.phase
    left = auto.state.phase.jitter
    assert left == auto.JITTER_TICKS - 1
    for _ in range(5):  # input-bound hold
        limit = auto.decide(dict(inflight=limit, successes=limit, tok_s=100.0 * 64, input_bound=True), limit)
        assert auto.last_reason == "hold:input_bound"
    for _ in range(5):  # underused window hold
        limit = auto.decide(dict(inflight=0, successes=0, tok_s=0.0), limit)
        assert auto.last_reason == "hold:underused"
    assert auto.state.phase.jitter == left


whole = st.one_of(
    st.integers(-5, 2000),
    st.booleans(),
    st.floats(-5, 2000),
    st.just(float("nan")),
    st.text(max_size=2),
    st.integers(10**300, 10**400),
)
real = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=2),
    st.fractions(),
    st.decimals(allow_nan=True, allow_infinity=True),
)
SETTINGS = dict(
    initial=st.one_of(st.none(), whole),
    min_limit=whole,
    max_limit=whole,
    stall_ticks=whole,
    improve=real,
    bp_frac=real,
)


@given(st.data())
def test_any_configuration_is_refused_up_front_or_runs(data):
    """Auto either refuses a configuration with a ValueError when it is built, or runs any
    observations without raising: a bad setting never fails mid-run."""
    kwargs = data.draw(st.fixed_dictionaries({}, optional=SETTINGS))
    try:
        auto = Auto(seed=0, **kwargs)
    except ValueError:
        return
    limit = auto.initial
    for _ in range(data.draw(st.integers(1, 60))):
        limit = auto.decide(data.draw(observations(limit)), limit)
        assert auto.min <= limit <= auto.max


def test_decimal_and_fraction_settings_work_through_down_trials():
    """Accepted Decimal/Fraction real settings must coerce to native floats at construction
    and never crash mid-run (e.g. float * Decimal during a trial:down verdict); values that
    overflow or round onto an excluded bound are refused up front."""
    from saturate import settings as _settings

    for improve in (Decimal("1.05"), Fraction(21, 20)):
        auto = Auto(
            initial=16,
            max_limit=16,
            improve=improve,  # ty: ignore[invalid-argument-type]
            bp_frac=Decimal("0.05"),  # ty: ignore[invalid-argument-type]
            seed=0,
        )
        assert type(auto.improve) is float and type(auto.bp_frac) is float
        limit = auto.initial
        seen_down = False
        seen_verdict = False
        for _ in range(30):
            limit = auto.decide(dict(inflight=limit, successes=limit, tok_s=1000.0, latency_s=1.0), limit)
            if auto.last_reason == "trial:down":
                seen_down = True
            elif seen_down and auto.last_reason in ("hold:kept", "revert"):
                seen_verdict = True
                break
        assert seen_down and seen_verdict
    with pytest.raises(ValueError, match="improve"):
        Auto(improve=Decimal("1.000000000000000000001"))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="improve"):
        Auto(improve=Decimal("1e500"))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="improve"):
        Auto(improve=Fraction(10**400, 1))  # ty: ignore[invalid-argument-type]
    # Finite Decimal overflowing to inf must be refused even when the Setting's inf bound is closed
    closed_inf = _settings.Setting("budget", whole=False, low=0)
    with pytest.raises(ValueError, match="budget"):
        _settings.native("test", closed_inf, Decimal("1e500"))
    assert _settings.native("test", closed_inf, Decimal("Infinity")) == float("inf")


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(initial=0),
        dict(initial=-3),
        dict(improve=1.0),
        dict(improve=0.9),
        dict(improve=float("nan")),
        dict(bp_frac=float("nan")),
        dict(min_limit=0),
        dict(max_limit=1, min_limit=2),
        dict(stall_ticks=0),
        dict(improve=float("inf")),
        dict(bp_frac=False),
        dict(seed=True),
        dict(max_limit=float("nan")),
        dict(stall_ticks=float("nan")),
        dict(initial=float("inf")),
        dict(min_limit=4.0),
        dict(seed=1.5),
    ],
)
def test_a_setting_that_cannot_work_is_refused(kwargs):
    with pytest.raises(ValueError):
        Auto(**kwargs)


@given(
    initial=st.integers(4, 256),
    latency_s=st.floats(1.0, 180.0),
    trial_gain=st.sampled_from([0.5, 1.0, 1.5]),
    seed=st.integers(0, 2**16),
)
def test_a_trial_always_terminates_while_completions_arrive(initial, latency_s, trial_gain, seed):
    """Liveness: whatever the window size or request latency (well past MAX_SAMPLES * TICK_S),
    steady completions open a trial and always judge it (keep or revert) within bounded ticks —
    Auto never starves permanently in hold:ack."""
    auto = Auto(initial=initial, min_limit=2, max_limit=512, seed=seed)
    limit = auto.initial
    rate = limit / latency_s  # rows/s at the initial window
    carry = 0.0
    max_open = int(latency_s / 2.0) + 20
    for _ in range(max_open):
        carry += rate * 2.0
        ok, carry = int(carry), carry - int(carry)
        obs = dict(
            inflight=limit,
            successes=ok,
            tok_s=rate * 100.0,
            latency_s=latency_s,
            tick_s=2.0,
        )
        limit = auto.decide(obs, limit)
        if isinstance(auto.state.phase, Trial):
            break
    assert isinstance(auto.state.phase, Trial), (initial, latency_s, auto.last_reason)

    # Now at the trial window, throughput is rate * trial_gain (and latency scales by Little's law)
    is_up = auto.state.phase.widen > 1.0
    trial_rate = rate * trial_gain
    trial_latency = limit / trial_rate
    carry = 0.0
    # Settling takes 2 * latency_s * widen; collecting `limit` acks takes trial_latency.
    max_judge = int(max(2 * latency_s * auto.state.phase.widen, trial_latency) / 2.0) + 40
    for _ in range(max_judge):
        carry += trial_rate * 2.0
        ok, carry = int(carry), carry - int(carry)
        obs = dict(
            inflight=limit,
            successes=ok,
            tok_s=trial_rate * 100.0,
            latency_s=trial_latency,
            tick_s=2.0,
        )
        limit = auto.decide(obs, limit)
        if not isinstance(auto.state.phase, Trial):
            assert auto.last_reason in ("hold:kept", "revert"), (auto.last_reason, trial_gain)
            if trial_gain == 1.5:
                assert auto.last_reason == "hold:kept"
            elif trial_gain == 0.5:
                assert auto.last_reason == "revert"
            elif trial_gain == 1.0:
                assert auto.last_reason == ("revert" if is_up else "hold:kept")
            return
    raise AssertionError(
        f"Trial stuck after {max_judge} ticks: initial={initial}, limit={limit}, "
        f"latency_s={latency_s:.1f}, trial_latency={trial_latency:.1f}, phase={auto.state.phase}"
    )


@given(st.data())
def test_note_pause_reverts_upward_trials_and_preserves_invariants(data):
    """note_pause(limit) from any valid state preserves invariants, ceiling/seen_ceiling/stall_armed,
    collapses Trial/Settling to fresh Steady(), clears samples/silent_s, reports hold:breaker,
    and never blesses an upward Trial."""
    auto = data.draw(autos())
    state, limit = data.draw(valid_states(auto))
    auto.state = state
    reverted = auto.note_pause(limit)
    assert reverted is not None and auto.last_reason == "hold:breaker"
    check_invariants(auto, auto.state, reverted)
    assert isinstance(auto.state.phase, Steady)
    if isinstance(state.phase, Steady):
        assert auto.state.phase == state.phase
    else:
        assert auto.state.phase == Steady()
    assert auto.state.ceiling == state.ceiling
    assert auto.state.seen_ceiling == state.seen_ceiling
    assert auto.state.stall_armed == state.stall_armed
    assert auto.state.samples == () and auto.state.silent_s == 0.0
    if isinstance(state.phase, Trial) and limit > state.phase.origin:
        assert reverted == auto.clamp(state, state.phase.origin)
    else:
        assert reverted == limit
