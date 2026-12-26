"""Controllers: pure sans-IO decide(obs, limit) -> new limit.

`Auto` searches for the smallest window that delivers peak throughput (a knee-seeking hill
climber) and cuts on backpressure or stalls, using client-observed throughput, latency, wire
occupancy, and outcomes alone. Every transition is implemented by the pure function `step()`.
"""

from __future__ import annotations

import dataclasses
import random
from dataclasses import dataclass, replace
from typing import Literal

from saturate import settings
from saturate.settings import Setting

TICK_S = 2.0  # nominal tick period: the loop sleeps this long, and tick-count floors are multiples of it
BP_CEILING_RELEASE_S = 300.0  # backpressure-free seconds before the backpressure ceiling is released
MAX_SAMPLES = 16  # minimum recent ticks kept; slow windows keep more, up to MAX_EVIDENCE_TICKS
MAX_EVIDENCE_TICKS = 1024  # cap on ticks kept for one evidence window (~34 min at 2 s/tick)

TokenMetric = Literal["completion", "prompt", "rows"]

# every reason a decision can give: the tick's `reason` in telemetry (CONTRACT §6)
Reason = Literal[
    "hold",
    "hold:ack",
    "hold:breaker",
    "hold:cooldown",
    "hold:input_bound",
    "hold:kept",
    "hold:parked",
    "hold:plateau",
    "hold:jitter",
    "hold:ceiling",
    "hold:floor",
    "hold:underused",
    "cut:bp",
    "cut:stall",
    "revert",
    "trial:up",
    "trial:down",
    "trial:inconclusive",
]


@dataclasses.dataclass(kw_only=True)
class Obs:
    """One controller observation: client-observed counters and timings over a tick."""

    inflight: int = 0  # admitted rows currently holding a slot
    backpressure: int = 0  # saturation-shaped 429/timeout/5xx events since last tick
    successes: int = 0  # completed requests since last tick
    clean_successes: int | None = None  # first-attempt completions (None = untracked, treat as successes)
    retries: int = 0  # retry attempts started since last tick
    input_bound: bool = False  # admission starved by the source/prep/sink, not the engine
    tok_s: float | None = None  # delivered tokens/sec this tick (0.0 = active silence; None = tokenless)
    tok_metric: TokenMetric | None = None  # metric identity for tok_s (None = infer from tok_s)
    latency_s: float | None = None  # p50 duration of recent successful attempts (None = unknown)
    latency_p90_s: float | None = None  # p90 duration of recent successful attempts (None = use latency_s)
    oldest_s: float | None = None  # age of the oldest admitted row (None = nothing in flight)
    tick_s: float | None = None  # seconds since the previous observation (None = TICK_S)
    active: int | None = None  # requests currently on the wire (None = not tracked; fall back to inflight)
    peak_active: int | None = None  # peak on-wire requests during this tick (None = use active)
    oldest_active_s: float | None = None  # age of oldest on-wire POST (None when none active or untracked)
    active_retries: int = 0  # active on-wire attempts that are retries (0 <= active_retries <= active)


_FIELDS = {f.name for f in dataclasses.fields(Obs)}


def as_obs(obs: Obs | dict) -> Obs:
    if isinstance(obs, Obs):
        return obs
    return Obs(**{k: v for k, v in obs.items() if k in _FIELDS})


class Fixed:
    """Fixed concurrency window: holds the admission limit constant at `n`."""

    last_reason: Reason = "hold"

    def __init__(self, n: int):
        self.n: int = int(settings.coerce("Fixed", (Setting("n", whole=True, low=1),), {"n": n})["n"])

    initial = property(lambda self: self.n)

    def decide(self, obs: Obs | dict, limit: int) -> int:
        return self.n


# --- Auto: phases and state, all frozen ----------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    """One tick's throughput sample with duration weight and metric identity."""

    clock: float
    tok_s: float | None
    rows_s: float
    completions: int
    dt_s: float = TICK_S
    metric: TokenMetric = "rows"
    clean_completions: int = 0


@dataclass(frozen=True)
class Reading:
    """dt-weighted mean throughput over an evidence window, tagged with its metric identity."""

    tok_s: float | None
    rows_s: float
    metric: TokenMetric = "rows"

    def ratio(self, other: Reading) -> float:
        """self / other, in tokens only when both readings share the same positive token metric
        (`completion` or `prompt`), else like-for-like in completions/s (`rows_s`)."""
        if (
            self.metric != "rows"
            and self.metric == other.metric
            and self.tok_s is not None
            and other.tok_s is not None
            and self.tok_s > 0
            and other.tok_s > 0
        ):
            return self.tok_s / other.tok_s
        return self.rows_s / other.rows_s if other.rows_s else float("inf")

    @property
    def nothing(self) -> bool:
        """Nothing delivered: no completed rows, so no basis to compare a trial with. Explicit
        zero tokens on successful rows is not nothing: throughput falls back to rows/s."""
        return self.rows_s == 0


@dataclass(frozen=True)
class Steady:
    """Holding the window. The next trial opens once `backoff` evidence windows have passed
    (`waits` counts them) and moves the window by MOVES[move]. `anchor` is the reading where a
    run of kept moves down began: every move in the run is judged against it, so small losses
    cannot add up. `jitter` counts only due ticks after a failed trial."""

    waits: int = 0
    backoff: int = 1
    move: int = 0
    anchor: Reading | None = None
    jitter: int | None = None


@dataclass(frozen=True)
class Trial:
    """The window moved from `origin` by MOVES[move] (`widen` = new / origin). Judged against
    `ref` once three ticks and two p50 latencies at the trial window have passed, or exited
    as `trial:inconclusive` if the window stays continuously underused (e.g. external backlog)."""

    origin: int
    ref: Reading
    opened: float
    widen: float
    move: int
    backoff: int
    latency_s: float = 0.0  # p50 latency at open (trial settling horizon & widening efficiency)
    inconclusive_latency_s: float = 0.0  # p90 latency at open (underused inconclusive horizon)
    ticks: int = 0
    underused_s: float = 0.0

    def settled_by(self) -> float:
        """Clock time from which the trial window's own readings have arrived."""
        return self.opened + 2 * self.latency_s * max(1.0, self.widen)


@dataclass(frozen=True)
class Settling:
    """After a cut or revert at clock `since`, old-window requests drain until `until` (longer
    while the oldest active request predates the change); then `then`."""

    since: float
    until: float
    then: Steady


@dataclass(frozen=True)
class Ceiling:
    """Lowest window that met backpressure, at clock `met`; released BP_CEILING_RELEASE_S
    later. `stepped` marks a 1/8 step below a ceiling while holding so continued backpressure
    halves when capacity drops."""

    limit: int
    met: float
    stepped: bool = False


@dataclass(frozen=True)
class State:
    clock: float = 0.0
    phase: Steady | Trial | Settling = Steady()
    ceiling: Ceiling | None = None
    seen_ceiling: Ceiling | None = None
    samples: tuple[Sample, ...] = ()
    latency_s: float | None = None  # latest p50 latency seen
    latency_p90_s: float | None = None  # latest p90 latency seen (for stall/settle patience)
    silent_s: float = 0.0
    stall_armed: bool = False


Decision = tuple[int, Reason, State]


def _tick(obs: Obs) -> float:
    return obs.tick_s or TICK_S


def _obs_metric(obs: Obs) -> TokenMetric:
    if obs.tok_metric is not None:
        return obs.tok_metric if obs.tok_s is not None else "rows"
    return "completion" if obs.tok_s is not None else "rows"


def _wire_occupancy(obs: Obs) -> int:
    """Effective wire occupancy for growth gating: peak on-wire active count when tracked,
    falling back to inflight when untracked."""
    if obs.active is None:
        return obs.inflight
    return max(obs.active, obs.peak_active or 0)


def _is_parked(obs: Obs, tick: float) -> bool:
    """True when wire activity is tracked, nothing completed this tick, and either no attempt is
    on the wire (all admitted rows parked in sleeps/waits) or every active attempt is a brief
    retry probe (active_retries >= active and oldest_active_s < tick)."""
    if obs.active is None or obs.successes > 0:
        return False
    if obs.active == 0:
        return True
    return obs.active_retries >= obs.active and obs.oldest_active_s is not None and obs.oldest_active_s < tick


def _above(ceiling: int) -> int:
    return max(ceiling + 1, ceiling * 9 // 8)


def _below(ceiling: int) -> int:
    return ceiling - max(1, ceiling // 8)


MAX_COUNT = 10**9
AUTO_SETTINGS = (
    Setting("initial", whole=True, low=1, high=MAX_COUNT, optional=True),
    Setting("min_limit", whole=True, low=1, high=MAX_COUNT),
    Setting("max_limit", whole=True, low=1, high=MAX_COUNT),
    Setting("stall_ticks", whole=True, low=1, high=MAX_COUNT),
    Setting("improve", whole=False, low=1, low_open=True, high_open=True),
    Setting("bp_frac", whole=False, low=0, high=1),
    Setting("seed", whole=True, optional=True),
)


def _evidence_slice(state: State) -> tuple[Sample, ...]:
    """Eligible samples for throughput estimation.

    In a Trial, sample 0 may carry completions from the prior window if it completed rows, so
    skip it (and require `limit` completions in the remaining slice). Never drop a silent tick
    (completions == 0) or a Steady sample where the limit did not change — dropping a wave's
    silent trough shrinks the denominator and inflates throughput."""
    if isinstance(state.phase, Trial) and state.samples and state.samples[0].completions > 0:
        return state.samples[1:]
    return state.samples


class Auto:
    """Knee-seeking hill-climbing concurrency controller.

    Measures dt-weighted throughput (completion tok/s -> prompt tok/s -> rows/s), tries
    multiplicative moves from `MOVES` (`2.0, 4.0, 0.5, 1.5, 0.75, 1.25, 0.875`), gates widening
    on wire occupancy, clean completions, and latency efficiency (requiring a stronger gain when
    widening inflates latency nearly linearly), and cuts on backpressure or p90-scaled stalls.
    """

    MOVES: tuple[float, ...] = (2.0, 4.0, 0.5, 1.5, 0.75, 1.25, 0.875)
    MAX_BACKOFF = 32
    JITTER_TICKS = 4
    EFFICIENCY_SLOPE = 0.85  # excess-latency slope threshold (1.0 + 0.85 * (widen - 1.0))
    EFFICIENCY_IMPROVE = 1.10  # gain bar when widening inflates latency nearly 1:1 (pure queueing)
    DOWN_LOSS_SLOPE = 0.25  # max throughput loss per unit of window trimmed (guards small trims)
    DEFAULT_INITIAL = 64

    def __init__(
        self,
        *,
        initial: int | None = None,
        min_limit: int = 1,
        max_limit: int = 512,
        improve: float = 1.05,
        stall_ticks: int = 3,
        bp_frac: float = 0.05,
        seed: int | None = None,
    ):
        vals = settings.coerce(
            "Auto",
            AUTO_SETTINGS,
            dict(
                initial=initial,
                min_limit=min_limit,
                max_limit=max_limit,
                improve=improve,
                stall_ticks=stall_ticks,
                bp_frac=bp_frac,
                seed=seed,
            ),
        )
        initial = vals["initial"]
        min_limit, max_limit = vals["min_limit"], vals["max_limit"]
        improve, stall_ticks, bp_frac, seed = (
            vals["improve"],
            vals["stall_ticks"],
            vals["bp_frac"],
            vals["seed"],
        )
        if max_limit < min_limit:
            raise ValueError(f"Auto requires min_limit <= max_limit, not {min_limit} > {max_limit}")
        self.improve = improve
        self.stall_ticks, self.bp_frac = stall_ticks, bp_frac
        self.min, self.max = min_limit, max_limit
        start = self.DEFAULT_INITIAL if initial is None else initial
        self.initial = min(self.max, max(self.min, start))
        self.rng = random.Random(seed)
        self.reset()

    def decide(self, obs: Obs | dict, limit: int) -> int:
        new, self.last_reason, self.state = step(self, self.state, as_obs(obs), limit)
        return new

    def reset(self) -> None:
        """Reset search state for a fresh run while keeping bounds and configuration intact."""
        self.state = State()
        self.last_reason: Reason = "hold"

    def note_pause(self, limit: int | None = None) -> int | None:
        """Hold search state across an external pause (e.g. open circuit breaker) so paused
        ticks do not trigger false stall cuts, dilute samples, or bless an unconfirmed upward
        trial. When `limit` is supplied during an upward Trial, returns the reverted origin."""
        phase = self.state.phase
        reverted = limit
        if isinstance(phase, Trial):
            if limit is not None and limit > phase.origin:
                reverted = self.clamp(self.state, phase.origin)
            next_phase: Steady | Trial | Settling = Steady()
        elif isinstance(phase, Settling):
            next_phase = Steady()
        else:
            next_phase = phase
        self.state = replace(self.state, phase=next_phase, samples=(), silent_s=0.0)
        self.last_reason = "hold:breaker"
        return reverted

    # --- helpers ----------------------------------------------------------------------------------

    def clamp(self, state: State, n: int) -> int:
        """`n` within [min_limit, max_limit] and under any backpressure ceiling; min_limit wins."""
        top = self.max if state.ceiling is None else min(self.max, _below(state.ceiling.limit))
        return max(self.min, min(top, n))

    def patience_s(self, obs: Obs, latency_s: float | None = None) -> float:
        """Seconds of a full, silent window that count as a stall (p90-scaled to avoid false
        cuts on bimodal short->long transitions)."""
        floor = self.stall_ticks * _tick(obs)
        p90 = obs.latency_p90_s if obs.latency_p90_s is not None else obs.latency_s
        latency = p90 if p90 is not None else latency_s
        return floor if latency is None else max(floor, 3 * latency)

    def settle(self, state: State, obs: Obs, then: Steady, *, disarm_stall: bool = True) -> State:
        """Enter Settling: hold for max(2 ticks, p50 latency), 3 ticks if latency is unknown."""
        tick = _tick(obs)
        latency = obs.latency_s if obs.latency_s is not None else state.latency_s
        hold = 3 * tick if latency is None else max(2 * tick, latency)
        return replace(
            state,
            phase=Settling(state.clock, state.clock + hold, then),
            samples=(),
            silent_s=0.0,
            stall_armed=False if disarm_stall else state.stall_armed,
        )

    def cut(self, state: State, obs: Obs, limit: int, new: int, reason: Reason) -> Decision:
        """Non-trial reduction. A cut during a trial fails the trial (window <= origin, doubled
        backoff, next move). At the floor (`new >= limit`), preserves Steady search state."""
        in_trial = isinstance(state.phase, Trial)
        if in_trial:
            assert isinstance(state.phase, Trial)
            new = min(new, state.phase.origin)
            then = Steady(backoff=min(self.MAX_BACKOFF, state.phase.backoff * 2), move=state.phase.move + 1)
        else:
            then = state.phase if isinstance(state.phase, Steady) else Steady()
        new = self.clamp(state, new)
        if new >= limit:
            # At the floor: keep Steady search state (move/backoff/anchor/jitter) unless collapsing a Trial.
            next_phase = then if in_trial else state.phase
            return limit, "hold:floor", replace(state, phase=next_phase, silent_s=0.0)
        return new, reason, self.settle(state, obs, Steady() if not in_trial else then)

    def evidence(self, state: State, limit: int) -> Reading | None:
        """dt-weighted mean throughput over `_evidence_slice(state)` once at least two samples
        and `limit` eligible completions are in. Requires completions within the most recent
        MAX_SAMPLES eligible ticks so a stale burst cannot qualify a silent window."""
        if len(state.samples) < 2:
            return None
        used = _evidence_slice(state)
        if not used or sum(x.completions for x in used) < limit:
            return None
        if not any(x.completions for x in used[-MAX_SAMPLES:]):
            return None
        total_dt = sum(x.dt_s for x in used)
        if total_dt <= 0:
            return None
        rows = sum(x.completions for x in used) / total_dt
        first_metric = used[0].metric
        same_tok_metric = first_metric != "rows" and all(
            x.tok_s is not None and x.metric == first_metric for x in used
        )
        tok = sum((x.tok_s or 0.0) * x.dt_s for x in used) / total_dt if same_tok_metric else None
        metric: TokenMetric = first_metric if same_tok_metric else "rows"
        return Reading(tok, rows, metric)


# --- pure per-tick transition --------------------------------------------------------------------


def _keep_samples(samples: tuple[Sample, ...], limit: int, *, in_trial: bool = False) -> tuple[Sample, ...]:
    """Keep at least MAX_SAMPLES recent eligible ticks and enough ticks to hold `limit`
    completions (capped at MAX_EVIDENCE_TICKS) in O(n) time.

    Only trims an atomic prefix ending at a positive-completion tick so leading silent buildup
    ticks of a slow synchronized wave are never stripped away (preventing false 2x aliasing)."""
    if len(samples) <= MAX_SAMPLES:
        return samples
    start = max(0, len(samples) - MAX_EVIDENCE_TICKS)
    n = len(samples)
    total = sum(x.completions for x in samples[start:])
    while n - start > MAX_SAMPLES:
        k = start
        while k < n and samples[k].completions == 0:
            k += 1
        next_start = k + 1
        if next_start >= n:
            break
        skip_one = in_trial and samples[next_start].completions > 0
        rem_start = next_start + (1 if skip_one else 0)
        if n - rem_start < MAX_SAMPLES:
            break
        rem_total = total - samples[k].completions - (samples[next_start].completions if skip_one else 0)
        if rem_total < limit:
            break
        total -= samples[k].completions
        start = next_start
    return samples[start:]


def _observe(auto: Auto, state: State, obs: Obs, limit: int) -> tuple[State, bool, bool, bool]:
    """Advance clock, ceiling release, phase timers, stall timer, and sample buffer.
    Returns `(state, parked_tick, row_full, wire_full)`."""
    tick = _tick(obs)
    parked_tick = _is_parked(obs, tick)
    p50 = obs.latency_s if obs.latency_s is not None else state.latency_s
    obs_p90 = obs.latency_p90_s if obs.latency_p90_s is not None else obs.latency_s
    p90 = obs_p90 if obs_p90 is not None else state.latency_p90_s
    state = replace(state, clock=state.clock + tick, latency_s=p50, latency_p90_s=p90)
    if state.ceiling is not None and state.clock - state.ceiling.met >= BP_CEILING_RELEASE_S:
        # Only reset move=0 / cap backoff when the window was actually pinned against the ceiling
        # (e.g. hosted 429 wall that may have risen). Releasing a distant historical ceiling
        # (e.g. ceiling=512 while running steadily at 128) must not re-fire a 2x/4x timeout probe.
        next_phase = state.phase
        if limit >= _below(_below(state.ceiling.limit)):
            if isinstance(next_phase, Steady):
                new_bo = min(next_phase.backoff, 2)
                if next_phase.jitter is not None:
                    next_phase = replace(
                        next_phase, move=0, backoff=new_bo, waits=max(0, new_bo - 1), anchor=None
                    )
                else:
                    next_phase = replace(next_phase, move=0, backoff=new_bo, waits=0, anchor=None)
            elif isinstance(next_phase, Settling):
                new_bo = min(next_phase.then.backoff, 2)
                next_phase = replace(
                    next_phase,
                    then=replace(next_phase.then, move=0, backoff=new_bo, waits=0, anchor=None),
                )
        state = replace(
            state,
            phase=next_phase,
            ceiling=None,
            seen_ceiling=replace(state.ceiling, stepped=False),
        )

    wire_occ = _wire_occupancy(obs)
    # Exact 80% check (5 * occ >= 4 * limit) avoids rounding down at small limits (1 or 2).
    # Count peak wire occupancy on ticks that delivered work so bursty short-latency trials
    # that finish before the tick snapshot are not misclassified as underused.
    effective_occ = max(obs.inflight, wire_occ) if obs.successes > 0 else obs.inflight
    row_full = 5 * effective_occ >= 4 * limit
    wire_full = 5 * wire_occ >= 4 * limit

    if isinstance(state.phase, Trial):
        lat50 = state.phase.latency_s or (obs.latency_s or 0.0)
        lat90 = state.phase.inconclusive_latency_s or (obs_p90 or 0.0)
        if parked_tick:
            phase = replace(
                state.phase,
                opened=state.phase.opened + tick,
                latency_s=lat50,
                inconclusive_latency_s=lat90,
            )
        else:
            # Track continuous underuse/input-bound starvation separately from completions so
            # slow zero-completion or bursty input-bound ticks never wedge a Trial forever.
            # Pause trial settling & tick count on underused/input-bound ticks so pre-starvation
            # samples cannot settle and judge a trial while starved.
            usable_trial_tick = row_full and not obs.input_bound
            if usable_trial_tick:
                phase = replace(
                    state.phase,
                    ticks=state.phase.ticks + 1,
                    latency_s=lat50,
                    inconclusive_latency_s=lat90,
                    underused_s=0.0,
                )
            else:
                phase = replace(
                    state.phase,
                    opened=state.phase.opened + tick,
                    latency_s=lat50,
                    inconclusive_latency_s=lat90,
                    underused_s=state.phase.underused_s + tick,
                )
        state = replace(state, phase=phase)

    if isinstance(state.phase, Settling):
        age = state.clock - state.phase.since
        oldest_work_s = obs.oldest_active_s if obs.active is not None else obs.oldest_s
        draining = (
            oldest_work_s is not None
            and oldest_work_s > age
            and age <= auto.patience_s(obs, state.latency_p90_s)
        )
        if state.clock <= state.phase.until or draining:
            return replace(state, silent_s=0.0, samples=()), parked_tick, row_full, wire_full
        state = replace(state, phase=state.phase.then)

    silent = (
        (not parked_tick if obs.active is not None else True) and obs.inflight >= limit and obs.successes == 0
    )
    state = replace(
        state,
        stall_armed=state.stall_armed or obs.successes > 0,
        silent_s=state.silent_s + tick if silent else 0.0,
    )
    if not obs.input_bound and not parked_tick and row_full:
        clean = obs.successes if obs.clean_successes is None else obs.clean_successes
        sample = Sample(
            clock=state.clock,
            tok_s=obs.tok_s,
            rows_s=obs.successes / tick,
            completions=obs.successes,
            dt_s=tick,
            metric=_obs_metric(obs),
            clean_completions=clean,
        )
        state = replace(
            state,
            samples=_keep_samples(state.samples + (sample,), limit, in_trial=isinstance(state.phase, Trial)),
        )
    return state, parked_tick, row_full, wire_full


def _cut_for_backpressure(auto: Auto, state: State, obs: Obs, limit: int) -> Decision:
    known = state.ceiling or state.seen_ceiling
    probing_up = isinstance(state.phase, Trial) and limit > state.phase.origin
    at_known = (
        known is not None
        and _below(known.limit) <= limit <= _above(known.limit)
        and (probing_up or limit >= known.limit or not known.stepped)
    )
    stepped = at_known and not probing_up and known is not None and limit < known.limit
    lowest = min(limit, state.ceiling.limit) if state.ceiling is not None else limit
    state = replace(state, ceiling=Ceiling(lowest, state.clock, stepped=stepped))
    new = _below(limit) if at_known else limit // 2
    return auto.cut(state, obs, limit, new, "cut:bp")


def _trial_inconclusive(auto: Auto, state: State, obs: Obs, limit: int, row_full: bool) -> Decision | None:
    """Exit continuously underused or input-bound trials cleanly instead of hanging forever
    in hold:ack or hold:input_bound."""
    trial = state.phase
    if not isinstance(trial, Trial):
        return None
    tick = _tick(obs)
    inconc_horizon = max(3 * tick, 2 * (trial.inconclusive_latency_s or trial.latency_s))
    if (not row_full or obs.input_bound) and trial.underused_s >= inconc_horizon:
        then = Steady(backoff=min(auto.MAX_BACKOFF, trial.backoff * 2), move=trial.move + 1)
        return (
            auto.clamp(state, trial.origin),
            "trial:inconclusive",
            auto.settle(state, obs, then, disarm_stall=False),
        )
    return None


def _judge_trial(auto: Auto, state: State, obs: Obs, limit: int) -> Decision:
    trial = state.phase
    assert isinstance(trial, Trial)
    up = limit > trial.origin

    reading = auto.evidence(state, limit)
    ratio = reading.ratio(trial.ref) if reading is not None else None
    settled = trial.ticks >= 3 and state.clock >= trial.settled_by()

    need = auto.improve
    if up and trial.latency_s > 0 and obs.latency_s is not None:
        lat_ratio = obs.latency_s / trial.latency_s
        if lat_ratio >= 1.0 + auto.EFFICIENCY_SLOPE * (trial.widen - 1.0):
            need = max(need, auto.EFFICIENCY_IMPROVE)

    clean_total = sum(x.clean_completions for x in _evidence_slice(state)) if len(state.samples) >= 2 else 0
    has_clean = clean_total > 0
    # Before settled_by(), queue latency hasn't finished climbing yet, so require the stronger
    # EFFICIENCY_IMPROVE bar to early-keep (real ramps easily clear 1.10; noise on a flat server
    # waits for settled_by() where lat_ratio is truthful).
    gain = up and has_clean and ratio is not None and ratio >= max(need, auto.EFFICIENCY_IMPROVE)
    if ratio is None or not (settled or gain):
        return limit, "hold:ack", state

    if up:
        kept = has_clean and ratio >= need
    else:
        min_keep = max(1.0 / auto.improve, 1.0 - (1.0 - trial.widen) * auto.DOWN_LOSS_SLOPE)
        kept = ratio >= min_keep
    if kept:
        steady = Steady() if up else Steady(move=trial.move, anchor=trial.ref)
        return limit, "hold:kept", replace(state, phase=steady, samples=())
    then = Steady(backoff=min(auto.MAX_BACKOFF, trial.backoff * 2), move=trial.move + 1)
    return auto.clamp(state, trial.origin), "revert", auto.settle(state, obs, then, disarm_stall=False)


def _open_trial(auto: Auto, state: State, obs: Obs, limit: int, wire_full: bool) -> Decision:
    reading = auto.evidence(state, limit)
    if reading is None or reading.nothing or state.silent_s > 0:
        return limit, "hold:ack", state
    phase = state.phase
    assert isinstance(phase, Steady)

    if phase.waits + 1 < phase.backoff:
        waiting = replace(phase, waits=phase.waits + 1)
        return limit, "hold:plateau", replace(state, phase=waiting, samples=())

    clean_total = sum(x.clean_completions for x in _evidence_slice(state))
    can_widen = wire_full and clean_total > 0

    # Check eligibility BEFORE drawing jitter so a fresh 0 draw is never discarded on hold:underused.
    if not can_widen and (state.ceiling is not None or limit <= auto.min):
        return limit, "hold:underused", state

    jitter = phase.jitter
    if jitter is None:
        jitter = auto.rng.randint(0, auto.JITTER_TICKS) if phase.backoff > 1 else 0
    if jitter > 0:
        return limit, "hold:jitter", replace(state, phase=replace(phase, jitter=jitter - 1))

    move = phase.move
    # At an ACTIVE backpressure ceiling below _below(ceiling), skip down-moves so recovery climbs
    # back toward the ceiling; once released (state.ceiling is None), downward exploration resumes
    # normally so a transient historical burst never permanently traps the window high.
    if state.ceiling is not None and limit < _below(state.ceiling.limit):
        for _ in range(len(auto.MOVES)):
            if auto.MOVES[move % len(auto.MOVES)] > 1:
                break
            move += 1

    # When widening is disallowed (low wire occupancy or retry-only completions), advance past
    # widening moves to the next downward move cleanly in the same tick.
    if not can_widen:
        for _ in range(len(auto.MOVES)):
            if auto.MOVES[move % len(auto.MOVES)] < 1:
                break
            move += 1

    factor = auto.MOVES[move % len(auto.MOVES)]
    raw = max(limit + 1, round(limit * factor)) if factor > 1 else min(limit - 1, round(limit * factor))
    new = auto.clamp(state, raw)
    seen = state.seen_ceiling
    if state.ceiling is None and seen is not None and limit <= seen.limit < new:
        new = min(new, _above(seen.limit))
    if new == limit or (factor < 1 and state.ceiling is not None):
        skipped = replace(
            state,
            phase=replace(phase, waits=0, move=move + 1, anchor=None, jitter=None),
            samples=(),
        )
        at_floor = factor < 1 and state.ceiling is None
        return limit, "hold:floor" if at_floor else "hold:ceiling", skipped

    ref = phase.anchor if new < limit and phase.anchor is not None else reading
    trial = Trial(
        origin=limit,
        ref=ref,
        opened=state.clock,
        widen=new / limit,
        move=move,
        backoff=phase.backoff,
        latency_s=state.latency_s or 0.0,
        inconclusive_latency_s=state.latency_p90_s or state.latency_s or 0.0,
    )
    return new, "trial:up" if new > limit else "trial:down", replace(state, phase=trial, samples=())


def step(auto: Auto, state: State, obs: Obs, limit: int) -> Decision:
    """Pure single-tick transition for `Auto`: flat priority order, top to bottom."""
    state, parked_tick, row_full, wire_full = _observe(auto, state, obs, limit)

    # 1. Cooldown while previous cut/revert drains.
    if isinstance(state.phase, Settling):
        return limit, "hold:cooldown", state

    # 2. Backpressure share at or above bp_frac.
    if obs.backpressure and obs.backpressure >= auto.bp_frac * (obs.backpressure + obs.successes):
        return _cut_for_backpressure(auto, state, obs, limit)

    # 3. Stall: full window silent for >= p90-scaled patience (once per episode).
    patience = auto.patience_s(obs, state.latency_p90_s)
    if state.stall_armed and state.silent_s >= patience:
        if obs.active is None or obs.oldest_active_s is None or obs.oldest_active_s >= patience:
            return auto.cut(state, obs, limit, limit // 2, "cut:stall")

    # 4. Expired underused trial exits before input_bound hold so backlog-induced sink waits
    #    cannot trap an open trial indefinitely.
    inconc = _trial_inconclusive(auto, state, obs, limit, row_full)
    if inconc is not None:
        return inconc

    # 5. Client-side bottleneck (source/prep/sink starving admission).
    if obs.input_bound:
        return limit, "hold:input_bound", state

    # 6. Parked tick (all admitted rows sleeping in quota/backoff waits).
    if parked_tick:
        return limit, "hold:parked", state

    # 7. Open trial: judge once settled or on clear clean gain (only on a fresh full tick).
    if isinstance(state.phase, Trial):
        if not row_full:
            return limit, "hold:ack", state
        return _judge_trial(auto, state, obs, limit)

    # 8. Underused row window: source/backlog sets the pace.
    if not row_full:
        return limit, "hold:underused", state

    # 9. Steady: collect evidence, wait backoff/jitter, open next trial.
    return _open_trial(auto, state, obs, limit, wire_full)
