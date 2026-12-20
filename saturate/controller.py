"""Controllers: pure sans-IO decide(obs, limit) -> new limit.

`Auto` searches for the window with the most delivered throughput (a hill climber) and cuts on
overload; engine gauges, when there are any, feed the cuts and hold trials while a queue
stands. The controller never knows where an observation came from (HTTP scrape, in-process
engine, nowhere) — that's the SignalSource seam's job.
"""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from saturate import settings
from saturate.settings import Setting

if TYPE_CHECKING:  # the controller stays free of I/O imports at run time
    from saturate.signals import Capacity

TICK_S = 2.0  # nominal tick period: the loop sleeps this long, and tick-count floors are multiples of it
BP_CEILING_RELEASE_S = 300.0  # backpressure-free seconds before the backpressure ceiling is released
MAX_SAMPLES = 16  # minimum recent ticks kept; slow windows keep more, up to MAX_EVIDENCE_TICKS
MAX_EVIDENCE_TICKS = 1024  # cap on ticks kept for one evidence window (~34 min at 2 s/tick)


@dataclasses.dataclass
class Obs:
    """One controller observation: signals and counters measured over a tick."""

    waiting: int | None = None  # engine queue depth (None = no gauges)
    running: int | None = None
    inflight: int = 0  # our requests currently in flight
    backpressure: int = 0  # saturation-shaped 429/timeout events since last tick
    successes: int = 0  # completed requests since last tick
    input_bound: bool = False  # admission starved by the source, not the engine
    kv: float | None = None  # kv-cache utilisation gauge (0-1)
    hits: float | None = None  # prefix-cache hit rate (0-1): SGLang's gauge, or derived from vLLM's counters
    tok_s: float | None = None  # delivered tokens/sec this tick; 0.0 = nothing delivered, None = unobservable
    preempts: int | None = None  # cumulative preemption count
    latency_s: float | None = None  # p50 duration of recent successful attempts (None = unknown)
    oldest_s: float | None = None  # age of the oldest request in flight (None = nothing in flight)
    tick_s: float | None = None  # seconds since the previous observation (None = TICK_S)
    active: int | None = None  # requests currently on the wire (None = not tracked; fall back to inflight)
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
    """One tick's throughput: tokens/s when the engine reports them, and completions/s."""

    clock: float
    tok_s: float | None
    rows_s: float
    completions: int


@dataclass(frozen=True)
class Reading:
    """Mean throughput over some samples. `tok_s` is None unless every sample had tokens."""

    tok_s: float | None
    rows_s: float

    def ratio(self, other: Reading) -> float:
        """self / other, in tokens when both have positive token throughput, else in completions
        (like with like: zero-token successes are compared by rows/s)."""
        if self.tok_s is not None and other.tok_s is not None and self.tok_s > 0 and other.tok_s > 0:
            return self.tok_s / other.tok_s
        return self.rows_s / other.rows_s if other.rows_s else float("inf")

    @property
    def nothing(self) -> bool:
        """Nothing delivered: no completed rows, so no basis to compare a trial with. Explicit
        zero tokens on successful rows is not nothing: throughput then falls back to rows/s."""
        return self.rows_s == 0


@dataclass(frozen=True)
class Steady:
    """Holding the window. The next trial opens once `backoff` evidence windows have passed
    (`waits` counts them) and moves the window by MOVES[move]. `anchor` is the reading where a
    run of kept moves down began: every move in the run is judged against it, so small losses
    cannot add up. `jitter` is the number of due ticks the trial still waits after a failed
    trial (drawn once the backoff is out; None until then). It counts only ticks on which the
    trial was due, so a hold that every client sharing an endpoint sees (a queue in band, a
    starved source) does not spend it and put them back in step."""

    waits: int = 0
    backoff: int = 1
    move: int = 0
    anchor: Reading | None = None
    jitter: int | None = None


@dataclass(frozen=True)
class Trial:
    """The window moved from `origin` by MOVES[move] (`widen` = new / origin). It is judged
    against `ref`, the reading just before the move, once three ticks and two latencies at the
    trial window have passed: the latency at the start (or the first one seen, if none was
    known), times `widen` (at flat throughput latency grows with the window, by Little's law)."""

    origin: int
    ref: Reading  # the reading before the move (for a move down: the run's anchor)
    opened: float
    widen: float
    move: int
    backoff: int
    latency_s: float = 0.0  # the latency the trial's wait is based on (0 until one is known)
    ticks: int = 0

    def settled_by(self) -> float:
        """The clock time from which the trial window's own readings have arrived."""
        return self.opened + 2 * self.latency_s * max(1.0, self.widen)


@dataclass(frozen=True)
class Settling:
    """After a cut or a revert at clock `since`, the old window's requests drain until `until`
    (longer while the oldest request in flight predates the change); then `then`."""

    since: float
    until: float
    then: Steady


@dataclass(frozen=True)
class Ceiling:
    """The lowest window that met backpressure, at clock `met`; released BP_CEILING_RELEASE_S
    later, because a provider's limit can rise. `stepped` marks a ceiling set by a 1/8
    backpressure step below a ceiling while holding, so continued backpressure halves instead
    of ratcheting down by 1/8 per cut when capacity drops."""

    limit: int
    met: float
    stepped: bool = False


@dataclass(frozen=True)
class State:
    clock: float = 0.0  # seconds observed so far
    phase: Steady | Trial | Settling = Steady()
    ceiling: Ceiling | None = None
    seen_ceiling: Ceiling | None = None  # the last ceiling, kept after it is released
    samples: tuple[Sample, ...] = ()  # evidence since the last change: one per used tick
    latency_s: float | None = None  # the last request latency seen (timeouts report none)
    acked_ever: bool = False  # queue gauges mean nothing before the first completion ever
    silent_s: float = 0.0  # seconds of a full window with nothing completing
    stall_armed: bool = False  # a completion has arrived since the last change drained
    preempts: int | None = None  # the engine's preemption counter as last seen (None: not reported)
    preempted: int = 0  # preemptions since the previous tick


# every reason a decision can give: the tick's `reason` in telemetry (CONTRACT §6)
Reason = Literal[
    "hold",
    "hold:ack",
    "hold:cooldown",
    "hold:input_bound",
    "hold:kept",
    "hold:plateau",
    "hold:jitter",
    "hold:ceiling",
    "hold:floor",
    "cut:bp",
    "cut:kv",
    "cut:stall",
    "cut:queue",
    "revert",
    "trial:up",
    "trial:down",
]
Decision = tuple[int, Reason, State]


def _tick(obs: Obs) -> float:
    return obs.tick_s or TICK_S


def _is_parked(obs: Obs, tick: float) -> bool:
    """True when wire activity is tracked, nothing completed this tick, and either no attempt is
    on the wire (all admitted rows are parked in sleeps/waits) or every active on-wire attempt
    is a brief retry probe (active_retries >= active and oldest_active_s < tick). Any active
    fresh first attempt keeps the tick unparked."""
    if obs.active is None or obs.successes > 0:
        return False
    if obs.active == 0:
        return True
    return obs.active_retries >= obs.active and obs.oldest_active_s is not None and obs.oldest_active_s < tick


def _above(ceiling: int) -> int:
    """The window an eighth over a backpressure ceiling, and at least one over it: the most a
    probe of it may try."""
    return max(ceiling + 1, ceiling * 9 // 8)


def _below(ceiling: int) -> int:
    """The window an eighth under a backpressure ceiling: where growth stops."""
    return ceiling - max(1, ceiling // 8)


MAX_COUNT = 10**9  # any count past this is a typo; past ~10**300 it overflows a float mid-run
AUTO_SETTINGS = (
    Setting("target_waiting", whole=True, low=1, high=MAX_COUNT),  # 0 cuts on any queue at all
    Setting("initial", whole=True, low=1, high=MAX_COUNT, optional=True),
    Setting("min_limit", whole=True, low=1, high=MAX_COUNT),  # 0 deadlocks admission
    Setting("max_limit", whole=True, low=1, high=MAX_COUNT),
    Setting("step", whole=True, low=1, high=MAX_COUNT),
    Setting("stall_ticks", whole=True, low=1, high=MAX_COUNT),
    Setting("kv_hi", whole=False, low=0, high=1, low_open=True),
    Setting("hits_lo", whole=False, low=0, high=1),
    Setting("improve", whole=False, low=1, low_open=True, high_open=True),  # at 1, noise alone keeps moves up
    Setting("bp_frac", whole=False, low=0, high=1),
    Setting("seed", whole=True, optional=True),
)


class Auto:
    """Find the window with the most throughput by trial and error; cut on overload.

    The search is a hill climber. Holding a window, Auto measures its throughput (tokens/s, or
    rows/s when tokens are absent or explicit 0; `tok_s` is compared only when both readings
    have positive token throughput). Then it tries one move, a *trial*: the window
    times the next factor of MOVES (x2, x4, x1.5, x1.25, x7/8, then over again). Once the trial
    window's own readings have arrived, its throughput is compared with the reading just before
    the move:
    - kept: up by `improve` (5%) for a wider window, or not down by `improve` for a narrower
      one. A kept move up starts MOVES over at x2, so while each doubling pays, Auto keeps
      doubling (slow-start). A kept move down tries down again, and every move in such a run
      is judged against the reading where the run began, so small losses cannot add up.
    - reverted: anything else. Auto goes back, moves on to the next factor, and waits twice as
      many evidence windows before the next trial (1, 2, 4 ... 32). A plateau is retried
      rarely but never given up on, so a later rise in capacity is found.
    The x4 move crosses a stretch where throughput is flat (SGLang's from 32 to 64) that a
    doubling cannot see past; x7/8 trims a window that overshot the engine's cap. The window
    starts at `initial` if given; else at the engine's reported capacity when the engine
    reports one (begin: SGLang, llama.cpp, TEI, TensorRT-LLM 1.3 or later); else at 64, so most
    of a short run is not spent ramping.

    A trial's readings arrive one request latency late, and a wider window has a longer latency
    at flat throughput (Little's law), so a trial is judged only after two latencies at its
    window and three ticks. A gain is kept as soon as it shows; a loss waits until then.

    decide() tries these rules in order; the first that applies sets the window and names
    itself in `last_reason`:

    1. hold:cooldown — after a cut or revert, hold while the old window's requests drain: at
       least max(2 ticks, the last latency seen) (3 ticks before any latency), and longer while
       the oldest request in flight predates the change (draining capped at the stall patience).
       Nothing the old window does meanwhile is evidence.
    2. cut:bp — backpressure (429/timeout/5xx) on at least `bp_frac` of this tick's outcomes:
       halve, and remember the window as a ceiling; growth then stops an eighth under it. A
       share, not any event: one row that always fails is not overload. At a ceiling met
       before (this one, or one released earlier), step just under it instead of halving —
       unless the previous cut already stepped below a ceiling while holding and backpressure
       continues, in which case halve (capacity dropped).
       A ceiling is released after BP_CEILING_RELEASE_S, because a provider's limit can rise;
       the first move past it then goes at most an eighth past it, never x2 or x4.
    3. cut:kv — KV high with a low (or absent) prefix-hit rate and, where the engine counts
       preemptions (vLLM; SGLang's retractions), a preemption this tick: halve.
    4. cut:stall — window full and nothing completing for `stall_ticks` ticks, or 3x the
       latency when known, whichever is longer: halve. Once per episode: the next needs a
       completion after the last cut has drained (a trial revert keeps stall armed).
    5. hold:input_bound — the source, not the engine, is starving admission.
    6. cut:queue — engine queue above target (waiting > hi): step down by the excess, at least
       `step`, at most half the window (the queue may hold other clients' requests). Not before
       the first completion ever: a cold engine queues the whole initial window.
    7. hold — wire activity is tracked, nothing completed this tick, and no attempt has been
       continuously active across the tick (all admitted rows parked in a paced 429 Retry-After
       sleep or retry backoff, or only brief retry probes started during this tick): hold the
       window and search state without judging an open trial on stale evidence or opening a new one.
    8. hold:kept / revert / hold:ack — a trial is open: judge it once its evidence is in.
    9. hold — window under 80% used (the source sets the pace), or a queue in band.
    10. hold:ack / hold:plateau / hold:jitter / trial:up / trial:down / hold:ceiling / hold:floor
       — steady: wait for an evidence window (`limit` completions and two throughput samples),
       wait out the backoff and, after a failed trial, a random 0 to JITTER_TICKS more ticks on
       which the trial is due (clients sharing one endpoint must not open trials in lockstep;
       `seed` fixes the schedule), then open the next trial. A move that the bounds or the ceiling make empty
       is skipped; there is no move down at a backpressure ceiling (nothing waits there).

    A cut during a trial counts as a failed trial: the window goes no higher than where the
    trial began (except a queue cut, which steps by what the gauge shows). Every rule in RULES is
    a sans-IO function of (Auto, State, Obs, limit) (the only thing it changes is the jitter's
    random generator, auto.rng); the state is frozen dataclasses (State, and
    its phase: Steady, Trial or Settling). Durations are integrated in seconds from the
    observed `tick_s` (TICK_S when absent).
    """

    MOVES: tuple[float, ...] = (2.0, 4.0, 1.5, 1.25, 0.875)
    MAX_BACKOFF = 32  # evidence windows between trials on a long plateau
    JITTER_TICKS = 4  # after a failed trial, a due trial waits a random 0 to this many due ticks

    DEFAULT_INITIAL = 64  # the start when neither the caller nor the engine says otherwise

    def __init__(
        self,
        target_waiting: int = 8,
        initial: int | None = None,
        min_limit: int = 2,
        max_limit: int = 512,
        step: int = 8,
        kv_hi: float = 0.9,
        hits_lo: float = 0.5,
        improve: float = 1.05,
        stall_ticks: int = 3,
        bp_frac: float = 0.05,
        seed: int | None = None,
    ):
        vals = settings.coerce(
            "Auto",
            AUTO_SETTINGS,
            dict(
                target_waiting=target_waiting,
                initial=initial,
                min_limit=min_limit,
                max_limit=max_limit,
                step=step,
                kv_hi=kv_hi,
                hits_lo=hits_lo,
                improve=improve,
                stall_ticks=stall_ticks,
                bp_frac=bp_frac,
                seed=seed,
            ),
        )
        target_waiting, initial = vals["target_waiting"], vals["initial"]
        min_limit, max_limit, step = vals["min_limit"], vals["max_limit"], vals["step"]
        kv_hi, hits_lo, improve = vals["kv_hi"], vals["hits_lo"], vals["improve"]
        stall_ticks, bp_frac, seed = vals["stall_ticks"], vals["bp_frac"], vals["seed"]
        if max_limit < min_limit:
            raise ValueError(f"Auto requires min_limit <= max_limit, not {min_limit} > {max_limit}")
        self.lo, self.hi = max(1, target_waiting // 4), target_waiting * 2
        self.step = step
        self.kv_hi, self.hits_lo, self.improve = kv_hi, hits_lo, improve
        self.stall_ticks, self.bp_frac = stall_ticks, bp_frac
        # the caller's configuration, never changed: each run's bounds are worked out from it (begin)
        self.config = (initial, min_limit, max_limit)
        # trial jitter: clients sharing one endpoint must not open trials in lockstep, so each
        # draws its own delays (None: from the OS, so no two Autos share a schedule)
        self.rng = random.Random(seed)
        self.begin(None)

    def decide(self, obs: Obs | dict, limit: int) -> int:
        obs = as_obs(obs)
        state = _observe(self, self.state, obs, limit)
        for rule in RULES:
            decision = rule(self, state, obs, limit)
            if decision is not None:
                new, self.last_reason, self.state = decision
                return new
        raise AssertionError("RULES must end in a rule that always applies")

    def begin(self, capacity: Capacity | None) -> None:
        """Start a run: this run's bounds and start, from the caller's configuration and the
        engine's reported `capacity` (None: none reported), and a fresh search state. The same
        Auto can run again, against the same engine or another.

        An engine that queues past its capacity starts above it, by min(capacity, 2 x
        target_waiting): a few waiting requests refill a slot as soon as it frees, which a window
        of exactly the capacity does not (llama.cpp, 8 slots: a window of 16 beat 8 by 9%), and
        that queue sits inside the band the queue cut allows. An engine that rejects past its
        capacity (TEI: 429s) starts at it and never goes above it, the caller's own start and
        bounds included. The caller's `initial` otherwise wins; with neither, DEFAULT_INITIAL."""
        initial, min_limit, max_limit = self.config
        self.min, self.max = min_limit, max_limit
        start = initial
        if capacity is not None and capacity.requests > 0:
            n = capacity.requests
            if not capacity.queues:  # a hard limit: nothing above it is ever admitted
                self.max, self.min = min(self.max, n), min(self.min, n)
            if start is None:
                start = n + min(n, self.hi) if capacity.queues else n
        start = self.DEFAULT_INITIAL if start is None else start
        self.initial = min(self.max, max(self.min, start))
        self.state = State()
        self.last_reason: Reason = "hold"

    def note_pause(self) -> None:
        """Hold search state across an external pause (e.g. open circuit breaker) so paused
        ticks do not trigger false stall/KV cuts, dilute throughput samples, or judge a
        pre-outage Trial against cold post-recovery traffic."""
        phase = Steady() if isinstance(self.state.phase, (Trial, Settling)) else self.state.phase
        self.state = replace(
            self.state,
            phase=phase,
            samples=(),
            silent_s=0.0,
            preempts=None,
            preempted=0,
        )
        self.last_reason = "hold"

    # --- helpers ----------------------------------------------------------------------------------

    def clamp(self, state: State, n: int) -> int:
        """`n` within [min_limit, max_limit] and under any backpressure ceiling; min_limit wins."""
        top = self.max if state.ceiling is None else min(self.max, _below(state.ceiling.limit))
        return max(self.min, min(top, n))

    def patience_s(self, obs: Obs, latency_s: float | None = None) -> float:
        """Seconds of a full, silent window that count as a stall."""
        floor = self.stall_ticks * _tick(obs)
        latency = obs.latency_s if obs.latency_s is not None else latency_s
        return floor if latency is None else max(floor, 3 * latency)

    def settle(self, state: State, obs: Obs, then: Steady, *, disarm_stall: bool = True) -> State:
        """Enter Settling: hold for max(2 ticks, the latency), 3 ticks if it is unknown. Cuts
        disarm `stall_armed` (one cut per episode); a trial revert keeps it armed so a hang right
        after reverting still fires `cut:stall` once settling drains."""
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

    def cut(
        self, state: State, obs: Obs, limit: int, new: int, reason: Reason, keep_target: bool = False
    ) -> Decision:
        """The one way down that is not a trial. A trial that meets a cut failed: the next trial
        tries the next move, and the window goes no higher than where the trial began, unless
        `keep_target` (a queue gauge says exactly how far to step down)."""
        then = Steady()
        if isinstance(state.phase, Trial):
            new = new if keep_target else min(new, state.phase.origin)
            then = Steady(backoff=min(self.MAX_BACKOFF, state.phase.backoff * 2), move=state.phase.move + 1)
        new = self.clamp(state, new)
        if new >= limit:  # at the floor already
            return limit, "hold:floor", replace(state, phase=then)
        return new, reason, self.settle(state, obs, then)

    def evidence(self, state: State, limit: int) -> Reading | None:
        """Mean throughput once `limit` completions and two samples are in, over the kept
        samples (at least the most recent MAX_SAMPLES ticks, more when requests take longer so a
        slow window does not starve, capped at MAX_EVIDENCE_TICKS) except the first: the first
        after a change still describes the old window. Returns None when the most recent
        MAX_SAMPLES ticks delivered nothing (an earlier burst cannot qualify a silent window). A
        settled trial's samples still include some from before it settled, which dilutes a small
        gain at short latencies; judging on post-settle samples alone measured worse (more
        latency, a slower ramp), so this is a trade-off."""
        if sum(x.completions for x in state.samples) < limit or len(state.samples) < 2:
            return None
        if not any(x.completions for x in state.samples[-MAX_SAMPLES:]):
            return None
        samples = state.samples[1:]
        rows = sum(x.rows_s for x in samples) / len(samples)
        has_tokens = all(x.tok_s is not None for x in samples)
        tok = sum(x.tok_s or 0.0 for x in samples) / len(samples) if has_tokens else None
        return Reading(tok, rows)


# --- per-tick bookkeeping ----------------------------------------------------------------------------


def _keep_samples(samples: tuple[Sample, ...], limit: int) -> tuple[Sample, ...]:
    """Keep at least MAX_SAMPLES recent ticks, and enough ticks to hold `limit` completions
    (capped at MAX_EVIDENCE_TICKS) so slow requests (> ~32 s) do not starve evidence()."""
    if len(samples) <= MAX_SAMPLES:
        return samples
    start = max(0, len(samples) - MAX_EVIDENCE_TICKS)
    total = sum(x.completions for x in samples[start:])
    while len(samples) - start > MAX_SAMPLES and total - samples[start].completions >= limit:
        total -= samples[start].completions
        start += 1
    return samples[start:]


def _observe(auto: Auto, state: State, obs: Obs, limit: int) -> State:
    tick = _tick(obs)
    parked_tick = _is_parked(obs, tick)
    state = replace(
        state,
        clock=state.clock + tick,
        acked_ever=state.acked_ever or obs.successes > 0,
        latency_s=obs.latency_s if obs.latency_s is not None else state.latency_s,
    )
    # the engine's preemption counter, every tick (in a cooldown too, so the next window is not
    # charged with the last one's): preemptions since the previous reading. A missing reading
    # starts over, so a later one is not charged with what happened in the gap. A counter that
    # goes down (an engine, or one of several summed, restarted) may hide preemptions, so that
    # tick counts as one: the KV rule then acts as it would without a counter.
    if obs.preempts is None:
        state = replace(state, preempts=None, preempted=0)
    else:
        since = obs.preempts - state.preempts if state.preempts is not None else 0
        state = replace(state, preempts=obs.preempts, preempted=since if since >= 0 else 1)
    if state.ceiling is not None and state.clock - state.ceiling.met >= BP_CEILING_RELEASE_S:
        state = replace(state, ceiling=None, seen_ceiling=replace(state.ceiling, stepped=False))
    if isinstance(state.phase, Trial):
        # the latency at the trial's start, or the first one seen if none was known then; not a
        # later one, which an overshooting trial inflates with its own queueing
        latency = state.phase.latency_s or obs.latency_s or 0.0
        if parked_tick:
            # parked quota-sleep time is not a tick of the trial window: shift `opened` so it
            # does not count toward settled_by()
            phase = replace(state.phase, opened=state.phase.opened + tick, latency_s=latency)
        else:
            phase = replace(state.phase, ticks=state.phase.ticks + 1, latency_s=latency)
        state = replace(state, phase=phase)
    if isinstance(state.phase, Settling):
        age = state.clock - state.phase.since
        oldest_work_s = obs.oldest_active_s if obs.active is not None else obs.oldest_s
        draining = (
            oldest_work_s is not None and oldest_work_s > age and age <= auto.patience_s(obs, state.latency_s)
        )
        if state.clock <= state.phase.until or draining:
            return replace(state, silent_s=0.0, samples=())  # the old window is not evidence
        state = replace(state, phase=state.phase.then)  # drained
    if obs.active is not None:
        silent = not parked_tick and obs.inflight >= limit and obs.successes == 0
    else:
        silent = obs.inflight >= limit and obs.successes == 0
    state = replace(
        state,
        stall_armed=state.stall_armed or obs.successes > 0,
        silent_s=state.silent_s + tick if silent else 0.0,
    )
    if (
        not obs.input_bound and not parked_tick and obs.inflight >= int(limit * 0.8)
    ):  # only a used window is evidence
        sample = Sample(state.clock, obs.tok_s, obs.successes / tick, obs.successes)
        state = replace(state, samples=_keep_samples(state.samples + (sample,), limit))
    return state


Rule = Callable[[Auto, State, Obs, int], "Decision | None"]
Condition = Callable[[Auto, State, Obs, int], bool]
Action = Callable[[Auto, State, Obs, int], Decision]


# --- primitives: a rule is a condition and the action taken when it holds ---------------------


def when(condition: Condition, action: Action) -> Rule:
    """The rule that takes `action` when `condition` holds, and otherwise makes no decision."""

    def rule(auto: Auto, state: State, obs: Obs, limit: int) -> Decision | None:
        if condition(auto, state, obs, limit):
            return action(auto, state, obs, limit)
        return None

    condition_name = getattr(condition, "__name__", repr(condition))
    action_name = getattr(action, "__name__", repr(action))
    rule.__name__ = f"when({condition_name}, {action_name})"  # readable when RULES is printed
    return rule


def hold(reason: Reason) -> Action:
    """Keep the window and the state."""

    def action(auto: Auto, state: State, obs: Obs, limit: int) -> Decision:
        return limit, reason, state

    action.__name__ = f"hold({reason!r})"
    return action


def halve(reason: Reason) -> Action:
    """Cut to half the window, through Auto.cut (bounds, and a failed trial's handling)."""

    def action(auto: Auto, state: State, obs: Obs, limit: int) -> Decision:
        return auto.cut(state, obs, limit, limit // 2, reason)

    action.__name__ = f"halve({reason!r})"
    return action


# --- conditions -------------------------------------------------------------------------------


def settling(auto: Auto, state: State, obs: Obs, limit: int) -> bool:
    return isinstance(state.phase, Settling)


def overloaded(auto: Auto, state: State, obs: Obs, limit: int) -> bool:
    """Backpressure on at least `bp_frac` of this tick's outcomes."""
    return bool(obs.backpressure) and obs.backpressure >= auto.bp_frac * (obs.backpressure + obs.successes)


def kv_full(auto: Auto, state: State, obs: Obs, limit: int) -> bool:
    """KV high and prefix hits low; with no hit rate this tick (prefix caching off, or on vLLM
    no new query since the last scrape), high KV is unverifiably benign, so it counts as full.
    Where the engine counts preemptions (vLLM; SGLang's retractions), only with a preemption
    this tick as well: a full cache without one is a busy engine at its best, as a large model
    runs."""
    if obs.preempts is not None and state.preempted == 0:
        return False
    return obs.kv is not None and obs.kv >= auto.kv_hi and (obs.hits is None or obs.hits < auto.hits_lo)


def stalled(auto: Auto, state: State, obs: Obs, limit: int) -> bool:
    patience = auto.patience_s(obs, state.latency_s)
    if not (state.stall_armed and state.silent_s >= patience):
        return False
    if obs.active is not None and obs.oldest_active_s is not None:
        return obs.oldest_active_s >= patience
    return True


def input_bound(auto: Auto, state: State, obs: Obs, limit: int) -> bool:
    return obs.input_bound


def queue_above_band(auto: Auto, state: State, obs: Obs, limit: int) -> bool:
    """More waiting than the band allows, once anything has completed (a cold engine queues the
    whole initial window)."""
    return state.acked_ever and obs.waiting is not None and obs.waiting > auto.hi


def parked(auto: Auto, state: State, obs: Obs, limit: int) -> bool:
    return _is_parked(obs, _tick(obs))


def trial_open(auto: Auto, state: State, obs: Obs, limit: int) -> bool:
    return isinstance(state.phase, Trial)


def underused_or_queue_in_band(auto: Auto, state: State, obs: Obs, limit: int) -> bool:
    """Under 80% of the window in flight (the source sets the pace), or a queue at or above the
    band's lower bound: a queue in band, or (before the first completion, when queue_above_band
    does not apply yet) above it."""
    headroom = obs.waiting is None or obs.waiting < auto.lo
    return not (headroom and obs.inflight >= int(limit * 0.8))


def always(auto: Auto, state: State, obs: Obs, limit: int) -> bool:
    return True


# --- actions that need more than a primitive --------------------------------------------------


def cut_for_backpressure(auto: Auto, state: State, obs: Obs, limit: int) -> Decision:
    """Remember the window as a ceiling. At a ceiling met before, step just under it — unless
    the previous cut already stepped below a ceiling while holding and backpressure continues
    (capacity dropped); on fresh overload, halve."""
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


def step_down_by_queue(auto: Auto, state: State, obs: Obs, limit: int) -> Decision:
    """Step down by the excess the gauge shows, at least `step` and at most half the window (the
    queue may hold other clients' requests). During a trial too: the queue says where the
    engine's limit is, which is finer than going back to where the trial began."""
    assert obs.waiting is not None
    down = min(max(auto.step, obs.waiting - auto.hi), limit // 2)
    return auto.cut(state, obs, limit, limit - down, "cut:queue", keep_target=True)


def judge_trial(auto: Auto, state: State, obs: Obs, limit: int) -> Decision:
    """A trial holds its window until its evidence is in, then is kept or reverted."""
    trial = state.phase
    assert isinstance(trial, Trial)
    up = limit > trial.origin
    reading = auto.evidence(state, limit)
    ratio = reading.ratio(trial.ref) if reading is not None else None
    settled = trial.ticks >= 3 and state.clock >= trial.settled_by()
    gain = up and ratio is not None and ratio >= auto.improve  # a gain shows even through old readings
    if ratio is None or not (settled or gain):  # wait for the trial window's own readings
        return limit, "hold:ack", state
    kept = ratio >= auto.improve if up else ratio * auto.improve >= 1
    if kept:  # a gain starts MOVES over; a kept move down tries down again, against the same anchor
        steady = Steady() if up else Steady(move=trial.move, anchor=trial.ref)
        return limit, "hold:kept", replace(state, phase=steady, samples=())
    then = Steady(backoff=min(auto.MAX_BACKOFF, trial.backoff * 2), move=trial.move + 1)
    return auto.clamp(state, trial.origin), "revert", auto.settle(state, obs, then, disarm_stall=False)


def open_trial(auto: Auto, state: State, obs: Obs, limit: int) -> Decision:
    """With an evidence window in, the backoff and the jitter waited out, open the next trial."""
    reading = auto.evidence(state, limit)
    if reading is None or reading.nothing or state.silent_s > 0:  # nothing delivered: no basis for a trial
        return limit, "hold:ack", state
    waiting = _wait_for_trial(auto, state, limit)
    if waiting is not None:
        return waiting
    phase = state.phase
    assert isinstance(phase, Steady)
    factor = auto.MOVES[phase.move % len(auto.MOVES)]
    raw = max(limit + 1, round(limit * factor)) if factor > 1 else min(limit - 1, round(limit * factor))
    new = auto.clamp(state, raw)
    seen = state.seen_ceiling
    if state.ceiling is None and seen is not None and limit <= seen.limit < new:
        new = min(new, _above(seen.limit))  # a released ceiling: probe past it by an eighth
    at_ceiling = state.ceiling is not None and limit >= _below(state.ceiling.limit)
    if new == limit or (factor < 1 and at_ceiling):  # nothing to try this way: the next move
        skipped = replace(
            state, phase=replace(phase, waits=0, move=phase.move + 1, anchor=None, jitter=None), samples=()
        )
        at_floor = factor < 1 and not at_ceiling
        return limit, "hold:floor" if at_floor else "hold:ceiling", skipped
    ref = phase.anchor if new < limit and phase.anchor is not None else reading
    trial = Trial(
        origin=limit,
        ref=ref,
        opened=state.clock,
        widen=new / limit,
        move=phase.move,
        backoff=phase.backoff,
        latency_s=state.latency_s or 0.0,
    )
    return new, "trial:up" if new > limit else "trial:down", replace(state, phase=trial, samples=())


def _wait_for_trial(auto: Auto, state: State, limit: int) -> Decision | None:
    """Hold while the backoff runs (hold:plateau), then, after a failed trial, for the jitter
    drawn when the trial fell due (hold:jitter; none in slow-start: backoff 1)."""
    phase = state.phase
    assert isinstance(phase, Steady)
    if phase.waits + 1 < phase.backoff:
        waiting = replace(phase, waits=phase.waits + 1)
        return limit, "hold:plateau", replace(state, phase=waiting, samples=())
    jitter = phase.jitter
    if jitter is None:  # due: draw this trial's jitter
        jitter = auto.rng.randint(0, auto.JITTER_TICKS) if phase.backoff > 1 else 0
    if jitter > 0:
        return limit, "hold:jitter", replace(state, phase=replace(phase, jitter=jitter - 1))
    return None


# --- the rules, in priority order: the first that decides wins ---------------------------------

RULES: tuple[Rule, ...] = (
    when(settling, hold("hold:cooldown")),
    when(overloaded, cut_for_backpressure),
    when(kv_full, halve("cut:kv")),
    when(stalled, halve("cut:stall")),
    when(input_bound, hold("hold:input_bound")),
    when(queue_above_band, step_down_by_queue),
    when(parked, hold("hold")),
    when(trial_open, judge_trial),
    when(underused_or_queue_in_band, hold("hold")),
    when(always, open_trial),
)
