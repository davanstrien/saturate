"""Event-driven pluggable concurrency controller protocol and `EventAuto` implementation.

Pure sans-IO (Python stdlib only): no HTTP, no async primitives, no Prometheus scraping.
Plugs directly into `window=` on `pump()`, `AdaptiveClient()`, and `AdaptiveLimiter()`.

State is partitioned into three explicit, typed sub-structures with `__post_init__` boundary
checks so illegal combinations are unrepresentable by construction:
1. `_Phase = _Ramp | _Steady | _Probe`: phase-local fields live only on the phase that owns
   them (`_Probe.base` is non-optional and strictly positive; `_Probe.opened_at` cannot be
   overwritten by epoch resets; `_Ramp.startup` cannot leak into `_Steady` or `_Probe`).
2. `_EpochWindow` + `_WindowReading`: cohort measurement & Little's Law tokenized goodput
   (`completion + 0.1 * prompt`, metric `"weighted_tokens"`, automatic `"rows"` fallback),
   feeding policy evaluation and `Decision` telemetry from one single reading.
3. `_OverloadState`: separates genuine overload drain pauses (`drain_pause_until`, attributed
   to `paused_s`) from post-429 dispatch pacing (`pace_until`), cut-coalescing (`backoff_until`
   always `>= drain_pause_until`), and ceiling memory (`ceiling`, `ceiling_until`,
   `ceiling_from_5xx`).
"""

from __future__ import annotations

import dataclasses
import math
import random
from typing import Any, Literal, Protocol, overload, runtime_checkable

EventOutcome = Literal["success", "rate_limited", "server_error", "client_error"]
_VALID_OUTCOMES = frozenset(("success", "rate_limited", "server_error", "client_error"))
_VALID_PHASES = frozenset(("ramp", "steady", "probe_up", "probe_down"))
_VALID_METRICS = frozenset(("weighted_tokens", "rows"))

GAIN_BAR = 1.08       # require +8% goodput to justify higher concurrency
DROP_FLOOR = 0.94     # walk down while keeping >=94% of baseline goodput
UTIL_MIN = 0.70       # below 70% occupancy = client/app-limited, discard window
MIN_WINDOW_S = 1.0    # minimum busy time unless startup has turned over a full window
MAX_SAMPLES = 16      # cap cohort samples so high limits still react in <=1 wave
CEIL_HOLD_S = 15.0    # ceiling memory hold after 429 / capacity-5xx
PAUSE_S = 2.0         # default drain pause on bare 429 / backoff cooldown
ERR_BURST = 3         # consecutive fresh 5xx/transport errors required to cut
PROMPT_WEIGHT = 0.1   # prefill-to-decode token work ratio (~10x faster prefill than decode)
STARVE_PROBE_S = 6.0  # revert an open probe if starved of cohort starts for this long
MAX_DECISIONS_BUF = 256
MAX_TOKENS_PER_REQ = 10**12  # finite guard against unbounded int->float overflow


@dataclasses.dataclass(frozen=True, slots=True)
class AttemptEvent:
    """Immutable, boundary-checked per-attempt completion payload for `EventController.on_complete()`.

    Adding future optional fields with defaults (e.g. `ttft_s`, `cached_tokens`, `status_code`)
    stays backwards-compatible with custom `EventController` implementations."""

    now: float
    epoch: object
    latency_s: float
    outcome: EventOutcome = "success"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    retry_after_s: float | None = None
    is_retry: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.now, bool) or not isinstance(self.now, (int, float)):
            raise TypeError(f"AttemptEvent.now must be numeric, got {self.now!r}")
        if isinstance(self.latency_s, bool) or not isinstance(self.latency_s, (int, float)):
            raise TypeError(f"AttemptEvent.latency_s must be numeric, got {self.latency_s!r}")
        if self.outcome not in _VALID_OUTCOMES:
            raise ValueError(
                f"AttemptEvent.outcome must be one of {sorted(_VALID_OUTCOMES)}, got {self.outcome!r}"
            )
        if not isinstance(self.is_retry, bool):
            raise TypeError(f"AttemptEvent.is_retry must be bool, got {self.is_retry!r}")
        for fname in ("prompt_tokens", "completion_tokens"):
            val = getattr(self, fname)
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, int):
                    raise TypeError(f"AttemptEvent.{fname} must be int or None, got {val!r}")
                if val > MAX_TOKENS_PER_REQ:
                    object.__setattr__(self, fname, MAX_TOKENS_PER_REQ)
                elif val < 0:
                    object.__setattr__(self, fname, 0)
        if self.retry_after_s is not None and (
            isinstance(self.retry_after_s, bool) or not isinstance(self.retry_after_s, (int, float))
        ):
            raise TypeError(
                f"AttemptEvent.retry_after_s must be numeric or None, got {self.retry_after_s!r}"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class Decision:
    """Typed, boundary-checked discrete controller decision record serialized into `Tick.decisions`."""

    t: float
    old_limit: int
    new_limit: int
    reason: str
    from_phase: str
    phase: str
    rate: float | None
    base_rate: float | None
    ratio: float | None
    metric: str | None
    avg_inflight: float | None
    cohort_completions: int
    window_busy_s: float
    mean_latency_s: float | None
    mean_work_tokens: float | None
    ceiling: int | None
    pause_remaining_s: float
    retry_after_s: float | None

    def __post_init__(self) -> None:
        if not math.isfinite(self.t):
            raise ValueError(f"Decision.t must be finite, got {self.t!r}")
        if self.old_limit < 1 or self.new_limit < 1:
            raise ValueError(f"Decision limits must be >= 1, got {self.old_limit} -> {self.new_limit}")
        if self.from_phase not in _VALID_PHASES or self.phase not in _VALID_PHASES:
            raise ValueError(f"Invalid Decision phase transition: {self.from_phase!r} -> {self.phase!r}")
        if self.metric is not None and self.metric not in _VALID_METRICS:
            raise ValueError(f"Invalid Decision.metric: {self.metric!r}")
        if self.cohort_completions < 0:
            raise ValueError(f"Decision.cohort_completions must be >= 0, got {self.cohort_completions}")
        for fname in ("window_busy_s", "pause_remaining_s"):
            v = getattr(self, fname)
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"Decision.{fname} must be finite >= 0, got {v!r}")
        for fname in (
            "rate",
            "base_rate",
            "ratio",
            "avg_inflight",
            "mean_latency_s",
            "mean_work_tokens",
            "retry_after_s",
        ):
            v = getattr(self, fname)
            if v is not None and (not math.isfinite(v) or v < 0.0):
                raise ValueError(f"Decision.{fname} must be finite >= 0 or None, got {v!r}")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@runtime_checkable
class EventController(Protocol):
    """Provisional pluggable event-driven concurrency controller interface for `window=`.

    Optional capabilities discovered via `getattr`:
    - `last_reason: str`, `phase: str | None`, `ceiling: int | None`, `active_metric: str`
    - `note_pause(now: float) -> int`, `note_input_bound(now: float) -> int`
    - `on_signal(now: float, signals: Mapping[str, float]) -> int | None`
    - `drain_decisions() -> list[dict[str, Any]]`, `drain_paused_s(now: float | None = None) -> float`
    """

    @property
    def limit(self) -> int: ...

    @property
    def paused_until(self) -> float: ...

    def reset(self) -> None: ...

    def on_start(self, now: float) -> object: ...

    def on_cancel(self, now: float, epoch: object) -> None: ...

    def on_complete(self, event: AttemptEvent, /) -> int: ...


# ------------------------------------------------------------------ typed internal state


@dataclasses.dataclass(slots=True)
class _Ramp:
    """Startup or re-entered upward ramp (`2.0x -> 1.35x` tapered)."""

    base_limit: int | None = None
    base: tuple[float, str] | None = None
    startup: bool = True

    def __post_init__(self) -> None:
        if self.base_limit is not None and self.base_limit < 1:
            raise ValueError(f"_Ramp.base_limit must be >= 1, got {self.base_limit!r}")
        if self.base is not None and (not math.isfinite(self.base[0]) or self.base[0] <= 0.0):
            raise ValueError(f"_Ramp.base rate must be finite > 0, got {self.base!r}")

    @property
    def name(self) -> str:
        return "ramp"


@dataclasses.dataclass(slots=True)
class _Steady:
    """Holding at `base_limit` for two clean windows before opening the next probe."""

    base_limit: int
    base: tuple[float, str] | None
    next_direction: Literal["up", "down"]
    windows_seen: int = 0

    def __post_init__(self) -> None:
        if self.base_limit < 1:
            raise ValueError(f"_Steady.base_limit must be >= 1, got {self.base_limit!r}")
        if self.base is not None and (not math.isfinite(self.base[0]) or self.base[0] <= 0.0):
            raise ValueError(f"_Steady.base rate must be finite > 0, got {self.base!r}")
        if self.windows_seen < 0:
            raise ValueError(f"_Steady.windows_seen must be >= 0, got {self.windows_seen!r}")

    @property
    def name(self) -> str:
        return "steady"


@dataclasses.dataclass(slots=True)
class _Probe:
    """Active single-step trial (`probe_up` or `probe_down`) with mandatory baseline and start clock."""

    direction: Literal["up", "down"]
    base_limit: int
    base: tuple[float, str]
    opened_at: float

    def __post_init__(self) -> None:
        if self.base_limit < 1:
            raise ValueError(f"_Probe.base_limit must be >= 1, got {self.base_limit!r}")
        if not math.isfinite(self.base[0]) or self.base[0] <= 0.0:
            raise ValueError(f"_Probe.base rate must be finite > 0, got {self.base!r}")
        if not math.isfinite(self.opened_at):
            raise ValueError(f"_Probe.opened_at must be finite, got {self.opened_at!r}")

    @property
    def name(self) -> str:
        return "probe_up" if self.direction == "up" else "probe_down"


_Phase = _Ramp | _Steady | _Probe


@dataclasses.dataclass(frozen=True, slots=True)
class _WindowReading:
    """Single validated snapshot of a completed measurement epoch used by policy and telemetry."""

    rate: float
    metric: Literal["weighted_tokens", "rows"]
    avg_inflight: float
    cohort_completions: int
    window_busy_s: float
    mean_latency_s: float | None
    mean_work_tokens: float | None

    def __post_init__(self) -> None:
        if not math.isfinite(self.rate) or self.rate <= 0.0:
            raise ValueError(f"_WindowReading.rate must be finite > 0, got {self.rate!r}")
        if not math.isfinite(self.avg_inflight) or self.avg_inflight < 0.0:
            raise ValueError(f"_WindowReading.avg_inflight must be finite >= 0, got {self.avg_inflight!r}")
        if self.cohort_completions < 1 or not math.isfinite(self.window_busy_s) or self.window_busy_s <= 0.0:
            raise ValueError("invalid _WindowReading cohort/busy_s")


@dataclasses.dataclass(slots=True)
class _EpochWindow:
    """Cohort-tagged measurement accumulators for the current concurrency epoch."""

    epoch: int = 0
    dispatched: int = 0
    pending: int = 0
    had_old_inflight: bool = False
    busy_s: float = 0.0
    area: float = 0.0
    cohort_ok: int = 0
    all_ok: int = 0
    work_tok: float = 0.0
    work_lat: float = 0.0
    work_n: int = 0

    def reset(self, *, in_flight: int) -> None:
        self.epoch += 1
        self.dispatched = 0
        self.pending = 0
        self.had_old_inflight = in_flight > 0
        self.busy_s = 0.0
        self.area = 0.0
        self.cohort_ok = 0
        self.all_ok = 0
        self.work_tok = 0.0
        self.work_lat = 0.0
        self.work_n = 0

    def accumulate_time(self, dt: float, in_flight: int) -> None:
        if dt <= 0.0 or not math.isfinite(dt):
            return
        new_busy = self.busy_s + dt
        new_area = self.area + in_flight * dt
        if math.isfinite(new_busy) and math.isfinite(new_area):
            self.busy_s = new_busy
            self.area = new_area

    def record_success(
        self,
        *,
        is_cohort: bool,
        latency_s: float,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> None:
        self.all_ok += 1
        if not is_cohort:
            return
        self.cohort_ok += 1
        # Require strictly positive finite latency for weighted-token goodput (a zero/missing
        # latency sample would shrink work_lat without shrinking work_tok, inflating rate!).
        if not (math.isfinite(latency_s) and latency_s > 0.0):
            return
        pt = min(MAX_TOKENS_PER_REQ, max(0, prompt_tokens or 0))
        ct = min(MAX_TOKENS_PER_REQ, max(0, completion_tokens or 0))
        work = ct + PROMPT_WEIGHT * pt
        if work > 0.0 and math.isfinite(work):
            new_tok = self.work_tok + work
            new_lat = self.work_lat + latency_s
            if math.isfinite(new_tok) and math.isfinite(new_lat):
                self.work_tok = new_tok
                self.work_lat = new_lat
                self.work_n += 1

    def reading(self) -> _WindowReading | None:
        if not math.isfinite(self.busy_s) or self.busy_s <= 0.0 or self.cohort_ok <= 0:
            return None
        if not math.isfinite(self.area) or self.area < 0.0:
            return None
        avg_c = self.area / self.busy_s
        if not math.isfinite(avg_c):
            return None
        mean_lat = (self.work_lat / self.work_n) if self.work_n > 0 else None
        mean_work = (self.work_tok / self.work_n) if self.work_n > 0 else None
        if (
            self.work_n == self.cohort_ok
            and math.isfinite(self.work_tok)
            and math.isfinite(self.work_lat)
            and self.work_tok > 0.0
            and self.work_lat > 0.0
        ):
            tok_rate = avg_c * self.work_tok / self.work_lat
            if math.isfinite(tok_rate) and tok_rate > 0.0:
                return _WindowReading(
                    rate=tok_rate,
                    metric="weighted_tokens",
                    avg_inflight=avg_c,
                    cohort_completions=self.cohort_ok,
                    window_busy_s=self.busy_s,
                    mean_latency_s=mean_lat,
                    mean_work_tokens=mean_work,
                )
        row_rate = self.all_ok / self.busy_s
        if math.isfinite(row_rate) and row_rate > 0.0:
            return _WindowReading(
                rate=row_rate,
                metric="rows",
                avg_inflight=avg_c,
                cohort_completions=self.cohort_ok,
                window_busy_s=self.busy_s,
                mean_latency_s=mean_lat,
                mean_work_tokens=mean_work,
            )
        return None


@dataclasses.dataclass(slots=True)
class _OverloadState:
    """Separates overload drain pauses, post-429 dispatch pacing, cut coalescing, and ceiling memory."""

    drain_pause_until: float = float("-inf")
    pace_until: float = float("-inf")
    pace_tokens: int = 0
    backoff_until: float = float("-inf")
    ceiling: int | None = None
    ceiling_until: float = float("-inf")
    ceiling_from_5xx: bool = False
    consec_fresh_5xx: int = 0
    paused_acc_s: float = 0.0

    @property
    def paused_until(self) -> float:
        return max(self.drain_pause_until, self.pace_until)

    def peek_ceiling(self, now: float | None) -> int | None:
        """Pure (non-mutating) read of the active exclusive ceiling at `now`."""
        if self.ceiling is not None and now is not None and now >= self.ceiling_until:
            return None
        return self.ceiling

    def expire_ceiling(self, now: float) -> int | None:
        """Clear an expired ceiling in-place (called only by explicit state transitions)."""
        if self.ceiling is not None and now >= self.ceiling_until:
            self.ceiling = None
            self.ceiling_from_5xx = False
        return self.ceiling

    def cap(self, now: float, min_limit: int, max_limit: int) -> int:
        ceil = self.expire_ceiling(now)
        return max_limit if ceil is None else max(min_limit, min(max_limit, ceil - 1))

    def consume_pace_on_start(self, now: float, limit: int) -> None:
        if (
            self.pace_tokens > 0
            and self.backoff_until != float("-inf")
            and now - self.backoff_until >= CEIL_HOLD_S
        ):
            self.pace_tokens = 0
        if self.pace_tokens > 0:
            self.pace_tokens -= 1
            nxt_pace = _safe_deadline(now, 1.0 / max(1, limit))
            if nxt_pace is not None:
                self.pace_until = max(self.pace_until, nxt_pace)

    def record_drain_pause_dt(self, prev_t: float, now: float) -> None:
        if self.drain_pause_until > prev_t:
            p_dt = min(now, self.drain_pause_until) - prev_t
            if p_dt > 0.0 and math.isfinite(p_dt):
                new_p = self.paused_acc_s + p_dt
                if math.isfinite(new_p):
                    self.paused_acc_s = new_p

    def clear_on_breaker_pause(self, now: float) -> None:
        if self.ceiling_from_5xx or now < self.backoff_until:
            self.ceiling = None
            self.ceiling_from_5xx = False
        self.drain_pause_until = float("-inf")
        self.pace_until = float("-inf")
        self.pace_tokens = 0
        self.consec_fresh_5xx = 0


def _up(limit: int, factor: float, hi: int) -> int:
    return min(hi, max(limit + 1, round(limit * factor)))


def _dn(limit: int, factor: float, lo: int) -> int:
    return max(lo, min(limit - 1, int(limit * factor)))


def _safe_deadline(now: float, delta: float) -> float | None:
    if not (math.isfinite(now) and math.isfinite(delta) and delta >= 0.0):
        return None
    target = now + delta
    return target if math.isfinite(target) else None


class EventAuto:
    """Pure sans-IO event-driven adaptive concurrency controller for black-box batch inference."""

    def __init__(
        self,
        *,
        min_limit: int = 1,
        max_limit: int = 512,
        initial: int = 16,
        seed: int | None = None,
    ) -> None:
        if isinstance(min_limit, bool) or not isinstance(min_limit, int) or min_limit < 1:
            raise ValueError(f"EventAuto requires min_limit >= 1 (int), got {min_limit!r}")
        if isinstance(max_limit, bool) or not isinstance(max_limit, int) or max_limit < min_limit:
            raise ValueError(f"EventAuto requires max_limit >= min_limit ({min_limit}), got {max_limit!r}")
        if isinstance(initial, bool) or not isinstance(initial, int) or initial < 1:
            raise ValueError(f"EventAuto requires initial >= 1 (int), got {initial!r}")
        self.min_limit = min_limit
        self.max_limit = max_limit
        self._initial = min(max_limit, max(min_limit, initial))
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        """Reset all mutable state for a fresh run (e.g. AdaptiveClient / AdaptiveLimiter re-entry)."""
        self._limit = self._initial
        self._rng = random.Random(self._seed)
        self._last_reason = "hold"
        self._active_metric = "rows"
        self._in_flight = 0
        self._last_t: float | None = None

        self._phase: _Phase = _Ramp(startup=True)
        self._win = _EpochWindow()
        self._ov = _OverloadState()

        self._decisions: list[Decision] = []
        self._decisions_dropped = 0

    def check_invariants(self) -> None:
        """Assert every structural & numeric invariant (called by fuzzers and tests)."""
        assert self.min_limit <= self._limit <= self.max_limit, (
            self.min_limit,
            self._limit,
            self.max_limit,
        )
        assert self._in_flight >= 0, self._in_flight
        w = self._win
        assert math.isfinite(w.busy_s) and w.busy_s >= 0.0
        assert math.isfinite(w.area) and w.area >= 0.0
        assert math.isfinite(w.work_tok) and w.work_tok >= 0.0
        assert math.isfinite(w.work_lat) and w.work_lat >= 0.0
        assert 0 <= w.pending <= w.dispatched
        assert w.work_n <= w.cohort_ok <= w.all_ok
        ov = self._ov
        assert not math.isnan(ov.drain_pause_until) and not (
            math.isinf(ov.drain_pause_until) and ov.drain_pause_until > 0.0
        )
        assert not math.isnan(ov.pace_until) and not (math.isinf(ov.pace_until) and ov.pace_until > 0.0)
        assert math.isfinite(ov.paused_acc_s) and ov.paused_acc_s >= 0.0
        assert ov.pace_tokens >= 0 and ov.consec_fresh_5xx >= 0
        if ov.ceiling is not None:
            assert self.min_limit < ov.ceiling <= self.max_limit
        if isinstance(self._phase, _Probe):
            assert math.isfinite(self._phase.base[0]) and self._phase.base[0] > 0.0
            assert self.min_limit <= self._phase.base_limit <= self.max_limit
            assert math.isfinite(self._phase.opened_at)
        elif isinstance(self._phase, _Steady):
            assert self.min_limit <= self._phase.base_limit <= self.max_limit
            if self._phase.base is not None:
                assert math.isfinite(self._phase.base[0]) and self._phase.base[0] > 0.0
        else:
            if self._phase.base_limit is not None:
                assert self.min_limit <= self._phase.base_limit <= self.max_limit
            if self._phase.base is not None:
                assert math.isfinite(self._phase.base[0]) and self._phase.base[0] > 0.0

    # ------------------------------------------------------------------ properties & telemetry

    @property
    def initial(self) -> int:
        return self._initial

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def paused_until(self) -> float:
        return self._ov.paused_until

    @property
    def phase(self) -> str:
        return self._phase.name

    @property
    def ceiling(self) -> int | None:
        return self._ov.peek_ceiling(self._last_t)

    @property
    def last_reason(self) -> str:
        return self._last_reason

    @property
    def active_metric(self) -> str:
        return self._active_metric

    @property
    def decisions_dropped(self) -> int:
        return self._decisions_dropped

    def can_acquire(self, now: float) -> bool:
        return math.isfinite(now) and now >= self.paused_until and self._in_flight < self._limit

    def drain_decisions(self) -> list[dict[str, Any]]:
        """Return and clear discrete controller decisions recorded since the last drain."""
        out = [d.to_dict() for d in self._decisions]
        self._decisions = []
        return out

    def drain_paused_s(self, now: float | None = None) -> float:
        """Advance to `now` (if given), then return and clear overload-paused seconds since last drain."""
        if now is not None:
            self._advance(now)
        val = self._ov.paused_acc_s
        self._ov.paused_acc_s = 0.0
        return val

    def _record_decision(
        self,
        now: float,
        old_limit: int,
        from_phase: str,
        *,
        reading: _WindowReading | None = None,
        base_rate: float | None = None,
        ratio: float | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        if len(self._decisions) >= MAX_DECISIONS_BUF:
            self._decisions_dropped += 1
            return
        ov = self._ov
        pause_rem = (
            round(max(0.0, ov.drain_pause_until - now), 3)
            if math.isfinite(now) and math.isfinite(ov.drain_pause_until)
            else 0.0
        )
        self._decisions.append(
            Decision(
                t=round(now, 3) if math.isfinite(now) else 0.0,
                old_limit=old_limit,
                new_limit=self._limit,
                reason=self._last_reason,
                from_phase=from_phase,
                phase=self._phase.name,
                rate=None if reading is None else round(reading.rate, 2),
                base_rate=(
                    None
                    if (base_rate is None or not math.isfinite(base_rate) or base_rate < 0.0)
                    else round(base_rate, 2)
                ),
                ratio=(
                    None
                    if (ratio is None or not math.isfinite(ratio) or ratio < 0.0)
                    else round(ratio, 3)
                ),
                metric=None if reading is None else reading.metric,
                avg_inflight=None if reading is None else round(reading.avg_inflight, 2),
                cohort_completions=0 if reading is None else reading.cohort_completions,
                window_busy_s=0.0 if reading is None else round(reading.window_busy_s, 3),
                mean_latency_s=(
                    None
                    if (reading is None or reading.mean_latency_s is None)
                    else round(reading.mean_latency_s, 3)
                ),
                mean_work_tokens=(
                    None
                    if (reading is None or reading.mean_work_tokens is None)
                    else round(reading.mean_work_tokens, 1)
                ),
                ceiling=self.ceiling,
                pause_remaining_s=pause_rem,
                retry_after_s=(
                    None
                    if (retry_after_s is None or not math.isfinite(retry_after_s) or retry_after_s < 0.0)
                    else round(retry_after_s, 3)
                ),
            )
        )

    # ------------------------------------------------------------------ public event interface

    def _startup_ramp(self) -> bool:
        return isinstance(self._phase, _Ramp) and self._phase.startup

    def on_start(self, now: float) -> int:
        """Record wire dispatch; returns cohort epoch (or -1 for post-startup fill / over-limit trial)."""
        now = self._advance(now)
        if self._in_flight == 0:
            self._win.had_old_inflight = False
        # Require `in_flight < limit` so an over-limit half-open breaker trial never poisons `dispatched`.
        at_full = (self._in_flight < self._limit) and (
            self._startup_ramp() or (not self._win.had_old_inflight) or (self._in_flight == self._limit - 1)
        )
        self._in_flight += 1
        self._ov.consume_pace_on_start(now, self._limit)
        if at_full:
            self._win.dispatched += 1
            self._win.pending += 1
            return self._win.epoch
        return -1

    def on_cancel(self, now: float, epoch: object) -> None:
        """Record local cancellation / stale retirement before completion (neutral to capacity)."""
        now = self._advance(now)
        in_flight_before = self._in_flight
        if self._in_flight > 0:
            self._in_flight -= 1
        # Keep draining probe_down's starvation clock fresh until concurrency drops below limit.
        if isinstance(self._phase, _Probe) and in_flight_before >= self._limit:
            self._phase.opened_at = now
        # Cancelling a cohort start returns `dispatched` so an up-probe whose sole cohort request
        # was cancelled can still escape starvation cleanly.
        if epoch == self._win.epoch and self._win.dispatched > 0:
            self._win.dispatched -= 1
            self._win.pending = max(0, self._win.pending - 1)

    def note_input_bound(self, now: float) -> int:
        """Invalidate client/source/sink-starved evidence; escape starved probes cleanly."""
        now = self._advance(now)
        if self._maybe_escape_starved_probe(
            now, in_flight_ref=self._in_flight, require_zero_pending=False
        ):
            return self._limit
        self._win.reset(in_flight=self._in_flight)
        return self._limit

    def note_pause(self, now: float) -> int:
        """Record circuit-breaker outage transition; clear 5xx ceiling, stale pauses, and probes."""
        now = self._advance(now)
        old_limit = self._limit
        from_phase = self._phase.name
        self._ov.clear_on_breaker_pause(now)

        match self._phase:
            case _Probe(base_limit=bl, base=b):
                target = min(self._limit, bl)
                self._enter_steady(target, b if target == bl else None, "up")
            case _Ramp(base_limit=bl, base=b) if bl is not None and b is not None:
                target = min(self._limit, bl)
                self._enter_steady(target, b if target == bl else None, "up")
            case _:
                self._win.reset(in_flight=self._in_flight)

        self._last_reason = "hold:breaker"
        self._record_decision(now, old_limit, from_phase)
        return self._limit

    @overload
    def on_complete(self, event: AttemptEvent, /) -> int: ...

    @overload
    def on_complete(
        self,
        now: float,
        epoch: object,
        latency_s: float,
        outcome: EventOutcome = "success",
        /,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        retry_after_s: float | None = None,
        is_retry: bool = False,
    ) -> int: ...

    def on_complete(
        self,
        now_or_event: float | AttemptEvent,
        epoch: object = -1,
        latency_s: float = 0.0,
        outcome: EventOutcome = "success",
        /,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        retry_after_s: float | None = None,
        is_retry: bool = False,
    ) -> int:
        """Record one attempt outcome via `AttemptEvent` or positional/keyword arguments."""
        ev = (
            now_or_event
            if isinstance(now_or_event, AttemptEvent)
            else AttemptEvent(
                now=now_or_event,
                epoch=epoch,
                latency_s=latency_s,
                outcome=outcome,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                retry_after_s=retry_after_s,
                is_retry=is_retry,
            )
        )

        now = self._advance(ev.now)
        if self._in_flight == 0:
            return self._limit
        in_flight_before = self._in_flight
        self._in_flight -= 1
        # Keep draining probe_down's starvation clock fresh whenever pre-decrement occupancy was >= limit.
        if isinstance(self._phase, _Probe) and in_flight_before >= self._limit:
            self._phase.opened_at = now

        is_cohort = ev.epoch == self._win.epoch
        if is_cohort:
            self._win.pending = max(0, self._win.pending - 1)
        if ev.outcome == "client_error":
            self._maybe_escape_starved_probe(now, in_flight_ref=in_flight_before)
            return self._limit
        if ev.outcome == "rate_limited":
            self._on_overload(now, ev.retry_after_s, is_429=True)
            return self._limit
        if ev.outcome == "server_error":
            if not ev.is_retry:
                self._ov.consec_fresh_5xx += 1
                if self._ov.consec_fresh_5xx >= ERR_BURST and now >= self._ov.backoff_until:
                    self._on_overload(now, retry_after_s=None, is_429=False)
                    return self._limit
            self._maybe_escape_starved_probe(now, in_flight_ref=in_flight_before)
            return self._limit

        self._ov.consec_fresh_5xx = 0
        if self._win.dispatched == 0:
            self._maybe_escape_starved_probe(now, in_flight_ref=in_flight_before)
            return self._limit
        if in_flight_before > self._limit:
            return self._limit

        self._win.record_success(
            is_cohort=is_cohort,
            latency_s=ev.latency_s,
            prompt_tokens=ev.prompt_tokens,
            completion_tokens=ev.completion_tokens,
        )
        self._maybe_evaluate(now)
        if not is_cohort:
            self._maybe_escape_starved_probe(now, in_flight_ref=in_flight_before)
        return self._limit

    # ------------------------------------------------------------------ internals

    def _advance(self, now: float) -> float:
        if not math.isfinite(now):
            return self._last_t if self._last_t is not None else 0.0
        if self._last_t is None:
            self._last_t = now
            return now
        if now <= self._last_t:
            return self._last_t
        prev_t = self._last_t
        self._last_t = now
        self._ov.record_drain_pause_dt(prev_t, now)
        ov_dl = self._ov.drain_pause_until
        if 0 < self._in_flight <= self._limit and self._win.dispatched > 0 and now > ov_dl:
            eff_start = prev_t if ov_dl <= prev_t else ov_dl
            self._win.accumulate_time(now - eff_start, self._in_flight)
        return now

    def _set_limit(self, new_limit: int) -> None:
        self._limit = max(self.min_limit, min(self.max_limit, new_limit))
        self._win.reset(in_flight=self._in_flight)

    def _enter_steady(
        self,
        limit: int,
        base: tuple[float, str] | None,
        next_direction: Literal["up", "down"],
        windows_seen: int = 0,
    ) -> None:
        clamped = max(self.min_limit, min(self.max_limit, limit))
        self._phase = _Steady(
            base_limit=clamped,
            base=base,
            next_direction=next_direction,
            windows_seen=windows_seen,
        )
        if clamped != self._limit:
            self._set_limit(clamped)
        else:
            self._win.reset(in_flight=self._in_flight)

    def _open_probe(
        self,
        direction: Literal["up", "down"],
        base_limit: int,
        base: tuple[float, str],
        new_limit: int,
        now: float,
    ) -> None:
        self._phase = _Probe(
            direction=direction,
            base_limit=base_limit,
            base=base,
            opened_at=now,
        )
        self._last_reason = "trial:up" if direction == "up" else "trial:down"
        self._set_limit(new_limit)

    def _maybe_escape_starved_probe(
        self,
        now: float,
        *,
        in_flight_ref: int,
        require_zero_pending: bool = True,
    ) -> bool:
        if not isinstance(self._phase, _Probe):
            return False
        # An over-subscribed draining probe_down (in_flight_ref >= limit) is NOT starved:
        # do not start the starvation clock until concurrency drops strictly below limit.
        if in_flight_ref >= self._limit:
            self._phase.opened_at = now
            return False
        # Completed failures and partial samples are not outstanding probe evidence.
        if require_zero_pending and self._win.pending > 0:
            return False
        if now - self._phase.opened_at >= STARVE_PROBE_S:
            old_limit = self._limit
            probe = self._phase
            self._last_reason = "trial:inconclusive"
            self._enter_steady(probe.base_limit, probe.base, probe.direction)
            self._record_decision(now, old_limit, probe.name)
            return True
        return False

    def _on_overload(self, now: float, retry_after_s: float | None, *, is_429: bool) -> None:
        raw_ra = (
            max(0.0, retry_after_s)
            if retry_after_s is not None and math.isfinite(retry_after_s)
            else None
        )
        ra = min(60.0, raw_ra) if raw_ra is not None else 0.0
        ov = self._ov

        in_backoff = now < ov.backoff_until
        # Always apply drain pause on a fresh 429 not already inside an active overload drain pause,
        # and lift backoff_until so a second 429 from the same wave cannot double-cut while paused.
        if is_429 and now >= ov.drain_pause_until:
            pause = (ra if ra > 0.0 else PAUSE_S) * self._rng.uniform(1.0, 1.15)
            nxt_pause = _safe_deadline(now, pause)
            if nxt_pause is not None:
                ov.drain_pause_until = max(ov.drain_pause_until, nxt_pause)
                ov.backoff_until = max(ov.backoff_until, ov.drain_pause_until)
            if ov.pace_tokens == 0:
                ov.pace_tokens = self._limit

        if in_backoff:
            self._win.reset(in_flight=self._in_flight)
            return

        ov.expire_ceiling(now)
        old_limit = self._limit
        from_phase = self._phase.name
        obs_conc = self._in_flight + 1
        ref_wall = obs_conc if obs_conc >= max(1, self._limit // 2) else self._limit
        wall = min(self.max_limit, max(self.min_limit + 1, min(self._limit, ref_wall)))
        # Exclusive ceiling `limit < ceiling` only exists when `max_limit > min_limit`.
        if self.max_limit > self.min_limit:
            ov.ceiling = wall if ov.ceiling is None else min(ov.ceiling, wall)
            ov.ceiling_from_5xx = (not is_429) and (ov.ceiling == wall)
            ceil_dl = _safe_deadline(now, CEIL_HOLD_S * self._rng.uniform(0.85, 1.15))
            if ceil_dl is not None:
                ov.ceiling_until = ceil_dl
        else:
            ov.ceiling = None
            ov.ceiling_from_5xx = False

        new_limit = _dn(wall, 0.70, self.min_limit)
        if isinstance(self._phase, _Ramp) and self._phase.base_limit is not None:
            new_limit = min(new_limit, self._phase.base_limit)
        new_limit = max(self.min_limit, new_limit)
        if is_429:
            ov.pace_tokens = new_limit
        bo_dl = _safe_deadline(now, max(PAUSE_S, ra))
        if bo_dl is not None:
            # Ensure backoff_until >= drain_pause_until so jittered drain pauses cannot
            # allow a second 429 from the same pre-cut wave to double-cut while still paused.
            if is_429 and math.isfinite(ov.drain_pause_until):
                ov.backoff_until = max(bo_dl, ov.drain_pause_until)
            else:
                ov.backoff_until = bo_dl
        ov.consec_fresh_5xx = 0
        self._last_reason = "cut:bp" if is_429 else "cut:5xx"
        self._enter_steady(new_limit, base=None, next_direction="up")
        self._record_decision(
            now,
            old_limit,
            from_phase,
            retry_after_s=raw_ra if (raw_ra is not None and raw_ra > 0.0) else None,
        )

    def _ramp_step(self, prev_limit: int, ratio: float, cap: int) -> int:
        eff = (ratio - 1.0) / max(self._limit / max(1, prev_limit) - 1.0, 0.25)
        return _up(self._limit, 2.0 if eff >= 0.45 else 1.35, cap)

    def _maybe_evaluate(self, now: float) -> None:
        startup_turnover = self._startup_ramp() and self._win.all_ok >= self._limit
        needed = max(1, min(self._limit, max(4, self._limit // 2), MAX_SAMPLES))
        if (
            self._win.cohort_ok < needed
            or not (math.isfinite(self._win.busy_s) and self._win.busy_s > 0.0)
            or (self._win.busy_s < MIN_WINDOW_S and not startup_turnover)
        ):
            return
        reading = self._win.reading()
        if reading is None:
            self._win.reset(in_flight=self._in_flight)
            return

        self._active_metric = reading.metric
        old_limit = self._limit
        from_phase = self._phase.name
        if reading.avg_inflight / self._limit < UTIL_MIN:
            if isinstance(self._phase, _Probe):
                probe = self._phase
                self._last_reason = "trial:inconclusive"
                self._enter_steady(probe.base_limit, probe.base, probe.direction)
                self._record_decision(now, old_limit, from_phase, reading=reading)
            else:
                self._last_reason = "hold:underused"
                self._win.reset(in_flight=self._in_flight)
            return

        cur = (reading.rate, reading.metric)
        cur_base = self._phase.base
        if cur_base is not None and cur_base[1] != cur[1]:
            self._last_reason = "hold"
            self._enter_steady(self._limit, cur, "up")
            self._record_decision(now, old_limit, from_phase, reading=reading)
            return

        base_before = None if cur_base is None else cur_base[0]
        ratio_log: float | None = None
        cap = self._ov.cap(now, self.min_limit, self.max_limit)

        match self._phase:
            case _Ramp(base_limit=bl, base=b):
                if b is None or bl is None:
                    if self._limit >= cap:
                        self._last_reason = "hold"
                        self._enter_steady(self._limit, cur, "down")
                    else:
                        self._phase.base_limit = self._limit
                        self._phase.base = cur
                        self._last_reason = "trial:up"
                        self._set_limit(_up(self._limit, 2.0, cap))
                else:
                    ratio_log = cur[0] / b[0]
                    if ratio_log >= GAIN_BAR:
                        if self._limit >= cap:
                            self._last_reason = "hold:kept"
                            self._enter_steady(self._limit, cur, "down")
                        else:
                            self._phase.base_limit = self._limit
                            self._phase.base = cur
                            self._last_reason = "trial:up"
                            self._set_limit(self._ramp_step(bl, ratio_log, cap))
                    else:
                        self._last_reason = "revert"
                        self._enter_steady(bl, None, "down", windows_seen=0)

            case _Steady(base_limit=bl, base=b, next_direction=nxt, windows_seen=ws):
                new_base = cur if b is None else (0.5 * cur[0] + 0.5 * b[0], cur[1])
                self._phase.base = new_base
                self._phase.windows_seen = ws + 1
                if self._phase.windows_seen < 2:
                    self._last_reason = "hold"
                    self._win.reset(in_flight=self._in_flight)
                    return
                can_up = bl < cap and now >= self._ov.backoff_until
                can_dn = bl > self.min_limit
                if nxt == "up" and can_up:
                    self._open_probe("up", bl, new_base, _up(bl, 1.25, cap), now)
                elif can_dn:
                    self._open_probe("down", bl, new_base, _dn(bl, 0.80, self.min_limit), now)
                elif can_up:
                    self._open_probe("up", bl, new_base, _up(bl, 1.25, cap), now)
                else:
                    self._phase.windows_seen = 0
                    self._last_reason = "hold"
                    self._win.reset(in_flight=self._in_flight)
                    return

            case _Probe(direction="up", base_limit=bl, base=b):
                ratio_log = cur[0] / b[0]
                if ratio_log >= GAIN_BAR:
                    if ratio_log >= 1.16 and self._limit < cap and self._ov.ceiling is None:
                        self._phase = _Ramp(base_limit=self._limit, base=cur, startup=False)
                        self._last_reason = "trial:up"
                        self._set_limit(self._ramp_step(bl, ratio_log, cap))
                    else:
                        self._last_reason = "hold:kept"
                        self._enter_steady(self._limit, cur, "up", windows_seen=1)
                else:
                    self._last_reason = "revert"
                    self._enter_steady(bl, b, "down")

            case _Probe(direction="down", base_limit=bl, base=b):
                ratio_log = cur[0] / b[0]
                if ratio_log >= DROP_FLOOR:
                    # Keep the higher anchor rate while chaining downward so gentle -4% steps
                    # on concave curves cannot compound into a -20% downward ratchet.
                    anchor = (max(cur[0], b[0]), cur[1])
                    if self._limit > self.min_limit:
                        self._open_probe(
                            "down", self._limit, anchor, _dn(self._limit, 0.80, self.min_limit), now
                        )
                    else:
                        self._last_reason = "hold:kept"
                        self._enter_steady(self._limit, anchor, "up")
                else:
                    self._last_reason = "revert"
                    self._enter_steady(bl, b, "up")

        self._record_decision(
            now,
            old_limit,
            from_phase,
            reading=reading,
            base_rate=base_before,
            ratio=ratio_log,
        )
