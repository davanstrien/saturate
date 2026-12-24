"""Event-driven pluggable concurrency controller protocol and `EventAuto` implementation.

Pure sans-IO (Python stdlib only): no HTTP, no async primitives, no Prometheus scraping.
Plugs directly into `window=` on `pump()`, `AdaptiveClient()`, and `AdaptiveLimiter()`.

Earned primitives (every mechanism kept by subtractive DES ablation across 31 scenarios
+ 14 torture regimes + 24 InferenceX hardware sweeps + 5 Mooncake production traces +
CrossHair Z3 SMT, real-stack HypoFuzz, AST mutation testing, and 12 live GPU jobs):
1. Turnover-window throughput hill-climbing: `ramp` -> `steady` <-> `probe_up` / `probe_down`,
   preferring lower concurrency unless higher concurrency buys >= +8% goodput, with
   efficiency-tapered ramp (`2.0x -> 1.35x` as throughput bends), clean post-ramp steady
   baseline, and bounded starved-probe escape.
2. Little's Law tokenized goodput (`avg_inflight * sum(work) / sum(latency)`) using unified
   weighted token work (`completion + 0.1 * prompt`, metric `"weighted_tokens"`) with
   automatic `"rows"` fallback.
3. Per-request `_epoch` tagging + `at_full` cohort filter (`in_flight >= limit - 1`) so FIFO
   burst-fill requests never multiply new concurrency by old queue latency.
4. Immediate coalesced 429 cut + overload drain pause + separate post-429 pacing (`1 / limit` s)
   + flat jittered ceiling memory (15 s), fresh-only sustained 5xx cut (>= 3 consecutive),
   and transition-scoped `note_pause()` circuit-breaker outage recovery.
"""

from __future__ import annotations

import dataclasses
import math
import random
from typing import Any, Literal, Protocol, overload, runtime_checkable

EventOutcome = Literal["success", "rate_limited", "server_error", "client_error"]

GAIN_BAR = 1.08       # require +8% goodput to justify higher concurrency
DROP_FLOOR = 0.94     # walk down while keeping >=94% of baseline goodput
UTIL_MIN = 0.70       # below 70% occupancy = client/app-limited, discard window
MIN_WINDOW_S = 1.0    # minimum active busy time per evaluation
MAX_SAMPLES = 16      # cap cohort samples so high limits still react in <=1 wave
CEIL_HOLD_S = 15.0    # ceiling memory hold after 429 / capacity-5xx
PAUSE_S = 2.0         # default drain pause on bare 429 / backoff cooldown
ERR_BURST = 3         # consecutive fresh 5xx/transport errors required to cut
PROMPT_WEIGHT = 0.1   # prefill-to-decode token work ratio (~10x faster prefill than decode)
STARVE_PROBE_S = 6.0  # revert an open probe if starved of cohort starts for this long
MAX_DECISIONS_BUF = 256


@dataclasses.dataclass(frozen=True, slots=True)
class AttemptEvent:
    """Immutable per-attempt completion payload passed to `EventController.on_complete()`.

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


@runtime_checkable
class EventController(Protocol):
    """Provisional pluggable event-driven concurrency controller interface for `window=`.

    Optional capabilities discovered via `getattr`:
    - `last_reason: str`, `phase: str | None`, `ceiling: int | None`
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

    def on_complete(self, event: AttemptEvent) -> int: ...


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

        # In-flight & epoch cohort tracking
        self._in_flight = 0
        self._epoch = 0
        self._epoch_dispatched = 0
        self._epoch_had_old = False
        self._epoch_opened: float | None = None
        self._probe_opened: float | None = None
        self._startup = True
        self._last_t: float | None = None
        self._reset_acc()

        # Probing state
        self._phase = "ramp"  # "ramp" | "steady" | "probe_up" | "probe_down"
        self._base_limit = self._limit
        self._base: tuple[float, str] | None = None  # (rate, metric)
        self._steady_n = 0
        self._next_probe = "probe_up"

        # Backpressure & ceiling state (separate drain pause from post-429 dispatch pacing)
        self._overload_pause_until = float("-inf")
        self._pace_until = float("-inf")
        self._backoff_until = float("-inf")
        self._ceiling: int | None = None
        self._ceiling_until = float("-inf")
        self._ceiling_from_5xx = False
        self._consec_err = 0
        self._pace_left = 0

        # Compact per-decision telemetry buffer (drained per tick by AdaptiveLimiter)
        self._decisions: list[dict[str, Any]] = []
        self._decisions_dropped = 0
        self._paused_acc_s = 0.0

    def drain_decisions(self) -> list[dict[str, Any]]:
        """Return and clear discrete controller decisions recorded since the last drain."""
        out = self._decisions
        self._decisions = []
        return out

    def drain_paused_s(self, now: float | None = None) -> float:
        """Advance to `now` (if given), then return and clear overload-paused seconds since last drain."""
        if now is not None:
            self._advance(now)
        val = self._paused_acc_s
        self._paused_acc_s = 0.0
        return val

    def _record_decision(
        self,
        now: float,
        old_limit: int,
        from_phase: str,
        *,
        rate: float | None = None,
        base_rate: float | None = None,
        ratio: float | None = None,
        metric: str | None = None,
        avg_c: float | None = None,
        cohort_ok: int = 0,
        busy_s: float = 0.0,
        mean_lat_s: float | None = None,
        mean_work_tok: float | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        if len(self._decisions) >= MAX_DECISIONS_BUF:
            self._decisions_dropped += 1
            return
        pause_rem = (
            round(max(0.0, self._overload_pause_until - now), 3)
            if math.isfinite(now) and math.isfinite(self._overload_pause_until)
            else 0.0
        )
        self._decisions.append(
            {
                "t": round(now, 3) if math.isfinite(now) else 0.0,
                "old_limit": old_limit,
                "new_limit": self._limit,
                "reason": self._last_reason,
                "from_phase": from_phase,
                "phase": self._phase,
                "rate": None if (rate is None or not math.isfinite(rate)) else round(rate, 2),
                "base_rate": (
                    None if (base_rate is None or not math.isfinite(base_rate)) else round(base_rate, 2)
                ),
                "ratio": None if (ratio is None or not math.isfinite(ratio)) else round(ratio, 3),
                "metric": metric,
                "avg_inflight": None if (avg_c is None or not math.isfinite(avg_c)) else round(avg_c, 2),
                "cohort_completions": cohort_ok,
                "window_busy_s": round(busy_s, 3) if math.isfinite(busy_s) else 0.0,
                "mean_latency_s": (
                    None if (mean_lat_s is None or not math.isfinite(mean_lat_s)) else round(mean_lat_s, 3)
                ),
                "mean_work_tokens": (
                    None
                    if (mean_work_tok is None or not math.isfinite(mean_work_tok))
                    else round(mean_work_tok, 1)
                ),
                "ceiling": self.ceiling,
                "pause_remaining_s": pause_rem,
                "retry_after_s": (
                    None
                    if (retry_after_s is None or not math.isfinite(retry_after_s))
                    else round(retry_after_s, 3)
                ),
            }
        )

    def _reset_acc(self) -> None:
        self._busy_s = 0.0
        self._area = 0.0
        self._cohort_ok = 0
        self._all_ok = 0
        self._work_tok = 0.0
        self._work_lat = 0.0
        self._work_n = 0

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
        return max(self._overload_pause_until, self._pace_until)

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def ceiling(self) -> int | None:
        if (
            self._ceiling is not None
            and self._last_t is not None
            and self._last_t >= self._ceiling_until
        ):
            self._ceiling = None
            self._ceiling_from_5xx = False
        return self._ceiling

    @property
    def last_reason(self) -> str:
        return self._last_reason

    @property
    def decisions_dropped(self) -> int:
        return self._decisions_dropped

    def can_acquire(self, now: float) -> bool:
        return math.isfinite(now) and now >= self.paused_until and self._in_flight < self._limit

    def on_start(self, now: float) -> int:
        """Record wire dispatch; returns cohort epoch (or -1 for post-startup fill burst)."""
        now = self._advance(now)
        if self._epoch_opened is None:
            self._epoch_opened = now
        if (
            self._pace_left > 0
            and self._backoff_until != float("-inf")
            and now - self._backoff_until >= CEIL_HOLD_S
        ):
            self._pace_left = 0
        if self._in_flight == 0:
            self._epoch_had_old = False
        at_full = self._startup or (not self._epoch_had_old) or (self._in_flight >= self._limit - 1)
        self._in_flight += 1
        if self._pace_left > 0:
            self._pace_left -= 1
            nxt_pace = _safe_deadline(now, 1.0 / max(1, self._limit))
            if nxt_pace is not None:
                self._pace_until = max(self._pace_until, nxt_pace)
        if at_full:
            self._epoch_dispatched += 1
            return self._epoch
        return -1

    def on_cancel(self, now: float, epoch: object) -> None:
        """Record local cancellation / stale retirement before completion (neutral to capacity)."""
        self._advance(now)
        if self._in_flight > 0:
            self._in_flight -= 1

    def note_input_bound(self, now: float) -> int:
        """Invalidate client/source/sink-starved evidence; escape starved probes cleanly."""
        now = self._advance(now)
        if self._maybe_escape_starved_probe(now, require_zero_dispatched=False):
            return self._limit
        self._reset_epoch(now)
        return self._limit

    def note_pause(self, now: float) -> int:
        """Record circuit-breaker outage transition; clear 5xx ceiling, stale pauses, and probes."""
        now = self._advance(now)
        old_limit = self._limit
        from_phase = self._phase
        if self._ceiling_from_5xx or now < self._backoff_until:
            self._ceiling = None
            self._ceiling_from_5xx = False
        self._overload_pause_until = float("-inf")
        self._pace_until = float("-inf")
        self._pace_left = 0
        self._consec_err = 0
        if self._phase in ("probe_up", "probe_down", "ramp") and self._base is not None:
            target = min(self._limit, self._base_limit)
            base = self._base if target == self._base_limit else None
            self._enter_steady(target, base, "probe_up", now=now)
        else:
            self._reset_epoch(now)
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
        """Record one attempt outcome via `AttemptEvent` or legacy positional/keyword arguments."""
        if isinstance(now_or_event, AttemptEvent):
            now = now_or_event.now
            epoch = now_or_event.epoch
            latency_s = now_or_event.latency_s
            outcome = now_or_event.outcome
            prompt_tokens = now_or_event.prompt_tokens
            completion_tokens = now_or_event.completion_tokens
            retry_after_s = now_or_event.retry_after_s
            is_retry = now_or_event.is_retry
        else:
            now = now_or_event

        now = self._advance(now)
        had_flight = self._in_flight > 0
        if had_flight:
            self._in_flight -= 1

        if outcome == "client_error":
            self._maybe_escape_starved_probe(now)
            return self._limit
        if outcome == "rate_limited":
            self._on_overload(now, retry_after_s, is_429=True)
            return self._limit
        if outcome == "server_error":
            if not is_retry:
                self._consec_err += 1
                if self._consec_err >= ERR_BURST and now >= self._backoff_until:
                    self._on_overload(now, retry_after_s=None, is_429=False)
                    return self._limit
            self._maybe_escape_starved_probe(now)
            return self._limit

        self._consec_err = 0
        if not had_flight:
            return self._limit
        if self._epoch_dispatched == 0:
            self._maybe_escape_starved_probe(now)
            return self._limit
        if self._in_flight + 1 > self._limit:
            return self._limit

        lat = latency_s if math.isfinite(latency_s) and latency_s >= 0.0 else 0.0
        self._all_ok += 1
        if epoch == self._epoch:
            self._cohort_ok += 1
            work = max(0, completion_tokens or 0) + PROMPT_WEIGHT * max(0, prompt_tokens or 0)
            if work > 0.0 and math.isfinite(work):
                new_tok = self._work_tok + work
                new_lat = self._work_lat + lat
                if math.isfinite(new_tok) and math.isfinite(new_lat):
                    self._work_tok = new_tok
                    self._work_lat = new_lat
                    self._work_n += 1

        self._maybe_evaluate(now)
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
        # Attribute only genuine overload drain pauses (never dispatch pacing) to paused_s & busy exclusion.
        ov = self._overload_pause_until
        if ov > prev_t:
            p_dt = min(now, ov) - prev_t
            if p_dt > 0.0 and math.isfinite(p_dt):
                new_p = self._paused_acc_s + p_dt
                if math.isfinite(new_p):
                    self._paused_acc_s = new_p
        if 0 < self._in_flight <= self._limit and self._epoch_dispatched > 0 and now > ov:
            eff_start = prev_t if ov <= prev_t else ov
            dt = now - eff_start
            if dt > 0.0:
                new_busy = self._busy_s + dt
                new_area = self._area + self._in_flight * dt
                if math.isfinite(new_busy) and math.isfinite(new_area):
                    self._busy_s = new_busy
                    self._area = new_area
        return now

    def _reset_epoch(self, now: float | None = None) -> None:
        self._epoch += 1
        self._epoch_dispatched = 0
        self._epoch_had_old = self._in_flight > 0
        self._epoch_opened = now if (now is not None and math.isfinite(now)) else self._last_t
        self._reset_acc()

    def _set_limit(self, new_limit: int, now: float | None = None) -> None:
        self._limit = max(self.min_limit, min(self.max_limit, new_limit))
        self._reset_epoch(now)

    def _open_probe(self, phase: str, new_limit: int, reason: str, now: float) -> None:
        self._phase = phase
        self._last_reason = reason
        self._probe_opened = now
        self._set_limit(new_limit, now)

    def _enter_steady(
        self,
        limit: int,
        base: tuple[float, str] | None,
        next_probe: str,
        steady_n: int = 0,
        now: float | None = None,
    ) -> None:
        self._phase = "steady"
        self._startup = False
        self._probe_opened = None
        self._base_limit = limit
        self._base = base
        self._steady_n = steady_n
        self._next_probe = next_probe
        if limit != self._limit:
            self._set_limit(limit, now)
        else:
            self._reset_epoch(now)

    def _cap(self, now: float) -> int:
        if self._ceiling is not None and now >= self._ceiling_until:
            self._ceiling = None
            self._ceiling_from_5xx = False
        return (
            self.max_limit
            if self._ceiling is None
            else max(self.min_limit, min(self.max_limit, self._ceiling - 1))
        )

    def _maybe_escape_starved_probe(self, now: float, *, require_zero_dispatched: bool = True) -> bool:
        if self._phase not in ("probe_up", "probe_down") or self._base is None:
            return False
        # An over-subscribed draining probe_down (in_flight >= limit) is NOT starved: do not start
        # the starvation clock until concurrency actually drops below limit!
        if self._in_flight >= self._limit:
            self._probe_opened = now
            return False
        if require_zero_dispatched and self._epoch_dispatched > 0:
            return False
        opened = (
            self._probe_opened
            if self._probe_opened is not None
            else (self._epoch_opened if self._epoch_opened is not None else now)
        )
        if now - opened >= STARVE_PROBE_S:
            old_limit = self._limit
            from_phase = self._phase
            self._last_reason = "trial:inconclusive"
            self._enter_steady(self._base_limit, self._base, from_phase, now=now)
            self._record_decision(now, old_limit, from_phase)
            return True
        return False

    def _on_overload(self, now: float, retry_after_s: float | None, *, is_429: bool) -> None:
        raw_ra = (
            max(0.0, retry_after_s)
            if retry_after_s is not None and math.isfinite(retry_after_s)
            else None
        )
        ra = min(60.0, raw_ra) if raw_ra is not None else 0.0
        # Always pause on a fresh 429 not already inside an active overload drain pause
        # (pacing `_pace_until` never suppresses a genuine overload pause!).
        if is_429 and now >= self._overload_pause_until:
            pause = (ra if ra > 0.0 else PAUSE_S) * self._rng.uniform(1.0, 1.15)
            nxt_pause = _safe_deadline(now, pause)
            if nxt_pause is not None:
                self._overload_pause_until = max(self._overload_pause_until, nxt_pause)
            if self._pace_left == 0:
                self._pace_left = self._limit

        if now < self._backoff_until:
            self._reset_epoch(now)
            return

        old_limit = self._limit
        from_phase = self._phase
        obs_conc = self._in_flight + 1
        ref_wall = obs_conc if obs_conc >= max(1, self._limit // 2) else self._limit
        wall = min(self.max_limit, max(self.min_limit + 1, min(self._limit, ref_wall)))
        self._ceiling = wall if self._ceiling is None else min(self._ceiling, wall)
        self._ceiling_from_5xx = (not is_429) and (self._ceiling == wall)
        ceil_dl = _safe_deadline(now, CEIL_HOLD_S * self._rng.uniform(0.85, 1.15))
        if ceil_dl is not None:
            self._ceiling_until = ceil_dl

        new_limit = _dn(wall, 0.70, self.min_limit)
        if self._phase == "ramp" and self._base is not None:
            new_limit = min(new_limit, self._base_limit)
        new_limit = max(self.min_limit, new_limit)
        if is_429:
            self._pace_left = new_limit
        bo_dl = _safe_deadline(now, max(PAUSE_S, ra))
        if bo_dl is not None:
            self._backoff_until = bo_dl
        self._consec_err = 0
        self._last_reason = "cut:bp" if is_429 else "cut:5xx"
        self._enter_steady(new_limit, base=None, next_probe="probe_up", now=now)
        self._record_decision(
            now,
            old_limit,
            from_phase,
            retry_after_s=raw_ra if (raw_ra is not None and raw_ra > 0.0) else None,
        )

    def _reading(self) -> tuple[float, str] | None:
        if not math.isfinite(self._busy_s) or self._busy_s <= 0.0 or self._cohort_ok <= 0:
            return None
        if math.isfinite(self._area) and self._area >= 0.0:
            avg_c = self._area / self._busy_s
            if (
                self._work_n == self._cohort_ok
                and math.isfinite(self._work_tok)
                and math.isfinite(self._work_lat)
                and self._work_tok > 0.0
                and self._work_lat > 0.0
            ):
                tok_rate = avg_c * self._work_tok / self._work_lat
                if math.isfinite(tok_rate) and tok_rate > 0.0:
                    return tok_rate, "weighted_tokens"
        row_rate = self._all_ok / self._busy_s
        if math.isfinite(row_rate) and row_rate > 0.0:
            return row_rate, "rows"
        return None

    def _ramp_step(self, prev_limit: int, ratio: float, cap: int) -> int:
        eff = (ratio - 1.0) / max(self._limit / max(1, prev_limit) - 1.0, 0.25)
        return _up(self._limit, 2.0 if eff >= 0.45 else 1.35, cap)

    def _maybe_evaluate(self, now: float) -> None:
        needed = max(1, min(self._limit, max(4, self._limit // 2), MAX_SAMPLES))
        if (
            self._cohort_ok < needed
            or not math.isfinite(self._busy_s)
            or self._busy_s < MIN_WINDOW_S
        ):
            return
        avg_c = self._area / self._busy_s
        cohort_ok = self._cohort_ok
        busy_s = self._busy_s
        mean_lat_s = (self._work_lat / self._work_n) if self._work_n > 0 else None
        mean_work_tok = (self._work_tok / self._work_n) if self._work_n > 0 else None
        old_limit = self._limit
        from_phase = self._phase

        if avg_c / self._limit < UTIL_MIN:
            if self._phase in ("probe_up", "probe_down"):
                self._last_reason = "trial:inconclusive"
                self._enter_steady(self._base_limit, self._base, from_phase, now=now)
                self._record_decision(
                    now,
                    old_limit,
                    from_phase,
                    avg_c=avg_c,
                    cohort_ok=cohort_ok,
                    busy_s=busy_s,
                    mean_lat_s=mean_lat_s,
                    mean_work_tok=mean_work_tok,
                )
            else:
                self._last_reason = "hold:underused"
                self._reset_epoch(now)
            return

        cur = self._reading()
        if cur is None or cur[0] <= 0.0:
            self._reset_epoch(now)
            return
        if self._base is not None and self._base[1] != cur[1]:
            self._last_reason = "hold"
            self._enter_steady(self._limit, cur, "probe_up", now=now)
            self._record_decision(
                now,
                old_limit,
                from_phase,
                rate=cur[0],
                metric=cur[1],
                avg_c=avg_c,
                cohort_ok=cohort_ok,
                busy_s=busy_s,
                mean_lat_s=mean_lat_s,
                mean_work_tok=mean_work_tok,
            )
            return

        base_before = None if self._base is None else self._base[0]
        ratio_log: float | None = None
        cap = self._cap(now)
        if self._phase == "ramp":
            if self._base is None:
                self._base_limit, self._base = self._limit, cur
                if self._limit >= cap:
                    self._last_reason = "hold"
                    self._enter_steady(self._limit, cur, "probe_down", now=now)
                else:
                    self._last_reason = "trial:up"
                    self._set_limit(_up(self._limit, 2.0, cap), now)
            else:
                ratio_log = cur[0] / self._base[0]
                if ratio_log >= GAIN_BAR:
                    prev = self._base_limit
                    self._base_limit, self._base = self._limit, cur
                    if self._limit >= cap:
                        self._last_reason = "hold:kept"
                        self._enter_steady(self._limit, cur, "probe_down", now=now)
                    else:
                        self._last_reason = "trial:up"
                        self._set_limit(self._ramp_step(prev, ratio_log, cap), now)
                else:
                    # Drop the ramp-era baseline so steady measures a fresh post-ramp baseline
                    # before probing down (prevents startup burst-fill inflation from sticking high).
                    self._last_reason = "revert"
                    self._enter_steady(self._base_limit, None, "probe_down", steady_n=0, now=now)
        elif self._phase == "steady":
            self._base = cur if self._base is None else (0.5 * cur[0] + 0.5 * self._base[0], cur[1])
            self._steady_n += 1
            if self._steady_n < 2:
                self._last_reason = "hold"
                self._reset_epoch(now)
                return
            can_up = self._base_limit < cap and now >= self._backoff_until
            can_dn = self._base_limit > self.min_limit
            if self._next_probe == "probe_up" and can_up:
                self._open_probe("probe_up", _up(self._base_limit, 1.25, cap), "trial:up", now)
            elif can_dn:
                self._open_probe("probe_down", _dn(self._base_limit, 0.80, self.min_limit), "trial:down", now)
            elif can_up:
                self._open_probe("probe_up", _up(self._base_limit, 1.25, cap), "trial:up", now)
            else:
                self._steady_n = 0
                self._last_reason = "hold"
                self._reset_epoch(now)
                return
        elif self._phase == "probe_up":
            if self._base is None:
                self._last_reason = "hold"
                self._enter_steady(self._limit, cur, "probe_down", now=now)
                return
            ratio_log = cur[0] / self._base[0]
            if ratio_log >= GAIN_BAR:
                prev = self._base_limit
                self._base_limit, self._base = self._limit, cur
                if ratio_log >= 1.16 and self._limit < cap and self._ceiling is None:
                    self._phase = "ramp"
                    self._probe_opened = None
                    self._last_reason = "trial:up"
                    self._set_limit(self._ramp_step(prev, ratio_log, cap), now)
                else:
                    self._last_reason = "hold:kept"
                    self._enter_steady(self._base_limit, cur, "probe_up", steady_n=1, now=now)
            else:
                self._last_reason = "revert"
                self._enter_steady(self._base_limit, self._base, "probe_down", now=now)
        else:  # probe_down
            if self._base is None:
                self._last_reason = "hold"
                self._enter_steady(self._limit, cur, "probe_up", now=now)
                return
            ratio_log = cur[0] / self._base[0]
            if ratio_log >= DROP_FLOOR:
                self._base_limit, self._base = self._limit, cur
                if self._base_limit > self.min_limit:
                    self._open_probe(
                        "probe_down", _dn(self._base_limit, 0.80, self.min_limit), "trial:down", now
                    )
                else:
                    self._last_reason = "hold:kept"
                    self._enter_steady(self._base_limit, cur, "probe_up", now=now)
            else:
                self._last_reason = "revert"
                self._enter_steady(self._base_limit, self._base, "probe_up", now=now)

        self._record_decision(
            now,
            old_limit,
            from_phase,
            rate=cur[0],
            base_rate=base_before,
            ratio=ratio_log,
            metric=cur[1],
            avg_c=avg_c,
            cohort_ok=cohort_ok,
            busy_s=busy_s,
            mean_lat_s=mean_lat_s,
            mean_work_tok=mean_work_tok,
        )
