"""Event-driven pluggable concurrency controller protocol and `EventAuto` implementation.

Pure sans-IO (Python stdlib only): no HTTP, no async primitives, no Prometheus scraping.
Plugs directly into `window=` on `pump()`, `AdaptiveClient()`, and `AdaptiveLimiter()`.

Earned primitives (every mechanism kept by subtractive DES ablation across 31 scenarios
+ 14 torture regimes + 24 InferenceX hardware sweeps + 5 Mooncake production traces +
CrossHair Z3 SMT & HypoFuzz verification):
1. Turnover-window throughput hill-climbing: `ramp` -> `steady` <-> `probe_up` / `probe_down`,
   preferring lower concurrency unless higher concurrency buys >= +8% goodput, with
   efficiency-tapered ramp (`2.0x -> 1.35x` as throughput bends) and bounded starved-probe escape.
2. Little's Law tokenized goodput (`avg_in_flight * sum(work) / sum(latency)`) using unified
   weighted token work (`completion + 0.1 * prompt`) with automatic `"rows"` fallback.
3. Per-request `_epoch` tagging + post-startup `at_full` cohort filter so FIFO burst-fill
   requests never multiply new concurrency by old queue latency.
4. Immediate coalesced 429 cut + dispatch pause + post-429 pacing (`1 / limit` s) + flat
   jittered ceiling memory (15 s), fresh-only sustained 5xx cut (>= 3 consecutive), and
   synchronous `note_pause()` circuit-breaker outage recovery.
"""

from __future__ import annotations

import math
import random
from typing import Any, Literal, Protocol, runtime_checkable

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


@runtime_checkable
class EventController(Protocol):
    """Pluggable event-driven concurrency controller interface for `window=`."""

    @property
    def initial(self) -> int: ...

    @property
    def limit(self) -> int: ...

    @property
    def paused_until(self) -> float: ...

    @property
    def last_reason(self) -> str: ...

    def reset(self) -> None: ...

    def on_start(self, now: float) -> int: ...

    def on_cancel(self, now: float, epoch: int) -> None: ...

    def on_complete(
        self,
        now: float,
        epoch: int,
        latency_s: float,
        outcome: EventOutcome = "success",
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        retry_after_s: float | None = None,
        is_retry: bool = False,
    ) -> int: ...

    def note_pause(self, now: float) -> int: ...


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
        self._startup = True
        self._last_t: float | None = None
        self._reset_acc()

        # Probing state
        self._phase = "ramp"  # "ramp" | "steady" | "probe_up" | "probe_down"
        self._base_limit = self._limit
        self._base: tuple[float, str] | None = None  # (rate, metric)
        self._steady_n = 0
        self._next_probe = "probe_up"

        # Backpressure & ceiling state
        self._paused_until = float("-inf")
        self._backoff_until = float("-inf")
        self._ceiling: int | None = None
        self._ceiling_until = float("-inf")
        self._ceiling_from_5xx = False
        self._consec_err = 0
        self._pace_left = 0

        # Compact per-decision telemetry buffer (drained per tick by AdaptiveLimiter)
        self._decisions: list[dict[str, Any]] = []
        self._paused_acc_s = 0.0

    def drain_decisions(self) -> list[dict[str, Any]]:
        """Return and clear discrete controller decisions recorded since the last drain."""
        out = self._decisions
        self._decisions = []
        return out

    def drain_paused_s(self) -> float:
        """Return and clear accumulated controller-paused seconds since the last drain."""
        val = self._paused_acc_s
        self._paused_acc_s = 0.0
        return val

    def _record_decision(
        self,
        now: float,
        old_limit: int,
        *,
        rate: float | None = None,
        base_rate: float | None = None,
        ratio: float | None = None,
        metric: str | None = None,
        avg_c: float | None = None,
        cohort_ok: int = 0,
        busy_s: float = 0.0,
        retry_after_s: float | None = None,
    ) -> None:
        if len(self._decisions) >= 256:
            return
        self._decisions.append(
            {
                "t": round(now, 3) if math.isfinite(now) else 0.0,
                "old_limit": old_limit,
                "new_limit": self._limit,
                "reason": self._last_reason,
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
                "ceiling": self._ceiling,
                "pause_remaining_s": (
                    round(max(0.0, self._paused_until - now), 3)
                    if math.isfinite(now) and math.isfinite(self._paused_until)
                    else 0.0
                ),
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
        return self._paused_until

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def ceiling(self) -> int | None:
        return self._ceiling

    @property
    def last_reason(self) -> str:
        return self._last_reason

    def can_acquire(self, now: float) -> bool:
        return math.isfinite(now) and now >= self._paused_until and self._in_flight < self._limit

    def on_start(self, now: float) -> int:
        """Record wire dispatch; returns cohort epoch (or -1 for post-startup fill burst)."""
        now = self._advance(now)
        if self._epoch_opened is None:
            self._epoch_opened = now
        # Expire stale post-429 pacing tokens after a long idle period.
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
            nxt_pause = _safe_deadline(now, 1.0 / max(1, self._limit))
            if nxt_pause is not None:
                self._paused_until = max(self._paused_until, nxt_pause)
        if at_full:
            self._epoch_dispatched += 1
            return self._epoch
        return -1

    def on_cancel(self, now: float, epoch: int) -> None:
        """Record local cancellation / stale retirement before completion (neutral to capacity)."""
        self._advance(now)
        if self._in_flight > 0:
            self._in_flight -= 1

    def note_input_bound(self, now: float) -> int:
        """Invalidate client/source/sink-starved evidence; escape starved probes cleanly."""
        now = self._advance(now)
        if self._phase in ("probe_up", "probe_down") and self._base is not None:
            opened = self._epoch_opened if self._epoch_opened is not None else now
            if now - opened >= STARVE_PROBE_S:
                old_limit = self._limit
                self._last_reason = "trial:inconclusive"
                self._enter_steady(self._base_limit, self._base, self._phase, now=now)
                self._record_decision(now, old_limit)
                return self._limit
        self._reset_epoch(now)
        return self._limit

    def note_pause(self, now: float) -> int:
        """Record circuit-breaker outage pause; clear 5xx outage ceiling and revert active probes."""
        now = self._advance(now)
        old_limit = self._limit
        if self._ceiling_from_5xx or now < self._backoff_until:
            self._ceiling = None
            self._ceiling_from_5xx = False
        self._pace_left = 0
        self._consec_err = 0
        if self._phase in ("probe_up", "probe_down", "ramp") and self._base is not None:
            # Never raise concurrency during an outage; revert upward trials/ramps down to base_limit.
            target = min(self._limit, self._base_limit)
            base = self._base if target == self._base_limit else None
            self._enter_steady(target, base, "probe_up", now=now)
        else:
            self._reset_epoch(now)
        self._last_reason = "hold:breaker"
        self._record_decision(now, old_limit)
        return self._limit

    def on_complete(
        self,
        now: float,
        epoch: int,
        latency_s: float,
        outcome: EventOutcome = "success",
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        retry_after_s: float | None = None,
        is_retry: bool = False,
    ) -> int:
        """Record one attempt outcome (`success`|`rate_limited`|`server_error`|`client_error`)."""
        now = self._advance(now)
        had_flight = self._in_flight > 0
        if had_flight:
            self._in_flight -= 1

        if outcome == "client_error":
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

        self._consec_err = 0
        if not had_flight:
            return self._limit
        # Bounded escape if an open probe is starved below `at_full` (never reaches cohort starts).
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
        if self._paused_until > prev_t:
            p_dt = min(now, self._paused_until) - prev_t
            if p_dt > 0.0 and math.isfinite(p_dt):
                new_p = self._paused_acc_s + p_dt
                if math.isfinite(new_p):
                    self._paused_acc_s = new_p
        # Split intervals spanning `paused_until` so paused time never inflates `_busy_s`/`_area`.
        if 0 < self._in_flight <= self._limit and self._epoch_dispatched > 0 and now > self._paused_until:
            eff_start = prev_t if self._paused_until <= prev_t else self._paused_until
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

    def _maybe_escape_starved_probe(self, now: float) -> bool:
        if (
            self._phase not in ("probe_up", "probe_down")
            or self._base is None
            or self._epoch_dispatched > 0
        ):
            return False
        opened = self._epoch_opened if self._epoch_opened is not None else now
        if now - opened >= STARVE_PROBE_S:
            old_limit = self._limit
            self._last_reason = "trial:inconclusive"
            self._enter_steady(self._base_limit, self._base, self._phase, now=now)
            self._record_decision(now, old_limit)
            return True
        return False

    def _on_overload(self, now: float, retry_after_s: float | None, *, is_429: bool) -> None:
        ra = (
            min(60.0, max(0.0, retry_after_s))
            if retry_after_s is not None and math.isfinite(retry_after_s)
            else 0.0
        )
        # Always pause/pace on 429 if not already paused (e.g. during a prior 5xx cooldown),
        # while coalescing simultaneous 429s from the same wave without extending `paused_until`.
        if is_429 and now >= self._paused_until:
            pause = (ra if ra > 0.0 else PAUSE_S) * self._rng.uniform(1.0, 1.15)
            nxt_pause = _safe_deadline(now, pause)
            if nxt_pause is not None:
                self._paused_until = max(self._paused_until, nxt_pause)
            if self._pace_left == 0:
                self._pace_left = self._limit

        if now < self._backoff_until:
            self._reset_epoch(now)
            return

        # Guard against a lone straggler 429 on an already-drained window collapsing limit -> min_limit.
        obs_conc = self._in_flight + 1
        ref_wall = obs_conc if obs_conc >= max(1, self._limit // 2) else self._limit
        wall = max(self.min_limit + 1, min(self._limit, ref_wall))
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
        old_limit = self._limit
        self._consec_err = 0
        self._last_reason = "cut:bp" if is_429 else "cut:5xx"
        self._enter_steady(new_limit, base=None, next_probe="probe_up", now=now)
        self._record_decision(now, old_limit, retry_after_s=ra if ra > 0.0 else None)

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
                    return tok_rate, "tokens"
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
        old_limit = self._limit
        if avg_c / self._limit < UTIL_MIN:
            if self._phase in ("probe_up", "probe_down"):
                self._last_reason = "trial:inconclusive"
                self._enter_steady(self._base_limit, self._base, self._phase, now=now)
                self._record_decision(now, old_limit, avg_c=avg_c, cohort_ok=cohort_ok, busy_s=busy_s)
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
                now, old_limit, rate=cur[0], metric=cur[1], avg_c=avg_c, cohort_ok=cohort_ok, busy_s=busy_s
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
                self._record_decision(
                    now,
                    old_limit,
                    rate=cur[0],
                    metric=cur[1],
                    avg_c=avg_c,
                    cohort_ok=cohort_ok,
                    busy_s=busy_s,
                )
                return
            ratio = cur[0] / self._base[0]
            ratio_log = ratio
            if ratio >= GAIN_BAR:
                prev = self._base_limit
                self._base_limit, self._base = self._limit, cur
                if self._limit >= cap:
                    self._last_reason = "hold:kept"
                    self._enter_steady(self._limit, cur, "probe_down", now=now)
                else:
                    self._last_reason = "trial:up"
                    self._set_limit(self._ramp_step(prev, ratio, cap), now)
            else:
                self._last_reason = "revert"
                self._enter_steady(self._base_limit, self._base, "probe_down", steady_n=1, now=now)
            self._record_decision(
                now,
                old_limit,
                rate=cur[0],
                base_rate=base_before,
                ratio=ratio_log,
                metric=cur[1],
                avg_c=avg_c,
                cohort_ok=cohort_ok,
                busy_s=busy_s,
            )
        elif self._phase == "steady":
            self._base = cur if self._base is None else (0.5 * cur[0] + 0.5 * self._base[0], cur[1])
            self._steady_n += 1
            self._reset_epoch(now)
            if self._steady_n < 2:
                self._last_reason = "hold"
                return
            can_up = self._base_limit < cap and now >= self._backoff_until
            can_dn = self._base_limit > self.min_limit
            if self._next_probe == "probe_up" and can_up:
                self._phase = "probe_up"
                self._last_reason = "trial:up"
                self._set_limit(_up(self._base_limit, 1.25, cap), now)
            elif can_dn:
                self._phase = "probe_down"
                self._last_reason = "trial:down"
                self._set_limit(_dn(self._base_limit, 0.80, self.min_limit), now)
            elif can_up:
                self._phase = "probe_up"
                self._last_reason = "trial:up"
                self._set_limit(_up(self._base_limit, 1.25, cap), now)
            else:
                self._steady_n = 0
                self._last_reason = "hold"
                return
            self._record_decision(
                now,
                old_limit,
                rate=cur[0],
                base_rate=self._base[0],
                metric=cur[1],
                avg_c=avg_c,
                cohort_ok=cohort_ok,
                busy_s=busy_s,
            )
        elif self._phase == "probe_up":
            if self._base is None:
                self._last_reason = "hold"
                self._enter_steady(self._limit, cur, "probe_down", now=now)
                return
            ratio = cur[0] / self._base[0]
            ratio_log = ratio
            if ratio >= GAIN_BAR:
                prev = self._base_limit
                self._base_limit, self._base = self._limit, cur
                if ratio >= 1.16 and self._limit < cap and self._ceiling is None:
                    self._phase = "ramp"
                    self._last_reason = "trial:up"
                    self._set_limit(self._ramp_step(prev, ratio, cap), now)
                else:
                    self._last_reason = "hold:kept"
                    self._enter_steady(self._base_limit, cur, "probe_up", steady_n=1, now=now)
            else:
                self._last_reason = "revert"
                self._enter_steady(self._base_limit, self._base, "probe_down", now=now)
            self._record_decision(
                now,
                old_limit,
                rate=cur[0],
                base_rate=base_before,
                ratio=ratio_log,
                metric=cur[1],
                avg_c=avg_c,
                cohort_ok=cohort_ok,
                busy_s=busy_s,
            )
        else:  # probe_down
            if self._base is None:
                self._last_reason = "hold"
                self._enter_steady(self._limit, cur, "probe_up", now=now)
                return
            ratio_log = cur[0] / self._base[0]
            if ratio_log >= DROP_FLOOR:
                self._base_limit, self._base = self._limit, cur
                if self._base_limit > self.min_limit:
                    self._last_reason = "trial:down"
                    self._set_limit(_dn(self._base_limit, 0.80, self.min_limit), now)
                else:
                    self._last_reason = "hold:kept"
                    self._enter_steady(self._base_limit, cur, "probe_up", now=now)
            else:
                self._last_reason = "revert"
                self._enter_steady(self._base_limit, self._base, "probe_up", now=now)
            self._record_decision(
                now,
                old_limit,
                rate=cur[0],
                base_rate=base_before,
                ratio=ratio_log,
                metric=cur[1],
                avg_c=avg_c,
                cohort_ok=cohort_ok,
                busy_s=busy_s,
            )
