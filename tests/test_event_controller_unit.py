"""Comprehensive deterministic unit tests for every branch, threshold, guard, and state
transition in `saturate/controller_v2.py` (`EventAuto` + helpers)."""

from __future__ import annotations

import math

import pytest

from saturate.controller_v2 import (
    CEIL_HOLD_S,
    ERR_BURST,
    MIN_WINDOW_S,
    PAUSE_S,
    PROMPT_WEIGHT,
    STARVE_PROBE_S,
    EventAuto,
    _dn,
    _safe_deadline,
    _up,
)


def _run_wave(
    c: EventAuto,
    t: float,
    *,
    n: int | None = None,
    lat: float = 0.5,
    pt: int | None = 100,
    ct: int | None = 100,
) -> float:
    """Run one synchronized full wave at current concurrency; returns updated timestamp."""
    k = c.limit if n is None else n
    eps = [c.on_start(t) for _ in range(k)]
    t += lat
    for ep in eps:
        c.on_complete(t, ep, lat, "success", prompt_tokens=pt, completion_tokens=ct)
    return t


def _eval_at_rate(
    c: EventAuto,
    t: float,
    *,
    tok_per_s: float,
    n: int | None = None,
) -> float:
    """Drive waves until exactly one evaluation closes the current epoch at `tok_per_s`."""
    start_ep = c._epoch
    lat = 0.35
    for _ in range(10):
        k = c.limit if n is None else n
        ct = max(1, round(tok_per_s * lat / max(1, k)))
        t = _run_wave(c, t, n=k, lat=lat, pt=0, ct=ct)
        if c._epoch != start_ep:
            break
    return t


# --- Helpers & constructor validation


def test_helpers_up_dn_safe_deadline():
    assert _up(1, 2.0, 10) == 2
    assert _up(1, 1.25, 10) == 2  # strict progress: max(limit+1, ...)
    assert _up(10, 2.0, 10) == 10
    assert _dn(10, 0.80, 1) == 8
    assert _dn(2, 0.90, 1) == 1  # strict progress via limit - 1 when int(limit * factor) == limit
    assert _dn(1, 0.80, 1) == 1

    assert _safe_deadline(10.0, 0.0) == 10.0
    assert _safe_deadline(10.0, 2.5) == 12.5
    assert _safe_deadline(10.0, -0.1) is None
    assert _safe_deadline(float("nan"), 1.0) is None
    assert _safe_deadline(1.0, float("inf")) is None
    assert _safe_deadline(1e308, 1e308) is None


def test_constructor_validation_and_can_acquire():
    c = EventAuto(min_limit=4, max_limit=16, initial=32, seed=0)
    assert c.initial == 16 and c.limit == 16  # clamped to max_limit
    c2 = EventAuto(min_limit=4, max_limit=16, initial=2, seed=0)
    assert c2.initial == 4 and c2.limit == 4  # clamped to min_limit

    for bad in (
        {"min_limit": 0},
        {"min_limit": True},
        {"min_limit": 1.5},
        {"min_limit": 8, "max_limit": 4},
        {"max_limit": False},
        {"initial": 0},
        {"initial": True},
    ):
        with pytest.raises(ValueError):
            EventAuto(**bad)  # type: ignore[arg-type]

    c3 = EventAuto(min_limit=1, max_limit=8, initial=2, seed=0)
    assert c3.can_acquire(0.0) is True
    assert c3.can_acquire(float("nan")) is False
    c3._overload_pause_until = 5.0
    assert c3.can_acquire(4.99) is False
    assert c3.can_acquire(5.0) is True
    c3.on_start(5.0)
    c3.on_start(5.0)
    assert c3.can_acquire(5.0) is False  # in_flight == limit


# --- Ramp: fast 2.0x vs tapered 1.35x vs revert vs cap


def test_ramp_fast_double_tapered_step_and_revert():
    c = EventAuto(min_limit=1, max_limit=64, initial=4, seed=0)
    t = 0.0
    # 1. Baseline at limit=4: 400 tok/s -> doubles 4 -> 8
    t = _eval_at_rate(c, t, tok_per_s=400.0)
    assert c.phase == "ramp"
    assert c.limit == 8
    assert c.last_reason == "trial:up"

    # 2. High efficiency at limit=8: 760 tok/s (ratio=1.90, eff=0.90 >= 0.45) -> doubles 8 -> 16
    t = _eval_at_rate(c, t, tok_per_s=760.0)
    assert c.phase == "ramp"
    assert c.limit == 16

    # 3. Bending curve at limit=16: 912 tok/s (ratio=1.20 >= 1.08, eff=0.20 < 0.45) -> tapers 1.35x -> 22
    t = _eval_at_rate(c, t, tok_per_s=912.0)
    assert c.phase == "ramp"
    assert c.limit == round(16 * 1.35)  # 22

    # 4. Flat plateau at limit=22: 920 tok/s (ratio=1.009 < 1.08) -> reverts to 16 & enters steady!
    t = _eval_at_rate(c, t, tok_per_s=920.0)
    assert c.phase == "steady"
    assert c.limit == 16
    assert c.last_reason == "revert"
    assert c._next_probe == "probe_down"


def test_ramp_at_cap_enters_steady_immediately():
    c = EventAuto(min_limit=1, max_limit=8, initial=8, seed=0)
    t = _eval_at_rate(c, 0.0, tok_per_s=500.0)
    assert c.phase == "steady"
    assert c.limit == 8
    assert c.last_reason == "hold"

    # Ramp reaching cap on second step emits hold:kept
    c2 = EventAuto(min_limit=1, max_limit=8, initial=4, seed=0)
    t = _eval_at_rate(c2, 0.0, tok_per_s=400.0)
    assert c2.limit == 8
    t = _eval_at_rate(c2, t, tok_per_s=750.0)
    assert c2.phase == "steady"
    assert c2.limit == 8
    assert c2.last_reason == "hold:kept"


# --- Steady, probe_up (re-enter ramp vs keep vs revert), probe_down (walk down vs revert)


def test_steady_probe_up_reenter_ramp_keep_and_revert():
    c = EventAuto(min_limit=1, max_limit=128, initial=16, seed=0)
    # Enter steady at limit=16 with baseline 1000 tok/s
    c._enter_steady(16, (1000.0, "weighted_tokens"), "probe_up", steady_n=0, now=0.0)
    t = 0.0
    # Steady window 1: steady_n 0 -> 1 -> still holds
    t = _eval_at_rate(c, t, tok_per_s=1000.0)
    assert c.phase == "steady" and c.limit == 16 and c.last_reason == "hold"
    # Steady window 2: steady_n 1 -> 2 -> opens probe_up 16 -> 20
    t = _eval_at_rate(c, t, tok_per_s=1000.0)
    assert c.phase == "probe_up" and c.limit == 20 and c.last_reason == "trial:up"

    # Case A: modest gain +10% (1.08 <= ratio < 1.16) -> keep 20, stay steady
    t = _eval_at_rate(c, t, tok_per_s=1100.0)
    assert c.phase == "steady" and c.limit == 20 and c.last_reason == "hold:kept"

    # Next steady window (steady_n already 1 -> 2) -> opens probe_up 20 -> 25
    t = _eval_at_rate(c, t, tok_per_s=1100.0)
    assert c.phase == "probe_up" and c.limit == 25

    # Case B: big gain +25% (>= 1.16, ceiling=None, limit < cap) -> re-enters ramp!
    t = _eval_at_rate(c, t, tok_per_s=1400.0)
    assert c.phase == "ramp" and c.limit > 25 and c.last_reason == "trial:up"

    # Case C: probe_up flat -> reverts and flips next_probe to probe_down
    c._enter_steady(20, (1000.0, "weighted_tokens"), "probe_up", steady_n=1, now=t)
    t = _eval_at_rate(c, t, tok_per_s=1000.0)
    assert c.phase == "probe_up" and c.limit == 25
    t = _eval_at_rate(c, t, tok_per_s=1010.0)
    assert c.phase == "steady" and c.limit == 20 and c.last_reason == "revert"
    assert c._next_probe == "probe_down"


def test_probe_down_chains_to_min_limit_and_reverts_when_below_drop_floor():
    c = EventAuto(min_limit=4, max_limit=64, initial=10, seed=0)
    c._enter_steady(10, (1000.0, "weighted_tokens"), "probe_down", steady_n=1, now=0.0)
    t = _eval_at_rate(c, 0.0, tok_per_s=1000.0)
    assert c.phase == "probe_down" and c.limit == 8 and c.last_reason == "trial:down"

    # Keeps >= 94% goodput (960/1000) -> walks down again 8 -> 6
    t = _eval_at_rate(c, t, tok_per_s=960.0)
    assert c.phase == "probe_down" and c.limit == 6 and c.last_reason == "trial:down"

    # Drops below 94% goodput (800/960 = 0.83) -> reverts to 8 and flips to probe_up!
    t = _eval_at_rate(c, t, tok_per_s=800.0)
    assert c.phase == "steady" and c.limit == 8 and c.last_reason == "revert"
    assert c._next_probe == "probe_up"

    # Walking down onto min_limit emits hold:kept
    c._enter_steady(5, (1000.0, "weighted_tokens"), "probe_down", steady_n=1, now=t)
    t = _eval_at_rate(c, t, tok_per_s=1000.0)
    assert c.phase == "probe_down" and c.limit == 4
    t = _eval_at_rate(c, t, tok_per_s=970.0)
    assert c.phase == "steady" and c.limit == 4 and c.last_reason == "hold:kept"


def test_steady_boundary_fallthrough_min_eq_max_and_at_min_limit():
    # min == max -> neither can_up nor can_dn -> holds cleanly
    c = EventAuto(min_limit=4, max_limit=4, initial=4, seed=0)
    t = _eval_at_rate(c, 0.0, tok_per_s=500.0)
    t = _eval_at_rate(c, t, tok_per_s=500.0)
    t = _eval_at_rate(c, t, tok_per_s=500.0)
    assert c.limit == 4 and c.phase == "steady" and c.last_reason == "hold"

    # At min_limit with next_probe="probe_down" -> falls through to probe_up!
    c2 = EventAuto(min_limit=4, max_limit=32, initial=4, seed=0)
    c2._enter_steady(4, (500.0, "weighted_tokens"), "probe_down", steady_n=1, now=0.0)
    _eval_at_rate(c2, 0.0, tok_per_s=500.0)
    assert c2.phase == "probe_up" and c2.limit > 4

    # At max_limit with next_probe="probe_up" -> falls through to probe_down!
    c3 = EventAuto(min_limit=4, max_limit=8, initial=8, seed=0)
    c3._enter_steady(8, (500.0, "weighted_tokens"), "probe_up", steady_n=1, now=0.0)
    _eval_at_rate(c3, 0.0, tok_per_s=500.0)
    assert c3.phase == "probe_down" and c3.limit < 8


# --- UTIL_MIN underuse, token work formula, metric switch, at_full cohort filter


def test_underuse_discard_and_probe_inconclusive():
    c = EventAuto(min_limit=1, max_limit=64, initial=10, seed=0)
    c._enter_steady(10, (1000.0, "weighted_tokens"), "probe_up", steady_n=0, now=0.0)
    # Run at n=4 out of limit=10 (40% < UTIL_MIN=70%)
    t = 0.0
    for _ in range(5):
        t = _run_wave(c, t, n=4, lat=0.35, pt=0, ct=100)
    assert c.last_reason == "hold:underused"
    assert c.limit == 10

    # Same underuse during probe_up -> reverts as trial:inconclusive
    c._phase = "probe_up"
    c._base_limit = 8
    c._base = (1000.0, "weighted_tokens")
    c._set_limit(10, t)
    for _ in range(5):
        t = _run_wave(c, t, n=4, lat=0.35, pt=0, ct=100)
    assert c.phase == "steady" and c.limit == 8 and c.last_reason == "trial:inconclusive"


def test_token_work_weights_prompt_and_metric_switch_resets_baseline():
    c = EventAuto(min_limit=1, max_limit=32, initial=4, seed=0)
    # Prompt-only embeddings: completion=0, prompt=1000 -> work = 100.0 -> "weighted_tokens" metric!
    t = 0.0
    for _ in range(4):
        t = _run_wave(c, t, n=4, lat=0.3, pt=1000, ct=0)
    assert c._base is not None
    rate, metric = c._base
    assert metric == "weighted_tokens"
    expected = 4 * (PROMPT_WEIGHT * 1000) / 0.3
    assert math.isclose(rate, expected, rel_tol=1e-6)

    # Switch mid-run to tokenless ("rows") -> resets cleanly to steady with "rows" metric!
    for _ in range(4):
        t = _run_wave(c, t, n=c.limit, lat=0.3, pt=None, ct=None)
    assert c._base is not None and c._base[1] == "rows"
    assert c.phase == "steady" and c.last_reason == "hold"


def test_at_full_cohort_filter_excludes_fill_burst_after_startup():
    c = EventAuto(min_limit=1, max_limit=64, initial=8, seed=0)
    c._startup = False
    # Start 4 old requests, then resize limit -> 10 (sets _epoch_had_old=True)
    for _ in range(4):
        c.on_start(0.0)
    c._set_limit(10, 0.0)
    assert c._epoch_had_old is True
    # Fill slots 5..9 (in_flight 4..8 < full_floor=9) -> all must be tagged -1!
    fill_eps = [c.on_start(0.1) for _ in range(5)]
    assert fill_eps == [-1, -1, -1, -1, -1]
    assert c._epoch_dispatched == 0
    # 10th request (in_flight == 9 >= full_floor) -> tagged with current epoch!
    ep10 = c.on_start(0.1)
    assert ep10 == c._epoch
    assert c._epoch_dispatched == 1


# --- Overload: 429 pacing, ceiling expiry, straggler guard, 5xx ERR_BURST & is_retry, note_pause


def test_429_cut_pacing_ceiling_expiry_and_straggler_guard():
    c = EventAuto(min_limit=1, max_limit=64, initial=16, seed=0)
    eps = [c.on_start(0.0) for _ in range(16)]
    # 1st 429 cuts 16 -> 11, sets ceiling=16 (cap=15), pauses ~2s, sets _pace_left=11
    lim = c.on_complete(0.5, eps[0], 0.5, "rate_limited")
    assert lim == 11
    assert c.last_reason == "cut:bp"
    assert c.ceiling == 16
    assert c._cap(1.0) == 15
    assert c.paused_until >= 0.5 + PAUSE_S
    assert c._pace_left == 11

    # Simultaneous 2nd 429 in same wave is coalesced (does NOT double-cut or extend pause!)
    pause_before = c.paused_until
    lim2 = c.on_complete(0.51, eps[1], 0.51, "rate_limited")
    assert lim2 == 11
    assert c.paused_until == pause_before

    # Drain remaining in-flight via cancel
    for ep in eps[2:]:
        c.on_cancel(0.6, ep)
    assert c.in_flight == 0

    # Post-429 dispatch pacing: starting after pause advances paused_until by 1/limit
    t_wake = c.paused_until + 0.01
    c.on_start(t_wake)
    assert math.isclose(c.paused_until, t_wake + 1.0 / 11, rel_tol=1e-6)
    assert c._pace_left == 10

    # Idle past CEIL_HOLD_S clears both stale _pace_left and _ceiling!
    t_later = t_wake + CEIL_HOLD_S + 5.0
    assert c._cap(t_later) == 64
    assert c.ceiling is None
    c.on_start(t_later)
    assert c._pace_left == 0

    # Straggler 429 on an almost-drained window (limit=32, in_flight=0) cuts 32->22, NOT 32->1!
    c2 = EventAuto(min_limit=1, max_limit=64, initial=32, seed=0)
    ep = c2.on_start(0.0)
    lim_straggler = c2.on_complete(1.0, ep, 1.0, "rate_limited")
    assert lim_straggler == _dn(32, 0.70, 1)  # 22, never 1!


def test_5xx_err_burst_fresh_only_and_429_during_5xx_cooldown_still_pauses():
    c = EventAuto(min_limit=1, max_limit=64, initial=16, seed=0)
    eps = [c.on_start(0.0) for _ in range(10)]
    # Retries NEVER trip ERR_BURST!
    for i in range(5):
        c.on_complete(0.1, eps[i], 0.1, "server_error", is_retry=True)
    assert c.limit == 16 and c._consec_err == 0

    # 2 fresh 5xx do NOT cut; 1 success resets _consec_err!
    c.on_complete(0.2, eps[5], 0.2, "server_error", is_retry=False)
    c.on_complete(0.2, eps[6], 0.2, "server_error", is_retry=False)
    assert c.limit == 16 and c._consec_err == 2
    c.on_complete(0.3, eps[7], 0.3, "success")
    assert c._consec_err == 0

    # ERR_BURST (3) consecutive fresh 5xx cuts with cut:5xx and _ceiling_from_5xx=True!
    eps2 = [c.on_start(1.0) for _ in range(ERR_BURST + 1)]
    for i in range(ERR_BURST):
        c.on_complete(1.1, eps2[i], 0.1, "server_error", is_retry=False)
    assert c.limit < 16
    assert c.last_reason == "cut:5xx"
    assert c._ceiling_from_5xx is True

    # A 429 arriving during that 5xx cooldown STILL pauses without double-cutting!
    lim_after_5xx = c.limit
    assert c.paused_until < 1.2
    c.on_complete(1.2, eps2[ERR_BURST], 0.2, "rate_limited", retry_after_s=1.5)
    assert c.limit == lim_after_5xx
    assert c.paused_until >= 1.2 + 1.5


def test_note_pause_semantics_and_paused_dt_splitting():
    c = EventAuto(min_limit=1, max_limit=64, initial=16, seed=0)
    # 1. 5xx ceiling is cleared by note_pause; 429 ceiling after backoff is preserved!
    c._ceiling = 16
    c._ceiling_until = 50.0
    c._ceiling_from_5xx = True
    c._backoff_until = 1.0
    c.note_pause(10.0)
    assert c.ceiling is None

    c._ceiling = 16
    c._ceiling_until = 50.0
    c._ceiling_from_5xx = False
    c._backoff_until = 1.0
    c.note_pause(10.0)
    assert c.ceiling == 16  # real 429 ceiling preserved!

    # 2. note_pause reverts probe_up down to base_limit, and holds probe_down without raising!
    c._enter_steady(8, (500.0, "weighted_tokens"), "probe_up", now=10.0)
    c._phase = "probe_up"
    c._set_limit(10, 10.0)
    assert c.note_pause(11.0) == 8
    assert c._base == (500.0, "weighted_tokens")

    c._enter_steady(8, (500.0, "weighted_tokens"), "probe_down", now=12.0)
    c._phase = "probe_down"
    c._set_limit(6, 12.0)
    assert c.note_pause(13.0) == 6  # NEVER raises limit during outage!
    assert c._base is None

    # 3. _advance splits interval crossing paused_until so paused time is excluded from _busy_s!
    c2 = EventAuto(min_limit=1, max_limit=32, initial=4, seed=0)
    c2.on_start(0.0)
    c2._overload_pause_until = 5.0
    c2._advance(7.0)  # [0..5] paused, [5..7] active -> busy_s must be 2.0, NOT 7.0!
    assert math.isclose(c2._busy_s, 2.0, rel_tol=1e-9)
    assert math.isclose(c2._area, 2.0, rel_tol=1e-9)


def test_stray_completion_and_overlimit_drain_and_starve_boundary():
    c = EventAuto(min_limit=1, max_limit=32, initial=4, seed=0)
    # Stray completion with in_flight == 0 does not corrupt accumulators
    c.on_complete(1.0, 0, 0.5, "success", completion_tokens=100)
    assert c._all_ok == 0 and c._cohort_ok == 0 and c.in_flight == 0

    # Over-limit draining completions (in_flight + 1 > limit) are ignored for evaluation
    eps = [c.on_start(1.0) for _ in range(4)]
    c._set_limit(2, 1.0)
    c.on_complete(1.5, eps[0], 0.5, "success", completion_tokens=100)  # in_flight becomes 3; 3+1=4 > 2
    assert c._all_ok == 0

    # Starved probe escape boundary: exact STARVE_PROBE_S
    c2 = EventAuto(min_limit=1, max_limit=32, initial=8, seed=0)
    c2._phase = "probe_up"
    c2._base_limit = 8
    c2._base = (500.0, "weighted_tokens")
    c2._limit = 10
    c2._epoch_opened = 10.0
    c2._epoch_dispatched = 0
    c2._last_t = 10.0
    assert c2._maybe_escape_starved_probe(10.0 + max(STARVE_PROBE_S, 2.0 * MIN_WINDOW_S) - 0.1) is False
    assert c2._maybe_escape_starved_probe(10.0 + max(STARVE_PROBE_S, 2.0 * MIN_WINDOW_S)) is True
    assert c2.limit == 8 and c2.phase == "steady"


def test_ramp_429_reverts_to_base_limit_and_reading_guards():
    # 429 during ramp caps new_limit at _base_limit (does not stay above last known-good base)
    c = EventAuto(min_limit=1, max_limit=64, initial=4, seed=0)
    t = _eval_at_rate(c, 0.0, tok_per_s=400.0)
    assert c.phase == "ramp" and c.limit == 8 and c._base_limit == 4
    eps = [c.on_start(t) for _ in range(8)]
    # 0.70 * 8 = 5, but ramp caps at _base_limit=4!
    lim = c.on_complete(t + 0.2, eps[0], 0.2, "rate_limited")
    assert lim == 4 and c.phase == "steady"

    # note_input_bound on non-starved probe resets epoch without reverting
    c2 = EventAuto(min_limit=1, max_limit=32, initial=8, seed=0)
    c2._phase = "probe_up"
    c2._base_limit = 8
    c2._base = (500.0, "weighted_tokens")
    c2._limit = 10
    c2._epoch_opened = 10.0
    c2._last_t = 10.0
    assert c2.note_input_bound(12.0) == 10  # only 2s < STARVE_PROBE_S -> keeps probe!
    assert c2.phase == "probe_up"

    # _reading() guards: non-finite / non-positive busy_s, work_tok, work_lat, zero cohort_ok
    c3 = EventAuto(min_limit=1, max_limit=32, initial=4, seed=0)
    assert c3._reading() is None
    c3._busy_s = 1.0
    c3._cohort_ok = 2
    c3._all_ok = 2
    c3._area = 4.0
    c3._work_n = 2
    c3._work_tok = 0.0
    c3._work_lat = 1.0
    assert c3._reading() == (2.0, "rows")  # falls back to rows when work_tok == 0
    c3._work_tok = 100.0
    c3._work_lat = 0.0
    assert c3._reading() == (2.0, "rows")  # falls back to rows when work_lat == 0
    c3._busy_s = float("nan")
    assert c3._reading() is None
    c3._busy_s = 1.0
    c3._all_ok = 0
    c3._work_tok = 0.0
    assert c3._reading() is None

    # _advance does NOT accumulate when in_flight == 0 or _epoch_dispatched == 0
    c4 = EventAuto(min_limit=1, max_limit=32, initial=4, seed=0)
    c4._advance(0.0)
    c4._advance(5.0)
    assert c4._busy_s == 0.0 and c4._area == 0.0
    c4._in_flight = 2
    c4._epoch_dispatched = 0
    c4._advance(8.0)
    assert c4._busy_s == 0.0 and c4._area == 0.0


def test_event_auto_decision_trace_and_paused_s_telemetry():
    """Verify EventAuto records compact structured decisions and exact paused seconds."""
    c = EventAuto(min_limit=1, max_limit=64, initial=4, seed=0)
    t = _eval_at_rate(c, 0.0, tok_per_s=400.0)
    decs = c.drain_decisions()
    assert len(decs) == 1
    d0 = decs[0]
    assert d0["old_limit"] == 4 and d0["new_limit"] == 8 and d0["reason"] == "trial:up"
    assert d0["phase"] == "ramp" and d0["metric"] == "weighted_tokens"
    assert d0["rate"] is not None and d0["rate"] > 0 and d0["cohort_completions"] > 0
    # Second drain is empty
    assert c.drain_decisions() == []

    # Trigger 429 with explicit Retry-After and advance through pause -> paused_s matches!
    ep = c.on_start(t)
    c.on_complete(t + 0.1, ep, 0.1, "rate_limited", retry_after_s=1.0)
    cut_decs = c.drain_decisions()
    assert len(cut_decs) == 1
    assert cut_decs[0]["reason"] == "cut:bp"
    assert cut_decs[0]["retry_after_s"] == 1.0
    assert cut_decs[0]["pause_remaining_s"] >= 1.0
    assert cut_decs[0]["ceiling"] == 8

    # Advance past paused_until and verify drained paused_s matches exact paused interval!
    pause_len = c.paused_until - (t + 0.1)
    c._advance(c.paused_until + 0.5)
    assert math.isclose(c.drain_paused_s(), pause_len, rel_tol=1e-6)
    assert c.drain_paused_s() == 0.0


def test_fast_429_during_pacing_still_pauses_and_sustained_input_bound_escapes_probe():
    """Covers Astra & DeepSeek P1s:
    1. A fresh 429 arriving while `_pace_until > now` still applies its overload drain pause.
    2. Repeated 2s `note_input_bound` calls do NOT reset `_probe_opened`, escaping in STARVE_PROBE_S.
    3. `drain_paused_s(now)` advances time to tick boundaries so paused_s never spikes > dt_s.
    """
    c = EventAuto(min_limit=1, max_limit=32, initial=8, seed=0)
    ep0 = c.on_start(0.0)
    c.on_complete(0.1, ep0, 0.1, "rate_limited", retry_after_s=1.0)
    # Advance through pause in two 0.5s ticks -> each drain_paused_s(now) is strictly <= 0.5s!
    p1 = c.drain_paused_s(0.6)
    p2 = c.drain_paused_s(1.1)
    assert 0.49 <= p1 <= 0.51 and 0.49 <= p2 <= 0.51
    # Wake after backoff expires; on_start arms `_pace_until = t_wake + 1/limit`
    t_wake = c._backoff_until + 0.5
    ep1 = c.on_start(t_wake)
    assert c._pace_until > t_wake
    # Fast 429 arrives 0.01s later WHILE `_pace_until > now` -> MUST still apply overload pause!
    c.on_complete(t_wake + 0.01, ep1, 0.01, "rate_limited", retry_after_s=3.0)
    assert c._overload_pause_until >= t_wake + 3.01

    # Sustained 2s input_bound ticks must NOT reset `_probe_opened`!
    c2 = EventAuto(min_limit=1, max_limit=32, initial=8, seed=0)
    c2._enter_steady(8, (500.0, "weighted_tokens"), "probe_up", now=0.0)
    c2._open_probe("probe_up", 10, "trial:up", 0.0)
    assert c2.note_input_bound(2.0) == 10 and c2.phase == "probe_up"
    assert c2.note_input_bound(4.0) == 10 and c2.phase == "probe_up"
    assert c2.note_input_bound(6.0) == 8 and c2.phase == "steady"
    assert c2.last_reason == "trial:inconclusive"
