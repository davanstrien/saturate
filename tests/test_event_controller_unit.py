"""Comprehensive deterministic unit tests for every branch, threshold, guard, and typed state
transition (`_Ramp` / `_Steady` / `_Probe`, `_EpochWindow`, `_OverloadState`) in
`saturate/controller_v2.py`."""

from __future__ import annotations

import math

import pytest

from saturate.controller_v2 import (
    CEIL_HOLD_S,
    ERR_BURST,
    PAUSE_S,
    PROMPT_WEIGHT,
    STARVE_PROBE_S,
    EventAuto,
    _dn,
    _Probe,
    _Ramp,
    _safe_deadline,
    _Steady,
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
    k = c.limit if n is None else n
    eps = [c.on_start(t) for _ in range(k)]
    t += lat
    for ep in eps:
        c.on_complete(t, ep, lat, "success", prompt_tokens=pt, completion_tokens=ct)
    c.check_invariants()
    return t


def _eval_at_rate(
    c: EventAuto,
    t: float,
    *,
    tok_per_s: float,
    n: int | None = None,
) -> float:
    start_ep = c._win.epoch
    lat = 0.35
    for _ in range(10):
        k = c.limit if n is None else n
        ct = max(1, round(tok_per_s * lat / max(1, k)))
        t = _run_wave(c, t, n=k, lat=lat, pt=0, ct=ct)
        if c._win.epoch != start_ep:
            break
    c.check_invariants()
    return t


# --- Helpers & constructor validation


def test_helpers_up_dn_safe_deadline():
    assert _up(1, 2.0, 10) == 2
    assert _up(1, 1.25, 10) == 2
    assert _up(10, 2.0, 10) == 10
    assert _dn(10, 0.80, 1) == 8
    assert _dn(2, 0.90, 1) == 1
    assert _dn(1, 0.80, 1) == 1

    assert _safe_deadline(10.0, 0.0) == 10.0
    assert _safe_deadline(10.0, 2.5) == 12.5
    assert _safe_deadline(10.0, -0.1) is None
    assert _safe_deadline(float("nan"), 1.0) is None
    assert _safe_deadline(1.0, float("inf")) is None
    assert _safe_deadline(1e308, 1e308) is None


def test_constructor_validation_and_can_acquire():
    c = EventAuto(min_limit=4, max_limit=16, initial=32, seed=0)
    assert c.initial == 16 and c.limit == 16
    c2 = EventAuto(min_limit=4, max_limit=16, initial=2, seed=0)
    assert c2.initial == 4 and c2.limit == 4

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
    c3._ov.drain_pause_until = 5.0
    assert c3.can_acquire(4.99) is False
    assert c3.can_acquire(5.0) is True
    c3.on_start(5.0)
    c3.on_start(5.0)
    assert c3.can_acquire(5.0) is False
    c3.check_invariants()


# --- Ramp: fast 2.0x vs tapered 1.35x vs revert (clean baseline!) vs cap


def test_ramp_fast_double_tapered_step_and_clean_baseline_revert():
    c = EventAuto(min_limit=1, max_limit=64, initial=4, seed=0)
    assert isinstance(c._phase, _Ramp) and c._phase.startup is True
    t = 0.0
    # 1. Baseline at 4 -> doubles 4 -> 8
    t = _eval_at_rate(c, t, tok_per_s=400.0)
    assert isinstance(c._phase, _Ramp) and c.limit == 8 and c.last_reason == "trial:up"

    # 2. High efficiency at 8 (ratio=1.90, eff=0.90 >= 0.45) -> doubles 8 -> 16
    t = _eval_at_rate(c, t, tok_per_s=760.0)
    assert isinstance(c._phase, _Ramp) and c.limit == 16

    # 3. Bending curve at 16 (ratio=1.20 >= 1.08, eff=0.20 < 0.45) -> tapers 1.35x -> 22
    t = _eval_at_rate(c, t, tok_per_s=912.0)
    assert isinstance(c._phase, _Ramp) and c.limit == round(16 * 1.35)

    # 4. Plateau at 22 -> reverts to _Steady(base_limit=16, base=None, windows_seen=0, next_direction="down")
    t = _eval_at_rate(c, t, tok_per_s=920.0)
    assert isinstance(c._phase, _Steady)
    assert c.limit == 16 and c.last_reason == "revert"
    assert c._phase.base is None and c._phase.windows_seen == 0 and c._phase.next_direction == "down"


def test_startup_turnover_can_replace_min_window_only_during_startup():
    c = EventAuto(initial=8)
    epochs = [c.on_start(0.0) for _ in range(8)]
    for epoch in epochs[:-1]:
        assert c.on_complete(0.25, epoch, 0.25) == 8
    assert c.on_complete(0.25, epochs[-1], 0.25) == 16
    assert c.drain_decisions()[0]["window_busy_s"] == 0.25

    c._phase = _Ramp(startup=False)
    _run_wave(c, 0.25, lat=0.25)
    assert c.limit == 16 and c._win.cohort_ok == 16
    _run_wave(c, 0.5, lat=0.75)
    assert c.limit == 32


def test_startup_turnover_still_requires_current_cohort_and_positive_time():
    c = EventAuto(initial=8)
    old = [c.on_start(0.0) for _ in range(7)]
    c.note_input_bound(0.0)
    current = c.on_start(0.0)
    for epoch in [*old, current]:
        c.on_complete(0.25, epoch, 0.25)
    assert c._win.all_ok == 8 and c._win.cohort_ok == 1 and c.limit == 8
    c.reset()
    _run_wave(c, 0.0, lat=0.0)
    assert c.limit == 8 and not c.drain_decisions()


def test_ramp_at_cap_enters_steady_immediately():
    c = EventAuto(min_limit=1, max_limit=8, initial=8, seed=0)
    _eval_at_rate(c, 0.0, tok_per_s=500.0)
    assert isinstance(c._phase, _Steady) and c.limit == 8 and c.last_reason == "hold"

    c2 = EventAuto(min_limit=1, max_limit=8, initial=4, seed=0)
    t = _eval_at_rate(c2, 0.0, tok_per_s=400.0)
    assert c2.limit == 8
    _eval_at_rate(c2, t, tok_per_s=750.0)
    assert isinstance(c2._phase, _Steady) and c2.limit == 8 and c2.last_reason == "hold:kept"


# --- Steady, _Probe("up") (re-enter ramp vs keep vs revert), _Probe("down")


def test_steady_probe_up_reenter_ramp_keep_and_revert():
    c = EventAuto(min_limit=1, max_limit=128, initial=16, seed=0)
    c._enter_steady(16, (1000.0, "weighted_tokens"), "up", windows_seen=0)
    t = 0.0
    t = _eval_at_rate(c, t, tok_per_s=1000.0)
    assert isinstance(c._phase, _Steady) and c.limit == 16 and c.last_reason == "hold"
    t = _eval_at_rate(c, t, tok_per_s=1000.0)
    assert isinstance(c._phase, _Probe) and c._phase.direction == "up" and c.limit == 20

    # Modest gain +10% (1.08 <= ratio < 1.16) -> keep 20, stay steady
    t = _eval_at_rate(c, t, tok_per_s=1100.0)
    assert isinstance(c._phase, _Steady) and c.limit == 20 and c.last_reason == "hold:kept"

    # Next steady window -> probe_up 20 -> 25
    t = _eval_at_rate(c, t, tok_per_s=1100.0)
    assert isinstance(c._phase, _Probe) and c.limit == 25

    # Big gain +25% (>= 1.16) -> re-enters _Ramp(startup=False)!
    t = _eval_at_rate(c, t, tok_per_s=1400.0)
    assert isinstance(c._phase, _Ramp) and c._phase.startup is False and c.limit > 25

    # Flat probe_up -> reverts to _Steady(..., next_direction="down")
    c._enter_steady(20, (1000.0, "weighted_tokens"), "up", windows_seen=1)
    t = _eval_at_rate(c, t, tok_per_s=1000.0)
    assert isinstance(c._phase, _Probe) and c.limit == 25
    t = _eval_at_rate(c, t, tok_per_s=1010.0)
    assert isinstance(c._phase, _Steady) and c.limit == 20 and c.last_reason == "revert"
    assert c._phase.next_direction == "down"


def test_probe_down_chains_to_min_limit_and_reverts_when_below_drop_floor():
    c = EventAuto(min_limit=4, max_limit=64, initial=10, seed=0)
    c._enter_steady(10, (1000.0, "weighted_tokens"), "down", windows_seen=1)
    t = _eval_at_rate(c, 0.0, tok_per_s=1000.0)
    assert isinstance(c._phase, _Probe) and c._phase.direction == "down" and c.limit == 8

    # Keeps >= 94% goodput -> chains 8 -> 6
    t = _eval_at_rate(c, t, tok_per_s=960.0)
    assert isinstance(c._phase, _Probe) and c.limit == 6 and c.last_reason == "trial:down"

    # Drops below 94% -> reverts to 8 and flips to "up"
    t = _eval_at_rate(c, t, tok_per_s=800.0)
    assert isinstance(c._phase, _Steady) and c.limit == 8 and c.last_reason == "revert"
    assert c._phase.next_direction == "up"

    # Walking onto min_limit emits hold:kept
    c._enter_steady(5, (1000.0, "weighted_tokens"), "down", windows_seen=1)
    t = _eval_at_rate(c, t, tok_per_s=1000.0)
    assert c.limit == 4
    t = _eval_at_rate(c, t, tok_per_s=970.0)
    assert isinstance(c._phase, _Steady) and c.limit == 4 and c.last_reason == "hold:kept"


def test_steady_boundary_fallthrough_min_eq_max_and_at_min_limit():
    c = EventAuto(min_limit=4, max_limit=4, initial=4, seed=0)
    t = _eval_at_rate(c, 0.0, tok_per_s=500.0)
    t = _eval_at_rate(c, t, tok_per_s=500.0)
    t = _eval_at_rate(c, t, tok_per_s=500.0)
    assert c.limit == 4 and isinstance(c._phase, _Steady) and c.last_reason == "hold"

    c2 = EventAuto(min_limit=4, max_limit=32, initial=4, seed=0)
    c2._enter_steady(4, (500.0, "weighted_tokens"), "down", windows_seen=1)
    _eval_at_rate(c2, 0.0, tok_per_s=500.0)
    assert isinstance(c2._phase, _Probe) and c2._phase.direction == "up" and c2.limit > 4

    c3 = EventAuto(min_limit=4, max_limit=8, initial=8, seed=0)
    c3._enter_steady(8, (500.0, "weighted_tokens"), "up", windows_seen=1)
    _eval_at_rate(c3, 0.0, tok_per_s=500.0)
    assert isinstance(c3._phase, _Probe) and c3._phase.direction == "down" and c3.limit < 8


# --- UTIL_MIN underuse, weighted token work, metric switch, at_full cohort filter


def test_underuse_discard_and_probe_inconclusive():
    c = EventAuto(min_limit=1, max_limit=64, initial=10, seed=0)
    c._enter_steady(10, (1000.0, "weighted_tokens"), "up", windows_seen=0)
    t = 0.0
    for _ in range(5):
        t = _run_wave(c, t, n=4, lat=0.35, pt=0, ct=100)
    assert c.last_reason == "hold:underused" and c.limit == 10

    c._open_probe("up", 8, (1000.0, "weighted_tokens"), 10, t)
    for _ in range(5):
        t = _run_wave(c, t, n=4, lat=0.35, pt=0, ct=100)
    assert isinstance(c._phase, _Steady) and c.limit == 8 and c.last_reason == "trial:inconclusive"


def test_token_work_weights_prompt_and_metric_switch_resets_baseline():
    c = EventAuto(min_limit=1, max_limit=32, initial=4, seed=0)
    t = 0.0
    for _ in range(4):
        t = _run_wave(c, t, n=4, lat=0.3, pt=1000, ct=0)
    assert c._phase.base is not None
    rate, metric = c._phase.base
    assert metric == "weighted_tokens"
    assert math.isclose(rate, 4 * (PROMPT_WEIGHT * 1000) / 0.3, rel_tol=1e-6)

    for _ in range(4):
        t = _run_wave(c, t, n=c.limit, lat=0.3, pt=None, ct=None)
    assert c._phase.base is not None and c._phase.base[1] == "rows"
    assert isinstance(c._phase, _Steady) and c.last_reason == "hold"


def test_at_full_cohort_filter_excludes_fill_burst_after_startup():
    c = EventAuto(min_limit=1, max_limit=64, initial=8, seed=0)
    c._enter_steady(8, (500.0, "weighted_tokens"), "up")
    for _ in range(4):
        c.on_start(0.0)
    c._set_limit(10)
    assert c._win.had_old_inflight is True
    fill_eps = [c.on_start(0.1) for _ in range(5)]
    assert fill_eps == [-1, -1, -1, -1, -1]
    assert c._win.dispatched == 0
    ep10 = c.on_start(0.1)
    assert ep10 == c._win.epoch and c._win.dispatched == 1


# --- Overload: 429 pacing, ceiling expiry, straggler guard, 5xx ERR_BURST & is_retry, note_pause


def test_429_cut_pacing_ceiling_expiry_and_straggler_guard():
    c = EventAuto(min_limit=1, max_limit=64, initial=16, seed=0)
    eps = [c.on_start(0.0) for _ in range(16)]
    lim = c.on_complete(0.5, eps[0], 0.5, "rate_limited")
    assert lim == 11 and c.last_reason == "cut:bp"
    assert c.ceiling == 16 and c._ov.cap(1.0, 1, 64) == 15
    assert c.paused_until >= 0.5 + PAUSE_S and c._ov.pace_tokens == 11

    pause_before = c._ov.drain_pause_until
    lim2 = c.on_complete(0.51, eps[1], 0.51, "rate_limited")
    assert lim2 == 11 and c._ov.drain_pause_until == pause_before

    for ep in eps[2:]:
        c.on_cancel(0.6, ep)
    assert c.in_flight == 0

    t_wake = c.paused_until + 0.01
    c.on_start(t_wake)
    assert math.isclose(c._ov.pace_until, t_wake + 1.0 / 11, rel_tol=1e-6)
    assert c._ov.pace_tokens == 10

    t_later = t_wake + CEIL_HOLD_S + 5.0
    assert c._ov.cap(t_later, 1, 64) == 64 and c.ceiling is None
    c.on_start(t_later)
    assert c._ov.pace_tokens == 0

    # Straggler 429 on almost-drained window cuts 32 -> 22, NOT 32 -> 1
    c2 = EventAuto(min_limit=1, max_limit=64, initial=32, seed=0)
    ep = c2.on_start(0.0)
    assert c2.on_complete(1.0, ep, 1.0, "rate_limited") == _dn(32, 0.70, 1)


def test_5xx_err_burst_fresh_only_and_429_during_5xx_cooldown_still_pauses():
    c = EventAuto(min_limit=1, max_limit=64, initial=16, seed=0)
    eps = [c.on_start(0.0) for _ in range(10)]
    for i in range(5):
        c.on_complete(0.1, eps[i], 0.1, "server_error", is_retry=True)
    assert c.limit == 16 and c._ov.consec_fresh_5xx == 0

    c.on_complete(0.2, eps[5], 0.2, "server_error", is_retry=False)
    c.on_complete(0.2, eps[6], 0.2, "server_error", is_retry=False)
    assert c.limit == 16 and c._ov.consec_fresh_5xx == 2
    c.on_complete(0.3, eps[7], 0.3, "success")
    assert c._ov.consec_fresh_5xx == 0

    eps2 = [c.on_start(1.0) for _ in range(ERR_BURST + 1)]
    for i in range(ERR_BURST):
        c.on_complete(1.1, eps2[i], 0.1, "server_error", is_retry=False)
    assert c.limit < 16 and c.last_reason == "cut:5xx" and c._ov.ceiling_from_5xx is True

    lim_after_5xx = c.limit
    assert c.paused_until < 1.2
    c.on_complete(1.2, eps2[ERR_BURST], 0.2, "rate_limited", retry_after_s=1.5)
    assert c.limit == lim_after_5xx and c._ov.drain_pause_until >= 1.2 + 1.5


def test_note_pause_semantics_and_paused_dt_splitting():
    c = EventAuto(min_limit=1, max_limit=64, initial=16, seed=0)
    c._ov.ceiling = 16
    c._ov.ceiling_until = 50.0
    c._ov.ceiling_from_5xx = True
    c._ov.backoff_until = 1.0
    c.note_pause(10.0)
    assert c.ceiling is None

    c._ov.ceiling = 16
    c._ov.ceiling_until = 50.0
    c._ov.ceiling_from_5xx = False
    c._ov.backoff_until = 1.0
    c.note_pause(10.0)
    assert c.ceiling == 16

    c._open_probe("up", 8, (500.0, "weighted_tokens"), 10, 10.0)
    assert c.note_pause(11.0) == 8
    assert isinstance(c._phase, _Steady) and c._phase.base == (500.0, "weighted_tokens")

    c._open_probe("down", 8, (500.0, "weighted_tokens"), 6, 12.0)
    assert c.note_pause(13.0) == 6
    assert isinstance(c._phase, _Steady) and c._phase.base is None

    c2 = EventAuto(min_limit=1, max_limit=32, initial=4, seed=0)
    c2.on_start(0.0)
    c2._ov.drain_pause_until = 5.0
    c2._advance(7.0)
    assert math.isclose(c2._win.busy_s, 2.0, rel_tol=1e-9)
    assert math.isclose(c2._win.area, 2.0, rel_tol=1e-9)


@pytest.mark.parametrize("outcome", ["client_error", "server_error", "success"])
def test_partial_probe_escapes_on_noncohort_success(outcome):
    c = EventAuto(initial=8)
    old = [c.on_start(0.0) for _ in range(8)]
    c._open_probe("up", 8, (10.0, "rows"), 10, 0.0)
    fill, cohort = c.on_start(0.0), c.on_start(0.0)
    assert fill == -1 and c._win.pending == 1
    c.on_complete(0.2, cohort, 0.2, outcome)
    assert c._win.pending == 0 and c._win.dispatched == 1
    c.on_complete(0.2, fill, 0.2)
    for second in range(1, 7):
        assert c.phase == "probe_up" and c.on_start(float(second)) == -1
        c.on_complete(second + 0.2, old.pop(), second + 0.2)
    assert c.phase == "steady" and c.limit == 8 and c.last_reason == "trial:inconclusive"
    assert c.drain_decisions()[0]["t"] == 6.2
    c.check_invariants()


def test_pending_probe_protects_live_cohort_until_retired():
    c = EventAuto(initial=8)
    old = [c.on_start(0.0) for _ in range(8)]
    c._open_probe("up", 8, (10.0, "rows"), 10, 0.0)
    fill, cohort = c.on_start(0.0), c.on_start(0.0)
    c.on_cancel(0.2, fill)
    c.on_complete(7.0, old.pop(), 7.0, "client_error")
    assert c.phase == "probe_up" and c._win.pending == 1
    c.on_complete(7.1, cohort, 7.1, "server_error")
    assert c.limit == 8 and c.last_reason == "trial:inconclusive"
    c.check_invariants()


def test_stray_completion_overlimit_drain_starve_and_decision_telemetry():
    c = EventAuto(min_limit=1, max_limit=32, initial=4, seed=0)
    c.on_complete(1.0, 0, 0.5, "success", completion_tokens=100)
    assert c._win.all_ok == 0 and c._win.cohort_ok == 0 and c.in_flight == 0

    eps = [c.on_start(1.0) for _ in range(4)]
    c._set_limit(2)
    c.on_complete(1.5, eps[0], 0.5, "success", completion_tokens=100)
    assert c._win.all_ok == 0

    c2 = EventAuto(min_limit=1, max_limit=32, initial=8, seed=0)
    c2._open_probe("up", 8, (500.0, "weighted_tokens"), 10, 10.0)
    assert c2._maybe_escape_starved_probe(10.0 + STARVE_PROBE_S - 0.1, in_flight_ref=0) is False
    assert c2._maybe_escape_starved_probe(10.0 + STARVE_PROBE_S, in_flight_ref=0) is True
    assert c2.limit == 8 and isinstance(c2._phase, _Steady)

    # Draining probe_down (in_flight >= limit) must NOT falsely escape!
    c3 = EventAuto(min_limit=1, max_limit=32, initial=10, seed=0)
    for _ in range(10):
        c3.on_start(0.0)
    c3._open_probe("down", 10, (500.0, "weighted_tokens"), 8, 1.0)
    assert c3._maybe_escape_starved_probe(15.0, in_flight_ref=10) is False
    assert isinstance(c3._phase, _Probe) and c3.limit == 8

    # Decision trace & exact per-tick drain_paused_s(now)
    c4 = EventAuto(min_limit=1, max_limit=64, initial=4, seed=0)
    t = _eval_at_rate(c4, 0.0, tok_per_s=400.0)
    decs = c4.drain_decisions()
    assert len(decs) == 1
    d0 = decs[0]
    assert d0["old_limit"] == 4 and d0["new_limit"] == 8 and d0["reason"] == "trial:up"
    assert d0["from_phase"] == "ramp" and d0["phase"] == "ramp" and d0["metric"] == "weighted_tokens"
    assert d0["mean_latency_s"] is not None and d0["mean_work_tokens"] is not None
    assert c4.drain_decisions() == []

    ep = c4.on_start(t)
    c4.on_complete(t + 0.1, ep, 0.1, "rate_limited", retry_after_s=1.0)
    p1 = c4.drain_paused_s(t + 0.6)
    p2 = c4.drain_paused_s(t + 1.1)
    assert 0.49 <= p1 <= 0.51 and 0.49 <= p2 <= 0.51


def test_fast_429_during_pacing_still_pauses_and_sustained_input_bound_escapes_probe():
    c = EventAuto(min_limit=1, max_limit=32, initial=8, seed=0)
    ep0 = c.on_start(0.0)
    c.on_complete(0.1, ep0, 0.1, "rate_limited", retry_after_s=1.0)
    t_wake = c._ov.backoff_until + 0.5
    ep1 = c.on_start(t_wake)
    assert c._ov.pace_until > t_wake
    c.on_complete(t_wake + 0.01, ep1, 0.01, "rate_limited", retry_after_s=3.0)
    assert c._ov.drain_pause_until >= t_wake + 3.01

    c2 = EventAuto(min_limit=1, max_limit=32, initial=8, seed=0)
    c2._open_probe("up", 8, (500.0, "weighted_tokens"), 10, 0.0)
    assert c2.note_input_bound(2.0) == 10 and isinstance(c2._phase, _Probe)
    assert c2.note_input_bound(4.0) == 10 and isinstance(c2._phase, _Probe)
    assert c2.note_input_bound(6.0) == 8 and isinstance(c2._phase, _Steady)
    assert c2.last_reason == "trial:inconclusive"


def test_cleanroom_audit_regressions():
    """Targeted regression tests for every bug found in the 4-agent clean-room audit."""
    from saturate.controller_v2 import AttemptEvent, Decision
    from saturate.telemetry import cut_reasons
    from saturate.transport import Breaker

    # 1. Draining probe_down (5 -> 4) at in_flight=4 for 7s must NOT abort when completion frees 4 -> 3!
    c = EventAuto(min_limit=1, max_limit=16, initial=5, seed=0)
    eps = [c.on_start(0.0) for _ in range(5)]
    c.on_complete(10.0, eps[0], 10.0, "success", completion_tokens=100)  # in_flight 5 -> 4
    c._open_probe("down", 5, (500.0, "weighted_tokens"), 4, 10.0)  # limit=4 == in_flight=4!
    c.on_complete(17.0, eps[1], 17.0, "success", completion_tokens=100)  # in_flight 4 -> 3 after 7s!
    assert isinstance(c._phase, _Probe) and c.limit == 4, "draining probe_down falsely aborted!"

    # 2. Cancelled cohort start on up-probe returns dispatched -> 0 so starvation escape still works!
    c_up = EventAuto(min_limit=1, max_limit=16, initial=4, seed=0)
    c_up._open_probe("up", 4, (500.0, "weighted_tokens"), 6, 0.0)
    c_up._win.had_old_inflight = False
    ep_cohort = c_up.on_start(0.5)
    assert c_up._win.dispatched == 1
    c_up.on_cancel(0.6, ep_cohort)
    assert c_up._win.dispatched == c_up._win.pending == 0

    # 3. Over-limit breaker trial (in_flight >= limit) does NOT increment dispatched!
    c_tr = EventAuto(min_limit=1, max_limit=16, initial=4, seed=0)
    for _ in range(4):
        c_tr.on_start(0.0)
    c_tr._win.reset(in_flight=4)
    ep_over = c_tr.on_start(0.5)  # in_flight=4 >= limit=4 -> over-limit trial
    assert ep_over == -1 and c_tr._win.dispatched == 0

    # 4. Asymmetric jitter: backoff_until is ALWAYS >= drain_pause_until on 429!
    c_j = EventAuto(min_limit=1, max_limit=64, initial=16, seed=0)
    ep_j = c_j.on_start(0.0)
    c_j.on_complete(10.0, ep_j, 0.5, "rate_limited", retry_after_s=20.0)
    assert c_j._ov.backoff_until >= c_j._ov.drain_pause_until

    # 5. Zero-latency completion falls back to "rows" (never doubles weighted-token rate)!
    c_z = EventAuto(min_limit=1, max_limit=16, initial=4, seed=0)
    ez = [c_z.on_start(0.0) for _ in range(4)]
    c_z.on_complete(1.2, ez[0], 1.2, "success", completion_tokens=100)
    c_z.on_complete(1.2, ez[1], 0.0, "success", completion_tokens=100)  # zero latency!
    r_z = c_z._win.reading()
    assert r_z is not None and r_z.metric == "rows"

    # 6. Stray in_flight == 0 error outcomes are complete no-ops (matches Lean onComplete)!
    c_s = EventAuto(min_limit=1, max_limit=16, initial=8, seed=0)
    assert c_s.on_complete(1.0, 0, 0.1, "rate_limited") == 8
    assert c_s.ceiling is None and c_s.paused_until == float("-inf")

    # 7. AttemptEvent & Decision boundary validation (parse, don't validate!)
    with pytest.raises(ValueError, match="outcome"):
        AttemptEvent(now=1.0, epoch=0, latency_s=0.1, outcome="bogus")  # type: ignore[arg-type]
    ev_big = AttemptEvent(now=1.0, epoch=0, latency_s=0.1, completion_tokens=10**400)
    assert ev_big.completion_tokens == 10**12
    with pytest.raises(ValueError, match="finite"):
        Decision(
            t=float("nan"),
            old_limit=4,
            new_limit=4,
            reason="hold",
            from_phase="steady",
            phase="steady",
            rate=None,
            base_rate=None,
            ratio=None,
            metric=None,
            avg_inflight=None,
            cohort_completions=0,
            window_busy_s=0.0,
            mean_latency_s=None,
            mean_work_tokens=None,
            ceiling=None,
            pause_remaining_s=0.0,
            retry_after_s=None,
        )

    # 8. Fixed-range min_limit == max_limit never sets invalid exclusive ceiling == limit!
    c_fix = EventAuto(min_limit=4, max_limit=4, initial=4, seed=0)
    ef = c_fix.on_start(0.0)
    c_fix.on_complete(1.0, ef, 0.5, "rate_limited")
    assert c_fix.ceiling is None
    c_fix.check_invariants()

    # 9. cut_reasons() preserves headline-only cut:signal ticks even when another tick has decisions!
    cr = cut_reasons(
        [
            {"reason": "cut:signal", "decisions": []},
            {"reason": "trial:up", "decisions": [{"reason": "trial:up"}]},
            {"reason": "cut:bp", "decisions": [{"reason": "cut:bp"}, {"reason": "cut:bp"}]},
        ]
    )
    assert cr == {"cut:signal": 1, "cut:bp": 2}

    # 10. Breaker rejects NaN / float thresholds!
    with pytest.raises(ValueError):
        Breaker(threshold=float("nan"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Breaker(threshold=2.5)  # type: ignore[arg-type]

    # 11. 5xx cut followed by coalesced 429 lifts backoff_until >= drain_pause_until (no double-cut!)
    c_mix = EventAuto(min_limit=1, max_limit=64, initial=16, seed=0)
    em = [c_mix.on_start(0.0) for _ in range(5)]
    for i in range(ERR_BURST):
        c_mix.on_complete(0.1, em[i], 0.1, "server_error", is_retry=False)
    lim_5xx = c_mix.limit
    # 429 arrives inside 5xx backoff -> extends drain_pause_until AND backoff_until!
    c_mix.on_complete(1.0, em[3], 1.0, "rate_limited")
    assert c_mix.limit == lim_5xx
    assert c_mix._ov.backoff_until >= c_mix._ov.drain_pause_until
    # Second 429 at t=2.15 (inside drain_pause_until!) must NOT double-cut!
    assert c_mix.on_complete(2.15, em[4], 2.15, "rate_limited") == lim_5xx

    # 12. Pure ceiling read does NOT mutate stored ceiling state!
    c_pure = EventAuto(min_limit=1, max_limit=64, initial=16, seed=0)
    c_pure._ov.ceiling = 16
    c_pure._ov.ceiling_until = 5.0
    c_pure._last_t = 10.0
    assert c_pure.ceiling is None
    assert c_pure._ov.ceiling == 16  # pure read left stored state untouched until transition!

    # 13. R3 IMDb anti-ratchet: chained probe_down keeps max(cur, anchor) so -4% steps cannot compound!
    c_rat = EventAuto(min_limit=1, max_limit=64, initial=16, seed=0)
    c_rat._enter_steady(16, (1000.0, "weighted_tokens"), "down", windows_seen=1)
    t_r = _eval_at_rate(c_rat, 0.0, tok_per_s=1000.0)  # opens probe_down 16 -> 12 with anchor 1000
    assert isinstance(c_rat._phase, _Probe) and c_rat.limit == 12
    t_r = _eval_at_rate(c_rat, t_r, tok_per_s=950.0)  # -5% (>= 0.94) -> chains 12 -> 9, anchor STAYS 1000!
    assert isinstance(c_rat._phase, _Probe) and c_rat.limit == 9
    assert c_rat._phase.base[0] >= 995.0
    t_r = _eval_at_rate(c_rat, t_r, tok_per_s=905.0)  # -9.5% from anchor 1000 (< 0.94) -> REVERTS to 12!
    assert isinstance(c_rat._phase, _Steady) and c_rat.limit == 12 and c_rat.last_reason == "revert"


def test_startup_turnover_zero_busy_s_does_not_reset_window():
    """Zero-elapsed startup bursts (busy_s == 0.0) must wait for positive busy time rather than
    destructively resetting the epoch window."""
    c = EventAuto(min_limit=1, max_limit=64, initial=4, seed=0)
    eps = [c.on_start(1.0) for _ in range(4)]
    epoch_before = c._win.epoch
    for ep in eps:
        c.on_complete(1.0, ep, 0.05, "success", completion_tokens=50)
    assert c._win.epoch == epoch_before
    assert c._win.cohort_ok == 4 and c._win.all_ok == 4 and c.limit == 4
    # Once time advances positively under full occupancy, the next startup completion evaluates cleanly.
    eps2 = [c.on_start(1.0) for _ in range(4)]
    c.on_complete(1.05, eps2[0], 0.05, "success", completion_tokens=50)
    assert c.limit == 8 and c.last_reason == "trial:up"
    for ep in eps2[1:]:
        c.on_complete(1.06, ep, 0.06, "success", completion_tokens=50)
    c.check_invariants()
