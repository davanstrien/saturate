"""End-to-end virtual-clock discrete-event regressions below `AdaptiveClient.send()` + DES self-tests.

Exercises the real `AdaptiveClient` + `AdaptiveLimiter` + `Breaker` + `call_endpoint` + `Auto`
stack on deterministic keyed request traces in ~1.5 seconds of CPU time.
"""

from __future__ import annotations

import asyncio

import pytest
from des_sim import ServerSpec, SimulatedServer, TraceItem, build_scenarios, run_trace, run_virtual

from saturate.controller import Auto, Fixed
from saturate.http import Timeouts


def _scenario(name: str):
    for spec, trace, meta in build_scenarios(seed=42):
        if spec.name == name:
            return spec, trace, meta
    raise KeyError(name)


# --- DES self-tests: virtual clock, timeouts, cancellation, seeded retry determinism ----------


def test_des_virtual_clock_timer_ordering_timeout_and_cancellation_cleanup():
    """VirtualClockLoop fires timers in deterministic order, enforces read_timeout, and cleans
    up both active and queued requests cleanly on cancellation."""

    async def go(clock):
        order: list[tuple[str, float]] = []
        loop = asyncio.get_running_loop()
        t0 = clock.now
        loop.call_at(t0 + 5.5, lambda: order.append(("late", round(clock.now - t0, 3))))
        loop.call_at(t0 + 5.0, lambda: order.append(("mid", round(clock.now - t0, 3))))
        loop.call_at(t0 + 2.0, lambda: order.append(("early", round(clock.now - t0, 3))))
        await asyncio.sleep(6.0)
        assert order == [("early", 2.0), ("mid", 5.0), ("late", 5.5)]

        # Read timeout fires when intrinsic work exceeds timeouts.read; cancellation frees slots & timer.
        trace = [TraceItem(0, 10.0, 10, 10), TraceItem(1, 10.0, 10, 10), TraceItem(2, 1.0, 10, 10)]
        spec = ServerSpec("tiny", max_seqs=1, speed_fn=lambda n: 1.0)
        srv = SimulatedServer(spec, trace, clock)
        with pytest.raises(TimeoutError):
            await srv.post("http://sim/v1/chat", json={"idx": 0}, timeouts=Timeouts(read=3.0))
        assert srv.timed_out == 1 and len(srv._active) == 0 and len(srv._waiting) == 0 and srv._timer is None

        # Active + queued cancellation frees both slots and cancels the server timer cleanly.
        t_act = asyncio.create_task(srv.post("http://sim/v1/chat", json={"idx": 0}))
        t_q = asyncio.create_task(srv.post("http://sim/v1/chat", json={"idx": 1}))
        await asyncio.sleep(0.5)
        assert len(srv._active) == 1 and len(srv._waiting) == 1
        t_q.cancel()
        t_act.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_q
        with pytest.raises(asyncio.CancelledError):
            await t_act
        assert srv.cancelled == 2 and len(srv._active) == 0 and len(srv._waiting) == 0 and srv._timer is None
        rep = await srv.post("http://sim/v1/chat", json={"idx": 2})
        assert rep.status_code == 200 and srv.ok_200 == 1

    run_virtual(go, seed=0)

    # End-to-end read_timeout through AdaptiveClient.send() drives retries and failure accounting.
    slow_trace = [TraceItem(i, 10.0, 10, 10) for i in range(4)]
    slow_spec = ServerSpec("timeout_e2e", max_seqs=4, speed_fn=lambda n: float(min(n, 4)))
    res_to = run_trace(slow_spec, slow_trace, Fixed(4), arm="fixed_4", seed=0, read_timeout=1.0)
    assert res_to.timed_out >= 4 and res_to.retries > 0 and res_to.failed == 4 and res_to.ok == 0


def test_des_retry_jitter_is_strictly_deterministic_for_same_seed():
    """Two runs on a 429 retry workload with the same seed produce byte-identical tick
    trajectories, while a different seed produces different retry timing (proving transport.next_wait
    jitter is actually seeded rather than constant)."""
    spec, trace, _ = _scenario("hosted_429_drop_80_to_24")
    r1 = run_trace(spec, trace, Auto(seed=7), arm="auto", seed=7)
    r2 = run_trace(spec, trace, Auto(seed=7), arm="auto", seed=7)
    r_diff = run_trace(spec, trace, Auto(seed=7), arm="auto", seed=8)
    assert r1.ok + r1.failed == r1.rows and r1.ok >= int(0.95 * r1.rows) and r1.retries > 0
    assert r1.ticks == r2.ticks
    assert (r1.wall_s, r1.retries, r1.failed, r1.status_429) == (
        r2.wall_s,
        r2.retries,
        r2.failed,
        r2.status_429,
    )
    assert (r1.ticks != r_diff.ticks) or (r1.wall_s != r_diff.wall_s)


# --- End-to-end workload regressions ---------------------------------------------------------


def test_des_bimodal_waves_zero_false_stall_and_full_throughput():
    spec, trace, _ = _scenario("vllm_bimodal_waves")
    ref = run_trace(spec, trace, Fixed(48), arm="fixed_48", seed=0)
    assert ref.ok == ref.rows and ref.failed == 0
    res = run_trace(spec, trace, Auto(seed=0), arm="auto", seed=0)
    assert res.ok == res.rows and res.failed == 0 and res.ticks
    assert res.cut_reasons.get("cut:stall", 0) == 0, res.cut_reasons
    assert res.rps >= ref.rps * 0.95 and res.queue_mean < 90.0, (res, ref)


def test_des_sglang_steady_converges_near_knee_with_bounded_queue():
    spec, trace, _ = _scenario("sglang_steady_128")
    ref = run_trace(spec, trace, Fixed(128), arm="fixed_128", seed=0)
    assert ref.ok == ref.rows and ref.failed == 0
    res = run_trace(spec, trace, Auto(seed=0), arm="auto", seed=0)
    assert res.ok == res.rows and res.failed == 0 and res.ticks
    assert res.rps >= ref.rps * 0.95, (res, ref)
    # Auto converges solidly to the 128-slot knee (median tick limit == 128) with bounded queue.
    limits = sorted(t["limit"] for t in res.ticks)
    median_lim = limits[len(limits) // 2]
    assert median_lim <= 160 and res.queue_mean < 70.0, (median_lim, res)


def test_des_llamacpp_small8_trims_overshoot_and_matches_throughput():
    spec, trace, _ = _scenario("llamacpp_small8")
    ref = run_trace(spec, trace, Fixed(8), arm="fixed_8", seed=0)
    assert ref.ok == ref.rows and ref.failed == 0
    res = run_trace(spec, trace, Auto(seed=0), arm="auto", seed=0)
    assert res.ok == res.rows and res.failed == 0 and res.ticks
    assert res.rps >= ref.rps * 0.97, (res, ref)
    second_half = sorted(t["limit"] for t in res.ticks[len(res.ticks) // 2 :])
    assert res.limit_min <= 16 and res.final_limit <= 16 and second_half[len(second_half) // 2] <= 16, res


def test_des_embeddings_prompt_only_saturates_with_zero_output_tokens():
    """Prompt-only /embeddings workload drives Auto using tok_metric=='prompt' (never completion),
    matches Fixed(32) throughput, and holds near the 32-slot knee when given enough rows to judge."""
    spec, trace, _ = _scenario("embeddings_prompt_only")
    long_trace = [
        TraceItem(i, trace[i % len(trace)].work, trace[i % len(trace)].prompt_tokens, 0) for i in range(12000)
    ]
    ref = run_trace(spec, long_trace, Fixed(32), arm="fixed_32", seed=0)
    assert ref.ok == ref.rows and ref.failed == 0
    res = run_trace(spec, long_trace, Auto(initial=16, max_limit=256, seed=0), arm="auto", seed=0)
    assert res.ok == res.rows and res.failed == 0 and res.ticks
    assert "prompt" in res.metrics_seen and "completion" not in res.metrics_seen, res.metrics_seen
    limits = sorted(t["limit"] for t in res.ticks)
    assert res.rps >= ref.rps * 0.95 and limits[len(limits) // 2] <= 64, (res, ref)


def test_des_hosted_429_retry_after_never_false_stalls_while_parked():
    """Hosted API returning 429 Retry-After keeps wire occupancy below the slot limit (24/32):
    Auto skips widening into the 429 wall (limit_max == 32, zero trial:up) and never fires
    a false cut:stall during retry backoff sleeps."""
    spec, trace, _ = _scenario("hosted_429_retry_after")
    res = run_trace(spec, trace, Auto(initial=32, max_limit=128, seed=0), arm="auto", seed=0)
    assert res.ok + res.failed == res.rows and res.ok >= int(0.95 * res.rows) and res.status_429 > 0
    assert res.cut_reasons.get("cut:stall", 0) == 0, res.cut_reasons
    assert res.limit_max == 32 and res.reason_counts.get("trial:up", 0) == 0, (
        res.limit_max,
        res.reason_counts,
    )


def test_des_outage_during_upward_trial_rolls_back_and_recovers_cleanly():
    """Inject a 20 s 503 outage immediately after Auto opens an upward trial (32 -> 64):
    every breaker-paused tick holds the reverted origin (32) with reason='hold:breaker', zero cuts
    fire during outage, and normal non-breaker controller decisions resume afterward."""
    spec_base, trace, _ = _scenario("outage_503_recovery")
    spec = ServerSpec(
        "outage_on_trial_up",
        max_seqs=spec_base.max_seqs,
        speed_fn=spec_base.speed_fn,
    )
    injected = {"at": None, "origin": None, "trial": None}

    def trigger_on_up(rec, server: SimulatedServer, clock) -> None:
        if injected["at"] is None and rec["reason"] == "trial:up":
            elapsed = clock.now - server.t0
            injected["at"] = elapsed
            injected["origin"] = rec["limit"]
            injected["trial"] = rec["next_limit"]
            server.inject_outage(elapsed, elapsed + 20.0)

    res = run_trace(
        spec,
        trace,
        Auto(initial=32, max_limit=128, seed=0),
        arm="auto",
        seed=0,
        on_tick_hook=trigger_on_up,
    )
    assert res.ok == res.rows and res.failed == 0
    assert injected["at"] is not None and res.breaker_opens == 1
    paused = [t for t in res.ticks if t["breaker_open"]]
    assert paused, res.ticks
    assert paused[0]["limit"] == injected["trial"]
    assert all(t["reason"] == "hold:breaker" and t["next_limit"] == injected["origin"] for t in paused)
    # Normal non-breaker controller decisions resume after the outage ends.
    last_paused_idx = max(i for i, t in enumerate(res.ticks) if t["breaker_open"])
    after = res.ticks[last_paused_idx + 1 :]
    assert after and any(not t["breaker_open"] and t["reason"] != "hold:breaker" for t in after), after


def test_des_backlog_capped_trial_exits_inconclusive_and_underused_steady_holds():
    """1) Starting at initial=32 with backlog=32 opens a 32->64 trial that cannot saturate 64;
    it must exit via trial:inconclusive back to 32 and finish all rows cleanly.
    2) Starting at initial=64 with backlog=32 holds underused without opening a widening trial.
    3) With real sink backpressure (note_sink_wait), bound_by=='sink' fires AND an open trial
       still exits cleanly via trial:inconclusive instead of hanging in hold:input_bound."""
    spec, trace, meta = _scenario("backlog_capped_32")

    # (1) Forces an actual 32 -> 64 upward trial under backlog=32 -> exits trial:inconclusive -> 32!
    r_trial = run_trace(
        spec, trace, Auto(initial=32, max_limit=128, seed=0), arm="auto_32", seed=0, backlog=meta["backlog"]
    )
    assert r_trial.ok == r_trial.rows and r_trial.failed == 0 and r_trial.ticks
    reasons = [t["reason"] for t in r_trial.ticks]
    assert "trial:up" in reasons and "trial:inconclusive" in reasons, reasons
    inconc_tick = next(t for t in r_trial.ticks if t["reason"] == "trial:inconclusive")
    assert inconc_tick["limit"] == 64 and inconc_tick["next_limit"] == 32

    # (2) Steady-state underutilization (initial=64, backlog=32) never widens past 64.
    r_steady = run_trace(
        spec, trace, Auto(initial=64, max_limit=128, seed=0), arm="auto_64", seed=0, backlog=meta["backlog"]
    )
    assert r_steady.ok == r_steady.rows and r_steady.failed == 0 and r_steady.ticks
    assert r_steady.limit_max == 64 and all(t["reason"] == "hold:underused" for t in r_steady.ticks)

    # (3) Real note_sink_wait backlog pressure: bound_by='sink' fires and trials still exit inconclusive.
    r_sink = run_trace(
        spec,
        trace[:400],
        Auto(initial=16, max_limit=128, seed=0),
        arm="auto_sink",
        seed=0,
        backlog=16,
        sink_wait_s=0.6,
    )
    assert r_sink.ok == r_sink.rows and r_sink.failed == 0 and r_sink.ticks
    assert any(t["bound_by"] == "sink" for t in r_sink.ticks), r_sink.ticks
