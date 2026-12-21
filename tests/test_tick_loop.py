"""The tick loop feeds the controller honest observations and records why the
window moved: zero delivered tokens is a reading, not a missing signal; every
tick carries the controller's reason and the observed request latency.

Ticks are driven directly (`limiter._tick()`), never by the clock."""

import asyncio
from typing import cast

import pytest

from saturate import AdaptiveLimiter, Auto, Fixed, Stats
from saturate.controller import Obs
from saturate.telemetry import cut_reasons
from saturate.transport import Attempt


class Recorder:
    """A controller that keeps every observation it was handed and names each tick. It has the
    `initial`, `decide` and `last_reason` the limiter uses, so the tests cast it to Fixed."""

    initial = 1

    def __init__(self):
        self.seen: list[Obs] = []
        self.last_reason = "hold"

    def decide(self, obs, limit):
        self.seen.append(obs)
        self.last_reason = f"tick:{len(self.seen)}"
        return limit


def run(coro):
    return asyncio.run(coro)


@pytest.mark.internals
def test_zero_tokens_with_requests_in_flight_is_a_reading():
    ctrl = Recorder()

    async def go():
        lim = AdaptiveLimiter(window=cast(Fixed, ctrl))
        await lim._tick()  # idle: nothing in flight, nothing observable
        async with lim.slot():
            lim.observe(Attempt(ok=True, tokens=100))
            await lim._tick()  # tokens delivered this tick
            await lim._tick()  # a request sits in flight delivering nothing
        await lim._tick()
        return lim

    lim = run(go())
    idle, delivered, stalled = ctrl.seen[0], ctrl.seen[1], ctrl.seen[2]
    assert idle.tok_s is None and idle.inflight == 0
    assert delivered.tok_s is not None and delivered.tok_s > 0 and delivered.successes == 1
    assert stalled.tok_s == 0.0 and stalled.inflight == 1 and stalled.successes == 0
    assert [t["reason"] for t in lim.ticks] == ["tick:1", "tick:2", "tick:3", "tick:4"]


@pytest.mark.internals
def test_endpoint_without_token_usage_has_no_throughput_signal():
    """Completions that never report tokens leave tok_s None: the controller
    falls back to queue gauges rather than reading a permanent plateau."""
    ctrl = Recorder()

    async def go():
        lim = AdaptiveLimiter(window=cast(Fixed, ctrl))
        async with lim.slot():
            lim.observe(Attempt(ok=True, tokens=0))
            await lim._tick()
            await lim._tick()

    run(go())
    assert [o.tok_s for o in ctrl.seen] == [None, None]


@pytest.mark.internals
def test_tick_carries_request_latency_and_the_oldest_inflight_age():
    """Latency is the p50 of successful attempts reported by the transport (or
    observe()); the oldest in-flight age comes from slot admission times."""
    ctrl = Recorder()

    async def go():
        lim = AdaptiveLimiter(window=Auto(initial=4))
        lim.controller = cast(Fixed, ctrl)
        await lim._tick()
        assert ctrl.seen[-1].latency_s is None and ctrl.seen[-1].oldest_s is None
        async with lim.slot():
            lim.observe(Attempt(ok=True, tokens=10, latency_s=0.25))
        async with lim.slot():
            lim.observe(Attempt(ok=True, latency_s=0.75))  # what call_endpoint reports on a 200
            await lim._tick()
        return lim

    lim = run(go())
    obs = ctrl.seen[-1]
    assert obs.latency_s == 0.5  # median of the two attempts
    assert obs.oldest_s is not None and obs.oldest_s >= 0.0
    assert obs.tick_s is not None and obs.tick_s > 0
    assert lim.ticks[-1]["latency_s"] == 0.5 and lim._counts.latencies == []
    assert lim.oldest_s is None  # released


@pytest.mark.internals
def test_slot_exit_always_releases():
    """A second exit (or a lost admission record) must never leak an in-flight count."""

    async def go():
        lim = AdaptiveLimiter(window=Fixed(2))
        slot = lim.slot()
        await slot.__aenter__()
        lim._admitted.clear()
        await slot.__aexit__(None, None, None)
        return lim.inflight

    assert run(go()) == 0


@pytest.mark.internals
def test_fixed_controller_ticks_carry_hold():
    async def go():
        lim = AdaptiveLimiter(window=Fixed(2))
        await lim._tick()
        await lim._tick()
        return lim

    lim = run(go())
    assert {t["reason"] for t in lim.ticks} == {"hold"}


def test_cut_reasons_counted_into_stats():
    ticks = [{"reason": r} for r in ("hold", "cut:bp", "hold:cooldown", "cut:bp", "cut:stall", "grow")]
    assert cut_reasons(ticks) == {"cut:bp": 2, "cut:stall": 1}
    assert cut_reasons([]) == {}
    stats = Stats(cut_reasons=cut_reasons(ticks))
    assert '"cut_reasons": {"cut:bp": 2, "cut:stall": 1}' in stats.to_json()


@pytest.mark.internals
def test_observations_reset_atomically_each_tick():
    """Observed backpressure, successes, and retries land on the next tick and reset cleanly."""
    ctrl = Recorder()

    async def go():
        lim = AdaptiveLimiter(window=Auto(initial=4))
        lim.controller = cast(Fixed, ctrl)
        lim.observe(Attempt(pressure=True))
        lim.observe(Attempt(ok=True, tokens=5))
        lim.observe(Attempt(retry=True))
        await lim._tick()
        await lim._tick()
        return lim

    lim = run(go())
    assert (ctrl.seen[0].backpressure, ctrl.seen[0].successes) == (1, 1)
    assert lim.ticks[0]["retries"] == 1
    assert (ctrl.seen[1].backpressure, ctrl.seen[1].successes) == (0, 0)
    assert lim.ticks[1]["retries"] == 0


@pytest.mark.internals
def test_limiter_separates_completion_and_prompt_token_metrics_and_tracks_peak_clean_p90():
    """Chat completions track completion_tokens/s, embeddings/decisions track prompt_tokens/s,
    heterogeneous ticks fall back to 'rows' (never fabricating 0.0 completion tok/s), tokenless
    ticks emit Tick['tok_s'] == None, peak_active survives bursts that finish before the tick,
    clean_successes excludes retried completions, and p90 reflects bimodal latency."""
    ctrl = Recorder()

    async def go():
        lim = AdaptiveLimiter(window=cast(Fixed, ctrl), _track_active=True)
        async with lim.slot():
            # 1. Chat: prompt=1000, completion=10 -> controller sees exact completion numerator (10)
            lim.observe(Attempt(ok=True, tokens=1010, prompt_tokens=1000, completion_tokens=10))
            lim._t_last -= 1.0
            await lim._tick()
            # 2. Embeddings / Decisions: prompt=500, completion=0 -> exact prompt numerator (500)
            lim.observe(Attempt(ok=True, tokens=500, prompt_tokens=500, completion_tokens=0))
            lim._t_last -= 1.0
            await lim._tick()
            # 3a. Parked tick (inflight=1, active=0, successes=0) under _track_active=True must
            #     emit tok_s=None / tok_metric='rows' instead of fabricating 0.0 prompt tok/s.
            await lim._tick()
            # 3b. Active on-wire tick (active=1, successes=0) preserves prompt metric (tok_s == 0.0).
            with lim._active_attempt():
                await lim._tick()
            # 4. Heterogeneous tick (1 completion-only + 1 prompt-only) -> falls back to 'rows', None
            lim.observe(Attempt(ok=True, tokens=20, prompt_tokens=0, completion_tokens=20))
            lim.observe(Attempt(ok=True, tokens=500, prompt_tokens=500, completion_tokens=0))
            await lim._tick()
            # 5. Tokenless audio/image -> rows metric and Tick['tok_s'] is None
            lim.observe(Attempt(ok=True, tokens=0, tokens_reported=False))
            await lim._tick()
            # 6. Burst peak_active=3 that finishes before tick, mixed clean/retried, bimodal p90
            with lim._active_attempt(), lim._active_attempt(), lim._active_attempt():
                pass
            assert lim.active == 0  # all 3 finished before tick!
            for _ in range(8):
                lim.observe(Attempt(ok=True, latency_s=1.0, retried=False))
            for _ in range(2):
                lim.observe(Attempt(ok=True, latency_s=20.0, retried=True))
            lim.note_source_wait(0.01)
            lim.note_source_wait(0.02)
            await lim._tick()
            # 7. Next tick resets peak_active, clean_successes, source_n cleanly
            await lim._tick()
        return lim

    lim = run(go())
    o_chat, o_embed, o_parked, o_slow, o_mix, o_audio, o_burst, o_reset = ctrl.seen
    assert o_chat.tok_metric == "completion" and o_chat.tok_s is not None and o_chat.tick_s is not None
    assert o_chat.tok_s * o_chat.tick_s == pytest.approx(10.0, rel=1e-3)
    assert lim.ticks[0]["tok_s"] is not None
    assert lim.ticks[0]["tok_s"] * lim.ticks[0]["dt_s"] == pytest.approx(1010.0, rel=0.05)

    assert o_embed.tok_metric == "prompt" and o_embed.tok_s is not None and o_embed.tick_s is not None
    assert o_embed.tok_s * o_embed.tick_s == pytest.approx(500.0, rel=1e-3)

    assert o_parked.active == 0 and o_parked.tok_metric == "rows" and o_parked.tok_s is None
    assert o_slow.active == 1 and o_slow.tok_metric == "prompt" and o_slow.tok_s == 0.0
    assert o_mix.tok_metric == "rows" and o_mix.tok_s is None
    assert o_audio.tok_metric == "rows" and o_audio.tok_s is None and lim.ticks[5]["tok_s"] is None

    assert (o_burst.active, o_burst.peak_active) == (0, 3)
    assert (o_burst.successes, o_burst.clean_successes) == (10, 8)
    assert o_burst.latency_s == pytest.approx(1.0) and o_burst.latency_p90_s == pytest.approx(20.0)
    assert lim.ticks[6]["source_n"] == 2 and lim.ticks[6]["active"] == 0
    assert (o_reset.peak_active, o_reset.clean_successes, lim.ticks[7]["source_n"]) == (0, 0, 0)
