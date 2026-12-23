"""Every tick names what limited it: `source` or `prep` (the client side starving an
under-used window — the only input-bound verdicts), `prep` or `loop` when on-loop work
blocked the loop with a full window, `engine` when the window was full or admission waits
dominated, nothing when the limiter was idle. The run-end advisor turns a run of
client-bound ticks into a hint with what was measured.

Ticks are driven directly (`limiter._tick()`) with the tick clock set by hand."""

import asyncio
import threading
import time
from typing import cast

import pytest
from stub_server import StubLimiter

from saturate import AdaptiveClient, AdaptiveLimiter, Auto, Fixed, Stats, through
from saturate.telemetry import Tick, advise_input, bound_by_counts, tick_record
from saturate.transport import Attempt, Response


def tick(lim: AdaptiveLimiter, dt: float = 1.0) -> Tick:
    """One tick whose wall-clock is `dt` seconds."""
    lim._t_last = time.monotonic() - dt
    asyncio.run(lim._tick())
    return lim.ticks[-1]


@pytest.mark.internals
def test_idle_limiter_with_a_trace_of_source_wait_is_not_input_bound():
    lim = AdaptiveLimiter(window=Fixed(4))
    lim.note_source_wait(1e-6)
    rec = tick(lim)
    assert rec["bound_by"] is None and rec["input_bound"] is False
    assert bound_by_counts(lim.ticks) == {}


@pytest.mark.internals
def test_prep_time_is_measured_and_named_when_the_window_sits_empty():
    lim = AdaptiveLimiter(window=Fixed(8))
    lim.note_prep(0.3)
    lim.note_prep(0.3)
    rec = tick(lim, dt=1.0)
    assert (rec["bound_by"], rec["input_bound"]) == ("prep", True)
    assert (rec["prep_s"], rec["prep_n"], rec["prep_workers"], rec["source_s"]) == (0.6, 2, 0, 0.0)
    assert bound_by_counts(lim.ticks) == {"prep": 1}
    nxt = tick(lim)
    assert (nxt["prep_s"], nxt["prep_n"]) == (0.0, 0)  # the accumulators reset every tick


@pytest.mark.internals
def test_source_wait_names_the_source_when_it_takes_a_quarter_of_the_tick():
    lim = AdaptiveLimiter(window=Fixed(8))
    lim.note_source_wait(0.2)
    assert tick(lim, dt=1.0)["bound_by"] is None  # below the floor: not conclusive
    lim.note_source_wait(0.26)
    lim.note_prep(0.25)
    rec = tick(lim, dt=1.0)
    assert (rec["bound_by"], rec["source_s"], rec["prep_s"]) == ("source", 0.26, 0.25)


@pytest.mark.internals
def test_full_window_or_dominant_admission_wait_names_the_engine():
    lim = AdaptiveLimiter(window=Fixed(2))

    async def full():
        async with lim.slot(), lim.slot():
            lim.note_prep(0.4)  # prep took real time too, but the window is full: the engine is the limit
            lim._t_last -= 1.0
            await lim._tick()
        return lim.ticks[-1]

    rec = asyncio.run(full())
    assert (rec["bound_by"], rec["input_bound"]) == ("engine", False)
    lim._wait["acquire"] = 3.0  # many tasks queued on the window, source and prep negligible
    lim.note_source_wait(0.01)
    assert tick(lim)["bound_by"] == "engine"
    assert bound_by_counts(lim.ticks) == {"engine": 2}


@pytest.mark.internals
def test_on_loop_prep_that_eats_half_the_tick_is_prep_bound_but_not_input_bound():
    """to_request on the event loop blocks it: slots stay held because responses are not
    read, so the window looks full while the engine idles. Loop time names the culprit —
    but the window IS full, so the controller must not read the tick as starved."""
    lim = AdaptiveLimiter(window=Fixed(2))

    async def full():
        async with lim.slot(), lim.slot():
            lim.note_prep(0.55)
            lim._t_last -= 1.0
            await lim._tick()
            lim.prep_workers = 1  # one real thread doing the same work does not block the loop
            lim.note_prep(0.6)
            lim._t_last -= 1.0
            await lim._tick()
            lim.prep_workers = 4
            lim.note_prep(0.55)  # four threads: under a quarter each
            lim._t_last -= 1.0
            await lim._tick()
        return lim.ticks[-3:]

    on_loop, one_thread, four = asyncio.run(full())
    assert (on_loop["bound_by"], on_loop["input_bound"]) == ("prep", False)
    assert (one_thread["bound_by"], one_thread["prep_workers"]) == ("engine", 1)
    assert four["bound_by"] == "engine"


@pytest.mark.internals
def test_blocked_loop_with_a_full_window_reads_loop():
    """A slow parse or a synchronous sink flush blocks the loop exactly like on-loop
    to_request; the tick is late by that much, and the verdict says so."""
    lim = AdaptiveLimiter(window=Fixed(2))

    async def full():
        async with lim.slot(), lim.slot():
            lim._t_last -= 6.0  # a 2 s tick that took 6 s: 4 s of lag
            await lim._tick()
            lim._t_last -= 2.5  # lag 0.5 s of 2.5: under half, the window decides
            await lim._tick()
        return lim.ticks[-2:]

    late, on_time = asyncio.run(full())
    assert (late["bound_by"], late["input_bound"]) == ("loop", False) and late["loop_lag_s"] >= 3.9
    assert on_time["bound_by"] == "engine"

    # Sub-tick parse blocking that finishes before TICK_S still reports loop-bound (dt == TICK_S).
    async def sub_tick_parse():
        lim2 = AdaptiveLimiter(window=Fixed(2))
        async with lim2.slot(), lim2.slot():
            for _ in range(3):
                lim2.note_parse(0.4)  # 1.2 s of on-loop parse inside a 2.0 s tick
            lim2._t_last -= 2.0
            await lim2._tick()
        return lim2.ticks[-1]

    rec = asyncio.run(sub_tick_parse())
    assert (rec["bound_by"], rec["input_bound"]) == ("loop", False)
    assert rec["loop_lag_s"] == pytest.approx(1.2, abs=0.01)


@pytest.mark.internals
def test_full_window_with_backpressure_still_cuts_under_on_loop_prep():
    """The `prep` verdict with a full window is not input-bound evidence: `Auto` must still
    see backpressure and cut, not answer hold:input_bound."""
    lim = AdaptiveLimiter(window=Auto(initial=4))

    async def go():
        async with lim.slot(), lim.slot(), lim.slot(), lim.slot():
            lim.observe(Attempt(ok=True, tokens=10))
            lim._t_last -= 1.0
            await lim._tick()
            lim.observe(Attempt(pressure=True))
            lim.note_prep(0.6)
            lim._t_last -= 1.0
            await lim._tick()
        return lim

    lim = asyncio.run(go())
    rec = lim.ticks[-1]
    assert (rec["bound_by"], rec["input_bound"]) == ("prep", False)
    assert rec["reason"] == "cut:bp" and lim.limit < 4


def test_stats_carry_ticks_per_verdict():
    stats = Stats(bound_by={"engine": 5, "prep": 2})
    assert '"bound_by": {"engine": 5, "prep": 2}' in stats.to_json()
    assert Stats().bound_by == {}
    ticks = [{"bound_by": b} for b in ("engine", None, "prep", "loop", "engine")]
    assert bound_by_counts(ticks) == {"engine": 2, "prep": 1, "loop": 1}


@pytest.mark.internals
def test_tick_record_carries_the_verdict_and_stage_times():
    rec = tick_record(
        1.0,
        8,
        2,
        0,
        3,
        True,
        10.0,
        "hold",
        bound_by="prep",
        source_s=0.0123456,
        prep_s=0.5,
        prep_n=7,
        prep_workers=2,
        loop_lag_s=0.25,
    )
    assert (rec["bound_by"], rec["source_s"], rec["prep_s"]) == ("prep", 0.012, 0.5)
    assert (rec["prep_n"], rec["prep_workers"], rec["loop_lag_s"]) == (7, 2, 0.25)
    rec = tick_record(1.0, 8, 2, 0, 3, False, 10.0, "hold")
    assert (rec["bound_by"], rec["source_s"], rec["prep_s"], rec["prep_n"]) == (None, 0.0, 0.0, 0)


def ticks(verdict, n, stage_s=0.0, ok=0, bp=0, prep_n=0, t0=0.0, lag=0.0):
    return [
        {
            "t": t0 + 2.0 * (i + 1),
            "bound_by": verdict,
            "ok": ok,
            "bp": bp,
            "prep_n": prep_n,
            "prep_s": stage_s if verdict == "prep" else 0.0,
            "source_s": stage_s if verdict == "source" else 0.0,
            "sink_s": stage_s if verdict == "sink" else 0.0,
            "loop_lag_s": lag,
        }
        for i in range(n)
    ]


def test_advisor_quotes_prep_cost_per_measured_call_not_per_success():
    # 4 prep ticks of 1 s over 20 calls each (50 ms/call); the poison rows never count as ok
    run = ticks("prep", 4, 1.0, ok=2, bp=0, prep_n=20) + ticks("engine", 6, ok=20)
    (hint,) = advise_input(run)
    assert hint == (
        "PREP-BOUND: to_request took 50 ms/row on average; if it releases the GIL (Pillow, "
        "ffmpeg, I/O) set pump(prepare_workers=4), otherwise prepare rows ahead of the pump "
        "with prepare_ahead(rows, fn, executor=ProcessPoolExecutor())"
    )
    (hint,) = advise_input(run, prepare_workers=4)
    assert hint == (
        "PREP-BOUND: prep is still the bottleneck at 4 workers (50 ms/row): raise "
        "prepare_workers, or move the work to prepare_ahead with a process pool"
    )
    assert advise_input(ticks("prep", 2, 1.0, prep_n=5) + ticks("engine", 8, ok=20)) == []  # 20% < 30%
    assert advise_input(ticks("prep", 2, 1.0, prep_n=5)) == []  # under three ticks: too short to diagnose


def test_advisor_names_the_source_and_a_blocked_loop():
    (hint,) = advise_input(ticks("source", 3, 0.6, ok=2, bp=1) + ticks(None, 7))
    assert hint == (
        "SOURCE-BOUND: the source took 200 ms/row; prefetch it (prepare_ahead / "
        "bucket_rows(prefetch=)), select fewer columns, or shard the input"
    )
    run = ticks("loop", 4, lag=1.5) + ticks("engine", 4, t0=8.0)  # 6 s of lag over a 16 s run
    (hint,) = advise_input(run)
    assert hint == (
        "LOOP-BOUND: the event loop was blocked 38% of the run (parse, and any "
        "to_request share under the prep threshold); keep parse cheap and move "
        "to_request work off the loop"
    )


def test_advisor_skips_source_and_prep_hints_on_tiny_smoke_runs():
    """A 3-row smoke dominated by dataset/model startup must not emit SOURCE-BOUND or PREP-BOUND
    hints; once at least MIN_INPUT_ADVICE_ROWS rows/calls are measured over >= 3 ticks, the hints
    fire."""
    from saturate.telemetry import MIN_INPUT_ADVICE_ROWS

    # 3 ticks, 1 row/call per tick -> below row floor: no advice
    assert advise_input(ticks("source", 3, 1.8, ok=1)) == []
    assert advise_input(ticks("prep", 3, 1.0, ok=1, prep_n=1)) == []
    # Just below row floor (7 rows/calls) -> still suppressed
    assert advise_input(ticks("source", 7, 0.5, ok=1)) == []
    assert advise_input(ticks("prep", 7, 0.5, prep_n=1)) == []
    # Enough rows/calls, but under 3 ticks -> suppressed by tick floor
    assert advise_input(ticks("source", 2, 0.5, ok=MIN_INPUT_ADVICE_ROWS)) == []
    assert advise_input(ticks("prep", 2, 0.5, prep_n=MIN_INPUT_ADVICE_ROWS)) == []
    # Exactly at both floors (8 rows/calls across 4 ticks) -> fires with expected prefix
    (src_hint,) = advise_input(ticks("source", 4, 0.5, ok=2))
    assert src_hint.startswith("SOURCE-BOUND:")
    (prep_hint,) = advise_input(ticks("prep", 4, 0.5, prep_n=2))
    assert prep_hint.startswith("PREP-BOUND:")
    # Above floor (9 rows/calls) -> also fires
    assert advise_input(ticks("source", 3, 0.5, ok=3))[0].startswith("SOURCE-BOUND:")
    assert advise_input(ticks("prep", 3, 0.5, prep_n=3))[0].startswith("PREP-BOUND:")
    # LOOP-BOUND does not require completed rows
    (loop_hint,) = advise_input(ticks("loop", 4, lag=1.5))
    assert loop_hint.startswith("LOOP-BOUND:")


def test_advisor_names_a_slow_sink():
    run = ticks("sink", 4, stage_s=1.5) + ticks("engine", 4, t0=8.0)  # 6 s of sink wait over a 16 s run
    (hint,) = advise_input(run)
    assert hint == (
        "SINK-BOUND: admission stalled on the backlog/writer for 38% of the run; "
        "raise backlog= (if set small) or sink flush_every/flush_bytes, "
        "or write to a bucket (hf://buckets/...) or local disk instead of a dataset repo"
    )
    assert advise_input(ticks("sink", 2, stage_s=1.5) + ticks("engine", 8, t0=4.0)) == []  # 20% < 30%
    assert advise_input(ticks("sink", 2, stage_s=1.5)) == []  # under three ticks: too short to diagnose
    # Exactly at the 30% threshold (3 of 10 ticks), with no completed rows required
    (boundary_hint,) = advise_input(ticks("sink", 3, stage_s=1.0) + ticks("engine", 7, t0=6.0))
    assert boundary_hint.startswith("SINK-BOUND:")


class _EchoClient:
    def __init__(self, limiter):
        self.limiter = limiter

    async def send(self, request, route="/chat/completions", on_admit=None):
        if on_admit is not None:
            on_admit()
        return Response(body={"req": request}, headers={}, status_code=200), None


@pytest.mark.internals
def test_prepare_workers_run_to_request_in_threads_and_errors_stay_row_errors():
    main = threading.get_ident()
    seen_threads = set()

    def to_request(row):
        seen_threads.add(threading.get_ident())
        if row["n"] == 3:
            raise ValueError("bad row")
        return {"n": row["n"]}

    async def go():
        client = _EchoClient(StubLimiter())
        rows = iter([(str(i), {"n": i}) for i in range(8)])
        # _EchoClient stands in for AdaptiveClient with the `limiter` and `post` through() uses
        async with through(
            cast(AdaptiveClient, client), rows, to_request, lambda r, b: b["req"], prepare_workers=2
        ) as results:
            done = [d async for d in results]
        return client, done

    client, done = asyncio.run(go())
    assert main not in seen_threads and seen_threads  # prepared off the loop
    assert client.limiter.prep_workers == 2
    assert len(client.limiter.preps) == 7 and all(s >= 0 for s in client.limiter.preps)  # raise: unmeasured
    by_id = {d.id: d for d in done}
    assert by_id["3"].out is None and by_id["3"].error == "client: ValueError: bad row"
    assert {d.out["n"] for d in done if d.out} == {0, 1, 2, 4, 5, 6, 7}


def test_advise_input_uses_source_n_when_present_and_falls_back_otherwise():
    """source_n (actual rows yielded by the source) is used as the SOURCE-BOUND denominator
    when present, distinct from ok + bp; legacy tick dicts without source_n still fall back,
    and mixed-version telemetry applies the fallback per record."""
    ticks_with_n = [
        {"bound_by": "source", "source_s": 0.5, "source_n": 10, "ok": 2, "bp": 0} for _ in range(4)
    ]
    hints = advise_input(ticks_with_n)
    # 2.0 s / 40 source rows = 50 ms/row (exact phrase; rejects wrong 250 ms/row!)
    assert len(hints) == 1 and "the source took 50 ms/row;" in hints[0], hints

    # ok + bp = 4 (< MIN_INPUT_ADVICE_ROWS=8), but source_n = 20 (>= 8) -> hint STILL fires!
    low_ok_high_src = [
        {"bound_by": "source", "source_s": 0.5, "source_n": 5, "ok": 1, "bp": 0} for _ in range(4)
    ]
    hints2 = advise_input(low_ok_high_src)
    assert len(hints2) == 1 and "the source took 100 ms/row;" in hints2[0], hints2

    # Mixed-version telemetry: 2 new records (source_n=5) + 2 legacy records (ok=5) -> 20 rows, 100 ms/row.
    mixed = [
        {"bound_by": "source", "source_s": 0.5, "source_n": 5, "ok": 1, "bp": 0},
        {"bound_by": "source", "source_s": 0.5, "source_n": 5, "ok": 1, "bp": 0},
        {"bound_by": "source", "source_s": 0.5, "ok": 5, "bp": 0},
        {"bound_by": "source", "source_s": 0.5, "ok": 5, "bp": 0},
    ]
    hints_mix = advise_input(mixed)
    assert len(hints_mix) == 1 and "the source took 100 ms/row;" in hints_mix[0], hints_mix

    legacy_ticks = [{"bound_by": "source", "source_s": 0.5, "ok": 4, "bp": 0} for _ in range(4)]
    legacy_hints = advise_input(legacy_ticks)
    assert len(legacy_hints) == 1 and "the source took 125 ms/row;" in legacy_hints[0], legacy_hints
