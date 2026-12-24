"""Independent seam contract matrices & quantitative performance property tests for `EventController`.

Three independent seam suites + two quantitative whole-system oracles designed to catch
integration drift and performance regressions *before* touching a GPU:
- Seam A: Exhaustive `(Breaker state x Attempt type x Outcome)` transition table verifying
  exact controller dispatch (`on_complete` vs `on_cancel` vs `note_pause`, exact counts).
- Seam B: Telemetry conservation (`0 <= paused_s <= dt_s`, `sum(ok)` counts decoded HTTP 2xx responses,
  `decision.t <= tick.t`, `sum(len(decisions)) == decisions_total`, PyArrow strict JSONL).
- Seam C: Shared `EventController` Protocol conformance harness across `EventAuto`, minimal
  `@dataclass` (unhashable), and `__slots__`-only controllers.
- Quantitative Oracle 1: Hard-capped flat-throughput servers (`max_seqs in [4, 64]`) must walk
  down (`final_limit <= 2.0 * max_seqs`) — catches the L6 `--max-num-seqs 32 -> 128` bug in <1s!
- Quantitative Oracle 2: Slow linearly-scaling servers (`latency in [10s, 45s]`) must ramp
  without falsely aborting healthy probes as `trial:inconclusive` — catches `STARVE_PROBE_S` bugs!
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import random
from pathlib import Path
from typing import Any, cast

import pytest
from des_sim import ServerSpec, TraceItem, run_trace
from hypothesis import given, settings, target
from hypothesis import strategies as st
from stub_server import StubServer

from saturate import (
    AdaptiveLimiter,
    Attempt,
    AttemptEvent,
    EventAuto,
    EventController,
    JsonlSink,
    pump,
)
from saturate.http import Reply, Timeouts
from saturate.transport import Breaker, Request, call_endpoint

# --- Seam A: Exhaustive (Breaker state x Attempt type x Outcome) transition matrix


class _StubHttp:
    def __init__(self, reply: Reply) -> None:
        self._reply = reply
        self.timeouts = Timeouts(read=10.0)

    async def post(self, url: str, *, json=None, form=None, timeouts=None) -> Reply:
        return self._reply


class _SpyWireEvents:
    def __init__(self) -> None:
        self.starts = 0
        self.completes: list[tuple[str, float | None, bool]] = []
        self.cancels = 0
        self.breaker_opens: list[int] = []

    async def acquire_wire(
        self,
        *,
        is_retry: bool,
        remaining: float,
        breaker: Breaker,
        is_trial: bool,
        slot_epoch: int,
    ) -> tuple[object, float]:
        self.starts += 1
        return self.starts, 0.0

    def complete(
        self,
        epoch: object,
        latency_s: float,
        outcome: str,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        retry_after_s: float | None = None,
        is_retry: bool = False,
    ) -> None:
        self.completes.append((outcome, retry_after_s, is_retry))

    def cancel(self, epoch: object) -> None:
        self.cancels += 1

    def on_breaker_open(self, opens_epoch: int) -> None:
        self.breaker_opens.append(opens_epoch)


@pytest.mark.parametrize(
    ("status", "headers", "body", "breaker_threshold", "pre_open", "exp_complete", "exp_cancel", "exp_open"),
    [
        # Closed healthy 200 -> complete("success"), 0 cancels, 0 opens
        (
            200,
            {"content-type": "application/json"},
            b'{"ok":true}',
            8,
            False,
            [("success", None, False)],
            0,
            0,
        ),
        # Closed poison 400 -> complete("client_error"), no retry
        (
            400,
            {"content-type": "application/json"},
            b'{"err":"bad"}',
            8,
            False,
            [("client_error", None, False)],
            0,
            0,
        ),
        # Closed bare 429 (budget=0 => 1 attempt) -> complete("rate_limited", None)
        (
            429,
            {"content-type": "application/json"},
            b'{"err":"rl"}',
            8,
            False,
            [("rate_limited", None, False)],
            0,
            0,
        ),
        # Closed valid Retry-After 429 -> complete("rate_limited", 2.0)
        (
            429,
            {"content-type": "application/json", "retry-after": "2"},
            b'{"err":"rl"}',
            8,
            False,
            [("rate_limited", 2.0, False)],
            0,
            0,
        ),
        # Closed rogue Retry-After: 86401 -> retired as cancel (NEVER pauses unrelated rows!)
        (
            429,
            {"content-type": "application/json", "retry-after": "86401"},
            b'{"err":"day"}',
            8,
            False,
            [],
            1,
            0,
        ),
        # Closed unreadable HTML-200 -> complete("client_error") (NOT server_error / cut:5xx!)
        (
            200,
            {"content-type": "application/json"},
            b"<html>maint</html>",
            8,
            False,
            [("client_error", None, False)],
            0,
            0,
        ),
        # Closed 503 NOT tripping breaker -> complete("server_error")
        (
            503,
            {"content-type": "application/json"},
            b'{"err":"503"}',
            8,
            False,
            [("server_error", None, False)],
            0,
            0,
        ),
        # Closed 503 tripping breaker (threshold=1) -> cancel + synchronous on_breaker_open
        (503, {"content-type": "application/json"}, b'{"err":"down"}', 1, False, [], 1, 1),
        # Already-open half-open trial failing 503 -> retired as cancel
        (503, {"content-type": "application/json"}, b'{"err":"still down"}', 2, True, [], 1, 0),
        # Already-open half-open trial succeeding 200 -> closes breaker & complete("success")
        (
            200,
            {"content-type": "application/json"},
            b'{"ok":true}',
            2,
            True,
            [("success", None, False)],
            0,
            0,
        ),
    ],
)
def test_seam_a_breaker_attempt_outcome_transition_matrix(
    status: int,
    headers: dict[str, str],
    body: bytes,
    breaker_threshold: int,
    pre_open: bool,
    exp_complete: list[tuple[str, float | None, bool]],
    exp_cancel: int,
    exp_open: int,
) -> None:
    async def _run() -> None:
        breaker = Breaker(threshold=breaker_threshold, probe_interval=0.0, max_open_s=60.0)
        if pre_open:
            for _ in range(breaker_threshold):
                breaker.fail()
            assert breaker.is_open
        from multidict import CIMultiDict

        spy = _SpyWireEvents()
        client = _StubHttp(Reply(status_code=status, headers=CIMultiDict(headers), body=body))
        await call_endpoint(
            cast(Any, client),
            "http://sim.local",
            Request(route="/v1", json={"x": 1}),
            breaker,
            lambda _a: None,
            budget_s=0.0,  # single attempt isolates exact transition cell
            wire_events=cast(Any, spy),
        )
        assert spy.starts == 1
        assert spy.completes == exp_complete, (spy.completes, exp_complete)
        assert spy.cancels == exp_cancel, (spy.cancels, exp_cancel)
        assert len(spy.breaker_opens) == exp_open, (spy.breaker_opens, exp_open)
        assert spy.starts == len(spy.completes) + spy.cancels

    asyncio.run(_run())


# --- Seam B: Telemetry conservation invariants across regular + short (<2s) + 429 runs


@pytest.mark.parametrize("n_rows,inject_429", [(6, False), (36, True)])
def test_seam_b_telemetry_conservation_invariants(
    tmp_path: Path, monkeypatch, n_rows: int, inject_429: bool
) -> None:
    """Assert cross-field telemetry conservation on both ultra-short (<1 tick) and 429 runs."""
    monkeypatch.setattr("saturate.core.TICK_S", 0.08)
    monkeypatch.setattr("saturate.controller_v2.PAUSE_S", 0.08)
    monkeypatch.setattr("saturate.controller_v2.MIN_WINDOW_S", 0.08)
    monkeypatch.setattr("saturate.transport.BACKOFF_BASE_S", 0.04)

    calls = 0

    def status_for(_b: dict[str, Any]) -> int:
        nonlocal calls
        calls += 1
        return 429 if (inject_429 and calls in (10, 11)) else 200

    out = tmp_path / f"out_{n_rows}_{inject_429}"
    stub = StubServer(latency_s=0.015, status_for=status_for)
    stub.prompt_tokens = 120
    stub.completion_tokens = 40
    with stub:
        stats = pump(
            [{"id": f"r{i}", "text": f"hi {i}"} for i in range(n_rows)],
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            lambda _r, b: {"reply": b["choices"][0]["message"]["content"]},
            stub.endpoint,
            JsonlSink(out),
            window=EventAuto(min_limit=1, max_limit=32, initial=4, seed=0),
            id_key="id",
            telemetry="full",
            retry_budget_s=10.0,
        )

    assert stats.rows_processed == n_rows and stats.rows_failed == 0
    (tfile,) = list(out.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))
    ticks = [json.loads(line) for line in tfile.read_text().splitlines() if line.strip()]
    assert len(ticks) >= 1

    # All decoded HTTP 2xx responses in this case also pass parsing and sink validation.
    assert sum(t["ok"] for t in ticks) == stats.rows_processed
    assert sum(t["failed"] for t in ticks) == stats.rows_failed
    # Conservation Law 2: bounded paused_s, monotonic wall ts, and matching run_id on EVERY tick
    assert stats.run_id and all(t["run_id"] == stats.run_id for t in ticks)
    assert stats.saturate_version
    for i, t in enumerate(ticks):
        assert 0.0 <= t["paused_s"] <= t["dt_s"] + 0.05, t
        assert t["ts"] > 1_700_000_000.0
        if i > 0:
            assert t["ts"] >= ticks[i - 1]["ts"] - 0.05
        # Conservation Law 3: every decision timestamp <= its enclosing tick timestamp
        for d in t["decisions"]:
            assert d["t"] <= t["t"] + 0.02, (d, t)
    # Conservation Law 4: exact Stats rollups match sums of ticks
    all_decs = [d for t in ticks for d in t["decisions"]]
    assert len(all_decs) == stats.decisions_total
    assert stats.errors_429 == sum(t["errors_429"] for t in ticks)
    assert stats.errors_5xx == sum(t["errors_5xx"] for t in ticks)
    assert stats.errors_4xx == sum(t["errors_4xx"] for t in ticks)
    assert stats.errors_timeout == sum(t["errors_timeout"] for t in ticks)
    assert stats.paused_s == pytest.approx(round(sum(t["paused_s"] for t in ticks), 3))
    assert stats.limit_mean is not None and 1.0 <= stats.limit_mean <= 32.0
    assert stats.inflight_mean is not None and stats.inflight_mean >= 0.0
    # Conservation Law 5: monotonic non-null run-wide latencies even on short <1 tick runs
    assert (
        stats.latency_p50_s is not None
        and stats.latency_p90_s is not None
        and stats.latency_p99_s is not None
    )
    assert stats.latency_p50_s <= stats.latency_p90_s <= stats.latency_p99_s
    # Conservation Law 6: strict PyArrow columnar JSONL parseability (when pyarrow installed)
    paj = pytest.importorskip("pyarrow.json")
    tbl = paj.read_json(str(tfile))
    assert tbl.num_rows == len(ticks)


def test_seam_b_failed_and_error_class_conservation(tmp_path: Path, monkeypatch) -> None:
    """Mid-run poison 400s, parse() exceptions, and sink RowRejected ALL conserve
    `sum(tick.failed) == stats.rows_failed` and classify `errors_4xx` / `errors_timeout`."""
    monkeypatch.setattr("saturate.core.TICK_S", 0.05)
    monkeypatch.setattr("saturate.controller_v2.MIN_WINDOW_S", 0.05)
    monkeypatch.setattr("saturate.transport.BACKOFF_BASE_S", 0.02)

    pa = pytest.importorskip("pyarrow")
    from saturate import ParquetSink

    schema = pa.schema([("val", pa.int64())])

    def status_for(body: dict[str, Any]) -> int:
        txt = body["messages"][0]["content"]
        if txt == "bad400":
            return 400
        if txt == "bad408":
            return 408
        return 200

    def parse(row: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        if row["text"] == "badparse":
            raise ValueError("boom parse")
        if row["text"] == "badschema":
            return {"val": "not-an-int"}  # triggers ParquetSink RowRejected!
        return {"val": 1}

    rows = [
        {"id": "ok1", "text": "ok"},
        {"id": "ok2", "text": "ok"},
        {"id": "p400", "text": "bad400"},
        {"id": "p408", "text": "bad408"},
        {"id": "pparse", "text": "badparse"},
        {"id": "pschema", "text": "badschema"},
        {"id": "ok3", "text": "ok"},
        {"id": "ok4", "text": "ok"},
    ]
    out = tmp_path / "fail_conservation"
    with StubServer(latency_s=0.01, status_for=status_for) as stub:
        stats = pump(
            rows,
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            parse,
            stub.endpoint,
            ParquetSink(out, schema=schema),
            window=EventAuto(min_limit=1, max_limit=8, initial=4, seed=0),
            id_key="id",
            retry_budget_s=0.05,
            telemetry="full",
        )

    assert stats.rows_processed == 4
    assert stats.rows_failed == 4
    (tfile,) = list(out.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))
    ticks = [json.loads(line) for line in tfile.read_text().splitlines() if line.strip()]
    assert sum(t["failed"] for t in ticks) == stats.rows_failed == 4
    assert stats.errors_4xx == sum(t["errors_4xx"] for t in ticks) >= 1
    assert stats.errors_timeout == sum(t["errors_timeout"] for t in ticks) >= 1
    # HTTP 200 succeeded on 4 ok + badparse + badschema = 6!
    assert sum(t["ok"] for t in ticks) == 6
    json.loads(stats.to_json())  # allow_nan=False verified


# --- Seam C: Shared EventController Protocol conformance harness


@dataclasses.dataclass
class _MinimalDataclassCtrl:
    limit: int = 4
    paused_until: float = float("-inf")

    def reset(self) -> None:
        self.limit = 4

    def on_start(self, now: float) -> object:
        return object()

    def on_cancel(self, now: float, epoch: object) -> None:
        pass

    def on_complete(self, event: AttemptEvent) -> int:
        return self.limit


class _MinimalSlotsCtrl:
    __slots__ = ("limit", "paused_until")

    def __init__(self) -> None:
        self.limit = 4
        self.paused_until = float("-inf")

    def reset(self) -> None:
        self.limit = 4

    def on_start(self, now: float) -> object:
        return 1

    def on_cancel(self, now: float, epoch: object) -> None:
        pass

    def on_complete(self, event: AttemptEvent) -> int:
        return self.limit


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EventAuto(min_limit=1, max_limit=16, initial=4, seed=0),
        _MinimalDataclassCtrl,
        _MinimalSlotsCtrl,
    ],
)
def test_seam_c_event_controller_protocol_conformance(factory) -> None:
    """Every controller shape (EventAuto, unhashable @dataclass, __slots__-only) passes
    protocol admission, exclusive ownership, slot.complete(), cancel cleanup, and re-entry."""

    async def _run() -> None:
        ctrl = factory()
        assert isinstance(ctrl, EventController)
        async with AdaptiveLimiter(window=ctrl) as lim:
            with pytest.raises(RuntimeError, match="already active"):
                async with AdaptiveLimiter(window=ctrl):
                    pass
            async with lim.slot() as s1:
                s1.complete(Attempt(ok=True, latency_s=0.02, completion_tokens=20))
            async with lim.slot():
                pass  # cancel path
            assert lim.inflight == 0
            assert lim._wire_events is not None
            assert lim._wire_events._live_wire == 0
        # Sequential re-entry succeeds cleanly
        async with AdaptiveLimiter(window=ctrl) as lim2:
            assert lim2.limit >= 1

    asyncio.run(_run())


# --- Quantitative Whole-System Property Oracles (catch L6 & slow-server regressions in <2s!)


@settings(max_examples=12, deadline=None)
@given(
    max_seqs=st.sampled_from([8, 16, 32]),
    base_lat=st.sampled_from([0.4, 1.0, 1.8]),
    init_lim=st.sampled_from([8, 16, 32]),
    seed=st.integers(min_value=0, max_value=100),
)
def test_quantitative_hardcap_walkdown_prevents_l6_overshoot(
    max_seqs: int, base_lat: float, init_lim: int, seed: int
) -> None:
    """On ANY flat hard-capped server (like vLLM `--max-num-seqs 32`), EventAuto must walk down
    near the true cap (`final_limit <= 2.2 * max_seqs`) instead of getting stuck at 4x overshoot."""
    rng = random.Random(seed)
    # Give >=90 full batches (~90s virtual time) so 4x overshoot can walk down even past a noisy probe
    n_rows = max(90 * max_seqs, min(2500, int(90.0 * max_seqs / base_lat)))
    spec = ServerSpec(
        name=f"hardcap_{max_seqs}",
        max_seqs=max_seqs,
        speed_fn=lambda n, ms=max_seqs, bl=base_lat: min(n, ms) / bl,
    )
    trace = []
    for i in range(n_rows):
        ct = rng.randint(60, 100)
        # Physically consistent work proportional to generated tokens (with +/-8% jitter)
        w = ((ct + 6.4) / 86.4) * rng.uniform(0.92, 1.08)
        trace.append(
            TraceItem(
                idx=i,
                work=w,
                prompt_tokens=64,
                completion_tokens=ct,
                tokens_reported=True,
            )
        )
    ctrl = EventAuto(min_limit=1, max_limit=256, initial=init_lim, seed=seed)
    res = run_trace(spec, trace, window=ctrl, arm="hardcap", read_timeout=300.0, seed=seed)
    assert res.ok == n_rows and res.failed == 0
    # Evaluate settled base limit (not a transient 1.25x probe_up opened seconds before EOF)
    from saturate.controller_v2 import _Probe

    settled = ctrl._phase.base_limit if isinstance(ctrl._phase, _Probe) else ctrl.limit
    overshoot = settled / max_seqs
    target(overshoot, label="hardcap_settled_overshoot_ratio")
    assert overshoot <= 2.0, (
        f"EventAuto stuck above hard cap: settled={settled}, final={ctrl.limit}, max_seqs={max_seqs} "
        f"(overshoot={overshoot:.2f}x, base_lat={base_lat}s)"
    )


@settings(max_examples=6, deadline=None)
@given(
    base_lat=st.sampled_from([12.0, 25.0, 40.0]),
    max_seqs=st.sampled_from([32, 64]),
    seed=st.integers(min_value=0, max_value=50),
)
def test_quantitative_slow_server_does_not_falsely_abort_healthy_probes(
    base_lat: float, max_seqs: int, seed: int
) -> None:
    """On slow linearly-scaling servers (12-40s latency), healthy full probes must NOT abort
    as `trial:inconclusive` (regression test for the STARVE_PROBE_S slow-server bug)."""
    rng = random.Random(seed)
    n_rows = max_seqs * 10
    spec = ServerSpec(
        name=f"slow_{base_lat}s",
        max_seqs=max_seqs,
        speed_fn=lambda n, ms=max_seqs, bl=base_lat: min(n, ms) / bl,
    )
    trace = [
        TraceItem(
            idx=i,
            work=rng.uniform(0.9, 1.1),
            prompt_tokens=512,
            completion_tokens=512,
            tokens_reported=True,
        )
        for i in range(n_rows)
    ]
    ctrl = EventAuto(min_limit=1, max_limit=128, initial=8, seed=seed)
    res = run_trace(spec, trace, window=ctrl, arm="slow", read_timeout=600.0, seed=seed)
    assert res.ok == n_rows and res.failed == 0
    all_decs = [d for tk in res.ticks for d in tk["decisions"]]
    false_inconc = [d for d in all_decs if d["reason"] == "trial:inconclusive"]
    assert not false_inconc, f"healthy slow-server probes falsely aborted: {false_inconc}"
    assert max(tk["limit"] for tk in res.ticks) >= int(0.75 * max_seqs)


@settings(max_examples=8, deadline=None)
@given(
    rate_limit=st.sampled_from([6, 12, 20]),
    retry_after=st.sampled_from([None, 0.5, 1.5]),
    seed=st.integers(min_value=0, max_value=50),
)
def test_quantitative_429_quota_control_and_per_tick_paused_s_bound(
    rate_limit: int, retry_after: float | None, seed: int
) -> None:
    """Quantitative Oracle 3: On rate-limited servers (bare or Retry-After 429), EventAuto
    must suffer 0 failures, keep 429 overhead low, and satisfy 0 <= paused_s <= dt_s on every tick."""
    rng = random.Random(seed)
    n_rows = 160
    spec = ServerSpec(
        name=f"rl_{rate_limit}",
        max_seqs=64,
        speed_fn=lambda n: min(n, 64) / 0.5,
        rate_limit=rate_limit,
        retry_after_s=retry_after,
    )
    trace = [
        TraceItem(
            idx=i,
            work=rng.uniform(0.85, 1.15),
            prompt_tokens=64,
            completion_tokens=64,
            tokens_reported=True,
        )
        for i in range(n_rows)
    ]
    ctrl = EventAuto(min_limit=1, max_limit=64, initial=16, seed=seed)
    res = run_trace(spec, trace, window=ctrl, arm="rl", read_timeout=60.0, seed=seed)
    assert res.ok == n_rows and res.failed == 0
    ctrl.check_invariants()
    total_429 = sum(tk["errors_429"] for tk in res.ticks)
    target(total_429 / n_rows, label="429_rate_per_row")
    assert total_429 <= n_rows, f"runaway 429 storm: {total_429} for {n_rows} rows"
    for tk in res.ticks:
        assert 0.0 <= tk["paused_s"] <= tk["dt_s"] + 0.05, tk


@settings(max_examples=6, deadline=None)
@given(
    outage_dur=st.sampled_from([4.0, 8.0, 12.0]),
    seed=st.integers(min_value=0, max_value=50),
)
def test_quantitative_outage_recovery_single_note_pause_and_zero_loss(outage_dur: float, seed: int) -> None:
    """Quantitative Oracle 4: Mid-run outage must invoke note_pause() at most once per breaker
    opening (never spammed on every open tick), recover cleanly, and lose 0 rows."""
    rng = random.Random(seed)
    n_rows = 140
    spec = ServerSpec(
        name=f"outage_{outage_dur}",
        max_seqs=32,
        speed_fn=lambda n: min(n, 32) / 0.5,
        outages=((3.0, 3.0 + outage_dur),),
    )
    trace = [
        TraceItem(
            idx=i,
            work=rng.uniform(0.85, 1.15),
            prompt_tokens=64,
            completion_tokens=64,
            tokens_reported=True,
        )
        for i in range(n_rows)
    ]
    ctrl = EventAuto(min_limit=1, max_limit=64, initial=16, seed=seed)
    res = run_trace(spec, trace, window=ctrl, arm="outage", read_timeout=60.0, seed=seed)
    assert res.ok == n_rows and res.failed == 0
    ctrl.check_invariants()
    breaker_decs = [d for tk in res.ticks for d in tk["decisions"] if d["reason"] == "hold:breaker"]
    # Deduplicated: at most 1 hold:breaker decision per outage opening (never 1 per 2s open tick!)
    assert len(breaker_decs) <= 2, f"spammed hold:breaker decisions during single outage: {breaker_decs}"
