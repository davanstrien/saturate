"""T7: Real HTTP loopback (`StubServer` + `aiohttp`) & DES E2E tests for `EventController` / `EventAuto`.

Verifies:
1. Real `pump()` + `StubServer` + `JsonlSink` E2E: zero lost rows, zero `in_flight` leak,
   exact `CONTRACT.md` §6 `telemetry.jsonl` `Tick` schema, `stats` accounting, zero probes.
2. Cancellation safety (`asyncio.CancelledError`), `fail_fast` abort with zero error sidecars, and
   `AdaptiveClient` sequential re-entry (`reset()` + fresh initial limit).
3. Real `429` pacing + `cut:bp` telemetry surfacing through real `aiohttp`.
4. Custom user-defined `EventController` duck-typing on `window=` (pluggability seam).
5. Direct `AdaptiveLimiter(window=EventAuto())` usage without `AdaptiveClient`.
6. Virtual-clock full-stack DES tests (`AdaptiveClient` + `Breaker` + `EventAuto` via `tests/des_sim.py`).
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

from saturate import (
    AdaptiveClient,
    AdaptiveLimiter,
    Attempt,
    EventAuto,
    EventController,
    FatalTransportError,
    JsonlSink,
    Request,
    pump,
    read_errors,
    read_output,
)
from tests.des_sim import ServerSpec, SimulatedServer, TraceItem, _concave, run_virtual
from tests.stub_server import StubServer

CONTRACT_TICK_KEYS = {
    "t",
    "dt_s",
    "limit",
    "next_limit",
    "inflight",
    "active",
    "breaker_open",
    "bp",
    "ok",
    "retries",
    "input_bound",
    "tok_s",
    "prompt_tok_s",
    "completion_tok_s",
    "throughput_metric",
    "reason",
    "phase",
    "ceiling",
    "paused_s",
    "errors_429",
    "errors_5xx",
    "latency_s",
    "latency_p90_s",
    "bound_by",
    "source_s",
    "source_n",
    "prep_s",
    "sink_s",
    "prep_n",
    "prep_workers",
    "loop_lag_s",
    "decisions",
}


def test_event_auto_satisfies_protocol_and_validates_args():
    ctrl = EventAuto(min_limit=2, max_limit=64, initial=8, seed=0)
    assert isinstance(ctrl, EventController)
    assert ctrl.initial == 8
    assert ctrl.limit == 8
    assert ctrl.last_reason == "hold"
    with pytest.raises(ValueError):
        EventAuto(min_limit=0)
    with pytest.raises(ValueError):
        EventAuto(min_limit=8, max_limit=4)
    with pytest.raises(ValueError):
        EventAuto(initial=0)
    with pytest.raises(ValueError):
        EventAuto(min_limit=True)  # type: ignore[arg-type]


def test_pump_real_http_stub_server_e2e_and_contract_telemetry(tmp_path: Path, monkeypatch):
    """Real aiohttp + StubServer + pump() + JsonlSink: exact output + CONTRACT §6 telemetry.jsonl."""
    monkeypatch.setattr("saturate.core.TICK_S", 0.05)
    out = tmp_path / "out"
    rows = [{"id": f"r{i:03d}", "text": f"hello {i}"} for i in range(60)]
    ctrl = EventAuto(min_limit=1, max_limit=64, initial=4, seed=0)

    stub = StubServer(latency_s=0.015)
    stub.prompt_tokens = 120
    stub.completion_tokens = 40
    with stub:
        stats = pump(
            rows,
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            lambda _r, body: {"reply": body["choices"][0]["message"]["content"]},
            stub.endpoint,
            JsonlSink(out),
            window=ctrl,
            id_key="id",
        )

    assert stats.rows_processed == 60
    assert stats.rows_failed == 0
    assert stats.rows_unaccounted == 0
    assert ctrl.in_flight == 0
    assert len(dict(read_output(out))) == 60
    assert dict(read_errors(out)) == {}
    assert stub.get_paths == []  # zero /metrics or startup probes

    # Verify exact CONTRACT.md §6 telemetry.jsonl schema
    tfiles = list((out / "__saturate" / "telemetry").glob("telemetry-*.jsonl"))
    assert len(tfiles) == 1
    lines = [json.loads(line) for line in tfiles[0].read_text().splitlines() if line.strip()]
    assert len(lines) >= 2
    for rec in lines:
        assert set(rec.keys()) == CONTRACT_TICK_KEYS
        assert isinstance(rec["limit"], int) and rec["limit"] >= 1
        assert isinstance(rec["next_limit"], int) and rec["next_limit"] >= 1
        assert rec["phase"] in ("ramp", "steady", "probe_up", "probe_down")
        assert isinstance(rec["decisions"], list)
        assert isinstance(rec["reason"], str) and rec["reason"]
        assert isinstance(rec["breaker_open"], bool)
    assert any(rec["prompt_tok_s"] is not None and rec["prompt_tok_s"] > 0 for rec in lines)
    assert any(rec["completion_tok_s"] is not None and rec["completion_tok_s"] > 0 for rec in lines)
    assert any(rec["latency_p90_s"] is not None for rec in lines)
    assert stats.controller == "EventAuto(min=1,max=64,initial=4)"
    assert stats.latency_p50_s is not None and stats.latency_p90_s is not None


def test_pump_event_auto_fail_fast_writes_zero_errors_and_no_leak(tmp_path: Path):
    """fail_fast aborts with FatalTransportError, 0 stored errors, and in_flight == 0."""
    out = tmp_path / "out_ff"
    rows = [{"id": f"r{i}", "text": f"x{i}"} for i in range(40)]
    ctrl = EventAuto(min_limit=1, max_limit=16, initial=4, seed=0)

    with StubServer(status_for=lambda _b: 400) as stub, pytest.raises(FatalTransportError):
        pump(
            rows,
            lambda r: {"prompt": r["text"]},
            lambda _r, body: {"reply": str(body)},
            stub.endpoint,
            JsonlSink(out),
            window=ctrl,
            id_key="id",
            fail_fast=6,
        )

    assert ctrl.in_flight == 0
    assert dict(read_output(out)) == {}
    assert dict(read_errors(out)) == {}


def test_adaptive_client_event_auto_cancellation_and_reentry():
    """Mid-flight task cancellation calls on_cancel cleanly (0 in_flight leak) and re-entry resets state."""

    async def _go() -> None:
        ctrl = EventAuto(min_limit=1, max_limit=32, initial=4, seed=0)
        with StubServer(latency_s=0.5) as stub:
            client = AdaptiveClient(stub.endpoint, window=ctrl, read_timeout=5.0)
            async with client:
                t1 = asyncio.create_task(client.send(Request(route="/chat/completions", json={"a": 1})))
                await asyncio.sleep(0.05)
                t1.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t1
                assert ctrl.in_flight == 0
                # Dirty internal state before exit to prove re-entry resets completely
                ctrl._set_limit(19)
                ctrl._last_reason = "cut:bp"
                ctrl._ceiling = 20

            # Second entry must reset EventAuto cleanly!
            async with client:
                assert ctrl.limit == 4
                assert ctrl.in_flight == 0
                assert ctrl.ceiling is None
                assert ctrl.last_reason == "hold"
                assert client.limiter.limit == 4

    asyncio.run(_go())


def test_pump_event_auto_429_and_cut_bp_telemetry(tmp_path: Path, monkeypatch):
    """Real HTTP 429s trigger EventAuto cut:bp, pause/pace cleanly, recover, and emit cut:bp in telemetry."""
    monkeypatch.setattr("saturate.core.TICK_S", 0.05)
    monkeypatch.setattr("saturate.controller_v2.PAUSE_S", 0.08)
    monkeypatch.setattr("saturate.transport.BACKOFF_BASE_S", 0.05)
    out = tmp_path / "out_429"
    rows = [{"id": f"r{i:02d}", "text": f"t{i}"} for i in range(24)]
    ctrl = EventAuto(min_limit=1, max_limit=32, initial=8, seed=0)
    calls = 0

    def status_for(_body: dict[str, Any]) -> int:
        nonlocal calls
        calls += 1
        return 429 if calls <= 3 else 200

    stub = StubServer(latency_s=0.01, status_for=status_for)
    stub.prompt_tokens = 50
    stub.completion_tokens = 20
    with stub:
        stats = pump(
            rows,
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            lambda _r, body: {"reply": body["choices"][0]["message"]["content"]},
            stub.endpoint,
            JsonlSink(out),
            window=ctrl,
            id_key="id",
            retry_budget_s=15.0,
        )

    assert stats.rows_processed == 24
    assert stats.rows_failed == 0
    assert ctrl.in_flight == 0
    assert stats.cut_reasons.get("cut:bp", 0) >= 1
    tfiles = list((out / "__saturate" / "telemetry").glob("telemetry-*.jsonl"))
    ticks = [json.loads(line) for line in tfiles[0].read_text().splitlines() if line.strip()]
    assert sum(t["errors_429"] for t in ticks) >= 1
    decs = [d for t in ticks for d in t["decisions"]]
    assert any(d["reason"] == "cut:bp" for d in decs)
    assert stats.decisions_total == len(decs)


def test_custom_event_controller_plugs_into_pump(tmp_path: Path):
    """Any minimal custom object satisfying EventController works directly on pump(window=...)."""
    out = tmp_path / "out_custom"
    events: list[str] = []

    class MyEventCtrl:
        initial = 3

        def __init__(self) -> None:
            self.limit = self.initial
            self.paused_until = float("-inf")
            self.last_reason = "hold"

        def reset(self) -> None:
            self.limit = self.initial
            self.paused_until = float("-inf")
            self.last_reason = "hold"
            events.append("reset")

        def on_start(self, now: float) -> int:
            events.append("start")
            return 1

        def on_cancel(self, now: float, epoch: int) -> None:
            events.append("cancel")

        def on_complete(
            self,
            now: float,
            epoch: int,
            latency_s: float,
            outcome: str = "success",
            *,
            prompt_tokens: int | None = None,
            completion_tokens: int | None = None,
            retry_after_s: float | None = None,
            is_retry: bool = False,
        ) -> int:
            events.append(f"complete:{outcome}")
            return self.limit

        def note_pause(self, now: float) -> int:
            events.append("pause")
            return self.limit

    ctrl = MyEventCtrl()
    assert isinstance(ctrl, EventController)
    with StubServer(latency_s=0.005) as stub:
        stats = pump(
            [{"id": f"r{i}", "text": "x"} for i in range(10)],
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            lambda _r, b: {"reply": b["choices"][0]["message"]["content"]},
            stub.endpoint,
            JsonlSink(out),
            window=ctrl,
            id_key="id",
        )

    assert stats.rows_processed == 10
    assert events.count("reset") == 1
    assert events.count("start") == 10
    assert events.count("complete:success") == 10
    assert events.count("cancel") == 0


def test_direct_adaptive_limiter_with_event_auto():
    """Embedders using AdaptiveLimiter(window=EventAuto()) directly without AdaptiveClient."""

    async def _go() -> None:
        ctrl = EventAuto(min_limit=1, max_limit=32, initial=4, seed=0)
        async with AdaptiveLimiter(window=ctrl) as lim:
            async with lim.slot():
                assert ctrl.in_flight == 1
                lim.observe(Attempt(ok=True, latency_s=0.1, prompt_tokens=100, completion_tokens=50))
            assert ctrl.in_flight == 0
            # Exiting slot without observe() triggers on_cancel (zero leak)
            async with lim.slot():
                assert ctrl.in_flight == 1
            assert ctrl.in_flight == 0

    asyncio.run(_go())


def test_virtual_des_full_adaptive_client_breaker_and_event_auto():
    """Full AdaptiveClient + Breaker + EventAuto under VirtualClockLoop with 429 wall + 503 outage."""

    async def _go(clock) -> None:
        trace = [TraceItem(i, 0.8, 100, 100) for i in range(400)]
        spec = ServerSpec(
            "des_full_stack",
            max_seqs=32,
            speed_fn=_concave(32, 32.0, 16.0),
            rate_limit=24,
            outages=((4.0, 14.0),),
        )
        server = SimulatedServer(spec, trace, clock)
        ctrl = EventAuto(min_limit=1, max_limit=128, initial=16, seed=0)
        client = AdaptiveClient("http://sim.local/v1", window=ctrl, read_timeout=120.0)
        client._client = server  # type: ignore[assignment]
        ok = fail = 0
        async with client:
            in_fl: set[asyncio.Task[None]] = set()

            async def one(item: TraceItem) -> None:
                nonlocal ok, fail
                resp, _f = await client.send(Request(route=spec.route, json={"idx": item.idx}))
                if resp is not None:
                    ok += 1
                else:
                    fail += 1

            for item in trace:
                while len(in_fl) >= 256:
                    done, in_fl = await asyncio.wait(in_fl, return_when=asyncio.FIRST_COMPLETED)
                    for t in done:
                        t.result()
                in_fl.add(asyncio.create_task(one(item)))
            await asyncio.gather(*in_fl)

        assert ok == 400 and fail == 0
        assert ctrl.in_flight == 0
        assert client.breaker.opens >= 1
        assert any(t["breaker_open"] for t in client.limiter.ticks)
        assert server.status_429 < 60
        assert math.isfinite(ctrl._busy_s)

    run_virtual(_go, seed=0)
