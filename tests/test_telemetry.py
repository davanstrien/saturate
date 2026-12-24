"""Telemetry sidecar: one file per run, rewritten periodically during the run and
finalised at exit (CONTRACT §6)."""

import asyncio
import contextlib
import json

import pytest
from stub_server import StubLimiter, StubServer

import saturate
from saturate import EventAuto, JsonlSink, LeanTick, ParquetSink, Tick, lean_tick, pump


async def no_rows():
    """An empty stream of finished rows."""
    return
    yield


def test_write_telemetry_rewrites_one_file_per_run(tmp_path):
    """Repeated writes from one sink instance land in ONE file; the latest write wins.
    A second sink instance (another run) gets its own file."""
    sink = ParquetSink(str(tmp_path), {"v": str})
    sink.write_telemetry((0, 1), ['{"t": 2}'])
    sink.write_telemetry((0, 1), ['{"t": 2}', '{"t": 4}'])
    files = list(tmp_path.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))
    assert len(files) == 1
    assert files[0].read_text().splitlines() == ['{"t": 2}', '{"t": 4}']
    ParquetSink(str(tmp_path), {"v": str}).write_telemetry((0, 1), ['{"t": 2}'])
    assert len(list(tmp_path.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))) == 2


def test_telemetry_file_is_per_shard_and_per_run(tmp_path):
    """A sink object may serve several pump() calls: the file is keyed by shard, and the
    completion marker (the end of a run) releases it so the next run gets a fresh one."""
    sink = ParquetSink(str(tmp_path), {"v": str})
    sink.write_telemetry((0, 2), ['{"t": 2}'])
    sink.write_telemetry((1, 2), ['{"t": 2}'])
    assert len(list(tmp_path.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))) == 1
    assert len(list(tmp_path.glob("__saturate/telemetry/telemetry-shard1-*.jsonl"))) == 1
    sink.write_marker((0, 2))
    sink.write_telemetry((0, 2), ['{"t": 2}'])
    assert len(list(tmp_path.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))) == 2
    assert len(list(tmp_path.glob("__saturate/telemetry/telemetry-shard*.jsonl"))) == 3


def test_telemetry_cadence_depends_on_the_store(tmp_path, monkeypatch):
    """Every rewrite on a remote store is a commit: about a minute locally, about five
    minutes elsewhere. The attribute is what _pump reads."""
    import fsspec

    assert ParquetSink(str(tmp_path), {"v": str}).telemetry_every_ticks == 30

    class RemoteFs:
        protocol = ("hf",)

        def makedirs(self, *a, **kw):
            pass

    monkeypatch.setattr(fsspec, "url_to_fs", lambda uri: (RemoteFs(), "owner/name/out"))
    assert ParquetSink("hf://owner/name/out", {"v": str}).telemetry_every_ticks == 150


@pytest.mark.internals
def test_pump_writes_telemetry_periodically_and_at_exit(tmp_path, monkeypatch):
    """pump() hands the controller an on_tick hook that rewrites the telemetry file
    every telemetry_every_ticks (30 on a local store), off the event loop; the final
    write at exit completes the same file."""
    captured = {}

    class FakeClient:
        def __init__(self, endpoint, on_tick=None, **kw):
            captured["on_tick"] = on_tick
            self.limiter = StubLimiter(16)
            self.dialect = None
            self.breaker = type("B", (), {"opens": 0})()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

    @contextlib.asynccontextmanager
    async def fake_through(client, rows, *a, **kw):
        for i in range(60):  # 60 controller ticks, no rows
            client.limiter.ticks.append({"t": 2 * i, "limit": 16})
            captured["on_tick"]({"t": 2 * i, "limit": 16})
            if (i + 1) % 30 == 0:
                await asyncio.sleep(0.2)  # the periodic write runs off the loop: let it land
        yield no_rows()

    writes = []

    class CountingSink(ParquetSink):
        def write_telemetry(self, shard, lines):
            writes.append(len(lines))
            super().write_telemetry(shard, lines)

    monkeypatch.setattr(saturate, "AdaptiveClient", FakeClient)
    monkeypatch.setattr(saturate, "through", fake_through)
    sink = CountingSink(str(tmp_path), {"v": str})
    asyncio.run(
        saturate._pump(
            [],
            lambda r: r,
            lambda r: r,
            "http://x",
            sink,
            None,
            (0, 1),
            1.0,
            "/chat/completions",
            None,
            False,
            None,
            None,
            telemetry="full",
        )
    )
    assert captured["on_tick"] is not None
    assert writes == [30, 60, 60]  # tick 30, tick 60, final
    files = list(tmp_path.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))
    assert len(files) == 1
    assert [json.loads(line)["t"] for line in files[0].read_text().splitlines()] == [2 * i for i in range(60)]


@pytest.mark.internals
def test_pump_periodic_telemetry_failure_is_not_fatal(tmp_path, monkeypatch, caplog):
    """A failing periodic write is logged and the run continues (same rule as the final write)."""
    captured = {}

    class FakeClient:
        def __init__(self, endpoint, on_tick=None, **kw):
            captured["on_tick"] = on_tick
            self.limiter = StubLimiter(16)
            self.dialect = None
            self.breaker = type("B", (), {"opens": 0})()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

    @contextlib.asynccontextmanager
    async def fake_through(client, rows, *a, **kw):
        for i in range(30):
            client.limiter.ticks.append({"t": 2 * i})
            captured["on_tick"]({"t": 2 * i})
        yield no_rows()

    class BrokenSink(ParquetSink):
        def write_telemetry(self, shard, lines):
            raise OSError("remote store down")

    monkeypatch.setattr(saturate, "AdaptiveClient", FakeClient)
    monkeypatch.setattr(saturate, "through", fake_through)
    stats = asyncio.run(
        saturate._pump(
            [],
            lambda r: r,
            lambda r: r,
            "http://x",
            BrokenSink(str(tmp_path), {"v": str}),
            None,
            (0, 1),
            1.0,
            "/chat/completions",
            None,
            False,
            None,
            None,
            telemetry="full",
        )
    )
    assert stats.rows_processed == 0 and (tmp_path / "__saturate" / "completions" / "shard-0.done").exists()
    assert caplog.text.count("telemetry write failed (non-fatal)") == 2  # periodic + final


@pytest.mark.internals
def test_pump_awaits_in_flight_telemetry_writer_on_error(tmp_path, monkeypatch):
    """If the run aborts while a periodic telemetry write is running in a background thread,
    _pump awaits that write before propagating the error so no orphaned writer outlives the run."""
    import threading
    import time

    captured = {}
    write_started = threading.Event()
    write_finished = threading.Event()

    class FakeClient:
        def __init__(self, endpoint, on_tick=None, **kw):
            captured["on_tick"] = on_tick
            self.limiter = StubLimiter(16)
            self.dialect = None
            self.breaker = type("B", (), {"opens": 0})()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

    @contextlib.asynccontextmanager
    async def failing_through(client, rows, *a, **kw):
        for i in range(30):
            captured["on_tick"]({"t": 2 * i})
        await asyncio.sleep(0.02)  # let the periodic writer task enter the worker thread
        raise RuntimeError("run aborted")
        yield no_rows()

    class SlowSink(ParquetSink):
        def write_telemetry(self, shard, lines):
            write_started.set()
            time.sleep(0.15)
            super().write_telemetry(shard, lines)
            write_finished.set()

    monkeypatch.setattr(saturate, "AdaptiveClient", FakeClient)
    monkeypatch.setattr(saturate, "through", failing_through)

    async def run():
        with pytest.raises(RuntimeError, match="run aborted"):
            await saturate._pump(
                [],
                lambda r: r,
                lambda r: r,
                "http://x",
                SlowSink(str(tmp_path), {"v": str}),
                None,
                (0, 1),
                1.0,
                "/chat/completions",
                None,
                False,
                None,
                None,
                telemetry="full",
            )
        # checked inside the event loop, before asyncio.run() shuts down its executor
        assert write_started.is_set()
        assert write_finished.is_set()

    asyncio.run(run())
    files = list(tmp_path.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))
    assert len(files) == 1
    assert len(files[0].read_text().splitlines()) == 30


def test_telemetry_jsonl_parses_cleanly_with_pyarrow_strict_schema(tmp_path, monkeypatch):
    """CI regression gate for DuckDB / Polars / PyArrow columnar JSONL parsing:
    a real multi-phase EventAuto run (ramp -> 429 cut -> pause -> recovery -> quiet ticks ->
    final partial tail tick) must serialize strict RFC-8259 JSON (no NaN/Infinity) and load
    cleanly through `pyarrow.json.read_json()` with uniform types across all rows."""
    pa = pytest.importorskip("pyarrow")
    paj = pytest.importorskip("pyarrow.json")

    monkeypatch.setattr("saturate.core.TICK_S", 0.06)
    monkeypatch.setattr("saturate.controller_v2.PAUSE_S", 0.06)
    monkeypatch.setattr("saturate.controller_v2.MIN_WINDOW_S", 0.08)
    monkeypatch.setattr("saturate.transport.BACKOFF_BASE_S", 0.04)

    calls = 0

    def status_for(_body):
        nonlocal calls
        calls += 1
        return 429 if calls in (16, 17) else 200

    out = tmp_path / "arrow_out"
    stub = StubServer(latency_s=0.015, status_for=status_for)
    stub.prompt_tokens = 180
    stub.completion_tokens = 50
    with stub:
        stats = pump(
            [{"id": f"r{i}", "text": f"row {i}"} for i in range(42)],
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            lambda _r, b: {"reply": b["choices"][0]["message"]["content"]},
            stub.endpoint,
            JsonlSink(out),
            window=EventAuto(min_limit=1, max_limit=32, initial=4, seed=0),
            id_key="id",
            retry_budget_s=15.0,
            telemetry="full",
        )

    assert stats.rows_processed == 42 and stats.rows_failed == 0
    (tfile,) = list(out.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))
    raw_lines = [line for line in tfile.read_text().splitlines() if line.strip()]
    assert len(raw_lines) >= 2
    # Strict RFC-8259 check: re-dumping with allow_nan=False guarantees zero NaN/Infinity tokens.
    for line in raw_lines:
        obj = json.loads(line)
        json.dumps(obj, allow_nan=False)

    # PyArrow strict JSONL parser (stricter than DuckDB read_json_auto on schema conflicts!)
    table = paj.read_json(str(tfile))
    assert table.num_rows == len(raw_lines)
    assert pa.types.is_string(table.schema.field("run_id").type)
    assert pa.types.is_floating(table.schema.field("ts").type)
    assert pa.types.is_floating(table.schema.field("t").type)
    assert pa.types.is_integer(table.schema.field("limit").type)
    assert pa.types.is_integer(table.schema.field("failed").type)
    assert pa.types.is_integer(table.schema.field("errors_4xx").type)
    assert pa.types.is_integer(table.schema.field("errors_timeout").type)
    assert pa.types.is_list(table.schema.field("decisions").type)
    dec_field = table.schema.field("decisions").type.value_type
    assert pa.types.is_struct(dec_field)
    dec_names = {dec_field[i].name for i in range(dec_field.num_fields)}
    assert {"old_limit", "new_limit", "from_phase", "phase", "reason", "mean_latency_s"} <= dec_names

    # Stats sidecar also parses strictly with zero NaN/Infinity
    (sfile,) = list(out.glob("__saturate/completions/stats-*.json"))
    s_obj = json.loads(sfile.read_text())
    json.dumps(s_obj, allow_nan=False)
    assert s_obj["run_id"] and all(json.loads(ln)["run_id"] == s_obj["run_id"] for ln in raw_lines)
    assert s_obj["saturate_version"]
    assert s_obj["controller"] == "EventAuto(min=1,max=32,initial=4)"
    assert s_obj["decisions_total"] >= 1
    assert s_obj["cut_reasons"].get("cut:bp", 0) >= 1
    assert s_obj["errors_429"] >= 2
    assert s_obj["limit_mean"] is not None and s_obj["limit_mean"] >= 1.0
    assert s_obj["latency_p50_s"] <= s_obj["latency_p90_s"] <= s_obj["latency_p99_s"]


@pytest.mark.parametrize("mode", [None, "off", "lean", "full"])
def test_pump_observers_and_stats_are_independent_of_telemetry(tmp_path, monkeypatch, mode):
    monkeypatch.delenv("SATURATE_TELEMETRY", raising=False)
    monkeypatch.setattr("saturate.core.TICK_S", 0.01)
    monkeypatch.setattr(JsonlSink, "telemetry_every_ticks", 1)  # exercise periodic and final writes
    ticks, attempts = [], []
    with StubServer(latency_s=0.05, status_for=lambda request: request["status"]) as stub:
        stats = pump(
            [{"status": 200}, {"status": 429}],
            lambda row: row,
            lambda body: {"ok": True},
            stub.endpoint,
            JsonlSink(tmp_path),
            window=EventAuto(initial=2),
            retry_budget_s=0,
            telemetry=mode,
            on_tick=ticks.append,
            on_attempt=attempts.append,
        )
    assert len(attempts) == 2 and sum(attempt.ok for attempt in attempts) == 1
    assert ticks and all(set(tick) == set(Tick.__annotations__) for tick in ticks)
    assert stats.bound_by and stats.limit_mean is not None and stats.inflight_mean is not None
    assert stats.errors_429 == stats.rows_failed == 1
    assert stats.cut_reasons == {"cut:bp": 1}
    assert stats.decisions_total == sum(len(tick["decisions"]) for tick in ticks)
    assert any(hint.startswith("RETRY-ERRORS:") for hint in stats.hints)
    assert len(dict(saturate.read_errors(tmp_path))) == 1
    summary = tmp_path / "__saturate/completions/stats-0.json"
    assert json.loads(summary.read_text()) == {**json.loads(stats.to_json()), "rank": 0, "world": 1}

    files = list(tmp_path.rglob("telemetry-*.jsonl"))
    if mode in (None, "off"):
        assert not files
        return
    (trajectory,) = files
    assert trajectory.read_bytes().endswith(b"\n")
    records = [json.loads(line) for line in trajectory.read_text().splitlines()]
    if mode == "full":
        assert records == ticks
        return
    keys = set(
        """run_id elapsed_s interval_s concurrency_limit in_flight requests_succeeded
        rows_failed tokens_per_sec latency_p50_s latency_p90_s retries errors_429 errors_5xx
        errors_4xx errors_timeout paused_s controller_phase bottleneck decisions""".split()
    )
    assert keys == set(LeanTick.__annotations__)
    assert all(set(record) == keys for record in records)
    assert records == [lean_tick(tick) for tick in ticks]
    assert records[-1]["concurrency_limit"] == stats.final_limit
    assert sum(record["requests_succeeded"] for record in records) == 1
    assert pytest.importorskip("pyarrow.json").read_json(str(trajectory)).num_rows == len(ticks)


@pytest.mark.parametrize(
    "value, expected", [("", "off"), ("off", "off"), (" LeAn ", "lean"), ("full", "full")]
)
def test_telemetry_environment_and_override(monkeypatch, value, expected):
    monkeypatch.setenv("SATURATE_TELEMETRY", value)
    assert saturate._resolve_telemetry_mode(None) == expected
    assert saturate._resolve_telemetry_mode("off") == "off"


@pytest.mark.parametrize("mode", [None, "", "FULL", "unknown"])
def test_pump_rejects_unknown_telemetry_before_starting(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("SATURATE_TELEMETRY", "unknown")
    with pytest.raises(ValueError, match="telemetry.*off.*lean.*full"):
        pump([], dict, dict, "http://unused", JsonlSink(tmp_path), telemetry=mode)
    assert not (tmp_path / "__saturate").exists()


@pytest.mark.parametrize("mode", ["off", "lean", "full"])
def test_invalid_decisions_are_dropped_before_stats_and_observers(tmp_path, caplog, mode):
    class InvalidDecisions(EventAuto):
        def drain_decisions(self):
            return [{"reason": "hold", "rate": float("nan")}]

    ticks = []
    attempts = []

    def observe_tick(tick):
        ticks.append(tick)
        raise RuntimeError("tick exporter unavailable")

    def observe_attempt(attempt):
        attempts.append(attempt)
        raise RuntimeError("attempt exporter unavailable")

    with StubServer() as stub:
        stats = pump(
            [{}],
            dict,
            lambda body: {},
            stub.endpoint,
            JsonlSink(tmp_path),
            window=InvalidDecisions(),
            telemetry=mode,
            on_tick=observe_tick,
            on_attempt=observe_attempt,
        )
    assert stats.rows_processed == 1 and stats.decisions_total == 0
    assert ticks and all(tick["decisions"] == [] for tick in ticks)
    assert any(a.ok and a.outcome == "success" for a in attempts)
    trajectories = list(tmp_path.rglob("telemetry-*.jsonl"))
    if mode == "off":
        assert trajectories == []
    else:
        assert len(trajectories) == 1
        assert all(json.loads(line)["decisions"] == [] for line in trajectories[0].read_text().splitlines())
    assert "tick exporter unavailable" in caplog.text and "attempt exporter unavailable" in caplog.text


def test_on_attempt_observer_receives_success_outcome_and_retry_after():
    import asyncio
    from typing import cast

    from saturate.core import AdaptiveLimiter
    from saturate.http import HttpClient, Reply, Timeouts
    from saturate.transport import Breaker, call_endpoint, make_json_request

    attempts = []
    replies = [
        Reply(429, {"retry-after": "0.05"}, b"slow down"),
        Reply(200, {}, b'{"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}'),
    ]

    class _FakeClient:
        timeouts = Timeouts()

        async def post(self, *a, **kw):
            return replies.pop(0)

    limiter = AdaptiveLimiter(EventAuto(initial=1), on_attempt=attempts.append)
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, _FakeClient()),
            "http://x",
            make_json_request("/chat/completions", {}),
            Breaker(),
            limiter.observe,
        )
    )
    assert fail is None and resp is not None and limiter.errors_429_total == 1
    rate_limited = [a for a in attempts if a.outcome == "rate_limited"]
    succeeded = [a for a in attempts if a.outcome == "success"]
    assert len(rate_limited) == 1 and rate_limited[0].retry_after_s == pytest.approx(0.05)
    assert len(succeeded) == 1 and succeeded[0].ok and succeeded[0].retried


def test_stats_and_telemetry_publish_complete_lines_atomically(tmp_path, monkeypatch):
    sink = JsonlSink(tmp_path)
    sink.write_stats((0, 1), '{"rows_processed": 1}')
    sink.write_telemetry((0, 1), ['{"elapsed_s": 2.0}'])
    summary = tmp_path / "__saturate/completions/stats-0.json"
    (trajectory,) = tmp_path.rglob("telemetry-*.jsonl")
    before = summary.read_bytes(), trajectory.read_bytes()
    assert all(payload.endswith(b"\n") for payload in before)

    def fail_replace(source, destination):
        raise OSError("publication interrupted")

    monkeypatch.setattr("os.replace", fail_replace)
    with pytest.raises(OSError, match="publication interrupted"):
        sink.write_stats((0, 1), "{}")
    with pytest.raises(OSError, match="publication interrupted"):
        sink.write_telemetry((0, 1), ["{}"])
    assert (summary.read_bytes(), trajectory.read_bytes()) == before
    assert not list(tmp_path.rglob("*.tmp"))
