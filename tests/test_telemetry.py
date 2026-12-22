"""Telemetry sidecar: one file per run, rewritten periodically during the run and
finalised at exit (CONTRACT §6)."""

import asyncio
import contextlib
import json

import pytest
from stub_server import StubLimiter

import saturate
from saturate import ParquetSink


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
            10,
            1.0,
            "/chat/completions",
            None,
            False,
            None,
            None,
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
            10,
            1.0,
            "/chat/completions",
            None,
            False,
            None,
            None,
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
                10,
                1.0,
                "/chat/completions",
                None,
                False,
                None,
                None,
            )
        # checked inside the event loop, before asyncio.run() shuts down its executor
        assert write_started.is_set()
        assert write_finished.is_set()

    asyncio.run(run())
    files = list(tmp_path.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))
    assert len(files) == 1
    assert len(files[0].read_text().splitlines()) == 30
