"""The behaviour contract the 0.3 refactor must keep: what each kind of failure does to the run,
and what the concurrency primitives guarantee under cancellation and resizing.

The tests drive public entry points (pump, AdaptiveClient, AdaptiveLimiter, through, drain,
ParquetSink, Breaker) and observe public outputs (Stats, on_tick records, the output on disk, the
stub server's counters). Everything below the public API that they still need sits in the
"transitional seams" section, so a rewrite of the plumbing changes those lines, not the tests.

Pipeline tests run on a loop that outlives the coroutine (`run_checked`): asyncio.run cancels
stray tasks at shutdown, which would hide exactly the leaks these tests look for.

Preconditions are established by events (a request reached the server, a row was parsed), not by
sleeps; the remaining sleeps are deadlock guards or negative checks ("nothing else happened").

Failure policy (one test per row):

| failure                         | behaviour                                                    |
|---------------------------------|--------------------------------------------------------------|
| the source raises               | rows already submitted finish and land, then it raises       |
| fatal transport (breaker dead)  | in-flight rows are cancelled, completed rows land, it raises |
| fail_fast trips                 | the held rows are not stored, it raises                      |
| the sink raises                 | everything stops, the sink's own error raises                |
| the caller cancels              | everything stops, completed rows land                        |

Known gaps: where today's code breaks the contract, the test checks the contract with `gap()`,
which raises KnownGap, and is marked `known_gap(...)` = xfail(raises=KnownGap, strict=True). Only
that exception counts as the expected failure: a harness error, a leak or a timeout still fails
the test. When the fix lands the test passes, strict turns that into a failure, and the marker
comes off.
"""

import asyncio
import gc
import random
import threading
import time
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import fsspec
import pyarrow.parquet as pq
import pytest
from fsspec.implementations.memory import MemoryFileSystem
from stub_server import StubServer

import saturate.core
import saturate.pipeline
import saturate.sink
import saturate.transport
import saturate.writer
from saturate import (
    AdaptiveClient,
    AdaptiveLimiter,
    FatalTransportError,
    Fixed,
    ParquetSink,
    drain,
    pump,
    stream,
    through,
)
from saturate.core import Done
from saturate.http import HttpClient, Timeouts
from saturate.source import skip_done
from saturate.telemetry import Tick
from saturate.transport import Breaker
from saturate.writer import sink_hooks

TICK = 0.02


class KnownGap(Exception):
    """Raised by gap() only: the contract and today's code disagree here."""


def gap(ok: bool, message: str) -> None:
    if not ok:
        raise KnownGap(message)


def known_gap(reason: str):
    return pytest.mark.xfail(raises=KnownGap, strict=True, reason=reason)


# --- transitional seams ----------------------------------------------------------------------
# The only places these tests reach below the public API. A refactor that moves them changes
# these lines; the tests stay as they are.


@pytest.fixture(autouse=True)
def fast_ticks(monkeypatch):
    monkeypatch.setattr(saturate.core, "TICK_S", TICK)  # controller ticks fast enough to observe


@pytest.fixture
def no_retries(monkeypatch):
    monkeypatch.setattr(saturate.transport, "RETRY_ACTIVE", False)


@pytest.fixture
def quick_breaker(monkeypatch):
    """A breaker that opens on the second failure and gives up after 1 s; short backoff."""

    class QuickBreaker(Breaker):
        def __init__(self):
            super().__init__(threshold=2, probe_interval=0.05, max_open_s=1.0)

    monkeypatch.setattr(saturate.core, "Breaker", QuickBreaker)
    monkeypatch.setattr(saturate.transport, "BACKOFF_BASE_S", 0.01)


def http_client_closed(client: AdaptiveClient) -> bool:
    return client._client.closed


def http_client_timeouts(client: AdaptiveClient) -> Timeouts:
    return client._client.timeouts


@pytest.fixture
def scaled_retry_budget(monkeypatch):
    """The retry budget's 300 s floor and the backoff, scaled down to test speed."""
    monkeypatch.setattr(saturate.transport, "RETRY_BUDGET_S", 0.3)
    monkeypatch.setattr(saturate.transport, "BACKOFF_BASE_S", 0.01)


class _Gated(saturate.pipeline.Results):
    """The results, passed on, but after the first one it waits for `gate`: a consumer that is
    busy while the pipeline keeps finishing rows behind it."""

    def __init__(self, results: saturate.pipeline.Results, gate: asyncio.Event):
        super().__init__(results._run)
        self._gate, self._first = gate, True

    async def __anext__(self) -> Done:
        if not self._first:
            await self._gate.wait()
        self._first = False
        return await super().__anext__()


async def pipeline(
    endpoint,
    data,
    sink,
    *,
    window=None,
    to_request=None,
    parse=None,
    clients=None,
    gate: asyncio.Event | None = None,
    fail_fast: int = 32,
    **kw,
):
    """The functional layer end to end: AdaptiveClient -> through -> drain. With `gate`, the
    consumer stalls after the first result until the gate opens."""
    async with AdaptiveClient(endpoint, window=window or Fixed(4)) as client:
        if clients is not None:
            clients.append(client)
        async with through(
            client, stream(data), to_request or default_to_request, parse or default_parse, **kw
        ) as results:
            return await drain(
                _Gated(results, gate) if gate is not None else results,
                sink,
                fail_fast=fail_fast,
            )


# --- helpers ---------------------------------------------------------------------------------


@pytest.fixture
def stub():
    with StubServer() as server:
        yield server


def default_to_request(row):
    return {"model": "stub", "messages": [{"role": "user", "content": row["text"]}]}


REPLY_SCHEMA = {"reply": str}


def default_parse(row, resp):
    return {"reply": resp["choices"][0]["message"]["content"]}


def content(request: dict) -> str:
    """The row text a request carries (stub-side)."""
    return str((request.get("messages") or [{}])[-1].get("content", ""))


def rows(n, start=0):
    return [(f"r{i}", {"text": f"row {i}"}) for i in range(start, start + n)]


def on_disk(path) -> set[str]:
    return saturate.existing_ids(str(path))


async def until(condition, what: str, wait_s: float = 10.0) -> None:
    """Wait for `condition()`; the limit is a deadlock guard, not part of the scenario."""
    deadline = time.monotonic() + wait_s
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await asyncio.sleep(0.005)


def _new_threads(before: set[int | None], include_runtime: bool) -> list[threading.Thread]:
    """Non-daemon threads started since `before`. The loop's own executor workers (asyncio_N)
    belong to the runtime until the loop shuts its executor down."""
    return [
        t
        for t in threading.enumerate()
        if t.ident not in before
        and not t.daemon
        and t.is_alive()
        and (include_runtime or not t.name.startswith("asyncio_"))
    ]


def _wait_for_threads(before: set[int | None], include_runtime: bool, timeout: float = 2.0) -> list:
    deadline = time.monotonic() + timeout
    while _new_threads(before, include_runtime) and time.monotonic() < deadline:
        time.sleep(0.02)
    return _new_threads(before, include_runtime)


def run_checked(make_coro, timeout: float = 30.0):
    """Run `make_coro()` on a fresh loop that stays open afterwards, then check that nothing
    outlived it, before any cleanup of ours could hide it: no unfinished task, no library thread
    still alive (within 2 s), no error the loop was left to handle (a crashed task nobody
    awaited), and after the loop's executor shuts down, no thread at all. Then re-raise the
    coroutine's own exception, so a test can expect an error and still require a clean teardown."""
    before = {t.ident for t in threading.enumerate()}
    loop = asyncio.new_event_loop()
    loop_errors: list[dict] = []
    loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))
    error: BaseException | None = None
    result = None
    leaks: list[str] = []
    try:
        try:
            result = loop.run_until_complete(asyncio.wait_for(make_coro(), timeout))
        except BaseException as e:  # noqa: BLE001 — re-raised below, after the leak checks
            error = e
        loop.run_until_complete(asyncio.sleep(0.05))  # let done-callbacks and closes settle
        stray = [t for t in asyncio.all_tasks(loop) if not t.done()]
        if stray:
            leaks.append(f"tasks outlived the run: {stray}")
        threads = _wait_for_threads(before, include_runtime=False)
        if threads:
            leaks.append(f"threads outlived the run: {threads}")
        gc.collect()  # a crashed task nobody awaited reports itself when it is collected
        if loop_errors:
            leaks.append(f"errors left to the loop: {[c.get('message') for c in loop_errors]}")
    finally:
        for t in asyncio.all_tasks(loop):
            t.cancel()
        loop.run_until_complete(asyncio.sleep(0))
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()
    threads = _wait_for_threads(before, include_runtime=True)
    if threads:
        leaks.append(f"threads outlived the loop: {threads}")
    if leaks:
        raise AssertionError("; ".join(leaks))
    if error is not None:
        raise error
    return result


class RecordingSink:
    """A duck-typed sink that remembers what it was given, and can be told to fail."""

    def __init__(self, fail_append_at: int | None = None, fail_flush: bool = False):
        self.appended: list[dict] = []
        self.flushed = 0
        self.fail_append_at, self.fail_flush = fail_append_at, fail_flush

    def success_ids(self):
        return set()

    def append(self, id, row, /):
        if self.fail_append_at is not None and len(self.appended) == self.fail_append_at:
            raise SinkBoom("append failed")
        self.appended.append({"id": id, **row})

    def flush(self):
        if self.fail_flush:
            raise OSError("flush failed too")
        self.flushed += 1


class SinkBoom(RuntimeError):
    pass


class SourceBoom(RuntimeError):
    pass


# --- failure policy --------------------------------------------------------------------------


def test_source_failure_lands_the_submitted_rows_then_raises(stub, tmp_path):
    stub.latency_s = 0.01

    def source():
        yield from rows(10)
        raise SourceBoom("source died at row 10")

    with pytest.raises(SourceBoom):
        run_checked(
            lambda: pipeline(
                stub.endpoint, source(), ParquetSink(str(tmp_path), REPLY_SCHEMA, flush_every=1000)
            )
        )
    assert on_disk(tmp_path) == {f"r{i}" for i in range(10)}


def test_fatal_cancels_in_flight_rows_instead_of_waiting_for_them(stub, tmp_path):
    """r0 is generating (5 s) when r1's to_request raises the fatal: the run ends now."""
    r0_arrived = threading.Event()

    def latency(request):
        if content(request) == "row 0":
            r0_arrived.set()
            return 5.0
        return 0.0

    stub.latency_for = latency

    def to_request_fatal_on_r1(row):
        if row["text"] == "row 1":
            r0_arrived.wait(10)  # in the prepare thread: r0 is in flight before the fatal
            raise FatalTransportError("breaker gave up")
        return default_to_request(row)

    t = time.monotonic()
    with pytest.raises(FatalTransportError):
        run_checked(
            lambda: pipeline(
                stub.endpoint,
                rows(2),
                ParquetSink(str(tmp_path), REPLY_SCHEMA),
                to_request=to_request_fatal_on_r1,
                prepare_workers=1,
            )
        )
    assert r0_arrived.is_set()
    assert time.monotonic() - t < 3.0  # not the 5 s r0 would have taken
    assert on_disk(tmp_path) == set()  # r0 was cancelled, never completed


def test_fatal_lands_every_row_that_completed_before_it(stub, tmp_path):
    """r1 finishes (parsed, so published) before r2's to_request raises the fatal error, while
    the consumer is still busy with r0. r1 was paid for and finished, so it must land; the error
    is raised after it. (Rows still in flight at the fatal error are cancelled; see the cancels
    test above.)"""
    r1_parsed = threading.Event()

    def to_request_fatal_on_r2(row):
        if row["text"] == "row 2":
            r1_parsed.wait(10)  # in the prepare thread: wait until r1 has finished
            raise FatalTransportError("breaker gave up")
        return default_to_request(row)

    parsed: list[str] = []

    async def go():
        consumer_may_go_on = asyncio.Event()

        def recording_parse(row, resp):
            parsed.append(f"r{row['text'].split()[-1]}")
            if row["text"] == "row 1":
                r1_parsed.set()
                consumer_may_go_on.set()
            return default_parse(row, resp)

        await pipeline(
            stub.endpoint,
            rows(3),
            ParquetSink(str(tmp_path), REPLY_SCHEMA, flush_every=1000),
            to_request=to_request_fatal_on_r2,
            parse=recording_parse,
            prepare_workers=1,
            gate=consumer_may_go_on,
        )

    with pytest.raises(FatalTransportError):
        run_checked(go)
    assert "r1" in parsed  # the scenario happened: r1 finished before the fatal error
    assert set(parsed) <= on_disk(tmp_path), f"parsed {sorted(parsed)}, on disk {sorted(on_disk(tmp_path))}"


def test_fail_fast_stores_nothing_when_every_early_row_fails(stub, tmp_path):
    stub.status_for = lambda request: 400
    with pytest.raises(FatalTransportError, match="first 4 rows all failed"):
        run_checked(
            lambda: pipeline(
                stub.endpoint,
                rows(20),
                ParquetSink(str(tmp_path), REPLY_SCHEMA),
                window=Fixed(1),
                fail_fast=4,
            )
        )
    assert on_disk(tmp_path) == set()


def test_fail_fast_releases_the_held_errors_once_a_row_succeeds(stub, tmp_path):
    """Errors before the first success are held, not dropped: when a success arrives they all
    land as ordinary error rows."""
    early = {"row 0", "row 1", "row 2"}
    stub.status_for = lambda request: 400 if content(request) in early else 200
    stats = run_checked(
        lambda: pipeline(
            stub.endpoint,
            rows(10),
            ParquetSink(str(tmp_path), REPLY_SCHEMA),
            window=Fixed(1),
            fail_fast=8,
        )
    )
    assert (stats.rows_processed, stats.rows_failed) == (7, 3)
    sink = ParquetSink(str(tmp_path), REPLY_SCHEMA)
    assert sink.success_ids() | sink.error_ids() == {f"r{i}" for i in range(10)}
    assert sink.success_ids() == {f"r{i}" for i in range(3, 10)}


def test_a_sink_failure_raises_its_own_error_and_stops_the_requests(stub):
    stub.latency_s = 0.01
    sink = RecordingSink(fail_append_at=3)
    with pytest.raises(SinkBoom):
        run_checked(lambda: pipeline(stub.endpoint, rows(500), sink))
    seen = stub.requests
    time.sleep(0.2)  # negative check: nothing keeps feeding the endpoint
    assert stub.requests == seen < 500
    assert sink.flushed == 1


def test_a_sink_failure_is_not_masked_by_a_failing_flush(stub):
    """A sink that failed once often fails its flush too: the first error is the one raised,
    and the pipeline still stops (no worker outlives the run)."""
    stub.latency_s = 0.01
    sink = RecordingSink(fail_append_at=3, fail_flush=True)
    with pytest.raises(SinkBoom):
        run_checked(lambda: pipeline(stub.endpoint, rows(500), sink))


def test_caller_cancellation_lands_the_completed_rows_and_cleans_up(stub, tmp_path):
    """The consumer stalls after the first row while five more complete behind it; then the
    caller cancels. Every completed row was paid for, so every one must land; and the
    cancellation must leave nothing running and the HTTP client closed."""
    clients: list[AdaptiveClient] = []
    parsed: list[str] = []

    async def go():
        never = asyncio.Event()

        def recording_parse(row, resp):
            parsed.append(f"r{row['text'].split()[-1]}")
            return default_parse(row, resp)

        sink = ParquetSink(str(tmp_path), REPLY_SCHEMA, flush_every=1000)
        task = asyncio.ensure_future(
            pipeline(stub.endpoint, rows(200), sink, parse=recording_parse, clients=clients, gate=never)
        )
        await until(lambda: len(parsed) >= 6, "six rows parsed")
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        run_checked(go)
    assert http_client_closed(clients[0])
    gap(set(parsed) <= on_disk(tmp_path), f"{len(parsed)} parsed, {len(on_disk(tmp_path))} on disk")


def test_a_second_cancel_does_not_hang_the_run(stub, tmp_path):
    """A second cancel (a second Ctrl-C) stops waiting for the final write; the run still ends
    promptly and leaves nothing running."""
    parsed: list[str] = []

    async def go():
        never = asyncio.Event()

        def recording_parse(row, resp):
            parsed.append(row["text"])
            return default_parse(row, resp)

        task = asyncio.ensure_future(
            pipeline(
                stub.endpoint,
                rows(200),
                ParquetSink(str(tmp_path), REPLY_SCHEMA),
                parse=recording_parse,
                gate=never,
            )
        )
        await until(lambda: len(parsed) >= 6, "six rows parsed")
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0.2)  # the hand-over keeps going in the background, then ends
        return task

    t = time.monotonic()
    task = run_checked(go)
    assert task.cancelled() and time.monotonic() - t < 5.0


def counted(n: int, read: list[str]):
    """`n` rows, each noted in `read` as the input yields it."""
    for id_, row in rows(n):
        read.append(id_)
        yield id_, row


def test_leaving_through_before_the_run_starts_stops_it(stub):
    """The caller's body fails before its first await, so the run is stopped before the feeder
    has started. The stop must hold: no row is read, no request is sent, and the caller's error
    is raised."""
    read: list[str] = []

    async def go():
        async with AdaptiveClient(stub.endpoint, window=Fixed(4)) as client:
            async with through(client, counted(500, read), default_to_request, default_parse, backlog=64):
                raise ValueError("the caller failed first")

    with pytest.raises(ValueError, match="the caller failed first"):
        run_checked(go, timeout=5.0)
    assert read == [] and stub.requests == 0


def test_stop_before_the_run_starts_ends_it(stub):
    """results.stop() as the caller's first call returns, with no row read and nothing to take."""
    read: list[str] = []

    async def go():
        async with AdaptiveClient(stub.endpoint, window=Fixed(4)) as client:
            async with through(
                client, counted(500, read), default_to_request, default_parse, backlog=64
            ) as results:
                await results.stop()
                return results.take_waiting()

    assert run_checked(go, timeout=5.0) == []
    assert read == [] and stub.requests == 0


# --- the reader and the writer threads ------------------------------------------------------


def test_an_input_stuck_in_next_does_not_hold_up_a_cancel(stub, tmp_path):
    """The reader thread cannot interrupt a blocking next(); a cancel abandons it, and the run
    still ends at once."""
    released = threading.Event()

    def source():
        yield from rows(3)
        released.wait(10)  # stuck, as a slow streaming fetch can be
        yield from rows(3, start=3)

    async def go():
        task = asyncio.ensure_future(
            pipeline(stub.endpoint, source(), ParquetSink(str(tmp_path), REPLY_SCHEMA))
        )
        await until(lambda: stub.requests >= 3, "three rows sent")
        await asyncio.sleep(0.1)
        task.cancel()
        result = await asyncio.gather(task, return_exceptions=True)
        released.set()  # let the abandoned reader thread finish before the leak check
        return result[0]

    t = time.monotonic()
    outcome = run_checked(go)
    assert isinstance(outcome, asyncio.CancelledError) and time.monotonic() - t < 5.0
    assert on_disk(tmp_path) == {"r0", "r1", "r2"}  # the finished rows still landed


def test_a_cancel_waits_for_a_write_in_progress(stub, tmp_path):
    """The writer thread is never abandoned: a cancel that lands during a slow flush waits for
    it, so the part it was writing is complete on disk."""
    flushing = threading.Event()

    class SlowFlush(ParquetSink):
        def flush(self):
            if self.buffered_since() is not None:
                flushing.set()
                time.sleep(0.5)
            super().flush()

    async def go():
        sink = SlowFlush(str(tmp_path), REPLY_SCHEMA, flush_every=5)
        task = asyncio.ensure_future(pipeline(stub.endpoint, rows(200), sink))
        await until(flushing.is_set, "a flush in progress")
        task.cancel()
        return (await asyncio.gather(task, return_exceptions=True))[0]

    outcome = run_checked(go)
    assert isinstance(outcome, asyncio.CancelledError)
    assert len(on_disk(tmp_path)) >= 5  # the flush in progress finished: its rows are readable


def test_a_slow_sink_bounds_the_rows_waiting_and_is_named_the_bottleneck(stub, tmp_path):
    """With writing slower than the engine, rows started but not yet written stay bounded by the
    shared backlog, and the ticks name the sink, not the engine."""
    appended: list[str] = []

    class SlowSink(RecordingSink):
        def append(self, id, row, /):
            time.sleep(0.01)
            appended.append(id)
            super().append(id, row)

    ticks: list[Tick] = []
    most_waiting = 0

    async def go():
        nonlocal most_waiting
        async with AdaptiveClient(stub.endpoint, window=Fixed(4), on_tick=ticks.append) as client:
            async with through(
                client, stream(rows(200)), default_to_request, default_parse, backlog=8
            ) as results:
                run = asyncio.ensure_future(drain(results, SlowSink()))
                while not run.done():
                    most_waiting = max(most_waiting, stub.requests - len(appended))
                    await asyncio.sleep(0.005)
                return await run

    stats = run_checked(go)
    assert stats.rows_processed == 200
    # Shared backlog=8 bounds started-but-not-yet-appended rows (plus at most 1 row mid-append).
    assert most_waiting <= 9, most_waiting
    assert any(t["bound_by"] == "sink" for t in ticks), [t["bound_by"] for t in ticks]


def test_drain_writer_failure_stops_producer_and_restores_results_release(stub):
    """If drain() fails inside `async with through(...)` and the caller catches the write error
    and continues reading `results`, deferred release is restored and the producer was stopped —
    so iterating `results` completes cleanly with no deadlock."""

    class FailingSink(RecordingSink):
        def append(self, id, row, /):
            raise OSError("disk full")

    async def go():
        async with AdaptiveClient(stub.endpoint, window=Fixed(1)) as client:
            async with through(
                client, stream(rows(3)), default_to_request, default_parse, backlog=1
            ) as results:
                with pytest.raises(OSError, match="disk full"):
                    await drain(results, FailingSink())
                # Restored non-deferred mode & stopped producer: draining remaining results ends cleanly.
                leftover = [d async for d in results]
                return leftover

    asyncio.run(asyncio.wait_for(go(), timeout=5.0))


def test_custom_async_iterable_with_failed_attr_does_not_suppress_flush_error():
    """An arbitrary AsyncIterable[Done] carrying an unrelated `.failed` attribute must never
    suppress a final sink.flush() failure or the Option A EOF fail_fast check."""

    class CustomStream:
        failed = 1

        def __init__(self, items: list[Done]):
            self._items = items

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            for item in self._items:
                yield item

    class FlushFailingSink(RecordingSink):
        def flush(self):
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        asyncio.run(drain(CustomStream([Done("r0", {}, {"reply": "ok"}, None)]), FlushFailingSink()))

    with pytest.raises(FatalTransportError, match="all 1 rows failed"):
        asyncio.run(drain(CustomStream([Done("r0", {}, None, "http 500")]), RecordingSink(), fail_fast=5))


# --- cancellation and failure edges ---------------------------------------------------------


def test_a_cancel_landing_as_a_row_is_handed_over_loses_nothing(stub, tmp_path):
    """parse schedules a cancel of the consumer before it returns: the row is published while
    the consumer is being cancelled. The row was finished, so it must land."""
    holder: dict = {}

    def parse_then_cancel(row, resp):
        if row["text"] == "row 0":
            asyncio.get_running_loop().call_soon(holder["task"].cancel)
        return default_parse(row, resp)

    async def go():
        holder["task"] = asyncio.current_task()
        await pipeline(
            stub.endpoint,
            rows(1),
            ParquetSink(str(tmp_path), REPLY_SCHEMA),
            parse=parse_then_cancel,
            fail_fast=0,
        )

    with pytest.raises(asyncio.CancelledError):
        run_checked(go)
    assert on_disk(tmp_path) == {"r0"}


def test_a_cancel_after_the_input_ends_still_writes_every_row(tmp_path):
    """The cancel lands while drain is finishing (the input is done, the writer is behind):
    the writer still writes and flushes every row it was given."""
    first_append = threading.Event()

    class SlowFirst(RecordingSink):
        def append(self, id, row, /):
            if not first_append.is_set():
                first_append.set()
                time.sleep(0.25)
            super().append(id, row)

    async def finished_rows():
        for i in range(6):
            yield Done(f"r{i}", {"text": f"row {i}"}, {"reply": "x"}, None)

    sink = SlowFirst()

    async def go():
        task = asyncio.ensure_future(drain(finished_rows(), sink))
        await until(first_append.is_set, "the first append started")
        await asyncio.sleep(0.05)  # the input is exhausted; drain is waiting for the writer
        task.cancel()
        return (await asyncio.gather(task, return_exceptions=True))[0]

    outcome = run_checked(go)
    assert isinstance(outcome, asyncio.CancelledError)
    assert [r["id"] for r in sink.appended] == [f"r{i}" for i in range(6)]
    assert sink.flushed == 1


def test_a_failed_write_wakes_a_drain_waiting_for_the_next_row(tmp_path):
    """The input yields one row, then nothing for a long time; writing that row fails. drain
    must stop waiting and raise the write error at once."""

    async def one_then_quiet():
        yield Done("r0", {"text": "row 0"}, {"reply": "x"}, None)
        await asyncio.sleep(30)

    async def go():
        await drain(one_then_quiet(), RecordingSink(fail_append_at=0))

    t = time.monotonic()
    with pytest.raises(SinkBoom):
        run_checked(go)
    assert time.monotonic() - t < 5.0


def test_backlog_smaller_than_fail_fast_completes_without_deadlock(stub, tmp_path):
    """Because fail_fast lives in drain() (not through()), backlog < fail_fast is valid and
    never deadlocks even when early failures exceed backlog."""
    stub.status_for = lambda request: 400 if int(content(request).split()[-1]) < 10 else 200

    async def go():
        async with AdaptiveClient(stub.endpoint, window=Fixed(2)) as client:
            async with through(
                client, stream(rows(15)), default_to_request, default_parse, backlog=4
            ) as results:
                return await drain(results, ParquetSink(str(tmp_path), REPLY_SCHEMA), fail_fast=32)

    stats = run_checked(go)
    assert (stats.rows_processed, stats.rows_failed) == (5, 10)
    assert on_disk(tmp_path) == {f"r{i}" for i in range(15)}


def test_backlog_zero_is_refused(stub):
    """Explicit backlog <= 0 must not silently fall back to the default backlog or deadlock."""

    for bad_backlog in (0, -1):

        async def go(b=bad_backlog):
            async with AdaptiveClient(stub.endpoint) as client:
                async with through(client, stream(rows(3)), default_to_request, default_parse, backlog=b):
                    pass

        with pytest.raises(ValueError, match="at least 1"):
            run_checked(go)


def test_a_cancel_before_first_success_stores_nothing_under_fail_fast(stub, tmp_path):
    """Option A: when fail_fast is active and a run is cancelled before any row has succeeded,
    held early errors are discarded (0 stored) so a re-run retries them; cancelling AFTER a
    success still lands waiting rows cleanly."""
    stub.status_for = lambda request: 400
    released = threading.Event()

    def source():
        yield from rows(1)
        released.wait(10)

    async def go():
        task = asyncio.ensure_future(
            pipeline(stub.endpoint, source(), ParquetSink(str(tmp_path), REPLY_SCHEMA), fail_fast=32)
        )
        await until(lambda: stub.requests >= 1, "the row sent")
        await asyncio.sleep(0.2)  # its 400 is back and held in _Writer._held
        task.cancel()
        result = (await asyncio.gather(task, return_exceptions=True))[0]
        released.set()
        return result

    outcome = run_checked(go)
    assert isinstance(outcome, asyncio.CancelledError)
    assert on_disk(tmp_path) == set()  # 0 stored so re-run retries r0

    # Once a success has landed, a later cancel still flushes both successes and later failures.
    after_dir = tmp_path / "after_success"
    stub.status_for = lambda request: 200 if content(request) == "row 0" else 400
    released2 = threading.Event()

    def source2():
        yield from rows(2)
        released2.wait(10)

    async def go2():
        task = asyncio.ensure_future(
            pipeline(
                stub.endpoint,
                source2(),
                ParquetSink(str(after_dir), REPLY_SCHEMA),
                window=Fixed(1),
                fail_fast=32,
            )
        )
        await until(lambda: stub.requests >= 3, "both rows sent")
        await asyncio.sleep(0.2)
        task.cancel()
        result = (await asyncio.gather(task, return_exceptions=True))[0]
        released2.set()
        return result

    outcome2 = run_checked(go2)
    assert isinstance(outcome2, asyncio.CancelledError)
    assert on_disk(after_dir) == {"r0", "r1"}


def test_unified_fail_fast_catches_systemic_schema_and_filesink_rejections(stub, tmp_path):
    """Writer-owned fail_fast catches systemic ParquetSink schema mismatches AND systemic
    FileSink wrong-key rejections with FatalTransportError and 0 stored rows/files."""
    pq_dir = tmp_path / "pq_bad"
    with pytest.raises(FatalTransportError, match="the first 4 rows all failed"):
        pump(
            rows(20),
            default_to_request,
            lambda row, body: {"reply": 12345},  # schema expects str -> RowRejected
            endpoint=stub.endpoint,
            output=ParquetSink(str(pq_dir), REPLY_SCHEMA),
            window=Fixed(1),
            fail_fast=4,
        )
    assert on_disk(pq_dir) == set()
    assert list(saturate.read_errors(pq_dir)) == []

    fs_dir = tmp_path / "fs_bad"
    fs_sink = saturate.FileSink(fs_dir, ext=".txt", key="text")
    with pytest.raises(FatalTransportError, match="the first 4 rows all failed"):
        pump(
            rows(20),
            default_to_request,
            lambda row, body: {"wrong_key": "hello"},  # missing 'text' -> RowRejected
            endpoint=stub.endpoint,
            output=fs_sink,
            window=Fixed(1),
            fail_fast=4,
        )
    assert fs_sink.success_ids() == set()
    assert list(fs_dir.iterdir()) == []


@pytest.mark.parametrize("failure_mode", ["http", "parse", "schema"])
def test_fail_fast_option_a_short_run_all_failed_aborts_with_zero_stored(stub, tmp_path, failure_mode):
    """Option A short-run EOF: a 5-row run with fail_fast=32 where all 5 rows fail (HTTP,
    parse(), or RowRejected) raises FatalTransportError and persists 0 errors."""
    if failure_mode == "http":
        stub.status_for = lambda request: 400

    def parse_fn(row, body):
        if failure_mode == "parse":
            raise ValueError("bad parse")
        if failure_mode == "schema":
            return {"reply": 999}  # expects str -> RowRejected
        return default_parse(row, body)

    out = tmp_path / failure_mode
    with pytest.raises(FatalTransportError, match="all 5 rows failed"):
        pump(
            rows(5),
            default_to_request,
            parse_fn,
            endpoint=stub.endpoint,
            output=ParquetSink(str(out), REPLY_SCHEMA),
            window=Fixed(2),
            fail_fast=32,
        )
    assert on_disk(out) == set()
    assert list(saturate.read_errors(out)) == []
    assert list(out.glob("__saturate/completions/*.done")) == []


def test_fail_fast_option_a_empty_and_all_resumed_runs_succeed_cleanly(stub, tmp_path):
    """0-row input and all-resumed runs have 0 held failures and finish cleanly under fail_fast=32."""
    empty_dir = tmp_path / "empty"
    s_empty = pump(
        [],
        default_to_request,
        default_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(str(empty_dir), REPLY_SCHEMA),
        fail_fast=32,
    )
    assert (s_empty.rows_processed, s_empty.rows_failed) == (0, 0)

    res_dir = tmp_path / "resumed"
    pump(
        rows(3),
        default_to_request,
        default_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(str(res_dir), REPLY_SCHEMA),
        window=Fixed(2),
        fail_fast=32,
    )
    s_res = pump(
        rows(3),
        default_to_request,
        default_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(str(res_dir), REPLY_SCHEMA),
        window=Fixed(2),
        fail_fast=32,
    )
    assert (s_res.rows_done_prior, s_res.rows_processed, s_res.rows_failed) == (3, 0, 0)


def test_fail_fast_mixed_early_http_and_schema_failures_release_on_first_success(stub, tmp_path):
    """3 early failures (mix of HTTP 400 and RowRejected) are held until row 4 succeeds, then
    row 4 + all 3 held errors persist with exact stats and error_counts."""
    stub.status_for = lambda request: 400 if content(request) in {"row 0", "row 2"} else 200

    def parse_fn(row, body):
        if row["text"] == "row 1":
            return {"reply": 12345}  # RowRejected -> schema error
        return default_parse(row, body)

    stats = pump(
        rows(4),
        default_to_request,
        parse_fn,
        endpoint=stub.endpoint,
        output=ParquetSink(str(tmp_path), REPLY_SCHEMA),
        window=Fixed(1),
        fail_fast=10,
    )
    assert (stats.rows_processed, stats.rows_failed) == (1, 3)
    assert stats.error_counts == {"http 400": 2, "schema": 1}
    assert dict(saturate.read_output(tmp_path)) == {"r3": {"reply": "echo: row 3"}}
    assert set(dict(saturate.read_errors(tmp_path))) == {"r0", "r1", "r2"}


def test_a_client_can_be_entered_again(stub):
    from saturate import Auto
    from saturate.controller import Ceiling, State, Steady

    auto = Auto(initial=16, min_limit=2, max_limit=64)

    async def use(client):
        async with client:
            assert client.limiter.limit == 16
            assert auto.state == State() and auto.last_reason == "hold"
            # Dirty the controller state and limit during the run to prove re-entry resets both.
            auto.state = State(clock=120.0, phase=Steady(backoff=8, move=3), ceiling=Ceiling(16, 100.0))
            auto.last_reason = "cut:bp"
            client.limiter.set_limit(8)
            return await client.post(default_to_request({"text": "hi"}))

    client = AdaptiveClient(stub.endpoint, window=auto)
    for _ in range(2):
        body, error = asyncio.run(use(client))
        assert error is None and body["choices"]


def test_a_client_entered_again_has_a_new_breaker(stub, quick_breaker):
    """The server is down for the first run and its breaker gives up. The server comes back;
    the same client, entered again, must not start from the breaker that gave up."""

    async def use(client):
        async with client:
            return await client.post(default_to_request({"text": "hi"}))

    client = AdaptiveClient(stub.endpoint)
    stub.status_for = lambda request: 500
    with pytest.raises(FatalTransportError, match="circuit breaker"):
        asyncio.run(use(client))
    assert client.breaker.opens == 1

    stub.status_for = lambda request: 200
    body, error = asyncio.run(use(client))
    assert error is None and body["choices"]
    assert client.breaker.opens == 0


def test_through_needs_the_client_entered(stub):
    async def go():
        client = AdaptiveClient(stub.endpoint)  # never entered
        async with through(client, stream(rows(1)), default_to_request, default_parse):
            pass

    with pytest.raises(RuntimeError, match="needs the client entered"):
        run_checked(go)


def test_the_reader_reads_at_most_read_ahead_rows_beyond_what_was_taken(stub):
    """Nobody reads the results: with small backlog=2, the reader scales read-ahead down to
    min(READ_AHEAD, backlog); with a large backlog, read-ahead caps at READ_AHEAD."""
    small_read = 0

    def small_source():
        nonlocal small_read
        for item in rows(1000):
            small_read += 1
            yield item

    async def go_small():
        async with AdaptiveClient(stub.endpoint, window=Fixed(1)) as client:
            async with through(
                client, small_source(), default_to_request, default_parse, backlog=2
            ) as results:
                await asyncio.sleep(0.2)  # the feeder is stuck on backlog=2; read_ahead scales down to 2
                await results.stop()

    run_checked(go_small)
    assert 2 <= small_read <= 4, small_read  # 2 in backlog + at most 2 read ahead

    large_read = 0

    def large_source():
        nonlocal large_read
        for item in rows(1000):
            large_read += 1
            yield item

    async def go_large():
        # Slow the server so the feeder stalls on prepare/backlog with room > READ_AHEAD.
        old_latency = stub.latency_s
        stub.latency_s = 1.0
        try:
            async with AdaptiveClient(stub.endpoint, window=Fixed(1)) as client:
                async with through(
                    client, large_source(), default_to_request, default_parse, backlog=200
                ) as results:
                    await asyncio.sleep(0.2)
                    await results.stop()
        finally:
            stub.latency_s = old_latency

    run_checked(go_large)
    ahead = saturate.pipeline.READ_AHEAD
    assert ahead <= large_read <= ahead + 6, large_read  # <= 4 in prepare + 1 waiting + READ_AHEAD


def test_an_input_error_before_a_write_failure_is_the_error_raised(tmp_path):
    """The input raises after one row; writing that row fails afterwards. The input's error
    came first, so it is the one raised (the write failure is logged)."""

    class SlowThenFails(RecordingSink):
        def append(self, id, row, /):
            time.sleep(0.1)
            raise OSError("write failed")

    async def one_then_raise():
        yield Done("r0", {"text": "row 0"}, {"reply": "x"}, None)
        raise SourceBoom("input failed")

    with pytest.raises(SourceBoom):
        run_checked(lambda: drain(one_then_raise(), SlowThenFails()))


def test_a_cancel_before_a_write_failure_stays_a_cancel(tmp_path):
    class SlowThenFails(RecordingSink):
        def append(self, id, row, /):
            time.sleep(0.3)
            raise OSError("write failed")

    async def one_then_quiet():
        yield Done("r0", {"text": "row 0"}, {"reply": "x"}, None)
        await asyncio.sleep(30)

    async def go():
        task = asyncio.ensure_future(drain(one_then_quiet(), SlowThenFails()))
        await asyncio.sleep(0.1)  # the row is with the writer, its append still running
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return task

    assert run_checked(go).cancelled()


def test_a_second_cancel_stops_the_waiting_while_a_write_is_stuck(tmp_path):
    """A write is stuck; the first cancel waits for it; a second cancel, during the final wait,
    ends drain at once (the write finishes in the background)."""
    unstuck = threading.Event()

    class Stuck(RecordingSink):
        def append(self, id, row, /):
            unstuck.wait(10)
            super().append(id, row)

    async def one_then_quiet():
        yield Done("r0", {"text": "row 0"}, {"reply": "x"}, None)
        await asyncio.sleep(30)

    async def go():
        task = asyncio.ensure_future(drain(one_then_quiet(), Stuck()))
        await asyncio.sleep(0.1)
        task.cancel()  # first: drain waits for the stuck write
        await asyncio.sleep(0.2)
        assert not task.done()
        task.cancel()  # second: stop waiting
        t = time.monotonic()
        await asyncio.gather(task, return_exceptions=True)
        waited = time.monotonic() - t
        unstuck.set()  # let the write finish in the background before the leak check
        await asyncio.sleep(0.2)
        return task, waited

    task, waited = run_checked(go)
    assert task.cancelled() and waited < 1.0


def test_a_second_cancel_during_the_hand_over_detaches_and_the_rows_still_land():
    """Ten finished rows wait while the writer is stuck in `append()`. A first cancel starts
    the hand-over; a second ends drain at once. The writing goes on by itself: once unstuck,
    every row is written, in order, before the writer stops."""
    unstuck = threading.Event()

    class Stuck(RecordingSink):
        def append(self, id, row, /):
            unstuck.wait(10)
            super().append(id, row)

    class TenWaiting(saturate.pipeline.Results):
        """One row, then nothing more arrives; ten more already finished and waiting."""

        def __init__(self):
            super().__init__(cast(Any, SimpleNamespace(failure=None)))
            self.first = True

        def release(self, n: int = 1) -> None:
            pass

        async def __anext__(self) -> Done:
            if self.first:
                self.first = False
                return Done("r0", {}, {"reply": "x"}, None)
            await asyncio.sleep(30)
            raise StopAsyncIteration

        async def stop(self) -> None:
            pass

        def take_waiting(self) -> list[Done]:
            return [Done(f"r{i}", {}, {"reply": "x"}, None) for i in range(1, 11)]

    sink = Stuck()

    async def go():
        task = asyncio.ensure_future(drain(TenWaiting(), sink))
        await asyncio.sleep(0.1)
        task.cancel()  # first: hand over the ten, which waits on the full queue
        await asyncio.sleep(0.1)
        task.cancel()  # second: stop waiting
        t = time.monotonic()
        await asyncio.gather(task, return_exceptions=True)
        waited = time.monotonic() - t
        unstuck.set()
        await until(lambda: sink.flushed == 1, "the writer's last flush")
        return task, waited

    task, waited = run_checked(go)
    assert task.cancelled() and waited < 1.0
    assert [r["id"] for r in sink.appended] == [f"r{i}" for i in range(11)]


def test_a_zero_flush_interval_means_no_timer():
    class Zero(RecordingSink):
        flush_interval_s = 0

    assert sink_hooks(Zero()).flush_interval_s is None


# --- the transport and the sink ------------------------------------------------


def test_any_2xx_is_a_success(stub, tmp_path, no_retries):
    stub.status_for = lambda request: 201
    stats = run_checked(
        lambda: pipeline(stub.endpoint, rows(3), ParquetSink(str(tmp_path), REPLY_SCHEMA), fail_fast=0)
    )
    assert (stats.rows_processed, stats.rows_failed) == (3, 0)


@pytest.mark.parametrize(
    "status, page",
    [
        (200, b"<html>down for maintenance</html>"),
        (200, b"not-json"),
        (200, b""),
    ],
)
def test_a_2xx_without_valid_json_is_a_server_error_not_a_success(stub, no_retries, status, page):
    stub.status_for = lambda request: status
    stub.raw_for = lambda request: page
    ticks: list[Tick] = []

    async def go():
        async with AdaptiveClient(stub.endpoint, window=Fixed(1), on_tick=ticks.append) as client:
            got = await client.send(default_to_request({"text": "hi"}))
            await until(lambda: len(ticks) >= 3, "three ticks")
            return got

    resp, failure = run_checked(go)
    assert resp is None and failure is not None and not failure.message.startswith("client:"), failure
    assert sum(t["ok"] for t in ticks) == 0  # the controller never heard a success


def test_a_proxy_page_for_every_request_ends_the_run_through_the_breaker(stub, tmp_path, quick_breaker):
    """Every answer is a 200 HTML page: something stands in for the server. Half-open recovery
    trials must not read that as recovery, or the circuit opens and closes without end; it
    stays open and the run ends when the breaker gives up."""
    stub.raw_for = lambda request: b"<html>maintenance</html>"
    with pytest.raises(FatalTransportError, match="not coming back"):
        run_checked(
            lambda: pipeline(stub.endpoint, rows(20), ParquetSink(str(tmp_path), REPLY_SCHEMA), fail_fast=0)
        )
    assert stub.probes == 0 and stub.requests >= 4  # real trials only; never closed on the page


def test_a_flush_error_on_a_run_that_did_not_fail_is_raised(stub):
    """Rows that did not land must not look landed: when nothing else went wrong, the flush's
    own error is the run's error."""
    stub.latency_s = 0.01
    sink = RecordingSink(fail_flush=True)
    with pytest.raises(OSError, match="flush failed"):
        run_checked(lambda: pipeline(stub.endpoint, rows(20), sink))
    assert len(sink.appended) == 20


def test_a_later_row_does_not_restart_the_flush_interval(tmp_path, monkeypatch):
    """Actual ParquetSink clock: r1 joining r0's buffer does not reset the oldest-row age."""
    import saturate._store

    now = [10.0]
    clock = SimpleNamespace(monotonic=lambda: now[0], time=time.time)
    monkeypatch.setattr(saturate._store, "time", clock)
    monkeypatch.setattr(saturate.writer, "time", clock)
    sink = ParquetSink(str(tmp_path), REPLY_SCHEMA, flush_every=1000, flush_interval_s=0.5)
    buffered_since = sink_hooks(sink).buffered_since
    assert buffered_since is not None
    writer = saturate.writer._Writer(sink, saturate.Stats())
    writer._append([Done("r0", {}, {"reply": "x"}, None)])
    assert buffered_since() == 10.0
    now[0] = 10.45
    writer._append([Done("r1", {}, {"reply": "x"}, None)])
    assert buffered_since() == 10.0  # r1 did not restart r0's clock
    assert writer._flush_due_in() == pytest.approx(0.05)  # anchored to r0, not reset to 0.5
    now[0] = 10.5
    assert writer._flush_due_in() == 0.0


def _flush_ids(tmp_path):
    async def go():
        release = asyncio.Event()

        async def source():
            yield Done("r0", {"text": "row 0"}, {"reply": "x"}, None)
            await release.wait()

        sink = ParquetSink(str(tmp_path), REPLY_SCHEMA, flush_every=1000, flush_interval_s=0.05)
        task = asyncio.ensure_future(drain(source(), sink))
        await until(lambda: bool(list(tmp_path.glob("part-*.parquet"))), "a part flushed while open")
        release.set()
        await task
        return sorted(i for p in tmp_path.glob("part-*.parquet") for i in pq.read_table(p)["id"].to_pylist())

    return run_checked(go)


def test_a_buffered_row_is_flushed_by_age_without_new_arrivals(tmp_path):
    assert _flush_ids(tmp_path) == ["r0"]


def test_a_trickling_stream_cannot_hold_a_row_past_the_flush_interval(tmp_path):
    """r0 is buffered; r1 joins 0.15 s later, before r0's 0.25 s deadline. The flush must fire on
    r0's schedule (about 0.10 s after r1), not reset to 0.25 s after r1."""

    async def go():
        release = asyncio.Event()
        flushed = asyncio.Event()
        flush_times: list[float] = []
        loop = asyncio.get_running_loop()
        r1_at = 0.0

        async def source():
            nonlocal r1_at
            yield Done("r0", {"text": "row 0"}, {"reply": "x"}, None)
            await until(lambda: sink.buffered_since() is not None, "r0 buffered")
            await asyncio.sleep(0.15)
            r1_at = time.monotonic()
            yield Done("r1", {"text": "row 1"}, {"reply": "x"}, None)
            await release.wait()

        class TimingSink(ParquetSink):
            def flush(self):
                flush_times.append(time.monotonic())
                super().flush()
                loop.call_soon_threadsafe(flushed.set)

        sink = TimingSink(str(tmp_path), REPLY_SCHEMA, flush_every=1000, flush_interval_s=0.25)
        task = asyncio.ensure_future(drain(source(), sink))
        try:
            await asyncio.wait_for(flushed.wait(), timeout=1.0)
            delay = flush_times[0] - r1_at
            assert delay < 0.18, f"flush fired {delay:.3f}s after r1, not on r0's deadline"
        finally:
            release.set()
            await task
        return sorted(i for p in tmp_path.glob("part-*.parquet") for i in pq.read_table(p)["id"].to_pylist())

    assert run_checked(go) == ["r0", "r1"]


# --- retry budget, timeouts, resume reads ----------------------------------------------------


@pytest.mark.parametrize("retry_budget_s, lands", [(None, True), (0.3, False)])
def test_the_default_retry_budget_holds_a_retry_of_a_slow_request(
    stub, tmp_path, scaled_retry_budget, retry_budget_s, lands
):
    """Each attempt takes 0.5 s and the first fails. The default budget is max(floor,
    2 * read_timeout) = 2 s here, so the retry runs and the row lands; a budget held at the
    0.3 s floor (the old fixed budget, scaled) leaves no time for a retry."""
    attempts = 0

    def latency(request):
        nonlocal attempts
        attempts += 1
        return 0.5

    stub.latency_for = latency
    stub.status_for = lambda request: 500 if attempts == 1 else 200
    stats = pump(
        [{"text": "row 0"}],
        default_to_request,
        default_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, REPLY_SCHEMA),
        window=Fixed(1),
        read_timeout=1.0,
        retry_budget_s=retry_budget_s,
        fail_fast=0,
    )
    assert (stats.rows_processed, stats.rows_failed) == ((1, 0) if lands else (0, 1))
    assert attempts == (2 if lands else 1)


def test_a_row_whose_attempts_fail_differently_keeps_the_first_failure(stub, tmp_path, scaled_retry_budget):
    """The first failure is often the root cause (a 500 from the engine) and the last only what
    the retries ran into (a 400 once the server was restarted with other limits)."""
    attempts = 0

    def status(request):
        nonlocal attempts
        attempts += 1
        return 503 if attempts == 1 else 400

    stub.status_for = status
    stats = pump(
        [{"text": "row 0"}],
        default_to_request,
        default_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, REPLY_SCHEMA),
        window=Fixed(1),
        retry_budget_s=10.0,
        fail_fast=0,
    )
    assert stats.rows_failed == 1
    assert list(tmp_path.glob("part-*.parquet")) == []
    ((_, error),) = list(saturate.read_errors(tmp_path))
    assert error.startswith("http 400") and "(first attempt: http 503" in error


def test_a_response_with_malformed_usage_lands_its_row(stub, tmp_path):
    """A server that sends null token counts: the row's output is fine, so it lands; the counts
    are taken as 0 in the stats."""
    stub.raw_for = lambda request: (
        b'{"choices": [{"message": {"content": "hi"}}], '
        b'"usage": {"prompt_tokens": null, "completion_tokens": 3}}'
    )
    stats = pump(
        [{"text": "row 0"}],
        default_to_request,
        default_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, REPLY_SCHEMA),
        window=Fixed(1),
        fail_fast=0,
    )
    assert (stats.rows_processed, stats.rows_failed) == (1, 0)
    assert (stats.prompt_tokens, stats.completion_tokens) == (0, 3)


def test_timeouts_reach_the_http_client_and_unknown_phases_are_refused():
    async def go():
        async with AdaptiveClient(
            "http://127.0.0.1:1/v1",
            read_timeout=99.0,
            timeouts={"connect": 1.5, "pool": 7.0},
        ) as client:
            return http_client_timeouts(client)

    timeout = run_checked(go)
    assert (timeout.connect, timeout.write, timeout.pool, timeout.read) == (1.5, 30.0, 7.0, 99.0)
    with pytest.raises(ValueError, match="unknown phase"):
        AdaptiveClient("http://127.0.0.1:1/v1", timeouts={"read": 5.0})


def test_a_resume_check_never_creates_the_output(tmp_path):
    missing = tmp_path / "never-written"
    assert saturate.existing_ids(str(missing)) == set()
    assert list(skip_done(stream(rows(3)), str(missing))) == rows(3)
    assert not missing.exists()


def test_an_output_whose_store_does_not_exist_reads_as_empty():
    """A remote output that was never created (an hf:// repo) makes the store's listing raise
    FileNotFoundError; a resume check reads that as "nothing done yet"."""

    class MissingStore(MemoryFileSystem):
        protocol = "missingstore"
        store: ClassVar[dict] = {}
        pseudo_dirs = [""]

        def glob(self, path, maxdepth=None, **kwargs):
            raise FileNotFoundError(path)

    fsspec.register_implementation("missingstore", MissingStore, clobber=True)
    assert saturate.existing_ids("missingstore://org/never-created") == set()


# --- concurrency primitives ------------------------------------------------------------------


class ShrinkTo:
    """A controller that starts at `initial` and asks for `n` from the first tick on. It has the
    `initial`, `decide` and `last_reason` the limiter uses, so the tests cast it to Fixed."""

    last_reason = "test"

    def __init__(self, initial: int, n: int):
        self.initial, self.n = initial, n

    def decide(self, obs, limit):
        return self.n


def test_shrinking_the_window_holds_admissions_until_inflight_drops_below_it():
    """Four holders at once under limit 4; the limit drops to 2 while they hold; releasing them
    one by one admits a waiter only once fewer than 2 are in flight."""
    ticks: list[Tick] = []

    async def go():
        holding: list[int] = []
        releases = {i: asyncio.Event() for i in range(6)}

        async def holder(limiter, i):
            async with limiter.slot():
                holding.append(i)
                await releases[i].wait()
                holding.remove(i)

        async with AdaptiveLimiter(cast(Fixed, ShrinkTo(4, 2)), on_tick=ticks.append) as limiter:
            tasks = [asyncio.ensure_future(holder(limiter, i)) for i in range(6)]
            await until(lambda: len(holding) == 4, "four holders at once")
            first_four = list(holding)
            await until(lambda: any(t["limit"] == 2 for t in ticks), "the shrink to 2")
            await asyncio.sleep(0.05)
            assert len(holding) == 4  # a shrink never evicts a holder

            waiting = [i for i in range(6) if i not in first_four]
            for released, i in enumerate(first_four[:3], start=1):
                releases[i].set()
                if released < 3:  # 3, then 2 in flight: not below the limit, nobody admitted
                    await asyncio.sleep(0.05)
                    assert not any(w in holding for w in waiting), (released, holding)
            await until(lambda: any(w in holding for w in waiting), "one waiter admitted")
            await asyncio.sleep(0.05)
            assert len(holding) == 2  # 1 left of the first four + exactly one waiter

            for e in releases.values():
                e.set()
            await asyncio.gather(*tasks)

    run_checked(go)


def test_cancellation_churn_never_leaks_a_slot():
    """Holders and waiters cancelled at random points: afterwards the full window is still
    usable, and no more than the window can hold at once."""
    rng = random.Random(7)

    async def hold(limiter, seconds):
        async with limiter.slot():
            await asyncio.sleep(seconds)

    async def go():
        async with AdaptiveLimiter(Fixed(3)) as limiter:
            tasks = [asyncio.ensure_future(hold(limiter, rng.uniform(0, 0.02))) for _ in range(200)]
            for _ in range(100):
                await asyncio.sleep(rng.uniform(0, 0.002))
                rng.choice(tasks).cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

            inside: list[int] = []
            release = asyncio.Event()

            async def occupy(i):
                async with limiter.slot():
                    inside.append(i)
                    await release.wait()

            occupants = [asyncio.ensure_future(occupy(i)) for i in range(4)]
            await until(lambda: len(inside) == 3, "all three slots back")
            await asyncio.sleep(0.05)
            assert len(inside) == 3  # and the fourth waits
            release.set()
            await asyncio.gather(*occupants)

    run_checked(go)


def test_the_controller_hears_backpressure_while_the_row_is_still_retrying(stub):
    """Pressure is reported on the first failed attempt, not when the row gives up: a row
    backing off for minutes must not hide an overload from the controller meanwhile."""
    stub.status_for = lambda request: 429
    ticks: list[Tick] = []

    async def go():
        async with AdaptiveClient(stub.endpoint, window=Fixed(2), on_tick=ticks.append) as client:
            post = asyncio.ensure_future(client.post(default_to_request({"text": "hi"})))
            await until(lambda: any(t["bp"] for t in ticks), "a tick with backpressure")
            still_retrying = not post.done()
            post.cancel()
            await asyncio.gather(post, return_exceptions=True)
            return still_retrying

    assert run_checked(go)


class Sequence:
    """A controller that starts at `initial`, then asks for each limit in turn, then holds. A
    stand-in like ShrinkTo, cast to Fixed where it is passed."""

    last_reason = "test"

    def __init__(self, initial: int, limits: list[int]):
        self.initial, self.limits = initial, list(limits)

    def decide(self, obs, limit):
        return self.limits.pop(0) if self.limits else limit


def test_a_cancellation_right_after_an_immediate_admission_leaks_no_slot():
    """A task admitted at once and cancelled at its next await must give the slot back.
    (anyio before 4.16.0 released the wrong borrower when a cancel landed at that checkpoint:
    this test pins the anyio>=4.16.0 floor.)"""

    async def go():
        async with AdaptiveLimiter(Fixed(2)) as limiter:

            async def hold():
                async with limiter.slot():
                    await asyncio.sleep(10)

            task = asyncio.ensure_future(hold())
            asyncio.get_running_loop().call_soon(task.cancel)  # lands on the first checkpoint
            results = await asyncio.gather(task, return_exceptions=True)
            assert isinstance(results[0], asyncio.CancelledError), results
            assert limiter.inflight == 0
            async with limiter.slot(), limiter.slot():  # both slots are usable again
                assert limiter.inflight == 2

    run_checked(go)


def test_growing_after_a_shrink_admits_only_up_to_the_new_limit():
    """Four held at limit 4; shrink to 2, then grow to 3: three would still be too many with
    four in flight, so the queued waiter stays queued. (anyio before 4.14.2 admits it: this test pins
    the anyio floor.)"""
    ticks: list[Tick] = []

    async def go():
        async with AdaptiveLimiter(cast(Fixed, Sequence(4, [2, 3])), on_tick=ticks.append) as limiter:
            holders = [limiter.slot() for _ in range(4)]
            for slot in holders:
                await slot.__aenter__()
            queued = limiter.slot()
            waiter = asyncio.ensure_future(queued.acquire())
            await until(lambda: any(t["limit"] == 3 for t in ticks), "the grow to 3")
            await asyncio.sleep(0.05)
            assert not waiter.done() and limiter.inflight == 4
            for slot in holders:
                await slot.__aexit__(None, None, None)
            await asyncio.wait_for(waiter, 2.0)
            queued.release()
            assert limiter.inflight == 0

    run_checked(go)


def test_a_release_and_immediate_reentry_does_not_jump_a_queued_waiter():
    """At limit 1 with a waiter queued, a holder that leaves and asks again in the same step
    (no await between) goes behind the waiter: never two holders at limit 1. (anyio before 4.15.0
    hands the freed token to both: this test pins the anyio floor.)"""

    async def go():
        async with AdaptiveLimiter(Fixed(1)) as limiter:
            first = limiter.slot()
            await first.__aenter__()
            queued = limiter.slot()
            waiter = asyncio.ensure_future(queued.acquire())
            await until(lambda: limiter.inflight == 1 and not waiter.done(), "the waiter queued")
            await asyncio.sleep(0.01)
            again_slot = limiter.slot()

            async def leave_and_ask_again():
                await first.__aexit__(None, None, None)  # frees the token: the waiter's turn...
                await again_slot.__aenter__()  # ...asked for again before the waiter has run

            again = asyncio.ensure_future(leave_and_ask_again())
            await asyncio.sleep(0.05)
            assert limiter.inflight == 1, limiter.inflight
            assert waiter.done() and not again.done()
            again.cancel()
            await asyncio.gather(again, return_exceptions=True)
            queued.release()
            assert limiter.inflight == 0

    run_checked(go)


def test_one_task_may_hold_several_slots_and_another_may_release_them():
    """Slots are the borrowers, not tasks: one task can hold two, and a slot acquired in one task
    can be released in another (the hand-off from an admission task to a worker)."""

    async def go():
        async with AdaptiveLimiter(Fixed(3)) as limiter:
            first, second = limiter.slot(), limiter.slot()
            await first.acquire()
            await second.acquire()
            assert limiter.inflight == 2
            done = asyncio.get_running_loop().create_future()

            async def worker():
                second.release()  # another task gives it back
                done.set_result(None)

            await asyncio.ensure_future(worker())
            await done
            assert limiter.inflight == 1
            first.release()
            assert limiter.inflight == 0

    run_checked(go)


def test_a_slot_is_entered_once():
    async def go():
        async with AdaptiveLimiter(Fixed(1)) as limiter:
            slot = limiter.slot()
            async with slot:  # held: entering it again raises
                with pytest.raises(RuntimeError, match="entered once"):
                    await slot.__aenter__()
            assert limiter.inflight == 0

            holder, queued = limiter.slot(), limiter.slot()
            await holder.acquire()
            first_wait = asyncio.ensure_future(queued.acquire())
            await until(lambda: not first_wait.done(), "the slot queued")
            await asyncio.sleep(0.01)
            with pytest.raises(RuntimeError, match="entered once"):  # queued: a second wait raises
                await queued.acquire()
            holder.release()
            await asyncio.wait_for(first_wait, 2.0)  # the first wait was not stranded
            queued.release()
            assert limiter.inflight == 0

    run_checked(go)


class CountingClient(HttpClient):
    """Counts requests in flight on the client side. The stub's own count would also include a
    cancelled request the server is still answering, which the client has already dropped."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.inflight = self.peak = 0

    async def post(self, *a, **kw):
        self.inflight += 1
        self.peak = max(self.peak, self.inflight)
        try:
            return await super().post(*a, **kw)
        finally:
            self.inflight -= 1


def test_concurrent_callers_elect_one_prober_and_pass_only_when_it_closes(stub):
    from saturate.transport import call_endpoint, make_json_request

    healthy = threading.Event()
    stub.status_for = lambda request: 200 if healthy.is_set() else 503
    stub.latency_s = 0.01

    async def go():
        breaker = Breaker(threshold=1, probe_interval=0.01)
        breaker.fail()
        client = CountingClient()
        req = make_json_request("/chat/completions", default_to_request({"text": "hi"}))
        async with client:
            calls = [
                asyncio.ensure_future(call_endpoint(client, stub.endpoint, req, breaker, lambda _: None))
                for _ in range(10)
            ]
            await until(lambda: stub.requests >= 3, "three failed recovery trials")
            assert not any(c.done() for c in calls)  # nobody passes an open circuit
            assert client.peak == 1  # one trial at a time while open, never ten
            healthy.set()
            results = await asyncio.wait_for(asyncio.gather(*calls), 5.0)
        assert all(resp is not None and err is None for resp, err in results)
        return breaker

    breaker = run_checked(go)
    assert breaker.opens == 1
    assert stub.probes == 0  # real requests only, zero synthetic probes


def test_a_cancelled_prober_hands_over_and_the_waiters_pass_only_when_it_closes(stub):
    from saturate.transport import call_endpoint, make_json_request

    healthy = threading.Event()
    stub.status_for = lambda request: 200 if healthy.is_set() else 503
    stub.latency_s = 0.01

    async def go():
        breaker = Breaker(threshold=1, probe_interval=0.01)
        breaker.fail()
        client = CountingClient()
        req = make_json_request("/chat/completions", default_to_request({"text": "hi"}))
        async with client:
            trialer = asyncio.ensure_future(
                call_endpoint(client, stub.endpoint, req, breaker, lambda _: None)
            )
            await until(lambda: stub.requests >= 1, "the first caller trialing")
            waiters = [
                asyncio.ensure_future(call_endpoint(client, stub.endpoint, req, breaker, lambda _: None))
                for _ in range(2)
            ]
            await asyncio.sleep(0.02)
            trialer.cancel()
            await asyncio.gather(trialer, return_exceptions=True)
            at_cancel = stub.requests
            await until(lambda: stub.requests >= at_cancel + 2, "a waiter trialing in its place")
            assert not any(w.done() for w in waiters)  # still open: nobody passes
            assert client.peak == 1
            healthy.set()
            results = await asyncio.wait_for(asyncio.gather(*waiters), 5.0)
        assert all(resp is not None and err is None for resp, err in results)
        return breaker

    breaker = run_checked(go)
    assert breaker.opens == 1  # one shared outage epoch: cancelling a trial never double-counts opens
    assert stub.probes == 0


def test_an_open_breaker_gives_up_on_time_whatever_the_probe_interval(stub):
    """max_open_s bounds the whole outage: trials and the sleeps between them are cut to it."""
    import time

    from saturate.http import HttpClient
    from saturate.transport import Breaker, FatalTransportError, call_endpoint, make_json_request

    stub.status_for = lambda request: 503

    async def go():
        breaker = Breaker(threshold=1, probe_interval=30.0, max_open_s=0.3)
        breaker.fail()
        req = make_json_request("/chat/completions", default_to_request({"text": "hi"}))
        async with HttpClient() as client:
            t = time.monotonic()
            with pytest.raises(FatalTransportError):
                await call_endpoint(client, stub.endpoint, req, breaker, lambda _: None)
            return time.monotonic() - t

    assert asyncio.run(go()) < 2.0


def test_an_open_breaker_gives_up_on_time_when_a_probe_hangs(stub):
    import time

    from saturate.http import HttpClient
    from saturate.transport import Breaker, FatalTransportError, call_endpoint, make_json_request

    stub.latency_s = 1.0  # every trial hangs longer than the breaker may stay open (0.3 s)

    async def go():
        breaker = Breaker(threshold=1, probe_interval=0.01, max_open_s=0.3)
        breaker.fail()
        req = make_json_request("/chat/completions", default_to_request({"text": "hi"}))
        async with HttpClient() as client:
            t = time.monotonic()
            with pytest.raises(FatalTransportError):
                await call_endpoint(client, stub.endpoint, req, breaker, lambda _: None)
            return time.monotonic() - t

    assert asyncio.run(go()) < 2.0


@pytest.mark.internals
def test_a_run_that_loses_a_row_raises_and_writes_no_marker(stub, tmp_path, monkeypatch):
    """The row count at the end of a run: a row lost on its way to the sink (here the writer
    drops the first one it gets) fails the run instead of certifying it complete."""
    import saturate.writer as writer

    append = writer._Writer._append
    dropped = []

    def lossy_append(self, batch):
        if not dropped:
            dropped.append(batch[0])
            batch = batch[1:]
        append(self, batch)

    monkeypatch.setattr(writer._Writer, "_append", lossy_append)
    with pytest.raises(saturate.RowsLostError, match="1 of 5 rows"):
        pump(
            rows(5),
            default_to_request,
            default_parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, REPLY_SCHEMA),
            window=Fixed(2),
            fail_fast=0,
        )
    assert not list(tmp_path.glob("__saturate/completions/*.done"))
    stats = pump(
        rows(5),
        default_to_request,
        default_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, REPLY_SCHEMA),
        window=Fixed(2),
        fail_fast=0,
    )  # the re-run fills the gap
    assert stats.rows_processed == 1 and stats.rows_unaccounted == 0


@pytest.mark.internals
def test_writer_flush_due_in_returns_none_after_failure(tmp_path):
    """Once the writer has recorded a failure, _flush_due_in() must return None (never 0.0),
    preventing a tight CPU busy-spin loop while draining queued rows before _END."""
    import time

    from saturate import ParquetSink
    from saturate.stats import Stats
    from saturate.writer import _Writer

    sink = ParquetSink(tmp_path / "out", REPLY_SCHEMA, flush_every=100, flush_interval_s=0.01)
    w = _Writer(sink, Stats())
    try:
        w._oldest_unflushed = time.monotonic() - 10.0  # overdue
        assert w._flush_due_in() == 0.0
        w.failure = OSError("disk full")
        assert w._flush_due_in() is None
    finally:
        w._thread.shutdown(wait=False)


@pytest.mark.internals
def test_duck_typed_controller_without_last_reason_runs_ticks(monkeypatch):
    """A minimal custom controller implementing only decide(obs, limit) passes preflight and
    runs ticks cleanly (defaulting tick reason to 'hold') instead of crashing on AttributeError."""
    from typing import Any, cast

    import saturate.core as core_mod
    from saturate.core import AdaptiveLimiter, _check_window
    from saturate.telemetry import Tick

    seen_ticks: list[Tick] = []

    class MinimalController:
        def __init__(self):
            self.calls = 0

        def decide(self, obs, limit: int) -> int:
            self.calls += 1
            return limit

    ctrl = MinimalController()
    _check_window(ctrl)
    monkeypatch.setattr(core_mod, "TICK_S", 0.01)

    async def exercise():
        async with AdaptiveLimiter(cast(Any, ctrl), on_tick=seen_ticks.append) as lim:
            async with lim.slot():
                await until(lambda: len(seen_ticks) >= 1, "at least one tick")

    asyncio.run(exercise())
    assert ctrl.calls >= 1
    assert seen_ticks and all(t["reason"] == "hold" for t in seen_ticks)


@pytest.mark.internals
def test_pump_cancel_during_success_ids_never_races_flush(stub):
    """Cancelling pump() on an ordinary iterable while custom Sink.success_ids() is still
    running must never start the writer or race flush() against success_ids()."""
    in_scan = threading.Event()
    release_scan = threading.Event()
    race_seen = False
    flushed = 0

    class SlowScanSink:
        def success_ids(self) -> set[str]:
            in_scan.set()
            release_scan.wait(5.0)
            return set()

        def append(self, id: str, row: dict[str, Any], /) -> None:
            nonlocal race_seen
            if not release_scan.is_set():
                race_seen = True

        def flush(self) -> None:
            nonlocal race_seen, flushed
            if not release_scan.is_set():
                race_seen = True
            flushed += 1

    async def go():
        task = asyncio.create_task(
            saturate._pump(
                rows(3),
                default_to_request,
                default_parse,
                endpoint=stub.endpoint,
                sink=SlowScanSink(),
                window=Fixed(2),
                shard=(0, 1),
                read_timeout=None,
                route="/chat/completions",
                extra_headers=None,
                retry_errors=False,
                id_key=None,
                id_fn=None,
            )
        )
        await until(in_scan.is_set, "success_ids started")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release_scan.set()

    run_checked(go)
    assert not race_seen
    assert flushed == 0


def test_drain_under_anyio_cancel_scope_flushes_cleanly():
    """A single enclosing AnyIO CancelScope cancellation (e.g. move_on_after) must let
    drain() finish handing over and flushing buffered rows, not trigger a spurious second
    cancel."""
    import anyio

    in_append = threading.Event()
    release_append = threading.Event()
    flushed_before_exit = False

    class BlockingSink(RecordingSink):
        def append(self, id, row, /):
            if id == "r0":
                in_append.set()
                release_append.wait(5.0)
            super().append(id, row)

    sink = BlockingSink()

    async def source():
        yield Done("r0", {}, {"reply": "ok0"}, None)
        await asyncio.sleep(30)

    async def go():
        nonlocal flushed_before_exit
        with anyio.CancelScope() as outer:

            async def trigger():
                await until(in_append.is_set, "writer entered append")
                outer.cancel()
                await asyncio.sleep(0.05)
                release_append.set()

            trig = asyncio.create_task(trigger())
            try:
                await drain(source(), sink)
            finally:
                flushed_before_exit = sink.flushed == 1
                await trig
        assert outer.cancelled_caught

    run_checked(go)
    assert flushed_before_exit
    assert [r["id"] for r in sink.appended] == ["r0"]


def test_drain_outer_anyio_cancel_during_final_flush_still_propagates():
    """If an enclosing AnyIO CancelScope cancels during drain()'s final flush, the flush
    completes durably first and cancellation is delivered right after."""
    import anyio

    in_flush = threading.Event()
    release_flush = threading.Event()

    class SlowFlushSink(RecordingSink):
        def flush(self):
            in_flush.set()
            release_flush.wait(5.0)
            super().flush()

    sink = SlowFlushSink()

    async def source():
        yield Done("r0", {}, {"reply": "ok0"}, None)

    async def go():
        with anyio.CancelScope() as outer:

            async def trigger():
                await until(in_flush.is_set, "writer entered final flush")
                outer.cancel()
                await asyncio.sleep(0.05)
                release_flush.set()

            trig = asyncio.create_task(trigger())
            try:
                await drain(source(), sink)
            finally:
                await trig
        assert outer.cancelled_caught

    run_checked(go)
    assert sink.flushed == 1
    assert [r["id"] for r in sink.appended] == ["r0"]


def test_independent_row_cancellation_fails_run_without_wedging_backlog():
    """If a custom send() raises CancelledError independently of run cancellation, through()
    must release its backlog permit and fail the run instead of wedging backlog=1."""

    class CancellingClient:
        def __init__(self, lim: AdaptiveLimiter) -> None:
            self.limiter = lim

        async def send(self, req, route="/chat/completions", on_admit=None):
            if on_admit is not None:
                on_admit()
            raise asyncio.CancelledError("inner cancel")

    async def go():
        async with AdaptiveLimiter(Fixed(2)) as lim:
            async with through(
                cast(Any, CancellingClient(lim)),
                rows(3),
                lambda r: r,
                lambda row, body: {"reply": "ok"},
                backlog=1,
            ) as results:
                async for _ in results:
                    pass

    with pytest.raises(RuntimeError, match="cancelled independently"):
        run_checked(go)


def test_overlapping_limiter_and_client_entry_rejected_and_reentry_resets_counters():
    """Nested/concurrent __aenter__ on an already-running AdaptiveLimiter or AdaptiveClient
    fails fast without corrupting the active run; sequential re-entry clears per-run
    ticks and retries_total."""
    from saturate import AdaptiveClient
    from saturate.core import Attempt

    async def go():
        lim = AdaptiveLimiter(Fixed(4))
        async with lim:
            lim.observe(Attempt(ok=False, retry=True))
            await lim._tick()
            assert lim.retries_total == 1 and len(lim.ticks) == 1
            with pytest.raises(RuntimeError, match="already running"):
                await lim.__aenter__()
            assert lim.running
        assert not lim.running
        async with lim:
            assert lim.retries_total == 0
            assert lim.ticks == []

        client = AdaptiveClient("http://127.0.0.1:1", Fixed(4))
        async with client:
            with pytest.raises(RuntimeError, match="already entered"):
                await client.__aenter__()
            assert client.limiter.running
        assert client._client.closed

    run_checked(go)


def test_skip_done_snapshots_mutable_set_returned_by_custom_sink():
    """If a custom sink returns its own mutable set from success_ids(), mutating that set
    during iteration must not shift skip_done()'s prior-done membership or stats."""
    from saturate.stats import Stats

    class LiveSetSink:
        def __init__(self) -> None:
            self.ids = {"r0"}

        def success_ids(self) -> set[str]:
            return self.ids

        def append(self, id: str, row: dict[str, Any], /) -> None:
            self.ids.add(id)

        def flush(self) -> None:
            pass

    sink = LiveSetSink()
    stats = Stats()
    kept: list[str] = []
    for rid, _ in skip_done([("r0", {}), ("r1", {}), ("r2", {})], sink, stats=stats):
        kept.append(rid)
        sink.ids.add("r2")  # simulate in-run mutation of the sink's internal set
    assert kept == ["r1", "r2"]
    assert stats.rows_done_prior == 1


def test_rolling_map_never_exceeds_window_on_larger_executor():
    """rolling_map(..., window=2) must never have more than 2 calls in flight concurrently,
    even when backed by an executor with more worker threads."""
    from concurrent.futures import ThreadPoolExecutor

    from saturate.source import rolling_map

    lock = threading.Lock()
    active = 0
    peak = 0

    def work(x: int) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return x * 2

    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(rolling_map(range(10), work, executor=pool, window=2))
    assert out == [i * 2 for i in range(10)]
    assert peak <= 2


def test_enclosing_anyio_cancel_scope_does_not_misclassify_rows_as_independent_cancel(caplog):
    """Cancelling an enclosing AnyIO CancelScope (e.g. move_on_after) around through()+drain()
    must not trigger _row()'s independent-cancellation RuntimeError or log a bogus failure."""
    import anyio

    class SlowClient:
        def __init__(self, lim: AdaptiveLimiter) -> None:
            self.limiter = lim
            self.started = asyncio.Event()

        async def send(self, req, route="/chat/completions", on_admit=None):
            if on_admit is not None:
                on_admit()
            self.started.set()
            await asyncio.sleep(30)
            return None, None

    async def go():
        async with AdaptiveLimiter(Fixed(2)) as lim:
            client = SlowClient(lim)
            with anyio.CancelScope() as outer:

                async def trigger():
                    await client.started.wait()
                    outer.cancel()

                trig = asyncio.create_task(trigger())
                try:
                    async with through(
                        cast(Any, client), rows(2), lambda r: r, lambda b: {"reply": "ok"}
                    ) as results:
                        await drain(results, RecordingSink())
                finally:
                    await trig
            assert outer.cancelled_caught

    caplog.clear()
    run_checked(go)
    assert "cancelled independently" not in caplog.text
