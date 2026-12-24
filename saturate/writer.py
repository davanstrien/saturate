"""drain(): finished rows into the sink, written off the event loop. Design: docs/pipeline.md.

    results ──▶ drain ──▶ [queue] ──▶ writer thread ──▶ sink

drain takes finished rows and hands them to the writer. The writer is one thread that owns the
sink: every call that touches the sink's state runs there, in order, so nothing races and a slow
write never blocks the requests in flight.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterable, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import anyio

from saturate import settings
from saturate._protocol import (
    RowRejected,
    Shard,
    Sink,
    cap_error,
)
from saturate._protocol import (
    SinkHooks as SinkHooks,
)
from saturate._protocol import (
    sink_hooks as sink_hooks,
)
from saturate.core import Done
from saturate.pipeline import Results
from saturate.settings import Setting
from saturate.stats import Stats
from saturate.transport import FatalTransportError, usage_tokens

log = logging.getLogger(__name__)

_FAIL_FAST = Setting("fail_fast", whole=True)

WRITER_QUEUE = 256  # finished rows waiting for the writer; a full queue makes drain wait
_END = object()  # sentinel put in the writer's queue after the last row (the queue is never closed)


async def drain(
    results: AsyncIterable[Done],
    sink: Sink,
    shard: Shard = (0, 1),
    stats: Stats | None = None,
    *,
    fail_fast: int = 0,
) -> Stats:
    """Write every finished row to the sink; returns the run's Stats.

    However the run ends, the rows that already finished are written. If you cancel, drain
    stops the run, takes the finished rows still waiting, and waits for them to be written
    before the cancellation goes on (a second cancel stops waiting; the writing goes on by
    itself). If writing fails, drain stops reading at once and raises the write error.
    Completion markers are pump()'s job.

    When `fail_fast > 0`, failures (HTTP, `parse()`, or `RowRejected` from `sink.append()`)
    are held in memory until the first row succeeds. If `fail_fast` rows fail before any
    succeeds, or if the stream ends cleanly with 0 successes and at least one failure, drain
    raises `FatalTransportError` without storing any held errors so a fixed re-run retries
    them. Non-positive values disable the check."""
    fail_fast = settings.coerce("drain()", (_FAIL_FAST,), {"fail_fast": fail_fast})["fail_fast"]
    fail_fast = max(0, fail_fast)
    stats = stats if stats is not None else Stats()
    is_results = isinstance(results, Results)
    on_release: Callable[[int], None] | None = results.release if is_results else None
    on_reject: Callable[[], None] | None = results.note_rejected if is_results else None
    writer = _Writer(sink, stats, fail_fast=fail_fast, on_release=on_release, on_reject=on_reject)
    caller_error: BaseException | None = None
    holding: Done | None = None  # taken from `results`, not yet with the writer
    try:
        if is_results:
            results.defer_release()
        writer.start()
        async with _closing(results):
            with anyio.CancelScope() as reading:
                writer.on_failure = reading.cancel  # a failed write stops the reading straight away
                try:
                    done: Done | None = None
                    async for done in results:
                        holding = done
                        await writer.put(done)
                        holding = None
                        done = None
                except asyncio.CancelledError as e:
                    if reading.cancel_called:  # the writer failed: the scope ends the reading
                        raise
                    caller_error = e
                except BaseException as e:
                    caller_error = e
            cancelled = isinstance(caller_error, asyncio.CancelledError)
            # one cleanup, in order: the finished rows still waiting (on a cancel), then the end
            producer_failed = results.failed if is_results else False
            cleanup = asyncio.ensure_future(
                _close(
                    results,
                    writer,
                    holding,
                    hand_over=cancelled,
                    failed=caller_error is not None or producer_failed,
                )
            )
            holding = None
            await _wait_out(cleanup, cancelled_before=cancelled)
    finally:
        if is_results:
            results.restore_release()
    # The first failure is the error. A failed write stops the reading at once, so drain ends
    # without an error of its own: an error the caller hit (a cancel included) came first.
    if caller_error is not None:
        if writer.failure is not None:
            log.warning(f"writing also failed: {writer.failure!r}")
        raise caller_error
    if writer.failure is not None:
        raise writer.failure
    return stats


async def _close(
    results: AsyncIterable[Done], writer: _Writer, holding: Done | None, hand_over: bool, failed: bool
) -> None:
    """Finish the writing, in order: on a cancel, stop the run and hand over every finished row
    still waiting; on writer failure, stop the producer during cleanup; then tell the writer
    there are no more and wait."""
    is_results = isinstance(results, Results)
    if hand_over:
        pending_handover: list[Done] = []
        if holding is not None:
            pending_handover.append(holding)
            holding = None
        try:
            if is_results:
                await results.stop()
                pending_handover.extend(results.take_waiting())
            while pending_handover:
                await writer.put(pending_handover.pop(0))
        except Exception as e:
            log.warning(f"stopped before every finished row was handed over: {e!r}")
        finally:
            if pending_handover:
                writer.release(len(pending_handover))
    else:
        if writer.failure is not None and is_results:
            try:
                await results.stop()
            except Exception as e:
                log.warning(f"stopping producer after writer failure failed: {e!r}")
        if holding is not None:
            writer.release(1)
    await writer.finish(failed=failed)


def _closing(results):
    """Close the results stream on the way out when it can be closed: a sink error must stop
    the pipeline feeding it, or its requests keep running with no consumer."""
    return contextlib.aclosing(results) if hasattr(results, "aclose") else contextlib.nullcontext()


async def _wait_out(task: asyncio.Future, cancelled_before: bool) -> None:
    """Wait for `task`. The first cancel of the drain does not stop the waiting (it is raised
    once the task is done); any later one does, and the task goes on by itself.

    Shields enclosing AnyIO cancel scopes so a single scope cancellation (e.g. `move_on_after`)
    does not re-fire as a spurious second cancel, while still letting a second native
    `asyncio.CancelledError` escape immediately."""
    cancelled_here = False
    with anyio.CancelScope(shield=True):
        while True:
            try:
                await asyncio.shield(task)
                break
            except asyncio.CancelledError:
                if cancelled_before or cancelled_here:
                    raise
                cancelled_here = True
    if cancelled_here:
        raise asyncio.CancelledError
    if not cancelled_before:
        await anyio.lowlevel.checkpoint_if_cancelled()


class _Writer:
    """One thread owns the sink. Rows arrive on a queue; the writer task takes every row
    waiting and appends them in one call to the thread. A sink flushes inside `append` on its
    own row, byte or age triggers (`ParquetSink._flush_due`); when none arrive for the sink's
    flush interval, the writer calls `flush()` itself. The queue is never closed: `finish()`
    puts the `_END` sentinel after the last row."""

    def __init__(
        self,
        sink: Sink,
        stats: Stats,
        *,
        fail_fast: int = 0,
        on_release: Callable[[int], None] | None = None,
        on_reject: Callable[[], None] | None = None,
    ):
        self.sink, self.stats = sink, stats
        self._on_reject = on_reject
        self.hooks = sink_hooks(sink)
        if (self.hooks.append_error is None) != (self.hooks.error_ids is None):
            got = "append_error" if self.hooks.append_error is not None else "error_ids"
            raise TypeError(
                f"ErrorSink requires BOTH append_error(id, error) and error_ids() "
                f"(got only {got} on {type(sink).__name__})."
            )
        self.failure: BaseException | None = None
        self.on_failure: Callable[[], None] = lambda: None
        self._fail_fast: int = fail_fast
        self._succeeded: bool = fail_fast == 0
        self._held: list[tuple[str, str, str]] = []
        self._on_release = on_release
        # When paired with Results (on_release set), backlog bounds total rows across pipeline
        # and writer queue, so no second queue cap is needed.
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=0 if on_release is not None else WRITER_QUEUE)
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="saturate-writer")
        self._task: asyncio.Task | None = None
        self._next_row: asyncio.Future | None = None  # a get waiting for the next row
        self._ended = False  # drain said there are no more rows
        self._run_failed = False
        self._oldest_unflushed: float | None = None  # monotonic time of the oldest row not yet flushed

    def release(self, n: int) -> None:
        """Release `n` deferred backlog permits on the event loop."""
        if n > 0 and self._on_release is not None:
            self._on_release(n)

    def start(self) -> None:
        self._task = asyncio.ensure_future(self._run())

    async def put(self, done: Done) -> None:
        """Give the writer a finished row; waits while its queue is full. A row either is in
        the queue when this returns or is not if it raised: never half."""
        if self._task is not None and self._task.done():
            log.warning(f"the writer has finished; row {done.id} was not written")
            self.release(1)
            return
        await self._queue.put(done)

    async def finish(self, failed: bool) -> None:
        """No more rows: put the `_END` sentinel (the queue is not closed), let the writer write
        what it holds, flush, and stop."""
        self._run_failed = self._run_failed or failed
        try:
            await self._queue.put(_END)
            if self._task is not None:
                await self._task
        finally:
            self._thread.shutdown(wait=False)  # idle by now: the thread exits on its own

    async def _run(self) -> None:
        """The writer task: write each batch, flush when quiet, flush at the end. After a failed
        write it keeps taking rows (and drops them), so a sender never waits on a full queue."""
        try:
            while (batch := await self._next_batch()) is not None:
                if batch:
                    n = len(batch)
                    try:
                        if self.failure is None:
                            await self._call(self._append, batch)
                    finally:
                        batch = None
                        self.release(n)
                elif self.failure is None and self._oldest_unflushed is not None:
                    await self._call(self._flush)
        finally:
            if self._next_row is not None:
                if self._next_row.done() and not self._next_row.cancelled():
                    item = self._next_row.result()
                    if item is not _END:
                        self.release(1)
                else:
                    self._next_row.cancel()  # a pending get: the row it would take stays in the queue
                self._next_row = None
            leftover = sum(1 for item in self._take_waiting() if item is not _END)
            if leftover:
                self.release(leftover)
        await self._call(self._finish)

    def _flush_due_in(self) -> float | None:
        """Seconds until the oldest buffered row reaches the sink's flush interval (None: no
        timer, nothing buffered, no interval, or writer already failed). A stream that slows down
        cannot hold a row longer than the interval by trickling rows in just under it."""
        interval = self.hooks.flush_interval_s
        if interval is None or self._oldest_unflushed is None or self.failure is not None:
            return None
        return max(0.0, interval - (time.monotonic() - self._oldest_unflushed))

    async def _next_batch(self) -> list[Done] | None:
        """Every row waiting now (at least one); [] once the oldest buffered row has waited the
        sink's flush interval; None once `finish()` has put `_END` after the last row."""
        if self._ended:
            return None
        if self._next_row is None:  # kept across quiet intervals, so no row is ever dropped
            self._next_row = asyncio.ensure_future(self._queue.get())
        done, _ = await asyncio.wait({self._next_row}, timeout=self._flush_due_in())
        if not done:
            return []
        batch = [self._next_row.result(), *self._take_waiting()]
        self._next_row = None
        if _END in batch:
            self._ended = True
            batch = [d for d in batch if d is not _END]
            return batch or None
        return batch

    def _take_waiting(self) -> list:
        taken = []
        while True:
            try:
                taken.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                return taken

    async def _call(self, call: Callable[..., None], *args) -> None:
        """Run `call` in the writer thread; a failure is recorded, stops the reading, and from
        then on rows are dropped."""
        try:
            await asyncio.get_running_loop().run_in_executor(self._thread, call, *args)
        except Exception as e:
            if self.failure is None:
                self.failure = e
                self.on_failure()

    # --- in the writer thread ------------------------------------------------------------------

    def _append_to_sink(self, row_id: str, payload: dict[str, Any]) -> None:
        self.sink.append(row_id, payload)
        if self._oldest_unflushed is None:
            self._oldest_unflushed = time.monotonic()

    def _store_error(self, row_id: str, capped_err: str, kind: str) -> None:
        self.stats.rows_failed += 1
        self.stats.error_counts[kind] = self.stats.error_counts.get(kind, 0) + 1
        if self.hooks.append_error is not None:
            self.hooks.append_error(row_id, capped_err)
            if self._oldest_unflushed is None:
                self._oldest_unflushed = time.monotonic()

    def _handle_failure(self, row_id: str, capped_err: str, kind: str) -> None:
        if self._succeeded:
            self._store_error(row_id, capped_err, kind)
            return
        self._held.append((row_id, capped_err, kind))
        if len(self._held) >= self._fail_fast:
            first = self._held[0][1]
            self._held.clear()
            raise FatalTransportError(
                f"the first {self._fail_fast} rows all failed, so the run stopped without storing "
                f"them. First error: {first}. Fix the cause and re-run (these rows will be retried), "
                "or pass fail_fast=0 to disable this check"
            )

    def _append(self, batch: list[Done]) -> None:
        for done in batch:
            # tokens and finish reasons were spent on any response the server returned,
            # even when parse() raised or the sink rejected the output
            _record_usage(done, self.stats)
            if done.error is not None:
                kind = done.error_kind if done.error_kind is not None else error_class(done.error)
                self._handle_failure(done.id, cap_error(done.error), kind)
                continue
            assert done.out is not None  # a row without an error has an output
            # id/error are reserved keys and never passed in payload — a parse returning e.g.
            # the OpenAI response id must not collide with sink identity or fail validation
            payload = (
                {k: v for k, v in done.out.items() if k not in ("id", "error")}
                if "id" in done.out or "error" in done.out
                else done.out
            )
            try:
                self._append_to_sink(done.id, payload)
            except RowRejected as e:
                if self._on_reject is not None:
                    self._on_reject()
                self._handle_failure(done.id, cap_error(f"parse output not storable: {e}"), "schema")
                continue
            self.stats.rows_processed += 1
            if not self._succeeded:
                self._succeeded = True
                held = self._held
                self._held = []
                for hid, herr, hkind in held:
                    self._store_error(hid, herr, hkind)
        if self.hooks.buffered_since is not None:
            # ParquetSink checks flush_every, flush_bytes and flush_interval_s inside append():
            # mirror its real buffer clock so the quiet-buffer timer does not fire early.
            self._oldest_unflushed = self.hooks.buffered_since()

    def _flush(self) -> None:
        self.sink.flush()
        self._oldest_unflushed = None

    def _finish(self) -> None:
        """The last flush. Under fail_fast, a clean end with 0 successes discards held failures
        and raises FatalTransportError; a failed or cancelled run discards held failures silently.
        After a failure, a flush that fails too is logged: the first error is the one raised."""
        if not self._succeeded and self._held:
            if not self._run_failed and self.failure is None:
                count, first = len(self._held), self._held[0][1]
                self._held.clear()
                raise FatalTransportError(
                    f"all {count} rows failed (0 succeeded), so the run stopped without storing "
                    f"them. First error: {first}. Fix the cause and re-run (these rows will be "
                    "retried), or pass fail_fast=0 to disable this check"
                )
            self._held.clear()
        try:
            self._flush()
        except Exception as e:
            if not self._run_failed and self.failure is None:
                raise
            log.warning(f"flush after a failed run also failed (the first error is raised): {e!r}")


def error_class(error: str) -> str:
    """Fallback classifier for legacy Done records without a structured `error_kind`."""
    if error.startswith("http "):
        parts = error.removeprefix("http ").split(":", 1)[0].split()
        code = parts[0] if parts else ""
        if code.isdigit():
            if error.startswith(
                (f"http {code}: response is not a JSON object:", f"http {code}: response is not valid JSON:")
            ):
                return f"http {code} (not json)"
            if error.startswith(
                (
                    f"http {code}: response is not text:",
                    f"http {code}: unsupported text charset ",
                    f"http {code}: response body is not valid ",
                )
            ):
                return f"http {code} (not text)"
            if error.startswith(f"http {code}: response is not bytes:"):
                return f"http {code} (not bytes)"
            if error.startswith(f"http {code}: server returned Content-Type "):
                return f"http {code} (content-type)"
            return f"http {code}"
        return "http"
    if error.startswith(("transport: ", "client: ")):
        prefix, rest = error.split(": ", 1)
        name = rest.split(":", 1)[0].strip()
        return f"{prefix}: {name}" if name else prefix
    if error.startswith("parse output not storable:"):
        return "schema"
    if error == "retry budget exhausted":
        return "retry budget exhausted"
    if error.startswith("request has ") and "admits at once" in error:
        return "engine limit"
    return "other"


def _record_usage(done: Done, stats: Stats) -> None:
    """Add tokens and finish reasons from a received response to `stats`."""
    prompt, completion = usage_tokens({"usage": done.usage})
    stats.prompt_tokens += prompt
    stats.completion_tokens += completion
    for reason in done.finish_reasons:
        stats.finish_reasons[reason] = stats.finish_reasons.get(reason, 0) + 1
