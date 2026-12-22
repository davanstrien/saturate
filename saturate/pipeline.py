"""through(): rows in, finished rows out. The design, in plain terms: docs/pipeline.md.

    input ──▶ reader ──▶ feeder ──▶ one task per row ──▶ results ──▶ (drain)
            (thread)                  (request + parse)

The reader pulls rows from the input in a thread; the feeder starts a task per row when there is
room; each row task builds the request, waits for a slot in the window, sends it and parses the
reply; a finished row goes into `results`, which the caller reads.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import logging
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
from typing import Any, cast

import anyio
from anyio.abc import TaskGroup

from saturate import settings
from saturate._protocol import cap_error
from saturate.core import AdaptiveClient, AdaptiveLimiter, Done
from saturate.settings import Setting
from saturate.transport import (
    FatalTransportError,
    Request,
    Response,
    finish_reasons,
    response_finish_reasons,
    response_usage,
)

log = logging.getLogger(__name__)

READ_AHEAD = 64  # rows the reader may read before the feeder has taken them
_PREPARE_WORKERS = Setting("prepare_workers", whole=True, low=0)
_FAIL_FAST = Setting("fail_fast", whole=True)
_BACKLOG = Setting("backlog", whole=True, low=1, optional=True)


@dataclasses.dataclass(frozen=True, slots=True)
class ResponseParser:
    """Opt into receiving the full `Response` (body, headers, status_code) in `parse`.

    Non-callable wrapper so `through()` and `pump()` never guess by function arity:

        pump(rows, to_request, ResponseParser(lambda row, resp: {
            "audio": resp.body,
            "sample_rate": int(resp.headers["x-sample-rate"]),
        }), endpoint, FileSink(out, ext=".wav", key="audio"))
    """

    fn: Callable[[dict[str, Any], Response], Mapping[str, Any]]

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"ResponseParser requires a callable, got {type(self.fn).__name__}")


ParseFn = (
    ResponseParser | Callable[[Any], Mapping[str, Any]] | Callable[[dict[str, Any], Any], Mapping[str, Any]]
)


class _Sentinel:
    pass


_END = _Sentinel()  # end sentinel in the queue after the last finished row (the queue is never closed)


class Results:
    """The finished rows, in the order they finished. Taking one makes room for another row to
    start (the backlog limit), so read it to the end, or leave the `async with` to stop the run.

    The rows travel in an asyncio.Queue, which is never closed: `_END` is put after the last
    finished row and re-queued on read so every later read sees the end too. A row handed to a
    reader that is cancelled before it resumes stays in the queue, so a cancel never loses a
    finished row."""

    def __init__(self, run: _Run):
        self._run = run

    def __aiter__(self) -> Results:
        return self

    async def __anext__(self) -> Done:
        done = await self._run.results.get()
        if isinstance(done, _Sentinel):
            self._run.results.put_nowait(_END)  # every later read sees the end too
            raise StopAsyncIteration
        self._run.backlog.release()
        return done

    def take_waiting(self) -> list[Done]:
        """Every finished row already waiting, without waiting for more."""
        taken: list[Done] = []
        while True:
            try:
                done = self._run.results.get_nowait()
            except asyncio.QueueEmpty:
                return taken
            if isinstance(done, _Sentinel):
                self._run.results.put_nowait(_END)
                return taken
            self._run.backlog.release()
            taken.append(done)

    async def stop(self) -> None:
        """Stop the run and wait until it has: no row starts or finishes after this returns, and
        rows already finished can still be taken (fail_fast's held errors are released unless the
        run failed with a FatalTransportError or fail_fast gave up)."""
        self._run.stop()
        await self._run.finished.wait()


@dataclasses.dataclass
class _Run:
    """What the feeder and the row tasks share for one run."""

    client: AdaptiveClient
    limiter: AdaptiveLimiter
    to_request: Callable[[dict[str, Any]], Request | Mapping[str, Any]]
    parse_response: Callable[[dict[str, Any], Response], Mapping[str, Any]] | None
    parse_legacy: Callable[[dict[str, Any], Any], Mapping[str, Any]] | None
    route: str
    fail_fast: int
    prepare: anyio.Semaphore  # request bodies built but not yet admitted
    backlog: anyio.Semaphore  # rows started but not yet taken from `results`
    prepare_threads: anyio.CapacityLimiter | None  # None: to_request runs on the event loop
    reader: _Reader  # built with the run, started by the feeder: a stop before the start still stops it
    keep_row: bool = True  # False on pump() -> drain() so queued Done objects release input payloads
    failure: BaseException | None = None  # the first failure: the error the run raises
    held: list[Done] = dataclasses.field(default_factory=list)  # fail_fast: errors before a success
    succeeded: bool = False
    discarding: bool = False  # fail_fast gave up: finished rows are dropped, not stored
    # the feeder's and row tasks' scope; cancelled before they start, they stop as they start
    scope: anyio.CancelScope = dataclasses.field(default_factory=anyio.CancelScope)
    # finished rows; unbounded because the backlog is the bound
    results: asyncio.Queue[Done | _Sentinel] = dataclasses.field(default_factory=asyncio.Queue)
    finished: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)  # no more rows will come

    def fail(self, error: BaseException) -> None:
        """Record the run's first failure and stop the row tasks; later failures are logged."""
        if self.failure is None:
            self.failure = error
        elif repr(error) != repr(self.failure):  # rows in flight often hit the same error: say it once
            log.warning(f"after the first failure, also: {error!r}")
        self.stop()

    def stop(self) -> None:
        self.reader.stop()
        self.scope.cancel()

    def publish(self, done: Done) -> None:
        """Put a finished row in `results`. No await: once a row is parsed it is never lost to
        a cancellation before it is published."""
        if self.discarding:
            self.backlog.release()
            return
        if self.fail_fast and not self.succeeded:
            if done.error is not None:  # hold errors back until the first success
                self.held.append(done)
                if len(self.held) >= self.fail_fast:
                    self._give_up_fail_fast()
                return
            self.succeeded = True
            for held in self.held:
                self.results.put_nowait(held)
            self.held.clear()
        self.results.put_nowait(done)

    def publish_held(self) -> None:
        """The run ended without a fatal transport error: the held errors are this run's results.
        A fatal transport error or a fail_fast trip never hands them to the sink, for a re-run to
        retry."""
        for held in self.held:
            self.results.put_nowait(held)
        self.held.clear()

    def _give_up_fail_fast(self) -> None:
        first = self.held[0].error
        for _ in self.held:
            self.backlog.release()
        self.held.clear()
        self.discarding = True
        self.fail(
            FatalTransportError(
                f"the first {self.fail_fast} rows all failed, so the run stopped without storing "
                f"them. First error: {first}. Fix the cause and re-run (these rows will be retried), "
                "or pass fail_fast=0 to disable this check"
            )
        )


def _uses_legacy_post(client: Any) -> bool:
    """True when `client` implements only legacy `post()` or is an `AdaptiveClient` subclass /
    instance that overrode `post()` without overriding `send()`."""
    send = getattr(client, "send", None)
    if not callable(send):
        return True
    if isinstance(client, AdaptiveClient):
        inst = getattr(client, "__dict__", {})
        if "send" in inst:
            return False
        if "post" in inst:
            return True
        cls = type(client)
        if cls.post is not AdaptiveClient.post and cls.send is AdaptiveClient.send:
            return True
    return False


@contextlib.asynccontextmanager
async def through(
    client: AdaptiveClient,
    rows: Iterable[tuple[str, Mapping[str, Any]]],
    to_request: Callable[[dict[str, Any]], Request | Mapping[str, Any]],
    parse: ParseFn,
    route: str = "/chat/completions",
    prepare_workers: int = 0,
    fail_fast: int = 32,
    backlog: int | None = None,
    *,
    _keep_row: bool = True,
) -> AsyncGenerator[Results, None]:
    """Run every (id, row) through the endpoint; yields the finished rows as they finish.

        async with through(client, rows, to_request, parse) as results:
            async for done in results:
                ...

    `parse` accepts `parse(body)` (one required positional parameter), `parse(row, body)`, or
    `ResponseParser(lambda row, resp: ...)` to receive the full `Response` (body, headers,
    status_code). `prepare_workers` > 0 runs `to_request` in that many threads (it must bound
    its own I/O: a running call cannot be interrupted). `fail_fast`: if the first N finished
    rows all failed, the run stops without storing them and raises. `backlog` caps rows started
    but not yet read from `results` (at least `fail_fast`: the held failures keep their
    places); by default room for the largest window, the fail_fast hold-back and 2048 rows for
    the sink to buffer. `prepare_workers` and `backlog` outside their ranges (`prepare_workers >=
    0`, `backlog >= 1` or None) and a non-integer `fail_fast` (0 or less disables the check) raise
    ValueError before the run starts.

    Leaving the `async with` early stops the run. When the run fails, finished rows can still
    be read before the failure is raised on leaving the `async with`. Early error rows held by
    `fail_fast` are released on a normal end, an input error, a sink error or a caller cancel:
    they are yielded to `drain()` and handed to the sink, unless it failed (`ParquetSink` writes
    them durably as error rows; `FileSink` ignores them and retries them by absence). A
    FatalTransportError (breaker gave up, a one-shot multipart trial failed, or the controller
    loop died) or a fail_fast trip never hands them to the sink, so a re-run retries them."""
    fail_fast = settings.coerce("through()", (_FAIL_FAST,), {"fail_fast": fail_fast})["fail_fast"]
    fail_fast = max(0, fail_fast)
    prepare_workers = settings.coerce("through()", (_PREPARE_WORKERS,), {"prepare_workers": prepare_workers})[
        "prepare_workers"
    ]
    if backlog is not None:
        try:
            backlog = settings.coerce("through()", (_BACKLOG,), {"backlog": backlog})["backlog"]
        except ValueError as e:
            raise ValueError(f"{e}; backlog must be at least 1") from None
    limiter = client.limiter
    if not getattr(limiter, "running", True):  # a stand-in limiter without one is trusted
        raise RuntimeError("through() needs the client entered: `async with AdaptiveClient(...) as client:`")
    use_legacy_post = _uses_legacy_post(client)
    if isinstance(parse, ResponseParser) and use_legacy_post:
        raise TypeError(
            "ResponseParser requires a client implementing send() -> (Response | None, Failure | None); "
            "a legacy post()-only client cannot supply status_code or headers"
        )
    room = backlog if backlog is not None else _default_backlog(limiter, fail_fast)
    if room < fail_fast:
        raise ValueError(
            f"backlog={room} is smaller than fail_fast={fail_fast}: the failures held "
            "back would take every place and the run could never go on"
        )
    limiter.prep_workers = prepare_workers
    parse_response = None if use_legacy_post else adapt_parse(parse)
    parse_legacy = _adapt_legacy_parse(parse) if use_legacy_post else None
    run = _Run(
        client=client,
        limiter=limiter,
        to_request=to_request,
        parse_response=parse_response,
        parse_legacy=parse_legacy,
        route=route,
        fail_fast=fail_fast,
        prepare=anyio.Semaphore(max(2 * prepare_workers, 4)),
        backlog=anyio.Semaphore(room),
        prepare_threads=anyio.CapacityLimiter(prepare_workers) if prepare_workers else None,
        reader=_Reader(rows),
        keep_row=_keep_row,
    )
    caller_error: BaseException | None = None
    async with anyio.create_task_group() as group:
        group.start_soon(_produce, run)
        try:
            yield Results(run)
        except BaseException as e:
            caller_error = e  # raised below, outside the task group, so it is not wrapped
        finally:
            run.stop()
    raise_first_failure(caller_error, run.failure)


def raise_first_failure(caller_error: BaseException | None, run_failure: BaseException | None) -> None:
    """The run's error is its first failure. A failure recorded by the run happened before the
    caller's error (the caller's error stops the run at once), so it wins, except over a
    cancellation, which always goes on as itself."""
    if caller_error is not None:
        if isinstance(caller_error, anyio.get_cancelled_exc_class()):
            if run_failure is not None:
                log.warning(f"the run had also failed: {run_failure!r}")
            raise caller_error
        if run_failure is None:
            raise caller_error
        log.warning(f"after the first failure, also: {caller_error!r}")
    if run_failure is not None:
        raise run_failure


def _default_backlog(limiter: AdaptiveLimiter, fail_fast: int) -> int:
    window = getattr(limiter, "controller", None)
    most = getattr(window, "max", None) or getattr(window, "n", None) or 512  # Auto.max, Fixed.n
    return int(most) + max(0, fail_fast) + 2048


async def _produce(run: _Run) -> None:
    """The feeder and its row tasks, in the run's own scope: a failure cancels them, not the
    caller reading `results`. The end marker tells the caller there is no more."""
    try:
        with run.scope:
            async with anyio.create_task_group() as row_tasks:
                await _feed(run, row_tasks)
    finally:
        # Ordinary exits (normal end, input error, sink error, caller cancel) release fail_fast's
        # held errors; a fatal transport error or fail_fast trip leaves them for a re-run.
        if not run.discarding and not isinstance(run.failure, FatalTransportError):
            run.publish_held()
        run.results.put_nowait(_END)
        run.finished.set()


async def _feed(run: _Run, row_tasks: TaskGroup) -> None:
    """Start a row task per row, when there is room in the backlog and the prepare limit."""
    limiter = run.limiter
    reader = run.reader
    reader.start()
    try:
        while True:
            read = await reader.rows.get()
            if isinstance(read, _End):
                if read.error is not None:  # the input raised: rows already started finish, then it fails
                    run.failure = run.failure or read.error
                return
            id_, row = read.item
            reader.taken()
            limiter.note_source_wait(read.waited)
            await _take(run.backlog, limiter.note_sink_wait)
            await run.prepare.acquire()
            row_tasks.start_soon(_row, run, id_, row)
    finally:
        reader.stop()


async def _take(limit: anyio.Semaphore, note_wait: Callable[[float], None]) -> None:
    """Take one from `limit`, noting how long that waited. Only a real wait is measured: an
    await yields to the loop even when there is room, and that time is not the limit's."""
    try:
        limit.acquire_nowait()
    except anyio.WouldBlock:
        t = time.monotonic()
        await limit.acquire()
        note_wait(time.monotonic() - t)


@dataclasses.dataclass(frozen=True, slots=True)
class _Row:
    """A row the reader handed over, and how long the input took to yield it."""

    item: tuple[str, Mapping[str, Any]]
    waited: float


@dataclasses.dataclass(frozen=True, slots=True)
class _End:
    """The input is done; `error` when it raised instead of ending."""

    error: BaseException | None = None


class _Reader:
    """Reads the input in its own thread and hands each row to the event loop as soon as it is
    read, at most READ_AHEAD rows ahead of the feeder. A daemon thread: an input stuck in
    `next()` cannot be interrupted, so a stopped run leaves it behind, and it never holds up
    exit. An input left behind like that must not be reused."""

    def __init__(self, rows: Iterable[tuple[str, Mapping[str, Any]]]):
        self._source = iter(rows)
        self._room = threading.Semaphore(READ_AHEAD)
        self._stopped = threading.Event()
        self._loop = asyncio.get_running_loop()
        self.rows: asyncio.Queue[_Row | _End] = asyncio.Queue()
        self._thread = threading.Thread(target=self._read, name="saturate-reader", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def taken(self) -> None:
        """The feeder took a row: room to read one more."""
        self._room.release()

    def stop(self) -> None:
        """Stop reading. Before start() too: the thread then exits before its first read."""
        self._stopped.set()
        self._room.release()  # wake the thread if it is waiting for room

    def _read(self) -> None:  # in the reader thread
        while True:
            self._room.acquire()
            if self._stopped.is_set():
                return
            t = time.monotonic()
            try:
                item = next(self._source)
            except StopIteration:
                self._hand_over(_End())
                return
            except BaseException as e:
                self._hand_over(_End(e))
                return
            self._hand_over(_Row(item, time.monotonic() - t))

    def _hand_over(self, message: _Row | _End) -> None:
        try:
            self._loop.call_soon_threadsafe(self.rows.put_nowait, message)
        except RuntimeError:  # the event loop is gone: the run ended without this row
            pass


def _extract_response_accounting(resp: Response) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Capture normalized usage dict and finish reasons once before `parse` can mutate `body`."""
    prompt_tok, comp_tok, has_usage = response_usage(resp)
    raw_usage = resp.body.get("usage") if isinstance(resp.body, dict) else None
    usage: dict[str, Any] = dict(raw_usage) if isinstance(raw_usage, dict) else {}
    if has_usage:
        usage["prompt_tokens"] = prompt_tok
        usage["completion_tokens"] = comp_tok
    return usage, response_finish_reasons(resp)


async def _row(run: _Run, id_: str, raw_row: Mapping[str, Any]) -> None:
    """One row: build the request, wait for a slot, send it, parse the reply, publish."""
    holding_prepare = True

    def admitted() -> None:  # the body is in flight: free its place in the prepare limit
        nonlocal holding_prepare
        if holding_prepare:
            run.prepare.release()
            holding_prepare = False

    usage: dict[str, Any] = {}
    reasons: tuple[str, ...] = ()
    row: dict[str, Any] = {}
    try:
        row = raw_row if isinstance(raw_row, dict) else dict(raw_row)
        out_row = row if run.keep_row else {}
        request = await _build_request(run, row)
        if run.parse_response is not None:
            resp, failure = await run.client.send(request, run.route, on_admit=admitted)
            if resp is None:
                msg = cap_error(failure.message if failure is not None else "transport error")
                kind = failure.kind if failure is not None else "other"
                run.publish(Done(id_, out_row, None, msg, error_kind=kind))
                return
            usage, reasons = _extract_response_accounting(resp)
            t_parse = time.monotonic()
            try:
                out = run.parse_response(row, resp)
            finally:
                note_parse = getattr(run.limiter, "note_parse", None)
                if note_parse is not None:
                    note_parse(time.monotonic() - t_parse)
        else:
            assert run.parse_legacy is not None
            body, error = await run.client.post(request, run.route, on_admit=admitted)
            if error is not None:  # legacy post() contract: check error, not body is None
                run.publish(Done(id_, out_row, None, cap_error(error)))
                return
            if isinstance(body, dict):
                raw_usage = body.get("usage")
                usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
                reasons = finish_reasons(body)
            t_parse = time.monotonic()
            try:
                out = run.parse_legacy(row, body)
            finally:
                note_parse = getattr(run.limiter, "note_parse", None)
                if note_parse is not None:
                    note_parse(time.monotonic() - t_parse)
        if isinstance(out, Mapping) and not isinstance(out, dict):
            out = dict(out)
        if not isinstance(out, dict):  # storage contract: rows are dicts
            raise TypeError(f"parse must return a dict, got {type(out).__name__}")
        run.publish(Done(id_, out_row, _snapshot_buffers(out), None, usage, reasons))
    except FatalTransportError as e:  # the run cannot go on: stop it, never a row error
        run.backlog.release()
        run.fail(e)
    except Exception as e:  # to_request/parse bugs are the row's error, not a lost row
        err_row = row if run.keep_row else {}
        kind = f"client: {type(e).__name__}"
        run.publish(Done(id_, err_row, None, cap_error(f"{kind}: {e}"), usage, reasons, error_kind=kind))
    finally:
        admitted()  # never strand the prepare limit: a failed or cancelled row frees it too


class _CycleDetected(Exception):
    pass


def _snapshot_value(val: Any, memo: dict[int, tuple[Any, Any]], active: set[int]) -> Any:
    if isinstance(val, (bytearray, memoryview)):
        oid = id(val)
        if oid in memo:
            return memo[oid][1]
        snap = bytes(val) if isinstance(val, bytearray) else val.tobytes()
        memo[oid] = (val, snap)  # retain original so Python cannot reuse id(val) mid-traversal
        return snap
    if isinstance(val, (dict, Mapping, list, tuple)):
        oid = id(val)
        if oid in memo:
            return memo[oid][1]
        if oid in active:
            raise _CycleDetected
        active.add(oid)
        try:
            if isinstance(val, (dict, Mapping)):
                copied: dict[Any, Any] | None = None
                for k, v in val.items():
                    nv = _snapshot_value(v, memo, active)
                    if copied is not None:
                        copied[k] = nv
                    elif nv is not v:
                        copied = dict(val)
                        copied[k] = nv
                res: Any = copied if copied is not None else val
            elif isinstance(val, list):
                copied_list: list[Any] | None = None
                for i, v in enumerate(val):
                    nv = _snapshot_value(v, memo, active)
                    if copied_list is not None:
                        copied_list.append(nv)
                    elif nv is not v:
                        copied_list = list(val[:i])
                        copied_list.append(nv)
                res = copied_list if copied_list is not None else val
            else:  # tuple
                items = [_snapshot_value(v, memo, active) for v in val]
                res = tuple(items) if any(nv is not ov for nv, ov in zip(items, val, strict=True)) else val
        finally:
            active.discard(oid)
        memo[oid] = (val, res)
        return res
    return val


def _snapshot_cyclic(val: Any, memo: dict[int, tuple[Any, Any]]) -> Any:
    """Fallback for cyclic containers: eagerly copies dicts/lists/tuples into detached snapshots."""
    if isinstance(val, (bytearray, memoryview)):
        oid = id(val)
        if oid in memo:
            return memo[oid][1]
        snap = bytes(val) if isinstance(val, bytearray) else val.tobytes()
        memo[oid] = (val, snap)
        return snap
    oid = id(val)
    if oid in memo:
        return memo[oid][1]
    if isinstance(val, (dict, Mapping)):
        out_d: dict[Any, Any] = {}
        memo[oid] = (val, out_d)
        for k, v in val.items():
            out_d[k] = _snapshot_cyclic(v, memo)
        return out_d
    if isinstance(val, list):
        out_l: list[Any] = []
        memo[oid] = (val, out_l)
        for v in val:
            out_l.append(_snapshot_cyclic(v, memo))
        return out_l
    if isinstance(val, tuple):
        out_t = tuple(_snapshot_cyclic(v, memo) for v in val)
        memo[oid] = (val, out_t)
        return out_t
    return val


def _snapshot_buffers(out: dict[str, Any]) -> dict[str, Any]:
    """Copy mutable binary buffers (bytearray/memoryview) at any nesting depth before publishing
    across the async queue to the writer thread, so reusing or releasing a scratch buffer on a
    later row cannot corrupt an earlier finished row. Acyclic dicts/lists/tuples with no mutable
    buffers return the original object with O(V + E) linear memoized traversal."""
    try:
        return _snapshot_value(out, {}, set())
    except _CycleDetected:
        return _snapshot_cyclic(out, {})


async def _build_request(run: _Run, row: dict):
    """`to_request(row)`, on the event loop or in a prepare thread; its time goes to telemetry."""

    def build():
        t = time.monotonic()
        return run.to_request(row), time.monotonic() - t

    if run.prepare_threads is None:
        request, took = build()
    else:
        request, took = await anyio.to_thread.run_sync(
            build, limiter=run.prepare_threads, abandon_on_cancel=True
        )
    run.limiter.note_prep(took)
    return request


def _adapt_legacy_parse(
    parse: ParseFn,
) -> Callable[[dict[str, Any], Any], Mapping[str, Any]]:
    """Normalize a 1-arg `parse(body)` or 2-arg `parse(row, body)` callable to `(row, body)`."""
    if isinstance(parse, ResponseParser):
        raise TypeError("ResponseParser cannot be adapted as a body-only parser")
    fn = cast(Callable[..., Mapping[str, Any]], parse)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # a callable with no introspectable signature: the documented form
        return fn
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
    ]
    return fn if len(params) >= 2 else (lambda row, body: fn(body))


def adapt_parse(
    parse: ParseFn,
) -> Callable[[dict[str, Any], Response], Mapping[str, Any]]:
    """Normalize `parse` to `(row, Response) -> Mapping`:
    - `ResponseParser(fn)` receives `(row, Response)` directly (body, headers, status_code).
    - Legacy callables with >= 2 required positional parameters receive `(row, response.body)`.
    - Legacy callables with <= 1 required positional parameter receive `(response.body,)`."""
    if isinstance(parse, ResponseParser):
        return parse.fn
    legacy = _adapt_legacy_parse(parse)
    return lambda row, resp: legacy(row, resp.body)
