"""saturate — adaptive batch-inference pump.

Rows in -> any OpenAI-compatible endpoint -> resumable output.

pump() is the batteries-included front door: a composition of the functional
layer (stream -> skip_done -> through -> drain) over an AdaptiveClient, landing
on the storage CONTRACT (CONTRACT.md). Every stage is importable on its own.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import importlib.metadata
import inspect
import json
import logging
import os
import time
from collections.abc import AsyncGenerator, Callable, Coroutine, Iterable, Iterator, Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import anyio

from saturate import _logs, settings
from saturate._protocol import (
    ErrorSink as ErrorSink,
)
from saturate._protocol import (
    Resumable as Resumable,
)
from saturate._protocol import RowRejected, Shard, Sink, SinkHooks, sink_hooks
from saturate._store import read_errors, read_output
from saturate.controller import Auto, Fixed, Obs
from saturate.controller_v2 import AttemptEvent, Decision, EventAuto, EventController
from saturate.core import AdaptiveClient, AdaptiveLimiter, Done, _check_window
from saturate.engine import Engine, wait_for_health
from saturate.file_sink import FileSink
from saturate.jsonl_sink import JsonlSink
from saturate.pipeline import ParseFn, ResponseParser, through
from saturate.settings import Setting
from saturate.source import (
    _PrecomputedDone,
    _resolve_resume_sets,
    check_shard,
    content_id,
    prepare_ahead,
    shard_of,
    shard_select,
    skip_done,
    stream,
)
from saturate.sources import Rows, bucket_rows, dataset_rows, parquet_rows
from saturate.stats import Stats
from saturate.telemetry import LeanTick, Tick, advise_input, bound_by_counts, cut_reasons, lean_tick
from saturate.transport import (
    Attempt,
    Failure,
    FatalTransportError,
    Request,
    Response,
    make_json_request,
    make_multipart_request,
)
from saturate.writer import drain

if TYPE_CHECKING:
    from saturate.sink import (
        ArrowSchemaLike as ArrowSchemaLike,
    )
    from saturate.sink import (
        ParquetSink as ParquetSink,
    )

_LAZY_SINK_EXPORTS = frozenset({"ArrowSchemaLike", "ParquetSink"})

if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        if name in _LAZY_SINK_EXPORTS:
            from saturate import sink as _sink

            val = getattr(_sink, name)
            globals()[name] = val
            return val
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        return sorted(set(globals()) | _LAZY_SINK_EXPORTS)


log = logging.getLogger(__name__)
_logs.install()  # [pump] lines on stderr until the caller configures logging

__all__ = [
    "pump",
    "Stats",
    "Tick",
    "LeanTick",
    "lean_tick",
    "RowsLostError",
    "Fixed",
    "AttemptEvent",
    "Auto",
    "Decision",
    "EventAuto",
    "EventController",
    "Obs",
    "Attempt",
    "Engine",
    "wait_for_health",
    "Request",
    "Response",
    "Failure",
    "ResponseParser",
    "make_json_request",
    "make_multipart_request",
    "existing_ids",
    "AdaptiveClient",
    "AdaptiveLimiter",
    "Done",
    "through",
    "stream",
    "skip_done",
    "drain",
    "read_output",
    "read_errors",
    "ArrowSchemaLike",
    "RowRejected",
    "Resumable",
    "Sink",
    "ErrorSink",
    "sink_hooks",
    "ParquetSink",
    "JsonlSink",
    "FileSink",
    "shard_select",
    "shard_of",
    "content_id",
    "prepare_ahead",
    "FatalTransportError",
    "Rows",
    "dataset_rows",
    "bucket_rows",
    "parquet_rows",
]
try:
    __version__ = importlib.metadata.version("saturate")
except importlib.metadata.PackageNotFoundError:  # source tree without an installed dist
    __version__ = "0.0.0+unknown"

USER_AGENT = f"saturate/{__version__}"
# Standard agent env vars + unambiguous coding-agent harness vars from
# https://huggingface.co/api/agent-harnesses (excludes general editor/terminal vars
# such as ZED_TERM or REPL_ID that a human sets interactively).
AGENT_ENV_VARS = (
    "AI_AGENT",
    "AGENT",
    "CLAUDECODE",
    "CLAUDE_CODE",
    "CLAUDE_CODE_IS_COWORK",
    "CODEX_SANDBOX",
    "CODEX_CI",
    "CODEX_THREAD_ID",
    "ANTIGRAVITY_AGENT",
    "PI_CODING_AGENT",
    "GEMINI_CLI",
    "OPENCODE_CLIENT",
    "CURSOR_AGENT",
    "CLINE_ACTIVE",
    "ROO_ACTIVE",
    "GOOSE_TERMINAL",
    "AUGMENT_AGENT",
    "OPENCLAW_SHELL",
    "QWEN_CODE",
    "HERMES_SESSION_ID",
    "DSH_SHELL",
    "DEVIN_DIR",
)


_AGENT_FALSY = frozenset({"0", "false", "no", "off"})


def agent_mode() -> bool:
    return any(
        (val := (os.environ.get(v) or "").strip()) and val.lower() not in _AGENT_FALSY for v in AGENT_ENV_VARS
    )


def existing_ids(out_uri: str | Path, retry_errors: bool = False) -> set[str]:
    """Return the ids a resume skips in a Parquet or JSONL output directory, without creating it.

    By default this includes errors. `retry_errors=True` returns only ids with at least
    one success. For error-only ids use `existing_ids(out) - existing_ids(out, retry_errors=True)`.
    """
    from saturate._store import read_existing_ids

    return read_existing_ids(out_uri, retry_errors=retry_errors)


PUMP_SETTINGS = (
    Setting("prepare_workers", whole=True, low=0),  # threads; 0 runs to_request on the loop
    Setting("fail_fast", whole=True),  # 0 or less disables the check
    Setting("backlog", whole=True, low=1, optional=True),  # max rows in flight + queued for writer
)


def _check_pump_settings(read_timeout, retry_budget_s, prepare_workers, fail_fast, backlog, timeouts) -> dict:
    """Refuse a pump() setting outside its range before the run starts, with the setting's name,
    the range and the value given. Negative counts and durations, fractional counts and infinite
    timeouts (an infinite HTTP timeout fails every request: 0 or None means no timer) are
    refused even where a run would have gone on. Returns the numbers as Python ints and floats."""
    numbers_given = dict(prepare_workers=prepare_workers, fail_fast=fail_fast, backlog=backlog)
    settings.check("pump()", PUMP_SETTINGS, numbers_given)
    read_timeout, retry_budget_s = settings.check_durations("pump()", read_timeout, retry_budget_s)
    timeouts = settings.check_timeouts("pump()", timeouts)
    native = {
        setting.name: settings.native(
            "pump()", setting, numbers_given[setting.name], allow_zero_underflow=False
        )
        for setting in PUMP_SETTINGS
    }
    return native | dict(read_timeout=read_timeout, retry_budget_s=retry_budget_s, timeouts=timeouts)


def _check_sink(output: Any) -> Sink:
    missing = [m for m in ("success_ids", "append", "flush") if not callable(getattr(output, m, None))]
    if not missing:
        has_append_err = callable(getattr(output, "append_error", None))
        has_err_ids = callable(getattr(output, "error_ids", None))
        if has_append_err != has_err_ids:
            got = "append_error" if has_append_err else "error_ids"
            raise TypeError(
                f"ErrorSink requires BOTH append_error(id, error) and error_ids() "
                f"(got only {got} on {type(output).__name__})."
            )
        return output
    if isinstance(output, (str, os.PathLike)):
        path = os.fspath(output)
        raise TypeError(
            f"pump(output=...) requires an explicit sink in saturate 0.5+ (got {output!r}). "
            f"Pass output=ParquetSink({path!r}, schema={{...}}), "
            f"output=JsonlSink({path!r}), "
            f"output=FileSink({path!r}, ext='.txt', key='text'), or a custom Sink."
        )
    if "success_ids" in missing and callable(getattr(output, "existing_ids", None)):
        raise TypeError(
            f"{type(output).__name__} implements existing_ids() without success_ids(): "
            "saturate 0.5+ sinks implement success_ids() + append(id, row) + flush() "
            "(and optional paired error_ids() + append_error(id, error))."
        )
    raise TypeError(
        f"pump(output=...) requires a Sink implementing success_ids, append, and flush "
        f"(missing {', '.join(missing)} on {type(output).__name__}). "
        "Pass ParquetSink(out, schema={...}), JsonlSink(out), "
        "FileSink(out, ext='.txt', key='text'), or a custom Sink."
    )


def _run(main: Coroutine[Any, Any, Stats]) -> Stats:
    """Run `main` with `asyncio.run`. Where asyncio refuses to start it, because an event loop is
    already running in this thread (a notebook cell, an async function), the error says how to
    call pump() there. The refusal is asyncio's own, so a loop that does let `asyncio.run` nest
    (nest_asyncio) runs pump() as it is."""
    try:
        return asyncio.run(main)
    except RuntimeError as refusal:
        if inspect.getcoroutinestate(main) != inspect.CORO_CREATED:
            raise  # the run started: this is its own error
        main.close()  # never started, and never will be
        raise RuntimeError(
            "pump() runs its own asyncio event loop and cannot start inside a running one (a "
            "Jupyter or Colab cell, an async function). There, run it in a thread: "
            "await asyncio.to_thread(pump, rows, ...)."
        ) from refusal


class RowsLostError(RuntimeError):
    """A run ended with rows that were read but neither skipped nor written."""


def _apply_order(
    pending: Iterator[tuple[str, dict[str, Any]]],
    order: Callable[[Iterator[tuple[str, dict[str, Any]]]], Iterable[tuple[str, dict[str, Any]]]],
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Run `order` lazily on the reader thread while verifying that it yields an exact
    permutation of the pending `(id, row)` stream (no drops, truncations, duplicates,
    fabricated ids, or row payload substitutions). Memory stays O(buffered window), not
    O(total dataset)."""
    outstanding: dict[str, dict[str, Any]] = {}
    exhausted = False
    source_error: BaseException | None = None

    def _tracked() -> Iterator[tuple[str, dict[str, Any]]]:
        nonlocal exhausted, source_error
        try:
            for rid, row in pending:
                outstanding[rid] = row
                yield rid, row
        except GeneratorExit:
            raise
        except BaseException as exc:
            source_error = exc
            raise
        exhausted = True

    ordered = order(_tracked())
    for item in ordered:
        try:
            rid, row = item
        except (TypeError, ValueError) as e:
            raise ValueError(f"pump(order=...) must yield (id, row) pairs, got {item!r}") from e
        if not isinstance(rid, str) or rid not in outstanding:
            raise ValueError(
                f"pump(order=...) yielded unexpected or duplicate id {rid!r} — "
                "order must return a permutation of the pending (id, row) pairs it received"
            )
        expected_row = outstanding.pop(rid)
        if row is not expected_row:
            raise ValueError(
                f"pump(order=...) substituted the row payload for id {rid!r} — "
                "order must yield each (id, row) pair unchanged"
            )
        yield rid, row

    if source_error is not None:
        raise source_error
    if not exhausted:
        try:
            next(pending)
        except StopIteration:
            exhausted = True
    if not exhausted or outstanding:
        raise RowsLostError(
            "pump(order=...) ended without yielding every pending row; "
            "no completion marker was written, and a re-run resumes them"
        )


_TelemetryMode = Literal["off", "lean", "full"]


def _resolve_telemetry_mode(telemetry: str | None) -> _TelemetryMode:
    if telemetry is None:
        telemetry = os.environ.get("SATURATE_TELEMETRY", "").strip().lower() or "off"
    if telemetry not in ("off", "lean", "full"):
        raise ValueError(f"telemetry (SATURATE_TELEMETRY) must be 'off', 'lean' or 'full', got {telemetry!r}")
    return cast(_TelemetryMode, telemetry)


def pump(
    rows: Iterable[Mapping[str, Any] | tuple[object, Mapping[str, Any]]],
    to_request: Callable[[dict[str, Any]], Request | Mapping[str, Any]],
    parse: ParseFn,
    endpoint: str,
    output: Sink,
    window: Fixed | Auto | EventController | None = None,
    shard: tuple[int, int] = (0, 1),
    *,
    read_timeout: float | None = 1800.0,
    route: str = "/chat/completions",
    headers: Mapping[str, str] | None = None,
    retry_errors: bool = False,
    id_key: str | None = None,
    id_fn: Callable[[dict[str, Any]], object] | None = None,
    prepare_workers: int = 0,
    fail_fast: int = 32,
    backlog: int | None = None,
    retry_budget_s: float | None = None,
    timeouts: Mapping[str, float | Decimal | Fraction | None] | None = None,
    proxy: str | bool | None = None,
    order: Callable[[Iterator[tuple[str, dict[str, Any]]]], Iterable[tuple[str, dict[str, Any]]]]
    | None = None,
    telemetry: _TelemetryMode | None = None,
    on_tick: Callable[[Tick], None] | None = None,
    on_attempt: Callable[[Attempt], None] | None = None,
) -> Stats:
    """Run rows through the endpoint, write the results and return Stats for this run.

    Resume matches by id alone. Keep ids stable across re-runs and unique within the output.
    If the input behind an id, prompt or model changes, use new ids or a new output
    directory: otherwise the old results are reused.

    rows: iterable of dict rows (or (id, row) pairs) — the input to process.
    to_request: row -> Request (or a plain dict body posted to `route`). Pass
        `make_json_request(..., response="text" | "bytes")` or
        `make_multipart_request(..., response="text" | "bytes")` for non-JSON responses.
    parse: (row, body) -> output dict, parse(body) if only one required positional parameter
        is declared, or `ResponseParser(lambda row, resp: ...)` to receive the full `Response`
        (decoded body, case-insensitive headers, status_code). Return just your fields; pump
        supplies `id` (and reserves `id` and `error` for the sink protocol).
    endpoint: base URL of the OpenAI-compatible server, e.g. "http://host:8000/v1".
    output: an explicit `Sink` — e.g. `ParquetSink(out, schema={...})`, `JsonlSink(out)`,
        `FileSink(out, ext=..., key=...)`, or any custom object implementing `success_ids`,
        `append`, and `flush` (and optional paired `error_ids` + `append_error`).
    window: Auto (default) adapts concurrency to the engine; Fixed(n) pins it.
    shard: (rank, world) for a fan-out over `world` Jobs into one output. The run processes only
        the rows whose id belongs to shard `rank` — `shard_of(id, world) == rank`, a hash of the
        id (CONTRACT §2) — and labels its telemetry, stats and completion marker with it. Give
        every Job the same `rows` and its own rank; the shards are disjoint and together cover
        the input. For `Rows` sources (`dataset_rows`, `parquet_rows`, `bucket_rows`), pass
        `shard` once on `pump()`: it pushes down automatically (skipping other shards before
        fetching or decoding) and raises if the source was given a different `shard`. Input you
        split yourself must be split by `shard_of` (or `shard_select`); split any other way,
        pass no `shard` and give each Job its own output.
    read_timeout: seconds to wait for the next part of a response (long generations are
        legitimate). 0 or None: no read limit; None needs an explicit retry_budget_s.
    retry_budget_s: active-work budget for one row's attempts, retries and backoff included.
        Time paused on an open circuit breaker does not count, so it is not a deadline: a row
        can outlive it while the run waits for the server. None (default) = max(300, 2 *
        read_timeout): a retry must be able to wait as long as the first attempt did. Each
        retry's phase timeouts are capped to what is left of it, and any retry wait that meets or
        exceeds the remaining finite budget fails the row immediately instead of sleeping it out.
        With `math.inf`, finite `Retry-After` header values up to 24 h
        (`transport.MAX_RETRY_WAIT_S`, before 1.0–1.2x upward jitter) are honoured on `429`,
        `408`, and `5xx`; non-finite or longer `Retry-After` headers fail the row immediately
        instead of hanging.
    timeouts: the other HTTP phases, any of {"connect", "write", "pool"} in seconds (30 each by
        default). "pool" is the whole wait for a connection to send on, opening a new one
        included. A request's total limit is pool + write + read_timeout.
    proxy: None (default) uses the proxy the environment sets for the endpoint's host
        (HTTPS_PROXY, NO_PROXY; never for localhost); False uses none; a URL uses that proxy.
    order: callable transforming the pending (id, row) stream after resume/dedup (skip_done)
        and before the run starts — e.g. a tumbling-window `sort_window` for prefix-cache
        locality or length bucketing (a recipe is in docs/guide.md). It runs lazily on the
        reader thread, after skip_done, so resume still scans the output once and Stats stay
        exact. It must yield an exact permutation of the (id, row) pairs it received: do not
        drop, duplicate, or fabricate rows. Truncated, duplicate, unknown, or dropped rows
        fail the run with RowsLostError/ValueError and write no completion marker.
    route: path appended to `endpoint` when to_request returns a plain dict.
    headers: extra HTTP headers merged over the default User-Agent.
    retry_errors: Resume skips both successes and recorded errors by default (for sinks
        implementing `ErrorSink`, e.g. `ParquetSink` and `JsonlSink`). True retries ids with
        only errors (and skips scanning error files); an id with any success is still skipped.
    id_key: row field to use as the row id (default: content hash of the row).
    id_fn: callable row -> id, an alternative to id_key. Ids are converted to strings;
        None and the empty string are rejected at runtime.
    prepare_workers: threads running `to_request` ahead of admission (0 = on the event loop).
        Use it when `to_request` does real work per row (image decode, PDF render, tokenising):
        on the loop that work serialises the whole pump and idles the engine — the run-end
        advisor says "PREP-BOUND" and quotes the ms/row when that happened. It helps only
        if the work releases the GIL (PIL, numpy, IO); `parse` always stays on the loop.
        For pure-Python CPU work, or to own the pool, prepare rows before the pump instead:
        `pump(prepare_ahead(rows, fn, executor=ProcessPoolExecutor()), ...)`.
    fail_fast: stop the run with `FatalTransportError` and 0 stored errors if the first N
        completed rows all fail OR if the entire run finishes with 0 successes and at least
        one failure — covering HTTP errors, `to_request()`/`parse()` exceptions, and sink
        rejections (`RowRejected`, e.g. schema/type mismatch or wrong `FileSink(key=...)`) —
        so a fixed re-run retries them. 0 or less disables the check. Off when
        `retry_errors=True`: that input is mostly rows that already failed, and some rows fail
        for good.
    backlog: maximum rows in flight plus queued for the writer (downstream of `order=`).
        None (default) scales with the window + 2048. Lowering it bounds memory for large
        row payloads (e.g. images, audio, PDFs) and also scales down the reader's read-ahead.

    telemetry: write no trajectory ("off"), compact LeanTick JSONL ("lean"), or full Tick JSONL
        ("full"). None reads SATURATE_TELEMETRY, defaulting to "off". Stats are always collected.
    on_tick: synchronous observer of every full Tick, independent of telemetry persistence.
    on_attempt: synchronous observer of each Attempt, including retry starts. Keep both observers
        fast: they run on the event loop. Exceptions are logged and do not stop the run.

    A setting outside its range (read_timeout=-1, prepare_workers=2.5, ...) raises ValueError
    before the run starts, naming the setting and the range it needs.

    pump() runs its own asyncio event loop. Where one is already running in the calling thread
    (a notebook cell, an async function) it raises RuntimeError; call it there as
    `await asyncio.to_thread(pump, ...)`.
    """
    sink = _check_sink(output)
    checked = _check_pump_settings(
        read_timeout, retry_budget_s, prepare_workers, fail_fast, backlog, timeouts
    )
    read_timeout = checked["read_timeout"]
    retry_budget_s, timeouts = checked["retry_budget_s"], checked["timeouts"]
    prepare_workers, fail_fast, backlog = (
        checked["prepare_workers"],
        checked["fail_fast"],
        checked["backlog"],
    )
    _check_window(window, "pump()")
    telemetry = _resolve_telemetry_mode(telemetry)
    for name, observer in (("order", order), ("on_tick", on_tick), ("on_attempt", on_attempt)):
        if observer is not None and not callable(observer):
            raise ValueError(f"pump() requires {name} to be callable or None, got {observer!r}")
    shard = check_shard(shard)
    select_shard = shard[1] > 1
    if select_shard:
        log.info(f"shard={shard}: processing only the rows whose id hashes to shard {shard[0]} of {shard[1]}")
    return _run(
        _pump(
            rows,
            to_request,
            parse,
            endpoint,
            sink,
            window,
            shard,
            read_timeout,
            route,
            headers,
            retry_errors,
            id_key,
            id_fn,
            prepare_workers,
            fail_fast,
            backlog,
            retry_budget_s,
            timeouts,
            proxy,
            select_shard,
            order=order,
            telemetry=telemetry,
            on_tick=on_tick,
            on_attempt=on_attempt,
        )
    )


@contextlib.asynccontextmanager
async def _periodic_telemetry(
    hooks: SinkHooks, shard: Shard, mode: _TelemetryMode, on_tick: Callable[[Tick], None] | None
) -> AsyncGenerator[tuple[Callable[[Tick], None], Callable[[], Coroutine[Any, Any, None]]], None]:
    """Collect ticks and rewrite the telemetry file periodically off the event loop;
    on exit (normal or error), await any in-flight periodic write so no writer outlives the run."""
    lines: list[str] = []  # one JSON line per tick, serialised once (a run is many ticks)
    every = hooks.telemetry_every_ticks
    next_at = every
    writer: asyncio.Task | None = None
    write_lines = hooks.write_telemetry if mode != "off" else None

    async def write_telemetry(write: Callable[[Shard, list[str]], None], snapshot: list[str]) -> None:
        try:  # a remote rewrite is a commit (seconds): never on the loop, never overlapping
            await asyncio.to_thread(write, shard, snapshot)
        except Exception as e:
            log.warning(f"telemetry write failed (non-fatal): {e}")

    def record_tick(tick: Tick) -> None:
        nonlocal writer, next_at
        if write_lines is not None:
            record = lean_tick(tick) if mode == "lean" else tick
            try:
                line = json.dumps(record, allow_nan=False)
            except (TypeError, ValueError) as exc:
                log.warning(f"telemetry serialization dropped invalid custom payload (non-fatal): {exc}")
                line = None
                try:
                    line = json.dumps({**record, "decisions": []}, allow_nan=False)
                except (TypeError, ValueError) as inner_exc:
                    log.warning(f"telemetry serialization skipped tick (non-fatal): {inner_exc}")
            if line is not None:
                lines.append(line)
                if len(lines) >= next_at and (writer is None or writer.done()):
                    writer = asyncio.get_running_loop().create_task(write_telemetry(write_lines, lines[:]))
                    # Each rewrite sends the whole trajectory: stretch the cadence with the run
                    # to keep total bytes under ~5x the final file.
                    next_at = len(lines) + max(every, len(lines) // 4)
        if on_tick is not None:
            try:
                on_tick(copy.deepcopy(tick))  # observers cannot change the run's Stats
            except Exception as exc:
                log.warning(f"on_tick observer failed (non-fatal): {exc}")

    async def flush() -> None:
        if lines and write_lines is not None:
            await write_telemetry(write_lines, lines)  # final: the complete trajectory

    try:
        yield record_tick, flush
    finally:
        if writer is not None:
            with anyio.CancelScope(shield=True):
                await writer  # never two writers on one file, even when exiting on error


def _describe_controller(ctrl: object) -> str:
    """Compact controller fingerprint for Stats/stats.json."""
    cls = type(ctrl).__name__
    if isinstance(ctrl, Fixed):
        return f"Fixed({ctrl.n})"
    if isinstance(ctrl, Auto):
        return f"Auto(min={ctrl.min},max={ctrl.max},initial={ctrl.initial})"
    if hasattr(ctrl, "min_limit") and hasattr(ctrl, "max_limit") and hasattr(ctrl, "initial"):
        return f"{cls}(min={ctrl.min_limit},max={ctrl.max_limit},initial={ctrl.initial})"
    return cls


def _weighted_tick_mean(ticks: Sequence[Mapping[str, Any]], key: str) -> float | None:
    present = [t for t in ticks if key in t]
    if not present:
        return None
    weighted = [(float(t[key]), float(t.get("dt_s", 0.0))) for t in present]
    pos = [(v, dt) for v, dt in weighted if dt > 0.0]
    if pos:
        return round(sum((v * dt for v, dt in pos), 0.0) / sum((dt for _, dt in pos), 0.0), 2)
    return round(sum((v for v, _ in weighted), 0.0) / len(weighted), 2)


def _done_line(stats: Stats) -> str:
    """Human-facing one-line summary logged at the end of pump()."""
    parts = [
        f"{stats.rows_processed} ok",
        f"{stats.rows_failed} failed",
        f"{stats.rows_per_sec} rows/s",
    ]
    if stats.prompt_tokens or stats.completion_tokens:
        parts.append(f"{stats.tokens_per_sec} tok/s")
    parts.append(f"final window {stats.final_limit}")
    return "done: " + ", ".join(parts)


def _row_count(n: int) -> str:
    return "1 row" if n == 1 else f"{n} rows"


def _retry_hint(stats: Stats, sink: Sink) -> str | None:
    counts = []
    if stats.rows_failed:
        failed_msg = f"{_row_count(stats.rows_failed)} failed this run"
        if stats.error_counts:
            top = sorted(stats.error_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            breakdown = ", ".join(f"{kind}: {n}" for kind, n in top)
            failed_msg += f" ({breakdown})"
        counts.append(failed_msg)
    if stats.rows_errored_prior:
        counts.append(f"{_row_count(stats.rows_errored_prior)} skipped with only prior errors")
    if not counts:
        return None
    advice = sink_hooks(sink).retry_hint or "Check how your sink handles errors and retries."
    return "; ".join(counts) + ". " + advice


async def _pump(
    rows: Iterable[Mapping[str, Any] | tuple[object, Mapping[str, Any]]],
    to_request: Callable[[dict[str, Any]], Request | Mapping[str, Any]],
    parse: ParseFn,
    endpoint: str,
    sink: Sink,
    window: Fixed | Auto | EventController | None,
    shard: tuple[int, int],
    read_timeout: float | None,
    route: str,
    extra_headers: Mapping[str, str] | None,
    retry_errors: bool,
    id_key: str | None,
    id_fn: Callable[[dict[str, Any]], object] | None,
    prepare_workers: int = 0,
    fail_fast: int = 32,
    backlog: int | None = None,
    retry_budget_s: float | None = None,
    timeouts: Mapping[str, float | None] | None = None,
    proxy: str | bool | None = None,
    select_shard: bool = False,
    order: Callable[[Iterator[tuple[str, dict[str, Any]]]], Iterable[tuple[str, dict[str, Any]]]]
    | None = None,
    telemetry: _TelemetryMode | None = None,
    on_tick: Callable[[Tick], None] | None = None,
    on_attempt: Callable[[Attempt], None] | None = None,
) -> Stats:
    mode = _resolve_telemetry_mode(telemetry)
    for name, observer in (("on_tick", on_tick), ("on_attempt", on_attempt)):
        if observer is not None and not callable(observer):
            raise ValueError(f"pump() requires {name} to be callable or None, got {observer!r}")
    stats = Stats()
    agent = agent_mode()
    hdrs = {"User-Agent": USER_AGENT + (" (agent)" if agent else ""), **(extra_headers or {})}
    t0 = time.monotonic()

    hooks = sink_hooks(sink)
    push_shard = shard if select_shard else None
    if isinstance(rows, Rows):
        if id_fn is not None or id_key is not None:
            raise TypeError(
                "id_key/id_fn apply to dict rows, but this source yields (id, row) "
                "pairs that already carry an id; drop id_key/id_fn or pass dicts"
            )
        shard = rows._check_pushdown_shard(push_shard) or shard
    if hooks.begin_run is not None:
        hooks.begin_run(shard)  # initialize sink before scanning (preserves custom sink lifecycle)
    # Precompute resume sets before starting through()/drain() so success_ids()/error_ids()
    # always finish before any writer thread touches append()/flush(), even on early cancel.
    skip_ids, error_only = await asyncio.to_thread(
        functools.partial(_resolve_resume_sets, sink, retry_errors=retry_errors)
    )
    precomputed = _PrecomputedDone(skip_ids, error_only)
    if isinstance(rows, Rows):

        def on_skip(rid: str) -> None:
            stats.rows_total += 1
            stats.rows_done_prior += 1
            if rid in error_only:
                stats.rows_errored_prior += 1

        pushed = rows._pushdown(shard=push_shard, skip=skip_ids, on_skip=on_skip)
        pending: Iterator[tuple[str, dict[str, Any]]] = skip_done(
            pushed,
            precomputed,
            retry_errors=retry_errors,
            stats=stats,
        )
    else:
        pending = stream(rows, id_key=id_key, id_fn=id_fn)
        if select_shard:
            pending = shard_select(pending, *shard)
        pending = skip_done(pending, precomputed, retry_errors=retry_errors, stats=stats)
    if order is not None:
        pending = _apply_order(pending, order)

    async with (
        _periodic_telemetry(hooks, shard, mode, on_tick) as (record_tick, flush_telemetry),
        AdaptiveClient(
            endpoint,
            window=window,
            headers=hdrs,
            read_timeout=read_timeout,
            on_tick=record_tick,
            on_attempt=on_attempt,
            retry_budget_s=retry_budget_s,
            timeouts=timeouts,
            proxy=proxy,
        ) as client,
    ):
        async with through(
            client,
            pending,
            to_request,
            parse,
            route=route,
            prepare_workers=prepare_workers,
            backlog=backlog,
            _keep_row=False,
        ) as results:
            await drain(
                results,
                sink,
                shard=shard,
                stats=stats,
                fail_fast=0 if retry_errors else max(0, fail_fast),  # pump() allows <=0 as disabled
            )
        limiter = client.limiter
        stats.breaker_opens = client.breaker.opens
    if stats.rows_unaccounted:  # a lost row is a bug: the run must not certify itself complete
        raise RowsLostError(
            f"{stats.rows_unaccounted} of {stats.rows_total} rows were read but "
            "neither skipped nor handed to the sink; no completion marker was "
            "written, and a re-run resumes them"
        )
    stats.elapsed_s = round(time.monotonic() - t0, 2)
    stats.run_id = str(getattr(limiter, "run_id", "") or "")
    stats.saturate_version = __version__
    stats.final_limit = limiter.limit
    ctrl_obj = getattr(limiter, "controller", None)
    stats.controller = _describe_controller(ctrl_obj) if ctrl_obj is not None else ""
    run_pct = getattr(limiter, "run_latency_percentiles", None)
    if callable(run_pct):
        lat50, lat90, lat99 = run_pct()
    else:
        lat50 = getattr(limiter, "latency_s", None)
        lat90 = getattr(limiter, "latency_p90_s", None)
        lat99 = getattr(limiter, "latency_p99_s", None)
    stats.latency_p50_s = None if lat50 is None else round(float(lat50), 3)
    stats.latency_p90_s = None if lat90 is None else round(float(lat90), 3)
    stats.latency_p99_s = None if lat99 is None else round(float(lat99), 3)
    ticks = limiter.ticks
    stats.limit_mean = _weighted_tick_mean(ticks, "limit")
    stats.inflight_mean = _weighted_tick_mean(ticks, "inflight")
    stats.paused_s = round(sum((float(tick.get("paused_s", 0.0)) for tick in ticks), 0.0), 3)
    stats.errors_429 = getattr(limiter, "errors_429_total", 0)
    stats.errors_5xx = getattr(limiter, "errors_5xx_total", 0)
    stats.errors_4xx = getattr(limiter, "errors_4xx_total", 0)
    stats.errors_timeout = getattr(limiter, "errors_timeout_total", 0)
    stats.decisions_total = sum(len(t.get("decisions", ())) for t in ticks)
    stats.retries = getattr(limiter, "retries_total", 0)  # an embedder's own limiter may count none
    stats.bound_by = bound_by_counts(ticks)
    stats.input_bound = any(t.get("input_bound") for t in ticks)  # CONTRACT §7: from the ticks
    stats.cut_reasons = cut_reasons(ticks)
    await flush_telemetry()
    stats.hints = advise_input(limiter.ticks, prepare_workers)
    truncated = stats.finish_reasons.get("length", 0)
    if truncated:
        noun = "completion" if truncated == 1 else "completions"
        stats.hints.append(
            f"TRUNCATED: {truncated} {noun} stopped with finish_reason='length' "
            "(hit max_tokens); ignore if intentional, otherwise raise max_tokens or check for output loops"
        )
    for h in stats.hints:
        log.info(f"advisor: {h}")
    retry = _retry_hint(stats, sink)
    if retry is not None:
        advisor = f"RETRY-ERRORS: {retry}"
        stats.hints.append(advisor)
        if not agent:  # in agent mode this is the resume hint below
            log.info(f"advisor: {advisor}")
    if hooks.write_stats is not None:  # console-facing exact summary (CONTRACT §5)
        try:
            await asyncio.to_thread(hooks.write_stats, shard, stats.to_json())
        except Exception as e:
            log.warning(f"stats write failed (non-fatal): {e}")
    # last: after best-effort stats/telemetry, which the marker does not certify
    if hooks.write_marker is not None:
        await asyncio.to_thread(hooks.write_marker, shard)
    if stats.rows_done_prior:
        log.info(
            f"resume: skipped {_row_count(stats.rows_done_prior)} already in the output "
            f"({stats.rows_errored_prior} with only errors)"
        )
    if stats.rows_deduped:
        log.info(
            f"dedup: {stats.rows_deduped} rows had the id of an earlier row in this input and were "
            "skipped (the default id is a content hash: identical rows share it; to keep repeats, "
            "give each its own id, e.g. id_fn=lambda row: f\"{row['prompt_id']}-{row['sample']}\")"
        )
    log.info(_done_line(stats))
    if agent:
        print(stats.to_json(), flush=True)  # data on stdout, one line
        hint = "re-run the same command to resume."
        if retry is not None:
            hint = f"run finished with unresolved errors. {retry}"
        log.info(
            f"Hint: {hint} Resume matches by id alone. "
            "Use a new output directory if the prompt, model or input contract changes."
        )
    return stats
