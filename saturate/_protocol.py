"""Zero-dependency sink protocol and error-capping helpers shared across core and I/O modules."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any, Protocol

MAX_ERROR_BYTES = 8 * 1024  # 8 KiB UTF-8 cap per diagnostic string
_TRUNCATION_MARKER = "... [truncated]"

Shard = tuple[int, int]  # (rank, world): this run's shard of a fan-out


class _LegacyLayoutError(ValueError):
    """Raised on legacy pre-0.5.0 layouts (`_manifest/` or inline `error` column in parts)."""


class _SchemaMismatchError(ValueError):
    """Raised when existing Parquet parts on disk do not match ParquetSink's declared schema."""


class RowRejected(ValueError):
    """Raised by `sink.append(record)` before mutating sink state when a single row cannot be
    stored (e.g. schema/type mismatch, invalid filename ID, alias collision). `drain()` records
    the row as a per-row schema error instead of aborting the run."""


def cap_error(error: str, max_bytes: int = MAX_ERROR_BYTES) -> str:
    """Cap a diagnostic string to `max_bytes` UTF-8 bytes with a truncation marker.

    Preserves the leading failure class and context, avoids splitting multi-byte UTF-8
    sequences, handles lone UTF-16 surrogates safely, and never truncates row IDs."""
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
    marker = _TRUNCATION_MARKER[:max_bytes]
    if error.isascii():
        if len(error) <= max_bytes:
            return error
        keep = max_bytes - len(marker)
        return error[:keep] + marker
    raw = error.encode("utf-8", "surrogatepass")
    if len(raw) <= max_bytes:
        return error
    keep = max_bytes - len(marker)
    if keep < len(raw) and (raw[keep] & 0xC0) == 0x80:
        while keep > 0 and (raw[keep] & 0xC0) == 0x80:
            keep -= 1
    return raw[:keep].decode("utf-8", "surrogatepass") + marker


def error_row(id_, exc: BaseException) -> dict:
    """The record a row that cannot be stored leaves behind (CONTRACT §4)."""
    return {"id": str(id_), "error": cap_error(f"parse output not storable: {exc}")}


class Resumable(Protocol):
    """An output that can say which row ids it already holds: what a resume needs."""

    def existing_ids(self, retry_errors: bool = False) -> set[str]: ...


class Sink(Resumable, Protocol):
    """What a run needs from an output: the ids it holds, and somewhere to put a record. Anything
    with these three methods is a sink. Raise `RowRejected` from `append()` before mutating sink
    state to reject one unstorable row as a per-row schema error; any other exception aborts the
    run. The optional extras (buffered_since, begin_run, write_telemetry, write_stats,
    write_marker, error_only_ids and two settings) are read in one place,
    saturate.sink.sink_hooks()."""

    def append(self, record: dict[str, Any], /) -> None: ...

    def flush(self) -> None: ...


@dataclasses.dataclass(frozen=True)
class SinkHooks:
    """The optional parts of the sink contract, read in one place. A hook the sink does not
    have is None (or a zero/empty reader for counters)."""

    flush_interval_s: float | None  # flush buffered rows once the oldest has waited this long
    begin_run: Callable[[Shard], None] | None  # a run on this shard starts
    write_telemetry: Callable[[Shard, list[str]], None] | None  # the run's tick lines so far, all of them
    write_stats: Callable[[Shard, str], None] | None  # the run's Stats as JSON
    write_marker: Callable[[Shard], None] | None  # the shard is complete
    telemetry_every_ticks: int
    buffered_since: Callable[[], float | None] | None = None  # oldest buffered row's monotonic time
    error_only_ids: Callable[[], set[str]] = lambda: set()  # error-only ids from last existing_ids()
    retry_hint: str | None = None  # sink-specific advice appended to RETRY-ERRORS hints


def sink_hooks(sink: Resumable) -> SinkHooks:
    """Collect the optional lifecycle, accounting, and telemetry hooks exposed by a `Sink`."""
    interval = getattr(sink, "flush_interval_s", None)
    raw_ticks = getattr(sink, "telemetry_every_ticks", 30)
    ticks = raw_ticks if isinstance(raw_ticks, int) and not isinstance(raw_ticks, bool) else 30
    raw_hint = getattr(sink, "retry_hint", None)
    return SinkHooks(
        flush_interval_s=interval if interval and interval > 0 else None,  # 0: no timer
        begin_run=getattr(sink, "begin_run", None),
        write_telemetry=getattr(sink, "write_telemetry", None),
        write_stats=getattr(sink, "write_stats", None),
        write_marker=getattr(sink, "write_marker", None),
        telemetry_every_ticks=max(1, ticks),
        buffered_since=getattr(sink, "buffered_since", None),
        error_only_ids=lambda: getattr(sink, "error_only_ids", set()),
        retry_hint=raw_hint if isinstance(raw_hint, str) else None,
    )
