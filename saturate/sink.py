"""Sinks: where the Done stream lands.

The resume contract is one invariant (CONTRACT §3): an id returned by
existing_ids() implies its record is durable; an id not returned implies
re-processing it is safe. Any object satisfying `existing_ids/append/flush`
(duck-typed) is a sink; markers and telemetry hooks are optional. A sink that offers
`write_telemetry(shard, lines)` receives the run's cumulative tick lines repeatedly
(periodically from a worker thread, once more at exit): implement it as a whole-file
rewrite, never an append, and keep it independent of the append/flush state.

ParquetSink — the full storage CONTRACT (success-only parts + [id] manifest sidecar
+ authoritative JSONL error sidecar + healing). FileSink lives in saturate.file_sink
and is re-exported here for compatibility.
"""

from __future__ import annotations

import dataclasses
import errno
import itertools
import json
import logging
import os
import re
import sys
import time
import uuid
from collections import deque
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

from . import settings
from .file_sink import (
    FIRST_ROWS as FIRST_ROWS,
)
from .file_sink import (
    LOGGED_REJECTIONS as LOGGED_REJECTIONS,
)
from .file_sink import (
    FileSink as FileSink,
)
from .schema import (
    cast_columns,
    check_non_nullable,
    check_python_materializable,
    check_storable,
    check_temporal_array,
    fit,
    has_non_nullable,
    is_nested,
    is_untyped,
    outside_declared,
    validate_parquet_schema,
    without_untyped,
    without_untyped_schema,
)
from .settings import Setting

if TYPE_CHECKING:
    from saturate.writer import drain as drain

log = logging.getLogger(__name__)


# Everything saturate writes beside the data parts lives under one directory whose name starts
# with "__": datasets' loader and pyarrow's dataset reader both skip such paths, so
# load_dataset(out) and pq.read_table(out) see the success parts alone (CONTRACT §1).
SIDECAR_DIR = "__saturate"
MANIFEST_DIR = f"{SIDECAR_DIR}/manifest"
OLD_MANIFEST_DIR = "_manifest"  # outputs written before 0.3: read on resume, never written
ERRORS_DIR = f"{SIDECAR_DIR}/errors"
COMPLETIONS_DIR = f"{SIDECAR_DIR}/completions"
TELEMETRY_DIR = f"{SIDECAR_DIR}/telemetry"

MAX_ERROR_BYTES = 8 * 1024  # 8 KiB UTF-8 cap per diagnostic string
_TRUNCATION_MARKER = "... [truncated]"
ERROR_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB actual encoded JSONL bytes per error file
_ERR_META_RE = re.compile(r"-n(?P<count>\d+)-b(?P<nbytes>\d+)\.jsonl$")

LOCAL_FLUSH_INTERVAL_S = 10.0  # a local output's oldest buffered row is written within this
REMOTE_FLUSH_INTERVAL_S = 60.0  # a remote output's: each write there is a slow commit or upload
DEFAULT_FLUSH_BYTES = 128 * 1024 * 1024  # 128 MiB soft part-size threshold (not a process RAM bound)
_FLUSH_BYTES_SETTING = Setting("flush_bytes", whole=True, low=1, optional=True)
_FLUSH_INTERVAL_SETTING = settings.seconds("flush_interval_s", optional=True)
_ESTIMATE_MAX_NODES = 4096  # caps traversal work per record
_SEQ_BATCH = 256  # max sequence elements scanned per turn so wide lists cannot starve siblings
_SEQ_CONTAINER_BATCH = 32  # pause container sequences so nested dicts/structs score before siblings
_UNVISITED_SEQ_SAMPLES = 8  # probe points for sequences still unentered at traversal cap
_TAIL_PROBE_NODES = 32  # bounded one-level budget when probing a sampled tail container at cap

_NON_RETRYABLE_ERRNOS = frozenset(
    code
    for name in ("ENOSPC", "EDQUOT", "EACCES", "EPERM", "EROFS", "ENAMETOOLONG")
    if (code := getattr(errno, name, None)) is not None
)
_NON_RETRYABLE_HTTP = frozenset({400, 401, 403, 413, 422})
_PARQUET_CORRUPT_ERRORS = (
    pa.ArrowInvalid,
    pa.ArrowTypeError,
    pa.ArrowNotImplementedError,
    pa.ArrowSerializationError,
    EOFError,
)
_DECODE_ERRORS = (
    *_PARQUET_CORRUPT_ERRORS,
    ValueError,
    TypeError,
    OverflowError,
    NotImplementedError,
)


class _CorruptErrorFile(ValueError):
    """Raised strictly for malformed JSONL bytes, schema violations, or framing mismatches."""


_SOURCE_TS_RE = re.compile(r"^(?:part|err)-(\d+)-(\d+)-")


Shard = tuple[int, int]  # (rank, world): this run's shard of a fan-out


class ArrowSchemaLike(Protocol):
    """Any schema carrier exposing `.arrow_schema` (e.g. `datasets.Features`), duck-typed."""

    @property
    def arrow_schema(self) -> pa.Schema: ...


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


def _is_non_retryable_write_error(exc: Exception) -> bool:
    """True for deterministic storage failures (disk full, permission denied, HTTP 413/4xx)
    that should fail fast instead of burning retry backoff sleeps."""
    if isinstance(exc, OSError) and exc.errno in _NON_RETRYABLE_ERRNOS:
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
    return status in _NON_RETRYABLE_HTTP


def _validate_id(id_: object) -> str:
    """Require a non-empty valid UTF-8 string ID (matching CONTRACT §2 sharding)."""
    if not isinstance(id_, str) or not id_:
        raise ValueError(f"ParquetSink: record id must be a non-empty string, got {id_!r}")
    try:
        id_.encode("utf-8")
    except UnicodeEncodeError as e:
        raise ValueError(f"ParquetSink: record id is not valid UTF-8: {e}") from e
    return id_


def _validate_record_keys(record: dict[str, Any]) -> tuple[str, str | None]:
    """Validate top-level key types, `id`, and `error` at the ParquetSink boundary."""
    if not isinstance(record, dict):
        raise TypeError(f"ParquetSink: record must be a dict, got {type(record).__name__}")
    for key in record:
        if not isinstance(key, str):
            raise TypeError(f"ParquetSink: record keys must be str, got {type(key).__name__} ({key!r})")
    id_ = _validate_id(record.get("id"))
    err = record.get("error")
    if err is not None and not isinstance(err, str):
        raise TypeError(f"ParquetSink: record error must be str or None, got {type(err).__name__}")
    return id_, err


def _success_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Return a success record without the reserved `error` key (without mutating `record`)."""
    if "error" not in record:
        return record
    return {k: v for k, v in record.items() if k != "error"}


def _resolve_schema(schema: pa.Schema | ArrowSchemaLike | None) -> pa.Schema | None:
    """Resolve and validate a declared `pyarrow.Schema` or `.arrow_schema` carrier."""
    if schema is None:
        return None
    if isinstance(schema, pa.Schema):
        declared = schema
    else:
        arrow = getattr(schema, "arrow_schema", None)
        if not isinstance(arrow, pa.Schema):
            raise TypeError(
                "declared schema must be a pyarrow.Schema or an object with .arrow_schema "
                f"returning a pyarrow.Schema (e.g. datasets.Features), got {type(schema).__name__}"
            )
        declared = arrow

    dups = sorted({name for name in declared.names if declared.names.count(name) > 1})
    if dups:
        raise ValueError(f"declared schema: duplicate field names: {dups}")
    if "error" in declared.names:
        raise ValueError(
            "declared schema: remove the 'error' column — in saturate 0.5+, "
            "part-*.parquet stores successes only and failures live in "
            "__saturate/errors/*.jsonl (read them with read_errors())."
        )
    if "id" not in declared.names:
        raise ValueError(
            "declared schema: missing id. Include id as a string column, e.g. "
            'pa.schema([("id", pa.string()), ("label", pa.string())]). '
            "parse() returns only your fields; saturate supplies id."
        )
    id_type = declared.field("id").type
    if id_type != pa.string():
        raise ValueError(f"declared schema: id must be string (pa.string()), got {id_type}")
    validate_parquet_schema(declared, exc_type=ValueError, prefix="declared schema: ")
    # Preflight empty-table construction: catches extension/tensor schemas PyArrow cannot
    # materialize via from_pylist (e.g. nested/permuted FixedShapeTensor) while allowing
    # non-nullable user fields.
    try:
        pa.Table.from_pylist([], schema=declared)
    except (pa.ArrowException, NotImplementedError, TypeError, ValueError) as e:
        raise ValueError(f"declared schema: cannot materialize rows for this schema: {e}") from e
    return declared


def _str_bytes(s: str) -> int:
    """UTF-8 byte length of `s` (O(1) fast path for ASCII and large non-ASCII strings)."""
    if s.isascii():
        return len(s)
    if len(s) <= 65536:
        return len(s.encode("utf-8", "surrogatepass"))
    return max(len(s) * 2, sys.getsizeof(s) - 80)


def _positive_int(val: object) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else None


def _buffer_size(buf: object) -> int | None:
    if isinstance(buf, pa.Buffer):
        return buf.size
    if isinstance(buf, (bytes, bytearray)):
        return len(buf)
    if isinstance(buf, memoryview):
        return buf.nbytes
    return _positive_int(getattr(buf, "size", None))


def _arrow_scalar_bytes(value: pa.Scalar) -> int | None:
    try:
        if not value.is_valid:
            return 8
        if isinstance(value, pa.StructScalar):
            return None
        if isinstance(value, pa.ListScalar):
            return value.values.nbytes if value.values is not None else 8
        as_buffer = getattr(value, "as_buffer", None)
        if callable(as_buffer):
            buf = as_buffer()
            if isinstance(buf, pa.Buffer):
                return buf.size
        return 8
    except Exception:
        return 64


def _leaf_bytes(value: object) -> int | None:
    """Estimated byte weight of a non-container value, or None for containers to traverse.

    Never raises on hostile objects (e.g. raising `@property nbytes` / `as_buffer` / `size`).
    """
    if value is None or isinstance(value, (bool, int, float)):
        return 8
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    if isinstance(value, str):
        return _str_bytes(value)
    if isinstance(value, (dict, list, tuple)):
        return None
    if isinstance(value, (memoryview, pa.Buffer)):
        try:
            return _buffer_size(value) or 0
        except Exception:
            return 64
    if isinstance(value, pa.Scalar):
        return _arrow_scalar_bytes(value)
    try:
        as_buffer = getattr(value, "as_buffer", None)
        if callable(as_buffer):
            size = _buffer_size(as_buffer())
            if size is not None:
                return size
    except Exception:
        pass
    try:
        nbytes = _positive_int(getattr(value, "nbytes", None))
        if nbytes is not None:
            return nbytes
    except Exception:
        pass
    return 64


def _fold_dag_weights(
    root_cid: int,
    self_bytes: dict[int, int],
    child_refs: dict[int, dict[int, int]],
) -> int:
    """Fold container weights from `root_cid`: shared DAG aliases multiply by reference count
    (matching Arrow serialization), while active cycle back-edges contribute 0."""
    if not child_refs:
        return self_bytes.get(root_cid, 0)

    memo: dict[int, int] = {}
    visiting: set[int] = {root_cid}
    # Frame: (cid, mult_for_parent, iterator of (child_cid, count), accumulated_bytes)
    stack: list[tuple[int, int, Iterator[tuple[int, int]], int]] = [
        (root_cid, 1, iter(child_refs.get(root_cid, {}).items()), self_bytes.get(root_cid, 0))
    ]

    while stack:
        cid, mult, it, acc = stack[-1]
        pushed = False
        for child_cid, count in it:
            if child_cid in memo:
                acc += count * memo[child_cid]
                continue
            if child_cid in visiting:
                continue  # active back-edge: break cycle cleanly
            if child_cid not in child_refs:
                w = self_bytes.get(child_cid, 0)
                memo[child_cid] = w
                acc += count * w
                continue
            stack[-1] = (cid, mult, it, acc)
            visiting.add(child_cid)
            stack.append(
                (child_cid, count, iter(child_refs[child_cid].items()), self_bytes.get(child_cid, 0))
            )
            pushed = True
            break
        if not pushed:
            stack.pop()
            visiting.discard(cid)
            memo[cid] = acc
            if stack:
                p_cid, p_mult, p_it, p_acc = stack[-1]
                stack[-1] = (p_cid, p_mult, p_it, p_acc + mult * acc)
    return memo[root_cid]


@dataclasses.dataclass(slots=True)
class _SeqCursor:
    seq: list[Any] | tuple[Any, ...]
    idx: int = 0
    leaf_bytes: int = 0
    leaves: int = 0
    saw_container: bool = False


def _probe_container(item: object, max_nodes: int) -> int | None:
    """One-level bounded estimate for a sampled container when traversal hits cap."""
    return _estimate_bytes(item, max_nodes=_TAIL_PROBE_NODES) if max_nodes > _TAIL_PROBE_NODES else None


class _ByteWalk:
    """Shallow-first, cycle-safe, DAG-aware byte walk with bounded node budget."""

    __slots__ = (
        "max_nodes",
        "nodes",
        "nested_bytes",
        "nested_containers",
        "enqueued",
        "self_bytes",
        "child_refs",
        "mappings",
        "sequences",
    )

    def __init__(self, root: object, max_nodes: int) -> None:
        self.max_nodes = max_nodes
        self.nodes = 0
        self.nested_bytes = 0  # non-root container bytes (prevents root-blob skew on cap)
        self.nested_containers = 0
        self.enqueued: dict[int, object] = {id(root): root}  # keeps containers alive (no id reuse)
        self.self_bytes: dict[int, int] = {}
        self.child_refs: dict[int, dict[int, int]] = {}
        self.mappings: deque[tuple[dict[Any, Any] | pa.StructScalar, bool]] = deque()
        self.sequences: deque[_SeqCursor] = deque()
        if isinstance(root, (dict, pa.StructScalar)):
            self.mappings.append((root, True))
        elif isinstance(root, (list, tuple)):
            self.sequences.append(_SeqCursor(root))

    def _link_child(self, parent_cid: int, child: object) -> bool:
        """Record a parent -> child container edge and enqueue `child` once; return True if new."""
        child_cid = id(child)
        refs = self.child_refs.setdefault(parent_cid, {})
        refs[child_cid] = refs.get(child_cid, 0) + 1
        if child_cid in self.enqueued:
            return False
        self.enqueued[child_cid] = child
        if isinstance(child, (dict, pa.StructScalar)):
            self.mappings.append((child, False))
        elif isinstance(child, (list, tuple)):
            self.sequences.append(_SeqCursor(child))
        return True

    def _step_mapping(self, cur: dict[Any, Any] | pa.StructScalar, is_root: bool) -> None:
        cid = id(cur)
        if cid in self.self_bytes:
            return
        own = 64
        if not is_root:
            self.nested_containers += 1
            self.nested_bytes += 64
        inspected = 0
        dict_bytes = 0
        dict_total = len(cur) if isinstance(cur, dict) else len(cur.type)
        for k, v in cur.items():
            if self.nodes >= self.max_nodes:
                rem = max(0, dict_total - inspected)
                per_entry = max(64, (dict_bytes + inspected - 1) // inspected) if inspected else 64
                extra = rem * per_entry
                own += extra
                if not is_root:
                    self.nested_bytes += extra
                break
            self.nodes += 1
            inspected += 1
            kb = _str_bytes(k) if type(k) is str else (_leaf_bytes(k) or 64)
            vb = _leaf_bytes(v)
            if vb is not None:
                entry = kb + vb
                own += entry
                dict_bytes += entry
                if not is_root:
                    self.nested_bytes += entry
                continue
            own += kb
            dict_bytes += kb + 64
            if not is_root:
                self.nested_bytes += kb
            self._link_child(cid, v)
        self.self_bytes[cid] = own

    def _step_sequence(self, cur: _SeqCursor) -> None:
        seq = cur.seq
        cid = id(seq)
        if cur.idx == 0:
            if cid in self.self_bytes:
                return
            self.self_bytes[cid] = 32
            self.nested_containers += 1
            self.nested_bytes += 32

        n = len(seq)
        end = cur.idx + min(n - cur.idx, self.max_nodes - self.nodes, _SEQ_BATCH)
        scalar_count = 0
        chunk_leaves = 0
        chunk_leaf_bytes = 0
        queued_containers = 0
        for pos in range(cur.idx, end):
            item = seq[pos]
            ti = type(item)
            if ti is float or ti is int or ti is bool or item is None:
                scalar_count += 1
                continue
            if ti is bytes or ti is bytearray:
                chunk_leaf_bytes += len(item)
                chunk_leaves += 1
                continue
            if ti is str:
                chunk_leaf_bytes += _str_bytes(item)
                chunk_leaves += 1
                continue
            ib = _leaf_bytes(item)
            if ib is not None:
                chunk_leaf_bytes += ib
                chunk_leaves += 1
                continue
            cur.saw_container = True
            if self._link_child(cid, item):
                queued_containers += 1
                if queued_containers >= _SEQ_CONTAINER_BATCH:
                    end = pos + 1
                    break

        self.nodes += end - cur.idx
        cur.idx = end
        cur.leaves += chunk_leaves + scalar_count
        own_add = chunk_leaf_bytes + scalar_count * 8
        if own_add:
            self.self_bytes[cid] += own_add
            self.nested_bytes += own_add
            cur.leaf_bytes += own_add
        if cur.idx < n:
            (self.sequences.append if self.nodes < self.max_nodes else self.sequences.appendleft)(cur)

    def _score_unvisited(self) -> None:
        """Attach conservative remainder estimates to containers still queued at max_nodes."""
        avg_container = (
            max(64, self.nested_bytes // self.nested_containers)
            if self.nested_containers
            else max(64, sum(self.self_bytes.values()))
        )
        for m, _is_root in self.mappings:
            mid = id(m)
            if mid not in self.self_bytes:
                m_len = len(m) if isinstance(m, dict) else len(m.type)
                self.self_bytes[mid] = max(avg_container, 64 + m_len * 64)

        for cur in self.sequences:
            sid = id(cur.seq)
            rem = len(cur.seq) - cur.idx
            if rem <= 0:
                continue
            if cur.idx == 0:
                if sid not in self.self_bytes:
                    self.self_bytes[sid] = self._estimate_unentered_seq(cur.seq, rem, avg_container)
                continue
            if cur.saw_container:
                self.self_bytes[sid] = self.self_bytes.get(sid, 32) + rem * avg_container
                continue
            avg_leaf = max(8, (cur.leaf_bytes + cur.leaves - 1) // max(1, cur.leaves))
            last_b = _leaf_bytes(cur.seq[-1])
            if last_b is None:
                last_b = _probe_container(cur.seq[-1], self.max_nodes)
            tail_est = (
                last_b + (rem - 1) * avg_leaf if last_b is not None and last_b > avg_leaf else rem * avg_leaf
            )
            self.self_bytes[sid] = self.self_bytes.get(sid, 32) + tail_est

    def _estimate_unentered_seq(
        self, seq: list[Any] | tuple[Any, ...], length: int, avg_container: int
    ) -> int:
        k = min(length, _UNVISITED_SEQ_SAMPLES)
        sample_max = 8
        saw_sub = False
        for j in range(k):
            pos = (j * (length - 1)) // max(1, k - 1) if k > 1 else 0
            item = seq[pos]
            sb = _leaf_bytes(item)
            if sb is None:
                saw_sub = True
                sb = _probe_container(item, self.max_nodes)
            if sb is not None and sb > sample_max:
                sample_max = sb
        per_item = max(avg_container, sample_max) if saw_sub else sample_max
        return 32 + length * per_item

    def run(self, root_cid: int) -> int:
        while (self.mappings or self.sequences) and self.nodes < self.max_nodes:
            if self.mappings:
                self._step_mapping(*self.mappings.popleft())
            else:
                self._step_sequence(self.sequences.popleft())
        if self.mappings or self.sequences:
            self._score_unvisited()
        return _fold_dag_weights(root_cid, self.self_bytes, self.child_refs)


def _estimate_bytes(value: object, max_nodes: int = _ESTIMATE_MAX_NODES) -> int:
    """Shallow-first, cycle-safe, DAG-aware approximate byte weight for `flush_bytes`.

    Scores direct scalars, UTF-8 strings, blobs, and Arrow buffers on each mapping before
    descending into sequences, multiplies shared container aliases as Arrow serializes them,
    and conservatively extrapolates unvisited entries if `max_nodes` is reached.
    """
    leaf = _leaf_bytes(value)
    if leaf is not None:
        return leaf
    return _ByteWalk(value, max_nodes).run(id(value))


def _safe_estimate_bytes(value: object) -> int:
    """Failure-safe wrapper around `_estimate_bytes`: estimation must never abort `append()`."""
    try:
        return _estimate_bytes(value)
    except Exception:
        return 64


class Resumable(Protocol):
    """An output that can say which row ids it already holds: what a resume needs."""

    def existing_ids(self, retry_errors: bool = False) -> set[str]: ...


class Sink(Resumable, Protocol):
    """What a run needs from an output: the ids it holds, and somewhere to put a record. Anything
    with these three methods is a sink. The optional extras (probe, buffered_since, begin_run,
    write_telemetry, write_stats, write_marker, rows_demoted, error_only_ids and two settings)
    are read in one place, saturate.sink.sink_hooks()."""

    def append(self, record: dict[str, Any], /) -> None: ...

    def flush(self) -> None: ...


@dataclasses.dataclass(frozen=True)
class SinkHooks:
    """The optional parts of the sink contract, read in one place. A hook the sink does not
    have is None (or a zero/empty reader for counters). A custom probe() should raise
    ValueError, TypeError, or OverflowError to reject a single row (translating backend
    exceptions inside probe()); any other exception aborts the run."""

    probe: Callable[[dict], None] | None  # check a record fits before it is buffered
    flush_interval_s: float | None  # flush buffered rows once the oldest has waited this long
    begin_run: Callable[[Shard], None] | None  # a run on this shard starts
    write_telemetry: Callable[[Shard, list[str]], None] | None  # the run's tick lines so far, all of them
    write_stats: Callable[[Shard, str], None] | None  # the run's Stats as JSON
    write_marker: Callable[[Shard], None] | None  # the shard is complete
    telemetry_every_ticks: int
    buffered_since: Callable[[], float | None] | None = None  # oldest buffered row's monotonic time
    rows_demoted: Callable[[], int] = lambda: 0  # cumulative rows flush demoted to errors
    error_only_ids: Callable[[], set[str]] = lambda: set()  # error-only ids from last existing_ids()


def sink_hooks(sink: Resumable) -> SinkHooks:
    """Collect the optional lifecycle, accounting, and telemetry hooks exposed by a `Sink`."""
    interval = getattr(sink, "flush_interval_s", None)
    raw_ticks = getattr(sink, "telemetry_every_ticks", 30)
    ticks = raw_ticks if isinstance(raw_ticks, int) and not isinstance(raw_ticks, bool) else 30
    return SinkHooks(
        probe=getattr(sink, "probe", None),
        flush_interval_s=interval if interval and interval > 0 else None,  # 0: no timer
        begin_run=getattr(sink, "begin_run", None),
        write_telemetry=getattr(sink, "write_telemetry", None),
        write_stats=getattr(sink, "write_stats", None),
        write_marker=getattr(sink, "write_marker", None),
        telemetry_every_ticks=max(1, ticks),
        buffered_since=getattr(sink, "buffered_since", None),
        rows_demoted=lambda: getattr(sink, "rows_demoted", 0),
        error_only_ids=lambda: getattr(sink, "error_only_ids", set()),
    )


def _parquet_bytes(table: pa.Table) -> bytes:
    """Serialize `table` to zstd-compressed Parquet bytes in memory."""
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf, compression="zstd")
    return buf.getvalue().to_pybytes()


def _is_string_type(dtype: pa.DataType) -> bool:
    return pa.types.is_string(dtype) or pa.types.is_large_string(dtype)


def _read_table(f, columns: list[str] | None = None) -> pa.Table:
    # Arrow #50482: a dataset scan over a Python handle can hang at interpreter exit.
    # Keep each file's I/O and decoding synchronous; resume still parallelizes across files.
    table = pq.ParquetFile(f, pre_buffer=False).read(columns=columns, use_threads=False)
    # ParquetFile silently omits missing columns; to_pylist keeps only the last duplicate.
    names = table.column_names
    if columns is not None and names != columns:
        raise pa.ArrowInvalid(f"expected columns {columns}, got {names}")
    if len(set(names)) != len(names):
        raise pa.ArrowInvalid("duplicate column names in Parquet part")
    return table


def _validate_part_table(table: pa.Table) -> bool:
    """Validate required columns of a full Parquet part table; return True if legacy `error` col exists."""
    names = table.column_names
    if "id" not in names:
        raise pa.ArrowInvalid("missing required 'id' column")
    id_type = table.schema.field("id").type
    if not _is_string_type(id_type):
        raise pa.ArrowInvalid(f"'id' column must be string, got {id_type}")
    has_error = "error" in names
    if has_error:
        err_type = table.schema.field("error").type
        if not (_is_string_type(err_type) or pa.types.is_null(err_type)):
            raise pa.ArrowInvalid(f"legacy 'error' column must be string or null, got {err_type}")
    return has_error


def _read_done_and_errors_from_pf(
    pf: pq.ParquetFile, *, manifest: bool = False, errors_only: bool = False
) -> tuple[set[str], list[tuple[str, str]]]:
    """Read `(done_ids, legacy_error_pairs)` synchronously from an open `ParquetFile`."""
    schema = pf.schema_arrow
    names = schema.names
    if len(set(names)) != len(names):
        raise pa.ArrowInvalid("duplicate column names in Parquet part")
    if "id" not in names:
        raise pa.ArrowInvalid("missing required 'id' column")
    id_type = schema.field("id").type
    if not _is_string_type(id_type):
        raise pa.ArrowInvalid(f"'id' column must be string, got {id_type}")
    has_error = "error" in names
    if manifest:
        allowed = {"id", "error"} if has_error else {"id"}
        if set(names) != allowed:
            raise pa.ArrowInvalid(f"unexpected manifest columns {names}")
    cols = ["id", "error"] if has_error else ["id"]
    table = pf.read(columns=cols, use_threads=False)
    if table.column_names != cols:
        raise pa.ArrowInvalid(f"expected columns {cols}, got {table.column_names}")
    done: set[str] = set()
    errors: list[tuple[str, str]] = []
    if not has_error:
        for id_ in table["id"].to_pylist():
            if not isinstance(id_, str) or not id_:
                raise pa.ArrowInvalid(f"invalid id value {id_!r}")
            if not errors_only:
                done.add(id_)
        return done, errors
    err_type = table.schema.field("error").type
    if not (_is_string_type(err_type) or pa.types.is_null(err_type)):
        raise pa.ArrowInvalid(f"legacy 'error' column must be string or null, got {err_type}")
    for id_, err in zip(table["id"].to_pylist(), table["error"].to_pylist(), strict=True):
        if not isinstance(id_, str) or not id_:
            raise pa.ArrowInvalid(f"invalid id value {id_!r}")
        if err is not None:
            if not isinstance(err, str):
                raise pa.ArrowInvalid(f"invalid error value {err!r}")
            errors.append((id_, err))
        elif not errors_only:
            done.add(id_)
    return done, errors


def _read_done_and_errors_from_file(
    f, *, manifest: bool = False, errors_only: bool = False
) -> tuple[set[str], list[tuple[str, str]]]:
    """Read `(done_ids, legacy_error_pairs)` synchronously from a 0.5+ `[id]` or legacy
    `[id, error]` Parquet manifest or part file. Validates ID projections on manifests even when
    `errors_only=True` (without retaining the `done` set in memory) so corrupt manifests always
    fall back to the underlying part consistently with resume."""
    return _read_done_and_errors_from_pf(
        pq.ParquetFile(f, pre_buffer=False), manifest=manifest, errors_only=errors_only
    )


def _read_id_error_from_file(f, *, manifest: bool = False) -> tuple[set[str], set[str]]:
    """Read `(done_ids, failed_ids)` synchronously from a 0.5+ `[id]` or legacy `[id, error]`
    Parquet manifest or part file."""
    done, errors = _read_done_and_errors_from_file(f, manifest=manifest)
    return done, {id_ for id_, _ in errors}


def _read_file_with_retry(
    fs,
    path: str,
    reader,
    corrupt_errors: tuple[type[BaseException], ...],
    *,
    attempts: int = 3,
    propagate_io: bool = True,
    log_prefix: str = "",
):
    """Open `path` and run `reader(file)`. Demonstrably corrupt bytes (`corrupt_errors`) warn
    and return None immediately. Transient operational errors retry up to `attempts`; when
    exhausted (or non-retryable like PermissionError), either raise (`propagate_io=True` for
    authoritative files) or warn and return None (`propagate_io=False` for manifest fallback)."""
    prefix = f"{log_prefix}: " if log_prefix else ""
    for i in range(attempts):
        try:
            with fs.open(path, "rb") as f:
                return reader(f)
        except (MemoryError, pa.ArrowMemoryError, pa.ArrowCancelled):
            raise
        except corrupt_errors as e:
            log.warning(f"{prefix}skipping unreadable {path}: {e}")
            return None
        except Exception as e:
            if _is_non_retryable_write_error(e) or i + 1 >= attempts:
                if propagate_io:
                    raise
                log.warning(f"{prefix}skipping unreadable {path}: {e}")
                return None
            time.sleep(0.5 * 2**i)
    return None


def _group_manifests_by_part(
    fs,
    root: str,
    part_names: set[str],
    *,
    warn_orphans: bool = False,
    log_many: bool = False,
) -> dict[str, list[str]]:
    """Map each existing part basename to its matching current/legacy manifest path(s)."""
    raw = sorted(
        _glob_or_empty(fs, f"{root}/{MANIFEST_DIR}/ids-*.parquet")
        + _glob_or_empty(fs, f"{root}/{OLD_MANIFEST_DIR}/ids-*.parquet")
    )
    by_part: dict[str, list[str]] = {}
    orphans = 0
    kept = 0
    for m in raw:
        pname = m.rsplit("/", 1)[-1][4:]
        if pname not in part_names:
            orphans += 1
            continue
        by_part.setdefault(pname, []).append(m)
        kept += 1
    if warn_orphans and orphans:
        log.warning(f"resume: ignoring {orphans} orphan manifest(s) with no matching part")
    if log_many and kept > 1000:
        log.info(
            f"resume: reading {kept} manifest files "
            "(fewer, larger parts: a larger flush_every, flush_bytes, or flush_interval_s on ParquetSink)"
        )
    return by_part


def _resolve_part_done_and_errors(
    fs,
    part_path: str,
    manifest_paths: list[str],
    *,
    errors_only: bool = False,
    attempts: int = 3,
    log_prefix: str = "resume",
) -> tuple[set[str], list[tuple[str, str]]] | None:
    """Resolve `(done_ids, legacy_errors)` for one part via its manifest(s), falling back to the
    authoritative part if manifests are missing, unreadable, or conflicting across layouts."""
    full_check = len(manifest_paths) > 1 or not errors_only
    if manifest_paths:
        readable: list[tuple[set[str], list[tuple[str, str]]]] = []
        for mpath in manifest_paths:
            got = _read_file_with_retry(
                fs,
                mpath,
                lambda f: _read_done_and_errors_from_file(f, manifest=True, errors_only=not full_check),
                _PARQUET_CORRUPT_ERRORS,
                attempts=attempts,
                propagate_io=False,
                log_prefix=log_prefix,
            )
            if got is not None:
                readable.append(got)
        if len(readable) == 1:
            done, errs = readable[0]
            return (set(), errs) if errors_only else (done, errs)
        if len(readable) > 1:
            first_done, first_errs = readable[0]
            if all(d == first_done and e == first_errs for d, e in readable[1:]):
                return (set(), first_errs) if errors_only else (first_done, first_errs)
            log.warning(
                f"{log_prefix}: conflicting duplicate manifests for {part_path}; falling back to part"
            )
    return _read_file_with_retry(
        fs,
        part_path,
        lambda f: _read_done_and_errors_from_file(f, manifest=False, errors_only=errors_only),
        _PARQUET_CORRUPT_ERRORS,
        attempts=attempts,
        propagate_io=True,
        log_prefix=log_prefix,
    )


def _error_source_key(kind: str, path: str) -> tuple[int, int, int, int, str]:
    """Chronological sort key across legacy `part-*.parquet` and `err-*.jsonl` files."""
    base = path.rsplit("/", 1)[-1]
    match = _SOURCE_TS_RE.match(base)
    if match is not None:
        return (0, int(match.group(1)), int(match.group(2)), 0 if kind == "part" else 1, base)
    return (-1 if kind == "part" else 1, 0, 0, 0 if kind == "part" else 1, base)


def _open_error_stream(raw_file, path: str):
    """Suffix dispatch for error sidecar streams (reserves `.jsonl.gz` for future extension)."""
    if path.endswith(".jsonl"):
        return raw_file
    raise _CorruptErrorFile(f"unsupported error sidecar format: {path}")


def _parse_error_stream(raw_file, path: str, on_record: Callable[[str, str], None]) -> None:
    """Stream one JSONL error file, validating every line and framing before returning.

    Raises `_CorruptErrorFile` strictly for malformed bytes, invalid JSON/fields, or framing
    mismatches; operational I/O errors from `raw_file` iteration propagate untouched."""
    stream = _open_error_stream(raw_file, path)
    meta = _ERR_META_RE.search(path.rsplit("/", 1)[-1])
    count = 0
    total_bytes = 0
    for raw_line in stream:
        if not raw_line.endswith(b"\n"):
            raise _CorruptErrorFile("missing trailing newline (truncated error file)")
        total_bytes += len(raw_line)
        count += 1
        try:
            obj = json.loads(raw_line.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("error record is not a JSON object")
            id_ = _validate_id(obj.get("id"))
            err = obj.get("error")
            if not isinstance(err, str):
                raise ValueError("error record missing string 'error' field")
        except (ValueError, TypeError, UnicodeDecodeError) as exc:
            raise _CorruptErrorFile(str(exc)) from exc
        on_record(id_, err)
    if count == 0:
        raise _CorruptErrorFile("empty error file")
    if meta is not None:
        exp_count, exp_bytes = int(meta.group("count")), int(meta.group("nbytes"))
        if count != exp_count or total_bytes != exp_bytes:
            raise _CorruptErrorFile(
                f"error file framing mismatch: got {count} records / {total_bytes} bytes, "
                f"expected {exp_count} / {exp_bytes}"
            )


def _parse_error_stream_ids(raw_file, path: str) -> set[str]:
    """Stream one JSONL error file, validate framing, and retain only IDs (dropping diagnostics)."""
    seen: set[str] = set()
    _parse_error_stream(raw_file, path, lambda id_, _err: seen.add(id_))
    return seen


def _parse_error_stream_records(raw_file, path: str) -> list[tuple[str, str]]:
    """Stream one JSONL error file, validate framing, and return `(id, error)` pairs."""
    records: list[tuple[str, str]] = []
    _parse_error_stream(raw_file, path, lambda id_, err: records.append((id_, err)))
    return records


def _strict_glob(fs, pattern: str) -> list[str]:
    """Call `fs.glob(pattern, on_error='raise')` so directory permission/I/O failures surface
    instead of silently returning `[]` (fsspec defaults to `on_error='omit'`)."""
    try:
        return sorted(fs.glob(pattern, on_error="raise"))
    except TypeError as e:
        if "on_error" not in str(e) and "unexpected keyword" not in str(e):
            raise
        return sorted(fs.glob(pattern))


def _list_parts(fs, root: str) -> list[str]:
    """The data parts of an output dir, in write order (the CONTRACT part-name pattern)."""
    return _strict_glob(fs, f"{root}/part-*.parquet")


def _glob_or_empty(fs, pattern: str) -> list[str]:
    """Sorted strict glob results, treating only a missing sidecar subdirectory as empty."""
    try:
        return _strict_glob(fs, pattern)
    except FileNotFoundError:
        return []


def _list_error_files(fs, root: str) -> list[str]:
    """The error sidecar files of an output dir, in write order."""
    return _glob_or_empty(fs, f"{root}/{ERRORS_DIR}/err-*.jsonl")


@dataclasses.dataclass
class _ErrorChunk:
    name: str
    data: bytes
    written: bool = False


@dataclasses.dataclass
class _PendingFlush:
    """Immutable prepared flush with stable filenames so retries (including `_Writer._finish()`)
    never duplicate successes or regenerate keys."""

    row_count: int
    part_name: str | None
    part_bytes: bytes | None
    manifest_name: str | None
    manifest_bytes: bytes | None
    error_chunks: list[_ErrorChunk]
    pinned_schema: pa.Schema | None
    label: str
    part_written: bool = False
    manifest_written: bool = False


def _encode_error_chunks(
    errors: list[tuple[str, str]],
    ms: int,
    seq: int,
    uid: str,
    *,
    max_chunk_bytes: int | None = None,
) -> list[_ErrorChunk]:
    """Encode `(id, error)` failures as compact pure-ASCII JSONL chunks capped at
    `ERROR_CHUNK_BYTES` actual encoded bytes, splitting cleanly between complete lines."""
    limit = ERROR_CHUNK_BYTES if max_chunk_bytes is None else max_chunk_bytes
    chunks: list[_ErrorChunk] = []
    buf = bytearray()
    count = 0

    def _finish() -> None:
        nonlocal buf, count
        if not count:
            return
        data = bytes(buf)
        name = f"err-{ms}-{seq:06d}-{uid}-{len(chunks):04d}-n{count}-b{len(data)}.jsonl"
        chunks.append(_ErrorChunk(name=name, data=data))
        buf = bytearray()
        count = 0

    for rid, err in errors:
        line = (
            json.dumps({"id": rid, "error": err}, separators=(",", ":"), ensure_ascii=True) + "\n"
        ).encode("ascii")
        if count and len(buf) + len(line) > limit:
            _finish()
        buf.extend(line)
        count += 1
    _finish()
    return chunks


# what a value that cannot be stored raises: Python's conversion errors, and Arrow's own (an
# ArrowNotImplementedError, e.g. for a uuid.UUID, is a RuntimeError, not a TypeError)
UNSTORABLE = (TypeError, ValueError, OverflowError, pa.ArrowException)


def error_row(id_, exc: BaseException) -> dict:
    """The record a row that cannot be stored leaves behind (CONTRACT §4)."""
    return {"id": str(id_), "error": cap_error(f"parse output not storable: {exc}")}


class ParquetSink:
    """Append success-only Parquet parts, `[id]` manifests, and JSONL error sidecars to a local
    directory or fsspec URI.

    This is pump()'s default sink for paths and URIs. `part-*.parquet` stores successes only
    (`id` + user fields, no `error` column); failures are written to
    `__saturate/errors/err-*.jsonl` (zero error files on clean runs; read them with
    `read_errors()`). By default, types are fixed as fields appear. A declared `schema` accepts
    a `pyarrow.Schema` or any object exposing `.arrow_schema` (such as `datasets.Features`,
    preserving Arrow metadata), must include string `id`, must NOT include `error`, and allows
    non-nullable user fields. Flushes are triggered inside `append()` by `flush_every` rows
    (default 1000), `flush_bytes` estimated buffered payload bytes (default 128 MiB, a soft
    per-part threshold checked after each append, not a process RAM bound; `None` disables), or
    the oldest buffered row reaching `flush_interval_s` (`None` uses the local/remote default
    interval of 10 s / 60 s; `0` disables age-based flushing consistently in both `append()` and
    the writer — use `flush_every=1` for per-row durability). The writer also enforces the age
    trigger with no new arrivals.
    """

    def __init__(
        self,
        out_uri: str | Path,
        flush_every: int | None = None,
        schema: pa.Schema | ArrowSchemaLike | None = None,
        read_workers: int = 16,
        flush_interval_s: float | None = None,
        create: bool = True,
        flush_bytes: int | None = DEFAULT_FLUSH_BYTES,
    ):
        """`create=False` opens the output for reading only: no repo, bucket or directory is
        created, and a missing output reads as empty (resume checks, existing_ids())."""
        checked_bytes = settings.coerce("ParquetSink", (_FLUSH_BYTES_SETTING,), {"flush_bytes": flush_bytes})[
            "flush_bytes"
        ]
        settings.check("ParquetSink", (_FLUSH_INTERVAL_SETTING,), {"flush_interval_s": flush_interval_s})
        checked_interval = settings.native(
            "ParquetSink", _FLUSH_INTERVAL_SETTING, flush_interval_s, allow_zero_underflow=False
        )
        declared = _resolve_schema(schema)

        import fsspec

        self.fs, self.root = fsspec.url_to_fs(os.fspath(out_uri))
        proto = getattr(self.fs, "protocol", ())  # fsspec: a str or a tuple of aliases — match exactly
        protos = set(proto) if isinstance(proto, (tuple, list)) else {proto}
        local = "file" in protos
        self._local = local
        self._hf_fs = False
        if "hf" in protos:
            try:
                from huggingface_hub import HfFileSystem

                self._hf_fs = isinstance(self.fs, HfFileSystem)
            except ImportError:
                pass
        self.flush_every = flush_every if flush_every is not None else 1000
        self.flush_bytes: int | None = checked_bytes
        self.flush_interval_s: float = (
            float(checked_interval)
            if checked_interval is not None
            else (LOCAL_FLUSH_INTERVAL_S if local else REMOTE_FLUSH_INTERVAL_S)
        )
        self.read_workers = read_workers  # resume read concurrency; 1 = sequential
        self.error_only_ids: set[str] = set()
        self._buf: list[dict[str, Any]] = []
        self._buf_bytes: int = 0
        self._buf_since: float | None = None  # monotonic time of the oldest buffered row
        self._extra_since: float | None = None  # oldest row appended after an in-flight failed flush
        self._pending: _PendingFlush | None = None  # stable pending flush for idempotent retries
        self._declared: pa.Schema | None = declared
        self._has_non_nullable: bool = has_non_nullable(declared) if declared is not None else False
        # dynamic mode: pinned at first sight, extended by new columns and new nested fields
        self._schema: pa.Schema | None = None
        self._pinned: dict[str, pa.DataType] = {}  # name -> pinned type (empty until pinned)
        self._fits: dict[tuple[pa.DataType, pa.DataType], pa.DataType | None] = {}  # (val, pin) -> fit()
        if declared is not None:
            self._pin(declared)
        self._seeded = declared is not None  # dynamic mode reads its pin back from existing parts
        self.rows_demoted = 0  # rows flush turned into error records (type conflicts, cumulative)
        self._seq = 0  # per-sink flush counter: sorted(names) == write order on ms collisions
        self._telemetry_names: dict[int, str] = {}  # shard rank -> this run's telemetry file
        self._buf_schema: pa.Schema | None = None  # types of the rows buffered so far (dynamic mode)
        self._parts: list[str] | None = None  # part listing from existing_ids(), reused by the seed
        self._probe_cache: tuple[dict, pa.Schema] | None = None  # the record probe() last typed
        # periodic telemetry cadence in controller ticks (~2 s each): about a minute locally;
        # on a remote store every rewrite is a commit, so about five minutes there
        self.telemetry_every_ticks = 30 if local else 150
        self.rows_written = 0
        if create and "hf" in protos and self.root.startswith(("datasets/", "buckets/")):
            parts = self.root.split("/")
            if len(parts) >= 3:
                repo = f"{parts[1]}/{parts[2]}"
                try:
                    from huggingface_hub import HfApi

                    if parts[0] == "datasets":
                        HfApi().create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
                    else:
                        HfApi().create_bucket(repo, private=True, exist_ok=True)
                    # fsspec shares one filesystem instance per process: a read-only check that
                    # found no repo left "missing" in its cache, and every write would fail on it
                    self.fs.invalidate_cache()
                except Exception as e:
                    log.warning(f"could not ensure output repo {repo}: {e}")
        if create:
            try:
                self.fs.makedirs(self.root, exist_ok=True)
            except Exception:
                pass  # HfFileSystem: directories are implicit beyond the repo itself

    def _read_parquet(self, path: str, reader, attempts: int = 3, *, propagate_io: bool = False):
        return _read_file_with_retry(
            self.fs,
            path,
            reader,
            _PARQUET_CORRUPT_ERRORS,
            attempts=attempts,
            propagate_io=propagate_io,
        )

    def _read_error_file_ids(self, path: str) -> set[str] | None:
        """Failed IDs from one JSONL error sidecar, streaming and discarding diagnostic text."""
        return _read_file_with_retry(
            self.fs,
            path,
            lambda f: _parse_error_stream_ids(f, path),
            (_CorruptErrorFile,),
            propagate_io=True,
        )

    def _map_reads(self, paths: list[str], fn: Callable[[str], _T]) -> Iterator[tuple[str, _T]]:
        """Yield `(path, result)` across `paths` using bounded thread parallelism when configured."""
        yield from _parallel_map(paths, fn, workers=self.read_workers)

    def _scan_parts_and_manifests(self, parts: list[str]) -> tuple[set[str], set[str], list[str]]:
        """Manifest-first scan of `parts`: returns `(done_ids, legacy_failed_ids, valid_parts)`."""
        part_names = {p.rsplit("/", 1)[-1] for p in parts}
        by_part = _group_manifests_by_part(self.fs, self.root, part_names, warn_orphans=True, log_many=True)
        done: set[str] = set()
        failed: set[str] = set()
        valid_parts: list[str] = []
        for path, got in self._map_reads(
            parts,
            lambda p: _resolve_part_done_and_errors(
                self.fs, p, by_part.get(p.rsplit("/", 1)[-1], []), log_prefix="resume"
            ),
        ):
            if got is not None:
                valid_parts.append(path)
                d, errs = got
                done |= d
                for id_, _ in errs:
                    failed.add(id_)
        return done, failed, valid_parts

    def existing_ids(self, retry_errors: bool = False) -> set[str]:
        """Manifest-first, exact: scans `[id]` (and legacy `[id, error]`) manifests, falls back
        to individual parts lacking a readable manifest (or with conflicting duplicate manifests),
        ignores orphan manifests, and reads `__saturate/errors/err-*.jsonl` independently
        (including when there are zero Parquet parts). Corrupt uncovered parts and corrupt JSONL
        files are warned and skipped; exhausted operational I/O failures on authoritative files
        raise instead of silently forgetting durable records. Returns all recorded ids, or just
        successful ids with `retry_errors=True`. Either way, `error_only_ids` holds the ids with
        errors but no success."""
        try:
            parts = _list_parts(self.fs, self.root)
        except FileNotFoundError:  # an output that does not exist yet (a repo never created)
            self._parts = []
            self.error_only_ids = set()
            return set()
        done, failed, valid_parts = self._scan_parts_and_manifests(parts)
        self._parts = valid_parts  # exclude corrupt parts rejected during resume from schema seeding
        error_files = _list_error_files(self.fs, self.root)
        if len(error_files) > 1000:
            log.info(
                f"resume: reading {len(error_files)} error files "
                "(fewer, larger flushes: raise flush_every, flush_bytes, or flush_interval_s on ParquetSink)"
            )
        for _path, err_ids in self._map_reads(error_files, self._read_error_file_ids):
            if err_ids is not None:
                failed |= err_ids

        if self._declared is None and not self._seeded:
            self._seed_schema()  # now, before any request is in flight, not at the first probe
        self.error_only_ids = failed - done  # skipped unless retry_errors: resume says how many
        if not retry_errors:
            done |= self.error_only_ids
        return done

    def _pin(self, schema: pa.Schema) -> pa.Schema:
        """Pins the typed part of `schema` (`without_untyped`): an untyped column or nested field
        never pins, so its first typed value is free to set it. Dynamic mode normalizes inherited
        fields to nullable so resuming a declared non-nullable output dynamically never fails on
        absent fields."""
        if self._declared is None:
            schema = without_untyped_schema(schema, force_nullable=True)
        self._schema = schema
        self._pinned = {f.name: f.type for f in schema if not is_untyped(f.type)}
        self._fits = {}  # the cached verdicts were for the old pin
        return schema

    @staticmethod
    def _validate_seed_schema(schema: pa.Schema) -> pa.Schema:
        """Validate required footer columns before seeding a dynamic pin; strip legacy `error`."""
        names = schema.names
        if len(set(names)) != len(names):
            raise pa.ArrowInvalid("duplicate column names in Parquet part")
        if "id" not in names:
            raise pa.ArrowInvalid("missing required 'id' column")
        id_type = schema.field("id").type
        if not _is_string_type(id_type):
            raise pa.ArrowInvalid(f"'id' column must be string, got {id_type}")
        if "error" in names:
            err_type = schema.field("error").type
            if not (_is_string_type(err_type) or pa.types.is_null(err_type)):
                raise pa.ArrowInvalid(f"legacy 'error' column must be string or null, got {err_type}")
            schema = schema.remove(schema.get_field_index("error"))
        return schema

    def _seed_schema(self) -> None:
        """Dynamic mode, once per sink, before the first probe/flush: read the pin back from
        the newest valid existing part, so a resumed run keeps the on-disk types. When
        `existing_ids()` has not already validated the part listing, validate the candidate
        part's ID projection on the same open handle so malformed parts never poison the pin."""
        self._seeded = True
        validate_ids = self._parts is None
        try:
            parts = self._parts if self._parts is not None else _list_parts(self.fs, self.root)
        except Exception as e:
            log.warning(f"could not list existing parts, starting unpinned: {e}")
            return

        def _read_seed(f) -> pa.Schema:
            pf = pq.ParquetFile(f, pre_buffer=False)
            schema = self._validate_seed_schema(pf.schema_arrow.remove_metadata())
            if validate_ids:
                _read_done_and_errors_from_pf(pf, manifest=False, errors_only=True)
            return schema

        for path in reversed(parts):  # newest first; a crash-truncated or malformed part is skipped
            schema = self._read_parquet(path, _read_seed)
            if schema is not None:
                self._pin(schema)
                return
            log.warning(f"could not read the schema of {path}, trying an older part")
        if parts:
            log.warning("no existing part has a readable schema, starting unpinned")

    def _effective_pinned(self) -> dict[str, pa.DataType]:
        """Active column pins, including an already-serialized `_pending` flush's schema so rows
        probed after a failed flush cannot widen types frozen into `_pending`'s Parquet bytes."""
        if self._pending is not None and self._pending.pinned_schema is not None:
            return {f.name: f.type for f in self._pending.pinned_schema if not is_untyped(f.type)}
        return self._pinned

    def _conform_type(
        self, name: str, value_type: pa.DataType, pinned: dict[str, pa.DataType] | None = None
    ) -> pa.DataType | None:
        """The type that values of type `value_type` in column `name` are cast to before they are
        stored; None when `value_type` already is the pinned type."""
        pinned_type = (self._pinned if pinned is None else pinned)[name]
        if value_type == pinned_type:
            return None
        check_storable(name, value_type)
        key = (value_type, pinned_type)
        if key not in self._fits:
            self._fits[key] = fit(value_type, pinned_type)
        stored_type = self._fits[key]
        if stored_type is None:
            hint = (
                (
                    "; a nested field's type is fixed by its first typed value: declare it with "
                    "schema=, or store this object as a JSON string"
                )
                if is_nested(pinned_type)
                else ""
            )
            raise TypeError(f"{name}: {value_type} does not fit the pinned type {pinned_type}{hint}")
        return stored_type

    def _conform(self, table: pa.Table) -> pa.Table:
        """Cast the columns the table shares with the pin to the types they are stored as;
        raise TypeError/ValueError when a column does not fit its pin (or the cast refuses,
        e.g. an int64 beyond 2**53 into a double column). The pin is not changed."""
        for i, field in enumerate(table.schema):
            if field.name in self._pinned:
                stored_type = self._conform_type(field.name, field.type)
                if stored_type is not None:
                    stored = table.column(i).cast(stored_type)
                    table = table.set_column(i, pa.field(field.name, stored_type), stored)
            else:
                check_storable(field.name, field.type)
        return table

    def probe(self, record: dict) -> None:
        """Raise (TypeError/ValueError/OverflowError) if this record cannot serialize into
        THIS sink's schema — drain turns that into a durable error record before buffering,
        with the row's tokens still counted. probe is the early check that keeps stats exact.
        Without a declared schema, flush() is the guarantee: a row it cannot store becomes an
        error record there too. With one, flush() raises for a row that was appended without
        this check."""
        _, err = _validate_record_keys(record)
        if err is not None:
            return
        payload = _success_payload(record)
        try:
            if self._declared is None:
                if not self._seeded:
                    self._seed_schema()
                stored = self._stored_types(pa.array([payload]))  # one serialisation
                self._widen_buffer(stored)
                self._probe_cache = (record, stored)  # append() reuses the types without re-serialising
                return
            outside = outside_declared(payload, self._declared)
            if outside:
                raise ValueError(
                    f"fields outside the declared schema: {outside}; declare them or omit them from parse()"
                )
            probed = pa.Table.from_pylist(
                [{n: payload.get(n) for n in self._declared.names}], schema=self._declared
            )
            if self._has_non_nullable:
                check_non_nullable(probed)
            check_python_materializable(probed)
        except (pa.ArrowException, NotImplementedError) as e:
            raise ValueError(str(e)) from e

    def _stored_types(self, row: pa.StructArray) -> pa.Schema:
        """The types one row (`row`, a struct array of length 1) is stored as, as flush would
        conform it. Only reads the pin, so a rejected row leaves no trace on it."""
        pinned = self._effective_pinned()
        fields = []
        for i, field in enumerate(row.type):
            if field.name in pinned and not pa.types.is_null(field.type):
                stored_type = self._conform_type(field.name, field.type, pinned)
                if stored_type is not None:
                    casted = row.field(i).cast(stored_type)
                    check_temporal_array(field.name, casted)
                    fields.append(pa.field(field.name, stored_type))
                    continue
            check_storable(field.name, field.type)
            check_temporal_array(field.name, row.field(i))
            typed = without_untyped(field.type)
            if typed is not None:
                fields.append(pa.field(field.name, typed))
        return pa.schema(fields)

    def _widen_buffer(self, stored: pa.Schema) -> pa.Schema:
        """The buffer's types widened by one more row's; raises (ArrowTypeError) on a clash."""
        if self._buf_schema is None:
            return stored
        return pa.unify_schemas([self._buf_schema, stored], promote_options="permissive")

    def _recompute_buf_schema(self) -> None:
        """Recompute `_buf_schema` from surviving success rows in `_buf` (dynamic mode)."""
        if self._declared is not None:
            self._buf_schema = None
            return
        buf_schema: pa.Schema | None = None
        for rec in self._buf:
            if rec.get("error") is not None:
                continue
            try:
                stored = self._stored_types(pa.array([rec]))
                buf_schema = (
                    stored
                    if buf_schema is None
                    else pa.unify_schemas([buf_schema, stored], promote_options="permissive")
                )
            except UNSTORABLE:
                pass
        self._buf_schema = buf_schema

    def append(self, record: dict) -> None:
        id_, err = _validate_record_keys(record)
        cached = self._probe_cache
        self._probe_cache = None
        if err is not None:
            stored_rec: dict[str, Any] = {"id": id_, "error": cap_error(err)}
        else:
            stored_rec = _success_payload(record)
            if self._declared is None:
                try:
                    stored = (
                        cached[1]
                        if cached and cached[0] is record
                        else self._stored_types(pa.array([stored_rec]))
                    )
                    self._buf_schema = self._widen_buffer(stored)
                except UNSTORABLE:
                    pass  # direct append of a row that does not fit: flush demotes it to error sidecar
        est = _safe_estimate_bytes(stored_rec) if self.flush_bytes is not None else 0
        now = time.monotonic()
        if not self._buf:
            self._buf_since = now
        elif (
            self._pending is not None
            and self._extra_since is None
            and len(self._buf) == self._pending.row_count
        ):
            self._extra_since = now
        self._buf.append(stored_rec)
        self._buf_bytes += est
        if self._flush_due():
            self.flush()

    def buffered_since(self) -> float | None:
        """Monotonic time of the oldest buffered row, or None when the buffer is empty."""
        return self._buf_since

    def _flush_due(self) -> bool:
        """Enough rows buffered, enough estimated bytes buffered, or the oldest buffered row
        older than the flush interval (`flush_interval_s <= 0` disables age-based flushing)."""
        if len(self._buf) >= self.flush_every:
            return True
        if self.flush_bytes is not None and self._buf_bytes >= self.flush_bytes:
            return True
        if self.flush_interval_s <= 0 or self._buf_since is None:
            return False
        return time.monotonic() - self._buf_since >= self.flush_interval_s

    def flush(self) -> None:
        while self._pending is not None or self._buf:
            if self._pending is None:
                self._pending = self._prepare_flush()
                self._buf_schema = None
                self._probe_cache = None
            self._write_pending(self._pending)
            self._commit_pending()

    def _prepare_flush(self) -> _PendingFlush:
        """Partition `_buf` before Arrow construction, salvage only candidate successes, and
        materialize an immutable `_PendingFlush` with stable filenames."""
        success_indices: list[int] = []
        successes: list[dict[str, Any]] = []
        errors_by_idx: list[tuple[int, str, str]] = []
        for idx, rec in enumerate(self._buf):
            err = rec.get("error")
            if err is not None:
                errors_by_idx.append((idx, rec["id"], cap_error(err)))
            else:
                success_indices.append(idx)
                successes.append(rec)

        table: pa.Table | None = None
        pinned_schema: pa.Schema | None = None
        if successes:
            if self._declared is not None:
                extra: set[str] = set()
                for r in successes:
                    extra.update(outside_declared(r, self._declared))
                if extra:
                    raise ValueError(
                        f"fields outside the declared schema: {sorted(extra)}; declare them or omit them"
                    )
                table = pa.Table.from_pylist(
                    [{n: r.get(n) for n in self._declared.names} for r in successes],
                    schema=self._declared,
                )
                if self._has_non_nullable:
                    check_non_nullable(table)
                check_python_materializable(table)
            else:
                if not self._seeded:
                    self._seed_schema()
                try:
                    table = self._conform(self._batch(successes))
                    check_python_materializable(table)
                except UNSTORABLE:
                    table, demoted = self._salvage(successes, success_indices)
                    if demoted:
                        for buf_idx, rid, err_msg in demoted:
                            self._buf[buf_idx] = {"id": rid, "error": err_msg}
                            errors_by_idx.append((buf_idx, rid, err_msg))
                        self.rows_demoted += len(demoted)
                        if self.flush_bytes is not None:
                            self._buf_bytes = sum(_safe_estimate_bytes(r) for r in self._buf)
                        log.warning(
                            f"{len(demoted)} of {len(successes)} rows do not fit the pinned schema: "
                            "written to error sidecar"
                        )
                if table is not None:
                    table = self._drop_untyped(table)
                    # compute the next pin without mutating self._schema yet: a failed write must
                    # not leave unlanded columns pinned on the sink
                    schema = without_untyped_schema(
                        table.schema
                        if self._schema is None
                        else pa.unify_schemas([self._schema, table.schema]),
                        force_nullable=True,
                    )
                    # every part carries the FULL pinned schema — absent or all-null columns become
                    # typed all-null arrays (#12)
                    for f in schema:
                        if f.name not in table.schema.names:
                            table = table.append_column(f, pa.nulls(len(table), type=f.type))
                    table = cast_columns(table.select(schema.names), schema).cast(schema)
                    validate_parquet_schema(table.schema, exc_type=ValueError)
                    check_python_materializable(table)
                    pinned_schema = schema

        ms = int(time.time() * 1000)
        seq = self._seq
        self._seq += 1
        uid = uuid.uuid4().hex[:8]

        part_name: str | None = None
        part_bytes: bytes | None = None
        manifest_name: str | None = None
        manifest_bytes: bytes | None = None
        if table is not None and len(table) > 0:
            if "error" in table.column_names or table.column_names.count("id") != 1:
                raise ValueError(f"invalid success table columns: {table.column_names}")
            part_name = f"part-{ms}-{seq:06d}-{uid}.parquet"
            part_bytes = _parquet_bytes(table)
            manifest_name = f"ids-{part_name}"
            manifest_bytes = _parquet_bytes(table.select(["id"]).replace_schema_metadata())

        errors_by_idx.sort(key=lambda item: item[0])
        errors = [(rid, err_msg) for _, rid, err_msg in errors_by_idx]
        error_chunks = _encode_error_chunks(errors, ms, seq, uid) if errors else []
        label = part_name or (error_chunks[0].name if error_chunks else f"flush-{seq:06d}")
        return _PendingFlush(
            row_count=len(self._buf),
            part_name=part_name,
            part_bytes=part_bytes,
            manifest_name=manifest_name,
            manifest_bytes=manifest_bytes,
            error_chunks=error_chunks,
            pinned_schema=pinned_schema,
            label=label,
        )

    def _commit_pending(self) -> None:
        """Advance sink state once all authoritative components of `_pending` are durable."""
        pending = self._pending
        assert pending is not None
        if pending.pinned_schema is not None:
            self._pin(pending.pinned_schema)
        self.rows_written += pending.row_count
        del self._buf[: pending.row_count]
        self._pending = None
        self._probe_cache = None
        if not self._buf:
            self._buf_bytes = 0
            self._buf_since = None
            self._extra_since = None
            self._buf_schema = None
        else:
            self._buf_since = self._extra_since if self._extra_since is not None else time.monotonic()
            self._extra_since = None
            self._buf_bytes = (
                sum(_safe_estimate_bytes(r) for r in self._buf) if self.flush_bytes is not None else 0
            )
            self._recompute_buf_schema()

    def _write_pending(self, pending: _PendingFlush) -> None:
        """Publish all remaining components of `pending` under their stable keys."""
        target = self._hf_target()
        if target is not None:
            self._write_hf_flush(target, pending)
            return
        try:
            if pending.part_name is not None and not pending.part_written:
                assert pending.part_bytes is not None
                self._write(f"{self.root}/{pending.part_name}", pending.part_bytes)
                pending.part_written = True
            if any(not chunk.written for chunk in pending.error_chunks):
                self.fs.makedirs(f"{self.root}/{ERRORS_DIR}", exist_ok=True)
                for chunk in pending.error_chunks:
                    if not chunk.written:
                        # Error files are authoritative: never downgrade write failures to warnings.
                        self._write(f"{self.root}/{ERRORS_DIR}/{chunk.name}", chunk.data)
                        chunk.written = True
            if pending.manifest_name is not None and not pending.manifest_written:
                assert pending.manifest_bytes is not None
                try:  # manifest last: a crash before it leaves an uncovered part -> scanned on resume
                    self.fs.makedirs(f"{self.root}/{MANIFEST_DIR}", exist_ok=True)
                    self._write(f"{self.root}/{MANIFEST_DIR}/{pending.manifest_name}", pending.manifest_bytes)
                    pending.manifest_written = True
                except Exception as e:
                    log.warning(f"manifest write failed (non-fatal, part covered by scan fallback): {e}")
        finally:
            if self._hf_fs:
                try:
                    self._invalidate_hf_cache(pending)
                except Exception as inv_err:
                    log.warning(f"cache invalidation after flush failed (non-fatal): {inv_err}")

    def _hf_target(self) -> tuple[str, str, str] | None:
        """`(kind, repo_id, prefix)` for a real HfFileSystem bucket or dataset root, else None.
        Explicit `@revision` paths fall back to the generic fsspec writer."""
        if not self._hf_fs:
            return None
        parts = self.root.strip("/").split("/")
        if len(parts) < 3 or parts[0] not in ("buckets", "datasets") or not parts[1] or not parts[2]:
            return None
        if "@" in parts[1] or "@" in parts[2]:
            return None
        return parts[0], f"{parts[1]}/{parts[2]}", "/".join(parts[3:])

    def _invalidate_hf_cache(self, pending: _PendingFlush) -> None:
        """Drop cached directory listings for this output's part, manifest, and error paths via
        the public fsspec API without clearing unrelated Hub inputs on the shared HfFileSystem."""
        paths: list[str] = []
        if pending.manifest_name is not None:
            paths.append(f"{self.root}/{MANIFEST_DIR}/{pending.manifest_name}")
        elif pending.part_name is not None:
            paths.append(f"{self.root}/{pending.part_name}")
        for chunk in pending.error_chunks:
            paths.append(f"{self.root}/{ERRORS_DIR}/{chunk.name}")
        for path in paths:
            try:
                self.fs.invalidate_cache(path)
            except Exception:
                self.fs.invalidate_cache()
                return

    def _write_hf_flush(
        self, target: tuple[str, str, str], pending: _PendingFlush, attempts: int = 4
    ) -> None:
        """Land part + manifest + error chunks in one Hub call: `batch_bucket_files` for buckets
        and `create_commit` for dataset repos (one commit instead of many)."""
        from huggingface_hub import CommitOperationAdd, HfApi

        kind, repo_id, prefix = target
        api = HfApi()

        def _repo_key(rel: str) -> str:
            return f"{prefix}/{rel}" if prefix else rel

        items: list[tuple[str | Path | bytes, str]] = []
        man_keys: list[str] = []
        err_keys: list[str] = []
        part_keys: list[str] = []
        if pending.part_name is not None and not pending.part_written:
            assert pending.part_bytes is not None
            part_key = _repo_key(pending.part_name)
            items.append((pending.part_bytes, part_key))
            part_keys.append(part_key)
        if pending.manifest_name is not None and not pending.manifest_written:
            assert pending.manifest_bytes is not None
            man_key = _repo_key(f"{MANIFEST_DIR}/{pending.manifest_name}")
            items.append((pending.manifest_bytes, man_key))
            man_keys.append(man_key)
        for chunk in pending.error_chunks:
            if not chunk.written:
                err_key = _repo_key(f"{ERRORS_DIR}/{chunk.name}")
                items.append((chunk.data, err_key))
                err_keys.append(err_key)
        delete_keys = [*man_keys, *err_keys, *part_keys]

        if not items:
            try:
                self._invalidate_hf_cache(pending)
            except Exception as inv_err:
                log.warning(f"cache invalidation after acknowledged flush failed (non-fatal): {inv_err}")
            return

        if kind == "buckets":
            uploaded = False
            try:
                for i in range(attempts):
                    if i:
                        time.sleep(2 ** (i - 1))
                    try:
                        api.batch_bucket_files(repo_id, add=items)
                        uploaded = True
                        break
                    except Exception as e:
                        if _is_non_retryable_write_error(e) or i + 1 == attempts:
                            raise
                        log.warning(
                            f"write failed, retrying ({i + 1}/{attempts - 1}): "
                            f"{self.root}/{pending.label}: {e}"
                        )
            except BaseException:
                # batch_bucket_files is non-transactional: clean up only when the upload did NOT
                # succeed, and reset acknowledgement flags so a subsequent retry uploads all keys.
                if not uploaded:
                    pending.part_written = False
                    pending.manifest_written = False
                    for chunk in pending.error_chunks:
                        chunk.written = False
                    try:
                        api.batch_bucket_files(repo_id, delete=delete_keys)
                    except Exception as cleanup_err:
                        log.warning(
                            f"cleanup of {delete_keys[0]} after failed flush also failed: {cleanup_err}"
                        )
                try:
                    self._invalidate_hf_cache(pending)
                except Exception as inv_err:
                    log.warning(f"cache invalidation after failed flush also failed: {inv_err}")
                raise
            # Upload succeeded and is durable: acknowledge first, then invalidate cache best-effort.
            pending.part_written = pending.part_name is not None
            pending.manifest_written = pending.manifest_name is not None
            for chunk in pending.error_chunks:
                chunk.written = True
            try:
                self._invalidate_hf_cache(pending)
            except Exception as inv_err:
                log.warning(f"cache invalidation after bucket flush failed (non-fatal): {inv_err}")
            return

        committed = False
        ops: list[Any] = []
        try:
            for i in range(attempts):
                if i:
                    time.sleep(2 ** (i - 1))
                try:
                    # fresh CommitOperationAdd objects per attempt: huggingface_hub mutates internal
                    # upload-state fields on them during create_commit()
                    ops = [
                        CommitOperationAdd(path_in_repo=key, path_or_fileobj=payload)
                        for payload, key in items
                    ]
                    api.create_commit(
                        repo_id=repo_id,
                        repo_type="dataset",
                        operations=ops,
                        commit_message=f"saturate: flush {pending.label}",
                    )
                    committed = True
                    break
                except Exception as e:
                    if _is_non_retryable_write_error(e) or i + 1 == attempts:
                        raise
                    log.warning(
                        f"write failed, retrying ({i + 1}/{attempts - 1}): {self.root}/{pending.label}: {e}"
                    )
        except BaseException:
            if not committed:
                try:
                    self._invalidate_hf_cache(pending)
                except Exception as inv_err:
                    log.warning(f"cache invalidation after failed flush also failed: {inv_err}")
            raise
        # huggingface_hub silently skips CommitOperationAdd entries matched by repo .gitignore
        # while still returning normally from create_commit(), and CommitOperationAdd normalizes
        # path_in_repo (e.g. stripping leading "./"), so associate each op's ignore flag back to
        # the original unnormalized `items` key rather than comparing op.path_in_repo directly.
        ignored_keys = {
            key
            for (_payload, key), op in zip(items, ops, strict=True)
            if getattr(op, "_should_ignore", False)
        }
        if pending.part_name is not None and not pending.part_written:
            if _repo_key(pending.part_name) not in ignored_keys:
                pending.part_written = True
        if pending.manifest_name is not None and not pending.manifest_written:
            man_key = _repo_key(f"{MANIFEST_DIR}/{pending.manifest_name}")
            if man_key not in ignored_keys:
                pending.manifest_written = True
            else:
                log.warning(
                    f"manifest {man_key!r} was ignored by {repo_id}'s .gitignore; "
                    "resuming will fall back to scanning parts"
                )
        for chunk in pending.error_chunks:
            if not chunk.written:
                if _repo_key(f"{ERRORS_DIR}/{chunk.name}") not in ignored_keys:
                    chunk.written = True
        try:
            self._invalidate_hf_cache(pending)
        except Exception as inv_err:
            log.warning(f"cache invalidation after dataset flush failed (non-fatal): {inv_err}")
        ignored_authoritative = [k for k in (*part_keys, *err_keys) if k in ignored_keys]
        if ignored_authoritative:
            raise RuntimeError(
                f"dataset repo {repo_id!r} ignored authoritative saturate output file(s) via "
                f".gitignore: {ignored_authoritative}; update .gitignore or write to a fresh repo/bucket"
            )

    @staticmethod
    def _write_all(handle: Any, data: bytes) -> None:
        """Write every byte of `data` to `handle`, looping on partial writes and raising OSError
        if the handle makes no progress or reports an invalid byte count (including None)."""
        written = 0
        total = len(data)
        while written < total:
            chunk = data if written == 0 else data[written:]
            n = handle.write(chunk)
            if isinstance(n, bool) or not isinstance(n, int) or n <= 0 or n > total - written:
                raise OSError(f"short write: wrote {n!r} bytes with {total - written} remaining")
            written += n

    def _write(self, path: str, data: bytes, attempts: int = 4) -> None:
        """Write one file atomically (local temp + os.replace) or directly (remote object stores).
        Transient I/O errors are retried under the SAME key; deterministic errors (ENOSPC, 413,
        permission denied) fail fast."""
        for i in range(attempts):
            try:
                if self._local:  # a kill mid-write must not leave a truncated file under its real name
                    parent, base = os.path.split(path)
                    tmp_name = f".{base}.{uuid.uuid4().hex[:8]}.tmp"
                    tmp = f"{parent}/{tmp_name}" if parent else tmp_name
                    try:
                        with self.fs.open(tmp, "wb") as f:
                            self._write_all(f, data)
                        os.replace(tmp, path)
                    finally:
                        if self.fs.exists(tmp):
                            self.fs.rm(tmp)
                else:  # remote object stores publish a file only when it is closed
                    with self.fs.open(path, "wb") as f:
                        self._write_all(f, data)
                return
            except BaseException as e:
                if not self._local:
                    try:
                        self.fs.rm(path)
                    except Exception:
                        pass
                if not isinstance(e, Exception) or _is_non_retryable_write_error(e) or i + 1 == attempts:
                    raise
                log.warning(f"write failed, retrying ({i + 1}/{attempts - 1}): {path}: {e}")
                time.sleep(2**i)

    def _drop_untyped(self, table: pa.Table) -> pa.Table:
        """`table` with its untyped columns and untyped nested fields removed: a user column
        with no pinned type whose values are all null (or empty lists) is dropped, and struct
        fields only ever seen as None are cast out of their column (`without_untyped`)."""
        for field in list(table.schema):
            typed = without_untyped(field.type)
            if typed is None:
                if field.name not in self._pinned:  # a pinned column is materialized by the caller
                    table = table.drop_columns([field.name])
            elif typed != field.type:
                i = table.schema.get_field_index(field.name)
                table = table.set_column(i, pa.field(field.name, typed), table.column(i).cast(typed))
        return table

    @staticmethod
    def _batch(rows: list[dict]) -> pa.Table:
        seen = dict.fromkeys(k for r in rows for k in r)  # union in first-seen order; id first
        keys = ["id", *(k for k in seen if k != "id")] if "id" in seen else list(seen)
        return pa.Table.from_pylist([{k: r.get(k) for k in keys} for r in rows])

    def _salvage(
        self, successes: list[dict[str, Any]], buf_indices: list[int]
    ) -> tuple[pa.Table | None, list[tuple[int, str, str]]]:
        """Per-row fallback over candidate successes only when the batch does not build or conform
        as a whole. Demoted rows are returned separately for the error sidecar and never enter
        Arrow; if every candidate row is demoted, returns `(None, demoted)`."""
        running = self._schema
        conformed: list[pa.Table | None] = []
        demoted: list[tuple[int, str, str]] = []
        for rec, buf_idx in zip(successes, buf_indices, strict=True):
            try:
                t = self._drop_untyped(self._conform(pa.Table.from_pylist([rec])))
                check_python_materializable(t)
                running = (
                    t.schema
                    if running is None
                    else pa.unify_schemas([running, t.schema], promote_options="permissive")
                )
            except UNSTORABLE as e:
                demoted.append((buf_idx, rec["id"], cap_error(f"parse output not storable: {e}")))
                t = None
            conformed.append(t)
        tables, cast_demoted = self._cast_to_shared_types(conformed, successes, buf_indices)
        demoted.extend(cast_demoted)
        surviving = [t for t in tables if t is not None]
        if not surviving:
            return None, demoted
        return pa.concat_tables(surviving, promote_options="permissive"), demoted

    def _cast_to_shared_types(
        self,
        conformed: list[pa.Table | None],
        successes: list[dict[str, Any]],
        buf_indices: list[int],
    ) -> tuple[list[pa.Table | None], list[tuple[int, str, str]]]:
        """Cast surviving candidate rows to the types they share, re-computing shared types after
        each value-level demotion so a demoted row never shapes the part or pin."""
        kept = list(conformed)
        demoted: list[tuple[int, str, str]] = []
        while True:
            schemas = [t.schema for t in kept if t is not None]
            if not schemas:
                return kept, demoted
            shared = pa.unify_schemas(schemas, promote_options="permissive")
            cast: list[pa.Table | None] = []
            dropped = False
            for i, t in enumerate(kept):
                if t is None:
                    cast.append(None)
                    continue
                try:
                    casted = cast_columns(t, shared)
                    check_python_materializable(casted)
                    cast.append(casted)
                except UNSTORABLE as e:
                    demoted.append(
                        (buf_indices[i], successes[i]["id"], cap_error(f"parse output not storable: {e}"))
                    )
                    kept[i] = None
                    dropped = True
                    break  # the shared types may change without this row: work them out again
            if not dropped:
                return cast, demoted

    def begin_run(self, shard: Shard) -> None:
        """A new run on this shard: refuses reuse while unpublished buffered/pending rows remain
        from an earlier failed flush (preventing duplicate admission after resume scan), and
        starts a fresh telemetry file."""
        if self._pending is not None or self._buf:
            raise RuntimeError(
                "cannot start a new run on a ParquetSink with unpublished buffered or pending rows "
                "from an earlier failed flush — call sink.flush() to resolve them, or use a fresh ParquetSink"
            )
        self._telemetry_names.pop(shard[0], None)

    def write_marker(self, shard: Shard) -> None:
        self.fs.makedirs(f"{self.root}/{COMPLETIONS_DIR}", exist_ok=True)
        with self.fs.open(f"{self.root}/{COMPLETIONS_DIR}/shard-{shard[0]}.done", "wb") as f:
            f.write(b"done")
        self._telemetry_names.pop(shard[0], None)  # the marker ends a run: the next one gets a new file

    def write_stats(self, shard: Shard, stats_json: str) -> None:
        """Console-facing run summary beside the marker (CONTRACT §5): exact
        final counts + shard geometry, so a storage-only reader never has to
        approximate from telemetry ticks or open parquet."""
        payload = json.loads(stats_json)
        payload["rank"], payload["world"] = shard[0], shard[1]
        self.fs.makedirs(f"{self.root}/{COMPLETIONS_DIR}", exist_ok=True)
        with self.fs.open(f"{self.root}/{COMPLETIONS_DIR}/stats-{shard[0]}.json", "wb") as f:
            f.write(json.dumps(payload).encode())

    def write_telemetry(self, shard: Shard, lines: list[str]) -> None:
        """One telemetry file per run and shard: the name is chosen on the first call and every
        later call rewrites the whole file from the full tick list, until write_marker() ends
        the run. Whole-file rewrite rather than append: object stores have no append, and a
        rewrite is one operation on every fsspec backend."""
        name = self._telemetry_names.get(shard[0])
        if name is None:
            name = f"telemetry-shard{shard[0]}-{int(time.time())}-{uuid.uuid4().hex[:6]}.jsonl"
            self._telemetry_names[shard[0]] = name
            self.fs.makedirs(f"{self.root}/{TELEMETRY_DIR}", exist_ok=True)
        with self.fs.open(f"{self.root}/{TELEMETRY_DIR}/{name}", "wb") as f:
            f.write("\n".join(lines).encode())


def as_sink(
    output: str | Path | Sink,
    flush_every: int | None = None,
    schema: pa.Schema | ArrowSchemaLike | None = None,
) -> Sink:
    """A string or Path is a ParquetSink (the CONTRACT); anything with
    existing_ids/append/flush passes through."""
    if isinstance(output, (str, Path)):
        return ParquetSink(str(output), flush_every, schema=schema)
    if schema is not None:  # a declared schema is never silently ignored
        raise ValueError("schema= applies to ParquetSink outputs; pass it to your sink directly")
    return output


if not TYPE_CHECKING:

    def __getattr__(name: str):
        """drain() lives in saturate.writer, next to the writer thread; it is importable from here too."""
        if name == "drain":
            from saturate.writer import drain

            return drain
        raise AttributeError(f"module 'saturate.sink' has no attribute {name!r}")


def _part_durability_reason(fs, root: str, part_path: str) -> str | None:
    """Called only when full reading/decoding of `part_path` failed with a decode error.
    Returns a reason string if resume considers `part_path` durable (a matching consistent
    current/legacy manifest is readable, or the part's own ID projection is readable), or None
    when the part is demonstrably corrupt and uncovered. Conflicting duplicate manifests fall
    through to the part projection check just like resume. Ambiguous I/O errors propagate."""
    part_name = part_path.rsplit("/", 1)[-1]
    readable_manifests: list[tuple[str, set[str], list[tuple[str, str]]]] = []
    for man_dir in (MANIFEST_DIR, OLD_MANIFEST_DIR):
        man_path = f"{root}/{man_dir}/ids-{part_name}"
        try:
            with fs.open(man_path, "rb") as mf:
                done, errs = _read_done_and_errors_from_file(mf, manifest=True)
            readable_manifests.append((man_path, done, errs))
        except FileNotFoundError:
            continue
        except _PARQUET_CORRUPT_ERRORS:
            continue
    if len(readable_manifests) == 1:
        return f"covered by readable manifest {readable_manifests[0][0]}"
    if len(readable_manifests) > 1:
        _, first_done, first_errs = readable_manifests[0]
        if all(d == first_done and e == first_errs for _, d, e in readable_manifests[1:]):
            return f"covered by readable manifest {readable_manifests[0][0]}"
    try:
        with fs.open(part_path, "rb") as pf:
            _read_id_error_from_file(pf, manifest=False)
        return "part id projection is readable by resume"
    except _PARQUET_CORRUPT_ERRORS:
        return None


def read_output(out_uri: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Read successful rows from a saturate output dir as `(id, row)` pairs.

    Reads 0.5+ success-only `part-*.parquet` files and legacy 0.4 inline-error parts alike
    (for legacy parts, `error IS NULL` wins and error-only IDs are skipped; last success in
    part-file order wins for each ID). Holds every successful `id -> record` in memory before
    yielding (~1M-row comfort).

    No-split-brain guarantee: demonstrably corrupt, uncovered parts are logged and skipped
    (matching resume), but any part that resume can establish as durable — via a readable
    matching manifest or readable ID projection — raises `RuntimeError` with the part path,
    PyArrow version, and cause instead of silently dropping rows. Ambiguous I/O failures also
    raise."""
    import fsspec

    fs, root = fsspec.url_to_fs(os.fspath(out_uri))
    try:
        parts = _list_parts(fs, root)
    except FileNotFoundError:
        return
    best: dict[str, dict[str, Any]] = {}
    for path in parts:
        try:
            with fs.open(path, "rb") as f:
                table = _read_table(f)
                has_error = _validate_part_table(table)
                rows = table.to_pylist()
            part_best: dict[str, dict[str, Any]] = {}
            for rec in rows:
                id_ = rec.get("id")
                if not isinstance(id_, str) or not id_:
                    raise pa.ArrowInvalid(f"invalid id value {id_!r}")
                if has_error and rec.get("error") is not None:
                    if not isinstance(rec["error"], str):
                        raise pa.ArrowInvalid(f"invalid error value {rec['error']!r}")
                    continue
                part_best[id_] = rec
            best.update(part_best)
        except _DECODE_ERRORS as exc:
            durable_reason = _part_durability_reason(fs, root, path)
            if durable_reason is not None:
                raise RuntimeError(
                    f"read_output: cannot decode durable part {path} ({durable_reason}; "
                    f"pyarrow {pa.__version__}): {exc}. Upgrade PyArrow or rewrite this part "
                    "so read_output() and resume agree."
                ) from exc
            log.warning(f"read_output: skipping unreadable {path}: {exc}")
            continue
    for id_, rec in best.items():
        yield id_, {k: v for k, v in rec.items() if k not in ("id", "error")}


_T = TypeVar("_T")
_U = TypeVar("_U")


def _parallel_map(
    items: list[_U], fn: Callable[[_U], _T], workers: int = 16
) -> Generator[tuple[_U, _T], None, None]:
    """Yield `(item, fn(item))` in input order with bounded in-flight submissions."""
    if not items:
        return
    if workers <= 1 or len(items) <= 1:
        for item in items:
            yield item, fn(item)
        return
    pool_size = min(workers, len(items))
    window = pool_size * 2
    it = iter(items)
    with ThreadPoolExecutor(pool_size) as ex:
        pending: deque[tuple[_U, Future[_T]]] = deque()
        for item in itertools.islice(it, window):
            pending.append((item, ex.submit(fn, item)))
        try:
            while pending:
                item, fut = pending.popleft()
                result = fut.result()
                for next_item in itertools.islice(it, 1):
                    pending.append((next_item, ex.submit(fn, next_item)))
                yield item, result
        finally:
            for _, fut in pending:
                fut.cancel()


def read_errors(out_uri: str | Path, *, unresolved_only: bool = True) -> Iterator[tuple[str, str]]:
    """Read failure diagnostics from a saturate output dir as `(id, error)` pairs.

    Reads both 0.5+ `__saturate/errors/err-*.jsonl` sidecars and legacy 0.4 inline error rows
    in `part-*.parquet` (manifest-first, bounded-concurrency streaming in chronological filename
    order, skipping 0.5+ parts whose `[id]` manifest confirms no inline errors).

    - `unresolved_only=True` (default): yields each failed ID that has no durable success once,
      with its latest diagnostic message (`set(dict(read_errors(out))) == existing_ids(out) -
      existing_ids(out, retry_errors=True)`).
    - `unresolved_only=False`: streams every historical failure attempt in chronological file
      order (and append order within each flush) with bounded memory, including IDs later healed
      by `retry_errors=True` and repeated failures for the same ID."""
    import fsspec

    fs, root = fsspec.url_to_fs(os.fspath(out_uri))
    try:
        parts = _list_parts(fs, root)
    except FileNotFoundError:
        return
    part_names = {p.rsplit("/", 1)[-1] for p in parts}
    by_part = _group_manifests_by_part(fs, root, part_names)
    error_files = _list_error_files(fs, root)

    sources: list[tuple[str, str]] = [
        *[("part", p) for p in parts],
        *[("err", p) for p in error_files],
    ]
    sources.sort(key=lambda item: _error_source_key(item[0], item[1]))

    def _load_source(item: tuple[str, str]) -> tuple[set[str], list[tuple[str, str]]] | None:
        kind, path = item
        if kind == "part":
            return _resolve_part_done_and_errors(
                fs,
                path,
                by_part.get(path.rsplit("/", 1)[-1], []),
                errors_only=not unresolved_only,
                log_prefix="read_errors",
            )
        recs = _read_file_with_retry(
            fs,
            path,
            lambda f: _parse_error_stream_records(f, path),
            (_CorruptErrorFile,),
            propagate_io=True,
            log_prefix="read_errors",
        )
        return None if recs is None else (set(), recs)

    if not unresolved_only:
        for _src, got in _parallel_map(sources, _load_source):
            if got is not None:
                yield from got[1]
        return

    succeeded: set[str] = set()
    latest: dict[str, str] = {}
    for _src, got in _parallel_map(sources, _load_source):
        if got is not None:
            done, errs = got
            succeeded |= done
            for id_, err in errs:
                latest[id_] = err
    for id_, err in latest.items():
        if id_ not in succeeded:
            yield id_, err
