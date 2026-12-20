"""Sinks: where the Done stream lands.

The resume contract is one invariant (CONTRACT §3): an id returned by
existing_ids() implies its record is durable; an id not returned implies
re-processing it is safe. Any object satisfying `existing_ids/append/flush`
(duck-typed) is a sink; markers and telemetry hooks are optional. A sink that offers
`write_telemetry(shard, lines)` receives the run's cumulative tick lines repeatedly
(periodically from a worker thread, once more at exit): implement it as a whole-file
rewrite, never an append, and keep it independent of the append/flush state.

ParquetSink — the full storage CONTRACT (parts + manifest sidecar + error rows
+ healing). FileSink lives in saturate.file_sink and is re-exported here for
compatibility.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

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
    check_python_materializable,
    check_storable,
    check_temporal_array,
    fit,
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
# load_dataset(out) and pq.read_table(out) see the parts alone (CONTRACT §1).
SIDECAR_DIR = "__saturate"
MANIFEST_DIR = f"{SIDECAR_DIR}/manifest"
OLD_MANIFEST_DIR = "_manifest"  # outputs written before 0.3: read on resume, never written
COMPLETIONS_DIR = f"{SIDECAR_DIR}/completions"
TELEMETRY_DIR = f"{SIDECAR_DIR}/telemetry"


LOCAL_FLUSH_INTERVAL_S = 10.0  # a local output's oldest buffered row is written within this
REMOTE_FLUSH_INTERVAL_S = 60.0  # a remote output's: each write there is a slow commit or upload
DEFAULT_FLUSH_BYTES = 128 * 1024 * 1024  # 128 MiB soft part-size threshold (not a process RAM bound)
_FLUSH_BYTES_SETTING = Setting("flush_bytes", whole=True, low=1, optional=True)
_ESTIMATE_MAX_NODES = 4096  # caps traversal work per record
_SEQ_BATCH = 256  # max sequence elements scanned per turn so wide lists cannot starve siblings
_SEQ_CONTAINER_BATCH = 32  # pause container sequences so nested dicts/structs score before siblings
_UNVISITED_SEQ_SAMPLES = 8  # probe points for sequences still unentered at traversal cap
_TAIL_PROBE_NODES = 32  # bounded one-level budget when probing a sampled tail container at cap


Shard = tuple[int, int]  # (rank, world): this run's shard of a fan-out


class ArrowSchemaLike(Protocol):
    """Any schema carrier exposing `.arrow_schema` (e.g. `datasets.Features`), duck-typed."""

    @property
    def arrow_schema(self) -> pa.Schema: ...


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
    missing = [name for name in ("id", "error") if name not in declared.names]
    if missing:
        raise ValueError(
            f"declared schema: missing {' and '.join(missing)}. Include id and error, e.g. "
            'pa.schema([("id", pa.string()), ("error", pa.string()), ("label", pa.string())]). '
            "parse() returns only your fields; saturate supplies id and error."
        )
    id_type = declared.field("id").type
    if id_type != pa.string():
        raise ValueError(f"declared schema: id must be string (pa.string()), got {id_type}")
    error = declared.field("error")
    if error.type != pa.string() or not error.nullable:
        raise ValueError(
            f"declared schema: error must be nullable string, got {error}. "
            'Use pa.field("error", pa.string()).'
        )
    bad = [f.name for f in declared if f.name != "id" and not f.nullable]
    if bad:
        raise ValueError(
            f"declared schema: error rows leave these fields null: {bad}. "
            "Use nullable=True (the default in pa.field(name, type))."
        )
    validate_parquet_schema(declared, exc_type=ValueError, prefix="declared schema: ")
    # Preflight error-row construction: catches extension/tensor schemas PyArrow cannot even
    # materialize from_pylist for a null-payload error row (e.g. nested/permuted FixedShapeTensor).
    try:
        pa.Table.from_pylist(
            [{n: ("" if n == "id" else "x" if n == "error" else None) for n in declared.names}],
            schema=declared,
        )
    except (pa.ArrowException, NotImplementedError, TypeError, ValueError) as e:
        raise ValueError(f"declared schema: cannot construct an error row for this schema: {e}") from e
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


def _list_parts(fs, root: str) -> list[str]:
    """The data parts of an output dir, in write order (the CONTRACT part-name pattern)."""
    return sorted(fs.glob(f"{root}/part-*.parquet"))


# what a value that cannot be stored raises: Python's conversion errors, and Arrow's own (an
# ArrowNotImplementedError, e.g. for a uuid.UUID, is a RuntimeError, not a TypeError)
UNSTORABLE = (TypeError, ValueError, OverflowError, pa.ArrowException)


def error_row(id_, exc: BaseException) -> dict:
    """The record a row that cannot be stored leaves behind (CONTRACT §4)."""
    return {"id": str(id_), "error": f"parse output not storable: {exc}"}


class ParquetSink:
    """Append Parquet parts and resume manifests to a local directory or fsspec URI.

    This is pump()'s default sink for paths and URIs. By default, types are fixed as
    fields appear. A declared `schema` accepts a `pyarrow.Schema` or any object exposing
    `.arrow_schema` (such as `datasets.Features`, preserving Arrow metadata), and must
    include string `id` and `error` columns; only `id` may be non-nullable (see pump() for
    an example). Construction validates top-level nullability, nested struct field uniqueness,
    and Parquet/PyArrow read-back compatibility (e.g. fixed-size lists require positive length,
    PyArrow >=26, and nullable fields inside nullable containers); remaining nested non-null
    value constraints surface at probe/flush time. Flushes are triggered inside `append()` by
    `flush_every` rows (default 1000), `flush_bytes` estimated buffered payload bytes (default
    128 MiB, a soft per-part threshold checked after each append, not a process RAM bound;
    `None` disables), or the oldest buffered row reaching `flush_interval_s` (`None` uses the
    local/remote default interval of 10 s / 60 s; `0` disables the writer's quiet-stream timer
    while `_flush_due()` flushes on every append). The writer also enforces the age trigger with
    no new arrivals.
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
        # a flush writes a part and its manifest (one batch upload on hf://buckets, one commit on
        # hf://datasets, two files elsewhere), and 10-row local flushes capped a fast run
        # (embeddings) at ~1,100 rows/s. Outputs flush by rows (1000), buffered bytes (128 MiB
        # soft part cap), or age (10 s locally, 60 s remotely, where every write is slow); all
        # three are checked inside append(), counted from the oldest buffered row whether or not
        # rows keep arriving (the writer also flushes a quiet buffer on the same clock): a crash
        # loses at most the sink's unflushed buffer (plus any rows still queued in the
        # writer/pipeline), which a resume re-requests.
        self.flush_every = flush_every if flush_every is not None else 1000
        self.flush_bytes: int | None = checked_bytes
        self.flush_interval_s = (
            flush_interval_s
            if flush_interval_s is not None
            else (LOCAL_FLUSH_INTERVAL_S if local else REMOTE_FLUSH_INTERVAL_S)
        )
        self.read_workers = read_workers  # resume read concurrency; 1 = sequential
        self.error_only_ids: set[str] = set()
        self._buf: list[dict[str, Any]] = []
        self._buf_bytes: int = 0
        self._buf_since: float | None = None  # monotonic time of the oldest buffered row
        self._declared: pa.Schema | None = declared
        # dynamic mode: pinned at first sight, extended by new columns and new nested fields
        self._schema: pa.Schema | None = None
        self._pinned: dict[str, pa.DataType] = {}  # name -> pinned type (empty until pinned)
        self._fits: dict[tuple[str, pa.DataType], pa.DataType | None] = {}  # (column, value type) -> fit()
        if declared is not None:
            self._pin(declared)
        self._seeded = declared is not None  # dynamic mode reads its pin back from existing parts
        self.rows_demoted = 0  # rows flush turned into error rows (type conflicts, cumulative)
        self._seq = 0  # per-sink flush counter: sorted(part names) == write order on ms collisions
        self._telemetry_names: dict[int, str] = {}  # shard rank -> this run's telemetry file
        self._buf_schema: pa.Schema | None = None  # types of the rows buffered so far (dynamic mode)
        self._parts: list[str] | None = None  # part listing from existing_ids(), reused by the seed
        self._probe_cache: tuple[dict, pa.Schema] | None = None  # the record probe() last typed
        # periodic telemetry cadence in controller ticks (~2 s each): about a minute locally;
        # on a remote store every rewrite is a commit, so about five minutes there
        self.telemetry_every_ticks = 30 if local else 150
        self.rows_written = 0
        # hf:// outputs: ensure the dataset repo / bucket exists (private) at
        # construction — a fresh output path must not crash existing_ids()
        # (live failure: RepositoryNotFoundError on a never-created repo). A
        # typo'd path becomes an empty private repo instead of a hard crash;
        # exist_ok makes re-runs no-ops. Failure here is logged, not fatal —
        # the later glob raises with the real story if the repo truly can't exist.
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

    def _read_parquet(self, path: str, reader, attempts: int = 3):
        """`reader(file)` on an opened path, or None if the file is unreadable. A remote read can
        fail transiently (a 429 under concurrent reads, a reset), and an unreadable file re-pays a
        whole flush, so I/O errors are retried; bytes that are not parquet (crash-truncated) are
        not."""
        for i in range(attempts):
            try:
                with self.fs.open(path, "rb") as f:
                    return reader(f)
            except pa.ArrowException as e:
                log.warning(f"skipping unreadable {path}: {e}")
                return None
            except Exception as e:
                if i + 1 < attempts:
                    time.sleep(0.5 * 2**i)
                else:
                    log.warning(f"skipping unreadable {path}: {e}")
        return None

    def _read_id_error(self, path: str) -> tuple[set[str], set[str]] | None:
        """(done ids, failed ids) of one manifest or part; None if the file is unreadable."""
        t = self._read_parquet(path, lambda f: _read_table(f, columns=["id", "error"]))
        if t is None:
            return None
        done: set[str] = set()
        failed: set[str] = set()
        for id_, err in zip(t["id"].to_pylist(), t["error"].to_pylist(), strict=True):
            (failed if err is not None else done).add(id_)
        return done, failed

    def _read_many(self, paths: list[str]) -> dict[str, tuple[set[str], set[str]]]:
        """{path: (done, failed)} for every readable file, in path order. Remote resume is
        bound by per-file round-trips, not parsing, so the files are read on a thread pool;
        fsspec is synchronous."""
        if self.read_workers <= 1 or len(paths) <= 1:
            got = [self._read_id_error(p) for p in paths]
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(min(self.read_workers, len(paths))) as ex:
                got = list(ex.map(self._read_id_error, paths))
        return {p: g for p, g in zip(paths, got, strict=True) if g is not None}

    def existing_ids(self, retry_errors: bool = False) -> set[str]:
        """Manifest-first, exact: any part lacking its manifest sidecar is
        scanned individually (kill-safe), and any manifest whose part is absent
        is ignored so an orphan sidecar can never hide missing rows.
        Returns all recorded ids, or just successful ids with `retry_errors=True`.
        Either way, `error_only_ids` holds the ids with errors but no success."""
        try:
            self._parts = _list_parts(self.fs, self.root)  # one listing serves the seed too
            manifests = sorted(
                self.fs.glob(f"{self.root}/{MANIFEST_DIR}/ids-*.parquet")
                + self.fs.glob(f"{self.root}/{OLD_MANIFEST_DIR}/ids-*.parquet")
            )
        except FileNotFoundError:  # an output that does not exist yet (a repo never created)
            self.error_only_ids = set()
            return set()
        part_names = {p.rsplit("/", 1)[-1] for p in self._parts}
        orphan = [m for m in manifests if m.rsplit("/", 1)[-1][4:] not in part_names]
        if orphan:
            log.warning(f"resume: ignoring {len(orphan)} orphan manifest(s) with no matching part")
            manifests = [m for m in manifests if m.rsplit("/", 1)[-1][4:] in part_names]
        if len(manifests) > 1000:
            log.info(
                f"resume: reading {len(manifests)} manifest files "
                "(fewer, larger parts: a larger flush_every, flush_bytes, or flush_interval_s on ParquetSink)"
            )
        read = self._read_many(manifests)
        covered = {path.rsplit("/", 1)[-1][4:] for path in read}
        read.update(self._read_many([p for p in self._parts if p.rsplit("/", 1)[-1] not in covered]))
        done: set[str] = set()
        failed: set[str] = set()
        for d, f in read.values():
            done |= d
            failed |= f
        if self._declared is None and not self._seeded:
            self._seed_schema()  # now, before any request is in flight, not at the first probe
        self.error_only_ids = failed - done  # skipped unless retry_errors: resume says how many
        return done if retry_errors else done | failed

    def _pin(self, schema: pa.Schema) -> pa.Schema:
        """Pins the typed part of `schema` (`without_untyped`): an untyped column or nested field
        never pins, so its first typed value is free to set it."""
        if self._declared is None:
            schema = without_untyped_schema(schema)
        self._schema = schema
        self._pinned = {f.name: f.type for f in schema if not is_untyped(f.type)}
        self._fits = {}  # the cached verdicts were for the old pin
        return schema

    def _seed_schema(self) -> None:
        """Dynamic mode, once per sink, before the first probe/flush: read the pin back from
        the newest existing part (footer only), so a resumed run keeps the on-disk types.
        Otherwise a run whose first row is one the previous run error-rowed (a float into an
        int column) would pin the other type and write a part unreadable beside the old ones."""
        self._seeded = True
        try:
            parts = self._parts if self._parts is not None else _list_parts(self.fs, self.root)
        except Exception as e:
            log.warning(f"could not list existing parts, starting unpinned: {e}")
            return
        for path in reversed(parts):  # newest first; a crash-truncated newest part is skipped
            schema = self._read_parquet(path, lambda f: pq.read_schema(f).remove_metadata())
            if schema is not None:
                self._pin(schema)
                return
            log.warning(f"could not read the schema of {path}, trying an older part")
        if parts:
            log.warning("no existing part has a readable schema, starting unpinned")

    def _conform_type(self, name: str, value_type: pa.DataType) -> pa.DataType | None:
        """The type that values of type `value_type` in column `name` are cast to before they are
        stored; None when `value_type` already is the pinned type. The rules are `fit`'s: int64 ->
        double, int64 -> int32 (the cast checks the value), list<int64> -> list<double>,
        struct<a> -> struct<a, b>, all-null -> anything, and struct<a, c> -> struct<a, b, c>
        when the pin is struct<a, b> (a struct field the pin lacks is appended). Everything
        else raises, at any depth: a float into an int column, an int into a string column.
        This only reads the pin: an extension joins the pin when a flush writes a part that
        carries it."""
        pinned_type = self._pinned[name]
        if value_type == pinned_type:
            return None
        check_storable(name, value_type)
        key = (name, value_type)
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
        return stored_type  # the caller's safe cast refuses values that do not fit (0.5 -> int64, overflow)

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
        THIS sink's schema — drain turns that into an error row before buffering, with the
        row's tokens still counted. probe is the early check that keeps stats exact. Without
        a declared schema, flush() is the guarantee: a row it cannot store becomes an error row
        there too. With one, flush() raises for a row that was appended without this check."""
        try:
            if self._declared is None:
                if not self._seeded:
                    self._seed_schema()
                stored = self._stored_types(pa.array([record]))  # one serialisation
                # and against the rows already buffered: two types for one not-yet-pinned column
                # (or nested field) inside one batch cannot both be stored — the newcomer is the row
                # that does not fit
                self._widen_buffer(stored)
                self._probe_cache = (record, stored)  # append() reuses the types without re-serialising
                return
            outside = outside_declared(record, self._declared)
            if outside:
                raise ValueError(
                    f"fields outside the declared schema: {outside}; declare them or omit them from parse()"
                )
            probed = pa.Table.from_pylist(
                [{n: record.get(n) for n in self._declared.names}], schema=self._declared
            )
            check_python_materializable(probed)
        except (pa.ArrowException, NotImplementedError) as e:
            raise ValueError(str(e)) from e

    def _stored_types(self, row: pa.StructArray) -> pa.Schema:
        """The types one row (`row`, a struct array of length 1) is stored as, as flush would
        conform it: a pinned column takes its conformed type (`_conform_type`), so a nested
        field with no type yet is left out exactly as flush leaves it out. Raises
        (TypeError/ValueError) when the row does not fit the pin. Only reads the pin, so a
        rejected row leaves no trace on it."""
        fields = []
        for i, field in enumerate(row.type):  # equal types (the common case) cost a dict lookup
            if field.name in self._pinned and not pa.types.is_null(field.type):  # a null fits any pin
                stored_type = self._conform_type(field.name, field.type)
                if stored_type is not None:
                    casted = row.field(i).cast(stored_type)  # values must fit too (0.5 -> int64, overflow)
                    check_temporal_array(field.name, casted)
                    fields.append(pa.field(field.name, stored_type))
                    continue
            check_storable(field.name, field.type)
            check_temporal_array(field.name, row.field(i))
            typed = without_untyped(field.type)
            if typed is not None:  # what has no type yet is never written, so it cannot clash
                fields.append(pa.field(field.name, typed))
        return pa.schema(fields)

    def _widen_buffer(self, stored: pa.Schema) -> pa.Schema:
        """The buffer's types widened by one more row's; raises (ArrowTypeError) on a clash."""
        if self._buf_schema is None:
            return stored
        return pa.unify_schemas([self._buf_schema, stored], promote_options="permissive")

    def append(self, record: dict) -> None:
        if self._declared is None:  # track the buffer's types so probe() can see the whole batch
            cached = self._probe_cache
            self._probe_cache = None
            try:
                stored = (
                    cached[1] if cached and cached[0] is record else self._stored_types(pa.array([record]))
                )
                self._buf_schema = self._widen_buffer(stored)
            except UNSTORABLE:
                pass  # a direct append of a row that does not fit: flush demotes it (the guarantee)
        est = _safe_estimate_bytes(record) if self.flush_bytes is not None else 0
        if not self._buf:
            self._buf_since = time.monotonic()
        self._buf.append(record)
        self._buf_bytes += est
        if self._flush_due():
            self.flush()

    def buffered_since(self) -> float | None:
        """Monotonic time of the oldest buffered row, or None when the buffer is empty."""
        return self._buf_since

    def _flush_due(self) -> bool:
        """Enough rows buffered, enough estimated bytes buffered, or the oldest buffered row
        older than the flush interval."""
        if len(self._buf) >= self.flush_every:
            return True
        if self.flush_bytes is not None and self._buf_bytes >= self.flush_bytes:
            return True
        if self.flush_interval_s is None or self._buf_since is None:
            return False
        return time.monotonic() - self._buf_since >= self.flush_interval_s

    def flush(self) -> None:
        if not self._buf:
            return
        name = f"part-{int(time.time() * 1000)}-{self._seq:06d}-{uuid.uuid4().hex[:8]}.parquet"
        self._seq += 1
        pinned_schema: pa.Schema | None = None
        if self._declared is not None:  # declared mode: exact frame — missing fields null, extras raise
            extra = set()
            for r in self._buf:
                extra.update(outside_declared(r, self._declared))
            if extra:
                raise ValueError(
                    f"fields outside the declared schema: {sorted(extra)}; declare them or omit them"
                )
            table = pa.Table.from_pylist(
                [{n: r.get(n) for n in self._declared.names} for r in self._buf], schema=self._declared
            )
            check_python_materializable(table)
        else:
            if not self._seeded:
                self._seed_schema()
            try:  # the batch as a whole: infer over the union of keys, conform pinned columns
                table = self._conform(self._batch(self._buf))
                check_python_materializable(table)
            except UNSTORABLE:  # some row does not fit: find it
                table = self._salvage()
            table = self._drop_untyped(table)
            if pa.types.is_null(table.schema.field("error").type):  # error is required: pin to string
                i = table.schema.get_field_index("error")
                table = table.set_column(i, pa.field("error", pa.string()), table["error"].cast(pa.string()))
            # compute the next pin without mutating self._schema yet: a failed write must not
            # leave unlanded columns pinned on the sink
            schema = without_untyped_schema(
                table.schema if self._schema is None else pa.unify_schemas([self._schema, table.schema])
            )
            # every part carries the FULL pinned schema — absent or all-null columns become
            # typed all-null arrays (#12): pyarrow.dataset takes the FIRST fragment's schema
            # by default, so any part missing a pinned column loses that column for the
            # whole cross-part read whenever it sorts first
            for f in schema:
                if f.name not in table.schema.names:
                    table = table.append_column(f, pa.nulls(len(table), type=f.type))
            table = cast_columns(table.select(schema.names), schema).cast(schema)
            validate_parquet_schema(table.schema, exc_type=ValueError)
            check_python_materializable(table)
            pinned_schema = schema
        target = self._hf_target()
        if target is not None:
            self._write_hf_flush(target, name, table)
        else:
            self._write(f"{self.root}/{name}", table)
            try:  # manifest second: a crash in between leaves an uncovered part -> scanned
                self.fs.makedirs(f"{self.root}/{MANIFEST_DIR}", exist_ok=True)
                self._write(
                    f"{self.root}/{MANIFEST_DIR}/ids-{name}",
                    table.select(["id", "error"]).replace_schema_metadata(),
                )
            except Exception as e:
                log.warning(f"manifest write failed (non-fatal, part covered by scan fallback): {e}")
        if pinned_schema is not None:
            self._pin(pinned_schema)
        self.rows_written += len(self._buf)
        self._buf.clear()
        self._buf_bytes = 0
        self._buf_schema = None
        self._buf_since = None
        self._probe_cache = None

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

    def _invalidate_hf_cache(self, name: str) -> None:
        """Drop cached directory listings for this output's part and manifest paths via the public
        fsspec API without clearing unrelated Hub inputs on the process-shared HfFileSystem."""
        try:
            self.fs.invalidate_cache(f"{self.root}/{MANIFEST_DIR}/ids-{name}")
        except Exception:
            self.fs.invalidate_cache()

    def _write_hf_flush(
        self, target: tuple[str, str, str], name: str, table: pa.Table, attempts: int = 4
    ) -> None:
        """Land part + manifest in one Hub call: `batch_bucket_files` for buckets (avoids fsspec
        temp files, per-file metadata checks, and the second round-trip) and `create_commit` for
        dataset repos (one commit instead of two). Because both files travel together, a flush
        failure raises after retries rather than continuing without a manifest."""
        from huggingface_hub import CommitOperationAdd, HfApi

        kind, repo_id, prefix = target
        api = HfApi()
        part_key = f"{prefix}/{name}" if prefix else name
        man_key = f"{prefix}/{MANIFEST_DIR}/ids-{name}" if prefix else f"{MANIFEST_DIR}/ids-{name}"
        part_bytes = _parquet_bytes(table)
        man_bytes = _parquet_bytes(table.select(["id", "error"]).replace_schema_metadata())

        if kind == "buckets":
            try:
                for i in range(attempts):
                    if i:
                        time.sleep(2 ** (i - 1))
                    try:
                        api.batch_bucket_files(
                            repo_id,
                            add=[(part_bytes, part_key), (man_bytes, man_key)],
                        )
                        self._invalidate_hf_cache(name)
                        return
                    except Exception as e:
                        if i + 1 == attempts:
                            raise
                        log.warning(
                            f"write failed, retrying ({i + 1}/{attempts - 1}): {self.root}/{name}: {e}"
                        )
            except BaseException:
                # batch_bucket_files is non-transactional: clean up best-effort on failure
                # (existing_ids() also ignores any manifest whose part is missing).
                try:
                    api.batch_bucket_files(repo_id, delete=[man_key, part_key])
                except Exception as cleanup_err:
                    log.warning(f"cleanup of {man_key} after failed flush also failed: {cleanup_err}")
                self._invalidate_hf_cache(name)
                raise

        try:
            for i in range(attempts):
                if i:
                    time.sleep(2 ** (i - 1))
                try:
                    # fresh CommitOperationAdd objects per attempt: huggingface_hub mutates internal
                    # upload-state fields on them during create_commit()
                    ops = [
                        CommitOperationAdd(path_in_repo=part_key, path_or_fileobj=part_bytes),
                        CommitOperationAdd(path_in_repo=man_key, path_or_fileobj=man_bytes),
                    ]
                    api.create_commit(
                        repo_id=repo_id,
                        repo_type="dataset",
                        operations=ops,
                        commit_message=f"saturate: flush {name}",
                    )
                    self._invalidate_hf_cache(name)
                    return
                except Exception as e:
                    if i + 1 == attempts:
                        raise
                    log.warning(f"write failed, retrying ({i + 1}/{attempts - 1}): {self.root}/{name}: {e}")
        except BaseException:
            self._invalidate_hf_cache(name)
            raise

    def _write(self, path: str, table: pa.Table, attempts: int = 4) -> None:
        """Write one parquet file. A remote write can fail transiently (a 503, a reset); failing
        the run for it re-pays every request in flight, so I/O errors are retried under the
        SAME name — a retry of a write that did land overwrites it, never duplicates it."""
        for i in range(attempts):
            try:
                if self._local:  # a kill mid-write must not leave a truncated part under its real
                    tmp = f"{path.rsplit('/', 1)[0]}/.{path.rsplit('/', 1)[1]}.{uuid.uuid4().hex[:8]}.tmp"
                    try:  # name (dot-prefixed temp names match no reader's glob)
                        with self.fs.open(tmp, "wb") as f:
                            pq.write_table(table, f, compression="zstd")
                        self.fs.mv(tmp, path)
                    finally:
                        if self.fs.exists(tmp):
                            self.fs.rm(tmp)
                else:  # remote object stores publish a file only when it is closed
                    with self.fs.open(path, "wb") as f:
                        pq.write_table(table, f, compression="zstd")
                return
            except BaseException as e:  # never leave a partial file behind (a scan on every resume)
                try:
                    self.fs.rm(path)
                except Exception:
                    pass
                if not isinstance(e, Exception) or i + 1 == attempts:
                    raise
                log.warning(f"write failed, retrying ({i + 1}/{attempts - 1}): {path}: {e}")
                time.sleep(2**i)

    def _drop_untyped(self, table: pa.Table) -> pa.Table:
        """`table` with its untyped columns and untyped nested fields removed: a user column
        with no pinned type whose values are all null (or empty lists) is dropped, and struct
        fields only ever seen as None are cast out of their column (`without_untyped`).
        Guessing a type there would conflict with a later real value (a float, a list) on
        disk, and writing the null type makes the parts unreadable together once a later part
        types it. Residual gap (§8): such a column or
        field is absent from the parts written before its first typed value arrives."""
        for field in list(table.schema):
            if field.name == "error":
                continue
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
        keys = {k for r in rows for k in r}  # union: row 0 alone must not set the schema
        return pa.Table.from_pylist([{k: r.get(k) for k in keys} for r in rows])

    def _salvage(self) -> pa.Table:
        """Per-row fallback when the batch does not build or conform as a whole. Each row is
        built alone and conformed to the pin; a row that does not conform, or whose types clash
        with an earlier row's in this batch (first typed value wins, as batch inference would),
        is demoted in place to an error row. The rows kept are then cast to the types they
        share; a row whose VALUES do not fit those (2**60 into a double column that a later
        row's 0.5 made) is demoted too, and the shared types are worked out again without it,
        so a demoted row never shapes the part, nor the pin taken from it. A type conflict
        costs one row, never the buffer, and flush never raises for it."""
        running = self._schema
        conformed: list[pa.Table | None] = []
        bad = 0
        for i, rec in enumerate(self._buf):
            try:
                # without what has no type yet: it is never written, so it cannot clash
                t = self._drop_untyped(self._conform(pa.Table.from_pylist([rec])))
                check_python_materializable(t)
                # THE check for not-yet-pinned columns: the unify raises (ArrowTypeError, a
                # TypeError) when this row's type clashes with an earlier row's in the batch
                running = (
                    t.schema
                    if running is None
                    else pa.unify_schemas([running, t.schema], promote_options="permissive")
                )
            except UNSTORABLE as e:
                self._buf[i] = error_row(rec.get("id"), e)
                t = None
                bad += 1
            conformed.append(t)
        tables = self._cast_to_shared_types(conformed)
        bad += sum(1 for c, t in zip(conformed, tables, strict=True) if c is not None and t is None)
        tables = [pa.Table.from_pylist([self._buf[i]]) if t is None else t for i, t in enumerate(tables)]
        self.rows_demoted += bad
        if self.flush_bytes is not None:
            # Demoted rows replaced larger payloads in place: refresh byte accounting so a
            # failed write after salvage does not retain stale pre-demotion weights.
            self._buf_bytes = sum(_safe_estimate_bytes(r) for r in self._buf)
        log.warning(f"{bad} of {len(self._buf)} rows do not fit the pinned schema: written as error rows")
        return pa.concat_tables(tables, promote_options="permissive")

    def _cast_to_shared_types(self, conformed: list[pa.Table | None]) -> list[pa.Table | None]:
        """Each kept row cast to the types the kept rows share. The first row whose values do
        not fit is demoted in place (None in the result, an error row in the buffer), and the
        shared types are worked out again from the rows still kept before any other row is
        checked: a type only the demoted row brought (a double that 2**60 does not fit) must
        not cost another row. Repeats until every kept row fits."""
        kept = list(conformed)
        while True:
            schemas = [t.schema for t in kept if t is not None]
            if not schemas:
                return kept
            shared = pa.unify_schemas(schemas, promote_options="permissive")
            cast: list[pa.Table | None] = []
            demoted = False
            for i, t in enumerate(kept):
                if t is None:
                    cast.append(None)
                    continue
                try:
                    casted = cast_columns(t, shared)
                    check_python_materializable(casted)
                    cast.append(casted)
                except UNSTORABLE as e:
                    self._buf[i] = error_row(self._buf[i].get("id"), e)
                    kept[i] = None
                    demoted = True
                    break  # the shared types may change without this row: work them out again
            if not demoted:
                return cast

    def begin_run(self, shard: Shard) -> None:
        """A new run on this shard: its telemetry lands in a new file (a crashed run's partial
        trajectory is kept; the marker alone cannot end a run that never returned)."""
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
        import json as _json

        payload = _json.loads(stats_json)
        payload["rank"], payload["world"] = shard[0], shard[1]
        self.fs.makedirs(f"{self.root}/{COMPLETIONS_DIR}", exist_ok=True)
        with self.fs.open(f"{self.root}/{COMPLETIONS_DIR}/stats-{shard[0]}.json", "wb") as f:
            f.write(_json.dumps(payload).encode())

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


def read_output(out_uri: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Read a saturate output dir back as an (id, row) source, applying the
    CONTRACT §4 reader rule: the error-IS-NULL record wins; error-only ids
    are skipped. Holds every successful id -> record in memory before it yields
    (comfortable to about 1M rows)."""
    import fsspec

    fs, root = fsspec.url_to_fs(os.fspath(out_uri))
    best: dict[str, dict] = {}
    for path in _list_parts(fs, root):
        try:
            with fs.open(path, "rb") as f:
                rows = _read_table(f).to_pylist()
        except Exception as e:
            log.warning(f"read_output: skipping unreadable {path}: {e}")
            continue
        for rec in rows:
            if rec.get("error") is None:
                best[rec["id"]] = rec
    for id_, rec in best.items():
        yield id_, {k: v for k, v in rec.items() if k not in ("id", "error")}
