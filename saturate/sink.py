"""Sinks: where the Done stream lands.

The resume contract is one invariant (CONTRACT §3): an id returned by
success_ids() implies its record is durable; an id not returned implies
re-processing it is safe. Any object satisfying `success_ids/append/flush`
(duck-typed) is a sink; `ErrorSink` (`error_ids/append_error`), markers, and
telemetry hooks are optional. A sink that offers `write_telemetry(shard, lines)`
receives the run's cumulative tick lines repeatedly (periodically from a worker
thread, once more at exit): implement it as a whole-file rewrite, never an
append, and keep it independent of the append/flush state.

ParquetSink — fixed-schema storage CONTRACT (success-only parts + authoritative JSONL
error sidecar + healing). Shared zero-pyarrow storage helpers live in `saturate._store`;
`FileSink` lives in `saturate.file_sink` and is re-exported here for compatibility.
"""

from __future__ import annotations

import logging
import os as os
import time
import uuid
from collections.abc import Callable, Generator, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

from . import _store
from ._protocol import (
    _TRUNCATION_MARKER as _TRUNCATION_MARKER,
)
from ._protocol import (
    MAX_ERROR_BYTES as MAX_ERROR_BYTES,
)
from ._protocol import (
    ErrorSink as ErrorSink,
)
from ._protocol import (
    Resumable as Resumable,
)
from ._protocol import (
    RowRejected as RowRejected,
)
from ._protocol import (
    Shard as Shard,
)
from ._protocol import (
    Sink as Sink,
)
from ._protocol import (
    SinkHooks as SinkHooks,
)
from ._protocol import (
    _LegacyLayoutError as _LegacyLayoutError,
)
from ._protocol import (
    _SchemaMismatchError as _SchemaMismatchError,
)
from ._protocol import (
    cap_error as cap_error,
)
from ._protocol import (
    sink_hooks as sink_hooks,
)
from ._store import (
    _ERR_META_RE as _ERR_META_RE,
)
from ._store import (
    _ERR_TS_RE as _ERR_TS_RE,
)
from ._store import (
    _FLUSH_BYTES_SETTING as _FLUSH_BYTES_SETTING,
)
from ._store import (
    _FLUSH_EVERY_SETTING as _FLUSH_EVERY_SETTING,
)
from ._store import (
    _FLUSH_INTERVAL_SETTING as _FLUSH_INTERVAL_SETTING,
)
from ._store import (
    _LEGACY_MANIFEST_DIR as _LEGACY_MANIFEST_DIR,
)
from ._store import (
    _NON_RETRYABLE_ERRNOS as _NON_RETRYABLE_ERRNOS,
)
from ._store import (
    _NON_RETRYABLE_HTTP as _NON_RETRYABLE_HTTP,
)
from ._store import (
    _RETRY_HINT_SIDECAR as _RETRY_HINT_SIDECAR,
)
from ._store import (
    COMPLETIONS_DIR as COMPLETIONS_DIR,
)
from ._store import (
    DEFAULT_FLUSH_BYTES as DEFAULT_FLUSH_BYTES,
)
from ._store import (
    ERROR_CHUNK_BYTES as ERROR_CHUNK_BYTES,
)
from ._store import (
    ERRORS_DIR as ERRORS_DIR,
)
from ._store import (
    LOCAL_FLUSH_INTERVAL_S as LOCAL_FLUSH_INTERVAL_S,
)
from ._store import (
    REMOTE_FLUSH_INTERVAL_S as REMOTE_FLUSH_INTERVAL_S,
)
from ._store import (
    SIDECAR_DIR as SIDECAR_DIR,
)
from ._store import (
    TELEMETRY_DIR as TELEMETRY_DIR,
)
from ._store import (
    _begin_run,
    _check_no_legacy_layout,
    _check_no_other_format,
    _coerce_flush_settings,
    _encode_error_chunks,
    _error_file_key,
    _hf_target,
    _invalidate_hf_cache,
    _list_error_files,
    _list_parts,
    _open_part_read,
    _open_store_fs,
    _PendingFlush,
    _read_error_records,
    _safe_error_record_bytes,
    _validate_row_args,
    _write_file,
    _write_marker,
    _write_pending,
    _write_stats,
    _write_telemetry,
)
from ._store import (
    _CorruptErrorFile as _CorruptErrorFile,
)
from ._store import (
    _ErrorChunk as _ErrorChunk,
)
from ._store import (
    _glob_or_empty as _glob_or_empty,
)
from ._store import (
    _is_local_fs as _is_local_fs,
)
from ._store import (
    _is_non_retryable_write_error as _is_non_retryable_write_error,
)
from ._store import (
    _open_error_stream as _open_error_stream,
)
from ._store import (
    _parse_error_stream as _parse_error_stream,
)
from ._store import (
    _parse_error_stream_ids as _parse_error_stream_ids,
)
from ._store import (
    _parse_error_stream_records as _parse_error_stream_records,
)
from ._store import (
    _read_existing_id_sets as _read_existing_id_sets,
)
from ._store import (
    _str_bytes as _str_bytes,
)
from ._store import (
    _strict_glob as _strict_glob,
)
from ._store import (
    _validate_id as _validate_id,
)
from ._store import (
    read_errors as read_errors,
)
from ._store import (
    read_existing_ids as read_existing_ids,
)
from ._store import (
    read_output as read_output,
)
from .file_sink import (
    LOGGED_REJECTIONS as LOGGED_REJECTIONS,
)
from .file_sink import (
    FileSink as FileSink,
)
from .schema import (
    check_non_nullable,
    check_python_materializable,
    has_non_nullable,
    has_temporal_leaf,
    validate_parquet_schema,
    validate_python_record,
)

if TYPE_CHECKING:
    from saturate.writer import drain as drain

log = logging.getLogger(__name__)

_PARQUET_FATAL_ERRORS = (pa.ArrowMemoryError, pa.ArrowCancelled)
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
_MISSING_SCHEMA_MSG = (
    "ParquetSink requires schema=... — e.g. ParquetSink('out/', schema={'text': str}) "
    "or a pa.Schema / datasets.Features"
)
_NO_ATTR = object()
_LEGACY_ERROR_COL_MSG = (
    "part contains a legacy pre-0.5.0 'error' column; "
    "finish or read it with saturate 0.4.x, or write 0.5.0 output to a new directory"
)

_T = TypeVar("_T")
_U = TypeVar("_U")


class ArrowSchemaLike(Protocol):
    """Any schema carrier exposing `.arrow_schema` (e.g. `datasets.Features`), duck-typed."""

    @property
    def arrow_schema(self) -> pa.Schema: ...


SchemaInput: TypeAlias = pa.Schema | ArrowSchemaLike | Mapping[str, type | pa.DataType]


def _parallel_map(
    items: list[_U], fn: Callable[[_U], _T], workers: int = 16
) -> Generator[tuple[_U, _T], None, None]:
    """Yield `(item, fn(item))` in input order using this module's `ThreadPoolExecutor`."""
    return _store._parallel_map(items, fn, workers=workers, executor_cls=ThreadPoolExecutor)


def _read_file_with_retry(
    fs: Any,
    path: str,
    reader: Callable[[Any], Any],
    corrupt_errors: tuple[type[BaseException], ...],
    *,
    attempts: int = 3,
    propagate_io: bool = True,
    log_prefix: str = "",
    open_fn: Callable[[str], Any] | None = None,
) -> Any:
    return _store._read_file_with_retry(
        fs,
        path,
        reader,
        corrupt_errors,
        attempts=attempts,
        propagate_io=propagate_io,
        log_prefix=log_prefix,
        open_fn=open_fn,
        fatal_errors=_PARQUET_FATAL_ERRORS,
    )


def _shorthand_arrow_type(name: str, val: object, *, owner: str = "ParquetSink") -> pa.DataType:
    """Map one dict-shorthand schema entry to a `pyarrow.DataType` using exact `is` checks."""
    if val is str:
        return pa.string()
    if val is bool:
        return pa.bool_()
    if val is int:
        return pa.int64()
    if val is float:
        return pa.float64()
    if val is bytes:
        return pa.binary()
    if isinstance(val, pa.DataType):
        return val
    raise TypeError(
        f"{owner}: unsupported schema type for {name!r}: {val!r}; "
        "supported types are str, int, float, bool, bytes, or a pyarrow.DataType "
        "such as pa.list_(pa.string())"
    )


def _is_string_type(dtype: pa.DataType) -> bool:
    return pa.types.is_string(dtype) or pa.types.is_large_string(dtype)


def _normalize_explicit_schema(explicit: pa.Schema) -> pa.Schema:
    dups = sorted({name for name in explicit.names if explicit.names.count(name) > 1})
    if dups:
        raise ValueError(f"ParquetSink: duplicate field names in schema: {dups}")
    if "error" in explicit.names:
        raise ValueError(
            "ParquetSink: remove the 'error' column — in saturate 0.5+, "
            "part-*.parquet stores successes only and failures live in "
            "__saturate/errors/*.jsonl (read them with read_errors())."
        )
    id_metadata: dict[bytes, bytes] | None = None
    if "id" in explicit.names:
        id_field = explicit.field("id")
        if not _is_string_type(id_field.type):
            raise ValueError(
                "ParquetSink: 'id' must be string (or omitted; saturate adds 'id' automatically), "
                f"got {id_field.type}"
            )
        id_metadata = id_field.metadata
        payload_fields = [f for f in explicit if f.name != "id"]
    else:
        payload_fields = list(explicit)
    if not payload_fields:
        raise ValueError("ParquetSink: schema must declare at least one payload column")
    return pa.schema(
        [pa.field("id", pa.string(), nullable=False, metadata=id_metadata), *payload_fields],
        metadata=explicit.metadata,
    )


def _resolve_schema(schema: SchemaInput) -> pa.Schema:
    """Resolve and validate a required fixed schema (`pa.Schema`, `.arrow_schema` carrier such
    as `datasets.Features`, or dict shorthand `{'text': str, ...}`)."""
    if schema is None:
        raise ValueError(_MISSING_SCHEMA_MSG)

    # Dispatch order is critical: `datasets.Features` subclasses `dict` and exposes `.arrow_schema`.
    if isinstance(schema, pa.Schema):
        resolved = _normalize_explicit_schema(schema)
    elif (arrow := getattr(schema, "arrow_schema", _NO_ATTR)) is not _NO_ATTR:
        if not isinstance(arrow, pa.Schema):
            raise TypeError(
                "ParquetSink: schema must be a dict shorthand ({'text': str}), pyarrow.Schema, "
                "or object with .arrow_schema returning a pyarrow.Schema (e.g. datasets.Features), "
                f"got {type(schema).__name__} with .arrow_schema={type(arrow).__name__}"
            )
        resolved = _normalize_explicit_schema(arrow)
    elif isinstance(schema, Mapping):
        if not schema:
            raise ValueError("ParquetSink: schema must declare at least one column")
        fields: list[pa.Field] = []
        for name, val in schema.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"ParquetSink: schema column names must be non-empty strings, got {name!r}")
            if name == "id":
                raise ValueError(
                    "ParquetSink: dict schema describes payload columns only — "
                    "saturate adds 'id' automatically"
                )
            if name == "error":
                raise ValueError(
                    "ParquetSink: 'error' is reserved — failures are written to "
                    "__saturate/errors/*.jsonl (read them with read_errors())"
                )
            fields.append(pa.field(name, _shorthand_arrow_type(name, val), nullable=True))
        resolved = pa.schema([pa.field("id", pa.string(), nullable=False), *fields])
    else:
        raise TypeError(
            "ParquetSink: schema must be a dict shorthand ({'text': str}), pyarrow.Schema, "
            f"or object with .arrow_schema (e.g. datasets.Features), got {type(schema).__name__}"
        )

    validate_parquet_schema(resolved, exc_type=ValueError, prefix="ParquetSink: ")
    # Preflight empty-table construction: catches extension/tensor schemas PyArrow cannot
    # materialize via from_pylist (e.g. nested/permuted FixedShapeTensor).
    try:
        pa.Table.from_pylist([], schema=resolved)
    except (MemoryError, pa.ArrowMemoryError, pa.ArrowCancelled):
        raise
    except (pa.ArrowException, NotImplementedError, TypeError, ValueError) as e:
        raise ValueError(f"ParquetSink: cannot materialize rows for this schema: {e}") from e
    return resolved


def _parquet_bytes(table: pa.Table) -> bytes:
    """Serialize `table` to zstd-compressed Parquet bytes in memory."""
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf, compression="zstd")
    return buf.getvalue().to_pybytes()


def _parquet_roundtrip_schema(schema: pa.Schema) -> pa.Schema:
    """Round-trip a 0-row table through Parquet to obtain the exact on-disk footer schema."""
    try:
        raw = _parquet_bytes(schema.empty_table())
        return pq.ParquetFile(pa.BufferReader(raw), pre_buffer=False).schema_arrow
    except (MemoryError, pa.ArrowMemoryError, pa.ArrowCancelled):
        raise
    except (pa.ArrowException, NotImplementedError, TypeError, ValueError) as e:
        raise ValueError(f"ParquetSink: cannot serialize schema to Parquet: {e}") from e


def _format_schema_summary(schema: pa.Schema) -> str:
    cols = ", ".join(f"{f.name}: {f.type}" + ("" if f.nullable else " not null") for f in schema)
    hf_meta = (schema.metadata or {}).get(b"huggingface")
    if hf_meta is not None:
        return f"({cols}) [huggingface={hf_meta.decode('utf-8', 'replace')}]"
    return f"({cols})"


def _check_part_schema(part_path: str, part_schema: pa.Schema, expected: pa.Schema) -> None:
    """Verify an existing Parquet part's footer matches `expected` (types, nullability, and
    `b"huggingface"` metadata)."""
    same_types = part_schema.equals(expected, check_metadata=False)
    part_hf = (part_schema.metadata or {}).get(b"huggingface")
    exp_hf = (expected.metadata or {}).get(b"huggingface")
    if same_types and part_hf == exp_hf:
        return
    raise _SchemaMismatchError(
        f"ParquetSink: schema mismatch in existing part {part_path}: "
        f"on-disk {_format_schema_summary(part_schema)} != "
        f"declared {_format_schema_summary(expected)}; "
        "use the same schema to resume, or write to a new output directory"
    )


def _read_table(f: Any, columns: list[str] | None = None) -> pa.Table:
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


def _validate_part_table(table: pa.Table) -> None:
    """Validate required columns of a full Parquet part table; reject legacy `error` columns."""
    names = table.column_names
    if "id" not in names:
        raise pa.ArrowInvalid("missing required 'id' column")
    id_type = table.schema.field("id").type
    if not _is_string_type(id_type):
        raise pa.ArrowInvalid(f"'id' column must be string, got {id_type}")
    if "error" in names:
        raise _LegacyLayoutError(_LEGACY_ERROR_COL_MSG)


def _read_part_ids_from_pf(
    pf: pq.ParquetFile,
    *,
    path: str = "",
    expected_schema: pa.Schema | None = None,
) -> set[str]:
    """Read validated `id` values synchronously from an open `ParquetFile`, optionally checking
    the footer schema against `expected_schema` on the same open handle."""
    schema = pf.schema_arrow
    names = schema.names
    if len(set(names)) != len(names):
        raise pa.ArrowInvalid("duplicate column names in Parquet part")
    if "id" not in names:
        raise pa.ArrowInvalid("missing required 'id' column")
    id_type = schema.field("id").type
    if not _is_string_type(id_type):
        raise pa.ArrowInvalid(f"'id' column must be string, got {id_type}")
    if "error" in names:
        raise _LegacyLayoutError(_LEGACY_ERROR_COL_MSG)
    table = pf.read(columns=["id"], use_threads=False)
    if table.column_names != ["id"]:
        raise pa.ArrowInvalid(f"expected columns ['id'], got {table.column_names}")
    done: set[str] = set()
    for id_ in table["id"].to_pylist():
        if not isinstance(id_, str) or not id_:
            raise pa.ArrowInvalid(f"invalid id value {id_!r}")
        done.add(id_)
    if expected_schema is not None:
        _check_part_schema(path, schema, expected_schema)
    return done


def _read_part_ids_from_file(
    f: Any,
    *,
    path: str = "",
    expected_schema: pa.Schema | None = None,
) -> set[str]:
    """Read validated `id` values synchronously from a `part-*.parquet` file handle."""
    return _read_part_ids_from_pf(
        pq.ParquetFile(f, pre_buffer=False),
        path=path,
        expected_schema=expected_schema,
    )


class ParquetSink:
    """Append fixed-schema success-only Parquet parts and JSONL error sidecars to a local
    directory or fsspec URI.

    `part-*.parquet` stores successes only (`id` + declared payload fields, no `error` column);
    failures are written to `__saturate/errors/err-*.jsonl` (zero error files on clean runs;
    read them with `read_errors()`).

    `schema` is required and accepts:
    - dict shorthand: `{"text": str, "score": float, "tags": pa.list_(pa.string())}` (payload
      columns only; saturate adds non-nullable string `id` automatically)
    - `pyarrow.Schema` or any object exposing `.arrow_schema` (e.g. `datasets.Features`,
      preserving `b"huggingface"` metadata); `id` may be omitted or declared as string.

    Flushes are triggered inside `append()` by `flush_every` rows (default 1000), `flush_bytes`
    buffered Arrow payload bytes (default 128 MiB; `None` disables), or the oldest buffered row
    reaching `flush_interval_s` (`None` uses 10 s locally / 60 s remotely; `0` disables age
    flushing).
    """

    retry_hint: str = _RETRY_HINT_SIDECAR

    def __init__(
        self,
        outdir: str | Path,
        schema: SchemaInput,
        flush_every: int | None = None,
        *,
        flush_bytes: int | None = DEFAULT_FLUSH_BYTES,
        flush_interval_s: float | None = None,
        create: bool = True,
        read_workers: int = 16,
    ):
        """`create=False` opens the output for reading only: no repo, bucket or directory is
        created, and a missing output reads as empty (resume checks, existing_ids())."""
        checked_every, checked_bytes, checked_interval = _coerce_flush_settings(
            "ParquetSink", flush_every, flush_bytes, flush_interval_s
        )
        resolved = _resolve_schema(schema)
        parquet_schema = _parquet_roundtrip_schema(resolved)

        self.fs, self.root, self._local, self._hf_fs = _open_store_fs(outdir, create=create)
        self.flush_every: int = checked_every
        self.flush_bytes: int | None = checked_bytes
        self.flush_interval_s: float = (
            checked_interval
            if checked_interval is not None
            else (LOCAL_FLUSH_INTERVAL_S if self._local else REMOTE_FLUSH_INTERVAL_S)
        )
        self.read_workers = read_workers  # resume read concurrency; 1 = sequential
        self._schema: pa.Schema = resolved
        self._parquet_schema: pa.Schema = parquet_schema
        self._payload_order: tuple[str, ...] = tuple(n for n in resolved.names if n != "id")
        self._has_non_nullable: bool = has_non_nullable(pa.schema([f for f in resolved if f.name != "id"]))
        self._has_temporal: bool = any(has_temporal_leaf(f.type) for f in resolved)
        self._schema_checked: bool = False
        self._has_written_success: bool = False
        self._buf: list[pa.RecordBatch | tuple[str, str]] = []
        self._buf_bytes: int = 0
        self._buf_since: float | None = None  # monotonic time of the oldest buffered row
        self._pending: _PendingFlush | None = None  # stable pending flush for idempotent retries
        self._seq = 0  # per-sink flush counter: sorted(names) == write order on ms collisions
        self._telemetry_names: dict[int, str] = {}  # shard rank -> this run's telemetry file
        # periodic telemetry cadence in controller ticks (~2 s each): about a minute locally;
        # on a remote store every rewrite is a commit, so about five minutes there
        self.telemetry_every_ticks = 30 if self._local else 150
        self.rows_written = 0

    def success_ids(self) -> set[str]:
        """Scan `part-*.parquet` ONLY (validating `_manifest/`, mixed `.jsonl`, and each valid
        part's footer schema against this sink's declared schema on the same open handle).
        Corrupt parts are warned and skipped; schema mismatches, legacy pre-0.5 layouts, mixed
        Parquet+JSONL directories, and exhausted operational I/O failures raise."""
        self._schema_checked = False
        done, _ = _scan_existing(
            self.fs,
            self.root,
            local=self._local,
            read_workers=self.read_workers,
            expected_schema=self._parquet_schema,
            retry_errors=True,
        )
        self._schema_checked = True
        return done

    def error_ids(self) -> set[str]:
        """Scan `__saturate/errors/err-*.jsonl` directly and return all recorded failure IDs."""
        return _store._scan_error_ids(
            self.fs,
            self.root,
            read_workers=self.read_workers,
            sink_name="ParquetSink",
            pmap=_parallel_map,
        )

    def _check_existing_schema(self) -> None:
        """Verify existing on-disk part footers match `self._parquet_schema` once before the first
        write when `success_ids()` was not called first (footer-only; 0 ID rows read)."""
        try:
            parts = _list_parts(self.fs, self.root)
        except FileNotFoundError:
            self._schema_checked = True
            return
        _check_no_legacy_layout(self.fs, self.root)
        _check_no_other_format(self.fs, self.root, ".jsonl", "ParquetSink")

        def _open_part(path: str):
            return _open_part_read(self.fs, path, local=self._local)

        def _check_footer(f, path: str) -> bool:
            schema = pq.ParquetFile(f, pre_buffer=False).schema_arrow
            names = schema.names
            if len(set(names)) != len(names):
                raise pa.ArrowInvalid("duplicate column names in Parquet part")
            if "id" not in names or not _is_string_type(schema.field("id").type):
                raise pa.ArrowInvalid("missing or non-string 'id' column")
            if "error" in names:
                raise _LegacyLayoutError(_LEGACY_ERROR_COL_MSG)
            _check_part_schema(path, schema, self._parquet_schema)
            return True

        for _path, _ in _parallel_map(
            parts,
            lambda p: _read_file_with_retry(
                self.fs,
                p,
                lambda f, _p=p: _check_footer(f, _p),
                _PARQUET_CORRUPT_ERRORS,
                propagate_io=True,
                log_prefix="schema-check",
                open_fn=_open_part,
            ),
            workers=self.read_workers,
        ):
            pass
        self._schema_checked = True

    def _validate_and_size(self, id_: str, row: dict[str, Any]) -> tuple[pa.RecordBatch, int]:
        """Validate a success payload against `self._schema` and materialize an immutable 1-row
        Arrow `RecordBatch` plus its Arrow byte size so buffered rows are detached from caller
        mutations and normalized before flush."""
        missing = [name for name in self._payload_order if name not in row]
        if missing:
            raise ValueError(
                f"ParquetSink: record {id_!r} is missing declared field(s): {missing} "
                "(explicit None is allowed for nullable fields)"
            )
        payload = {"id": id_, **row}
        validate_python_record(payload, self._schema)
        try:
            table = pa.Table.from_pylist([payload], schema=self._schema)
        except (MemoryError, pa.ArrowMemoryError, pa.ArrowCancelled):
            raise
        except (pa.ArrowException, NotImplementedError) as e:
            raise ValueError(str(e)) from e
        if self._has_non_nullable:
            check_non_nullable(table)
        if self._has_temporal:
            check_python_materializable(table)
        return table.to_batches()[0], max(1, table.nbytes) if self.flush_bytes is not None else 0

    def append(self, id: str, row: dict[str, Any], /) -> None:
        if self._pending is not None:
            raise RuntimeError(
                "ParquetSink has an unacknowledged failed flush; "
                "call flush() to retry before appending more rows"
            )
        try:
            valid_id, valid_row = _validate_row_args(id, row, sink_name="ParquetSink")
            stored, est = self._validate_and_size(valid_id, valid_row)
        except (MemoryError, pa.ArrowMemoryError, pa.ArrowCancelled):
            raise
        except (ValueError, TypeError, OverflowError) as e:
            raise RowRejected(str(e)) from e
        if not self._buf:
            self._buf_since = time.monotonic()
        self._buf.append(stored)
        self._buf_bytes += est
        if self._flush_due():
            self.flush()

    def append_error(self, id: str, error: str, /) -> None:
        if self._pending is not None:
            raise RuntimeError(
                "ParquetSink has an unacknowledged failed flush; "
                "call flush() to retry before appending more rows"
            )
        valid_id = _validate_id(id, sink_name="ParquetSink")
        if not isinstance(error, str):
            raise TypeError(f"ParquetSink: error must be str, got {type(error).__name__}")
        capped = cap_error(error)
        est = _safe_error_record_bytes(valid_id, capped) if self.flush_bytes is not None else 0
        if not self._buf:
            self._buf_since = time.monotonic()
        self._buf.append((valid_id, capped))
        self._buf_bytes += est
        if self._flush_due():
            self.flush()

    def close(self) -> None:
        """Flush any remaining buffered rows."""
        self.flush()

    def buffered_since(self) -> float | None:
        """Monotonic time of the oldest buffered row, or None when the buffer is empty."""
        return self._buf_since

    def _flush_due(self) -> bool:
        """Enough rows buffered, enough buffered Arrow bytes, or the oldest buffered row older
        than the flush interval (`flush_interval_s <= 0` disables age-based flushing)."""
        if len(self._buf) >= self.flush_every:
            return True
        if self.flush_bytes is not None and self._buf_bytes >= self.flush_bytes:
            return True
        if self.flush_interval_s <= 0 or self._buf_since is None:
            return False
        return time.monotonic() - self._buf_since >= self.flush_interval_s

    def flush(self) -> None:
        if self._pending is None and not self._buf:
            return
        if not self._schema_checked:
            self._check_existing_schema()
        if self._pending is None:
            self._pending = self._prepare_flush()
        if self._pending.part_name is not None and not self._has_written_success:
            try:
                _check_no_other_format(self.fs, self.root, ".jsonl", "ParquetSink")
            except FileNotFoundError:
                pass
        self._write_pending(self._pending)
        self._commit_pending()

    def _prepare_flush(self) -> _PendingFlush:
        """Partition `_buf` into immutable Arrow batches and error tuples, and materialize an
        immutable `_PendingFlush` with stable filenames."""
        good_batches: list[pa.RecordBatch] = []
        errors: list[tuple[str, str]] = []
        for item in self._buf:
            if isinstance(item, pa.RecordBatch):
                good_batches.append(item)
            else:
                errors.append(item)

        part_name: str | None = None
        part_bytes: bytes | None = None
        ms = int(time.time() * 1000)
        seq = self._seq
        self._seq += 1
        uid = uuid.uuid4().hex[:8]

        if good_batches:
            table = pa.Table.from_batches(good_batches, schema=self._schema)
            part_name = f"part-{ms}-{seq:06d}-{uid}.parquet"
            part_bytes = _parquet_bytes(table)

        error_chunks = (
            _encode_error_chunks(errors, ms, seq, uid, max_chunk_bytes=ERROR_CHUNK_BYTES) if errors else []
        )
        label = part_name or (error_chunks[0].name if error_chunks else f"flush-{seq:06d}")
        return _PendingFlush(
            row_count=len(self._buf),
            part_name=part_name,
            part_bytes=part_bytes,
            error_chunks=error_chunks,
            label=label,
        )

    def _commit_pending(self) -> None:
        """Advance sink state once all authoritative components of `_pending` are durable."""
        pending = self._pending
        assert pending is not None
        if pending.part_name is not None:
            self._has_written_success = True
        self.rows_written += pending.row_count
        self._buf.clear()
        self._buf_bytes = 0
        self._buf_since = None
        self._pending = None

    def _write_pending(self, pending: _PendingFlush) -> None:
        """Publish all remaining components of `pending` under their stable keys."""
        _write_pending(
            self.fs,
            self.root,
            self._hf_fs,
            pending,
            write_fn=self._write,
            target=self._hf_target(),
            invalidate_fn=self._invalidate_hf_cache,
        )

    def _hf_target(self) -> tuple[str, str, str] | None:
        return _hf_target(self.root, self._hf_fs)

    def _invalidate_hf_cache(self, pending: _PendingFlush) -> None:
        _invalidate_hf_cache(self.fs, self.root, pending)

    def _write(self, path: str, data: bytes, attempts: int = 4) -> None:
        """Write one file atomically (local temp + os.replace) or directly (remote object stores).
        Transient I/O errors are retried under the SAME key; deterministic errors (ENOSPC, 413,
        permission denied) fail fast."""
        self._write_file(path, data, attempts=attempts, cleanup_remote=True)

    def _write_file(self, path: str, data: bytes, attempts: int = 4, *, cleanup_remote: bool = True) -> None:
        """Shared atomic-local / retried-remote write path. Pass `cleanup_remote=False` when
        overwriting a sticky marker so an ambiguous remote failure cannot delete an earlier one."""
        _write_file(self.fs, self._local, path, data, attempts=attempts, cleanup_remote=cleanup_remote)

    def begin_run(self, shard: Shard) -> None:
        """A new run on this shard: refuses reuse while unpublished buffered/pending rows remain
        from an earlier failed flush (preventing duplicate admission after resume scan), and
        starts a fresh telemetry file."""
        _begin_run("ParquetSink", shard, self._pending, self._buf, self._telemetry_names)

    def write_marker(self, shard: Shard) -> None:
        _write_marker(self.fs, self.root, shard, self._telemetry_names, self._write_file)

    def write_stats(self, shard: Shard, stats_json: str) -> None:
        _write_stats(self.fs, self.root, shard, stats_json)

    def write_telemetry(self, shard: Shard, lines: list[str]) -> None:
        _write_telemetry(self.fs, self.root, shard, lines, self._telemetry_names)


if not TYPE_CHECKING:

    def __getattr__(name: str):
        """drain() lives in saturate.writer, next to the writer thread; it is importable from here too."""
        if name == "drain":
            from saturate.writer import drain

            return drain
        raise AttributeError(f"module 'saturate.sink' has no attribute {name!r}")


def _scan_existing(
    fs: Any,
    root: str,
    *,
    local: bool,
    read_workers: int = 16,
    expected_schema: pa.Schema | None = None,
    parts: list[str] | None = None,
    retry_errors: bool = False,
) -> tuple[set[str], set[str]]:
    """Scan `part-*.parquet` directly (footer + `id` column only) and (unless `retry_errors=True`)
    `__saturate/errors/err-*.jsonl`. Returns `(done_ids, error_only_ids)`. Missing `root` returns
    empty sets."""
    if parts is None:
        try:
            parts = _list_parts(fs, root)
        except FileNotFoundError:
            return set(), set()
        _check_no_legacy_layout(fs, root)
        _check_no_other_format(fs, root, ".jsonl", "ParquetSink")
    if len(parts) > 1000:
        log.info(
            f"resume: reading {len(parts)} part files "
            "(fewer, larger parts: a larger flush_every, flush_bytes, or flush_interval_s on ParquetSink)"
        )

    def _open_part(path: str):
        return _open_part_read(fs, path, local=local)

    done: set[str] = set()
    for _path, part_ids in _parallel_map(
        parts,
        lambda p: _read_file_with_retry(
            fs,
            p,
            lambda f: _read_part_ids_from_file(f, path=p, expected_schema=expected_schema),
            _PARQUET_CORRUPT_ERRORS,
            propagate_io=True,
            log_prefix="resume",
            open_fn=_open_part,
        ),
        workers=read_workers,
    ):
        if part_ids is not None:
            done |= part_ids

    if retry_errors:
        return done, set()
    failed = _store._scan_error_ids(
        fs, root, read_workers=read_workers, sink_name="ParquetSink", pmap=_parallel_map
    )
    return done, failed - done


def _part_durability_reason(fs: Any, part_path: str, *, local: bool) -> str | None:
    """Called only when full reading/decoding of `part_path` failed with a decode error.
    Returns a reason string if resume considers `part_path` durable (the part's own ID
    projection is readable), or None when the part is demonstrably corrupt. Legacy layout
    errors and ambiguous I/O errors propagate."""
    try:
        with _open_part_read(fs, part_path, local=local) as pf:
            _read_part_ids_from_file(pf)
        return "part id projection is readable by resume"
    except _LegacyLayoutError:
        raise
    except _PARQUET_CORRUPT_ERRORS:
        return None


def _read_parquet_output(
    fs: Any, root: str, parts: list[str], *, local: bool
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Read successful rows from `part-*.parquet` files with no-split-brain durability checks."""
    best: dict[str, dict[str, Any]] = {}
    for path in parts:
        try:
            with fs.open(path, "rb") as f:
                table = _read_table(f)
                _validate_part_table(table)
                rows = table.to_pylist()
            part_best: dict[str, dict[str, Any]] = {}
            for rec in rows:
                id_ = rec.get("id")
                if not isinstance(id_, str) or not id_:
                    raise pa.ArrowInvalid(f"invalid id value {id_!r}")
                part_best[id_] = rec
            best.update(part_best)
        except _LegacyLayoutError:
            raise
        except _DECODE_ERRORS as exc:
            durable_reason = _part_durability_reason(fs, path, local=local)
            if durable_reason is not None:
                raise RuntimeError(
                    f"read_output: cannot decode durable part {path} ({durable_reason}; "
                    f"pyarrow {pa.__version__}): {exc}. Upgrade PyArrow or rewrite this part "
                    "so read_output() and resume agree."
                ) from exc
            log.warning(f"read_output: skipping unreadable {path}: {exc}")
            continue
    for id_, rec in best.items():
        yield id_, {k: v for k, v in rec.items() if k != "id"}


def _read_parquet_errors(
    fs: Any, root: str, parts: list[str], *, local: bool, unresolved_only: bool = True
) -> Iterator[tuple[str, str]]:
    """Read failure diagnostics for a Parquet output directory."""
    error_files = sorted(_list_error_files(fs, root), key=_error_file_key)

    def _open_part(path: str):
        return _open_part_read(fs, path, local=local)

    if not error_files:
        if parts:
            # No JSONL sidecars yet: inspect one valid part footer (0 columns read) so a legacy
            # 0.4.0 inline-error directory raises ValueError instead of silently yielding nothing.
            def _check_footer(f) -> bool:
                schema = pq.ParquetFile(f, pre_buffer=False).schema_arrow
                if (
                    "id" in schema.names
                    and _is_string_type(schema.field("id").type)
                    and "error" in schema.names
                ):
                    raise _LegacyLayoutError(_LEGACY_ERROR_COL_MSG)
                return True

            for p in parts:
                if _read_file_with_retry(
                    fs,
                    p,
                    _check_footer,
                    _PARQUET_CORRUPT_ERRORS,
                    propagate_io=True,
                    log_prefix="read_errors",
                    open_fn=_open_part,
                ):
                    break
        return

    if not unresolved_only:
        yield from _read_error_records(
            fs, error_files, None, unresolved_only=False, parallel_map=_parallel_map
        )
        return

    succeeded: set[str] = set()
    for _path, done in _parallel_map(
        parts,
        lambda p: _read_file_with_retry(
            fs,
            p,
            _read_part_ids_from_file,
            _PARQUET_CORRUPT_ERRORS,
            propagate_io=True,
            log_prefix="read_errors",
            open_fn=_open_part,
        ),
    ):
        if done is not None:
            succeeded |= done

    yield from _read_error_records(
        fs, error_files, succeeded, unresolved_only=True, parallel_map=_parallel_map
    )
