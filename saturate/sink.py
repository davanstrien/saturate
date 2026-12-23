"""Sinks: where the Done stream lands.

The resume contract is one invariant (CONTRACT §3): an id returned by
success_ids() implies its record is durable; an id not returned implies
re-processing it is safe. Any object satisfying `success_ids/append/flush`
(duck-typed) is a sink; `ErrorSink` (`error_ids/append_error`), markers, and
telemetry hooks are optional.

ParquetSink — fixed-schema storage CONTRACT (success-only parts + authoritative JSONL
error sidecar + healing), composed over `_PartStore` in `saturate._store`.
`FileSink` lives in `saturate.file_sink` and is re-exported here for compatibility.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

import pyarrow as pa
import pyarrow.parquet as pq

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
    _LegacyLayoutError,
    _SchemaMismatchError,
)
from ._protocol import (
    cap_error as cap_error,
)
from ._protocol import (
    sink_hooks as sink_hooks,
)
from ._store import (
    _RETRY_HINT_SIDECAR,
    _check_no_legacy_layout,
    _check_no_other_format,
    _error_file_key,
    _list_error_files,
    _list_parts,
    _open_part_read,
    _parallel_map,
    _PartStore,
    _read_error_records,
    _read_file_with_retry,
    _scan_error_ids,
    _scan_part_ids,
    _validate_row_args,
)
from ._store import (
    COMPLETIONS_DIR as COMPLETIONS_DIR,
)
from ._store import (
    DEFAULT_FLUSH_BYTES as DEFAULT_FLUSH_BYTES,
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
    read_errors as read_errors,
)
from ._store import (
    read_existing_ids as read_existing_ids,
)
from ._store import (
    read_output as read_output,
)
from .file_sink import FileSink as FileSink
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


class ArrowSchemaLike(Protocol):
    """Any schema carrier exposing `.arrow_schema` (e.g. `datasets.Features`), duck-typed."""

    @property
    def arrow_schema(self) -> pa.Schema: ...


SchemaInput: TypeAlias = pa.Schema | ArrowSchemaLike | Mapping[str, type | pa.DataType]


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


def _check_part_columns(schema: pa.Schema) -> None:
    """Validate required columns of a Parquet part schema; reject duplicates and legacy `error`."""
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


def _read_part_ids_from_pf(
    pf: pq.ParquetFile,
    *,
    path: str = "",
    expected_schema: pa.Schema | None = None,
) -> set[str]:
    """Read validated `id` values synchronously from an open `ParquetFile`, optionally checking
    the footer schema against `expected_schema` on the same open handle."""
    schema = pf.schema_arrow
    _check_part_columns(schema)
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

    Flushes are triggered inside `append()`/`append_error()` by `flush_every` rows (default 1000),
    `flush_bytes` buffered Arrow/error bytes (default 128 MiB; `None` disables), buffered encoded
    error bytes reaching 16 MiB (`ERROR_FLUSH_BYTES`), or the oldest buffered row reaching
    `flush_interval_s` (`None` uses 10 s locally / 60 s remotely; `0` disables age flushing).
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
        """`create=False` opens an existing output without creating a repo, bucket, or directory
        upfront; a missing output reads as empty (`success_ids()` / `error_ids()`)."""
        resolved: pa.Schema | None = None
        parquet_schema: pa.Schema | None = None

        def _validate_schema() -> None:
            nonlocal resolved, parquet_schema
            resolved = _resolve_schema(schema)
            parquet_schema = _parquet_roundtrip_schema(resolved)

        self._store = _PartStore(
            "ParquetSink",
            outdir,
            ".parquet",
            ".jsonl",
            flush_every=flush_every,
            flush_bytes=flush_bytes,
            flush_interval_s=flush_interval_s,
            create=create,
            read_workers=read_workers,
            encode_part=lambda batches: _parquet_bytes(pa.Table.from_batches(batches, schema=self._schema)),
            check_existing=self._check_existing_schema,
            before_open=_validate_schema,
        )
        assert resolved is not None and parquet_schema is not None
        self._schema: pa.Schema = resolved
        self._parquet_schema: pa.Schema = parquet_schema
        self._payload_order: tuple[str, ...] = tuple(n for n in resolved.names if n != "id")
        self._has_non_nullable: bool = has_non_nullable(pa.schema([f for f in resolved if f.name != "id"]))
        self._has_temporal: bool = any(has_temporal_leaf(f.type) for f in resolved)

    @property
    def fs(self) -> Any:
        return self._store.fs

    @property
    def root(self) -> str:
        return self._store.root

    @property
    def flush_every(self) -> int:
        return self._store.flush_every

    @property
    def flush_bytes(self) -> int | None:
        return self._store.flush_bytes

    @property
    def flush_interval_s(self) -> float:
        return self._store.flush_interval_s

    @property
    def read_workers(self) -> int:
        return self._store.read_workers

    @property
    def telemetry_every_ticks(self) -> int:
        return self._store.telemetry_every_ticks

    @property
    def rows_written(self) -> int:
        return self._store.rows_written

    def success_ids(self) -> set[str]:
        """Scan `part-*.parquet` ONLY (validating `_manifest/`, mixed `.jsonl`, and each valid
        part's footer schema against this sink's declared schema on the same open handle).
        Corrupt parts are warned and skipped; schema mismatches, legacy pre-0.5 layouts, mixed
        Parquet+JSONL directories, and exhausted operational I/O failures raise."""
        self._store.checked = False
        done, _ = _scan_existing(
            self._store.fs,
            self._store.root,
            local=self._store.local,
            read_workers=self._store.read_workers,
            expected_schema=self._parquet_schema,
            retry_errors=True,
        )
        self._store.checked = True
        return done

    def error_ids(self) -> set[str]:
        """Scan `__saturate/errors/err-*.jsonl` directly and return all recorded failure IDs."""
        return self._store.error_ids()

    def _check_existing_schema(self) -> None:
        """Verify existing on-disk part footers match `self._parquet_schema` once before the first
        write when `success_ids()` was not called first (footer-only; 0 ID rows read)."""
        try:
            parts = _list_parts(self._store.fs, self._store.root)
        except FileNotFoundError:
            return
        _check_no_legacy_layout(self._store.fs, self._store.root)
        _check_no_other_format(self._store.fs, self._store.root, ".jsonl", "ParquetSink")

        def _open_part(path: str) -> Any:
            return _open_part_read(self._store.fs, path, local=self._store.local)

        def _check_footer(f: Any, path: str) -> bool:
            schema = pq.ParquetFile(f, pre_buffer=False).schema_arrow
            _check_part_columns(schema)
            _check_part_schema(path, schema, self._parquet_schema)
            return True

        for _path, _ in _parallel_map(
            parts,
            lambda p: _read_file_with_retry(
                self._store.fs,
                p,
                lambda f, _p=p: _check_footer(f, _p),
                _PARQUET_CORRUPT_ERRORS,
                log_prefix="schema-check",
                open_fn=_open_part,
                fatal_errors=_PARQUET_FATAL_ERRORS,
            ),
            workers=self._store.read_workers,
        ):
            pass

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
        return table.to_batches()[0], max(1, table.nbytes) if self._store.flush_bytes is not None else 0

    def append(self, id: str, row: dict[str, Any], /) -> None:
        self._store.check_not_pending()
        try:
            valid_id, valid_row = _validate_row_args(id, row, sink_name="ParquetSink")
            stored, est = self._validate_and_size(valid_id, valid_row)
        except (MemoryError, pa.ArrowMemoryError, pa.ArrowCancelled):
            raise
        except (ValueError, TypeError, OverflowError) as e:
            raise RowRejected(str(e)) from e
        if self._store.buffer_success(stored, est):
            self.flush()

    def append_error(self, id: str, error: str, /) -> None:
        if self._store.buffer_error(id, error):
            self.flush()

    def buffered_since(self) -> float | None:
        return self._store.buffered_since()

    def flush(self) -> None:
        self._store.flush()

    def close(self) -> None:
        """Flush any remaining buffered rows."""
        self.flush()

    def begin_run(self, shard: Shard) -> None:
        """Start a new run on `shard`, refusing reuse while unpublished rows remain."""
        self._store.begin_run(shard)

    def write_marker(self, shard: Shard) -> None:
        self._store.write_marker(shard)

    def write_stats(self, shard: Shard, stats_json: str) -> None:
        self._store.write_stats(shard, stats_json)

    def write_telemetry(self, shard: Shard, lines: list[str]) -> None:
        self._store.write_telemetry(shard, lines)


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

    def _open_part(path: str) -> Any:
        return _open_part_read(fs, path, local=local)

    done = _scan_part_ids(
        fs,
        parts,
        lambda f, p: _read_part_ids_from_file(f, path=p, expected_schema=expected_schema),
        _PARQUET_CORRUPT_ERRORS,
        read_workers=read_workers,
        log_prefix="resume",
        sink_name="ParquetSink",
        open_fn=_open_part,
        fatal_errors=_PARQUET_FATAL_ERRORS,
    )

    if retry_errors:
        return done, set()
    failed = _scan_error_ids(fs, root, read_workers=read_workers, sink_name="ParquetSink")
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
                _check_part_columns(table.schema)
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

    def _open_part(path: str) -> Any:
        return _open_part_read(fs, path, local=local)

    if not error_files:
        if parts:
            # No JSONL sidecars yet: inspect one valid part footer (0 columns read) so a legacy
            # 0.4.0 inline-error directory raises ValueError instead of silently yielding nothing.
            def _check_footer(f: Any) -> bool:
                _check_part_columns(pq.ParquetFile(f, pre_buffer=False).schema_arrow)
                return True

            for p in parts:
                if _read_file_with_retry(
                    fs,
                    p,
                    _check_footer,
                    _PARQUET_CORRUPT_ERRORS,
                    log_prefix="read_errors",
                    open_fn=_open_part,
                    fatal_errors=_PARQUET_FATAL_ERRORS,
                ):
                    break
        return

    if not unresolved_only:
        yield from _read_error_records(fs, error_files, None, unresolved_only=False)
        return

    succeeded = _scan_part_ids(
        fs,
        parts,
        lambda f, _p: _read_part_ids_from_file(f),
        _PARQUET_CORRUPT_ERRORS,
        log_prefix="read_errors",
        open_fn=_open_part,
        fatal_errors=_PARQUET_FATAL_ERRORS,
    )

    yield from _read_error_records(fs, error_files, succeeded, unresolved_only=True)
