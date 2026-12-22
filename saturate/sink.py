"""Sinks: where the Done stream lands.

The resume contract is one invariant (CONTRACT §3): an id returned by
existing_ids() implies its record is durable; an id not returned implies
re-processing it is safe. Any object satisfying `existing_ids/append/flush`
(duck-typed) is a sink; markers and telemetry hooks are optional. A sink that offers
`write_telemetry(shard, lines)` receives the run's cumulative tick lines repeatedly
(periodically from a worker thread, once more at exit): implement it as a whole-file
rewrite, never an append, and keep it independent of the append/flush state.

ParquetSink — fixed-schema storage CONTRACT (success-only parts + authoritative JSONL
error sidecar + healing). FileSink lives in saturate.file_sink and is re-exported
here for compatibility.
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
from collections.abc import Callable, Generator, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

from . import settings
from ._protocol import (
    _TRUNCATION_MARKER as _TRUNCATION_MARKER,
)
from ._protocol import (
    MAX_ERROR_BYTES as MAX_ERROR_BYTES,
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
    error_row as error_row,
)
from ._protocol import (
    sink_hooks as sink_hooks,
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
    check_python_types,
    has_dictionary_leaf,
    has_non_nullable,
    has_temporal_leaf,
    outside_declared,
    validate_parquet_schema,
)
from .settings import Setting

if TYPE_CHECKING:
    from saturate.writer import drain as drain

log = logging.getLogger(__name__)


# Everything saturate writes beside the data parts lives under one directory whose name starts
# with "__": datasets' loader and pyarrow's dataset reader both skip such paths, so
# load_dataset(out) and pq.read_table(out) see the success parts alone (CONTRACT §1).
SIDECAR_DIR = "__saturate"
_LEGACY_MANIFEST_DIR = "_manifest"  # pre-0.5.0 layout: detected loudly, never read or written
ERRORS_DIR = f"{SIDECAR_DIR}/errors"
COMPLETIONS_DIR = f"{SIDECAR_DIR}/completions"
TELEMETRY_DIR = f"{SIDECAR_DIR}/telemetry"

ERROR_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB actual encoded JSONL bytes per error file
_ERR_META_RE = re.compile(r"-n(?P<count>\d+)-b(?P<nbytes>\d+)\.jsonl$")

LOCAL_FLUSH_INTERVAL_S = 10.0  # a local output's oldest buffered row is written within this
REMOTE_FLUSH_INTERVAL_S = 60.0  # a remote output's: each write there is a slow commit or upload
DEFAULT_FLUSH_BYTES = 128 * 1024 * 1024  # 128 MiB soft part-size threshold (not a process RAM bound)
_FLUSH_BYTES_SETTING = Setting("flush_bytes", whole=True, low=1, optional=True)
_FLUSH_INTERVAL_SETTING = settings.seconds("flush_interval_s", optional=True)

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
_MISSING_SCHEMA_MSG = (
    "ParquetSink requires schema=... — e.g. ParquetSink('out/', schema={'text': str}) "
    "or a pa.Schema / datasets.Features"
)
_NO_ATTR = object()


class _CorruptErrorFile(ValueError):
    """Raised strictly for malformed JSONL bytes, schema violations, or framing mismatches."""


_LEGACY_ERROR_COL_MSG = (
    "part contains a legacy pre-0.5.0 'error' column; "
    "finish or read it with saturate 0.4.x, or write 0.5.0 output to a new directory"
)
_ERR_TS_RE = re.compile(r"^err-(\d+)-(\d+)-")


class ArrowSchemaLike(Protocol):
    """Any schema carrier exposing `.arrow_schema` (e.g. `datasets.Features`), duck-typed."""

    @property
    def arrow_schema(self) -> pa.Schema: ...


SchemaInput: TypeAlias = pa.Schema | ArrowSchemaLike | Mapping[str, type | pa.DataType]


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


def _shorthand_arrow_type(name: str, val: object) -> pa.DataType:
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
        f"ParquetSink: unsupported schema type for {name!r}: {val!r}; "
        "supported types are str, int, float, bool, bytes, or a pyarrow.DataType "
        "such as pa.list_(pa.string())"
    )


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
    except (pa.ArrowException, NotImplementedError, TypeError, ValueError) as e:
        raise ValueError(f"ParquetSink: cannot materialize rows for this schema: {e}") from e
    return resolved


def _str_bytes(s: str) -> int:
    """UTF-8 byte length of `s` (O(1) fast path for ASCII and large non-ASCII strings)."""
    if s.isascii():
        return len(s)
    if len(s) <= 65536:
        return len(s.encode("utf-8", "surrogatepass"))
    return max(len(s) * 2, sys.getsizeof(s) - 80)


def _safe_error_record_bytes(id_: str, err: str) -> int:
    """Failure-safe byte weight of a capped error record buffered for the JSONL sidecar."""
    try:
        return 64 + _str_bytes(id_) + _str_bytes(err)
    except Exception:
        return 64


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


def _is_local_fs(fs) -> bool:
    proto = getattr(fs, "protocol", ())  # fsspec: a str or a tuple of aliases — match exactly
    protos = set(proto) if isinstance(proto, (tuple, list)) else {proto}
    return "file" in protos


def _open_part_read(fs, path: str, *, local: bool):
    """Open a Parquet part for footer + `id`-column reads, disabling read-ahead buffering on
    remote stores so only the needed byte ranges are fetched."""
    if local:
        return fs.open(path, "rb")
    try:
        return fs.open(path, "rb", cache_type="none")
    except TypeError as e:
        if "cache_type" not in str(e) and "unexpected keyword" not in str(e):
            raise
        return fs.open(path, "rb")


def _check_no_legacy_layout(fs, root: str) -> None:
    """Fail loudly on pre-0.5.0 `_manifest/` layouts."""
    if _glob_or_empty(fs, f"{root}/{_LEGACY_MANIFEST_DIR}/*") or (
        _is_local_fs(fs) and os.path.exists(f"{root}/{_LEGACY_MANIFEST_DIR}")
    ):
        raise _LegacyLayoutError(
            f"{root!r} contains a legacy pre-0.5.0 '_manifest/' directory; "
            "use saturate 0.4.x to read/finish it or write 0.5.0 output to a new directory"
        )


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
    f,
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


def _read_file_with_retry(
    fs,
    path: str,
    reader,
    corrupt_errors: tuple[type[BaseException], ...],
    *,
    attempts: int = 3,
    propagate_io: bool = True,
    log_prefix: str = "",
    open_fn: Callable[[str], Any] | None = None,
):
    """Open `path` and run `reader(file)`. Demonstrably corrupt bytes (`corrupt_errors`) warn
    and return None immediately. Legacy layout, schema mismatch, and resource errors always
    propagate. Transient operational errors retry up to `attempts`; when exhausted (or
    non-retryable like PermissionError), either raise (`propagate_io=True` for authoritative
    files) or warn and return None."""
    prefix = f"{log_prefix}: " if log_prefix else ""
    opener = (lambda p: fs.open(p, "rb")) if open_fn is None else open_fn
    for i in range(attempts):
        try:
            with opener(path) as f:
                return reader(f)
        except (
            MemoryError,
            pa.ArrowMemoryError,
            pa.ArrowCancelled,
            _LegacyLayoutError,
            _SchemaMismatchError,
        ):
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


def _error_file_key(path: str) -> tuple[int, int, int, str]:
    """Chronological sort key for `err-*.jsonl` sidecar files."""
    base = path.rsplit("/", 1)[-1]
    match = _ERR_TS_RE.match(base)
    if match is not None:
        return (0, int(match.group(1)), int(match.group(2)), base)
    return (1, 0, 0, base)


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
    error_chunks: list[_ErrorChunk]
    label: str
    part_written: bool = False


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
        checked_bytes = settings.coerce("ParquetSink", (_FLUSH_BYTES_SETTING,), {"flush_bytes": flush_bytes})[
            "flush_bytes"
        ]
        settings.check("ParquetSink", (_FLUSH_INTERVAL_SETTING,), {"flush_interval_s": flush_interval_s})
        checked_interval = settings.native(
            "ParquetSink", _FLUSH_INTERVAL_SETTING, flush_interval_s, allow_zero_underflow=False
        )
        resolved = _resolve_schema(schema)
        parquet_schema = _parquet_roundtrip_schema(resolved)

        import fsspec

        self.fs, self.root = fsspec.url_to_fs(os.fspath(outdir))
        proto = getattr(self.fs, "protocol", ())  # fsspec: a str or a tuple of aliases — match exactly
        protos = set(proto) if isinstance(proto, (tuple, list)) else {proto}
        local = _is_local_fs(self.fs)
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
        self._schema: pa.Schema = resolved
        self._parquet_schema: pa.Schema = parquet_schema
        self._payload_order: tuple[str, ...] = tuple(n for n in resolved.names if n != "id")
        self._has_non_nullable: bool = has_non_nullable(pa.schema([f for f in resolved if f.name != "id"]))
        self._has_temporal: bool = any(has_temporal_leaf(f.type) for f in resolved)
        self._has_dictionary: bool = any(has_dictionary_leaf(f.type) for f in resolved)
        self._schema_checked: bool = False
        self._buf: list[pa.RecordBatch | tuple[str, str]] = []
        self._buf_weights: list[int] = []  # per-row byte weights parallel to _buf
        self._buf_bytes: int = 0
        self._buf_since: float | None = None  # monotonic time of the oldest buffered row
        self._pending: _PendingFlush | None = None  # stable pending flush for idempotent retries
        self._seq = 0  # per-sink flush counter: sorted(names) == write order on ms collisions
        self._telemetry_names: dict[int, str] = {}  # shard rank -> this run's telemetry file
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

    def existing_ids(self, retry_errors: bool = False) -> set[str]:
        """Exact resume scan: reads `id` projections directly from `part-*.parquet` (verifying
        each valid part's footer schema against this sink's declared schema on the same open
        handle) and reads `__saturate/errors/err-*.jsonl` independently. Corrupt parts and
        corrupt JSONL files are warned and skipped; schema mismatches, legacy pre-0.5 layouts,
        and exhausted operational I/O failures raise."""
        self._schema_checked = False
        done, error_only = _scan_existing(
            self.fs,
            self.root,
            local=self._local,
            read_workers=self.read_workers,
            expected_schema=self._parquet_schema,
        )
        self._schema_checked = True
        self.error_only_ids = error_only
        return done if retry_errors else done | error_only

    def _check_existing_schema(self) -> None:
        """Verify existing on-disk part footers match `self._parquet_schema` once before the first
        write when `existing_ids()` was not called first (footer-only; 0 ID rows read)."""
        try:
            parts = _list_parts(self.fs, self.root)
        except FileNotFoundError:
            self._schema_checked = True
            return
        _check_no_legacy_layout(self.fs, self.root)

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

    def _validate_and_size(self, record: dict[str, Any]) -> tuple[pa.RecordBatch, int]:
        """Validate a success record against `self._schema` and materialize an immutable 1-row
        Arrow `RecordBatch` plus its Arrow byte size so buffered rows are detached from caller
        mutations and normalized before flush."""
        id_ = record["id"]
        payload = _success_payload(record)
        missing = [name for name in self._payload_order if name not in payload]
        if missing:
            raise ValueError(
                f"ParquetSink: record {id_!r} is missing declared field(s): {missing} "
                "(explicit None is allowed for nullable fields)"
            )
        extra = outside_declared(payload, self._schema)
        if extra:
            raise ValueError(
                f"ParquetSink: fields outside the declared schema: {extra}; declare them or omit them"
            )
        check_python_types(payload, self._schema)
        try:
            table = pa.Table.from_pylist([payload], schema=self._schema)
        except (pa.ArrowException, NotImplementedError) as e:
            raise ValueError(str(e)) from e
        if self._has_non_nullable:
            check_non_nullable(table)
        if self._has_temporal:
            check_python_materializable(table)
        return table.to_batches()[0], max(1, table.nbytes)

    def append(self, record: dict) -> None:
        if self._pending is not None:
            raise RuntimeError(
                "ParquetSink has an unacknowledged failed flush; "
                "call flush() to retry before appending more rows"
            )
        if not isinstance(record, dict):
            raise TypeError(f"ParquetSink: record must be a dict, got {type(record).__name__}")
        err = record.get("error")
        if err is not None and not isinstance(err, str):
            raise TypeError(f"ParquetSink: record error must be str or None, got {type(err).__name__}")
        track_bytes = self.flush_bytes is not None
        if err is not None:
            id_, _ = _validate_record_keys(record)
            capped = cap_error(err)
            stored: pa.RecordBatch | tuple[str, str] = (id_, capped)
            est = _safe_error_record_bytes(id_, capped) if track_bytes else 0
        else:
            try:
                _validate_record_keys(record)
                stored, nbytes = self._validate_and_size(record)
            except (ValueError, TypeError, OverflowError) as e:
                raise RowRejected(str(e)) from e
            est = nbytes if track_bytes else 0
        if not self._buf:
            self._buf_since = time.monotonic()
        self._buf.append(stored)
        self._buf_weights.append(est)
        self._buf_bytes += est
        if self._flush_due():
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
            if self._has_dictionary and len(good_batches) > 1:
                # PyArrow's ParquetWriter / combine_chunks fails (ArrowIndexError / segfault)
                # when unifying multi-chunk tables with nested dictionary columns under nullable
                # structs; rebuilding from the already-normalized 1-row batches produces a single
                # unified dictionary chunk cleanly.
                table = pa.Table.from_pylist(
                    [batch.to_pylist()[0] for batch in good_batches], schema=self._schema
                )
            else:
                table = pa.Table.from_batches(good_batches, schema=self._schema)
            part_name = f"part-{ms}-{seq:06d}-{uid}.parquet"
            part_bytes = _parquet_bytes(table)

        error_chunks = _encode_error_chunks(errors, ms, seq, uid) if errors else []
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
        self.rows_written += pending.row_count
        self._buf.clear()
        self._buf_weights.clear()
        self._buf_bytes = 0
        self._buf_since = None
        self._pending = None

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
        """Drop cached directory listings for this output's part and error paths via
        the public fsspec API without clearing unrelated Hub inputs on the shared HfFileSystem."""
        paths: list[str] = []
        if pending.part_name is not None:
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
        """Land part + error chunks in one Hub call: `batch_bucket_files` for buckets
        and `create_commit` for dataset repos (one commit instead of many)."""
        from huggingface_hub import CommitOperationAdd, HfApi

        kind, repo_id, prefix = target
        api = HfApi()

        def _repo_key(rel: str) -> str:
            return f"{prefix}/{rel}" if prefix else rel

        items: list[tuple[str | Path | bytes, str]] = []
        err_keys: list[str] = []
        part_keys: list[str] = []
        if pending.part_name is not None and not pending.part_written:
            assert pending.part_bytes is not None
            part_key = _repo_key(pending.part_name)
            items.append((pending.part_bytes, part_key))
            part_keys.append(part_key)
        for chunk in pending.error_chunks:
            if not chunk.written:
                err_key = _repo_key(f"{ERRORS_DIR}/{chunk.name}")
                items.append((chunk.data, err_key))
                err_keys.append(err_key)
        delete_keys = [*err_keys, *part_keys]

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
        # Map `op._should_ignore` back through the original `items` keys (not `op.path_in_repo`,
        # which huggingface_hub may normalize) because create_commit silently skips gitignored ops.
        ignored_keys = {
            key
            for (_payload, key), op in zip(items, ops, strict=True)
            if getattr(op, "_should_ignore", False)
        }
        if pending.part_name is not None and not pending.part_written:
            if _repo_key(pending.part_name) not in ignored_keys:
                pending.part_written = True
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
        self._write_file(path, data, attempts=attempts, cleanup_remote=True)

    def _write_file(self, path: str, data: bytes, attempts: int = 4, *, cleanup_remote: bool = True) -> None:
        """Shared atomic-local / retried-remote write path. Pass `cleanup_remote=False` when
        overwriting a sticky marker so an ambiguous remote failure cannot delete an earlier one."""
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
                if not self._local and cleanup_remote:
                    try:
                        self.fs.rm(path)
                    except Exception:
                        pass
                if not isinstance(e, Exception) or _is_non_retryable_write_error(e) or i + 1 == attempts:
                    raise
                log.warning(f"write failed, retrying ({i + 1}/{attempts - 1}): {path}: {e}")
                time.sleep(2**i)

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
        self._write_file(
            f"{self.root}/{COMPLETIONS_DIR}/shard-{shard[0]}.done",
            b"done",
            cleanup_remote=False,
        )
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
    schema: SchemaInput | None = None,
) -> Sink:
    """A string or Path is a ParquetSink (requires `schema=`); anything with
    existing_ids/append/flush passes through."""
    if isinstance(output, (str, Path)):
        if schema is None:
            raise ValueError(_MISSING_SCHEMA_MSG)
        return ParquetSink(str(output), schema, flush_every)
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


def _scan_existing(
    fs,
    root: str,
    *,
    local: bool,
    read_workers: int = 16,
    expected_schema: pa.Schema | None = None,
) -> tuple[set[str], set[str]]:
    """Scan `part-*.parquet` directly (footer + `id` column only) and `__saturate/errors/err-*.jsonl`.
    Returns `(done_ids, error_only_ids)`. Missing `root` returns empty sets."""
    try:
        parts = _list_parts(fs, root)
    except FileNotFoundError:
        return set(), set()
    _check_no_legacy_layout(fs, root)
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

    error_files = _list_error_files(fs, root)
    if len(error_files) > 1000:
        log.info(
            f"resume: reading {len(error_files)} error files "
            "(fewer, larger flushes: raise flush_every, flush_bytes, or flush_interval_s on ParquetSink)"
        )
    failed: set[str] = set()
    for _path, err_ids in _parallel_map(
        error_files,
        lambda p: _read_file_with_retry(
            fs,
            p,
            lambda f: _parse_error_stream_ids(f, p),
            (_CorruptErrorFile,),
            propagate_io=True,
            log_prefix="resume",
        ),
        workers=read_workers,
    ):
        if err_ids is not None:
            failed |= err_ids

    return done, failed - done


def _read_existing_id_sets(out_uri: str | Path, *, read_workers: int = 16) -> tuple[set[str], set[str]]:
    """Return `(done_ids, error_only_ids)` for a Parquet output directory without creating it."""
    import fsspec

    fs, root = fsspec.url_to_fs(os.fspath(out_uri))
    return _scan_existing(fs, root, local=_is_local_fs(fs), read_workers=read_workers)


def read_existing_ids(out_uri: str | Path, *, retry_errors: bool = False, read_workers: int = 16) -> set[str]:
    """Return the ids a resume skips in a Parquet output directory, without creating it."""
    done, error_only = _read_existing_id_sets(out_uri, read_workers=read_workers)
    return done if retry_errors else done | error_only


def _part_durability_reason(fs, part_path: str, *, local: bool) -> str | None:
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


def read_output(out_uri: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Read successful rows from a saturate output dir as `(id, row)` pairs.

    Last success in part-file order wins for each ID. Holds every successful `id -> record`
    in memory before yielding (~1M-row comfort).

    No-split-brain guarantee: demonstrably corrupt parts are logged and skipped (matching
    resume), while any part whose `id` projection is readable by resume raises `RuntimeError`
    with the part path, PyArrow version, and cause instead of silently dropping rows. Legacy
    pre-0.5 layouts (`_manifest/` or parts with an `error` column) raise `ValueError`.
    Ambiguous I/O failures also raise."""
    import fsspec

    fs, root = fsspec.url_to_fs(os.fspath(out_uri))
    local = _is_local_fs(fs)
    try:
        parts = _list_parts(fs, root)
    except FileNotFoundError:
        return
    _check_no_legacy_layout(fs, root)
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

    Reads `__saturate/errors/err-*.jsonl` sidecars in chronological filename order.

    - `unresolved_only=True` (default): yields each failed ID that has no durable success once,
      with its latest diagnostic message (`set(dict(read_errors(out))) == existing_ids(out) -
      existing_ids(out, retry_errors=True)`).
    - `unresolved_only=False`: streams every historical failure attempt in chronological file
      order (and append order within each flush) with bounded memory, including IDs later healed
      by `retry_errors=True` and repeated failures for the same ID."""
    import fsspec

    fs, root = fsspec.url_to_fs(os.fspath(out_uri))
    local = _is_local_fs(fs)
    try:
        parts = _list_parts(fs, root)
    except FileNotFoundError:
        return
    _check_no_legacy_layout(fs, root)
    error_files = sorted(_list_error_files(fs, root), key=_error_file_key)

    def _load_err(path: str) -> list[tuple[str, str]] | None:
        return _read_file_with_retry(
            fs,
            path,
            lambda f: _parse_error_stream_records(f, path),
            (_CorruptErrorFile,),
            propagate_io=True,
            log_prefix="read_errors",
        )

    def _open_part(path: str):
        return _open_part_read(fs, path, local=local)

    if not unresolved_only:
        if not error_files and parts:
            # No JSONL sidecars yet: inspect one part footer (0 columns read) so a legacy 0.4.0
            # inline-error directory raises ValueError instead of silently yielding nothing.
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
        for _path, recs in _parallel_map(error_files, _load_err):
            if recs is not None:
                yield from recs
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

    latest: dict[str, str] = {}
    for _path, recs in _parallel_map(error_files, _load_err):
        if recs is not None:
            for id_, err in recs:
                latest[id_] = err
    for id_, err in latest.items():
        if id_ not in succeeded:
            yield id_, err
