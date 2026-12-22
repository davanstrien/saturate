"""Zero-pyarrow shared storage, error-sidecar, JSONL reader, and format-dispatch helpers.

Shared by `ParquetSink` and `JsonlSink` via plain concrete functions (no base-class
inheritance). Imports zero heavy I/O dependencies at module import time (`fsspec` and
`huggingface_hub` are imported lazily when storage is opened or flushed; `pyarrow` is
never imported here and is only loaded via `saturate.sink` when Parquet parts exist).
"""

from __future__ import annotations

import dataclasses
import errno
import glob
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
from typing import Any, Literal, NoReturn, TypeVar

from . import settings
from ._protocol import (
    Shard,
    _LegacyLayoutError,
    _SchemaMismatchError,
)
from .settings import Setting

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
_ERR_TS_RE = re.compile(r"^err-(\d+)-(\d+)-")

LOCAL_FLUSH_INTERVAL_S = 10.0  # a local output's oldest buffered row is written within this
REMOTE_FLUSH_INTERVAL_S = 60.0  # a remote output's: each write there is a slow commit or upload
DEFAULT_FLUSH_BYTES = 128 * 1024 * 1024  # 128 MiB soft part-size threshold (not a process RAM bound)
_FLUSH_EVERY_SETTING = Setting("flush_every", whole=True, low=1, optional=True)
_FLUSH_BYTES_SETTING = Setting("flush_bytes", whole=True, low=1, optional=True)
_FLUSH_INTERVAL_SETTING = settings.seconds("flush_interval_s", optional=True)

_NON_RETRYABLE_ERRNOS = frozenset(
    code
    for name in ("ENOSPC", "EDQUOT", "EACCES", "EPERM", "EROFS", "ENAMETOOLONG")
    if (code := getattr(errno, name, None)) is not None
)
_NON_RETRYABLE_HTTP = frozenset({400, 401, 403, 413, 422})

_RETRY_HINT_SIDECAR: str = (
    "Failures are recorded in __saturate/errors/; a plain re-run skips them. "
    "Inspect them with read_errors(output), fix the cause, then re-run with retry_errors=True."
)


class _CorruptErrorFile(ValueError):
    """Raised strictly for malformed error JSONL bytes, schema violations, or framing mismatches."""


class _CorruptJsonlPart(ValueError):
    """Raised strictly for malformed `part-*.jsonl` bytes, truncation, or record violations."""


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


def _coerce_flush_settings(
    sink_name: str,
    flush_every: int | None,
    flush_bytes: int | None,
    flush_interval_s: float | None,
) -> tuple[int, int | None, float | None]:
    """Validate and coerce flush settings before creating any output directory."""
    checked_every = settings.coerce(sink_name, (_FLUSH_EVERY_SETTING,), {"flush_every": flush_every})[
        "flush_every"
    ]
    checked_bytes = settings.coerce(sink_name, (_FLUSH_BYTES_SETTING,), {"flush_bytes": flush_bytes})[
        "flush_bytes"
    ]
    settings.check(sink_name, (_FLUSH_INTERVAL_SETTING,), {"flush_interval_s": flush_interval_s})
    checked_interval = settings.native(
        sink_name, _FLUSH_INTERVAL_SETTING, flush_interval_s, allow_zero_underflow=False
    )
    return (
        checked_every if checked_every is not None else 1000,
        checked_bytes,
        float(checked_interval) if checked_interval is not None else None,
    )


def _flush_due(
    buf_len: int,
    buf_bytes: int,
    buf_since: float | None,
    *,
    flush_every: int,
    flush_bytes: int | None,
    flush_interval_s: float,
    now: float | None = None,
    clock: Callable[[], float] | None = None,
) -> bool:
    """Enough rows buffered, enough buffered bytes, or the oldest buffered row older than
    `flush_interval_s` (`flush_interval_s <= 0` disables age-based flushing)."""
    if buf_len >= flush_every:
        return True
    if flush_bytes is not None and buf_bytes >= flush_bytes:
        return True
    if flush_interval_s <= 0 or buf_since is None:
        return False
    current = (clock() if clock is not None else time.monotonic()) if now is None else now
    return current - buf_since >= flush_interval_s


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


def _validate_id(id_: object, *, sink_name: str = "ParquetSink") -> str:
    """Require a non-empty valid UTF-8 string ID (matching CONTRACT §2 sharding)."""
    if not isinstance(id_, str) or not id_:
        raise ValueError(f"{sink_name}: record id must be a non-empty string, got {id_!r}")
    try:
        id_.encode("utf-8")
    except UnicodeEncodeError as e:
        raise ValueError(f"{sink_name}: record id is not valid UTF-8: {e}") from e
    return id_


def _validate_row_args(
    id_: object, row: Any, *, sink_name: str = "ParquetSink"
) -> tuple[str, dict[str, Any]]:
    """Validate `(id, row)` for `sink.append(id, row)` — non-empty UTF-8 `id`, `dict` payload
    with `str` keys, and no reserved `'id'` or `'error'` keys in `row`."""
    valid_id = _validate_id(id_, sink_name=sink_name)
    if not isinstance(row, dict):
        raise TypeError(f"{sink_name}: row must be a dict, got {type(row).__name__}")
    for key in row:
        if not isinstance(key, str):
            raise TypeError(f"{sink_name}: row keys must be str, got {type(key).__name__} ({key!r})")
    if "id" in row or "error" in row:
        reserved = [k for k in ("id", "error") if k in row]
        raise ValueError(
            f"{sink_name}: row must not contain reserved key(s) {reserved} "
            "(pass id as the first argument to append(id, row), and use append_error(id, error) for errors)"
        )
    return valid_id, row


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


def _is_local_fs(fs: Any) -> bool:
    proto = getattr(fs, "protocol", ())  # fsspec: a str or a tuple of aliases — match exactly
    protos = set(proto) if isinstance(proto, (tuple, list)) else {proto}
    return "file" in protos


def _open_store_fs(outdir: str | Path, *, create: bool) -> tuple[Any, str, bool, bool]:
    """Open an fsspec filesystem for `outdir`, optionally ensuring HF repos/buckets and dirs."""
    import fsspec

    fs, root = fsspec.url_to_fs(os.fspath(outdir))
    proto = getattr(fs, "protocol", ())  # fsspec: a str or a tuple of aliases — match exactly
    protos = set(proto) if isinstance(proto, (tuple, list)) else {proto}
    local = _is_local_fs(fs)
    hf_fs = False
    if "hf" in protos:
        try:
            from huggingface_hub import HfFileSystem

            hf_fs = isinstance(fs, HfFileSystem)
        except ImportError:
            pass
    if create and "hf" in protos and root.startswith(("datasets/", "buckets/")):
        parts = root.split("/")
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
                fs.invalidate_cache()
            except Exception as e:
                log.warning(f"could not ensure output repo {repo}: {e}")
    if create:
        try:
            fs.makedirs(root, exist_ok=True)
        except Exception:
            pass  # HfFileSystem: directories are implicit beyond the repo itself
    return fs, root, local, hf_fs


def _open_part_read(fs: Any, path: str, *, local: bool) -> Any:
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


def _strict_glob(fs: Any, pattern: str) -> list[str]:
    """Call `fs.glob(pattern, on_error='raise')` so directory permission/I/O failures surface
    instead of silently returning `[]` (fsspec defaults to `on_error='omit'`)."""
    try:
        return sorted(fs.glob(pattern, on_error="raise"))
    except TypeError as e:
        if "on_error" not in str(e) and "unexpected keyword" not in str(e):
            raise
        return sorted(fs.glob(pattern))


def _glob_or_empty(fs: Any, pattern: str) -> list[str]:
    """Sorted strict glob results, treating only a missing sidecar subdirectory as empty."""
    try:
        return _strict_glob(fs, pattern)
    except FileNotFoundError:
        return []


def _list_parts(fs: Any, root: str, suffix: str = ".parquet") -> list[str]:
    """The data parts of an output dir, in write order (the CONTRACT part-name pattern)."""
    return _strict_glob(fs, f"{glob.escape(root)}/part-*{suffix}")


def _list_jsonl_parts(fs: Any, root: str) -> list[str]:
    """The JSONL data parts of an output dir, in write order."""
    return _list_parts(fs, root, ".jsonl")


def _list_error_files(fs: Any, root: str) -> list[str]:
    """The error sidecar files of an output dir, in write order."""
    return _glob_or_empty(fs, f"{glob.escape(root)}/{ERRORS_DIR}/err-*.jsonl")


def _check_no_legacy_layout(fs: Any, root: str) -> None:
    """Fail loudly on pre-0.5.0 `_manifest/` layouts."""
    if _glob_or_empty(fs, f"{glob.escape(root)}/{_LEGACY_MANIFEST_DIR}/*") or (
        _is_local_fs(fs) and os.path.exists(f"{root}/{_LEGACY_MANIFEST_DIR}")
    ):
        raise _LegacyLayoutError(
            f"{root!r} contains a legacy pre-0.5.0 '_manifest/' directory; "
            "use saturate 0.4.x to read/finish it or write 0.5.0 output to a new directory"
        )


def _check_no_other_format(fs: Any, root: str, other_suffix: str, own_name: str) -> None:
    """Reject a directory that already contains parts of the other output format."""
    if _list_parts(fs, root, other_suffix):
        other_fmt = "JSONL" if other_suffix == ".jsonl" else "Parquet"
        raise ValueError(
            f"{own_name}: {root!r} already contains {other_fmt} parts (part-*{other_suffix}); "
            "keep each output format in its own directory"
        )


def _detect_output_format(fs: Any, root: str) -> tuple[Literal["parquet", "jsonl", "empty"], list[str]]:
    """Detect whether `root` holds Parquet parts, JSONL parts, or neither; fail loudly on legacy
    `_manifest/` or mixed Parquet+JSONL directories. Propagates `FileNotFoundError` if `root` is missing."""
    pq_parts = _list_parts(fs, root, ".parquet")
    _check_no_legacy_layout(fs, root)
    jsonl_parts = _list_parts(fs, root, ".jsonl")
    if pq_parts and jsonl_parts:
        raise ValueError(
            f"{root!r} contains both Parquet (part-*.parquet) and JSONL (part-*.jsonl) parts; "
            "keep each output format in its own directory"
        )
    if pq_parts:
        return "parquet", pq_parts
    if jsonl_parts:
        return "jsonl", jsonl_parts
    return "empty", []


def _read_file_with_retry(
    fs: Any,
    path: str,
    reader: Callable[[Any], Any],
    corrupt_errors: tuple[type[BaseException], ...],
    *,
    attempts: int = 3,
    log_prefix: str = "",
    open_fn: Callable[[str], Any] | None = None,
    fatal_errors: tuple[type[BaseException], ...] = (),
) -> Any:
    """Open `path` and run `reader(file)`. Demonstrably corrupt bytes (`corrupt_errors`) warn
    and return None immediately. Legacy layout, schema mismatch, and resource errors always
    propagate. Transient operational errors retry up to `attempts`, then raise (non-retryable
    errors like PermissionError fail fast)."""
    prefix = f"{log_prefix}: " if log_prefix else ""
    opener = (lambda p: fs.open(p, "rb")) if open_fn is None else open_fn
    fatal = (MemoryError, _LegacyLayoutError, _SchemaMismatchError, *fatal_errors)
    for i in range(attempts):
        try:
            with opener(path) as f:
                return reader(f)
        except fatal:
            raise
        except corrupt_errors as e:
            log.warning(f"{prefix}skipping unreadable {path}: {e}")
            return None
        except Exception as e:
            if _is_non_retryable_write_error(e) or i + 1 >= attempts:
                raise
            time.sleep(0.5 * 2**i)
    return None


def _error_file_key(path: str) -> tuple[int, int, int, str]:
    """Chronological sort key for `err-*.jsonl` sidecar files."""
    base = path.rsplit("/", 1)[-1]
    match = _ERR_TS_RE.match(base)
    if match is not None:
        return (0, int(match.group(1)), int(match.group(2)), base)
    return (1, 0, 0, base)


def _parse_error_stream(raw_file: Any, path: str, on_record: Callable[[str, str], None]) -> None:
    """Stream one JSONL error file, validating every line and framing before returning.

    Raises `_CorruptErrorFile` strictly for malformed bytes, invalid JSON/fields, or framing
    mismatches; operational I/O errors from `raw_file` iteration propagate untouched."""
    meta = _ERR_META_RE.search(path.rsplit("/", 1)[-1])
    count = 0
    total_bytes = 0
    for raw_line in raw_file:
        if not raw_line.endswith(b"\n"):
            raise _CorruptErrorFile("missing trailing newline (truncated error file)")
        total_bytes += len(raw_line)
        count += 1
        try:
            obj = json.loads(raw_line.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("error record is not a JSON object")
            id_ = _validate_id(obj.get("id"), sink_name="saturate")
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


def _parse_error_stream_ids(raw_file: Any, path: str) -> set[str]:
    """Stream one JSONL error file, validate framing, and retain only IDs (dropping diagnostics)."""
    seen: set[str] = set()
    _parse_error_stream(raw_file, path, lambda id_, _err: seen.add(id_))
    return seen


def _parse_error_stream_records(raw_file: Any, path: str) -> list[tuple[str, str]]:
    """Stream one JSONL error file, validate framing, and return `(id, error)` pairs."""
    records: list[tuple[str, str]] = []
    _parse_error_stream(raw_file, path, lambda id_, err: records.append((id_, err)))
    return records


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


def _make_pending_flush(
    row_count: int,
    part_bytes: bytes | None,
    part_suffix: str,
    errors: list[tuple[str, str]],
    ms: int,
    seq: int,
    uid: str,
    *,
    max_chunk_bytes: int | None = None,
) -> _PendingFlush:
    """Build an immutable `_PendingFlush` with stable part and error-chunk filenames."""
    part_name = f"part-{ms}-{seq:06d}-{uid}{part_suffix}" if part_bytes is not None else None
    error_chunks = (
        _encode_error_chunks(errors, ms, seq, uid, max_chunk_bytes=max_chunk_bytes) if errors else []
    )
    label = part_name or (error_chunks[0].name if error_chunks else f"flush-{seq:06d}")
    return _PendingFlush(
        row_count=row_count,
        part_name=part_name,
        part_bytes=part_bytes,
        error_chunks=error_chunks,
        label=label,
    )


def _reject_json_constant(val: str) -> NoReturn:
    raise ValueError(f"invalid JSON constant: {val!r}")


def _parse_jsonl_part_stream(raw_file: Any, on_record: Callable[[str, dict[str, Any]], None]) -> None:
    """Strictly stream one `part-*.jsonl` file in binary mode.

    Raises `_CorruptJsonlPart` for invalid UTF-8, truncated lines (missing trailing `\\n`),
    empty files, non-object JSON, `NaN`/`Infinity` constants, inline `'error'` keys, or
    missing/invalid `'id'`. Operational I/O errors from `raw_file` iteration propagate untouched."""
    count = 0
    for raw_line in raw_file:
        if not raw_line.endswith(b"\n"):
            raise _CorruptJsonlPart("missing trailing newline (truncated JSONL part)")
        count += 1
        try:
            obj = json.loads(raw_line.decode("utf-8"), parse_constant=_reject_json_constant)
            if not isinstance(obj, dict):
                raise ValueError("JSONL part record is not a JSON object")
            if "error" in obj:
                raise ValueError("JSONL part record must not contain reserved 'error' key")
            id_ = _validate_id(obj.get("id"), sink_name="JsonlSink")
        except (ValueError, TypeError, UnicodeDecodeError) as exc:
            raise _CorruptJsonlPart(str(exc)) from exc
        on_record(id_, obj)
    if count == 0:
        raise _CorruptJsonlPart("empty JSONL part file")


def _parse_jsonl_part_ids(raw_file: Any) -> set[str]:
    """Validate an entire `part-*.jsonl` file and return its ID set only if every line is valid."""
    seen: set[str] = set()
    _parse_jsonl_part_stream(raw_file, lambda id_, _obj: seen.add(id_))
    return seen


def _parse_jsonl_part_records(raw_file: Any) -> dict[str, dict[str, Any]]:
    """Validate an entire `part-*.jsonl` file and return latest `id -> record` if every line is valid."""
    part_best: dict[str, dict[str, Any]] = {}

    def _collect(id_: str, obj: dict[str, Any]) -> None:
        part_best[id_] = obj

    _parse_jsonl_part_stream(raw_file, _collect)
    return part_best


_T = TypeVar("_T")
_U = TypeVar("_U")


def _parallel_map(
    items: list[_U],
    fn: Callable[[_U], _T],
    workers: int = 16,
    *,
    executor_cls: type[ThreadPoolExecutor] = ThreadPoolExecutor,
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
    with executor_cls(pool_size) as ex:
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


def _hf_target(root: str, hf_fs: bool) -> tuple[str, str, str] | None:
    """`(kind, repo_id, prefix)` for a real HfFileSystem bucket or dataset root, else None.
    Explicit `@revision` paths fall back to the generic fsspec writer."""
    if not hf_fs:
        return None
    parts = root.strip("/").split("/")
    if len(parts) < 3 or parts[0] not in ("buckets", "datasets") or not parts[1] or not parts[2]:
        return None
    if "@" in parts[1] or "@" in parts[2]:
        return None
    return parts[0], f"{parts[1]}/{parts[2]}", "/".join(parts[3:])


def _invalidate_hf_cache(fs: Any, root: str, pending: _PendingFlush) -> None:
    """Drop cached directory listings for this output's part and error paths via
    the public fsspec API without clearing unrelated Hub inputs on the shared HfFileSystem."""
    paths: list[str] = []
    if pending.part_name is not None:
        paths.append(f"{root}/{pending.part_name}")
    for chunk in pending.error_chunks:
        paths.append(f"{root}/{ERRORS_DIR}/{chunk.name}")
    for path in paths:
        try:
            fs.invalidate_cache(path)
        except Exception:
            fs.invalidate_cache()
            return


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


def _with_write_retries(
    fn: Callable[[], _T],
    label: str,
    *,
    attempts: int = 4,
    on_attempt_failed: Callable[[], None] | None = None,
) -> _T:
    """Retry transient write failures with 1s, 2s, 4s... backoff; fail fast on deterministic
    storage errors (ENOSPC, 413, permission denied) and BaseExceptions."""
    for i in range(attempts):
        try:
            return fn()
        except BaseException as e:
            if on_attempt_failed is not None:
                on_attempt_failed()
            if not isinstance(e, Exception) or _is_non_retryable_write_error(e) or i + 1 >= attempts:
                raise
            log.warning(f"write failed, retrying ({i + 1}/{attempts - 1}): {label}: {e}")
            time.sleep(2**i)
    raise AssertionError("unreachable")  # pragma: no cover


def _write_file(
    fs: Any,
    local: bool,
    path: str,
    data: bytes,
    attempts: int = 4,
    *,
    cleanup_remote: bool = True,
) -> None:
    """Shared atomic-local / retried-remote write path. Pass `cleanup_remote=False` when
    overwriting a sticky marker so an ambiguous remote failure cannot delete an earlier one."""

    def _write_once() -> None:
        if local:  # a kill mid-write must not leave a truncated file under its real name
            parent, base = os.path.split(path)
            tmp_name = f".{base}.{uuid.uuid4().hex[:8]}.tmp"
            tmp = f"{parent}/{tmp_name}" if parent else tmp_name
            try:
                with fs.open(tmp, "wb") as f:
                    _write_all(f, data)
                os.replace(tmp, path)
            finally:
                if fs.exists(tmp):
                    fs.rm(tmp)
        else:  # remote object stores publish a file only when it is closed
            with fs.open(path, "wb") as f:
                _write_all(f, data)

    def _cleanup_remote() -> None:
        try:
            fs.rm(path)
        except Exception:
            pass

    _with_write_retries(
        _write_once,
        path,
        attempts=attempts,
        on_attempt_failed=_cleanup_remote if (not local and cleanup_remote) else None,
    )


def _write_hf_flush(
    fs: Any,
    root: str,
    target: tuple[str, str, str],
    pending: _PendingFlush,
    attempts: int = 4,
    *,
    invalidate_fn: Callable[[_PendingFlush], None] | None = None,
) -> None:
    """Land part + error chunks in one Hub call: `batch_bucket_files` for buckets
    and `create_commit` for dataset repos (one commit instead of many)."""
    from huggingface_hub import CommitOperationAdd, HfApi

    inv = invalidate_fn if invalidate_fn is not None else (lambda p: _invalidate_hf_cache(fs, root, p))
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
            inv(pending)
        except Exception as inv_err:
            log.warning(f"cache invalidation after acknowledged flush failed (non-fatal): {inv_err}")
        return

    if kind == "buckets":
        try:
            _with_write_retries(
                lambda: api.batch_bucket_files(repo_id, add=items),
                f"{root}/{pending.label}",
                attempts=attempts,
            )
        except BaseException:
            # batch_bucket_files is non-transactional: clean up only when the upload did NOT
            # succeed, and reset acknowledgement flags so a subsequent retry uploads all keys.
            pending.part_written = False
            for chunk in pending.error_chunks:
                chunk.written = False
            try:
                api.batch_bucket_files(repo_id, delete=delete_keys)
            except Exception as cleanup_err:
                log.warning(f"cleanup of {delete_keys[0]} after failed flush also failed: {cleanup_err}")
            try:
                inv(pending)
            except Exception as inv_err:
                log.warning(f"cache invalidation after failed flush also failed: {inv_err}")
            raise
        # Upload succeeded and is durable: acknowledge first, then invalidate cache best-effort.
        pending.part_written = pending.part_name is not None
        for chunk in pending.error_chunks:
            chunk.written = True
        try:
            inv(pending)
        except Exception as inv_err:
            log.warning(f"cache invalidation after bucket flush failed (non-fatal): {inv_err}")
        return

    def _commit_once() -> list[Any]:
        # fresh CommitOperationAdd objects per attempt: huggingface_hub mutates internal
        # upload-state fields on them during create_commit()
        ops = [CommitOperationAdd(path_in_repo=key, path_or_fileobj=payload) for payload, key in items]
        api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=ops,
            commit_message=f"saturate: flush {pending.label}",
        )
        return ops

    try:
        ops = _with_write_retries(_commit_once, f"{root}/{pending.label}", attempts=attempts)
    except BaseException:
        try:
            inv(pending)
        except Exception as inv_err:
            log.warning(f"cache invalidation after failed flush also failed: {inv_err}")
        raise
    # Map `op._should_ignore` back through the original `items` keys (not `op.path_in_repo`,
    # which huggingface_hub may normalize) because create_commit silently skips gitignored ops.
    ignored_keys = {
        key for (_payload, key), op in zip(items, ops, strict=True) if getattr(op, "_should_ignore", False)
    }
    if pending.part_name is not None and not pending.part_written:
        if _repo_key(pending.part_name) not in ignored_keys:
            pending.part_written = True
    for chunk in pending.error_chunks:
        if not chunk.written:
            if _repo_key(f"{ERRORS_DIR}/{chunk.name}") not in ignored_keys:
                chunk.written = True
    try:
        inv(pending)
    except Exception as inv_err:
        log.warning(f"cache invalidation after dataset flush failed (non-fatal): {inv_err}")
    ignored_authoritative = [k for k in (*part_keys, *err_keys) if k in ignored_keys]
    if ignored_authoritative:
        raise RuntimeError(
            f"dataset repo {repo_id!r} ignored authoritative saturate output file(s) via "
            f".gitignore: {ignored_authoritative}; update .gitignore or write to a fresh repo/bucket"
        )


def _write_pending(
    fs: Any,
    root: str,
    hf_fs: bool,
    pending: _PendingFlush,
    *,
    write_fn: Callable[[str, bytes], None],
    target: tuple[str, str, str] | None,
    invalidate_fn: Callable[[_PendingFlush], None] | None = None,
) -> None:
    """Publish all remaining components of `pending` under their stable keys."""
    if target is not None:
        _write_hf_flush(fs, root, target, pending, invalidate_fn=invalidate_fn)
        return
    inv = invalidate_fn if invalidate_fn is not None else (lambda p: _invalidate_hf_cache(fs, root, p))
    try:
        if pending.part_name is not None and not pending.part_written:
            assert pending.part_bytes is not None
            write_fn(f"{root}/{pending.part_name}", pending.part_bytes)
            pending.part_written = True
        if any(not chunk.written for chunk in pending.error_chunks):
            fs.makedirs(f"{root}/{ERRORS_DIR}", exist_ok=True)
            for chunk in pending.error_chunks:
                if not chunk.written:
                    # Error files are authoritative: never downgrade write failures to warnings.
                    write_fn(f"{root}/{ERRORS_DIR}/{chunk.name}", chunk.data)
                    chunk.written = True
    finally:
        if hf_fs:
            try:
                inv(pending)
            except Exception as inv_err:
                log.warning(f"cache invalidation after flush failed (non-fatal): {inv_err}")


def _begin_run(
    sink_name: str,
    shard: Shard,
    pending: _PendingFlush | None,
    buf: list[Any],
    telemetry_names: dict[int, str],
) -> None:
    """Refuse reuse while unpublished buffered/pending rows remain, and start fresh telemetry."""
    if pending is not None or buf:
        raise RuntimeError(
            f"cannot start a new run on a {sink_name} with unpublished buffered or pending rows "
            f"from an earlier failed flush — call sink.flush() to resolve them, or use a fresh {sink_name}"
        )
    telemetry_names.pop(shard[0], None)


def _write_marker(
    fs: Any,
    root: str,
    shard: Shard,
    telemetry_names: dict[int, str],
    write_file_fn: Callable[..., None],
) -> None:
    fs.makedirs(f"{root}/{COMPLETIONS_DIR}", exist_ok=True)
    write_file_fn(
        f"{root}/{COMPLETIONS_DIR}/shard-{shard[0]}.done",
        b"done",
        cleanup_remote=False,
    )
    telemetry_names.pop(shard[0], None)  # the marker ends a run: the next one gets a new file


def _write_stats(fs: Any, root: str, shard: Shard, stats_json: str) -> None:
    """Console-facing run summary beside the marker (CONTRACT §5)."""
    payload = json.loads(stats_json)
    payload["rank"], payload["world"] = shard[0], shard[1]
    fs.makedirs(f"{root}/{COMPLETIONS_DIR}", exist_ok=True)
    with fs.open(f"{root}/{COMPLETIONS_DIR}/stats-{shard[0]}.json", "wb") as f:
        f.write(json.dumps(payload).encode())


def _write_telemetry(
    fs: Any, root: str, shard: Shard, lines: list[str], telemetry_names: dict[int, str]
) -> None:
    """One telemetry file per run and shard; whole-file rewrite on every call."""
    name = telemetry_names.get(shard[0])
    if name is None:
        name = f"telemetry-shard{shard[0]}-{int(time.time())}-{uuid.uuid4().hex[:6]}.jsonl"
        telemetry_names[shard[0]] = name
        fs.makedirs(f"{root}/{TELEMETRY_DIR}", exist_ok=True)
    with fs.open(f"{root}/{TELEMETRY_DIR}/{name}", "wb") as f:
        f.write("\n".join(lines).encode())


def _scan_part_ids(
    fs: Any,
    parts: list[str],
    reader: Callable[[Any, str], set[str]],
    corrupt_errors: tuple[type[BaseException], ...],
    *,
    read_workers: int = 16,
    log_prefix: str = "resume",
    sink_name: str | None = None,
    open_fn: Callable[[str], Any] | None = None,
    pmap: Callable[..., Generator[tuple[str, Any], None, None]] | None = None,
    read_fn: Callable[..., Any] | None = None,
) -> set[str]:
    """Read and union ID sets from `parts` in parallel, skipping corrupt files and propagating
    operational I/O failures. Logs an info hint when `sink_name` is set and `len(parts) > 1000`."""
    resolved_pmap = _parallel_map if pmap is None else pmap
    resolved_read = _read_file_with_retry if read_fn is None else read_fn
    if sink_name is not None and len(parts) > 1000:
        log.info(
            f"{log_prefix}: reading {len(parts)} part files "
            f"(fewer, larger parts: a larger flush_every, flush_bytes, or flush_interval_s on {sink_name})"
        )
    done: set[str] = set()
    for _path, part_ids in resolved_pmap(
        parts,
        lambda p: resolved_read(
            fs,
            p,
            lambda f, _p=p: reader(f, _p),
            corrupt_errors,
            log_prefix=log_prefix,
            open_fn=open_fn,
        ),
        workers=read_workers,
    ):
        if part_ids is not None:
            done |= part_ids
    return done


def _scan_error_ids(
    fs: Any,
    root: str,
    *,
    read_workers: int = 16,
    sink_name: str = "ParquetSink",
    pmap: Callable[..., Generator[tuple[str, Any], None, None]] = _parallel_map,
) -> set[str]:
    error_files = _list_error_files(fs, root)
    if len(error_files) > 1000:
        log.info(
            f"resume: reading {len(error_files)} error files "
            f"(fewer, larger flushes: raise flush_every, flush_bytes, or flush_interval_s on {sink_name})"
        )
    failed: set[str] = set()
    for _path, err_ids in pmap(
        error_files,
        lambda p: _read_file_with_retry(
            fs,
            p,
            lambda f: _parse_error_stream_ids(f, p),
            (_CorruptErrorFile,),
            log_prefix="resume",
        ),
        workers=read_workers,
    ):
        if err_ids is not None:
            failed |= err_ids
    return failed


def _scan_jsonl_success_ids(
    fs: Any,
    root: str,
    *,
    read_workers: int = 16,
    parts: list[str] | None = None,
) -> set[str]:
    """Scan `part-*.jsonl` ONLY (validating `_manifest/` and mixed `.parquet`).
    Missing `root` returns an empty set."""
    if parts is None:
        try:
            parts = _list_jsonl_parts(fs, root)
        except FileNotFoundError:
            return set()
        _check_no_legacy_layout(fs, root)
        _check_no_other_format(fs, root, ".parquet", "JsonlSink")
    return _scan_part_ids(
        fs,
        parts,
        lambda f, _p: _parse_jsonl_part_ids(f),
        (_CorruptJsonlPart,),
        read_workers=read_workers,
        log_prefix="resume",
        sink_name="JsonlSink",
    )


def _scan_jsonl_existing(
    fs: Any,
    root: str,
    *,
    read_workers: int = 16,
    parts: list[str] | None = None,
    retry_errors: bool = False,
) -> tuple[set[str], set[str]]:
    """Scan `part-*.jsonl` and (unless `retry_errors=True`) `__saturate/errors/err-*.jsonl`.
    Returns `(done_ids, error_only_ids)`. Missing `root` returns empty sets."""
    if parts is None:
        try:
            parts = _list_jsonl_parts(fs, root)
        except FileNotFoundError:
            return set(), set()
        _check_no_legacy_layout(fs, root)
        _check_no_other_format(fs, root, ".parquet", "JsonlSink")
    done = _scan_jsonl_success_ids(fs, root, read_workers=read_workers, parts=parts)
    if retry_errors:
        return done, set()
    failed = _scan_error_ids(fs, root, read_workers=read_workers, sink_name="JsonlSink")
    return done, failed - done


def _read_existing_id_sets(
    out_uri: str | Path, *, retry_errors: bool = False, read_workers: int = 16
) -> tuple[set[str], set[str]]:
    """Return `(done_ids, error_only_ids)` for a Parquet or JSONL output directory without creating it.
    When `retry_errors=True`, skips scanning `__saturate/errors/` completely."""
    import fsspec

    fs, root = fsspec.url_to_fs(os.fspath(out_uri))
    try:
        fmt, parts = _detect_output_format(fs, root)
    except FileNotFoundError:
        return set(), set()
    if fmt == "empty":
        if retry_errors:
            return set(), set()
        failed = _scan_error_ids(fs, root, read_workers=read_workers)
        return set(), failed
    if fmt == "jsonl":
        return _scan_jsonl_existing(
            fs, root, read_workers=read_workers, parts=parts, retry_errors=retry_errors
        )
    from saturate.sink import _scan_existing

    return _scan_existing(
        fs, root, local=_is_local_fs(fs), read_workers=read_workers, parts=parts, retry_errors=retry_errors
    )


def read_existing_ids(out_uri: str | Path, *, retry_errors: bool = False, read_workers: int = 16) -> set[str]:
    """Return the ids a resume skips in a Parquet or JSONL output directory, without creating it."""
    done, error_only = _read_existing_id_sets(out_uri, retry_errors=retry_errors, read_workers=read_workers)
    if not retry_errors:
        done |= error_only
    return done


def _read_jsonl_output(fs: Any, parts: list[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Read `part-*.jsonl` files in write order, yielding `(id, payload)` with latest win."""
    best: dict[str, dict[str, Any]] = {}
    for path in parts:
        part_best = _read_file_with_retry(
            fs,
            path,
            _parse_jsonl_part_records,
            (_CorruptJsonlPart,),
            log_prefix="read_output",
        )
        if part_best is not None:
            best.update(part_best)
    for id_, rec in best.items():
        yield id_, {k: v for k, v in rec.items() if k != "id"}


def read_output(out_uri: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Read successful rows from a saturate output dir (Parquet or JSONL) as `(id, row)` pairs.

    Last success in part-file order wins for each ID. Holds every successful `id -> record`
    in memory before yielding (~1M-row comfort).

    No-split-brain guarantee: demonstrably corrupt parts are logged and skipped (matching
    resume), while any Parquet part whose `id` projection is readable by resume raises
    `RuntimeError` instead of silently dropping rows. Legacy pre-0.5 layouts (`_manifest/` or
    Parquet parts with an `error` column) and mixed Parquet+JSONL directories raise `ValueError`.
    Ambiguous I/O failures also raise."""
    import fsspec

    fs, root = fsspec.url_to_fs(os.fspath(out_uri))
    local = _is_local_fs(fs)
    try:
        fmt, parts = _detect_output_format(fs, root)
    except FileNotFoundError:
        return
    if fmt == "empty":
        return
    if fmt == "jsonl":
        yield from _read_jsonl_output(fs, parts)
        return
    from saturate.sink import _read_parquet_output

    yield from _read_parquet_output(fs, root, parts, local=local)


def _read_error_records(
    fs: Any,
    error_files: list[str],
    succeeded: set[str] | None,
    *,
    unresolved_only: bool,
    parallel_map: Callable[
        [list[str], Callable[[str], list[tuple[str, str]] | None]],
        Iterator[tuple[str, list[tuple[str, str]] | None]],
    ]
    | None = None,
) -> Iterator[tuple[str, str]]:
    """Stream historical error records (`unresolved_only=False`) or yield the latest unresolved
    error per ID not in `succeeded` (`unresolved_only=True`)."""
    pmap = _parallel_map if parallel_map is None else parallel_map

    def _load_err(path: str) -> list[tuple[str, str]] | None:
        return _read_file_with_retry(
            fs,
            path,
            lambda f: _parse_error_stream_records(f, path),
            (_CorruptErrorFile,),
            log_prefix="read_errors",
        )

    if not unresolved_only:
        for _path, recs in pmap(error_files, _load_err):
            if recs is not None:
                yield from recs
        return

    done_set = succeeded or set()
    latest: dict[str, str] = {}
    for _path, recs in pmap(error_files, _load_err):
        if recs is not None:
            for id_, err in recs:
                latest[id_] = err
    for id_, err in latest.items():
        if id_ not in done_set:
            yield id_, err


def read_errors(out_uri: str | Path, *, unresolved_only: bool = True) -> Iterator[tuple[str, str]]:
    """Read failure diagnostics from a saturate output dir (Parquet or JSONL) as `(id, error)` pairs.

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
        fmt, parts = _detect_output_format(fs, root)
    except FileNotFoundError:
        return
    if fmt == "parquet":
        from saturate.sink import _read_parquet_errors

        yield from _read_parquet_errors(fs, root, parts, local=local, unresolved_only=unresolved_only)
        return
    error_files = sorted(_list_error_files(fs, root), key=_error_file_key)
    if not error_files:
        return
    if not unresolved_only:
        yield from _read_error_records(fs, error_files, None, unresolved_only=False)
        return

    succeeded = (
        _scan_part_ids(
            fs,
            parts,
            lambda f, _p: _parse_jsonl_part_ids(f),
            (_CorruptJsonlPart,),
            log_prefix="read_errors",
        )
        if fmt == "jsonl"
        else set()
    )

    yield from _read_error_records(fs, error_files, succeeded, unresolved_only=True)
