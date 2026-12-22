"""JsonlSink: append-only strict UTF-8 JSONL parts (`part-*.jsonl`) + shared `__saturate/errors/*.jsonl`.

Zero `pyarrow` and zero `datasets` dependencies: suitable for irregular or varying nested JSON
outputs where a fixed Parquet schema is not desired. Uses the same sidecar layout, atomic local /
batched HF publication, idempotent pending-flush retry, and error-healing semantics as
`ParquetSink` via plain concrete shared helpers in `saturate._store`.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from ._protocol import RowRejected, Shard, cap_error
from ._store import (
    _RETRY_HINT_SIDECAR,
    DEFAULT_FLUSH_BYTES,
    ERROR_CHUNK_BYTES,
    LOCAL_FLUSH_INTERVAL_S,
    REMOTE_FLUSH_INTERVAL_S,
    _begin_run,
    _check_no_legacy_layout,
    _check_no_other_format,
    _coerce_flush_settings,
    _encode_error_chunks,
    _hf_target,
    _invalidate_hf_cache,
    _list_jsonl_parts,
    _open_store_fs,
    _PendingFlush,
    _safe_error_record_bytes,
    _scan_error_ids,
    _scan_jsonl_success_ids,
    _validate_id,
    _validate_row_args,
    _write_file,
    _write_marker,
    _write_pending,
    _write_stats,
    _write_telemetry,
)


def _check_json_keys(val: Any) -> None:
    """Recursively verify every nested dict has `str` keys (Python's `json.dumps` silently
    stringifies `int`/`float`/`bool`/`None` keys)."""
    if isinstance(val, dict):
        for key, item in val.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON object keys must be str, got {type(key).__name__} ({key!r})")
            _check_json_keys(item)
    elif isinstance(val, (list, tuple)):
        for item in val:
            _check_json_keys(item)


class JsonlSink:
    """Append-only strict UTF-8 JSONL parts (`part-*.jsonl`) + shared `__saturate/errors/*.jsonl`.

    `part-*.jsonl` stores successes only (`id` + arbitrary strict JSON payload keys, no `error`
    key); failures are written to `__saturate/errors/err-*.jsonl` (zero error files on clean runs;
    read them with `read_errors()`).

    Every success row is strictly validated and UTF-8 encoded at `append()` time (rejecting `NaN`,
    `Infinity`, non-string nested dict keys, `bytes`/`set`/arbitrary objects, and lone UTF-16
    surrogates with `RowRejected` before mutating sink state), and buffered as immutable bytes.
    """

    retry_hint: str = _RETRY_HINT_SIDECAR

    def __init__(
        self,
        outdir: str | Path,
        flush_every: int | None = None,
        *,
        flush_bytes: int | None = DEFAULT_FLUSH_BYTES,
        flush_interval_s: float | None = None,
        create: bool = True,
        read_workers: int = 16,
    ) -> None:
        """`create=False` opens the output for reading only: no repo, bucket or directory is
        created, and a missing output reads as empty."""
        checked_every, checked_bytes, checked_interval = _coerce_flush_settings(
            "JsonlSink", flush_every, flush_bytes, flush_interval_s
        )
        self.fs, self.root, self._local, self._hf_fs = _open_store_fs(outdir, create=create)
        self.flush_every: int = checked_every
        self.flush_bytes: int | None = checked_bytes
        self.flush_interval_s: float = (
            checked_interval
            if checked_interval is not None
            else (LOCAL_FLUSH_INTERVAL_S if self._local else REMOTE_FLUSH_INTERVAL_S)
        )
        self.read_workers: int = read_workers
        self._format_checked: bool = False
        self._has_written_success: bool = False
        self._buf: list[bytes | tuple[str, str]] = []
        self._buf_bytes: int = 0
        self._buf_since: float | None = None
        self._pending: _PendingFlush | None = None
        self._seq: int = 0
        self._telemetry_names: dict[int, str] = {}
        self.telemetry_every_ticks: int = 30 if self._local else 150
        self.rows_written: int = 0

    def success_ids(self) -> set[str]:
        """Scan `part-*.jsonl` ONLY (validating `_manifest/` and mixed `.parquet`).
        Corrupt parts are warned and skipped; mixed Parquet+JSONL dirs, legacy `_manifest/`
        dirs, and exhausted operational I/O failures raise."""
        self._format_checked = False
        done = _scan_jsonl_success_ids(
            self.fs,
            self.root,
            read_workers=self.read_workers,
        )
        self._format_checked = True
        return done

    def error_ids(self) -> set[str]:
        """Scan `__saturate/errors/err-*.jsonl` directly and return all recorded failure IDs."""
        return _scan_error_ids(
            self.fs,
            self.root,
            read_workers=self.read_workers,
            sink_name="JsonlSink",
        )

    def _check_existing_format(self) -> None:
        """Verify once before the first write that `self.root` has no legacy `_manifest/` or
        `part-*.parquet` files when `success_ids()` was not called first."""
        try:
            _list_jsonl_parts(self.fs, self.root)
        except FileNotFoundError:
            self._format_checked = True
            return
        _check_no_legacy_layout(self.fs, self.root)
        _check_no_other_format(self.fs, self.root, ".parquet", "JsonlSink")
        self._format_checked = True

    def append(self, id: str, row: dict[str, Any], /) -> None:
        if self._pending is not None:
            raise RuntimeError(
                "JsonlSink has an unacknowledged failed flush; "
                "call flush() to retry before appending more rows"
            )
        try:
            valid_id, valid_row = _validate_row_args(id, row, sink_name="JsonlSink")
            _check_json_keys(valid_row)
            record = {"id": valid_id, **valid_row}
            line = (json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n").encode("utf-8")
        except MemoryError:
            raise
        except (ValueError, TypeError, RecursionError) as e:
            msg = str(e)
            raise RowRejected(msg if msg.startswith("JsonlSink:") else f"JsonlSink: {msg}") from e
        est = len(line) if self.flush_bytes is not None else 0
        if not self._buf:
            self._buf_since = time.monotonic()
        self._buf.append(line)
        self._buf_bytes += est
        if self._flush_due():
            self.flush()

    def append_error(self, id: str, error: str, /) -> None:
        if self._pending is not None:
            raise RuntimeError(
                "JsonlSink has an unacknowledged failed flush; "
                "call flush() to retry before appending more rows"
            )
        valid_id = _validate_id(id, sink_name="JsonlSink")
        if not isinstance(error, str):
            raise TypeError(f"JsonlSink: error must be str, got {type(error).__name__}")
        capped = cap_error(error)
        est = _safe_error_record_bytes(valid_id, capped) if self.flush_bytes is not None else 0
        if not self._buf:
            self._buf_since = time.monotonic()
        self._buf.append((valid_id, capped))
        self._buf_bytes += est
        if self._flush_due():
            self.flush()

    def buffered_since(self) -> float | None:
        """Monotonic time of the oldest buffered row, or None when the buffer is empty."""
        return self._buf_since

    def _flush_due(self) -> bool:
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
        if not self._format_checked:
            self._check_existing_format()
        if self._pending is None:
            self._pending = self._prepare_flush()
        if self._pending.part_name is not None and not self._has_written_success:
            try:
                _check_no_other_format(self.fs, self.root, ".parquet", "JsonlSink")
            except FileNotFoundError:
                pass
        self._write_pending(self._pending)
        self._commit_pending()

    def close(self) -> None:
        """Flush any remaining buffered rows."""
        self.flush()

    def _prepare_flush(self) -> _PendingFlush:
        good_lines: list[bytes] = []
        errors: list[tuple[str, str]] = []
        for item in self._buf:
            if isinstance(item, bytes):
                good_lines.append(item)
            else:
                errors.append(item)

        part_name: str | None = None
        part_bytes: bytes | None = None
        ms = int(time.time() * 1000)
        seq = self._seq
        self._seq += 1
        uid = uuid.uuid4().hex[:8]

        if good_lines:
            part_name = f"part-{ms}-{seq:06d}-{uid}.jsonl"
            part_bytes = b"".join(good_lines)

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
        pending = self._pending
        assert pending is not None
        if pending.part_name is not None:
            self._has_written_success = True
        self.rows_written += pending.row_count
        self._buf.clear()
        self._buf_bytes = 0
        self._buf_since = None
        self._pending = None

    def _hf_target(self) -> tuple[str, str, str] | None:
        return _hf_target(self.root, self._hf_fs)

    def _invalidate_hf_cache(self, pending: _PendingFlush) -> None:
        _invalidate_hf_cache(self.fs, self.root, pending)

    def _write_pending(self, pending: _PendingFlush) -> None:
        _write_pending(
            self.fs,
            self.root,
            self._hf_fs,
            pending,
            write_fn=self._write,
            target=self._hf_target(),
            invalidate_fn=self._invalidate_hf_cache,
        )

    def _write(self, path: str, data: bytes, attempts: int = 4) -> None:
        self._write_file(path, data, attempts=attempts, cleanup_remote=True)

    def _write_file(self, path: str, data: bytes, attempts: int = 4, *, cleanup_remote: bool = True) -> None:
        _write_file(self.fs, self._local, path, data, attempts=attempts, cleanup_remote=cleanup_remote)

    def begin_run(self, shard: Shard) -> None:
        """Start a new run on `shard`, refusing reuse while unpublished rows remain."""
        _begin_run("JsonlSink", shard, self._pending, self._buf, self._telemetry_names)

    def write_marker(self, shard: Shard) -> None:
        _write_marker(self.fs, self.root, shard, self._telemetry_names, self._write_file)

    def write_stats(self, shard: Shard, stats_json: str) -> None:
        _write_stats(self.fs, self.root, shard, stats_json)

    def write_telemetry(self, shard: Shard, lines: list[str]) -> None:
        _write_telemetry(self.fs, self.root, shard, lines, self._telemetry_names)
