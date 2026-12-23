"""JsonlSink: append-only strict UTF-8 JSONL parts (`part-*.jsonl`) + shared `__saturate/errors/*.jsonl`.

Zero `pyarrow` and zero `datasets` dependencies: suitable for irregular or varying nested JSON
outputs where a fixed Parquet schema is not desired. Composed over `_PartStore` in `saturate._store`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ._protocol import RowRejected, Shard
from ._store import (
    _RETRY_HINT_SIDECAR,
    DEFAULT_FLUSH_BYTES,
    _check_no_legacy_layout,
    _check_no_other_format,
    _list_jsonl_parts,
    _PartStore,
    _scan_jsonl_success_ids,
    _validate_row_args,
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
        """`create=False` opens an existing output without creating a repo, bucket, or directory
        upfront; a missing output reads as empty (`success_ids()` / `error_ids()`)."""
        self._store = _PartStore(
            "JsonlSink",
            outdir,
            ".jsonl",
            ".parquet",
            flush_every=flush_every,
            flush_bytes=flush_bytes,
            flush_interval_s=flush_interval_s,
            create=create,
            read_workers=read_workers,
            encode_part=b"".join,
            check_existing=self._check_existing_format,
        )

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
        """Scan `part-*.jsonl` ONLY (validating `_manifest/` and mixed `.parquet`).
        Corrupt parts are warned and skipped; mixed Parquet+JSONL dirs, legacy `_manifest/`
        dirs, and exhausted operational I/O failures raise."""
        self._store.checked = False
        done = _scan_jsonl_success_ids(
            self._store.fs,
            self._store.root,
            read_workers=self._store.read_workers,
        )
        self._store.checked = True
        return done

    def error_ids(self) -> set[str]:
        """Scan `__saturate/errors/err-*.jsonl` directly and return all recorded failure IDs."""
        return self._store.error_ids()

    def _check_existing_format(self) -> None:
        """Verify once before the first write that `self.root` has no legacy `_manifest/` or
        `part-*.parquet` files when `success_ids()` was not called first."""
        try:
            _list_jsonl_parts(self._store.fs, self._store.root)
        except FileNotFoundError:
            return
        _check_no_legacy_layout(self._store.fs, self._store.root)
        _check_no_other_format(self._store.fs, self._store.root, ".parquet", "JsonlSink")

    def append(self, id: str, row: dict[str, Any], /) -> None:
        self._store.check_not_pending()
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
        est = len(line) if self._store.flush_bytes is not None else 0
        if self._store.buffer_success(line, est):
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
        self._store.flush()

    def begin_run(self, shard: Shard) -> None:
        """Start a new run on `shard`, refusing reuse while unpublished rows remain."""
        self._store.begin_run(shard)

    def write_marker(self, shard: Shard) -> None:
        self._store.write_marker(shard)

    def write_stats(self, shard: Shard, stats_json: str) -> None:
        self._store.write_stats(shard, stats_json)

    def write_telemetry(self, shard: Shard, lines: list[str]) -> None:
        self._store.write_telemetry(shard, lines)
