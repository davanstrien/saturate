"""FileSink: one local file per successful row ({outdir}/{id}{ext}).

The filesystem is the manifest: existing_ids() lists landed non-dot files ending
with `ext`. Failed rows leave no file and retry on the next run. Values must be
`str` (encoded UTF-8) or `bytes` / `bytearray` / `memoryview` (written raw).
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from saturate.sink import Shard

log = logging.getLogger(__name__)

FIRST_ROWS = 32  # this many rejected records before any accepted one stop the run
LOGGED_REJECTIONS = 10


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


class FileSink:
    """One file per successful row: `{outdir}/{id}{ext}` <- `record[key]`.

    Writes `str` values as UTF-8 and `bytes` / `bytearray` / `memoryview` values as
    raw bytes (binary mode, atomic temp-and-replace). Other types are rejected rather
    than implicitly converted with `str()`. Exact resume uses filenames as the
    manifest; failed rows leave no file and retry on the next run.
    """

    def __init__(self, outdir: str | Path, ext: str = ".txt", key: str = "text"):
        if (
            not ext.startswith(".")
            or len(ext) < 2
            or "/" in ext
            or "\\" in ext
            or ".." in ext
            or _has_control_chars(ext)
        ):
            raise ValueError(f"FileSink: unsafe ext {ext!r}")
        if "://" in str(outdir):  # Path() would quietly make a local "hf:/..." directory
            raise ValueError(
                f"FileSink writes to a local directory, not {outdir!r}: pass the URI "
                "as pump(output=...) for a ParquetSink, or write locally and upload"
            )
        self.dir = Path(outdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ext, self.key = ext, key
        self.rows_written = 0
        self._accepted = False  # a record has passed probe: rejections are now the data's
        self._rejected = 0
        self._probe_cache: tuple[dict[str, Any], str, bytes] | None = None

    def begin_run(self, shard: Shard) -> None:
        """A new pump() run: the first-rows check starts again (a sink can serve several runs)."""
        self._accepted = False
        self._rejected = 0
        self._probe_cache = None

    def existing_ids(self, retry_errors: bool = False) -> set[str]:
        if not self.dir.exists():
            return set()
        return {
            p.name.removesuffix(self.ext)
            for p in self.dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.name.endswith(self.ext) and p.name != self.ext
        }

    def _prepare(self, record: dict[str, Any]) -> tuple[str, bytes | None, str | None]:
        id_ = str(record["id"])
        if not id_ or id_ != Path(id_).name or "\\" in id_ or id_.startswith(".") or _has_control_chars(id_):
            return id_, None, f"id {id_!r} is not a safe filename"
        if self.key not in record or record[self.key] is None:
            return id_, None, f"parse returned no {self.key!r} value (FileSink(key={self.key!r}))"
        val = record[self.key]
        if isinstance(val, str):
            try:
                return id_, val.encode("utf-8"), None
            except UnicodeEncodeError as e:
                return id_, None, f"{self.key!r} is not valid UTF-8: {e}"
        if isinstance(val, (bytes, bytearray, memoryview)):
            return id_, bytes(val), None
        return (
            id_,
            None,
            f"expected str or bytes for {self.key!r}, got {type(val).__name__} "
            "(convert to str or bytes in parse())",
        )

    def probe(self, record: dict[str, Any]) -> None:
        """Raise ValueError if this record cannot become a file: its id is not a safe filename,
        or its `key` field is missing, None, or neither str (valid UTF-8) nor bytes-like.
        drain turns that into an error row: no file is written, so the row runs again on the
        next run. The first rejections are logged. When the first FIRST_ROWS records are all
        rejected, the sink is misconfigured (a wrong `key=`, ids that are paths, wrong output
        type): probe raises RuntimeError, which stops the run."""
        id_, data, reason = self._prepare(record)
        if reason is None:
            assert data is not None
            self._accepted = True
            self._probe_cache = (record, id_, data)
            return
        self._probe_cache = None
        self._rejected += 1
        if self._rejected <= LOGGED_REJECTIONS:
            log.warning(f"FileSink: row {record['id']!r} not written: {reason}; it runs again next run")
        if not self._accepted and self._rejected >= FIRST_ROWS:
            raise RuntimeError(
                f"FileSink: the first {FIRST_ROWS} rows could not be written "
                f"(the last: {reason}); check FileSink(key=...), row ids, and parse() return types"
            )
        raise ValueError(f"FileSink: {reason}")

    def append(self, record: dict[str, Any]) -> None:
        if record.get("error") is not None:
            return
        cached = self._probe_cache
        self._probe_cache = None
        if cached is not None and cached[0] is record:
            id_, data = cached[1], cached[2]
        else:
            id_, prepared, reason = self._prepare(record)
            if reason is not None:
                self.probe(record)  # logs, enforces FIRST_ROWS, and raises ValueError/RuntimeError
                return
            assert prepared is not None
            data = prepared
            self._accepted = True
        # dot-prefix + .tmp never match existing_ids; uuid keeps concurrent duplicate-id writers
        # from colliding on the temp name (last replace wins, both files complete)
        tmp = self.dir / f".{id_}.{uuid.uuid4().hex[:6]}{self.ext}.tmp"
        try:
            tmp.write_bytes(data)
            os.replace(tmp, self.dir / f"{id_}{self.ext}")  # atomic: no truncated files on crash
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self.rows_written += 1

    def flush(self) -> None:
        pass  # write-through
