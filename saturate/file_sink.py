"""FileSink: one local file per successful row ({outdir}/{id}{ext}).

The filesystem is the manifest: existing_ids() lists landed non-dot regular files
ending with `ext`. Failed rows leave no file and retry on the next run. Values
must be `str` (encoded UTF-8) or `bytes` / `bytearray` / `memoryview` (written raw).
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from saturate._protocol import Shard

log = logging.getLogger(__name__)

FIRST_ROWS = 32  # this many rejected records before any accepted one stop the run
LOGGED_REJECTIONS = 10
_MAX_FILENAME_BYTES = 255  # POSIX NAME_MAX; checked against the longer temp filename
_MIN_TEMP_OVERHEAD = len(".a.000000.tmp")  # minimum bytes besides `ext` (1-byte id + dot/uuid/.tmp)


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
        try:
            ext_bytes = ext.encode("utf-8")
        except UnicodeEncodeError as e:
            raise ValueError(f"FileSink: unsafe ext {ext!r}") from e
        if len(ext_bytes) > _MAX_FILENAME_BYTES - _MIN_TEMP_OVERHEAD:
            raise ValueError(f"FileSink: unsafe ext {ext!r} (too long)")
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

    def begin_run(self, shard: Shard) -> None:
        """A new pump() run: the first-rows check starts again (a sink can serve several runs)."""
        self._accepted = False
        self._rejected = 0

    def _has_alias_conflict(self, name: str, dst: Path) -> bool:
        """True when `dst` already resolves on disk to a different exact entry name
        (e.g. case- or Unicode-normalization aliasing on APFS/Windows)."""
        if not os.path.lexists(dst):
            return False
        try:
            with os.scandir(self.dir) as entries:
                return all(entry.name != name for entry in entries)
        except FileNotFoundError:
            return False

    def existing_ids(self, retry_errors: bool = False) -> set[str]:
        if not self.dir.is_dir():
            return set()
        return {
            p.name.removesuffix(self.ext)
            for p in self.dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.name.endswith(self.ext) and p.name != self.ext
        }

    def _validate(self, record: dict[str, Any]) -> tuple[str, bytes | None, str | None]:
        """Validate record without copying binary buffers; returns encoded UTF-8 bytes for `str`
        so append() does not encode strings twice within the same call."""
        id_ = str(record["id"])
        if not id_ or id_ != Path(id_).name or "\\" in id_ or id_.startswith(".") or _has_control_chars(id_):
            return id_, None, f"id {id_!r} is not a safe filename"
        try:
            # Check both UTF-8 validity (rejects lone surrogates) and POSIX filename byte budget
            # for the atomic temp file `.{id_}.{6-hex}{ext}.tmp`.
            tmp_len = len(f".{id_}.000000{self.ext}.tmp".encode())
        except UnicodeEncodeError:
            return id_, None, f"id {id_!r} is not a safe filename (invalid UTF-8)"
        if tmp_len > _MAX_FILENAME_BYTES:
            return (
                id_,
                None,
                f"id {id_!r} is too long for a filename ({tmp_len} > {_MAX_FILENAME_BYTES} bytes)",
            )
        filename = f"{id_}{self.ext}"
        if self._has_alias_conflict(filename, self.dir / filename):
            return (
                id_,
                None,
                f"id {id_!r} collides with an existing filename on this filesystem "
                "(case or Unicode normalization); use lowercase ASCII or digest ids",
            )
        if self.key not in record or record[self.key] is None:
            return id_, None, f"parse returned no {self.key!r} value (FileSink(key={self.key!r}))"
        val = record[self.key]
        if isinstance(val, str):
            try:
                encoded = val.encode("utf-8")
            except UnicodeEncodeError as e:
                return id_, None, f"{self.key!r} is not valid UTF-8: {e}"
            return id_, encoded, None
        if isinstance(val, (bytes, bytearray)):
            return id_, None, None
        if isinstance(val, memoryview):
            try:
                _ = val.nbytes  # raises ValueError on a released view without copying bytes
            except (ValueError, BufferError, TypeError) as e:
                return id_, None, f"{self.key!r} is not a readable memoryview: {e}"
            return id_, None, None
        return (
            id_,
            None,
            f"expected str or bytes for {self.key!r}, got {type(val).__name__} "
            "(convert to str or bytes in parse())",
        )

    def _to_bytes(self, val: Any) -> bytes:
        if isinstance(val, bytes):
            return val
        if isinstance(val, bytearray):
            return bytes(val)
        assert isinstance(val, memoryview)
        return val.tobytes()

    def _reject(self, row_id: object, reason: str) -> None:
        self._rejected += 1
        if self._rejected <= LOGGED_REJECTIONS:
            log.warning(f"FileSink: row {row_id!r} not written: {reason}; it runs again next run")
        if not self._accepted and self._rejected >= FIRST_ROWS:
            raise RuntimeError(
                f"FileSink: the first {FIRST_ROWS} rows could not be written "
                f"(the last: {reason}); check FileSink(key=...), row ids, and parse() return types"
            )
        raise ValueError(f"FileSink: {reason}")

    def probe(self, record: dict[str, Any]) -> None:
        """Raise ValueError if this record cannot become a file: its id is not a safe filename,
        collides with an existing filename via case/Unicode aliasing, or its `key` field is
        missing, None, or neither str (valid UTF-8) nor a readable bytes-like buffer. drain turns
        that into an error row: no file is written, so the row runs again on the next run. The
        first rejections are logged. When the first FIRST_ROWS records are all rejected, the sink
        is misconfigured (a wrong `key=`, ids that are paths, wrong output type): probe raises
        RuntimeError, which stops the run."""
        _, _, reason = self._validate(record)
        if reason is None:
            self._accepted = True
            return
        self._reject(record["id"], reason)

    def append(self, record: dict[str, Any]) -> None:
        if record.get("error") is not None:
            return
        id_, encoded, reason = self._validate(record)
        if reason is not None:
            self._reject(record["id"], reason)
        data = encoded if encoded is not None else self._to_bytes(record[self.key])
        # dot-prefix + .tmp never match existing_ids; uuid keeps concurrent duplicate-id writers
        # from colliding on the temp name, and os.replace is atomic on the same filesystem.
        tmp = self.dir / f".{id_}.{uuid.uuid4().hex[:6]}{self.ext}.tmp"
        try:
            tmp.write_bytes(data)
            os.replace(tmp, self.dir / f"{id_}{self.ext}")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self._accepted = True
        self.rows_written += 1

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass
