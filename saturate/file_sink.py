"""FileSink: one local file per successful row ({outdir}/{id}{ext}).

The filesystem is the manifest: success_ids() lists landed non-dot regular files
ending with `ext`. Failed rows leave no file and retry on the next run. Values
must be `str` (encoded UTF-8) or `bytes` / `bytearray` / `memoryview` (written raw).
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from saturate._protocol import RowRejected

if TYPE_CHECKING:
    from saturate._protocol import Shard

log = logging.getLogger(__name__)

LOGGED_REJECTIONS = 10
_MAX_FILENAME_BYTES = 255  # POSIX NAME_MAX; checked against the longer temp filename
_MIN_TEMP_OVERHEAD = len(".a.000000.tmp")  # minimum bytes besides `ext` (1-byte id + dot/uuid/.tmp)


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


class FileSink:
    """One file per successful row: `{outdir}/{id}{ext}` <- `row[key]`.

    Writes `str` values as UTF-8 and `bytes` / `bytearray` / `memoryview` values as
    raw bytes (binary mode, atomic temp-and-replace). Other types are rejected rather
    than implicitly converted with `str()`. Exact resume uses filenames as the
    manifest; failed rows leave no file and retry on the next run.
    """

    retry_hint: str = (
        "Failed rows leave no file (see error counts/warnings above); fix the cause and re-run to retry them."
    )

    def __init__(self, outdir: str | Path, ext: str = ".txt", key: str = "text"):
        if key in ("id", "error"):
            raise ValueError(f"FileSink: key cannot be reserved field {key!r}")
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
                f"FileSink writes to a local directory, not {outdir!r}: pass "
                f"ParquetSink({str(outdir)!r}, schema={{...}}) or JsonlSink({str(outdir)!r}) "
                "to pump(output=...), or write locally and upload"
            )
        self.dir = Path(outdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ext, self.key = ext, key
        self.rows_written = 0
        self._rejected = 0

    def begin_run(self, shard: Shard) -> None:
        """Reset per-run rejection log cap when reusing a FileSink across runs."""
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

    def success_ids(self) -> set[str]:
        if not self.dir.is_dir():
            return set()
        return {
            p.name.removesuffix(self.ext)
            for p in self.dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.name.endswith(self.ext) and p.name != self.ext
        }

    def _validate(self, id_: str, row: dict[str, Any]) -> tuple[str, bytes | None, str | None]:
        """Validate `(id, row)` without copying binary buffers; returns encoded UTF-8 bytes for
        `str` so append() does not encode strings twice within the same call."""
        if not isinstance(id_, str):
            return str(id_), None, f"id {id_!r} is not a safe filename"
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
        if not isinstance(row, dict):
            return id_, None, f"row must be a dict, got {type(row).__name__}"
        if self.key not in row or row[self.key] is None:
            return id_, None, f"parse returned no {self.key!r} value (FileSink(key={self.key!r}))"
        val = row[self.key]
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

    def append(self, id: str, row: dict[str, Any], /) -> None:
        id_, encoded, reason = self._validate(id, row)
        if reason is not None:
            self._rejected += 1
            if self._rejected <= LOGGED_REJECTIONS:
                log.warning(f"FileSink: row {id!r} not written: {reason}; it runs again next run")
            raise RowRejected(f"FileSink: {reason}")
        data = encoded if encoded is not None else self._to_bytes(row[self.key])
        # dot-prefix + .tmp never match success_ids; uuid keeps concurrent duplicate-id writers
        # from colliding on the temp name, and os.replace is atomic on the same filesystem.
        tmp = self.dir / f".{id_}.{uuid.uuid4().hex[:6]}{self.ext}.tmp"
        try:
            tmp.write_bytes(data)
            os.replace(tmp, self.dir / f"{id_}{self.ext}")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self.rows_written += 1

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass
