"""Source: normalize any row iterable into a lazy (id, row) stream.

Streaming by default — the pump never materializes the input (the EBDC
disk-death lesson: a naive load_dataset killed a Job on disk). Works with any
iterable of dicts, including a streaming HF `IterableDataset`.

The v1 default id is a content hash (CONTRACT §2): order-independent,
re-shard-safe, no cleverness. Fan-out assigns each id to a shard by a hash of
the id (`shard_of`), never by position.
"""

from __future__ import annotations

import hashlib
import json
import numbers
import os
from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from concurrent.futures import Executor, ThreadPoolExecutor
from functools import partial
from typing import Any, NoReturn, cast

from saturate._protocol import Resumable
from saturate.stats import Stats

BYTE_FORMATS = ("B", "b", "c")  # memoryview formats whose items are single bytes
BYTES_PREFIX = "bytes-v1:"  # starts the hashed text of a row that holds bytes


def _raw_bytes(o) -> bytes | None:
    """The bytes of a raw-bytes value, or None for any other object. A memoryview counts only
    when it is one-dimensional and its items are single bytes: a view of an int or object array
    has a byte layout that depends on the platform (an object array's holds pointers), and a
    2x3 view and a 3x2 view of the same buffer have the same bytes."""
    if isinstance(o, (bytes, bytearray)):
        return bytes(o)
    if isinstance(o, memoryview) and o.format in BYTE_FORMATS and o.ndim == 1:
        return o.tobytes()  # also copies a strided view, which hashlib cannot read directly
    return None


def _reject(o) -> NoReturn:
    raise TypeError(
        f"row contains a non-JSON value ({type(o).__name__}) — its str() is not stable "
        "across runs, so a content id would break resume. Pass (id, row) tuples, "
        "id_key=, or id_fn= for rows carrying objects (decoded images, audio arrays, tensors); "
        "from dataset_rows use ids=<key column>, a callable, or the index default."
    )


class _HoldsBytes(Exception):
    """Raised while dumping a row that holds raw bytes, to switch to the bytes encoding."""


def _json_default(o) -> NoReturn:
    if _raw_bytes(o) is not None:
        raise _HoldsBytes
    _reject(o)


def _hash_bytes(value, path: list, byte_paths: list):
    """A copy of `value` with each raw-bytes value replaced by the SHA-1 of its content. Appends
    the path (keys and list indexes) of each one to `byte_paths`."""
    if isinstance(value, dict):
        copy = {}
        for key, item in value.items():
            copy[key] = _hash_bytes(item, [*path, key], byte_paths)
        return copy
    if isinstance(value, (list, tuple)):
        items = []
        for index, item in enumerate(value):
            items.append(_hash_bytes(item, [*path, index], byte_paths))
        return items
    data = _raw_bytes(value)
    if data is None:
        return value  # JSON, or an object json.dumps refuses below
    byte_paths.append(path)
    return hashlib.sha1(data).hexdigest()


def content_id(row: dict, keys: list[str] | None = None) -> str:
    """Stable 16-hex content hash of the row (or of `keys` fields only).

    A JSON-only row hashes as its sorted JSON. In a row with raw bytes (bytes, bytearray, or a
    one-dimensional memoryview of single bytes, at any depth), each one enters the JSON as the SHA-1 of its
    content, and the hashed text also names where the bytes were (BYTES_PREFIX, then their
    paths). So identical bytes give the same id, and a string that spells out a bytes hash
    never gives the id of the bytes. Any other object raises TypeError: its str() can change
    between runs (a PIL image's str() embeds its memory address), and a changed id breaks
    resume. A string with an unpaired UTF-16 surrogate cannot be encoded as UTF-8 and raises
    UnicodeEncodeError."""
    src = {k: row[k] for k in keys} if keys is not None and len(keys) > 0 else row
    try:
        # a JSON-only row: one dump, no copy of the row
        blob = json.dumps(src, sort_keys=True, default=_json_default, ensure_ascii=False)
    except _HoldsBytes:
        byte_paths: list = []
        hashed = _hash_bytes(src, [], byte_paths)
        body = json.dumps(hashed, sort_keys=True, default=_reject, ensure_ascii=False)
        blob = BYTES_PREFIX + json.dumps(sorted(byte_paths, key=json.dumps)) + "\n" + body
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _string_id(id_: object, context: str = "") -> str:
    """An id as a non-empty valid UTF-8 string, calling `str()` once: a stateful `__str__`
    cannot pass the check and then yield a different id (or "")."""
    if id_ is None:  # "None" for every such row would collapse them into one
        raise ValueError(f"row id is {id_!r}{context}: every row needs a non-empty id")
    text = str(id_)
    if text == "":
        raise ValueError(f"row id is {text!r}{context}: every row needs a non-empty id")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as e:
        raise ValueError(
            f"row id is not valid UTF-8 ({text!r}){context}: every row needs a valid UTF-8 id"
        ) from e
    return text


def normalize(
    rows: Iterable[Mapping[str, Any] | tuple[object, Mapping[str, Any]]],
    id_key: str | None = None,
    id_keys: list[str] | None = None,
    id_fn: Callable[[dict[str, Any]], object] | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield (id, row) lazily. Pass (id, dict) tuples or dict/Mapping rows; rows without an id
    get one from `id_fn(row)`, else `id_key`, else a content hash (over `id_keys`).
    Ids are converted to strings once; None and the empty string are refused."""
    for item in rows:
        if isinstance(item, tuple) and len(item) == 2:
            if id_fn is not None or id_key is not None:
                raise TypeError(
                    "id_key/id_fn apply to dict rows, but this source yields (id, row) "
                    "pairs that already carry an id; drop id_key/id_fn or pass dicts"
                )
            id_, row = item
            if not isinstance(row, Mapping):
                raise TypeError(f"row in (id, row) tuple must be dict, got {type(row).__name__}")
            yield _string_id(id_), (row if isinstance(row, dict) else dict(row))
        elif isinstance(item, Mapping):
            row = item if isinstance(item, dict) else dict(item)
            if id_fn is not None:
                yield _string_id(id_fn(row), " (from id_fn)"), row
            elif id_key is not None:
                yield _string_id(row[id_key], f" (from id_key={id_key!r})"), row
            else:
                yield content_id(row, id_keys), row
        else:
            raise TypeError(f"row must be (id, dict) or dict, got {type(item).__name__}")


stream = normalize  # the README-facing name


class _PrecomputedDone:
    """Carries a pre-scanned `(skip_ids, error_only_ids)` snapshot into `skip_done()` so
    `pump()` never invokes `sink.success_ids()` / `sink.error_ids()` more than once per run."""

    def __init__(self, skip_ids: AbstractSet[str], error_only_ids: AbstractSet[str]) -> None:
        self._skip_ids = skip_ids
        self._error_only_ids = error_only_ids

    def success_ids(self) -> AbstractSet[str]:
        return self._skip_ids


def _resolve_resume_sets(
    done: Collection[str] | Resumable | str | os.PathLike[str],
    *,
    retry_errors: bool,
) -> tuple[AbstractSet[str], AbstractSet[str]]:
    """Resolve `done` into `(skip_ids, error_only_ids)` without mutating caller-owned sets.

    When `retry_errors=True`, never calls `error_ids()` and skips `__saturate/errors/` scans."""
    if isinstance(done, _PrecomputedDone):
        return done._skip_ids, done._error_only_ids
    if callable(getattr(done, "success_ids", None)):
        ok = cast(Resumable, done).success_ids()
        # Snapshot mutable sets and live views (e.g. dict.keys()) so rows appended mid-run do not shift stats.
        if not isinstance(ok, frozenset):
            ok = set(ok)
        error_ids_fn = getattr(done, "error_ids", None)
        if not retry_errors and callable(error_ids_fn):
            err = error_ids_fn()
            error_only = {i for i in err if i not in ok}
            skip: AbstractSet[str] = (set(ok) | error_only) if error_only else ok
            return skip, error_only
        return ok, set()
    if isinstance(done, (str, os.PathLike)):
        path = os.fspath(done)
        if not isinstance(path, str):
            raise TypeError(f"skip_done() expects a str path, not {type(path).__name__}")
        from saturate._store import _read_existing_id_sets

        done_ids, error_only_ids = _read_existing_id_sets(path, retry_errors=retry_errors)
        if not retry_errors and error_only_ids:
            return done_ids | error_only_ids, error_only_ids
        return done_ids, set()
    if not isinstance(done, Collection):
        if callable(getattr(done, "existing_ids", None)):
            raise TypeError(
                f"{type(done).__name__} implements existing_ids() without success_ids(): "
                "saturate 0.5+ sinks implement success_ids() + append(id, row) + flush() "
                "(and optional paired error_ids() + append_error(id, error))."
            )
        raise TypeError(
            f"skip_done() expects a set/collection of ids, a Resumable/Sink, or a path, "
            f"got {type(done).__name__}"
        )
    return (done if isinstance(done, AbstractSet) else set(done)), set()


def skip_done(
    rows: Iterable[tuple[str, dict[str, Any]]],
    done: Collection[str] | Resumable | str | os.PathLike[str],
    retry_errors: bool = False,
    stats: Stats | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Exact resume filter + within-run dedup (first admission wins).

    `done` may be: a set/collection of ids, a `Sink`/`Resumable` with `success_ids()` (and
    optional `error_ids()`), or an output-dir string/PathLike[str]. Counts land on `stats`
    when given (rows_total / rows_done_prior / rows_errored_prior / rows_deduped);
    rows_errored_prior counts the skipped rows whose only record is an error."""
    skip, error_only = _resolve_resume_sets(done, retry_errors=retry_errors)
    seen: set[str] = set()
    for id_, row in rows:
        if stats is not None:
            stats.rows_total += 1
        if id_ in skip:
            if stats is not None:
                stats.rows_done_prior += 1
                if id_ in error_only:
                    stats.rows_errored_prior += 1
            continue
        if id_ in seen:
            if stats is not None:
                stats.rows_deduped += 1
            continue
        seen.add(id_)
        yield id_, row


def rolling_map(items: Iterable, fn: Callable, executor: Executor, window: int) -> Iterator:
    """`map(fn, items)` on `executor`, in order, with at most `window` calls in flight:
    one result out, one call in. The consumer's pace bounds the look-ahead, so a slow
    consumer never accumulates results in RAM. The first exception from `fn` is raised
    at the consumer and the calls still queued are cancelled."""
    window = max(1, window)
    end = object()  # not None: an item may legitimately be None
    pending: deque = deque()
    it = iter(items)
    try:
        for item in it:  # prime the window
            pending.append(executor.submit(fn, item))
            if len(pending) >= window:
                break
        while pending:  # rolling: one out, one in — never more than `window` in flight
            fut = pending.popleft()
            res = fut.result()
            nxt = next(it, end)
            if nxt is not end:
                pending.append(executor.submit(fn, nxt))
            yield res
    finally:
        for fut in pending:
            fut.cancel()


def _apply_to_row(
    fn: Callable[[dict[str, Any]], dict[str, Any]], item: tuple[str, dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    id_, row = item
    return id_, fn(row)


def prepare_ahead(
    rows: Iterable[tuple[str, dict[str, Any]]],
    fn: Callable[[dict[str, Any]], dict[str, Any]],
    workers: int = 4,
    executor: Executor | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """(id, row) -> (id, fn(row)) computed ahead of the consumer on `executor`, order
    preserved, at most `workers` calls in flight. The default executor is a
    `ThreadPoolExecutor(workers)` owned by the iterator; pass your own (a
    `ProcessPoolExecutor` for pure-Python CPU work, or anything `concurrent.futures`-shaped)
    to control its lifetime and size — with a process pool, `fn` and the rows must be
    picklable (a module-level function, not a lambda). An exception in `fn` is raised at
    the consumer. Work done here happens before the pump sees the row, so a pump fed by
    prepare_ahead reads that cost as source wait (SOURCE-BOUND), not prep."""
    apply = partial(_apply_to_row, fn)  # module-level + partial: picklable for a process pool
    if executor is not None:
        yield from rolling_map(rows, apply, executor, workers)
        return
    pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="saturate-prepare-ahead")
    try:
        yield from rolling_map(rows, apply, pool, workers)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def check_shard(shard: tuple[int, int]) -> tuple[int, int]:
    """`shard` as a validated (rank, world) pair of ints: world >= 1 and 0 <= rank < world.
    A float or a bool raises: truncating (0.9, 2) to (0, 2) would run the wrong shard quietly."""
    try:
        rank, world = shard
    except (TypeError, ValueError):
        raise TypeError(f"shard must be a pair of ints (rank, world), got {shard!r}") from None
    for value in (rank, world):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"shard must be a pair of ints (rank, world), got {tuple(shard)!r}")
    if world < 1 or not 0 <= rank < world:
        raise ValueError(f"shard must be (rank, world) with 0 <= rank < world, got {tuple(shard)!r}")
    return int(rank), int(world)


def shard_of(row_id: str, world: int) -> int:
    """The shard that owns `row_id` in a fan-out over `world` shards (CONTRACT §2): the first
    8 bytes of sha1(row_id as UTF-8), read as a big-endian integer, modulo `world`.

    It depends on the id alone, so a row keeps its shard across re-runs, input order, resume
    filtering and widened inputs, and a source can shard before it reads or decodes a row."""
    digest = hashlib.sha1(row_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % world


def shard_select(
    rows: Iterable[tuple[str, dict[str, Any]]], rank: int = 0, world: int = 1
) -> Iterator[tuple[str, dict[str, Any]]]:
    """The (id, row) pairs that belong to shard `rank` of `world`: those with
    `shard_of(id, world) == rank` (CONTRACT §2). pump(shard=) applies this to its input."""
    rank, world = check_shard((rank, world))  # checked now, not at the first row
    return ((id_, row) for id_, row in rows if shard_of(id_, world) == rank)
