"""Comprehensive 0.5.0 verification: __saturate/errors/*.jsonl sidecar, strict conditional-raise
read_output(), read_errors(), flush_interval_s=0, idempotent pending-flush fault injection,
fake-caching HfFileSystem invalidation, legacy 0.4 compatibility, and 100k/10k scale crash-fuzz."""

from __future__ import annotations

import asyncio
import errno
import fnmatch
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from stub_server import StubServer

import saturate.sink as sink_mod
from saturate import (
    Fixed,
    ParquetSink,
    drain,
    existing_ids,
    pump,
    read_errors,
    read_output,
    sink_hooks,
)
from saturate.core import Done
from saturate.sink import (
    ERRORS_DIR,
    LOCAL_FLUSH_INTERVAL_S,
    MANIFEST_DIR,
    MAX_ERROR_BYTES,
    OLD_MANIFEST_DIR,
    REMOTE_FLUSH_INTERVAL_S,
    cap_error,
)


def _iter_async(items):
    async def gen():
        for item in items:
            yield item

    return gen()


# ---------------------------------------------------------------------------
# 1. Strict conditional-raise no-split-brain read_output() matrix
# ---------------------------------------------------------------------------


def test_read_output_conditional_raise_matrix(tmp_path, monkeypatch, caplog):
    """read_output() must never silently drop rows that resume considers durable, while still
    skipping genuinely uncovered corrupt parts."""
    # (a) Healthy 0.5 + legacy 0.4 parts agree with existing_ids(retry_errors=True).
    mix = tmp_path / "healthy_mix"
    mix.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": "a", "error": None, "v": 1},
                {"id": "b", "error": "legacy fail", "v": None},
            ]
        ),
        mix / "part-000001-000000-aaaaaaaa.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"id": "b", "v": 2}, {"id": "c", "v": 3}]),
        mix / "part-000002-000000-bbbbbbbb.parquet",
    )
    assert dict(read_output(mix)) == {"a": {"v": 1}, "b": {"v": 2}, "c": {"v": 3}}
    assert set(dict(read_output(mix))) == existing_ids(mix, retry_errors=True)

    # (b) Payload decode failure while part ID projection IS readable (no manifest needed) -> RAISE.
    proj = tmp_path / "proj_readable"
    sink = ParquetSink(proj, flush_every=1)
    sink.append({"id": "ok1", "v": 10})
    for mf in (proj / MANIFEST_DIR).glob("ids-*.parquet"):
        mf.unlink()
    real_read_table = sink_mod._read_table

    def boom_full(f, columns=None):
        if columns is None:
            raise OverflowError("simulated temporal conversion failure")
        return real_read_table(f, columns=columns)

    monkeypatch.setattr(sink_mod, "_read_table", boom_full)
    with pytest.raises(RuntimeError, match=r"cannot decode durable part.*projection is readable") as exc:
        list(read_output(proj))
    assert str(pa.__version__) in str(exc.value)
    assert isinstance(exc.value.__cause__, OverflowError)
    monkeypatch.setattr(sink_mod, "_read_table", real_read_table)

    # (c) Truncated part covered by readable CURRENT manifest -> RAISE.
    cur_cov = tmp_path / "cur_manifest_covered"
    ParquetSink(cur_cov, flush_every=1).append({"id": "ok1", "v": 1})
    part = next(cur_cov.glob("part-*.parquet"))
    part.write_bytes(b"PAR1 truncated")
    assert existing_ids(cur_cov, retry_errors=True) == {"ok1"}
    with pytest.raises(RuntimeError, match=r"cannot decode durable part.*covered by readable manifest"):
        list(read_output(cur_cov))

    # (d) Truncated part covered by readable LEGACY _manifest/ -> RAISE.
    leg_cov = tmp_path / "legacy_manifest_covered"
    ParquetSink(leg_cov, flush_every=1).append({"id": "ok1", "v": 1})
    (leg_cov / MANIFEST_DIR).rename(leg_cov / OLD_MANIFEST_DIR)
    next(leg_cov.glob("part-*.parquet")).write_bytes(b"corrupt")
    assert existing_ids(leg_cov, retry_errors=True) == {"ok1"}
    with pytest.raises(RuntimeError, match=r"cannot decode durable part.*_manifest/"):
        list(read_output(leg_cov))

    # (e) Truncated part with NO readable manifest and NO readable projection -> WARN & SKIP.
    uncov = tmp_path / "uncovered_corrupt"
    ParquetSink(uncov, flush_every=1).append({"id": "good", "v": 1})
    (uncov / "part-9999999999999-000000-deadbeef.parquet").write_bytes(b"not parquet")
    # Also plant a corrupt manifest for that bad part (resume skips corrupt manifests too).
    (uncov / MANIFEST_DIR / "ids-part-9999999999999-000000-deadbeef.parquet").write_bytes(b"bad")
    # And an orphan manifest with no part at all.
    pq.write_table(
        pa.Table.from_pylist([{"id": "orphan"}]),
        uncov / MANIFEST_DIR / "ids-part-9999999999999-000001-eeeeeeee.parquet",
    )
    caplog.clear()
    assert dict(read_output(uncov)) == {"good": {"v": 1}}
    assert existing_ids(uncov, retry_errors=True) == {"good"}
    assert "skipping unreadable" in caplog.text

    # (f) Malformed columns: uncovered skips, manifest-covered raises.
    bad_cols = tmp_path / "malformed_cols"
    bad_cols.mkdir()
    bad_part = bad_cols / "part-000001-000000-aaaaaaaa.parquet"
    pq.write_table(pa.Table.from_arrays([[1]], names=["not_id"]), bad_part)
    assert list(read_output(bad_cols)) == []
    (bad_cols / MANIFEST_DIR).mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([{"id": "covered"}]),
        bad_cols / MANIFEST_DIR / f"ids-{bad_part.name}",
    )
    with pytest.raises(RuntimeError, match="covered by readable manifest"):
        list(read_output(bad_cols))

    # (g) Ambiguous I/O failure on full read OR durability probe -> RAISE (never skip).
    io_err = tmp_path / "io_err"
    ParquetSink(io_err, flush_every=1).append({"id": "a", "v": 1})
    part_path = next(io_err.glob("part-*.parquet"))

    import fsspec

    real_url_to_fs = fsspec.url_to_fs

    class DenyOpenFS:
        def __init__(self, inner, deny_substr: str):
            self._inner = inner
            self._deny = deny_substr

        def glob(self, pattern: str):
            return self._inner.glob(pattern)

        def open(self, path: str, mode: str = "rb"):
            if self._deny in path:
                raise PermissionError(f"denied: {path}")
            return self._inner.open(path, mode)

    def _patched_fs(deny: str):
        def _url_to_fs(url):
            fs, root = real_url_to_fs(url)
            return DenyOpenFS(fs, deny), root

        return _url_to_fs

    monkeypatch.setattr(fsspec, "url_to_fs", _patched_fs("part-"))
    with pytest.raises(PermissionError, match="denied"):
        list(read_output(io_err))

    # Corrupt part + permission denied checking manifest -> must raise PermissionError, not skip!
    part_path.write_bytes(b"corrupt")
    monkeypatch.setattr(fsspec, "url_to_fs", _patched_fs("ids-part-"))
    with pytest.raises(PermissionError, match="denied"):
        list(read_output(io_err))
    monkeypatch.setattr(fsspec, "url_to_fs", real_url_to_fs)


# ---------------------------------------------------------------------------
# 2. read_errors() unresolved-only vs historical + legacy 0.4 compatibility
# ---------------------------------------------------------------------------


def test_read_errors_unresolved_historical_and_legacy(tmp_path, caplog):
    """read_errors() defaults to unresolved-only (matching error_only_ids), supports
    unresolved_only=False for full history, and handles 0.5 JSONL + legacy 0.4 inline parts."""
    # Missing directory -> empty.
    assert list(read_errors(tmp_path / "does-not-exist")) == []

    # All-error output (zero Parquet parts).
    all_err = tmp_path / "all_err"
    s0 = ParquetSink(all_err, flush_every=2)
    s0.append({"id": "e1", "error": "http 400: first"})
    s0.append({"id": "e2", "error": ""})  # empty string is a real error
    s0.append({"id": "e1", "error": "http 500: second"})
    s0.flush()
    assert list(all_err.glob("part-*.parquet")) == []
    assert existing_ids(all_err) == {"e1", "e2"}
    assert existing_ids(all_err, retry_errors=True) == set()
    assert dict(read_errors(all_err)) == {"e1": "http 500: second", "e2": ""}
    assert list(read_errors(all_err, unresolved_only=False)) == [
        ("e1", "http 400: first"),
        ("e2", ""),
        ("e1", "http 500: second"),
    ]

    # Heal e1 -> omitted from default read_errors(), kept in read_errors(unresolved_only=False).
    s0.append({"id": "e1", "text": "healed"})
    s0.flush()
    assert dict(read_output(all_err)) == {"e1": {"text": "healed"}}
    assert dict(read_errors(all_err)) == {"e2": ""}
    assert list(read_errors(all_err, unresolved_only=False)) == [
        ("e1", "http 400: first"),
        ("e2", ""),
        ("e1", "http 500: second"),
    ]

    # Corrupt JSONL error file warned and skipped without dropping valid ones.
    (all_err / ERRORS_DIR / "err-9999999999999-000000-badbad00-0000-n2-b999.jsonl").write_bytes(
        b'{"id":"ghost","error":"partial"}\n'
    )
    caplog.clear()
    assert dict(read_errors(all_err)) == {"e2": ""}
    assert "skipping unreadable" in caplog.text

    # Ambiguous I/O failure on error file must raise (never silently skip).
    import fsspec

    real_url_to_fs = fsspec.url_to_fs

    class DenyErrFS:
        def __init__(self, inner):
            self._inner = inner

        def glob(self, pattern: str):
            return self._inner.glob(pattern)

        def open(self, path: str, mode: str = "rb"):
            if f"/{ERRORS_DIR}/" in path:
                raise PermissionError(f"denied: {path}")
            return self._inner.open(path, mode)

    def _deny_err_url_to_fs(url):
        fs, root = real_url_to_fs(url)
        return DenyErrFS(fs), root

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fsspec, "url_to_fs", _deny_err_url_to_fs)
        with pytest.raises(PermissionError, match="denied"):
            list(read_errors(all_err, unresolved_only=False))


def test_legacy_04_inline_resumed_by_05_sidecar(tmp_path):
    """Legacy 0.4 outputs (inline [id, error] parts + [id, error] manifests in __saturate/manifest
    or _manifest) resume cleanly under 0.5 without pinning an 'error' column on new parts."""
    out = tmp_path / "legacy_04"
    out.mkdir()
    (out / MANIFEST_DIR).mkdir(parents=True)
    (out / OLD_MANIFEST_DIR).mkdir(parents=True)

    p1 = out / "part-000001-000000-aaaaaaaa.parquet"
    t1 = pa.Table.from_pylist(
        [
            {"id": "old-ok", "error": None, "score": 10},
            {"id": "old-err-heal", "error": "http 500: v04", "score": None},
            {"id": "old-err-stay", "error": "http 400: bad", "score": None},
        ],
        schema=pa.schema([("id", pa.string()), ("error", pa.string()), ("score", pa.int64())]),
    )
    pq.write_table(t1, p1)
    pq.write_table(t1.select(["id", "error"]), out / OLD_MANIFEST_DIR / f"ids-{p1.name}")

    # Resume with 0.5 ParquetSink.
    sink = ParquetSink(out, flush_every=10)
    assert sink.existing_ids() == {"old-ok", "old-err-heal", "old-err-stay"}
    assert sink.existing_ids(retry_errors=True) == {"old-ok"}
    assert sink.error_only_ids == {"old-err-heal", "old-err-stay"}
    # Dynamic pin seeded score: int64 and stripped legacy 'error'.
    assert "error" not in sink._pinned
    assert sink._pinned["score"] == pa.int64()

    # Heal old-err-heal, add a new success, and add a new 0.5 failure (including a type conflict!).
    sink.append({"id": "old-err-heal", "score": 20})
    sink.append({"id": "new-ok", "score": 30})
    sink.append({"id": "new-type-conflict", "score": 1.5})  # conflicts with seeded int64 -> demoted
    sink.append({"id": "new-err", "error": "http 422: unprocessable"})
    sink.flush()

    new_parts = sorted(p for p in out.glob("part-*.parquet") if p != p1)
    assert len(new_parts) == 1
    assert pq.read_schema(new_parts[0]).names == ["id", "score"]
    new_man = out / MANIFEST_DIR / f"ids-{new_parts[0].name}"
    assert pq.read_schema(new_man).names == ["id"]

    # Check all 4 set identities across mixed 0.4 + 0.5 output.
    ro = ParquetSink(out, create=False)
    ok_ids = ro.existing_ids(retry_errors=True)
    all_ids = ro.existing_ids(retry_errors=False)
    assert ok_ids == {"old-ok", "old-err-heal", "new-ok"}
    assert ro.error_only_ids == {"old-err-stay", "new-type-conflict", "new-err"}
    assert all_ids == ok_ids | ro.error_only_ids
    assert dict(read_output(out)) == {
        "old-ok": {"score": 10},
        "old-err-heal": {"score": 20},
        "new-ok": {"score": 30},
    }
    unresolved = dict(read_errors(out))
    assert set(unresolved) == ro.error_only_ids
    assert unresolved["old-err-stay"] == "http 400: bad"
    assert unresolved["new-err"] == "http 422: unprocessable"
    assert unresolved["new-type-conflict"].startswith("parse output not storable")
    hist = list(read_errors(out, unresolved_only=False))
    assert ("old-err-heal", "http 500: v04") in hist
    assert ("old-err-stay", "http 400: bad") in hist


# ---------------------------------------------------------------------------
# 3. Step-wise fault injection & idempotent pending-flush retry
# ---------------------------------------------------------------------------


def test_stepwise_fault_injection_idempotent_pending_flush(tmp_path, monkeypatch, caplog):
    """Inject failure after EVERY publication step (part, err chunk 0, err chunk 1, manifest)
    and verify idempotent retries reuse exact keys, skip acknowledged components, write zero
    duplicate successes, never downgrade error write failures, and never double-count demotions."""
    monkeypatch.setattr(sink_mod, "ERROR_CHUNK_BYTES", 80)  # force 2 error chunks
    monkeypatch.setattr(sink_mod.time, "sleep", lambda _s: None)

    # Case A: fail on err chunk 0 AFTER part landed -> retry (including via _Writer._finish)
    # writes ONLY remaining error chunks + manifest, zero duplicate Parquet parts!
    out_a = tmp_path / "fail_err0"
    sink = ParquetSink(out_a, flush_every=10)
    real_write = sink._write
    calls: list[str] = []
    fail_once = {"done": False}

    def fail_on_first_err(path: str, data: bytes, attempts: int = 4) -> None:
        calls.append(path)
        if f"/{ERRORS_DIR}/" in path and not fail_once["done"]:
            fail_once["done"] = True
            raise OSError("transient error-file failure")
        real_write(path, data, attempts=attempts)

    monkeypatch.setattr(sink, "_write", fail_on_first_err)
    sink.append({"id": "ok-1", "v": 1})
    sink.append({"id": "demoted-1", "v": "conflict"})  # salvage demotes once!
    sink.append({"id": "err-1", "error": "x" * 60})
    sink.append({"id": "err-2", "error": "y" * 60})

    with pytest.raises(OSError, match="transient error-file failure"):
        sink.flush()

    assert sink.rows_demoted == 1
    assert sink.rows_written == 0
    assert sink._pending is not None and sink._pending.part_written is True
    assert len(list(out_a.glob("part-*.parquet"))) == 1
    part_before = next(out_a.glob("part-*.parquet")).name
    err_name_attempted = calls[-1]
    assert f"/{ERRORS_DIR}/" in err_name_attempted

    # Retry flush: part MUST NOT be written again; err chunk 0 retried under EXACT SAME name.
    calls.clear()
    sink.flush()
    assert sink.rows_demoted == 1  # never double-counted
    assert sink.rows_written == 4
    assert sink._pending is None
    assert [p.name for p in out_a.glob("part-*.parquet")] == [part_before]
    assert not any(c.endswith(part_before) and MANIFEST_DIR not in c for c in calls)
    assert calls[0] == err_name_attempted
    assert len(list((out_a / ERRORS_DIR).glob("err-*.jsonl"))) >= 2
    assert sink.existing_ids(retry_errors=True) == {"ok-1"}
    assert set(dict(read_errors(out_a))) == {"demoted-1", "err-1", "err-2"}

    # Case B: fail on err chunk 1 AFTER part AND err chunk 0 landed -> retry writes ONLY chunk 1 + manifest.
    out_b = tmp_path / "fail_err1"
    sink_b = ParquetSink(out_b, flush_every=10)
    real_write_b = sink_b._write
    err_writes_b: list[str] = []
    failed_chunk1 = {"done": False}

    def fail_on_second_err(path: str, data: bytes, attempts: int = 4) -> None:
        if f"/{ERRORS_DIR}/" in path:
            err_writes_b.append(path)
            if len(err_writes_b) == 2 and not failed_chunk1["done"]:
                failed_chunk1["done"] = True
                raise OSError("chunk 1 failed")
        real_write_b(path, data, attempts=attempts)

    monkeypatch.setattr(sink_b, "_write", fail_on_second_err)
    sink_b.append({"id": "ok", "v": 1})
    sink_b.append({"id": "e1", "error": "a" * 60})
    sink_b.append({"id": "e2", "error": "b" * 60})
    with pytest.raises(OSError, match="chunk 1 failed"):
        sink_b.flush()
    assert len(list((out_b / ERRORS_DIR).glob("err-*.jsonl"))) == 1
    chunk0_path, chunk1_path = err_writes_b[0], err_writes_b[1]

    err_writes_b.clear()
    sink_b.flush()
    assert err_writes_b == [chunk1_path]  # chunk 0 skipped, chunk 1 retried under same name
    assert chunk0_path != chunk1_path
    assert len(list(out_b.glob("part-*.parquet"))) == 1
    assert set(dict(read_errors(out_b))) == {"e1", "e2"}

    # Case C: _Writer._finish() cleanup retry after error-write failure never duplicates successes.
    out_c = tmp_path / "writer_finish_retry"
    sink_c = ParquetSink(out_c, flush_every=2)
    real_write_c = sink_c._write
    part_writes_c: list[str] = []
    err_fail_c = {"n": 0}

    def fail_err_twice(path: str, data: bytes, attempts: int = 4) -> None:
        if f"/{ERRORS_DIR}/" in path:
            err_fail_c["n"] += 1
            raise OSError("persistent error dir failure")
        if f"/{MANIFEST_DIR}/" not in path:
            part_writes_c.append(path)
        real_write_c(path, data, attempts=attempts)

    monkeypatch.setattr(sink_c, "_write", fail_err_twice)
    with pytest.raises(OSError, match="persistent error dir failure"):
        asyncio.run(
            drain(
                _iter_async([Done("ok-w", {}, {"v": 1}, None, {}), Done("err-w", {}, None, "http 500", {})]),
                sink_c,
            )
        )
    # _Writer called flush() in _append and again in _finish(), yet part was written ONCE!
    assert len(part_writes_c) == 1
    assert len(list(out_c.glob("part-*.parquet"))) == 1
    assert err_fail_c["n"] == 2  # initial flush + _finish() retry
    assert not list(out_c.glob("__saturate/completions/*.done"))

    # Case D: manifest write failure is still non-fatal (part + errors both landed).
    out_d = tmp_path / "manifest_fail"
    sink_d = ParquetSink(out_d, flush_every=2)
    real_write_d = sink_d._write

    def fail_manifest(path: str, data: bytes, attempts: int = 4) -> None:
        if f"/{MANIFEST_DIR}/" in path:
            raise OSError("manifest write refused")
        real_write_d(path, data, attempts=attempts)

    monkeypatch.setattr(sink_d, "_write", fail_manifest)
    caplog.clear()
    sink_d.append({"id": "ok-d", "v": 1})
    sink_d.append({"id": "err-d", "error": "http 400"})
    assert "manifest write failed (non-fatal" in caplog.text
    assert existing_ids(out_d) == {"ok-d", "err-d"}
    assert existing_ids(out_d, retry_errors=True) == {"ok-d"}


def test_deterministic_non_retryable_write_errors_fail_fast(tmp_path, monkeypatch):
    """Local ENOSPC must fail immediately on attempt 1 without sleeping through retries."""
    sleeps: list[float] = []
    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: sleeps.append(s))

    sink = ParquetSink(tmp_path / "enospc", flush_every=1)
    opens = 0

    def enospc_open(path, mode="rb", *a, **k):
        nonlocal opens
        opens += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(sink.fs, "open", enospc_open)
    with pytest.raises(OSError) as exc:
        sink.append({"id": "r1", "v": 1})
    assert exc.value.errno == errno.ENOSPC
    assert opens == 1 and sleeps == []


def test_hf_deterministic_413_and_all_error_mixed_flush_idempotency(monkeypatch):
    """HF Dataset HTTP 413 fails fast; mixed and all-error HF Dataset/Bucket flushes pack
    part + manifest + error chunks in one call and retry idempotently under identical keys."""
    huggingface_hub = pytest.importorskip("huggingface_hub")

    sleeps: list[float] = []
    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: sleeps.append(s))

    # 1. HTTP 413 fails immediately on attempt 1.
    class Http413Error(Exception):
        status_code = 413

    commits = 0

    class Api413:
        def create_repo(self, repo, **kw):
            pass

        def create_commit(self, **kw):
            nonlocal commits
            commits += 1
            raise Http413Error("Payload Too Large")

    monkeypatch.setattr(huggingface_hub, "HfApi", Api413)
    ds_sink = ParquetSink("hf://datasets/owner/ds/data", flush_every=1)
    monkeypatch.setattr(ds_sink.fs, "invalidate_cache", lambda path=None: None)
    with pytest.raises(Http413Error):
        ds_sink.append({"id": "r1", "error": "boom"})
    assert commits == 1 and sleeps == []

    # 2. Mixed + all-error HF Dataset commits and HF Bucket batch cleanup/retry reuse exact keys.
    ds_ops: list[list[str]] = []
    ds_fail = {"once": True}

    class MixedDsApi:
        def create_repo(self, repo, **kw):
            pass

        def create_commit(self, *, operations, **kw):
            ds_ops.append([op.path_in_repo for op in operations])
            if ds_fail["once"]:
                ds_fail["once"] = False
                raise OSError("transient commit error")

    monkeypatch.setattr(huggingface_hub, "HfApi", MixedDsApi)
    ds_mixed = ParquetSink("hf://datasets/owner/ds/data", flush_every=2)
    monkeypatch.setattr(ds_mixed.fs, "glob", lambda *a, **k: [])
    monkeypatch.setattr(ds_mixed.fs, "invalidate_cache", lambda path=None: None)
    ds_mixed.append({"id": "ok1", "v": 1})
    ds_mixed.append({"id": "err1", "error": "http 400"})
    assert len(ds_ops) == 2 and ds_ops[0] == ds_ops[1] and len(ds_ops[0]) == 3
    assert ds_ops[0][2].startswith(f"data/{ERRORS_DIR}/err-")

    # All-error HF Dataset commit has ONLY the error JSONL op (zero Parquet part/manifest).
    ds_ops.clear()
    ds_mixed.append({"id": "err2", "error": "http 500"})
    ds_mixed.append({"id": "err3", "error": "http 422"})
    assert len(ds_ops) == 1 and len(ds_ops[0]) == 1 and ds_ops[0][0].startswith(f"data/{ERRORS_DIR}/err-")

    # HF Bucket persistent failure deletes [man, err, part], keeps _pending, and retry uses exact keys.
    b_adds: list[list[str]] = []
    b_deletes: list[list[str]] = []
    b_fail = {"broken": True}

    class MixedBucketApi:
        def create_bucket(self, repo, **kw):
            pass

        def batch_bucket_files(self, bucket_id, *, add=None, delete=None, **kw):
            if delete is not None:
                b_deletes.append(list(delete))
                return
            b_adds.append([k for _, k in add or ()])
            if b_fail["broken"]:
                raise OSError("bucket 503")

    monkeypatch.setattr(huggingface_hub, "HfApi", MixedBucketApi)
    b_sink = ParquetSink("hf://buckets/owner/buck/out", flush_every=2)
    monkeypatch.setattr(b_sink.fs, "glob", lambda *a, **k: [])
    monkeypatch.setattr(b_sink.fs, "invalidate_cache", lambda path=None: None)
    b_sink.append({"id": "ok1", "v": 1})
    with pytest.raises(OSError, match="bucket 503"):
        b_sink.append({"id": "err1", "error": "http 400"})
    assert len(b_adds) == 4 and len(set(map(tuple, b_adds))) == 1
    part_k, man_k, err_k = b_adds[0]
    assert b_deletes == [[man_k, err_k, part_k]]
    b_fail["broken"] = False
    b_adds.clear()
    b_sink.flush()
    assert b_adds == [[part_k, man_k, err_k]]  # exact same stable keys on post-failure retry!


# ---------------------------------------------------------------------------
# 4. Bounds, encoding, framing, chunk splitting & >1000 warning
# ---------------------------------------------------------------------------


def test_error_bounds_encoding_framing_and_splitting(tmp_path, monkeypatch, caplog):
    """Verify 8 KiB diagnostic cap (upstream + sink), pure ASCII JSONL encoding with surrogates
    and control chars, actual encoded-byte chunk splitting, framing/truncation detection, zero
    error files on clean flushes, zero parts on all-error/all-demoted flushes, and >1000 warning."""
    # (a) cap_error handles ASCII, multi-byte UTF-8, and lone surrogates without splitting sequences.
    big_ascii = "http 502: " + ("A" * 20_000)
    capped_ascii = cap_error(big_ascii)
    assert len(capped_ascii.encode("utf-8")) <= MAX_ERROR_BYTES
    assert capped_ascii.startswith("http 502: ") and capped_ascii.endswith("... [truncated]")

    big_utf8 = "client: " + ("€" * 5000)  # 3-byte UTF-8 chars
    capped_utf8 = cap_error(big_utf8)
    assert len(capped_utf8.encode("utf-8")) <= MAX_ERROR_BYTES
    assert capped_utf8.startswith("client: ") and capped_utf8.endswith("... [truncated]")

    big_emoji = "err: " + ("🚀" * 3000)  # 4-byte UTF-8 chars
    capped_emoji = cap_error(big_emoji)
    assert len(capped_emoji.encode("utf-8")) <= MAX_ERROR_BYTES

    surrogate_msg = "bad: \ud800\x00line1\nline2\r\udfff " + ("Z" * 10_000)
    capped_surr = cap_error(surrogate_msg)
    assert len(capped_surr.encode("utf-8", "surrogatepass")) <= MAX_ERROR_BYTES
    assert capped_surr.startswith("bad: \ud800\x00line1\nline2\r\udfff")

    # (b) Upstream cap inside pipeline/through protects Done.error BEFORE reaching sink.
    async def check_done_error():
        from saturate import AdaptiveClient, through

        with StubServer() as stub:
            async with AdaptiveClient(stub.endpoint, window=Fixed(1)) as client:
                async with through(
                    client,
                    [("long-err-row", {"id": "long-err-row"})],
                    lambda r: {"model": "stub", "messages": [{"role": "user", "content": "hi"}]},
                    lambda r, b: (_ for _ in ()).throw(ValueError("E" * 30_000)),
                    fail_fast=0,
                ) as results:
                    return [d async for d in results]

    (done_item,) = asyncio.run(check_done_error())
    assert done_item.error is not None and len(done_item.error.encode("utf-8")) <= MAX_ERROR_BYTES
    assert done_item.error.startswith("client: ValueError: ") and done_item.error.endswith("... [truncated]")

    out_up = tmp_path / "upstream_cap"
    with StubServer() as stub:
        stats = pump(
            [{"id": "long-err-row"}],
            lambda r: {"model": "stub", "messages": [{"role": "user", "content": "hi"}]},
            lambda r, b: (_ for _ in ()).throw(ValueError("E" * 30_000)),
            endpoint=stub.endpoint,
            output=out_up,
            window=Fixed(1),
            id_key="id",
            fail_fast=0,
        )
    assert (stats.rows_processed, stats.rows_failed) == (0, 1)
    assert list(out_up.glob("part-*.parquet")) == []
    ((_, saved_err),) = list(read_errors(out_up))
    assert len(saved_err.encode("utf-8")) <= MAX_ERROR_BYTES
    assert saved_err.startswith("client: ValueError: ") and saved_err.endswith("... [truncated]")

    # (c) Pure ASCII JSONL round-trip with lone surrogates, NULs, newlines, and never-truncated long ID.
    out_enc = tmp_path / "encoding"
    long_id = "id-" + ("k" * (MAX_ERROR_BYTES + 500))
    sink_enc = ParquetSink(out_enc, flush_every=10)
    sink_enc.append({"id": long_id, "error": "surr:\ud800\x00\n\r\t🚀"})
    sink_enc.flush()
    (err_file,) = list((out_enc / ERRORS_DIR).glob("err-*.jsonl"))
    raw = err_file.read_bytes()
    assert raw.isascii() and raw.endswith(b"\n") and raw.count(b"\n") == 1
    assert dict(read_errors(out_enc)) == {long_id: "surr:\ud800\x00\n\r\t🚀"}

    # (d) Clean flush writes ZERO error files (errors dir not even created).
    out_clean = tmp_path / "clean"
    ParquetSink(out_clean, flush_every=1).append({"id": "ok", "v": 1})
    assert not (out_clean / ERRORS_DIR).exists()

    # (e) All-demoted salvage batch writes ZERO Parquet parts and does not advance schema pin.
    out_dem = tmp_path / "all_demoted"
    sink_dem = ParquetSink(out_dem, flush_every=2)
    sink_dem.append({"id": "d1", "bad": object()})
    sink_dem.append({"id": "d2", "bad": object()})
    assert list(out_dem.glob("part-*.parquet")) == []
    assert sink_dem._schema is None and sink_dem._pinned == {}
    assert sink_dem.rows_demoted == 2
    assert set(dict(read_errors(out_dem))) == {"d1", "d2"}

    # (f) Chunk splitting counts actual encoded ASCII bytes (Unicode expands under ensure_ascii=True).
    out_split = tmp_path / "split"
    monkeypatch.setattr(sink_mod, "ERROR_CHUNK_BYTES", 200)
    sink_split = ParquetSink(out_split, flush_every=100)
    for i in range(6):
        # Each "€" is 3 UTF-8 bytes but 6 ASCII bytes ("\u20ac") in JSON!
        sink_split.append({"id": f"u{i}", "error": "€" * 15})
    # Plus one single oversized error line exceeding 200 bytes -> gets its own intact 1-line chunk.
    sink_split.append({"id": "huge-single", "error": "X" * 300})
    sink_split.flush()
    chunks = sorted((out_split / ERRORS_DIR).glob("err-*.jsonl"))
    assert len(chunks) >= 4
    for ch in chunks:
        data = ch.read_bytes()
        assert data.endswith(b"\n")
        if data.count(b"\n") > 1:
            assert len(data) <= 200
    assert set(dict(read_errors(out_split))) == {f"u{i}" for i in range(6)} | {"huge-single"}

    # (g) Framing & truncation detection (including clean newline-boundary truncation!).
    out_frame = tmp_path / "framing"
    edir = out_frame / ERRORS_DIR
    edir.mkdir(parents=True)
    good_line = b'{"id":"valid","error":"ok"}\n'
    (edir / f"err-0001-000000-aaaaaaaa-0000-n1-b{len(good_line)}.jsonl").write_bytes(good_line)
    # Manual file without -n/-b suffix still parses cleanly.
    (edir / "err-manual.jsonl").write_bytes(b'{"id":"manual","error":"hand"}\n')
    # Clean newline-boundary truncation (1 line present, filename promises 2): MUST reject!
    (edir / "err-0002-000000-bbbbbbbb-0000-n2-b60.jsonl").write_bytes(b'{"id":"trunc-nl","error":"cut"}\n')
    # Missing trailing LF: MUST reject!
    (edir / "err-0003-000000-cccccccc-0000.jsonl").write_bytes(b'{"id":"no-lf","error":"x"}')
    # Malformed second line after valid first line: MUST reject whole file (no partial IDs!).
    (edir / "err-0004-000000-dddddddd-0000.jsonl").write_bytes(b'{"id":"leak","error":"a"}\n{broken\n')
    # Invalid fields: empty id, non-string error, null error, empty file, blank line, non-dict.
    (edir / "err-0005.jsonl").write_bytes(b'{"id":"","error":"x"}\n')
    (edir / "err-0006.jsonl").write_bytes(b'{"id":"baderr","error":null}\n')
    (edir / "err-0007.jsonl").write_bytes(b'["not","a","dict"]\n')
    (edir / "err-0008.jsonl").write_bytes(b"")
    (edir / "err-0009.jsonl").write_bytes(b"\n")
    assert existing_ids(out_frame) == {"valid", "manual"}
    assert dict(read_errors(out_frame)) == {"valid": "ok", "manual": "hand"}

    # (h) >1,000 error-file INFO warning.
    out_many = tmp_path / "many_errs"
    many_dir = out_many / ERRORS_DIR
    many_dir.mkdir(parents=True)
    line = b'{"id":"x","error":"e"}\n'
    for i in range(1001):
        (many_dir / f"err-{i:05d}-000000-aaaaaaaa-0000-n1-b{len(line)}.jsonl").write_bytes(line)
    caplog.clear()
    assert ParquetSink(out_many, create=False).existing_ids() == {"x"}
    assert "resume: reading 1001 error files" in caplog.text


# ---------------------------------------------------------------------------
# 5. ParquetSink(flush_interval_s=0) semantics & validation
# ---------------------------------------------------------------------------


def test_flush_interval_s_zero_and_validation(tmp_path, monkeypatch):
    """flush_interval_s=0 disables age-based flushing in BOTH append() and writer hooks;
    None picks the local/remote default; invalid values fail fast before creating directories."""
    assert ParquetSink(tmp_path / "def_local").flush_interval_s == LOCAL_FLUSH_INTERVAL_S
    assert ParquetSink(f"memory://{tmp_path.name}/def_remote").flush_interval_s == REMOTE_FLUSH_INTERVAL_S

    bad_intervals: list[object] = [
        -1,
        -0.01,
        float("inf"),
        float("nan"),
        True,
        False,
        "10",
        Decimal("1e-400"),
    ]
    for bad in bad_intervals:
        bad_dir = tmp_path / f"bad-{id(bad)}"
        with pytest.raises(ValueError, match="flush_interval_s"):
            ParquetSink(bad_dir, flush_interval_s=bad)  # ty: ignore[invalid-argument-type]
        assert not bad_dir.exists()

    clock = [100.0]
    monkeypatch.setattr(sink_mod.time, "monotonic", lambda: clock[0])
    out = tmp_path / "no_age"
    sink = ParquetSink(out, flush_every=10, flush_interval_s=0)
    assert sink.flush_interval_s == 0.0
    assert sink_hooks(sink).flush_interval_s is None

    sink.append({"id": "r1", "v": 1})
    clock[0] += 10_000.0  # far past any age threshold
    sink.append({"id": "r2", "v": 2})
    assert list(out.glob("part-*.parquet")) == []  # no age-based flush!
    assert sink.rows_written == 0
    sink.flush()
    assert len(list(out.glob("part-*.parquet"))) == 1
    assert sink.rows_written == 2

    # End-to-end under drain(): rows stay buffered until flush_every or final finish flush.
    out_drain = tmp_path / "drain_no_age"
    dsink = ParquetSink(out_drain, flush_every=10, flush_interval_s=0)
    stats = asyncio.run(drain(_iter_async([Done(f"r{i}", {}, {"v": i}, None, {}) for i in range(4)]), dsink))
    assert stats.rows_processed == 4
    assert len(list(out_drain.glob("part-*.parquet"))) == 1


# ---------------------------------------------------------------------------
# 6. Fake-caching HfFileSystem listing-cache invalidation test
# ---------------------------------------------------------------------------


def test_hf_fake_caching_filesystem_invalidation(monkeypatch):
    """Stateful fake HfFileSystem with ancestor dircache matching huggingface_hub.HfFileSystem:
    mixed, all-error, and clean flushes must invalidate parts, manifest, and errors listings
    while keeping unrelated cached directories untouched."""
    import io

    huggingface_hub = pytest.importorskip("huggingface_hub")

    class FakeCachingHfFS(huggingface_hub.HfFileSystem):
        """In-memory HfFileSystem subclass simulating dircache + _invalidate_dircache_ancestors."""

        protocol = ("hf",)

        def __init__(self) -> None:
            self.files: dict[str, bytes] = {}
            self.dircache: dict[str, list[str]] = {}
            self.list_calls: list[str] = []

        def _parent(self, path: str) -> str:
            return path.rsplit("/", 1)[0] if "/" in path else ""

        def _list_dir(self, directory: str) -> list[str]:
            if directory in self.dircache:
                return list(self.dircache[directory])
            self.list_calls.append(directory)
            prefix = directory.rstrip("/") + "/"
            found = sorted(k for k in self.files if k.startswith(prefix) and "/" not in k[len(prefix) :])
            self.dircache[directory] = found
            return list(found)

        def glob(self, pattern: str, **kw) -> list[str]:
            directory, pat = pattern.rsplit("/", 1)
            return [p for p in self._list_dir(directory) if fnmatch.fnmatch(p.rsplit("/", 1)[-1], pat)]

        def open(self, path: str, mode: str = "rb", **kw):
            if "r" in mode:
                if path not in self.files:
                    raise FileNotFoundError(path)
                return io.BytesIO(self.files[path])
            raise AssertionError("HF bucket/dataset fast path should not call fs.open for writes")

        def makedirs(self, path: str, exist_ok: bool = False) -> None:
            pass

        def invalidate_cache(self, path: str | None = None) -> None:
            if path is None or path == "":
                self.dircache.clear()
                return
            cur = path.strip("/")
            while cur:
                self.dircache.pop(cur, None)
                cur = self._parent(cur)

    fake_fs = FakeCachingHfFS()

    class FakeHubApi:
        def create_bucket(self, repo, **kw):
            pass

        def create_repo(self, repo, **kw):
            pass

        def batch_bucket_files(self, bucket_id, *, add=None, delete=None, **kw):
            for data, key in add or ():
                fake_fs.files[f"buckets/{bucket_id}/{key}"] = data
            for key in delete or ():
                fake_fs.files.pop(f"buckets/{bucket_id}/{key}", None)

        def create_commit(self, *, repo_id, repo_type, operations, commit_message, **kw):
            for op in operations:
                fake_fs.files[f"datasets/{repo_id}/{op.path_in_repo}"] = op.path_or_fileobj

    import fsspec

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHubApi)
    monkeypatch.setattr(fsspec, "url_to_fs", lambda uri: (fake_fs, uri.removeprefix("hf://")))

    for uri in ("hf://buckets/owner/buck/run", "hf://datasets/owner/ds/run"):
        fake_fs.files.clear()
        fake_fs.dircache.clear()
        sink = ParquetSink(uri, flush_every=2, read_workers=1)
        unrelated_dir = "datasets/other/input/data"
        fake_fs.dircache[unrelated_dir] = [f"{unrelated_dir}/part-0.parquet"]
        # Prime caches for root, manifest/, and errors/ when empty.
        assert sink.existing_ids() == set()
        assert sink.root in fake_fs.dircache
        assert f"{sink.root}/{MANIFEST_DIR}" in fake_fs.dircache
        assert f"{sink.root}/{ERRORS_DIR}" in fake_fs.dircache

        # 1. Mixed flush -> must invalidate parts, manifest, AND errors!
        sink.append({"id": "ok-1", "v": 1})
        sink.append({"id": "err-1", "error": "http 400"})
        assert unrelated_dir in fake_fs.dircache  # unrelated cache preserved!
        assert sink.existing_ids() == {"ok-1", "err-1"}
        assert sink.existing_ids(retry_errors=True) == {"ok-1"}
        assert dict(read_output(uri)) == {"ok-1": {"v": 1}}
        assert dict(read_errors(uri)) == {"err-1": "http 400"}

        # 2. All-error flush -> must invalidate errors/ cache even with no part/manifest!
        sink.append({"id": "err-2", "error": "http 500"})
        sink.append({"id": "err-3", "error": "http 422"})
        assert unrelated_dir in fake_fs.dircache
        assert sink.existing_ids() == {"ok-1", "err-1", "err-2", "err-3"}
        assert set(dict(read_errors(uri))) == {"err-1", "err-2", "err-3"}

        # 3. Clean flush healing err-1 -> must invalidate parts + manifest!
        sink.append({"id": "err-1", "v": 2})
        sink.append({"id": "ok-2", "v": 3})
        assert unrelated_dir in fake_fs.dircache
        assert sink.existing_ids(retry_errors=True) == {"ok-1", "err-1", "ok-2"}
        assert dict(read_output(uri)) == {"ok-1": {"v": 1}, "err-1": {"v": 2}, "ok-2": {"v": 3}}
        assert set(dict(read_errors(uri))) == {"err-2", "err-3"}


# ---------------------------------------------------------------------------
# 7. Local 100k-row / 10k-error crash-fuzz + datasets.load_dataset() check
# ---------------------------------------------------------------------------


def test_100k_rows_10k_errors_crash_fuzz_and_load_dataset(tmp_path):
    """Local scale test: 100k rows (90k ok + 10k errors across clean, mixed, and all-error
    flushes + 1k healed + crash artifacts) verified against cold parallel existing_ids(),
    read_output(), read_errors(), and real datasets.load_dataset() (when installed)."""
    import importlib.util

    out = tmp_path / "scale_100k"
    sink = ParquetSink(out, flush_every=1000, read_workers=16)

    expected_ok: set[str] = set()
    expected_err: set[str] = set()

    # 100,000 rows:
    # - 0..89,999: mixed flushes (10% errors -> 81,000 ok, 9,000 errors)
    # - 90,000..98,999: clean success-only flushes (9,000 ok, 0 errors)
    # - 99,000..99,999: dedicated all-error flush (0 ok, 1,000 errors)
    for i in range(100_000):
        rid = f"r{i:06d}"
        is_err = (i < 90_000 and i % 10 == 0) or i >= 99_000
        if is_err:
            sink.append({"id": rid, "error": f"http 400: failed row {i}"})
            expected_err.add(rid)
        else:
            sink.append({"id": rid, "n": i})
            expected_ok.add(rid)
    sink.flush()

    assert len(expected_ok) == 90_000 and len(expected_err) == 10_000
    assert sink.rows_written == 100_000
    assert len(list(out.glob("part-*.parquet"))) == 99  # 100 flushes minus 1 all-error flush
    assert len(list((out / ERRORS_DIR).glob("err-*.jsonl"))) == 91  # 90 mixed + 1 all-error

    # Heal 1,000 errors (r000000, r000010, ..., r009990) in a second run.
    healed = {f"r{i:06d}" for i in range(0, 10_000, 10)}
    assert len(healed) == 1_000
    resumed = ParquetSink(out, flush_every=500, read_workers=16)
    assert resumed.existing_ids(retry_errors=True) == expected_ok
    assert resumed.error_only_ids == expected_err
    for rid in sorted(healed):
        resumed.append({"id": rid, "n": -1})
    resumed.flush()

    final_ok = expected_ok | healed  # 91,000
    final_unresolved = expected_err - healed  # 9,000

    # Plant crash artifacts: deleted manifests, corrupt manifests, orphans, truncated part, corrupt JSONL.
    manifests = sorted((out / MANIFEST_DIR).glob("ids-part-*.parquet"))
    for mf in manifests[:5]:
        mf.unlink()
    for mf in manifests[5:8]:
        mf.write_bytes(b"corrupt manifest")
    pq.write_table(
        pa.Table.from_pylist([{"id": "orphan-999"}]),
        out / MANIFEST_DIR / "ids-part-9999999999999-000000-deadbeef.parquet",
    )
    (out / "part-9999999999999-000000-badc0ffe.parquet").write_bytes(b"truncated part")
    (out / ERRORS_DIR / "err-9999999999999-000000-aaaaaaaa-0000-n2-b999.jsonl").write_bytes(
        b'{"id":"ghost-1","error":"cut"}\n'
    )
    (out / ERRORS_DIR / "err-9999999999999-000001-bbbbbbbb-0000.jsonl").write_bytes(
        b'{"id":"ghost-2","error":"no-lf"}'
    )

    # Cold parallel vs sequential existing_ids() must agree identically.
    t0 = time.monotonic()
    cold16 = ParquetSink(out, create=False, read_workers=16)
    all_16 = cold16.existing_ids(retry_errors=False)
    ok_16 = cold16.existing_ids(retry_errors=True)
    elapsed_s = time.monotonic() - t0
    assert elapsed_s < 30.0  # sanity bound on 100k local scan
    assert all_16 == final_ok | final_unresolved
    assert ok_16 == final_ok
    assert cold16.error_only_ids == final_unresolved

    cold1 = ParquetSink(out, create=False, read_workers=1)
    assert cold1.existing_ids(retry_errors=False) == all_16
    assert cold1.existing_ids(retry_errors=True) == ok_16

    # read_output() and read_errors() exact identities.
    out_rows = dict(read_output(out))
    assert set(out_rows) == final_ok
    assert out_rows["r000000"] == {"n": -1}  # healed row
    err_rows = dict(read_errors(out))
    assert set(err_rows) == final_unresolved
    hist_errors = list(read_errors(out, unresolved_only=False))
    assert len(hist_errors) == 10_000

    # Remove the planted corrupt part before checking raw datasets.load_dataset() on clean parts.
    (out / "part-9999999999999-000000-badc0ffe.parquet").unlink()
    if importlib.util.find_spec("datasets") is not None:
        import datasets

        loaded = datasets.load_dataset(str(out), split="train")
        assert len(loaded) == 91_000
        assert loaded.column_names == ["id", "n"]


# ---------------------------------------------------------------------------
# 8. Adversarial edge-case regressions (part atomicity, HF cleanup, I/O errors,
#    duplicate manifests, dynamic non-nullable resume, bytes keys, streaming,
#    small cap_error limits, dictionary non-nullability, error ordering)
# ---------------------------------------------------------------------------


def test_read_output_corrupt_part_is_atomic_and_never_pollutes_best(tmp_path, caplog):
    """A later uncovered part with an invalid ID mid-part must not leak its earlier rows into
    read_output() or overwrite a valid earlier part's success."""
    solo = tmp_path / "solo"
    solo.mkdir()
    pq.write_table(
        pa.Table.from_arrays(
            [pa.array(["valid", None], type=pa.string()), pa.array([1, 2])], names=["id", "v"]
        ),
        solo / "part-000001-000000-aaaaaaaa.parquet",
    )
    assert existing_ids(solo, retry_errors=True) == set()
    assert dict(read_output(solo)) == {}

    overlap = tmp_path / "overlap"
    ParquetSink(overlap, flush_every=1).append({"id": "valid", "v": 1})
    pq.write_table(
        pa.Table.from_arrays(
            [pa.array(["valid", None], type=pa.string()), pa.array([999, 2])], names=["id", "v"]
        ),
        overlap / "part-9999999999999-000000-bbbbbbbb.parquet",
    )
    caplog.clear()
    assert existing_ids(overlap, retry_errors=True) == {"valid"}
    assert dict(read_output(overlap)) == {"valid": {"v": 1}}
    assert "skipping unreadable" in caplog.text


def test_hf_bucket_cache_invalidation_failure_never_deletes_acknowledged_upload(monkeypatch, caplog):
    """If batch_bucket_files(add=...) succeeds and cache invalidation then fails (or raises a
    BaseException), acknowledged keys must NEVER be deleted; if upload fails, acknowledgement
    flags are cleared so retry re-uploads cleanly."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(sink_mod.time, "sleep", lambda _s: None)

    adds: list[list[str]] = []
    deletes: list[list[str]] = []

    class RecordingBucketApi:
        def create_bucket(self, repo, **kw):
            pass

        def batch_bucket_files(self, bucket_id, *, add=None, delete=None, **kw):
            if delete is not None:
                deletes.append(list(delete))
                return
            adds.append([k for _, k in add or ()])

    monkeypatch.setattr(huggingface_hub, "HfApi", RecordingBucketApi)
    sink = ParquetSink("hf://buckets/owner/buck/out", flush_every=2)
    monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])

    # 1. Both targeted and fallback invalidate_cache() raise Exception after successful upload:
    # upload MUST NOT be deleted, flush succeeds cleanly, rows_written advances.
    monkeypatch.setattr(
        sink.fs, "invalidate_cache", lambda path=None: (_ for _ in ()).throw(OSError("cache broke"))
    )
    caplog.clear()
    sink.append({"id": "ok1", "v": 1})
    sink.append({"id": "err1", "error": "http 400"})
    assert len(adds) == 1 and deletes == []
    assert sink.rows_written == 2 and sink._pending is None
    assert "cache invalidation after bucket flush failed (non-fatal)" in caplog.text

    # 2. BaseException during cache invalidation after successful upload still must NOT delete!
    class StopNow(BaseException):
        pass

    adds.clear()
    deletes.clear()
    monkeypatch.setattr(sink.fs, "invalidate_cache", lambda path=None: (_ for _ in ()).throw(StopNow()))
    sink.append({"id": "ok2", "v": 2})
    with pytest.raises(StopNow):
        sink.append({"id": "err2", "error": "http 500"})
    assert len(adds) == 1 and deletes == []
    assert sink._pending is not None and sink._pending.part_written is True


def test_resume_and_readers_propagate_ambiguous_io_and_resource_errors(tmp_path, monkeypatch):
    """PermissionError on authoritative files (uncovered parts or error JSONL) and Arrow resource
    errors (ArrowMemoryError / ArrowCancelled) must raise in existing_ids(), read_output(), and
    read_errors() instead of being silently treated as corrupt/missing data."""
    import fsspec

    out = tmp_path / "perm"
    sink = ParquetSink(out, flush_every=10)
    sink.append({"id": "ok1", "v": 1})
    sink.append({"id": "err1", "error": "http 400"})
    sink.flush()
    # Delete manifest so part is uncovered (authoritative).
    for mf in (out / MANIFEST_DIR).glob("ids-*.parquet"):
        mf.unlink()

    real_url_to_fs = fsspec.url_to_fs

    class DenySubstrFS:
        def __init__(self, inner, deny: str):
            self._inner = inner
            self._deny = deny

        def glob(self, pattern: str):
            return self._inner.glob(pattern)

        def open(self, path: str, mode: str = "rb"):
            if self._deny in path:
                raise PermissionError(errno.EACCES, "denied", path)
            return self._inner.open(path, mode)

    # PermissionError on error JSONL raises in existing_ids() and read_errors().
    ro_err = ParquetSink(out, create=False, read_workers=1)
    ro_err.fs = DenySubstrFS(ro_err.fs, f"/{ERRORS_DIR}/")
    with pytest.raises(PermissionError):
        ro_err.existing_ids()

    # PermissionError on uncovered part raises in existing_ids() and read_errors().
    ro_part = ParquetSink(out, create=False, read_workers=1)
    ro_part.fs = DenySubstrFS(ro_part.fs, "part-")
    with pytest.raises(PermissionError):
        ro_part.existing_ids()

    monkeypatch.setattr(
        fsspec,
        "url_to_fs",
        lambda uri: (DenySubstrFS(real_url_to_fs(uri)[0], "part-"), real_url_to_fs(uri)[1]),
    )
    with pytest.raises(PermissionError):
        list(read_errors(out))
    monkeypatch.setattr(fsspec, "url_to_fs", real_url_to_fs)

    # ArrowMemoryError and ArrowCancelled are NOT treated as corrupt bytes in read_output() / resume.
    for exc_cls in (pa.ArrowMemoryError, pa.ArrowCancelled):
        monkeypatch.setattr(
            sink_mod, "_read_table", lambda *a, _e=exc_cls, **k: (_ for _ in ()).throw(_e("oom"))
        )
        with pytest.raises(exc_cls):
            list(read_output(out))
        monkeypatch.undo()
        monkeypatch.setattr(
            sink_mod,
            "_read_done_and_errors_from_file",
            lambda *a, _e=exc_cls, **k: (_ for _ in ()).throw(_e("oom")),
        )
        with pytest.raises(exc_cls):
            ParquetSink(out, create=False, read_workers=1).existing_ids()
        monkeypatch.undo()


def test_duplicate_and_conflicting_manifests_agree_across_resume_and_read_errors(tmp_path, caplog):
    """Identical duplicate manifests across _manifest/ and __saturate/manifest/ never duplicate
    historical attempts; conflicting duplicate manifests fall back to the authoritative part in
    both existing_ids() and read_errors()."""
    # (a) Identical duplicate manifests -> no duplicate historical errors.
    dup = tmp_path / "dup_identical"
    dup.mkdir()
    (dup / MANIFEST_DIR).mkdir(parents=True)
    (dup / OLD_MANIFEST_DIR).mkdir(parents=True)
    p1 = dup / "part-000001-000000-aaaaaaaa.parquet"
    t1 = pa.Table.from_pylist(
        [{"id": "ok1", "error": None, "v": 1}, {"id": "e1", "error": "http 400", "v": None}]
    )
    pq.write_table(t1, p1)
    man = t1.select(["id", "error"])
    pq.write_table(man, dup / MANIFEST_DIR / f"ids-{p1.name}")
    pq.write_table(man, dup / OLD_MANIFEST_DIR / f"ids-{p1.name}")
    assert existing_ids(dup) == {"ok1", "e1"}
    assert list(read_errors(dup, unresolved_only=False)) == [("e1", "http 400")]
    assert dict(read_errors(dup)) == {"e1": "http 400"}

    # (b) Conflicting duplicate manifests -> both existing_ids() and read_errors() fall back to part!
    conf = tmp_path / "dup_conflict"
    conf.mkdir()
    (conf / MANIFEST_DIR).mkdir(parents=True)
    (conf / OLD_MANIFEST_DIR).mkdir(parents=True)
    p2 = conf / "part-000001-000000-bbbbbbbb.parquet"
    t2 = pa.Table.from_pylist(
        [{"id": "real-ok", "error": None, "v": 1}, {"id": "real-err", "error": "true err", "v": None}]
    )
    pq.write_table(t2, p2)
    pq.write_table(
        pa.Table.from_pylist([{"id": "fake-a", "error": "err a"}]),
        conf / MANIFEST_DIR / f"ids-{p2.name}",
    )
    pq.write_table(
        pa.Table.from_pylist([{"id": "fake-b", "error": "err b"}]),
        conf / OLD_MANIFEST_DIR / f"ids-{p2.name}",
    )
    caplog.clear()
    ro = ParquetSink(conf, create=False, read_workers=1)
    assert ro.existing_ids() == {"real-ok", "real-err"}
    assert ro.existing_ids(retry_errors=True) == {"real-ok"}
    assert ro.error_only_ids == {"real-err"}
    assert dict(read_errors(conf)) == {"real-err": "true err"}
    assert list(read_errors(conf, unresolved_only=False)) == [("real-err", "true err")]
    assert "conflicting duplicate manifests" in caplog.text

    # (c) Reordered or repeated-count errors in duplicate manifests are conflicting, not identical!
    for case_name, m_new, m_old in (
        (
            "reordered",
            [{"id": "x", "error": "first"}, {"id": "x", "error": "last"}],
            [{"id": "x", "error": "last"}, {"id": "x", "error": "first"}],
        ),
        (
            "multiplicity",
            [{"id": "x", "error": "a"}],
            [{"id": "x", "error": "a"}, {"id": "x", "error": "a"}],
        ),
    ):
        cdir = tmp_path / f"dup_{case_name}"
        cdir.mkdir()
        (cdir / MANIFEST_DIR).mkdir(parents=True)
        (cdir / OLD_MANIFEST_DIR).mkdir(parents=True)
        part = cdir / "part-000001-000000-cccccccc.parquet"
        pq.write_table(pa.Table.from_pylist([{"id": "x", "error": "authoritative"}]), part)
        pq.write_table(pa.Table.from_pylist(m_new), cdir / MANIFEST_DIR / f"ids-{part.name}")
        pq.write_table(pa.Table.from_pylist(m_old), cdir / OLD_MANIFEST_DIR / f"ids-{part.name}")
        assert dict(read_errors(cdir)) == {"x": "authoritative"}
        assert list(read_errors(cdir, unresolved_only=False)) == [("x", "authoritative")]

    # (d) Conflicting duplicate manifests covering a CORRUPT part -> resume AND read_output() both skip!
    corrupt_conf = tmp_path / "corrupt_conflict"
    corrupt_conf.mkdir()
    (corrupt_conf / MANIFEST_DIR).mkdir(parents=True)
    (corrupt_conf / OLD_MANIFEST_DIR).mkdir(parents=True)
    bad_p = corrupt_conf / "part-000001-000000-dddddddd.parquet"
    bad_p.write_bytes(b"corrupt")
    pq.write_table(pa.Table.from_pylist([{"id": "a"}]), corrupt_conf / MANIFEST_DIR / f"ids-{bad_p.name}")
    pq.write_table(pa.Table.from_pylist([{"id": "b"}]), corrupt_conf / OLD_MANIFEST_DIR / f"ids-{bad_p.name}")
    assert existing_ids(corrupt_conf) == set()
    assert dict(read_output(corrupt_conf)) == {}

    # Identical duplicate manifests covering a corrupt part -> resume counts it and read_output() RAISES!
    pq.write_table(pa.Table.from_pylist([{"id": "a"}]), corrupt_conf / OLD_MANIFEST_DIR / f"ids-{bad_p.name}")
    assert existing_ids(corrupt_conf, retry_errors=True) == {"a"}
    with pytest.raises(RuntimeError, match="covered by readable manifest"):
        list(read_output(corrupt_conf))

    # (e) Legacy inline-error part with a corrupt [id] manifest containing a null ID:
    # existing_ids(), read_errors(), AND read_errors(unresolved_only=False) all reject the
    # corrupt manifest and recover the legacy failure from the underlying part!
    corrupt_man = tmp_path / "corrupt_id_manifest"
    corrupt_man.mkdir()
    (corrupt_man / MANIFEST_DIR).mkdir(parents=True)
    leg_p = corrupt_man / "part-000001-000000-eeeeeeee.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{"id": "ok1", "error": None, "v": 1}, {"id": "e1", "error": "legacy err", "v": None}]
        ),
        leg_p,
    )
    pq.write_table(
        pa.Table.from_arrays([pa.array(["ok1", None], type=pa.string())], names=["id"]),
        corrupt_man / MANIFEST_DIR / f"ids-{leg_p.name}",
    )
    assert existing_ids(corrupt_man) == {"ok1", "e1"}
    assert existing_ids(corrupt_man, retry_errors=True) == {"ok1"}
    assert dict(read_errors(corrupt_man)) == {"e1": "legacy err"}
    assert list(read_errors(corrupt_man, unresolved_only=False)) == [("e1", "legacy err")]


def test_dynamic_resume_normalizes_inherited_non_nullable_fields(tmp_path):
    """A dynamic sink resuming a declared non-nullable output normalizes inherited pins to
    nullable so rows omitting previously non-nullable fields flush cleanly."""
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("score", pa.float64(), nullable=False),
            pa.field("meta", pa.struct([pa.field("tag", pa.string(), nullable=False)]), nullable=False),
            pa.field("nums", pa.list_(pa.field("item", pa.int64(), nullable=False)), nullable=False),
        ]
    )
    s1 = ParquetSink(tmp_path, flush_every=1, schema=schema)
    s1.append({"id": "r1", "score": 1.5, "meta": {"tag": "a"}, "nums": [1, 2]})

    # Reopen dynamically (no schema=), append rows omitting score/meta/nums and with null inner fields.
    s2 = ParquetSink(tmp_path, flush_every=1)
    assert s2.existing_ids() == {"r1"}
    s2.probe({"id": "r2"})
    s2.append({"id": "r2"})
    s2.probe({"id": "r3", "score": 2.5, "meta": {"tag": None}, "nums": [3, None]})
    s2.append({"id": "r3", "score": 2.5, "meta": {"tag": None}, "nums": [3, None]})
    assert s2.existing_ids(retry_errors=True) == {"r1", "r2", "r3"}
    got = dict(read_output(tmp_path))
    assert got["r1"] == {"score": 1.5, "meta": {"tag": "a"}, "nums": [1, 2]}
    assert got["r2"] == {"score": None, "meta": None, "nums": None}
    assert got["r3"] == {"score": 2.5, "meta": {"tag": None}, "nums": [3, None]}


def test_non_string_record_keys_cannot_reintroduce_inline_error_column(tmp_path):
    """Non-string top-level keys (such as b'error') are rejected at probe()/append() so they
    never normalize into an inline Arrow 'error' column."""
    sink = ParquetSink(tmp_path / "direct", flush_every=1)
    for bad_key in (b"error", b"id", 123, None):
        with pytest.raises(TypeError, match="record keys must be str"):
            sink.probe({"id": "x", bad_key: "val"})
        with pytest.raises(TypeError, match="record keys must be str"):
            sink.append({"id": "x", bad_key: "val"})
    assert list((tmp_path / "direct").glob("part-*.parquet")) == []

    # Under drain(), parse() returning {b"error": "failure"} becomes a durable error sidecar record.
    out_drain = tmp_path / "drain"
    dsink = ParquetSink(out_drain, flush_every=1)
    bad_out: Any = {b"error": "spoof"}
    stats = asyncio.run(
        drain(
            _iter_async([Done("bad-bytes-key", {}, bad_out, None, {}), Done("ok", {}, {"v": 1}, None, {})]),
            dsink,
        )
    )
    assert (stats.rows_processed, stats.rows_failed) == (1, 1)
    assert existing_ids(out_drain, retry_errors=True) == {"ok"}
    assert dict(read_output(out_drain)) == {"ok": {"v": 1}}
    assert set(dict(read_errors(out_drain))) == {"bad-bytes-key"}
    for part in out_drain.glob("part-*.parquet"):
        assert "error" not in pq.read_schema(part).names


def test_parallel_map_bounded_window_and_historical_streaming(tmp_path, monkeypatch):
    """_parallel_map enforces exact <= 2*workers outstanding submissions and cancels on close;
    read_errors(unresolved_only=False) streams lazily without opening all error files or clean parts."""
    import concurrent.futures
    import threading

    import fsspec

    outstanding = 0
    max_outstanding = 0
    total_submitted = 0
    lock = threading.Lock()
    real_tpe = concurrent.futures.ThreadPoolExecutor

    class CountingPool(real_tpe):
        def submit(self, fn, *args, **kwargs):
            nonlocal outstanding, max_outstanding, total_submitted

            def _wrapped(*a, **kw):
                try:
                    return fn(*a, **kw)
                finally:
                    nonlocal outstanding
                    with lock:
                        outstanding -= 1

            with lock:
                outstanding += 1
                total_submitted += 1
                max_outstanding = max(max_outstanding, outstanding)
            try:
                return super().submit(_wrapped, *args, **kwargs)
            except BaseException:
                with lock:
                    outstanding -= 1
                raise

    monkeypatch.setattr(sink_mod, "ThreadPoolExecutor", CountingPool)
    got = list(sink_mod._parallel_map(list(range(30)), lambda x: (time.sleep(0.005), x * 2)[1], workers=2))
    assert got == [(i, i * 2) for i in range(30)]
    assert max_outstanding <= 4  # exact 2 * workers cap (never 2*workers + 1)

    # Real historical read_errors(unresolved_only=False) streams lazily & skips clean 0.5 parts.
    monkeypatch.setattr(sink_mod, "ThreadPoolExecutor", real_tpe)
    out = tmp_path / "hist_stream"
    sink = ParquetSink(out, flush_every=1)
    for i in range(5):
        sink.append({"id": f"ok-{i}", "v": i})
    for i in range(40):
        sink.append({"id": f"e-{i:03d}", "error": f"err-{i}"})

    real_url_to_fs = fsspec.url_to_fs
    opened_parts: list[str] = []
    opened_errs: list[str] = []

    class TrackingFS:
        def __init__(self, inner):
            self._inner = inner

        def glob(self, pattern: str, **kw):
            return self._inner.glob(pattern, **kw)

        def open(self, path: str, mode: str = "rb"):
            if f"/{ERRORS_DIR}/" in path:
                opened_errs.append(path)
                time.sleep(0.005)
            elif f"/{MANIFEST_DIR}/" not in path and "part-" in path:
                opened_parts.append(path)
            return self._inner.open(path, mode)

    monkeypatch.setattr(
        fsspec,
        "url_to_fs",
        lambda uri: (TrackingFS(real_url_to_fs(uri)[0]), real_url_to_fs(uri)[1]),
    )
    # Use small worker pool by patching default via _parallel_map wrapper.
    real_pmap = sink_mod._parallel_map
    monkeypatch.setattr(
        sink_mod, "_parallel_map", lambda items, fn, workers=16: real_pmap(items, fn, workers=2)
    )
    from collections.abc import Generator

    it = read_errors(out, unresolved_only=False)
    assert isinstance(it, Generator)
    first_two = [next(it), next(it)]
    it.close()
    assert first_two == [("e-000", "err-0"), ("e-001", "err-1")]
    assert opened_parts == []  # 0.5 [id] manifests skipped clean parts via footer check
    assert len(opened_errs) <= 10  # bounded streaming stopped well before all 40 error files!


def test_directory_permission_errors_and_operational_valueerror_propagate(tmp_path, monkeypatch):
    """Inaccessible __saturate/errors/ directory (PermissionError during glob) and operational
    ValueError during open()/iteration must propagate instead of silently appearing empty/corrupt."""
    import os

    import fsspec

    out = tmp_path / "dir_perm"
    sink = ParquetSink(out, flush_every=1)
    sink.append({"id": "ok1", "v": 1})
    sink.append({"id": "err1", "error": "http 400"})

    # (a) Real OS directory chmod 0o000 on __saturate/errors/ (non-root POSIX).
    err_dir = out / ERRORS_DIR
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        os.chmod(err_dir, 0o000)
        try:
            with pytest.raises(PermissionError):
                ParquetSink(out, create=False, read_workers=1).existing_ids()
            with pytest.raises(PermissionError):
                list(read_errors(out))
        finally:
            os.chmod(err_dir, 0o700)

    # (b) Portable mock verifying strict on_error='raise' propagates directory PermissionError.
    real_url_to_fs = fsspec.url_to_fs

    class StrictDenyGlobFS:
        def __init__(self, inner):
            self._inner = inner

        def glob(self, pattern: str, on_error: str = "omit", **kw):
            if ERRORS_DIR in pattern:
                if on_error == "raise":
                    raise PermissionError(errno.EACCES, "cannot list errors dir", pattern)
                return []  # simulates fsspec's default on_error="omit" silently dropping errors!
            return self._inner.glob(pattern, on_error=on_error, **kw)

        def open(self, path: str, mode: str = "rb"):
            return self._inner.open(path, mode)

    ro = ParquetSink(out, create=False, read_workers=1)
    ro.fs = StrictDenyGlobFS(ro.fs)
    with pytest.raises(PermissionError, match="cannot list errors dir"):
        ro.existing_ids()

    monkeypatch.setattr(
        fsspec,
        "url_to_fs",
        lambda uri: (StrictDenyGlobFS(real_url_to_fs(uri)[0]), real_url_to_fs(uri)[1]),
    )
    with pytest.raises(PermissionError, match="cannot list errors dir"):
        list(read_errors(out))
    monkeypatch.setattr(fsspec, "url_to_fs", real_url_to_fs)

    # (c) Operational ValueError during open() or stream iteration (e.g. fsspec closed file)
    # must NOT be misclassified as corrupt JSONL!
    class ClosedFileStream:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def __iter__(self):
            return self

        def __next__(self):
            raise ValueError("I/O operation on closed file")

    class OperationalValueErrorFS:
        def __init__(self, inner, fail_on: str):
            self._inner = inner
            self._fail_on = fail_on

        def glob(self, pattern: str, **kw):
            return self._inner.glob(pattern, **kw)

        def open(self, path: str, mode: str = "rb"):
            if f"/{ERRORS_DIR}/" in path:
                if self._fail_on == "open":
                    raise ValueError("I/O operation on closed file")
                return ClosedFileStream()
            return self._inner.open(path, mode)

    monkeypatch.setattr(sink_mod.time, "sleep", lambda _s: None)
    for stage in ("open", "iter"):
        ro_op = ParquetSink(out, create=False, read_workers=1)
        ro_op.fs = OperationalValueErrorFS(ro_op.fs, stage)
        with pytest.raises(ValueError, match="closed file"):
            ro_op.existing_ids()
        monkeypatch.setattr(
            fsspec,
            "url_to_fs",
            lambda uri, _s=stage: (
                OperationalValueErrorFS(real_url_to_fs(uri)[0], _s),
                real_url_to_fs(uri)[1],
            ),
        )
        with pytest.raises(ValueError, match="closed file"):
            list(read_errors(out))
        monkeypatch.setattr(fsspec, "url_to_fs", real_url_to_fs)


def test_corrupt_malformed_part_never_poisons_dynamic_schema_seeding(tmp_path):
    """A corrupt/malformed part rejected by resume (int64 id, missing id, or null id row) must
    never poison dynamic _seed_schema() when reopening and appending valid rows."""
    for name, table in (
        (
            "int_id",
            pa.Table.from_arrays(
                [pa.array([1, 2], type=pa.int64()), pa.array(["a", "b"])], names=["id", "v"]
            ),
        ),
        ("missing_id", pa.Table.from_arrays([pa.array([1, 2])], names=["other"])),
        (
            "null_id_row",
            pa.Table.from_arrays(
                [pa.array(["ok", None], type=pa.string()), pa.array([1, 2], type=pa.int64())],
                names=["id", "v"],
            ),
        ),
    ):
        out = tmp_path / name
        out.mkdir()
        pq.write_table(table, out / "part-000001-000000-aaaaaaaa.parquet")
        sink = ParquetSink(out, flush_every=1)
        assert sink.existing_ids() == set()
        assert sink._pinned == {}
        # Appending a valid string-ID row with different value type must succeed cleanly!
        sink.probe({"id": "valid-1", "v": "text"})
        sink.append({"id": "valid-1", "v": "text"})
        assert sink.existing_ids(retry_errors=True) == {"valid-1"}
        assert dict(read_output(out)) == {"valid-1": {"v": "text"}}

    # Also verify direct _seed_schema() without prior existing_ids() rejects int64 id AND null_id_row!
    for direct_name, direct_table in (
        (
            "direct_int_id",
            pa.Table.from_arrays([pa.array([1], type=pa.int64()), pa.array([10])], names=["id", "v"]),
        ),
        (
            "direct_null_id_row",
            pa.Table.from_arrays(
                [pa.array(["ok", None], type=pa.string()), pa.array([1, 2], type=pa.int64())],
                names=["id", "v"],
            ),
        ),
    ):
        direct_out = tmp_path / direct_name
        direct_out.mkdir()
        pq.write_table(direct_table, direct_out / "part-000001-000000-aaaaaaaa.parquet")
        direct = ParquetSink(direct_out, flush_every=1)
        direct.probe({"id": "valid-2", "v": "ok"})
        direct.append({"id": "valid-2", "v": "ok"})
        assert dict(read_output(direct_out)) == {"valid-2": {"v": "ok"}}


def test_cap_error_small_limits_and_dictionary_non_nullability():
    """cap_error() honors arbitrary small max_bytes >= 0; check_non_nullable() enforces
    field.nullable on decoded dictionary values while permitting unused null dictionary entries."""
    from saturate.schema import check_non_nullable

    assert cap_error("abcdef", max_bytes=0) == ""
    assert cap_error("abcdef", max_bytes=3) == "..."
    assert cap_error("abcdef", max_bytes=15) == "abcdef"
    assert cap_error("a" * 30, max_bytes=15) == "... [truncated]"
    assert len(cap_error("€" * 20, max_bytes=10).encode("utf-8")) <= 10
    assert cap_error("€" * 20, max_bytes=3) == "..."
    with pytest.raises(ValueError, match="max_bytes"):
        cap_error("x", max_bytes=-1)

    # Dictionary: valid index 0 pointing to null dictionary entry MUST fail when nullable=False.
    dict_type = pa.dictionary(pa.int32(), pa.string())
    req_schema = pa.schema([("id", pa.string()), pa.field("d", dict_type, nullable=False)])
    bad_arr = pa.DictionaryArray.from_arrays(
        pa.array([0], type=pa.int32()), pa.array([None], type=pa.string())
    )
    assert bad_arr.null_count == 0
    with pytest.raises(ValueError, match="non-nullable"):
        check_non_nullable(pa.Table.from_arrays([pa.array(["1"]), bad_arr], schema=req_schema))

    # Unused null entry in dictionary passes when nullable=False!
    unused_null = pa.DictionaryArray.from_arrays(
        pa.array([0], type=pa.int32()), pa.array(["ok", None], type=pa.string())
    )
    check_non_nullable(pa.Table.from_arrays([pa.array(["1"]), unused_null], schema=req_schema))

    # Nullable dictionary field allows index pointing to null entry.
    opt_schema = pa.schema([("id", pa.string()), pa.field("d", dict_type, nullable=True)])
    check_non_nullable(pa.Table.from_arrays([pa.array(["1"]), bad_arr], schema=opt_schema))


def test_error_append_order_and_chronological_mixed_history(tmp_path):
    """Interleaved explicit errors and salvage demotions keep exact append order in JSONL chunks,
    and mixed legacy 0.4 + 0.5 history sorts chronologically by filename timestamp."""
    out = tmp_path / "order"
    sink = ParquetSink(out, flush_every=10)
    sink.append({"id": "ok-pin", "score": 1})
    sink.flush()

    sink.append({"id": "e1", "error": "explicit-1"})
    sink.append({"id": "d1", "score": "bad-type"})  # demoted by salvage
    sink.append({"id": "e2", "error": "explicit-2"})
    sink.append({"id": "d2", "score": "bad-type-2"})  # demoted by salvage
    sink.flush()

    hist = list(read_errors(out, unresolved_only=False))
    assert [rid for rid, _ in hist] == ["e1", "d1", "e2", "d2"]

    # Chronological interleaving: legacy part at ts=100, JSONL at ts=200, legacy part at ts=300.
    mix = tmp_path / "chrono"
    mix.mkdir()
    (mix / ERRORS_DIR).mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([{"id": "x", "error": "t100"}]),
        mix / "part-100-000000-aaaaaaaa.parquet",
    )
    line = b'{"id":"x","error":"t200"}\n'
    (mix / ERRORS_DIR / f"err-200-000000-bbbbbbbb-0000-n1-b{len(line)}.jsonl").write_bytes(line)
    pq.write_table(
        pa.Table.from_pylist([{"id": "x", "error": "t300"}]),
        mix / "part-300-000000-cccccccc.parquet",
    )
    assert list(read_errors(mix, unresolved_only=False)) == [("x", "t100"), ("x", "t200"), ("x", "t300")]
    assert dict(read_errors(mix)) == {"x": "t300"}


def test_hf_dataset_commit_fails_when_gitignore_omits_authoritative_error_file(monkeypatch):
    """P0: huggingface_hub marks .gitignore-matched CommitOperationAdd ops `_should_ignore=True`
    and still returns normally from create_commit(). ParquetSink must fail without clearing
    _pending or advancing rows_written, acknowledge only committed components, and upload ONLY
    the omitted error file on retry once .gitignore is fixed."""
    import huggingface_hub

    committed_batches: list[list[str]] = []
    ignore_jsonl = {"on": True}

    class GitignoreDsApi:
        def create_repo(self, repo, **kw):
            pass

        def create_commit(self, *, operations, **kw):
            committed_batches.append([op.path_in_repo for op in operations])
            for op in operations:
                if ignore_jsonl["on"] and op.path_in_repo.endswith(".jsonl"):
                    op._should_ignore = True
                else:
                    op._should_ignore = False
                op._is_committed = True  # matches huggingface_hub hf_api.py:5307

    monkeypatch.setattr(huggingface_hub, "HfApi", GitignoreDsApi)
    sink = ParquetSink("hf://datasets/owner/ds/data", flush_every=2)
    monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])
    monkeypatch.setattr(sink.fs, "invalidate_cache", lambda path=None: None)

    sink.append({"id": "ok1", "v": 1})
    with pytest.raises(RuntimeError, match=r"ignored authoritative saturate output file"):
        sink.append({"id": "err1", "error": "http 422"})
    # Failed fast (no 4x retry loop), pending preserved, rows_written NOT advanced!
    assert len(committed_batches) == 1 and len(committed_batches[0]) == 3
    assert sink._pending is not None and sink.rows_written == 0
    assert sink._pending.part_written is True and sink._pending.manifest_written is True
    assert all(not c.written for c in sink._pending.error_chunks)

    # Once .gitignore is fixed, retrying flush() uploads ONLY the missing error JSONL!
    ignore_jsonl["on"] = False
    sink.flush()
    assert len(committed_batches) == 2
    assert len(committed_batches[1]) == 1 and committed_batches[1][0].endswith(".jsonl")
    assert sink._pending is None and sink.rows_written == 2

    # Normalized path_in_repo (e.g. "./data" stripped to "data" by CommitOperationAdd) must still
    # be matched back to the original item key so ignored authoritative files cannot be acked.
    committed_norm: list[list[str]] = []
    ignore_jsonl["on"] = True

    class NormGitignoreDsApi:
        def create_repo(self, repo, **kw):
            pass

        def create_commit(self, *, operations, **kw):
            committed_norm.append([op.path_in_repo for op in operations])
            for op in operations:
                op._should_ignore = ignore_jsonl["on"] and op.path_in_repo.endswith(".jsonl")
                op._is_committed = True

    monkeypatch.setattr(huggingface_hub, "HfApi", NormGitignoreDsApi)
    sink_dot = ParquetSink("hf://datasets/owner/ds/./data", flush_every=2)
    monkeypatch.setattr(sink_dot.fs, "glob", lambda *a, **k: [])
    monkeypatch.setattr(sink_dot.fs, "invalidate_cache", lambda path=None: None)
    sink_dot.append({"id": "ok1", "v": 1})
    with pytest.raises(RuntimeError, match=r"ignored authoritative saturate output file"):
        sink_dot.append({"id": "err1", "error": "http 422"})
    assert sink_dot._pending is not None and sink_dot.rows_written == 0
    assert sink_dot._pending.part_written is True and sink_dot._pending.manifest_written is True
    assert all(not c.written for c in sink_dot._pending.error_chunks)
    # CommitOperationAdd actually normalized "./data/..." -> "data/..."
    assert all(not p.startswith("./") for p in committed_norm[0])
    ignore_jsonl["on"] = False
    sink_dot.flush()
    assert len(committed_norm) == 2
    assert len(committed_norm[1]) == 1 and committed_norm[1][0].endswith(".jsonl")
    assert sink_dot._pending is None and sink_dot.rows_written == 2


def test_reusing_failed_sink_across_pump_runs_refuses_until_pending_resolved(tmp_path, monkeypatch):
    """P1: Reusing a ParquetSink with unpublished _pending rows from a failed flush must raise
    in begin_run() BEFORE skip_done() can re-admit those IDs and produce duplicate Parquet rows;
    once flush() resolves _pending, a subsequent pump() cleanly skips them."""
    out = tmp_path / "reuse_failed"
    sink = ParquetSink(out, flush_every=2)
    real_write = sink._write
    fail_writes = {"on": True}

    def flaky_write(path: str, data: bytes, attempts: int = 4) -> None:
        if fail_writes["on"] and ERRORS_DIR in path:
            raise OSError("transient disk error")
        real_write(path, data, attempts=attempts)

    monkeypatch.setattr(sink, "_write", flaky_write)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    rows_in = [{"id": "s1", "text": "a"}, {"id": "e1", "text": "b"}]

    def parse_fn(row, body):
        if row["id"] == "e1":
            raise ValueError("bad row")
        return {"v": row["text"]}

    with StubServer() as stub:
        with pytest.raises(OSError, match="transient disk error"):
            pump(
                rows_in,
                lambda r: {"model": "stub", "messages": [{"role": "user", "content": r["text"]}]},
                parse_fn,
                endpoint=stub.endpoint,
                output=sink,
                window=Fixed(2),
                id_key="id",
                fail_fast=0,
            )
        assert sink._pending is not None

        # Storage recovers, but reusing the unresolved sink directly in pump() MUST fail fast!
        fail_writes["on"] = False
        with pytest.raises(RuntimeError, match="unpublished buffered or pending rows"):
            pump(
                rows_in,
                lambda r: {"model": "stub", "messages": [{"role": "user", "content": r["text"]}]},
                parse_fn,
                endpoint=stub.endpoint,
                output=sink,
                window=Fixed(2),
                id_key="id",
                fail_fast=0,
            )

        # Resolving _pending via flush() then re-running pump() produces ZERO duplicate rows!
        sink.flush()
        assert sink._pending is None
        stats2 = pump(
            rows_in,
            lambda r: {"model": "stub", "messages": [{"role": "user", "content": r["text"]}]},
            parse_fn,
            endpoint=stub.endpoint,
            output=sink,
            window=Fixed(2),
            id_key="id",
            fail_fast=0,
        )
    assert stats2.rows_done_prior == 2 and stats2.rows_processed == 0
    raw_rows = pq.read_table(out).to_pylist()
    assert raw_rows == [{"id": "s1", "v": "a"}]  # strictly no duplicate s1!
    assert dict(read_errors(out)) == {"e1": "client: ValueError: bad row"}


def test_short_writes_complete_on_partial_and_fail_preserving_pending_on_stall(tmp_path, monkeypatch):
    """P1: _write_all completes partial byte writes cleanly, and raises OSError on a stalled
    0-byte short write without marking the error chunk written or losing pending keys."""
    # (a) Partial-progress writer (writes 7 bytes per call) lands an intact, readable JSONL file.
    out_partial = tmp_path / "partial_ok"
    sink_p = ParquetSink(out_partial, flush_every=1)
    real_open = sink_p.fs.open

    class PartialHandle:
        def __init__(self, inner):
            self._inner = inner

        def write(self, data: bytes) -> int:
            chunk = data[:7]
            self._inner.write(chunk)
            return len(chunk)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    with monkeypatch.context() as mp:
        mp.setattr(
            sink_p.fs,
            "open",
            lambda path, mode="rb", **kw: (
                PartialHandle(real_open(path, mode, **kw)) if "w" in mode else real_open(path, mode, **kw)
            ),
        )
        sink_p.append({"id": "p1", "error": "partial-write-handled"})
    assert dict(read_errors(out_partial)) == {"p1": "partial-write-handled"}

    # (b) Stalled short writer (writes 5 bytes then returns 0, OR writes 5 bytes then returns None)
    # fails flush, removes hidden .tmp files, preserves exact pending error key & payload, and
    # succeeds intact once fixed.
    for bad_return in (0, None):
        out_stall = tmp_path / f"short_stall_{bad_return}"
        sink_s = ParquetSink(out_stall, flush_every=1)
        real_open_s = sink_s.fs.open
        stall_mode = {"on": True}
        seen_paths: list[str] = []

        class StallingHandle:
            def __init__(self, inner, bad=bad_return):
                self._inner = inner
                self._bad = bad
                self._calls = 0

            def write(self, data: bytes):
                self._calls += 1
                if self._calls == 1:
                    self._inner.write(data[:5])
                    return 5
                return self._bad

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

        def wrapped_open(path, mode="rb", _real=real_open_s, _seen=seen_paths, _stall=stall_mode, **kw):
            if "w" in mode:
                _seen.append(str(path))
                if _stall["on"]:
                    return StallingHandle(_real(path, mode, **kw))
            return _real(path, mode, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(sink_s.fs, "open", wrapped_open)
            mp.setattr(time, "sleep", lambda _s: None)
            with pytest.raises(OSError, match="short write"):
                sink_s.append({"id": "s1", "error": "must-not-truncate"})
            assert sink_s._pending is not None and not sink_s._pending.error_chunks[0].written
            expected_name = sink_s._pending.error_chunks[0].name
            assert seen_paths and all(not Path(p).exists() for p in seen_paths)  # hidden .tmp files removed!
            assert list((out_stall / ERRORS_DIR).iterdir()) == []

            # Recovery writes under the exact same key and reads back cleanly!
            stall_mode["on"] = False
            sink_s.flush()
        assert sink_s._pending is None
        (landed,) = list((out_stall / ERRORS_DIR).glob("err-*.jsonl"))
        assert landed.name == expected_name
        assert dict(read_errors(out_stall)) == {"s1": "must-not-truncate"}

    # (c) Remote (_local=False) short-write failure removes the partial remote path via fs.rm()
    # and preserves _pending for retry under the same key.
    out_rem = tmp_path / "short_remote"
    sink_r = ParquetSink(out_rem, flush_every=1)
    sink_r._local = False
    real_open_r = sink_r.fs.open
    real_rm_r = sink_r.fs.rm
    removed_remote: list[str] = []
    remote_fail = {"on": True}

    class NoneWriteHandle:
        def __init__(self, inner):
            self._inner = inner

        def write(self, data: bytes):
            self._inner.write(data[:5])
            return None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    def remote_open(path, mode="rb", **kw):
        if "w" in mode and remote_fail["on"]:
            return NoneWriteHandle(real_open_r(path, mode, **kw))
        return real_open_r(path, mode, **kw)

    def tracking_rm(path, *a, **kw):
        removed_remote.append(str(path))
        return real_rm_r(path, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(sink_r.fs, "open", remote_open)
        mp.setattr(sink_r.fs, "rm", tracking_rm)
        mp.setattr(time, "sleep", lambda _s: None)
        with pytest.raises(OSError, match="short write"):
            sink_r.append({"id": "r1", "error": "remote-short"})
        assert sink_r._pending is not None and not sink_r._pending.error_chunks[0].written
        rem_key = f"{sink_r.root}/{ERRORS_DIR}/{sink_r._pending.error_chunks[0].name}"
        assert removed_remote and all(p == rem_key for p in removed_remote)
        assert not Path(rem_key).exists()
        remote_fail["on"] = False
        sink_r.flush()
    assert sink_r._pending is None
    assert dict(read_errors(out_rem)) == {"r1": "remote-short"}


def test_dynamic_map_preserves_keys_sorted_and_accepts_non_nullable_items_across_flushes(tmp_path):
    """Map columns with non-nullable items and/or keys_sorted=True must remain compatible across
    subsequent dynamic flushes after force_nullable normalization, while rejecting unsorted maps
    into a keys_sorted=True pin."""
    from saturate.schema import fit, without_untyped

    map_type = pa.map_(pa.string(), pa.field("value", pa.int64(), nullable=False), keys_sorted=True)
    normalized = without_untyped(map_type, force_nullable=True)
    assert normalized is not None and pa.types.is_map(normalized)
    assert normalized.keys_sorted is True
    assert normalized.item_field.nullable is True
    assert fit(map_type, normalized) == normalized

    # Unsorted map cannot silently claim keys_sorted=True.
    unsorted_type = pa.map_(pa.string(), pa.field("value", pa.int64(), nullable=False), keys_sorted=False)
    assert fit(unsorted_type, normalized) is None

    # End-to-end across two dynamic flushes: second flush with identical MapScalar succeeds!
    out = tmp_path / "dyn_map"
    sink = ParquetSink(out, flush_every=1)
    s1 = pa.scalar([("a", 1), ("b", 2)], type=map_type)
    s2 = pa.scalar([("c", 3)], type=map_type)
    sink.probe({"id": "r1", "m": s1})
    sink.append({"id": "r1", "m": s1})
    sink.probe({"id": "r2", "m": s2})
    sink.append({"id": "r2", "m": s2})
    assert dict(read_errors(out)) == {}
    got = dict(read_output(out))
    assert got == {"r1": {"m": [("a", 1), ("b", 2)]}, "r2": {"m": [("c", 3)]}}

    # Declared non-nullable map resumed dynamically preserves keys_sorted and accepts MapScalar.
    out_decl = tmp_path / "decl_to_dyn_map"
    decl = pa.schema([pa.field("id", pa.string(), nullable=False), pa.field("m", map_type, nullable=False)])
    sink_d = ParquetSink(out_decl, schema=decl, flush_every=1)
    sink_d.append({"id": "d1", "m": [("a", 1)]})
    sink_dyn = ParquetSink(out_decl, flush_every=1)
    sink_dyn.probe({"id": "d2", "m": s2})
    sink_dyn.append({"id": "d2", "m": s2})
    assert dict(read_errors(out_decl)) == {}
    assert dict(read_output(out_decl)) == {"d1": {"m": [("a", 1)]}, "d2": {"m": [("c", 3)]}}

    # FixedSizeList nullable normalization + length mismatch rejection in fit().
    fsl_nn = pa.list_(pa.field("item", pa.int64(), nullable=False), 2)
    fsl_norm = without_untyped(fsl_nn, force_nullable=True)
    assert fsl_norm is not None and pa.types.is_fixed_size_list(fsl_norm)
    assert fsl_norm.value_field.nullable is True
    assert fit(fsl_nn, fsl_norm) == fsl_norm
    assert fit(pa.list_(pa.field("item", pa.int64(), nullable=False), 3), fsl_norm) is None


def test_read_file_with_retry_propagates_memory_and_cancel_errors(tmp_path):
    """MemoryError, ArrowMemoryError, and ArrowCancelled must propagate immediately even with
    propagate_io=False (manifests/schema seeding) instead of retrying or returning None."""
    p = tmp_path / "f.parquet"
    p.write_bytes(b"placeholder")
    sink = ParquetSink(tmp_path)

    for exc_type in (MemoryError, pa.ArrowMemoryError, pa.ArrowCancelled):
        calls = 0

        def boom(_f, _exc=exc_type):
            nonlocal calls
            calls += 1
            raise _exc("resource failure")

        with pytest.raises(exc_type):
            sink_mod._read_file_with_retry(
                sink.fs,
                str(p),
                boom,
                sink_mod._PARQUET_CORRUPT_ERRORS,
                attempts=3,
                propagate_io=False,
            )
        assert calls == 1  # propagated immediately with zero retries


def test_hf_cache_invalidation_non_fatal_on_revision_and_retried_after_ack_interrupt(monkeypatch):
    """1) Explicit @revision HF paths (generic _write_pending path) treat cache-invalidation
    failures as non-fatal so they never block _commit_pending() or mask write errors.
    2) If KeyboardInterrupt interrupts cache invalidation after an acknowledged HF flush, a retry
    flush() skips re-uploading while still retrying cache invalidation."""
    import huggingface_hub

    # (1) @revision fallback: cache invalidation raises on both path and full clear -> flush still
    # commits pending rows without raising, and an authoritative write error is not masked.
    class FakeRevFS:
        def __init__(self, *, fail_write: bool = False):
            self.files: dict[str, bytes] = {}
            self.fail_write = fail_write

        def makedirs(self, *_a, **_kw):
            pass

        def glob(self, *_a, **_kw):
            return []

        def open(self, path, mode="rb", **_kw):
            if "w" in mode:
                if self.fail_write:
                    raise OSError("disk full")

                class _Buf:
                    def __init__(self, store, key):
                        self._store, self._key = store, key
                        self._parts: list[bytes] = []

                    def write(self, data: bytes) -> int:
                        self._parts.append(data)
                        return len(data)

                    def __enter__(self):
                        return self

                    def __exit__(self, *exc):
                        self._store[self._key] = b"".join(self._parts)

                return _Buf(self.files, path)
            raise FileNotFoundError(path)

        def rm(self, path):
            self.files.pop(path, None)

        def invalidate_cache(self, path=None):
            raise RuntimeError("cache clear failed")

    import fsspec

    class _NoopApi:
        def create_repo(self, *a, **kw):
            pass

    monkeypatch.setattr(huggingface_hub, "HfApi", _NoopApi)

    def _make_rev_sink(*, fail_write: bool = False) -> ParquetSink:
        fs = FakeRevFS(fail_write=fail_write)
        with monkeypatch.context() as mp:
            mp.setattr(fsspec, "url_to_fs", lambda _uri: (fs, "datasets/owner/ds@rev/data"))
            sink = ParquetSink("hf://datasets/owner/ds@rev/data", flush_every=1)
        sink._local = False
        sink._hf_fs = True
        assert sink._hf_target() is None  # explicit @revision uses generic _write_pending path
        return sink

    sink_ok = _make_rev_sink(fail_write=False)
    sink_ok.append({"id": "rev1", "v": 1})
    assert sink_ok._pending is None and sink_ok.rows_written == 1  # committed despite invalidation error!

    sink_err = _make_rev_sink(fail_write=True)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    with pytest.raises(OSError, match="disk full"):  # original write error NOT masked by cache failure!
        sink_err.append({"id": "rev2", "v": 2})

    # (2) KeyboardInterrupt during cache invalidation after acknowledged bucket upload:
    # subsequent flush() skips re-uploading (0 extra batch_bucket_files calls) AND retries invalidation!
    uploads: list[list[str]] = []
    inv_calls: list[str | None] = []
    interrupt_first = {"on": True}

    class AckBucketApi:
        def create_bucket(self, *a, **kw):
            pass

        def batch_bucket_files(self, repo_id, *, add=None, delete=None):
            if add:
                uploads.append([k for _, k in add])

    monkeypatch.setattr(huggingface_hub, "HfApi", AckBucketApi)
    sink_b = ParquetSink("hf://buckets/owner/bkt/out", flush_every=1)
    monkeypatch.setattr(sink_b.fs, "glob", lambda *a, **k: [])

    def flaky_inv(path=None):
        inv_calls.append(path)
        if interrupt_first["on"]:
            interrupt_first["on"] = False
            raise KeyboardInterrupt("ctrl-c during cache clear")

    monkeypatch.setattr(sink_b.fs, "invalidate_cache", flaky_inv)
    with pytest.raises(KeyboardInterrupt):
        sink_b.append({"id": "b1", "v": 1})
    assert len(uploads) == 1 and len(inv_calls) == 1
    assert sink_b._pending is not None and sink_b._pending.part_written and sink_b._pending.manifest_written

    # Retry flush(): must NOT upload again, MUST retry cache invalidation, and clear _pending!
    sink_b.flush()
    assert len(uploads) == 1  # zero duplicate uploads
    assert len(inv_calls) == 2  # cache invalidation retried!
    assert sink_b._pending is None and sink_b.rows_written == 1


def test_write_marker_is_atomic_locally_and_retried_without_deleting_sticky_marker_remotely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ParquetSink.write_marker() routes through _write() for local atomicity and remote retries,
    without calling fs.rm() on an existing sticky remote marker on transient failure."""
    import os

    import saturate.sink as sink_mod

    # Local atomic replace path:
    local_out = tmp_path / "local_marker"
    local_sink = ParquetSink(local_out)
    replaces: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaces.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(sink_mod.os, "replace", spy_replace)
    local_sink.write_marker((0, 1))
    assert any(dst.endswith("shard-0.done") and ".tmp" in src for src, dst in replaces)
    assert (local_out / "__saturate/completions/shard-0.done").read_bytes() == b"done"

    # Remote retry path: pre-seed an existing sticky marker and verify BOTH transient recovery
    # AND exhausted failures leave the sticky marker intact (never calling fs.rm()).
    remote_out = tmp_path / "remote_sim"
    remote_sink = ParquetSink(remote_out)
    remote_sink._local = False
    marker_path = remote_out / "__saturate/completions/shard-1.done"
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_bytes(b"done")

    rm_calls: list[str] = []
    open_attempts = 0
    real_open = remote_sink.fs.open

    def flaky_open(path, mode="rb", *a, **kw):
        nonlocal open_attempts
        if str(path).endswith("shard-1.done") and "w" in mode:
            open_attempts += 1
            if open_attempts == 1:
                raise OSError("transient 503")
        return real_open(path, mode, *a, **kw)

    monkeypatch.setattr(remote_sink.fs, "open", flaky_open)
    monkeypatch.setattr(remote_sink.fs, "rm", lambda path, *a, **k: rm_calls.append(str(path)))
    monkeypatch.setattr(sink_mod.time, "sleep", lambda _s: None)
    remote_sink.write_marker((1, 2))
    assert open_attempts == 2
    assert rm_calls == []
    assert marker_path.read_bytes() == b"done"

    # Exhausted remote failure on an already-present sticky marker must NOT delete it.
    monkeypatch.setattr(
        remote_sink.fs,
        "open",
        lambda path, mode="rb", *a, **kw: (_ for _ in ()).throw(OSError("persistent 503")),
    )
    with pytest.raises(OSError, match="persistent 503"):
        remote_sink.write_marker((1, 2))
    assert rm_calls == []
    assert marker_path.read_bytes() == b"done"


def test_live_checks_written_counts_sidecar_errors_and_healed_rows(tmp_path: Path) -> None:
    """bench/live_checks.py::written() reads __saturate/errors/*.jsonl via read_errors()."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "bench" / "live_checks.py"
    spec = importlib.util.spec_from_file_location("bench_live_checks", path)
    assert spec is not None and spec.loader is not None
    live_checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live_checks)

    out = tmp_path / "live_out"
    sink = ParquetSink(out, flush_every=10)
    sink.append({"id": "r0", "reply": "hello"})
    sink.append({"id": "r1", "reply": ""})
    sink.append({"id": "r2", "error": "http 422: bad"})
    sink.flush()
    # Heal r2 in a second flush: historical error attempt remains counted by unresolved_only=False.
    sink.append({"id": "r2", "reply": "fixed"})
    sink.flush()

    got = live_checks.written(str(out))
    assert got == {"rows": 3, "distinct_ids": 3, "error_rows": 1, "empty_replies": 1}
