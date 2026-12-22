"""Tests for JsonlSink, shared zero-pyarrow store helpers, and unified Parquet/JSONL dispatch."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

import saturate._store as store_mod
import saturate.jsonl_sink as jsonl_mod
from saturate import (
    Done,
    JsonlSink,
    ParquetSink,
    RowRejected,
    Stats,
    drain,
    existing_ids,
    read_errors,
    read_output,
    skip_done,
)
from saturate._store import ERRORS_DIR, LOCAL_FLUSH_INTERVAL_S


def test_store_and_jsonl_sink_have_zero_pyarrow_or_datasets_imports():
    """saturate/_store.py and saturate/jsonl_sink.py must remain 100% pyarrow- and datasets-free."""
    for mod in (store_mod, jsonl_mod):
        assert mod.__file__ is not None
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        imported = {
            node.module.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        } | {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        assert "pyarrow" not in imported, f"{mod.__name__} imported pyarrow"
        assert "datasets" not in imported, f"{mod.__name__} imported datasets"


def test_jsonl_sink_roundtrips_irregular_nested_shapes_and_unicode(tmp_path: Path):
    """JsonlSink stores varying/irregular nested JSON shapes cleanly without a fixed schema."""
    out = tmp_path / "irregular"
    sink = JsonlSink(out, flush_every=2)
    rows = [
        ("r1", {"kind": "flat", "score": 0.95, "tags": ["a", "b"], "extra": None}),
        (
            "r2",
            {
                "nested": {"deep": [{"k": True}, {"nums": [1, 2, 3]}]},
                "note": "caf\u00e9 \u2028\u2029",
            },
        ),
        ("r3", {}),  # empty payload is valid in schema-free JSONL
        ("r1", {"kind": "updated", "score": 1.0}),  # latest write wins
    ]
    for rid, payload in rows:
        sink.append(rid, payload)
    sink.close()

    parts = sorted(out.glob("part-*.jsonl"))
    assert len(parts) == 2
    assert not (out / ERRORS_DIR).exists()  # zero error files on clean runs
    # Verify raw lines contain no inline "error" key (binary mode: splits only on b"\n")
    for part in parts:
        with part.open("rb") as f:
            for raw_line in f:
                obj = json.loads(raw_line.decode("utf-8"))
                assert "error" not in obj

    assert existing_ids(out) == {"r1", "r2", "r3"}
    assert dict(read_output(out)) == {
        "r1": {"kind": "updated", "score": 1.0},
        "r2": {"nested": {"deep": [{"k": True}, {"nums": [1, 2, 3]}]}, "note": "caf\u00e9 \u2028\u2029"},
        "r3": {},
    }


def test_jsonl_sink_strict_validation_rejects_without_mutating_state(tmp_path: Path):
    """Non-JSON values, NaN/Infinity, non-string nested keys, lone surrogates, cycles, non-dict,
    and invalid IDs raise RowRejected before mutating buffers, counters, or disk."""
    out = tmp_path / "strict"
    sink = JsonlSink(out, flush_every=10)

    cycle: dict[str, Any] = {}
    cycle["self"] = cycle

    bad_calls: list[tuple[Any, Any]] = [
        ("ok", "not-a-dict"),
        ("ok", 123),
        ("", {"text": "empty id"}),
        (42, {"text": "int id"}),
        ("\ud800", {"text": "surrogate id"}),
        ("ok", {"id": "reserved"}),
        ("ok", {"error": "reserved"}),
        ("nan", {"val": float("nan")}),
        ("inf", {"val": float("inf")}),
        ("ninf", {"val": float("-inf")}),
        ("nested_nan", {"val": {"a": [float("nan")]}}),
        ("int_key", {"val": {1: "a"}}),
        ("none_key", {"val": {None: "x"}}),
        ("bool_key", {"val": {True: "y"}}),
        ("tuple_nested_key", {"val": ({"ok": [{1.5: "z"}]},)}),
        ("bytes_val", {"val": b"raw"}),
        ("set_val", {"val": {1, 2}}),
        ("obj_val", {"val": object()}),
        ("surrogate_val", {"val": "bad\ud800str"}),
        ("surrogate_key", {"\ud800": "bad"}),
        ("cyc", cycle),
    ]
    for rid, payload in bad_calls:
        with pytest.raises(RowRejected) as exc_info:
            sink.append(rid, payload)
        assert "JsonlSink: JsonlSink:" not in str(exc_info.value)
        assert sink._buf == []
        assert sink._buf_bytes == 0
        assert sink._buf_since is None
        assert sink.rows_written == 0
        assert list(out.glob("part-*.jsonl")) == []

    # drain() turns RowRejected into per-row schema errors cleanly.
    async def feed():
        yield Done("good", {}, {"x": 1}, None)
        yield Done("bad_nan", {}, {"x": float("nan")}, None)
        yield Done("bad_key", {}, {"nested": {1: "nope"}}, None)

    stats = asyncio.run(drain(feed(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 2)
    assert stats.error_counts == {"schema": 2}
    assert dict(read_output(out)) == {"good": {"x": 1}}
    assert set(dict(read_errors(out))) == {"bad_nan", "bad_key"}


def test_jsonl_sink_buffers_immutable_bytes_immune_to_caller_mutation(tmp_path: Path):
    """Mutating dicts or lists passed to append() after returning must not affect flushed JSONL."""
    out = tmp_path / "immutable"
    sink = JsonlSink(out, flush_every=10)
    nested = {"items": [1, 2], "meta": {"tag": "original"}}
    row: dict[str, Any] = {"payload": nested}
    sink.append("r1", row)

    # Mutate every level after append() returned.
    row["extra"] = "sneaky"
    nested["items"].append(999)
    nested["meta"]["tag"] = "corrupted"
    sink.flush()

    assert dict(read_output(out)) == {"r1": {"payload": {"items": [1, 2], "meta": {"tag": "original"}}}}


def test_jsonl_sink_shared_error_sidecar_healing_and_skip_done(tmp_path: Path):
    """Error sidecar healing, read_errors(unresolved_only=True/False), existing_ids, and
    skip_done(rows, path, stats=stats) work identically on JSONL dirs and error-only dirs."""
    # (a) Error-only directory (0 parts of either format)
    err_only = tmp_path / "err_only"
    s0 = JsonlSink(err_only, flush_every=1)
    s0.append_error("e1", "http 500 first")
    s0.append_error("e1", "http 502 second")
    s0.append_error("e2", "http 400")
    assert list(err_only.glob("part-*")) == []
    assert list(read_output(err_only)) == []
    assert existing_ids(err_only) == {"e1", "e2"}
    assert existing_ids(err_only, retry_errors=True) == set()
    assert dict(read_errors(err_only, unresolved_only=True)) == {"e1": "http 502 second", "e2": "http 400"}
    assert list(read_errors(err_only, unresolved_only=False)) == [
        ("e1", "http 500 first"),
        ("e1", "http 502 second"),
        ("e2", "http 400"),
    ]
    st0 = Stats()
    rem0 = list(skip_done([("e1", {}), ("e2", {}), ("new", {})], err_only, stats=st0))
    assert rem0 == [("new", {})]
    assert (st0.rows_total, st0.rows_done_prior, st0.rows_errored_prior) == (3, 2, 2)

    # (b) Mixed JSONL dir + error healing
    out = tmp_path / "heal"
    s = JsonlSink(out, flush_every=1)
    s.append("ok1", {"v": 1})
    s.append_error("e1", "fail 1")
    s.append_error("e2", "fail 2")
    assert existing_ids(out) == {"ok1", "e1", "e2"}
    assert existing_ids(out, retry_errors=True) == {"ok1"}
    assert dict(read_errors(out)) == {"e1": "fail 1", "e2": "fail 2"}

    # Heal e1 on retry_errors=True
    s.append("e1", {"v": 100})
    assert existing_ids(out) == {"ok1", "e1", "e2"}
    assert existing_ids(out, retry_errors=True) == {"ok1", "e1"}
    assert dict(read_output(out)) == {"ok1": {"v": 1}, "e1": {"v": 100}}
    assert dict(read_errors(out, unresolved_only=True)) == {"e2": "fail 2"}
    assert list(read_errors(out, unresolved_only=False)) == [("e1", "fail 1"), ("e2", "fail 2")]

    # skip_done(rows, path, stats=stats) tracks rows_errored_prior accurately on JSONL dirs
    st1 = Stats()
    rem1 = list(skip_done([("ok1", {}), ("e1", {}), ("e2", {}), ("fresh", {})], out, stats=st1))
    assert rem1 == [("fresh", {})]
    assert (st1.rows_total, st1.rows_done_prior, st1.rows_errored_prior) == (4, 3, 1)

    st2 = Stats()
    rem2 = list(skip_done([("ok1", {}), ("e1", {}), ("e2", {})], out, retry_errors=True, stats=st2))
    assert rem2 == [("e2", {})]
    assert (st2.rows_total, st2.rows_done_prior, st2.rows_errored_prior) == (3, 2, 0)


@pytest.mark.parametrize(
    "label,bad_bytes",
    [
        ("invalid_utf8", b'{"id":"x","v":1}\n\xff\xfe\n'),
        ("truncated_no_newline", b'{"id":"x","v":1}\n{"id":"y","v":2}'),
        ("empty_file", b""),
        ("non_object", b"[1, 2, 3]\n"),
        ("missing_id", b'{"v": 1}\n'),
        ("empty_id", b'{"id": "", "v": 1}\n'),
        ("inline_error_key", b'{"id": "x", "error": "boom"}\n'),
        ("nan_constant", b'{"id": "x", "v": NaN}\n'),
        ("inf_constant", b'{"id": "x", "v": Infinity}\n'),
        ("malformed_json", b'{"id": "x"\n'),
    ],
)
def test_corrupt_jsonl_parts_warn_and_skip_identically_across_resume_and_readers(
    tmp_path: Path, caplog, label: str, bad_bytes: bytes
):
    """Demonstrably corrupt/truncated part-*.jsonl files warn and skip identically in
    JsonlSink.success_ids(), existing_ids(), read_output(), and read_errors() (no split-brain)."""
    out = tmp_path / label
    sink = JsonlSink(out, flush_every=1)
    sink.append("good", {"v": 1})
    sink.append_error("err1", "http 500")

    corrupt = out / "part-9999999999999-000001-corrupt0.jsonl"
    corrupt.write_bytes(bad_bytes)

    caplog.clear()
    ro = JsonlSink(out, create=False, read_workers=1)
    assert ro.success_ids() == {"good"}
    assert ro.error_ids() == {"err1"}
    assert existing_ids(out, retry_errors=True) == {"good"}
    assert dict(read_output(out)) == {"good": {"v": 1}}
    assert dict(read_errors(out)) == {"err1": "http 500"}
    assert "skipping unreadable" in caplog.text


def test_jsonl_readers_propagate_permission_and_operational_errors(tmp_path: Path, monkeypatch):
    """PermissionError and operational ValueError during open()/iteration must raise rather than
    being silently skipped as corrupt JSONL parts."""
    import fsspec

    out = tmp_path / "perm"
    sink = JsonlSink(out, flush_every=1)
    sink.append("a", {"v": 1})

    real_url_to_fs = fsspec.url_to_fs

    class DenyPartFS:
        protocol = ("file",)

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def glob(self, pattern: str, **kw: Any) -> list[str]:
            return self._inner.glob(pattern, **kw)

        def open(self, path: str, mode: str = "rb", **kw: Any) -> Any:
            if "part-" in path:
                raise PermissionError("access denied")
            return self._inner.open(path, mode, **kw)

    monkeypatch.setattr(
        fsspec,
        "url_to_fs",
        lambda uri: (DenyPartFS(real_url_to_fs(uri)[0]), real_url_to_fs(uri)[1]),
    )
    with pytest.raises(PermissionError, match="access denied"):
        list(read_output(out))
    with pytest.raises(PermissionError, match="access denied"):
        existing_ids(out)


def test_jsonl_sink_pending_flush_retry_settings_triggers_and_hf_batches(tmp_path: Path, monkeypatch):
    """Pending-flush failure refuses append()/begin_run() until flush() succeeds under identical
    keys; flush_bytes and flush_interval_s trigger accurately; invalid settings fail before mkdir;
    HF bucket and dataset flushes batch part + errors in one Hub call."""
    # 1. Invalid settings fail before creating directory.
    for name, ctor in (
        ("flush_every", lambda d: JsonlSink(d, flush_every=0)),
        ("flush_bytes", lambda d: JsonlSink(d, flush_bytes=0)),
        ("flush_interval_s", lambda d: JsonlSink(d, flush_interval_s=-1)),
    ):
        bad_dir = tmp_path / f"bad_{name}"
        with pytest.raises(ValueError):
            ctor(bad_dir)
        assert not bad_dir.exists()

    assert JsonlSink(tmp_path / "def_local").flush_interval_s == LOCAL_FLUSH_INTERVAL_S

    # 2. flush_bytes trigger + pending-flush failure refusal + idempotent retry.
    out = tmp_path / "pending"
    sink = JsonlSink(out, flush_every=100, flush_bytes=80)
    real_write = sink._write
    attempted_paths: list[str] = []
    fail_err = {"on": True}

    def flaky_write(path: str, data: bytes, attempts: int = 4) -> None:
        attempted_paths.append(path)
        if fail_err["on"] and f"/{ERRORS_DIR}/" in path:
            raise OSError("transient error dir failure")
        real_write(path, data, attempts=attempts)

    monkeypatch.setattr(sink, "_write", flaky_write)
    sink.append("ok1", {"text": "x" * 20})
    assert len(sink._buf) == 1
    with pytest.raises(OSError, match="transient error dir failure"):
        sink.append_error("e1", "y" * 80)

    # Part landed once; error file failed -> append() and begin_run() must refuse!
    assert sink._pending is not None and sink._pending.part_written is True
    with pytest.raises(RuntimeError, match="unacknowledged failed flush"):
        sink.append("ok2", {"text": "z"})
    with pytest.raises(RuntimeError, match="unacknowledged failed flush"):
        sink.append_error("e2", "boom")
    with pytest.raises(RuntimeError, match="unpublished buffered or pending rows"):
        sink.begin_run((0, 1))

    # Retry flush() writes ONLY the remaining error chunk, zero duplicate part-*.jsonl!
    fail_err["on"] = False
    sink.flush()
    assert sink._pending is None and sink._buf == [] and sink._buf_bytes == 0
    assert sink.buffered_since() is None and sink.rows_written == 2
    assert len(list(out.glob("part-*.jsonl"))) == 1
    assert [p for p in attempted_paths if "part-" in p] == [str(next(out.glob("part-*.jsonl")))]
    assert dict(read_output(out)) == {"ok1": {"text": "x" * 20}}
    assert dict(read_errors(out)) == {"e1": "y" * 80}

    # 3. flush_interval_s trigger + flush_interval_s=0 disables age flush.
    clock = [100.0]
    monkeypatch.setattr(jsonl_mod.time, "monotonic", lambda: clock[0])
    age_out = tmp_path / "age"
    age_sink = JsonlSink(age_out, flush_every=100, flush_bytes=None, flush_interval_s=5.0)
    age_sink.append("a", {"v": 1})
    assert age_sink.buffered_since() == 100.0
    clock[0] = 104.0
    age_sink.append("b", {"v": 2})
    assert list(age_out.glob("part-*.jsonl")) == []
    clock[0] = 105.0
    age_sink.append("c", {"v": 3})
    assert len(list(age_out.glob("part-*.jsonl"))) == 1
    assert age_sink.buffered_since() is None

    # 4. Lifecycle hooks (begin_run, write_stats, write_telemetry, write_marker).
    age_sink.begin_run((0, 2))
    age_sink.write_telemetry((0, 2), ['{"t":1}'])
    age_sink.write_stats((0, 2), json.dumps({"rows_processed": 3}))
    age_sink.write_marker((0, 2))
    assert (age_out / "__saturate/completions/shard-0.done").read_bytes() == b"done"
    assert json.loads((age_out / "__saturate/completions/stats-0.json").read_text())["rank"] == 0
    assert len(list((age_out / "__saturate/telemetry").glob("telemetry-shard0-*.jsonl"))) == 1

    # 5. Mocked HF bucket and dataset single-call batch commits.
    huggingface_hub = pytest.importorskip("huggingface_hub")
    bucket_adds: list[list[str]] = []
    dataset_ops: list[list[str]] = []

    class FakeApi:
        def create_bucket(self, *a: Any, **kw: Any) -> None:
            pass

        def create_repo(self, *a: Any, **kw: Any) -> None:
            pass

        def batch_bucket_files(self, repo_id: str, *, add: Any = None, delete: Any = None) -> None:
            if add:
                bucket_adds.append([k for _, k in add])

        def create_commit(self, *, operations: Any, **kw: Any) -> None:
            dataset_ops.append([op.path_in_repo for op in operations])

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    b_sink = JsonlSink("hf://buckets/owner/buck/run", flush_every=2)
    monkeypatch.setattr(b_sink.fs, "glob", lambda *a, **k: [])
    monkeypatch.setattr(b_sink.fs, "invalidate_cache", lambda path=None: None)
    b_sink.append("b1", {"v": 1})
    b_sink.append_error("e1", "http 400")
    assert len(bucket_adds) == 1 and len(bucket_adds[0]) == 2
    assert any(k.endswith(".jsonl") and "part-" in k for k in bucket_adds[0])
    assert any(ERRORS_DIR in k for k in bucket_adds[0])

    d_sink = JsonlSink("hf://datasets/owner/ds/run", flush_every=2)
    monkeypatch.setattr(d_sink.fs, "glob", lambda *a, **k: [])
    monkeypatch.setattr(d_sink.fs, "invalidate_cache", lambda path=None: None)
    d_sink.append("d1", {"v": 1})
    d_sink.append_error("e2", "http 500")
    assert len(dataset_ops) == 1 and len(dataset_ops[0]) == 2
    assert any(k.endswith(".jsonl") and "part-" in k for k in dataset_ops[0])
    assert any(ERRORS_DIR in k for k in dataset_ops[0])


def test_mixed_parquet_and_jsonl_directory_is_rejected_everywhere(tmp_path: Path):
    """Mixing part-*.parquet and part-*.jsonl in one directory raises ValueError across
    read_output(), read_errors(), existing_ids(), skip_done(), ParquetSink, and JsonlSink."""
    # (a) Existing Parquet dir rejects JsonlSink success_ids() and flush()
    pq_dir = tmp_path / "pq_only"
    ParquetSink(pq_dir, {"v": int}, flush_every=1).append("p1", {"v": 1})
    js = JsonlSink(pq_dir, flush_every=1)
    with pytest.raises(ValueError, match="already contains Parquet parts"):
        js.success_ids()
    with pytest.raises(ValueError, match="already contains Parquet parts"):
        js.append("j1", {"v": 2})
    assert not js._format_checked
    assert list(pq_dir.glob("part-*.jsonl")) == []

    # (b) Existing JSONL dir rejects ParquetSink success_ids() and flush()
    js_dir = tmp_path / "js_only"
    JsonlSink(js_dir, flush_every=1).append("j1", {"v": 1})
    ps = ParquetSink(js_dir, {"v": int}, flush_every=1)
    with pytest.raises(ValueError, match="already contains JSONL parts"):
        ps.success_ids()
    with pytest.raises(ValueError, match="already contains JSONL parts"):
        ps.append("p1", {"v": 2})
    assert not ps._schema_checked
    assert list(js_dir.glob("part-*.parquet")) == []

    # (c) Manually mixed directory raises ValueError in every reader and sink
    mixed = tmp_path / "mixed"
    ParquetSink(mixed, {"v": int}, flush_every=1).append("p1", {"v": 1})
    (mixed / "part-9999999999999-000001-deadbeef.jsonl").write_text('{"id":"j1","v":2}\n', encoding="utf-8")

    for fn in (
        lambda: list(read_output(mixed)),
        lambda: list(read_errors(mixed)),
        lambda: list(read_errors(mixed, unresolved_only=False)),
        lambda: existing_ids(mixed),
        lambda: list(skip_done([("x", {})], mixed)),
        lambda: ParquetSink(mixed, {"v": int}, create=False).success_ids(),
        lambda: JsonlSink(mixed, create=False).success_ids(),
    ):
        with pytest.raises(ValueError, match=r"keep each output format in its own directory"):
            fn()


def test_legacy_manifest_dir_rejected_by_jsonl_sink_and_error_only_readers(tmp_path: Path):
    """Legacy pre-0.5.0 _manifest/ raises ValueError in JsonlSink and error-only readers."""
    out = tmp_path / "legacy"
    sink = JsonlSink(out, flush_every=1)
    sink.append_error("e1", "http 500")
    (out / "_manifest").mkdir()

    for fn in (
        lambda: JsonlSink(out, create=False).success_ids(),
        lambda: JsonlSink(out, flush_every=1).append("a", {"v": 1}),
        lambda: existing_ids(out),
        lambda: list(read_output(out)),
        lambda: list(read_errors(out)),
        lambda: list(read_errors(out, unresolved_only=False)),
    ):
        with pytest.raises(ValueError, match=r"_manifest/.*0\.4\.x"):
            fn()


def test_first_success_rechecks_opposite_format_and_escaped_bracket_dirs(tmp_path: Path):
    """Covers PR 4b P1 fixes:
    1. Error-only flush or empty success_ids() does NOT cache format ownership; before writing
       its first success part, both JsonlSink and ParquetSink reject a directory where the other
       format has since landed a success part.
    2. Output directories containing glob metacharacters (`run[1]` vs sibling `run1`) stay
       strictly isolated across writes, existing_ids, read_output, read_errors, and format checks."""
    # 1a. JsonlSink(error) -> ParquetSink(success) -> JsonlSink(success) raises.
    d1 = tmp_path / "err_then_pq"
    js = JsonlSink(d1, flush_every=1)
    js.append_error("e1", "http 500")
    pq_s = ParquetSink(d1, {"v": int}, flush_every=1)
    pq_s.append("p1", {"v": 1})
    with pytest.raises(ValueError, match="already contains Parquet parts"):
        js.append("j1", {"v": 2})

    # 1b. ParquetSink(error) -> JsonlSink(success) -> ParquetSink(success) raises.
    d2 = tmp_path / "err_then_jsonl"
    ps = ParquetSink(d2, {"v": int}, flush_every=1)
    ps.append_error("e1", "http 500")
    js2 = JsonlSink(d2, flush_every=1)
    js2.append("j1", {"v": 1})
    with pytest.raises(ValueError, match="already contains JSONL parts"):
        ps.append("p1", {"v": 2})

    # 1c. Empty success_ids() -> other format writes -> first sink refuses to mix.
    d3 = tmp_path / "empty_then_other"
    js3 = JsonlSink(d3, flush_every=1)
    assert js3.success_ids() == set()
    ParquetSink(d3, {"v": int}, flush_every=1).append("p1", {"v": 1})
    with pytest.raises(ValueError, match="already contains Parquet parts"):
        js3.append("j1", {"v": 2})

    # 2. Literal bracket dir `run[1]` vs sibling `run1`: completely isolated!
    bracket_dir = tmp_path / "run[1]"
    sibling_dir = tmp_path / "run1"
    s_bracket = JsonlSink(bracket_dir, flush_every=1)
    s_sibling = ParquetSink(sibling_dir, {"v": int}, flush_every=1)
    s_bracket.append("b1", {"v": "bracket"})
    s_bracket.append_error("be", "bracket err")
    s_sibling.append("s1", {"v": 99})
    s_sibling.append_error("se", "sibling err")

    assert existing_ids(bracket_dir) == {"b1", "be"}
    assert existing_ids(sibling_dir) == {"s1", "se"}
    assert dict(read_output(bracket_dir)) == {"b1": {"v": "bracket"}}
    assert dict(read_output(sibling_dir)) == {"s1": {"v": 99}}
    assert dict(read_errors(bracket_dir)) == {"be": "bracket err"}
    assert dict(read_errors(sibling_dir)) == {"se": "sibling err"}
    # Continuing writes in bracket_dir must NOT see sibling_dir's Parquet parts as a format clash.
    s_bracket.append("b2", {"v": "bracket-2"})
    assert dict(read_output(bracket_dir)) == {"b1": {"v": "bracket"}, "b2": {"v": "bracket-2"}}


def test_read_errors_skips_jsonl_part_scan_when_zero_error_files(tmp_path: Path, monkeypatch):
    """read_errors() on a clean 0-error JSONL directory returns immediately without reading any
    part-*.jsonl files."""
    out = tmp_path / "clean_jsonl"
    sink = JsonlSink(out, flush_every=1)
    for i in range(3):
        sink.append(f"r{i}", {"v": i})

    def _boom(_f: Any) -> set[str]:
        raise AssertionError("read_errors() should not scan JSONL parts when 0 error files exist")

    monkeypatch.setattr(store_mod, "_parse_jsonl_part_ids", _boom)
    assert list(read_errors(out)) == []
    assert list(read_errors(out, unresolved_only=False)) == []
