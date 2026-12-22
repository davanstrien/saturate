"""Tests for ParquetSink (fixed-schema contract), FileSink, readers, and storage helpers."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from saturate import FileSink, ParquetSink, Stats, existing_ids, read_errors, read_output, skip_done


def iter_async(items):
    async def gen():
        for x in items:
            yield x

    return gen()


# ---------------------------------------------------------------------------
# FileSink
# ---------------------------------------------------------------------------


def test_filesink_resume_roundtrip(tmp_path):
    sink = FileSink(tmp_path / "out", ext=".md", key="markdown")
    sink.append({"id": "a", "markdown": "# A", "error": None})
    sink.append({"id": "b", "error": "http 400: nope"})  # failed: no file
    sink.flush()
    assert (tmp_path / "out" / "a.md").read_text() == "# A"
    assert sink.existing_ids() == {"a"}  # the filesystem is the manifest
    sink.append({"id": "a", "markdown": "# A2", "error": None})  # idempotent overwrite
    assert (tmp_path / "out" / "a.md").read_text() == "# A2"


def test_filesink_rejects_unsafe_ids_and_writes_atomically(tmp_path):
    """Ids become filenames — traversal/dotfile ids must raise
    (never write outside the dir or invisibly to resume); writes are atomic."""
    sink = FileSink(tmp_path / "out")
    for bad in ("../evil", "a/b", "", ".", "..", ".hidden"):
        with pytest.raises(ValueError, match="not a safe filename"):
            sink.append({"id": bad, "text": "x", "error": None})
    assert not (tmp_path / "evil.txt").exists()
    sink.append({"id": "ok", "text": "x", "error": None})
    assert sink.existing_ids() == {"ok"}
    assert not list((tmp_path / "out").glob("*.tmp"))  # atomic replace leaves no temp files


def _filesink_pump(rows, parse, out):
    from stub_server import StubServer

    from saturate import Fixed, pump

    def to_request(row):
        return {"model": "stub", "messages": [{"role": "user", "content": row["id"]}]}

    with StubServer() as stub:
        return pump(
            rows,
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=FileSink(out),
            window=Fixed(2),
            id_key="id",
        )


def test_filesink_unwritable_rows_become_error_rows_through_pump(tmp_path, caplog, monkeypatch):
    """Through pump(), a row FileSink cannot write (an unsafe id, or no `key` value in its
    record) is a logged error row, and the other rows land: the run does not abort."""
    rows = [{"id": "ok-1"}, {"id": "a/b"}, {"id": "no-key"}, {"id": "none-value"}, {"id": "ok-2"}]

    def parse(row, body):
        if row["id"] == "no-key":
            return {}
        if row["id"] == "none-value":
            return {"text": None}
        return {"text": body["choices"][0]["message"]["content"]}

    monkeypatch.setenv("AI_AGENT", "1")
    stats = _filesink_pump(rows, parse, tmp_path / "out")
    assert (stats.rows_processed, stats.rows_failed) == (2, 3)
    (hint,) = [h for h in stats.hints if h.startswith("RETRY-ERRORS: 3 rows failed")]
    assert "leave no file" in hint and "re-run the same command" in hint
    assert "run finished with unresolved errors" in caplog.text
    assert "retry_errors=True" not in hint and "retry_errors=True" not in caplog.text
    assert FileSink(tmp_path / "out").existing_ids() == {"ok-1", "ok-2"}
    logged = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FileSink: row")]
    assert len(logged) == 3 and all("runs again next run" in m for m in logged), logged


def test_filesink_with_a_wrong_key_stops_the_run(tmp_path):
    """A wrong key= rejects every record: the first 32 rejected with none accepted stop the
    run, instead of spending requests on the whole input for no files."""
    rows = [{"id": f"r{i}"} for i in range(200)]
    with pytest.raises(RuntimeError, match="the first 32 rows could not be written"):
        _filesink_pump(rows, lambda row, body: {"markdown": "x"}, tmp_path / "out")
    assert FileSink(tmp_path / "out").existing_ids() == set()


def test_filesink_first_rows_check_starts_again_each_run(tmp_path):
    """One FileSink across two pump() runs: a success in the first run does not switch the
    check off for the second, and the first run's rejections do not count in the second."""
    sink = FileSink(tmp_path / "out")
    sink.begin_run((0, 1))
    sink.probe({"id": "a", "text": "x"})
    for i in range(31):
        with pytest.raises(ValueError):
            sink.probe({"id": f"bad{i}"})
    sink.begin_run((0, 1))
    with pytest.raises(ValueError):  # one rejection in the new run: not yet 32
        sink.probe({"id": "b"})
    for i in range(30):
        with pytest.raises(ValueError):
            sink.probe({"id": f"c{i}"})
    with pytest.raises(RuntimeError, match="first 32 rows"):
        sink.probe({"id": "d"})


def test_filesink_rejects_unsafe_ext(tmp_path):
    """ext lands in filenames and must be a safe literal suffix."""
    for bad in ("", ".", "txt", ".t/xt", ".t\\xt", "..txt", ".a\x00b", ".a\x7fb"):
        with pytest.raises(ValueError, match="unsafe ext"):
            FileSink(tmp_path / "out", ext=bad)


def test_filesink_refuses_a_uri():
    """FileSink('hf://...') raises. It must not write to a local directory literally named 'hf:',
    which is lost when a Job ends while the run reports success."""
    with pytest.raises(ValueError, match="local directory"):
        FileSink("hf://datasets/me/out")


# ---------------------------------------------------------------------------
# ParquetSink fixed-schema contract, shorthand, optional id, and resume checks
# ---------------------------------------------------------------------------


def test_parquet_sink_requires_schema_and_supports_dict_shorthand(tmp_path):
    """ParquetSink requires schema=, supports dict shorthand for str/int/float/bool/bytes and
    pa.DataType, and rejects missing/empty/invalid/reserved entries before creating directories."""
    with pytest.raises(ValueError, match="requires schema="):
        ParquetSink(tmp_path / "none", None)
    assert not (tmp_path / "none").exists()

    with pytest.raises(ValueError, match="at least one column"):
        ParquetSink(tmp_path / "empty", {})
    assert not (tmp_path / "empty").exists()

    with pytest.raises(ValueError, match="payload columns only"):
        ParquetSink(tmp_path / "with_id", {"id": str, "text": str})
    assert not (tmp_path / "with_id").exists()

    with pytest.raises(ValueError, match="'error' is reserved"):
        ParquetSink(tmp_path / "with_err", {"text": str, "error": str})
    assert not (tmp_path / "with_err").exists()

    for bad_name in ("", 123):
        with pytest.raises(ValueError, match="non-empty strings"):
            ParquetSink(tmp_path / f"bad_name_{bad_name}", {bad_name: str})

    for bad_type in (list, dict, object, "str", None, list[str], tuple):
        bad_dir = tmp_path / f"bad_type_{id(bad_type)}"
        with pytest.raises(TypeError, match="unsupported schema type"):
            ParquetSink(bad_dir, {"x": bad_type})
        assert not bad_dir.exists()

    # Supported shorthand: str, int, float, bool, bytes, and pa.DataType (positional OR keyword).
    out = tmp_path / "shorthand"
    shorthand = {
        "text": str,
        "count": int,
        "score": float,
        "flag": bool,
        "raw": bytes,
        "tags": pa.list_(pa.string()),
    }
    sink = ParquetSink(out, shorthand, flush_every=2)
    sink.append(
        {
            "id": "r1",
            "text": "hello",
            "count": 42,
            "score": 1.5,
            "flag": True,
            "raw": b"\x00\xff",
            "tags": ["a", "b"],
        }
    )
    sink.append(
        {
            "id": "r2",
            "text": None,
            "count": None,
            "score": 3,  # int -> float64 lossless widening accepted
            "flag": False,
            "raw": None,
            "tags": [],
        }
    )
    assert dict(read_output(out)) == {
        "r1": {
            "text": "hello",
            "count": 42,
            "score": 1.5,
            "flag": True,
            "raw": b"\x00\xff",
            "tags": ["a", "b"],
        },
        "r2": {
            "text": None,
            "count": None,
            "score": 3.0,
            "flag": False,
            "raw": None,
            "tags": [],
        },
    }
    written_schema = pq.read_schema(next(out.glob("part-*.parquet")))
    assert written_schema.field("id") == pa.field("id", pa.string(), nullable=False)
    assert written_schema.field("text").type == pa.string()
    assert written_schema.field("count").type == pa.int64()
    assert written_schema.field("score").type == pa.float64()
    assert written_schema.field("flag").type == pa.bool_()
    assert written_schema.field("raw").type == pa.binary()
    assert pa.types.is_list(written_schema.field("tags").type)


def test_parquet_sink_explicit_schema_optional_id_normalization_and_errors(tmp_path):
    """Explicit pa.Schema / .arrow_schema tolerates omitted id (auto-prepended), string or
    large_string id anywhere (normalized to col 0 non-null string), rejects non-string id,
    rejects 'error', rejects duplicates, and rejects zero payload columns."""
    # Omitted id -> auto-prepended as non-null string at col 0.
    out_omit = tmp_path / "omit_id"
    s_omit = ParquetSink(out_omit, schema=pa.schema([("label", pa.string())]), flush_every=1)
    s_omit.append({"id": "r1", "label": "pos"})
    assert pq.read_schema(next(out_omit.glob("part-*.parquet"))) == pa.schema(
        [pa.field("id", pa.string(), nullable=False), ("label", pa.string())]
    )

    # Present string / large_string id (even not at col 0) -> normalized to col 0 non-null string
    # while preserving BOTH schema-level and id field-level metadata.
    for tag, id_type in (("str", pa.string()), ("large", pa.large_string())):
        out = tmp_path / f"id_{tag}"
        meta = {b"huggingface": b'{"info": {"features": {"label": {"dtype": "string"}}}}'}
        id_meta = {b"source": b"original-id"}
        schema = pa.schema(
            [("label", pa.string()), pa.field("id", id_type, metadata=id_meta)],
            metadata=meta,
        )
        sink = ParquetSink(out, schema=schema, flush_every=1)
        sink.append({"id": "r1", "label": "ok"})
        on_disk = pq.read_schema(next(out.glob("part-*.parquet")))
        assert on_disk.names == ["id", "label"]
        assert on_disk.field("id") == pa.field("id", pa.string(), nullable=False)
        assert on_disk.field("id").metadata == id_meta
        assert (on_disk.metadata or {}).get(b"huggingface") == meta[b"huggingface"]

    # Non-string id -> rejected.
    with pytest.raises(ValueError, match="'id' must be string"):
        ParquetSink(tmp_path / "bad_id", schema=pa.schema([("id", pa.int64()), ("label", pa.string())]))

    # 'error' column -> rejected.
    for err_schema in (
        pa.schema([("id", pa.string()), ("error", pa.string()), ("label", pa.string())]),
        pa.schema([("error", pa.string()), ("label", pa.string())]),
    ):
        with pytest.raises(ValueError, match="remove the 'error' column") as exc_err:
            ParquetSink(tmp_path / f"bad_err_{id(err_schema)}", schema=err_schema)
        assert "__saturate/errors/*.jsonl" in str(exc_err.value)
        assert "read_errors()" in str(exc_err.value)

    # Zero payload columns -> rejected.
    for empty_schema in (pa.schema([]), pa.schema([("id", pa.string())])):
        with pytest.raises(ValueError, match="at least one payload column"):
            ParquetSink(tmp_path / f"empty_{id(empty_schema)}", schema=empty_schema)


@pytest.mark.parametrize(
    "fields, dup",
    [
        ([("id", pa.string()), ("id", pa.int64())], "id"),
        ([("id", pa.string()), ("x", pa.int64()), ("x", pa.string())], "x"),
    ],
)
def test_declared_schema_rejects_duplicate_field_names(tmp_path, fields, dup):
    with pytest.raises(ValueError, match=f"duplicate field names.*{dup}"):
        ParquetSink(tmp_path, schema=pa.schema(fields))


def test_exact_top_level_keys_and_strict_python_type_checks(tmp_path):
    """Missing declared keys (even nullable) are rejected; explicit None is allowed for
    nullable fields; extra keys and silent PyArrow coercions (str<->binary, bool->number,
    float->int) are rejected cleanly in both probe() and append()."""
    sink = ParquetSink(
        tmp_path,
        {"text": str, "count": int, "score": float, "raw": bytes, "flag": bool},
        flush_every=10,
    )
    valid = {"id": "ok", "text": None, "count": 1, "score": 2, "raw": None, "flag": True}
    sink.probe(valid)
    sink.append(valid)

    # Missing declared nullable key -> ValueError naming the missing field.
    missing_rec = {"id": "m", "text": "hi", "count": 1, "score": 1.0, "flag": True}
    with pytest.raises(ValueError, match=r"missing declared field.*raw"):
        sink.probe(missing_rec)
    with pytest.raises(ValueError, match=r"missing declared field.*raw"):
        sink.append(missing_rec)

    # Extra undeclared key -> ValueError naming the extra field.
    extra_rec = {**valid, "id": "x", "surprise": 1}
    with pytest.raises(ValueError, match=r"outside the declared schema.*surprise"):
        sink.probe(extra_rec)
    with pytest.raises(ValueError, match=r"outside the declared schema.*surprise"):
        sink.append(extra_rec)

    # Silent PyArrow coercions rejected.
    bad_coercions = [
        ("str->binary", {**valid, "raw": "hello"}),
        ("bytes->str", {**valid, "text": b"hello"}),
        ("bool->int", {**valid, "count": True}),
        ("bool->float", {**valid, "score": False}),
        ("float->int", {**valid, "count": 2.5}),
        ("integral-float->int", {**valid, "count": 2.0}),
    ]
    for _label, rec in bad_coercions:
        with pytest.raises(TypeError, match="expected"):
            sink.probe(rec)
        with pytest.raises(TypeError, match="expected"):
            sink.append(rec)

    sink.flush()
    assert dict(read_output(tmp_path)) == {
        "ok": {"text": None, "count": 1, "score": 2.0, "raw": None, "flag": True}
    }


def test_resume_footer_schema_compatibility_and_mismatch_errors(tmp_path):
    """Resuming with the same schema (including pa.list_(...) item/element roundtrip) succeeds;
    resuming or writing with a mismatched schema or mismatched b'huggingface' metadata raises
    loudly in both existing_ids() and direct append()/flush()/drain()."""
    import asyncio

    from saturate.core import Done
    from saturate.sink import drain

    # 1. Matching schema with pa.list_(pa.string()) (Arrow 'item' -> Parquet 'element') resumes cleanly.
    out = tmp_path / "list_resume"
    s1 = ParquetSink(out, {"tags": pa.list_(pa.string()), "score": float}, flush_every=1)
    s1.append({"id": "r1", "tags": ["a", "b"], "score": 1.5})

    s2 = ParquetSink(out, {"tags": pa.list_(pa.string()), "score": float}, flush_every=1)
    assert s2.existing_ids() == {"r1"}
    s2.append({"id": "r2", "tags": ["c"], "score": 2.5})
    assert dict(read_output(out)) == {
        "r1": {"tags": ["a", "b"], "score": 1.5},
        "r2": {"tags": ["c"], "score": 2.5},
    }

    # 2. Mismatched column/type raises loudly in existing_ids(), direct flush(), and direct drain().
    wrong_schema = {"tags": pa.list_(pa.int64()), "score": float}
    bad_existing = ParquetSink(out, wrong_schema, create=False)
    with pytest.raises(ValueError, match=r"schema mismatch.*use the same schema to resume"):
        bad_existing.existing_ids()
    assert not bad_existing._schema_checked

    # Direct append/flush without calling existing_ids() first also catches mismatch before writing!
    parts_before = list(out.glob("part-*.parquet"))
    bad_direct = ParquetSink(out, wrong_schema, flush_every=1)
    with pytest.raises(ValueError, match=r"schema mismatch.*use the same schema to resume"):
        bad_direct.append({"id": "r3", "tags": [1], "score": 3.0})
    assert not bad_direct._schema_checked
    assert list(out.glob("part-*.parquet")) == parts_before

    # Direct drain() without skip_done() aborts cleanly (never swallows mismatch as row error).
    bad_drain = ParquetSink(out, wrong_schema, flush_every=1)
    with pytest.raises(ValueError, match=r"schema mismatch"):
        asyncio.run(drain(iter_async([Done("r3", {}, {"tags": [1], "score": 3.0}, None, {})]), bad_drain))
    assert not bad_drain._schema_checked
    assert list(out.glob("part-*.parquet")) == parts_before

    # 3. Mismatched b'huggingface' ClassLabel metadata raises even when physical Arrow types match!
    datasets = pytest.importorskip("datasets")
    hf_out = tmp_path / "hf_meta"
    f1 = datasets.Features({"label": datasets.ClassLabel(names=["neg", "pos"])})
    f2 = datasets.Features({"label": datasets.ClassLabel(names=["cat", "dog"])})
    ParquetSink(hf_out, f1, flush_every=1).append({"id": "r1", "label": 0})
    assert ParquetSink(hf_out, f1, create=False).existing_ids() == {"r1"}
    with pytest.raises(ValueError, match="schema mismatch"):
        ParquetSink(hf_out, f2, create=False).existing_ids()


def test_direct_append_snapshots_mutable_byte_buffers(tmp_path):
    """Mutating a caller bytearray / memoryview after ParquetSink.append() must not corrupt
    earlier buffered rows before flush()."""
    scratch = bytearray(b"row-0000")
    sink = ParquetSink(tmp_path, {"blob": bytes}, flush_every=10)
    sink.append({"id": "r0", "blob": memoryview(scratch)})
    scratch[:] = b"row-1111"
    sink.append({"id": "r1", "blob": scratch})
    scratch[:] = b"XXXXXXXX"
    sink.flush()
    assert dict(read_output(tmp_path)) == {
        "r0": {"blob": b"row-0000"},
        "r1": {"blob": b"row-1111"},
    }


def test_parquet_path_roundtrip(tmp_path):
    sink = ParquetSink(tmp_path, {"text": str})
    sink.append({"id": "a", "text": "ready", "error": None})
    sink.flush()
    assert existing_ids(tmp_path) == {"a"}
    assert dict(read_output(tmp_path)) == {"a": {"text": "ready"}}


def test_read_output_healing_rule(tmp_path):
    sink = ParquetSink(str(tmp_path), {"out": str}, flush_every=10)
    sink.append({"id": "x", "out": None, "error": "transport: boom"})  # healed later
    sink.append({"id": "x", "out": "good", "error": None})
    sink.append({"id": "y", "out": None, "error": "http 500 after retries"})  # error-only: skipped
    sink.append({"id": "z", "out": "fine", "error": None})
    sink.flush()
    sink.append({"id": "x", "out": None, "error": "later failure"})  # never replaces a success
    sink.append({"id": "z", "out": "latest", "error": None})  # latest success still wins
    sink.flush()
    got = dict(read_output(str(tmp_path)))
    assert got == {"x": {"out": "good"}, "z": {"out": "latest"}}
    assert dict(read_errors(str(tmp_path))) == {"y": "http 500 after retries"}


def test_parquet_readers_avoid_dataset_scans_on_python_handles(tmp_path, monkeypatch):
    """Arrow #50482 can hang at exit after a successful read. Guard the trigger, not the timing."""
    uri = f"memory://{tmp_path.name}/reads"
    sink = ParquetSink(uri, {"text": str}, flush_every=1)
    sink.append({"id": "bad", "error": "failed"})
    sink.append({"id": "ok", "text": "later column", "error": None})
    read_table = pq.read_table

    def reject_handle(source, *args, **kwargs):
        if hasattr(source, "read"):
            pytest.fail("pq.read_table on a Python file handle")
        return read_table(source, *args, **kwargs)

    class CheckedFile(pq.ParquetFile):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._pre_buffer = kwargs.get("pre_buffer")

        def read(self, *args, **kwargs):
            if self._pre_buffer is not False or kwargs.get("use_threads") is not False:
                pytest.fail("Parquet reads must set pre_buffer=False and use_threads=False")
            return super().read(*args, **kwargs)

    monkeypatch.setattr(pq, "read_table", reject_handle)
    monkeypatch.setattr(pq, "ParquetFile", CheckedFile)
    assert dict(read_output(uri)) == {"ok": {"text": "later column"}}
    assert ParquetSink(uri, {"text": str}).existing_ids(retry_errors=True) == {"ok"}


def test_read_output_skips_duplicate_columns(tmp_path, caplog):
    invalid = pa.Table.from_arrays([["x"], ["failed"], [None]], names=["id", "error", "error"])
    pq.write_table(invalid, tmp_path / "part-bad.parquet")
    assert dict(read_output(str(tmp_path))) == {}
    assert "skipping unreadable" in caplog.text


@pytest.mark.parametrize("names", [["error"], ["other"], ["id", "id"], ["id", "id", "error"]])
def test_existing_ids_skips_parts_with_missing_or_ambiguous_columns(tmp_path, names):
    sink = ParquetSink(str(tmp_path), {"v": str}, flush_every=1)
    sink.append({"id": "real", "v": "ok", "error": None})
    invalid = pa.Table.from_arrays([["bogus"]] * len(names), names=names)
    pq.write_table(invalid, tmp_path / "part-uncovered.parquet")  # unreadable part: retry its rows
    assert sink.existing_ids() == {"real"}


def test_mixed_success_error_parts_union(tmp_path):
    """Successes land in clean part-*.parquet (no error column); errors land in
    __saturate/errors/*.jsonl (zero Parquet part on error-only flushes)."""
    import pyarrow.dataset as ds

    sink = ParquetSink(str(tmp_path), {"response": str}, flush_every=1)
    sink.append({"id": "ok1", "response": "fine", "error": None})  # part 1: clean success
    sink.append({"id": "bad1", "error": "http 400: nope"})  # error sidecar only, no part
    parts = sorted(str(p) for p in tmp_path.glob("part-*.parquet"))
    assert len(parts) == 1
    t = ds.dataset(parts, format="parquet").to_table()
    assert t.column_names == ["id", "response"]
    assert t.to_pylist() == [{"id": "ok1", "response": "fine"}]
    assert dict(read_errors(tmp_path)) == {"bad1": "http 400: nope"}


def test_error_row_first_keeps_success_columns(tmp_path):
    """Partitioning before Arrow construction keeps error rows out of Parquet parts while
    preserving every success column."""
    sink = ParquetSink(str(tmp_path), {"text": str}, flush_every=2)
    sink.append({"id": "bad", "error": "http 400: nope"})
    sink.append({"id": "ok", "text": "hi", "error": None})
    part = sorted(tmp_path.glob("part-*.parquet"))[0]
    table = pq.read_table(part)
    assert "error" not in table.column_names
    assert table.to_pylist() == [{"id": "ok", "text": "hi"}]
    assert dict(read_errors(tmp_path)) == {"bad": "http 400: nope"}


def test_declared_schema_is_stable_in_any_order(tmp_path):
    """Every part frames to the fixed declared schema, whatever order rows arrive in."""
    import pyarrow.dataset as ds

    schema = pa.schema([("id", pa.string()), ("text", pa.string()), ("score", pa.float64())])
    sink = ParquetSink(str(tmp_path), schema, flush_every=1)
    sink.append({"id": "e", "error": "http 400: nope"})  # error-only first -> sidecar only
    sink.append({"id": "a", "text": None, "score": None, "error": None})  # explicit None for nullable
    sink.append({"id": "b", "text": "hi", "score": 1.5, "error": None})
    parts = sorted(str(p) for p in tmp_path.glob("part-*.parquet"))
    assert len(parts) == 2
    t = ds.dataset(parts, format="parquet").to_table()
    assert t.schema.field("score").type == pa.float64() and len(t) == 2
    assert dict(read_errors(str(tmp_path))) == {"e": "http 400: nope"}
    with pytest.raises(ValueError, match="outside the declared schema"):
        sink.append({"id": "x", "text": "ok", "score": 1.0, "surprise": 1, "error": None})


def test_declared_type_mismatch_becomes_error_row(tmp_path):
    """The probe validates against the declared schema: wrong types, overflow ints, missing
    fields, and extra fields become durable error records under drain()."""
    import asyncio

    from saturate.core import Done
    from saturate.sink import drain

    schema = pa.schema([("id", pa.string()), ("score", pa.float64())])
    usage = {"prompt_tokens": 2, "completion_tokens": 3}

    async def results():
        yield Done("bad-type", {}, {"score": "not-a-number"}, None, usage)
        yield Done("bad-overflow", {}, {"score": 10**1000}, None, usage)
        yield Done("bad-extra", {}, {"score": 1.0, "surprise": 1}, None, usage)
        yield Done("bad-missing", {}, {}, None, usage)
        yield Done("good", {}, {"score": 1.5}, None, usage)
        yield Done("bad-request", {}, None, "http 400", {})

    sink = ParquetSink(str(tmp_path), schema, flush_every=1)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 5)
    assert (stats.prompt_tokens, stats.completion_tokens) == (10, 15)
    assert sink.existing_ids(retry_errors=True) == {"good"}  # bad rows durable + healable
    assert set(dict(read_errors(str(tmp_path)))) == {
        "bad-type",
        "bad-overflow",
        "bad-extra",
        "bad-missing",
        "bad-request",
    }


def test_declared_schema_allows_nonnullable_id_and_user_fields(tmp_path):
    """Success-only Parquet parts allow non-nullable user fields; null values are rejected in
    both probe() and direct append()."""
    import asyncio

    from saturate.core import Done
    from saturate.sink import drain

    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("score", pa.float64(), nullable=False),
            pa.field("label", pa.string(), nullable=False),
            pa.field(
                "meta",
                pa.struct([pa.field("tag", pa.string(), nullable=False)]),
                nullable=True,
            ),
            pa.field("items", pa.list_(pa.field("item", pa.int64(), nullable=False)), nullable=True),
        ]
    )
    sink = ParquetSink(tmp_path / "run", schema, flush_every=2)
    rows = [
        Done("ok1", {}, {"score": 1.5, "label": "pos", "meta": {"tag": "t1"}, "items": [1, 2]}, None, {}),
        Done("ok2", {}, {"score": 2.0, "label": "neg", "meta": None, "items": None}, None, {}),
        Done("null-score", {}, {"score": None, "label": "pos", "meta": None, "items": None}, None, {}),
        Done("missing-label", {}, {"score": 1.0, "meta": None, "items": None}, None, {}),
        Done(
            "null-nested",
            {},
            {"score": 1.0, "label": "pos", "meta": {"tag": None}, "items": None},
            None,
            {},
        ),
        Done(
            "null-list-item",
            {},
            {"score": 1.0, "label": "pos", "meta": None, "items": [1, None]},
            None,
            {},
        ),
        Done("http-err", {}, None, "http 500", {}),
    ]
    stats = asyncio.run(drain(iter_async(rows), sink))
    assert (stats.rows_processed, stats.rows_failed) == (2, 5)
    assert sink.existing_ids(retry_errors=True) == {"ok1", "ok2"}
    assert set(dict(read_errors(tmp_path / "run"))) == {
        "null-score",
        "missing-label",
        "null-nested",
        "null-list-item",
        "http-err",
    }
    assert dict(read_output(tmp_path / "run")) == {
        "ok1": {"score": 1.5, "label": "pos", "meta": {"tag": "t1"}, "items": [1, 2]},
        "ok2": {"score": 2.0, "label": "neg", "meta": None, "items": None},
    }
    for part in (tmp_path / "run").glob("part-*.parquet"):
        assert pq.read_schema(part) == schema

    # Direct append without probe() fails fast at append() before buffering!
    direct = ParquetSink(tmp_path / "direct", schema, flush_every=10)
    with pytest.raises(ValueError, match="non-nullable"):
        direct.append({"id": "bad", "score": None, "label": "pos", "meta": None, "items": None})
    direct.flush()
    assert list((tmp_path / "direct").glob("part-*.parquet")) == []


def test_declared_schema_error_row_is_durable(tmp_path):
    """An ordinary error Done under a declared schema lands in __saturate/errors/*.jsonl
    with zero Parquet parts created."""
    import asyncio

    from saturate.core import Done
    from saturate.sink import drain

    sink = ParquetSink(str(tmp_path), {"score": float}, flush_every=1)
    asyncio.run(drain(iter_async([Done("x", {}, None, "http 500 after retries", {})]), sink))
    assert sink.existing_ids() == {"x"}
    assert sink.existing_ids(retry_errors=True) == set()
    assert list(tmp_path.glob("part-*.parquet")) == []
    assert dict(read_errors(str(tmp_path))) == {"x": "http 500 after retries"}


def test_generic_sink_not_subject_to_arrow_rules(tmp_path):
    """A custom sink without probe() is not subject to Arrow serialization rules
    (validation belongs to sinks that supply probe())."""
    import asyncio

    from saturate.core import Done
    from saturate.sink import drain

    class Rendered:
        def __str__(self):
            return "# rendered"

    class TextCollector:
        def __init__(self) -> None:
            self.items: dict[str, str] = {}

        def existing_ids(self, retry_errors: bool = False) -> set[str]:
            return set(self.items)

        def append(self, record: dict) -> None:
            if record.get("error") is None:
                self.items[str(record["id"])] = str(record["markdown"])

        def flush(self) -> None:
            pass

    sink = TextCollector()
    stats = asyncio.run(drain(iter_async([Done("a", {}, {"markdown": Rendered()}, None, {})]), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 0)
    assert sink.items == {"a": "# rendered"}


def test_parquet_sink_rejects_invalid_ids_and_error_types_at_boundary(tmp_path):
    """ParquetSink requires non-empty valid UTF-8 string ids and str|None error values."""
    sink = ParquetSink(str(tmp_path), {"score": int}, flush_every=2)
    for bad_id in (None, "", 7, "\ud800"):
        with pytest.raises(ValueError, match="record id"):
            sink.append({"id": bad_id, "score": 3, "error": None})
        with pytest.raises(ValueError, match="record id"):
            sink.probe({"id": bad_id, "score": 3, "error": None})
    with pytest.raises(TypeError, match="record error"):
        sink.append({"id": "b", "error": 123})
    with pytest.raises(TypeError, match="record error"):
        sink.probe({"id": "b", "error": 123})
    assert sink.existing_ids() == set()


def test_begin_run_gives_each_run_its_own_telemetry_file(tmp_path):
    sink = ParquetSink(str(tmp_path), {"v": str})
    sink.begin_run((0, 1))
    sink.write_telemetry((0, 1), ["{}"])  # run 1 crashes before its marker
    sink.begin_run((0, 1))
    sink.write_telemetry((0, 1), ["{}"])
    assert len(list(tmp_path.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))) == 2


def test_part_read_retries_transient_errors(tmp_path, monkeypatch):
    """A transient remote failure (a 429 under concurrent reads) must not mark a part
    unreadable and re-pay its rows: the read is retried before giving up."""
    from saturate import sink as sink_mod

    sink = ParquetSink(str(tmp_path), {"text": str}, flush_every=1)
    sink.append({"id": "a", "text": "x", "error": None})
    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: None)
    real_open, calls = sink.fs.open, {"n": 0}

    def flaky_open(path, *a, **k):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise OSError("429 Too Many Requests")
        return real_open(path, *a, **k)

    monkeypatch.setattr(sink.fs, "open", flaky_open)
    assert sink.existing_ids() == {"a"}


def test_schema_rejected_for_custom_sink_objects():
    """pump(schema=) is never silently ignored: a custom sink object with a schema raises."""
    from saturate.sink import as_sink

    class Custom:
        def existing_ids(self, retry_errors=False):
            return set()

        def append(self, r):
            pass

        def flush(self):
            pass

    with pytest.raises(ValueError, match="pass it to your sink"):
        as_sink(Custom(), schema={"text": str})


def test_nonserializable_parse_value_becomes_error_row(tmp_path):
    """{'value': object()} passes the dict check but cannot be stored: it becomes a
    healable error row under drain()."""
    import asyncio
    import uuid

    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("bad-obj", {}, {"value": object()}, None, {})
        yield Done("bad-uuid", {}, {"value": uuid.uuid4()}, None, {})
        yield Done("good", {}, {"value": 1}, None, {})

    sink = ParquetSink(str(tmp_path), {"value": int}, flush_every=1)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 2)
    assert sink.existing_ids(retry_errors=True) == {"good"}


def test_skip_done_with_external_set():
    stats = Stats()
    rows = [("a", {}), ("b", {}), ("b", {}), ("c", {})]
    kept = [i for i, _ in skip_done(iter(rows), done={"a"}, stats=stats)]
    assert kept == ["b", "c"]
    assert (stats.rows_total, stats.rows_done_prior, stats.rows_deduped) == (4, 1, 1)


def test_reserved_columns_win_over_parse(tmp_path):
    """Parse returning its own 'id' must not break resume."""
    import asyncio
    import json as _json

    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("row-1", {}, {"id": "chatcmpl-xyz", "text": "hi"}, None, {})

    sink = ParquetSink(str(tmp_path), {"text": str}, flush_every=1)
    asyncio.run(drain(results(), sink))
    assert sink.existing_ids() == {"row-1"}
    # stats sidecar (CONTRACT §5): exact counts + geometry for storage-only readers
    sink.write_stats((2, 4), _json.dumps({"rows_processed": 1, "rows_failed": 0}))
    got = _json.loads((tmp_path / "__saturate" / "completions" / "stats-2.json").read_text())
    assert (got["rank"], got["world"], got["rows_processed"]) == (2, 4, 1)


def test_content_id_rejects_objects():
    """Unstable reprs must be refused, not silently hashed."""
    from saturate.source import content_id

    class FakeImage:
        pass

    with pytest.raises(TypeError, match="non-JSON"):
        content_id({"image": FakeImage()})


def test_retry_after_http_date():
    """Retry-After parses delta-seconds (with whitespace) and RFC 9110 HTTP-dates, and never raises."""
    import time
    from email.utils import formatdate

    from saturate.transport import _parse_retry_after

    assert _parse_retry_after("3.5") == 3.5
    assert _parse_retry_after(" 5 ") == 5.0
    assert _parse_retry_after("0") == 0.0
    assert _parse_retry_after(None) is None
    assert _parse_retry_after("") is None
    assert _parse_retry_after("   ") is None
    assert _parse_retry_after("²") is None
    assert _parse_retry_after("٥") is None
    assert _parse_retry_after("nan") is None
    assert _parse_retry_after("inf") is None
    assert _parse_retry_after("-1") is None
    assert _parse_retry_after("-0.0") is None
    assert _parse_retry_after("+5") is None
    assert _parse_retry_after("1_000") is None
    assert _parse_retry_after("1e2") is None
    assert _parse_retry_after("9" * 400) == float("inf")
    assert _parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0.0  # past date clamps
    future = _parse_retry_after(formatdate(time.time() + 60, usegmt=True))
    assert future is not None and 0.0 < future <= 65.0
    assert _parse_retry_after("not-a-date") is None


def test_parse_retry_after_fuzz_never_raises():
    """Any arbitrary Retry-After header value either parses to a non-negative non-NaN float or None."""
    import math

    from hypothesis import example, given

    from saturate.transport import _parse_retry_after

    @given(st.one_of(st.none(), st.text()))
    @example("²")
    @example("٥")
    @example(" 5 ")
    @example("1.5.3")
    @example("nan")
    @example("inf")
    @example("-3")
    @example("-0.0")
    @example("+5")
    @example("1_000")
    @example("1e308")
    @example("9" * 400)
    @example("1 jan , 1:2:3 GMT")
    def check(value):
        got = _parse_retry_after(value)
        assert got is None or (
            isinstance(got, float) and not math.isnan(got) and got >= 0.0 and math.copysign(1.0, got) > 0
        )

    check()


def test_hf_buckets_uri_resolves_offline():
    """#7: bucket output paths must work at the packaged [hf] floor — an
    hf://buckets/... URI resolves to HfFileSystem with the bucket path intact,
    no network and no token involved."""
    import fsspec
    from huggingface_hub import HfFileSystem

    fs, root = fsspec.url_to_fs("hf://buckets/owner/name/runs/out")
    assert isinstance(fs, HfFileSystem)
    assert root.endswith("buckets/owner/name/runs/out")


def test_hf_output_repo_autocreated(tmp_path, monkeypatch):
    """0.1.1: a fresh hf:// output path ensures the dataset repo / bucket exists (private,
    exist_ok) at construction."""
    calls = []

    class FakeApi:
        def create_repo(self, repo, **kw):
            calls.append(("repo", repo, kw.get("repo_type"), kw.get("private")))

        def create_bucket(self, repo, **kw):
            calls.append(("bucket", repo, kw.get("private")))

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    ParquetSink("hf://datasets/owner/name/runs/out", {"v": str})
    ParquetSink("hf://buckets/owner/name/runs/out", {"v": str})
    assert ("repo", "owner/name", "dataset", True) in calls
    assert ("bucket", "owner/name", True) in calls
    ParquetSink(str(tmp_path / "datasets/owner/name"), {"v": str})  # local lookalike: untouched
    assert len(calls) == 2


def test_hf_autocreate_needs_exact_protocol_match(monkeypatch):
    """Only the HF filesystem gets a repo auto-created: a protocol name that merely
    contains "hf" is not it, while HfFileSystem's alias tuple is."""
    calls = []

    class FakeApi:
        def create_repo(self, repo, **kw):
            calls.append(repo)

        def create_bucket(self, repo, **kw):
            calls.append(repo)

    class FakeFs:
        def __init__(self, protocol):
            self.protocol = protocol

        def makedirs(self, path, exist_ok=False):
            pass

    import fsspec
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(fsspec, "url_to_fs", lambda uri: (FakeFs("shfs"), "datasets/owner/name/runs"))
    ParquetSink("shfs://datasets/owner/name/runs", {"v": str})
    assert calls == []
    monkeypatch.setattr(fsspec, "url_to_fs", lambda uri: (FakeFs(("hf",)), "datasets/owner/name/runs"))
    ParquetSink("hf://datasets/owner/name/runs", {"v": str})
    assert calls == ["owner/name"]


def test_existing_ids_concurrent_reads_match_sequential(tmp_path):
    """Resume reads parts and error files on a thread pool: the result must match sequential
    execution, skipping corrupt parts while recovering every valid id."""
    sink = ParquetSink(str(tmp_path), {"v": int}, flush_every=1)
    ids = {f"row-{i:03d}" for i in range(200)}
    for i, id_ in enumerate(sorted(ids)):
        if i % 7 == 0:
            sink.append({"id": id_, "error": "http 500: nope"})
        else:
            sink.append({"id": id_, "v": i, "error": None})
    parts = sorted(tmp_path.glob("part-*.parquet"))
    err_files = sorted((tmp_path / "__saturate" / "errors").glob("err-*.jsonl"))
    errored = {f"row-{i:03d}" for i in range(200) if i % 7 == 0}
    assert len(parts) == 200 - len(errored)
    assert len(err_files) == len(errored)
    assert not (tmp_path / "__saturate" / "manifest").exists()
    (tmp_path / "part-9999999999999-000000-corrupt.parquet").write_bytes(b"not parquet")
    for workers in (16, 1):
        s = ParquetSink(str(tmp_path), {"v": int}, read_workers=workers)
        assert s.existing_ids() == ids
        assert s.existing_ids(retry_errors=True) == ids - errored


def test_existing_ids_warns_on_many_part_files(tmp_path, caplog):
    """Past ~1000 parts, resume cost on a remote store is the per-file round-trip;
    say so once and point at the knob (flush_every)."""
    schema = pa.schema([pa.field("id", pa.string(), nullable=False), ("v", pa.int64())])
    table = pa.Table.from_pylist([{"id": "x", "v": 1}], schema=schema)
    for i in range(1001):
        pq.write_table(table, tmp_path / f"part-{i:05d}.parquet")
    assert ParquetSink(str(tmp_path), {"v": int}).existing_ids() == {"x"}
    err = caplog.text
    assert "resume: reading 1001 part files" in err and "flush_every" in err


def test_flush_defaults_are_a_thousand_rows_or_an_age(tmp_path):
    """Every output flushes by size or age: 1000 rows, or the oldest buffered row 10 s old
    locally and 60 s remotely, where each write is a slow commit."""
    local = ParquetSink(str(tmp_path), {"v": int})
    assert (local.flush_every, local.flush_interval_s) == (1000, 10.0)
    remote = ParquetSink(f"memory://{tmp_path.name}/remote", {"v": int})  # any non-local fsspec store
    assert (remote.flush_every, remote.flush_interval_s) == (1000, 60.0)
    explicit = ParquetSink(
        f"memory://{tmp_path.name}/explicit", {"v": int}, flush_every=5, flush_interval_s=2.0
    )
    assert (explicit.flush_every, explicit.flush_interval_s) == (5, 2.0)


def test_buffer_flushes_by_age_before_it_fills(tmp_path, monkeypatch):
    """A slow remote run must not hold rows in memory for hours waiting for 1000 of them:
    the append that finds the oldest buffered row older than flush_interval_s flushes."""
    import saturate.sink as sink_mod

    now = [100.0]
    monkeypatch.setattr(sink_mod.time, "monotonic", lambda: now[0])
    sink = ParquetSink(str(tmp_path), {"v": int}, flush_every=1000, flush_interval_s=60.0)
    sink.append({"id": "a", "v": 1, "error": None})
    now[0] += 59.0
    sink.append({"id": "b", "v": 2, "error": None})
    assert list(tmp_path.glob("part-*.parquet")) == []  # neither full nor old yet
    now[0] += 1.0
    sink.append({"id": "c", "v": 3, "error": None})  # the oldest row is now 60 s old
    parts = list(tmp_path.glob("part-*.parquet"))
    assert len(parts) == 1 and pq.read_table(parts[0]).num_rows == 3
    now[0] += 59.0
    sink.append({"id": "d", "v": 4, "error": None})  # the clock restarts at the next buffered row
    assert len(list(tmp_path.glob("part-*.parquet"))) == 1


def _flaky_open(sink, fail_times: int, monkeypatch, match: str = "part-"):
    real_open = sink.fs.open
    calls = {"failed": 0}

    def open_(path, mode="rb", *a, **k):
        if "w" in mode and match in path.rsplit("/", 1)[-1] and calls["failed"] < fail_times:
            calls["failed"] += 1
            raise OSError("503 Service Unavailable (transient)")
        return real_open(path, mode, *a, **k)

    monkeypatch.setattr(sink.fs, "open", open_)
    return calls


def test_a_transient_part_write_error_is_retried_under_the_same_name(tmp_path, monkeypatch):
    """Transient errors on a part upload (two 503s here) are retried under the same name."""
    import saturate.sink as sink_mod

    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: None)
    sink = ParquetSink(str(tmp_path), {"out": int}, flush_every=2)
    calls = _flaky_open(sink, fail_times=2, monkeypatch=monkeypatch)
    for i in range(4):
        sink.append({"id": str(i), "out": i, "error": None})
    assert calls["failed"] == 2
    parts = sorted(tmp_path.glob("part-*.parquet"))
    assert len(parts) == 2  # one part per flush — the retries left no extra files
    assert sink.existing_ids() == {"0", "1", "2", "3"}
    assert dict(read_output(str(tmp_path))) == {str(i): {"out": i} for i in range(4)}


def test_a_persistent_part_write_error_still_raises_and_leaves_no_partial_part(tmp_path, monkeypatch):
    import saturate.sink as sink_mod

    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: None)
    sink = ParquetSink(str(tmp_path), {"v": int}, flush_every=1)
    calls = _flaky_open(sink, fail_times=99, monkeypatch=monkeypatch)
    with pytest.raises(OSError, match="503"):
        sink.append({"id": "a", "v": 1, "error": None})
    assert calls["failed"] == 4  # the first try plus three retries
    assert list(tmp_path.glob("part-*.parquet")) == []
    assert sink.existing_ids() == set()  # nothing durable: the row is safely re-run


def test_a_local_part_write_leaves_no_truncated_part_or_temp_file(tmp_path, monkeypatch):
    """A kill mid-write leaves no truncated part-*.parquet to break whole-dir readers: local
    parts are written to a dot-prefixed temp name and then moved."""
    import saturate.sink as sink_mod

    class Killed(BaseException):
        pass

    sink = ParquetSink(str(tmp_path), {"v": int}, flush_every=1)

    def half_write(table, f, **kw):
        f.write(b"PAR1 truncated")
        raise Killed()

    monkeypatch.setattr(sink_mod.pq, "write_table", half_write)
    monkeypatch.setattr(sink.fs, "rm", lambda *a, **k: None)  # the process is gone: no cleanup
    with pytest.raises(Killed):
        sink.append({"id": "a", "v": 1, "error": None})
    assert list(tmp_path.glob("part-*.parquet")) == []  # at most a dot-prefixed temp no reader globs
    monkeypatch.undo()
    sink.flush()  # "a" was still buffered (never left _pending because _prepare_flush raised Killed)
    sink.append({"id": "b", "v": 2, "error": None})
    assert len(list(tmp_path.glob("part-*.parquet"))) == 2
    assert sink.existing_ids() == {"a", "b"}


def test_drain_closes_the_results_stream_when_the_sink_fails(tmp_path):
    """A sink error closes the upstream generator."""
    import asyncio

    from saturate.core import Done
    from saturate.sink import drain

    closed = []

    async def results():
        try:
            for i in range(10):
                yield Done(str(i), {}, {"v": i}, None, {})
        finally:
            closed.append(True)

    class Broken:
        def existing_ids(self, retry_errors: bool = False) -> set[str]:
            return set()

        def append(self, rec):
            raise OSError("disk full")

        def flush(self):
            pass

    async def run():
        gen = results()
        with pytest.raises(OSError):
            await drain(gen, Broken())
        assert closed == [True]  # closed by drain itself, not later by the loop's shutdown

    asyncio.run(run())


def test_hf_a_missing_output_read_then_created_is_writable(monkeypatch):
    """fsspec shares one HfFileSystem per process. A resume check on an output whose repo does
    not exist yet caches "missing"; the sink then creates the repo, and must clear that entry."""
    from types import SimpleNamespace
    from typing import cast

    import huggingface_hub
    from huggingface_hub import HfFileSystem
    from huggingface_hub.errors import RepositoryNotFoundError

    import saturate

    repo = "owner/created-after-a-missing-read"
    exists = {"repo": False}

    def repo_info(self, repo_id, *args, **kwargs):
        if repo_id == repo and not exists["repo"]:
            response = SimpleNamespace(
                status_code=404, headers={}, request=SimpleNamespace(url="https://huggingface.co")
            )
            raise RepositoryNotFoundError(f"{repo_id} not found", response=cast(Any, response))
        return object()

    class FakeApi:
        def create_repo(self, repo_id, **kwargs):
            exists["repo"] = True

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", repo_info)
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(HfFileSystem, "makedirs", lambda self, *a, **k: None)
    uri = f"hf://datasets/{repo}/out"

    assert saturate.existing_ids(uri) == set()  # read-only: caches the repo as missing
    sink = ParquetSink(uri, {"v": str})  # creates it
    assert exists["repo"]
    sink.fs.resolve_path(f"{sink.root}/part-0.parquet")  # no FileNotFoundError: "missing" is cleared


def test_a_declared_schema_rejects_undeclared_nested_keys(tmp_path):
    """An undeclared key at any depth (inside lists too) is refused like a top-level one, naming
    the key."""
    import asyncio

    from saturate.core import Done
    from saturate.sink import drain

    schema = pa.schema(
        [
            ("id", pa.string()),
            ("m", pa.struct([("a", pa.int64())])),
            ("items", pa.list_(pa.struct([("k", pa.string())]))),
        ]
    )
    sink = ParquetSink(str(tmp_path), schema, flush_every=1)
    rows = [
        Done("ok", {}, {"m": {"a": 1}, "items": [{"k": "x"}]}, None, {}),
        Done("nested", {}, {"m": {"a": 1, "b": "lost"}, "items": None}, None, {}),
        Done("in-list", {}, {"m": None, "items": [{"k": "x", "z": 2}]}, None, {}),
    ]
    stats = asyncio.run(drain(iter_async(rows), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 2)
    assert sink.existing_ids(retry_errors=True) == {"ok"}
    with pytest.raises(ValueError, match=r"m\.b"):
        sink.probe({"id": "x", "m": {"a": 1, "b": "lost"}, "items": None, "error": None})
    with pytest.raises(ValueError, match=r"items\[\]\.z"):
        sink.append({"id": "y", "m": None, "items": [{"k": "x", "z": 2}], "error": None})


def test_a_declared_output_loads_with_load_dataset_and_read_table(tmp_path):
    """Nothing beside the parts is read as data. Parquet parts store successes only (no error
    column); errors live in __saturate/errors/ and are skipped by raw loaders."""
    datasets = pytest.importorskip("datasets")
    import pyarrow.dataset as ds

    sink = ParquetSink(str(tmp_path), {"text": str}, flush_every=1)
    sink.append({"id": "bad", "error": "HTTP 400"})  # first flush: error sidecar only, no part
    for i in range(4):
        sink.append({"id": f"r{i}", "text": f"row {i}", "error": None})
    sink.write_telemetry((0, 1), ['{"t": 1}'])
    sink.write_stats((0, 1), "{}")
    sink.write_marker((0, 1))
    loaded = datasets.load_dataset(str(tmp_path), split="train")
    assert sorted(loaded["id"]) == ["r0", "r1", "r2", "r3"]
    assert set(loaded.column_names) == {"id", "text"}
    assert pq.read_table(str(tmp_path)).num_rows == 4
    assert ds.dataset(str(tmp_path), format="parquet").count_rows() == 4
    assert dict(read_errors(str(tmp_path))) == {"bad": "HTTP 400"}


def test_an_output_in_a_subdirectory_loads_with_data_dir(tmp_path):
    """The README writes to .../data inside a dataset repo; load_dataset takes data_dir=."""
    datasets = pytest.importorskip("datasets")

    sink = ParquetSink(str(tmp_path / "data"), {"text": str}, flush_every=1)
    sink.append({"id": "r0", "text": "row 0", "error": None})
    sink.write_marker((0, 1))
    (tmp_path / "README.md").write_text("# results\n")
    loaded = datasets.load_dataset(str(tmp_path), data_dir="data", split="train")
    assert loaded["id"] == ["r0"]


def test_a_remote_style_output_round_trips(tmp_path):
    """Object stores have no directories: a glob of a missing prefix returns nothing, and the
    nested __saturate/ paths need no makedirs. memory:// behaves that way."""
    import fsspec

    out = f"memory://saturate-{tmp_path.name}"
    sink = ParquetSink(out, {"text": str}, flush_every=1)
    assert sink.existing_ids() == set()  # no output yet
    sink.append({"id": "r0", "text": "row 0", "error": None})
    sink.write_telemetry((0, 1), ['{"t": 1}'])
    sink.write_marker((0, 1))
    fs = fsspec.filesystem("memory")
    root = out.removeprefix("memory://")
    assert fs.glob(f"{root}/part-*.parquet")
    assert not fs.glob(f"{root}/__saturate/manifest/*")
    assert fs.glob(f"{root}/__saturate/telemetry/telemetry-*.jsonl")
    assert ParquetSink(out, {"text": str}).existing_ids() == {"r0"}


def test_hf_bucket_flush_uses_single_batch_call(monkeypatch):
    """hf://buckets flushes upload part + errors in one batch_bucket_files() call using
    in-memory parquet bytes and invalidate the HfFileSystem cache."""
    import huggingface_hub

    batch_calls = []

    class FakeApi:
        def create_bucket(self, repo, **kw):
            pass

        def batch_bucket_files(self, bucket_id, *, add=None, delete=None, **kw):
            batch_calls.append((bucket_id, add, delete))

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    invalidated: list[str | None] = []
    for uri, expected_prefix in (
        ("hf://buckets/owner/buck", ""),
        ("hf://buckets/owner/buck/runs/out", "runs/out/"),
    ):
        batch_calls.clear()
        sink = ParquetSink(uri, {"text": str}, flush_every=2)
        monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])
        monkeypatch.setattr(sink.fs, "invalidate_cache", lambda path=None: invalidated.append(path))
        monkeypatch.setattr(
            sink.fs, "open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not use fs.open"))
        )
        invalidated.clear()
        sink.append({"id": "r0", "text": "a", "error": None})
        sink.append({"id": "r1", "text": None, "error": "http 400"})
        assert len(batch_calls) == 1
        bucket_id, add, delete = batch_calls[0]
        assert bucket_id == "owner/buck" and delete is None and len(add) == 2
        (part_bytes, part_key), (err_bytes, err_key) = add
        assert part_key.startswith(f"{expected_prefix}part-") and part_key.endswith(".parquet")
        part_name = part_key.rsplit("/", 1)[-1]
        assert err_key.startswith(f"{expected_prefix}__saturate/errors/err-") and err_key.endswith(".jsonl")
        err_name = err_key.rsplit("/", 1)[-1]
        part_table = pq.read_table(pa.BufferReader(part_bytes))
        assert part_table.column_names == ["id", "text"]
        assert part_table.to_pylist() == [{"id": "r0", "text": "a"}]
        assert err_bytes == b'{"id":"r1","error":"http 400"}\n'
        assert invalidated == [
            f"{sink.root}/{part_name}",
            f"{sink.root}/__saturate/errors/{err_name}",
        ]
        assert sink.rows_written == 2


def test_hf_bucket_flush_retries_and_cleans_up_on_failure(monkeypatch, caplog):
    """Transient bucket batch errors retry under the same keys; a persistent failure or
    non-Exception interrupt (including during retry backoff) best-effort deletes
    uploaded keys and preserves the buffered rows."""
    import huggingface_hub

    import saturate.sink as sink_mod

    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: None)

    attempts = []
    deletes = []

    class FlakyBucketApi:
        def create_bucket(self, repo, **kw):
            pass

        def batch_bucket_files(self, bucket_id, *, add=None, delete=None, **kw):
            if delete is not None:
                deletes.append((bucket_id, delete))
                return
            attempts.append([k for _, k in add or ()])
            if len(attempts) <= 2:
                raise OSError("503 Service Unavailable")

    monkeypatch.setattr(huggingface_hub, "HfApi", FlakyBucketApi)
    sink = ParquetSink("hf://buckets/owner/buck/out", {"text": str}, flush_every=1)
    monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])
    sink.append({"id": "r0", "text": "ok", "error": None})
    assert len(attempts) == 3 and attempts[0] == attempts[1] == attempts[2]
    assert deletes == [] and sink.rows_written == 1

    attempts.clear()
    deletes.clear()

    class BrokenBucketApi:
        def create_bucket(self, repo, **kw):
            pass

        def batch_bucket_files(self, bucket_id, *, add=None, delete=None, **kw):
            if delete is not None:
                deletes.append((bucket_id, delete))
                raise OSError("cleanup 503")
            attempts.append([k for _, k in add or ()])
            raise OSError("partial batch failure")

    monkeypatch.setattr(huggingface_hub, "HfApi", BrokenBucketApi)
    sink = ParquetSink("hf://buckets/owner/buck/out", {"text": str}, flush_every=1)
    monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])
    invalidated: list[str | None] = []
    monkeypatch.setattr(sink.fs, "invalidate_cache", lambda path=None: invalidated.append(path))
    with pytest.raises(OSError, match="partial batch failure"):
        sink.append({"id": "r0", "text": "x", "error": None})
    assert len(attempts) == 4
    (part_key,) = attempts[0]
    part_name = part_key.rsplit("/", 1)[-1]
    assert deletes == [("owner/buck", [part_key])]
    assert "cleanup of" in caplog.text and "cleanup 503" in caplog.text
    assert invalidated == [f"{sink.root}/{part_name}"] and sink.rows_written == 0
    assert len(sink._buf) == 1 and sink.buffered_since() is not None

    class Interrupted(BaseException):
        pass

    attempts.clear()
    deletes.clear()

    class FailThenInterruptSleepApi:
        def create_bucket(self, repo, **kw):
            pass

        def batch_bucket_files(self, bucket_id, *, add=None, delete=None, **kw):
            if delete is not None:
                deletes.append((bucket_id, delete))
                return
            attempts.append([k for _, k in add or ()])
            raise OSError("transient 503")

    monkeypatch.setattr(huggingface_hub, "HfApi", FailThenInterruptSleepApi)
    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: (_ for _ in ()).throw(Interrupted()))
    sink = ParquetSink("hf://buckets/owner/buck/out", {"text": str}, flush_every=1)
    monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])
    with pytest.raises(Interrupted):
        sink.append({"id": "r0", "text": "x", "error": None})
    assert len(attempts) == 1
    assert len(deletes) == 1 and deletes[0][1] == [attempts[0][0]]


def test_hf_dataset_flush_uses_single_create_commit(monkeypatch):
    """hf://datasets flushes land part (+ error chunks) in one create_commit() call, building
    fresh CommitOperationAdd instances on retry, invalidating cache, and raising on failure."""
    import huggingface_hub
    from huggingface_hub import CommitOperationAdd

    import saturate.sink as sink_mod

    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: None)
    commits = []

    class FlakyDatasetApi:
        def create_repo(self, repo, **kw):
            pass

        def create_commit(self, *, repo_id, repo_type, operations, commit_message, **kw):
            commits.append((repo_id, repo_type, list(operations), commit_message))
            if len(commits) == 1:
                raise OSError("429 Too Many Requests")

    monkeypatch.setattr(huggingface_hub, "HfApi", FlakyDatasetApi)
    sink = ParquetSink("hf://datasets/owner/ds/data", {"text": str}, flush_every=1)
    monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])
    invalidated: list[str | None] = []
    monkeypatch.setattr(sink.fs, "invalidate_cache", lambda path=None: invalidated.append(path))
    monkeypatch.setattr(
        sink.fs, "open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not use fs.open"))
    )
    sink.append({"id": "r0", "text": "hello", "error": None})
    assert len(commits) == 2
    repo_id, repo_type, ops_first, msg = commits[0]
    _, _, ops_second, _ = commits[1]
    assert (repo_id, repo_type) == ("owner/ds", "dataset") and msg.startswith("saturate: flush part-")
    assert len(ops_second) == 1 and isinstance(ops_second[0], CommitOperationAdd)
    assert ops_first[0] is not ops_second[0]
    assert ops_second[0].path_in_repo.startswith("data/part-")
    part_name = ops_second[0].path_in_repo.rsplit("/", 1)[-1]
    assert pq.read_table(pa.BufferReader(ops_second[0].path_or_fileobj)).to_pylist() == [
        {"id": "r0", "text": "hello"}
    ]
    assert invalidated == [f"{sink.root}/{part_name}"] and sink.rows_written == 1

    commits.clear()

    class BrokenDatasetApi:
        def create_repo(self, repo, **kw):
            pass

        def create_commit(self, *, repo_id, repo_type, operations, commit_message, **kw):
            commits.append(commit_message)
            raise OSError("503 Service Unavailable")

    monkeypatch.setattr(huggingface_hub, "HfApi", BrokenDatasetApi)
    sink = ParquetSink("hf://datasets/owner/ds/data", {"text": str}, flush_every=1)
    monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])
    invalidated.clear()

    def flaky_invalidate(path=None):
        invalidated.append(path)
        if path is not None:
            raise OSError("network down during resolve_path")

    monkeypatch.setattr(sink.fs, "invalidate_cache", flaky_invalidate)
    with pytest.raises(OSError, match="503 Service Unavailable"):
        sink.append({"id": "r1", "text": "fail", "error": None})
    assert len(commits) == 4 and len(invalidated) == 2 and invalidated[1] is None
    assert len(sink._buf) == 1 and sink.buffered_since() is not None


def test_hf_flush_falls_back_on_explicit_revision(monkeypatch):
    """Explicit @revision dataset paths fall back to the generic _write() path."""
    import huggingface_hub

    class DummyApi:
        def create_repo(self, repo, **kw):
            pass

    monkeypatch.setattr(huggingface_hub, "HfApi", DummyApi)
    rev_sink = ParquetSink("hf://datasets/owner/ds@dev/out", {"v": int}, flush_every=1)
    monkeypatch.setattr(rev_sink.fs, "glob", lambda *a, **k: [])
    assert rev_sink._hf_target() is None
    written = []
    monkeypatch.setattr(rev_sink, "_write", lambda path, table: written.append(path))
    monkeypatch.setattr(rev_sink.fs, "makedirs", lambda *a, **k: None)
    rev_sink.append({"id": "r0", "v": 1, "error": None})
    assert len(written) == 1


def test_writer_resets_flush_timer_after_size_triggered_flush(tmp_path):
    """When ParquetSink flushes internally on flush_every, _Writer mirrors its real buffer clock
    so the quiet-buffer timer does not fire early for a row buffered right after that flush."""
    import asyncio
    import time

    from saturate.core import Done
    from saturate.sink import drain

    sink = ParquetSink(str(tmp_path), {"v": int}, flush_every=2, flush_interval_s=1.0)
    events: dict[str, int] = {}

    async def results():
        yield Done("r0", {}, {"v": 0}, None, {})
        yield Done("r1", {}, {"v": 1}, None, {})  # size flush writes part 1
        deadline = time.monotonic() + 2.0
        while len(list(tmp_path.glob("part-*.parquet"))) < 1 and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.02)
        assert len(list(tmp_path.glob("part-*.parquet"))) == 1
        await asyncio.sleep(0.6)  # 0.6 s since r0
        yield Done("r2", {}, {"v": 2}, None, {})  # freshly buffered at ~0.6 s
        await asyncio.sleep(0.5)  # ~1.1 s since r0 (> 1.0 s), but only ~0.5 s since r2
        events["parts_before_interval"] = len(list(tmp_path.glob("part-*.parquet")))
        deadline = time.monotonic() + 3.0
        while len(list(tmp_path.glob("part-*.parquet"))) < 2 and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.02)
        events["parts_after_interval"] = len(list(tmp_path.glob("part-*.parquet")))

    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (3, 0)
    assert events["parts_before_interval"] == 1  # no spurious early timer flush
    assert events["parts_after_interval"] == 2  # real quiet-buffer flush fires after r2's full interval


def test_empty_string_error_is_treated_as_failed_not_done(tmp_path):
    """An empty diagnostic string error="" is still an error row (non-null error):
    existing_ids(retry_errors=True) must not skip it, and error_only_ids must include it."""
    import asyncio

    from saturate.core import Done
    from saturate.sink import drain

    sink = ParquetSink(str(tmp_path), {"v": str}, flush_every=1)

    async def results():
        yield Done("e1", {}, {}, "", {})

    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (0, 1)
    assert list(read_output(str(tmp_path))) == []
    fresh = ParquetSink(str(tmp_path), {"v": str})
    assert fresh.existing_ids() == {"e1"}
    assert fresh.existing_ids(retry_errors=True) == set()
    assert fresh.error_only_ids == {"e1"}


def test_parquet_sink_error_only_ids_initialized_before_existing_ids(tmp_path):
    """error_only_ids is always initialized at construction, even with create=False."""
    sink = ParquetSink(tmp_path / "missing", {"v": str}, create=False)
    assert sink.error_only_ids == set()
    assert not (tmp_path / "missing").exists()


def test_parquet_sink_arrow_schema_duck_typing_preserves_metadata(tmp_path):
    """ParquetSink accepts any `.arrow_schema` carrier (ArrowSchemaLike) without importing
    datasets, resolves it once at construction, and preserves Arrow metadata on data parts."""
    import ast
    import inspect

    import saturate.sink as sink_mod
    from saturate import ArrowSchemaLike, pump
    from saturate.sink import as_sink

    tree = ast.parse(Path(sink_mod.__file__).read_text(encoding="utf-8"))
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
    assert "datasets" not in imported
    assert "flush_bytes" not in inspect.signature(pump).parameters
    assert not hasattr(sink_mod, "_UNSET")

    meta = {b"huggingface": b'{"info": {"features": {"img": {"_type": "Image"}}}}'}
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("img", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        ],
        metadata=meta,
    )

    class FeaturesCarrier:
        def __init__(self, arrow: pa.Schema) -> None:
            self._arrow = arrow
            self.calls = 0

        @property
        def arrow_schema(self) -> pa.Schema:
            self.calls += 1
            return self._arrow

    carrier: ArrowSchemaLike = FeaturesCarrier(schema)
    sink = as_sink(tmp_path / "out", flush_every=1, schema=carrier)
    assert isinstance(sink, ParquetSink)
    assert carrier.calls == 1
    carrier._arrow = pa.schema([("id", pa.string())])
    sink.append({"id": "r1", "img": {"bytes": b"\x89PNG", "path": "a.png"}, "error": None})
    sink.append({"id": "r2", "error": "http 400"})
    assert carrier.calls == 1

    parts = sorted((tmp_path / "out").glob("part-*.parquet"))
    assert len(parts) == 1
    part_schema = pq.read_schema(parts[0])
    assert part_schema.metadata is not None
    assert part_schema.metadata.get(b"huggingface") == meta[b"huggingface"]
    assert not (tmp_path / "out" / "__saturate" / "manifest").exists()
    assert dict(read_errors(tmp_path / "out")) == {"r2": "http 400"}

    class BadCarrier:
        arrow_schema = "not-a-schema"

    for bad in (123, BadCarrier(), FeaturesCarrier):
        bad_dir = tmp_path / f"bad-{id(bad)}"
        with pytest.raises(TypeError, match=r"\.arrow_schema"):
            ParquetSink(bad_dir, schema=bad)
        assert not bad_dir.exists()


def test_parquet_sink_datasets_features_roundtrip(tmp_path):
    """Real datasets.Features (both with and without 'id') round-trips through ParquetSink with
    b'huggingface' metadata intact so load_dataset decodes Image() and preserves ClassLabel names."""
    import asyncio
    import io

    datasets = pytest.importorskip("datasets")
    pil_image = pytest.importorskip("PIL.Image")

    from saturate.core import Done
    from saturate.sink import drain

    # Features WITHOUT 'id' works cleanly (dispatches via .arrow_schema before dict shorthand!).
    features = datasets.Features(
        {
            "img": datasets.Image(),
            "label": datasets.ClassLabel(names=["cat", "dog"]),
        }
    )
    buf = io.BytesIO()
    pil_image.new("RGB", (6, 4), color=(10, 20, 30)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    out = tmp_path / "ds_out"
    sink = ParquetSink(out, features, flush_every=1)
    rows = [
        Done("ok-1", {}, {"img": {"bytes": png_bytes, "path": "a.png"}, "label": 1}, None, {}),
        Done("bad-extra", {}, {"img": {"bytes": png_bytes, "oops": 1}, "label": 0}, None, {}),
        Done("err-1", {}, None, "http 500", {}),
    ]
    stats = asyncio.run(drain(iter_async(rows), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 2)

    loaded = datasets.load_dataset(str(out), split="train")
    assert loaded.features["label"].names == ["cat", "dog"]
    assert set(loaded.column_names) == {"id", "img", "label"}
    by_id = {row["id"]: row for row in loaded}
    assert set(by_id) == {"ok-1"}
    assert isinstance(by_id["ok-1"]["img"], pil_image.Image)
    assert by_id["ok-1"]["img"].size == (6, 4)
    assert by_id["ok-1"]["label"] == 1
    errs = dict(read_errors(out))
    assert set(errs) == {"bad-extra", "err-1"} and errs["err-1"] == "http 500"

    from saturate.schema import pyarrow_version

    fixed_features = datasets.Features(
        {
            "id": datasets.Value("string"),
            "fixed_items": datasets.List({"k": datasets.Value("string")}, length=1),
        }
    )
    fixed_out = tmp_path / "fixed_out"
    if pyarrow_version() < (26, 0):
        with pytest.raises(ValueError, match="fixed_items.*PyArrow"):
            ParquetSink(fixed_out, fixed_features, flush_every=10)
        assert not fixed_out.exists()
    else:
        fixed_sink = ParquetSink(fixed_out, fixed_features, flush_every=10)
        fixed_rows = [
            Done("ok-1", {}, {"fixed_items": [{"k": "v"}]}, None, {}),
            Done("bad-fixed-list", {}, {"fixed_items": [{"k": "v", "unexpected": 42}]}, None, {}),
            Done("err-1", {}, None, "http 500", {}),
        ]
        fixed_stats = asyncio.run(drain(iter_async(fixed_rows), fixed_sink))
        assert (fixed_stats.rows_processed, fixed_stats.rows_failed) == (1, 2)
        assert len(list(fixed_out.glob("part-*.parquet"))) == 1
        assert fixed_sink.existing_ids() == {"ok-1", "bad-fixed-list", "err-1"}
        assert fixed_sink.existing_ids(retry_errors=True) == {"ok-1"}
        assert list(read_output(fixed_out)) == [("ok-1", {"fixed_items": [{"k": "v"}]})]
        assert set(dict(read_errors(fixed_out))) == {"bad-fixed-list", "err-1"}
        loaded_mixed = datasets.load_dataset(str(fixed_out), split="train")
        assert loaded_mixed.to_list() == [{"id": "ok-1", "fixed_items": [{"k": "v"}]}]

        with pytest.raises(ValueError, match=r"fixed_items\[\]\.unexpected"):
            fixed_sink.probe({"id": "p", "fixed_items": [{"k": "v", "unexpected": 1}], "error": None})
        direct = ParquetSink(tmp_path / "direct_fixed", fixed_features, flush_every=10)
        with pytest.raises(ValueError, match=r"fixed_items\[\]\.unexpected"):
            direct.append({"id": "d", "fixed_items": [{"k": "v", "unexpected": 1}], "error": None})


def test_declared_schema_rejects_undeclared_keys_in_fixed_size_lists_and_maps(tmp_path):
    """Fixed-size lists, list views, pair-list/tuple structs, and map dicts/pairs in declared
    schemas must reject undeclared nested struct keys; duplicate nested struct names are
    rejected at ParquetSink construction."""
    from saturate.schema import outside_declared, pyarrow_version

    dup_nested = pa.struct([("x", pa.struct([("a", pa.int64())])), ("x", pa.int64())])
    full_schema = pa.schema(
        [
            ("id", pa.string()),
            ("error", pa.string()),
            ("fixed", pa.list_(pa.struct([("k", pa.string())]), 1)),
            ("view", pa.list_view(pa.struct([("k", pa.string())]))),
            ("nested_tup", pa.struct([("inner", pa.struct([("a", pa.int64())]))])),
            ("dup_struct", dup_nested),
            ("mapped", pa.map_(pa.string(), pa.struct([("k", pa.string())]))),
        ]
    )
    assert outside_declared(
        {"id": "b3dup", "dup_struct": ({"a": 1, "extra": 2}, 0), "error": None}, full_schema
    ) == ["dup_struct.x.extra"]
    assert outside_declared(
        {"id": "b3pair", "dup_struct": [("x", {"a": 1, "extra": 2}), ("x", 0)], "error": None}, full_schema
    ) == ["dup_struct.x.extra"]

    dup_out = tmp_path / "dup_out"
    with pytest.raises(ValueError, match="repeated field name"):
        ParquetSink(dup_out, schema=pa.schema([("id", pa.string()), ("dup", dup_nested)]))
    assert not dup_out.exists()

    ver = pyarrow_version()
    fields: list[tuple[str, pa.DataType]] = [
        ("id", pa.string()),
        ("nested_tup", pa.struct([("inner", pa.struct([("a", pa.int64())]))])),
        ("mapped", pa.map_(pa.string(), pa.struct([("k", pa.string())]))),
    ]
    good_rec: dict[str, Any] = {
        "id": "ok",
        "nested_tup": ({"a": 1},),
        "mapped": {"x": {"k": "b"}},
        "error": None,
    }
    if ver >= (25, 0):
        fields.append(("view", pa.list_view(pa.struct([("k", pa.string())]))))
        good_rec["view"] = [{"k": "a"}]
    if ver >= (26, 0):
        fields.append(("fixed", pa.list_(pa.struct([("k", pa.string())]), 1)))
        good_rec["fixed"] = [{"k": "a"}]

    def _with(overrides: dict[str, Any]) -> dict[str, Any]:
        return {**good_rec, **overrides}

    bad_cases: list[tuple[str, dict[str, Any]]] = [
        (r"nested_tup\.inner\.extra", _with({"id": "b3", "nested_tup": ({"a": 1, "extra": 2},)})),
        (r"mapped\[\]\.value\.extra", _with({"id": "b4", "mapped": {"x": {"k": "b", "extra": 1}}})),
        (r"mapped\[\]\.value\.extra", _with({"id": "b5", "mapped": [("x", {"k": "b", "extra": 1})]})),
        (
            r"mapped\[\]\.value\.extra",
            _with({"id": "b6", "mapped": [{"key": "x", "value": {"k": "b", "extra": 1}}]}),
        ),
        (
            r"mapped\[\]\.extra",
            _with({"id": "b7", "mapped": [{"key": "x", "value": {"k": "b"}, "extra": 99}]}),
        ),
        (
            r"mapped\[\]\.value\.extra",
            _with({"id": "b8", "mapped": [[("key", "x"), ("value", {"k": "b", "extra": 1})]]}),
        ),
        (
            r"mapped\[\]\.extra",
            _with({"id": "b9", "mapped": [[("key", "x"), ("value", {"k": "b"}), ("extra", 99)]]}),
        ),
        (
            r"mapped\[\]\.key",
            _with({"id": "b10", "mapped": [[("key", "x"), ("value", {"k": "b"}), ("key", "dup")]]}),
        ),
    ]
    if ver >= (25, 0):
        bad_cases.append((r"view\[\]\.extra", _with({"id": "b1v", "view": [{"k": "a", "extra": 1}]})))
    if ver >= (26, 0):
        bad_cases.extend(
            [
                (r"fixed\[\]\.extra", _with({"id": "b1", "fixed": [{"k": "a", "extra": 1}]})),
                (r"fixed\[\]\.extra", _with({"id": "b2", "fixed": [[("k", "a"), ("extra", 42)]]})),
                (r"fixed\[\]\.k", _with({"id": "b2dup", "fixed": [[("k", "first"), ("k", "second")]]})),
                (r"fixed\[\]\[1\]", _with({"id": "b2raw", "fixed": [[("k", "first"), "surplus"]]})),
            ]
        )

    schema = pa.schema(fields)
    sink = ParquetSink(tmp_path / "out", schema, flush_every=10)
    sink.probe(good_rec)
    sink.append(good_rec)
    sink.append({"id": "err", "error": "http 500"})
    sink.flush()
    assert sink.existing_ids(retry_errors=True) == {"ok"}
    assert set(dict(read_output(tmp_path / "out"))) == {"ok"}

    for pattern, rec in bad_cases:
        with pytest.raises(ValueError, match=pattern):
            sink.probe(rec)
        direct = ParquetSink(tmp_path / f"direct-{rec['id']}", schema, flush_every=10)
        with pytest.raises(ValueError, match=pattern):
            direct.append(rec)


def test_hf_flushes_preserve_part_metadata(monkeypatch):
    """Both hf://buckets and hf://datasets flushes preserve Arrow schema metadata on data
    parts and write zero manifest sidecars."""
    import huggingface_hub

    meta = {b"huggingface": b'{"info": {"features": {"img": {"_type": "Image"}}}}'}
    schema = pa.schema([("id", pa.string()), ("text", pa.string())], metadata=meta)

    class Carrier:
        @property
        def arrow_schema(self) -> pa.Schema:
            return schema

    bucket_adds: list[tuple[bytes, str]] = []
    dataset_ops: list[Any] = []

    class FakeApi:
        def create_bucket(self, repo, **kw):
            pass

        def create_repo(self, repo, **kw):
            pass

        def batch_bucket_files(self, bucket_id, *, add=None, delete=None, **kw):
            bucket_adds.extend(add or ())

        def create_commit(self, *, repo_id, repo_type, operations, commit_message, **kw):
            dataset_ops.extend(operations)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)

    bsink = ParquetSink("hf://buckets/owner/buck/out", Carrier(), flush_every=1)
    monkeypatch.setattr(bsink.fs, "glob", lambda *a, **k: [])
    monkeypatch.setattr(bsink.fs, "invalidate_cache", lambda path=None: None)
    bsink.append({"id": "b1", "text": "ok", "error": None})
    ((b_part, _),) = bucket_adds
    b_part_meta = pq.read_schema(pa.BufferReader(b_part)).metadata
    assert b_part_meta is not None and b_part_meta.get(b"huggingface") == meta[b"huggingface"]

    dsink = ParquetSink("hf://datasets/owner/ds/out", Carrier(), flush_every=1)
    monkeypatch.setattr(dsink.fs, "glob", lambda *a, **k: [])
    monkeypatch.setattr(dsink.fs, "invalidate_cache", lambda path=None: None)
    dsink.append({"id": "d1", "text": "ok", "error": None})
    (d_part_op,) = dataset_ops
    d_part_meta = pq.read_schema(pa.BufferReader(d_part_op.path_or_fileobj)).metadata
    assert d_part_meta is not None and d_part_meta.get(b"huggingface") == meta[b"huggingface"]


def test_parquet_sink_flush_bytes_validation_and_defaults(tmp_path):
    """flush_bytes defaults to 128 MiB, accepts None or positive ints (including numpy ints),
    and rejects invalid values before creating any output directory."""
    import numpy as np

    from saturate.sink import DEFAULT_FLUSH_BYTES

    assert DEFAULT_FLUSH_BYTES == 128 * 1024 * 1024
    assert ParquetSink(tmp_path / "default", {"v": bytes}).flush_bytes == DEFAULT_FLUSH_BYTES
    assert ParquetSink(tmp_path / "disabled", {"v": bytes}, flush_bytes=None).flush_bytes is None
    np_sink = ParquetSink(
        tmp_path / "np",
        {"v": bytes},
        flush_bytes=np.int64(2048),  # ty: ignore[invalid-argument-type]
    )
    assert np_sink.flush_bytes == 2048 and type(np_sink.flush_bytes) is int

    for bad in (0, -1, -100, True, False, 1.5, "128", float("inf"), float("nan")):
        bad_dir = tmp_path / f"bad-{id(bad)}"
        with pytest.raises(ValueError, match="flush_bytes"):
            ParquetSink(bad_dir, {"v": bytes}, flush_bytes=bad)  # ty: ignore[invalid-argument-type]
        assert not bad_dir.exists()


def test_parquet_sink_flush_bytes_two_phase_reset_and_exact_boundary(tmp_path, monkeypatch):
    """flush_bytes triggers at exact `>=` boundary (using Arrow table `.nbytes`), resets
    `_buf_bytes` to 0 after flush (2-phase reset), preserves `_buf_bytes` on failed flushes,
    refuses append while `_pending` is unresolved, and disables byte tracking when `None`."""
    schema = pa.schema([pa.field("id", pa.string(), nullable=False), ("blob", pa.binary())])
    rec = {"id": "r0", "blob": b"x" * 1024}
    weight = pa.Table.from_pylist([rec], schema=schema).nbytes
    assert weight > 1024

    # 1. Exact >= boundary (kills `>=` -> `>` mutant).
    exact_dir = tmp_path / "exact"
    exact = ParquetSink(exact_dir, {"blob": bytes}, flush_every=100, flush_bytes=weight)
    exact.append(rec)
    assert len(list(exact_dir.glob("part-*.parquet"))) == 1
    assert exact._buf_bytes == 0 and exact._buf_weights == [] and exact.buffered_since() is None

    above_dir = tmp_path / "above"
    above = ParquetSink(above_dir, {"blob": bytes}, flush_every=100, flush_bytes=weight + 1)
    above.append(rec)
    assert len(list(above_dir.glob("part-*.parquet"))) == 0
    assert (
        above._buf_bytes == weight and above._buf_weights == [weight] and above.buffered_since() is not None
    )

    # 2. Two-phase flush reset.
    two_dir = tmp_path / "two_phase"
    sink = ParquetSink(two_dir, {"blob": bytes}, flush_every=100, flush_bytes=2000)
    sink.append({"id": "p1-a", "blob": b"a" * 1200, "error": None})
    assert len(list(two_dir.glob("part-*.parquet"))) == 0
    sink.append({"id": "p1-b", "blob": b"b" * 1200, "error": None})
    assert len(list(two_dir.glob("part-*.parquet"))) == 1
    assert sink._buf_bytes == 0 and sink._buf_weights == [] and sink.buffered_since() is None

    sink.append({"id": "p2-small", "blob": b"c" * 100, "error": None})
    assert len(list(two_dir.glob("part-*.parquet"))) == 1
    assert 0 < sink._buf_bytes < 2000 and sink.buffered_since() is not None
    sink.append({"id": "p2-big", "blob": b"d" * 2000, "error": None})
    assert len(list(two_dir.glob("part-*.parquet"))) == 2
    assert sink._buf_bytes == 0 and sink.existing_ids() == {"p1-a", "p1-b", "p2-small", "p2-big"}

    # 3. Failed flush preserves buffer & byte counter, refuses append() until flush() succeeds.
    fail_dir = tmp_path / "fail_write"
    flaky = ParquetSink(fail_dir, {"blob": bytes}, flush_every=100, flush_bytes=500)
    real_write = flaky._write
    monkeypatch.setattr(flaky, "_write", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        flaky.append({"id": "f1", "blob": b"z" * 600, "error": None})
    assert len(flaky._buf) == 1 and len(flaky._buf_weights) == 1
    assert flaky._buf_bytes == flaky._buf_weights[0] >= 600 and flaky.buffered_since() is not None
    with pytest.raises(RuntimeError, match="unacknowledged failed flush"):
        flaky.append({"id": "f2", "blob": b"y" * 100, "error": None})
    monkeypatch.setattr(flaky, "_write", real_write)
    flaky.flush()
    assert len(flaky._buf) == 0 and flaky._buf_weights == [] and flaky._buf_bytes == 0
    assert flaky.buffered_since() is None and flaky.existing_ids() == {"f1"}

    # 4. flush_bytes=None disables byte flushing and keeps _buf_bytes at 0.
    off_dir = tmp_path / "disabled"
    off = ParquetSink(off_dir, {"blob": bytes}, flush_every=10, flush_bytes=None)
    off.append({"id": "n1", "blob": b"x" * 50_000, "error": None})
    assert len(list(off_dir.glob("part-*.parquet"))) == 0 and off._buf_bytes == 0 and off._buf_weights == [0]
    off.flush()
    assert off.existing_ids() == {"n1"}


class _ParquetCrashResumeMachine(RuleBasedStateMachine):
    """Fresh-instance Hypothesis crash/resume/healing state machine for fixed-schema ParquetSink."""

    _runs: ClassVar[int] = 0
    _crashes: ClassVar[int] = 0
    _heals: ClassVar[int] = 0
    _failed_flushes: ClassVar[int] = 0
    _byte_flushes: ClassVar[int] = 0

    def __init__(self) -> None:
        super().__init__()
        type(self)._runs += 1
        self._tmpdir = tempfile.TemporaryDirectory()
        self.out = Path(self._tmpdir.name) / "out"
        self.mode = "dict_shorthand"
        self.declared_schema: pa.Schema | None = None
        self.schema_arg: Any = None
        self.flush_every = 2
        self.flush_bytes: int | None = 512
        self.sink: ParquetSink | None = None
        self.durable_ok: dict[str, dict[str, Any]] = {}
        self.durable_err: set[str] = set()
        self.buffered: list[tuple[str, dict[str, Any] | None]] = []
        self.planted_corrupt_parts: set[str] = set()
        self.step_seq = 0

    def _make_sink(self, flush_every: int, flush_bytes: int | None) -> ParquetSink:
        return ParquetSink(
            self.out,
            self.schema_arg,
            flush_every=flush_every,
            flush_bytes=flush_bytes,
            read_workers=1,
        )

    @initialize(
        mode=st.sampled_from(["dict_shorthand", "declared_schema", "declared_carrier", "declared_nonnull"]),
        flush_every=st.sampled_from([3, 5, 1]),
        flush_bytes=st.sampled_from([600, 1200, None]),
    )
    def init_sink(self, mode: str, flush_every: int, flush_bytes: int | None) -> None:
        self.mode = mode
        self.flush_every = flush_every
        self.flush_bytes = flush_bytes
        if mode == "dict_shorthand":
            self.schema_arg = {"score": float, "blob": bytes}
            self.declared_schema = pa.schema(
                [pa.field("id", pa.string(), nullable=False), ("score", pa.float64()), ("blob", pa.binary())]
            )
        elif mode == "declared_schema":
            self.declared_schema = pa.schema(
                [
                    pa.field("id", pa.string(), nullable=False),
                    ("score", pa.float64()),
                    ("blob", pa.binary()),
                ]
            )
            self.schema_arg = self.declared_schema
        elif mode == "declared_nonnull":
            self.declared_schema = pa.schema(
                [
                    pa.field("id", pa.string(), nullable=False),
                    pa.field("score", pa.float64(), nullable=False),
                    ("blob", pa.binary()),
                ]
            )
            self.schema_arg = self.declared_schema
        else:
            meta = {b"huggingface": b'{"info": {"features": {"score": {"dtype": "float64"}}}}'}
            schema = pa.schema(
                [
                    pa.field("id", pa.string(), nullable=False),
                    ("score", pa.float64()),
                    ("blob", pa.binary()),
                ],
                metadata=meta,
            )

            class _Carrier:
                @property
                def arrow_schema(self) -> pa.Schema:
                    return schema

            self.declared_schema = schema
            self.schema_arg = _Carrier()
        self.sink = self._make_sink(flush_every, flush_bytes)

    def _commit_buffered(self) -> None:
        for rid, payload in self.buffered:
            if payload is None:
                self.durable_err.add(rid)
            else:
                self.durable_ok[rid] = payload
        self.buffered.clear()

    def _append_via_probe(self, rid: str, fields: dict[str, Any]) -> None:
        from saturate.sink import error_row

        assert self.sink is not None
        rec: dict[str, Any] = {**fields, "id": rid, "error": None}
        payload: dict[str, Any] | None = {k: v for k, v in fields.items()}
        try:
            self.sink.probe(rec)
        except (TypeError, ValueError, OverflowError) as exc:
            rec = error_row(rid, exc)
            payload = None

        written_before = self.sink.rows_written
        buf_len_before = len(self.buffered)
        self.buffered.append((rid, payload))
        self.sink.append(rec)
        if self.sink.rows_written > written_before:
            if self.sink.flush_bytes is not None and buf_len_before + 1 < self.sink.flush_every:
                type(self)._byte_flushes += 1
            self._commit_buffered()

    @precondition(lambda self: self.sink is not None and self.sink._pending is None)
    @rule(
        rid=st.sampled_from(["r0", "r1", "r2", "r3", "r4", "r5"]),
        score_kind=st.sampled_from(["int", "float", "none", "str_conflict"]),
        blob_len=st.sampled_from([0, 64, 400]),
        with_extra=st.booleans(),
    )
    def append_ok(self, rid: str, score_kind: str, blob_len: int, with_extra: bool) -> None:
        self.step_seq += 1
        score: Any
        if score_kind == "int":
            score = self.step_seq
        elif score_kind == "float":
            score = self.step_seq + 0.5
        elif score_kind == "none":
            score = None
        else:
            score = "bad-type"
        fields: dict[str, Any] = {
            "score": score,
            "blob": b"x" * blob_len if blob_len else None,
        }
        if with_extra:
            fields["extra"] = f"v{self.step_seq}"
        self._append_via_probe(rid, fields)

    @precondition(lambda self: self.sink is not None and self.sink._pending is None)
    @rule(rid=st.sampled_from(["r0", "r1", "r2", "r3", "r4", "r5"]))
    def append_large_blob(self, rid: str) -> None:
        """Valid schema-compatible row exceeding small flush_bytes thresholds."""
        score = 1.0 if self.mode == "declared_nonnull" else None
        self._append_via_probe(rid, {"score": score, "blob": b"B" * 1300})

    @precondition(lambda self: self.sink is not None and self.sink._pending is None)
    @rule(
        rid=st.sampled_from(["r0", "r1", "r2", "r3", "r4", "r5"]),
        msg=st.sampled_from(["http 500", "transport: timeout", ""]),
    )
    def append_error(self, rid: str, msg: str) -> None:
        assert self.sink is not None
        written_before = self.sink.rows_written
        self.buffered.append((rid, None))
        self.sink.append({"id": rid, "error": msg})
        if self.sink.rows_written > written_before:
            self._commit_buffered()

    @precondition(lambda self: bool(self.buffered))
    @rule()
    def explicit_flush(self) -> None:
        assert self.sink is not None
        self.sink.flush()
        self._commit_buffered()

    @precondition(lambda self: bool(self.buffered))
    @rule()
    def failed_flush(self) -> None:
        assert self.sink is not None
        type(self)._failed_flushes += 1
        real_write = self.sink._write
        rows_before = self.sink.rows_written
        self.sink._write = lambda *a, **k: (_ for _ in ()).throw(OSError("simulated I/O error"))
        try:
            with pytest.raises(OSError, match="simulated I/O error"):
                self.sink.flush()
        finally:
            self.sink._write = real_write
        assert self.sink.rows_written == rows_before
        assert self.sink.buffered_since() is not None
        assert self.sink._pending is not None

    @precondition(
        lambda self: (
            self.sink is not None
            and self.sink._pending is None
            and bool(self.durable_err - set(self.durable_ok))
        )
    )
    @rule()
    def heal_error_row(self) -> None:
        assert self.sink is not None
        rid = sorted(self.durable_err - set(self.durable_ok))[0]
        score = 1.0 if self.mode == "declared_nonnull" else None
        fields: dict[str, Any] = {"score": score, "blob": b"healed"}
        self._append_via_probe(rid, fields)
        if self.buffered:
            self.sink.flush()
            self._commit_buffered()
        assert rid in self.durable_ok and self.durable_ok[rid]["blob"] == b"healed"
        type(self)._heals += 1

    @rule(
        plant_truncated_part=st.booleans(),
        plant_corrupt_error=st.booleans(),
        new_flush_every=st.sampled_from([3, 5, 1]),
        new_flush_bytes=st.sampled_from([600, 1200, None]),
    )
    def crash_and_restart(
        self,
        plant_truncated_part: bool,
        plant_corrupt_error: bool,
        new_flush_every: int,
        new_flush_bytes: int | None,
    ) -> None:
        type(self)._crashes += 1
        self.buffered.clear()
        self.sink = None

        if plant_truncated_part and self.out.exists():
            bad_name = "part-9999999999999-999999-badc0ffe.parquet"
            (self.out / bad_name).write_bytes(b"not parquet")
            self.planted_corrupt_parts.add(bad_name)
        if plant_corrupt_error and self.out.exists():
            edir = self.out / "__saturate" / "errors"
            edir.mkdir(parents=True, exist_ok=True)
            (edir / "err-9999999999999-999999-deadbeef-0000-n2-b999.jsonl").write_bytes(
                b'{"id":"ghost","error":"partial"}\n'
            )

        self.flush_every = new_flush_every
        self.flush_bytes = new_flush_bytes
        self.sink = self._make_sink(new_flush_every, new_flush_bytes)
        all_ids = self.sink.existing_ids(retry_errors=False)
        ok_ids = self.sink.existing_ids(retry_errors=True)
        assert all_ids == set(self.durable_ok) | self.durable_err
        assert ok_ids == set(self.durable_ok)
        assert self.sink.error_only_ids == self.durable_err - set(self.durable_ok)

    @invariant()
    def sink_invariants(self) -> None:
        assert self.sink is not None
        assert len(self.sink._buf_weights) == len(self.sink._buf)
        assert sum(self.sink._buf_weights) == self.sink._buf_bytes
        if self.sink.flush_bytes is None:
            assert all(w == 0 for w in self.sink._buf_weights)
        else:
            assert all(w > 0 for w in self.sink._buf_weights)
        if not self.buffered:
            assert self.sink.buffered_since() is None
            assert self.sink._buf_bytes == 0
        else:
            assert self.sink.buffered_since() is not None
            if self.sink.flush_bytes is not None:
                assert self.sink._buf_bytes > 0

        ro = ParquetSink(self.out, self.schema_arg, create=False, read_workers=1)
        assert ro.existing_ids(retry_errors=False) == set(self.durable_ok) | self.durable_err
        assert ro.existing_ids(retry_errors=True) == set(self.durable_ok)
        assert ro.error_only_ids == self.durable_err - set(self.durable_ok)

        got = dict(read_output(self.out))
        assert set(got) == set(self.durable_ok)
        assert set(dict(read_errors(self.out))) == self.durable_err - set(self.durable_ok)
        for rid, expected in self.durable_ok.items():
            for key, val in expected.items():
                if val is not None:
                    assert got[rid].get(key) == val
                else:
                    assert got[rid].get(key) is None

        if self.out.exists():
            valid_parts = sorted(
                p for p in self.out.glob("part-*.parquet") if p.name not in self.planted_corrupt_parts
            )
            schemas = [pq.read_schema(p) for p in valid_parts]
            assert self.declared_schema is not None
            for schema in schemas:
                assert "error" not in schema.names
                assert schema == self.declared_schema
                assert schema.metadata == self.declared_schema.metadata
            if schemas:
                pa.unify_schemas(schemas)

    def teardown(self) -> None:
        self._tmpdir.cleanup()


_ParquetCrashResumeMachine.TestCase.settings = hypothesis_settings(stateful_step_count=15)
TestParquetCrashResumeMachine = _ParquetCrashResumeMachine.TestCase


def test_parquet_crash_resume_state_machine_exercises_crashes_and_healing() -> None:
    """Guard against vacuous green: the stateful run must exercise crashes, healing,
    failed flushes, and byte-triggered flushes."""
    if _ParquetCrashResumeMachine._runs == 0:
        run_state_machine_as_test(
            _ParquetCrashResumeMachine, settings=_ParquetCrashResumeMachine.TestCase.settings
        )
    assert _ParquetCrashResumeMachine._crashes > 0
    assert _ParquetCrashResumeMachine._heals > 0
    assert _ParquetCrashResumeMachine._failed_flushes > 0
    assert _ParquetCrashResumeMachine._byte_flushes > 0


def test_parquet_schema_guards_reject_unsafe_declared_types_before_creating_dir(tmp_path, monkeypatch):
    """ParquetSink rejects Arrow types that cannot round-trip through Parquet + PyArrow before
    creating any output directory."""
    import saturate.schema as sat_schema

    fsl2 = pa.list_(pa.float32(), 2)
    tensor2 = pa.fixed_shape_tensor(pa.float32(), (2,))
    always_bad: list[tuple[str, pa.DataType, str]] = [
        ("fsl0", pa.list_(pa.float32(), 0), "list_size=0"),
        ("struct_req_fsl", pa.struct([pa.field("v", fsl2, nullable=False)]), "non-nullable"),
        (
            "struct_req_nested",
            pa.struct([pa.field("inner", pa.struct([pa.field("v", fsl2, nullable=False)]), nullable=False)]),
            "non-nullable",
        ),
        (
            "list_struct_req",
            pa.list_(pa.struct([pa.field("v", fsl2, nullable=False)])),
            "non-nullable",
        ),
        (
            "map_struct_req",
            pa.map_(pa.string(), pa.struct([pa.field("v", fsl2, nullable=False)])),
            "non-nullable",
        ),
        (
            "struct_req_tensor",
            pa.struct([pa.field("t", tensor2, nullable=False)]),
            "non-nullable",
        ),
        (
            "struct_opt_tensor",
            pa.struct([("v", tensor2)]),
            "cannot materialize rows|<26",
        ),
        (
            "perm_tensor",
            pa.fixed_shape_tensor(pa.float32(), [2, 3], permutation=[1, 0]),
            "cannot materialize rows|<26",
        ),
        (
            "map_dup_names",
            pa.map_(pa.field("x", pa.string(), nullable=False), pa.field("x", pa.int64())),
            "repeated field name",
        ),
        ("nested_dup", pa.list_(pa.struct([("a", pa.int64()), ("a", pa.string())])), "repeated field name"),
        ("empty_struct", pa.struct([]), "empty struct"),
        ("union_dense", pa.dense_union([pa.field("a", pa.int64())]), "union"),
        ("union_sparse", pa.sparse_union([pa.field("a", pa.int64())]), "union"),
        ("ree", pa.run_end_encoded(pa.int32(), pa.int64()), "run-end"),
        ("interval", pa.month_day_nano_interval(), "interval"),
        ("zero_bin", pa.binary(0), "zero-width"),
    ]
    for name, dtype, pattern in always_bad:
        out = tmp_path / f"bad-{name}"
        schema = pa.schema([("id", pa.string()), ("col", dtype)])
        with pytest.raises(ValueError, match=pattern):
            ParquetSink(out, schema=schema)
        assert not out.exists(), f"{name}: directory must not be created on rejected schema"

    for ver_str, expected in (
        ("26.0.0", (26, 0)),
        ("26.0.1", (26, 0)),
        ("26.0.1rc1", (26, 0)),
        ("1.0rc1", (0, 999)),
        ("0.0.dev0", (0, 0)),
        ("26.0.0.post1", (26, 0)),
        ("26.0.0.dev0", (25, 999)),
        ("26.0.0rc1", (25, 999)),
        ("26.1.0.dev0", (26, 0)),
        ("25.0.0.dev0", (24, 999)),
        ("unknown", (0, 0)),
    ):
        monkeypatch.setattr(pa, "__version__", ver_str)
        assert sat_schema.pyarrow_version() == expected

    monkeypatch.setattr(pa, "__version__", "26.0.0.dev0")
    for name, dtype in (("fsl2", fsl2), ("tensor2", tensor2), ("dict_fsl2", pa.dictionary(pa.int32(), fsl2))):
        out = tmp_path / f"pa25-{name}"
        schema = pa.schema([("id", pa.string()), ("col", dtype)])
        with pytest.raises(ValueError, match="<26"):
            ParquetSink(out, schema=schema)
        assert not out.exists()

    monkeypatch.setattr(pa, "__version__", "25.0.0rc1")
    for name, dtype in (("lv", pa.list_view(pa.int64())), ("llv", pa.large_list_view(pa.int64()))):
        out = tmp_path / f"pa24-{name}"
        schema = pa.schema([("id", pa.string()), ("col", dtype)])
        with pytest.raises(ValueError, match="<25"):
            ParquetSink(out, schema=schema)
        assert not out.exists()


def test_parquet_same_part_mixed_fixed_size_lists_and_temporal_materialization(tmp_path):
    """Same-flush mixed good + error rows with FixedSizeList work cleanly on PyArrow >=26 (and
    fail fast at construction on <26). Non-Python-materializable temporal values are caught before
    writing."""
    import datetime

    from saturate.schema import pyarrow_version

    class Carrier:
        arrow_schema = pa.schema(
            [
                ("id", pa.string()),
                ("vec", pa.list_(pa.float32(), 2)),
                ("nested", pa.struct([("v", pa.list_(pa.float32(), 2))])),
                ("list_vec", pa.list_(pa.list_(pa.float32(), 2))),
                ("tensor", pa.fixed_shape_tensor(pa.float32(), (2,))),
            ]
        )

    out_fsl = tmp_path / "fsl_mixed"
    if pyarrow_version() < (26, 0):
        with pytest.raises(ValueError, match="<26"):
            ParquetSink(out_fsl, schema=Carrier())
        assert not out_fsl.exists()
    else:
        sink = ParquetSink(out_fsl, Carrier(), flush_every=10)
        good = {
            "id": "good",
            "error": None,
            "vec": [1.0, 2.0],
            "nested": {"v": [3.0, 4.0]},
            "list_vec": [[5.0, 6.0]],
            "tensor": [7.0, 8.0],
        }
        sink.probe(good)
        sink.append(good)
        sink.append({"id": "bad", "error": "http 500"})
        sink.flush()
        assert len(list(out_fsl.glob("part-*.parquet"))) == 1
        assert sink.existing_ids(retry_errors=True) == {"good"}
        got = list(read_output(out_fsl))
        assert len(got) == 1 and got[0][0] == "good"
        assert got[0][1]["vec"] == [1.0, 2.0] and got[0][1]["nested"] == {"v": [3.0, 4.0]}
        assert ParquetSink(out_fsl, Carrier(), create=False).existing_ids(retry_errors=True) == {"good"}

    ts_schema = pa.schema([("id", pa.string()), ("ts", pa.timestamp("us"))])
    out_ts = tmp_path / "ts_declared"
    ts_sink = ParquetSink(out_ts, ts_schema, flush_every=10)
    ok_dt = datetime.datetime(2026, 12, 20, 12, 0, 0)
    ts_sink.probe({"id": "ok", "error": None, "ts": ok_dt})
    with pytest.raises(ValueError, match="temporal value"):
        ts_sink.probe({"id": "bad", "error": None, "ts": 10**18})
    ts_sink.append({"id": "ok", "error": None, "ts": ok_dt})
    ts_sink.append({"id": "err", "error": "http 500"})
    ts_sink.flush()
    assert list(read_output(out_ts)) == [("ok", {"ts": ok_dt})]

    out_ts_bad = tmp_path / "ts_declared_bad"
    ts_bad_sink = ParquetSink(out_ts_bad, ts_schema, flush_every=10)
    with pytest.raises(ValueError, match="temporal value"):
        ts_bad_sink.append({"id": "bad", "error": None, "ts": 10**18})
    ts_bad_sink.flush()
    assert list(out_ts_bad.glob("part-*.parquet")) == []


def test_fixed_schema_buffers_are_immutable_and_strict_across_maps_arrays_and_mixed_structs(tmp_path):
    """Covers PR 2b review invariants:
    1. Dict-form map entries reject silent float/bool->int coercions.
    2. Arrow-compatible array objects (e.g. numpy object arrays) cannot smuggle undeclared struct keys.
    3. Buffered rows are immutable Arrow batches: caller mutating dicts/lists after append() cannot
       corrupt buffered rows or sneak undeclared keys in.
    4. Mixing dict-struct and positional-tuple struct rows in one flush succeeds cleanly.
    5. Repeat existing_ids() encountering an incompatible part invalidates _schema_checked."""
    # 1. Dict-form map entries reject float/bool->int coercion.
    map_sink = ParquetSink(
        tmp_path / "map_strict", schema={"m": pa.map_(pa.string(), pa.int64())}, flush_every=10
    )
    with pytest.raises(TypeError, match="expected int"):
        map_sink.append({"id": "r1", "m": [{"key": "a", "value": 2.5}]})
    with pytest.raises(TypeError, match="expected int"):
        map_sink.append({"id": "r2", "m": [{"key": "a", "value": True}]})

    # 2. Array-like containers (__array__/tolist) cannot smuggle undeclared nested struct keys.
    class _FakeArray:
        def __init__(self, items):
            self._items = items

        def __array__(self):
            return self._items

        def tolist(self):
            return list(self._items)

    arr_sink = ParquetSink(
        tmp_path / "arr_strict",
        schema={"items": pa.list_(pa.struct([("k", pa.string())]))},
        flush_every=10,
    )
    with pytest.raises(ValueError, match="outside the declared schema"):
        arr_sink.append({"id": "r1", "items": _FakeArray([{"k": "ok", "unexpected": 42}])})

    # 3. Caller mutating reused dict & nested list after append() cannot corrupt buffered row 1.
    mut_dir = tmp_path / "mut_reuse"
    mut_sink = ParquetSink(mut_dir, schema={"tags": pa.list_(pa.string())}, flush_every=10)
    shared = {"id": "r1", "tags": ["a"]}
    mut_sink.append(shared)
    shared["id"] = "r2"
    shared["tags"].append("b")
    shared["extra"] = "sneaky"
    with pytest.raises(ValueError, match="outside the declared schema"):
        mut_sink.append(shared)
    del shared["extra"]
    mut_sink.append(shared)
    mut_sink.flush()
    assert dict(read_output(mut_dir)) == {"r1": {"tags": ["a"]}, "r2": {"tags": ["a", "b"]}}

    # 4. Mixed dict-struct and tuple-struct rows in a single flush succeed cleanly, AND a
    # nullable struct wrapping a dictionary child with None + non-null rows flushes cleanly
    # (guards against PyArrow's multi-chunk nested-dictionary ParquetWriter IndexError/segfault).
    st_dir = tmp_path / "mixed_struct"
    st_sink = ParquetSink(
        st_dir, schema={"st": pa.struct([("a", pa.int64()), ("b", pa.string())])}, flush_every=10
    )
    st_sink.append({"id": "r1", "st": {"a": 1, "b": "x"}})
    st_sink.append({"id": "r2", "st": (2, "y")})
    st_sink.flush()
    assert dict(read_output(st_dir)) == {
        "r1": {"st": {"a": 1, "b": "x"}},
        "r2": {"st": {"a": 2, "b": "y"}},
    }

    nd_dir = tmp_path / "nested_dict_struct"
    nd_sink = ParquetSink(
        nd_dir,
        schema={
            "st": pa.struct([pa.field("a", pa.dictionary(pa.int32(), pa.string()), nullable=False)]),
        },
        flush_every=10,
    )
    nd_sink.append({"id": "r1", "st": None})
    nd_sink.append({"id": "r2", "st": {"a": "hi"}})
    nd_sink.append({"id": "r3", "st": {"a": "bye"}})
    nd_sink.flush()
    assert dict(read_output(nd_dir)) == {
        "r1": {"st": None},
        "r2": {"st": {"a": "hi"}},
        "r3": {"st": {"a": "bye"}},
    }

    # 5. Repeat existing_ids() clears _schema_checked so a later flush cannot write past a mismatch.
    rep_dir = tmp_path / "repeat_scan"
    rep_sink = ParquetSink(rep_dir, schema={"text": str}, flush_every=10)
    assert rep_sink.existing_ids() == set()
    assert rep_sink._schema_checked
    # External incompatible part appears in the directory.
    pq.write_table(
        pa.Table.from_pylist([{"id": "x", "other": 1}]),
        rep_dir / "part-000001-000000-aaaaaaaa.parquet",
    )
    with pytest.raises(ValueError, match="schema"):
        rep_sink.existing_ids()
    assert not rep_sink._schema_checked
    rep_sink.append({"id": "r1", "text": "hi"})
    with pytest.raises(ValueError, match="schema"):
        rep_sink.flush()
