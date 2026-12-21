"""Smoke tests for surfaces outside the oracle: FileSink resume, read_output's
healing rule, skip_done with an external done-set."""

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

from saturate import FileSink, ParquetSink, Stats, read_errors, read_output, skip_done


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
    import pytest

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


def test_parquet_path_roundtrip(tmp_path):
    from saturate import ParquetSink, existing_ids

    sink = ParquetSink(tmp_path)
    sink.append({"id": "a", "text": "ready", "error": None})
    sink.flush()
    assert existing_ids(tmp_path) == {"a"}
    assert dict(read_output(tmp_path)) == {"a": {"text": "ready"}}


def test_read_output_healing_rule(tmp_path):
    rows = [
        {"id": "x", "out": None, "error": "transport: boom"},  # healed later
        {"id": "x", "out": "good", "error": None},
        {"id": "y", "out": None, "error": "http 500 after retries"},  # error-only: skipped
        {"id": "z", "out": "fine", "error": None},
    ]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "part-1-abc.parquet")
    later = [
        {"id": "x", "out": None, "error": "later failure"},  # never replaces a success
        {"id": "z", "out": "latest", "error": None},  # latest success still wins
    ]
    pq.write_table(pa.Table.from_pylist(later), tmp_path / "part-2-abc.parquet")
    got = dict(read_output(str(tmp_path)))
    assert got == {"x": {"out": "good"}, "z": {"out": "latest"}}


def test_parquet_readers_avoid_dataset_scans_on_python_handles(tmp_path, monkeypatch):
    """Arrow #50482 can hang at exit after a successful read. Guard the trigger, not the timing."""
    from saturate import ParquetSink

    uri = f"memory://{tmp_path.name}/reads"
    sink = ParquetSink(uri, flush_every=1)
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
    assert ParquetSink(uri).existing_ids(retry_errors=True) == {"ok"}


def test_read_output_skips_duplicate_columns(tmp_path, caplog):
    # Converting to a dict before checking the names would turn this failure into a success.
    invalid = pa.Table.from_arrays([["x"], ["failed"], [None]], names=["id", "error", "error"])
    pq.write_table(invalid, tmp_path / "part-bad.parquet")
    assert dict(read_output(str(tmp_path))) == {}
    assert "skipping unreadable" in caplog.text


@pytest.mark.parametrize("names", [["error"], ["other"], ["id", "id"], ["id", "id", "error"]])
def test_existing_ids_falls_back_on_missing_or_ambiguous_columns(tmp_path, names):
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "real", "error": None})
    manifest = next((tmp_path / "__saturate" / "manifest").glob("ids-part-*.parquet"))
    invalid = pa.Table.from_arrays([["bogus"]] * len(names), names=names)
    pq.write_table(invalid, manifest)  # fall back to the intact part
    pq.write_table(invalid, tmp_path / "part-uncovered.parquet")  # unreadable part: retry its rows
    assert sink.existing_ids() == {"real"}


def test_mixed_success_error_parts_union(tmp_path):
    """Successes land in clean part-*.parquet (no error column); errors land in
    __saturate/errors/*.jsonl (zero Parquet part on error-only flushes)."""
    import pyarrow.dataset as ds

    from saturate import ParquetSink, read_errors

    sink = ParquetSink(str(tmp_path), flush_every=1)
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
    from saturate import ParquetSink, read_errors

    sink = ParquetSink(str(tmp_path), flush_every=2)
    sink.append({"id": "bad", "error": "http 400: nope"})
    sink.append({"id": "ok", "text": "hi", "error": None})
    part = sorted(tmp_path.glob("part-*.parquet"))[0]
    table = pq.read_table(part)
    assert "error" not in table.column_names
    assert table.to_pylist() == [{"id": "ok", "text": "hi"}]
    assert dict(read_errors(tmp_path)) == {"bad": "http 400: nope"}


def test_null_first_then_typed_column_evolves(tmp_path):
    """All-null columns are dropped from their part
    (sparse, §1) so a later real type — string OR float — can never conflict
    with a premature guess already on disk. read_output unifies across parts."""
    from saturate import ParquetSink, read_errors

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "a", "text": None, "score": None, "error": None})  # part 1: {id}
    sink.append({"id": "b", "text": "hi", "score": 1.5, "error": None})  # part 2: real types appear
    sink.append({"id": "c", "error": "http 400: nope"})  # error sidecar only
    for part in tmp_path.glob("part-*.parquet"):
        pq.read_table(part)  # every part individually readable, no null/typed conflicts
    got = dict(read_output(str(tmp_path)))
    assert got == {"a": {}, "b": {"text": "hi", "score": 1.5}}
    assert dict(read_errors(str(tmp_path))) == {"c": "http 400: nope"}


def test_declared_schema_is_stable_in_any_order(tmp_path):
    """A declared schema is the fully-stable option — every
    part frames to it (missing fields null), whatever order rows arrive in."""
    import pyarrow.dataset as ds
    import pytest

    from saturate import ParquetSink, read_errors

    schema = pa.schema([("id", pa.string()), ("text", pa.string()), ("score", pa.float64())])
    sink = ParquetSink(str(tmp_path), flush_every=1, schema=schema)
    sink.append({"id": "e", "error": "http 400: nope"})  # error-only first -> sidecar only
    sink.append({"id": "a", "score": None, "error": None})  # null before type
    sink.append({"id": "b", "text": "hi", "score": 1.5, "error": None})  # full row last
    parts = sorted(str(p) for p in tmp_path.glob("part-*.parquet"))
    assert len(parts) == 2
    t = ds.dataset(parts, format="parquet").to_table()
    assert t.schema.field("score").type == pa.float64() and len(t) == 2
    assert dict(read_errors(str(tmp_path))) == {"e": "http 400: nope"}
    with pytest.raises(ValueError, match="outside the declared schema"):
        sink.append({"id": "x", "surprise": 1, "error": None})
        sink.flush()
    with pytest.raises(ValueError, match="missing id"):
        ParquetSink(str(tmp_path), schema=pa.schema([("text", pa.string())]))


def test_declared_type_mismatch_becomes_error_row(tmp_path):
    """The probe validates against the DECLARED schema: declared score: float64 +
    {'score': 'not-a-number'} becomes a durable error record, not a row counted as processed
    that dies at flush with no record. Overflow ints and extra fields are error records too."""
    import asyncio

    from saturate import ParquetSink, read_errors
    from saturate.core import Done
    from saturate.sink import drain

    schema = pa.schema([("id", pa.string()), ("score", pa.float64())])
    usage = {"prompt_tokens": 2, "completion_tokens": 3}

    async def results():
        yield Done("bad-type", {}, {"score": "not-a-number"}, None, usage)
        yield Done("bad-overflow", {}, {"score": 10**1000}, None, usage)
        yield Done("bad-extra", {}, {"score": 1.0, "surprise": 1}, None, usage)
        yield Done("good", {}, {"score": 1.5}, None, usage)
        yield Done("bad-request", {}, None, "http 400", {})

    sink = ParquetSink(str(tmp_path), flush_every=1, schema=schema)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 4)
    assert (stats.prompt_tokens, stats.completion_tokens) == (8, 12)
    assert sink.existing_ids(retry_errors=True) == {"good"}  # bad rows durable + healable
    assert set(dict(read_errors(str(tmp_path)))) == {"bad-type", "bad-overflow", "bad-extra", "bad-request"}


def test_declared_schema_names_missing_id_and_rejects_error_column(tmp_path):
    from saturate import ParquetSink

    with pytest.raises(ValueError, match="missing id") as exc:
        ParquetSink(tmp_path, schema=pa.schema([("label", pa.string())]))
    message = str(exc.value)
    assert 'pa.schema([("id", pa.string()), ("label", pa.string())])' in message
    assert "parse() returns only your fields" in message and "saturate supplies id" in message

    for err_schema in (
        pa.schema([("id", pa.string()), ("error", pa.string()), ("label", pa.string())]),
        pa.schema([("error", pa.string()), ("label", pa.string())]),
    ):
        with pytest.raises(ValueError, match="remove the 'error' column") as exc_err:
            ParquetSink(tmp_path, schema=err_schema)
        assert "__saturate/errors/*.jsonl" in str(exc_err.value)
        assert "read_errors()" in str(exc_err.value)


def test_declared_schema_requires_string_id(tmp_path):
    from saturate import ParquetSink

    with pytest.raises(ValueError, match="id must be string"):
        ParquetSink(tmp_path, schema=pa.schema([("id", pa.int64()), ("label", pa.string())]))


@pytest.mark.parametrize(
    "fields, dup",
    [
        ([("id", pa.string()), ("id", pa.int64())], "id"),
        ([("id", pa.string()), ("x", pa.int64()), ("x", pa.string())], "x"),
    ],
)
def test_declared_schema_rejects_duplicate_field_names(tmp_path, fields, dup):
    from saturate import ParquetSink

    with pytest.raises(ValueError, match=f"duplicate field names.*{dup}"):
        ParquetSink(tmp_path, schema=pa.schema(fields))


def test_declared_schema_allows_nonnullable_id_and_user_fields(tmp_path):
    """Success-only Parquet parts allow non-nullable user fields; null values are rejected in
    probe() (becoming durable error records under drain()) and in direct flush()."""
    import asyncio

    from saturate import ParquetSink, read_errors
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
    sink = ParquetSink(tmp_path / "run", schema=schema, flush_every=2)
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

    # Direct append without probe() still fails fast at flush() instead of writing nulls.
    direct = ParquetSink(tmp_path / "direct", schema=schema, flush_every=10)
    direct.append({"id": "bad", "score": None, "label": "pos", "meta": None, "items": None})
    with pytest.raises(ValueError, match="non-nullable"):
        direct.flush()
    assert list((tmp_path / "direct").glob("part-*.parquet")) == []


def test_declared_schema_error_row_is_durable(tmp_path):
    """An ordinary error Done under a declared schema lands in __saturate/errors/*.jsonl
    with zero Parquet parts created."""
    import asyncio

    from saturate import ParquetSink, read_errors
    from saturate.core import Done
    from saturate.sink import drain

    schema = pa.schema([("id", pa.string()), ("score", pa.float64())])
    sink = ParquetSink(str(tmp_path), flush_every=1, schema=schema)
    asyncio.run(drain(iter_async([Done("x", {}, None, "http 500 after retries", {})]), sink))
    assert sink.existing_ids() == {"x"}
    assert sink.existing_ids(retry_errors=True) == set()
    assert list(tmp_path.glob("part-*.parquet")) == []
    assert dict(read_errors(str(tmp_path))) == {"x": "http 500 after retries"}


def iter_async(items):
    async def gen():
        for x in items:
            yield x

    return gen()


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


def test_dynamic_type_change_becomes_error_row_at_flush(tmp_path):
    """A direct sink append bypasses probe(): a same-run type change (int64 pinned,
    double arriving) is caught at flush and written as an error row — the pinned type
    never moves (widening only the new part would break multi-part reads, CONTRACT §8)
    and flush never raises for a type conflict."""
    from saturate import ParquetSink, read_errors

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "a", "score": 1, "error": None})
    sink.append({"id": "b", "score": 1.5, "error": None})
    assert sink.existing_ids() == {"a", "b"} and sink.existing_ids(retry_errors=True) == {"a"}
    assert dict(read_errors(tmp_path))["b"].startswith("parse output not storable")
    parts = list(tmp_path.glob("part-*.parquet"))
    assert len(parts) == 1
    for part in parts:
        assert pq.read_schema(part).field("score").type == pa.int64()


def test_failed_dynamic_flush_does_not_pin_unlanded_schema(tmp_path, monkeypatch):
    """If a dynamic ParquetSink flush fails to write, self._schema / self._pinned must stay
    unchanged so an unlanded batch cannot poison later writes on the same sink."""
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=10)
    sink.append({"id": "a", "score": 1, "error": None})
    assert sink._schema is None

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(sink, "_write", fail_write)
    with pytest.raises(OSError, match="disk full"):
        sink.flush()
    assert sink._schema is None and sink._pinned == {} and sink.rows_written == 0


def test_dynamic_type_conflict_becomes_error_row_under_drain(tmp_path):
    """Under drain, a row whose type conflicts with the pinned dynamic schema becomes a
    durable error row: probe() checks the pinned types before the row is buffered, not only
    serializability, so drain counts the row as failed at once."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        for i in range(5):
            yield Done(f"int-{i}", {}, {"score": 1}, None, {})
        for i in range(5):
            yield Done(f"float-{i}", {}, {"score": 0.5}, None, {})

    sink = ParquetSink(str(tmp_path), flush_every=5)
    stats = asyncio.run(drain(results(), sink))
    ints, floats = {f"int-{i}" for i in range(5)}, {f"float-{i}" for i in range(5)}
    assert (stats.rows_processed, stats.rows_failed) == (5, 5)
    assert sink.existing_ids() == ints | floats  # every row durable
    assert sink.existing_ids(retry_errors=True) == ints  # the float rows are healable errors
    for part in tmp_path.glob("part-*.parquet"):
        assert pq.read_schema(part).field("score").type == pa.int64()  # the pinned type held


def test_dynamic_lossless_widening_is_accepted(tmp_path):
    """An int arriving in a pinned double column is lossless (1 -> 1.0): both rows
    durable, no error rows, and every part carries the pinned double type."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("f", {}, {"score": 0.5}, None, {})
        yield Done("i", {}, {"score": 1}, None, {})

    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (2, 0)
    assert sink.existing_ids(retry_errors=True) == {"f", "i"}
    parts = list(tmp_path.glob("part-*.parquet"))
    assert len(parts) == 2
    for part in parts:
        assert pq.read_schema(part).field("score").type == pa.float64()
    assert dict(read_output(str(tmp_path))) == {"f": {"score": 0.5}, "i": {"score": 1.0}}


def test_dynamic_lossy_cast_is_error_row(tmp_path):
    """The reverse is lossy (0.5 into a pinned int64): the float row is an error row."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("i", {}, {"score": 1}, None, {})
        yield Done("f", {}, {"score": 0.5}, None, {})

    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 1)
    assert sink.existing_ids() == {"i", "f"} and sink.existing_ids(retry_errors=True) == {"i"}


def test_dynamic_integral_float_into_int_is_conflict(tmp_path):
    """Widening is directional: 2.0 into a pinned int64 column is a float into an int
    column (CONTRACT §8), not a widening, even though the value happens to be integral —
    an error row under drain and at flush for a direct append."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("i", {}, {"score": 1}, None, {})
        yield Done("f", {}, {"score": 2.0}, None, {})

    sink = ParquetSink(str(tmp_path / "drain"), flush_every=1)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 1)
    assert sink.existing_ids() == {"i", "f"} and sink.existing_ids(retry_errors=True) == {"i"}
    direct = ParquetSink(str(tmp_path / "direct"), flush_every=1)
    direct.append({"id": "a", "score": 1, "error": None})
    direct.append({"id": "b", "score": 2.0, "error": None})  # direct append: error row at flush
    assert direct.existing_ids(retry_errors=True) == {"a"}


def test_dynamic_value_rewrites_are_conflicts(tmp_path):
    """Only numeric widening is accepted into a pinned column. Arrow would happily cast
    1 -> "1" or True -> 1, but those rewrite the value — record, never guess — so an int
    into a pinned string column and a bool into a pinned int column are error rows."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("s", {}, {"label": "a", "n": 1}, None, {})
        yield Done("int-into-string", {}, {"label": 1}, None, {})
        yield Done("bool-into-int", {}, {"n": True}, None, {})

    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 2)
    assert sink.existing_ids() == {"s", "int-into-string", "bool-into-int"}
    assert sink.existing_ids(retry_errors=True) == {"s"}


def test_dynamic_value_rewrite_is_error_row_at_flush(tmp_path):
    """The same rule on the direct-append path: int -> string is an error row at flush."""
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "a", "label": "a", "error": None})
    sink.append({"id": "b", "label": 1, "error": None})
    assert sink.existing_ids() == {"a", "b"} and sink.existing_ids(retry_errors=True) == {"a"}


def test_mixed_types_in_first_buffer_cost_one_row(tmp_path, caplog):
    """{score: 1} then {score: "a"} appended directly (no probe) into ONE buffer fail batch
    type inference at flush. flush falls back to a per-row pass, so no buffered row is lost:
    the first typed value pins, the conflicting row is written as an error row, and the flush
    is logged once with the count. Under drain, probe checks the buffered types first."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("i", {}, {"score": 1}, None, {})
        yield Done("s", {}, {"score": "a"}, None, {})
        yield Done("j", {}, {"score": 2}, None, {})

    sink = ParquetSink(str(tmp_path), flush_every=10)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (2, 1)
    assert sink.rows_demoted == 0  # probe sees the buffered rows' types: caught before buffering
    assert sink.existing_ids() == {"i", "s", "j"} and sink.existing_ids(retry_errors=True) == {"i", "j"}
    assert dict(read_output(str(tmp_path))) == {"i": {"score": 1}, "j": {"score": 2}}
    # the same rows appended directly (no probe) reach flush, which demotes instead of raising
    direct = ParquetSink(str(tmp_path / "direct"), flush_every=10)
    for rec in (
        {"id": "i", "score": 1, "error": None},
        {"id": "s", "score": "a", "error": None},
        {"id": "j", "score": 2, "error": None},
    ):
        direct.append(rec)
    direct.flush()
    assert direct.rows_demoted == 1 and direct.existing_ids(retry_errors=True) == {"i", "j"}
    assert "1 of 3 rows do not fit the pinned schema" in caplog.text


def test_mixed_types_in_new_column_after_pin_cost_one_row(tmp_path):
    """After a pin, a NEW column with mixed types inside one buffer is the same case: the
    batch cannot be built, the per-row pass keeps the first typed value and demotes the
    conflicting row. The pinned column is untouched and every part stays readable."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("a", {}, {"score": 1}, None, {})  # buffer 1 pins score: int64
        yield Done("a2", {}, {"score": 1}, None, {})
        yield Done("b", {}, {"score": 2, "tag": 7}, None, {})  # buffer 2: tag int64 ...
        yield Done("c", {}, {"score": 3, "tag": "x"}, None, {})  # ... then tag string: demoted

    sink = ParquetSink(str(tmp_path), flush_every=2)
    asyncio.run(drain(results(), sink))
    assert sink.existing_ids() == {"a", "a2", "b", "c"}
    assert sink.existing_ids(retry_errors=True) == {"a", "a2", "b"}
    parts = sorted(str(p) for p in tmp_path.glob("part-*.parquet"))
    assert len(parts) == 2
    second = pq.read_schema(parts[1])  # tag first appears in part 2: pinned there as int64
    assert second.field("tag").type == pa.int64() and second.field("score").type == pa.int64()
    assert dict(read_output(str(tmp_path)))["b"] == {"score": 2, "tag": 7}


def test_nested_widening_follows_the_scalar_rule(tmp_path):
    """The conform rule is recursive: [1] widens into a pinned list<double> exactly as 1
    widens into double; a struct missing a pinned field is filled with null; a struct with
    a field the pin lacks extends the pin; a retyped field is a conflict."""
    import asyncio

    import pyarrow.dataset as ds

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("p", {}, {"v": [1.5], "m": {"a": 1, "b": "x"}}, None, {})  # pins list<double>, struct<a,b>
        yield Done("w", {}, {"v": [1], "m": {"a": 2}}, None, {})  # widens: list<int64>, struct<a>
        yield Done("x", {}, {"v": [1.5], "m": {"a": 3, "c": 1}}, None, {})  # extends: struct<a,b,c>
        yield Done("y", {}, {"v": [1.5], "m": {"a": "z"}}, None, {})  # struct field retyped
        yield Done("z", {}, {"v": [0.5, "s"]}, None, {})  # unserializable list

    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (3, 2)
    assert sink.existing_ids(retry_errors=True) == {"p", "w", "x"}
    parts = sorted(str(p) for p in tmp_path.glob("part-*.parquet"))
    t = ds.dataset(parts, format="parquet").to_table()
    assert t.schema.field("v").type == pa.list_(pa.float64())
    got = dict(read_output(str(tmp_path)))
    assert got["w"] == {"v": [1.0], "m": {"a": 2, "b": None}}
    assert got["x"] == {"v": [1.5], "m": {"a": 3, "b": None, "c": 1}}


@pytest.mark.parametrize(
    "container",
    [
        pa.struct([("x", pa.int64())]),
        pa.list_(pa.int64()),
        pa.list_(pa.int64(), 2),
        pa.map_(pa.string(), pa.int64()),
    ],
)
def test_fit_rejects_scalar_container_changes_in_either_direction(container):
    from saturate.schema import fit

    assert fit(pa.int64(), container) is None
    assert fit(container, pa.int64()) is None


def test_fit_widens_fixed_size_items_inside_a_sorted_map(tmp_path):
    from saturate import ParquetSink, read_output
    from saturate.schema import fit, is_untyped, without_untyped

    pair = pa.list_(pa.field("item", pa.int16(), nullable=False), 2)
    value = pa.map_(pa.string(), pa.field("value", pair, nullable=False), keys_sorted=True)
    assert without_untyped(value, force_nullable=True) == pa.map_(
        pa.string(), pa.list_(pa.int16(), 2), keys_sorted=True
    )

    pin = pa.map_(pa.string(), pa.list_(pa.int32(), 2), keys_sorted=True)
    assert fit(value, pin) == pin
    assert fit(pa.map_(pa.string(), pair), pin) is None  # unsorted keys
    assert fit(pa.map_(pa.large_string(), pair, keys_sorted=True), pin) is None
    assert fit(pa.map_(pa.string(), pa.list_(pa.int16(), 3), keys_sorted=True), pin) is None

    # Null-only fixed_size_list / map are untyped and never pin a null child in dynamic mode.
    null_fsl = pa.list_(pa.null(), 2)
    null_map = pa.map_(pa.string(), pa.null())
    assert is_untyped(null_fsl) and is_untyped(null_map)
    for fn in (False, True):
        assert without_untyped(null_fsl, force_nullable=fn) is None
        assert without_untyped(null_map, force_nullable=fn) is None

    sink = ParquetSink(tmp_path / "null_map_pin", flush_every=1)
    r1 = {"id": "a", "v": pa.scalar([("x", None)], type=null_map), "error": None}
    sink.probe(r1)
    sink.append(r1)
    r2 = {"id": "b", "v": pa.scalar([("x", 1)], type=pa.map_(pa.string(), pa.int64())), "error": None}
    sink.probe(r2)
    sink.append(r2)
    assert dict(read_output(tmp_path / "null_map_pin"))["b"]["v"] == [("x", 1)]


def test_pinned_schema_is_read_back_on_resume(tmp_path):
    """The pin is a property of the output dir, not of one sink object: a fresh sink on a
    dir with parts reads the newest part's schema before its first flush. Otherwise a
    retry run whose first row is the float the previous run error-rowed would pin double
    and write a part unreadable beside the int64 ones."""
    import asyncio

    import pyarrow.dataset as ds

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    first = ParquetSink(str(tmp_path), flush_every=1)  # run 1 pins score: int64
    asyncio.run(drain(iter_async([Done("a", {}, {"score": 1}, None, {})]), first))
    again = ParquetSink(str(tmp_path), flush_every=1)  # run 2: the float first
    stats = asyncio.run(drain(iter_async([Done("f", {}, {"score": 0.5}, None, {})]), again))
    assert stats.rows_failed == 1 and again.existing_ids(retry_errors=True) == {"a"}
    third = ParquetSink(str(tmp_path), flush_every=1)  # run 3: an int, written as int64
    asyncio.run(drain(iter_async([Done("b", {}, {"score": 2}, None, {})]), third))
    parts = sorted(str(p) for p in tmp_path.glob("part-*.parquet"))
    assert len(parts) == 2
    for p in parts:
        assert pq.read_schema(p).field("score").type == pa.int64()
    assert ds.dataset(parts, format="parquet").to_table().num_rows == 2  # readable as one dataset
    assert set(dict(read_errors(str(tmp_path)))) == {"f"}


def test_unreadable_newest_part_falls_back_to_an_older_pin(tmp_path, caplog):
    """A crash-truncated newest part must not defeat the seed: the pin comes from the newest
    part whose footer reads. Only when no part is readable does the sink start unpinned."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    ParquetSink(str(tmp_path), flush_every=1).append({"id": "a", "score": 1, "error": None})  # int64
    (tmp_path / "part-9999999999999-000000-deadbeef.parquet").write_bytes(b"not parquet")
    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(drain(iter_async([Done("f", {}, {"score": 0.5}, None, {})]), sink))
    assert stats.rows_failed == 1  # the older part's int64 pin held: a float is a conflict
    assert "trying an older part" in caplog.text
    only_bad = tmp_path / "only-bad"
    only_bad.mkdir()
    (only_bad / "part-1-000000-deadbeef.parquet").write_bytes(b"not parquet")
    ParquetSink(str(only_bad), flush_every=1).append({"id": "a", "score": 1, "error": None})
    assert "starting unpinned" in caplog.text


def test_empty_lists_never_pin(tmp_path):
    """A column seen only as empty lists (list<null>) carries no type: it must not pin, or
    every later real value in that column would be an error row for the rest of the run."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("a", {}, {"tags": []}, None, {})
        yield Done("b", {}, {"tags": []}, None, {})
        yield Done("c", {}, {"tags": ["x"]}, None, {})
        yield Done("d", {}, {"tags": ["y"]}, None, {})

    sink = ParquetSink(str(tmp_path), flush_every=2)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (4, 0)
    assert dict(read_output(str(tmp_path)))["c"] == {"tags": ["x"]}
    fresh = ParquetSink(str(tmp_path), flush_every=1)  # the pin read back is list<string>
    asyncio.run(drain(iter_async([Done("e", {}, {"tags": ["z"]}, None, {})]), fresh))
    assert fresh.existing_ids(retry_errors=True) >= {"c", "d", "e"}


def test_narrow_pinned_types_accept_values_that_fit(tmp_path):
    """A declared run leaves int32/float32 parts behind; a dynamic resume infers int64/double.
    Same kind of thing and the value fits: accepted and cast. A float into the int column
    stays a conflict."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    declared = pa.schema([("id", pa.string()), ("n", pa.int32()), ("sc", pa.float32())])
    ParquetSink(str(tmp_path), flush_every=1, schema=declared).append(
        {"id": "a", "n": 1, "sc": 0.5, "error": None}
    )
    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(
        drain(
            iter_async([Done("b", {}, {"n": 2, "sc": 0.25}, None, {}), Done("c", {}, {"n": 2.5}, None, {})]),
            sink,
        )
    )
    assert (stats.rows_processed, stats.rows_failed) == (1, 1)
    parts = sorted(str(p) for p in tmp_path.glob("part-*.parquet"))
    assert all(pq.read_schema(p).field("n").type == pa.int32() for p in parts)


def test_parquet_sink_rejects_invalid_ids_and_error_types_at_boundary(tmp_path):
    """ParquetSink requires non-empty valid UTF-8 string ids and str|None error values."""
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=2)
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
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path))
    sink.begin_run((0, 1))
    sink.write_telemetry((0, 1), ["{}"])  # run 1 crashes before its marker
    sink.begin_run((0, 1))
    sink.write_telemetry((0, 1), ["{}"])
    assert len(list(tmp_path.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))) == 2


def test_manifest_read_retries_transient_errors(tmp_path, monkeypatch):
    """A transient remote failure (a 429 under concurrent reads) must not mark a manifest
    unreadable and re-pay its rows: the read is retried before giving up."""
    from saturate import ParquetSink
    from saturate import sink as sink_mod

    sink = ParquetSink(str(tmp_path), flush_every=1)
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


def test_dynamic_probe_accepts_nulls_new_fields_and_empty_lists(tmp_path):
    """The pinned-type check must not reject rows flush would accept: nulls, empty
    lists and fields the schema has not seen yet all merge into the pinned schema."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("a", {}, {"score": 1, "tags": ["x"]}, None, {})
        yield Done("b", {}, {"score": None, "tags": [], "extra": "new"}, None, {})

    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (2, 0)
    assert dict(read_output(str(tmp_path)))["b"] == {"score": None, "tags": [], "extra": "new"}


def test_schema_rejected_for_custom_sink_objects():
    """pump(schema=) is never silently ignored: a custom sink object with a schema
    raises."""
    import pytest

    from saturate.sink import as_sink

    class Custom:
        def existing_ids(self, retry_errors=False):
            return set()

        def append(self, r):
            pass

        def flush(self):
            pass

    with pytest.raises(ValueError, match="pass it to your sink"):
        as_sink(Custom(), schema=pa.schema([("id", pa.string()), ("error", pa.string())]))


def test_nonserializable_parse_value_becomes_error_row(tmp_path):
    """{'value': object()} passes the dict check but cannot be stored: it becomes a
    healable error row, not a flush failure with no durable record."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("bad", {}, {"value": object()}, None, {})
        yield Done("good", {}, {"value": 1}, None, {})

    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 1)
    assert sink.existing_ids(retry_errors=True) == {"good"}  # bad is healable


def test_filesink_rejects_unsafe_ext(tmp_path):
    """ext lands in filenames and must be a safe literal suffix."""
    import pytest

    for bad in ("", ".", "txt", ".t/xt", ".t\\xt", "..txt", ".a\x00b", ".a\x7fb"):
        with pytest.raises(ValueError, match="unsafe ext"):
            FileSink(tmp_path / "out", ext=bad)


def test_all_null_column_inherits_pinned_type(tmp_path):
    """An all-null user column in a later part must keep the type
    pinned at first flush, so cross-part dataset reads stay schema-stable."""
    import pyarrow.dataset as ds

    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "a", "text": "hi", "error": None})  # part 1 pins text: string
    sink.append({"id": "b", "text": None, "error": None})  # part 2: all-null text
    parts = sorted(str(p) for p in tmp_path.glob("part-*.parquet"))
    t = ds.dataset(parts, format="parquet").to_table()
    assert t.schema.field("text").type == pa.string()
    assert dict(zip(t["id"].to_pylist(), t["text"].to_pylist(), strict=True)) == {"a": "hi", "b": None}


def test_all_null_part_carries_full_pinned_schema(tmp_path, monkeypatch):
    """#12: every part materializes the full pinned schema, including an all-null part, so
    first-fragment readers (pyarrow.dataset's default) keep the column whichever part sorts
    first. With a part-name ms collision, the seq counter keeps the order deterministic."""
    import pyarrow.dataset as ds

    from saturate import ParquetSink
    from saturate import sink as sink_mod

    monkeypatch.setattr(sink_mod.time, "time", lambda: 1_234_567_890.0)  # force the collision
    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "a", "text": "hi", "error": None})  # part 1 pins text: string
    sink.append({"id": "b", "text": None, "error": None})  # part 2: all-null text
    parts = sorted(str(p) for p in tmp_path.glob("part-*.parquet"))
    assert len(parts) == 2
    for p in parts:  # the #12 guarantee: each part individually carries text: string
        assert pq.read_schema(p).field("text").type == pa.string()
    for order in (parts, parts[::-1]):  # first-fragment reads survive EITHER order
        t = ds.dataset(order, format="parquet").to_table()
        assert dict(zip(t["id"].to_pylist(), t["text"].to_pylist(), strict=True)) == {"a": "hi", "b": None}
    # seq counter: same-ms parts still sort in write order
    t = ds.dataset(parts, format="parquet").to_table()
    assert t["id"].to_pylist() == ["a", "b"]


def test_skip_done_with_external_set():
    stats = Stats()
    rows = [("a", {}), ("b", {}), ("b", {}), ("c", {})]
    kept = [i for i, _ in skip_done(iter(rows), done={"a"}, stats=stats)]
    assert kept == ["b", "c"]
    assert (stats.rows_total, stats.rows_done_prior, stats.rows_deduped) == (4, 1, 1)


def test_reserved_columns_win_over_parse(tmp_path):
    """Parse returning its own 'id' must not break resume."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    async def results():
        yield Done("row-1", {}, {"id": "chatcmpl-xyz", "text": "hi"}, None, {})

    sink = ParquetSink(str(tmp_path), flush_every=1)
    asyncio.run(drain(results(), sink))
    assert sink.existing_ids() == {"row-1"}
    # stats sidecar (CONTRACT §5): exact counts + geometry for storage-only readers
    import json as _json

    sink.write_stats((2, 4), _json.dumps({"rows_processed": 1, "rows_failed": 0}))
    got = _json.loads((tmp_path / "__saturate" / "completions" / "stats-2.json").read_text())
    assert (got["rank"], got["world"], got["rows_processed"]) == (2, 4, 1)


def test_content_id_rejects_objects():
    """Unstable reprs must be refused, not silently hashed."""
    import pytest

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
    from hypothesis import strategies as st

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
    """0.1.1: a fresh hf:// output path must not crash existing_ids() — the sink
    ensures the dataset repo / bucket exists (private, exist_ok) at construction
    (live failure: RepositoryNotFoundError from the Slack OCR snippet's first run)."""
    calls = []

    class FakeApi:
        def create_repo(self, repo, **kw):
            calls.append(("repo", repo, kw.get("repo_type"), kw.get("private")))

        def create_bucket(self, repo, **kw):
            calls.append(("bucket", repo, kw.get("private")))

    import huggingface_hub

    from saturate import ParquetSink

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    ParquetSink("hf://datasets/owner/name/runs/out")
    ParquetSink("hf://buckets/owner/name/runs/out")
    assert ("repo", "owner/name", "dataset", True) in calls
    assert ("bucket", "owner/name", True) in calls
    ParquetSink(str(tmp_path / "datasets/owner/name"))  # local lookalike: untouched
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

    from saturate import ParquetSink

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(fsspec, "url_to_fs", lambda uri: (FakeFs("shfs"), "datasets/owner/name/runs"))
    ParquetSink("shfs://datasets/owner/name/runs")
    assert calls == []
    monkeypatch.setattr(fsspec, "url_to_fs", lambda uri: (FakeFs(("hf",)), "datasets/owner/name/runs"))
    ParquetSink("hf://datasets/owner/name/runs")
    assert calls == ["owner/name"]


def test_existing_ids_concurrent_reads_match_sequential(tmp_path):
    """Resume reads manifest sidecars on a thread pool: the result must be exactly
    the sequential one — an uncovered part (sidecar deleted) is scanned, a corrupt
    sidecar is skipped and its part scanned as fallback, every id is recovered."""
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=1)
    ids = {f"row-{i:03d}" for i in range(200)}
    for i, id_ in enumerate(sorted(ids)):
        sink.append({"id": id_, "error": "http 500: nope" if i % 7 == 0 else None})
    manifests = sorted((tmp_path / "__saturate" / "manifest").glob("ids-part-*.parquet"))
    err_files = sorted((tmp_path / "__saturate" / "errors").glob("err-*.jsonl"))
    errored = {f"row-{i:03d}" for i in range(200) if i % 7 == 0}
    assert len(manifests) == 200 - len(errored)
    assert len(err_files) == len(errored)
    manifests[3].unlink()  # uncovered part: scanned individually
    manifests[150].write_bytes(b"not parquet")  # unreadable sidecar: its part is scanned
    for workers in (16, 1):
        s = ParquetSink(str(tmp_path), read_workers=workers)
        assert s.existing_ids() == ids
        assert s.existing_ids(retry_errors=True) == ids - errored


def test_existing_ids_warns_on_many_manifest_files(tmp_path, caplog):
    """Past ~1000 sidecars, resume cost on a remote store is the per-file round-trip;
    say so once and point at the knob (flush_every)."""
    from saturate import ParquetSink

    mdir = tmp_path / "__saturate" / "manifest"
    mdir.mkdir(parents=True)
    table = pa.Table.from_pylist([{"id": "x", "error": None}])
    for i in range(1001):
        (tmp_path / f"part-{i:05d}.parquet").touch()
        pq.write_table(table, mdir / f"ids-part-{i:05d}.parquet")
    assert ParquetSink(str(tmp_path)).existing_ids() == {"x"}
    err = caplog.text
    assert "resume: reading 1001 manifest files" in err and "flush_every" in err


def test_existing_ids_ignores_orphan_manifest_without_part(tmp_path, caplog):
    """A manifest sidecar whose part file is absent (e.g. from a non-transactional bucket batch
    killed mid-apply) must not hide those ids from resume."""
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "durable", "text": "ok", "error": None})
    orphan = tmp_path / "__saturate" / "manifest" / "ids-part-9999999999999-000001-deadbeef.parquet"
    pq.write_table(pa.Table.from_pylist([{"id": "lost-row", "error": None}]), orphan)
    assert ParquetSink(str(tmp_path)).existing_ids() == {"durable"}
    assert "ignoring 1 orphan manifest" in caplog.text


def test_struct_field_first_seen_null_fills_in_later(tmp_path):
    """A nested field only ever seen as None must not pin as null: the first typed value
    fills the pin in, exactly as a top-level all-null column waits for its first value."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    sink = ParquetSink(str(tmp_path), flush_every=1)
    rows = [
        Done("a", {}, {"meta": {"model": "x", "reason": None}}, None, {}),
        Done("b", {}, {"meta": {"model": "x", "reason": "stop"}}, None, {}),
    ]
    stats = asyncio.run(drain(iter_async(rows), sink))
    assert (stats.rows_processed, stats.rows_failed) == (2, 0)
    assert dict(read_output(str(tmp_path)))["b"] == {"meta": {"model": "x", "reason": "stop"}}
    fresh = ParquetSink(str(tmp_path), flush_every=1)  # the pin read back is the filled-in one
    asyncio.run(
        drain(iter_async([Done("c", {}, {"meta": {"model": "y", "reason": "len"}}, None, {})]), fresh)
    )
    assert fresh.existing_ids(retry_errors=True) == {"a", "b", "c"}


def test_nested_empty_object_is_an_error_row_not_a_crash(tmp_path):
    """Parquet cannot write a struct with no fields below the top level. Such a row is an
    error row (probe under drain, demotion at flush for a direct append); the part write
    never raises and never leaves a partial file behind."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    bad = {"meta": {"model": "x", "extra": {}}}
    sink = ParquetSink(str(tmp_path), flush_every=1)
    good = {"meta": {"model": "y", "extra": {"k": 1}}}
    stats = asyncio.run(
        drain(iter_async([Done("a", {}, bad, None, {}), Done("b", {}, good, None, {})]), sink)
    )
    assert (stats.rows_processed, stats.rows_failed) == (1, 1)
    direct = ParquetSink(str(tmp_path / "direct"), flush_every=1)
    direct.append({"id": "a", **bad, "error": None})
    direct.flush()
    assert direct.rows_demoted == 1 and direct.existing_ids() == {"a"}
    assert all(p.stat().st_size > 0 for p in (tmp_path / "direct").glob("part-*.parquet"))


def test_pin_is_seeded_by_existing_ids_before_any_request(tmp_path):
    from saturate import ParquetSink

    ParquetSink(str(tmp_path), flush_every=1).append({"id": "a", "score": 1, "error": None})
    sink = ParquetSink(str(tmp_path))
    sink.existing_ids()
    assert sink._seeded and sink._pinned["score"] == pa.int64()


def test_salvage_demotes_a_value_that_does_not_fit_the_widened_type(tmp_path):
    """Two rows whose TYPES unify (int64 + double) but whose VALUES do not (2**60 is not
    exactly representable as a double) must cost one error row, never a raise at flush."""
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=2)
    sink.append({"id": "big", "x": 2**60, "error": None})
    sink.append({"id": "half", "x": 0.5, "error": None})
    sink.flush()
    assert sink.rows_demoted == 1 and sink.existing_ids() == {"big", "half"}
    assert sink.existing_ids(retry_errors=True) == {"half"}  # widened to double: 2**60 does not fit


def test_flush_defaults_are_a_thousand_rows_or_an_age(tmp_path):
    """Every output flushes by size or age: 1000 rows, or the oldest buffered row 10 s old
    locally and 60 s remotely, where each write is a slow commit. A fast run then writes about
    one part a second, not one per few rows; a slow one about every 10 s locally."""
    from saturate.sink import ParquetSink

    local = ParquetSink(str(tmp_path))
    assert (local.flush_every, local.flush_interval_s) == (1000, 10.0)
    remote = ParquetSink(f"memory://{tmp_path.name}/remote")  # any non-local fsspec store
    assert (remote.flush_every, remote.flush_interval_s) == (1000, 60.0)
    explicit = ParquetSink(f"memory://{tmp_path.name}/explicit", flush_every=5, flush_interval_s=2.0)
    assert (explicit.flush_every, explicit.flush_interval_s) == (5, 2.0)


def test_buffer_flushes_by_age_before_it_fills(tmp_path, monkeypatch):
    """A slow remote run must not hold rows in memory for hours waiting for 1000 of them:
    the append that finds the oldest buffered row older than flush_interval_s flushes."""
    import saturate.sink as sink_mod
    from saturate.sink import ParquetSink

    now = [100.0]
    monkeypatch.setattr(sink_mod.time, "monotonic", lambda: now[0])
    sink = ParquetSink(str(tmp_path), flush_every=1000, flush_interval_s=60.0)
    sink.append({"id": "a", "error": None})
    now[0] += 59.0
    sink.append({"id": "b", "error": None})
    assert list(tmp_path.glob("part-*.parquet")) == []  # neither full nor old yet
    now[0] += 1.0
    sink.append({"id": "c", "error": None})  # the oldest row is now 60 s old
    parts = list(tmp_path.glob("part-*.parquet"))
    assert len(parts) == 1 and pq.read_table(parts[0]).num_rows == 3
    now[0] += 59.0
    sink.append({"id": "d", "error": None})  # the clock restarts at the next buffered row
    assert len(list(tmp_path.glob("part-*.parquet"))) == 1


def _flaky_open(sink, fail_times: int, monkeypatch, match: str = "part-"):
    """Make sink.fs.open raise on its first `fail_times` writes of paths containing `match`.
    Patched through monkeypatch: fsspec caches filesystem instances, so a bare assignment
    would leak the failures into every later test using the local filesystem."""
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
    """Transient errors on a part upload (two 503s here) are retried: they do not abort the
    run (re-paying every request in flight). The retry uses the same name, so a write that
    landed despite the error is overwritten, not duplicated."""
    import saturate.sink as sink_mod
    from saturate.sink import ParquetSink

    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: None)
    sink = ParquetSink(str(tmp_path), flush_every=2)
    calls = _flaky_open(sink, fail_times=2, monkeypatch=monkeypatch)
    for i in range(4):
        sink.append({"id": str(i), "out": i, "error": None})
    assert calls["failed"] == 2
    parts = sorted(tmp_path.glob("part-*.parquet"))
    assert len(parts) == 2  # one part per flush — the retries left no extra files
    assert sink.existing_ids() == {"0", "1", "2", "3"}
    assert dict(read_output(str(tmp_path))) == {str(i): {"out": i} for i in range(4)}


def test_a_persistent_part_write_error_still_raises_and_leaves_no_partial_part(tmp_path, monkeypatch):
    import pytest

    import saturate.sink as sink_mod
    from saturate.sink import ParquetSink

    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: None)
    sink = ParquetSink(str(tmp_path), flush_every=1)
    calls = _flaky_open(sink, fail_times=99, monkeypatch=monkeypatch)
    with pytest.raises(OSError, match="503"):
        sink.append({"id": "a", "error": None})
    assert calls["failed"] == 4  # the first try plus three retries
    assert list(tmp_path.glob("part-*.parquet")) == []
    assert sink.existing_ids() == set()  # nothing durable: the row is safely re-run


def _pinned_with_null_leaf(tmp_path):
    """A sink that has written meta = {"a": None, "b": 1}: a, only ever seen as None, is left
    out of the pin, so meta pins as struct<b: int64>."""
    from saturate.sink import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "r1", "meta": {"a": None, "b": 1}, "count": 1, "error": None})
    assert sink._pinned["meta"] == pa.struct([("b", pa.int64())])
    return sink


def test_a_rejected_record_does_not_change_the_pin(tmp_path):
    """probe() only reads the pin. A record rejected on a later field (count) leaves no
    widening of meta.a behind, so later valid rows are not demoted."""
    import pytest

    sink = _pinned_with_null_leaf(tmp_path)
    before = sink._pinned["meta"]
    with pytest.raises(TypeError, match="count"):
        sink.probe({"id": "r2", "meta": {"a": {"x": 5}, "b": 2}, "count": "not-a-number", "error": None})
    assert sink._pinned["meta"] == before  # the rejected record left no trace
    sink.probe({"id": "r3", "meta": {"a": 5, "b": 4}, "count": 4, "error": None})  # fits the real pin


def test_a_row_demoted_at_flush_does_not_change_the_pin(tmp_path):
    """The same, on the flush path: a buffered row that fails on a later column is demoted to
    an error row, and must not leave its nested extension on the pin either."""
    sink = _pinned_with_null_leaf(tmp_path)
    before = sink._pinned["meta"]
    sink.flush_every = 10
    sink.append({"id": "r2", "meta": {"a": {"x": 5}, "b": 2}, "count": "not-a-number", "error": None})
    sink.flush()
    assert sink.rows_demoted == 1
    assert sink._pinned["meta"] == before
    sink.append({"id": "r3", "meta": {"a": 5, "b": 4}, "count": 4, "error": None})
    sink.flush()
    assert sink.rows_demoted == 1  # r3 stored, not demoted
    assert "r3" in sink.existing_ids(retry_errors=True)


def test_a_value_arrow_cannot_convert_is_an_error_row_not_a_crash(tmp_path):
    """A uuid.UUID makes Arrow raise ArrowNotImplementedError, which is not a TypeError. The row
    becomes an error row; uncaught, it would abort the run and every resume at the same row."""
    import asyncio
    import uuid

    from saturate.core import Done
    from saturate.sink import ParquetSink, drain

    async def results():
        yield Done("good", {}, {"v": "x"}, None, {})
        yield Done("uuid", {}, {"v": uuid.uuid4()}, None, {})
        yield Done("after", {}, {"v": "y"}, None, {})

    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (2, 1)
    assert sink.existing_ids(retry_errors=True) == {"good", "after"}


def test_a_retyped_nested_field_error_names_the_way_out(tmp_path):
    import pytest

    from saturate.sink import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "a", "meta": {"lang": "en"}, "error": None})
    with pytest.raises(TypeError, match="schema=.*JSON string"):
        sink.probe({"id": "b", "meta": {"lang": 5}, "error": None})


def test_salvage_keeps_an_accepted_extension_and_undoes_only_the_rejected_row(tmp_path):
    """One batch: r2 legitimately types meta.a (the pin is extended with it), r3 would type
    it differently and fails on another column (demoted, it leaves no trace)."""
    sink = _pinned_with_null_leaf(tmp_path)
    sink.flush_every = 10
    sink.append({"id": "r2", "meta": {"a": "en", "b": 2}, "count": 2, "error": None})
    sink.append({"id": "r3", "meta": {"a": {"x": 5}, "b": 3}, "count": "not-a-number", "error": None})
    sink.flush()
    assert sink.rows_demoted == 1
    assert pa.types.is_string(sink._pinned["meta"].field("a").type)  # r2's extension kept
    assert sink.existing_ids(retry_errors=True) == {"r1", "r2"}


def test_a_direct_append_of_an_unconvertible_value_is_demoted_at_flush(tmp_path):
    """append() without probe(): a value Arrow cannot convert must not crash the append."""
    import uuid

    from saturate.sink import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=2)
    sink.append({"id": "a", "v": "x", "error": None})
    sink.append({"id": "b", "v": uuid.uuid4(), "error": None})
    assert sink.rows_demoted == 1
    assert sink.existing_ids(retry_errors=True) == {"a"}


def test_filesink_refuses_a_uri():
    """FileSink('hf://...') raises. It must not write to a local directory literally named 'hf:',
    which is lost when a Job ends while the run reports success."""
    import pytest

    with pytest.raises(ValueError, match="local directory"):
        FileSink("hf://datasets/me/out")


def test_a_local_part_write_leaves_no_truncated_part_or_temp_file(tmp_path, monkeypatch):
    """A kill mid-write leaves no truncated part-*.parquet to break whole-dir readers: local
    parts are written to a dot-prefixed temp name and then moved."""
    import pytest

    import saturate.sink as sink_mod
    from saturate.sink import ParquetSink

    class Killed(BaseException):  # a SIGKILL: no handler runs, nothing is cleaned up
        pass

    sink = ParquetSink(str(tmp_path), flush_every=1)

    def half_write(table, f, **kw):
        f.write(b"PAR1 truncated")
        raise Killed()

    monkeypatch.setattr(sink_mod.pq, "write_table", half_write)
    monkeypatch.setattr(sink.fs, "rm", lambda *a, **k: None)  # the process is gone: no cleanup
    with pytest.raises(Killed):
        sink.append({"id": "a", "error": None})
    assert list(tmp_path.glob("part-*.parquet")) == []  # at most a dot-prefixed temp no reader globs
    monkeypatch.undo()
    sink.append({"id": "b", "error": None})
    assert len(list(tmp_path.glob("part-*.parquet"))) == 1  # "a" was still buffered: it lands too
    assert sink.existing_ids() == {"a", "b"}


def test_drain_closes_the_results_stream_when_the_sink_fails(tmp_path):
    """A sink error closes the upstream generator. A suspended generator would keep its requests
    running with nothing consuming them (for an embedder on a long-lived loop)."""
    import asyncio

    import pytest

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
    not exist yet caches "missing"; the sink then creates the repo, and must clear that entry,
    or every write fails with FileNotFoundError. A real HfFileSystem, with the Hub calls mocked."""
    from types import SimpleNamespace
    from typing import Any, cast

    import huggingface_hub
    from huggingface_hub import HfFileSystem
    from huggingface_hub.errors import RepositoryNotFoundError

    import saturate
    from saturate import ParquetSink

    repo = "owner/created-after-a-missing-read"
    exists = {"repo": False}

    def repo_info(self, repo_id, *args, **kwargs):
        if repo_id == repo and not exists["repo"]:
            # Avoid importing httpx/httpx2 directly: huggingface_hub 1.x uses httpx while 2.x uses httpx2.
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
    sink = ParquetSink(uri)  # creates it
    assert exists["repo"]
    sink.fs.resolve_path(f"{sink.root}/part-0.parquet")  # no FileNotFoundError: "missing" is cleared


def _read_whole_dir(out):
    """The output read as one table by the two whole-directory readers people reach for first;
    either raises if two parts disagree on a type."""
    import pyarrow.dataset as ds

    return pq.read_table(str(out)), ds.dataset(str(out), format="parquet").to_table()


def _null_typed_paths(t: pa.DataType, path: str = "") -> list[str]:
    if pa.types.is_null(t):
        return [path]
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        return _null_typed_paths(t.value_type, f"{path}[]")
    if pa.types.is_struct(t):
        return [p for f in t for p in _null_typed_paths(f.type, f"{path}.{f.name}")]
    return []


def test_a_nested_field_first_seen_as_none_keeps_the_parts_readable_together(tmp_path):
    """#33 (1): no part carries a null-typed field. Writing {"meta": {"lang": None}} as
    struct<lang: null>, with a later part typing it as string, would make pq.read_table(dir)
    and pyarrow.dataset fail with "Unsupported cast from string to null"."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    rows = [
        Done("a", {}, {"meta": {"model": "x", "lang": None, "tags": []}}, None, {}),
        Done("b", {}, {"meta": {"model": "y", "lang": "en", "tags": ["t"]}}, None, {}),
    ]
    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(drain(iter_async(rows), sink))
    assert (stats.rows_processed, stats.rows_failed) == (2, 0)
    for table in _read_whole_dir(tmp_path):
        assert table.num_rows == 2
    for part in tmp_path.glob("part-*.parquet"):
        schema = pq.read_schema(part)
        assert [p for f in schema for p in _null_typed_paths(f.type, f.name)] == [], part.name
    got = dict(read_output(str(tmp_path)))
    assert got["b"] == {"meta": {"model": "y", "lang": "en", "tags": ["t"]}}
    assert got["a"] == {"meta": {"model": "x"}}  # lang and tags join the pin with b's part


def test_a_row_demoted_in_salvage_does_not_shape_the_part_or_the_pin(tmp_path):
    """#33 (2), the batch path: r2 types meta.a and is accepted on types, then demoted because
    its x value (2**60) does not fit the double column r3's 0.5 makes. The pin must be what the
    written rows say, so a later meta.a of another type (r4) is still free to set it."""
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "r1", "meta": {"a": None, "b": 1}, "error": None})
    sink.flush_every = 10
    sink.append({"id": "r2", "meta": {"a": "x", "b": 2}, "x": 2**60, "error": None})
    sink.append({"id": "r3", "meta": {"b": 3}, "x": 0.5, "error": None})
    sink.flush()
    assert sink.rows_demoted == 1
    sink.flush_every = 1
    sink.append({"id": "r4", "meta": {"a": 5, "b": 4}, "error": None})
    assert sink.rows_demoted == 1  # r4 stored: no written row ever typed meta.a
    assert sink.existing_ids(retry_errors=True) == {"r1", "r3", "r4"}
    assert dict(read_output(str(tmp_path)))["r4"] == {"meta": {"a": 5, "b": 4}, "x": None}


def test_a_new_nested_key_extends_the_struct_like_a_new_column(tmp_path):
    """#33 (3): a nested key missing from the first part extends the struct, as a new
    top-level key adds a column; it is not an error row on every retry. Every part stays
    readable with the whole-directory readers, and the unified schema of the parts reads
    every field."""
    import asyncio

    import pyarrow.dataset as ds

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    rows = [
        Done("a", {}, {"meta": {"lang": "en"}}, None, {}),
        Done("b", {}, {"meta": {"lang": "fr", "script": "Latn"}}, None, {}),
        Done("c", {}, {"meta": {"lang": "de"}}, None, {}),
    ]
    sink = ParquetSink(str(tmp_path), flush_every=1)
    stats = asyncio.run(drain(iter_async(rows), sink))
    assert (stats.rows_processed, stats.rows_failed) == (3, 0)
    for table in _read_whole_dir(tmp_path):
        assert table.num_rows == 3
    parts = sorted(tmp_path.glob("part-*.parquet"))
    unified = pa.unify_schemas([pq.read_schema(p) for p in parts])
    full = ds.dataset([str(p) for p in parts], format="parquet", schema=unified).to_table()
    by_id = {r["id"]: r["meta"] for r in full.to_pylist()}
    assert by_id == {
        "a": {"lang": "en", "script": None},
        "b": {"lang": "fr", "script": "Latn"},
        "c": {"lang": "de", "script": None},
    }
    assert dict(read_output(str(tmp_path)))["b"] == {"meta": {"lang": "fr", "script": "Latn"}}


def test_a_field_typed_after_it_was_first_none_is_stored_on_every_pyarrow(tmp_path):
    """The pin keeps struct fields in pin order and appends new ones (meta: struct<b, a>), while
    inference orders them as they arrive (struct<a, b>). The cast matches struct fields by name,
    so pin order and arrival order may differ."""
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "r1", "m": {"a": None, "b": 1}, "error": None})
    sink.append({"id": "r2", "m": {"a": "x", "b": 2}, "error": None})
    assert sink.rows_demoted == 0
    assert dict(read_output(str(tmp_path)))["r2"] == {"m": {"b": 2, "a": "x"}}


def test_probe_checks_a_row_against_the_types_flush_stores(tmp_path):
    """m.new arrives as [] (dropped: no type yet), then as "x" in the same batch. Flush keeps
    both rows; probe checks the types flush stores, not the raw list<null>, so it accepts the
    second."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "p", "m": {"old": 0}, "error": None})
    sink.flush_every = 10
    rows = [
        Done("a", {}, {"m": {"old": 1, "new": []}}, None, {}),
        Done("b", {}, {"m": {"old": 2, "new": "x"}}, None, {}),
    ]
    stats = asyncio.run(drain(iter_async(rows), sink))
    assert (stats.rows_processed, stats.rows_failed) == (2, 0)
    assert dict(read_output(str(tmp_path)))["b"] == {"m": {"old": 2, "new": "x"}}


def test_salvage_works_out_the_shared_types_again_after_each_demotion(tmp_path):
    """Row a's 2**60 does not fit the double x that row b's 0.5 makes, so a is demoted. Without
    a, y is int64 and b's 2**60 fits, so b is stored: it is not judged against types a gave."""
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=2)
    sink.append({"id": "a", "x": 2**60, "y": 0.5, "error": None})
    sink.append({"id": "b", "x": 0.5, "y": 2**60, "error": None})
    assert sink.rows_demoted == 1
    assert sink.existing_ids(retry_errors=True) == {"b"}
    assert dict(read_output(str(tmp_path)))["b"] == {"x": 0.5, "y": 2**60}


def test_a_declared_schema_rejects_undeclared_nested_keys(tmp_path):
    """An undeclared key at any depth (inside lists too) is refused like a top-level one, naming
    the key. A declared struct<a> does not silently drop m.b while the row succeeds."""
    import asyncio

    import pytest

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    schema = pa.schema(
        [
            ("id", pa.string()),
            ("m", pa.struct([("a", pa.int64())])),
            ("items", pa.list_(pa.struct([("k", pa.string())]))),
        ]
    )
    sink = ParquetSink(str(tmp_path), flush_every=1, schema=schema)
    rows = [
        Done("ok", {}, {"m": {"a": 1}, "items": [{"k": "x"}]}, None, {}),
        Done("nested", {}, {"m": {"a": 1, "b": "lost"}}, None, {}),
        Done("in-list", {}, {"items": [{"k": "x", "z": 2}]}, None, {}),
    ]
    stats = asyncio.run(drain(iter_async(rows), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 2)
    assert sink.existing_ids(retry_errors=True) == {"ok"}
    with pytest.raises(ValueError, match=r"m\.b"):
        sink.probe({"id": "x", "m": {"a": 1, "b": "lost"}, "error": None})
    with pytest.raises(ValueError, match=r"items\[\]\.z"):
        sink.append({"id": "y", "items": [{"k": "x", "z": 2}], "error": None})


def test_an_untyped_nested_field_does_not_clash_within_one_batch(tmp_path):
    """m is not pinned yet. m.new arrives as [] (no type: never written), then as "x" in the
    same batch. Probe and flush do not compare the untyped list<null> with string, so both
    rows are written."""
    import asyncio

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    rows = [
        Done("a", {}, {"m": {"new": [], "k": 1}}, None, {}),
        Done("b", {}, {"m": {"new": "x", "k": 2}}, None, {}),
    ]
    sink = ParquetSink(str(tmp_path), flush_every=10)
    stats = asyncio.run(drain(iter_async(rows), sink))
    assert (stats.rows_processed, stats.rows_failed) == (2, 0)
    direct = ParquetSink(str(tmp_path / "direct"), flush_every=10)
    direct.append({"id": "a", "m": {"new": [], "k": 1}, "error": None})
    direct.append({"id": "b", "m": {"new": "x", "k": 2}, "error": None})
    direct.flush()
    assert direct.rows_demoted == 0
    assert dict(read_output(str(tmp_path / "direct")))["b"] == {"m": {"new": "x", "k": 2}}


def test_a_struct_with_a_repeated_field_name_is_an_error_row(tmp_path):
    """A dict cannot repeat a key, but an Arrow StructScalar can repeat a field name. A cast
    would keep one of the two values without a word, so the row is demoted to the error sidecar."""
    from saturate import ParquetSink, read_errors

    repeated = pa.StructArray.from_arrays([pa.array([1]), pa.array([2])], names=["x", "x"])[0]
    sink = ParquetSink(str(tmp_path), flush_every=1)
    sink.append({"id": "first", "m": {"x": 0}, "error": None})
    sink.append({"id": "repeated", "m": repeated, "error": None})
    assert dict(read_output(tmp_path)) == {"first": {"m": {"x": 0}}}
    errs = dict(read_errors(tmp_path))
    assert set(errs) == {"repeated"} and "repeated field name" in errs["repeated"]
    assert sink.rows_demoted == 1


def _finished_output(tmp_path):
    """An output with every kind of file a run writes: parts, manifests, a marker, stats and
    telemetry."""
    from saturate import ParquetSink

    sink = ParquetSink(str(tmp_path), flush_every=2)
    for i in range(4):
        sink.append({"id": f"r{i}", "text": f"row {i}", "error": None})
    sink.append({"id": "bad", "error": "HTTP 400"})
    sink.flush()
    sink.write_telemetry((0, 1), ['{"t": 1}'])
    sink.write_stats((0, 1), "{}")
    sink.write_marker((0, 1))
    return sink


def test_a_declared_output_loads_with_load_dataset_and_read_table(tmp_path):
    """Nothing beside the parts is read as data. Parquet parts store successes only (no error
    column); errors live in __saturate/errors/ and are skipped by raw loaders."""
    datasets = pytest.importorskip("datasets")
    import pyarrow.dataset as ds

    from saturate import ParquetSink, read_errors

    schema = pa.schema([("id", pa.string()), ("text", pa.string())])
    sink = ParquetSink(str(tmp_path), flush_every=1, schema=schema)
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


def test_an_output_in_the_old_layout_resumes(tmp_path):
    """Outputs written before 0.3 keep their manifests in _manifest/: resume still reads them."""
    from saturate import ParquetSink

    _finished_output(tmp_path)
    (tmp_path / "__saturate" / "manifest").rename(tmp_path / "_manifest")
    resumed = ParquetSink(str(tmp_path))
    assert resumed.existing_ids() == {"r0", "r1", "r2", "r3", "bad"}
    assert resumed.existing_ids(retry_errors=True) == {"r0", "r1", "r2", "r3"}


def test_an_output_with_manifests_in_both_layouts_resumes(tmp_path):
    """An old output resumed by 0.5 holds manifests in _manifest/ and __saturate/manifest/."""
    from saturate import ParquetSink

    _finished_output(tmp_path)
    old = tmp_path / "_manifest"
    old.mkdir()
    moved = sorted((tmp_path / "__saturate" / "manifest").glob("ids-*.parquet"))[:1]
    for path in moved:
        path.rename(old / path.name)
    assert moved and list((tmp_path / "__saturate" / "manifest").glob("ids-*.parquet"))
    resumed = ParquetSink(str(tmp_path))
    assert resumed.existing_ids() == {"r0", "r1", "r2", "r3", "bad"}
    assert resumed.existing_ids(retry_errors=True) == {"r0", "r1", "r2", "r3"}


def test_an_inferred_schema_that_grows_is_read_whole_by_read_output_only(tmp_path):
    """Error-first dynamic outputs now load cleanly (no error-only Parquet part), while a
    dynamic schema that adds a new success column in a later part still needs read_output()."""
    datasets = pytest.importorskip("datasets")

    from saturate import ParquetSink

    err_first = tmp_path / "err_first"
    ef_sink = ParquetSink(str(err_first), flush_every=1)
    ef_sink.append({"id": "bad", "error": "HTTP 500"})  # writes JSONL only, zero Parquet parts
    ef_sink.append({"id": "ok", "text": "hi", "error": None})
    assert sorted(pq.read_table(str(err_first)).column_names) == ["id", "text"]
    assert datasets.load_dataset(str(err_first), split="train")["text"] == ["hi"]

    growing = tmp_path / "growing"
    sink = ParquetSink(str(growing), flush_every=1)
    sink.append({"id": "a", "base": 1, "error": None})
    sink.append({"id": "b", "base": 2, "text": "hi", "error": None})
    assert sorted(pq.read_table(str(growing)).column_names) == ["base", "id"]  # text dropped
    with pytest.raises(datasets.exceptions.DatasetGenerationError):
        datasets.load_dataset(str(growing), split="train")
    assert dict(read_output(str(growing))) == {"a": {"base": 1}, "b": {"base": 2, "text": "hi"}}


def test_an_output_in_a_subdirectory_loads_with_data_dir(tmp_path):
    """The README writes to .../data inside a dataset repo; load_dataset takes data_dir=."""
    datasets = pytest.importorskip("datasets")

    from saturate import ParquetSink

    schema = pa.schema([("id", pa.string()), ("text", pa.string())])
    sink = ParquetSink(str(tmp_path / "data"), flush_every=1, schema=schema)
    sink.append({"id": "r0", "text": "row 0", "error": None})
    sink.write_marker((0, 1))
    (tmp_path / "README.md").write_text("# results\n")
    loaded = datasets.load_dataset(str(tmp_path), data_dir="data", split="train")
    assert loaded["id"] == ["r0"]


def test_a_resumed_old_output_writes_its_sidecars_in_the_new_layout(tmp_path):
    """0.3 never writes the old locations and never moves or deletes the old files."""
    from saturate import ParquetSink

    old = _finished_output(tmp_path)
    (tmp_path / "__saturate" / "manifest").rename(tmp_path / "_manifest")
    (tmp_path / "__saturate" / "completions").rename(tmp_path / "completions")
    old_manifests = sorted(p.name for p in (tmp_path / "_manifest").iterdir())
    resumed = ParquetSink(str(tmp_path), flush_every=1)
    assert "r0" in resumed.existing_ids()
    resumed.append({"id": "r9", "text": "row 9", "error": None})
    resumed.write_marker((0, 1))
    assert sorted(p.name for p in (tmp_path / "_manifest").iterdir()) == old_manifests
    assert (tmp_path / "completions" / "shard-0.done").exists()  # left in place
    assert (tmp_path / "__saturate" / "completions" / "shard-0.done").exists()
    assert len(list((tmp_path / "__saturate" / "manifest").glob("ids-*.parquet"))) == 1
    assert old.rows_written == 5


def test_a_remote_style_output_round_trips(tmp_path):
    """Object stores have no directories: a glob of a missing prefix returns nothing, and the
    nested __saturate/ paths need no makedirs. memory:// behaves that way."""
    import fsspec

    from saturate import ParquetSink

    out = f"memory://saturate-{tmp_path.name}"
    sink = ParquetSink(out, flush_every=1)
    assert sink.existing_ids() == set()  # no output yet
    sink.append({"id": "r0", "text": "row 0", "error": None})
    sink.write_telemetry((0, 1), ['{"t": 1}'])
    sink.write_marker((0, 1))
    fs = fsspec.filesystem("memory")
    root = out.removeprefix("memory://")
    assert fs.glob(f"{root}/__saturate/manifest/ids-*.parquet")
    assert fs.glob(f"{root}/__saturate/telemetry/telemetry-*.jsonl")
    assert ParquetSink(out).existing_ids() == {"r0"}


def test_hf_bucket_flush_uses_single_batch_call(monkeypatch):
    """hf://buckets flushes upload part + manifest in one batch_bucket_files() call using
    in-memory parquet bytes and invalidate the HfFileSystem cache."""
    import huggingface_hub

    from saturate import ParquetSink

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
        sink = ParquetSink(uri, flush_every=2)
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
        assert bucket_id == "owner/buck" and delete is None and len(add) == 3
        (part_bytes, part_key), (man_bytes, man_key), (err_bytes, err_key) = add
        assert part_key.startswith(f"{expected_prefix}part-") and part_key.endswith(".parquet")
        part_name = part_key.rsplit("/", 1)[-1]
        assert man_key == f"{expected_prefix}__saturate/manifest/ids-{part_name}"
        assert err_key.startswith(f"{expected_prefix}__saturate/errors/err-") and err_key.endswith(".jsonl")
        err_name = err_key.rsplit("/", 1)[-1]
        part_table = pq.read_table(pa.BufferReader(part_bytes))
        man_table = pq.read_table(pa.BufferReader(man_bytes))
        assert part_table.column_names == ["id", "text"]
        assert part_table.to_pylist() == [{"id": "r0", "text": "a"}]
        assert man_table.column_names == ["id"]
        assert man_table.to_pylist() == [{"id": "r0"}]
        assert err_bytes == b'{"id":"r1","error":"http 400"}\n'
        assert invalidated == [
            f"{sink.root}/__saturate/manifest/ids-{part_name}",
            f"{sink.root}/__saturate/errors/{err_name}",
        ]
        assert sink.rows_written == 2


def test_hf_bucket_flush_retries_and_cleans_up_on_failure(monkeypatch, caplog):
    """Transient bucket batch errors retry under the same keys; a persistent failure or
    non-Exception interrupt (including during retry backoff) best-effort deletes
    [man_key, part_key] and preserves the buffered rows."""
    import huggingface_hub

    import saturate.sink as sink_mod
    from saturate import ParquetSink

    monkeypatch.setattr(sink_mod.time, "sleep", lambda s: None)

    # 1. Transient errors recover on retry without deleting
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
    sink = ParquetSink("hf://buckets/owner/buck/out", flush_every=1)
    monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])
    sink.append({"id": "r0", "text": "ok", "error": None})
    assert len(attempts) == 3 and attempts[0] == attempts[1] == attempts[2]
    assert deletes == [] and sink.rows_written == 1

    # 2. Persistent error exhausts retries, cleans up (even if cleanup fails), preserves buffer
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
    sink = ParquetSink("hf://buckets/owner/buck/out", flush_every=1)
    monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])
    invalidated: list[str | None] = []
    monkeypatch.setattr(sink.fs, "invalidate_cache", lambda path=None: invalidated.append(path))
    with pytest.raises(OSError, match="partial batch failure"):
        sink.append({"id": "r0", "text": "x", "error": None})
    assert len(attempts) == 4
    part_key, man_key = attempts[0]
    part_name = part_key.rsplit("/", 1)[-1]
    assert deletes == [("owner/buck", [man_key, part_key])]
    assert "cleanup of" in caplog.text and "cleanup 503" in caplog.text
    assert invalidated == [f"{sink.root}/__saturate/manifest/ids-{part_name}"] and sink.rows_written == 0
    assert len(sink._buf) == 1 and sink.buffered_since() is not None

    # 3. Non-Exception interrupt during retry backoff sleep still cleans up immediately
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
    sink = ParquetSink("hf://buckets/owner/buck/out", flush_every=1)
    monkeypatch.setattr(sink.fs, "glob", lambda *a, **k: [])
    with pytest.raises(Interrupted):
        sink.append({"id": "r0", "text": "x", "error": None})
    assert len(attempts) == 1
    assert len(deletes) == 1 and deletes[0][1] == [attempts[0][1], attempts[0][0]]


def test_hf_dataset_flush_uses_single_create_commit(monkeypatch):
    """hf://datasets flushes land part + manifest in one create_commit() call, building fresh
    CommitOperationAdd instances on retry, invalidating cache, and raising on persistent failure."""
    import huggingface_hub
    from huggingface_hub import CommitOperationAdd

    import saturate.sink as sink_mod
    from saturate import ParquetSink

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
    sink = ParquetSink("hf://datasets/owner/ds/data", flush_every=1)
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
    assert len(ops_second) == 2 and all(isinstance(op, CommitOperationAdd) for op in ops_second)
    # fresh CommitOperationAdd objects on retry (huggingface_hub mutates internal upload fields)
    assert ops_first[0] is not ops_second[0] and ops_first[1] is not ops_second[1]
    assert ops_second[0].path_in_repo.startswith("data/part-")
    part_name = ops_second[0].path_in_repo.rsplit("/", 1)[-1]
    assert ops_second[1].path_in_repo == f"data/__saturate/manifest/ids-{part_name}"
    assert pq.read_table(pa.BufferReader(ops_second[0].path_or_fileobj)).to_pylist() == [
        {"id": "r0", "text": "hello"}
    ]
    assert pq.read_table(pa.BufferReader(ops_second[1].path_or_fileobj)).to_pylist() == [{"id": "r0"}]
    assert invalidated == [f"{sink.root}/__saturate/manifest/ids-{part_name}"] and sink.rows_written == 1

    # Persistent failure exhausts retries, invalidates cache (falling back to full clear on error),
    # and leaves buffer intact
    commits.clear()

    class BrokenDatasetApi:
        def create_repo(self, repo, **kw):
            pass

        def create_commit(self, *, repo_id, repo_type, operations, commit_message, **kw):
            commits.append(commit_message)
            raise OSError("503 Service Unavailable")

    monkeypatch.setattr(huggingface_hub, "HfApi", BrokenDatasetApi)
    sink = ParquetSink("hf://datasets/owner/ds/data", flush_every=1)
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

    from saturate import ParquetSink

    class DummyApi:
        def create_repo(self, repo, **kw):
            pass

    monkeypatch.setattr(huggingface_hub, "HfApi", DummyApi)
    rev_sink = ParquetSink("hf://datasets/owner/ds@dev/out", flush_every=1)
    monkeypatch.setattr(rev_sink.fs, "glob", lambda *a, **k: [])
    assert rev_sink._hf_target() is None
    written = []
    monkeypatch.setattr(rev_sink, "_write", lambda path, table: written.append(path))
    monkeypatch.setattr(rev_sink.fs, "makedirs", lambda *a, **k: None)
    rev_sink.append({"id": "r0", "error": None})
    assert len(written) == 2


def test_writer_resets_flush_timer_after_size_triggered_flush(tmp_path):
    """When ParquetSink flushes internally on flush_every, _Writer mirrors its real buffer clock
    so the quiet-buffer timer does not fire early for a row buffered right after that flush."""
    import asyncio
    import time

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    sink = ParquetSink(str(tmp_path), flush_every=2, flush_interval_s=1.0)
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

    from saturate import ParquetSink, read_output
    from saturate.core import Done
    from saturate.sink import drain

    sink = ParquetSink(str(tmp_path), flush_every=1)

    async def results():
        yield Done("e1", {}, {}, "", {})

    stats = asyncio.run(drain(results(), sink))
    assert (stats.rows_processed, stats.rows_failed) == (0, 1)
    assert list(read_output(str(tmp_path))) == []
    fresh = ParquetSink(str(tmp_path))
    assert fresh.existing_ids() == {"e1"}
    assert fresh.existing_ids(retry_errors=True) == set()
    assert fresh.error_only_ids == {"e1"}


def test_parquet_sink_error_only_ids_initialized_before_existing_ids(tmp_path):
    """error_only_ids is always initialized at construction, even with create=False."""
    from saturate import ParquetSink

    sink = ParquetSink(tmp_path / "missing", create=False)
    assert sink.error_only_ids == set()
    assert not (tmp_path / "missing").exists()


def test_parquet_sink_arrow_schema_duck_typing_preserves_metadata(tmp_path):
    """ParquetSink accepts any `.arrow_schema` carrier (ArrowSchemaLike) without importing
    datasets, resolves it once at construction, preserves Arrow metadata on data parts,
    and strips metadata from manifest sidecars."""
    import ast
    import inspect
    from pathlib import Path

    import saturate.sink as sink_mod
    from saturate import ArrowSchemaLike, ParquetSink, pump
    from saturate.sink import as_sink

    # Core sink module must never import datasets (duck-typed only).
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
    # Mutating the carrier after construction cannot change the sink's resolved schema.
    carrier._arrow = pa.schema([("id", pa.string())])
    sink.append({"id": "r1", "img": {"bytes": b"\x89PNG", "path": "a.png"}, "error": None})
    sink.append({"id": "r2", "error": "http 400"})
    assert carrier.calls == 1

    parts = sorted((tmp_path / "out").glob("part-*.parquet"))
    assert len(parts) == 1
    part_schema = pq.read_schema(parts[0])
    assert part_schema.metadata is not None
    assert part_schema.metadata.get(b"huggingface") == meta[b"huggingface"]

    manifests = sorted((tmp_path / "out" / "__saturate" / "manifest").glob("ids-*.parquet"))
    assert len(manifests) == 1
    man_schema = pq.read_schema(manifests[0])
    assert not (man_schema.metadata and b"huggingface" in man_schema.metadata)
    assert dict(read_errors(tmp_path / "out")) == {"r2": "http 400"}

    # Invalid schema carriers raise TypeError before creating the output directory.
    class BadCarrier:
        arrow_schema = "not-a-schema"

    for bad in (123, BadCarrier(), FeaturesCarrier):
        bad_dir = tmp_path / f"bad-{id(bad)}"
        with pytest.raises(TypeError, match=r"\.arrow_schema"):
            ParquetSink(bad_dir, schema=bad)
        assert not bad_dir.exists()


def test_parquet_sink_datasets_features_roundtrip(tmp_path):
    """Real datasets.Features round-trips through ParquetSink with b'huggingface' metadata
    intact so load_dataset decodes Image(), preserves ClassLabel names, and rejects undeclared
    nested fields inside fixed-length datasets.List(..., length=1)."""
    import asyncio
    import io

    datasets = pytest.importorskip("datasets")
    pil_image = pytest.importorskip("PIL.Image")

    from saturate import ParquetSink
    from saturate.core import Done
    from saturate.sink import drain

    features = datasets.Features(
        {
            "id": datasets.Value("string"),
            "img": datasets.Image(),
            "label": datasets.ClassLabel(names=["cat", "dog"]),
        }
    )
    buf = io.BytesIO()
    pil_image.new("RGB", (6, 4), color=(10, 20, 30)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    out = tmp_path / "ds_out"
    sink = ParquetSink(out, flush_every=1, schema=features)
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

    # Fixed-length datasets.List(..., length=1) maps to pa.FixedSizeListType: on PyArrow >= 26
    # mixed good + error runs round-trip cleanly through read_output(), read_errors(), and
    # load_dataset(), while undeclared nested keys are rejected. On PyArrow < 26, ParquetSink
    # rejects declared fixed-size lists at construction before creating the output directory.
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
            ParquetSink(fixed_out, flush_every=10, schema=fixed_features)
        assert not fixed_out.exists()
    else:
        fixed_sink = ParquetSink(fixed_out, flush_every=10, schema=fixed_features)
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
        direct = ParquetSink(tmp_path / "direct_fixed", flush_every=10, schema=fixed_features)
        direct.append({"id": "d", "fixed_items": [{"k": "v", "unexpected": 1}], "error": None})
        with pytest.raises(ValueError, match=r"fixed_items\[\]\.unexpected"):
            direct.flush()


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
    # Pure schema helper handles every Arrow shape including duplicate nested struct names.
    assert outside_declared(
        {"id": "b3dup", "dup_struct": ({"a": 1, "extra": 2}, 0), "error": None}, full_schema
    ) == ["dup_struct.x.extra"]
    assert outside_declared(
        {"id": "b3pair", "dup_struct": [("x", {"a": 1, "extra": 2}), ("x", 0)], "error": None}, full_schema
    ) == ["dup_struct.x.extra"]

    # ParquetSink rejects duplicate nested struct field names upfront before creating output dir.
    dup_out = tmp_path / "dup_out"
    with pytest.raises(ValueError, match="repeated field name"):
        ParquetSink(dup_out, schema=pa.schema([("id", pa.string()), ("dup", dup_nested)]))
    assert not dup_out.exists()

    # Build a version-safe ParquetSink schema covering all supported compound containers.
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
    bad_cases: list[tuple[str, dict[str, Any]]] = [
        (r"nested_tup\.inner\.extra", {"id": "b3", "nested_tup": ({"a": 1, "extra": 2},), "error": None}),
        (r"mapped\[\]\.value\.extra", {"id": "b4", "mapped": {"x": {"k": "b", "extra": 1}}, "error": None}),
        (
            r"mapped\[\]\.value\.extra",
            {"id": "b5", "mapped": [("x", {"k": "b", "extra": 1})], "error": None},
        ),
        (
            r"mapped\[\]\.value\.extra",
            {"id": "b6", "mapped": [{"key": "x", "value": {"k": "b", "extra": 1}}], "error": None},
        ),
        (
            r"mapped\[\]\.extra",
            {"id": "b7", "mapped": [{"key": "x", "value": {"k": "b"}, "extra": 99}], "error": None},
        ),
        (
            r"mapped\[\]\.value\.extra",
            {"id": "b8", "mapped": [[("key", "x"), ("value", {"k": "b", "extra": 1})]], "error": None},
        ),
        (
            r"mapped\[\]\.extra",
            {
                "id": "b9",
                "mapped": [[("key", "x"), ("value", {"k": "b"}), ("extra", 99)]],
                "error": None,
            },
        ),
        (
            r"mapped\[\]\.key",
            {
                "id": "b10",
                "mapped": [[("key", "x"), ("value", {"k": "b"}), ("key", "dup")]],
                "error": None,
            },
        ),
    ]
    if ver >= (25, 0):
        fields.append(("view", pa.list_view(pa.struct([("k", pa.string())]))))
        good_rec["view"] = [{"k": "a"}]
        bad_cases.append((r"view\[\]\.extra", {"id": "b1v", "view": [{"k": "a", "extra": 1}], "error": None}))
    if ver >= (26, 0):
        fields.append(("fixed", pa.list_(pa.struct([("k", pa.string())]), 1)))
        good_rec["fixed"] = [{"k": "a"}]
        bad_cases.extend(
            [
                (r"fixed\[\]\.extra", {"id": "b1", "fixed": [{"k": "a", "extra": 1}], "error": None}),
                (r"fixed\[\]\.extra", {"id": "b2", "fixed": [[("k", "a"), ("extra", 42)]], "error": None}),
                (
                    r"fixed\[\]\.k",
                    {"id": "b2dup", "fixed": [[("k", "first"), ("k", "second")]], "error": None},
                ),
                (r"fixed\[\]\[1\]", {"id": "b2raw", "fixed": [[("k", "first"), "surplus"]], "error": None}),
            ]
        )

    schema = pa.schema(fields)
    sink = ParquetSink(tmp_path / "out", flush_every=10, schema=schema)
    sink.probe(good_rec)
    sink.append(good_rec)
    sink.append({"id": "err", "error": "http 500"})
    sink.flush()
    assert sink.existing_ids(retry_errors=True) == {"ok"}
    got = dict(read_output(tmp_path / "out"))
    assert set(got) == {"ok"}

    for pattern, rec in bad_cases:
        with pytest.raises(ValueError, match=pattern):
            sink.probe(rec)
        direct = ParquetSink(tmp_path / f"direct-{rec['id']}", flush_every=10, schema=schema)
        direct.append(rec)
        with pytest.raises(ValueError, match=pattern):
            direct.flush()


def test_hf_flushes_preserve_part_metadata_and_strip_manifest_metadata(monkeypatch):
    """Both hf://buckets and hf://datasets flushes preserve Arrow schema metadata on data
    parts while stripping schema metadata from ids-*.parquet manifest sidecars."""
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

    bsink = ParquetSink("hf://buckets/owner/buck/out", flush_every=1, schema=Carrier())
    monkeypatch.setattr(bsink.fs, "invalidate_cache", lambda path=None: None)
    bsink.append({"id": "b1", "text": "ok", "error": None})
    (b_part, _), (b_man, _) = bucket_adds
    b_part_meta = pq.read_schema(pa.BufferReader(b_part)).metadata
    b_man_meta = pq.read_schema(pa.BufferReader(b_man)).metadata
    assert b_part_meta is not None and b_part_meta.get(b"huggingface") == meta[b"huggingface"]
    assert not (b_man_meta and b"huggingface" in b_man_meta)

    dsink = ParquetSink("hf://datasets/owner/ds/out", flush_every=1, schema=Carrier())
    monkeypatch.setattr(dsink.fs, "invalidate_cache", lambda path=None: None)
    dsink.append({"id": "d1", "text": "ok", "error": None})
    d_part_op, d_man_op = dataset_ops
    d_part_meta = pq.read_schema(pa.BufferReader(d_part_op.path_or_fileobj)).metadata
    d_man_meta = pq.read_schema(pa.BufferReader(d_man_op.path_or_fileobj)).metadata
    assert d_part_meta is not None and d_part_meta.get(b"huggingface") == meta[b"huggingface"]
    assert not (d_man_meta and b"huggingface" in d_man_meta)


def test_parquet_sink_flush_bytes_validation_and_defaults(tmp_path):
    """flush_bytes defaults to 128 MiB, accepts None or positive ints (including numpy ints),
    and rejects invalid values before creating any output directory."""
    import numpy as np

    from saturate import ParquetSink
    from saturate.sink import DEFAULT_FLUSH_BYTES

    assert DEFAULT_FLUSH_BYTES == 128 * 1024 * 1024
    assert ParquetSink(tmp_path / "default").flush_bytes == DEFAULT_FLUSH_BYTES
    assert ParquetSink(tmp_path / "disabled", flush_bytes=None).flush_bytes is None
    np_sink = ParquetSink(tmp_path / "np", flush_bytes=np.int64(2048))  # ty: ignore[invalid-argument-type]
    assert np_sink.flush_bytes == 2048 and type(np_sink.flush_bytes) is int

    for bad in (0, -1, -100, True, False, 1.5, "128", float("inf"), float("nan")):
        bad_dir = tmp_path / f"bad-{id(bad)}"
        with pytest.raises(ValueError, match="flush_bytes"):
            ParquetSink(bad_dir, flush_bytes=bad)  # ty: ignore[invalid-argument-type]
        assert not bad_dir.exists()


def test_parquet_sink_flush_bytes_two_phase_reset_and_exact_boundary(tmp_path, monkeypatch):
    """flush_bytes triggers at exact `>=` boundary (using Arrow `.nbytes`), resets `_buf_bytes`
    to 0 after flush so later small rows do not spuriously flush (2-phase reset), preserves
    `_buf_bytes` on failed flushes, refreshes weights in O(1) on salvage demotion, reuses
    cached `.nbytes` from `probe()` without re-serializing, and skips sizing when disabled."""
    import saturate.sink as sink_mod
    from saturate import ParquetSink

    rec = {"id": "r0", "blob": b"x" * 1024}
    weight = pa.array([rec]).nbytes
    assert weight > 1024

    # 1. Exact >= boundary (kills `>=` -> `>` mutant).
    exact_dir = tmp_path / "exact"
    exact = ParquetSink(exact_dir, flush_every=100, flush_bytes=weight)
    exact.append(rec)
    assert len(list(exact_dir.glob("part-*.parquet"))) == 1
    assert exact._buf_bytes == 0 and exact._buf_weights == [] and exact.buffered_since() is None

    above_dir = tmp_path / "above"
    above = ParquetSink(above_dir, flush_every=100, flush_bytes=weight + 1)
    above.append(rec)
    assert len(list(above_dir.glob("part-*.parquet"))) == 0
    assert (
        above._buf_bytes == weight and above._buf_weights == [weight] and above.buffered_since() is not None
    )

    # 2. Two-phase flush reset (kills dropped `self._buf_bytes = 0` mutant).
    two_dir = tmp_path / "two_phase"
    sink = ParquetSink(two_dir, flush_every=100, flush_bytes=2000)
    sink.append({"id": "p1-a", "blob": b"a" * 1200, "error": None})
    assert len(list(two_dir.glob("part-*.parquet"))) == 0
    sink.append({"id": "p1-b", "blob": b"b" * 1200, "error": None})
    assert len(list(two_dir.glob("part-*.parquet"))) == 1
    assert sink._buf_bytes == 0 and sink._buf_weights == [] and sink.buffered_since() is None

    # Phase 2: a small row well below flush_bytes must remain buffered, not immediately flush.
    sink.append({"id": "p2-small", "blob": b"c" * 100, "error": None})
    assert len(list(two_dir.glob("part-*.parquet"))) == 1
    assert 0 < sink._buf_bytes < 2000 and sink.buffered_since() is not None
    sink.append({"id": "p2-big", "blob": b"d" * 2000, "error": None})
    assert len(list(two_dir.glob("part-*.parquet"))) == 2
    assert sink._buf_bytes == 0 and sink.existing_ids() == {"p1-a", "p1-b", "p2-small", "p2-big"}

    # 3. Failed flush preserves buffer and byte counter; subsequent flush lands and resets.
    fail_dir = tmp_path / "fail_write"
    flaky = ParquetSink(fail_dir, flush_every=100, flush_bytes=500)
    real_write = flaky._write
    monkeypatch.setattr(flaky, "_write", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        flaky.append({"id": "f1", "blob": b"z" * 600, "error": None})
    assert len(flaky._buf) == 1 and len(flaky._buf_weights) == 1
    assert flaky._buf_bytes == flaky._buf_weights[0] >= 600 and flaky.buffered_since() is not None
    monkeypatch.setattr(flaky, "_write", real_write)
    flaky.flush()
    assert len(flaky._buf) == 0 and flaky._buf_weights == [] and flaky._buf_bytes == 0
    assert flaky.buffered_since() is None and flaky.existing_ids() == {"f1"}

    # 4. Failed write after salvage refreshes _buf_bytes in O(1), and extra rows appended while
    #    _pending is retrying remain aligned through partial commit.
    salv_dir = tmp_path / "fail_after_salvage"
    salv = ParquetSink(salv_dir, flush_every=100, flush_bytes=5000)
    real_salv_write = salv._write
    monkeypatch.setattr(salv, "_write", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    salv.append({"id": "bad", "blob": b"x" * 4000, "bad": object(), "error": None})
    with pytest.raises(OSError, match="disk full"):
        salv.append({"id": "ok", "blob": b"y" * 2000, "error": None})
    # Salvage replaced the 4 KB unconvertible row with a small error row; _buf_bytes dropped < 5000.
    assert salv.rows_demoted == 1 and 2000 < salv._buf_bytes < 5000
    assert len(salv._buf_weights) == len(salv._buf) and sum(salv._buf_weights) == salv._buf_bytes
    assert salv._pending is not None
    # Append a small extra row while _pending is still set (stays buffered because _buf_bytes < 5000).
    salv.append({"id": "extra", "blob": b"z" * 100, "error": None})
    assert len(salv._buf) == 3 and len(salv._buf_weights) == 3 and sum(salv._buf_weights) == salv._buf_bytes
    monkeypatch.setattr(salv, "_write", real_salv_write)
    # Commit _pending alone (simulating partial flush recovery) and verify surviving extra row weight.
    salv._write_pending(salv._pending)
    salv._commit_pending()
    assert len(salv._buf) == 1 and len(salv._buf_weights) == 1
    assert salv._buf_bytes == salv._buf_weights[0] == pa.array([{"id": "extra", "blob": b"z" * 100}]).nbytes
    salv.flush()
    assert salv.existing_ids() == {"bad", "ok", "extra"}
    assert salv.existing_ids(retry_errors=True) == {"ok", "extra"}

    # 5. Hostile raising properties, raising str-subclass IDs, and unhashable metaclasses never
    #    abort append() or interrupt salvage demotion accounting.
    class RaisingNbytes:
        @property
        def nbytes(self):
            raise RuntimeError("nbytes boom")

    class RaisingId(str):
        def isascii(self) -> bool:
            raise RuntimeError("isascii boom")

    class UnhashableMeta(type):
        __hash__ = None

    class WeirdObj(metaclass=UnhashableMeta):
        pass

    hostile_dir = tmp_path / "hostile"
    hostile = ParquetSink(hostile_dir, flush_every=10, flush_bytes=4096)
    for i, obj in enumerate((RaisingNbytes(), WeirdObj())):
        hostile.append({"id": f"h{i}", "val": obj, "error": None})
    hostile.append({"id": RaisingId("h_bad_id"), "val": object(), "error": None})
    hostile.append({"id": "good", "val": "ok", "error": None})
    hostile.flush()
    assert hostile.rows_demoted == 3 and hostile.existing_ids(retry_errors=True) == {"good"}

    # 6. probe() caches exact Arrow .nbytes for append() in BOTH dynamic and declared modes
    #    with zero extra Arrow serialization, clears on failed probe(), and invalidates if the
    #    caller replaces a field between probe() and append().
    dyn_dir = tmp_path / "probe_cache_dyn"
    dyn = ParquetSink(dyn_dir, flush_every=100, flush_bytes=100_000)
    dyn_rec = {"id": "d1", "blob": b"m" * 2048}
    dyn.probe(dyn_rec)
    real_pa_array = pa.array
    monkeypatch.setattr(pa, "array", lambda *a, **k: pytest.fail("append() must reuse probe() cache"))
    dyn.append(dyn_rec)
    monkeypatch.setattr(pa, "array", real_pa_array)
    assert dyn._buf_bytes == pa.array([dyn_rec]).nbytes

    # Failed subsequent probe clears previous cache; mutating a probed record invalidates cache.
    mut_dir = tmp_path / "probe_mut"
    mut_sink = ParquetSink(mut_dir, flush_every=100, flush_bytes=50_000)
    rec_a = {"id": "a", "blob": b"x" * 16}
    mut_sink.probe(rec_a)
    assert mut_sink._probe_cache is not None
    with pytest.raises((TypeError, ValueError)):
        mut_sink.probe({"id": "bad", "blob": object()})
    assert mut_sink._probe_cache is None

    rec_mut = {"id": "m", "blob": b"x" * 16}
    mut_sink.probe(rec_mut)
    rec_mut["blob"] = b"z" * 60_000  # mutated after probe(): must NOT reuse 16-byte cached weight!
    mut_sink.append(rec_mut)
    assert len(list(mut_dir.glob("part-*.parquet"))) == 1 and mut_sink._buf_bytes == 0

    class CountingInt:
        def __init__(self) -> None:
            self.calls = 0

        def __int__(self) -> int:
            self.calls += 1
            return self.calls

    dec_schema = pa.schema([("id", pa.string()), ("blob", pa.binary()), ("n", pa.int64())])
    dec_dir = tmp_path / "probe_cache_dec"
    dec = ParquetSink(dec_dir, flush_every=100, flush_bytes=100_000, schema=dec_schema)
    probe_ci = CountingInt()
    dec_rec = {"id": "c1", "blob": b"n" * 2048, "n": probe_ci}
    expected_dec_nbytes = pa.Table.from_pylist(
        [{"id": "c1", "blob": b"n" * 2048, "n": 1}], schema=dec_schema
    ).nbytes
    dec.probe(dec_rec)
    assert probe_ci.calls == 1
    monkeypatch.setattr(
        sink_mod,
        "_safe_fallback_bytes",
        lambda *a, **k: pytest.fail("probed declared append() must reuse cached .nbytes"),
    )
    dec.append(dec_rec)
    assert probe_ci.calls == 1  # zero extra Arrow conversion during append()!
    assert dec._buf_bytes == expected_dec_nbytes
    monkeypatch.undo()

    # 7. Unprobed declared append() never double-converts stateful __int__ objects and still
    #    charges huge undeclared keys via fallback sizing.
    int_schema = pa.schema([("id", pa.string()), ("n", pa.int64())])
    stateful_dir = tmp_path / "stateful_dec"
    stateful_sink = ParquetSink(stateful_dir, flush_every=10, flush_bytes=100_000, schema=int_schema)
    ci = CountingInt()
    stateful_sink.append({"id": "s1", "n": ci})
    assert ci.calls == 0  # sizing did NOT invoke Arrow conversion during direct append()
    stateful_sink.flush()
    assert ci.calls == 1 and dict(read_output(stateful_dir))["s1"]["n"] == 1

    extra_dir = tmp_path / "declared_extra_weight"
    extra_sink = ParquetSink(extra_dir, flush_every=10, flush_bytes=10_000_000, schema=int_schema)
    extra_sink.append({"id": "e1", "n": 1, "junk": b"j" * 50_000})
    assert extra_sink._buf_bytes >= 50_000

    # 8. flush_bytes=None disables byte flushing and skips sizing completely.
    off_dir = tmp_path / "disabled"
    off = ParquetSink(off_dir, flush_every=10, flush_bytes=None, schema=dec_schema)
    off_ci = CountingInt()
    monkeypatch.setattr(
        sink_mod,
        "_safe_fallback_bytes",
        lambda *a, **k: pytest.fail("_safe_fallback_bytes must not run when flush_bytes is None"),
    )
    off.append({"id": "n1", "blob": b"x" * 50_000, "n": off_ci, "error": None})
    assert off_ci.calls == 0
    assert len(list(off_dir.glob("part-*.parquet"))) == 0 and off._buf_bytes == 0 and off._buf_weights == [0]
    monkeypatch.undo()
    off.flush()
    assert off_ci.calls == 1 and off.existing_ids() == {"n1"}


def test_arrow_nbytes_and_fallback_bytes_sizing(tmp_path):
    """Normal rows use exact Arrow `.nbytes` (UTF-8, blobs, embeddings, numpy, shared DAG
    aliases, Arrow scalars); `_fallback_bytes` handles cycles, shared DAG aliases, Arrow
    scalars/buffers, conservative cap/tail extrapolation, and hostile objects safely."""
    import numpy as np

    from saturate import ParquetSink
    from saturate.sink import _fallback_bytes

    # Normal rows via ParquetSink use exact Arrow .nbytes.
    sink = ParquetSink(tmp_path / "nbytes", flush_every=100, flush_bytes=10**9)
    samples = [
        ("utf8", {"id": "u1", "text": "🚀" * 1000}, 4000, 4100),
        ("emb", {"id": "e1", "embedding": [0.1] * 4096}, 32_768, 33_500),
        ("np", {"id": "n1", "arr": np.zeros(256, dtype=np.float32)}, 1024, 1200),
        ("scalar", {"id": "s1", "b": pa.scalar(b"x" * 5000)}, 5000, 5200),
        ("shared", {"id": "d1", "imgs": [{"bytes": b"x" * 10_000}] * 20}, 200_000, 205_000),
    ]
    for label, row, lo, hi in samples:
        before = sink._buf_bytes
        sink.probe(row)
        sink.append(row)
        delta = sink._buf_bytes - before
        assert lo <= delta <= hi, (label, delta)

    # _fallback_bytes handles cycles without spinning.
    cyc_dict: dict[str, object] = {"id": "r1"}
    cyc_dict["self"] = cyc_dict
    assert 0 < _fallback_bytes(cyc_dict) < 512

    a: dict[str, object] = {}
    b: dict[str, object] = {"a": a}
    a["b"] = b
    assert 0 < _fallback_bytes(a) < 512

    cyc_list: list[object] = []
    cyc_list.append(cyc_list)
    assert 0 < _fallback_bytes({"id": "r1", "loop": cyc_list}) < 512

    # Shared DAG aliases multiply per occurrence (matching Arrow serialization) & diamond DAG is O(depth).
    img = {"bytes": b"x" * 10_000, "path": None}
    assert _fallback_bytes({"id": "a", "imgs": [img] * 200, "bad": object()}) >= 2_000_000
    dag: dict[str, object] = {"leaf": b"x" * 1000}
    for _ in range(20):
        dag = {"l": dag, "r": dag}
    assert _fallback_bytes(dag) >= 1000 * (2**20)

    # Conservative cap & tail extrapolation on wide containers (nontrivial max_nodes=32).
    assert _fallback_bytes({f"k{i}": b"x" * 100 for i in range(1000)}, max_nodes=32) >= 100_000
    assert _fallback_bytes({"items": ["a" * 1024] * 1000}, max_nodes=32) >= 1_000_000
    assert _fallback_bytes({"items": [0] * 1000 + [b"x" * 1_000_000]}, max_nodes=32) >= 1_000_000
    assert (
        _fallback_bytes({"items": [None] * 1000 + [{"bytes": b"x" * 5_000_000}]}, max_nodes=32) >= 5_000_000
    )

    # Arrow scalars & buffers in fallback path.
    assert _fallback_bytes(pa.scalar(b"x" * 5000)) == 5000
    assert _fallback_bytes(pa.scalar("a" * 3000)) == 3000
    assert _fallback_bytes(pa.scalar(None, type=pa.binary())) == 8
    assert _fallback_bytes(pa.py_buffer(b"z" * 4000)) == 4000
    assert _fallback_bytes(pa.scalar([1.0] * 1000)) == 8000
    assert _fallback_bytes(pa.scalar({"img": b"q" * 6000})) >= 6000

    # UTF-8, memoryview (live + released), numpy, and hostile nbytes in fallback path.
    assert _fallback_bytes("🚀" * 1000) == 4000
    assert _fallback_bytes("\ud800") == 3
    mv = memoryview(bytearray(4096))
    assert _fallback_bytes(mv) == 4096
    mv.release()
    assert _fallback_bytes(mv) == 64

    class BadNeg:
        nbytes = -500

    class BadBool:
        nbytes = True

    class BadStr:
        nbytes = "4096"

    class GoodObj:
        nbytes = 4096

    assert _fallback_bytes(BadNeg()) == 64
    assert _fallback_bytes(BadBool()) == 64
    assert _fallback_bytes(BadStr()) == 64
    assert _fallback_bytes(GoodObj()) == 4096
    assert _fallback_bytes(np.zeros(256, dtype=np.float32)) == 1024
    assert _fallback_bytes({"a": 1, "b": 2}, max_nodes=0) > 0

    # Leaves-first on mappings: a wide sibling list never starves a later blob field on unprobed
    # declared append().
    sib_schema = pa.schema([("id", pa.string()), ("vec", pa.list_(pa.float64())), ("blob", pa.binary())])
    sib_dir = tmp_path / "declared_sibling_blob"
    sib_sink = ParquetSink(sib_dir, flush_every=100, flush_bytes=100_000, schema=sib_schema)
    sib_sink.append({"id": "x", "vec": [0.0] * 1024, "blob": b"x" * 1_000_000})
    assert len(list(sib_dir.glob("part-*.parquet"))) == 1 and sib_sink._buf_bytes == 0

    # Completed records sized by _fallback_bytes are freed immediately without needing cyclic GC.
    import gc
    import weakref

    class TrackableDict(dict):
        pass

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        rec_ref_obj = TrackableDict({"id": "g1", "blob": b"q" * 8192})
        ref = weakref.ref(rec_ref_obj)
        assert _fallback_bytes(rec_ref_obj) >= 8192
        del rec_ref_obj
        assert ref() is None
    finally:
        if was_enabled:
            gc.enable()


class _ParquetCrashResumeMachine(RuleBasedStateMachine):
    """Fresh-instance Hypothesis crash/resume/healing state machine for ParquetSink."""

    _runs: ClassVar[int] = 0
    _crashes: ClassVar[int] = 0
    _heals: ClassVar[int] = 0
    _failed_flushes: ClassVar[int] = 0
    _byte_flushes: ClassVar[int] = 0
    _demotions: ClassVar[int] = 0

    def __init__(self) -> None:
        super().__init__()
        type(self)._runs += 1
        self._tmpdir = tempfile.TemporaryDirectory()
        self.out = Path(self._tmpdir.name) / "out"
        self.mode = "dynamic"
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
        self._demoted_seen = 0

    def _make_sink(self, flush_every: int, flush_bytes: int | None) -> ParquetSink:
        from saturate import ParquetSink

        return ParquetSink(
            self.out,
            flush_every=flush_every,
            schema=self.schema_arg,
            flush_bytes=flush_bytes,
            read_workers=1,
        )

    @initialize(
        mode=st.sampled_from(["dynamic", "declared_schema", "declared_carrier", "declared_nonnull"]),
        flush_every=st.sampled_from([3, 5, 1]),
        flush_bytes=st.sampled_from([600, 1200, None]),
    )
    def init_sink(self, mode: str, flush_every: int, flush_bytes: int | None) -> None:
        self.mode = mode
        self.flush_every = flush_every
        self.flush_bytes = flush_bytes
        if mode == "declared_schema":
            self.declared_schema = pa.schema(
                [
                    ("id", pa.string()),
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
        elif mode == "declared_carrier":
            meta = {b"huggingface": b'{"info": {"features": {"score": {"dtype": "float64"}}}}'}
            schema = pa.schema(
                [
                    ("id", pa.string()),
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
        else:
            self.declared_schema = None
            self.schema_arg = None
        self.sink = self._make_sink(flush_every, flush_bytes)

    def _record_demotions(self) -> None:
        assert self.sink is not None
        if self.sink.rows_demoted > self._demoted_seen:
            type(self)._demotions += self.sink.rows_demoted - self._demoted_seen
            self._demoted_seen = self.sink.rows_demoted

    def _commit_buffered(self) -> None:
        self._record_demotions()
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

    @rule(rid=st.sampled_from(["r0", "r1", "r2", "r3", "r4", "r5"]))
    def append_large_blob(self, rid: str) -> None:
        """Valid schema-compatible row exceeding small flush_bytes thresholds."""
        score = 1.0 if self.mode == "declared_nonnull" else None
        self._append_via_probe(rid, {"score": score, "blob": b"B" * 1300})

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

    @precondition(lambda self: self.mode == "dynamic")
    @rule(rid=st.sampled_from(["r0", "r1", "r2", "r3", "r4", "r5"]))
    def append_direct_unconvertible(self, rid: str) -> None:
        """Direct append without probe(): flush salvage must demote only this row."""
        assert self.sink is not None
        written_before = self.sink.rows_written
        self.buffered.append((rid, None))
        self.sink.append({"id": rid, "unconvertible": object(), "error": None})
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
            self._record_demotions()
        assert self.sink.rows_written == rows_before
        assert self.sink.buffered_since() is not None

    @precondition(lambda self: bool(self.durable_err - set(self.durable_ok)))
    @rule()
    def heal_error_row(self) -> None:
        assert self.sink is not None
        rid = sorted(self.durable_err - set(self.durable_ok))[0]
        # Use a schema-compatible payload (float fits declared_nonnull; None fits any dynamic pin).
        score = 1.0 if self.mode == "declared_nonnull" else None
        fields: dict[str, Any] = {"score": score, "blob": b"healed"}
        self._append_via_probe(rid, fields)
        if self.buffered:
            self.sink.flush()
            self._commit_buffered()
        assert rid in self.durable_ok and self.durable_ok[rid]["blob"] == b"healed"
        type(self)._heals += 1

    @rule(
        drop_manifest=st.booleans(),
        corrupt_manifest=st.booleans(),
        plant_orphan=st.booleans(),
        plant_truncated_part=st.booleans(),
        plant_corrupt_error=st.booleans(),
        new_flush_every=st.sampled_from([3, 5, 1]),
        new_flush_bytes=st.sampled_from([600, 1200, None]),
    )
    def crash_and_restart(
        self,
        drop_manifest: bool,
        corrupt_manifest: bool,
        plant_orphan: bool,
        plant_truncated_part: bool,
        plant_corrupt_error: bool,
        new_flush_every: int,
        new_flush_bytes: int | None,
    ) -> None:
        # Unflushed buffered rows are lost on crash.
        type(self)._crashes += 1
        self.buffered.clear()
        self.sink = None

        mdir = self.out / "__saturate" / "manifest"
        if mdir.exists():
            manifests = sorted(mdir.glob("ids-part-*.parquet"))
            if drop_manifest and manifests:
                manifests[0].unlink()
                manifests = manifests[1:]
            if corrupt_manifest and manifests:
                manifests[-1].write_bytes(b"PAR1 truncated")
        if plant_orphan:
            mdir.mkdir(parents=True, exist_ok=True)
            orphan = mdir / "ids-part-9999999999999-999999-deadbeef.parquet"
            pq.write_table(pa.Table.from_pylist([{"id": "orphan-id"}]), orphan)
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
        self._demoted_seen = 0
        self.sink = self._make_sink(new_flush_every, new_flush_bytes)
        all_ids = self.sink.existing_ids(retry_errors=False)
        ok_ids = self.sink.existing_ids(retry_errors=True)
        assert all_ids == set(self.durable_ok) | self.durable_err
        assert ok_ids == set(self.durable_ok)
        assert self.sink.error_only_ids == self.durable_err - set(self.durable_ok)

    @invariant()
    def sink_invariants(self) -> None:
        from saturate import ParquetSink, read_errors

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

        # Fresh read-only observer verifies on-disk durability & healing invariants.
        ro = ParquetSink(self.out, create=False, read_workers=1)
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
            for schema in schemas:
                assert "error" not in schema.names
                assert [p for f in schema for p in _null_typed_paths(f.type, f.name)] == []
                if self.declared_schema is not None:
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
    assert _ParquetCrashResumeMachine._demotions > 0


def test_parquet_schema_guards_reject_unsafe_declared_types_before_creating_dir(tmp_path, monkeypatch):
    """ParquetSink rejects Arrow types that cannot round-trip through Parquet + PyArrow before
    creating any output directory (covering Arrow #35692, #49683, #55682, nested duplicates,
    BaseExtensionType storage unwrapping, and unwritable Arrow types)."""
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

    # Prerelease/dev/malformed version strings must be treated conservatively below their
    # finalized floor (testing real pa.__version__ parsing, not just monkeypatched tuples).
    for ver_str, expected in (
        ("26.0.0", (26, 0)),
        ("26.0.1", (26, 0)),
        ("26.0.1rc1", (26, 0)),  # patch prerelease: 26.0 is already final
        ("1.0rc1", (0, 999)),  # omitted patch means zero
        ("0.0.dev0", (0, 0)),  # no earlier series
        ("26.0.0.post1", (26, 0)),
        ("26.0.0.dev0", (25, 999)),
        ("26.0.0rc1", (25, 999)),
        ("26.1.0.dev0", (26, 0)),
        ("25.0.0.dev0", (24, 999)),
        ("unknown", (0, 0)),
    ):
        monkeypatch.setattr(pa, "__version__", ver_str)
        assert sat_schema.pyarrow_version() == expected

    # PyArrow <26 (incl. 26.0.0.dev0 prerelease) rejects top-level FixedSizeList and FixedShapeTensor.
    monkeypatch.setattr(pa, "__version__", "26.0.0.dev0")
    for name, dtype in (("fsl2", fsl2), ("tensor2", tensor2), ("dict_fsl2", pa.dictionary(pa.int32(), fsl2))):
        out = tmp_path / f"pa25-{name}"
        schema = pa.schema([("id", pa.string()), ("col", dtype)])
        with pytest.raises(ValueError, match="<26"):
            ParquetSink(out, schema=schema)
        assert not out.exists()

    # PyArrow <25 (incl. 25.0.0rc1 prerelease) rejects list_view / large_list_view.
    monkeypatch.setattr(pa, "__version__", "25.0.0rc1")
    for name, dtype in (("lv", pa.list_view(pa.int64())), ("llv", pa.large_list_view(pa.int64()))):
        out = tmp_path / f"pa24-{name}"
        schema = pa.schema([("id", pa.string()), ("col", dtype)])
        with pytest.raises(ValueError, match="<25"):
            ParquetSink(out, schema=schema)
        assert not out.exists()


def test_parquet_schema_guards_inferred_scalars_and_legacy_footer_seed(tmp_path, monkeypatch):
    """Inferred pa.scalar() payloads share the same Parquet read-back guards as declared
    schemas; resuming a legacy part with an unsafe pinned type still allows read-only
    existing_ids() but refuses to write new unreadable parts."""
    import asyncio

    import saturate.schema as sat_schema
    from saturate.pipeline import Done
    from saturate.writer import drain

    async def iter_async(items):
        for item in items:
            yield item

    req_struct_t = pa.struct([pa.field("v", pa.list_(pa.float32(), 2), nullable=False)])
    out_dyn = tmp_path / "dyn"
    sink = ParquetSink(out_dyn, flush_every=10)
    rows = [
        Done("ok", {}, {"val": [1.0, 2.0]}, None, {}),
        Done("bad-fsl0", {}, {"fsl0": pa.scalar([], type=pa.list_(pa.float32(), 0))}, None, {}),
        Done("bad-req", {}, {"req": pa.scalar({"v": [1.0, 2.0]}, type=req_struct_t)}, None, {}),
    ]
    stats = asyncio.run(drain(iter_async(rows), sink))
    assert (stats.rows_processed, stats.rows_failed) == (1, 2)
    assert sink.existing_ids(retry_errors=True) == {"ok"}
    assert list(read_output(out_dyn)) == [("ok", {"val": [1.0, 2.0]})]

    # Direct append without probe() must also demote unsafe inferred scalars cleanly.
    out_direct = tmp_path / "direct"
    direct = ParquetSink(out_direct, flush_every=10)
    direct.append({"id": "ok", "val": 1, "error": None})
    direct.append({"id": "bad", "fsl0": pa.scalar([], type=pa.list_(pa.float32(), 0)), "error": None})
    direct.flush()
    assert direct.existing_ids(retry_errors=True) == {"ok"}
    assert list(read_output(out_direct)) == [("ok", {"val": 1})]

    # On PyArrow <26 (simulated), inferred positive-width FixedSizeList is also demoted.
    out_pa25 = tmp_path / "dyn_pa25"
    monkeypatch.setattr(sat_schema, "pyarrow_version", lambda: (25, 0))
    sink_25 = ParquetSink(out_pa25, flush_every=10)
    sink_25.append({"id": "ok", "x": 7, "error": None})
    sink_25.append({"id": "bad", "vec": pa.scalar([1.0, 2.0], type=pa.list_(pa.float32(), 2)), "error": None})
    sink_25.flush()
    assert sink_25.existing_ids(retry_errors=True) == {"ok"}
    assert list(read_output(out_pa25)) == [("ok", {"x": 7})]

    # Legacy part written on disk with a FixedSizeList column: read-only existing_ids() succeeds
    # under PyArrow <26, while flushing a new part fails explicitly instead of committing corrupt data.
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    legacy_schema = pa.schema(
        [("id", pa.string()), ("error", pa.string()), ("vec", pa.list_(pa.float32(), 2))]
    )
    pq.write_table(
        pa.Table.from_pylist([{"id": "old", "error": None, "vec": [1.0, 2.0]}], schema=legacy_schema),
        legacy_dir / "part-0000000000000-000000-aaaaaaaa.parquet",
    )
    resumed = ParquetSink(legacy_dir, flush_every=10)
    assert resumed.existing_ids(retry_errors=True) == {"old"}
    # An error-only flush writes JSONL only (no Parquet part).
    resumed.append({"id": "new-err", "error": "http 500"})
    resumed.flush()
    assert len(list(legacy_dir.glob("part-*.parquet"))) == 1
    assert resumed.existing_ids() == {"old", "new-err"}
    # Writing a new success row that requires padding the legacy FixedSizeList pin fails explicitly on <26.
    resumed.append({"id": "new-ok", "other": 1, "error": None})
    with pytest.raises(ValueError, match="<26"):
        resumed.flush()
    assert len(list(legacy_dir.glob("part-*.parquet"))) == 1


def test_parquet_same_part_mixed_fixed_size_lists_and_temporal_materialization(tmp_path):
    """Same-flush mixed good + error rows with FixedSizeList work cleanly on PyArrow >=26 (and
    fail fast at construction on <26), with manifest-deleted scan fallback agreeing with
    read_output(). Non-Python-materializable temporal values are caught before writing."""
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
        sink = ParquetSink(out_fsl, flush_every=10, schema=Carrier())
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
        # Removing the manifest sidecar exercises projected part scan fallback too.
        for mf in (out_fsl / "__saturate" / "manifest").glob("ids-*.parquet"):
            mf.unlink()
        assert ParquetSink(out_fsl, create=False).existing_ids(retry_errors=True) == {"good"}

    # Temporal materialization: valid datetime round-trips; out-of-range values fail before write.
    ts_schema = pa.schema([("id", pa.string()), ("ts", pa.timestamp("us"))])
    out_ts = tmp_path / "ts_declared"
    ts_sink = ParquetSink(out_ts, flush_every=10, schema=ts_schema)
    ok_dt = datetime.datetime(2026, 12, 20, 12, 0, 0)
    ts_sink.probe({"id": "ok", "error": None, "ts": ok_dt})
    with pytest.raises(ValueError, match="temporal value"):
        ts_sink.probe({"id": "bad", "error": None, "ts": 10**18})
    ts_sink.append({"id": "ok", "error": None, "ts": ok_dt})
    ts_sink.append({"id": "err", "error": "http 500"})
    ts_sink.flush()
    assert list(read_output(out_ts)) == [("ok", {"ts": ok_dt})]

    out_ts_bad = tmp_path / "ts_declared_bad"
    ts_bad_sink = ParquetSink(out_ts_bad, flush_every=10, schema=ts_schema)
    ts_bad_sink.append({"id": "bad", "error": None, "ts": 10**18})
    with pytest.raises(ValueError, match="temporal value"):
        ts_bad_sink.flush()
    assert list(out_ts_bad.glob("part-*.parquet")) == []

    # Dynamic mode demotes out-of-range temporal scalars without poisoning good rows.
    out_ts_dyn = tmp_path / "ts_dyn"
    ts_dyn = ParquetSink(out_ts_dyn, flush_every=10)
    ts_dyn.append({"id": "ok", "ts": ok_dt, "error": None})
    ts_dyn.append({"id": "bad", "ts": pa.scalar(10**18, type=pa.timestamp("us")), "error": None})
    ts_dyn.flush()
    assert ts_dyn.existing_ids(retry_errors=True) == {"ok"}
    assert list(read_output(out_ts_dyn)) == [("ok", {"ts": ok_dt})]
