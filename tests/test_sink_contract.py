"""Parameterized Sink Contract Suite across ParquetSink, JsonlSink, FileSink, and a minimal 3-method Sink,
plus strict FileSink binary/text/resume/snapshot tests."""

from __future__ import annotations

import asyncio
import pathlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
import pytest
from stub_server import StubServer

import saturate
import saturate.file_sink
import saturate.sink
from saturate import (
    Done,
    FatalTransportError,
    FileSink,
    Fixed,
    JsonlSink,
    ParquetSink,
    RowRejected,
    Sink,
    drain,
    pump,
    read_errors,
    read_output,
    sink_hooks,
)


class MinimalSink:
    """Smallest possible conformant Sink: 3 methods only, zero optional hooks."""

    def __init__(self) -> None:
        self.stored: dict[str, dict[str, Any]] = {}

    def existing_ids(self, retry_errors: bool = False) -> set[str]:
        return set(self.stored)

    def append(self, record: dict[str, Any], /) -> None:
        if record.get("error") is None:
            self.stored[str(record["id"])] = dict(record)

    def flush(self) -> None:
        pass


@dataclass(frozen=True)
class SinkCase:
    name: str
    durable_errors: bool
    make: Callable[[pathlib.Path], Sink]
    read_text_map: Callable[[pathlib.Path, Sink], dict[str, str]]


def _parquet_case(tmp_path: pathlib.Path) -> Sink:
    return ParquetSink(tmp_path / "pq", {"text": str}, flush_every=2)


def _parquet_read(tmp_path: pathlib.Path, _sink: Sink) -> dict[str, str]:
    return {rid: str(row["text"]) for rid, row in read_output(tmp_path / "pq")}


def _jsonl_case(tmp_path: pathlib.Path) -> Sink:
    return JsonlSink(tmp_path / "jsonl", flush_every=2)


def _jsonl_read(tmp_path: pathlib.Path, _sink: Sink) -> dict[str, str]:
    return {rid: str(row["text"]) for rid, row in read_output(tmp_path / "jsonl")}


def _file_case(tmp_path: pathlib.Path) -> Sink:
    return FileSink(tmp_path / "files", ext=".txt", key="text")


def _file_read(tmp_path: pathlib.Path, _sink: Sink) -> dict[str, str]:
    out = tmp_path / "files"
    return {
        p.name.removesuffix(".txt"): p.read_text(encoding="utf-8")
        for p in out.iterdir()
        if p.is_file() and not p.name.startswith(".")
    }


def _minimal_case(tmp_path: pathlib.Path) -> Sink:
    return MinimalSink()


def _minimal_read(tmp_path: pathlib.Path, sink: Sink) -> dict[str, str]:
    assert isinstance(sink, MinimalSink)
    return {rid: str(rec["text"]) for rid, rec in sink.stored.items()}


SINK_CASES = [
    SinkCase("ParquetSink", durable_errors=True, make=_parquet_case, read_text_map=_parquet_read),
    SinkCase("JsonlSink", durable_errors=True, make=_jsonl_case, read_text_map=_jsonl_read),
    SinkCase("FileSink", durable_errors=False, make=_file_case, read_text_map=_file_read),
    SinkCase("MinimalSink", durable_errors=False, make=_minimal_case, read_text_map=_minimal_read),
]


def _to_req(row: dict[str, Any]) -> dict[str, Any]:
    return {"model": "stub", "messages": [{"role": "user", "content": row["id"]}]}


def _parse_text(row: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    return {"text": body["choices"][0]["message"]["content"]}


@pytest.mark.parametrize("case", SINK_CASES, ids=lambda c: c.name)
def test_sink_contract_resume_dedup_and_reserved_columns(case: SinkCase, tmp_path: pathlib.Path):
    """Every conformant Sink gets exact resume, within-run dedup, and reserved id/error protection."""
    sink = case.make(tmp_path)
    first_rows = [{"id": "r1"}, {"id": "r2"}, {"id": "r1"}]  # r1 duplicated within run

    def parse_with_spoofed_reserved(row: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "spoofed",
            "error": "spoofed error",
            "text": body["choices"][0]["message"]["content"],
        }

    with StubServer() as stub:
        stats1 = pump(
            first_rows,
            _to_req,
            parse_with_spoofed_reserved,
            endpoint=stub.endpoint,
            output=sink,
            window=Fixed(2),
            id_key="id",
        )
        assert (stats1.rows_total, stats1.rows_deduped, stats1.rows_processed, stats1.rows_failed) == (
            3,
            1,
            2,
            0,
        )
        assert stub.requests == 2
        assert sink.existing_ids() == {"r1", "r2"}
        assert case.read_text_map(tmp_path, sink) == {"r1": "echo: r1", "r2": "echo: r2"}

        # Rerun with 1 new row: previously stored ids are skipped with zero extra requests.
        stats2 = pump(
            [{"id": "r1"}, {"id": "r2"}, {"id": "r3"}],
            _to_req,
            _parse_text,
            endpoint=stub.endpoint,
            output=sink,
            window=Fixed(2),
            id_key="id",
        )
        assert (stats2.rows_done_prior, stats2.rows_processed, stats2.rows_failed) == (2, 1, 0)
        assert stub.requests == 3
        assert sink.existing_ids() == {"r1", "r2", "r3"}


@pytest.mark.parametrize("case", SINK_CASES, ids=lambda c: c.name)
def test_sink_contract_error_and_retry_semantics(case: SinkCase, tmp_path: pathlib.Path):
    """Durable-error sinks skip prior errors unless retry_errors=True; absence-on-error sinks
    automatically retry prior failures on a plain rerun."""
    sink = case.make(tmp_path)
    rows = [{"id": "ok1"}, {"id": "bad1"}, {"id": "ok2"}]

    with StubServer() as stub:
        stub.status_for = lambda req: 400 if req["messages"][0]["content"] == "bad1" else 200
        s1 = pump(
            rows,
            _to_req,
            _parse_text,
            endpoint=stub.endpoint,
            output=sink,
            window=Fixed(2),
            id_key="id",
        )
        assert (s1.rows_processed, s1.rows_failed) == (2, 1)

        stub.status_for = lambda req: 200
        s2 = pump(
            rows,
            _to_req,
            _parse_text,
            endpoint=stub.endpoint,
            output=sink,
            window=Fixed(2),
            id_key="id",
        )
        if case.durable_errors:
            assert (s2.rows_done_prior, s2.rows_errored_prior, s2.rows_processed) == (3, 1, 0)
            s3 = pump(
                rows,
                _to_req,
                _parse_text,
                endpoint=stub.endpoint,
                output=sink,
                window=Fixed(2),
                id_key="id",
                retry_errors=True,
            )
            assert (s3.rows_done_prior, s3.rows_processed, s3.rows_failed) == (2, 1, 0)
        else:
            assert (s2.rows_done_prior, s2.rows_processed, s2.rows_failed) == (2, 1, 0)

        assert case.read_text_map(tmp_path, sink) == {
            "ok1": "echo: ok1",
            "bad1": "echo: bad1",
            "ok2": "echo: ok2",
        }


@pytest.mark.parametrize("case", SINK_CASES, ids=lambda c: c.name)
def test_sink_contract_latest_write_wins(case: SinkCase, tmp_path: pathlib.Path):
    sink = case.make(tmp_path)
    sink.append({"id": "x", "text": "v1", "error": None})
    sink.flush()
    sink.append({"id": "x", "text": "v2", "error": None})
    sink.flush()
    assert sink.existing_ids() == {"x"}
    assert case.read_text_map(tmp_path, sink) == {"x": "v2"}


def test_sink_hooks_exposes_error_only_ids(tmp_path: pathlib.Path):
    """All optional sink hooks including error_only_ids live in sink_hooks()."""
    minimal = MinimalSink()
    m_hooks = sink_hooks(minimal)
    assert m_hooks.error_only_ids() == set()

    pq_sink = ParquetSink(tmp_path / "pq", {"text": str}, flush_every=1)
    p_hooks = sink_hooks(pq_sink)
    pq_sink.append({"id": "e1", "error": "http 400: bad"})
    pq_sink.existing_ids()
    assert p_hooks.error_only_ids() == {"e1"}


def test_skip_done_tolerates_none_telemetry_setting_on_resume_only_object():
    """skip_done() must not crash when a resume-only object has telemetry_every_ticks=None."""
    from saturate import skip_done

    class ResumeOnly:
        telemetry_every_ticks = None

        def existing_ids(self, retry_errors: bool = False) -> set[str]:
            return {"a"}

    assert list(skip_done([("a", {}), ("b", {})], ResumeOnly())) == [("b", {})]


@pytest.mark.parametrize(
    "fatal_exc", [ValueError("plain value error"), RuntimeError("boom"), OSError("disk")]
)
def test_custom_sink_row_rejected_contract(fatal_exc: Exception):
    """Custom Sink raising RowRejected in append() -> per-row schema error; any other exception
    (including plain ValueError, RuntimeError, OSError) aborts drain()."""
    import asyncio

    from saturate import drain
    from saturate.core import Done

    class RejectingSink(MinimalSink):
        def append(self, record: dict[str, Any], /) -> None:
            if record.get("error") is None:
                if record.get("text") == "bad":
                    raise RowRejected("bad row")
                if record.get("text") == "fatal":
                    raise fatal_exc
            super().append(record)

    async def feed(items: list[Done]):
        for d in items:
            yield d

    sink = RejectingSink()
    stats = asyncio.run(
        drain(feed([Done("1", {}, {"text": "ok"}, None), Done("2", {}, {"text": "bad"}, None)]), sink)
    )
    assert (stats.rows_processed, stats.rows_failed) == (1, 1)
    assert stats.error_counts == {"schema": 1}
    assert sink.existing_ids() == {"1"}

    with pytest.raises(type(fatal_exc), match=str(fatal_exc)):
        asyncio.run(drain(feed([Done("3", {}, {"text": "fatal"}, None)]), sink))


def test_builtin_sinks_row_rejected_leaves_state_unchanged(tmp_path: pathlib.Path):
    """ParquetSink and FileSink raise RowRejected without mutating buffers, counters, or disk."""
    import asyncio

    from saturate import drain
    from saturate.core import Done

    pq_dir = tmp_path / "pq"
    pq_sink = ParquetSink(pq_dir, {"val": int}, flush_every=10)
    with pytest.raises(RowRejected, match="int64"):
        pq_sink.append({"id": "bad", "val": "not-an-int", "error": None})
    assert pq_sink._buf == []
    assert pq_sink._buf_bytes == 0
    assert pq_sink._buf_since is None
    assert pq_sink.rows_written == 0
    assert list(pq_dir.glob("part-*.parquet")) == []

    fs_dir = tmp_path / "fs"
    fs_sink = FileSink(fs_dir, ext=".txt", key="text")
    with pytest.raises(RowRejected, match="FileSink:"):
        fs_sink.append({"id": "../escape", "text": "nope", "error": None})
    assert fs_sink.rows_written == 0
    assert list(fs_dir.iterdir()) == []

    async def feed(items: list[Done]):
        for d in items:
            yield d

    pq_stats = asyncio.run(
        drain(
            feed([Done("ok", {}, {"val": 7}, None), Done("bad", {}, {"val": "oops"}, None)]),
            pq_sink,
        )
    )
    assert (pq_stats.rows_processed, pq_stats.rows_failed) == (1, 1)
    assert pq_stats.error_counts == {"schema": 1}
    assert dict(read_output(pq_dir)) == {"ok": {"val": 7}}
    assert set(dict(read_errors(pq_dir))) == {"bad"}

    fs_stats = asyncio.run(
        drain(
            feed([Done("ok", {}, {"text": "hi"}, None), Done("../bad", {}, {"text": "no"}, None)]),
            fs_sink,
        )
    )
    assert (fs_stats.rows_processed, fs_stats.rows_failed) == (1, 1)
    assert fs_stats.error_counts == {"schema": 1}
    assert fs_sink.existing_ids() == {"ok"}


def test_filesink_module_and_reexport():
    assert saturate.FileSink is saturate.file_sink.FileSink
    assert saturate.sink.FileSink is saturate.file_sink.FileSink


def test_filesink_writes_bytes_and_utf8_verbatim(tmp_path: pathlib.Path):
    """FileSink writes raw bytes (PNG/WAV/MP4/memoryview) and exact UTF-8 (no newline mangling)."""
    raw_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    raw_ba = bytearray(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    raw_mv = memoryview(bytearray(b"0a1b2c3d"))[1::2]  # non-contiguous strided slice -> b"abcd"

    bin_sink = FileSink(tmp_path / "bin", ext=".bin", key="data")
    bin_sink.append({"id": "png", "data": raw_png, "error": None})
    bin_sink.append({"id": "wav", "data": raw_ba, "error": None})
    bin_sink.append({"id": "mv", "data": raw_mv, "error": None})
    assert (tmp_path / "bin" / "png.bin").read_bytes() == raw_png
    assert (tmp_path / "bin" / "wav.bin").read_bytes() == bytes(raw_ba)
    assert (tmp_path / "bin" / "mv.bin").read_bytes() == b"abcd"
    assert bin_sink.existing_ids() == {"png", "wav", "mv"}

    txt_sink = FileSink(tmp_path / "txt", ext=".srt", key="text")
    crlf = "1\r\n00:00:00,000 --> 00:00:01,000\r\ncaf\u00e9\r\n"
    txt_sink.append({"id": "clip1", "text": crlf, "error": None})
    assert (tmp_path / "txt" / "clip1.srt").read_bytes() == crlf.encode("utf-8")


def test_filesink_strictly_rejects_non_str_or_bytes_and_bad_utf8_and_control_ids(tmp_path: pathlib.Path):
    """FileSink never calls str() on arbitrary objects, rejects lone surrogates and control-char IDs."""

    class Rendered:
        def __str__(self) -> str:
            return "# rendered"

    sink = FileSink(tmp_path / "out", ext=".txt", key="text")

    for bad_val in (123, 1.5, True, {"k": "v"}, ["a"], Rendered(), pa.scalar(b"abc"), "\ud800"):
        with pytest.raises(RowRejected, match="FileSink:"):
            sink.append({"id": "badval", "text": bad_val, "error": None})

    for bad_id in ("a\x00b", "a\nb", "a\rb", "a\x7fb", "a\\b", "\ud800x", "a" * 250):
        with pytest.raises(RowRejected, match="FileSink:"):
            sink.append({"id": bad_id, "text": "ok", "error": None})

    # Empty str and empty bytes are valid payloads.
    sink.append({"id": "empty_str", "text": "", "error": None})
    sink.append({"id": "empty_bytes", "text": b"", "error": None})
    assert (tmp_path / "out" / "empty_str.txt").read_bytes() == b""
    assert (tmp_path / "out" / "empty_bytes.txt").read_bytes() == b""
    assert sink.existing_ids() == {"empty_str", "empty_bytes"}


def test_filesink_rejects_invalid_record_without_mutating_state(tmp_path: pathlib.Path):
    """FileSink.append() validates and writes in one pass without caching between calls."""
    sink = FileSink(tmp_path / "out", ext=".txt", key="text")
    sink.append({"id": "err", "error": "http 400: nope"})
    sink.append({"id": "b", "text": "new", "error": None})
    assert sink.existing_ids() == {"b"}
    assert (tmp_path / "out" / "b.txt").read_text(encoding="utf-8") == "new"

    with pytest.raises(RowRejected, match="expected str or bytes"):
        sink.append({"id": "c", "text": 12345, "error": None})
    assert sink.existing_ids() == {"b"}
    assert sink.rows_written == 1


def test_filesink_released_memoryviews_trip_writer_fail_fast(tmp_path: pathlib.Path):
    """Released memoryviews raise RowRejected in FileSink.append() and trip unified fail_fast=32."""
    import asyncio

    from saturate import drain
    from saturate.core import Done

    sink = FileSink(tmp_path / "out", ext=".bin", key="blob")
    mv = memoryview(bytearray(b"abc"))
    mv.release()
    with pytest.raises(RowRejected, match="FileSink:.*memoryview"):
        sink.append({"id": "r0", "blob": mv, "error": None})

    async def feed():
        for i in range(40):
            yield Done(f"r{i}", {}, {"blob": mv}, None)

    with pytest.raises(FatalTransportError, match="the first 32 rows all failed"):
        asyncio.run(drain(feed(), sink, fail_fast=32))
    assert sink.existing_ids() == set()
    assert sink.rows_written == 0


def test_filesink_existing_ids_handles_non_directory_path(tmp_path: pathlib.Path):
    """If outdir is replaced by a regular file, existing_ids() returns empty set cleanly."""
    out = tmp_path / "out"
    sink = FileSink(out)
    out.rmdir()
    out.write_text("not a dir", encoding="utf-8")
    assert sink.existing_ids() == set()


def test_filesink_existing_ids_ignores_dotfiles_dirs_and_glob_metachars(tmp_path: pathlib.Path):
    """existing_ids() uses literal suffix matching and skips dotfiles, temp files, and directories."""
    out = tmp_path / "tmp_ext"
    sink = FileSink(out, ext=".tmp", key="text")
    sink.append({"id": "real", "text": "ok", "error": None})
    # Simulated interrupted temp file, hidden dotfile, directory with matching suffix, bare ext file:
    (out / ".interrupted.abc123.tmp.tmp").write_bytes(b"partial")
    (out / ".hidden.tmp").write_bytes(b"hidden")
    (out / "subdir.tmp").mkdir()
    (out / ".tmp").write_bytes(b"degenerate")
    assert sink.existing_ids() == {"real"}

    # Glob metacharacters in ext are matched literally, not as character classes.
    meta_out = tmp_path / "meta"
    meta_sink = FileSink(meta_out, ext=".a[0]", key="text")
    meta_sink.append({"id": "one", "text": "ok", "error": None})
    (meta_out / "other.a0").write_bytes(b"wrong ext")
    assert meta_sink.existing_ids() == {"one"}


def test_filesink_cleans_up_temp_file_on_write_failure(tmp_path: pathlib.Path, monkeypatch):
    sink = FileSink(tmp_path / "out", ext=".bin", key="data")

    def boom_replace(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(saturate.file_sink.os, "replace", boom_replace)
    with pytest.raises(OSError, match="replace failed"):
        sink.append({"id": "r1", "data": b"payload", "error": None})
    assert list((tmp_path / "out").iterdir()) == []


def test_filesink_rejects_case_and_unicode_alias_collisions_and_allows_exact_overwrite(
    tmp_path: pathlib.Path, monkeypatch
):
    """Exact same-id overwrite succeeds; case/Unicode aliasing (real folding FS + simulated on
    Linux) is rejected in probe()/append() without clobbering existing files."""
    import asyncio

    from saturate import drain
    from saturate.core import Done

    out = tmp_path / "alias"
    sink = FileSink(out, ext=".txt", key="text")
    sink.append({"id": "A", "text": "upper", "error": None})
    # Exact same-id overwrite still works atomically.
    sink.append({"id": "A", "text": "upper-v2", "error": None})
    assert (out / "A.txt").read_bytes() == b"upper-v2"

    # Real filesystem check: on folding FS (APFS/Windows), "a" collides with "A"; on case-sensitive
    # FS (Linux ext4), both "A" and "a" are distinct files and succeed without clobbering.
    if (out / "a.txt").exists():
        with pytest.raises(RowRejected, match="collides with an existing filename"):
            sink.append({"id": "a", "text": "lower", "error": None})
        assert (out / "A.txt").read_bytes() == b"upper-v2"
        assert sink.existing_ids() == {"A"}
    else:
        sink.append({"id": "a", "text": "lower", "error": None})
        assert (out / "A.txt").read_bytes() == b"upper-v2"
        assert (out / "a.txt").read_bytes() == b"lower"
        assert sink.existing_ids() == {"A", "a"}

    # Independent Unicode NFC vs NFD check (covers case-sensitive normalization-folding FS too).
    uni_out = tmp_path / "unicode"
    uni_sink = FileSink(uni_out, ext=".txt", key="text")
    uni_sink.append({"id": "\u00e9", "text": "nfc", "error": None})
    if (uni_out / "e\u0301.txt").exists():
        with pytest.raises(ValueError, match="collides with an existing filename"):
            uni_sink.append({"id": "e\u0301", "text": "nfd", "error": None})
        assert (uni_out / "\u00e9.txt").read_bytes() == b"nfc"

    # Deterministic CI-runnable check (runs on Linux & macOS): "A.txt" is on disk, lexists("a.txt")
    # simulates a folding FS, scandir lacks "a.txt" -> rejected cleanly in probe & drain.
    det_dir = tmp_path / "det"
    det_sink = FileSink(det_dir, ext=".txt", key="text")
    det_sink.append({"id": "A", "text": "upper", "error": None})
    real_lexists = saturate.file_sink.os.path.lexists
    monkeypatch.setattr(
        saturate.file_sink.os.path,
        "lexists",
        lambda p: True if pathlib.Path(p).name == "a.txt" else real_lexists(p),
    )

    async def feed(items: list[Done]):
        for d in items:
            yield d

    stats = asyncio.run(
        drain(
            feed(
                [
                    Done("a", {}, {"text": "clobber"}, None),
                    Done("good", {}, {"text": "kept"}, None),
                ]
            ),
            det_sink,
        )
    )
    assert (stats.rows_processed, stats.rows_failed) == (1, 1)
    assert stats.error_counts == {"schema": 1}
    assert (det_dir / "A.txt").read_bytes() == b"upper"
    assert (det_dir / "good.txt").read_bytes() == b"kept"


def test_pipeline_snapshots_mutable_buffers_before_writer_handoff(tmp_path: pathlib.Path):
    """A parser reusing a scratch bytearray across rows must not corrupt earlier published rows."""
    scratch = bytearray(8)
    sink = FileSink(tmp_path / "out", ext=".bin", key="blob")

    def parse_reusing_scratch(row: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        payload = row["id"].encode("ascii").ljust(8, b"_")[:8]
        scratch[:] = payload
        return {"blob": memoryview(scratch)}

    rows = [{"id": f"r{i:03d}"} for i in range(25)]
    with StubServer() as stub:
        stats = pump(
            rows,
            _to_req,
            parse_reusing_scratch,
            endpoint=stub.endpoint,
            output=sink,
            window=Fixed(4),
            id_key="id",
        )
    assert (stats.rows_processed, stats.rows_failed) == (25, 0)
    for i in range(25):
        rid = f"r{i:03d}"
        expected = rid.encode("ascii").ljust(8, b"_")[:8]
        assert (tmp_path / "out" / f"{rid}.bin").read_bytes() == expected


def test_snapshot_buffers_handles_nested_lists_tuples_dags_and_cycles():
    """Deterministic checks for _snapshot_buffers(): lists, tuples, nested dicts, shared DAGs, cycles."""
    from saturate.pipeline import _snapshot_buffers

    scratch = bytearray(b"orig")
    mv = memoryview(scratch)
    nested: dict[str, Any] = {
        "list": [scratch],
        "list_dict": [{"bytes": mv}],
        "tuple": (scratch, {"inner": mv}),
    }
    snapped = _snapshot_buffers(nested)
    scratch[:] = b"XXXX"
    mv.release()
    assert snapped["list"] == [b"orig"]
    assert snapped["list_dict"] == [{"bytes": b"orig"}]
    assert snapped["tuple"] == (b"orig", {"inner": b"orig"})

    # Zero-copy fast path when no mutable buffers exist.
    plain = {"a": [1, 2], "b": {"c": b"immutable"}}
    assert _snapshot_buffers(plain) is plain

    # Shared 30-level DAG must complete in O(V+E) time, not 2**30 visits.
    node: dict[str, Any] = {"leaf": bytearray(b"z")}
    for _ in range(30):
        node = {"left": node, "right": node}
    dag_snap = _snapshot_buffers(node)
    cur = dag_snap
    for _ in range(30):
        assert cur["left"] is cur["right"]
        cur = cur["left"]
    assert cur["leaf"] == b"z"

    # Self-referencing cycle with a bytearray detaches completely from the original mutable dict.
    cyc_buf = bytearray(b"hi")
    cyc: dict[str, Any] = {"buf": cyc_buf}
    cyc["self"] = cyc
    cyc_snap = _snapshot_buffers(cyc)
    cyc_buf[:] = b"no"
    assert cyc_snap["buf"] == b"hi"
    assert cyc_snap["self"] is cyc_snap
    assert cyc_snap is not cyc

    # Aliased buffer references share one immutable bytes object instead of multiplying RAM.
    shared_buf = bytearray(b"shared")
    aliased = _snapshot_buffers({"refs": [shared_buf] * 500})
    assert len(aliased["refs"]) == 500
    assert aliased["refs"][0] == b"shared"
    assert all(item is aliased["refs"][0] for item in aliased["refs"])

    # Combined cycle + 30-level shared tuple DAG stays O(V+E) and memoizes tuples + buffers.
    tup_leaf = bytearray(b"t")
    t_dag: Any = (tup_leaf,)
    for _ in range(30):
        t_dag = (t_dag, t_dag)
    cyc_dag: dict[str, Any] = {"dag": t_dag, "again": tup_leaf}
    cyc_dag["self"] = cyc_dag
    cd_snap = _snapshot_buffers(cyc_dag)
    tup_leaf[:] = b"X"
    assert cd_snap["self"] is cd_snap
    cur_t = cd_snap["dag"]
    for _ in range(30):
        assert cur_t[0] is cur_t[1]
        cur_t = cur_t[0]
    assert cur_t[0] == b"t"
    assert cur_t[0] is cd_snap["again"]

    # Lazy Mapping yielding ephemeral bytearrays must not suffer Python id() reuse mid-snapshot.
    from collections.abc import Iterator, Mapping

    class LazyBufs(Mapping[str, Any]):
        def __getitem__(self, key: str) -> Any:
            return bytearray(f"val-{key}".encode())

        def __iter__(self) -> Iterator[str]:
            return iter([f"k{i}" for i in range(64)])

        def __len__(self) -> int:
            return 64

    lazy_snap = _snapshot_buffers({"lazy": LazyBufs()})
    assert lazy_snap["lazy"] == {f"k{i}": f"val-k{i}".encode() for i in range(64)}


def test_file_sink_rejects_reserved_keys(tmp_path: pathlib.Path):
    """FileSink refuses reserved protocol keys 'id' and 'error' before creating the directory."""
    for reserved in ("id", "error"):
        out = tmp_path / f"bad-{reserved}"
        with pytest.raises(ValueError, match=f"reserved field {reserved!r}"):
            FileSink(out, ext=".txt", key=reserved)
        assert not out.exists()


def test_arrow_memory_and_cancel_errors_abort_drain_not_durable_schema_error(
    tmp_path: pathlib.Path, monkeypatch
):
    """Arrow resource/cancellation failures (ArrowMemoryError, ArrowCancelled, MemoryError) in
    from_pylist or temporal to_pylist must abort drain() rather than being turned into durable
    'schema' row errors in __saturate/errors/."""
    import datetime as dt

    from saturate.schema import check_temporal_array

    out = tmp_path / "oom_abort"
    sink = ParquetSink(out, {"text": str}, flush_every=10)
    real_from_pylist = pa.Table.from_pylist
    calls = 0

    class _TableProxy:
        @staticmethod
        def from_pylist(mapping, schema=None, metadata=None):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise pa.ArrowMemoryError("oom")
            return real_from_pylist(mapping, schema=schema, metadata=metadata)

        def __getattr__(self, name: str) -> Any:
            return getattr(pa.Table, name)

    class _PaProxy:
        Table = _TableProxy()

        def __getattr__(self, name: str) -> Any:
            return getattr(pa, name)

    monkeypatch.setattr(saturate.sink, "pa", _PaProxy())

    async def rows():
        yield Done("r1", {}, {"text": "ok"}, None)
        yield Done("r2", {}, {"text": "boom"}, None)

    with pytest.raises(pa.ArrowMemoryError, match="oom"):
        asyncio.run(drain(rows(), sink))

    assert dict(read_output(out)) == {"r1": {"text": "ok"}}
    assert list(read_errors(out, unresolved_only=False)) == []

    # check_temporal_array must also re-raise resource/cancellation failures directly.
    class FakeTemporalArray:
        type = pa.timestamp("us")

        def __init__(self, exc: BaseException):
            self._exc = exc

        def to_pylist(self):
            raise self._exc

    for exc in (pa.ArrowMemoryError("oom"), pa.ArrowCancelled("cancelled"), MemoryError("py oom")):
        with pytest.raises(type(exc)):
            check_temporal_array("ts", FakeTemporalArray(exc))

    # Sanity: non-resource temporal error still maps to ValueError.
    with pytest.raises(ValueError, match="temporal value"):
        check_temporal_array("ts", FakeTemporalArray(ValueError("out of range")))
    # And normal temporal values still pass.
    check_temporal_array("ts", pa.array([dt.datetime(2026, 1, 1)], type=pa.timestamp("us")))
