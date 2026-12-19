"""Parameterized Sink Contract Suite across ParquetSink, FileSink, and a minimal 3-method Sink,
plus strict FileSink binary/text/resume/snapshot tests."""

from __future__ import annotations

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
from saturate import FileSink, Fixed, ParquetSink, Sink, pump, read_output, sink_hooks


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
    return ParquetSink(tmp_path / "pq", flush_every=2)


def _parquet_read(tmp_path: pathlib.Path, _sink: Sink) -> dict[str, str]:
    return {rid: str(row["text"]) for rid, row in read_output(tmp_path / "pq")}


def _file_case(tmp_path: pathlib.Path) -> Sink:
    return FileSink(tmp_path / "files", ext=".txt", key="text")


def _file_read(tmp_path: pathlib.Path, _sink: Sink) -> dict[str, str]:
    out = tmp_path / "files"
    return {p.name.removesuffix(".txt"): p.read_text(encoding="utf-8") for p in out.iterdir() if p.is_file()}


def _minimal_case(tmp_path: pathlib.Path) -> Sink:
    return MinimalSink()


def _minimal_read(tmp_path: pathlib.Path, sink: Sink) -> dict[str, str]:
    assert isinstance(sink, MinimalSink)
    return {rid: str(rec["text"]) for rid, rec in sink.stored.items()}


SINK_CASES = [
    SinkCase("ParquetSink", durable_errors=True, make=_parquet_case, read_text_map=_parquet_read),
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
            signal_source="none",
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
            signal_source="none",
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
            signal_source="none",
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
            signal_source="none",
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
                signal_source="none",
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
def test_sink_contract_idempotent_overwrite(case: SinkCase, tmp_path: pathlib.Path):
    sink = case.make(tmp_path)
    sink.append({"id": "x", "text": "v1", "error": None})
    sink.flush()
    sink.append({"id": "x", "text": "v2", "error": None})
    sink.flush()
    assert sink.existing_ids() == {"x"}
    assert case.read_text_map(tmp_path, sink) == {"x": "v2"}


def test_sink_hooks_exposes_rows_demoted_and_error_only_ids(tmp_path: pathlib.Path):
    """All optional sink hooks including rows_demoted and error_only_ids live in sink_hooks()."""
    minimal = MinimalSink()
    m_hooks = sink_hooks(minimal)
    assert m_hooks.rows_demoted() == 0
    assert m_hooks.error_only_ids() == set()

    pq_sink = ParquetSink(tmp_path / "pq", flush_every=1)
    p_hooks = sink_hooks(pq_sink)
    pq_sink.append({"id": "e1", "error": "http 400: bad"})
    pq_sink.existing_ids()
    assert p_hooks.error_only_ids() == {"e1"}
    assert p_hooks.rows_demoted() == 0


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
    sink.probe({"id": "seed", "text": "ok"})  # prevent FIRST_ROWS RuntimeError during rejection checks

    for bad_val in (123, 1.5, True, {"k": "v"}, ["a"], Rendered(), pa.scalar(b"abc"), "\ud800"):
        with pytest.raises(ValueError, match="FileSink:"):
            sink.append({"id": "badval", "text": bad_val, "error": None})

    for bad_id in ("a\x00b", "a\nb", "a\rb", "a\x7fb", "a\\b"):
        with pytest.raises(ValueError, match="not a safe filename"):
            sink.append({"id": bad_id, "text": "ok", "error": None})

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

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(saturate.file_sink.os, "replace", boom)
    with pytest.raises(OSError, match="replace failed"):
        sink.append({"id": "r1", "data": b"payload", "error": None})
    assert list((tmp_path / "out").iterdir()) == []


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
            signal_source="none",
        )
    assert (stats.rows_processed, stats.rows_failed) == (25, 0)
    for i in range(25):
        rid = f"r{i:03d}"
        expected = rid.encode("ascii").ljust(8, b"_")[:8]
        assert (tmp_path / "out" / f"{rid}.bin").read_bytes() == expected
