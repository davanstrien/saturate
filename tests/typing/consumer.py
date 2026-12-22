"""Installed-wheel public API typing smoke check (run under mypy and basedpyright in CI)."""

from collections.abc import Iterable, Iterator
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypedDict, assert_type

from saturate import (
    AdaptiveClient,
    AdaptiveLimiter,
    ArrowSchemaLike,
    Done,
    Engine,
    ErrorSink,
    Failure,
    FileSink,
    JsonlSink,
    ParquetSink,
    Request,
    Response,
    ResponseParser,
    Resumable,
    RowRejected,
    Rows,
    Sink,
    Stats,
    bucket_rows,
    dataset_rows,
    drain,
    existing_ids,
    make_json_request,
    make_multipart_request,
    parquet_rows,
    pump,
    read_errors,
    read_output,
    stream,
    through,
)
from saturate.sink import drain as sink_drain
from saturate.sink import not_a_real_export  # type: ignore[attr-defined]


class InputRow(TypedDict):
    text: str


class ParsedRow(TypedDict):
    answer: str


class FeaturesLike:
    @property
    def arrow_schema(self) -> Any:
        return None


def parse_typed(row: dict[str, Any], body: dict[str, Any]) -> ParsedRow:
    return {"answer": str(row["text"])}


_ = sink_drain
_ = not_a_real_export
_rejected: ValueError = RowRejected("bad row")
out = Path("out")
carrier: ArrowSchemaLike = FeaturesLike()
sink = ParquetSink(out, schema=carrier, create=False, flush_bytes=64 * 1024 * 1024)
_sink_proto: Sink = sink
_err_proto: ErrorSink = sink
_resumable_proto: Resumable = sink
assert_type(sink.success_ids(), set[str])
assert_type(sink.error_ids(), set[str])
assert_type(sink.flush_bytes, int | None)
sink.append("r1", {"text": "hi"})
sink.append_error("r2", "boom")
sink.close()
ParquetSink(out, {"text": str}, create=False, flush_bytes=None)
jsonl_sink = JsonlSink(out, flush_every=100, flush_bytes=64 * 1024 * 1024, create=False)
_jsonl_sink_proto: Sink = jsonl_sink
_jsonl_err_proto: ErrorSink = jsonl_sink
assert_type(jsonl_sink.success_ids(), set[str])
assert_type(jsonl_sink.error_ids(), set[str])
assert_type(jsonl_sink.flush_bytes, int | None)
jsonl_sink.append("r1", {"text": "hi"})
jsonl_sink.append_error("r2", "boom")
jsonl_sink.close()
file_sink = FileSink(Path("files"))
_file_sink_proto: Sink = file_sink
assert_type(file_sink.success_ids(), set[str])
file_sink.append("r1", {"text": "hi"})
JsonlSink(out, create=False, flush_bytes=None)
JsonlSink(out, create=False, flush_bytes="128m")  # type: ignore[arg-type]
iter_rows = Rows.from_iterable([("a", {"text": "hello"})])
assert_type(iter_rows, Rows)
typed_rows: list[InputRow] = [{"text": "hello"}]
stats = pump(
    typed_rows,
    lambda row: {"model": "m", "text": row["text"]},
    parse_typed,
    "url",
    sink,
    headers=MappingProxyType({"Authorization": "Bearer test"}),
    timeouts=MappingProxyType({"connect": Decimal("5"), "write": Fraction(5), "pool": None}),
    backlog=4,
)
jsonl_stats = pump(
    typed_rows,
    lambda row: {"model": "m", "text": row["text"]},
    parse_typed,
    "url",
    jsonl_sink,
)
assert_type(jsonl_stats, Stats)
assert_type(stats, Stats)
assert_type(stats.rows_processed, int)
assert_type(existing_ids(out), set[str])
read_output(out)
assert_type(read_errors(out), Iterator[tuple[str, str]])
assert_type(read_errors(out, unresolved_only=False), Iterator[tuple[str, str]])

pump([], lambda row: row, lambda body: body, "url", out)  # type: ignore[arg-type]
pump([], lambda row: row, lambda body: body, "url", "out")  # type: ignore[arg-type]
pump([], lambda row: row, lambda body: body, "url", sink, backlog="4")  # type: ignore[arg-type]
ParquetSink(out, {"text": str}, create=False, flush_bytes="128m")  # type: ignore[arg-type]
ParquetSink(out, create=False)  # type: ignore[call-arg]
bad_carrier: ArrowSchemaLike = object()  # type: ignore[assignment]

req_j = make_json_request("/chat/completions", {"model": "m"})
req_direct = Request("json", "/chat/completions", json=MappingProxyType({"model": "m"}))
req_b = make_json_request("/audio/speech", {"model": "tts", "input": "hi"}, response="bytes")
req_m = make_multipart_request(
    "/audio/transcriptions", {"model": "m"}, {"file": ("a.wav", b"")}, response="text"
)
req_m_path = make_multipart_request(
    "/audio/transcriptions", {"model": "m"}, {"file": ("a.wav", Path("a.wav"), "audio/wav")}
)
req_m_bare_path = make_multipart_request("/audio/transcriptions", None, {"file": Path("a.wav")})
assert_type(req_j, Request)
assert_type(req_direct, Request)
assert_type(req_direct.json, dict[str, Any] | None)
assert_type(req_b, Request)
assert_type(req_m, Request)
assert_type(req_m_path, Request)
assert_type(req_m_bare_path, Request)
resp_parser = ResponseParser(
    lambda row, resp: {"audio": resp.body, "status": resp.status_code, "ct": resp.headers.get("content-type")}
)
pump([], lambda row: req_b, resp_parser, "url", FileSink(Path("audio"), ext=".wav", key="audio"))
ds_rows = dataset_rows("org/ds", ids=lambda ex: ex["id"])
assert_type(ds_rows, Rows)
_ds_schema = ds_rows.schema_with({"caption": str})
_ds_schema_carrier = ds_rows.schema_with(carrier)
dataset_rows(typed_rows, ids=lambda ex: ex["text"])
dataset_rows("org/ds", decode=False, ids=("column", "index"))
dataset_rows("org/ds", ids=("bad", "x"))  # type: ignore[arg-type]
pq_rows = parquet_rows(Path("data"), columns=["text"], ids=("column", "id"))
assert_type(pq_rows, Rows)
_pq_schema = pq_rows.schema_with({"summary": str})
parquet_rows("data/*.parquet", ids="bad")  # type: ignore[arg-type]


def reorder_iterator(
    rows: Iterator[tuple[str, dict[str, Any]]],
) -> Iterable[tuple[str, dict[str, Any]]]:
    return rows


def reorder_iterable(
    rows: Iterable[tuple[str, dict[str, Any]]],
) -> Iterable[tuple[str, dict[str, Any]]]:
    return reversed(list(rows))


pump([], lambda row: row, lambda body: body, "url", sink, order=reorder_iterator)
pump([], lambda row: row, lambda body: body, "url", sink, order=reorder_iterable)
pump([], lambda row: row, lambda body: body, "url", sink, order=123)  # type: ignore[arg-type]
Engine("model", env={"FOO": "1", "BAR": None})
bad_env: dict[str, int] = {"FOO": 123}
Engine("model", env=bad_env)  # type: ignore[arg-type]
b_rows = bucket_rows("*.png", ids=lambda path: path, skip=frozenset({"a.png"}))
assert_type(b_rows, Rows)
_b_schema = b_rows.schema_with({"ocr": str})
pump([], lambda row: req_j, lambda row, body: body, "url", FileSink(Path("files")))
pump([], lambda row: row, lambda body: body, "url", 42)  # type: ignore[arg-type]
pump([1], lambda row: row, lambda body: body, "url", sink)  # type: ignore[list-item]
stream([(1, 1)])  # type: ignore[list-item]
Request("oops", "/chat/completions", json={})  # type: ignore[arg-type]
Request("json", "/chat/completions", json={}, response="xml")  # type: ignore[arg-type]
ResponseParser(123)  # type: ignore[arg-type]
bucket_rows("*.png", ids="index")  # type: ignore[arg-type]
bucket_rows("*.png", skip="a.png")  # type: ignore[arg-type]
dataset_rows(123)  # type: ignore[call-overload]
dataset_rows("org/ds", ids=lambda a, b: a)  # type: ignore[arg-type, misc]


async def check_async() -> None:
    async with AdaptiveLimiter() as limiter:
        assert_type(limiter, AdaptiveLimiter)
    async with AdaptiveClient(
        "http://localhost:8000",
        headers=MappingProxyType({"X-Test": "1"}),
        timeouts=MappingProxyType({"write": None}),
    ) as client:
        assert_type(client, AdaptiveClient)
        resp, failure = await client.send(req_j)
        assert_type(resp, Response | None)
        assert_type(failure, Failure | None)
        body, err = await client.post(req_j)
        assert_type(body, Any)
        assert_type(err, str | None)
        typed_pairs: list[tuple[str, InputRow]] = [("1", {"text": "hello"})]
        async with through(client, typed_pairs, lambda row: row, parse_typed) as results:
            async for done in results:
                assert_type(done, Done)
        async with through(client, typed_pairs, lambda row: req_b, resp_parser) as results:
            await drain(results, FileSink(Path("audio")), fail_fast=32)
