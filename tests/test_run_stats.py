"""Tests for run-level stats: rows/s, finish_reasons + TRUNCATED hint, error_counts,
provider-reported usage.cost, usage preservation across parse() failures, and done: formatting."""

from __future__ import annotations

import json
import math

import pyarrow as pa
import pytest
from stub_server import StubServer

import saturate.core
from saturate import Fixed, Stats, _done_line, pump
from saturate.transport import finish_reasons, usage_cost
from saturate.writer import error_class


@pytest.fixture
def stub():
    with StubServer() as server:
        yield server


@pytest.fixture(autouse=True)
def fast_ticks(monkeypatch):
    monkeypatch.setattr(saturate.core, "TICK_S", 0.1)


# --- unit tests: pure helpers -----------------------------------------------------------------


def test_rows_per_sec_and_json_fields():
    stats = Stats(rows_processed=15, elapsed_s=4.0, prompt_tokens=100, completion_tokens=50)
    assert stats.rows_per_sec == 3.75
    payload = json.loads(stats.to_json())
    assert payload["rows_per_sec"] == 3.75
    assert payload["reported_cost"] is None
    assert payload["finish_reasons"] == {}
    assert payload["error_counts"] == {}
    assert Stats(rows_processed=10, elapsed_s=0.0).rows_per_sec == 0.0


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"usage": {"cost": 0.00125}}, 0.00125),
        ({"usage": {"cost": 0}}, 0.0),
        ({"usage": {"cost": 0.0}}, 0.0),
        ({"usage": {"cost": 2}}, 2.0),
        ({"usage": {}}, None),
        ({"usage": {"cost": None}}, None),
        ({"usage": {"cost": True}}, None),
        ({"usage": {"cost": "0.01"}}, None),
        ({"usage": {"cost": -0.5}}, None),
        ({"usage": {"cost": -0.0}}, 0.0),
        ({"usage": {"cost": 10**400}}, None),
        ({"usage": {"cost": math.nan}}, None),
        ({"usage": {"cost": math.inf}}, None),
        ({"usage": None}, None),
        ({}, None),
    ],
)
def test_usage_cost(body, expected):
    got = usage_cost(body)
    assert got == expected
    if expected == 0.0:
        assert got is not None and not math.copysign(1.0, got) < 0


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"choices": [{"finish_reason": "stop"}]}, ("stop",)),
        ({"choices": [{"finish_reason": "stop"}, {"finish_reason": "length"}]}, ("stop", "length")),
        ({"choices": [{"finish_reason": None}, {"finish_reason": ""}, {"finish_reason": 1}]}, ()),
        ({"choices": ["not-a-dict"]}, ()),
        ({"choices": None}, ()),
        ({"text": "whisper transcription"}, ()),
    ],
)
def test_finish_reasons(body, expected):
    assert finish_reasons(body) == expected


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ('http 400: {"error": "bad model"}', "http 400"),
        ("http 429 after retries: slow down", "http 429"),
        ("http 503 after retries: down (first attempt: http 429 after retries: busy)", "http 503"),
        (
            "http 503 after retries: down (first attempt: http 200: response is not a JSON object: <html>)",
            "http 503",
        ),
        ("http 200: response is not a JSON object: <html>", "http 200 (not json)"),
        ("http 302: endpoint redirects — use the final URL", "http 302"),
        ("http ", "http"),
        ("http : unexpected", "http"),
        ("transport: TimeoutError: timed out", "transport: TimeoutError"),
        ("client: ValueError: bad parse", "client: ValueError"),
        ("client: TypeError: parse must return a dict, got str", "client: TypeError"),
        ("parse output not storable: ArrowInvalid", "schema"),
        ("retry budget exhausted", "retry budget exhausted"),
        ("request has 1024 inputs, more than tei admits at once (512): reduce", "engine limit"),
        ("something custom from an embedder", "other"),
    ],
)
def test_error_class(error, expected):
    assert error_class(error) == expected


def test_done_line_formatting():
    with_tokens = Stats(
        rows_processed=60,
        rows_failed=0,
        elapsed_s=10.0,
        prompt_tokens=1000,
        completion_tokens=2000,
        final_limit=16,
    )
    assert _done_line(with_tokens) == "done: 60 ok, 0 failed, 6.0 rows/s, 300.0 tok/s, final window 16"

    no_tokens = Stats(rows_processed=20, rows_failed=1, elapsed_s=4.0, final_limit=8)
    line = _done_line(no_tokens)
    assert line == "done: 20 ok, 1 failed, 5.0 rows/s, final window 8"
    assert "tok/s" not in line
    assert "settled" not in line

    tiny_cost = Stats(rows_processed=1, elapsed_s=1.0, reported_cost=4e-7, final_limit=4)
    assert "reported cost $4.00e-07" in _done_line(tiny_cost)

    small_cost = Stats(rows_processed=10, elapsed_s=2.0, reported_cost=0.00118662, final_limit=4)
    assert "reported cost $0.001187" in _done_line(small_cost)

    larger_cost = Stats(rows_processed=10, elapsed_s=2.0, reported_cost=1.25, final_limit=4)
    assert "reported cost $1.2500" in _done_line(larger_cost)

    zero_cost = Stats(rows_processed=10, elapsed_s=2.0, reported_cost=0.0, final_limit=4)
    assert "reported cost $0.0000" in _done_line(zero_cost)


# --- end-to-end tests against StubServer ------------------------------------------------------


def test_pump_counts_reported_cost_finish_reasons_and_truncation_hint(stub, tmp_path, caplog):
    def body_for(req: dict) -> dict:
        text = req["messages"][0]["content"]
        idx = int(text.split()[-1])
        fr = "length" if idx % 3 == 0 else "stop"
        return {
            "id": f"gen-{idx}",
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": f"ok {idx}"}, "finish_reason": fr}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "cost": 0.0005},
        }

    stub.latency_s = 0.01
    stub.body_for = body_for
    data = [{"id": f"r{i}", "text": f"row {i}"} for i in range(9)]
    stats = pump(
        data,
        to_request=lambda r: {"model": "m", "messages": [{"role": "user", "content": r["text"]}]},
        parse=lambda r, b: {"out": b["choices"][0]["message"]["content"]},
        endpoint=stub.endpoint,
        output=str(tmp_path),
        window=Fixed(4),
        id_key="id",
    )

    assert stats.rows_processed == 9
    assert stats.rows_failed == 0
    assert stats.finish_reasons == {"length": 3, "stop": 6}
    assert stats.reported_cost == pytest.approx(9 * 0.0005)
    assert stats.error_counts == {}
    assert stats.rows_per_sec > 0
    assert any(
        h.startswith("TRUNCATED: 3 completions stopped with finish_reason='length'") for h in stats.hints
    )
    assert "reported cost $0.004500" in caplog.text
    assert "rows/s" in caplog.text
    assert "final window 4" in caplog.text

    written = json.loads((tmp_path / "__saturate" / "completions" / "stats-0.json").read_text())
    assert written["finish_reasons"] == {"length": 3, "stop": 6}
    assert written["reported_cost"] == pytest.approx(0.0045)
    assert written["error_counts"] == {}
    assert written["rows_per_sec"] == stats.rows_per_sec


def test_pump_without_usage_or_choices_omits_tok_s_and_keeps_cost_none(stub, tmp_path, caplog):
    stub.body_for = lambda req: {"text": f"transcribed {req['clip']}"}
    data = [{"id": f"c{i}", "clip": i} for i in range(6)]
    stats = pump(
        data,
        to_request=lambda r: {"clip": r["clip"]},
        parse=lambda r, b: {"transcript": b["text"]},
        endpoint=stub.endpoint,
        output=str(tmp_path),
        window=Fixed(3),
        id_key="id",
    )

    assert stats.rows_processed == 6
    assert (stats.prompt_tokens, stats.completion_tokens) == (0, 0)
    assert stats.reported_cost is None
    assert stats.finish_reasons == {}
    assert not any(h.startswith("TRUNCATED:") for h in stats.hints)
    done_lines = [rec.message for rec in caplog.records if rec.message.startswith("done: ")]
    assert len(done_lines) == 1
    assert "rows/s" in done_lines[0]
    assert "tok/s" not in done_lines[0]
    assert "reported cost" not in done_lines[0]


def test_parse_failure_preserves_usage_cost_and_finish_reason(stub, tmp_path):
    def body_for(req: dict) -> dict:
        idx = int(req["messages"][0]["content"])
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"reply {idx}"},
                    "finish_reason": "length" if idx == 1 else "stop",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 22, "cost": 0.001},
        }

    stub.latency_s = 0.01
    stub.body_for = body_for

    def flaky_parse(row: dict, body: dict):
        # Mutating body["usage"] inside parse must not affect accounting either.
        body["usage"]["prompt_tokens"] = 999999
        body["usage"]["cost"] = 999.0
        if row["id"] == "1":
            raise ValueError("bad json inside content")
        if row["id"] == "2":
            return "not-a-dict"
        return {"text": body["choices"][0]["message"]["content"]}

    data = [{"id": str(i)} for i in range(5)]
    stats = pump(
        data,
        to_request=lambda r: {"model": "m", "messages": [{"role": "user", "content": r["id"]}]},
        parse=flaky_parse,
        endpoint=stub.endpoint,
        output=str(tmp_path),
        window=Fixed(4),
        fail_fast=0,
        id_key="id",
    )

    assert (stats.rows_processed, stats.rows_failed) == (3, 2)
    # All 5 rows received a 200 response, so all 5 count toward tokens, cost, and finish_reasons.
    assert stats.prompt_tokens == 5 * 11
    assert stats.completion_tokens == 5 * 22
    assert stats.reported_cost == pytest.approx(5 * 0.001)
    assert stats.finish_reasons == {"stop": 4, "length": 1}
    assert any(h.startswith("TRUNCATED: 1 completion stopped") for h in stats.hints)
    assert stats.error_counts == {"client: ValueError": 1, "client: TypeError": 1}
    assert sum(stats.error_counts.values()) == stats.rows_failed


def test_error_counts_covers_http_client_probe_and_flush_demotion(stub, tmp_path):
    stub.status_for = lambda req: 400 if req["messages"][0]["content"] == "bad-http" else 200

    def to_request(row: dict) -> dict:
        if row["kind"] == "bad-req":
            raise RuntimeError("cannot encode row")
        return {"model": "m", "messages": [{"role": "user", "content": row["kind"]}]}

    def parse(row: dict, body: dict) -> dict:
        if row["kind"] == "bad-parse":
            raise ValueError("parse boom")
        if row["kind"] == "bad-probe":
            # Declared schema expects int `val`, so a string fails probe().
            return {"val": "not-an-int"}
        return {"val": 42}

    schema = pa.schema([("id", pa.string()), ("error", pa.string()), ("val", pa.int64())])
    data = [
        {"id": "ok-1", "kind": "ok"},
        {"id": "http-1", "kind": "bad-http"},
        {"id": "http-2", "kind": "bad-http"},
        {"id": "req-1", "kind": "bad-req"},
        {"id": "parse-1", "kind": "bad-parse"},
        {"id": "probe-1", "kind": "bad-probe"},
    ]
    stats = pump(
        data,
        to_request=to_request,
        parse=parse,
        endpoint=stub.endpoint,
        output=str(tmp_path),
        window=Fixed(4),
        fail_fast=0,
        schema=schema,
        id_key="id",
    )

    assert (stats.rows_processed, stats.rows_failed) == (1, 5)
    assert stats.error_counts == {
        "http 400": 2,
        "client: RuntimeError": 1,
        "client: ValueError": 1,
        "schema": 1,
    }
    assert sum(stats.error_counts.values()) == stats.rows_failed


def test_error_counts_includes_flush_time_schema_demotion(tmp_path):
    """Rows demoted during sink.flush() (rather than probe()) are counted under 'schema'."""
    import asyncio

    from saturate import Done, ParquetSink, drain

    sink = ParquetSink(str(tmp_path), flush_every=10)

    class NoProbeSink:
        def existing_ids(self, retry_errors: bool = False) -> set[str]:
            return sink.existing_ids(retry_errors=retry_errors)

        def append(self, record: dict, /) -> None:
            sink.append(record)

        def flush(self) -> None:
            sink.flush()

        @property
        def rows_demoted(self) -> int:
            return sink.rows_demoted

    async def rows():
        yield Done("0", {}, {"val": 1}, None)
        yield Done("1", {}, {"val": "conflict"}, None)

    stats = asyncio.run(drain(rows(), NoProbeSink()))

    assert sink.rows_demoted == 1
    assert (stats.rows_processed, stats.rows_failed) == (1, 1)
    assert stats.error_counts == {"schema": 1}
    assert sum(stats.error_counts.values()) == stats.rows_failed


def test_error_counts_across_fail_fast_release_resume_and_retry_errors(stub, tmp_path):
    """Held fail_fast errors count once released; skipped prior errors stay out of error_counts;
    retry_errors=True recounts only errors from the retry run."""
    stub.status_for = lambda req: 400 if req["messages"][0]["content"] in ("0", "1") else 200
    data = [{"id": str(i)} for i in range(4)]

    # fail_fast=3 holds the first two 400s, then releases them once row 2 succeeds.
    first = pump(
        data,
        to_request=lambda r: {"model": "m", "messages": [{"role": "user", "content": r["id"]}]},
        parse=lambda r, b: {"text": b["choices"][0]["message"]["content"]},
        endpoint=stub.endpoint,
        output=str(tmp_path),
        window=Fixed(1),
        fail_fast=3,
        id_key="id",
    )
    assert (first.rows_processed, first.rows_failed) == (2, 2)
    assert first.error_counts == {"http 400": 2}

    # Plain resume skips the 2 prior errors without adding them to this run's error_counts.
    resumed = pump(
        data,
        to_request=lambda r: {"model": "m", "messages": [{"role": "user", "content": r["id"]}]},
        parse=lambda r, b: {"text": b["choices"][0]["message"]["content"]},
        endpoint=stub.endpoint,
        output=str(tmp_path),
        window=Fixed(1),
        id_key="id",
    )
    assert (resumed.rows_done_prior, resumed.rows_errored_prior) == (4, 2)
    assert (resumed.rows_processed, resumed.rows_failed) == (0, 0)
    assert resumed.error_counts == {}

    # retry_errors=True heals row 0 while row 1 still fails.
    stub.status_for = lambda req: 400 if req["messages"][0]["content"] == "1" else 200
    retried = pump(
        data,
        to_request=lambda r: {"model": "m", "messages": [{"role": "user", "content": r["id"]}]},
        parse=lambda r, b: {"text": b["choices"][0]["message"]["content"]},
        endpoint=stub.endpoint,
        output=str(tmp_path),
        window=Fixed(1),
        retry_errors=True,
        id_key="id",
    )
    assert (retried.rows_processed, retried.rows_failed) == (1, 1)
    assert retried.error_counts == {"http 400": 1}
    assert sum(retried.error_counts.values()) == retried.rows_failed
