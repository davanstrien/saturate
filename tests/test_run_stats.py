"""Tests for run-level stats: rows/s, finish_reasons + TRUNCATED hint, error_counts,
usage preservation across parse() failures, and done: formatting."""

from __future__ import annotations

import json

import pyarrow as pa
import pytest
from stub_server import StubServer

import saturate.core
from saturate import Fixed, ParquetSink, Stats, _done_line, pump
from saturate.transport import finish_reasons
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
    assert payload["finish_reasons"] == {}
    assert payload["error_counts"] == {}
    assert Stats(rows_processed=10, elapsed_s=0.0).rows_per_sec == 0.0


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


# --- end-to-end tests against StubServer ------------------------------------------------------


def test_pump_counts_finish_reasons_and_truncation_hint(stub, tmp_path, caplog):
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
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
        }

    stub.latency_s = 0.01
    stub.body_for = body_for
    data = [{"id": f"r{i}", "text": f"row {i}"} for i in range(9)]
    stats = pump(
        data,
        to_request=lambda r: {"model": "m", "messages": [{"role": "user", "content": r["text"]}]},
        parse=lambda r, b: {"out": b["choices"][0]["message"]["content"]},
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, {"out": str}),
        window=Fixed(4),
        id_key="id",
    )

    assert stats.rows_processed == 9
    assert stats.rows_failed == 0
    assert stats.finish_reasons == {"length": 3, "stop": 6}
    assert stats.error_counts == {}
    assert stats.rows_per_sec > 0
    assert any(
        h.startswith("TRUNCATED: 3 completions stopped with finish_reason='length'") for h in stats.hints
    )
    assert "rows/s" in caplog.text
    assert "final window 4" in caplog.text

    written = json.loads((tmp_path / "__saturate" / "completions" / "stats-0.json").read_text())
    assert written["finish_reasons"] == {"length": 3, "stop": 6}
    assert written["error_counts"] == {}
    assert written["rows_per_sec"] == stats.rows_per_sec


def test_pump_without_usage_or_choices_omits_tok_s(stub, tmp_path, caplog):
    stub.body_for = lambda req: {"text": f"transcribed {req['clip']}"}
    data = [{"id": f"c{i}", "clip": i} for i in range(6)]
    stats = pump(
        data,
        to_request=lambda r: {"clip": r["clip"]},
        parse=lambda r, b: {"transcript": b["text"]},
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, {"transcript": str}),
        window=Fixed(3),
        id_key="id",
    )

    assert stats.rows_processed == 6
    assert (stats.prompt_tokens, stats.completion_tokens) == (0, 0)
    assert stats.finish_reasons == {}
    assert not any(h.startswith("TRUNCATED:") for h in stats.hints)
    done_lines = [rec.message for rec in caplog.records if rec.message.startswith("done: ")]
    assert len(done_lines) == 1
    assert "rows/s" in done_lines[0]
    assert "tok/s" not in done_lines[0]


def test_parse_failure_preserves_usage_and_finish_reason(stub, tmp_path):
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
            "usage": {"prompt_tokens": 11, "completion_tokens": 22},
        }

    stub.latency_s = 0.01
    stub.body_for = body_for

    def flaky_parse(row: dict, body: dict):
        # Mutating body["usage"] inside parse must not affect accounting either.
        body["usage"]["prompt_tokens"] = 999999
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
        output=ParquetSink(tmp_path, {"text": str}),
        window=Fixed(4),
        fail_fast=0,
        id_key="id",
    )

    assert (stats.rows_processed, stats.rows_failed) == (3, 2)
    # All 5 rows received a 200 response, so all 5 count toward tokens and finish_reasons.
    assert stats.prompt_tokens == 5 * 11
    assert stats.completion_tokens == 5 * 22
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
            # Declared schema expects int `val`, so a string raises RowRejected in append().
            return {"val": "not-an-int"}
        return {"val": 42}

    schema = pa.schema([("id", pa.string()), ("val", pa.int64())])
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
        output=ParquetSink(tmp_path, schema),
        window=Fixed(4),
        fail_fast=0,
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
        output=ParquetSink(tmp_path, {"text": str}),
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
        output=ParquetSink(tmp_path, {"text": str}),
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
        output=ParquetSink(tmp_path, {"text": str}),
        window=Fixed(1),
        retry_errors=True,
        id_key="id",
    )
    assert (retried.rows_processed, retried.rows_failed) == (1, 1)
    assert retried.error_counts == {"http 400": 1}
    assert sum(retried.error_counts.values()) == retried.rows_failed


def test_input_and_output_tokens_count_in_stats_and_telemetry(stub, tmp_path):
    """Endpoints that report usage as input_tokens/output_tokens (e.g. OpenAI /v1/responses,
    Anthropic /v1/messages, Flide /v1/systemone) populate Stats tokens, tok/s, and controller
    telemetry."""
    stub.latency_s = 0.05
    stub.body_for = lambda req: {
        "answers": {"spam": {"type": "noul", "noul": 0.1}},
        "usage": {"input_tokens": 100, "output_tokens": 8},
    }

    data = [{"id": str(i)} for i in range(8)]
    stats = pump(
        data,
        to_request=lambda r: {"model": "m", "messages": [{"role": "user", "content": r["id"]}]},
        parse=lambda r, b: {"spam": b["answers"]["spam"]["noul"]},
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, {"spam": float}),
        window=Fixed(2),
        id_key="id",
        telemetry="full",
    )

    assert (stats.rows_processed, stats.rows_failed) == (8, 0)
    assert stats.prompt_tokens == 800
    assert stats.completion_tokens == 64
    assert stats.tokens_per_sec > 0
    assert stats.finish_reasons == {}

    files = sorted((tmp_path / "__saturate" / "telemetry").glob("telemetry-*.jsonl"))
    ticks = [json.loads(line) for f in files for line in f.read_text().splitlines() if line]
    assert ticks, "expected at least one telemetry tick"
    assert any(t["tok_s"] > 0 for t in ticks)


@pytest.mark.parametrize("window", [saturate.Auto(), Fixed(2)])
def test_attempt_errors_are_exact_before_first_tick(stub, tmp_path, monkeypatch, window):
    monkeypatch.setattr(saturate.core, "TICK_S", 60)
    stub.status_for = lambda request: request["status"]
    stats = pump(
        [{"status": status} for status in (200, 400, 408, 429, 503)],
        lambda row: row,
        lambda body: {"ok": True},
        stub.endpoint,
        ParquetSink(tmp_path, {"ok": bool}),
        window=window,
        retry_budget_s=0,
    )
    assert stats.limit_mean is None  # no tick
    assert stats.rows_failed == 4
    assert stats.errors_429 == stats.errors_5xx == stats.errors_4xx == stats.errors_timeout == 1
    summary = json.loads((tmp_path / "__saturate/completions/stats-0.json").read_text())
    assert summary == {**json.loads(stats.to_json()), "rank": 0, "world": 1}


def test_empty_run_paused_seconds_is_float(tmp_path):
    pump([], dict, dict, "http://unused", ParquetSink(tmp_path, {"ok": bool}))
    summary = json.loads((tmp_path / "__saturate/completions/stats-0.json").read_text())
    assert isinstance(summary["paused_s"], float) and summary["paused_s"] == 0.0
