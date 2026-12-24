"""pump() end to end over real HTTP against the local stub server (tests/stub_server.py):
the full composition — stream -> skip_done -> AdaptiveClient (retry ladder, breaker,
metrics scrape, adaptive window) -> drain -> the storage CONTRACT on disk."""

import asyncio
import itertools
import json
import logging
import os
import threading
import time

import pyarrow.parquet as pq
import pytest
from stub_server import StubServer

import saturate.core
import saturate.transport
from saturate import (
    AdaptiveClient,
    Auto,
    FatalTransportError,
    Fixed,
    ParquetSink,
    RowRejected,
    RowsLostError,
    Stats,
    drain,
    existing_ids,
    pump,
    read_errors,
    read_output,
    through,
)
from saturate.source import content_id
from saturate.telemetry import Tick, tick_record
from saturate.transport import Breaker

TELEMETRY_KEYS = {
    "run_id",
    "ts",
    "t",
    "dt_s",
    "limit",
    "next_limit",
    "inflight",
    "active",
    "breaker_open",
    "bp",
    "ok",
    "failed",
    "retries",
    "input_bound",
    "tok_s",
    "prompt_tok_s",
    "completion_tok_s",
    "controller_metric",
    "reason",
    "phase",
    "ceiling",
    "paused_s",
    "errors_429",
    "errors_5xx",
    "errors_4xx",
    "errors_timeout",
    "latency_s",
    "latency_p90_s",
    "latency_p99_s",
    "oldest_active_s",
    "bound_by",
    "source_s",
    "source_n",
    "prep_s",
    "sink_s",
    "prep_n",
    "prep_workers",
    "loop_lag_s",
    "decisions",
}  # CONTRACT §6
STATS_KEYS = {
    "run_id",
    "saturate_version",
    "rows_total",
    "rows_done_prior",
    "rows_errored_prior",
    "rows_processed",
    "rows_failed",
    "rows_deduped",
    "retries",
    "errors_429",
    "errors_5xx",
    "errors_4xx",
    "errors_timeout",
    "prompt_tokens",
    "completion_tokens",
    "elapsed_s",
    "final_limit",
    "limit_mean",
    "inflight_mean",
    "paused_s",
    "controller",
    "latency_p50_s",
    "latency_p90_s",
    "latency_p99_s",
    "decisions_total",
    "input_bound",
    "breaker_opens",
    "hints",
    "tokens_per_sec",
    "rows_per_sec",
    "cut_reasons",
    "bound_by",
    "finish_reasons",
    "error_counts",
}  # CONTRACT §7


PARSE_SCHEMA = {"text": str, "prompt_tokens": int}


def to_request(row):
    return {"model": "stub", "messages": [{"role": "user", "content": row["text"]}]}


def parse(row, resp):
    return {"text": resp["choices"][0]["message"]["content"], "prompt_tokens": resp["usage"]["prompt_tokens"]}


def rows(n, start=0):
    return [{"text": f"row {i}"} for i in range(start, start + n)]


def read_ticks(out):
    """The run's telemetry: one dict per controller tick (CONTRACT §6)."""
    (telemetry,) = list(out.glob("__saturate/telemetry/telemetry-shard0-*.jsonl"))
    return [json.loads(line) for line in telemetry.read_text().splitlines()]


@pytest.mark.internals
def test_contract_key_sets_match_definitions():
    assert TELEMETRY_KEYS == set(Tick.__annotations__)
    sample = tick_record(0.0, 1, 0, 0, 0, False, 0.0, "hold")
    assert set(sample) == TELEMETRY_KEYS
    assert STATS_KEYS == set(json.loads(Stats().to_json()))


@pytest.fixture
def stub():
    with StubServer() as server:
        yield server


@pytest.fixture(autouse=True)
def fast_ticks(monkeypatch):
    monkeypatch.setattr(saturate.core, "TICK_S", 0.1)  # controller ticks fast enough to matter in <10s


def test_pump_inside_a_running_loop_says_how_to_run_it_there(stub, tmp_path):
    """A notebook cell and an async function already run an event loop. asyncio refuses to
    start pump() there; pump() raises its own message for that, with no row read, and runs in a
    thread as the message says."""
    read: list[int] = []

    def counted(n):
        for i, row in enumerate(rows(n)):
            read.append(i)
            yield row

    async def cell():
        with pytest.raises(RuntimeError, match=r"asyncio\.to_thread\(pump"):
            pump(counted(5), to_request, parse, stub.endpoint, ParquetSink(tmp_path, PARSE_SCHEMA))
        assert read == [] and stub.requests == 0
        return await asyncio.to_thread(
            pump, counted(5), to_request, parse, stub.endpoint, ParquetSink(tmp_path, PARSE_SCHEMA)
        )

    stats = asyncio.run(cell())
    assert (stats.rows_processed, stats.rows_failed) == (5, 0)


def test_pump_happy_path(stub, tmp_path):
    stub.latency_s = 0.02  # long enough for several controller ticks
    stats = pump(
        rows(200),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Auto(initial=4, max_limit=32),
        telemetry="full",
    )

    assert (stats.rows_total, stats.rows_done_prior) == (200, 0)
    assert (stats.rows_processed, stats.rows_failed) == (200, 0)
    assert stub.requests == 200
    assert (stats.prompt_tokens, stats.completion_tokens) == (stub.prompt_tokens, stub.completion_tokens)
    assert stats.prompt_tokens > 0

    parts = sorted(p.name for p in tmp_path.glob("part-*.parquet"))
    assert parts
    assert not (tmp_path / "__saturate" / "manifest").exists()
    assert (tmp_path / "__saturate" / "completions" / "shard-0.done").read_bytes() == b"done"
    written = json.loads((tmp_path / "__saturate" / "completions" / "stats-0.json").read_text())
    assert written["rows_processed"] == 200 and (written["rank"], written["world"]) == (0, 1)
    assert STATS_KEYS <= written.keys()

    out = dict(read_output(str(tmp_path)))
    assert len(out) == 200
    assert out[content_id({"text": "row 7"})] == {"text": "echo: row 7", "prompt_tokens": len("row 7")}

    ticks = read_ticks(tmp_path)
    assert ticks
    assert all(TELEMETRY_KEYS <= t.keys() for t in ticks)  # frozen keys; additive keys allowed
    assert stub.get_paths == [] and stub.probes == 0  # zero startup/metrics GETs or probes sent
    assert stats.final_limit > 4  # blind Auto widened cleanly from initial=4
    assert all(t["dt_s"] > 0 and t["active"] is not None and t["breaker_open"] is False for t in ticks)
    assert all(ticks[i]["next_limit"] == ticks[i + 1]["limit"] for i in range(len(ticks) - 1))
    assert sum(t["source_n"] for t in ticks) > 0


def test_pump_resume_is_exact(stub, tmp_path):
    first = pump(
        rows(100),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(8),
    )
    assert (first.rows_processed, stub.requests) == (100, 100)

    second = pump(
        rows(150),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(8),
    )
    assert second.rows_total == 150
    assert second.rows_done_prior == 100
    assert (second.rows_processed, second.rows_failed) == (50, 0)
    assert stub.requests == 150  # not one durable row was re-paid
    assert len(dict(read_output(str(tmp_path)))) == 150


def test_order_reorders_after_skip_done_with_one_existing_ids_call_and_exact_stats(
    stub, tmp_path, monkeypatch
):
    from saturate.sink import ParquetSink as RealParquetSink

    calls = 0
    real_success_ids = RealParquetSink.success_ids

    def counting_success_ids(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return real_success_ids(self, *args, **kwargs)

    monkeypatch.setattr(RealParquetSink, "success_ids", counting_success_ids)
    dispatched: list[str] = []

    def record_status(request):
        dispatched.append(request["messages"][0]["content"])
        return 200

    stub.status_for = record_status

    def order(pending):
        batch = []
        for item in pending:
            batch.append(item)
            if len(batch) == 4:
                yield from sorted(batch, key=lambda pair: pair[1]["text"], reverse=True)
                batch.clear()
        yield from sorted(batch, key=lambda pair: pair[1]["text"], reverse=True)

    stats = pump(
        rows(10),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(1),
        order=order,
    )

    expected = []
    for start in range(0, 10, 4):
        expected.extend(sorted((f"row {i}" for i in range(start, min(start + 4, 10))), reverse=True))
    assert dispatched == expected
    assert calls == 1
    assert (stats.rows_total, stats.rows_done_prior, stats.rows_deduped) == (10, 0, 0)
    assert (stats.rows_processed, stats.rows_failed) == (10, 0)


def test_order_is_not_given_already_done_rows_on_resume(stub, tmp_path):
    first = pump(
        rows(5),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(2),
    )
    assert first.rows_processed == 5
    seen: list[str] = []

    def order(pending):
        for item in pending:
            seen.append(item[1]["text"])
            yield item

    second = pump(
        rows(10),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(2),
        order=order,
    )
    assert seen == [f"row {i}" for i in range(5, 10)]
    assert (second.rows_total, second.rows_done_prior, second.rows_processed) == (10, 5, 5)
    assert stub.requests == 10


def test_order_dropping_a_row_raises_rows_lost_and_writes_no_marker(stub, tmp_path):
    def drop_one(pending):
        items = list(pending)
        yield from items[:-1]

    with pytest.raises(RowsLostError, match="ended without yielding every pending row"):
        pump(
            rows(5),
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, PARSE_SCHEMA),
            window=Fixed(2),
            order=drop_one,
        )
    assert not (tmp_path / "__saturate" / "completions" / "shard-0.done").exists()
    assert stub.requests == 4


def test_order_truncating_with_islice_raises_rows_lost_and_writes_no_marker(stub, tmp_path):
    with pytest.raises(RowsLostError, match="ended without yielding every pending row"):
        pump(
            rows(5),
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, PARSE_SCHEMA),
            window=Fixed(2),
            order=lambda pending: itertools.islice(pending, 2),
        )
    assert not (tmp_path / "__saturate" / "completions" / "shard-0.done").exists()


def test_order_returning_nothing_with_pending_rows_raises_rows_lost_and_writes_no_marker(stub, tmp_path):
    with pytest.raises(RowsLostError, match="ended without yielding every pending row"):
        pump(
            rows(5),
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, PARSE_SCHEMA),
            window=Fixed(2),
            order=lambda pending: [],
        )
    assert not (tmp_path / "__saturate" / "completions" / "shard-0.done").exists()
    assert stub.requests == 0


def test_order_returning_nothing_with_no_pending_rows_completes_cleanly(stub, tmp_path):
    empty = pump(
        rows(0),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path / "empty", PARSE_SCHEMA),
        window=Fixed(2),
        order=lambda pending: [],
    )
    assert (empty.rows_total, empty.rows_processed, empty.rows_failed) == (0, 0, 0)
    assert (tmp_path / "empty" / "__saturate" / "completions" / "shard-0.done").exists()

    out = tmp_path / "resumed"
    pump(
        rows(5),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(out, PARSE_SCHEMA),
        window=Fixed(2),
    )
    resumed = pump(
        rows(5),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(out, PARSE_SCHEMA),
        window=Fixed(2),
        order=lambda pending: [],
    )
    assert (resumed.rows_total, resumed.rows_done_prior, resumed.rows_processed) == (5, 5, 0)
    assert stub.requests == 5


def test_order_duplicating_an_id_raises_value_error_before_dispatch_and_writes_no_marker(stub, tmp_path):
    dispatched: list[str] = []

    def record_status(request):
        dispatched.append(request["messages"][0]["content"])
        return 200

    stub.status_for = record_status

    def duplicate(pending):
        first, _ = list(pending)
        yield first
        yield first

    with pytest.raises(ValueError, match="unexpected or duplicate id"):
        pump(
            rows(2),
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, PARSE_SCHEMA),
            window=Fixed(1),
            order=duplicate,
        )
    assert dispatched in ([], ["row 0"])
    assert not (tmp_path / "__saturate" / "completions" / "shard-0.done").exists()


def test_order_fabricating_an_id_raises_value_error_before_dispatch_and_writes_no_marker(stub, tmp_path):
    def fabricate(pending):
        list(pending)
        yield ("FAKE", {"text": "x"})

    with pytest.raises(ValueError, match="unexpected or duplicate id"):
        pump(
            rows(5),
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, PARSE_SCHEMA),
            window=Fixed(2),
            order=fabricate,
        )
    assert stub.requests == 0
    assert not (tmp_path / "__saturate" / "completions" / "shard-0.done").exists()


def test_order_substituting_row_payload_raises_value_error_and_writes_no_marker(stub, tmp_path):
    def swap_payloads(pending):
        (id_a, _row_a), (id_b, row_b) = list(pending)
        yield (id_a, row_b)
        yield (id_b, row_b)

    with pytest.raises(ValueError, match="substituted the row payload"):
        pump(
            rows(2),
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, PARSE_SCHEMA),
            window=Fixed(2),
            order=swap_payloads,
        )
    assert stub.requests == 0
    assert not (tmp_path / "__saturate" / "completions" / "shard-0.done").exists()


def test_order_swallowing_source_exception_still_fails_without_writing_marker(stub, tmp_path):
    def failing_rows():
        yield {"id": "a", "text": "row 0"}
        raise ValueError("source blew up")

    def swallow_source_error(pending):
        try:
            yield from pending
        except ValueError:
            return

    with pytest.raises(ValueError, match="source blew up"):
        pump(
            failing_rows(),
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, PARSE_SCHEMA),
            window=Fixed(2),
            id_key="id",
            order=swallow_source_error,
        )
    assert not (tmp_path / "__saturate" / "completions" / "shard-0.done").exists()


def test_order_runs_eager_transforms_on_the_reader_thread(stub, tmp_path):
    loop_thread = threading.get_ident()
    source_threads: list[int] = []
    order_threads: list[int] = []

    def tracked_rows():
        for row in rows(5):
            source_threads.append(threading.get_ident())
            yield row

    def eager_order(pending):
        order_threads.append(threading.get_ident())
        first = next(pending)
        order_threads.append(threading.get_ident())

        def rest():
            for item in pending:
                order_threads.append(threading.get_ident())
                yield item

        return itertools.chain([first], rest())

    stats = pump(
        tracked_rows(),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(2),
        order=eager_order,
    )
    assert stats.rows_processed == 5
    assert len(source_threads) == 5
    (reader_thread,) = set(source_threads)
    assert reader_thread != loop_thread
    assert set(order_threads) == {reader_thread}


def test_non_callable_order_raises_before_creating_output(tmp_path):
    out = tmp_path / "never-created"
    with pytest.raises(ValueError, match="order to be callable or None"):
        pump(
            rows(1),
            to_request,
            parse,
            endpoint="http://127.0.0.1:9",
            output=ParquetSink(out, PARSE_SCHEMA, create=False),
            order=123,  # ty: ignore[invalid-argument-type]
        )
    assert not out.exists()


def test_error_rows_and_heal(stub, tmp_path):
    def poison_is_400(request):
        return 400 if "poison" in request["messages"][0]["content"] else 200

    stub.status_for = poison_is_400
    data = rows(30)
    for i in (3, 11, 12, 20, 29):
        data[i]["text"] = f"poison {i}"
    poisoned = {content_id(r) for r in data if "poison" in r["text"]}
    healthy = {content_id(r) for r in data} - poisoned

    stats = pump(
        data,
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(4),
    )
    assert (stats.rows_processed, stats.rows_failed) == (25, 5)
    assert existing_ids(str(tmp_path)) == poisoned | healthy  # errors are durable...
    assert existing_ids(str(tmp_path), retry_errors=True) == healthy  # ...and healable
    for p in tmp_path.glob("part-*.parquet"):
        assert "error" not in pq.read_schema(p).names
    errors = dict(read_errors(str(tmp_path)))
    assert set(errors) == poisoned and all(e.startswith("http 400") for e in errors.values())
    assert set(dict(read_output(str(tmp_path)))) == healthy

    stub.status_for = lambda request: 200
    healed = pump(
        data,
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(4),
        retry_errors=True,
    )
    assert healed.rows_done_prior == 25
    assert (healed.rows_processed, healed.rows_failed) == (5, 0)
    assert stub.requests == 35
    out = dict(read_output(str(tmp_path)))
    assert set(out) == poisoned | healthy  # the reader rule: error IS NULL wins
    assert all(out[i]["text"].startswith("echo: poison") for i in poisoned)


def test_agent_mode_detects_standard_and_harness_env_vars(monkeypatch):
    for var in saturate.AGENT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    assert not saturate.agent_mode()

    monkeypatch.setenv("AI_AGENT", "   ")
    assert not saturate.agent_mode()
    for falsy in ("0", "false", "FALSE", "no", "off", " Off "):
        monkeypatch.setenv("AGENT", falsy)
        assert not saturate.agent_mode(), falsy
    monkeypatch.delenv("AI_AGENT", raising=False)
    monkeypatch.delenv("AGENT", raising=False)

    for var in saturate.AGENT_ENV_VARS:
        monkeypatch.setenv(var, "1")
        assert saturate.agent_mode(), var
        monkeypatch.delenv(var, raising=False)
    assert not saturate.agent_mode()


def test_agent_mode_stdout_is_one_json_line(stub, tmp_path, monkeypatch, capsys, caplog):
    for var in saturate.AGENT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AI_AGENT", "1")
    stats = pump(
        rows(5),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(2),
    )

    out, _ = capsys.readouterr()
    assert out.endswith("\n") and out.count("\n") == 1
    line = json.loads(out)
    assert STATS_KEYS <= line.keys()
    assert line["rows_processed"] == stats.rows_processed == 5
    assert "done:" in caplog.text
    assert "re-run the same command to resume" in caplog.text
    assert "Resume matches by id alone" in caplog.text
    assert not any(h.startswith("RETRY-ERRORS") for h in stats.hints)


def test_agent_reports_unresolved_errors_until_healed(stub, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_AGENT", "1")
    monkeypatch.setattr(logging.getLogger(), "handlers", [])  # default [pump] logging to stderr
    stub.status_for = lambda req: 200 if req["messages"][0]["content"] == "row 0" else 400

    def run(n, failed, prior, counts, retry=False, fail_fast=32):
        stats = pump(
            rows(n),
            to_request,
            parse,
            stub.endpoint,
            ParquetSink(tmp_path, PARSE_SCHEMA),
            retry_errors=retry,
            fail_fast=fail_fast,
        )
        out, err = capsys.readouterr()
        assert out == stats.to_json() + "\n"
        line = json.loads(out)
        assert STATS_KEYS <= line.keys()
        assert (line["rows_failed"], line["rows_errored_prior"]) == (failed, prior)
        assert "Resume matches by id alone" in err
        assert "new output directory if the prompt, model or input contract changes" in err
        hints = [h for h in line["hints"] if h.startswith("RETRY-ERRORS:")]
        if not (failed or prior):
            assert not hints and "unresolved" not in err
            assert "re-run the same command to resume" in err
            return
        (hint,) = hints
        assert hint.startswith(f"RETRY-ERRORS: {counts}.")
        assert "run finished with unresolved errors" in err
        assert "re-run the same command to resume" not in err
        for text in (
            "__saturate/errors/",
            "plain re-run skips",
            "read_errors(output)",
            "fix the cause",
            "retry_errors=True",
        ):
            assert text in hint and text in err

    run(2, 1, 0, "1 row failed this run (http 400: 1)")
    run(2, 0, 1, "1 row skipped with only prior errors")
    run(4, 2, 1, "2 rows failed this run (http 400: 2); 1 row skipped with only prior errors", fail_fast=0)
    run(4, 3, 0, "3 rows failed this run (http 400: 3)", retry=True)
    stub.status_for = lambda req: 200
    run(4, 0, 0, None, retry=True)


def test_custom_sink_retry_hint_does_not_assume_parquet(stub, monkeypatch, caplog):
    class CustomSink:
        def __init__(self) -> None:
            self._errors: set[str] = {"row 0"}

        def success_ids(self) -> set[str]:
            return set()

        def error_ids(self) -> set[str]:
            return set(self._errors)

        def append(self, id: str, row: dict, /) -> None:
            raise AssertionError("expected failure only")

        def append_error(self, id: str, error: str, /) -> None:
            assert error
            self._errors.add(id)

        def flush(self) -> None:
            pass

    monkeypatch.setenv("AI_AGENT", "1")
    stats = pump(rows(2), to_request, bad_parse, stub.endpoint, CustomSink(), id_key="text", fail_fast=0)
    (hint,) = [h for h in stats.hints if h.startswith("RETRY-ERRORS:")]
    assert "1 row failed this run (client: KeyError: 1)" in hint and "1 row skipped" in hint
    assert "how your sink handles errors and retries" in hint
    assert "how your sink handles errors and retries" in caplog.text
    assert "recorded as error rows" not in caplog.text


def test_breaker_aborts_run_when_server_dies(stub, tmp_path, monkeypatch):
    stub.status_for = lambda request: 503

    class QuickBreaker(Breaker):
        def __init__(self):
            # threshold=2: a row's own second failure trips the circuit, so no row can burn
            # through its retry ladder and land as a durable error before the breaker gives up
            super().__init__(threshold=2, probe_interval=0.1, max_open_s=1.0)

    monkeypatch.setattr(saturate.core, "Breaker", QuickBreaker)
    with pytest.raises(FatalTransportError, match="not coming back"):
        pump(
            rows(50),
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, PARSE_SCHEMA),
            window=Fixed(4),
        )

    assert stub.probes == 0 and stub.requests >= 3  # real recovery trials ran; zero synthetic probes
    assert existing_ids(str(tmp_path)) == set()  # nothing durable: every row is re-admitted next run
    assert not list(tmp_path.glob("part-*.parquet"))
    assert not os.path.exists(tmp_path / "__saturate" / "completions" / "shard-0.done")


@pytest.fixture
def quick_breaker(monkeypatch):
    """threshold=2 trips the circuit on a row's own second failure; half-open trials retry fast;
    the retry ladder's backoff is kept short so the test's cost stays small."""

    class QuickBreaker(Breaker):
        def __init__(self):
            super().__init__(threshold=2, probe_interval=0.05, max_open_s=1.5)

    monkeypatch.setattr(saturate.core, "Breaker", QuickBreaker)
    monkeypatch.setattr(saturate.transport, "BACKOFF_BASE_S", 0.05)


def down_then_up(n):
    """status_for: 503 for the first n POSTs, 200 after."""
    calls = 0

    def status(request):
        nonlocal calls
        calls += 1
        return 503 if calls <= n else 200

    return status


def test_breaker_recovers_non_chat_route_with_real_requests(stub, tmp_path, quick_breaker):
    """A non-chat workload whose server 503s for a while: half-open recovery sends real caller
    requests to /embeddings with zero synthetic chat probes, and recovers every row."""
    seen_bodies: list[dict] = []
    inner = down_then_up(6)

    def status(request):
        seen_bodies.append(request)
        return inner(request)

    stub.status_for = status
    stats = pump(
        rows(12),
        lambda r: {"model": "stub", "input": [r["text"]]},
        lambda r, resp: {"dim": len(resp["data"][0]["embedding"])},
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, {"dim": int}),
        window=Fixed(4),
        route="/embeddings",
    )

    assert stats.breaker_opens >= 1
    assert stub.probes == 0  # zero synthetic chat probes
    assert all("messages" not in b and isinstance(b.get("input"), list) for b in seen_bodies)
    assert (stats.rows_processed, stats.rows_failed) == (12, 0)  # the run recovered


def test_breaker_recovers_long_generations_without_double_sending(stub, tmp_path, quick_breaker):
    """A real recovery trial that completes a slower generation closes the circuit AND returns
    its real response directly — never artificially cut off or double-sent."""
    stub.latency_s = 0.2
    stub.status_for = down_then_up(4)
    long_request = lambda r: {**to_request(r), "max_tokens": 4096}  # noqa: E731
    stats = pump(
        rows(6),
        long_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(4),
    )

    assert stats.breaker_opens >= 1
    assert stub.probes == 0
    assert (stats.rows_processed, stats.rows_failed) == (6, 0)
    assert stub.requests == 4 + 6  # 4 initial 503s + 6 real successes; trial response not resent


def test_poison_4xx_trial_closes_circuit_and_poison_500_rotates_to_healthy_rows(
    stub, tmp_path, quick_breaker, monkeypatch
):
    """When a poison-422 row is elected as a recovery trial, the 422 proves the server is alive
    and closes the circuit; when poison-500 rows trip the breaker alongside healthy rows in the
    window, FIFO trial rotation reaches a healthy row, closes the circuit, and lands every row."""
    # 1. Poison-422 trial closes an open circuit while landing only the 422 row as an error.
    out1 = tmp_path / "p422"
    outage_left = [2]

    def status_422(request):
        msg = str(request.get("messages"))
        if "poison" in msg:
            return 422
        if outage_left[0] > 0:
            outage_left[0] -= 1
            return 503
        return 200

    stub.status_for = status_422
    data1 = [{"text": "ok 0"}, {"text": "ok 1"}, {"text": "poison 2"}, {"text": "ok 3"}]
    stats1 = pump(
        data1,
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(out1, PARSE_SCHEMA),
        window=Fixed(4),
        fail_fast=0,
    )
    assert stats1.breaker_opens >= 1 and stub.probes == 0
    assert (stats1.rows_processed, stats1.rows_failed) == (3, 1)

    # 2. Poison-500 rows trip the breaker; subsequent healthy rows trial recovery, close it, and succeed.
    out2 = tmp_path / "p500"
    monkeypatch.setattr(saturate.transport, "RETRY_ACTIVE", False)
    stub.status_for = lambda request: 500 if "poison" in str(request.get("messages")) else 200
    data2 = [{"text": "poison 0"}, {"text": "poison 1"}, {"text": "ok 2"}, {"text": "ok 3"}, {"text": "ok 4"}]
    stats2 = pump(
        data2,
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(out2, PARSE_SCHEMA),
        window=Fixed(2),
        fail_fast=0,
    )
    assert stats2.breaker_opens == 1 and stub.probes == 0
    assert (stats2.rows_processed, stats2.rows_failed) == (3, 2)
    assert len(existing_ids(str(out2))) == 5 and len(existing_ids(str(out2), retry_errors=True)) == 3


def test_a_slow_parse_reads_loop_bound(stub, tmp_path):
    """parse blocks the event loop like on-loop to_request does; the window looks full, but
    the tick arrives late by the blocked time and says `loop` — with a hint."""
    stub.latency_s = 0.02

    def slow_parse(row, resp):
        time.sleep(0.04)
        return parse(row, resp)

    # no scrape: a blocked parse that lands inside the scrape's await counts as scrape time, not
    # loop lag — negligible against a real 2 s tick, but it made this 0.1 s-tick test flaky
    stats = pump(
        rows(60),
        to_request,
        slow_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path / "slow", PARSE_SCHEMA),
        window=Fixed(6),
    )
    assert stats.rows_processed == 60
    assert stats.bound_by.get("loop", 0) > sum(stats.bound_by.values()) / 2, stats.bound_by
    assert any(h.startswith("LOOP-BOUND: the event loop was blocked") for h in stats.hints), stats.hints
    assert not stats.input_bound  # the window was full: not starved

    # the control runs ~10 ticks, so one tick delayed by a busy scheduler stays a minority
    stats = pump(
        rows(300),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path / "fast", PARSE_SCHEMA),
        window=Fixed(6),
    )
    assert stats.bound_by.get("loop", 0) < sum(stats.bound_by.values()) / 2, stats.bound_by
    assert not any(h.startswith("LOOP-BOUND") for h in stats.hints), stats.hints
    assert stats.bound_by, stats.bound_by  # the control run did tick


@pytest.mark.parametrize("workers", [0, 2])
def test_prepared_bodies_are_bounded_independently_of_the_feeder(stub, tmp_path, workers):
    """With Fixed(2), at most max(2*workers, 4) built bodies wait for a slot plus 2 in flight:
    6 to_request calls can have completed before the first response — on the loop (0) and in
    threads (2) alike, while the feeder runs 2*2+8 = 12 rows ahead."""
    stub.latency_s = 0.15
    prepared = 0
    at_first_response = []

    def counting_to_request(row):
        nonlocal prepared
        prepared += 1
        return to_request(row)

    def first_parse(row, resp):
        if not at_first_response:
            at_first_response.append(prepared)
        return parse(row, resp)

    stats = pump(
        rows(24),
        counting_to_request,
        first_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(2),
        prepare_workers=workers,
    )
    assert stats.rows_processed == 24
    assert at_first_response[0] <= 6, at_first_response


def slow_to_request(row):
    time.sleep(0.05)  # image decode + encode stands in: real work that releases the GIL
    return to_request(row)


class CountingOverlap:
    """Wraps a to_request; records peak concurrency and threads; `overlap` waits for two at once.
    A timed-out barrier marks the wrapper failed so later calls return without waiting again."""

    def __init__(self, fn, overlap: threading.Event | None = None, timeout: float = 0.5):
        self.fn, self.overlap, self.timeout = fn, overlap, timeout
        self.running = self.peak = 0
        self.threads: set[int] = set()
        self.failed = False
        self._lock = threading.Lock()

    def __call__(self, row):
        overlap = self.overlap
        with self._lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
            self.threads.add(threading.get_ident())
            if self.running >= 2 and overlap is not None:
                overlap.set()
            wait = overlap is not None and not self.failed
        if overlap is not None and wait and not overlap.wait(self.timeout):
            with self._lock:
                self.failed = True
        try:
            return self.fn(row)
        finally:
            with self._lock:
                self.running -= 1


@pytest.mark.internals
def test_prepare_stage_offloads_to_request_and_the_verdict_names_it(stub, tmp_path, monkeypatch):
    """to_request at 50 ms/row on the loop serialises the pump: the endpoint idles and the
    ticks say `prep`. prepare_workers=4 runs it ahead in threads, the window fills and the
    ticks stop blaming prep. Threads are proved by a barrier (two calls run at once) and by
    thread identity (off the loop with workers, on the loop without): no clock margin."""
    stub.latency_s = 0.2
    loop_thread = threading.get_ident()
    overlap = threading.Event()
    peak_calls, call_threads = {}, {}
    for workers in (0, 4):
        prepare = CountingOverlap(slow_to_request, overlap if workers else None)

        # on the loop a tick must span many 50 ms calls; threaded, the run is short: tick often
        # enough that a startup `prep` tick is a small share (no flaky PREP-BOUND verdict)
        monkeypatch.setattr(saturate.core, "TICK_S", 0.25 if workers == 0 else 0.05)
        out = tmp_path / f"w{workers}"
        stats = pump(
            rows(60),
            prepare,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(out, PARSE_SCHEMA),
            window=Fixed(14),
            prepare_workers=workers,
            telemetry="full",
        )
        peak_calls[workers], call_threads[workers] = prepare.peak, prepare.threads
        assert (stats.rows_processed, stats.rows_failed) == (60, 0)
        ticks = read_ticks(out)
        prep_ticks = sum(t["bound_by"] == "prep" for t in ticks)
        assert sum(t["prep_s"] for t in ticks) >= 60 * 0.05 * 0.8  # the measurement itself (tail excluded)
        assert all(t["prep_workers"] == workers for t in ticks)
        if workers == 0:
            assert prep_ticks > len(ticks) / 2, [t["bound_by"] for t in ticks]
            assert stats.bound_by.get("prep", 0) == prep_ticks
            assert stats.input_bound == any(t["input_bound"] for t in ticks)  # CONTRACT §7
            assert any(h.startswith("PREP-BOUND: to_request took") for h in stats.hints), stats.hints
        else:
            assert prep_ticks <= len(ticks) / 2, [t["bound_by"] for t in ticks]
            assert not any(h.startswith("PREP-BOUND") for h in stats.hints), stats.hints
    assert peak_calls[0] == 1 and peak_calls[4] >= 2, peak_calls
    assert overlap.is_set()  # the barrier saw two calls running at once
    assert call_threads[0] == {loop_thread}
    assert call_threads[4] and loop_thread not in call_threads[4]


def test_window_ramps_and_endpoint_sees_concurrency(stub, tmp_path):
    stub.latency_s = 0.1
    stats = pump(
        rows(300),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA, flush_every=50),
        window=Auto(initial=4, max_limit=64),
    )
    assert (stats.rows_processed, stats.rows_failed) == (300, 0)
    assert stub.peak_inflight > 4  # the window widened and the endpoint actually saw it
    assert stats.final_limit > 4


def bad_parse(row, resp):
    return {"text": resp["choices"][0]["text"]}  # a completions-API key on a chat response


def test_a_run_where_every_row_fails_stops_early_and_stores_nothing(stub, tmp_path):
    """A parse bug (or a wrong model name, a bad token) fails every row. The run stops early
    and stores nothing, so it does not pay for every row and a fixed re-run does them all."""
    out = str(tmp_path)
    with pytest.raises(FatalTransportError, match=r"first 32 rows all failed.*KeyError"):
        pump(
            rows(300),
            to_request,
            bad_parse,
            endpoint=stub.endpoint,
            output=ParquetSink(out, PARSE_SCHEMA),
            window=Fixed(4),
        )
    assert stub.requests < 300  # stopped early, not a full paid run
    assert existing_ids(out) == set()  # nothing stored...
    stats = pump(
        rows(300),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(out, PARSE_SCHEMA),
        window=Fixed(8),
    )
    assert (stats.rows_done_prior, stats.rows_processed) == (0, 300)  # ...so the fixed re-run does it all


def test_an_endpoint_wide_4xx_stops_early(stub, tmp_path):
    stub.status_for = lambda request: 404  # "the model does not exist"
    with pytest.raises(FatalTransportError, match="http 404"):
        pump(
            rows(300),
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, PARSE_SCHEMA),
            window=Fixed(4),
        )
    assert existing_ids(str(tmp_path)) == set()


def test_failures_after_a_success_are_ordinary_error_rows(stub, tmp_path):
    """Only an all-failing start is a config error: once a row succeeds, held errors land."""
    stub.status_for = lambda request: 200 if request["messages"][0]["content"] == "row 0" else 400
    stats = pump(
        rows(100),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(1),
    )
    assert (stats.rows_processed, stats.rows_failed) == (1, 99)


def test_fail_fast_zero_restores_storing_every_failure(stub, tmp_path, monkeypatch, capsys, caplog):
    for var in saturate.AGENT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    stats = pump(
        rows(100),
        to_request,
        bad_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(4),
        fail_fast=0,
    )
    assert capsys.readouterr().out == ""
    assert (stats.rows_processed, stats.rows_failed) == (0, 100)
    (hint,) = [h for h in stats.hints if h.startswith("RETRY-ERRORS: 100 rows failed this run")]
    assert "retry_errors=True" in hint and f"advisor: {hint}" in caplog.text


def test_non_agent_mixed_failures_log_advisor_and_keep_stdout_empty(
    stub, tmp_path, monkeypatch, capsys, caplog
):
    for var in saturate.AGENT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    stub.status_for = lambda req: 200 if req["messages"][0]["content"] == "row 0" else 400
    pump(rows(2), to_request, parse, stub.endpoint, ParquetSink(tmp_path, PARSE_SCHEMA), window=Fixed(2))
    caplog.clear()
    stats = pump(
        rows(4),
        to_request,
        parse,
        stub.endpoint,
        ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(2),
        fail_fast=0,
    )
    assert capsys.readouterr().out == ""
    assert (stats.rows_failed, stats.rows_errored_prior) == (2, 1)
    (hint,) = [h for h in stats.hints if h.startswith("RETRY-ERRORS:")]
    assert hint.startswith(
        "RETRY-ERRORS: 2 rows failed this run (http 400: 2); 1 row skipped with only prior errors."
    )
    assert f"advisor: {hint}" in caplog.text
    assert "Hint:" not in caplog.text


def test_resume_says_how_many_skipped_rows_are_errors(stub, tmp_path):
    """Error-only rows are skipped on resume by design; the run says so and names
    retry_errors instead of reporting a silent 0 ok, 0 failed."""
    stub.status_for = lambda request: 400 if request["messages"][0]["content"] in {"row 3", "row 7"} else 200
    out = str(tmp_path)
    pump(
        rows(20),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(out, PARSE_SCHEMA),
        window=Fixed(2),
    )
    stub.status_for = lambda request: 200
    stats = pump(
        rows(20),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(out, PARSE_SCHEMA),
        window=Fixed(2),
    )
    assert (stats.rows_done_prior, stats.rows_errored_prior, stats.rows_processed) == (20, 2, 0)
    assert any(h.startswith("RETRY-ERRORS: 2 rows") and "retry_errors=True" in h for h in stats.hints)
    stats = pump(
        rows(20),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(out, PARSE_SCHEMA),
        window=Fixed(2),
        retry_errors=True,
    )
    assert (stats.rows_errored_prior, stats.rows_processed) == (0, 2)
    assert not any(h.startswith("RETRY-ERRORS") for h in stats.hints)


def test_a_parse_with_a_defaulted_second_parameter_takes_the_response(stub, tmp_path):
    """`lambda body, model="m": ...` has two parameters but one required: it is parse(resp).
    Calling it as parse(row, body) would fail every row with KeyError 'choices'."""

    def one_arg(body, model="m"):
        return {"text": body["choices"][0]["message"]["content"], "model": model}

    stats = pump(
        rows(10),
        to_request,
        one_arg,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, {"text": str, "model": str}),
        window=Fixed(2),
    )
    assert (stats.rows_processed, stats.rows_failed) == (10, 0)


def test_retry_errors_over_rows_that_still_fail_completes(stub, tmp_path):
    """A retry run's input is mostly rows that failed before; some fail for good (a corrupt
    image). The run must finish and re-store their errors, not stop on fail_fast."""
    out = str(tmp_path)
    pump(
        rows(50),
        to_request,
        bad_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(out, PARSE_SCHEMA),
        window=Fixed(4),
        fail_fast=0,
    )
    stats = pump(
        rows(50),
        to_request,
        bad_parse,
        endpoint=stub.endpoint,
        output=ParquetSink(out, PARSE_SCHEMA),
        window=Fixed(4),
        retry_errors=True,
    )
    assert (stats.rows_processed, stats.rows_failed) == (0, 50)


def test_retries_are_counted_per_attempt_in_stats_and_telemetry(stub, tmp_path, monkeypatch):
    """Backpressure counts a failing row once; retries count every re-send, so a run dominated
    by retries is visible. Every 3rd row returns 503 twice, then succeeds."""
    monkeypatch.setattr(saturate.transport, "BACKOFF_BASE_S", 0.0)  # retry at once
    failures_left = {f"row {i}": 2 for i in range(0, 30, 3)}

    def flaky(request):
        text = request["messages"][0]["content"]
        if failures_left.get(text, 0) > 0:
            failures_left[text] -= 1
            return 503
        return 200

    stub.status_for = flaky
    stats = pump(
        rows(30),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(4),
    )
    assert (stats.rows_processed, stats.rows_failed) == (30, 0)
    assert stats.retries == 20  # 10 rows x 2 re-sends


def test_duplicate_rows_are_named_in_the_log(stub, tmp_path, caplog):
    """Identical rows share the default content-hash id, so a synth run repeating a prompt N
    times gets one sample. The log names the duplicate count; it is not only in the JSON stats."""
    stats = pump(
        [{"text": "same"}] * 5,
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(2),
    )
    assert (stats.rows_processed, stats.rows_deduped) == (1, 4)
    assert "dedup: 4 rows had the id of an earlier row" in caplog.text


def test_rows_with_raw_bytes_get_content_ids_and_identical_files_dedupe(stub, tmp_path):
    """A row carrying raw bytes (an audio file as read) needs no id option: the bytes hash by
    content. Two copies of the same file are one row; a re-run finds every row done."""
    # 3 distinct files, each twice, all with the same text: only the bytes tell them apart
    rows = [{"text": "transcribe", "audio": f"wav-{i % 3}".encode()} for i in range(6)]

    def text_only(row: dict) -> dict:
        return to_request({"text": row["text"]})

    def run():
        return pump(
            rows,
            text_only,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path, PARSE_SCHEMA),
            window=Fixed(2),
        )

    first = run()
    assert (first.rows_processed, first.rows_deduped, first.rows_failed) == (3, 3, 0)
    assert len(dict(read_output(str(tmp_path)))) == 3
    again = run()
    assert (again.rows_done_prior, again.rows_processed) == (6, 0)  # every input row: its id is done


# --- fan-out: shard= selects input (CONTRACT §2) ---------------------------------------------


def test_shard_processes_only_its_own_rows(stub, tmp_path):
    """Each shard processes a disjoint slice, and the slices together cover the input exactly
    once (#19). A shard that only labelled its output and processed every row would make an
    8-Job fan-out pay for the whole input 8 times."""
    per_shard = []
    for rank in range(3):  # one output per shard, so a resume cannot hide an overlap
        stats = pump(
            rows(60),
            to_request,
            parse,
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path / str(rank), PARSE_SCHEMA),
            window=Fixed(4),
            shard=(rank, 3),
        )
        per_shard.append(existing_ids(str(tmp_path / str(rank))))
        assert stats.rows_total == stats.rows_processed == len(per_shard[-1])
    assert stub.requests == 60  # no row paid twice
    assert len(set.union(*per_shard)) == 60 and sum(len(ids) for ids in per_shard) == 60
    from saturate import shard_of

    for rank, ids in enumerate(per_shard):
        assert ids and {shard_of(i, 3) for i in ids} == {rank}


def test_invalid_shard_raises(tmp_path):
    sink = ParquetSink(tmp_path, PARSE_SCHEMA, create=False)
    for bad in [(4, 4), (-1, 2), (0, 0)]:
        with pytest.raises(ValueError, match="shard"):
            pump(rows(1), to_request, parse, endpoint="http://127.0.0.1:9", output=sink, shard=bad)


def test_input_split_by_shard_select_runs_every_row_of_the_shard(stub, tmp_path):
    """Input split with shard_select (the shard_of rule) and pump(shard=) select the same rows:
    pump's own selection keeps every one of them."""
    from saturate import shard_select, stream

    mine = list(shard_select(stream(rows(40)), 1, 4))
    stats = pump(
        iter(mine),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(4),
        shard=(1, 4),
    )
    assert mine and stats.rows_processed == len(mine)
    assert (tmp_path / "__saturate" / "completions" / "shard-1.done").exists()


def test_auto_widens_on_requests_slower_than_max_samples_ticks(stub, tmp_path, monkeypatch):
    """End-to-end over HTTP: when staggered requests take much longer than MAX_SAMPLES ticks
    (mean latency ~0.88 s at initial=6 vs 16 * 0.02 s = 0.32 s, so ~2–3 completions land in
    any 16-tick slice, well under 6), Auto still accumulates a window of completions and widens
    past initial."""
    monkeypatch.setattr(saturate.core, "TICK_S", 0.02)
    # Staggered latencies prevent a synchronised wave of 6 completions inside one 16-tick slice
    delays = (0.50, 0.65, 0.80, 0.95, 1.10, 1.25)

    def staggered(body: dict) -> float:
        idx = int(body["messages"][0]["content"].split()[-1])
        return delays[idx % len(delays)]

    stub.latency_for = staggered
    stats = pump(
        rows(24),
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Auto(initial=6, max_limit=16, seed=0),
        telemetry="full",
    )
    assert (stats.rows_processed, stats.rows_failed) == (24, 0)
    ticks = read_ticks(tmp_path)
    assert any(t["reason"] == "trial:up" for t in ticks), [t["reason"] for t in ticks]
    assert max(t["limit"] for t in ticks) > 6


def test_backlog_bounds_inflight_plus_writer_and_scales_read_ahead(stub):
    """pump(backlog=4) bounds combined in-flight + queued-at-writer rows even when window > backlog,
    scales _Reader's read-ahead down to <= backlog, and releases permits immediately after writer
    acceptance or rejection."""
    in_writer = threading.Event()
    release_writer = threading.Event()
    source_read = 0

    def counting_rows():
        nonlocal source_read
        for i in range(20):
            source_read += 1
            yield {"id": f"r{i}", "text": f"row {i}"}

    class BlockingSink:
        def __init__(self) -> None:
            self.records: list[tuple[str, dict | str]] = []
            self._blocked_once = False

        def success_ids(self) -> set[str]:
            return set()

        def error_ids(self) -> set[str]:
            return set()

        def append(self, id: str, row: dict, /) -> None:
            if not self._blocked_once:
                self._blocked_once = True
                in_writer.set()
                assert release_writer.wait(5.0)
            if id == "r5":
                raise RowRejected("bad row 5")
            self.records.append((id, row))

        def append_error(self, id: str, error: str, /) -> None:
            self.records.append((id, error))

        def flush(self) -> None:
            pass

    sink = BlockingSink()
    result: list[Stats] = []
    err: list[BaseException] = []

    def run_pump() -> None:
        try:
            result.append(
                pump(
                    counting_rows(),
                    to_request,
                    parse,
                    endpoint=stub.endpoint,
                    output=sink,
                    window=Fixed(16),
                    backlog=4,
                    id_key="id",
                    fail_fast=0,
                )
            )
        except BaseException as exc:  # pragma: no cover
            err.append(exc)

    t = threading.Thread(target=run_pump)
    t.start()
    try:
        assert in_writer.wait(5.0)
        time.sleep(0.15)  # let pipeline fill backlog=4 + scaled read_ahead=4
        assert stub.requests <= 4, f"expected <= 4 requests while writer blocked, got {stub.requests}"
        assert source_read <= 8, f"expected <= 8 rows read (backlog 4 + read_ahead 4), got {source_read}"
    finally:
        release_writer.set()
        t.join(10.0)
    assert not err, err
    assert (result[0].rows_processed, result[0].rows_failed) == (19, 1)
    assert stub.requests == 20
    assert len(sink.records) == 20


def test_backlog_smaller_than_order_window_completes_without_deadlock(stub, tmp_path):
    """order= runs upstream of _Reader and backlog=, so sort_window(window=32) completes cleanly
    with backlog=4 (4 < 32) and zero deadlock."""

    def sort_window(window: int):
        def _order(stream):
            while batch := list(itertools.islice(stream, window)):
                batch.sort(key=lambda item: item[1]["text"], reverse=True)
                yield from batch

        return _order

    data = [{"id": f"r{i:03d}", "text": f"row {i:03d}"} for i in range(80)]
    stats = pump(
        data,
        to_request,
        parse,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(4),
        backlog=4,
        id_key="id",
        order=sort_window(32),
    )
    assert (stats.rows_processed, stats.rows_failed) == (80, 0)
    assert len(dict(read_output(tmp_path))) == 80


def test_backlog_with_fail_fast_releases_held_failure_permits(stub, tmp_path):
    """With fail_fast=32 and backlog=4, held failures (both HTTP and RowRejected) release their
    backlog permits immediately after shrinking to compact diagnostics, so row 5+ keep flowing."""
    stub.status_for = lambda req: 400 if req["messages"][0]["content"] in ("row 0", "row 1", "row 2") else 200

    def parse_with_schema_rejects(row, body):
        if row["text"] in ("row 3", "row 4", "row 5"):
            return {"reply": 12345}  # wrong type for str -> RowRejected
        return parse(row, body)

    data = [{"id": f"r{i}", "text": f"row {i}"} for i in range(16)]
    stats = pump(
        data,
        to_request,
        parse_with_schema_rejects,
        endpoint=stub.endpoint,
        output=ParquetSink(tmp_path, PARSE_SCHEMA),
        window=Fixed(4),
        backlog=4,
        fail_fast=32,
        id_key="id",
    )
    assert (stats.rows_processed, stats.rows_failed) == (10, 6)
    assert len(dict(read_errors(tmp_path))) == 6


def test_backlog_permits_conserved_across_normal_error_fail_fast_and_cancel(stub):
    """Shared backlog permits between through() and drain() never leak or double-release."""

    class OkSink:
        def __init__(self, *, fail_at: int | None = None, delay_s: float = 0.0) -> None:
            self.count = 0
            self.fail_at = fail_at
            self.delay_s = delay_s

        def success_ids(self) -> set[str]:
            return set()

        def append(self, id: str, row: dict, /) -> None:
            if self.delay_s:
                time.sleep(self.delay_s)
            self.count += 1
            if self.fail_at is not None and self.count == self.fail_at:
                raise OSError("disk full")

        def flush(self) -> None:
            pass

    async def check_normal():
        async with AdaptiveClient(stub.endpoint, window=Fixed(4)) as client:
            async with through(
                client,
                [(f"r{i}", {"text": f"row {i}"}) for i in range(12)],
                to_request,
                parse,
                backlog=4,
            ) as results:
                await drain(results, OkSink())
                assert results._run.backlog.value == 4

    async def check_sink_error():
        async with AdaptiveClient(stub.endpoint, window=Fixed(4)) as client:
            with pytest.raises(OSError, match="disk full"):
                async with through(
                    client,
                    [(f"r{i}", {"text": f"row {i}"}) for i in range(12)],
                    to_request,
                    parse,
                    backlog=4,
                ) as results:
                    try:
                        await drain(results, OkSink(fail_at=2))
                    finally:
                        assert results._run.backlog.value <= 4

    async def check_fail_fast():
        old = stub.status_for
        stub.status_for = lambda _req: 400
        try:
            async with AdaptiveClient(stub.endpoint, window=Fixed(4)) as client:
                with pytest.raises(FatalTransportError):
                    async with through(
                        client,
                        [(f"r{i}", {"text": f"row {i}"}) for i in range(12)],
                        to_request,
                        parse,
                        backlog=4,
                    ) as results:
                        try:
                            await drain(results, OkSink(), fail_fast=3)
                        finally:
                            assert results._run.backlog.value <= 4
        finally:
            stub.status_for = old

    async def check_cancel():
        async with AdaptiveClient(stub.endpoint, window=Fixed(4)) as client:
            async with through(
                client,
                [(f"r{i}", {"text": f"row {i}"}) for i in range(20)],
                to_request,
                parse,
                backlog=4,
            ) as results:
                task = asyncio.create_task(drain(results, OkSink(delay_s=0.05)))
                await asyncio.sleep(0.08)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert results._run.backlog.value <= 4

    asyncio.run(check_normal())
    asyncio.run(check_sink_error())
    asyncio.run(check_fail_fast())
    asyncio.run(check_cancel())
