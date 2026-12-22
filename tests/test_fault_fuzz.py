"""Fault fuzzing: whatever mix of server failures a run meets, every row is accounted for, the
output holds exactly what the failures allow, and a resumed run against a healthy server ends
with every row stored once as a success."""

import collections
import glob
import tempfile

import pyarrow.parquet as pq
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from stub_server import StubServer

import saturate.core
import saturate.transport
from saturate import FatalTransportError, Fixed, ParquetSink, pump, read_errors, read_output

# what the server does with a row: (status of the first attempt, whether later attempts succeed)
FAULTS = {
    "ok": (200, True),
    "500 once": (500, True),
    "429 once": (429, True),
    "dropped once": ("drop", True),
    "not JSON once": ("html", True),
    "400 always": (400, False),  # a poison row: never retried
    "500 always": (500, False),  # retried until its budget runs out
}
RECOVERS = {name for name, (_, later_ok) in FAULTS.items() if later_ok}


class FaultyServer:
    """Answers each row by its planned fault; any request outside the plan is answered
    normally. The stub asks drop_for first, once per request, so the attempt is decided
    there; status_for and raw_for read that decision."""

    def __init__(self, stub: StubServer, plan: dict[str, str]):
        self.plan, self.attempts = plan, collections.Counter()
        self.current: dict[str, int | str] = {}  # each row's fault (a status, "drop" or "html")
        stub.drop_for = self.start_attempt
        stub.status_for = lambda request: self.status(text_of(request))
        stub.raw_for = self.body

    def body(self, request: dict) -> bytes | None:
        """A proxy's busy page for a "not JSON" attempt; otherwise the stub's normal reply."""
        return b"<html>busy</html>" if self.fault(text_of(request)) == "html" else None

    def start_attempt(self, request: dict) -> bool:
        text = text_of(request)
        if text not in self.plan:
            self.current.pop(text, None)
            return False
        self.attempts[text] += 1
        first, later_ok = FAULTS[self.plan[text]]
        self.current[text] = first if self.attempts[text] == 1 or not later_ok else 200
        return self.current[text] == "drop"

    def fault(self, text: str):
        return self.current.get(text, 200)

    def status(self, text: str) -> int:
        fault = self.fault(text)
        return fault if isinstance(fault, int) else 200


def text_of(request: dict) -> str:
    return str((request.get("messages") or [{}])[-1].get("content", ""))


def records(out: str) -> list[dict]:
    """Every success record in the parts (repeats included; read_output deduplicates)."""
    found = []
    for path in sorted(glob.glob(f"{out}/part-*.parquet")):
        table = pq.read_table(path)
        assert "error" not in table.column_names
        found += table.to_pylist()
    return found


def run(stub, out, rows, retry_errors=False):
    return pump(
        rows,
        lambda r: {"model": "stub", "messages": [{"role": "user", "content": r["text"]}]},
        lambda r, b: {"reply": b["choices"][0]["message"]["content"]},
        endpoint=stub.endpoint,
        output=ParquetSink(out, {"reply": str}),
        window=Fixed(4),
        fail_fast=0,
        retry_budget_s=30.0,
        retry_errors=retry_errors,
    )  # generous: recovery, not timing


@pytest.fixture
def quick(monkeypatch):
    class QuickBreaker(saturate.transport.Breaker):
        def __init__(self):
            super().__init__(threshold=3, probe_interval=0.02, max_open_s=0.4)

    monkeypatch.setattr(saturate.core, "Breaker", QuickBreaker)
    monkeypatch.setattr(saturate.transport, "BACKOFF_BASE_S", 0.01)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.lists(st.sampled_from(sorted(FAULTS)), min_size=1, max_size=12))
def test_any_mix_of_faults_ends_with_every_row_accounted_and_resumable(quick, faults):
    rows = [(f"r{i}", {"text": f"row {i}"}) for i in range(len(faults))]
    plan = {f"row {i}": fault for i, fault in enumerate(faults)}
    with tempfile.TemporaryDirectory(prefix="fuzz-") as out, StubServer() as stub:
        server = FaultyServer(stub, plan)
        try:
            stats = run(stub, out, rows)  # raises RowsLostError if a row went missing
        except FatalTransportError:
            # With route-agnostic half-open recovery (zero synthetic probes), a run can only
            # abort via the breaker when persistent "500 always" rows hold every remaining slot.
            assert "500 always" in faults
            ok_ids = {r["id"] for r in records(out)}
            err_ids = dict(read_errors(out))
            assert ok_ids.isdisjoint(err_ids)
            for row_id in ok_ids:
                assert faults[int(row_id[1:])] in RECOVERS
            for row_id in err_ids:
                assert faults[int(row_id[1:])] not in RECOVERS
        else:
            assert stats.rows_unaccounted == 0
            ok_ids = {r["id"] for r in records(out)}
            err_ids = dict(read_errors(out))
            assert ok_ids.isdisjoint(err_ids)
            assert sorted(ok_ids | set(err_ids)) == sorted(id_ for id_, _ in rows)  # every row, once
            for i, fault in enumerate(faults):
                assert (f"r{i}" in ok_ids) == (fault in RECOVERS), (fault, err_ids.get(f"r{i}"))

        # First-run physical multiplicity: every persisted row appears exactly once (Counter, not set).
        ok_rows = records(out)
        ok_counts = collections.Counter(r["id"] for r in ok_rows)
        assert set(ok_counts) == ok_ids
        assert all(count == 1 for count in ok_counts.values()), ok_counts
        assert dict(read_output(out)) == {r["id"]: {k: v for k, v in r.items() if k != "id"} for r in ok_rows}
        err_attempts = list(read_errors(out, unresolved_only=False))
        err_counts = collections.Counter(row_id for row_id, _ in err_attempts)
        assert set(err_counts) == set(err_ids)
        assert all(count == 1 for count in err_counts.values()), err_counts
        assert ok_counts.keys().isdisjoint(err_counts.keys())
        assert dict(read_errors(out)) == dict(err_attempts)

        server.plan = {}  # the server is healthy again
        run(stub, out, rows, retry_errors=True)
        counts = collections.Counter(r["id"] for r in records(out))
        assert all(c == 1 for c in counts.values())  # each row succeeded exactly once
        assert sorted(counts) == sorted(id_ for id_, _ in rows)
        assert list(read_errors(out)) == []
