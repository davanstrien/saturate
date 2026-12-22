"""Run examples/custom_sink.py against loopback StubServer: happy path, resume, error healing."""

import json
import runpy
import sqlite3
import sys
from pathlib import Path

import pytest
from stub_server import StubServer

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "custom_sink.py"


def test_custom_sink_example_runs_resumes_and_heals(tmp_path, monkeypatch, capsys):
    db = tmp_path / "replies.sqlite"
    monkeypatch.setenv("AI_AGENT", "1")

    def run(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), *args])
        runpy.run_path(str(SCRIPT), run_name="__main__")

    with StubServer() as stub:
        # First run: fail p2 with 400 so p1 and p3 land in results and p2 lands in errors.
        stub.status_for = lambda req: 400 if "noble gas" in req["messages"][0]["content"] else 200
        with pytest.raises(SystemExit, match=r"1 unresolved error\(s\).*--retry-errors"):
            run("--endpoint", stub.endpoint, "--db", str(db))
        out1 = json.loads(capsys.readouterr().out)
        assert (out1["rows_processed"], out1["rows_failed"]) == (2, 1)
        assert stub.requests == 3

        # Plain re-run skips both successes and recorded error (0 new requests).
        stub.status_for = lambda req: 200
        with pytest.raises(SystemExit, match="1 unresolved error"):
            run("--endpoint", stub.endpoint, "--db", str(db))
        out2 = json.loads(capsys.readouterr().out)
        assert (out2["rows_done_prior"], out2["rows_errored_prior"], out2["rows_processed"]) == (3, 1, 0)
        assert stub.requests == 3

        # --retry-errors retries only p2 and heals it.
        run("--endpoint", stub.endpoint, "--db", str(db), "--retry-errors")
        out3 = json.loads(capsys.readouterr().out)
        assert (out3["rows_done_prior"], out3["rows_processed"], out3["rows_failed"]) == (2, 1, 0)
        assert stub.requests == 4

    with sqlite3.connect(db) as con:
        results = dict(con.execute("SELECT id, reply FROM results"))
    assert set(results) == {"p1", "p2", "p3"}
    assert "noble gas" in results["p2"]
