"""Run examples/classify.py against loopback; the Jobs path never touches the Hub or a GPU."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from stub_server import StubServer

from saturate import FatalTransportError, read_errors, read_output

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "classify.py"


@pytest.fixture
def classify(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AI_AGENT", "1")

    def run(*args):
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), *args])
        runpy.run_path(str(SCRIPT), run_name="__main__")

    return run


def answer(text, reason="stop"):
    return {"choices": [{"message": {"content": text}, "finish_reason": reason}]}


def test_classify_sample_resume_retry_and_extend(classify, capsys):
    with StubServer() as stub:
        args = ("--endpoint", stub.endpoint, "--run-name", "labels", "--limit", "2")
        stub.body_for = lambda req: (
            answer("negative", "length")
            if "Broke" in req["messages"][0]["content"]
            else answer(" Positive\n")
        )
        with pytest.raises(SystemExit, match="r2.*--retry-errors"):
            classify(*args)
        captured = capsys.readouterr()
        assert len(captured.out.splitlines()) == 1
        assert json.loads(captured.out)["rows_failed"] == 1
        assert "r1: positive" in captured.err
        table = pq.read_table("labels")
        assert table.schema == pa.schema(
            [pa.field("id", pa.string(), nullable=False), ("label", pa.string())]
        )
        assert table.to_pylist() == [{"id": "r1", "label": "positive"}]
        errors = dict(read_errors("labels"))
        assert set(errors) == {"r2"} and "finish_reason" in errors["r2"]

        stub.body_for = lambda req: answer("negative")
        with pytest.raises(SystemExit, match="r2"):
            classify(*args)  # even a run with zero new failures is incomplete
        assert json.loads(capsys.readouterr().out)["rows_errored_prior"] == 1
        assert stub.requests == 2

        classify(*args, "--retry-errors")
        assert json.loads(capsys.readouterr().out)["rows_processed"] == 1
        assert stub.requests == 3
        assert dict(read_output("labels")) == {"r1": {"label": "positive"}, "r2": {"label": "negative"}}
        assert list(read_errors("labels")) == []
        assert len(list(read_errors("labels", unresolved_only=False))) == 1
        classify("--endpoint", stub.endpoint, "--run-name", "labels", "--limit", "4")
        assert stub.requests == 5
        assert set(dict(read_output("labels"))) == {"r1", "r2", "r3", "r4"}


def test_retry_keeps_the_fourth_row_in_scope(classify, capsys):
    with StubServer() as stub:
        stub.body_for = lambda req: answer(
            "positive", "length" if "comfortable" in req["messages"][0]["content"] else "stop"
        )
        args = ("--endpoint", stub.endpoint)
        with pytest.raises(SystemExit, match="r4.*--limit 4.*--retry-errors"):
            classify(*args, "--limit", "4")
        with pytest.raises(SystemExit) as exc:
            classify(*args, "--retry-errors")
        assert exc.value.code == 2 and "--limit" in capsys.readouterr().err
        assert stub.requests == 4

        stub.body_for = lambda req: answer("positive")
        # Exercise the actual script, including interpreter exit after reading the Parquet parts.
        run = subprocess.run(
            [sys.executable, str(SCRIPT), *args, "--limit", "4", "--retry-errors"],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "PYTHONPATH": str(SCRIPT.parents[1])},
        )
        assert run.returncode == 0, run.stderr
        assert json.loads(run.stdout)["rows_processed"] == 1
        assert "r4: positive" in run.stderr
        assert stub.requests == 5


@pytest.mark.parametrize("body", [{"choices": []}, answer(None), answer("probably positive")])
def test_classify_malformed_answer_is_not_a_label(classify, body):
    with StubServer() as stub:
        stub.body_for = lambda req: body
        with pytest.raises(FatalTransportError, match="all 1 rows failed"):
            classify("--endpoint", stub.endpoint, "--limit", "1")
        assert list(read_output("saturate-reviews-v1")) == []
        assert list(read_errors("saturate-reviews-v1")) == []


@pytest.mark.parametrize("private", [False, None])
def test_hf_classify_requires_confirmed_private_output_before_engine_start(classify, private):
    with (
        patch("huggingface_hub.HfApi") as hub,
        patch("saturate.Engine") as engine,
        patch("saturate.pump") as pump,
    ):
        api = hub.return_value
        api.whoami.return_value = {"name": "tester"}
        api.dataset_info.return_value.private = private
        with pytest.raises(SystemExit, match="private"):
            classify("--job", "--run-name", "labels", "--limit", "2")
        api.create_repo.assert_called_once_with(
            "tester/labels", repo_type="dataset", private=True, exist_ok=True
        )
        api.dataset_info.assert_called_once_with("tester/labels")
        engine.assert_not_called()
        pump.assert_not_called()


def test_hf_classify_checks_the_requested_ids_not_the_count(classify):
    with (
        patch("huggingface_hub.HfApi") as hub,
        patch("saturate.Engine") as engine,
        patch("saturate.pump") as pump,
        patch("saturate.read_output", return_value=[("unrelated", {"label": "positive"})]),
    ):
        api = hub.return_value
        api.whoami.return_value = {"name": "tester"}
        api.dataset_info.return_value.private = True
        with pytest.raises(SystemExit, match="r1"):
            classify("--job", "--model", "stub", "--run-name", "labels", "--limit", "1")
        engine.assert_called_once_with("stub", engine="vllm")
        out_sink = pump.call_args.kwargs["output"]
        assert type(out_sink).__name__ == "ParquetSink"
        assert out_sink.root == "datasets/tester/labels/data"
