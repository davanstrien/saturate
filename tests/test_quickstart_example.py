"""Run examples/quickstart.py against loopback with local input and output."""

import json
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest
from stub_server import StubServer

from saturate import ParquetSink

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"


def test_hf_quickstart_agent_stdout_is_one_json_line(tmp_path, monkeypatch, capsys):
    # test_hf_: CI's no-[hf] core-floors job skips tests matching test_hf_
    monkeypatch.setenv("AI_AGENT", "1")
    with (
        StubServer() as stub,
        patch("huggingface_hub.HfApi") as hub,
        patch("saturate.Engine") as engine,
        patch("saturate.dataset_rows", return_value=[{"instruction": "one"}, {"instruction": "two"}]),
        patch(
            "saturate.ParquetSink",
            return_value=ParquetSink(tmp_path, {"instruction": str, "response": str}),
        ),
    ):
        api = hub.return_value
        api.whoami.return_value = {"name": "tester"}
        api.dataset_info.return_value.private = True
        engine.return_value.__enter__.return_value = stub.endpoint
        runpy.run_path(str(SCRIPT), run_name="__main__")

    out, err = capsys.readouterr()
    assert out.endswith("\n") and out.count("\n") == 1
    assert json.loads(out)["rows_processed"] == stub.requests == 2
    assert "done: 2 rows -> hf://datasets/tester/saturate-quickstart/data" in err


@pytest.mark.parametrize("private", [False, None])
def test_hf_quickstart_requires_confirmed_private_output_before_engine_start(private):
    with (
        patch("huggingface_hub.HfApi") as hub,
        patch("saturate.Engine") as engine,
        patch("saturate.pump") as pump,
    ):
        api = hub.return_value
        api.whoami.return_value = {"name": "tester"}
        api.dataset_info.return_value.private = private
        with pytest.raises(SystemExit, match="private"):
            runpy.run_path(str(SCRIPT), run_name="__main__")
        api.create_repo.assert_called_once_with(
            "tester/saturate-quickstart", repo_type="dataset", private=True, exist_ok=True
        )
        api.dataset_info.assert_called_once_with("tester/saturate-quickstart")
        engine.assert_not_called()
        pump.assert_not_called()


def test_hf_quickstart_exits_nonzero_on_unresolved_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_AGENT", "1")
    with (
        StubServer() as stub,
        patch("huggingface_hub.HfApi") as hub,
        patch("saturate.Engine") as engine,
        patch("saturate.dataset_rows", return_value=[{"instruction": "one"}, {"instruction": "two"}]),
        patch(
            "saturate.ParquetSink",
            return_value=ParquetSink(tmp_path, {"instruction": str, "response": str}),
        ),
    ):
        stub.status_for = lambda req: 400 if req["messages"][0]["content"] == "two" else 200
        api = hub.return_value
        api.whoami.return_value = {"name": "tester"}
        api.dataset_info.return_value.private = True
        engine.return_value.__enter__.return_value = stub.endpoint
        with pytest.raises(SystemExit, match=r"1 unresolved error\(s\).*retry_errors=True"):
            runpy.run_path(str(SCRIPT), run_name="__main__")

    out, _ = capsys.readouterr()
    assert out.endswith("\n") and out.count("\n") == 1
    assert json.loads(out)["rows_failed"] == 1
