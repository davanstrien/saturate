"""Run examples/quickstart.py against loopback with local input and output."""

import json
import runpy
from pathlib import Path
from unittest.mock import patch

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
        patch("saturate.as_sink", return_value=ParquetSink(tmp_path)),
    ):
        hub.return_value.whoami.return_value = {"name": "tester"}
        engine.return_value.__enter__.return_value = stub.endpoint
        runpy.run_path(str(SCRIPT), run_name="__main__")

    out, err = capsys.readouterr()
    assert out.endswith("\n") and out.count("\n") == 1
    assert json.loads(out)["rows_processed"] == stub.requests == 2
    assert "done: 2 rows -> hf://datasets/tester/saturate-quickstart/data" in err
