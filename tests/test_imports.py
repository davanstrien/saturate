"""Cold-interpreter boundary tests: core imports must not eagerly load heavy I/O deps."""

import subprocess
import sys


def _run_cold(code: str) -> None:
    subprocess.run([sys.executable, "-c", code], check=True)


def test_core_client_and_pipeline_imports_stay_io_free():
    _run_cold(
        "import sys; "
        "from saturate import ("
        "AdaptiveClient, Auto, through, JsonlSink, FileSink, read_output, read_errors, existing_ids"
        "); "
        "loaded = {'pyarrow', 'fsspec', 'datasets'} & sys.modules.keys(); "
        "assert not loaded, f'unexpectedly imported: {sorted(loaded)}'"
    )


def test_top_level_and_non_parquet_exports_stay_io_free():
    _run_cold(
        "import sys; "
        "import saturate; "
        "from saturate import ("
        "FileSink, JsonlSink, RowRejected, Rows, drain, skip_done, "
        "dataset_rows, bucket_rows, parquet_rows, read_output, read_errors, existing_ids"
        "); "
        "assert issubclass(RowRejected, ValueError); "
        "assert {'ParquetSink', 'JsonlSink', 'read_output', 'read_errors', 'ArrowSchemaLike'} "
        "<= set(dir(saturate)); "
        "assert list(dataset_rows([{'text': 'hi'}])) == [('train:000000000', {'text': 'hi'})]; "
        "loaded = {'pyarrow', 'fsspec', 'datasets'} & sys.modules.keys(); "
        "assert not loaded, f'unexpectedly imported: {sorted(loaded)}'"
    )


def test_bucket_rows_stays_arrow_and_datasets_free_without_schema_access(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"hello")
    _run_cold(
        "import sys; "
        "from saturate import bucket_rows; "
        f"rows = bucket_rows({str(tmp_path / '*.txt')!r}, root={str(tmp_path)!r}); "
        "assert list(rows) == [('a.txt', {'path': "
        + repr(str(tmp_path / "a.txt"))
        + ", 'bytes': b'hello'})]; "
        "loaded = {'pyarrow', 'datasets'} & sys.modules.keys(); "
        "assert not loaded, f'unexpectedly imported: {sorted(loaded)}'"
    )


def test_lazy_parquet_exports_resolve_to_sink_objects():
    _run_cold(
        "from saturate import ArrowSchemaLike, ParquetSink, existing_ids, read_errors, read_output; "
        "import saturate, saturate.sink as s; "
        "assert ParquetSink is s.ParquetSink; "
        "assert read_output is s.read_output; "
        "assert read_errors is s.read_errors; "
        "assert ArrowSchemaLike is s.ArrowSchemaLike; "
        "assert not hasattr(saturate, 'as_sink'); "
        "assert not hasattr(s, 'as_sink'); "
        "assert callable(existing_ids)"
    )


def test_pump_with_file_sink_runs_cold_without_pyarrow_or_fsspec(tmp_path):
    from stub_server import StubServer

    out = tmp_path / "files"
    with StubServer() as stub:
        _run_cold(
            "import sys\n"
            "from pathlib import Path\n"
            "from saturate import FileSink, Fixed, pump\n"
            f"out = Path({str(out)!r})\n"
            "stats = pump(\n"
            "    [{'id': 'a', 'text': 'hi'}, {'id': 'b', 'text': 'bye'}],\n"
            "    lambda row: {'messages': [{'role': 'user', 'content': row['text']}]},\n"
            "    lambda row, body: {'reply': body['choices'][0]['message']['content']},\n"
            f"    endpoint={stub.endpoint!r},\n"
            "    output=FileSink(out, ext='.txt', key='reply'),\n"
            "    window=Fixed(2),\n"
            "    id_key='id',\n"
            ")\n"
            "assert (stats.rows_processed, stats.rows_failed) == (2, 0)\n"
            "loaded = {'pyarrow', 'fsspec', 'datasets'} & sys.modules.keys()\n"
            "assert not loaded, f'unexpectedly imported: {sorted(loaded)}'\n"
        )
    assert sorted(p.name for p in out.iterdir()) == ["a.txt", "b.txt"]


def test_pump_with_jsonl_sink_and_readers_stay_arrow_and_datasets_free(tmp_path):
    from stub_server import StubServer

    out = tmp_path / "jsonl_out"
    with StubServer() as stub:
        stub.status_for = lambda req: 400 if req["messages"][0]["content"] == "bad" else 200
        _run_cold(
            "import sys\n"
            "from pathlib import Path\n"
            "from saturate import ("
            "Fixed, JsonlSink, existing_ids, pump, read_errors, read_output, skip_done"
            ")\n"
            f"out = Path({str(out)!r})\n"
            "stats = pump(\n"
            "    [{'id': 'a', 'text': 'hi'}, {'id': 'bad', 'text': 'bad'}],\n"
            "    lambda row: {'messages': [{'role': 'user', 'content': row['text']}]},\n"
            "    lambda row, body: {'reply': body['choices'][0]['message']['content']},\n"
            f"    endpoint={stub.endpoint!r},\n"
            "    output=JsonlSink(out, flush_every=1),\n"
            "    window=Fixed(2),\n"
            "    id_key='id',\n"
            ")\n"
            "assert (stats.rows_processed, stats.rows_failed) == (1, 1)\n"
            "assert existing_ids(out) == {'a', 'bad'}\n"
            "assert existing_ids(out, retry_errors=True) == {'a'}\n"
            "assert dict(read_output(out)) == {'a': {'reply': 'echo: hi'}}\n"
            "assert set(dict(read_errors(out))) == {'bad'}\n"
            "assert list(skip_done([('a', {}), ('bad', {}), ('c', {})], out)) == [('c', {})]\n"
            "assert 'pyarrow' not in sys.modules and 'datasets' not in sys.modules\n"
        )


def test_unknown_top_level_attribute_raises_attribute_error():
    _run_cold(
        "import sys\n"
        "import saturate\n"
        "try:\n"
        "    getattr(saturate, 'does_not_exist')\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected AttributeError')\n"
        "assert not ({'pyarrow', 'fsspec', 'datasets'} & sys.modules.keys())\n"
    )
