"""Cold-interpreter boundary tests: core imports must not eagerly load heavy I/O deps."""

import subprocess
import sys


def _run_cold(code: str) -> None:
    subprocess.run([sys.executable, "-c", code], check=True)


def test_core_client_and_pipeline_imports_stay_io_free():
    _run_cold(
        "import sys; "
        "from saturate import AdaptiveClient, Auto, through; "
        "loaded = {'pyarrow', 'fsspec', 'datasets'} & sys.modules.keys(); "
        "assert not loaded, f'unexpectedly imported: {sorted(loaded)}'"
    )


def test_top_level_and_non_parquet_exports_stay_io_free():
    _run_cold(
        "import sys; "
        "import saturate; "
        "from saturate import FileSink, RowRejected, drain, skip_done, dataset_rows, bucket_rows; "
        "assert issubclass(RowRejected, ValueError); "
        "assert {'ParquetSink', 'read_output', 'read_errors', 'ArrowSchemaLike'} <= set(dir(saturate)); "
        "loaded = {'pyarrow', 'fsspec', 'datasets'} & sys.modules.keys(); "
        "assert not loaded, f'unexpectedly imported: {sorted(loaded)}'"
    )


def test_lazy_parquet_exports_resolve_to_sink_objects():
    _run_cold(
        "from saturate import ArrowSchemaLike, ParquetSink, as_sink, existing_ids, read_errors, read_output; "
        "import saturate.sink as s; "
        "assert ParquetSink is s.ParquetSink; "
        "assert read_output is s.read_output; "
        "assert read_errors is s.read_errors; "
        "assert ArrowSchemaLike is s.ArrowSchemaLike; "
        "assert as_sink is s.as_sink; "
        "assert callable(existing_ids)"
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
