"""Tests for Rows, schema_with(), parquet_rows(), dataset_rows()/bucket_rows() upgrades, and
pump() shard/resume pushdown."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from stub_server import StubServer

from saturate import (
    Fixed,
    ParquetSink,
    Rows,
    bucket_rows,
    content_id,
    dataset_rows,
    parquet_rows,
    pump,
    read_output,
    shard_of,
)

try:
    from datasets import Audio, ClassLabel, Dataset, Features, Image, IterableDataset, Json, List, Value
    from datasets import load_dataset as hf_load_dataset

    _HAS_DATASETS = True
except ImportError:  # pragma: no cover - lowest-core CI runs without [hf]
    _HAS_DATASETS = False

_needs_datasets = pytest.mark.skipif(not _HAS_DATASETS, reason="requires datasets ([hf] extra)")


def _write_parquet(path: Path, rows: list[dict[str, Any]], schema: pa.Schema | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema) if schema is not None else pa.Table.from_pylist(rows)
    pq.write_table(table, path)
    return path


# --- parquet_rows() -----------------------------------------------------------------------


def test_parquet_rows_single_file_dir_glob_and_exclusions(tmp_path):
    """parquet_rows handles single file, directory, and glob while excluding __saturate/ and
    dotfiles, returns empty Rows on 0 matches, and raises FileNotFoundError on missing file."""
    root = tmp_path / "data"
    p1 = _write_parquet(root / "part-000.parquet", [{"id": "a", "text": "one", "n": 1}])
    _write_parquet(root / "part-001.parquet", [{"id": "b", "text": "two", "n": 2}])
    # Sidecar and dotfiles must be excluded in directory and glob modes.
    _write_parquet(root / "__saturate" / "sidecar.parquet", [{"id": "s", "text": "skip", "n": 9}])
    _write_parquet(root / ".hidden.parquet", [{"id": "h", "text": "skip", "n": 9}])
    _write_parquet(root / ".hidden_dir" / "nested.parquet", [{"id": "hd", "text": "skip", "n": 9}])

    single = parquet_rows(p1, ids=("column", "id"))
    assert isinstance(single, Rows)
    assert list(single) == [("a", {"text": "one", "n": 1})]
    assert single.arrow_schema is not None and single.arrow_schema.names == ["text", "n"]

    from_dir = parquet_rows(root, ids=("column", "id"))
    assert list(from_dir) == [("a", {"text": "one", "n": 1}), ("b", {"text": "two", "n": 2})]

    from_glob = parquet_rows(f"{root}/**/*.parquet", ids=("column", "id"))
    assert list(from_glob) == [("a", {"text": "one", "n": 1}), ("b", {"text": "two", "n": 2})]

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty = parquet_rows(empty_dir)
    assert isinstance(empty, Rows)
    assert empty.arrow_schema is None
    assert list(empty) == []

    empty_glob = parquet_rows(f"{empty_dir}/*.parquet")
    assert empty_glob.arrow_schema is None and list(empty_glob) == []

    with pytest.raises(FileNotFoundError):
        parquet_rows(tmp_path / "does_not_exist.parquet")


def test_parquet_rows_ids_columns_limit_shard_and_id_consumption(tmp_path):
    """parquet_rows supports all id modes, consumes 'id' identically whether included in
    columns= or omitted, keeps non-'id' column ids intact, validates missing columns upfront,
    and respects limit= and shard=."""
    p = _write_parquet(
        tmp_path / "items.parquet",
        [{"id": f"r{i}", "doc_id": f"d{i}", "text": f"t{i}", "score": float(i)} for i in range(12)],
    )

    # Index IDs (deterministic global index across sorted files)
    idx_rows = parquet_rows(p, columns=["text"], limit=3)
    assert list(idx_rows) == [
        ("row:000000000", {"text": "t0"}),
        ("row:000000001", {"text": "t1"}),
        ("row:000000002", {"text": "t2"}),
    ]
    assert idx_rows.arrow_schema is not None and idx_rows.arrow_schema.names == ["text"]

    # Content IDs
    content_rows = parquet_rows(p, columns=["text"], ids="content", limit=2)
    assert list(content_rows) == [
        (content_id({"text": "t0"}), {"text": "t0"}),
        (content_id({"text": "t1"}), {"text": "t1"}),
    ]

    # Callable IDs see the full example even when columns= restricts payload
    cb_rows = parquet_rows(p, columns=["text"], ids=lambda ex: f"cb:{ex['doc_id']}", limit=2)
    assert list(cb_rows) == [("cb:d0", {"text": "t0"}), ("cb:d1", {"text": "t1"})]

    # ids=("column", "id") consumes "id" identically whether "id" is in columns= or omitted
    with_id_col = parquet_rows(p, columns=["id", "text"], ids=("column", "id"), limit=2)
    without_id_col = parquet_rows(p, columns=["text"], ids=("column", "id"), limit=2)
    assert list(with_id_col) == list(without_id_col) == [("r0", {"text": "t0"}), ("r1", {"text": "t1"})]
    assert with_id_col.arrow_schema == without_id_col.arrow_schema
    assert with_id_col.arrow_schema is not None and with_id_col.arrow_schema.names == ["text"]

    # Non-"id" column ID stays in yielded rows unless omitted from columns=
    doc_all = parquet_rows(p, ids=("column", "doc_id"), limit=1)
    assert list(doc_all) == [("d0", {"id": "r0", "doc_id": "d0", "text": "t0", "score": 0.0})]
    assert doc_all.arrow_schema is not None and "doc_id" in doc_all.arrow_schema.names

    # Sharding partitions disjointly and completely
    slices = [list(parquet_rows(p, ids=("column", "id"), shard=(r, 3))) for r in range(3)]
    assert sorted(rid for s in slices for rid, _ in s) == sorted(f"r{i}" for i in range(12))
    for rank, s in enumerate(slices):
        assert all(shard_of(rid, 3) == rank for rid, _ in s)

    # Limit 0 / negative
    assert list(parquet_rows(p, limit=0)) == []
    assert list(parquet_rows(p, limit=-5)) == []

    # Validation errors upfront
    with pytest.raises(ValueError, match="not found"):
        parquet_rows(p, columns=["missing_col"])
    with pytest.raises(ValueError, match="not found"):
        parquet_rows(p, ids=("column", "missing_id"))
    with pytest.raises(ValueError, match="parquet_rows ids must be"):
        parquet_rows(p, ids="other")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="batch_size"):
        parquet_rows(p, batch_size=0)


def test_parquet_rows_uses_cache_type_none_on_remote_stores(monkeypatch):
    """On non-local filesystems, parquet_rows opens files with cache_type='none' so only footer
    and projected-column ranges are fetched."""
    import fsspec
    from fsspec.implementations.memory import MemoryFileSystem

    open_kwargs: list[dict[str, Any]] = []

    class _TrackingMemoryFS(MemoryFileSystem):
        protocol = "memtrack"

        def open(self, path, mode="rb", *args, **kwargs):
            if "r" in mode:
                open_kwargs.append(dict(kwargs))
            return super().open(path, mode, *args, **kwargs)

    fs = _TrackingMemoryFS()
    buf = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist([{"id": "k1", "text": "hello", "extra": 1}]), buf)
    fs.pipe("/remote/part-0.parquet", buf.getvalue().to_pybytes())

    real_url_to_fs = fsspec.core.url_to_fs

    def fake_url_to_fs(url, *a, **kw):
        if str(url).startswith("memtrack://"):
            return fs, str(url).removeprefix("memtrack://")
        return real_url_to_fs(url, *a, **kw)

    monkeypatch.setattr(fsspec.core, "url_to_fs", fake_url_to_fs)

    rows = parquet_rows("memtrack:///remote", columns=["text"], ids=("column", "id"))
    assert len(open_kwargs) == 1 and open_kwargs[0].get("cache_type") == "none"
    assert list(rows) == [("k1", {"text": "hello"})]
    assert len(open_kwargs) == 2 and open_kwargs[1].get("cache_type") == "none"


def test_stage1_parquet_sink_to_stage2_parquet_rows_e2e(tmp_path):
    """End-to-end two-stage pipeline: Stage 1 ParquetSink -> Stage 2 parquet_rows +
    rows.schema_with({...}) preserves Stage 1 columns with zero join."""
    stage1 = tmp_path / "stage1"
    stage2 = tmp_path / "stage2"

    with StubServer() as stub:
        s1 = pump(
            [{"id": "a", "prompt": "hello"}, {"id": "b", "prompt": "world"}],
            lambda r: {"messages": [{"role": "user", "content": r["prompt"]}]},
            lambda r, body: {"prompt": r["prompt"], "draft": body["choices"][0]["message"]["content"]},
            endpoint=stub.endpoint,
            output=ParquetSink(stage1, schema={"prompt": str, "draft": str}),
            window=Fixed(2),
            id_key="id",
        )
        assert (s1.rows_processed, s1.rows_failed) == (2, 0)

        rows = parquet_rows(stage1, ids=("column", "id"))
        assert rows.arrow_schema is not None and rows.arrow_schema.names == ["prompt", "draft"]
        out_schema = rows.schema_with({"summary": str, "score": float})
        assert out_schema.names == ["prompt", "draft", "summary", "score"]

        s2 = pump(
            rows,
            lambda r: {"messages": [{"role": "user", "content": r["draft"]}]},
            lambda r, body: {**r, "summary": body["choices"][0]["message"]["content"], "score": 0.95},
            endpoint=stub.endpoint,
            output=ParquetSink(stage2, schema=out_schema),
            window=Fixed(2),
        )
        assert (s2.rows_processed, s2.rows_failed) == (2, 0)

    got = dict(read_output(stage2))
    assert set(got) == {"a", "b"}
    assert got["a"]["prompt"] == "hello" and isinstance(got["a"]["draft"], str)
    assert isinstance(got["a"]["summary"], str) and got["a"]["score"] == pytest.approx(0.95)


# --- Rows.schema_with() & HF metadata filtering -------------------------------------------


def test_schema_with_inputs_immutability_and_validation(tmp_path):
    """schema_with accepts dict shorthand, pa.Schema, datasets.Features, and empty {},
    never mutates the source Rows, and rejects collisions, reserved names, and unknown schemas."""
    p = _write_parquet(tmp_path / "base.parquet", [{"id": "x", "text": "hi", "n": 1}])
    rows = parquet_rows(p, ids=("column", "id"))
    before = rows.arrow_schema

    # Empty {} pass-through
    same = rows.schema_with({})
    assert same.names == ["text", "n"]
    assert rows.arrow_schema == before

    # Dict shorthand with all supported types + pa.DataType
    s_dict = rows.schema_with(
        {
            "s": str,
            "i": int,
            "f": float,
            "b": bool,
            "raw": bytes,
            "tags": pa.list_(pa.string()),
        }
    )
    assert s_dict.names == ["text", "n", "s", "i", "f", "b", "raw", "tags"]
    assert s_dict.field("tags").type == pa.list_(pa.string())
    assert rows.arrow_schema == before  # pure: never mutated

    # pa.Schema additions
    s_pa = rows.schema_with(pa.schema([pa.field("score", pa.float32())]))
    assert s_pa.names == ["text", "n", "score"] and s_pa.field("score").type == pa.float32()

    # datasets.Features additions (preserves added HF feature metadata)
    if _HAS_DATASETS:
        s_hf = rows.schema_with(Features({"sentiment": ClassLabel(names=["neg", "pos"])}))
        assert s_hf.names == ["text", "n", "sentiment"]
        assert s_hf.metadata is not None and b"huggingface" in s_hf.metadata
        hf_info = json.loads(s_hf.metadata[b"huggingface"].decode("utf-8"))
        assert hf_info["info"]["features"]["sentiment"]["_type"] == "ClassLabel"

    # Rejections
    with pytest.raises(ValueError, match="already exist"):
        rows.schema_with({"text": str})
    with pytest.raises(ValueError, match="'id' is reserved"):
        rows.schema_with({"id": str})
    with pytest.raises(ValueError, match="'error' is reserved"):
        rows.schema_with({"error": str})
    with pytest.raises(ValueError, match="'id' is reserved"):
        rows.schema_with(pa.schema([("id", pa.string())]))
    with pytest.raises(ValueError, match="'error' is reserved"):
        rows.schema_with(pa.schema([("error", pa.string())]))
    with pytest.raises(ValueError, match="duplicate field names"):
        rows.schema_with(pa.schema([("a", pa.string()), ("a", pa.int64())]))
    with pytest.raises(TypeError, match=r"schema_with\(\): unsupported schema type"):
        rows.schema_with({"bad": dict})
    with pytest.raises(ValueError, match=r"schema_with\(\):.*explicit Arrow dictionary type"):
        rows.schema_with({"d": pa.dictionary(pa.int8(), pa.string())})
    bad_additions: Any = 123
    with pytest.raises(TypeError, match="additions must be"):
        rows.schema_with(bad_additions)

    # Unconsumed 'id' and reserved 'error' in source schema rejected
    unconsumed = parquet_rows(p, ids="index")
    with pytest.raises(ValueError, match="ids=\\('column', 'id'\\)"):
        unconsumed.schema_with({"out": str})

    p_err = _write_parquet(tmp_path / "with_err.parquet", [{"text": "hi", "error": "oops"}])
    with pytest.raises(ValueError, match="reserved 'error'"):
        parquet_rows(p_err).schema_with({"out": str})

    # Unknown arrow_schema rejected
    plain = dataset_rows([{"text": "hi"}])
    assert plain.arrow_schema is None
    with pytest.raises(ValueError, match="no known Arrow schema"):
        plain.schema_with({"out": str})


@_needs_datasets
def test_hf_metadata_filtering_prevents_dropped_classlabel_resurrection(tmp_path):
    """Dropping a ClassLabel column via columns= and adding a plain int column of the same name
    with schema_with() must NOT resurrect the old ClassLabel metadata."""
    ds = Dataset.from_dict(
        {"text": ["a", "b"], "label": [0, 1]},
        features=Features({"text": Value("string"), "label": ClassLabel(names=["neg", "pos"])}),
    )
    rows = dataset_rows(ds, columns=["text"])
    out_schema = rows.schema_with({"label": int})

    # Verify metadata no longer mentions 'label' as ClassLabel
    assert out_schema.metadata is not None and b"huggingface" in out_schema.metadata
    hf_meta = json.loads(out_schema.metadata[b"huggingface"].decode("utf-8"))
    assert "label" not in hf_meta["info"]["features"]
    assert "text" in hf_meta["info"]["features"]

    # Round-trip through ParquetSink and reload via datasets.load_dataset("parquet", ...)
    out = tmp_path / "out"
    sink = ParquetSink(out, schema=out_schema, flush_every=1)
    sink.append("r0", {"text": "a", "label": 42})
    sink.flush()
    reloaded = hf_load_dataset("parquet", data_files=str(out / "part-*.parquet"), split="train")
    assert isinstance(reloaded, Dataset)
    assert reloaded.features["label"] == Value("int64")
    assert reloaded[0]["label"] == 42


# --- dataset_rows() upgrades --------------------------------------------------------------


@_needs_datasets
def test_dataset_rows_decode_false_preserves_pre_decode_image_and_audio_metadata(tmp_path, monkeypatch):
    """dataset_rows(..., decode=False) captures features BEFORE calling decode(False), so
    Image/Audio columns keep decode=True in output Parquet metadata when reloaded."""
    import datasets
    from PIL import Image as PILImage

    png_buf = io.BytesIO()
    PILImage.new("RGB", (2, 2), (10, 20, 30)).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    feats = Features(
        {
            "id": Value("string"),
            "text": Value("string"),
            "img": Image(),
            "audio": Audio(),
        }
    )
    ds = Dataset(
        pa.Table.from_pylist(
            [
                {
                    "id": "item-0",
                    "text": "hello",
                    "img": {"bytes": png_bytes, "path": None},
                    "audio": {"bytes": b"RIFF", "path": "a.wav"},
                }
            ],
            schema=feats.arrow_schema,
        )
    )
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: ds.to_iterable_dataset())

    rows = dataset_rows("org/mm", decode=False, ids=("column", "id"))
    assert isinstance(rows, Rows)
    out_schema = rows.schema_with({"caption": str})
    assert out_schema.names == ["text", "img", "audio", "caption"]

    # Check metadata keeps decode=True (omitted decode key defaults to True in datasets)
    assert out_schema.metadata is not None and b"huggingface" in out_schema.metadata
    hf_feats = json.loads(out_schema.metadata[b"huggingface"].decode("utf-8"))["info"]["features"]
    assert "id" not in hf_feats
    assert hf_feats["img"].get("decode", True) is True
    assert hf_feats["audio"].get("decode", True) is True

    # Write through ParquetSink and reload via datasets to prove Image decodes as PIL on readback
    out = tmp_path / "mm_out"
    sink = ParquetSink(out, schema=out_schema, flush_every=1)
    for rid, row in rows:
        assert "id" not in row
        assert isinstance(row["img"], dict) and row["img"]["bytes"] == png_bytes
        sink.append(rid, {**row, "caption": "red dot"})
    sink.flush()

    reloaded = hf_load_dataset("parquet", data_files=str(out / "part-*.parquet"), split="train")
    assert isinstance(reloaded, Dataset)
    assert isinstance(reloaded.features["img"], Image) and reloaded.features["img"].decode is True
    assert isinstance(reloaded.features["audio"], Audio) and reloaded.features["audio"].decode is True
    img_row = reloaded.select_columns(["id", "text", "img", "caption"])[0]
    assert img_row["id"] == "item-0" and img_row["caption"] == "red dot"
    assert hasattr(img_row["img"], "size") and img_row["img"].size == (2, 2)


@_needs_datasets
def test_dataset_rows_id_consumption_with_and_without_id_in_columns():
    """dataset_rows(..., ids=('column', 'id')) strips 'id' from both rows and arrow_schema
    identically whether 'id' is in columns= or omitted."""
    ds = Dataset.from_dict({"id": ["k0", "k1"], "text": ["a", "b"], "n": [1, 2]})
    r_all = dataset_rows(ds, ids=("column", "id"))
    assert list(r_all) == [("k0", {"text": "a", "n": 1}), ("k1", {"text": "b", "n": 2})]
    assert r_all.arrow_schema is not None and r_all.arrow_schema.names == ["text", "n"]

    r_with = dataset_rows(ds, columns=["id", "text"], ids=("column", "id"))
    r_without = dataset_rows(ds, columns=["text"], ids=("column", "id"))
    assert list(r_with) == list(r_without) == [("k0", {"text": "a"}), ("k1", {"text": "b"})]
    assert r_with.arrow_schema == r_without.arrow_schema
    assert r_with.arrow_schema is not None and r_with.arrow_schema.names == ["text"]


@_needs_datasets
def test_dataset_rows_decoded_media_and_json_guard_for_schema_with(monkeypatch):
    """When decode=True and retained columns contain decoded media (Image/Audio/List(Image)) or
    datasets.Json(), schema_with() raises an actionable ValueError while normal iteration still
    works. Dropping those columns or using decode=False unlocks schema_with()."""
    import datasets
    from PIL import Image as PILImage

    png_buf = io.BytesIO()
    PILImage.new("RGB", (2, 2)).save(png_buf, format="PNG")

    img_ds = Dataset.from_dict(
        {"text": ["hi"], "img": [{"bytes": png_buf.getvalue(), "path": None}]},
        features=Features({"text": Value("string"), "img": Image()}),
    )
    rows_img = dataset_rows(img_ds)
    # Normal decode=True iteration still works!
    ((_rid, ex),) = list(rows_img)
    assert hasattr(ex["img"], "size")
    with pytest.raises(ValueError, match="decoded media/Json.*decode=False"):
        rows_img.schema_with({"caption": str})

    # Dropping the decoded image via columns=["text"] makes schema_with() succeed
    rows_text = dataset_rows(img_ds, columns=["text"])
    assert rows_text.schema_with({"caption": str}).names == ["text", "caption"]

    # Nested List(Image()) is also caught
    nested_img_ds = Dataset.from_dict(
        {"imgs": [[{"bytes": png_buf.getvalue(), "path": None}]]},
        features=Features({"imgs": List(Image())}),
    )
    with pytest.raises(ValueError, match="imgs.*decoded media/Json"):
        dataset_rows(nested_img_ds).schema_with({"caption": str})

    # datasets.Json() when decode=True is caught, while decode=False works cleanly
    json_ds = Dataset.from_dict(
        {"text": ["hi"], "meta": [{"a": 1}]},
        features=Features({"text": Value("string"), "meta": Json()}),
    )
    rows_json = dataset_rows(json_ds)
    assert list(rows_json) == [("train:000000000", {"text": "hi", "meta": {"a": 1}})]
    with pytest.raises(ValueError, match="meta.*decoded media/Json"):
        rows_json.schema_with({"caption": str})

    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: json_ds.to_iterable_dataset())
    rows_json_raw = dataset_rows("org/json", decode=False)
    assert rows_json_raw.schema_with({"caption": str}).names == ["text", "meta", "caption"]

    # Streaming IterableDataset with features=None -> arrow_schema is None
    untyped = IterableDataset.from_generator(lambda: ({"text": "hi"} for _ in range(1)))
    assert untyped.features is None
    assert dataset_rows(untyped).arrow_schema is None


# --- pump() pushdown: shard= + bucket_rows skip-before-fetch + single resume scan ------


@_needs_datasets
def test_pump_pushes_down_shard_to_dataset_parquet_and_bucket_rows(tmp_path, monkeypatch):
    """Passing shard= once on pump() pushes down into dataset_rows (activating late decode!),
    parquet_rows, and bucket_rows (opening only this shard's files); conflicting shard= raises."""
    import datasets
    from fsspec.implementations.local import LocalFileSystem

    # 1. dataset_rows: late decode activates via pump(shard=...) alone!
    decoded_keys: list[str] = []
    real_decode = datasets.Features.decode_example

    def counting_decode(self, example, *a, **kw):
        decoded_keys.append(example["key"])
        return real_decode(self, example, *a, **kw)

    monkeypatch.setattr(datasets.Features, "decode_example", counting_decode)
    big = Dataset.from_dict({"key": [f"k{i}" for i in range(20)]})
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: big.to_iterable_dataset())

    with StubServer() as stub:
        out_ds = tmp_path / "ds_out"
        rows_ds = dataset_rows("org/big", ids="key")
        stats = pump(
            rows_ds,
            lambda r: {"messages": [{"role": "user", "content": r["key"]}]},
            lambda r, body: {"ok": r["key"]},
            endpoint=stub.endpoint,
            output=ParquetSink(out_ds, {"ok": str}),
            window=Fixed(2),
            shard=(1, 4),
        )
        expected_ids = {f"k{i}" for i in range(20) if shard_of(f"k{i}", 4) == 1}
        assert stats.rows_processed == len(expected_ids)
        assert set(decoded_keys) == expected_ids  # other shards were NEVER decoded

        # Conflicting shard= raises upfront
        with pytest.raises(ValueError, match="different values"):
            pump(
                dataset_rows("org/big", ids="key", shard=(0, 4)),
                lambda r: {"messages": [{"role": "user", "content": r["key"]}]},
                lambda r, body: {"ok": r["key"]},
                endpoint=stub.endpoint,
                output=ParquetSink(tmp_path / "conflict_ds", {"ok": str}),
                window=Fixed(2),
                shard=(1, 4),
            )

        # Matching shard= on both source and pump() stays allowed
        decoded_keys.clear()
        s_same = pump(
            dataset_rows("org/big", ids="key", shard=(1, 4)),
            lambda r: {"messages": [{"role": "user", "content": r["key"]}]},
            lambda r, body: {"ok": r["key"]},
            endpoint=stub.endpoint,
            output=ParquetSink(tmp_path / "same_ds", {"ok": str}),
            window=Fixed(2),
            shard=(1, 4),
        )
        assert s_same.rows_processed == len(expected_ids)
        assert set(decoded_keys) == expected_ids

        # id_key / id_fn rejected upfront for Rows
        with pytest.raises(TypeError, match="already carry an id"):
            pump(
                dataset_rows("org/big", ids="key"),
                lambda r: {"messages": [{"role": "user", "content": r["key"]}]},
                lambda r, body: {"ok": r["key"]},
                endpoint=stub.endpoint,
                output=ParquetSink(tmp_path / "bad_idkey", {"ok": str}),
                window=Fixed(2),
                id_key="key",
            )

        # 2. parquet_rows: shard pushed down from pump()
        pq_path = _write_parquet(
            tmp_path / "in.parquet", [{"id": f"p{i}", "text": f"t{i}"} for i in range(16)]
        )
        out_pq = tmp_path / "pq_out"
        s_pq = pump(
            parquet_rows(pq_path, ids=("column", "id")),
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            lambda r, body: {"text": r["text"]},
            endpoint=stub.endpoint,
            output=ParquetSink(out_pq, {"text": str}),
            window=Fixed(2),
            shard=(2, 4),
        )
        expected_pq = {f"p{i}" for i in range(16) if shard_of(f"p{i}", 4) == 2}
        assert s_pq.rows_processed == len(expected_pq)
        assert set(dict(read_output(out_pq))) == expected_pq

        # 3. bucket_rows: shard pushed down BEFORE opening any file
        bdir = tmp_path / "bucket"
        bdir.mkdir()
        for i in range(16):
            (bdir / f"f{i:02d}.txt").write_bytes(f"body-{i}".encode())

        opened: list[str] = []
        real_open = LocalFileSystem._open

        def counting_open(self, path, *a, **kw):
            if str(path).startswith(str(bdir)):
                opened.append(Path(path).name)
            return real_open(self, path, *a, **kw)

        monkeypatch.setattr(LocalFileSystem, "_open", counting_open)
        out_b = tmp_path / "b_out"
        s_b = pump(
            bucket_rows(f"{bdir}/*.txt", root=str(bdir)),
            lambda r: {"messages": [{"role": "user", "content": r["bytes"].decode()}]},
            lambda r, body: {"path": r["path"]},
            endpoint=stub.endpoint,
            output=ParquetSink(out_b, {"path": str}),
            window=Fixed(2),
            shard=(0, 4),
        )
        expected_b = {f"f{i:02d}.txt" for i in range(16) if shard_of(f"f{i:02d}.txt", 4) == 0}
        assert s_b.rows_processed == len(expected_b)
        assert set(opened) == expected_b  # other shards' files were NEVER opened


def test_bucket_rows_resume_pushdown_skips_before_fetch_and_scans_existing_ids_once(tmp_path, monkeypatch):
    """pump(bucket_rows(...)) calls sink.success_ids() (and error_ids()) EXACTLY ONCE, skips
    already-done and prior-errored objects BEFORE opening/downloading bytes, and keeps exact Stats."""
    from fsspec.implementations.local import LocalFileSystem

    bdir = tmp_path / "scans"
    bdir.mkdir()
    for name in ("a.txt", "b.txt", "c.txt", "d.txt", "e.txt"):
        (bdir / name).write_bytes(f"bytes-{name}".encode())

    out = tmp_path / "out"
    seed_sink = ParquetSink(out, {"text": str}, flush_every=1)
    seed_sink.append("a.txt", {"text": "done-a"})
    seed_sink.append("b.txt", {"text": "done-b"})
    seed_sink.append_error("c.txt", "http 422")
    seed_sink.flush()

    opened: list[str] = []
    real_open = LocalFileSystem._open

    def counting_open(self, path, *a, **kw):
        if str(path).startswith(str(bdir)):
            opened.append(Path(path).name)
        return real_open(self, path, *a, **kw)

    monkeypatch.setattr(LocalFileSystem, "_open", counting_open)

    class _CountingParquetSink(ParquetSink):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.success_calls = 0
            self.error_calls = 0

        def success_ids(self) -> set[str]:
            self.success_calls += 1
            return super().success_ids()

        def error_ids(self) -> set[str]:
            self.error_calls += 1
            return super().error_ids()

    with StubServer() as stub:
        # 1. Normal resume (retry_errors=False): skips a, b (ok) and c (error) before fetch;
        # explicit skip={"e.txt"} is excluded silently (not counted in pump's rows_done_prior).
        sink1 = _CountingParquetSink(out, {"text": str})
        rows1 = bucket_rows(f"{bdir}/*.txt", root=str(bdir), skip={"e.txt"})
        assert rows1.arrow_schema is not None and rows1.arrow_schema.names == ["path", "bytes"]
        st1 = pump(
            rows1,
            lambda r: {"messages": [{"role": "user", "content": r["bytes"].decode()}]},
            lambda r, body: {"text": r["bytes"].decode()},
            endpoint=stub.endpoint,
            output=sink1,
            window=Fixed(2),
        )
        assert (sink1.success_calls, sink1.error_calls) == (1, 1)
        assert opened == ["d.txt"]  # ZERO bytes fetched for a.txt, b.txt, c.txt, e.txt!
        assert (st1.rows_total, st1.rows_done_prior, st1.rows_errored_prior) == (4, 3, 1)
        assert (st1.rows_processed, st1.rows_failed, st1.rows_unaccounted) == (1, 0, 0)

        # 2. retry_errors=True: skips a, b, d before fetch; retries c and runs e; skips error_ids()!
        opened.clear()
        sink2 = _CountingParquetSink(out, {"text": str})
        st2 = pump(
            bucket_rows(f"{bdir}/*.txt", root=str(bdir)),
            lambda r: {"messages": [{"role": "user", "content": r["bytes"].decode()}]},
            lambda r, body: {"text": r["bytes"].decode()},
            endpoint=stub.endpoint,
            output=sink2,
            window=Fixed(2),
            retry_errors=True,
        )
        assert (sink2.success_calls, sink2.error_calls) == (1, 0)
        assert sorted(opened) == ["c.txt", "e.txt"]
        assert (st2.rows_total, st2.rows_done_prior, st2.rows_errored_prior) == (5, 3, 0)
        assert (st2.rows_processed, st2.rows_failed, st2.rows_unaccounted) == (2, 0, 0)

        # 3. parquet_rows and dataset_rows also call success_ids() EXACTLY ONCE
        pq_file = _write_parquet(tmp_path / "p.parquet", [{"id": "a.txt", "text": "x"}])
        sink3 = _CountingParquetSink(out, {"text": str})
        st3 = pump(
            parquet_rows(pq_file, ids=("column", "id")),
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            lambda r, body: {"text": r["text"]},
            endpoint=stub.endpoint,
            output=sink3,
            window=Fixed(2),
        )
        assert (sink3.success_calls, sink3.error_calls) == (1, 1)
        assert (st3.rows_total, st3.rows_done_prior, st3.rows_processed) == (1, 1, 0)


def test_parquet_rows_multifile_validation_brackets_empty_columns_and_limit_slicing(tmp_path: Path):
    """Covers PR 4a review fixes:
    1. Multi-file schema and HF ClassLabel metadata drift raises naming the offending file.
    2. Literal paths containing glob metacharacters (`data[1]`) work for both files and dirs.
    3. columns=[] preserves row count with {} dicts.
    4. limit slices the final batch before to_pylist() so out-of-limit rows are not materialized."""
    # 1a. Multi-file swapped ClassLabel metadata raises naming part2.
    d_lbl = tmp_path / "drift_lbl"
    d_lbl.mkdir()
    m1 = {
        b"huggingface": json.dumps(
            {"info": {"features": {"lbl": {"_type": "ClassLabel", "names": ["no", "yes"]}}}}
        ).encode()
    }
    m2 = {
        b"huggingface": json.dumps(
            {"info": {"features": {"lbl": {"_type": "ClassLabel", "names": ["yes", "no"]}}}}
        ).encode()
    }
    pq.write_table(
        pa.Table.from_pylist([{"lbl": 0}], schema=pa.schema([("lbl", pa.int64())], metadata=m1)),
        d_lbl / "part-0.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"lbl": 1}], schema=pa.schema([("lbl", pa.int64())], metadata=m2)),
        d_lbl / "part-1.parquet",
    )
    with pytest.raises(ValueError, match=r"part-1\.parquet"):
        list(parquet_rows(d_lbl))

    # 1b. Extra payload column in later file (when columns=None) raises naming part2.
    d_extra = tmp_path / "drift_extra"
    d_extra.mkdir()
    _write_parquet(d_extra / "part-0.parquet", [{"id": "a", "x": 1}])
    _write_parquet(d_extra / "part-1.parquet", [{"id": "b", "x": 2, "extra": "surprise"}])
    with pytest.raises(ValueError, match=r"part-1\.parquet"):
        list(parquet_rows(d_extra, ids=("column", "id")))

    # 2. Literal path containing brackets `[1]` works for both single file and directory.
    bdir = tmp_path / "data[1]"
    bdir.mkdir()
    bfile = _write_parquet(bdir / "part-0.parquet", [{"text": "hello"}, {"text": "world"}])
    assert [r["text"] for _, r in parquet_rows(bfile)] == ["hello", "world"]
    assert [r["text"] for _, r in parquet_rows(bdir)] == ["hello", "world"]

    # 3. columns=[] yields exact row count of {} dicts.
    assert list(parquet_rows(bfile, columns=[])) == [("row:000000000", {}), ("row:000000001", {})]

    # 4. limit slices the final batch before to_pylist() (2nd batch of 5 sliced to 1 for limit=6).
    lim_file = _write_parquet(tmp_path / "lim.parquet", [{"v": i} for i in range(10)])
    assert [r["v"] for _, r in parquet_rows(lim_file, batch_size=5, limit=6)] == [0, 1, 2, 3, 4, 5]


@_needs_datasets
def test_dataset_rows_lazy_schema_pre_decode_resume_skip_and_custom_sink_lifecycle(
    tmp_path: Path, monkeypatch
):
    """Covers PR 4a review fixes:
    1. dataset_rows() does not eagerly invoke Features.arrow_schema at construction.
    2. dataset_rows() resume skips completed IDs BEFORE decode_example() (corrupt completed image skipped).
    3. pump() calls hooks.begin_run(shard) BEFORE sink.success_ids() / sink.error_ids()."""
    import datasets as ds_mod

    # 1. Lazy Features.arrow_schema: construction must NOT access the descriptor.
    class _ExplodingFeatures(dict):
        @property
        def arrow_schema(self):
            raise AssertionError("arrow_schema evaluated eagerly")

    class _DummyDS:
        features = _ExplodingFeatures({"text": ds_mod.Value("string")})

        def __iter__(self):
            yield {"text": "ok"}

    rows = dataset_rows(_DummyDS())
    assert list(rows) == [("train:000000000", {"text": "ok"})]
    with pytest.raises(AssertionError, match="evaluated eagerly"):
        _ = rows.arrow_schema

    # 2. Pre-decode resume skip on unsharded repo dataset: row 0 is already done and would crash
    # decode_example if decoded; row 1 decodes cleanly and completes.
    decoded_ids: list[str] = []

    class _Features:
        def __init__(self):
            self._cols = {"img": ds_mod.Image(), "id": ds_mod.Value("string")}

        def __contains__(self, k):
            return k in self._cols

        def __getitem__(self, k):
            return self._cols[k]

        def __iter__(self):
            return iter(self._cols)

        def decode_example(self, ex, token_per_repo_id=None):
            if ex["id"] == "r0":
                raise RuntimeError("corrupt image on already-completed row!")
            decoded_ids.append(ex["id"])
            return {"id": ex["id"], "img": f"decoded:{ex['img']}"}

    class _FakeStreamingDS:
        def __init__(self):
            self.features = _Features()
            self.info = type("Info", (), {"config_name": "default"})()

        def decode(self, flag: bool):
            assert flag is False
            return iter([{"id": "r0", "img": "bad"}, {"id": "r1", "img": "good"}])

    monkeypatch.setattr(ds_mod, "load_dataset", lambda *a, **k: _FakeStreamingDS())

    # 3. Custom sink asserting begin_run(shard) precedes success_ids().
    events: list[str] = []

    class _LifecycleSink:
        def begin_run(self, shard):
            events.append(f"begin:{shard}")

        def success_ids(self) -> set[str]:
            events.append("success_ids")
            return {"r0"}

        def append(self, id: str, row: dict[str, Any], /) -> None:
            events.append(f"append:{id}")

        def flush(self) -> None:
            pass

    with StubServer() as stub:
        st = pump(
            dataset_rows("org/fake", ids=("column", "id")),
            lambda r: {"messages": [{"role": "user", "content": r["img"]}]},
            lambda r, body: {"out": r["img"]},
            endpoint=stub.endpoint,
            output=cast(Any, _LifecycleSink()),
            window=Fixed(1),
        )
    assert events[:2] == ["begin:(0, 1)", "success_ids"]
    assert decoded_ids == ["r1"]
    assert (st.rows_total, st.rows_done_prior, st.rows_processed) == (2, 1, 1)


def test_source_only_rows_shard_propagates_to_marker_and_stats(tmp_path: Path):
    """P1 #1: passing shard=(1, 4) only on Rows (not on pump()) still writes shard-1.done and
    stats-1.json recording rank=1, world=4."""
    p = _write_parquet(tmp_path / "in.parquet", [{"id": f"r{i}", "text": f"t{i}"} for i in range(16)])
    out = tmp_path / "out"
    with StubServer() as stub:
        pump(
            parquet_rows(p, ids=("column", "id"), shard=(1, 4)),
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            lambda r, body: {"reply": body["choices"][0]["message"]["content"]},
            endpoint=stub.endpoint,
            output=ParquetSink(out, {"reply": str}),
            window=Fixed(2),
        )
    completions = out / "__saturate" / "completions"
    assert (completions / "shard-1.done").exists()
    assert not (completions / "shard-0.done").exists()
    stats_payload = json.loads((completions / "stats-1.json").read_text(encoding="utf-8"))
    assert (stats_payload["rank"], stats_payload["world"]) == (1, 4)


def test_parquet_rows_map_roundtrip_and_duplicate_key_error(tmp_path: Path):
    """P1 #2: Stage-1 ParquetSink with pa.map_ -> parquet_rows -> schema_with -> Stage-2 ParquetSink
    roundtrips cleanly as Python dicts; external duplicate-key maps raise loudly."""
    stage1 = tmp_path / "stage1"
    stage2 = tmp_path / "stage2"
    map_type = pa.map_(pa.string(), pa.int64())

    s1 = ParquetSink(stage1, schema={"counts": map_type, "text": str}, flush_every=1)
    s1.append("r1", {"counts": {"a": 1, "b": 2}, "text": "hello"})
    s1.append("r2", {"counts": {}, "text": "empty"})
    s1.append("r3", {"counts": None, "text": "null"})
    s1.close()

    rows = parquet_rows(stage1, ids=("column", "id"))
    stage2_schema = rows.schema_with({"summary": str})
    with StubServer() as stub:
        stats = pump(
            rows,
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            lambda r, body: {**r, "summary": body["choices"][0]["message"]["content"]},
            endpoint=stub.endpoint,
            output=ParquetSink(stage2, schema=stage2_schema),
            window=Fixed(2),
        )
    assert (stats.rows_processed, stats.rows_failed) == (3, 0)
    got = dict(read_output(stage2))
    assert got["r1"]["counts"] == [("a", 1), ("b", 2)] or got["r1"]["counts"] == {"a": 1, "b": 2}
    assert dict(parquet_rows(stage2, ids=("column", "id")))["r1"]["counts"] == {"a": 1, "b": 2}
    assert dict(parquet_rows(stage2, ids=("column", "id")))["r2"]["counts"] == {}
    assert dict(parquet_rows(stage2, ids=("column", "id")))["r3"]["counts"] is None

    # External Parquet file with duplicate map keys must raise loudly (never silently drop keys).
    dup_file = tmp_path / "dup_map.parquet"
    dup_arr = pa.array([[("k", 1), ("k", 2)]], type=map_type)
    pq.write_table(pa.table({"counts": dup_arr}), dup_file)
    with pytest.raises(KeyError, match="duplicate key"):
        list(parquet_rows(dup_file))


def test_strict_input_glob_propagates_permission_error_and_writes_no_marker(tmp_path: Path, monkeypatch):
    """P1 #3: PermissionError during input globbing in parquet_rows() and bucket_rows() raises
    loudly instead of silently returning 0 rows and writing a completion marker."""
    import fsspec

    real_url_to_fs = fsspec.core.url_to_fs

    class _DenyGlobFS:
        protocol = ("deny",)

        def isdir(self, path: str) -> bool:
            return False

        def exists(self, path: str) -> bool:
            return False

        def glob(self, pattern: str, detail: bool = False, on_error: str = "omit", **kw: Any) -> Any:
            if on_error == "raise":
                raise PermissionError(f"cannot list {pattern}")
            return {} if detail else []

    monkeypatch.setattr(
        fsspec.core,
        "url_to_fs",
        lambda url, *a, **kw: (
            (_DenyGlobFS(), str(url).removeprefix("deny://"))
            if str(url).startswith("deny://")
            else real_url_to_fs(url, *a, **kw)
        ),
    )

    out_pq = tmp_path / "out_pq"
    with pytest.raises(PermissionError, match="cannot list"):
        parquet_rows("deny:///secret/*.parquet")
    assert not (out_pq / "__saturate" / "completions" / "shard-0.done").exists()

    with pytest.raises(PermissionError, match="cannot list"):
        bucket_rows("deny:///secret/*.png")


def test_parquet_rows_rejects_empty_columns_with_content_ids(tmp_path: Path):
    """parquet_rows(columns=[], ids='content') fails upfront instead of colliding on content_id({})."""
    p = _write_parquet(tmp_path / "a.parquet", [{"text": "one"}, {"text": "two"}])
    with pytest.raises(ValueError, match=r"ids='content'.*columns=\[\]"):
        parquet_rows(p, columns=[], ids="content")


@_needs_datasets
def test_dataset_rows_unknown_columns_typo_surfaces_in_schema_with():
    """Typo in dataset_rows(..., columns=['typo']).schema_with(...) names missing & available cols."""
    ds = Dataset.from_dict({"text": ["a"], "score": [1]})
    rows = dataset_rows(ds, columns=["txet"])
    with pytest.raises(ValueError, match=r"column\(s\) \['txet'\] not found.*available: \['text', 'score'\]"):
        rows.schema_with({"reply": str})


def test_rows_from_iterable_public_constructor(tmp_path: Path):
    """Rows.from_iterable wraps any (id, row) iterable with optional Arrow schema and shard pushdown."""
    base_schema = pa.schema([("text", pa.string())])
    items = [(f"id-{i}", {"text": f"hello-{i}"}) for i in range(8)]
    rows = Rows.from_iterable(items, arrow_schema=base_schema)
    assert isinstance(rows, Rows)
    assert rows.arrow_schema == base_schema
    out_schema = rows.schema_with({"reply": str})
    assert out_schema.names == ["text", "reply"]

    out = tmp_path / "from_iter_out"
    with StubServer() as stub:
        stats = pump(
            rows,
            lambda r: {"messages": [{"role": "user", "content": r["text"]}]},
            lambda r, body: {"text": r["text"], "reply": body["choices"][0]["message"]["content"]},
            endpoint=stub.endpoint,
            output=ParquetSink(out, schema=out_schema),
            window=Fixed(2),
            shard=(0, 2),
        )
    expected_ids = {rid for rid, _ in items if shard_of(rid, 2) == 0}
    assert stats.rows_processed == len(expected_ids)
    assert set(dict(read_output(out))) == expected_ids


def test_recursive_input_glob_propagates_nested_ls_permission_error(tmp_path: Path, monkeypatch):
    """Real fsspec recursive `**/*.parquet` and `**/*.png` globs must propagate PermissionError
    raised by a nested directory's `ls()` instead of silently omitting that subtree."""
    from fsspec.implementations.local import LocalFileSystem

    good_dir = tmp_path / "good"
    secret_dir = tmp_path / "secret"
    good_dir.mkdir()
    secret_dir.mkdir()
    _write_parquet(good_dir / "a.parquet", [{"text": "ok"}])
    (good_dir / "a.png").write_bytes(b"png")

    real_ls = LocalFileSystem.ls

    def denying_ls(self, path, detail=True, **kwargs):
        if str(path).rstrip("/").endswith("/secret"):
            raise PermissionError(f"access denied: {path}")
        return real_ls(self, path, detail=detail, **kwargs)

    monkeypatch.setattr(LocalFileSystem, "ls", denying_ls)
    with pytest.raises(PermissionError, match="access denied"):
        parquet_rows(f"{tmp_path}/**/*.parquet")
    with pytest.raises(PermissionError, match="access denied"):
        bucket_rows(f"{tmp_path}/**/*.png")

    # Trailing-slash globs (`*/`, `**/`) match directories only (never files), local & zip.
    import zipfile

    monkeypatch.undo()
    (tmp_path / "top.txt").write_bytes(b"file")
    assert list(bucket_rows(f"{tmp_path}/*/", read=False)) == []
    assert list(bucket_rows(f"{tmp_path}/**/", read=False)) == []
    zpath = tmp_path / "arc.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("a.txt", "alpha")
        zf.writestr("sub/b.txt", "beta")
    assert list(bucket_rows(f"zip://*/::{zpath}", read=False)) == []
    assert list(bucket_rows(f"zip://**/::{zpath}", read=False)) == []
